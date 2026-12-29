//! Argmax, top-k and leaving chosen ids out.

use tt_device::Transport;

use crate::session::{Session, ARGMAX_UNITS, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// The index of the `[1, cols]` F32 row `a`'s largest element as a `[1, 1]` I32, or of each of
    /// `[rows, cols]`'s (`rows` up to 32, a batched decode step's logits) as `[rows, 1]`
    /// (`crate::sfpu::select`): the first maximum, any NaN above every number (the first NaN),
    /// `-0` and `+0` equal, as `torch.argmax` and burn-tt's argmax choose. Two ops: each unit's
    /// run of tiles to a partial, then one unit's choice among them. A decode step's next token,
    /// with no download of its logits. Any width: past [`tensor::ARGMAX_FAN_IN`] partials (a row
    /// wider than 65,536 columns), they fold in levels first ([`tensor::argmax_fold`]), one op a
    /// level, so a wide vocabulary's row is never cut into parts.
    ///
    /// More than 32 rows, of at most `32` [`tensor::ARGMAX_RUN_MAX`] columns, are one op
    /// ([`tensor::argmax_tall`]).
    pub fn argmax_row(&mut self, a: &DramTensor) -> Result<DramTensor, TensorError> {
        if a.rows > 32 {
            let work = tensor::argmax_tall(&mut self.dram_state()?.alloc, a)?;
            let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
            let out = self.execute_on(work, units, RESET_BUDGET)?;
            out.set_pad(tensor::Pad::Undefined);
            return Ok(out);
        }
        let partials = self.argmax_levels(a, 0)?;
        self.argmax_choose(partials)
    }

    /// One part of a row's argmax split over cards (tensor parallelism's greedy pick on
    /// vocabulary halves, `docs/guide/multi-card.md`): `a` (F32 `[rows <= 32,
    /// cols]`, a column view of this card's columns) read as columns `first..first + cols` of the
    /// row, its best key and that key's index (the row's own column) written as one partial of
    /// [`crate::sfpu::select`] to tile `at` of `into` (an F32 tensor of `a`'s rows the caller
    /// holds). [`Session::argmax_of_partials`] over every part's partial, side by side, is the
    /// whole row's [`Session::argmax_row`] bit for bit: the order is total (the key, then the
    /// smaller index), so the levels it is chosen in do not matter. The same jobs as
    /// `argmax_row`'s up to the last; any twin of `into`'s allocation is dropped, and nothing of
    /// `into` is freed on an error.
    pub fn argmax_partial_into(
        &mut self,
        a: &DramTensor,
        first: usize,
        into: &DramTensor,
        at: usize,
    ) -> Result<(), TensorError> {
        self.drop_twin(into)?;
        let partials = self.argmax_levels(a, first)?;
        // Submitted, not executed: nothing of `into` is freed on an error.
        let done = tensor::argmax_partial_into(&partials, into, at)
            .and_then(|w| self.submit_jobs_on(w.jobs, w.desc, 1, RESET_BUDGET));
        self.free(partials)?;
        done?;
        into.set_pad(tensor::Pad::Undefined);
        Ok(())
    }

    /// The index of each row's best among `partials` (`[rows, 32 n]` F32, `n` partials of
    /// [`crate::sfpu::select`] side by side: [`Session::argmax_partial_into`]'s), as
    /// [`Session::argmax_row`] chooses among its own: an I32 `[rows, 1]`. `partials` is read,
    /// not freed.
    pub fn argmax_of_partials(&mut self, partials: &DramTensor) -> Result<DramTensor, TensorError> {
        partials.expect("an argmax's partials", tensor::Elem::F32)?;
        if partials.cols % 32 != 0 {
            return Err(TensorError::Shape(format!(
                "an argmax's partials [{}, {}]: whole tiles, one a partial",
                partials.rows, partials.cols
            )));
        }
        let mut level = None;
        while level.as_ref().unwrap_or(partials).grid()[1] > tensor::ARGMAX_FAN_IN {
            let next = self.argmax_fold(level.as_ref().unwrap_or(partials));
            if let Some(l) = level.take() {
                self.free(l)?;
            }
            level = Some(next?);
        }
        let chosen = self
            .dram_state()
            .and_then(|d| tensor::argmax_choose(&mut d.alloc, level.as_ref().unwrap_or(partials)))
            .and_then(|work| self.execute_on(work, 1, RESET_BUDGET));
        if let Some(l) = level {
            self.free(l)?;
        }
        let out = chosen?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// One level of a row's argmax past its partials ([`tensor::argmax_fold`]).
    fn argmax_fold(&mut self, partials: &DramTensor) -> Result<DramTensor, TensorError> {
        let work = tensor::argmax_fold(&mut self.dram_state()?.alloc, partials)?;
        let jobs = work.jobs.len();
        let units = self.spread_for(jobs).clamp(1, ARGMAX_UNITS.min(jobs));
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// `a`'s partials (indices counted from `first`), folded in levels to at most
    /// [`tensor::ARGMAX_FAN_IN`].
    fn argmax_levels(&mut self, a: &DramTensor, first: usize) -> Result<DramTensor, TensorError> {
        let ct = a.grid()[1];
        let units = self.spread_for(ct).clamp(1, ARGMAX_UNITS);
        let work = tensor::argmax_partials_from(&mut self.dram_state()?.alloc, a, units, first)?;
        let mut partials = self.execute_on(work, units, RESET_BUDGET)?;
        while partials.grid()[1] > tensor::ARGMAX_FAN_IN {
            let next = self.argmax_fold(&partials);
            self.free(partials)?;
            partials = next?;
        }
        Ok(partials)
    }

    /// The choice among `partials` (at most [`tensor::ARGMAX_FAN_IN`]), which it frees.
    fn argmax_choose(&mut self, partials: DramTensor) -> Result<DramTensor, TensorError> {
        let chosen = self
            .dram_state()
            .and_then(|d| tensor::argmax_choose(&mut d.alloc, &partials))
            .and_then(|work| self.execute_on(work, 1, RESET_BUDGET));
        self.free(partials)?;
        let out = chosen?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// The columns each row of the F32 `scores` (`[rows, cols]`, whole tiles) leaves out when it
    /// keeps its `k` best among its first `limits[r]` (I32 `[rows, 1]`), of equals the earliest, as
    /// a Bool `[rows, cols]` ([`tensor::leave_out_rows`], `crate::sfpu::choose`): three ops, the
    /// rows packed, a job a row, and its result's rows put back.
    pub fn leave_out(
        &mut self,
        scores: &DramTensor,
        limits: &DramTensor,
        k: usize,
    ) -> Result<DramTensor, TensorError> {
        let packed = self.leave_out_rows(scores, limits, k)?;
        let units = self.units.len();
        let [rows, cols] = [scores.rows, scores.cols];
        let work = self
            .dram_state()
            .and_then(|d| tensor::unpack_rows(&mut d.alloc, &packed, rows, cols, units));
        let out = work.and_then(|work| self.execute_on(work, units, RESET_BUDGET));
        self.free(packed)?;
        out
    }

    /// The ids of each row's `k` largest scores ([`crate::wide_top_k`]), of equals the earliest,
    /// ascending, as an I32 `[rows, k]`: `scores` an F32 `[rows, cols]` of whole tiles, of whose row
    /// `r` the first `limits[r]` (I32 `[rows, 1]`, at most `cols`) count. A row with fewer than `k`
    /// that count has them first, then `fill`. `k` up to [`crate::sfpu::choose_ids::MAX_K`], `cols`
    /// any: the rows packed, then a level a [`crate::sfpu::choose_ids::fan_in`] of the length, a job a
    /// segment. [`Session::top_k_ids`] is the choice for `k` up to 16.
    pub fn wide_top_k_ids(
        &mut self,
        scores: &DramTensor,
        limits: &DramTensor,
        k: usize,
        fill: u32,
    ) -> Result<DramTensor, TensorError> {
        let mut dense = self.leave_out_packed(scores)?;
        let (mut places, mut limits) = (scores.cols, Some(limits));
        loop {
            let from = crate::wide_top_k::Level {
                dense: &dense,
                places,
                rows: scores.rows,
                limits,
            };
            let (last, survivors) = (from.is_last(), from.survivors(k));
            let work = self
                .dram_state()
                .and_then(|d| crate::wide_top_k::level(&mut d.alloc, from, k, fill));
            let out = work.and_then(|work| {
                let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
                self.execute_on(work, units, RESET_BUDGET)
            });
            self.free(dense)?;
            dense = out?;
            dense.set_pad(tensor::Pad::Undefined);
            if last {
                return Ok(dense);
            }
            (places, limits) = (survivors, None);
        }
    }

    /// [`Session::leave_out`]'s result in the packed rows' form: its first two ops.
    pub fn leave_out_rows(
        &mut self,
        scores: &DramTensor,
        limits: &DramTensor,
        k: usize,
    ) -> Result<DramTensor, TensorError> {
        let dense = self.leave_out_packed(scores)?;
        let out = self.leave_out_dense(&dense, scores.cols, limits, k);
        self.free(dense)?;
        out
    }

    /// [`Session::leave_out_rows`]' first op: `scores`' rows packed dense ([`tensor::pack_rows`]).
    pub fn leave_out_packed(&mut self, scores: &DramTensor) -> Result<DramTensor, TensorError> {
        let units = self.units.len();
        let work = tensor::pack_rows(&mut self.dram_state()?.alloc, scores, units)?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// [`Session::leave_out_rows`]' second op, of rows already packed.
    pub fn leave_out_dense(
        &mut self,
        dense: &DramTensor,
        cols: usize,
        limits: &DramTensor,
        k: usize,
    ) -> Result<DramTensor, TensorError> {
        let alloc = &mut self.dram_state()?.alloc;
        let work = tensor::leave_out_rows(alloc, dense, cols, limits, k)?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// The indices of each row's `k` largest elements of the F32 `a` (`[rows, cols]`), ascending, as
    /// an I32 `[rows, k]` (`crate::sfpu::topk`): argmax's order (any NaN above every number, `-0` and
    /// `+0` equal, of equal values the first), so the chosen are a stable descending sort's first
    /// `k`. A mixture-of-experts router's choice, kept on the card for the routed products, and
    /// sampling's top-k. Rows of up to [`tensor::TOP_K_RUN_MAX`] tiles are one op (a job a group of
    /// four rows); a wider row (a vocabulary) is runs of tiles over units, each run's `k` best a
    /// partial, then levels of folds while more partials remain than one choice takes
    /// ([`tensor::TOP_K_FAN_IN`]), then the choice, one op each. `k` up to
    /// [`crate::sfpu::topk::MAX_K`].
    pub fn top_k_ids(&mut self, a: &DramTensor, k: usize) -> Result<DramTensor, TensorError> {
        let ct = a.grid()[1];
        let out = if ct <= tensor::TOP_K_RUN_MAX {
            let work = tensor::top_k_ids(&mut self.dram_state()?.alloc, a, k)?;
            let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
            self.execute_on(work, units, RESET_BUDGET)?
        } else {
            let mut partials = self.top_k_partials(a, k)?;
            while partials.grid()[1] > tensor::TOP_K_FAN_IN {
                let next = self.top_k_fold(&partials, k);
                self.free(partials)?;
                partials = next?;
            }
            let chosen = self
                .dram_state()
                .and_then(|d| tensor::top_k_choose(&mut d.alloc, &partials, k))
                .and_then(|work| {
                    let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
                    self.execute_on(work, units, RESET_BUDGET)
                });
            self.free(partials)?;
            chosen?
        };
        out.set_pad(tensor::OpPadding::produces(&tensor::TopKIds, &[a]));
        Ok(out)
    }

    /// The first phase of a wide row's top-k ([`tensor::top_k_partials`]).
    fn top_k_partials(&mut self, a: &DramTensor, k: usize) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(a.grid()[1]).clamp(1, ARGMAX_UNITS);
        let work = tensor::top_k_partials(&mut self.dram_state()?.alloc, a, k, units)?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// One level of a wide row's top-k over partials ([`tensor::top_k_fold`]).
    fn top_k_fold(&mut self, partials: &DramTensor, k: usize) -> Result<DramTensor, TensorError> {
        let work = tensor::top_k_fold(&mut self.dram_state()?.alloc, partials, k)?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// Each row's [`topk::MAX_K`](crate::sfpu::topk::MAX_K) (16) largest elements of the F32 `a`
    /// (`[rows, cols]`) with their indices, as an F32 `[rows, 32]`: the values best first, then the
    /// indices, whole numbers, in the same order. The order is [`Session::top_k_ids`]'; a value is
    /// the element's bits but for `-0`, which is `+0`, and a NaN, which is the positive quiet one.
    ///
    /// With `of_pairs`, `a` is such results side by side (`[rows, 32 n]`, `n` 2 or more), the
    /// indices what the caller made of them (whole numbers `0..2^24`, no two of a row equal), and
    /// the result the best of all of them: a row split over cards.
    ///
    /// Its levels are `top_k_ids`' down to one partial, which is this form
    /// ([`crate::sfpu::topk::partial_finish`]); no gather reads the row again.
    pub fn top_k_pairs(
        &mut self,
        a: &DramTensor,
        of_pairs: bool,
    ) -> Result<DramTensor, TensorError> {
        let k = crate::sfpu::topk::MAX_K;
        if of_pairs && (a.elem != tensor::Elem::F32 || a.cols < 64 || a.cols % 32 != 0) {
            return Err(TensorError::Shape(format!(
                "the best of [{}, {}] {:?} pairs: two or more F32 tiles a row",
                a.rows, a.cols, a.elem
            )));
        }
        let mut best = match of_pairs {
            true => self.top_k_fold(a, k)?,
            false => self.top_k_partials(a, k)?,
        };
        while best.grid()[1] > 1 {
            let next = self.top_k_fold(&best, k);
            self.free(best)?;
            best = next?;
        }
        best.set_pad(tensor::Pad::Undefined);
        Ok(best)
    }

    /// Each row of the F32 `a` as short lists that mostly hold its largest elements, and tell when they
    /// do ([`crate::sfpu::candidates`], whose [`largest`](crate::sfpu::candidates::largest) reads
    /// them): what a sampler on the host downloads instead of a vocabulary's logits.
    pub fn top_k_candidates(&mut self, a: &DramTensor) -> Result<DramTensor, TensorError> {
        let work = tensor::top_k_candidates(&mut self.dram_state()?.alloc, a)?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }
}
