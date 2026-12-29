//! Softmax and its masks, and picking columns to normalize.

use tt_device::Transport;

use crate::session::submit::tiles_of;
use crate::session::{Session, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// `softmax(scale x, masked)` over each row of `x`, `mask` (`true` where not attended) read
    /// for rows `r % mask.rows`: attention's scale, mask and softmax as one op, bit for bit the
    /// six ops it replaces (`crate::softmax`), one job a tile row. Refused unless
    /// `crate::softmax::fits`.
    pub fn softmax_rows(
        &mut self,
        x: &DramTensor,
        mask: &DramTensor,
        scale: f32,
    ) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(tiles_of(x)).min(x.rows / 32).max(1);
        let mode = self.softmax_mode;
        let alloc = &mut self.dram_state()?.alloc;
        let work = crate::softmax::softmax_rows(alloc, x, mask, scale, mode)?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// Whether [`Session::softmax_short`] takes `x`: F32 rows that
    /// [`tensor::softmax_short_fits`], with `SUB_EXP`, `DIV` and (`scaled`) `MUL_SCALAR` on their
    /// own (precise) programs in this session's math mode, as the separate ops would run them.
    pub fn softmax_short_takes(&self, x: &DramTensor, scaled: bool) -> bool {
        use crate::sfpu::ops::kind_sfpu;
        let exact = |kind: u32| {
            let op = tensor::Eltwise {
                kind,
                scalar: 0.0,
                scalar2: 0.0,
            };
            op.in_mode(self.math).kind == kind
        };
        x.elem == tensor::Elem::F32
            && tensor::softmax_short_fits(x.rows, x.cols)
            && exact(kind_sfpu::SUB_EXP)
            && exact(kind_sfpu::DIV)
            && (!scaled || exact(crate::kind::MUL_SCALAR))
    }

    /// Burn's plain softmax over each row of `x` (`[rows, cols]`, F32), of `x * scale` where
    /// `scale` is given, as one op ([`tensor::softmax_short_rows`]: one job a tile row, the scale,
    /// the maximum, `SUB_EXP`, the sum and `DIV` on the row where it lies in L1): bit for bit
    /// `MUL_SCALAR` (if scaled), [`Session::reduce`] (`Max`), `SUB_EXP` by its column,
    /// [`Session::reduce`] (`Sum`) and `DIV` by its column, its padding zeroed and claimed so
    /// (`Pad::Zero`). Refused unless [`Session::softmax_short_takes`].
    pub fn softmax_short(
        &mut self,
        x: &DramTensor,
        scale: Option<f32>,
    ) -> Result<DramTensor, TensorError> {
        if !self.softmax_short_takes(x, scale.is_some()) {
            return Err(TensorError::Shape(format!(
                "a short-row softmax of {:?} [{}, {}] in {:?}",
                x.elem, x.rows, x.cols, self.math
            )));
        }
        // The masks for the tile rows with padding: data, so every shape runs the same programs.
        let ragged = x.cols % 32 != 0;
        let full = (ragged && x.rows >= 32)
            .then(|| self.softmax_mask(32, x.cols))
            .transpose()?;
        let last = (x.rows % 32 != 0)
            .then(|| self.softmax_mask(x.rows % 32, x.cols))
            .transpose()?;
        let alloc = &mut self.dram_state()?.alloc;
        let work = tensor::softmax_short_rows(alloc, x, [full.as_ref(), last.as_ref()], scale)?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Zero);
        Ok(out)
    }

    /// Whether [`Session::pick_normalize`] takes `x` picked by `ids`: F32 `x`, I32 `ids` of its
    /// rows, [`tensor::pick_normalize_fits`], and `DIV`, `ADD_SCALAR` and `MUL_SCALAR` on their
    /// own (precise) programs in this session's math mode, as the separate ops would run them.
    pub fn pick_normalize_takes(&self, x: &DramTensor, ids: &DramTensor) -> bool {
        use crate::sfpu::ops::kind_sfpu;
        let exact = |kind: u32| {
            let op = tensor::Eltwise {
                kind,
                scalar: 0.0,
                scalar2: 0.0,
            };
            op.in_mode(self.math).kind == kind
        };
        x.elem == tensor::Elem::F32
            && ids.elem == tensor::Elem::I32
            && ids.rows == x.rows
            && tensor::pick_normalize_fits(x.rows, x.cols, ids.cols)
            && exact(kind_sfpu::DIV)
            && exact(crate::kind::ADD_SCALAR)
            && exact(crate::kind::MUL_SCALAR)
    }

    /// A router's weights from its picks as one op ([`tensor::pick_normalize_rows`]: one job a
    /// tile row, the picks, their sum, `+ eps`, the division and `* scale` where the picks lie in
    /// L1): bit for bit [`Session::pick_columns`], [`Session::reduce`] (`Sum` over columns),
    /// `ADD_SCALAR` (`eps`, if given), `DIV` by that column and `MUL_SCALAR` (`scale`, if given),
    /// its padding unclaimed (`Pad::Undefined`, as theirs). Refused unless
    /// [`Session::pick_normalize_takes`].
    pub fn pick_normalize(
        &mut self,
        x: &DramTensor,
        ids: &DramTensor,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<DramTensor, TensorError> {
        if !self.pick_normalize_takes(x, ids) {
            return Err(TensorError::Shape(format!(
                "a pick's normalisation of {:?} [{}, {}] by {:?} [{}, {}] in {:?}",
                x.elem, x.rows, x.cols, ids.elem, ids.rows, ids.cols, self.math
            )));
        }
        let alloc = &mut self.dram_state()?.alloc;
        let work = tensor::pick_normalize_rows(alloc, x, ids, eps, scale)?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Whether [`Session::top_k_pick_normalize`] takes `select` and `source` (`[rows, cols]` F32)
    /// and `k`: [`tensor::top_k_pick_normalize_fits`], and the pick's kernels exact in this
    /// session's mode, as [`Session::pick_normalize_takes`] asks.
    pub fn top_k_pick_normalize_takes(
        &self,
        select: &DramTensor,
        source: &DramTensor,
        k: usize,
    ) -> bool {
        use crate::sfpu::ops::kind_sfpu;
        let exact = |kind: u32| {
            let op = tensor::Eltwise {
                kind,
                scalar: 0.0,
                scalar2: 0.0,
            };
            op.in_mode(self.math).kind == kind
        };
        select.elem == tensor::Elem::F32
            && source.elem == tensor::Elem::F32
            && [select.rows, select.cols] == [source.rows, source.cols]
            && tensor::top_k_pick_normalize_fits(select.rows, select.cols, k)
            && exact(kind_sfpu::DIV)
            && exact(crate::kind::ADD_SCALAR)
            && exact(crate::kind::MUL_SCALAR)
    }

    /// A router's choice and weights as one op on one unit ([`tensor::top_k_pick_normalize`]),
    /// `(ids, weights)`: bit for bit [`Session::top_k_ids`] of `select` then
    /// [`Session::pick_normalize`] of `source` at those ids, the pick reading both from the
    /// top-k's L1. The ids' padding as [`Session::top_k_ids`]' (`tensor::TopKIds`), the weights'
    /// unclaimed. Refused unless [`Session::top_k_pick_normalize_takes`].
    pub fn top_k_pick_normalize(
        &mut self,
        select: &DramTensor,
        source: &DramTensor,
        k: usize,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<(DramTensor, DramTensor), TensorError> {
        if !self.top_k_pick_normalize_takes(select, source, k) {
            return Err(TensorError::Shape(format!(
                "a top-{k} and its pick of {:?} [{}, {}] from {:?} [{}, {}] in {:?}",
                select.elem,
                select.rows,
                select.cols,
                source.elem,
                source.rows,
                source.cols,
                self.math
            )));
        }
        let alloc = &mut self.dram_state()?.alloc;
        let (work, ids) = tensor::top_k_pick_normalize(alloc, select, source, k, eps, scale)?;
        let out = match self.execute_on(work, 1, RESET_BUDGET) {
            Ok(o) => o,
            Err(e) => {
                let _ = self.free(ids);
                return Err(e);
            }
        };
        ids.set_pad(tensor::OpPadding::produces(&tensor::TopKIds, &[select]));
        out.set_pad(tensor::Pad::Undefined);
        Ok((ids, out))
    }

    /// The `[rows, cols]` F32 mask of `1.0` with zero padding that [`Session::softmax_short`]
    /// zeroes a tile row's padding by (`tensor::softmax_short_mask_words`): made once a shape, as
    /// [`Session::zero_row`] is, outside a capture in progress (so no replay writes it again).
    /// The caller must not free it.
    fn softmax_mask(&mut self, rows: usize, cols: usize) -> Result<DramTensor, TensorError> {
        let kept = |s: &mut Self| -> Result<Option<DramTensor>, TensorError> {
            let serial = s.capture.as_ref().map(|c| c.serial);
            let dram = s.dram_state()?;
            dram.capture_softmax_masks.retain(|m| Some(m.0) == serial);
            let kept = dram.softmax_masks.iter().map(|(d, m)| (*d, m));
            let mine = dram.capture_softmax_masks.iter().map(|(_, d, m)| (*d, m));
            Ok(kept
                .chain(mine)
                .find(|(d, _)| *d == [rows, cols])
                .map(|(_, m)| m.clone()))
        };
        if let Some(m) = kept(self)? {
            return Ok(m);
        }
        let make = |s: &mut Self| -> Result<DramTensor, TensorError> {
            let words = tensor::softmax_short_mask_words(rows, cols);
            let m = s.metadata(&words, [rows, cols], tensor::Elem::F32)?;
            // As `zero_row`'s: made in a capture, it is that trace's alone.
            let serial = s.capture.as_ref().map(|c| c.serial);
            let dram = s.dram_state()?;
            match serial {
                Some(serial) => dram
                    .capture_softmax_masks
                    .push((serial, [rows, cols], m.clone())),
                None => dram.softmax_masks.push(([rows, cols], m.clone())),
            }
            Ok(m)
        };
        match &self.capture {
            Some(_) => self.paused_as(true, make)?,
            None => make(self),
        }
    }
}
