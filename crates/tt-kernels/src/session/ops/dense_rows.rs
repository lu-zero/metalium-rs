//! Rows stacked, packed and turned into dense tiles, and back.

use tt_device::Transport;

use crate::matmul::{Fidelity, SrcRoute};
use crate::session::{Session, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// `t`, bit for bit, as a tensor of its own ([`tensor::copy`]): data
    /// movement only, any element type.
    /// `t` (BF16, `[2..=8, K]`, `K` whole tiles) stacked ([`tensor::stack_rows`]): what a product of
    /// those rows reads as its `A` ([`Session::set_stacked_a`]).
    pub fn stack_rows(&mut self, t: &DramTensor) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(t.grid()[1]);
        let work = tensor::stack_rows(&mut self.dram_state()?.alloc, t, units)?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// `t` (`[1, K]`, `K` whole tiles) laid out `[K / 32, 32]` ([`tensor::pack_row`]), on every
    /// unit: what a one-row product reads as its packed `A` ([`Session::set_packed_thin_a`]).
    pub fn pack_row(&mut self, t: &DramTensor) -> Result<DramTensor, TensorError> {
        let units = self.units.len();
        let work = tensor::pack_row(&mut self.dram_state()?.alloc, t, units)?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// `t`'s rows (FP32 `[m, n]` of one tile row, `m` at most [`tensor::DENSE_ROWS_MAX`]) written
    /// into `dense` in the dense form ([`tensor::rows_to_dense_jobs`]): a row-parallel product's
    /// partial as one exchange moves it (`docs/guide/multi-card.md`). Data
    /// movement only, bit for bit; `dense`'s padding claim drops to undefined.
    pub fn rows_to_dense(&mut self, t: &DramTensor, dense: &DramTensor) -> Result<(), TensorError> {
        self.drop_twin(dense)?;
        let units = self.spread_for(t.grid()[1]);
        let jobs = tensor::rows_to_dense_jobs(t, dense, units)?;
        let desc = crate::graph::OpDesc::new("rows_to_dense", [t], [dense]);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        dense.set_pad(tensor::Pad::Undefined);
        Ok(())
    }

    /// [`Session::rows_to_dense`] dealt as the product that wrote `t` (`writers`: the job of the
    /// product's `jobs` that wrote each tile, [`tensor::tile_writers`]): each tile packed by the
    /// same job, so on the same unit, with the same spread. A trace's barrier analysis then finds
    /// no unit of the pack reading another's writes and drops the barrier between them
    /// (`crate::barriers`): in a trace, the product writes its rows dense. `None` packs on the
    /// pack's own deal (bit for bit the same).
    pub(super) fn rows_to_dense_dealt(
        &mut self,
        t: &DramTensor,
        dense: &DramTensor,
        writers: Option<&[usize]>,
        jobs: usize,
        spread: usize,
    ) -> Result<bool, TensorError> {
        let Some(writers) = writers else {
            self.rows_to_dense(t, dense)?;
            return Ok(false);
        };
        self.drop_twin(dense)?;
        let jobs = tensor::rows_to_dense_dealt_jobs(t, dense, writers, jobs)?;
        let desc = crate::graph::OpDesc::new("rows_to_dense", [t], [dense]);
        self.submit_jobs_on(jobs, desc, spread, RESET_BUDGET)?;
        dense.set_pad(tensor::Pad::Undefined);
        Ok(true)
    }

    /// What the last [`Session::matmul_dram_half_dense`] did with its pack: `Some(true)` dealt as
    /// its product (in a trace, no barrier between them), `Some(false)` on its own deal (the
    /// product's jobs gave some tile no single writer).
    #[doc(hidden)]
    pub fn probe_last_dense_dealt(&self) -> Option<bool> {
        self.last_dense_dealt
    }

    /// [`Session::matmul_dram_half_into`], its result's rows then written into `dense` in the dense
    /// form ([`Session::rows_to_dense`]) by the units that wrote them: in a trace, with no barrier
    /// between (a row-parallel product's partial as one exchange moves it,
    /// `docs/guide/multi-card.md`). `into` keeps the row form.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_half_dense(
        &mut self,
        a: &DramTensor,
        k0: usize,
        half: &DramTensor,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        into: &DramTensor,
        dense: &DramTensor,
    ) -> Result<(), TensorError> {
        // Checked before the product runs: a refusal leaves nothing half done.
        tensor::rows_to_dense_jobs(into, dense, 1)?;
        // Passed down this product's own call, never left on the session: a product the session
        // measures first (a block's candidates, timed in traces of their own) must not take it.
        self.last_dense_dealt = None;
        self.matmul_dram_half_with(a, k0, half, route, fidelity, budget, into, Some(dense))?;
        // A path that built no jobs here packed nothing: packed on its own deal.
        if self.last_dense_dealt.is_none() {
            self.rows_to_dense(into, dense)?;
            self.last_dense_dealt = Some(false);
        }
        Ok(())
    }

    /// A dense form ([`Session::rows_to_dense`]) back into `into`'s rows (the `[m, n]` it was made
    /// from: [`tensor::rows_from_dense_jobs`]); `into`'s other rows are left as they were, and its
    /// padding claim drops to undefined.
    pub fn rows_from_dense(
        &mut self,
        dense: &DramTensor,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        self.drop_twin(into)?;
        let units = self.spread_for(into.grid()[1]);
        let jobs = tensor::rows_from_dense_jobs(dense, into, units)?;
        let desc = crate::graph::OpDesc::new("rows_from_dense", [dense], [into]);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        into.set_pad(tensor::Pad::Undefined);
        Ok(())
    }
}
