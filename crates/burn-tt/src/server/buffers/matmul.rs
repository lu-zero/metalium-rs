//! Matrix products.

use crate::error::TtError;
use crate::server::{BufferId, DramBuffers};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{BatchedLayout, Session};
use tt_kernels::tensor::{Block, Elem};

impl DramBuffers {
    #[allow(clippy::too_many_arguments)]
    pub fn matmul<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        a_transposed: bool,
        b: BufferId,
        b_transposed: bool,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.matmul_as(
            s,
            a,
            a_transposed,
            b,
            b_transposed,
            route,
            fidelity,
            budget,
            Elem::F32,
        )
    }

    /// [`DramBuffers::matmul`] with a result of `out` (F32, or BF16: `Session::matmul_dram_as`,
    /// roadmap W1). A BF16 result the session has no schedule for (`K` blocked through the
    /// result) is the F32 product narrowed, which it is bit for bit.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_as<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        a_transposed: bool,
        b: BufferId,
        b_transposed: bool,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(&h) = self.halves.get(&b) {
            if a_transposed || b_transposed {
                return Err(self.halves_refused(b));
            }
            let (ta, lo, hi) = (self.operand(a)?, self.operand(h[0])?, self.operand(h[1])?);
            if ta.rows > 32 {
                return Err(self.halves_refused(b));
            }
            let c = s
                .matmul_dram_halves_as(&ta, [&lo, &hi], route, fidelity, budget, out)
                .map_err(TtError::from)?;
            return Ok(self.insert_any(c));
        }
        let (ta, tb) = (self.operand(a)?, self.operand(b)?);
        // A packed operand's values are exact in either `Src` type: its edge picks the route.
        let route = match (ta.elem, tb.elem) {
            (tt_kernels::tensor::Elem::Packed(_), _) | (_, tt_kernels::tensor::Elem::Packed(_)) => {
                SrcRoute::Tf32FromFp32
            }
            _ => route,
        };
        let product = |s: &mut Session<T>, out| {
            s.matmul_dram_as(
                &ta,
                a_transposed,
                &tb,
                b_transposed,
                route,
                fidelity,
                budget,
                out,
            )
        };
        let c = match product(s, out) {
            Err(tt_kernels::tensor::TensorError::Shape(e))
                if out == Elem::BF16 && e.contains("K-blocked") =>
            {
                let wide = product(s, Elem::F32).map_err(TtError::from)?;
                let narrowed = s.bf16_from_f32(&wide);
                let _ = s.free(wide);
                return Ok(self.insert_bf16(narrowed.map_err(TtError::from)?));
            }
            c => c.map_err(TtError::from)?,
        };
        Ok(self.insert_any(c))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_batched<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        layout: BatchedLayout,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // A BF16 `B` (a BF16 KV cache) is read as it lies, its edge picking the route.
        let (ta, tb) = (self.get(a)?.clone(), self.operand(b)?);
        let c = s
            .matmul_dram_batched_with(&ta, &tb, items, mkn, route, fidelity, budget, layout)
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }
}
