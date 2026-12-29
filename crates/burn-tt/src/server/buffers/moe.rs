//! Mixture-of-experts layers and hyper-connections: route tables, routed and grouped products.

use crate::error::TtError;
#[cfg(doc)]
use crate::server::Engine;
use crate::server::{BufferId, DramBuffers, GroupedFilter};
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::Session;
use tt_kernels::tensor::Elem;

impl DramBuffers {
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_routed<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        b: BufferId,
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (ta, tb, ti) = (
            self.get(a)?.clone(),
            self.get(b)?.clone(),
            self.get(ids)?.clone(),
        );
        let c = s
            .matmul_routed(&ta, &tb, &ti, row_k, block, mode, fidelity, Elem::F32)
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_routed_many<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        bs: &[BufferId],
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Fidelity,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let (ta, ti) = (self.get(a)?.clone(), self.get(ids)?.clone());
        let tbs = bs
            .iter()
            .map(|&b| self.get(b).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        let refs: Vec<&tt_kernels::tensor::DramTensor> = tbs.iter().collect();
        let cs = s
            .matmul_routed_many(&ta, &refs, &ti, row_k, block, mode, fidelity, Elem::F32)
            .map_err(TtError::from)?;
        Ok(cs.into_iter().map(|c| self.insert(c)).collect())
    }

    /// [`Engine::route_pages`] on a session: `ids` local to `experts` experts (`0..E`, `E` a pick
    /// elsewhere), unused pages naming `unused`'s block, then the
    /// pages' ids moved past the first half's zero block where `halves_at` (the one-card halves
    /// layout: an expert at or past `h` is block `e + 1`).
    pub fn route_pages<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        ids: BufferId,
        experts: usize,
        unused: tt_kernels::route::Unused,
        halves_at: Option<usize>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        use tt_kernels::route::RouteShape;
        let ti = self.get(ids)?.clone();
        let shape = RouteShape {
            tokens: ti.rows,
            k: ti.cols,
            experts,
            unused,
        };
        let plan = match self.route_plans.entry(shape) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(s.route_plan(shape).map_err(TtError::from)?)
            }
        };
        let pages = s.route_pages(&ti, plan).map_err(TtError::from)?;
        let page_ids = match halves_at {
            None => pages.page_ids,
            Some(h) => {
                use tt_kernels::sfpu::ops::kind_sfpu;
                let int = |v: usize| f32::from_bits(v as i32 as u32);
                let op = |kind, scalar| tt_kernels::tensor::Eltwise {
                    kind,
                    scalar,
                    scalar2: 0.0,
                };
                let past = s
                    .eltwise(op(kind_sfpu::INT_GE_S, int(h)), &pages.page_ids, None)
                    .map_err(TtError::from)?;
                let moved = s
                    .eltwise(
                        op(kind_sfpu::INT_ADD, 0.0),
                        &pages.page_ids,
                        Some(&past.retyped(Elem::I32).map_err(TtError::from)?),
                    )
                    .map_err(TtError::from)?;
                s.free(past).map_err(TtError::from)?;
                s.free(pages.page_ids).map_err(TtError::from)?;
                moved
            }
        };
        Ok(vec![
            self.insert(page_ids),
            self.insert(pages.page_rows),
            self.insert(pages.page_picks),
            self.insert(pages.slot_of),
        ])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_grouped<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Fidelity,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (ta, tb, tp) = (
            self.get(a)?.clone(),
            self.get(b)?.clone(),
            self.get(pid)?.clone(),
        );
        let c = s
            .matmul_grouped_skipping(&ta, &tb, &tp, block, mode, fidelity, Elem::F32, skip)
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_grouped_dense<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Fidelity,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (ta, tb, tp) = (
            self.get(a)?.clone(),
            self.get(b)?.clone(),
            self.get(pid)?.clone(),
        );
        let dense = s
            .matmul_grouped_dense(&ta, &tb, &tp, block, mode, fidelity, skip)
            .map_err(TtError::from)?;
        Ok(self.insert(dense.into_slots()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_fused<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BufferId,
        page_rows: BufferId,
        wp: BufferId,
        gate: BufferId,
        up: BufferId,
        down: BufferId,
        pid: BufferId,
        block: usize,
        fidelity: Fidelity,
        h_bf16: bool,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tx, tpr, twp, tg, tu, td, tp) = (
            self.get(x)?.clone(),
            self.get(page_rows)?.clone(),
            self.get(wp)?.clone(),
            self.get(gate)?.clone(),
            self.get(up)?.clone(),
            self.get(down)?.clone(),
            self.get(pid)?.clone(),
        );
        let h_elem = if h_bf16 { Elem::BF16 } else { Elem::F32 };
        let dense = s
            .moe_grouped_fused(
                &tx, &tpr, &twp, &tg, &tu, &td, &tp, block, fidelity, h_elem, skip,
            )
            .map_err(TtError::from)?;
        Ok(self.insert(dense.into_slots()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hyper_write_norm<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BufferId,
        y: BufferId,
        w: BufferId,
        scale: BufferId,
        streams: usize,
        eps: f32,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let (tx, ty, tw, ts) = (
            self.get(x)?.clone(),
            self.get(y)?.clone(),
            self.get(w)?.clone(),
            self.get(scale)?.clone(),
        );
        let (x_next, xn) = s
            .hyper_write_norm(&tx, &ty, &tw, &ts, streams, eps)
            .map_err(TtError::from)?;
        Ok(vec![self.insert(x_next), self.insert(xn)])
    }

    pub fn sum_norm_add<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        ids: &[BufferId],
        eps: [f32; 2],
        then: Option<Elem>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let t: Vec<_> = ids
            .iter()
            .map(|&id| self.operand(id))
            .collect::<Result<_, _>>()?;
        if t.len() != 4 + usize::from(then.is_some()) {
            return Err(TtError::Device(format!(
                "a stream's sum and norm of {} buffers",
                t.len()
            )));
        }
        let then = then.map(|elem| (&t[4], eps[1], elem));
        let (y, normed) = s
            .sum_norm_add([&t[0], &t[1]], (&t[3], eps[0]), &t[2], then)
            .map_err(TtError::from)?;
        let made = std::iter::once(y).chain(normed);
        Ok(made.map(|t| self.insert_any(t)).collect())
    }

    pub fn grouped_filter<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        ids: &[BufferId],
        shape: GroupedFilter,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let t: Vec<_> = ids
            .iter()
            .map(|&id| self.operand(id))
            .collect::<Result<_, _>>()?;
        let parts = 3 + usize::from(shape.add);
        if t.len() <= parts {
            return Err(TtError::Device(format!(
                "a grouped filter of {} buffers",
                t.len()
            )));
        }
        let out = s
            .grouped_filter(tt_kernels::grouped_filter::Filter {
                parts: &t[parts..].iter().collect::<Vec<_>>(),
                projected: &t[0],
                taps: shape.taps,
                fixed: [&t[1], &t[2]],
                add: shape.add.then(|| &t[3]),
                block: shape.block,
                out: shape.out,
                stack: None,
            })
            .map_err(TtError::from)?;
        Ok(self.insert_any(out))
    }

    pub fn hyper_read_mix<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        m_low: BufferId,
        w_up: BufferId,
        xn: BufferId,
        streams: usize,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tm, tw, tx) = (
            self.get(m_low)?.clone(),
            self.get(w_up)?.clone(),
            self.get(xn)?.clone(),
        );
        let out = s
            .hyper_read_mix(&tm, &tw, &tx, streams, fidelity)
            .map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub fn select_dense<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        slots: BufferId,
        [rows, cols]: [usize; 2],
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Whole tile columns have no padding datums past `cols`; a ragged table's are unknown.
        let pad = match cols % 32 {
            0 => tt_kernels::tensor::Pad::Zero,
            _ => tt_kernels::tensor::Pad::Undefined,
        };
        let table =
            tt_kernels::index::DenseRows::from_slots(self.get(slots)?.clone(), rows, cols, pad)
                .map_err(TtError::from)?;
        let indices = self.get(indices)?.clone();
        let out = s.select_dense(&table, &indices).map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub fn combine_dense<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        slots: BufferId,
        [rows, cols]: [usize; 2],
        picks: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // As [`DramBuffers::select_dense`]: whole tile columns have no padding datums past `cols`.
        let pad = match cols % 32 {
            0 => tt_kernels::tensor::Pad::Zero,
            _ => tt_kernels::tensor::Pad::Undefined,
        };
        let table =
            tt_kernels::index::DenseRows::from_slots(self.get(slots)?.clone(), rows, cols, pad)
                .map_err(TtError::from)?;
        let picks = self.get(picks)?.clone();
        let out = s.combine_dense(&table, &picks).map_err(TtError::from)?;
        Ok(self.insert(out))
    }
}
