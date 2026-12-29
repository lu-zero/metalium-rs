//! The delta rule and its blocks.

use tt_device::Transport;

use crate::matmul::{Fidelity, SrcRoute};
use crate::session::Session;
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// The Gated DeltaNet's delta rule for one token over `items`' value heads, as one op
    /// ([`crate::delta_rule::delta_rule`]): each head's output row into the returned
    /// `[out_rows, out_cols]` F32 tensor (padding undefined), its state into `s_out` where given
    /// (`s` itself, in place), else into a new tensor, returned second. One head a job, a unit a
    /// head while there are units.
    #[allow(clippy::too_many_arguments)]
    pub fn delta_rule_with(
        &mut self,
        operands: [&DramTensor; 6],
        s_out: Option<&DramTensor>,
        items: &[crate::delta_rule::Item],
        out_dims: [usize; 2],
        dims: [usize; 2],
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<(DramTensor, Option<DramTensor>), TensorError> {
        let [kd, vd] = dims;
        let work = items.len() * 3 * (kd / 32) * (vd / 32);
        let units = self.spread_for(work).min(items.len()).max(1);
        let (work, fresh) = self.dram_state().and_then(|s| {
            crate::delta_rule::delta_rule(
                &mut s.alloc,
                operands,
                s_out,
                items,
                out_dims,
                dims,
                route,
                fidelity,
            )
        })?;
        let units = units.min(work.jobs.len()).max(1);
        // Three products a token and head, `k S`, `q S` and `k^T d`: `2 kd vd` each.
        let tokens: usize = items.iter().map(|it| it.tokens.len()).sum();
        self.note_flops(6 * tokens as u64 * kd as u64 * vd as u64, Some(fidelity));
        let out = self.execute_on(work, units, budget)?;
        out.set_pad(tensor::Pad::Undefined);
        if let Some(t) = &fresh {
            t.set_pad(tensor::Pad::Undefined);
        }
        Ok((out, fresh))
    }

    /// The chunkwise delta rule's in-order part over `items`' value heads and blocks, as one op
    /// ([`crate::delta_blocks::delta_blocks`]): each block's outputs into whole tiles of the returned
    /// `[out_rows, out_cols]` F32 tensor (padding undefined), each head's state into `s_out` where
    /// given (`s` itself, in place), else into a new tensor, returned second. `operands` are
    /// `[s, w, u, qg, p, kdt, gamma, a]`, `w` and `u` the right-hand sides the op solves `W` and `U`
    /// from. A head's value columns may be split over several jobs
    /// ([`crate::delta_blocks::slices`]: as many as divide its tiles while every job has a unit),
    /// each job a slice's state, `U` and outputs, bit for bit the head's own columns there.
    #[allow(clippy::too_many_arguments)]
    pub fn delta_blocks_with(
        &mut self,
        operands: [&DramTensor; 8],
        s_out: Option<&DramTensor>,
        items: &[crate::delta_blocks::Item],
        out_dims: [usize; 2],
        dims: [usize; 2],
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<(DramTensor, Option<DramTensor>), TensorError> {
        let [kd, vd] = dims;
        let work = items.len() * 3 * (kd / 32) * (vd / 32);
        let spread = self.spread_for(work).max(1);
        let n = crate::delta_blocks::slices(items.len(), [kd, vd], spread);
        let items = &crate::delta_blocks::sliced(items, vd, n)[..];
        let dims = [kd, vd / n];
        let units = spread.min(items.len()).max(1);
        let (work, fresh) = self.dram_state().and_then(|s| {
            crate::delta_blocks::delta_blocks(
                &mut s.alloc,
                operands,
                s_out,
                items,
                out_dims,
                dims,
                route,
                fidelity,
            )
        })?;
        let units = units.min(work.jobs.len()).max(1);
        // Four products a block and job, `W S`, `Qg S`, `P V'` and `Kd^T V'`: `2 32 kd vd` each
        // but `P V'`'s `2 32 32 vd` (`vd` a job's); the forward substitution's
        // `2 (32 31 / 2) (kd + vd)` beside them (on the SFPU).
        let blocks: usize = items.iter().map(|it| it.blocks.len()).sum();
        let b = crate::delta_blocks::BLOCK as u64;
        let (kd, jvd) = (kd as u64, dims[1] as u64);
        self.note_flops(blocks as u64 * 2 * b * jvd * (3 * kd + b), Some(fidelity));
        self.note_flops(blocks as u64 * b * (b - 1) * (kd + jvd), None);
        let out = self.execute_on(work, units, budget)?;
        out.set_pad(tensor::Pad::Undefined);
        if let Some(t) = &fresh {
            t.set_pad(tensor::Pad::Undefined);
        }
        Ok((out, fresh))
    }

    /// The fused L1-resident chunkwise delta rule starting directly from token-major
    /// `[s, q, k, v, g, beta]` and writing token-major `[T, vh * vd_full]`
    /// ([`crate::delta_blocks::delta_blocks_raw`]). `T` need not be whole blocks: the last block's
    /// missing rows are rows of zeros, bit for bit (`step428_delta_wy_raw`).
    #[allow(clippy::too_many_arguments)]
    pub fn delta_blocks_raw_with(
        &mut self,
        operands: [&DramTensor; 6],
        s_out: Option<&DramTensor>,
        dims: [usize; 4],
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<(DramTensor, Option<DramTensor>), TensorError> {
        let [kh, vh, kd, vd] = dims;
        let _ = kh;
        let work_est = vh * 3 * (kd / 32) * (vd / 32);
        let spread = self.spread_for(work_est).max(1);
        let nb = operands[1].rows.div_ceil(crate::delta_blocks::BLOCK);
        // Rows short of a block: the block's rest decays by `exp(0)` and writes nothing, as zeros in
        // every operand say. The op then reads and writes whole tiles, the result's rest undefined.
        let t_rows = operands[1].rows;
        // Operands of unlike rows are refused below.
        if t_rows % crate::delta_blocks::BLOCK != 0
            && operands[1..].iter().all(|t| t.rows == t_rows)
        {
            let mut copies: Vec<Option<DramTensor>> = Vec::with_capacity(5);
            for t in &operands[1..] {
                match self.meet(t, tensor::PadNeed::Zero) {
                    Ok(met) => copies.push(met),
                    Err(e) => {
                        for t in copies.into_iter().flatten() {
                            let _ = self.free(t);
                        }
                        return Err(e);
                    }
                }
            }
            let whole = nb * crate::delta_blocks::BLOCK;
            let made = (operands[1..].iter().zip(&copies))
                .map(|(&t, met)| {
                    let t = met.as_ref().unwrap_or(t);
                    t.tiles_view(whole, t.cols)
                })
                .collect::<Result<Vec<_>, _>>()
                .and_then(|v| {
                    let met = std::array::from_fn(|i| match i {
                        0 => operands[0],
                        _ => &v[i - 1],
                    });
                    self.delta_blocks_raw_with(met, s_out, dims, route, fidelity, budget)
                });
            for t in copies.into_iter().flatten() {
                self.free(t)?;
            }
            let (out, fresh) = made?;
            let cols = out.cols;
            return Ok((out.into_tiles(t_rows, cols)?, fresh));
        }
        let split = crate::delta_blocks::slices(vh, [kd, vd], spread);
        let job_vd = vd / split;
        if crate::delta_blocks::split_pays(nb, vh * split, spread)
            && crate::delta_blocks::fits_split([kd, vd], job_vd)
        {
            return self.delta_blocks_split(operands, s_out, dims, route, fidelity, spread, budget);
        }
        let (work, fresh) = self.dram_state().and_then(|s| {
            crate::delta_blocks::delta_blocks_raw(
                &mut s.alloc,
                operands,
                s_out,
                dims,
                route,
                fidelity,
                spread,
            )
        })?;
        let units = spread.min(work.jobs.len()).max(1);
        let b = crate::delta_blocks::BLOCK as u64;
        let (kd_u, jvd) = (kd as u64, (vd / split) as u64);
        let jobs = (vh * split) as u64;
        self.note_flops(
            jobs * nb as u64 * 2 * b * (jvd * (3 * kd_u + b) + b * kd_u),
            Some(fidelity),
        );
        self.note_flops(jobs * nb as u64 * b * (b - 1) * (kd_u + jvd), None);
        let out = self.execute_on(work, units, budget)?;
        out.set_pad(tensor::Pad::Undefined);
        if let Some(t) = &fresh {
            t.set_pad(tensor::Pad::Undefined);
        }
        Ok((out, fresh))
    }

    /// [`Session::delta_blocks_raw_with`] as two ops, bit for bit
    /// ([`crate::delta_blocks::delta_blocks_split`]).
    #[allow(clippy::too_many_arguments)]
    fn delta_blocks_split(
        &mut self,
        operands: [&DramTensor; 6],
        s_out: Option<&DramTensor>,
        dims: [usize; 4],
        route: SrcRoute,
        fidelity: Fidelity,
        spread: usize,
        budget: u64,
    ) -> Result<(DramTensor, Option<DramTensor>), TensorError> {
        let crate::delta_blocks::SplitWork {
            wide,
            wide_desc,
            recurrence,
            recurrence_planned,
            fresh,
            between,
        } = self.dram_state().and_then(|s| {
            crate::delta_blocks::delta_blocks_split(
                &mut s.alloc,
                operands,
                s_out,
                dims,
                route,
                fidelity,
                spread,
            )
        })?;
        let [_, vh, kd, vd] = dims.map(|d| d as u64);
        let b = crate::delta_blocks::BLOCK as u64;
        let blocks = vh * operands[1].rows as u64 / b;
        // `A` and `P`; then `W S`, the outputs and `Kd^T V'`.
        self.note_flops(blocks * 2 * b * (2 * b * kd), Some(fidelity));
        self.note_flops(blocks * b * (b - 1) * (kd + vd), None);
        let units = wide.len();
        let first = self.submit_jobs_on(wide, wide_desc, units, budget);
        self.note_flops(blocks * 2 * b * vd * (3 * kd + b), Some(fidelity));
        let units = spread.min(recurrence.jobs.len()).max(1);
        first?;
        crate::l1::note_planned(recurrence_planned);
        let out = self.execute_on(recurrence, units, budget)?;
        self.free(between)?;
        for t in [Some(&out), fresh.as_ref()].into_iter().flatten() {
            t.set_pad(tensor::Pad::Undefined);
        }
        Ok((out, fresh))
    }
}
