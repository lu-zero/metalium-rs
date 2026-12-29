//! Attention, the delta rule and the short convolution.

use crate::error::TtError;
use crate::server::{BoundedSegment, BufferId, DramBuffers};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::Session;

impl DramBuffers {
    #[allow(clippy::too_many_arguments)]
    pub fn delta_rule<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        operands: [BufferId; 6],
        in_place: bool,
        items: &[tt_kernels::delta_rule::Item],
        out: [usize; 2],
        dims: [usize; 2],
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let t = operands
            .iter()
            .map(|&id| self.get(id).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        let refs = [&t[0], &t[1], &t[2], &t[3], &t[4], &t[5]];
        let (o, fresh) = s
            .delta_rule_with(
                refs,
                in_place.then_some(&t[0]),
                items,
                out,
                dims,
                route,
                fidelity,
                budget,
            )
            .map_err(TtError::from)?;
        let mut made = vec![self.insert(o)];
        made.extend(fresh.map(|f| self.insert(f)));
        Ok(made)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn delta_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        operands: [BufferId; 8],
        in_place: bool,
        items: &[tt_kernels::delta_blocks::Item],
        out: [usize; 2],
        dims: [usize; 2],
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let t = operands
            .iter()
            .map(|&id| self.get(id).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        let refs: [&_; 8] = std::array::from_fn(|i| &t[i]);
        let (o, fresh) = s
            .delta_blocks_with(
                refs,
                in_place.then_some(&t[0]),
                items,
                out,
                dims,
                route,
                fidelity,
                budget,
            )
            .map_err(TtError::from)?;
        let mut made = vec![self.insert(o)];
        made.extend(fresh.map(|f| self.insert(f)));
        Ok(made)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn delta_blocks_raw<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        operands: [BufferId; 6],
        in_place: bool,
        dims: [usize; 4],
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let t = operands
            .iter()
            .map(|&id| self.get(id).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        let refs: [&_; 6] = std::array::from_fn(|i| &t[i]);
        let (o, fresh) = s
            .delta_blocks_raw_with(
                refs,
                in_place.then_some(&t[0]),
                dims,
                route,
                fidelity,
                budget,
            )
            .map_err(TtError::from)?;
        let mut made = vec![self.insert(o)];
        made.extend(fresh.map(|f| self.insert(f)));
        Ok(made)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        [q, k, v, mask]: [BufferId; 4],
        items: &[tt_kernels::attention::Item],
        place: tt_kernels::attention::Placement,
        dims: [usize; 4],
        scale: f32,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        sinks: Option<[BufferId; 2]>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tq, tm) = (self.get(q)?.clone(), self.get(mask)?.clone());
        // BF16 keys and values (a BF16 KV cache) are read as they lie.
        let (tk, tv) = (self.operand(k)?, self.operand(v)?);
        let extra = match sinks {
            Some([bias, sink]) => Some((self.get(bias)?.clone(), self.get(sink)?.clone())),
            None => None,
        };
        let c = s
            .attention_rows_with(
                &tq,
                &tk,
                &tv,
                &tm,
                items,
                place,
                dims,
                scale,
                route,
                fidelity,
                budget,
                extra
                    .as_ref()
                    .map(|(bias, sink)| tt_kernels::attention::Sinks { bias, sink }),
            )
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn attention_chosen<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        [q, k, v, ids, skip]: [BufferId; 5],
        shape: tt_kernels::chosen_attention::Shape,
        t: usize,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tq, ti, ts) = (
            self.get(q)?.clone(),
            self.get(ids)?.clone(),
            self.get(skip)?.clone(),
        );
        let (tk, tv) = (self.operand(k)?, self.operand(v)?);
        // Each position's row of every query head's.
        let heads = shape.kv * shape.per;
        let rows: Vec<u32> = (0..t * heads)
            .map(|i| (i % heads * t + i / heads) as u32)
            .collect();
        let rows = s
            .metadata(&rows, [t, heads], tt_kernels::tensor::Elem::I32)
            .map_err(TtError::from)?;
        let of = tt_kernels::chosen_attention::Operands {
            q: &tq,
            k: &tk,
            v: &tv,
            ids: &ti,
            skip: &ts,
            rows: &rows,
        };
        let c = s.attention_chosen(of, &shape, fidelity, budget);
        s.free(rows).map_err(TtError::from)?;
        Ok(self.insert(c.map_err(TtError::from)?))
    }

    pub fn write_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        [cache, positions, values]: [BufferId; 3],
        heads: &[[usize; 2]],
        d: usize,
        into: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tc, tv) = (self.operand(cache)?, self.operand(values)?);
        let at = self.get(positions)?.clone();
        if into {
            s.write_blocks(&tc, &at, &tv, heads, d)
                .map_err(TtError::from)?;
            return Ok((cache, [tc.rows, tc.cols]));
        }
        let copy = s.copy(&tc).map_err(TtError::from)?;
        if let Err(e) = s.write_blocks(&copy, &at, &tv, heads, d) {
            let _ = s.free(copy);
            return Err(e.into());
        }
        Ok(self.insert_any(copy))
    }

    pub fn take_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        cache: BufferId,
        ids: BufferId,
        d: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tc, ti) = (self.operand(cache)?, self.get(ids)?.clone());
        let c = s.take_blocks(&tc, &ti, d).map_err(TtError::from)?;
        Ok(self.insert_any(c))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_online<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        [q, k, v, mask]: [BufferId; 4],
        chains: &[tt_kernels::attention::OnlineChain],
        dims: [usize; 3],
        rows: usize,
        scale: f32,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tq, tm) = (self.get(q)?.clone(), self.get(mask)?.clone());
        // BF16 keys and values (a BF16 KV cache) are read as they lie.
        let (tk, tv) = (self.operand(k)?, self.operand(v)?);
        let c = s
            .attention_online(
                &tq, &tk, &tv, &tm, chains, dims, rows, scale, fidelity, budget,
            )
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_bounded<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        q: BufferId,
        segments: &[BoundedSegment],
        chains: &[tt_kernels::attention_bounded::Chain],
        dims: [usize; 3],
        out: [usize; 2],
        scale: f32,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let tq = self.get(q)?.clone();
        // Keys, values and bias are read as they lie, BF16 as BF16.
        let operands = segments
            .iter()
            .map(|&(k, v, bias)| {
                let bias = bias
                    .map(|(b, by)| Ok::<_, TtError>((self.operand(b)?, by)))
                    .transpose()?;
                Ok((self.operand(k)?, self.operand(v)?, bias))
            })
            .collect::<Result<Vec<_>, TtError>>()?;
        let segments: Vec<_> = operands
            .iter()
            .map(|(k, v, bias)| tt_kernels::attention_bounded::Segment {
                k,
                v,
                bias: bias.as_ref().map(|(b, by)| (b, *by)),
            })
            .collect();
        let c = s
            .attention_bounded(&tq, &segments, chains, dims, out, scale, fidelity, budget)
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_partials<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        [q, k, v, mask, bias]: [BufferId; 5],
        items: &[tt_kernels::attention::BlockItem],
        index: Option<(BufferId, usize)>,
        dims: [usize; 4],
        layout: [usize; 2],
        rows: usize,
        scale: f32,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tq, tm, tb) = (
            self.get(q)?.clone(),
            self.get(mask)?.clone(),
            self.get(bias)?.clone(),
        );
        let ix = match index {
            Some((id, bound)) => Some((self.get(id)?.clone(), bound)),
            None => None,
        };
        // BF16 keys and values (a BF16 KV cache) are read as they lie.
        let (tk, tv) = (self.operand(k)?, self.operand(v)?);
        let c = s
            .attention_partials(
                &tq,
                &tk,
                &tv,
                &tm,
                &tb,
                items,
                ix.as_ref().map(|(t, b)| (t, *b)),
                dims,
                layout,
                rows,
                scale,
                fidelity,
                budget,
            )
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BufferId,
        x_cols: Option<tt_kernels::causal_conv::Cols>,
        state: BufferId,
        taps: BufferId,
        dilation: usize,
        epilogue: tt_kernels::causal_conv::Epilogue,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tx, ts, tw) = (
            self.get(x)?.clone(),
            self.get(state)?.clone(),
            self.get(taps)?.clone(),
        );
        let c = s
            .causal_conv_cols(&tx, x_cols, &ts, &tw, dilation, epilogue)
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn conv_carry<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BufferId,
        x_cols: Option<tt_kernels::causal_conv::Cols>,
        state: BufferId,
        index: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tx, ts, ti) = (
            self.get(x)?.clone(),
            self.get(state)?.clone(),
            self.get(index)?.clone(),
        );
        let c = s.conv_carry(&tx, x_cols, &ts, &ti).map_err(TtError::from)?;
        Ok(self.insert(c))
    }
}
