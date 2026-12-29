//! The [`Engine`] of a fabric of cards.

use crate::error::TtError;
use crate::server::{
    one_card_unused, unsupported, BlockArg, BufferId, Engine, GenericTraceRun, GroupedFilter,
    InputPayload, MeshEngine, OutputKind, PowArg, SortedBuffers, TraceRun, Zeros,
};
use tt_kernels::index::Repeats;
use tt_kernels::matmul::Fidelity;
use tt_kernels::tensor::{Block, BlockMove, Elem};

impl<T: tt_device::Transport> Engine for MeshEngine<T> {
    fn supports_exact_matmul(&self) -> bool {
        false
    }
    fn math_mode(&self) -> tt_kernels::sfpu::approx::MathMode {
        self.mode
    }
    fn set_math_mode(&mut self, mode: tt_kernels::sfpu::approx::MathMode) -> Result<(), TtError> {
        for chip in &mut self.fabric.chips {
            chip.session().set_math_mode(mode);
        }
        self.mode = mode;
        Ok(())
    }
    fn matmul(&mut self, a: &[f32], b: &[f32], [m, k, n]: [usize; 3]) -> Result<Vec<f32>, TtError> {
        let mut temporary = Vec::new();
        let result = (|| {
            let a = self.upload(a, m, k)?;
            temporary.push(a);
            let b = self.upload(b, k, n)?;
            temporary.push(b);
            let (out, _) = self.matmul_dram(a, false, b, false)?;
            temporary.push(out);
            self.download(out)
        })();
        for t in temporary {
            self.free(t);
        }
        result
    }
    fn full_reduce(
        &mut self,
        values: &[f32],
        [r, c]: [usize; 2],
        mean: bool,
    ) -> Result<f32, TtError> {
        use tt_kernels::sfpu::reduce::{Axis, ReduceOp};
        let mut temporary = Vec::new();
        let result = (|| {
            let input = self.upload(values, r, c)?;
            temporary.push(input);
            let (column, _) = self.reduce(input, ReduceOp::Sum, Axis::Cols, None, false)?;
            temporary.push(column);
            let (mut scalar, _) = self.reduce(column, ReduceOp::Sum, Axis::Rows, None, false)?;
            temporary.push(scalar);
            if mean {
                (scalar, _) = self.eltwise(
                    tt_kernels::sfpu::ops::kind_sfpu::DIV_SCALAR,
                    (r * c) as f32,
                    scalar,
                    None,
                )?;
                temporary.push(scalar);
            }
            Ok(self.download(scalar)?[0])
        })();
        for t in temporary {
            self.free(t);
        }
        result
    }
    fn supports_dram(&self) -> bool {
        true
    }
    fn upload_bf16(&mut self, bits: &[u16], rows: usize, cols: usize) -> Result<BufferId, TtError> {
        self.buffers
            .upload_bf16(self.fabric.chips[0].session(), bits, rows, cols)
    }
    fn download_bf16(&mut self, id: BufferId) -> Result<Vec<u16>, TtError> {
        self.buffers
            .download_bf16(self.fabric.chips[0].session(), id)
    }
    fn cast_float(&mut self, id: BufferId, bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .cast_float(self.fabric.chips[0].session(), id, bf16)
    }
    fn cast_block(&mut self, a: BlockArg, bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .cast_block(self.fabric.chips[0].session(), a, bf16)
    }
    fn pool_bf16(
        &mut self,
        a: BufferId,
        windows: &[Vec<[usize; 2]>],
        divisors: &[usize],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .pool_bf16(self.fabric.chips[0].session(), a, windows, divisors, dims)
    }
    fn upload(&mut self, v: &[f32], rows: usize, cols: usize) -> Result<BufferId, TtError> {
        let b = &mut self.buffers;
        b.upload(self.fabric.chips[0].session(), v, rows, cols)
    }
    fn upload_bfp(
        &mut self,
        v: &[f32],
        rows: usize,
        cols: usize,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let b = &mut self.buffers;
        b.upload_bfp(self.fabric.chips[0].session(), v, rows, cols, format)
    }
    fn upload_bfp_source(
        &mut self,
        source: &dyn tt_kernels::source::RowSource,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let b = &mut self.buffers;
        b.upload_bfp_source(self.fabric.chips[0].session(), source, format)
    }
    fn metadata(
        &mut self,
        bits: &[u32],
        dims: [usize; 2],
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        self.buffers
            .metadata(self.fabric.chips[0].session(), bits, dims, elem)
    }
    fn download(&mut self, id: BufferId) -> Result<Vec<f32>, TtError> {
        let b = &mut self.buffers;
        b.download(self.fabric.chips[0].session(), id)
    }
    fn upload_bits(
        &mut self,
        v: &[u32],
        rows: usize,
        cols: usize,
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let b = &mut self.buffers;
        b.upload_bits(self.fabric.chips[0].session(), v, rows, cols, elem)
    }
    fn download_bits(&mut self, id: BufferId) -> Result<Vec<u32>, TtError> {
        let b = &mut self.buffers;
        b.download_bits(self.fabric.chips[0].session(), id)
    }
    fn free(&mut self, id: BufferId) {
        self.buffers.free(self.fabric.chips[0].session(), id);
    }
    fn matmul_dram(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.buffers.is_bf16(a) || self.buffers.is_bf16(b) {
            if ta || tb {
                return Err(unsupported());
            }
            return self.matmul_bf16_widened(a, b);
        }
        let a = self.buffers.get(a)?.clone();
        let b = self.buffers.get(b)?.clone();
        let out = self
            .fabric
            .matmul_resident(&a, ta, &b, tb, self.route, self.fidelity, self.budget)
            .map_err(TtError::from)?;
        Ok(self.buffers.insert(out))
    }
    fn eltwise(
        &mut self,
        kind: u32,
        scalar: f32,
        a: BufferId,
        b: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.eltwise(self.fabric.chips[0].session(), kind, scalar, a, b)
    }
    fn eltwise_op(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.eltwise_op(self.fabric.chips[0].session(), op, a, b, c)
    }
    fn eltwise_blocks(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.eltwise_blocks(self.fabric.chips[0].session(), op, a, b, c)
    }
    fn rope_blocks(
        &mut self,
        x: BlockArg,
        cos: BlockArg,
        sin: BlockArg,
        head: usize,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.rope_blocks(self.fabric.chips[0].session(), x, cos, sin, head, bf16)
    }
    fn pow(&mut self, x: BufferId, y: PowArg) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.pow(self.fabric.chips[0].session(), x, y)
    }
    fn sum_rows(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.sum_rows(self.fabric.chips[0].session(), a)
    }
    fn reduce(
        &mut self,
        a: BufferId,
        op: tt_kernels::sfpu::reduce::ReduceOp,
        axis: tt_kernels::sfpu::reduce::Axis,
        then: tt_kernels::tensor::ReduceThen,
        reorder: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.reduce(self.fabric.chips[0].session(), a, op, axis, then, reorder)
    }
    fn rms(&mut self, a: BufferId, eps: f32) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.rms(self.fabric.chips[0].session(), a, eps)
    }
    fn l2_clip(
        &mut self,
        a: BufferId,
        eps: f32,
        scale: f32,
        cap: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.l2_clip(self.fabric.chips[0].session(), a, eps, scale, cap)
    }
    fn causal_conv(
        &mut self,
        x: BufferId,
        x_cols: Option<tt_kernels::causal_conv::Cols>,
        state: BufferId,
        taps: BufferId,
        dilation: usize,
        epilogue: tt_kernels::causal_conv::Epilogue,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.causal_conv(
            self.fabric.chips[0].session(),
            x,
            x_cols,
            state,
            taps,
            dilation,
            epilogue,
        )
    }
    fn conv_carry(
        &mut self,
        x: BufferId,
        x_cols: Option<tt_kernels::causal_conv::Cols>,
        state: BufferId,
        index: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.conv_carry(self.fabric.chips[0].session(), x, x_cols, state, index)
    }
    fn softmax_rows(
        &mut self,
        x: BufferId,
        mask: BufferId,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.softmax_rows(self.fabric.chips[0].session(), x, mask, scale)
    }
    fn softmax_short(
        &mut self,
        x: BufferId,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.softmax_short(self.fabric.chips[0].session(), x, scale)
    }
    fn pick_normalize(
        &mut self,
        x: BufferId,
        ids: BufferId,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.pick_normalize(self.fabric.chips[0].session(), x, ids, eps, scale)
    }
    fn sum_products(
        &mut self,
        w: BufferId,
        x: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.sum_products(self.fabric.chips[0].session(), w, x)
    }
    fn top_k_pick_normalize(
        &mut self,
        select: BufferId,
        source: BufferId,
        k: usize,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<[(BufferId, [usize; 2]); 2], TtError> {
        let bufs = &mut self.buffers;
        bufs.top_k_pick_normalize(
            self.fabric.chips[0].session(),
            select,
            source,
            k,
            eps,
            scale,
        )
    }
    fn rms_norm(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.rms_norm(self.fabric.chips[0].session(), a, gamma, eps)
    }
    fn rms_norm_grouped(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        group: usize,
        eps: f32,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        let bufs = &mut self.buffers;
        bufs.rms_norm_grouped(self.fabric.chips[0].session(), a, gamma, group, eps, out)
    }
    fn rms_norm_blocks(
        &mut self,
        src: BufferId,
        rows: usize,
        width: usize,
        at: Vec<[usize; 2]>,
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.rms_norm_blocks(
            self.fabric.chips[0].session(),
            src,
            rows,
            width,
            &at,
            gamma,
            eps,
        )
    }
    fn argmax_row(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.argmax_row(self.fabric.chips[0].session(), a)
    }
    fn top_k_ids(&mut self, a: BufferId, k: usize) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.top_k_ids(self.fabric.chips[0].session(), a, k)
    }
    fn top_k_pairs(
        &mut self,
        a: BufferId,
        of_pairs: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.top_k_pairs(self.fabric.chips[0].session(), a, of_pairs)
    }
    fn top_k_candidates(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.top_k_candidates(self.fabric.chips[0].session(), a)
    }
    fn leave_out(
        &mut self,
        a: BufferId,
        limits: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.leave_out(self.fabric.chips[0].session(), a, limits, k)
    }
    fn wide_top_k_ids(
        &mut self,
        a: BufferId,
        limits: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.wide_top_k_ids(self.fabric.chips[0].session(), a, limits, k)
    }
    fn attention_chosen(
        &mut self,
        buffers: [BufferId; 5],
        shape: tt_kernels::chosen_attention::Shape,
        t: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.attention_chosen(
            self.fabric.chips[0].session(),
            buffers,
            shape,
            t,
            self.fidelity,
            self.budget,
        )
    }
    fn write_blocks(
        &mut self,
        buffers: [BufferId; 3],
        heads: &[[usize; 2]],
        d: usize,
        into: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.write_blocks(self.fabric.chips[0].session(), buffers, heads, d, into)
    }
    fn take_blocks(
        &mut self,
        cache: BufferId,
        ids: BufferId,
        d: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.take_blocks(self.fabric.chips[0].session(), cache, ids, d)
    }
    fn matmul_routed(
        &mut self,
        a: BufferId,
        b: BufferId,
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        let bufs = &mut self.buffers;
        bufs.matmul_routed(
            self.fabric.chips[0].session(),
            a,
            b,
            ids,
            row_k,
            block,
            mode,
            f,
        )
    }
    fn matmul_routed_many(
        &mut self,
        a: BufferId,
        bs: &[BufferId],
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        let bufs = &mut self.buffers;
        bufs.matmul_routed_many(
            self.fabric.chips[0].session(),
            a,
            bs,
            ids,
            row_k,
            block,
            mode,
            f,
        )
    }
    fn matmul_grouped(
        &mut self,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        let bufs = &mut self.buffers;
        bufs.matmul_grouped(
            self.fabric.chips[0].session(),
            a,
            b,
            pid,
            block,
            mode,
            f,
            skip,
        )
    }
    fn matmul_grouped_dense(
        &mut self,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        let bufs = &mut self.buffers;
        bufs.matmul_grouped_dense(
            self.fabric.chips[0].session(),
            a,
            b,
            pid,
            block,
            mode,
            f,
            skip,
        )
    }
    fn moe_grouped_fused(
        &mut self,
        x: BufferId,
        page_rows: BufferId,
        wp: BufferId,
        gate: BufferId,
        up: BufferId,
        down: BufferId,
        pid: BufferId,
        block: usize,
        fidelity: Option<Fidelity>,
        h_bf16: bool,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        let bufs = &mut self.buffers;
        bufs.moe_grouped_fused(
            self.fabric.chips[0].session(),
            x,
            page_rows,
            wp,
            gate,
            up,
            down,
            pid,
            block,
            f,
            h_bf16,
            skip,
        )
    }
    fn hyper_write_norm(
        &mut self,
        x: BufferId,
        y: BufferId,
        w: BufferId,
        scale: BufferId,
        streams: usize,
        eps: f32,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        self.buffers
            .hyper_write_norm(self.fabric.chips[0].session(), x, y, w, scale, streams, eps)
    }
    fn sum_norm_add(
        &mut self,
        ids: &[BufferId],
        eps: [f32; 2],
        then: Option<Elem>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        self.buffers
            .sum_norm_add(self.fabric.chips[0].session(), ids, eps, then)
    }
    fn grouped_filter(
        &mut self,
        ids: &[BufferId],
        shape: GroupedFilter,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .grouped_filter(self.fabric.chips[0].session(), ids, shape)
    }
    fn hyper_read_mix(
        &mut self,
        m_low: BufferId,
        w_up: BufferId,
        xn: BufferId,
        streams: usize,
        fidelity: Option<Fidelity>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        self.buffers
            .hyper_read_mix(self.fabric.chips[0].session(), m_low, w_up, xn, streams, f)
    }
    fn select_dense(
        &mut self,
        slots: BufferId,
        table: [usize; 2],
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.select_dense(self.fabric.chips[0].session(), slots, table, indices)
    }
    fn combine_dense(
        &mut self,
        slots: BufferId,
        table: [usize; 2],
        picks: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.combine_dense(self.fabric.chips[0].session(), slots, table, picks)
    }
    fn route_pages(
        &mut self,
        ids: BufferId,
        experts: usize,
        zeros: Zeros,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let bufs = &mut self.buffers;
        let at = (zeros == Zeros::Halves).then_some(experts / 2);
        bufs.route_pages(
            self.fabric.chips[0].session(),
            ids,
            experts,
            one_card_unused(zeros),
            at,
        )
    }
    fn scan(
        &mut self,
        a: BufferId,
        op: tt_kernels::sfpu::scan::ScanOp,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers.scan(self.fabric.chips[0].session(), a, op)
    }
    fn slice_rows(
        &mut self,
        a: BufferId,
        first: usize,
        rows: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.slice_rows(a, first, rows)
    }
    fn matmul_dram_batched(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let [m, k, n] = mkn;
        if items.is_empty() || mkn.contains(&0) {
            return Err(TtError::Device(
                "mesh batched matmul requires nonempty products".into(),
            ));
        }
        let fits = |id, block: Block, rows, cols| -> Result<(), TtError> {
            let source = self.buffers.get(id)?;
            let [rows, cols] = if block.transposed {
                [cols, rows]
            } else {
                [rows, cols]
            };
            if block.at[0]
                .checked_add(rows)
                .is_none_or(|end| end > source.rows)
                || block.at[1]
                    .checked_add(cols)
                    .is_none_or(|end| end > source.cols)
            {
                return Err(TtError::Device(
                    "mesh batched matrix block is out of bounds".into(),
                ));
            }
            Ok(())
        };
        for &(ba, bb) in items {
            fits(a, ba, m, k)?;
            fits(b, bb, k, n)?;
        }
        let mut temporary = Vec::new();
        let result = (|| {
            let mut outputs = Vec::with_capacity(items.len());
            for &(ba, bb) in items {
                let mapping = |block: Block, rows: usize, cols: usize| {
                    (0..rows)
                        .flat_map(move |r| {
                            (0..cols).map(move |c| {
                                if block.transposed {
                                    [block.at[0] + c, block.at[1] + r]
                                } else {
                                    [block.at[0] + r, block.at[1] + c]
                                }
                            })
                        })
                        .collect::<Vec<_>>()
                };
                let (pa, _) = self.repack(a, &mapping(ba, m, k), [m, k])?;
                temporary.push(pa);
                let (pb, _) = self.repack(b, &mapping(bb, k, n), [k, n])?;
                temporary.push(pb);
                // Every batch product uses the column partitions and resident
                // Ethernet transfers, including the backward products.
                let (out, _) = self.matmul_dram(pa, false, pb, false)?;
                // Retain only outputs across batches. Session defers operand
                // frees until their queued work retires.
                temporary.pop();
                self.free(pb);
                temporary.pop();
                self.free(pa);
                temporary.push(out);
                outputs.push(out);
            }
            let rows = (0..items.len())
                .flat_map(|batch| (0..m).map(move |r| (batch, r)))
                .collect::<Vec<_>>();
            self.gather_rows(&outputs, &rows, n)
        })();
        for id in temporary {
            self.free(id);
        }
        result
    }
    fn copy_blocks(
        &mut self,
        a: BufferId,
        moves: &[BlockMove],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.copy_blocks(self.fabric.chips[0].session(), a, moves, dims)
    }
    fn repack(
        &mut self,
        a: BufferId,
        sources: &[[usize; 2]],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .repack(self.fabric.chips[0].session(), a, sources, dims)
    }
    fn zeros_dram(
        &mut self,
        dims: [usize; 2],
        elem: Elem,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .zeros(self.fabric.chips[0].session(), dims, elem, bf16)
    }
    fn gather_indexed(
        &mut self,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .gather_indexed(self.fabric.chips[0].session(), input, indices)
    }
    fn select_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
        block: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .select_rows(self.fabric.chips[0].session(), table, indices, block)
    }
    fn select_taps(
        &mut self,
        table: BufferId,
        indices: BufferId,
        zero_row: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .select_taps(self.fabric.chips[0].session(), table, indices, zero_row)
    }
    fn repack_many(
        &mut self,
        inputs: &[BufferId],
        sources: &[(usize, [usize; 2])],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .repack_many(self.fabric.chips[0].session(), inputs, sources, dims)
    }

    fn fold_row(
        &mut self,
        a: BufferId,
        dims: [usize; 2],
        fill: u32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .fold_row(self.fabric.chips[0].session(), a, dims, fill)
    }

    fn spread_cols(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers.spread_cols(self.fabric.chips[0].session(), a)
    }

    fn eltwise_spread(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        spread: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .eltwise_spread(self.fabric.chips[0].session(), op, a, b, c, spread)
    }

    fn split_row(
        &mut self,
        a: BufferId,
        s: tt_kernels::tensor::RowSplit,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers.split_row(self.fabric.chips[0].session(), a, s)
    }

    fn read_view(
        &mut self,
        a: BufferId,
        first_col: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers.read_view(a, first_col, rows, cols)
    }

    fn gather_rows(
        &mut self,
        sources: &[BufferId],
        rows: &[(usize, usize)],
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.gather_rows(self.fabric.chips[0].session(), sources, rows, cols)
    }
    fn rows_add(
        &mut self,
        t: BufferId,
        indices: &[usize],
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.rows_add(self.fabric.chips[0].session(), t, indices, value)
    }
    fn select_add_rows(
        &mut self,
        t: BufferId,
        indices: BufferId,
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.select_add_rows(self.fabric.chips[0].session(), t, indices, value)
    }
    fn pick_columns(
        &mut self,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.pick_columns(self.fabric.chips[0].session(), input, indices)
    }
    fn assign_rows(
        &mut self,
        t: BufferId,
        value: BufferId,
        rows: &[(usize, usize)],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.assign_rows(self.fabric.chips[0].session(), t, value, rows)
    }
    fn scatter_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BufferId,
        column: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = &mut self.buffers;
        bufs.scatter_rows(
            self.fabric.chips[0].session(),
            table,
            indices,
            values,
            column,
        )
    }
    fn scatter_rows_into(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
        column: bool,
        repeats: Repeats,
    ) -> Result<(), TtError> {
        let bufs = &mut self.buffers;
        let s = self.fabric.chips[0].session();
        bufs.scatter_rows_into(s, table, indices, values, column, repeats)
    }
    fn scatter_row_segments_into(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
    ) -> Result<(), TtError> {
        let bufs = &mut self.buffers;
        bufs.scatter_row_segments_into(self.fabric.chips[0].session(), table, indices, values)
    }
    fn write_row_runs(
        &mut self,
        table: BufferId,
        src: BufferId,
        runs: &[(usize, usize, usize)],
    ) -> Result<(), TtError> {
        let bufs = &mut self.buffers;
        bufs.write_row_runs(self.fabric.chips[0].session(), table, src, runs)
    }
    fn mesh_execution(&mut self) -> Option<tt_kernels::shard::FabricExecution> {
        Some(self.fabric.execution().clone())
    }
    fn device_traffic(&mut self) -> Option<tt_device::Traffic> {
        Some(self.fabric.chips[0].device().traffic())
    }

    fn sort_planes(
        &mut self,
        a: BufferId,
        spec: tt_kernels::sfpu::sort::Spec,
    ) -> Result<SortedBuffers, TtError> {
        self.buffers
            .sort_planes(self.fabric.chips[0].session(), a, spec)
    }

    fn random_dram(
        &mut self,
        dims: [usize; 2],
        draw: crate::random::Draw,
        base: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .random(self.fabric.chips[0].session(), dims, draw, base)
    }

    fn cast_f16(&mut self, id: BufferId, to_f16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .cast_f16(self.fabric.chips[0].session(), id, to_f16)
    }

    /// Capture a mesh trace (`tt_kernels::mesh_trace`): one session trace per
    /// chip per stretch between Ethernet transfers, and the transfers
    /// themselves, replayed in the capture's order.
    fn begin_trace(&mut self) -> Result<(), TtError> {
        self.fabric.begin_mesh_trace().map_err(TtError::from)
    }
    fn end_trace(&mut self) -> Result<u64, TtError> {
        self.fabric.end_mesh_trace().map_err(TtError::from)
    }
    fn run_trace(
        &mut self,
        trace: u64,
        input: BufferId,
        values: &[f32],
        output: BufferId,
    ) -> Result<TraceRun, TtError> {
        use std::time::Instant;
        // The write waits for what was queued first: that wait is not the
        // write's.
        self.fabric.chips[0]
            .session()
            .sync()
            .map_err(TtError::from)?;
        let t0 = Instant::now();
        self.fabric.chips[0]
            .session()
            .write(self.buffers.get(input)?, values)
            .map_err(TtError::from)?;
        let t1 = Instant::now();
        self.fabric
            .replay_mesh_trace(trace)
            .map_err(TtError::from)?;
        let t2 = Instant::now();
        let output = self
            .buffers
            .download(self.fabric.chips[0].session(), output)?;
        Ok(TraceRun {
            output,
            write: t1 - t0,
            replay: t2 - t1,
            read: t2.elapsed(),
        })
    }
    fn release_trace(&mut self, trace: u64) {
        let _ = self.fabric.release_mesh_trace(trace);
    }
    fn run_generic_trace(
        &mut self,
        trace: u64,
        inputs: &[(BufferId, InputPayload)],
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<GenericTraceRun, TtError> {
        use std::time::Instant;
        self.fabric.chips[0]
            .session()
            .sync()
            .map_err(TtError::from)?;
        let t0 = Instant::now();
        self.buffers
            .write_trace_inputs(self.fabric.chips[0].session(), inputs)?;
        let t1 = Instant::now();
        self.fabric
            .replay_mesh_trace(trace)
            .map_err(TtError::from)?;
        let t2 = Instant::now();
        let out_data = self
            .buffers
            .read_trace_outputs(self.fabric.chips[0].session(), outputs)?;
        Ok(GenericTraceRun {
            outputs: out_data,
            write: t1 - t0,
            replay: t2 - t1,
            read: t2.elapsed(),
        })
    }
}
