//! The [`Engine`] of one card: each op on its session and its buffers.

use crate::error::TtError;
use crate::server::{
    one_card_unused, unsupported, BlockArg, BoundedSegment, BufferId, CardEngine, DramBuffers,
    Engine, EngineSnapshot, GenericTraceRun, GroupedFilter, InputPayload, OutputKind, PowArg,
    RowGroup, SessionSlot, SortedBuffers, TraceRun, Zeros,
};
use crate::MatmulMode;
use tt_kernels::index::Repeats;
use tt_kernels::matmul::Fidelity;
use tt_kernels::matrix_eltwise::ElementwiseMode;
use tt_kernels::session::{BatchedLayout, Session};
use tt_kernels::tensor::{Block, BlockMove, Elem};

impl<S, T> Engine for CardEngine<S>
where
    T: tt_device::Transport,
    S: std::ops::DerefMut<Target = Session<T>> + SessionSlot,
{
    fn claim_thread(&mut self) {
        self.session.claim_thread();
    }
    fn mesh_group(&mut self) -> Option<&mut dyn crate::mesh_group::GroupOps> {
        self.session.mesh_group()
    }
    fn usable(&mut self) -> Result<(), TtError> {
        if let Some(why) = self.session.broken() {
            return Err(TtError::Device(why.into()));
        }
        SessionSlot::usable(&mut self.session)
    }
    fn matmul_mode(&self) -> MatmulMode {
        self.matmul
    }
    fn elementwise_mode(&self) -> ElementwiseMode {
        self.buffers
            .as_ref()
            .map_or(ElementwiseMode::Sfpu, DramBuffers::elementwise_mode)
    }
    fn math_mode(&self) -> tt_kernels::sfpu::approx::MathMode {
        self.session.math_mode()
    }
    fn set_math_mode(&mut self, mode: tt_kernels::sfpu::approx::MathMode) -> Result<(), TtError> {
        self.session.set_math_mode(mode);
        Ok(())
    }
    fn pool_bf16(
        &mut self,
        a: BufferId,
        windows: &[Vec<[usize; 2]>],
        divisors: &[usize],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers.as_mut().ok_or_else(unsupported)?.pool_bf16(
            &mut *self.session,
            a,
            windows,
            divisors,
            dims,
        )
    }
    fn upload_bf16(&mut self, bits: &[u16], rows: usize, cols: usize) -> Result<BufferId, TtError> {
        self.buffers.as_mut().ok_or_else(unsupported)?.upload_bf16(
            &mut *self.session,
            bits,
            rows,
            cols,
        )
    }
    fn download_bf16(&mut self, id: BufferId) -> Result<Vec<u16>, TtError> {
        self.buffers
            .as_mut()
            .ok_or_else(unsupported)?
            .download_bf16(&mut *self.session, id)
    }
    fn cast_float(&mut self, id: BufferId, bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .as_mut()
            .ok_or_else(unsupported)?
            .cast_float(&mut *self.session, id, bf16)
    }
    fn cast_block(&mut self, a: BlockArg, bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .as_mut()
            .ok_or_else(unsupported)?
            .cast_block(&mut *self.session, a, bf16)
    }
    fn cast_bfp(
        &mut self,
        id: BufferId,
        format: Option<tt_kernels::bfp::BfpFormat>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .as_mut()
            .ok_or_else(unsupported)?
            .cast_bfp(&mut *self.session, id, format)
    }
    fn cast_bf16_storage(
        &mut self,
        id: BufferId,
        store: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .as_mut()
            .ok_or_else(unsupported)?
            .cast_bf16_storage(&mut *self.session, id, store)
    }
    fn matmul(&mut self, a: &[f32], b: &[f32], mkn: [usize; 3]) -> Result<Vec<f32>, TtError> {
        Ok(self
            .session
            .matmul(a, b, mkn, self.route, self.fidelity, self.budget)?)
    }
    fn supports_dram(&self) -> bool {
        self.buffers.is_some()
    }
    fn upload(&mut self, v: &[f32], rows: usize, cols: usize) -> Result<BufferId, TtError> {
        let b = self.buffers.as_mut().ok_or_else(unsupported)?;
        b.upload(&mut *self.session, v, rows, cols)
    }
    fn upload_bfp(
        &mut self,
        v: &[f32],
        rows: usize,
        cols: usize,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let b = self.buffers.as_mut().ok_or_else(unsupported)?;
        b.upload_bfp(&mut *self.session, v, rows, cols, format)
    }
    fn upload_bfp_source(
        &mut self,
        source: &dyn tt_kernels::source::RowSource,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let b = self.buffers.as_mut().ok_or_else(unsupported)?;
        b.upload_bfp_source(&mut *self.session, source, format)
    }
    fn metadata(
        &mut self,
        bits: &[u32],
        dims: [usize; 2],
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let b = self.buffers.as_mut().ok_or_else(unsupported)?;
        b.metadata(&mut *self.session, bits, dims, elem)
    }
    fn download(&mut self, id: BufferId) -> Result<Vec<f32>, TtError> {
        let b = self.buffers.as_mut().ok_or_else(unsupported)?;
        b.download(&mut *self.session, id)
    }
    fn upload_bits(
        &mut self,
        v: &[u32],
        rows: usize,
        cols: usize,
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let b = self.buffers.as_mut().ok_or_else(unsupported)?;
        b.upload_bits(&mut *self.session, v, rows, cols, elem)
    }
    fn download_bits(&mut self, id: BufferId) -> Result<Vec<u32>, TtError> {
        let b = self.buffers.as_mut().ok_or_else(unsupported)?;
        b.download_bits(&mut *self.session, id)
    }
    fn free(&mut self, id: BufferId) {
        if let Some(b) = self.buffers.as_mut() {
            b.free(&mut *self.session, id);
        }
    }
    fn place_split(
        &mut self,
        id: BufferId,
        dim: usize,
        segments: &[(usize, usize)],
    ) -> Result<(), TtError> {
        match self.buffers.as_mut() {
            Some(b) => b.place_split(&mut *self.session, id, dim, segments),
            None if dim == 0 && crate::tp::row_parallel_halves()? => Err(TtError::unsupported(
                "TT_ROW_PARALLEL=halves needs resident storage (a weight held as two `K` halves)",
            )),
            None => Ok(()),
        }
    }
    fn matmul_dram(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul(
            &mut *self.session,
            a,
            ta,
            b,
            tb,
            self.route,
            self.fidelity,
            self.budget,
        )
    }
    fn matmul_dram_as(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul_as(
            &mut *self.session,
            a,
            ta,
            b,
            tb,
            self.route,
            self.fidelity,
            self.budget,
            out,
        )
    }
    fn matmul_dram_at(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul(
            &mut *self.session,
            a,
            ta,
            b,
            tb,
            self.route,
            fidelity,
            self.budget,
        )
    }
    fn matmul_dram_batched_at(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul_batched(
            &mut *self.session,
            a,
            b,
            items,
            mkn,
            self.route,
            fidelity,
            self.budget,
            BatchedLayout::STACKED,
        )
    }
    fn eltwise(
        &mut self,
        kind: u32,
        scalar: f32,
        a: BufferId,
        b: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.eltwise(&mut *self.session, kind, scalar, a, b)
    }
    fn eltwise_op(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.eltwise_op(&mut *self.session, op, a, b, c)
    }
    fn eltwise_blocks(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.eltwise_blocks(&mut *self.session, op, a, b, c)
    }
    fn eltwise_op_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.eltwise_op_as(&mut *self.session, op, a, b, c, bf16.then_some(Elem::BF16))
    }
    fn eltwise_blocks_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.eltwise_blocks_as(&mut *self.session, op, a, b, c, bf16.then_some(Elem::BF16))
    }
    fn rope_blocks(
        &mut self,
        x: BlockArg,
        cos: BlockArg,
        sin: BlockArg,
        head: usize,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.rope_blocks(&mut *self.session, x, cos, sin, head, bf16)
    }
    fn pow(&mut self, x: BufferId, y: PowArg) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.pow(&mut *self.session, x, y)
    }
    fn sum_rows(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.sum_rows(&mut *self.session, a)
    }
    fn reduce(
        &mut self,
        a: BufferId,
        op: tt_kernels::sfpu::reduce::ReduceOp,
        axis: tt_kernels::sfpu::reduce::Axis,
        then: tt_kernels::tensor::ReduceThen,
        reorder: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.reduce(&mut *self.session, a, op, axis, then, reorder)
    }
    fn rms(&mut self, a: BufferId, eps: f32) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.rms(&mut *self.session, a, eps)
    }
    fn l2_clip(
        &mut self,
        a: BufferId,
        eps: f32,
        scale: f32,
        cap: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.l2_clip(&mut *self.session, a, eps, scale, cap)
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
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.causal_conv(
            &mut *self.session,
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
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.conv_carry(&mut *self.session, x, x_cols, state, index)
    }
    fn softmax_rows(
        &mut self,
        x: BufferId,
        mask: BufferId,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.softmax_rows(&mut *self.session, x, mask, scale)
    }
    fn softmax_short(
        &mut self,
        x: BufferId,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.softmax_short(&mut *self.session, x, scale)
    }
    fn pick_normalize(
        &mut self,
        x: BufferId,
        ids: BufferId,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.pick_normalize(&mut *self.session, x, ids, eps, scale)
    }
    fn sum_products(
        &mut self,
        w: BufferId,
        x: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.sum_products(&mut *self.session, w, x)
    }
    fn top_k_pick_normalize(
        &mut self,
        select: BufferId,
        source: BufferId,
        k: usize,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<[(BufferId, [usize; 2]); 2], TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.top_k_pick_normalize(&mut *self.session, select, source, k, eps, scale)
    }
    fn rms_norm(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.rms_norm(&mut *self.session, a, gamma, eps)
    }
    fn rms_norm_as(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        bufs.rms_norm_as(&mut *self.session, a, gamma, eps, out)
    }
    fn rms_norm_grouped(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        group: usize,
        eps: f32,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        bufs.rms_norm_grouped(&mut *self.session, a, gamma, group, eps, out)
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
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.rms_norm_blocks(&mut *self.session, src, rows, width, &at, gamma, eps)
    }
    fn argmax_row(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.argmax_row(&mut *self.session, a)
    }
    fn top_k_ids(&mut self, a: BufferId, k: usize) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.top_k_ids(&mut *self.session, a, k)
    }
    fn top_k_pairs(
        &mut self,
        a: BufferId,
        of_pairs: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.top_k_pairs(&mut *self.session, a, of_pairs)
    }
    fn top_k_candidates(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.top_k_candidates(&mut *self.session, a)
    }
    fn leave_out(
        &mut self,
        a: BufferId,
        limits: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.leave_out(&mut *self.session, a, limits, k)
    }
    fn wide_top_k_ids(
        &mut self,
        a: BufferId,
        limits: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.wide_top_k_ids(&mut *self.session, a, limits, k)
    }
    fn attention_chosen(
        &mut self,
        buffers: [BufferId; 5],
        shape: tt_kernels::chosen_attention::Shape,
        t: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.attention_chosen(
            &mut *self.session,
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
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.write_blocks(&mut *self.session, buffers, heads, d, into)
    }
    fn take_blocks(
        &mut self,
        cache: BufferId,
        ids: BufferId,
        d: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.take_blocks(&mut *self.session, cache, ids, d)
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
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul_routed(&mut *self.session, a, b, ids, row_k, block, mode, f)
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
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul_routed_many(&mut *self.session, a, bs, ids, row_k, block, mode, f)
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
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul_grouped(&mut *self.session, a, b, pid, block, mode, f, skip)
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
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul_grouped_dense(&mut *self.session, a, b, pid, block, mode, f, skip)
    }
    fn select_dense(
        &mut self,
        slots: BufferId,
        table: [usize; 2],
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.select_dense(&mut *self.session, slots, table, indices)
    }
    fn combine_dense(
        &mut self,
        slots: BufferId,
        table: [usize; 2],
        picks: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.combine_dense(&mut *self.session, slots, table, picks)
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
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.moe_grouped_fused(
            &mut *self.session,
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
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.hyper_write_norm(&mut *self.session, x, y, w, scale, streams, eps)
    }
    fn sum_norm_add(
        &mut self,
        ids: &[BufferId],
        eps: [f32; 2],
        then: Option<Elem>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.sum_norm_add(&mut *self.session, ids, eps, then)
    }
    fn grouped_filter(
        &mut self,
        ids: &[BufferId],
        shape: GroupedFilter,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.grouped_filter(&mut *self.session, ids, shape)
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
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.hyper_read_mix(&mut *self.session, m_low, w_up, xn, streams, f)
    }
    fn route_pages(
        &mut self,
        ids: BufferId,
        experts: usize,
        zeros: Zeros,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        let at = (zeros == Zeros::Halves).then_some(experts / 2);
        bufs.route_pages(&mut *self.session, ids, experts, one_card_unused(zeros), at)
    }
    fn scan(
        &mut self,
        a: BufferId,
        op: tt_kernels::sfpu::scan::ScanOp,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .as_mut()
            .ok_or_else(unsupported)?
            .scan(&mut *self.session, a, op)
    }
    fn slice_rows(
        &mut self,
        a: BufferId,
        first: usize,
        rows: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.slice_rows(a, first, rows)
    }
    fn matmul_dram_batched(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul_batched(
            &mut *self.session,
            a,
            b,
            items,
            mkn,
            self.route,
            self.fidelity,
            self.budget,
            BatchedLayout::STACKED,
        )
    }
    fn supports_batched_layout(&self) -> bool {
        self.buffers.is_some()
    }
    fn matmul_dram_batched_layout(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        layout: BatchedLayout,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.matmul_batched(
            &mut *self.session,
            a,
            b,
            items,
            mkn,
            self.route,
            self.fidelity,
            self.budget,
            layout,
        )
    }
    fn delta_blocks(
        &mut self,
        operands: [BufferId; 8],
        in_place: bool,
        items: &[tt_kernels::delta_blocks::Item],
        out: [usize; 2],
        dims: [usize; 2],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.delta_blocks(
            &mut *self.session,
            operands,
            in_place,
            items,
            out,
            dims,
            self.route,
            self.fidelity,
            self.budget,
        )
    }
    fn delta_blocks_raw(
        &mut self,
        operands: [BufferId; 6],
        in_place: bool,
        dims: [usize; 4],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.delta_blocks_raw(
            &mut *self.session,
            operands,
            in_place,
            dims,
            self.route,
            self.fidelity,
            self.budget,
        )
    }
    fn delta_rule(
        &mut self,
        operands: [BufferId; 6],
        in_place: bool,
        items: &[tt_kernels::delta_rule::Item],
        out: [usize; 2],
        dims: [usize; 2],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.delta_rule(
            &mut *self.session,
            operands,
            in_place,
            items,
            out,
            dims,
            self.route,
            self.fidelity,
            self.budget,
        )
    }
    fn attention_rows(
        &mut self,
        buffers: [BufferId; 4],
        items: &[tt_kernels::attention::Item],
        place: tt_kernels::attention::Placement,
        dims: [usize; 4],
        scale: f32,
        sinks: Option<[BufferId; 2]>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.attention_rows(
            &mut *self.session,
            buffers,
            items,
            place,
            dims,
            scale,
            self.route,
            self.fidelity,
            self.budget,
            sinks,
        )
    }
    fn attention_bounded(
        &mut self,
        q: BufferId,
        segments: &[BoundedSegment],
        chains: &[tt_kernels::attention_bounded::Chain],
        dims: [usize; 3],
        out: [usize; 2],
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.attention_bounded(
            &mut *self.session,
            q,
            segments,
            chains,
            dims,
            out,
            scale,
            self.fidelity,
            self.budget,
        )
    }
    fn attention_online(
        &mut self,
        buffers: [BufferId; 4],
        chains: &[tt_kernels::attention::OnlineChain],
        dims: [usize; 3],
        rows: usize,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.attention_online(
            &mut *self.session,
            buffers,
            chains,
            dims,
            rows,
            scale,
            self.fidelity,
            self.budget,
        )
    }
    fn attention_partials(
        &mut self,
        buffers: [BufferId; 5],
        items: &[tt_kernels::attention::BlockItem],
        index: Option<(BufferId, usize)>,
        dims: [usize; 4],
        layout: [usize; 2],
        rows: usize,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.attention_partials(
            &mut *self.session,
            buffers,
            items,
            index,
            dims,
            layout,
            rows,
            scale,
            self.fidelity,
            self.budget,
        )
    }
    fn copy_blocks(
        &mut self,
        a: BufferId,
        moves: &[BlockMove],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.copy_blocks(&mut *self.session, a, moves, dims)
    }
    fn repack(
        &mut self,
        a: BufferId,
        sources: &[[usize; 2]],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.repack(&mut *self.session, a, sources, dims)
    }
    fn zeros_dram(
        &mut self,
        dims: [usize; 2],
        elem: Elem,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .as_mut()
            .ok_or_else(unsupported)?
            .zeros(&mut *self.session, dims, elem, bf16)
    }
    fn gather_indexed(
        &mut self,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .as_mut()
            .ok_or_else(unsupported)?
            .gather_indexed(&mut *self.session, input, indices)
    }
    fn select_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
        block: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers.as_mut().ok_or_else(unsupported)?.select_rows(
            &mut *self.session,
            table,
            indices,
            block,
        )
    }
    fn select_taps(
        &mut self,
        table: BufferId,
        indices: BufferId,
        zero_row: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers.as_mut().ok_or_else(unsupported)?.select_taps(
            &mut *self.session,
            table,
            indices,
            zero_row,
        )
    }
    fn repack_many(
        &mut self,
        inputs: &[BufferId],
        sources: &[(usize, [usize; 2])],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.repack_many(&mut *self.session, inputs, sources, dims)
    }
    fn fold_row(
        &mut self,
        a: BufferId,
        dims: [usize; 2],
        fill: u32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.fold_row(&mut *self.session, a, dims, fill)
    }
    fn spread_cols(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.spread_cols(&mut *self.session, a)
    }
    fn eltwise_spread(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        spread: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.eltwise_spread(&mut *self.session, op, a, b, c, spread)
    }
    fn split_row(
        &mut self,
        a: BufferId,
        s: tt_kernels::tensor::RowSplit,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.split_row(&mut *self.session, a, s)
    }
    fn read_view(
        &mut self,
        a: BufferId,
        first_col: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.read_view(a, first_col, rows, cols)
    }
    fn gather_rows(
        &mut self,
        sources: &[BufferId],
        rows: &[(usize, usize)],
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.gather_rows(&mut *self.session, sources, rows, cols)
    }
    fn rows_add(
        &mut self,
        t: BufferId,
        indices: &[usize],
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.rows_add(&mut *self.session, t, indices, value)
    }
    fn select_add_rows(
        &mut self,
        t: BufferId,
        indices: BufferId,
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.select_add_rows(&mut *self.session, t, indices, value)
    }
    fn pick_columns(
        &mut self,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.pick_columns(&mut *self.session, input, indices)
    }
    fn assign_rows(
        &mut self,
        t: BufferId,
        value: BufferId,
        rows: &[(usize, usize)],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.assign_rows(&mut *self.session, t, value, rows)
    }
    fn scatter_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BufferId,
        column: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.scatter_rows(&mut *self.session, table, indices, values, column)
    }
    fn capture_failed(&mut self) -> bool {
        self.session.capture_failed()
    }
    fn scatter_rows_into(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
        column: bool,
        repeats: Repeats,
    ) -> Result<(), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.scatter_rows_into(&mut *self.session, table, indices, values, column, repeats)
    }
    fn scatter_row_segments_into(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
    ) -> Result<(), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.scatter_row_segments_into(&mut *self.session, table, indices, values)
    }
    fn write_row_runs(
        &mut self,
        table: BufferId,
        src: BufferId,
        runs: &[(usize, usize, usize)],
    ) -> Result<(), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.write_row_runs(&mut *self.session, table, src, runs)
    }
    fn device_traffic(&mut self) -> Option<tt_device::Traffic> {
        Some(self.session.device().traffic())
    }
    fn begin_trace(&mut self) -> Result<(), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.begin_trace(&mut *self.session)
    }
    fn end_trace(&mut self) -> Result<u64, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.end_trace(&mut *self.session)
    }
    fn begin_trace_planned(&mut self, key: u64) -> Result<bool, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.begin_trace_planned(&mut *self.session, key)
    }
    fn keep_plan_as(&mut self, key: u64, name: &str) -> Result<(), TtError> {
        self.session.keep_plan_as(key, name);
        Ok(())
    }
    fn begin_trace_cached(&mut self, key: u64) -> Result<bool, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.begin_trace_cached(&mut *self.session, key)
    }
    fn begin_trace_planning(&mut self) -> Result<(), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.begin_trace_planning(&mut *self.session)
    }
    fn set_residency(&mut self, bytes: u64) -> Result<(), TtError> {
        self.session.set_residency(bytes);
        Ok(())
    }
    fn probe_captures(&mut self) -> Result<u64, TtError> {
        Ok(self.session.probe_captures())
    }
    fn probe_nc_waits(&mut self) -> Result<Vec<[u32; 8]>, TtError> {
        Ok(self.session.probe_nc_waits()?)
    }
    fn probe_restored_bytes(&mut self) -> Result<(u64, u64), TtError> {
        Ok((
            self.session.restored_bytes(),
            self.session.mover_restored_bytes(),
        ))
    }
    fn probe_program_log(
        &mut self,
        on: bool,
    ) -> Result<Vec<Vec<tt_kernels::program_cache::Event>>, TtError> {
        let log = self.session.take_program_log();
        self.session.set_program_log(on);
        Ok(log)
    }
    fn has_pending_plan(&mut self) -> Result<bool, TtError> {
        Ok(self.session.has_pending_plan())
    }
    fn clear_unprotected_programs(&mut self) -> Result<(), TtError> {
        Ok(self.session.clear_unprotected_programs()?)
    }
    fn snapshot_state(&mut self) -> Result<Vec<u8>, TtError> {
        let bufs = self.buffers.as_ref().ok_or_else(unsupported)?;
        bufs.snapshot_state(&mut *self.session)
    }
    fn take_snapshot(&mut self, start: &[u8]) -> Result<EngineSnapshot, TtError> {
        let bufs = self.buffers.as_ref().ok_or_else(unsupported)?;
        bufs.take_snapshot(&mut *self.session, start, &[])
    }
    fn put_snapshot(&mut self, start: &[u8], state: &[u8], contents: &[u8]) -> Result<(), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        let read = bufs.read_snapshot(&mut *self.session, start, state, contents.len(), &[])?;
        bufs.put_read(&mut *self.session, read, contents)
    }
    fn clear_scattered_programs(&mut self) -> Result<bool, TtError> {
        Ok(self.session.clear_scattered_programs()?)
    }
    fn set_scratch_sharing(&mut self, on: bool) {
        self.session.set_scratch_sharing(on);
    }
    fn keep_past_capture(&mut self, on: bool) {
        self.session.keep_past_capture(on);
    }
    fn set_spread_capture(&mut self, on: bool) -> Result<(), TtError> {
        self.session.set_spread_capture(on);
        Ok(())
    }
    fn run_trace(
        &mut self,
        trace: u64,
        input: BufferId,
        values: &[f32],
        output: BufferId,
    ) -> Result<TraceRun, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.run_trace(&mut *self.session, trace, input, values, output)
    }
    fn release_trace(&mut self, trace: u64) {
        if let Some(b) = self.buffers.as_mut() {
            b.release_trace(&mut *self.session, trace);
        }
    }
    fn set_op_label(&mut self, label: &'static str) {
        self.session.set_op_label(label);
    }
    fn set_op_section(&mut self, section: &'static str) {
        self.session.set_op_section(section);
    }
    fn trace_ops(&mut self, trace: u64) -> Result<Vec<tt_kernels::trace::OpRecord>, TtError> {
        let bufs = self.buffers.as_ref().ok_or_else(unsupported)?;
        bufs.trace_ops(&*self.session, trace)
    }
    fn trace_record_id(&mut self, trace: u64) -> Result<u64, TtError> {
        self.buffers
            .as_ref()
            .ok_or_else(unsupported)?
            .trace_record_id(trace)
    }
    fn trace_footprint(
        &mut self,
        trace: u64,
    ) -> Result<Vec<Option<tt_kernels::trace::UnitFootprint>>, TtError> {
        let bufs = self.buffers.as_ref().ok_or_else(unsupported)?;
        bufs.trace_footprint(&*self.session, trace)
    }
    fn set_trace_name(&mut self, trace: u64, name: String) {
        if let Some(b) = self.buffers.as_mut() {
            b.set_trace_name(trace, name);
        }
    }
    fn profile_mode(
        &mut self,
        options: Option<tt_kernels::profile_mode::ProfileOptions>,
    ) -> Result<Option<crate::profile::Profile>, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.profile_mode(&mut *self.session, options)
    }
    fn profile_report(&mut self) -> Result<Option<crate::profile::Profile>, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.profile_report(&mut *self.session)
    }
    fn set_profile_buffer(&mut self, bytes: Option<u64>) -> Result<(), TtError> {
        self.session
            .set_profile_buffer(bytes)
            .map_err(TtError::from)
    }
    fn set_count_trace_bytes(&mut self, on: bool) -> Result<(), TtError> {
        self.session.set_count_trace_bytes(on);
        Ok(())
    }
    fn set_capture_reuse(&mut self, on: bool) -> Result<bool, TtError> {
        let was = self.session.capture_reuse();
        self.session.set_capture_reuse(on);
        Ok(was)
    }
    fn host_stage_times(&mut self) -> Result<Vec<(String, f64, u64, u64)>, TtError> {
        Ok(self
            .session
            .host_times()
            .stages
            .iter()
            .map(|(stage, t)| {
                (
                    format!("{stage:?}"),
                    t.time.as_secs_f64() * 1e3,
                    t.count,
                    t.traffic.write_calls,
                )
            })
            .collect())
    }
    fn gddr_free_bytes(&mut self) -> Result<(u64, u64), TtError> {
        self.session.sync().map_err(TtError::from)?;
        self.session
            .dram_free_bytes_by_channel()
            .ok_or_else(|| TtError::Device("no GDDR attached".into()))
    }
    fn set_l1_region(&mut self, bytes: u64) -> Result<(), TtError> {
        self.session.set_l1_region(bytes);
        Ok(())
    }
    fn profile_generic_trace(
        &mut self,
        trace: u64,
        inputs: &[(BufferId, InputPayload)],
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<(GenericTraceRun, tt_kernels::profile::DeviceProfile), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.profile_generic_trace(&mut *self.session, trace, inputs, outputs)
    }
    fn copy_into(&mut self, src: BufferId, dst: BufferId) -> Result<(), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.copy_into(&mut *self.session, src, dst)
    }
    fn copy_all_into(&mut self, pairs: &[(BufferId, BufferId)]) -> Result<(), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.copy_all_into(&mut *self.session, pairs)
    }
    fn rows_to_host(&mut self, groups: &[RowGroup]) -> Result<Vec<Vec<u8>>, TtError> {
        let bufs = self.buffers.as_ref().ok_or_else(unsupported)?;
        bufs.rows_to_host(&mut *self.session, groups)
    }
    fn rows_from_host(&mut self, groups: &[RowGroup], from: &[&[u8]]) -> Result<(), TtError> {
        let bufs = self.buffers.as_ref().ok_or_else(unsupported)?;
        bufs.rows_from_host(&mut *self.session, groups, from)
    }
    fn run_generic_trace(
        &mut self,
        trace: u64,
        inputs: &[(BufferId, InputPayload)],
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<GenericTraceRun, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.run_generic_trace(&mut *self.session, trace, inputs, outputs)
    }

    fn sort_planes(
        &mut self,
        a: BufferId,
        spec: tt_kernels::sfpu::sort::Spec,
    ) -> Result<SortedBuffers, TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.sort_planes(&mut *self.session, a, spec)
    }

    fn random_dram(
        &mut self,
        dims: [usize; 2],
        draw: crate::random::Draw,
        base: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .as_mut()
            .ok_or_else(unsupported)?
            .random(&mut *self.session, dims, draw, base)
    }

    fn cast_f16(&mut self, id: BufferId, to_f16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        self.buffers
            .as_mut()
            .ok_or_else(unsupported)?
            .cast_f16(&mut *self.session, id, to_f16)
    }
}
