//! The [`Engine`] trait: what a device can do for the backend.

use crate::error::TtError;
#[cfg(doc)]
use crate::server::query::supports_batched_layout;
use crate::server::{
    no_traces, unsupported, BlockArg, BoundedSegment, BufferId, EngineSnapshot, GenericTraceRun,
    GroupedFilter, InputPayload, OutputKind, PowArg, RowGroup, SortedBuffers, TraceRun, Zeros,
};
#[cfg(doc)]
use crate::server::{DramBuffers, Serve};
use crate::MatmulMode;
use tt_kernels::index::Repeats;
use tt_kernels::matmul::Fidelity;
use tt_kernels::matrix_eltwise::ElementwiseMode;
use tt_kernels::session::BatchedLayout;
use tt_kernels::tensor::{Block, BlockMove, Elem};

/// What a device can do for the backend, on its server thread.
pub trait Engine {
    /// What the engine can say about the devices when an op first fails (a two-card mesh: both
    /// cards' exchange state, `tt_kernels::mesh::Mesh::diagnose`): read on that failure only,
    /// printed beside it. `None` for a card on its own.
    fn failure_context(&mut self) -> Option<String> {
        None
    }
    /// Before a job of this engine's on a thread that serves other engines too
    /// ([`Serve::serve_together`]): what the thread holds for a session is made this one's
    /// (`Session::claim_thread`).
    fn claim_thread(&mut self) {}
    fn elementwise_mode(&self) -> ElementwiseMode {
        ElementwiseMode::Sfpu
    }
    /// The mesh this engine's card is one of (`crate::mesh_group`): what a
    /// data-parallel exchange over the cards' Ethernet reaches through. `None` for a card on
    /// its own.
    fn mesh_group(&mut self) -> Option<&mut dyn crate::mesh_group::GroupOps> {
        None
    }
    /// Whether the cards can still run anything: an error once they cannot until they are opened
    /// again, which no op's own failure says (a replay's goes to its caller alone).
    fn usable(&mut self) -> Result<(), TtError> {
        Ok(())
    }
    /// How matmuls accumulate on this engine, fixed for its attachment: the
    /// fast FPU path unless the engine was built for exact F32.
    fn matmul_mode(&self) -> MatmulMode {
        MatmulMode::Fast
    }
    /// Can [`MatmulMode::Exact`] run here? The exact path composes element-wise ops and
    /// reductions, which a mesh runs on chip 0 only, so a mesh says no.
    fn supports_exact_matmul(&self) -> bool {
        true
    }
    /// How this engine's transcendentals run (`MathMode`, S10):
    /// `Precise` unless [`Engine::set_math_mode`] (or `TT_MATH=approx` when
    /// its session opened) chose `Approx`.
    fn math_mode(&self) -> tt_kernels::sfpu::approx::MathMode {
        tt_kernels::sfpu::approx::MathMode::Precise
    }
    /// Run the transcendentals in `mode` from the next op on. An engine with
    /// no device-resident element-wise ops refuses, rather than ignoring it.
    fn set_math_mode(&mut self, mode: tt_kernels::sfpu::approx::MathMode) -> Result<(), TtError> {
        Err(TtError::unsupported(format!(
            "this engine has no math modes (asked for {mode:?})"
        )))
    }
    /// `A[m, k] @ B[k, n]`, row-major.
    fn matmul(&mut self, a: &[f32], b: &[f32], mkn: [usize; 3]) -> Result<Vec<f32>, TtError>;

    /// Can this engine keep tensors on the device (Phase 9)? If not, every
    /// tensor stays on the host; native `matmul` and `full_reduce` may stage
    /// through L1 if the engine implements them.
    fn supports_dram(&self) -> bool {
        false
    }
    /// How many cards this engine computes on as one device: 1, or 2 for a tensor-parallel
    /// engine (`crate::tp::TpEngine`).
    fn cards(&self) -> usize {
        1
    }
    /// A full F32 reduction computed by native kernels, staging through L1
    /// when this engine has no resident tensor storage. Never host arithmetic.
    fn full_reduce(
        &mut self,
        _values: &[f32],
        _dims: [usize; 2],
        _mean: bool,
    ) -> Result<f32, TtError> {
        Err(TtError::unsupported(
            "native full reduction is unsupported by this engine",
        ))
    }
    /// Put a row-major `[rows, cols]` matrix on the device.
    fn upload(&mut self, _values: &[f32], _rows: usize, _cols: usize) -> Result<BufferId, TtError> {
        Err(unsupported())
    }
    /// Put a row-major `[rows, cols]` matrix on the device stored as `format`, packed on the host
    /// (`Session::upload_bfp`): [`Engine::upload`] then [`Engine::cast_bfp`], the same bytes,
    /// with no F32 copy in GDDR.
    fn upload_bfp(
        &mut self,
        _values: &[f32],
        _rows: usize,
        _cols: usize,
        _format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        Err(unsupported())
    }
    /// [`Engine::upload_bfp`] of a matrix given by the block (`Session::upload_bfp_source`): the same bytes. An engine
    /// without one takes the whole matrix.
    fn upload_bfp_source(
        &mut self,
        source: &dyn tt_kernels::source::RowSource,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let [rows, cols] = source.shape();
        self.upload_bfp(&source.values(), rows, cols, format)
    }
    /// Materialize operation geometry from replayable mover immediates.
    fn metadata(
        &mut self,
        _bits: &[u32],
        _dims: [usize; 2],
        _elem: Elem,
    ) -> Result<BufferId, TtError> {
        Err(unsupported())
    }
    /// Read one back, row-major.
    fn download(&mut self, _id: BufferId) -> Result<Vec<f32>, TtError> {
        Err(unsupported())
    }
    fn upload_bf16(
        &mut self,
        _bits: &[u16],
        _rows: usize,
        _cols: usize,
    ) -> Result<BufferId, TtError> {
        Err(unsupported())
    }
    fn download_bf16(&mut self, _id: BufferId) -> Result<Vec<u16>, TtError> {
        Err(unsupported())
    }
    fn pool_bf16(
        &mut self,
        _a: BufferId,
        _windows: &[Vec<[usize; 2]>],
        _divisors: &[usize],
        _dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Convert between resident F32 and physical BF16 storage on Tensix.
    fn cast_float(
        &mut self,
        _id: BufferId,
        _bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// [`Engine::cast_float`] of a block of a resident buffer: a new buffer of the block's dims
    /// (`Session::cast_block`).
    fn cast_block(&mut self, _a: BlockArg, _bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Explicit physical BFP storage conversion. None widens to F32.
    fn cast_bfp(
        &mut self,
        _id: BufferId,
        _format: Option<tt_kernels::bfp::BfpFormat>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A logical F32 buffer stored as BF16 (`store`: `Session::store_bf16`, half the bytes, read
    /// by a product as its `B`) or such a buffer widened back to F32 (`Session::widen_bf16`).
    fn cast_bf16_storage(
        &mut self,
        _id: BufferId,
        _store: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Put a row-major `[rows, cols]` matrix of `elem` datums on the device, as
    /// their bits (`isa-coverage.md` D3): an `I32`'s two's complement, a
    /// `Bool`'s `0` or `1`.
    fn upload_bits(
        &mut self,
        _bits: &[u32],
        _rows: usize,
        _cols: usize,
        _elem: Elem,
    ) -> Result<BufferId, TtError> {
        Err(unsupported())
    }
    /// Read any buffer back as its datums' bits, row-major.
    fn download_bits(&mut self, _id: BufferId) -> Result<Vec<u32>, TtError> {
        Err(unsupported())
    }
    /// Forget one.
    fn free(&mut self, _id: BufferId) {}
    /// Place weight `id` (`[K, N]`) split along `dim` over a tensor-parallel device's cards
    /// (`docs/guide/multi-card.md`): `segments`, `(width, unit)` of the matrices fused
    /// along `dim` (`[q, k, v]`, `[gate, up]`, or the whole), each dealt over the cards in whole
    /// units (32, a tile column; a head's or a key/value head's query heads' width, so that a
    /// head's columns stay on one card). One card holds everything: nothing to do.
    ///
    /// `dim` 0 names a row-parallel projection (`o`, `down`: `segments` its `K`, split where its
    /// `A`'s producer deals its columns): one card holds it whole, unless
    /// `TT_ROW_PARALLEL=halves` asks for the Megatron layout's arithmetic on one card
    /// (`DramBuffers::place_split`), which an engine without resident buffers refuses by name.
    fn place_split(
        &mut self,
        _id: BufferId,
        dim: usize,
        _segments: &[(usize, usize)],
    ) -> Result<(), TtError> {
        if dim == 0 && crate::tp::row_parallel_halves()? {
            return Err(TtError::unsupported(
                "TT_ROW_PARALLEL=halves on an engine that holds no weight as two `K` halves",
            ));
        }
        Ok(())
    }
    /// Place a model's state `id` (a KV cache's `[positions, kv_heads head_dim]` matrix) by its
    /// columns' `unit`s (a key/value head's `head_dim`) over a tensor-parallel device's cards:
    /// each card holds its heads' columns only (`docs/guide/multi-card.md`). One
    /// card holds everything: nothing to do.
    fn place_heads(&mut self, _id: BufferId, _unit: usize) -> Result<(), TtError> {
        Ok(())
    }
    /// Place a mixture-of-experts layer's expert matrix `id` by expert over a tensor-parallel
    /// device's cards (`docs/guide/multi-card.md`): `experts` experts of
    /// equal width along `dim` (1: `gate`/`up`, the experts' column blocks; 0: `down`, their row
    /// blocks), laid out as two halves `[E0..h, Z, Eh..2h, Z]` (`h = experts / 2`, `Z` one zero
    /// block), each card holding its half. Then read only by a routed product, each card over its
    /// own experts (an id the card does not hold reads its zero block). One card holds
    /// everything: nothing to do.
    fn place_experts(
        &mut self,
        _id: BufferId,
        _dim: usize,
        _experts: usize,
    ) -> Result<(), TtError> {
        Ok(())
    }
    /// A host matrix laid out as [`Engine::place_experts`] deals, uploaded already dealt: each
    /// card its own half, stored as `format` (packed on the host) or F32. One card holds
    /// everything: the whole matrix, as [`Engine::upload_bfp`] or [`Engine::upload`].
    fn store_experts(
        &mut self,
        values: &[f32],
        [rows, cols]: [usize; 2],
        _dim: usize,
        _experts: usize,
        format: Option<tt_kernels::bfp::BfpFormat>,
    ) -> Result<BufferId, TtError> {
        match format {
            Some(f) => self.upload_bfp(values, rows, cols, f),
            None => self.upload(values, rows, cols),
        }
    }
    /// `op(A) @ op(B)`, each operand transposed if asked and in its own storage format (F32,
    /// BF16, BFP: one product for every pair, `Session::matmul_dram`), result left on the device as
    /// F32, as `(id, [rows, cols])`.
    fn matmul_dram(
        &mut self,
        _a: BufferId,
        _a_transposed: bool,
        _b: BufferId,
        _b_transposed: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// [`Engine::matmul_dram`] with a result of `out`: BF16 (roadmap W1, native BF16 arithmetic),
    /// the F32 product narrowed once, ties-even (`Session::bf16_from_f32`'s rounding), or BFP8, the
    /// F32 product stored so (`Session::bfp_from_f32`'s). An engine with its own native product
    /// (`Session::matmul_dram_as`, bit for bit this) takes it; the default runs the composition.
    fn matmul_dram_as(
        &mut self,
        a: BufferId,
        a_transposed: bool,
        b: BufferId,
        b_transposed: bool,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (c, dims) = self.matmul_dram(a, a_transposed, b, b_transposed)?;
        let out = match out {
            Elem::F32 => return Ok((c, dims)),
            Elem::BFP8 => self.cast_bfp(c, Some(tt_kernels::bfp::BfpFormat::Bfp8)),
            _ => self.cast_float(c, true),
        };
        self.free(c);
        out
    }
    /// [`Engine::matmul_dram`] at `fidelity` in place of the engine's own (`MatmulMode::Accurate`
    /// multiplies integer slices at `Fidelity::Lo`). An engine that cannot refuses.
    fn matmul_dram_at(
        &mut self,
        _a: BufferId,
        _a_transposed: bool,
        _b: BufferId,
        _b_transposed: bool,
        _fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// [`Engine::matmul_dram_batched`] at `fidelity`; see [`Engine::matmul_dram_at`].
    fn matmul_dram_batched_at(
        &mut self,
        _a: BufferId,
        _b: BufferId,
        _items: &[(Block, Block)],
        _mkn: [usize; 3],
        _fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `op(A_i) @ op(B_i)` for each pair of blocks of `a` and `b` in `items`,
    /// every product `mkn`, stacked into one `[items.len() m, n]` result left
    /// on the device (`Session::matmul_dram_batched`).
    fn matmul_dram_batched(
        &mut self,
        _a: BufferId,
        _b: BufferId,
        _items: &[(Block, Block)],
        _mkn: [usize; 3],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Does [`Engine::matmul_dram_batched_layout`] work here? Asked once an
    /// attachment ([`supports_batched_layout`]).
    fn supports_batched_layout(&self) -> bool {
        false
    }
    /// [`Engine::matmul_dram_batched`] with the left operand, the output or
    /// both a product per whole tile rows (`Session::matmul_dram_batched_with`).
    fn matmul_dram_batched_layout(
        &mut self,
        _a: BufferId,
        _b: BufferId,
        _items: &[(Block, Block)],
        _mkn: [usize; 3],
        _layout: BatchedLayout,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// The Gated DeltaNet's delta rule for one token, as one op (`Session::delta_rule_with`):
    /// `[s, q, k, v, decay, beta]`, each value head's operands in `items`. The heads' output rows
    /// `[out_rows, out_cols]` first; then, unless `in_place` (which writes `s` itself), the new
    /// state.
    fn delta_rule(
        &mut self,
        _operands: [BufferId; 6],
        _in_place: bool,
        _items: &[tt_kernels::delta_rule::Item],
        _out: [usize; 2],
        _dims: [usize; 2],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// The chunkwise delta rule's in-order part, as one op (`Session::delta_blocks_with`):
    /// `[s, w, u, qg, p, kdt, gamma, a]`, each value head's blocks in `items`. The blocks' outputs `[out_rows, out_cols]`
    /// first; then, unless `in_place` (which writes `s` itself), the new state.
    fn delta_blocks(
        &mut self,
        _operands: [BufferId; 8],
        _in_place: bool,
        _items: &[tt_kernels::delta_blocks::Item],
        _out: [usize; 2],
        _dims: [usize; 2],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// The fused L1-resident chunkwise delta rule starting from token-major
    /// `[s, q, k, v, g, beta]` (`Session::delta_blocks_raw_with`).
    fn delta_blocks_raw(
        &mut self,
        _operands: [BufferId; 6],
        _in_place: bool,
        _dims: [usize; 4],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// Attention for a few query rows a key/value head, as one op
    /// (`Session::attention_rows_with`): `[q, k, v, mask]`, each head's blocks in `items`, and
    /// `[bias, sink]` where its softmax has them (`attention::Softmax::BiasSink`).
    fn attention_rows(
        &mut self,
        _buffers: [BufferId; 4],
        _items: &[tt_kernels::attention::Item],
        _place: tt_kernels::attention::Placement,
        _dims: [usize; 4],
        _scale: f32,
        _sinks: Option<[BufferId; 2]>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Rows that each chose their keys (`Session::attention_chosen`): `[q, k, v, ids, skip]`, `t`
    /// positions.
    fn attention_chosen(
        &mut self,
        _buffers: [BufferId; 5],
        _shape: tt_kernels::chosen_attention::Shape,
        _t: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Positions written into a cache laid by block (`Session::write_blocks`): `[cache, positions,
    /// values]`, each head's rows of `d` columns from `heads[h]`. Into the cache itself with `into`,
    /// else into a copy, which is what is returned.
    fn write_blocks(
        &mut self,
        _buffers: [BufferId; 3],
        _heads: &[[usize; 2]],
        _d: usize,
        _into: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Blocks of such a cache as rows (`Session::take_blocks`).
    fn take_blocks(
        &mut self,
        _cache: BufferId,
        _ids: BufferId,
        _d: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A flash-style attention's whole rows (`Session::attention_online`): `[q, k, v, mask]`.
    #[allow(clippy::too_many_arguments)]
    fn attention_online(
        &mut self,
        _buffers: [BufferId; 4],
        _chains: &[tt_kernels::attention::OnlineChain],
        _dims: [usize; 3],
        _rows: usize,
        _scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Attention whose scores are bounded (`Session::attention_bounded`): the queries, then each
    /// segment's `[k, v, bias]`.
    #[allow(clippy::too_many_arguments)]
    fn attention_bounded(
        &mut self,
        _q: BufferId,
        _segments: &[BoundedSegment],
        _chains: &[tt_kernels::attention_bounded::Chain],
        _dims: [usize; 3],
        _out: [usize; 2],
        _scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A flash-style attention's block part (`Session::attention_partials`): `[q, k, v, mask, bias]`,
    /// each key/value head's blocks in `items` (those with a `block` read where `index`, an I32
    /// buffer, and its bound name), the result's rows laid out by `layout`.
    #[allow(clippy::too_many_arguments)]
    fn attention_partials(
        &mut self,
        _buffers: [BufferId; 5],
        _items: &[tt_kernels::attention::BlockItem],
        _index: Option<(BufferId, usize)>,
        _dims: [usize; 4],
        _layout: [usize; 2],
        _rows: usize,
        _scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A new `dims` buffer assembled from blocks of `a`
    /// (`Session::copy_blocks`).
    /// Bit-preserving native repack from source coordinates in output order.
    fn repack(
        &mut self,
        _a: BufferId,
        _sources: &[[usize; 2]],
        _dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    fn copy_blocks(
        &mut self,
        _a: BufferId,
        _moves: &[BlockMove],
        _dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    fn zeros_dram(
        &mut self,
        _dims: [usize; 2],
        _elem: Elem,
        _bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    fn gather_indexed(
        &mut self,
        _input: BufferId,
        _indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Rows of `table`, `block` of them an index (`tt_kernels::session::Session::select_row_blocks`).
    fn select_rows(
        &mut self,
        _table: BufferId,
        _indices: BufferId,
        _block: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Rows of `table` for each of the `[taps, n]` resident indices' taps, side
    /// by side (`Session::select_taps`): an im2col with no host address.
    fn select_taps(
        &mut self,
        _table: BufferId,
        _indices: BufferId,
        _zero_row: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    fn repack_many(
        &mut self,
        _inputs: &[BufferId],
        _sources: &[(usize, [usize; 2])],
        _dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A `[1, n]` 32-bit row folded into `dims`, the tail `fill`'s bits
    /// (`Session::fold_row`).
    fn fold_row(
        &mut self,
        _a: BufferId,
        _dims: [usize; 2],
        _fill: u32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A `[rows, k]` 32-bit buffer laid out as a column-block operand
    /// (`Session::spread_cols`).
    fn spread_cols(&mut self, _a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// [`Engine::eltwise_op`] where `b` or `c` is a column-block operand of `spread`'s tiles
    /// a block (`Session::eltwise3_spread`).
    fn eltwise_spread(
        &mut self,
        _op: tt_kernels::tensor::Eltwise,
        _a: BufferId,
        _b: Option<BufferId>,
        _c: Option<BufferId>,
        _spread: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// One row's runs of `a` as the rows of a new buffer (`Session::split_row`): a head split,
    /// spread over the source tiles.
    fn split_row(
        &mut self,
        _a: BufferId,
        _s: tt_kernels::tensor::RowSplit,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `[rows, cols]` of the one-tile-row buffer `a` from column `first_col`, a view to be read
    /// (`DramTensor::read_view`): no copy. The caller keeps `a` alive while the view is.
    fn read_view(
        &mut self,
        _a: BufferId,
        _first_col: usize,
        _rows: usize,
        _cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Rows of `sources` gathered into a new buffer
    /// (`Session::gather_rows`): rows a list the host built names (a matmul's
    /// output, a broadcast, a pooling window). A lookup by indices the card
    /// holds, an embedding's, is [`Engine::select_rows`].
    fn gather_rows(
        &mut self,
        _sources: &[BufferId],
        _rows: &[(usize, usize)],
        _cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `t` with `value`'s rows added to the rows `indices` name, in order
    /// (`Session::rows_add`): an embedding's gradient.
    fn rows_add(
        &mut self,
        _t: BufferId,
        _indices: &[usize],
        _value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `input[r, indices[r]]` for each row, `[rows, 1]`, the indices resident `[rows, 1]` I32
    /// (`Session::pick_columns`).
    fn pick_columns(
        &mut self,
        _input: BufferId,
        _indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `t` with `value`'s rows added to the rows the resident `[1, n]` I32 `indices` name, in
    /// order (`Session::select_add_rows`): an embedding's gradient, no index read by the host.
    fn select_add_rows(
        &mut self,
        _t: BufferId,
        _indices: BufferId,
        _value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A copy of `t` with `value`'s row `s` at row `d` for each `(d, s)`
    /// (`Session::assign_rows`): a `slice_assign` of whole rows.
    fn assign_rows(
        &mut self,
        _t: BufferId,
        _value: BufferId,
        _rows: &[(usize, usize)],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A copy of `table` with `values`' row `i` at its row `indices[i]`, the
    /// indices a resident I32 buffer, `[1, n]` or (`column`) `[n, 1]`
    /// (`Session::scatter_rows`): a `scatter_nd` with `Assign` over whole rows.
    fn scatter_rows(
        &mut self,
        _table: BufferId,
        _indices: BufferId,
        _values: BufferId,
        _column: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Whether an op failed inside the open capture, which its end then refuses
    /// (`Session::capture_failed`).
    fn capture_failed(&mut self) -> bool {
        false
    }
    /// [`Engine::scatter_rows`] into `table` itself (`Session::scatter_rows_with`), `repeats` what
    /// it promises of a row named twice.
    fn scatter_rows_into(
        &mut self,
        _table: BufferId,
        _indices: BufferId,
        _values: BlockArg,
        _column: bool,
        _repeats: Repeats,
    ) -> Result<(), TtError> {
        Err(unsupported())
    }
    /// One row of `table` written in place from `values`, a `[g, S]` block whose rows side by
    /// side are the row, at the one resident index `indices` (`[1, 1]`)
    /// (`Session::scatter_row_segments_into`): a decode step's keys or values, a head a row, into
    /// a position-major cache's row with no repack of them first.
    fn scatter_row_segments_into(
        &mut self,
        _table: BufferId,
        _indices: BufferId,
        _values: BlockArg,
    ) -> Result<(), TtError> {
        Err(unsupported())
    }
    /// `table`'s rows written in place from `src`'s, a run `(d, s, n)` its rows `d..d + n` from
    /// `src`'s `s..s + n` (`Session::write_row_runs`): a short convolution's state advanced by a
    /// step.
    fn write_row_runs(
        &mut self,
        _table: BufferId,
        _src: BufferId,
        _runs: &[(usize, usize, usize)],
    ) -> Result<(), TtError> {
        Err(unsupported())
    }
    /// The sum over rows of `a`, `[1, cols]`, left on the device.
    fn sum_rows(&mut self, _a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `a` reduced over `axis` by `op`, left on the device
    /// (`tt_kernels::session::Session::reduce`).
    fn reduce(
        &mut self,
        _a: BufferId,
        _op: tt_kernels::sfpu::reduce::ReduceOp,
        _axis: tt_kernels::sfpu::reduce::Axis,
        _then: tt_kernels::tensor::ReduceThen,
        _reorder: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Inclusive scan down matrix rows, keeping all prefixes resident.
    fn scan(
        &mut self,
        _a: BufferId,
        _op: tt_kernels::sfpu::scan::ScanOp,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Each row's `sqrt(mean(a a) + eps)`, `[rows, 1]`, left on the device
    /// (`tt_kernels::session::Session::rms`).
    fn rms(&mut self, _a: BufferId, _eps: f32) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// An L2 clip, `a min(scale / (sqrt(sum(a a)) + eps), cap)` over each row, left on the device
    /// (`tt_kernels::session::Session::l2_clip`: the factor and its product, one op on a decode
    /// step's heads).
    fn l2_clip(
        &mut self,
        _a: BufferId,
        _eps: f32,
        _scale: f32,
        _cap: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// The causal depthwise convolution of `x` (`[t, c]`) after `state`'s rows with `taps`
    /// (`[k, c]`) at `dilation`, then `epilogue`, left on the device
    /// (`tt_kernels::session::Session::causal_conv`).
    #[allow(clippy::too_many_arguments)]
    fn causal_conv(
        &mut self,
        _x: BufferId,
        _x_cols: Option<tt_kernels::causal_conv::Cols>,
        _state: BufferId,
        _taps: BufferId,
        _dilation: usize,
        _epilogue: tt_kernels::causal_conv::Epilogue,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A padded chunk's next convolution state: the rows of the window `[state, x]` (`x` the
    /// column window `x_cols` of its buffer) that `index` names, left on the device
    /// (`tt_kernels::session::Session::conv_carry`).
    fn conv_carry(
        &mut self,
        _x: BufferId,
        _x_cols: Option<tt_kernels::causal_conv::Cols>,
        _state: BufferId,
        _index: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `softmax(scale x, masked)` over each row of `x`, `mask` read for rows `r % mask_rows`,
    /// left on the device (`tt_kernels::session::Session::softmax_rows`).
    fn softmax_rows(
        &mut self,
        _x: BufferId,
        _mask: BufferId,
        _scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Burn's plain softmax over each row of `x` (of `x * scale`, where given), as one op, its
    /// padding zeroed, left on the device (`tt_kernels::session::Session::softmax_short`).
    fn softmax_short(
        &mut self,
        _x: BufferId,
        _scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A router's weights from its picks, `x[r, ids[r, j]] / (sum_j + eps) * scale`, as one op,
    /// left on the device (`tt_kernels::session::Session::pick_normalize`).
    fn pick_normalize(
        &mut self,
        _x: BufferId,
        _ids: BufferId,
        _eps: Option<f32>,
        _scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A router's choice of `k` by `select` and the normalised picks of `source` at it,
    /// `[ids, weights]` (`tt_kernels::session::Session::top_k_pick_normalize`).
    fn top_k_pick_normalize(
        &mut self,
        _select: BufferId,
        _source: BufferId,
        _k: usize,
        _eps: Option<f32>,
        _scale: Option<f32>,
    ) -> Result<[(BufferId, [usize; 2]); 2], TtError> {
        Err(unsupported())
    }
    /// The column sums of `w`'s products with each column of `x` (`[rows, n]`) broadcast across
    /// it, left on the device (`tt_kernels::session::Session::sum_products_columns`): column `j`'s
    /// in row `32 j` of `[32 n, cols]`, or `[1, cols]` for one column. A router's scores.
    fn sum_products(
        &mut self,
        _w: BufferId,
        _x: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `a / sqrt(mean(a a) + eps)` over each row, left on the device
    /// (`tt_kernels::session::Session::rms_norm`), times `gamma` (`[1, cols]`) if given.
    fn rms_norm(
        &mut self,
        _a: BufferId,
        _gamma: Option<BufferId>,
        _eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// [`Engine::rms_norm`], its F32 result rounded once to BF16 where `bf16`
    /// (`Session::rms_norm_as`). The default runs the composition, the norm then
    /// [`Engine::cast_float`]: bit for bit the native one.
    fn rms_norm_as(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (out, dims) = self.rms_norm(a, gamma, eps)?;
        if !bf16 {
            return Ok((out, dims));
        }
        let narrow = self.cast_float(out, true);
        self.free(out);
        narrow
    }
    /// A grouped RMSNorm (`tt_kernels::session::Session::rms_norm_grouped_as`): each row's
    /// columns in groups of `group`, each divided by its own `sqrt(mean(g g) + eps)`, then times
    /// `gamma` (`[1, cols]`) if given; rounded once to BF16 where `bf16`.
    fn rms_norm_grouped(
        &mut self,
        _a: BufferId,
        _gamma: Option<BufferId>,
        _group: usize,
        _eps: f32,
        _bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A grouped RMSNorm over each group's `[rows, width]` block of `src`, read where it lies
    /// (`tt_kernels::session::Session::rms_norm_grouped_blocks_as`; R1-general step 1): a view's
    /// heads as tile-aligned blocks, no copy of them made first. `gamma` `[1, groups width]` or
    /// `[1, width]`.
    fn rms_norm_blocks(
        &mut self,
        _src: BufferId,
        _rows: usize,
        _width: usize,
        _at: Vec<[usize; 2]>,
        _gamma: Option<BufferId>,
        _eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// The index of a `[1, cols]` row's largest element, `[1, 1]` I32, left on the device
    /// (`tt_kernels::session::Session::argmax_row`).
    fn argmax_row(&mut self, _a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// The indices of each row's `k` largest elements, ascending, `[rows, k]` I32, left on the
    /// device (`tt_kernels::session::Session::top_k_ids`).
    fn top_k_ids(&mut self, _a: BufferId, _k: usize) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Each row's 16 largest elements, best first, then their indices, `[rows, 32]` F32, left on the
    /// device; with `of_pairs` the best of such results side by side
    /// (`tt_kernels::session::Session::top_k_pairs`).
    fn top_k_pairs(
        &mut self,
        _a: BufferId,
        _of_pairs: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Each row's short lists of its largest elements, `[rows, 64 runs]` F32, left on the device
    /// (`tt_kernels::session::Session::top_k_candidates`).
    fn top_k_candidates(&mut self, _a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// The columns each row of `a` leaves out keeping its `k` best of its first `limits[r]`, a Bool
    /// `[rows, cols]` left on the device (`tt_kernels::session::Session::leave_out`).
    fn leave_out(
        &mut self,
        _a: BufferId,
        _limits: BufferId,
        _k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// The ids of each row's `k` largest of its first `limits[r]` scores, ascending, 0 past them, an
    /// I32 `[rows, k]` left on the device (`tt_kernels::session::Session::wide_top_k_ids`).
    fn wide_top_k_ids(
        &mut self,
        _a: BufferId,
        _limits: BufferId,
        _k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A routed product: `a` against the blocks of `b` that `ids`' row names
    /// (`tt_kernels::session::Session::matmul_routed`), at `fidelity` or the engine's own.
    #[allow(clippy::too_many_arguments)]
    fn matmul_routed(
        &mut self,
        _a: BufferId,
        _b: BufferId,
        _ids: BufferId,
        _row_k: [usize; 2],
        _block: usize,
        _mode: tt_kernels::tensor::Routed,
        _fidelity: Option<Fidelity>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Routed products of `a` against several matrices `bs` of one shape as one joined op, a
    /// result each in `bs`' order (`tt_kernels::session::Session::matmul_routed_many`;
    /// `docs/guide/mixture-of-experts.md`), at `fidelity` or the engine's own.
    #[allow(clippy::too_many_arguments)]
    fn matmul_routed_many(
        &mut self,
        _a: BufferId,
        _bs: &[BufferId],
        _ids: BufferId,
        _row_k: [usize; 2],
        _block: usize,
        _mode: tt_kernels::tensor::Routed,
        _fidelity: Option<Fidelity>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// A grouped product: `a`'s tile rows are pages, page `p` against the block of `b` that row
    /// `p` of `pid` names (`tt_kernels::session::Session::matmul_grouped_skipping`), at
    /// `fidelity` or the engine's own; pages naming `skip` or past it hold no tokens and read
    /// nothing (`docs/guide/mixture-of-experts.md`).
    #[allow(clippy::too_many_arguments)]
    fn matmul_grouped(
        &mut self,
        _a: BufferId,
        _b: BufferId,
        _pid: BufferId,
        _block: usize,
        _mode: tt_kernels::tensor::Routed,
        _fidelity: Option<Fidelity>,
        _skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// [`Engine::matmul_grouped`] with its result's rows laid dense
    /// (`tt_kernels::session::Session::matmul_grouped_dense`): the slots, as a buffer of their own
    /// shape, for [`Engine::select_dense`].
    #[allow(clippy::too_many_arguments)]
    fn matmul_grouped_dense(
        &mut self,
        _a: BufferId,
        _b: BufferId,
        _pid: BufferId,
        _block: usize,
        _mode: tt_kernels::tensor::Routed,
        _fidelity: Option<Fidelity>,
        _skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Rows of the `[rows, cols]` table whose dense rows are `slots` ([`Engine::matmul_grouped_dense`])
    /// chosen by the resident `[1, n]` I32 `indices` (`tt_kernels::session::Session::select_dense`).
    fn select_dense(
        &mut self,
        _slots: BufferId,
        _table: [usize; 2],
        _indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// The MoE combine as one op (`tt_kernels::session::Session::combine_dense`): the sum, in
    /// pick order from the first, of the rows `picks` (a resident `[t, k]` I32 buffer) names of
    /// the `[rows, cols]` table whose dense rows are `slots` ([`Engine::matmul_grouped_dense`]).
    fn combine_dense(
        &mut self,
        _slots: BufferId,
        _table: [usize; 2],
        _picks: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Fused L1-resident grouped MoE expert-page stage
    /// (`tt_kernels::session::Session::moe_grouped_fused`): gathers `x` rows, runs `gate`, `up`,
    /// `silu(g) * u * wp`, and `down` wholly in L1, writing dense rows consumed unchanged by
    /// [`Engine::combine_dense`].
    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_fused(
        &mut self,
        _x: BufferId,
        _page_rows: BufferId,
        _wp: BufferId,
        _gate: BufferId,
        _up: BufferId,
        _down: BufferId,
        _pid: BufferId,
        _block: usize,
        _fidelity: Option<Fidelity>,
        _h_bf16: bool,
        _skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Fused L1-resident hyper-connection write + grouped RMSNorm (`Session::hyper_write_norm`):
    /// returns `[x_next, xn]`.
    fn hyper_write_norm(
        &mut self,
        _x: BufferId,
        _y: BufferId,
        _w: BufferId,
        _scale: BufferId,
        _streams: usize,
        _eps: f32,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// What lies between two products of a stream with sandwich norms (`Session::sum_norm_add`):
    /// `ids` its two parts, the stream, the scale and, with `then`, the next norm's scale; `[y]` or
    /// `[y, normed]`.
    fn sum_norm_add(
        &mut self,
        _ids: &[BufferId],
        _eps: [f32; 2],
        _then: Option<Elem>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// A filter of two taps over blocks of rows, its coefficients a group of columns'
    /// (`Session::grouped_filter`): `ids` the projected coefficients, the fixed ones of each tap, the
    /// stream added where `shape` has one, and the one or two parts filtered.
    fn grouped_filter(
        &mut self,
        _ids: &[BufferId],
        _shape: GroupedFilter,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Fused L1-resident hyper-connection read mix (`Session::hyper_read_mix`).
    fn hyper_read_mix(
        &mut self,
        _m_low: BufferId,
        _w_up: BufferId,
        _xn: BufferId,
        _streams: usize,
        _fidelity: Option<Fidelity>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// A chunk's route table (`tt_kernels::session::Session::route_pages`): `ids`
    /// (`[t, k]` I32, each row's experts distinct) counting-sorted by expert into pages of up to
    /// 32 picks, over `experts` experts laid out as `halves` says (two halves each
    /// closed by a zero block, which unused pages name, or plain). Four results, I32: the pages'
    /// expert blocks `[P, 1]`, the slots' token rows and flat picks `[1, 32 P]`, and each pick's
    /// slot `[t, k]` (a pick not on this card the last slot, never used). On experts dealt by
    /// expert, each card's own.
    fn route_pages(
        &mut self,
        _ids: BufferId,
        _experts: usize,
        _zeros: Zeros,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        Err(unsupported())
    }
    /// Each card's own partial result (a tensor local to each card, the grouped experts' combine)
    /// summed over the cards, card 0's first: a tensor-parallel engine's. Other engines hold no
    /// card-local tensors.
    fn sum_cards(&mut self, _a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Rows `[first, first + rows)` of `a` as a view: no copy. The caller
    /// keeps `a` alive while the view is.
    fn slice_rows(
        &mut self,
        _a: BufferId,
        _first: usize,
        _rows: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Element-wise `a (kind) b` or `a (kind) scalar` (`tt_kernels::kind`),
    /// result left on the device.
    fn eltwise(
        &mut self,
        _kind: u32,
        _scalar: f32,
        _a: BufferId,
        _b: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// [`Engine::eltwise`] with the whole op -- both its scalars -- and a
    /// ternary op's third operand. An engine without its own forwards what
    /// the plain form carries.
    fn eltwise_op(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if op.scalar2 != 0.0 || c.is_some() {
            return Err(unsupported());
        }
        self.eltwise(op.kind, op.scalar, a, b)
    }
    /// [`Engine::eltwise_op`], its F32 result rounded once to BF16 where `bf16`
    /// (`Session::eltwise3_as`). The default runs the composition, the op then
    /// [`Engine::cast_float`]: bit for bit the native one.
    fn eltwise_op_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (out, dims) = self.eltwise_op(op, a, b, c)?;
        if !bf16 {
            return Ok((out, dims));
        }
        let narrow = self.cast_float(out, true);
        self.free(out);
        narrow
    }
    /// [`Engine::eltwise_blocks`] as [`Engine::eltwise_op_as`] takes it.
    fn eltwise_blocks_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (out, dims) = self.eltwise_blocks(op, a, b, c)?;
        if !bf16 {
            return Ok((out, dims));
        }
        let narrow = self.cast_float(out, true);
        self.free(out);
        narrow
    }
    /// [`Engine::eltwise_op`] over blocks of resident F32 buffers
    /// (`Session::eltwise_blocks`): each operand read where it lies, the
    /// result a new buffer of `a`'s block's dims.
    fn eltwise_blocks(
        &mut self,
        _op: tt_kernels::tensor::Eltwise,
        _a: BlockArg,
        _b: Option<BlockArg>,
        _c: Option<BlockArg>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Rotary position embedding as one op (`tt_kernels::session::Session::rope`): `x cos +
    /// rotate(x) sin` over blocks whose columns are heads of `head` columns.
    fn rope_blocks(
        &mut self,
        _x: BlockArg,
        _cos: BlockArg,
        _sin: BlockArg,
        _head: usize,
        _bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// `x^y` as `powf` (`tt_kernels::session::Session::pow`), result on the
    /// device.
    fn pow(&mut self, _x: BufferId, _y: PowArg) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
    /// Everything the engine's device has moved across its transport so far
    /// (`tt_device::Device::traffic`): tensors, descriptors, programs and
    /// polls alike. `None` if the engine has no single device to ask.
    fn device_traffic(&mut self) -> Option<tt_device::Traffic> {
        None
    }
    fn mesh_execution(&mut self) -> Option<tt_kernels::shard::FabricExecution> {
        None
    }
    /// Start capturing a trace (`tt_kernels::trace`; [`crate::Trace`]).
    fn begin_trace(&mut self) -> Result<(), TtError> {
        Err(no_traces())
    }
    /// End it: the trace's number.
    fn end_trace(&mut self) -> Result<u64, TtError> {
        Err(no_traces())
    }
    /// Start capturing a trace that applies the residency plan the last plan pass made, kept
    /// under `key` if it holds (`Session::begin_trace_planned_as`): `false`, starting nothing,
    /// without one.
    fn begin_trace_planned(&mut self, _key: u64) -> Result<bool, TtError> {
        Ok(false)
    }
    /// Keep the residency plan captured under `key` for later processes as `name`, and look for one
    /// there (`Session::keep_plan_as`). Nothing where the engine keeps no plans.
    fn keep_plan_as(&mut self, _key: u64, _name: &str) -> Result<(), TtError> {
        Ok(())
    }
    /// Start capturing a trace that applies the residency plan kept under `key`
    /// (`Session::begin_trace_cached`): `false`, starting nothing, without one.
    fn begin_trace_cached(&mut self, _key: u64) -> Result<bool, TtError> {
        Ok(false)
    }
    /// Whether the last plan pass made a plan for [`Engine::begin_trace_planned`] to apply
    /// (`Session::has_pending_plan`).
    fn has_pending_plan(&mut self) -> Result<bool, TtError> {
        Ok(false)
    }
    /// Evict every unit's programs, those traces hold too, for a capture refused with
    /// [`TtError::ProgramsScattered`] to be taken again (`Session::clear_unprotected_programs`).
    fn clear_unprotected_programs(&mut self) -> Result<(), TtError> {
        Err(TtError::unsupported(
            "this engine keeps no program cache to clear",
        ))
    }
    /// The same on the units alone that refused the capture (`Session::clear_scattered_programs`):
    /// `false`, clearing nothing, where the engine does not know them.
    fn clear_scattered_programs(&mut self) -> Result<bool, TtError> {
        Ok(false)
    }
    /// Whether captures begun from now deal their small ops from a hashed start unit, for a
    /// capture refused with [`TtError::ProgramsCrowded`] to be taken again
    /// (`Session::set_spread_capture`).
    fn set_spread_capture(&mut self, _on: bool) -> Result<(), TtError> {
        Err(TtError::unsupported(
            "this engine keeps no program cache to spread",
        ))
    }
    /// Whether captures begun from now that reuse their own GDDR share the live traces' scratch, for a
    /// caller that captures again on [`TtError::Outlived`] (`Session::set_scratch_sharing`). Nothing
    /// where the engine keeps no traces.
    fn set_scratch_sharing(&mut self, _on: bool) {}
    /// While `on`, what is made is kept past the open capture, if there is one
    /// (`Session::keep_past_capture`).
    fn keep_past_capture(&mut self, _on: bool) {}
    /// Start capturing a trace that, with residency on, plans the next and is kept only if it
    /// plans nothing (`Session::begin_trace_planning`: where it makes a plan, its trace is not
    /// stored and can only be released); otherwise [`Engine::begin_trace`].
    fn begin_trace_planning(&mut self) -> Result<(), TtError> {
        self.begin_trace()
    }
    /// Plan every capture from here on for L1 residency, in a region of `bytes` a unit (0: off;
    /// `Session::set_residency`).
    #[doc(hidden)]
    fn set_residency(&mut self, _bytes: u64) -> Result<(), TtError> {
        Err(no_traces())
    }
    /// How many captures the session has begun (`Session::probe_captures`).
    #[doc(hidden)]
    fn probe_captures(&mut self) -> Result<u64, TtError> {
        Err(no_traces())
    }
    /// Every unit's NC waits since last taken, zeroed (`Session::probe_nc_waits`).
    #[doc(hidden)]
    fn probe_nc_waits(&mut self) -> Result<Vec<[u32; 8]>, TtError> {
        Err(no_traces())
    }
    /// Program bytes replays have put back in the units' caches: the host's
    /// (`Session::restored_bytes`) and the B movers' (`Session::mover_restored_bytes`).
    #[doc(hidden)]
    fn probe_restored_bytes(&mut self) -> Result<(u64, u64), TtError> {
        Err(no_traces())
    }
    /// What every unit's program cache recorded since the last call, then logging on or off.
    fn probe_program_log(
        &mut self,
        _on: bool,
    ) -> Result<Vec<Vec<tt_kernels::program_cache::Event>>, TtError> {
        Err(no_traces())
    }
    /// Overwrite `input`'s values, replay `trace`, and read `output` back:
    /// one round trip.
    fn run_trace(
        &mut self,
        _trace: u64,
        _input: BufferId,
        _values: &[f32],
        _output: BufferId,
    ) -> Result<TraceRun, TtError> {
        Err(no_traces())
    }
    /// Give a trace back.
    fn release_trace(&mut self, _trace: u64) {}
    /// Name the device work queued from here on: the Burn op (or part) whose job
    /// runs next, kept in a capture's records (`Session::set_op_label`).
    fn set_op_label(&mut self, _label: &'static str) {}
    /// Name the model code's section of the device work queued from here on
    /// ([`crate::profile::section`]), kept in a capture's records (`Session::set_op_section`).
    fn set_op_section(&mut self, _section: &'static str) {}
    /// The ops `trace` captured, in order, each with its label and its share of
    /// every unit's stream (`tt_kernels::trace::OpRecord`).
    fn trace_ops(&mut self, _trace: u64) -> Result<Vec<tt_kernels::trace::OpRecord>, TtError> {
        Err(no_traces())
    }
    /// The number `trace` has in its session's startup records (`tt_kernels::trace::TraceId::raw`,
    /// the `trace` of a `startup::TraceRecord`), on an engine of one session.
    fn trace_record_id(&mut self, _trace: u64) -> Result<u64, TtError> {
        Err(no_traces())
    }
    /// What `trace` costs each unit: its stream's GDDR bytes and the program-cache bytes it
    /// holds, beside what every trace on the unit holds (`Session::trace_footprint`).
    /// Name `trace` for the profile mode's report.
    fn set_trace_name(&mut self, _trace: u64, _name: String) {}
    /// Turn the profile mode on (`Some`) or off (`None`, returning what it recorded):
    /// `Session::profile_mode`.
    fn profile_mode(
        &mut self,
        _options: Option<tt_kernels::profile_mode::ProfileOptions>,
    ) -> Result<Option<crate::profile::Profile>, TtError> {
        Err(TtError::Device(
            "this engine has no profile mode (`TT_PROFILE` is for a single card's KMD engine)"
                .into(),
        ))
    }
    /// What the profile mode has recorded so far.
    fn profile_report(&mut self) -> Result<Option<crate::profile::Profile>, TtError> {
        Ok(None)
    }
    /// [`Engine::profile_mode`] on every card the engine computes on, each card's profile in
    /// card order (a tensor-parallel device's two; one card's otherwise).
    fn profile_mode_cards(
        &mut self,
        options: Option<tt_kernels::profile_mode::ProfileOptions>,
    ) -> Result<Vec<crate::profile::Profile>, TtError> {
        Ok(self.profile_mode(options)?.into_iter().collect())
    }
    /// [`Engine::profile_report`] of every card, in card order.
    fn profile_reports(&mut self) -> Result<Vec<crate::profile::Profile>, TtError> {
        Ok(self.profile_report()?.into_iter().collect())
    }
    /// The tensor-parallel exchange meter (`crate::tp::probe_exchange_meter`).
    #[doc(hidden)]
    fn probe_exchange_meter(&mut self, _on: bool) -> Result<Vec<crate::tp::TraceMeter>, TtError> {
        Err(TtError::unsupported(
            "the exchange meter is a tensor-parallel device's (`TT_TOPOLOGY=tp:<a>,<b>`)",
        ))
    }
    fn trace_footprint(
        &mut self,
        _trace: u64,
    ) -> Result<Vec<Option<tt_kernels::trace::UnitFootprint>>, TtError> {
        Err(no_traces())
    }
    /// [`Engine::run_generic_trace`] with the timestamper on around the replay alone
    /// (`Session::profile_start`): every unit's data mover stamps its entries. The roles
    /// stamp only if the capture was made while profiling, which a capture through
    /// burn-tt never is. Each unit's buffer holds 1,024 events, so this is for small
    /// traces (a model of one layer); a larger one fails its sync. Silicon only.
    #[doc(hidden)]
    fn set_profile_buffer(&mut self, _bytes: Option<u64>) -> Result<(), TtError> {
        Err(no_traces())
    }
    /// GDDR bytes free on the fullest channel and in all (`Session::dram_free_bytes_by_channel`).
    #[doc(hidden)]
    fn gddr_free_bytes(&mut self) -> Result<(u64, u64), TtError> {
        Err(no_traces())
    }
    /// The session's host stages so far (`Session::host_times`): each stage's name, its time
    /// in ms, its count and its write calls. A diagnosis's snapshot.
    #[doc(hidden)]
    fn host_stage_times(&mut self) -> Result<Vec<(String, f64, u64, u64)>, TtError> {
        Err(no_traces())
    }
    /// Count what each op of every trace captured from here on moves through GDDR
    /// (`Session::set_count_trace_bytes`), read back with [`Engine::trace_ops`].
    #[doc(hidden)]
    fn set_count_trace_bytes(&mut self, _on: bool) -> Result<(), TtError> {
        Err(no_traces())
    }
    /// Let the traces captured from here on reuse their own tensors' GDDR
    /// (`Session::set_capture_reuse`); the previous setting.
    #[doc(hidden)]
    fn set_capture_reuse(&mut self, _on: bool) -> Result<bool, TtError> {
        Err(no_traces())
    }
    /// Keep `bytes` at the top of each unit's L1 arena for a persistent region in every trace
    /// captured from here on (`Session::set_l1_region`).
    #[doc(hidden)]
    fn set_l1_region(&mut self, _bytes: u64) -> Result<(), TtError> {
        Err(no_traces())
    }
    #[doc(hidden)]
    fn profile_generic_trace(
        &mut self,
        _trace: u64,
        _inputs: &[(BufferId, InputPayload)],
        _outputs: &[(BufferId, OutputKind)],
    ) -> Result<(GenericTraceRun, tt_kernels::profile::DeviceProfile), TtError> {
        Err(no_traces())
    }
    /// Copy `src` into `dst` on the device without allocating a new buffer.
    /// The state a trace snapshot is good for, before a build ([`DramBuffers::snapshot_state`]).
    fn snapshot_state(&mut self) -> Result<Vec<u8>, TtError> {
        Err(no_traces())
    }
    /// What was made since it was `start` ([`DramBuffers::take_snapshot`]).
    fn take_snapshot(&mut self, _start: &[u8]) -> Result<EngineSnapshot, TtError> {
        Err(no_traces())
    }
    /// Be the engine a snapshot was taken of ([`DramBuffers::read_snapshot`], [`DramBuffers::put_read`]).
    fn put_snapshot(
        &mut self,
        _start: &[u8],
        _state: &[u8],
        _contents: &[u8],
    ) -> Result<(), TtError> {
        Err(no_traces())
    }
    fn copy_into(&mut self, _src: BufferId, _dst: BufferId) -> Result<(), TtError> {
        Err(unsupported())
    }
    /// [`Engine::copy_into`] of each `(source, destination)`, no destination another tensor of the call:
    /// in one op where the engine has one.
    fn copy_all_into(&mut self, pairs: &[(BufferId, BufferId)]) -> Result<(), TtError> {
        pairs.iter().try_for_each(|&(s, d)| self.copy_into(s, d))
    }
    /// Each group's rows `(buffer, first, rows)`, as their tiles lie ([`crate::rows_to_host`]).
    fn rows_to_host(&mut self, _groups: &[RowGroup]) -> Result<Vec<Vec<u8>>, TtError> {
        Err(unsupported())
    }
    /// [`Engine::rows_to_host`]'s reverse.
    fn rows_from_host(&mut self, _groups: &[RowGroup], _from: &[&[u8]]) -> Result<(), TtError> {
        Err(unsupported())
    }
    /// Overwrite multiple inputs, replay `trace`, and read multiple outputs back.
    fn run_generic_trace(
        &mut self,
        _trace: u64,
        _inputs: &[(BufferId, InputPayload)],
        _outputs: &[(BufferId, OutputKind)],
    ) -> Result<GenericTraceRun, TtError> {
        Err(no_traces())
    }

    /// Sort every problem of `a`, a plane matrix (`tt_kernels::sfpu::sort`),
    /// along its axis positions: the sorted keys and, if `spec.indices`, the
    /// original indices. Both stay on the device.
    fn sort_planes(
        &mut self,
        _a: BufferId,
        _spec: tt_kernels::sfpu::sort::Spec,
    ) -> Result<SortedBuffers, TtError> {
        Err(unsupported())
    }

    /// A `dims` tensor drawn on the device by the seeded tile kernel
    /// (`tt_kernels::prng`), resident, with no upload.
    fn random_dram(
        &mut self,
        _dims: [usize; 2],
        _draw: crate::random::Draw,
        _base: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }

    /// Convert between resident F32 and physically packed IEEE binary16
    /// (`to_f16`), on Tensix. FP16 buffers share BF16's raw two-byte storage.
    fn cast_f16(
        &mut self,
        _id: BufferId,
        _to_f16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        Err(unsupported())
    }
}
