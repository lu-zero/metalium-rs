//! One server thread per attached device, owning its hardware.
//!
//! Burn requires tensors and devices to be `Send + Sync + 'static` and calls
//! ops from whatever thread it likes. The hardware is neither: a
//! `tt_device::Device` takes `&mut self` for everything, `Device<Kmd>` is not
//! `Sync`, and the simulator is a `!Send` process-wide singleton. So each
//! device's hardware lives on a thread of its own, created by [`attach`], and
//! ops send it jobs and block on the answer. The thread is also where the
//! hardware is *created*: [`attach`] runs the caller's factory there, which is
//! what lets a `!Send` simulator serve at all.
//!
//! Dropping the [`AttachGuard`] closes the job queue, waits for the thread, and
//! so drops the hardware -- which for silicon returns the chip to idle
//! (`tt_device::Device`'s `Drop`). One `Device` per chip applies here as
//! everywhere: attaching a chip twice is refused.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use tt_kernels::codec::{Reader, Writer};
use tt_kernels::tensor::{Block, BlockMove};

use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::matrix_eltwise::{ElementwiseMode, MatrixEltwiseOp, SrcPrecision};
use tt_kernels::session::{BatchedLayout, Session, TileChoice};

use crate::error::TtError;
use crate::{MatmulMode, TtDevice};
pub use tt_kernels::tensor::Elem;

/// What [`Engine::pow`] raises to: a buffer of the base's shape, a scalar, or
/// an `I32` buffer.
#[derive(Copy, Clone, Debug)]
pub enum PowArg {
    Tensor(BufferId),
    Scalar(f32),
    Int(BufferId),
}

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
    /// The two-card mesh this engine's card is one of (`crate::mesh_pair`): what a
    /// data-parallel exchange over the cards' Ethernet reaches through. `None` for a card on
    /// its own.
    fn mesh_pair(&mut self) -> Option<&mut dyn crate::mesh_pair::PairOps> {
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
    /// [`Engine::matmul_dram`] with a BF16 result (roadmap W1, native BF16 arithmetic): the F32
    /// product narrowed once, ties-even (`Session::bf16_from_f32`'s rounding). An engine with its
    /// own native product (`Session::matmul_dram_as`, each output rounded in `Dst` before a BF16
    /// pack, bit for bit this) takes it; the default runs the composition.
    fn matmul_dram_bf16(
        &mut self,
        a: BufferId,
        a_transposed: bool,
        b: BufferId,
        b_transposed: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (c, _) = self.matmul_dram(a, a_transposed, b, b_transposed)?;
        let out = self.cast_float(c, true);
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
    /// [`Engine::scatter_rows`] into `table` itself (`Session::scatter_rows_into`).
    fn scatter_rows_into(
        &mut self,
        _table: BufferId,
        _indices: BufferId,
        _values: BlockArg,
        _column: bool,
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

/// Input payload to write into a trace's input buffer before replay.
#[derive(Clone, Debug)]
pub enum InputPayload {
    F32(Vec<f32>),
    Bits(Vec<u32>),
}

/// Output data kind for trace readback.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OutputKind {
    F32,
    Bits,
}

/// Output payload downloaded from a trace's output buffer after replay.
#[derive(Clone, Debug)]
pub enum OutputPayload {
    F32(Vec<f32>),
    Bits(Vec<u32>),
}

impl OutputPayload {
    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            OutputPayload::F32(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_bits(&self) -> Option<&[u32]> {
        match self {
            OutputPayload::Bits(v) => Some(v),
            _ => None,
        }
    }
    pub fn into_f32(self) -> Option<Vec<f32>> {
        match self {
            OutputPayload::F32(v) => Some(v),
            _ => None,
        }
    }
}

/// Results and timings of a multi-tensor generic trace run.
#[derive(Clone, Debug, Default)]
pub struct GenericTraceRun {
    pub outputs: Vec<OutputPayload>,
    pub write: std::time::Duration,
    pub replay: std::time::Duration,
    pub read: std::time::Duration,
}

/// One [`crate::Trace::run`]: the output, and where its time went on the
/// device's side -- the input written from the host, the replay to its end,
/// and the output read back -- each a different cost (the first and last are
/// PCIe's, the middle the card's).
#[derive(Clone, Debug, Default)]
pub struct TraceRun {
    pub output: Vec<f32>,
    pub write: std::time::Duration,
    pub replay: std::time::Duration,
    pub read: std::time::Duration,
}

fn no_traces() -> TtError {
    TtError::unsupported("this engine does not capture traces")
}

fn unsupported() -> TtError {
    TtError::unsupported("this engine keeps no tensors on the device")
}

/// A tensor kept on the device: by the engine's own numbering inside an
/// [`Engine`]; by a process-wide number, never reused, on the caller's side
/// of the server (`server::Ids` translates).
pub type BufferId = u64;

/// The device-resident tensors of one engine: a [`Session`]'s `DramTensor`s by
/// id. The engines built on a `Session` -- [`KmdEngine`], and the simulator's in
/// `tt-tests` -- forward their DRAM methods here.
#[derive(Default)]
pub struct DramBuffers {
    elementwise: ElementwiseMode,
    next: BufferId,
    live: HashMap<BufferId, tt_kernels::tensor::DramTensor>,
    bf16: HashMap<BufferId, tt_kernels::bf16::Bf16Tensor>,
    next_trace: u64,
    traces: HashMap<u64, tt_kernels::trace::TraceId>,
    /// The profile mode's names for traces, by the session's trace number
    /// ([`DramBuffers::set_trace_name`]), kept after a trace is released.
    trace_names: std::collections::BTreeMap<u64, String>,
    /// While the profile mode is on: each replay's input write, replay and output read, by the
    /// session's trace number.
    replay_times: Option<std::collections::BTreeMap<u64, Vec<[std::time::Duration; 4]>>>,
    /// Row-parallel weights held as two `K` row blocks (`TT_ROW_PARALLEL=halves`, the Megatron
    /// layout's one-card oracle: [`DramBuffers::place_split`]): each weight's id and its halves'.
    halves: HashMap<BufferId, [BufferId; 2]>,
    /// Route tables' constants by shape (`Session::route_plan`): uploaded the first time
    /// a chunk of that shape routes, kept for the traces that read them.
    route_plans: HashMap<tt_kernels::route::RouteShape, tt_kernels::route::RoutePlan>,
}

/// [`DramBuffers`]' own state, as a snapshot holds it.
struct Tables {
    next: BufferId,
    live: HashMap<BufferId, tt_kernels::tensor::DramTensor>,
    bf16: HashMap<BufferId, tt_kernels::bf16::Bf16Tensor>,
    next_trace: u64,
    traces: HashMap<u64, tt_kernels::trace::TraceId>,
    route_plans: HashMap<tt_kernels::route::RouteShape, tt_kernels::route::RoutePlan>,
}

impl Tables {
    fn read(r: &mut Reader, of: &[tt_isa::dram::DramChannel]) -> Option<Tables> {
        use tt_kernels::{bf16::Bf16Tensor, route::RoutePlan, tensor::DramTensor, trace::TraceId};
        Some(Tables {
            next: r.u64()?,
            live: (r.all(|r| Some((r.u64()?, DramTensor::read_from(r, of)?)))?)
                .into_iter()
                .collect(),
            bf16: (r.all(|r| Some((r.u64()?, Bf16Tensor::read_from(r, of)?)))?)
                .into_iter()
                .collect(),
            next_trace: r.u64()?,
            traces: (r.all(|r| Some((r.u64()?, TraceId::from_raw(r.u64()?))))?)
                .into_iter()
                .collect(),
            route_plans: (r.all(|r| RoutePlan::read_from(r, of))?)
                .into_iter()
                .map(|p| (p.shape, p))
                .collect(),
        })
    }
}

/// A snapshot read and found this engine's ([`DramBuffers::read_snapshot`]).
pub struct ReadEngine {
    session: tt_kernels::session::ReadSnapshot,
    tables: Tables,
}

/// What a build added to an engine ([`DramBuffers::take_snapshot`]).
#[derive(Clone, Debug, Default)]
pub struct EngineSnapshot {
    /// Everything but tensor contents, for [`DramBuffers::read_snapshot`].
    pub state: Vec<u8>,
    /// The tensors' bytes and the traces'.
    pub contents: Vec<u8>,
    /// The buffers made since, and each one's `[rows, cols]`.
    pub made: Vec<(BufferId, [usize; 2])>,
}

impl DramBuffers {
    /// [`Engine::place_split`] on one card: nothing, unless `TT_ROW_PARALLEL=halves`
    /// (`crate::tp::set_row_parallel_halves`) and `dim` is 0 (a row-parallel projection, `o` or
    /// `down`): then the weight is held as two `K` row blocks split where two cards in the
    /// Megatron layout split it (`crate::tp::row_split`), and every product over it is the halves'
    /// arithmetic (`Session::matmul_dram_halves_as`), bit for bit the two cards'. The
    /// halves are read only as a product's `B`, cast (stored) half by half, and freed together;
    /// anything else is refused by name.
    pub fn place_split<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
        dim: usize,
        segments: &[(usize, usize)],
    ) -> Result<(), TtError> {
        if dim != 0 || !crate::tp::row_parallel_halves()? {
            return Ok(());
        }
        let [rows, cols] = {
            let t = self.operand(id)?;
            [t.rows, t.cols]
        };
        if segments.iter().map(|s| s.0).sum::<usize>() != rows {
            return Err(TtError::Device(format!(
                "row-parallel halves: segments {segments:?} do not make the weight's {rows} rows"
            )));
        }
        let Some(h) = crate::tp::row_split(segments)? else {
            return Ok(());
        };
        let mut halves = [BufferId::MAX; 2];
        for (c, (k0, kc)) in [(0, h), (h, rows - h)].into_iter().enumerate() {
            let moves = [BlockMove {
                from: [k0, 0],
                to: [0, 0],
                extent: [kc, cols],
                transposed: false,
            }];
            match self.copy_blocks(s, id, &moves, [kc, cols]) {
                Ok((half, _)) => halves[c] = half,
                Err(e) => {
                    if c == 1 {
                        self.free(s, halves[0]);
                    }
                    return Err(e);
                }
            }
        }
        self.free(s, id);
        self.halves.insert(id, halves);
        Ok(())
    }

    /// A weight held as halves read by anything but a product with it as `B`.
    fn halves_refused(&self, id: BufferId) -> TtError {
        let dims = |i: BufferId| {
            self.operand(i)
                .map(|t| [t.rows, t.cols])
                .unwrap_or_default()
        };
        let h = self.halves[&id];
        TtError::unsupported(format!(
            "row-parallel halves (TT_ROW_PARALLEL=halves): buffer {id}, a weight held as two `K` \
             row blocks {:?} and {:?}, is read only as a product's `B`, untransposed, by at most \
             32 rows of `A`",
            dims(h[0]),
            dims(h[1])
        ))
    }

    /// `f` on each half of a weight held as halves, the results a weight held as halves.
    fn per_half<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
        mut f: impl FnMut(
            &mut Self,
            &mut Session<T>,
            BufferId,
        ) -> Result<(BufferId, [usize; 2]), TtError>,
    ) -> Option<Result<(BufferId, [usize; 2]), TtError>> {
        let h = *self.halves.get(&id)?;
        let lo = match f(self, s, h[0]) {
            Ok(r) => r,
            Err(e) => return Some(Err(e)),
        };
        let hi = match f(self, s, h[1]) {
            Ok(r) => r,
            Err(e) => {
                self.free(s, lo.0);
                return Some(Err(e));
            }
        };
        self.next += 1;
        self.halves.insert(self.next, [lo.0, hi.0]);
        Some(Ok((self.next, [lo.1[0] + hi.1[0], lo.1[1]])))
    }
    /// Configure before attachment. There is no setter on an attached engine.
    pub fn with_elementwise_mode(mut self, mode: ElementwiseMode) -> Self {
        self.elementwise = mode;
        self
    }
    pub fn elementwise_mode(&self) -> ElementwiseMode {
        self.elementwise
    }

    fn matrix_eltwise<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        precision: SrcPrecision,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        use tt_kernels::kind;
        let operation = match op.kind {
            kind::ADD | kind::ADD_SCALAR => MatrixEltwiseOp::Add,
            kind::SUB => MatrixEltwiseOp::Sub,
            kind::MUL | kind::MUL_SCALAR => MatrixEltwiseOp::Mul,
            _ => return Err(unsupported()),
        };
        let error = |e: tt_kernels::tensor::TensorError| TtError::from(e);
        let packed = self.bf16.contains_key(&a);
        let scalar = if b.is_none() {
            Some(
                s.metadata(&[op.scalar.to_bits()], [1, 1], Elem::F32)
                    .map_err(error)?,
            )
        } else {
            None
        };
        let packed_scalar = if packed {
            scalar
                .as_ref()
                .map(|t| s.bf16_from_f32(t).map_err(error))
                .transpose()
        } else {
            Ok(None)
        };
        let result = (|| {
            let packed_scalar = packed_scalar.as_ref().map_err(Clone::clone)?;
            if packed {
                let ta = self.bf16.get(&a).unwrap();
                let tb = if let Some(b) = b {
                    self.bf16.get(&b).ok_or_else(unsupported)?
                } else {
                    packed_scalar.as_ref().unwrap()
                };
                s.matrix_eltwise_bf16(operation, ta, tb, fidelity)
                    .map_err(error)
            } else {
                let ta = self.get(a)?;
                let tb = if let Some(b) = b {
                    self.get(b)?
                } else {
                    scalar.as_ref().unwrap()
                };
                s.matrix_eltwise(operation, ta, tb, precision, fidelity)
                    .map_err(error)
            }
        })();
        if let Ok(Some(t)) = packed_scalar {
            let _ = s.free_bf16(t);
        }
        if let Some(t) = scalar {
            let _ = s.free(t);
        }
        Ok(self.insert(result?))
    }

    pub fn pool_bf16<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        windows: &[Vec<[usize; 2]>],
        divisors: &[usize],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let input = self
            .bf16
            .get(&a)
            .ok_or_else(|| TtError::Device(format!("no BF16 buffer {a}")))?;
        let out = s
            .bf16_pool_windows(input, windows, divisors, dims)
            .map_err(TtError::from)?;
        Ok(self.insert(out))
    }
    pub fn upload_bf16<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        bits: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<BufferId, TtError> {
        let t = s.upload_bf16(bits, rows, cols).map_err(TtError::from)?;
        Ok(self.insert_bf16(t).0)
    }

    pub fn download_bf16<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
    ) -> Result<Vec<u16>, TtError> {
        let t = self
            .bf16
            .get(&id)
            .ok_or_else(|| TtError::Device(format!("no BF16 buffer {id}")))?;
        s.download_bf16(t).map_err(TtError::from)
    }

    /// [`DramBuffers::cast_float`] of a block of `a`'s buffer (`Session::cast_block`).
    pub fn cast_block<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BlockArg,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let t = self.operand(a.id)?;
        let to = if bf16 { Elem::BF16 } else { Elem::F32 };
        let block = tt_kernels::tensor::BlockOperand {
            tensor: &t,
            at: a.at,
            dims: a.dims,
        };
        let made = s.cast_block(block, to).map_err(TtError::from)?;
        Ok(self.insert_any(made))
    }

    pub fn cast_float<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(r) = self.per_half(s, id, |b, s, i| b.cast_float(s, i, bf16)) {
            return r;
        }
        if bf16 {
            let t = s.bf16_from_f32(self.get(id)?).map_err(TtError::from)?;
            Ok(self.insert_bf16(t))
        } else {
            let t = self
                .bf16
                .get(&id)
                .ok_or_else(|| TtError::Device(format!("no BF16 buffer {id}")))?;
            let t = s.bf16_to_f32(t).map_err(TtError::from)?;
            Ok(self.insert(t))
        }
    }

    pub fn cast_bfp<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
        format: Option<tt_kernels::bfp::BfpFormat>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(r) = self.per_half(s, id, |b, s, i| b.cast_bfp(s, i, format)) {
            return r;
        }
        let error = |e: tt_kernels::tensor::TensorError| TtError::from(e);
        if let Some(format) = format {
            let t = s.store_bfp(self.get(id)?, format).map_err(error)?;
            Ok(self.insert(t))
        } else {
            let t = self.bfp(id)?;
            let t = s.bfp_to_f32(&t).map_err(error)?;
            Ok(self.insert(t))
        }
    }

    pub fn cast_bf16_storage<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
        store: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(r) = self.per_half(s, id, |b, s, i| b.cast_bf16_storage(s, i, store)) {
            return r;
        }
        let t = self.get(id)?;
        let out = if store {
            s.store_bf16(t)
        } else {
            s.widen_bf16(t)
        }
        .map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub(crate) fn insert_bf16(
        &mut self,
        t: tt_kernels::bf16::Bf16Tensor,
    ) -> (BufferId, [usize; 2]) {
        let dims = [t.rows, t.cols];
        self.next += 1;
        self.bf16.insert(self.next, t);
        (self.next, dims)
    }
    /// The buffers and the session's state (`Session::snapshot_state`, which reads a few tiles of each
    /// buffer): engines of equal states do the same with the same jobs. An error where a trace lives.
    pub fn snapshot_state<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
    ) -> Result<Vec<u8>, TtError> {
        let mut w = Writer::default();
        w.bytes(&s.snapshot_state(&self.held())?);
        self.write_tables(&mut w)?;
        Ok(w.0)
    }

    /// Every buffer's place, in the order of their numbers.
    fn held(&self) -> Vec<&tt_kernels::tensor::Placement> {
        let live = self.live.iter().map(|(id, t)| (id, &t.placement));
        let bf16 = self.bf16.iter().map(|(id, t)| (id, t.placement()));
        let mut all: Vec<_> = live.chain(bf16).collect();
        all.sort_unstable_by_key(|&(id, _)| id);
        all.into_iter().map(|(_, p)| p).collect()
    }

    /// What was made since the state was `start`: the session's (`Session::take_snapshot`), and the
    /// buffers and traces by number. Refused where a buffer of `start` is gone: whoever held it then holds
    /// it in the next process. `meshed`: the traces that exchange with the other card, whose snapshot is
    /// taken with this one.
    pub fn take_snapshot<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
        start: &[u8],
        meshed: &[tt_kernels::trace::TraceId],
    ) -> Result<EngineSnapshot, TtError> {
        let mut r = Reader(start);
        let whole = || TtError::Device("a snapshot's start that is not whole".into());
        let of = s.dram_channels()?;
        let session = r.bytes().ok_or_else(whole)?;
        let before = Tables::read(&mut r, &of).ok_or_else(whole)?;
        let same = before
            .live
            .iter()
            .all(|(id, t)| self.live.get(id) == Some(t))
            && before
                .bf16
                .iter()
                .all(|(id, t)| self.bf16.get(id) == Some(t));
        if !same {
            return Err(TtError::Device(
                "a buffer made before the build was freed or replaced during it".into(),
            ));
        }
        let taken = s.take_snapshot_beside(session, meshed)?;
        let mut w = Writer::default();
        w.bytes(&taken.state);
        self.write_tables(&mut w)?;
        let live = self.live.iter().map(|(&id, t)| (id, [t.rows, t.cols]));
        let bf16 = self.bf16.iter().map(|(&id, t)| (id, [t.rows, t.cols]));
        let mut made: Vec<_> = live
            .chain(bf16)
            .filter(|(id, _)| !before.live.contains_key(id) && !before.bf16.contains_key(id))
            .collect();
        made.sort_unstable();
        Ok(EngineSnapshot {
            state: w.0,
            contents: taken.contents,
            made,
        })
    }

    /// Be the engine a snapshot was taken of, its build begun at `start` (`Session::put_snapshot`): each
    /// buffer and trace has its number there. Read here, and refused where the state here is not `start`;
    /// [`DramBuffers::put_read`] then changes the engine. `bytes`, `meshed`: `Session::read_snapshot`'s.
    pub fn read_snapshot<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
        start: &[u8],
        state: &[u8],
        bytes: usize,
        meshed: &[tt_kernels::trace::TraceId],
    ) -> Result<ReadEngine, TtError> {
        if self.snapshot_state(s)? != start {
            return Err(TtError::Device(
                "what is on the card is not what was there when the snapshot was made".into(),
            ));
        }
        let whole = || TtError::Device("a snapshot that is not whole".into());
        let of = s.dram_channels()?;
        let session = Reader(start).bytes().ok_or_else(whole)?;
        let mut r = Reader(state);
        let after = r.bytes().ok_or_else(whole)?;
        let tables = Tables::read(&mut r, &of).filter(|_| r.0.is_empty());
        let tables = tables.ok_or_else(whole)?;
        let session = s.read_snapshot(session, &self.held(), after, bytes, meshed)?;
        Ok(ReadEngine { session, tables })
    }

    /// Be the engine `read` was read of, with the snapshot's `contents`.
    pub fn put_read<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        read: ReadEngine,
        contents: &[u8],
    ) -> Result<(), TtError> {
        let ReadEngine { session, tables } = read;
        s.put_read(session, contents)?;
        self.next = tables.next;
        self.live = tables.live;
        self.bf16 = tables.bf16;
        self.next_trace = tables.next_trace;
        self.traces = tables.traces;
        self.route_plans = tables.route_plans;
        Ok(())
    }

    /// As [`Tables::read`] reads.
    fn write_tables(&self, w: &mut Writer) -> Result<(), TtError> {
        if !self.halves.is_empty() {
            return Err(TtError::Device(
                "weights held as two halves are in no snapshot".into(),
            ));
        }
        fn sorted<V>(m: &HashMap<u64, V>) -> Vec<(&u64, &V)> {
            let mut all: Vec<_> = m.iter().collect();
            all.sort_unstable_by_key(|(&id, _)| id);
            all
        }
        w.u64(self.next);
        w.all(&sorted(&self.live), |w, (&id, t)| {
            w.u64(id);
            t.write_to(w);
        });
        w.all(&sorted(&self.bf16), |w, (&id, t)| {
            w.u64(id);
            t.write_to(w);
        });
        w.u64(self.next_trace);
        w.all(&sorted(&self.traces), |w, (&id, t)| {
            w.u64(id);
            w.u64(t.raw());
        });
        let mut plans: Vec<_> = self.route_plans.values().collect();
        plans.sort_unstable_by_key(|p| (p.shape.tokens, p.shape.k, p.shape.experts));
        w.all(&plans, |w, p| p.write_to(w));
        Ok(())
    }

    pub fn begin_trace<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
    ) -> Result<(), TtError> {
        s.begin_trace().map_err(TtError::from)
    }

    pub fn begin_trace_planned<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        key: u64,
    ) -> Result<bool, TtError> {
        s.begin_trace_planned_as(key).map_err(TtError::from)
    }

    pub fn begin_trace_cached<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        key: u64,
    ) -> Result<bool, TtError> {
        s.begin_trace_cached(key).map_err(TtError::from)
    }

    pub fn begin_trace_planning<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
    ) -> Result<(), TtError> {
        s.begin_trace_planning().map_err(TtError::from)
    }

    pub fn end_trace<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
    ) -> Result<u64, TtError> {
        let id = s.end_trace().map_err(TtError::from)?;
        self.next_trace += 1;
        self.traces.insert(self.next_trace, id);
        Ok(self.next_trace)
    }

    pub fn run_trace<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        trace: u64,
        input: BufferId,
        values: &[f32],
        output: BufferId,
    ) -> Result<TraceRun, TtError> {
        use std::time::Instant;
        let id = *self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        // The write waits for what was queued first: that wait is not the
        // write's.
        s.sync().map_err(TtError::from)?;
        let t0 = Instant::now();
        s.write(self.get(input)?, values).map_err(TtError::from)?;
        let t1 = Instant::now();
        s.replay(id).map_err(TtError::from)?;
        s.sync().map_err(TtError::from)?;
        let t2 = Instant::now();
        let output = self.download(s, output)?;
        Ok(TraceRun {
            output,
            write: t1 - t0,
            replay: t2 - t1,
            read: t2.elapsed(),
        })
    }

    /// `trace`'s number in the session (`tt_kernels::trace::TraceId::raw`).
    pub fn trace_record_id(&self, trace: u64) -> Result<u64, TtError> {
        self.traces
            .get(&trace)
            .map(|id| id.raw())
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))
    }

    pub fn trace_ops<T: tt_device::Transport>(
        &self,
        s: &Session<T>,
        trace: u64,
    ) -> Result<Vec<tt_kernels::trace::OpRecord>, TtError> {
        let id = *self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        Ok(s.trace_ops(id).map_err(TtError::from)?.to_vec())
    }

    pub fn trace_footprint<T: tt_device::Transport>(
        &self,
        s: &Session<T>,
        trace: u64,
    ) -> Result<Vec<Option<tt_kernels::trace::UnitFootprint>>, TtError> {
        let id = *self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        s.trace_footprint(id).map_err(TtError::from)
    }

    pub fn release_trace<T: tt_device::Transport>(&mut self, s: &mut Session<T>, trace: u64) {
        if let Some(id) = self.traces.remove(&trace) {
            let _ = s.release_trace(id);
        }
    }

    /// Where the tiles of each group's rows lie, whatever their storage.
    fn row_placements(
        &self,
        groups: &[RowGroup],
    ) -> Result<Vec<Vec<tt_kernels::tensor::Placement>>, TtError> {
        let one = |&(id, at, rows): &(BufferId, usize, usize)| {
            if let Some(t) = self.bf16.get(&id) {
                return Ok(t.rows_view(at, rows)?.placement().clone());
            }
            if self.is_bfp(id) {
                return Err(TtError::Device("rows of a packed tensor".into()));
            }
            Ok(self.get(id)?.rows_view(at, rows)?.placement)
        };
        let of = groups.iter().map(|g| g.iter().map(one).collect());
        of.collect()
    }

    /// [`Engine::rows_to_host`].
    pub fn rows_to_host<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
        groups: &[RowGroup],
    ) -> Result<Vec<Vec<u8>>, TtError> {
        Ok(s.slots_to_host(&self.row_placements(groups)?)?)
    }

    /// [`Engine::rows_from_host`].
    pub fn rows_from_host<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
        groups: &[RowGroup],
        from: &[&[u8]],
    ) -> Result<(), TtError> {
        Ok(s.slots_from_host(&self.row_placements(groups)?, from)?)
    }

    pub fn copy_into<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        src: BufferId,
        dst: BufferId,
    ) -> Result<(), TtError> {
        if let Ok(src_t) = self.bfp(src) {
            let dst_t = self
                .bfp(dst)
                .map_err(|_| TtError::Device("copy_into storage formats differ".into()))?;
            return s.copy_into_bfp(&src_t, &dst_t).map_err(TtError::from);
        }
        if self.is_bfp(dst) {
            return Err(TtError::Device("copy_into storage formats differ".into()));
        }
        if let Some(src_t) = self.bf16.get(&src) {
            let dst_t = self
                .bf16
                .get(&dst)
                .ok_or_else(|| TtError::Device("copy_into storage formats differ".into()))?;
            return s.copy_into_bf16(src_t, dst_t).map_err(TtError::from);
        }
        if self.bf16.contains_key(&dst) {
            return Err(TtError::Device("copy_into storage formats differ".into()));
        }
        let src_t = self.get(src)?;
        let dst_t = self.get(dst)?;
        s.copy_into(src_t, dst_t).map_err(TtError::from)
    }

    /// [`Engine::copy_all_into`]: the F32 pairs in one op, any other by itself.
    pub fn copy_all_into<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        pairs: &[(BufferId, BufferId)],
    ) -> Result<(), TtError> {
        let packed = |id| self.is_bfp(id) || self.bf16.contains_key(&id);
        let (others, plain): (Vec<_>, Vec<_>) =
            (pairs.iter().copied()).partition(|&(a, b)| packed(a) || packed(b));
        for (src, dst) in others {
            self.copy_into(s, src, dst)?;
        }
        let plain = plain.into_iter();
        let plain = plain
            .map(|(a, b)| Ok((self.get(a)?, self.get(b)?)))
            .collect::<Result<Vec<_>, TtError>>()?;
        s.copy_all_into(&plain).map_err(TtError::from)
    }

    pub fn run_generic_trace<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        trace: u64,
        inputs: &[(BufferId, InputPayload)],
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<GenericTraceRun, TtError> {
        use std::time::Instant;
        let id = *self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        s.sync().map_err(TtError::from)?;
        let t0 = Instant::now();
        self.write_trace_inputs(s, inputs)?;
        let t1 = Instant::now();
        s.replay(id).map_err(TtError::from)?;
        s.sync().map_err(TtError::from)?;
        let t2 = Instant::now();
        let out_data = self.read_trace_outputs(s, outputs)?;
        let run = GenericTraceRun {
            outputs: out_data,
            write: t1 - t0,
            replay: t2 - t1,
            read: t2.elapsed(),
        };
        if let Some(times) = self.replay_times.as_mut() {
            times.entry(id.raw()).or_default().push([
                crate::profile::take_host_inputs(),
                run.write,
                run.replay,
                run.read,
            ]);
        }
        Ok(run)
    }

    /// Name trace `trace` for the profile mode's report.
    pub fn set_trace_name(&mut self, trace: u64, name: String) {
        if let Some(id) = self.traces.get(&trace) {
            self.trace_names.insert(id.raw(), name);
        }
    }

    /// Turn the profile mode on or off (`Session::profile_mode`), keeping each replay's timing
    /// while it is on; off, what it recorded, with the traces' names.
    pub fn profile_mode<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        options: Option<tt_kernels::profile_mode::ProfileOptions>,
    ) -> Result<Option<crate::profile::Profile>, TtError> {
        let on = options.is_some();
        let device = s.profile_mode(options).map_err(TtError::from)?;
        let profile = device.map(|device| self.profile(s, device));
        self.replay_times = on.then(Default::default);
        Ok(profile)
    }

    /// What the profile mode has recorded so far.
    pub fn profile_report<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
    ) -> Result<Option<crate::profile::Profile>, TtError> {
        let device = s.profile_report().map_err(TtError::from)?;
        Ok(device.map(|device| self.profile(s, device)))
    }

    fn profile<T: tt_device::Transport>(
        &self,
        s: &Session<T>,
        device: tt_kernels::profile_mode::ProfileReport,
    ) -> crate::profile::Profile {
        crate::profile::Profile {
            device,
            names: self.trace_names.clone(),
            replays: self.replay_times.clone().unwrap_or_default(),
            host: crate::profile::session_text(s),
        }
    }

    pub fn profile_generic_trace<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        trace: u64,
        inputs: &[(BufferId, InputPayload)],
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<(GenericTraceRun, tt_kernels::profile::DeviceProfile), TtError> {
        use std::time::Instant;
        let id = *self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        s.sync().map_err(TtError::from)?;
        let t0 = Instant::now();
        self.write_trace_inputs(s, inputs)?;
        // The inputs' writes land first, so the stamps hold the replay alone.
        s.sync().map_err(TtError::from)?;
        s.profile_start().map_err(TtError::from)?;
        let t1 = Instant::now();
        s.replay(id).map_err(TtError::from)?;
        s.sync().map_err(TtError::from)?;
        let t2 = Instant::now();
        let profile = s.profile_stop().map_err(TtError::from)?;
        let out_data = self.read_trace_outputs(s, outputs)?;
        Ok((
            GenericTraceRun {
                outputs: out_data,
                write: t1 - t0,
                replay: t2 - t1,
                read: t2.elapsed(),
            },
            profile,
        ))
    }

    /// Write each of a generic trace's inputs into its buffer.
    pub fn write_trace_inputs<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
        inputs: &[(BufferId, InputPayload)],
    ) -> Result<(), TtError> {
        for (input_id, payload) in inputs {
            let t = self.get(*input_id)?;
            match payload {
                InputPayload::F32(v) => s.write(t, v).map_err(TtError::from)?,
                InputPayload::Bits(v) => s.write_bits(t, v).map_err(TtError::from)?,
            }
        }
        Ok(())
    }

    /// Download each of a generic trace's outputs as it asks.
    pub fn read_trace_outputs<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<Vec<OutputPayload>, TtError> {
        let mut out_data = Vec::with_capacity(outputs.len());
        for &(output_id, kind) in outputs {
            match kind {
                OutputKind::F32 => out_data.push(OutputPayload::F32(self.download(s, output_id)?)),
                OutputKind::Bits => {
                    let data = s
                        .download_bits(self.get(output_id)?)
                        .map_err(TtError::from)?;
                    out_data.push(OutputPayload::Bits(data));
                }
            }
        }
        Ok(out_data)
    }

    pub fn upload<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        values: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<BufferId, TtError> {
        let t = s.upload(values, rows, cols).map_err(TtError::from)?;
        self.next += 1;
        self.live.insert(self.next, t);
        Ok(self.next)
    }

    /// [`DramBuffers::upload_bfp`] of the `[rows, cols]` block at column `col0` of a wider
    /// row-major matrix whose rows are `stride` values apart (`Session::upload_bfp_part`).
    #[allow(clippy::too_many_arguments)]
    pub fn upload_bfp_part<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        values: &[f32],
        stride_col0: [usize; 2],
        rows: usize,
        cols: usize,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let t = s
            .upload_bfp_part(values, stride_col0, rows, cols, format)
            .map_err(TtError::from)?;
        Ok(self.insert(t).0)
    }

    pub fn upload_bfp_source<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        source: &dyn tt_kernels::source::RowSource,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let t = s.upload_bfp_source(source, format).map_err(TtError::from)?;
        Ok(self.insert(t).0)
    }

    pub fn upload_bfp<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        values: &[f32],
        rows: usize,
        cols: usize,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let t = s
            .upload_bfp(values, rows, cols, format)
            .map_err(TtError::from)?;
        Ok(self.insert(t).0)
    }

    pub fn metadata<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        bits: &[u32],
        dims: [usize; 2],
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let t = s.metadata(bits, dims, elem).map_err(TtError::from)?;
        Ok(self.insert(t).0)
    }

    pub fn download<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
    ) -> Result<Vec<f32>, TtError> {
        // A BF16 buffer (a trace's BF16 output among them) widened exactly: each value one it was.
        if let Some(t) = self.bf16.get(&id) {
            let bits = s.download_bf16(t).map_err(TtError::from)?;
            return Ok(bits
                .into_iter()
                .map(|b| f32::from_bits(u32::from(b) << 16))
                .collect());
        }
        if let Ok(t) = self.bfp(id) {
            return s.download_bfp(&t).map_err(TtError::from);
        }
        let t = self.get(id)?;
        s.download(t).map_err(TtError::from)
    }

    pub fn pow<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BufferId,
        y: PowArg,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        use tt_kernels::session::PowExponent;
        let tx = self.get(x)?.clone();
        let ty = match y {
            PowArg::Tensor(b) | PowArg::Int(b) => Some(self.get(b)?.clone()),
            PowArg::Scalar(_) => None,
        };
        let exp = match (y, &ty) {
            (PowArg::Tensor(_), Some(t)) => PowExponent::Tensor(t),
            (PowArg::Int(_), Some(t)) => PowExponent::Int(t),
            (PowArg::Scalar(v), _) => PowExponent::Scalar(v),
            _ => unreachable!(),
        };
        let c = s.pow(&tx, exp).map_err(TtError::from)?;
        let dims = [c.rows, c.cols];
        self.next += 1;
        self.live.insert(self.next, c);
        Ok((self.next, dims))
    }

    pub fn upload_bits<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        bits: &[u32],
        rows: usize,
        cols: usize,
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let t = s
            .upload_bits(bits, rows, cols, elem)
            .map_err(TtError::from)?;
        self.next += 1;
        self.live.insert(self.next, t);
        Ok(self.next)
    }

    pub fn download_bits<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
    ) -> Result<Vec<u32>, TtError> {
        let t = self.get(id)?;
        s.download_bits(t).map_err(TtError::from)
    }

    pub fn free<T: tt_device::Transport>(&mut self, s: &mut Session<T>, id: BufferId) {
        if let Some(h) = self.halves.remove(&id) {
            self.free(s, h[0]);
            self.free(s, h[1]);
        }
        if let Some(t) = self.live.remove(&id) {
            let _ = s.free(t);
        }
        if let Some(t) = self.bf16.remove(&id) {
            let _ = s.free_bf16(t);
        }
    }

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

    /// `t` under a new id: a BF16 tensor among the BF16 buffers, every other in the live map.
    pub(crate) fn insert_any(
        &mut self,
        t: tt_kernels::tensor::DramTensor,
    ) -> (BufferId, [usize; 2]) {
        match t.as_bf16() {
            Some(bf16) => self.insert_bf16(bf16),
            None => self.insert(t),
        }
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

    pub fn gather_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        sources: &[BufferId],
        rows: &[(usize, usize)],
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ts = sources
            .iter()
            .map(|&id| self.get(id).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        let refs: Vec<_> = ts.iter().collect();
        let c = s.gather_rows(&refs, rows, cols).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn pick_columns<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (ti, tx) = (self.get(input)?.clone(), self.get(indices)?.clone());
        let c = s.pick_columns(&ti, &tx).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn select_add_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        t: BufferId,
        indices: BufferId,
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tt, ti, tv) = (
            self.get(t)?.clone(),
            self.get(indices)?.clone(),
            self.get(value)?.clone(),
        );
        let c = s.select_add_rows(&tt, &ti, &tv).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn rows_add<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        t: BufferId,
        indices: &[usize],
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tt, tv) = (self.get(t)?.clone(), self.get(value)?.clone());
        let c = s.rows_add(&tt, indices, &tv).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn assign_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        t: BufferId,
        value: BufferId,
        rows: &[(usize, usize)],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tt, tv) = (self.get(t)?.clone(), self.get(value)?.clone());
        let c = s.assign_rows(&tt, &tv, rows).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    /// [`Session::scatter_rows`]: a 32-bit table, or a two-byte one (a BF16 KV cache) whose
    /// rows move whole; a BFP one refused.
    pub fn scatter_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        table: BufferId,
        indices: BufferId,
        values: BufferId,
        column: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.refuse_bfp_scatter([table, values])?;
        let (tt, ti, tv) = (
            self.operand(table)?,
            self.get(indices)?.clone(),
            self.operand(values)?,
        );
        let c = s
            .scatter_rows(&tt, &ti, &tv, column)
            .map_err(TtError::from)?;
        Ok(self.insert_any(c))
    }

    fn refuse_bfp_scatter(&self, buffers: [BufferId; 2]) -> Result<(), TtError> {
        match buffers.iter().any(|&b| self.is_bfp(b)) {
            true => Err(TtError::Device(
                "a row scatter of a BFP table is not implemented".into(),
            )),
            false => Ok(()),
        }
    }

    pub fn scatter_rows_into<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
        column: bool,
    ) -> Result<(), TtError> {
        self.refuse_bfp_scatter([table, values.id])?;
        let (tt, tv) = (self.operand(table)?, self.operand(values.id)?);
        let ti = self.get(indices)?;
        let block = tt_kernels::tensor::BlockOperand {
            tensor: &tv,
            at: values.at,
            dims: values.dims,
        };
        s.scatter_rows_into_block(&tt, ti, block, column)
            .map_err(TtError::from)
    }

    /// [`Session::write_row_runs`]: `dst`'s rows written in place from `src`'s, 32-bit buffers
    /// both (a short convolution's state, its window).
    pub fn write_row_runs<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        dst: BufferId,
        src: BufferId,
        runs: &[(usize, usize, usize)],
    ) -> Result<(), TtError> {
        let (td, ts) = (self.get(dst)?.clone(), self.get(src)?.clone());
        s.write_row_runs(&td, &ts, runs).map_err(TtError::from)
    }

    /// [`Session::scatter_row_segments_into`]: a 32-bit table, or a BF16 one (a BF16 KV cache);
    /// a BFP one refused.
    pub fn scatter_row_segments_into<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
    ) -> Result<(), TtError> {
        self.refuse_bfp_scatter([table, values.id])?;
        let (tt, tv) = (self.operand(table)?, self.operand(values.id)?);
        let ti = self.get(indices)?;
        let block = tt_kernels::tensor::BlockOperand {
            tensor: &tv,
            at: values.at,
            dims: values.dims,
        };
        s.scatter_row_segments_into(&tt, ti, block)
            .map_err(TtError::from)
    }

    pub fn repack<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        sources: &[[usize; 2]],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(t) = self.bf16.get(&a) {
            let c = s.repack_bf16(t, sources, dims).map_err(TtError::from)?;
            return Ok(self.insert_bf16(c));
        }
        let ta = self.get(a)?.clone();
        let c = s.repack(&ta, sources, dims).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn zeros<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        dims: [usize; 2],
        elem: Elem,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if bf16 {
            let out = s.zeros_bf16(dims).map_err(TtError::from)?;
            Ok(self.insert_bf16(out))
        } else {
            let count = dims[0]
                .checked_mul(dims[1])
                .ok_or_else(|| TtError::Device("zero shape overflow".into()))?;
            let out = s
                .metadata(&vec![0; count], dims, elem)
                .map_err(TtError::from)?;
            Ok(self.insert(out))
        }
    }

    pub fn gather_indexed<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let indices = self.get(indices)?.clone();
        if let Some(t) = self.bf16.get(&input) {
            let out = s.gather_indexed_bf16(t, &indices).map_err(TtError::from)?;
            Ok(self.insert_bf16(out))
        } else {
            let out = s
                .gather_indexed(self.get(input)?, &indices)
                .map_err(TtError::from)?;
            Ok(self.insert(out))
        }
    }

    /// `table`'s rows chosen by the resident `[1, n]` index tensor `indices`
    /// ([`Session::select_rows`]), or with `block` past 1 its blocks of that many rows
    /// ([`Session::select_row_blocks`]): a 32-bit or BF16 table, a packed one refused.
    pub fn select_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        table: BufferId,
        indices: BufferId,
        block: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // A BF16 table's rows through `SELECT_ROWS_BF16` (roadmap W1, the BF16 lookup); a BFP
        // one's rows are not whole face-rows of their own.
        if self.is_bfp(table) {
            return Err(TtError::Device(
                "a row select of a BFP table is not implemented".into(),
            ));
        }
        let indices = self.get(indices)?.clone();
        let table = self.operand(table)?;
        let out = match block {
            1 => s.select_rows(&table, &indices),
            _ => s.select_row_blocks(&table, &indices, block),
        }
        .map_err(TtError::from)?;
        Ok(self.insert_any(out))
    }

    /// `table`'s rows for each tap of the resident `[taps, n]` index tensor
    /// ([`Session::select_taps`]): a 32-bit table only, a packed one refused.
    pub fn select_taps<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        table: BufferId,
        indices: BufferId,
        zero_row: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.bf16.contains_key(&table) || self.is_bfp(table) {
            return Err(TtError::Device(
                "a tap select of a packed (BF16, F16 or BFP) table is not implemented".into(),
            ));
        }
        let indices = self.get(indices)?.clone();
        let out = s
            .select_taps(self.get(table)?, &indices, zero_row)
            .map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub fn repack_many<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        inputs: &[BufferId],
        sources: &[(usize, [usize; 2])],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if inputs.first().is_some_and(|a| self.bf16.contains_key(a)) {
            let ts = inputs
                .iter()
                .map(|a| {
                    self.bf16
                        .get(a)
                        .ok_or_else(|| TtError::Device("mixed repack storage".into()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let out = s
                .repack_many_bf16(&ts, sources, dims)
                .map_err(TtError::from)?;
            return Ok(self.insert_bf16(out));
        }
        let ts = inputs
            .iter()
            .map(|&a| self.get(a))
            .collect::<Result<Vec<_>, _>>()?;
        let out = s.repack_many(&ts, sources, dims).map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub fn fold_row<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        dims: [usize; 2],
        fill: u32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.bf16.contains_key(&a) {
            return Err(TtError::Device(
                "a row fold of BF16 storage: 32-bit rows only".into(),
            ));
        }
        let out = s
            .fold_row(self.get(a)?, dims, fill)
            .map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub fn spread_cols<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.bf16.contains_key(&a) {
            return Err(TtError::Device(
                "a column spread of BF16 storage: 32-bit datums only".into(),
            ));
        }
        let out = s.spread_cols(self.get(a)?).map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub fn eltwise_spread<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        spread: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let tb = b.map(|b| self.get(b).cloned()).transpose()?;
        let tc = c.map(|c| self.get(c).cloned()).transpose()?;
        let out = s
            .eltwise3_spread(op, &ta, tb.as_ref(), tc.as_ref(), spread)
            .map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    /// One row's runs of `a` as the rows of a new buffer (`Session::split_row`): any 32-bit
    /// buffer or BF16, bit for bit.
    pub fn split_row<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        split: tt_kernels::tensor::RowSplit,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let t = self.operand(a)?;
        let out = s.split_row(&t, split).map_err(TtError::from)?;
        Ok(self.insert_any(out))
    }

    /// `[rows, cols]` of the one-tile-row buffer `a` from column `first_col`, a view to be read
    /// (`DramTensor::read_view`): freeing it frees nothing, and `a`'s padding claim stays.
    pub fn read_view(
        &mut self,
        a: BufferId,
        first_col: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.is_bfp(a) {
            return Err(TtError::Device(
                "a read view of a BFP buffer: its padding is zero by construction".into(),
            ));
        }
        let v = self
            .operand(a)?
            .read_view(first_col, rows, cols)
            .map_err(TtError::from)?;
        Ok(self.insert_any(v))
    }

    pub fn copy_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        moves: &[BlockMove],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(t) = self.bf16.get(&a) {
            // Untransposed blocks on tile boundaries: whole tiles in their own slots
            // (`Session::copy_blocks`, `READ_RUN`/`WRITE_RUN` step by a BF16 slot), as an F32
            // tensor's move; anything else is the bit repack below.
            if moves.iter().all(|m| !m.transposed) {
                let source = tt_kernels::tensor::DramTensor::from_bf16(
                    t.clone(),
                    tt_kernels::tensor::Pad::Undefined,
                );
                if let Ok(c) = s.copy_blocks(&source, moves, dims) {
                    return Ok(self.insert_any(c));
                }
            }
            let t = self.bf16.get(&a).expect("checked above");
            let [rows, cols] = dims;
            let count = rows
                .checked_mul(cols)
                .ok_or_else(|| TtError::Device("BF16 copy shape overflow".into()))?;
            let mut sources = vec![[usize::MAX; 2]; count];
            for m in moves {
                for r in 0..m.extent[0] {
                    for c in 0..m.extent[1] {
                        let [tr, tc] = [m.to[0].checked_add(r), m.to[1].checked_add(c)]
                            .map(|v| v.unwrap_or(usize::MAX));
                        if tr >= rows || tc >= cols || sources[tr * cols + tc] != [usize::MAX; 2] {
                            return Err(TtError::Device(
                                "invalid or overlapping BF16 block copy".into(),
                            ));
                        }
                        let [sr, sc] = if m.transposed { [c, r] } else { [r, c] };
                        sources[tr * cols + tc] =
                            [m.from[0].checked_add(sr), m.from[1].checked_add(sc)]
                                .map(|v| v.unwrap_or(usize::MAX));
                    }
                }
            }
            let c = s.repack_bf16(t, &sources, dims).map_err(TtError::from)?;
            return Ok(self.insert_bf16(c));
        }
        let ta = self.get(a)?.clone();
        let c = s.copy_blocks(&ta, moves, dims).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn eltwise<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        kind: u32,
        scalar: f32,
        a: BufferId,
        b: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let op = tt_kernels::tensor::Eltwise {
            scalar2: 0.0,
            kind,
            scalar,
        };
        self.eltwise_op(s, op, a, b, None)
    }

    pub fn eltwise_op<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.eltwise_op_as(s, op, a, b, c, None)
    }

    /// [`DramBuffers::eltwise_op`] with its result's element type asked for
    /// (`Session::eltwise3_as`): BF16 rounds an F32 result once before its pack.
    pub fn eltwise_op_as<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        out: Option<Elem>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if c.is_none()
            && out.is_none()
            && matches!(
                op.kind,
                tt_kernels::kind::ADD
                    | tt_kernels::kind::SUB
                    | tt_kernels::kind::MUL
                    | tt_kernels::kind::ADD_SCALAR
                    | tt_kernels::kind::MUL_SCALAR
            )
        {
            if let ElementwiseMode::Matrix {
                precision,
                fidelity,
            } = self.elementwise
            {
                return self.matrix_eltwise(s, op, a, b, precision, fidelity);
            }
        }
        // BF16 buffers as they lie: an element-wise op on BF16 operands is its widened op
        // rounded once (`Session::eltwise3`, roadmap W1), its result BF16.
        let ta = self.operand(a)?;
        let tb = b.map(|b| self.operand(b)).transpose()?;
        let tc = c.map(|c| self.operand(c)).transpose()?;
        let c = s
            .eltwise3_as(op, &ta, tb.as_ref(), tc.as_ref(), out)
            .map_err(TtError::from)?;
        Ok(self.insert_any(c))
    }

    pub fn eltwise_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.eltwise_blocks_as(s, op, a, b, c, None)
    }

    /// [`DramBuffers::eltwise_blocks`] with its result's element type asked for, as
    /// [`DramBuffers::eltwise_op_as`] takes it.
    pub fn eltwise_blocks_as<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
        out: Option<Elem>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // BF16 buffers as they lie, as `eltwise_op` reads them (roadmap W1).
        let (ta, tb, tc) = (
            self.operand(a.id)?,
            b.map(|b| self.operand(b.id)).transpose()?,
            c.map(|c| self.operand(c.id)).transpose()?,
        );
        fn block(
            t: &tt_kernels::tensor::DramTensor,
            x: BlockArg,
        ) -> tt_kernels::tensor::BlockOperand<'_> {
            tt_kernels::tensor::BlockOperand {
                tensor: t,
                at: x.at,
                dims: x.dims,
            }
        }
        let made = s
            .eltwise_blocks_as(
                op,
                block(&ta, a),
                tb.as_ref().zip(b).map(|(t, x)| block(t, x)),
                tc.as_ref().zip(c).map(|(t, x)| block(t, x)),
                out,
            )
            .map_err(TtError::from)?;
        Ok(self.insert_any(made))
    }

    pub fn rope_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BlockArg,
        cos: BlockArg,
        sin: BlockArg,
        head: usize,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let block = |b: BlockArg| -> Result<tt_kernels::tensor::BlockOperand<'_>, TtError> {
            Ok(tt_kernels::tensor::BlockOperand {
                tensor: self.get(b.id)?,
                at: b.at,
                dims: b.dims,
            })
        };
        let elem = match bf16 {
            true => tt_kernels::tensor::Elem::BF16,
            false => tt_kernels::tensor::Elem::F32,
        };
        let out = s
            .rope_as(block(x)?, block(cos)?, block(sin)?, head, elem)
            .map_err(TtError::from)?;
        Ok(self.insert_any(out))
    }

    pub fn sum_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s.sum_rows(&ta).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn reduce<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        op: tt_kernels::sfpu::reduce::ReduceOp,
        axis: tt_kernels::sfpu::reduce::Axis,
        then: tt_kernels::tensor::ReduceThen,
        reorder: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s
            .reduce_in(&ta, op, axis, then, reorder)
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn rms<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s.rms(&ta, eps).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn l2_clip<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        eps: f32,
        scale: f32,
        cap: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s.l2_clip(&ta, eps, scale, cap).map_err(TtError::from)?;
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

    pub fn softmax_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BufferId,
        mask: BufferId,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tx, tm) = (self.get(x)?.clone(), self.get(mask)?.clone());
        let c = s.softmax_rows(&tx, &tm, scale).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn softmax_short<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BufferId,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let tx = self.get(x)?.clone();
        let c = s.softmax_short(&tx, scale).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn pick_normalize<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BufferId,
        ids: BufferId,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tx, ti) = (self.get(x)?.clone(), self.get(ids)?.clone());
        let c = s
            .pick_normalize(&tx, &ti, eps, scale)
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn top_k_pick_normalize<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        select: BufferId,
        source: BufferId,
        k: usize,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<[(BufferId, [usize; 2]); 2], TtError> {
        let (ts, tx) = (self.get(select)?.clone(), self.get(source)?.clone());
        let (ids, w) = s
            .top_k_pick_normalize(&ts, &tx, k, eps, scale)
            .map_err(TtError::from)?;
        Ok([self.insert(ids), self.insert(w)])
    }

    pub fn sum_products<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        w: BufferId,
        x: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tw, tx) = (self.get(w)?.clone(), self.get(x)?.clone());
        let c = s.sum_products_columns(&tw, &tx).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn rms_norm<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rms_norm_as(s, a, gamma, eps, Elem::F32)
    }

    /// [`DramBuffers::rms_norm`] with its result as `out` (`Session::rms_norm_as`): BF16 rounds
    /// the F32 norm once before its pack.
    pub fn rms_norm_as<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let tg = match gamma {
            Some(g) => Some(self.get(g)?.clone()),
            None => None,
        };
        let c = s
            .rms_norm_as(&ta, tg.as_ref(), eps, out)
            .map_err(TtError::from)?;
        Ok(self.insert_any(c))
    }

    /// A grouped RMSNorm (`Session::rms_norm_grouped_as`).
    pub fn rms_norm_grouped<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        gamma: Option<BufferId>,
        group: usize,
        eps: f32,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let tg = match gamma {
            Some(g) => Some(self.get(g)?.clone()),
            None => None,
        };
        let c = s
            .rms_norm_grouped_as(&ta, tg.as_ref(), group, eps, out)
            .map_err(TtError::from)?;
        Ok(self.insert_any(c))
    }

    /// A grouped RMSNorm over each group's block of `src` (`Session::rms_norm_grouped_blocks_as`).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        src: BufferId,
        rows: usize,
        width: usize,
        at: &[[usize; 2]],
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(src)?.clone();
        let tg = match gamma {
            Some(g) => Some(self.get(g)?.clone()),
            None => None,
        };
        let c = s
            .rms_norm_grouped_blocks_as(&ta, rows, width, at, tg.as_ref(), eps, Elem::F32)
            .map_err(TtError::from)?;
        Ok(self.insert_any(c))
    }

    pub fn argmax_row<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s.argmax_row(&ta).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    /// The choice among a row's argmax partials side by side
    /// (`tt_kernels::session::Session::argmax_of_partials`): tensor parallelism's greedy pick
    /// over each card's part of a row.
    pub fn argmax_of_partials<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        partials: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let tp = self.get(partials)?.clone();
        let c = s.argmax_of_partials(&tp).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn top_k_ids<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s.top_k_ids(&ta, k).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn top_k_pairs<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        of_pairs: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s.top_k_pairs(&ta, of_pairs).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn leave_out<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        limits: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (ta, tl) = (self.get(a)?.clone(), self.get(limits)?.clone());
        let c = s.leave_out(&ta, &tl, k).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn wide_top_k_ids<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        limits: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (ta, tl) = (self.get(a)?.clone(), self.get(limits)?.clone());
        let c = s.wide_top_k_ids(&ta, &tl, k, 0).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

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

    pub fn scan<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        op: tt_kernels::sfpu::scan::ScanOp,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s.scan(&ta, op).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    /// [`Engine::sort_planes`], for engines that serve these buffers.
    pub fn sort_planes<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        spec: tt_kernels::sfpu::sort::Spec,
    ) -> Result<SortedBuffers, TtError> {
        let planes = self.get(a)?.clone();
        let sorted = s.sort_planes(&planes, spec).map_err(TtError::from)?;
        Ok(SortedBuffers {
            keys: self.insert(sorted.keys),
            indices: sorted.indices.map(|t| self.insert(t)),
        })
    }

    /// [`Engine::random_dram`], for engines that serve these buffers.
    pub fn random<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        dims: [usize; 2],
        draw: crate::random::Draw,
        base: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        use crate::random::Draw;
        use tt_kernels::prng::{role, Output};
        let drawn = match draw {
            Draw::Unit => s.random_tiles(dims, Output::Unit, base, role::UNIT),
            Draw::Uniform(lo, hi) => s.random_uniform(dims, base, lo, hi),
            Draw::Bernoulli { p, int } => s.random_bernoulli(dims, base, p, int),
            Draw::Normal {
                mean,
                std,
                int: false,
            } => s.random_normal(dims, base, mean, std),
            Draw::Normal {
                mean,
                std,
                int: true,
            } => s.random_normal_int(dims, base, mean, std),
            Draw::IntRange(lo, hi) => s.random_int_range(dims, base, lo, hi),
            Draw::IntWords => s.random_int_words(dims, base),
        }
        .map_err(TtError::from)?;
        Ok(self.insert(drawn))
    }

    /// FP16 storage shares the raw two-byte `bf16` map, since movement and views
    /// never look at the element format; only these conversions do.
    pub fn cast_f16<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
        to_f16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let error = |e: tt_kernels::tensor::TensorError| TtError::from(e);
        if to_f16 {
            let t = s.fp16_from_f32(self.get(id)?).map_err(error)?;
            Ok(self.insert_bf16(t.as_raw()))
        } else {
            let raw = self
                .bf16
                .get(&id)
                .ok_or_else(|| TtError::Device(format!("no FP16 buffer {id}")))?;
            let t = tt_kernels::fp16::Fp16Tensor::from_raw(raw.clone());
            let wide = s.fp16_to_f32(&t).map_err(error)?;
            Ok(self.insert(wide))
        }
    }

    /// A view: freeing it frees nothing (`DramTensor::rows_view`).
    pub fn slice_rows(
        &mut self,
        a: BufferId,
        first: usize,
        rows: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Ok(t) = self.bfp(a) {
            let v = t.rows_view(first, rows).map_err(TtError::from)?;
            return Ok(self.insert(tt_kernels::tensor::DramTensor::from_bfp(v)));
        }
        if let Some(t) = self.bf16.get(&a) {
            let v = t.rows_view(first, rows).map_err(TtError::from)?;
            return Ok(self.insert_bf16(v));
        }
        let v = self.get(a)?.rows_view(first, rows).map_err(TtError::from)?;
        Ok(self.insert(v))
    }

    pub(crate) fn insert(&mut self, t: tt_kernels::tensor::DramTensor) -> (BufferId, [usize; 2]) {
        let dims = [t.rows, t.cols];
        self.next += 1;
        self.live.insert(self.next, t);
        (self.next, dims)
    }

    /// How many are live.
    pub fn len(&self) -> usize {
        self.live.len() + self.bf16.len()
    }

    pub fn is_empty(&self) -> bool {
        self.live.is_empty() && self.bf16.is_empty()
    }

    pub(crate) fn get(&self, id: BufferId) -> Result<&tt_kernels::tensor::DramTensor, TtError> {
        if self.halves.contains_key(&id) {
            return Err(self.halves_refused(id));
        }
        self.live
            .get(&id)
            .ok_or_else(|| TtError::Device(format!("no device buffer {id}")))
    }

    /// A product's operand: a buffer of the live map, or a BF16 one as a packed tensor (the same
    /// allocation; its padding unknown, which the product repairs where `K` reaches it).
    pub(crate) fn operand(&self, id: BufferId) -> Result<tt_kernels::tensor::DramTensor, TtError> {
        if let Some(t) = self.bf16.get(&id) {
            return Ok(tt_kernels::tensor::DramTensor::from_bf16(
                t.clone(),
                tt_kernels::tensor::Pad::Undefined,
            ));
        }
        Ok(self.get(id)?.clone())
    }

    /// Whether `id` is a BF16 buffer (`Elem`'s half dtype, not a stored weight).
    pub fn is_bf16(&self, id: BufferId) -> bool {
        self.bf16.contains_key(&id)
    }

    /// A buffer stored BFP, as the BFP ops take it (the same allocation).
    fn bfp(&self, id: BufferId) -> Result<tt_kernels::bfp::BfpTensor, TtError> {
        self.get(id)?
            .as_bfp()
            .ok_or_else(|| TtError::Device(format!("no BFP buffer {id}")))
    }

    fn is_bfp(&self, id: BufferId) -> bool {
        self.bfp(id).is_ok()
    }
}

/// What [`Engine::sort_planes`] made: each buffer with its `[rows, cols]`.
pub struct SortedBuffers {
    pub keys: (BufferId, [usize; 2]),
    pub indices: Option<(BufferId, [usize; 2])>,
}

/// A sort of `a`'s planes on the device, without waiting: the keys'
/// and, if `spec.indices`, the indices' buffers are named now, both `dims`.
pub(crate) fn sort_planes(
    device: TtDevice,
    a: BufferId,
    spec: tt_kernels::sfpu::sort::Spec,
    dims: [usize; 2],
) -> SortedBuffers {
    let keys = name(dims);
    let indices = spec.indices.then(|| name(dims));
    crate::traffic::timed("sort", || {
        send(
            device,
            Box::new(move |engine, ids| {
                let made = ids
                    .get(a)
                    .and_then(|a| engine.sort_planes(a, spec))
                    .and_then(|s| {
                        if s.keys.1 == dims && s.indices.as_ref().is_none_or(|i| i.1 == dims) {
                            Ok(s)
                        } else {
                            engine.free(s.keys.0);
                            if let Some(i) = s.indices {
                                engine.free(i.0);
                            }
                            Err(TtError::Device(format!("sorted planes are not {dims:?}")))
                        }
                    });
                match made {
                    Ok(s) => {
                        ids.map.insert(keys, Ok(s.keys.0));
                        if let (Some(id), Some(i)) = (indices, s.indices) {
                            ids.map.insert(id, Ok(i.0));
                        }
                    }
                    Err(e) => {
                        let why = Arc::new(TtError::Op {
                            what: format!("sort {spec:?}"),
                            device,
                            cause: Arc::new(e),
                        });
                        if ids.failed.is_none() {
                            if let Some(context) = engine.failure_context() {
                                eprintln!(
                                    "burn-tt: the first failure ({why}), the devices: {context}"
                                );
                            }
                        }
                        ids.failed.get_or_insert_with(|| why.clone());
                        ids.map.insert(keys, Err(why.clone()));
                        if let Some(id) = indices {
                            ids.map.insert(id, Err(why));
                        }
                    }
                }
            }),
        )
    });
    SortedBuffers {
        keys: (keys, dims),
        indices: indices.map(|i| (i, dims)),
    }
}

pub(crate) fn random(
    device: TtDevice,
    dims: [usize; 2],
    draw: crate::random::Draw,
    base: u64,
) -> (BufferId, [usize; 2]) {
    submit(
        "random",
        device,
        dims,
        move || format!("native random {draw:?}"),
        move |engine, _| engine.random_dram(dims, draw, base),
    )
}

pub(crate) fn cast_f16(
    device: TtDevice,
    id: BufferId,
    dims: [usize; 2],
    to_f16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "cast_f16",
        device,
        dims,
        || "native FP16 storage conversion".into(),
        move |engine, ids| engine.cast_f16(ids.get(id)?, to_f16),
    )
}

type Job = Box<dyn FnOnce(&mut dyn Engine, &mut Ids) + Send>;

/// `job`, charged to `op` on the server thread for the time it takes
/// (`report::server_report`), and to the model code's `section` in a capture's records.
fn timed_job(op: &'static str, section: &'static str, job: Job) -> Job {
    Box::new(move |engine, ids| {
        engine.set_op_label(op);
        engine.set_op_section(section);
        let t0 = std::time::Instant::now();
        job(engine, ids);
        crate::report::served(op, t0.elapsed());
    })
}

/// `job`, counted against the innermost op on this thread (`OpStat::jobs`)
/// and timed on the server thread under that op.
fn tagged(job: Job) -> Job {
    timed_job(
        crate::report::queued(),
        crate::profile::current_section(),
        job,
    )
}

/// Each buffer the callers have named, as the engine numbers it -- or why it
/// was never made. Kept on the server thread, one per attachment: a caller
/// names a result before it exists (B8, asynchronous dispatch), and the
/// server, running jobs in order, makes it before any job reads it.
#[derive(Default)]
pub(crate) struct Ids {
    map: HashMap<BufferId, Result<BufferId, Arc<TtError>>>,
    /// The first asynchronous op that failed on this attachment: reported by
    /// every wait from then on (a download, a trace's replay), whatever it
    /// reads, so a failure whose result nobody reads is not lost.
    failed: Option<Arc<TtError>>,
}

impl Ids {
    /// `Err` with the attachment's first failure, if an op has failed.
    pub(crate) fn healthy(&self) -> Result<(), TtError> {
        match &self.failed {
            Some(why) => Err(TtError::EarlierFailure(why.clone())),
            None => Ok(()),
        }
    }

    /// The attachment's first failure, if an op has failed: what
    /// [`Ids::forget_failures_since`] puts back.
    pub(crate) fn first_failure(&self) -> Option<Arc<TtError>> {
        self.failed.clone()
    }

    /// Forget every failure recorded since `before` was read ([`Ids::first_failure`]). For a
    /// capture refused whole ([`TtError::ProgramsScattered`]): it kept nothing and its graph is
    /// taken again, so an op that failed inside it is not the attachment's failure. Kept, it
    /// failed the retry's first in-place write (the 1.7B's batch-32 step, whose argmax was
    /// refused after its layers' cache writes: run `1795537901`).
    pub(crate) fn forget_failures_since(&mut self, before: Option<Arc<TtError>>) {
        self.failed = before;
    }

    /// Record that the caller's `id` is the engine's buffer `engine` (`crate::mesh_pair`, whose
    /// exchange makes buffers on both cards of a pair in one job).
    pub(crate) fn bind(&mut self, id: BufferId, engine: BufferId) {
        self.map.insert(id, Ok(engine));
    }

    /// The engine's number for the caller's `id`; an error if the op that was
    /// to make it failed (its message), or if this attachment never made it
    /// -- a tensor that outlived an earlier attachment of its device.
    pub(crate) fn get(&self, id: BufferId) -> Result<BufferId, TtError> {
        match self.map.get(&id) {
            Some(Ok(e)) => Ok(*e),
            Some(Err(why)) => Err(TtError::clone(why)),
            None => Err(TtError::StaleTensor { id }),
        }
    }
}

/// The next caller-side buffer number: process-wide and never reused, so a
/// stale tensor can never name another attachment's buffer.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Each caller-side buffer's `[rows, cols]`, known when it is named, so
/// asynchronous ops can say their results' shapes without waiting.
static DIMS: Mutex<Option<HashMap<BufferId, [usize; 2]>>> = Mutex::new(None);

fn dims_of(id: BufferId) -> [usize; 2] {
    *DIMS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get_or_insert_with(HashMap::new)
        .get(&id)
        .unwrap_or_else(|| panic!("buffer {id} has no recorded shape"))
}

/// A new caller-side buffer number of shape `dims` ([`name`]), for `crate::mesh_pair`.
pub(crate) fn name_buffer(dims: [usize; 2]) -> BufferId {
    name(dims)
}

fn name(dims: [usize; 2]) -> BufferId {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    DIMS.lock()
        .unwrap_or_else(|p| p.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(id, dims);
    id
}

fn forget(id: BufferId) {
    if let Some(m) = DIMS.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
        m.remove(&id);
    }
}

/// Handed to an [`attach`] factory: call [`Serve::serve`] with the engine once
/// it exists, and it runs the device's jobs until the device is detached.
pub struct Serve {
    ready: Sender<Result<(ElementwiseMode, MatmulMode, bool), TtError>>,
    jobs: Receiver<Job>,
    device: TtDevice,
    poison: Poison,
}

/// Why a server thread stopped running jobs: the panic of the job that
/// killed it. Shared with the callers, who report it instead of "the thread
/// has stopped".
type Poison = Arc<OnceLock<TtError>>;

/// Run `f`, turning a panic into [`TtError::ServerPanicked`] and recording it
/// in `poison`: the engine's state after a panic is not to be trusted, so no
/// later job runs on it.
fn guarded<R>(poison: &Poison, device: TtDevice, f: impl FnOnce() -> R) -> Result<R, TtError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|payload| {
        let message = payload
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "a panic with no message".into());
        let e = TtError::ServerPanicked { device, message };
        let _ = poison.set(e.clone());
        poison.get().cloned().unwrap_or(e)
    })
}

impl Serve {
    /// Serve jobs on `engine` until the [`AttachGuard`] is dropped.
    ///
    /// A job that panics ends the engine's service, not the thread's: the
    /// queue is drained without running anything, so callers waiting on a
    /// reply get the panic's message ([`TtError::ServerPanicked`]) rather
    /// than a closed channel.
    pub fn serve(self, engine: &mut dyn Engine) {
        self.serve_in_turns(engine, |_| ());
    }

    /// The device whose jobs these are.
    pub(crate) fn device(&self) -> TtDevice {
        self.device
    }

    /// [`Serve::serve`], each job run while what `turn` returned for it is held: how a card whose
    /// sessions another thread also reaches ([`crate::mesh_pair`]) keeps it out during a job.
    pub(crate) fn serve_in_turns<G>(
        self,
        engine: &mut dyn Engine,
        mut turn: impl FnMut(&mut dyn Engine) -> G,
    ) {
        let _ = self.ready.send(Ok((
            engine.elementwise_mode(),
            engine.matmul_mode(),
            engine.supports_exact_matmul(),
        )));
        let mut ids = Ids::default();
        while let Ok(job) = self.jobs.recv() {
            if self.poison.get().is_some() {
                continue;
            }
            let _turn = turn(engine);
            let _ = guarded(&self.poison, self.device, || job(engine, &mut ids));
        }
    }

    /// Serve several devices on this one thread, each `Serve` on its own engine, until every
    /// one is detached: how one hardware owner that cannot leave its thread -- the simulator, a
    /// process-wide singleton presenting several chips -- serves a [`TtDevice`] a chip, so a
    /// gate can hold two Burn devices at once (data-parallel collectives, `step293`).
    ///
    /// Each device's jobs run in the order they were sent; different devices' jobs interleave
    /// in the order they arrive. A job that panics ends its own device's service, as in
    /// [`Serve::serve`], not the others'.
    pub fn serve_together<'a>(served: Vec<(Serve, &'a mut (dyn Engine + 'a))>) {
        let (tx, rx) = mpsc::channel::<(usize, Job)>();
        let mut forwarders = Vec::with_capacity(served.len());
        let mut engines = Vec::with_capacity(served.len());
        for (i, (serve, engine)) in served.into_iter().enumerate() {
            let _ = serve.ready.send(Ok((
                engine.elementwise_mode(),
                engine.matmul_mode(),
                engine.supports_exact_matmul(),
            )));
            let (jobs, tx) = (serve.jobs, tx.clone());
            forwarders.push(std::thread::spawn(move || {
                while let Ok(job) = jobs.recv() {
                    if tx.send((i, job)).is_err() {
                        break;
                    }
                }
            }));
            engines.push((engine, Ids::default(), serve.poison, serve.device));
        }
        drop(tx);
        while let Ok((i, job)) = rx.recv() {
            let (engine, ids, poison, device) = &mut engines[i];
            if poison.get().is_some() {
                continue;
            }
            let _ = guarded(poison, *device, || {
                engine.claim_thread();
                job(&mut **engine, ids)
            });
        }
        for f in forwarders {
            let _ = f.join();
        }
    }
}

struct Attached {
    jobs: Sender<Job>,
    elementwise: ElementwiseMode,
    matmul: MatmulMode,
    exact_matmul_ok: bool,
    /// The attachment's numeric contract ([`crate::Numerics`]).
    numerics: crate::Numerics,
    poison: Poison,
    /// Set once the factory has served the first job's worth of state: until
    /// then `elementwise` is a placeholder.
    ready: bool,
    /// Attached by the registry on first use (or [`init`](crate::init)) rather
    /// than by [`attach`]; the configuration it was attached with.
    config: Option<crate::TtConfig>,
    /// The process's fork count when this was attached: an attachment from
    /// before a `fork` has no server thread in the child.
    epoch: u32,
    /// Whether the engine keeps tensors on the device, asked once.
    supports_dram: Arc<OnceLock<bool>>,
    /// Whether the engine takes `Engine::matmul_dram_batched_layout`, asked once.
    supports_layout: Arc<OnceLock<bool>>,
    on_a_mesh: Arc<OnceLock<bool>>,
    /// This attachment's number, unique in the process: what a cache of
    /// device buffers made for it ([`attachment`]) is keyed by, so a later
    /// attachment of the same device never reads them.
    serial: u64,
}

impl Attached {
    fn auto(&self) -> bool {
        self.config.is_some()
    }

    /// Is the server thread of this attachment running in *this* process?
    fn live(&self) -> bool {
        self.epoch == FORKS.load(Ordering::Relaxed)
    }
}

/// How many times this process has been forked from (counted in the child).
///
/// A forked child has only the forking thread: the server threads of the
/// parent's attachments are gone, though their queues are still there, so a
/// job sent to one would wait forever. Attachments from an earlier epoch are
/// treated as absent. (`fork_scope` runs every simulator gate in such a child.)
static FORKS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

extern "C" fn count_fork() {
    FORKS.fetch_add(1, Ordering::SeqCst);
}

fn note_forks() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: `count_fork` is async-signal-safe (one atomic add) and
        // `pthread_atfork` only registers it.
        unsafe {
            libc::pthread_atfork(None, None, Some(count_fork));
        }
    });
}

static ATTACHED: Mutex<Option<HashMap<TtDevice, Attached>>> = Mutex::new(None);

fn locked<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn with_attached<R>(f: impl FnOnce(&mut HashMap<TtDevice, Attached>) -> R) -> R {
    let mut guard = locked(&ATTACHED);
    f(guard.get_or_insert_with(HashMap::new))
}

/// Numbers each attachment ([`Attached::serial`]).
static SERIAL: AtomicU64 = AtomicU64::new(1);

/// The number of `device`'s running attachment in this process, if any: a
/// cache of buffers made on the device keeps it beside them and drops them
/// once it changes (the buffers were another attachment's).
pub(crate) fn attachment(device: TtDevice) -> Option<u64> {
    with_attached(|a| a.get(&device).filter(|d| d.live()).map(|d| d.serial))
}

/// The devices with a running attachment, in this process.
pub(crate) fn attached_devices() -> Vec<TtDevice> {
    with_attached(|a| {
        a.iter()
            .filter(|(_, d)| d.live())
            .map(|(k, _)| *k)
            .collect()
    })
}

pub(crate) fn is_attached(device: TtDevice) -> bool {
    with_attached(|a| a.get(&device).is_some_and(Attached::live))
}

/// Serializes first-use attachment, so one factory call opens one card.
static OPENING: Mutex<()> = Mutex::new(());

/// Devices the registry attached, for the life of the process: the guards are
/// never dropped, since statics are not, and the driver's cleanup write covers
/// process exit (`tt-kmd/src/lib.rs`). [`detach`](crate::detach) removes one.
static AUTO: Mutex<Option<HashMap<TtDevice, AttachGuard>>> = Mutex::new(None);

/// Devices the registry could not attach, and why: the next op says the same
/// thing at once instead of opening the card again.
static FAILED: Mutex<Option<HashMap<TtDevice, TtError>>> = Mutex::new(None);

fn failures<R>(f: impl FnOnce(&mut HashMap<TtDevice, TtError>) -> R) -> R {
    f(locked(&FAILED).get_or_insert_with(HashMap::new))
}

/// Forget every remembered attach failure: the registry changed.
pub(crate) fn forget_failures() {
    failures(|f| f.clear());
}

/// Make sure `device` has an engine, attaching it through the registry
/// ([`crate::set_default_engine`]; silicon unless set) the first time it is
/// needed. An attach that failed fails again with the same error, without
/// calling the factory, until [`crate::init`] or [`crate::detach`].
pub(crate) fn ensure_attached(device: TtDevice) -> Result<(), TtError> {
    match with_attached(|a| a.get(&device).filter(|d| d.live()).map(|d| d.ready)) {
        Some(true) => return Ok(()),
        // Another thread is attaching it: wait for that to finish.
        Some(false) => {
            drop(locked(&OPENING));
            return Ok(());
        }
        None => {}
    }
    let _opening = locked(&OPENING);
    if is_attached(device) {
        return Ok(());
    }
    if let Some(e) = failures(|f| f.get(&device).cloned()) {
        return Err(e);
    }
    let result = crate::TtConfig::from_env().and_then(|cfg| attach_auto(device, cfg));
    if let Err(e) = &result {
        failures(|f| f.insert(device, e.clone()));
    }
    result
}

/// Attach `device` through the registry with `cfg` and keep it. The caller
/// holds [`OPENING`].
pub(crate) fn attach_auto(device: TtDevice, cfg: crate::TtConfig) -> Result<(), TtError> {
    let factory = crate::registry::default_factory(device, &cfg)?;
    let numerics = cfg.contract();
    let guard = attach_inner(device, factory, Some(cfg), numerics)?;
    let old = locked(&AUTO)
        .get_or_insert_with(HashMap::new)
        .insert(device, guard);
    drop(old);
    Ok(())
}

/// [`crate::init`]: attach `device` with `cfg` now, or confirm it already is.
pub(crate) fn init(device: TtDevice, cfg: crate::TtConfig) -> Result<(), TtError> {
    let _opening = locked(&OPENING);
    let existing = with_attached(|a| {
        a.get(&device)
            .filter(|d| d.live())
            .map(|d| (d.auto(), d.config.clone()))
    });
    match existing {
        Some((true, Some(have))) if have == cfg => Ok(()),
        Some((auto, _)) => Err(TtError::AlreadyAttached { device, auto }),
        None => {
            failures(|f| f.remove(&device));
            let result = attach_auto(device, cfg);
            if let Err(e) = &result {
                failures(|f| f.insert(device, e.clone()));
            }
            result
        }
    }
}

/// [`crate::detach`]: detach a device the registry attached, dropping its
/// hardware, and forget a failed attach so the next op tries again.
pub(crate) fn detach(device: TtDevice) -> Result<(), TtError> {
    let _opening = locked(&OPENING);
    failures(|f| f.remove(&device));
    let guard = locked(&AUTO).as_mut().and_then(|m| m.remove(&device));
    match guard {
        Some(guard) => {
            drop(guard);
            Ok(())
        }
        None if is_attached(device) => Err(TtError::Device(format!(
            "{device} was attached with burn_tt::attach: drop its AttachGuard to detach it"
        ))),
        None => Ok(()),
    }
}

/// Keeps `device` attached; dropping it detaches the device and drops its
/// hardware.
#[must_use = "dropping the guard detaches the device at once"]
pub struct AttachGuard {
    device: TtDevice,
    thread: Option<JoinHandle<()>>,
    /// The server thread of devices attached together ([`attach_together`]): joined by the
    /// last of their guards to go.
    shared: Option<Arc<Mutex<Option<JoinHandle<()>>>>>,
    epoch: u32,
}

impl Drop for AttachGuard {
    fn drop(&mut self) {
        if self.epoch != FORKS.load(Ordering::Relaxed) {
            // Made before a fork: the thread is the parent's, and there is
            // nothing here to join or detach.
            std::mem::forget(self.thread.take());
            std::mem::forget(self.shared.take());
            return;
        }
        // Removing the sender closes the queue; the server's `recv` fails and
        // `serve` returns, and so does the factory, dropping the hardware.
        with_attached(|a| a.remove(&self.device));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        // `Arc::into_inner` is `Some` for exactly one guard: the last.
        if let Some(t) = self
            .shared
            .take()
            .and_then(Arc::into_inner)
            .and_then(|m| m.into_inner().unwrap_or_else(|p| p.into_inner()))
        {
            let _ = t.join();
        }
    }
}

/// Attach several devices served by **one** server thread, which runs `factory` with a
/// [`Serve`] a device, in `devices`' order (it calls [`Serve::serve_together`], or serves them
/// some other way). For hardware that cannot leave the thread that opened it and presents
/// several chips: the simulator's multi-chip builds, so a gate can hold a `TtDevice` a chip.
/// Each device is detached by its own guard; the thread is joined when the last one goes.
///
/// Refused, attaching none, if any device is already attached.
pub fn attach_together<F>(devices: &[TtDevice], factory: F) -> Result<Vec<AttachGuard>, TtError>
where
    F: FnOnce(Vec<Serve>) -> Result<(), TtError> + Send + 'static,
{
    note_forks();
    let epoch = FORKS.load(Ordering::SeqCst);
    let mut serves = Vec::with_capacity(devices.len());
    let mut readies = Vec::with_capacity(devices.len());
    let refused = with_attached(|a| {
        if let Some(d) = devices.iter().find(|d| a.get(d).is_some_and(|x| x.live())) {
            return Some(TtError::AlreadyAttached {
                device: *d,
                auto: a[d].auto(),
            });
        }
        if let Some((_, d)) = devices
            .iter()
            .enumerate()
            .find(|(i, d)| devices[..*i].contains(d))
        {
            return Some(TtError::Device(format!("{d} is named twice")));
        }
        for &device in devices {
            let (jobs_tx, jobs_rx) = mpsc::channel::<Job>();
            let (ready_tx, ready_rx) = mpsc::channel();
            let poison = Poison::default();
            a.insert(
                device,
                Attached {
                    jobs: jobs_tx,
                    elementwise: ElementwiseMode::Sfpu,
                    matmul: MatmulMode::Fast,
                    exact_matmul_ok: true,
                    numerics: crate::Numerics::Reference,
                    poison: poison.clone(),
                    ready: false,
                    config: None,
                    epoch,
                    supports_dram: Arc::default(),
                    supports_layout: Arc::default(),
                    on_a_mesh: Arc::default(),
                    serial: SERIAL.fetch_add(1, Ordering::Relaxed),
                },
            );
            serves.push(Serve {
                ready: ready_tx,
                jobs: jobs_rx,
                device,
                poison,
            });
            readies.push(ready_rx);
        }
        None
    });
    if let Some(e) = refused {
        return Err(e);
    }
    let failed: Vec<_> = serves.iter().map(|s| s.ready.clone()).collect();
    let spawned = std::thread::Builder::new()
        // The first's: a pair of cards serves its second on a thread of its own
        // (`crate::mesh_pair::serve_pair`).
        .name(
            devices
                .first()
                .map_or("burn-tt".into(), |d| format!("burn-tt {d}")),
        )
        .spawn(move || {
            let e = match factory(serves) {
                Ok(()) => TtError::Device("the engine factory returned without serving".into()),
                Err(e) => e,
            };
            for f in failed {
                let _ = f.send(Err(e.clone()));
            }
        });
    let thread = match spawned {
        Ok(t) => t,
        Err(e) => {
            with_attached(|a| devices.iter().for_each(|d| drop(a.remove(d))));
            return Err(TtError::Device(format!(
                "could not start the server thread: {e}"
            )));
        }
    };
    let shared = Arc::new(Mutex::new(Some(thread)));
    let guards: Vec<AttachGuard> = devices
        .iter()
        .map(|&device| AttachGuard {
            device,
            thread: None,
            shared: Some(shared.clone()),
            epoch,
        })
        .collect();
    drop(shared);
    for (&device, ready) in devices.iter().zip(readies) {
        match ready.recv() {
            Ok(Ok((mode, matmul, exact_ok))) => with_attached(|a| {
                let d = a.get_mut(&device).expect("reserved attachment");
                d.elementwise = mode;
                d.matmul = matmul;
                d.exact_matmul_ok = exact_ok;
                d.ready = true;
            }),
            // The guards detach every device and join the thread.
            Ok(Err(e)) => return Err(e),
            Err(_) => {
                return Err(TtError::Device(
                    "the server thread died before serving".into(),
                ))
            }
        }
    }
    Ok(guards)
}

/// Attach `device`: start its server thread and run `factory` on it.
///
/// `factory` builds the engine -- opening the hardware -- and calls
/// [`Serve::serve`] with it. It returns an error, rather than serving, if the
/// hardware cannot be opened; `attach` returns that error. Attaching a device
/// that is already attached is refused ([`TtError::AlreadyAttached`]).
///
/// This is the scoped, explicit way: nothing needs to call it, since a device
/// is attached through the registry the first time an op needs it
/// ([`crate::init`], [`crate::set_default_engine`]).
pub fn attach<F>(device: TtDevice, factory: F) -> Result<AttachGuard, TtError>
where
    F: FnOnce(Serve) -> Result<(), TtError> + Send + 'static,
{
    attach_inner(device, factory, None, crate::Numerics::Reference)
}

/// [`attach`] under the numeric contract `numerics` ([`crate::attach_with`]).
pub(crate) fn attach_under<F>(
    device: TtDevice,
    factory: F,
    numerics: crate::Numerics,
) -> Result<AttachGuard, TtError>
where
    F: FnOnce(Serve) -> Result<(), TtError> + Send + 'static,
{
    attach_inner(device, factory, None, numerics)
}

/// [`attach`]; `config` is `Some` for the registry's attachments.
fn attach_inner<F>(
    device: TtDevice,
    factory: F,
    config: Option<crate::TtConfig>,
    numerics: crate::Numerics,
) -> Result<AttachGuard, TtError>
where
    F: FnOnce(Serve) -> Result<(), TtError> + Send + 'static,
{
    note_forks();
    let epoch = FORKS.load(Ordering::SeqCst);
    let (jobs_tx, jobs_rx) = mpsc::channel::<Job>();
    let (ready_tx, ready_rx) = mpsc::channel();
    let poison = Poison::default();
    let served_poison = poison.clone();
    let existing = with_attached(|a| match a.get(&device) {
        Some(d) if d.live() => Some(d.auto()),
        _ => {
            // Absent, or from before a fork: replaced.
            a.insert(
                device,
                Attached {
                    jobs: jobs_tx,
                    elementwise: ElementwiseMode::Sfpu,
                    matmul: MatmulMode::Fast,
                    exact_matmul_ok: true,
                    numerics,
                    poison,
                    ready: false,
                    config,
                    epoch,
                    supports_dram: Arc::default(),
                    supports_layout: Arc::default(),
                    on_a_mesh: Arc::default(),
                    serial: SERIAL.fetch_add(1, Ordering::Relaxed),
                },
            );
            None
        }
    });
    if let Some(auto) = existing {
        return Err(TtError::AlreadyAttached { device, auto });
    }
    let failed = ready_tx.clone();
    let thread = std::thread::Builder::new()
        .name(format!("burn-tt {device}"))
        .spawn(move || {
            let serve = Serve {
                ready: ready_tx,
                jobs: jobs_rx,
                device,
                poison: served_poison,
            };
            match factory(serve) {
                Ok(()) => {
                    let _ = failed.send(Err(TtError::Device(
                        "the engine factory returned without serving".into(),
                    )));
                }
                Err(e) => {
                    let _ = failed.send(Err(e));
                }
            }
        })
        .map_err(|e| TtError::Device(format!("could not start the server thread: {e}")))?;
    let guard = AttachGuard {
        device,
        thread: Some(thread),
        shared: None,
        epoch,
    };
    match ready_rx.recv() {
        Ok(Ok((mode, matmul, exact_ok))) => {
            with_attached(|a| {
                let d = a.get_mut(&device).expect("reserved attachment");
                d.elementwise = mode;
                d.matmul = matmul;
                d.exact_matmul_ok = exact_ok;
                d.ready = true;
            });
            Ok(guard)
        }
        Ok(Err(e)) => Err(e),
        Err(_) => Err(TtError::Device(
            "the server thread died before serving".into(),
        )),
    }
}

/// Run `job` on `device`'s engine and wait for it.
///
/// # Panics
///
/// If `device` has no engine and the registry cannot attach one, or its
/// server thread has gone: Burn's ops cannot return an error, and quietly
/// computing on the host instead would make the device path unobservable.
/// [`try_run`] returns the error.
pub(crate) fn run<R: Send + 'static>(
    device: TtDevice,
    job: impl FnOnce(&mut dyn Engine, &mut Ids) -> R + Send + 'static,
) -> R {
    try_run(device, job).unwrap_or_else(|e| panic!("{e}"))
}

/// The queue to `device`'s server and the cell its panic is recorded in,
/// attaching the device through the registry if nothing serves it yet.
fn handle(device: TtDevice) -> Result<(Sender<Job>, Poison), TtError> {
    let get = || {
        with_attached(|a| {
            a.get(&device)
                .filter(|d| d.live())
                .map(|d| (d.jobs.clone(), d.poison.clone()))
        })
    };
    if let Some(h) = get() {
        return Ok(h);
    }
    ensure_attached(device)?;
    get().ok_or(TtError::NotAttached { device })
}

/// Why `device`'s server cannot answer: its job panicked, or it is gone.
fn stopped(device: TtDevice, poison: &Poison) -> TtError {
    poison.get().cloned().unwrap_or_else(|| {
        TtError::Device(format!("{device}'s server thread stopped during a job"))
    })
}

/// [`run`], returning the error: the device is not attached, or its server
/// panicked (this job's or an earlier one's).
pub(crate) fn try_run<R: Send + 'static>(
    device: TtDevice,
    job: impl FnOnce(&mut dyn Engine, &mut Ids) -> R + Send + 'static,
) -> Result<R, TtError> {
    let (sender, poison) = handle(device)?;
    let (tx, rx) = mpsc::channel();
    let caught = poison.clone();
    sender
        .send(tagged(Box::new(move |engine, ids| {
            // Caught here, not only by the server loop, so the caller is
            // answered with the panic after it is recorded.
            let _ = tx.send(guarded(&caught, device, || job(engine, ids)));
        })))
        .map_err(|_| stopped(device, &poison))?;
    let _wait = crate::startup::span(crate::startup::Stage::Wait);
    match rx.recv() {
        Ok(reply) => reply,
        Err(_) => Err(stopped(device, &poison)),
    }
}

/// Queue `job` on `device`'s server, without waiting.
fn send(device: TtDevice, job: Job) {
    let (sender, poison) = handle(device).unwrap_or_else(|e| panic!("{e}"));
    sender
        .send(tagged(job))
        .unwrap_or_else(|_| panic!("{}", stopped(device, &poison)));
}

/// [`run`] only if `device` already has an engine: `None` otherwise, and the
/// registry is not asked. For cleanup that must never open a card.
pub(crate) fn run_if_attached<R: Send + 'static>(
    device: TtDevice,
    job: impl FnOnce(&mut dyn Engine, &mut Ids) -> R + Send + 'static,
) -> Option<R> {
    if !is_attached(device) {
        return None;
    }
    try_run(device, job).ok()
}

/// [`Engine::keep_past_capture`] in the queue's order, without waiting: `on` holds for what is queued after
/// it. Nothing for a device that is not attached or has stopped, whose next op says so.
pub(crate) fn keep_past_capture(device: TtDevice, on: bool) {
    if !is_attached(device) {
        return;
    }
    if let Ok((sender, _)) = handle(device) {
        let _ = sender.send(tagged(Box::new(move |e, _| e.keep_past_capture(on))));
    }
}

/// Wait for everything queued on `device`, and report the first failure, if
/// there was one. Nothing to do, and no error, for a device that is not
/// attached.
pub(crate) fn try_sync(device: TtDevice) -> Result<(), TtError> {
    if !is_attached(device) {
        return Ok(());
    }
    try_run(device, |e, ids| ids.healthy().and_then(|()| e.usable()))?
}

/// [`run`], timed by `kind` (`crate::traffic::device_time`).
fn timed_run<R: Send + 'static>(
    kind: &'static str,
    device: TtDevice,
    job: impl FnOnce(&mut dyn Engine, &mut Ids) -> R + Send + 'static,
) -> R {
    crate::traffic::timed(kind, || run(device, job))
}

/// An op that makes a buffer, without waiting for it (B8): the result is
/// named now, `dims` its shape as the caller computes it; the server runs
/// `op` in order, translating the buffers it reads, and records what it made
/// -- or, if `op` fails, why, which the first wait on the result reports
/// (`what` says which op). An op on a buffer that was never made fails the
/// same way, naming the first failure.
fn submit(
    kind: &'static str,
    device: TtDevice,
    dims: [usize; 2],
    what: impl FnOnce() -> String + Send + 'static,
    op: impl FnOnce(&mut dyn Engine, &Ids) -> Result<(BufferId, [usize; 2]), TtError> + Send + 'static,
) -> (BufferId, [usize; 2]) {
    let id = name(dims);
    crate::traffic::timed(kind, || {
        send(
            device,
            Box::new(move |engine, ids| {
                let made = op(engine, ids).and_then(|(e, got)| {
                    if got == dims {
                        Ok(e)
                    } else {
                        engine.free(e);
                        Err(TtError::Device(format!(
                            "made [{}, {}] where [{}, {}] was expected",
                            got[0], got[1], dims[0], dims[1]
                        )))
                    }
                });
                let made = made.map_err(|e| {
                    Arc::new(TtError::Op {
                        what: what(),
                        device,
                        cause: Arc::new(e),
                    })
                });
                if let Err(why) = &made {
                    if ids.failed.is_none() {
                        if let Some(context) = engine.failure_context() {
                            eprintln!("burn-tt: the first failure ({why}), the devices: {context}");
                        }
                    }
                    ids.failed.get_or_insert_with(|| why.clone());
                }
                ids.map.insert(id, made);
            }),
        )
    });
    (id, dims)
}

/// [`submit`] for an op that makes several buffers (`dims` theirs, in order): each named now; if
/// the op fails, or makes another count or shape, every one of them reports it.
fn submit_many(
    kind: &'static str,
    device: TtDevice,
    dims: Vec<[usize; 2]>,
    what: impl FnOnce() -> String + Send + 'static,
    op: impl FnOnce(&mut dyn Engine, &Ids) -> Result<Vec<(BufferId, [usize; 2])>, TtError>
        + Send
        + 'static,
) -> Vec<(BufferId, [usize; 2])> {
    let named: Vec<(BufferId, [usize; 2])> = dims.iter().map(|&d| (name(d), d)).collect();
    let ids: Vec<BufferId> = named.iter().map(|n| n.0).collect();
    crate::traffic::timed(kind, || {
        send(
            device,
            Box::new(move |engine, map| {
                let made = op(engine, map).and_then(|got| {
                    let shapes: Vec<[usize; 2]> = got.iter().map(|g| g.1).collect();
                    if shapes == dims {
                        Ok(got)
                    } else {
                        for (e, _) in got {
                            engine.free(e);
                        }
                        Err(TtError::Device(format!(
                            "made {shapes:?} where {dims:?} was expected"
                        )))
                    }
                });
                match made {
                    Ok(got) => {
                        for (&id, (e, _)) in ids.iter().zip(got) {
                            map.map.insert(id, Ok(e));
                        }
                    }
                    Err(e) => {
                        let why = Arc::new(TtError::Op {
                            what: what(),
                            device,
                            cause: Arc::new(e),
                        });
                        if map.failed.is_none() {
                            if let Some(context) = engine.failure_context() {
                                eprintln!(
                                    "burn-tt: the first failure ({why}), the devices: {context}"
                                );
                            }
                        }
                        map.failed.get_or_insert_with(|| why.clone());
                        for &id in &ids {
                            map.map.insert(id, Err(why.clone()));
                        }
                    }
                }
            }),
        )
    });
    named
}

/// `A[m, k] @ B[k, n]` on `device`, panicking on a device error.
pub(crate) fn matmul(device: TtDevice, a: &[f32], b: &[f32], mkn: [usize; 3]) -> Vec<f32> {
    crate::report::staged(mkn);
    let (a, b) = (a.to_vec(), b.to_vec());
    timed_run("matmul_host", device, move |engine, _| {
        engine.matmul(&a, &b, mkn)
    })
    .unwrap_or_else(|e| panic!("matmul {mkn:?} on {device}: {e}"))
}

/// A native full reduction for an engine without resident tensor storage.
pub(crate) fn full_reduce(device: TtDevice, values: Vec<f32>, dims: [usize; 2], mean: bool) -> f32 {
    crate::report::staged_reduce(dims);
    timed_run("full_reduce", device, move |engine, _| {
        engine.full_reduce(&values, dims, mean)
    })
    .unwrap_or_else(|e| panic!("native full reduction {dims:?} on {device}: {e}"))
}

pub(crate) fn elementwise_mode(device: TtDevice) -> ElementwiseMode {
    ensure_attached(device).unwrap_or_else(|e| panic!("{e}"));
    with_attached(|a| a.get(&device).filter(|d| d.live()).map(|d| d.elementwise))
        .unwrap_or_else(|| panic!("{}", TtError::NotAttached { device }))
}

/// How matmuls on `device` accumulate: the attachment's snapshot, with no
/// server round trip.
pub(crate) fn matmul_mode(device: TtDevice) -> MatmulMode {
    ensure_attached(device).unwrap_or_else(|e| panic!("{e}"));
    with_attached(|a| a.get(&device).filter(|d| d.live()).map(|d| d.matmul))
        .unwrap_or_else(|| panic!("{}", TtError::NotAttached { device }))
}

/// `device`'s attachment's numeric contract, attaching it if nothing has.
pub(crate) fn numerics(device: TtDevice) -> Result<crate::Numerics, TtError> {
    ensure_attached(device)?;
    with_attached(|a| a.get(&device).filter(|d| d.live()).map(|d| d.numerics))
        .ok_or(TtError::NotAttached { device })
}

/// Can `device`'s engine run [`MatmulMode::Exact`]? The attachment's snapshot.
pub(crate) fn supports_exact_matmul(device: TtDevice) -> bool {
    ensure_attached(device).unwrap_or_else(|e| panic!("{e}"));
    with_attached(|a| {
        a.get(&device)
            .filter(|d| d.live())
            .map(|d| d.exact_matmul_ok)
    })
    .unwrap_or_else(|| panic!("{}", TtError::NotAttached { device }))
}

/// Does `device`'s engine keep tensors on the device? Asked once per
/// attachment, so a device attached again with another engine is asked again.
///
/// # Panics
///
/// If the device has no engine and the registry cannot attach one
/// ([`ensure_attached`]): the op that asks needs a device.
pub(crate) fn supports_dram(device: TtDevice) -> bool {
    ensure_attached(device).unwrap_or_else(|e| panic!("{e}"));
    let known = with_attached(|a| {
        a.get(&device)
            .filter(|d| d.live())
            .map(|d| d.supports_dram.clone())
    })
    .unwrap_or_else(|| panic!("{}", TtError::NotAttached { device }));
    *known.get_or_init(|| run(device, |engine, _| engine.supports_dram()))
}

/// How many cards `device`'s engine computes on ([`Engine::cards`]).
pub(crate) fn cards(device: TtDevice) -> usize {
    run(device, |engine, _| engine.cards())
}

/// Does `device`'s engine take a batched matmul's layout
/// ([`matmul_dram_batched_layout`])? Asked once an attachment; `false` for a
/// mesh, whose batched products are its own.
pub(crate) fn supports_batched_layout(device: TtDevice) -> bool {
    if !supports_dram(device) {
        return false;
    }
    let known = with_attached(|a| {
        a.get(&device)
            .filter(|d| d.live())
            .map(|d| d.supports_layout.clone())
    })
    .unwrap_or_else(|| panic!("{}", TtError::NotAttached { device }));
    *known.get_or_init(|| run(device, |engine, _| engine.supports_batched_layout()))
}

/// Whether `device` is several cards that compute as one ([`mesh_execution`]), which waits for nothing but the first
/// time it is asked an attachment.
pub(crate) fn on_a_mesh(device: TtDevice) -> bool {
    let known = with_attached(|a| {
        a.get(&device)
            .filter(|d| d.live())
            .map(|d| d.on_a_mesh.clone())
    })
    .unwrap_or_else(|| panic!("{}", TtError::NotAttached { device }));
    *known.get_or_init(|| mesh_execution(device).is_some())
}

/// Can `device` be used for device ops: it has an engine, or the registry
/// attaches one now? `false` for a device nothing can serve (no such card),
/// whose tensors then stay on the host. The reason is remembered and the next
/// op that needs the device ([`supports_dram`]) reports it.
pub(crate) fn attachable(device: TtDevice) -> bool {
    ensure_attached(device).is_ok()
}

/// Everything `device`'s engine has moved across its transport so far, if it
/// can say ([`Engine::device_traffic`]). Queued behind every job already sent,
/// frees included, so it counts all of them.
///
/// `None` for a device with no engine, which this does not attach.
pub fn device_traffic(device: TtDevice) -> Option<tt_device::Traffic> {
    run_if_attached(device, |engine, _| engine.device_traffic()).flatten()
}

/// Wait for queued work, then report completed per-chip products and mover ACKs.
pub fn mesh_execution(device: TtDevice) -> Option<tt_kernels::shard::FabricExecution> {
    run(device, |engine, _| engine.mesh_execution())
}

/// The values of an F32 host tensor: its own bytes, copied only where they are not aligned.
fn f32s(data: &burn_backend::TensorData) -> Result<std::borrow::Cow<'_, [f32]>, TtError> {
    match data.as_slice::<f32>() {
        Ok(v) => Ok(v.into()),
        Err(_) => data
            .to_vec::<f32>()
            .map(Into::into)
            .map_err(|e| TtError::Device(format!("an upload's F32 values: {e:?}"))),
    }
}

/// The bits of a host tensor of two-byte values, as [`f32s`].
fn u16s(data: &burn_backend::TensorData) -> std::borrow::Cow<'_, [u16]> {
    let bytes: &[u8] = &data.bytes;
    match bytemuck::try_cast_slice(bytes) {
        Ok(bits) => bits.into(),
        Err(_) => bytes
            .chunks_exact(2)
            .map(|b| u16::from_ne_bytes([b[0], b[1]]))
            .collect(),
    }
}

/// Upload, panicking on a device error.
pub(crate) fn upload(
    device: TtDevice,
    values: Arc<burn_backend::TensorData>,
    rows: usize,
    cols: usize,
) -> BufferId {
    crate::traffic::uploaded(rows, cols);
    crate::report::uploaded(rows, cols);
    submit(
        "upload",
        device,
        [rows, cols],
        move || format!("upload [{rows}, {cols}]"),
        move |engine, _| {
            engine
                .upload(&f32s(&values)?, rows, cols)
                .map(|e| (e, [rows, cols]))
        },
    )
    .0
}

/// A host matrix uploaded dealt by expert ([`Engine::store_experts`]), stored as `format` or F32,
/// without waiting: `values` is a host tensor's row-major F32 data, shared, not copied.
pub(crate) fn store_experts(
    device: TtDevice,
    values: Arc<burn_backend::TensorData>,
    [rows, cols]: [usize; 2],
    dim: usize,
    experts: usize,
    format: Option<tt_kernels::bfp::BfpFormat>,
) -> BufferId {
    let tiles = rows.div_ceil(32) * cols.div_ceil(32);
    let bytes = match format {
        Some(f) => {
            tiles
                * (tt_isa::format::TileFormat::new(f.l1_format()).tile_bytes()
                    - tt_isa::dm::TILE_DATA as usize)
        }
        None => rows * cols * 4,
    };
    crate::traffic::uploaded_bytes(rows, cols, bytes as u64);
    crate::report::uploaded_bytes(bytes as u64);
    submit(
        "upload",
        device,
        [rows, cols],
        move || format!("experts dealt by expert, {format:?} [{rows}, {cols}] along {dim}"),
        move |engine, _| {
            engine
                .store_experts(&f32s(&values)?, [rows, cols], dim, experts, format)
                .map(|e| (e, [rows, cols]))
        },
    )
    .0
}

/// [`upload`] stored as `format`, packed on the host ([`Engine::upload_bfp`]), without waiting:
/// `values` is a host tensor's row-major F32 data, shared, not copied.
pub(crate) fn upload_bfp(
    device: TtDevice,
    values: Arc<burn_backend::TensorData>,
    rows: usize,
    cols: usize,
    format: tt_kernels::bfp::BfpFormat,
) -> BufferId {
    let packed = tt_isa::format::TileFormat::new(format.l1_format());
    let tiles = rows.div_ceil(32) * cols.div_ceil(32);
    let bytes = tiles * (packed.tile_bytes() - tt_isa::dm::TILE_DATA as usize);
    crate::traffic::uploaded_bytes(rows, cols, bytes as u64);
    crate::report::uploaded_bytes(bytes as u64);
    submit(
        "upload",
        device,
        [rows, cols],
        move || format!("upload {format:?} [{rows}, {cols}]"),
        move |engine, _| {
            engine
                .upload_bfp(&f32s(&values)?, rows, cols, format)
                .map(|e| (e, [rows, cols]))
        },
    )
    .0
}

/// [`upload_bfp`] of a matrix given by the block, decoded on the device's thread as it is packed.
pub(crate) fn upload_bfp_source(
    device: TtDevice,
    source: Arc<dyn tt_kernels::source::RowSource>,
    format: tt_kernels::bfp::BfpFormat,
) -> BufferId {
    let dims = source.shape();
    let [rows, cols] = dims;
    let packed = tt_isa::format::TileFormat::new(format.l1_format());
    let tiles = rows.div_ceil(32) * cols.div_ceil(32);
    let bytes = tiles * (packed.tile_bytes() - tt_isa::dm::TILE_DATA as usize);
    crate::traffic::uploaded_bytes(rows, cols, bytes as u64);
    crate::report::uploaded_bytes(bytes as u64);
    submit(
        "upload",
        device,
        dims,
        move || format!("upload {format:?} [{rows}, {cols}], read as it is packed"),
        move |engine, _| {
            engine
                .upload_bfp_source(&*source, format)
                .map(|e| (e, dims))
        },
    )
    .0
}

pub(crate) fn metadata(device: TtDevice, bits: Vec<u32>, dims: [usize; 2], elem: Elem) -> BufferId {
    submit(
        "metadata",
        device,
        dims,
        move || format!("pool geometry {dims:?}"),
        move |engine, _| engine.metadata(&bits, dims, elem).map(|id| (id, dims)),
    )
    .0
}

pub(crate) fn upload_bf16(
    device: TtDevice,
    values: Arc<burn_backend::TensorData>,
    rows: usize,
    cols: usize,
) -> BufferId {
    crate::traffic::uploaded_width(rows, cols, 2);
    crate::report::uploaded_width(rows, cols, 2);
    submit(
        "upload_bf16",
        device,
        [rows, cols],
        move || format!("BF16 [{rows}, {cols}]"),
        move |engine, _| {
            engine
                .upload_bf16(&u16s(&values), rows, cols)
                .map(|id| (id, [rows, cols]))
        },
    )
    .0
}

/// What a failed download of buffer `id` says: the op, the device and why.
fn download_failed(device: TtDevice, what: String, cause: TtError) -> TtError {
    TtError::Op {
        what,
        device,
        cause: Arc::new(cause),
    }
}

/// Download a BF16 or FP16 buffer's datums as bits.
pub(crate) fn try_download_bf16(
    device: TtDevice,
    id: BufferId,
    rows: usize,
    cols: usize,
) -> Result<Vec<u16>, TtError> {
    crate::traffic::downloaded_width(rows, cols, 2);
    crate::report::downloaded_width(rows, cols, 2);
    crate::traffic::timed("download_bf16", || {
        try_run(device, move |engine, ids| {
            ids.healthy()?;
            ids.get(id).and_then(|e| engine.download_bf16(e))
        })
    })
    .and_then(|r| r)
    .map_err(|e| download_failed(device, format!("BF16 download {id} [{rows}, {cols}]"), e))
}

pub(crate) fn cast_float(
    device: TtDevice,
    id: BufferId,
    dims: [usize; 2],
    bf16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "cast_float",
        device,
        dims,
        || "native floating-point storage conversion".into(),
        move |engine, ids| engine.cast_float(ids.get(id)?, bf16),
    )
}

/// [`cast_float`] of a block of a resident buffer, without waiting: the block's dims.
pub(crate) fn cast_block(device: TtDevice, a: BlockArg, bf16: bool) -> (BufferId, [usize; 2]) {
    submit(
        "cast_float",
        device,
        a.dims,
        || "native floating-point conversion of a block".into(),
        move |engine, ids| {
            let a = BlockArg {
                id: ids.get(a.id)?,
                ..a
            };
            engine.cast_block(a, bf16)
        },
    )
}

pub(crate) fn cast_bfp(
    device: TtDevice,
    id: BufferId,
    dims: [usize; 2],
    format: Option<tt_kernels::bfp::BfpFormat>,
) -> (BufferId, [usize; 2]) {
    submit(
        "cast_bfp",
        device,
        dims,
        move || format!("BFP storage {format:?}"),
        move |engine, ids| engine.cast_bfp(ids.get(id)?, format),
    )
}

/// [`Engine::cast_bf16_storage`]: `id` stored as BF16, or widened back to F32.
pub(crate) fn cast_bf16_storage(
    device: TtDevice,
    id: BufferId,
    dims: [usize; 2],
    store: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "cast_bf16_storage",
        device,
        dims,
        move || format!("BF16 storage, store {store}"),
        move |engine, ids| engine.cast_bf16_storage(ids.get(id)?, store),
    )
}

/// Upload datums as bits, panicking on a device error.
pub(crate) fn upload_bits(
    device: TtDevice,
    bits: Vec<u32>,
    rows: usize,
    cols: usize,
    elem: Elem,
) -> BufferId {
    crate::traffic::uploaded(rows, cols);
    crate::report::uploaded(rows, cols);
    submit(
        "upload",
        device,
        [rows, cols],
        move || format!("upload {elem:?} [{rows}, {cols}]"),
        move |engine, _| {
            engine
                .upload_bits(&bits, rows, cols, elem)
                .map(|e| (e, [rows, cols]))
        },
    )
    .0
}

pub(crate) fn pool_bf16(
    device: TtDevice,
    a: BufferId,
    windows: Vec<Vec<[usize; 2]>>,
    divisors: Vec<usize>,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "pool_bf16",
        device,
        dims,
        || "BF16 GAPOOL windows".into(),
        move |engine, ids| engine.pool_bf16(ids.get(a)?, &windows, &divisors, dims),
    )
}

pub(crate) fn download_bf16(device: TtDevice, id: BufferId, rows: usize, cols: usize) -> Vec<u16> {
    try_download_bf16(device, id, rows, cols).unwrap_or_else(|e| panic!("{e}"))
}

/// Download any buffer's datums as bits.
pub(crate) fn try_download_bits(
    device: TtDevice,
    id: BufferId,
    rows: usize,
    cols: usize,
) -> Result<Vec<u32>, TtError> {
    let v = crate::traffic::timed("download", || {
        try_run(device, move |engine, ids| {
            ids.healthy()?;
            ids.get(id).and_then(|e| engine.download_bits(e))
        })
    })
    .and_then(|r| r)
    .map_err(|e| download_failed(device, format!("download {id}"), e))?;
    debug_assert_eq!(v.len(), rows * cols);
    crate::traffic::downloaded(rows, cols);
    crate::report::downloaded(rows, cols);
    Ok(v)
}

/// [`try_download_bits`], panicking on a device error.
pub(crate) fn download_bits(device: TtDevice, id: BufferId, rows: usize, cols: usize) -> Vec<u32> {
    try_download_bits(device, id, rows, cols).unwrap_or_else(|e| panic!("{e}"))
}

/// Download. `rows` and `cols` are the buffer's, for the traffic count.
pub(crate) fn try_download(
    device: TtDevice,
    id: BufferId,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, TtError> {
    let v = crate::traffic::timed("download", || {
        try_run(device, move |engine, ids| {
            ids.healthy()?;
            ids.get(id).and_then(|e| engine.download(e))
        })
    })
    .and_then(|r| r)
    .map_err(|e| download_failed(device, format!("download {id}"), e))?;
    debug_assert_eq!(v.len(), rows * cols);
    crate::traffic::downloaded(rows, cols);
    crate::report::downloaded(rows, cols);
    Ok(v)
}

/// [`try_download`], panicking on a device error.
pub(crate) fn download(device: TtDevice, id: BufferId, rows: usize, cols: usize) -> Vec<f32> {
    try_download(device, id, rows, cols).unwrap_or_else(|e| panic!("{e}"))
}

/// Free, without waiting; nothing to do if the device has gone.
pub(crate) fn free(device: TtDevice, id: BufferId) {
    forget(id);
    if let Some(sender) =
        with_attached(|a| a.get(&device).filter(|d| d.live()).map(|d| d.jobs.clone()))
    {
        let _ = sender.send(timed_job(
            crate::report::FREE,
            crate::profile::current_section(),
            Box::new(move |engine, ids| {
                // A buffer this attachment never made (a stale tensor's) is not
                // anyone's here: nothing to free.
                if let Some(Ok(e)) = ids.map.remove(&id) {
                    engine.free(e);
                }
            }),
        ));
    }
}

/// Element-wise on the device -- the whole op, both scalars, and a ternary
/// Element-wise on the device -- the whole op, both scalars, and a ternary
/// op's third operand -- without waiting: the result is `a`'s shape.
pub(crate) fn eltwise_op(
    device: TtDevice,
    op: tt_kernels::tensor::Eltwise,
    a: BufferId,
    b: Option<BufferId>,
    c: Option<BufferId>,
) -> (BufferId, [usize; 2]) {
    eltwise_op_as(device, op, a, b, c, false)
}

/// [`eltwise_op`], its F32 result rounded once to BF16 on the card where `bf16`
/// (`Engine::eltwise_op_as`), without waiting.
pub(crate) fn eltwise_op_as(
    device: TtDevice,
    op: tt_kernels::tensor::Eltwise,
    a: BufferId,
    b: Option<BufferId>,
    c: Option<BufferId>,
    bf16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "eltwise",
        device,
        dims_of(a),
        move || match bf16 {
            false => format!("element-wise {:#x}", op.kind),
            true => format!("element-wise {:#x}, a BF16 result", op.kind),
        },
        move |engine, ids| {
            let b = b.map(|b| ids.get(b)).transpose()?;
            let c = c.map(|c| ids.get(c)).transpose()?;
            match bf16 {
                false => engine.eltwise_op(op, ids.get(a)?, b, c),
                true => engine.eltwise_op_as(op, ids.get(a)?, b, c, true),
            }
        },
    )
}

/// [`eltwise_op_as`] of an element-wise chain (`tt_kernels::sfpu::chain`), without waiting:
/// the result is `dims`, `a`'s matrix or its one row where the chain sums rows
/// (`Chain::reduces`).
pub(crate) fn chain_op(
    device: TtDevice,
    op: tt_kernels::tensor::Eltwise,
    a: BufferId,
    b: Option<BufferId>,
    c: Option<BufferId>,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "eltwise",
        device,
        dims,
        move || format!("element-wise chain {:#x}", op.kind),
        move |engine, ids| {
            let b = b.map(|b| ids.get(b)).transpose()?;
            let c = c.map(|c| ids.get(c)).transpose()?;
            engine.eltwise_op(op, ids.get(a)?, b, c)
        },
    )
}

/// A block of a resident buffer, as [`Engine::eltwise_blocks`] reads it: the
/// `dims` elements whose top-left is `at` (a tile boundary; ragged only at
/// the buffer's own edge).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BlockArg {
    pub id: BufferId,
    pub at: [usize; 2],
    pub dims: [usize; 2],
}

/// [`eltwise_op`] over blocks of resident buffers, without waiting: the
/// result is `a`'s block's dims, its F32 result rounded once to BF16 on the card where `bf16`
/// (`Engine::eltwise_blocks_as`).
pub(crate) fn eltwise_blocks_as(
    device: TtDevice,
    op: tt_kernels::tensor::Eltwise,
    a: BlockArg,
    b: Option<BlockArg>,
    c: Option<BlockArg>,
    bf16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "eltwise",
        device,
        a.dims,
        move || match bf16 {
            false => format!("element-wise {:#x} on blocks", op.kind),
            true => format!("element-wise {:#x} on blocks, a BF16 result", op.kind),
        },
        move |engine, ids| {
            let get = |x: BlockArg| -> Result<BlockArg, TtError> {
                Ok(BlockArg {
                    id: ids.get(x.id)?,
                    ..x
                })
            };
            let (b, c) = (b.map(get).transpose()?, c.map(get).transpose()?);
            match bf16 {
                false => engine.eltwise_blocks(op, get(a)?, b, c),
                true => engine.eltwise_blocks_as(op, get(a)?, b, c, true),
            }
        },
    )
}

/// Rotary position embedding as one op on the device, without waiting: `x`'s block's dims.
pub(crate) fn rope_blocks(
    device: TtDevice,
    x: BlockArg,
    cos: BlockArg,
    sin: BlockArg,
    head: usize,
    bf16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "rope",
        device,
        x.dims,
        move || format!("rope, heads of {head}"),
        move |engine, ids| {
            let get = |b: BlockArg| -> Result<BlockArg, TtError> {
                Ok(BlockArg {
                    id: ids.get(b.id)?,
                    ..b
                })
            };
            engine.rope_blocks(get(x)?, get(cos)?, get(sin)?, head, bf16)
        },
    )
}

/// `x^y` on the device, without waiting: `x`'s shape.
pub(crate) fn pow(device: TtDevice, x: BufferId, y: PowArg) -> (BufferId, [usize; 2]) {
    submit(
        "pow",
        device,
        dims_of(x),
        || "pow".into(),
        move |engine, ids| {
            let y = match y {
                PowArg::Tensor(t) => PowArg::Tensor(ids.get(t)?),
                PowArg::Int(t) => PowArg::Int(ids.get(t)?),
                s @ PowArg::Scalar(_) => s,
            };
            engine.pow(ids.get(x)?, y)
        },
    )
}

/// A reduction on the device, without waiting: one row (over rows) or one
/// column (over columns) of `a`'s.
pub(crate) fn reduce(
    device: TtDevice,
    a: BufferId,
    op: tt_kernels::sfpu::reduce::ReduceOp,
    axis: tt_kernels::sfpu::reduce::Axis,
) -> (BufferId, [usize; 2]) {
    reduce_then(device, a, op, axis, None)
}

/// [`reduce`] with `then`'s exact unary kind on the result before its pack
/// (`tt_kernels::tensor::sfpu_reduce_then`): a softmax's clamps. A few long rows are split over
/// units (`Session::reduce_in`), a sum's only under the performance contract.
pub(crate) fn reduce_then(
    device: TtDevice,
    a: BufferId,
    op: tt_kernels::sfpu::reduce::ReduceOp,
    axis: tt_kernels::sfpu::reduce::Axis,
    then: tt_kernels::tensor::ReduceThen,
) -> (BufferId, [usize; 2]) {
    use tt_kernels::sfpu::reduce::Axis;
    let [r, c] = dims_of(a);
    let dims = match axis {
        Axis::Rows => [1, c],
        Axis::Cols => [r, 1],
    };
    let reorder = crate::numerics::reorders(device);
    submit(
        "reduce",
        device,
        dims,
        move || format!("{op:?} over {axis:?}"),
        move |engine, ids| engine.reduce(ids.get(a)?, op, axis, then, reorder),
    )
}

/// RMSNorm's statistic on the device, without waiting: each row's `sqrt(mean(a a) + eps)`,
/// `[rows, 1]`. The caller has checked the row fits one job (`tt_kernels::sfpu::norm::fits`).
/// The index of each of `rows` rows' largest element on the device (`[rows, 1]`, `rows` up to
/// 32), without waiting.
pub(crate) fn argmax_row(device: TtDevice, a: BufferId, rows: usize) -> (BufferId, [usize; 2]) {
    submit(
        "argmax_row",
        device,
        [rows, 1],
        || "argmax row".into(),
        move |engine, ids| engine.argmax_row(ids.get(a)?),
    )
}

/// The indices of each row's `k` largest elements on the device, ascending, without waiting.
pub(crate) fn top_k_ids(
    device: TtDevice,
    a: BufferId,
    rows: usize,
    k: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "top_k_ids",
        device,
        [rows, k],
        move || format!("top-{k} ids of {rows} rows"),
        move |engine, ids| engine.top_k_ids(ids.get(a)?, k),
    )
}

/// Each row's 16 largest elements with their indices on the device, `[rows, 32]`, or the best of
/// such pairs, without waiting (`Engine::top_k_pairs`).
pub(crate) fn top_k_pairs(
    device: TtDevice,
    a: BufferId,
    rows: usize,
    of_pairs: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "top_k_pairs",
        device,
        [rows, 32],
        move || format!("top-16 pairs of {rows} rows"),
        move |engine, ids| engine.top_k_pairs(ids.get(a)?, of_pairs),
    )
}

/// The columns each row of `a` (`[rows, cols]`) leaves out on the device, without waiting
/// (`Engine::leave_out`).
pub(crate) fn leave_out(
    device: TtDevice,
    a: BufferId,
    limits: BufferId,
    [rows, cols]: [usize; 2],
    k: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "leave_out",
        device,
        [rows, cols],
        move || format!("what {rows} rows of {cols} leave out keeping {k}"),
        move |engine, ids| engine.leave_out(ids.get(a)?, ids.get(limits)?, k),
    )
}

/// The ids of each of `rows` rows' `k` largest scores on the device, without waiting
/// (`Engine::wide_top_k_ids`).
pub(crate) fn wide_top_k_ids(
    device: TtDevice,
    a: BufferId,
    limits: BufferId,
    rows: usize,
    k: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "wide_top_k_ids",
        device,
        [rows, k],
        move || format!("the ids of the {k} best of each of {rows} rows"),
        move |engine, ids| engine.wide_top_k_ids(ids.get(a)?, ids.get(limits)?, k),
    )
}

/// A routed product on the device, without waiting: `a` (`[t, K]` or `[t, k block 32]`, `t` at
/// most 32) against the blocks of `b` that rows `row..row + t` of `ids` name, their first `k`,
/// row `i` of the result row `i` of `a`'s (`Engine::matmul_routed`).
pub(crate) fn matmul_routed(
    device: TtDevice,
    a: BufferId,
    b: BufferId,
    ids: BufferId,
    [row, k]: [usize; 2],
    block: usize,
    mode: tt_kernels::tensor::Routed,
) -> (BufferId, [usize; 2]) {
    let n = match mode {
        tt_kernels::tensor::Routed::Columns => k * block * 32,
        tt_kernels::tensor::Routed::Rows => dims_of(b)[1],
    };
    submit(
        "matmul_routed",
        device,
        [dims_of(a)[0], n],
        move || format!("routed matmul ({mode:?})"),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, i| {
                engine.matmul_routed(
                    i.get(a)?,
                    i.get(b)?,
                    i.get(ids)?,
                    [row, k],
                    block,
                    mode,
                    fidelity,
                )
            }
        },
    )
}

/// Where a mixture-of-experts layer's dense matrices keep zero blocks among their experts'
/// blocks: what an unused page of a route table can name, so that a grouped product skips it
/// (`docs/guide/mixture-of-experts.md`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Zeros {
    /// Nowhere (`[E0..E]`): on one card an unused page names the experts' count, past the weight's
    /// blocks, which only a product that skips it may be given.
    #[default]
    None,
    /// After the last expert (`[E0..E, Z]`): a layer that is whole on one card.
    Last,
    /// After each half (`[E0..h, Z, Eh..E, Z]`): experts dealt to two cards by expert
    /// (`crate::tp::place_experts`), or that layout on one card.
    Halves,
}

/// What a one-card engine's route table names for an unused page: the layout's last zero block, or
/// with none the experts' count, past the weight's blocks. Either way a grouped product skips those
/// pages (`docs/guide/mixture-of-experts.md`; [`crate::ops::Pages::unused`]).
pub fn one_card_unused(zeros: Zeros) -> tt_kernels::route::Unused {
    match zeros {
        Zeros::Last | Zeros::Halves => tt_kernels::route::Unused::ZeroBlock,
        Zeros::None => tt_kernels::route::Unused::Skipped,
    }
}

/// A chunk's route table on the device, without waiting (`Engine::route_pages`): four results.
pub(crate) fn route_pages(
    device: TtDevice,
    ids: BufferId,
    experts: usize,
    zeros: Zeros,
) -> Vec<(BufferId, [usize; 2])> {
    let [t, k] = dims_of(ids);
    let halves = zeros == Zeros::Halves;
    let held = if halves { experts / 2 } else { experts };
    let pages = (t * k).div_ceil(32)
        + if halves && cards(device) >= 2 {
            held
        } else {
            experts
        };
    submit_many(
        "route_pages",
        device,
        vec![[pages, 1], [1, 32 * pages], [1, 32 * pages], [t, k]],
        move || format!("the route table of {t} tokens' {k} picks"),
        move |engine, i| engine.route_pages(i.get(ids)?, experts, zeros),
    )
}

/// Each card's partial `a` summed over the cards on the device, without waiting
/// (`Engine::sum_cards`).
pub(crate) fn sum_cards(device: TtDevice, a: BufferId) -> (BufferId, [usize; 2]) {
    submit(
        "sum_cards",
        device,
        dims_of(a),
        move || "the cards' partials summed".to_string(),
        move |engine, i| engine.sum_cards(i.get(a)?),
    )
}

/// A grouped product on the device, without waiting (`Engine::matmul_grouped`): `a`
/// (`[pages 32, K]`) page by page against the blocks of `b` that `pid` (`[pages, 1]`) names,
/// pages naming `skip` or past it read nothing.
pub(crate) fn matmul_grouped(
    device: TtDevice,
    a: BufferId,
    b: BufferId,
    pid: BufferId,
    block: usize,
    mode: tt_kernels::tensor::Routed,
    skip: Option<usize>,
) -> (BufferId, [usize; 2]) {
    let n = match mode {
        tt_kernels::tensor::Routed::Columns => block * 32,
        tt_kernels::tensor::Routed::Rows => dims_of(b)[1],
    };
    submit(
        "matmul_grouped",
        device,
        [dims_of(a)[0], n],
        move || format!("grouped matmul ({mode:?})"),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, i| {
                engine.matmul_grouped(
                    i.get(a)?,
                    i.get(b)?,
                    i.get(pid)?,
                    block,
                    mode,
                    fidelity,
                    skip,
                )
            }
        },
    )
}

/// [`matmul_grouped`] with its result's rows laid dense, without waiting
/// (`Engine::matmul_grouped_dense`): the slots, `[pages 32 32, ceil(N / 1024) 32]`.
pub(crate) fn matmul_grouped_dense(
    device: TtDevice,
    a: BufferId,
    b: BufferId,
    pid: BufferId,
    block: usize,
    mode: tt_kernels::tensor::Routed,
    skip: Option<usize>,
) -> (BufferId, [usize; 2]) {
    let n = match mode {
        tt_kernels::tensor::Routed::Columns => block * 32,
        tt_kernels::tensor::Routed::Rows => dims_of(b)[1],
    };
    submit(
        "matmul_grouped_dense",
        device,
        [dims_of(a)[0] * 32, n.div_ceil(32).div_ceil(32) * 32],
        move || format!("grouped matmul ({mode:?}) to dense rows"),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, i| {
                engine.matmul_grouped_dense(
                    i.get(a)?,
                    i.get(b)?,
                    i.get(pid)?,
                    block,
                    mode,
                    fidelity,
                    skip,
                )
            }
        },
    )
}

/// Fused L1-resident grouped MoE expert-page stage, without waiting
/// (`Engine::moe_grouped_fused`): the slots, `[pages 32 32, ceil(H / 1024) 32]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_grouped_fused(
    device: TtDevice,
    x: BufferId,
    page_rows: BufferId,
    wp: BufferId,
    gate: BufferId,
    up: BufferId,
    down: BufferId,
    pid: BufferId,
    block: usize,
    skip: Option<usize>,
) -> (BufferId, [usize; 2]) {
    let p32 = dims_of(wp)[0];
    let n = dims_of(down)[1];
    let h_bf16 = crate::numerics::reorders(device);
    submit(
        "moe_grouped_fused",
        device,
        [p32 * 32, n.div_ceil(32).div_ceil(32) * 32],
        || "fused L1-resident grouped MoE stage".into(),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, i| {
                engine.moe_grouped_fused(
                    i.get(x)?,
                    i.get(page_rows)?,
                    i.get(wp)?,
                    i.get(gate)?,
                    i.get(up)?,
                    i.get(down)?,
                    i.get(pid)?,
                    block,
                    fidelity,
                    h_bf16,
                    skip,
                )
            }
        },
    )
}

/// Fused L1-resident hyper-connection write + grouped RMSNorm (`Engine::hyper_write_norm`).
pub(crate) fn hyper_write_norm(
    device: TtDevice,
    x: BufferId,
    y: BufferId,
    w: BufferId,
    scale: BufferId,
    streams: usize,
    eps: f32,
) -> Vec<(BufferId, [usize; 2])> {
    let dims = dims_of(x);
    submit_many(
        "hyper_write_norm",
        device,
        vec![dims, dims],
        || "fused hyper-connection write and grouped RMSNorm".into(),
        move |engine, i| {
            engine.hyper_write_norm(i.get(x)?, i.get(y)?, i.get(w)?, i.get(scale)?, streams, eps)
        },
    )
}

/// What lies between two products of a stream with sandwich norms (`Engine::sum_norm_add`), without
/// waiting: the stream `dims`, and with `then` its norm.
pub(crate) fn sum_norm_add(
    device: TtDevice,
    ids: Vec<BufferId>,
    eps: [f32; 2],
    then: Option<Elem>,
    dims: [usize; 2],
) -> Vec<(BufferId, [usize; 2])> {
    submit_many(
        "sum_norm_add",
        device,
        vec![dims; 1 + usize::from(then.is_some())],
        || "a stream's sum and norms".into(),
        move |engine, map| {
            let ids: Vec<_> = ids.iter().map(|&i| map.get(i)).collect::<Result<_, _>>()?;
            engine.sum_norm_add(&ids, eps, then)
        },
    )
}

/// Fused L1-resident hyper-connection read mix (`Engine::hyper_read_mix`).
pub(crate) fn hyper_read_mix(
    device: TtDevice,
    m_low: BufferId,
    w_up: BufferId,
    xn: BufferId,
    streams: usize,
) -> (BufferId, [usize; 2]) {
    let [t, _] = dims_of(m_low);
    let h_cols = dims_of(xn)[1] / streams;
    submit(
        "hyper_read_mix",
        device,
        [t, h_cols],
        || "fused hyper-connection read mix".into(),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, i| {
                engine.hyper_read_mix(i.get(m_low)?, i.get(w_up)?, i.get(xn)?, streams, fidelity)
            }
        },
    )
}

/// Rows of the `table`-shaped product whose dense rows are `slots`, chosen by `indices` (a
/// resident `[1, n]` I32 buffer), without waiting (`Engine::select_dense`): `[n, cols]`.
pub(crate) fn select_dense(
    device: TtDevice,
    slots: BufferId,
    table: [usize; 2],
    indices: BufferId,
    n: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "select_dense",
        device,
        [n, table[1]],
        || "a row select from dense rows".into(),
        move |engine, i| engine.select_dense(i.get(slots)?, table, i.get(indices)?),
    )
}

/// The sum, in pick order from the first, of the rows of the `table`-shaped product whose dense
/// rows are `slots` that `picks` (a resident `[t, k]` I32 buffer) names, without waiting
/// (`Engine::combine_dense`): `[t, cols]`.
pub(crate) fn combine_dense(
    device: TtDevice,
    slots: BufferId,
    table: [usize; 2],
    picks: BufferId,
    t: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "combine_dense",
        device,
        [t, table[1]],
        || "the MoE combine from dense rows".into(),
        move |engine, i| engine.combine_dense(i.get(slots)?, table, i.get(picks)?),
    )
}

/// Routed products of `a` against `bs` as one joined op on the device, without waiting
/// (`Engine::matmul_routed_many`): a result each, as [`matmul_routed`]'s.
pub(crate) fn matmul_routed_many(
    device: TtDevice,
    a: BufferId,
    bs: Vec<BufferId>,
    ids: BufferId,
    [row, k]: [usize; 2],
    block: usize,
    mode: tt_kernels::tensor::Routed,
) -> Vec<(BufferId, [usize; 2])> {
    let n = match mode {
        tt_kernels::tensor::Routed::Columns => k * block * 32,
        tt_kernels::tensor::Routed::Rows => dims_of(bs[0])[1],
    };
    let count = bs.len();
    submit_many(
        "matmul_routed",
        device,
        vec![[dims_of(a)[0], n]; count],
        move || format!("{count} routed matmuls ({mode:?}) as one op"),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, i| {
                let bs = bs
                    .iter()
                    .map(|&b| i.get(b))
                    .collect::<Result<Vec<_>, _>>()?;
                engine.matmul_routed_many(
                    i.get(a)?,
                    &bs,
                    i.get(ids)?,
                    [row, k],
                    block,
                    mode,
                    fidelity,
                )
            }
        },
    )
}

/// `softmax(scale x, masked)` over each row of `x` on the device, without waiting
/// (`Session::softmax_rows`).
pub(crate) fn softmax_rows(
    device: TtDevice,
    x: BufferId,
    mask: BufferId,
    scale: f32,
) -> (BufferId, [usize; 2]) {
    submit(
        "softmax_rows",
        device,
        dims_of(x),
        move || format!("scale {scale:e}"),
        move |engine, ids| engine.softmax_rows(ids.get(x)?, ids.get(mask)?, scale),
    )
}

/// `a / sqrt(mean(a a) + eps)` over each row on the device, without waiting.
pub(crate) fn rms_norm(
    device: TtDevice,
    a: BufferId,
    gamma: Option<BufferId>,
    eps: f32,
) -> (BufferId, [usize; 2]) {
    rms_norm_as(device, a, gamma, eps, false)
}

/// [`rms_norm`], its F32 result rounded once to BF16 on the card where `bf16`
/// (`Engine::rms_norm_as`), without waiting.
pub(crate) fn rms_norm_as(
    device: TtDevice,
    a: BufferId,
    gamma: Option<BufferId>,
    eps: f32,
    bf16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "rms_norm",
        device,
        dims_of(a),
        move || format!("eps {eps:e}, scaled {}, BF16 {bf16}", gamma.is_some()),
        move |engine, ids| {
            let gamma = match gamma {
                Some(g) => Some(ids.get(g)?),
                None => None,
            };
            match bf16 {
                false => engine.rms_norm(ids.get(a)?, gamma, eps),
                true => engine.rms_norm_as(ids.get(a)?, gamma, eps, true),
            }
        },
    )
}

/// A grouped RMSNorm over each group's block of `src` (`Engine::rms_norm_blocks`), without
/// waiting: the result `[rows, at.len() width]`.
pub(crate) fn rms_norm_blocks(
    device: TtDevice,
    src: BufferId,
    rows: usize,
    width: usize,
    at: Vec<[usize; 2]>,
    gamma: Option<BufferId>,
    eps: f32,
) -> (BufferId, [usize; 2]) {
    let dims = [rows, width * at.len()];
    submit(
        "rms_norm_blocks",
        device,
        dims,
        move || {
            format!(
                "{rows} rows, groups of {width}, eps {eps:e}, scaled {}",
                gamma.is_some()
            )
        },
        move |engine, ids| {
            let gamma = match gamma {
                Some(g) => Some(ids.get(g)?),
                None => None,
            };
            engine.rms_norm_blocks(ids.get(src)?, rows, width, at, gamma, eps)
        },
    )
}

/// A grouped RMSNorm on the device (`Engine::rms_norm_grouped`), without waiting.
pub(crate) fn rms_norm_grouped(
    device: TtDevice,
    a: BufferId,
    gamma: Option<BufferId>,
    group: usize,
    eps: f32,
    bf16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "rms_norm_grouped",
        device,
        dims_of(a),
        move || {
            format!(
                "group {group}, eps {eps:e}, scaled {}, BF16 {bf16}",
                gamma.is_some()
            )
        },
        move |engine, ids| {
            let gamma = match gamma {
                Some(g) => Some(ids.get(g)?),
                None => None,
            };
            engine.rms_norm_grouped(ids.get(a)?, gamma, group, eps, bf16)
        },
    )
}

/// Each row's `sqrt(mean(a a) + eps)`, `[rows, 1]` F32 (`Engine::rms`, `Session::rms`), without
/// waiting.
pub(crate) fn rms_stat(device: TtDevice, a: BufferId, eps: f32) -> (BufferId, [usize; 2]) {
    let [rows, _] = dims_of(a);
    submit(
        "rms",
        device,
        [rows, 1],
        move || format!("RMS statistic, eps {eps:e}"),
        move |engine, ids| engine.rms(ids.get(a)?, eps),
    )
}

/// Burn's plain softmax over each row of `x` (of `x * scale`, where given), `x`'s dims, F32, as
/// one op (`Engine::softmax_short`), without waiting.
pub(crate) fn softmax_short(
    device: TtDevice,
    x: BufferId,
    scale: Option<f32>,
) -> (BufferId, [usize; 2]) {
    submit(
        "softmax_short",
        device,
        dims_of(x),
        move || match scale {
            Some(s) => format!("plain softmax over short rows, scale {s:e}"),
            None => "plain softmax over short rows".to_string(),
        },
        move |engine, ids| engine.softmax_short(ids.get(x)?, scale),
    )
}

/// A router's weights from its picks, `ids`' dims, F32 (`Engine::pick_normalize`), without
/// waiting.
pub(crate) fn pick_normalize(
    device: TtDevice,
    x: BufferId,
    picks: BufferId,
    eps: Option<f32>,
    scale: Option<f32>,
) -> (BufferId, [usize; 2]) {
    submit(
        "pick_normalize",
        device,
        dims_of(picks),
        || "a router's picks normalised".to_string(),
        move |engine, ids| engine.pick_normalize(ids.get(x)?, ids.get(picks)?, eps, scale),
    )
}

/// A router's choice and weights, `[rows, k]` I32 and F32 (`Engine::top_k_pick_normalize`),
/// without waiting.
pub(crate) fn top_k_pick_normalize(
    device: TtDevice,
    select: BufferId,
    source: BufferId,
    k: usize,
    eps: Option<f32>,
    scale: Option<f32>,
) -> [(BufferId, [usize; 2]); 2] {
    let rows = dims_of(select)[0];
    let made = submit_many(
        "top_k_pick_normalize",
        device,
        vec![[rows, k], [rows, k]],
        move || format!("a top-{k} of {rows} rows and its picks normalised"),
        move |engine, ids| {
            engine
                .top_k_pick_normalize(ids.get(select)?, ids.get(source)?, k, eps, scale)
                .map(Vec::from)
        },
    );
    [made[0], made[1]]
}

/// A router's scores, F32 (`Engine::sum_products`), without waiting: `[1, w.cols]` for a column
/// `x`, else `[32 n, w.cols]` for `n` columns (column `j`'s in row `32 j`).
pub(crate) fn sum_products(device: TtDevice, w: BufferId, x: BufferId) -> (BufferId, [usize; 2]) {
    let cols = dims_of(w)[1];
    let rows = match dims_of(x)[1] {
        1 => 1,
        n => 32 * n,
    };
    submit(
        "sum_products",
        device,
        [rows, cols],
        || "a column's products with a matrix summed over rows".to_string(),
        move |engine, ids| engine.sum_products(ids.get(w)?, ids.get(x)?),
    )
}

/// An L2 clip of each row, `a`'s dims, F32 (`Engine::l2_clip`), without waiting.
pub(crate) fn l2_clip(
    device: TtDevice,
    a: BufferId,
    eps: f32,
    scale: f32,
    cap: f32,
) -> (BufferId, [usize; 2]) {
    submit(
        "l2_clip",
        device,
        dims_of(a),
        move || format!("eps {eps:e}, scale {scale:e}, cap {cap:e}"),
        move |engine, ids| engine.l2_clip(ids.get(a)?, eps, scale, cap),
    )
}

/// The causal depthwise convolution of `x` (`[t, c]`, F32) after `state` with `taps` at
/// `dilation`, then `epilogue`, `x`'s dims (`Engine::causal_conv`), without waiting.
pub(crate) fn causal_conv(
    device: TtDevice,
    x: BufferId,
    x_cols: Option<tt_kernels::causal_conv::Cols>,
    state: BufferId,
    taps: BufferId,
    dilation: usize,
    epilogue: tt_kernels::causal_conv::Epilogue,
) -> (BufferId, [usize; 2]) {
    let [rows, cols] = dims_of(x);
    let dims = [rows, x_cols.map_or(cols, |w| w.cols)];
    submit(
        "causal_conv",
        device,
        dims,
        move || {
            format!(
                "[{}, {}] at dilation {dilation}, then {epilogue:?}",
                dims[0], dims[1]
            )
        },
        move |engine, ids| {
            engine.causal_conv(
                ids.get(x)?,
                x_cols,
                ids.get(state)?,
                ids.get(taps)?,
                dilation,
                epilogue,
            )
        },
    )
}

/// A padded chunk's next convolution state, `[past, c]` (`state`'s dims): the rows of the window
/// `[state, x]` that `index` names (`Engine::conv_carry`), without waiting.
pub(crate) fn conv_carry(
    device: TtDevice,
    x: BufferId,
    x_cols: Option<tt_kernels::causal_conv::Cols>,
    state: BufferId,
    index: BufferId,
) -> (BufferId, [usize; 2]) {
    let dims = dims_of(state);
    submit(
        "conv_carry",
        device,
        dims,
        move || format!("[{}, {}] from the window", dims[0], dims[1]),
        move |engine, ids| engine.conv_carry(ids.get(x)?, x_cols, ids.get(state)?, ids.get(index)?),
    )
}

pub(crate) fn scan(
    device: TtDevice,
    a: BufferId,
    op: tt_kernels::sfpu::scan::ScanOp,
) -> (BufferId, [usize; 2]) {
    submit(
        "scan",
        device,
        dims_of(a),
        move || format!("{op:?} scan"),
        move |engine, ids| engine.scan(ids.get(a)?, op),
    )
}

/// A row view on the device, without waiting.
pub(crate) fn slice_rows(
    device: TtDevice,
    a: BufferId,
    first: usize,
    rows: usize,
) -> (BufferId, [usize; 2]) {
    let [_, c] = dims_of(a);
    submit(
        "slice_rows",
        device,
        [rows, c],
        move || format!("row view {first}..{}", first + rows),
        move |engine, ids| engine.slice_rows(ids.get(a)?, first, rows),
    )
}

/// `op(A) @ op(B)` on the device, without waiting.
pub(crate) fn matmul_dram(
    device: TtDevice,
    a: BufferId,
    a_transposed: bool,
    b: BufferId,
    b_transposed: bool,
) -> (BufferId, [usize; 2]) {
    let ([ar, ac], [br, bc]) = (dims_of(a), dims_of(b));
    let m = if a_transposed { ac } else { ar };
    let n = if b_transposed { br } else { bc };
    submit("matmul_dram", device, [m, n], move || "matmul".into(), {
        // Frozen at submit time, as the matmul mode is: the closure runs on the server thread.
        let fidelity = crate::matmul_mode::fidelity_override();
        move |engine, ids| match fidelity {
            None => engine.matmul_dram(ids.get(a)?, a_transposed, ids.get(b)?, b_transposed),
            Some(f) => {
                engine.matmul_dram_at(ids.get(a)?, a_transposed, ids.get(b)?, b_transposed, f)
            }
        }
    })
}

/// [`matmul_dram`] with a BF16 result (`Engine::matmul_dram_bf16`; roadmap W1), without waiting. At
/// a fidelity override, the product at it narrowed once (`cast_float`), which the native one is.
pub(crate) fn matmul_dram_bf16(
    device: TtDevice,
    a: BufferId,
    a_transposed: bool,
    b: BufferId,
    b_transposed: bool,
) -> (BufferId, [usize; 2]) {
    let ([ar, ac], [br, bc]) = (dims_of(a), dims_of(b));
    let m = if a_transposed { ac } else { ar };
    let n = if b_transposed { br } else { bc };
    submit(
        "matmul_dram",
        device,
        [m, n],
        move || "matmul, a BF16 result".into(),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, ids| {
                let (a, b) = (ids.get(a)?, ids.get(b)?);
                match fidelity {
                    None => engine.matmul_dram_bf16(a, a_transposed, b, b_transposed),
                    Some(f) => {
                        let (c, _) = engine.matmul_dram_at(a, a_transposed, b, b_transposed, f)?;
                        let out = engine.cast_float(c, true);
                        engine.free(c);
                        out
                    }
                }
            }
        },
    )
}

/// A batched matmul over blocks on the device with `layout`
/// (`Session::matmul_dram_batched_with`), without waiting. Only where
/// [`supports_batched_layout`], at the attachment's own fidelity.
pub(crate) fn matmul_dram_batched_layout(
    device: TtDevice,
    a: BufferId,
    b: BufferId,
    items: Vec<(Block, Block)>,
    mkn: [usize; 3],
    layout: BatchedLayout,
) -> (BufferId, [usize; 2]) {
    let [m, _, n] = mkn;
    let rows = if layout.stacked || items.len() == 1 {
        items.len() * m
    } else {
        items.len() * m.div_ceil(32) * 32
    };
    submit(
        "matmul_dram",
        device,
        [rows, n],
        || "batched matmul".into(),
        move |engine, ids| {
            engine.matmul_dram_batched_layout(ids.get(a)?, ids.get(b)?, &items, mkn, layout)
        },
    )
}

/// A batched matmul over blocks on the device, without waiting.
pub(crate) fn matmul_dram_batched(
    device: TtDevice,
    a: BufferId,
    b: BufferId,
    items: Vec<(Block, Block)>,
    mkn: [usize; 3],
) -> (BufferId, [usize; 2]) {
    let [m, _, n] = mkn;
    submit(
        "matmul_dram",
        device,
        [items.len() * m, n],
        || "batched matmul".into(),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, ids| match fidelity {
                None => engine.matmul_dram_batched(ids.get(a)?, ids.get(b)?, &items, mkn),
                Some(f) => engine.matmul_dram_batched_at(ids.get(a)?, ids.get(b)?, &items, mkn, f),
            }
        },
    )
}

/// Attention for a few query rows a key/value head as one op on the device
/// (`Session::attention_rows`), without waiting: `[q, k, v, mask]`, the result `place.out`.
pub(crate) fn attention_rows(
    device: TtDevice,
    buffers: [BufferId; 4],
    items: Vec<tt_kernels::attention::Item>,
    place: tt_kernels::attention::Placement,
    dims: [usize; 4],
    scale: f32,
    sinks: Option<[BufferId; 2]>,
) -> (BufferId, [usize; 2]) {
    submit(
        "attention_rows",
        device,
        place.out,
        || "attention rows".into(),
        move |engine, ids| {
            let buffers = [
                ids.get(buffers[0])?,
                ids.get(buffers[1])?,
                ids.get(buffers[2])?,
                ids.get(buffers[3])?,
            ];
            let sinks = match sinks {
                Some([bias, sink]) => Some([ids.get(bias)?, ids.get(sink)?]),
                None => None,
            };
            engine.attention_rows(buffers, &items, place, dims, scale, sinks)
        },
    )
}

/// The Gated DeltaNet's delta rule for one token as one op (`Engine::delta_rule`), without
/// waiting: `[s, q, k, v, decay, beta]`; the heads' output rows `out` and the new state (`s`'s
/// dims).
pub(crate) fn delta_rule(
    device: TtDevice,
    operands: [BufferId; 6],
    items: Vec<tt_kernels::delta_rule::Item>,
    out: [usize; 2],
    dims: [usize; 2],
) -> [(BufferId, [usize; 2]); 2] {
    let state = dims_of(operands[0]);
    let made = submit_many(
        "delta_rule",
        device,
        vec![out, state],
        || "the delta rule".to_string(),
        move |engine, ids| {
            let o = |i: usize| ids.get(operands[i]);
            let ops = [o(0)?, o(1)?, o(2)?, o(3)?, o(4)?, o(5)?];
            engine.delta_rule(ops, false, &items, out, dims)
        },
    );
    [made[0], made[1]]
}

/// [`delta_rule`] with the state written over `s`'s own buffer, a state of the open capture
/// ([`donate`]), without waiting: the heads' output rows `out`, and the write's generation of `s`
/// (as [`write_row_runs_into`]'s).
pub(crate) fn delta_rule_in_place(
    device: TtDevice,
    operands: [BufferId; 6],
    items: Vec<tt_kernels::delta_rule::Item>,
    out: [usize; 2],
    dims: [usize; 2],
) -> Result<((BufferId, [usize; 2]), u64), TtError> {
    let s = operands[0];
    if donated_since(s).is_none() {
        return Err(TtError::Device(format!(
            "buffer {s} is not state of the open capture: it is not written in place"
        )));
    }
    let made = submit(
        "delta_rule",
        device,
        out,
        || "the delta rule, its state in place".to_string(),
        move |engine, ids| {
            let o = |i: usize| ids.get(operands[i]);
            let ops = [o(0)?, o(1)?, o(2)?, o(3)?, o(4)?, o(5)?];
            let made = engine.delta_rule(ops, true, &items, out, dims)?;
            Ok(made[0])
        },
    );
    Ok((made, next_generation(s)))
}

/// The chunkwise delta rule's in-order part as one op (`Engine::delta_blocks`), without waiting:
/// `[s, w, u, qg, p, kdt, gamma, a]`; the blocks' outputs `out` and the new state
/// (`s`'s dims).
pub(crate) fn delta_blocks(
    device: TtDevice,
    operands: [BufferId; 8],
    items: Vec<tt_kernels::delta_blocks::Item>,
    out: [usize; 2],
    dims: [usize; 2],
) -> [(BufferId, [usize; 2]); 2] {
    let state = dims_of(operands[0]);
    let made = submit_many(
        "delta_blocks",
        device,
        vec![out, state],
        || "the delta rule's blocks".to_string(),
        move |engine, ids| {
            let o = |i: usize| ids.get(operands[i]);
            let ops = [o(0)?, o(1)?, o(2)?, o(3)?, o(4)?, o(5)?, o(6)?, o(7)?];
            engine.delta_blocks(ops, false, &items, out, dims)
        },
    );
    [made[0], made[1]]
}

/// [`delta_blocks`] with the state written over `s`'s own buffer, a state of the open capture
/// ([`donate`]), without waiting: the blocks' outputs `out`, and the write's generation of `s`
/// (as [`delta_rule_in_place`]'s).
pub(crate) fn delta_blocks_in_place(
    device: TtDevice,
    operands: [BufferId; 8],
    items: Vec<tt_kernels::delta_blocks::Item>,
    out: [usize; 2],
    dims: [usize; 2],
) -> Result<((BufferId, [usize; 2]), u64), TtError> {
    let s = operands[0];
    if donated_since(s).is_none() {
        return Err(TtError::Device(format!(
            "buffer {s} is not state of the open capture: it is not written in place"
        )));
    }
    let made = submit(
        "delta_blocks",
        device,
        out,
        || "the delta rule's blocks, its state in place".to_string(),
        move |engine, ids| {
            let o = |i: usize| ids.get(operands[i]);
            let ops = [o(0)?, o(1)?, o(2)?, o(3)?, o(4)?, o(5)?, o(6)?, o(7)?];
            let made = engine.delta_blocks(ops, true, &items, out, dims)?;
            Ok(made[0])
        },
    );
    Ok((made, next_generation(s)))
}

/// The fused raw chunkwise delta rule (`Engine::delta_blocks_raw`), returning token-major output
/// `[T, vh * vd]` and next state (`s`'s dims).
pub(crate) fn delta_blocks_raw(
    device: TtDevice,
    operands: [BufferId; 6],
    dims: [usize; 4],
) -> [(BufferId, [usize; 2]); 2] {
    let state = dims_of(operands[0]);
    let out = [dims_of(operands[1])[0], dims[1] * dims[3]];
    let made = submit_many(
        "delta_blocks_raw",
        device,
        vec![out, state],
        || "the raw delta rule's blocks".to_string(),
        move |engine, ids| {
            let ops = [
                ids.get(operands[0])?,
                ids.get(operands[1])?,
                ids.get(operands[2])?,
                ids.get(operands[3])?,
                ids.get(operands[4])?,
                ids.get(operands[5])?,
            ];
            engine.delta_blocks_raw(ops, false, dims)
        },
    );
    [made[0], made[1]]
}

/// [`delta_blocks_raw`] writing `s` in place (for state of an open capture).
pub(crate) fn delta_blocks_raw_in_place(
    device: TtDevice,
    operands: [BufferId; 6],
    dims: [usize; 4],
) -> Result<((BufferId, [usize; 2]), u64), TtError> {
    let s = operands[0];
    if donated_since(s).is_none() {
        return Err(TtError::Device(format!(
            "buffer {s} is not state of the open capture: it is not written in place"
        )));
    }
    let out = [dims_of(operands[1])[0], dims[1] * dims[3]];
    let made = submit(
        "delta_blocks_raw",
        device,
        out,
        || "the raw delta rule's blocks, its state in place".to_string(),
        move |engine, ids| {
            let ops = [
                ids.get(operands[0])?,
                ids.get(operands[1])?,
                ids.get(operands[2])?,
                ids.get(operands[3])?,
                ids.get(operands[4])?,
                ids.get(operands[5])?,
            ];
            let made = engine.delta_blocks_raw(ops, true, dims)?;
            Ok(made[0])
        },
    );
    Ok((made, next_generation(s)))
}

/// Rows that each chose their keys, on the device, without waiting (`Engine::attention_chosen`).
pub(crate) fn attention_chosen(
    device: TtDevice,
    buffers: [BufferId; 5],
    shape: tt_kernels::chosen_attention::Shape,
    t: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "attention_chosen",
        device,
        [shape.kv * shape.per * t, shape.d],
        move || format!("{t} rows' attention over blocks of their own"),
        move |engine, ids| {
            let mut b = buffers;
            for x in &mut b {
                *x = ids.get(*x)?;
            }
            engine.attention_chosen(b, shape, t)
        },
    )
}

/// A copy of a cache laid by block (`dims` as stored) with positions written into it, without
/// waiting (`Engine::write_blocks`).
pub(crate) fn write_blocks(
    device: TtDevice,
    buffers: [BufferId; 3],
    heads: Vec<[usize; 2]>,
    d: usize,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "write_blocks",
        device,
        dims,
        || "positions written into a cache laid by block".into(),
        move |engine, ids| {
            let mut b = buffers;
            for x in &mut b {
                *x = ids.get(*x)?;
            }
            engine.write_blocks(b, &heads, d, false)
        },
    )
}

/// Blocks of a cache laid by block, as rows, without waiting (`Engine::take_blocks`).
pub(crate) fn take_blocks(
    device: TtDevice,
    cache: BufferId,
    ids_at: BufferId,
    d: usize,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "take_blocks",
        device,
        dims,
        || "blocks taken from a cache".into(),
        move |engine, ids| engine.take_blocks(ids.get(cache)?, ids.get(ids_at)?, d),
    )
}

/// A flash-style attention's block part on the device, without waiting.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_online(
    device: TtDevice,
    buffers: [BufferId; 4],
    chains: Vec<tt_kernels::attention::OnlineChain>,
    dims: [usize; 3],
    rows: usize,
    scale: f32,
) -> (BufferId, [usize; 2]) {
    submit(
        "attention_online",
        device,
        [rows, dims[2]],
        || "online attention".into(),
        move |engine, ids| {
            let mut b = [buffers[0]; 4];
            for (x, &id) in b.iter_mut().zip(&buffers) {
                *x = ids.get(id)?;
            }
            engine.attention_online(b, &chains, dims, rows, scale)
        },
    )
}

/// A bounded attention's keys, values and bias (`tt_kernels::attention_bounded::Segment`).
pub type BoundedSegment = (
    BufferId,
    BufferId,
    Option<(BufferId, tt_kernels::attention_bounded::Bias)>,
);

/// Attention whose scores are bounded on the device, without waiting.
pub(crate) fn attention_bounded(
    device: TtDevice,
    q: BufferId,
    segments: Vec<BoundedSegment>,
    chains: Vec<tt_kernels::attention_bounded::Chain>,
    dims: [usize; 3],
    out: [usize; 2],
    scale: f32,
) -> (BufferId, [usize; 2]) {
    submit(
        "attention_bounded",
        device,
        out,
        || "bounded attention".into(),
        move |engine, ids| {
            let segments = segments
                .iter()
                .map(|&(k, v, bias)| {
                    let bias = bias
                        .map(|(b, by)| Ok::<_, TtError>((ids.get(b)?, by)))
                        .transpose()?;
                    Ok((ids.get(k)?, ids.get(v)?, bias))
                })
                .collect::<Result<Vec<_>, TtError>>()?;
            engine.attention_bounded(ids.get(q)?, &segments, &chains, dims, out, scale)
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_partials(
    device: TtDevice,
    buffers: [BufferId; 5],
    items: Vec<tt_kernels::attention::BlockItem>,
    index: Option<(BufferId, usize)>,
    dims: [usize; 4],
    layout: [usize; 2],
    rows: usize,
    scale: f32,
) -> (BufferId, [usize; 2]) {
    let out = [rows, dims[3] + tt_kernels::attention::PARTIALS_EXTRA];
    submit(
        "attention_partials",
        device,
        out,
        || "attention partials".into(),
        move |engine, ids| {
            let mut b = [buffers[0]; 5];
            for (x, &id) in b.iter_mut().zip(&buffers) {
                *x = ids.get(id)?;
            }
            let ix = match index {
                Some((id, bound)) => Some((ids.get(id)?, bound)),
                None => None,
            };
            engine.attention_partials(b, &items, ix, dims, layout, rows, scale)
        },
    )
}

/// A row gather on the device, without waiting.
pub(crate) fn gather_rows(
    device: TtDevice,
    sources: Vec<BufferId>,
    rows: Vec<(usize, usize)>,
    cols: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "gather_rows",
        device,
        [rows.len(), cols],
        || "row gather".into(),
        move |engine, ids| {
            let sources = sources
                .iter()
                .map(|&s| ids.get(s))
                .collect::<Result<Vec<_>, _>>()?;
            engine.gather_rows(&sources, &rows, cols)
        },
    )
}

/// Each row's elements at its resident indices (`[rows, k]`) on the device, without waiting:
/// `[rows, k]`.
pub(crate) fn pick_columns(
    device: TtDevice,
    input: BufferId,
    indices: BufferId,
) -> (BufferId, [usize; 2]) {
    let dims = dims_of(indices);
    submit(
        "pick_columns",
        device,
        dims,
        || "a pick of columns a row".into(),
        move |engine, ids| engine.pick_columns(ids.get(input)?, ids.get(indices)?),
    )
}

/// Rows added at resident indices on the device, in order, without waiting: `t`'s shape.
pub(crate) fn select_add_rows(
    device: TtDevice,
    t: BufferId,
    indices: BufferId,
    value: BufferId,
) -> (BufferId, [usize; 2]) {
    submit(
        "select_add_rows",
        device,
        dims_of(t),
        || "rows added at resident indices".into(),
        move |engine, ids| engine.select_add_rows(ids.get(t)?, ids.get(indices)?, ids.get(value)?),
    )
}

/// Rows added by index on the device, without waiting: `t`'s shape.
pub(crate) fn rows_add(
    device: TtDevice,
    t: BufferId,
    indices: Vec<usize>,
    value: BufferId,
) -> (BufferId, [usize; 2]) {
    submit(
        "rows_add",
        device,
        dims_of(t),
        || "rows added by index".into(),
        move |engine, ids| engine.rows_add(ids.get(t)?, &indices, ids.get(value)?),
    )
}

/// A copy of `t` with rows of `value` written over it (`Engine::assign_rows`),
/// without waiting: `dims` is `t`'s.
pub(crate) fn assign_rows(
    device: TtDevice,
    t: BufferId,
    value: BufferId,
    rows: Vec<(usize, usize)>,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "assign_rows",
        device,
        dims,
        || "rows written over a copy".into(),
        move |engine, ids| engine.assign_rows(ids.get(t)?, ids.get(value)?, &rows),
    )
}

/// A copy of `table` with `values`' row `i` at its row `indices[i]`
/// (`Engine::scatter_rows`), the indices a resident I32 buffer, `[1, n]` or
/// (`column`) `[n, 1]`, without waiting: `dims` is `table`'s.
pub(crate) fn scatter_rows(
    device: TtDevice,
    table: BufferId,
    indices: BufferId,
    values: BufferId,
    column: bool,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "scatter_rows",
        device,
        dims,
        || "checked resident row scatter".into(),
        move |engine, ids| {
            engine.scatter_rows(ids.get(table)?, ids.get(indices)?, ids.get(values)?, column)
        },
    )
}

/// A block copy on the device, without waiting.
pub(crate) fn copy_blocks(
    device: TtDevice,
    a: BufferId,
    moves: Vec<BlockMove>,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "copy_blocks",
        device,
        dims,
        || "block copy".into(),
        move |engine, ids| engine.copy_blocks(ids.get(a)?, &moves, dims),
    )
}

pub(crate) fn repack(
    device: TtDevice,
    a: BufferId,
    sources: Vec<[usize; 2]>,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "repack",
        device,
        dims,
        || "native repack".into(),
        move |engine, ids| engine.repack(ids.get(a)?, &sources, dims),
    )
}

pub(crate) fn zeros(
    device: TtDevice,
    dims: [usize; 2],
    elem: Elem,
    bf16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "zeros",
        device,
        dims,
        || "native initialization".into(),
        move |engine, _| engine.zeros_dram(dims, elem, bf16),
    )
}

pub(crate) fn gather_indexed(
    device: TtDevice,
    input: BufferId,
    indices: BufferId,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "gather_indexed",
        device,
        dims,
        || "checked resident indices".into(),
        move |engine, ids| engine.gather_indexed(ids.get(input)?, ids.get(indices)?),
    )
}

/// `table`'s rows chosen by `indices` (a resident `[1, n]` I32 buffer), `block` of them an index:
/// the result is `dims`, `[n block, table columns]`.
pub(crate) fn select_rows(
    device: TtDevice,
    table: BufferId,
    indices: BufferId,
    block: usize,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "select_rows",
        device,
        dims,
        || "checked resident row select".into(),
        move |engine, ids| engine.select_rows(ids.get(table)?, ids.get(indices)?, block),
    )
}

/// `table`'s rows for each tap of `indices` (a resident `[taps, n]` I32
/// buffer), side by side: `dims` is `[n, tt_kernels::index::select_taps_cols(..)]`.
pub(crate) fn select_taps(
    device: TtDevice,
    table: BufferId,
    indices: BufferId,
    zero_row: bool,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "select_taps",
        device,
        dims,
        || "checked resident tap select".into(),
        move |engine, ids| engine.select_taps(ids.get(table)?, ids.get(indices)?, zero_row),
    )
}

/// A `[1, n]` 32-bit row folded into `dims` on the card, the tail `fill`'s bits
/// (`Session::fold_row`): a new buffer, named before the job runs.
pub(crate) fn fold_row(
    device: TtDevice,
    a: BufferId,
    dims: [usize; 2],
    fill: u32,
) -> (BufferId, [usize; 2]) {
    submit(
        "fold_row",
        device,
        dims,
        || "a resident row".into(),
        move |engine, ids| engine.fold_row(ids.get(a)?, dims, fill),
    )
}

/// `a` (`[rows, k]`, 32-bit) laid out as a column-block operand on the card
/// (`Session::spread_cols`): a new buffer of `dims` (`[ceil(rows / 32) k 32, 32]`), named
/// before the job runs.
pub(crate) fn spread_cols(
    device: TtDevice,
    a: BufferId,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "spread_cols",
        device,
        dims,
        || "a column spread".into(),
        move |engine, ids| engine.spread_cols(ids.get(a)?),
    )
}

/// [`chain_op`] where `b` or `c` is a column-block operand of `spread`'s tiles a block
/// (`Session::eltwise3_spread`), without waiting: the result is `dims`, `a`'s matrix.
pub(crate) fn eltwise_spread(
    device: TtDevice,
    op: tt_kernels::tensor::Eltwise,
    a: BufferId,
    b: Option<BufferId>,
    c: Option<BufferId>,
    spread: [usize; 2],
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "eltwise",
        device,
        dims,
        move || format!("element-wise {:#x} over column blocks", op.kind),
        move |engine, ids| {
            let b = b.map(|b| ids.get(b)).transpose()?;
            let c = c.map(|c| ids.get(c)).transpose()?;
            engine.eltwise_spread(op, ids.get(a)?, b, c, spread)
        },
    )
}

/// One row's runs of `a` as the rows of a new buffer on the card (`Session::split_row`), without
/// waiting: a head split, spread over the source tiles.
pub(crate) fn split_row(
    device: TtDevice,
    a: BufferId,
    s: tt_kernels::tensor::RowSplit,
) -> (BufferId, [usize; 2]) {
    submit(
        "split_row",
        device,
        [s.rows, s.w],
        || "split row".into(),
        move |engine, ids| engine.split_row(ids.get(a)?, s),
    )
}

/// `[rows, cols]` of the one-tile-row buffer `a` from column `first_col` as a view to be read
/// (`DramTensor::read_view`), without waiting: no job.
pub(crate) fn read_view(
    device: TtDevice,
    a: BufferId,
    first_col: usize,
    rows: usize,
    cols: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "read_view",
        device,
        [rows, cols],
        move || format!("read view of columns {first_col}..{}", first_col + cols),
        move |engine, ids| engine.read_view(ids.get(a)?, first_col, rows, cols),
    )
}

pub(crate) fn repack_many(
    device: TtDevice,
    inputs: Vec<BufferId>,
    sources: Vec<(usize, [usize; 2])>,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "repack_many",
        device,
        dims,
        || "multiple resident sources".into(),
        move |engine, ids| {
            let inputs = inputs
                .iter()
                .map(|&a| ids.get(a))
                .collect::<Result<Vec<_>, _>>()?;
            engine.repack_many(&inputs, &sources, dims)
        },
    )
}

// --- Silicon ------------------------------------------------------------------

/// The silicon engine: a [`Session`] on `/dev/tenstorrent/N`.
pub struct CardEngine<S> {
    /// The card's session: owned ([`SessionBox`], [`KmdEngine`]), or one card of a two-card
    /// mesh shared by two engines served on one thread (`crate::mesh_pair`).
    pub session: S,
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    /// Per-role budget for each run; on silicon, a floor of one second applies
    /// (`tt_kernels::runtime::run`).
    pub budget: u64,
    /// Tensors kept in GDDR, if the session has it enabled.
    pub buffers: Option<DramBuffers>,
    /// How matmuls accumulate, fixed for the attachment.
    pub matmul: MatmulMode,
}

/// The silicon engine: one card's session, owned.
pub type KmdEngine = CardEngine<SessionBox<tt_kmd::Kmd>>;

/// A session a [`CardEngine`] owns.
pub struct SessionBox<T: tt_device::Transport>(pub Session<T>);

impl<T: tt_device::Transport> std::ops::Deref for SessionBox<T> {
    type Target = Session<T>;
    fn deref(&self) -> &Session<T> {
        &self.0
    }
}

impl<T: tt_device::Transport> std::ops::DerefMut for SessionBox<T> {
    fn deref_mut(&mut self) -> &mut Session<T> {
        &mut self.0
    }
}

/// What a [`CardEngine`]'s session can do beyond its card: by default nothing (an owned
/// session); one card of a mesh pair reaches the pair (`crate::mesh_pair`).
pub trait SessionSlot {
    /// The two-card mesh this session is one card of, if any.
    fn mesh_pair(&mut self) -> Option<&mut dyn crate::mesh_pair::PairOps> {
        None
    }
    /// Whether what the session is part of still works ([`Engine::usable`]).
    fn usable(&mut self) -> Result<(), TtError> {
        Ok(())
    }
}

impl<T: tt_device::Transport> SessionSlot for SessionBox<T> {}

impl<S> CardEngine<S> {
    /// Consuming builder for a factory, before Serve attaches this engine.
    pub fn with_elementwise_mode(mut self, mode: ElementwiseMode) -> Result<Self, TtError> {
        if let Some(buffers) = self.buffers.take() {
            self.buffers = Some(buffers.with_elementwise_mode(mode));
        } else if mode != ElementwiseMode::Sfpu {
            return Err(TtError::unsupported(
                "matrix elementwise requires resident storage",
            ));
        }
        Ok(self)
    }
}

impl<S, T> Engine for CardEngine<S>
where
    T: tt_device::Transport,
    S: std::ops::DerefMut<Target = Session<T>> + SessionSlot,
{
    fn claim_thread(&mut self) {
        self.session.claim_thread();
    }
    fn mesh_pair(&mut self) -> Option<&mut dyn crate::mesh_pair::PairOps> {
        self.session.mesh_pair()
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
    fn matmul_dram_bf16(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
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
            Elem::BF16,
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
    ) -> Result<(), TtError> {
        let bufs = self.buffers.as_mut().ok_or_else(unsupported)?;
        bufs.scatter_rows_into(&mut *self.session, table, indices, values, column)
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

/// Buffers whose contents something other than the op that made them has
/// written ([`copy_into`], a trace's replays of its inputs): a value derived
/// from one and cached ([`derived`](crate::tensor::TtTensor::derived)) could
/// be stale, so none is kept for them.
static WRITTEN: Mutex<Option<std::collections::HashSet<BufferId>>> = Mutex::new(None);

/// Rows `(buffer, first, rows)` that go together ([`crate::rows_to_host`]).
pub type RowGroup = Vec<(BufferId, usize, usize)>;

/// `groups` with their buffers as the engine names them.
pub(crate) fn resolved(ids: &Ids, groups: &[RowGroup]) -> Result<Vec<RowGroup>, TtError> {
    let one = |&(id, at, rows): &(BufferId, usize, usize)| Ok((ids.get(id)?, at, rows));
    let of = groups.iter().map(|g| g.iter().map(one).collect());
    of.collect()
}

/// Record that `id`'s contents change after it is made.
pub(crate) fn written_in_place(id: BufferId) {
    locked(&WRITTEN)
        .get_or_insert_with(Default::default)
        .insert(id);
}

/// Has `id` been written after it was made ([`written_in_place`])?
pub(crate) fn is_written_in_place(id: BufferId) -> bool {
    locked(&WRITTEN).as_ref().is_some_and(|w| w.contains(&id))
}

/// Buffers an open capture owns as its state and may write in place
/// (`trace::Donation`), each with its [`write_generation`] when donated. Empty outside a
/// capture with state, so [`donated_since`] is then one atomic load.
static DONATED: Mutex<Option<HashMap<BufferId, u64>>> = Mutex::new(None);
static DONATED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// How many times a capture has written each buffer in place ([`scatter_rows_into`]).
static GENERATIONS: Mutex<Option<HashMap<BufferId, u64>>> = Mutex::new(None);

/// Give `id` to the open capture as state it may write in place. Anything derived from it
/// and kept is dropped ([`written_in_place`]): the capture changes its contents.
pub(crate) fn donate(id: BufferId) {
    written_in_place(id);
    let generation = write_generation(id);
    let mut d = locked(&DONATED);
    if d.get_or_insert_with(Default::default)
        .insert(id, generation)
        .is_none()
    {
        DONATED_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// End `id`'s donation ([`donate`]).
pub(crate) fn undonate(id: BufferId) {
    let mut d = locked(&DONATED);
    if d.as_mut().is_some_and(|d| d.remove(&id).is_some()) {
        DONATED_COUNT.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// `id`'s generation when the open capture was given it, if it was ([`donate`]).
pub(crate) fn donated_since(id: BufferId) -> Option<u64> {
    if DONATED_COUNT.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        return None;
    }
    locked(&DONATED).as_ref().and_then(|d| d.get(&id).copied())
}

/// How many times a capture has written `id` in place.
pub(crate) fn write_generation(id: BufferId) -> u64 {
    locked(&GENERATIONS)
        .as_ref()
        .and_then(|g| g.get(&id).copied())
        .unwrap_or(0)
}

/// `table` with `values`' row `i` written at its row `indices[i]` (an `[n, 1]` I32 column), in
/// place (`Session::scatter_rows_into`), by the owner of a traced set's state outside any capture
/// (`trace::SharedStateTraces::write_state_block`, a block of rows that is not whole tile rows).
/// The state's handles stay valid, as after [`copy_into`]: no write generation is bumped, and
/// what the host kept from `table` is dropped ([`written_in_place`]).
pub(crate) fn write_state_rows(
    device: TtDevice,
    table: BufferId,
    indices: BufferId,
    values: BlockArg,
) -> Result<(), TtError> {
    written_in_place(table);
    run(device, move |engine, ids| {
        ids.healthy()?;
        let values = BlockArg {
            id: ids.get(values.id)?,
            ..values
        };
        engine.scatter_rows_into(ids.get(table)?, ids.get(indices)?, values, true)
    })
}

/// `table` with `values`' row `i` written at its row `indices[i]`, in place
/// (`Session::scatter_rows_into`), for a buffer the open capture owns as its state
/// ([`donate`]). Returns the generation of `table`'s contents after the write: handles made
/// before it are refused from then on ([`crate::tensor::DramRef::current`]).
/// [`Engine::place_split`] for buffer `id`, waited for.
pub(crate) fn place_split(
    device: TtDevice,
    id: BufferId,
    dim: usize,
    segments: Vec<(usize, usize)>,
) -> Result<(), TtError> {
    try_run(device, move |engine, ids| {
        ids.healthy()?;
        engine.place_split(ids.get(id)?, dim, &segments)
    })?
}

/// [`Engine::place_experts`] for buffer `id`, waited for.
pub(crate) fn place_experts(
    device: TtDevice,
    id: BufferId,
    dim: usize,
    experts: usize,
) -> Result<(), TtError> {
    try_run(device, move |engine, ids| {
        ids.healthy()?;
        engine.place_experts(ids.get(id)?, dim, experts)
    })?
}

/// [`Engine::place_heads`] for buffer `id`, waited for.
pub(crate) fn place_heads(device: TtDevice, id: BufferId, unit: usize) -> Result<(), TtError> {
    try_run(device, move |engine, ids| {
        ids.healthy()?;
        engine.place_heads(ids.get(id)?, unit)
    })?
}

pub(crate) fn scatter_rows_into(
    device: TtDevice,
    table: BufferId,
    indices: BufferId,
    values: BlockArg,
    column: bool,
) -> Result<u64, TtError> {
    // `None` for the column flag: the values' rows are one row's segments.
    write_rows_in_place(device, table, indices, values, Some(column))
}

/// [`Engine::scatter_row_segments_into`] into `table`, a state of the open capture, in place, as
/// [`scatter_rows_into`] writes one: the write's generation of `table`.
pub(crate) fn scatter_row_segments_into(
    device: TtDevice,
    table: BufferId,
    indices: BufferId,
    values: BlockArg,
) -> Result<u64, TtError> {
    write_rows_in_place(device, table, indices, values, None)
}

fn write_rows_in_place(
    device: TtDevice,
    table: BufferId,
    indices: BufferId,
    values: BlockArg,
    column: Option<bool>,
) -> Result<u64, TtError> {
    if donated_since(table).is_none() {
        return Err(TtError::Device(format!(
            "buffer {table} is not state of the open capture: it is not written in place"
        )));
    }
    run(device, move |engine, ids| {
        // An op that failed inside this capture has the capture refused at its end, keeping
        // nothing; a refusal for scattered programs is taken again
        // (`TracedInference::capture_pass_packed`). The write is skipped: failing here failed
        // the step's own op, a panic past that refusal (Inkling's toy, run `1795988740`). So is
        // any failure already recorded (a mesh exchange refused before either card's capture
        // failed: 128-row chunks, run `1797427479`), which every later wait reports, the
        // capture's end among them; failing here panicked burn-fusion's stream.
        if engine.capture_failed() || ids.healthy().is_err() {
            return Ok(());
        }
        let values = BlockArg {
            id: ids.get(values.id)?,
            ..values
        };
        let (table, indices) = (ids.get(table)?, ids.get(indices)?);
        match column {
            Some(column) => engine.scatter_rows_into(table, indices, values, column),
            None => engine.scatter_row_segments_into(table, indices, values),
        }
    })?;
    Ok(next_generation(table))
}

/// [`Engine::write_blocks`] into `[cache, positions, values]`'s cache, a state of the open capture,
/// in place, as [`scatter_rows_into`] writes one: the write's generation of the cache.
pub(crate) fn write_blocks_into(
    device: TtDevice,
    buffers: [BufferId; 3],
    heads: Vec<[usize; 2]>,
    d: usize,
) -> Result<u64, TtError> {
    let cache = buffers[0];
    if donated_since(cache).is_none() {
        return Err(TtError::Device(format!(
            "buffer {cache} is not state of the open capture: it is not written in place"
        )));
    }
    run(device, move |engine, ids| {
        // As `write_rows_in_place`: a failed capture is refused at its end, the write skipped.
        if engine.capture_failed() || ids.healthy().is_err() {
            return Ok(());
        }
        let mut b = buffers;
        for x in &mut b {
            *x = ids.get(*x)?;
        }
        engine.write_blocks(b, &heads, d, true).map(|_| ())
    })?;
    Ok(next_generation(cache))
}

/// `table`'s write generation after one more write in place.
fn next_generation(table: BufferId) -> u64 {
    let mut g = locked(&GENERATIONS);
    let n = g
        .get_or_insert_with(Default::default)
        .entry(table)
        .or_insert(0);
    *n += 1;
    *n
}

/// [`Engine::write_row_runs`] into `table`, a state of the open capture ([`donate`]), in place:
/// a short convolution's state advanced by the step, its window's rows over its own. Returns
/// the write's generation of `table`, as [`scatter_rows_into`] does. An engine's refusal (a
/// state placed in parts on two cards) is returned before anything runs.
pub(crate) fn write_row_runs_into(
    device: TtDevice,
    table: BufferId,
    src: BufferId,
    runs: Vec<(usize, usize, usize)>,
) -> Result<u64, TtError> {
    if donated_since(table).is_none() {
        return Err(TtError::Device(format!(
            "buffer {table} is not state of the open capture: it is not written in place"
        )));
    }
    run(device, move |engine, ids| {
        // As `write_rows_in_place`: a failed capture is refused at its end, the write skipped.
        if engine.capture_failed() || ids.healthy().is_err() {
            return Ok(());
        }
        engine.write_row_runs(ids.get(table)?, ids.get(src)?, &runs)
    })?;
    Ok(next_generation(table))
}

pub fn copy_into(device: TtDevice, src: BufferId, dst: BufferId) -> Result<(), TtError> {
    written_in_place(dst);
    run(device, move |engine, ids| {
        ids.healthy()?;
        engine.copy_into(ids.get(src)?, ids.get(dst)?)
    })
}

/// [`copy_into`] of each `(source, destination)` in one op ([`Engine::copy_all_into`]).
pub(crate) fn copy_all_into(
    device: TtDevice,
    pairs: Vec<(BufferId, BufferId)>,
) -> Result<(), TtError> {
    for &(_, dst) in &pairs {
        written_in_place(dst);
    }
    run(device, move |engine, ids| {
        ids.healthy()?;
        let pairs = pairs.iter().map(|&(s, d)| Ok((ids.get(s)?, ids.get(d)?)));
        engine.copy_all_into(&pairs.collect::<Result<Vec<_>, TtError>>()?)
    })
}

/// [`run_generic_trace`] with the replay stamped ([`Engine::profile_generic_trace`]).
pub(crate) fn profile_generic_trace(
    device: TtDevice,
    trace: u64,
    inputs: Vec<(BufferId, InputPayload)>,
    outputs: Vec<(BufferId, OutputKind)>,
) -> Result<(GenericTraceRun, tt_kernels::profile::DeviceProfile), TtError> {
    run(device, move |engine, ids| {
        ids.healthy()?;
        let inputs = inputs
            .into_iter()
            .map(|(buf, p)| ids.get(buf).map(|b| (b, p)))
            .collect::<Result<Vec<_>, TtError>>()?;
        let outputs = outputs
            .into_iter()
            .map(|(buf, k)| ids.get(buf).map(|b| (b, k)))
            .collect::<Result<Vec<_>, TtError>>()?;
        engine.profile_generic_trace(trace, &inputs, &outputs)
    })
}

pub fn run_generic_trace(
    device: TtDevice,
    trace: u64,
    inputs: Vec<(BufferId, InputPayload)>,
    outputs: Vec<(BufferId, OutputKind)>,
) -> Result<GenericTraceRun, TtError> {
    run(device, move |engine, ids| {
        ids.healthy()?;
        let mapped_inputs: Result<Vec<(BufferId, InputPayload)>, TtError> = inputs
            .into_iter()
            .map(|(buf, p)| ids.get(buf).map(|b| (b, p)))
            .collect();
        let mapped_outputs: Result<Vec<(BufferId, OutputKind)>, TtError> = outputs
            .into_iter()
            .map(|(buf, k)| ids.get(buf).map(|b| (b, k)))
            .collect();
        engine.run_generic_trace(trace, &mapped_inputs?, &mapped_outputs?)
    })
}

/// The spread of an eager op on a multi-tile session unless `TT_SPREAD` says otherwise: on
/// every tile, ResNet-18 146 ms against 232 at `all` and ViT-Tiny 116 against 223
/// (2026-10-27), and the `tt-mnist` transformer's training 9.4 against 12.4 ms a step
/// (2026-11-09; `docs/learnings/performance-log.md`, "Training on every tile").
pub(crate) const EAGER_SPREAD: tt_kernels::session::Spread =
    tt_kernels::session::Spread::Work { share: 64, min: 4 };

/// `TT_SPREAD`'s value (`Session::set_spread`): `all`, a positive tile count, or
/// `work:<share>[:<min>]` with positive numbers. `None` for anything else.
fn parse_spread(v: &str) -> Option<tt_kernels::session::Spread> {
    use tt_kernels::session::Spread;
    let positive = |s: &str| s.parse().ok().filter(|&n: &usize| n > 0);
    match v.trim() {
        "all" => Some(Spread::All),
        s => match s.strip_prefix("work:") {
            Some(rest) => match rest.split_once(':') {
                Some((share, min)) => positive(share)
                    .zip(positive(min))
                    .map(|(share, min)| Spread::Work { share, min }),
                None => positive(rest).map(|share| Spread::Work { share, min: 1 }),
            },
            None => positive(s).map(Spread::Fixed),
        },
    }
}

/// Settings of the executors that were removed: refused with what replaces
/// them rather than ignored, so a script that still sets one learns why it no
/// longer does anything. `get` reads a variable, as `std::env::var` does.
fn refuse_retired_settings(get: impl Fn(&str) -> Option<String>) -> Result<(), TtError> {
    if let Some(value) = get("TT_EXACT") {
        return Err(TtError::Device(format!("TT_EXACT={value}: retired with the Flex cutover; native numerical bounds apply; unset it")));
    }
    for variable in ["TT_EXECUTION", "TT_SCATTER"] {
        if let Some(value) = get(variable) {
            return Err(TtError::Device(format!(
                "{variable}={value}: retired; GDDR compute always uses B-reader/NC-writer ownership; unset it (TT_PIPELINE=0 disables overlap without changing ownership)"
            )));
        }
    }
    Ok(())
}

/// A factory that opens `/dev/tenstorrent/{device.chip}` as a [`Session`] computing on
/// `tile` through `route` at `fidelity`, with an immutable arithmetic selection.
/// A card's session as every engine on silicon runs it: the environment's settings applied
/// (`TT_PIPELINE`, `TT_SPREAD`, `TT_HOST_DMA`, `TT_TILIZE`; retired ones refused by name).
pub(crate) fn configure_session<T: tt_device::Transport>(
    session: &mut Session<T>,
) -> Result<(), TtError> {
    // `TT_ELTWISE` once chose between the SFPU and the data mover's FP32
    // unit; the mover does no arithmetic now. Refused rather than ignored,
    // so a script that still sets it learns why it no longer does anything.
    if let Ok(v) = std::env::var("TT_ELTWISE") {
        return Err(TtError::Device(format!(
            "TT_ELTWISE={v}: element-wise ops always run on the SFPU now; unset it"
        )));
    }
    // `TT_PIPELINE=0`: matmuls, element-wise ops and reductions run their
    // blocks and runs one after another rather than overlapping one's
    // moves with the next one's compute (`Session::set_pipeline`); the
    // bits are the same either way.
    match std::env::var("TT_PIPELINE").as_deref() {
        Err(_) | Ok("1") => {}
        Ok("0") => session.set_pipeline(false),
        Ok(v) => return Err(TtError::Device(format!("TT_PIPELINE={v}: expected 0 or 1"))),
    }
    // How many of the session's tiles each op runs on (`Session::set_spread`). By default
    // an eager op one tile for each 64 of its work, at least 4 ([`EAGER_SPREAD`]), and a
    // captured op every tile (`Session::set_capture_spread`): a fresh op pays the host for
    // each tile it runs on, a replayed one does not. `TT_SPREAD` sets both: `all`, a count,
    // or `work:<share>[:<min>]` (`min` 1 if not given). The bits are the same.
    session.set_spread(EAGER_SPREAD);
    session.set_capture_spread(Some(tt_kernels::session::Spread::All));
    if let Ok(v) = std::env::var("TT_SPREAD") {
        match parse_spread(&v) {
            Some(spread) => {
                session.set_spread(spread);
                session.set_capture_spread(None);
            }
            None => {
                return Err(TtError::Device(format!(
                    "TT_SPREAD={v}: expected `all`, a tile count, or `work:<share>[:<min>]`"
                )))
            }
        }
    }
    // `TT_HOST_DMA=0`: tensors cross PCIe by the host's own stores and
    // loads through a BAR, not the card's DMA through pinned host memory
    // (`Session::set_host_dma`).
    match std::env::var("TT_HOST_DMA").as_deref() {
        Err(_) | Ok("1") => {}
        Ok("0") => session.set_host_dma(false),
        Ok(v) => return Err(TtError::Device(format!("TT_HOST_DMA={v}: expected 0 or 1"))),
    }
    // `TT_TILIZE=card`: tensors take the tile layout on the card's movers
    // rather than the host's cores (`Session::set_tilize`); `host`, the
    // default, is faster on every size card 0 measured.
    match std::env::var("TT_TILIZE").as_deref() {
        Err(_) | Ok("host") => {}
        Ok("card") => session.set_tilize(tt_kernels::session::Tilize::Card),
        Ok(v) => {
            return Err(TtError::Device(format!(
                "TT_TILIZE={v}: expected host or card"
            )))
        }
    }
    refuse_retired_settings(|variable| std::env::var(variable).ok())?;
    Ok(())
}

/// One card's engine ([`Topology::Single`](crate::Topology::Single)), its session opened by
/// `opener` (the kernel driver's, [`crate::opener::KmdOpener`], unless a development crate
/// supplies another).
pub(crate) fn card_engine_with_elementwise<O: crate::opener::CardOpener>(
    opener: O,
    device: TtDevice,
    tile: TileChoice,
    route: SrcRoute,
    fidelity: Fidelity,
    elementwise: ElementwiseMode,
    matmul: MatmulMode,
) -> impl FnOnce(Serve) -> Result<(), TtError> + Send + 'static {
    move |serve| {
        let mut session = opener
            .open(device.chip, tile)
            .map_err(|e| crate::error::open_error(device.chip, e))?;
        // Tensors live in GDDR (Phase 9). Bit-identical to the host-staged path
        // (`step18_dram_matmul`), so on by default.
        session
            .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .map_err(TtError::from)?;
        configure_session(&mut session)?;
        // `TT_PROFILE=<path>`: a device-side profile of everything this
        // attachment runs, written as Chrome trace JSON when it detaches
        // (`tt_kernels::profile`). `{chip}` in the path becomes the card.
        //
        // `TT_PROFILE=<dir>`: the profile mode (`crate::profile`): every op's device time,
        // eager and traced, by Burn op, written to `<dir>/chip<N>/` when it detaches.
        // `TT_PROFILE_DETAIL=full` times data entries one by one.
        let profile_to = std::env::var("TT_PROFILE")
            .ok()
            .map(|p| p.replace("{chip}", &device.chip.to_string()));
        let (raw_profile, profile_dir) = match profile_to {
            Some(p) if p.ends_with(".json") => (Some(p), None),
            Some(p) => (None, Some(std::path::PathBuf::from(p))),
            None => (None, None),
        };
        if raw_profile.is_some() {
            session
                .profile_start()
                .map_err(|e| TtError::Device(format!("TT_PROFILE: {e}")))?;
        }
        let mut engine = CardEngine {
            session: SessionBox(session),
            route,
            fidelity,
            budget: 400_000,
            buffers: Some(DramBuffers::default()),
            matmul,
        }
        .with_elementwise_mode(elementwise)?;
        if profile_dir.is_some() {
            engine
                .profile_mode(Some(crate::profile::options_from_env()))
                .map_err(|e| TtError::Device(format!("TT_PROFILE: {e}")))?;
        }
        let served = std::time::Instant::now();
        serve.serve(&mut engine);
        // `TT_HOST_TIMES=1`: where the server thread's time went queueing ops
        // (`Session::host_times`), against the whole attachment, and how many lists
        // each tile took, printed when it detaches.
        if std::env::var("TT_HOST_TIMES").as_deref() == Ok("1") {
            let total = served.elapsed();
            let h = engine.session.host_times();
            eprintln!(
                "burn-tt: host times, {} ops queued in {:.1} ms attached",
                h.ops,
                total.as_secs_f64() * 1e3
            );
            for (stage, t) in h.stages.iter().filter(|(_, t)| t.count > 0) {
                eprintln!(
                    "  {:<10} {:>9.1} ms  x{:<8} reads {:<8} writes {}",
                    format!("{stage:?}"),
                    t.time.as_secs_f64() * 1e3,
                    t.count,
                    t.traffic.read_calls,
                    t.traffic.write_calls
                );
            }
            let lists = engine.session.lists_per_tile();
            let used = lists.iter().filter(|&&l| l > 0).count();
            eprintln!(
                "  lists     {} on {used} of {} tiles; most on one tile {}",
                lists.iter().sum::<u64>(),
                lists.len(),
                lists.iter().max().copied().unwrap_or(0)
            );
        }
        if let Some(dir) = profile_dir {
            let dir = dir.join(format!("chip{}", device.chip));
            match engine.profile_mode(None) {
                Ok(Some(profile)) => match profile.write(&dir) {
                    Ok(()) => eprintln!("burn-tt: profile written to {}", dir.display()),
                    Err(e) => eprintln!("burn-tt: TT_PROFILE: {e}"),
                },
                Ok(None) => {}
                Err(e) => eprintln!("burn-tt: TT_PROFILE: {e}"),
            }
        }
        if let Some(path) = raw_profile {
            let written = engine
                .session
                .profile_stop()
                .map_err(|e| e.to_string())
                .and_then(|p| p.to_chrome_trace().map_err(|e| e.to_string()))
                .and_then(|json| std::fs::write(&path, json).map_err(|e| e.to_string()));
            match written {
                Ok(()) => eprintln!("burn-tt: device profile written to {path}"),
                Err(e) => eprintln!("burn-tt: TT_PROFILE: {e}"),
            }
        }
        Ok(())
    }
}

// --- Several chips --------------------------------------------------------------

/// An engine over a [`Fabric`](tt_kernels::shard::Fabric): every matmul split
/// along `N` across the fabric's chips, bit-identical to the single-chip
/// product. Attached as *one* Burn device -- the chips are how it computes, not
/// something Burn sees.
pub struct MeshEngine<T: tt_device::Transport> {
    pub fabric: tt_kernels::shard::Fabric<T>,
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    pub budget: u64,
    buffers: DramBuffers,
    /// The math mode every chip's session runs in ([`Engine::set_math_mode`]).
    mode: tt_kernels::sfpu::approx::MathMode,
}

impl<T: tt_device::Transport> MeshEngine<T> {
    /// A product with a BF16 operand: the fabric moves F32 tiles, so both are widened first.
    fn matmul_bf16_widened(
        &mut self,
        a: BufferId,
        b: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // The existing Ethernet fabric transports F32 physical tiles. Widen
        // on the root chip, compute BF16 Src products across the mesh, and
        // let the Burn boundary narrow the joined F32 output once.
        let mut temporary = Vec::new();
        let result = (|| {
            let (a, _) = self.cast_float(a, false)?;
            temporary.push(a);
            let (b, _) = self.cast_float(b, false)?;
            temporary.push(b);
            let a = self.buffers.get(a)?.clone();
            let b = self.buffers.get(b)?.clone();
            let out = self
                .fabric
                .matmul_resident(
                    &a,
                    false,
                    &b,
                    false,
                    SrcRoute::Bf16FromFp32,
                    self.fidelity,
                    self.budget,
                )
                .map_err(TtError::from)?;
            Ok(self.buffers.insert(out))
        })();
        for id in temporary {
            self.buffers.free(self.fabric.chips[0].session(), id);
        }
        result
    }

    /// Exact matmul would run unpartitioned on chip 0 here: refused by name.
    pub fn with_matmul_mode(self, mode: MatmulMode) -> Result<Self, TtError> {
        if mode != MatmulMode::Fast {
            return Err(TtError::unsupported(
                "exact matmul mode is unsupported on mesh engines",
            ));
        }
        Ok(self)
    }

    pub fn with_elementwise_mode(self, mode: ElementwiseMode) -> Result<Self, TtError> {
        if mode != ElementwiseMode::Sfpu {
            return Err(TtError::unsupported(
                "matrix elementwise mode is unsupported on mesh engines",
            ));
        }
        Ok(self)
    }

    pub fn new(
        mut fabric: tt_kernels::shard::Fabric<T>,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<Self, TtError> {
        fabric
            .enable_resident(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .map_err(TtError::from)?;
        let mode = fabric.chips[0].session().math_mode();
        Ok(Self {
            fabric,
            route,
            fidelity,
            budget,
            buffers: DramBuffers::default(),
            mode,
        })
    }
}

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
    ) -> Result<(), TtError> {
        let bufs = &mut self.buffers;
        bufs.scatter_rows_into(
            self.fabric.chips[0].session(),
            table,
            indices,
            values,
            column,
        )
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

/// A factory for [`attach`] that opens every card in `cards` (the first is chip
/// 0, the host's way in and out), computes on `compute` and relays through
/// `relay` on each, finds the cabled links between them from the chips
/// (`tt_kernels::link::discover`), and serves a [`MeshEngine`].
pub(crate) fn kmd_mesh_engine(
    cards: Vec<u16>,
    compute: (u8, u8),
    relay: (u8, u8),
    route: SrcRoute,
    fidelity: Fidelity,
) -> impl FnOnce(Serve) -> Result<(), TtError> + Send + 'static {
    use tt_device::tlb::WindowKind;
    use tt_kernels::shard::{Chip, Fabric};
    move |serve| {
        refuse_retired_settings(|variable| std::env::var(variable).ok())?;
        let mut chips = Vec::new();
        for &card in &cards {
            let s = Session::open_card(
                card,
                tt_firmware_images::ROLES,
                TileChoice::Exactly(compute.0, compute.1),
            )
            .map_err(|e| crate::error::open_error(card, e))?;
            if !s.grid().contains(relay.0, relay.1) {
                return Err(TtError::Device(format!(
                    "relay tile {relay:?} is fused off on card {card}"
                )));
            }
            let tile = s.tile();
            let relay = tt_isa::noc::NocCoord::new(relay.0, relay.1).expect("a Tensix coordinate");
            chips.push(Chip::new(s.into_device(), tile, relay).map_err(TtError::from)?);
        }
        let mut links = Vec::new();
        for p in 0..chips.len() {
            for q in p + 1..chips.len() {
                let (l, r) = chips.split_at_mut(q);
                let (a, b) = (l[p].device(), r[0].device());
                let wa = a.alloc_window(WindowKind::TwoMib).map_err(TtError::from)?;
                let wb = b.alloc_window(WindowKind::TwoMib).map_err(TtError::from)?;
                let (ga, gb) = (
                    a.ethernet_grid(&wa).map_err(TtError::from)?,
                    b.ethernet_grid(&wb).map_err(TtError::from)?,
                );
                let found =
                    tt_kernels::link::discover(a, &wa, &ga, b, &wb, &gb).map_err(TtError::from)?;
                if let Some(link) = found.first() {
                    links.push((p, q, *link));
                }
            }
        }
        let fabric = Fabric::new(
            chips,
            &links,
            tt_firmware_images::ROLES,
            tt_firmware_images::ETH_E1,
        )
        .map_err(TtError::from)?;
        let mut engine = MeshEngine::new(fabric, route, fidelity, 400_000)?;
        serve.serve(&mut engine);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::refuse_retired_settings;

    /// A refused capture's failures are forgotten back to what the attachment had before it,
    /// not further: an earlier failure stays.
    #[test]
    fn a_refused_capture_s_failures_are_forgotten_and_no_earlier_one() {
        use super::*;
        let fail = |what: &str| Arc::new(TtError::Device(what.into()));
        let mut ids = Ids::default();
        let before = ids.first_failure();
        ids.failed = Some(fail("argmax refused"));
        assert!(ids.healthy().is_err());
        ids.forget_failures_since(before);
        assert!(ids.healthy().is_ok());

        ids.failed = Some(fail("an earlier op"));
        let before = ids.first_failure();
        ids.forget_failures_since(before);
        let Err(TtError::EarlierFailure(why)) = ids.healthy() else {
            panic!("the earlier failure was forgotten");
        };
        assert_eq!(why.to_string(), "an earlier op");
    }

    #[test]
    fn arithmetic_mode_is_an_attachment_snapshot_without_per_op_server_queries() {
        use super::*;
        struct Mock {
            mode: ElementwiseMode,
            queries: Arc<AtomicU64>,
        }
        impl Engine for Mock {
            fn elementwise_mode(&self) -> ElementwiseMode {
                self.queries.fetch_add(1, Ordering::Relaxed);
                self.mode
            }
            fn matmul(
                &mut self,
                _a: &[f32],
                _b: &[f32],
                _dims: [usize; 3],
            ) -> Result<Vec<f32>, TtError> {
                Err(unsupported())
            }
        }
        let device = TtDevice::new(u16::MAX);
        let mode = ElementwiseMode::Matrix {
            precision: SrcPrecision::Tf32,
            fidelity: Fidelity::HiFi4,
        };
        for mode in [mode, ElementwiseMode::Sfpu] {
            let queries = Arc::new(AtomicU64::new(0));
            let q = queries.clone();
            let guard = attach(device, move |serve| {
                serve.serve(&mut Mock { mode, queries: q });
                Ok(())
            })
            .unwrap();
            for _ in 0..3 {
                assert_eq!(elementwise_mode(device), mode);
            }
            assert_eq!(
                queries.load(Ordering::Relaxed),
                1,
                "configuration queries must not serialize queued arithmetic"
            );
            drop(guard);
        }
    }

    /// A BF16 download, like the others, reports the attachment's first failure
    /// even though it reads a buffer that was never touched by it.
    #[test]
    fn a_bf16_download_reports_the_sticky_failure() {
        use super::*;
        struct Idle;
        impl Engine for Idle {
            fn matmul(&mut self, _: &[f32], _: &[f32], _: [usize; 3]) -> Result<Vec<f32>, TtError> {
                Err(unsupported())
            }
        }
        let device = TtDevice::new(u16::MAX - 1);
        let guard = attach(device, |serve| {
            serve.serve(&mut Idle);
            Ok(())
        })
        .unwrap();
        // An op on a buffer this attachment never made fails, asynchronously.
        let (broken, _) = cast_float(device, 999_999_999, [1, 1], true);
        let read = try_download_bf16(device, broken, 1, 1).unwrap_err();
        assert!(read.to_string().contains("outlived"), "{read}");
        // Another buffer's read is refused by the failure, not by itself.
        let (other, _) = cast_float(device, 999_999_998, [1, 1], true);
        let err = try_download_bf16(device, other, 1, 1).unwrap_err();
        assert!(matches!(err.root(), TtError::StaleTensor { .. }), "{err:?}");
        drop(guard);
    }

    #[test]
    fn tt_spread_takes_all_a_count_or_a_share_with_a_floor() {
        use tt_kernels::session::Spread;
        assert_eq!(super::parse_spread("all"), Some(Spread::All));
        assert_eq!(super::parse_spread(" 4 "), Some(Spread::Fixed(4)));
        assert_eq!(
            super::parse_spread("work:64"),
            Some(Spread::Work { share: 64, min: 1 })
        );
        assert_eq!(
            super::parse_spread("work:64:2"),
            Some(Spread::Work { share: 64, min: 2 })
        );
        for bad in [
            "",
            "0",
            "-1",
            "two",
            "work:",
            "work:0",
            "work:64:0",
            "work:64:x",
            "work:a:2",
        ] {
            assert_eq!(super::parse_spread(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn retired_executor_settings_are_refused_with_what_replaces_them() {
        for (variable, value) in [
            ("TT_EXECUTION", "legacy"),
            ("TT_EXECUTION", "streaming"),
            ("TT_SCATTER", "b"),
            ("TT_SCATTER", "nc"),
        ] {
            let error = refuse_retired_settings(|name| (name == variable).then(|| value.into()))
                .unwrap_err()
                .to_string();
            assert!(
                error.starts_with(&format!("{variable}={value}: retired")),
                "{error}"
            );
            assert!(error.contains("TT_PIPELINE=0"), "{error}");
        }
        assert!(refuse_retired_settings(|_| None).is_ok());
        let error = refuse_retired_settings(|name| (name == "TT_EXACT").then(|| "1".into()))
            .unwrap_err()
            .to_string();
        assert!(error.contains("TT_EXACT=1: retired"), "{error}");
        assert!(
            error.contains("native numerical bounds") && error.contains("unset"),
            "{error}"
        );
    }
}
