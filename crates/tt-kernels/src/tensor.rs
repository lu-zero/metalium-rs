//! Tensors that live in GDDR, and the matmul that reads and writes them there.
//!
//! Phase 9's point: a tensor is uploaded once, stays on the card, and ops read
//! and write it there, so what crosses PCIe per op is descriptors, not data.
//!
//! A [`DramTensor`] is a row-major `[rows, cols]` FP32 matrix stored as 32x32
//! tiles, one `tt_isa::dm::TILE_SLOT` each, interleaved across the chip's
//! usable channels: tile `t` of the row-major tile grid lives on channel
//! `channels[t % n]`, slot `t / n` of the tensor's region there. Spreading tiles
//! over channels is what lets later work read them in parallel; for now it also
//! means the allocator's regions stay small.
//!
//! **Padding.** A ragged tensor's edge tiles hold datums past its last row or
//! column, and the hardware computes whole tiles, so what they hold reaches
//! anything that accumulates over them. It is a property of the tensor, not an
//! assumption: [`DramTensor::pad`] says what the padding holds ([`Pad`]), every
//! op says what it needs of its inputs' and what it leaves in its output's
//! ([`OpPadding`]), and the session refills edge tiles -- only those, so the
//! cost is the perimeter, never the area -- when a need and a pad differ
//! (`docs/learnings/tt-metal-comparison.md`, G1). Upload
//! writes zeros.

use tt_isa::dm::record::TensorRef;
use tt_isa::dm::TILE_SLOT;
use tt_isa::dram::DramRange;
use tt_isa::format::TileFormat;

use crate::codec::{Reader, Writer};
use crate::lease::{Restored, WeakPlacement};

mod alloc;
mod argmax;
mod combine_dense;
mod copy;
mod dense_rows;
mod eltwise;
mod error;
mod gather;
mod host_dma;
mod host_io;
mod layout;
mod matmul_dram;
mod metadata;
mod packed_rows;
mod padding;
mod pick_normalize;
mod programs;
mod reduce;
mod repack;
mod rope;
mod row_normalize;
mod row_statistic;
mod row_twins;
mod scan;
mod select_add;
mod softmax_short;
pub mod stats;
mod sum_products;
#[cfg(test)]
mod tests;
mod top_k;
mod views;
mod work;
mod write_rows;

pub use crate::lease::Placement;
pub use alloc::DramAlloc;
pub(crate) use alloc::{FreeSnapshot, Pooled};
pub use argmax::{
    argmax_choose, argmax_fold, argmax_partial_into, argmax_partials, argmax_partials_from,
    argmax_tall, ARGMAX_FAN_IN, ARGMAX_RUN_MAX,
};
pub(crate) use combine_dense::combine_dense_jobs;
pub use combine_dense::{probe_combine_dense, CombineProbe, COMBINE_PICKS_MAX};
pub use copy::{copy, copy_all_into, copy_blocks, copy_blocks_with, copy_into, BlockMove};
pub use dense_rows::{
    dense_rows, dense_slots, probe_dense_first_row, probe_dense_misdeal, probe_dense_skew,
    rows_from_dense_jobs, rows_to_dense_dealt_jobs, rows_to_dense_jobs, tile_writers,
    DENSE_ROWS_MAX,
};
pub(crate) use eltwise::{
    bf16_result, eltwise_formats_as, output_elem, probing_tile_casts, result_elem,
};
pub use eltwise::{
    block_repeats, broadcast_of, eltwise_rows, probe_bf16_result, probe_tile_casts, reduction_rows,
    sfpu_eltwise, sfpu_eltwise_as, BlockOperand, Eltwise,
};
pub use error::{Result, TensorError};
pub use gather::{
    gather_pad_zero, gather_rows, probe_gather_pad_skip, set_gather_pad_zero, GATHER_DEAL_ROWS,
    GATHER_HOLE,
};
pub use host_dma::{
    host_bytes_upload_jobs, host_dma_jobs, host_packed_upload_jobs, host_slot_jobs,
    row_major_dma_jobs, row_major_stride, HostBytes, HOST_BYTES_PIECE, HOST_DMA_BATCH,
    TILIZE_CHUNK,
};
pub use layout::{Layout, Slots};
pub use matmul_dram::batched::{block_fits, matmul_dram_batched, Block};
pub(crate) use matmul_dram::batched::{block_ref, matmul_dram_batched_limited};
pub(crate) use matmul_dram::block_model::count_products;
pub use matmul_dram::block_model::{
    block_stream_model, blocked_paths_model, BlockStreamShape, ProductPlan, Rival, BLOCK_SIDE_MAX,
};
pub use matmul_dram::block_stream::{
    block_stream_candidates, block_stream_choice, block_stream_fits, block_stream_neighbours,
    product_question, MEASURED_BLOCKS, SHORT_MEASURED_BLOCKS, SHORT_ROWS,
};
pub use matmul_dram::choices_file::{block_cache, use_block_cache, BlockCache};
pub use matmul_dram::grouped::RowsWrite;
pub(crate) use matmul_dram::grouped::{
    dense_row_writes, grouped_bytes, matmul_grouped, FACE_ROWS_RUN,
};
pub(crate) use matmul_dram::k_blocks::{packed_a_slots, stream_chunks};
pub(crate) use matmul_dram::matmul_dram_prefetching_into;
pub(crate) use matmul_dram::measured::{
    ask, note_measured, note_measurement, note_shortlist, note_thin_shortlist, note_trials,
    note_unanswered, shortlisted, thin_shortlisted,
};
pub use matmul_dram::measured::{
    forget_measured, measured, measured_choice, measured_trials, unanswered_questions, BlockChoice,
    BlockQuestion, BlockSource, Question, Trials,
};
pub use matmul_dram::probes::{
    channel_run_gathers, channel_runs, probe_channel_runs_unpermuted, probe_column_shift,
    probe_contiguous_b, probe_contiguous_b_bytes, probe_reverse_chunks, probe_skip_a_reads,
    probe_skip_batched_a_reads, probe_skip_batched_a_rereads, probe_skip_batched_b_reads,
    probe_skip_block_gathers, probe_skip_weight_reads, probe_unnamed_slot, set_channel_runs,
};
pub(crate) use matmul_dram::probes::{
    contiguous_b_bytes, contiguous_b_reads, probe_gather, probing_channel_runs_unpermuted,
    probing_contiguous_b, probing_reverse_chunks, probing_skip_a, probing_skip_a_rereads,
    probing_skip_batched_b, probing_skip_block_gathers, probing_skip_weights, probing_unnamed_slot,
    CHANNEL_RUN_GATHERS,
};
pub(crate) use matmul_dram::reads::Reads;
pub use matmul_dram::reads::{thin_rows, BlockStream, Reuse};
pub(crate) use matmul_dram::routed::{
    matmul_routed, matmul_routed_joined, matmul_routed_rows, JoinedWork,
};
pub use matmul_dram::routed::{
    probe_joined_parts_aliased, probe_routed_rows_swapped, Routed, ROUTED_ROWS_MAX,
};
pub use matmul_dram::thin::{
    dealt_runs, probe_deal, thin_blocks, thin_measured, thin_measured_choice, thin_measured_trials,
    thin_runs, weighted_counts, ThinChoice, ThinQuestion, ThinTrials, THIN_BLOCKS,
    THIN_BLOCK_HOLDERS, THIN_PULL_HOLDERS,
};
pub(crate) use matmul_dram::thin::{note_thin_measured, probing_deal};
pub use matmul_dram::{matmul_dram, BUSY_PREFETCH, PREFETCH};
pub(crate) use metadata::metadata;
pub use packed_rows::{
    pack_row, pack_rows, packed_row_bytes, probe_split_row, probe_stack_shift, split_row,
    stack_rows, stacks_made, stacks_read, unpack_rows, RowSplit, SplitRowProbe,
};
pub(crate) use packed_rows::{
    pack_row_into, packed_row_tensor, stack_height, stack_tensor, stack_writes, stacks, twin_stacks,
};
pub use padding::{
    fill_pad, matmul_padding_off_k, MatmulPadding, OpPadding, Pad, PadNeed, SumRows,
};
pub use pick_normalize::{
    pick_normalize_fits, pick_normalize_rows, probe_pick_normalize_scale_first,
    PICK_NORMALIZE_TILES,
};
pub(crate) use programs::{reduce_group, reduce_programs, sfpu_group, sfpu_programs};
pub use reduce::{
    reduce_split_partials, reduce_splits, reduce_then_fits, sfpu_reduce, sfpu_reduce_then,
    sum_rows, ReduceThen, SPLIT_ROWS,
};
pub use repack::{
    column_blocks, fold_row, probe_spread_rotated, probe_twin_row_shift, repack, repack_many,
    row_twins, set_column_blocks, set_row_twins, spread_cols,
};
pub(crate) use repack::{fold_copies, whole_source_tile};
pub use rope::{rope_blocks, rope_blocks_into};
pub use row_normalize::{
    rms_divide, row_statistic_apply, row_statistic_apply_from, row_statistic_apply_grouped,
    RowSource,
};
pub(crate) use row_statistic::statistic_jobs;
pub use row_statistic::{
    row_statistic_of_parts, row_statistic_parts, sfpu_rms, sfpu_rms_packed, sfpu_row_statistic,
};
pub use row_twins::packed_twin_writes;
pub(crate) use row_twins::{scatter_one_row_into_runs, twin_one_row_scatters};
pub use scan::sfpu_scan;
pub(crate) use select_add::select_add_rows_jobs;
pub use softmax_short::{
    probe_softmax_short_rows_short, probe_softmax_short_unzeroed, softmax_short_fits,
    softmax_short_mask_words, softmax_short_rows, SOFTMAX_SHORT_TILES,
};
pub use sum_products::{
    products_chunks, sum_products_columns, sum_products_fits, sum_products_rows, PRODUCTS_CHUNK,
    PRODUCTS_LANES,
};
pub use top_k::{
    leave_out_rows, top_k_candidates, top_k_choose, top_k_fold, top_k_ids, top_k_partials,
    top_k_pick_normalize, top_k_pick_normalize_fits, TopKIds, TOP_K_FAN_IN, TOP_K_RUN_MAX,
};
pub(crate) use work::share_semaphore_init;
pub use work::{blocks, pipelining_pays, runs, Job, Step, TransferBatch, Work, TRANSFER_SIDE_MAX};
pub use write_rows::{write_row_runs, write_rows, RowRunWrite};

#[cfg(test)]
pub(crate) use matmul_dram::matmul_dram_prefetching;
#[cfg(test)]
pub(crate) use packed_rows::face_row_jobs;
#[cfg(test)]
pub(crate) use programs::sfpu_group_for_tests;

/// Distribution (X3), the dealing of an op's items over units, is the pass's
/// (`tile_op::distribute`); its tunables keep their paths here.
pub use crate::tile_op::distribute::{
    pipeline_share, pipelined_runs, row_runs, set_col_once, set_pipeline_share_percent, Overlap,
    CAPTURED_PIPELINE_SHARE, MIN_PIPELINED_RUN, PIPELINE_SHARE, PIPELINE_SHARE_PER_UNIT,
};

/// Held by a host test while it changes or depends on a process-wide switch
/// (`tile_op::distribute::set_col_once`, the pair order, ...): tests run side by side in one
/// process.
#[cfg(test)]
pub(crate) static SWITCHES: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// What a tensor's 32-bit datums are (`isa-coverage.md` D3). The device
/// moves all three alike -- the FP32-coded unpack to `Dst` and pack back carry
/// every bit pattern unchanged (`step26_sfpu_isa`'s `INT32` pass-through
/// case) -- so the tag says only what an op may compute on.
///
/// - `I32` is two's complement, as the host has it: the unpacker's and
///   packer's `INT32` is sign-magnitude, but nothing converts between formats
///   here, and the SFPU's integer arithmetic (`SFPIADD`) is two's complement,
///   so the raw bits are the useful form -- and `i32::MIN` has one.
/// - `Bool` is `0` or `1` as an `I32` (never `1.0`: an FP32 op sees `1` as a
///   denormal and would flush it).
///
/// `Packed` is the exception: a weight stored in fewer bytes than FP32, tiles of its
/// [`TileFormat`] in slots of that format's size (BF16, `docs/guide/storage-formats.md`; or
/// BFP8/4/2), which only a product reads, as its `B` ([`SrcRoute::Tf32WithB`]); every other op
/// refuses it by its elem. The format is the edge's (`docs/learnings/dataflow-compiler.md` §4).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Elem {
    F32,
    I32,
    Bool,
    Packed(TileFormat),
}

impl Elem {
    /// A weight stored BF16.
    pub const BF16: Elem = Elem::Packed(TileFormat::BF16);
    /// BFP8 tiles: a stored weight's, or a product's result ([`crate::sfpu::kernel::Out::Bfp8`]).
    pub const BFP8: Elem = Elem::Packed(TileFormat::BFP8);
}

/// The packed formats, as a snapshot numbers them ([`DramTensor::write_to`]).
const PACKED: [TileFormat; 6] = [
    TileFormat::FP32,
    TileFormat::BF16,
    TileFormat::FP16,
    TileFormat::BFP8,
    TileFormat::BFP4,
    TileFormat::BFP2,
];

/// A `[rows, cols]` matrix of 32-bit datums in GDDR, tiled, FP32 unless
/// [`DramTensor::elem`] says otherwise. See the module documentation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DramTensor {
    pub rows: usize,
    pub cols: usize,
    pub elem: Elem,
    pub placement: Placement,
    /// What the padding holds. Behind a cell because filling it changes no
    /// element of the tensor: the session refreshes it through a shared
    /// reference ([`DramTensor::set_pad`]).
    pub(crate) pad: std::cell::Cell<Pad>,
}

/// What [`WeakTensor::write_to`] writes before the placement.
fn read_header(r: &mut Reader) -> Option<(usize, usize, Elem, Pad)> {
    let (rows, cols) = (r.size()?, r.size()?);
    let elem = match r.size()? {
        0 => Elem::F32,
        1 => Elem::I32,
        2 => Elem::Bool,
        n => Elem::Packed(*PACKED.get(n - 3)?),
    };
    let pad = match r.flag()? {
        true => Pad::Zero,
        false => Pad::Undefined,
    };
    Some((rows, cols, elem, pad))
}

/// A tensor known but not held ([`WeakPlacement`]).
#[derive(Clone, Debug)]
pub(crate) struct WeakTensor {
    rows: usize,
    cols: usize,
    elem: Elem,
    pub(crate) placement: WeakPlacement,
    pad: Pad,
}

impl WeakTensor {
    /// The tensor, if something still holds it.
    pub(crate) fn upgrade(&self) -> Option<DramTensor> {
        Some(DramTensor {
            rows: self.rows,
            cols: self.cols,
            elem: self.elem,
            placement: self.placement.upgrade()?,
            pad: std::cell::Cell::new(self.pad),
        })
    }

    /// As [`DramTensor::write_to`].
    pub(crate) fn write_to(&self, w: &mut Writer) {
        w.len(self.rows);
        w.len(self.cols);
        match self.elem {
            Elem::F32 => w.u64(0),
            Elem::I32 => w.u64(1),
            Elem::Bool => w.u64(2),
            Elem::Packed(f) => {
                let at = PACKED.iter().position(|&p| p == f);
                w.len(3 + at.expect("every packed format is listed"));
            }
        }
        w.flag(self.pad == Pad::Zero);
        self.placement.slots.write_to(w);
    }

    /// What it wrote, of a tensor `of` knows a holder of.
    pub(crate) fn read_from(r: &mut Reader, of: &Restored) -> Option<WeakTensor> {
        let (rows, cols, elem, pad) = read_header(r)?;
        Some(WeakTensor {
            rows,
            cols,
            elem,
            placement: of.weak(r)?,
            pad,
        })
    }
}

impl DramTensor {
    /// Known, without holding its slots.
    pub(crate) fn downgrade(&self) -> WeakTensor {
        WeakTensor {
            rows: self.rows,
            cols: self.cols,
            elem: self.elem,
            placement: self.placement.downgrade(),
            pad: self.pad(),
        }
    }

    /// Its shape, format, padding and place in a snapshot (`Session::take_snapshot`), not its values.
    #[doc(hidden)]
    pub fn write_to(&self, w: &mut Writer) {
        self.downgrade().write_to(w);
    }

    /// What [`DramTensor::write_to`] wrote, held as `of` holds a snapshot's tensors.
    #[doc(hidden)]
    pub fn read_from(r: &mut Reader, of: &Restored) -> Option<DramTensor> {
        let (rows, cols, elem, pad) = read_header(r)?;
        Some(DramTensor {
            rows,
            cols,
            elem,
            placement: of.placement(r)?,
            pad: std::cell::Cell::new(pad),
        })
    }

    /// What the padding holds.
    pub fn pad(&self) -> Pad {
        self.pad.get()
    }

    /// Record what the padding holds. A tensor with no ragged edge has no
    /// padding, which is trivially zero.
    pub fn set_pad(&self, pad: Pad) {
        self.pad
            .set(if self.has_padding() { pad } else { Pad::Zero });
    }

    /// Does any tile hold datums past the last row or column?
    pub fn has_padding(&self) -> bool {
        self.rows % 32 != 0 || self.cols % 32 != 0
    }

    /// Tile rows and columns.
    pub fn grid(&self) -> [usize; 2] {
        [self.rows.div_ceil(32), self.cols.div_ceil(32)]
    }

    /// This tensor as an op record names it (`tt_isa::dm::record::TensorRef`).
    pub fn tensor_ref(&self) -> TensorRef {
        self.placement.tensor_ref(self.grid()[1])
    }

    /// The slot of tile `(i, j)`.
    pub fn tile(&self, i: usize, j: usize) -> DramRange {
        let [_, ct] = self.grid();
        self.placement.slot(i * ct + j)
    }

    /// The format of this tensor's tiles: FP32 for every elem but a packed weight's.
    pub fn format(&self) -> TileFormat {
        match self.elem {
            Elem::Packed(format) => format,
            Elem::F32 | Elem::I32 | Elem::Bool => TileFormat::FP32,
        }
    }

    /// A BFP tensor's slots as a stored BFP weight ([`Elem::Packed`]): a product's `B`
    /// ([`SrcRoute::Tf32WithB`]). A BFP tensor's padding is zero.
    pub fn from_bfp(t: crate::bfp::BfpTensor) -> Self {
        let d = DramTensor {
            rows: t.rows(),
            cols: t.cols(),
            elem: Elem::Packed(TileFormat::new(t.format().l1_format())),
            placement: t.placement,
            pad: std::cell::Cell::new(Pad::Undefined),
        };
        d.set_pad(Pad::Zero);
        d
    }

    /// A BF16 tensor's slots as a stored BF16 weight ([`Elem::BF16`]): a product's `B`
    /// ([`SrcRoute::Tf32WithB`]), whose padding is `pad`.
    pub fn from_bf16(t: crate::bf16::Bf16Tensor, pad: Pad) -> Self {
        let d = DramTensor {
            rows: t.rows,
            cols: t.cols,
            elem: Elem::BF16,
            placement: t.placement,
            pad: std::cell::Cell::new(Pad::Undefined),
        };
        d.set_pad(pad);
        d
    }

    /// A stored BFP weight's slots as a [`crate::bfp::BfpTensor`] (the same allocation, for the
    /// BFP ops: widening, downloading, copying); `None` for any other elem.
    pub fn as_bfp(&self) -> Option<crate::bfp::BfpTensor> {
        let Elem::Packed(format) = self.elem else {
            return None;
        };
        let format = crate::bfp::BfpFormat::of(format)?;
        Some(crate::bfp::BfpTensor::from_parts(
            self.rows,
            self.cols,
            format,
            self.placement.clone(),
        ))
    }

    /// A stored BF16 weight's slots as a [`crate::bf16::Bf16Tensor`] (the same allocation,
    /// for the BF16 ops: widening, downloading); `None` for any other elem.
    pub fn as_bf16(&self) -> Option<crate::bf16::Bf16Tensor> {
        (self.elem == Elem::BF16).then(|| crate::bf16::Bf16Tensor {
            rows: self.rows,
            cols: self.cols,
            placement: self.placement.clone(),
        })
    }

    /// Allocate a `[rows, cols]` FP32 tensor, contents undefined.
    pub fn alloc(alloc: &mut DramAlloc, rows: usize, cols: usize) -> Result<Self> {
        Self::alloc_elem(alloc, rows, cols, Elem::F32)
    }

    /// Allocate a `[rows, cols]` tensor of `elem`, contents undefined. A BF16 tensor takes BF16
    /// slots (2,112 bytes a tile, half an FP32 tile's), which its reference names
    /// ([`tt_isa::dm::record::TensorRef::slot`]); every other elem an FP32 tile's.
    pub fn alloc_elem(alloc: &mut DramAlloc, rows: usize, cols: usize, elem: Elem) -> Result<Self> {
        let tiles = rows.div_ceil(32).max(1) * cols.div_ceil(32).max(1);
        let slot = match elem {
            Elem::Packed(format) => format.slot_bytes(),
            _ => TILE_SLOT,
        };
        let t = DramTensor {
            rows,
            cols,
            elem,
            placement: alloc.alloc_slots(tiles, slot)?,
            pad: std::cell::Cell::new(Pad::Undefined),
        };
        t.set_pad(Pad::Undefined);
        Ok(t)
    }

    /// Refuse a tensor whose slots are not an FP32 tile's (BF16 or BFP tiles: a BF16 tensor's
    /// datums go through `Session::upload_bf16` / `download_bf16`, a BFP one's through its
    /// [`DramTensor::as_bfp`]) where `what` moves 4-byte datums a 4,096-byte tile.
    pub(crate) fn expect_fp32_slots(&self, what: &str) -> Result<()> {
        if self.placement.slot_bytes == TILE_SLOT {
            return Ok(());
        }
        Err(TensorError::Shape(format!(
            "a {:?} tensor in {}-byte slots is not {what}: use its own format's transfer",
            self.elem, self.placement.slot_bytes
        )))
    }

    /// Refuse anything but `want`, naming `op`.
    pub fn expect(&self, op: &str, want: Elem) -> Result<()> {
        if self.elem == want {
            Ok(())
        } else {
            Err(TensorError::Elem {
                op: op.into(),
                got: self.elem,
                wants: want,
            })
        }
    }

    /// Tile `k`'s slot, in tile order (row-major over the grid).
    pub fn slot(&self, k: usize) -> DramRange {
        self.placement.slot(k)
    }
}
