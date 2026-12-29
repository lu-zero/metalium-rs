//! Fused L1-resident hyper-connection residual boundary ops (Slice 2 of the prefill co-design
//! plan):
//!
//! 1. [`hyper_write_norm`]: fuses `x_next = x + w_s * y` (`hyper::write`) and `xn = norm(x_next) *
//!    scale` (`rms_norm_grouped`) per `(tile_row, stream)`. Keeps `x_next[0..ht]` wholly in L1
//!    across Phase 0 -> Phase 1 (zero GDDR read-back of `x_next`), accumulating `sum_sq` in `Dst`
//!    (`ACC_ROW = 320`) in exact tile order so `rms` matches `rms_norm_grouped` bit for bit.
//! 2. [`hyper_read_mix`]: fuses `mixed = mean_s(sigmoid(m_low @ W_up_s) * xn_s)`. Holds the
//!    unit's column block of `W_up` for ALL `S` streams in L1 across all tile rows in the unit's
//!    row group, keeping `m_low`, `logits`, and the running sum wholly in L1 across `s = 0..S`
//!    (zero GDDR writes or read-backs of `m` or `gated`).
//!
//! [`hyper_write_norm`] and [`grouped_norm`] (a grouped RMSNorm alone) share [`stream_norm`]: strips
//! double-buffered, and where the jobs do not divide evenly over the units, the uneven jobs' Phase 1
//! strips dealt over all of them as a second op ([`tail_strips`]).
//!
//! Zero `tt-isa` or `tt-firmware` changes.
//!
//! [`tail_strips`]: stream_norm::tail_strips

use tt_isa::dm::{op, record, TILE_DATA, TILE_SLOT};
use tt_isa::format::TileFormat;

use crate::graph::OpDesc;
use crate::tensor::{DramTensor, Job};

mod norm_kernels;
mod read_mix;
mod stream_norm;
#[cfg(test)]
mod tests;

pub(crate) use read_mix::hyper_read_mix;
use stream_norm::strip_width;
pub(crate) use stream_norm::{grouped_norm, grouped_norm_takes, hyper_write_norm};
pub use stream_norm::{
    norm_tails, probe_grouped_streamed, probe_norm_tail, probe_norm_tail_wrong_statistic, NormTail,
    NormWork,
};

/// `Dst` row region holding the running sum-of-squares tile in Phase 0 of [`hyper_write_norm`].
/// Disjoint from `A_ROW` (0..64), `B_ROW` (64..128), `OUT_ROW` (128..192), `C_ROW` (192..256),
/// and `SPILL_ROW` (256..320); well inside 32-bit `Dst`'s 512 rows.
const ACC_ROW: u32 = 320;

/// GPRs for fused hyper-connection SFPU roles (disjoint from `datapath::SCRATCH_GPR` and matmul).
const A_GPR: u32 = 32;
const B_GPR: u32 = 33;
const B_FACE1_GPR: u32 = 34;
const C_GPR: u32 = 35;
const UNPACK_STRIDE_GPR: u32 = 36;
const OUT_GPR: u32 = 37;
const PACK_STRIDE_GPR: u32 = 38;

/// Gate-only negative control bitmasks.
static WRITE_NORM_PROBE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static READ_MIX_PROBE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[doc(hidden)]
pub fn probe_hyper_write_norm(skip_w: bool, skip_scale: bool) {
    let bits = u8::from(skip_w) | (u8::from(skip_scale) << 1);
    WRITE_NORM_PROBE.store(bits, std::sync::atomic::Ordering::Relaxed);
}

#[doc(hidden)]
pub fn probe_hyper_read_mix(skip_sigmoid: bool, drop_last_stream: bool) {
    let bits = u8::from(skip_sigmoid) | (u8::from(drop_last_stream) << 1);
    READ_MIX_PROBE.store(bits, std::sync::atomic::Ordering::Relaxed);
}

/// Single-output work returned by [`hyper_read_mix`].
pub struct ReadMixWork {
    pub out: DramTensor,
    pub jobs: Vec<Job>,
    pub desc: OpDesc,
}

/// Pick the largest power-of-2 strip width in `1..=max_bw` fitting `budget`.
fn pick_pow2_bw(max_bw: usize, fixed: u64, per_tile: u64, budget: u64) -> Option<usize> {
    let mut bw = 1usize << max_bw.max(1).ilog2();
    loop {
        if fixed + bw as u64 * per_tile <= budget {
            return Some(bw);
        }
        if bw == 1 {
            return None;
        }
        bw /= 2;
    }
}

/// Whether [`hyper_write_norm`] fits the current L1 arena.
pub fn write_norm_fits(h_cols: usize, streams: usize) -> bool {
    if streams == 0 || streams > 32 || h_cols == 0 || h_cols % 32 != 0 {
        return false;
    }
    let ht = h_cols / 32;
    let arena_len = crate::l1::arena().len();
    strip_width(ht, arena_len).is_some()
}

/// Whether [`hyper_read_mix`] fits the current L1 arena.
pub fn read_mix_fits(h_cols: usize, r_cols: usize, streams: usize, w_fmt: TileFormat) -> bool {
    if streams == 0 || h_cols == 0 || h_cols % 32 != 0 || r_cols == 0 || r_cols % 32 != 0 {
        return false;
    }
    let ht = h_cols / 32;
    let rt = r_cols / 32;
    let b_slot = w_fmt.slot_bytes();
    let arena_len = crate::l1::arena().len();
    let fixed = rt as u64 * TILE_SLOT + 512;
    let per_col = streams as u64 * rt as u64 * b_slot + 3 * TILE_SLOT;
    pick_pow2_bw(ht.min(4), fixed, per_col, arena_len).is_some()
}

/// Build a `READ_RUN` record reading `count` consecutive tiles from tile `first` of `t` into `at`.
fn read_run(t: &DramTensor, first: usize, count: usize, at: u64) -> Vec<[u32; 8]> {
    let enc = t.tensor_ref().encode();
    vec![
        [
            record::READ_RUN,
            first as u32,
            count as u32,
            at as u32,
            0,
            t.grid()[1] as u32,
            0,
            0,
        ],
        enc[0],
        enc[1],
    ]
}

/// Build `op::WRITE` entries writing `count` consecutive tiles from `at` into `t` starting at `(tr, col0)`.
fn write_tiles(t: &DramTensor, tr: usize, col0: usize, count: usize, at: u64) -> Vec<[u32; 8]> {
    let ports = tt_isa::dram::PORTS as u32;
    (0..count)
        .map(|k| {
            let to = t.tile(tr, col0 + k);
            [
                op::WRITE,
                to.channel().index() as u32,
                k as u32 % ports,
                (to.offset() + TILE_DATA) as u32,
                (at + k as u64 * TILE_SLOT + TILE_DATA) as u32,
                4096,
                0,
                0,
            ]
        })
        .collect()
}
