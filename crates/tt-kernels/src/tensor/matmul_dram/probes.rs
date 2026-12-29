//! Process-wide switches and probes of how a product is built: timing bounds, negative controls
//! and A/B switches.

use tt_isa::dm::record;

use crate::tensor::error::{Result, TensorError};
use crate::tensor::DramTensor;

/// A development probe (`docs/guide/matmul.md`, the bound on reading `A` once a
/// product): every GDDR matmul block is gathered [`record::GATHER_A_RESIDENT`], reading only `B`.
/// **The products are wrong** (`A`'s slots hold whatever they held); only their time means anything.
static PROBE_SKIP_A: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_SKIP_A`] on or off, process-wide. Dev-facing: a timing bound, never a result.
#[doc(hidden)]
pub fn probe_skip_a_reads(on: bool) {
    PROBE_SKIP_A.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// A development probe (`docs/guide/matmul.md`, `silicon_probe_pair_cost`): a
/// blocked product's chunks gather nothing (a `WAIT` stands in), so its kernels compute on whatever
/// the slots hold. What is left is the kernels and their handshakes. A routed or grouped product's
/// gathers go too, their index's read with them ([`route_gathers`], `step382`). **The products are
/// wrong**; only their time means anything.
static PROBE_SKIP_BLOCK_GATHERS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_SKIP_BLOCK_GATHERS`] on or off, process-wide. Dev-facing: a timing bound, never a
/// result.
#[doc(hidden)]
pub fn probe_skip_block_gathers(on: bool) {
    PROBE_SKIP_BLOCK_GATHERS.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn probing_skip_block_gathers() -> bool {
    PROBE_SKIP_BLOCK_GATHERS.load(std::sync::atomic::Ordering::Relaxed)
}

/// [`PROBE_SKIP_A`] for the products of [`matmul_dram_batched`] alone (attention's `Q K^T` and
/// `P V`): the bound on sharing a batched product's `A` reads (`roadmap.md`, "F4b's leftovers").
/// **The products are wrong**; only their time means anything.
static PROBE_SKIP_BATCHED_A: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_SKIP_BATCHED_A`] on or off, process-wide. Dev-facing: a timing bound, never a
/// result.
#[doc(hidden)]
pub fn probe_skip_batched_a_reads(on: bool) {
    PROBE_SKIP_BATCHED_A.store(on, std::sync::atomic::Ordering::SeqCst);
}

thread_local! {
    /// Whether this thread is lowering a batched product's jobs ([`matmul_dram_batched_limited`]).
    pub(super) static LOWERING_BATCHED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`PROBE_SKIP_BATCHED_A`] for a batched product's re-reads alone: `A` gathered by the first
/// column block of each row strip, skipped by the rest. What a pull of `A` could save at best (its
/// copies made free); the products are wrong.
static PROBE_SKIP_BATCHED_A_REREADS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_SKIP_BATCHED_A_REREADS`] on or off, process-wide. Dev-facing: a timing bound,
/// never a result.
#[doc(hidden)]
pub fn probe_skip_batched_a_rereads(on: bool) {
    PROBE_SKIP_BATCHED_A_REREADS.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn probing_skip_a_rereads() -> bool {
    PROBE_SKIP_BATCHED_A_REREADS.load(std::sync::atomic::Ordering::Relaxed)
        && LOWERING_BATCHED.with(std::cell::Cell::get)
}

/// [`PROBE_SKIP_BATCHED_A`]'s twin for `B`: a batched product's `B` (attention's keys and values)
/// not read ([`record::GATHER_B_RESIDENT`]), the bound on what a narrower KV cache can save
/// (`roadmap.md`, "A BF16 KV cache"). **The products are wrong**; only their time means anything.
static PROBE_SKIP_BATCHED_B: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_SKIP_BATCHED_B`] on or off, process-wide. Dev-facing: a timing bound, never a
/// result.
#[doc(hidden)]
pub fn probe_skip_batched_b_reads(on: bool) {
    PROBE_SKIP_BATCHED_B.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn probing_skip_batched_b() -> bool {
    PROBE_SKIP_BATCHED_B.load(std::sync::atomic::Ordering::Relaxed)
        && LOWERING_BATCHED.with(std::cell::Cell::get)
}

pub(crate) fn probing_skip_a() -> bool {
    PROBE_SKIP_A.load(std::sync::atomic::Ordering::Relaxed)
        || (PROBE_SKIP_BATCHED_A.load(std::sync::atomic::Ordering::Relaxed)
            && LOWERING_BATCHED.with(std::cell::Cell::get))
}

/// A development probe (`docs/guide/matmul.md`, the stream fully ahead of the
/// products): a product with a packed `A` gathers nothing, so it reads no `B` (its `GATHER` reads
/// only `B`, [`record::GATHER_A_RESIDENT`]), and the session prefetches nothing. What is left of a
/// step is its products' compute, control and barriers and the small ops: the step with its weight
/// stream made free. **The products are wrong**; only their time means anything.
static PROBE_SKIP_WEIGHTS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_SKIP_WEIGHTS`] on or off, process-wide. Dev-facing: a timing bound, never a result.
#[doc(hidden)]
pub fn probe_skip_weight_reads(on: bool) {
    PROBE_SKIP_WEIGHTS.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn probing_skip_weights() -> bool {
    PROBE_SKIP_WEIGHTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// A gather list with its `B`-only `GATHER` left out under [`PROBE_SKIP_WEIGHTS`] (only where `A`
/// is packed, so the record reads nothing else); a `WAIT` stands in where nothing is left.
pub(crate) fn probe_gather(
    mut gather: Vec<[u32; 8]>,
    record: [[u32; 8]; 5],
    packed_a: bool,
) -> Vec<[u32; 8]> {
    if packed_a && probing_skip_weights() {
        if gather.is_empty() {
            gather.push([tt_isa::dm::op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
        }
    } else {
        gather.extend(record);
    }
    gather
}

/// A development probe (`docs/guide/matmul.md`, the bound of reading a weight
/// in larger pieces): each one-row product's weight stream (a `GATHER` with
/// [`record::GATHER_STREAM`] and `A` resident, so it reads only `B`) reads its bytes from a scratch
/// region of their size, contiguous in one channel (unit `u`'s in channel `u % 8`, X9's layout),
/// in plain `READ`s of this many bytes, landing in the same slots. A read ahead
/// ([`record::GATHER_PREFETCH`]) is left as it is. The scratch holds whatever GDDR held: **the
/// products are wrong**; only their time means anything. The reads run under B's own cap
/// (`TT_IN_FLIGHT_CAP`), not the stream's. 0 is off.
static PROBE_CONTIGUOUS_B: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// [`PROBE_CONTIGUOUS_B`]'s bytes moved to plain reads, and left read ahead, since it was set.
static PROBE_CONTIGUOUS_BYTES: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Turn [`PROBE_CONTIGUOUS_B`] on with entries of `entry_bytes` (a positive multiple of 64), or
/// off, process-wide; zeroes its byte counts. Dev-facing: a timing bound, never a result.
#[doc(hidden)]
pub fn probe_contiguous_b(entry_bytes: Option<u32>) {
    use std::sync::atomic::Ordering::SeqCst;
    let entry = entry_bytes.unwrap_or(0);
    assert!(
        entry % tt_isa::dram::ALIGN as u32 == 0,
        "a contiguous read's entry is whole 64-byte units: {entry}"
    );
    PROBE_CONTIGUOUS_B.store(entry, SeqCst);
    for c in &PROBE_CONTIGUOUS_BYTES {
        c.store(0, SeqCst);
    }
}

/// [`PROBE_CONTIGUOUS_B`]'s bytes since it was set: `[moved to contiguous reads, left read ahead]`,
/// counted as ops are queued (an op queued twice, as a capture's run and its trace's, counts once
/// each time).
#[doc(hidden)]
pub fn probe_contiguous_b_bytes() -> [u64; 2] {
    PROBE_CONTIGUOUS_BYTES
        .each_ref()
        .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
}

pub(crate) fn probing_contiguous_b() -> Option<u32> {
    match PROBE_CONTIGUOUS_B.load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        n => Some(n),
    }
}

/// What [`PROBE_CONTIGUOUS_B`] does with a `GATHER` record's header: `Some((B's bytes, its first
/// slot in L1))` for a weight stream it moves, `None` for any other gather (it counts a read
/// ahead's bytes as left).
pub(crate) fn contiguous_b_bytes(header: &[u32; 8]) -> Result<Option<(u64, u32)>> {
    let flags = header[1];
    let refuse = |code| TensorError::Shape(format!("a gather's flags ({flags:#x}): {code}"));
    let bytes = || -> Result<u64> {
        let slot = record::gather_b_tile_format(flags)
            .map_err(refuse)?
            .slot_bytes();
        Ok(record::gather_kt(flags) as u64 * header[7] as u64 * slot)
    };
    if flags & record::GATHER_PREFETCH != 0 {
        PROBE_CONTIGUOUS_BYTES[1].fetch_add(bytes()?, std::sync::atomic::Ordering::Relaxed);
        return Ok(None);
    }
    if flags & record::GATHER_STREAM == 0 {
        return Ok(None);
    }
    if flags & record::GATHER_A_RESIDENT == 0 || flags & 2 != 0 {
        return Err(TensorError::Shape(format!(
            "a weight stream that reads more than an untransposed `B` ({flags:#x})"
        )));
    }
    Ok(Some((bytes()?, header[3])))
}

/// A weight stream's `B`, `bytes` from L1 `b_at` on, as plain `READ`s of `entry` bytes from
/// `(channel, off)` on: contiguous in GDDR and in L1 (the record lands tile `(kk, j)` at
/// `b_at + (kk * cols + j) * slot`, one span), the last read shorter, the port rotating as
/// `GATHER`'s does. Each read stays inside [`tt_isa::l1::LISTED`] and keeps the NoC's 64-byte
/// congruence.
pub(crate) fn contiguous_b_reads(
    b_at: u32,
    bytes: u64,
    (channel, off): (u32, u64),
    entry: u32,
) -> Result<Vec<[u32; 8]>> {
    let align = tt_isa::dram::ALIGN;
    let listed = tt_isa::l1::LISTED;
    let end = b_at as u64 + bytes;
    if entry == 0 || entry as u64 % align != 0 {
        return Err(TensorError::Shape(format!(
            "a contiguous read of {entry} bytes"
        )));
    }
    if (b_at as u64) < listed.base || end > listed.end {
        return Err(TensorError::Shape(format!(
            "a weight stream's slots {b_at:#x}..{end:#x} leave the listed L1"
        )));
    }
    if off % align != b_at as u64 % align {
        return Err(TensorError::Shape(format!(
            "GDDR {off:#x} and L1 {b_at:#x} differ mod {align}"
        )));
    }
    if off + bytes > u32::MAX as u64 + 1 {
        return Err(TensorError::Shape(format!(
            "a scratch region past a 32-bit offset ({off:#x} + {bytes})"
        )));
    }
    let mut reads = Vec::new();
    let mut at = 0u64;
    while at < bytes {
        let len = (bytes - at).min(entry as u64);
        reads.push([
            tt_isa::dm::op::READ,
            channel,
            (reads.len() % 3) as u32,
            (off + at) as u32,
            (b_at as u64 + at) as u32,
            len as u32,
            0,
            0,
        ]);
        at += len;
    }
    PROBE_CONTIGUOUS_BYTES[0].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    Ok(reads)
}

/// Phase C1's negative control (`step268_column_weights`): a weight laid by column named with its
/// channels rotated by one, so each column is read from the next column's channel. Host paths
/// (writes, downloads) still address it by [`Placement::slot`].
pub(in crate::tensor) static PROBE_COLUMN_SHIFT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_COLUMN_SHIFT`] on or off (a gate's control, never a result).
#[doc(hidden)]
pub fn probe_column_shift(on: bool) {
    PROBE_COLUMN_SHIFT.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Native BF16's negative control (`step270_native_bf16`): one tensor of BF16 slots (its
/// allocation's serial plus one; 0 for none) named with no slot, as every reference was before
/// slots were named, so a run steps it at FP32 slots and reads other tiles' bytes. Host paths
/// (writes, downloads) still address it by [`Placement::slot`].
pub(in crate::tensor) static PROBE_UNNAMED_SLOT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Name `t`'s BF16 slots as none ([`PROBE_UNNAMED_SLOT`]), or stop (`None`): a gate's control,
/// never a result.
#[doc(hidden)]
pub fn probe_unnamed_slot(t: Option<&DramTensor>) {
    let v = t.map_or(0, |t| t.placement.serial + 1);
    PROBE_UNNAMED_SLOT.store(v, std::sync::atomic::Ordering::SeqCst);
}

/// Whether [`probe_unnamed_slot`] is on: ops then read outside the tensors they declare.
pub(crate) fn probing_unnamed_slot() -> bool {
    PROBE_UNNAMED_SLOT.load(std::sync::atomic::Ordering::Relaxed) != 0
}

/// A gate's negative control (`step229_block_stream_product`): a blocked product's chunks take
/// their `K` ranges last first, so each output tile's chain is accumulated out of order. **The
/// products are wrong** wherever the order matters.
static PROBE_REVERSE_CHUNKS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_REVERSE_CHUNKS`] on or off, process-wide. A gate's control, never a result.
#[doc(hidden)]
pub fn probe_reverse_chunks(on: bool) {
    PROBE_REVERSE_CHUNKS.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn probing_reverse_chunks() -> bool {
    PROBE_REVERSE_CHUNKS.load(std::sync::atomic::Ordering::SeqCst)
}

/// Whether a one-row product's transposed `B` of one tile row (`A S^T`, `S` an interleaved
/// activation of at most 32 rows) is read a channel's run a request: each of `S`'s `n` channels
/// holds every `n`th tile of the row in consecutive slots, so the row is `n` runs, read in pieces
/// of up to 16 KiB as a weight laid by column is (`record::BSpan`), against one request a tile
/// today, which a weight stream's two reads in flight hold to ~0.24 us each
/// (`docs/learnings/performance-log.md`: Inkling's residual mixes' scores, 72 FP32 tiles in 18.7 us
/// on one unit). The kernel names the same pairs in the same `K` order at the runs' slots
/// (`tile_op::matmul`'s `Mma::b_runs`), so the sum is the same. Kept 2026-12-10 (-1.19% one card,
/// -1.03% two); on, off only for gates' comparisons ([`set_channel_runs`]). Read as a product is built.
static CHANNEL_RUNS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// [`CHANNEL_RUNS`]: whether a transposed one-row `B` is read a channel's run a request.
pub fn channel_runs() -> bool {
    CHANNEL_RUNS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Turn [`CHANNEL_RUNS`] on or off, process-wide. For gates' and benches' A/B. Dev-facing.
#[doc(hidden)]
pub fn set_channel_runs(on: bool) {
    CHANNEL_RUNS.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Gathers this process has built to read `B` a channel's run a request ([`CHANNEL_RUNS`]).
pub(crate) static CHANNEL_RUN_GATHERS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// How many gathers reading `B` a channel's run a request this process has built: what a gate
/// reads to know a product took [`CHANNEL_RUNS`].
pub fn channel_run_gathers() -> u64 {
    CHANNEL_RUN_GATHERS.load(std::sync::atomic::Ordering::Relaxed)
}

static PROBE_CHANNEL_RUNS_UNPERMUTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for gates: with [`CHANNEL_RUNS`] on, the gathers still read `B` a channel's
/// run a request (its slots in run order), but the kernel names `B`'s tiles in `K` order, as
/// though they lay so. **Results wrong.** Process-wide, read as a product is built; never for
/// real work.
#[doc(hidden)]
pub fn probe_channel_runs_unpermuted(on: bool) {
    PROBE_CHANNEL_RUNS_UNPERMUTED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`probe_channel_runs_unpermuted`] is on.
pub(crate) fn probing_channel_runs_unpermuted() -> bool {
    PROBE_CHANNEL_RUNS_UNPERMUTED.load(std::sync::atomic::Ordering::Relaxed)
}
