//! Owning a chip for compute: the bring-up order, and the reset between runs.
//!
//! Established by the silicon campaign in `tt-tests/src/backend.rs` and moved
//! here so a backend gets the same sequence the gates do. Every step exists
//! because its absence cost a run, and in two cases the host:
//!
//! 1. **Read the Tensix grid from the ARC before touching any Tensix tile.** A
//!    fused-off tile does not reject an access; nothing answers, the NoC hangs,
//!    and the chip reset that recovers it drops the PCIe link (divergence row 35).
//! 2. **Refuse a tile this chip does not have**, as an error.
//! 3. **Register the driver's crash-cleanup write**, now that its target is known
//!    to exist -- registered against a fused-off tile it would fire on every close.
//! 4. **Reset the tile**: hold every core, pulse the Tensix backend, and put the
//!    per-thread state (`Config`, `ThreadConfig`, RWCs, ADCs) back to zero, which
//!    nothing outside the tile can do and which otherwise outlives the program
//!    that set it (rows 47 and 49).
//!
//! On the simulator steps 1, 3 and 4 have nothing to do: ttsim models an
//! unharvested chip, has no driver, starts every tile at zero, and refuses both
//! the backend reset bits (row 16) and `STATE_RESET_EN` (row 49).
//!
//! # Many tiles
//!
//! A session computes on one or more tiles ([`TileChoice`]), each a *unit*
//! with its own resident roles and data mover, steps 2-4 done for each. A
//! GDDR op ([`crate::tensor`]) is a set of independent jobs, dealt to the
//! units round-robin and submitted in rounds to their command queues. Compute
//! regions use B reads, resident roles and NC writes; cross-tile barriers join
//! completed outputs before dependent operations. The units compute at the same time -- on
//! the simulator because one clock moves every tile while the host waits on
//! any of them (divergence row 23), on silicon because they are separate
//! tiles -- and since no job's arithmetic depends on where it runs, the
//! result is the same bits whatever the number of units.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use tt_device::core_control::WaitError;
use tt_device::tlb::WindowKind;
use tt_device::{Device, Transport, TransportError};
use tt_isa::isa::Instruction;
use tt_isa::noc::grid::Tensix;
use tt_isa::noc::{Noc0, NocCoord};
use tt_isa::tensix::{self, Core};

use crate::datapath;
use crate::dm::{DataMover, Throttle};
use crate::matmul::{self, Fidelity, SrcRoute};
use crate::program_cache::{ProgramCache, Transition};
use crate::runtime::{self, Kernel, Resident, RoleImages, RunError, Schedule};
use crate::tensor::{self, DramAlloc, DramTensor, Step, TensorError};
use crate::trace::{self, TraceError, TraceId};

mod snapshot;
pub use snapshot::{ReadSnapshot, Snapshot, SNAPSHOT_VERSION};

/// Every baby RISC-V held in reset: what the cleanup write leaves behind, and
/// the resting state between runs.
///
/// Assembled from `Core`'s own bits so it cannot drift from `set_core_reset`.
pub const ALL_BABIES_HELD: u32 = Core::B.soft_reset_mask()
    | Core::T0.soft_reset_mask()
    | Core::T1.soft_reset_mask()
    | Core::T2.soft_reset_mask()
    | Core::NC.soft_reset_mask();

/// Simulated cycles each role may take in the reset program. On silicon the
/// runner's one-second floor applies.
pub(crate) const RESET_BUDGET: u64 = 400_000;

/// How many of a session's units an op runs on ([`Session::set_spread`]).
///
/// Each unit an op runs on costs the host about 5 us an op (its list built, checked and
/// enqueued: `silicon_bench_path::host_time_per_op`), so on many tiles a small op is the
/// host's, and the best tile count differs by workload (card 1, 2026-10-14: the `tt-mnist`
/// transformer fastest on 2 tiles, MNIST on 8). Choosing per op lets a session open every
/// tile and still give a small op only a few.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Spread {
    /// Every unit: what every op did before this setting existed.
    #[default]
    All,
    /// At most this many units.
    Fixed(usize),
    /// One unit for each `share` of the op's work, at least `min` and at most every unit.
    /// The work is output tiles for an element-wise op, input tiles for a reduction, tiles
    /// moved for a copy or a gather, and tile products (`mt * nt * kt`) for a matmul. The
    /// floor matters: a small op on one unit leaves that unit doing every op's fixed cost
    /// alone (the `tt-mnist` transformer at a share of 16, nearly every op on one tile, was
    /// as slow as a one-tile session).
    Work { share: usize, min: usize },
}

/// Tiles of a decode row each job of [`Session::rms_norm`]'s one op divides, at least: every job
/// also reads the row's packed twin, so fewer, wider jobs read it fewer times
/// (`silicon_probe_attention_rows::rms_norm_one_op_against_two`).
pub const RMS_DIVIDE_TILES: usize = 2;

/// The most units [`Session::argmax_row`]'s partials run on: the choice reads one partial a unit,
/// in order, on one unit.
pub const ARGMAX_UNITS: usize = 64;

/// The default of the units a one-tile-row product's weight stream runs on
/// ([`Session::set_thin_stream_count`], `TT_THIN_STREAM_UNITS`): each streams ~7 GB/s,
/// and 64 reach ~450 GB/s dealt a column a unit (Blackhole, card 0,
/// `docs/learnings/silicon-operating-notes.md`, "What GDDR delivers"). Past it, SmolLM2-1.7B's
/// `q|k|v`, `gate|up` and head ran slower on 120 units than on 64 (180 / 383 / 1,051 against 160 /
/// 352 / 1,024 us).
pub const THIN_STREAM_UNITS: usize = 64;

/// [`THIN_STREAM_UNITS`] for a weight stored BF16 (`SrcRoute::TF32_WITH_BF16_B`,
/// [`Session::set_thin_stream_count_bf16`], `TT_THIN_STREAM_UNITS_BF16`): a unit's reads are half
/// the bytes, so more units read together before GDDR saturates. Swept on SmolLM2-1.7B with its
/// weights stored BF16 (card 0, 2026-10-26, `docs/learnings/performance-log.md`, "Re-tuned for BF16
/// weights"): a step at a 32-token prompt 12.89 ms at 64, 12.26 at 80, 12.40 at 88, **11.96 at
/// 96**, 12.21 at 104, 12.32 at 112, 12.21 at 120.
pub const THIN_STREAM_UNITS_BF16: usize = 96;

/// The `K` (tiles) from which a one-tile-row product is a weight stream ([`THIN_STREAM_UNITS`]):
/// with a short `K` each unit's `A` reads and kernel are a larger share, and more units help (the
/// 135M head, `K` = 18 tiles: 308 us on 120 units, 318 on 64).
pub const THIN_STREAM_K_TILES: usize = 32;

/// The default of the most units a product's weight prefetch takes ([`Session::set_weight_prefetch`],
/// [`Session::set_prefetch_units`], `TT_PREFETCH_UNITS`; a streamed product's,
/// [`Session::set_stream_prefetch_units`]): each streams ~7 GB/s, and the ops the prefetch runs under
/// read GDDR too. Re-swept with `down` prefetched (`docs/learnings/performance-log.md`, "`down`
/// prefetched, and the unit counts re-swept"): a SmolLM2-1.7B step is fastest at 32-40 for whole-`K`
/// products and 40 for streamed ones (24 and 56 slower), and 64 stream units ([`THIN_STREAM_UNITS`]).
pub const PREFETCH_UNITS: usize = 40;

/// Where, in a capture, a unit starts reading a product's weights ahead of it
/// ([`Session::set_prefetch_anchor`]; `docs/guide/matmul.md`).
/// [`PrefetchAnchor::Own`] by default: a SmolLM2-1.7B step 16.87 / 18.29 -> 16.79 /
/// 18.20 ms; the 135M's 0.01-0.03 ms slower, ResNet-18 and ViT-Tiny unchanged; `OwnOldest`
/// 17.13 / 18.67 (`docs/learnings/performance-log.md`, "Each unit's own prefetch anchor").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefetchAnchor {
    /// After the last weight-streaming product, on every unit; idle units taken in order.
    Last,
    /// After the last such product the unit itself took part in: a unit that sat out the last
    /// one reads under it and the ops before it too. Idle units taken in order.
    Own,
    /// As [`PrefetchAnchor::Own`], the units idle longest taken first.
    OwnOldest,
}

/// `TT_PREFETCH_ANCHOR`: `last` or `own-oldest` ([`PrefetchAnchor`]); anything else, or nothing,
/// [`PrefetchAnchor::Own`].
fn prefetch_anchor_from_env() -> PrefetchAnchor {
    match std::env::var("TT_PREFETCH_ANCHOR").as_deref() {
        Ok("last") => PrefetchAnchor::Last,
        Ok("own-oldest") => PrefetchAnchor::OwnOldest,
        _ => PrefetchAnchor::Own,
    }
}

/// The `K` (tiles) from which a one-row product packs its `A` ([`Session::set_packed_thin_a`]):
/// every unit's thin `A` reads cost ~0.27 us an entry (64 at `K` = 2048, 256 at 8192), the packing
/// op one read and two writes a tile spread over every unit.
pub const PACKED_A_K_TILES: usize = 32;

/// The most a residency-planned capture's region takes by default (`Session::set_residency`): 96
/// KiB a unit. Each plan takes what it uses, at most what leaves every op of its graph laid out as
/// the plan pass laid it out (`crate::residency::cap`; at a 2048-wide model, 110,464 bytes, past
/// which its products take narrower blocks: `docs/learnings/performance-log.md`, "What an empty
/// persistent region costs the step").
pub const RESIDENCY_REGION: u64 = 96 << 10;

/// A development probe (`docs/guide/matmul.md`, the small ops' cost under a
/// stream): every capture's stream on units `first..first + units` begins with `tiles_per_unit`
/// tiles of a scratch tensor read into a window at the top of `DATA` ([`Session::probe_stream`]'s
/// `READ_RUN`s), queued without a barrier and before anything else, so a replay reads GDDR on those
/// units while its ops run. Meant for units the trace leaves idle (with
/// [`tensor::probe_skip_weight_reads`] nothing prefetches, and a decode step's ops keep to
/// [`THIN_STREAM_UNITS`]); [`Session::end_trace`] reports a unit that also ran an op.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeBackground {
    pub first: usize,
    pub units: usize,
    pub tiles_per_unit: usize,
}

static PROBE_BACKGROUND: std::sync::Mutex<Option<ProbeBackground>> = std::sync::Mutex::new(None);

/// What a [`Session::probe_multicast`] sends: multicasts to the receivers' rectangles, their
/// acknowledgements settled once a strip (`run`, as a product's sender does) or after each request;
/// or a unicast write to each receiver.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeWrites {
    Multicast { run: bool },
    Unicast,
}

/// Where [`Session::probe_row_delivery`] keeps its row on each unit (byte addresses in `DATA`).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowLayout {
    /// A producer's output tiles' slots, each tile's data in row 0.
    pub src: u64,
    /// The row where a unit holds it (the L1 schemes), at the top of `DATA`.
    pub region: u64,
    /// The twin's tiles, where every reader ends with them.
    pub dst: u64,
    /// The twin's slots' bytes.
    pub bytes: u64,
}

/// Set [`ProbeBackground`] (or none), process-wide. Dev-facing: a timing probe, never a result.
#[doc(hidden)]
pub fn probe_background_stream(background: Option<ProbeBackground>) {
    *PROBE_BACKGROUND.lock().unwrap_or_else(|e| e.into_inner()) = background;
}

/// A unit count from the development knob `name` (a positive integer), else `default`.
fn units_from_env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

/// `TT_RESIDENCY_ROWS`: `gddr`, `mcast` or `held:<h>` ([`crate::residency::Rows`]); anything else,
/// or nothing, the default `held:2` ([`crate::residency::HOLDERS`]).
fn residency_rows_from_env() -> crate::residency::Rows {
    use crate::residency::{Rows, HOLDERS};
    match std::env::var("TT_RESIDENCY_ROWS").as_deref() {
        Ok("gddr") => Rows::Gddr,
        Ok("mcast") => Rows::Multicast,
        Ok(v) => v
            .strip_prefix("held:")
            .and_then(|h| h.parse().ok())
            .filter(|&h| h > 0)
            .map_or(Rows::Held(HOLDERS), Rows::Held),
        Err(_) => Rows::Held(HOLDERS),
    }
}

/// The next session's [`Session::claim_thread`] number; zero is no session's.
fn next_serial() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

std::thread_local! {
    /// The session whose open capture this thread's layouts are planned for
    /// ([`Session::claim_thread`]); zero: none yet.
    static CLAIMED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Where a persistent region based at `base` ends: the top of the trace arena for a region above
/// `DATA` ([`Session::set_trace_arena`]), else the top of `DATA`.
fn region_top_of(base: u64) -> u64 {
    if base >= tt_isa::l1::DATA.end {
        tt_isa::l1::TRACE_ARENA.end
    } else {
        tt_isa::l1::DATA.end
    }
}

/// `TT_RESIDENCY_REGION=<bytes>`: a region both residency passes keep whole
/// ([`Session::set_residency_fixed`]).
fn residency_region_from_env() -> Option<u64> {
    std::env::var("TT_RESIDENCY_REGION")
        .ok()
        .and_then(|v| v.parse().ok())
}

fn probing_background() -> Option<ProbeBackground> {
    *PROBE_BACKGROUND.lock().unwrap_or_else(|e| e.into_inner())
}

static PROBE_NORM_TAIL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static NORM_TAILS_FREED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The free-op probe's `norm_tail` (`docs/guide/kernel-fusion.md`):
/// with it on, an RMSNorm of more than one row ([`Session::rms_norm_as`]'s three ops) runs its
/// statistic and leaves out the division and the scale's product. Its result is storage of the
/// result's shape and element type that no op writes. That bounds what folding the tail into one
/// op (or into the statistic) can save. **Timing only: the result's values are garbage.** Resets
/// the count. Process-wide; dev-facing (`burn_tt::probe_free(&["norm_tail"])`).
#[doc(hidden)]
pub fn probe_norm_tail(on: bool) {
    PROBE_NORM_TAIL.store(on, std::sync::atomic::Ordering::SeqCst);
    NORM_TAILS_FREED.store(0, std::sync::atomic::Ordering::SeqCst);
}

/// How many norms' tails [`probe_norm_tail`] has left out since it was last set.
#[doc(hidden)]
pub fn probe_norm_tail_count() -> u64 {
    NORM_TAILS_FREED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The widest row, in tiles, whose statistic and its apply run as one op
/// ([`tensor::row_statistic_apply`], [`row_stat_apply_fits`]): every job of the op reads its tile
/// row's tiles for the statistic, so a wide row would be read once a job.
pub const ROW_STAT_APPLY_TILES: usize = 8;

/// Whether rows of `[rows, cols]` take [`tensor::row_statistic_apply`] (with
/// [`row_stat_apply`] on): one tile row (a decode step's heads, `rows <= 32`) of 2 to
/// `32 ROW_STAT_APPLY_TILES` columns. A decode row of a packed width takes `tensor::rms_divide`
/// first.
pub fn row_stat_apply_fits(rows: usize, cols: usize) -> bool {
    (1..=32).contains(&rows) && (2..=32 * ROW_STAT_APPLY_TILES).contains(&cols)
}

/// [`row_stat_apply`]: 0 unread, 1 on, 2 off.
static ROW_STAT_APPLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether a small multi-row statistic and its apply run as one op
/// ([`tensor::row_statistic_apply`]: `Session::rms_norm_as`, `Session::l2_clip`): on
/// (`docs/learnings/performance-log.md`: Inkling 2 Mini -1.22% one card; two -1.17%, Qwen3.5-4B -1.7%).
/// Off only through [`set_row_stat_apply`], for gates comparing against the statistic and the
/// element-wise ops after its barrier. burn-tt reads it too, to route a multi-row norm to the
/// session.
pub fn row_stat_apply() -> bool {
    ROW_STAT_APPLY.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set [`row_stat_apply`] for this process: gates compare the two paths.
#[doc(hidden)]
pub fn set_row_stat_apply(on: bool) {
    ROW_STAT_APPLY.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// A negative control of [`tensor::row_statistic_apply`] for gates ([`probe_row_stat_apply`]).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowStatProbe {
    /// The op as built.
    Off,
    /// The statistic programmed for the tile row's first row group alone (rows 0 to 3): the
    /// other rows are divided or multiplied by what `Dst` held there, not their statistic.
    FirstRows,
    /// `gamma` left out: the unscaled result.
    SkipGamma,
    /// A grouped statistic ([`tensor::row_statistic_apply_grouped`]) taken from every row's first
    /// group, for every group: each group's result is the first group's, normalised and scaled
    /// by its own `gamma`, written where the group lies.
    FirstGroup,
}

static PROBE_ROW_STAT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Make [`tensor::row_statistic_apply`] wrong on purpose ([`RowStatProbe`]), for a gate's negative
/// control. Process-wide; gates only.
#[doc(hidden)]
pub fn probe_row_stat_apply(probe: RowStatProbe) {
    let v = match probe {
        RowStatProbe::Off => 0,
        RowStatProbe::FirstRows => 1,
        RowStatProbe::SkipGamma => 2,
        RowStatProbe::FirstGroup => 3,
    };
    PROBE_ROW_STAT.store(v, std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn probing_row_stat() -> RowStatProbe {
    match PROBE_ROW_STAT.load(std::sync::atomic::Ordering::Relaxed) {
        1 => RowStatProbe::FirstRows,
        2 => RowStatProbe::SkipGamma,
        3 => RowStatProbe::FirstGroup,
        _ => RowStatProbe::Off,
    }
}

static REPAIR_VIEWS_IN_PLACE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The negative control of copy on repair (`step312_split_row`): with it on, a view whose
/// padding an op needs zero (`Session::meet`) is filled in place like a tensor that owns its
/// slots, instead of a copy, so a read view's repair writes its parent's datums past the view
/// (`tensor::DramTensor::read_view`). **Corrupts the parent.** Process-wide; a gate's control.
#[doc(hidden)]
pub fn probe_repair_views_in_place(on: bool) {
    REPAIR_VIEWS_IN_PLACE.store(on, std::sync::atomic::Ordering::SeqCst);
}

static PROBE_ROW_MISROUTE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The negative control of [`Session::probe_row_delivery`]: with it on, each reader of a
/// [`RowScheme::Held`](crate::residency::RowScheme::Held) row reads from the next reader after
/// its holder instead, which holds nothing unless it is a holder too. Process-wide; dev-facing.
#[doc(hidden)]
pub fn probe_row_misroute(on: bool) {
    PROBE_ROW_MISROUTE.store(on, std::sync::atomic::Ordering::SeqCst);
}

static PROBE_SHARE_OUTPUTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The negative controls of [`Session::set_scratch_sharing`]. 1: a planned capture's outputs may lie in
/// other traces' scratch, as if its plan did not say they outlive it. 2: and such a capture is kept and
/// replayed over. 0: off.
/// Process-wide; dev-facing.
#[doc(hidden)]
pub fn probe_share_outputs(how: u32) {
    PROBE_SHARE_OUTPUTS.store(how, std::sync::atomic::Ordering::SeqCst);
}

static PROBE_PAUSE_UNREBASED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control (`docs/guide/traced-execution.md`): with it on, a paused capture
/// ([`Session::paused`]) goes on without moving its barrier targets and generations past what
/// ran while it was paused, so its replay waits for barriers and generations it does not reach.
/// Process-wide; dev-facing.
#[doc(hidden)]
pub fn probe_pause_unrebased(on: bool) {
    PROBE_PAUSE_UNREBASED.store(on, std::sync::atomic::Ordering::SeqCst);
}

static PROBE_PROFILED_MEASUREMENT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control (roadmap Track 2 follow-ups, H14): with it on, a measured block choice
/// ([`Session::measure_product`]) times its candidates with the profile mode still stamping
/// ([`Session::unprofiled`] does not suspend it), as before 2026-10-31. Process-wide; dev-facing.
#[doc(hidden)]
pub fn probe_profiled_measurement(on: bool) {
    PROBE_PROFILED_MEASUREMENT.store(on, std::sync::atomic::Ordering::SeqCst);
}

static PROBE_STALE_B: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A negative control (`docs/guide/matmul.md`):
/// with it on, a captured product reads its `B` ahead even where the capture allocated or wrote
/// that `B` in place, so a prefetch can read it before it is written. Process-wide; dev-facing.
#[doc(hidden)]
pub fn probe_stale_b(on: bool) {
    PROBE_STALE_B.store(on, std::sync::atomic::Ordering::SeqCst);
}

fn probing_stale_b() -> bool {
    PROBE_STALE_B.load(std::sync::atomic::Ordering::Relaxed)
}

/// A read ahead's cap under [`Session::set_column_weights`]: one 16 KiB request in flight. A
/// 1.7B decode step (card 1, `docs/guide/matmul.md`, measured with the
/// since-retired two-copy layout, whose reads ahead came in the same pieces): 11.14 / 12.17 ms at
/// the default cap of 2, 10.62 / 11.63 at 1 (`1793662331`, `1793662552`).
pub const WEIGHT_LAYOUT_PREFETCH_CAP: u32 = 1;

/// The read-ahead cap a B mover is given at start: `TT_PREFETCH_CAP` where set (`dm::DataMover`
/// reads it), else [`WEIGHT_LAYOUT_PREFETCH_CAP`] where weights are read ahead in large pieces
/// (weights laid by column), else the mover's own.
fn prefetch_cap(large_pieces: bool) -> Option<u32> {
    match std::env::var("TT_PREFETCH_CAP")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        Some(cap) => Some(cap),
        None => large_pieces.then_some(WEIGHT_LAYOUT_PREFETCH_CAP),
    }
}

static PROBE_BUSY_TOPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A negative control (as [`probe_stale_b`]): with it on, a `BUSY_PREFETCH` list moves all the way
/// to its unit's own anchor ([`PrefetchAnchor::Own`]) whatever the ops between planned, so it can
/// read into `DATA` an op between still uses. Process-wide; dev-facing.
#[doc(hidden)]
pub fn probe_busy_ignore_tops(on: bool) {
    PROBE_BUSY_TOPS.store(on, std::sync::atomic::Ordering::SeqCst);
}

static REPLAY_WALK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// `TT_PROBE_REPLAY_WALK=1`: every replay of a segmented trace walks its programs' records, as
/// before they were kept ([`crate::program_cache::ProgramCache::settle`]): an A/B's other arm.
fn replay_walk() -> bool {
    *REPLAY_WALK.get_or_init(|| std::env::var("TT_PROBE_REPLAY_WALK").is_ok_and(|v| v == "1"))
}

static CHECK_REPLAY_RECORDS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(cfg!(debug_assertions));

/// Check every replay whose program records are put back whole against the walk it stands for, unit
/// by unit, and refuse it by name where they differ. On in debug builds and with
/// `TT_CHECK_REPLAY_RECORDS=1`; a gate turns it on.
#[doc(hidden)]
pub fn check_replay_records(on: bool) {
    CHECK_REPLAY_RECORDS.store(on, std::sync::atomic::Ordering::SeqCst);
}

fn checking_replay_records() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    CHECK_REPLAY_RECORDS.load(std::sync::atomic::Ordering::Relaxed)
        || *ENV.get_or_init(|| std::env::var("TT_CHECK_REPLAY_RECORDS").is_ok_and(|v| v == "1"))
}

static PROBE_WRONG_RECORDS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A gate's negative control (`step354_program_segments`): the records kept of a segmented trace's
/// replay are wrong, which [`check_replay_records`] must catch. Process-wide.
#[doc(hidden)]
pub fn probe_wrong_replay_records(on: bool) {
    PROBE_WRONG_RECORDS.store(on, std::sync::atomic::Ordering::SeqCst);
}

static PROBE_SKIP_RESTORE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A gate's negative control (`step226_paged_programs`, the simulator only): replays restore no
/// program another trace's took the room of, so they run whatever lies at their addresses.
/// Process-wide; never on silicon, where a stale program can hang a core.
#[doc(hidden)]
pub fn probe_skip_restore(on: bool) {
    PROBE_SKIP_RESTORE.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// The longest piece of a stored trace cut into pieces (`Session::place_pieces`): 8 MiB, so a
/// unit's 60-73 MB stream at 1,024-row chunks takes ~9 `CALL` lists of a mover's 16 queue slots.
pub const TRACE_PIECE_BYTES: u64 = 8 << 20;

static PROBE_CORRUPT_STORE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A gate's negative control (`step226_paged_programs`, the simulator only): traces captured from
/// here on keep zeros in GDDR for their programs' words, so a mover restore puts back zeros.
/// Process-wide; never on silicon, where a wrong program can hang a core.
#[doc(hidden)]
pub fn probe_corrupt_program_store(on: bool) {
    PROBE_CORRUPT_STORE.store(on, std::sync::atomic::Ordering::SeqCst);
}

static PROBE_SKIP_STREAM_RESTORE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

static PROBE_UNFENCED_STORE: AtomicBool = AtomicBool::new(false);

/// A gate's negative control (`step354_program_segments`, the simulator only): from here on a trace's
/// first replay queues its units' program copies without first ordering them after the op that
/// stored the trace (`Session::queue_replay`), as before 2026-12-22.
#[doc(hidden)]
pub fn probe_unfenced_store(on: bool) {
    PROBE_UNFENCED_STORE.store(on, Ordering::Relaxed);
}

/// A gate's negative control (`step354_program_segments`, the simulator only): captures from here
/// on that begin program segments ([`Session::set_program_segments`]) put no program copy in their
/// streams, so a replay runs whatever an earlier segment's programs left at the addresses.
/// Process-wide; never on silicon, where a wrong program can hang a core.
#[doc(hidden)]
pub fn probe_skip_stream_restore(on: bool) {
    PROBE_SKIP_STREAM_RESTORE.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// [`probe_unrepaired`]: a measurement inside a capture runs beside the capture's programs.
pub const UNREPAIRED_ROOM: u8 = 1;
/// [`probe_unrepaired`]: a measured candidate may begin program segments.
pub const UNREPAIRED_SEGMENTS: u8 = 2;
/// [`probe_unrepaired`]: a capture scattered in a cleared cache is refused again.
pub const UNREPAIRED_SCATTERED: u8 = 4;
static PROBE_UNREPAIRED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// A gate's negative controls (`step245_measured_block`, `step354_program_segments`): from here on
/// the repairs named (`UNREPAIRED_ROOM | ..`) are off. Process-wide.
#[doc(hidden)]
pub fn probe_unrepaired(which: u8) {
    PROBE_UNREPAIRED.store(which, Ordering::SeqCst);
}

fn unrepaired(which: u8) -> bool {
    PROBE_UNREPAIRED.load(Ordering::Relaxed) & which != 0
}

static PROBE_VERIFY_ASIDE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static PROGRAMS_VERIFIED: AtomicU64 = AtomicU64::new(0);

/// Read back every program a measurement set aside once it is put back, and compare its words, in
/// a release build too (a debug build always does). Returns how many have been compared so far.
#[doc(hidden)]
pub fn probe_verify_aside(on: bool) -> u64 {
    PROBE_VERIFY_ASIDE.store(on, Ordering::SeqCst);
    PROGRAMS_VERIFIED.load(Ordering::Relaxed)
}

static PROBE_FLIP_STAGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A gate's negative control (`step307_trace_store_dma`, the simulator only): traces stored from
/// here on by the card's DMA have their first byte flipped in the staging ring after it is
/// encoded, so what lands in GDDR is not what the BAR would have written. Process-wide; never
/// on silicon, and never replayed.
#[doc(hidden)]
pub fn probe_flip_staged_store(on: bool) {
    PROBE_FLIP_STAGED.store(on, std::sync::atomic::Ordering::SeqCst);
}

static PROBE_SPACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A development probe (`docs/guide/l1-residency.md`, the space audit): every
/// capture prints, as it ends, what its ops take of the three things that bound a trace -- a
/// unit's `DATA` arena, its program cache and the stream in GDDR -- by op, and how many of its ops
/// are alike ([`Session::space_report`]). Process-wide; dev-facing.
#[doc(hidden)]
pub fn probe_space_report(on: bool) {
    PROBE_SPACE.store(on, std::sync::atomic::Ordering::SeqCst);
}

fn probing_space() -> bool {
    PROBE_SPACE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Move unit `u`'s [`ProbeBackground`] reads, put at the front of its stream, to just after the
/// last op it ran in `capture` (a step's first ops may reach every unit), so they run under the
/// ops after it rather than hold that op up; the op records and `PAIR_CALL` positions follow.
fn relocate_probe_background(capture: &mut trace::Capture, u: usize) {
    let n = capture.units[u].probe_entries;
    let last = capture
        .ops
        .iter()
        .map(|op| &op.entries[u])
        .filter(|r| !r.is_empty())
        .map(|r| r.end)
        .max()
        .unwrap_or(0);
    if n == 0 || last <= n {
        return;
    }
    eprintln!(
        "probe background: unit {u} also ran {} entries of ops; its reads follow them",
        last - n
    );
    capture.move_block(u, 0..n, last);
}

/// Where unit `u`'s `BUSY_PREFETCH` list `block` moves to in `capture`: `last`, the unit's stream
/// length after the last weight-streaming product (the product's plan checked that every op on
/// the unit since planned `DATA` below the ring the list reads into), or, with an older own
/// anchor `own` ([`PrefetchAnchor::Own`]), the earliest op boundary from `own` on after which
/// every op on the unit did too: an op whose layout is unknown or reaches the ring keeps the list
/// after it.
fn busy_start(
    capture: &trace::Capture,
    u: usize,
    block: &std::ops::Range<usize>,
    own: usize,
    last: usize,
) -> usize {
    if own >= last {
        return last;
    }
    if PROBE_BUSY_TOPS.load(std::sync::atomic::Ordering::Relaxed) {
        return own;
    }
    // The ring's first slot, from the list's own `GATHER` records.
    let Some(b_at) = capture.units[u].stream[block.clone()]
        .iter()
        .filter(|e| e[0] == tt_isa::dm::record::GATHER)
        .map(|e| u64::from(e[3]))
        .min()
    else {
        return last;
    };
    capture
        .ops
        .iter()
        .filter(|op| {
            let r = &op.entries[u];
            r.start < r.end && r.start >= own && r.end <= last
        })
        .filter(|op| op.l1_top == 0 || op.l1_top > b_at)
        .map(|op| op.entries[u].end)
        .fold(own, usize::max)
}

/// Where unit `u`'s list read ahead, `list` (its entries), bound for `to` in its stream, goes under
/// [`Session::set_read_ahead_early`]: to just before the unit's arrival at the barrier of the op
/// that ends at `to`, if that is the entry before `to` and no other unit of that op touches the L1
/// the list's reads land in (`barriers::landing`, `barriers::others_touch_l1`); otherwise `to`.
fn early_start(
    capture: &trace::Capture,
    u: usize,
    list: &[[u32; 8]],
    to: usize,
    coords: &[(u8, u8)],
) -> usize {
    let stream = &capture.units[u].stream;
    // An arrival, not a wait for a barrier the unit sat out.
    let arrival = |e: &[u32; 8]| e[0] == tt_isa::dm::op::BARRIER && e[4] == 0;
    let Some(at) = to.checked_sub(1).filter(|&at| arrival(&stream[at])) else {
        return to;
    };
    let Some(k) = capture
        .ops
        .iter()
        .position(|op| op.entries[u].start < to && op.entries[u].end == to)
    else {
        return to;
    };
    let Some(ring) = crate::barriers::landing(list) else {
        return to;
    };
    if crate::barriers::others_touch_l1(capture, k, u, ring.clone(), coords) {
        return to;
    }
    at
}

/// The tiles a [`ProbeBackground`] unit reads a `READ_RUN`: 532 KB of `DATA`'s top.
const PROBE_BACKGROUND_WINDOW: usize = 128;

/// How [`Session::probe_stream`] deals a tensor's tiles over its units.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamOrder {
    /// Unit `u` reads columns `u, u + units, ..`, each down its tile rows: how an `m = 1`
    /// product deals its `B`, a column a job.
    Columns,
    /// Each unit reads one contiguous share of the tiles, row-major: consecutive tiles, so
    /// consecutive channels.
    Rows,
}

impl Spread {
    /// The units an op with `work` (as [`Spread::Work`] counts it) runs on, of `units`.
    pub fn units_for(self, work: usize, units: usize) -> usize {
        let n = units.max(1);
        match self {
            Spread::All => n,
            Spread::Fixed(k) => k.clamp(1, n),
            Spread::Work { share, min } => work.div_ceil(share.max(1)).max(min).clamp(1, n),
        }
    }
}

/// Tiles of `t`, the unit [`Spread::Work`] counts in.
fn tiles_of(t: &DramTensor) -> usize {
    let [r, c] = t.grid();
    r * c
}

/// What [`tensor::fill_pad`] of `t` touches: its edge tiles read, filled and written back in
/// place; nothing when it has no ragged edge (no jobs).
fn fill_pad_desc(t: &DramTensor) -> crate::graph::OpDesc {
    match t.rows % 32 != 0 || t.cols % 32 != 0 {
        true => crate::graph::OpDesc::new("fill_pad", [t], [t]),
        false => crate::graph::OpDesc::new("fill_pad", [], []),
    }
}

/// Which of this chip's Tensix tiles a session computes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileChoice {
    /// This one, or an error if the chip does not have it.
    Exactly(u8, u8),
    /// The first surviving tile in translated order (lowest column, then row).
    First,
    /// The first `n` surviving tiles, row by row (`grid::Tensix::tiles`), or
    /// an error if the chip has fewer.
    Count(usize),
    /// Every surviving tile.
    All,
    /// A rectangle of the grid: the first `cols` surviving tiles of each of the first `rows` tile
    /// rows, row by row, so the session's units are a `rows x cols` grid
    /// (`crate::tile_op::distribute::grid_of`; roadmap W2's multicast products). An error if the
    /// chip has fewer, or if any of them is wedged: a hole would break the grid.
    Rect { cols: usize, rows: usize },
}

/// Why a session could not be opened.
#[derive(Debug)]
pub enum SessionError {
    Transport(TransportError),
    /// The requested tile is fused off (or never existed) on this chip.
    NoSuchTile {
        x: u8,
        y: u8,
        columns: Vec<u8>,
    },
    /// More tiles were asked for than this chip has.
    TooFewTiles {
        asked: usize,
        have: usize,
    },
    /// The reset program did not run.
    Reset(RunError),
    /// Fewer tiles than asked for came out of reset; the rest are wedged
    /// ([`RunError::Wedged`]) and need a board reset.
    TooFewHealthy {
        asked: usize,
        healthy: usize,
        wedged: Vec<(u8, u8)>,
    },
    /// `TT_MATH` named no math mode (`sfpu::approx::MathMode`).
    Math(String),
    /// Another descriptor -- another process, or another session in this one
    /// -- holds the card ([`tt_kmd::Kmd::lock_card`]).
    CardBusy {
        card: u16,
    },
    /// A setting of a retired path is set ([`refuse_retired_settings`]): refused with what
    /// replaced it rather than ignored.
    Retired(String),
}

/// Settings of session paths that were removed: refused at [`Session::open`] with what
/// replaces them rather than ignored, so a script that still sets one learns why it no longer
/// does anything. `get` reads a variable, as `std::env::var` does.
pub fn refuse_retired_settings(get: impl Fn(&str) -> Option<String>) -> Result<(), SessionError> {
    if let Some(value) = get("TT_WEIGHT_LAYOUT") {
        return Err(SessionError::Retired(format!(
            "TT_WEIGHT_LAYOUT={value}: X9's two-copy weight layout was retired on 2026-11-06 (it \
             held every streamed weight twice, GDDR that grows with the model); stored weights are \
             laid by column by default (TT_WEIGHT_COLUMNS), one copy; unset it"
        )));
    }
    if let Some(value) = get("TT_SUB_TRACES") {
        return Err(SessionError::Retired(format!(
            "TT_SUB_TRACES={value}: layer sub-traces were retired on 2026-11-06 (opt-in and \
             0.15 ms a 1.7B step slower; their firmware went for the B mover's room, \
             docs/learnings/failed-approaches.md); a trace is stored whole; unset it"
        )));
    }
    Ok(())
}

impl From<TransportError> for SessionError {
    fn from(e: TransportError) -> Self {
        SessionError::Transport(e)
    }
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SessionError::Transport(e) => write!(f, "{e}"),
            SessionError::NoSuchTile { x, y, columns } => write!(
                f,
                "({x},{y}) is not a Tensix tile on this chip: it has {} Tensix columns, \
                 so X must be one of {columns:?}",
                columns.len()
            ),
            SessionError::TooFewTiles { asked, have } => write!(
                f,
                "{asked} Tensix tiles asked for, and this chip has {have}"
            ),
            SessionError::CardBusy { card } => write!(
                f,
                "card {card} is in use by another process, or another session in this one"
            ),
            SessionError::Reset(e) => write!(f, "resetting the tile: {e}"),
            SessionError::Retired(why) => write!(f, "{why}"),
            SessionError::TooFewHealthy {
                asked,
                healthy,
                wedged,
            } => write!(
                f,
                "{asked} Tensix tiles asked for, and only {healthy} came out of reset: \
                 {wedged:?} are wedged, which software cannot clear; reset the board \
                 (`tt-smi -r`, or a power cycle)"
            ),
            SessionError::Math(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for SessionError {}

/// Try `candidates` in order until `want` of them pass `probe`, returning
/// those that passed and those that did not. `probe` says whether a tile came
/// out of reset (`Ok(false)`: wedged, skipped); its error ends the search.
fn healthy_tiles<C: Copy, E>(
    candidates: &[C],
    want: usize,
    mut probe: impl FnMut(C) -> Result<bool, E>,
) -> Result<(Vec<C>, Vec<C>), E> {
    let (mut good, mut bad) = (Vec::new(), Vec::new());
    for &c in candidates {
        if good.len() == want {
            break;
        }
        if probe(c)? {
            good.push(c);
        } else {
            bad.push(c);
        }
    }
    Ok((good, bad))
}

/// This chip's Tensix grid, asked of the ARC.
///
/// Touches only the ARC tile, whose coordinate means the same thing whether or
/// not translation is on, so it is safe before anything else is known. On the
/// simulator, [`Tensix::FULL`]: ttsim models an unharvested chip (row 35) and no
/// telemetry.
pub fn tensix_grid<T: Transport>(dev: &mut Device<T>) -> Result<Tensix, TransportError> {
    if dev.transport().is_simulated() {
        return Ok(Tensix::FULL);
    }
    let w = dev.alloc_window(WindowKind::TwoMib)?;
    dev.tensix_grid(&w)
}

/// Hold every core on `tile` and pulse its Tensix backend, leaving the backend
/// released and the cores held.
///
/// Holding the cores alone is not enough: a program that hangs the coprocessor
/// leaves the backend stuck after its core is stopped. Entering reset aborts
/// in-flight unpacker and packer work, resets `Src` bank ownership, zeroes
/// `Src`'s data and the THCON configuration (`SoftReset.md`). The Matrix and
/// Vector Units' own bit is only ever cleared here, as setting it is undefined
/// ([`tensix::BACKEND_PULSE_MASK`]): the Vector Unit's state is
/// [`reset_thread_state`]'s to set. `Dst` survives it. A no-op on the simulator
/// (row 16).
pub fn reset_tile<T: Transport>(
    dev: &mut Device<T>,
    tile: NocCoord<Noc0>,
) -> Result<(), TransportError> {
    if dev.transport().is_simulated() {
        return Ok(());
    }
    let w = dev.alloc_window(WindowKind::TwoMib)?;
    dev.write32(
        &w,
        tile,
        tensix::SOFT_RESET_0,
        ALL_BABIES_HELD | tensix::BACKEND_PULSE_MASK,
    )?;
    dev.write32(&w, tile, tensix::SOFT_RESET_0, ALL_BABIES_HELD)
}

/// Zero `Config` and all three threads' per-thread state on `tile`
/// ([`datapath::thread_state_reset`]), and put the Vector Unit's configuration at
/// its reset values ([`datapath::vector_unit_reset`]). A no-op on the simulator,
/// which starts every run from zero and refuses parts of the program (rows 36 and
/// 49).
pub fn reset_thread_state<T: Transport>(
    dev: &mut Device<T>,
    tile: NocCoord<Noc0>,
    images: &RoleImages<'_>,
) -> Result<(), RunError> {
    if dev.transport().is_simulated() {
        return Ok(());
    }
    let program = datapath::thread_state_reset();
    // Thread 0 first releases anything a failed kernel left blocked on a
    // semaphore, which the backend pulse does not (row 65); otherwise thread 1
    // or 2's reset would queue behind it forever.
    let first = [datapath::release_semaphores(), program.clone()].concat();
    // The three threads share one Vector Unit: the math role, whose programs it is, resets it. Its
    // PRNG too, from a fixed seed (the Matrix Unit's are seeded by the same write): what draws from
    // it without a seed of its own (`Session::hardware_round`) starts a session where every other did.
    let second = [
        crate::prng::seed_program(0).to_vec(),
        program.clone(),
        datapath::vector_unit_reset(),
    ]
    .concat();
    // And the role cores, before pushing anything, release from the RISC-V
    // side a semaphore their own thread is blocked on: thread 0's reset could
    // not, queued behind the block (`mailbox::UNWEDGE`).
    let kernel = Kernel {
        dump_rows: 0,
        unwedge: true,
        ..Kernel::new([&first, &second, &program], Schedule::InOrder)
    };
    // The reset program is a few hundred instructions on an idle tile: a role
    // that does not finish it is blocked on state a failed run left behind,
    // and no host access gets it moving again (the hazard table).
    runtime::run(dev, tile, images, &kernel, RESET_BUDGET)
        .map(|_| ())
        .map_err(|e| wedged_if_stuck(e, tile))
}

/// Roles that all timed out are a wedged tile ([`RunError::Wedged`]).
fn wedged_if_stuck(e: RunError, tile: NocCoord<Noc0>) -> RunError {
    match e {
        RunError::Roles(stuck)
            if stuck
                .iter()
                .all(|(_, _, e)| matches!(e, WaitError::TimedOut { .. })) =>
        {
            RunError::Wedged {
                tile: (tile.x(), tile.y()),
                roles: stuck.into_iter().map(|(_, core, _)| core).collect(),
            }
        }
        e => e,
    }
}

/// The per-thread reset, then the roles started resident: what a tile needs
/// after the backend pulse. A tile that does not come back is
/// [`RunError::Wedged`].
pub fn restart_roles<T: Transport>(
    dev: &mut Device<T>,
    tile: NocCoord<Noc0>,
    images: &RoleImages<'_>,
) -> Result<Resident<Noc0>, RunError> {
    reset_thread_state(dev, tile, images)?;
    Resident::start(dev, tile, images, RESET_BUDGET).map_err(|e| wedged_if_stuck(e, tile))
}

/// Release a thread stuck on a Matrix Unit instruction starved of `Src` (X5b):
/// such an instruction waits for its banks by itself, and the backend pulse
/// hands them all to the unpackers, so it outlives the pulse and its thread
/// takes nothing more. Thread 0 runs [`datapath::src_feeder`] -- four plain
/// `UNPACR`s, one into each bank of each `Src` -- which gives the instruction
/// its banks; then the pulse again, which takes them back. Returns whether the
/// feeding run finished: the stuck thread, if it was one, ran on.
pub fn unwedge_tile<T: Transport>(
    dev: &mut Device<T>,
    tile: NocCoord<Noc0>,
    images: &RoleImages<'_>,
) -> Result<bool, RunError> {
    reset_tile(dev, tile)?;
    let feeder = datapath::src_feeder();
    let nothing = Vec::new();
    // In order: the feeding thread first, then the others with nothing to run
    // -- each finishes only once the instruction ahead of it in its thread has.
    let kernel = Kernel {
        dump_rows: 0,
        unwedge: true,
        ..Kernel::new([&feeder, &nothing, &nothing], Schedule::InOrder)
    };
    let fed = runtime::run(dev, tile, images, &kernel, RESET_BUDGET).is_ok();
    reset_tile(dev, tile)?;
    Ok(fed)
}

/// `A[m,k] @ B[k,n]`, row-major, on `tile`, in as many runs as it takes
/// ([`matmul::matmul_chunked`]), each preceded by the tile reset
/// ([`reset_tile`], [`reset_thread_state`]) so no run inherits another's state.
#[allow(clippy::too_many_arguments)]
pub fn matmul_on<T: Transport>(
    dev: &mut Device<T>,
    tile: NocCoord<Noc0>,
    images: &RoleImages<'_>,
    a: &[f32],
    b: &[f32],
    mkn: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    budget: u64,
) -> Result<Vec<f32>, RunError> {
    matmul::matmul_chunked(a, b, mkn, route, fidelity, |a, b, mkn| {
        reset_tile(dev, tile)?;
        reset_thread_state(dev, tile, images)?;
        matmul::matmul(dev, tile, images, a, b, mkn, route, fidelity, budget)
    })
}

/// Host-side ownership region and batch counts since opening.
#[derive(Clone, Debug, Default)]
pub struct DataflowStats {
    pub regions: u64,
    pub batches: u64,
    /// Slot reuses that waited only for the earlier batch's pack, so the
    /// gather overlapped NC writing it out.
    pub pack_waits: u64,
    /// Slot reuses that waited for NC's release: the gather lands on what an
    /// earlier scatter reads, or its footprint is not modelled.
    pub release_waits: u64,
    /// Packets of standalone transfers (no kernel): B reads, NC writes.
    pub transfer_packets: u64,
}

/// A best-effort snapshot; input/output are received and consumed page counts.
/// Waits are ordered B, T0, T1, T2, NC. Counts wrap modulo 2^16.
#[derive(Clone, Debug, Default)]
pub struct DataflowProgress {
    pub input: [u16; 2],
    pub output: [u16; 2],
    pub abort: u32,
    pub roles: [u32; 3],
    pub waits: [u32; 5],
}

/// How [`Session::matmul_dram_batched_with`] lays out its left operand and
/// output when a product's `m` is not whole tiles.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BatchedLayout {
    /// `a` holds a block per whole tile rows already (a previous product's
    /// output left unstacked): each left block starts on a tile row and the
    /// rows to the next block are its own, whatever they hold -- they are `M`,
    /// so they only make output rows that are not read. Never gathered.
    pub lhs_padded: bool,
    /// The output is the stacked `[batch m, n]`; otherwise `[batch mt 32, n]`,
    /// product `i` from tile row `i mt`, its tail rows the products of the left
    /// block's tail rows.
    pub stacked: bool,
}

impl BatchedLayout {
    /// The products stacked, every operand gathered as it needs.
    pub const STACKED: BatchedLayout = BatchedLayout {
        lhs_padded: false,
        stacked: true,
    };
}

/// What [`Session::finish_deferred`] owes ([`Session::defer_sync`]).
#[derive(Clone, Debug)]
enum Deferred {
    /// A submission's sync (batching off, or the profile mode's bare profile).
    Sync,
    /// A profiled op's sync and collection.
    Op,
    /// A profiled replay's sync and timing.
    Replay {
        start: std::time::Instant,
        restored: (u64, u64),
        host: Box<crate::profile_mode::replays::ReplayHost>,
    },
}

/// How many captures in turn may be refused for what outlived them ([`TraceError::Outlived`]) before one
/// shares nothing.
const OUTLIVED_CAPTURES: u32 = 3;

/// A chip opened for compute on one or more Tensix tiles, in the order the
/// module documentation gives.
pub struct Session<T: Transport> {
    dataflow: DataflowStats,
    dev: Device<T>,
    units: Vec<Unit>,
    grid: Tensix,
    images: RoleImages<'static>,
    /// Every run's phases since the last [`Session::take_profile`].
    /// Whether GDDR matmuls double-buffer their blocks so a unit's moves
    /// overlap its kernels (`Session::set_pipeline`, checklist 9.15). On by
    /// default.
    pipeline: bool,
    /// How many units an op runs on ([`Session::set_spread`]).
    spread: Spread,
    /// [`Session::set_capture_spread`].
    capture_spread: Option<Spread>,
    matmul_k_block_limit: Option<std::num::NonZeroUsize>,
    /// [`Session::set_thin_matmul_reads`].
    thin_matmul_reads: bool,
    /// [`Session::set_packed_thin_a`].
    packed_thin_a: bool,
    /// [`Session::set_stacked_a`].
    stacked_a: bool,
    /// [`Session::set_packed_rms`].
    packed_rms: bool,
    /// [`Session::set_rms_divide`].
    rms_divide: bool,
    /// [`Session::set_prefetch_keeps_units`].
    prefetch_keeps_units: bool,
    /// [`Session::set_packed_twins`].
    packed_twins_on: bool,
    /// [`Session::set_barrier_release`].
    barrier_release: bool,
    /// [`Session::set_weight_stream`].
    weight_stream: bool,
    /// [`Session::set_split_barriers`].
    split_barriers: bool,
    /// [`Session::set_barrier_prune`].
    barrier_prune: bool,
    /// What the last capture's pruning did ([`Session::last_barrier_prune`]).
    last_prune: Option<Result<crate::barriers::Pruned, String>>,
    /// [`Session::set_follow_runs`].
    follow_runs: bool,
    /// The last element-wise op's output in a capture, its tiles and the units its runs went to:
    /// what an element-wise op reading it next follows ([`Session::set_follow_runs`]).
    last_runs: Option<(tensor::Placement, usize, usize)>,
    /// The leader's release rectangles (`dm::BARRIER_RECTS`, [`release_rects`]): `None` where
    /// the units need more than `BARRIER_RECTS_MAX`, and barriers poll.
    release_rects: Option<Vec<(u32, u32)>>,
    /// One-row element-wise results and their packed twins ([`Session::set_packed_twins`]), by
    /// the result's placement: dropped when the result is freed or written in place.
    twins: Vec<(tensor::Placement, DramTensor)>,
    /// Constants' packed twins (`tensor::row_twins`): a product's one-row `A` that a capture
    /// neither made nor wrote, packed once outside it ([`Session::constant_twin`]); each also in
    /// `twins`. By the operand, then its twin.
    constant_twins: Vec<(DramTensor, DramTensor)>,
    /// Constants' twins whose operand was written in place while a trace holds the twin: no
    /// operand's twin until [`Session::refresh_twins`] packs the new row into it again, before
    /// the next replay or capture (a replay reads it as the capture did).
    stale_twins: Vec<(DramTensor, DramTensor)>,
    /// Constants' twins whose operand a later capture writes in place (a training step's update):
    /// packed again before every replay, while a trace holds them, and no operand's twin again.
    volatile_twins: Vec<(DramTensor, DramTensor)>,
    /// The constants' twins the capture in progress made or read: an in-place write of their
    /// operand in it fails it ([`Session::drop_twin`]).
    capture_twins: Vec<tensor::Placement>,
    /// [`Session::set_streamed_k`].
    streamed_k: bool,
    /// [`Session::set_weight_prefetch`].
    weight_prefetch: bool,
    /// [`Session::set_prefetch_units`].
    prefetch_units: usize,
    /// [`Session::set_stream_prefetch`].
    stream_prefetch: bool,
    /// [`Session::set_softmax_mode`].
    softmax_mode: crate::softmax::Mode,
    /// [`Session::set_block_stream`].
    block_stream: tensor::BlockStream,
    /// [`Session::set_operand_reuse`].
    reuse: tensor::Reuse,
    /// [`Session::probe_block_scores`].
    block_scores: Option<BlockScores>,
    /// FLOPs the products queued since the last captured op was recorded build
    /// ([`trace::OpCost::flops`]).
    pending_flops: u64,
    /// [`Session::pending_flops`] times each product's phases ([`trace::OpCost::flop_phases`]).
    pending_flop_phases: u64,
    /// Of [`Session::pending_flops`], those on the SFPU ([`trace::OpCost::sfpu_flops`]).
    pending_sfpu_flops: u64,
    /// Whether a block-cache miss is measured ([`Session::set_measurement`]); off, it is recorded
    /// as unanswered and runs what a failed measurement runs.
    measurement: bool,
    /// [`Session::set_stream_prefetch_units`].
    stream_prefetch_units: usize,
    /// [`Session::set_prefetch_anchor`].
    anchor_mode: PrefetchAnchor,
    /// While a prefetching product is queued in a capture: the barrier each unit's `PREFETCH`
    /// list waits for, by unit (`enqueue_work_inner`); empty otherwise.
    prefetch_anchor: Vec<Option<u32>>,
    /// [`Session::set_busy_prefetch`].
    busy_prefetch: bool,
    /// Stored weights laid by column (`tensor::Layout::ByColumn`;
    /// [`Session::set_column_weights`]).
    column_weights: bool,
    /// [`Session::set_even_deal`].
    even_deal: bool,
    /// [`Session::set_read_ahead_early`].
    read_ahead_early: bool,
    /// [`Session::set_idle_ahead_early`].
    idle_ahead_early: bool,
    /// While a product with `BUSY_PREFETCH` lists is queued in a capture: each unit's stream
    /// length after the last weight-streaming product, and after its own anchor
    /// ([`PrefetchAnchor`]), between which its list moves (`enqueue_work`), and the lists queued
    /// so far (unit, entries).
    busy_anchor: Option<(Vec<usize>, Vec<usize>)>,
    busy_moves: Vec<(usize, std::ops::Range<usize>)>,
    /// While a prefetching product is queued in a capture: its idle units' `PREFETCH` lists (unit,
    /// entries), which the op's record keeps as read ahead (`trace::OpRecord::ahead`).
    prefetch_lists: Vec<(usize, std::ops::Range<usize>)>,
    /// The barriers those lists wait for (unit, relative target): `trace::OpRecord::ahead_waits`.
    prefetch_waits: Vec<(usize, u32)>,
    /// [`Session::set_l1_region`].
    l1_region: u64,
    /// [`Session::set_residency`]: the most a residency-planned capture's region takes, or 0 for
    /// no residency.
    residency_region: u64,
    /// [`Session::set_capture_reuse`].
    capture_reuse: bool,
    /// [`Session::set_scratch_sharing`].
    scratch_sharing: bool,
    /// What the next capture shares other traces' scratch for: all its tensors but these, by their place in
    /// its allocations. `None` where nothing says which outlive it: it shares nothing.
    lend: Option<std::collections::HashSet<usize>>,
    /// The tensors that lay there when captures were refused for it ([`TraceError::Outlived`]), and how many
    /// captures in turn.
    outlived: (std::collections::HashSet<usize>, u32),
    /// What refused captures left there and is still held, by serial: those traces', not to be freed. Until the
    /// last is, no trace is replayed, no capture shares and no scratch is given back: each would write over it.
    left_in_scratch: std::collections::HashSet<u64>,
    /// Whether the open capture, or the paused one, took other traces' scratch to share.
    lent: bool,
    /// Scratch of traces released while a capture that may have taken it was open: given back at its end.
    scratch_due: crate::scratch::Ranges,
    /// [`Session::set_mover_restore`].
    mover_restore: bool,
    /// The largest piece a trace's stream or program store is cut into where it does not fit one
    /// region on the unit's own channel (`Session::place_pieces`); `Some` cuts every one so, a
    /// gate's switch (`Session::set_trace_piece_bytes`).
    trace_piece_bytes: Option<u64>,
    /// [`Session::set_program_segments`].
    program_segments: bool,
    /// Units whose program cache was cleared for the capture in progress, or the next
    /// ([`Session::clear_unprotected_programs`], [`Session::clear_scattered_programs`]): its programs
    /// lie there as packed as they will get.
    cleared: std::collections::BTreeSet<usize>,
    /// Why a unit is not in [`Session::cleared`], for a refusal that begins no segment.
    uncleared: &'static str,
    /// Units that refused a capture as scattered since the last capture that was kept
    /// ([`Session::clear_scattered_programs`]).
    scattered: std::collections::BTreeSet<usize>,
    /// Per paused capture ([`Session::paused`]), outermost first, each unit's program addresses it
    /// protects: a capture run while it is paused (a measurement's) ends with
    /// [`ProgramCache::unprotect_all`], and these are protected again, so nothing the paused capture
    /// still needs is evicted before it ends.
    paused_protected: Vec<Vec<Vec<u64>>>,
    /// [`Session::mover_restored_bytes`].
    mover_restored_bytes: u64,
    /// [`Session::kept_replays`].
    /// [`Session::moved_replays`].
    moved_replays: u64,
    kept_replays: u64,
    /// [`Session::set_residency_fixed`].
    residency_fixed: bool,
    /// [`Session::probe_planned_region`].
    probe_planned_region: Option<u64>,
    /// Where the region of the last planned capture that held begins: later plan passes keep it
    /// ([`Session::begin_trace_plan_pass`]).
    planned_base: Option<u64>,
    /// This session's number, unique in the process ([`Session::claim_thread`]).
    serial: u64,
    /// The thread that last claimed it, unless another has worked on it since
    /// ([`Session::unclaim`]).
    claimed_by: Option<std::thread::ThreadId>,
    /// [`Session::set_residency_rows`].
    residency_rows: crate::residency::Rows,
    /// [`Session::set_residency_drop`].
    residency_drop: bool,
    /// The plan the last plain capture made, for a planned capture of the same graph to apply
    /// ([`Session::begin_trace_planned`]).
    last_plan: Option<std::sync::Arc<crate::residency::Applied>>,
    /// The L2 graph of the last plan pass ([`crate::graph`], G0): what later passes decide over.
    last_graph: Option<std::sync::Arc<crate::graph::Graph>>,
    /// Plans whose planned captures were their plans', by the key their callers gave
    /// ([`Session::begin_trace_cached`]).
    plans: std::collections::HashMap<u64, std::sync::Arc<crate::residency::Applied>>,
    /// Where the plans named by [`Session::keep_plan_as`] are kept for later processes: `None` on
    /// the simulator or with caches off ([`Session::set_plan_store`]).
    plan_store: Option<crate::plan_store::PlanStore>,
    /// The names later processes find plans under, by the key this one gives them.
    plan_names: std::collections::HashMap<u64, String>,
    /// A plan read from the store turned [`Session::set_spread_capture`] on: off again if its
    /// capture is refused.
    spread_by_plan: bool,
    /// Captures begun ([`Session::probe_captures`]).
    captures: u64,
    /// Where this session's movers may write other tiles' L1 (`dm::L1Writes`): nowhere outside a
    /// planned capture.
    l1_writes: crate::dm::L1Writes,
    /// [`Session::set_trace_arena`].
    trace_arena: bool,
    /// [`Session::set_ttinsn`].
    ttinsn: bool,
    /// What every unit's movers' lists may name in L1 now, and each started later
    /// (`DataMover::set_arena`): `DATA`, or the trace arena while a capture plans into it.
    mover_arena: tt_isa::l1::Region,
    /// The shape of the op being queued ([`trace::OpRecord::shape`]).
    pending_shape: u64,
    /// The capture's tensors allocated when the op being queued was ([`trace::OpRecord::allocs`]).
    pending_allocs: usize,
    /// [`Session::set_resident_matmul_a`].
    resident_matmul_a: bool,
    /// [`Session::set_unpack_transposed_b`].
    unpack_transposed_b: bool,
    /// [`Session::set_derived_fidelity`].
    derived_fidelity: bool,
    /// [`Session::set_rows_write`]: `None`, the transport's own.
    rows_write: Option<tensor::RowsWrite>,
    /// [`Session::set_dense_build`]: `None`, the transport's own.
    dense_build: Option<crate::index::DenseBuild>,
    /// [`Session::set_thin_stream_units`].
    thin_stream_units: bool,
    /// [`Session::set_thin_stream_count`].
    thin_stream_count: usize,
    /// [`Session::set_thin_stream_count_bf16`].
    thin_stream_count_bf16: usize,
    /// [`Session::host_times`].
    host: HostTimes,
    /// Host memory the card moves tensors through ([`Session::host_dma`]),
    /// pinned on first use; `Err` once it could not be, with why.
    staging: Option<Result<Box<dyn tt_device::HostMemory>, String>>,
    /// Whether tensor transfers go through `staging` where they can.
    host_dma: bool,
    /// While set, queued work takes no barrier: a host DMA transfer, which
    /// the session syncs on at once, so nothing can run past it.
    unbarriered: bool,
    /// What the last [`Session::matmul_dram_half_dense`] did with its pack: `Some(true)` dealt as
    /// the product (the jobs that wrote the tiles), `Some(false)` on its own deal.
    last_dense_dealt: Option<bool>,
    /// What a [`ProbeBackground`] reads, kept for the session's life once made.
    probe_scratch: Option<DramTensor>,
    /// The caller's name for the ops it queues now ([`Session::set_op_label`]),
    /// kept in a capture's [`trace::OpRecord`]s.
    op_label: &'static str,
    /// The model code's section for the ops queued now ([`Session::set_op_section`]), kept in a
    /// capture's [`trace::OpRecord`]s.
    op_section: &'static str,
    /// The op being queued must start at unit 0 (`Session::submit_jobs_on_first`: the mesh's
    /// ring-and-wait reads unit 0's words), whatever [`Session::deal_start`] would choose.
    pin_first: bool,
    /// The segment's seed for [`Session::deal_start`]: a hash of the last op kept at unit 0 (a
    /// product, mostly) in the capture, so the ops between two such ops share one start.
    deal_seed: Option<u64>,
    /// Captures deal their small ops from a hashed start unit ([`Session::set_spread_capture`]).
    spread_capture: bool,
    /// Where tensors take and lose the tile layout ([`Session::set_tilize`]).
    tilize: Tilize,
    /// The next free byte of `staging`, used as a ring by queued uploads;
    /// and whether anything queued may still read what is behind it.
    staging_at: usize,
    staging_busy: bool,
    /// [`Session::pipelined_blocks`].
    pipelined: u64,
    /// [`Session::set_profile_roles`].
    profile_roles: bool,
    /// [`Session::drains`].
    drains: u64,
    /// [`Session::restored_bytes`].
    restored_bytes: u64,
    profile: runtime::Profile,
    /// GDDR, once [`Session::enable_dram`] has been called.
    dram: Option<DramState>,
    /// Each unit's timestamper stream so far, between
    /// [`Session::profile_start`] and [`Session::profile_stop`].
    profiling: Option<Vec<crate::profile::UnitProfile>>,
    /// The profile mode ([`Session::profile_mode`]): what the stamps are attributed to, and each
    /// unit's stamps since the last attribution.
    profiler: Option<crate::profile_mode::Profiler>,
    /// Count what each captured op moves through GDDR when its trace is stored
    /// ([`Session::set_count_trace_bytes`]); the profile mode counts whether or not it is set.
    count_trace_bytes: bool,
    profile_drained: Vec<Vec<tt_device::trace::TraceEvent>>,
    /// The host's time reading stamps back ([`Session::drain`]) since the profile mode last asked.
    profile_drain_time: std::time::Duration,
    /// The last counter table generation a probe set ([`Session::probe_counter_words`]).
    probe_generation: u32,
    /// While set ([`Session::defer_sync`]), a submission or replay that would sync at once (the
    /// profile mode, or batching off) leaves the sync to [`Session::finish_deferred`]: a mesh
    /// issues both cards' halves of an exchange before either waits, since each half waits for
    /// the other card's data.
    defer_sync: bool,
    /// What [`Session::finish_deferred`] still owes: a deferred sync, and a profiled replay's
    /// start and restored byte counts, or a profiled op's collection.
    deferred: Option<Deferred>,
    /// The profile mode's: the programs the replay being queued put back, and when the last
    /// profiled replay ended.
    reloads: Vec<crate::profile_mode::replays::Reload>,
    /// The replay's units by how their programs went back: `[kept, moved, walked]`
    /// ([`Records`]), for the profile.
    unit_records: [u32; 3],
    replay_ended: Option<std::time::Instant>,
    /// Where each unit's timestamper stream goes, and its bytes
    /// ([`Session::set_profile_buffer`]): the fixed trace buffer unless moved.
    profile_buffer: (u64, u64),
    /// Queue ops on the movers and wait only at a sync point
    /// ([`Session::sync`]), rather than one host round trip per op.
    batching: bool,
    /// How the transcendentals run ([`Session::set_math_mode`]).
    math: crate::sfpu::approx::MathMode,
    /// Arrivals at the barrier counter queued so far (`dm::op::BARRIER`): the
    /// latest barrier's target. A barrier adds the units its op ran on, not
    /// every unit, so an op on a few of many tiles enqueues on those few
    /// (`Session::catch_up` orders the others before their next list).
    barriers: u32,
    /// Placements freed while lists that may read them are queued: given back
    /// at the next sync.
    pending_frees: Vec<tensor::Placement>,
    /// What `pending_frees` hold on a channel.
    pending_bytes: u64,
    /// The trace being captured ([`Session::begin_trace`]).
    pub(crate) capture: Option<trace::Capture>,
    /// Finished traces, by number.
    pub(crate) traces: std::collections::HashMap<u64, trace::Trace>,
    next_trace: u64,
    /// Captures begun, each its [`trace::Capture::serial`].
    captures_begun: u64,
    /// Moves on whenever a tile's state is lost -- a reset, a mover restart --
    /// which every trace captured before is [`TraceError::Stale`] against.
    epoch: u64,
    /// The last failure on the card, and the epoch when it was reported, which its recovery moves on
    /// then or as each mover starts again: what a capture open then reports ([`TraceError::Lost`]).
    lost: Option<(u64, String)>,
    /// Units recovered after a failed queue ([`Session::recover`]): a measured candidate that
    /// moves it failed on the card.
    recoveries: u64,
    /// Why the session refuses all further work: a tile a recovery restarted failed its first
    /// work since, so the recovery did not take and only a card reset will
    /// (silicon run `1797922223`, a stalled hyper boundary on perf/hyper-boundary-m3: the upload
    /// after it waited out its deadline on the recovered tile, once in 12 tries;
    /// `step244_operand_reuse::a_stalled_shared_product_then_an_upload` is the general case).
    broken: Option<String>,
    /// Whatever keeps each unit's crash-cleanup write registered beyond the
    /// first (on silicon, one driver file descriptor per tile: the driver keeps
    /// one cleanup write per descriptor).
    _cleanup: Vec<Box<dyn std::any::Any + Send>>,
}

/// One tile a session computes on.
struct Unit {
    tile: NocCoord<Noc0>,
    /// The role images, resident since the last [`Session::prepare`]
    /// (`runtime::Resident`): one reset and one load per session rather than
    /// per run. `None` only between a failed run and the unit's next prepare.
    resident: Option<Resident<Noc0>>,
    /// The data mover on this tile's RISCV B, started when first needed. It
    /// is reached through the resident roles' window.
    mover: Option<DataMover<Noc0>>,
    /// Steps completed on this tile, for a gate that wants to know every
    /// unit did its share.
    steps: u64,
    /// Mover lists submitted to this tile: one host round trip each.
    lists: u64,
    /// The host's mirror of this tile's resident programs
    /// (`tt_isa::l1::PROGRAM_CACHE`).
    programs: ProgramCache,
    /// Lists enqueued on this tile's mover and not yet retired, oldest first
    /// ([`Session::sync`]).
    queued: std::collections::VecDeque<QueuedList>,
    /// The fixed NC writer, started for a compute region and restarted with B.
    nc: Option<DataMover<Noc0>>,
    /// The barrier target this tile last waited for, by arriving or by a
    /// catch-up ([`Session::catch_up`]): behind [`Session::barriers`] while it
    /// sits ops out.
    barrier_seen: u32,
    /// Restarted by a recovery ([`Session::recover`]) and not yet seen finishing a list: if its
    /// first work since fails as well, the tile did not recover ([`Session::broken`]).
    recovered: bool,
}

/// A list on a mover's queue: its number, whether it reserved kernels (to
/// close when it is retired), and what it was, for an error.
struct QueuedList {
    roles: bool,
    number: u32,
    kernels: bool,
    what: &'static str,
}

/// The host memory a session pins for the card's DMA of tensors: one 1 GiB
/// hugepage on silicon (`tt_kmd::host`); a transfer larger moves in parts.
const HOST_DMA_STAGING: usize = 1 << 30;

/// The most one trip of [`Session::slots_to_host`] or [`Session::slots_from_host`] moves: the ring holds
/// four, so that one is filled while the card reads another.
const HOST_SLOTS_TRIP: usize = HOST_DMA_STAGING / 4;

/// Tiles of several groups that cross in one trip: their slots, whose placements they are of (group,
/// index), and each group's bytes among them, `(group, from, to)`, in their order.
#[derive(Default)]
struct SlotTrip {
    slots: Vec<tt_isa::dram::DramRange>,
    of: Vec<(usize, usize)>,
    spans: Vec<(usize, usize, usize)>,
    bytes: usize,
}

/// `groups`' slots cut into trips of at most `most` bytes, and each group's bytes in all.
fn slot_trips(groups: &[Vec<tensor::Placement>], most: usize) -> (Vec<SlotTrip>, Vec<usize>) {
    let (mut trips, mut sizes) = (vec![SlotTrip::default()], Vec::new());
    for (g, group) in groups.iter().enumerate() {
        let mut at = 0;
        for (i, p) in group.iter().enumerate() {
            for slot in (0..p.tiles()).map(|t| p.slot(t)) {
                let len = slot.len() as usize;
                if trips.last().is_some_and(|t| t.bytes + len > most) {
                    trips.push(SlotTrip::default());
                }
                let trip = trips.last_mut().expect("one at least");
                if trip.of.last() != Some(&(g, i)) {
                    trip.of.push((g, i));
                }
                match trip.spans.last_mut() {
                    Some((of, _, to)) if *of == g => *to += len,
                    _ => trip.spans.push((g, at, at + len)),
                }
                trip.slots.push(slot);
                trip.bytes += len;
                at += len;
            }
        }
        sizes.push(at);
    }
    trips.retain(|t| t.bytes > 0);
    (trips, sizes)
}

/// A stored trace region as [`Session::probe_trace_regions`] reads it back: its channel, its
/// offset and its bytes.
pub type StoredRegion = (u32, u64, Vec<u8>);

/// Each unit's `CALL`s of a trace (channel, offset, entries) and its program store's piece count
/// (`Session::probe_trace_calls`).
pub type TraceCalls = Vec<Option<(Vec<[u32; 3]>, usize)>>;

/// One unit's trace stream carved into the staging ring and waiting to be
/// encoded in parallel before [`Session::flush_trace_writes`] queues the DMA.
enum StagedEncode {
    /// One contiguous region on a single channel, encoded straight into `buf[at..at + len]`.
    Single {
        uc: trace::UnitCapture,
        channel: u32,
        base: u64,
        offsets: Vec<u64>,
        at: usize,
        len: usize,
    },
    /// A multi-piece region (`Session::place_pieces`), encoded once into a scratch buffer on the
    /// worker thread and copied piece by piece into pre-carved staging slices.
    Pieces {
        uc: trace::UnitCapture,
        /// `(channel, base, start, end)` for each piece, in region-offset order.
        at_map: Vec<(u32, u64, u64, u64)>,
        offsets: Vec<u64>,
        end: usize,
        /// `(start, end, staging_at, piece_len)` for each piece, in strictly increasing
        /// `staging_at` order.
        dests: Vec<(usize, usize, usize, usize)>,
    },
}

/// Trace regions encoded into the staging ring and not yet queued
/// ([`Session::flush_trace_writes`]): each run of bytes and the placement it fills, plus any
/// stream encodings deferred to run in parallel before the ring is flushed.
#[derive(Default)]
struct PendingStore {
    runs: Vec<tensor::HostBytes>,
    placements: Vec<tensor::Placement>,
    encodes: Vec<StagedEncode>,
}

/// Pass `words` as its little-endian bytes without allocating on little-endian hosts.
#[inline]
fn with_words_le_bytes<R>(words: &[u32], f: impl FnOnce(&[u8]) -> R) -> R {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u32` has no padding or uninitialized bytes and `u8` has alignment 1;
        // on little-endian targets its in-memory bytes are its little-endian representation.
        let bytes =
            unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), 4 * words.len()) };
        f(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        f(&bytes)
    }
}

/// Copy `words` as little-endian bytes into `out[..4 * words.len()]`.
#[inline]
fn copy_words_le(words: &[u32], out: &mut [u8]) {
    with_words_le_bytes(words, |src| out[..src.len()].copy_from_slice(src));
}

/// Fewest tiles an upload or write takes by the card's DMA: every one. Queued,
/// a 50-tile upload costs the host ~19 us, a 2-tile one through the BAR 66.
const HOST_DMA_MIN_UPLOAD: usize = 1;

/// `n` zeros, in memory the kernel backs with 2 MiB pages where it can
/// (`MADV_HUGEPAGE`, before anything touches it): a download's output is
/// written once, all of it, and in this VM every 4 KiB page's first touch is
/// a fault that cost a 32 MB download more than the card's DMA of it.
fn huge_zeroed(n: usize) -> Vec<f32> {
    let v = vec![0f32; n];
    advise_huge(&v);
    v
}

/// [`huge_zeroed`]'s advice, for a vector nothing has touched since `vec!` zeroed it.
fn advise_huge<T>(v: &[T]) {
    let bytes = std::mem::size_of_val(v);
    const HUGE: usize = 2 << 20;
    if bytes >= 2 * HUGE {
        let start = (v.as_ptr() as usize).next_multiple_of(HUGE);
        let end = (v.as_ptr() as usize + bytes) / HUGE * HUGE;
        if end > start {
            // SAFETY: advice only, on whole pages inside `v`'s allocation,
            // which `vec!` zeroed without touching (a fresh mapping).
            unsafe {
                libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_HUGEPAGE);
            }
        }
    }
}

/// Where a tensor takes the tile layout ([`Session::set_tilize`]).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Tilize {
    /// On the host, before the card's DMA: the host's cores convert, and
    /// tiles cross PCIe (`tensor::host_dma_jobs`).
    Host,
    /// On the card: rows cross PCIe and each unit's mover tilizes them in L1
    /// (`tt_isa::dm::op::TILIZE`, `tensor::row_major_dma_jobs`). The tile
    /// layout never leaves the card.
    Card,
}

/// `rows` rows of `row` bytes from `src` (rows `src.len() / rows` apart) to
/// `dst` (rows `dst_stride` apart) -- or the other way, as strides say: the
/// host's whole share of a row-major transfer, split over threads when large.
fn copy_rows(src: &[u8], rows: usize, src_stride: usize, dst: &mut [u8], dst_stride: usize) {
    let row = src_stride.min(dst_stride);
    if rows == 0 {
        return;
    }
    let one = |src: &[u8], dst: &mut [u8], n: usize| {
        if src_stride == dst_stride {
            dst[..n * row].copy_from_slice(&src[..n * row]);
        } else {
            for r in 0..n {
                dst[r * dst_stride..][..row].copy_from_slice(&src[r * src_stride..][..row]);
            }
        }
    };
    let bytes = rows * row;
    let threads = if bytes >= 4 << 20 { 8 } else { 1 };
    if threads == 1 {
        return one(src, dst, rows);
    }
    let per = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (k, d) in dst[..rows * dst_stride]
            .chunks_mut(per * dst_stride)
            .enumerate()
        {
            let n = per.min(rows - k * per);
            let sr = &src[k * per * src_stride..];
            scope.spawn(move || one(sr, d, n));
        }
    });
}

/// Writes the given tiles packed, one every so many bytes, from the end of the first one's header on.
type PackTiles<'a> = &'a dyn Fn(std::ops::Range<usize>, &mut [u8], usize);

/// What an upload or write takes: FP32 values, or any element's datums as
/// their bits -- tilized from either without converting the other.
#[derive(Copy, Clone)]
enum Src<'a> {
    F32(&'a [f32]),
    Bits(&'a [u32]),
}

impl Src<'_> {
    fn len(&self) -> usize {
        match self {
            Src::F32(v) => v.len(),
            Src::Bits(v) => v.len(),
        }
    }

    /// Its datums' bytes, little-endian as the card takes them.
    fn bytes(&self) -> &[u8] {
        // SAFETY: plain 4-byte values; x86's and RISC-V's byte order alike.
        unsafe {
            match *self {
                Src::F32(v) => std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4),
                Src::Bits(v) => std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4),
            }
        }
    }

    fn bits(&self) -> Option<&[u32]> {
        match self {
            Src::F32(_) => None,
            Src::Bits(v) => Some(v),
        }
    }

    /// `t`'s tiles `tiles` into `out`, one every `stride` bytes.
    fn tilize(&self, t: &DramTensor, tiles: std::ops::Range<usize>, out: &mut [u8], stride: usize) {
        use crate::matmul::tilize_into;
        match *self {
            Src::F32(v) => tilize_into(|i| v[i].to_bits(), t.rows, t.cols, tiles, out, stride),
            Src::Bits(v) => tilize_into(|i| v[i], t.rows, t.cols, tiles, out, stride),
        }
    }
}

/// Where the host's time goes queueing ops ([`Session::host_times`],
/// checklist 9.17): each stage's wall time, PCIe traffic and how often it ran,
/// summed since the session opened or [`Session::reset_host_times`].
#[derive(Clone, Debug, Default)]
pub struct HostTimes {
    pub stages: [(HostStage, HostStageTotal); HostStage::ALL.len()],
    /// Ops queued through the ownership scheduler, with or without batching.
    pub ops: u64,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum HostStage {
    /// The whole of queueing an op: everything below, and what is between.
    #[default]
    Enqueue,
    /// Steps into ownership regions and control lists.
    Segments,
    /// A unit's roles and mover checked, started if they are not.
    Ensure,
    /// A kernel's descriptors checked against what queued lists read.
    IdleCheck,
    /// Programs looked up in the cache, uploaded if missing.
    Place,
    /// Kernel generations reserved (`Resident::reserve`).
    Reserve,
    /// The list decoded as the mover will, before any of it is written.
    Check,
    /// The list written to the mover's ring and its doorbell rung.
    List,
    /// Every unit's barrier entry, on a multi-unit op.
    Barrier,
    /// Waiting for a unit to drain, for programs or descriptors.
    Drain,
    /// A product's work built before it queues: its plan and its jobs
    /// (`tensor::matmul_dram_prefetching`).
    Build,
    /// A replay's programs put back in a unit's cache (`Session::restore_programs`), its drains
    /// included: what paging the traces' programs costs the host, the card idle meanwhile.
    Restore,
    /// The part of [`HostStage::Restore`] spent draining a unit whose queued work held the range a
    /// program is put back at.
    RestoreDrain,
    /// The part of [`HostStage::Restore`] spent queueing the B movers' copies.
    RestoreQueue,
    /// The part of [`HostStage::Restore`] on units whose records of the replay were kept, one count
    /// a unit ([`Session::kept_replays`]).
    RestoreKept,
    /// The whole of starting a replay ([`Session::replay`]), up to its return: what follows.
    Replay,
    /// The part of [`HostStage::Replay`] before its check: constants' twins whose operand was
    /// written since packed again ([`Session::refresh_twins`]).
    ReplayTwins,
    /// A replay's units' movers checked and their programs' residency checked, with the programs
    /// put back ([`HostStage::Restore`]).
    ReplayCheck,
    /// The part of [`HostStage::ReplayCheck`] spent checking that every unit's cores run.
    ReplayEnsure,
    /// The part of [`HostStage::ReplayCheck`] spent looking for a paused capture's programs where a
    /// segmented trace's would be copied. Timed in the profile mode only.
    ReplayScan,
    /// A replay's catch-ups: a wait-only barrier list on each unit that sat out barriers.
    ReplayCatchUp,
    /// A replay's start on its units: each unit's `CALL` written to its mover.
    ReplayCall,
    /// A replay's host bookkeeping after its last `CALL`: what each unit's cache holds once the
    /// trace has copied its own programs in. The card runs the trace meanwhile.
    ReplayRecords,
}

impl HostStage {
    pub const ALL: [HostStage; 23] = [
        HostStage::Enqueue,
        HostStage::Segments,
        HostStage::Ensure,
        HostStage::IdleCheck,
        HostStage::Place,
        HostStage::Reserve,
        HostStage::Check,
        HostStage::List,
        HostStage::Barrier,
        HostStage::Drain,
        HostStage::Build,
        HostStage::Restore,
        HostStage::RestoreDrain,
        HostStage::RestoreQueue,
        HostStage::RestoreKept,
        HostStage::Replay,
        HostStage::ReplayTwins,
        HostStage::ReplayCheck,
        HostStage::ReplayEnsure,
        HostStage::ReplayScan,
        HostStage::ReplayCatchUp,
        HostStage::ReplayCall,
        HostStage::ReplayRecords,
    ];

    /// The stage whose time this one's is part of, `None` for one that is part of no other. Only
    /// the latter add up to the host's time. A drain made while programs are placed is inside
    /// [`HostStage::Place`] too, so an op's stages can add up to more than its
    /// [`HostStage::Enqueue`].
    pub const fn parent(self) -> Option<HostStage> {
        use HostStage as S;
        match self {
            S::Enqueue | S::Build | S::Replay => None,
            S::Segments
            | S::Ensure
            | S::IdleCheck
            | S::Place
            | S::Reserve
            | S::Check
            | S::List
            | S::Barrier
            | S::Drain => Some(S::Enqueue),
            S::ReplayTwins
            | S::ReplayCheck
            | S::ReplayCatchUp
            | S::ReplayCall
            | S::ReplayRecords => Some(S::Replay),
            S::ReplayEnsure | S::ReplayScan | S::Restore => Some(S::ReplayCheck),
            S::RestoreDrain | S::RestoreQueue | S::RestoreKept => Some(S::Restore),
        }
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct HostStageTotal {
    pub time: std::time::Duration,
    pub traffic: tt_device::Traffic,
    pub count: u64,
}

impl HostTimes {
    fn new() -> Self {
        let mut t = HostTimes::default();
        for (i, s) in HostStage::ALL.into_iter().enumerate() {
            t.stages[i].0 = s;
        }
        t
    }

    fn add(
        &mut self,
        stage: HostStage,
        since: (std::time::Instant, tt_device::Traffic),
        now: tt_device::Traffic,
    ) {
        let i = HostStage::ALL.iter().position(|&s| s == stage).unwrap();
        let t = &mut self.stages[i].1;
        t.time += since.0.elapsed();
        t.traffic = t.traffic + diff(now, since.1);
        t.count += 1;
    }

    /// A stage's total.
    pub fn of(&self, stage: HostStage) -> HostStageTotal {
        self.stages
            .iter()
            .find(|(s, _)| *s == stage)
            .map(|&(_, t)| t)
            .unwrap_or_default()
    }

    /// The host's time in a replay's phases since `before`, less what it spends outside one
    /// ([`crate::profile_mode::replays::Phase`]). Taken inside the replay: its whole,
    /// [`HostStage::Replay`], is not known yet, so `Other` is of what its check holds.
    fn replay_phases(&self, before: &HostTimes) -> crate::profile_mode::replays::Phases {
        use crate::profile_mode::replays::Phase as P;
        use HostStage as S;
        let us = |s: S| (self.of(s).time - before.of(s).time).as_secs_f64() * 1e6;
        let mut p = crate::profile_mode::replays::Phases::default();
        p[P::Twins as usize] = us(S::ReplayTwins);
        p[P::Ensure as usize] = us(S::ReplayEnsure);
        p[P::Scan as usize] = us(S::ReplayScan);
        p[P::Drain as usize] = us(S::RestoreDrain);
        p[P::Queue as usize] = us(S::RestoreQueue);
        p[P::Restore as usize] =
            (us(S::Restore) - us(S::RestoreDrain) - us(S::RestoreQueue)).max(0.0);
        p[P::CatchUp as usize] = us(S::ReplayCatchUp);
        p[P::Call as usize] = us(S::ReplayCall);
        p[P::Records as usize] = us(S::ReplayRecords);
        p
    }
}

fn diff(a: tt_device::Traffic, b: tt_device::Traffic) -> tt_device::Traffic {
    tt_device::Traffic {
        bytes_written: a.bytes_written - b.bytes_written,
        bytes_read: a.bytes_read - b.bytes_read,
        write_calls: a.write_calls - b.write_calls,
        read_calls: a.read_calls - b.read_calls,
        retargets: a.retargets - b.retargets,
    }
}

/// A weight stream's key in [`DramState::contiguous_b`]: the unit, the `GATHER` header with its
/// slots zeroed, and its `B` reference.
type ContiguousKey = (usize, [u32; 8], [[u32; 8]; 2]);

/// What a session needs to keep tensors in GDDR: the chip's channels, an
/// allocator, the data mover image, and a window for each size of access.
struct DramState {
    alloc: DramAlloc,
    dram: tt_isa::dram::Dram,
    image: &'static [u8],
    nc_image: &'static [u8],
    w4: tt_device::Window,
    /// The zero rows a row gather's padding reads ([`Session::zero_row`]), one per
    /// width and datum kind, kept for as long as GDDR is.
    zero_rows: Vec<(usize, tensor::Elem, DramTensor)>,
    /// The constant tiles bounded attention reads, by its keys' dtype ([`Session::attention_constants`]).
    attention_constants: Vec<(tensor::Elem, [DramTensor; 2])>,
    /// The masks a short-row softmax's padding is zeroed by ([`Session::softmax_mask`]), one per
    /// `[rows, cols]`, kept for as long as GDDR is.
    softmax_masks: Vec<([usize; 2], DramTensor)>,
    /// The same constants made in a capture that cannot pause, by its serial: each is written by
    /// one of that trace's ops (and may live in L1 under its plan), so it serves that capture
    /// alone and goes with it (`step325_delta_rule::the_composition_is_right_after_dropped_traces`,
    /// 2026-12-15: a gather after the trace read its padding from a freed row).
    capture_zero_rows: Vec<(u64, usize, tensor::Elem, DramTensor)>,
    capture_softmax_masks: Vec<(u64, [usize; 2], DramTensor)>,
    /// [`tensor::probe_contiguous_b`]'s scratch: each weight stream's region, by the unit that reads
    /// it and the record's header (its slots zeroed) and `B` reference, as `(channel, offset)`.
    /// Kept, never freed, for as long as GDDR is: an op lowered again reads the same bytes.
    contiguous_b: std::collections::HashMap<ContiguousKey, (u32, u64)>,
}

/// How a replay being queued accounts for a segmented trace's programs on one unit.
enum Records {
    /// Call by call ([`Walk`]): what it does may then be kept.
    Walked(Option<Box<Walk>>),
    /// Put back whole, from [`trace::UnitTrace::settled`], once every unit's `CALL` is queued.
    Kept,
    /// Put back whole, from that of [`trace::UnitTrace::transitions`], once every unit's `CALL` is
    /// queued, if nothing between changed the cache: the fingerprint it matched at.
    Moved(usize, u64),
}

/// A segmented trace's walk on one unit: the copies it queued, the cache it began from where the
/// trace's own last replay left that cache (a [`crate::program_cache::Settled`] then), and where
/// it began otherwise (a [`crate::program_cache::Transition`]).
struct Walk {
    before: Option<crate::program_cache::Before>,
    start: Option<crate::program_cache::Start>,
    copies: Vec<[u32; 8]>,
    /// The cache's fingerprint once the walk's restores were done: a transition is kept only if
    /// nothing before the record pass (a drain in `catch_up`) changed it.
    walked: u64,
}

/// Keep `t`, a replay's transition on a unit, unless one from the same cache is kept: the latest
/// [`trace::TRANSITIONS`].
fn keep_transition(ut: &mut trace::UnitTrace, reads: Vec<[u32; 8]>, mut t: Transition) {
    if PROBE_WRONG_RECORDS.load(std::sync::atomic::Ordering::Relaxed) {
        t.probe_wrong();
    }
    if ut.transitions.iter().any(|k| k.record.from() == t.from()) {
        return;
    }
    if ut.transitions.len() == trace::TRANSITIONS {
        ut.transitions.remove(0);
    }
    ut.transitions
        .push(trace::TransitReplay { reads, record: t });
}

/// A restore's walk of `programs` on a copy of a cache, for the records' check: the copies it
/// would queue, none if it found no room without a drain.
fn walk_restores(
    cache: &mut crate::program_cache::ProgramCache,
    programs: &[(u64, Arc<[u32]>, u64)],
    reads: &[[u32; 8]],
    (queued, idle): (bool, bool),
) -> Option<Vec<[u32; 8]>> {
    use crate::program_cache::Placed;
    let mut copies = Vec::new();
    for ((at, words, hash), read) in programs.iter().zip(reads) {
        let placed = match queued {
            true => cache.restore_queued(words, *hash, *at),
            false => cache.restore(words, *hash, *at, idle),
        };
        match placed.ok()? {
            Placed::Upload(_) => copies.push(*read),
            _ => continue,
        }
    }
    Some(copies)
}

/// A segmented trace's first programs recorded as queued copies put them back.
fn record_programs(
    cache: &mut crate::program_cache::ProgramCache,
    programs: &[(u64, Arc<[u32]>, u64)],
) -> Result<(), TensorError> {
    for (at, words, hash) in programs {
        cache.restore_queued(words, *hash, *at).map_err(|_| {
            TensorError::Shape(format!(
                "a segmented trace's program at {at:#x} lies over a protected one"
            ))
        })?;
    }
    Ok(())
}

/// The copies a segmented trace's stream makes, recorded in its order.
fn record_copies(
    cache: &mut crate::program_cache::ProgramCache,
    ut: &trace::UnitTrace,
) -> Result<(), TensorError> {
    ut.stream_copies.iter().try_for_each(|&k| {
        let copied = std::slice::from_ref(&ut.stream_programs[k as usize]);
        record_programs(cache, copied)
    })
}

/// The kernel a segment's lists run: its first `KERNEL` entry's roles (`Session::enqueue_segment`).
fn segment_kernel(seg: &Segment) -> Option<Kernel<'_>> {
    seg.kernel_roles.first().map(|roles| {
        let [unpack, math, pack] = &**roles;
        Kernel {
            restores_semaphores: true,
            mop: seg.mop,
            loops: [&seg.loops[0], &seg.loops[1], &seg.loops[2]],
            ..Kernel::new([unpack, math, pack], Schedule::Concurrent(&seg.init))
        }
    })
}

/// One mover list for one unit: list entries, the `KERNEL` entries among
/// them (whose generation is filled in when the list is started), and the
/// matmul programs those kernels run.
#[derive(Default)]
struct Segment {
    streaming: bool,
    /// What it is, for [`tensor::stats`]: its first step's.
    what: &'static str,
    entries: Vec<[u32; 8]>,
    /// Indices into `entries` of the `KERNEL` (or `LAUNCH`) entries.
    kernels: Vec<usize>,
    /// `KERNEL_WAIT` entries: each one's index into `entries`, and the index
    /// into `kernels` of the launch it waits for (in the same list).
    waits: Vec<(usize, usize)>,
    /// The programs of each `KERNEL` entry, in order.
    kernel_roles: Vec<Arc<[Vec<Instruction>; 3]>>,
    /// Each kernel's block repeats, beside its roles: stored with its
    /// programs (`crate::code::Code::stored`).
    kernel_loops: Vec<Arc<[Vec<crate::code::Loop>; 3]>>,
    /// Do its kernels run resident programs (`crate::program_cache`), each
    /// entry naming its own? Otherwise they all run the one program set the
    /// host stages in the fixed slots, `roles`.
    resident: bool,
    /// Bytes of the distinct programs its kernels name, resident.
    resident_bytes: u64,
    roles: Option<Arc<[Vec<Instruction>; 3]>>,
    /// The semaphores those programs use, initialised as their kernel's setup
    /// would (`matmul::MatmulSemaphores::init`).
    init: Vec<runtime::SemaphoreInit>,
    /// Its kernels' MOP configurations: one descriptor serves the list, so
    /// every kernel in it has the same (`tensor::Step::Kernel::mop`).
    mop: [Option<tt_isa::frontend::mop::MopConfig>; 3],
    /// The block repeats of the programs a list of fixed-slot kernels shares
    /// (resident lists' kernels each carry their own, `kernel_loops`).
    loops: Arc<[Vec<crate::code::Loop>; 3]>,
    /// How many of the op's steps it covers, for [`Session::steps_per_tile`].
    steps: u64,
}

/// Make every program `seg`'s kernels name resident on the tile, uploading
/// what is missing, and return each kernel's `(address, words)` per role
/// (`(0, 0)` for an empty one). Everything placed stays pinned until the list
/// has finished. If fragmentation leaves no room beside what is pinned, the
/// cache starts again from empty: ownership grouping keeps programs within
/// the region, so they always fit a fresh one.
/// Role `t`'s program of a kernel as the cache stores it (`Code::stored`),
/// with its [`program_cache::hash`]: worked out once per program, not once
/// per kernel enqueued -- on 8 tiles, re-encoding and rehashing every
/// program on every list cost the host more than the device spent on the op.
/// Keyed by the programs' allocations, which the memo keeps alive, so a key
/// is never reused; cleared when it grows past `MEMO_MAX`, since some ops
/// build fresh programs every call.
///
/// With `fuse` ([`Session::set_ttinsn`]), the math role's program as fused `.ttinsn` code when it
/// pushes [`FUSE_MIN_WORDS`] words or more and has a fused form, its length flagged
/// `tt_isa::ttinsn::FUSED`.
fn stored_program(
    roles: &Arc<[Vec<Instruction>; 3]>,
    loops: &Arc<[Vec<crate::code::Loop>; 3]>,
    t: usize,
    fuse: bool,
) -> Result<(Arc<[u32]>, u32, u64), TensorError> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Stored = (Arc<[u32]>, u32, u64);
    type Entry = (
        Arc<[Vec<Instruction>; 3]>,
        Arc<[Vec<crate::code::Loop>; 3]>,
        [Option<Stored>; 3],
    );
    const MEMO_MAX: usize = 4096;
    // The roles' and loops' allocations, and whether the math role is fused.
    type Key = (usize, usize, u8);
    static MEMO: OnceLock<Mutex<HashMap<Key, Entry>>> = OnceLock::new();
    // No loops is one key, whichever allocation carries it: matmuls and
    // reductions build a fresh empty table for every kernel.
    let loops_key = if loops.iter().all(Vec::is_empty) {
        0
    } else {
        Arc::as_ptr(loops) as usize
    };
    // 0 pushed, 1 fused, 2 fused and mutated ([`probe_fuse_mutation`]).
    let fuse = match (fuse && t == 1, PROBE_FUSE_MUTATION.load(Ordering::Relaxed)) {
        (false, _) => 0u8,
        (true, false) => 1,
        (true, true) => 2,
    };
    let key = (Arc::as_ptr(roles) as usize, loops_key, fuse);
    let mut memo = MEMO
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(s) = memo.get(&key).and_then(|e| e.2[t].clone()) {
        return Ok(s);
    }
    let code = crate::code::Code {
        ins: roles[t].clone(),
        loops: loops[t].clone(),
    };
    if let Some(i) = code.unsettled() {
        return Err(TensorError::Shape(format!(
            "role {t}: {i:?} reads a GPR whose sum may still be under way: put \
             datapath::gpr_settled between them"
        )));
    }
    let fused = (fuse != 0)
        .then(|| fused_form(&code))
        .flatten()
        .map(|mut w| {
            if fuse == 2 {
                mutate_fused(&mut w);
            }
            let n = w.len() as u32;
            (w, n | tt_isa::ttinsn::FUSED)
        });
    let (words, len_word) = match fused {
        Some(f) => f,
        None => code
            .stored()
            .map_err(|e| TensorError::Shape(e.to_string()))?,
    };
    let h = crate::program_cache::hash(&words);
    let stored: Stored = (Arc::from(words), len_word, h);
    if memo.len() >= MEMO_MAX && !memo.contains_key(&key) {
        memo.clear();
    }
    memo.entry(key)
        .or_insert_with(|| (roles.clone(), loops.clone(), [None, None, None]))
        .2[t] = Some(stored.clone());
    Ok(stored)
}

/// Pushed words from which the math role's program runs as fused `.ttinsn` code
/// ([`Session::set_ttinsn`]): calling it costs the runner an instruction-cache invalidation
/// (~330 cycles a run) that saves ~2.1 cycles a word pushed.
pub const FUSE_MIN_WORDS: usize = 256;

/// Kernels placed with fused math programs ([`Session::set_ttinsn`]), process-wide: what a gate
/// asserts to know the fused path ran.
static FUSED_PLACED: AtomicU64 = AtomicU64::new(0);

/// [`FUSED_PLACED`].
pub fn fused_placements() -> u64 {
    FUSED_PLACED.load(Ordering::Relaxed)
}

/// Where the last fused program was placed, on whichever unit placed it last.
static LAST_FUSED_AT: AtomicU64 = AtomicU64::new(0);

/// [`LAST_FUSED_AT`]: a gate's evidence that two fused programs ran from one address.
#[doc(hidden)]
pub fn probe_last_fused_at() -> u64 {
    LAST_FUSED_AT.load(Ordering::Relaxed)
}

static PROBE_FUSE_MUTATION: AtomicBool = AtomicBool::new(false);

/// A gate's negative control, never for use: fused code built from now on has the immediate of
/// every `SFPLOADI` (the constants its program loads) changed in its lowest bit, after the host's
/// checks (`crate::code::Code::fused`), so the card computes with other constants than the
/// program's. (The first alone was not enough: precise `GELU`'s first constant reaches none of a
/// gate's outputs.) A gate that compares fused against pushed results must then see them differ, which
/// shows the card ran the fused code. The kernel's synchronisation is left as it was.
#[doc(hidden)]
pub fn probe_fuse_mutation(on: bool) {
    PROBE_FUSE_MUTATION.store(on, Ordering::Relaxed);
}

/// [`probe_fuse_mutation`]'s change.
fn mutate_fused(words: &mut [u32]) {
    use tt_isa::isa::generated::defs::SFPLOADI;
    for w in words.iter_mut() {
        if *w & 3 != 3 && SFPLOADI.matches(w.rotate_right(2)) {
            *w = (w.rotate_right(2) ^ 1).rotate_left(2);
        }
    }
}

/// `code` as fused `.ttinsn` code, if it pushes [`FUSE_MIN_WORDS`] words or more and has a fused
/// form ([`crate::code::Code::fused`]).
fn fused_form(code: &crate::code::Code) -> Option<Vec<u32>> {
    let fused = code.fused().ok()?;
    let pushed = tt_isa::ttinsn::validate(&fused).ok()?;
    (pushed >= FUSE_MIN_WORDS as u64).then_some(fused)
}

/// The program meter: a capture's program bytes on each unit, by the op that first placed or met
/// each program there in the capture (`Session::op_label`), each program counted once a unit.
/// Reset when a capture begins; a refusal for room names the unit's largest ([`program_meter`]).
/// What fills a unit's cache in one trace: the first unit runs a part of every op, so it holds
/// every distinct program the trace has (`docs/guide/traced-execution.md`).
#[derive(Default)]
struct ProgramMeter {
    seen: std::collections::HashSet<(u8, u8, u64)>,
    bytes: std::collections::HashMap<(u8, u8, &'static str), u64>,
}

static PROGRAM_METER: std::sync::Mutex<Option<ProgramMeter>> = std::sync::Mutex::new(None);

/// The program meters of the capture in progress, taken for a capture paused
/// ([`Session::paused`]): what it runs begins captures of its own, which reset them.
fn program_meters_take() -> (Option<ProgramMeter>, Option<OpPrograms>) {
    (
        PROGRAM_METER.lock().unwrap().take(),
        OP_PROGRAMS.lock().unwrap().take(),
    )
}

/// Put back what [`program_meters_take`] took.
fn program_meters_put((meter, ops): (Option<ProgramMeter>, Option<OpPrograms>)) {
    *PROGRAM_METER.lock().unwrap() = meter;
    *OP_PROGRAMS.lock().unwrap() = ops;
}

/// Start the program meter afresh (a capture begins).
fn program_meter_reset() {
    *PROGRAM_METER.lock().unwrap() = Some(ProgramMeter::default());
    *OP_PROGRAMS.lock().unwrap() = Some(OpPrograms::default());
}

/// The programs each captured op adds to the capture ([`trace::OpCost`]): every program placed
/// (a segment's, a setup's, a held one), counted the first time the capture meets it on a unit
/// and charged to the op being queued. Apart from the program meter, which counts segments' only
/// and by label.
#[derive(Default)]
struct OpPrograms {
    seen: std::collections::HashSet<(u8, u8, u64)>,
    /// Since the last op was recorded: per unit, programs and bytes.
    pending: std::collections::HashMap<(u8, u8), (u32, u64)>,
    /// And their hashes, each once.
    hashes: std::collections::BTreeSet<u64>,
}

static OP_PROGRAMS: std::sync::Mutex<Option<OpPrograms>> = std::sync::Mutex::new(None);

/// Charge the program `h` of `bytes` on `tile` to the op being queued, if the capture has not met
/// it there.
fn op_programs_charge(tile: NocCoord<Noc0>, h: u64, bytes: u64) {
    if let Some(m) = OP_PROGRAMS.lock().unwrap().as_mut() {
        if m.seen.insert((tile.x(), tile.y(), h)) {
            let e = m.pending.entry((tile.x(), tile.y())).or_default();
            e.0 += 1;
            e.1 += bytes;
            m.hashes.insert(h);
        }
    }
}

/// What [`op_programs_charge`] charged since the last call: an op's cost, and the programs' hashes.
fn op_programs_take() -> (trace::OpCost, Vec<u64>) {
    let mut cost = trace::OpCost::default();
    let mut hashes = Vec::new();
    if let Some(m) = OP_PROGRAMS.lock().unwrap().as_mut() {
        for (_, (n, b)) in m.pending.drain() {
            cost.programs += n;
            cost.programs_busiest = cost.programs_busiest.max(n);
            cost.program_bytes += b;
            cost.program_bytes_busiest = cost.program_bytes_busiest.max(b);
        }
        hashes.extend(std::mem::take(&mut m.hashes));
    }
    (cost, hashes)
}

/// Charge `bytes` of the program `h` on `tile` to `label`, the first time the capture meets it there.
fn program_meter_charge(tile: NocCoord<Noc0>, h: u64, bytes: u64, label: &'static str) {
    if let Some(m) = PROGRAM_METER.lock().unwrap().as_mut() {
        if m.seen.insert((tile.x(), tile.y(), h)) {
            *m.bytes.entry((tile.x(), tile.y(), label)).or_default() += bytes;
        }
    }
}

/// The program meter's busiest unit since the last capture began: its tile and its programs'
/// bytes (`docs/guide/traced-execution.md`: unit 0 holds them all when every op is dealt from it).
pub fn program_meter_busiest() -> Option<(NocCoord<Noc0>, u64)> {
    let guard = PROGRAM_METER.lock().unwrap();
    let m = guard.as_ref()?;
    let mut per: std::collections::HashMap<(u8, u8), u64> = std::collections::HashMap::new();
    for ((x, y, _), b) in &m.bytes {
        *per.entry((*x, *y)).or_default() += b;
    }
    let ((x, y), b) = per.into_iter().max_by_key(|(_, b)| *b)?;
    Some((NocCoord::new(x, y)?, b))
}

/// The program meter's ten largest ops on `tile`, bytes and op, largest first, and the unit's
/// total: what the capture's programs there are.
pub fn program_meter(tile: NocCoord<Noc0>) -> (Vec<(u64, &'static str)>, u64) {
    let guard = PROGRAM_METER.lock().unwrap();
    let Some(m) = guard.as_ref() else {
        return (Vec::new(), 0);
    };
    let mut ops: Vec<(u64, &'static str)> = m
        .bytes
        .iter()
        .filter(|((x, y, _), _)| (*x, *y) == (tile.x(), tile.y()))
        .map(|((_, _, label), &b)| (b, *label))
        .collect();
    ops.sort_unstable_by(|a, b| b.cmp(a));
    let total = ops.iter().map(|(b, _)| b).sum();
    ops.truncate(10);
    (ops, total)
}

#[allow(clippy::too_many_arguments)]
fn place_programs<T: Transport>(
    dev: &mut Device<T>,
    window: &tt_device::Window,
    tile: NocCoord<Noc0>,
    cache: &mut ProgramCache,
    seg: &Segment,
    in_flight: bool,
    fuse: bool,
    label: &'static str,
) -> Result<Vec<[(u32, u32); 3]>, PlaceError> {
    use crate::program_cache::{CacheError, Placed};
    type KernelKey<'a> = (usize, &'a [Vec<crate::code::Loop>; 3]);
    let use_map = seg.kernel_roles.len() > 8;
    for attempt in 0..2 {
        let mut placed: Vec<[(u32, u32); 3]> = Vec::with_capacity(seg.kernel_roles.len());
        let mut seen_kernels: Option<std::collections::HashMap<KernelKey<'_>, usize>> =
            use_map.then(|| std::collections::HashMap::with_capacity(seg.kernel_roles.len()));
        let mut full = false;
        'kernels: for (k, roles) in seg.kernel_roles.iter().enumerate() {
            let duplicate =
                match seen_kernels.as_ref() {
                    Some(map) => map
                        .get(&(Arc::as_ptr(roles) as usize, seg.kernel_loops[k].as_ref()))
                        .copied(),
                    None => seg.kernel_roles[..k].iter().enumerate().position(
                        |(index, roles_before)| {
                            Arc::ptr_eq(roles_before, roles)
                                && seg.kernel_loops[index] == seg.kernel_loops[k]
                        },
                    ),
                };
            if let Some(j) = duplicate {
                placed.push(placed[j]);
                continue;
            }
            let mut p = [(0, 0); 3];
            for (t, program) in roles.iter().enumerate() {
                if program.is_empty() {
                    continue;
                }
                let (words, len_word, h) = stored_program(roles, &seg.kernel_loops[k], t, fuse)
                    .map_err(PlaceError::Failed)?;
                // A trace's programs may make room only once nothing queued can run them: a
                // replay restores them (`Session::replay`).
                let placed_here = cache.place_hashed_evicting(&words, h, !in_flight);
                if matches!(placed_here, Ok(Placed::Hit(_) | Placed::Upload(_))) {
                    program_meter_charge(
                        tile,
                        h,
                        (words.len() as u64 * 4).next_multiple_of(16),
                        label,
                    );
                    op_programs_charge(tile, h, (words.len() as u64 * 4).next_multiple_of(16));
                }
                let at = match placed_here {
                    Ok(Placed::Hit(at)) => at,
                    Ok(Placed::Upload(at)) => {
                        with_words_le_bytes(&words, |bytes| dev.l1_write(window, tile, at, bytes))
                            .map_err(|e| PlaceError::Failed(e.into()))?;
                        at
                    }
                    Ok(Placed::Bypass) => {
                        return Err(PlaceError::Failed(TensorError::Shape(
                            "a resident list names a program too large to cache".into(),
                        )))
                    }
                    Err(CacheError::Full { .. }) => {
                        full = true;
                        break 'kernels;
                    }
                };
                if len_word & tt_isa::ttinsn::FUSED != 0 {
                    FUSED_PLACED.fetch_add(1, Ordering::Relaxed);
                    LAST_FUSED_AT.store(at, Ordering::Relaxed);
                }
                p[t] = (at as u32, len_word);
            }
            if let Some(map) = seen_kernels.as_mut() {
                map.insert(
                    (Arc::as_ptr(roles) as usize, seg.kernel_loops[k].as_ref()),
                    k,
                );
            }
            placed.push(p);
        }
        if !full && seg.streaming {
            let capacity = seg.entries[0][3];
            let mut scripts = [(0u32, 0u32); 3];
            for (role, script) in scripts.iter_mut().enumerate() {
                let mut words = vec![
                    tt_isa::dataflow::VERSION,
                    placed.len() as u32,
                    capacity,
                    role as u32,
                ];
                for programs in &placed {
                    words.extend([programs[role].0, programs[role].1, 0, 0]);
                }
                let length = words.len() as u32 | tt_isa::dataflow::STREAMED;
                let words: Arc<[u32]> = words.into();
                let hash = crate::program_cache::hash(&words);
                // As the kernels' programs above: another trace's held scripts may make room once
                // nothing queued can run them (a replay restores them, as it does its programs).
                let placed_here = cache.place_hashed_evicting(&words, hash, !in_flight);
                if matches!(placed_here, Ok(Placed::Hit(_) | Placed::Upload(_))) {
                    let bytes = (words.len() as u64 * 4).next_multiple_of(16);
                    program_meter_charge(tile, hash, bytes, "(list scripts)");
                    op_programs_charge(tile, hash, bytes);
                }
                let address = match placed_here {
                    Ok(Placed::Hit(address)) => address,
                    Ok(Placed::Upload(address)) => {
                        with_words_le_bytes(&words, |bytes| {
                            dev.l1_write(window, tile, address, bytes)
                        })
                        .map_err(|error| PlaceError::Failed(error.into()))?;
                        address
                    }
                    Err(CacheError::Full { .. }) => {
                        full = true;
                        break;
                    }
                    _ => {
                        return Err(PlaceError::Failed(TensorError::Shape(
                            "streaming program does not fit the resident cache".into(),
                        )))
                    }
                };
                *script = (address as u32, length);
            }
            if !full {
                return Ok(vec![scripts]);
            }
        }
        if !full {
            return Ok(placed);
        }
        // Lists still queued run programs pinned here: making room now would
        // overwrite them under a running list (as it did, on silicon, some
        // fourteen thousand lists into a batched MNIST run). The caller
        // drains the queue and asks again.
        if in_flight {
            return Err(PlaceError::Full);
        }
        cache.unpin_all();
        if attempt == 0 {
            // All but what a trace holds, which its replays run.
            cache.clear_unheld();
        }
    }
    // Cleared of everything no trace holds and still refused: say what the
    // traces leave and what the list asked for.
    let mut seen = std::collections::HashSet::new();
    let mut needed = 0u64;
    for (k, roles) in seg.kernel_roles.iter().enumerate() {
        for (t, program) in roles.iter().enumerate() {
            if program.is_empty() {
                continue;
            }
            let (words, _, h) =
                stored_program(roles, &seg.kernel_loops[k], t, fuse).map_err(PlaceError::Failed)?;
            if seen.insert(h) {
                needed += (words.len() as u64 * 4).next_multiple_of(16);
            }
        }
    }
    let room = cache.room();
    let (largest, metered) = program_meter(tile);
    let largest: Vec<String> = largest.iter().map(|(b, op)| format!("{op} {b}")).collect();
    let why = format!(
        "a list's programs do not fit the program cache of the unit at {tile:?}: the list needs \
         {needed} bytes in {} programs; the capture in progress holds {} of its {} bytes, and \
         the largest run it leaves is {} bytes ({}); the capture's programs there, \
         {metered} bytes, by op (`{label}` refused): {}",
        seen.len(),
        room.protected,
        room.region,
        room.largest,
        room.who(),
        largest.join(", ")
    );
    Err(PlaceError::Failed(room_refusal(&room, needed, why)))
}

/// `refused`, a capture's list refused for room, with why no program segment was begun
/// ([`Session::segment_break`]).
fn no_segment(refused: TensorError, why: &str) -> TensorError {
    match refused {
        TensorError::Trace(TraceError::ProgramsCrowded(d)) => {
            TraceError::ProgramsCrowded(format!("{d}; no program segment begun: {why}")).into()
        }
        TensorError::Trace(TraceError::ProgramsScattered(d)) => {
            TraceError::ProgramsScattered(format!("{d}; no program segment begun: {why}")).into()
        }
        other => other,
    }
}

/// Why a capture's list did not fit a unit's program cache (`room`, the list needing `needed`
/// bytes), typed for the retry that may fit it:
/// - **scattered**: packed, the capture's own programs would leave a run of `needed`, but as
///   placed they leave none (they went in between programs other traces held, evicted since).
///   Taken again in a cache cleared of those, they pack.
/// - **crowded**: no packing leaves the run, or the largest run already holds `needed` (what
///   fills it is the list's own and in-flight programs, which a clear keeps): dealt from a
///   hashed start unit (`Session::set_spread_capture`), the ops between products put theirs on
///   other units. Qwen4's `Chunk{16, 128}` was refused after a clear with a 10,912-byte run for
///   10,864 bytes, typed scattered, and so was never taken spread.
fn room_refusal(room: &crate::program_cache::Room, needed: u64, why: String) -> TensorError {
    let packed_fits = needed <= room.region - room.protected;
    if room.protected == 0 {
        TensorError::Shape(why)
    } else if packed_fits && room.largest < needed {
        TraceError::ProgramsScattered(format!(
            "{why}: the capture's own programs lie scattered where other traces' were"
        ))
        .into()
    } else {
        TraceError::ProgramsCrowded(format!("{why}: the capture's own programs fill the unit"))
            .into()
    }
}

/// Why [`place_programs`] placed nothing.
enum PlaceError {
    /// The cache is full of programs queued lists still name.
    Full,
    Failed(TensorError),
}

impl From<PlaceError> for TensorError {
    fn from(p: PlaceError) -> Self {
        match p {
            PlaceError::Full => TensorError::Shape(
                "the program cache is full of programs queued lists still run".into(),
            ),
            PlaceError::Failed(e) => e,
        }
    }
}

/// Standalone transfers and control kernels, ordered on B's command queue.
fn control_segments(steps: Vec<Step>) -> Vec<Segment> {
    let mut out = Vec::new();
    let mut cur = Segment::default();
    let mut after_list = false;
    for step in steps {
        match step {
            Step::List { what, entries } => {
                if !entries.is_empty() {
                    add_list(&mut cur, &mut out, what, &entries, after_list);
                    after_list = true;
                }
            }
            Step::Kernel {
                roles,
                init,
                mop,
                loops,
                ..
            } => {
                add_kernel(
                    &mut cur,
                    &mut out,
                    roles,
                    init,
                    *mop,
                    loops,
                    tt_isa::dm::op::KERNEL,
                );
                after_list = false;
            }
            Step::Transfer { .. } => {
                unreachable!("`streaming_segments` gives transfers packets of their own")
            }
        }
    }
    close_segment(&mut cur, &mut out);
    out
}

/// Consecutive standalone transfers (`Step::Transfer`) as shared packets
/// (`dm::op::PAIR`): B's section reserves a credit, reads a batch in and
/// pushes it; NC's waits for it, writes it out and pops it. No kernel runs, so
/// the packet has no `LAUNCH` and no `KERNEL_WAIT`; B's slot is reported done
/// when NC's last write is acknowledged, which is what orders a later list
/// after these transfers' writes.
///
/// Transfers of one depth share a packet while it has room (a batch is never
/// split). At depth two a drain waits, between transfers, for every batch
/// NC has yet to write out, since the next transfer's slots and reads may meet
/// what an earlier one wrote; at depth one the next reserve waits for that.
fn transfer_segments(steps: Vec<Step>) -> Vec<Segment> {
    use tt_isa::dataflow::{Action, Release, Stream};
    use tt_isa::dm::{op, LIST_MAX};
    struct Packet {
        what: &'static str,
        depth: u16,
        reader: Vec<[u32; 8]>,
        writer: Vec<[u32; 8]>,
        sent: u32,
        steps: u64,
    }
    fn close(packet: Option<Packet>, out: &mut Vec<Segment>) {
        use tt_isa::dataflow::Action;
        let Some(mut p) = packet.filter(|p| p.sent > 0) else {
            return;
        };
        // The last batch's `Pop` frees nothing anyone waits for: the counters
        // restart with the next packet, and NC's list ends by waiting for its
        // writes (`run_entries`).
        if p.writer.last().is_some_and(|e| e[2] == Action::Pop.word()) {
            p.writer.pop();
        }
        let mut segment = Segment {
            streaming: true,
            what: p.what,
            steps: p.steps,
            ..Default::default()
        };
        segment.entries.push([
            op::PAIR,
            p.reader.len() as u32,
            p.writer.len() as u32,
            p.depth as u32,
            0,
            0,
            0,
            0,
        ]);
        segment.entries.extend(p.reader);
        segment.entries.extend(p.writer);
        out.push(segment);
    }
    let credit = |action: Action, depth: u16| {
        crate::channel::Channel::local(0, Stream::Transfer, depth).credit(action)
    };
    let mut out = Vec::new();
    let mut packet: Option<Packet> = None;
    for step in steps {
        let Step::Transfer {
            what,
            depth,
            batches,
        } = step
        else {
            unreachable!("only transfers reach here")
        };
        if packet.as_ref().is_some_and(|p| p.depth != depth) {
            close(packet.take(), &mut out);
        }
        let mut counted = false;
        for batch in batches {
            let (reads, writes) = (batch.read.len() + 2, batch.write.len() + 2);
            assert!(
                reads.max(writes) < LIST_MAX as usize / 2,
                "a transfer batch of {what} is too long for a packet"
            );
            // The header, both sides, a drain and a barrier trailer must fit.
            let fits = |p: &Packet| {
                2 + p.reader.len() + 1 + reads + p.writer.len() + writes <= LIST_MAX as usize
            };
            if packet.as_ref().is_some_and(|p| !fits(p)) {
                close(packet.take(), &mut out);
                counted = false;
            }
            let p = packet.get_or_insert_with(|| Packet {
                what,
                depth,
                reader: Vec::new(),
                writer: Vec::new(),
                sent: 0,
                steps: 0,
            });
            if !counted {
                p.steps += 1;
                counted = true;
                if depth > 1 && p.sent > 0 {
                    p.reader.push([
                        op::RELEASED,
                        p.sent,
                        Release::Transferred.word(),
                        0,
                        0,
                        0,
                        0,
                        0,
                    ]);
                }
            }
            // The counters start at zero with the packet, so the first `depth`
            // batches' reserves cannot wait: left out, each is 32 bytes less
            // through uncached PCIe writes on every tile.
            if p.sent >= depth as u32 {
                p.reader.push(credit(Action::Reserve, depth));
            }
            p.reader.extend(batch.read);
            p.reader.push(credit(Action::Push, depth));
            p.writer.push(credit(Action::Wait, depth));
            p.writer.extend(batch.write);
            p.writer.push(credit(Action::Pop, depth));
            p.sent += 1;
        }
    }
    close(packet, &mut out);
    out
}

/// Each `KERNEL` (or `LAUNCH`) entry of `seg` its generation, in order, and
/// each `KERNEL_WAIT` the generation of the launch it waits for.
fn fill_generations(
    entries: &mut [[u32; 8]],
    seg: &Segment,
    generations: impl IntoIterator<Item = u32>,
) {
    let gens: Vec<u32> = generations.into_iter().collect();
    for (&at, &g) in seg.kernels.iter().zip(&gens) {
        entries[at][1] = g;
    }
    for &(at, k) in &seg.waits {
        entries[at][1] = gens[k];
    }
}

fn capture_commands(
    entries: &[[u32; 8]],
    base: u32,
    mut retain: impl FnMut(u64),
) -> Result<Vec<[u32; 8]>, TensorError> {
    use tt_isa::dm::{op, record};
    let mut relative = Vec::with_capacity(entries.len());
    let mut index = 0;
    while index < entries.len() {
        let mut entry = entries[index];
        if entry[0] == op::LOOP {
            let (reps, delta_entries, body_len, gen_step) =
                tt_isa::dm::validate_loop(&entries[index..])
                    .map_err(|e| TensorError::Shape(format!("invalid LOOP record ({e})")))?;
            let total = 1 + delta_entries + body_len;
            relative.push(entry);
            relative.extend_from_slice(&entries[index + 1..index + 1 + delta_entries]);
            let body = &entries[index + 1 + delta_entries..index + total];
            let mut k = 0;
            while k < body_len {
                let mut be = body[k];
                let bn = record::len(be[0]).max(1);
                if matches!(be[0], op::KERNEL | op::LAUNCH | op::KERNEL_WAIT) {
                    be[1] = be[1].wrapping_sub(base);
                }
                if matches!(be[0], op::KERNEL | op::LAUNCH) {
                    for role in 0..3 {
                        let address = be[2 + 2 * role] as u64;
                        if address != 0 {
                            retain(address);
                        }
                    }
                }
                relative.push(be);
                relative.extend_from_slice(&body[k + 1..k + bn]);
                k += bn;
            }
            let _ = (reps, gen_step);
            index += total;
            continue;
        }
        let count = record::len(entry[0]);
        if index + count > entries.len() {
            return Err(TensorError::Shape(
                "truncated captured command record".into(),
            ));
        }
        if matches!(entry[0], op::KERNEL | op::LAUNCH | op::KERNEL_WAIT) {
            entry[1] = entry[1].wrapping_sub(base);
        }
        if matches!(entry[0], op::KERNEL | op::LAUNCH) {
            for role in 0..3 {
                let address = entry[2 + 2 * role] as u64;
                if address != 0 {
                    retain(address);
                }
            }
        }
        relative.push(entry);
        relative.extend_from_slice(&entries[index + 1..index + count]);
        index += count;
    }
    Ok(relative)
}

fn close_segment(cur: &mut Segment, out: &mut Vec<Segment>) {
    if !cur.entries.is_empty() {
        out.push(std::mem::take(cur));
    }
}

/// The L1 bytes a list touches, sorted and merged: what its reads write
/// (`gather`), or what its writes read -- from record headers, without
/// expanding them, and over-approximated where that is simpler (safe: a wider
/// footprint only waits more). `None` when an entry's footprint is not
/// modelled -- anything but GDDR moves, fills and the move records -- which
/// keeps a region's slot reuse waiting for NC's release.
fn l1_footprint(entries: &[[u32; 8]], gather: bool) -> Option<Vec<std::ops::Range<u64>>> {
    use tt_isa::dm::{op, record, Entry, Transform, TILE_SLOT};
    let slots = |at: u32, n: u64| at as u64..at as u64 + n * TILE_SLOT;
    let mut ranges = Vec::new();
    let mut index = 0;
    while index < entries.len() {
        let head = entries[index];
        if head[0] == op::LOOP {
            return None;
        }
        let count = record::len(head[0]);
        if count > 1 {
            entries.get(index..index + count)?;
            match head[0] {
                record::READ_RUN if gather => ranges.push(slots(head[3], head[2] as u64)),
                record::WRITE_RUN if !gather => ranges.push(slots(head[3], head[2] as u64)),
                record::GATHER if gather => {
                    let kt = record::gather_kt(head[1]) as u64;
                    // A resident `A` is not written: its slots hold what an earlier gather read.
                    // A packed operand's tiles are slots of its format in L1
                    // (`record::gather_a_format`, `record::gather_b_format`).
                    if head[1] & record::GATHER_A_RESIDENT == 0 {
                        let a = record::gather_a_tile_format(head[1])
                            .map_or(TILE_SLOT, |f| f.slot_bytes());
                        let at = head[2] as u64;
                        ranges.push(at..at + head[5] as u64 * kt * a);
                    }
                    // A resident `B` likewise (`record::GATHER_B_RESIDENT`: copied there).
                    if head[1] & record::GATHER_B_RESIDENT == 0 {
                        let b = record::gather_b_tile_format(head[1])
                            .map_or(TILE_SLOT, |f| f.slot_bytes());
                        let at = head[3] as u64;
                        ranges.push(at..at + kt * head[7] as u64 * b);
                    }
                }
                record::SCATTER if !gather => {
                    let outputs = head[4] as u64 * head[6] as u64;
                    let stride = (head[2] as u64).max(TILE_SLOT);
                    ranges.push(head[1] as u64..head[1] as u64 + outputs * stride);
                }
                _ => return None,
            }
        } else {
            match Entry::decode(u32::MAX, head).ok()? {
                Entry::Move {
                    descriptor,
                    transform,
                } if (descriptor.op == op::WRITE) != gather => {
                    let mut len = descriptor.range.len();
                    if transform != Transform::None {
                        len = len.max(TILE_SLOT);
                    }
                    ranges.push(descriptor.l1 as u64..descriptor.l1 as u64 + len);
                }
                Entry::Fill { dst, .. } if gather => ranges.push(slots(dst, 1)),
                // A copy from another tile lands where a read would (`tile_op::reuse`); a credit
                // and its wait touch one word of the credit words or a channel's, no slot.
                Entry::L1Read { to, len, .. } if gather => {
                    ranges.push(to as u64..to as u64 + len as u64)
                }
                Entry::Credit { .. } | Entry::WaitCredit { .. } => {}
                // A stream's credit touches its counters, no slot; a multicast sender's writes
                // read its own slots (`tile_op::multicast`).
                Entry::Buffer { .. } => {}
                Entry::L1Multicast { from, len, .. } if !gather => {
                    ranges.push(from as u64..from as u64 + len as u64)
                }
                _ => return None,
            }
        }
        index += count;
    }
    ranges.sort_by_key(|range| range.start);
    let mut merged: Vec<std::ops::Range<u64>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        match merged.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => merged.push(range),
        }
    }
    Some(merged)
}

/// Whether two sorted, merged footprints share a byte (unknown ones do).
fn footprints_meet(
    a: &Option<Vec<std::ops::Range<u64>>>,
    b: &Option<Vec<std::ops::Range<u64>>>,
) -> bool {
    let (Some(a), Some(b)) = (a, b) else {
        return true;
    };
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].start < b[j].end && b[j].start < a[i].end {
            return true;
        }
        if a[i].end <= b[j].end {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

/// [`crate::program_cache::admitted`], for a cache of `cache` bytes.
fn admitted(words: usize, cache: u64) -> bool {
    words > 0 && words as u64 * 4 <= cache / 2
}

/// Put `entry`, a B entry, ahead of everything else `seg` runs: first in a packet's
/// reader section (NC's writes wait on credits only the reader and the roles release, so
/// they follow it too), or first in a plain list. `false`, and `seg` unchanged, if the
/// list is already as long as a list may be.
/// Unit 0's barrier counter and every unit's release word zeroed, through window `w`, and unit
/// 0's release rectangles written (`dm::BARRIER_RECTS`; none where `rects` is `None`).
fn write_barrier_words<T: Transport>(
    dev: &mut Device<T>,
    w: &tt_device::Window,
    tiles: &[NocCoord<Noc0>],
    rects: Option<&[(u32, u32)]>,
) -> Result<(), TensorError> {
    let Some(&leader) = tiles.first() else {
        return Ok(());
    };
    dev.write32(w, leader, tt_isa::dm::BARRIER_COUNTER, 0)?;
    let rects = rects.unwrap_or(&[]);
    dev.write32(w, leader, tt_isa::dm::BARRIER_RECTS, rects.len() as u32)?;
    for (i, &(hi, acks)) in rects.iter().enumerate() {
        let at = tt_isa::dm::BARRIER_RECTS + 4 + 8 * i as u64;
        dev.write32(w, leader, at, hi)?;
        dev.write32(w, leader, at + 4, acks)?;
    }
    for &tile in tiles {
        dev.write32(w, tile, tt_isa::dm::BARRIER_RELEASE, 0)?;
    }
    Ok(())
}

/// The rectangles a barrier release reaches (`dm::BARRIER_RECTS`): every tile of `tiles` but the
/// first (the leader's), each once, and no other tile -- a row's contiguous runs, merged down
/// rows where they match -- as `(NOC_RET_ADDR_HI on NoC #0, tile count)`, each checked against
/// the grid ([`multicast::Rect::new`]). `None` past `dm::BARRIER_RECTS_MAX`.
fn release_rects(grid: &Tensix, tiles: &[(u8, u8)]) -> Option<Vec<(u32, u32)>> {
    use tt_isa::noc::multicast::Rect;
    let mut rest: Vec<(u8, u8)> = tiles.iter().skip(1).copied().collect();
    rest.sort_unstable_by_key(|&(x, y)| (y, x));
    rest.dedup();
    // Each row's runs of adjacent columns, `(y, x0, x1)`.
    let mut runs: Vec<(u8, u8, u8)> = Vec::new();
    for &(x, y) in &rest {
        match runs.last_mut() {
            Some(r) if r.0 == y && r.2 + 1 == x => r.2 = x,
            _ => runs.push((y, x, x)),
        }
    }
    // Merged down the rows: `(x0, x1, y0, y1)`.
    let mut rects: Vec<(u8, u8, u8, u8)> = Vec::new();
    for (y, x0, x1) in runs {
        match rects
            .iter_mut()
            .find(|r| (r.0, r.1) == (x0, x1) && r.3 + 1 == y)
        {
            Some(r) => r.3 = y,
            None => rects.push((x0, x1, y, y)),
        }
    }
    if rects.len() > tt_isa::dm::BARRIER_RECTS_MAX as usize {
        return None;
    }
    rects
        .into_iter()
        .map(|(x0, x1, y0, y1)| {
            Rect::new(grid, x0, y0, x1, y1)
                .ok()
                .map(|r| (r.hi(tt_isa::noc::niu::Niu::Noc0), r.tile_count()))
        })
        .collect()
}

/// A captured stream's top-level `BARRIER` entries: `[arrivals, wait-only, the barriers both
/// stand for]` (`dm::op::BARRIER` words 4 and 5).
fn barrier_entries(stream: &[[u32; 8]]) -> [u32; 3] {
    let mut out = [0u32; 3];
    let mut i = 0;
    while i < stream.len() {
        let e = stream[i];
        if e[0] == tt_isa::dm::op::BARRIER {
            let wait = e[4] == 1;
            out[wait as usize] += 1;
            out[2] += if wait {
                e[tt_isa::dm::BARRIER_STANDS_FOR]
            } else {
                1
            };
        }
        i += tt_isa::dm::record::len(e[0]).max(1);
    }
    out
}

fn lead_with(seg: &mut Segment, entry: [u32; 8]) -> bool {
    if seg.entries.len() >= tt_isa::dm::LIST_MAX as usize {
        return false;
    }
    let packet = seg
        .entries
        .first()
        .is_some_and(|e| e[0] == tt_isa::dm::op::PAIR);
    let at = usize::from(packet);
    seg.entries.insert(at, entry);
    if packet {
        seg.entries[0][1] += 1;
    }
    for k in &mut seg.kernels {
        if *k >= at {
            *k += 1;
        }
    }
    for (w, _) in &mut seg.waits {
        if *w >= at {
            *w += 1;
        }
    }
    true
}

/// A unit's steps as ownership regions and control lists, for a program cache
/// of `cache` bytes (`Session::limit_program_cache`).
fn streaming_segments(steps: Vec<Step>, cache: u64) -> Result<Vec<Segment>, TensorError> {
    use crate::channel::Channel;
    use tt_isa::dataflow::{Action, Stream};
    use tt_isa::dm::op;
    let mut result = Vec::new();
    // Consecutive standalone transfers share one control list (and one queue
    // commit), as `control_segments` lays them out; consecutive `Transfer`s
    // share a packet (`transfer_segments`).
    let mut control = Vec::new();
    let mut transfers = Vec::new();
    let mut last_what = "";
    for item in execution_groups(steps, cache) {
        let blocks = match item {
            Item::Group(blocks) => blocks,
            Item::Step(Step::Kernel { roles, .. }) => {
                let reason = match roles
                    .iter()
                    .map(Vec::len)
                    .find(|&words| words > 0 && !admitted(words, cache))
                {
                    Some(words) => format!(
                        "a role program of {words} words exceeds half the {cache}-byte \
                         resident program cache"
                    ),
                    None => "it is not between a gather list and a scatter list".into(),
                };
                return Err(TensorError::Shape(format!(
                    "GDDR compute after `{last_what}` cannot form a resident \
                     gather/compute/scatter ownership region: {reason}"
                )));
            }
            Item::Step(step @ Step::Transfer { .. }) => {
                if !control.is_empty() {
                    result.extend(control_segments(std::mem::take(&mut control)));
                }
                if let Step::Transfer { what, .. } = &step {
                    last_what = what;
                }
                transfers.push(step);
                continue;
            }
            Item::Step(step) => {
                if !transfers.is_empty() {
                    result.extend(transfer_segments(std::mem::take(&mut transfers)));
                }
                if let Step::List { what, .. } = &step {
                    last_what = what;
                }
                control.push(step);
                continue;
            }
        };
        if !control.is_empty() {
            result.extend(control_segments(std::mem::take(&mut control)));
        }
        if !transfers.is_empty() {
            result.extend(transfer_segments(std::mem::take(&mut transfers)));
        }
        let capacity: u16 = if blocks[0].half.is_some() { 2 } else { 1 };
        let (input, output) = (
            Channel::local(0, Stream::Input, capacity),
            Channel::local(0, Stream::Output, capacity),
        );
        let mut segment = Segment {
            streaming: true,
            resident: true,
            ..Default::default()
        };
        let mut reader = vec![[op::LAUNCH, 0, 0, 0, 0, 0, 0, 0]];
        let mut sections = Vec::with_capacity(blocks.len());
        let depth = capacity as usize;
        // Only a gather at least `depth` batches in reuses a slot, against a
        // scatter at least `depth` batches before the end: a region of
        // `depth` batches or fewer (one block per unit, often) needs none.
        let batches = blocks.len();
        let footprints: Vec<_> = blocks
            .iter()
            .enumerate()
            .map(|(index, block)| {
                (
                    (index >= depth)
                        .then(|| l1_footprint(&block.gather.1, true))
                        .flatten(),
                    (index + depth < batches)
                        .then(|| l1_footprint(&block.scatter.1, false))
                        .flatten(),
                )
            })
            .collect();
        for (index, block) in blocks.into_iter().enumerate() {
            if segment.what.is_empty() {
                segment.what = block.gather.0;
            }
            last_what = block.scatter.0;
            segment.init = block.init;
            segment.mop = block.mop;
            segment.loops = block.loops.clone();
            segment.kernel_roles.push(block.roles);
            segment.kernel_loops.push(block.loops);
            // Before this batch's gather reuses its slot, the batch that last
            // used the slot must be packed: whatever L1 T2 wrote, it has
            // stopped. The staging layout keeps a gather off the outputs of
            // the batches since (the other half), but a batch up to that one
            // -- NC may lag `2 * depth - 1` behind, by the output credits --
            // must also be released if this gather lands on what its scatter
            // reads, as an unknown footprint is taken to. Disjoint, the gather
            // overlaps NC's writes.
            let reuse = (index + 1).saturating_sub(depth);
            let released = ((index + 1).saturating_sub(2 * depth)..reuse)
                .rev()
                .find(|&k| footprints_meet(&footprints[index].0, &footprints[k].1))
                .map_or(0, |k| k + 1);
            if released > 0 {
                reader.push([op::RELEASED, released as u32, 0, 0, 0, 0, 0, 0]);
            }
            if reuse > released {
                reader.push([op::RELEASED, reuse as u32, 1, 0, 0, 0, 0, 0]);
            }
            reader.push(input.credit(Action::Reserve));
            reader.extend(block.gather.1);
            reader.push(input.credit(Action::Push));
            // A planned capture keeps a list whose every write it dropped as a `WAIT`
            // (`Session::apply_plan`); NC's section only writes, and its credits keep the
            // batch's place.
            sections.push(
                block
                    .scatter
                    .1
                    .into_iter()
                    .filter(|e| *e != [op::WAIT, 0, 0, 0, 0, 0, 0, 0])
                    .collect(),
            );
            segment.steps += 3;
        }
        // A multicast sender's entries for a chunk (`tile_op::multicast`), up to its transfer
        // pop, run a chunk ahead of the results: strip `c + 1` goes out before NC waits for chunk
        // `c`'s output.
        let writer = crate::tile_op::multicast::writer_list(
            sections,
            output.credit(Action::Wait),
            output.credit(Action::Pop),
        );
        segment.roles = segment.kernel_roles.first().cloned();
        segment.kernels.push(1);
        segment.waits.push((reader.len() + 1, 0));
        reader.push([op::KERNEL_WAIT, 0, 0, 0, 0, 0, 0, 0]);
        segment.entries.push([
            op::PAIR,
            reader.len() as u32,
            writer.len() as u32,
            capacity as u32,
            0,
            0,
            0,
            0,
        ]);
        segment.entries.extend(reader);
        segment.entries.extend(writer);
        result.push(segment);
    }
    if !control.is_empty() {
        result.extend(control_segments(control));
    }
    if !transfers.is_empty() {
        result.extend(transfer_segments(transfers));
    }
    Ok(result)
}

/// One entry, or one whole op record (`tt_isa::dm::record`), which a list
/// never splits. A full list ends here; the mover waits for all of it before
/// it reports done, so the next list starts from a clean boundary.
fn push_entries(cur: &mut Segment, out: &mut Vec<Segment>, e: &[[u32; 8]]) {
    if cur.entries.len() + e.len() > tt_isa::dm::LIST_MAX as usize {
        close_segment(cur, out);
    }
    cur.entries.extend_from_slice(e);
}

/// A list step's entries into the current list, after a `WAIT` if
/// `wait_before` (the step before was a list too, whose slots these may reuse).
fn add_list(
    cur: &mut Segment,
    out: &mut Vec<Segment>,
    what: &'static str,
    entries: &[[u32; 8]],
    wait_before: bool,
) {
    use tt_isa::dm::op;
    if cur.what.is_empty() {
        cur.what = what;
    }
    if wait_before && !cur.entries.is_empty() {
        push_entries(cur, out, &[[op::WAIT, 0, 0, 0, 0, 0, 0, 0]]);
    }
    let mut i = 0;
    while i < entries.len() {
        let n = tt_isa::dm::record::len(entries[i][0]).min(entries.len() - i);
        push_entries(cur, out, &entries[i..i + n]);
        i += n;
        if cur.what.is_empty() {
            // A list that spilled into a new segment.
            cur.what = what;
        }
    }
    cur.steps += 1;
}

/// A kernel step as a `KERNEL` (or `LAUNCH`) placeholder in the current list,
/// closing it first if the kernel cannot join: one whose semaphores start
/// differently (a list's kernels share one setup), and -- since the fixed
/// slots hold one kernel at a time -- one whose programs differ from the
/// list's, unless every program involved is resident (`crate::program_cache`)
/// and together they fit the cache.
fn add_kernel(
    cur: &mut Segment,
    out: &mut Vec<Segment>,
    roles: Arc<[Vec<Instruction>; 3]>,
    init: Vec<runtime::SemaphoreInit>,
    mop: [Option<tt_isa::frontend::mop::MopConfig>; 3],
    loops: Arc<[Vec<crate::code::Loop>; 3]>,
    op_code: u32,
) {
    use tt_isa::dm::LIST_MAX;
    let resident = roles
        .iter()
        .all(|p| p.is_empty() || crate::program_cache::admitted(p.len()));
    let bytes: u64 = roles.iter().map(|p| p.len() as u64 * 4).sum();
    let seen = cur.kernel_roles.iter().any(|r| Arc::ptr_eq(r, &roles));
    let same_init = cur.init.is_empty() || cur.init == init;
    let fits = if resident {
        (cur.kernels.is_empty() || cur.resident)
            && (seen || cur.resident_bytes + bytes <= tt_isa::l1::PROGRAM_CACHE.len())
    } else {
        (cur.kernels.is_empty() || !cur.resident)
            && cur.roles.as_ref().is_none_or(|r| {
                Arc::ptr_eq(r, &roles)
                    || r.iter().zip(roles.iter()).all(|(a, b)| {
                        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.word() == y.word())
                    })
            })
    };
    let same_mop = cur.kernels.is_empty() || cur.mop == mop;
    // Resident programs carry their loops; fixed-slot kernels share one
    // program, so one table.
    let same_loops = resident || cur.kernels.is_empty() || cur.loops == loops;
    if !same_init || !same_mop || !same_loops || !fits || cur.entries.len() == LIST_MAX as usize {
        close_segment(cur, out);
    }
    cur.mop = mop;
    cur.loops = loops.clone();
    cur.resident = resident;
    if resident && !seen {
        cur.resident_bytes += bytes;
    }
    cur.kernel_roles.push(roles.clone());
    cur.kernel_loops.push(loops);
    if cur.what.is_empty() {
        cur.what = "matmul";
    }
    cur.roles = Some(roles);
    cur.init = init;
    cur.kernels.push(cur.entries.len());
    cur.entries.push([op_code, 0, 0, 0, 0, 0, 0, 0]);
    cur.steps += 1;
}

/// One double-buffered block: its gather, its kernel, its scatter.
struct Block {
    half: Option<u8>,
    gather: (&'static str, Vec<[u32; 8]>),
    roles: Arc<[Vec<Instruction>; 3]>,
    init: Vec<runtime::SemaphoreInit>,
    mop: [Option<tt_isa::frontend::mop::MopConfig>; 3],
    loops: Arc<[Vec<crate::code::Loop>; 3]>,
    scatter: (&'static str, Vec<[u32; 8]>),
}

/// A unit's steps, as [`control_segments`] lays them out.
enum Item {
    Step(Step),
    /// Consecutive double-buffered blocks to overlap.
    Group(Vec<Block>),
}

/// Blocks per group at most: a group is one list, and a block is a gather
/// record, a launch, a wait and a scatter record.
pub(crate) const GROUP_MAX: usize = 40;

/// What a linked group's list holds past its blocks' entries at most: the packet's header, launch,
/// last wait, a leading catch-up and a folded barrier ([`linked_groups`]).
pub(crate) const LINKED_LIST: usize = 8;
/// And past a block's: its credits and slot-reuse waits (`execution_groups`).
pub(crate) const LINKED_CHUNK: usize = 6 + 3;

/// [`crate::dm::PEER_WATCH`] on ttsim while [`Session::settle_after_refusal`] waits, in
/// simulated cycles: a unit that moved none of its words in as long has stopped. Silicon's 20 ms
/// is some 27M cycles; one pair's block on ttsim can outlast 1M.
const SETTLE_CYCLES: u64 = 5_000_000;

/// [`Session::probe_block_scores`]: a candidate's block, reuse and measured time, us, to the
/// score compared. A one-tile-row candidate that is no block has the block `[0, 0, 0]`.
pub type BlockScores = fn([usize; 3], tensor::Reuse, f64) -> f64;

/// Candidates [`tensor::BlockStream::Measured`] times for a product's question, at most: the
/// first ([`tensor::block_stream_candidates`]) and the climbs' ([`tensor::block_stream_neighbours`]).
pub const MEASURE_MOST: usize = 64;
/// Climbs a measured choice makes, from this many of the listed candidates timed fastest. One
/// climb from the fastest alone kept whichever peak the first round's order led to: H1's LoFi
/// product (`[2048,2048]@[2048,16384]`, BF16 x BFP8, 120 units) chose `[8, 4, 9]` (~1,470 us)
/// in three processes, climbing from `[7, 4, 9]`, and `[6, 4, 12]` (1,673 us) in one, whose
/// neighbours do not lead there (2026-11-14, card 0, `1794620711` against `1794620526`).
pub const MEASURE_STARTS: usize = 3;
/// Candidates within this share of the fastest are timed again ([`MEASURE_ROUNDS`]) before one
/// is kept: near ties are inside a replay's noise (H1's HiFi2 product chose `[9, 3, 9]`,
/// `[8, 3, 9]` and `[8, 2, 9]` in four processes, 1,971-2,025 us).
pub const MEASURE_TIE: f64 = 0.03;
/// Near ties ([`MEASURE_TIE`]) timed again, at most, the fastest first.
pub const MEASURE_FINALISTS: usize = 3;
/// Times each near tie takes in all, in interleaved rounds; the median of its scores decides.
pub const MEASURE_ROUNDS: usize = 3;
/// About how long a measured candidate's trace runs, us: copies of a small product enough for it.
pub const MEASURE_SPAN_US: f64 = 2000.0;
/// Copies of a product a measured candidate's trace holds, at most.
pub const MEASURE_COPIES_MOST: usize = 16;
/// What a climb's step must gain, a share of the time, to be taken.
pub const MEASURE_GAIN: f64 = 0.01;
/// Replays that warm a measured candidate's trace before it is timed ([`Session::time_product`]).
pub const MEASURE_WARMUPS: usize = 2;
/// Replays of a measured candidate's trace whose fastest is its time: what else the host does only
/// adds to one.
pub const MEASURE_RUNS: usize = 5;

/// How a measurement's line says a shortlist answered it ([`crate::shortlist`]).
const SHORT_BY: &str = "from an earlier build's fastest, ";

/// Compatible gather/compute/scatter batches, including single-buffered ones.
/// For an op whose units hand each other data by credits (`tile_op::reuse`: a credit wait on
/// one of the op-level credit words), each unit's jobs cut into groups of the same chunks, in
/// order, a hole (an empty job) as a placeholder for each group it stands for; `None` for any
/// other op.
///
/// The session queues an op's segments in rounds, every unit's first, then every unit's second,
/// and waits on a unit for room or a drain in the middle of a round. That wait is safe only if
/// what the unit's queued segments wait for on other units is in segments those units already
/// have: no later than its own round. A unit's lists, cut by their own entries, are not: a
/// holder's chunks carry a credit for each reader, so its segments hold fewer chunks than its
/// readers', which ran ahead of it into segments that waited on one the host had yet to queue
/// (H1's product on 120 tiles, card 0, 2026-10-28). Cut at the same chunks, with a hole where a
/// unit sits a round out ([`crate::tile_op::distribute::Shared`]), a segment waits only on the
/// same round's or earlier.
///
/// A job is a block a chunk (a gather list, a kernel, a scatter list); every job of the op has
/// as many chunks, and a group is as many chunks as the longest unit's fit one list. Jobs of
/// different chunk counts are taken only where each unit has one, and it is one list. A unit's first
/// job may lead with a list read ahead ([`tensor::BUSY_PREFETCH`]), which waits on no unit: where any
/// does, those lists are a round of their own before the first, a hole on a unit without one.
#[allow(clippy::type_complexity)]
pub(crate) fn linked_groups(
    jobs: &[tensor::Job],
    units: usize,
) -> Result<Option<Vec<Vec<Option<Vec<Step>>>>>, TensorError> {
    use tt_isa::dm::{op, CREDITS, CREDITS_END, LIST_MAX};
    // The mesh's arrival word (`crate::mesh::ARRIVED`) is waited on by one unit's op alone,
    // filled from another card: not a link between this op's units.
    let mesh = tt_isa::dm::credit_word(crate::mesh::ARRIVED);
    let linked = jobs.iter().flatten().any(|step| match step {
        Step::List { entries, .. } => entries.iter().any(|e| {
            e[0] == op::WAIT_CREDIT
                && e[1] != mesh
                && (CREDITS..CREDITS_END).contains(&(e[1] as u64))
        }),
        _ => false,
    });
    if !linked {
        return Ok(None);
    }
    let refuse = |why: &str| Err(TensorError::Shape(format!("a linked op: {why}")));
    // A job's list read ahead, and its chunks.
    let split = |job: &'_ [Step]| -> usize {
        usize::from(
            matches!(job.first(), Some(Step::List { what, .. }) if *what == tensor::BUSY_PREFETCH),
        )
    };
    let mut leads = false;
    let mut chunks = None;
    let mut uneven = false;
    let mut widest = 0usize;
    for (j, job) in jobs.iter().enumerate().filter(|(_, j)| !j.is_empty()) {
        let (lead, job) = job.split_at(split(job));
        if let Some(Step::List { entries, .. }) = lead.first() {
            if j >= units {
                return refuse("a list read ahead of a job not its unit's first");
            }
            if entries.iter().any(|e| e[0] == op::WAIT_CREDIT) {
                return refuse("a list read ahead waits on a unit");
            }
            leads = true;
        }
        if job.len() % 3 != 0 {
            return refuse("a job is not whole chunks");
        }
        uneven |= *chunks.get_or_insert(job.len() / 3) != job.len() / 3;
        for block in job.chunks(3) {
            let (Step::List { entries: g, .. }, Step::Kernel { .. }, Step::List { entries: s, .. }) =
                (&block[0], &block[1], &block[2])
            else {
                return refuse("a chunk is not a gather, a kernel and a scatter");
            };
            widest = widest.max(g.len() + s.len());
        }
    }
    let Some(chunks) = chunks else {
        return Ok(None);
    };
    if uneven {
        // Jobs of different chunk counts cannot be cut at the same chunks: only whole, a unit's
        // one job in one list, so that all any unit waits for is in the first round.
        let entries = |job: &tensor::Job| -> usize {
            let lists = job.iter().map(|step| match step {
                Step::List { entries, .. } => entries.len(),
                _ => 0,
            });
            lists.sum::<usize>() + job.len() / 3 * LINKED_CHUNK + LINKED_LIST
        };
        let whole =
            |job: &tensor::Job| entries(job) <= LIST_MAX as usize && job.len() / 3 <= GROUP_MAX;
        if leads || jobs.len() > units || !jobs.iter().all(whole) {
            return refuse("its jobs have different chunk counts, and are not one list each");
        }
        let mut out: Vec<Vec<Option<Vec<Step>>>> = jobs
            .iter()
            .map(|job| {
                (!job.is_empty())
                    .then(|| Some(job.clone()))
                    .into_iter()
                    .collect()
            })
            .collect();
        out.resize(units, Vec::new());
        return Ok(Some(out));
    }
    let per = (LIST_MAX as usize - LINKED_LIST) / (widest + LINKED_CHUNK);
    let k = per.clamp(1, GROUP_MAX);
    // Not inside a weight-stream product's subblock: its later chunks go with its first, as many
    // subblocks a list as the entries of the unit with the most leave room for.
    let held = |c: usize| {
        jobs.iter().any(|job| {
            matches!(job.get(3 * c), Some(Step::List { what, .. })
                if *what == crate::matmul::weight_stream::HELD)
        })
    };
    let mut cuts: Vec<usize> = (0..chunks).step_by(k).collect();
    // Nor by the widest chunk where a job's first is far wider than the rest.
    let summed = jobs.iter().flatten().any(
        |step| matches!(step, Step::List { what, .. } if *what == crate::attention_bounded::GATHER),
    );
    if summed || (0..chunks).any(held) {
        let entries = |job: &tensor::Job, c: usize| -> usize {
            let lists = job[3 * c..3 * c + 3].iter().map(|step| match step {
                Step::List { entries, .. } => entries.len(),
                _ => 0,
            });
            lists.sum::<usize>() + LINKED_CHUNK
        };
        let starts: Vec<usize> = (0..chunks).filter(|&c| !held(c)).chain([chunks]).collect();
        let fits = |a: usize, b: usize| {
            let whole = |job: &tensor::Job| {
                (a..b).map(|c| entries(job, c)).sum::<usize>() + LINKED_LIST <= LIST_MAX as usize
            };
            b - a <= GROUP_MAX && jobs.iter().filter(|j| !j.is_empty()).all(whole)
        };
        cuts = vec![0];
        for w in starts.windows(2) {
            let from = *cuts.last().expect("the first");
            if !fits(from, w[1]) {
                if w[0] == from || !fits(w[0], w[1]) {
                    return refuse("a subblock's chunks do not fit one list");
                }
                cuts.push(w[0]);
            }
        }
    }
    let groups = cuts.len();
    cuts.push(chunks);
    let mut out: Vec<Vec<Option<Vec<Step>>>> = vec![Vec::new(); units];
    for (j, job) in jobs.iter().enumerate() {
        let unit = &mut out[j % units];
        let (lead, job) = job.split_at(split(job));
        if leads && j < units {
            unit.push((!lead.is_empty()).then(|| lead.to_vec()));
        }
        if job.is_empty() {
            unit.extend(std::iter::repeat_with(|| None).take(groups));
            continue;
        }
        unit.extend(
            cuts.windows(2)
                .map(|w| Some(job[3 * w[0]..3 * w[1]].to_vec())),
        );
    }
    // Trailing holes stand for nothing.
    for unit in &mut out {
        while unit.last().is_some_and(Option::is_none) {
            unit.pop();
        }
    }
    Ok(Some(out))
}

fn execution_groups(steps: Vec<Step>, cache: u64) -> Vec<Item> {
    use tt_isa::dm::LIST_MAX;
    let mut items: Vec<Item> = Vec::new();
    let mut run: Vec<Block> = Vec::new();
    let mut run_entries = 0usize;
    let flush = |run: &mut Vec<Block>, items: &mut Vec<Item>| {
        if !run.is_empty() {
            items.push(Item::Group(std::mem::take(run)));
        }
    };
    let mut steps = steps.into_iter().peekable();
    let mut last_half: Option<u8> = None;
    let mut resident_bytes = 0u64;
    let mut seen: Vec<Arc<[Vec<Instruction>; 3]>> = Vec::new();
    while let Some(step) = steps.next() {
        // A block: this list, then a kernel staged in a half, then a list.
        let is_block = matches!(step, Step::List { .. })
            && matches!(steps.peek(), Some(Step::Kernel { roles, .. })
                if roles.iter().all(|p| p.is_empty() || admitted(p.len(), cache)));
        if !is_block {
            flush(&mut run, &mut items);
            last_half = None;
            items.push(Item::Step(step));
            continue;
        }
        let Step::List { what, entries } = step else {
            unreachable!()
        };
        let Some(Step::Kernel {
            roles,
            init,
            mop,
            loops,
            half,
        }) = steps.next()
        else {
            unreachable!()
        };
        let scatter = match steps.next() {
            Some(Step::List { what, entries }) => (what, entries),
            other => {
                // Not a block after all: put it back as plain steps.
                flush(&mut run, &mut items);
                last_half = None;
                items.push(Item::Step(Step::List { what, entries }));
                items.push(Item::Step(Step::Kernel {
                    roles,
                    init,
                    mop,
                    loops,
                    half: None,
                }));
                if let Some(o) = other {
                    items.push(Item::Step(o));
                }
                continue;
            }
        };
        // Its credits (reserve, push, wait, pop) and up to two slot-reuse
        // waits (`streaming_segments`).
        let block_entries = entries.len() + scatter.1.len() + 6;
        let bytes: u64 = roles.iter().map(|p| p.len() as u64 * 4).sum();
        let new = !seen.iter().any(|r| Arc::ptr_eq(r, &roles));
        let joins = !run.is_empty()
            && (half != last_half && half.is_some() && last_half.is_some() || half.is_none() && last_half.is_none())
            && run.len() < GROUP_MAX
            && run_entries + block_entries + 3 < LIST_MAX as usize
            && (!new || resident_bytes + bytes + 3 * (4 + 4 * (run.len() + 1)) as u64 * 4 <= cache)
            // Not the loops: a group's programs are all resident, and a
            // resident program carries its own (`add_kernel`) -- an
            // element-wise run's repeat its tile count.
            && run
                .last()
                .is_some_and(|b| b.init == init && b.mop == *mop);
        if !joins {
            flush(&mut run, &mut items);
            run_entries = 0;
            resident_bytes = 0;
            seen.clear();
        }
        if !seen.iter().any(|r| Arc::ptr_eq(r, &roles)) {
            resident_bytes += bytes;
            seen.push(roles.clone());
        }
        run_entries += block_entries;
        last_half = half;
        run.push(Block {
            half,
            gather: (what, entries),
            roles,
            init,
            mop: *mop,
            loops,
            scatter,
        });
    }
    flush(&mut run, &mut items);
    items
}

/// The events unit stream `uc`'s entries `range` could stamp in the profile mode, at most, in
/// [`crate::profile_mode::Detail::Ops`], `Full` and `Pipeline`: three a stamped entry (its begin and end and a
/// `KICK` or `ROLES_DONE` inside), and for a `PAIR_CALL`, its reader section's entries (B runs them;
/// NC, which runs the writer's, does not stamp). B also stamps each fetch of a chunk of the stream
/// or of a reader section and the chunk's patch, an outer chunk's read ahead, a pair's start, its
/// read ahead and its wait for its writer, and each prefetch `WAIT`
/// (`tt_isa::dm::trace_mode::FETCH`, `PATCH`, `READ_AHEAD`, `PAIR_START`, `WRITER_WAIT`,
/// `PREFETCH_WAIT`): two events each, and `range` may touch one chunk more than it fills. A prefetch `GATHER` adds its two `READ_BYTES` marks
/// (`crate::profile_mode::PREFETCH_MARKS`), here though the second may fall under a later op.
/// `Pipeline` stamps as `Ops` does and one base after a kernel
/// ([`crate::profile_mode::ProfileOptions::stamps`]), and logs its batch tables in B's batch log:
/// a header and the roles' run totals a kernel and six words a batch, one input `CB` reserve each,
/// charged to the window at the log's rate ([`crate::profile_mode::batch_log_cost`]).
/// Empty RISCV NC's entry log (`tt_isa::dm::nc_log`) on `tile` and disarm it, with no counter
/// table (`tt_isa::dm::nc_counters`: L1 outlives a process, so a stale one is never taken up).
fn clear_nc_log<T: Transport>(
    dev: &mut Device<T>,
    window: &tt_device::Window,
    tile: NocCoord<Noc0>,
) -> Result<(), TransportError> {
    dev.write32(window, tile, tt_isa::dm::nc_counters::GENERATION, 0)?;
    dev.write32(window, tile, tt_isa::dm::nc::LOG, 0)?;
    dev.write32(window, tile, tt_isa::dm::nc::LOG + 4, 0)?;
    dev.write32(window, tile, tt_isa::dm::Mover::NC.at(tt_isa::dm::TRACE), 0)
}

/// Read B's rows (`tt_isa::dm::b_totals`) and empty the table.
fn take_totals<T: Transport>(
    dev: &mut Device<T>,
    w: &tt_device::Window,
    tile: NocCoord<Noc0>,
) -> Result<crate::profile_mode::waits::UnitRows, TransportError> {
    use tt_isa::dm::{b_totals as bt, BATCH_LOG};
    let mut head = [0u8; 8];
    dev.read(w, tile, BATCH_LOG, &mut head)?;
    let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let (used, lost) = (word(&head[..4]).min(bt::ROWS), word(&head[4..]));
    if used == 0 && lost == 0 {
        return Ok(Default::default());
    }
    let mut bytes = vec![0u8; (used * bt::ROW_WORDS * 4) as usize];
    dev.read(w, tile, bt::row(0), &mut bytes)?;
    dev.write(w, tile, BATCH_LOG, &[0; 8])?;
    let words: Vec<u32> = bytes.chunks_exact(4).map(word).collect();
    Ok(crate::profile_mode::waits::UnitRows {
        rows: crate::profile_mode::waits::Row::parse(&words),
        lost,
    })
}

/// Give `tile`'s RISCV NC the counter table it samples at each logged pair
/// (`tt_isa::dm::nc_counters`): the table, then its generation, which NC takes up at its next
/// sample. Every unit with a mover gets it, at the profile's start or as the unit starts during it.
fn write_counter_table<T: Transport>(
    dev: &mut Device<T>,
    window: &tt_device::Window,
    tile: NocCoord<Noc0>,
    table: &crate::profile_mode::CounterTable,
    generation: u32,
) -> Result<(), TransportError> {
    // NC reads generation 0 as no table: one written under it would never be sampled.
    if generation == 0 {
        return Err(TransportError::Hazard {
            address: tt_isa::dm::nc_counters::GENERATION,
            reason: "a counter table's generation is never 0: NC would take up none",
        });
    }
    let base = tt_isa::dm::nc_counters::COUNTS;
    for (i, w) in table.words().into_iter().enumerate() {
        dev.write32(window, tile, base + 4 * i as u64, w)?;
    }
    dev.write32(window, tile, tt_isa::dm::nc_counters::LOADED, 0)?;
    dev.write32(
        window,
        tile,
        tt_isa::dm::nc_counters::GENERATION,
        generation,
    )
}

/// RISCV NC's entry log on `tile` (`tt_isa::dm::nc_log`): its record words and the records it
/// lost, read and emptied for the next. Read while NC is between lists (after a sync).
fn take_nc_log<T: Transport>(
    dev: &mut Device<T>,
    window: &tt_device::Window,
    tile: NocCoord<Noc0>,
) -> Result<(Vec<u32>, u32), TransportError> {
    use tt_isa::dm::{nc, nc_log};
    let used = dev
        .read32(window, tile, nc::LOG)?
        .min(nc::LOG_WORDS - nc_log::HEADER_WORDS);
    let lost = dev.read32(window, tile, nc::LOG + 4)?;
    if used == 0 && lost == 0 {
        return Ok((Vec::new(), 0));
    }
    let mut bytes = vec![0u8; used as usize * 4];
    if used > 0 {
        let at = nc::LOG + 4 * u64::from(nc_log::HEADER_WORDS);
        dev.read(window, tile, at, &mut bytes)?;
    }
    dev.write32(window, tile, nc::LOG, 0)?;
    dev.write32(window, tile, nc::LOG + 4, 0)?;
    let log = bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    Ok((log, lost))
}

fn op_stamps(
    uc: &trace::UnitCapture,
    calls: &trace::CallIndex,
    range: core::ops::Range<usize>,
) -> [u32; crate::profile_mode::DETAILS] {
    use crate::profile_mode::{Detail, ProfileOptions, DETAILS};
    let options = |detail| ProfileOptions {
        detail,
        ..ProfileOptions::default()
    };
    let details = [
        options(Detail::Ops),
        options(Detail::Full),
        options(Detail::Pipeline),
        options(Detail::Release),
    ];
    let mut count = [0u32; DETAILS];
    debug_assert_eq!(details.len() + 1, DETAILS);
    let mut log_words = 0u32;
    let mut nc_words = 0u32;
    let mut add = |entries: &[[u32; 8]]| {
        let mut i = 0;
        while i < entries.len() {
            let head = entries[i][0];
            for (c, d) in count.iter_mut().zip(&details) {
                *c += d.stamps(head);
            }
            if head == tt_isa::dm::op::WAIT && entries[i][1] == tt_isa::dm::WAIT_PREFETCH {
                count[0] += 2;
                count[2] += 2;
                count[3] += 2;
            }
            use tt_isa::dataflow::{Action, Stream};
            if head == tt_isa::dm::op::CB
                && Stream::decode(entries[i][1]) == Some(Stream::Input)
                && Action::decode(entries[i][2]) == Some(Action::Reserve)
            {
                log_words += tt_isa::mailbox::BATCH_TIME_WORDS * 2;
            }
            if matches!(head, tt_isa::dm::op::KERNEL | tt_isa::dm::op::KERNEL_WAIT) {
                // A record's header and the three roles' run totals.
                log_words += 1 + 3 * tt_isa::mailbox::ROLE_TOTAL_WORDS;
            }
            use tt_isa::dm::record;
            if head == record::GATHER && entries[i][1] & record::GATHER_PREFETCH != 0 {
                for c in &mut count {
                    *c += crate::profile_mode::PREFETCH_MARKS;
                }
            }
            i += (tt_isa::dm::record::len(head) as usize).max(1);
        }
    };
    let chunks = |n: usize| 2 * n.div_ceil(tt_isa::dm::TRACE_CHUNK_ENTRIES as usize) as u32;
    // A stream chunk's fetch, patch and read ahead.
    let fetches = 3 * (chunks(range.len()) + 2);
    let mut waits = 0;
    let mut i = range.start;
    while i < range.end.min(uc.stream.len()) {
        let head = uc.stream[i][0];
        if head == tt_isa::dm::op::PAIR_CALL {
            // Its start, its read ahead and its wait for its writer.
            waits += 6;
            if let Some(k) = calls.get(i) {
                if let Some(reader) = uc.pending_sections.get(2 * k) {
                    // Each reader chunk's fetch and patch.
                    waits += 2 * chunks(reader.len());
                    add(reader);
                }
                if let Some(writer) = uc.pending_sections.get(2 * k + 1) {
                    nc_words += nc_log_words(writer);
                }
            }
        } else {
            add(&uc.stream[i..i + 1]);
        }
        i += (tt_isa::dm::record::len(head) as usize).max(1);
    }
    count[2] += crate::profile_mode::batch_log_cost(log_words);
    count[2] += crate::profile_mode::nc_log_cost(nc_words);
    // Tile counters at the default detail: its stamps, and NC's log.
    let ops = count[Detail::Ops as usize];
    count[crate::profile_mode::OPS_WITH_COUNTERS] =
        ops + crate::profile_mode::nc_log_cost(nc_words);
    count.map(|c| c + fetches + waits)
}

/// The words RISCV NC's entry log (`tt_isa::dm::nc_log`) takes for a writer section run as its
/// trace chunks, as the firmware logs it: a record an entry, but one for a run of a tag that
/// coalesces; a settle before the first entry after a multicast run; and an anchor (two words), a
/// settle and an end a chunk.
fn nc_log_words(writer: &[[u32; 8]]) -> u32 {
    use tt_isa::dm::{nc_log, op, MCAST_RUN_ACKS, TRACE_CHUNK_ENTRIES};
    let settle = nc_log::tag(nc_log::SETTLE, 0);
    let mut words = 0u32;
    let mut last = None;
    let mut run = false;
    let mut i = 0;
    while i < writer.len() {
        if i % TRACE_CHUNK_ENTRIES as usize == 0 {
            words += 4;
            (last, run) = (None, false);
        }
        let w = &writer[i];
        let tag = nc_log::tag_for(w);
        let of_run = w[0] == op::WRITE_L1_MCAST && w[6] == MCAST_RUN_ACKS;
        if run && !of_run {
            words += 1;
            last = Some(settle);
        }
        if !(last == Some(tag) && nc_log::coalesces(tag)) {
            words += 1;
        }
        (last, run) = (Some(tag), of_run);
        i += (tt_isa::dm::record::len(w[0])).max(1);
    }
    words
}

/// Unit `u`'s `BARRIER` entries in its stream `uc`, in order: an arrival at the op whose entries
/// hold it, or a wait standing for the barriers the unit sat out (`dm::BARRIER_STANDS_FOR`).
fn unit_barriers(
    uc: &trace::UnitCapture,
    u: usize,
    ops: &[trace::OpRecord],
) -> Vec<crate::profile_mode::UnitBarrier> {
    let mut owners: Vec<(core::ops::Range<usize>, u32)> = ops
        .iter()
        .enumerate()
        .map(|(k, o)| (o.entries[u].clone(), k as u32))
        .filter(|(r, _)| r.start < r.end)
        .collect();
    owners.sort_by_key(|(r, _)| r.start);
    let mut out = Vec::new();
    let mut i = 0;
    while i < uc.stream.len() {
        let e = uc.stream[i];
        if e[0] == tt_isa::dm::op::BARRIER {
            out.push(if e[4] == 1 {
                crate::profile_mode::UnitBarrier {
                    arrival_of: None,
                    counts: e[tt_isa::dm::BARRIER_STANDS_FOR],
                }
            } else {
                let at = owners.partition_point(|(r, _)| r.start <= i);
                crate::profile_mode::UnitBarrier {
                    arrival_of: at
                        .checked_sub(1)
                        .map(|j| &owners[j])
                        .filter(|(r, _)| r.contains(&i))
                        .map(|(_, k)| *k),
                    counts: 1,
                }
            });
        }
        i += (tt_isa::dm::record::len(e[0]) as usize).max(1);
    }
    out
}

/// [`trace::OpRecord::shape`] of an op laid out as `queues`: each unit's steps, their kinds and
/// entry counts. Not their contents, which name the capture's own GDDR addresses.
///
/// Kept on disk with a residency plan, so made by a hasher without a random state; `std` does not
/// promise it across releases ([`std_hash`]).
fn shape_of(queues: &[Vec<Step>]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for (u, steps) in queues.iter().enumerate() {
        (u, steps.len()).hash(&mut h);
        for step in steps {
            match step {
                Step::List { what, entries } => (0u8, *what, entries.len()).hash(&mut h),
                Step::Kernel { .. } => 1u8.hash(&mut h),
                Step::Transfer {
                    what,
                    depth,
                    batches,
                } => {
                    (2u8, *what, *depth, batches.len()).hash(&mut h);
                    for b in batches {
                        (b.read.len(), b.write.len()).hash(&mut h);
                    }
                }
            }
        }
    }
    h.finish()
}

/// What `std`'s hasher makes of a constant, folded into the plan store's fingerprint: a toolchain
/// whose [`shape_of`] would differ reads no plan of this one's.
fn std_hash() -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (0u8, "shape", usize::MAX).hash(&mut h);
    h.finish()
}

/// Add what unit stream `uc`'s entries `range` move through GDDR to `bytes`: for a `PAIR_CALL`, both
/// its sections (B runs the reader's, NC the writer's).
fn op_bytes(
    uc: &trace::UnitCapture,
    calls: &trace::CallIndex,
    range: core::ops::Range<usize>,
    on: (u32, u32),
    touched: &mut crate::profile_mode::Touched,
    bytes: &mut crate::profile_mode::OpBytes,
) {
    use crate::profile_mode::entries::Core;
    let mut i = range.start;
    while i < range.end.min(uc.stream.len()) {
        let head = uc.stream[i][0];
        let n = (tt_isa::dm::record::len(head) as usize).max(1);
        if head == tt_isa::dm::op::PAIR_CALL {
            bytes.count_on(&uc.stream[i..i + 1], Some(on), Core::B, None);
            if let Some(k) = calls.get(i) {
                let sections = uc.pending_sections.iter().skip(2 * k);
                for (section, core) in sections.zip(Core::ALL) {
                    bytes.count_on(section, Some(on), core, Some(touched));
                }
            }
        } else {
            bytes.count_on(
                &uc.stream[i..(i + n).min(uc.stream.len())],
                Some(on),
                Core::B,
                Some(touched),
            );
        }
        i += n;
    }
}

impl<T: Transport> Session<T> {
    /// Bring `dev` up for compute on the tiles `choice` names.
    ///
    /// `register_cleanup` is step 3: given the transport and a chosen tile, it
    /// arranges for [`ALL_BABIES_HELD`] to be written to the tile's
    /// `SOFT_RESET_0` however the process ends, returning whatever must be
    /// kept alive for that to stay true. It is called once per tile, only once
    /// every tile is known to exist. [`Session::open_card`] supplies the
    /// driver's.
    pub fn open(
        mut dev: Device<T>,
        images: RoleImages<'static>,
        choice: TileChoice,
        mut register_cleanup: impl FnMut(
            &mut T,
            NocCoord<Noc0>,
        ) -> Result<
            Option<Box<dyn std::any::Any + Send>>,
            TransportError,
        >,
    ) -> Result<Self, SessionError> {
        refuse_retired_settings(|variable| std::env::var(variable).ok())?;
        let grid = tensix_grid(&mut dev)?;
        let have = grid.tile_count();
        // The tiles to try, in order, how many to keep, and whether a wedged
        // one is an error (a tile named exactly) or skipped with a warning.
        let (candidates, want, strict): (Vec<(u8, u8)>, usize, bool) = match choice {
            TileChoice::Exactly(x, y) => (vec![(x, y)], 1, true),
            TileChoice::First => {
                let mut all: Vec<(u8, u8)> = grid.tiles::<Noc0>().map(|t| (t.x(), t.y())).collect();
                all.sort_unstable();
                (all, 1, false)
            }
            TileChoice::Count(n) if n == 0 || n > have => {
                return Err(SessionError::TooFewTiles { asked: n, have })
            }
            TileChoice::Count(n) => (
                grid.tiles::<Noc0>().map(|t| (t.x(), t.y())).collect(),
                n,
                false,
            ),
            TileChoice::All => (
                grid.tiles::<Noc0>().map(|t| (t.x(), t.y())).collect(),
                usize::MAX,
                false,
            ),
            TileChoice::Rect { cols, rows } => {
                let all: Vec<(u8, u8)> = grid.tiles::<Noc0>().map(|t| (t.x(), t.y())).collect();
                let mut ys: Vec<u8> = all.iter().map(|t| t.1).collect();
                ys.dedup();
                let picked: Vec<(u8, u8)> = ys
                    .iter()
                    .take(rows)
                    .flat_map(|&y| all.iter().filter(move |t| t.1 == y).take(cols))
                    .copied()
                    .collect();
                if cols == 0 || rows == 0 || picked.len() != cols * rows {
                    return Err(SessionError::TooFewTiles {
                        asked: cols * rows,
                        have: picked.len(),
                    });
                }
                (picked, cols * rows, true)
            }
        };
        for &(x, y) in &candidates {
            if !grid.contains(x, y) {
                return Err(SessionError::NoSuchTile {
                    x,
                    y,
                    columns: grid.columns().collect(),
                });
            }
        }
        let math = crate::sfpu::approx::MathMode::from_env().map_err(SessionError::Math)?;
        let mut session = Session {
            dataflow: DataflowStats::default(),
            dev,
            units: Vec::new(),
            grid,
            images,
            profile: runtime::Profile::default(),
            pipeline: true,
            spread: Spread::All,
            capture_spread: None,
            matmul_k_block_limit: None,
            thin_matmul_reads: true,
            packed_thin_a: true,
            stacked_a: true,
            packed_rms: true,
            rms_divide: true,
            prefetch_keeps_units: true,
            packed_twins_on: true,
            twins: Vec::new(),
            constant_twins: Vec::new(),
            stale_twins: Vec::new(),
            volatile_twins: Vec::new(),
            capture_twins: Vec::new(),
            // `TT_BARRIER_RELEASE=0`: every unit polls unit 0's counter, as before.
            barrier_release: std::env::var("TT_BARRIER_RELEASE").map_or(true, |v| v != "0"),
            weight_stream: std::env::var("TT_WEIGHT_STREAM").map_or(true, |v| v != "0"),
            // B arrives at once and waits later (docs/learnings/streaming-dataflow-architecture.md).
            split_barriers: crate::dm::SPLIT_BARRIERS_DEFAULT,
            // `TT_BARRIER_PRUNE=0`: a capture keeps every barrier.
            barrier_prune: std::env::var("TT_BARRIER_PRUNE").map_or(true, |v| v != "0"),
            last_prune: None,
            // `TT_FOLLOW_RUNS=1`: an element-wise op follows its operand's runs.
            follow_runs: std::env::var("TT_FOLLOW_RUNS").is_ok_and(|v| v == "1"),
            last_runs: None,
            release_rects: None,
            streamed_k: true,
            weight_prefetch: true,
            // `TT_PREFETCH_UNITS=<n>`: a development knob for the sweep of
            // `docs/guide/matmul.md`.
            prefetch_units: units_from_env("TT_PREFETCH_UNITS", PREFETCH_UNITS),
            // `TT_STREAM_PREFETCH=0` turns it off.
            stream_prefetch: std::env::var("TT_STREAM_PREFETCH").map_or(true, |v| v != "0"),
            softmax_mode: crate::softmax::Mode::default(),
            // `TT_MATMUL_BLOCK=off|auto|measured|mb,kq,nb`, `measured` when unset
            // (`docs/guide/matmul.md`, `docs/learnings/dataflow-compiler.md`).
            block_stream: tensor::BlockStream::from_env(),
            reuse: tensor::Reuse::Off,
            block_scores: None,
            measurement: true,
            pending_flops: 0,
            pending_flop_phases: 0,
            pending_sfpu_flops: 0,
            // `TT_STREAM_PREFETCH_UNITS=<n>`: as `TT_PREFETCH_UNITS`.
            stream_prefetch_units: units_from_env("TT_STREAM_PREFETCH_UNITS", PREFETCH_UNITS),
            // `TT_PREFETCH_ANCHOR=last|own-oldest`: a development knob for
            // `docs/guide/matmul.md`.
            anchor_mode: prefetch_anchor_from_env(),
            prefetch_anchor: Vec::new(),
            // The product's own units read their first job's `B` ahead too; `TT_BUSY_PREFETCH=0`
            // turns it off. On by default since NC stopped draining B's prefetch ID at a list's end
            // (`docs/learnings/performance-log.md`): a 1.7B step 19.51 -> 18.40 ms at the
            // prefetch cap of 2 (`dm::PREFETCH_CAP_DEFAULT`), nothing measured slower.
            busy_prefetch: std::env::var("TT_BUSY_PREFETCH").map_or(true, |v| v != "0"),
            // On by default since 2026-11-04 (`docs/guide/storage-formats.md`): a
            // 1.7B decode step ~10% faster on card 1, bit for bit, with prefill, eager blocks and
            // GDDR unchanged (the weight held once). `TT_WEIGHT_COLUMNS=0` turns it off.
            column_weights: std::env::var("TT_WEIGHT_COLUMNS").map_or(true, |v| v != "0"),
            // On by default since 2026-11-07 (`docs/guide/matmul.md`; the
            // owner's call over its narrow kill): a 1.7B decode step 10.04 / 11.20 ->
            // 9.82 / 10.98 ms on card 1, bit for bit. `TT_EVEN_DEAL=0` turns it off.
            even_deal: std::env::var("TT_EVEN_DEAL").map_or(true, |v| v != "0"),
            // On by default since 2026-10-29 (`docs/learnings/performance-log.md`): a 1.7B step
            // 11.32 / 12.69 -> 10.95 / 12.16 ms at 32 / 256 tokens on card 1, bit for bit;
            // `TT_READ_AHEAD_EARLY=0` turns it off.
            read_ahead_early: std::env::var("TT_READ_AHEAD_EARLY").map_or(true, |v| v != "0"),
            // `TT_IDLE_AHEAD_EARLY=1` turns it on (`docs/learnings/failed-approaches.md`: not
            // faster, so off).
            idle_ahead_early: std::env::var("TT_IDLE_AHEAD_EARLY").is_ok_and(|v| v == "1"),
            busy_anchor: None,
            busy_moves: Vec::new(),
            prefetch_lists: Vec::new(),
            prefetch_waits: Vec::new(),
            // `TT_L1_REGION=<bytes>`: captures keep that much of each unit's `DATA` arena, at its
            // top, for a persistent region (`docs/guide/l1-residency.md`).
            l1_region: std::env::var("TT_L1_REGION")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
            // Captures that can run twice are planned (`docs/guide/l1-residency.md`), each
            // region what its plan uses, at most 96 KiB, unless `TT_RESIDENCY=0`;
            // `TT_RESIDENCY_REGION=<bytes>` keeps that many in both passes instead
            // (`Session::set_residency_fixed`), for measurement.
            residency_region: match (
                std::env::var("TT_RESIDENCY").is_ok_and(|v| v == "0"),
                residency_region_from_env(),
            ) {
                (true, _) => 0,
                (false, fixed) => fixed.unwrap_or(RESIDENCY_REGION),
            },
            residency_fixed: residency_region_from_env().is_some(),
            capture_reuse: std::env::var("TT_CAPTURE_REUSE").is_ok_and(|v| v == "1"),
            scratch_sharing: false,
            lend: None,
            outlived: Default::default(),
            left_in_scratch: Default::default(),
            lent: false,
            scratch_due: Default::default(),
            mover_restore: !std::env::var("TT_MOVER_RESTORE").is_ok_and(|v| v == "0"),
            trace_piece_bytes: None,
            program_segments: true,
            cleared: Default::default(),
            scattered: Default::default(),
            uncleared: "no clear since the session opened",
            paused_protected: Vec::new(),
            mover_restored_bytes: 0,
            kept_replays: 0,
            moved_replays: 0,
            probe_planned_region: None,
            planned_base: None,
            serial: next_serial(),
            claimed_by: None,
            residency_rows: residency_rows_from_env(),
            residency_drop: std::env::var("TT_RESIDENCY_DROP").map_or(true, |v| v != "0"),
            last_plan: None,
            last_graph: None,
            plans: Default::default(),
            plan_store: None,
            plan_names: Default::default(),
            spread_by_plan: false,
            captures: 0,
            l1_writes: Default::default(),
            // A region with too little room at `DATA`'s top goes above it, unless
            // `TT_TRACE_ARENA=0` (`docs/guide/l1-residency.md`).
            trace_arena: std::env::var("TT_TRACE_ARENA").map_or(true, |v| v != "0"),
            ttinsn: std::env::var("TT_TTINSN").map_or(true, |v| v != "0"),
            mover_arena: tt_isa::l1::DATA,
            pending_shape: 0,
            pending_allocs: 0,
            resident_matmul_a: true,
            unpack_transposed_b: true,
            derived_fidelity: std::env::var("TT_DERIVED_FIDELITY").is_ok_and(|v| v == "1"),
            rows_write: None,
            dense_build: None,
            thin_stream_units: true,
            // `TT_THIN_STREAM_UNITS=<n>`: as `TT_PREFETCH_UNITS`.
            thin_stream_count: units_from_env("TT_THIN_STREAM_UNITS", THIN_STREAM_UNITS),
            // `TT_THIN_STREAM_UNITS_BF16=<n>`: as `TT_THIN_STREAM_UNITS`, for a stored BF16 `B`.
            thin_stream_count_bf16: units_from_env(
                "TT_THIN_STREAM_UNITS_BF16",
                THIN_STREAM_UNITS_BF16,
            ),
            host: HostTimes::new(),
            staging: None,
            host_dma: true,
            unbarriered: false,
            last_dense_dealt: None,
            probe_scratch: None,
            op_label: "",
            op_section: "",
            pin_first: false,
            deal_seed: None,
            spread_capture: false,
            staging_at: 0,
            staging_busy: false,
            tilize: Tilize::Host,
            pipelined: 0,
            profile_roles: true,
            drains: 0,
            restored_bytes: 0,
            dram: None,
            profiling: None,
            profiler: None,
            count_trace_bytes: false,
            profile_drained: Vec::new(),
            profile_drain_time: std::time::Duration::ZERO,
            probe_generation: 0,
            defer_sync: false,
            deferred: None,
            reloads: Vec::new(),
            unit_records: [0; 3],
            replay_ended: None,
            profile_buffer: (
                tt_isa::mailbox::TRACE_BUFFER,
                tt_isa::mailbox::TRACE_BUFFER_BYTES,
            ),
            batching: std::env::var("TT_BATCH").map_or(true, |v| v != "0"),
            math,
            barriers: 0,
            pending_frees: Vec::new(),
            pending_bytes: 0,
            capture: None,
            traces: Default::default(),
            next_trace: 0,
            captures_begun: 0,
            epoch: 0,
            lost: None,
            recoveries: 0,
            broken: None,
            _cleanup: Vec::new(),
        };
        let (_, wedged) = healthy_tiles(&candidates, want, |(x, y)| {
            let tile = NocCoord::new(x, y).expect("a grid tile is a NoC coordinate");
            session
                ._cleanup
                .extend(register_cleanup(session.dev.transport(), tile)?);
            session.units.push(Unit {
                tile,
                resident: None,
                mover: None,
                steps: 0,
                lists: 0,
                programs: ProgramCache::new(tt_isa::l1::PROGRAM_CACHE),
                queued: Default::default(),
                nc: None,
                barrier_seen: 0,
                recovered: false,
            });
            match session.prepare_unit(session.units.len() - 1) {
                Ok(()) => Ok(true),
                Err(e @ RunError::Wedged { .. }) if !strict => {
                    eprintln!("session: {e}; skipped");
                    session.units.pop();
                    Ok(false)
                }
                Err(e) => Err(SessionError::Reset(e)),
            }
        })?;
        let tiles: Vec<(u8, u8)> = session
            .units
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        session.release_rects = release_rects(&session.grid, &tiles);
        let asked = if want == usize::MAX { 1 } else { want };
        if session.units.len() < asked {
            return Err(SessionError::TooFewHealthy {
                asked,
                healthy: session.units.len(),
                wedged,
            });
        }
        // Host state only until a mover starts (`ensure_unit` hands it the window).
        let reuse = tensor::Reuse::from_env();
        if reuse != tensor::Reuse::Off {
            session
                .set_operand_reuse(reuse)
                .expect("no mover has started, so the window is the host's alone");
        }
        Ok(session)
    }

    /// Put every tile back to a known state: step 4 again, then the role
    /// images loaded and left resident.
    pub fn prepare(&mut self) -> Result<(), RunError> {
        self.sync_run()?;
        for u in 0..self.units.len() {
            self.prepare_unit(u)?;
        }
        Ok(())
    }

    fn prepare_unit(&mut self, u: usize) -> Result<(), RunError> {
        let profile_roles = self.profile_roles;
        let profile_batches = self.profile_batches();
        let Session {
            dev,
            units,
            images,
            epoch,
            ..
        } = self;
        let unit = &mut units[u];
        // The reset holds RISCV B too; GDDR contents survive, the mover does
        // not, and what L1 holds is no longer the host's to vouch for.
        *epoch += 1;
        unit.mover = None;
        unit.nc = None;
        unit.programs.clear();
        if let Some(r) = unit.resident.take() {
            r.stop(dev, images)?;
        }
        reset_tile(dev, unit.tile)?;
        let mut r = match restart_roles(dev, unit.tile, images) {
            // ttsim has no backend pulse (divergence row 16), the half of the
            // recovery that takes the fed banks back: there the tile would
            // compute from them, wrongly. It stays an error.
            Err(e @ RunError::Wedged { .. }) if dev.transport().is_simulated() => return Err(e),
            Err(RunError::Wedged { .. }) => {
                let (x, y) = (unit.tile.x(), unit.tile.y());
                let fed = unwedge_tile(dev, unit.tile, images)?;
                let again = restart_roles(dev, unit.tile, images);
                eprintln!(
                    "session: tile ({x},{y}) was wedged; fed its `Src` banks (the feeding run \
                     {}): {}",
                    if fed { "finished" } else { "did not finish" },
                    if again.is_ok() {
                        "recovered"
                    } else {
                        "still wedged"
                    }
                );
                again?
            }
            other => other?,
        };
        if self.profiling.is_some() {
            // What the stream held since the last drain belonged to the run
            // that failed; the profile goes on from an empty one.
            r.set_profiling(true);
            r.set_profile_roles(profile_roles);
            r.set_profile_push(self.profiler.as_ref().is_some_and(|p| p.options.push));
            r.set_profile_batches(profile_batches);
            // The buffer the profile reads (`set_profile_buffer` may have moved it).
            let (buffer, bytes) = self.profile_buffer;
            dev.configure_trace(r.window(), unit.tile, buffer, bytes)?;
        }
        unit.resident = Some(r);
        Ok(())
    }

    /// Whether the profile mode asks T0 and T2 for their batch tables
    /// (`crate::profile_mode::Detail::Pipeline`).
    fn profile_batches(&self) -> bool {
        self.profiler
            .as_ref()
            .is_some_and(|p| p.options.detail == crate::profile_mode::Detail::Pipeline)
    }

    /// Record what every unit's data mover and role runners do from now on,
    /// through each tile's debug timestamper (`crate::profile`), until
    /// [`Session::profile_stop`]. Each unit's stream is drained after every
    /// operation, so a profile may span any number of ops.
    ///
    /// Refused on the simulator, which does not model the event stream
    /// (divergence row 54).
    pub fn profile_start(&mut self) -> Result<(), RunError> {
        self.sync_run()?;
        if self.dev.transport().is_simulated() {
            return Err(RunError::Transport(TransportError::Hazard {
                address: tt_isa::tensix::timestamper::TIMESTAMP,
                reason: "ttsim does not model the timestamper's event stream (divergence row 54)",
            }));
        }
        if self.profiling.is_some() {
            return Ok(());
        }
        // Stamping is compiled into the firmware only with its `profile` feature; without it there
        // is nothing to record. Checked on unit 0's mover, once it has started.
        if self.units.first().is_some_and(|u| u.resident.is_none()) {
            self.prepare_unit(0)?;
        }
        if self.dram.is_some() && self.units[0].mover.is_none() {
            // Movers start with their first list; this one is needed now, to ask it.
            self.ensure_unit(0).map_err(|e| match e {
                TensorError::Run(r) => r,
                TensorError::Transport(t) => RunError::Transport(t),
                _ => RunError::Transport(TransportError::Hazard {
                    address: tt_isa::dm::CAPS,
                    reason: "unit 0's data mover did not start, so whether it can stamp is unknown",
                }),
            })?;
        }
        if self.units[0].mover.as_ref().is_some_and(|m| !m.stamps()) {
            return Err(RunError::Transport(TransportError::Hazard {
                address: tt_isa::dm::CAPS,
                reason: "this firmware cannot stamp its work: build with the `profile` feature \
                         (`burn-tt/profile`, `tt-tests/profile`; `cargo xtask silicon --profile`)",
            }));
        }
        self.profiling = Some(Vec::new());
        let (buffer, bytes) = self.profile_buffer;
        let trace_word = self.trace_word();
        let counters = self
            .profiler
            .as_ref()
            .filter(|p| p.options.logs_nc())
            .and_then(|p| p.options.counters);
        let profile_generation = (self.units[0]
            .resident
            .as_ref()
            .map(|r| self.dev.wall_clock(r.window(), self.units[0].tile))
            .transpose()?
            .unwrap_or(0) as u32)
            | 1;
        if let Some(p) = self.profiler.as_mut() {
            p.counter_generation = profile_generation;
        }
        let mut units = Vec::with_capacity(self.units.len());
        for u in 0..self.units.len() {
            if self.units[u].resident.is_none() {
                self.prepare_unit(u)?;
            }
            let profile_roles = self.profile_roles;
            let profile_push = self.profiler.as_ref().is_some_and(|p| p.options.push);
            let profile_batches = self.profile_batches();
            let Session { dev, units: us, .. } = self;
            let unit = &mut us[u];
            let r = unit.resident.as_mut().expect("prepared above");
            dev.configure_trace(r.window(), unit.tile, buffer, bytes)?;
            r.set_profiling(true);
            r.set_profile_roles(profile_roles);
            r.set_profile_push(profile_push);
            r.set_profile_batches(profile_batches);
            // A batch table left by an earlier process (L1 outlives one) is never stamped as
            // this profile's: the mover stamps a table whose count is not zero.
            for role in [0, 2] {
                let count = tt_isa::mailbox::role::Mailbox::of(role).batch_count();
                dev.write32(r.window(), unit.tile, count, 0)?;
            }
            dev.write(r.window(), unit.tile, tt_isa::dm::BATCH_LOG, &[0; 8])?;
            // NC's entry log starts empty and disarmed: B arms it pair by pair
            // (`dm::trace_mode::NC_LOG`).
            clear_nc_log(dev, r.window(), unit.tile)?;
            // The counters NC samples at each logged pair: the table, then its generation, which
            // NC takes up at its next sample (the profile's start clock, odd, so never 0).
            if let (Some(table), true) = (counters, unit.mover.is_some()) {
                write_counter_table(dev, r.window(), unit.tile, &table, profile_generation)?;
            }
            if unit.mover.is_some() {
                dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE, trace_word)?;
                dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE_WINDOW, 0)?;
            }
            let counter_at_start = dev.wall_clock(r.window(), unit.tile)?;
            units.push(crate::profile::UnitProfile {
                tile: unit.tile,
                events: Vec::new(),
                counter_at_start,
                host_at_start: std::time::Instant::now(),
            });
        }
        self.profiling = Some(units);
        Ok(())
    }

    /// Stop profiling and return what was recorded since
    /// [`Session::profile_start`], with the tiles' clock measured over it.
    pub fn profile_stop(&mut self) -> Result<crate::profile::DeviceProfile, RunError> {
        self.sync_run()?;
        let Some(mut units) = self.profiling.take() else {
            return Err(RunError::Transport(TransportError::Hazard {
                address: 0,
                reason: "profile_stop without profile_start",
            }));
        };
        let mut ticks_per_us = 0.0;
        let (buffer, _) = self.profile_buffer;
        for (u, p) in units.iter_mut().enumerate() {
            let Session { dev, units: us, .. } = self;
            let unit = &mut us[u];
            let Some(r) = unit.resident.as_mut() else {
                continue;
            };
            p.events
                .extend(dev.read_trace(r.window(), unit.tile, buffer)?);
            r.set_profiling(false);
            if unit.mover.is_some() {
                dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE, 0)?;
            }
            let nc_trace = tt_isa::dm::Mover::NC.at(tt_isa::dm::TRACE);
            dev.write32(r.window(), unit.tile, nc_trace, 0)?;
            if u == 0 {
                let now = dev.wall_clock(r.window(), unit.tile)?;
                let us_elapsed = p.host_at_start.elapsed().as_secs_f64() * 1e6;
                ticks_per_us = (now - p.counter_at_start) as f64 / us_elapsed;
            }
        }
        Ok(crate::profile::DeviceProfile {
            units,
            ticks_per_us,
        })
    }

    /// The mover's `tt_isa::dm::TRACE` word while profiling: the profile mode's detail, or every
    /// entry for a bare [`Session::profile_start`].
    fn trace_word(&self) -> u32 {
        self.profiler
            .as_ref()
            .map_or(tt_isa::dm::trace_mode::FULL, |p| p.options.trace_mode())
    }

    /// Turn the profile mode on (`Some`) or off (`None`, returning what it recorded): where the
    /// device's time goes, op by op, for whatever runs, eager or traced (`crate::profile_mode`).
    /// While it is on, every op is synced and timed alone, and every replay stamps the next window
    /// of its ops. Refused on the simulator, which does not model the stamp stream.
    pub fn profile_mode(
        &mut self,
        options: Option<crate::profile_mode::ProfileOptions>,
    ) -> Result<Option<crate::profile_mode::ProfileReport>, RunError> {
        match options {
            Some(options) => {
                if self.profiler.is_some() || self.profiling.is_some() {
                    return Err(RunError::Transport(TransportError::Hazard {
                        address: 0,
                        reason: "the profile mode is already on, or a bare profile is running",
                    }));
                }
                self.profile_roles = options.roles;
                self.profiler = Some(crate::profile_mode::Profiler::new(options, 0));
                if let Err(e) = self.profile_start() {
                    self.profiler = None;
                    return Err(e);
                }
                let counter = self.unit0_clock()?;
                // The counter table's generation `profile_start` chose stays: a unit started later
                // is given the table under it, and NC takes up no table of generation 0.
                let generation = self.profiler.as_ref().map_or(0, |p| p.counter_generation);
                let mut profiler = crate::profile_mode::Profiler::new(options, counter);
                profiler.counter_generation = generation;
                self.profiler = Some(profiler);
                Ok(None)
            }
            None => {
                let report = self.profile_report()?;
                self.profiler = None;
                self.profile_drained.clear();
                if self.profiling.is_some() {
                    self.profile_stop()?;
                }
                Ok(report)
            }
        }
    }

    /// What the profile mode has recorded so far, if it is on.
    pub fn profile_report(
        &mut self,
    ) -> Result<Option<crate::profile_mode::ProfileReport>, RunError> {
        if self.profiler.is_none() {
            return Ok(None);
        }
        self.sync_run()?;
        self.profile_collect();
        let counter = self.unit0_clock()?;
        if self
            .profiler
            .as_ref()
            .is_some_and(|p| p.options.counters.is_some())
        {
            let mut status = Vec::new();
            let Session { dev, units, .. } = self;
            for (u, unit) in units.iter().enumerate() {
                if let (Some(r), Some(_)) = (unit.resident.as_ref(), unit.mover.as_ref()) {
                    let loaded =
                        dev.read32(r.window(), unit.tile, tt_isa::dm::nc_counters::LOADED)?;
                    let refused =
                        dev.read32(r.window(), unit.tile, tt_isa::dm::nc_counters::REFUSED)?;
                    status.push((u as u16, loaded, refused));
                }
            }
            if let Some(p) = self.profiler.as_mut() {
                p.counter_status = status;
            }
        }
        Ok(self.profiler.as_ref().map(|p| p.report(counter)))
    }

    fn unit0_clock(&mut self) -> Result<u64, RunError> {
        let Session { dev, units, .. } = self;
        match units
            .first()
            .and_then(|u| u.resident.as_ref().map(|r| (r, u.tile)))
        {
            Some((r, tile)) => Ok(dev.wall_clock(r.window(), tile)?),
            None => Ok(0),
        }
    }

    /// Hand the stamps drained since the last call to the profile mode, for what it was waiting
    /// to attribute (an eager op, or a replay).
    fn profile_collect(&mut self) {
        let Some(p) = self.profiler.as_mut() else {
            return;
        };
        let drained = std::mem::take(&mut self.profile_drained);
        let was_replay = p.expecting_replay();
        p.drained(&drained);
        if was_replay {
            // The next list is no replay: it stamps every entry again.
            let Session { dev, units, .. } = self;
            for unit in units.iter() {
                if let (Some(r), Some(_)) = (unit.resident.as_ref(), unit.mover.as_ref()) {
                    let _ = dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE_WINDOW, 0);
                }
            }
        }
    }

    /// Move unit `u`'s events into the profile and start its stream empty
    /// again, so the 1024-event buffer bounds one operation, not a whole profile.
    fn drain(&mut self, u: usize) -> Result<(), TransportError> {
        let Session {
            dev,
            units,
            profiling,
            profiler,
            profile_drained,
            profile_drain_time,
            profile_buffer: (buffer, bytes),
            ..
        } = self;
        let (Some(p), Some(r)) = (profiling.as_mut(), units[u].resident.as_ref()) else {
            return Ok(());
        };
        let drain_start = std::time::Instant::now();
        let tile = units[u].tile;
        let events = match (dev.read_trace(r.window(), tile, *buffer), profiler.as_mut()) {
            // The profile mode never fails a run: an op whose stamps outran the buffer is reported as
            // such, and the buffer starts again.
            (
                Err(TransportError::Hazard {
                    reason: tt_device::trace::OVERFLOWED,
                    ..
                }),
                Some(pr),
            ) => {
                pr.overflowed(u);
                Vec::new()
            }
            (events, _) => events?,
        };
        // The pipeline detail's batch log (`dm::BATCH_LOG`), read with the stamps that name its
        // records and emptied for the next; and NC's entry log, in that detail or with tile
        // counters at the default one (whose `BATCH_LOG` holds B's sums instead).
        let events = match profiler.as_ref() {
            Some(pr) if pr.options.logs_nc() && units[u].mover.is_some() => {
                let events = if pr.options.detail == crate::profile_mode::Detail::Pipeline {
                    let used = dev
                        .read32(r.window(), tile, tt_isa::dm::BATCH_LOG)?
                        .min(tt_isa::dm::BATCH_LOG_WORDS - 1);
                    let mut bytes = vec![0u8; used as usize * 4];
                    if used > 0 {
                        dev.read(r.window(), tile, tt_isa::dm::BATCH_LOG + 4, &mut bytes)?;
                        dev.write32(r.window(), tile, tt_isa::dm::BATCH_LOG, 0)?;
                    }
                    let log: Vec<u32> = bytes
                        .chunks_exact(4)
                        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                        .collect();
                    crate::profile_mode::splice_batch_log(events, &log)
                } else {
                    events
                };
                // NC's entry log, placed on the counter as it reads now.
                let (log, lost) = take_nc_log(dev, r.window(), tile)?;
                if log.is_empty() && lost == 0 {
                    events
                } else {
                    let now = dev.wall_clock(r.window(), tile)?;
                    crate::profile_mode::splice_nc_log(events, &log, lost, now)
                }
            }
            _ => events,
        };
        // B's own sums (`dm::b_totals`), in the same log under the other details.
        if let Some(pr) = profiler.as_mut() {
            if pr.options.counts_totals() && units[u].mover.is_some() {
                let rows = take_totals(dev, r.window(), tile)?;
                pr.rows(u, rows);
            }
        }
        if profiler.is_some() {
            // The profile mode attributes them ([`Session::profile_collect`]) and keeps no raw stream.
            if profile_drained.len() <= u {
                profile_drained.resize(u + 1, Vec::new());
            }
            profile_drained[u].extend(events);
        } else {
            p[u].events.extend(events);
        }
        let configured = dev.configure_trace(r.window(), tile, *buffer, *bytes);
        let took = drain_start.elapsed();
        *profile_drain_time += took;
        crate::profile_mode::note_readback(took);
        configured
    }

    /// Enable GDDR with fixed resident B-reader / NC-writer compute ownership.
    /// Synchronizes queued work and rejects changes during capture. Both images must support
    /// the streaming protocol; NC is started lazily on participating tiles.
    pub fn enable_dram(
        &mut self,
        b_image: &'static [u8],
        nc_image: &'static [u8],
    ) -> Result<(), TensorError> {
        if self.capture.is_some() {
            return Err(TraceError::Capturing.into());
        }
        self.sync()?;
        use crate::channel::Channel;
        use tt_isa::dataflow::Stream;
        let mut requirements = crate::l1::Requirements::new(1);
        // The streams' counters are the channels' words; their depth is each packet's.
        let input = requirements.channel(
            "input page counters",
            &Channel::local(0, Stream::Input, 1),
            0..1,
        );
        let output = requirements.channel(
            "output page counters",
            &Channel::local(0, Stream::Output, 1),
            0..1,
        );
        let state = requirements.scratch(
            "stream cancellation, progress and waits",
            tt_isa::dataflow::TRANSFER - tt_isa::dataflow::ABORT,
            4,
            0..1,
        );
        let transfer = requirements.channel(
            "transfer page counters",
            &Channel::local(0, Stream::Transfer, 1),
            0..1,
        );
        let arena = tt_isa::l1::Region {
            name: "stream control",
            base: tt_isa::dataflow::INPUT,
            end: tt_isa::dataflow::END,
        };
        let plan = requirements
            .plan(arena)
            .map_err(|error| TensorError::Shape(error.to_string()))?;
        crate::l1::check(&requirements, &plan, arena).map_err(TensorError::Shape)?;
        if plan.addr(input) != tt_isa::dataflow::INPUT
            || plan.addr(output) != tt_isa::dataflow::OUTPUT
            || plan.addr(state) != tt_isa::dataflow::ABORT
            || plan.addr(transfer) != tt_isa::dataflow::TRANSFER
        {
            return Err(TensorError::Shape(
                "stream-control plan disagrees with firmware".into(),
            ));
        }
        if let Some(dram) = &self.dram {
            if dram.image != b_image || dram.nc_image != nc_image {
                return Err(TensorError::Shape(
                    "GDDR firmware is already configured".into(),
                ));
            }
            return Ok(());
        }
        let w4 = self.dev.alloc_window(WindowKind::FourGib)?;
        let window = self.dev.alloc_window(WindowKind::TwoMib)?;
        let dram = self.dev.dram_grid(&window)?;
        self.dram = Some(DramState {
            alloc: DramAlloc::new(&dram),
            dram,
            image: b_image,
            nc_image,
            w4,
            zero_rows: Vec::new(),
            attention_constants: Vec::new(),
            softmax_masks: Vec::new(),
            capture_zero_rows: Vec::new(),
            capture_softmax_masks: Vec::new(),
            contiguous_b: std::collections::HashMap::new(),
        });
        // Measured block choices made by earlier processes of the same build, under the same
        // firmware and knobs (`crate::cache::build`): on silicon only, where they are measured.
        if !self.is_simulated() {
            let firmware = |mut fp: crate::cache::Fingerprint| {
                for (core, bytes, at) in &self.images {
                    fp = fp.with_str(&format!("{core:?}@{at:#x}")).with(bytes);
                }
                fp.with(b_image).with(nc_image)
            };
            let fp = firmware(crate::cache::build("blocks", crate::cache::BLOCKS_VERSION));
            crate::tensor::use_block_cache(fp);
            // And what other builds timed fastest, checked before it is used.
            let lists = crate::cache::product("shortlists", crate::cache::SHORTLISTS_VERSION);
            crate::shortlist::use_file(firmware(lists));
            // The residency plans of the traces captured by name (`Session::keep_plan_as`).
            self.plan_store = crate::plan_store::PlanStore::of(
                crate::cache::build("plans", crate::plan_store::PLANS_VERSION)
                    .with_str(&fp.hex())
                    // What a dummy card planned is never a card's.
                    .with_str(if std::env::var_os("TT_DUMMY").is_some() {
                        "dummy"
                    } else {
                        "card"
                    })
                    .with(&std_hash().to_le_bytes()),
            );
        }
        Ok(())
    }

    pub fn dataflow_stats(&self) -> &DataflowStats {
        &self.dataflow
    }

    pub fn dataflow_progress(&mut self) -> Result<Vec<Option<DataflowProgress>>, TensorError> {
        let mut result = Vec::with_capacity(self.units.len());
        for unit in &self.units {
            let Some(resident) = unit.resident.as_ref().filter(|_| unit.nc.is_some()) else {
                result.push(None);
                continue;
            };
            let mut words = [0u32; 13];
            for (index, word) in words.iter_mut().enumerate() {
                *word = self.dev.read32(
                    resident.window(),
                    unit.tile,
                    tt_isa::dataflow::INPUT + index as u64 * 4,
                )?;
            }
            result.push(Some(DataflowProgress {
                input: [words[0] as u16, words[1] as u16],
                output: [words[2] as u16, words[3] as u16],
                abort: words[4],
                roles: [words[5], words[6], words[7]],
                waits: [words[8], words[9], words[10], words[11], words[12]],
            }));
        }
        Ok(result)
    }

    fn dram_state(&mut self) -> Result<&mut DramState, TensorError> {
        self.dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled on this session".into()))
    }

    /// Whether the transport is the simulator, which picks the PRNG
    /// model's lane initialisation (`prng::Target`).
    pub fn is_simulated(&mut self) -> bool {
        self.dev.transport().is_simulated()
    }

    /// The GDDR allocator, for ops built outside this file (`sfpu::sort`).
    pub(crate) fn dram_alloc(&mut self) -> Result<&mut DramAlloc, TensorError> {
        Ok(&mut self.dram_state()?.alloc)
    }

    /// Allocate device storage without uploading tensor data.
    pub fn empty(
        &mut self,
        rows: usize,
        cols: usize,
        elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        DramTensor::alloc_elem(&mut self.dram_state()?.alloc, rows, cols, elem)
    }

    /// [`Session::empty`] from the allocator's free space, never a capture's pool of slots its
    /// earlier ops freed (whose readers a replay runs unsynced): a tensor-parallel engine's
    /// gather reserve, written by the other card's E1 (`burn_tt::tp`). Allocated in a capture,
    /// it stays allocated past the trace's release until freed, and is not the capture's own
    /// tensor (its log leaves it out): a later capture of the same graph, which finds it
    /// allocated, sees the same tensors (a residency plan pass and the capture applying its plan).
    pub fn empty_outside_pool(
        &mut self,
        rows: usize,
        cols: usize,
        elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        self.dram_state()?
            .alloc
            .uploading(|a| a.unlogged(|a| DramTensor::alloc_elem(a, rows, cols, elem)))
    }

    /// [`Session::empty`] for what the other card of a mesh sends: in a capture that reuses its
    /// GDDR, slots no op here can still be using when the other card writes them.
    pub fn landing(
        &mut self,
        rows: usize,
        cols: usize,
        elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        self.dram_state()?
            .alloc
            .landing(|a| DramTensor::alloc_elem(a, rows, cols, elem))
    }

    /// An exchange with the other card of a mesh, sending `sent`, queued after every op so far
    /// ([`Session::landing`]); `both` where each card sends the other something.
    pub(crate) fn note_exchange(
        &mut self,
        sent: &[&DramTensor],
        both: bool,
    ) -> Result<(), TensorError> {
        let sent = sent.iter().map(|t| &t.placement);
        self.dram_state()?.alloc.note_exchange(sent, both);
        Ok(())
    }

    /// Convert resident F32 data to physically packed BF16 using ties-even.
    /// NaNs are quieted; BF16 subnormals become signed zero.
    pub fn bf16_from_f32(
        &mut self,
        input: &DramTensor,
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        self.bf16_from_f32_laid(input, tensor::Layout::Interleaved)
    }

    /// [`Session::bf16_from_f32`] into a tensor laid as `layout` says.
    fn bf16_from_f32_laid(
        &mut self,
        input: &DramTensor,
        layout: tensor::Layout,
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        // Interleaved: the SFPU kernel's runs of tiles (`tile_op::cast`), bit for bit the
        // compress's job a tile.
        if layout == tensor::Layout::Interleaved && !tensor::probing_tile_casts() {
            input.expect("BF16 conversion", tensor::Elem::F32)?;
            let out = self.cast_runs(input, tensor::Elem::BF16)?;
            return Ok(out.as_bf16().expect("a BF16 result"));
        }
        let (out, jobs) = crate::bf16::compress(&mut self.dram_state()?.alloc, input, layout)?;
        let desc =
            crate::graph::OpDesc::placed("bf16 compress", [&input.placement], [&out.placement]);
        if let Err(error) = self.submit_jobs(jobs, desc, RESET_BUDGET) {
            self.dram_state()?.alloc.free(&out.placement);
            return Err(error);
        }
        Ok(out)
    }

    /// Widen physically packed BF16 through SrcA and MOVA2D on Tensix.
    pub fn bf16_to_f32(
        &mut self,
        input: &crate::bf16::Bf16Tensor,
    ) -> Result<DramTensor, TensorError> {
        // The SFPU kernel's runs of tiles (`tile_op::cast`), bit for bit the expand's job a tile,
        // for an interleaved tensor: a stored weight laid by column names no slots, which only a
        // `GATHER` reads (the expand's job a tile does).
        if input.placement.layout() == tensor::Layout::Interleaved && !tensor::probing_tile_casts()
        {
            let t = DramTensor::from_bf16(input.clone(), tensor::Pad::Undefined);
            let out = self.cast_runs(&t, tensor::Elem::F32)?;
            out.set_pad(tensor::Pad::Undefined);
            return Ok(out);
        }
        let work = crate::bf16::expand(&mut self.dram_state()?.alloc, input)?;
        self.execute(work, RESET_BUDGET)
    }

    /// `t` converted to `to` (F32 <-> BF16) over runs of tiles on the product's units
    /// (`tile_op::cast`).
    /// A block of a tensor converted between F32 and BF16 ([`crate::tile_op::cast`]): a new
    /// tensor of the block's dims, bit for bit [`Session::bf16_from_f32`]'s conversion of those
    /// elements. Its tiles are dealt as any block op's over the block's own tiles, so a reader
    /// of the block dealt the same way (a row scatter of a value head's columns into a cache)
    /// reads each tile on the unit that wrote it, with no barrier between them.
    pub fn cast_block(
        &mut self,
        block: tensor::BlockOperand<'_>,
        to: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(block.dims[0].div_ceil(32) * block.dims[1].div_ceil(32));
        let overlap = self.overlap();
        let mut op = crate::tile_op::cast(block, to)?;
        let work = op.build(&mut self.dram_state()?.alloc, units, overlap)?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    fn cast_runs(&mut self, t: &DramTensor, to: tensor::Elem) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(tiles_of(t));
        let overlap = self.overlap();
        let mut op = crate::tile_op::cast(tensor::BlockOperand::whole(t), to)?;
        let work = op.build(&mut self.dram_state()?.alloc, units, overlap)?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// `input` stored as a BF16 weight ([`tensor::Elem::BF16`], half the bytes): what a product
    /// reads as its `B` through [`SrcRoute::Tf32WithB`], equal bit for bit to the product of
    /// `input` wherever `input` holds BF16 values (a BF16 checkpoint widened to F32). The
    /// conversion is [`Session::bf16_from_f32`]'s (ties-even, NaNs quieted, BF16 subnormals to
    /// signed zero, as `Src` flushes them anyway); its padding is zero.
    pub fn store_bf16(&mut self, input: &DramTensor) -> Result<DramTensor, TensorError> {
        let _span = crate::startup::span(crate::startup::Stage::Pack);
        input.expect("BF16 storage", tensor::Elem::F32)?;
        let repaired = self.meet(input, tensor::PadNeed::Zero)?;
        let layout = self.stored_layout(input.grid())?;
        let stored = self.bf16_from_f32_laid(repaired.as_ref().unwrap_or(input), layout);
        if let Some(r) = repaired {
            self.free(r)?;
        }
        Ok(DramTensor::from_bf16(stored?, tensor::Pad::Zero))
    }

    /// A weight's BF16 bits (row-major), uploaded as a stored BF16 weight
    /// ([`Session::store_bf16`]'s result, exactly these bits, padding zero): a BF16 checkpoint's
    /// own values, with no conversion on the card (which ttsim cannot run: divergence "BF16 late
    /// narrowing").
    pub fn upload_bf16_weight(
        &mut self,
        bits: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<DramTensor, TensorError> {
        let span = crate::startup::span(crate::startup::Stage::Upload);
        span.bytes((rows * cols * 2) as u64);
        let layout = self.stored_layout([rows.div_ceil(32), cols.div_ceil(32)])?;
        let t = self.upload_bf16_laid(bits, rows, cols, layout)?;
        Ok(DramTensor::from_bf16(t, tensor::Pad::Zero))
    }

    /// `input` stored as a BFP weight ([`tensor::Elem::Packed`]), laid as stored weights are
    /// ([`Session::set_column_weights`]): [`Session::bfp_from_f32`]'s conversion.
    pub fn store_bfp(
        &mut self,
        input: &DramTensor,
        format: crate::bfp::BfpFormat,
    ) -> Result<DramTensor, TensorError> {
        let _span = crate::startup::span(crate::startup::Stage::Pack);
        let layout = self.stored_layout(input.grid())?;
        let t = self.bfp_from_f32_laid(input, format, layout)?;
        Ok(DramTensor::from_bfp(t))
    }

    /// A row-major `[rows, cols]` matrix of F32 `values` stored as a BFP weight
    /// ([`tensor::Elem::Packed`]), laid as stored weights are ([`Session::set_column_weights`]),
    /// packed on the host (`tt_layout::bfp`, the card's packer bit for bit) and uploaded packed:
    /// [`Session::store_bfp`]'s result over an upload of `values`, the same bytes in every slot,
    /// with no F32 copy in GDDR and a quarter (BFP8) of the bytes over PCIe.
    pub fn upload_bfp(
        &mut self,
        values: &[f32],
        rows: usize,
        cols: usize,
        format: crate::bfp::BfpFormat,
    ) -> Result<DramTensor, TensorError> {
        if values.len() != rows * cols {
            return Err(TensorError::Shape(format!(
                "{} values for a [{rows}, {cols}] tensor",
                values.len()
            )));
        }
        let grid = [rows.div_ceil(32), cols.div_ceil(32)];
        let layout = self.stored_layout(grid)?;
        let t = self.upload_bfp_laid(values, rows, cols, format, layout)?;
        Ok(DramTensor::from_bfp(t))
    }

    /// [`Session::upload_bfp`] into a tensor laid as `layout` says.
    pub fn upload_bfp_laid(
        &mut self,
        values: &[f32],
        rows: usize,
        cols: usize,
        format: crate::bfp::BfpFormat,
        layout: tensor::Layout,
    ) -> Result<crate::bfp::BfpTensor, TensorError> {
        self.upload_bfp_strided(values, [cols, 0], rows, cols, format, layout)
    }

    /// [`Session::upload_bfp`] of the `[rows, cols]` block at column `col0` of a wider row-major
    /// matrix whose rows are `stride` values apart (`values` holding its rows), laid as stored
    /// weights are: a part of a matrix packed where it lies, with no copy of the part.
    pub fn upload_bfp_part(
        &mut self,
        values: &[f32],
        [stride, col0]: [usize; 2],
        rows: usize,
        cols: usize,
        format: crate::bfp::BfpFormat,
    ) -> Result<DramTensor, TensorError> {
        let grid = [rows.div_ceil(32), cols.div_ceil(32)];
        let layout = self.stored_layout(grid)?;
        let t = self.upload_bfp_strided(values, [stride, col0], rows, cols, format, layout)?;
        Ok(DramTensor::from_bfp(t))
    }

    fn upload_bfp_strided(
        &mut self,
        values: &[f32],
        [stride, col0]: [usize; 2],
        rows: usize,
        cols: usize,
        format: crate::bfp::BfpFormat,
        layout: tensor::Layout,
    ) -> Result<crate::bfp::BfpTensor, TensorError> {
        if col0 + cols > stride || (rows > 0 && values.len() < (rows - 1) * stride + col0 + cols) {
            return Err(TensorError::Shape(format!(
                "a [{rows}, {cols}] part at column {col0} of rows {stride} apart in {} values",
                values.len()
            )));
        }
        let host = format.host();
        let row = |r: usize| &values[r * stride + col0..][..cols];
        self.upload_packed(rows, cols, format, layout, &|tiles, out, slot| {
            crate::matmul::pack_bfp_into(&row, rows, cols, tiles, host, out, slot)
        })
    }

    /// [`Session::upload_bfp`] of a matrix given by the block: the same bytes on the card, decoded as they are
    /// packed, with no F32 matrix in host memory.
    pub fn upload_bfp_source(
        &mut self,
        source: &dyn tt_layout::source::RowSource,
        format: crate::bfp::BfpFormat,
    ) -> Result<DramTensor, TensorError> {
        let [rows, cols] = source.shape();
        let layout = self.stored_layout([rows.div_ceil(32), cols.div_ceil(32)])?;
        let host = format.host();
        let t = self.upload_packed(rows, cols, format, layout, &|tiles, out, slot| {
            crate::matmul::pack_source_into(source, tiles, host, out, slot)
        })?;
        Ok(DramTensor::from_bfp(t))
    }

    /// A new `[rows, cols]` tensor in `format`, its tiles as `pack` writes them.
    fn upload_packed(
        &mut self,
        rows: usize,
        cols: usize,
        format: crate::bfp::BfpFormat,
        layout: tensor::Layout,
        pack: PackTiles<'_>,
    ) -> Result<crate::bfp::BfpTensor, TensorError> {
        let span = crate::startup::span(crate::startup::Stage::Upload);
        let image = format.host().image();
        let data = (image.total_bytes() - image.header_bytes()) as u64;
        debug_assert_eq!(image.header_bytes() as u64, tt_isa::dm::TILE_DATA);
        let grid = [rows.div_ceil(32), cols.div_ceil(32)];
        let tiles = grid[0] * grid[1];
        let slot = format.slot_bytes();
        span.bytes(tiles as u64 * data);
        let placement = self
            .dram_state()?
            .alloc
            .uploading(|a| a.alloc_laid(grid, slot, layout))?;
        let t = crate::bfp::BfpTensor::from_parts(rows, cols, format, placement);
        if let Some(d) = self.dram.as_mut() {
            d.alloc.note_host_written(&t.placement);
        }
        let written = self.write_packed(&t, pack, slot as usize, data);
        if let Err(e) = written {
            let _ = self.free_bfp(t);
            return Err(e);
        }
        Ok(t)
    }

    /// What `pack` gives written into `t`'s slots: by the card from pinned host memory where there is
    /// some and nothing is being captured, else through the BAR a tile at a time.
    fn write_packed(
        &mut self,
        t: &crate::bfp::BfpTensor,
        pack: PackTiles<'_>,
        slot: usize,
        data: u64,
    ) -> Result<(), TensorError> {
        let tiles = t.tile_count();
        if self.staging().is_some() && self.capture.is_none() {
            let per = HOST_DMA_STAGING / slot;
            for first in (0..tiles).step_by(per) {
                let n = (tiles - first).min(per);
                let at = self.staging_region(n * slot)?;
                let host = self.staging().expect("checked above");
                {
                    let span = crate::startup::span(crate::startup::Stage::Tilize);
                    span.bytes(n as u64 * data);
                    host.with_bytes(&mut |buf| {
                        pack(
                            first..first + n,
                            &mut buf[at + tt_isa::dm::TILE_DATA as usize..],
                            slot,
                        )
                    });
                }
                let base = host.noc_address() + at as u64;
                let units = self.spread_for(n);
                let jobs = tensor::host_packed_upload_jobs(
                    &t.placement,
                    slot as u64,
                    data,
                    first..first + n,
                    base,
                    units,
                );
                self.staging_busy = true;
                let desc = crate::graph::OpDesc::placed("upload packed", [], [&t.placement]);
                self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
            }
            return Ok(());
        }
        let mut images = vec![0u8; tiles * slot];
        pack(
            0..tiles,
            &mut images[tt_isa::dm::TILE_DATA as usize..],
            slot,
        );
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        for tile in 0..tiles {
            let to = t.slot(tile);
            let range = to
                .channel()
                .range(to.offset() + tt_isa::dm::TILE_DATA, data)
                .ok_or_else(|| TensorError::Shape("packed upload range overflow".into()))?;
            let from = tile * slot + tt_isa::dm::TILE_DATA as usize;
            dev.dram_write(&d.w4, range, &images[from..from + data as usize])?;
        }
        Ok(())
    }

    /// Lay stored weights by column from now on (`tensor::Layout::ByColumn`;
    /// `docs/guide/storage-formats.md`): [`Session::store_bf16`],
    /// [`Session::store_bfp`] and [`Session::upload_bf16_weight`] put each column's tiles
    /// consecutive in one channel, the weight's only copy, so a one-row product reads each column
    /// in large pieces and a block reads it a tile at a time as before. Weights stored before
    /// keep their layout. On by default (`TT_WEIGHT_COLUMNS=0` at open turns it off).
    ///
    /// Its reads ahead come in 16 KiB pieces too, so the layout lowers a read ahead's cap to
    /// [`WEIGHT_LAYOUT_PREFETCH_CAP`] (`TT_PREFETCH_CAP` still rules).
    pub fn set_column_weights(&mut self, on: bool) -> Result<(), TensorError> {
        self.column_weights = on;
        self.push_prefetch_cap()
    }

    /// Deal a one-row product's in-span columns over its prefetching units too
    /// (`docs/guide/matmul.md`). Where a one-row product with `K`
    /// whole has units reading their first columns ahead (`Session::set_weight_prefetch`), each of
    /// them then also takes an even share of the columns its own units would read in the
    /// product's span ([`tensor::dealt_runs`]), instead of waiting for the product's barrier. Only
    /// which unit holds a column moves: bit for bit either way. On by default (`TT_EVEN_DEAL=0`
    /// at open turns it off); a development probe's weights ([`tensor::probe_deal`]) take
    /// precedence.
    pub fn set_even_deal(&mut self, on: bool) {
        self.even_deal = on;
    }

    /// How a weight of `grid` tiles stored now is laid ([`Session::set_column_weights`];
    /// interleaved wherever by column would take more GDDR, [`tensor::Layout::for_weight`]).
    pub fn stored_layout(&mut self, grid: [usize; 2]) -> Result<tensor::Layout, TensorError> {
        let wanted = match self.column_weights {
            true => tensor::Layout::ByColumn,
            false => tensor::Layout::Interleaved,
        };
        let n = self.dram_state()?.alloc.channel_count();
        Ok(tensor::Layout::for_weight(wanted, grid, n))
    }

    /// A stored BF16 weight ([`Session::store_bf16`]) widened to a new FP32 tensor, for any op
    /// but a product's `B`.
    pub fn widen_bf16(&mut self, stored: &DramTensor) -> Result<DramTensor, TensorError> {
        stored.expect("widening a stored BF16 weight", tensor::Elem::BF16)?;
        let t = stored.as_bf16().expect("a stored BF16 weight");
        let out = self.bf16_to_f32(&t)?;
        out.set_pad(stored.pad());
        Ok(out)
    }

    pub fn free_bf16(&mut self, tensor: crate::bf16::Bf16Tensor) -> Result<(), TensorError> {
        self.free_placement(tensor.placement)
    }

    /// Cast logical F32 to deterministic resident BFP storage. Zero padding
    /// cannot influence an exponent group. A dirty view is repaired via a copy.
    pub fn bfp_from_f32(
        &mut self,
        input: &DramTensor,
        format: crate::bfp::BfpFormat,
    ) -> Result<crate::bfp::BfpTensor, TensorError> {
        self.bfp_from_f32_laid(input, format, tensor::Layout::Interleaved)
    }

    /// [`Session::bfp_from_f32`] into a tensor laid as `layout` says.
    pub fn bfp_from_f32_laid(
        &mut self,
        input: &DramTensor,
        format: crate::bfp::BfpFormat,
        layout: tensor::Layout,
    ) -> Result<crate::bfp::BfpTensor, TensorError> {
        input.expect("BFP conversion", tensor::Elem::F32)?;
        let repaired = self.meet(input, tensor::PadNeed::Zero)?;
        let result = (|| {
            let source = repaired.as_ref().unwrap_or(input);
            let (out, jobs) =
                crate::bfp::compress(&mut self.dram_state()?.alloc, source, format, layout)?;
            let desc =
                crate::graph::OpDesc::placed("bfp compress", [&source.placement], [&out.placement]);
            if let Err(error) = self.submit_jobs(jobs, desc, RESET_BUDGET) {
                self.dram_state()?.alloc.free(&out.placement);
                return Err(error);
            }
            Ok(out)
        })();
        if let Some(repaired) = repaired {
            let _ = self.free(repaired);
        }
        result
    }

    /// Decode BFP storage to resident F32 through SrcA/MOVA2D on Tensix.
    /// Decoded subnormals normalize to zero, matching the measured Src path.
    pub fn bfp_to_f32(&mut self, input: &crate::bfp::BfpTensor) -> Result<DramTensor, TensorError> {
        let work = crate::bfp::expand(&mut self.dram_state()?.alloc, input)?;
        self.execute(work, RESET_BUDGET)
    }

    pub fn free_bfp(&mut self, tensor: crate::bfp::BfpTensor) -> Result<(), TensorError> {
        self.free_placement(tensor.placement)
    }

    /// Ordinary readback returns decoded logical F32, never packed numerics.
    pub fn download_bfp(&mut self, input: &crate::bfp::BfpTensor) -> Result<Vec<f32>, TensorError> {
        self.refuse_while_capturing("download")?;
        let decoded = self.bfp_to_f32(input)?;
        let result = self.download(&decoded);
        let free = self.free(decoded);
        result.and_then(|values| free.map(|()| values))
    }

    /// Diagnostic physical TileImage bytes per tile. The unused header bytes
    /// have no semantic value. Slot alignment bytes are excluded.
    pub fn download_bfp_raw(
        &mut self,
        input: &crate::bfp::BfpTensor,
    ) -> Result<Vec<Vec<u8>>, TensorError> {
        self.refuse_while_capturing("download")?;
        self.sync()?;
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        (0..input.tile_count())
            .map(|tile| {
                let slot = input.slot(tile);
                let mut bytes = vec![0; input.format().tile_image().total_bytes()];
                let range = slot
                    .channel()
                    .range(slot.offset(), bytes.len() as u64)
                    .ok_or_else(|| TensorError::Shape("BFP diagnostic range overflow".into()))?;
                dev.dram_read(&d.w4, range, &mut bytes)?;
                Ok(bytes)
            })
            .collect()
    }

    pub fn repack_bf16(
        &mut self,
        input: &crate::bf16::Bf16Tensor,
        sources: &[[usize; 2]],
        dims: [usize; 2],
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        let (out, jobs, desc) =
            crate::bf16::repack(&mut self.dram_state()?.alloc, input, sources, dims)?;
        if let Err(error) = self.submit_jobs(jobs, desc, RESET_BUDGET) {
            self.dram_state()?.alloc.free(&out.placement);
            return Err(error);
        }
        Ok(out)
    }

    pub(crate) fn repack_bf16_padded(
        &mut self,
        input: &crate::bf16::Bf16Tensor,
        sources: &[Option<[usize; 2]>],
        dims: [usize; 2],
        padding: u16,
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        let (out, jobs, desc) = crate::bf16::repack_padded(
            &mut self.dram_state()?.alloc,
            input,
            sources,
            dims,
            padding,
        )?;
        if let Err(error) = self.submit_jobs(jobs, desc, RESET_BUDGET) {
            self.dram_state()?.alloc.free(&out.placement);
            return Err(error);
        }
        Ok(out)
    }

    pub(crate) fn repack_bf16_padded_into(
        &mut self,
        input: &crate::bf16::Bf16Tensor,
        sources: &[Option<[usize; 2]>],
        output: &crate::bf16::Bf16Tensor,
        padding: u16,
    ) -> Result<(), TensorError> {
        let (jobs, desc) = crate::bf16::repack_padded_into(input, sources, output, padding)?;
        self.submit_jobs(jobs, desc, RESET_BUDGET)
    }

    /// General BF16 FPU windows, grouped into sixteen columns and continued
    /// over sixteen-datum blocks. Results remain F32 until the caller casts.
    pub fn bf16_pool_windows(
        &mut self,
        input: &crate::bf16::Bf16Tensor,
        windows: &[Vec<[usize; 2]>],
        divisors: &[usize],
        dims: [usize; 2],
    ) -> Result<DramTensor, TensorError> {
        crate::fpu::windows(self, input, windows, divisors, dims)
    }

    /// Upload BF16 storage bits without converting their values.
    pub fn upload_bf16(
        &mut self,
        values: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        self.upload_bf16_laid(values, rows, cols, tensor::Layout::Interleaved)
    }

    /// [`Session::upload_bf16`] into a tensor laid as `layout` says.
    fn upload_bf16_laid(
        &mut self,
        values: &[u16],
        rows: usize,
        cols: usize,
        layout: tensor::Layout,
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(values.len()) {
            return Err(TensorError::Shape("invalid BF16 upload shape".into()));
        }
        self.refuse_while_capturing("upload BF16")?;
        let tiles = rows
            .div_ceil(32)
            .checked_mul(cols.div_ceil(32))
            .ok_or_else(|| TensorError::Shape("BF16 tile count overflow".into()))?;
        let output = crate::bf16::Bf16Tensor {
            rows,
            cols,
            placement: self.dram_state()?.alloc.alloc_laid(
                [rows.div_ceil(32), cols.div_ceil(32)],
                crate::bf16::TILE_SLOT,
                layout,
            )?,
        };
        let result = (|| {
            let d = self.dram.as_ref().expect("enabled above");
            for t in 0..tiles {
                let mut image = vec![0u8; crate::bf16::TILE_SLOT as usize];
                for r in 0..32 {
                    for c in 0..32 {
                        let row = t / cols.div_ceil(32) * 32 + r;
                        let col = t % cols.div_ceil(32) * 32 + c;
                        if row < rows && col < cols {
                            let offset =
                                tt_isa::dm::TILE_DATA as usize + tt_isa::dm::face_index(r, c) * 2;
                            image[offset..offset + 2]
                                .copy_from_slice(&values[row * cols + col].to_le_bytes());
                        }
                    }
                }
                self.dev.dram_write(&d.w4, output.slot(t), &image)?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            self.dram_state()?.alloc.free(&output.placement);
            return Err(error);
        }
        Ok(output)
    }

    /// Explicit raw BF16 readback. Never used for native arithmetic.
    pub fn download_bf16(
        &mut self,
        tensor: &crate::bf16::Bf16Tensor,
    ) -> Result<Vec<u16>, TensorError> {
        self.refuse_while_capturing("download BF16")?;
        self.sync()?;
        let mut values = vec![0; tensor.rows * tensor.cols];
        let ct = tensor.cols.div_ceil(32);
        let d = self.dram.as_ref().expect("BF16 requires enabled GDDR");
        for t in 0..tensor.tile_count() {
            // The slot as it was allocated: a BF16 slot, or an FP32-sized one (a packed row,
            // `tensor::pack_row`); the datums sit at the same offsets in either.
            let slot = tensor.slot(t);
            let mut image = vec![0u8; slot.len() as usize];
            self.dev.dram_read(&d.w4, slot, &mut image)?;
            for r in 0..32 {
                for c in 0..32 {
                    let row = t / ct * 32 + r;
                    let col = t % ct * 32 + c;
                    if row < tensor.rows && col < tensor.cols {
                        let at = tt_isa::dm::TILE_DATA as usize + tt_isa::dm::face_index(r, c) * 2;
                        values[row * tensor.cols + col] =
                            u16::from_le_bytes([image[at], image[at + 1]]);
                    }
                }
            }
        }
        Ok(values)
    }

    /// Opt-in BF16 Src pooling of a resident 16x16 block. General F32
    /// reductions retain their SFPU numerical contracts.
    pub fn fpu_pool_block(
        &mut self,
        tensor: &DramTensor,
        op: crate::fpu::PoolOp,
    ) -> Result<DramTensor, TensorError> {
        let work = crate::fpu::block(&mut self.dram_state()?.alloc, tensor, op)?;
        self.execute(work, RESET_BUDGET)
    }

    /// Transpose a resident 16x16 F32-storage face through an explicit Src
    /// conversion. This operation truncates operands according to `route`;
    /// raw tensor copies and payload-preserving transpose use repack instead.
    pub fn transpose_src_block(
        &mut self,
        tensor: &DramTensor,
        route: SrcRoute,
    ) -> Result<DramTensor, TensorError> {
        let work = crate::fpu::transpose_block(&mut self.dram_state()?.alloc, tensor, route)?;
        self.execute(work, RESET_BUDGET)
    }

    /// Pool a physically packed BF16 16x16 block directly through SrcA.
    /// The result is F32; BF16 inputs do not undergo another rounding step.
    pub fn bf16_pool_block(
        &mut self,
        tensor: &crate::bf16::Bf16Tensor,
        op: crate::fpu::PoolOp,
    ) -> Result<DramTensor, TensorError> {
        let work = crate::fpu::bf16_block(&mut self.dram_state()?.alloc, tensor, op)?;
        self.execute(work, RESET_BUDGET)
    }

    /// Traceable shape/index constants encoded as mover immediates. Callers
    /// must use upload for tensor data; this API is for operation metadata.
    pub fn metadata(
        &mut self,
        bits: &[u32],
        dims: [usize; 2],
        elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let work = tensor::metadata(&mut self.dram_state()?.alloc, bits, dims, elem)?;
        self.execute(work, RESET_BUDGET)
    }

    /// Upload a row-major `[rows, cols]` matrix to GDDR.
    pub fn upload(
        &mut self,
        values: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<DramTensor, TensorError> {
        self.upload_src(Src::F32(values), rows, cols, crate::tensor::Elem::F32)
    }

    /// Upload a row-major `[rows, cols]` matrix of `elem` datums, as their
    /// bits (`DramTensor::upload_bits`).
    pub fn upload_bits(
        &mut self,
        values: &[u32],
        rows: usize,
        cols: usize,
        elem: crate::tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        self.upload_src(Src::Bits(values), rows, cols, elem)
    }

    fn upload_src(
        &mut self,
        values: Src<'_>,
        rows: usize,
        cols: usize,
        elem: crate::tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        if values.len() != rows * cols {
            return Err(TensorError::Shape(format!(
                "{} values for a [{rows}, {cols}] tensor",
                values.len()
            )));
        }
        let span = crate::startup::span(crate::startup::Stage::Upload);
        span.bytes((rows * cols * 4) as u64);
        // Written by the host now and not by a replay: never a capture's reused slots.
        let t = self
            .dram_state()?
            .alloc
            .uploading(|a| DramTensor::alloc_elem(a, rows, cols, elem))?;
        if let Err(e) = self.write_src(&t, values, true) {
            let _ = self.free(t);
            return Err(e);
        }
        Ok(t)
    }

    /// `values` into `t`'s slots: by the card from pinned host memory where
    /// it can ([`Session::set_host_dma`]), queued behind what is queued, else
    /// through the BAR -- which, for slots that are not `fresh`, waits for
    /// queued work first, since it may still read them.
    fn write_src(
        &mut self,
        t: &DramTensor,
        values: Src<'_>,
        fresh: bool,
    ) -> Result<(), TensorError> {
        t.check_write(values.len(), values.bits())?;
        // What the host writes in a capture a replay does not write again: its slots are not the
        // capture's to reuse.
        if let Some(d) = self.dram.as_mut() {
            d.alloc.note_host_written(&t.placement);
        }
        let [rt, ct] = t.grid();
        let tiles = rt * ct;
        if tiles >= HOST_DMA_MIN_UPLOAD && self.capture.is_none() {
            if let Some(()) = self.dma_upload(t, values, tiles)? {
                t.set_pad(tensor::Pad::Zero);
                return Ok(());
            }
        }
        if !fresh {
            self.sync()?;
        }
        let mut images = vec![0u8; tiles * crate::matmul::TILE_IMAGE_BYTES];
        values.tilize(t, 0..tiles, &mut images, crate::matmul::TILE_IMAGE_BYTES);
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        t.write_images(dev, &d.w4, &images)
    }

    /// Download a tensor of any element type to row-major datums' bits.
    pub fn download_bits(&mut self, t: &DramTensor) -> Result<Vec<u32>, TensorError> {
        self.refuse_while_capturing("download")?;
        self.sync()?;
        if let Some(v) = self.dma_download(t)? {
            return Ok(v.iter().map(|v| v.to_bits()).collect());
        }
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        t.download_bits(dev, &d.w4)
    }

    /// Download a tensor to row-major values.
    pub fn download(&mut self, t: &DramTensor) -> Result<Vec<f32>, TensorError> {
        t.expect("a download as FP32 values", tensor::Elem::F32)?;
        self.refuse_while_capturing("download")?;
        self.sync()?;
        if let Some(v) = self.dma_download(t)? {
            return Ok(v);
        }
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        t.download(dev, &d.w4)
    }

    /// Move tensors between the host and GDDR by the card's own DMA, through
    /// pinned host memory (`Transport::host_memory`, one 1 GiB hugepage on
    /// silicon), rather than the host's stores and loads through a BAR: on
    /// card 0, ~20 GB/s up and ~27 down against 0.15 and 0.04 through this
    /// VM's uncached BAR (`silicon_bench_host_dma`). On by default; where no
    /// host memory can be pinned, transfers take the BAR and the reason is
    /// said once.
    pub fn set_host_dma(&mut self, on: bool) {
        self.host_dma = on;
    }

    /// Where tensors take the tile layout on their way to the card, and lose
    /// it on the way back: [`Tilize::Host`] (the default) or
    /// [`Tilize::Card`]. Either way the session's callers -- Burn among them
    /// -- see row-major data only, and the bits are the same. The host is
    /// the default because it is faster everywhere card 0 measured
    /// (`silicon_bench_host_dma::session_transfers`): the host copies the
    /// rows into pinned memory either way, at about the cost of tilizing
    /// them, and a mover tilizes at ~2.6 us a tile (1024² up, 32 tiles: card
    /// 0.98 ms, host 0.55). Applies to the card's DMA
    /// ([`Session::set_host_dma`]); the BAR path always tilizes on the host.
    pub fn set_tilize(&mut self, at: Tilize) {
        self.tilize = at;
    }

    /// The pinned staging buffer, pinned on first use; `None` (said once) if
    /// it cannot be, or host DMA is off.
    fn staging(&mut self) -> Option<&mut Box<dyn tt_device::HostMemory>> {
        if !self.host_dma {
            return None;
        }
        if self.staging.is_none() {
            let got = self
                .dev
                .transport()
                .host_memory(HOST_DMA_STAGING)
                .map_err(|e| e.to_string());
            if let Err(e) = &got {
                eprintln!(
                    "session: tensor transfers go through the BAR, not the card's DMA: \
                     no host memory for it ({e})"
                );
            }
            self.staging = Some(got);
        }
        self.staging.as_mut().and_then(|s| s.as_mut().ok())
    }

    /// [`Session::write_src`] by the card: tilized into the next free part of
    /// the staging ring, then each unit's share queued like an op's -- behind
    /// what is queued on it (whose lists end with their kernels done, so the
    /// L1 it stages through is free), with a barrier after, as an op has (so
    /// no later op on another unit reads a tile before it lands, and no write
    /// overtakes an earlier op still reading). Nothing waits: the ring syncs
    /// only when it wraps onto memory a queued transfer may still read.
    /// `None` if there is no host memory.
    fn dma_upload(
        &mut self,
        t: &DramTensor,
        values: Src<'_>,
        tiles: usize,
    ) -> Result<Option<()>, TensorError> {
        // The DMA's records read interleaved tensors only; a weight laid by column goes tile by
        // tile through its slots.
        if self.staging().is_none() || t.placement.layout() != tensor::Layout::Interleaved {
            return Ok(None);
        }
        let stride = tensor::row_major_stride(t.cols);
        if self.tilize == Tilize::Card && t.rows * stride <= HOST_DMA_STAGING {
            // Row-major into the pinned memory; the card makes the tiles.
            let at = self.staging_region(t.rows * stride)?;
            let host = self.staging().expect("checked above");
            host.with_bytes(&mut |buf| {
                copy_rows(values.bytes(), t.rows, t.cols * 4, &mut buf[at..], stride)
            });
            let base = host.noc_address() + at as u64;
            let units = self.spread_for(tiles);
            let jobs =
                tensor::row_major_dma_jobs(t.tensor_ref(), [t.rows, t.cols], true, base, units);
            self.staging_busy = true;
            // From host memory, which is no tensor: `t` is only written.
            let desc = crate::graph::OpDesc::new("upload", [], [t]);
            self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
            return Ok(Some(()));
        }
        let slot = tt_isa::dm::TILE_SLOT as usize;
        let per = HOST_DMA_STAGING / slot;
        for first in (0..tiles).step_by(per) {
            let n = (tiles - first).min(per);
            let at = self.staging_region(n * slot)?;
            let host = self.staging().expect("checked above");
            // Tilized straight into the pinned memory the card reads.
            {
                let span = crate::startup::span(crate::startup::Stage::Tilize);
                span.bytes((n * slot) as u64);
                host.with_bytes(&mut |buf| {
                    values.tilize(t, first..first + n, &mut buf[at..], slot)
                });
            }
            let base = host.noc_address() + at as u64;
            let units = self.spread_for(n);
            let jobs = tensor::host_dma_jobs(t.tensor_ref(), first..first + n, true, base, units);
            self.staging_busy = true;
            // From host memory, which is no tensor: `t` is only written.
            let desc = crate::graph::OpDesc::new("upload", [], [t]);
            self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        }
        Ok(Some(()))
    }

    /// [`Session::staging_region`] from a 64-byte boundary, as a card's host move needs
    /// (`tt_isa::dm::op::HOST_READ`: host and L1 congruent mod 64).
    fn staging_region_aligned(&mut self, bytes: usize) -> Result<usize, TensorError> {
        let aligned = self
            .staging_at
            .next_multiple_of(tt_isa::dram::ALIGN as usize);
        if aligned + bytes <= HOST_DMA_STAGING {
            self.staging_at = aligned;
        }
        self.staging_region(bytes)
    }

    /// `bytes` of the staging ring from its next free byte, syncing first if
    /// they would wrap onto memory a queued upload may still read.
    fn staging_region(&mut self, bytes: usize) -> Result<usize, TensorError> {
        if self.staging_at + bytes > HOST_DMA_STAGING {
            if self.staging_busy {
                self.sync()?;
            }
            self.staging_at = 0;
        }
        let at = self.staging_at;
        self.staging_at += bytes;
        Ok(at)
    }

    /// A development probe (`docs/guide/matmul.md`, the cross-op weight
    /// prefetch): read `t`'s tiles into L1 on `units`, `per_unit` consecutive tiles a unit (one
    /// `READ_RUN` each, unit `units.start + k` reading tiles `k * per_unit..`) into slots from
    /// `at`, queued without a barrier, so ops queued after it on other units do not wait for it;
    /// [`Session::sync`] does. What a prefetch on units an op leaves idle would issue. Nothing
    /// reads the slots, and an op on those units plans over them.
    #[doc(hidden)]
    pub fn probe_prefetch(
        &mut self,
        t: &DramTensor,
        units: std::ops::Range<usize>,
        at: u64,
        per_unit: usize,
    ) -> Result<(), TensorError> {
        use tt_isa::dm::{record, TILE_SLOT};
        let refuse = |why: String| Err(TensorError::Shape(format!("probe_prefetch: {why}")));
        let [rt, ct] = t.grid();
        let data = tt_isa::l1::DATA;
        if self.capture.is_some() {
            return refuse("not in a capture".into());
        }
        if units.is_empty() || units.end > self.units.len() || per_unit == 0 {
            return refuse(format!("units {units:?} of {}", self.units.len()));
        }
        if units.len() * per_unit > rt * ct {
            return refuse(format!("{} tiles of {}", units.len() * per_unit, rt * ct));
        }
        if at % 64 != 0 || at < data.base || at + per_unit as u64 * TILE_SLOT > data.end {
            return refuse(format!("{per_unit} slots at {at:#x}"));
        }
        let x = t.tensor_ref();
        let jobs = (0..units.end)
            .map(|u| match u.checked_sub(units.start) {
                None => Vec::new(),
                Some(k) => {
                    let mut entries = vec![[
                        record::READ_RUN,
                        (k * per_unit) as u32,
                        per_unit as u32,
                        at as u32,
                        0,
                        ct as u32,
                        0,
                        0,
                    ]];
                    entries.extend(x.encode());
                    vec![Step::List {
                        what: "probe prefetch",
                        entries,
                    }]
                }
            })
            .collect();
        self.unbarriered = true;
        let desc = crate::graph::OpDesc::new("probe prefetch", [t], []);
        let r = self.submit_jobs_on(jobs, desc, units.end, RESET_BUDGET);
        self.unbarriered = false;
        r
    }

    /// A development probe of `record::GATHER_INDEXED` alone (`docs/guide/mixture-of-experts.md`),
    /// the mover's part of a routed product without its kernel: one unit reads `ids`' tile into a
    /// slot at the top of `DATA`, then one `GATHER_INDEXED` reads `b`'s first tile of block
    /// `ids[row, r]` (columns or rows, `mode`, blocks of `block` tiles) into the slot below. An id
    /// at or past `b`'s blocks stops the mover with `DOMAIN` before it reads, which
    /// [`Session::sync`] reports, the routed product's kernel not left waiting for it.
    #[doc(hidden)]
    pub fn probe_gather_indexed(
        &mut self,
        b: &DramTensor,
        ids: &DramTensor,
        [row, r]: [usize; 2],
        block: usize,
        mode: tensor::Routed,
    ) -> Result<(), TensorError> {
        use tt_isa::dm::{record, TILE_SLOT};
        let [br, bc] = b.grid();
        let bound = match mode {
            tensor::Routed::Columns => bc / block.max(1),
            tensor::Routed::Rows => br / block.max(1),
        };
        if self.capture.is_some() || block == 0 || bound == 0 || r >= 32 || row >= ids.rows {
            return Err(TensorError::Shape(format!(
                "probe_gather_indexed: row {row}, index {r}, blocks of {block} tiles"
            )));
        }
        ids.expect("probe_gather_indexed's ids", tensor::Elem::I32)?;
        let idx_slot = tt_isa::l1::DATA.end - TILE_SLOT;
        let b_at = idx_slot - TILE_SLOT;
        let format = record::gather_b_format(b.format().l1()).ok_or_else(|| {
            TensorError::Shape(format!(
                "probe_gather_indexed: no gather reads {:?}",
                b.format()
            ))
        })?;
        let (ri, rb) = (ids.tensor_ref().encode(), b.tensor_ref().encode());
        let q = row % 32;
        let idx_at = idx_slot as u32 + ((q / 16 * 512 + q % 16 * 16) * 4) as u32;
        let mut entries = vec![
            [
                record::READ_RUN,
                ((row / 32) * ids.grid()[1]) as u32,
                1,
                idx_slot as u32,
                0,
                ids.grid()[1] as u32,
                0,
                0,
            ],
            ri[0],
            ri[1],
            [
                record::GATHER_INDEXED,
                record::GATHER_A_RESIDENT | 1 << 8 | format,
                b_at as u32,
                b_at as u32,
                0,
                1,
                0,
                1,
            ],
        ];
        entries.extend(ri);
        entries.extend(rb);
        entries.push([
            idx_at,
            r as u32,
            block as u32,
            bound as u32,
            match mode {
                tensor::Routed::Columns => record::GATHER_INDEXED_COLUMNS,
                tensor::Routed::Rows => record::GATHER_INDEXED_ROWS,
            },
            0,
            0,
            0,
        ]);
        let job = vec![Step::List {
            what: "probe gather indexed",
            entries,
        }];
        let desc = crate::graph::OpDesc::new("probe gather indexed", [ids, b], []);
        self.submit_jobs_on(vec![job], desc, 1, RESET_BUDGET)
    }

    /// A development probe (`docs/guide/matmul.md`, the read ceiling): every
    /// tile of `t` read once into L1 on the first `units` units, as one op with its barrier, so it
    /// can be captured and replayed and its time is the card's. `order` deals the tiles as
    /// [`StreamOrder`] says; each unit reads them as `READ_RUN`s of at most `window` tiles into the
    /// same `window` slots at the top of `DATA`, which nothing reads. Returns, for each unit, the
    /// tiles `(i, j)` its last run left in slots `0..` (for the caller to check).
    #[doc(hidden)]
    pub fn probe_stream(
        &mut self,
        t: &DramTensor,
        units: usize,
        order: StreamOrder,
        window: usize,
    ) -> Result<Vec<Vec<[usize; 2]>>, TensorError> {
        use tt_isa::dm::{record, TILE_SLOT};
        let refuse = |why: String| Err(TensorError::Shape(format!("probe_stream: {why}")));
        let [rt, ct] = t.grid();
        let data = tt_isa::l1::DATA;
        if units == 0 || units > self.units.len() {
            return refuse(format!("{units} units of {}", self.units.len()));
        }
        if window == 0 || data.base + window as u64 * TILE_SLOT > data.end {
            return refuse(format!("{window} slots"));
        }
        let at = (data.end - window as u64 * TILE_SLOT) as u32;
        let x = t.tensor_ref();
        // Each unit's runs, as `(first, count, column_major)` over `t`'s grid.
        let runs: Vec<Vec<(usize, usize, bool)>> = match order {
            StreamOrder::Columns => (0..units)
                .map(|u| {
                    (u..ct)
                        .step_by(units)
                        .flat_map(|j| {
                            (0..rt)
                                .step_by(window)
                                .map(move |i| (j * rt + i, window.min(rt - i), true))
                        })
                        .collect()
                })
                .collect(),
            StreamOrder::Rows => tensor::runs(rt * ct, units, usize::MAX)
                .into_iter()
                .map(|r| {
                    r.clone()
                        .step_by(window)
                        .map(|n| (n, window.min(r.end - n), false))
                        .collect()
                })
                .collect(),
        };
        let mut last = Vec::with_capacity(units);
        let mut jobs: Vec<tensor::Job> = Vec::with_capacity(units);
        for unit_runs in &runs {
            let mut entries = Vec::new();
            for &(first, count, column_major) in unit_runs {
                entries.push([
                    record::READ_RUN,
                    first as u32,
                    count as u32,
                    at,
                    if column_major { 4 } else { 0 },
                    ct as u32,
                    if column_major { rt as u32 } else { 0 },
                    0,
                ]);
                entries.extend(x.encode());
            }
            last.push(unit_runs.last().map_or(Vec::new(), |&(first, count, cm)| {
                (first..first + count)
                    .map(|n| {
                        if cm {
                            [n % rt, n / rt]
                        } else {
                            [n / ct, n % ct]
                        }
                    })
                    .collect()
            }));
            jobs.push(if entries.is_empty() {
                Vec::new()
            } else {
                vec![Step::List {
                    what: "probe stream",
                    entries,
                }]
            });
        }
        let desc = crate::graph::OpDesc::new("probe stream", [t], []);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        Ok(last)
    }

    /// A development probe (`docs/guide/l1-residency.md`): one row delivered to units
    /// that each read it whole, by `scheme` ([`crate::residency::RowScheme`]), as two ops with their
    /// barriers -- three for [`RowScheme::Relay`](crate::residency::RowScheme::Relay) -- so it can be
    /// captured and replayed and its time is the card's.
    ///
    /// The row is `twin`'s (`[rows, 32]` F32, `rows` a multiple of 32: a `[1, 32 rows]` row
    /// packed, as [`tensor::pack_row`] lays it out). Units `producers` hold its output tiles,
    /// dealt as [`tensor::runs`] deals an element-wise op's, each tile's data row in the slots from
    /// [`RowLayout::src`] (`packed_twin_writes`' source); each writes its rows' two face rows a
    /// tile. Units `readers` each end with the twin's tiles in the slots from [`RowLayout::dst`].
    /// The L1 schemes keep the row in [`RowLayout::region`] at the top of `DATA` on the units that
    /// hold it, and let every unit's movers write and read that window. Nothing else may run on
    /// these units' `DATA` between the probe's ops.
    #[doc(hidden)]
    pub fn probe_row_delivery(
        &mut self,
        scheme: crate::residency::RowScheme,
        producers: std::ops::Range<usize>,
        readers: std::ops::Range<usize>,
        twin: &DramTensor,
    ) -> Result<RowLayout, TensorError> {
        use crate::residency::{holders, rectangles, RowScheme};
        use tt_isa::dm::{mcast_corners, op, record, TILE_DATA, TILE_SLOT};
        const FACE: u64 = 1024;
        let refuse = |why: String| Err(TensorError::Shape(format!("probe_row_delivery: {why}")));
        let n = self.units.len();
        let [rt, ct] = twin.grid();
        let rows = rt * 32;
        if ct != 1 || twin.cols != 32 || twin.rows != rows {
            return refuse(format!("a twin of [{}, {}]", twin.rows, twin.cols));
        }
        if producers.is_empty() || readers.is_empty() || producers.end > n || readers.end > n {
            return refuse(format!(
                "producers {producers:?}, readers {readers:?} of {n}"
            ));
        }
        if self.l1_region_base().is_some() {
            return refuse(
                "its row takes the top of `DATA`, which this session keeps as a region \
                 (`set_residency`, `set_l1_region`): turn them off"
                    .into(),
            );
        }
        let runs = tensor::runs(rows, producers.len(), usize::MAX);
        let most = runs.iter().map(|r| r.len()).max().unwrap_or(0) as u64;
        let bytes = rt as u64 * TILE_SLOT;
        let data = tt_isa::l1::DATA;
        let region = data.end - bytes;
        let dst = region - bytes;
        let src = (dst - most * TILE_SLOT) & !63;
        if src < data.base {
            return refuse(format!("{rows} rows over {} producers", producers.len()));
        }
        let at = |u: usize| {
            let t = self.units[u].tile;
            (t.x(), t.y())
        };
        let all: Vec<(u8, u8)> = (0..n).map(at).collect();
        if scheme != RowScheme::Gddr {
            self.set_l1_writes(crate::dm::L1Writes {
                tiles: all.clone(),
                window: region..data.end,
                reads: self.l1_writes.reads.clone(),
            })?;
        }
        let reading: Vec<usize> = readers.clone().collect();
        let (held, holder_of) = match scheme {
            RowScheme::Held(h) => holders(&reading, h),
            RowScheme::Relay => holders(&reading, 1),
            _ => (reading.clone(), reading.iter().map(|&r| (r, r)).collect()),
        };
        let xy = |(x, y): (u8, u8)| (x as u32, y as u32);
        // A producer's writes, a batch a `TRANSFER_SIDE_MAX` of entries.
        let producer = |k: usize, u: usize| -> Vec<[u32; 8]> {
            let (first, count) = (runs[k].start, runs[k].len());
            if scheme == RowScheme::Gddr {
                return tensor::packed_twin_writes(twin, first, count, src);
            }
            let others: Vec<(u8, u8)> = reading
                .iter()
                .filter(|&&r| r != u)
                .map(|&r| all[r])
                .collect();
            let rects = rectangles(&others);
            let mut out = Vec::new();
            for m in 0..count {
                let (kk, r) = (first + m, ((first + m) % 32) as u64);
                for half in 0..2u64 {
                    let from = (src + m as u64 * TILE_SLOT + TILE_DATA + half * FACE) as u32;
                    let to = (region
                        + (kk / 32) as u64 * TILE_SLOT
                        + TILE_DATA
                        + (2 * (r / 16) + half) * FACE
                        + (r % 16) * 64) as u32;
                    let unicast = |t: (u8, u8)| {
                        let (x, y) = xy(t);
                        [op::WRITE_L1, x, y, to, from, 64, 0, 0]
                    };
                    match scheme {
                        RowScheme::Multicast | RowScheme::MulticastRunAcks => {
                            let run = match scheme {
                                RowScheme::MulticastRunAcks => tt_isa::dm::MCAST_RUN_ACKS,
                                _ => 0,
                            };
                            if reading.contains(&u) {
                                out.push(unicast(all[u]));
                            }
                            out.extend(rects.iter().map(|&(s, e)| match s == e {
                                true => unicast(s),
                                false => [
                                    op::WRITE_L1_MCAST,
                                    mcast_corners(s, e),
                                    0,
                                    to,
                                    from,
                                    64,
                                    run,
                                    0,
                                ],
                            }));
                        }
                        _ => out.extend(held.iter().map(|&h| unicast(all[h]))),
                    }
                }
            }
            out
        };
        let transfer = |what: &'static str, writes: Vec<[u32; 8]>| -> Vec<Step> {
            vec![Step::Transfer {
                what,
                depth: 1,
                batches: writes
                    .chunks(tensor::TRANSFER_SIDE_MAX)
                    .map(|w| tensor::TransferBatch {
                        read: Vec::new(),
                        write: w.to_vec(),
                    })
                    .collect(),
            }]
        };
        let jobs = (0..producers.end)
            .map(|u| match u.checked_sub(producers.start) {
                None => Vec::new(),
                Some(k) => transfer("probe row writes", producer(k, u)),
            })
            .collect();
        // Through GDDR, the twin is written; the L1 schemes move the row between units' L1 only.
        let desc = match scheme {
            RowScheme::Gddr => crate::graph::OpDesc::new("probe row writes", [], [twin]),
            _ => crate::graph::OpDesc::new("probe row writes", [], []),
        };
        self.submit_jobs_on(jobs, desc, producers.end, RESET_BUDGET)?;
        // The relay: the gatherer multicasts the row whole, a request at a time, to the others.
        if scheme == RowScheme::Relay {
            let g = held[0];
            let others: Vec<(u8, u8)> = reading
                .iter()
                .filter(|&&r| r != g)
                .map(|&r| all[r])
                .collect();
            let mut writes = Vec::new();
            let max = tt_isa::noc::niu::MAX_REQUEST_BYTES as u64;
            for off in (0..bytes).step_by(max as usize) {
                let (a, len) = ((region + off) as u32, (bytes - off).min(max) as u32);
                for (s, e) in rectangles(&others) {
                    writes.push(match s == e {
                        true => [op::WRITE_L1, s.0 as u32, s.1 as u32, a, a, len, 0, 0],
                        false => [op::WRITE_L1_MCAST, mcast_corners(s, e), 0, a, a, len, 0, 0],
                    });
                }
            }
            let jobs = (0..=g)
                .map(|u| match u == g {
                    true => transfer("probe row relay", writes.clone()),
                    false => Vec::new(),
                })
                .collect();
            // L1 to L1 only: no GDDR tensor.
            let desc = crate::graph::OpDesc::new("probe row relay", [], []);
            self.submit_jobs_on(jobs, desc, g + 1, RESET_BUDGET)?;
        }
        let reader = |u: usize| -> Vec<[u32; 8]> {
            if scheme == RowScheme::Gddr {
                let mut e = vec![[record::READ_RUN, 0, rt as u32, dst as u32, 0, 1, 0, 0]];
                e.extend(twin.tensor_ref().encode());
                return e;
            }
            let mut from = holder_of[&u];
            if PROBE_ROW_MISROUTE.load(std::sync::atomic::Ordering::Relaxed) {
                let k = reading
                    .iter()
                    .position(|&r| r == from)
                    .expect("a holder reads");
                from = reading[(k + 1) % reading.len()];
            }
            let (x, y) = xy(all[from]);
            let max = tt_isa::noc::niu::MAX_REQUEST_BYTES as u64;
            (0..bytes)
                .step_by(max as usize)
                .map(|off| {
                    let len = (bytes - off).min(max) as u32;
                    [
                        op::READ_L1,
                        x,
                        y,
                        (region + off) as u32,
                        (dst + off) as u32,
                        len,
                        0,
                        0,
                    ]
                })
                .collect()
        };
        let jobs = (0..readers.end)
            .map(|u| match readers.contains(&u) {
                true => vec![Step::List {
                    what: "probe row reads",
                    entries: reader(u),
                }],
                false => Vec::new(),
            })
            .collect();
        // Through GDDR, the twin is read; the L1 schemes read the holders' L1 only.
        let desc = match scheme {
            RowScheme::Gddr => crate::graph::OpDesc::new("probe row reads", [twin], []),
            _ => crate::graph::OpDesc::new("probe row reads", [], []),
        };
        self.submit_jobs_on(jobs, desc, readers.end, RESET_BUDGET)?;
        Ok(RowLayout {
            src,
            region,
            dst,
            bytes,
        })
    }

    /// The rate RISCV NC moves L1 to other units' L1 (`docs/guide/matmul.md`):
    /// unit `sender`'s NC writes `bytes` from the top of its `DATA` to the same place on every unit
    /// of `receivers`, `repeats` times over, in requests of `piece` bytes, as [`ProbeWrites`] says;
    /// then every receiver's copy is checked against the sender's pattern. The host's time from
    /// queueing to the sync, which the caller differences between two `repeats` to drop the host's
    /// share. Nothing else may run on these units' `DATA` top meanwhile. Dev-facing.
    #[doc(hidden)]
    pub fn probe_multicast(
        &mut self,
        sender: usize,
        receivers: &[usize],
        bytes: u32,
        piece: u32,
        repeats: u32,
        writes: ProbeWrites,
    ) -> Result<std::time::Duration, TensorError> {
        use crate::residency::rectangles;
        use tt_isa::dm::{mcast_corners, op, MCAST_RUN_ACKS};
        let refuse = |why: String| Err(TensorError::Shape(format!("probe_multicast: {why}")));
        let n = self.units.len();
        if sender >= n || receivers.is_empty() || receivers.iter().any(|&r| r >= n || r == sender) {
            return refuse(format!(
                "sender {sender}, receivers {receivers:?} of {n} units"
            ));
        }
        let max = match writes {
            ProbeWrites::Unicast => tt_isa::noc::niu::MAX_REQUEST_BYTES,
            ProbeWrites::Multicast { .. } => tt_isa::dm::MCAST_LEN_MAX,
        };
        if piece == 0 || piece > max || piece % 64 != 0 || bytes == 0 || bytes % piece != 0 {
            return refuse(format!(
                "{bytes} bytes in pieces of {piece} (64-byte multiples to {max})"
            ));
        }
        if self.l1_region_base().is_some() {
            return refuse(
                "its window takes the top of `DATA`, which this session keeps as a region".into(),
            );
        }
        let data = tt_isa::l1::DATA;
        let region = (data.end - bytes as u64) & !63;
        if region < data.base {
            return refuse(format!("{bytes} bytes past `DATA`"));
        }
        let at = |u: usize| {
            let t = self.units[u].tile;
            (t.x(), t.y())
        };
        let all: Vec<(u8, u8)> = (0..n).map(at).collect();
        self.set_l1_writes(crate::dm::L1Writes {
            tiles: all.clone(),
            window: region..data.end,
            reads: self.l1_writes.reads.clone(),
        })?;
        // The sender's pattern, and the receivers' copies cleared.
        let pattern: Vec<u8> = (0..bytes)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        self.sync()?;
        for (u, fill) in std::iter::once((sender, &pattern[..]))
            .chain(receivers.iter().map(|&r| (r, &[0u8][..])))
            .collect::<Vec<_>>()
        {
            let unit = &self.units[u];
            let w = unit
                .resident
                .as_ref()
                .ok_or_else(|| TensorError::Shape("probe_multicast: a unit not started".into()))?;
            let buf = if fill.len() == bytes as usize {
                fill.to_vec()
            } else {
                vec![0; bytes as usize]
            };
            self.dev.write(w.window(), unit.tile, region, &buf)?;
        }
        let to: Vec<(u8, u8)> = receivers.iter().map(|&r| all[r]).collect();
        let rects = rectangles(&to);
        let a = region as u32;
        let mut list = Vec::new();
        for _ in 0..repeats {
            let pieces = bytes / piece;
            for k in 0..pieces {
                let (at, last) = (a + k * piece, k + 1 == pieces);
                match writes {
                    ProbeWrites::Unicast => list
                        .extend(to.iter().map(|&(x, y)| {
                            [op::WRITE_L1, x as u32, y as u32, at, at, piece, 0, 0]
                        })),
                    ProbeWrites::Multicast { run } => {
                        for (i, &(s, e)) in rects.iter().enumerate() {
                            // A run's acknowledgements settled at the strip's last request, as a
                            // product's sender settles a strip's (`tile_op::multicast`).
                            let in_run = run && !(last && i + 1 == rects.len());
                            // Every rectangle a multicast, one tile too, as a product's sender
                            // sends (`tile_op::multicast`).
                            list.push([
                                op::WRITE_L1_MCAST,
                                mcast_corners(s, e),
                                0,
                                at,
                                at,
                                piece,
                                if in_run { MCAST_RUN_ACKS } else { 0 },
                                0,
                            ]);
                        }
                    }
                }
            }
        }
        let job = vec![Step::Transfer {
            what: "probe multicast",
            depth: 1,
            batches: list
                .chunks(tensor::TRANSFER_SIDE_MAX)
                .map(|w| tensor::TransferBatch {
                    read: Vec::new(),
                    write: w.to_vec(),
                })
                .collect(),
        }];
        let jobs = (0..=sender)
            .map(|u| if u == sender { job.clone() } else { Vec::new() })
            .collect();
        let t0 = std::time::Instant::now();
        // L1 to L1 only: no GDDR tensor.
        let desc = crate::graph::OpDesc::new("probe multicast", [], []);
        self.submit_dma(jobs, desc, sender + 1)?;
        let took = t0.elapsed();
        for &r in receivers {
            let unit = &self.units[r];
            let w = unit.resident.as_ref().expect("checked above");
            let mut got = vec![0u8; bytes as usize];
            self.dev.read(w.window(), unit.tile, region, &mut got)?;
            if got != pattern {
                let first = got
                    .iter()
                    .zip(&pattern)
                    .position(|(g, p)| g != p)
                    .unwrap_or(0);
                return refuse(format!("receiver {r} differs from byte {first}"));
            }
        }
        Ok(took)
    }

    /// Run a transfer's jobs to their end, without a barrier (nothing is
    /// queued behind them before the sync).
    fn submit_dma(
        &mut self,
        jobs: Vec<tensor::Job>,
        desc: crate::graph::OpDesc,
        units: usize,
    ) -> Result<(), TensorError> {
        self.unbarriered = true;
        let r = self.submit_jobs_on(jobs, desc, units, RESET_BUDGET);
        self.unbarriered = false;
        r?;
        self.sync()
    }

    /// A download by the card: each unit moves its share of `t`'s tiles' datums
    /// to host memory. `None` if there is no host memory (or a capture is on).
    /// The caller has synced.
    fn dma_download(&mut self, t: &DramTensor) -> Result<Option<Vec<f32>>, TensorError> {
        t.expect_fp32_slots("read as 32-bit datums")?;
        if self.capture.is_some()
            || self.staging().is_none()
            || t.placement.layout() != tensor::Layout::Interleaved
        {
            return Ok(None);
        }
        let [rt, ct] = t.grid();
        let tiles = rt * ct;
        let mut out = huge_zeroed(t.rows * t.cols);
        let stride = tensor::row_major_stride(t.cols);
        // Rows that fill at most a quarter of their tile rows come back untilized by
        // the card whatever the setting: the tiles would carry four times the data
        // or more across PCIe (a `[1, 49152]` row of logits: 6.3 MB of tiles for its
        // 192 KiB, about 1 ms on card 1), against ~2.6 us of mover time a tile spread
        // over the units.
        let mostly_padding = 4 * t.rows <= 32 * rt;
        if (self.tilize == Tilize::Card || mostly_padding) && t.rows * stride <= HOST_DMA_STAGING {
            // The card untilizes; the rows come back as they are. A unit for every 96
            // tiles: each unit is a list and a drain for the host, so past that more of
            // them cost more than their untilizing saves (the `[1, 49152]` logits on card
            // 1: 0.95 ms on 120 units, 0.46 on 16, 0.55 on 8).
            let base = self.staging().expect("checked above").noc_address();
            let units = self.spread_for(tiles).min(tiles.div_ceil(96));
            let jobs =
                tensor::row_major_dma_jobs(t.tensor_ref(), [t.rows, t.cols], false, base, units);
            // Into host memory, which is no tensor: `t` is only read.
            self.submit_dma(jobs, crate::graph::OpDesc::new("download", [t], []), units)?;
            let host = self.staging().expect("checked above");
            // SAFETY: `out` is `rows * cols` plain f32s, whose bytes any
            // pattern is.
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4)
            };
            host.with_bytes(&mut |buf| copy_rows(buf, t.rows, stride, bytes, t.cols * 4));
            return Ok(Some(out));
        }
        let per = HOST_DMA_STAGING / tt_isa::dm::TILE_SLOT as usize;
        for first in (0..tiles).step_by(per) {
            let n = (tiles - first).min(per);
            let base = self.staging().expect("checked above").noc_address();
            let units = self.spread_for(n);
            let jobs = tensor::host_dma_jobs(t.tensor_ref(), first..first + n, false, base, units);
            // Into host memory, which is no tensor: `t` is only read.
            self.submit_dma(jobs, crate::graph::OpDesc::new("download", [t], []), units)?;
            let host = self.staging().expect("checked above");
            // Detilized straight out of the pinned memory the card wrote.
            host.with_bytes(&mut |buf| {
                crate::matmul::detilize_from(
                    buf,
                    tt_isa::dm::TILE_SLOT as usize,
                    tt_isa::dm::TILE_DATA as usize,
                    t.rows,
                    t.cols,
                    first..first + n,
                    &mut out,
                )
            });
        }
        Ok(Some(out))
    }

    /// The tiles of each of `groups` as they lie in GDDR, their whole slots one after another
    /// ([`tensor::host_slot_jobs`]): what [`Session::slots_from_host`] puts back bit for bit, padding
    /// included, whatever the storage. By the card's DMA alone: refused where there is none.
    pub fn slots_to_host(
        &mut self,
        groups: &[Vec<tensor::Placement>],
    ) -> Result<Vec<Vec<u8>>, TensorError> {
        self.may_move_slots()?;
        let (trips, sizes) = slot_trips(groups, HOST_SLOTS_TRIP);
        let mut out: Vec<Vec<u8>> = sizes
            .into_iter()
            .map(|n| {
                let v = vec![0u8; n];
                advise_huge(&v);
                v
            })
            .collect();
        for trip in trips {
            let start = self.staging_region_aligned(trip.bytes)?;
            let base = self.staging().expect("checked above").noc_address() + start as u64;
            let units = self.spread_for(trip.slots.len());
            let jobs = tensor::host_slot_jobs(&trip.slots, false, base, units);
            let from = trip.of.iter().map(|&(g, i)| &groups[g][i]);
            // Into host memory, which is no tensor: the slots are only read.
            let desc = crate::graph::OpDesc::placed("slots to host", from, []);
            self.submit_dma(jobs, desc, units)?;
            let host = self.staging().expect("checked above");
            host.with_bytes(&mut |buf| {
                let mut at = start;
                for &(g, from, to) in &trip.spans {
                    let n = to - from;
                    copy_rows(&buf[at..at + n], n / 64, 64, &mut out[g][from..to], 64);
                    at += n;
                }
            });
        }
        Ok(out)
    }

    /// What [`Session::slots_to_host`] brought of tiles of the same sizes, into those of each of `groups`:
    /// queued, as an upload is.
    pub fn slots_from_host(
        &mut self,
        groups: &[Vec<tensor::Placement>],
        from: &[&[u8]],
    ) -> Result<(), TensorError> {
        self.may_move_slots()?;
        let (trips, sizes) = slot_trips(groups, HOST_SLOTS_TRIP);
        let given: Vec<usize> = from.iter().map(|b| b.len()).collect();
        if sizes != given {
            return Err(TensorError::Shape(format!(
                "tiles from the host: {given:?} bytes for slots of {sizes:?}"
            )));
        }
        for trip in trips {
            let start = self.staging_region_aligned(trip.bytes)?;
            let host = self.staging().expect("checked above");
            host.with_bytes(&mut |buf| {
                let mut at = start;
                for &(g, first, last) in &trip.spans {
                    let n = last - first;
                    copy_rows(&from[g][first..last], n / 64, 64, &mut buf[at..at + n], 64);
                    at += n;
                }
            });
            let base = host.noc_address() + start as u64;
            let units = self.spread_for(trip.slots.len());
            let jobs = tensor::host_slot_jobs(&trip.slots, true, base, units);
            self.staging_busy = true;
            let to = trip.of.iter().map(|&(g, i)| &groups[g][i]);
            // From host memory, which is no tensor: the slots are only written.
            let desc = crate::graph::OpDesc::placed("slots from host", [], to);
            self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        }
        Ok(())
    }

    /// `range`'s bytes through the BAR, once everything queued is done.
    #[doc(hidden)]
    pub fn probe_dram(&mut self, range: tt_isa::dram::DramRange) -> Result<Vec<u8>, TensorError> {
        self.sync()?;
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        let mut bytes = vec![0; range.len() as usize];
        dev.dram_read(&d.w4, range, &mut bytes)?;
        Ok(bytes)
    }

    fn may_move_slots(&mut self) -> Result<(), TensorError> {
        self.refuse_while_capturing("tiles moved to or from the host")?;
        match self.staging() {
            Some(_) => Ok(()),
            None => Err(TensorError::Shape(
                "tiles moved to or from the host: no memory of its own for the card's DMA".into(),
            )),
        }
    }

    /// Every datum of every tile of `t`, padding included, row-major
    /// `[32 * rt, 32 * ct]` (`DramTensor::download_padded`).
    pub fn download_padded(&mut self, t: &DramTensor) -> Result<Vec<f32>, TensorError> {
        self.refuse_while_capturing("download")?;
        self.sync()?;
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        t.download_padded(dev, &d.w4)
    }

    /// Give a tensor's slots back.
    pub fn free(&mut self, t: DramTensor) -> Result<(), TensorError> {
        self.free_placement(t.placement)
    }

    fn free_placement(&mut self, p: tensor::Placement) -> Result<(), TensorError> {
        if !p.owned() {
            return Ok(());
        }
        while let Some(i) = self.twins.iter().position(|(q, _)| *q == p) {
            let (_, twin) = self.twins.swap_remove(i);
            self.constant_twins
                .retain(|(_, c)| c.placement != twin.placement);
            self.free_placement(twin.placement)?;
        }
        while let Some(i) = self.stale_twins.iter().position(|(q, _)| q.placement == p) {
            let (_, twin) = self.stale_twins.swap_remove(i);
            self.free_placement(twin.placement)?;
        }
        while let Some(i) = self
            .volatile_twins
            .iter()
            .position(|(q, _)| q.placement == p)
        {
            let (_, twin) = self.volatile_twins.swap_remove(i);
            self.free_placement(twin.placement)?;
        }
        if self.left_in_scratch.remove(&p.serial()) {
            // The last of them: what waited for it. An open capture that shares waits for its own end.
            if !self.lent {
                self.free_scratch_due();
            }
            return Ok(());
        }
        // A trace's: its replays read or write it (`crate::trace`). One the capture made itself
        // (not an upload) it may take again, where the capture reuses: every op after its last
        // reader runs after that reader's barrier (`Session::set_capture_reuse`).
        if let Some(c) = self.capture.as_mut() {
            if c.reuse && self.dram.as_mut().is_some_and(|d| d.alloc.give_to_pool(&p)) {
                c.pooled.push(p);
            } else {
                c.freed.push(p);
            }
            return Ok(());
        }
        if let Some(t) = self.traces.values_mut().find(|t| t.holds(&p)) {
            t.freed.push(p);
            return Ok(());
        }
        // A queued list may still read it, and the next allocation must not
        // hand its slots to an upload that would land first.
        if self.units.iter().any(|u| !u.queued.is_empty()) {
            self.pending_bytes += p.channel_bytes();
            self.pending_frees.push(p);
            // More waiting to be freed than is free: wait for the queue and take it back, rather
            // than let a long chain of queued ops run GDDR out (an eager 32K prefill's 255
            // chunks, each a new copy of the cache, filled 31 GB; `docs/learnings/performance-log.md`).
            if self.pending_bytes > self.dram_state()?.alloc.free_bytes() {
                self.sync()?;
            }
            return Ok(());
        }
        self.dram_state()?.alloc.free(&p);
        Ok(())
    }

    /// Queue ops on the movers and wait only at a sync point (the default),
    /// or run each op to completion. Syncs first.
    pub fn set_batching(&mut self, on: bool) -> Result<(), TensorError> {
        if self.capture.is_some() && !on {
            return Err(TraceError::Capturing.into());
        }
        self.sync()?;
        self.batching = on;
        Ok(())
    }

    /// Wait for everything queued on every unit, close its kernels, give back
    /// what was freed meanwhile, and report the first failure -- naming the op
    /// whose list failed -- after recovering every unit (a unit waiting at a
    /// barrier for the one that failed is stopped too).
    pub fn sync(&mut self) -> Result<(), TensorError> {
        self.refuse_if_broken()?;
        let mut first: Option<TensorError> = None;
        for u in 0..self.units.len() {
            if let Err(e) = self.drain_unit(u) {
                // The others wait behind it, or are reset below all the same: waiting out each
                // one's deadline in turn reported a withheld mesh gather after 84 s on 120 units
                // (run `1795983709`).
                if self.units[u].recovered {
                    let t = self.units[u].tile;
                    self.broken = Some(format!(
                        "tile ({}, {}) did not recover from an earlier failed op: its first work \
                         since failed too ({e}). The session refuses further work; reset the card \
                         (`cargo xtask card-reset`) and open a new one",
                        t.x(),
                        t.y()
                    ));
                }
                first.get_or_insert(e);
                break;
            }
        }
        if let Some(e) = first {
            if std::env::var("TT_STALL_DUMP").is_ok_and(|v| v == "1") {
                self.dump_units();
            }
            for u in 0..self.units.len() {
                let had_kernels = self.units[u].queued.iter().any(|q| q.roles);
                // A unit with work queued was stopped mid-op: it must show it recovered.
                if !self.units[u].queued.is_empty() {
                    self.units[u].recovered = true;
                }
                self.units[u].queued.clear();
                self.recover(&[(u, had_kernels)]);
            }
            self.lost = Some((self.epoch, e.to_string()));
            self.restart_barriers();
            let _ = self.reset_barrier_words();
            self.apply_pending_frees();
            self.staging_at = 0;
            self.staging_busy = false;
            if let Some(why) = &self.broken {
                return Err(TensorError::Shape(why.clone()));
            }
            return Err(e);
        }
        self.apply_pending_frees();
        // Nothing queued reads host memory any more.
        self.staging_at = 0;
        self.staging_busy = false;
        // Every list has run, so every barrier's units have arrived: no tile
        // has anything to catch up on.
        let target = self.barriers;
        for unit in &mut self.units {
            unit.barrier_seen = target;
        }
        Ok(())
    }

    /// A wait-only `BARRIER` for `target` (`dm::op::BARRIER` word 4 = 1).
    fn barrier_wait(&self, target: u32) -> [u32; 8] {
        let c = self.units[0].tile;
        [
            tt_isa::dm::op::BARRIER,
            target,
            c.x() as u32,
            c.y() as u32,
            1,
            0,
            self.releasing() as u32,
            0,
        ]
    }

    /// Each unit's `dm::BARRIER_RELEASE` (the last target unit 0 released to it) and the
    /// arrivals counted so far, after a sync: for gates ([`Session::set_barrier_release`]).
    #[doc(hidden)]
    pub fn barrier_release_words(&mut self) -> Result<(Vec<u32>, u32), TensorError> {
        self.sync()?;
        let Session { dev, units, .. } = self;
        let Some(w) = units
            .first()
            .and_then(|u| u.resident.as_ref())
            .map(|r| r.window())
        else {
            return Ok((Vec::new(), self.barriers));
        };
        let words = units
            .iter()
            .map(|u| dev.read32(w, u.tile, tt_isa::dm::BARRIER_RELEASE))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((words, self.barriers))
    }

    /// A gate's negative control: unit 0 releases nothing from here on (no rectangles) and
    /// every other unit's release word is far past any target, so released barriers no longer
    /// order anything. After a sync; the session is not fit for anything else after.
    #[doc(hidden)]
    pub fn break_barrier_release(&mut self) -> Result<(), TensorError> {
        self.sync()?;
        let Session { dev, units, .. } = self;
        let Some(w) = units
            .first()
            .and_then(|u| u.resident.as_ref())
            .map(|r| r.window())
        else {
            return Ok(());
        };
        dev.write32(w, units[0].tile, tt_isa::dm::BARRIER_RECTS, 0)?;
        for u in &units[1..] {
            dev.write32(w, u.tile, tt_isa::dm::BARRIER_RELEASE, 0x4000_0000)?;
        }
        Ok(())
    }

    /// Whether barriers wait for unit 0's release ([`Session::set_barrier_release`]).
    fn releasing(&self) -> bool {
        self.barrier_release && self.release_rects.is_some()
    }

    /// Drop the barriers a capture's data does not need from its streams as it ends (on by
    /// default; `TT_BARRIER_PRUNE=0` turns it off; `docs/guide/traced-execution.md`): a
    /// barrier after which no unit of the next op depends on another unit's op since the last
    /// barrier kept ([`crate::barriers`]). The ops between two kept barriers become one op of the
    /// trace, labelled with all their labels, and every unit that ran any of them arrives once, at
    /// the run's end. The capture's own run keeps every barrier.
    pub fn set_barrier_prune(&mut self, on: bool) {
        self.barrier_prune = on;
    }

    /// In a capture, an element-wise op whose first operand the op before it made, over the
    /// same tiles in runs on fewer units (RMSNorm's division, at least two tiles a unit), takes
    /// that op's units, so each unit reads the tiles it wrote and the barrier between them is
    /// unneeded ([`Session::set_barrier_prune`]). Placement only. Off by default
    /// (`TT_FOLLOW_RUNS=1` turns it on): on the 1.7B it prunes 49 more barriers a step, and the
    /// scale on half the units costs what they saved (11.59 / 12.17 / 12.95 -> 11.63 / 12.11 /
    /// 12.93 ms, card 0, `1793040730`).
    pub fn set_follow_runs(&mut self, on: bool) {
        self.follow_runs = on;
    }

    /// The units an element-wise op over `a` (its spread `units`) runs on: see
    /// [`Session::set_follow_runs`].
    fn follow_runs(&self, a: &DramTensor, units: usize) -> usize {
        match &self.last_runs {
            Some((p, tiles, u))
                if self.follow_runs
                    && self.capture.is_some()
                    && a.placement.same_serial(p)
                    && tiles_of(a) == *tiles
                    && *u < units =>
            {
                *u
            }
            _ => units,
        }
    }

    /// What the last capture's barrier pruning did: `None` where it pruned nothing (off, nothing
    /// unneeded, one unit), `Err` where a check refused it (the trace then keeps every barrier).
    #[doc(hidden)]
    pub fn last_barrier_prune(&self) -> Option<Result<crate::barriers::Pruned, String>> {
        self.last_prune.clone()
    }

    /// Wait at a barrier for unit 0's release rather than by polling its counter (on by
    /// default; `dm::op::BARRIER` word 6): unit 0 waits on the counter in its own L1, then
    /// multicasts each target it arrives at to every other unit's `dm::BARRIER_RELEASE`, and each
    /// waits on its own, with no NoC traffic while it waits. Unit 0 then arrives at every barrier.
    /// Off, every unit polls unit 0's counter over the NoC, as tt-metal never does (it was 2.4 us
    /// a barrier idle, 6-10 under the weight stream). Syncs first; traces captured before are
    /// stale, as after a mover restart. Turned on, every unit's release word starts at the count
    /// every unit has passed.
    pub fn set_barrier_release(&mut self, on: bool) -> Result<(), TensorError> {
        if on == self.barrier_release {
            return Ok(());
        }
        if self.capture.is_some() {
            return Err(TraceError::Capturing.into());
        }
        self.sync()?;
        self.barrier_release = on;
        self.epoch += 1;
        if self.releasing() {
            let count = self.barriers;
            let Session { dev, units, .. } = self;
            if let Some(w) = units
                .first()
                .and_then(|u| u.resident.as_ref())
                .map(|r| r.window())
            {
                for unit in units.iter() {
                    dev.write32(w, unit.tile, tt_isa::dm::BARRIER_RELEASE, count)?;
                }
            }
        }
        Ok(())
    }

    /// Split each barrier on every unit's B mover (`tt_isa::dm::SPLIT_BARRIERS`; on by default,
    /// `docs/learnings/streaming-dataflow-architecture.md`; off only for gates): B arrives at
    /// once and waits only before the first later entry that is not its own control
    /// (`tt_isa::dm::split_early`), so the next op's start runs under the release, and unit 0 checks
    /// its counter between those entries. The same lists and traces, run bit for bit as without it
    /// (`step315_split_barrier`). Syncs first; traces captured before stay valid.
    #[doc(hidden)]
    pub fn set_split_barriers(&mut self, on: bool) -> Result<(), TensorError> {
        if self.capture.is_some() {
            return Err(TraceError::Capturing.into());
        }
        self.sync()?;
        self.split_barriers = on;
        let Session { dev, units, .. } = self;
        for unit in units.iter() {
            if let (Some(b), Some(r)) = (unit.mover.as_ref(), unit.resident.as_ref()) {
                b.set_split_barriers(dev, r.window(), on)?;
            }
        }
        Ok(())
    }

    /// Every running unit's count of entries its B mover ran under a split barrier
    /// (`tt_isa::dm::SPLIT_EARLY`, wrapping, since the mover started), `None` for a unit not
    /// running; syncs first. For gates.
    #[doc(hidden)]
    pub fn split_early_counts(&mut self) -> Result<Vec<Option<u32>>, TensorError> {
        self.sync()?;
        let Session { dev, units, .. } = self;
        units
            .iter()
            .map(|unit| match (unit.mover.as_ref(), unit.resident.as_ref()) {
                (Some(b), Some(r)) => Ok(Some(b.split_early(dev, r.window())?)),
                _ => Ok(None),
            })
            .collect()
    }

    /// The barrier counter and the session's count start again at zero, and no
    /// tile has a target to wait for: on a recovery, with nothing queued.
    /// Unit 0's barrier counter and every unit's release word to zero, and unit 0's release
    /// rectangles written (`dm::BARRIER_RECTS`): with nothing queued anywhere.
    fn reset_barrier_words(&mut self) -> Result<(), TensorError> {
        let Session {
            dev,
            units,
            release_rects,
            ..
        } = self;
        let tiles: Vec<_> = units.iter().map(|u| u.tile).collect();
        let Some(w) = units
            .first()
            .and_then(|u| u.resident.as_ref())
            .map(|r| r.window())
        else {
            return Ok(());
        };
        write_barrier_words(dev, w, &tiles, release_rects.as_deref())
    }

    fn restart_barriers(&mut self) {
        self.barriers = 0;
        for unit in &mut self.units {
            unit.barrier_seen = 0;
        }
    }

    /// Order unit `u` after every barrier it sat out, before its next list: one
    /// wait-only `BARRIER` for the latest target (`dm::op::BARRIER`), which the
    /// units that ran those ops reach only once their writes have landed. A unit
    /// that has passed the latest barrier, or a session of one unit, needs none.
    ///
    /// This is what lets an op's barrier involve only the units it ran on: a tile
    /// an op does not use enqueues nothing for it, where it used to enqueue a
    /// barrier list of its own (one PCIe enqueue a tile an op: a 2-tile op on 120
    /// tiles was 118 of them, and the all-tiles transformer 355,000 a step).
    fn catch_up(&mut self, u: usize) -> Result<(), TensorError> {
        let target = self.barriers;
        self.catch_up_to(u, target)
    }

    /// [`Session::catch_up`] to `target`: the latest barrier before the op being
    /// queued, which its own barrier may already have moved past.
    fn catch_up_to(&mut self, u: usize, target: u32) -> Result<(), TensorError> {
        if self.units.len() < 2 || self.units[u].barrier_seen == target {
            return Ok(());
        }
        // Inside a capture this is the capture's own run catching up: the trace's
        // stream holds its own wait (`enqueue_work_inner`).
        self.ensure_unit(u)?;
        let entry = self.barrier_wait(target);
        let Session { dev, units, .. } = self;
        let unit = &mut units[u];
        let (r, m) = (
            unit.resident.as_ref().unwrap(),
            unit.mover.as_mut().unwrap(),
        );
        let number = m.enqueue(dev, r.window(), &[entry])?;
        unit.queued.push_back(QueuedList {
            roles: false,
            number,
            kernels: false,
            what: "barrier catch-up",
        });
        unit.lists += 1;
        unit.barrier_seen = target;
        Ok(())
    }

    fn apply_pending_frees(&mut self) {
        let frees = std::mem::take(&mut self.pending_frees);
        self.pending_bytes = 0;
        if let Ok(d) = self.dram_state() {
            for p in &frees {
                d.alloc.free(p);
            }
        }
    }

    /// Every unit's movers, credit words and NoC interfaces, a line a tile on stderr, before the
    /// recovery resets them (`TT_STALL_DUMP=1`): which tile a hang began at, where the time-out
    /// names only the one the host waited on. An interface's counters are
    /// `WormholeB0/NoC/Counters.md`'s: a request `STARTED` and not `SENT`, or sent and not
    /// acknowledged, is one the network holds. Reads only; silicon's alone (ttsim has no counters).
    fn dump_units(&mut self) {
        use tt_isa::dm::{self, Mover};
        use tt_isa::noc::niu::{initiator, NOC0_BASE, NOC1_BASE};
        if self.dev.transport().is_simulated() {
            return;
        }
        let Session { dev, units, .. } = self;
        for unit in units.iter() {
            let Some(r) = unit.resident.as_ref() else {
                continue;
            };
            let mut read = |at: u64| dev.read32(r.window(), unit.tile, at).unwrap_or(u32::MAX);
            let mut words = |from: u64, step: u64, n: u64| -> String {
                let all: Vec<_> = (0..n)
                    .map(|i| format!("{:x}", read(from + i * step)))
                    .collect();
                all.join(" ")
            };
            let mover = |m: Mover, words: &mut dyn FnMut(u64, u64, u64) -> String| {
                [dm::SEQ, dm::DONE, dm::ERROR, dm::OP, dm::TRACE_PROGRESS]
                    .map(|o| words(m.at(o), 4, 1))
                    .join(" ")
            };
            let (b, nc) = (mover(Mover::B, &mut words), mover(Mover::NC, &mut words));
            let flow = words(tt_isa::dataflow::INPUT, 4, 15);
            let acks = words(dm::ACK_WAIT, 4, 2);
            let credits = words(dm::CREDITS, 16, u64::from(dm::CREDIT_WORDS));
            let barrier = [dm::BARRIER_COUNTER, dm::BARRIER_RELEASE].map(|a| words(a, 4, 1));
            let mut niu = |base: u64| {
                format!(
                    "cmd [{}] first [{}] ids [{}] sent [{}] served [{}]",
                    words(base + initiator::CMD_CTRL, initiator::STRIDE, 4),
                    // The first initiator's request: its addresses, tag, control and length.
                    words(base + initiator::TARG_ADDR_LO, 4, 9),
                    words(base + 0x240, 4, 16),
                    words(base + 0x200, 4, 16),
                    words(base + 0x2c0, 4, 14),
                )
            };
            let (noc0, noc1) = (niu(NOC0_BASE), niu(NOC1_BASE));
            eprintln!(
                "UNIT ({}, {}): B [seq done error op progress] {b}; NC {nc}; dataflow {flow}; \
                 ack wait [before expected] {acks}; credits {credits}; barrier [counter release] {}; \
                 NOC0 {noc0}; NOC1 {noc1}",
                unit.tile.x(),
                unit.tile.y(),
                barrier.join(" "),
            );
        }
    }

    /// Wait for unit `u`'s queue to drain, closing each list's kernels in
    /// order, and unpin its programs.
    fn drain_unit(&mut self, u: usize) -> Result<(), TensorError> {
        if self.units[u].queued.is_empty() {
            return Ok(());
        }
        self.drains += 1;
        let Session { dev, units, .. } = self;
        // The units this one may wait for at a barrier: those with lists queued. One whose queue
        // stopped on a refusal never arrives ([`DataMover::drain_watching`]).
        let (before, rest) = units.split_at_mut(u);
        let (unit, after) = rest.split_first_mut().expect("unit u");
        let peers: Vec<_> = before
            .iter()
            .chain(after.iter())
            .filter(|p| !p.queued.is_empty())
            .filter_map(|p| {
                Some((
                    p.resident.as_ref()?,
                    p.tile,
                    p.mover.as_ref()?.queue_error_at(),
                ))
            })
            .collect();
        let (Some(r), Some(m)) = (unit.resident.as_mut(), unit.mover.as_mut()) else {
            unit.queued.clear();
            return Ok(());
        };
        let mut peer_refused = |dev: &mut tt_device::Device<T>| {
            peers.iter().any(|(r, tile, at)| {
                dev.read32(r.window(), *tile, *at)
                    .is_ok_and(|e| e != tt_isa::dm::error::NONE)
            })
        };
        let result = m.drain_watching(dev, r.window(), &mut peer_refused);
        let peer = matches!(result, Err(crate::dm::DmError::PeerRefused { .. }));
        let ok = result.is_ok();
        while let Some(q) = unit.queued.front() {
            if q.kernels {
                let _ = r.reserved_done(dev, ok);
            }
            if ok {
                unit.queued.pop_front();
            } else {
                break;
            }
        }
        if ok {
            unit.recovered = false;
            unit.programs.unpin_all();
            self.drain(u)?;
            return Ok(());
        }
        // The refusal is the other unit's: report it (its queue has stopped, so at once), once
        // every unit still at work has finished or stopped (the reset after a sync's failure
        // would otherwise catch a unit's roles mid-kernel, which ttsim cannot recover).
        if peer {
            self.settle_after_refusal();
            for v in (0..self.units.len()).filter(|&v| v != u) {
                self.refused_unit(v)?;
            }
        }
        let unit = &mut self.units[u];
        let (Some(r), Some(_)) = (unit.resident.as_ref(), unit.mover.as_ref()) else {
            unreachable!("a unit with a mover above")
        };
        let dev = &mut self.dev;
        // The list the mover names, where it is one still queued: those before it finished, and only
        // the first unfinished one is at the front of a queue that stopped otherwise.
        let named = match &result {
            Err(crate::dm::DmError::Queued { list, .. }) => {
                unit.queued.iter().find(|q| q.number == *list)
            }
            _ => None,
        };
        let failed = named.or(unit.queued.front());
        let (what, number) = failed.map_or(("", 0), |q| (q.what, q.number));
        let operation = dev
            .read32(
                r.window(),
                unit.tile,
                tt_isa::dm::MAILBOX_BASE + tt_isa::mailbox::offset::RESULT,
            )
            .unwrap_or(0);
        Err(TensorError::Shape(format!(
            "queued list {number}, `{what}`, on tile ({}, {}) failed at op {operation:#x}: {}",
            unit.tile.x(),
            unit.tile.y(),
            result.err().map_or_else(String::new, |e| e.to_string())
        )))
    }

    /// After a unit's refusal ([`DataMover::drain_watching`]): wait while any other unit still
    /// moves -- its queue, its replay's chunks, or its pair's dataflow words (credits, the roles'
    /// progress), which move inside one long list -- [`crate::dm::PEER_WATCH`] (on ttsim
    /// [`SETTLE_CYCLES`]) at a time, for all of them at once, so each has finished, refused, or
    /// stopped at the barrier the refusing unit never reaches. Bounded by the movers' deadline
    /// (ttsim: their cycle budget).
    fn settle_after_refusal(&mut self) {
        use crate::dm::PEER_WATCH;
        use tt_device::core_control::CYCLES_PER_POLL;
        let simulated = self.dev.transport().is_simulated();
        let Session { dev, units, .. } = self;
        let deadline = units
            .iter()
            .filter_map(|u| u.mover.as_ref().map(|m| m.deadline))
            .max()
            .unwrap_or_default();
        let progress = |dev: &mut Device<T>, u: &mut Unit| -> Option<Vec<u32>> {
            if u.queued.is_empty() {
                return None;
            }
            let (Some(r), Some(m)) = (u.resident.as_ref(), u.mover.as_mut()) else {
                return None;
            };
            let (done, chunks) = m.progress(dev, r.window()).ok().flatten()?;
            let mut words = vec![done, chunks];
            let mut at = tt_isa::dataflow::INPUT;
            while at < tt_isa::dataflow::END {
                words.push(dev.read32(r.window(), u.tile, at).ok()?);
                at += 4;
            }
            Some(words)
        };
        let mut moving: Vec<(usize, Vec<u32>)> = (0..units.len())
            .filter_map(|v| Some((v, progress(dev, &mut units[v])?)))
            .collect();
        let (started, mut ticks) = (std::time::Instant::now(), 0u64);
        while !moving.is_empty() {
            let (since, from) = (std::time::Instant::now(), ticks);
            while match simulated {
                true => ticks < from + SETTLE_CYCLES,
                false => since.elapsed() < PEER_WATCH,
            } {
                if simulated {
                    dev.tick(CYCLES_PER_POLL);
                    ticks += CYCLES_PER_POLL as u64;
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            moving.retain_mut(|(v, last)| match progress(dev, &mut units[*v]) {
                Some(now) if now != *last => {
                    *last = now;
                    true
                }
                _ => false,
            });
            if match simulated {
                true => ticks > 50_000_000,
                false => started.elapsed() > deadline,
            } {
                break;
            }
        }
    }

    /// Unit `v`'s queued error, as [`Session::drain_unit`] reports it, if its queue has stopped on
    /// a refusal; `Ok` otherwise (nothing is waited for).
    fn refused_unit(&mut self, v: usize) -> Result<(), TensorError> {
        let unit = &self.units[v];
        let (Some(r), Some(m)) = (unit.resident.as_ref(), unit.mover.as_ref()) else {
            return Ok(());
        };
        if unit.queued.is_empty() {
            return Ok(());
        }
        let error = self
            .dev
            .read32(r.window(), unit.tile, m.queue_error_at())
            .unwrap_or(tt_isa::dm::error::NONE);
        match error {
            tt_isa::dm::error::NONE => Ok(()),
            _ => self.drain_unit(v),
        }
    }

    /// Start unit `u`'s roles and mover if they are not running.
    fn ensure_unit(&mut self, u: usize) -> Result<(), TensorError> {
        self.refuse_if_broken()?;
        if self.units[u].resident.is_none() {
            self.prepare_unit(u)?;
        }
        let trace_word = self.trace_word();
        // A unit that starts during a profile samples NC's counters as the others do: without the
        // table its pairs would go unsampled, and the counts would be the first units' alone.
        let counters = self
            .profiler
            .as_ref()
            .filter(|p| p.options.logs_nc())
            .and_then(|p| Some((p.options.counters?, p.counter_generation)));
        let Session {
            dev,
            units,
            dram,
            profiling,
            barriers,
            epoch,
            release_rects,
            l1_writes,
            mover_arena,
            column_weights,
            split_barriers,
            ..
        } = self;
        let idle = units.iter().all(|u| u.queued.is_empty());
        // The units' tiles, for unit 0's barrier words below: only when its mover starts.
        let tiles: Vec<_> = match u == 0 && units[0].mover.is_none() {
            true => units.iter().map(|u| u.tile).collect(),
            false => Vec::new(),
        };
        let unit = &mut units[u];
        let r = unit.resident.as_ref().expect("prepared above");
        let d = dram
            .as_ref()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        if unit.mover.is_none() {
            // The barrier counter starts again below, and nothing the mover
            // was running survives: traces captured before are stale.
            *epoch += 1;
            // NC may still be waiting on B's packet: it stops, and starts
            // again with B below.
            if let Some(nc) = unit.nc.take() {
                nc.stop(dev, r.window())?;
            }
            unit.mover = Some(DataMover::start(
                dev,
                r.window(),
                unit.tile,
                &d.dram,
                d.image,
            )?);
            // NC, the fixed writer every compute region needs, starts with B,
            // so the first region after a restart does not load its image.
            let nc = DataMover::start_on(
                dev,
                r.window(),
                unit.tile,
                &d.dram,
                tt_isa::dm::Mover::NC,
                d.nc_image,
            )?;
            nc.set_write_noc(dev, r.window(), crate::dm::WriteNoc::Noc1)?;
            let mut nc = nc;
            nc.set_l1_writes(l1_writes.clone())?;
            nc.set_arena(*mover_arena)?;
            if let Some(b) = unit.mover.as_mut() {
                b.set_l1_writes(l1_writes.clone())?;
                b.set_arena(*mover_arena)?;
                if let Some(cap) = prefetch_cap(*column_weights) {
                    b.set_prefetch_cap(dev, r.window(), cap)?;
                }
                b.set_split_barriers(dev, r.window(), *split_barriers)?;
                // The `profile` image compiles split barriers out: there every barrier waits whole,
                // so a profile's barrier and control are ~2 ms a step above the bench's.
            }
            unit.nc = Some(nc);
            // The op-level credit words start at zero, as every op that counts in one leaves it
            // (`tt_isa::dm::CREDITS`): L1 keeps what an earlier session or a failed op left.
            for i in 0..tt_isa::dm::CREDIT_WORDS {
                dev.write32(r.window(), unit.tile, tt_isa::dm::credit_word(i) as u64, 0)?;
            }
            if profiling.is_some() {
                clear_nc_log(dev, r.window(), unit.tile)?;
                if let Some((table, generation)) = &counters {
                    write_counter_table(dev, r.window(), unit.tile, table, *generation)?;
                }
                dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE, trace_word)?;
                dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE_WINDOW, 0)?;
            }
            // Unit 0's tile holds the barrier counter, and L1 keeps whatever
            // an earlier session left there: a count already past every
            // target lets each barrier through at once, and multi-unit ops
            // overlap (silicon: a batched four-tile MNIST diverged). The count
            // and the session's barrier number start again together, with
            // nothing queued anywhere that still waits on the old count.
            if u == 0 {
                debug_assert!(idle, "the coordinator restarted under queued barriers");
                let w = r.window();
                write_barrier_words(dev, w, &tiles, release_rects.as_deref())?;
                *barriers = 0;
                // Every tile's last target was on the old count; with nothing
                // queued, none of them has anything to wait for.
                for unit in units.iter_mut() {
                    unit.barrier_seen = 0;
                }
            }
        }
        Ok(())
    }

    /// The unit an op's jobs are dealt from (`docs/guide/traced-execution.md`): its queue `q` runs on
    /// unit `first + q`. Unit 0 everywhere but in a capture with [`Session::set_spread_capture`] on.
    /// Unit 0 runs a part of every op dealt from it, so it holds every distinct program of a trace
    /// (the program meter: Qwen4's QSA traces were refused there for room).
    ///
    /// Ops kept at unit 0: linked ops and products (their entries name their partners' tiles, or
    /// the next product's weights stream past their units), attention, the mesh's
    /// ([`Session::submit_jobs_on_first`]), and those spanning the units. Each such op seeds a
    /// segment: the ops after it, up to the next, start at one unit, a hash of it, below the units
    /// it ran on (the last product's, past which the next one's weights stream). A segment's ops
    /// so share their units, as dealt from unit 0 they did (a barrier between them is pruned where
    /// each unit reads what it wrote); every repeat of a layer deals as the last (planned
    /// residency's periods and holders see the same units); and the segments' programs are spread
    /// over the units rather than all on unit 0. Before the capture's first such op, unit 0.
    fn deal_start(
        &mut self,
        jobs: &[tensor::Job],
        desc: &crate::graph::OpDesc,
        units: usize,
    ) -> usize {
        if !self.spread_capture {
            return 0;
        }
        let n = self.units.len();
        let spread = units.clamp(1, n);
        let Some(c) = self.capture.as_ref() else {
            return 0;
        };
        // The units the op's jobs occupy ([`Session::enqueue_work_inner`]'s width).
        let width = spread.min(jobs.len().max(1));
        let name = desc.name;
        let fixed = [
            "matmul",
            "product",
            "attention",
            "mesh",
            "exchange",
            "gather",
            "rows_to_dense",
            "rows_from_dense",
        ]
        .iter()
        .any(|k| name.contains(k))
            || desc.agent.is_some()
            || !desc.parts.is_empty()
            || self.pin_first
            || linked_groups(jobs, spread).is_ok_and(|l| l.is_some());
        if fixed {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            name.hash(&mut h);
            spread.hash(&mut h);
            for job in jobs {
                job.len().hash(&mut h);
            }
            self.deal_seed = Some(h.finish());
            return 0;
        }
        let (Some(seed), w) = (self.deal_seed, c.weight_units) else {
            return 0;
        };
        // Units past the last product's are where the next one's weights stream.
        let room = if w == 0 { n } else { w.min(n) };
        if n < 2 || width >= room {
            return 0;
        }
        (seed % (room - width + 1) as u64) as usize
    }

    /// Queue an op's jobs ([`Session::execute`] with batching): each unit's
    /// share as few lists as fit, then -- with more than one unit -- a barrier
    /// on every unit, since the next op may read what any unit wrote.
    fn enqueue_work(
        &mut self,
        jobs: Vec<tensor::Job>,
        mut desc: crate::graph::OpDesc,
        units: usize,
        budget: u64,
    ) -> Result<(), TensorError> {
        let starts: Option<Vec<usize>> = self
            .capture
            .as_ref()
            .map(|c| c.units.iter().map(|u| u.stream.len()).collect());
        let mut what = "";
        let first = self.deal_start(&jobs, &desc, units);
        let start = self.mark();
        let result = self.enqueue_work_inner(jobs, units, first, budget, &mut what);
        // A linked op's programs, reserved until all its lists were queued (`place_linked`).
        for unit in &mut self.units {
            unit.programs.unreserve_all();
        }
        self.host.ops += 1;
        self.stage(HostStage::Enqueue, start);
        if let (Some(c), Some(starts)) = (self.capture.as_mut(), starts) {
            // Part of an op captured is no op a replay could run.
            if let Err(e) = &result {
                if c.failed.is_none() {
                    c.scattered = matches!(e, TensorError::Trace(TraceError::ProgramsScattered(_)));
                    c.crowded = matches!(e, TensorError::Trace(TraceError::ProgramsCrowded(_)));
                }
                c.failed.get_or_insert_with(|| format!("{what}: {e}"));
            }
            let planned = crate::l1::take_planned();
            let (cost, mut programs) = op_programs_take();
            if self.profiler.is_none() {
                programs = Vec::new();
            }
            c.ops.push(trace::OpRecord {
                what,
                label: self.op_label,
                section: self.op_section,
                sections_crossed: 0,
                entries: c
                    .units
                    .iter()
                    .zip(starts)
                    .map(|(u, s)| s..u.stream.len())
                    .collect(),
                barrier: self.units.len() > 1,
                stamps: [0; crate::profile_mode::DETAILS],
                stamps_over: [0; crate::profile_mode::DETAILS],
                bytes: Default::default(),
                unit_bytes: Vec::new(),
                ahead: std::mem::take(&mut self.prefetch_lists),
                ahead_waits: std::mem::take(&mut self.prefetch_waits),
                l1_top: planned.top,
                l1_need: planned.need,
                shape: std::mem::take(&mut self.pending_shape),
                allocs: std::mem::take(&mut self.pending_allocs),
                writes_unread: Vec::new(),
                products: std::mem::take(&mut desc.products),
                desc: std::sync::Arc::new(desc),
                cost: trace::OpCost {
                    flops: std::mem::take(&mut self.pending_flops),
                    flop_phases: std::mem::take(&mut self.pending_flop_phases),
                    sfpu_flops: std::mem::take(&mut self.pending_sfpu_flops),
                    ..cost
                },
                programs,
                distinct: [0; 2],
                reuse: Default::default(),
                traffic: Default::default(),
                made_by: Vec::new(),
            });
            if c.planned {
                crate::graph::op_queued(c.ops.len());
            }
            // An idle unit's `PREFETCH` list, queued with the product behind a wait for its
            // anchor, moves on to just before the unit's arrival at its anchor product's barrier
            // where that is the entry before the wait ([`early_start`]): a pumped prefetch, read
            // in that product's tail ([`Session::set_idle_ahead_early`]). The wait stays where it
            // was; the list is the anchor product's to hold, and still the product's own
            // (`OpRecord::ahead`, which `move_block` follows).
            if self.read_ahead_early && self.idle_ahead_early {
                let lists = c.ops.last().map_or(Vec::new(), |op| op.ahead.clone());
                let coords: Vec<(u8, u8)> = self
                    .units
                    .iter()
                    .map(|u| (u.tile.x(), u.tile.y()))
                    .collect();
                let wait_only = |e: &[u32; 8]| e[0] == tt_isa::dm::op::BARRIER && e[4] != 0;
                for (u, block) in lists {
                    let stream = &c.units[u].stream;
                    let Some(wait) = block
                        .start
                        .checked_sub(1)
                        .filter(|&w| wait_only(&stream[w]))
                    else {
                        continue;
                    };
                    let to = early_start(c, u, &stream[block.clone()], wait, &coords);
                    if to != wait {
                        c.move_block(u, block, to);
                    }
                }
            }
            // A unit's `BUSY_PREFETCH` list, queued with the product, moves back in its stream
            // to just after the last weight-streaming product, or as far towards its own anchor
            // as the ops between leave its ring alone ([`busy_start`]): a replay reads that `B`
            // under the ops between.
            if let Some((lens, own)) = &self.busy_anchor {
                let coords: Vec<(u8, u8)> = if self.read_ahead_early {
                    self.units
                        .iter()
                        .map(|u| (u.tile.x(), u.tile.y()))
                        .collect()
                } else {
                    Vec::new()
                };
                for (u, block) in std::mem::take(&mut self.busy_moves) {
                    let len = block.len();
                    let mut to = busy_start(c, u, &block, own[u], lens[u]);
                    if self.read_ahead_early {
                        to = early_start(c, u, &c.units[u].stream[block.clone()], to, &coords);
                    }
                    c.move_block(u, block, to);
                    let op = c.ops.last_mut().expect("the op just recorded");
                    op.ahead.push((u, to..to + len));
                }
            }
        }
        result
    }

    /// [`tensor::probe_contiguous_b`]: each unit's weight streams (`GATHER_STREAM`, `B` only) as
    /// plain reads of `entry` bytes from a scratch region of their size, contiguous in channel
    /// `u % 8` (the chip's channels in order), allocated the first time the unit's record is seen
    /// and outside any capture's log and pool (never freed). A read ahead is left as it is.
    fn probe_contiguous_b(
        &mut self,
        queues: &mut [Vec<Step>],
        entry: u32,
    ) -> Result<(), TensorError> {
        let dram = self
            .dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("the contiguous-B probe needs GDDR".into()))?;
        let channels = dram.alloc.channel_count();
        for (u, steps) in queues.iter_mut().enumerate() {
            for step in steps.iter_mut() {
                let Step::List { entries, .. } = step else {
                    continue;
                };
                if !entries.iter().any(|e| e[0] == tt_isa::dm::record::GATHER) {
                    continue;
                }
                let mut out = Vec::with_capacity(entries.len());
                let mut i = 0;
                while i < entries.len() {
                    let head = entries[i];
                    let len = (tt_isa::dm::record::len(head[0])).max(1);
                    let moved = match head[0] == tt_isa::dm::record::GATHER {
                        true => tensor::contiguous_b_bytes(&head)?,
                        false => None,
                    };
                    let Some((bytes, b_at)) = moved else {
                        out.extend_from_slice(&entries[i..i + len]);
                        i += len;
                        continue;
                    };
                    let mut key_head = head;
                    key_head[2] = 0;
                    key_head[3] = 0;
                    let key = (u, key_head, [entries[i + 3], entries[i + 4]]);
                    let region = match dram.contiguous_b.get(&key) {
                        Some(&r) => r,
                        None => {
                            let held = dram.alloc.suspend();
                            let placed = dram.alloc.alloc_on(u % channels, bytes);
                            dram.alloc.resume(held);
                            let (channel, off, _) = placed?
                                .extents()
                                .next()
                                .expect("a placement on one channel");
                            dram.contiguous_b.insert(key, (channel as u32, off));
                            (channel as u32, off)
                        }
                    };
                    out.extend(tensor::contiguous_b_reads(b_at, bytes, region, entry)?);
                    i += len;
                }
                *entries = out;
            }
        }
        Ok(())
    }

    fn enqueue_work_inner(
        &mut self,
        jobs: Vec<tensor::Job>,
        units: usize,
        first: usize,
        budget: u64,
        what: &mut &'static str,
    ) -> Result<(), TensorError> {
        let n = self.units.len();
        // The units the jobs were built for: the first `units` of the session's.
        let spread = units.clamp(1, n);
        // One queue a unit the op can run on, not one a unit of the session: on many
        // tiles the empty ones were most of the host's time laying an op out (a
        // 120-tile session at a spread of 2: 7 us an op against 1.6 on 2 tiles).
        // An op whose units hand each other data by credits (`tile_op::reuse`) is cut into
        // segments at the same chunks on every unit, a hole one placeholder a segment
        // ([`linked_groups`]).
        let mut linked = linked_groups(&jobs, spread)?;
        let lens: Vec<usize> = jobs.iter().map(Vec::len).collect();
        // Queue `q` is unit `q`: the op's queues are units `first..first + width`
        // ([`Session::deal_start`]), the ones before it empty. Dealt from past unit 0, an op of
        // fewer jobs than units spans only its jobs' (each job is still on queue `j % spread`).
        let width = spread.min(jobs.len().max(1));
        let first = if linked.is_some() || first + width > n {
            0
        } else {
            first
        };
        let width = if first > 0 { width } else { spread };
        let mut queues: Vec<Vec<Step>> = vec![Vec::new(); first + width];
        for (j, job) in jobs.into_iter().enumerate() {
            queues[first + j % width].extend(job);
        }
        let dealt = queues.len();
        if self.capture.is_some() {
            self.pending_shape = shape_of(&queues);
            self.pending_allocs = self.dram.as_ref().map_or(0, |d| d.alloc.logged().len());
            self.apply_plan(&mut queues);
            // A planned capture whose plan stopped queues nothing more: what the plan put in L1
            // for the ops before is not in GDDR, where the next ops would read it. It is refused.
            if self
                .capture
                .as_ref()
                .is_some_and(|c| c.planned && c.plan_mismatch.is_some())
            {
                return Ok(());
            }
            // A linked op's groups are cut again from what the plan rewrote, step for step (its
            // lists may have grown); cut from the jobs as queued, they dropped the rewrite.
            if linked.is_some() && self.capture.as_ref().is_some_and(|c| c.applied.is_some()) {
                let mut taken = vec![0; spread];
                let rewritten: Vec<tensor::Job> = lens
                    .iter()
                    .enumerate()
                    .map(|(j, &len)| {
                        let (u, at) = (j % spread, taken[j % spread]);
                        taken[u] += len;
                        queues[u][at..at + len].to_vec()
                    })
                    .collect();
                linked = linked_groups(&rewritten, spread)?;
            }
        }
        // A development probe (`docs/guide/matmul.md`): weight streams read from a
        // contiguous scratch in large entries. Not where units hand data on (their groups are cut).
        if let (Some(entry), None) = (tensor::probing_contiguous_b(), linked.as_ref()) {
            self.probe_contiguous_b(&mut queues, entry)?;
        }
        // The units that arrive at this op's barrier: the ones it runs on, in a capture
        // too, whose trace then records how many arrived (`Capture::barriers`) for its
        // replay to count. Nothing below loops over the session's other units: on many
        // tiles that was a host cost every op paid.
        let capturing = self.capture.is_some();
        let mut arriving: Vec<usize> = (0..queues.len())
            .filter(|&u| !queues[u].is_empty())
            .collect();
        // A released barrier is released by unit 0 once it arrives: it arrives at every one,
        // with a list of its own where the op did not run on it.
        if self.releasing()
            && n > 1
            && !self.unbarriered
            && arriving.first().is_some_and(|&u| u != 0)
        {
            arriving.insert(0, 0);
        }
        // What each unit the op runs on must wait for first: the latest barrier
        // before this op, if it sat out the ops up to it. Taken before this op's
        // barrier is counted, since that target includes the unit's own arrival,
        // which it would wait for in vain. It rides at the front of the unit's first
        // list for the op ([`lead_with`]), not in a list of its own.
        let mut behind: Vec<Option<u32>> = vec![None; queues.len()];
        if n > 1 {
            // Unit 0 holds the barrier counter, which its mover's start resets: started even for
            // an op dealt past it ([`Session::deal_start`]).
            self.ensure_unit(0)?;
            for &u in &arriving {
                self.ensure_unit(u)?;
            }
            for (u, b) in behind.iter_mut().enumerate() {
                if !queues[u].is_empty() && self.units[u].barrier_seen != self.barriers {
                    *b = Some(self.barriers);
                }
            }
        }
        // In a capture, what the trace's stream of each unit the op runs on must wait for: the
        // latest captured barrier, if the unit sat out ops since it last accounted for one. This
        // is the trace's own count, not `behind`: the capture's run may have synced since (the
        // profile mode syncs after every op), which catches every unit up on the card but puts
        // no wait in a replay's stream.
        let trace_behind: Vec<Option<u32>> = match &self.capture {
            Some(c) if n > 1 => (0..queues.len())
                .map(|u| {
                    (!queues[u].is_empty() && c.units[u].barriers_accounted != c.barrier_ops)
                        .then(|| self.barriers.wrapping_sub(c.barriers_base))
                })
                .collect(),
            _ => vec![None; queues.len()],
        };
        let mut trace_behind = trace_behind;
        // In rounds: every unit's first list, then every unit's second, and
        // so on. A unit whose share is more than its ring holds makes the
        // host wait for room; enqueued unit by unit, that wait came before
        // the other units had anything to do, and they ran one after another
        // (a pipelined 1024^3 matmul on 8 tiles: 9 ms in the call, against
        // 0.4).
        let start = self.mark();
        // Every unit's cache has the same bounds (`limit_program_cache`).
        let cache = self.units[0].programs.region().len();
        let is_linked = linked.is_some();
        let mut per_unit: Vec<std::collections::VecDeque<Option<Segment>>> = match linked {
            Some(groups) => groups
                .into_iter()
                .map(|unit| {
                    let mut q = std::collections::VecDeque::new();
                    for group in unit {
                        match group {
                            None => q.push_back(None),
                            Some(steps) => {
                                let segments = streaming_segments(steps, cache)?;
                                if segments.len() != 1 {
                                    return Err(TensorError::Shape(format!(
                                        "a linked op's chunk group made {} segments, not one",
                                        segments.len()
                                    )));
                                }
                                q.extend(segments.into_iter().map(Some));
                            }
                        }
                    }
                    Ok(q)
                })
                .collect::<Result<_, TensorError>>()?,
            // On this thread: scoped threads lost at every size measured, up to 4x, and on a decode
            // step's small uploads cost 0.4 ms an op (`failed-approaches.md`, segment threads).
            None => queues
                .into_iter()
                .map(|steps| match steps.is_empty() {
                    true => Ok(Default::default()),
                    false => streaming_segments(steps, cache)
                        .map(|segs| segs.into_iter().map(Some).collect()),
                })
                .collect::<Result<_, _>>()?,
        };
        self.stage(HostStage::Segments, start);
        if is_linked {
            let start = self.mark();
            self.place_linked(&per_unit)?;
            self.stage(HostStage::Place, start);
        }
        // With more than one unit, a barrier on each unit this op ran on, after
        // its share, since the next op may read what any of them wrote; a unit
        // it did not run on enqueues nothing, and catches up before its next
        // list ([`Session::catch_up`]). It rides at the end of the unit's last
        // list where there is room -- a list of its own was a second enqueue a
        // unit an op, half the host's time on many tiles (checklist 9.17) --
        // except while capturing, whose streams take it as an entry of its own.
        let arrivals = arriving.len() as u32;
        let barrier = (n > 1 && !self.unbarriered && arrivals > 0).then(|| {
            self.barriers = self.barriers.wrapping_add(arrivals);
            let target = self.barriers;
            let c = self.units[0].tile;
            [
                tt_isa::dm::op::BARRIER,
                target,
                c.x() as u32,
                c.y() as u32,
                0,
                0,
                self.releasing() as u32,
                0,
            ]
        });
        let fold = barrier.filter(|_| self.capture.is_none());
        let mut folded = vec![false; dealt];
        // A prefetching product's `PREFETCH` lists (`tile_op::matmul::Plan::push_prefetched_jobs`): in
        // a capture each goes into its unit's stream ahead of the unit's catch-up wait, behind a
        // wait for its anchor -- the last weight-streaming product, or the last the unit took
        // part in ([`PrefetchAnchor`]) -- alone, so the unit reads its `B` while the ops since
        // that product run. The unit ran nothing since it (the session took only such units),
        // so nothing between touches the slots it reads into.
        if capturing && !self.prefetch_anchor.is_empty() {
            for (u, q) in per_unit.iter_mut().enumerate() {
                if q.front()
                    .is_some_and(|seg| seg.as_ref().is_some_and(|s| s.what == tensor::PREFETCH))
                {
                    let seg = q.pop_front().flatten().expect("a front segment");
                    let anchor = self.prefetch_anchor[u].expect("a prefetching unit's anchor");
                    let wait = self.barrier_wait(anchor);
                    let c = self.capture.as_mut().unwrap();
                    // Relative already, as every captured target is.
                    self.prefetch_waits.push((u, anchor));
                    c.units[u].stream.push(wait);
                    let at = c.units[u].stream.len();
                    self.enqueue_segment(u, &seg, budget)?;
                    let end = self.capture.as_ref().unwrap().units[u].stream.len();
                    self.prefetch_lists.push((u, at..end));
                }
            }
        }
        // Lists of a linked op queued so far (`place_linked`).
        let mut linked_queued = 0usize;
        while per_unit.iter().any(|q| !q.is_empty()) {
            for (u, q) in per_unit.iter_mut().enumerate() {
                if let Some(Some(mut seg)) = q.pop_front() {
                    if what.is_empty() && seg.what != tensor::BUSY_PREFETCH {
                        *what = seg.what;
                    }
                    if let Some(rel) = trace_behind[u].take() {
                        // The trace's stream waits for the barrier, relative to the capture's
                        // first as every captured target is, standing for the barriers the unit
                        // sat out (which the profile mode's window counts as it counts
                        // arrivals).
                        let mut wait = self.barrier_wait(rel);
                        let c = self.capture.as_mut().unwrap();
                        wait[tt_isa::dm::BARRIER_STANDS_FOR] =
                            c.barrier_ops - c.units[u].barriers_accounted;
                        c.units[u].barriers_accounted = c.barrier_ops;
                        c.units[u].stream.push(wait);
                    }
                    if let Some(target) = behind[u].take() {
                        if capturing {
                            // The capture's own run waits now, in a list of its own the trace
                            // does not hold.
                            let start = self.mark();
                            self.catch_up_to(u, target)?;
                            self.stage(HostStage::Barrier, start);
                        } else if lead_with(&mut seg, self.barrier_wait(target)) {
                            self.units[u].barrier_seen = target;
                        } else {
                            // A list already as long as a list may be: the wait goes
                            // ahead of it as a list of its own.
                            let start = self.mark();
                            self.catch_up_to(u, target)?;
                            self.stage(HostStage::Barrier, start);
                        }
                    }
                    if let Some(entry) = fold {
                        if q.iter().all(Option::is_none)
                            && seg.entries.len() < tt_isa::dm::LIST_MAX as usize
                        {
                            if seg.streaming {
                                seg.entries[0][4] = 1;
                            }
                            seg.entries.push(entry);
                            folded[u] = true;
                        }
                    }
                    let busy = capturing
                        && self.busy_anchor.is_some()
                        && seg.what == tensor::BUSY_PREFETCH;
                    let at = self.capture.as_ref().map_or(0, |c| c.units[u].stream.len());
                    if let Err(e) = self.enqueue_segment(u, &seg, budget) {
                        if is_linked && linked_queued > 0 {
                            // Its partners' lists, queued, wait on this unit's credits: the run
                            // stalls until its sync times out. `place_linked` reserves every
                            // list's programs so that this cannot come from the program cache;
                            // named here so that whatever else does is not an anonymous timeout.
                            eprintln!(
                                "session: a linked op ({}) refused on unit {u} after {linked_queued} of \
                                 its lists were queued, which wait on its credits: {e}",
                                *what
                            );
                        }
                        return Err(e);
                    }
                    linked_queued += 1;
                    if busy {
                        let end = self.capture.as_ref().map_or(0, |c| c.units[u].stream.len());
                        self.busy_moves.push((u, at..end));
                    }
                }
            }
        }
        if let Some(entry) = barrier {
            let start = self.mark();
            if let Some(c) = self.capture.as_mut() {
                // Relative to the capture's first: a replay adds its own. Only the
                // units the op ran on arrive; one that sat it out waits before its
                // next op (above) and at the trace's end (`end_trace`).
                let rel = entry[1].wrapping_sub(c.barriers_base);
                c.barriers += arrivals;
                c.barrier_ops += 1;
                for &u in &arriving {
                    c.units[u].barriers_accounted = c.barrier_ops;
                    c.units[u]
                        .stream
                        .push([entry[0], rel, entry[2], entry[3], 0, 0, entry[6], 0]);
                }
            }
            for &u in arriving
                .iter()
                .filter(|&&u| !folded.get(u).copied().unwrap_or(false))
            {
                let Session { dev, units, .. } = self;
                let unit = &mut units[u];
                let (r, m) = (
                    unit.resident.as_ref().unwrap(),
                    unit.mover.as_mut().unwrap(),
                );
                let number = m.enqueue(dev, r.window(), &[entry])?;
                unit.queued.push_back(QueuedList {
                    roles: false,
                    number,
                    kernels: false,
                    what: "barrier",
                });
            }
            for &u in &arriving {
                self.units[u].barrier_seen = entry[1];
            }
            self.stage(HostStage::Barrier, start);
        }
        Ok(())
    }

    fn mark(&self) -> (std::time::Instant, tt_device::Traffic) {
        (std::time::Instant::now(), self.dev.traffic())
    }

    fn stage(&mut self, stage: HostStage, since: (std::time::Instant, tt_device::Traffic)) {
        let now = self.dev.traffic();
        self.host.add(stage, since, now);
    }

    /// Where the host's time went queueing ops (checklist 9.17).
    pub fn host_times(&self) -> &HostTimes {
        &self.host
    }

    pub fn reset_host_times(&mut self) {
        self.host = HostTimes::new();
    }

    /// Queue one segment on unit `u`: its programs placed (and pinned until
    /// the queue drains), its kernels reserved, its list enqueued. A kernel
    /// that would write what queued runs read (`Resident::needs_idle`) waits
    /// for the unit to drain first, as does a full program cache.
    /// Place `seg`'s programs in unit `u`'s cache, pinned (`place_programs`), draining the unit
    /// first where what its queued lists pin leaves no room: each kernel's three addresses.
    fn place_segment(
        &mut self,
        u: usize,
        seg: &Segment,
    ) -> Result<Vec<[(u32, u32); 3]>, TensorError> {
        let placed = {
            let Session {
                dev,
                units,
                ttinsn,
                op_label,
                ..
            } = self;
            let unit = &mut units[u];
            let w = unit.resident.as_ref().unwrap().window();
            let in_flight = !unit.queued.is_empty();
            match place_programs(
                dev,
                w,
                unit.tile,
                &mut unit.programs,
                seg,
                in_flight,
                *ttinsn,
                op_label,
            ) {
                Ok(p) => Ok(p),
                Err(PlaceError::Full) => Err(None),
                Err(PlaceError::Failed(e)) => Err(Some(e)),
            }
        };
        let refused = match placed {
            Ok(p) => return Ok(p),
            Err(None) => {
                let d0 = self.mark();
                self.drain_unit(u)?;
                self.stage(HostStage::Drain, d0);
                let Session {
                    dev,
                    units,
                    ttinsn,
                    op_label,
                    ..
                } = self;
                let unit = &mut units[u];
                let w = unit.resident.as_ref().unwrap().window();
                match place_programs(
                    dev,
                    w,
                    unit.tile,
                    &mut unit.programs,
                    seg,
                    false,
                    *ttinsn,
                    op_label,
                ) {
                    Ok(p) => return Ok(p),
                    Err(e) => TensorError::from(e),
                }
            }
            Err(Some(e)) => e,
        };
        // Refused with the unit drained, for the capture's own programs: a new program segment
        // makes them evictable, and the list is placed again.
        if let Err(why) = self.segment_break(u, &refused) {
            return Err(no_segment(refused, &why));
        }
        let Session {
            dev,
            units,
            ttinsn,
            op_label,
            ..
        } = self;
        let unit = &mut units[u];
        let w = unit.resident.as_ref().unwrap().window();
        Ok(place_programs(
            dev,
            w,
            unit.tile,
            &mut unit.programs,
            seg,
            false,
            *ttinsn,
            op_label,
        )?)
    }

    /// Begin a program segment on unit `u` for the capture in progress, which `refused` says
    /// its own programs crowd out of the unit's cache ([`TraceError::ProgramsCrowded`], or
    /// [`TraceError::ProgramsScattered`] on a unit that has begun one already, or in a capture
    /// taken again in a cleared cache, which another clear would not pack): what the capture
    /// protects there is unprotected -- held as any trace's programs are, evictable now that the
    /// unit is drained -- and, the first time, the programs it holds there are kept as the ones a
    /// replay restores before it begins (`trace::UnitCapture::program_segments`). False, and
    /// nothing done, outside a capture, with segments off ([`Session::set_program_segments`]) or
    /// for any other refusal: why, for the refusal to say.
    fn segment_break(&mut self, u: usize, refused: &TensorError) -> Result<(), String> {
        if !self.program_segments {
            return Err(
                "program segments are off (`Session::set_program_segments`, or a \
                        measured candidate's capture)"
                    .into(),
            );
        }
        let queued = self.units[u].queued.len();
        if queued > 0 {
            return Err(format!("{queued} lists are still queued on the unit"));
        }
        let packed = self.cleared.contains(&u);
        let cleared = packed && !unrepaired(UNREPAIRED_SCATTERED);
        let uncleared = match packed {
            true => "the repair is off (`probe_unrepaired`)",
            false => self.uncleared,
        };
        let Some(c) = self.capture.as_mut() else {
            return Err("no capture is in progress".into());
        };
        let uc = &mut c.units[u];
        match refused {
            TensorError::Trace(TraceError::ProgramsCrowded(_)) => {}
            TensorError::Trace(TraceError::ProgramsScattered(_))
                if cleared || uc.program_segments > 0 => {}
            TensorError::Trace(TraceError::ProgramsScattered(_)) => {
                self.scattered.insert(u);
                return Err(format!(
                    "scattered, the capture has begun none, and its caches were not cleared for \
                     it ({uncleared}): taken again in cleared caches, it begins one"
                ));
            }
            _ => return Err("refused for something other than room".into()),
        }
        let cache = &mut self.units[u].programs;
        if uc.program_segments == 0 {
            // Every program it holds is resident (protected since it was taken): the first
            // segment's, which a replay restores before it begins and its copies start from.
            let generation = cache.generation();
            let mut seen = std::collections::HashSet::new();
            for &(g, at) in &uc.held_programs {
                if g != generation || !seen.insert(at) {
                    continue;
                }
                if let Some((words, hash)) = cache.resident_at(at) {
                    let end = at + (words.len() as u64 * 4).next_multiple_of(16);
                    uc.live_programs.insert(at, (end, hash));
                    uc.start_programs.push((at, words, hash));
                }
            }
        }
        uc.program_segments += 1;
        cache.unprotect_all();
        // A paused capture's programs stay protected (`Session::end_trace` does the same).
        for frame in &self.paused_protected {
            for &at in frame.get(u).into_iter().flatten() {
                cache.protect(at);
            }
        }
        Ok(())
    }

    /// An op whose units hand each other data by credits (`linked`): every unit's lists' programs
    /// placed before any list is queued. One that does not fit is then refused with nothing of
    /// the op on the card; refused after its partners' lists were queued, they waited for it until
    /// the run timed out, and the recovery's reset made every trace stale (a measured candidate's,
    /// `1795029493`: `down` at 1,024 rows, `[5, 8, 9]` pulled, refused on one unit). The queueing
    /// then finds each program resident and pinned.
    fn place_linked(
        &mut self,
        per_unit: &[std::collections::VecDeque<Option<Segment>>],
    ) -> Result<(), TensorError> {
        // Reserved, not only pinned: placing a later list, and the queueing's drains, unpin
        // everything, and an earlier list's programs of this op could then be evicted to make
        // room, its placement at queueing refused after its partners' lists were queued (which
        // then wait on its credits until the run times out: `1797680788`, a measured pulled
        // candidate on 120 units). Reserved, a unit whose lists cannot all be resident together
        // is refused here, with nothing of the op on the card. `Session::enqueue_work` releases
        // them once the op is queued or refused.
        for (u, q) in per_unit.iter().enumerate() {
            let mut reserving = false;
            for seg in q.iter().flatten() {
                if seg.resident && !seg.kernels.is_empty() {
                    self.ensure_unit(u)?;
                    if !reserving {
                        self.units[u].programs.set_reserving(true);
                        reserving = true;
                    }
                    let mut placed = self.place_segment(u, seg).map(|_| ());
                    // A capture's setup runs from the program cache as well (`enqueue_segment`):
                    // its program reserved too, whether or not the tile will need it then.
                    if placed.is_ok() && self.capture.is_some() {
                        placed = match segment_kernel(seg).map(|k| runtime::setup_program(&k)) {
                            Some(Ok(Some(setup))) => self.place_program(u, &setup).map(|_| ()),
                            Some(Err(e)) => Err(e.into()),
                            _ => Ok(()),
                        };
                    }
                    if let Err(e) = placed {
                        self.units[u].programs.set_reserving(false);
                        return Err(e);
                    }
                }
            }
            if reserving {
                self.units[u].programs.set_reserving(false);
            }
        }
        Ok(())
    }

    fn enqueue_segment(&mut self, u: usize, seg: &Segment, budget: u64) -> Result<(), TensorError> {
        if self.capture.is_some() && !seg.kernel_roles.is_empty() && !seg.resident {
            return Err(TraceError::NotResident.into());
        }
        let start = self.mark();
        self.ensure_unit(u)?;
        if seg.streaming {
            self.ensure_nc(u)?;
        }
        self.stage(HostStage::Ensure, start);
        // A drain the descriptors need comes before the programs are placed:
        // a drain unpins every program, and those placed for this list must
        // stay pinned until it has run -- the next placement would otherwise
        // be free to evict them under it.
        let kernel = segment_kernel(seg);
        let start = self.mark();
        if let Some(kernel) = &kernel {
            let idle = {
                let Session { dev, units, .. } = self;
                let r = units[u].resident.as_ref().unwrap();
                r.needs_idle(dev, kernel, seg.resident)
            };
            if idle {
                self.stage(HostStage::IdleCheck, start);
                let start = self.mark();
                self.drain_unit(u)?;
                self.stage(HostStage::Drain, start);
            } else {
                self.stage(HostStage::IdleCheck, start);
            }
        }
        let start = self.mark();
        if seg.streaming && seg.entries[0][3] == 2 {
            self.pipelined += seg.kernel_roles.len() as u64;
        }
        let mut entries = seg.entries.clone();
        if seg.resident && !seg.kernels.is_empty() {
            let placed = self.place_segment(u, seg)?;
            for (&at, p) in seg.kernels.iter().zip(placed) {
                for (t, (addr, len)) in p.into_iter().enumerate() {
                    entries[at][2 + 2 * t] = addr;
                    entries[at][3 + 2 * t] = len;
                }
            }
        }
        self.stage(HostStage::Place, start);
        let start = self.mark();
        if let Some(kernel) = &kernel {
            // A capture's own setup runs from the program cache, never role 0's fixed slot: the
            // slots are trace data while a capture plans into them (`tt_isa::l1::TRACE_ARENA`).
            if self.capture.is_some() {
                let r = self.units[u].resident.as_ref().unwrap();
                if let Some(setup) = r.pending_setup(kernel)? {
                    let at = self.place_program(u, &setup)?;
                    let words = setup.iter().map(|i| i.word()).collect();
                    let r = self.units[u].resident.as_mut().unwrap();
                    r.setup_from_cache(words, at as u32);
                }
            }
            let Session {
                dev, units, images, ..
            } = self;
            let unit = &mut units[u];
            let r = unit.resident.as_mut().unwrap();
            let generations = r.reserve(
                dev,
                images,
                kernel,
                budget,
                seg.kernels.len() as u32,
                seg.resident,
            )?;
            fill_generations(&mut entries, seg, generations);
        }
        if self.capture.is_some() {
            if let Err(e) = self.capture_segment(u, seg, &entries) {
                let r = self.units[u].resident.as_mut().unwrap();
                if !seg.kernel_roles.is_empty() {
                    let _ = r.reserved_done(&mut self.dev, false);
                }
                return Err(e);
            }
        }
        self.stage(HostStage::Reserve, start);
        let start = self.mark();
        let checked = self.units[u].mover.as_ref().unwrap().check_list(&entries);
        self.stage(HostStage::Check, start);
        let start = self.mark();
        let Session { dev, units, .. } = self;
        let unit = &mut units[u];
        let (r, m) = (
            unit.resident.as_mut().unwrap(),
            unit.mover.as_mut().unwrap(),
        );
        // A list that fails its check is never written.
        let enqueued = match checked {
            Ok(()) => m.enqueue_checked(dev, r.window(), &entries),
            Err(e) => Err(e),
        };
        self.stage(HostStage::List, start);
        let Session { dev, units, .. } = self;
        let unit = &mut units[u];
        let r = unit.resident.as_mut().unwrap();
        let number = match enqueued {
            Ok(n) => n,
            Err(e) => {
                if !seg.kernel_roles.is_empty() {
                    let _ = r.reserved_done(dev, false);
                }
                return Err(e.into());
            }
        };
        unit.queued.push_back(QueuedList {
            roles: !seg.kernel_roles.is_empty(),
            number,
            kernels: !seg.kernel_roles.is_empty(),
            what: seg.what,
        });
        unit.lists += 1;
        unit.steps += seg.steps;
        if seg.streaming && seg.kernel_roles.is_empty() {
            self.dataflow.transfer_packets += 1;
        } else if seg.streaming {
            self.dataflow.regions += 1;
            self.dataflow.batches += seg.kernel_roles.len() as u64;
            for entry in seg
                .entries
                .iter()
                .filter(|e| e[0] == tt_isa::dm::op::RELEASED)
            {
                if entry[2] != 0 {
                    self.dataflow.pack_waits += 1;
                } else {
                    self.dataflow.release_waits += 1;
                }
            }
        }
        Ok(())
    }

    fn ensure_nc(&mut self, u: usize) -> Result<(), TensorError> {
        if self.units[u].nc.is_some() {
            return Ok(());
        }
        let Session {
            dev, units, dram, ..
        } = self;
        let d = dram
            .as_ref()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        let unit = &mut units[u];
        let window = unit.resident.as_ref().unwrap().window();
        let nc = DataMover::start_on(
            dev,
            window,
            unit.tile,
            &d.dram,
            tt_isa::dm::Mover::NC,
            d.nc_image,
        )?;
        nc.set_write_noc(dev, window, crate::dm::WriteNoc::Noc1)?;
        let mut nc = nc;
        nc.set_l1_writes(self.l1_writes.clone())?;
        nc.set_arena(self.mover_arena)?;
        unit.nc = Some(nc);
        Ok(())
    }

    /// Add a segment about to be enqueued on unit `u` to the capture, as a
    /// replay will run it: before its kernel, the setup run [`Resident::reserve`]
    /// did for it, if any, as a kernel of its own, and `POKE`s for whatever
    /// of the roles' descriptors the stream has not set; then its entries,
    /// each `KERNEL`'s, `LAUNCH`'s and `KERNEL_WAIT`'s generation relative to
    /// the capture and the programs they name held, a packet's sections stored
    /// as streams of their own.
    fn capture_segment(
        &mut self,
        u: usize,
        seg: &Segment,
        entries: &[[u32; 8]],
    ) -> Result<(), TensorError> {
        use tt_isa::dm::op;
        let mut kernel_descriptors = None;
        let mut setup = None;
        if let Some(roles) = seg.kernel_roles.first() {
            let [unpack, math, pack] = &**roles;
            let kernel = Kernel {
                restores_semaphores: true,
                mop: seg.mop,
                loops: [&seg.loops[0], &seg.loops[1], &seg.loops[2]],
                ..Kernel::new([unpack, math, pack], Schedule::Concurrent(&seg.init))
            };
            let Session { dev, units, .. } = self;
            let r = units[u].resident.as_mut().unwrap();
            let mut d = Vec::with_capacity(3);
            for t in 0..3 {
                d.push(r.queued_descriptor(dev, &kernel, t)?);
            }
            kernel_descriptors = Some((d, kernel.dst_fmt));
            setup = r.take_setup_run();
        }
        let mut held = Vec::new();
        // The setup's program placed before the unit's capture is taken out below: placing it may
        // begin a program segment (`Session::segment_break`), which the capture records.
        let setup_at = match (&setup, &kernel_descriptors) {
            (Some((_, program)), Some(_)) => {
                let at = self.place_held(u, program)?;
                held.push((self.units[u].programs.generation(), at));
                Some(at)
            }
            _ => None,
        };
        let mut out = std::mem::take(&mut self.capture.as_mut().unwrap().units[u]);
        let base = out.generation_base;
        // Where this segment's entries begin: a program segment's copies go there.
        let first = out.stream.len();
        let push_window = if self.dev.transport().is_simulated() {
            tt_isa::mailbox::SIM_PUSH_WINDOW
        } else {
            0
        };
        let result = (|| {
            if let (Some((generation, program)), Some((_, dst_fmt)), Some(at)) =
                (&setup, &kernel_descriptors, setup_at)
            {
                // As the host staged it (`Resident::begin`): thread 0 alone,
                // the others given nothing to run.
                out.poke_descriptor(
                    0,
                    &tt_isa::mailbox::Descriptor {
                        thread_index: 0,
                        dst_access_fmt: *dst_fmt,
                        push_window,
                        ..Default::default()
                    },
                );
                let (at, len) = (at as u32, program.len() as u32);
                let rel = generation.wrapping_sub(base);
                out.stream.push([op::KERNEL, rel, at, len, at, 0, at, 0]);
            }
            if let Some((descriptors, _)) = &kernel_descriptors {
                for (t, d) in descriptors.iter().enumerate() {
                    out.poke_descriptor(t, d);
                }
            }
            let relative = capture_commands(entries, base, |address| {
                let programs = &mut self.units[u].programs;
                if programs.hold(address) {
                    programs.protect(address);
                    held.push((programs.generation(), address));
                }
            })?;
            if seg.streaming {
                for (index, roles) in seg.kernel_roles.iter().enumerate() {
                    for role in 0..3 {
                        if roles[role].is_empty() {
                            continue;
                        }
                        let (words, _, hash) =
                            stored_program(roles, &seg.kernel_loops[index], role, self.ttinsn)?;
                        let address = match self.units[u].programs.place_hashed(&words, hash) {
                            Ok(crate::program_cache::Placed::Hit(address)) => address,
                            _ => {
                                return Err(TensorError::Shape(
                                    "stream body disappeared during capture".into(),
                                ))
                            }
                        };
                        let programs = &mut self.units[u].programs;
                        if programs.hold(address) {
                            programs.protect(address);
                            held.push((programs.generation(), address));
                        }
                    }
                }
                crate::dm::check_pair(&relative).map_err(|code| {
                    TensorError::Shape(format!(
                        "captured `{}` breaks the ownership rules: mover error {code}",
                        seg.what
                    ))
                })?;
                // The sections are stored with the stream when the capture ends, so a
                // trace takes one region a unit (`store_stream`); the offsets are
                // filled in then.
                let writer_at = 1 + relative[0][1] as usize;
                let mut counts = [0u32; 2];
                for (i, part) in [&relative[1..writer_at], &relative[writer_at..]]
                    .into_iter()
                    .enumerate()
                {
                    let words = trace::chunked(part);
                    out.sections_composition
                        .add(&trace::Composition::of(part, words.len()));
                    counts[i] = words.len() as u32;
                    out.pending_sections.push(words);
                }
                out.sections.extend(counts);
                out.pair_calls.push(out.stream.len());
                out.stream.push([
                    op::PAIR_CALL,
                    0,
                    0,
                    counts[0],
                    0,
                    0,
                    counts[1],
                    relative[0][3],
                ]);
            } else {
                out.stream.extend(relative);
            }
            Ok(())
        })();
        if result.is_ok() && out.program_segments > 0 {
            self.copy_programs(u, &mut out, first, &held);
        }
        if probing_space() {
            let (label, what) = (self.op_label, seg.what);
            out.program_owners
                .extend(held.iter().map(|&(_, at)| (at, label, what)));
        }
        out.held_programs.extend(held);
        self.capture.as_mut().unwrap().units[u] = out;
        result
    }

    /// A program-segmented capture's copies for the segment just captured on unit `u` into
    /// `out` from entry `first` on, which runs the programs at the addresses `held` names: each
    /// that a replay will not have left there by this point of the stream (not in
    /// `trace::UnitCapture::live_programs`, as that address's program) is copied back by a `READ`
    /// from the trace's program store ([`trace::PROGRAM_STORE`], its GDDR address filled in when
    /// the trace is stored), put before the segment's first entry. Every kernel before it in the
    /// stream has finished there: a list's last kernel is a `KERNEL`, or a streamed region's
    /// `KERNEL_WAIT`, both of which wait for the roles; and the B mover's `KERNEL` and `LAUNCH` wait
    /// for its reads, so the copy has landed before the segment's first kernel runs.
    fn copy_programs(
        &mut self,
        u: usize,
        out: &mut trace::UnitCapture,
        first: usize,
        held: &[(u64, u64)],
    ) {
        let cache = &self.units[u].programs;
        let generation = cache.generation();
        let mut seen = std::collections::HashSet::new();
        let mut copies = Vec::new();
        for &(g, at) in held {
            if g != generation || !seen.insert(at) {
                continue;
            }
            let Some((words, hash)) = cache.resident_at(at) else {
                continue;
            };
            let end = at + (words.len() as u64 * 4).next_multiple_of(16);
            if out.live_programs.get(&at) == Some(&(end, hash)) {
                continue;
            }
            // What the copy lands on is no longer there in a replay.
            let over: Vec<u64> = out
                .live_programs
                .range(..end)
                .filter(|(_, &(e, _))| e > at)
                .map(|(&a, _)| a)
                .collect();
            for a in over {
                out.live_programs.remove(&a);
            }
            out.live_programs.insert(at, (end, hash));
            let next = out.stream_programs.len() as u32;
            let index = *out.stream_index.entry((at, hash)).or_insert(next);
            if index == next {
                out.stream_programs.push((at, words.clone(), hash));
            }
            copies.push([
                tt_isa::dm::op::READ,
                trace::PROGRAM_STORE,
                0,
                index,
                at as u32,
                4 * words.len() as u32,
                0,
                0,
            ]);
        }
        if copies.is_empty() || PROBE_SKIP_STREAM_RESTORE.load(Ordering::Relaxed) {
            return;
        }
        let n = copies.len();
        out.stream.splice(first..first, copies);
        for p in out.pair_calls.iter_mut().filter(|p| **p >= first) {
            *p += n;
        }
    }

    /// Put `program` in unit `u`'s program cache and hold it there for a
    /// trace: its address.
    fn place_held(&mut self, u: usize, program: &[Instruction]) -> Result<u64, TensorError> {
        let at = self.place_program(u, program)?;
        self.units[u].programs.hold(at);
        self.units[u].programs.protect(at);
        Ok(at)
    }

    /// Put `program` in unit `u`'s program cache, not held: its address.
    fn place_program(&mut self, u: usize, program: &[Instruction]) -> Result<u64, TensorError> {
        use crate::program_cache::{CacheError, Placed};
        let words: Arc<[u32]> = program.iter().map(|i| i.word()).collect();
        let hash = crate::program_cache::hash(&words);
        let mut segmented = false;
        for attempt in 0..3 {
            let Session { dev, units, .. } = self;
            let unit = &mut units[u];
            let w = unit.resident.as_ref().unwrap().window();
            // Drained, a trace's programs may make room (a replay restores them).
            let at = match unit
                .programs
                .place_hashed_evicting(&words, hash, attempt >= 1)
            {
                Ok(Placed::Hit(at)) => {
                    op_programs_charge(
                        unit.tile,
                        hash,
                        (words.len() as u64 * 4).next_multiple_of(16),
                    );
                    at
                }
                Ok(Placed::Upload(at)) => {
                    op_programs_charge(
                        unit.tile,
                        hash,
                        (words.len() as u64 * 4).next_multiple_of(16),
                    );
                    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    dev.l1_write(w, unit.tile, at, &bytes)?;
                    at
                }
                Ok(Placed::Bypass) => return Err(TraceError::NotResident.into()),
                // What queued lists run is pinned: room once they are done.
                Err(CacheError::Full { .. }) if attempt == 0 => {
                    self.drain_unit(u)?;
                    continue;
                }
                // What the capture in progress protects fills the unit: a program segment.
                Err(CacheError::Full { .. })
                    if !segmented
                        && unit.programs.room().protected > 0
                        && self
                            .segment_break(u, &TraceError::ProgramsCrowded(String::new()).into())
                            .is_ok() =>
                {
                    segmented = true;
                    continue;
                }
                Err(CacheError::Full { bytes }) => {
                    return Err(TensorError::Shape(format!(
                        "no {bytes} bytes in the program cache beside what traces hold"
                    )))
                }
            };
            return Ok(at);
        }
        unreachable!("the last attempt returns")
    }

    fn refuse_while_capturing(&self, what: &'static str) -> Result<(), TensorError> {
        match self.capture {
            Some(_) => Err(TraceError::HostTransfer(what).into()),
            None => Ok(()),
        }
    }

    /// Start capturing a trace (`crate::trace`): every op from here to
    /// [`Session::end_trace`] runs as usual and is recorded, to be run again
    /// by [`Session::replay`]. Only on a batching session. Waits for what is
    /// queued, and forgets what the host knows of the tiles' descriptors and
    /// semaphores, so the capture records all its kernels need.
    pub fn begin_trace(&mut self) -> Result<(), TensorError> {
        self.begin_capture(self.l1_region_base(), false)
    }

    /// [`Session::begin_trace`] as a residency plan pass: with residency on
    /// ([`Session::set_residency`]), the capture ends by planning which of its tensors could stay
    /// in L1, for [`Session::begin_trace_planned`] to apply to a capture of the same graph. It
    /// keeps no region (unless [`Session::set_residency_fixed`] or [`Session::set_l1_region`]
    /// keeps one), so it is laid out as a plain capture is, and is the trace to keep if the planned
    /// capture is refused. Otherwise it is [`Session::begin_trace`].
    pub fn begin_trace_plan_pass(&mut self) -> Result<(), TensorError> {
        // Once a planned capture has held, a plan pass keeps its region: the programs of the
        // traces kept name addresses planned below it, and a pass in the whole arena held a second
        // set beside them (a model on 12 tiles filled the program cache).
        let base = match (self.l1_region_base(), self.planned_base) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        self.begin_capture(base, self.residency_region > 0)
    }

    /// [`Session::begin_trace_plan_pass`] for a caller that keeps the pass's trace only where it
    /// plans nothing ([`Session::has_pending_plan`] false after it), as burn-tt's planned capture
    /// does: where it makes a plan, its capture is neither analysed for barriers nor stored, and
    /// [`Session::end_trace`] returns a trace that holds what a stored one would until released
    /// and refuses a replay. Half the bytes a one-card residency build stored were such passes',
    /// dropped unreplayed (Qwen4's four layers: 486 of 949 MB, 10.6 s of a 56.5-s build:
    /// `docs/guide/traced-execution.md`).
    pub fn begin_trace_planning(&mut self) -> Result<(), TensorError> {
        self.begin_trace_plan_pass()?;
        if let Some(c) = self.capture.as_mut() {
            c.discard_if_planned = c.plan_pass;
        }
        Ok(())
    }

    /// Make this thread's layouts this session's. Where an open capture's ops plan (the arena's
    /// end, a ring's) and which op of its plan comes next are the thread's, not the session's, so a
    /// thread that serves two sessions calls this before each one's work: otherwise a capture
    /// opened or ended on one card moves the arena under the other's, whose ops then plan into
    /// their own persistent region, or unlike their plan. Where the session has it already,
    /// nothing changes. Between two ops only.
    ///
    /// A session worked on by several threads in turn (a mesh card's own, and the one that runs
    /// what both cards take part in) is claimed again by each: what another thread queued or
    /// opened since is not in this one's.
    pub fn claim_thread(&mut self) {
        let here = Some(std::thread::current().id());
        let claimed = std::mem::replace(&mut self.claimed_by, here) == here;
        if CLAIMED.with(|c| c.replace(self.serial)) == self.serial && claimed {
            return;
        }
        crate::l1::take_planned();
        crate::l1::set_ring_end(None);
        crate::graph::leave_planned();
        let data = tt_isa::l1::DATA.end;
        let capture = self.capture.as_ref();
        crate::l1::set_arena_end(
            capture
                .and_then(|c| c.region_base)
                .unwrap_or(data)
                .min(data),
        );
        if let Some(c) = capture.filter(|c| c.planned) {
            if let Some(applied) = &c.applied {
                crate::graph::enter_planned(applied.decisions.clone());
                crate::graph::op_queued(c.ops.len());
            }
        }
    }

    /// This session was worked on without being claimed: whichever thread claims it next takes its
    /// layouts anew ([`Session::claim_thread`]).
    pub fn unclaim(&mut self) {
        self.claimed_by = None;
    }

    /// Begin a capture whose ops plan below `region_base` (none: the whole arena).
    fn begin_capture(
        &mut self,
        region_base: Option<u64>,
        plan_pass: bool,
    ) -> Result<(), TensorError> {
        if self.capture.is_some() {
            return Err(TraceError::Capturing.into());
        }
        if !self.batching {
            return Err(TraceError::NotBatching.into());
        }
        self.claim_thread();
        self.dram_state()?;
        // A constant's twin written since is its operand's again before the capture reads it.
        self.refresh_twins()?;
        self.capture_twins.clear();
        self.sync()?;
        for u in 0..self.units.len() {
            self.ensure_unit(u)?;
        }
        // The capture lays its programs out in a cache holding only what live traces hold (none
        // in flight: synced above). Programs left from before -- eager ops', a dropped trace's --
        // were hits wherever they lay, and the capture protects them there: a second build of
        // the 1.7B kept the dropped first build's addresses, its programs spread over the cache
        // with 122 KB free in runs of at most 7 KB, and a product's 24 KB list was refused
        // (run `1795037344`). Its first build, laid out among those of its measurements, held.
        // Laid out afresh, the 1.7B's 128-token generation also restores 0.99 MB of programs, not
        // 1.85 (27.71 -> 26.49 ms, ABBA, 2026-11-19).
        for unit in &mut self.units {
            unit.programs.clear_unheld();
        }
        let units = self
            .units
            .iter_mut()
            .map(|unit| {
                let r = unit.resident.as_mut().expect("started above");
                r.forget_tile_state();
                // A setup run before the capture is not the capture's.
                let _ = r.take_setup_run();
                trace::UnitCapture {
                    generation_base: r.generation(),
                    ..Default::default()
                }
            })
            .collect();
        // What was planned before the capture is no captured op's.
        crate::l1::take_planned_top();
        program_meter_reset();
        self.pending_flops = 0;
        self.pending_flop_phases = 0;
        self.pending_sfpu_flops = 0;
        tensor::count_products(self.profiler.is_some() || self.count_trace_bytes);
        self.captures_begun += 1;
        self.deal_seed = None;
        self.capture = Some(trace::Capture {
            epoch: self.epoch,
            serial: self.captures_begun,
            barriers_base: self.barriers,
            barriers: 0,
            barrier_ops: 0,
            units,
            freed: Vec::new(),
            ops: Vec::new(),
            failed: None,
            measured: Default::default(),
            scattered: false,
            crowded: false,
            weight_anchor: None,
            weight_units: 0,
            unit_anchors: Vec::new(),
            written: Vec::new(),
            region_base: None,
            applied: None,
            plan_mismatch: None,
            planned: false,
            plan_pass,
            plan_key: None,
            discard_if_planned: false,
            index: Default::default(),
            reuse: self.reuses_captures(),
            pooled: Vec::new(),
            pool: Default::default(),
            within: !self.paused_protected.is_empty(),
        });
        self.captures += 1;
        if let Some(background) = probing_background() {
            if let Err(e) = self.push_probe_background(background) {
                self.capture = None;
                crate::graph::leave_planned();
                return Err(e);
            }
        }
        // The capture's own tensors, for its residency plan (`crate::residency`).
        self.dram_state()?.alloc.start_log();
        if self.capture.as_ref().is_some_and(|c| c.reuse) {
            // Within a paused capture nothing is shared: its tensors may lie in that scratch now.
            let outer = self.paused_protected.is_empty();
            let free = outer && self.left_in_scratch.is_empty();
            let lend = self.lend.take().filter(|_| self.scratch_sharing && free);
            let shared = match &lend {
                Some(_) => self.shared_scratch(),
                None => Default::default(),
            };
            if outer {
                self.lent = shared.bytes() > 0;
            }
            let alloc = &mut self.dram_state()?.alloc;
            alloc.start_pool_over(&shared, lend.unwrap_or_default());
        }
        // Its ops plan below the persistent region, if it keeps one. A region above `DATA` (in the
        // trace arena, `Session::set_trace_arena`) narrows nothing: every layout, the products' `B`
        // rings too, is as it is outside a capture, a plan pass's and its planned capture's alike,
        // and the movers' lists may name the region (`docs/guide/l1-residency.md`).
        let region_base = region_base.filter(|&b| b < tt_isa::l1::TRACE_ARENA.end);
        if let Some(base) = region_base {
            crate::l1::set_arena_end(base.min(tt_isa::l1::DATA.end));
            if let Some(c) = self.capture.as_mut() {
                c.region_base = Some(base);
            }
            if base >= tt_isa::l1::DATA.end {
                if let Err(e) = self.set_mover_arena(tt_isa::l1::TRACE_ARENA) {
                    self.capture = None;
                    crate::graph::leave_planned();
                    // Nothing was allocated yet: what the pool holds is other traces'.
                    let alloc = &mut self.dram_state()?.alloc;
                    alloc.take_log();
                    alloc.take_pool();
                    self.end_sharing();
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// [`probe_space_report`]'s lines for `c`, as it ends: per op kind (its label and first
    /// list's name), how many ops, the highest `DATA` address their plans reached
    /// ([`trace::OpRecord::l1_top`]) and the lowest arena end they need
    /// ([`trace::OpRecord::l1_need`]) ("unplanned" counts ops whose layout was not planned while
    /// captured), their stream entries on all units (sections included), and the program-cache
    /// bytes they hold on the unit where they hold most (each program charged to the op that took
    /// it first); then how many ops are alike, by kind and entries a unit, which bounds what one
    /// repeated sub-trace (a layer) could share.
    fn space_report(&self, c: &trace::Capture) {
        use std::collections::{BTreeMap, BTreeSet};
        #[derive(Default)]
        struct Kind {
            ops: usize,
            unplanned: usize,
            top: u64,
            need: u64,
            entries: u64,
            program_bytes: u64,
        }
        let data = tt_isa::l1::DATA;
        let mut kinds: BTreeMap<(&str, &str), Kind> = BTreeMap::new();
        let signatures = crate::residency::signatures(c);
        let alike: BTreeSet<&String> = signatures.iter().collect();
        for op in &c.ops {
            let k = kinds.entry((op.label, op.what)).or_default();
            k.ops += 1;
            if op.l1_top == 0 {
                k.unplanned += 1;
            }
            k.top = k.top.max(op.l1_top);
            k.need = k.need.max(op.l1_need);
            k.entries += c
                .units
                .iter()
                .zip(&op.entries)
                .map(|(uc, r)| crate::residency::entries_with_sections(uc, r))
                .sum::<u64>();
        }
        // Each unit's programs, charged to the op that held each first.
        let mut fullest = (0u64, 0usize, 0usize);
        for (u, uc) in c.units.iter().enumerate() {
            let mut first: BTreeMap<u64, (&str, &str)> = BTreeMap::new();
            for &(at, label, what) in &uc.program_owners {
                first.entry(at).or_insert((label, what));
            }
            let mut by_kind: BTreeMap<(&str, &str), u64> = BTreeMap::new();
            let mut total = 0;
            for (&at, &kind) in &first {
                let bytes = self.units[u].programs.program_bytes(at).unwrap_or(0);
                *by_kind.entry(kind).or_default() += bytes;
                total += bytes;
            }
            if total > fullest.0 {
                fullest = (total, u, first.len());
            }
            for (kind, bytes) in by_kind {
                let k = kinds.entry(kind).or_default();
                k.program_bytes = k.program_bytes.max(bytes);
            }
        }
        let region = self.units[0].programs.region();
        eprintln!(
            "SPACE trace: {} ops, {} alike-distinct; programs {} of {} bytes on unit {} ({} programs)",
            c.ops.len(),
            alike.len(),
            fullest.0,
            region.end - region.base,
            fullest.1,
            fullest.2,
        );
        Self::space_report_layers(c, &signatures);
        let mut rows: Vec<_> = kinds.into_iter().collect();
        rows.sort_by_key(|(_, k)| std::cmp::Reverse((k.program_bytes, k.entries)));
        for ((label, what), k) in rows {
            eprintln!(
                "SPACE   {label:>18} {what:<28} ops {:>4}  DATA top {:>7} B need {:>7} B ({} unplanned)  entries {:>8}  programs {:>6} B",
                k.ops,
                k.top.saturating_sub(data.base),
                k.need.saturating_sub(data.base),
                k.unplanned,
                k.entries,
                k.program_bytes,
            );
        }
    }

    /// [`probe_space_report`]'s comparison of repeated layers: the period `p` at which the ops'
    /// signatures repeat most, then, for every op whose signature equals the one `p` later, its
    /// stream and sections word by word against that one's, the differing words counted by what
    /// holds them (an entry whose first word is an op is counted by that op and word; the rest,
    /// the tensor references a record carries, as "ref"). What differs is what a sub-trace called
    /// once a layer would take as its arguments.
    fn space_report_layers(c: &trace::Capture, signatures: &[String]) {
        use std::collections::BTreeMap;
        let n = signatures.len();
        let matches = |p: usize| {
            (0..n - p)
                .filter(|&k| signatures[k] == signatures[k + p])
                .count()
        };
        let Some(p) = (1..n / 2).max_by_key(|&p| (matches(p), std::cmp::Reverse(p))) else {
            return;
        };
        let words = |u: usize, r: &std::ops::Range<usize>| -> Vec<[u32; 8]> {
            let uc = &c.units[u];
            let mut out = Vec::new();
            for (k, e) in uc.stream[r.clone()].iter().enumerate() {
                out.push(*e);
                if e[0] == tt_isa::dm::op::PAIR_CALL {
                    if let Some(i) = uc.pair_calls.iter().position(|&at| at == r.start + k) {
                        for part in &uc.pending_sections[2 * i..2 * i + 2] {
                            out.extend_from_slice(part);
                        }
                    }
                }
            }
            out
        };
        let (mut compared, mut total, mut differing) = (0usize, 0u64, 0u64);
        let mut by_kind: BTreeMap<String, u64> = BTreeMap::new();
        for k in 0..n - p {
            if signatures[k] != signatures[k + p] {
                continue;
            }
            compared += 1;
            for u in 0..c.units.len() {
                let (a, b) = (
                    words(u, &c.ops[k].entries[u]),
                    words(u, &c.ops[k + p].entries[u]),
                );
                if a.len() != b.len() {
                    *by_kind.entry("(lengths differ)".into()).or_default() += 1;
                    continue;
                }
                let mut head = 0u32;
                let mut left = 0usize;
                for (x, y) in a.iter().zip(&b) {
                    // An op word opens a record or entry; the record's other entries are its
                    // tensor references.
                    let kind = if left == 0 {
                        head = x[0];
                        left = tt_isa::dm::record::len(x[0]).max(1);
                        None
                    } else {
                        Some("ref")
                    };
                    left -= 1;
                    total += 8;
                    for w in 0..8 {
                        if x[w] != y[w] {
                            differing += 1;
                            let key = match kind {
                                Some(r) => format!("{r} of op {head:#x}, word {w}"),
                                None => format!("op {head:#x}, word {w}"),
                            };
                            *by_kind.entry(key).or_default() += 1;
                            let op_key = match kind {
                                Some(r) => format!("~ {r} of op {head:#x}"),
                                None => format!("~ op {head:#x}"),
                            };
                            *by_kind.entry(op_key).or_default() += 1;
                        }
                    }
                }
            }
        }
        eprintln!(
            "SPACE layers: period {p} ops ({} of {} ops repeat at it); {compared} op pairs compared: \
             {differing} of {total} words differ",
            matches(p),
            n - p,
        );
        let mut rows: Vec<_> = by_kind.into_iter().collect();
        rows.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        for (key, count) in rows.iter().filter(|(k, _)| k.starts_with('~')) {
            eprintln!("SPACE   differs by op {key}: {count}");
        }
        for (key, count) in rows
            .into_iter()
            .filter(|(k, _)| !k.starts_with('~'))
            .take(24)
        {
            eprintln!("SPACE   differs: {key}: {count}");
        }
    }

    /// [`ProbeBackground`]'s reads, at the front of the capture's streams on its units: each unit
    /// reads its tiles from its own start in the scratch tensor, `PROBE_BACKGROUND_WINDOW` at a time.
    fn push_probe_background(&mut self, b: ProbeBackground) -> Result<(), TensorError> {
        use tt_isa::dm::{record, TILE_SLOT};
        let n = self.units.len();
        let units = b.first.min(n)..(b.first + b.units).min(n);
        if self.probe_scratch.is_none() {
            // 64 MiB of slots, spread over every channel.
            self.probe_scratch = Some(self.empty(4096, 4096, tensor::Elem::F32)?);
        }
        let t = self.probe_scratch.as_ref().expect("made above");
        let [rt, ct] = t.grid();
        let total = rt * ct;
        let x = t.tensor_ref();
        let at = (tt_isa::l1::DATA.end - PROBE_BACKGROUND_WINDOW as u64 * TILE_SLOT) as u32;
        let c = self.capture.as_mut().expect("capturing");
        for (k, u) in units.enumerate() {
            let stream = &mut c.units[u].stream;
            let (mut first, mut left) =
                ((k * 61 * PROBE_BACKGROUND_WINDOW) % total, b.tiles_per_unit);
            while left > 0 {
                let count = PROBE_BACKGROUND_WINDOW.min(left).min(total - first);
                stream.push([
                    record::READ_RUN,
                    first as u32,
                    count as u32,
                    at,
                    0,
                    ct as u32,
                    0,
                    0,
                ]);
                stream.extend(x.encode());
                left -= count;
                first = (first + count) % total;
            }
            c.units[u].probe_entries = stream.len();
        }
        Ok(())
    }

    /// End the capture: wait for its ops, and store each unit's stream in
    /// GDDR. On any failure nothing is kept, and what the capture held is
    /// given back. Either way its programs are held as any trace's are from here
    /// on, no longer protected ([`ProgramCache::protect`]).
    pub fn end_trace(&mut self) -> Result<TraceId, TensorError> {
        let result = self.end_trace_inner();
        self.cleared.clear();
        if result.is_ok() {
            self.scattered.clear();
        }
        self.uncleared = "a capture ended since the last clear";
        for unit in &mut self.units {
            unit.programs.unprotect_all();
        }
        for frame in &self.paused_protected {
            for (unit, addresses) in self.units.iter_mut().zip(frame) {
                for &at in addresses {
                    unit.programs.protect(at);
                }
            }
        }
        result
    }

    fn end_trace_inner(&mut self) -> Result<TraceId, TensorError> {
        self.claim_thread();
        crate::graph::leave_planned();
        let Some(mut capture) = self.capture.take() else {
            return Err(TraceError::NotCapturing.into());
        };
        let allocs = self
            .dram
            .as_mut()
            .map(|d| d.alloc.take_log())
            .unwrap_or_default();
        capture.pool = self
            .dram
            .as_mut()
            .map(|d| d.alloc.take_pool())
            .unwrap_or_default();
        let within = capture.within;
        let outlived = capture.pool.outlived.clone();
        // Not the allocator's to take back, whoever frees them.
        self.left_in_scratch
            .extend(outlived.iter().filter_map(|o| o.0));
        // Ops after the capture plan in the whole arena again, their lists in `DATA`, and what the
        // capture's own run left in the program slots is not what the eager runtime last wrote there.
        crate::l1::set_arena_end(tt_isa::l1::DATA.end);
        crate::l1::set_ring_end(None);
        self.set_mover_arena(tt_isa::l1::DATA)?;
        for unit in &mut self.units {
            if let Some(r) = unit.resident.as_mut() {
                r.forget_program_slots();
            }
        }
        // For the startup meter.
        let pass = if capture.plan_pass {
            "plan pass"
        } else if capture.planned {
            "planned"
        } else {
            "plain"
        };
        let captured_ops = capture.ops.len();
        let mut analysed = std::time::Duration::ZERO;
        // A unit that sat out the trace's last ops waits for its last barrier at the end of
        // its stream, so a replay leaves every unit it ran on past all of its barriers.
        let last = self.barriers.wrapping_sub(capture.barriers_base);
        let ops = capture.barrier_ops;
        for u in 0..capture.units.len() {
            relocate_probe_background(&mut capture, u);
        }
        for uc in capture.units.iter_mut() {
            if !uc.stream.is_empty() && uc.barriers_accounted != ops {
                let mut wait = self.barrier_wait(last);
                wait[tt_isa::dm::BARRIER_STANDS_FOR] = ops - uc.barriers_accounted;
                uc.barriers_accounted = ops;
                uc.stream.push(wait);
                uc.closing += 1;
            }
        }
        let held: Vec<Vec<(u64, u64)>> = capture
            .units
            .iter()
            .map(|u| u.held_programs.clone())
            .collect();
        if probing_space() {
            self.space_report(&capture);
        }
        // With residency on, the plan reported is the one made below, which the capture applies.
        if crate::residency::probing() && self.residency_region == 0 {
            crate::residency::probe(&capture, &allocs);
        }
        // The L2 graph (G0): a plan pass's, kept for the passes that decide over it; with
        // `graph::probe` on, every unplanned capture's, beside the residency graph of the same
        // capture (the oracle). A planned capture's moves are rewritten into L1, which the oracle
        // does not read.
        let checking = crate::graph::checking();
        // A capture that failed is refused below: its ops are not what a replay would run.
        if !capture.planned
            && capture.failed.is_none()
            && (capture.plan_pass || crate::graph::probing() || checking)
        {
            let at = std::time::Instant::now();
            let g = crate::startup::timed(crate::startup::Stage::Analyse, || {
                crate::startup::timed(crate::startup::Stage::Graph, || {
                    crate::graph::Graph::from_records(&capture.ops, &allocs)
                })
            });
            analysed += at.elapsed();
            if crate::graph::probing() || checking {
                let oracle = crate::residency::Graph::from_capture_by_owner(&capture, &allocs);
                if checking {
                    if let Err(d) = crate::graph::check_against(&g, &oracle) {
                        let path = crate::graph::dump("probe", &g, &d);
                        panic!(
                            "TT_PROBE_L2_GRAPH: the graph disagrees ({}):\n{d}",
                            path.display()
                        );
                    }
                }
                if crate::graph::probing() {
                    crate::graph::keep(g.clone(), oracle);
                }
            }
            if capture.plan_pass {
                self.last_graph = Some(std::sync::Arc::new(g));
            }
        }
        // A planned capture is its plan's or refused; a plain one, with residency on, plans the
        // next ([`Session::begin_trace_planned`]).
        let refused = match capture.applied.clone() {
            Some(applied) if capture.planned => {
                if capture.failed.is_none() {
                    crate::startup::timed(crate::startup::Stage::Plan, || {
                        applied.verify(&capture, &allocs).err()
                    })
                } else {
                    None
                }
            }
            None if capture.planned => Some(
                capture
                    .plan_mismatch
                    .clone()
                    .unwrap_or_else(|| "the plan stopped applying".into()),
            ),
            _ => {
                if capture.plan_pass {
                    self.last_plan = if capture.failed.is_none() {
                        let _span = crate::startup::span(crate::startup::Stage::Plan);
                        self.plan_of(&capture, &allocs)
                    } else {
                        None
                    };
                }
                None
            }
        };
        // A joined op's parts held to its moves: parts that race across units refuse the trace
        // (`crate::barriers::check_parts`).
        let coords_parts: Vec<(u8, u8)> = self
            .units
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        let unordered = match capture.failed.is_none() && refused.is_none() {
            true => {
                let found = crate::barriers::check_parts(&capture, &coords_parts);
                (!found.is_empty()).then(|| found.join("\n"))
            }
            false => None,
        };
        if capture.planned {
            // Its write window ends with it; what the session's movers may read (operand reuse)
            // does not.
            self.set_l1_writes(crate::dm::L1Writes {
                window: 0..0,
                ..self.l1_writes.clone()
            })?;
        }
        let planned_base = capture
            .planned
            .then(|| capture.applied.as_ref().map(|a| a.region_base))
            .flatten();
        // A planned capture's plan, cached under its key while its captures are its own.
        let cached = capture.plan_key.map(|key| {
            (
                key,
                capture
                    .applied
                    .clone()
                    .filter(|_| refused.is_none() && unordered.is_none()),
            )
        });
        // A failed, refused, or unordered capture is never stored: skip barrier analysis,
        // pruning, digesting, stamps, traffic accounting, and GDDR writes.
        let refuse = !outlived.is_empty() && PROBE_SHARE_OUTPUTS.load(Ordering::Relaxed) != 2;
        let discarding =
            capture.failed.is_some() || refused.is_some() || unordered.is_some() || refuse;
        // A plan pass whose trace is wanted only if it plans nothing, its plan made: neither
        // analysed nor stored ([`Session::begin_trace_planning`]).
        let park = capture.discard_if_planned && !discarding && self.last_plan.is_some();
        // Which of its barriers its data needs (`crate::barriers`): written out for
        // `TT_PROBE_BARRIERS`, and the rest dropped from its streams unless pruning is off.
        let prune = self.barrier_prune
            && !park
            && !discarding
            && self.units.len() > 1
            && capture.ops.len() > 1;
        let coords: Vec<(u8, u8)> = self
            .units
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        let profiled = self.profiler.is_some();
        // A planned capture's resident (and dropped) tensors are moved in L1, not GDDR: their
        // declarations are not checked against the moves (the L1 half, roadmap).
        let in_l1: std::collections::BTreeSet<crate::graph::TensorId> = match &capture.applied {
            Some(applied) if capture.planned && !discarding => applied
                .plan
                .resident()
                .chain(applied.plan.dropped.iter().copied())
                .filter_map(|t| allocs.get(t))
                .map(crate::graph::TensorId::of)
                .collect(),
            _ => Default::default(),
        };
        let at = std::time::Instant::now();
        let barriers = (!discarding
            && (prune
                || (profiled && !park)
                || checking
                || crate::barriers::probe_dir().is_some()))
        .then(|| {
            crate::startup::timed(crate::startup::Stage::Analyse, || {
                crate::startup::timed(crate::startup::Stage::Barriers, || {
                    crate::barriers::analyse(&capture, &coords, &in_l1)
                })
            })
        });
        analysed += at.elapsed();
        // Under `TT_PROBE_L2_GRAPH=1`, an op whose declared tensor none of its moves reaches, and
        // which names no agent that moves it, is a declaration or a footprint the analysis gets
        // wrong: its barriers are kept, which is safe but costs a replay what pruning saves. A
        // refused planned capture is not checked: its plan stopped applying partway, so the ops
        // before that moved its tensors into L1 and nothing names them, and it is discarded.
        if let (true, Some(a)) = (checking && !discarding, &barriers) {
            let wrong: Vec<String> = a
                .unseen
                .iter()
                .filter(|(k, _)| capture.ops[*k].desc.agent.is_none())
                .map(|(k, t)| {
                    let op = &capture.ops[*k];
                    format!("op {k} `{}` ({}): {t:?}", op.label, op.desc.name)
                })
                .collect();
            assert!(
                wrong.is_empty(),
                "TT_PROBE_L2_GRAPH: declared tensors no move reaches:\n{}",
                wrong.join("\n")
            );
        }
        // In the profile mode, which writes the next op leaves alone (F3's ceiling): set before
        // pruning, which sums them over the ops it merges.
        if let (true, Some(a)) = (profiled, &barriers) {
            for (op, unread) in capture.ops.iter_mut().zip(&a.unread) {
                op.writes_unread = unread
                    .iter()
                    .map(|(&u, &free)| (u, [free as u16, 1]))
                    .collect();
            }
        }
        self.last_prune = None;
        if let (true, Some(a)) = (prune, &barriers) {
            let at = std::time::Instant::now();
            let _span = crate::startup::span(crate::startup::Stage::Analyse);
            let _prune = crate::startup::span(crate::startup::Stage::Prune);
            let keep = crate::barriers::keep_from(a);
            if keep.iter().any(|&k| !k) {
                self.last_prune = Some(crate::barriers::prune(&mut capture, &keep));
            }
            analysed += at.elapsed();
        }
        // What the startup meter keeps of it: the words as captured (each unit's stream and
        // sections before their GDDR addresses are filled in) digested under the probe.
        let streams_digest = (crate::startup::digesting() && !park && !discarding).then(|| {
            let _span = crate::startup::span(crate::startup::Stage::Digest);
            let mut d = crate::startup::Digest::default();
            for (u, uc) in capture.units.iter().enumerate() {
                if uc.stream.is_empty() {
                    continue;
                }
                d.word(u as u32);
                d.words(uc.stream.as_flattened());
                for section in &uc.pending_sections {
                    d.words(section.as_flattened());
                }
            }
            d
        });
        let reject = refused
            .clone()
            .map(TraceError::Planned)
            .or_else(|| unordered.clone().map(TraceError::UnorderedParts))
            .or_else(|| refuse.then_some(TraceError::Outlived(outlived.len())));
        let at = std::time::Instant::now();
        let measured = capture.measured;
        let result = crate::startup::timed(crate::startup::Stage::Store, || {
            self.store_trace(capture, park, reject)
        });
        let stored_in = at.elapsed();
        if let Ok(id) = &result {
            let pass = if park { "plan pass, unstored" } else { pass };
            self.record_trace(
                *id,
                pass,
                captured_ops,
                [analysed, stored_in],
                measured,
                streams_digest,
            );
        }
        if let (Some(a), Ok(id)) = (&barriers, &result) {
            crate::barriers::write_probe(id.0, a);
        }
        if let Some((key, applied)) = cached {
            match (applied, &result) {
                (Some(applied), Ok(_)) => {
                    let new = self.plans.insert(key, applied.clone());
                    if !new.is_some_and(|had| std::sync::Arc::ptr_eq(&had, &applied)) {
                        if let Some((store, name)) = self.stored_plan(key) {
                            store.write(&name, &applied, self.spread_capture);
                        }
                    }
                }
                // The plan holds: the same capture again, some of its tensors elsewhere.
                (Some(applied), Err(TensorError::Trace(TraceError::Outlived(_)))) => {
                    self.plans.insert(key, applied);
                }
                _ => {
                    self.drop_plan(key);
                    // Another graph's: the next process should not try it either. A capture
                    // refused for room says nothing against its plan.
                    if refused.is_some() {
                        if let Some((store, name)) = self.stored_plan(key) {
                            store.forget(&name);
                        }
                    }
                }
            }
        }
        if let (Some(base), Ok(_), None) = (planned_base, &result, &refused) {
            self.planned_base = Some(base);
        }
        if !within {
            match &result {
                // Taken again, it keeps these apart as well.
                Err(TensorError::Trace(TraceError::Outlived(_))) => {
                    self.outlived.0.extend(outlived.iter().map(|o| o.1));
                    self.outlived.1 += 1;
                }
                _ => self.outlived = Default::default(),
            }
            self.end_sharing();
        }
        if result.is_err() {
            for (u, held) in held.iter().enumerate() {
                for &(generation, at) in held {
                    self.units[u].programs.release_held(generation, at);
                }
            }
        }
        result
    }

    /// Keep stored trace `id`'s line for the startup meter (`crate::startup::TraceRecord`): its
    /// footprint, what its end cost and, under the probe, its digest with its programs'.
    fn record_trace(
        &self,
        id: TraceId,
        pass: &'static str,
        ops: usize,
        [analyse, store]: [std::time::Duration; 2],
        measured: crate::startup::Measured,
        streams: Option<crate::startup::Digest>,
    ) {
        let Ok(feet) = self.trace_footprint(id) else {
            return;
        };
        let mut r = crate::startup::TraceRecord {
            trace: id.0,
            pass,
            ops,
            analyse,
            store,
            measured,
            gddr_free: self.dram.as_ref().map_or(0, |d| d.alloc.free_bytes_total()),
            ..Default::default()
        };
        for f in feet.iter().flatten() {
            r.units += 1;
            let entries = u64::from(f.stream.entries);
            r.entries += entries;
            r.entries_max = r.entries_max.max(entries);
            r.padding += u64::from(f.stream.padding);
            r.top_level += u64::from(f.top_level_entries);
            r.gddr_bytes += f.gddr_bytes;
            r.gddr_max = r.gddr_max.max(f.gddr_bytes);
            r.program_store_bytes += f.program_store_bytes;
            r.programs_max = r.programs_max.max(f.programs);
            r.copy_bytes += f.stream_restore_bytes;
            r.copy_bytes_max = r.copy_bytes_max.max(f.stream_restore_bytes);
        }
        if let Some(t) = self.traces.get(&id.0) {
            for ut in t.units.iter().flatten() {
                let channels = ut
                    .calls
                    .iter()
                    .map(|c| c[0])
                    .collect::<std::collections::BTreeSet<_>>()
                    .len();
                r.pieced_units += usize::from(channels > 1);
                r.channels_max = r.channels_max.max(channels);
                r.store_pieces_max = r.store_pieces_max.max(ut.program_store.len());
                r.segments_max = r.segments_max.max(ut.program_segments);
            }
        }
        r.digest = streams.map(|mut d| {
            let _span = crate::startup::span(crate::startup::Stage::Digest);
            if let Some(t) = self.traces.get(&id.0) {
                for (u, ut) in t.units.iter().enumerate() {
                    let Some(ut) = ut else { continue };
                    d.word(u as u32);
                    for (at, words, _) in ut.programs.iter().chain(&ut.stream_programs) {
                        d.word(*at as u32);
                        d.words(words);
                    }
                }
            }
            d.0
        });
        crate::startup::trace_record(r);
    }

    /// The capture's run waited for and, unless `park`, each unit's stream stored
    /// ([`Session::store_stream`]) with its programs. A parked capture (a plan pass's whose plan is
    /// made, [`Session::begin_trace_planning`]) is checked as any, then kept unstored: it holds
    /// what a stored trace holds (its programs, its deferred frees, its pool) until released, as
    /// the stored trace did, so what is captured after its release is laid out as before. If
    /// `reject` is `Some`, the capture's preconditions are still checked in exact precedence order
    /// (`sync`, `Stale`, `failed`, `IntoRegion`, `Empty`) and then `reject` is returned without
    /// computing stamps, traffic, or writing to GDDR.
    fn store_trace(
        &mut self,
        capture: trace::Capture,
        park: bool,
        reject: Option<TraceError>,
    ) -> Result<TraceId, TensorError> {
        let synced = crate::startup::timed(crate::startup::Stage::Drain, || self.sync());
        let trace::Capture {
            epoch,
            barriers,
            units,
            freed,
            mut ops,
            failed,
            scattered,
            crowded,
            region_base,
            pool,
            within,
            ..
        } = capture;
        let mut scratch = pool.own.clone();
        pool.used.iter().for_each(|r| scratch.add(r));
        // What the capture deferred is the session's to give back now.
        let give_back = |s: &mut Self, freed: Vec<tensor::Placement>| {
            for p in freed {
                let _ = s.free_placement(p);
            }
            if let Ok(d) = s.dram_state() {
                let pool = pool.own.iter().chain(pool.exchanged.iter().copied());
                d.alloc.free_ranges(pool);
            }
        };
        if let Err(e) = synced {
            give_back(self, freed);
            return Err(e);
        }
        let lost = self.lost.as_ref().filter(|(at, _)| *at >= epoch);
        let lost = lost.map(|(_, why)| why.clone());
        let stale = epoch != self.epoch;
        if let Some(e) = trace::refusal(stale, lost, failed, [scattered, crowded]) {
            give_back(self, freed);
            return Err(e);
        }
        // With a persistent region, every op planned below it: what a replay leaves there
        // survives the op.
        if let Some(base) = region_base {
            let over = ops
                .iter()
                .enumerate()
                .find(|(_, op)| op.l1_top == 0 || op.l1_top > base);
            if let Some((k, op)) = over {
                let e = TraceError::IntoRegion {
                    op: k,
                    label: op.label,
                    what: op.what,
                    top: op.l1_top,
                    base,
                };
                give_back(self, freed);
                return Err(e.into());
            }
        }
        if units.iter().all(|u| u.stream.is_empty()) {
            give_back(self, freed);
            return Err(TraceError::Empty.into());
        }
        if let Some(err) = reject {
            give_back(self, freed);
            return Err(err.into());
        }
        let _encode = crate::startup::span(crate::startup::Stage::Encode);
        // What each op could stamp in each detail of the profile mode, on its busiest unit: what
        // sizes a profiled replay's window (`profile_mode`).
        // Each unit's calls found by halves, not by a scan of them all a call
        // (with Qwen4's chunks that scan was most of the store's 11 s of host work a card).
        let calls: Vec<trace::CallIndex> = units.iter().map(trace::CallIndex::of).collect();
        // Each op's alone, so in parallel.
        if !park {
            let stamps = crate::barriers::parallel_map(&ops, |op| {
                let mut most = [0u32; crate::profile_mode::DETAILS];
                let mut over = [0u32; crate::profile_mode::DETAILS];
                for ((uc, calls), range) in units.iter().zip(&calls).zip(&op.entries) {
                    let s = op_stamps(uc, calls, range.clone());
                    most = core::array::from_fn(|d| most[d].max(s[d]));
                    over = core::array::from_fn(|d| {
                        over[d] + u32::from(crate::profile_mode::outruns_a_window(s[d]))
                    });
                }
                (most, over)
            });
            for (op, (most, over)) in ops.iter_mut().zip(stamps) {
                op.stamps = most;
                op.stamps_over = over;
            }
        }
        // In the profile mode, each unit's barriers in the order it runs them, so its stamps can be
        // told apart op by op.
        let unit_barriers = match self.profiler {
            Some(_) => units
                .iter()
                .enumerate()
                .map(|(u, uc)| unit_barriers(uc, u, &ops))
                .collect(),
            None => Vec::new(),
        };
        // In the profile mode, what each op moves through GDDR: its records expanded on the host,
        // as the movers expand them. The streams are not kept once stored.
        if self.profiler.is_some() || self.count_trace_bytes {
            let tiles: Vec<(u32, u32)> = self
                .units
                .iter()
                .map(|u| (u32::from(u.tile.x()), u32::from(u.tile.y())))
                .collect();
            // Lists read ahead that lie inside another op's entries (a list moved to before a
            // unit's arrival, `Session::set_read_ahead_early`): their op's, not the holder's.
            let moved: Vec<(usize, usize, core::ops::Range<usize>)> = ops
                .iter()
                .enumerate()
                .flat_map(|(k, op)| {
                    op.ahead
                        .iter()
                        .filter(|(u, r)| {
                            let own = &op.entries[*u];
                            !(own.start <= r.start && r.end <= own.end)
                        })
                        .map(move |(u, r)| (k, *u, r.clone()))
                })
                .collect();
            let mut sources = crate::profile_mode::traffic::Sources::default();
            for (k, op) in ops.iter_mut().enumerate() {
                let mut per_unit = vec![crate::profile_mode::OpBytes::default(); units.len()];
                let mut touched = crate::profile_mode::Touched::default();
                for (u, ((uc, range), own)) in
                    units.iter().zip(&op.entries).zip(&mut per_unit).enumerate()
                {
                    touched.unit = u;
                    let mut holes: Vec<&core::ops::Range<usize>> = moved
                        .iter()
                        .filter(|(j, v, r)| {
                            *j != k && *v == u && range.start <= r.start && r.end <= range.end
                        })
                        .map(|(.., r)| r)
                        .collect();
                    holes.sort_by_key(|r| r.start);
                    let mut from = range.start;
                    for r in holes {
                        op_bytes(uc, &calls[u], from..r.start, tiles[u], &mut touched, own);
                        from = r.end;
                    }
                    op_bytes(uc, &calls[u], from..range.end, tiles[u], &mut touched, own);
                }
                // What its lists read ahead is its own too: counted again only where a list
                // lies outside its entries (moved to before the ops it runs under).
                for (u, r) in &op.ahead {
                    let mut ahead = crate::profile_mode::OpBytes::default();
                    // A list inside its entries has been seen with them.
                    let own = &op.entries[*u];
                    let inside = own.start <= r.start && r.end <= own.end;
                    let mut seen = crate::profile_mode::Touched::default();
                    touched.unit = *u;
                    op_bytes(
                        &units[*u],
                        &calls[*u],
                        r.clone(),
                        tiles[*u],
                        if inside { &mut seen } else { &mut touched },
                        &mut ahead,
                    );
                    if !inside {
                        per_unit[*u].add(&ahead);
                    }
                    per_unit[*u].ahead += ahead.read;
                    per_unit[*u].ahead_reads += ahead.reads;
                    for (o, a) in per_unit[*u]
                        .ahead_channel_reads
                        .iter_mut()
                        .zip(ahead.channel_reads)
                    {
                        *o += a;
                    }
                    let own = &mut per_unit[*u].ahead_endpoint;
                    for (o, a) in own.iter_mut().zip(&ahead.endpoint) {
                        for (o, a) in o.iter_mut().zip(a) {
                            *o += a;
                        }
                    }
                }
                for (u, b) in per_unit.into_iter().enumerate() {
                    op.bytes.add(&b);
                    if b != crate::profile_mode::OpBytes::default() {
                        op.unit_bytes.push((u as u16, b));
                    }
                }
                op.reuse = touched.reuse();
                sources.op(&touched, &op.bytes);
                op.distinct = touched.distinct();
            }
            // What was given back by the end of the capture: freed, or in its pool.
            let channels: Vec<u64> = match self.dram_state() {
                Ok(d) => d.alloc.channel_indices().map(u64::from).collect(),
                Err(_) => Vec::new(),
            };
            let given_back = freed
                .iter()
                .flat_map(|p| p.extents())
                .map(|(c, at, len)| (u64::from(c) << 40 | at, len))
                .chain(
                    (scratch.iter().chain(pool.exchanged.iter().copied()))
                        .map(|(i, at, len)| (channels[i] << 40 | at, len)),
                )
                .map(|(at, len)| (at, at + len))
                .collect();
            let made_by = sources.made_by();
            for ((op, traffic), made_by) in
                ops.iter_mut().zip(sources.finish(given_back)).zip(made_by)
            {
                op.traffic = traffic;
                op.made_by = made_by;
            }
        }
        if park {
            let held = units.into_iter().map(|u| u.held_programs).collect();
            let free_at_end = self.dram_state()?.alloc.snapshot();
            let id = self.next_trace;
            self.next_trace += 1;
            self.traces.insert(
                id,
                trace::Trace {
                    epoch,
                    units: (0..self.units.len()).map(|_| None).collect(),
                    barriers,
                    free_at_end,
                    freed,
                    scratch,
                    exchanged: pool.exchanged,
                    within,
                    ops,
                    unit_barriers,
                    unstored: Some(held),
                    store_landed: true,
                },
            );
            return Ok(TraceId(id));
        }
        let mut stored: Vec<Option<trace::UnitTrace>> = Vec::with_capacity(units.len());
        let mut failure = None;
        // Each unit's kernel generations in the capture, taken before its regions' uploads are
        // queued.
        let generations: Vec<u32> = units
            .iter()
            .enumerate()
            .map(|(u, uc)| match self.units[u].resident.as_ref() {
                Some(r) if !uc.stream.is_empty() => r.generation().wrapping_sub(uc.generation_base),
                _ => 0,
            })
            .collect();
        let mut pending = PendingStore::default();
        for (u, uc) in units.into_iter().enumerate() {
            if uc.stream.is_empty() {
                stored.push(None);
                continue;
            }
            if uc.program_segments > 0 {
                match self.store_segmented(u, uc, generations[u], &mut pending) {
                    Ok(t) => stored.push(Some(t)),
                    Err(e) => {
                        failure = Some(e);
                        break;
                    }
                }
                continue;
            }
            match self.store_stream(u, uc, generations[u], &mut pending) {
                Ok(mut t) => {
                    // The words of every program it holds, resident now (protected since the
                    // capture took them): what a replay restores.
                    let cache = &self.units[u].programs;
                    let mut seen = std::collections::BTreeSet::new();
                    for &(generation, at) in &t.held_programs {
                        if generation == cache.generation() && seen.insert(at) {
                            let (words, hash) = cache
                                .resident_at(at)
                                .expect("a capture's programs stay until it ends");
                            t.programs.push((at, words, hash));
                        }
                    }
                    t.restored = Some((cache.generation(), cache.changes()));
                    if let Err(e) = self.store_programs(u, &mut t, &mut pending) {
                        if self.staging_busy {
                            let _ = self.sync();
                        }
                        if let Ok(d) = self.dram_state() {
                            for p in &t.stream {
                                d.alloc.free(p);
                            }
                        }
                        failure = Some(e);
                        break;
                    }
                    stored.push(Some(t))
                }
                Err(e) => {
                    failure = Some(e);
                    break;
                }
            }
        }
        if failure.is_none() {
            if let Err(e) = self.flush_trace_writes(&mut pending) {
                failure = Some(e);
            }
        }
        if let Some(e) = failure {
            if self.staging_busy {
                let _ = self.sync();
            }
            for t in stored.into_iter().flatten() {
                if let Ok(d) = self.dram_state() {
                    for p in t.stream.iter().chain(&t.program_store) {
                        d.alloc.free(p);
                    }
                }
            }
            give_back(self, freed);
            return Err(e);
        }
        let free_at_end = self.dram_state()?.alloc.snapshot();
        let id = self.next_trace;
        self.next_trace += 1;
        self.traces.insert(
            id,
            trace::Trace {
                epoch,
                units: stored,
                barriers,
                free_at_end,
                freed,
                scratch,
                exchanged: pool.exchanged,
                within,
                ops,
                unit_barriers,
                unstored: None,
                store_landed: false,
            },
        );
        Ok(TraceId(id))
    }

    /// Room for `end` bytes of unit `u`'s stored trace (its stream and sections, or its program
    /// store): one region on the unit's own channel where one fits (as before), else pieces, each
    /// ending at one of `cuts` (ascending; `end` among them) and at most [`TRACE_PIECE_BYTES`] long
    /// where a cut allows, on the channels in turn from the unit's own, so that no one channel's
    /// largest free run bounds a trace (a stream is one contiguous region on channel `u % 8`
    /// otherwise: Qwen4's 1,024-row chunk was refused with 2.8x its size free there). Each piece:
    /// its placement and the region offsets `[start, end)` it holds. A refusal frees what it took
    /// and is the unit's own channel's refusal, which names its free map.
    fn place_pieces(
        &mut self,
        u: usize,
        end: u64,
        cuts: &[u64],
    ) -> Result<Vec<(tensor::Placement, u64, u64)>, TensorError> {
        let most = self.trace_piece_bytes;
        let d = self.dram_state()?;
        let n = d.alloc.channel_count();
        let home = u % n;
        let refused = match most {
            Some(_) => None,
            None => match d.alloc.alloc_on(home, end) {
                Ok(p) => return Ok(vec![(p, 0, end)]),
                Err(e) => Some(e),
            },
        };
        let most = most.unwrap_or(TRACE_PIECE_BYTES).max(1);
        let mut pieces: Vec<(tensor::Placement, u64, u64)> = Vec::new();
        let (mut start, mut next) = (0u64, 0usize);
        while start < end {
            // The longest piece a cut allows within `most`, then shorter ones by halves, down to
            // the next cut whatever its length.
            let first = cuts.partition_point(|&c| c <= start);
            let mut tries = Vec::new();
            let mut room = most;
            loop {
                let last = cuts.partition_point(|&c| c <= start + room);
                let e = cuts[last.max(first + 1) - 1];
                if tries.last() != Some(&e) {
                    tries.push(e);
                }
                if last <= first + 1 {
                    break;
                }
                room /= 2;
            }
            let placed = tries.iter().find_map(|&e| {
                (0..n).find_map(|i| {
                    let c = (home + next + i) % n;
                    d.alloc.alloc_on(c, e - start).ok().map(|p| (p, e, i))
                })
            });
            match placed {
                Some((p, e, i)) => {
                    pieces.push((p, start, e));
                    next += i + 1;
                    start = e;
                }
                None => {
                    for (p, ..) in &pieces {
                        d.alloc.free(p);
                    }
                    return Err(refused.unwrap_or_else(|| {
                        TensorError::Shape(format!(
                            "no channel has room for a {}-byte piece of a stored trace",
                            tries.last().copied().unwrap_or(end) - start
                        ))
                    }));
                }
            }
        }
        Ok(pieces)
    }

    /// Unit `u`'s captured stream and its packets' sections, laid out for
    /// streaming and written to GDDR in one region: the stream first, then each
    /// section from a 64-byte boundary (what a mover's chunk read needs,
    /// `tt_isa::dram::ALIGN`), each `PAIR_CALL` given its sections' offsets. One
    /// allocation and one write a unit, rather than a whole slot and a write for
    /// each section.
    ///
    /// **Written by the card's DMA where there is a staging ring**: the
    /// region is encoded straight into the ring ([`trace::encode_region`]) and left in `pending`, which
    /// [`Session::flush_trace_writes`] queues as one upload; a replay's `CALL`s come after its
    /// barrier. Through the BAR (0.14 GB/s on this host, run `1796678205`) only without one.
    /// `generations` is the unit's kernel generations in the capture, taken before any of it
    /// was queued.
    fn store_stream(
        &mut self,
        u: usize,
        mut uc: trace::UnitCapture,
        generations: u32,
        pending: &mut PendingStore,
    ) -> Result<trace::UnitTrace, TensorError> {
        use tt_isa::dm::ENTRY_BYTES;
        debug_assert_eq!(uc.pending_sections.len(), 2 * uc.pair_calls.len());
        trace::compress_unit_capture(&mut uc);
        let align = |bytes: u64| bytes.next_multiple_of(tt_isa::dram::ALIGN);
        let top = trace::chunked_len(&uc.stream);
        let mut offsets = Vec::with_capacity(uc.pending_sections.len());
        let mut end = align(top as u64 * ENTRY_BYTES);
        for section in &uc.pending_sections {
            offsets.push(end);
            end = align(end + section.len() as u64 * ENTRY_BYTES);
        }
        // Each unit's on its own channel where it fits, so the movers' reads of their streams
        // spread out; else in pieces (`place_pieces`): the stream cut between chunks, a section
        // never cut.
        let chunk_bytes = tt_isa::dm::TRACE_CHUNK_ENTRIES as u64 * ENTRY_BYTES;
        let stream_bytes = top as u64 * ENTRY_BYTES;
        let mut cuts: Vec<u64> = (1..)
            .map(|k| k * chunk_bytes)
            .take_while(|&c| c < stream_bytes)
            .chain(offsets.iter().copied())
            .chain([end])
            .collect();
        cuts.sort_unstable();
        cuts.dedup();
        let pieces = self.place_pieces(u, end, &cuts)?;
        if pieces.len() > 1 {
            return self.store_stream_pieces(u, uc, generations, pending, pieces, offsets, top);
        }
        let region = pieces.into_iter().next().expect("one piece").0;
        let range = region.region().expect("a one-channel placement");
        let (channel, base) = (range.channel().index() as u32, range.offset());
        let len = range.len() as usize;
        let mut composition = trace::Composition::of(&uc.stream, top);
        composition.add(&uc.sections_composition);
        let top_level_padding = (top - uc.stream.len()) as u32;
        let closing_entries = uc.closing;
        let program_segments = uc.program_segments;
        let barriers = barrier_entries(&uc.stream);
        let held_programs = std::mem::take(&mut uc.held_programs);
        let sections = std::mem::take(&mut uc.sections);
        let dma = len <= HOST_DMA_STAGING && self.staging().is_some();
        let wrote: Result<(), TensorError> = if dma {
            (|| {
                if self.staging_at.next_multiple_of(64) + len > HOST_DMA_STAGING {
                    // The ring wraps: what is encoded in it goes first.
                    self.flush_trace_writes(pending)?;
                }
                let at = self.staging_region_aligned(len)?;
                let host_noc = self.staging().expect("checked above").noc_address();
                pending.encodes.push(StagedEncode::Single {
                    uc,
                    channel,
                    base,
                    offsets,
                    at,
                    len,
                });
                pending.runs.push(tensor::HostBytes {
                    channel,
                    offset: base,
                    len: len as u64,
                    host: host_noc + at as u64,
                });
                pending.placements.push(region.clone());
                Ok(())
            })()
        } else {
            let written = crate::startup::span(crate::startup::Stage::StreamWrite);
            written.bytes(len as u64);
            let mut bytes = vec![0u8; len];
            trace::encode_region(&uc, &|at| (channel, base + at), &offsets, &mut bytes);
            let Session { dev, dram, .. } = self;
            let d = dram.as_mut().expect("checked at the capture's start");
            dev.dram_write(&d.w4, range, &bytes).map_err(Into::into)
        };
        if let Err(e) = wrote {
            if self.staging_busy {
                let _ = self.sync();
            }
            if let Ok(d) = self.dram_state() {
                d.alloc.free(&region);
            }
            return Err(e);
        }
        Ok(trace::UnitTrace {
            calls: vec![[channel, base as u32, top as u32]],
            generations,
            held_programs,
            programs: Vec::new(),
            program_store: Vec::new(),
            restore_reads: Vec::new(),
            restored: None,
            stream_programs: Vec::new(),
            stream_copies: Vec::new(),
            program_segments,
            walked: None,
            settled: None,
            transitions: Vec::new(),
            sections,
            composition,
            top_level_entries: top as u32,
            top_level_padding,
            closing_entries,
            gddr_bytes: range.len(),
            barriers,
            stream: vec![region],
        })
    }

    /// [`Session::store_stream`]'s region in `pieces` (`Session::place_pieces`): encoded once on
    /// the host, each `PAIR_CALL` naming its sections' pieces, and each piece written where it
    /// lies (through the staging ring where the whole fits it); a `CALL` for each piece that
    /// holds stream entries.
    #[allow(clippy::too_many_arguments)]
    fn store_stream_pieces(
        &mut self,
        u: usize,
        mut uc: trace::UnitCapture,
        generations: u32,
        pending: &mut PendingStore,
        pieces: Vec<(tensor::Placement, u64, u64)>,
        offsets: Vec<u64>,
        top: usize,
    ) -> Result<trace::UnitTrace, TensorError> {
        use tt_isa::dm::ENTRY_BYTES;
        let at: Vec<(u32, u64, u64, u64)> = pieces
            .iter()
            .map(|(p, start, end)| {
                let r = p.region().expect("a one-channel placement");
                (r.channel().index() as u32, r.offset(), *start, *end)
            })
            .collect();
        let end = at.last().map_or(0, |&(.., e)| e);
        let stream_bytes = top as u64 * ENTRY_BYTES;
        let calls = at
            .iter()
            .filter(|&&(_, _, start, _)| start < stream_bytes)
            .map(|&(channel, base, start, e)| {
                let entries = (e.min(stream_bytes) - start) / ENTRY_BYTES;
                [channel, base as u32, entries as u32]
            })
            .collect();
        let mut composition = trace::Composition::of(&uc.stream, top);
        composition.add(&uc.sections_composition);
        let top_level_padding = (top - uc.stream.len()) as u32;
        let closing_entries = uc.closing;
        let program_segments = uc.program_segments;
        let barriers = barrier_entries(&uc.stream);
        let held_programs = std::mem::take(&mut uc.held_programs);
        let sections = std::mem::take(&mut uc.sections);
        let gddr_bytes = pieces
            .iter()
            .map(|(p, ..)| p.region().map_or(0, |r| r.len()))
            .sum();
        let align = tt_isa::dram::ALIGN as usize;
        let from_zero = pieces.iter().fold(0usize, |acc, (p, ..)| {
            acc.next_multiple_of(align)
                + p.region().expect("a one-channel placement").len() as usize
        });
        let all_staged = from_zero <= HOST_DMA_STAGING && self.staging().is_some();
        let wrote: Result<(), TensorError> = if all_staged {
            (|| {
                let sim = pieces.iter().fold(self.staging_at, |acc, (p, ..)| {
                    acc.next_multiple_of(align)
                        + p.region().expect("a one-channel placement").len() as usize
                });
                if sim > HOST_DMA_STAGING {
                    // Wrap cleanly to 0 before carving so every piece in this unit lies in
                    // strictly increasing staging order within one window.
                    self.flush_trace_writes(pending)?;
                    if self.staging_busy {
                        self.sync()?;
                    }
                    self.staging_at = 0;
                }
                let host_noc = self.staging().expect("checked above").noc_address();
                let mut dests = Vec::with_capacity(pieces.len());
                for ((p, start, e), &(channel, base, ..)) in pieces.iter().zip(&at) {
                    let piece_len = p.region().expect("a one-channel placement").len() as usize;
                    let staging_at = self.staging_region_aligned(piece_len)?;
                    dests.push((*start as usize, *e as usize, staging_at, piece_len));
                    pending.runs.push(tensor::HostBytes {
                        channel,
                        offset: base,
                        len: piece_len as u64,
                        host: host_noc + staging_at as u64,
                    });
                    pending.placements.push(p.clone());
                }
                pending.encodes.push(StagedEncode::Pieces {
                    uc,
                    at_map: at,
                    offsets,
                    end: end as usize,
                    dests,
                });
                Ok(())
            })()
        } else {
            let place = |off: u64| {
                let &(channel, base, start, _) = at
                    .iter()
                    .find(|&&(_, _, s, e)| s <= off && off < e)
                    .expect("every offset in a piece");
                (channel, base + off - start)
            };
            let mut bytes = vec![0u8; end as usize];
            trace::encode_region(&uc, &place, &offsets, &mut bytes);
            let written = crate::startup::span(crate::startup::Stage::StreamWrite);
            written.bytes(end);
            let mut result: Result<(), TensorError> = Ok(());
            for ((p, start, e), &(channel, base, ..)) in pieces.iter().zip(&at) {
                let range = p.region().expect("a one-channel placement");
                let piece_len = range.len() as usize;
                let src = &bytes[*start as usize..*e as usize];
                let dma = piece_len <= HOST_DMA_STAGING && self.staging().is_some();
                result = if dma {
                    (|| {
                        if self.staging_at.next_multiple_of(64) + piece_len > HOST_DMA_STAGING {
                            self.flush_trace_writes(pending)?;
                        }
                        let staging_at = self.staging_region_aligned(piece_len)?;
                        let host = self.staging().expect("checked above");
                        host.with_bytes(&mut |buf| {
                            buf[staging_at..staging_at + src.len()].copy_from_slice(src);
                            buf[staging_at + src.len()..staging_at + piece_len].fill(0);
                        });
                        pending.runs.push(tensor::HostBytes {
                            channel,
                            offset: base,
                            len: piece_len as u64,
                            host: host.noc_address() + staging_at as u64,
                        });
                        pending.placements.push(p.clone());
                        Ok(())
                    })()
                } else {
                    let Session { dev, dram, .. } = self;
                    let d = dram.as_mut().expect("checked at the capture's start");
                    if src.len() == piece_len {
                        dev.dram_write(&d.w4, range, src).map_err(Into::into)
                    } else {
                        let mut piece = vec![0u8; piece_len];
                        piece[..src.len()].copy_from_slice(src);
                        dev.dram_write(&d.w4, range, &piece).map_err(Into::into)
                    }
                };
                if result.is_err() {
                    break;
                }
            }
            result
        };
        if let Err(e) = wrote {
            if self.staging_busy {
                let _ = self.sync();
            }
            if let Ok(d) = self.dram_state() {
                for (p, ..) in &pieces {
                    d.alloc.free(p);
                }
            }
            return Err(e);
        }
        let _ = u;
        Ok(trace::UnitTrace {
            calls,
            generations,
            held_programs,
            programs: Vec::new(),
            program_store: Vec::new(),
            restore_reads: Vec::new(),
            restored: None,
            stream_programs: Vec::new(),
            stream_copies: Vec::new(),
            program_segments,
            walked: None,
            settled: None,
            transitions: Vec::new(),
            sections,
            composition,
            top_level_entries: top as u32,
            top_level_padding,
            closing_entries,
            gddr_bytes,
            barriers,
            stream: pieces.into_iter().map(|(p, ..)| p).collect(),
        })
    }

    /// Encode every deferred unit stream in `encodes` into its pre-carved disjoint slice(s) of
    /// the staging ring, in parallel across CPU cores when substantial.
    fn encode_pending(&mut self, encodes: &mut Vec<StagedEncode>) {
        if encodes.is_empty() {
            return;
        }
        let tasks = std::mem::take(encodes);
        let total_bytes: u64 = tasks
            .iter()
            .map(|t| match t {
                StagedEncode::Single { len, .. } => *len as u64,
                StagedEncode::Pieces { end, .. } => *end as u64,
            })
            .sum();
        let written = crate::startup::span(crate::startup::Stage::StreamWrite);
        written.bytes(total_bytes);
        let flip = PROBE_FLIP_STAGED.load(std::sync::atomic::Ordering::Relaxed);
        let host = self
            .staging()
            .expect("staged encodes are only queued with DMA staging");
        host.with_bytes(&mut |buf| {
            enum Work<'a> {
                Single {
                    uc: &'a trace::UnitCapture,
                    channel: u32,
                    base: u64,
                    offsets: &'a [u64],
                    dst: &'a mut [u8],
                },
                Pieces {
                    uc: &'a trace::UnitCapture,
                    at_map: &'a [(u32, u64, u64, u64)],
                    offsets: &'a [u64],
                    end: usize,
                    dests: Vec<(usize, usize, &'a mut [u8])>,
                },
            }
            let mut rest: &mut [u8] = buf;
            let mut cursor = 0usize;
            let mut work: Vec<Work<'_>> = Vec::with_capacity(tasks.len());
            for task in &tasks {
                match task {
                    StagedEncode::Single {
                        uc,
                        channel,
                        base,
                        offsets,
                        at,
                        len,
                    } => {
                        let skip = at - cursor;
                        let (_, after) = rest.split_at_mut(skip);
                        let (dst, tail) = after.split_at_mut(*len);
                        work.push(Work::Single {
                            uc,
                            channel: *channel,
                            base: *base,
                            offsets,
                            dst,
                        });
                        rest = tail;
                        cursor = at + len;
                    }
                    StagedEncode::Pieces {
                        uc,
                        at_map,
                        offsets,
                        end,
                        dests,
                    } => {
                        let mut slices = Vec::with_capacity(dests.len());
                        for &(start, e, at, len) in dests {
                            let skip = at - cursor;
                            let (_, after) = rest.split_at_mut(skip);
                            let (dst, tail) = after.split_at_mut(len);
                            slices.push((start, e, dst));
                            rest = tail;
                            cursor = at + len;
                        }
                        work.push(Work::Pieces {
                            uc,
                            at_map,
                            offsets,
                            end: *end,
                            dests: slices,
                        });
                    }
                }
            }
            let run = |item: Work<'_>| match item {
                Work::Single {
                    uc,
                    channel,
                    base,
                    offsets,
                    dst,
                } => {
                    trace::encode_region(uc, &|off| (channel, base + off), offsets, dst);
                    if flip && !dst.is_empty() {
                        dst[0] ^= 0x80;
                    }
                }
                Work::Pieces {
                    uc,
                    at_map,
                    offsets,
                    end,
                    dests,
                } => {
                    let place = |off: u64| {
                        let &(channel, base, start, _) = at_map
                            .iter()
                            .find(|&&(_, _, s, e)| s <= off && off < e)
                            .expect("every offset in a piece");
                        (channel, base + off - start)
                    };
                    let mut bytes = vec![0u8; end];
                    trace::encode_region(uc, &place, offsets, &mut bytes);
                    for (start, e, dst) in dests {
                        let src = &bytes[start..e];
                        dst[..src.len()].copy_from_slice(src);
                        dst[src.len()..].fill(0);
                    }
                }
            };
            let threads = if work.len() > 1 && total_bytes >= (64 << 10) {
                std::thread::available_parallelism()
                    .map(usize::from)
                    .unwrap_or(1)
                    .min(work.len())
            } else {
                1
            };
            if threads <= 1 {
                for item in work {
                    run(item);
                }
            } else {
                let queue = std::sync::Mutex::new(work.into_iter());
                std::thread::scope(|scope| {
                    for _ in 0..threads {
                        scope.spawn(|| {
                            while let Some(item) = queue.lock().unwrap().next() {
                                run(item);
                            }
                        });
                    }
                });
            }
        });
    }

    /// Queue what [`Session::store_stream`] and [`Session::store_program_words`] left in the
    /// staging ring: encode any deferred unit streams in parallel first, then queue one upload of
    /// every region by the card ([`tensor::host_bytes_upload_jobs`]), behind what is queued, with
    /// a barrier after it, as any upload. Nothing waits; the ring syncs only when it wraps onto it.
    fn flush_trace_writes(&mut self, pending: &mut PendingStore) -> Result<(), TensorError> {
        self.encode_pending(&mut pending.encodes);
        if pending.runs.is_empty() {
            return Ok(());
        }
        let runs = std::mem::take(&mut pending.runs);
        let placements = std::mem::take(&mut pending.placements);
        let pieces: u64 = runs
            .iter()
            .map(|r| r.len.div_ceil(tensor::HOST_BYTES_PIECE))
            .sum();
        let units = self.spread_for(pieces as usize);
        let jobs = tensor::host_bytes_upload_jobs(&runs, units);
        self.staging_busy = true;
        // From host memory, which is no tensor: the regions are only written.
        let desc = crate::graph::OpDesc::placed("store trace", [], placements.iter());
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)
    }

    /// Run trace `id` again: one `CALL` entry on each unit's mover
    /// (`tt_isa::dm::op::CALL`), queued like any op. Between replays,
    /// [`Session::write`] puts new values into the tensors it reads.
    pub fn replay(&mut self, id: TraceId) -> Result<(), TensorError> {
        let start = self.mark();
        let r = self.replay_inner(id);
        self.stage(HostStage::Replay, start);
        r
    }

    fn replay_inner(&mut self, id: TraceId) -> Result<(), TensorError> {
        if self.capture.is_some() {
            return Err(TraceError::Capturing.into());
        }
        if !self.batching {
            return Err(TraceError::NotBatching.into());
        }
        match self.traces.get(&id.0) {
            None => return Err(TraceError::Unknown(id.0).into()),
            Some(t) if t.unstored.is_some() => {
                return Err(TensorError::Shape(format!(
                    "trace {} is a plan pass's, kept unstored once its plan was made \
                     (`Session::begin_trace_planning`): it is only to be released",
                    id.0
                )))
            }
            Some(_) => {}
        }
        // The profile mode's: the host's time so far, to tell this replay's from it.
        let began = self
            .profiler
            .is_some()
            .then(|| (std::time::Instant::now(), self.host.clone()));
        let mut lead: Option<(std::time::Instant, HostTimes)> = None;
        self.reloads.clear();
        // A constant's twin written since (an input the host wrote): its new row packed first.
        let twins = self.mark();
        self.refresh_twins()?;
        self.stage(HostStage::ReplayTwins, twins);
        // A mover stopped since (a failed list) starts here, which moves the
        // epoch on as well.
        let check = self.mark();
        for u in 0..self.units.len() {
            self.ensure_unit(u)?;
        }
        self.stage(HostStage::ReplayEnsure, check);
        let queued = self.units[0].lists;
        let t = &self.traces[&id.0];
        if t.epoch != self.epoch {
            return Err(TraceError::Stale.into());
        }
        // A tensor a refused capture's caller still holds would be written over, with nothing said.
        let probing = PROBE_SHARE_OUTPUTS.load(Ordering::Relaxed) == 2;
        if !self.left_in_scratch.is_empty() && !probing {
            return Err(TensorError::Shape(format!(
                "trace {} replayed while {} tensors of refused captures, still held, lie in the traces' \
                 scratch: drop them first, or make what is kept under `Session::keep_past_capture`",
                id.0,
                self.left_in_scratch.len()
            )));
        }
        // A paused capture's tensors may lie in this trace's scratch.
        if self.lent && !t.within && !self.paused_protected.is_empty() {
            return Err(TensorError::Shape(format!(
                "trace {} replayed while a capture is paused that shares its scratch",
                id.0
            )));
        }
        let calls: Vec<Option<(Vec<[u32; 3]>, u32)>> = t
            .units
            .iter()
            .map(|ut| ut.as_ref().map(|ut| (ut.calls.clone(), ut.generations)))
            .collect();
        let barriers = t.barriers;
        let restored = (self.mover_restored_bytes, self.restored_bytes);
        let runs: Vec<bool> = calls.iter().map(Option::is_some).collect();
        let mut records: Vec<Records> = runs.iter().map(|_| Records::Walked(None)).collect();
        self.unit_records = [0; 3];
        let first = (began.is_some(), queued, &mut lead);
        let queued = self.queue_replay(id, calls, &mut records, check, first);
        if queued.is_err() {
            // A unit whose first programs were queued on a kept or moved record that was never put
            // back: walked now, as if it had been.
            for (u, r) in records.iter().enumerate() {
                if matches!(r, Records::Kept | Records::Moved(..)) {
                    self.record_first_programs(u, id);
                }
            }
        }
        let window = queued?;
        // The arrivals the capture counted: each captured barrier's units.
        self.barriers = self.barriers.wrapping_add(barriers);
        if barriers > 0 {
            let target = self.barriers;
            for (unit, ran) in self.units.iter_mut().zip(runs) {
                if ran {
                    unit.barrier_seen = target;
                }
            }
        }
        if window {
            // Profiled, a replay is timed alone, as an eager op is.
            let start = std::time::Instant::now();
            self.profile_drain_time = std::time::Duration::ZERO;
            let host = Box::new(self.replay_host(id, began, lead, start));
            if self.defer_sync {
                self.deferred = Some(Deferred::Replay {
                    start,
                    restored,
                    host,
                });
                return Ok(());
            }
            self.finish_replay(start, restored, host)?;
        }
        Ok(())
    }

    /// Queue trace `id`'s replay on every unit that has a call: its first programs put back, the
    /// catch-ups, the `CALL`s, then what the caches will hold. Whether the profile mode stamps it.
    fn queue_replay(
        &mut self,
        id: TraceId,
        calls: Vec<Option<(Vec<[u32; 3]>, u32)>>,
        records: &mut [Records],
        check: (std::time::Instant, tt_device::Traffic),
        (profiled, queued, lead): (bool, u64, &mut Option<(std::time::Instant, HostTimes)>),
    ) -> Result<bool, TensorError> {
        // Its first replay: every unit that runs it waits for the ops before it first, the trace's
        // store among them. Its B mover's program copies (`Session::restore_programs`) are queued
        // before the catch-ups below, so that they overlap the ops before; the first time, they
        // read a program store that the "store trace" op, queued on other units, may not have
        // written yet (on the simulator a role then runs words of zeros; on the card a Qwen4
        // 1,024-row chunk's tokens changed from process to process: `step354_program_segments`).
        let store_landed = self.traces[&id.0].store_landed;
        // Its programs where it names them: another trace's may have taken the room since
        // (`ProgramCache::restore`).
        for (u, call) in calls.iter().enumerate() {
            if call.is_some() {
                if !store_landed && !PROBE_UNFENCED_STORE.load(Ordering::Relaxed) {
                    self.catch_up(u)?;
                }
                self.restore_programs(u, id, &mut records[u])?;
            }
            if u == 0 && profiled && self.units[0].lists != queued {
                *lead = Some((std::time::Instant::now(), self.host.clone()));
            }
        }
        self.stage(HostStage::ReplayCheck, check);
        // Every unit that runs the trace starts after the ops before it.
        let catch_up = self.mark();
        for (u, call) in calls.iter().enumerate() {
            if call.is_some() {
                self.catch_up(u)?;
            }
            if u == 0 && profiled && lead.is_none() && self.units[0].lists != queued {
                *lead = Some((std::time::Instant::now(), self.host.clone()));
            }
        }
        self.stage(HostStage::ReplayCatchUp, catch_up);
        if let Some(t) = self.traces.get_mut(&id.0) {
            t.store_landed = true;
        }
        let start_calls = self.mark();
        // The profile mode stamps a window of the trace's ops on every unit.
        let window = match self.profiler.is_some() {
            true => Some(self.profile_window(id)),
            false => None,
        };
        let barrier_base = self.barriers;
        let Session { dev, units, .. } = self;
        if let Some(w) = window {
            for unit in units.iter() {
                if let (Some(r), Some(_)) = (unit.resident.as_ref(), unit.mover.as_ref()) {
                    dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE_WINDOW, w)?;
                }
            }
        }
        for (unit, call) in units.iter_mut().zip(calls) {
            let Some((pieces, generations)) = call else {
                continue;
            };
            let r = unit.resident.as_mut().unwrap();
            let generation_base = r.take_generations(generations).wrapping_sub(1);
            // A stream in pieces: a `CALL` list for each, in order, with the same bases (a
            // `KERNEL`'s generation and a `BARRIER`'s target are the capture's, whichever piece).
            for [channel, offset, count] in pieces {
                let entry = [
                    tt_isa::dm::op::CALL,
                    channel,
                    offset,
                    count,
                    generation_base,
                    barrier_base,
                    0,
                    0,
                ];
                let m = unit.mover.as_mut().unwrap();
                let number = m.enqueue(dev, r.window(), &[entry])?;
                unit.queued.push_back(QueuedList {
                    roles: generations != 0,
                    number,
                    kernels: false,
                    what: "trace",
                });
                unit.lists += 1;
            }
            // The replay sets the roles' descriptors and semaphores without
            // the host.
            r.forget_tile_state();
        }
        self.stage(HostStage::ReplayCall, start_calls);
        let bookkeeping = self.mark();
        let Session {
            units,
            traces,
            kept_replays,
            moved_replays,
            unit_records,
            ..
        } = self;
        let t = traces.get_mut(&id.0).expect("a trace its replay found");
        // A segmented trace's copies, in the order its stream makes them: what the unit's cache
        // holds once it has run, what it evicts fenced while it may still run. Host bookkeeping
        // only, done once every unit's `CALL` is queued: between the `CALL`s it held each later
        // unit's start back by its own copies' accounting (about 2 ms a segmented unit at 512-row
        // chunks, the replay's first barrier waiting a staircase of them, profile 1797605275).
        for ((unit, ut), r) in units.iter_mut().zip(&mut t.units).zip(records) {
            let Some(ut) = ut.as_mut().filter(|ut| !ut.stream_copies.is_empty()) else {
                continue;
            };
            match std::mem::replace(r, Records::Walked(None)) {
                Records::Kept => {
                    // Its first replay where it was made notes the contents it holds at, so that a
                    // cache other traces' walks leave as this replay finds it takes it too.
                    let settled = ut.settled.as_mut().expect("a kept replay's records");
                    unit.programs.note_settled(&mut settled.records);
                    let kept = &ut.settled.as_ref().expect("noted").records;
                    let walked = checking_replay_records()
                        .then(|| {
                            let mut c = unit.programs.clone();
                            record_programs(&mut c, &ut.programs)?;
                            record_copies(&mut c, ut)?;
                            Ok::<_, TensorError>(c)
                        })
                        .transpose()?;
                    unit.programs.replay_settled(kept);
                    *kept_replays += 1;
                    if let Some(what) = walked.and_then(|w| w.differs(&unit.programs)) {
                        return Err(TensorError::Shape(format!(
                            "a segmented trace's kept program records on {:?} are not its \
                             replay's: {what} differ",
                            unit.tile
                        )));
                    }
                }
                Records::Moved(i, matched) => {
                    // Something between (a drain in `catch_up`) changed the cache: walked here as
                    // its restores and copies, which the copies already queued are.
                    if unit.programs.fingerprint() != matched {
                        record_programs(&mut unit.programs, &ut.programs)?;
                        record_copies(&mut unit.programs, ut)?;
                        ut.walked = Some(unit.programs.edits());
                        unit_records[1] -= 1;
                        unit_records[2] += 1;
                        continue;
                    }
                    let walked = checking_replay_records()
                        .then(|| {
                            let mut c = unit.programs.clone();
                            record_programs(&mut c, &ut.programs)?;
                            record_copies(&mut c, ut)?;
                            Ok::<_, TensorError>(c)
                        })
                        .transpose()?;
                    unit.programs.transit(&ut.transitions[i].record, 0);
                    ut.walked = Some(unit.programs.edits());
                    *moved_replays += 1;
                    if let Some(what) = walked.and_then(|w| w.differs(&unit.programs)) {
                        return Err(TensorError::Shape(format!(
                            "a segmented trace's program records from another trace's cache on \
                             {:?} are not its replay's: {what} differ",
                            unit.tile
                        )));
                    }
                }
                Records::Walked(walk) => {
                    let unmoved = walk.as_ref().is_some_and(|w| {
                        w.start.is_some() && w.walked == unit.programs.fingerprint()
                    });
                    record_copies(&mut unit.programs, ut)?;
                    ut.walked = Some(unit.programs.edits());
                    let Some(walk) = walk else {
                        ut.settled = None;
                        continue;
                    };
                    let Walk {
                        before,
                        start,
                        copies,
                        ..
                    } = *walk;
                    ut.settled = before.and_then(|before| {
                        let mut records = unit.programs.settle(&before)?;
                        if PROBE_WRONG_RECORDS.load(std::sync::atomic::Ordering::Relaxed) {
                            records.probe_wrong();
                        }
                        Some(trace::SettledReplay {
                            reads: copies.clone(),
                            records,
                        })
                    });
                    // Not where its own last replay left the cache: how it moved from where it was.
                    if let Some(t) = start
                        .filter(|_| ut.settled.is_none() && unmoved)
                        .and_then(|start| unit.programs.transition(&start))
                    {
                        keep_transition(ut, copies, t);
                    }
                }
            }
        }
        self.stage(HostStage::ReplayRecords, bookkeeping);
        Ok(window.is_some())
    }

    /// What the host knows of trace `id`'s replay as it returns at `now`: its phases so far, from
    /// the host's time when it began and when unit 0 had its first list, and the programs it put
    /// back.
    fn replay_host(
        &mut self,
        id: TraceId,
        began: Option<(std::time::Instant, HostTimes)>,
        lead: Option<(std::time::Instant, HostTimes)>,
        now: std::time::Instant,
    ) -> crate::profile_mode::replays::ReplayHost {
        use crate::profile_mode::replays::{Phase, ReplayHost};
        let phases = |since: &Option<(std::time::Instant, HostTimes)>| {
            let Some((at, before)) = since else {
                return Default::default();
            };
            let mut p = self.host.replay_phases(before);
            let whole = now.duration_since(*at).as_secs_f64() * 1e6;
            p[Phase::Other as usize] = (whole - p.iter().sum::<f64>()).max(0.0);
            p
        };
        let mut host = ReplayHost {
            phases: phases(&began),
            lead: phases(&lead),
            ..Default::default()
        };
        if let (Some((at, _)), Some(ended)) = (&began, self.replay_ended) {
            host.phases[Phase::Between as usize] =
                at.saturating_duration_since(ended).as_secs_f64() * 1e6;
        }
        host.reloads = std::mem::take(&mut self.reloads);
        host.unit_records = self.unit_records;
        host.room = self.reload_room(id, &host.reloads);
        host
    }

    /// Why `reloads` were made before trace `id`'s replay: on the unit that took the most back, its
    /// cache, the trace's programs, and the other live traces' that lie over them.
    fn reload_room(
        &self,
        id: TraceId,
        reloads: &[crate::profile_mode::replays::Reload],
    ) -> Option<crate::profile_mode::replays::CacheRoom> {
        use crate::profile_mode::replays::{covered, CacheRoom};
        let mut per: std::collections::BTreeMap<u16, u64> = Default::default();
        for l in reloads {
            *per.entry(l.unit).or_default() += l.bytes;
        }
        let (&unit, _) = per
            .iter()
            .max_by_key(|(u, b)| (**b, std::cmp::Reverse(**u)))?;
        let u = unit as usize;
        // A trace's programs on the unit, each once: where they lie.
        let programs = |t: &trace::Trace| -> std::collections::BTreeMap<(u64, u64), u64> {
            let Some(ut) = t.units.get(u).and_then(Option::as_ref) else {
                return Default::default();
            };
            ut.programs
                .iter()
                .chain(&ut.stream_programs)
                .map(|(at, words, hash)| ((*at, *hash), words.len() as u64 * 4))
                .collect()
        };
        let own = programs(self.traces.get(&id.0)?);
        let ranges = |p: &std::collections::BTreeMap<(u64, u64), u64>| -> Vec<(u64, u64)> {
            p.iter().map(|(&(at, _), &b)| (at, at + b)).collect()
        };
        let mine = covered(&mut ranges(&own));
        let mut over: Vec<(u64, u64)> = self
            .traces
            .iter()
            .filter(|(&other, _)| other != id.0)
            .filter_map(|(&other, t)| {
                // Where the two hold the same program at the same address, neither sends it out.
                let theirs: std::collections::BTreeMap<_, _> = programs(t)
                    .into_iter()
                    .filter(|(k, _)| !own.contains_key(k))
                    .collect();
                let mut theirs = ranges(&theirs);
                let alone = covered(&mut theirs);
                theirs.extend(ranges(&own));
                let shared = (mine + alone).saturating_sub(covered(&mut theirs));
                (shared > 0).then_some((other, shared))
            })
            .collect();
        over.sort_unstable();
        Some(CacheRoom {
            unit,
            cache: self.units[u].programs.region().len(),
            own: own.values().sum(),
            over,
        })
    }

    /// A profiled replay's sync and timing, from `start`, with the restore counts `restored` it
    /// began from and what the host knew of it as it was queued.
    fn finish_replay(
        &mut self,
        start: std::time::Instant,
        restored: (u64, u64),
        mut host: Box<crate::profile_mode::replays::ReplayHost>,
    ) -> Result<(), TensorError> {
        use crate::profile_mode::replays::Phase;
        self.sync()?;
        self.profile_collect();
        host.mover_bytes = self.mover_restored_bytes - restored.0;
        host.host_bytes = self.restored_bytes - restored.1;
        host.drain = std::mem::take(&mut self.profile_drain_time);
        host.host = start.elapsed();
        host.phases[Phase::Stamps as usize] = host.drain.as_secs_f64() * 1e6;
        host.phases[Phase::Card as usize] =
            host.host.saturating_sub(host.drain).as_secs_f64() * 1e6;
        if let Some(p) = self.profiler.as_mut() {
            p.note_replay_host(*host);
        }
        self.replay_ended = Some(std::time::Instant::now());
        Ok(())
    }

    /// Leave the sync a submission or replay would make at once (the profile mode, or batching
    /// off) to [`Session::finish_deferred`] while `on`. For `crate::mesh`: an exchange's halves on
    /// the two cards each wait for the other card's data, so neither card may wait for its own
    /// before both are issued. Without it a profiled mesh replay waited on card 0 for data card
    /// 1's unissued replay would send, until the list's deadline (runs `1795968219`, and the
    /// data-parallel lane's, 2026-11-29).
    pub(crate) fn defer_sync(&mut self, on: bool) {
        self.defer_sync = on;
    }

    /// Run what [`Session::defer_sync`] deferred: the sync, and a profiled op's or replay's
    /// collection. Nothing if nothing was deferred.
    pub(crate) fn finish_deferred(&mut self) -> Result<(), TensorError> {
        match self.deferred.take() {
            None => Ok(()),
            Some(Deferred::Sync) => self.sync(),
            Some(Deferred::Op) => {
                let synced = self.sync();
                self.profile_collect();
                synced
            }
            Some(Deferred::Replay {
                start,
                restored,
                host,
            }) => self.finish_replay(start, restored, host),
        }
    }

    /// Keep trace unit `u`'s programs in GDDR, each once, and build the `READ` that puts each back
    /// ([`trace::UnitTrace::restore_reads`]), unless mover restores are off. A program's GDDR
    /// offset has its L1 address's 64-byte residue, as a `READ` needs (`Descriptor::decode`).
    fn store_programs(
        &mut self,
        u: usize,
        t: &mut trace::UnitTrace,
        pending: &mut PendingStore,
    ) -> Result<(), TensorError> {
        if t.programs.is_empty() || !self.mover_restore {
            return Ok(());
        }
        let (region, reads) = self.store_program_words(u, &t.programs, pending)?;
        t.restore_reads = reads;
        t.program_store = region;
        Ok(())
    }

    /// `programs`' words in GDDR on unit `u`'s channel, each at an offset whose 64-byte residue is
    /// its L1 address's, in one region, or in pieces where none fits (`Session::place_pieces`): the
    /// placements and, for each program, the B mover's `READ`
    /// that puts it back at its address ([`Session::store_programs`]).
    ///
    /// Written through the DMA staging ring (`pending`) when available and the piece fits, falling
    /// back to BAR4 PIO otherwise.
    fn store_program_words(
        &mut self,
        u: usize,
        programs: &[(u64, Arc<[u32]>, u64)],
        pending: &mut PendingStore,
    ) -> Result<(Vec<tensor::Placement>, Vec<[u32; 8]>), TensorError> {
        let align = tt_isa::dram::ALIGN;
        let mut offsets = Vec::with_capacity(programs.len());
        let mut end = 0u64;
        for (at, words, _) in programs {
            let start = end.next_multiple_of(align) + at % align;
            offsets.push(start);
            end = start + 4 * words.len() as u64;
        }
        // Cut only where a program's 64-byte line begins, so a piece keeps each one's residue.
        let mut cuts: Vec<u64> = programs
            .iter()
            .zip(&offsets)
            .skip(1)
            .map(|((at, ..), &o)| o - at % align)
            .chain([end])
            .collect();
        cuts.dedup();
        let pieces = self.place_pieces(u, end, &cuts)?;
        let corrupt = PROBE_CORRUPT_STORE.load(std::sync::atomic::Ordering::Relaxed);
        let mut reads = Vec::with_capacity(programs.len());
        let mut failed: Option<TensorError> = None;
        let mut next = 0;
        for (p, start, e) in &pieces {
            let range = p.region().expect("a one-channel placement");
            let (channel, base) = (range.channel().index() as u32, range.offset());
            let len = range.len() as usize;
            let written = crate::startup::span(crate::startup::Stage::ProgramWrite);
            written.bytes(len as u64);
            let mut encode_piece = |dst: &mut [u8]| {
                let mut filled = 0usize;
                while next < programs.len() && offsets[next] < *e {
                    let (at, words, _) = &programs[next];
                    let o = (offsets[next] - start) as usize;
                    if !corrupt {
                        dst[filled..o].fill(0);
                        let nbytes = 4 * words.len();
                        copy_words_le(words, &mut dst[o..o + nbytes]);
                        filled = o + nbytes;
                    }
                    reads.push([
                        tt_isa::dm::op::READ,
                        channel,
                        ((u + next) % tt_isa::dram::PORTS as usize) as u32,
                        (base + o as u64) as u32,
                        *at as u32,
                        4 * words.len() as u32,
                        0,
                        0,
                    ]);
                    next += 1;
                }
                dst[filled..len].fill(0);
            };
            let dma = len <= HOST_DMA_STAGING && self.staging().is_some();
            let wrote: Result<(), TensorError> = if dma {
                (|| {
                    if self.staging_at.next_multiple_of(align as usize) + len > HOST_DMA_STAGING {
                        // The ring wraps: what is encoded in it goes first.
                        self.flush_trace_writes(pending)?;
                    }
                    let at = self.staging_region_aligned(len)?;
                    let host = self.staging().expect("checked above");
                    host.with_bytes(&mut |buf| encode_piece(&mut buf[at..at + len]));
                    pending.runs.push(tensor::HostBytes {
                        channel,
                        offset: base,
                        len: len as u64,
                        host: host.noc_address() + at as u64,
                    });
                    pending.placements.push(p.clone());
                    Ok(())
                })()
            } else {
                let mut bytes = vec![0u8; len];
                encode_piece(&mut bytes);
                let Session { dev, dram, .. } = self;
                let d = dram.as_mut().expect("placed above");
                dev.dram_write(&d.w4, range, &bytes).map_err(Into::into)
            };
            drop(written);
            if let Err(err) = wrote {
                failed = Some(err);
                break;
            }
        }
        if let Some(e) = failed {
            if self.staging_busy {
                let _ = self.sync();
            }
            if let Ok(d) = self.dram_state() {
                for (p, ..) in &pieces {
                    d.alloc.free(p);
                }
            }
            return Err(e);
        }
        Ok((pieces.into_iter().map(|(p, ..)| p).collect(), reads))
    }

    /// Unit `u`'s share of a program-segmented capture (`trace::UnitCapture::program_segments`)
    /// stored: its first segment's programs and every program its stream copies back, in one
    /// program store whatever [`Session::set_mover_restore`] says (the copies in the stream read
    /// it), each copy's `READ` given its program's GDDR address and checked as a program restore
    /// is ([`crate::dm::check_program_restore`]), then the stream ([`Session::store_stream`]).
    fn store_segmented(
        &mut self,
        u: usize,
        mut uc: trace::UnitCapture,
        generations: u32,
        pending: &mut PendingStore,
    ) -> Result<trace::UnitTrace, TensorError> {
        let start = std::mem::take(&mut uc.start_programs);
        let copied = std::mem::take(&mut uc.stream_programs);
        let all: Vec<(u64, Arc<[u32]>, u64)> = start.iter().chain(&copied).cloned().collect();
        let (region, reads) = self.store_program_words(u, &all, pending)?;
        let (start_reads, copy_reads) = reads.split_at(start.len());
        // The copies in stream order, each `READ` given its program's address in the store.
        let mut copies = Vec::new();
        let mut i = 0;
        while i < uc.stream.len() {
            let e = &mut uc.stream[i];
            let n = tt_isa::dm::record::len(e[0]).max(1);
            if trace::is_program_copy(e) {
                let k = e[3] as usize;
                *e = copy_reads[k];
                copies.push(k as u32);
            }
            i += n;
        }
        let checked: Vec<[u32; 8]> = copies.iter().map(|&k| copy_reads[k as usize]).collect();
        let check = match checked.is_empty() {
            true => Ok(()),
            false => checked
                .chunks(tt_isa::dm::LIST_MAX as usize)
                .try_for_each(|list| {
                    self.units[u]
                        .mover
                        .as_ref()
                        .expect("a captured unit's mover")
                        .check_program_restore(list)
                })
                .map_err(TensorError::from),
        };
        let stored = check.and_then(|()| self.store_stream(u, uc, generations, pending));
        let mut t = match stored {
            Ok(t) => t,
            Err(e) => {
                if self.staging_busy {
                    let _ = self.sync();
                }
                if let Ok(d) = self.dram_state() {
                    for p in &region {
                        d.alloc.free(p);
                    }
                }
                return Err(e);
            }
        };
        t.programs = start;
        if self.mover_restore {
            t.restore_reads = start_reads.to_vec();
        }
        t.stream_programs = copied;
        t.stream_copies = copies;
        t.program_store = region;
        // The cache holds the last segment's programs now: the first replay restores.
        t.restored = None;
        Ok(t)
    }

    /// Put trace `id`'s programs back in unit `u`'s cache where its stream names them, unless
    /// nothing has left the cache since they were last there. Programs the trace evicts to make
    /// room may be another replay's still queued, so the unit drains first when it must.
    ///
    /// A segmented trace replayed straight after itself on the unit finds its cache as its last
    /// replay left it, and does to it what that one did: the first time, `records` keeps the cache
    /// it began from, for [`Session::queue_replay`] to keep what it did; from then on the copies
    /// are queued as they were and `records` says the rest is kept. A walk costs the host ~100
    /// lookups a unit before the first unit may start, 22 ms of a 256-row Qwen4 chunk.
    fn restore_programs(
        &mut self,
        u: usize,
        id: TraceId,
        records: &mut Records,
    ) -> Result<(), TensorError> {
        use crate::program_cache::{CacheError, Placed};
        let skip = PROBE_SKIP_RESTORE.load(std::sync::atomic::Ordering::Relaxed);
        let kept = self.traces[&id.0].units[u]
            .as_ref()
            .and_then(|ut| ut.settled.as_ref())
            .filter(|s| self.units[u].programs.is_settled(&s.records) && !skip && !replay_walk());
        if let Some(reads) = kept.map(|s| s.reads.clone()) {
            let start = self.mark();
            // Before the first is queued: a list that fails leaves the rest to be walked.
            *records = Records::Kept;
            self.unit_records[0] += 1;
            if self.profiler.is_some() {
                let ut = self.traces[&id.0].units[u].as_ref();
                let ut = ut.expect("a kept record is of a captured unit");
                let put_back = crate::profile_mode::replays::put_back(
                    u as u16,
                    &reads,
                    &ut.restore_reads,
                    &ut.programs,
                );
                self.reloads.extend(put_back);
            }
            self.queue_program_copies(u, &reads)?;
            self.stage(HostStage::RestoreKept, start);
            self.stage(HostStage::Restore, start);
            return Ok(());
        }
        let profiled = self.profiler.is_some();
        let (generation, changes) = {
            let c = &self.units[u].programs;
            (c.generation(), c.changes())
        };
        let Some(ut) = self.traces[&id.0].units[u].as_ref() else {
            return Ok(());
        };
        // A segmented trace's stream copies programs over what lies at their addresses: never
        // over what a paused capture protects (`Session::paused`), which it still runs.
        let segmented = !ut.stream_programs.is_empty();
        if segmented {
            let scan = profiled.then(std::time::Instant::now);
            let cache = &self.units[u].programs;
            let crossed = ut
                .programs
                .iter()
                .chain(&ut.stream_programs)
                .find(|(at, words, _)| {
                    cache.protected_across(*at, (words.len() as u64 * 4).next_multiple_of(16))
                });
            if let Some((at, ..)) = crossed {
                return Err(TensorError::Shape(format!(
                    "a segmented trace's program at {at:#x} would be copied over a program a \
                     paused capture protects"
                )));
            }
            if let Some(scan) = scan {
                let now = self.dev.traffic();
                self.stage(HostStage::ReplayScan, (scan, now));
            }
        }
        let Some(ut) = self.traces[&id.0].units[u].as_ref() else {
            return Ok(());
        };
        if ut.restored == Some((generation, changes)) || skip {
            return Ok(());
        }
        // Where another trace's replay left the cache as one of this trace's replays found it
        // before: what that one did, without a walk. A restore's leave to evict is a call's
        // reading too.
        let idle = self.units[u].queued.is_empty();
        let with = match segmented {
            true => 0,
            false => 1 + u64::from(idle),
        };
        // A segmented trace's cache is taken once every unit's `CALL` is queued, and only if
        // nothing meanwhile (a drain in `catch_up`) changed it: `Walk::walked`, `Records::Moved`.
        let recorded = !ut.restore_reads.is_empty() && !replay_walk();
        // Where the trace's own last walk left the cache (nothing edited it since), its walk is
        // its own and a kept record follows it (`ProgramCache::settle`), not a transition: no
        // fingerprint is taken to look one up or record one (a first request's walks are mostly
        // such).
        let own = segmented && ut.walked == Some(self.units[u].programs.edits());
        let moved = (recorded && !own)
            .then(|| {
                let cache = &self.units[u].programs;
                cache.transition_from(ut.transitions.iter().map(|t| &t.record), with)
            })
            .flatten();
        if let Some(i) = moved {
            self.unit_records[1] += 1;
            return self.restore_moved(u, id, i, (segmented, idle, with), records);
        }
        self.unit_records[2] += 1;
        let cache = &self.units[u].programs;
        let start = (recorded && !own).then(|| cache.start(with));
        let before = (segmented && !ut.restore_reads.is_empty() && !replay_walk())
            .then_some(ut.walked)
            .flatten()
            .filter(|&walked| walked == cache.edits())
            .map(|_| cache.before());
        let programs = ut.programs.clone();
        let reads = ut.restore_reads.clone();
        // The B mover's copies, queued after the loop: each into a range the cache bookkeeping
        // just gave the program, free or evicted with the unit idle, so nothing queued uses it.
        let mut copies: Vec<[u32; 8]> = Vec::new();
        let mut drained = false;
        let begun = (std::time::Instant::now(), self.dev.traffic());
        for (i, (at, words, hash)) in programs.iter().enumerate() {
            for attempt in 0..2 {
                let Session { dev, units, .. } = self;
                let unit = &mut units[u];
                let idle = unit.queued.is_empty();
                // A segmented trace's B mover copies are queued behind everything queued, as the
                // copies in its stream are: what they evict needs no drain
                // (`ProgramCache::restore_queued`).
                let placed = match segmented && !reads.is_empty() {
                    true => unit.programs.restore_queued(words, *hash, *at),
                    false => unit.programs.restore(words, *hash, *at, idle),
                };
                if profiled && matches!(placed, Ok(Placed::Upload(_))) {
                    self.reloads.push(crate::profile_mode::replays::Reload {
                        unit: u as u16,
                        hash: *hash,
                        bytes: words.len() as u64 * 4,
                    });
                }
                match placed {
                    Ok(Placed::Hit(_)) => break,
                    Ok(Placed::Upload(_)) if !reads.is_empty() => {
                        copies.push(reads[i]);
                        break;
                    }
                    Ok(Placed::Upload(_)) => {
                        let w = unit.resident.as_ref().unwrap().window();
                        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                        dev.l1_write(w, unit.tile, *at, &bytes)?;
                        self.restored_bytes += bytes.len() as u64;
                        break;
                    }
                    Ok(Placed::Bypass) => unreachable!("restore never bypasses"),
                    Err(CacheError::Full { .. }) if attempt == 0 => {
                        let d0 = (std::time::Instant::now(), self.dev.traffic());
                        // A walk that drains is not what another walk from the same cache does.
                        drained = true;
                        self.drain_unit(u)?;
                        self.stage(HostStage::RestoreDrain, d0);
                    }
                    Err(CacheError::Full { bytes }) => {
                        return Err(TensorError::Shape(format!(
                            "a trace's {bytes}-byte program cannot be put back at {at:#x}: what \
                             lies there is protected"
                        )))
                    }
                }
            }
        }
        self.queue_program_copies(u, &copies)?;
        let start = start.filter(|_| !drained);
        // An unsegmented trace's walk ends here; a segmented one's with its stream's copies, in
        // the replay's records (`Session::queue_replay`).
        let transition = (!segmented)
            .then(|| start.and_then(|s| self.units[u].programs.transition(&s)))
            .flatten()
            .map(|t| (t, copies.clone()));
        let walked = start
            .as_ref()
            .map_or(0, |_| self.units[u].programs.fingerprint());
        *records = match segmented {
            true => Records::Walked(Some(Box::new(Walk {
                before,
                start,
                copies,
                walked,
            }))),
            false => Records::Walked(None),
        };
        self.stage(HostStage::Restore, begun);
        let c = &self.units[u].programs;
        let stamp = Some((c.generation(), c.changes()));
        if let Some(ut) = self.traces.get_mut(&id.0).and_then(|t| t.units[u].as_mut()) {
            ut.restored = stamp;
            if let Some((t, reads)) = transition {
                keep_transition(ut, reads, t);
            }
        }
        Ok(())
    }

    /// Put unit `u`'s programs of trace `id` back as its transition `i` did, from a cache of the
    /// fingerprint it began from: its copies queued, and an unsegmented trace's cache taken now
    /// (a segmented one's with its stream's copies, `Session::queue_replay`). Checked against a
    /// walk with `TT_CHECK_REPLAY_RECORDS=1`.
    fn restore_moved(
        &mut self,
        u: usize,
        id: TraceId,
        i: usize,
        (segmented, idle, with): (bool, bool, u64),
        records: &mut Records,
    ) -> Result<(), TensorError> {
        let start = self.mark();
        let ut = self.traces[&id.0].units[u].as_ref();
        let ut = ut.expect("a transition is of a captured unit");
        let reads = ut.transitions[i].reads.clone();
        if checking_replay_records() {
            let mut real = self.units[u].programs.clone();
            let walked = walk_restores(
                &mut real,
                &ut.programs,
                &ut.restore_reads,
                (segmented, idle),
            );
            if walked.as_ref() != Some(&reads) {
                return Err(TensorError::Shape(format!(
                    "a trace's program copies from another trace's cache on {:?} are not its \
                     walk's: {} recorded, {:?} walked",
                    self.units[u].tile,
                    reads.len(),
                    walked.map(|w| w.len())
                )));
            }
            if !segmented {
                // Taken from the cache as it is, beside the walk from it.
                let mut c = self.units[u].programs.clone();
                c.transit(&ut.transitions[i].record, with);
                if let Some(what) = real.differs(&c) {
                    return Err(TensorError::Shape(format!(
                        "a trace's program records from another trace's cache on {:?} are not \
                         its walk's: {what} differ",
                        self.units[u].tile
                    )));
                }
            }
        }
        if self.profiler.is_some() {
            let put_back = crate::profile_mode::replays::put_back(
                u as u16,
                &reads,
                &ut.restore_reads,
                &ut.programs,
            );
            self.reloads.extend(put_back);
        }
        self.queue_program_copies(u, &reads)?;
        *records = match segmented {
            true => Records::Moved(i, self.units[u].programs.fingerprint()),
            false => Records::Walked(None),
        };
        if !segmented {
            let Session { units, traces, .. } = self;
            let ut = traces.get_mut(&id.0).and_then(|t| t.units[u].as_mut());
            let ut = ut.expect("a transition is of a captured unit");
            units[u].programs.transit(&ut.transitions[i].record, with);
            self.moved_replays += 1;
            let c = &self.units[u].programs;
            ut.restored = Some((c.generation(), c.changes()));
        }
        self.stage(HostStage::RestoreKept, start);
        self.stage(HostStage::Restore, start);
        Ok(())
    }

    /// Queue `copies`, the `READ`s that put programs back, on unit `u`'s B mover.
    fn queue_program_copies(&mut self, u: usize, copies: &[[u32; 8]]) -> Result<(), TensorError> {
        let queue = self.mark();
        for list in copies.chunks(tt_isa::dm::LIST_MAX as usize) {
            let Session { dev, units, .. } = self;
            let unit = &mut units[u];
            let r = unit.resident.as_ref().unwrap();
            let m = unit.mover.as_mut().unwrap();
            let number = m.enqueue_program_restore(dev, r.window(), list)?;
            unit.queued.push_back(QueuedList {
                roles: false,
                number,
                kernels: false,
                what: "program restore",
            });
            unit.lists += 1;
            self.mover_restored_bytes += list.iter().map(|e| e[5] as u64).sum::<u64>();
        }
        if !copies.is_empty() {
            self.stage(HostStage::RestoreQueue, queue);
        }
        Ok(())
    }

    /// Record trace `id`'s first programs in unit `u`'s cache, their copies queued (or as many as
    /// were before a list failed, which stops the unit and empties its cache).
    fn record_first_programs(&mut self, u: usize, id: TraceId) {
        if let Some(ut) = self.traces[&id.0].units[u].as_ref() {
            let _ = record_programs(&mut self.units[u].programs, &ut.programs);
        }
    }

    /// The window of trace `id`'s ops its next replay stamps (`tt_isa::dm::TRACE_WINDOW`), its ops
    /// made known to the profile mode on its first replay.
    fn profile_window(&mut self, id: TraceId) -> u32 {
        let detail = self
            .profiler
            .as_ref()
            .map_or(0, |p| p.options.stamp_column());
        let (ops, unit_barriers) = self
            .traces
            .get(&id.0)
            .map(|t| (&t.ops[..], &t.unit_barriers[..]))
            .unwrap_or((&[], &[]));
        let Some(p) = self.profiler.as_mut() else {
            return 0;
        };
        p.know_trace(id.0, || {
            let info = ops
                .iter()
                .map(|o| crate::profile_mode::OpInfo {
                    label: o.label,
                    what: o.what,
                    section: o.section,
                    sections_crossed: o.sections_crossed,
                    entries: o.entries.iter().map(|r| r.len() as u64).sum::<u64>() + o.bytes.listed,
                    units: o
                        .entries
                        .iter()
                        .filter(|r| r.len() > o.barrier as usize)
                        .count(),
                    bytes: o.bytes,
                    unit_bytes: o.unit_bytes.clone(),
                    writes_unread: o.writes_unread.clone(),
                    flops: o.cost.flops,
                    flop_phases: o.cost.flop_phases,
                    distinct_read: o.distinct[0],
                    distinct_write: o.distinct[1],
                    reuse: o.reuse,
                    traffic: o.traffic,
                    made_by: o.made_by.clone(),
                    products: o.products.clone(),
                    programs: o.programs.clone(),
                    other_card: o.desc.agent.is_some(),
                    load: crate::profile_mode::entries::Entries::of(&o.unit_bytes, o.entries.len()),
                    units_over: o.stamps_over[detail],
                })
                .collect();
            let stamps = ops.iter().map(|o| o.stamps[detail]).collect();
            let segmented = !ops.is_empty() && ops.iter().all(|o| o.barrier);
            (info, stamps, segmented, unit_barriers.to_vec())
        });
        p.next_window(id.0)
    }

    /// Give trace `id` back: once nothing queued runs it, its programs may be
    /// evicted, its stream's slots are free, and the frees it deferred happen.
    pub fn release_trace(&mut self, id: TraceId) -> Result<(), TensorError> {
        if !self.traces.contains_key(&id.0) {
            return Err(TraceError::Unknown(id.0).into());
        }
        self.sync()?;
        let t = self.traces.remove(&id.0).expect("checked above");
        for (unit, held) in self.units.iter_mut().zip(t.unstored.into_iter().flatten()) {
            for (generation, at) in held {
                unit.programs.release_held(generation, at);
            }
        }
        for (unit, ut) in self.units.iter_mut().zip(t.units) {
            let Some(ut) = ut else { continue };
            // A reset since the capture cleared the cache: what a hold named
            // is gone, and its address may be another trace's program now.
            for (generation, at) in ut.held_programs {
                unit.programs.release_held(generation, at);
            }
            if let Some(d) = self.dram.as_mut() {
                for p in ut.stream.iter().chain(&ut.program_store) {
                    d.alloc.free(p);
                }
            }
        }
        for p in t.freed {
            // Another trace may hold it too.
            self.free_placement(p)?;
        }
        if let Some(d) = self.dram.as_mut() {
            d.alloc.free_ranges(t.exchanged);
        }
        t.scratch.iter().for_each(|r| self.scratch_due.add(r));
        // A capture that is open, or paused, may have taken some of it.
        if self.capture.is_none() && self.paused_protected.is_empty() {
            self.free_scratch_due();
        }
        Ok(())
    }

    /// The live traces' scratch: what a capture may take beside its own.
    fn shared_scratch(&self) -> crate::scratch::Ranges {
        let of = |t: &trace::Trace| t.scratch.clone();
        let traces = self
            .traces
            .values()
            .filter(|t| t.epoch == self.epoch && !t.within);
        crate::scratch::Ranges::of(traces.map(of).flat_map(|r| r.iter().collect::<Vec<_>>()))
    }

    /// Give back the released traces' scratch, but for what another's covers: that one's to give back.
    /// None while a refused capture's tensor lies there.
    fn free_scratch_due(&mut self) {
        if !self.left_in_scratch.is_empty() {
            return;
        }
        let due = std::mem::take(&mut self.scratch_due);
        let held = self.traces.values().flat_map(|t| t.scratch.iter());
        let free = due.minus(&crate::scratch::Ranges::of(held));
        if let Some(d) = self.dram.as_mut() {
            d.alloc.free_ranges(free.iter());
        }
    }

    /// The capture that may have shared other traces' scratch is over: give back what waited for its end.
    fn end_sharing(&mut self) {
        self.lent = false;
        self.free_scratch_due();
    }

    /// Let captures from here on that reuse their own GDDR ([`Session::set_capture_reuse`]) and apply a plan
    /// take the live traces' scratch as well, so that a session's traces hold their largest's scratch between
    /// them, not each its own. Traces run one after another, and each writes its scratch before reading it.
    ///
    /// What outlives a capture (its outputs, whatever its caller keeps, what another card reads or writes) may
    /// not lie there. The plan says which tensors do ([`crate::residency::Tensor::internal`],
    /// [`crate::residency::Tensor::agent`]), so a capture with none shares nothing. One that
    /// keeps a tensor its plan does not name is refused ([`TraceError::Outlived`]) with its plan kept; the next
    /// under that plan keeps the tensor apart too, or after [`OUTLIVED_CAPTURES`] refusals in turn shares
    /// nothing. Off by default: the caller must capture again then.
    pub fn set_scratch_sharing(&mut self, on: bool) {
        self.scratch_sharing = on;
    }

    /// While `on`, a capture's tensors are kept past it, whatever its plan says: none lies in other traces'
    /// scratch. Counted, so nested uses hold.
    pub fn keep_past_capture(&mut self, on: bool) {
        if let Some(d) = self.dram.as_mut() {
            d.alloc.keep_past_capture(on);
        }
    }

    /// [`Session::set_scratch_sharing`].
    pub fn scratch_sharing(&self) -> bool {
        self.scratch_sharing
    }

    /// The GDDR bytes of trace `id`'s scratch, and of all the live traces' together: what they would hold
    /// apart is the sum of the first over them.
    pub fn trace_scratch_bytes(&self, id: TraceId) -> Result<(u64, u64), TensorError> {
        let t = self.traces.get(&id.0).ok_or(TraceError::Unknown(id.0))?;
        Ok((t.scratch.bytes(), self.shared_scratch().bytes()))
    }

    /// Name the ops queued from here on, for a capture's records
    /// ([`trace::OpRecord::label`]): a caller's own name for what it is running
    /// (burn-tt sets the Burn op whose job it is), so a replay's device time can be
    /// charged back to it. Nothing else reads it.
    pub fn set_op_label(&mut self, label: &'static str) {
        self.op_label = label;
    }

    /// Name the model code's section the ops queued from here on belong to, for a capture's
    /// records ([`trace::OpRecord::section`]): `burn_tt::profile::section`'s scope, so a
    /// replay's device time, entries and GDDR bytes can be charged to the code that asked for
    /// them. Nothing else reads it.
    pub fn set_op_section(&mut self, section: &'static str) {
        self.op_section = section;
    }

    /// The section [`Session::set_op_section`] last set (`""` before any).
    pub fn op_section(&self) -> &'static str {
        self.op_section
    }

    /// The label [`Session::set_op_label`] last set (`""` before any).
    pub fn op_label(&self) -> &'static str {
        self.op_label
    }

    /// The arrivals a replay of trace `id` adds to the barrier counter: each captured op's
    /// barrier counts the units the op ran on.
    #[doc(hidden)]
    pub fn trace_arrivals(&self, id: TraceId) -> Result<u32, TensorError> {
        self.traces
            .get(&id.0)
            .map(|t| t.barriers)
            .ok_or_else(|| TraceError::Unknown(id.0).into())
    }

    /// For each unit, the `BARRIER` entries in trace `id`'s stream: `[arrivals, waits, the
    /// barriers both stand for]` (`None` for a unit the trace does not run on).
    #[doc(hidden)]
    pub fn trace_barrier_entries(&self, id: TraceId) -> Result<Vec<Option<[u32; 3]>>, TensorError> {
        let t = self.traces.get(&id.0).ok_or(TraceError::Unknown(id.0))?;
        Ok(t.units
            .iter()
            .map(|u| u.as_ref().map(|u| u.barriers))
            .collect())
    }

    /// The ops trace `id` captured, in order (`crate::trace::OpRecord`).
    pub fn trace_ops(&self, id: TraceId) -> Result<&[trace::OpRecord], TensorError> {
        self.traces
            .get(&id.0)
            .map(|t| &t.ops[..])
            .ok_or(TraceError::Unknown(id.0).into())
    }

    /// Entries in each reader and writer section trace `id` stores in GDDR, per
    /// unit and then per packet (reader, writer), chunk padding included. The
    /// mover fetches a section [`tt_isa::dm::TRACE_CHUNK_ENTRIES`] at a time.
    pub fn trace_sections(&self, id: TraceId) -> Result<Vec<Vec<u32>>, TensorError> {
        let t = self.traces.get(&id.0).ok_or(TraceError::Unknown(id.0))?;
        Ok(t.units
            .iter()
            .map(|u| u.as_ref().map_or_else(Vec::new, |u| u.sections.clone()))
            .collect())
    }

    /// A gate's view of trace `id` as stored (`step307_trace_store_dma`): once everything queued
    /// has run, each unit's stream region (`None` for a unit it does not use) as its channel, its
    /// offset and its bytes read back through the BAR.
    #[doc(hidden)]
    pub fn probe_trace_regions(
        &mut self,
        id: TraceId,
    ) -> Result<Vec<Option<StoredRegion>>, TensorError> {
        self.sync()?;
        let ranges: Vec<Option<Vec<tt_isa::dram::DramRange>>> = self
            .traces
            .get(&id.0)
            .ok_or(TraceError::Unknown(id.0))?
            .units
            .iter()
            .map(|u| {
                u.as_ref()
                    .map(|u| u.stream.iter().filter_map(|p| p.region()).collect())
            })
            .collect();
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        ranges
            .into_iter()
            .map(|r| {
                r.map(|pieces: Vec<tt_isa::dram::DramRange>| {
                    // A stream in pieces: their bytes one after another, named by the first.
                    let mut bytes = Vec::new();
                    for range in &pieces {
                        let mut b = vec![0u8; range.len() as usize];
                        dev.dram_read(&d.w4, *range, &mut b)?;
                        bytes.extend(b);
                    }
                    let first = pieces.first().expect("a stored stream");
                    Ok((first.channel().index() as u32, first.offset(), bytes))
                })
                .transpose()
            })
            .collect()
    }

    /// Each unit's `CALL`s of trace `id` (channel, offset, entries: more than one where its stream
    /// is in pieces, `Session::place_pieces`) and how many pieces its program store is in.
    /// Dev-facing.
    #[doc(hidden)]
    pub fn probe_trace_calls(&self, id: TraceId) -> Result<TraceCalls, TensorError> {
        let t = self.traces.get(&id.0).ok_or(TraceError::Unknown(id.0))?;
        Ok(t.units
            .iter()
            .map(|u| u.as_ref().map(|u| (u.calls.clone(), u.program_store.len())))
            .collect())
    }

    /// What trace `id` costs each unit (`None` for a unit it does not use): its
    /// stream's entries by op and its chunk padding, the GDDR bytes the stream and its
    /// sections take, and the program-cache bytes the trace pins, against the cache's
    /// size. The two limits that bound a trace are the program cache and GDDR, so a
    /// change that touches traces reports these beside its replay time.
    pub fn trace_footprint(
        &self,
        id: TraceId,
    ) -> Result<Vec<Option<trace::UnitFootprint>>, TensorError> {
        let t = self.traces.get(&id.0).ok_or(TraceError::Unknown(id.0))?;
        Ok(t.units
            .iter()
            .zip(&self.units)
            .map(|(ut, unit)| {
                let ut = ut.as_ref()?;
                // Its own programs, as it restores them: another trace's may lie at their
                // addresses now.
                let region = unit.programs.region();
                // A segmented trace's programs: its first segment's and those its stream copies,
                // each once.
                let distinct: std::collections::HashSet<(u64, u64)> = ut
                    .programs
                    .iter()
                    .chain(&ut.stream_programs)
                    .map(|(at, _, hash)| (*at, *hash))
                    .collect();
                let copied = |k: &u32| 4 * ut.stream_programs[*k as usize].1.len() as u64;
                let by_hash: Vec<(u64, u32)> = {
                    let mut seen = std::collections::HashSet::new();
                    ut.programs
                        .iter()
                        .chain(&ut.stream_programs)
                        .filter(|(_, _, hash)| seen.insert(*hash))
                        .map(|(_, words, hash)| (*hash, words.len() as u32 * 4))
                        .collect()
                };
                Some(trace::UnitFootprint {
                    stream: ut.composition.clone(),
                    top_level_entries: ut.top_level_entries,
                    top_level_padding: ut.top_level_padding,
                    closing_entries: ut.closing_entries,
                    gddr_bytes: ut.gddr_bytes,
                    program_store_bytes: ut
                        .program_store
                        .iter()
                        .filter_map(|p| p.region())
                        .map(|r| r.len())
                        .sum(),
                    programs: match ut.stream_programs.is_empty() {
                        true => ut.programs.len() as u32,
                        false => distinct.len() as u32,
                    },
                    program_bytes: ut
                        .programs
                        .iter()
                        .chain(ut.stream_programs.iter().filter(|(at, _, hash)| {
                            !ut.programs.iter().any(|(a, _, h)| a == at && h == hash)
                        }))
                        .map(|(_, words, _)| words.len() as u64 * 4)
                        .sum(),
                    stream_restores: ut.stream_copies.len() as u32,
                    stream_restore_bytes: ut.stream_copies.iter().map(copied).sum(),
                    store_by_residue_bytes: {
                        let mut seen = std::collections::HashSet::new();
                        ut.programs
                            .iter()
                            .chain(&ut.stream_programs)
                            .filter(|(at, _, hash)| seen.insert((*hash, at % 64)))
                            .map(|(_, words, _)| words.len() as u64 * 4)
                            .sum()
                    },
                    store_by_hash_bytes: by_hash.iter().map(|&(_, b)| b as u64).sum(),
                    store_hashes: by_hash,
                    cache_held_bytes: unit.programs.held_bytes(),
                    cache_bytes: region.end - region.base,
                })
            })
            .collect())
    }

    /// Every unit with lists the host has not seen finish, from the host's record alone (no device
    /// access): its tile, its oldest such list (number and name: the last seen finished is the one
    /// before), how many, and the newest issued. What a failure's report names first, on both cards.
    #[doc(hidden)]
    pub fn probe_unfinished(&self) -> Vec<String> {
        self.units
            .iter()
            .filter_map(|unit| {
                let (first, last) = (unit.queued.front()?, unit.queued.back()?);
                Some(format!(
                    "({}, {}): oldest unfinished {} `{}`, {} queued, newest issued {} `{}`",
                    unit.tile.x(),
                    unit.tile.y(),
                    first.number,
                    first.what,
                    unit.queued.len(),
                    last.number,
                    last.what
                ))
            })
            .collect()
    }

    /// Unit `u`'s lists still queued on the host's record, number and name, oldest first: what a
    /// failure's report names first, with no device access.
    #[doc(hidden)]
    pub fn probe_queued(&self, u: usize) -> Vec<(u32, &'static str)> {
        self.units
            .get(u)
            .map(|unit| unit.queued.iter().map(|q| (q.number, q.what)).collect())
            .unwrap_or_default()
    }

    /// Unit `u`'s last list queued and last finished, for a failure's report (`None`: its mover
    /// is not running). Two reads; never on the normal path.
    #[doc(hidden)]
    pub fn probe_unit_queue(&mut self, u: usize) -> Option<(u32, u32)> {
        let Session { dev, units, .. } = self;
        let unit = units.get(u)?;
        let (r, m) = (unit.resident.as_ref()?, unit.mover.as_ref()?);
        m.queue_state(dev, r.window()).ok()
    }

    /// Is a capture open?
    pub fn capturing(&self) -> bool {
        self.capture.is_some()
    }

    /// Has an op failed inside the open capture? Its [`Session::end_trace`] then refuses it,
    /// keeping nothing, whatever else is captured.
    pub fn capture_failed(&self) -> bool {
        self.capture.as_ref().is_some_and(|c| c.failed.is_some())
    }

    /// Overwrite `t`'s values in place (`DramTensor::write`): a trace's input
    /// between replays. Queued behind what is queued, which may read it
    /// (`Session::dma_upload`); through the BAR, it waits for that instead.
    pub fn write(&mut self, t: &DramTensor, values: &[f32]) -> Result<(), TensorError> {
        self.refuse_while_capturing("write")?;
        self.drop_twin(t)?;
        t.expect("a write of FP32 values", tensor::Elem::F32)?;
        self.write_src(t, Src::F32(values), false)
    }

    /// Overwrite `t`'s values in place as raw bits: a trace's integer, bool,
    /// or bit-encoded input between replays.
    pub fn write_bits(&mut self, t: &DramTensor, values: &[u32]) -> Result<(), TensorError> {
        self.refuse_while_capturing("write")?;
        self.drop_twin(t)?;
        self.write_src(t, Src::Bits(values), false)
    }

    /// Free GDDR bytes on the fullest channel.
    pub fn dram_free_bytes(&self) -> u64 {
        self.dram.as_ref().map_or(0, |d| d.alloc.free_bytes())
    }

    /// Explicit reduced-Src matrix arithmetic; outputs accumulate/store F32.
    /// Only RHS row, column and scalar broadcasts are accepted.
    pub fn matrix_eltwise(
        &mut self,
        op: crate::matrix_eltwise::MatrixEltwiseOp,
        a: &DramTensor,
        b: &DramTensor,
        precision: crate::matrix_eltwise::SrcPrecision,
        fidelity: Fidelity,
    ) -> Result<DramTensor, TensorError> {
        use crate::matrix_eltwise as m;
        a.expect("matrix elementwise", tensor::Elem::F32)?;
        b.expect("matrix elementwise", tensor::Elem::F32)?;
        let dims = [a.rows, a.cols];
        let broadcast = m::broadcast(dims, [b.rows, b.cols])?;
        let units = self.spread_for(dims[0].div_ceil(32) * dims[1].div_ceil(32));
        let simulated = self.dev.transport().is_simulated();
        let work = m::build(
            &mut self.dram_state()?.alloc,
            &a.placement,
            &b.placement,
            dims,
            m::Config {
                packed: false,
                simulated,
                precision,
                fidelity,
                op,
                broadcast,
                tail: None,
            },
            units,
        )?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// Two matrix stages with an explicit truncated Src precision boundary.
    /// Accepts equal-shape resident F32 operands; allocates only the final F32
    /// output. Padding is undefined, as for matrix elementwise arithmetic.
    pub fn matrix_eltwise_chain(
        &mut self,
        first: crate::matrix_eltwise::MatrixEltwiseOp,
        tail: crate::matrix_eltwise::MatrixChainTail,
        a: &DramTensor,
        b: &DramTensor,
        precision: crate::matrix_eltwise::SrcPrecision,
        fidelity: Fidelity,
    ) -> Result<DramTensor, TensorError> {
        use crate::matrix_eltwise as m;
        a.expect("matrix chain", tensor::Elem::F32)?;
        b.expect("matrix chain", tensor::Elem::F32)?;
        let dims = [a.rows, a.cols];
        if dims != [b.rows, b.cols] {
            return Err(TensorError::Shape(
                "matrix chain requires equal shapes".into(),
            ));
        }
        let units = self.spread_for(dims[0].div_ceil(32) * dims[1].div_ceil(32));
        let simulated = self.dev.transport().is_simulated();
        let work = m::build(
            &mut self.dram_state()?.alloc,
            &a.placement,
            &b.placement,
            dims,
            m::Config {
                packed: false,
                simulated,
                precision,
                fidelity,
                op: first,
                broadcast: m::SrcBroadcast::None,
                tail: Some(tail),
            },
            units,
        )?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// Packed BF16 operands stay packed through unpack; the result is F32.
    pub fn matrix_eltwise_bf16(
        &mut self,
        op: crate::matrix_eltwise::MatrixEltwiseOp,
        a: &crate::bf16::Bf16Tensor,
        b: &crate::bf16::Bf16Tensor,
        fidelity: Fidelity,
    ) -> Result<DramTensor, TensorError> {
        use crate::matrix_eltwise as m;
        let dims = [a.rows, a.cols];
        let broadcast = m::broadcast(dims, [b.rows, b.cols])?;
        let units = self.spread_for(dims[0].div_ceil(32) * dims[1].div_ceil(32));
        let simulated = self.dev.transport().is_simulated();
        let work = m::build(
            &mut self.dram_state()?.alloc,
            &a.placement,
            &b.placement,
            dims,
            m::Config {
                packed: true,
                simulated,
                precision: m::SrcPrecision::Bf16,
                fidelity,
                op,
                broadcast,
                tail: None,
            },
            units,
        )?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// Element-wise `a (op) b` in GDDR, on the SFPU ([`tensor::sfpu_eltwise`]).
    /// An op with no SFPU program is refused: the data mover does no
    /// arithmetic.
    pub fn eltwise(
        &mut self,
        op: tensor::Eltwise,
        a: &DramTensor,
        b: Option<&DramTensor>,
    ) -> Result<DramTensor, TensorError> {
        self.eltwise3(op, a, b, None)
    }

    /// [`Session::eltwise`] with a ternary op's third operand
    /// (`sfpu::ops::kind_sfpu::MASK_WHERE`): the SFPU's alone.
    pub fn eltwise3(
        &mut self,
        op: tensor::Eltwise,
        a: &DramTensor,
        b: Option<&DramTensor>,
        c: Option<&DramTensor>,
    ) -> Result<DramTensor, TensorError> {
        self.eltwise3_as(op, a, b, c, None)
    }

    /// [`Session::eltwise3`] with the result's element type asked for
    /// (`tensor::eltwise_formats_as`): `Elem::BF16` for an op whose result is F32 on F32 operands
    /// rounds that result once, ties-even, before its BF16 pack -- bit for bit the op then
    /// [`Session::bf16_from_f32`]'s narrowing, as one op.
    pub fn eltwise3_as(
        &mut self,
        op: tensor::Eltwise,
        a: &DramTensor,
        b: Option<&DramTensor>,
        c: Option<&DramTensor>,
        out: Option<tensor::Elem>,
    ) -> Result<DramTensor, TensorError> {
        use tensor::OpPadding;
        // The session's math mode picks the program: an Approx twin has a kind
        // of its own, so every memo and cache key below carries the mode.
        let op = op.in_mode(self.math);
        let units = self.spread_for(tiles_of(a).max(b.map_or(0, tiles_of)));
        let units = self.follow_runs(a, units);
        let overlap = self.overlap();
        let (kind, bcast) = tensor::broadcast_of(op, a, b)?;
        let operands: Vec<&DramTensor> = [Some(a), b, c].into_iter().flatten().collect();
        let out_elem = tensor::result_elem(kind, tensor::eltwise_formats_as(kind, &operands, out)?);
        let reduces = crate::sfpu::chain::get(kind).is_some_and(|ch| ch.reduces().is_some());
        // A reducing chain's result is one row whatever its operands' (its tile row's row 0): its
        // twin is that row's (`tensor::row_twins`).
        let rows = match reduces && a.rows <= 32 && tensor::row_twins() {
            true => 1,
            false => a.rows,
        };
        let twin = self.new_twin(rows, a.cols, out_elem)?;
        let alloc = &mut self.dram_state()?.alloc;
        // The SFPU's, or refused: the mover only moves data.
        let work =
            match tensor::sfpu_eltwise_as(alloc, op, a, b, c, units, overlap, twin.as_ref(), out) {
                Ok(Some(work)) => work,
                other => {
                    if let Some(twin) = twin {
                        self.free(twin)?;
                    }
                    other?;
                    return Err(TensorError::Shape(format!(
                        "element-wise {kind:#x} with {bcast:?}: no SFPU program computes it"
                    )));
                }
            };
        let out = self.execute_on(work, units, RESET_BUDGET);
        self.keep_twin(&out, twin)?;
        let out = out?;
        self.last_runs = Some((out.placement.clone(), tiles_of(&out), units));
        out.set_pad(match tensor::eltwise_rows(kind, a.rows) {
            // A row sum's result is its row 0; the links after it compute the others too.
            _ if reduces => tensor::Pad::Undefined,
            // Rows past `a`'s are left as `Dst` held them.
            32 => op.produces(&[Some(a), b, c].into_iter().flatten().collect::<Vec<_>>()),
            _ => tensor::Pad::Undefined,
        });
        Ok(out)
    }

    /// [`Session::eltwise3`] over blocks of resident tensors
    /// ([`tensor::sfpu_eltwise_blocks`]): each operand read where it lies, at
    /// its parent's row stride, the result a new tensor of `a`'s block's dims.
    pub fn eltwise_blocks(
        &mut self,
        op: tensor::Eltwise,
        a: tensor::BlockOperand<'_>,
        b: Option<tensor::BlockOperand<'_>>,
        c: Option<tensor::BlockOperand<'_>>,
    ) -> Result<DramTensor, TensorError> {
        self.eltwise_blocks_as(op, a, b, c, None)
    }

    /// [`Session::eltwise_blocks`] with the result's element type asked for, as
    /// [`Session::eltwise3_as`] takes it.
    pub fn eltwise_blocks_as(
        &mut self,
        op: tensor::Eltwise,
        a: tensor::BlockOperand<'_>,
        b: Option<tensor::BlockOperand<'_>>,
        c: Option<tensor::BlockOperand<'_>>,
        out: Option<tensor::Elem>,
    ) -> Result<DramTensor, TensorError> {
        use tensor::OpPadding;
        let op = op.in_mode(self.math);
        let tiles = |x: &tensor::BlockOperand<'_>| x.dims[0].div_ceil(32) * x.dims[1].div_ceil(32);
        let units = self.spread_for(tiles(&a).max(b.as_ref().map_or(0, tiles)));
        let overlap = self.overlap();
        let shapes: Vec<DramTensor> = [Some(a), b, c]
            .into_iter()
            .flatten()
            .map(|x| x.shape_only())
            .collect();
        let (kind, _) = tensor::broadcast_of(op, &shapes[0], b.is_some().then(|| &shapes[1]))?;
        let out_elem = tensor::result_elem(
            kind,
            tensor::eltwise_formats_as(kind, &shapes.iter().collect::<Vec<_>>(), out)?,
        );
        let twin = self.new_twin(a.dims[0], a.dims[1], out_elem)?;
        let alloc = &mut self.dram_state()?.alloc;
        let work = match crate::tile_op::eltwise_as(op, a, b, c, twin.as_ref(), out)
            .and_then(|o| o.map(|mut o| o.build(alloc, units, overlap)).transpose())
        {
            Ok(Some(work)) => work,
            other => {
                if let Some(twin) = twin {
                    self.free(twin)?;
                }
                other?;
                return Err(TensorError::Shape(format!(
                    "element-wise {:#x} on blocks: no SFPU program computes it",
                    op.kind
                )));
            }
        };
        let out = self.execute_on(work, units, RESET_BUDGET);
        self.keep_twin(&out, twin)?;
        let out = out?;
        let shapes: Vec<DramTensor> = [Some(a), b, c]
            .into_iter()
            .flatten()
            .map(|x| x.shape_only())
            .collect();
        let (kind, _) = tensor::broadcast_of(op, &shapes[0], b.is_some().then(|| &shapes[1]))?;
        out.set_pad(match tensor::eltwise_rows(kind, a.dims[0]) {
            // Rows past `a`'s are left as `Dst` held them.
            32 => op.produces(&shapes.iter().collect::<Vec<_>>()),
            _ => tensor::Pad::Undefined,
        });
        Ok(out)
    }

    /// [`Session::eltwise_blocks_as`] writing into `into` (a view of a tensor the caller holds,
    /// `DramTensor::cols_view`), of `a`'s block's dims and the result's element type: tensor
    /// parallelism's element-wise op on each card's columns of a whole-width tensor, which an
    /// exchange then completes with no join (`docs/guide/multi-card.md`). Any twin
    /// of `into`'s allocation is dropped.
    pub fn eltwise_blocks_into(
        &mut self,
        op: tensor::Eltwise,
        a: tensor::BlockOperand<'_>,
        b: Option<tensor::BlockOperand<'_>>,
        c: Option<tensor::BlockOperand<'_>>,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        use tensor::OpPadding;
        self.drop_twin(into)?;
        let op = op.in_mode(self.math);
        let tiles = |x: &tensor::BlockOperand<'_>| x.dims[0].div_ceil(32) * x.dims[1].div_ceil(32);
        let units = self.spread_for(tiles(&a).max(b.as_ref().map_or(0, tiles)));
        let overlap = self.overlap();
        let shapes: Vec<DramTensor> = [Some(a), b, c]
            .into_iter()
            .flatten()
            .map(|x| x.shape_only())
            .collect();
        let (kind, _) = tensor::broadcast_of(op, &shapes[0], b.is_some().then(|| &shapes[1]))?;
        let out = (into.elem == tensor::Elem::BF16).then_some(tensor::Elem::BF16);
        let alloc = &mut self.dram_state()?.alloc;
        let work = match crate::tile_op::eltwise_as(op, a, b, c, None, out).and_then(|o| {
            o.map(|mut o| o.build_into(alloc, units, overlap, Some(into)))
                .transpose()
        }) {
            Ok(Some(work)) => work,
            other => {
                other?;
                return Err(TensorError::Shape(format!(
                    "element-wise {:#x} on blocks: no SFPU program computes it",
                    op.kind
                )));
            }
        };
        self.execute_on(work, units, RESET_BUDGET)?;
        into.set_pad(match tensor::eltwise_rows(kind, a.dims[0]) {
            32 => op.produces(&shapes.iter().collect::<Vec<_>>()),
            _ => tensor::Pad::Undefined,
        });
        Ok(())
    }

    /// `x^y` as `powf` (S4, 10.2d): `e^(y ln|x|)` and the special values, one
    /// SFPU op (`POW`, `POW_S`, `POW_I`); within `sfpu::ops::pow_bound`. `y`
    /// the same shape as `x`, a scalar, or an `I32` tensor (`as f32` in the
    /// program).
    pub fn pow(&mut self, x: &DramTensor, y: PowExponent<'_>) -> Result<DramTensor, TensorError> {
        use crate::sfpu::ops::kind_sfpu::*;
        let op = |kind, scalar| tensor::Eltwise {
            kind,
            scalar,
            scalar2: 0.0,
        };
        let (op, t) = match y {
            PowExponent::Tensor(t) => (op(POW, 0.0), Some(t)),
            PowExponent::Int(t) => (op(POW_I, 0.0), Some(t)),
            PowExponent::Scalar(s) => (op(POW_S, s), None),
        };
        if let Some(t) = t {
            if (t.rows, t.cols) != (x.rows, x.cols) {
                return Err(TensorError::Shape(format!(
                    "pow: an exponent [{}, {}] for [{}, {}]",
                    t.rows, t.cols, x.rows, x.cols
                )));
            }
        }
        self.eltwise(op, x, t)
    }

    /// `t`, bit for bit, as a tensor of its own ([`tensor::copy`]): data
    /// movement only, any element type.
    /// `t` (BF16, `[2..=8, K]`, `K` whole tiles) stacked ([`tensor::stack_rows`]): what a product of
    /// those rows reads as its `A` ([`Session::set_stacked_a`]).
    pub fn stack_rows(&mut self, t: &DramTensor) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(t.grid()[1]);
        let work = tensor::stack_rows(&mut self.dram_state()?.alloc, t, units)?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// `t` (`[1, K]`, `K` whole tiles) laid out `[K / 32, 32]` ([`tensor::pack_row`]), on every
    /// unit: what a one-row product reads as its packed `A` ([`Session::set_packed_thin_a`]).
    pub fn pack_row(&mut self, t: &DramTensor) -> Result<DramTensor, TensorError> {
        let units = self.units.len();
        let work = tensor::pack_row(&mut self.dram_state()?.alloc, t, units)?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// `t`'s rows (FP32 `[m, n]` of one tile row, `m` at most [`tensor::DENSE_ROWS_MAX`]) written
    /// into `dense` in the dense form ([`tensor::rows_to_dense_jobs`]): a row-parallel product's
    /// partial as one exchange moves it (`docs/guide/multi-card.md`). Data
    /// movement only, bit for bit; `dense`'s padding claim drops to undefined.
    pub fn rows_to_dense(&mut self, t: &DramTensor, dense: &DramTensor) -> Result<(), TensorError> {
        self.drop_twin(dense)?;
        let units = self.spread_for(t.grid()[1]);
        let jobs = tensor::rows_to_dense_jobs(t, dense, units)?;
        let desc = crate::graph::OpDesc::new("rows_to_dense", [t], [dense]);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        dense.set_pad(tensor::Pad::Undefined);
        Ok(())
    }

    /// [`Session::rows_to_dense`] dealt as the product that wrote `t` (`writers`: the job of the
    /// product's `jobs` that wrote each tile, [`tensor::tile_writers`]): each tile packed by the
    /// same job, so on the same unit, with the same spread. A trace's barrier analysis then finds
    /// no unit of the pack reading another's writes and drops the barrier between them
    /// (`crate::barriers`): in a trace, the product writes its rows dense. `None` packs on the
    /// pack's own deal (bit for bit the same).
    fn rows_to_dense_dealt(
        &mut self,
        t: &DramTensor,
        dense: &DramTensor,
        writers: Option<&[usize]>,
        jobs: usize,
        spread: usize,
    ) -> Result<bool, TensorError> {
        let Some(writers) = writers else {
            self.rows_to_dense(t, dense)?;
            return Ok(false);
        };
        self.drop_twin(dense)?;
        let jobs = tensor::rows_to_dense_dealt_jobs(t, dense, writers, jobs)?;
        let desc = crate::graph::OpDesc::new("rows_to_dense", [t], [dense]);
        self.submit_jobs_on(jobs, desc, spread, RESET_BUDGET)?;
        dense.set_pad(tensor::Pad::Undefined);
        Ok(true)
    }

    /// What the last [`Session::matmul_dram_half_dense`] did with its pack: `Some(true)` dealt as
    /// its product (in a trace, no barrier between them), `Some(false)` on its own deal (the
    /// product's jobs gave some tile no single writer).
    #[doc(hidden)]
    pub fn probe_last_dense_dealt(&self) -> Option<bool> {
        self.last_dense_dealt
    }

    /// [`Session::matmul_dram_half_into`], its result's rows then written into `dense` in the dense
    /// form ([`Session::rows_to_dense`]) by the units that wrote them: in a trace, with no barrier
    /// between (a row-parallel product's partial as one exchange moves it,
    /// `docs/guide/multi-card.md`). `into` keeps the row form.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_half_dense(
        &mut self,
        a: &DramTensor,
        k0: usize,
        half: &DramTensor,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        into: &DramTensor,
        dense: &DramTensor,
    ) -> Result<(), TensorError> {
        // Checked before the product runs: a refusal leaves nothing half done.
        tensor::rows_to_dense_jobs(into, dense, 1)?;
        // Passed down this product's own call, never left on the session: a product the session
        // measures first (a block's candidates, timed in traces of their own) must not take it.
        self.last_dense_dealt = None;
        self.matmul_dram_half_with(a, k0, half, route, fidelity, budget, into, Some(dense))?;
        // A path that built no jobs here packed nothing: packed on its own deal.
        if self.last_dense_dealt.is_none() {
            self.rows_to_dense(into, dense)?;
            self.last_dense_dealt = Some(false);
        }
        Ok(())
    }

    /// A dense form ([`Session::rows_to_dense`]) back into `into`'s rows (the `[m, n]` it was made
    /// from: [`tensor::rows_from_dense_jobs`]); `into`'s other rows are left as they were, and its
    /// padding claim drops to undefined.
    pub fn rows_from_dense(
        &mut self,
        dense: &DramTensor,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        self.drop_twin(into)?;
        let units = self.spread_for(into.grid()[1]);
        let jobs = tensor::rows_from_dense_jobs(dense, into, units)?;
        let desc = crate::graph::OpDesc::new("rows_from_dense", [dense], [into]);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        into.set_pad(tensor::Pad::Undefined);
        Ok(())
    }

    pub fn copy(&mut self, t: &DramTensor) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(tiles_of(t));
        let work = tensor::copy(&mut self.dram_state()?.alloc, t, units)?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(if t.pad() == tensor::Pad::Zero {
            tensor::Pad::Zero
        } else {
            tensor::Pad::Undefined
        });
        Ok(out)
    }

    /// Copy logical datums bit for bit through the Tensix L1 mover. Output
    /// padding is physically zero. Explicit, single-card operation; row views
    /// are supported. B reads on NoC0 and NC writes on NoC1.
    pub fn copy_xmov(&mut self, source: &DramTensor) -> Result<DramTensor, TensorError> {
        self.movement_xmov(Some(source), [source.rows, source.cols], source.elem)
    }

    /// Create physically zeroed 32-bit storage through the Tensix L1 mover.
    pub fn zeros_xmov(
        &mut self,
        dims: [usize; 2],
        elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        self.movement_xmov(None, dims, elem)
    }

    fn movement_xmov(
        &mut self,
        source: Option<&DramTensor>,
        dims: [usize; 2],
        elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        crate::local_movement::geometry(dims, 4)?;
        let out = DramTensor::alloc_elem(&mut self.dram_state()?.alloc, dims[0], dims[1], elem)?;
        let jobs = match crate::local_movement::jobs(
            source.map(|s| &s.placement),
            &out.placement,
            dims,
            4,
        ) {
            Ok(jobs) => jobs,
            Err(error) => {
                self.dram_state()?.alloc.free(&out.placement);
                return Err(error);
            }
        };
        out.set_pad(tensor::Pad::Zero);
        let desc =
            crate::graph::OpDesc::placed("xmov", source.map(|s| &s.placement), [&out.placement]);
        self.execute(tensor::Work { out, jobs, desc }, RESET_BUDGET)
    }

    /// Copy raw BF16 storage bits through Tensix, with physically zero padding.
    pub fn copy_bf16_xmov(
        &mut self,
        source: &crate::bf16::Bf16Tensor,
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        self.movement_bf16_xmov(Some(source), [source.rows, source.cols])
    }

    /// Create raw BF16 positive zero storage through the Tensix L1 mover.
    pub fn zeros_bf16_xmov(
        &mut self,
        dims: [usize; 2],
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        self.movement_bf16_xmov(None, dims)
    }

    fn movement_bf16_xmov(
        &mut self,
        source: Option<&crate::bf16::Bf16Tensor>,
        dims: [usize; 2],
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        let tiles = crate::local_movement::geometry(dims, 2)?;
        let out = crate::bf16::Bf16Tensor {
            rows: dims[0],
            cols: dims[1],
            placement: self
                .dram_state()?
                .alloc
                .alloc_slots(tiles, tt_isa::dm::BF16_TILE_SLOT)?,
        };
        let desc = crate::graph::OpDesc::placed(
            "bf16 xmov",
            source.map(|s| &s.placement),
            [&out.placement],
        );
        let result =
            crate::local_movement::jobs(source.map(|s| &s.placement), &out.placement, dims, 2)
                .and_then(|jobs| self.submit_jobs(jobs, desc, RESET_BUDGET));
        if let Err(error) = result {
            self.dram_state()?.alloc.free(&out.placement);
            return Err(error);
        }
        Ok(out)
    }

    /// Copy an F32 rectangle through unpacker XY counters and Dst, bit for bit.
    /// Column origin and width must be multiples of sixteen; row boundaries
    /// may be ragged. Only logical datums are read; output padding is zero.
    pub fn copy_rect_adc(
        &mut self,
        source: &DramTensor,
        origin: [usize; 2],
        dims: [usize; 2],
    ) -> Result<DramTensor, TensorError> {
        let work = crate::adc_copy::build(&mut self.dram_state()?.alloc, source, origin, dims)?;
        self.execute(work, RESET_BUDGET)
    }

    /// The causal depthwise convolution of `x` (`[t, c]`, F32) after `state`'s `past = (k - 1)
    /// dilation` rows (`[past, c]`), with `taps` (`[k, c]`, row `j` the window's `j`th input, the
    /// oldest first) at `dilation`, then `epilogue`, as one op (`crate::causal_conv`): bit for bit
    /// the window's `cat`, a slice, product and sum a tap in tap order, and the epilogue's own
    /// ops. `[t, c]`, its padding undefined. The state is read, not advanced.
    pub fn causal_conv(
        &mut self,
        x: &DramTensor,
        state: &DramTensor,
        taps: &DramTensor,
        dilation: usize,
        epilogue: crate::causal_conv::Epilogue,
    ) -> Result<DramTensor, TensorError> {
        self.causal_conv_cols(x, None, state, taps, dilation, epilogue)
    }

    /// [`Session::causal_conv`] of the column window `x_cols` of `x` (`None`: all of it), read
    /// where it lies: a column slice of a joined projection needs no copy
    /// (`crate::causal_conv::Cols`). The same bits as the op on a copy of the window.
    pub fn causal_conv_cols(
        &mut self,
        x: &DramTensor,
        x_cols: Option<crate::causal_conv::Cols>,
        state: &DramTensor,
        taps: &DramTensor,
        dilation: usize,
        epilogue: crate::causal_conv::Epilogue,
    ) -> Result<DramTensor, TensorError> {
        let cols = x_cols.map_or(x.cols, |w| w.cols);
        let units = self.spread_for(x.rows.div_ceil(32) * cols.div_ceil(32));
        let work = crate::causal_conv::build(
            &mut self.dram_state()?.alloc,
            x,
            x_cols,
            state,
            taps,
            dilation,
            epilogue,
            units,
        )?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// A padded chunk's next convolution state, `[past, c]`: the rows of the window `[state, x]`
    /// (`x` `[t, c]`, or the column window `x_cols` of a wider `x`) that `index`
    /// (`crate::causal_conv::carry_index`, I32 `[past + 2, 32]`) names, as one op of moves
    /// (`crate::causal_conv::build_carry`): bit for bit the window's row select. Its padding is
    /// undefined.
    pub fn conv_carry(
        &mut self,
        x: &DramTensor,
        x_cols: Option<crate::causal_conv::Cols>,
        state: &DramTensor,
        index: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(state.grid()[1]);
        let work = crate::causal_conv::build_carry(
            &mut self.dram_state()?.alloc,
            x,
            x_cols,
            state,
            index,
            units,
        )?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// Copy complete F32 Y/X planes from a W/Z rectangle, preserving raw bits.
    /// Source storage is `[W * Z * Y, X]`; output is `[dims[0] * dims[1] * Y, X]`.
    /// Reads only logical datums and produces zero padding, including ragged planes.
    pub fn copy_planes_adc(
        &mut self,
        source: &DramTensor,
        shape: [usize; 4],
        origin: [usize; 2],
        dims: [usize; 2],
    ) -> Result<DramTensor, TensorError> {
        let work = crate::adc_copy::build_planes(
            &mut self.dram_state()?.alloc,
            source,
            shape,
            origin,
            dims,
        )?;
        self.execute(work, RESET_BUDGET)
    }

    /// Copy `src`, bit for bit, into an existing allocated tensor `dst`.
    pub fn copy_into(&mut self, src: &DramTensor, dst: &DramTensor) -> Result<(), TensorError> {
        self.copy_all_into(&[(src, dst)])
    }

    /// [`Session::copy_into`] of each pair, as one op ([`tensor::copy_all_into`]): many small tensors
    /// cost the host the lists of one.
    pub fn copy_all_into(
        &mut self,
        pairs: &[(&DramTensor, &DramTensor)],
    ) -> Result<(), TensorError> {
        if pairs.is_empty() {
            return Ok(());
        }
        let units = self.spread_for(pairs.iter().map(|(src, _)| tiles_of(src)).sum());
        let (jobs, desc) = tensor::copy_all_into(pairs, units)?;
        for (_, dst) in pairs {
            self.drop_twin(dst)?;
        }
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        for (src, dst) in pairs {
            dst.set_pad(match src.pad() {
                tensor::Pad::Zero => tensor::Pad::Zero,
                _ => tensor::Pad::Undefined,
            });
        }
        Ok(())
    }

    /// Preserve BFP exponent groups and packed bits in an existing allocation.
    pub fn copy_into_bfp(
        &mut self,
        src: &crate::bfp::BfpTensor,
        dst: &crate::bfp::BfpTensor,
    ) -> Result<(), TensorError> {
        let jobs = crate::bfp::copy_into(src, dst)?;
        let desc =
            crate::graph::OpDesc::placed("bfp copy_into", [&src.placement], [&dst.placement]);
        self.submit_jobs(jobs, desc, RESET_BUDGET)
    }

    /// Copy logical BF16 payloads into an existing allocation, without conversion: whole tiles
    /// as tiles, a ragged edge's padding zero ([`crate::bf16::copy_into`]). Parameter-update
    /// traces and a batched decode's cache use this to retain the original buffer identity.
    ///
    /// A tensor of whole tiles is runs of them (`READ_RUN` / `WRITE_RUN`, which step by its BF16
    /// slots), a job a run, as [`Session::copy_into`] moves an F32 one: a job a tile moved a 1.7B
    /// sequence's 2 MiB cache tensor at ~1.7 GB/s (W3, profile `1795293020`).
    pub fn copy_into_bf16(
        &mut self,
        src: &crate::bf16::Bf16Tensor,
        dst: &crate::bf16::Bf16Tensor,
    ) -> Result<(), TensorError> {
        if [src.rows, src.cols] == [dst.rows, dst.cols]
            && dst.rows % 32 == 0
            && dst.cols % 32 == 0
            && dst.rows > 0
            && dst.cols > 0
        {
            let wide = |t: &crate::bf16::Bf16Tensor| {
                DramTensor::from_bf16(t.clone(), tensor::Pad::Undefined)
            };
            let (s, d) = (wide(src), wide(dst));
            let units = self.spread_for(tiles_of(&s));
            let work = tensor::copy_into(&s, &d, units)?;
            return self.submit_jobs_on(work.jobs, work.desc, units, RESET_BUDGET);
        }
        let (jobs, desc) = crate::bf16::copy_into(src, dst)?;
        self.submit_jobs(jobs, desc, RESET_BUDGET)
    }

    /// Repack logical source coordinates into a new matrix on the card.
    /// Preserves bits and leaves ragged output padding undefined.
    ///
    /// A one-row F32 result over a long row writes its packed twin as it is assembled
    /// (`tensor::row_twins`, [`Session::set_packed_twins`]): a product or a norm after it reads
    /// the row with no packing op.
    pub fn repack(
        &mut self,
        t: &DramTensor,
        sources: &[[usize; 2]],
        dims: [usize; 2],
    ) -> Result<DramTensor, TensorError> {
        self.repack_many(
            &[t],
            &sources.iter().map(|&at| (0, at)).collect::<Vec<_>>(),
            dims,
        )
    }

    /// One row's runs of `t` laid out as the rows of a new tensor ([`tensor::split_row`],
    /// [`tensor::RowSplit`]): a head split of a one-row projection, spread over as many units as it
    /// has source tiles. Bit for bit; padding undefined. One F32 output row of whole tiles writes
    /// its packed twin as it moves, as [`Session::repack`]'s does (one row of a multi-row result,
    /// read by a norm or a product).
    pub fn split_row(
        &mut self,
        t: &DramTensor,
        s: tensor::RowSplit,
    ) -> Result<DramTensor, TensorError> {
        let twin = match t.elem {
            tensor::Elem::F32 if s.rows == 1 && s.w % 32 == 0 && tensor::row_twins() => {
                self.new_twin(1, s.w, tensor::Elem::F32)?
            }
            _ => None,
        };
        // A job a run of source tiles: as many units as tiles, up to every unit.
        let units = self.units.len().max(1);
        let work =
            match tensor::split_row(&mut self.dram_state()?.alloc, t, s, units, twin.as_ref()) {
                Ok(work) => work,
                Err(e) => {
                    if let Some(twin) = twin {
                        self.free(twin)?;
                    }
                    return Err(e);
                }
            };
        let units = work.jobs.len().clamp(1, self.units.len().max(1));
        let out = self.execute_on(work, units, RESET_BUDGET);
        self.keep_twin(&out, twin)?;
        let out = out?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// A `[1, n]` row of 32-bit datums folded into `dims` (`[ceil(n / cols), cols]`), the
    /// positions past `n` set to `fill`'s bits ([`tensor::fold_row`]): a wide row's tiles, one row
    /// of 32 each, as tiles of 32. Bit for bit; host work a few entries a row.
    pub fn fold_row(
        &mut self,
        t: &DramTensor,
        dims: [usize; 2],
        fill: u32,
    ) -> Result<DramTensor, TensorError> {
        let work = tensor::fold_row(&mut self.dram_state()?.alloc, t, dims, fill)?;
        // A job an output tile, each its 32 source rows' reads: as many units as jobs (the eager
        // spread by output size gave a 200,058-token row's 224 jobs a few units, ~5 ms).
        let units = work.jobs.len().clamp(1, self.units.len().max(1));
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// `t` (`[rows, k]`) laid out as a column-block operand ([`tensor::spread_cols`]): a job an
    /// output tile, on as many units as jobs. Its rows past `t`'s are undefined.
    pub fn spread_cols(&mut self, t: &DramTensor) -> Result<DramTensor, TensorError> {
        let work = tensor::spread_cols(&mut self.dram_state()?.alloc, t)?;
        let units = work.jobs.len().clamp(1, self.units.len().max(1));
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// [`Session::eltwise3`] where `b` or `c` is a column-block operand (`spread`: its blocks'
    /// tiles, `0` for an operand of `a`'s shape; [`crate::tile_op::eltwise_spread`]), made by
    /// [`Session::spread_cols`]: bit for bit the op over that operand spread to `a`'s shape. A
    /// one-row result writes its packed twin as [`Session::eltwise3`]'s does. Its padding is
    /// undefined.
    pub fn eltwise3_spread(
        &mut self,
        op: tensor::Eltwise,
        a: &DramTensor,
        b: Option<&DramTensor>,
        c: Option<&DramTensor>,
        spread: [usize; 2],
    ) -> Result<DramTensor, TensorError> {
        let op = op.in_mode(self.math);
        let units = self.spread_for(tiles_of(a));
        let units = self.follow_runs(a, units);
        let overlap = self.overlap();
        let twin = self.new_twin(a.rows, a.cols, tensor::output_elem(op.kind))?;
        let alloc = &mut self.dram_state()?.alloc;
        let whole = tensor::BlockOperand::whole;
        let work = match crate::tile_op::eltwise_spread(
            op,
            whole(a),
            b.map(whole),
            c.map(whole),
            spread,
            twin.as_ref(),
            None,
        )
        .and_then(|o| o.map(|mut o| o.build(alloc, units, overlap)).transpose())
        {
            Ok(Some(work)) => work,
            other => {
                if let Some(twin) = twin {
                    self.free(twin)?;
                }
                other?;
                return Err(TensorError::Shape(format!(
                    "element-wise {:#x} with a column-block operand: no SFPU program computes it",
                    op.kind
                )));
            }
        };
        let out = self.execute_on(work, units, RESET_BUDGET);
        self.keep_twin(&out, twin)?;
        let out = out?;
        self.last_runs = Some((out.placement.clone(), tiles_of(&out), units));
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Copy raw datums from multiple resident inputs using logical geometry.
    /// A one-row result writes its packed twin as [`Session::repack`]'s does.
    pub fn repack_many(
        &mut self,
        inputs: &[&DramTensor],
        sources: &[(usize, [usize; 2])],
        dims: [usize; 2],
    ) -> Result<DramTensor, TensorError> {
        let twin = match inputs.first() {
            Some(t) if t.elem == tensor::Elem::F32 && tensor::row_twins() => {
                self.new_twin(dims[0], dims[1], tensor::Elem::F32)?
            }
            _ => None,
        };
        let work = match tensor::repack_many(
            &mut self.dram_state()?.alloc,
            inputs,
            sources,
            dims,
            twin.as_ref(),
        ) {
            Ok(work) => work,
            Err(e) => {
                if let Some(twin) = twin {
                    self.free(twin)?;
                }
                return Err(e);
            }
        };
        let out = self.execute(work, RESET_BUDGET);
        self.keep_twin(&out, twin)?;
        let out = out?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Initialize physically packed BF16 zeros using replayable native fills.
    pub fn zeros_bf16(&mut self, dims: [usize; 2]) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        let (out, jobs, desc) = crate::bf16::zeros(&mut self.dram_state()?.alloc, dims)?;
        if let Err(error) = self.submit_jobs(jobs, desc, RESET_BUDGET) {
            self.dram_state()?.alloc.free(&out.placement);
            return Err(error);
        }
        Ok(out)
    }

    /// `input[r, indices[r, j]]` for every row `r` of `input` (`[rows, cols]`, 32-bit datums;
    /// `indices` `[rows, k]` I32, `k` 1 to `index::PICK_MANY_MAX`), `[rows, k]`, as one op: each
    /// tile row's picks by the mover (`op::INDEX_PICK`) from the resident indices, raw datums, no
    /// host index. An index outside `0..cols` stops the mover with `DOMAIN`. A gather of `k`
    /// indices a row along the last dimension (cross-entropy's pick of each row's target, `k` 1;
    /// a mixture-of-experts router's scores of its chosen experts). Past one index a row
    /// (`index::pick_many_jobs`), rows whose picks fit one transfer batch (`index::picks_fit`).
    pub fn pick_columns(
        &mut self,
        input: &DramTensor,
        indices: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        indices.expect("resident column picks", tensor::Elem::I32)?;
        let k = indices.cols;
        if indices.rows != input.rows
            || !crate::index::picks_fit(input.rows, input.cols, k)
            || input.rows == 0
            || input.cols == 0
        {
            return Err(TensorError::Shape(format!(
                "column picks of [{}, {}] by [{}, {}] indices",
                input.rows, input.cols, indices.rows, indices.cols
            )));
        }
        let out = DramTensor::alloc_elem(&mut self.dram_state()?.alloc, input.rows, k, input.elem)?;
        let mut jobs = Vec::new();
        let made = (0..input.rows).step_by(32).try_for_each(|first| {
            let rows = 32.min(input.rows - first);
            let (iv, xv, ov) = (
                input.rows_view(first, rows)?,
                indices.rows_view(first, rows)?,
                out.rows_view(first, rows)?,
            );
            jobs.extend(if k == 1 {
                crate::index::jobs(&iv.placement, &xv, &ov.placement, [rows, input.cols], 4)?
            } else {
                crate::index::pick_many_jobs(&iv.placement, &xv, &ov.placement, [rows, input.cols])?
            });
            Ok::<_, TensorError>(())
        });
        let units = self.spread_for(jobs.len());
        let mut desc = crate::graph::OpDesc::new("pick_columns", [input, indices], [&out]);
        if k == 1 && input.cols > 32 {
            // One index a row: a tile column after a row's first reloads the output tile the one
            // before wrote. Several (`index::pick_many_jobs`) write each output tile once.
            desc = desc.reading(&out);
        }
        if let Err(error) = made.and_then(|()| self.submit_jobs_on(jobs, desc, units, RESET_BUDGET))
        {
            self.dram_state()?.alloc.free(&out.placement);
            return Err(error);
        }
        out.set_pad(tensor::Pad::Zero);
        Ok(out)
    }

    /// Raw resident selection from a matrix with at most 32 logical rows.
    pub fn gather_indexed(
        &mut self,
        input: &DramTensor,
        indices: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        let out = DramTensor::alloc_elem(&mut self.dram_state()?.alloc, input.rows, 1, input.elem)?;
        let mut desc = crate::graph::OpDesc::new("gather_indexed", [input, indices], [&out]);
        if input.cols > 32 {
            // A tile column after the first reloads the output tile the one before wrote.
            desc = desc.reading(&out);
        }
        let result = crate::index::jobs(
            &input.placement,
            indices,
            &out.placement,
            [input.rows, input.cols],
            4,
        )
        .and_then(|jobs| self.submit_jobs(jobs, desc, RESET_BUDGET));
        if let Err(error) = result {
            self.dram_state()?.alloc.free(&out.placement);
            return Err(error);
        }
        out.set_pad(tensor::Pad::Zero);
        Ok(out)
    }

    /// Rows of `table` chosen by `indices`, a resident `[1, n]` I32 tensor:
    /// `out[i] = table[indices[i]]`, bit for bit, with no host address
    /// ([`crate::index::select_rows_jobs`]). An index outside `0..table.rows`
    /// is `DOMAIN` from the mover, queued as any list's error. The padding is
    /// zero where the table's is: the rows past `n` are filled with zero.
    ///
    /// Where an F32 table's rows are picked many times over ([`crate::index::dense_pays`]: a
    /// mixture of experts' dispatch), through a dense copy of it
    /// ([`Session::select_rows_dense`]), the same bits.
    pub fn select_rows(
        &mut self,
        table: &DramTensor,
        indices: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        if table.elem == tensor::Elem::F32 && crate::index::dense_pays(indices.cols, table.rows) {
            return self.select_rows_dense(table, indices);
        }
        self.select_face_rows(table, indices)
    }

    /// [`Session::select_rows`] through a copy of `table` with its rows laid dense: two ops, the
    /// copy ([`Session::dense_rows`]) and a gather that reads each pick's datums in pieces of up
    /// to 2 KB, not two face rows a tile column ([`Session::select_dense`]). An F32 table.
    pub fn select_rows_dense(
        &mut self,
        table: &DramTensor,
        indices: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        let dense = self.dense_rows(table)?;
        let out = self.select_dense(&dense, indices);
        self.free_dense(dense)?;
        out
    }

    /// A copy of the F32 `table` with its rows laid dense ([`crate::index::dense_rows_jobs`]):
    /// what [`Session::select_dense`] picks rows from. Each source tile read once, laid out as
    /// rows on the unit as [`Session::dense_build`] says, and each row's piece of a slot written
    /// in one write.
    pub fn dense_rows(
        &mut self,
        table: &DramTensor,
    ) -> Result<crate::index::DenseRows, TensorError> {
        table.expect("a dense row select's table", tensor::Elem::F32)?;
        let ct = table.grid()[1];
        let dense = DramTensor::alloc_elem(
            &mut self.dram_state()?.alloc,
            table.rows * 32,
            ct.div_ceil(32) * 32,
            table.elem,
        )?;
        dense.set_pad(tensor::Pad::Undefined);
        let units = self.spread_for(table.rows * ct);
        let desc = crate::graph::OpDesc::new("dense_rows", [table], [&dense]);
        let how = self.dense_build();
        let copied = crate::index::dense_rows_jobs(table, &dense, units, how)
            .and_then(|jobs| self.submit_jobs_on(jobs, desc, units, RESET_BUDGET));
        if let Err(e) = copied {
            self.free(dense)?;
            return Err(e);
        }
        // The copy takes whole tile columns: a row's datums past `cols` are the table's padding.
        crate::index::DenseRows::new(dense, table.rows, table.cols, table.pad())
    }

    /// Rows of a table laid dense ([`crate::index::DenseRows`]: a [`Session::dense_rows`] copy, or a
    /// product written so, [`Session::matmul_grouped_dense`]) chosen by `indices`, a resident
    /// `[1, n]` I32 tensor: `out[i] = table[indices[i]]`, bit for bit, each pick's datums read in
    /// pieces of up to 2 KB and laid out as tiles by B ([`crate::index::select_dense_jobs`]). An
    /// index outside `0..table.rows` is `DOMAIN` from the mover. The rows past `n` are zero, the
    /// columns past `table.cols` what the table's padding claim says.
    pub fn select_dense(
        &mut self,
        table: &crate::index::DenseRows,
        indices: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        let slots = table.slots();
        let out = DramTensor::alloc_elem(
            &mut self.dram_state()?.alloc,
            indices.cols,
            table.cols,
            slots.elem,
        )?;
        let units = self.spread_for(out.grid()[0] * out.grid()[1]);
        let desc = crate::graph::OpDesc::new("select_dense", [slots, indices], [&out]);
        let jobs = crate::index::select_dense_jobs(slots, table.rows, indices, &out, units);
        if let Err(error) =
            jobs.and_then(|jobs| self.submit_jobs_on(jobs, desc, units, RESET_BUDGET))
        {
            self.dram_state()?.alloc.free(&out.placement);
            return Err(error);
        }
        out.set_pad(match table.pad {
            tensor::Pad::Zero => tensor::Pad::Zero,
            _ => tensor::Pad::Undefined,
        });
        Ok(out)
    }

    /// The MoE combine as one op (`docs/guide/mixture-of-experts.md`): `out[i]` the sum,
    /// in pick order from the first, of the rows `picks[i][0..k]` of a table laid dense
    /// (`picks` a resident `[t, k]` I32 tensor, `k` at most `tensor::COMBINE_PICKS_MAX`). Bit for
    /// bit [`Session::select_dense`] of each pick column, added in order from the first
    /// (`kind::ADD` on F32, the running sum the first operand), with no pick written out: each
    /// pick's rows read in one piece a row, tileized into `Dst` by the unpacker, summed on the
    /// SFPU and packed in face order (`tensor::combine_dense_jobs`). An index outside
    /// `0..table.rows` is `DOMAIN` from the mover. The rows past `t` are zero, the columns past
    /// `table.cols` what the table's padding claim says (as a select's, and their sum's).
    pub fn combine_dense(
        &mut self,
        table: &crate::index::DenseRows,
        picks: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        picks.expect("a dense combine's picks", tensor::Elem::I32)?;
        let slots = table.slots();
        // A ragged last tile row's padding rows read a kept zero row's tile, made outside a
        // capture (as a row gather's), so no replay writes it again.
        let zero = match picks.rows % 32 {
            0 => None,
            _ => Some(self.zero_row_uncaptured(32, tensor::Elem::F32)?),
        };
        let out = DramTensor::alloc_elem(
            &mut self.dram_state()?.alloc,
            picks.rows,
            table.cols,
            tensor::Elem::F32,
        )?;
        let units = self.spread_for(out.grid()[0] * out.grid()[1]);
        let desc = crate::graph::OpDesc::new(
            "combine_dense",
            [slots, picks].into_iter().chain(zero.as_ref()),
            [&out],
        );
        let jobs = tensor::combine_dense_jobs(slots, table.rows, picks, zero.as_ref(), &out, units);
        if let Err(error) =
            jobs.and_then(|jobs| self.submit_jobs_on(jobs, desc, units, RESET_BUDGET))
        {
            self.dram_state()?.alloc.free(&out.placement);
            return Err(error);
        }
        out.set_pad(match table.pad {
            tensor::Pad::Zero => tensor::Pad::Zero,
            _ => tensor::Pad::Undefined,
        });
        Ok(out)
    }

    /// Free a table's dense rows ([`Session::free`] of its slots).
    pub fn free_dense(&mut self, table: crate::index::DenseRows) -> Result<(), TensorError> {
        self.free(table.into_slots())
    }

    /// [`Session::select_rows`] by face rows, two 64-byte reads a tile column of each pick.
    pub fn select_face_rows(
        &mut self,
        table: &DramTensor,
        indices: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        self.select_row_blocks(table, indices, 1)
    }

    /// Blocks of `block` rows (1, 2, 4, 8 or 16) of `table` chosen by `indices`, a resident `[1, n]`
    /// I32 tensor: rows `i block ..` of the `[n block, table.cols]` result are `table`'s from
    /// `indices[i] block` on, bit for bit ([`crate::index::select_rows_jobs`]), a block a read of
    /// each face. An index outside the table's whole blocks is `DOMAIN` from the mover. The padding is
    /// [`Session::select_rows`]'.
    pub fn select_row_blocks(
        &mut self,
        table: &DramTensor,
        indices: &DramTensor,
        block: usize,
    ) -> Result<DramTensor, TensorError> {
        let rows = indices.cols * block;
        let units = self.spread_for(rows.div_ceil(32) * table.cols.div_ceil(32));
        let out =
            DramTensor::alloc_elem(&mut self.dram_state()?.alloc, rows, table.cols, table.elem)?;
        let desc = crate::graph::OpDesc::new("select_rows", [table, indices], [&out]);
        let result = crate::index::select_rows_jobs(table, indices, block, &out, units)
            .and_then(|jobs| self.submit_jobs_on(jobs, desc, units, RESET_BUDGET));
        if let Err(error) = result {
            self.dram_state()?.alloc.free(&out.placement);
            return Err(error);
        }
        out.set_pad(if table.pad() == tensor::Pad::Zero {
            tensor::Pad::Zero
        } else {
            tensor::Pad::Undefined
        });
        Ok(out)
    }

    /// Rows of `table` for several taps side by side: `indices` a resident
    /// `[taps, n]` I32 tensor, the result `[n, select_taps_cols(table.cols,
    /// taps)]` with row `i` holding row `indices[t][i]` of `table` for each
    /// tap `t` from tile column `t x ceil(table.cols / 32)`
    /// ([`crate::index::select_taps_jobs`]) -- an im2col with no host
    /// address when `table` is an NHWC activation.
    ///
    /// With `zero_row`, an index may also be `table.rows`, which reads a row
    /// of zeros: what a convolution's padding taps read. It is the table's
    /// first padding row, made zero; a table with no padding row (whole tile
    /// rows) is first copied, by whole tiles, into a zeroed one a row longer.
    /// Every tap but the last takes the table's padding columns into its own,
    /// so they are made zero too whenever `taps > 1` (a matmul's `K` runs over
    /// them). Bit for bit; an index past the bound is `DOMAIN` from the mover.
    pub fn select_taps(
        &mut self,
        table: &DramTensor,
        indices: &DramTensor,
        zero_row: bool,
    ) -> Result<DramTensor, TensorError> {
        let longer = if zero_row && table.rows % 32 == 0 {
            let out = DramTensor::alloc_elem(
                &mut self.dram_state()?.alloc,
                table.rows + 1,
                table.cols,
                table.elem,
            )?;
            let copied = out
                .rows_view(0, table.rows)
                .and_then(|rows| self.copy_into(table, &rows))
                .and_then(|()| crate::index::zero_tile_row_jobs(&out, table.rows / 32))
                .and_then(|jobs| {
                    let desc = crate::graph::OpDesc::new("zero tile row", [], [&out]);
                    self.submit_jobs(jobs, desc, RESET_BUDGET)
                });
            if let Err(e) = copied {
                let _ = self.free(out);
                return Err(e);
            }
            // The copy brought the table's padding columns.
            out.set_pad(table.pad());
            Some(out)
        } else {
            None
        };
        let source = longer.as_ref().unwrap_or(table);
        let need = if zero_row || indices.rows > 1 {
            tensor::PadNeed::Zero
        } else {
            tensor::PadNeed::Any
        };
        let result = (|| {
            let repaired = self.meet(source, need)?;
            let used = repaired.as_ref().unwrap_or(source);
            let cols = crate::index::select_taps_cols(used.cols, indices.rows.max(1));
            let units = self.spread_for(indices.cols.div_ceil(32) * cols.div_ceil(32));
            let made = (|| {
                let out = DramTensor::alloc_elem(
                    &mut self.dram_state()?.alloc,
                    indices.cols,
                    cols,
                    used.elem,
                )?;
                let bound = table.rows + usize::from(zero_row);
                let desc = crate::graph::OpDesc::new("select_taps", [used, indices], [&out]);
                let result = crate::index::select_taps_jobs(used, indices, bound, 1, &out, units)
                    .and_then(|jobs| self.submit_jobs_on(jobs, desc, units, RESET_BUDGET));
                if let Err(error) = result {
                    self.dram_state()?.alloc.free(&out.placement);
                    return Err(error);
                }
                out.set_pad(if used.pad() == tensor::Pad::Zero {
                    tensor::Pad::Zero
                } else {
                    tensor::Pad::Undefined
                });
                Ok(out)
            })();
            if let Some(copy) = repaired {
                let _ = self.free(copy);
            }
            made
        })();
        if let Some(copy) = longer {
            let _ = self.free(copy);
        }
        result
    }

    pub fn gather_indexed_bf16(
        &mut self,
        input: &crate::bf16::Bf16Tensor,
        indices: &DramTensor,
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        let out = crate::bf16::Bf16Tensor {
            rows: input.rows,
            cols: 1,
            placement: self
                .dram_state()?
                .alloc
                .alloc_slots(input.rows.div_ceil(32), tt_isa::dm::BF16_TILE_SLOT)?,
        };
        let mut desc = crate::graph::OpDesc::placed(
            "gather_indexed bf16",
            [&input.placement, &indices.placement],
            [&out.placement],
        );
        if input.cols > 32 {
            // A tile column after the first reloads the output tile the one before wrote.
            desc.reads.push(crate::graph::Declared::of(&out.placement));
        }
        let result = crate::index::jobs(
            &input.placement,
            indices,
            &out.placement,
            [input.rows, input.cols],
            2,
        )
        .and_then(|jobs| self.submit_jobs(jobs, desc, RESET_BUDGET));
        if let Err(error) = result {
            self.dram_state()?.alloc.free(&out.placement);
            return Err(error);
        }
        Ok(out)
    }

    pub fn repack_many_bf16(
        &mut self,
        inputs: &[&crate::bf16::Bf16Tensor],
        sources: &[(usize, [usize; 2])],
        dims: [usize; 2],
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        let (out, jobs, desc) =
            crate::bf16::repack_many(&mut self.dram_state()?.alloc, inputs, sources, dims)?;
        if let Err(error) = self.submit_jobs(jobs, desc, RESET_BUDGET) {
            self.dram_state()?.alloc.free(&out.placement);
            return Err(error);
        }
        Ok(out)
    }

    /// A new `dims` tensor assembled from blocks of `t`
    /// ([`tensor::copy_blocks`]): a tile-moving reshape or permute, on the
    /// card. Its padding is `t`'s: a block ragged at all is ragged at both
    /// tensors' edges.
    pub fn copy_blocks(
        &mut self,
        t: &DramTensor,
        moves: &[tensor::BlockMove],
        dims: [usize; 2],
    ) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(dims[0].div_ceil(32) * dims[1].div_ceil(32));
        let work = tensor::copy_blocks(&mut self.dram_state()?.alloc, t, moves, dims, units)?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(if t.pad() == tensor::Pad::Zero {
            tensor::Pad::Zero
        } else {
            tensor::Pad::Undefined
        });
        Ok(out)
    }

    /// [`Session::copy_blocks`] of blocks that need not cover the output
    /// ([`tensor::copy_blocks_with`]), into `into` where given (a tensor the caller holds or a
    /// column view of one; nothing of it is freed on an error), else into a new `dims` tensor
    /// whose tiles no block names are unwritten. The same moves as [`Session::copy_blocks`]'s,
    /// so the same bits where they write. Tensor parallelism's copy of the blocks a card holds
    /// (`docs/guide/multi-card.md`). The result's padding is undefined.
    pub fn copy_blocks_partial(
        &mut self,
        t: &DramTensor,
        moves: &[tensor::BlockMove],
        dims: [usize; 2],
        into: Option<&DramTensor>,
    ) -> Result<Option<DramTensor>, TensorError> {
        if let Some(x) = into {
            self.drop_twin(x)?;
        }
        let units = self.spread_for(dims[0].div_ceil(32) * dims[1].div_ceil(32));
        let work = tensor::copy_blocks_with(
            &mut self.dram_state()?.alloc,
            t,
            moves,
            dims,
            units,
            into,
            true,
        )?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(match into {
            Some(x) => {
                x.set_pad(tensor::Pad::Undefined);
                None
            }
            None => Some(out),
        })
    }

    /// Rows of `sources` gathered into a new tensor ([`tensor::gather_rows`]):
    /// an embedding's lookup on the card. With [`tensor::gather_pad_zero`], a ragged gather with
    /// no hole reads its padding rows from the kept zero row ([`Session::zero_row`]) whatever its
    /// sources' padding claims, so it is laid out by its shape alone. Its padding is claimed zero
    /// where no row is a hole, its padding rows are (none, or zeroed) and its columns' padding,
    /// moved with each row, is (every source's is, or the columns fill whole tiles), so a product
    /// whose `K` is the gathered rows refills nothing (`docs/learnings/performance-log.md`).
    pub fn gather_rows(
        &mut self,
        sources: &[&DramTensor],
        rows: &[(usize, usize)],
        cols: usize,
    ) -> Result<DramTensor, TensorError> {
        // Fewer output tiles than rows to deal: rows dealt, at least `GATHER_DEAL_ROWS` a unit.
        let tiles = rows.len().div_ceil(32) * cols.div_ceil(32);
        let dealt = rows
            .iter()
            .filter(|&&(k, _)| k != tensor::GATHER_HOLE)
            .count()
            * cols.div_ceil(32)
            / tensor::GATHER_DEAL_ROWS;
        let units = self.spread_for(tiles.max(dealt));
        let holes = rows.iter().any(|&(k, _)| k == tensor::GATHER_HOLE);
        let cols_zero = cols % 32 == 0
            || rows
                .iter()
                .all(|&(k, _)| k == tensor::GATHER_HOLE || sources[k].pad() == tensor::Pad::Zero);
        // The padding rows zeroed by the shape alone, whatever the sources' claims: the gather is
        // laid out alike in every run of a step, as a planned capture needs of its second run (a
        // step's state, a source here, may be claimed zero when its plan pass begins and not
        // after the pass wrote it: `step318_short_conv`, a ragged width). The output is claimed
        // zero only where its columns' padding is too (below).
        let zero_row = match sources.first() {
            Some(t)
                if tensor::gather_pad_zero()
                    && rows.len() % 32 != 0
                    && !holes
                    && !matches!(t.elem, tensor::Elem::Packed(_)) =>
            {
                Some(self.zero_row_uncaptured(cols, t.elem)?)
            }
            _ => None,
        };
        let work = tensor::gather_rows(
            &mut self.dram_state()?.alloc,
            sources,
            rows,
            cols,
            units,
            zero_row.as_ref(),
        )?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        let zero = (rows.len() % 32 == 0 || zero_row.is_some()) && !holes && cols_zero;
        out.set_pad(if zero {
            tensor::Pad::Zero
        } else {
            tensor::Pad::Undefined
        });
        Ok(out)
    }

    /// Rows of `src` over rows of `dst`, in place ([`tensor::write_rows`]).
    pub fn write_rows(
        &mut self,
        dst: &DramTensor,
        src: &DramTensor,
        rows: &[(usize, usize)],
    ) -> Result<(), TensorError> {
        self.drop_twin(dst)?;
        let units = self.spread_for(tiles_of(src));
        let jobs = tensor::write_rows(dst, src, rows, units)?;
        // In place, but `dst`'s rows are only written: the rest of it is not moved.
        let desc = crate::graph::OpDesc::new("write_rows", [src], [dst]);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        if src.pad() != tensor::Pad::Zero {
            dst.set_pad(tensor::Pad::Undefined);
        }
        Ok(())
    }

    /// Runs of rows of `src` over rows of `dst`, in place ([`tensor::write_row_runs`]): `(d, s,
    /// n)` makes `dst` rows `d..d + n` `src` rows `s..s + n`. A short convolution's state
    /// advanced by a step, its window's last rows over the state's own, a face band's rows one
    /// read and one write a face column. Nothing queued for what it refuses.
    pub fn write_row_runs(
        &mut self,
        dst: &DramTensor,
        src: &DramTensor,
        runs: &[(usize, usize, usize)],
    ) -> Result<(), TensorError> {
        use tensor::OpPadding;
        let mut tile_rows: Vec<usize> = runs
            .iter()
            .flat_map(|&(_, s, n)| s / 32..(s + n.max(1) - 1) / 32 + 1)
            .collect();
        tile_rows.sort_unstable();
        tile_rows.dedup();
        let units = self.spread_for(tile_rows.len() * dst.grid()[1]);
        let jobs = tensor::write_row_runs(dst, src, runs, units)?;
        self.drop_twin(dst)?;
        // In place, but `dst`'s rows are only written: the rest of it is not moved.
        let desc = crate::graph::OpDesc::new("write_row_runs", [src], [dst]);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        dst.set_pad(tensor::RowRunWrite.produces(&[dst, src]));
        Ok(())
    }

    /// A copy of `t` with rows of `value` written over some of its rows: `(d, s)`
    /// puts `value`'s row `s` at row `d` ([`tensor::write_rows`] over a tile copy,
    /// [`Session::copy`]). Burn's `slice_assign` of whole rows, a cache write:
    /// the host builds a few run records for the copy and entries for the
    /// written rows only, and `t` is not written.
    pub fn assign_rows(
        &mut self,
        t: &DramTensor,
        value: &DramTensor,
        rows: &[(usize, usize)],
    ) -> Result<DramTensor, TensorError> {
        let out = self.copy(t)?;
        if let Err(e) = self.write_rows(&out, value, rows) {
            self.free(out)?;
            return Err(e);
        }
        Ok(out)
    }

    /// `values`' row `i` written over `dst`'s row `indices[i]`, in place, the
    /// indices a resident I32 tensor, `[1, n]` or (`column`) `[n, 1]`
    /// ([`crate::index::scatter_rows_jobs`]): no host address, so a trace
    /// replays it with the indices it finds. A repeated index's last row is
    /// written; one outside `0..dst.rows` is `DOMAIN` from the mover, queued as
    /// any list's error.
    pub fn scatter_rows_into(
        &mut self,
        dst: &DramTensor,
        indices: &DramTensor,
        values: &DramTensor,
        column: bool,
    ) -> Result<(), TensorError> {
        self.scatter_rows_into_block(dst, indices, tensor::BlockOperand::whole(values), column)
    }

    /// [`Session::scatter_rows_into`] with the values a block of a resident tensor, read where it
    /// lies (a value head's columns of a projection's row): no copy of them first.
    pub fn scatter_rows_into_block(
        &mut self,
        dst: &DramTensor,
        indices: &DramTensor,
        values: tensor::BlockOperand<'_>,
        column: bool,
    ) -> Result<(), TensorError> {
        self.scatter_rows_with(
            dst,
            indices,
            values,
            column,
            crate::index::Repeats::LastWins,
        )
    }

    /// [`Session::scatter_rows_into`] with a choice of what a repeated index means
    /// ([`crate::index::Repeats`]): `Unordered` runs more than 32 indices on many units, and the
    /// caller answers for any row two of them name.
    pub fn scatter_rows_with(
        &mut self,
        dst: &DramTensor,
        indices: &DramTensor,
        values: tensor::BlockOperand<'_>,
        column: bool,
        repeats: crate::index::Repeats,
    ) -> Result<(), TensorError> {
        let n = if column { indices.rows } else { indices.cols };
        // Batches one after another, each an op of its own over many units, keep the order one op
        // keeps on a unit a tile column (`index::scatter_batches`).
        if column && repeats == crate::index::Repeats::LastWins && indices.cols == 1 {
            let units = self.spread_for(n);
            if crate::index::scatter_batches(n, dst.grid()[1], units) {
                for first in (0..n).step_by(32) {
                    let rows = 32.min(n - first);
                    let at = indices.rows_view(first, rows)?;
                    let block = tensor::BlockOperand {
                        at: [values.at[0] + first, values.at[1]],
                        dims: [rows, values.dims[1]],
                        ..values
                    };
                    self.scatter_rows_with(dst, &at, block, column, repeats)?;
                }
                return Ok(());
            }
        }
        self.drop_twin(dst)?;
        let tiles = values.dims[0].div_ceil(32) * values.dims[1].div_ceil(32);
        let units = self.spread_for(crate::index::scatter_rows_work(dst, n, tiles));
        let jobs = crate::index::scatter_rows_jobs(dst, indices, values, column, repeats, units)?;
        // In place, but `dst`'s rows are only written (`record::SCATTER_ROWS`), never read.
        let desc = crate::graph::OpDesc::new("scatter_rows", [indices, values.tensor], [dst]);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        if values.tensor.pad() != tensor::Pad::Zero {
            dst.set_pad(tensor::Pad::Undefined);
        }
        Ok(())
    }

    /// One row of `dst` written in place, `dst` row `indices[0]` becoming the `[1, g S]` row that
    /// `values`' `[g, S]` block makes with its rows side by side
    /// ([`crate::index::scatter_row_segments_jobs`]): a decode step's keys or values as a per-head
    /// norm or RoPE leaves them, a head a row, written into a position-major cache's row with no
    /// repack of them first. The same bytes in the same addresses as
    /// [`Session::scatter_rows_into_block`] of that row; no host address, so a trace replays it
    /// with the index it finds. Shapes it does not take are refused by name, nothing queued.
    pub fn scatter_row_segments_into(
        &mut self,
        dst: &DramTensor,
        indices: &DramTensor,
        values: tensor::BlockOperand<'_>,
    ) -> Result<(), TensorError> {
        self.drop_twin(dst)?;
        let units = self.spread_for(crate::index::scatter_row_segments_work(values));
        let jobs = crate::index::scatter_row_segments_jobs(dst, indices, values, units)?;
        // In place, but `dst`'s row is only written (`record::SCATTER_ROWS`), never read. Whole
        // tiles of columns at a row below `dst.rows`: none of `dst`'s padding is written.
        let desc = crate::graph::OpDesc::new("scatter_rows", [indices, values.tensor], [dst]);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)
    }

    /// A copy of `table` with `values`' row `i` at its row `indices[i]`
    /// ([`Session::scatter_rows_into`] over a tile copy, [`Session::copy`]):
    /// Burn's `scatter_nd` with `Assign` over whole rows, a cache write at a
    /// position the card holds. `table` is not written.
    pub fn scatter_rows(
        &mut self,
        table: &DramTensor,
        indices: &DramTensor,
        values: &DramTensor,
        column: bool,
    ) -> Result<DramTensor, TensorError> {
        let out = self.copy(table)?;
        if let Err(e) = self.scatter_rows_into(&out, indices, values, column) {
            self.free(out)?;
            return Err(e);
        }
        Ok(out)
    }

    /// `t` with `value`'s row `i` added to its row `indices[i]`, for every `i` in order, the
    /// indices resident (`[1, n]` I32): Burn's `select_add` along rows, an embedding's gradient,
    /// with no index read by the host. One op ([`tensor::select_add_rows_jobs`]) over a copy of
    /// `t`: each unit takes a group of its tile columns and, index by index, selects the row,
    /// adds the value's row and writes the sum back, each read after the last write, so a row
    /// named twice takes its additions in index order (Flex's loop, bit for bit). The indices
    /// are first laid out as a column (a repack). An index outside `t`'s rows is the row
    /// select's `DOMAIN` error.
    pub fn select_add_rows(
        &mut self,
        t: &DramTensor,
        indices: &DramTensor,
        value: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        indices.expect("resident select-add indices", tensor::Elem::I32)?;
        let n = indices.cols;
        if indices.rows != 1 || value.rows != n || value.cols != t.cols || value.elem != t.elem {
            return Err(TensorError::Shape(format!(
                "[{}, {n}] indices and a [{}, {}] value for a [{}, {}] tensor",
                indices.rows, value.rows, value.cols, t.rows, t.cols
            )));
        }
        let out = self.copy(t)?;
        if n == 0 {
            return Ok(out);
        }
        let at: Vec<[usize; 2]> = (0..n).map(|j| [0, j]).collect();
        let column = self.repack(indices, &at, [n, 1])?;
        let bits: Vec<u32> = (0..n as u32).collect();
        let positions = self.metadata(&bits, [n, 1], tensor::Elem::I32)?;
        let units = self.spread_for(t.grid()[1]);
        // `out` in place: each row selected, added to and written back.
        let desc = crate::graph::OpDesc::new(
            "select_add_rows",
            [&out, &column, &positions, value],
            [&out],
        );
        let done = tensor::select_add_rows_jobs(&out, &column, &positions, value, units)
            .and_then(|jobs| self.submit_jobs_on(jobs, desc, units, RESET_BUDGET));
        self.free(column)?;
        self.free(positions)?;
        if let Err(e) = done {
            self.free(out)?;
            return Err(e);
        }
        // Rows written whole: the copy's padding as it was.
        Ok(out)
    }

    /// `t` with `value`'s row `i` added to its row `indices[i]`, for every `i`
    /// in order -- Burn's `select_add` along rows, an embedding's gradient --
    /// on the card, in a new tensor. Only the rows the indices touch are
    /// computed: they are gathered ([`tensor::gather_rows`]); round `r` adds
    /// each one's `r`-th occurrence in `value` (or a `-0` row, which adds
    /// nothing, where it has fewer), so each row's additions are made in
    /// `indices` order, as Flex makes them; and the rows are written over a
    /// tile copy of `t` ([`tensor::write_rows`]). The work grows with the
    /// indices and the most any row repeats, not with `t`'s rows beyond one
    /// copy.
    pub fn rows_add(
        &mut self,
        t: &DramTensor,
        indices: &[usize],
        value: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        let cols = t.cols;
        if value.rows != indices.len() || value.cols != cols {
            return Err(TensorError::Shape(format!(
                "{} indices and a [{}, {}] value for a [{}, {cols}] tensor",
                indices.len(),
                value.rows,
                value.cols,
                t.rows
            )));
        }
        if let Some(&i) = indices.iter().find(|&&i| i >= t.rows) {
            return Err(TensorError::Shape(format!(
                "index {i} into a tensor of {} rows",
                t.rows
            )));
        }
        // The touched rows, in order of first use, and each one's occurrences.
        let mut slot_of = std::collections::HashMap::new();
        let mut occurrences: Vec<Vec<usize>> = Vec::new();
        let mut touched = Vec::new();
        for (i, &r) in indices.iter().enumerate() {
            let k = *slot_of.entry(r).or_insert_with(|| {
                touched.push(r);
                occurrences.push(Vec::new());
                touched.len() - 1
            });
            occurrences[k].push(i);
        }
        let rounds = occurrences.iter().map(Vec::len).max().unwrap_or(0);
        let zero = self.upload(&vec![-0.0; cols], 1, cols)?;
        let rows: Vec<(usize, usize)> = touched.iter().map(|&r| (0, r)).collect();
        let mut acc = self.gather_rows(&[t], &rows, cols)?;
        let add = tensor::Eltwise {
            kind: crate::kind::ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        for round in 0..rounds {
            let rows: Vec<(usize, usize)> = occurrences
                .iter()
                .map(|o| o.get(round).map_or((1, 0), |&i| (0, i)))
                .collect();
            let addend = self.gather_rows(&[value, &zero], &rows, cols)?;
            let next = self.eltwise(add, &acc, Some(&addend))?;
            self.free(addend)?;
            self.free(std::mem::replace(&mut acc, next))?;
        }
        self.free(zero)?;
        let out = self.copy(t)?;
        let rows: Vec<(usize, usize)> = touched.iter().enumerate().map(|(k, &r)| (r, k)).collect();
        let written = self.write_rows(&out, &acc, &rows);
        self.free(acc)?;
        written?;
        Ok(out)
    }

    /// The sum over rows of `a`, `[1, cols]`, in `burn-flex`'s order
    /// ([`tensor::sum_rows`]).
    pub fn sum_rows(&mut self, a: &DramTensor) -> Result<DramTensor, TensorError> {
        use tensor::OpPadding;
        let units = self.spread_for(tiles_of(a));
        let overlap = self.overlap();
        let work = tensor::sum_rows(&mut self.dram_state()?.alloc, a, units, overlap)?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::SumRows.produces(&[a]));
        Ok(out)
    }

    /// The column sums of `w`'s products with the column `x` (`[w.rows, 1]`) broadcast across
    /// it, `[1, w.cols]`, as one op ([`tensor::sum_products_rows`]): bit for bit
    /// [`Session::eltwise`] `MUL` (`x` broadcast by column) then [`Session::sum_rows`], the
    /// product never written. Refused unless [`tensor::sum_products_fits`]. Its padding is zero
    /// where `w` has no padding columns, else undefined (a padding column's products with a
    /// non-finite `x` are not zero).
    pub fn sum_products_rows(
        &mut self,
        w: &DramTensor,
        x: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        let [_, ct] = w.grid();
        let units = self.spread_for(ct).clamp(1, ct);
        let work = tensor::sum_products_rows(&mut self.dram_state()?.alloc, w, x, units)?;
        let units = units.min(work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(if w.cols % 32 == 0 {
            tensor::Pad::Zero
        } else {
            tensor::Pad::Undefined
        });
        Ok(out)
    }

    /// [`Session::sum_products_rows`] for each column of `x` (`[w.rows, n]`) as one op
    /// ([`tensor::sum_products_columns`]): column `j`'s sums, bit for bit
    /// [`Session::sum_products_rows`]' of that column alone, are row `32 j` of the result
    /// (`[32 n, w.cols]`, `[1, w.cols]` for one column; every other row zero, the padding as
    /// [`Session::sum_products_rows`]'). A router's `t` rows of logits (`x` its hidden rows
    /// transposed).
    pub fn sum_products_columns(
        &mut self,
        w: &DramTensor,
        x: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        let [_, ct] = w.grid();
        let items = x.cols * ct;
        let units = self.spread_for(items).clamp(1, items);
        let work = tensor::sum_products_columns(&mut self.dram_state()?.alloc, w, x, units)?;
        // A product and an add for each of `x`'s columns, `w`'s rows and `w`'s columns (on the SFPU).
        self.note_flops(2 * x.cols as u64 * w.rows as u64 * w.cols as u64, None);
        let units = units.min(work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(if w.cols % 32 == 0 {
            tensor::Pad::Zero
        } else {
            tensor::Pad::Undefined
        });
        Ok(out)
    }

    /// `a` reduced over `axis` by `op`: `[rows, 1]` over columns, `[1, cols]`
    /// over rows. On the SFPU ([`tensor::sfpu_reduce`]); a sum over rows in
    /// Flex's order ([`Session::sum_rows`]).
    /// Padding is masked in the kernel, so `a`'s is never read; the output's
    /// padding holds copies of the result (over columns) or is undefined.
    pub fn reduce(
        &mut self,
        a: &DramTensor,
        op: crate::sfpu::reduce::ReduceOp,
        axis: crate::sfpu::reduce::Axis,
    ) -> Result<DramTensor, TensorError> {
        self.reduce_then(a, op, axis, None)
    }

    /// [`Session::reduce`] with `then`'s exact unary kind applied to the result before its pack
    /// ([`tensor::sfpu_reduce_then`]): one op where there were two, bit for bit. Refused for a
    /// sum over rows (Flex's order, its own kernel) and a reduction too long for one tile that is
    /// not split ([`Session::reduce_in`]).
    pub fn reduce_then(
        &mut self,
        a: &DramTensor,
        op: crate::sfpu::reduce::ReduceOp,
        axis: crate::sfpu::reduce::Axis,
        then: tensor::ReduceThen,
    ) -> Result<DramTensor, TensorError> {
        self.reduce_in(a, op, axis, then, false)
    }

    /// [`Session::reduce_then`], a few rows too long for one run ([`tensor::reduce_splits`]) split
    /// over units: every chunk of a row accumulated at once, then the chunks' accumulators
    /// reduced, two ops where one unit a tile row carried its partial from chunk to chunk. Bit for
    /// bit the same for an op any order gives the bits of
    /// ([`ReduceOp::any_order`](crate::sfpu::reduce::ReduceOp::any_order)). A sum or product is
    /// another order's, fixed by the shape (`sfpu::reduce::reference_split`), so only with
    /// `reorder`: the performance contract's (ADR 0008).
    pub fn reduce_in(
        &mut self,
        a: &DramTensor,
        op: crate::sfpu::reduce::ReduceOp,
        axis: crate::sfpu::reduce::Axis,
        then: tensor::ReduceThen,
        reorder: bool,
    ) -> Result<DramTensor, TensorError> {
        use crate::sfpu::reduce::{Axis, ReduceOp};
        if axis == Axis::Cols
            && (reorder || op.any_order())
            && tensor::reduce_splits(op, [a.rows, a.cols], then)
        {
            let alloc = &mut self.dram_state()?.alloc;
            let work = tensor::reduce_split_partials(alloc, a, op)?;
            let units = self.spread_for(tiles_of(a)).clamp(1, work.jobs.len());
            let partials = self.execute_on(work, units, RESET_BUDGET)?;
            partials.set_pad(tensor::Pad::Undefined);
            let out = self.reduce_in(&partials, op, axis, then, reorder);
            self.free(partials)?;
            return out;
        }
        if (op, axis) == (ReduceOp::Sum, Axis::Rows) {
            if then.is_some() {
                return Err(TensorError::Shape(
                    "a sum over rows takes no finishing kind".into(),
                ));
            }
            return self.sum_rows(a);
        }
        let units = self.spread_for(tiles_of(a));
        let overlap = self.overlap();
        let alloc = &mut self.dram_state()?.alloc;
        let work = tensor::sfpu_reduce_then(alloc, a, op, axis, units, overlap, then)?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// `softmax(scale x, masked)` over each row of `x`, `mask` (`true` where not attended) read
    /// for rows `r % mask.rows`: attention's scale, mask and softmax as one op, bit for bit the
    /// six ops it replaces (`crate::softmax`), one job a tile row. Refused unless
    /// `crate::softmax::fits`.
    pub fn softmax_rows(
        &mut self,
        x: &DramTensor,
        mask: &DramTensor,
        scale: f32,
    ) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(tiles_of(x)).min(x.rows / 32).max(1);
        let mode = self.softmax_mode;
        let alloc = &mut self.dram_state()?.alloc;
        let work = crate::softmax::softmax_rows(alloc, x, mask, scale, mode)?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// Whether [`Session::softmax_short`] takes `x`: F32 rows that
    /// [`tensor::softmax_short_fits`], with `SUB_EXP`, `DIV` and (`scaled`) `MUL_SCALAR` on their
    /// own (precise) programs in this session's math mode, as the separate ops would run them.
    pub fn softmax_short_takes(&self, x: &DramTensor, scaled: bool) -> bool {
        use crate::sfpu::ops::kind_sfpu;
        let exact = |kind: u32| {
            let op = tensor::Eltwise {
                kind,
                scalar: 0.0,
                scalar2: 0.0,
            };
            op.in_mode(self.math).kind == kind
        };
        x.elem == tensor::Elem::F32
            && tensor::softmax_short_fits(x.rows, x.cols)
            && exact(kind_sfpu::SUB_EXP)
            && exact(kind_sfpu::DIV)
            && (!scaled || exact(crate::kind::MUL_SCALAR))
    }

    /// Burn's plain softmax over each row of `x` (`[rows, cols]`, F32), of `x * scale` where
    /// `scale` is given, as one op ([`tensor::softmax_short_rows`]: one job a tile row, the scale,
    /// the maximum, `SUB_EXP`, the sum and `DIV` on the row where it lies in L1): bit for bit
    /// `MUL_SCALAR` (if scaled), [`Session::reduce`] (`Max`), `SUB_EXP` by its column,
    /// [`Session::reduce`] (`Sum`) and `DIV` by its column, its padding zeroed and claimed so
    /// (`Pad::Zero`). Refused unless [`Session::softmax_short_takes`].
    pub fn softmax_short(
        &mut self,
        x: &DramTensor,
        scale: Option<f32>,
    ) -> Result<DramTensor, TensorError> {
        if !self.softmax_short_takes(x, scale.is_some()) {
            return Err(TensorError::Shape(format!(
                "a short-row softmax of {:?} [{}, {}] in {:?}",
                x.elem, x.rows, x.cols, self.math
            )));
        }
        // The masks for the tile rows with padding: data, so every shape runs the same programs.
        let ragged = x.cols % 32 != 0;
        let full = (ragged && x.rows >= 32)
            .then(|| self.softmax_mask(32, x.cols))
            .transpose()?;
        let last = (x.rows % 32 != 0)
            .then(|| self.softmax_mask(x.rows % 32, x.cols))
            .transpose()?;
        let alloc = &mut self.dram_state()?.alloc;
        let work = tensor::softmax_short_rows(alloc, x, [full.as_ref(), last.as_ref()], scale)?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Zero);
        Ok(out)
    }

    /// Whether [`Session::pick_normalize`] takes `x` picked by `ids`: F32 `x`, I32 `ids` of its
    /// rows, [`tensor::pick_normalize_fits`], and `DIV`, `ADD_SCALAR` and `MUL_SCALAR` on their
    /// own (precise) programs in this session's math mode, as the separate ops would run them.
    pub fn pick_normalize_takes(&self, x: &DramTensor, ids: &DramTensor) -> bool {
        use crate::sfpu::ops::kind_sfpu;
        let exact = |kind: u32| {
            let op = tensor::Eltwise {
                kind,
                scalar: 0.0,
                scalar2: 0.0,
            };
            op.in_mode(self.math).kind == kind
        };
        x.elem == tensor::Elem::F32
            && ids.elem == tensor::Elem::I32
            && ids.rows == x.rows
            && tensor::pick_normalize_fits(x.rows, x.cols, ids.cols)
            && exact(kind_sfpu::DIV)
            && exact(crate::kind::ADD_SCALAR)
            && exact(crate::kind::MUL_SCALAR)
    }

    /// A router's weights from its picks as one op ([`tensor::pick_normalize_rows`]: one job a
    /// tile row, the picks, their sum, `+ eps`, the division and `* scale` where the picks lie in
    /// L1): bit for bit [`Session::pick_columns`], [`Session::reduce`] (`Sum` over columns),
    /// `ADD_SCALAR` (`eps`, if given), `DIV` by that column and `MUL_SCALAR` (`scale`, if given),
    /// its padding unclaimed (`Pad::Undefined`, as theirs). Refused unless
    /// [`Session::pick_normalize_takes`].
    pub fn pick_normalize(
        &mut self,
        x: &DramTensor,
        ids: &DramTensor,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<DramTensor, TensorError> {
        if !self.pick_normalize_takes(x, ids) {
            return Err(TensorError::Shape(format!(
                "a pick's normalisation of {:?} [{}, {}] by {:?} [{}, {}] in {:?}",
                x.elem, x.rows, x.cols, ids.elem, ids.rows, ids.cols, self.math
            )));
        }
        let alloc = &mut self.dram_state()?.alloc;
        let work = tensor::pick_normalize_rows(alloc, x, ids, eps, scale)?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Whether [`Session::top_k_pick_normalize`] takes `select` and `source` (`[rows, cols]` F32)
    /// and `k`: [`tensor::top_k_pick_normalize_fits`], and the pick's kernels exact in this
    /// session's mode, as [`Session::pick_normalize_takes`] asks.
    pub fn top_k_pick_normalize_takes(
        &self,
        select: &DramTensor,
        source: &DramTensor,
        k: usize,
    ) -> bool {
        use crate::sfpu::ops::kind_sfpu;
        let exact = |kind: u32| {
            let op = tensor::Eltwise {
                kind,
                scalar: 0.0,
                scalar2: 0.0,
            };
            op.in_mode(self.math).kind == kind
        };
        select.elem == tensor::Elem::F32
            && source.elem == tensor::Elem::F32
            && [select.rows, select.cols] == [source.rows, source.cols]
            && tensor::top_k_pick_normalize_fits(select.rows, select.cols, k)
            && exact(kind_sfpu::DIV)
            && exact(crate::kind::ADD_SCALAR)
            && exact(crate::kind::MUL_SCALAR)
    }

    /// A router's choice and weights as one op on one unit ([`tensor::top_k_pick_normalize`]),
    /// `(ids, weights)`: bit for bit [`Session::top_k_ids`] of `select` then
    /// [`Session::pick_normalize`] of `source` at those ids, the pick reading both from the
    /// top-k's L1. The ids' padding as [`Session::top_k_ids`]' (`tensor::TopKIds`), the weights'
    /// unclaimed. Refused unless [`Session::top_k_pick_normalize_takes`].
    pub fn top_k_pick_normalize(
        &mut self,
        select: &DramTensor,
        source: &DramTensor,
        k: usize,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<(DramTensor, DramTensor), TensorError> {
        if !self.top_k_pick_normalize_takes(select, source, k) {
            return Err(TensorError::Shape(format!(
                "a top-{k} and its pick of {:?} [{}, {}] from {:?} [{}, {}] in {:?}",
                select.elem,
                select.rows,
                select.cols,
                source.elem,
                source.rows,
                source.cols,
                self.math
            )));
        }
        let alloc = &mut self.dram_state()?.alloc;
        let (work, ids) = tensor::top_k_pick_normalize(alloc, select, source, k, eps, scale)?;
        let out = match self.execute_on(work, 1, RESET_BUDGET) {
            Ok(o) => o,
            Err(e) => {
                let _ = self.free(ids);
                return Err(e);
            }
        };
        ids.set_pad(tensor::OpPadding::produces(&tensor::TopKIds, &[select]));
        out.set_pad(tensor::Pad::Undefined);
        Ok((ids, out))
    }

    /// How [`Session::softmax_rows`]' passes reach the output (`crate::softmax::Mode`): `SUB_EXP`
    /// written once and divided ([`Mode::Written`], the default), or computed twice and never
    /// written ([`Mode::Recompute`], as first built). The same bits either way.
    ///
    /// [`Mode::Written`]: crate::softmax::Mode::Written
    /// [`Mode::Recompute`]: crate::softmax::Mode::Recompute
    pub fn set_softmax_mode(&mut self, mode: crate::softmax::Mode) {
        self.softmax_mode = mode;
    }

    /// Each row's `sqrt(mean(a a) + eps)` over its columns, `[rows, 1]`: RMSNorm's statistic,
    /// one job a tile row (`tensor::sfpu_rms`), bit for bit the ops it replaces. Rows wider than
    /// one job takes are split (`sfpu::norm::splits`; a single row is read packed instead, still in
    /// order): their sums are of another order, so not those ops' bits but within the sum's
    /// rounding of them. The caller chooses that by asking for such a row.
    pub fn rms(&mut self, a: &DramTensor, eps: f32) -> Result<DramTensor, TensorError> {
        let kt = a.cols / 32;
        if self.packed_rms
            && a.rows == 1
            && a.cols % 32 == 0
            && kt >= PACKED_A_K_TILES
            && a.elem == tensor::Elem::F32
        {
            // One unit reading the row's `K / 32` tiles is bound by its entries (~0.33 us
            // each): the packing spreads them over the units, the statistic reads `K / 1024`.
            // The op that made the row may have packed it already.
            let (packed, made) = match self.packed_twin(a).cloned() {
                Some(twin) => (twin, false),
                None => {
                    let units = self.spread_for(kt);
                    let work = tensor::pack_row(&mut self.dram_state()?.alloc, a, units)?;
                    (self.execute_on(work, units, RESET_BUDGET)?, true)
                }
            };
            let stat = self
                .dram_state()
                .and_then(|d| tensor::sfpu_rms_packed(&mut d.alloc, &packed, a.cols, eps))
                .and_then(|work| self.execute_on(work, 1, RESET_BUDGET));
            if made {
                self.free(packed)?;
            }
            let out = stat?;
            out.set_pad(tensor::Pad::Undefined);
            return Ok(out);
        }
        if crate::sfpu::norm::splits(a.cols) {
            let work = tensor::row_statistic_parts(&mut self.dram_state()?.alloc, a)?;
            let units = self.spread_for(tiles_of(a)).clamp(1, work.jobs.len());
            let parts = self.execute_on(work, units, RESET_BUDGET)?;
            parts.set_pad(tensor::Pad::Undefined);
            let stat = crate::sfpu::norm::Statistic::Rms { eps };
            let units = self.spread_for(a.grid()[0]);
            let out = self
                .dram_state()
                .and_then(|d| tensor::row_statistic_of_parts(&mut d.alloc, &parts, a.cols, stat))
                .and_then(|work| self.execute_on(work, units, RESET_BUDGET));
            self.free(parts)?;
            let out = out?;
            out.set_pad(tensor::Pad::Undefined);
            return Ok(out);
        }
        let units = self.spread_for(a.grid()[0]);
        let work = tensor::sfpu_rms(&mut self.dram_state()?.alloc, a, eps)?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// `y = x + norm(a + b) scale` over rows, and with `then` (a scale, an epsilon and the result's
    /// element, F32 or BF16) `norm(y) scale` for the next product: what lies between two products of
    /// a stream of wide rows, in five passes that write only what a later one reads
    /// (`crate::sandwich`, which states the contract: not bit for bit those ops composed). `a` and
    /// `b` F32 or both BF16, `x` F32; the scales `[32, cols]` F32, every row the same.
    pub fn sum_norm_add(
        &mut self,
        [a, b]: [&DramTensor; 2],
        (scale, eps): (&DramTensor, f32),
        x: &DramTensor,
        then: Option<(&DramTensor, f32, tensor::Elem)>,
    ) -> Result<(DramTensor, Option<DramTensor>), TensorError> {
        let mut spent = Vec::new();
        let made = self.sum_norm_add_in([a, b], (scale, eps), x, then, &mut spent);
        for t in spent {
            self.free(t)?;
        }
        made
    }

    /// [`Session::sum_norm_add`], leaving in `spent` what is freed after it, made or not.
    fn sum_norm_add_in(
        &mut self,
        parts: [&DramTensor; 2],
        (scale, eps): (&DramTensor, f32),
        x: &DramTensor,
        then: Option<(&DramTensor, f32, tensor::Elem)>,
        spent: &mut Vec<DramTensor>,
    ) -> Result<(DramTensor, Option<DramTensor>), TensorError> {
        use crate::sandwich;
        let (rows, cols) = (x.rows, x.cols);
        if rows == 0 || !sandwich::takes(cols) {
            return Err(TensorError::Shape(format!(
                "a stream of [{rows}, {cols}]: whole tiles of columns, in few enough parts"
            )));
        }
        // The second result's stack, one the packed result is laid for (`tensor::bf16_result`).
        let stacks = |elem| {
            rows > 1
                && elem == tensor::Elem::BF16
                && tensor::bf16_result() != crate::sfpu::kernel::Out::Bf16AsFp32
        };
        let stack = match then {
            Some((.., elem)) if stacks(elem) => self.new_twin(rows, cols, elem)?,
            _ => None,
        };
        let made = self.sum_norm_add_on(parts, (scale, eps), x, then, stack.as_ref(), spent);
        let (y, normed) = match made {
            Ok((y, Some(n))) => (y, Ok(n)),
            Ok((y, None)) => return Ok((y, None)),
            Err(e) => {
                if let Some(stack) = stack {
                    self.free(stack)?;
                }
                return Err(e);
            }
        };
        self.keep_twin(&normed, stack)?;
        Ok((y, Some(normed?)))
    }

    /// [`Session::sum_norm_add_in`], its second result written again in `stack` where given.
    fn sum_norm_add_on(
        &mut self,
        parts: [&DramTensor; 2],
        (scale, eps): (&DramTensor, f32),
        x: &DramTensor,
        then: Option<(&DramTensor, f32, tensor::Elem)>,
        stack: Option<&DramTensor>,
        spent: &mut Vec<DramTensor>,
    ) -> Result<(DramTensor, Option<DramTensor>), TensorError> {
        use crate::sandwich;
        let (rows, cols) = (x.rows, x.cols);
        let wide = self.spread_for(tiles_of(x));
        // One op, its units handing each other the rows' sums, where they may read and write each
        // other's L1 and enough of them run it.
        let stream = sandwich::Stream {
            parts,
            scale: (scale, eps),
            x,
            then,
            stack,
        };
        let tiles = self.reuse_tiles(wide);
        if !tiles.is_empty() {
            let made = sandwich::linked(&mut self.dram_state()?.alloc, &stream, &tiles)?;
            if let Some(sandwich::Linked {
                work,
                normed,
                units,
            }) = made
            {
                return match self.writing_arena(|s| s.execute_on(work, units, RESET_BUDGET)) {
                    Ok(y) => {
                        for t in std::iter::once(&y).chain(&normed) {
                            t.set_pad(tensor::Pad::Undefined);
                        }
                        Ok((y, normed))
                    }
                    Err(e) => {
                        if let Some(n) = normed {
                            self.free(n)?;
                        }
                        Err(e)
                    }
                };
            }
        }
        let few = self.spread_for(rows.div_ceil(32));
        let squares_cols = sandwich::squares_cols(rows, cols);
        let mut squares = |s: &mut Self| -> Result<usize, TensorError> {
            let alloc = &mut s.dram_state()?.alloc;
            let t = DramTensor::alloc_elem(alloc, rows, squares_cols, tensor::Elem::F32)?;
            t.set_pad(tensor::Pad::Undefined);
            spent.push(t);
            Ok(spent.len() - 1)
        };
        let first = squares(self)?;
        let second = match then {
            Some(_) => Some(squares(self)?),
            None => None,
        };
        let work = sandwich::sum(&mut self.dram_state()?.alloc, parts, &spent[first])?;
        let sum = self.execute_on(work, wide, RESET_BUDGET)?;
        sum.set_pad(tensor::Pad::Undefined);
        spent.push(sum);
        let sum = spent.len() - 1;
        let work = sandwich::inverse(&mut self.dram_state()?.alloc, &spent[first], cols, eps)?;
        let inverse = self.execute_on(work, few, RESET_BUDGET)?;
        inverse.set_pad(tensor::Pad::Undefined);
        spent.push(inverse);
        let work = sandwich::scaled_add(
            &mut self.dram_state()?.alloc,
            &spent[sum],
            &spent[sum + 1],
            scale,
            x,
            second.map(|i| &spent[i]),
        )?;
        let y = self.execute_on(work, wide, RESET_BUDGET)?;
        y.set_pad(tensor::Pad::Undefined);
        let (Some((scale, eps, elem)), Some(second)) = (then, second) else {
            return Ok((y, None));
        };
        let normed = (|| {
            let work = sandwich::inverse(&mut self.dram_state()?.alloc, &spent[second], cols, eps)?;
            let inverse = self.execute_on(work, few, RESET_BUDGET)?;
            inverse.set_pad(tensor::Pad::Undefined);
            spent.push(inverse);
            let inverse = &spent[spent.len() - 1];
            let alloc = &mut self.dram_state()?.alloc;
            let work = sandwich::scaled(alloc, &y, inverse, scale, elem, stack)?;
            self.execute_on(work, wide, RESET_BUDGET)
        })();
        match normed {
            Ok(n) => {
                n.set_pad(tensor::Pad::Undefined);
                Ok((y, Some(n)))
            }
            Err(e) => {
                self.free(y)?;
                Err(e)
            }
        }
    }

    /// Each row's L2 clip factor, `min(scale / (sqrt(sum(a a)) + eps), cap)` over its columns,
    /// `[rows, 1]` (`sfpu::norm::Statistic::L2Clip`): one op, bit for bit the eight `Tt` composes
    /// it from (`MUL`, the sum over columns, `SQRT`, `ADD_SCALAR`, `RECIP`, `MUL_SCALAR`, `GT_S`,
    /// `MASK_FILL`). A job a tile row, as [`Session::rms`]'s.
    pub fn l2_clip_factor(
        &mut self,
        a: &DramTensor,
        eps: f32,
        scale: f32,
        cap: f32,
    ) -> Result<DramTensor, TensorError> {
        if cap.is_nan() {
            return Err(TensorError::Shape("an L2 clip's bound is a NaN".into()));
        }
        let stat = crate::sfpu::norm::Statistic::L2Clip { eps, scale, cap };
        let units = self.spread_for(a.grid()[0]);
        let work = tensor::sfpu_row_statistic(&mut self.dram_state()?.alloc, a, stat)?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// An L2 clip, `a min(scale / (sqrt(sum(a a)) + eps), cap)` over each row: bit for bit
    /// [`Session::l2_clip_factor`] then `kind::MUL` by its column, the two ops `Tt` ran. Rows that
    /// [`row_stat_apply_fits`] (a decode step's heads) run as one op
    /// ([`tensor::row_statistic_apply`], with [`row_stat_apply`] on): the factor and the product
    /// with no barrier between them; others as the two ops.
    pub fn l2_clip(
        &mut self,
        a: &DramTensor,
        eps: f32,
        scale: f32,
        cap: f32,
    ) -> Result<DramTensor, TensorError> {
        if cap.is_nan() {
            return Err(TensorError::Shape("an L2 clip's bound is a NaN".into()));
        }
        let stat = crate::sfpu::norm::Statistic::L2Clip { eps, scale, cap };
        if self.row_stat_apply_takes(a, None) {
            return self.row_stat_apply(a, stat, None, tensor::Elem::F32);
        }
        let factor = self.l2_clip_factor(a, eps, scale, cap)?;
        let mul = tensor::Eltwise {
            kind: crate::kind::MUL,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let out = self.eltwise3_as(mul, a, Some(&factor), None, None);
        self.free(factor)?;
        out
    }

    /// Whether `a` (and `gamma`) take [`tensor::row_statistic_apply`]: [`row_stat_apply`] on, F32
    /// rows that [`row_stat_apply_fits`], a `gamma` of one row as wide, and the element-wise ops
    /// on the SFPU's precise programs.
    fn row_stat_apply_takes(&self, a: &DramTensor, gamma: Option<&DramTensor>) -> bool {
        let div = tensor::Eltwise {
            kind: crate::sfpu::ops::kind_sfpu::DIV,
            scalar: 0.0,
            scalar2: 0.0,
        };
        row_stat_apply()
            && row_stat_apply_fits(a.rows, a.cols)
            && a.elem == tensor::Elem::F32
            && gamma.is_none_or(|g| (g.rows, g.cols, g.elem) == (1, a.cols, tensor::Elem::F32))
            && div.in_mode(self.math).kind == div.kind
    }

    /// [`tensor::row_statistic_apply`] run: each tile row's runs spread as a decode row's
    /// [`tensor::rms_divide`] spreads its tiles, at least [`RMS_DIVIDE_TILES`] a job (every job
    /// reads its tile row whole).
    fn row_stat_apply(
        &mut self,
        a: &DramTensor,
        stat: crate::sfpu::norm::Statistic,
        gamma: Option<&DramTensor>,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let per = a.grid()[1];
        let per_row = self
            .spread_for(tiles_of(a))
            .min(per.div_ceil(RMS_DIVIDE_TILES))
            .max(1);
        let work = tensor::row_statistic_apply(
            &mut self.dram_state()?.alloc,
            a,
            stat,
            gamma,
            per_row,
            out,
        )?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        self.last_runs = Some((out.placement.clone(), tiles_of(&out), units));
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// `a / sqrt(mean(a a) + eps)` over each row, RMSNorm up to its scale: bit for bit
    /// [`Session::rms`] then `kind_sfpu::DIV` by its column. A decode row with a packed row
    /// ([`Session::set_packed_rms`]) runs as one op ([`tensor::rms_divide`]): every unit computes
    /// the statistic from the packed row and divides its own tiles, so no unit waits on one that
    /// computed the statistic alone ([`Session::set_rms_divide`] turns it off). With `gamma`
    /// (`[1, cols]`), the result is then multiplied by it, a row broadcast down `a`'s rows: bit for
    /// bit the norm then `kind::MUL` by `gamma`, inside the same op on a decode row. Rows that
    /// [`row_stat_apply_fits`] (a decode step's heads, up to 32 rows of up to 256 columns) run as
    /// one op too ([`tensor::row_statistic_apply`], with [`row_stat_apply`] on): the statistic,
    /// the division and the scale with no barrier between them.
    pub fn rms_norm(
        &mut self,
        a: &DramTensor,
        gamma: Option<&DramTensor>,
        eps: f32,
    ) -> Result<DramTensor, TensorError> {
        self.rms_norm_as(a, gamma, eps, tensor::Elem::F32)
    }

    /// A grouped RMSNorm with a scale a column: each row's columns in groups of `group`, each
    /// group divided by `sqrt(mean(g g) + eps)` of its own columns `g`, then the whole row
    /// multiplied by `gamma` (`[1, cols]`) if given. Any model's grouped norm (a group norm over
    /// the features, or several streams' norms side by side as one row). One op
    /// ([`tensor::row_statistic_apply_grouped`]): a job a tile row, a group and a run of its
    /// tiles, the statistic, the division and the scale with no barrier between them; bit for
    /// bit, group by group, [`Session::rms`] of the group's columns, `kind_sfpu::DIV` by it and
    /// `kind::MUL` by `gamma`. `out` as [`Session::rms_norm_as`]'s. One group (`group` the
    /// row's width) is [`Session::rms_norm_as`]. Refused: a group that is not a whole number of
    /// tiles (32 columns) dividing the row, one wider than a statistic job takes
    /// (`sfpu::norm::fits`), a tensor not F32, and a math mode whose division is not
    /// `kind_sfpu::DIV`.
    pub fn rms_norm_grouped_as(
        &mut self,
        a: &DramTensor,
        gamma: Option<&DramTensor>,
        group: usize,
        eps: f32,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        if group == a.cols {
            return self.rms_norm_as(a, gamma, eps, out);
        }
        let div = tensor::Eltwise {
            kind: crate::sfpu::ops::kind_sfpu::DIV,
            scalar: 0.0,
            scalar2: 0.0,
        };
        if group == 0 || group % 32 != 0 || a.cols % group != 0 {
            return Err(TensorError::Shape(format!(
                "a grouped RMSNorm of {} columns in groups of {group}: a group is a whole number \
                 of tiles (32 columns) that divides the row",
                a.cols
            )));
        }
        if div.in_mode(self.math).kind != div.kind {
            return Err(TensorError::Shape(
                "a grouped RMSNorm divides by its statistic: not in this math mode".into(),
            ));
        }
        let groups = a.cols / group;
        let tpg = group / 32;
        // Each group's runs from the units the tensor's tiles spread over, at least
        // [`RMS_DIVIDE_TILES`] a job: every job of a group reads the group's tiles whole.
        let jobs = a.grid()[0] * groups;
        let per_group = (self.spread_for(tiles_of(a)) / jobs)
            .min(tpg.div_ceil(RMS_DIVIDE_TILES))
            .max(1);
        // Whole wide groups a job: streamed, and where they do not divide evenly over the units,
        // their ends dealt over all.
        if let (Some(g), tensor::Elem::F32, 1, RowStatProbe::Off) =
            (gamma, out, per_group, probing_row_stat())
        {
            let units = self.spread_for(jobs).max(1);
            if g.elem == tensor::Elem::F32
                && [g.rows, g.cols] == [1, a.cols]
                && crate::hyper_fused::grouped_norm_takes(tpg)
            {
                let work = self.dram_state().and_then(|d| {
                    crate::hyper_fused::grouped_norm(&mut d.alloc, a, g, groups, eps, units)
                })?;
                let (_, xn) = self.submit_norm(work)?;
                self.last_runs = None;
                return Ok(xn);
            }
        }
        let work = tensor::row_statistic_apply_grouped(
            &mut self.dram_state()?.alloc,
            a,
            crate::sfpu::norm::Statistic::Rms { eps },
            gamma,
            groups,
            per_group,
            out,
        )?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        self.last_runs = Some((out.placement.clone(), tiles_of(&out), units));
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// [`Session::rms_norm_grouped_as`] over each group's `[rows, width]` block of `src`, read
    /// where it lies (`at[g]`, whole tiles; R1-general step 1, `tensor::RowSource::Blocks`): the
    /// rows a view's tile-aligned column blocks make (a joined projection's heads, a head-major
    /// tensor read token-major), with no copy of them made first. The result `[rows, groups
    /// width]`, bit for bit what the norm of the copy gives (the same tiles into the same
    /// slots). `gamma` is `[1, groups width]` or `[1, width]` (every group's own scale).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_grouped_blocks_as(
        &mut self,
        src: &DramTensor,
        rows: usize,
        width: usize,
        at: &[[usize; 2]],
        gamma: Option<&DramTensor>,
        eps: f32,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let div = tensor::Eltwise {
            kind: crate::sfpu::ops::kind_sfpu::DIV,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let groups = at.len();
        if groups == 0 || width == 0 || width % 32 != 0 {
            return Err(TensorError::Shape(format!(
                "a grouped RMSNorm over {groups} blocks of {width} columns: whole tiles a group"
            )));
        }
        if div.in_mode(self.math).kind != div.kind {
            return Err(TensorError::Shape(
                "a grouped RMSNorm divides by its statistic: not in this math mode".into(),
            ));
        }
        let tpg = width / 32;
        let jobs = rows.div_ceil(32) * groups;
        let tiles = rows.div_ceil(32) * tpg * groups;
        let per_group = (self.spread_for(tiles) / jobs)
            .min(tpg.div_ceil(RMS_DIVIDE_TILES))
            .max(1);
        let source = tensor::RowSource::Blocks {
            tensor: src,
            rows,
            width,
            at: at.to_vec(),
        };
        let work = tensor::row_statistic_apply_from(
            &mut self.dram_state()?.alloc,
            &source,
            crate::sfpu::norm::Statistic::Rms { eps },
            gamma,
            groups,
            per_group,
            out,
        )?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        self.last_runs = Some((out.placement.clone(), tiles_of(&out), units));
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// [`Session::rms_norm`] with its result as `out`: `Elem::BF16` rounds the F32 norm once,
    /// ties-even, in `Dst` before a BF16 pack (the norm's last op, the scale's product or the
    /// division) -- bit for bit the F32 norm then [`Session::bf16_from_f32`], with no F32 result
    /// written: what a product reads as its BF16 `A`. A decode row's packed twin is BF16 too.
    pub fn rms_norm_as(
        &mut self,
        a: &DramTensor,
        gamma: Option<&DramTensor>,
        eps: f32,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let div = tensor::Eltwise {
            kind: crate::sfpu::ops::kind_sfpu::DIV,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let kt = a.cols / 32;
        let fused = self.rms_divide
            && self.packed_rms
            && a.rows == 1
            && a.cols % 32 == 0
            && kt >= PACKED_A_K_TILES
            && a.elem == tensor::Elem::F32
            && div.in_mode(self.math).kind == div.kind;
        if !fused {
            // A decode step's heads: the statistic, the division and the scale as one op.
            if !PROBE_NORM_TAIL.load(std::sync::atomic::Ordering::Relaxed)
                && self.row_stat_apply_takes(a, gamma)
            {
                let stat = crate::sfpu::norm::Statistic::Rms { eps };
                return self.row_stat_apply(a, stat, gamma, out);
            }
            let stat = self.rms(a, eps)?;
            if a.rows > 1 && PROBE_NORM_TAIL.load(std::sync::atomic::Ordering::Relaxed) {
                self.free(stat)?;
                let left = self.empty(a.rows, a.cols, out)?;
                left.set_pad(tensor::Pad::Undefined);
                NORM_TAILS_FREED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(left);
            }
            // The division is the last op without a scale: it then makes `out`.
            let quotient = if gamma.is_some() { None } else { Some(out) };
            let normed = self.eltwise3_as(div, a, Some(&stat), None, quotient);
            self.free(stat)?;
            let Some(gamma) = gamma else {
                return normed;
            };
            let normed = normed?;
            let mul = tensor::Eltwise {
                kind: crate::kind::MUL,
                scalar: 0.0,
                scalar2: 0.0,
            };
            let scaled = self.eltwise3_as(mul, &normed, Some(gamma), None, Some(out));
            self.free(normed)?;
            return scaled;
        }
        let (packed, made) = match self.packed_twin(a).cloned() {
            Some(twin) => (twin, false),
            None => {
                let units = self.spread_for(kt);
                let work = tensor::pack_row(&mut self.dram_state()?.alloc, a, units)?;
                (self.execute_on(work, units, RESET_BUDGET)?, true)
            }
        };
        // Every job reads the whole packed row (`K / 1024` tiles, on a channel or two): at a
        // tile of `a` a job, 64 of them reading it at once cost more than they save (card 0,
        // `K` 2048: 17.5 us on 64 units, 14.4 on 32, 16.4 on 16; the two ops 19.8).
        let units = self
            .spread_for(tiles_of(a))
            .min(kt.div_ceil(RMS_DIVIDE_TILES))
            .max(1);
        // The twin holds the result as it is packed (a gate's `Out::Bf16AsFp32` packs FP32).
        let packed_elem = match out {
            tensor::Elem::BF16 => tensor::result_elem(
                crate::sfpu::ops::kind_sfpu::DIV,
                crate::sfpu::kernel::Formats {
                    bf16_in: false,
                    out: tensor::bf16_result(),
                },
            ),
            other => other,
        };
        let twin = self.new_twin(a.rows, a.cols, packed_elem)?;
        let work = self.dram_state().and_then(|d| {
            tensor::rms_divide(
                &mut d.alloc,
                a,
                &packed,
                gamma,
                eps,
                units,
                twin.as_ref(),
                out,
            )
        });
        let out = match work {
            Ok(work) => self.execute_on(work, units, RESET_BUDGET),
            Err(e) => Err(e),
        };
        self.keep_twin(&out, twin)?;
        if made {
            self.free(packed)?;
        }
        let out = out?;
        self.last_runs = Some((out.placement.clone(), tiles_of(&out), units));
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Rotary position embedding as one op ([`tensor::rope_blocks`]): `x cos + rotate(x) sin` over
    /// blocks of resident tensors whose columns are heads of `head` columns, bit for bit the two
    /// products and the sum.
    pub fn rope(
        &mut self,
        x: tensor::BlockOperand<'_>,
        cos: tensor::BlockOperand<'_>,
        sin: tensor::BlockOperand<'_>,
        head: usize,
    ) -> Result<DramTensor, TensorError> {
        self.rope_as(x, cos, sin, head, tensor::Elem::F32)
    }

    /// [`Session::rope`] with its result `out`: BF16 rounds it once at the pack (a BF16 KV
    /// cache's keys, written as RoPE leaves them), bit for bit the F32 result narrowed.
    pub fn rope_as(
        &mut self,
        x: tensor::BlockOperand<'_>,
        cos: tensor::BlockOperand<'_>,
        sin: tensor::BlockOperand<'_>,
        head: usize,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let tiles = x.dims[0].div_ceil(32) * x.dims[1].div_ceil(32);
        let units = self.spread_for(tiles);
        let work =
            tensor::rope_blocks(&mut self.dram_state()?.alloc, x, cos, sin, head, units, out)?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// [`Session::rope_as`] written into `into` (a column view of a tensor the caller holds,
    /// `DramTensor::cols_view`), of `x`'s block's dims, its element the result's: tensor
    /// parallelism's RoPE on each card's heads, into its columns of a whole-width tensor that an
    /// exchange completes (`docs/guide/multi-card.md`). The same jobs as
    /// [`Session::rope_as`]'s, so the same bits; any twin of `into`'s allocation is dropped, and
    /// nothing of `into` is freed on an error.
    pub fn rope_into(
        &mut self,
        x: tensor::BlockOperand<'_>,
        cos: tensor::BlockOperand<'_>,
        sin: tensor::BlockOperand<'_>,
        head: usize,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        self.drop_twin(into)?;
        let tiles = x.dims[0].div_ceil(32) * x.dims[1].div_ceil(32);
        let units = self.spread_for(tiles);
        let work = tensor::rope_blocks_into(
            &mut self.dram_state()?.alloc,
            x,
            cos,
            sin,
            head,
            units,
            into.elem,
            Some(into),
        )?;
        // The work's `out` is an alias of `into`: freeing it on an error frees nothing.
        self.execute_on(work, units, RESET_BUDGET)?;
        into.set_pad(tensor::Pad::Undefined);
        Ok(())
    }

    /// [`Session::cast_block`] written into `into` (a column view of a tensor the caller holds),
    /// of the block's dims, its element `into`'s: tensor parallelism's cast of each card's
    /// columns (a value head's, to a BF16 cache's type) into its columns of a whole-width tensor.
    /// The same jobs, so the same bits; nothing of `into` is freed on an error.
    pub fn cast_block_into(
        &mut self,
        block: tensor::BlockOperand<'_>,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        self.drop_twin(into)?;
        let units = self.spread_for(block.dims[0].div_ceil(32) * block.dims[1].div_ceil(32));
        let overlap = self.overlap();
        let mut op = crate::tile_op::cast(block, into.elem)?;
        let work = op.build_into(&mut self.dram_state()?.alloc, units, overlap, Some(into))?;
        self.execute_on(work, units, RESET_BUDGET)?;
        Ok(())
    }

    /// The index of the `[1, cols]` F32 row `a`'s largest element as a `[1, 1]` I32, or of each of
    /// `[rows, cols]`'s (`rows` up to 32, a batched decode step's logits) as `[rows, 1]`
    /// (`crate::sfpu::select`): the first maximum, any NaN above every number (the first NaN),
    /// `-0` and `+0` equal, as `torch.argmax` and burn-tt's argmax choose. Two ops: each unit's
    /// run of tiles to a partial, then one unit's choice among them. A decode step's next token,
    /// with no download of its logits. Any width: past [`tensor::ARGMAX_FAN_IN`] partials (a row
    /// wider than 65,536 columns), they fold in levels first ([`tensor::argmax_fold`]), one op a
    /// level, so a wide vocabulary's row is never cut into parts.
    ///
    /// More than 32 rows, of at most `32` [`tensor::ARGMAX_RUN_MAX`] columns, are one op
    /// ([`tensor::argmax_tall`]).
    pub fn argmax_row(&mut self, a: &DramTensor) -> Result<DramTensor, TensorError> {
        if a.rows > 32 {
            let work = tensor::argmax_tall(&mut self.dram_state()?.alloc, a)?;
            let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
            let out = self.execute_on(work, units, RESET_BUDGET)?;
            out.set_pad(tensor::Pad::Undefined);
            return Ok(out);
        }
        let partials = self.argmax_levels(a, 0)?;
        self.argmax_choose(partials)
    }

    /// One part of a row's argmax split over cards (tensor parallelism's greedy pick on
    /// vocabulary halves, `docs/guide/multi-card.md`): `a` (F32 `[rows <= 32,
    /// cols]`, a column view of this card's columns) read as columns `first..first + cols` of the
    /// row, its best key and that key's index (the row's own column) written as one partial of
    /// [`crate::sfpu::select`] to tile `at` of `into` (an F32 tensor of `a`'s rows the caller
    /// holds). [`Session::argmax_of_partials`] over every part's partial, side by side, is the
    /// whole row's [`Session::argmax_row`] bit for bit: the order is total (the key, then the
    /// smaller index), so the levels it is chosen in do not matter. The same jobs as
    /// `argmax_row`'s up to the last; any twin of `into`'s allocation is dropped, and nothing of
    /// `into` is freed on an error.
    pub fn argmax_partial_into(
        &mut self,
        a: &DramTensor,
        first: usize,
        into: &DramTensor,
        at: usize,
    ) -> Result<(), TensorError> {
        self.drop_twin(into)?;
        let partials = self.argmax_levels(a, first)?;
        // Submitted, not executed: nothing of `into` is freed on an error.
        let done = tensor::argmax_partial_into(&partials, into, at)
            .and_then(|w| self.submit_jobs_on(w.jobs, w.desc, 1, RESET_BUDGET));
        self.free(partials)?;
        done?;
        into.set_pad(tensor::Pad::Undefined);
        Ok(())
    }

    /// The index of each row's best among `partials` (`[rows, 32 n]` F32, `n` partials of
    /// [`crate::sfpu::select`] side by side: [`Session::argmax_partial_into`]'s), as
    /// [`Session::argmax_row`] chooses among its own: an I32 `[rows, 1]`. `partials` is read,
    /// not freed.
    pub fn argmax_of_partials(&mut self, partials: &DramTensor) -> Result<DramTensor, TensorError> {
        partials.expect("an argmax's partials", tensor::Elem::F32)?;
        if partials.cols % 32 != 0 {
            return Err(TensorError::Shape(format!(
                "an argmax's partials [{}, {}]: whole tiles, one a partial",
                partials.rows, partials.cols
            )));
        }
        let mut level = None;
        while level.as_ref().unwrap_or(partials).grid()[1] > tensor::ARGMAX_FAN_IN {
            let next = self.argmax_fold(level.as_ref().unwrap_or(partials));
            if let Some(l) = level.take() {
                self.free(l)?;
            }
            level = Some(next?);
        }
        let chosen = self
            .dram_state()
            .and_then(|d| tensor::argmax_choose(&mut d.alloc, level.as_ref().unwrap_or(partials)))
            .and_then(|work| self.execute_on(work, 1, RESET_BUDGET));
        if let Some(l) = level {
            self.free(l)?;
        }
        let out = chosen?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// One level of a row's argmax past its partials ([`tensor::argmax_fold`]).
    fn argmax_fold(&mut self, partials: &DramTensor) -> Result<DramTensor, TensorError> {
        let work = tensor::argmax_fold(&mut self.dram_state()?.alloc, partials)?;
        let jobs = work.jobs.len();
        let units = self.spread_for(jobs).clamp(1, ARGMAX_UNITS.min(jobs));
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// `a`'s partials (indices counted from `first`), folded in levels to at most
    /// [`tensor::ARGMAX_FAN_IN`].
    fn argmax_levels(&mut self, a: &DramTensor, first: usize) -> Result<DramTensor, TensorError> {
        let ct = a.grid()[1];
        let units = self.spread_for(ct).clamp(1, ARGMAX_UNITS);
        let work = tensor::argmax_partials_from(&mut self.dram_state()?.alloc, a, units, first)?;
        let mut partials = self.execute_on(work, units, RESET_BUDGET)?;
        while partials.grid()[1] > tensor::ARGMAX_FAN_IN {
            let next = self.argmax_fold(&partials);
            self.free(partials)?;
            partials = next?;
        }
        Ok(partials)
    }

    /// The choice among `partials` (at most [`tensor::ARGMAX_FAN_IN`]), which it frees.
    fn argmax_choose(&mut self, partials: DramTensor) -> Result<DramTensor, TensorError> {
        let chosen = self
            .dram_state()
            .and_then(|d| tensor::argmax_choose(&mut d.alloc, &partials))
            .and_then(|work| self.execute_on(work, 1, RESET_BUDGET));
        self.free(partials)?;
        let out = chosen?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// The columns each row of the F32 `scores` (`[rows, cols]`, whole tiles) leaves out when it
    /// keeps its `k` best among its first `limits[r]` (I32 `[rows, 1]`), of equals the earliest, as
    /// a Bool `[rows, cols]` ([`tensor::leave_out_rows`], `crate::sfpu::choose`): three ops, the
    /// rows packed, a job a row, and its result's rows put back.
    pub fn leave_out(
        &mut self,
        scores: &DramTensor,
        limits: &DramTensor,
        k: usize,
    ) -> Result<DramTensor, TensorError> {
        let packed = self.leave_out_rows(scores, limits, k)?;
        let units = self.units.len();
        let [rows, cols] = [scores.rows, scores.cols];
        let work = self
            .dram_state()
            .and_then(|d| tensor::unpack_rows(&mut d.alloc, &packed, rows, cols, units));
        let out = work.and_then(|work| self.execute_on(work, units, RESET_BUDGET));
        self.free(packed)?;
        out
    }

    /// The ids of each row's `k` largest scores ([`crate::wide_top_k`]), of equals the earliest,
    /// ascending, as an I32 `[rows, k]`: `scores` an F32 `[rows, cols]` of whole tiles, of whose row
    /// `r` the first `limits[r]` (I32 `[rows, 1]`, at most `cols`) count. A row with fewer than `k`
    /// that count has them first, then `fill`. `k` up to [`crate::sfpu::choose_ids::MAX_K`], `cols`
    /// any: the rows packed, then a level a [`crate::sfpu::choose_ids::fan_in`] of the length, a job a
    /// segment. [`Session::top_k_ids`] is the choice for `k` up to 16.
    pub fn wide_top_k_ids(
        &mut self,
        scores: &DramTensor,
        limits: &DramTensor,
        k: usize,
        fill: u32,
    ) -> Result<DramTensor, TensorError> {
        let mut dense = self.leave_out_packed(scores)?;
        let (mut places, mut limits) = (scores.cols, Some(limits));
        loop {
            let from = crate::wide_top_k::Level {
                dense: &dense,
                places,
                rows: scores.rows,
                limits,
            };
            let (last, survivors) = (from.is_last(), from.survivors(k));
            let work = self
                .dram_state()
                .and_then(|d| crate::wide_top_k::level(&mut d.alloc, from, k, fill));
            let out = work.and_then(|work| {
                let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
                self.execute_on(work, units, RESET_BUDGET)
            });
            self.free(dense)?;
            dense = out?;
            dense.set_pad(tensor::Pad::Undefined);
            if last {
                return Ok(dense);
            }
            (places, limits) = (survivors, None);
        }
    }

    /// [`Session::leave_out`]'s result in the packed rows' form: its first two ops.
    pub fn leave_out_rows(
        &mut self,
        scores: &DramTensor,
        limits: &DramTensor,
        k: usize,
    ) -> Result<DramTensor, TensorError> {
        let dense = self.leave_out_packed(scores)?;
        let out = self.leave_out_dense(&dense, scores.cols, limits, k);
        self.free(dense)?;
        out
    }

    /// [`Session::leave_out_rows`]' first op: `scores`' rows packed dense ([`tensor::pack_rows`]).
    pub fn leave_out_packed(&mut self, scores: &DramTensor) -> Result<DramTensor, TensorError> {
        let units = self.units.len();
        let work = tensor::pack_rows(&mut self.dram_state()?.alloc, scores, units)?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// [`Session::leave_out_rows`]' second op, of rows already packed.
    pub fn leave_out_dense(
        &mut self,
        dense: &DramTensor,
        cols: usize,
        limits: &DramTensor,
        k: usize,
    ) -> Result<DramTensor, TensorError> {
        let alloc = &mut self.dram_state()?.alloc;
        let work = tensor::leave_out_rows(alloc, dense, cols, limits, k)?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// The indices of each row's `k` largest elements of the F32 `a` (`[rows, cols]`), ascending, as
    /// an I32 `[rows, k]` (`crate::sfpu::topk`): argmax's order (any NaN above every number, `-0` and
    /// `+0` equal, of equal values the first), so the chosen are a stable descending sort's first
    /// `k`. A mixture-of-experts router's choice, kept on the card for the routed products, and
    /// sampling's top-k. Rows of up to [`tensor::TOP_K_RUN_MAX`] tiles are one op (a job a group of
    /// four rows); a wider row (a vocabulary) is runs of tiles over units, each run's `k` best a
    /// partial, then levels of folds while more partials remain than one choice takes
    /// ([`tensor::TOP_K_FAN_IN`]), then the choice, one op each. `k` up to
    /// [`crate::sfpu::topk::MAX_K`].
    pub fn top_k_ids(&mut self, a: &DramTensor, k: usize) -> Result<DramTensor, TensorError> {
        let ct = a.grid()[1];
        let out = if ct <= tensor::TOP_K_RUN_MAX {
            let work = tensor::top_k_ids(&mut self.dram_state()?.alloc, a, k)?;
            let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
            self.execute_on(work, units, RESET_BUDGET)?
        } else {
            let mut partials = self.top_k_partials(a, k)?;
            while partials.grid()[1] > tensor::TOP_K_FAN_IN {
                let next = self.top_k_fold(&partials, k);
                self.free(partials)?;
                partials = next?;
            }
            let chosen = self
                .dram_state()
                .and_then(|d| tensor::top_k_choose(&mut d.alloc, &partials, k))
                .and_then(|work| {
                    let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
                    self.execute_on(work, units, RESET_BUDGET)
                });
            self.free(partials)?;
            chosen?
        };
        out.set_pad(tensor::OpPadding::produces(&tensor::TopKIds, &[a]));
        Ok(out)
    }

    /// The first phase of a wide row's top-k ([`tensor::top_k_partials`]).
    fn top_k_partials(&mut self, a: &DramTensor, k: usize) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(a.grid()[1]).clamp(1, ARGMAX_UNITS);
        let work = tensor::top_k_partials(&mut self.dram_state()?.alloc, a, k, units)?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// One level of a wide row's top-k over partials ([`tensor::top_k_fold`]).
    fn top_k_fold(&mut self, partials: &DramTensor, k: usize) -> Result<DramTensor, TensorError> {
        let work = tensor::top_k_fold(&mut self.dram_state()?.alloc, partials, k)?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// Each row's [`topk::MAX_K`](crate::sfpu::topk::MAX_K) (16) largest elements of the F32 `a`
    /// (`[rows, cols]`) with their indices, as an F32 `[rows, 32]`: the values best first, then the
    /// indices, whole numbers, in the same order. The order is [`Session::top_k_ids`]'; a value is
    /// the element's bits but for `-0`, which is `+0`, and a NaN, which is the positive quiet one.
    ///
    /// With `of_pairs`, `a` is such results side by side (`[rows, 32 n]`, `n` 2 or more), the
    /// indices what the caller made of them (whole numbers `0..2^24`, no two of a row equal), and
    /// the result the best of all of them: a row split over cards.
    ///
    /// Its levels are `top_k_ids`' down to one partial, which is this form
    /// ([`crate::sfpu::topk::partial_finish`]); no gather reads the row again.
    pub fn top_k_pairs(
        &mut self,
        a: &DramTensor,
        of_pairs: bool,
    ) -> Result<DramTensor, TensorError> {
        let k = crate::sfpu::topk::MAX_K;
        if of_pairs && (a.elem != tensor::Elem::F32 || a.cols < 64 || a.cols % 32 != 0) {
            return Err(TensorError::Shape(format!(
                "the best of [{}, {}] {:?} pairs: two or more F32 tiles a row",
                a.rows, a.cols, a.elem
            )));
        }
        let mut best = match of_pairs {
            true => self.top_k_fold(a, k)?,
            false => self.top_k_partials(a, k)?,
        };
        while best.grid()[1] > 1 {
            let next = self.top_k_fold(&best, k);
            self.free(best)?;
            best = next?;
        }
        best.set_pad(tensor::Pad::Undefined);
        Ok(best)
    }

    /// Run a decode row's RMSNorm as one op ([`Session::rms_norm`]); on by default. Off, it is
    /// the statistic op then `DIV`, for gates' and benches' comparisons.
    pub fn set_rms_divide(&mut self, on: bool) {
        self.rms_divide = on;
    }

    /// Inclusive scan down rows, carrying each prefix between tiles: FP32
    /// sum/product, raw-total-order or Flex-order (NaN-propagating, IEEE)
    /// min/max -- these preserve the selected datum's bits -- or the wrapping
    /// and signed I32 scans, which take and give an I32 tensor
    /// ([`crate::sfpu::scan::ScanOp::elem`]).
    pub fn scan(
        &mut self,
        a: &DramTensor,
        op: crate::sfpu::scan::ScanOp,
    ) -> Result<DramTensor, TensorError> {
        let work = tensor::sfpu_scan(&mut self.dram_state()?.alloc, a, op)?;
        let out = self.execute(work, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Opt-in hardware precision reduction. Stochastic state is inherited
    /// from each executing core, so replay advances it. See the functional
    /// model for documented non-IEEE zero/NaN and rounding behavior.
    pub fn hardware_round(
        &mut self,
        a: &DramTensor,
        precision: tt_isa::numerics::stochastic::Precision,
        rounding: tt_isa::numerics::stochastic::Rounding,
    ) -> Result<DramTensor, TensorError> {
        use tt_isa::numerics::stochastic::Precision;
        let offset = if precision == Precision::Bf16 { 0 } else { 3 };
        self.eltwise(
            tensor::Eltwise {
                kind: crate::sfpu::ops::kind_sfpu::HARDWARE_ROUND + offset + rounding as u32,
                scalar: 0.0,
                scalar2: 0.0,
            },
            a,
            None,
        )
    }

    /// Make `t`'s padding what an op needs (`tensor::PadNeed`): nothing when
    /// it already is, or when `t` has no ragged edge; otherwise its edge tiles
    /// refilled ([`tensor::fill_pad`]). In place when `t` owns its slots; a
    /// view shares its parent's, so it is copied first, and the copy --
    /// returned, for the caller to use instead and free -- is filled.
    ///
    /// In-place fills write zeros only, so no view of `t` that claims zero
    /// padding is ever made wrong by one.
    fn meet(
        &mut self,
        t: &DramTensor,
        need: tensor::PadNeed,
    ) -> Result<Option<DramTensor>, TensorError> {
        use tensor::{Pad, PadNeed};
        if need == PadNeed::Any || t.pad() == Pad::Zero {
            return Ok(None);
        }
        if let tensor::Elem::Packed(format) = t.elem {
            return self.zero_packed_padding(t, format).map(Some);
        }
        let units = self.spread_for(tiles_of(t));
        if t.placement.owned() || REPAIR_VIEWS_IN_PLACE.load(std::sync::atomic::Ordering::Relaxed) {
            // A write in place like any other: a packed twin is dropped.
            self.drop_twin(t)?;
            let jobs = tensor::fill_pad(t, 0.0, units)?;
            let desc = fill_pad_desc(t);
            self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
            t.set_pad(Pad::Zero);
            return Ok(None);
        }
        let copy = self.copy(t)?;
        let jobs = tensor::fill_pad(&copy, 0.0, units)?;
        let desc = fill_pad_desc(&copy);
        if let Err(e) = self.submit_jobs_on(jobs, desc, units, RESET_BUDGET) {
            let _ = self.free(copy);
            return Err(e);
        }
        copy.set_pad(Pad::Zero);
        Ok(Some(copy))
    }

    /// A copy of the packed tensor `t` (of `format`) whose padding is zero, for an op that reads
    /// it: a BF16 tensor's datums copied bit for bit with zero around them
    /// (`crate::bf16::repack_padded`). A BFP tensor's padding is zero by construction
    /// ([`DramTensor::from_bfp`]); any other packed tensor whose padding is not known zero is
    /// refused.
    fn zero_packed_padding(
        &mut self,
        t: &DramTensor,
        format: tt_isa::format::TileFormat,
    ) -> Result<DramTensor, TensorError> {
        let Some(bf16) = t.as_bf16() else {
            return Err(TensorError::Shape(format!(
                "a packed {format:?} operand whose padding is not known to be zero"
            )));
        };
        let (rows, cols) = (t.rows, t.cols);
        let sources: Vec<Option<[usize; 2]>> = (0..rows)
            .flat_map(|r| (0..cols).map(move |c| Some([r, c])))
            .collect();
        let zeroed = self.repack_bf16_padded(&bf16, &sources, [rows, cols], 0)?;
        Ok(DramTensor::from_bf16(zeroed, tensor::Pad::Zero))
    }

    /// `op(A) @ op(B)` with every operand and the result in GDDR
    /// ([`tensor::matmul_dram`]), on the resident roles.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram(
        &mut self,
        a: &DramTensor,
        a_transposed: bool,
        b: &DramTensor,
        b_transposed: bool,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        self.matmul_dram_as(
            a,
            a_transposed,
            b,
            b_transposed,
            route,
            fidelity,
            budget,
            tensor::Elem::F32,
        )
    }

    /// [`Session::matmul_dram`] with a result of `out`: F32, or BF16 (roadmap W1, native BF16
    /// arithmetic) -- each output tile rounded once its `K` chain is done, by the compress's
    /// quantize, and packed as BF16, bit for bit `bf16_from_f32` of the F32 product
    /// (`tile_op::matmul()`). A BF16 result has no K-blocked schedule and no packed twin.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_as(
        &mut self,
        a: &DramTensor,
        a_transposed: bool,
        b: &DramTensor,
        b_transposed: bool,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        out_elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        self.matmul_dram_inner(
            a,
            a_transposed,
            b,
            b_transposed,
            route,
            fidelity,
            budget,
            out_elem,
            None,
            None,
            None,
        )
    }

    /// A product whose partials stay in `Dst`, its weight streamed past resident strips of `A`
    /// ([`crate::matmul::weight_stream`]), cut as `shape`: the bits of
    /// [`Session::matmul_dram_as`].
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_weight_stream(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        shape: crate::matmul::weight_stream::Shape,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
        feed: crate::matmul::weight_stream::Feed,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        let out = match out_elem {
            tensor::Elem::F32 => crate::matmul::Out::Fp32,
            tensor::Elem::BF16 => tensor::bf16_result(),
            got => {
                return Err(TensorError::Elem {
                    op: "a weight-stream product".into(),
                    got,
                    wants: tensor::Elem::F32,
                })
            }
        };
        let tiles: Vec<(u8, u8)> = self
            .units
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        let work = self.dram_state().and_then(|d| {
            crate::matmul::weight_stream::jobs(
                &mut d.alloc,
                a,
                b,
                shape,
                fidelity,
                out,
                feed,
                &tiles,
                None,
            )
        })?;
        let units = work.jobs.len();
        self.note_flops(
            2 * a.rows as u64 * a.cols as u64 * b.cols as u64,
            Some(fidelity),
        );
        let c = self.writing_arena(|s| s.execute_on(work, units, budget))?;
        c.set_pad(tensor::Pad::Zero);
        Ok(c)
    }

    /// [`Session::matmul_dram_as`] with the result written into `into`, a tensor the caller
    /// holds or a column view of one ([`DramTensor::cols_view`]), of the result's shape, its
    /// element the result's (F32 or BF16): a product split along `N` over cards writes its
    /// columns into its view of the whole-width tensor, which an exchange then completes
    /// (`docs/guide/multi-card.md`). The same jobs as a product into a new tensor,
    /// so the same bits; no packed twin of the result is made (a twin names a whole tensor), and
    /// any twin of `into`'s allocation is dropped. `into`'s padding claim is the product's.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_into(
        &mut self,
        a: &DramTensor,
        a_transposed: bool,
        b: &DramTensor,
        b_transposed: bool,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        self.matmul_dram_into_with(
            a,
            a_transposed,
            b,
            b_transposed,
            route,
            fidelity,
            budget,
            into,
            None,
        )
    }

    /// [`Session::matmul_dram_into`], the result's rows packed into `dense` (if given) by the jobs
    /// that wrote them.
    #[allow(clippy::too_many_arguments)]
    fn matmul_dram_into_with(
        &mut self,
        a: &DramTensor,
        a_transposed: bool,
        b: &DramTensor,
        b_transposed: bool,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        into: &DramTensor,
        dense: Option<&DramTensor>,
    ) -> Result<(), TensorError> {
        self.drop_twin(into)?;
        let out = self.matmul_dram_inner(
            a,
            a_transposed,
            b,
            b_transposed,
            route,
            fidelity,
            budget,
            into.elem,
            Some(into),
            None,
            dense,
        )?;
        into.set_pad(out.pad());
        Ok(())
    }

    /// [`Session::matmul_dram_into`] of a product of at most 32 rows whose columns go to several
    /// runs of `into`'s columns: `runs` are `(first column, columns)` of `into`, in the product's
    /// column order, their widths summing to its `N`. **One product, however many runs**: the
    /// jobs of the product into a tensor of its own shape, each output tile written to its run's
    /// place ([`tensor::scatter_one_row_into_runs`]), so the same jobs, units and bits as that
    /// product (each output column's `K` sum is its own whichever columns share a product). A
    /// card of a tensor-parallel split holds a fused weight's shares (`[q_c | k_c | v_c]`) as one
    /// weight and writes them where they lie in the whole-width result
    /// (`docs/guide/multi-card.md`).
    ///
    /// `into` is one tile row and interleaved; each run starts a tile column and is whole tile
    /// columns, but one ending at `into`'s last column; the runs are disjoint. Anything else is
    /// refused by name. `into`'s padding claim drops to [`tensor::Pad::Undefined`].
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_into_runs(
        &mut self,
        a: &DramTensor,
        a_transposed: bool,
        b: &DramTensor,
        b_transposed: bool,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        into: &DramTensor,
        runs: &[(usize, usize)],
    ) -> Result<(), TensorError> {
        let n = if b_transposed { b.rows } else { b.cols };
        let refuse = |why: String| {
            Err(TensorError::Shape(format!(
                "a product into runs {runs:?} of a [{}, {}] tensor: {why}",
                into.rows, into.cols
            )))
        };
        if runs.iter().map(|r| r.1).sum::<usize>() != n {
            return refuse(format!("the runs are not the product's {n} columns"));
        }
        let mut tiles = vec![false; into.grid()[1]];
        for &(first, cols) in runs {
            let end = first + cols;
            if first % 32 != 0
                || cols == 0
                || end > into.cols
                || (end % 32 != 0 && end != into.cols)
            {
                return refuse(format!(
                    "columns {first}..{end} are not whole tile columns of it"
                ));
            }
            for t in &mut tiles[first / 32..end.div_ceil(32)] {
                if std::mem::replace(t, true) {
                    return refuse("two runs share a tile column".into());
                }
            }
        }
        if let [(first, cols)] = *runs {
            let view = into.cols_view(first, cols)?;
            return self.matmul_dram_into(
                a,
                a_transposed,
                b,
                b_transposed,
                route,
                fidelity,
                budget,
                &view,
            );
        }
        // The jobs are built to write a stand-in of the product's shape over `into`'s slots (one
        // allocation, so the graph and the capture see `into` written), then sent to the runs.
        let lo = runs.iter().map(|r| r.0).min().unwrap_or(0);
        let stand_in = into.run_view(lo, into.rows, n)?;
        let tile_runs: Vec<(usize, usize)> = runs
            .iter()
            .map(|&(first, cols)| (first / 32, cols.div_ceil(32)))
            .collect();
        self.drop_twin(into)?;
        self.matmul_dram_inner(
            a,
            a_transposed,
            b,
            b_transposed,
            route,
            fidelity,
            budget,
            into.elem,
            Some(&stand_in),
            Some((into, &tile_runs)),
            None,
        )?;
        into.set_pad(tensor::Pad::Undefined);
        Ok(())
    }

    /// One `K` half of a row-parallel product (`docs/guide/multi-card.md`, the
    /// Megatron layout's `o` and `down`): `A`'s columns `k0..k0 + half.rows` times `half` (`B`'s
    /// rows from `k0`, a tensor of its own: a card's part, or one card's oracle half) into `into`,
    /// F32, of `[A's rows, half.cols]`: the half's partial, its `K` chain from zero in the product's
    /// own order. `A` is at most 32 rows (one tile row, read through a column view, its padding
    /// claim kept) and interleaved; `k0` starts a tile column; neither operand is transposed.
    /// Anything else is refused by name. A packed operand's values are exact in either `Src`
    /// type: its edge picks the route, as every product's does.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_half_into(
        &mut self,
        a: &DramTensor,
        k0: usize,
        half: &DramTensor,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        self.matmul_dram_half_with(a, k0, half, route, fidelity, budget, into, None)
    }

    /// [`Session::matmul_dram_half_into`], its result's rows packed into `dense` (if given) by the
    /// jobs that wrote them ([`Session::matmul_dram_half_dense`]).
    #[allow(clippy::too_many_arguments)]
    fn matmul_dram_half_with(
        &mut self,
        a: &DramTensor,
        k0: usize,
        half: &DramTensor,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        into: &DramTensor,
        dense: Option<&DramTensor>,
    ) -> Result<(), TensorError> {
        let refuse = |why: String| {
            Err(TensorError::Shape(format!(
                "a row-parallel product's `K` half ([{}, {}] from column {k0} times [{}, {}]): {why}",
                a.rows, a.cols, half.rows, half.cols
            )))
        };
        if into.elem != tensor::Elem::F32 {
            return refuse(format!(
                "its partial is F32 (the halves are added in F32 and rounded once), not {:?}",
                into.elem
            ));
        }
        if k0 % 32 != 0 {
            return refuse("a `K` split not on a tile boundary".into());
        }
        if k0 + half.rows > a.cols {
            return refuse("past `A`'s columns".into());
        }
        if !(1..=32).contains(&a.rows) {
            return refuse("`A` of more than 32 rows (a decode row or a chunk's)".into());
        }
        // Read, not written: the parent's claim stays as it was.
        let claim = a.pad();
        let view = a.cols_view(k0, half.rows);
        a.set_pad(claim);
        let route = match (a.elem, half.elem) {
            (tensor::Elem::Packed(_), _) | (_, tensor::Elem::Packed(_)) => SrcRoute::Tf32FromFp32,
            _ => route,
        };
        self.matmul_dram_into_with(
            &view?, false, half, false, route, fidelity, budget, into, dense,
        )
    }

    /// The two halves of a row-parallel product added: `partials`' columns
    /// `at[0]..at[0] + n` plus its columns `at[1]..at[1] + n`, in that order (card 0's half first),
    /// in F32 on the SFPU (an add correctly rounded), the sum rounded once at the pack to `out`
    /// (F32, or BF16 for a consumer that reads BF16). A new tensor `[partials' rows, n]`; each
    /// block starts a tile column and its whole tiles lie in `partials`.
    pub fn halves_sum_as(
        &mut self,
        partials: &DramTensor,
        at: [usize; 2],
        n: usize,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        if partials.elem != tensor::Elem::F32
            || !matches!(out, tensor::Elem::F32 | tensor::Elem::BF16)
        {
            return Err(TensorError::Shape(format!(
                "a row-parallel product's halves' sum: F32 partials into F32 or BF16, not {:?} into \
                 {out:?}",
                partials.elem
            )));
        }
        // Whole tiles of each block (a ragged `n`'s padding columns added too), the sum then named
        // by its `n` columns: the same tiles, its padding claim undefined.
        let w = n.div_ceil(32) * 32;
        if at.iter().any(|&c| c % 32 != 0 || c + w > partials.cols) {
            return Err(TensorError::Shape(format!(
                "a row-parallel product's halves' sum: blocks of {n} columns at {at:?} of a [{}, \
                 {}] partials tensor (each whole tiles, inside it)",
                partials.rows, partials.cols
            )));
        }
        let block = |c: usize| tensor::BlockOperand {
            tensor: partials,
            at: [0, at[c]],
            dims: [partials.rows, w],
        };
        let add = tensor::Eltwise {
            kind: crate::kind::ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let out = (out == tensor::Elem::BF16).then_some(tensor::Elem::BF16);
        let mut sum = self.eltwise_blocks_as(add, block(0), Some(block(1)), None, out)?;
        if w != n {
            sum.cols = n;
            sum.set_pad(tensor::Pad::Undefined);
        }
        Ok(sum)
    }

    /// One card's row-parallel product: the two-card Megatron layout's arithmetic on
    /// one card (its oracle, `TT_ROW_PARALLEL=halves`). `A` (at most 32 rows) times `B` held as
    /// two `K` row blocks `halves` (`B`'s rows `0..h` and `h..K`, `h` = `halves[0].rows` a whole
    /// number of tiles): each half's partial F32 from zero into its block of one partials tensor
    /// (`[m, 2 np]`, half 0 at column 0 and half 1 at `np`, `n` rounded up to a tile column, as a
    /// tensor-parallel card's destination lies), then the halves added, half 0 first, and rounded
    /// once at the pack to `out` ([`Session::halves_sum_as`]). Anything else is refused by name.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_halves_as(
        &mut self,
        a: &DramTensor,
        halves: [&DramTensor; 2],
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let (m, n, h) = (a.rows, halves[0].cols, halves[0].rows);
        if halves[1].cols != n || h + halves[1].rows != a.cols || h % 32 != 0 {
            return Err(TensorError::Shape(format!(
                "a row-parallel product of [{m}, {}] by halves [{h}, {n}] and [{}, {}]: the halves \
                 are `A`'s columns split on a tile boundary, of one width",
                a.cols, halves[1].rows, halves[1].cols
            )));
        }
        if !(1..=32).contains(&m) {
            return Err(TensorError::Shape(format!(
                "a row-parallel product of {m} rows (at most 32: a decode row or a chunk's)"
            )));
        }
        let np = n.div_ceil(32) * 32;
        let partials = self.empty(m, 2 * np, tensor::Elem::F32)?;
        let made = (|| {
            for (c, half) in halves.into_iter().enumerate() {
                let into = partials.run_view(c * np, m, n)?;
                self.matmul_dram_half_into(a, c * h, half, route, fidelity, budget, &into)?;
            }
            self.halves_sum_as(&partials, [0, np], n, out)
        })();
        self.free(partials)?;
        made
    }

    /// `runs`: where the product's tile columns go instead of `into`'s, a stand-in of its shape
    /// ([`Session::matmul_dram_into_runs`]): the whole tensor and its `(first, tiles)` runs.
    #[allow(clippy::too_many_arguments)]
    fn matmul_dram_inner(
        &mut self,
        a: &DramTensor,
        a_transposed: bool,
        b: &DramTensor,
        b_transposed: bool,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        out_elem: tensor::Elem,
        into: Option<&DramTensor>,
        runs: Option<(&DramTensor, &[(usize, usize)])>,
        dense: Option<&DramTensor>,
    ) -> Result<DramTensor, TensorError> {
        use tensor::OpPadding;
        use tt_isa::format::TileFormat;
        let out = match out_elem {
            tensor::Elem::F32 => crate::matmul::Out::Fp32,
            tensor::Elem::BF16 => tensor::bf16_result(),
            other => {
                return Err(TensorError::Elem {
                    op: "a matmul's result".into(),
                    got: other,
                    wants: tensor::Elem::F32,
                })
            }
        };
        // Before any padding fill: an integer tensor is refused untouched.
        for t in [a, b] {
            if matches!(t.elem, tensor::Elem::I32 | tensor::Elem::Bool) {
                t.expect("a matmul", tensor::Elem::F32)?;
            }
        }
        // Each operand is read as it is, in its own edge format: a packed one (BF16, BFP8/4/2)
        // unpacked in that format, the product of the values it decodes to in FP32, bit for bit
        // (`SrcRoute::Edges`, gates `step232`, `step239`, `step241`).
        let packed = a.format() != TileFormat::FP32 || b.format() != TileFormat::FP32;
        let route = match route {
            SrcRoute::Tf32FromFp32 | SrcRoute::Edges { .. } => {
                SrcRoute::edges(a.format(), b.format()).ok_or_else(|| {
                    TensorError::Shape(format!(
                        "a product of {:?} and {:?} operands: no gather reads them",
                        a.format(),
                        b.format()
                    ))
                })?
            }
            _ if packed => {
                return Err(TensorError::Shape(format!(
                    "packed operands ({:?}, {:?}) multiply through TF32 only, not {route:?}",
                    a.format(),
                    b.format()
                )))
            }
            _ => route,
        };
        if route.packed_a().is_some() && a_transposed {
            return Err(TensorError::Shape(
                "a packed `A` is read untransposed: store its transpose".into(),
            ));
        }
        // Every mantissa bit in the phases the edge formats need ([`Session::set_derived_fidelity`]).
        let fidelity = match fidelity {
            Fidelity::HiFi4 if self.derived_fidelity => route.full_precision(),
            other => other,
        };
        // A single-face TF32 operand has a validated Src transpose route.
        // Conversion is already required by this product; arbitrary storage
        // transpose and physically packed BF16 remain raw-copy operations.
        if b_transposed && [b.rows, b.cols] == [16, 16] && route == SrcRoute::Tf32FromFp32 {
            let prepared = self.transpose_src_block(b, route)?;
            let result = self.matmul_dram_inner(
                a,
                a_transposed,
                &prepared,
                false,
                route,
                fidelity,
                budget,
                out_elem,
                into,
                runs,
                dense,
            );
            let _ = self.free(prepared);
            return result;
        }
        let need = tensor::MatmulPadding;
        // Only padding along `K` reaches a real datum: an output row reads its row
        // of `op(A)` alone, an output column its column of `op(B)`. An operand
        // whose `K` is whole tiles has no padding there, so it is used as it is
        // (no refill: SmolLM2's projections refilled a `[1, 576]` input's 31
        // padding rows every time), and what it holds past `M` or `N` lands in
        // the output's padding ([`tensor::matmul_padding_off_k`]).
        let off_k = tensor::matmul_padding_off_k(a, a_transposed, b, b_transposed);
        let needs = |i: usize| match off_k[i] {
            true => tensor::PadNeed::Any,
            false => need.requires(i),
        };
        let ca = self.meet(a, needs(0))?;
        let cb = match self.meet(b, needs(1)) {
            Ok(c) => c,
            Err(e) => {
                if let Some(c) = ca {
                    let _ = self.free(c);
                }
                return Err(e);
            }
        };
        let [ar, ac] = a.grid();
        let [br, bc] = b.grid();
        let (mt, kt) = if a_transposed { (ac, ar) } else { (ar, ac) };
        let nt = if b_transposed { br } else { bc };
        let units = self.spread_for_product(mt * nt * kt);
        // A one-tile-row product over a long `K` streams its weights: GDDR is saturated by
        // `THIN_STREAM_UNITS` units, and more only share it while each pays its own `A` reads and
        // the deal's last round (`silicon_probe_decode_stream`).
        let units = if self.thin_stream_units && mt == 1 && kt >= THIN_STREAM_K_TILES {
            units.min(if route.packed_b().is_some() {
                self.thin_stream_count_bf16
            } else {
                self.thin_stream_count
            })
        } else {
            units
        };
        // No `MOP` in the matmul: with its loops replayed it is backend-bound,
        // and the math role's `MOP` measured no faster end to end on silicon
        // (row AE) -- while ttsim's FIFO overflows under one (row 68), so the
        // default would be a path only silicon runs. `step36_mop` and
        // `step37_loops` keep the expander gated.
        let allow_mop = false;
        let pipeline = self.pipeline;
        let max_k_tiles = self.matmul_k_block_limit;
        // A measured choice is a trace's: what is timed is a product inside a trace, which pays
        // its planning once. An eager product pays it every call, which nothing timed counts
        // (eager training ran 1.5-2.9x slower on measured blocks, F4b.2), so it runs `Auto`'s.
        let measuring =
            self.block_stream == tensor::BlockStream::Measured && self.capture.is_some();
        let plain = !a_transposed && !b_transposed && runs.is_none() && dense.is_none();
        let streamed = if self.weight_stream && measuring && plain && max_k_tiles.is_none() {
            crate::matmul::weight_stream::choose(a, b, fidelity, units)
        } else {
            None
        };
        if measuring && max_k_tiles.is_none() && streamed.is_none() {
            let k = if a_transposed { a.rows } else { a.cols };
            let n = if b_transposed { b.rows } else { b.cols };
            let m = if a_transposed { a.cols } else { a.rows };
            self.measure_product(
                (a, a_transposed),
                (b, b_transposed),
                route,
                fidelity,
                budget,
                [m, k, n],
                units,
            );
            self.measure_thin(
                (a, a_transposed),
                (b, b_transposed),
                route,
                fidelity,
                budget,
                [m, k, n],
                units,
            );
        }
        let m = if a_transposed { a.cols } else { a.rows };
        {
            let k = if a_transposed { a.rows } else { a.cols };
            let n = if b_transposed { b.rows } else { b.cols };
            self.note_flops(2 * m as u64 * k as u64 * n as u64, Some(fidelity));
        }
        // A block-float `A` is read as whole tiles: a face row of one is not read alone.
        let thin = self.thin_matmul_reads
            && matches!(route.packed_a(), None | Some(TileFormat::BF16))
            && tensor::thin_rows(m, a_transposed) != 0;
        let resident_a = self.resident_matmul_a;
        let unpack_b = self.unpack_transposed_b;
        // One row over a long `K`: every unit would read `A`'s `K / 32` tiles, an entry each,
        // so it is packed `[K / 32, 32]` once, spread over the product's units, and each unit
        // reads `K / 1024`. An FP32 or a BF16 `A` (a BF16 activation, roadmap W1): the packed row
        // keeps its format ([`tensor::pack_row`]).
        let packs = self.packed_thin_a
            && m == 1
            && !a_transposed
            && a.cols % 32 == 0
            && kt >= PACKED_A_K_TILES
            && matches!(route.packed_a(), None | Some(TileFormat::BF16))
            && matches!(route, SrcRoute::Tf32FromFp32 | SrcRoute::Edges { .. });
        // The op that made `A` may have packed it already (`Session::set_packed_twins`): an F32
        // row only, which is what a twin is.
        // A BF16 row's twin is BF16 too (roadmap W1).
        let twin = packs
            .then(|| self.packed_twin(a).cloned())
            .flatten()
            .filter(|t| t.elem == a.elem);
        // A constant's (an operand the capture neither made nor wrote): packed once, outside the
        // capture, and kept as its twin, so no replay packs it again (`tensor::row_twins`).
        let twin = match twin {
            None if packs && ca.is_none() => match self.constant_twin(a, units, budget) {
                Ok(t) => t,
                Err(e) => {
                    if let Some(c) = cb {
                        let _ = self.free(c);
                    }
                    return Err(e);
                }
            },
            t => t,
        };
        if let Some(t) = twin.as_ref().filter(|_| self.capture.is_some()) {
            if self
                .constant_twins
                .iter()
                .any(|(_, c)| c.placement == t.placement)
            {
                self.capture_twins.push(t.placement.clone());
            }
        }
        let packed = if packs && twin.is_none() {
            // On the product's own units: the rest stay out of the op (a unit that sits out ops
            // is free for other work, `docs/guide/matmul.md`).
            let packing = self
                .dram_state()
                .and_then(|d| tensor::pack_row(&mut d.alloc, ca.as_ref().unwrap_or(a), units))
                .and_then(|work| self.execute_on(work, units, budget));
            match packing {
                Ok(p) => Some(p),
                Err(e) => {
                    for c in [ca, cb].into_iter().flatten() {
                        let _ = self.free(c);
                    }
                    return Err(e);
                }
            }
        } else {
            None
        };
        let n = if b_transposed { b.rows } else { b.cols };
        let mkn = [m, if a_transposed { a.rows } else { a.cols }, n];
        let stacks = self.stack_for(a, a_transposed, mkn, b_transposed, (route, fidelity), units);
        let stack = self.stacked_twin(a).filter(|_| stacks).cloned();
        let stacked = match stacks && stack.is_none() {
            true => {
                let stacking = self
                    .dram_state()
                    .and_then(|d| tensor::stack_rows(&mut d.alloc, ca.as_ref().unwrap_or(a), units))
                    .and_then(|work| self.execute_on(work, units, budget));
                match stacking {
                    Ok(s) => Some(s),
                    Err(e) => {
                        for c in [ca, cb].into_iter().flatten() {
                            let _ = self.free(c);
                        }
                        return Err(e);
                    }
                }
            }
            false => None,
        };
        let packed_a = packed.as_ref().or(twin.as_ref());
        let packed_row = packed_a.is_some();
        // A product of few rows over a long `K`, a batched step's: its units read their first
        // blocks' `B` ahead as a one-row product's do (`tile_op::lower`), under the ops since the last.
        let streams = packed_row || (mt == 1 && kt >= THIN_STREAM_K_TILES);
        let stream_k = self.streamed_k;
        let stream_prefetch = self.stream_prefetch;
        let prefetch_units = [self.prefetch_units, self.stream_prefetch_units];
        // `B` as the capture found it: a `B` it allocated or wrote in place may be written
        // after the point a prefetch would read it from, so it is read in the product only.
        let b_read = cb.as_ref().unwrap_or(b);
        let b_fresh = self.capture.as_ref().is_none_or(|c| {
            !c.written
                .iter()
                .chain(self.dram.as_ref().map_or(&[][..], |d| d.alloc.logged()))
                .any(|p| p.same_allocation(&b_read.placement))
        }) || probing_stale_b();
        // In a capture, the units past the product's own that ran nothing since their anchor --
        // the last weight-streaming product, or the last they took part in ([`PrefetchAnchor`])
        // -- each with the barrier it waits for: each can read a job's `B` while the ops between
        // run.
        let spread = self.units.len();
        let mode = self.anchor_mode;
        let (prefetch, anchors): (Vec<usize>, Vec<Option<u32>>) = match &self.capture {
            Some(c)
                if self.weight_prefetch
                    && packed_a.is_some()
                    && b_fresh
                    && !tensor::probing_skip_weights() =>
            {
                match &c.weight_anchor {
                    Some((rel, lens)) => {
                        let anchor = |u: usize| match mode {
                            PrefetchAnchor::Last => Some((*rel, lens[u])),
                            _ => c.unit_anchors.get(u).copied().flatten(),
                        };
                        let mut idle: Vec<(usize, u32)> = (units..spread)
                            .filter(|&u| {
                                mode == PrefetchAnchor::Last || c.units[u].probe_entries == 0
                            })
                            .filter_map(|u| {
                                let (rel, len) = anchor(u)?;
                                (c.units[u].stream.len() == len).then_some((u, rel))
                            })
                            .collect();
                        if mode == PrefetchAnchor::OwnOldest {
                            // Relative targets grow through a capture: the oldest anchor first.
                            idle.sort_by_key(|&(u, rel)| (rel, u));
                        }
                        idle.truncate(self.prefetch_units.max(self.stream_prefetch_units));
                        let mut anchors = vec![None; spread];
                        for &(u, rel) in &idle {
                            anchors[u] = Some(rel);
                        }
                        (idle.into_iter().map(|(u, _)| u).collect(), anchors)
                    }
                    None => (Vec::new(), Vec::new()),
                }
            }
            _ => (Vec::new(), Vec::new()),
        };
        // In a capture, each of the product's units' bound for reading its first job's `B` ahead:
        // the highest `DATA` address the ops it ran since the last weight-streaming product
        // planned, if every one of them is known; and each unit's stream length after that
        // product and after its own anchor, between which its list moves ([`busy_start`]).
        type BusyAnchor = Option<(Vec<usize>, Vec<usize>)>;
        let (busy, busy_anchor): (Vec<Option<u64>>, BusyAnchor) = match &self.capture {
            Some(c)
                if self.busy_prefetch && streams && b_fresh && !tensor::probing_skip_weights() =>
            {
                match &c.weight_anchor {
                    Some((_, lens)) => (
                        (0..units)
                            .map(|u| {
                                c.ops
                                    .iter()
                                    .map(|op| &op.entries[u])
                                    .zip(&c.ops)
                                    .filter(|(r, _)| r.start < r.end && r.start >= lens[u])
                                    .try_fold(tt_isa::l1::DATA.base, |top, (_, op)| {
                                        (op.l1_top != 0).then(|| top.max(op.l1_top))
                                    })
                            })
                            .collect(),
                        Some((
                            lens.clone(),
                            (0..spread)
                                .map(|u| match mode {
                                    PrefetchAnchor::Last => lens[u],
                                    _ => c
                                        .unit_anchors
                                        .get(u)
                                        .copied()
                                        .flatten()
                                        .map_or(lens[u], |(_, len)| len.min(lens[u])),
                                })
                                .collect(),
                        )),
                    ),
                    None => (Vec::new(), None),
                }
            }
            _ => (Vec::new(), None),
        };
        // Each unit's stream length before the product, to tell the units that take part in it.
        let before: Vec<usize> = self.capture.as_ref().map_or(Vec::new(), |c| {
            c.units.iter().map(|u| u.stream.len()).collect()
        });
        let block_stream = match self.block_stream {
            tensor::BlockStream::Measured if !measuring => tensor::BlockStream::Auto,
            mode => mode,
        };
        let (reuse, tiles) = (self.reuse, self.reuse_tiles(units));
        // A one-row output over a long `n` also writes its row packed, as an element-wise op's
        // does ([`Session::set_packed_twins`]): the norm after a residual sum reads it.
        let n = if b_transposed { b.rows } else { b.cols };
        let out_twin = if m == 1 && n % 32 == 0 && into.is_none() {
            self.new_twin(1, n, crate::tile_op::matmul::result_elem(out))?
        } else {
            None
        };
        let mut twinned = false;
        // X10: the in-span columns over the prefetching units too, evenly ([`Session::set_even_deal`])
        // or by a development probe's weights.
        let deal = tensor::probing_deal().or_else(|| self.even_deal.then(Vec::new));
        let built = self.mark();
        let unit_tiles: Vec<(u8, u8)> = self.units[..units]
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        let out = match streamed {
            Some(shape) => self
                .dram_state()
                .and_then(|d| {
                    crate::matmul::weight_stream::jobs(
                        &mut d.alloc,
                        ca.as_ref().unwrap_or(a),
                        cb.as_ref().unwrap_or(b),
                        shape,
                        fidelity,
                        out,
                        crate::matmul::weight_stream::Feed::Stream,
                        &unit_tiles,
                        into,
                    )
                })
                .and_then(|work| {
                    self.stage(HostStage::Build, built);
                    self.writing_arena(|s| s.execute_on(work, units, budget))
                }),
            None => self
                .dram_state()
                .and_then(|d| {
                    tensor::matmul_dram_prefetching_into(
                        &mut d.alloc,
                        ca.as_ref().unwrap_or(a),
                        a_transposed,
                        cb.as_ref().unwrap_or(b),
                        b_transposed,
                        route,
                        fidelity,
                        units,
                        allow_mop,
                        pipeline,
                        max_k_tiles,
                        tensor::Reads {
                            thin,
                            resident_a,
                            unpack_b,
                            packed_a,
                            stacked_a: stack.as_ref().or(stacked.as_ref()),
                            stream_k,
                            stream_prefetch,
                            prefetch_units,
                            block_stream,
                            reuse,
                            out,
                        },
                        &prefetch,
                        spread,
                        &busy,
                        &tiles,
                        deal.as_deref(),
                        into,
                    )
                })
                .and_then(|(mut work, dealt)| {
                    self.stage(HostStage::Build, built);
                    if let Some((whole, runs)) = runs {
                        tensor::scatter_one_row_into_runs(&mut work.jobs, &work.out, whole, runs)?;
                    }
                    if let Some(twin) = &out_twin {
                        twinned = tensor::twin_one_row_scatters(&mut work.jobs, &work.out, twin);
                        if twinned {
                            work.desc = work.desc.writing(twin);
                        }
                    }
                    self.prefetch_anchor = match dealt {
                        Some(_) => anchors,
                        None => Vec::new(),
                    };
                    self.busy_anchor = busy_anchor;
                    // A dense form of the result asked for ([`Session::matmul_dram_half_dense`]):
                    // each tile's rows packed by the job that wrote the tile, so on its unit.
                    let dense = dense.map(|d| {
                        let target = into.cloned().unwrap_or_else(|| work.out.alias());
                        let writers = tensor::tile_writers(&work.jobs, &target);
                        (d.alias(), target, writers, work.jobs.len())
                    });
                    let spread = dealt.unwrap_or(units);
                    let r = self.execute_on(work, spread, budget);
                    self.prefetch_anchor = Vec::new();
                    self.busy_anchor = None;
                    self.busy_moves.clear();
                    if let (Ok(_), Some((d, target, writers, jobs))) = (&r, dense) {
                        let dealt = self.rows_to_dense_dealt(
                            &target,
                            &d,
                            writers.as_deref(),
                            jobs,
                            spread,
                        )?;
                        self.last_dense_dealt = Some(dealt);
                    }
                    r
                }),
        };
        // This product is the next one's anchor: a unit idle after it can prefetch for that one.
        // It is also the own anchor of each unit whose stream grew in it (a job, a list read
        // ahead), and of each unit that has none yet.
        if out.is_ok() && streams {
            let rel = self.barriers;
            if let Some(c) = self.capture.as_mut() {
                let rel = rel.wrapping_sub(c.barriers_base);
                let lens: Vec<usize> = c.units.iter().map(|u| u.stream.len()).collect();
                let lens_all = lens.len();
                c.unit_anchors.resize(lens.len(), None);
                for (u, (&len, own)) in lens.iter().zip(&mut c.unit_anchors).enumerate() {
                    if own.is_none() || before.get(u).is_some_and(|&b| len > b) {
                        *own = Some((rel, len));
                    }
                }
                c.weight_anchor = Some((rel, lens));
                // Only a one-row product's weights stream on the units past its own, which the ops
                // after it then leave alone (`Session::spread_for`).
                c.weight_units = if packed_row { units } else { lens_all };
            }
        }
        let out_twin = match (out_twin, twinned) {
            (Some(twin), false) => {
                self.free(twin)?;
                None
            }
            (twin, _) => twin,
        };
        self.keep_twin(&out, out_twin)?;
        for c in [ca, cb, packed, stacked].into_iter().flatten() {
            self.free(c)?;
        }
        let out = out?;
        // An operand used with its padding off `K` as it was leaves that padding's
        // image in the output's; a thin read of `A` leaves whatever its L1 slots
        // held past the rows it read.
        let dirty = (off_k[0] && a.pad() != tensor::Pad::Zero)
            || (off_k[1] && b.pad() != tensor::Pad::Zero)
            || thin
            || packed_row;
        out.set_pad(match dirty {
            true => tensor::Pad::Undefined,
            false => need.produces(&[a, b]),
        });
        Ok(out)
    }

    /// A routed product: `a` (`[1, K]` or `[1, k block 32]`) against the blocks of `b` (a whole
    /// matrix of `block`-tile column or row blocks, `mode`) that `ids` names on the card, row
    /// `row`, its first `k` (`tensor::matmul_routed`, `tt_isa::dm::record::GATHER_INDEXED`;
    /// `docs/guide/mixture-of-experts.md`): a mixture-of-experts layer's `gate` or `up` (`[1, k block 32]`,
    /// block `r` from `b`'s block `ids[r]`) or its `down` (`[1, N]`, `a`'s block `r` against `b`'s
    /// block `ids[r]`), reading only the chosen blocks' weights. Each output tile's `K` chain is
    /// the plain product's over those blocks, ascending through FP32 partials, so it is the dense
    /// product's where the unchosen blocks add exact zeros. An index at or past `b`'s blocks stops
    /// the mover (`DOMAIN`) before it reads. `a`'s row is packed first (`tensor::pack_row`); each
    /// job reads the indices' tile into a slot kept out of the arena while it is planned.
    ///
    /// **Several rows** (`a` of `t` rows, `2..=tensor::ROUTED_ROWS_MAX`): row `i` of the `[t, N]`
    /// result is row `i` of `a` against the blocks of `ids`' row `row + i`, by the jobs the one-row
    /// product of that row makes, so bit for bit `t` one-row products; one op (and one op packing
    /// the rows, `tensor::pack_rows`) rather than `t` (`tensor::matmul_routed_rows`;
    /// `docs/guide/mixture-of-experts.md`).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_routed(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        ids: &DramTensor,
        rk: [usize; 2],
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let mut outs =
            self.matmul_routed_inner(a, &[b], ids, rk, block, mode, fidelity, out_elem)?;
        Ok(outs.pop().expect("one product's result"))
    }

    /// [`Session::matmul_routed`] of one `a` against several matrices `bs` of one shape and format
    /// (a mixture-of-experts layer's `gate` and `up`), as **one joined op**
    /// (`docs/guide/mixture-of-experts.md`): `a` packed once, each product's jobs its own
    /// (`tensor::matmul_routed_joined`), so each result is bit for bit the product alone; one
    /// result a matrix, in `bs`' order. The products are the op's ordered parts
    /// (`graph::OpDesc::parts`): none touches another's result, so they share one launch and one
    /// barrier, and one read of `a`'s packed row. Several rows as [`Session::matmul_routed`].
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_routed_many(
        &mut self,
        a: &DramTensor,
        bs: &[&DramTensor],
        ids: &DramTensor,
        rk: [usize; 2],
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
    ) -> Result<Vec<DramTensor>, TensorError> {
        self.matmul_routed_inner(a, bs, ids, rk, block, mode, fidelity, out_elem)
    }

    /// A grouped product (`tensor::matmul_grouped`): `a`'s tile rows are pages of tokens,
    /// page `p` multiplied by the block of `b` that row `p` of `pid` (I32 `[pages, 1]`) names on
    /// the card. `Columns`: a mixture-of-experts layer's `gate` or `up`, `[pages 32, block 32]`;
    /// `Rows`: its `down`, `[pages 32, N]`. Each page streams its expert's block once for its up
    /// to 32 tokens. Under the performance contract (ADR 0008); its padding is undefined.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_grouped(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        pid: &DramTensor,
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        self.matmul_grouped_skipping(a, b, pid, block, mode, fidelity, out_elem, None)
    }

    /// [`Session::matmul_grouped`] with the pages that name block `skip` or past it taken to hold
    /// no tokens (`docs/guide/mixture-of-experts.md`): they read nothing and their rows are
    /// undefined, but the last page's (the slot a pick not on the card reads).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_grouped_skipping(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        pid: &DramTensor,
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
        skip: Option<usize>,
    ) -> Result<DramTensor, TensorError> {
        let (tensor::Work { out: c, jobs, desc }, units, _) =
            self.grouped_work(a, b, pid, block, mode, fidelity, out_elem, skip, None)?;
        // Every page as run, padding tokens included: `[32, K] @ [K, N]` a page, `K` `A`'s columns
        // and `N` the result's in both modes.
        self.note_flops(
            2 * a.rows as u64 * a.cols as u64 * c.cols as u64,
            Some(fidelity),
        );
        match self.submit_jobs_on(jobs, desc, units, RESET_BUDGET) {
            Ok(()) => {
                c.set_pad(tensor::Pad::Undefined);
                Ok(c)
            }
            Err(e) => {
                if let Ok(d) = self.dram_state() {
                    d.alloc.free(&c.placement);
                }
                Err(e)
            }
        }
    }

    /// What [`Session::matmul_grouped_skipping`] would read and write, unit by unit, were the pages'
    /// ids `pid_values` (one a page, as the card finds them): its jobs built and not run, each
    /// indexed gather resolved by its page's id (`tensor::grouped_bytes`). The host's count of
    /// `docs/guide/mixture-of-experts.md`; a capture's own (`profile_mode::OpBytes`) reads
    /// every id as 0.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_grouped_bytes(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        pid: &DramTensor,
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        skip: Option<usize>,
        pid_values: &[u32],
    ) -> Result<Vec<crate::profile_mode::OpBytes>, TensorError> {
        let (work, units, slot) = self.grouped_work(
            a,
            b,
            pid,
            block,
            mode,
            fidelity,
            tensor::Elem::F32,
            skip,
            None,
        )?;
        let bytes = tensor::grouped_bytes(&work.jobs, units, pid_values, slot);
        self.dram_state()?.alloc.free(&work.out.placement);
        Ok(bytes)
    }

    /// [`Session::matmul_grouped_skipping`] of an FP32 result written as its **rows laid dense**
    /// (`tensor::matmul_grouped`'s `dense`; `docs/guide/storage-formats.md`): the slots
    /// [`Session::select_dense`] picks rows from with no copy, each pick one read of its datums
    /// where the tiles' face rows took two 64-byte reads a tile column. The same reads and the same
    /// datums as the tiled product, so a row picked from it is bit for bit the row picked from
    /// that ([`Session::select_rows`]); only the pack and the writes differ, as
    /// [`Session::rows_write`] says (face rows also narrow the runs: the same datums). `K` must
    /// stay whole in `Dst` (refused otherwise).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_grouped_dense(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        pid: &DramTensor,
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        skip: Option<usize>,
    ) -> Result<crate::index::DenseRows, TensorError> {
        let how = self.rows_write();
        let (tensor::Work { out: c, jobs, desc }, units, _) = self.grouped_work(
            a,
            b,
            pid,
            block,
            mode,
            fidelity,
            tensor::Elem::F32,
            skip,
            Some(how),
        )?;
        let (rows, cols) = match mode {
            tensor::Routed::Columns => (a.rows, block * 32),
            tensor::Routed::Rows => (a.rows, b.cols),
        };
        self.note_flops(
            2 * a.rows as u64 * a.cols as u64 * cols as u64,
            Some(fidelity),
        );
        if let Err(e) = self.submit_jobs_on(jobs, desc, units, RESET_BUDGET) {
            if let Ok(d) = self.dram_state() {
                d.alloc.free(&c.placement);
            }
            return Err(e);
        }
        c.set_pad(tensor::Pad::Undefined);
        // Whole tile columns: a row has no datums past `cols` for a select's padding to take.
        crate::index::DenseRows::new(c, rows, cols, tensor::Pad::Zero)
    }

    /// Fused L1-resident grouped MoE expert-page stage (Slice 1): gathers each page's 32 token
    /// rows from `x` via `dense_rows(x)` + `SELECT_ROWS_DENSE` + `op::TILIZE` directly into L1,
    /// runs `gate`, `up`, `silu(g) * u * wp` (F32 or BF16 `h_page`), and `down` wholly in L1
    /// with zero GDDR round-trips for `xp`, `g`, `u`, `h`, writing dense output rows consumed
    /// unchanged by [`Session::combine_dense`].
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_fused(
        &mut self,
        x: &DramTensor,
        page_rows: &DramTensor,
        wp: &DramTensor,
        gate: &DramTensor,
        up: &DramTensor,
        down: &DramTensor,
        pid: &DramTensor,
        block: usize,
        fidelity: Fidelity,
        h_elem: tensor::Elem,
        skip: Option<usize>,
    ) -> Result<crate::index::DenseRows, TensorError> {
        if x.cols % 32 != 0 && x.pad() != tensor::Pad::Zero {
            return Err(TensorError::Shape(format!(
                "moe_grouped_fused: ragged x cols {} require Pad::Zero, got {:?}",
                x.cols,
                x.pad()
            )));
        }
        let dense_x = self.dense_rows(x)?;
        let res = self.moe_grouped_fused_from_dense(
            &dense_x, page_rows, wp, gate, up, down, pid, block, fidelity, h_elem, skip,
        );
        let _ = self.free(dense_x.into_slots());
        res
    }

    /// [`Session::moe_grouped_fused`] reading `x` from an already-built [`crate::index::DenseRows`].
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_fused_from_dense(
        &mut self,
        dense_x: &crate::index::DenseRows,
        page_rows: &DramTensor,
        wp: &DramTensor,
        gate: &DramTensor,
        up: &DramTensor,
        down: &DramTensor,
        pid: &DramTensor,
        block: usize,
        fidelity: Fidelity,
        h_elem: tensor::Elem,
        skip: Option<usize>,
    ) -> Result<crate::index::DenseRows, TensorError> {
        let h_out = match h_elem {
            tensor::Elem::F32 => crate::matmul::Out::Fp32,
            tensor::Elem::BF16 => tensor::bf16_result(),
            other => {
                return Err(TensorError::Elem {
                    op: "moe_grouped_fused h_elem".into(),
                    got: other,
                    wants: tensor::Elem::F32,
                })
            }
        };
        let route_gu = SrcRoute::edges(tt_isa::format::TileFormat::FP32, gate.format())
            .ok_or_else(|| {
                TensorError::Shape(format!(
                    "moe_grouped_fused gate format {:?}: no gather reads it",
                    gate.format()
                ))
            })?;
        let down_a_fmt = match h_out {
            crate::matmul::Out::Bf16 | crate::matmul::Out::Bf16Unrounded => {
                tt_isa::format::TileFormat::BF16
            }
            crate::matmul::Out::Fp32 | crate::matmul::Out::Bf16AsFp32 => {
                tt_isa::format::TileFormat::FP32
            }
        };
        let route_down = SrcRoute::edges(down_a_fmt, down.format()).ok_or_else(|| {
            TensorError::Shape(format!(
                "moe_grouped_fused down formats ({down_a_fmt:?}, {:?}): no gather reads them",
                down.format()
            ))
        })?;
        let fidelity_gu = match fidelity {
            Fidelity::HiFi4 if self.derived_fidelity => route_gu.full_precision(),
            other => other,
        };
        let fidelity_down = match fidelity {
            Fidelity::HiFi4 if self.derived_fidelity => route_down.full_precision(),
            other => other,
        };
        let units = self.units.len().max(1);
        let how = self.rows_write();
        let tensor::Work { out: c, jobs, desc } = self.dram_state().and_then(|d| {
            crate::moe_fused::moe_grouped_fused(
                &mut d.alloc,
                dense_x.slots(),
                dense_x.rows,
                page_rows,
                wp,
                gate,
                up,
                down,
                pid,
                block,
                route_gu,
                route_down,
                fidelity_gu,
                fidelity_down,
                h_out,
                units,
                skip,
                how,
            )
        })?;
        let pages = page_rows.cols / 32;
        let rows = pages * 32;
        let cols = down.cols;
        self.note_flops(
            2 * rows as u64 * (2 * dense_x.cols as u64 * (block * 32) as u64),
            Some(fidelity_gu),
        );
        self.note_flops(
            2 * rows as u64 * (block * 32) as u64 * cols as u64,
            Some(fidelity_down),
        );
        if let Err(e) = self.submit_jobs_on(jobs, desc, units.min(pages), RESET_BUDGET) {
            if let Ok(d) = self.dram_state() {
                d.alloc.free(&c.placement);
            }
            return Err(e);
        }
        c.set_pad(tensor::Pad::Undefined);
        crate::index::DenseRows::new(c, rows, cols, tensor::Pad::Zero)
    }

    /// Fused L1-resident hyper-connection write + grouped RMSNorm (`Slice 2`): computes
    /// `x_next = x + w_s * y` and `xn = rms_norm_grouped(x_next, scale, H, eps)` keeping `x_next`
    /// wholly in L1 between the two phases (zero GDDR read-back of `x_next`).
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_write_norm(
        &mut self,
        x: &DramTensor,
        y: &DramTensor,
        w: &DramTensor,
        scale: &DramTensor,
        streams: usize,
        eps: f32,
    ) -> Result<(DramTensor, DramTensor), TensorError> {
        let units = self.units.len().max(1);
        let work = self.dram_state().and_then(|d| {
            crate::hyper_fused::hyper_write_norm(&mut d.alloc, x, y, w, scale, streams, eps, units)
        })?;
        let (x_next, xn) = self.submit_norm(work)?;
        Ok((x_next.expect("a write's streams"), xn))
    }

    /// Queue a streamed norm ([`crate::hyper_fused::NormWork`]) and its tail, if any.
    fn submit_norm(
        &mut self,
        work: crate::hyper_fused::NormWork,
    ) -> Result<(Option<DramTensor>, DramTensor), TensorError> {
        let crate::hyper_fused::NormWork {
            x_next,
            xn,
            jobs,
            desc,
            tail,
        } = work;
        let active = jobs.len();
        let mut queued = self.submit_jobs_on(jobs, desc, active, RESET_BUDGET);
        if let Some(tail) = tail {
            if queued.is_ok() {
                let active = tail.jobs.len();
                crate::l1::note_planned(tail.planned);
                queued = self.submit_jobs_on(tail.jobs, tail.desc, active, RESET_BUDGET);
            }
            queued = queued.and(self.free(tail.stats));
        }
        if let Err(e) = queued {
            if let Ok(d) = self.dram_state() {
                for t in x_next.iter().chain([&xn]) {
                    d.alloc.free(&t.placement);
                }
            }
            return Err(e);
        }
        for t in x_next.iter().chain([&xn]) {
            t.set_pad(tensor::Pad::Undefined);
        }
        Ok((x_next, xn))
    }

    /// Fused L1-resident hyper-connection read mix (`Slice 2`): computes
    /// `mean_s(sigmoid(m_low @ w_up_s) * xn_s)` keeping `W_up` for all `S` streams, `m_low`,
    /// `logits`, and the running sum wholly in L1.
    pub fn hyper_read_mix(
        &mut self,
        m_low: &DramTensor,
        w_up: &DramTensor,
        xn: &DramTensor,
        streams: usize,
        fidelity: Fidelity,
    ) -> Result<DramTensor, TensorError> {
        let route =
            SrcRoute::edges(tt_isa::format::TileFormat::FP32, w_up.format()).ok_or_else(|| {
                TensorError::Shape(format!(
                    "hyper_read_mix w_up format {:?}: no gather reads it",
                    w_up.format()
                ))
            })?;
        let fidelity = match fidelity {
            Fidelity::HiFi4 if self.derived_fidelity => route.full_precision(),
            other => other,
        };
        let units = self.units.len().max(1);
        let crate::hyper_fused::ReadMixWork { out, jobs, desc } =
            self.dram_state().and_then(|d| {
                crate::hyper_fused::hyper_read_mix(
                    &mut d.alloc,
                    m_low,
                    w_up,
                    xn,
                    streams,
                    route,
                    fidelity,
                    units,
                )
            })?;
        let active = jobs.len();
        let rows = m_low.rows;
        let h_cols = xn.cols / streams.max(1);
        self.note_flops(
            2 * rows as u64 * m_low.cols as u64 * xn.cols as u64,
            Some(fidelity),
        );
        if let Err(e) = self.submit_jobs_on(jobs, desc, active, RESET_BUDGET) {
            if let Ok(d) = self.dram_state() {
                d.alloc.free(&out.placement);
            }
            return Err(e);
        }
        let _ = h_cols;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// A grouped product's work, its units and the indices' slot, not submitted: its result tiles,
    /// or with `dense` its rows laid dense, written as that says.
    #[allow(clippy::too_many_arguments)]
    fn grouped_work(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        pid: &DramTensor,
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
        skip: Option<usize>,
        dense: Option<tensor::RowsWrite>,
    ) -> Result<(tensor::Work, usize, u64), TensorError> {
        let out = match out_elem {
            tensor::Elem::F32 => crate::matmul::Out::Fp32,
            tensor::Elem::BF16 => tensor::bf16_result(),
            other => {
                return Err(TensorError::Elem {
                    op: "a grouped matmul's result".into(),
                    got: other,
                    wants: tensor::Elem::F32,
                })
            }
        };
        let route = SrcRoute::edges(a.format(), b.format()).ok_or_else(|| {
            TensorError::Shape(format!(
                "a grouped product of {:?} and {:?} operands: no gather reads them",
                a.format(),
                b.format()
            ))
        })?;
        let fidelity = match fidelity {
            Fidelity::HiFi4 if self.derived_fidelity => route.full_precision(),
            other => other,
        };
        let units = self.units.len().max(1);
        // The indices' slot, as a routed product's: the arena's last tile slot.
        let end = crate::l1::arena().end;
        let slot = (end - tt_isa::dm::TILE_SLOT) & !(tt_isa::dram::ALIGN - 1);
        let arena_was = crate::l1::set_arena_end(slot);
        let ring_was = (crate::l1::ring_end() > slot).then(|| crate::l1::set_ring_end(Some(slot)));
        let work = self.dram_state().and_then(|d| {
            tensor::matmul_grouped(
                &mut d.alloc,
                a,
                b,
                pid,
                block,
                mode,
                route,
                fidelity,
                units,
                slot,
                out,
                skip,
                dense,
            )
        });
        crate::l1::set_arena_end(arena_was);
        if let Some(was) = ring_was {
            crate::l1::set_ring_end(was);
        }
        let planned = crate::l1::take_planned();
        crate::l1::note_planned(crate::l1::Planned {
            top: planned.top.max(end),
            need: planned.need + tt_isa::dm::TILE_SLOT,
        });
        Ok((work?, units, slot))
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_routed_inner(
        &mut self,
        a: &DramTensor,
        bs: &[&DramTensor],
        ids: &DramTensor,
        [row, k]: [usize; 2],
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
    ) -> Result<Vec<DramTensor>, TensorError> {
        let b = *bs
            .first()
            .ok_or_else(|| TensorError::Shape("a routed op of no products".into()))?;
        let out = match out_elem {
            tensor::Elem::F32 => crate::matmul::Out::Fp32,
            tensor::Elem::BF16 => tensor::bf16_result(),
            other => {
                return Err(TensorError::Elem {
                    op: "a routed matmul's result".into(),
                    got: other,
                    wants: tensor::Elem::F32,
                })
            }
        };
        let route = SrcRoute::edges(a.format(), b.format()).ok_or_else(|| {
            TensorError::Shape(format!(
                "a routed product of {:?} and {:?} operands: no gather reads them",
                a.format(),
                b.format()
            ))
        })?;
        let fidelity = match fidelity {
            Fidelity::HiFi4 if self.derived_fidelity => route.full_precision(),
            other => other,
        };
        if !matches!(
            route.packed_a(),
            None | Some(tt_isa::format::TileFormat::BF16)
        ) {
            return Err(TensorError::Shape(format!(
                "a routed product's `A` is packed as a row: FP32 or BF16, not {:?}",
                a.format()
            )));
        }
        let (kt, nt) = match mode {
            tensor::Routed::Columns => (a.cols.div_ceil(32), k * block),
            tensor::Routed::Rows => (k * block, b.cols.div_ceil(32)),
        };
        let units = self
            .spread_for_product(nt * kt)
            .min(if route.packed_b().is_some() {
                self.thin_stream_count_bf16
            } else {
                self.thin_stream_count
            });
        let units = units.max(1);
        // One row packed as it always was -- or its packed twin read, where the element-wise op
        // that made it wrote one ([`Session::set_packed_twins`]; an alias, which frees nothing);
        // several rows each packed in one op.
        let twin = match a.rows == 1 && tensor::column_blocks() {
            true => self
                .packed_twin(a)
                .filter(|t| t.elem == a.elem)
                .map(DramTensor::alias),
            false => None,
        };
        let packed = match twin {
            Some(twin) => twin,
            None => self
                .dram_state()
                .and_then(|d| match a.rows {
                    1 => tensor::pack_row(&mut d.alloc, a, units),
                    _ => tensor::pack_rows(&mut d.alloc, a, units),
                })
                .and_then(|work| self.execute_on(work, units, RESET_BUDGET))?,
        };
        // The indices' slot: the arena's last tile slot, out of every layout the jobs plan.
        let end = crate::l1::arena().end;
        let slot = (end - tt_isa::dm::TILE_SLOT) & !(tt_isa::dram::ALIGN - 1);
        let arena_was = crate::l1::set_arena_end(slot);
        let ring_was = (crate::l1::ring_end() > slot).then(|| crate::l1::set_ring_end(Some(slot)));
        let work = self.dram_state().and_then(|d| match (bs.len(), a.rows) {
            // One product of one row as it always was.
            (1, 1) => tensor::matmul_routed(
                &mut d.alloc,
                a,
                &packed,
                b,
                ids,
                [row, k],
                block,
                mode,
                route,
                fidelity,
                units,
                slot,
                out,
            )
            .map(tensor::JoinedWork::of),
            (1, _) => tensor::matmul_routed_rows(
                &mut d.alloc,
                a,
                &packed,
                b,
                ids,
                [row, k],
                block,
                mode,
                route,
                fidelity,
                units,
                slot,
                out,
            )
            .map(tensor::JoinedWork::of),
            _ => tensor::matmul_routed_joined(
                &mut d.alloc,
                a,
                &packed,
                bs,
                ids,
                [row, k],
                block,
                mode,
                route,
                fidelity,
                units,
                slot,
                out,
            ),
        });
        crate::l1::set_arena_end(arena_was);
        if let Some(was) = ring_was {
            crate::l1::set_ring_end(was);
        }
        // What the jobs' layouts planned (in the arena less the slot), and the slot above them: it
        // reaches the arena's end, and needs one slot more than the layouts (it is placed from the
        // arena's end, so an arena ending lower moves it with them).
        let planned = crate::l1::take_planned();
        crate::l1::note_planned(crate::l1::Planned {
            top: planned.top.max(end),
            need: planned.need + tt_isa::dm::TILE_SLOT,
        });
        let result = work.and_then(|work| {
            let tensor::JoinedWork { outs, jobs, desc } = work;
            match self.submit_jobs_on(jobs, desc, units, RESET_BUDGET) {
                Ok(()) => Ok(outs),
                Err(e) => {
                    if let Ok(d) = self.dram_state() {
                        for c in &outs {
                            d.alloc.free(&c.placement);
                        }
                    }
                    Err(e)
                }
            }
        });
        self.free(packed)?;
        let outs = result?;
        for c in &outs {
            c.set_pad(tensor::Pad::Undefined);
        }
        Ok(outs)
    }

    /// `op(A_i) @ op(B_i)` for each pair of blocks in `items`, every product
    /// `[m, k] @ [k, n]`, into one `[items.len() m, n]` tensor in GDDR
    /// ([`tensor::matmul_dram_batched`]): a batched matmul whose operands are
    /// resident tensors or blocks of them, each product [`Session::matmul_dram`]'s
    /// bit for bit.
    ///
    /// A block is read where it lies when it starts on a tile and ends on one
    /// or at its tensor's edge ([`tensor::block_fits`]). An operand with a block
    /// that does not, but whose blocks are each whole rows of it (attention's
    /// heads stacked in a `[heads s, d]` buffer, `s` not whole tiles), is first
    /// gathered by rows into a block per whole tile rows with zero tail rows --
    /// one row gather, not a copy a block. When `m` is not whole tiles each
    /// product's output starts on a tile row of its own, and one row gather
    /// stacks the products' rows.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_batched(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        items: &[(tensor::Block, tensor::Block)],
        mkn: [usize; 3],
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        self.matmul_dram_batched_with(
            a,
            b,
            items,
            mkn,
            route,
            fidelity,
            budget,
            BatchedLayout::STACKED,
        )
    }

    /// Attention for a few query rows a key/value head, as one op on a unit a head
    /// ([`crate::attention::attention_rows`]): bit for bit the batched `Q K^T`, scale and
    /// mask, softmax and `P V` burn-tt composes, with no tensor between them. The result is
    /// `place.out`, each head's rows where `place` puts them: the `[1, items.len() m dv]` row of
    /// the heads' rows in order ([`crate::attention::Placement::stacked`]), or a batch's context
    /// with each sequence on its own row. A one-row result has its packed twin where twins are
    /// made ([`Session::set_packed_twins`]). The projection after attention reads it with no
    /// repack and no packing op. Its padding is undefined.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_rows(
        &mut self,
        q: &DramTensor,
        k: &DramTensor,
        v: &DramTensor,
        mask: &DramTensor,
        items: &[crate::attention::Item],
        place: crate::attention::Placement,
        dims: [usize; 4],
        scale: f32,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        self.attention_rows_with(
            q, k, v, mask, items, place, dims, scale, route, fidelity, budget, None,
        )
    }

    /// [`Session::attention_rows`] with an additive bias and sink logits a query row
    /// (`attention::Softmax::BiasSink`, `sinks`: one head a job, the query rows stacked), or
    /// without (`None`, the same op).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_rows_with(
        &mut self,
        q: &DramTensor,
        k: &DramTensor,
        v: &DramTensor,
        mask: &DramTensor,
        items: &[crate::attention::Item],
        place: crate::attention::Placement,
        dims: [usize; 4],
        scale: f32,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        sinks: Option<crate::attention::Sinks<'_>>,
    ) -> Result<DramTensor, TensorError> {
        let [m, d, l, dv] = dims;
        // A head's two products, `q k^T` and `p v`: `2 m l (d + dv)`, noted as the op is queued.
        let flops = 2 * (items.len() * m * l * (d + dv)) as u64;
        let work = items.len() * (d / 32 + dv / 32) * l.div_ceil(32);
        // A unit a head at most: past as many heads as units, a unit's heads are one job
        // (`attention::items_per_job`), so its blocks run once for them all.
        // A bias and sinks run each head's positions whole (`attention::attention_rows`).
        let runs = if sinks.is_some() {
            1
        } else {
            crate::attention::probe_runs(l)
        };
        let heads = items.len() * runs;
        let units = self.spread_for(work).min(heads).max(1);
        let unpack_b = self.unpack_transposed_b;
        let twin = match place.out {
            [1, cols] => self.new_twin(1, cols, tensor::Elem::F32)?,
            _ => None,
        };
        let work = self.dram_state().and_then(|s| {
            crate::attention::attention_rows(
                &mut s.alloc,
                q,
                k,
                v,
                mask,
                items,
                place,
                dims,
                scale,
                route,
                fidelity,
                unpack_b,
                twin.as_ref(),
                units,
                sinks,
            )
        });
        let out = match work {
            Ok(work) => {
                // The units its jobs were built for: each unit's first job reads the mask.
                let units = crate::attention::job_units(units, work.jobs.len());
                self.note_flops(flops, Some(fidelity));
                self.execute_on(work, units, budget)
            }
            Err(e) => Err(e),
        };
        self.keep_twin(&out, twin)?;
        let out = out?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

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
        match self.execute_on(work, units, budget) {
            Ok(out) => {
                out.set_pad(tensor::Pad::Undefined);
                if let Some(t) = &fresh {
                    t.set_pad(tensor::Pad::Undefined);
                }
                Ok((out, fresh))
            }
            Err(e) => {
                if let (Some(t), Ok(s)) = (&fresh, self.dram_state()) {
                    s.alloc.free(&t.placement);
                }
                Err(e)
            }
        }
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
        match self.execute_on(work, units, budget) {
            Ok(out) => {
                out.set_pad(tensor::Pad::Undefined);
                if let Some(t) = &fresh {
                    t.set_pad(tensor::Pad::Undefined);
                }
                Ok((out, fresh))
            }
            Err(e) => {
                if let (Some(t), Ok(s)) = (&fresh, self.dram_state()) {
                    s.alloc.free(&t.placement);
                }
                Err(e)
            }
        }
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
                copies.push(self.meet(t, tensor::PadNeed::Zero)?);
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
        match self.execute_on(work, units, budget) {
            Ok(out) => {
                out.set_pad(tensor::Pad::Undefined);
                if let Some(t) = &fresh {
                    t.set_pad(tensor::Pad::Undefined);
                }
                Ok((out, fresh))
            }
            Err(e) => {
                if let (Some(t), Ok(s)) = (&fresh, self.dram_state()) {
                    s.alloc.free(&t.placement);
                }
                Err(e)
            }
        }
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
        let done = match first {
            Ok(()) => {
                crate::l1::note_planned(recurrence_planned);
                self.execute_on(recurrence, units, budget)
            }
            Err(e) => {
                if let Ok(s) = self.dram_state() {
                    s.alloc.free(&recurrence.out.placement);
                }
                Err(e)
            }
        };
        let freed = self.free(between);
        match done.and_then(|out| freed.map(|()| out)) {
            Ok(out) => {
                for t in [Some(&out), fresh.as_ref()].into_iter().flatten() {
                    t.set_pad(tensor::Pad::Undefined);
                }
                Ok((out, fresh))
            }
            Err(e) => {
                if let (Some(t), Ok(s)) = (&fresh, self.dram_state()) {
                    s.alloc.free(&t.placement);
                }
                Err(e)
            }
        }
    }

    /// A flash-style attention's block part (`attention::attention_partials`): each item a key/value
    /// head's query rows against one block of keys, its `o_b`, `m_b` and `l_b` written as
    /// `attention::PARTIALS_EXTRA` documents, the blocks spread over the grid.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_partials(
        &mut self,
        q: &DramTensor,
        k: &DramTensor,
        v: &DramTensor,
        mask: &DramTensor,
        bias: &DramTensor,
        items: &[crate::attention::BlockItem],
        index: Option<(&DramTensor, usize)>,
        dims: [usize; 4],
        layout: [usize; 2],
        rows: usize,
        scale: f32,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        if !self.unpack_transposed_b {
            return Err(TensorError::Shape(
                "attention partials read their keys transposed by the unpacker, which is off"
                    .into(),
            ));
        }
        let [_, d, lb, dv] = dims;
        let work = items.len() * (d / 32 + dv / 32) * lb.div_ceil(32);
        let units = self.spread_for(work).min(items.len()).max(1);
        let work = self.dram_state().and_then(|s| {
            crate::attention::attention_partials(
                &mut s.alloc,
                q,
                k,
                v,
                mask,
                bias,
                items,
                index,
                dims,
                layout,
                rows,
                scale,
                fidelity,
                units,
            )
        });
        let out = self.execute_on(work?, units, budget)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Attention of rows that each chose their keys ([`crate::chosen_attention::attention_chosen`]).
    pub fn attention_chosen(
        &mut self,
        of: crate::chosen_attention::Operands<'_>,
        shape: &crate::chosen_attention::Shape,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(of.ids.rows).min(of.ids.rows).max(1);
        let work = self.dram_state().and_then(|s| {
            crate::chosen_attention::attention_chosen(&mut s.alloc, of, shape, fidelity, units)
        })?;
        let out = self.execute_on(work, units, budget)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Positions' keys or values written into a cache laid by block, in place
    /// ([`crate::block_cache::write_blocks`]).
    pub fn write_blocks(
        &mut self,
        cache: &DramTensor,
        positions: &DramTensor,
        values: &DramTensor,
        heads: &[[usize; 2]],
        d: usize,
    ) -> Result<(), TensorError> {
        self.drop_twin(cache)?;
        let jobs = crate::block_cache::write_blocks(cache, positions, values, heads, d)?;
        let units = self.spread_for(jobs.len()).clamp(1, jobs.len());
        // In place, but the cache's slots are only written, never read.
        let desc = crate::graph::OpDesc::new("write_blocks", [positions, values], [cache]);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)
    }

    /// Chosen blocks of a cache laid by block, as rows ([`crate::block_cache::take_blocks`]).
    pub fn take_blocks(
        &mut self,
        cache: &DramTensor,
        ids: &DramTensor,
        d: usize,
    ) -> Result<DramTensor, TensorError> {
        let units = self.spread_for((cache.grid()[1] * ids.cols * 32 / d.max(1)).max(1));
        let work = self
            .dram_state()
            .and_then(|s| crate::block_cache::take_blocks(&mut s.alloc, cache, ids, d, units))?;
        let units = units.min(work.jobs.len()).max(1);
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// A flash-style attention's whole rows as one op (`attention::attention_online`): each chain's
    /// heads against its blocks in order on one unit, the running state in L1, `O / L` written.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_online(
        &mut self,
        q: &DramTensor,
        k: &DramTensor,
        v: &DramTensor,
        mask: &DramTensor,
        chains: &[crate::attention::OnlineChain],
        dims: [usize; 3],
        rows: usize,
        scale: f32,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        if !self.unpack_transposed_b {
            return Err(TensorError::Shape(
                "an online attention reads its keys transposed by the unpacker, which is off"
                    .into(),
            ));
        }
        let [d, lb, dv] = dims;
        let blocks: usize = chains.iter().map(|c| c.blocks.len() * c.q.len()).sum();
        let work = blocks * (d / 32 + dv / 32) * lb.div_ceil(32);
        let units = self.spread_for(work).min(chains.len()).max(1);
        // The balance: the chains past the units' last whole round would give some units one
        // chain more than the rest, and the op is as long as its busiest unit. Each is cut into as
        // many pieces of its blocks as the units leave for it, the pieces dealt after the whole
        // chains (one a unit), and a second op merges each chain's pieces (card 0, Qwen4 four
        // layers, 1,024-row chunks: -30.7 ms an 8k prefill, attn-ab 2026-12-22). Performance
        // contract only: the online attention is refused under the reference contract.
        let (chains, merges) = match chains.len() % units {
            extra if extra > 0 && chains.len() > units => {
                let whole = chains.len() - extra;
                let mut cut: Vec<crate::attention::OnlineChain> = chains[..whole].to_vec();
                let mut merges = Vec::new();
                let mut piece = 0;
                for c in &chains[whole..] {
                    let n = (units / extra).min(c.blocks.len());
                    if n < 2 {
                        cut.push(c.clone());
                        continue;
                    }
                    let mut pieces = Vec::with_capacity(n);
                    let (each, more) = (c.blocks.len() / n, c.blocks.len() % n);
                    let mut at = 0;
                    for p in 0..n {
                        let len = each + usize::from(p < more);
                        cut.push(crate::attention::OnlineChain {
                            blocks: c.blocks[at..at + len].to_vec(),
                            partial: Some(piece),
                            ..c.clone()
                        });
                        pieces.push(piece);
                        (at, piece) = (at + len, piece + 1);
                    }
                    merges.push(crate::attention::OnlineMerge {
                        pieces,
                        o: c.o.clone(),
                    });
                }
                (std::borrow::Cow::Owned(cut), merges)
            }
            _ => (std::borrow::Cow::Borrowed(chains), Vec::new()),
        };
        let g = chains.first().map_or(0, |c| c.q.len());
        let pieces = merges.iter().map(|m| m.pieces.len()).sum::<usize>();
        let partials = match pieces {
            0 => None,
            n => Some(tensor::DramTensor::alloc(
                &mut self.dram_state()?.alloc,
                n * g * 32,
                crate::attention::online_partial_cols(dv),
            )?),
        };
        let result = (|| {
            let work = self.dram_state().and_then(|s| {
                crate::attention::attention_online(
                    &mut s.alloc,
                    q,
                    k,
                    v,
                    mask,
                    &chains,
                    partials.as_ref(),
                    dims,
                    rows,
                    scale,
                    fidelity,
                    units,
                )
            });
            let out = self.execute_on(work?, units, budget)?;
            if let Some(p) = &partials {
                let merge_units = merges.len().min(units).max(1);
                let merged = crate::attention::attention_online_merge(
                    p,
                    &out,
                    &merges,
                    g,
                    k.elem,
                    dims,
                    scale,
                    fidelity,
                    merge_units,
                )
                .and_then(|(jobs, desc)| self.submit_jobs_on(jobs, desc, merge_units, budget));
                if let Err(e) = merged {
                    self.free(out)?;
                    return Err(e);
                }
            }
            Ok(out)
        })();
        if let Some(p) = partials {
            self.free(p)?;
        }
        let out = result?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Attention whose scores are bounded (`attention_bounded::attention_bounded`): `chains`, each
    /// whole, dealt over the units; where the units are at least twice the chains, each chain's
    /// blocks cut into as many pieces as that leaves units for
    /// (`attention_bounded::cut`) and the pieces added up by a second op.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_bounded(
        &mut self,
        q: &DramTensor,
        segments: &[crate::attention_bounded::Segment<'_>],
        chains: &[crate::attention_bounded::Chain],
        dims: [usize; 3],
        out_dims: [usize; 2],
        scale: f32,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        use crate::attention_bounded as bounded;
        let [d, lb, dv] = dims;
        let g = chains.first().map_or(0, |c| c.q.len());
        let blocks: usize = chains.iter().map(|c| c.blocks.len() * g).sum();
        let units = self.spread_for(blocks * (d / 32 + dv / 32) * lb.div_ceil(32));
        // Before the chains are cut: a piece is no item of its own.
        let on = bounded::exp_on(chains.len() * g, units);
        // As many pieces a chain for every chain: the merge takes them together.
        let shortest = chains.iter().map(|c| c.blocks.len()).min().unwrap_or(0);
        let pieces = (units / chains.len().max(1)).min(shortest);
        let mut cut = Vec::new();
        let mut merges = Vec::new();
        if pieces > 1 {
            for (n, c) in chains.iter().enumerate() {
                let first = n * pieces;
                for (p, run) in bounded::cut(c.blocks.len(), pieces).into_iter().enumerate() {
                    cut.push(bounded::Chain {
                        blocks: c.blocks[run].to_vec(),
                        partial: Some(first + p),
                        ..c.clone()
                    });
                }
                merges.push(bounded::Merge {
                    pieces: (first..first + pieces).collect(),
                    o: c.o.clone(),
                });
            }
        }
        let beside = pieces > bounded::MERGED_IN_TURN;
        let pipelined = self.pipeline;
        let tiles = self.reuse_tiles(units);
        let chains = if pieces > 1 { &cut } else { chains };
        let units = units.min(chains.len()).max(1);
        let partials = match merges.len() {
            0 => None,
            n => {
                let dims = match beside {
                    true => [n * g * bounded::partial_cols(dv), pieces * 32],
                    false => [cut.len() * g * 32, bounded::partial_cols(dv)],
                };
                let alloc = &mut self.dram_state()?.alloc;
                Some(tensor::DramTensor::alloc(alloc, dims[0], dims[1])?)
            }
        };
        let kv = segments.first().map_or(tensor::Elem::F32, |s| s.k.elem);
        let result = (|| {
            let [columns, ones] = self.attention_constants(kv)?;
            let fixed = bounded::Fixed {
                columns: &columns,
                ones: &ones,
            };
            let work = self.dram_state().and_then(|s| {
                bounded::attention_bounded(
                    &mut s.alloc,
                    q,
                    segments,
                    chains,
                    fixed,
                    partials.as_ref().map(|t| match beside {
                        true => bounded::Partials::Beside(t, pieces),
                        false => bounded::Partials::Rows(t),
                    }),
                    dims,
                    out_dims,
                    scale,
                    fidelity,
                    units,
                    pipelined,
                    &tiles,
                    on,
                )
            });
            let out = self.execute_on(work?, units, budget)?;
            if let Some(p) = partials.as_ref().filter(|_| beside) {
                if let Err(e) = self.merge_beside(p, &out, &merges, dv, budget) {
                    self.free(out)?;
                    return Err(e);
                }
            } else if let Some(p) = &partials {
                let units = self
                    .spread_for(merges.len() * g * pieces * (dv / 32 + 1))
                    .min(merges.len() * g)
                    .max(1);
                let merged = bounded::attention_bounded_merge(p, &out, &merges, dv, units)
                    .and_then(|(jobs, desc)| self.submit_jobs_on(jobs, desc, units, budget));
                if let Err(e) = merged {
                    self.free(out)?;
                    return Err(e);
                }
            }
            Ok(out)
        })();
        if let Some(p) = partials {
            self.free(p)?;
        }
        let out = result?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// The constant tiles bounded attention reads over keys and values of `kv`
    /// (`attention_bounded::Fixed`): uploaded once and kept as long as GDDR is, nothing writing them; from
    /// inside a capture outside it ([`Session::paused`]), as no replay need make them.
    fn attention_constants(&mut self, kv: tensor::Elem) -> Result<[DramTensor; 2], TensorError> {
        let kept = &self.dram_state()?.attention_constants;
        if let Some((_, made)) = kept.iter().find(|(e, _)| *e == kv) {
            return Ok(made.clone());
        }
        let made = self.paused(|s| -> Result<_, TensorError> {
            let (values, [rows, cols]) = crate::attention_bounded::fixed_columns();
            let columns = s.upload(&values, rows, cols)?;
            let ones = match kv {
                tensor::Elem::BF16 => DramTensor::from_bf16(
                    s.upload_bf16(&[0x3f80; 1024], 32, 32)?,
                    tensor::Pad::Zero,
                ),
                _ => s.upload(&[1.0; 1024], 32, 32)?,
            };
            Ok([columns, ones])
        })??;
        self.dram_state()?
            .attention_constants
            .push((kv, made.clone()));
        Ok(made)
    }

    /// The merge of a bounded attention's pieces laid side by side: each tile row of `partials`
    /// summed over its tiles ([`tensor::reduce_split_partials`], in levels of
    /// [`ROW_CHUNK`](crate::sfpu::reduce::ROW_CHUNK)), then each item's quotient into `out`.
    fn merge_beside(
        &mut self,
        partials: &DramTensor,
        out: &DramTensor,
        merges: &[crate::attention_bounded::Merge],
        dv: usize,
        budget: u64,
    ) -> Result<(), TensorError> {
        let mut level = None;
        while level.as_ref().unwrap_or(partials).grid()[1] > 1 {
            let read = tiles_of(level.as_ref().unwrap_or(partials));
            let next = tensor::reduce_split_partials(
                &mut self.dram_state()?.alloc,
                level.as_ref().unwrap_or(partials),
                crate::sfpu::reduce::ReduceOp::Sum,
            )
            .and_then(|work| {
                let units = self.spread_for(read).clamp(1, work.jobs.len());
                self.execute_on(work, units, budget)
            });
            if let Some(l) = level.take() {
                self.free(l)?;
            }
            let next = next?;
            next.set_pad(tensor::Pad::Undefined);
            level = Some(next);
        }
        let sums = level.as_ref().unwrap_or(partials);
        let items: usize = merges.iter().map(|m| m.o.len()).sum();
        // A unit a tile where there are as many: a step's four rows of quotients on a unit each took
        // 32 us, reads and all (card 0, `1798056599`).
        let units = self
            .spread_for(usize::MAX)
            .clamp(1, (items * (dv / 32)).max(1));
        let divided =
            crate::attention_bounded::attention_bounded_divide(sums, out, merges, dv, units)
                .and_then(|(jobs, desc)| self.submit_jobs_on(jobs, desc, units, budget));
        if let Some(l) = level {
            self.free(l)?;
        }
        divided.map(|_| ())
    }

    /// [`Session::attention_rows`] written into `into` (a tensor the caller holds, of
    /// `place.out`'s dims, F32): only the items' output rows are written, the rest left as it is
    /// (`attention::attention_rows_into`). Tensor parallelism runs each card's key/value heads,
    /// over its part of a cache placed by heads, into its columns of one whole-width context,
    /// which an exchange completes (`docs/guide/multi-card.md`). The same jobs as
    /// [`Session::attention_rows`]'s for these items, so the same bits; no twin is made, any
    /// twin of `into`'s allocation is dropped, and nothing of `into` is freed on an error.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_rows_into(
        &mut self,
        q: &DramTensor,
        k: &DramTensor,
        v: &DramTensor,
        mask: &DramTensor,
        items: &[crate::attention::Item],
        place: crate::attention::Placement,
        dims: [usize; 4],
        scale: f32,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        self.drop_twin(into)?;
        let [m, d, l, dv] = dims;
        // A head's two products, `q k^T` and `p v`: `2 m l (d + dv)`, noted as the op is queued.
        let flops = 2 * (items.len() * m * l * (d + dv)) as u64;
        let work = items.len() * (d / 32 + dv / 32) * l.div_ceil(32);
        let heads = items.len() * crate::attention::probe_runs(l);
        let units = self.spread_for(work).min(heads).max(1);
        let unpack_b = self.unpack_transposed_b;
        let work = crate::attention::attention_rows_into(
            &mut self.dram_state()?.alloc,
            q,
            k,
            v,
            mask,
            items,
            place,
            dims,
            scale,
            route,
            fidelity,
            unpack_b,
            None,
            units,
            None,
            Some(into),
        )?;
        let units = crate::attention::job_units(units, work.jobs.len());
        self.note_flops(flops, Some(fidelity));
        self.execute_on(work, units, budget)?;
        into.set_pad(tensor::Pad::Undefined);
        Ok(())
    }

    /// [`Session::matmul_dram_batched`] with the left operand, the output, or
    /// both laid out a product per whole tile rows ([`BatchedLayout`]): a
    /// composition that keeps its products' rows apart between two batched
    /// products (attention's scores, from `Q K^T` to `P V`) skips the stacking
    /// gather after the first and the operand gather before the second.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_batched_with(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        items: &[(tensor::Block, tensor::Block)],
        mkn: [usize; 3],
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        layout: BatchedLayout,
    ) -> Result<DramTensor, TensorError> {
        use tensor::OpPadding;
        use tt_isa::format::TileFormat;
        self.note_flops(
            2 * items.len() as u64 * mkn[0] as u64 * mkn[1] as u64 * mkn[2] as u64,
            Some(fidelity),
        );
        // Each operand read in its own edge format, as [`Session::matmul_dram_as`] reads them: a
        // BF16 `B` (a BF16 KV cache's keys and values) unpacked as BF16, the product of the values
        // it widens to, bit for bit the widened `B`'s (`SrcRoute::Edges`, gate `step270`).
        let packed = a.format() != TileFormat::FP32 || b.format() != TileFormat::FP32;
        let route = match route {
            SrcRoute::Tf32FromFp32 | SrcRoute::Edges { .. } if packed => {
                SrcRoute::edges(a.format(), b.format()).ok_or_else(|| {
                    TensorError::Shape(format!(
                        "a batched product of {:?} and {:?} operands: no gather reads them",
                        a.format(),
                        b.format()
                    ))
                })?
            }
            _ if packed => {
                return Err(TensorError::Shape(format!(
                    "packed operands ({:?}, {:?}) multiply through TF32 only, not {route:?}",
                    a.format(),
                    b.format()
                )))
            }
            _ => route,
        };
        // Only `B` may be packed here, and a transposed one only where the unpacker transposes it.
        if a.format() != TileFormat::FP32 {
            a.expect("a batched matmul's left operand", tensor::Elem::F32)?;
        }
        if route.packed_b().is_some()
            && items.iter().any(|(_, bb)| bb.transposed)
            && !(self.unpack_transposed_b && route.unpacks_transposed_b())
        {
            return Err(TensorError::Shape(
                "a batched product's packed `B` is read transposed only where the unpacker \
                 transposes it (BF16)"
                    .into(),
            ));
        }
        // A block that reaches its tensor's ragged edge reads the tensor's padding: as `K`'s
        // when the edge is along `K`, which must then be zero, the fill `matmul_dram` asks
        // for. Along `M` or `N` it reaches only the output's padding (or rows a stacked output
        // leaves out), so an operand whose stored `K` dimension is whole tiles is used as it is
        // (`tensor::matmul_padding_off_k`), and the output's padding is then undefined.
        let need = tensor::MatmulPadding;
        let k_ragged = |t: &DramTensor, side: usize| {
            items.iter().any(|(ba, bb)| {
                let transposed = if side == 0 {
                    ba.transposed
                } else {
                    bb.transposed
                };
                // `K` is `op(A)`'s columns and `op(B)`'s rows.
                let k_is_cols = (side == 0) != transposed;
                (if k_is_cols { t.cols } else { t.rows }) % 32 != 0
            })
        };
        let needs = |t: &DramTensor, side: usize| match k_ragged(t, side) {
            true => need.requires(side),
            false => tensor::PadNeed::Any,
        };
        let dirty = (!k_ragged(a, 0) && a.pad() != tensor::Pad::Zero)
            || (!k_ragged(b, 1) && b.pad() != tensor::Pad::Zero);
        let mut temporary = Vec::new();
        let result = (|| {
            let ca = self.meet(a, needs(a, 0))?;
            let a = match ca {
                Some(c) => {
                    temporary.push(c);
                    temporary.last().unwrap().clone()
                }
                None => a.clone(),
            };
            let cb = self.meet(b, needs(b, 1))?;
            let b = match cb {
                Some(c) => {
                    temporary.push(c);
                    temporary.last().unwrap().clone()
                }
                None => b.clone(),
            };
            let [m, k, n] = mkn;
            let extent_a = |t: bool| if t { [k, m] } else { [m, k] };
            let extent_b = |t: bool| if t { [n, k] } else { [k, n] };
            let mut items = items.to_vec();
            let mut padded = [false; 2];
            let mut operands = [a, b];
            if layout.lhs_padded {
                // Each block starts on a tile row of `a` and owns the rows to the next
                // block: its tail rows only make output rows nobody reads.
                padded[0] = true;
            }
            for side in usize::from(layout.lhs_padded)..2 {
                let t = &operands[side];
                let extent = |block: &tensor::Block| {
                    if side == 0 {
                        extent_a(block.transposed)
                    } else {
                        extent_b(block.transposed)
                    }
                };
                let pick = |item: &(tensor::Block, tensor::Block)| {
                    if side == 0 {
                        item.0
                    } else {
                        item.1
                    }
                };
                if items
                    .iter()
                    .all(|i| tensor::block_fits(t, pick(i).at, extent(&pick(i))))
                {
                    continue;
                }
                // An untransposed left block's tail rows are `M` rows: they make only output rows
                // past each product's `m`, which a stacked output leaves out. Anything else
                // (a `K` row, an output kept padded) is read: zero.
                let zero_tails =
                    !(side == 0 && layout.stacked && items.iter().all(|i| !i.0.transposed));
                // Row gathers move FP32 rows: a packed operand's blocks are read where they lie.
                if operands[side].format() != TileFormat::FP32 {
                    continue;
                }
                let Some((p, blocks)) = self.rows_padded(
                    t,
                    &items.iter().map(pick).collect::<Vec<_>>(),
                    extent,
                    zero_tails,
                )?
                else {
                    // Not whole rows: the product refuses the block by name.
                    continue;
                };
                for (item, block) in items.iter_mut().zip(blocks) {
                    *(if side == 0 { &mut item.0 } else { &mut item.1 }) = block;
                }
                temporary.push(p.clone());
                operands[side] = p;
                padded[side] = true;
            }
            let [a, b] = operands;
            let units =
                self.spread_for(items.len() * m.div_ceil(32) * n.div_ceil(32) * k.div_ceil(32));
            let pipeline = self.pipeline;
            let max_k_tiles = self.matmul_k_block_limit;
            let unpack_b = self.unpack_transposed_b;
            let block_stream = self.block_stream;
            let out = self
                .dram_state()
                .and_then(|d| {
                    tensor::matmul_dram_batched_limited(
                        &mut d.alloc,
                        &a,
                        &b,
                        &items,
                        mkn,
                        route,
                        fidelity,
                        units,
                        false,
                        pipeline,
                        max_k_tiles,
                        padded,
                        unpack_b,
                        block_stream,
                    )
                })
                .and_then(|work| self.execute_on(work, units, budget))?;
            out.set_pad(match dirty {
                true => tensor::Pad::Undefined,
                false => need.produces(&[&a, &b]),
            });
            if !layout.stacked || items.len() == 1 || m % 32 == 0 {
                return Ok(out);
            }
            // Each product's rows from its own tile row: stack them.
            let stride = m.div_ceil(32) * 32;
            let rows: Vec<_> = (0..items.len())
                .flat_map(|i| (0..m).map(move |r| (0, i * stride + r)))
                .collect();
            let stacked = self.gather_rows(&[&out], &rows, n);
            temporary.push(out);
            stacked
        })();
        for t in temporary {
            self.free(t)?;
        }
        result
    }

    /// The blocks of `t` gathered by rows into a new tensor, a block per whole
    /// tile rows with zero tail rows, and the blocks' places in it -- if each
    /// block (of `extent(block)` elements, read transposed or not) is whole rows
    /// of `t`. Blocks at the same place share theirs. `None` otherwise.
    fn rows_padded(
        &mut self,
        t: &DramTensor,
        blocks: &[tensor::Block],
        extent: impl Fn(&tensor::Block) -> [usize; 2],
        zero_tails: bool,
    ) -> Result<Option<(DramTensor, Vec<tensor::Block>)>, TensorError> {
        let whole_rows = blocks.iter().all(|b| {
            let [r, c] = extent(b);
            b.at[1] == 0 && c == t.cols && b.at[0] + r <= t.rows
        });
        if !whole_rows || blocks.is_empty() {
            return Ok(None);
        }
        // `(first row, rows, place)` of each distinct block.
        let mut places: Vec<(usize, usize, usize)> = Vec::new();
        let mut at = Vec::with_capacity(blocks.len());
        let mut rows = Vec::new();
        for b in blocks {
            let r = extent(b)[0];
            let first = match places.iter().find(|p| (p.0, p.1) == (b.at[0], r)) {
                Some(p) => p.2,
                None => {
                    let first = rows.len();
                    places.push((b.at[0], r, first));
                    let padded = r.div_ceil(32) * 32;
                    let tail = if zero_tails {
                        (1, 0)
                    } else {
                        (tensor::GATHER_HOLE, 0)
                    };
                    rows.extend((0..padded).map(|i| if i < r { (0, b.at[0] + i) } else { tail }));
                    first
                }
            };
            at.push(tensor::Block {
                at: [first, 0],
                transposed: b.transposed,
            });
        }
        let gathered = if zero_tails {
            let zero = self.zero_row(t.cols, t.elem)?;
            self.gather_rows(&[t, &zero], &rows, t.cols)?
        } else {
            self.gather_rows(&[t], &rows, t.cols)?
        };
        Ok(Some((gathered, at)))
    }

    /// A `[1, cols]` row of zero `elem` datums, with zero padding (`metadata` fills each
    /// tile before writing it), for a row gather's tail rows to read; works on ttsim,
    /// unlike the XMOV zero fill. Made once per width and datum kind and kept as long as
    /// GDDR is: nothing writes it, and each one made per use was a `metadata` write an op
    /// (34 us of every replayed SmolLM2 layer's attention,
    /// twice). The caller must not free it.
    fn zero_row(&mut self, cols: usize, elem: tensor::Elem) -> Result<DramTensor, TensorError> {
        let serial = self.capture.as_ref().map(|c| c.serial);
        let dram = self.dram_state()?;
        // A capture's own constants serve it alone: those of a capture no longer in progress go.
        dram.capture_zero_rows.retain(|r| Some(r.0) == serial);
        let kept = dram.zero_rows.iter().map(|(c, e, z)| (*c, *e, z));
        let mine = dram
            .capture_zero_rows
            .iter()
            .map(|(_, c, e, z)| (*c, *e, z));
        if let Some((_, _, z)) = kept.chain(mine).find(|&(c, e, _)| (c, e) == (cols, elem)) {
            return Ok(z.clone());
        }
        let z = self.metadata(&vec![0; cols], [1, cols], elem)?;
        let dram = self.dram_state()?;
        match serial {
            Some(serial) => dram.capture_zero_rows.push((serial, cols, elem, z.clone())),
            None => dram.zero_rows.push((cols, elem, z.clone())),
        }
        Ok(z)
    }

    /// The `[rows, cols]` F32 mask of `1.0` with zero padding that [`Session::softmax_short`]
    /// zeroes a tile row's padding by (`tensor::softmax_short_mask_words`): made once a shape, as
    /// [`Session::zero_row`] is, outside a capture in progress (so no replay writes it again).
    /// The caller must not free it.
    fn softmax_mask(&mut self, rows: usize, cols: usize) -> Result<DramTensor, TensorError> {
        let kept = |s: &mut Self| -> Result<Option<DramTensor>, TensorError> {
            let serial = s.capture.as_ref().map(|c| c.serial);
            let dram = s.dram_state()?;
            dram.capture_softmax_masks.retain(|m| Some(m.0) == serial);
            let kept = dram.softmax_masks.iter().map(|(d, m)| (*d, m));
            let mine = dram.capture_softmax_masks.iter().map(|(_, d, m)| (*d, m));
            Ok(kept
                .chain(mine)
                .find(|(d, _)| *d == [rows, cols])
                .map(|(_, m)| m.clone()))
        };
        if let Some(m) = kept(self)? {
            return Ok(m);
        }
        let make = |s: &mut Self| -> Result<DramTensor, TensorError> {
            let words = tensor::softmax_short_mask_words(rows, cols);
            let m = s.metadata(&words, [rows, cols], tensor::Elem::F32)?;
            // As `zero_row`'s: made in a capture, it is that trace's alone.
            let serial = s.capture.as_ref().map(|c| c.serial);
            let dram = s.dram_state()?;
            match serial {
                Some(serial) => dram
                    .capture_softmax_masks
                    .push((serial, [rows, cols], m.clone())),
                None => dram.softmax_masks.push(([rows, cols], m.clone())),
            }
            Ok(m)
        };
        match &self.capture {
            Some(_) => self.paused_as(true, make)?,
            None => make(self),
        }
    }

    /// [`Session::zero_row`], made outside a capture in progress ([`Session::paused_as`], data
    /// movement alone) when it is not kept yet, so no replay writes it again: a row gather's
    /// zeroed padding ([`Session::gather_rows`]) adds no entry to a trace.
    fn zero_row_uncaptured(
        &mut self,
        cols: usize,
        elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let kept = self
            .dram_state()?
            .zero_rows
            .iter()
            .any(|(c, e, _)| (*c, *e) == (cols, elem));
        match &self.capture {
            Some(_) if !kept => self.paused_as(true, |s| s.zero_row(cols, elem))?,
            _ => self.zero_row(cols, elem),
        }
    }

    /// Run an op's jobs over the units (see the module documentation) and
    /// return its output, or free the output and return the first error.
    ///
    /// Enqueue the operation through the ownership scheduler and optionally wait.
    fn execute(&mut self, work: tensor::Work, budget: u64) -> Result<DramTensor, TensorError> {
        // Work built without a unit count: its jobs go round-robin over the units the
        // spread gives an op its output's size.
        let units = self.spread_for(tiles_of(&work.out));
        self.execute_on(work, units, budget)
    }

    /// [`Session::execute`] for work built for `units` units (`Session::spread`): its
    /// jobs go to units `0..units`, as the builder that made them for that many expects.
    fn execute_on(
        &mut self,
        work: tensor::Work,
        units: usize,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        let tensor::Work { out, jobs, desc } = work;
        if let Err(error) = self.submit_jobs_on(jobs, desc, units, budget) {
            if let Ok(dram) = self.dram_state() {
                dram.alloc.free(&out.placement);
            }
            return Err(error);
        }
        Ok(out)
    }

    /// Queue an op's `jobs`, which `desc` says what they are (the L2 graph's node,
    /// [`crate::graph`]).
    pub(crate) fn submit_jobs(
        &mut self,
        jobs: Vec<tensor::Job>,
        desc: crate::graph::OpDesc,
        budget: u64,
    ) -> Result<(), TensorError> {
        // Jobs built without a unit count, and with no output to size them by: as many
        // units as the spread gives that many jobs' work.
        let units = self.spread_for(jobs.len());
        self.submit_jobs_on(jobs, desc, units, budget)
    }

    /// Jobs for unit 0 alone: `crate::mesh`'s ring-and-wait op, which `desc` says what it
    /// exchanges.
    pub(crate) fn submit_jobs_on_first(
        &mut self,
        jobs: Vec<tensor::Job>,
        desc: crate::graph::OpDesc,
    ) -> Result<(), TensorError> {
        self.pin_first = true;
        let queued = self.submit_jobs_on(jobs, desc, 1, RESET_BUDGET);
        self.pin_first = false;
        queued
    }

    /// [`Session::submit_jobs`] for jobs built for `units` units.
    fn submit_jobs_on(
        &mut self,
        jobs: Vec<tensor::Job>,
        desc: crate::graph::OpDesc,
        units: usize,
        budget: u64,
    ) -> Result<(), TensorError> {
        // A joined op's parts must not depend on each other across units: no barrier is inside
        // an op (`graph::OpDesc::parts`).
        if let Some(c) = crate::graph::submitted_conflict(&desc) {
            return Err(TensorError::Shape(format!(
                "a joined op ({}) of {} parts: {c}",
                desc.name,
                desc.parts.len()
            )));
        }
        if self.profiler.is_some() {
            // The profile mode times this submission alone, under its label.
            self.profile_collect();
            let what = jobs
                .iter()
                .flatten()
                .find_map(|step| match step {
                    Step::List { what, .. } | Step::Transfer { what, .. } => Some(*what),
                    Step::Kernel { .. } => None,
                })
                .unwrap_or("control kernel");
            let label = self.op_label;
            if let Some(p) = self.profiler.as_mut() {
                p.expect_eager(label, what);
            }
            let result = self.submit_jobs_inner(jobs, desc, units, budget);
            if self.defer_sync && result.is_ok() {
                // Collected once the deferred sync has run.
                self.deferred = Some(Deferred::Op);
                return result;
            }
            self.profile_collect();
            return result;
        }
        if self.batching {
            return self.submit_jobs_inner(jobs, desc, units, budget);
        }
        let what = jobs
            .iter()
            .flatten()
            .find_map(|step| match step {
                Step::List { what, .. } | Step::Transfer { what, .. } => Some(*what),
                Step::Kernel { .. } => None,
            })
            .unwrap_or("control kernel");
        tensor::stats::timed(what, || self.submit_jobs_inner(jobs, desc, units, budget))
    }

    fn submit_jobs_inner(
        &mut self,
        jobs: Vec<tensor::Job>,
        desc: crate::graph::OpDesc,
        units: usize,
        budget: u64,
    ) -> Result<(), TensorError> {
        let queued = self.enqueue_work(jobs, desc, units, budget);
        let synced = match &queued {
            Ok(()) if self.defer_sync && (self.profiling.is_some() || !self.batching) => {
                self.deferred.get_or_insert(Deferred::Sync);
                Ok(())
            }
            Ok(()) if self.profiling.is_some() || !self.batching => self.sync(),
            Ok(()) => Ok(()),
            Err(_) => {
                let _ = self.sync();
                self.restart_barriers();
                let _ = self.reset_barrier_words();
                Ok(())
            }
        };
        queued.and(synced)
    }

    /// Refuse by name once a recovery did not take ([`Session::broken`]): further work would wait
    /// out its deadline on the tile that did not recover, or worse.
    fn refuse_if_broken(&self) -> Result<(), TensorError> {
        match &self.broken {
            Some(why) => Err(TensorError::Shape(why.clone())),
            None => Ok(()),
        }
    }

    /// Why the session refuses all work, if a recovery did not take: a tile a recovery
    /// restarted failed its first work since. Only a card reset clears it.
    pub fn broken(&self) -> Option<&str> {
        self.broken.as_deref()
    }

    /// After a failed queue: restart the mover of a unit whose list failed, and
    /// reset and restart the roles of a unit whose kernel did.
    fn recover(&mut self, failed: &[(usize, bool)]) {
        self.recoveries += 1;
        for &(u, kernel) in failed {
            if kernel {
                self.units[u].resident = None;
                if let Err(e) = self.prepare_unit(u) {
                    eprintln!("session: recovery after a failed kernel failed as well: {e}");
                }
            } else {
                // Held, not only forgotten: a mover left running keeps its stopped queue's words
                // (and waits on, or once the barrier words are reset runs past, what the failed
                // region queued) under the next `DataMover::start`, in this process or the next.
                let unit = &mut self.units[u];
                let window = unit.resident.as_ref().map(|r| r.window());
                for m in [unit.mover.take(), unit.nc.take()].into_iter().flatten() {
                    if let Some(w) = window {
                        if let Err(e) = m.stop(&mut self.dev, w) {
                            eprintln!("session: holding a failed unit's mover failed: {e}");
                        }
                    }
                }
            }
        }
    }

    /// Run `kernel` on the first unit's resident roles. A failure resets the
    /// tile and restarts them before it is returned, so the session stays
    /// usable.
    pub fn run(&mut self, kernel: &Kernel<'_>, budget: u64) -> Result<runtime::Outcome, RunError> {
        self.sync_run()?;
        if self.units[0].resident.is_none() {
            self.prepare_unit(0)?;
        }
        let r = self.units[0].resident.as_mut().expect("prepared above");
        let mut out = r.run(&mut self.dev, &self.images, kernel, budget);
        if let Ok(o) = &out {
            self.profile.phases.extend_from_slice(&o.profile.phases);
            if let Err(e) = self.drain(0) {
                out = Err(e.into());
            }
        }
        if out.is_err() {
            self.units[0].resident = None;
            // The kernel's error is the one to report; a recovery that fails
            // too leaves `resident` empty, and the next run tries again.
            if let Err(e) = self.prepare_unit(0) {
                eprintln!("session: recovery after a failed kernel failed as well: {e}");
            }
        }
        out
    }

    /// `A[m,k] @ B[k,n]`, row-major, on the first unit's tile, chunked as
    /// [`matmul_on`] chunks it but on the resident roles: no reset or image load
    /// between chunks. Bit-identical to `matmul_on` (`step17_resident`).
    pub fn matmul(
        &mut self,
        a: &[f32],
        b: &[f32],
        mkn: [usize; 3],
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<Vec<f32>, RunError> {
        matmul::matmul_chunked(a, b, mkn, route, fidelity, |a, b, mkn| {
            matmul::matmul_with(a, b, mkn, route, fidelity, |k| self.run(k, budget))
        })
    }

    /// The phases of every run since the last call, and forget them.
    pub fn take_profile(&mut self) -> runtime::Profile {
        std::mem::take(&mut self.profile)
    }

    pub fn device(&mut self) -> &mut Device<T> {
        &mut self.dev
    }

    /// The first unit's tile: the only one, unless the session was opened
    /// with [`TileChoice::Count`] or [`TileChoice::All`].
    pub fn tile(&self) -> NocCoord<Noc0> {
        self.units[0].tile
    }

    /// Each unit's RISCV B mover's words as its start found them, before it zeroed them
    /// (`DataMover::found_at_start`): what the mover before it left. `None` for a unit whose mover
    /// has not started. For gates.
    #[doc(hidden)]
    pub fn movers_found(&self) -> Vec<Option<[u32; 7]>> {
        self.units
            .iter()
            .map(|u| u.mover.as_ref().map(|m| m.found_at_start()))
            .collect()
    }

    /// Every tile the session computes on, in unit order.
    pub fn tiles(&self) -> Vec<NocCoord<Noc0>> {
        self.units.iter().map(|u| u.tile).collect()
    }

    /// Limit K tiles per matmul block for reproducible chunking and gates.
    /// `None` lets the resident planner choose the block length.
    pub fn set_matmul_k_block_limit(&mut self, limit: Option<std::num::NonZeroUsize>) {
        self.matmul_k_block_limit = limit;
    }

    /// Whether a GDDR matmul reads only the rows of `op(A)`'s last tile row it
    /// uses, when that is 16 or fewer ([`tensor::thin_rows`]; on by default).
    /// Off, it reads whole tiles, as before: the gates compare the two.
    pub fn set_thin_matmul_reads(&mut self, on: bool) {
        self.thin_matmul_reads = on;
    }

    /// Whether a one-row product over a long `K` packs its `A` first ([`tensor::pack_row`],
    /// [`PACKED_A_K_TILES`]; on by default): each unit then reads `A` in `K / 1024` tiles, not
    /// a thin read a `K` tile. Off, every unit reads `A`'s `K / 32` tiles: the gates compare the
    /// two.
    pub fn set_packed_thin_a(&mut self, on: bool) {
        self.packed_thin_a = on;
    }

    /// Whether a product of 2 to 8 rows run in one-tile-row blocks reads a BF16 `A` from a stack of
    /// those rows made first ([`tensor::stack_rows`]; on by default): each unit then reads a tile for
    /// `32 / rows` of `K`, not two faces of each tile. Off, the gates compare the two: bit for bit in
    /// the rows the product has.
    pub fn set_stacked_a(&mut self, on: bool) {
        self.stacked_a = on;
    }

    /// Whether RMSNorm's statistic of one row over a long `K` reads the row packed
    /// ([`tensor::pack_row`], [`PACKED_A_K_TILES`]; on by default): the packing spread over the
    /// units, then `K / 1024` tile reads on the statistic's one unit, where the row takes `K / 32`
    /// entries there. Bit for bit either way (`sfpu::norm::math_packed`); off, the gates compare.
    pub fn set_packed_rms(&mut self, on: bool) {
        self.packed_rms = on;
    }

    /// Whether, in a capture whose one-row products prefetch their weights, the ops after one
    /// such product run on at most the units it ran on (on by default), leaving the rest idle
    /// for the next one's prefetch ([`Session::set_weight_prefetch`]). Placement only: the bits
    /// are the same either way.
    pub fn set_prefetch_keeps_units(&mut self, on: bool) {
        self.prefetch_keeps_units = on;
    }

    /// Whether a one-row F32 element-wise result over a long `K` ([`PACKED_A_K_TILES`]) also
    /// writes its row packed (`[K / 32, 32]`, [`tensor::pack_row`]'s layout) from the slots its
    /// own scatter writes out (on by default): a product's packed `A` and RMSNorm's statistic
    /// then read it with no packing op ([`tensor::packed_twin_writes`]). The twin lives as long
    /// as the result and is dropped when the result is written in place.
    pub fn set_packed_twins(&mut self, on: bool) {
        self.packed_twins_on = on;
    }

    /// Whether a product of a few rows, measured fastest in one-tile-row blocks, reads its `A` from
    /// a stack of those rows ([`tensor::stack_rows`]) made first.
    fn stack_for(
        &self,
        a: &DramTensor,
        a_transposed: bool,
        mkn: [usize; 3],
        b_transposed: bool,
        (route, fidelity): (SrcRoute, Fidelity),
        units: usize,
    ) -> bool {
        let q = tensor::ThinQuestion::of(mkn, [a_transposed, b_transposed], route, fidelity, units);
        let Some(q) = q.filter(|_| self.stacked_a) else {
            return false;
        };
        let block = match (self.block_stream, self.reuse) {
            (tensor::BlockStream::Fixed(b), tensor::Reuse::Off | tensor::Reuse::Auto)
                if b[0] == 1 =>
            {
                Some(b)
            }
            (tensor::BlockStream::Measured, _) => {
                match tensor::thin_measured_choice(&q).flatten() {
                    Some(tensor::ThinChoice::Block(b)) => Some(b),
                    _ => None,
                }
            }
            _ => None,
        };
        !a_transposed
            && a.elem == tensor::Elem::BF16
            && a.cols % 32 == 0
            && tensor::stack_height(a.rows).is_some()
            && block.is_some_and(|block| {
                // As the product then plans it ([`tensor::matmul_dram_prefetching_into`]): the block
                // may not fit, or be all of `K`.
                let mode = tensor::BlockStream::Fixed(block);
                tensor::block_stream_choice(mode, q.tiles, units, f64::INFINITY, route, fidelity)
                    .is_some_and(|c| tensor::stacks(c.tiles[1]))
            })
    }

    /// `t`'s packed twin, if it has one and twins are on ([`Session::set_packed_twins`]).
    pub fn packed_twin(&self, t: &DramTensor) -> Option<&DramTensor> {
        if !self.packed_twins_on {
            return None;
        }
        self.twins
            .iter()
            .find(|(p, _)| *p == t.placement && t.rows == 1)
            .map(|(_, twin)| twin)
    }

    /// `t`'s stack ([`tensor::stack_rows`]), if the op that made it wrote one.
    fn stacked_twin(&self, t: &DramTensor) -> Option<&DramTensor> {
        let on = self.packed_twins_on && self.stacked_a && t.rows > 1;
        let own = |(p, twin): &&(tensor::Placement, DramTensor)| {
            on && *p == t.placement && tensor::twin_stacks(twin)
        };
        self.twins.iter().find(own).map(|(_, twin)| twin)
    }

    /// A twin for a `[rows, cols]` element-wise result of `elem`, when one is made.
    fn new_twin(
        &mut self,
        rows: usize,
        cols: usize,
        elem: tensor::Elem,
    ) -> Result<Option<DramTensor>, TensorError> {
        // A few rows' stack, for a BF16 result a product may read ([`tensor::stack_rows`]).
        if let Some(height) = tensor::stack_height(rows).filter(|_| {
            self.packed_twins_on
                && self.stacked_a
                && elem == tensor::Elem::BF16
                && cols % 32 == 0
                && cols / 32 >= PACKED_A_K_TILES
        }) {
            let alloc = &mut self.dram_state()?.alloc;
            return tensor::stack_tensor(alloc, cols / 32, height).map(Some);
        }
        if !(self.packed_twins_on
            && rows == 1
            && cols % 32 == 0
            && cols / 32 >= PACKED_A_K_TILES
            && matches!(elem, tensor::Elem::F32 | tensor::Elem::BF16))
        {
            return Ok(None);
        }
        // A BF16 row's twin as `tensor::pack_row` lays one: BF16 face rows in FP32-sized slots,
        // which a product's packed `A` reads (roadmap W1).
        let twin = tensor::packed_row_tensor(&mut self.dram_state()?.alloc, cols / 32, elem)?;
        Ok(Some(twin))
    }

    /// Keep `twin` as `out`'s, or give it back when the op made no `out`.
    fn keep_twin(
        &mut self,
        out: &Result<DramTensor, TensorError>,
        twin: Option<DramTensor>,
    ) -> Result<(), TensorError> {
        match (out, twin) {
            (Ok(out), Some(twin)) => self.twins.push((out.placement.clone(), twin)),
            (Err(_), Some(twin)) => self.free(twin)?,
            _ => {}
        }
        Ok(())
    }

    /// In a capture, `a`'s packed row (a product's one-row `A`, F32 or BF16,
    /// whole tiles, an allocation of its own) made once outside the capture and kept as `a`'s
    /// twin ([`Session::paused`]: no replay packs it), where the capture neither made `a` nor wrote
    /// it so far: a constant (a weight-like row, the Inkling residual mix's query), or an input
    /// the host writes between replays (its twin is then packed again before the next replay,
    /// [`Session::refresh_twins`]). A later in-place write of `a` in the same capture fails the
    /// capture ([`Session::drop_twin`]). `None` where the knob, twins or the capture say no.
    fn constant_twin(
        &mut self,
        a: &DramTensor,
        units: usize,
        budget: u64,
    ) -> Result<Option<DramTensor>, TensorError> {
        let Some(c) = self.capture.as_ref() else {
            return Ok(None);
        };
        let made_or_written = c
            .written
            .iter()
            .chain(self.dram.as_ref().map_or(&[][..], |d| d.alloc.logged()))
            .any(|p| p.same_allocation(&a.placement));
        if !(tensor::row_twins()
            && self.packed_twins_on
            && !made_or_written
            && a.placement.owned()
            && a.rows == 1
            && a.cols % 32 == 0
            && a.cols / 32 >= PACKED_A_K_TILES
            && matches!(a.elem, tensor::Elem::F32 | tensor::Elem::BF16))
        {
            return Ok(None);
        }
        // Data movement alone (`tensor::pack_row`): no tile state to set again after it.
        let packed = self.paused_as(true, |s| {
            let work = tensor::pack_row(&mut s.dram_state()?.alloc, a, units)?;
            s.execute_on(work, units, budget)
        })??;
        self.twins.push((a.placement.clone(), packed.clone()));
        self.constant_twins.push((a.clone(), packed.clone()));
        Ok(Some(packed))
    }

    /// Each constant's twin left stale by an in-place write ([`Session::drop_twin`]) packed again
    /// from its operand's new row, into the same tensor a trace reads, and kept as its twin once
    /// more: queued before a replay or a capture, after the write.
    fn refresh_twins(&mut self) -> Result<(), TensorError> {
        // Those a capture writes: each replay may have written the operand.
        let mut volatile = std::mem::take(&mut self.volatile_twins);
        volatile.retain(|(_, twin)| self.traces.values().any(|tr| tr.holds(&twin.placement)));
        for (src, twin) in &volatile {
            let units = self.spread_for(src.cols / 32).max(1);
            let work = tensor::pack_row_into(src, twin, units)?;
            let refreshed = self.submit_jobs_on(work.jobs, work.desc, units, RESET_BUDGET);
            if let Err(e) = refreshed {
                self.volatile_twins.append(&mut volatile);
                return Err(e);
            }
        }
        self.volatile_twins.append(&mut volatile);
        while let Some((src, twin)) = self.stale_twins.pop() {
            let units = self.spread_for(src.cols / 32).max(1);
            let work = tensor::pack_row_into(&src, &twin, units)?;
            let refreshed = self.submit_jobs_on(work.jobs, work.desc, units, RESET_BUDGET);
            if let Err(e) = refreshed {
                self.stale_twins.push((src, twin));
                return Err(e);
            }
            self.twins.push((src.placement.clone(), twin.clone()));
            self.constant_twins.push((src, twin));
        }
        Ok(())
    }

    /// `t` is about to be written in place: its twin no longer holds its row, and a capture
    /// reads it ahead of no product ([`trace::Capture::written`]). A constant's twin
    /// ([`Session::constant_twin`]) that a trace holds is kept, stale, until
    /// [`Session::refresh_twins`] packs the new row into it; one a capture writes is packed again
    /// before every replay, unless that capture read it itself, which fails it (its replays would
    /// read the row as it was before the write).
    pub(crate) fn drop_twin(&mut self, t: &DramTensor) -> Result<(), TensorError> {
        self.note_written(t);
        // A write through a view ([`DramTensor::cols_view`]) changes its parent's row too.
        while let Some(i) = self.twins.iter().position(|(p, _)| {
            *p == t.placement || (p.same_allocation(&t.placement) && p.same_serial(&t.placement))
        }) {
            let (_, twin) = self.twins.swap_remove(i);
            if let Some(k) = self
                .constant_twins
                .iter()
                .position(|(_, c)| c.placement == twin.placement)
            {
                let (src, twin) = self.constant_twins.swap_remove(k);
                let read_here = self.capture_twins.contains(&twin.placement);
                if self.capture.is_some() && !read_here {
                    // An earlier trace's constant that this capture writes: each replay may write
                    // it, so the twin is packed again before every replay.
                    self.volatile_twins.push((src, twin));
                    continue;
                }
                if let Some(c) = self.capture.as_mut() {
                    c.failed.get_or_insert_with(|| {
                        format!(
                            "a [{}, {}] operand whose packed twin was made once as a constant's \
                             is written in place in the capture (the old path packs it at \
                             each product)",
                            src.rows, src.cols
                        )
                    });
                } else if self.traces.values().any(|tr| tr.holds(&twin.placement)) {
                    self.stale_twins.push((src, twin));
                    continue;
                }
                self.free(twin)?;
                continue;
            }
            self.free(twin)?;
        }
        Ok(())
    }

    /// In a capture, `t` is written in place ([`trace::Capture::written`]).
    fn note_written(&mut self, t: &DramTensor) {
        if let Some(c) = self.capture.as_mut() {
            if !c.written.iter().any(|p| p.same_allocation(&t.placement)) {
                c.written.push(t.placement.clone());
            }
        }
    }

    /// Whether a one-row product with a packed `A` streams each output column's `K` in chunks,
    /// the mover reading one while the kernel computes the one before (on by default; see
    /// `tile_op::matmul::Schedule::Stream`). Off, a column's whole `K` is read before its
    /// kernel starts: the gates compare the two.
    pub fn set_streamed_k(&mut self, on: bool) {
        self.streamed_k = on;
    }

    /// Whether a product of several tile rows runs as 2-D blocks of output tiles, each job
    /// streaming `K` and reading its `A` and `B` strips once ([`tensor::BlockStream`];
    /// `docs/guide/matmul.md`). Bit for bit the other paths. `TT_MATMUL_BLOCK` at
    /// open; [`tensor::BlockStream::Measured`] by default.
    pub fn set_block_stream(&mut self, mode: tensor::BlockStream) {
        self.block_stream = mode;
    }

    /// Whether a captured product that the model puts well under its blocked form streams its
    /// weight past resident strips of `A` ([`crate::matmul::weight_stream`]; the same bits), asked
    /// before any block is measured for it. On by default; `TT_WEIGHT_STREAM=0` at open.
    pub fn set_weight_stream(&mut self, on: bool) {
        self.weight_stream = on;
    }

    /// A gate's scores in place of the times [`tensor::BlockStream::Measured`] measures: each
    /// candidate still runs (a capture is still paused for it), and `scores` maps its block,
    /// reuse and measured time to what is compared, least first. With `Some`, candidates are
    /// measured on ttsim too, whose times say nothing. `None`: the times.
    /// Whether a product the block cache has no answer for is measured
    /// ([`tensor::BlockStream::Measured`], on by default). Off, nothing is timed: the question is
    /// kept as unanswered ([`tensor::unanswered_questions`]) and the product runs what a failed
    /// measurement leaves it (`Auto`'s block; a one-tile-row product unshared), for the process
    /// and nowhere else. For a transport whose times mean nothing (a card that executes nothing:
    /// `tt-dummy`), so that a build there takes the choices a pinned block file gives and no
    /// others.
    pub fn set_measurement(&mut self, on: bool) {
        self.measurement = on;
    }

    /// Count `flops` against the op being queued ([`trace::OpCost::flops`]): what a product path
    /// calls as it builds a product. `fidelity` is the matrix unit's, `None` for arithmetic on the
    /// SFPU.
    pub(crate) fn note_flops(&mut self, flops: u64, fidelity: Option<Fidelity>) {
        self.pending_flops = self.pending_flops.saturating_add(flops);
        if fidelity.is_none() {
            self.pending_sfpu_flops = self.pending_sfpu_flops.saturating_add(flops);
        }
        let phases = fidelity.map_or(0, |f| u64::from(f.phases()));
        self.pending_flop_phases = self
            .pending_flop_phases
            .saturating_add(flops.saturating_mul(phases));
    }

    pub fn probe_block_scores(&mut self, scores: Option<BlockScores>) {
        self.block_scores = scores;
    }

    /// The question `op(A) @ op(B)` asks of the block planner here ([`tensor::BlockQuestion`]): its
    /// route from the operands' formats, its units this session's spread for it. `None` where it
    /// cannot run as 2-D blocks. A sweep's (`silicon_probe_block_sweep`).
    pub fn block_question_of(
        &mut self,
        (a, a_transposed): (&DramTensor, bool),
        (b, b_transposed): (&DramTensor, bool),
        fidelity: Fidelity,
    ) -> Result<Option<tensor::BlockQuestion>, TensorError> {
        let Some(route) = SrcRoute::edges(a.format(), b.format()) else {
            return Ok(None);
        };
        let fidelity = match fidelity {
            Fidelity::HiFi4 if self.derived_fidelity => route.full_precision(),
            other => other,
        };
        let (m, k) = if a_transposed {
            (a.cols, a.rows)
        } else {
            (a.rows, a.cols)
        };
        let n = if b_transposed { b.rows } else { b.cols };
        let units = self.spread_for_product(m.div_ceil(32) * n.div_ceil(32) * k.div_ceil(32));
        tensor::product_question(
            [m, k, n],
            [a_transposed, b_transposed],
            route,
            fidelity,
            units,
            self.pipeline,
        )
    }

    /// What `op(A) @ op(B)` run as `block` with `reuse` costs inside a trace, us: traces of
    /// `copies` and of twice as many products back to back, each replayed
    /// ([`MEASURE_WARMUPS`] replays to warm, the fastest of [`MEASURE_RUNS`], each synced), the
    /// difference a product. What a replay costs whatever it holds (starting every unit's stream,
    /// most of a small product's time alone) cancels: a product timed alone favours blocks that
    /// leave units out, which a model's trace does not pay for (ViT-Tiny's products timed alone
    /// chose blocks 2-5x "faster" that ran the model 11% slower, F4b.2). In the arena the product
    /// would plan in now; outside a capture; the session's own block mode and reuse are kept.
    #[allow(clippy::too_many_arguments)]
    pub fn time_product(
        &mut self,
        a: (&DramTensor, bool),
        b: (&DramTensor, bool),
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        block: tensor::BlockStream,
        reuse: tensor::Reuse,
        copies: usize,
    ) -> Result<f64, TensorError> {
        self.time_candidate(a, b, route, fidelity, budget, block, reuse, copies)?
            .map_err(|cause| {
                TensorError::Shape(format!("a measured candidate did not capture: {cause}"))
            })
    }

    /// [`Session::time_product`], with a candidate that does not capture (`Err(cause)` inside:
    /// its programs or buffers do not fit, say) told apart from a failure of the card or the
    /// session (`Err` outside), so a measurement can skip the one and stop for the other.
    #[allow(clippy::too_many_arguments)]
    fn time_candidate(
        &mut self,
        a: (&DramTensor, bool),
        b: (&DramTensor, bool),
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        block: tensor::BlockStream,
        reuse: tensor::Reuse,
        copies: usize,
    ) -> Result<Result<f64, String>, TensorError> {
        let kept = (self.block_stream, self.reuse);
        self.block_stream = block;
        let copies = copies.max(1);
        let r = self.set_operand_reuse(reuse).and_then(|()| {
            // A difference that does not resolve (noise made the longer trace no slower) is timed
            // once more; still unresolved, the candidate is skipped and named, never taken as
            // infinitely fast (it once won a 1.7B `qkv` at 256 rows, 0.0 us, 2026-11-26). So is one
            // whose products take far less than the shorter trace did ([`product_time`]): a host held up
            // during that trace alone timed Muse Glimmer's `down` at 3.6, 277 and 440 us for 1,150, and a
            // chunk ran 5-17% slower for the blocks it chose (2026-12-23). Three such, and the longest
            // stands, the least far off.
            let mut last = (0.0, 0.0);
            let mut doubted: Option<f64> = None;
            for _ in 0..3 {
                let once = match self.replay_time(a, b, route, fidelity, budget, copies)? {
                    Ok(us) => us,
                    Err(cause) => return Ok(Err(cause)),
                };
                let twice = match self.replay_time(a, b, route, fidelity, budget, 2 * copies)? {
                    Ok(us) => us,
                    Err(cause) => return Ok(Err(cause)),
                };
                match product_time(once, twice, copies) {
                    Some((us, true)) => return Ok(Ok(us)),
                    Some((us, false)) => doubted = Some(doubted.map_or(us, |d| d.max(us))),
                    None => last = (once, twice),
                }
            }
            if let Some(us) = doubted {
                return Ok(Ok(us));
            }
            Ok(Err(format!(
                "its time did not resolve: {} copies {:.1} us, {} copies {:.1} us",
                copies,
                last.0,
                2 * copies,
                last.1
            )))
        });
        self.block_stream = kept.0;
        self.set_operand_reuse(kept.1)?;
        r
    }

    /// The fastest replay of a trace of `copies` products `op(A) @ op(B)` back to back, us
    /// ([`Session::time_product`]); `Err(cause)` inside when the products did not capture.
    fn replay_time(
        &mut self,
        (a, a_transposed): (&DramTensor, bool),
        (b, b_transposed): (&DramTensor, bool),
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        copies: usize,
    ) -> Result<Result<f64, String>, TensorError> {
        let arena_end = crate::l1::arena().end;
        self.begin_trace()?;
        // A candidate whose programs do not fit does not capture, and is skipped: in segments,
        // its time would hold their copies, and its replay could copy over a paused capture's.
        let segments = self.program_segments;
        self.program_segments = segments && unrepaired(UNREPAIRED_SEGMENTS);
        // Its own capture plans in the whole arena; the products, where they would.
        crate::l1::set_arena_end(arena_end);
        let mut outs = Vec::with_capacity(copies);
        let mut made = Ok(());
        for _ in 0..copies {
            match self.matmul_dram(a, a_transposed, b, b_transposed, route, fidelity, budget) {
                Ok(out) => outs.push(out),
                Err(e) => {
                    made = Err(e);
                    break;
                }
            }
        }
        let id = self.end_trace();
        self.program_segments = segments;
        let id = match (made, id) {
            (Ok(()), Ok(id)) => id,
            (made, id) => {
                let cause = match (&made, &id) {
                    (Err(e), _) | (Ok(()), Err(e)) => e.to_string(),
                    (Ok(()), Ok(_)) => unreachable!(),
                };
                if let Ok(id) = id {
                    let _ = self.release_trace(id);
                }
                for out in outs {
                    let _ = self.free(out);
                }
                return Ok(Err(cause));
            }
        };
        let mut times = Vec::with_capacity(MEASURE_RUNS);
        let ran = (0..MEASURE_WARMUPS + MEASURE_RUNS).try_for_each(|i| {
            let start = std::time::Instant::now();
            self.replay(id)?;
            self.sync()?;
            if i >= MEASURE_WARMUPS {
                times.push(start.elapsed().as_secs_f64() * 1e6);
            }
            Ok::<(), TensorError>(())
        });
        for out in outs {
            let _ = self.free(out);
        }
        let released = self.release_trace(id);
        ran.and(released)?;
        Ok(Ok(times.into_iter().fold(f64::INFINITY, f64::min)))
    }

    /// Under [`tensor::BlockStream::Measured`] and [`tensor::Reuse::Auto`], time a one-tile-row
    /// product of several rows ([`tensor::ThinQuestion`], W3's batched decode) unshared, with
    /// `A` pulled from each of [`tensor::THIN_PULL_HOLDERS`] holders a group, and with `K`
    /// streamed in each of [`tensor::thin_blocks`] that fits (review D1), alone or with `A` pulled
    /// from each of [`tensor::THIN_BLOCK_HOLDERS`] holders a group, the first time it is planned, in
    /// [`MEASURE_ROUNDS`] interleaved rounds, and keep the least median for the process
    /// ([`tensor::thin_measured_choice`]). Each is timed alone: what a step's units read ahead of a
    /// block is paid in the ops before it, and counting it as free chose no faster step
    /// (failed-approaches, 2026-12-23). In a capture only, as [`Session::measure_product`]; not on
    /// ttsim. A measurement that fails keeps it unshared.
    #[allow(clippy::too_many_arguments)]
    fn measure_thin(
        &mut self,
        a: (&DramTensor, bool),
        b: (&DramTensor, bool),
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        mkn: [usize; 3],
        units: usize,
    ) {
        let Some(q) = tensor::ThinQuestion::of(mkn, [a.1, b.1], route, fidelity, units) else {
            return;
        };
        if self.reuse != tensor::Reuse::Auto
            || tensor::thin_measured_choice(&q).is_some()
            || !self.batching
            || (self.block_scores.is_none() && self.is_simulated())
            || self.capture.as_ref().is_some_and(|c| c.planned)
        {
            return;
        }
        if !self.measurement {
            tensor::note_unanswered(tensor::Question::Thin(q));
            tensor::note_thin_measured(q, None, Vec::new());
            return;
        }
        // Another card's thread may be timing the same product: its answer is this one's too.
        let _asking = tensor::ask(tensor::Question::Thin(q));
        if tensor::thin_measured_choice(&q).is_some() {
            return;
        }
        let _span = crate::startup::span(crate::startup::Stage::Measure);
        // Unshared, `A` pulled, and `K` streamed in one-tile-row blocks where one fits (review
        // D1): a block that does not would time the unshared product again.
        let fits = |block: [usize; 3]| {
            tensor::block_stream_choice(
                tensor::BlockStream::Fixed(block),
                q.tiles,
                units,
                f64::INFINITY,
                route,
                fidelity,
            )
            .is_some()
        };
        let blocks: Vec<[usize; 3]> = tensor::thin_blocks([q.tiles[1], q.tiles[2]], units)
            .into_iter()
            .filter(|&b| fits(b))
            .collect();
        let pulled = tensor::THIN_BLOCK_HOLDERS
            .iter()
            .filter(|&&h| h < units)
            .flat_map(|&h| {
                let pulled = move |&b: &[usize; 3]| Some(tensor::ThinChoice::PulledBlock(b, h));
                blocks.iter().map(pulled)
            });
        let candidates: Vec<Option<tensor::ThinChoice>> = std::iter::once(None)
            .chain(
                tensor::THIN_PULL_HOLDERS
                    .iter()
                    .filter(|&&h| h < units)
                    .map(|&h| Some(tensor::ThinChoice::Pull(h))),
            )
            .chain(blocks.iter().map(|&b| Some(tensor::ThinChoice::Block(b))))
            .chain(pulled)
            .collect();
        let mode_of = |c: Option<tensor::ThinChoice>| match c {
            None => (tensor::BlockStream::Off, tensor::Reuse::Off),
            Some(tensor::ThinChoice::Pull(holders)) => (
                tensor::BlockStream::Off,
                tensor::Reuse::Pull {
                    holders,
                    b_holders: None,
                },
            ),
            Some(tensor::ThinChoice::Block(block)) => {
                (tensor::BlockStream::Fixed(block), tensor::Reuse::Off)
            }
            Some(tensor::ThinChoice::PulledBlock(block, holders)) => (
                tensor::BlockStream::Fixed(block),
                tensor::Reuse::Pull {
                    holders,
                    b_holders: None,
                },
            ),
        };
        let was = tensor::thin_shortlisted(&q, &candidates);
        let scores = self.block_scores;
        let timed = self.paused_to_measure("a thin product's reuse", |s| {
            s.unprofiled(|s| {
                let recoveries = s.recoveries;
                let kept = s.reuse;
                let single = s
                    .set_operand_reuse(tensor::Reuse::Off)
                    .and_then(|()| s.replay_time(a, b, route, fidelity, budget, 1));
                s.set_operand_reuse(kept)?;
                let copies = match single? {
                    Ok(us) => {
                        ((MEASURE_SPAN_US / us).ceil() as usize).clamp(1, MEASURE_COPIES_MOST)
                    }
                    Err(cause) => {
                        return Err(TensorError::Shape(format!("unshared: {cause}")));
                    }
                };
                // Each candidate's median; one that does not capture is left out.
                let mut time = |candidates: &[Option<tensor::ThinChoice>]| {
                    let mut times: Vec<(Option<tensor::ThinChoice>, Vec<f64>)> =
                        candidates.iter().map(|&c| (c, Vec::new())).collect();
                    for _ in 0..MEASURE_ROUNDS {
                        for (c, us) in &mut times {
                            let (block, reuse) = mode_of(*c);
                            let t = s.time_candidate(
                                a, b, route, fidelity, budget, block, reuse, copies,
                            )?;
                            if s.recoveries != recoveries {
                                return Err(TensorError::Shape(format!(
                                    "{c:?}: a tile was reset ({t:?})"
                                )));
                            }
                            match t {
                                Ok(t) => us.push(scores.map_or(t, |f| {
                                    let block = match block {
                                        tensor::BlockStream::Fixed(block) => block,
                                        _ => [0; 3],
                                    };
                                    f(block, reuse, t)
                                })),
                                Err(cause) => eprintln!(
                                    "TT_MATMUL_BLOCK=measured: one-tile-row {:?} on {units} units: \
                                     {c:?} did not capture, skipped: {cause}",
                                    q.tiles
                                ),
                            }
                        }
                    }
                    let median = |v: &[f64]| {
                        let mut v = v.to_vec();
                        v.sort_by(f64::total_cmp);
                        v[v.len() / 2]
                    };
                    Ok(times
                        .iter()
                        .filter(|(_, us)| !us.is_empty())
                        .map(|(c, us)| (*c, median(us)))
                        .collect::<tensor::ThinTrials>())
                };
                // An earlier build's fastest alone, where they take the times they took.
                if let Some(was) = &was {
                    let listed: Vec<_> = was.iter().map(|w| w.0).collect();
                    let now = time(&listed)?;
                    if crate::shortlist::holds(was, &now) {
                        return Ok((now, listed.len(), true));
                    }
                }
                Ok((time(&candidates)?, candidates.len(), false))
            })
        });
        let timed = timed.and_then(|r| r).and_then(|r| r);
        let counted = timed.as_ref().map_or((0, candidates.len() as u32), |t| {
            (t.0.len() as u32, (t.1 - t.0.len()) as u32)
        });
        let short = timed.as_ref().is_ok_and(|t| t.2);
        self.count_measured(timed.is_ok(), short, counted);
        match timed {
            Ok((timed, ..)) => {
                // A gate's scores are no card's times.
                if !short && (scores.is_none() || self.is_simulated()) {
                    tensor::note_thin_shortlist(&q, &candidates, &timed);
                }
                let mut ranked = timed.clone();
                ranked.sort_by(|x, y| x.1.total_cmp(&y.1));
                let choice = ranked.first().and_then(|t| t.0);
                let best: Vec<String> = ranked
                    .iter()
                    .take(5)
                    .map(|(c, us)| match c {
                        None => format!("unshared {us:.2}"),
                        Some(c) => format!("{c:?} {us:.2}"),
                    })
                    .collect();
                let by = if short { SHORT_BY } else { "" };
                eprintln!(
                    "TT_MATMUL_BLOCK=measured: {} rows of one tile row, {:?} on {units} units, \
                     {}us: {}",
                    q.m,
                    q.tiles,
                    by,
                    best.join("; ")
                );
                tensor::note_thin_measured(q, choice, timed);
            }
            Err(e) => {
                // Not silent: the product then runs unshared for the rest of the process.
                eprintln!(
                    "TT_MATMUL_BLOCK=measured: one-tile-row {:?} on {units} units not measured \
                     ({e}); it runs unshared",
                    q.tiles
                );
                tensor::note_thin_measured(q, None, Vec::new());
            }
        }
    }

    /// Under [`tensor::BlockStream::Measured`], time the candidates of `op(A) @ op(B)`'s question
    /// on `units` units the first time it is planned ([`tensor::block_stream_candidates`], `A`
    /// pulled from [`tile_op::reuse::AUTO_HOLDERS`] under [`tensor::Reuse::Auto`]), climb from
    /// each of the [`MEASURE_STARTS`] fastest one step at a time while a step gains
    /// [`MEASURE_GAIN`] ([`tensor::block_stream_neighbours`]), at most [`MEASURE_MOST`] timed,
    /// time the near ties again ([`MEASURE_TIE`], [`MEASURE_FINALISTS`], [`MEASURE_ROUNDS`]), and
    /// keep the one of least median for the process ([`tensor::measured_choice`]). Only in a capture, which is paused for it
    /// ([`Session::paused`]), and not in one applying a plan: its plan pass measured what it
    /// plans. An eager product runs `Auto`'s block ([`tensor::BlockStream::Measured`]). Not on ttsim, whose times say nothing (but see
    /// [`Session::probe_block_scores`]). A measurement that fails keeps `Auto`'s block.
    #[allow(clippy::too_many_arguments)]
    fn measure_product(
        &mut self,
        a: (&DramTensor, bool),
        b: (&DramTensor, bool),
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        mkn: [usize; 3],
        units: usize,
    ) {
        let transposed = [a.1, b.1];
        let Ok(Some(q)) =
            tensor::product_question(mkn, transposed, route, fidelity, units, self.pipeline)
        else {
            return;
        };
        if tensor::measured_choice(&q).is_some()
            || !self.batching
            || (self.block_scores.is_none() && self.is_simulated())
            || self.capture.as_ref().is_some_and(|c| c.planned)
        {
            return;
        }
        // Another card's thread may be timing the same product: its answer is this one's too.
        let _asking = tensor::ask(tensor::Question::Block(q));
        if tensor::measured_choice(&q).is_some() {
            return;
        }
        let _span = crate::startup::span(crate::startup::Stage::Measure);
        let pull = match self.reuse {
            tensor::Reuse::Off => None,
            tensor::Reuse::Auto => Some(tensor::Reuse::Pull {
                holders: crate::tile_op::reuse::AUTO_HOLDERS,
                b_holders: None,
            }),
            r => Some(r),
        };
        let candidates = tensor::block_stream_candidates(&q, pull);
        let Some(&first) = candidates.first() else {
            tensor::note_measured(q, None, None);
            return;
        };
        if !self.measurement {
            tensor::note_unanswered(tensor::Question::Block(q));
            tensor::note_measured(q, Some(first), None);
            return;
        }
        let scores = self.block_scores;
        // Unprofiled: the profile mode's stamping and syncs would be what is timed.
        let what = format!("the {:?} product's blocks", q.tiles);
        let mut counted = (0, 0);
        let was = tensor::shortlisted(&q, &candidates);
        let mut short = false;
        let most = MEASURE_MOST + was.as_ref().map_or(0, Vec::len);
        let timed = self.paused_to_measure(&what, |s| {
            s.unprofiled(|s| {
                // Copies enough that a candidate's trace runs ~[`MEASURE_SPAN_US`]: a small product's
                // differences are otherwise inside a replay's noise.
                // A run that fails on the card is named before it ends the measurement: its
                // recovery resets tiles, which makes every trace captured so far stale, so what
                // failed must not be lost (two builds ended so, unnamed, 2026-11-17 and -18).
                let named = |c: tensor::BlockChoice, e: TensorError| {
                    eprintln!(
                        "TT_MATMUL_BLOCK=measured: {:?} on {} units: candidate {:?} {:?} failed on \
                         the card, the measurement ends: {e}",
                        q.tiles, q.units, c.block, c.reuse
                    );
                    e
                };
                let kept = (s.block_stream, s.reuse);
                let recoveries = s.recoveries;
                s.block_stream = tensor::BlockStream::Fixed(first.block);
                let single = s
                    .set_operand_reuse(first.reuse)
                    .and_then(|()| s.replay_time(a, b, route, fidelity, budget, 1));
                s.block_stream = kept.0;
                s.set_operand_reuse(kept.1)?;
                let single = single.map_err(|e| named(first, e))?;
                if let (Err(cause), true) = (&single, s.recoveries != recoveries) {
                    return Err(named(
                        first,
                        TensorError::Shape(format!("a tile was reset: {cause}")),
                    ));
                }
                let copies = match single {
                    Ok(us) => {
                        ((MEASURE_SPAN_US / us).ceil() as usize).clamp(1, MEASURE_COPIES_MOST)
                    }
                    // Timed again below with the others, where a refusal is recorded.
                    Err(_) => 1,
                };
                // Each candidate, its score and its time, us.
                type Timed = Vec<(tensor::BlockChoice, f64, f64)>;
                let mut timed: Timed = Vec::new();
                // The candidates that did not capture, and why: skipped, not the measurement's
                // end. Which candidates a climb reaches depends on the times, so stopping at the
                // first that does not fit left a product on `Auto`'s block in some processes
                // and not others (the 1.7B's 128-row `down`: [2,2,3] for [2,12,3], 2026-11-17).
                let mut refused: Vec<(tensor::BlockChoice, String)> = Vec::new();
                let once = |s: &mut Self, c: tensor::BlockChoice| {
                    let fixed = tensor::BlockStream::Fixed(c.block);
                    let recoveries = s.recoveries;
                    let us = s
                        .time_candidate(a, b, route, fidelity, budget, fixed, c.reuse, copies)
                        .map_err(|e| named(c, e))?;
                    // A run that failed inside the capture comes back as one that did not
                    // capture, but its recovery reset tiles: a failure of the card, not a skip.
                    if let (Err(cause), true) = (&us, s.recoveries != recoveries) {
                        return Err(named(
                            c,
                            TensorError::Shape(format!("a tile was reset: {cause}")),
                        ));
                    }
                    Ok::<_, TensorError>(
                        us.map(|us| (scores.map_or(us, |f| f(c.block, c.reuse, us)), us)),
                    )
                };
                let mut time = |s: &mut Self, timed: &mut Timed, c: tensor::BlockChoice| {
                    if timed.len() + refused.len() >= most
                        || timed.iter().any(|(t, ..)| *t == c)
                        || refused.iter().any(|(t, _)| *t == c)
                    {
                        return Ok(());
                    }
                    match once(s, c)? {
                        Ok((score, us)) => timed.push((c, score, us)),
                        Err(cause) => refused.push((c, cause)),
                    }
                    Ok::<(), TensorError>(())
                };
                // The fastest first; equal scores in the order timed.
                let ranked = |timed: &[(tensor::BlockChoice, f64, f64)]| {
                    let mut r = timed.to_vec();
                    r.sort_by(|x, y| x.1.total_cmp(&y.1));
                    r
                };
                // An earlier build's fastest alone, where they take the times they took.
                if let Some(was) = &was {
                    for c in std::iter::once(first).chain(was.iter().map(|w| w.0)) {
                        time(s, &mut timed, c)?;
                    }
                    let now: Vec<_> = timed.iter().map(|t| (t.0, t.1)).collect();
                    short = crate::shortlist::holds(was, &now);
                }
                if !short {
                    for &c in &candidates {
                        time(s, &mut timed, c)?;
                    }
                }
                if timed.is_empty() {
                    let (c, cause) = &refused[0];
                    return Err(TensorError::Shape(format!(
                        "no candidate captured ({:?} did not: {cause})",
                        c.block
                    )));
                }
                // Climbs: from each of the fastest listed, one step at a time while a step gains. From
                // the fastest alone of a short list, which is what an earlier search's climbs led to.
                let climbs = if short { 1 } else { MEASURE_STARTS };
                let starts: Vec<_> = ranked(&timed).into_iter().take(climbs).collect();
                for mut at in starts {
                    loop {
                        let near = tensor::block_stream_neighbours(&q, at.0, pull);
                        for &n in &near {
                            time(s, &mut timed, n)?;
                        }
                        // This climb's own step: the fastest of its neighbours timed (another
                        // climb's peak is reached only by stepping there).
                        let Some(next) = timed
                            .iter()
                            .filter(|t| near.contains(&t.0))
                            .copied()
                            .min_by(|x, y| x.1.total_cmp(&y.1))
                        else {
                            break;
                        };
                        if next.1 >= at.1 * (1.0 - MEASURE_GAIN) {
                            break;
                        }
                        at = next;
                    }
                }
                // Near ties, timed again in interleaved rounds: the median of each one's scores.
                let ranked = ranked(&timed);
                let best = ranked[0];
                let mut finalists: Vec<(tensor::BlockChoice, Vec<f64>, Vec<f64>)> = ranked
                    .iter()
                    .take(MEASURE_FINALISTS)
                    .filter(|t| t.1 <= best.1 * (1.0 + MEASURE_TIE))
                    .map(|&(c, score, us)| (c, vec![score], vec![us]))
                    .collect();
                if finalists.len() > 1 {
                    for _ in 1..MEASURE_ROUNDS {
                        for (c, scored, us) in &mut finalists {
                            // It captured once; not again would be the session's fault.
                            let (score, t) = once(s, *c)?.map_err(|cause| {
                                TensorError::Shape(format!(
                                    "{:?} captured, then did not: {cause}",
                                    c.block
                                ))
                            })?;
                            scored.push(score);
                            us.push(t);
                        }
                    }
                }
                let median = |v: &[f64]| {
                    let mut v = v.to_vec();
                    v.sort_by(f64::total_cmp);
                    v[v.len() / 2]
                };
                let chosen = finalists
                    .iter()
                    .min_by(|x, y| median(&x.1).total_cmp(&median(&y.1)))
                    .expect("one finalist");
                for (i, (c, cause)) in refused.iter().enumerate() {
                    eprintln!(
                        "TT_MATMUL_BLOCK=measured: {:?} on {} units: candidate {} of {} that did \
                         not capture, skipped: {:?} {:?}: {cause}",
                        q.tiles,
                        q.units,
                        i + 1,
                        refused.len(),
                        c.block,
                        c.reuse
                    );
                }
                counted = (timed.len() as u32, refused.len() as u32);
                let by = if short { SHORT_BY } else { "" };
                // The fastest, so that two processes' choices can be told a tie from a fault.
                let best: Vec<String> = ranked
                    .iter()
                    .take(5)
                    .map(|(c, _, us)| format!("{:?} {:?} {us:.2}", c.block, c.reuse))
                    .collect();
                eprintln!(
                    "TT_MATMUL_BLOCK=measured: {:?} on {} units: {} candidates timed, {} skipped; \
                     {}{:?} {:?} chosen; the fastest, us: {}",
                    q.tiles,
                    q.units,
                    timed.len(),
                    refused.len(),
                    by,
                    chosen.0.block,
                    chosen.0.reuse,
                    best.join("; ")
                );
                // `Auto`'s own time, if it captured (it is the first listed).
                let auto = timed
                    .iter()
                    .find(|t| t.0 == first)
                    .map_or(f64::NAN, |t| t.2);
                if !short && (scores.is_none() || s.is_simulated()) {
                    let timed: Vec<_> = timed.iter().map(|t| (t.0, t.1)).collect();
                    tensor::note_shortlist(&q, &candidates, &timed);
                }
                tensor::note_trials(
                    q,
                    (
                        timed.iter().map(|t| (t.0, t.2)).collect(),
                        refused.iter().map(|r| r.0).collect(),
                    ),
                );
                Ok::<_, TensorError>((chosen.0, [auto, median(&chosen.2)]))
            })
        });
        let timed = timed.and_then(|r| r).and_then(|r| r);
        self.count_measured(timed.is_ok(), short, counted);
        tensor::note_measurement(q, first, timed);
    }

    /// Run `f` with the profile mode, or a bare profile, suspended: nothing `f` runs is stamped,
    /// synced op by op or attributed, so what `f` times is what an unprofiled build runs. A
    /// measured block choice ([`Session::measure_product`]) times replays: under the profile
    /// mode each replay paid its stamping and its drains, and the times chose blocks the default
    /// build never runs (2026-10-31, card 1: a 64-row `o` timed at 20.7 ms for `Auto`'s block
    /// and 2.3 ms for one of 8 units, where unprofiled it is 155 against 98 us on 64 units, runs
    /// `1793473164` and `1793472869`). What was stamped before `f` is drained into the profile
    /// first; each unit's stream starts empty after it. The firmware's own `profile` build stays.
    fn unprofiled<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> Result<R, TensorError> {
        if (self.profiler.is_none() && self.profiling.is_none())
            || PROBE_PROFILED_MEASUREMENT.load(std::sync::atomic::Ordering::SeqCst)
        {
            return Ok(f(self));
        }
        self.sync()?;
        for u in 0..self.units.len() {
            self.drain(u)?;
        }
        self.profile_collect();
        let trace_word = self.trace_word();
        let profiler = self.profiler.take();
        let profiling = self.profiling.take();
        let stamping = |s: &mut Self, on: bool| -> Result<(), TensorError> {
            let (buffer, bytes) = s.profile_buffer;
            let (roles, push, batches) = (
                s.profile_roles,
                profiler.as_ref().is_some_and(|p| p.options.push),
                profiler
                    .as_ref()
                    .is_some_and(|p| p.options.detail == crate::profile_mode::Detail::Pipeline),
            );
            let Session { dev, units, .. } = s;
            for unit in units.iter_mut() {
                let Some(r) = unit.resident.as_mut() else {
                    continue;
                };
                r.set_profiling(on);
                if on {
                    dev.configure_trace(r.window(), unit.tile, buffer, bytes)?;
                    r.set_profile_roles(roles);
                    r.set_profile_push(push);
                    r.set_profile_batches(batches);
                }
                if unit.mover.is_some() {
                    dev.write32(
                        r.window(),
                        unit.tile,
                        tt_isa::dm::TRACE,
                        if on { trace_word } else { 0 },
                    )?;
                    dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE_WINDOW, 0)?;
                }
            }
            Ok(())
        };
        let off = stamping(self, false);
        let out = off.map(|()| f(self));
        // What `f` queued finishes before stamping resumes, and every unit started meanwhile
        // stamps too.
        let synced = self.sync();
        let on = stamping(self, true);
        self.profiler = profiler;
        self.profiling = profiling;
        let out = out?;
        synced?;
        on?;
        Ok(out)
    }

    /// Run `f` with the capture in progress, if any, paused: what `f` runs is not captured, and
    /// the capture goes on after it as if `f` had not run. It keeps the capture's tensors
    /// ([`DramAlloc::suspend`]), what it planned in L1 ([`crate::l1::unnoted`]), the arena it
    /// plans in and its movers' arena; and moves the capture's relative barrier targets and
    /// generations past what `f` ran ([`trace::Capture::barriers_base`],
    /// [`trace::UnitCapture::generation_base`]). What `f` left on the tiles is forgotten, so the
    /// capture's own run sets again every descriptor and tile state its next op needs. Its stream
    /// is as without `f`, which a replay never runs (what the stream set, it still has), but for
    /// those settings: a unit that would have carried its tile state from an earlier op of the
    /// capture into its next one (one `f` ran on, the capture's op left idle) records a setup run
    /// there, redundant on replay (`step245`). Not in a
    /// capture applying a plan, whose L1 holds tensors between ops.
    fn paused<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> Result<R, TensorError> {
        self.paused_as(false, f)
    }

    /// Run `f`, a measurement inside a paused capture, with every program of the units' caches
    /// set aside, and put each back after it where it was, held and protected as it was: `f`'s
    /// traces find the room a capture that has nearly filled a cache leaves none of, and leave
    /// nothing of theirs between its programs. Before, a Qwen4 chunk's products were measured in
    /// the last few KB: up to 122 candidates did not capture, the captures were refused as
    /// scattered, and one for good (`1797769296`, `1797782126`, `1797782485`).
    ///
    /// Nothing may still run what is evicted: everything queued is waited for, before and after
    /// `f`, and a unit with a list left is refused by name. A unit whose cache was begun again
    /// meanwhile (its tile was reset) gets nothing back: what its captures named is gone with the
    /// cache's generation. `Err` outside: the capture may not have its programs, and must not
    /// go on.
    fn programs_aside<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> Result<R, TensorError> {
        if unrepaired(UNREPAIRED_ROOM) {
            return Ok(f(self));
        }
        self.idle_to_evict()?;
        let kept: Vec<(u64, Vec<crate::program_cache::Kept>)> = self
            .units
            .iter_mut()
            .map(|unit| {
                let kept = (unit.programs.generation(), unit.programs.programs());
                unit.programs.take_out();
                kept
            })
            .collect();
        // Nothing of a paused capture is in the caches to protect.
        let frames = std::mem::take(&mut self.paused_protected);
        let out = f(self);
        self.paused_protected = frames;
        self.idle_to_evict()?;
        let verify = cfg!(debug_assertions) || PROBE_VERIFY_ASIDE.load(Ordering::Relaxed);
        for (u, (generation, programs)) in kept.iter().enumerate() {
            let Session { dev, units, .. } = self;
            let unit = &mut units[u];
            if unit.programs.generation() != *generation {
                continue;
            }
            unit.programs.take_out();
            for p in programs {
                let placed = unit.programs.put_back(p).map_err(|e| {
                    TensorError::Shape(format!(
                        "unit {u}: the program at {:#x} cannot be put back after a measurement: \
                         {e:?}",
                        p.at
                    ))
                })?;
                if let crate::program_cache::Placed::Upload(at) = placed {
                    let w = unit.resident.as_ref().unwrap().window();
                    let bytes: Vec<u8> = p.words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    dev.l1_write(w, unit.tile, at, &bytes)?;
                }
            }
            unit.programs.unpin_all();
            let now = unit.programs.programs();
            let same = now == *programs;
            let mut wrong = (!same).then_some("the cache's list of them");
            if verify && same {
                for p in programs {
                    let w = unit.resident.as_ref().unwrap().window();
                    let mut bytes = vec![0u8; p.words.len() * 4];
                    dev.l1_read(w, unit.tile, p.at, &mut bytes)?;
                    let words = bytes
                        .chunks_exact(4)
                        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                    if !words.eq(p.words.iter().copied()) {
                        wrong = Some("their words in L1");
                    }
                }
                PROGRAMS_VERIFIED.fetch_add(programs.len() as u64, Ordering::Relaxed);
            }
            if let Some(what) = wrong {
                return Err(TensorError::Shape(format!(
                    "unit {u}: its programs put back after a measurement are not the ones set \
                     aside ({what})"
                )));
            }
        }
        Ok(out)
    }

    /// Count a measurement in the capture it paused ([`crate::startup::Measured`]): whether it
    /// answered, by an earlier build's shortlist or not, and its candidates timed and skipped.
    fn count_measured(&mut self, answered: bool, short: bool, (timed, skipped): (u32, u32)) {
        if let Some(c) = self.capture.as_mut() {
            c.measured.short += u32::from(answered && short);
            c.measured.products += u32::from(answered);
            c.measured.unmeasured += u32::from(!answered);
            c.measured.candidates += timed;
            c.measured.skipped += skipped;
        }
    }

    /// Wait for everything queued, so no unit can still run a program of its cache.
    fn idle_to_evict(&mut self) -> Result<(), TensorError> {
        self.sync()?;
        match self.units.iter().position(|u| !u.queued.is_empty()) {
            Some(u) => Err(TensorError::Shape(format!(
                "unit {u} still has lists queued: its programs cannot be set aside to measure"
            ))),
            None => Ok(()),
        }
    }

    /// [`Session::paused`] with the programs set aside ([`Session::programs_aside`]), `measured`
    /// what is. If they could not be put back the capture is refused at its end, by name.
    fn paused_to_measure<R>(
        &mut self,
        measured: &str,
        f: impl FnOnce(&mut Self) -> R,
    ) -> Result<R, TensorError> {
        let mut lost = None;
        let out = self.paused(|s| {
            s.programs_aside(f)
                .inspect_err(|e| lost = Some(e.to_string()))
        });
        if let (Some(why), Some(c)) = (lost, self.capture.as_mut()) {
            c.failed.get_or_insert_with(|| {
                format!("measuring {measured}: {why}; capture again, or pin the block choices")
            });
        }
        out.and_then(|r| r)
    }

    fn paused_as<R>(
        &mut self,
        movers_only: bool,
        f: impl FnOnce(&mut Self) -> R,
    ) -> Result<R, TensorError> {
        let Some(mut c) = self.capture.take() else {
            return Ok(f(self));
        };
        // A capture applying a plan pauses for data movement alone: a constant its plan pass would
        // have made, where an earlier process ran that pass ([`Session::keep_plan_as`]). What `f`
        // moves goes through the arena below the plan's region, and is no op or tensor of the
        // capture's. Anything else (a measurement's own captures) would run over the plan.
        if c.planned && !movers_only {
            self.capture = Some(c);
            return Err(TraceError::Capturing.into());
        }
        let planned = crate::graph::suspend_planned();
        let suspended = self.dram.as_mut().map(|d| d.alloc.suspend());
        let arena_end = crate::l1::arena().end;
        let ring_end = crate::l1::set_ring_end(None);
        let mover_arena = self.mover_arena;
        // What `f` captures ends with captures of its own, and begins them with the program
        // meters afresh: the paused capture's are put back after it.
        let (cleared, uncleared) = (self.cleared.clone(), self.uncleared);
        let scattered = self.scattered.clone();
        let meters = program_meters_take();
        let barriers = self.barriers;
        let generations: Vec<Option<u32>> = self
            .units
            .iter()
            .map(|u| u.resident.as_ref().map(|r| r.generation()))
            .collect();
        let protected = self
            .units
            .iter()
            .zip(&c.units)
            .map(|(unit, uc)| {
                let generation = unit.programs.generation();
                uc.held_programs
                    .iter()
                    .filter(|&&(g, _)| g == generation)
                    .map(|&(_, at)| at)
                    .collect()
            })
            .collect();
        self.paused_protected.push(protected);
        let restored = self.set_mover_arena(tt_isa::l1::DATA);
        let out = restored.map(|()| crate::l1::unnoted(|| f(self)));
        self.paused_protected.pop();
        (self.cleared, self.uncleared) = (cleared, uncleared);
        self.scattered = scattered;
        program_meters_put(meters);
        if let (Some(d), Some(s)) = (self.dram.as_mut(), suspended) {
            d.alloc.resume(s);
        }
        crate::l1::set_arena_end(arena_end);
        crate::l1::set_ring_end(ring_end);
        let restored = self.set_mover_arena(mover_arena);
        let rebase = !PROBE_PAUSE_UNREBASED.load(std::sync::atomic::Ordering::Relaxed);
        if rebase {
            c.barriers_base = c
                .barriers_base
                .wrapping_add(self.barriers.wrapping_sub(barriers));
        }
        for ((unit, uc), before) in self.units.iter_mut().zip(&mut c.units).zip(generations) {
            if let (Some(r), Some(before), true) = (unit.resident.as_mut(), before, rebase) {
                uc.generation_base = uc
                    .generation_base
                    .wrapping_add(r.generation().wrapping_sub(before));
            }
            if let (Some(r), false) = (unit.resident.as_mut(), movers_only) {
                r.forget_tile_state();
                let _ = r.take_setup_run();
            }
        }
        crate::graph::resume_planned(planned);
        self.capture = Some(c);
        restored?;
        out
    }

    /// Whether the units of a product of 2-D blocks that read the same strip of `A` share its
    /// reads ([`tensor::Reuse`], `tile_op::reuse`): a few holders read it from GDDR and the
    /// others copy it from their L1. Bit for bit the unshared product. The copies read the
    /// session's own tiles' arena (`DATA`, or a capture's `TRACE_ARENA`), so turning it on lets
    /// every mover's `op::READ_L1` read there ([`crate::dm::L1Writes::reads`]) and lets none
    /// write there; a planned capture's write window leaves it. `TT_OPERAND_REUSE` at open;
    /// [`tensor::Reuse::Auto`] by default.
    pub fn set_operand_reuse(&mut self, reuse: tensor::Reuse) -> Result<(), TensorError> {
        let listed = tt_isa::l1::LISTED;
        let tiles = self
            .units
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        // A multicast writes its readers' slots wherever the op's arena placed them.
        let window = match reuse {
            tensor::Reuse::Multicast { .. } => listed.base..listed.end,
            _ => self.l1_writes.window.clone(),
        };
        self.set_l1_writes(crate::dm::L1Writes {
            tiles,
            reads: match reuse {
                tensor::Reuse::Off => 0..0,
                _ => listed.base..listed.end,
            },
            window,
        })?;
        self.reuse = reuse;
        Ok(())
    }

    /// The tiles of a product's first `units` units, where it shares its reads
    /// ([`Session::set_operand_reuse`]) and the movers may copy from each other's arena; empty
    /// otherwise.
    fn reuse_tiles(&self, units: usize) -> Vec<(u8, u8)> {
        if self.reuse == tensor::Reuse::Off || self.l1_writes.reads.is_empty() {
            return Vec::new();
        }
        self.units[..units.min(self.units.len())]
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect()
    }

    /// Whether a captured one-row product with a packed `A` and its `K` whole puts its first
    /// columns on units idle since the last such product (or since the last they took part in,
    /// [`Session::set_prefetch_anchor`]), each reading its columns' `B` as soon as that product
    /// is done -- under the ops between the two -- and the product then reading
    /// only `A` there (on by default; `tile_op::matmul::Plan::push_prefetched_jobs`). Only in a
    /// capture, whose streams show which units ran nothing in between. Off, every column is read
    /// by the product: the gates compare the two.
    pub fn set_weight_prefetch(&mut self, on: bool) {
        self.weight_prefetch = on;
    }

    /// The most idle units one product's weight prefetch takes ([`Session::set_weight_prefetch`]):
    /// [`PREFETCH_UNITS`] by default, `TT_PREFETCH_UNITS=<n>` at open; 0 takes none.
    pub fn set_prefetch_units(&mut self, units: usize) {
        self.prefetch_units = units;
    }

    /// Whether [`Session::set_weight_prefetch`] also takes a product whose `K` is streamed
    /// ([`Session::set_streamed_k`]; a decode step's `down`): each idle unit takes a column and
    /// reads its first two chunks' `B` ahead, the rest in the job (on by default;
    /// `TT_STREAM_PREFETCH=0` turns it off).
    pub fn set_stream_prefetch(&mut self, on: bool) {
        self.stream_prefetch = on;
    }

    /// The most idle units a streamed product's prefetch takes ([`Session::set_stream_prefetch`];
    /// [`Session::set_prefetch_units`] is a whole-`K` product's): [`PREFETCH_UNITS`] by default,
    /// `TT_STREAM_PREFETCH_UNITS=<n>` at open.
    pub fn set_stream_prefetch_units(&mut self, units: usize) {
        self.stream_prefetch_units = units;
    }

    /// Whether, in a capture, the units a one-row product with a packed `A` runs on read their
    /// first job's `B` ahead too, as soon as the last such product is done and under the ops
    /// between (on by default; `TT_BUSY_PREFETCH=0` turns it off;
    /// `docs/guide/matmul.md`). A unit does where every op it ran since planned `DATA` below that `B`'s ring (at
    /// the arena's end, `matmul::plan_layout_packed_a`): its reads are a prefetch
    /// (`record::GATHER_PREFETCH`), which those ops' drains leave in flight, and the job waits for
    /// them before its kernel (`tensor::BUSY_PREFETCH`). Off, those units read `B` in the job.
    pub fn set_busy_prefetch(&mut self, on: bool) {
        self.busy_prefetch = on;
    }

    /// Give every B mover the read-ahead cap [`prefetch_cap`] says for the layouts in use.
    fn push_prefetch_cap(&mut self) -> Result<(), TensorError> {
        let cap = prefetch_cap(self.column_weights).unwrap_or(tt_isa::dm::PREFETCH_CAP_DEFAULT);
        let Session { dev, units, .. } = self;
        for unit in units.iter() {
            if let (Some(b), Some(r)) = (unit.mover.as_ref(), unit.resident.as_ref()) {
                b.set_prefetch_cap(dev, r.window(), cap)?;
            }
        }
        Ok(())
    }

    /// Whether, in a capture, a unit's `BUSY_PREFETCH` list that lands right after its arrival at
    /// a product's barrier ([`Session::set_busy_prefetch`]) moves to just before it, so the unit
    /// reads the next product's `B` as soon as its own share is done, in the product's tail, and
    /// not when its slowest unit is (on by default; `TT_READ_AHEAD_EARLY=0` turns it off;
    /// `docs/learnings/dataflow-compiler.md`, H4). B pumps the list's reads while it waits at the barrier. Its own share has
    /// landed by then (each pair ends with NC done), so it moves only where no other unit of the
    /// product touches the L1 the list's reads land in (`barriers::others_touch_l1`).
    pub fn set_read_ahead_early(&mut self, on: bool) {
        self.read_ahead_early = on;
    }

    /// Whether, in a capture and with [`Session::set_read_ahead_early`] on, an idle unit's
    /// `PREFETCH` list (`tensor::PREFETCH`, its anchor's wait before it) moves to just before the
    /// unit's arrival at its anchor product's barrier, as a busy unit's does, where no other unit
    /// of that product touches the L1 its reads land in (off by default; `TT_IDLE_AHEAD_EARLY=1`
    /// at open; `docs/learnings/failed-approaches.md`). Its reads are a pumped prefetch
    /// (`record::GATHER_PREFETCH`), which B issues while it waits at the barrier, and the job waits
    /// for them before its kernel, so the list does not hold the barrier. Not faster: a 1.7B step
    /// 10.93 / 12.11 -> 11.24 / 12.30 ms at 32 / 256 tokens on card 1 (ABBA `1793338877`-
    /// `1793345003`), its reads moved from under the small ops, which had the room, into the
    /// anchor's tail, which the product's own units and the busy units' lists already read in.
    pub fn set_idle_ahead_early(&mut self, on: bool) {
        self.idle_ahead_early = on;
    }

    /// Whether a residency region with too little room at `DATA`'s top goes above `DATA`, to the
    /// top of the trace arena (`tt_isa::l1::TRACE_ARENA`: `DATA`, the 88 KiB the mailboxes left and
    /// the program slots, which a trace's kernels never run from;
    /// `docs/guide/l1-residency.md`): on by default, `TT_TRACE_ARENA=0`
    /// at open turns it off. A region at `DATA`'s top takes no more than leaves every op's layout
    /// (`crate::residency::cap`), so a model whose products' blocks reach `DATA`'s top (Inkling 2
    /// Mini, `K` = 2304) kept none; above `DATA` the region narrows no op, every layout planned in
    /// `DATA` as outside a capture, so the bits are the same. A model with room for the whole
    /// region at `DATA`'s top keeps it there (`docs/guide/l1-residency.md`). Cached residency
    /// plans are dropped: they hold each op's layout.
    pub fn set_trace_arena(&mut self, on: bool) {
        self.trace_arena = on;
        self.plans.clear();
        self.planned_base = None;
    }

    /// Whether the math role runs its long programs as fused `.ttinsn` code (on by default,
    /// `TT_TTINSN=0` at open turns it off; `docs/guide/kernel-fusion.md`): a program of [`FUSE_MIN_WORDS`] pushed words
    /// or more is placed in the program cache as RISC-V code that pushes its words by executing
    /// them (`crate::code::Code::fused`, validated and run on the host against the program's own
    /// expansion first), and the runner calls it instead of reading and storing each word (1.19
    /// cycles a word against 3.31 on silicon). A program with no fused form is pushed as before.
    /// The same words reach the coprocessor either way. For the kernels placed from now on; a
    /// capture keeps the form it was captured with.
    pub fn set_ttinsn(&mut self, on: bool) {
        self.ttinsn = on;
    }

    /// [`Session::set_ttinsn`].
    pub fn ttinsn(&self) -> bool {
        self.ttinsn
    }

    /// Whether captures begun from now deal the ops between two products from a hashed start
    /// unit rather than unit 0 (`Session::deal_start`, `docs/guide/traced-execution.md`). Off by
    /// default: a capture refused with [`TraceError::ProgramsCrowded`] (its own programs fill a
    /// unit's program cache, unit 0's in practice) is taken again with it on
    /// (`burn_tt::TracedInference`'s captures do). On, a trace's programs spread over its units,
    /// at a cost in step time where they fit anyway: Qwen4 decode on two cards +0.58% (ABBA
    /// `1797380944`-`1797382409`), its streamed and busy weight prefetch losing units the moved ops
    /// now sit on. Bits are unchanged either way.
    pub fn set_spread_capture(&mut self, on: bool) {
        self.spread_capture = on;
        self.spread_by_plan = false;
    }

    /// [`Session::set_spread_capture`].
    pub fn spread_capture(&self) -> bool {
        self.spread_capture
    }

    /// Wait for everything queued, then evict from every unit's program cache all it holds, the
    /// programs live traces hold too: each trace's replay puts its own back where it names them
    /// (`ProgramCache::restore`). What a capture refused with [`TraceError::ProgramsScattered`]
    /// is taken again after, so its programs pack from the cache's base. Refused while a capture
    /// is open.
    pub fn clear_unprotected_programs(&mut self) -> Result<(), TensorError> {
        self.clear_programs_of((0..self.units.len()).collect())
    }

    /// [`Session::clear_unprotected_programs`] on the units alone that refused a capture as scattered
    /// since the last one that was kept; whether there were any. The capture taken again then finds
    /// on every other unit the programs it shares with live traces where they lie: cleared too, they
    /// were packed elsewhere, and two traces replayed in turn put them back at every replay, on 120
    /// units for one that had no room (Qwen4's round and guesses at 131,072 positions).
    pub fn clear_scattered_programs(&mut self) -> Result<bool, TensorError> {
        let units = self.scattered.clone();
        let any = !units.is_empty();
        if any {
            self.clear_programs_of(units)?;
        }
        Ok(any)
    }

    fn clear_programs_of(
        &mut self,
        units: std::collections::BTreeSet<usize>,
    ) -> Result<(), TensorError> {
        if self.capture.is_some() {
            return Err(TraceError::Capturing.into());
        }
        self.sync()?;
        for &u in &units {
            let programs = &mut self.units[u].programs;
            programs.unpin_all();
            programs.clear_unprotected();
        }
        self.cleared = units;
        Ok(())
    }

    /// A gate's tool, never for use: wait for everything queued, then forget every unit's program
    /// cache (nothing held: no trace may be alive), so the next programs are placed from the
    /// region's start again, over the words of the ones before. What a gate needs to make a fused
    /// program run at an address another one's code was run from (`docs/guide/kernel-fusion.md`:
    /// the runner invalidates its instruction cache first).
    #[doc(hidden)]
    pub fn probe_forget_programs(&mut self) -> Result<(), RunError> {
        self.sync_run()?;
        for unit in &mut self.units {
            unit.programs.unpin_all();
            unit.programs.clear();
        }
        Ok(())
    }

    /// Where, in a capture, each unit starts reading a product's weights ahead of it
    /// ([`Session::set_weight_prefetch`], [`Session::set_busy_prefetch`]): after the last
    /// weight-streaming product ([`PrefetchAnchor::Last`]), or after the last one the unit itself
    /// took part in ([`PrefetchAnchor::Own`], the default), so a unit that sat out the last one
    /// reads under it and the ops before it too (`TT_PREFETCH_ANCHOR=last|own-oldest` at open;
    /// `docs/guide/matmul.md`). Placement only:
    /// a busy unit's list moves no earlier than every op after it planned `DATA` below its ring,
    /// and no `B` the capture allocated or wrote is read ahead, so the bits are the same. Cached
    /// residency plans are dropped: they hold each op's layout.
    pub fn set_prefetch_anchor(&mut self, anchor: PrefetchAnchor) {
        self.anchor_mode = anchor;
        self.plans.clear();
        self.planned_base = None;
    }

    /// Keep `bytes` at the top of each unit's `DATA` arena for a persistent region in every capture
    /// from now on (0, the default, keeps none; `TT_L1_REGION=<bytes>` sets it at open;
    /// `docs/guide/l1-residency.md`). A capture's ops plan below it
    /// ([`crate::l1::arena`]), and one that planned into it, or did not plan its layout while
    /// captured, is refused ([`TraceError::IntoRegion`]). Ops outside a capture use the whole
    /// arena. The region is rounded up to whole 64-byte units.
    pub fn set_l1_region(&mut self, bytes: u64) {
        self.l1_region = bytes;
        self.plans.clear();
        self.planned_base = None;
    }

    /// How a residency plan delivers a row an op reads whole on many units
    /// ([`crate::residency::Rows`]; `TT_RESIDENCY_ROWS=gddr|mcast|held:<h>` at open, default
    /// `held:2`, `docs/guide/l1-residency.md`). For the plans made from now on.
    pub fn set_residency_rows(&mut self, rows: crate::residency::Rows) {
        self.residency_rows = rows;
        self.plans.clear();
        self.planned_base = None;
    }

    /// Whether a residency plan drops the writes of the tensors its graph makes and never reads
    /// ([`crate::residency::Plan::dropped`]; on by default, `TT_RESIDENCY_DROP=0` at open turns it
    /// off, `docs/guide/l1-residency.md`). For the plans made from now on.
    pub fn set_residency_drop(&mut self, drop: bool) {
        self.residency_drop = drop;
        self.plans.clear();
        self.planned_base = None;
    }

    /// Let the next captures reuse their own tensors' GDDR (`docs/guide/l1-residency.md`):
    /// a tensor made during a capture (not uploaded or written by the host) and freed during it
    /// gives its slots to the capture's later allocations, instead of the trace holding every
    /// intermediate until it is released. Safe on the card because every captured op ends in a
    /// barrier counting every earlier one, on more than one unit (with one unit it does nothing).
    /// Off by default (`TT_CAPTURE_REUSE=1` turns it on). A capture that reuses is planned for L1
    /// residency as one that does not: the planner finds the tensor an address held at each op
    /// (`crate::residency::Index`, G2).
    /// Whether traces captured from here on keep their programs in GDDR, so a replay's B movers
    /// put back what another trace evicted (on by default; `TT_MOVER_RESTORE=0` off, when the
    /// host writes them back over PCIe with the card idle, about 8 ms a MB on 120 units).
    /// Roadmap item 1a.
    /// Cut every trace stored from now on into pieces of at most `bytes` (whole 64-entry chunks of a
    /// stream; a section or a program never cut), each on whichever channel has room, from the
    /// unit's own on: what a stream that does not fit one region on its channel gets anyway
    /// (`Session::place_pieces`). `None`, the default: one region where one fits. Dev-facing.
    #[doc(hidden)]
    pub fn set_trace_piece_bytes(&mut self, bytes: Option<u64>) {
        self.trace_piece_bytes = bytes;
    }

    pub fn set_mover_restore(&mut self, on: bool) {
        self.mover_restore = on;
    }

    /// [`Session::set_mover_restore`].
    pub fn mover_restore(&self) -> bool {
        self.mover_restore
    }

    /// Whether a capture whose own programs fill a unit's program cache begins a program segment
    /// there instead of being refused with [`TraceError::ProgramsCrowded`] (on by default;
    /// `docs/guide/traced-execution.md`). The programs it held on the unit become
    /// evictable, and its stream copies back, by the unit's B mover from the trace's program
    /// store in GDDR, each program it runs from there on that a replay will not have left in the
    /// cache (`trace::UnitCapture::program_segments`). A trace whose programs fit is captured as
    /// before, entry for entry. Off, such a capture is refused as before, and burn-tt takes it
    /// again with its small ops spread (`Session::set_spread_capture`).
    pub fn set_program_segments(&mut self, on: bool) {
        self.program_segments = on;
    }

    /// [`Session::set_program_segments`].
    pub fn program_segments(&self) -> bool {
        self.program_segments
    }

    pub fn set_capture_reuse(&mut self, on: bool) {
        self.capture_reuse = on;
    }

    /// [`Session::set_capture_reuse`].
    pub fn capture_reuse(&self) -> bool {
        self.capture_reuse
    }

    /// Whether the next capture reuses: asked for, and ordered by the barrier every captured op
    /// ends in, which one unit does not have.
    fn reuses_captures(&self) -> bool {
        self.capture_reuse && self.units.len() > 1
    }

    /// Plan captures for L1 residency from now on, in a region of at most `bytes` a unit (0 turns
    /// it off; on at open with [`RESIDENCY_REGION`] unless `TT_RESIDENCY=0`;
    /// `docs/guide/l1-residency.md`). A plan pass
    /// ([`Session::begin_trace_plan_pass`]) then ends by planning which of its tensors could live
    /// in a region at the top of each unit's arena (`crate::residency`), for
    /// [`Session::begin_trace_planned`] to apply to a capture of the same graph. The planned
    /// capture keeps what its plan uses, no more than leaves every op laid out as in the plan
    /// pass (`crate::residency::cap`), nor than `bytes`.
    pub fn set_residency(&mut self, bytes: u64) {
        self.residency_region = bytes;
        self.plans.clear();
        self.planned_base = None;
        if bytes == 0 {
            self.last_plan = None;
        }
    }

    /// Whether both residency passes keep the whole [`Session::set_residency`] region, as before
    /// the region was sized by its plan (`TT_RESIDENCY_REGION=<bytes>` at open;
    /// `docs/guide/l1-residency.md`). For measurement: a region past
    /// `crate::residency::cap` narrows the ops of both passes alike.
    pub fn set_residency_fixed(&mut self, fixed: bool) {
        self.residency_fixed = fixed;
        self.plans.clear();
        self.planned_base = None;
    }

    /// Make the next planned captures keep `bytes` a unit (at least what their plan uses) instead
    /// of what their plan uses: a gate's negative control, a region past
    /// `crate::residency::cap` laying the planned capture's ops out unlike its plan pass's. `None`
    /// restores the plan's own. Dev-facing.
    #[doc(hidden)]
    pub fn probe_planned_region(&mut self, bytes: Option<u64>) {
        self.probe_planned_region = bytes;
        self.plans.clear();
        self.planned_base = None;
    }

    /// How many captures this session has begun, refused ones included. Dev-facing: a gate
    /// counting what a build captured ([`Session::begin_trace_cached`]).
    #[doc(hidden)]
    pub fn probe_captures(&self) -> u64 {
        self.captures
    }

    /// Begin a capture that applies the plan the last capture made (`Session::set_residency`):
    /// the same ops, run again, each list rewritten so the plan's resident tensors move between
    /// units' L1 and never through GDDR (`crate::residency::Applied`). `false`, beginning nothing,
    /// if there is no plan, or nothing in it is resident. Its [`Session::end_trace`] refuses a
    /// capture whose ops are not its plan's ([`TraceError::Planned`]).
    pub fn begin_trace_planned(&mut self) -> Result<bool, TensorError> {
        let Some(applied) = self.last_plan.take() else {
            return Ok(false);
        };
        self.begin_applied(applied, None)
    }

    /// [`Session::begin_trace_planned`], and if the capture is its plan's, the plan kept under
    /// `key` for [`Session::begin_trace_cached`]. `key` names the graph: the caller's, with
    /// whatever shapes it depends on (`docs/guide/l1-residency.md`).
    pub fn begin_trace_planned_as(&mut self, key: u64) -> Result<bool, TensorError> {
        let Some(applied) = self.last_plan.take() else {
            if let Some((store, name)) = self.stored_plan(key) {
                store.write_none(&name);
            }
            return Ok(false);
        };
        self.begin_applied(applied, Some(key))
    }

    /// Begin a capture that applies the plan kept under `key` ([`Session::begin_trace_planned_as`]),
    /// with no plan pass: one capture, not two. `false`, beginning nothing, if none is kept, as
    /// none is after the residency settings change. Its [`Session::end_trace`] refuses a capture
    /// whose ops are not the plan's ([`TraceError::Planned`]) and forgets the plan; the caller
    /// then captures a plan pass and a planned capture as without one.
    pub fn begin_trace_cached(&mut self, key: u64) -> Result<bool, TensorError> {
        if self.residency_region == 0 {
            return Ok(false);
        }
        if !self.has_plan(key) {
            return Ok(false);
        }
        let applied = self.plans[&key].clone();
        self.begin_applied(applied, Some(key))
    }

    /// Keep the plan captured under `key` ([`Session::begin_trace_planned_as`]) for later processes
    /// too, as `name`, and look for one there where this process has none
    /// ([`Session::begin_trace_cached`]; `crate::plan_store`). `name` is the graph's: the same in
    /// every process, and another for another graph, whose capture would only refuse this one's
    /// plan. Nothing is read or kept without a store ([`Session::set_plan_store`]).
    pub fn keep_plan_as(&mut self, key: u64, name: &str) {
        self.plan_names.insert(key, name.into());
    }

    /// Keep named plans in `store`, or nowhere. On silicon a session opens with the cache root's
    /// (`crate::cache`), named by its build, knobs and firmware; on the simulator with none.
    pub fn set_plan_store(&mut self, store: Option<crate::plan_store::PlanStore>) {
        self.plan_store = store;
    }

    /// The store and the file's name of the plan captured under `key`, if it is kept
    /// ([`Session::keep_plan_as`]): the caller's name, and the settings that plan one graph
    /// differently, each a setter's, not a knob in the store's fingerprint.
    fn stored_plan(&self, key: u64) -> Option<(crate::plan_store::PlanStore, String)> {
        let store = self.plan_store.clone()?;
        let name = self.plan_names.get(&key)?;
        if self.probe_planned_region.is_some() {
            return None;
        }
        let settings = format!(
            "{} {} {:?} {} {} {:?} {:?}",
            self.residency_region,
            self.residency_fixed,
            self.residency_rows,
            self.residency_drop,
            self.trace_arena,
            self.l1_region_base(),
            self.units
                .iter()
                .map(|u| (u.tile.x(), u.tile.y()))
                .collect::<Vec<_>>(),
        );
        let name = crate::cache::Fingerprint::new("plan", crate::plan_store::PLANS_VERSION)
            .with_str(name)
            .with_str(&settings);
        Some((store, name.hex()))
    }

    /// Why the planned capture open stopped applying its plan, if it did: it queues no op more,
    /// and its [`Session::end_trace`] refuses it ([`TraceError::Planned`]).
    pub fn plan_stopped(&self) -> Option<&str> {
        self.capture
            .as_ref()
            .filter(|c| c.planned)
            .and_then(|c| c.plan_mismatch.as_deref())
    }

    /// In a planned capture, whether an op of `steps` on the first unit that moves no tensor (a
    /// mesh exchange's signals) is its plan's next op. Where it is not, the plan stops here, as it
    /// would were the op queued ([`Session::plan_stopped`]): for a caller that must know before it
    /// does what cannot be taken back (the mesh, before loading its senders). `true` outside one.
    pub(crate) fn plan_takes_signal(&mut self, steps: Vec<Step>) -> bool {
        let Some(c) = self.capture.as_mut().filter(|c| c.planned) else {
            return true;
        };
        let Some(applied) = c.applied.as_ref() else {
            return c.plan_mismatch.is_none();
        };
        let k = c.ops.len();
        let takes = applied.shapes.get(k) == Some(&shape_of(&[steps]))
            && applied
                .graph
                .ops
                .get(k)
                .is_some_and(|o| o.tensors.is_empty());
        if !takes {
            c.plan_mismatch = Some(format!("op {k} is laid out unlike the plan pass's"));
            c.applied = None;
        }
        takes
    }

    /// Whether [`Session::begin_trace_cached`] would apply a plan kept under `key`, by this process
    /// or, where it is named ([`Session::keep_plan_as`]), by an earlier one, read here. An earlier
    /// one's whose captures dealt their small ops spread turns that on, as the refusal that made
    /// them so did there ([`Session::set_spread_capture`]).
    pub fn has_plan(&mut self, key: u64) -> bool {
        if self.residency_region == 0 {
            return false;
        }
        if self.plans.contains_key(&key) {
            return true;
        }
        let kept = self
            .stored_plan(key)
            .and_then(|(store, name)| store.read(&name));
        let Some(kept) = kept else {
            return false;
        };
        if kept.spread && !self.spread_capture {
            self.spread_capture = true;
            self.spread_by_plan = true;
        }
        self.plans.insert(key, kept.applied);
        true
    }

    /// Whether `key` has no plan and that is no loss: its plan pass found none, or its plans are
    /// kept in this process alone, whose own plan pass would have left one.
    pub(crate) fn plans_nothing(&self, key: u64) -> bool {
        self.stored_plan(key)
            .is_none_or(|(store, name)| store.is_none(&name))
    }

    /// Give up the plan [`Session::has_plan`] found for `key`, in this process.
    pub(crate) fn drop_plan(&mut self, key: u64) {
        self.plans.remove(&key);
        if std::mem::take(&mut self.spread_by_plan) {
            self.spread_capture = false;
        }
    }

    /// Begin a capture applying `applied`, cached under `key` if it holds.
    fn begin_applied(
        &mut self,
        applied: std::sync::Arc<crate::residency::Applied>,
        key: Option<u64>,
    ) -> Result<bool, TensorError> {
        // The region its plan sized (`plan_of`), whatever this session would keep now: an op the
        // region changed is laid out unlike the plan pass's, and refused by its shape.
        let base = applied.region_base;
        self.lend = None;
        if self.scratch_sharing && self.outlived.1 < OUTLIVED_CAPTURES {
            let tensors = applied.graph.tensors.iter().enumerate();
            let told = PROBE_SHARE_OUTPUTS.load(Ordering::Relaxed) == 0;
            // What the other card reads or writes as well: it may still when the capture ends.
            let outlive = tensors.filter(|(_, t)| told && (!t.internal || t.agent));
            let outlive = outlive.map(|(i, _)| i);
            self.lend = Some(outlive.chain(self.outlived.0.iter().copied()).collect());
        }
        self.begin_capture(Some(base), false)?;
        let writes = crate::dm::L1Writes {
            tiles: self
                .units
                .iter()
                .map(|u| (u.tile.x(), u.tile.y()))
                .collect(),
            window: base..region_top_of(base),
            reads: self.l1_writes.reads.clone(),
        };
        self.set_l1_writes(writes)?;
        crate::graph::enter_planned(applied.decisions.clone());
        let c = self.capture.as_mut().expect("begun above");
        c.applied = Some(applied);
        c.planned = true;
        c.plan_key = key;
        Ok(true)
    }

    /// The L2 graph of the last plan pass ([`crate::graph`], G0), if one ran.
    pub fn last_graph(&self) -> Option<std::sync::Arc<crate::graph::Graph>> {
        self.last_graph.clone()
    }

    /// The residency plan of capture `c`, ending, with `allocs` its tensors: every whole-move use
    /// given an L1 path, in the region the capture kept. `None` if nothing would be resident.
    fn plan_of(
        &self,
        c: &trace::Capture,
        allocs: &[tensor::Placement],
    ) -> Option<std::sync::Arc<crate::residency::Applied>> {
        use crate::residency::{Applied, Graph, Plan};
        let end = tt_isa::l1::DATA.end;
        // An op that did not plan its layout while captured cannot be shown to stay below a
        // region (`TraceError::IntoRegion`).
        if c.ops.iter().any(|o| o.l1_top == 0) {
            return None;
        }
        let g = crate::startup::timed(crate::startup::Stage::ResidencyGraph, || {
            Graph::from_capture(c, allocs)
        });
        // The region takes at most what leaves every op laid out as here (`cap`), nor more than
        // `residency_region` (`docs/guide/l1-residency.md`). A pass that kept one (an
        // earlier plan's, a fixed one, `TT_L1_REGION`) plans in what it kept, every op already
        // below it. Where the room at `DATA`'s top is less than `residency_region`, the region goes
        // above `DATA` instead (the trace arena, `Session::set_trace_arena`), where it narrows
        // nothing: a model whose products' blocks reach `DATA`'s top keeps one there. A model with
        // the room keeps its region at `DATA`'s top, its layouts and programs as before (above
        // `DATA` the 1.7B measured the same, within its prefill's spread from process to process;
        // `docs/guide/l1-residency.md`).
        let (end, budget) = match c.region_base {
            Some(kept) => (region_top_of(kept), region_top_of(kept) - kept),
            None => {
                let in_data = crate::residency::cap(&g, end).min(self.residency_region);
                let above = self
                    .residency_region
                    .min(tt_isa::l1::TRACE_ARENA.end - tt_isa::l1::DATA.end);
                if self.trace_arena && in_data < self.residency_region && above > in_data {
                    (tt_isa::l1::TRACE_ARENA.end, above)
                } else {
                    (end, in_data)
                }
            }
        };
        let kept = c.region_base.unwrap_or(end);
        // A row its readers take whole on many units goes as `residency_rows` says: held by a few
        // of them by default, since every producer multicasting it to all of them serializes
        // (`docs/guide/l1-residency.md`).
        let mut plan = crate::startup::timed(crate::startup::Stage::Rows, || {
            Plan::make_rows(&g, budget, self.residency_rows, |_, u| u.plain)
        });
        if !self.residency_drop {
            plan.dropped.clear();
        }
        if crate::residency::probing() {
            crate::residency::keep(g.clone(), plan.clone());
        }
        plan.check(&g).ok()?;
        // The planned capture keeps the whole budget, not only what the plan uses: every op is
        // laid out as here either way, and a model's traces then share one arena end, so their
        // programs, which name addresses planned in it, are one set in the program cache. Kept to
        // what each plan used, each trace's were its own, and a model on 12 tiles filled the
        // cache (`docs/guide/l1-residency.md`).
        let region = self
            .probe_planned_region
            .map_or(budget, |r| r.max(plan.region))
            .next_multiple_of(crate::residency::ALIGN);
        // Above `DATA`, the region never reaches into it.
        let floor = if end > tt_isa::l1::DATA.end {
            tt_isa::l1::DATA.end
        } else {
            tt_isa::l1::DATA.base
        };
        let base = kept.min(end - region.min(end - floor));
        let shapes = c.ops.iter().map(|o| o.shape).collect();
        let coords = self
            .units
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        Applied::new(g, plan, shapes, base, coords).map(std::sync::Arc::new)
    }

    /// Change the plan the next [`Session::begin_trace_planned`] applies, unchecked: a gate's
    /// negative control (a slot reused while what it held is still to be read). `false` without
    /// one. Dev-facing.
    #[doc(hidden)]
    pub fn probe_mutate_plan(
        &mut self,
        f: impl FnOnce(&crate::residency::Graph, &mut crate::residency::Plan),
    ) -> bool {
        // What a gate changes is not what this graph plans: never a later process's.
        self.plan_store = None;
        let Some(applied) = self.last_plan.as_mut() else {
            return false;
        };
        let a = std::sync::Arc::make_mut(applied);
        f(&a.graph, &mut a.plan);
        a.forget_touches();
        true
    }

    /// Whether the last plan pass made a plan for [`Session::begin_trace_planned`] to apply.
    pub fn has_pending_plan(&self) -> bool {
        self.last_plan.is_some()
    }

    /// The plan the next [`Session::begin_trace_planned`] applies, if any: its graph, its plan and
    /// where its region begins. Dev-facing.
    #[doc(hidden)]
    pub fn probe_last_plan(&self) -> Option<std::sync::Arc<crate::residency::Applied>> {
        self.last_plan.clone()
    }

    /// Let every unit's movers' lists name `arena` in L1 (`DataMover::set_arena`), and each
    /// started later.
    fn set_mover_arena(&mut self, arena: tt_isa::l1::Region) -> Result<(), TensorError> {
        for unit in self.units.iter_mut() {
            for m in [unit.mover.as_mut(), unit.nc.as_mut()]
                .into_iter()
                .flatten()
            {
                m.set_arena(arena)?;
            }
        }
        self.mover_arena = arena;
        Ok(())
    }

    /// Let every unit's movers write `writes` ([`crate::dm::L1Writes`]), and each started later.
    fn set_l1_writes(&mut self, writes: crate::dm::L1Writes) -> Result<(), TensorError> {
        for unit in self.units.iter_mut() {
            for m in [unit.mover.as_mut(), unit.nc.as_mut()]
                .into_iter()
                .flatten()
            {
                m.set_l1_writes(writes.clone())?;
            }
        }
        self.l1_writes = writes;
        Ok(())
    }

    /// `f`, which queues one op whose units write each other's L1 where the op's arena placed what
    /// they write: the movers admit that while it is queued, and after it what they did before (a
    /// planned capture's region, or nothing).
    fn writing_arena<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R, TensorError>,
    ) -> Result<R, TensorError> {
        let listed = tt_isa::l1::LISTED;
        let before = self.l1_writes.clone();
        self.set_l1_writes(crate::dm::L1Writes {
            window: listed.base..listed.end,
            ..before.clone()
        })?;
        let made = f(self);
        self.set_l1_writes(before)?;
        made
    }

    /// In a planned capture, rewrite the op being queued as its plan says (`Applied::rewrite`),
    /// each unit's lists. A list that is not its plan's stops the plan for the rest of the
    /// capture, which [`Session::end_trace`] then refuses: nothing it ran is kept.
    fn apply_plan(&mut self, queues: &mut [Vec<Step>]) {
        let Some(c) = self.capture.as_mut() else {
            return;
        };
        let Some(applied) = c.applied.clone() else {
            return;
        };
        let k = c.ops.len();
        // The capture's tensors so far: the index grows with the log, not rebuilt an op.
        let mut index = std::mem::take(&mut c.index);
        if let Some(d) = self.dram.as_ref() {
            index.extend(d.alloc.logged());
        }
        let mut rewritten = Vec::with_capacity(queues.len());
        let result = (|| -> Result<(), String> {
            if applied.shapes.get(k) != Some(&self.pending_shape) {
                return Err(format!("op {k} is laid out unlike the plan pass's"));
            }
            // Before it is queued: run, it would write over what the plan keeps there, and a later
            // op would read that (a row select's indices, on the card: `DOMAIN`, 1798119300).
            // `end_trace` refuses a trace with such an op too (`TraceError::IntoRegion`).
            let (top, base) = (crate::l1::planned().top, applied.region_base);
            if top > base {
                return Err(format!(
                    "op {k} plans L1 up to {top:#x}, into the persistent region at {base:#x}"
                ));
            }
            let allocs = self.dram.as_ref().map_or(&[][..], |d| d.alloc.logged());
            applied.check_op(&index, allocs, k, queues)?;
            for (u, steps) in queues.iter().enumerate() {
                if !applied.touches(k, u) {
                    rewritten.push(None);
                    continue;
                }
                let mut out = Vec::with_capacity(steps.len());
                for step in steps {
                    out.push(match step {
                        Step::List { what, entries } => {
                            let mut rewritten = applied.rewrite(&index, k, u, entries)?;
                            // A list whose every move was a dropped write keeps its place: a
                            // `WAIT`, which waits for nothing still in flight.
                            if rewritten.is_empty() && !entries.is_empty() {
                                rewritten.push([tt_isa::dm::op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
                            }
                            Step::List {
                                what,
                                entries: rewritten,
                            }
                        }
                        Step::Transfer {
                            what,
                            depth,
                            batches,
                        } => {
                            let mut b = Vec::with_capacity(batches.len());
                            for batch in batches {
                                let read = applied.rewrite(&index, k, u, &batch.read)?;
                                let write = applied.rewrite(&index, k, u, &batch.write)?;
                                if read.len().max(write.len()) > tensor::TRANSFER_SIDE_MAX {
                                    return Err(format!(
                                        "op {k}'s transfer side grows past a batch's room"
                                    ));
                                }
                                b.push(tensor::TransferBatch { read, write });
                            }
                            Step::Transfer {
                                what,
                                depth: *depth,
                                batches: b,
                            }
                        }
                        other => other.clone(),
                    });
                }
                rewritten.push(Some(out));
            }
            Ok(())
        })();
        let c = self.capture.as_mut().expect("checked above");
        c.index = index;
        match result {
            Ok(()) => {
                for (q, r) in queues.iter_mut().zip(rewritten) {
                    if let Some(r) = r {
                        *q = r;
                    }
                }
            }
            Err(why) => {
                c.plan_mismatch = Some(why);
                c.applied = None;
            }
        }
    }

    /// Where a capture's persistent region begins ([`Session::set_l1_region`], or a fixed
    /// residency region: [`Session::set_residency_fixed`]), if it keeps one.
    fn l1_region_base(&self) -> Option<u64> {
        let data = tt_isa::l1::DATA;
        let fixed = if self.residency_fixed {
            self.residency_region
        } else {
            0
        };
        let bytes = self.l1_region.max(fixed);
        let bytes = bytes.div_ceil(tt_isa::dram::ALIGN) * tt_isa::dram::ALIGN;
        (bytes > 0).then(|| data.end.saturating_sub(bytes).max(data.base))
    }

    /// Whether a GDDR matmul's later blocks on a unit skip reading the `A` rows its previous block
    /// there read to the same slots ([`tt_isa::dm::record::GATHER_A_RESIDENT`]; on by default).
    /// Off, every block reads its `A`: the gates compare the two.
    pub fn set_resident_matmul_a(&mut self, on: bool) {
        self.resident_matmul_a = on;
    }

    /// Whether a matmul's transposed `B` (on the TF32 route) is transposed by the kernel's
    /// unpacker (`record::GATHER_B_UNPACK_TRANSPOSE`): on by default. Off, the mover transposes
    /// each tile as it reads it (`READ_TRANSPOSED`, ~10 us a tile on silicon), the same bits.
    pub fn set_unpack_transposed_b(&mut self, on: bool) {
        self.unpack_transposed_b = on;
    }

    /// Whether a product asked for at [`Fidelity::HiFi4`] (every mantissa bit) runs only the
    /// phases its operands' edge formats need ([`SrcRoute::full_precision`], hypothesis H3 of
    /// `docs/learnings/dataflow-compiler.md`): fewer `MVMUL`s where an edge brings fewer bits.
    /// Opt-in (`TT_DERIVED_FIDELITY=1`): the bits are HiFi4's wherever no product overflows FP32,
    /// and differ where one does (`step241`), so it is another numeric contract, not a schedule of
    /// the default one (ADR 0005). A product asked for at fewer phases runs at them either way.
    pub fn set_derived_fidelity(&mut self, on: bool) {
        self.derived_fidelity = on;
    }

    /// How [`Session::matmul_grouped_dense`] writes its rows (`tensor::RowsWrite`): `None`, the
    /// transport's own -- the packer untilize on silicon, face-row writes on the simulator, which
    /// refuses the untilize (divergence rows 111, 112). The two are the same bytes; a gate sets one
    /// to check it against the other on the card.
    pub fn set_rows_write(&mut self, how: Option<tensor::RowsWrite>) {
        self.rows_write = how;
    }

    /// [`Session::set_rows_write`]'s choice, or the transport's own.
    pub fn rows_write(&mut self) -> tensor::RowsWrite {
        let simulated = self.is_simulated();
        match self.rows_write {
            Some(how) => how,
            None if simulated => tensor::RowsWrite::FaceRows,
            None => tensor::RowsWrite::Untilize,
        }
    }

    /// How [`Session::dense_rows`] lays its blocks out as rows (`index::DenseBuild`): `None`, the
    /// transport's own -- the packer untilize in a copy kernel on silicon, B's `UNTILIZE` on the
    /// simulator, which refuses the packer untilize (divergence rows 111, 112). The two are the
    /// same bytes; a gate sets one to check it against the other on the card.
    pub fn set_dense_build(&mut self, how: Option<crate::index::DenseBuild>) {
        self.dense_build = how;
    }

    /// [`Session::set_dense_build`]'s choice, or the transport's own.
    pub fn dense_build(&mut self) -> crate::index::DenseBuild {
        let simulated = self.is_simulated();
        match self.dense_build {
            Some(how) => how,
            None if simulated => crate::index::DenseBuild::Mover,
            None => crate::index::DenseBuild::Packer,
        }
    }

    /// Whether a one-tile-row GDDR product over a long `K` (at least [`THIN_STREAM_K_TILES`]
    /// tiles: a decode step's weight stream) runs on at most [`THIN_STREAM_UNITS`] units (on by
    /// default). The bits are the same on any number of units.
    pub fn set_thin_stream_units(&mut self, on: bool) {
        self.thin_stream_units = on;
    }

    /// How many units [`Session::set_thin_stream_units`] holds a weight stream to:
    /// [`THIN_STREAM_UNITS`] by default, `TT_THIN_STREAM_UNITS=<n>` at open. At least 1.
    pub fn set_thin_stream_count(&mut self, units: usize) {
        self.thin_stream_count = units.max(1);
    }

    /// [`Session::set_thin_stream_count`] for a product whose `B` is a stored BF16 weight:
    /// [`THIN_STREAM_UNITS_BF16`] by default, `TT_THIN_STREAM_UNITS_BF16=<n>` at open. At least 1.
    pub fn set_thin_stream_count_bf16(&mut self, units: usize) {
        self.thin_stream_count_bf16 = units.max(1);
    }

    /// How the transcendentals run from the next element-wise op on
    /// (`sfpu::approx::MathMode`, S10; `TT_MATH=approx` sets it at open).
    /// `Precise`, the default, is the full-accuracy programs; `Approx` runs
    /// the fast ones, within their own looser bounds, for the ops that have
    /// one. Traces captured before the change keep the mode they recorded.
    pub fn set_math_mode(&mut self, mode: crate::sfpu::approx::MathMode) {
        self.math = mode;
    }

    /// The mode [`Session::set_math_mode`] set.
    pub fn math_mode(&self) -> crate::sfpu::approx::MathMode {
        self.math
    }

    /// Double-buffer GDDR matmuls from the next op on (checklist 9.15; on by
    /// default): each block staged in half the data arena, a unit's
    /// consecutive blocks in alternate halves, so its mover gathers the next
    /// block and scatters the last while the roles compute one
    /// (`tt_isa::dm::op::LAUNCH`, `KERNEL_WAIT`). Only where it pays
    /// (`tensor::pipelining_pays`): two blocks a unit or more, and at most
    /// twice the operand tiles gathered. The bits are the same. Captures retain
    /// the selected schedule, and replays do not replan it. Streaming mode with
    /// this disabled still uses NC, but waits for each output before slot reuse.
    /// How many of the session's units each op runs on ([`Spread`]); [`Spread::All`],
    /// every unit, by default. The results are the same bits whatever it is: a job runs
    /// the same wherever it runs, and an op's barrier involves the units it ran on
    /// ([`Session::catch_up`]).
    pub fn set_spread(&mut self, spread: Spread) {
        self.spread = spread;
    }

    /// See [`Session::set_spread`].
    pub fn spread(&self) -> Spread {
        self.spread
    }

    /// The spread of the ops queued while a capture is open, instead of
    /// [`Session::set_spread`]'s; `None` (the default) for the same. A fresh op pays the host
    /// ~5 us for every unit it runs on, a replayed one nothing, so the two want different
    /// spreads: on every tile of card 0 (2026-11-09) eager training was fastest at a work
    /// spread and traced training at every unit (`docs/learnings/performance-log.md`,
    /// "Training on every tile"). The bits are the same either way.
    pub fn set_capture_spread(&mut self, spread: Option<Spread>) {
        self.capture_spread = spread;
    }

    /// The units an op with `work` runs on, by [`Session::set_spread`]. In a capture whose
    /// one-row products prefetch their weights ([`Session::set_weight_prefetch`]), once one has,
    /// at most the units it ran on ([`Session::set_prefetch_keeps_units`]): the units past them are
    /// where the next one's weights stream while the ops between run, and an op on them takes
    /// them from it (a decode step's attention at long context did,
    /// `docs/guide/traced-execution.md`). Products take
    /// [`Session::spread_for_product`].
    fn spread_for(&self, work: usize) -> usize {
        let units = self.spread_for_product(work);
        match &self.capture {
            Some(c)
                if self.weight_prefetch
                    && self.prefetch_keeps_units
                    && c.weight_anchor.is_some() =>
            {
                units.min(c.weight_units.max(1))
            }
            _ => units,
        }
    }

    /// [`Session::spread_for`] for a product, which chooses its own units.
    fn spread_for_product(&self, work: usize) -> usize {
        let spread = match (&self.capture, self.capture_spread) {
            (Some(_), Some(spread)) => spread,
            _ => self.spread,
        };
        spread.units_for(work, self.units.len())
    }

    pub fn set_pipeline(&mut self, on: bool) {
        self.pipeline = on;
    }

    /// How an element-wise op or reduction queued now may overlap its runs
    /// ([`tensor::Overlap`]): not at all with pipelining off, as a capture
    /// plans it while one is open, as a fresh op otherwise.
    fn overlap(&self) -> tensor::Overlap {
        match (self.pipeline, self.capture.is_some()) {
            (false, _) => tensor::Overlap::Off,
            (true, true) => tensor::Overlap::Captured,
            (true, false) => tensor::Overlap::Fresh,
        }
    }

    /// How many blocks have run overlapped with their neighbours' moves
    /// (`Session::set_pipeline`), since the session opened.
    pub fn pipelined_blocks(&self) -> u64 {
        self.pipelined
    }

    /// How many times the host has waited for a unit's queued lists to finish
    /// before it could go on enqueueing -- for programs to place, or role
    /// configuration to change -- since the session opened. Each one stops
    /// that unit's work overlapping the host's.
    pub fn drains(&self) -> u64 {
        self.drains
    }

    /// GDDR bytes free on the fullest channel, and in all, if the session has GDDR: what a
    /// long-context run leaves (`docs/guide/attention.md`). Dev-facing.
    #[doc(hidden)]
    pub fn dram_free_bytes_by_channel(&self) -> Option<(u64, u64)> {
        self.dram
            .as_ref()
            .map(|d| (d.alloc.free_bytes(), d.alloc.free_bytes_total()))
    }

    /// Program bytes replays have put back in the program caches, where another trace's
    /// programs had taken the room (`ProgramCache::restore`): what paging the traces' programs
    /// costs, in uploads.
    pub fn restored_bytes(&self) -> u64 {
        self.restored_bytes
    }

    /// Program bytes replays' B movers have copied back into the units' caches from GDDR
    /// ([`Session::set_mover_restore`]); [`Session::restored_bytes`] counts the host's.
    pub fn mover_restored_bytes(&self) -> u64 {
        self.mover_restored_bytes
    }

    /// How many times a unit's records of a segmented trace's replay were put back whole, the trace's
    /// own last replay having left its cache, instead of walked
    /// ([`crate::program_cache::ProgramCache::settle`]).
    pub fn kept_replays(&self) -> u64 {
        self.kept_replays
    }

    /// How many times a unit's programs of a trace were put back from where another trace's
    /// replay left its cache by what an earlier replay from the same cache did, instead of walked
    /// ([`crate::program_cache::ProgramCache::transition`]).
    pub fn moved_replays(&self) -> u64 {
        self.moved_replays
    }

    /// Whether a profile records the roles' events as well as the mover's
    /// (the default; `Resident::set_profile_roles`). A profile of pipelined
    /// work wants the mover's alone.
    pub fn set_profile_roles(&mut self, on: bool) {
        self.profile_roles = on;
    }

    /// Steps of GDDR ops completed on each unit so far, in unit order.
    pub fn steps_per_tile(&self) -> Vec<u64> {
        self.units.iter().map(|u| u.steps).collect()
    }

    /// Each unit's program cache counters, in unit order.
    pub fn program_cache_stats(&self) -> Vec<crate::program_cache::CacheStats> {
        self.units.iter().map(|u| u.programs.stats()).collect()
    }

    /// Record every unit's program cache calls from now on, or stop
    /// ([`crate::program_cache::Event`]): what placed, evicted and refused each program.
    /// Dev-facing.
    #[doc(hidden)]
    pub fn set_program_log(&mut self, on: bool) {
        for unit in &mut self.units {
            unit.programs.set_log(on);
        }
    }

    /// What each unit's program cache recorded since the last take, in unit order, emptied.
    #[doc(hidden)]
    pub fn take_program_log(&mut self) -> Vec<Vec<crate::program_cache::Event>> {
        self.units
            .iter_mut()
            .map(|u| u.programs.take_log())
            .collect()
    }

    /// What the programs traces hold leave of unit `u`'s program cache, and the largest run the
    /// capture in progress leaves ([`crate::program_cache::Room`]). Dev-facing.
    #[doc(hidden)]
    pub fn program_room(&self, u: usize) -> crate::program_cache::Room {
        self.units[u].programs.room()
    }

    /// Shrink every unit's program cache to its first `bytes`, emptied: for
    /// gates that need it to fill (`step34_batching`). Waits for queued work
    /// first, since what is resident is forgotten.
    #[doc(hidden)]
    pub fn limit_program_cache(&mut self, bytes: u64) -> Result<(), TensorError> {
        self.sync()?;
        let full = tt_isa::l1::PROGRAM_CACHE;
        for unit in &mut self.units {
            unit.programs.resize(tt_isa::l1::Region {
                end: full.base + bytes.min(full.len()),
                ..full
            });
        }
        Ok(())
    }

    /// Put `words` words no unit runs (`tag` in each) in unit `u`'s program cache, held by
    /// nothing: a gate's way to have a capture's programs lie apart, as what a measurement or an
    /// eager op leaves between them does.
    #[doc(hidden)]
    pub fn probe_place_filler(
        &mut self,
        u: usize,
        tag: u32,
        words: usize,
    ) -> Result<(), TensorError> {
        self.sync()?;
        let Session { dev, units, .. } = self;
        let unit = &mut units[u];
        let filler = vec![tag; words];
        if let Ok(crate::program_cache::Placed::Upload(at)) = unit.programs.place(&filler) {
            let w = unit.resident.as_ref().unwrap().window();
            let bytes: Vec<u8> = filler.iter().flat_map(|w| w.to_le_bytes()).collect();
            dev.l1_write(w, unit.tile, at, &bytes)?;
        }
        unit.programs.unpin_all();
        Ok(())
    }

    /// [`Session::limit_program_cache`] for unit `u` alone: a gate's way to make one unit of an
    /// op refuse its programs while the others take theirs.
    #[doc(hidden)]
    pub fn limit_unit_program_cache(&mut self, u: usize, bytes: u64) -> Result<(), TensorError> {
        self.sync()?;
        let full = tt_isa::l1::PROGRAM_CACHE;
        self.units[u].programs.resize(tt_isa::l1::Region {
            end: full.base + bytes.min(full.len()),
            ..full
        });
        Ok(())
    }

    /// How many times units were recovered after a failed queue (`Session::recover`). Dev-facing.
    #[doc(hidden)]
    pub fn probe_recoveries(&self) -> u64 {
        self.recoveries
    }

    /// Give the timestamper `bytes` of L1 at the top of the program cache instead of the
    /// fixed 1,024-event buffer, the cache shrunk to what is left below them and emptied
    /// ([`Session::limit_program_cache`]); `None` puts both back. For profiling a stretch
    /// of ops the fixed buffer cannot hold, one stream to a [`Session::sync`] -- a trace
    /// replay above all, which runs to its end with no sync inside
    /// (`docs/learnings/profiling.md`). Refused while a capture is open, a trace
    /// lives (it holds programs in the cache) or a profile runs.
    #[doc(hidden)]
    /// Count what each op of every trace stored from here on moves through GDDR
    /// ([`trace::OpRecord::bytes`]), as the profile mode does, without the profile mode: host
    /// work at the trace's store, nothing on the card, so it runs on the simulator too.
    pub fn set_count_trace_bytes(&mut self, on: bool) {
        self.count_trace_bytes = on;
    }

    pub fn set_profile_buffer(&mut self, bytes: Option<u64>) -> Result<(), TensorError> {
        let full = tt_isa::l1::PROGRAM_CACHE;
        let refuse = |why: &str| Err(TensorError::Shape(format!("set_profile_buffer: {why}")));
        if self.capture.is_some() || !self.traces.is_empty() || self.profiling.is_some() {
            return refuse("a capture, a trace or a profile is live");
        }
        let (buffer, cache) = match bytes {
            None => (
                (
                    tt_isa::mailbox::TRACE_BUFFER,
                    tt_isa::mailbox::TRACE_BUFFER_BYTES,
                ),
                full.len(),
            ),
            Some(b) if b % tt_isa::tensix::timestamper::EVENT_BYTES == 0 && b < full.len() => {
                ((full.end - b, b), full.len() - b)
            }
            Some(_) => return refuse("whole 16-byte events, less than the program cache"),
        };
        self.limit_program_cache(cache)?;
        self.profile_buffer = buffer;
        Ok(())
    }

    /// Mover lists submitted to each unit so far, in unit order: the host's
    /// round trips for GDDR ops.
    pub fn lists_per_tile(&self) -> Vec<u64> {
        self.units.iter().map(|u| u.lists).collect()
    }

    pub fn grid(&self) -> &Tensix {
        &self.grid
    }

    pub fn images(&self) -> &RoleImages<'static> {
        &self.images
    }

    /// The device, with every unit's role cores held again.
    /// [`Session::sync`] for the paths that report a `RunError`.
    /// Wait for what is queued before a host-run kernel -- which no trace can
    /// capture, so one during a capture is refused.
    fn sync_run(&mut self) -> Result<(), RunError> {
        self.refuse_while_capturing("host-run kernel")
            .map_err(|e| RunError::Queued(e.to_string()))?;
        self.sync().map_err(|e| RunError::Queued(e.to_string()))
    }

    /// What the in-flight cap has cost every unit's mover since it started
    /// (`DataMover::throttle`), summed: requests that waited for room, and
    /// the cycles they waited. A PCIe read pair per unit. Not reported
    /// otherwise: the tile cap (`dm::TILE_IN_FLIGHT_CAP`) is chosen for
    /// fairness between tiles, so any large move waits under it by design --
    /// a host DMA's 266 KB batches always do -- and a warning for it was noise.
    pub fn throttle(&mut self) -> Result<Throttle, TensorError> {
        let mut sum = Throttle::default();
        for u in 0..self.units.len() {
            let Session { dev, units, .. } = self;
            let unit = &units[u];
            if let (Some(r), Some(m)) = (unit.resident.as_ref(), unit.mover.as_ref()) {
                sum = sum + m.throttle(dev, r.window())?;
            }
        }
        Ok(sum)
    }

    /// Every unit's NC waits since they were last taken, in tile cycles, in
    /// `tt_isa::dataflow::NcWait` order (`DataMover::take_nc_waits`), and zeroed: what B's
    /// waits for its writer core are made of. Counted only by firmware built with the profile
    /// feature; zeros otherwise. Waits for what is queued first. Dev-facing.
    #[doc(hidden)]
    pub fn probe_nc_waits(&mut self) -> Result<Vec<[u32; 8]>, TensorError> {
        self.sync()?;
        let mut out = Vec::with_capacity(self.units.len());
        for u in 0..self.units.len() {
            let Session { dev, units, .. } = self;
            let unit = &units[u];
            let waits = match (unit.resident.as_ref(), unit.nc.as_ref()) {
                (Some(r), Some(nc)) => nc.take_nc_waits(dev, r.window())?.unwrap_or_default(),
                _ => [0; 8],
            };
            out.push(waits);
        }
        Ok(out)
    }

    /// Have every started unit's NC log its writer sections (`tt_isa::dm::nc_log`) with no profile
    /// running, or stop: B's trace word holds only `trace_mode::NC_LOG`, so B stamps nothing and
    /// arms NC's log for every pair. Each log starts empty. Only a `profile` image logs; refused
    /// while a profile runs. Dev-facing: the NC log's ttsim gate.
    #[doc(hidden)]
    pub fn probe_nc_log(&mut self, on: bool) -> Result<(), TensorError> {
        self.sync()?;
        if self.profiling.is_some() {
            return Err(TensorError::Run(RunError::Transport(
                TransportError::Hazard {
                    address: tt_isa::dm::TRACE,
                    reason: "a profile is running: its detail owns the trace word",
                },
            )));
        }
        let word = if on {
            tt_isa::dm::trace_mode::NC_LOG
        } else {
            0
        };
        let Session { dev, units, .. } = self;
        for unit in units.iter() {
            if let (Some(r), Some(_)) = (unit.resident.as_ref(), unit.mover.as_ref()) {
                clear_nc_log(dev, r.window(), unit.tile)?;
                dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE, word)?;
            }
        }
        Ok(())
    }

    /// Set (`Some`) or clear the counter table every started unit's NC samples at each pair its
    /// entry log is armed for ([`tt_isa::dm::nc_counters`], [`Session::probe_nc_log`], which
    /// clears it too); returns the generation NC will take it up as. Refused while a profile runs,
    /// whose options own the table. Dev-facing: the counters' ttsim gate.
    #[doc(hidden)]
    pub fn probe_counter_table(
        &mut self,
        table: Option<&crate::profile_mode::CounterTable>,
    ) -> Result<u32, TensorError> {
        match table {
            Some(t) => self.probe_counter_words(&t.words()),
            None => self.probe_counter_words(&[]),
        }
    }

    /// [`Session::probe_counter_table`] with the table's words as given, from
    /// `tt_isa::dm::nc_counters::COUNTS` on, unchecked: for the gate that shows NC refuses what
    /// the host would. Empty clears the table (generation 0).
    #[doc(hidden)]
    pub fn probe_counter_words(&mut self, words: &[u32]) -> Result<u32, TensorError> {
        use tt_isa::dm::nc_counters as c;
        self.sync()?;
        if self.profiling.is_some() {
            return Err(TensorError::Run(RunError::Transport(
                TransportError::Hazard {
                    address: c::GENERATION,
                    reason: "a profile is running: its options own the counter table",
                },
            )));
        }
        if words.len() as u64 * 4 > c::LOADED - c::COUNTS {
            return Err(TensorError::Run(RunError::Transport(
                TransportError::Hazard {
                    address: c::COUNTS,
                    reason: "more words than the counter table holds",
                },
            )));
        }
        self.probe_generation = self.probe_generation.wrapping_add(2) | 1;
        let generation = if words.is_empty() {
            0
        } else {
            self.probe_generation
        };
        let Session { dev, units, .. } = self;
        for unit in units.iter() {
            if let (Some(r), Some(_)) = (unit.resident.as_ref(), unit.mover.as_ref()) {
                dev.write32(r.window(), unit.tile, c::GENERATION, 0)?;
                for (i, &w) in words.iter().enumerate() {
                    dev.write32(r.window(), unit.tile, c::COUNTS + 4 * i as u64, w)?;
                }
                dev.write32(r.window(), unit.tile, c::LOADED, 0)?;
                dev.write32(r.window(), unit.tile, c::REFUSED, 0)?;
                dev.write32(r.window(), unit.tile, c::GENERATION, generation)?;
            }
        }
        Ok(generation)
    }

    /// Every unit's `(LOADED, REFUSED)` ([`tt_isa::dm::nc_counters`]): the generation its NC took
    /// up last and what it refused of it; `(0, 0)` for a unit not started. Dev-facing.
    #[doc(hidden)]
    pub fn probe_counter_status(&mut self) -> Result<Vec<(u32, u32)>, TensorError> {
        use tt_isa::dm::nc_counters as c;
        self.sync()?;
        let Session { dev, units, .. } = self;
        let mut out = Vec::with_capacity(units.len());
        for unit in units.iter() {
            out.push(match (unit.resident.as_ref(), unit.mover.as_ref()) {
                (Some(r), Some(_)) => (
                    dev.read32(r.window(), unit.tile, c::LOADED)?,
                    dev.read32(r.window(), unit.tile, c::REFUSED)?,
                ),
                _ => (0, 0),
            });
        }
        Ok(out)
    }

    /// Every unit's NC entry log since it was last taken (`tt_isa::dm::nc_log`), after what is
    /// queued: its record words and the records it lost, and emptied. Dev-facing.
    #[doc(hidden)]
    pub fn probe_take_nc_logs(&mut self) -> Result<Vec<(Vec<u32>, u32)>, TensorError> {
        self.sync()?;
        let mut out = Vec::with_capacity(self.units.len());
        let Session { dev, units, .. } = self;
        for unit in units.iter() {
            out.push(match unit.resident.as_ref() {
                Some(r) => take_nc_log(dev, r.window(), unit.tile)?,
                None => (Vec::new(), 0),
            });
        }
        Ok(out)
    }

    /// Have every started unit's T0 and T2 keep their batch tables (`mailbox::BATCH_TIMES`) with
    /// no profile running, or stop. With no profile the mover never stamps or clears them, so each
    /// holds its last streamed run's batches for [`Session::probe_batch_tables`]. Only a `profile`
    /// image's roles keep them. Dev-facing: the pipeline detail's ttsim gate.
    #[doc(hidden)]
    pub fn probe_keep_batch_tables(&mut self, on: bool) {
        for unit in &mut self.units {
            if let Some(r) = unit.resident.as_mut() {
                r.set_batch_tables(on);
            }
        }
    }

    /// Every unit's T0 and T2 batch tables (`mailbox::BATCH_TIMES`), after what is queued: each
    /// role's batch count and the clock reads of the batches its table holds. Dev-facing.
    #[doc(hidden)]
    pub fn probe_batch_tables(&mut self) -> Result<Vec<[BatchTable; 2]>, TensorError> {
        use tt_isa::mailbox::{role::Mailbox, BATCH_TIMES_MAX, BATCH_TIME_WORDS};
        self.sync()?;
        let mut out = Vec::with_capacity(self.units.len());
        for unit in &self.units {
            let Some(r) = unit.resident.as_ref() else {
                out.push([(0, Vec::new()), (0, Vec::new())]);
                continue;
            };
            let mut roles = [(0, Vec::new()), (0, Vec::new())];
            for (slot, role) in roles.iter_mut().zip([0, 2]) {
                let mb = Mailbox::of(role);
                let count = self.dev.read32(r.window(), unit.tile, mb.batch_count())?;
                let mut times = Vec::new();
                for b in 0..count.min(BATCH_TIMES_MAX) {
                    let mut t = [0u32; 3];
                    for (k, w) in t.iter_mut().enumerate().take(BATCH_TIME_WORDS as usize) {
                        *w = self
                            .dev
                            .read32(r.window(), unit.tile, mb.batch_time(b, k as u32))?;
                    }
                    times.push(t);
                }
                *slot = (count, times);
            }
            out.push(roles);
        }
        Ok(out)
    }

    /// Every unit's three roles' totals for their last run (`mailbox::ROLE_TOTAL_WORDS` each:
    /// push, drain, words, wait, retire; `crate::profile_mode::RoleTotals`), after what is queued.
    /// A `profile` image's roles keep them where batch tables are kept
    /// ([`Session::probe_keep_batch_tables`]); otherwise each writes zeros. Dev-facing: the
    /// kernel meter's ttsim gate.
    #[doc(hidden)]
    pub fn probe_role_totals(
        &mut self,
    ) -> Result<Vec<[[u32; tt_isa::mailbox::ROLE_TOTAL_WORDS as usize]; 3]>, TensorError> {
        use tt_isa::mailbox::{role::Mailbox, ROLE_TOTAL_WORDS};
        self.sync()?;
        let mut out = Vec::with_capacity(self.units.len());
        for unit in &self.units {
            let mut roles = [[0u32; ROLE_TOTAL_WORDS as usize]; 3];
            if let Some(r) = unit.resident.as_ref() {
                for (t, totals) in roles.iter_mut().enumerate() {
                    let mb = Mailbox::of(t as u32);
                    for (k, w) in totals.iter_mut().enumerate() {
                        *w = self
                            .dev
                            .read32(r.window(), unit.tile, mb.role_total(k as u32))?;
                    }
                }
            }
            out.push(roles);
        }
        Ok(out)
    }

    pub fn into_device(mut self) -> Device<T> {
        let _ = self.sync();
        for u in &mut self.units {
            if let Some(r) = u.resident.take() {
                let _ = r.stop(&mut self.dev, &self.images);
            }
        }
        self.dev
    }
}

/// One role's batch table ([`Session::probe_batch_tables`]): its count, and the clock reads of
/// the batches it holds.
#[doc(hidden)]
pub type BatchTable = (u32, Vec<[u32; 3]>);

impl Session<tt_kmd::Kmd> {
    /// Open `/dev/tenstorrent/{index}` for compute, holding the card's driver
    /// lock until the session drops ([`SessionError::CardBusy`] if another
    /// session has it), with the driver's cleanup write as step 3: the first tile's on this descriptor, every further
    /// tile's on a descriptor of its own, since the driver keeps one per
    /// descriptor.
    pub fn open_card(
        index: u16,
        images: RoleImages<'static>,
        choice: TileChoice,
    ) -> Result<Self, SessionError> {
        let kmd = tt_kmd::Kmd::open(index)?;
        // Before anything is written to the card: a second session resetting
        // tiles under a running one would corrupt both. The lock lives as long
        // as `kmd`'s descriptor, which the `Device` and so the session keep.
        if !kmd.lock_card()? {
            return Err(SessionError::CardBusy { card: index });
        }
        let dev = Device::open(kmd)?;
        let mut first = true;
        Self::open(dev, images, choice, |kmd, tile| {
            let (x, y) = (tile.x(), tile.y());
            if std::mem::take(&mut first) {
                kmd.set_cleanup_write(x, y, 0, tensix::SOFT_RESET_0, ALL_BABIES_HELD)?;
                return Ok(None);
            }
            let extra = tt_kmd::CleanupWrite::register(
                index,
                x,
                y,
                0,
                tensix::SOFT_RESET_0,
                ALL_BABIES_HELD,
            )?;
            Ok(Some(Box::new(extra)))
        })
    }
}

/// A product's time from traces of `copies` and `2 copies` of it, us: their difference a copy
/// ([`Session::time_product`]). `None` where the difference does not resolve one: the longer
/// trace no slower, or by less than a thousandth of the shorter, which no product of a trace
/// can be (noise, not a time). And whether to believe it: what it leaves the shorter trace beside its
/// products is no more than [`REPLAY_MOST_US`] and a tenth of it.
fn product_time(once: f64, twice: f64, copies: usize) -> Option<(f64, bool)> {
    let d = twice - once;
    let believed = once - d <= REPLAY_MOST_US + 0.1 * once;
    (d.is_finite() && d > once * 1e-3).then(|| (d / copies.max(1) as f64, believed))
}

/// What a replay costs whatever it holds, at most, us: starting every unit's stream, its programs put
/// back and the sync (0.05-0.4 ms before the first unit starts, card 0, `1798032505`, `1798046670`).
const REPLAY_MOST_US: f64 = 500.0;

#[cfg(test)]
mod tests {
    /// A list refused for room is scattered only where packing the capture's programs would make
    /// the run it lacks; a run already as large as the list (step305's `Chunk{16, 128}` after a
    /// clear: 10,912 bytes for 10,864) or bytes that no packing frees are crowded, so the retry
    /// spreads the ops rather than clearing again.
    #[test]
    fn a_refusal_is_scattered_only_where_packing_makes_the_run() {
        use super::room_refusal;
        use crate::program_cache::Room;
        use crate::tensor::TensorError;
        use crate::trace::TraceError;
        let kind = |protected, largest, needed| {
            let room = Room {
                region: 245_760,
                held: protected,
                protected,
                largest,
                ..Room::default()
            };
            match room_refusal(&room, needed, String::new()) {
                TensorError::Trace(TraceError::ProgramsScattered(_)) => "scattered",
                TensorError::Trace(TraceError::ProgramsCrowded(_)) => "crowded",
                TensorError::Shape(_) => "shape",
                other => panic!("{other:?}"),
            }
        };
        // step305's two refusals: the first, before a clear; the second, after it.
        assert_eq!(kind(234_848, 7_120, 10_864), "scattered");
        assert_eq!(kind(234_848, 10_912, 10_864), "crowded");
        assert_eq!(
            kind(240_000, 5_760, 10_864),
            "crowded",
            "no packing frees it"
        );
        assert_eq!(kind(0, 0, 300_000), "shape", "no capture in progress");
    }

    /// A product's time is the difference of two traces a copy; a difference that does not
    /// resolve (the longer trace no slower, or barely) is no time at all, never a tiny one that a
    /// measured choice would take.
    #[test]
    fn a_product_time_that_does_not_resolve_is_none() {
        use super::product_time;
        assert_eq!(product_time(100.0, 300.0, 2), Some((100.0, true)));
        // Two products of 1,150 us and 200 more; then the shorter trace held up for 1.5 ms.
        assert_eq!(product_time(2500.0, 4800.0, 2), Some((1150.0, true)));
        assert_eq!(product_time(4000.0, 4800.0, 2), Some((400.0, false)));
        assert_eq!(product_time(100.0, 100.0, 1), None);
        assert_eq!(product_time(100.0, 90.0, 1), None);
        assert_eq!(product_time(1000.0, 1000.5, 1), None);
        assert_eq!(product_time(f64::NAN, 10.0, 1), None);
    }

    #[test]
    fn retired_settings_are_refused_by_name() {
        assert!(super::refuse_retired_settings(|_| None).is_ok());
        let e = super::refuse_retired_settings(|v| (v == "TT_SUB_TRACES").then(|| "1".into()))
            .unwrap_err()
            .to_string();
        assert!(
            e.starts_with("TT_SUB_TRACES=1: layer sub-traces were retired"),
            "{e}"
        );
    }

    use super::{
        control_segments, healthy_tiles, runtime, streaming_segments, transfer_segments,
        Instruction, RunError, SessionError, Spread, Step,
    };

    #[test]
    fn a_spread_gives_an_op_between_one_unit_and_all_of_them() {
        for units in [1, 4, 120] {
            assert_eq!(Spread::All.units_for(0, units), units);
            assert_eq!(Spread::All.units_for(1 << 20, units), units);
            assert_eq!(Spread::Fixed(2).units_for(1 << 20, units), 2.min(units));
            assert_eq!(Spread::Fixed(0).units_for(1, units), 1);
            assert_eq!(Spread::Fixed(1000).units_for(1, units), units);
            // One unit for each share of the work, rounded up, never none.
            let work = |share, min| Spread::Work { share, min };
            assert_eq!(work(8, 0).units_for(0, units), 1);
            assert_eq!(work(8, 1).units_for(8, units), 1);
            assert_eq!(work(8, 1).units_for(9, units), 2.min(units));
            assert_eq!(work(8, 1).units_for(8 * 1000, units), units);
            assert_eq!(work(0, 1).units_for(3, units), 3.min(units));
            // The floor: a small op still gets `min` units, a large one more.
            assert_eq!(work(64, 2).units_for(1, units), 2.min(units));
            assert_eq!(work(64, 2).units_for(64 * 5, units), 5.min(units));
        }
    }
    use std::sync::Arc;
    use tt_isa::dm::{op, LIST_MAX};

    fn list(n: usize, tag: u32) -> Step {
        Step::List {
            what: "test",
            entries: vec![[op::READ, tag, 0, 0, 0, 0, 0, 0]; n],
        }
    }

    fn ops(s: &super::Segment) -> Vec<u32> {
        s.entries.iter().map(|e| e[0]).collect()
    }

    #[test]
    fn capture_rebases_headers_without_treating_tensor_payloads_as_commands() {
        use tt_isa::dm::record;
        let entries = [
            [record::READ_RUN, 0, 0, 0, 0, 0, 0, 0],
            [op::KERNEL, 999, 888, 777, 666, 555, 444, 333],
            [op::LAUNCH, 999, 888, 777, 666, 555, 444, 333],
            [op::LAUNCH, 0, 16, 1, 32, 1, 48, 1],
            [op::KERNEL_WAIT, 0, 0, 0, 0, 0, 0, 0],
        ];
        let mut held = Vec::new();
        let captured =
            super::capture_commands(&entries, u32::MAX, |address| held.push(address)).unwrap();
        assert_eq!(&captured[..3], &entries[..3]);
        assert_eq!(captured[3][1], 1);
        assert_eq!(captured[4][1], 1);
        assert_eq!(held, [16, 32, 48]);
        assert!(super::capture_commands(&entries[..2], 0, |_| {}).is_err());
    }

    #[test]
    fn compute_without_a_resident_ownership_region_is_rejected() {
        let kernel = |words| Step::Kernel {
            roles: Arc::new([vec![tt_isa::sfpu::nop(); words], Vec::new(), Vec::new()]),
            init: Vec::new(),
            mop: Box::new([None; 3]),
            loops: Default::default(),
            half: None,
        };
        let cache = tt_isa::l1::PROGRAM_CACHE.len();
        let message = |steps| match streaming_segments(steps, cache) {
            Err(crate::tensor::TensorError::Shape(message)) => message,
            other => panic!("expected a rejection, got {:?}", other.map(|s| s.len())),
        };
        // A kernel on its own is not between a gather and a scatter, and
        // nothing precedes it.
        let bare = message(vec![kernel(1)]);
        assert!(bare.contains("after `` cannot form"), "{bare}");
        assert!(
            bare.contains("not between a gather list and a scatter list"),
            "{bare}"
        );
        // One over half the cache is named by size, after the list before it.
        let oversized = (cache / 2 / 4 + 1) as usize;
        let big = message(vec![list(1, 1), kernel(oversized), list(1, 2)]);
        assert!(big.contains("after `test` cannot form"), "{big}");
        assert!(
            big.contains(&format!("a role program of {oversized} words exceeds half")),
            "{big}"
        );
    }

    /// A transfer step: `batches` batches of one read and one write each.
    fn transfer(what: &'static str, depth: u16, batches: usize, side: usize) -> Step {
        Step::Transfer {
            what,
            depth,
            batches: (0..batches)
                .map(|_| crate::tensor::TransferBatch {
                    read: vec![[op::READ, 0, 0, 0x40, 0x2_0040, 64, 0, 0]; side],
                    write: vec![[op::WRITE, 0, 0, 0x40, 0x2_0040, 64, 0, 0]; side],
                })
                .collect(),
        }
    }

    #[test]
    fn transfers_are_kernelless_packets_that_pass_the_ownership_rules() {
        use tt_isa::dataflow::{Action, Release, Stream};
        for depth in [1u16, 2] {
            let segments = transfer_segments(vec![
                transfer("upload", depth, 5, 3),
                transfer("copy", depth, 2, 4),
            ]);
            assert_eq!(segments.len(), 1, "both fit one packet");
            let packet = &segments[0];
            assert!(
                packet.streaming && packet.kernels.is_empty() && packet.kernel_roles.is_empty()
            );
            assert_eq!(packet.steps, 2);
            assert_eq!(packet.entries[0][3], depth as u32);
            assert_eq!(
                tt_isa::dataflow::packet_length(packet.entries[0]),
                Ok(packet.entries.len())
            );
            crate::dm::check_pair(&packet.entries).unwrap();
            // Every credit is the transfer channel's; no launch, no join.
            for entry in &packet.entries[1..] {
                assert!(
                    !matches!(entry[0], op::LAUNCH | op::KERNEL_WAIT),
                    "a transfer runs no kernel"
                );
                if entry[0] == op::CB {
                    assert_eq!(entry[1], Stream::Transfer.word());
                }
            }
            // At depth two a drain separates the transfers; at depth one the
            // next reserve already waits for the last pop.
            let drains: Vec<u32> = packet
                .entries
                .iter()
                .filter(|e| e[0] == op::RELEASED)
                .map(|e| {
                    assert_eq!(e[2], Release::Transferred.word());
                    e[1]
                })
                .collect();
            assert_eq!(drains, if depth == 2 { vec![5] } else { vec![] });
            // Credits that cannot block are left out: the first `depth`
            // batches' reserves, and the last batch's pop.
            let count = |range: std::ops::Range<usize>, action: u32| {
                packet.entries[range]
                    .iter()
                    .filter(|e| e[0] == op::CB && e[2] == action)
                    .count()
            };
            let writer_at = 1 + packet.entries[0][1] as usize;
            let all = 1..packet.entries.len();
            assert_eq!(
                count(1..writer_at, Action::Reserve.word()),
                7 - depth as usize
            );
            assert_eq!(count(1..writer_at, Action::Push.word()), 7);
            assert_eq!(count(writer_at..all.end, Action::Wait.word()), 7);
            assert_eq!(count(writer_at..all.end, Action::Pop.word()), 6);
        }
    }

    #[test]
    fn transfers_of_different_depths_or_too_long_for_one_packet_split_whole_batches() {
        let segments = transfer_segments(vec![transfer("a", 1, 1, 2), transfer("b", 2, 1, 2)]);
        assert_eq!(segments.len(), 2, "a depth change closes the packet");
        // 100 batches of 2 entries a side: 8 entries a batch beside its
        // credits is far over one packet, which closes between batches.
        let segments = transfer_segments(vec![transfer("many", 1, 100, 2)]);
        assert!(segments.len() > 1);
        let mut batches = 0;
        for packet in &segments {
            assert!(
                packet.entries.len() < tt_isa::dm::LIST_MAX as usize,
                "room for a trailer"
            );
            crate::dm::check_pair(&packet.entries).unwrap();
            batches += packet
                .entries
                .iter()
                .filter(|e| e[0] == op::CB && e[2] == 2)
                .count();
        }
        assert_eq!(batches, 100, "every batch pushed once, none split");
    }

    #[test]
    fn a_transfer_between_lists_keeps_its_place() {
        let list = |what| Step::List {
            what,
            entries: vec![[op::WAIT, 0, 0, 0, 0, 0, 0, 0]],
        };
        let segments = streaming_segments(
            vec![list("before"), transfer("t", 1, 1, 1), list("after")],
            tt_isa::l1::PROGRAM_CACHE.len(),
        )
        .unwrap();
        let order: Vec<(&str, bool)> = segments.iter().map(|s| (s.what, s.streaming)).collect();
        assert_eq!(order, [("before", false), ("t", true), ("after", false)]);
    }

    #[test]
    fn a_writer_section_with_a_reader_credit_is_refused() {
        let mut packet = transfer_segments(vec![transfer("t", 1, 1, 1)])
            .remove(0)
            .entries;
        let writer = 1 + packet[0][1] as usize;
        // NC may not push a transfer it consumes.
        packet[writer][2] = tt_isa::dataflow::Action::Push.word();
        assert!(crate::dm::check_pair(&packet).is_err());
    }

    /// A depth-two transfer packet, and where its writer section starts.
    fn packet() -> (Vec<[u32; 8]>, usize) {
        let packet = transfer_segments(vec![transfer("t", 2, 3, 1)])
            .remove(0)
            .entries;
        let writer = 1 + packet[0][1] as usize;
        (packet, writer)
    }

    #[test]
    fn the_ownership_checks_pass_the_packet_they_break() {
        let (packet, writer) = packet();
        assert!(crate::dm::check_pair(&packet).is_ok());
        // Both sections hold credits, so the cases below change real ones.
        let credit = |from: usize, to: usize| (from..to).find(|&i| packet[i][0] == op::CB);
        assert!(credit(1, writer).is_some() && credit(writer, packet.len()).is_some());
    }

    /// NC's section may write another tile's L1 (`op::WRITE_L1`) as it writes GDDR; where to is
    /// the mover's check (`dm::L1Writes`), not the packet's.
    #[test]
    fn a_writer_section_may_write_another_tiles_l1() {
        let (mut packet, writer) = packet();
        let at = (writer..packet.len())
            .find(|&i| packet[i][0] == op::WRITE)
            .expect("the writer writes GDDR");
        let from = packet[at][4];
        packet[at] = [op::WRITE_L1, 4, 4, from, from, 64, 0, 0];
        assert!(crate::dm::check_pair(&packet).is_ok());
    }

    #[test]
    fn a_reader_holding_an_output_credit_is_refused() {
        use tt_isa::dataflow::{Action, Stream};
        let (mut packet, writer) = packet();
        let at = (1..writer).find(|&i| packet[i][0] == op::CB).unwrap();
        // The output's producer is T2 and its consumer NC: B is neither.
        for action in [Action::Reserve, Action::Push, Action::Wait, Action::Pop] {
            packet[at][1] = Stream::Output.word();
            packet[at][2] = action.word();
            assert!(crate::dm::check_pair(&packet).is_err(), "{action:?}");
        }
        // Nor does a reader take the transfer's consumer side.
        packet[at][1] = Stream::Transfer.word();
        for action in [Action::Wait, Action::Pop] {
            packet[at][2] = action.word();
            assert!(crate::dm::check_pair(&packet).is_err(), "{action:?}");
        }
    }

    #[test]
    fn a_credit_at_another_capacity_than_the_header_is_refused() {
        let (packet, writer) = packet();
        for section in [1..writer, writer..packet.len()] {
            let at = section.clone().find(|&i| packet[i][0] == op::CB).unwrap();
            for capacity in [1, 3, 0x7fff] {
                let mut changed = packet.clone();
                changed[at][3] = capacity;
                assert!(crate::dm::check_pair(&changed).is_err(), "{capacity}");
            }
        }
    }

    #[test]
    fn a_capacity_of_zero_or_over_the_counters_is_refused() {
        for capacity in [0u32, 0x8000, 0xffff] {
            let (mut packet, _) = packet();
            packet[0][3] = capacity;
            for entry in &mut packet {
                if entry[0] == op::CB {
                    entry[3] = capacity;
                }
            }
            assert!(crate::dm::check_pair(&packet).is_err(), "{capacity}");
        }
    }

    #[test]
    fn a_writer_section_may_not_read() {
        let (mut packet, writer) = packet();
        // NC issues on NoC #1 beside a reading B and never reads GDDR itself.
        let at = (writer..packet.len())
            .find(|&i| packet[i][0] == op::WRITE)
            .unwrap();
        packet[at][0] = op::READ;
        assert!(crate::dm::check_pair(&packet).is_err());
    }

    #[test]
    fn a_section_that_does_not_fill_the_packet_is_refused() {
        let (mut packet, _) = packet();
        packet[0][2] += 1;
        assert!(crate::dm::check_pair(&packet).is_err());
        packet[0][2] -= 2;
        assert!(crate::dm::check_pair(&packet).is_err());
    }

    #[test]
    fn streaming_launches_scale_with_regions_and_serialize_slot_reuse() {
        for capacity in [1usize, 2] {
            let mut steps = Vec::new();
            for index in 0..super::GROUP_MAX + 3 {
                steps.push(list(1, 1));
                steps.push(Step::Kernel {
                    roles: Arc::new([Vec::new(), Vec::new(), Vec::new()]),
                    init: Vec::new(),
                    mop: Box::new([None; 3]),
                    loops: Default::default(),
                    half: (capacity == 2).then_some((index % 2) as u8),
                });
                steps.push(Step::List {
                    what: "scatter",
                    entries: vec![[op::WRITE, 0, 0, 0, 0, 0, 0, 0]],
                });
            }
            let regions = streaming_segments(steps, tt_isa::l1::PROGRAM_CACHE.len()).unwrap();
            assert_eq!(regions.len(), 2);
            for region in &regions {
                assert!(region.streaming);
                assert_eq!(region.entries[0][3], capacity as u32);
                assert_eq!(
                    tt_isa::dataflow::packet_length(region.entries[0]),
                    Ok(region.entries.len())
                );
                assert_eq!(region.kernels, [1]);
                assert_eq!(region.waits.len(), 1);
                // These moves' footprints are not modelled (zero lengths), so
                // each slot reuse waits for NC's release of the batch that
                // last used it; the first `capacity` batches wait for nothing.
                let waits: Vec<[u32; 2]> = region
                    .entries
                    .iter()
                    .filter(|entry| entry[0] == op::RELEASED)
                    .map(|entry| [entry[1], entry[2]])
                    .collect();
                let batches = region.kernel_roles.len();
                assert_eq!(waits.len(), batches.saturating_sub(capacity));
                for (index, wait) in waits.into_iter().enumerate() {
                    assert_eq!(wait, [index as u32 + 1, 0]);
                }
            }
            assert_eq!(regions[0].kernel_roles.len(), super::GROUP_MAX);
            assert_eq!(regions[1].kernel_roles.len(), 3);
        }
    }

    /// A gather that cannot land on what an older batch's scatter reads waits
    /// only for that batch's pack, so it overlaps NC's writes; one that can
    /// waits for NC's release.
    #[test]
    fn slot_reuse_waits_for_release_only_where_a_gather_meets_a_scatter() {
        let block = |input: u32, output: u32| {
            let gather = Step::List {
                what: "gather",
                entries: vec![[op::READ, 0, 0, 0, input, 4096, 0, 0]],
            };
            let kernel = Step::Kernel {
                roles: Arc::new([Vec::new(), Vec::new(), Vec::new()]),
                init: Vec::new(),
                mop: Box::new([None; 3]),
                loops: Default::default(),
                half: None,
            };
            let scatter = Step::List {
                what: "scatter",
                entries: vec![[op::WRITE, 0, 0, 0, output, 4096, 0, 0]],
            };
            [gather, kernel, scatter]
        };
        let waits = |steps: Vec<Step>| -> Vec<[u32; 2]> {
            let regions = streaming_segments(steps, tt_isa::l1::PROGRAM_CACHE.len()).unwrap();
            assert_eq!(regions.len(), 1);
            regions[0]
                .entries
                .iter()
                .filter(|entry| entry[0] == op::RELEASED)
                .map(|entry| [entry[1], entry[2]])
                .collect()
        };
        // Inputs and outputs apart: pack waits only.
        let apart = [
            block(0x2_0000, 0x3_0000),
            block(0x2_0000, 0x3_0000),
            block(0x2_0000, 0x3_0000),
        ];
        assert_eq!(waits(apart.concat()), [[1, 1], [2, 1]]);
        // Outputs where the next gather lands: release waits.
        let shared = [
            block(0x2_0000, 0x2_0800),
            block(0x2_0000, 0x2_0800),
            block(0x2_0000, 0x2_0800),
        ];
        assert_eq!(waits(shared.concat()), [[1, 0], [2, 0]]);
        // A dependent GDDR reload needs NC completion even when its L1
        // destination is separate. A WAIT in the gather conservatively
        // marks this dependency and works for fresh and captured lists.
        let mut dependent = apart;
        for steps in &mut dependent[1..] {
            if let Step::List { entries, .. } = &mut steps[0] {
                entries.insert(0, [op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
            }
        }
        assert_eq!(waits(dependent.concat()), [[1, 0], [2, 0]]);
    }

    /// The streamed packets' words, pinned: the in-core streams' credits,
    /// slot-reuse waits, omitted reserves and dropped pops for depth one and
    /// two, kernel regions and transfers, and a mix of both between lists.
    /// Re-expressing the streams as channels (`crate::channel`) must leave
    /// every word as it is. `TT_BLESS=1` rewrites `golden/stream_packets.txt`.
    #[test]
    fn streamed_packet_words_are_pinned() {
        use std::fmt::Write;
        let kernel = |half: Option<u8>| Step::Kernel {
            roles: Arc::new([Vec::new(), Vec::new(), Vec::new()]),
            init: Vec::new(),
            mop: Box::new([None; 3]),
            loops: Default::default(),
            half,
        };
        let block = |input: u32, output: u32, half: Option<u8>| {
            [
                Step::List {
                    what: "gather",
                    entries: vec![[op::READ, 0, 0, 0, input, 4096, 0, 0]],
                },
                kernel(half),
                Step::List {
                    what: "scatter",
                    entries: vec![[op::WRITE, 0, 0, 0, output, 4096, 0, 0]],
                },
            ]
        };
        let region = |blocks: usize, depth: u16, input: u32, output: u32| -> Vec<Step> {
            (0..blocks)
                .flat_map(|index| {
                    let half = (depth == 2).then_some((index % 2) as u8);
                    block(input, output, half)
                })
                .collect()
        };
        let cases: Vec<(&str, Vec<Step>)> = vec![
            ("region, depth 1, apart", region(5, 1, 0x2_0000, 0x3_0000)),
            ("region, depth 1, shared", region(5, 1, 0x2_0000, 0x2_0800)),
            ("region, depth 2, apart", region(7, 2, 0x2_0000, 0x3_0000)),
            ("region, depth 2, shared", region(7, 2, 0x2_0000, 0x2_0800)),
            (
                "region past one group, depth 2",
                region(super::GROUP_MAX + 3, 2, 0x2_0000, 0x3_0000),
            ),
            ("transfer, depth 1", vec![transfer("t1", 1, 5, 2)]),
            ("transfer, depth 2", vec![transfer("t2", 2, 5, 2)]),
            (
                "transfers of both depths",
                vec![
                    transfer("a", 2, 3, 1),
                    transfer("b", 2, 2, 3),
                    transfer("c", 1, 2, 1),
                ],
            ),
            (
                "transfer past one packet",
                vec![transfer("many", 2, 100, 2)],
            ),
            ("mixed", {
                let mut steps = vec![list(2, 1), transfer("x", 2, 3, 1), list(1, 2)];
                steps.extend(region(3, 2, 0x2_0000, 0x2_0800));
                steps.push(transfer("y", 1, 2, 2));
                steps.extend(region(2, 1, 0x2_0000, 0x3_0000));
                steps
            }),
        ];
        let mut dump = String::new();
        for (name, steps) in cases {
            writeln!(dump, "# {name}").unwrap();
            let segments = streaming_segments(steps, tt_isa::l1::PROGRAM_CACHE.len()).unwrap();
            for segment in segments {
                writeln!(
                    dump,
                    "segment {} streaming={} resident={} steps={} kernels={:?} waits={:?}",
                    segment.what,
                    segment.streaming,
                    segment.resident,
                    segment.steps,
                    segment.kernels,
                    segment.waits
                )
                .unwrap();
                for entry in &segment.entries {
                    let words: Vec<String> = entry.iter().map(|w| format!("{w:x}")).collect();
                    writeln!(dump, "  {}", words.join(" ")).unwrap();
                }
            }
        }
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("golden/stream_packets.txt");
        if std::env::var_os("TT_BLESS").is_some() {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, &dump).unwrap();
        }
        let golden = std::fs::read_to_string(&path).unwrap_or_else(|_| {
            panic!(
                "{} is missing: run streamed_packet_words_are_pinned with TT_BLESS=1",
                path.display()
            )
        });
        assert!(
            golden == dump,
            "the streamed packets' words changed from {}",
            path.display()
        );
    }

    #[test]
    fn separate_lists_share_one_with_a_wait_between_them() {
        let segs = control_segments(vec![list(2, 1), list(1, 2)]);
        assert_eq!(segs.len(), 1);
        assert_eq!(ops(&segs[0]), [op::READ, op::READ, op::WAIT, op::READ]);
        assert!(segs[0].kernels.is_empty() && segs[0].roles.is_none());
    }

    #[test]
    fn a_kernel_needs_no_wait_on_either_side_and_blocks_reuse_its_programs() {
        let roles = Arc::new([Vec::new(), Vec::new(), Vec::new()]);
        let (_, init) = crate::matmul::MatmulSemaphores::alone();
        let block = || {
            vec![
                list(2, 1),
                Step::Kernel {
                    roles: roles.clone(),
                    init: init.clone(),
                    mop: Box::new([None; 3]),
                    loops: Default::default(),
                    half: None,
                },
                list(1, 2),
            ]
        };
        let segs = control_segments([block(), block()].concat());
        assert_eq!(segs.len(), 1, "same programs: one list");
        assert_eq!(
            ops(&segs[0]),
            [
                op::READ,
                op::READ,
                op::KERNEL,
                op::READ,
                op::WAIT,
                op::READ,
                op::READ,
                op::KERNEL,
                op::READ
            ]
        );
        assert_eq!(segs[0].kernels, [2, 7]);
    }

    #[test]
    fn kernels_of_different_programs_share_a_list_when_resident() {
        let a = Arc::new([vec![tt_isa::sfpu::nop()], Vec::new(), Vec::new()]);
        let b = Arc::new([vec![tt_isa::sfpu::nop(); 2], Vec::new(), Vec::new()]);
        let (_, init) = crate::matmul::MatmulSemaphores::alone();
        let k =
            |roles: &Arc<[Vec<Instruction>; 3]>, init: &Vec<runtime::SemaphoreInit>| Step::Kernel {
                roles: roles.clone(),
                init: init.clone(),
                mop: Box::new([None; 3]),
                loops: Default::default(),
                half: None,
            };
        let segs = control_segments(vec![k(&a, &init), list(1, 1), k(&b, &init), k(&a, &init)]);
        assert_eq!(segs.len(), 1, "every program is resident: one list");
        assert!(segs[0].resident);
        assert_eq!(segs[0].kernel_roles.len(), 3);
        // Two distinct program sets, counted once each.
        assert_eq!(segs[0].resident_bytes, 4 + 8);
        // Other semaphore starting values: another setup, so another list.
        let mut other = init.clone();
        other[0].1 = 1;
        assert_eq!(control_segments(vec![k(&a, &init), k(&a, &other)]).len(), 2);
    }

    #[test]
    fn programs_too_large_to_cache_take_the_fixed_slots_one_set_per_list() {
        let words = (tt_isa::l1::PROGRAM_CACHE.len() / 2 / 4 + 1) as usize;
        let big = |n| Arc::new([vec![tt_isa::sfpu::nop(); n], Vec::new(), Vec::new()]);
        let (a, b) = (big(words), big(words + 1));
        let (_, init) = crate::matmul::MatmulSemaphores::alone();
        let k = |roles: &Arc<[Vec<Instruction>; 3]>| Step::Kernel {
            roles: roles.clone(),
            init: init.clone(),
            mop: Box::new([None; 3]),
            loops: Default::default(),
            half: None,
        };
        let segs = control_segments(vec![k(&a), k(&a), k(&b)]);
        assert_eq!(segs.len(), 2);
        assert!(!segs[0].resident && segs[0].kernels.len() == 2);
        // A resident kernel does not join a fixed-slot list either.
        let small = Arc::new([vec![tt_isa::sfpu::nop()], Vec::new(), Vec::new()]);
        assert_eq!(control_segments(vec![k(&a), k(&small)]).len(), 2);
    }

    #[test]
    fn a_list_holds_no_more_resident_programs_than_the_cache() {
        // Each just under the admission bound: two fit the region, three do not.
        let words = (tt_isa::l1::PROGRAM_CACHE.len() / 2 / 4) as usize - 16;
        let p = |n: usize| Arc::new([vec![tt_isa::sfpu::nop(); words - n], Vec::new(), Vec::new()]);
        let (_, init) = crate::matmul::MatmulSemaphores::alone();
        let steps = (0..3)
            .map(|n| Step::Kernel {
                roles: p(n),
                init: init.clone(),
                mop: Box::new([None; 3]),
                loops: Default::default(),
                half: None,
            })
            .collect();
        let segs = control_segments(steps);
        assert_eq!(
            segs.iter().map(|s| s.kernels.len()).collect::<Vec<_>>(),
            [2, 1]
        );
        assert!(segs
            .iter()
            .all(|s| s.resident_bytes <= tt_isa::l1::PROGRAM_CACHE.len()));
    }

    #[test]
    fn a_long_list_spills_into_the_next_at_the_limit() {
        let n = LIST_MAX as usize + 3;
        let segs = control_segments(vec![list(n, 1)]);
        assert_eq!(
            segs.iter().map(|s| s.entries.len()).collect::<Vec<_>>(),
            [LIST_MAX as usize, 3]
        );
        assert!(control_segments(vec![list(0, 1)]).is_empty());
    }

    /// A wedged tile is passed over for the next healthy one, and the search
    /// stops once enough are found -- a wedged tile after that is never probed.
    #[test]
    fn wedged_tiles_are_skipped_for_the_next_healthy_one() {
        let wedged = [2, 5];
        let mut probed = Vec::new();
        let (good, bad) = healthy_tiles(&[1, 2, 3, 4, 5, 6], 3, |t| {
            probed.push(t);
            Ok::<_, ()>(!wedged.contains(&t))
        })
        .unwrap();
        assert_eq!(good, [1, 3, 4]);
        assert_eq!(bad, [2]);
        assert_eq!(probed, [1, 2, 3, 4], "5 is never reached");
        // Too few healthy: every candidate tried, the caller reports the gap.
        let (good, bad) =
            healthy_tiles(&[2, 5, 7], 2, |t| Ok::<_, ()>(!wedged.contains(&t))).unwrap();
        assert_eq!((good, bad), (vec![7], vec![2, 5]));
        // Any other failure ends the search.
        assert_eq!(
            healthy_tiles(&[1, 2], 2, |t| if t == 1 { Err("io") } else { Ok(true) }),
            Err("io")
        );
    }

    /// Both errors say the tile, that software cannot clear it, and what does.
    #[test]
    fn a_wedged_tile_says_what_clears_it() {
        let e = RunError::Wedged {
            tile: (1, 2),
            roles: vec![tt_isa::tensix::Core::T1],
        };
        let text = e.to_string();
        assert!(text.contains("tile (1,2) is wedged"), "{text}");
        assert!(text.contains("T1") && text.contains("tt-smi -r"), "{text}");
        let e = SessionError::TooFewHealthy {
            asked: 4,
            healthy: 3,
            wedged: vec![(1, 2)],
        };
        let text = e.to_string();
        assert!(
            text.contains("only 3") && text.contains("(1, 2)") && text.contains("tt-smi -r"),
            "{text}"
        );
    }
}

/// What [`Session::pow`] raises to.
#[derive(Copy, Clone, Debug)]
pub enum PowExponent<'a> {
    /// An `F32` tensor of the base's shape.
    Tensor(&'a DramTensor),
    /// One value.
    Scalar(f32),
    /// An `I32` tensor of the base's shape, `as f32` first.
    Int(&'a DramTensor),
}

#[cfg(test)]
mod release_rect_tests {
    use super::release_rects;
    use tt_isa::noc::grid::Tensix;
    use tt_isa::noc::Noc0;

    /// The tiles of a NoC #0 `RET_ADDR_HI` broadcast word, `start <= end`.
    fn tiles_of(hi: u32) -> Vec<(u8, u8)> {
        let f = |s: u32| (hi >> s & 0x3f) as u8;
        let (ex, ey, sx, sy) = (f(0), f(6), f(12), f(18));
        (sy..=ey)
            .flat_map(|y| (sx..=ex).map(move |x| (x, y)))
            .collect()
    }

    /// A release reaches every unit but the leader exactly once and no other tile, within
    /// `BARRIER_RECTS_MAX`, for every unit count from 2 to the whole of a full and of a harvested
    /// grid, and with tiles missing (skipped as wedged). Too scattered a set gives `None`.
    #[test]
    fn a_release_reaches_every_unit_but_the_leader_once_and_nothing_else() {
        for grid in [Tensix::FULL, Tensix::from_enabled_column_count(12).unwrap()] {
            let all: Vec<(u8, u8)> = grid.tiles::<Noc0>().map(|t| (t.x(), t.y())).collect();
            let mut sets: Vec<Vec<(u8, u8)>> = (2..=all.len()).map(|n| all[..n].to_vec()).collect();
            // A few wedged tiles skipped from the whole grid.
            sets.push(
                all.iter()
                    .copied()
                    .enumerate()
                    .filter(|(i, _)| i % 37 != 5)
                    .map(|(_, t)| t)
                    .collect(),
            );
            for tiles in sets {
                let Some(rects) = release_rects(&grid, &tiles) else {
                    continue;
                };
                assert!(rects.len() <= tt_isa::dm::BARRIER_RECTS_MAX as usize);
                let mut got: Vec<(u8, u8)> = Vec::new();
                for &(hi, acks) in &rects {
                    let t = tiles_of(hi);
                    assert_eq!(t.len() as u32, acks, "{} tiles", tiles.len());
                    got.extend(t);
                }
                got.sort_unstable();
                let mut want = tiles[1..].to_vec();
                want.sort_unstable();
                assert_eq!(got, want, "{} tiles", tiles.len());
            }
        }
        let grid = Tensix::FULL;
        let all: Vec<(u8, u8)> = grid.tiles::<Noc0>().map(|t| (t.x(), t.y())).collect();
        let checker: Vec<(u8, u8)> = all
            .iter()
            .copied()
            .filter(|&(x, y)| (x + y) % 2 == 0)
            .collect();
        assert_eq!(
            release_rects(&grid, &checker),
            None,
            "a checkerboard needs many rectangles"
        );
    }
}
