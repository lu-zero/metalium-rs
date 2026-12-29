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

use tt_device::{Device, Transport};
use tt_isa::noc::grid::Tensix;
use tt_isa::noc::{Noc0, NocCoord};

use crate::dm::DataMover;
use crate::program_cache::ProgramCache;
use crate::runtime::{self, Resident, RoleImages};
use crate::tensor::{self, DramAlloc, DramTensor};
use crate::trace;

mod barrier_wait;
mod bringup;
mod capture;
mod dataflow;
mod enqueue;
mod error;
mod host_dma;
mod host_io;
mod host_times;
mod linking;
mod measure;
mod memory;
mod ops;
mod packed_io;
mod paused;
mod plan;
mod probe_loads;
mod probes;
mod profiling;
mod program_bytes;
mod program_store;
mod programs;
mod recovery;
mod replay;
mod segments;
mod settings;
mod snapshot;
mod stream_store;
mod submit;
#[cfg(test)]
mod tests;
mod trace_report;
mod trace_store;
mod tuning;
mod twins;
mod unit_queue;

pub use bringup::{tensix_grid, TileChoice, ALL_BABIES_HELD};
pub use dataflow::{BatchTable, DataflowProgress, DataflowStats};
pub use error::SessionError;
pub use host_io::Tilize;
pub use host_times::{HostStage, HostStageTotal, HostTimes};
pub(crate) use linking::{linked_groups, GROUP_MAX, LINKED_CHUNK, LINKED_LIST};
pub use measure::{
    BlockScores, MEASURE_COPIES_MOST, MEASURE_FINALISTS, MEASURE_GAIN, MEASURE_MOST,
    MEASURE_ROUNDS, MEASURE_RUNS, MEASURE_SPAN_US, MEASURE_STARTS, MEASURE_TIE, MEASURE_WARMUPS,
};
pub use ops::batched::BatchedLayout;
pub use ops::eltwise::PowExponent;
pub use probe_loads::RowLayout;
pub(crate) use probes::probing_row_stat;
pub use probes::{
    check_replay_records, probe_background_stream, probe_busy_ignore_tops,
    probe_corrupt_program_store, probe_flip_staged_store, probe_norm_tail, probe_norm_tail_count,
    probe_pause_unrebased, probe_profiled_measurement, probe_repair_views_in_place,
    probe_row_misroute, probe_row_stat_apply, probe_share_outputs, probe_skip_restore,
    probe_skip_stream_restore, probe_space_report, probe_stale_b, probe_unfenced_store,
    probe_unrepaired, probe_verify_aside, probe_wrong_replay_records, ProbeBackground, ProbeWrites,
    RowStatProbe, UNREPAIRED_ROOM, UNREPAIRED_SCATTERED, UNREPAIRED_SEGMENTS,
};
pub use program_bytes::{program_meter, program_meter_busiest};
pub use programs::{fused_placements, probe_fuse_mutation, probe_last_fused_at, FUSE_MIN_WORDS};
pub(crate) use recovery::RESET_BUDGET;
pub use recovery::{reset_thread_state, reset_tile, restart_roles, unwedge_tile};
pub use snapshot::{ReadSnapshot, Snapshot, SNAPSHOT_VERSION};
pub use submit::matmul_on;
pub use trace_report::TraceCalls;
pub use trace_store::StoredRegion;
pub use tuning::{
    refuse_retired_settings, row_stat_apply, row_stat_apply_fits, set_row_stat_apply,
    PrefetchAnchor, Spread, StreamOrder, ARGMAX_UNITS, PACKED_A_K_TILES, PREFETCH_UNITS,
    RESIDENCY_REGION, RMS_DIVIDE_TILES, ROW_STAT_APPLY_TILES, THIN_STREAM_K_TILES,
    THIN_STREAM_UNITS, THIN_STREAM_UNITS_BF16, TRACE_PIECE_BYTES, WEIGHT_LAYOUT_PREFETCH_CAP,
};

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
///
/// [`TraceError::Outlived`]: crate::trace::TraceError::Outlived
const OUTLIVED_CAPTURES: u32 = 3;

/// A chip opened for compute on one or more Tensix tiles, in the order the
/// module documentation gives.
pub struct Session<T: Transport> {
    dataflow: DataflowStats,
    dev: Device<T>,
    units: Vec<Unit>,
    grid: Tensix,
    images: RoleImages<'static>,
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
    /// The leader's release rectangles (`dm::BARRIER_RECTS`, [`release_rects`]): `None` where
    /// the units need more than `BARRIER_RECTS_MAX`, and barriers poll.
    ///
    /// [`release_rects`]: self::barrier_wait::release_rects
    release_rects: Option<Vec<(u32, u32)>>,
    /// One-row element-wise results and their packed twins ([`Session::set_packed_twins`]), by
    /// the result's placement: dropped when the result is freed or written in place.
    twins: Vec<(tensor::Slots, DramTensor)>,
    /// Constants' packed twins (`tensor::row_twins`): a product's one-row `A` that a capture
    /// neither made nor wrote, packed once outside it ([`Session::constant_twin`]); each also in
    /// `twins`. By the operand, then its twin.
    constant_twins: Vec<(tensor::WeakTensor, DramTensor)>,
    /// Constants' twins whose operand was written in place while a trace holds the twin: no
    /// operand's twin until [`Session::refresh_twins`] packs the new row into it again, before
    /// the next replay or capture (a replay reads it as the capture did).
    stale_twins: Vec<(tensor::WeakTensor, DramTensor)>,
    /// Constants' twins whose operand a later capture writes in place (a training step's update):
    /// packed again before every replay, while a trace holds them, and no operand's twin again.
    volatile_twins: Vec<(tensor::WeakTensor, DramTensor)>,
    /// The constants' twins the capture in progress made or read: an in-place write of their
    /// operand in it fails it ([`Session::drop_twin`]).
    capture_twins: Vec<tensor::Slots>,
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
    /// The most idle units a streamed product's prefetch takes ([`Session::set_stream_prefetch`];
    /// [`Session::set_prefetch_units`] is a whole-`K` product's): [`PREFETCH_UNITS`] by default,
    /// `TT_STREAM_PREFETCH_UNITS=<n>` at open.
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
    ///
    /// [`TraceError::Outlived`]: crate::trace::TraceError::Outlived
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
    /// [`Session::moved_replays`].
    moved_replays: u64,
    /// [`Session::stored_restores`].
    stored_restores: u64,
    /// [`Session::kept_replays`].
    kept_replays: u64,
    /// Whether both residency passes keep the whole region ([`residency_region_from_env`]).
    ///
    /// [`residency_region_from_env`]: self::tuning::residency_region_from_env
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
    /// [`Session::set_thin_stream_count`] for a product whose `B` is a stored BF16 weight:
    /// [`THIN_STREAM_UNITS_BF16`] by default, `TT_THIN_STREAM_UNITS_BF16=<n>` at open.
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
    /// Every run's phases since the last [`Session::take_profile`].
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
    ///
    /// [`Records`]: self::program_store::Records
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
    pending_frees: Vec<tensor::Slots>,
    /// For each paused capture ([`Session::paused`]): the serial the next tensor had when it
    /// paused, and the older ones dropped since, given back when it goes on.
    paused_at: Vec<(u64, Vec<tensor::Slots>)>,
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
    ///
    /// [`TraceError::Stale`]: crate::trace::TraceError::Stale
    epoch: u64,
    /// The last failure on the card, and the epoch when it was reported, which its recovery moves on
    /// then or as each mover starts again: what a capture open then reports ([`TraceError::Lost`]).
    ///
    /// [`TraceError::Lost`]: crate::trace::TraceError::Lost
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

impl<T: Transport> Session<T> {
    /// Whether the transport is the simulator, which picks the PRNG
    /// model's lane initialisation (`prng::Target`).
    pub fn is_simulated(&mut self) -> bool {
        self.dev.transport().is_simulated()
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

    /// Steps of GDDR ops completed on each unit so far, in unit order.
    pub fn steps_per_tile(&self) -> Vec<u64> {
        self.units.iter().map(|u| u.steps).collect()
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
}
