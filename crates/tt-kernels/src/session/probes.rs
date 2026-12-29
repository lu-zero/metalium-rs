//! Switches gates and measurements set to break, watch or load a session on purpose; all off by default.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use tt_device::Transport;

use super::Session;
use crate::tensor::{self, TensorError};
use crate::trace;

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

/// Set [`ProbeBackground`] (or none), process-wide. Dev-facing: a timing probe, never a result.
#[doc(hidden)]
pub fn probe_background_stream(background: Option<ProbeBackground>) {
    *PROBE_BACKGROUND.lock().unwrap_or_else(|e| e.into_inner()) = background;
}

pub(super) fn probing_background() -> Option<ProbeBackground> {
    *PROBE_BACKGROUND.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) static PROBE_NORM_TAIL: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
pub(super) static NORM_TAILS_FREED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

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

pub(super) static REPAIR_VIEWS_IN_PLACE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The negative control of copy on repair (`step312_split_row`): with it on, a view whose
/// padding an op needs zero (`Session::meet`) is filled in place like a tensor that owns its
/// slots, instead of a copy, so a read view's repair writes its parent's datums past the view
/// (`tensor::DramTensor::read_view`). **Corrupts the parent.** Process-wide; a gate's control.
#[doc(hidden)]
pub fn probe_repair_views_in_place(on: bool) {
    REPAIR_VIEWS_IN_PLACE.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(super) static PROBE_ROW_MISROUTE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The negative control of [`Session::probe_row_delivery`]: with it on, each reader of a
/// [`RowScheme::Held`](crate::residency::RowScheme::Held) row reads from the next reader after
/// its holder instead, which holds nothing unless it is a holder too. Process-wide; dev-facing.
#[doc(hidden)]
pub fn probe_row_misroute(on: bool) {
    PROBE_ROW_MISROUTE.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(super) static PROBE_SHARE_OUTPUTS: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// The negative controls of [`Session::set_scratch_sharing`]. 1: a planned capture's outputs may lie in
/// other traces' scratch, as if its plan did not say they outlive it. 2: and such a capture is kept and
/// replayed over. 0: off.
/// Process-wide; dev-facing.
#[doc(hidden)]
pub fn probe_share_outputs(how: u32) {
    PROBE_SHARE_OUTPUTS.store(how, std::sync::atomic::Ordering::SeqCst);
}

pub(super) static PROBE_PAUSE_UNREBASED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control (`docs/guide/traced-execution.md`): with it on, a paused capture
/// ([`Session::paused`]) goes on without moving its barrier targets and generations past what
/// ran while it was paused, so its replay waits for barriers and generations it does not reach.
/// Process-wide; dev-facing.
#[doc(hidden)]
pub fn probe_pause_unrebased(on: bool) {
    PROBE_PAUSE_UNREBASED.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(super) static PROBE_PROFILED_MEASUREMENT: std::sync::atomic::AtomicBool =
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

pub(super) fn probing_stale_b() -> bool {
    PROBE_STALE_B.load(std::sync::atomic::Ordering::Relaxed)
}

pub(super) static PROBE_BUSY_TOPS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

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
pub(super) fn replay_walk() -> bool {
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

pub(super) fn checking_replay_records() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    CHECK_REPLAY_RECORDS.load(std::sync::atomic::Ordering::Relaxed)
        || *ENV.get_or_init(|| std::env::var("TT_CHECK_REPLAY_RECORDS").is_ok_and(|v| v == "1"))
}

pub(super) static PROBE_WRONG_RECORDS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A gate's negative control (`step354_program_segments`): the records kept of a segmented trace's
/// replay are wrong, which [`check_replay_records`] must catch. Process-wide.
#[doc(hidden)]
pub fn probe_wrong_replay_records(on: bool) {
    PROBE_WRONG_RECORDS.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(super) static PROBE_SKIP_RESTORE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A gate's negative control (`step226_paged_programs`, the simulator only): replays restore no
/// program another trace's took the room of, so they run whatever lies at their addresses.
/// Process-wide; never on silicon, where a stale program can hang a core.
#[doc(hidden)]
pub fn probe_skip_restore(on: bool) {
    PROBE_SKIP_RESTORE.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(super) static PROBE_CORRUPT_STORE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A gate's negative control (`step226_paged_programs`, the simulator only): traces captured from
/// here on keep zeros in GDDR for their programs' words, so a mover restore puts back zeros.
/// Process-wide; never on silicon, where a wrong program can hang a core.
#[doc(hidden)]
pub fn probe_corrupt_program_store(on: bool) {
    PROBE_CORRUPT_STORE.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(super) static PROBE_SKIP_STREAM_RESTORE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub(super) static PROBE_UNFENCED_STORE: AtomicBool = AtomicBool::new(false);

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

pub(super) fn unrepaired(which: u8) -> bool {
    PROBE_UNREPAIRED.load(Ordering::Relaxed) & which != 0
}

pub(super) static PROBE_VERIFY_ASIDE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
pub(super) static PROGRAMS_VERIFIED: AtomicU64 = AtomicU64::new(0);

/// Read back every program a measurement set aside once it is put back, and compare its words, in
/// a release build too (a debug build always does). Returns how many have been compared so far.
#[doc(hidden)]
pub fn probe_verify_aside(on: bool) -> u64 {
    PROBE_VERIFY_ASIDE.store(on, Ordering::SeqCst);
    PROGRAMS_VERIFIED.load(Ordering::Relaxed)
}

pub(super) static PROBE_FLIP_STAGED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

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

pub(super) fn probing_space() -> bool {
    PROBE_SPACE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Move unit `u`'s [`ProbeBackground`] reads, put at the front of its stream, to just after the
/// last op it ran in `capture` (a step's first ops may reach every unit), so they run under the
/// ops after it rather than hold that op up; the op records and `PAIR_CALL` positions follow.
pub(super) fn relocate_probe_background(capture: &mut trace::Capture, u: usize) {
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

/// The tiles a [`ProbeBackground`] unit reads a `READ_RUN`: 532 KB of `DATA`'s top.
const PROBE_BACKGROUND_WINDOW: usize = 128;

impl<T: Transport> Session<T> {
    /// [`ProbeBackground`]'s reads, at the front of the capture's streams on its units: each unit
    /// reads its tiles from its own start in the scratch tensor, `PROBE_BACKGROUND_WINDOW` at a time.
    pub(super) fn push_probe_background(&mut self, b: ProbeBackground) -> Result<(), TensorError> {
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
}
