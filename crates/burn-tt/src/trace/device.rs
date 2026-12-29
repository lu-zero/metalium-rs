//! Settings and counters of a device's session that captures and replays read.

use crate::error::TtError;
use crate::{server, TtDevice};

/// GDDR bytes free on `device`, on its fullest channel and in all, once what is queued has run.
/// Dev-facing: what a run leaves (`docs/guide/attention.md`).
#[doc(hidden)]
pub fn gddr_free_bytes(device: TtDevice) -> Result<(u64, u64), TtError> {
    server::run(device, move |e, _| e.gddr_free_bytes())
}

/// `device`'s session host stages so far (`Session::host_times`): each stage's name, its time in
/// ms, its count and its write calls. Dev-facing: snapshots around a run tell which stage a
/// slowdown is in.
#[doc(hidden)]
pub fn host_stage_times(device: TtDevice) -> Result<Vec<(String, f64, u64, u64)>, TtError> {
    server::run(device, move |e, _| e.host_stage_times())
}

/// Give `device`'s timestamper `bytes` of L1 per tile, taken from the top of the program
/// cache (`Session::set_profile_buffer`; `None` restores the fixed 1,024-event buffer), so
/// [`TracedInference::run_profiled`] can stamp a larger replay. Call it before the capture:
/// it empties the program cache, and it is refused while a trace lives. Dev-facing.
#[doc(hidden)]
pub fn set_profile_buffer(device: TtDevice, bytes: Option<u64>) -> Result<(), TtError> {
    server::run(device, move |e, _| e.set_profile_buffer(bytes))
}

/// Count what each op of every trace captured on `device` from here on moves through GDDR, as the
/// profile mode does, without it (`Session::set_count_trace_bytes`): read back as each op's
/// `bytes` from [`TracedInference::ops`]. Host work only, so the simulator runs it. Dev-facing.
#[doc(hidden)]
pub fn set_count_trace_bytes(device: TtDevice, on: bool) -> Result<(), TtError> {
    server::run(device, move |e, _| e.set_count_trace_bytes(on))
}

/// Let the traces captured on `device` from here on reuse their own tensors' GDDR
/// (`Session::set_capture_reuse`, `docs/guide/l1-residency.md`): an intermediate freed during
/// a capture gives its slots to the capture's later ops, so a trace holds about what one layer's
/// intermediates take, not every layer's. Such a capture is planned for L1 residency too.
/// Returns the previous setting. Dev-facing.
#[doc(hidden)]
pub fn set_capture_reuse(device: TtDevice, on: bool) -> Result<bool, TtError> {
    server::run(device, move |e, _| e.set_capture_reuse(on))
}

/// Evict every unit's unprotected programs on `device`, including those live traces hold
/// (`Session::clear_unprotected_programs`; replays restore their own): lets the next capture pack
/// its programs from the cache base and begin a program segment without first hitting
/// [`TtError::ProgramsScattered`]. Dev-facing.
#[doc(hidden)]
pub fn clear_unprotected_programs(device: TtDevice) -> Result<(), TtError> {
    server::run(device, |e, _| e.clear_unprotected_programs())
}

/// Keep `bytes` at the top of each unit's L1 arena for a persistent region in every trace captured
/// on `device` from here on (`Session::set_l1_region`; 0 keeps none): the captured ops plan below
/// it, and a capture with an op that does not is refused by name.
/// `docs/guide/l1-residency.md`. Dev-facing.
#[doc(hidden)]
pub fn set_l1_region(device: TtDevice, bytes: u64) -> Result<(), TtError> {
    server::run(device, move |e, _| e.set_l1_region(bytes))
}

/// Plan captures on `device` from here on for L1 residency, in a region of at most `bytes` a unit
/// (0 turns it off; on when the device attaches, unless `TT_RESIDENCY=0`;
/// `Session::set_residency`, `docs/guide/l1-residency.md`). A capture that can run its
/// step twice ([`SharedStateTraces::capture`]) then keeps the planned trace, whose tensors move
/// between units' L1 where the plan says, and its plan, so a later capture of the same step runs
/// it once. Dev-facing.
#[doc(hidden)]
pub fn set_residency(device: TtDevice, bytes: u64) -> Result<(), TtError> {
    server::run(device, move |e, _| e.set_residency(bytes))
}

/// How many captures `device`'s session has begun, refused ones included
/// (`Session::probe_captures`): a gate counting what a build captured. Dev-facing.
#[doc(hidden)]
pub fn probe_captures(device: TtDevice) -> Result<u64, TtError> {
    server::run(device, |e, _| e.probe_captures())
}

/// Program bytes `device`'s trace replays have put back in the units' program caches since the
/// session opened: what paging the traces' programs costs a replay when they do not fit the cache
/// together. The host's writes (`Session::restored_bytes`, the card idle meanwhile), then the B
/// movers' copies from GDDR (`Session::mover_restored_bytes`). Dev-facing.
#[doc(hidden)]
pub fn probe_restored_bytes(device: TtDevice) -> Result<(u64, u64), TtError> {
    server::run(device, |e, _| e.probe_restored_bytes())
}

/// What every unit's program cache on `device` recorded since the last call, in unit order, and
/// logging on or off from here (`tt_kernels::program_cache::Event`): what a failed build's
/// program caches did. Dev-facing.
#[doc(hidden)]
pub fn probe_program_log(
    device: TtDevice,
    on: bool,
) -> Result<Vec<Vec<tt_kernels::program_cache::Event>>, TtError> {
    server::run(device, move |e, _| e.probe_program_log(on))
}

/// Every unit's NC waits since they were last taken, in tile cycles, zeroed: what B's waits for
/// its writer core are made of (`tt_kernels::session::Session::probe_nc_waits`; counted only by
/// firmware built with the profile feature). Dev-facing.
#[doc(hidden)]
pub fn probe_nc_waits(device: TtDevice) -> Result<Vec<[u32; 8]>, TtError> {
    server::run(device, |e, _| e.probe_nc_waits())
}
