//! The profile mode: where the device's time goes, op by op, for any workload, eager or traced
//! (`Session::profile_mode`). One switch, no per-workload analysis.
//!
//! What it records, from the data movers' timestamps (`crate::profile`):
//!
//! * **Every eager op** (a `Session` submission, labelled by `Session::set_op_label`, which burn-tt
//!   sets to the Burn op or op part): its span on the card, from its first list's start to its last
//!   list's end on the unit where it ran longest. A profile syncs after each op, so ops are timed one
//!   at a time, without overlap.
//! * **Every captured op of every trace**, replay by replay. A long trace's stamps do not fit a tile's
//!   16 KiB stamp buffer (a 1.7B-parameter decode step is ~1,900 ops), so each replay stamps a
//!   *window* of its ops (`tt_isa::dm::TRACE_WINDOW`) and the next replay the next window, until every
//!   op has been seen, then round again. Nothing is replayed twice and nothing is added to a replay,
//!   so a trace that carries state is profiled as it runs. An op's span runs from the previous op's
//!   barrier to its own on unit 0, which arrives at every op's barrier: its own work there and its
//!   wait for the slowest unit.
//!
//! Each span is split by the kind of entry it spent its time in (`OpTime`): the barrier, the kernels'
//! wait, the control entries (launches, kernels, circular buffers, descriptor pokes), a replay's
//! fetches of its own stream and sections, B's waits for its writer core and for a prefetch's last
//! reads, and data movement. In the
//! default [`Detail::Ops`] the data entries are not stamped (they keep the mover's untraced fast
//! paths); their time is the span less the rest.
//!
//! **The card's GDDR reads over a replay** ([`unit_reads`], [`card_reads`]): every unit's B marks
//! the GDDR bytes it has issued (`tt_isa::mailbox::trace::READ_BYTES`) at each barrier's arrival and
//! release, and when a queued prefetch starts and when it has issued its last read. Between two
//! marks a unit's bytes are spread evenly; each unit's clock is put on unit 0's by the barrier
//! releases they share; the sum over units is the card's read rate in each op's span on unit 0,
//! in [`READ_BINS`] parts of it. Counted at issue, not landing, so a read is charged up to its
//! latency early (an op's first part can read above the card's rate); what B fetches of the
//! trace's own stream is counted too, and reads of other tiles' L1 are not.
//!
//! **A streamed pair's batches, unit by unit** ([`Detail::Pipeline`], [`unit_pipes`]): B's input
//! credits, which [`Detail::Ops`] already stamps (a pair's reader runs them as Reserve, Push,
//! Reserve, Push), give each batch's wait for a slot, its gather's issue and its wait for the reads
//! to land; T0's and T2's batch tables (`tt_isa::mailbox::BATCH_TIMES`), which B stamps after the
//! kernel, give when T0 waited for the batch, saw it and popped it, and when T2 waited for an
//! output slot, got it and pushed. Every time is on the unit's own clock, so no two tiles' clocks
//! are compared ([`PipeStats`]).

use std::collections::BTreeMap;

use crate::profile::Event;

mod attribute;
mod barriers;
pub mod breakdown;
mod bytes;
pub mod copies;
mod counters;
mod coverage;
pub mod entries;
pub mod layers;
pub mod limits;
mod logs;
pub mod mover;
mod nc;
mod op_tables;
mod options;
pub mod pairs;
mod pipe_tables;
mod pipes;
pub mod products;
mod profiler;
mod reads;
pub mod replays;
mod report;
mod samples;
pub mod traffic;
pub mod units;
pub mod waits;
mod windows;

use attribute::mover;
pub use attribute::{
    attribute_eager, attribute_entries, attribute_replay, EntryCost, EntryCosts, OpTime, TIMED,
};
pub use barriers::{unit_times, ReleasePhases, ReleaseSample, UnitBarrier, UnitMedian, UnitTime};
pub(crate) use bytes::expand_every_row;
use bytes::CHANNELS;
pub use bytes::{Hidden, OpBytes, Reuse, Touched, READ_SIZES};
pub use counters::CounterTable;
pub(crate) use coverage::note_readback;
pub use coverage::{readback_took, ThinCoverage, COVERED_SHARE};
pub use logs::{
    batch_log_cost, nc_log_cost, nc_samples, splice_batch_log, splice_nc_log, CROSS_CORE_SLACK,
};
pub use nc::{NcCounts, NcStats, COUNTER_MISS_CYCLES};
pub use op_tables::{CARD_READ_GBPS, FUSED_CYCLES_A_WORD, PUSH_BOUND_CYCLES_A_WORD};
pub use options::{Detail, ProfileOptions, WindowFrom, DETAILS, OPS_WITH_COUNTERS};
pub use pipes::{
    in_protocol_order, unit_pipes, Batch, PipeSample, PipeStats, RoleTotals, UnitBatches,
    UnitPipes, DROP_REASONS,
};
pub use profiler::Profiler;
pub use reads::{card_reads, unit_reads, ReadBins, UnitReads, PREFETCH_MARKS, READ_BINS};
pub use samples::{replay_wall, spans_past_walls, EagerSample, OpInfo, ReplayRecord, TraceSamples};
pub(crate) use windows::outruns_a_window;
pub use windows::{probe_window_events, probe_window_unflagged};

/// What a profile recorded: see the module documentation. Times are tile cycles;
/// `ticks_per_us` converts them.
#[derive(Clone, Debug, Default)]
pub struct ProfileReport {
    pub ticks_per_us: f64,
    pub eager: Vec<EagerSample>,
    /// Eager ops whose stamps outran a unit's buffer (16 KiB, ~1,000 events), by label: their time
    /// is not attributed. A single op of that size (a cast of a whole embedding table, say) is
    /// rarely what a profile is for; [`Detail::Ops`] keeps them few.
    pub eager_overflowed: BTreeMap<&'static str, u32>,
    /// By the session's trace id.
    pub traces: BTreeMap<u64, TraceSamples>,
    /// With [`ProfileOptions::counters`]: per unit with a mover, the table generation its NC took
    /// up and what it refused of it (0 for nothing).
    pub counter_status: Vec<(u16, u32, u32)>,
    /// What each counter read counts, in the table's order ([`CounterTable::names`]).
    pub counter_names: Vec<&'static str>,
}

/// `bytes` moved in `us` microseconds, in GB/s (`0` for no time).
fn gbps(bytes: u64, us: f64) -> f64 {
    if us > 0.0 {
        bytes as f64 / us / 1e3
    } else {
        0.0
    }
}

fn median(mut v: Vec<u64>) -> u64 {
    if v.is_empty() {
        return 0;
    }
    v.sort_unstable();
    v[v.len() / 2]
}

/// The `q` quantile of `v` (the sample nearest `q` of the way from the least to the greatest, as
/// the benches' `Stats` take it), 0 for none.
fn quantile(mut v: Vec<u64>, q: f64) -> u64 {
    if v.is_empty() {
        return 0;
    }
    v.sort_unstable();
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// A label as a table shows it.
fn named(label: &str) -> &str {
    if label.is_empty() {
        "(unlabelled)"
    } else {
        label
    }
}

impl ProfileReport {
    fn us(&self, cycles: u64) -> f64 {
        if self.ticks_per_us > 0.0 {
            cycles as f64 / self.ticks_per_us
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests;
