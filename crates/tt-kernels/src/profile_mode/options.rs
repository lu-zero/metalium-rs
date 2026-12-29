//! What a profile records: its detail, its counters and where a trace's window starts.

use tt_isa::dm::op;

use super::counters::CounterTable;
use super::samples::OpInfo;

#[cfg(doc)]
use super::{unit_pipes, waits, NcCounts, ReleaseSample, UnitTime, PREFETCH_MARKS};

/// How much of an op the movers stamp.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Detail {
    /// Only what bounds an op's phases (`tt_isa::dm::trace_mode::OPS`): ~8 events an op.
    #[default]
    Ops = 0,
    /// Every entry (`trace_mode::FULL`): data entries timed one by one, ~25 events an op, so a
    /// window holds about a third as many ops.
    Full = 1,
    /// [`Detail::Ops`], and each streamed pair's batches on every unit ([`unit_pipes`]): T0 and T2
    /// keep batch tables (`tt_isa::mailbox::trace_word::BATCHES`) that B stamps after the kernel,
    /// six events a batch, so a window holds fewer ops. The movers stamp as in `Ops`.
    Pipeline = 2,
    /// [`Detail::Ops`], and each barrier's phases on every unit (`trace_mode::RELEASE`): its
    /// arrival issued and landed, unit 0's sight of the count, its last release's acknowledgements
    /// and its multicast, and each unit's sight of the release ([`ReleaseSample`], `release.tsv`).
    /// Up to five more events a barrier.
    Release = 3,
}

/// The profile details, in [`Detail`]'s order, then [`Detail::Ops`] with NC's entry log (tile
/// counters at the default detail, [`ProfileOptions::stamp_column`]): what a trace op's stamp counts
/// are indexed by.
pub const DETAILS: usize = 5;

/// [`ProfileOptions::stamp_column`] of [`Detail::Ops`] with tile counters: its stamps, and NC's log.
pub const OPS_WITH_COUNTERS: usize = 4;

/// The profile mode's settings ([`crate::session::Session::profile_mode`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProfileOptions {
    pub detail: Detail,
    /// Also stamp the role runners (`START`, `PUSHED`, `RETIRED`). Off by default: role and mover
    /// stamps arriving together have been seen to lose events (`performance-log.md`).
    pub roles: bool,
    /// Stamp a replay a window at a time. Off, a replay is stamped whole, which overflows the stamp
    /// buffer for any trace of more than ~100 ops (the negative control of the window).
    pub window: bool,
    /// The op each trace's windows start at, and wrap back to ([`WindowFrom`]): a replay stamps the
    /// ops from it on, so a long trace's ops of interest are reached in a few replays, not after
    /// every window before them. None: from its first op.
    pub from: Option<WindowFrom>,
    /// Have the math role total each kernel's pushing and its waits for the coprocessor
    /// (`tt_isa::mailbox::trace_word::PUSH`), which the mover stamps after the kernel's
    /// `ROLES_DONE`: [`UnitTime::push`]. Three mover stamps a kernel, no role stamps.
    pub push: bool,
    /// Have B add up what it did between its barriers (`tt_isa::dm::b_totals`, [`waits`]), in
    /// [`Detail::Ops`] and [`Detail::Release`]. No stamps.
    pub totals: bool,
    /// With [`ProfileOptions::totals`]: B also times every list entry by what it is, not only its
    /// records (`tt_isa::dm::trace_mode::ENTRIES`): what one request costs it, by kind. It costs
    /// ~94 cycles an entry, so ops bound by their entries run slower: off by default.
    pub entries: bool,
    /// The tile counters RISCV NC samples at each pair it is logged for ([`CounterTable`],
    /// [`NcCounts`]), in [`Detail::Ops`] or [`Detail::Pipeline`]. None by default. At the default
    /// detail they add NC's entry log and nothing to B's stamps, so an op too big for a window in
    /// the pipeline detail (its batches' stamps) can still be counted.
    pub counters: Option<CounterTable>,
}

/// Where a trace's windows start ([`ProfileOptions::from`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowFrom {
    /// The op at this index of the trace (`ops.tsv`'s `op`); past its end, the first.
    Op(usize),
    /// The first op with this label or model section (`TT_SECTIONS`); none, the first.
    Named(&'static str),
}

impl WindowFrom {
    /// The index its windows start at in a trace of `ops`.
    pub fn index(self, ops: &[OpInfo]) -> usize {
        match self {
            Self::Op(k) if k < ops.len() => k,
            Self::Op(_) => 0,
            Self::Named(name) => ops
                .iter()
                .position(|o| o.label == name || o.section == name)
                .unwrap_or(0),
        }
    }
}

impl Default for ProfileOptions {
    fn default() -> Self {
        Self {
            detail: Detail::Ops,
            roles: false,
            window: true,
            from: None,
            push: true,
            totals: true,
            entries: false,
            counters: None,
        }
    }
}

impl ProfileOptions {
    /// The mover's `tt_isa::dm::TRACE` word for this detail. [`Detail::Pipeline`] adds B's credit
    /// stamps (`trace_mode::CREDITS`) and NC's entry log (`trace_mode::NC_LOG`); tile counters at
    /// [`Detail::Ops`] add the log alone.
    pub fn trace_mode(&self) -> u32 {
        use tt_isa::dm::trace_mode as m;
        let detail = match self.detail {
            Detail::Ops if self.counters.is_some() => m::OPS | m::NC_LOG,
            Detail::Ops => m::OPS,
            Detail::Pipeline => m::OPS | m::CREDITS | m::NC_LOG,
            Detail::Full => m::FULL,
            Detail::Release => m::OPS | m::RELEASE,
        };
        let totals = match (self.counts_totals(), self.entries) {
            (false, _) => 0,
            (true, false) => m::TOTALS,
            (true, true) => m::TOTALS | m::ENTRIES,
        };
        detail | totals
    }

    /// Whether RISCV NC keeps its entry log (`tt_isa::dm::nc_log`), and the tile counters with it:
    /// the pipeline detail, or counters at the default detail.
    pub fn logs_nc(&self) -> bool {
        match self.detail {
            Detail::Pipeline => true,
            Detail::Ops => self.counters.is_some(),
            Detail::Full | Detail::Release => false,
        }
    }

    /// The column of a trace op's stamp counts ([`DETAILS`]) a replay's window is sized by.
    pub fn stamp_column(&self) -> usize {
        match self.detail {
            Detail::Ops if self.counters.is_some() => OPS_WITH_COUNTERS,
            d => d as usize,
        }
    }

    /// Whether B keeps its sums: the other details stamp what the sums count, or use the log the
    /// rows lie in.
    pub fn counts_totals(&self) -> bool {
        self.totals && matches!(self.detail, Detail::Ops | Detail::Release)
    }

    /// Events an entry headed by `op` may stamp, at most: its begin and end, the one event a
    /// launch (`KICK`) or a kernels' wait (`ROLES_DONE`) adds inside it, and after a wait the math
    /// role's two totals ([`ProfileOptions::push`]).
    /// A `BARRIER` adds its two `READ_BYTES` marks (as does a prefetch `GATHER`, which the
    /// caller counts: [`PREFETCH_MARKS`]). In [`Detail::Pipeline`] a wait adds its batch tables'
    /// base (`BATCH_BASE`); the caller counts their times, six a batch.
    pub fn stamps(&self, op: u32) -> u32 {
        let waits = matches!(op, op::KERNEL | op::KERNEL_WAIT);
        // A barrier's phases under the release detail: at most five, on unit 0.
        let phases = if self.detail == Detail::Release { 5 } else { 0 };
        let marks = if op == op::BARRIER { 2 + phases } else { 0 };
        let base = u32::from(waits && self.detail == Detail::Pipeline);
        marks
            + base
            + match self.detail {
                Detail::Ops | Detail::Release if !tt_isa::dm::trace_mode::ops_stamped(op) => 0,
                Detail::Pipeline if !tt_isa::dm::trace_mode::ops_stamped_with(op, true) => 0,
                _ if waits && self.push => 6,
                _ => 3,
            }
    }
}
