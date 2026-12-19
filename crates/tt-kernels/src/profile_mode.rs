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
use std::fmt::Write as _;

use tt_device::trace::TraceEvent;
use tt_isa::dm::op;
use tt_isa::mailbox::trace as ev;

use crate::profile::{Event, RoleTotal};

pub mod breakdown;
pub mod copies;
pub mod entries;
pub mod layers;
pub mod limits;
pub mod mover;
pub mod pairs;
pub mod products;
pub mod replays;
pub mod traffic;
pub mod units;
pub mod waits;

/// The `READ_BYTES` marks a prefetch `GATHER` (`tt_isa::dm::record::GATHER_PREFETCH`) stamps: when
/// it is queued and when its last read is issued, which may be under a later op.
pub const PREFETCH_MARKS: u32 = 2;

/// Parts of an op's span the card's read rate is told in ([`TraceSamples::reads`]).
pub const READ_BINS: usize = 8;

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

/// What RISCV NC samples at each pair ([`tt_isa::dm::nc_counters`]): up to
/// [`tt_isa::dm::nc_counters::MAX_READS`] words to read, and the writes that arm the banks, made
/// once when NC takes the table up. Built only through [`CounterTable::new`], which checks every
/// access as NC will.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CounterTable {
    reads: [u32; tt_isa::dm::nc_counters::MAX_READS as usize],
    writes: [[u32; 2]; tt_isa::dm::nc_counters::MAX_WRITES as usize],
    counts: u32,
    /// What each read counts, as the summary names it ([`CounterTable::named`]); empty where the
    /// table was made from addresses.
    names: [&'static str; tt_isa::dm::nc_counters::MAX_READS as usize],
}

impl CounterTable {
    /// A table of `reads` and `writes`, or what [`tt_isa::dm::nc_counters::check`] refuses.
    pub fn new(reads: &[u64], writes: &[(u64, u32)]) -> Result<Self, u32> {
        use tt_isa::dm::nc_counters as c;
        let mut table = CounterTable {
            reads: [0; c::MAX_READS as usize],
            writes: [[0; 2]; c::MAX_WRITES as usize],
            counts: c::counts(reads.len() as u32, writes.len() as u32),
            names: [""; c::MAX_READS as usize],
        };
        if reads.len() > table.reads.len() || writes.len() > table.writes.len() {
            return Err(c::BAD_COUNTS);
        }
        for (r, &a) in table.reads.iter_mut().zip(reads) {
            *r = u32::try_from(a).map_err(|_| c::BAD_COUNTS)?;
        }
        for (w, &(a, v)) in table.writes.iter_mut().zip(writes) {
            *w = [u32::try_from(a).map_err(|_| c::BAD_COUNTS)?, v];
        }
        match c::check(table.counts, &table.reads, &table.writes) {
            0 => Ok(table),
            refused => Err(refused),
        }
    }

    /// The tile's wall clock's low word, then one counter of each bank `counters` name, then the
    /// NoC counters `niu` names (`(noc, index)`), with the writes that start each bank under the
    /// counter's select. One counter a bank (a bank shows one select at a time), and none of the L1
    /// bank's: choosing its ports writes [`tt_isa::perf::L1_MUX`], which no card has been seen to
    /// take yet. Unpack's selects are 0 to 10 and Pack's 11 to 18 (`tt_isa::perf`).
    pub fn of_counters(counters: &[tt_isa::perf::Counter], niu: &[(u8, u8)]) -> Result<Self, u32> {
        use tt_isa::perf::{self, Bank};
        let mut reads = vec![tt_isa::tensix::timestamper::WALL_CLOCK_L];
        let mut writes = Vec::new();
        for (i, c) in counters.iter().enumerate() {
            let own = match c.bank {
                Bank::Unpack => c.select <= 10,
                Bank::Pack => (11..=18).contains(&c.select),
                Bank::L1 => false,
                Bank::Threads | Bank::Math => true,
            };
            if !own || c.mux.is_some() || counters[..i].iter().any(|o| o.bank == c.bank) {
                return Err(tt_isa::dm::nc_counters::BAD_COUNTS);
            }
            let r = c.bank.regs();
            reads.push(r.count);
            writes.extend([
                (r.period, perf::PERIOD_MAX),
                (r.mode, c.mode_word()),
                (r.control, 0),
                (r.control, perf::START),
            ]);
        }
        reads.extend(
            niu.iter()
                .map(|&(noc, index)| perf::niu::counter(noc, index)),
        );
        CounterTable::new(&reads, &writes)
    }

    /// A set by name, for `TT_PROFILE_COUNTERS`: the tile's wall clock and, at most one a bank,
    /// the counters that tell an op's kinds of time apart. `compute`: the matrix unit busy, math
    /// with its operands, T1's next instruction held back. `pack`: math (either unit) busy, the
    /// packer busy, T2 held back. `unpack`: math busy, unpacker A busy, T0 held back. `noc`: the
    /// 64-byte words NoC 0 brought in, and each NoC's write acknowledgements and words sent.
    pub fn named(set: &str) -> Result<Self, String> {
        use tt_isa::perf::{niu, Counter};
        let (counters, niu_reads, names): (&[Counter], &[(u8, u8)], &[&'static str]) = match set {
            "compute" => (
                &[Counter::FPU, Counter::SOURCE_READY, Counter::STALLED[1]],
                &[],
                &["FPU busy", "math had operands", "T1 held back"],
            ),
            "pack" => (
                &[Counter::MATH, Counter::PACKER, Counter::STALLED[2]],
                &[],
                &["math busy", "packer busy", "T2 held back"],
            ),
            "unpack" => (
                &[Counter::MATH, Counter::UNPACK_A, Counter::STALLED[0]],
                &[],
                &["math busy", "unpacker A busy", "T0 held back"],
            ),
            "noc" => (
                &[],
                &[
                    (0, niu::READ_WORDS),
                    (0, niu::WRITE_ACKS),
                    (0, niu::WRITE_WORDS_SENT),
                    (1, niu::WRITE_ACKS),
                    (1, niu::WRITE_WORDS_SENT),
                ],
                &[
                    "NoC0 words read",
                    "NoC0 write acks",
                    "NoC0 words sent",
                    "NoC1 write acks",
                    "NoC1 words sent",
                ],
            ),
            other => {
                return Err(format!(
                    "no counter set {other:?}: compute, pack, unpack or noc"
                ))
            }
        };
        let mut table = CounterTable::of_counters(counters, niu_reads)
            .map_err(|e| format!("counter set {set:?} refused at {e}"))?;
        table.names[0] = "cycles";
        for (n, &name) in table.names[1..].iter_mut().zip(names) {
            *n = name;
        }
        Ok(table)
    }

    /// What each read counts ([`CounterTable::named`]), the wall clock's first.
    pub fn names(&self) -> &[&'static str] {
        &self.names[..(self.counts & 0xff) as usize]
    }

    /// The words read at each sample, in order.
    pub fn reads(&self) -> &[u32] {
        &self.reads[..(self.counts & 0xff) as usize]
    }

    /// The writes made when NC takes the table up, in order.
    pub fn writes(&self) -> &[[u32; 2]] {
        &self.writes[..(self.counts >> 8) as usize]
    }

    /// The table's words from [`tt_isa::dm::nc_counters::COUNTS`] on: the counts, the reads, the
    /// writes.
    pub fn words(&self) -> Vec<u32> {
        let mut w = vec![self.counts];
        w.extend(self.reads);
        w.extend(self.writes.iter().flatten());
        w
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

/// Where one op's time went on the card, in tile cycles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpTime {
    /// From the previous op's end (its barrier, or its list's end) to this op's. Under split
    /// barriers each op's own deferred wait ([`OpTime::deferred`]) is moved into it from the next.
    pub span: u64,
    /// In `BARRIER` entries: arriving, and waiting for the slowest unit; under split barriers
    /// with the wait B deferred into the next op added.
    pub barrier: u64,
    /// Under split barriers ([`tt_isa::dm::SPLIT_WAIT`]), stamped in this op's span: B's wait for
    /// the previous op's barrier, deferred until an entry of this op could not run under it.
    /// [`attribute_replay`] moves it, span and all, to the previous op's `barrier`; what of this
    /// op ran under the barrier (its control, a fetch) stays this op's. Not a share of the span.
    pub deferred: u64,
    /// Under split barriers: from the op's start to B's wait for the previous op's barrier
    /// ([`OpTime::deferred`]'s begin), what of the op B ran under that barrier, hidden behind it;
    /// 0 where no wait was stamped in the op. Its own work: a unit's sums row holds it too
    /// (`waits::UnitWork::hidden`).
    pub under: u64,
    /// In `KERNEL_WAIT`: waiting for the op's kernels to retire.
    pub kernels: u64,
    /// In `LAUNCH`, `KERNEL`, `CB`, `POKE` and `POKE_RUN` entries: the sum of [`OpTime::poke`],
    /// [`OpTime::launch`] and [`OpTime::cb`].
    pub control: u64,
    /// Of `control`: writing role descriptors (`POKE` entries, `POKE_RUN` records).
    pub poke: u64,
    /// Of `control`: posting a generation to the roles (`LAUNCH`, `KERNEL`).
    pub launch: u64,
    /// Of `control`: the pair's stream credits (`CB` entries).
    pub cb: u64,
    /// Of `cb`: B waiting for a free input slot (an input reserve): its kernels are behind.
    pub slot: u64,
    /// Of `cb`: B waiting for a batch's last reads to land (an input push).
    pub land: u64,
    /// B starting a pair: its checks of NC, the pair's dataflow initialized, the writer section
    /// posted (`tt_isa::dm::trace_mode::PAIR_START`). Replays, [`Detail::Ops`] and `Pipeline`.
    pub pair_start: u64,
    /// B patching a landed trace chunk and counting its progress
    /// (`tt_isa::dm::trace_mode::PATCH`). Replays, [`Detail::Ops`] and `Pipeline`.
    pub patch: u64,
    /// B issuing the next pair's first reader chunk ahead (`tt_isa::dm::trace_mode::READ_AHEAD`).
    /// Replays, [`Detail::Ops`] and `Pipeline`.
    pub read_ahead: u64,
    /// In `WAIT_CREDIT` and `CREDIT` entries ([`Detail::Pipeline`] only: multicast
    /// strips' frees and waits).
    pub credit: u64,
    /// B fetching the trace from GDDR: a chunk of its stream or of a `PAIR_CALL`'s reader section,
    /// read and waited for (`tt_isa::dm::trace_mode::FETCH`). Replays, [`Detail::Ops`] only.
    pub fetch: u64,
    /// B waiting for NC to finish a pair's writer section: NC's fetch of it and its writes
    /// (`tt_isa::dm::trace_mode::WRITER_WAIT`). [`Detail::Ops`] only: in `Full` it is data.
    pub writer: u64,
    /// B issuing what is left of a prefetch and waiting for it to land, before the kernel that
    /// reads it (`tt_isa::dm::trace_mode::PREFETCH_WAIT`): `B` read ahead that had not arrived.
    /// [`Detail::Ops`] only: in `Full` it is data.
    pub prefetch: u64,
    /// Moving data: the reads, writes, gathers and scatters ([`Detail::Full`]), or, in
    /// [`Detail::Ops`], the span less everything above: a remainder, not a measurement
    /// ([`breakdown::Breakdown`] splits it).
    pub data: u64,
    /// Of `data`, but in [`Detail::Full`] (0 there): B between a batch's slot and its push, less
    /// what it stamped inside: the batch's reads issued, each waiting for room in flight.
    pub issue: u64,
    /// Of `barrier`, in a trace: the wait of the op's last unit to arrive, in the same replay: what
    /// the barrier costs with nobody late. `None` where some unit's arrival was not kept.
    pub release: Option<u64>,
    /// [`Detail::Full`] only: the time between entries (the mover's own decode and dispatch).
    pub other: u64,
    /// Whether [`Detail::Full`] recorded it: `data` is then stamped and `other` the remainder.
    pub full: bool,
    /// The math role's pushing in the op's kernels on this unit ([`ProfileOptions::push`]): inside
    /// `kernels` and `data`, not a share of the span.
    pub push: u64,
    /// The math role's waits, after pushing, for the coprocessor to retire what it pushed.
    pub drain: u64,
    /// The instruction words the math role read and pushed (fused code's not counted). `push`
    /// near ~3.3 cycles a word is the runner's own rate: the kernel is bound by its pushing;
    /// far more, the pushes stalled on a full FIFO behind the backend or a semaphore.
    pub words: u64,
    /// Stamps the attribution dropped, a count: a begin whose kind was still open (the timestamper
    /// repeats or drops stamps written back to back, `tt_isa::mailbox::trace::BATCH_BASE`; no
    /// phase nests in itself, so the open one lost its end) or an end with nothing open. Not a
    /// share of the span.
    pub unmatched: u64,
    /// At most the cycles those dropped stamps moved into the remainder: for a repeated begin, the
    /// time since the first (whose phase is in no part); for an end with nothing open, the time
    /// since the stamp before it (its begin was lost there or later). An upper bound, in cycles.
    pub dropped: u64,
}

/// The most cycles a word an op's pushing may take and still count as bound by the pushing
/// (`ProfileReport`'s push table): the runner pushes at ~3.3 (`.ttinsn` experiment, card 0);
/// a push that waited on a full FIFO takes far more.
pub const PUSH_BOUND_CYCLES_A_WORD: f64 = 4.0;

/// The cycles a word fused code (`tt_isa::ttinsn`) takes to push, where the runner takes ~3.31
/// (`.ttinsn` experiment, card 0): what the push table's saving is estimated from.
pub const FUSED_CYCLES_A_WORD: f64 = 1.19;

/// The card's GDDR6 read rate, what a step's bytes are held against: its peak, 512 GB/s, which
/// reads reach on our movers (511.2 with one reader beside each channel and long entries,
/// performance scoreboard, tt-metal's adjacent gate). Not the 469 of every tile reading its own
/// share (the scoreboard's "120 tiles" row): that is a limit of how we read, not of the card.
pub const CARD_READ_GBPS: f64 = 512.0;

/// What one captured op moves through GDDR, summed over its units: counted from its entries when
/// the trace is stored, with records expanded as the movers expand them. Bytes are requested
/// lengths; host entries are not counted, and L1-to-L1 entries only in [`OpBytes::l1`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpBytes {
    /// Bytes read from GDDR.
    pub read: u64,
    /// Bytes written to GDDR.
    pub write: u64,
    /// Read entries: the mover's cost is per entry as much as per byte.
    pub reads: u64,
    /// Write entries.
    pub writes: u64,
    /// Of `read`, what `GATHER`s read into their `A` operand's slots (a product's activation).
    pub a: u64,
    /// Of `read`, what `GATHER`s read into their `B` operand's slots (its weights, or a cache).
    pub b: u64,
    /// Of `read`, what lists read ahead of the op, under the ops before it: an idle unit's
    /// `PREFETCH` list, a busy unit's `BUSY_PREFETCH` (`trace::OpRecord::ahead`). Not moved in
    /// the op's own span.
    pub ahead: u64,
    /// Of `read`, the bytes by GDDR channel and the NoC #0 endpoint (port) the read goes to, as
    /// the mover maps its rotation (`DramChannel::port_for`): where an op's reads land
    /// (`docs/guide/matmul.md`). A host-encoded read is not placed.
    pub endpoint: [[u64; PORTS]; CHANNELS],
    /// Of `endpoint`, what lists read ahead of the op (as `ahead` is of `read`).
    pub ahead_endpoint: [[u64; PORTS]; CHANNELS],
    /// Bytes moved L1 to L1, not through GDDR: `WRITE_L1`, `WRITE_L1_MCAST` (once, however many
    /// tiles its rectangle reaches) and `READ_L1` entries' lengths. Not in `read` or `write`.
    pub l1: u64,
    /// Entry slots counted (a record's every slot, a `PAIR` section's entries): what the op adds
    /// to its trace's `entries`.
    pub listed: u64,
    /// Of those, `COPY_WORDS` / `COPY_HALFWORDS` entries: a repack's in-L1 copies, one a piece.
    pub copies: u64,
    /// `reads` by size, each class up to [`READ_SIZES`]' bytes: whether an op's bytes come in few
    /// large requests or many small ones.
    pub sizes: [u64; READ_SIZES.len()],
    /// Of `reads`, those of lists that read ahead of the op (as `ahead` is of `read`).
    pub ahead_reads: u64,
    /// `READ_L1` entries: reads of a tile's L1, not of GDDR, not in `reads`.
    pub l1_reads: u64,
    /// Of `l1_reads`, those of another tile's L1, and their bytes: traffic on the NoC. Counted only
    /// where the reading tile is known ([`OpBytes::count_on`]).
    pub peer_reads: u64,
    pub peer_bytes: u64,
    /// Of `reads` and `read`, copies of programs back into the cache in the middle of a replay
    /// (`trace::PROGRAM_STORE`).
    pub program_reads: u64,
    pub program_bytes: u64,
    /// Its reads by GDDR channel, of those the ones read ahead of the op, and the bytes it writes by
    /// channel (`endpoint` has the bytes read).
    pub channel_reads: [u32; CHANNELS],
    pub ahead_channel_reads: [u32; CHANNELS],
    pub channel_writes: [u64; CHANNELS],
    /// Moves to or from places an index on the card chooses (`trace::placed_by_index`): in `read`,
    /// `write` and their counts, and in no figure by channel, endpoint or address.
    pub hidden: Hidden,
    /// `listed` by the core that steps through it and by kind ([`entries::Kinds`]).
    pub slots: [[u32; entries::Kind::COUNT]; 2],
    /// What each core runs with its records expanded.
    pub steps: [u32; 2],
    /// Kernels started, and the batches streamed through them (an input buffer's reserves: a
    /// streamed kernel takes any number). A kernel that streams none does one piece of work.
    pub launches: u32,
    pub batches: u32,
    /// Tile products: each `GATHER`'s rows by terms by columns, in whole tiles.
    pub products: u64,
    /// The moves core B makes, by what each costs it ([`mover::Move`]).
    pub moves: mover::Moves,
    /// What core B works through value by value in its own code ([`mover::Soft`]): tiles
    /// rearranged, words copied, datums picked, tiles laid out or filled.
    pub soft: mover::Softs,
    /// Of `sizes`, the reads that are entries of their own, not a record's.
    pub plain_sizes: [u64; READ_SIZES.len()],
    /// Core B's entries by the sum it adds their own time to (`tt_isa::dm::b_totals::of_entry`,
    /// from `ENTRIES`), a record once ([`OpBytes::timed`]), and what they expand to: an entry of
    /// its own one, a record its moves.
    pub timed: [u32; TIMED],
    pub timed_steps: [u32; TIMED],
}

/// The sums of core B's rows that hold its entries' own time (`tt_isa::dm::b_totals::ENTRIES` to
/// `CYCLES`).
pub const TIMED: usize = tt_isa::dm::b_totals::CYCLES - tt_isa::dm::b_totals::ENTRIES;

/// What [`OpBytes`] knows the size of and not the place ([`OpBytes::hidden`]). An upper bound: an
/// index that repeats writes its row once, and a page marked empty is not read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hidden {
    pub reads: u64,
    pub read: u64,
    pub writes: u64,
    pub write: u64,
}

/// The largest request, in bytes, of each size class of [`OpBytes::sizes`]: a 64-byte read, a tile
/// row or a few, a tile's face, a tile, and the largest request the NoC takes.
pub const READ_SIZES: [u32; 5] = [64, 256, 1024, 4160, 16384];

/// GDDR channels and the endpoints (ports) a channel has.
const CHANNELS: usize = tt_isa::dram::CHANNELS as usize;
const PORTS: usize = tt_isa::dram::PORTS as usize;

/// The GDDR ranges an op reads and writes, to count each byte of them once.
#[derive(Clone, Debug, Default)]
pub struct Touched {
    read: Vec<(u64, u64)>,
    write: Vec<(u64, u64)>,
    /// Of `read`, those a product's operands are read by, with the unit that reads.
    products: Vec<(usize, u64, u64)>,
    /// Reads of rows an index on the card chooses: where row 0 of the tensor lies, and the bytes.
    picked: Vec<(u64, u64)>,
    /// Of `read`, what the reading unit had written itself earlier in the op, in its stream's
    /// order: partial results put back and fetched again, or a value one op of a run hands the
    /// next on the same unit (a run keeps no barrier, so no other unit's). A read of an address
    /// the op writes only later reads another op's value.
    self_read: Vec<(u64, u64)>,
    /// Per unit, what it has written so far in the op: ranges that do not overlap, by start.
    written_by: std::collections::HashMap<usize, BTreeMap<u64, u64>>,
    /// The unit whose entries are counted now.
    pub(crate) unit: usize,
}

/// How an op goes back to the same memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reuse {
    /// Different GDDR addresses its reads begin at, of those known ([`OpBytes::hidden`]).
    pub addresses: u64,
    /// The address read most: how often, the bytes of its first read and its channel.
    pub hottest: u64,
    pub hottest_bytes: u64,
    pub hottest_channel: u8,
    /// Bytes it reads from where it also writes: partial results put back and fetched again (or a
    /// tensor changed in place).
    pub read_back: u64,
}

impl Touched {
    /// Its ranges by address. Before [`Self::distinct`], which merges them.
    pub fn reuse(&mut self) -> Reuse {
        // One range a place: an address written twice is still read back once.
        let written = replays::merged(self.write.clone());
        self.read.sort_unstable();
        let mut out = Reuse::default();
        for same in self.read.chunk_by(|a, b| a.0 == b.0) {
            let (at, end) = same[0];
            out.addresses += 1;
            if same.len() as u64 > out.hottest {
                out.hottest = same.len() as u64;
                out.hottest_bytes = end - at;
                out.hottest_channel = (at >> 40) as u8;
            }
            for &(at, end) in same {
                let first = written.partition_point(|w| w.1 <= at);
                out.read_back += written[first..]
                    .iter()
                    .take_while(|w| w.0 < end)
                    .map(|w| w.1.min(end) - w.0.max(at))
                    .sum::<u64>();
            }
        }
        out
    }

    /// A read of `e`'s tensor at a row not known (the host expands its index as 0).
    fn pick(&mut self, e: &[u32; 8]) {
        if matches!(
            e[0],
            op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL
        ) {
            let at = u64::from(e[1]) << 40 | u64::from(e[3]);
            self.picked.push((at, u64::from(e[5])));
        }
    }

    fn see(&mut self, e: &[u32; 8], product: bool) {
        if crate::trace::is_program_copy(e) {
            return;
        }
        let ranges = match e[0] {
            op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL => &mut self.read,
            op::WRITE => &mut self.write,
            _ => return,
        };
        let at = u64::from(e[1]) << 40 | u64::from(e[3]);
        let end = at + u64::from(e[5]);
        ranges.push((at, end));
        let mine = self.written_by.entry(self.unit).or_default();
        if e[0] == op::WRITE {
            // One range for what overlaps or touches it.
            let (mut a, mut b) = (at, end);
            let joined: Vec<(u64, u64)> = mine
                .range(..=end)
                .rev()
                .take_while(|(_, &e)| e >= at)
                .map(|(&s, &e)| (s, e))
                .collect();
            for (s, e) in joined {
                mine.remove(&s);
                (a, b) = (a.min(s), b.max(e));
            }
            mine.insert(a, b);
        } else {
            for (&s, &e) in mine.range(..end).rev().take_while(|(_, &e)| e > at) {
                self.self_read.push((s.max(at), e.min(end)));
            }
        }
        if product && e[0] != op::WRITE {
            self.products.push((self.unit, at, end));
        }
    }

    /// The bytes read and the bytes written, each byte once.
    pub fn distinct(mut self) -> [u64; 2] {
        [
            replays::covered(&mut self.read),
            replays::covered(&mut self.write),
        ]
    }
}

impl OpBytes {
    pub fn add(&mut self, o: &OpBytes) {
        self.read += o.read;
        self.write += o.write;
        self.reads += o.reads;
        self.writes += o.writes;
        self.a += o.a;
        self.b += o.b;
        self.ahead += o.ahead;
        self.l1 += o.l1;
        self.listed += o.listed;
        self.copies += o.copies;
        for (s, o) in self.sizes.iter_mut().zip(o.sizes) {
            *s += o;
        }
        for (s, o) in self.plain_sizes.iter_mut().zip(o.plain_sizes) {
            *s += o;
        }
        self.ahead_reads += o.ahead_reads;
        self.l1_reads += o.l1_reads;
        self.program_reads += o.program_reads;
        self.launches += o.launches;
        self.batches += o.batches;
        self.products += o.products;
        for (s, o) in self.moves.iter_mut().zip(o.moves) {
            *s += o;
        }
        for (s, o) in self.soft.iter_mut().zip(o.soft) {
            *s += o;
        }
        self.program_bytes += o.program_bytes;
        for (s, o) in self
            .slots
            .iter_mut()
            .flatten()
            .zip(o.slots.iter().flatten())
        {
            *s += o;
        }
        for (s, o) in self.steps.iter_mut().zip(o.steps) {
            *s += o;
        }
        for (s, o) in self.timed.iter_mut().zip(o.timed) {
            *s += o;
        }
        for (s, o) in self.timed_steps.iter_mut().zip(o.timed_steps) {
            *s += o;
        }
        self.peer_reads += o.peer_reads;
        self.peer_bytes += o.peer_bytes;
        self.hidden.reads += o.hidden.reads;
        self.hidden.read += o.hidden.read;
        self.hidden.writes += o.hidden.writes;
        self.hidden.write += o.hidden.write;
        for c in 0..CHANNELS {
            self.channel_reads[c] += o.channel_reads[c];
            self.ahead_channel_reads[c] += o.ahead_channel_reads[c];
            self.channel_writes[c] += o.channel_writes[c];
            for p in 0..PORTS {
                self.endpoint[c][p] += o.endpoint[c][p];
                self.ahead_endpoint[c][p] += o.ahead_endpoint[c][p];
            }
        }
    }

    /// `read` less the programs copied back: what it reads of its tensors.
    pub fn tensor_read(&self) -> u64 {
        self.read - self.program_bytes
    }

    /// Of [`Self::tensor_read`] and `write`, the bytes whose addresses are known: what distinct
    /// bytes are counted of.
    pub fn placed(&self) -> [u64; 2] {
        [
            self.tensor_read() - self.hidden.read,
            self.write - self.hidden.write,
        ]
    }

    /// Of `endpoint`, what was read in the op's own span: less what was read ahead.
    pub fn span_endpoint(&self) -> [[u64; PORTS]; CHANNELS] {
        let mut out = self.endpoint;
        for (o, a) in out.iter_mut().zip(&self.ahead_endpoint) {
            for (o, a) in o.iter_mut().zip(a) {
                *o -= a;
            }
        }
        out
    }

    /// Of [`Self::span_endpoint`], each channel's bytes over its endpoints.
    pub fn span_channels(&self) -> [u64; CHANNELS] {
        self.span_endpoint().map(|ports| ports.iter().sum())
    }

    /// What each channel moves in the op's own span, read and written, and the reads asked of it.
    pub fn channel_loads(&self) -> [(u64, u64); CHANNELS] {
        let read = self.span_channels();
        core::array::from_fn(|c| {
            (
                read[c] + self.channel_writes[c],
                u64::from(self.channel_reads[c] - self.ahead_channel_reads[c]),
            )
        })
    }

    /// Count `entries` (a list, a stream or a section; `PAIR` headers, credits and control entries
    /// move nothing) into `self`. A record that does not expand is counted as nothing: the capture
    /// validated it, so that does not happen.
    pub fn count(&mut self, entries: &[[u32; 8]]) {
        self.count_on(entries, None, entries::Core::B, None);
    }

    /// [`OpBytes::count`] of entries `core` runs on the tile at `on` (NoC #0), so its reads of other
    /// tiles' L1 are told from those of its own, with the GDDR ranges it moves added to `touched`.
    pub fn count_on(
        &mut self,
        entries: &[[u32; 8]],
        on: Option<(u32, u32)>,
        core: entries::Core,
        mut touched: Option<&mut Touched>,
    ) {
        use tt_isa::dm::{record, TILE_SLOT};
        self.listed += entries.len() as u64;
        let mut i = 0;
        while i < entries.len() {
            let head = entries[i];
            if head[0] == op::COPY_WORDS || head[0] == op::COPY_HALFWORDS {
                self.copies += 1;
            }
            use tt_isa::dataflow::{Action, Stream};
            match head[0] {
                op::KERNEL | op::LAUNCH => self.launches += 1,
                op::CB
                    if Stream::decode(head[1]) == Some(Stream::Input)
                        && Action::decode(head[2]) == Some(Action::Reserve) =>
                {
                    self.batches += 1;
                }
                record::GATHER => {
                    let terms = u64::from(record::gather_kt(head[1]));
                    self.products += u64::from(head[5]) * terms * u64::from(head[7]);
                }
                _ => {}
            }
            let n = tt_isa::dm::entry_span(head);
            let slots = n.min(entries.len() - i) as u32;
            self.slots[core as usize][entries::Kind::of(&head) as usize] += slots;
            let timed = tt_isa::dm::b_totals::of_entry(head[0])
                .filter(|_| core == entries::Core::B)
                .map(|w| w as usize - tt_isa::dm::b_totals::ENTRIES);
            let steps_before = self.steps[core as usize];
            if let Some(k) = timed {
                self.timed[k] += 1;
            }
            if record::is_record(head[0]) {
                let Some(rec) = entries.get(i..i + n) else {
                    return;
                };
                // A gather's `A` slots, from its header: `rows x kt` slots from `a_at`. One with
                // `A` resident reads only `B` (a packed `A`'s tiles are a `READ_RUN` of their
                // own, counted as reads, not as `A`).
                let by_index = crate::trace::placed_by_index(head[0]);
                let gathers = matches!(head[0], record::GATHER | record::GATHER_INDEXED);
                let a_slots = gathers.then(|| {
                    let (a_at, rows, kt) = (
                        head[2] as u64,
                        head[5] as u64,
                        record::gather_kt(head[1]) as u64,
                    );
                    if head[1] & record::GATHER_A_RESIDENT != 0 {
                        return 0..0;
                    }
                    let slot =
                        record::gather_a_tile_format(head[1]).map_or(TILE_SLOT, |f| f.slot_bytes());
                    a_at..a_at + rows * kt * slot
                });
                let read = match head[0] {
                    record::SELECT_ROWS => mover::Move::Select,
                    record::GATHER_INDEXED => mover::Move::Indexed,
                    _ => mover::Move::Gather,
                };
                let emit = |e: [u32; 8]| {
                    self.steps[core as usize] += 1;
                    self.moved(&e, core, read);
                    let of_a = a_slots.as_ref().is_some_and(|a| a.contains(&(e[4] as u64)));
                    // An indexed gather's index moves its `B` alone.
                    let placed = !by_index || of_a;
                    let len = self.entry(e, on, placed);
                    if let Some(t) = touched.as_deref_mut() {
                        match placed {
                            true => t.see(&e, gathers),
                            false => t.pick(&e),
                        }
                    }
                    if len > 0 && head[0] == record::GATHER {
                        match of_a {
                            true => self.a += len,
                            false => self.b += len,
                        }
                    }
                    Ok(())
                };
                let _ = if head[0] == record::SCATTER_ROWS {
                    // All-zero indices would be one row written once. Different ones, not a run
                    // upwards (a whole tile row in one write: the same bytes).
                    let (bound, mut seen) = (head[3], Vec::new());
                    let index = |at: u32| {
                        let k = seen.iter().position(|&s| s == at).unwrap_or_else(|| {
                            seen.push(at);
                            seen.len() - 1
                        });
                        bound.saturating_sub(1 + k as u32)
                    };
                    record::expand_writes(rec, index, emit)
                } else {
                    record::expand(rec, emit)
                };
            } else {
                self.steps[core as usize] += 1;
                self.moved(&head, core, mover::Move::Read);
                let before = self.sizes;
                self.entry(head, on, true);
                for ((p, a), b) in self.plain_sizes.iter_mut().zip(self.sizes).zip(before) {
                    *p += a - b;
                }
                if let Some(t) = touched.as_deref_mut() {
                    t.see(&head, false);
                }
            }
            if let Some(k) = timed {
                self.timed_steps[k] += self.steps[core as usize] - steps_before;
            }
            i += n;
        }
    }

    /// Count `e` among core B's moves; a read is a `read`, unless its tile is rearranged on the way.
    /// And what it gives core B to work through value by value ([`mover::Soft`]).
    fn moved(&mut self, e: &[u32; 8], core: entries::Core, read: mover::Move) {
        use mover::Move;
        if let (entries::Core::B, Some((soft, n))) = (core, mover::Soft::of(e)) {
            self.soft[soft as usize] += n;
        }
        let what = match e[0] {
            op::READ => read,
            op::READ_TRANSPOSED | op::READ_BROADCAST_COL => Move::Rearrange,
            op::COPY_WORDS | op::COPY_HALFWORDS => Move::Copy,
            op::READ_L1 | op::WRITE_L1 | op::WRITE_L1_MCAST => Move::L1,
            _ => return,
        };
        if core == entries::Core::B {
            self.moves[what as usize] += 1;
        }
    }

    /// Count one plain entry: the bytes it reads from GDDR (returned), or writes.
    /// `placed`: whether `e`'s GDDR address is the one the card will use ([`Self::hidden`]).
    fn entry(&mut self, e: [u32; 8], on: Option<(u32, u32)>, placed: bool) -> u64 {
        match e[0] {
            // A transposed or broadcast read is one tile slot, its length in the same word.
            op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL => {
                self.read += e[5] as u64;
                self.reads += 1;
                if crate::trace::is_program_copy(&e) {
                    self.program_reads += 1;
                    self.program_bytes += e[5] as u64;
                }
                let class = READ_SIZES.iter().position(|&s| e[5] <= s);
                self.sizes[class.unwrap_or(READ_SIZES.len() - 1)] += 1;
                if !placed {
                    self.hidden.reads += 1;
                    self.hidden.read += e[5] as u64;
                    return e[5] as u64;
                }
                let all = tt_isa::dram::Dram::from_usable_mask(u8::MAX);
                if let Some(ch) = u8::try_from(e[1]).ok().and_then(|c| all.channel(c)) {
                    let port =
                        ch.port_for(tt_isa::noc::niu::Niu::Noc0, (e[2] % PORTS as u32) as u8);
                    self.endpoint[ch.index() as usize][port as usize] += e[5] as u64;
                    self.channel_reads[ch.index() as usize] += 1;
                }
                e[5] as u64
            }
            op::WRITE => {
                self.write += e[5] as u64;
                self.writes += 1;
                if !placed {
                    self.hidden.writes += 1;
                    self.hidden.write += e[5] as u64;
                } else if let Some(c) = self.channel_writes.get_mut(e[1] as usize) {
                    *c += e[5] as u64;
                }
                0
            }
            op::WRITE_L1 | op::WRITE_L1_MCAST | op::READ_L1 => {
                self.l1 += e[5] as u64;
                if e[0] == op::READ_L1 {
                    self.l1_reads += 1;
                    if on.is_some_and(|on| on != (e[1], e[2])) {
                        self.peer_reads += 1;
                        self.peer_bytes += e[5] as u64;
                    }
                }
                0
            }
            _ => 0,
        }
    }
}

impl OpTime {
    fn finish(mut self, detail: Detail, mut data: u64) -> Self {
        if detail == Detail::Full {
            // `Full` stamps every `WAIT` as itself: moving data, not a prefetch's own stamp.
            data += std::mem::take(&mut self.prefetch);
        }
        let known = self.barrier
            + self.kernels
            + self.control
            + self.fetch
            + self.writer
            + self.prefetch
            + self.pair_start
            + self.patch
            + self.read_ahead
            + self.credit;
        match detail {
            Detail::Ops | Detail::Pipeline | Detail::Release => {
                self.data = self.span.saturating_sub(known);
                self.issue = self.issue.min(self.data);
            }
            Detail::Full => {
                self.full = true;
                self.issue = 0;
                self.data = data;
                self.other = self.span.saturating_sub(known + data);
            }
        }
        self
    }
}

/// Adds each stamped entry's time to its class.
#[derive(Default)]
struct Classes {
    open: Vec<(u32, u64)>,
    time: OpTime,
    data: u64,
    /// Inside an input batch, its slot granted and its push not begun: when it was granted, and
    /// what was stamped since.
    batch: Option<(u64, u64)>,
    /// When the last entry stamp was: what bounds a lost begin ([`OpTime::dropped`]).
    last: Option<u64>,
    /// When the op began, where known: what [`OpTime::under`] is counted from.
    since: Option<u64>,
    /// B's deferred waits (`SPLIT_WAIT`) made inside an entry still open, by its kind: a trace
    /// chunk's fetch releases a pending barrier before it reads (the mover's `before_fetch`).
    /// The wait is the barrier's, so it leaves the entry's time when the entry ends.
    nested: Vec<(u32, u64)>,
}

/// A `CB` entry's argument ([`tt_isa::dm::entry_arg`]) for the input stream's `action`.
const fn input_credit(action: tt_isa::dataflow::Action) -> u32 {
    tt_isa::dataflow::Stream::Input.word() << 2 | action.word()
}

impl Classes {
    fn see(&mut self, event: Event, t: u64) {
        match event {
            Event::Entry {
                begin: true,
                op,
                arg,
            } => {
                // No phase nests in itself: an open one of the kind lost its end, or this begin
                // is the timestamper's repeat of it. The later begin is kept.
                let begin = op | arg << 8;
                if let (tt_isa::dm::SPLIT_WAIT, Some(since)) = (begin, self.since) {
                    self.time.under = t.saturating_sub(since);
                }
                if let Some(at) = self.open.iter().position(|&(o, _)| o == begin) {
                    let (_, first) = self.open.remove(at);
                    self.time.unmatched += 1;
                    self.time.dropped += t.saturating_sub(first);
                }
                self.last = Some(t);
                self.open.push((begin, t));
                if op == op::CB && arg == input_credit(tt_isa::dataflow::Action::Push) {
                    if let Some((granted, stamped)) = self.batch.take() {
                        self.time.issue += t.saturating_sub(granted).saturating_sub(stamped);
                    }
                }
            }
            Event::Entry {
                begin: false,
                op,
                arg,
            } => {
                // An entry's detail, op and argument: a phase B stamps as a pseudo-entry
                // (`tt_isa::dm::trace_mode`) shares its op with another told apart by its argument.
                let end = op | arg << 8;
                if let Some(at) = self.open.iter().rposition(|&(o, _)| o == end) {
                    let (_, t0) = self.open.remove(at);
                    let mut d = t.saturating_sub(t0);
                    if end == tt_isa::dm::SPLIT_WAIT {
                        // Made inside the entries still open: theirs no longer.
                        for &(k, _) in &self.open {
                            match self.nested.iter_mut().find(|(n, _)| *n == k) {
                                Some((_, w)) => *w += d,
                                None => self.nested.push((k, d)),
                            }
                        }
                    } else if let Some(i) = self.nested.iter().position(|&(n, _)| n == end) {
                        d = d.saturating_sub(self.nested.swap_remove(i).1);
                    }
                    if let Some((granted, stamped)) = &mut self.batch {
                        if t0 >= *granted {
                            *stamped += d;
                        }
                    }
                    use tt_isa::dataflow::Action;
                    use tt_isa::dm::trace_mode as m;
                    match end {
                        m::FETCH => self.time.fetch += d,
                        m::WRITER_WAIT => self.time.writer += d,
                        m::PREFETCH_WAIT => self.time.prefetch += d,
                        m::PAIR_START => self.time.pair_start += d,
                        m::PATCH => self.time.patch += d,
                        m::READ_AHEAD => self.time.read_ahead += d,
                        tt_isa::dm::SPLIT_WAIT => self.time.deferred += d,
                        _ => match op {
                            op::BARRIER => self.time.barrier += d,
                            op::KERNEL_WAIT => self.time.kernels += d,
                            op::POKE | tt_isa::dm::record::POKE_RUN => {
                                self.time.poke += d;
                                self.time.control += d;
                            }
                            op::LAUNCH | op::KERNEL => {
                                self.time.launch += d;
                                self.time.control += d;
                            }
                            op::CB => {
                                if arg == input_credit(Action::Reserve) {
                                    self.time.slot += d;
                                    self.batch = Some((t, 0));
                                } else if arg == input_credit(Action::Push) {
                                    self.time.land += d;
                                }
                                self.time.cb += d;
                                self.time.control += d;
                            }
                            op::WAIT_CREDIT | op::CREDIT => self.time.credit += d,
                            _ => self.data += d,
                        },
                    }
                } else {
                    self.time.unmatched += 1;
                    self.time.dropped += self.last.map_or(0, |l| t.saturating_sub(l));
                }
                self.last = Some(t);
            }
            Event::RolePush { what, amount } => match what {
                RoleTotal::Push => self.time.push += amount,
                RoleTotal::Drain => self.time.drain += amount,
                RoleTotal::Words => self.time.words += amount,
            },
            _ => {}
        }
    }

    fn take(&mut self, span: u64, detail: Detail) -> OpTime {
        let time = OpTime {
            span,
            ..std::mem::take(&mut self.time)
        };
        let data = std::mem::take(&mut self.data);
        self.open.clear();
        self.nested.clear();
        self.batch = None;
        time.finish(detail, data)
    }
}

fn mover(e: &TraceEvent) -> Option<(Event, u64)> {
    let event = Event::decode(e.token);
    let from_mover = (e.token >> 8) & 0xF == ev::MOVER;
    from_mover.then_some((event, e.cycles))
}

/// One eager op on one unit: its span from its first list's start to its last list's end, split by
/// class. `None` if the unit ran none of it.
pub fn attribute_eager(events: &[TraceEvent], detail: Detail) -> Option<OpTime> {
    let mut first = None;
    let mut last = None;
    let mut classes = Classes::default();
    for (event, t) in events.iter().filter_map(mover) {
        match event {
            Event::List { begin: true, .. } => {
                first.get_or_insert(t);
            }
            Event::List { begin: false, .. } => last = Some(t),
            other => classes.see(other, t),
        }
    }
    let (first, last) = (first?, last?);
    let mut time = classes.take(last.saturating_sub(first), detail);
    // A split barrier's wait (`SPLIT_WAIT`) is made by the list's end, in the op's own span.
    time.barrier += time.deferred;
    time.data = time.data.saturating_sub(time.deferred);
    time.issue = time.issue.min(time.data);
    Some(time)
}

/// One replay's stamps on unit 0 (from its last outermost list on: the replay's `CALL`), stamped
/// within the window `lo..` (`TRACE_WINDOW`): the ops whose span lies wholly inside it, in order.
/// With `lo == 0` the first is op 0, timed from the list's start; otherwise op `lo` is only partly
/// stamped and the first returned is op `lo + 1`.
pub fn attribute_replay(events: &[TraceEvent], lo: u32, detail: Detail) -> Vec<OpTime> {
    let stamps: Vec<(Event, u64)> = events.iter().filter_map(mover).collect();
    let start = stamps
        .iter()
        .rposition(|(e, _)| matches!(e, Event::List { begin: true, .. }))
        .unwrap_or(0);
    let mut since = match (lo, stamps.get(start)) {
        (0, Some((Event::List { begin: true, .. }, t))) => Some(*t),
        _ => None,
    };
    let mut classes = Classes {
        since,
        ..Classes::default()
    };
    let mut out = Vec::new();
    for &(event, t) in &stamps[start..] {
        classes.see(event, t);
        if let Event::Entry {
            begin: false,
            op: op::BARRIER,
            ..
        } = event
        {
            match since {
                Some(s) => out.push(classes.take(t.saturating_sub(s), detail)),
                None => {
                    classes.take(0, detail);
                }
            }
            since = Some(t);
            classes.since = since;
        }
    }
    // A split barrier's wait, stamped where B made it in the next op, is the barrier's: it moves,
    // span and all, to the op that arrived. The first op's is its predecessor's, which is not
    // here: it leaves the span. The last op's lies in what follows it, not closed.
    let mut moved = 0;
    for o in out.iter_mut().rev() {
        o.span += moved;
        o.barrier += moved;
        moved = o.deferred;
        o.span = o.span.saturating_sub(moved);
        // The remainder held it (only `OPS` stamps the wait, so never in `Full`).
        o.data = o.data.saturating_sub(moved);
        o.issue = o.issue.min(o.data);
    }
    if let Some(last) = out.last_mut() {
        let d = classes.time.deferred;
        last.span += d;
        last.barrier += d;
    }
    out
}

/// One entry kind's share of an op on unit 0 ([`attribute_entries`]), in tile cycles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EntryCost {
    /// Entries of the kind the op ran.
    pub count: u64,
    /// Inside them, from each one's begin stamp to its end.
    pub cycles: u64,
    /// Before them: from the end of the entry before (or the op's start) to each one's begin --
    /// the mover's decode and dispatch, and what runs unstamped there: a pair's handshake with
    /// its writer core, a stream chunk's or a reader section's fetch.
    pub gap: u64,
}

/// Each op's entries by kind (the head's first word), as [`attribute_replay`] splits a replay.
pub type EntryCosts = BTreeMap<u32, EntryCost>;

/// [`Detail::Full`]: one replay's ops on unit 0, as [`attribute_replay`] returns them (the same ops,
/// in the same order), each split by the kind of entry it ran. A `PAIR_CALL` itself is never
/// stamped: its reader section's entries are, and its handshake and its wait for the writer core
/// are the gaps before the entries that follow them.
/// One attribution window: the entries still open, their accumulated costs,
/// and whether this window is inside `lo..` (`timing`). A barrier end closes
/// the window and starts the next one.
#[derive(Default)]
struct EntryWindow {
    timing: bool,
    last: u64,
    open: Vec<(u32, u64)>,
    costs: EntryCosts,
}

impl EntryWindow {
    fn new(lo: u32, first: Option<&(Event, u64)>) -> Self {
        Self {
            timing: matches!((lo, first), (0, Some((Event::List { begin: true, .. }, _)))),
            last: first.map_or(0, |s| s.1),
            ..Self::default()
        }
    }

    fn begin(&mut self, op: u32, t: u64) {
        if self.open.is_empty() {
            self.costs.entry(op).or_default().gap += t.saturating_sub(self.last);
        }
        self.open.push((op, t));
    }

    /// Returns the costs of the window that just ended, if it was timed.
    fn end(&mut self, op: u32, t: u64) -> Option<EntryCosts> {
        if let Some(at) = self.open.iter().rposition(|&(o, _)| o == op) {
            let (_, t0) = self.open.remove(at);
            let c = self.costs.entry(op).or_default();
            c.count += 1;
            c.cycles += t.saturating_sub(t0);
        }
        self.last = t;
        if op != op::BARRIER {
            return None;
        }
        // An entry whose end fell outside the window never closes: the op ends here.
        self.open.clear();
        let done = std::mem::take(&mut self.costs);
        let timed = self.timing;
        self.timing = true;
        timed.then_some(done)
    }
}

pub fn attribute_entries(events: &[TraceEvent], lo: u32) -> Vec<EntryCosts> {
    let stamps: Vec<(Event, u64)> = events.iter().filter_map(mover).collect();
    let start = stamps
        .iter()
        .rposition(|(e, _)| matches!(e, Event::List { begin: true, .. }))
        .unwrap_or(0);
    let mut window = EntryWindow::new(lo, stamps.get(start));
    let mut out = Vec::new();
    for &(event, t) in &stamps[start..] {
        match event {
            Event::Entry {
                begin: true, op, ..
            } => window.begin(op, t),
            Event::Entry {
                begin: false, op, ..
            } => {
                if let Some(done) = window.end(op, t) {
                    out.push(done);
                }
            }
            _ => {}
        }
    }
    out
}

/// One replay's stamps on unit `unit`, whose barriers are `seq` in stream order, stamped within the
/// window `lo..hi` (`hi` 0 for none): each op it arrived at whose work is wholly stamped, as `(op,
/// time)`. The mover stamps a barrier when its count of the trace's barriers so far lies in the
/// window, counting an arrival as one and a wait as the barriers it stands for; this counts the
/// same way to tell which stamp is which. `None` if the stamps and `seq` do not line up.
/// The barrier currently open on one unit: when it arrived, the math role's
/// totals since the previous barrier, and B's waits for its writer so far.
struct BarrierSpan {
    arrive: u64,
    totals: [u64; 3],
    writer: u64,
    release: ReleasePhases,
}

/// B's wait for its writer since the last barrier. A begin of a wait still
/// open is the timestamper's repeat, or its end was lost: the later one wins.
#[derive(Clone, Copy)]
enum WriterWait {
    Idle,
    Open(u64),
}

impl WriterWait {
    fn stamp(&mut self, begin: bool, t: u64) -> u64 {
        match (*self, begin) {
            (Self::Open(t0), false) => {
                *self = Self::Idle;
                t.saturating_sub(t0)
            }
            (Self::Idle, false) => 0,
            (_, true) => {
                *self = Self::Open(t);
                0
            }
        }
    }

    fn clear(&mut self) {
        *self = Self::Idle;
    }
}

pub fn unit_times(
    events: &[TraceEvent],
    seq: &[UnitBarrier],
    unit: u16,
    lo: u32,
    hi: u32,
) -> Option<Vec<(usize, UnitTime)>> {
    let stamps: Vec<(Event, u64)> = events.iter().filter_map(mover).collect();
    let Some(start) = stamps
        .iter()
        .rposition(|(e, _)| matches!(e, Event::List { begin: true, .. }))
    else {
        return Some(Vec::new());
    };
    let mut pairs = Vec::new();
    let mut open: Option<BarrierSpan> = None;
    // The math role's totals since the last barrier: the work before the next arrival.
    let mut totals = [0u64; 3];
    let mut writing = WriterWait::Idle;
    let mut writer = 0u64;
    let mut deferred: Option<u64> = None;
    use tt_isa::dm::trace_mode as m;
    for &(event, t) in &stamps[start..] {
        match event {
            Event::Entry {
                begin: true,
                op: op::BARRIER,
                ..
            } => {
                writing.clear();
                open = Some(BarrierSpan {
                    arrive: t,
                    totals: std::mem::take(&mut totals),
                    writer: std::mem::take(&mut writer),
                    release: ReleasePhases::default(),
                });
            }
            Event::Entry {
                begin: false,
                op: op::BARRIER,
                ..
            } => {
                let BarrierSpan {
                    arrive,
                    totals,
                    writer,
                    release,
                } = open.take()?;
                let release = ReleasePhases {
                    entry: Some(t.saturating_sub(arrive)),
                    ..release
                };
                pairs.push((arrive, t, totals, writer, release));
            }
            Event::Release { phase, cycles } => {
                if let Some(b) = open.as_mut() {
                    b.release.see(phase, cycles, t.saturating_sub(b.arrive));
                } else if let Some((arrive, _, _, _, release)) = pairs.last_mut() {
                    // A split barrier's wait, made in the next op: the phases are still its.
                    release.see(phase, cycles, t.saturating_sub(*arrive));
                }
            }
            Event::Entry { begin, op, arg }
                if open.is_none() && op | arg << 8 == tt_isa::dm::SPLIT_WAIT =>
            {
                // B's wait deferred into the next op is the barrier's: it moves to the barrier's
                // wait and out of the next op's work, as `attribute_replay` moves it.
                match (begin, deferred.take()) {
                    (true, _) => deferred = Some(t),
                    (false, Some(t0)) => {
                        if let Some((arrive, release, _, _, phases)) = pairs.last_mut() {
                            *release += t.saturating_sub(t0);
                            phases.deferred =
                                Some((t0.saturating_sub(*arrive), t.saturating_sub(*arrive)));
                        }
                    }
                    (false, None) => {}
                }
            }
            Event::Entry { begin, op, arg } if op | arg << 8 == m::WRITER_WAIT => {
                writer += writing.stamp(begin, t);
            }
            Event::RolePush { what, amount } => totals[what as usize] += amount,
            _ => {}
        }
    }
    let mut pairs = pairs.into_iter();
    let mut out = Vec::new();
    let mut since = (lo == 0).then_some(stamps[start].1);
    let mut count = 0u32;
    for b in seq {
        if hi == 0 || (lo <= count && count < hi) {
            let (arrive, release, [push, drain, words], writer, phases) = pairs.next()?;
            if let (Some(k), Some(s)) = (b.arrival_of, since) {
                out.push((
                    k as usize,
                    UnitTime {
                        unit,
                        work: arrive.saturating_sub(s),
                        wait: release.saturating_sub(arrive),
                        push,
                        drain,
                        words,
                        writer,
                        release: phases,
                    },
                ));
            }
            since = Some(release);
        } else {
            since = None;
        }
        count += b.counts;
    }
    pairs.next().is_none().then_some(out)
}

/// One unit's GDDR reads in a replay ([`unit_reads`]), on its own clock.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UnitReads {
    /// `(from, to, bytes)`: what B issued between two of its `READ_BYTES` marks. The first mark
    /// of the replay counts from one before it that was not stamped, and is left out.
    pub spans: Vec<(u64, u64, u64)>,
    /// Its barriers' releases: `(the trace's barrier it waited for, when)`. An arrival waits for
    /// its own; a wait standing for `n` waits for the last of them.
    pub releases: Vec<(u32, u64)>,
    /// Its arrivals: `(the op it ran a share of, when it arrived at the op's barrier)`, the end of
    /// its work there.
    pub arrivals: Vec<(u32, u64)>,
    /// When the replay began (its outermost list), for its first op.
    pub begin: u64,
}

/// One replay's stamps on a unit whose barriers are `seq`, stamped within the window `lo..hi` (as
/// [`unit_times`]): its `READ_BYTES` marks as spans of time and its barrier releases. `None` if the
/// stamps and `seq` do not line up.
pub fn unit_reads(
    events: &[TraceEvent],
    seq: &[UnitBarrier],
    lo: u32,
    hi: u32,
) -> Option<UnitReads> {
    let stamps: Vec<(Event, u64)> = events.iter().filter_map(mover).collect();
    let Some(start) = stamps
        .iter()
        .rposition(|(e, _)| matches!(e, Event::List { begin: true, .. }))
    else {
        return Some(UnitReads::default());
    };
    let mut out = UnitReads {
        begin: stamps[start].1,
        ..Default::default()
    };
    let mut last_mark = None;
    let (mut begins, mut ends) = (Vec::new(), Vec::new());
    for &(event, t) in &stamps[start..] {
        match event {
            Event::ReadBytes { bytes } => {
                if let Some(from) = last_mark {
                    out.spans.push((from, t, bytes));
                }
                last_mark = Some(t);
            }
            Event::Entry {
                begin,
                op: op::BARRIER,
                ..
            } => {
                if begin {
                    begins.push(t);
                } else {
                    ends.push(t);
                }
            }
            _ => {}
        }
    }
    let (mut begins, mut ends) = (begins.into_iter(), ends.into_iter());
    let mut count = 0u32;
    for b in seq {
        if hi == 0 || (lo <= count && count < hi) {
            let arrive = begins.next()?;
            out.releases.push((count + b.counts - 1, ends.next()?));
            if let Some(k) = b.arrival_of {
                out.arrivals.push((k, arrive));
            }
        }
        count += b.counts;
    }
    (begins.next().is_none() && ends.next().is_none()).then_some(out)
}

/// The card's GDDR reads in one op's span on unit 0, in [`READ_BINS`] equal parts of it
/// ([`card_reads`]): who issued them, and how many of the op's own units were still working.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadBins {
    /// Every unit's bytes.
    pub all: [u64; READ_BINS],
    /// Of `all`, the bytes of units that ran a share of the op (arrived at its barrier): its own
    /// reads. The rest is units reading ahead for later ops.
    pub own: [u64; READ_BINS],
    /// The op's own units whose arrival lies past the part's start: still at work in it. A
    /// product's tail is the parts where few are.
    pub working: [u16; READ_BINS],
}

/// The card's GDDR reads in one replay: each unit's [`UnitReads`] (by unit, `None` where unknown)
/// put on unit 0's clock and summed into [`READ_BINS`] parts of each op's span there. Unit 0's
/// barriers are `seq0`; the ops are [`attribute_replay`]'s, from `first` (op 0 with `lo == 0`,
/// timed from the replay's start). A unit's clock is unit 0's plus the median of its releases'
/// offsets from unit 0's of the same barrier (a release reaches the tiles within a multicast's
/// flight).
pub fn card_reads(
    units: &[Option<UnitReads>],
    seq0: &[UnitBarrier],
    first: usize,
    lo: u32,
) -> Vec<(usize, ReadBins)> {
    let Some(Some(u0)) = units.first() else {
        return Vec::new();
    };
    // Unit 0's release of each barrier it waited for, and each op's end there.
    let release0: BTreeMap<u32, u64> = u0.releases.iter().copied().collect();
    let mut ends: BTreeMap<usize, u64> = BTreeMap::new();
    let mut count = 0u32;
    for b in seq0 {
        if let (Some(k), Some(&t)) = (b.arrival_of, release0.get(&(count + b.counts - 1))) {
            ends.insert(k as usize, t);
        }
        count += b.counts;
    }
    // Each op's span on unit 0: from the op before's end (the replay's start for op 0).
    let mut spans: Vec<(usize, i64, i64)> = Vec::new();
    for (&k, &end) in &ends {
        if k < first {
            continue;
        }
        let begin = match k.checked_sub(1) {
            Some(prev) => ends.get(&prev).copied(),
            None if lo == 0 => Some(u0.begin),
            None => None,
        };
        if let Some(begin) = begin.filter(|&b| b <= end) {
            spans.push((k, begin as i64, end as i64));
        }
    }
    let mut out: Vec<(usize, ReadBins)> = spans
        .iter()
        .map(|&(k, ..)| (k, ReadBins::default()))
        .collect();
    for u in units.iter().flatten() {
        let mut offsets: Vec<i64> = u
            .releases
            .iter()
            .filter_map(|&(n, t)| release0.get(&n).map(|&t0| t as i64 - t0 as i64))
            .collect();
        if offsets.is_empty() {
            continue;
        }
        offsets.sort_unstable();
        let offset = offsets[offsets.len() / 2];
        let arrivals: BTreeMap<usize, i64> = u
            .arrivals
            .iter()
            .map(|&(k, t)| (k as usize, t as i64 - offset))
            .collect();
        for (&(k, begin, end), (_, bins)) in spans.iter().zip(out.iter_mut()) {
            let width = (end - begin).max(1) as f64 / READ_BINS as f64;
            let own = arrivals.get(&k).copied();
            if let Some(arrive) = own {
                for (i, n) in bins.working.iter_mut().enumerate() {
                    if arrive as f64 > begin as f64 + i as f64 * width {
                        *n += 1;
                    }
                }
            }
            for &(from, to, bytes) in &u.spans {
                let (a, b) = ((from as i64 - offset) as f64, (to as i64 - offset) as f64);
                if b < begin as f64 || a > end as f64 {
                    continue;
                }
                for i in 0..READ_BINS {
                    let lo = begin as f64 + i as f64 * width;
                    let hi = lo + width;
                    let share = if b > a {
                        (hi.min(b) - lo.max(a)).max(0.0) / (b - a)
                    } else if (lo..hi).contains(&b) {
                        1.0
                    } else {
                        0.0
                    };
                    let part = (bytes as f64 * share).round() as u64;
                    bins.all[i] += part;
                    if own.is_some() {
                        bins.own[i] += part;
                    }
                }
            }
        }
    }
    out
}

/// One batch of a streamed pair on one unit ([`unit_pipes`]): when each step of it happened, in
/// tile cycles on the unit's own clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Batch {
    /// B began its input reserve: it wanted a slot for the batch.
    pub reserve: u64,
    /// The reserve returned: a slot was free (T0 had popped the batch that held it).
    pub granted: u64,
    /// B began its input push: the gather had issued the batch's last read (each waited for room
    /// under the stream's in-flight cap, so the earlier ones have landed).
    pub issued: u64,
    /// The push returned: the batch's reads had landed, and T0 may see it.
    pub landed: u64,
    /// T0 entering its input wait, the wait returning, and its pop (the batch unpacked).
    pub t0: [u64; 3],
    /// T2 entering its output reserve, the reserve returning, and its push (the batch packed).
    pub t2: [u64; 3],
    /// On a unit that hands what it reads to its NC to send on (a multicast sender,
    /// `tile_op::multicast`): B's transfer-stream reserve inside the batch, its begin and end, and
    /// its push, begin and end. The reserve waits for NC to free a half; the gather runs from its
    /// end to the push's begin. All zero on a unit that does not.
    pub transfer: [u64; 4],
    /// B's credit waits (`WAIT_CREDIT`) inside the batch, in cycles: a reader waiting for the
    /// strips its senders multicast.
    pub credit_wait: u64,
    /// B's credits (`CREDIT`) inside the batch, in cycles: a reader freeing its half for a sender.
    pub credit: u64,
    /// The run's role totals, on its last batch only ([`RoleTotals`]); zero on the others.
    pub roles: RoleTotals,
}

/// One streamed run's totals for each role, T0, T1 and T2 (`tt_isa::mailbox::ROLE_TOTAL_WORDS`,
/// from B's batch log record), in cycles, to within 64. What tells a role's feed from the
/// backpressure on it: its pushing a word ([`RoleTotals::cycles_a_word`]) near the runner's own
/// rate ([`PUSH_BOUND_CYCLES_A_WORD`]) is the core's cost a word, which fused code or the `MOP`
/// would cut; far above it, the pushes stalled on a full instruction FIFO behind a busy unit or a
/// semaphore, which they would not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoleTotals {
    /// Pushing instruction words.
    pub push: [u64; 3],
    /// After pushing, waiting for the coprocessor to retire them (each batch's drain).
    pub drain: [u64; 3],
    /// The words pushed (fused code's not counted).
    pub words: [u64; 3],
    /// Waiting on the stream before a batch: T0's input wait, T2's output reserve; T1's is 0.
    pub wait: [u64; 3],
    /// Retiring each batch in lockstep with the other roles (`retire_batch`).
    pub retire: [u64; 3],
}

impl RoleTotals {
    /// From a record's tail: [`tt_isa::mailbox::ROLE_TOTAL_WORDS`] a role, T0's first.
    pub fn from_words(v: &[u64]) -> Self {
        let n = tt_isa::mailbox::ROLE_TOTAL_WORDS as usize;
        let mut r = Self::default();
        for t in 0..3 {
            let at = |k: usize| v.get(n * t + k).copied().unwrap_or(0);
            r.push[t] = at(0);
            r.drain[t] = at(1);
            r.words[t] = at(2);
            r.wait[t] = at(3);
            r.retire[t] = at(4);
        }
        r
    }

    pub fn add(&mut self, o: &RoleTotals) {
        for t in 0..3 {
            self.push[t] += o.push[t];
            self.drain[t] += o.drain[t];
            self.words[t] += o.words[t];
            self.wait[t] += o.wait[t];
            self.retire[t] += o.retire[t];
        }
    }

    /// Role `t`'s pushing a word, cycles; `None` if it pushed nothing counted.
    pub fn cycles_a_word(&self, t: usize) -> Option<f64> {
        (self.words[t] > 0).then(|| self.push[t] as f64 / self.words[t] as f64)
    }

    /// Whether any role measured anything (an image or a run that kept no totals has none).
    pub fn any(&self) -> bool {
        *self != Self::default()
    }
}

impl Batch {
    /// B's reads of the batch: from its grant to their landing.
    pub fn read(&self) -> (u64, u64) {
        (self.granted, self.landed)
    }

    /// The batch's kernel: from T0 seeing it to T2 pushing it.
    pub fn kernel(&self) -> (u64, u64) {
        (self.t0[1], self.t2[2])
    }

    /// Whether B handed the batch's reads to its NC to send on ([`Batch::transfer`]).
    pub fn sent(&self) -> bool {
        self.transfer[1] != 0
    }
}

/// What RISCV NC did on one unit for one op, from its entry log (`tt_isa::dm::nc_log`,
/// [`splice_nc_log`]), in tile cycles: each record's entry lasts until the next record. On a
/// multicast sender (`tile_op::multicast`) a strip is a transfer wait (its B's gather done), a wait
/// for its readers' frees, the multicast, its acknowledgements, the ready word raised and copied,
/// and the transfer's pop; its own results are an output wait (its T2's push), a write and a pop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NcStats {
    /// Records the log kept, and those it lost (it was full: the op's NC time is short by theirs).
    pub records: u64,
    pub lost: u64,
    /// Transfer batches NC took from B (the transfer stream's waits): a multicast sender's strips,
    /// or a plain transfer's tiles.
    pub strips: u64,
    /// Output batches NC took from T2 (the output stream's waits).
    pub outputs: u64,
    /// Waiting for B's transfer batch: the strip's reads not landed.
    pub transfer_wait: u64,
    /// Popping a transfer batch (its writes drained first).
    pub transfer_pop: u64,
    /// Waiting for T2's output batch: the unit's own kernel behind.
    pub output_wait: u64,
    /// Popping an output batch (its writes drained first).
    pub output_pop: u64,
    /// `WAIT_CREDIT`s: a sender waiting for its readers' frees.
    pub credit_wait: u64,
    /// `CREDIT`s: raising a credit word (after the requests before it completed).
    pub credit: u64,
    /// Issuing a multicast run's requests.
    pub multicast: u64,
    /// Counting a multicast run's acknowledgements.
    pub settle: u64,
    /// Lone multicasts: a credit word's copy into readers.
    pub copy: u64,
    /// Writes: an output's scatter, `WRITE`, `WRITE_L1`.
    pub write: u64,
    /// Any other entry, and a list's start.
    pub other: u64,
    /// Between lists: from a list's end to the next list's start.
    pub idle: u64,
    /// The tile's counters over its pairs, where a table was set ([`NcCounts`]).
    pub counters: NcCounts,
}

/// What a tile's counters counted over one unit's pairs of one op ([`tt_isa::dm::nc_counters`]):
/// NC read them as it took each pair and once the pair's writes had landed. Sums over pairs (and,
/// added, over units and replays), each read's in the table's order; the greatest distances seen
/// from B's own stamps of the same pair, which say how well the samples bound the op.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NcCounts {
    /// Pairs sampled at both ends.
    pub pairs: u64,
    /// Samples whose other end was not in the log (it was full, or the window cut the pair).
    pub unpaired: u64,
    /// NC's clock from each pair's first sample to its last.
    pub cycles: u64,
    /// The reads' differences, each over its pair (as `u32`s, which wrap).
    pub deltas: [u64; tt_isa::dm::nc_counters::MAX_READS as usize],
    /// The most cycles from B's stamp of a pair's start (its begin) to NC's first sample of it.
    pub begin_after: Option<u64>,
    /// The most cycles from NC's last sample of a pair to the end of B's stamped wait for it: B's
    /// lag in seeing NC done, not a miss. NC samples last immediately before it publishes `DONE`
    /// (the mover's `nc_pair_done`), so the end sample is NC's own end by construction; B sees
    /// `DONE` at its next poll, which can follow a turn of pumping its prefetch.
    pub end_before: Option<u64>,
    /// Pairs whose first sample lies more than [`COUNTER_MISS_CYCLES`] after B's start of the pair:
    /// NC took it up late, so its counts may begin with what ran before.
    pub misses: u64,
    /// The most any pair lost to NC's late start, in millionths of the pair's window (its cycles
    /// from B's start to NC's last sample): the most a share undercounts the op's own start by.
    pub lost_ppm: u64,
    /// Units with a pair sampled at both ends (1 for one unit's op; added, over units and replays).
    pub units: u64,
}

impl NcCounts {
    /// One unit's samples on one op, `(kind, time, values)` in order, with B's stamps of each pair's
    /// start and of each of its waits for its writer's end.
    pub fn of(samples: &[(u32, u64, Vec<u32>)], starts: &[u64], writer_ends: &[u64]) -> NcCounts {
        use tt_isa::dm::nc_counters::{BEGIN, END_KIND};
        let mut c = NcCounts::default();
        let mut open: Option<(u64, &[u32])> = None;
        // A stamp is the pair's own only if it follows the sample before.
        let mut since = 0;
        // The open pair's begin bound.
        let mut begun = 0;
        for (kind, t, v) in samples {
            let after = since;
            since = *t;
            match *kind {
                BEGIN => {
                    c.unpaired += u64::from(open.is_some());
                    open = Some((*t, v));
                    begun = 0;
                    if let Some(&s) = starts.iter().rev().find(|&&s| s <= *t && s > after) {
                        c.begin_after = c.begin_after.max(Some(t - s));
                        begun = t - s;
                    }
                }
                END_KIND => {
                    let Some((b, before)) = open.take().filter(|(_, b)| b.len() == v.len()) else {
                        c.unpaired += 1;
                        continue;
                    };
                    c.pairs += 1;
                    c.cycles += t.saturating_sub(b);
                    for (d, (&x, &y)) in c.deltas.iter_mut().zip(before.iter().zip(v)) {
                        *d += u64::from(y.wrapping_sub(x));
                    }
                    let next = samples
                        .iter()
                        .map(|s| s.1)
                        .find(|&s| s > *t)
                        .unwrap_or(u64::MAX);
                    if let Some(&w) = writer_ends.iter().find(|&&w| w >= *t && w < next) {
                        c.end_before = c.end_before.max(Some(w - t));
                    }
                    c.misses += u64::from(begun > COUNTER_MISS_CYCLES);
                    let window = begun + t.saturating_sub(b);
                    c.lost_ppm = c.lost_ppm.max(begun * 1_000_000 / window.max(1));
                }
                _ => {}
            }
        }
        c.unpaired += u64::from(open.is_some());
        c.units = u64::from(c.pairs > 0);
        c
    }

    pub fn add(&mut self, o: &NcCounts) {
        self.pairs += o.pairs;
        self.unpaired += o.unpaired;
        self.cycles += o.cycles;
        for (d, x) in self.deltas.iter_mut().zip(o.deltas) {
            *d += x;
        }
        self.begin_after = self.begin_after.max(o.begin_after);
        self.end_before = self.end_before.max(o.end_before);
        self.misses += o.misses;
        self.lost_ppm = self.lost_ppm.max(o.lost_ppm);
        self.units += o.units;
    }
}

impl NcStats {
    /// One unit's records on one op, `(tag, time)` in order, and the records its log lost.
    pub fn of(records: &[(u32, u64)], lost: u64) -> NcStats {
        use tt_isa::dataflow::{Action, Stream};
        use tt_isa::dm::nc_log as l;
        let mut s = NcStats {
            records: records.len() as u64,
            lost,
            ..NcStats::default()
        };
        for (i, &(tag, t)) in records.iter().enumerate() {
            let arg = l::arg(tag);
            let (stream, action) = (Stream::decode(arg >> 2), Action::decode(arg & 3));
            if l::kind(tag) == l::CB && action == Some(Action::Wait) {
                match stream {
                    Some(Stream::Transfer) => s.strips += 1,
                    Some(Stream::Output) => s.outputs += 1,
                    _ => {}
                }
            }
            let Some(&(_, next)) = records.get(i + 1) else {
                continue;
            };
            let d = next.saturating_sub(t);
            let to = match (l::kind(tag), stream, action) {
                (l::CB, Some(Stream::Transfer), Some(Action::Wait)) => &mut s.transfer_wait,
                (l::CB, Some(Stream::Transfer), _) => &mut s.transfer_pop,
                (l::CB, Some(Stream::Output), Some(Action::Wait)) => &mut s.output_wait,
                (l::CB, Some(Stream::Output), _) => &mut s.output_pop,
                (l::WAIT_CREDIT, ..) => &mut s.credit_wait,
                (l::CREDIT, ..) => &mut s.credit,
                (l::MCAST, ..) if arg == 0 => &mut s.multicast,
                (l::MCAST, ..) => &mut s.copy,
                (l::SETTLE, ..) => &mut s.settle,
                (l::WRITE, ..) => &mut s.write,
                (l::END, ..) => &mut s.idle,
                _ => &mut s.other,
            };
            *to += d;
        }
        s
    }

    /// NC's time inside its lists.
    pub fn busy(&self) -> u64 {
        self.transfer_wait
            + self.transfer_pop
            + self.output_wait
            + self.output_pop
            + self.credit_wait
            + self.credit
            + self.multicast
            + self.settle
            + self.copy
            + self.write
            + self.other
    }

    pub fn add(&mut self, o: &NcStats) {
        self.records += o.records;
        self.lost += o.lost;
        self.strips += o.strips;
        self.outputs += o.outputs;
        self.transfer_wait += o.transfer_wait;
        self.transfer_pop += o.transfer_pop;
        self.output_wait += o.output_wait;
        self.output_pop += o.output_pop;
        self.credit_wait += o.credit_wait;
        self.credit += o.credit;
        self.multicast += o.multicast;
        self.settle += o.settle;
        self.copy += o.copy;
        self.write += o.write;
        self.other += o.other;
        self.idle += o.idle;
        self.counters.add(&o.counters);
    }
}

/// One unit's share of one op in a replay, from its streamed batches ([`unit_pipes`]), in tile
/// cycles. B's figures (`ring`, `issue`, `land`) and the roles' (`starve`, `kernel`, `out_wait`)
/// run on different cores at once, so the shares of `work` do not sum to one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipeStats {
    pub batches: u64,
    /// From the unit's previous barrier's release to its arrival at the op's.
    pub work: u64,
    /// Before the first batch's reserve: the op's control and anything before its pair.
    pub head: u64,
    /// B waiting for a slot ([`Batch::reserve`] to `granted`): its next reads not issued, the
    /// ring full of batches T0 had not popped.
    pub ring: u64,
    /// B running the gather (`granted` to `issued`): issuing the batch's reads, each waiting for
    /// room under the stream's in-flight cap (`dm::STREAM_CAP`), so most of the reads' flight is
    /// here, not in `land`.
    pub issue: u64,
    /// B waiting for the batch's last reads to land (`issued` to `landed`).
    pub land: u64,
    /// T0 waiting for a batch's data (its input wait).
    pub starve: u64,
    /// The batches' kernels, T0 seeing each to T2 pushing it ([`Batch::kernel`]).
    pub kernel: u64,
    /// T2 waiting for an output slot: NC behind on its writes.
    pub out_wait: u64,
    /// After the last batch's push to the barrier: the kernels' wait, NC's last writes.
    pub tail: u64,
    /// Reads in flight while a kernel ran: the overlap of the batches' [`Batch::read`] and
    /// [`Batch::kernel`] intervals.
    pub overlap: u64,
    /// From the first batch's grant to the last batch's push.
    pub pipe: u64,
    /// `pipe` had every batch's reads overlapped the kernel before (`r0 + Σ max(r_i, k_(i-1)) +
    /// k_last`): what a deeper ring could reach at the same read and kernel times.
    pub ideal: u64,
    /// Batches B handed to its NC to send on ([`Batch::sent`]): a multicast sender's strips.
    pub sent: u64,
    /// B waiting for a transfer half (NC still sending the strip before last), summed over the
    /// sent batches.
    pub transfer_ring: u64,
    /// B's gather of a sent batch, from its transfer reserve's end to its push's begin: the strip's
    /// GDDR reads issued.
    pub gather: u64,
    /// B's transfer push: waiting for the strip's reads to land.
    pub transfer_land: u64,
    /// B's credit waits inside its batches ([`Batch::credit_wait`]): a reader waiting for strips.
    pub credit_wait: u64,
    /// B's credits inside its batches ([`Batch::credit`]).
    pub credit: u64,
    /// The unit's NC on the op ([`NcStats`]), when its log was kept.
    pub nc: NcStats,
    /// The roles' totals over the op's runs on the unit ([`RoleTotals`]).
    pub roles: RoleTotals,
    /// Each batch's T0 pop to its T2 push, summed: how long a batch's input half outlives its
    /// consumption while its outputs pack (roadmap W2's (2): a gather guarded by the half's
    /// consumption, not its packing, would start this much earlier).
    pub packing_tail: u64,
}

impl PipeStats {
    /// A unit's batches for an op it worked on from `since` to `arrive`.
    pub fn of(since: u64, arrive: u64, batches: &[Batch]) -> PipeStats {
        let (Some(first), Some(last)) = (batches.first(), batches.last()) else {
            return PipeStats {
                work: arrive.saturating_sub(since),
                ..Default::default()
            };
        };
        let len = |(a, b): (u64, u64)| b.saturating_sub(a);
        let mut s = PipeStats {
            batches: batches.len() as u64,
            work: arrive.saturating_sub(since),
            head: first.reserve.saturating_sub(since),
            tail: arrive.saturating_sub(last.t2[2]),
            pipe: last.t2[2].saturating_sub(first.granted),
            ..Default::default()
        };
        let mut ideal = len(first.read());
        for (i, b) in batches.iter().enumerate() {
            s.ring += b.granted.saturating_sub(b.reserve);
            s.issue += b.issued.saturating_sub(b.granted);
            s.land += b.landed.saturating_sub(b.issued);
            s.starve += b.t0[1].saturating_sub(b.t0[0]);
            s.kernel += len(b.kernel());
            s.out_wait += b.t2[1].saturating_sub(b.t2[0]);
            if b.sent() {
                let t = b.transfer;
                s.sent += 1;
                s.transfer_ring += t[1].saturating_sub(t[0]);
                s.gather += t[2].saturating_sub(t[1]);
                s.transfer_land += t[3].saturating_sub(t[2]);
            }
            s.credit_wait += b.credit_wait;
            s.credit += b.credit;
            s.roles.add(&b.roles);
            s.packing_tail += b.t2[2].saturating_sub(b.t0[2]);
            if i > 0 {
                ideal += len(b.read()).max(len(batches[i - 1].kernel()));
            }
            for k in batches {
                let (r, q) = (b.read(), k.kernel());
                s.overlap += r.1.min(q.1).saturating_sub(r.0.max(q.0));
            }
        }
        s.ideal = ideal + len(last.kernel());
        s
    }

    /// These stats with the unit's NC on the op.
    pub fn with_nc(self, nc: NcStats) -> PipeStats {
        PipeStats { nc, ..self }
    }

    /// Whether the unit sent strips on the op: B handed batches to NC to send, or NC multicast.
    /// (NC's transfer waits alone do not say so: a plain transfer takes them too.)
    pub fn sender(&self) -> bool {
        self.sent > 0 || self.nc.multicast > 0
    }

    pub fn add(&mut self, o: &PipeStats) {
        self.batches += o.batches;
        self.work += o.work;
        self.head += o.head;
        self.ring += o.ring;
        self.issue += o.issue;
        self.land += o.land;
        self.starve += o.starve;
        self.kernel += o.kernel;
        self.out_wait += o.out_wait;
        self.tail += o.tail;
        self.overlap += o.overlap;
        self.pipe += o.pipe;
        self.ideal += o.ideal;
        self.sent += o.sent;
        self.transfer_ring += o.transfer_ring;
        self.gather += o.gather;
        self.transfer_land += o.transfer_land;
        self.credit_wait += o.credit_wait;
        self.credit += o.credit;
        self.nc.add(&o.nc);
        self.roles.add(&o.roles);
        self.packing_tail += o.packing_tail;
    }
}

/// A label's row of [`ProfileReport::sender_table`]: `(label, samples, units, every unit's sum,
/// senders, the senders' sum)`.
type SenderRow<'a> = (&'a str, u64, u64, &'a PipeStats, u64, &'a PipeStats);

/// One unit's batches on one op: `(unit, since, arrive, batches, nc)`, on the unit's clock (`since`
/// its previous barrier's release, `arrive` its arrival at the op's), with its NC's log.
pub type UnitBatches = (u16, u64, u64, Vec<Batch>, NcStats);

/// One op's [`PipeStats`] in one replay: its slowest unit's (most `work`), and the sum over the
/// `units` that streamed batches for it; and of those, the units that sent strips
/// ([`PipeStats::sender`]): their slowest and their sum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipeSample {
    pub slowest: PipeStats,
    pub sum: PipeStats,
    pub units: u64,
    pub slowest_sender: PipeStats,
    pub senders: PipeStats,
    pub sender_units: u64,
}

/// Why [`unit_pipes`] could not tell a pair's batches, an index into [`UnitPipes::dropped`]: its
/// reader stamped fewer input credits than two a batch of its table, or more; its table was
/// truncated (more batches than `mailbox::BATCH_TIMES_MAX`) or its roles' counts differed; it was
/// not in B's batch log (the log was full); another table began before its times were all read;
/// or the join broke the credit protocol's order ([`in_protocol_order`]).
pub const DROP_REASONS: [&str; 7] = [
    "fewer credits",
    "more credits",
    "truncated",
    "mismatched",
    "not in the log",
    "interrupted",
    "disordered",
];

/// How far apart two cores' times may stand against the credit protocol's order and still be
/// taken as in order, in cycles. B stamps a credit's end after publishing it, so the role it
/// frees may act before that stamp: by 6 cycles on card 0 (`1793635382`), and by 65-70 on a
/// pair's first input push once a gather's reads went straight to the NoC (`dm::ReadPlan`, card
/// 0, `1794613736`: T0's wait returned that far before B's push stamped its end); the roles' own
/// times are exact reads of the same counter. 128 cycles (~95 ns) is still a fortieth of such a
/// product's batch (~5,000 cycles), so a join off by a batch is not taken as in order.
pub const CROSS_CORE_SLACK: u64 = 128;

/// The host's half of the batch log (`tt_isa::dm::BATCH_LOG`): unit `u`'s stamps since its last
/// drain, each `BATCH_BASE` replaced by its record from `log` (the log's words after its count)
/// as a `BATCH_TABLE` and its `BATCH_TIME`s. A record's clock reads are the low word of the
/// counter the base was stamped with, so each is placed on the full counter exactly, counting back
/// from the base. A base whose record `log` lacks stays, and is dropped as not in the log. A
/// base naming a record already spliced is a copy the timestamper repeated (each record is
/// named once a drain): it becomes a `BATCH_REPEAT`, which [`unit_pipes`] counts.
pub fn splice_batch_log(events: Vec<TraceEvent>, log: &[u32]) -> Vec<TraceEvent> {
    use tt_isa::mailbox::{trace as ev, BATCH_TIME_WORDS};
    let mut out = Vec::with_capacity(events.len());
    let mut named = std::collections::BTreeSet::new();
    for e in events {
        let record = match Event::decode(e.token) {
            Event::BatchBase {
                record,
                log_full: false,
            } if (e.token >> 8) & 0xF == ev::MOVER => record as usize,
            _ => {
                out.push(e);
                continue;
            }
        };
        if !named.insert(record) {
            out.push(TraceEvent {
                token: ev::token_with(ev::MOVER, ev::BATCH_REPEAT, 0),
                cycles: e.cycles,
            });
            continue;
        }
        let Some(&header) = log.get(record) else {
            out.push(e);
            continue;
        };
        let n = (header & (ev::BATCH_TRUNCATED - 1)) as usize;
        let end = record + 1 + 2 * BATCH_TIME_WORDS as usize * n;
        let Some(times) = log.get(record + 1..end) else {
            out.push(e);
            continue;
        };
        out.push(TraceEvent {
            token: ev::token_with(ev::MOVER, ev::BATCH_TABLE, header),
            cycles: e.cycles,
        });
        let low = e.cycles as u32;
        out.extend(times.iter().map(|&t| TraceEvent {
            token: ev::token_with(ev::MOVER, ev::BATCH_TIME, 0),
            cycles: e.cycles.saturating_sub(u64::from(low.wrapping_sub(t))),
        }));
        // The roles' run totals after the times, at the base's time.
        let totals = 3 * tt_isa::mailbox::ROLE_TOTAL_WORDS as usize;
        if let Some(totals) = log.get(end..end + totals) {
            out.extend(totals.iter().map(|&v| TraceEvent {
                token: ev::token_with(ev::MOVER, ev::BATCH_TOTAL, total_detail(v)),
                cycles: e.cycles,
            }));
        }
    }
    out
}

/// A run total's [`tt_isa::mailbox::trace::BATCH_TOTAL`] detail: in units of
/// `1 << PUSH_UNIT_SHIFT`, rounded, saturated.
fn total_detail(v: u32) -> u32 {
    use tt_isa::mailbox::trace as ev;
    let half = 1u64 << (ev::PUSH_UNIT_SHIFT - 1);
    ((u64::from(v) + half) >> ev::PUSH_UNIT_SHIFT).min(u64::from(ev::DETAIL_MAX)) as u32
}

/// The host's half of RISCV NC's entry log (`tt_isa::dm::nc_log`): unit `u`'s stamps since its
/// last drain with the log's records (`log`, its words after the header) merged in by time, each an
/// `NC_RECORD` on the tile's full counter, and an `NC_LOST` after the last if `lost` records did not
/// fit. An anchor's word is the counter's low word, placed as the full counter nearest before `now`
/// (the counter when the log was read: a record is less than 2^32 cycles, ~3 s, older); each
/// record after it is placed from the one before, its field counting forward (to within the
/// [`tt_isa::dm::nc_log::CLOCK_SHIFT`] bits it drops). Records before the first anchor, and an
/// anchor without its word, are left out.
pub fn splice_nc_log(events: Vec<TraceEvent>, log: &[u32], lost: u32, now: u64) -> Vec<TraceEvent> {
    use tt_isa::dm::nc_log as l;
    let mut records: Vec<TraceEvent> = Vec::new();
    let mut at: Option<u64> = None;
    let mut i = 0;
    while i < log.len() {
        let w = log[i];
        let tag = l::tag_of(w);
        // A counter sample (`tt_isa::dm::nc_counters`): its clock's low word, as an anchor's, then
        // its values, each put in the stream as two halves at the sample's time.
        if let Some(n) = tt_isa::dm::nc_counters::sample(tag) {
            let n = n as usize;
            let Some(words) = log.get(i + 1..i + 2 + n) else {
                break;
            };
            let full = (now & !0xFFFF_FFFF) | u64::from(words[0]);
            let cycles = if full > now {
                full.saturating_sub(1 << 32)
            } else {
                full
            };
            at = Some(cycles);
            records.push(TraceEvent {
                token: ev::token_with(ev::MOVER, ev::NC_RECORD, tag),
                cycles,
            });
            for &v in &words[1..] {
                for (high, bits) in [(0, v & 0xFFFF), (1 << 16, v >> 16)] {
                    records.push(TraceEvent {
                        token: ev::token_with(
                            ev::MOVER,
                            tt_isa::dm::nc_counters::VALUE_EVENT,
                            high | bits,
                        ),
                        cycles,
                    });
                }
            }
            i += 2 + n;
            continue;
        }
        let cycles = if l::kind(tag) == l::ANCHOR {
            let Some(&low) = log.get(i + 1) else {
                break;
            };
            i += 1;
            let full = (now & !0xFFFF_FFFF) | u64::from(low);
            if full > now {
                full.saturating_sub(1 << 32)
            } else {
                full
            }
        } else if let Some(prev) = at {
            let mask = u64::from(l::CLOCK_MASK);
            let was = (prev >> l::CLOCK_SHIFT) & mask;
            prev + ((u64::from(w & l::CLOCK_MASK).wrapping_sub(was) & mask) << l::CLOCK_SHIFT)
        } else {
            i += 1;
            continue;
        };
        at = Some(cycles);
        records.push(TraceEvent {
            token: ev::token_with(ev::MOVER, ev::NC_RECORD, tag),
            cycles,
        });
        i += 1;
    }
    if lost > 0 {
        records.push(TraceEvent {
            token: ev::token_with(ev::MOVER, ev::NC_LOST, lost),
            cycles: at.unwrap_or(0),
        });
    }
    if records.is_empty() {
        return events;
    }
    let mut out = Vec::with_capacity(events.len() + records.len());
    let mut nc = records.into_iter().peekable();
    for e in events {
        while let Some(r) = nc.next_if(|r| r.cycles < e.cycles) {
            out.push(r);
        }
        out.push(e);
    }
    out.extend(nc);
    out
}

/// The counter samples in one unit's NC entry log (its words after the header,
/// [`tt_isa::dm::nc_counters`]): `(kind, clock, values)` in order, the clock the counter's low
/// word and the values the table's reads (the clock first, if the table reads it). The rest of the
/// log is skipped; a sample cut short by the log's end is left out.
pub fn nc_samples(log: &[u32]) -> Vec<(u32, u32, Vec<u32>)> {
    use tt_isa::dm::nc_log as l;
    let mut out = Vec::new();
    let mut i = 0;
    while i < log.len() {
        let tag = l::tag_of(log[i]);
        if let Some(n) = tt_isa::dm::nc_counters::sample(tag) {
            let Some(words) = log.get(i + 1..i + 2 + n as usize) else {
                break;
            };
            out.push((l::kind(tag), words[0], words[1..].to_vec()));
            i += 2 + n as usize;
        } else {
            i += if l::kind(tag) == l::ANCHOR { 2 } else { 1 };
        }
    }
    out
}

/// What a writer section's NC log costs a window, in stamps: its `words` (at most one a writer entry,
/// and three a list), scaled so a window's logs fit NC's log as its stamps fit the buffer
/// (`tt_isa::dm::nc::LOG_WORDS` against [`WINDOW_EVENTS`]).
pub fn nc_log_cost(words: u32) -> u32 {
    let room = tt_isa::dm::nc::LOG_WORDS - tt_isa::dm::nc_log::HEADER_WORDS;
    (u64::from(words) * u64::from(WINDOW_EVENTS)).div_ceil(u64::from(room)) as u32
}

/// What a pair's batch log record costs a window, in stamps: its `words`, scaled so a window's
/// records fit the log as its stamps fit the buffer (`tt_isa::dm::BATCH_LOG_WORDS` against
/// [`WINDOW_EVENTS`]).
pub fn batch_log_cost(words: u32) -> u32 {
    (u64::from(words) * u64::from(WINDOW_EVENTS))
        .div_ceil(u64::from(tt_isa::dm::BATCH_LOG_WORDS - 1)) as u32
}

/// Whether a pair's joined batches keep the credit protocol's order, which they always do if the
/// join is right ([`CROSS_CORE_SLACK`] across cores): each core's own steps in turn; a batch
/// landed before T0 saw it, and T0 saw it before T2 pushed it; each batch's T0 and T2 began after
/// they finished the one before (every role retires a batch before the next).
pub fn in_protocol_order(batches: &[Batch]) -> bool {
    let slack = CROSS_CORE_SLACK;
    batches.iter().all(|b| {
        b.reserve <= b.granted
            && b.granted <= b.issued
            && b.issued <= b.landed
            && b.t0[0] <= b.t0[1]
            && b.t0[1] <= b.t0[2]
            && b.t2[0] <= b.t2[1]
            && b.t2[1] <= b.t2[2]
            && b.landed <= b.t0[1] + slack
            && b.t0[1] <= b.t2[2] + slack
            && (!b.sent()
                || (b.granted <= b.transfer[0]
                    && b.transfer.windows(2).all(|w| w[0] <= w[1])
                    && b.transfer[3] <= b.issued))
    }) && batches.windows(2).all(|w| {
        w[0].t0[2] <= w[1].t0[0] && w[0].t2[2] <= w[1].t2[0] && w[0].landed <= w[1].reserve
    })
}

/// What [`unit_pipes`] found on one unit in one replay: each op it streamed batches for, or whose
/// NC logged, as `(op, since, arrive, batches, nc)` on the unit's clock; and the pairs whose
/// batches it could not tell, by reason ([`DROP_REASONS`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UnitPipes {
    pub ops: Vec<(usize, u64, u64, Vec<Batch>, NcStats)>,
    /// Pairs told: their batches are in `ops`.
    pub told: u32,
    /// Bases the timestamper repeated ([`splice_batch_log`]), not pairs.
    pub repeats: u32,
    pub dropped: [u32; DROP_REASONS.len()],
    /// Of `dropped`, those within an op's work on the unit: `(op, pairs)`.
    pub dropped_ops: Vec<(usize, u32)>,
}

/// [`Detail::Pipeline`]: one replay's stamps on a unit whose barriers are `seq`, stamped within the
/// window `lo..hi` (as [`unit_times`]), as each op's streamed batches. A pair's reader stamps its
/// input credits as `CB` entries, a reserve then a push for each batch, after its `LAUNCH`; after
/// its kernel B logs the roles' batch tables, which [`splice_batch_log`] has put in the stream
/// (`Event::BatchTable`, then six `Event::BatchTime`s a batch: T0's three, then T2's) and which
/// pair with those credits in order. `None` if the barrier stamps and `seq` do not line up.
pub fn unit_pipes(
    events: &[TraceEvent],
    seq: &[UnitBarrier],
    lo: u32,
    hi: u32,
) -> Option<UnitPipes> {
    let stamps: Vec<(Event, u64)> = events.iter().filter_map(mover).collect();
    let Some(start) = stamps
        .iter()
        .rposition(|(e, _)| matches!(e, Event::List { begin: true, .. }))
    else {
        return Some(UnitPipes::default());
    };
    let words = tt_isa::mailbox::BATCH_TIME_WORDS as usize;
    use tt_isa::dataflow::{Action, Stream};
    let mut out = UnitPipes::default();
    // The current pair's input credits, `(begin, end)`; what B did inside each of its batches, from
    // the input reserve's end to the push's begin (`Batch::transfer`, `credit_wait`, `credit`, the
    // rest default); and the batches since the last barrier.
    let mut credits: Vec<(u64, u64)> = Vec::new();
    let mut inside: Vec<Batch> = Vec::new();
    let mut open_credit: Option<(u32, u64)> = None;
    let mut open_wait: Option<(u32, u64)> = None;
    let mut batches: Vec<Batch> = Vec::new();
    let mut drops = 0u32;
    // NC's records since the last barrier, `(tag, time)`, and those its log lost.
    let mut nc: Vec<(u32, u64)> = Vec::new();
    let mut nc_lost = 0u64;
    // NC's counter samples since the last barrier, `(kind, time, values)`, the one being read and
    // the values it still lacks, and B's stamps of each pair's start and of its writer wait's end.
    let mut samples: Vec<(u32, u64, Vec<u32>)> = Vec::new();
    let mut sample_left = 0usize;
    let (mut starts, mut writer_ends) = (Vec::new(), Vec::new());
    // A table being read: its batches, why it cannot be used (if it cannot), and its times so far.
    let mut table: Option<(usize, Option<usize>, Vec<u64>)> = None;
    // The run totals after a table's times: the index in `batches` of its pair's last batch, if
    // the pair was told, and the totals so far.
    let mut totals: Option<(Option<usize>, Vec<u64>)> = None;
    let mut pairs = Vec::new();
    let mut open = None;
    let mut deferred: Option<u64> = None;
    for &(event, t) in &stamps[start..] {
        match event {
            Event::Entry {
                begin: true,
                op: op::LAUNCH,
                ..
            } => {
                credits.clear();
                inside.clear();
            }
            Event::Entry {
                begin: true,
                op: op::CB,
                arg,
            } => open_credit = Some((arg, t)),
            Event::Entry {
                begin: false,
                op: op::CB,
                ..
            } => {
                let Some((arg, b)) = open_credit.take() else {
                    continue;
                };
                let action = Action::decode(arg & 3);
                match Stream::decode(arg >> 2) {
                    Some(Stream::Input) => {
                        credits.push((b, t));
                        if action == Some(Action::Reserve) {
                            inside.push(Batch::default());
                        }
                    }
                    // Inside an input batch (its reserve stamped, its push not yet).
                    Some(Stream::Transfer) if credits.len() % 2 == 1 => {
                        if let Some(x) = inside.last_mut() {
                            match action {
                                Some(Action::Reserve) => x.transfer[..2].copy_from_slice(&[b, t]),
                                Some(Action::Push) => x.transfer[2..].copy_from_slice(&[b, t]),
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
            Event::Entry {
                begin: true,
                op: o @ (op::WAIT_CREDIT | op::CREDIT),
                ..
            } => open_wait = Some((o, t)),
            Event::Entry {
                begin: false,
                op: op::WAIT_CREDIT | op::CREDIT,
                ..
            } => {
                let Some((o, b)) = open_wait.take() else {
                    continue;
                };
                if credits.len() % 2 == 1 {
                    if let Some(x) = inside.last_mut() {
                        let d = t.saturating_sub(b);
                        if o == op::WAIT_CREDIT {
                            x.credit_wait += d;
                        } else {
                            x.credit += d;
                        }
                    }
                }
            }
            Event::Entry { begin, op, arg }
                if !begin && op | arg << 8 == tt_isa::dm::trace_mode::WRITER_WAIT =>
            {
                writer_ends.push(t)
            }
            Event::Entry { begin, op, arg }
                if begin && op | arg << 8 == tt_isa::dm::trace_mode::PAIR_START =>
            {
                starts.push(t)
            }
            Event::NcRecord { tag } if tt_isa::dm::nc_counters::sample(tag).is_some() => {
                let n = tt_isa::dm::nc_counters::sample(tag).unwrap_or(0) as usize;
                samples.push((tt_isa::dm::nc_log::kind(tag), t, Vec::with_capacity(n)));
                sample_left = 2 * n;
            }
            Event::NcValue { high, bits } if sample_left > 0 => {
                sample_left -= 1;
                if let Some((_, _, v)) = samples.last_mut() {
                    if high {
                        if let Some(x) = v.last_mut() {
                            *x |= bits << 16;
                        }
                    } else {
                        v.push(bits);
                    }
                }
            }
            Event::NcRecord { tag } => nc.push((tag, t)),
            Event::NcLost { records } => nc_lost += u64::from(records),
            Event::BatchBase { .. } => {
                // Not replaced by its record: not in the log.
                out.dropped[4] += 1;
                drops += 1;
            }
            Event::BatchRepeat => out.repeats += 1,
            Event::BatchTotal { amount } => {
                let Some((_, v)) = totals.as_mut() else {
                    continue;
                };
                v.push(amount);
                if v.len() == 3 * tt_isa::mailbox::ROLE_TOTAL_WORDS as usize {
                    let (at, v) = totals.take().expect("just matched");
                    if let Some(b) = at.and_then(|i| batches.get_mut(i)) {
                        b.roles = RoleTotals::from_words(&v);
                    }
                }
            }
            Event::BatchTable {
                batches: n,
                truncated,
                mismatched,
            } => {
                totals = None;
                if table.take().is_some() {
                    out.dropped[5] += 1;
                    drops += 1;
                }
                let want = 2 * n as usize;
                if n == 0 {
                    // No times follow: one role logged none (its count was zero).
                    out.dropped[3] += 1;
                    drops += 1;
                    credits.clear();
                    inside.clear();
                    continue;
                }
                let why = if truncated {
                    Some(2)
                } else if mismatched {
                    Some(3)
                } else if credits.len() < want {
                    Some(0)
                } else if credits.len() > want {
                    Some(1)
                } else {
                    None
                };
                table = Some((n as usize, why, Vec::new()));
            }
            Event::BatchTime => {
                let Some((n, _, times)) = table.as_mut() else {
                    continue;
                };
                times.push(t);
                if times.len() == 2 * words * *n {
                    let (n, why, times) = table.take().expect("just matched");
                    let mut pair = Vec::with_capacity(n);
                    if why.is_none() {
                        for i in 0..n {
                            let (r, p) = (credits[2 * i], credits[2 * i + 1]);
                            let at = |k: usize| times[2 * words * i + k];
                            pair.push(Batch {
                                reserve: r.0,
                                granted: r.1,
                                issued: p.0,
                                landed: p.1,
                                t0: [at(0), at(1), at(2)],
                                t2: [at(3), at(4), at(5)],
                                ..inside.get(i).copied().unwrap_or_default()
                            });
                        }
                    }
                    let why = why.or_else(|| (!in_protocol_order(&pair)).then_some(6));
                    if let Some(why) = why {
                        out.dropped[why] += 1;
                        drops += 1;
                        totals = Some((None, Vec::new()));
                    } else {
                        out.told += 1;
                        batches.extend(pair);
                        totals = Some((batches.len().checked_sub(1), Vec::new()));
                    }
                    credits.clear();
                    inside.clear();
                }
            }
            Event::Entry {
                begin: true,
                op: op::BARRIER,
                ..
            } => {
                totals = None;
                let mut logged =
                    NcStats::of(&std::mem::take(&mut nc), std::mem::take(&mut nc_lost));
                logged.counters = NcCounts::of(
                    &std::mem::take(&mut samples),
                    &std::mem::take(&mut starts),
                    &std::mem::take(&mut writer_ends),
                );
                open = Some((
                    t,
                    std::mem::take(&mut batches),
                    std::mem::take(&mut drops),
                    logged,
                ))
            }
            Event::Entry {
                begin: false,
                op: op::BARRIER,
                ..
            } => {
                let (arrive, b, d, logged) = open.take()?;
                pairs.push((arrive, t, b, d, logged));
            }
            Event::Entry { begin, op, arg }
                if open.is_none() && op | arg << 8 == tt_isa::dm::SPLIT_WAIT =>
            {
                // A split barrier's deferred wait is the barrier's, not the next op's work.
                match (begin, deferred.take()) {
                    (true, _) => deferred = Some(t),
                    (false, Some(t0)) => {
                        if let Some((_, release, ..)) = pairs.last_mut() {
                            *release += t.saturating_sub(t0);
                        }
                    }
                    (false, None) => {}
                }
            }
            _ => {}
        }
    }
    let mut pairs = pairs.into_iter();
    let mut since = (lo == 0).then_some(stamps[start].1);
    let mut count = 0u32;
    for b in seq {
        if hi == 0 || (lo <= count && count < hi) {
            let (arrive, release, batches, drops, logged) = pairs.next()?;
            if let (Some(k), Some(s)) = (b.arrival_of, since) {
                if !batches.is_empty()
                    || logged.records > 0
                    || logged.counters != NcCounts::default()
                {
                    out.ops.push((k as usize, s, arrive, batches, logged));
                }
                if drops > 0 {
                    out.dropped_ops.push((k as usize, drops));
                }
            }
            since = Some(release);
        } else {
            since = None;
        }
        count += b.counts;
    }
    pairs.next().is_none().then_some(out)
}

/// One eager op's profile.
#[derive(Clone, Debug)]
pub struct EagerSample {
    pub label: &'static str,
    pub what: &'static str,
    pub time: OpTime,
}

/// A captured op, as the profile names it.
#[derive(Clone, Debug, Default)]
pub struct OpInfo {
    pub label: &'static str,
    pub what: &'static str,
    /// The model code's section (`trace::OpRecord::section`); empty where none was open.
    pub section: &'static str,
    /// Ops merged into it from another section (`trace::OpRecord::sections_crossed`).
    pub sections_crossed: u32,
    /// Its entries on all its units: its streams' (barriers included) and the lists' they name
    /// (`OpBytes::listed`, counted in the profile mode).
    pub entries: u64,
    /// Units that ran a share of it.
    pub units: usize,
    /// What it moves through GDDR.
    pub bytes: OpBytes,
    /// What `bytes` is made of, unit by unit (`trace::OpRecord::unit_bytes`).
    pub unit_bytes: Vec<(u16, OpBytes)>,
    /// Per unit: `[ops whose writes the next op does not touch, ops]`, over the ops merged into it
    /// (`trace::OpRecord::writes_unread`). Empty where unknown.
    pub writes_unread: Vec<(u16, [u16; 2])>,
    /// Its products' arithmetic (`trace::OpCost::flops`), and that times each product's fidelity
    /// phases (`trace::OpCost::flop_phases`): zero where it builds none, or does not say.
    pub flops: u64,
    pub flop_phases: u64,
    /// The GDDR bytes it reads, and those it writes, each byte once (`trace::OpRecord::distinct`).
    pub distinct_read: u64,
    pub distinct_write: u64,
    /// How its reads go back to the same memory (`trace::OpRecord::reuse`).
    pub reuse: Reuse,
    /// Its bytes by who wrote them and whether they are read again (`trace::OpRecord::traffic`).
    pub traffic: traffic::Traffic,
    /// The ops whose values it reads (`trace::OpRecord::made_by`).
    pub made_by: Vec<pairs::MadeBy>,
    /// How its products were cut into work (`trace::OpRecord::products`).
    pub products: Vec<crate::tensor::ProductPlan>,
    /// The programs it was the first to place on some unit, by hash.
    pub programs: Vec<u64>,
    /// Its movers' entries over the trace's units.
    pub load: entries::Entries,
    /// It waits for the other card: its tensors are moved by the Ethernet cores
    /// (`graph::OpDesc::agent`).
    pub other_card: bool,
    /// The units whose own stamps for it would outrun a window ([`outruns_a_window`]): where a
    /// replay times it whole, by its barriers ([`TraceSamples::whole`]).
    pub units_over: u32,
}

impl OpInfo {
    /// Of the ops merged into it, `[those whose writes on unit u the next op does not touch, all]`
    /// ([`OpInfo::writes_unread`]), if known.
    pub fn writes_unread(&self, u: u16) -> Option<[u16; 2]> {
        self.writes_unread
            .iter()
            .find(|(v, _)| *v == u)
            .map(|&(_, c)| c)
    }

    /// What unit `u` moved of it, if anything.
    pub fn unit_bytes(&self, u: u16) -> Option<&OpBytes> {
        self.unit_bytes
            .iter()
            .find(|(v, _)| *v == u)
            .map(|(_, b)| b)
    }

    /// What unit `u` moved in the op's own span: its reads and writes less what it read ahead.
    pub fn unit_span_bytes(&self, u: u16) -> u64 {
        self.unit_bytes(u).map_or(0, |b| b.read + b.write - b.ahead)
    }
}

/// One of a unit's `BARRIER` entries in a trace's stream, in the order the unit runs them: what
/// tells which of its stamped barriers is which op's ([`unit_times`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitBarrier {
    /// The op it is the unit's arrival at; `None` for a wait-only barrier (those the unit sat
    /// out, before its next op or at the trace's end).
    pub arrival_of: Option<u32>,
    /// How many of the trace's barriers the window counts it as (the mover's `TRACE_BARRIERS`):
    /// one for an arrival, `dm::BARRIER_STANDS_FOR` for a wait.
    pub counts: u32,
}

/// One unit's barrier phases in a replay under [`Detail::Release`] (`tt_isa::mailbox::trace::RELEASE`),
/// each when it was stamped, in cycles since the unit's arrival at the barrier (its `BARRIER`
/// entry's begin), on its own clock; `None` where it stamped none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReleasePhases {
    /// Its arrival about to be issued: its moves have landed.
    pub issue: Option<u64>,
    /// Its arrival acknowledged.
    pub landed: Option<u64>,
    /// Unit 0: its sight of the count, and the most it may have lagged (its check before's age).
    pub detect: Option<(u64, u64)>,
    /// Unit 0: its last release's acknowledgements in.
    pub acks: Option<u64>,
    /// Unit 0: its multicast issued.
    pub released: Option<u64>,
    /// Another unit: its sight of the release, and the most it may have lagged.
    pub seen: Option<(u64, u64)>,
    /// Its `BARRIER` entry's length: the part of the wait B made at the barrier.
    pub entry: Option<u64>,
    /// Under split barriers, the rest of the wait, made in the next op (`tt_isa::dm::SPLIT_WAIT`):
    /// its begin and end. Between the entry's end and this begin, B ran the next op's entries.
    pub deferred: Option<(u64, u64)>,
}

impl ReleasePhases {
    /// Of the first `x` cycles since the arrival, those B spent waiting: in the barrier's entry,
    /// or in its deferred wait. All of them without the entry's length (no split, or not known).
    pub fn waited(&self, x: u64) -> u64 {
        let Some(entry) = self.entry else {
            return x;
        };
        let deferred = self
            .deferred
            .map_or(0, |(d0, d1)| x.min(d1).saturating_sub(d0.min(x)));
        x.min(entry) + deferred
    }

    fn see(&mut self, phase: u32, cycles: u64, at: u64) {
        use tt_isa::mailbox::trace::release as p;
        match phase {
            p::ISSUE => self.issue = Some(at),
            p::LANDED => self.landed = Some(at),
            p::DETECT => self.detect = Some((at, cycles)),
            p::ACKS => self.acks = Some(at),
            p::RELEASED => self.released = Some(at),
            p::SEEN => self.seen = Some((at, cycles)),
            _ => {}
        }
    }
}

/// One op's release in one replay ([`Detail::Release`]), in cycles: its shortest wait (the last
/// unit to arrive, whose wait is the release's latency) taken apart on that unit's own clock, and
/// unit 0's part on unit 0's. No two tiles' clocks are compared; the multicast's flight is what is
/// left ([`ReleaseSample::flight`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReleaseSample {
    /// The units that arrived.
    pub units: u16,
    /// The last unit to arrive (the shortest wait), and whether it was unit 0.
    pub last: u16,
    pub coordinator_last: bool,
    /// Its wait: arrival to release.
    pub wait: u64,
    /// Of `wait`: its moves landing (and its arrival's `READ_BYTES` mark) before its arrival.
    pub drain: u64,
    /// Its arrival's atomic increment, issued to acknowledged: a round trip to unit 0.
    pub arrival: u64,
    /// From its arrival acknowledged to its sight of the release (unit 0: of its own count).
    pub sight: u64,
    /// The most its sight may have lagged: its check before's age.
    pub sight_lag: u64,
    /// From its sight (unit 0: its multicast issued) to its entry's end.
    pub tail: u64,
    /// Unit 0: the most its sight of the count may have lagged the last arrival.
    pub detect_lag: u64,
    /// Unit 0: its sight to its last release's acknowledgements in.
    pub acks: u64,
    /// Unit 0: those in to its multicast issued.
    pub multicast: u64,
    /// Under split barriers, the part of the release before the last unit's sight (unit 0 last:
    /// its multicast) that B did not wait for: it ran the next op's entries meanwhile, and the
    /// time counts as that op's work, overlapped with the release. The parts above are each
    /// phase's waited cycles only ([`ReleasePhases::waited`]), so they add up to `wait`; 0
    /// without split barriers.
    pub overlapped: u64,
    /// [`ReleaseSample::flight`], from the phases as stamped: the multicast flies whether or not B
    /// waits for it.
    pub flight: i64,
}

impl ReleaseSample {
    /// The multicast's flight to the last unit, estimated (0 when unit 0 was last): what its sight
    /// took less unit 0's acknowledgement wait and multicast, half each sight's lag bound (the
    /// expected lag of a check made at a uniform time) and the arrival's way there (half its round
    /// trip, which `sight` counts from its return). Signed: an estimate.
    pub fn flight(&self) -> i64 {
        self.flight
    }

    /// One replay's op from its units' times: `None` without unit 0's phases or a last unit's.
    pub fn of(times: &[UnitTime]) -> Option<Self> {
        let coord = times.iter().find(|t| t.release.detect.is_some())?;
        let last = times.iter().min_by_key(|t| t.wait)?;
        let (r, c) = (&last.release, &coord.release);
        let (detect, detect_lag) = c.detect?;
        let (acks, released) = (c.acks?, c.released?);
        let (issue, landed) = (r.issue?, r.landed?);
        let coordinator_last = last.unit == coord.unit;
        let (sight_at, sight_lag, sight_end) = match coordinator_last {
            true => (detect, detect_lag, released),
            false => {
                let (at, lag) = r.seen?;
                (at, lag, at)
            }
        };
        // Each part is what B waited of it, on the clock of the unit that stamped it.
        let (w, wc) = (|x| r.waited(x), |x| c.waited(x));
        let flight = match coordinator_last {
            true => 0,
            false => {
                sight_at.saturating_sub(landed) as i64 + landed.saturating_sub(issue) as i64 / 2
                    - acks.saturating_sub(detect) as i64
                    - released.saturating_sub(acks) as i64
                    - (detect_lag / 2) as i64
                    - (sight_lag / 2) as i64
            }
        };
        Some(Self {
            units: times.len() as u16,
            last: last.unit,
            coordinator_last,
            wait: last.wait,
            drain: w(issue),
            arrival: w(landed).saturating_sub(w(issue)),
            sight: w(sight_at).saturating_sub(w(landed)),
            sight_lag,
            tail: last.wait.saturating_sub(w(sight_end)),
            detect_lag,
            acks: wc(acks).saturating_sub(wc(detect)),
            multicast: wc(released).saturating_sub(wc(acks)),
            overlapped: sight_end.saturating_sub(w(sight_end)),
            flight,
        })
    }
}

/// One unit's time on one op of a replay, from its own stamps, so no two tiles' clocks are
/// compared: its work, from its previous barrier's release to its arrival at the op's, and its
/// wait there for the slowest unit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnitTime {
    pub unit: u16,
    pub work: u64,
    pub wait: u64,
    /// Of `work`, the math role's pushing ([`OpTime::push`]), 0 unless measured.
    pub push: u64,
    /// Of `work`, the math role's waits for the coprocessor after pushing ([`OpTime::drain`]).
    pub drain: u64,
    /// The words the math role pushed ([`OpTime::words`]).
    pub words: u64,
    /// Of `work`, B's waits for its writer to drain (`tt_isa::dm::trace_mode::WRITER_WAIT`,
    /// [`OpTime::writer`] on this unit): stamped in [`Detail::Ops`] and [`Detail::Pipeline`].
    pub writer: u64,
    /// Its barrier's phases ([`Detail::Release`] only).
    pub release: ReleasePhases,
}

/// One unit's medians on one op over the replays that stamped it ([`TraceSamples::unit_medians`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitMedian {
    pub unit: u16,
    pub work: u64,
    /// The 10th and 90th percentiles of `work` over the replays ([`quantile`]): how much a unit's
    /// own time moves from replay to replay, beside how far units sit from each other.
    pub work_p10: u64,
    pub work_p90: u64,
    pub wait: u64,
    pub push: u64,
    pub drain: u64,
    pub words: u64,
    pub writer: u64,
    pub samples: usize,
}

/// A trace's ops and their samples, one per replay that stamped them.
#[derive(Clone, Debug, Default)]
pub struct TraceSamples {
    pub ops: Vec<OpInfo>,
    pub samples: Vec<Vec<OpTime>>,
    /// Per op, each unit that arrived at its barrier, once per replay that stamped it.
    pub units: Vec<Vec<UnitTime>>,
    /// Units' replays whose barrier stamps did not line up with their streams: not attributed.
    pub unit_mismatches: u32,
    /// [`Detail::Release`]: per op, its release taken apart, once per replay that stamped it.
    pub releases: Vec<Vec<ReleaseSample>>,
    /// [`Detail::Release`]: ops' replays left out of `releases` because fewer of the op's units
    /// arrived in it than ran a share of it (a unit without B entries in an op, such as a gather
    /// matmul fed by prefetch, arrives outside the op's entries): their last unit is unknown, and
    /// unit 0 alone would pass its wait for their work off as the release's `sight`.
    pub release_incomplete: u32,
    /// Per op, what B did in it on every unit ([`waits`]).
    pub waits: Vec<waits::OpWork>,
    /// The trace's window with the most stamps, as read.
    pub raw: waits::RawWindow,
    /// B's rows that did not fit its table, and units' replays whose rows match no barrier.
    pub rows_lost: u64,
    pub rows_unmatched: u32,
    /// [`Detail::Full`]: per op, unit 0's entries by kind ([`attribute_entries`]), summed over the
    /// replays that stamped it (`samples[k].len()` of them).
    pub entries: Vec<EntryCosts>,
    /// Per op, once per replay that stamped it, the GDDR bytes every unit's B issued in each of
    /// [`READ_BINS`] equal parts of the op's span on unit 0, and whose ([`card_reads`]).
    pub reads: Vec<Vec<ReadBins>>,
    /// [`Detail::Pipeline`]: per op, once per replay that stamped it, its units' streamed batches
    /// ([`unit_pipes`]).
    pub pipes: Vec<Vec<PipeSample>>,
    /// [`Detail::Pipeline`]: per op, the first replay's batches on every unit that streamed some,
    /// `(unit, since, arrive, batches)`.
    pub pipe_batches: Vec<Vec<UnitBatches>>,
    /// [`ProfileOptions::counters`]: per op, NC's counts summed over its units and the replays
    /// that logged it ([`NcCounts`]).
    pub counters: Vec<NcCounts>,
    /// Per op, the units that ran it, summed over the same replays: [`NcCounts::units`] of these
    /// were sampled.
    pub counter_runs: Vec<u64>,
    /// Per op, the distinct units sampled over every replay.
    pub counter_units: Vec<std::collections::BTreeSet<u16>>,
    /// [`Detail::Pipeline`]: pairs whose batches could not be told, by reason
    /// ([`UnitPipes::dropped`], [`DROP_REASONS`]).
    pub pipe_dropped: [u32; DROP_REASONS.len()],
    /// [`Detail::Pipeline`]: per op, of `pipe_dropped`, the pairs within its units' work.
    pub pipe_dropped_ops: Vec<u32>,
    /// [`Detail::Pipeline`]: pairs told, summed over units and replays ([`UnitPipes::told`]).
    pub pipe_told: u64,
    /// [`Detail::Pipeline`]: batch bases the timestamper repeated ([`UnitPipes::repeats`]).
    pub pipe_repeats: u64,
    /// Per unit, its barriers in stream order (empty where unknown).
    unit_barriers: Vec<Vec<UnitBarrier>>,
    pub replays: u32,
    /// Replays whose stamps outran a unit's buffer. Where unit 0's did not, their ops' spans are
    /// still attributed from unit 0 (what spans are timed on), and nothing of the other units
    /// ([`TraceSamples::spans_only`]); where unit 0's did, nothing.
    pub overflowed: u32,
    /// Of [`TraceSamples::overflowed`], the replays whose spans unit 0 gave: an op of more stamps
    /// on another unit than a window holds (a top-k's sort on two units) is timed so, and by no
    /// replay otherwise.
    pub spans_only: u32,
    /// Each op's spans from replays that timed it whole, its barriers alone stamped
    /// (`tt_isa::dm::TRACE_WINDOW_BARE`): an op whose entries outrun a window on its busiest unit
    /// by themselves, which no window could time otherwise. Its parts are not seen.
    pub whole: Vec<Vec<u64>>,
    /// Entries unit 0 stamped where its window's flags left barriers alone, over every replay:
    /// none, unless the firmware ignores the flags ([`probe_window_unflagged`]).
    pub bare_strays: u32,
    /// Each op's stamps on its busiest unit, at most ([`ProfileOptions::stamps`]): what sizes a window.
    stamps: Vec<u32>,
    /// The first op of the next replay's window.
    cursor: usize,
    /// The op its windows start at and wrap back to ([`ProfileOptions::from`]); those before it
    /// are not stamped.
    pub from: usize,
    /// Its ops end in barriers on unit 0, so a replay can be split into ops.
    segmented: bool,
    /// Every replay, overflowed or not, in order ([`ReplayRecord`]).
    pub replay_records: Vec<ReplayRecord>,
    /// Programs put back before its replays, by hash: how many copies, and their bytes.
    pub reloads: BTreeMap<u64, (u64, u64)>,
    /// Why they had left, from the last replay that put some back.
    pub room: Option<replays::CacheRoom>,
}

/// One replay of a trace as a whole: its wall time on the card beside the spans it attributed, and
/// the host's time around it. What tells the card's time from the host's when a trace's covered
/// spans fall short of its host-timed replay.
#[derive(Clone, Debug, Default)]
pub struct ReplayRecord {
    /// The window it stamped (`lo..hi`, `hi == 0` for all).
    pub lo: u32,
    pub hi: u32,
    /// The window's estimated stamps on its busiest unit ([`ProfileOptions::stamps`]).
    pub estimated: u32,
    /// Units whose stamps outran their buffer: nothing of this replay was attributed.
    pub overflowed: Vec<u16>,
    /// Unit 0's replay list, its begin to its end (cycles): the trace on the card. `None` when
    /// unit 0's stamps were lost.
    pub wall: Option<u64>,
    /// The longest replay list over every unit whose stamps were kept, `(unit, cycles)`.
    pub wall_max: Option<(u16, u64)>,
    /// Unit 0's lists queued before the replay's (its catch-up and its programs put back), from
    /// the first one's begin to the replay's begin (cycles).
    pub lead: Option<u64>,
    /// The ops this replay attributed, and their spans summed (cycles).
    pub ops: u32,
    pub spans: u64,
    /// Bytes of programs put back before it: by the B movers from GDDR, and by the host.
    pub restore_mover_bytes: u64,
    pub restore_host_bytes: u64,
    /// The host's time from queueing the replay to its stamps attributed, and the part of it
    /// spent reading the stamps back (microseconds).
    pub host_us: f64,
    pub drain_us: f64,
    /// Programs put back before it, one a unit it was put back on, and the units.
    pub reloads: u32,
    pub reload_units: u32,
    /// Its units by how their programs went back: kept, moved, walked ([`replays::ReplayHost`]).
    pub unit_records: [u32; 3],
    /// The host's time from the replay before it to its end, by phase, and what of it came after
    /// unit 0 had its first list ([`replays::ReplayHost`]).
    pub phases: replays::Phases,
    pub lead_phases: replays::Phases,
}

/// A unit's replay list in its drained stamps: `(lead, wall)` in cycles, the replay's list (the
/// last outermost one) from its begin to its end, and the lists before it from the first's begin
/// to the replay's. `None` without a whole replay list.
pub fn replay_wall(events: &[TraceEvent]) -> Option<(u64, u64)> {
    let stamps: Vec<(Event, u64)> = events.iter().filter_map(mover).collect();
    let begin = stamps
        .iter()
        .rposition(|(e, _)| matches!(e, Event::List { begin: true, .. }))?;
    let end = stamps[begin..]
        .iter()
        .rposition(|(e, _)| matches!(e, Event::List { begin: false, .. }))?;
    let first = stamps
        .iter()
        .find(|(e, _)| matches!(e, Event::List { begin: true, .. }))?
        .1;
    let (t0, t1) = (stamps[begin].1, stamps[begin + end].1);
    Some((t0.saturating_sub(first), t1.saturating_sub(t0)))
}

/// What the profile is waiting to attribute when the next drain comes.
#[derive(Clone, Copy, Debug)]
enum Pending {
    Eager {
        label: &'static str,
        what: &'static str,
    },
    Replay {
        trace: u64,
        lo: u32,
        /// The window's end, 0 for none.
        hi: u32,
        first: usize,
        /// The window times its one op whole, by its barriers ([`Window::bare`]).
        bare: bool,
        /// The op before the first is stamped bare ([`Window::lead_bare`]).
        lead_bare: bool,
    },
}

/// What a drain has to attribute: the eager op or replay the profile is waiting on, and the units
/// whose stamps outran their buffer since the last drain. [`Profiler::drained`] takes it whole, so
/// an overflow is only ever read together with the pending item it belongs to.
#[derive(Debug, Default)]
struct Mailbox {
    /// The eager op or replay the next drain attributes.
    pending: Option<Pending>,
    /// The units whose stamps since the last attribution outran their buffer.
    overflow: Vec<u16>,
}

/// Events a unit's stamp buffer holds (`tt_isa::mailbox::TRACE_BUFFER_BYTES`), less room for the
/// catch-up list before a replay and the replay's own list.
const WINDOW_EVENTS: u32 = (tt_isa::mailbox::TRACE_BUFFER_BYTES / 16) as u32 - 96;

/// What a bare op stamps at most on a unit: its barrier's entry, B's deferred wait for it and the
/// barrier's read marks (`tt_isa::dm::TRACE_WINDOW_LEAD_BARE`).
const BARE_STAMPS: u32 = 4 + 2 * PREFETCH_MARKS;

/// Whether an op's `stamps` on a unit outrun a window by themselves, its lead stamped bare: the
/// replay times it whole, by its barriers ([`window_at`]).
pub(crate) fn outruns_a_window(stamps: u32) -> bool {
    BARE_STAMPS + stamps > window_events()
}

/// A gate's window size, events, in place of the buffer's ([`probe_window_events`]); 0 for none.
static PROBE_WINDOW_EVENTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A gate's: the replays send no window flags, as firmware that ignored them would stamp
/// ([`probe_window_unflagged`]).
static PROBE_WINDOW_UNFLAGGED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Dev-facing: size windows for `events` stamps (at most the buffer's), 0 for the buffer's own, so
/// that a short trace's ops are too big for one. Read when a trace is stored and at each replay.
#[doc(hidden)]
pub fn probe_window_events(events: u32) {
    PROBE_WINDOW_EVENTS.store(events, std::sync::atomic::Ordering::Relaxed);
}

/// Dev-facing: send windows without their flags (`tt_isa::dm::TRACE_WINDOW_BARE`, `_LEAD_BARE`),
/// planned as with them: the negative control of [`TraceSamples::bare_strays`].
#[doc(hidden)]
pub fn probe_window_unflagged(on: bool) {
    PROBE_WINDOW_UNFLAGGED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The events a window holds.
fn window_events() -> u32 {
    match PROBE_WINDOW_EVENTS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => WINDOW_EVENTS,
        n => n.min(WINDOW_EVENTS),
    }
}

/// Entries unit 0 stamped in one replay (its last outermost list) where its window's flags leave
/// barriers alone: in every op (`all`), or in the window's first op, up to its barrier's end.
fn bare_strays(events: &[TraceEvent], all: bool) -> u32 {
    let stamps: Vec<(Event, u64)> = events.iter().filter_map(mover).collect();
    let start = stamps
        .iter()
        .rposition(|(e, _)| matches!(e, Event::List { begin: true, .. }))
        .unwrap_or(0);
    let mut strays = 0;
    for &(event, _) in &stamps[start..] {
        if let Event::Entry { begin, op, arg } = event {
            if op == op::BARRIER {
                if !begin && !all {
                    break;
                }
            } else if begin && op | arg << 8 != tt_isa::dm::SPLIT_WAIT {
                strays += 1;
            }
        }
    }
    strays
}

/// A replay's window over a trace's ops ([`window_at`]).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Window {
    /// The op after the last it times.
    end: usize,
    /// The op before the first stamps its barrier alone (`tt_isa::dm::TRACE_WINDOW_LEAD_BARE`).
    lead_bare: bool,
    /// Every op stamps its barriers alone (`tt_isa::dm::TRACE_WINDOW_BARE`): the first, too big
    /// for any window, is timed whole.
    bare: bool,
}

/// The most ops a window times: B writes a row at each of their barriers and at the one before
/// them (`tt_isa::dm::b_totals`), and more rows than its table holds are lost.
const WINDOW_OPS: usize = tt_isa::dm::b_totals::ROWS as usize - 1;

/// The window that starts timing at op `first` of a trace whose ops stamp `stamps` events on their
/// busiest units: the most ops whose stamps, with the op before the first, fit the buffer, and
/// whose rows fit B's table ([`WINDOW_OPS`]). The op
/// before is stamped bare where it and the first would not fit together, and an op that does not
/// fit even so is timed whole in a window of its own.
fn window_at(stamps: &[u32], first: usize) -> Window {
    let room = window_events();
    let lead = if first == 0 { 4 } else { stamps[first - 1] };
    let lead_bare = first > 0 && lead + stamps[first] > room;
    let mut events = if lead_bare { BARE_STAMPS } else { lead };
    if events + stamps[first] > room {
        return Window {
            end: first + 1,
            lead_bare: false,
            bare: true,
        };
    }
    let mut end = first;
    while end < stamps.len() && end - first < WINDOW_OPS && events + stamps[end] <= room {
        events += stamps[end];
        end += 1;
    }
    Window {
        end: end.max(first + 1).min(stamps.len()),
        lead_bare,
        bare: false,
    }
}

/// The replays that stamp every op of such a trace once from op `from` on: its windows.
fn windows(stamps: &[u32], from: usize) -> usize {
    let (mut first, mut n) = (from, 0);
    while first < stamps.len() {
        first = window_at(stamps, first).end;
        n += 1;
    }
    n
}

/// The share of a replay's time on the card under which a profile says that it is partial
/// ([`ProfileReport::thin_coverage`]).
pub const COVERED_SHARE: f64 = 0.9;

/// A trace its profile covers too little of ([`ProfileReport::thin_coverage`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinCoverage {
    pub trace: u64,
    /// The covered ops' spans over the replay's time on the card.
    pub share: f64,
    pub covered: usize,
    pub ops: usize,
    pub replays: usize,
    /// The replays that would stamp every op once.
    pub needed: usize,
}

impl std::fmt::Display for ThinCoverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "this profile covers {:.0}% of the replay's time on the card ({} of {} ops); {} replays \
             were stamped and one pass takes {}.",
            100.0 * self.share,
            self.covered,
            self.ops,
            self.replays,
            self.needed
        )
    }
}

/// The profile mode's state in a session: see the module documentation.
#[derive(Debug)]
pub struct Profiler {
    pub options: ProfileOptions,
    eager: Vec<EagerSample>,
    /// Eager ops whose stamps outran a unit's buffer, by label: not attributed.
    eager_overflowed: BTreeMap<&'static str, u32>,
    /// The pending attribution and the units whose stamps outran their buffer for it.
    mailbox: Mailbox,
    /// B's rows since the last attribution, by unit ([`waits`]).
    rows: Vec<waits::UnitRows>,
    traces: BTreeMap<u64, TraceSamples>,
    /// The trace whose replay was last attributed, for the host's side of its record.
    last_replay: Option<u64>,
    counter_at_start: u64,
    host_at_start: std::time::Instant,
    /// Per unit with a mover, at the last report: the counter table generation its NC took up and
    /// what NC refused of it ([`tt_isa::dm::nc_counters::LOADED`], `REFUSED`).
    pub(crate) counter_status: Vec<(u16, u32, u32)>,
    /// The generation the counter table was given at the profile's start: a unit that starts
    /// later is given the same ([`CounterTable`]).
    pub(crate) counter_generation: u32,
}

impl Profiler {
    pub(crate) fn new(options: ProfileOptions, counter_at_start: u64) -> Self {
        Self {
            options,
            eager: Vec::new(),
            eager_overflowed: BTreeMap::new(),
            mailbox: Mailbox::default(),
            rows: Vec::new(),
            traces: BTreeMap::new(),
            last_replay: None,
            counter_at_start,
            host_at_start: std::time::Instant::now(),
            counter_status: Vec::new(),
            counter_generation: 0,
        }
    }

    /// A trace's ops, each op's stamps on its busiest unit, and each unit's barriers, when it is
    /// first replayed.
    pub(crate) fn know_trace(
        &mut self,
        trace: u64,
        ops: impl FnOnce() -> (Vec<OpInfo>, Vec<u32>, bool, Vec<Vec<UnitBarrier>>),
    ) {
        let from = self.options.from;
        self.traces.entry(trace).or_insert_with(|| {
            let (ops, stamps, segmented, unit_barriers) = ops();
            let from = from.map_or(0, |f| f.index(&ops));
            TraceSamples {
                cursor: from,
                from,
                samples: vec![Vec::new(); ops.len()],
                whole: vec![Vec::new(); ops.len()],
                units: vec![Vec::new(); ops.len()],
                releases: vec![Vec::new(); ops.len()],
                waits: vec![waits::OpWork::default(); ops.len()],
                reads: vec![Vec::new(); ops.len()],
                pipes: vec![Vec::new(); ops.len()],
                pipe_batches: vec![Vec::new(); ops.len()],
                counters: vec![NcCounts::default(); ops.len()],
                counter_runs: vec![0; ops.len()],
                counter_units: vec![std::collections::BTreeSet::new(); ops.len()],
                pipe_dropped_ops: vec![0; ops.len()],
                entries: vec![EntryCosts::new(); ops.len()],
                ops,
                stamps,
                segmented,
                unit_barriers,
                ..Default::default()
            }
        });
    }

    /// The window the next replay of `trace` stamps (`lo | hi << 16`, 0 for all), and the op it
    /// starts timing at. Sized so the stamps of the busiest unit fit its buffer.
    pub(crate) fn next_window(&mut self, trace: u64) -> u32 {
        let windowed = self.options.window;
        let t = self
            .traces
            .get_mut(&trace)
            .expect("known before its replay");
        let n = t.ops.len();
        if !windowed || !t.segmented || n == 0 {
            self.mailbox.pending = Some(Pending::Replay {
                trace,
                lo: 0,
                hi: 0,
                first: 0,
                bare: false,
                lead_bare: false,
            });
            return 0;
        }
        let first = t.cursor;
        let lo = first.saturating_sub(1);
        let mut w = window_at(&t.stamps, first);
        // The flags leave each bound 15 bits: a longer trace is windowed without them.
        if w.end >= tt_isa::dm::TRACE_WINDOW_OPS as usize {
            w = Window {
                end: w.end.min(0xFFFF),
                lead_bare: false,
                bare: false,
            };
        }
        let end = w.end;
        t.cursor = if end >= n { t.from } else { end };
        self.mailbox.pending = Some(Pending::Replay {
            trace,
            lo: lo as u32,
            hi: end as u32,
            first,
            bare: w.bare,
            lead_bare: w.lead_bare,
        });
        if PROBE_WINDOW_UNFLAGGED.load(std::sync::atomic::Ordering::Relaxed) {
            return (lo as u32) | ((end as u32) << 16);
        }
        let flags = match (w.bare, w.lead_bare) {
            (true, _) => tt_isa::dm::TRACE_WINDOW_BARE,
            (false, true) => tt_isa::dm::TRACE_WINDOW_LEAD_BARE,
            (false, false) => 0,
        };
        (lo as u32) | ((end as u32) << 16) | flags
    }

    pub(crate) fn expect_eager(&mut self, label: &'static str, what: &'static str) {
        self.mailbox.pending = Some(Pending::Eager { label, what });
    }

    /// A unit's stamps since the last attribution outran its buffer: what was pending is counted as
    /// overflowed, not attributed.
    pub(crate) fn overflowed(&mut self, unit: usize) {
        self.mailbox.overflow.push(unit as u16);
    }

    /// The host's side of the replay just attributed ([`ReplayRecord`]): its time from queueing to
    /// attribution, the stamps' read-back within it, and the programs put back before it.
    pub(crate) fn note_replay_host(&mut self, host: replays::ReplayHost) {
        let Some(t) = self
            .last_replay
            .take()
            .and_then(|trace| self.traces.get_mut(&trace))
        else {
            return;
        };
        if let Some(r) = t.replay_records.last_mut() {
            r.host_us = host.host.as_secs_f64() * 1e6;
            r.drain_us = host.drain.as_secs_f64() * 1e6;
            r.restore_mover_bytes = host.mover_bytes;
            r.restore_host_bytes = host.host_bytes;
            r.reloads = host.reloads.len() as u32;
            let units: std::collections::BTreeSet<u16> =
                host.reloads.iter().map(|l| l.unit).collect();
            r.reload_units = units.len() as u32;
            r.unit_records = host.unit_records;
            r.phases = host.phases;
            r.lead_phases = host.lead;
        }
        for l in &host.reloads {
            let (copies, bytes) = t.reloads.entry(l.hash).or_default();
            *copies += 1;
            *bytes += l.bytes;
        }
        if host.room.is_some() {
            t.room = host.room;
        }
    }

    /// Unit `unit`'s rows, read with its stamps: for what is attributed next.
    pub(crate) fn rows(&mut self, unit: usize, read: waits::UnitRows) {
        if self.rows.len() <= unit {
            self.rows.resize(unit + 1, waits::UnitRows::default());
        }
        self.rows[unit].rows.extend(read.rows);
        self.rows[unit].lost += read.lost;
    }

    pub(crate) fn expecting_replay(&self) -> bool {
        matches!(self.mailbox.pending, Some(Pending::Replay { .. }))
    }

    /// The stamps the units recorded since the last drain (one stream a unit, unit 0 first),
    /// attributed to what was pending.
    pub(crate) fn drained(&mut self, units: &[Vec<TraceEvent>]) {
        let detail = self.options.detail;
        // The mailbox is consumed whole: what is pending, and the units that overflowed for it.
        let Mailbox {
            pending,
            mut overflow,
        } = std::mem::take(&mut self.mailbox);
        // An eager op's rows are dropped with it: its barriers are not a trace's.
        let rows = std::mem::take(&mut self.rows);
        // Every replay is recorded whole, overflowed or not: an overflowed unit's stream is empty,
        // so the others still give their walls.
        if let Some(Pending::Replay { trace, lo, hi, .. }) = pending {
            if let Some(t) = self.traces.get_mut(&trace) {
                overflow.sort_unstable();
                overflow.dedup();
                let estimated = match (lo, hi) {
                    (0, 0) => t.stamps.iter().sum(),
                    _ => t.stamps[lo as usize..(hi as usize).min(t.stamps.len())]
                        .iter()
                        .sum(),
                };
                let walls: Vec<(u16, (u64, u64))> = units
                    .iter()
                    .enumerate()
                    .filter_map(|(u, e)| Some((u as u16, replay_wall(e)?)))
                    .collect();
                let unit0 = walls.iter().find(|(u, _)| *u == 0).map(|&(_, w)| w);
                t.replay_records.push(ReplayRecord {
                    lo,
                    hi,
                    estimated,
                    overflowed: overflow.clone(),
                    wall: unit0.map(|(_, w)| w),
                    wall_max: walls
                        .iter()
                        .map(|&(u, (_, w))| (u, w))
                        .max_by_key(|&(_, w)| w),
                    lead: unit0.map(|(l, _)| l),
                    ..Default::default()
                });
                t.see_rows(&rows, units, &overflow);
                if overflow.is_empty() {
                    t.keep_raw(lo, hi, units, &rows);
                }
                self.last_replay = Some(trace);
            }
        }
        // Spans are timed on unit 0 alone (`attribute_replay`): a segmented replay whose other
        // units overflowed still gives them, and only them.
        let spans_only = !overflow.is_empty()
            && !overflow.contains(&0)
            && matches!(pending, Some(Pending::Replay { trace, .. })
                if self.traces.get(&trace).is_some_and(|t| t.segmented));
        if !overflow.is_empty() && !spans_only {
            match pending {
                Some(Pending::Eager { label, .. }) => {
                    *self.eager_overflowed.entry(label).or_default() += 1;
                }
                Some(Pending::Replay { trace, .. }) => {
                    if let Some(t) = self.traces.get_mut(&trace) {
                        t.replays += 1;
                        t.overflowed += 1;
                    }
                }
                None => {}
            }
            return;
        }
        match pending {
            Some(Pending::Eager { label, what }) => {
                let longest = units
                    .iter()
                    .filter_map(|e| attribute_eager(e, detail))
                    .max_by_key(|t| t.span);
                if let Some(time) = longest {
                    self.eager.push(EagerSample { label, what, time });
                }
            }
            Some(Pending::Replay {
                trace,
                lo,
                hi,
                first,
                bare,
                lead_bare,
            }) => {
                let Some(t) = self.traces.get_mut(&trace) else {
                    return;
                };
                t.replays += 1;
                if bare || lead_bare {
                    let unit0 = units.first().map(Vec::as_slice).unwrap_or(&[]);
                    t.bare_strays += bare_strays(unit0, bare);
                }
                if spans_only {
                    t.overflowed += 1;
                    t.spans_only += 1;
                }
                let unit0 = units.first().map(Vec::as_slice).unwrap_or(&[]);
                // With `lo == 0` the attribution starts at op 0, timed from the replay's start: a
                // window that starts timing at op 1 leaves it out.
                let lead = usize::from(lo == 0 && first > 0);
                if bare {
                    // Its one op, timed whole: its span and nothing else. The replay's record
                    // holds every span it attributed, a lead from the replay's start too, which
                    // lie one after another within its wall.
                    let ops = attribute_replay(unit0, lo, detail);
                    let span = ops.get(lead).map(|o| o.span);
                    if let (Some(span), Some(w)) = (span, t.whole.get_mut(first)) {
                        w.push(span);
                        if let Some(r) = t.replay_records.last_mut() {
                            r.spans = ops.iter().map(|o| o.span).sum();
                            r.ops = ops.len() as u32;
                        }
                    }
                    return;
                }
                if t.segmented {
                    let (mut ops, mut spans) = (0u32, 0u64);
                    // The ops this replay timed on unit 0, from `first` on.
                    let mut timed = 0usize;
                    let timed_ops = attribute_replay(unit0, lo, detail).into_iter().skip(lead);
                    for (k, time) in timed_ops.enumerate() {
                        if let Some(s) = t.samples.get_mut(first + k) {
                            ops += 1;
                            timed = k + 1;
                            spans += time.span;
                            s.push(time);
                        }
                    }
                    if let Some(r) = t.replay_records.last_mut() {
                        r.ops = ops;
                        r.spans = spans;
                    }
                    if detail == Detail::Full {
                        let costs = attribute_entries(unit0, lo).into_iter().skip(lead);
                        for (k, costs) in costs.enumerate() {
                            if let Some(sum) = t.entries.get_mut(first + k) {
                                for (op, c) in costs {
                                    let s = sum.entry(op).or_default();
                                    s.count += c.count;
                                    s.cycles += c.cycles;
                                    s.gap += c.gap;
                                }
                            }
                        }
                    }
                    if spans_only {
                        return;
                    }
                    let marks: Vec<Option<UnitReads>> = units
                        .iter()
                        .enumerate()
                        .map(|(u, events)| {
                            let seq = t.unit_barriers.get(u).filter(|s| !s.is_empty())?;
                            unit_reads(events, seq, lo, hi)
                        })
                        .collect();
                    if let Some(seq0) = t.unit_barriers.first() {
                        for (k, bins) in card_reads(&marks, seq0, first, lo) {
                            if let Some(s) = t.reads.get_mut(k) {
                                s.push(bins);
                            }
                        }
                    }
                    if self.options.logs_nc() {
                        t.pipelines(units, lo, hi);
                    }
                    // This replay's units by op, for what its barriers cost with nobody late.
                    let mut replay: BTreeMap<usize, Vec<UnitTime>> = BTreeMap::new();
                    for (u, events) in units.iter().enumerate() {
                        let Some(seq) = t.unit_barriers.get(u).filter(|s| !s.is_empty()) else {
                            continue;
                        };
                        match unit_times(events, seq, u as u16, lo, hi) {
                            Some(times) => {
                                for (k, time) in times {
                                    if let Some(s) = t.units.get_mut(k) {
                                        s.push(time);
                                        replay.entry(k).or_default().push(time);
                                    }
                                }
                            }
                            None => t.unit_mismatches += 1,
                        }
                    }
                    for (k, times) in replay {
                        if times.len() < t.ops.get(k).map_or(0, |o| o.units) {
                            t.release_incomplete += u32::from(detail == Detail::Release);
                            continue;
                        }
                        if (first..first + timed).contains(&k) {
                            if let Some(s) = t.samples[k].last_mut() {
                                s.release = times.iter().map(|u| u.wait).min();
                            }
                        }
                        if detail != Detail::Release {
                            continue;
                        }
                        if let (Some(r), Some(s)) =
                            (ReleaseSample::of(&times), t.releases.get_mut(k))
                        {
                            s.push(r);
                        }
                    }
                } else if let (Some(time), Some(s)) =
                    (attribute_eager(unit0, detail), t.samples.first_mut())
                {
                    // One unit and no barriers: the replay as a whole, charged to its first op.
                    if let Some(r) = t.replay_records.last_mut() {
                        r.ops = 1;
                        r.spans = time.span;
                    }
                    s.push(time);
                }
            }
            None => {}
        }
    }

    /// Everything recorded, with the tiles' clock measured since the mode began.
    pub(crate) fn report(&self, counter_now: u64) -> ProfileReport {
        let us = self.host_at_start.elapsed().as_secs_f64() * 1e6;
        ProfileReport {
            ticks_per_us: (counter_now.saturating_sub(self.counter_at_start)) as f64 / us.max(1.0),
            eager: self.eager.clone(),
            eager_overflowed: self.eager_overflowed.clone(),
            traces: self.traces.clone(),
            counter_status: self.counter_status.clone(),
            counter_names: self
                .options
                .counters
                .map_or(Vec::new(), |c| c.names().to_vec()),
        }
    }
}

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

/// A pair whose first sample lies further than this after B's start of the pair, in cycles, is a
/// miss ([`NcCounts::misses`]): its counts may hold another op's. Above NC's ordinary pick-up of a
/// pair, which takes 300-450 cycles (B arms the log, NC polls for it: 215,075 of 215,284 pairs over
/// 300 and none over 452 in a Qwen4 chunk, `1797821426`), so a miss is a pair taken up late.
pub const COUNTER_MISS_CYCLES: u64 = 1_000;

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

/// The replays whose attributed spans pass their own wall ([`ReplayRecord::spans`],
/// [`ReplayRecord::wall`]): an op counted twice, or a span from outside the replay. Each replay's
/// spans lie one after another within its lists, so none should.
pub fn spans_past_walls(records: &[ReplayRecord]) -> Vec<usize> {
    (records.iter().enumerate())
        .filter(|(_, r)| r.wall.is_some_and(|w| r.spans > w))
        .map(|(k, _)| k)
        .collect()
}

impl TraceSamples {
    /// [`Detail::Pipeline`]: one replay's streamed batches on every unit, by op ([`unit_pipes`]).
    fn pipelines(&mut self, units: &[Vec<TraceEvent>], lo: u32, hi: u32) {
        let mut by_op: BTreeMap<usize, (PipeSample, Vec<UnitBatches>)> = BTreeMap::new();
        for (u, events) in units.iter().enumerate() {
            let Some(seq) = self.unit_barriers.get(u).filter(|s| !s.is_empty()) else {
                continue;
            };
            // A unit whose barriers do not line up is counted by `unit_times`.
            let Some(found) = unit_pipes(events, seq, lo, hi) else {
                continue;
            };
            self.pipe_told += u64::from(found.told);
            self.pipe_repeats += u64::from(found.repeats);
            for (d, n) in self.pipe_dropped.iter_mut().zip(found.dropped) {
                *d += n;
            }
            for (k, n) in found.dropped_ops {
                if let Some(d) = self.pipe_dropped_ops.get_mut(k) {
                    *d += n;
                }
            }
            for (k, since, arrive, batches, nc) in found.ops {
                if let Some(c) = self.counters.get_mut(k) {
                    c.add(&nc.counters);
                }
                if let Some(r) = self.counter_runs.get_mut(k) {
                    *r += 1;
                }
                if let Some(s) = self
                    .counter_units
                    .get_mut(k)
                    .filter(|_| nc.counters.pairs > 0)
                {
                    s.insert(u as u16);
                }
                let stats = PipeStats::of(since, arrive, &batches).with_nc(nc);
                let (sample, kept) = by_op.entry(k).or_default();
                sample.sum.add(&stats);
                sample.units += 1;
                if stats.work >= sample.slowest.work {
                    sample.slowest = stats;
                }
                if stats.sender() {
                    sample.senders.add(&stats);
                    sample.sender_units += 1;
                    if stats.work >= sample.slowest_sender.work {
                        sample.slowest_sender = stats;
                    }
                }
                kept.push((u as u16, since, arrive, batches, nc));
            }
        }
        for (k, (sample, kept)) in by_op {
            if let Some(s) = self.pipes.get_mut(k) {
                s.push(sample);
            }
            if let Some(b) = self.pipe_batches.get_mut(k).filter(|b| b.is_empty()) {
                *b = kept;
            }
        }
    }

    /// Each op's median time over the replays that stamped it (component by component), or `None`
    /// for an op no replay covered yet.
    pub fn medians(&self) -> Vec<Option<OpTime>> {
        self.samples
            .iter()
            .map(|s| {
                (!s.is_empty()).then(|| {
                    let m = |f: fn(&OpTime) -> u64| median(s.iter().map(f).collect());
                    OpTime {
                        span: m(|t| t.span),
                        barrier: m(|t| t.barrier),
                        deferred: m(|t| t.deferred),
                        under: m(|t| t.under),
                        kernels: m(|t| t.kernels),
                        control: m(|t| t.control),
                        poke: m(|t| t.poke),
                        launch: m(|t| t.launch),
                        cb: m(|t| t.cb),
                        slot: m(|t| t.slot),
                        land: m(|t| t.land),
                        pair_start: m(|t| t.pair_start),
                        patch: m(|t| t.patch),
                        read_ahead: m(|t| t.read_ahead),
                        credit: m(|t| t.credit),
                        fetch: m(|t| t.fetch),
                        writer: m(|t| t.writer),
                        prefetch: m(|t| t.prefetch),
                        data: m(|t| t.data),
                        issue: m(|t| t.issue),
                        release: {
                            let v: Vec<u64> = s.iter().filter_map(|t| t.release).collect();
                            (!v.is_empty()).then(|| median(v))
                        },
                        other: m(|t| t.other),
                        full: s[0].full,
                        push: m(|t| t.push),
                        drain: m(|t| t.drain),
                        words: m(|t| t.words),
                        unmatched: m(|t| t.unmatched),
                        dropped: m(|t| t.dropped),
                    }
                })
            })
            .collect()
    }

    /// Per op, each unit's median work, wait and math role's totals over the replays that stamped
    /// it, by unit.
    pub fn unit_medians(&self) -> Vec<Vec<UnitMedian>> {
        self.units
            .iter()
            .map(|times| {
                let mut by: BTreeMap<u16, Vec<&UnitTime>> = BTreeMap::new();
                for t in times {
                    by.entry(t.unit).or_default().push(t);
                }
                by.into_iter()
                    .map(|(unit, ts)| {
                        let m = |f: fn(&UnitTime) -> u64| median(ts.iter().map(|t| f(t)).collect());
                        let work: Vec<u64> = ts.iter().map(|t| t.work).collect();
                        UnitMedian {
                            unit,
                            work: m(|t| t.work),
                            work_p10: quantile(work.clone(), 0.1),
                            work_p90: quantile(work, 0.9),
                            wait: m(|t| t.wait),
                            push: m(|t| t.push),
                            drain: m(|t| t.drain),
                            words: m(|t| t.words),
                            writer: m(|t| t.writer),
                            samples: ts.len(),
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// Per op, the card's reads in its span ([`TraceSamples::reads`]) from the replay with the
    /// median total, or `None` for an op none measured.
    pub fn read_medians(&self) -> Vec<Option<[u64; READ_BINS]>> {
        self.read_bin_medians()
            .into_iter()
            .map(|r| r.map(|r| r.all))
            .collect()
    }

    /// [`TraceSamples::read_medians`] with who issued the reads and the op's units at work.
    pub fn read_bin_medians(&self) -> Vec<Option<ReadBins>> {
        self.reads
            .iter()
            .map(|s| {
                let mut s = s.clone();
                s.sort_by_key(|b| b.all.iter().sum::<u64>());
                s.get(s.len() / 2).copied()
            })
            .collect()
    }

    /// Each op's stamps on its busiest unit, at most: what sizes a window.
    pub fn stamps(&self) -> &[u32] {
        &self.stamps
    }

    /// Ops that at least one replay stamped.
    pub fn covered(&self) -> usize {
        self.samples.iter().filter(|s| !s.is_empty()).count()
    }

    /// Each op's median span over the replays that timed it whole, by its barriers
    /// ([`TraceSamples::whole`]), where no replay stamped its parts.
    pub fn whole_medians(&self) -> Vec<Option<u64>> {
        self.whole
            .iter()
            .zip(&self.samples)
            .map(|(w, s)| (s.is_empty() && !w.is_empty()).then(|| median(w.clone())))
            .collect()
    }

    /// The covered ops' median spans, summed: those stamped in parts and those timed whole.
    pub fn covered_spans(&self) -> u64 {
        let parts: u64 = self.medians().iter().flatten().map(|m| m.span).sum();
        parts + self.whole_medians().iter().flatten().sum::<u64>()
    }

    /// The replays in which the window passes over every op once, if it moves (a segmented trace
    /// profiled with windows): the window starts where the last ended and wraps to the first op
    /// (or [`TraceSamples::from`]),
    /// so these replays stamp each op exactly once. 1 for a trace stamped whole.
    pub fn windows(&self) -> usize {
        if self.segmented {
            windows(&self.stamps, self.from)
        } else {
            1
        }
    }
}

/// The words the math role pushed as a table shows them. Fused code (`tt_isa::ttinsn`) pushes by
/// running, past the counter: time spent pushing and no word counted is that, not no words.
fn words_pushed(push: u64, words: u64) -> String {
    if push > 0 && words == 0 {
        "not counted".into()
    } else {
        words.to_string()
    }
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

    /// A trace's ops charged to the model code's sections (`burn_tt::profile::section`), then its
    /// costliest call sites (a section and an op's label) by time and by entries. Written only
    /// where some op was queued inside a section. Time is the covered ops' median spans; entries
    /// and bytes count every op, covered or not.
    /// A trace's GDDR traffic (counted when it was stored, in the profile mode) against its covered
    /// ops' median spans: by label, then the step budget -- its bytes at [`CARD_READ_GBPS`] against
    /// its time, the products (ops that gathered a `B` operand) apart from everything else.
    fn bytes_tables(&self, out: &mut String, t: &TraceSamples, medians: &[Option<OpTime>]) {
        let covered: Vec<(&OpInfo, &OpTime)> = t
            .ops
            .iter()
            .zip(medians)
            .filter_map(|(o, m)| m.as_ref().map(|m| (o, m)))
            .collect();
        if covered.iter().all(|(o, _)| o.bytes == OpBytes::default()) {
            return;
        }
        #[derive(Default)]
        struct Sum {
            ops: u64,
            span: u64,
            barrier: u64,
            bytes: OpBytes,
        }
        impl Sum {
            fn add(&mut self, o: &OpInfo, m: &OpTime) {
                self.ops += 1;
                self.span += m.span;
                self.barrier += m.barrier;
                self.bytes.add(&o.bytes);
            }
        }
        let mb = |b: u64| b as f64 / 1e6;
        let mut labels: BTreeMap<&str, Sum> = BTreeMap::new();
        for (o, m) in &covered {
            labels.entry(o.label).or_default().add(o, m);
        }
        let mut labels: Vec<_> = labels.into_iter().collect();
        labels.sort_by_key(|(_, s)| std::cmp::Reverse(s.bytes.read + s.bytes.write));
        let _ = writeln!(
            out,
            "\nGDDR traffic by label (all units; `A`/`B`: what gathers read into a product's operands):\n\n\
             | label | ops | us | read MB | write MB | reads | writes | A MB | B MB | ahead MB | GB/s in its span |\n\
             |---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"
        );
        for (label, s) in &labels {
            let b = &s.bytes;
            let _ = writeln!(
                out,
                "| {} | {} | {:.1} | {:.1} | {:.1} | {} | {} | {:.1} | {:.1} | {:.1} | {:.0} |",
                if label.is_empty() {
                    "(unlabelled)"
                } else {
                    label
                },
                s.ops,
                self.us(s.span),
                mb(b.read),
                mb(b.write),
                b.reads,
                b.writes,
                mb(b.a),
                mb(b.b),
                mb(b.ahead),
                gbps(b.read + b.write - b.ahead, self.us(s.span)),
            );
        }
        let (mut products, mut rest, mut all) = (Sum::default(), Sum::default(), Sum::default());
        for (o, m) in &covered {
            all.add(o, m);
            if o.bytes.b > 0 {
                products.add(o, m)
            } else {
                rest.add(o, m)
            }
        }
        let floor = |bytes: u64| bytes as f64 / CARD_READ_GBPS / 1e3;
        let _ = writeln!(
            out,
            "\nStep budget ({} of {} ops covered): {:.1} us, {:.1} MB read and {:.1} MB written; \
             at {CARD_READ_GBPS} GB/s those bytes take {:.1} us, the products' `B` alone {:.1} us. \
             Barriers {:.1} us. The products' `B` is {:.1} MB, {:.1} of it read ahead of its \
             product: over the covered spans the weights stream at {:.0} GB/s.\n\n\
             | part | ops | us | MB moved | entries | GB/s | us at {CARD_READ_GBPS} GB/s | us over it |\n\
             |---|--:|--:|--:|--:|--:|--:|--:|",
            covered.len(),
            t.ops.len(),
            self.us(all.span),
            mb(all.bytes.read),
            mb(all.bytes.write),
            floor(all.bytes.read + all.bytes.write),
            floor(all.bytes.b),
            self.us(all.barrier),
            mb(products.bytes.b),
            mb(products.bytes.ahead),
            gbps(products.bytes.b, self.us(all.span)),
        );
        for (part, s) in [
            ("products", &products),
            ("everything else", &rest),
            ("all", &all),
        ] {
            let moved = s.bytes.read + s.bytes.write;
            let _ = writeln!(
                out,
                "| {part} | {} | {:.1} | {:.1} | {} | {:.0} | {:.1} | {:.1} |",
                s.ops,
                self.us(s.span),
                mb(moved),
                s.bytes.reads + s.bytes.writes,
                gbps(moved, self.us(s.span)),
                floor(moved),
                self.us(s.span) - floor(moved),
            );
        }
        // Where the products' reads land: by label, their in-span reads by channel and NoC #0
        // endpoint, each against an even share (1.00: every channel, or each of the 16 endpoints
        // NoC #0 owns, read alike).
        let mut by_label: BTreeMap<&str, (u64, OpBytes)> = BTreeMap::new();
        for (o, m) in covered.iter().filter(|(o, _)| o.bytes.b > 0) {
            let e = by_label.entry(o.label).or_default();
            e.0 += m.span;
            e.1.add(&o.bytes);
        }
        if !by_label.is_empty() {
            let _ = writeln!(
                out,
                "\nWhere the products read in their spans (by channel and NoC #0 endpoint;                  busiest against an even share, 1.00 even):\n\n                 | label | us | span MB | busiest channel | its share | busiest endpoint | its share |\n\
                 |---|--:|--:|--:|--:|--:|--:|"
            );
            for (label, (span, b)) in &by_label {
                let e = b.span_endpoint();
                let total: u64 = e.iter().flatten().sum();
                if total == 0 {
                    continue;
                }
                let (ch, ch_bytes) = e
                    .iter()
                    .enumerate()
                    .map(|(c, p)| (c, p.iter().sum::<u64>()))
                    .max_by_key(|&(c, b)| (b, std::cmp::Reverse(c)))
                    .unwrap_or_default();
                let ((ec, ep), ep_bytes) = e
                    .iter()
                    .enumerate()
                    .flat_map(|(c, p)| p.iter().enumerate().map(move |(q, &b)| ((c, q), b)))
                    .max_by_key(|&(at, b)| (b, std::cmp::Reverse(at)))
                    .unwrap_or_default();
                let endpoints = (CHANNELS * (PORTS - 1)) as f64;
                let _ = writeln!(
                    out,
                    "| {label} | {:.1} | {:.1} | {ch} | {:.2} | {ec}.{ep} | {:.2} |",
                    self.us(*span),
                    mb(total),
                    ch_bytes as f64 * CHANNELS as f64 / total as f64,
                    ep_bytes as f64 * endpoints / total as f64,
                );
            }
        }
    }

    /// A trace's units against each other, by label: per op, each unit's median work (from its
    /// previous barrier's release to its arrival at the op's), the fastest, the median and the
    /// slowest unit's summed over the label's ops, and the units slowest most often.
    fn skew_table(&self, out: &mut String, t: &TraceSamples) {
        let per_op = t.unit_medians();
        if per_op.iter().all(Vec::is_empty) {
            return;
        }
        #[derive(Default)]
        struct Skew {
            ops: u64,
            units: u64,
            fastest: u64,
            median: u64,
            slowest: u64,
            slowest_units: BTreeMap<u16, u32>,
            /// What the slowest unit moved in its own span, bytes.
            slowest_bytes: u64,
            /// What every unit moved in the op's span, bytes.
            span_bytes: u64,
        }
        let mut labels: BTreeMap<&str, Skew> = BTreeMap::new();
        for (o, units) in t.ops.iter().zip(&per_op) {
            if units.is_empty() {
                continue;
            }
            let mut work: Vec<(u64, u16)> = units.iter().map(|m| (m.work, m.unit)).collect();
            work.sort_unstable();
            let s = labels.entry(o.label).or_default();
            s.ops += 1;
            s.units += work.len() as u64;
            s.fastest += work[0].0;
            s.median += work[work.len() / 2].0;
            let last = work[work.len() - 1];
            s.slowest += last.0;
            *s.slowest_units.entry(last.1).or_default() += 1;
            s.slowest_bytes += o.unit_span_bytes(last.1);
            s.span_bytes += o.bytes.read + o.bytes.write - o.bytes.ahead;
        }
        let mut labels: Vec<_> = labels.into_iter().collect();
        labels.sort_by_key(|(_, s)| std::cmp::Reverse(s.slowest - s.fastest));
        let _ = writeln!(
            out,
            "\nUnits against each other (each unit's own stamps: its work from its last barrier's \
             release to its arrival; {} unit replays did not line up and are left out):\n\n\
             | label | ops | units an op | fastest us | median us | slowest us | slowest - median us | \
             slowest's MB in its span | slowest's GB/s | all units' MB in the span at {CARD_READ_GBPS} GB/s, us | \
             slowest most often |\n\
             |---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|",
            t.unit_mismatches
        );
        for (label, s) in labels {
            let mut often: Vec<_> = s.slowest_units.into_iter().collect();
            often.sort_by_key(|&(u, n)| (std::cmp::Reverse(n), u));
            let often: Vec<String> = often
                .iter()
                .take(4)
                .map(|(u, n)| format!("{u} x{n}"))
                .collect();
            let _ = writeln!(
                out,
                "| {} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.2} | {:.1} | {:.1} | {} |",
                if label.is_empty() {
                    "(unlabelled)"
                } else {
                    label
                },
                s.ops,
                s.units as f64 / s.ops as f64,
                self.us(s.fastest),
                self.us(s.median),
                self.us(s.slowest),
                self.us(s.slowest - s.median),
                s.slowest_bytes as f64 / 1e6,
                gbps(s.slowest_bytes, self.us(s.slowest)),
                s.span_bytes as f64 / CARD_READ_GBPS / 1e3,
                often.join(", ")
            );
        }
    }

    /// The products (ops that read a `B`, or whose description names a matmul: under
    /// `TT_PROBE_STREAM=skip` they read none), each class (label, what, units and `B` bytes) a row of
    /// means over its ops: what a unit reads of `B` in the op's span against what it read ahead,
    /// and the span's parts beside its slowest unit's work and math.
    /// A unit whose `B` was read ahead reads nothing of it in the span, so `B`'s
    /// bytes over the span is not a read rate; the slowest unit's own reads over its own work are.
    fn products_table(&self, out: &mut String, t: &TraceSamples, medians: &[Option<OpTime>]) {
        #[derive(Default)]
        struct Class {
            ops: u64,
            b: u64,
            ahead: u64,
            span: u64,
            barrier: u64,
            kernels: u64,
            control: u64,
            data: u64,
            work: u64,
            push: u64,
            drain: u64,
            /// The slowest unit's `B` read in the span, and all it read there (`A` too).
            b_in_span: u64,
            read_in_span: u64,
            median_work: u64,
        }
        let per_op = t.unit_medians();
        let mut classes: BTreeMap<(&str, &str, usize, u64), Class> = BTreeMap::new();
        for ((o, m), units) in t.ops.iter().zip(medians).zip(&per_op) {
            let (Some(m), false) = (m, units.is_empty()) else {
                continue;
            };
            // A product reads a `B`, or is one with its reads skipped (`TT_PROBE_STREAM=skip`).
            if o.bytes.b == 0 && !o.what.contains("matmul") {
                continue;
            }
            let mut work: Vec<&UnitMedian> = units.iter().collect();
            work.sort_by_key(|u| (u.work, u.unit));
            let slowest = work[work.len() - 1];
            let mine = o.unit_bytes(slowest.unit).copied().unwrap_or_default();
            let c = classes
                .entry((o.label, o.what, o.units, o.bytes.b))
                .or_default();
            c.ops += 1;
            c.b += o.bytes.b;
            c.ahead += o.bytes.ahead.min(o.bytes.b);
            c.span += m.span;
            c.barrier += m.barrier;
            c.kernels += m.kernels;
            c.control += m.control;
            c.data += m.data;
            c.work += slowest.work;
            c.push += slowest.push;
            c.drain += slowest.drain;
            c.b_in_span += mine.b.saturating_sub(mine.ahead);
            c.read_in_span += o.unit_span_bytes(slowest.unit);
            c.median_work += work[work.len() / 2].work;
        }
        if classes.is_empty() {
            return;
        }
        let mut rows: Vec<_> = classes.into_iter().collect();
        rows.sort_by_key(|(_, c)| std::cmp::Reverse(c.span));
        let _ = writeln!(
            out,
            "\nProducts: a unit's `B` in the op's span against what it read ahead, and the span's \
             parts (means over a class's ops; each op's slowest unit by its own stamps). `B` a unit \
             over the span is what a reader of bytes and spans would call the rate; a unit whose `B` \
             was read ahead reads none of it in the span, which is then its `K` chain (the math \
             role's push, which waits behind the unpacker and so behind data) and the op's fixed \
             costs:\n\n\
             | label | what | ops | units | `B` a unit, KB | read ahead | span us | barrier / kernels / \
             control / data us | `B` a unit over the span, GB/s | slowest unit's work us | its push us | \
             its drain us | its `B` in the span, KB | its reads in the span over its work, GB/s | \
             median unit's work us |\n\
             |---|---|--:|--:|--:|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|"
        );
        for ((label, what, units, _), c) in rows {
            let n = c.ops as f64;
            let each = |v: u64| self.us(v) / n;
            let per_unit = c.b as f64 / c.ops as f64 / units.max(1) as f64;
            let _ = writeln!(
                out,
                "| {} | {what} | {} | {units} | {:.1} | {} | {:.1} | {:.1} / {:.1} / {:.1} / {:.1} | \
                 {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} |",
                if label.is_empty() {
                    "(unlabelled)"
                } else {
                    label
                },
                c.ops,
                per_unit / 1e3,
                match c.b {
                    0 => "-".to_string(),
                    b => format!("{:.0}%", 100.0 * c.ahead as f64 / b as f64),
                },
                each(c.span),
                each(c.barrier),
                each(c.kernels),
                each(c.control),
                each(c.data),
                per_unit / each(c.span).max(f64::MIN_POSITIVE) / 1e3,
                each(c.work),
                each(c.push),
                each(c.drain),
                c.b_in_span as f64 / n / 1e3,
                gbps(c.read_in_span, self.us(c.work)),
                each(c.median_work),
            );
        }
    }

    /// A trace's GDDR reads card-wide over its replays ([`TraceSamples::reads`]): in all, how long
    /// the card read at what share of [`CARD_READ_GBPS`] (each op's span in [`READ_BINS`] parts),
    /// and by label, against what the label's ops read in their own spans.
    fn reads_table(&self, out: &mut String, t: &TraceSamples, medians: &[Option<OpTime>]) {
        let reads = t.read_medians();
        let measured: Vec<(&OpInfo, &OpTime, &[u64; READ_BINS])> = t
            .ops
            .iter()
            .zip(medians)
            .zip(&reads)
            .filter_map(|((o, m), r)| Some((o, m.as_ref()?, r.as_ref()?)))
            .collect();
        if measured.is_empty() {
            return;
        }
        // Time at each share of the card's rate: under 25%, 25-50%, 50-75%, 75-90%, 90% and over.
        const SHARES: [f64; 4] = [0.25, 0.5, 0.75, 0.9];
        let mut at = [0f64; 5];
        let (mut bytes, mut span) = (0u64, 0u64);
        #[derive(Default)]
        struct Label {
            ops: u64,
            span: u64,
            issued: u64,
            own: u64,
            bins: [u64; READ_BINS],
        }
        let mut labels: BTreeMap<&str, Label> = BTreeMap::new();
        for &(o, m, r) in &measured {
            let part = self.us(m.span) / READ_BINS as f64;
            for &b in r {
                let share = gbps(b, part) / CARD_READ_GBPS;
                at[SHARES.iter().take_while(|&&s| share >= s).count()] += part;
            }
            let issued: u64 = r.iter().sum();
            bytes += issued;
            span += m.span;
            let l = labels.entry(o.label).or_default();
            l.ops += 1;
            l.span += m.span;
            l.issued += issued;
            l.own += o.bytes.read - o.bytes.ahead;
            for (s, b) in l.bins.iter_mut().zip(r) {
                *s += b;
            }
        }
        let _ = writeln!(
            out,
            "\nThe card's GDDR reads (every unit's B, as it issued them, by its `READ_BYTES` marks, \
             on unit 0's clock; {} of the trace's ops measured): {:.1} MB in {:.1} us, {:.0} GB/s. \
             Time at under 25% / 25-50% / 50-75% / 75-90% / 90% and over of {CARD_READ_GBPS} GB/s \
             (by eighths of each op's span): {:.1} / {:.1} / {:.1} / {:.1} / {:.1} us.\n\n\
             | label | ops | us | MB read in the span | GB/s | its own MB in the span | \
             GB/s by eighth of the span |\n|---|--:|--:|--:|--:|--:|---|",
            measured.len(),
            bytes as f64 / 1e6,
            self.us(span),
            gbps(bytes, self.us(span)),
            at[0],
            at[1],
            at[2],
            at[3],
            at[4],
        );
        let mut labels: Vec<_> = labels.into_iter().collect();
        labels.sort_by_key(|(_, l)| std::cmp::Reverse(l.span));
        for (label, l) in labels {
            let part = self.us(l.span) / READ_BINS as f64;
            let bins: Vec<String> = l
                .bins
                .iter()
                .map(|&b| format!("{:.0}", gbps(b, part)))
                .collect();
            let _ = writeln!(
                out,
                "| {} | {} | {:.1} | {:.2} | {:.0} | {:.2} | {} |",
                if label.is_empty() {
                    "(unlabelled)"
                } else {
                    label
                },
                l.ops,
                self.us(l.span),
                l.issued as f64 / 1e6,
                gbps(l.issued, self.us(l.span)),
                l.own as f64 / 1e6,
                bins.join(" ")
            );
        }
    }

    /// Each measured op's median span, its read bins and its own units, with the bins' width in
    /// microseconds: what [`ProfileReport::tails_table`] and [`ProfileReport::tails_tsv`] read.
    fn read_bins<'a>(
        &self,
        t: &'a TraceSamples,
        medians: &[Option<OpTime>],
    ) -> Vec<(usize, &'a OpInfo, f64, ReadBins)> {
        t.ops
            .iter()
            .zip(medians)
            .zip(t.read_bin_medians())
            .enumerate()
            .filter_map(|(k, ((o, m), r))| {
                Some((k, o, self.us(m.as_ref()?.span) / READ_BINS as f64, r?))
            })
            .collect()
    }

    /// The card's read capacity left unused, in microseconds of [`CARD_READ_GBPS`], in a part of an
    /// op's span where some of its own units have already arrived at its barrier (its tail): the
    /// most a unit freed there could buy by reading later ops' bytes ahead, if nothing else bound
    /// them. Zero outside the tail.
    fn tail_slack(r: &ReadBins, i: usize, part: f64) -> f64 {
        if r.working[i] >= r.working[0] {
            return 0.0;
        }
        part * (1.0 - gbps(r.all[i], part) / CARD_READ_GBPS).max(0.0)
    }

    /// A trace's product tails ([`ReadBins`]): by label, the GDDR rate in eighths of the span split
    /// into the op's own units and units reading ahead, its own units still at work, and the
    /// capacity unused while some of them wait at its barrier ([`ProfileReport::tail_slack`]).
    /// Their sum is an upper bound on what starting freed units' reads early could save (H4).
    fn tails_table(&self, out: &mut String, t: &TraceSamples, medians: &[Option<OpTime>]) {
        let measured = self.read_bins(t, medians);
        if measured.is_empty() {
            return;
        }
        #[derive(Default)]
        struct Label {
            ops: u64,
            part: f64,
            all: [u64; READ_BINS],
            own: [u64; READ_BINS],
            working: [u64; READ_BINS],
            slack: f64,
        }
        let mut labels: BTreeMap<&str, Label> = BTreeMap::new();
        let mut slack = 0.0;
        for (_, o, part, r) in &measured {
            let l = labels.entry(o.label).or_default();
            l.ops += 1;
            l.part += part;
            for i in 0..READ_BINS {
                l.all[i] += r.all[i];
                l.own[i] += r.own[i];
                l.working[i] += u64::from(r.working[i]);
                let s = Self::tail_slack(r, i, *part);
                l.slack += s;
                slack += s;
            }
        }
        let _ = writeln!(
            out,
            "\nTails (each op's eighths: GB/s of its own units, the units that ran a share of it, and \
             of units reading ahead for later ops; its own units still at work, a mean an op; and the \
             card's capacity at {CARD_READ_GBPS} GB/s left unused in the eighths after its first unit \
             arrived): **{:.1} us unused in tails a replay**, an upper bound on what reading ahead \
             from freed units could save.\n\n\
             | label | ops | tail slack us | own GB/s by eighth | ahead GB/s by eighth | \
             own units at work by eighth |\n|---|--:|--:|---|---|---|",
            slack
        );
        let mut labels: Vec<_> = labels.into_iter().collect();
        labels.sort_by(|a, b| b.1.slack.total_cmp(&a.1.slack));
        for (label, l) in labels {
            let row = |v: &[u64; READ_BINS], f: &dyn Fn(u64) -> String| {
                v.iter().map(|&x| f(x)).collect::<Vec<_>>().join(" ")
            };
            let _ = writeln!(
                out,
                "| {} | {} | {:.1} | {} | {} | {} |",
                if label.is_empty() {
                    "(unlabelled)"
                } else {
                    label
                },
                l.ops,
                l.slack,
                row(&l.own, &|b| format!("{:.0}", gbps(b, l.part))),
                row(&std::array::from_fn(|i| l.all[i] - l.own[i]), &|b| format!(
                    "{:.0}",
                    gbps(b, l.part)
                )),
                row(&l.working, &|n| format!("{:.1}", n as f64 / l.ops as f64)),
            );
        }
    }

    /// A trace's math role against its units' work, by label: per op, the slowest unit's work, and
    /// its math role's pushing and its waits after pushing for the coprocessor
    /// ([`ProfileOptions::push`]). A label whose pushing is most of its work, with little drain, is
    /// bound by its pushing: what a faster push (`.ttinsn`) would take from.
    fn push_table(&self, out: &mut String, t: &TraceSamples) {
        let per_op = t.unit_medians();
        if per_op.iter().flatten().all(|m| m.push == 0 && m.drain == 0) {
            return;
        }
        #[derive(Default)]
        struct Push {
            ops: u64,
            work: u64,
            push: u64,
            drain: u64,
            words: u64,
            /// Of `push`, the ops' whose pushing ran at the runner's own rate.
            bound: u64,
            /// What fused code would save of `bound`, op by op: its pushing less its words at
            /// fused code's rate. An op already fused pushes near that rate and saves nothing.
            fusable: u64,
            /// Of `push` and `ops`, those of ops whose words were not counted: fused code pushes
            /// by running, past the counter ([`words_pushed`]).
            uncounted: u64,
            uncounted_ops: u64,
        }
        let mut labels: BTreeMap<&str, Push> = BTreeMap::new();
        let mut all = Push::default();
        for (o, units) in t.ops.iter().zip(&per_op) {
            let Some(slowest) = units.iter().max_by_key(|m| (m.work, m.unit)) else {
                continue;
            };
            let bound = slowest.words > 0
                && slowest.push as f64 <= PUSH_BOUND_CYCLES_A_WORD * slowest.words as f64;
            let uncounted = slowest.push > 0 && slowest.words == 0;
            for p in [labels.entry(o.label).or_default(), &mut all] {
                p.ops += 1;
                p.work += slowest.work;
                p.push += slowest.push;
                p.drain += slowest.drain;
                p.words += slowest.words;
                if bound {
                    p.bound += slowest.push;
                    p.fusable += slowest
                        .push
                        .saturating_sub((FUSED_CYCLES_A_WORD * slowest.words as f64) as u64);
                }
                if uncounted {
                    p.uncounted += slowest.push;
                    p.uncounted_ops += 1;
                }
            }
        }
        let mut labels: Vec<_> = labels.into_iter().collect();
        labels.sort_by_key(|(_, p)| std::cmp::Reverse(p.bound));
        let pct = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;
        // Over the ops whose words were counted only: an op's pushing with no word counted is fused
        // code's, and spread over the others' words it would read as a slow push.
        let rate = |p: &Push| (p.words > 0).then(|| (p.push - p.uncounted) as f64 / p.words as f64);
        let words = |p: &Push| match (p.uncounted_ops, p.ops) {
            (0, _) => p.words.to_string(),
            (n, ops) if n == ops => "not counted".into(),
            (n, ops) => format!("{} ({n} of {ops} ops not counted)", p.words),
        };
        let reading = match rate(&all) {
            None => "No op's words were counted, so the rate is unknown".to_string(),
            Some(r) if r <= PUSH_BOUND_CYCLES_A_WORD => format!(
                "Over the ops whose words were counted, {r:.1} cycles a word: near the runner's own ~3.3, \
                 so their pushing ran as fast as the runner pushes"
            ),
            Some(r) => format!(
                "Over the ops whose words were counted, {r:.1} cycles a word: far above the runner's own \
                 ~3.3, so their pushes waited on a full FIFO behind the backend"
            ),
        };
        // Op by op ([`FUSED_CYCLES_A_WORD`]).
        let saved = |p: &Push| self.us(p.fusable);
        let _ = writeln!(
            out,
            "\nThe math role on each op's slowest unit (its own totals, stamped by the mover after each \
             kernel): pushing {:.1} us of {:.1} us of work; waiting after pushing {:.1} us. Of the \
             pushing, {:.1} us ({:.1}%, {} ops) ran fused code, which pushes past the counter: its time is \
             measured, its words are not, and no rate is drawn from it. {reading}. Pushing near the \
             runner's ~3.3 cycles a word is bound by the pushing (at most {PUSH_BOUND_CYCLES_A_WORD} \
             counts here: {:.1} us of it, {:.1}% of the work, and a fused push would save ~{:.1} us). A \
             push waits until the coprocessor takes the word, so time spent pushing is not proof that \
             it was computing.\n\n\
             | label | ops | slowest's work us | push us | words | cycles a word | push-bound us | \
             fused saves ~us | drain us |\n\
             |---|--:|--:|--:|--:|--:|--:|--:|--:|",
            self.us(all.push),
            self.us(all.work),
            self.us(all.drain),
            self.us(all.uncounted),
            pct(all.uncounted, all.push),
            all.uncounted_ops,
            self.us(all.bound),
            pct(all.bound, all.work),
            saved(&all),
        );
        for (label, p) in labels {
            if p.push == 0 && p.drain == 0 {
                continue;
            }
            let _ = writeln!(
                out,
                "| {} | {} | {:.1} | {:.1} | {} | {} | {:.1} | {:.1} | {:.1} |",
                if label.is_empty() {
                    "(unlabelled)"
                } else {
                    label
                },
                p.ops,
                self.us(p.work),
                self.us(p.push),
                words(&p),
                rate(&p).map_or("-".into(), |r| format!("{r:.1}")),
                self.us(p.bound),
                saved(&p),
                self.us(p.drain),
            );
        }
    }

    /// [`Detail::Pipeline`]: a trace's streamed batches by label. Per op, its slowest unit (most work)
    /// in each replay, its time split by the pipeline's steps as shares of its work; and its units'
    /// mean. B's columns (ring, issue, land) and the roles' (starve, kernel, out wait) run at once
    /// on different cores, so a row does not sum to 100%. *What-if saves* is the slowest unit's
    /// pipe less its batches perfectly overlapped ([`PipeStats::ideal`]), a share of its work.
    /// The per-op floor: a replay's time by phase, the products (ops that gathered a `B` operand)
    /// apart from the other ops, and the median other op's phases. What is not data, kernels or a
    /// barrier is the mover's control: descriptors, launches, stream credits, a pair's start, a
    /// chunk's patch, reads issued ahead, the trace's fetches and the wait for the writer.
    fn floor_table(&self, out: &mut String, t: &TraceSamples, medians: &[Option<OpTime>]) {
        let covered: Vec<(&OpInfo, &OpTime)> = t
            .ops
            .iter()
            .zip(medians)
            .filter_map(|(o, m)| m.as_ref().map(|m| (o, m)))
            .collect();
        let (products, rest): (Vec<_>, Vec<_>) = covered.iter().partition(|(o, _)| o.bytes.b > 0);
        if rest.is_empty() {
            return;
        }
        type Phase = (&'static str, fn(&OpTime) -> u64);
        let phases: [Phase; 15] = [
            ("descriptors (`POKE`, `POKE_RUN`)", |m| m.poke),
            ("launch (`LAUNCH`, `KERNEL`)", |m| m.launch),
            ("stream credits (`CB`)", |m| m.cb),
            ("pair start", |m| m.pair_start),
            ("chunk patch", |m| m.patch),
            ("read ahead issued", |m| m.read_ahead),
            ("trace fetch", |m| m.fetch),
            ("writer wait", |m| m.writer),
            ("strip credits", |m| m.credit),
            ("prefetch wait", |m| m.prefetch),
            ("kernels' wait", |m| m.kernels),
            ("barrier", |m| m.barrier),
            ("not stamped (a remainder; `full`: data)", |m| m.data),
            ("other", |m| m.other),
            ("span", |m| m.span),
        ];
        let sum = |ops: &[&(&OpInfo, &OpTime)], f: fn(&OpTime) -> u64| -> u64 {
            ops.iter().map(|(_, m)| f(m)).sum()
        };
        let mid = |ops: &[&(&OpInfo, &OpTime)], f: fn(&OpTime) -> u64| -> u64 {
            median(ops.iter().map(|(_, m)| f(m)).collect())
        };
        let _ = writeln!(
            out,
            "\nThe per-op floor (unit 0's stamps; a replay's us, and the median other op's):\n\n\
             | phase | products ({}), us | other ops ({}), us | an other op's median, us |\n\
             |---|--:|--:|--:|",
            products.len(),
            rest.len()
        );
        for (name, f) in phases {
            let _ = writeln!(
                out,
                "| {name} | {:.1} | {:.1} | {:.2} |",
                self.us(sum(&products, f)),
                self.us(sum(&rest, f)),
                self.us(mid(&rest, f)),
            );
        }
        let dropped = sum(&products, |m| m.unmatched) + sum(&rest, |m| m.unmatched);
        let moved = sum(&products, |m| m.dropped) + sum(&rest, |m| m.dropped);
        let span = sum(&products, |m| m.span) + sum(&rest, |m| m.span);
        let share = 100.0 * moved as f64 / span.max(1) as f64;
        let _ = writeln!(
            out,
            "\nStamps dropped as unmatched, a replay's median an op summed: {dropped} (a begin whose \
             kind was still open, or an end with nothing open: the timestamper repeats or loses \
             stamps written back to back). The time they moved into the remainder is at most \
             {:.1} us, {share:.2}% of the covered span.",
            self.us(moved)
        );
        if share > 1.0 {
            let _ = writeln!(
                out,
                "\n**Dropped stamps moved up to {share:.1}% of the covered span into the remainder** \
                 ({:.1} us): a part that looks too small, or a remainder that looks too large, may be \
                 this.",
                self.us(moved)
            );
        }
        self.f3_lines(out, t, medians);
    }

    /// The bound of F3 (`docs/learnings/failed-approaches.md`): the writer waits that the
    /// next op need not wait for, since it touches none of what they drain
    /// ([`OpInfo::writes_unread`]). Told on unit 0 and on each op's last unit to arrive at its
    /// barrier (the least wait there: the barrier's tail), each as an upper bound (the whole wait
    /// of an op any of whose merged ops leaves its writes alone) and pro rata (the wait times the
    /// share of its merged ops that do), against the covered ops' span.
    fn f3_lines(&self, out: &mut String, t: &TraceSamples, medians: &[Option<OpTime>]) {
        if t.ops.iter().all(|o| o.writes_unread.is_empty()) {
            return;
        }
        let units = t.unit_medians();
        let (mut span, mut ops, mut known) = (0u64, 0usize, 0usize);
        // [all, upper, pro rata] on unit 0, then on the last unit.
        let mut zero = [0f64; 3];
        let mut last = [0f64; 3];
        let mut free_ops = [0usize; 2];
        let add = |acc: &mut [f64; 3], writer: u64, c: Option<[u16; 2]>, n: &mut usize| {
            let w = writer as f64;
            acc[0] += w;
            if let Some([free, of]) = c.filter(|c| c[1] > 0) {
                if free > 0 {
                    acc[1] += w;
                    *n += 1;
                }
                acc[2] += w * free as f64 / of as f64;
            }
        };
        for (k, (o, m)) in t.ops.iter().zip(medians).enumerate() {
            let Some(m) = m else { continue };
            ops += 1;
            span += m.span;
            known += !o.writes_unread.is_empty() as usize;
            add(&mut zero, m.writer, o.writes_unread(0), &mut free_ops[0]);
            if let Some(l) = units.get(k).and_then(|us| us.iter().min_by_key(|u| u.wait)) {
                add(
                    &mut last,
                    l.writer,
                    o.writes_unread(l.unit),
                    &mut free_ops[1],
                );
            }
        }
        let ms = |c: f64| self.us(c as u64) / 1e3;
        let pct = |c: f64| 100.0 * c / span.max(1) as f64;
        let _ = writeln!(
            out,
            "\nF3, the writer's drain off the critical path: the writer waits the next op need not \
             wait for ({known} of {ops} covered ops' footprints known; the covered span {:.3} ms):\n\n\
             | unit | writer wait, ms | ops whose next leaves a write alone | ceiling, ms (%) | pro rata, ms (%) |\n\
             |---|--:|--:|--:|--:|",
            ms(span as f64),
        );
        for (name, acc, n) in [
            ("0", zero, free_ops[0]),
            ("last to arrive", last, free_ops[1]),
        ] {
            let _ = writeln!(
                out,
                "| {name} | {:.3} | {n} | {:.3} ({:.1}%) | {:.3} ({:.1}%) |",
                ms(acc[0]),
                ms(acc[1]),
                pct(acc[1]),
                ms(acc[2]),
                pct(acc[2]),
            );
        }
    }

    /// [`ProfileOptions::counters`]: a trace's tile counters by label, as shares of NC's cycles
    /// between its samples (units and replays summed), with how far the samples lay from B's
    /// stamps of the same boundaries.
    fn counter_table(&self, out: &mut String, t: &TraceSamples) {
        if t.counters.iter().all(|c| c.pairs == 0) || self.counter_names.len() < 2 {
            return;
        }
        let names = &self.counter_names[1..];
        type Row = (u64, NcCounts, u64, std::collections::BTreeSet<u16>);
        let mut labels: BTreeMap<&str, Row> = BTreeMap::new();
        let mut all = NcCounts::default();
        let mut runs = 0;
        let mut distinct: std::collections::BTreeSet<u16> = std::collections::BTreeSet::new();
        for (((o, c), r), us) in t
            .ops
            .iter()
            .zip(&t.counters)
            .zip(&t.counter_runs)
            .zip(&t.counter_units)
        {
            if c.pairs == 0 && c.unpaired == 0 {
                continue;
            }
            let e = labels.entry(o.label).or_default();
            e.0 += 1;
            e.1.add(c);
            e.2 += r;
            e.3.extend(us);
            all.add(c);
            runs += r;
            distinct.extend(us);
        }
        // The units that streamed any op of the trace in the replays kept.
        let streamed = t
            .pipe_batches
            .iter()
            .flat_map(|b| b.iter().map(|u| u.0))
            .collect::<std::collections::BTreeSet<u16>>()
            .len();
        let _ = write!(
            out,
            "\nTile counters, read by RISCV NC as it took each op's writer section and once its writes \
             had landed (`TT_PROFILE_COUNTERS`): each a share of NC's cycles between the two, units and \
             replays summed. A share is of NC's window, from taking the writer section to its writes \
             landed, not of the op's compute. {} pairs, {} samples unpaired. NC's first sample lay at \
             most {} cycles after B's start of its pair, and {} pairs had it over {} (NC took the pair \
             late: their counts may begin with what ran before). The most any pair lost to that late \
             start was {:.2}% of its window, the most a share below undercounts the op's own start by \
             (`worst lost %` a label). NC samples last just before it \
             publishes that it is done; B saw that up to {} cycles later (its poll, which can follow a \
             turn of its prefetch: not in the counts). Coverage: {} unit-op samples of {} that ran \
             these ops, on {} distinct units of the {} that streamed any; a unit not sampled is not in \
             the counts.\n\n| label | ops | units sampled of run | distinct units | pairs | cycles |",
            all.pairs,
            all.unpaired,
            all.begin_after.map_or("-".into(), |c| c.to_string()),
            all.misses,
            COUNTER_MISS_CYCLES,
            all.lost_ppm as f64 / 1e4,
            all.end_before.map_or("-".into(), |c| c.to_string()),
            all.units,
            runs,
            distinct.len(),
            streamed,
        );
        for n in names {
            let _ = write!(out, " {n} % |");
        }
        let _ = write!(out, " misses | worst lost % |\n|---|--:|--:|--:|--:|--:|");
        for _ in names {
            out.push_str("--:|");
        }
        out.push_str("--:|--:|\n");
        let mut rows: Vec<_> = labels.into_iter().collect();
        rows.sort_by_key(|(_, (_, c, _, _))| std::cmp::Reverse(c.cycles));
        for (label, (ops, c, run, us)) in rows {
            let _ = write!(
                out,
                "| {} | {ops} | {} of {run} | {} | {} | {} |",
                named(label),
                c.units,
                us.len(),
                c.pairs,
                c.cycles
            );
            for d in &c.deltas[1..=names.len()] {
                let _ = write!(out, " {:.1} |", 100.0 * *d as f64 / c.cycles.max(1) as f64);
            }
            let _ = writeln!(out, " {} | {:.2} |", c.misses, c.lost_ppm as f64 / 1e4);
        }
    }

    /// [`ProfileOptions::counters`]: every trace op's units from the first replay that logged it,
    /// one line a unit: NC's pairs, its cycles between samples, each counter's count, and the
    /// farthest its samples lay from B's stamps (cycles).
    pub fn counters_tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from("source\tindex\tlabel\twhat\tunit\tpairs\tunpaired\tcycles");
        for n in self.counter_names.iter().skip(1) {
            let _ = write!(out, "\t{}", n.replace(' ', "_"));
        }
        out.push_str("\tbegin_after\tend_before\tmisses\n");
        for (&id, t) in &self.traces {
            let source = name(id);
            for (i, (o, units)) in t.ops.iter().zip(&t.pipe_batches).enumerate() {
                for (u, _, _, _, nc) in units {
                    let c = &nc.counters;
                    if c.pairs == 0 && c.unpaired == 0 {
                        continue;
                    }
                    let _ = write!(
                        out,
                        "{source}\t{i}\t{}\t{}\t{u}\t{}\t{}\t{}",
                        o.label, o.what, c.pairs, c.unpaired, c.cycles
                    );
                    for d in &c.deltas[1..self.counter_names.len().max(1)] {
                        let _ = write!(out, "\t{d}");
                    }
                    let o = |v: Option<u64>| v.map_or(String::new(), |v| v.to_string());
                    let _ = writeln!(
                        out,
                        "\t{}\t{}\t{}",
                        o(c.begin_after),
                        o(c.end_before),
                        c.misses
                    );
                }
            }
        }
        out
    }

    fn pipeline_table(&self, out: &mut String, t: &TraceSamples) {
        if t.pipes.iter().all(Vec::is_empty) {
            return;
        }
        #[derive(Default)]
        struct Row {
            ops: u64,
            samples: u64,
            units: u64,
            slowest: PipeStats,
            sum: PipeStats,
            sender_units: u64,
            senders: PipeStats,
        }
        let mut rows: Vec<(&str, Row)> = Vec::new();
        for (o, samples) in t.ops.iter().zip(&t.pipes) {
            if samples.is_empty() {
                continue;
            }
            let at = match rows.iter().position(|(l, _)| *l == o.label) {
                Some(i) => i,
                None => {
                    rows.push((o.label, Row::default()));
                    rows.len() - 1
                }
            };
            let r = &mut rows[at].1;
            r.ops += 1;
            for s in samples {
                r.samples += 1;
                r.units += s.units;
                r.slowest.add(&s.slowest);
                r.sum.add(&s.sum);
                r.sender_units += s.sender_units;
                r.senders.add(&s.senders);
            }
        }
        rows.sort_by_key(|(_, r)| std::cmp::Reverse(r.slowest.work / r.samples.max(1) * r.ops));
        let mut dropped: Vec<String> = DROP_REASONS
            .iter()
            .zip(t.pipe_dropped)
            .filter(|(_, n)| *n > 0)
            .map(|(why, n)| format!("{n} {why}"))
            .collect();
        let mut by_label: Vec<(&str, u32)> = Vec::new();
        for (o, &n) in t.ops.iter().zip(&t.pipe_dropped_ops) {
            if n == 0 {
                continue;
            }
            match by_label.iter_mut().find(|(l, _)| *l == o.label) {
                Some((_, m)) => *m += n,
                None => by_label.push((o.label, n)),
            }
        }
        by_label.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        if !by_label.is_empty() {
            dropped.push(format!(
                "by label {}",
                by_label
                    .iter()
                    .take(8)
                    .map(|(l, n)| format!("`{l}` {n}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        let dropped = if dropped.is_empty() {
            "none".to_string()
        } else {
            dropped.join("; ")
        };
        let _ = writeln!(
            out,
            "\nStreamed batches by label (`Detail::Pipeline`): per op, its slowest unit's work and its \
             shares of it; B's columns and the roles' overlap in time. Pairs told: {}; not told: {}; \
             bases the timestamper repeated: {}.\n\n\
             | label | ops | units | batches a unit | slowest unit us | head | ring | issue | land | \
             starve | kernel | out wait | tail | overlap | what-if saves | mean unit us | its ring | \
             its starve |\n|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
            t.pipe_told,
            dropped,
            t.pipe_repeats
        );
        let share = |part: u64, whole: u64| 100.0 * part as f64 / whole.max(1) as f64;
        for (label, r) in rows.iter().filter(|(_, r)| r.sum.batches > 0) {
            let (w, m) = (&r.slowest, &r.sum);
            let _ = writeln!(
                out,
                "| {label} | {} | {:.0} | {:.1} | {:.2} | {:.0}% | {:.0}% | {:.0}% | {:.0}% | {:.0}% | \
                 {:.0}% | {:.0}% | {:.0}% | {:.0}% | {:.0}% | {:.2} | {:.0}% | {:.0}% |",
                r.ops,
                r.units as f64 / r.samples.max(1) as f64,
                m.batches as f64 / r.units.max(1) as f64,
                self.us(w.work) / r.samples.max(1) as f64,
                share(w.head, w.work),
                share(w.ring, w.work),
                share(w.issue, w.work),
                share(w.land, w.work),
                share(w.starve, w.work),
                share(w.kernel, w.work),
                share(w.out_wait, w.work),
                share(w.tail, w.work),
                share(w.overlap, w.work),
                share(w.pipe.saturating_sub(w.ideal), w.work),
                self.us(m.work) / r.units.max(1) as f64,
                share(m.ring, m.work),
                share(m.starve, m.work),
            );
        }
        let senders: Vec<SenderRow> = rows
            .iter()
            .map(|(l, r)| (*l, r.samples, r.units, &r.sum, r.sender_units, &r.senders))
            .collect();
        self.sender_table(out, &senders);
        let roles: Vec<(&str, u64, &PipeStats)> =
            rows.iter().map(|(l, r)| (*l, r.units, &r.sum)).collect();
        self.roles_table(out, &roles);
    }

    /// The roles in each label's streamed kernels, summed over its units ([`RoleTotals`]): each
    /// role's pushing a word and its shares of the units' pipe (first grant to last push) spent
    /// pushing, draining, waiting on its stream and retiring batches. A role's pushing a word at
    /// or under [`PUSH_BOUND_CYCLES_A_WORD`] (marked `*`) runs at the core's own rate: its feed
    /// binds it. Far above, its pushes stalled behind a busy unit or a semaphore.
    fn roles_table(&self, out: &mut String, rows: &[(&str, u64, &PipeStats)]) {
        if rows.iter().all(|(_, _, m)| !m.roles.any()) {
            return;
        }
        let _ = writeln!(
            out,
            "\nThe roles in the streamed kernels (`Detail::Pipeline`, summed over units): each \
             role's cycles a pushed word (`*` at or under {PUSH_BOUND_CYCLES_A_WORD}: its feed \
             binds) and its shares of the pipe pushing, draining, waiting on its stream and \
             retiring batches.\n\n\
             | label | pipe us a unit | T0 c/w | T0 push | T0 drain | T0 wait | T0 retire | \
             T1 c/w | T1 push | T1 drain | T1 retire | T2 c/w | T2 push | T2 drain | T2 wait | \
             T2 retire |\n|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"
        );
        let share = |part: u64, whole: u64| 100.0 * part as f64 / whole.max(1) as f64;
        for (label, units, m) in rows.iter().filter(|(_, _, m)| m.roles.any()) {
            let r = &m.roles;
            let cw = |t: usize| match r.cycles_a_word(t) {
                Some(c) if c <= PUSH_BOUND_CYCLES_A_WORD => format!("{c:.2}*"),
                Some(c) => format!("{c:.2}"),
                None => "-".to_string(),
            };
            let mut line = format!(
                "| {label} | {:.1} |",
                self.us(m.pipe) / (*units).max(1) as f64
            );
            for t in 0..3 {
                let _ = write!(
                    line,
                    " {} | {:.0}% | {:.0}% |",
                    cw(t),
                    share(r.push[t], m.pipe),
                    share(r.drain[t], m.pipe)
                );
                if t != 1 {
                    let _ = write!(line, " {:.0}% |", share(r.wait[t], m.pipe));
                }
                let _ = write!(line, " {:.0}% |", share(r.retire[t], m.pipe));
            }
            let _ = writeln!(out, "{line}");
        }
    }

    /// [`Detail::Pipeline`]'s units that send strips on (`tile_op::multicast`), and every unit's NC
    /// ([`NcStats`]), by label: the mean sender's B and NC, and the mean other unit's B credit waits
    /// and NC, each as a share of the mean unit's work.
    fn sender_table(&self, out: &mut String, rows: &[SenderRow]) {
        if rows.iter().all(|r| r.3.nc.records == 0 && r.4 == 0) {
            return;
        }
        let lost: u64 = rows.iter().map(|r| r.3.nc.lost).sum();
        let _ = writeln!(
            out,
            "\nSenders and NC by label (`Detail::Pipeline`, NC's entry log): the mean sender's (`s`) and \
             the mean other unit's (`r`) times as shares of that unit's work. B: gather (its strip's \
             reads issued), ring (waiting for a transfer half), credit wait (for strips). NC: transfer \
             wait (for B's strip), credit wait (for readers' frees), multicast and settle (its \
             requests and acknowledgements), ready (raising and copying the ready word), output wait \
             (for its own T2), write, idle (between its lists). NC records lost: {lost}.\n\n\
             | label | senders | s work us | s strips | s B gather | s B ring | s B credit wait | \
             s NC transfer wait | s NC credit wait | s NC multicast | s NC settle | s NC ready | \
             s NC output wait | s NC write | s NC idle | r work us | r B credit wait | \
             r NC output wait | r NC write | r NC idle |\n\
             |---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"
        );
        let share = |part: u64, whole: u64| 100.0 * part as f64 / whole.max(1) as f64;
        for &(label, samples, units, all, n, s) in rows {
            let mut r = *all;
            // The others: every unit less the senders.
            for (a, b) in [
                (&mut r.work, s.work),
                (&mut r.credit_wait, s.credit_wait),
                (&mut r.nc.output_wait, s.nc.output_wait),
                (&mut r.nc.write, s.nc.write),
                (&mut r.nc.idle, s.nc.idle),
            ] {
                *a = a.saturating_sub(b);
            }
            let others = units.saturating_sub(n);
            let (sn, rn) = (n.max(1) as f64, others.max(1) as f64);
            let nc = &s.nc;
            let _ = writeln!(
                out,
                "| {label} | {:.1} | {:.1} | {:.1} | {:.0}% | {:.0}% | {:.0}% | {:.0}% | {:.0}% | \
                 {:.0}% | {:.0}% | {:.0}% | {:.0}% | {:.0}% | {:.0}% | {:.1} | {:.0}% | {:.0}% | \
                 {:.0}% | {:.0}% |",
                n as f64 / samples.max(1) as f64,
                self.us(s.work) / sn,
                nc.strips.max(s.sent) as f64 / sn,
                share(s.gather, s.work),
                share(s.transfer_ring, s.work),
                share(s.credit_wait, s.work),
                share(nc.transfer_wait, s.work),
                share(nc.credit_wait, s.work),
                share(nc.multicast, s.work),
                share(nc.settle, s.work),
                share(nc.credit + nc.copy, s.work),
                share(nc.output_wait, s.work),
                share(nc.write, s.work),
                share(nc.idle, s.work),
                self.us(r.work) / rn,
                share(r.credit_wait, r.work),
                share(r.nc.output_wait, r.work),
                share(r.nc.write, r.work),
                share(r.nc.idle, r.work),
            );
        }
    }

    /// [`Detail::Pipeline`]: every trace op's units from the first replay that stamped it, one line
    /// a unit, tab-separated: whether it sent strips, B's sent batches and their times, and its NC's
    /// times ([`NcStats`]), in microseconds, with the unit's work on the op.
    pub fn nc_tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from(
            "source\tindex\tlabel\twhat\tunit\tsender\twork_us\tbatches\tsent\tgather_us\t\
             transfer_ring_us\ttransfer_land_us\tcredit_wait_us\tcredit_us\tstarve_us\tkernel_us\t\
             nc_records\tnc_lost\tnc_strips\tnc_outputs\tnc_transfer_wait_us\tnc_transfer_pop_us\t\
             nc_credit_wait_us\tnc_multicast_us\tnc_settle_us\tnc_credit_us\tnc_copy_us\t\
             nc_output_wait_us\tnc_output_pop_us\tnc_write_us\tnc_other_us\tnc_idle_us\n",
        );
        for (&id, t) in &self.traces {
            let source = name(id);
            for (i, (o, units)) in t.ops.iter().zip(&t.pipe_batches).enumerate() {
                for (u, since, arrive, batches, nc) in units {
                    let p = PipeStats::of(*since, *arrive, batches).with_nc(*nc);
                    let _ = write!(
                        out,
                        "{source}\t{i}\t{}\t{}\t{u}\t{}\t{:.3}\t{}\t{}",
                        o.label,
                        o.what,
                        u8::from(p.sender()),
                        self.us(p.work),
                        p.batches,
                        p.sent,
                    );
                    for c in [
                        p.gather,
                        p.transfer_ring,
                        p.transfer_land,
                        p.credit_wait,
                        p.credit,
                        p.starve,
                        p.kernel,
                    ] {
                        let _ = write!(out, "\t{:.3}", self.us(c));
                    }
                    let _ = write!(
                        out,
                        "\t{}\t{}\t{}\t{}",
                        nc.records, nc.lost, nc.strips, nc.outputs
                    );
                    for c in [
                        nc.transfer_wait,
                        nc.transfer_pop,
                        nc.credit_wait,
                        nc.multicast,
                        nc.settle,
                        nc.credit,
                        nc.copy,
                        nc.output_wait,
                        nc.output_pop,
                        nc.write,
                        nc.other,
                        nc.idle,
                    ] {
                        let _ = write!(out, "\t{:.3}", self.us(c));
                    }
                    out.push('\n');
                }
            }
        }
        out
    }

    /// [`Detail::Pipeline`]: every trace op's streamed batches from the first replay that stamped
    /// it, one line a batch on each unit, tab-separated: each step's time in microseconds from the
    /// unit's previous barrier's release ([`Batch`]), and the unit's work on the op.
    pub fn pipeline_tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from(
            "source\tindex\tlabel\twhat\tunit\tbatch\twork_us\treserve_us\tgranted_us\tissued_us\t\
             landed_us\tt0_wait_us\tt0_ready_us\tt0_pop_us\tt2_wait_us\tt2_reserved_us\tt2_push_us\t\
             transfer_reserve_us\ttransfer_granted_us\ttransfer_push_us\ttransfer_landed_us\t\
             credit_wait_us\tcredit_us",
        );
        // The run's role totals, on its last batch's line (`RoleTotals`), zero on the others.
        for t in 0..3 {
            for what in ["push_us", "drain_us", "words", "wait_us", "retire_us"] {
                let _ = write!(out, "\tt{t}_{what}");
            }
        }
        out.push('\n');
        for (&id, t) in &self.traces {
            let source = name(id);
            for (i, (o, units)) in t.ops.iter().zip(&t.pipe_batches).enumerate() {
                for (u, since, arrive, batches, _) in units {
                    let at = |c: u64| self.us(c) - self.us(*since);
                    for (b, x) in batches.iter().enumerate() {
                        let _ = write!(
                            out,
                            "{source}\t{i}\t{}\t{}\t{u}\t{b}\t{:.3}",
                            o.label,
                            o.what,
                            self.us(arrive.saturating_sub(*since)),
                        );
                        for c in [x.reserve, x.granted, x.issued, x.landed]
                            .into_iter()
                            .chain(x.t0)
                            .chain(x.t2)
                        {
                            let _ = write!(out, "\t{:.3}", at(c));
                        }
                        for c in x.transfer {
                            let _ = write!(out, "\t{:.3}", if x.sent() { at(c) } else { 0.0 });
                        }
                        let _ = write!(
                            out,
                            "\t{:.3}\t{:.3}",
                            self.us(x.credit_wait),
                            self.us(x.credit)
                        );
                        let r = &x.roles;
                        for t in 0..3 {
                            let _ = write!(
                                out,
                                "\t{:.3}\t{:.3}\t{}\t{:.3}\t{:.3}",
                                self.us(r.push[t]),
                                self.us(r.drain[t]),
                                r.words[t],
                                self.us(r.wait[t]),
                                self.us(r.retire[t])
                            );
                        }
                        out.push('\n');
                    }
                }
            }
        }
        out
    }

    /// Every trace op's units, one line each, tab-separated: each unit's median work (from its last
    /// barrier's release to its arrival at the op's) and wait there, in microseconds, and its work's
    /// 10th and 90th percentiles over the replays; then the GDDR bytes it read in the op's span from
    /// each channel (`ch0_mb`.., [`OpBytes::span_endpoint`]), which say whether a unit's time follows
    /// the channels it reads; then its median wait for its writer (`writer_us`) and, of the ops
    /// merged into it, those whose writes on the unit the next op does not touch (`unread_ops` of
    /// `ops`, [`OpInfo::writes_unread`]; empty where unknown). New columns go last, so readers by
    /// position are unchanged.
    pub fn skew_tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from(
            "source\tindex\tlabel\twhat\tunit\tsamples\twork_us\twait_us\tspan_mb\tahead_mb\tspan_gbps\tpush_us\tdrain_us\tpush_words\twork_p10_us\twork_p90_us",
        );
        for c in 0..CHANNELS {
            let _ = write!(out, "\tch{c}_mb");
        }
        out.push_str("\twriter_us\tunread_ops\tops\n");
        for (&id, t) in &self.traces {
            let source = name(id);
            for (i, (o, units)) in t.ops.iter().zip(t.unit_medians()).enumerate() {
                for m in units {
                    let u = m.unit;
                    let span = o.unit_span_bytes(u);
                    let ahead = o.unit_bytes(u).map_or(0, |b| b.ahead);
                    let channels = o
                        .unit_bytes(u)
                        .map_or([0; CHANNELS], OpBytes::span_channels);
                    let _ = write!(
                        out,
                        "{source}\t{i}\t{}\t{}\t{u}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.1}\t{:.3}\t{:.3}\t{}\t{:.3}\t{:.3}",
                        o.label,
                        o.what,
                        m.samples,
                        self.us(m.work),
                        self.us(m.wait),
                        span as f64 / 1e6,
                        ahead as f64 / 1e6,
                        gbps(span, self.us(m.work)),
                        self.us(m.push),
                        self.us(m.drain),
                        words_pushed(m.push, m.words),
                        self.us(m.work_p10),
                        self.us(m.work_p90),
                    );
                    for b in channels {
                        let _ = write!(out, "\t{:.3}", b as f64 / 1e6);
                    }
                    let _ = write!(out, "\t{:.3}", self.us(m.writer));
                    match o.writes_unread(u) {
                        Some([free, of]) => {
                            let _ = write!(out, "\t{free}\t{of}");
                        }
                        None => out.push_str("\t\t"),
                    }
                    out.push('\n');
                }
            }
        }
        out
    }

    /// [`Detail::Release`]: every trace op's release taken apart ([`ReleaseSample`]), one line an
    /// op, each part's median over the replays that stamped it, in microseconds, with the share of
    /// replays in which unit 0 arrived last.
    pub fn release_tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from(
            "source\tindex\tlabel\twhat\tunits\tsamples\tcoordinator_last\twait_us\tdrain_us\t\
             arrival_us\tsight_us\tsight_lag_us\ttail_us\tdetect_lag_us\tacks_us\tmulticast_us\t\
             overlapped_us\tflight_us\n",
        );
        for (&id, t) in &self.traces {
            let source = name(id);
            for (i, (o, rs)) in t.ops.iter().zip(&t.releases).enumerate() {
                if rs.is_empty() {
                    continue;
                }
                let m = |f: fn(&ReleaseSample) -> u64| self.us(median(rs.iter().map(f).collect()));
                let mut flights: Vec<i64> = rs.iter().map(ReleaseSample::flight).collect();
                flights.sort_unstable();
                let flight = flights[flights.len() / 2] as f64 * self.us(1);
                let last =
                    rs.iter().filter(|r| r.coordinator_last).count() as f64 / rs.len() as f64;
                let _ = writeln!(
                    out,
                    "{source}\t{i}\t{}\t{}\t{}\t{}\t{last:.2}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{flight:.3}",
                    o.label,
                    o.what,
                    median(rs.iter().map(|r| r.units as u64).collect()),
                    rs.len(),
                    m(|r| r.wait),
                    m(|r| r.drain),
                    m(|r| r.arrival),
                    m(|r| r.sight),
                    m(|r| r.sight_lag),
                    m(|r| r.tail),
                    m(|r| r.detect_lag),
                    m(|r| r.acks),
                    m(|r| r.multicast),
                    m(|r| r.overlapped),
                );
            }
        }
        out
    }

    /// [`ProfileReport::release_tsv`]'s parts summed over each trace's ops (medians, ms a replay),
    /// unit 0 last and not apart: `None` without [`Detail::Release`] samples.
    pub fn release_summary(&self, name: &dyn Fn(u64) -> String) -> Option<String> {
        let mut out = String::new();
        for (&id, t) in &self.traces {
            if t.releases.iter().all(Vec::is_empty) {
                continue;
            }
            let _ = writeln!(
                out,
                "\nRelease latency taken apart (`release.tsv`, {}): per op the last unit's wait, each \
                 part its median over replays, summed over ops, ms a replay. `sight` runs from the \
                 last arrival acknowledged to its sight of the release; `flight` is estimated (what \
                 sight leaves after unit 0's parts, half of each lag bound and half the arrival's \
                 round trip). Under split barriers each part is what B waited of it, so they add \
                 up to the wait, and `overlapped` is the release before the sight that B spent on \
                 the next op's entries, counted in that op's work. Left out: {} ops' replays \
                 where fewer units arrived in the op than ran a share of it (its last unit \
                 unknown).\n",
                name(id),
                t.release_incomplete
            );
            out.push_str(
                "| last unit | ops | wait | drain | arrival | sight | sight lag | tail | unit 0 detect lag | acks | multicast | overlapped | flight |\n\
                 |---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|\n",
            );
            for coordinator in [true, false] {
                let ops: Vec<&Vec<ReleaseSample>> = t
                    .releases
                    .iter()
                    .filter(|rs| {
                        !rs.is_empty()
                            && (rs.iter().filter(|r| r.coordinator_last).count() * 2 > rs.len())
                                == coordinator
                    })
                    .collect();
                let sum = |f: fn(&ReleaseSample) -> u64| {
                    ops.iter()
                        .map(|rs| self.us(median(rs.iter().map(f).collect())))
                        .sum::<f64>()
                        / 1e3
                };
                let flight: f64 = ops
                    .iter()
                    .map(|rs| {
                        let mut f: Vec<i64> = rs.iter().map(ReleaseSample::flight).collect();
                        f.sort_unstable();
                        f[f.len() / 2] as f64 * self.us(1)
                    })
                    .sum::<f64>()
                    / 1e3;
                let _ = writeln!(
                    out,
                    "| {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {flight:.3} |",
                    if coordinator { "unit 0" } else { "another" },
                    ops.len(),
                    sum(|r| r.wait),
                    sum(|r| r.drain),
                    sum(|r| r.arrival),
                    sum(|r| r.sight),
                    sum(|r| r.sight_lag),
                    sum(|r| r.tail),
                    sum(|r| r.detect_lag),
                    sum(|r| r.acks),
                    sum(|r| r.multicast),
                    sum(|r| r.overlapped),
                );
            }
        }
        (!out.is_empty()).then_some(out)
    }

    /// Every measured trace op's reads in each eighth of its span, one line an eighth, tab-separated
    /// ([`ReadBins`]): the rate of its own units and of units reading ahead, its own units still at
    /// work, and the capacity left unused in its tail ([`ProfileReport::tail_slack`]).
    pub fn tails_tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from(
            "source\tindex\tlabel\twhat\tunits\teighth\tpart_us\tall_gbps\town_gbps\tahead_gbps\tworking\tslack_us\n",
        );
        for (&id, t) in &self.traces {
            let source = name(id);
            for (k, o, part, r) in self.read_bins(t, &t.medians()) {
                for i in 0..READ_BINS {
                    let _ = writeln!(
                        out,
                        "{source}\t{k}\t{}\t{}\t{}\t{i}\t{part:.3}\t{:.1}\t{:.1}\t{:.1}\t{}\t{:.3}",
                        o.label,
                        o.what,
                        o.units,
                        gbps(r.all[i], part),
                        gbps(r.own[i], part),
                        gbps(r.all[i] - r.own[i], part),
                        r.working[i],
                        Self::tail_slack(&r, i, part),
                    );
                }
            }
        }
        out
    }

    /// Every trace op's GDDR reads by channel and NoC #0 endpoint, one line a (channel, endpoint)
    /// it reads: in its own span and ahead of it, megabytes, beside the op's median span.
    pub fn channels_tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out =
            String::from("source\tindex\tlabel\twhat\tspan_us\tchannel\tport\tspan_mb\tahead_mb\n");
        for (&id, t) in &self.traces {
            let source = name(id);
            for (i, (o, m)) in t.ops.iter().zip(t.medians()).enumerate() {
                let span = m.map_or(0.0, |m| self.us(m.span));
                let (all, ahead) = (&o.bytes.endpoint, &o.bytes.ahead_endpoint);
                for c in 0..CHANNELS {
                    for p in 0..PORTS {
                        if all[c][p] == 0 {
                            continue;
                        }
                        let _ = writeln!(
                            out,
                            "{source}\t{i}\t{}\t{}\t{span:.3}\t{c}\t{p}\t{:.4}\t{:.4}",
                            o.label,
                            o.what,
                            (all[c][p] - ahead[c][p]) as f64 / 1e6,
                            ahead[c][p] as f64 / 1e6,
                        );
                    }
                }
            }
        }
        out
    }

    /// [`Detail::Full`]: every trace op's entries on unit 0 by kind, one line a kind, averaged over
    /// the replays that stamped the op ([`attribute_entries`]). Microseconds a replay. Empty
    /// without full detail.
    pub fn entries_tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from(
            "source\tindex\tlabel\twhat\tunits\tsamples\tentry\tname\tcount\tus\tgap_us\n",
        );
        for (&id, t) in &self.traces {
            let source = name(id);
            for (i, (o, costs)) in t.ops.iter().zip(&t.entries).enumerate() {
                let n = t.samples[i].len();
                if n == 0 {
                    continue;
                }
                for (&op, c) in costs {
                    let _ = writeln!(
                        out,
                        "{source}\t{i}\t{}\t{}\t{}\t{n}\t{op:#x}\t{}\t{:.2}\t{:.3}\t{:.3}",
                        o.label,
                        o.what,
                        o.units,
                        crate::profile::op_name(op),
                        c.count as f64 / n as f64,
                        self.us(c.cycles) / n as f64,
                        self.us(c.gap) / n as f64,
                    );
                }
            }
        }
        out
    }

    /// The ops timed whole by their barriers ([`TraceSamples::whole_medians`]): their stamps outran a
    /// window by themselves, so no table built from an op's stamps holds them. Said beside such a
    /// table (`what`), so a short table or a blank column is not read as an op that took nothing.
    fn left_out_line(&self, out: &mut String, t: &TraceSamples, what: &str) {
        if t.from > 0 {
            let _ = writeln!(
                out,
                "\n**Not in {what}: ops 0 to {} (from `{}`), before the op the windows start at** \
                 (op {} `{}`, `TT_PROFILE_FROM`): never stamped.\n",
                t.from - 1,
                t.ops[0].label,
                t.from,
                t.ops[t.from].label
            );
        }
        let whole = t.whole_medians();
        let ops: Vec<String> = whole
            .iter()
            .enumerate()
            .filter_map(|(k, w)| {
                let w = (*w)?;
                Some(format!(
                    "op {k} `{}`, {:.1} us ({} stamps on its busiest unit, {} a window)",
                    t.ops[k].label,
                    self.us(w),
                    t.stamps.get(k).copied().unwrap_or(0),
                    window_events()
                ))
            })
            .collect();
        if ops.is_empty() {
            return;
        }
        let us: u64 = whole.iter().flatten().sum();
        let _ = writeln!(
            out,
            "\n**Not in {what}: the ops whose stamps outran a window by themselves ({}, {:.1} us \
             a replay), whose kernels, pushing and drains were not seen** (only their whole time, \
             and the mover's own sums in `waits.tsv`): {}.\n",
            ops.len(),
            self.us(us),
            ops.join("; ")
        );
    }

    /// What of a trace the profile covers, first: its ops and its time on the card, against a
    /// replay's (`covered`, cycles, the covered ops' spans), and the ops too big for any window,
    /// timed whole by their barriers, on how many units.
    fn coverage_lines(&self, out: &mut String, t: &TraceSamples, covered: u64) {
        let whole = t.whole_medians();
        let timed_whole = whole.iter().flatten().count();
        let walls: Vec<u64> = t.replay_records.iter().filter_map(|r| r.wall).collect();
        let time = match walls.is_empty() {
            true => format!("{:.2} ms", self.us(covered) / 1e3),
            false => format!(
                "{:.2} of {:.2} ms a replay on the card",
                self.us(covered) / 1e3,
                self.us(median(walls)) / 1e3
            ),
        };
        let _ = writeln!(
            out,
            "**Covered: {} of {} ops ({timed_whole} of them whole, by their barriers), {time}.**\n",
            t.covered() + timed_whole,
            t.ops.len(),
        );
        let big: Vec<String> = t
            .ops
            .iter()
            .enumerate()
            .filter(|&(k, o)| o.units_over > 0 || whole[k].is_some())
            .map(|(k, o)| {
                let span = match whole[k] {
                    Some(w) => format!("{:.1} us", self.us(w)),
                    None if !t.samples[k].is_empty() => "stamped in parts".to_string(),
                    None => "not yet timed".to_string(),
                };
                format!(
                    "op {k} `{}` ({} units, {} stamps on the busiest): {span}",
                    o.label,
                    o.units_over,
                    t.stamps.get(k).copied().unwrap_or(0)
                )
            })
            .collect();
        if !big.is_empty() {
            let _ = writeln!(
                out,
                "Ops whose stamps outrun a window on some units by themselves, timed whole by their \
                 barriers (what they spend it on is not seen): {}. Each was timed in a replay of \
                 its own and carries that replay's stamps of it, so their spans summed can pass \
                 one replay's time.\n",
                big.join("; ")
            );
        }
    }

    /// What of the host's time the profile spent reading its stamps back, by trace: every wall a
    /// profiled run measures includes it, and it varies from replay to replay with the window each
    /// stamped, so a profiled wall is not a timing ([`readback_took`] for a span of a run).
    fn readback_lines(&self, out: &mut String, name: &dyn Fn(u64) -> String) {
        let rows: Vec<_> = self
            .traces
            .iter()
            .filter(|(_, t)| !t.replay_records.is_empty())
            .map(|(&id, t)| {
                let r = &t.replay_records;
                let host: f64 = r.iter().map(|r| r.host_us).sum();
                let read: f64 = r.iter().map(|r| r.drain_us).sum();
                let least = r.iter().map(|r| r.drain_us).fold(f64::INFINITY, f64::min);
                let most = r.iter().map(|r| r.drain_us).fold(0.0, f64::max);
                (id, r.len(), host, read, least, most)
            })
            .collect();
        let host: f64 = rows.iter().map(|r| r.2).sum();
        let read: f64 = rows.iter().map(|r| r.3).sum();
        if read <= 0.0 {
            return;
        }
        let _ = writeln!(
            out,
            "## A profiled run's walls are not timings\n\nThe host read the stamps back after each \
             replay: **{:.1} ms** of its {:.1} ms from queueing to attribution ({:.0}%). Every wall \
             measured in this run includes it, and it varies with the window each replay stamped \
             (a bench's profiled prefill line says how much of it is read-back). Time a run without \
             the profile.\n\n| trace | replays | host ms | reading stamps back ms | a replay, least \
             to most ms |\n|---|--:|--:|--:|--:|",
            read / 1e3,
            host / 1e3,
            100.0 * read / host.max(f64::MIN_POSITIVE)
        );
        for (id, n, host, read, least, most) in rows {
            let _ = writeln!(
                out,
                "| {} | {n} | {:.1} | {:.1} | {:.1} to {:.1} |",
                name(id),
                host / 1e3,
                read / 1e3,
                least / 1e3,
                most / 1e3
            );
        }
        out.push('\n');
    }

    /// A trace's wall time on the card against its covered spans (`covered`, cycles), and the ops
    /// no replay stamped: what tells the card's time from the host's ([`ReplayRecord`]).
    fn wall_lines(&self, out: &mut String, t: &TraceSamples, covered: u64) {
        let r = &t.replay_records;
        let med = |f: &dyn Fn(&ReplayRecord) -> Option<u64>| {
            let v: Vec<u64> = r.iter().filter_map(f).collect();
            (!v.is_empty()).then(|| median(v))
        };
        if let Some(wall) = med(&|r| r.wall) {
            let max = med(&|r| r.wall_max.map(|(_, w)| w)).unwrap_or(0);
            let lead = med(&|r| r.lead).unwrap_or(0);
            let host: Vec<u64> = r.iter().map(|r| (r.host_us * 1e3) as u64).collect();
            let drain: Vec<u64> = r.iter().map(|r| (r.drain_us * 1e3) as u64).collect();
            let _ = writeln!(
                out,
                "On the card, a replay (median of {} with unit 0's stamps): **{:.1} us** on unit 0, \
                 {:.1} us on its longest unit, after {:.1} us of lists queued before it (catch-up, \
                 programs put back); the covered ops' spans {:.1} us, so **{:.1} us** is in no \
                 covered span (ops never stamped, and between spans). Host, profiled: {:.1} us from \
                 queueing to attribution, {:.1} us of it reading the stamps back. Programs put back \
                 a replay (mean): {:.0} bytes by the B movers, {:.0} by the host.\n",
                r.iter().filter(|r| r.wall.is_some()).count(),
                self.us(wall),
                self.us(max),
                self.us(lead),
                self.us(covered),
                self.us(wall.saturating_sub(covered)),
                median(host) as f64 / 1e3,
                median(drain) as f64 / 1e3,
                r.iter().map(|r| r.restore_mover_bytes).sum::<u64>() as f64
                    / r.len().max(1) as f64,
                r.iter().map(|r| r.restore_host_bytes).sum::<u64>() as f64 / r.len().max(1) as f64,
            );
        }
        let never: Vec<usize> = (0..t.ops.len())
            .filter(|&i| t.samples[i].is_empty())
            .collect();
        if !never.is_empty() && t.segmented {
            let _ = writeln!(
                out,
                "Ops no replay stamped ({}): {}.\n",
                never.len(),
                never
                    .iter()
                    .take(40)
                    .map(|&i| {
                        let o = &t.ops[i];
                        let units: Vec<String> = r
                            .iter()
                            .filter(|r| {
                                !r.overflowed.is_empty()
                                    && (r.lo as usize..r.hi as usize).contains(&i)
                            })
                            .flat_map(|r| r.overflowed.iter().map(|u| u.to_string()))
                            .collect();
                        format!(
                            "{i} `{}` ({}, {} stamps est.{})",
                            o.label,
                            o.what,
                            t.stamps.get(i).copied().unwrap_or(0),
                            if units.is_empty() {
                                String::new()
                            } else {
                                format!(", overflowed on unit {}", units.join("/"))
                            }
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("; ")
            );
        }
    }

    /// Every replay of every trace, one line each, tab-separated ([`ReplayRecord`]): its window,
    /// the units that overflowed, its wall time on the card and the spans it attributed, the
    /// programs put back before it, and the host's time around it (microseconds).
    pub fn replays_tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from(
            "source\treplay\tlo\thi\testimated\toverflowed\twall_us\twall_max_us\twall_max_unit\tlead_us\tops\tspans_us\trestore_mover_bytes\trestore_host_bytes\thost_us\tdrain_us\treloads\treload_units\ttrace_ops",
        );
        for p in replays::Phase::ALL {
            let _ = write!(out, "\thost_{}_us", p.name());
        }
        out.push_str("\tunits_kept\tunits_moved\tunits_walked\n");
        let opt = |c: Option<u64>| c.map_or(String::new(), |c| format!("{:.3}", self.us(c)));
        for (&id, t) in &self.traces {
            let source = name(id);
            for (n, r) in t.replay_records.iter().enumerate() {
                let _ = write!(
                    out,
                    "{source}\t{n}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{}\t{}\t{:.1}\t{:.1}\t{}\t{}\t{}",
                    r.lo,
                    r.hi,
                    r.estimated,
                    r.overflowed
                        .iter()
                        .map(u16::to_string)
                        .collect::<Vec<_>>()
                        .join(","),
                    opt(r.wall),
                    opt(r.wall_max.map(|(_, w)| w)),
                    r.wall_max.map_or(String::new(), |(u, _)| u.to_string()),
                    opt(r.lead),
                    r.ops,
                    self.us(r.spans),
                    r.restore_mover_bytes,
                    r.restore_host_bytes,
                    r.host_us,
                    r.drain_us,
                    r.reloads,
                    r.reload_units,
                    t.ops.len(),
                );
                for us in r.phases {
                    let _ = write!(out, "\t{us:.1}");
                }
                let [kept, moved, walked] = r.unit_records;
                let _ = writeln!(out, "\t{kept}\t{moved}\t{walked}");
            }
        }
        out
    }

    /// A trace's median wall time on the card a replay, unit 0's (microseconds), if any replay kept
    /// unit 0's stamps.
    pub fn replay_wall_us(&self, trace: u64) -> Option<f64> {
        let v: Vec<u64> = self
            .traces
            .get(&trace)?
            .replay_records
            .iter()
            .filter_map(|r| r.wall)
            .collect();
        (!v.is_empty()).then(|| self.us(median(v)))
    }

    /// The traces whose covered spans are under [`COVERED_SHARE`] of their replay's time on the
    /// card: what such a trace's tables leave out is larger than what they explain. A trace whose
    /// replays were never timed whole has no share, and is not named.
    pub fn thin_coverage(&self) -> Vec<ThinCoverage> {
        let of = |(&trace, t): (&u64, &TraceSamples)| {
            let walls: Vec<u64> = t.replay_records.iter().filter_map(|r| r.wall).collect();
            if walls.is_empty() || !t.segmented {
                return None;
            }
            let spans = t.covered_spans();
            let share = spans as f64 / median(walls).max(1) as f64;
            (share < COVERED_SHARE).then(|| ThinCoverage {
                trace,
                share,
                covered: t.covered() + t.whole_medians().iter().flatten().count(),
                ops: t.ops.len(),
                replays: t.replays as usize,
                needed: windows(&t.stamps, t.from),
            })
        };
        self.traces.iter().filter_map(of).collect()
    }

    /// The report as markdown: eager ops by label, then each trace by label and its costliest ops.
    /// `name` names a trace by its session id.
    pub fn summary(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "# Device profile\n\nTile clock {:.1} ticks/us. Times are on the card, from the data \
             movers' timestamps on unit 0 (`tt_kernels::profile_mode`).\n",
            self.ticks_per_us
        );
        self.readback_lines(&mut out, name);
        if !self.eager.is_empty() {
            let total: u64 = self.eager.iter().map(|s| s.time.span).sum();
            let _ = writeln!(
                out,
                "## Eager ops\n\n{} ops, {:.1} ms on the card, each timed alone.\n",
                self.eager.len(),
                self.us(total) / 1e3
            );
            self.breakdown_table(
                &mut out,
                self.eager
                    .iter()
                    .map(|s| (s.label, breakdown::Breakdown::of(&s.time), 1)),
            );
            out.push('\n');
        }
        if !self.eager_overflowed.is_empty() {
            let _ = writeln!(
                out,
                "Eager ops whose stamps outran a unit's buffer, not attributed: {}.\n",
                self.eager_overflowed
                    .iter()
                    .map(|(l, n)| format!("`{l}` x{n}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        let thin = self.thin_coverage();
        for (&id, t) in &self.traces {
            let medians = t.medians();
            let sum = t.covered_spans();
            let _ = writeln!(out, "## Trace {}\n", name(id));
            self.coverage_lines(&mut out, t, sum);
            let _ = writeln!(
                out,
                "{} ops, {} replays ({} overflowed, {} of them timed on unit 0 \
                 alone), {} ops covered; {:.1} us a replay (the covered ops' median spans, \
                 summed).\n",
                t.ops.len(),
                t.replays,
                t.overflowed,
                t.spans_only,
                t.covered(),
                self.us(sum)
            );
            let _ = writeln!(
                out,
                "Windows sized from at most {} stamps for the whole trace on its busiest unit \
                 (largest op {}), {WINDOW_EVENTS} a window. Units' replays whose barriers did not \
                 line up: {}.\n",
                t.stamps.iter().sum::<u32>(),
                t.stamps.iter().max().copied().unwrap_or(0),
                t.unit_mismatches,
            );
            if let Some(thin) = thin.iter().find(|c| c.trace == id) {
                let _ = writeln!(out, "**Warning: {thin}**\n");
            }
            self.traffic_line(&mut out, t);
            self.reads_line(&mut out, t);
            self.wall_lines(&mut out, t, sum);
            self.layers_table(&mut out, t);
            let parts = t.breakdowns();
            self.breakdown_table(
                &mut out,
                t.ops
                    .iter()
                    .zip(&parts)
                    .zip(&t.samples)
                    .filter_map(|((o, b), s)| Some((o.label, (*b)?, s.len()))),
            );
            self.left_out_line(
                &mut out,
                t,
                "the table above and the parts and kernel tables below",
            );
            self.pieces_table(&mut out, t);
            self.plans_table(&mut out, t);
            self.units_table(&mut out, t, self.replay_wall_us(id));
            self.reloads_table(&mut out, t, name);
            self.phases_table(&mut out, t);
            self.entries_table(&mut out, t);
            self.traffic_table(&mut out, t);
            self.pairs_table(&mut out, t);
            self.limits_table(&mut out, t);
            self.mover_table(&mut out, t);
            self.channels_table(&mut out, t);
            self.hot_table(&mut out, t);
            self.copies_table(&mut out, t);
            self.rereads_table(&mut out, t);
            self.hidden_table(&mut out, t);
            self.sizes_table(&mut out, t);
            let spans: Vec<Option<u64>> =
                medians.iter().map(|m| m.as_ref().map(|m| m.span)).collect();
            section_tables(&mut out, &t.ops, &spans, |c| self.us(c));
            self.bytes_tables(&mut out, t, &medians);
            self.floor_table(&mut out, t, &medians);
            self.reads_table(&mut out, t, &medians);
            self.tails_table(&mut out, t, &medians);
            self.skew_table(&mut out, t);
            self.products_table(&mut out, t, &medians);
            self.push_table(&mut out, t);
            self.left_out_line(
                &mut out,
                t,
                "the math role's table above (push, push-bound, drain)",
            );
            self.pipeline_table(&mut out, t);
            self.counter_table(&mut out, t);
            let mut top: Vec<(usize, &OpTime)> = medians
                .iter()
                .enumerate()
                .filter_map(|(i, m)| m.as_ref().map(|m| (i, m)))
                .collect();
            top.sort_by_key(|(_, m)| std::cmp::Reverse(m.span));
            let _ = writeln!(
                out,
                "\nCostliest ops:\n\n| op | label | what | units | us | barrier | kernels | control | fetch | writer | prefetch | not stamped |\n|--:|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"
            );
            for (i, m) in top.into_iter().take(25) {
                let o = &t.ops[i];
                let _ = writeln!(
                    out,
                    "| {i} | {} | {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |",
                    o.label,
                    o.what,
                    o.units,
                    self.us(m.span),
                    self.us(m.barrier),
                    self.us(m.kernels),
                    self.us(m.control),
                    self.us(m.fetch),
                    self.us(m.writer),
                    self.us(m.prefetch),
                    self.us(m.data)
                );
            }
            out.push('\n');
        }
        out.push_str(&self.waits_summary(name));
        if let Some(release) = self.release_summary(name) {
            out.push_str(&release);
        }
        out
    }

    /// Every op, one line each, tab-separated: eager ops in order, then each trace's ops by index
    /// (medians over their samples). Microseconds.
    pub fn tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from(
            "source\tindex\tlabel\twhat\tunits\tsamples\tspan_us\tbarrier_us\tkernels_us\tcontrol_us\tdata_us\tother_us\tread_bytes\twrite_bytes\treads\twrites\ta_bytes\tb_bytes\tgbps\tfetch_us\twriter_us\tahead_bytes\tprefetch_us\tpush_us\tdrain_us\tpush_words\tcard_read_bytes\tcard_read_gbps\tpoke_us\tlaunch_us\tcb_us\tpair_start_us\tpatch_us\tread_ahead_us\tcredit_us",
        );
        for p in breakdown::Part::ALL {
            let _ = write!(out, "\tpart_{}_us", p.name());
        }
        out.push_str("\tflops\tflop_phases");
        for l in limits::Limit::ALL {
            let _ = write!(out, "\tlimit_{}_us", l.name());
        }
        out.push_str("\tbest_us\tbest_limit\tdistinct_read_bytes\tdistinct_write_bytes");
        for s in READ_SIZES {
            let _ = write!(out, "\treads_to_{s}");
        }
        out.push_str("\tl1_reads\tpeer_reads\tpeer_bytes\tprogram_reads\tprogram_bytes");
        out.push_str("\tentries\tentries_busiest\tentries_median\tentries_mean");
        out.push_str(
            "\teffective_units\tidle_pct\tother_card_pct\tunused_pct\tuneven_pct\tslowest_had",
        );
        for c in entries::Core::ALL {
            let c = c.name();
            let _ = write!(
                out,
                "\t{c}_entries_busiest\t{c}_entries_mean\t{c}_run_busiest\t{c}_run_mean"
            );
            for k in entries::Kind::ALL {
                let _ = write!(out, "\t{c}_{}_busiest", k.name());
            }
        }
        out.push_str(
            "\tread_addresses\thottest_reads\thottest_bytes\thottest_channel\tread_back_bytes",
        );
        for c in 0..CHANNELS {
            let _ = write!(out, "\tch{c}_reads");
        }
        out.push_str("\tlaunches\tbatches\ttile_products\tslowest_unit\tslowest_work_us");
        out.push_str("\tslowest_best_us\tslowest_best_limit\tslowest_pieces\tslowest_products");
        out.push_str("\tproducts_modelled_us\tproducts");
        out.push_str("\thidden_reads\thidden_read_bytes\thidden_writes\thidden_write_bytes");
        out.push_str("\tmover_us\tread_before_bytes\tread_earlier_bytes\tread_itself_bytes");
        out.push_str(
            "\tread_carried_bytes\tread_constant_bytes\tread_again_bytes\twritten_unread_bytes",
        );
        out.push_str("\tdropped_stamps\tdropped_us\ttimed");
        out.push('\n');
        // The math role's totals: an eager op's on its longest unit, a trace op's on its slowest.
        let mut row = |source: &str,
                       i: usize,
                       o: &OpInfo,
                       parts: &breakdown::Breakdown,
                       n: usize,
                       t: &OpTime,
                       (push, drain, words): (u64, u64, u64),
                       issued: Option<u64>,
                       used: Option<&units::Use>,
                       whole: bool| {
            let b = &o.bytes;
            let (issued, issued_gbps) = match issued {
                Some(i) => (i.to_string(), format!("{:.1}", gbps(i, self.us(t.span)))),
                None => (String::new(), String::new()),
            };
            let _ = write!(
                out,
                "{source}\t{i}\t{}\t{}\t{}\t{n}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{:.3}\t{:.3}\t{}\t{:.3}\t{:.3}\t{:.3}\t{}\t{issued}\t{issued_gbps}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}",
                o.label,
                o.what,
                o.units,
                self.us(t.span),
                self.us(t.barrier),
                self.us(t.kernels),
                self.us(t.control),
                self.us(t.data),
                self.us(t.other),
                b.read,
                b.write,
                b.reads,
                b.writes,
                b.a,
                b.b,
                gbps(b.read + b.write - b.ahead, self.us(t.span)),
                self.us(t.fetch),
                self.us(t.writer),
                b.ahead,
                self.us(t.prefetch),
                self.us(push),
                self.us(drain),
                words_pushed(push, words),
                self.us(t.poke),
                self.us(t.launch),
                self.us(t.cb),
                self.us(t.pair_start),
                self.us(t.patch),
                self.us(t.read_ahead),
                self.us(t.credit),
            );
            for p in parts.parts {
                let _ = write!(out, "\t{:.3}", self.us(p));
            }
            let _ = write!(out, "\t{}\t{}", o.flops, o.flop_phases);
            let l = limits::Limits::of(o, self.ticks_per_us);
            for us in l.us {
                let _ = write!(out, "\t{us:.3}");
            }
            let (limit, best) = l.best().map_or(("", 0.0), |(l, us)| (l.name(), us));
            let _ = write!(
                out,
                "\t{best:.3}\t{limit}\t{}\t{}",
                o.distinct_read, o.distinct_write
            );
            for n in b.sizes {
                let _ = write!(out, "\t{n}");
            }
            let _ = write!(
                out,
                "\t{}\t{}\t{}\t{}\t{}",
                b.l1_reads, b.peer_reads, b.peer_bytes, b.program_reads, b.program_bytes
            );
            let e = &o.load;
            let _ = write!(
                out,
                "\t{}\t{}\t{}\t{:.1}",
                e.all.total,
                e.all.max,
                e.all.median,
                e.mean(&e.all)
            );
            match used {
                Some(u) => {
                    let there = (u.span as f64 * f64::from(u.units)).max(1.0);
                    let _ = write!(out, "\t{:.2}", u.effective);
                    for x in [u.idle, u.other_card, u.unused, u.uneven] {
                        let _ = write!(out, "\t{:.2}", 100.0 * x / there);
                    }
                    let _ = write!(out, "\t{}", u.cause.name());
                }
                None => out.push_str("\t\t\t\t\t\t"),
            }
            for c in entries::Core::ALL {
                let (held, run) = (&e.core[c as usize], &e.steps[c as usize]);
                let _ = write!(
                    out,
                    "\t{}\t{:.1}\t{}\t{:.1}",
                    held.max,
                    e.mean(held),
                    run.max,
                    e.mean(run)
                );
                for n in e.kinds_busiest[c as usize] {
                    let _ = write!(out, "\t{n}");
                }
            }
            let r = &o.reuse;
            let _ = write!(
                out,
                "\t{}\t{}\t{}\t{}\t{}",
                r.addresses, r.hottest, r.hottest_bytes, r.hottest_channel, r.read_back
            );
            for n in b.channel_reads {
                let _ = write!(out, "\t{n}");
            }
            let _ = write!(out, "\t{}\t{}\t{}", b.launches, b.batches, b.products);
            match used.map(|u| (u, units::Slowest::of(o, u, self.ticks_per_us))) {
                Some((u, s)) => {
                    let (limit, best) = s.best();
                    let _ = write!(
                        out,
                        "\t{}\t{:.3}\t{best:.3}\t{}\t{}\t{}",
                        u.slowest,
                        self.us(u.slowest_work),
                        limit.name(),
                        s.pieces,
                        s.products
                    );
                }
                None => out.push_str("\t\t\t\t\t\t"),
            }
            let modelled = products::modelled_us(o).map_or(String::new(), |us| format!("{us:.3}"));
            let _ = write!(out, "\t{modelled}\t{}", products::names(o));
            let h = &b.hidden;
            let _ = write!(out, "\t{}\t{}\t{}\t{}", h.reads, h.read, h.writes, h.write);
            let _ = write!(out, "\t{:.3}", self.us(mover::cycles(&mover::busiest(o))));
            {
                use traffic::Source as S;
                for s in [S::Before, S::Earlier, S::Itself, S::Carried, S::Constant] {
                    let _ = write!(out, "\t{}", o.traffic.read[s as usize].iter().sum::<u64>());
                }
                let again: u64 = o.traffic.read.iter().map(|r| r[1]).sum();
                let _ = write!(out, "\t{again}\t{}", o.traffic.unread);
            }
            // Stamps the attribution dropped (`OpTime::unmatched`): the time between a repeated
            // begin and its first, or of an end with nothing open, is in no part, so it is in the
            // remainder.
            let _ = write!(out, "\t{}\t{:.3}", t.unmatched, self.us(t.dropped));
            // `whole`: timed by its barriers alone (`TraceSamples::whole`), its span and nothing of
            // its parts; `parts` otherwise.
            out.push_str(if whole { "\twhole\n" } else { "\tparts\n" });
        };
        for (i, s) in self.eager.iter().enumerate() {
            let totals = (s.time.push, s.time.drain, s.time.words);
            row(
                "eager",
                i,
                &OpInfo {
                    label: s.label,
                    what: s.what,
                    ..OpInfo::default()
                },
                &breakdown::Breakdown::of(&s.time),
                1,
                &s.time,
                totals,
                None,
                None,
                false,
            );
        }
        for (&id, t) in &self.traces {
            let source = name(id);
            let units = t.unit_medians();
            let reads = t.read_medians();
            let parts = t.breakdowns();
            let uses = t.uses();
            let whole = t.whole_medians();
            for (i, (o, m)) in t.ops.iter().zip(t.medians()).enumerate() {
                if let Some(span) = whole[i] {
                    let time = OpTime {
                        span,
                        ..OpTime::default()
                    };
                    let n = t.whole[i].len();
                    let parts = breakdown::Breakdown::default();
                    row(&source, i, o, &parts, n, &time, (0, 0, 0), None, None, true);
                }
                if let (Some(m), Some(parts)) = (m, &parts[i]) {
                    let totals = units[i]
                        .iter()
                        .max_by_key(|u| (u.work, u.unit))
                        .map_or((m.push, m.drain, m.words), |u| (u.push, u.drain, u.words));
                    row(
                        &source,
                        i,
                        o,
                        parts,
                        t.samples[i].len(),
                        &m,
                        totals,
                        reads[i].map(|r| r.iter().sum()),
                        uses[i].as_ref(),
                        false,
                    );
                }
            }
        }
        out
    }

    /// A Perfetto/Chrome trace: eager ops one after another on one track, and each trace's ops one
    /// after another at their median spans on a track of its own, each span named by its label,
    /// with the card's GDDR read rate as a counter beside them ([`TraceSamples::reads`]).
    pub fn chrome_trace(&self, name: &dyn Fn(u64) -> String) -> String {
        type Op<'a> = (&'a str, &'a str, &'a OpTime, Option<[u64; READ_BINS]>);
        let mut events = Vec::new();
        let mut track = |pid: usize, title: &str, ops: Vec<Op>| {
            events.push(format!(
                "{{\"ph\":\"M\",\"pid\":{pid},\"name\":\"process_name\",\"args\":{{\"name\":{title:?}}}}}"
            ));
            let mut at = 0.0;
            for (label, what, t, reads) in ops {
                let dur = self.us(t.span);
                for (i, &b) in reads.iter().flatten().enumerate() {
                    let part = dur / READ_BINS as f64;
                    events.push(format!(
                        "{{\"ph\":\"C\",\"pid\":{pid},\"name\":\"GDDR reads\",\"ts\":{:.3},\"args\":{{\"GB/s\":{:.1}}}}}",
                        at + i as f64 * part,
                        gbps(b, part)
                    ));
                }
                events.push(format!(
                    "{{\"ph\":\"X\",\"pid\":{pid},\"tid\":0,\"name\":{label:?},\"ts\":{at:.3},\"dur\":{dur:.3},\"args\":{{\"what\":{what:?},\"barrier_us\":{:.3},\"kernels_us\":{:.3},\"control_us\":{:.3},\"fetch_us\":{:.3},\"writer_us\":{:.3},\"prefetch_us\":{:.3},\"data_us\":{:.3}}}}}",
                    self.us(t.barrier),
                    self.us(t.kernels),
                    self.us(t.control),
                    self.us(t.fetch),
                    self.us(t.writer),
                    self.us(t.prefetch),
                    self.us(t.data)
                ));
                at += dur;
            }
        };
        track(
            0,
            "eager ops",
            self.eager
                .iter()
                .map(|s| (s.label, s.what, &s.time, None))
                .collect(),
        );
        for (k, (&id, t)) in self.traces.iter().enumerate() {
            let medians = t.medians();
            let reads = t.read_medians();
            let ops = t
                .ops
                .iter()
                .zip(&medians)
                .zip(reads)
                .filter_map(|((o, m), r)| m.as_ref().map(|m| (o.label, o.what, m, r)))
                .collect();
            track(k + 1, &format!("trace {}", name(id)), ops);
        }
        format!(
            "{{\"displayTimeUnit\":\"ns\",\"traceEvents\":[{}]}}",
            events.join(",")
        )
    }
}

/// The profile's tables by the model code's sections (`OpInfo::section`): each section's ops, the
/// covered ones' median spans (`spans`, cycles, `None` where an op was never timed), entries and
/// GDDR bytes, then the call sites (section and label) costliest by time and by entries. Nothing
/// where no op names a section.
fn section_tables(
    out: &mut String,
    ops: &[OpInfo],
    spans: &[Option<u64>],
    us: impl Fn(u64) -> f64,
) {
    if ops.iter().all(|o| o.section.is_empty()) {
        return;
    }
    #[derive(Default)]
    struct Row {
        ops: u64,
        covered: u64,
        span: u64,
        entries: u64,
        read: u64,
        write: u64,
        crossed: u64,
    }
    let name = |s: &'static str| if s.is_empty() { "(no section)" } else { s };
    let mut sections: BTreeMap<&str, Row> = BTreeMap::new();
    let mut sites: BTreeMap<(&str, &str), Row> = BTreeMap::new();
    for (o, m) in ops.iter().zip(spans) {
        for r in [
            sections.entry(name(o.section)).or_default(),
            sites.entry((name(o.section), o.label)).or_default(),
        ] {
            r.ops += 1;
            r.entries += o.entries;
            r.read += o.bytes.read;
            r.write += o.bytes.write;
            r.crossed += u64::from(o.sections_crossed);
            if let Some(m) = m {
                r.covered += 1;
                r.span += m;
            }
        }
    }
    let span: u64 = sections.values().map(|r| r.span).sum::<u64>().max(1);
    let entries: u64 = sections.values().map(|r| r.entries).sum::<u64>().max(1);
    let crossed: u64 = sections.values().map(|r| r.crossed).sum();
    let _ = writeln!(
        out,
        "\nBy the model's sections (`burn_tt::profile::section`; time over covered ops, the rest \
         over all; {crossed} ops merged across a section boundary, charged to the first):\n\n\
         | section | ops | covered | us | % of us | entries | % of entries | GDDR read MB | GDDR \
         write MB | crossed |\n|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"
    );
    let mut rows: Vec<_> = sections.iter().collect();
    rows.sort_by_key(|(_, r)| std::cmp::Reverse((r.span, r.entries)));
    for (section, r) in rows {
        let _ = writeln!(
            out,
            "| {section} | {} | {} | {:.1} | {:.1} | {} | {:.1} | {:.1} | {:.1} | {} |",
            r.ops,
            r.covered,
            us(r.span),
            100.0 * r.span as f64 / span as f64,
            r.entries,
            100.0 * r.entries as f64 / entries as f64,
            r.read as f64 / 1e6,
            r.write as f64 / 1e6,
            r.crossed,
        );
    }
    let mut sites: Vec<_> = sites.into_iter().collect();
    for by_entries in [false, true] {
        sites.sort_by_key(|(_, r)| std::cmp::Reverse(if by_entries { r.entries } else { r.span }));
        let _ = writeln!(
            out,
            "\nCall sites by {}:\n\n| section | label | ops | us | entries | GDDR read MB | GDDR \
             write MB |\n|---|---|--:|--:|--:|--:|--:|",
            if by_entries { "entries" } else { "time" }
        );
        for ((section, label), r) in sites.iter().take(20) {
            let _ = writeln!(
                out,
                "| {section} | {} | {} | {:.1} | {} | {:.1} | {:.1} |",
                if label.is_empty() {
                    "(unlabelled)"
                } else {
                    label
                },
                r.ops,
                us(r.span),
                r.entries,
                r.read as f64 / 1e6,
                r.write as f64 / 1e6,
            );
        }
    }
}

/// The host's time reading stamps back ([`readback_took`]), nanoseconds, every session's.
static READBACK_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A session's reading of a unit's stamps back took `d`.
pub(crate) fn note_readback(d: std::time::Duration) {
    let ns = u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
    READBACK_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
}

/// The host's time reading profile stamps back, every session of the process, since it began: zero
/// without the profile mode. Part of every wall timed in a profiled run, and varying from replay to
/// replay with the window each stamped: a profiled prefill's time less it is still not its time
/// unprofiled, but the difference tells how far a profiled wall is from a timing.
pub fn readback_took() -> std::time::Duration {
    std::time::Duration::from_nanos(READBACK_NS.load(std::sync::atomic::Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tt_isa::dm::record;

    /// A product's `B` reads land by channel and NoC #0 endpoint as its tensor and the mover's
    /// port rotation place them: a `[4, 16]`-tile weight over eight channels puts its column `j`
    /// on channel `j % 8`, two columns a channel, each read on the port its rotation names, or
    /// CMFW's where that is NoC #1's (the rule written out here, not `port_for`).
    /// What an op reads back is counted once a read, however often the place was written.
    #[test]
    fn an_address_written_twice_is_read_back_once() {
        let mut t = Touched {
            read: vec![(100, 164)],
            write: vec![(100, 164), (64, 132), (100, 164), (0, 500)],
            ..Touched::default()
        };
        assert_eq!(t.reuse().read_back, 64);
    }

    #[test]
    fn a_gathers_reads_are_counted_by_channel_and_endpoint() {
        let (kt, ct) = (4u32, 16u32);
        let b = record::TensorRef {
            n: 8,
            channels: [0, 1, 2, 3, 4, 5, 6, 7],
            base: [0x10_0000; 8],
            first: 0,
            ct,
            col_tiles: 0,
            slot: 0,
        };
        let [a0, a1] = record::TensorRef::default().encode();
        let [b0, b1] = b.encode();
        let head = [
            record::GATHER,
            record::GATHER_A_RESIDENT | kt << 8,
            0x2_0000,
            0x6_0000,
            0,
            1,
            0,
            ct,
        ];
        let mut got = OpBytes::default();
        got.count(&[head, a0, a1, b0, b1]);
        let tile = tt_isa::dm::TILE_SLOT;
        let mut want = [[0u64; PORTS]; CHANNELS];
        for kk in 0..kt as usize {
            for j in 0..ct as usize {
                let ch = j % 8;
                let (noc1, cmfw) = (
                    if ch < 4 { 1 } else { 0 },
                    if (1..=3).contains(&ch) { 0 } else { 2 },
                );
                let port = match (kk + j) % 3 {
                    p if p == noc1 => cmfw,
                    p => p,
                };
                want[ch][port] += tile;
            }
        }
        assert_eq!(got.endpoint, want);
        for (c, ports) in got.endpoint.iter().enumerate() {
            assert_eq!(
                ports.iter().sum::<u64>(),
                2 * kt as u64 * tile,
                "channel {c}"
            );
            assert_eq!(
                ports[if c < 4 { 1 } else { 0 }],
                0,
                "NoC #1's endpoint, channel {c}"
            );
        }
        assert_eq!(got.read, got.endpoint.iter().flatten().sum::<u64>());
        // Read ahead, the same bytes are the op's own and none in its span.
        let mut op = OpBytes::default();
        op.add(&got);
        op.ahead_endpoint = got.endpoint;
        assert_eq!(op.span_endpoint(), [[0; PORTS]; CHANNELS]);
    }

    pub(super) fn e(event: u32, detail: u32, cycles: u64) -> TraceEvent {
        TraceEvent {
            token: ev::token_with(ev::MOVER, event, detail),
            cycles,
        }
    }

    pub(super) fn entry(op: u32, t0: u64, t1: u64) -> [TraceEvent; 2] {
        [e(ev::ENTRY_BEGIN, op, t0), e(ev::ENTRY_END, op, t1)]
    }

    /// Three ops of a replay, each a launch, a kernels' wait and a barrier, after a catch-up list.
    fn replay() -> Vec<TraceEvent> {
        let mut v = vec![e(ev::LIST_BEGIN, 1, 0)];
        v.extend(entry(op::BARRIER, 1, 3));
        v.push(e(ev::LIST_END, 1, 4));
        v.push(e(ev::LIST_BEGIN, 1, 100));
        let mut t = 100;
        for _ in 0..3 {
            v.extend(entry(op::LAUNCH, t + 2, t + 4));
            v.extend(entry(op::KERNEL_WAIT, t + 10, t + 40));
            v.extend(entry(op::BARRIER, t + 41, t + 50));
            t += 50;
        }
        v.push(e(ev::LIST_END, 1, t + 1));
        v
    }

    #[test]
    fn a_replay_splits_at_its_barriers_after_the_catch_up() {
        let ops = attribute_replay(&replay(), 0, Detail::Ops);
        assert_eq!(ops.len(), 3);
        for o in &ops {
            assert_eq!(o.span, 50);
            assert_eq!((o.control, o.kernels, o.barrier), (2, 30, 9));
            assert_eq!(o.data, 50 - 2 - 30 - 9, "the rest is data in Ops detail");
        }
    }

    /// Three ops under split barriers: each barrier entry is the arrival alone, and B makes the
    /// wait in the next op, after what of it ran under the barrier (a launch), stamped as
    /// `SPLIT_WAIT` when `stamped`. The last op's wait comes at the list's end.
    fn split_replay(stamped: bool) -> Vec<TraceEvent> {
        let wait = tt_isa::dm::SPLIT_WAIT;
        let mut v = vec![e(ev::LIST_BEGIN, 1, 100)];
        v.extend(entry(op::LAUNCH, 102, 104));
        v.extend(entry(op::KERNEL_WAIT, 110, 140));
        v.extend(entry(op::BARRIER, 141, 145));
        v.extend(entry(op::LAUNCH, 147, 149));
        if stamped {
            v.extend(entry(wait, 150, 170));
        }
        v.extend(entry(op::KERNEL_WAIT, 172, 200));
        v.extend(entry(op::BARRIER, 201, 205));
        if stamped {
            v.extend(entry(wait, 207, 215));
        }
        v.extend(entry(op::LAUNCH, 216, 218));
        v.extend(entry(op::KERNEL_WAIT, 220, 240));
        v.extend(entry(op::BARRIER, 241, 245));
        if stamped {
            v.extend(entry(wait, 246, 250));
        }
        v.push(e(ev::LIST_END, 1, 251));
        v
    }

    /// A split barrier's wait, made in the next op, is charged to the barrier it waits for: the
    /// op that arrived gets it, span and all, and the next op keeps only its own work, including
    /// what ran under the barrier. Nothing is left over as a remainder.
    #[test]
    fn a_split_barriers_deferred_wait_is_the_barriers() {
        use breakdown::{Breakdown, Part};
        let ops = attribute_replay(&split_replay(true), 0, Detail::Ops);
        let got: Vec<_> = ops
            .iter()
            .map(|o| (o.span, o.barrier, o.deferred))
            .collect();
        assert_eq!(
            got,
            [
                (45 + 20, 4 + 20, 0),
                (60 - 20 + 8, 4 + 8, 20),
                (40 - 8 + 4, 4 + 4, 8)
            ]
        );
        let data: Vec<_> = ops.iter().map(|o| o.data).collect();
        assert_eq!(data, [65 - 2 - 30 - 24, 48 - 2 - 28 - 12, 36 - 2 - 20 - 8]);
        assert_eq!(
            ops.iter().map(|o| o.span).sum::<u64>(),
            145 + 4,
            "the spans still add up"
        );
        let left: Vec<_> = ops
            .iter()
            .map(|o| Breakdown::of(o).part(Part::Unexplained))
            .collect();
        assert_eq!(left, [65 - 2 - 30 - 24, 48 - 2 - 28 - 12, 36 - 2 - 20 - 8]);
        // What ran under the barrier before the wait (op 1's launch), hidden behind it, and each
        // op's own work, which a unit's sums row holds: from the barrier before to its own, less
        // the wait for the barrier before (100..141, 145..201 less 150..170, 205..241 less
        // 207..215).
        let under: Vec<_> = ops.iter().map(|o| o.under).collect();
        assert_eq!(under, [0, 150 - 145, 207 - 205]);
        let rows: Vec<_> = ops.iter().map(|o| o.span - o.barrier).collect();
        assert_eq!(rows, [141 - 100, 201 - 145 - 20, 241 - 205 - 8]);
        // Negative control: unstamped, the wait is the next op's remainder, and every barrier
        // looks like an arrival alone; nothing is known to have run under a barrier.
        let ops = attribute_replay(&split_replay(false), 0, Detail::Ops);
        let got: Vec<_> = ops.iter().map(|o| (o.span, o.barrier, o.under)).collect();
        assert_eq!(got, [(45, 4, 0), (60, 4, 0), (40, 4, 0)]);
        assert_eq!(
            Breakdown::of(&ops[1]).part(Part::Unexplained),
            60 - 2 - 28 - 4
        );
    }

    /// A trace chunk's fetch releases a pending barrier before it reads: B's deferred wait is made
    /// inside the fetch. The wait is the barrier's, so the fetch keeps only its own time, and the
    /// part of it before the wait ran under the barrier.
    #[test]
    fn a_deferred_wait_made_inside_a_fetch_is_not_the_fetchs() {
        let fetch = tt_isa::dm::trace_mode::FETCH;
        let wait = tt_isa::dm::SPLIT_WAIT;
        let mut v = vec![e(ev::LIST_BEGIN, 1, 100)];
        v.extend(entry(op::KERNEL_WAIT, 110, 140));
        v.extend(entry(op::BARRIER, 141, 145));
        v.push(e(ev::ENTRY_BEGIN, fetch, 146));
        v.extend(entry(wait, 150, 170));
        v.push(e(ev::ENTRY_END, fetch, 180));
        v.extend(entry(op::KERNEL_WAIT, 182, 200));
        v.extend(entry(op::BARRIER, 201, 205));
        v.push(e(ev::LIST_END, 1, 206));
        let ops = attribute_replay(&v, 0, Detail::Ops);
        let op1 = ops[1];
        // The fetch, 146..180, less the wait inside it, 150..170.
        assert_eq!(op1.fetch, 34 - 20, "the wait is not counted twice");
        assert_eq!((op1.deferred, op1.under), (20, 5));
        // Its own work: 145..201 less the wait.
        assert_eq!(op1.span - op1.barrier, 201 - 145 - 20);
        // Its parts fit its span: no remainder below zero was clamped away.
        assert_eq!(op1.data, (205 - 145 - 20) - 4 - 14 - 18);
        // Negative control: the wait made after the fetch, as before a plain entry: the fetch is
        // all its own and nothing of it ran under the barrier.
        let mut w = vec![e(ev::LIST_BEGIN, 1, 100)];
        w.extend(entry(op::KERNEL_WAIT, 110, 140));
        w.extend(entry(op::BARRIER, 141, 145));
        w.extend(entry(wait, 150, 170));
        w.extend(entry(fetch, 171, 185));
        w.extend(entry(op::KERNEL_WAIT, 186, 200));
        w.extend(entry(op::BARRIER, 201, 205));
        w.push(e(ev::LIST_END, 1, 206));
        let op1 = attribute_replay(&w, 0, Detail::Ops)[1];
        assert_eq!((op1.fetch, op1.under), (14, 5));
    }

    /// On each unit, a split barrier's deferred wait is the barrier's wait, and its release phases
    /// stamped there are still its; the next op's work starts where the wait ended.
    #[test]
    fn a_units_deferred_wait_and_its_phases_stay_with_its_barrier() {
        use ev::release as p;
        let mut u = vec![e(ev::LIST_BEGIN, 1, 0)];
        u.push(e(ev::ENTRY_BEGIN, op::BARRIER, 50));
        u.extend([phase(p::ISSUE, 0, 51), phase(p::LANDED, 0, 55)]);
        u.push(e(ev::ENTRY_END, op::BARRIER, 56));
        u.extend(entry(op::LAUNCH, 58, 60));
        u.push(e(ev::ENTRY_BEGIN, tt_isa::dm::SPLIT_WAIT, 61));
        u.push(phase(p::SEEN, 3, 90));
        u.push(e(ev::ENTRY_END, tt_isa::dm::SPLIT_WAIT, 91));
        u.extend(entry(op::BARRIER, 150, 152));
        let seq = [
            UnitBarrier {
                arrival_of: Some(0),
                counts: 1,
            },
            UnitBarrier {
                arrival_of: Some(1),
                counts: 1,
            },
        ];
        let times = unit_times(&u, &seq, 0, 0, 0).unwrap();
        let (a, b) = (times[0].1, times[1].1);
        assert_eq!(
            (a.work, a.wait),
            (50, 6 + 30),
            "the arrival and the deferred wait"
        );
        assert_eq!(
            b.work,
            150 - 56 - 30,
            "from the barrier's end, less the wait"
        );
        assert_eq!(
            a.release,
            ReleasePhases {
                issue: Some(1),
                landed: Some(5),
                seen: Some((40, 3)),
                entry: Some(6),
                deferred: Some((11, 41)),
                ..ReleasePhases::default()
            }
        );
    }

    /// Under split barriers a release's parts are what B waited of each phase, so they add up to
    /// the wait; what B ran of the next op meanwhile is `overlapped`, and the flight is still the
    /// phases' as stamped.
    #[test]
    fn a_split_releases_parts_are_what_b_waited() {
        // The last unit: at the barrier 0..6, the next op's entries 6..11, waiting 11..41; its
        // sight of the release at 40.
        let last = UnitTime {
            unit: 1,
            wait: 6 + 30,
            release: ReleasePhases {
                issue: Some(1),
                landed: Some(5),
                seen: Some((40, 3)),
                entry: Some(6),
                deferred: Some((11, 41)),
                ..ReleasePhases::default()
            },
            ..UnitTime::default()
        };
        let coord = UnitTime {
            unit: 0,
            wait: 100,
            release: ReleasePhases {
                detect: Some((20, 2)),
                acks: Some(22),
                released: Some(25),
                ..ReleasePhases::default()
            },
            ..UnitTime::default()
        };
        let r = ReleaseSample::of(&[coord, last]).unwrap();
        assert!(!r.coordinator_last);
        assert_eq!((r.drain, r.arrival, r.sight, r.tail), (1, 4, 6 - 5 + 29, 1));
        assert_eq!(r.drain + r.arrival + r.sight + r.tail, r.wait, "{r:?}");
        assert_eq!(
            r.overlapped,
            11 - 6,
            "the next op's entries before the sight"
        );
        assert_eq!(
            r.drain + r.arrival + r.sight + r.overlapped,
            40,
            "waited and hidden are the phases as stamped"
        );
        assert_eq!(r.flight(), 35 + 4 / 2 - 2 - 3 - 2 / 2 - 3 / 2);
        // Negative control: the entry alone (no deferred wait), as without split barriers.
        let whole = ReleasePhases {
            entry: None,
            deferred: None,
            ..last.release
        };
        let r = ReleaseSample::of(&[
            coord,
            UnitTime {
                wait: 41,
                release: whole,
                ..last
            },
        ])
        .unwrap();
        assert_eq!((r.sight, r.tail, r.overlapped), (35, 1, 0));
    }

    /// The per-op floor: each control phase B stamps lands in its own class, a pseudo-entry told
    /// from another of the same op by its argument (`FETCH`, `PATCH` and `READ_AHEAD` are all
    /// `CALL`; `PAIR_START` and `WRITER_WAIT` both `PAIR_CALL`), and the rest is data.
    #[test]
    fn each_control_phase_of_a_pair_lands_in_its_own_class() {
        use tt_isa::dm::{entry_detail, record, trace_mode as m};
        let cb = entry_detail(&[op::CB, 0, 1, 0, 0, 0, 0, 0]);
        let wait_credit = entry_detail(&[op::WAIT_CREDIT, 0, 0, 0, 0, 0, 0, 0]);
        let mut v = vec![e(ev::LIST_BEGIN, 1, 0)];
        let phases: [(u32, u64); 13] = [
            (m::FETCH, 3),
            (m::PATCH, 5),
            (m::READ_AHEAD, 7),
            (m::PAIR_START, 11),
            (record::POKE_RUN, 13),
            (op::POKE, 1),
            (op::LAUNCH, 17),
            (cb, 19),
            (wait_credit, 23),
            (op::KERNEL_WAIT, 29),
            (m::READ_AHEAD, 2),
            (m::WRITER_WAIT, 31),
            (op::BARRIER, 37),
        ];
        let mut t = 0;
        for (detail, d) in phases {
            t += 1;
            v.extend(entry(detail, t, t + d));
            t += d;
        }
        v.push(e(ev::LIST_END, 1, t + 1));
        let ops = attribute_replay(&v, 0, Detail::Pipeline);
        assert_eq!(ops.len(), 1);
        let o = ops[0];
        assert_eq!(
            (o.fetch, o.patch, o.read_ahead, o.pair_start, o.writer),
            (3, 5, 7 + 2, 11, 31)
        );
        assert_eq!((o.poke, o.launch, o.cb, o.credit), (13 + 1, 17, 19, 23));
        assert_eq!(o.control, o.poke + o.launch + o.cb);
        assert_eq!((o.kernels, o.barrier), (29, 37));
        let stamped: u64 = phases.iter().map(|&(_, d)| d).sum();
        assert_eq!(o.span, t);
        assert_eq!(
            o.data,
            t - stamped,
            "data is the gaps between stamped phases"
        );
    }

    #[test]
    fn a_repeated_or_lost_stamp_never_stretches_a_phase() {
        // The timestamper repeats a begin written back to back, and later loses one: the
        // repeat must not stay open for the next chunk's end to close (a patch longer than its
        // op, Qwen3.5-4B's profile `1795800039`).
        use tt_isa::dm::trace_mode as m;
        let v = vec![
            e(ev::LIST_BEGIN, 1, 0),
            e(ev::ENTRY_BEGIN, m::PATCH, 10),
            e(ev::ENTRY_BEGIN, m::PATCH, 12),
            e(ev::ENTRY_END, m::PATCH, 15),
            // The next chunk's patch: its begin lost.
            e(ev::ENTRY_END, m::PATCH, 25),
            e(ev::ENTRY_BEGIN, op::BARRIER, 30),
            e(ev::ENTRY_END, op::BARRIER, 31),
            e(ev::LIST_END, 1, 32),
        ];
        let ops = attribute_replay(&v, 0, Detail::Ops);
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].patch, 3, "the repeat's end only");
        assert_eq!(
            ops[0].unmatched, 2,
            "the repeat and the end without a begin"
        );
        assert_eq!(
            ops[0].dropped,
            (12 - 10) + (25 - 15),
            "the repeat's first begin on, and the lost begin's stretch since the stamp before"
        );
        assert!(ops[0].patch <= ops[0].span);
    }

    #[test]
    fn a_window_past_the_start_drops_its_partial_first_op() {
        // Stamping began inside op 1 (lo = 1): its barrier opens op 2's span.
        let v: Vec<TraceEvent> = replay().into_iter().skip(5 + 6).collect();
        let ops = attribute_replay(&v, 1, Detail::Ops);
        assert_eq!(ops.len(), 1, "{ops:?}");
        assert_eq!(ops[0].span, 50);
    }

    #[test]
    fn entries_are_split_by_kind_with_the_gaps_before_them() {
        let ops = attribute_entries(&replay(), 0);
        assert_eq!(ops.len(), 3, "the ops attribute_replay returns");
        for (k, o) in ops.iter().enumerate() {
            let launch = o[&op::LAUNCH];
            // The first op's launch follows the list's start by 2, a later one its barrier by 2.
            assert_eq!(
                (launch.count, launch.cycles, launch.gap),
                (1, 2, 2),
                "op {k}"
            );
            assert_eq!(
                o[&op::KERNEL_WAIT],
                EntryCost {
                    count: 1,
                    cycles: 30,
                    gap: 6
                }
            );
            assert_eq!(
                o[&op::BARRIER],
                EntryCost {
                    count: 1,
                    cycles: 9,
                    gap: 1
                }
            );
            let all: u64 = o.values().map(|c| c.cycles + c.gap).sum();
            assert_eq!(all, 50, "the op's span, entries and gaps");
        }
        let v: Vec<TraceEvent> = replay().into_iter().skip(5 + 6).collect();
        assert_eq!(
            attribute_entries(&v, 1).len(),
            1,
            "a partial first op is dropped"
        );
    }

    /// A unit that runs ops 0 and 3 of five: its arrivals at 0 and 3, a wait standing for 1 and 2
    /// before 3, and one standing for 4 at the trace's end.
    fn sat_out() -> Vec<UnitBarrier> {
        let arrive = |k| UnitBarrier {
            arrival_of: Some(k),
            counts: 1,
        };
        let wait = |n| UnitBarrier {
            arrival_of: None,
            counts: n,
        };
        vec![arrive(0), wait(2), arrive(3), wait(1)]
    }

    /// One op on a unit: a pair of two batches through a one-batch ring, its credits stamped as
    /// `CB` entries, and after its kernel the roles' tables as the host splices them from the log
    /// (`BATCH_TABLE` with `header`, a `BATCH_TIME` a clock read); then the unit's arrival at 430.
    /// A `CB` entry's two stamps, its stream and action in the detail (`dm::entry_detail`).
    fn cb(
        stream: tt_isa::dataflow::Stream,
        action: tt_isa::dataflow::Action,
        t0: u64,
        t1: u64,
    ) -> [TraceEvent; 2] {
        let w = [op::CB, stream.word(), action.word(), 2, 0, 0, 0, 0];
        let d = tt_isa::dm::entry_detail(&w);
        [e(ev::ENTRY_BEGIN, d, t0), e(ev::ENTRY_END, d, t1)]
    }

    /// A credit entry's two stamps (`WAIT_CREDIT` or `CREDIT`) on credit word `word`.
    fn credit_entry(o: u32, word: u32, t0: u64, t1: u64) -> [TraceEvent; 2] {
        let at = tt_isa::dm::credit_word(word);
        let w = if o == op::WAIT_CREDIT {
            [o, at, 1, 0, 0, 0, 0, 0]
        } else {
            [o, 1, 2, at, 1, 0, 0, 0]
        };
        let d = tt_isa::dm::entry_detail(&w);
        [e(ev::ENTRY_BEGIN, d, t0), e(ev::ENTRY_END, d, t1)]
    }

    fn pair_of_two(header: u32, times: &[u64]) -> Vec<TraceEvent> {
        use tt_isa::dataflow::{Action::*, Stream::*};
        let mut v = vec![e(ev::LIST_BEGIN, 1, 100)];
        v.extend(entry(op::LAUNCH, 101, 103));
        v.extend(cb(Input, Reserve, 104, 108));
        v.extend(cb(Input, Push, 140, 170));
        v.extend(cb(Input, Reserve, 172, 224));
        v.extend(cb(Input, Push, 260, 290));
        v.push(e(ev::ENTRY_BEGIN, op::KERNEL_WAIT, 291));
        v.push(e(ev::ROLES_DONE, 7, 410));
        v.push(e(ev::BATCH_TABLE, header, 416));
        v.extend(times.iter().map(|&t| e(ev::BATCH_TIME, 0, t)));
        v.push(e(ev::ENTRY_END, op::KERNEL_WAIT, 420));
        v.extend(entry(op::BARRIER, 430, 440));
        v.push(e(ev::LIST_END, 1, 441));
        v
    }

    /// A multicast sender's pair (`tile_op::multicast`): each batch's input reserve, its transfer
    /// reserve and push around the gather, a credit (a wait for `B`'s strip, or a free), its input
    /// push; NC's log between the kernel and the barrier. `args` false stamps every `CB` with its
    /// op alone, as the meter's stamps were before they named their stream.
    fn sender_pair(args: bool, transfer_push: bool) -> Vec<TraceEvent> {
        use tt_isa::dataflow::{Action::*, Stream::*};
        let cb = |s, a, t0, t1| {
            if args {
                cb(s, a, t0, t1)
            } else {
                entry(op::CB, t0, t1)
            }
        };
        let mut v = vec![e(ev::LIST_BEGIN, 1, 100)];
        v.extend(entry(op::LAUNCH, 101, 103));
        v.extend(cb(Input, Reserve, 104, 108));
        v.extend(cb(Transfer, Reserve, 110, 112));
        if transfer_push {
            v.extend(cb(Transfer, Push, 130, 135));
        }
        v.extend(credit_entry(op::WAIT_CREDIT, 3, 136, 138));
        v.extend(cb(Input, Push, 140, 170));
        v.extend(cb(Input, Reserve, 172, 224));
        v.extend(cb(Transfer, Reserve, 226, 228));
        v.extend(credit_entry(op::CREDIT, 4, 229, 230));
        v.extend(cb(Transfer, Push, 250, 255));
        v.extend(cb(Input, Push, 260, 290));
        v.push(e(ev::ENTRY_BEGIN, op::KERNEL_WAIT, 291));
        v.push(e(ev::ROLES_DONE, 7, 410));
        v.push(e(ev::BATCH_TABLE, 2, 416));
        v.extend(ROLE_TIMES.iter().map(|&t| e(ev::BATCH_TIME, 0, t)));
        v.push(e(ev::ENTRY_END, op::KERNEL_WAIT, 420));
        v.extend(entry(op::BARRIER, 430, 440));
        v.push(e(ev::LIST_END, 1, 441));
        // Each NC record before the first stamp later than it, as `splice_nc_log` merges them (a
        // batch table's back-dated times stay after their table).
        let mut nc: Vec<TraceEvent> = NC_RECORDS
            .iter()
            .map(|&(tag, t)| e(ev::NC_RECORD, tag, t))
            .collect();
        nc.push(e(ev::NC_LOST, 2, 424));
        let mut out = Vec::new();
        let mut nc = nc.into_iter().peekable();
        for x in v {
            while let Some(r) = nc.next_if(|r| r.cycles < x.cycles) {
                out.push(r);
            }
            out.push(x);
        }
        out
    }

    /// A sender NC's log over one strip and its output: `(tag, time)`.
    const NC_RECORDS: [(u32, u64); 12] = {
        use tt_isa::dm::nc_log::*;
        const T: u32 = 2 << 2;
        const O: u32 = 1 << 2;
        [
            (tag(ANCHOR, 0), 200),
            (tag(CB, T | 1), 202),
            (tag(WAIT_CREDIT, 1), 236),
            (tag(MCAST, 0), 240),
            (tag(SETTLE, 0), 262),
            (tag(CREDIT, 0), 270),
            (tag(MCAST, 1), 276),
            (tag(CB, T | 3), 280),
            (tag(CB, O | 1), 284),
            (tag(WRITE, 0), 390),
            (tag(CB, O | 3), 420),
            (tag(END, 0), 424),
        ]
    };

    /// NC's records split its time by the entry each began, until the next: a strip's transfer
    /// wait, its readers' frees, the multicast and its acknowledgements, the ready word, the pop;
    /// then its own output's wait, write and pop.
    #[test]
    fn nc_records_split_its_time_by_what_it_waited_for() {
        let s = NcStats::of(&NC_RECORDS, 2);
        assert_eq!(
            s,
            NcStats {
                records: 12,
                lost: 2,
                strips: 1,
                outputs: 1,
                transfer_wait: 34,
                transfer_pop: 4,
                output_wait: 106,
                output_pop: 4,
                credit_wait: 4,
                credit: 6,
                multicast: 22,
                settle: 8,
                copy: 4,
                write: 30,
                other: 2,
                idle: 0,
                counters: NcCounts::default(),
            }
        );
        assert_eq!(s.busy(), 424 - 200);
        // A gap from a list's end to the next list's anchor is idle, not NC's work.
        let mut two = NC_RECORDS.to_vec();
        two.push((tt_isa::dm::nc_log::tag(tt_isa::dm::nc_log::ANCHOR, 0), 500));
        let t = NcStats::of(&two, 0);
        assert_eq!((t.idle, t.busy(), t.records), (76, 224, 13));
    }

    /// A sender's B stamps a transfer reserve and push inside each input batch, and credits: told
    /// apart by the stream the stamp names, the pair joins its tables as a reader's does, each
    /// batch carrying its transfer's times and credits, and its NC's log rides with the op. With
    /// every `CB` stamped as its op alone (the meter before), the pair has twice the credits its
    /// tables want and is dropped; and a batch whose transfer push was not stamped breaks the
    /// protocol's order and is dropped as such.
    #[test]
    fn a_senders_transfers_join_beside_its_input_credits() {
        let seq = [UnitBarrier {
            arrival_of: Some(0),
            counts: 1,
        }];
        let found = unit_pipes(&sender_pair(true, true), &seq, 0, 0).unwrap();
        assert_eq!(found.dropped, [0; DROP_REASONS.len()]);
        assert_eq!(found.told, 1);
        let (k, since, arrive, batches, nc) = &found.ops[0];
        assert_eq!((*k, *since, *arrive), (0, 100, 430));
        assert_eq!(*nc, NcStats::of(&NC_RECORDS, 2));
        assert_eq!(batches[0].transfer, [110, 112, 130, 135]);
        assert_eq!((batches[0].credit_wait, batches[0].credit), (2, 0));
        assert_eq!(batches[1].transfer, [226, 228, 250, 255]);
        assert_eq!((batches[1].credit_wait, batches[1].credit), (0, 1));
        assert_eq!(
            (batches[1].reserve, batches[1].landed),
            (172, 290),
            "the transfer credits are not the input's"
        );
        let p = PipeStats::of(*since, *arrive, batches).with_nc(*nc);
        assert!(p.sender());
        assert_eq!(
            (p.sent, p.transfer_ring, p.gather, p.transfer_land),
            (2, 2 + 2, 18 + 22, 5 + 5)
        );
        assert_eq!((p.credit_wait, p.credit), (2, 1));

        let dropped = |v: Vec<TraceEvent>| {
            let found = unit_pipes(&v, &seq, 0, 0).unwrap();
            DROP_REASONS
                .iter()
                .zip(found.dropped)
                .find(|(_, n)| *n > 0)
                .map(|(why, _)| *why)
        };
        assert_eq!(dropped(sender_pair(false, true)), Some("more credits"));
        assert_eq!(dropped(sender_pair(true, false)), Some("disordered"));
    }

    /// NC's log, merged into a unit's stamps: an anchor's word placed as the full counter nearest
    /// before the read, across a 2^32 boundary too; each record from the one before, across its
    /// field's wrap; records before any anchor left out; and what was lost after the last.
    #[test]
    fn the_nc_log_is_placed_on_the_counter_and_merged_by_time() {
        use tt_isa::dm::nc_log::*;
        let ev_at = |cycles: u64| e(ev::LIST_BEGIN, 1, cycles);
        let low = 0x03FF_FFF0u32;
        let log = vec![
            // Before any anchor: left out.
            record(tag(OTHER, 0), 5),
            record(tag(ANCHOR, 0), low),
            low,
            record(tag(CB, 9), low.wrapping_add(0x20)),
            record(tag(END, 0), low.wrapping_add(0x41)),
        ];
        let now = (1u64 << 32) + 0x0400_1000;
        let base = (1u64 << 32) + u64::from(low);
        let events = vec![ev_at(base - 1), ev_at(base + 0x30), ev_at(now)];
        let out = splice_nc_log(events, &log, 3, now);
        let got: Vec<(u32, u64)> = out
            .iter()
            .map(|x| (ev::split(x.token).1, x.cycles))
            .collect();
        assert_eq!(
            got,
            vec![
                (ev::LIST_BEGIN, base - 1),
                (ev::NC_RECORD, base),
                (ev::NC_RECORD, base + 0x20),
                (ev::LIST_BEGIN, base + 0x30),
                // 0x41 past the anchor, to within the bits a record drops.
                (ev::NC_RECORD, base + 0x40),
                (ev::NC_LOST, base + 0x40),
                (ev::LIST_BEGIN, now),
            ]
        );
        assert_eq!(
            Event::decode(out[2].token),
            Event::NcRecord { tag: tag(CB, 9) }
        );
        assert_eq!(Event::decode(out[5].token), Event::NcLost { records: 3 });
        // An anchor whose low word is past the counter's now is from before its last wrap.
        let late = splice_nc_log(
            Vec::new(),
            &[record(tag(ANCHOR, 0), 0xFFFF_FF00), 0xFFFF_FF00],
            0,
            (2 << 32) + 0x100,
        );
        assert_eq!(late[0].cycles, (1 << 32) + 0xFFFF_FF00);
        // An empty log leaves the stamps as they were.
        assert_eq!(splice_nc_log(vec![ev_at(7)], &[], 0, 9), vec![ev_at(7)]);
    }

    /// NC's counter samples (`tt_isa::dm::nc_counters`) are placed by their own clock word, carry
    /// their values as halves in order, and leave the entry records' times as they were; per op,
    /// each pair's two samples give the counts' differences (across a wrap too), its time, and how
    /// far each stood from B's stamps of the same pair.
    #[test]
    fn a_counter_sample_rides_the_stream_and_pairs_by_op() {
        use tt_isa::dm::nc_counters::{BEGIN, END_KIND, VALUE_EVENT};
        use tt_isa::dm::nc_log::*;
        let low = 0x1000u32;
        let log = vec![
            record(tag(BEGIN, 2), low),
            low,
            0xFFFF_FFF0,
            0x0001_2345,
            record(tag(ANCHOR, 0), low + 8),
            low + 8,
            record(tag(WRITE, 0), low + 0x20),
            record(tag(END, 0), low + 0x60),
            record(tag(END_KIND, 2), low + 0x64),
            low + 0x64,
            0x0000_0010,
            0x0001_2345 + 700,
        ];
        let now = (5u64 << 32) + 0x10_0000;
        let base = (5u64 << 32) + u64::from(low);
        let out = splice_nc_log(Vec::new(), &log, 0, now);
        let got: Vec<(Event, u64)> = out
            .iter()
            .map(|x| (Event::decode(x.token), x.cycles))
            .collect();
        let half = |high, bits| Event::NcValue { high, bits };
        assert_eq!(
            got,
            vec![
                (Event::NcRecord { tag: tag(BEGIN, 2) }, base),
                (half(false, 0xFFF0), base),
                (half(true, 0xFFFF), base),
                (half(false, 0x2345), base),
                (half(true, 0x0001), base),
                (
                    Event::NcRecord {
                        tag: tag(ANCHOR, 0)
                    },
                    base + 8
                ),
                (Event::NcRecord { tag: tag(WRITE, 0) }, base + 0x20),
                (Event::NcRecord { tag: tag(END, 0) }, base + 0x60),
                (
                    Event::NcRecord {
                        tag: tag(END_KIND, 2)
                    },
                    base + 0x64
                ),
                (half(false, 0x0010), base + 0x64),
                (half(true, 0), base + 0x64),
                (half(false, (0x2345 + 700) & 0xFFFF), base + 0x64),
                (half(true, (0x0001_2345 + 700) >> 16), base + 0x64),
            ]
        );
        assert_eq!(ev::split(out[1].token).1, VALUE_EVENT);
        // A sample cut short by the log's end is left out, with what follows.
        assert!(splice_nc_log(Vec::new(), &log[..3], 0, now).is_empty());

        let samples = vec![
            (BEGIN, 1000, vec![0xFFFF_FFF0, 50]),
            (END_KIND, 1600, vec![0x10, 750]),
            (BEGIN, 2000, vec![7, 7]),
            (END_KIND, 2100, vec![9, 17]),
            // Its pair's end was lost.
            (BEGIN, 3000, vec![0, 0]),
        ];
        let c = NcCounts::of(&samples, &[900, 1950], &[1640, 2110]);
        assert_eq!((c.pairs, c.unpaired, c.cycles), (2, 1, 600 + 100));
        assert_eq!(&c.deltas[..2], &[0x20 + 2, 700 + 10]);
        assert_eq!((c.begin_after, c.end_before), (Some(100), Some(40)));
        // Added over units, the greatest distances are kept.
        let mut sum = c;
        sum.add(&NcCounts {
            begin_after: Some(5),
            end_before: Some(90),
            ..c
        });
        assert_eq!(
            (sum.pairs, sum.begin_after, sum.end_before),
            (4, Some(100), Some(90))
        );
        assert_eq!(c.misses, 0);
        // The most a pair lost to NC's late start: the second's 50 of its 150 cycles.
        assert_eq!(c.lost_ppm, 50 * 1_000_000 / 150);
        // A first sample further than the miss line after B's start marks its pair; B seeing NC's
        // end late is B's poll, told as `end_before`, not a miss. The same pairs, later.
        let late: Vec<_> = samples[..4]
            .iter()
            .map(|(k, t, v)| (*k, t + 5000, v.clone()))
            .collect();
        let far = NcCounts::of(
            &late,
            &[6000 - COUNTER_MISS_CYCLES - 1, 6950],
            &[6640, 7100 + COUNTER_MISS_CYCLES],
        );
        assert_eq!((far.pairs, far.misses), (2, 1));
        let both = NcCounts::of(
            &late,
            &[6000 - COUNTER_MISS_CYCLES - 1, 6950],
            &[6640, 7100 + COUNTER_MISS_CYCLES + 1],
        );
        assert_eq!(
            (both.misses, both.end_before),
            (1, Some(COUNTER_MISS_CYCLES + 1))
        );
    }

    /// Each named set takes one counter a bank, names every read, and refuses an unknown name.
    #[test]
    fn named_counter_sets_name_their_reads() {
        for (set, reads) in [("compute", 4), ("pack", 4), ("unpack", 4), ("noc", 6)] {
            let t = CounterTable::named(set).unwrap();
            assert_eq!(t.reads().len(), reads, "{set}");
            assert_eq!(t.names().len(), reads, "{set}");
            assert_eq!(t.names()[0], "cycles");
            assert!(t.names().iter().all(|n| !n.is_empty()), "{set}");
        }
        assert_eq!(
            CounterTable::named("compute").unwrap().names()[1..],
            ["FPU busy", "math had operands", "T1 held back"]
        );
        assert!(CounterTable::named("l1").unwrap_err().contains("compute"));
        // A table made from addresses has no names but the count of its reads.
        let raw = CounterTable::new(&[tt_isa::tensix::timestamper::WALL_CLOCK_L], &[]).unwrap();
        assert_eq!(raw.names(), [""]);
    }

    /// The two batches' role times: T0's wait, ready and pop, then T2's wait, reserved and push.
    /// Tile counters at the default detail arm NC's log and nothing else of the pipeline detail's,
    /// and size a replay's window by their own column; without counters the detail is as it was.
    #[test]
    fn counters_at_the_default_detail_add_nc_log_alone() {
        use tt_isa::dm::trace_mode as m;
        let counted = |detail, counters| ProfileOptions {
            detail,
            counters,
            ..ProfileOptions::default()
        };
        let table = CounterTable::named("compute").ok();
        let ops = counted(Detail::Ops, table);
        assert_eq!(ops.trace_mode() & !m::TOTALS, m::OPS | m::NC_LOG);
        assert!(ops.logs_nc());
        assert_eq!(ops.stamp_column(), OPS_WITH_COUNTERS);
        let plain = counted(Detail::Ops, None);
        assert_eq!(plain.trace_mode() & !m::TOTALS, m::OPS);
        assert!(!plain.logs_nc());
        assert_eq!(plain.stamp_column(), Detail::Ops as usize);
        let pipe = counted(Detail::Pipeline, table);
        assert_eq!(
            pipe.trace_mode() & !m::TOTALS,
            m::OPS | m::CREDITS | m::NC_LOG
        );
        assert!(pipe.logs_nc() && counted(Detail::Pipeline, None).logs_nc());
        assert_eq!(pipe.stamp_column(), Detail::Pipeline as usize);
        for d in [Detail::Full, Detail::Release] {
            assert!(!counted(d, None).logs_nc());
            assert_eq!(counted(d, None).stamp_column(), d as usize);
        }
    }

    const ROLE_TIMES: [u64; 12] = [128, 192, 224, 128, 160, 256, 256, 320, 352, 256, 288, 384];

    /// A pair's credits (reserve, then push, per batch) join the roles' tables in order, each
    /// table time counted back from its base; the op's stats follow from the batches.
    #[test]
    fn a_pairs_credits_join_the_roles_batch_tables() {
        let seq = [UnitBarrier {
            arrival_of: Some(0),
            counts: 1,
        }];
        let found = unit_pipes(&pair_of_two(2, &ROLE_TIMES), &seq, 0, 0).unwrap();
        assert_eq!(found.dropped, [0; DROP_REASONS.len()]);
        assert_eq!((found.told, found.repeats), (1, 0));
        let batches = vec![
            Batch {
                reserve: 104,
                granted: 108,
                issued: 140,
                landed: 170,
                t0: [128, 192, 224],
                t2: [128, 160, 256],
                ..Batch::default()
            },
            Batch {
                reserve: 172,
                granted: 224,
                issued: 260,
                landed: 290,
                t0: [256, 320, 352],
                t2: [256, 288, 384],
                ..Batch::default()
            },
        ];
        assert_eq!(
            found.ops,
            vec![(0, 100, 430, batches.clone(), NcStats::default())]
        );
        // The credit protocol's own order holds in them: a batch lands before T0 sees it, and with
        // a ring of one batch, the next batch's grant comes after T0's pop of this one.
        assert!(batches.iter().all(|b| b.landed <= b.t0[1]));
        assert!(batches[1].granted >= batches[0].t0[2]);
        assert_eq!(
            PipeStats::of(100, 430, &batches),
            PipeStats {
                batches: 2,
                work: 330,
                head: 4,
                ring: 4 + 52,
                issue: 32 + 36,
                land: 30 + 30,
                starve: 64 + 64,
                kernel: 64 + 64,
                out_wait: 32 + 32,
                tail: 430 - 384,
                // Batch 1's reads, 224..290, beside batch 0's kernel, 192..256.
                overlap: 32,
                pipe: 384 - 108,
                // 62 for batch 0's reads, then max(66, 64), then batch 1's kernel.
                ideal: 62 + 66 + 64,
                // Each batch packed 32 after T0 popped it (224 -> 256, 352 -> 384).
                packing_tail: 32 + 32,
                ..PipeStats::default()
            }
        );
    }

    /// A record's role totals (`mailbox::ROLE_TOTAL_WORDS` a role, after the times) come out as
    /// `BATCH_TOTAL`s at the base's time, rounded to the unit; `unit_pipes` puts them on the told
    /// pair's last batch, and the op's stats sum them. A record without them (the log ended) adds
    /// none, and totals after a dropped table, or short of a role's, go nowhere.
    #[test]
    fn a_runs_role_totals_ride_with_its_last_batch() {
        // In units of 64, five a role (push, drain, words, wait, retire): T0, T1 (no words
        // counted: fused code), T2.
        let units: [u32; 15] = [5, 2, 1, 1, 3, 12, 1, 0, 0, 3, 2, 1, 1, 6, 3];
        let mut log = vec![1u32, 50, 80, 90, 60, 95, 99];
        log.extend(units.iter().map(|&u| (u << 6).saturating_sub(31))); // rounds back to `u`
        let base = 1000u64;
        let out = splice_batch_log(vec![e(ev::BATCH_BASE, 0, base)], &log);
        let totals: Vec<TraceEvent> = units.iter().map(|&u| e(ev::BATCH_TOTAL, u, base)).collect();
        assert_eq!(out[7..], totals[..]);
        assert_eq!(
            Event::decode(out[7].token),
            Event::BatchTotal { amount: 5 << 6 }
        );
        // A record without them adds none.
        assert_eq!(
            splice_batch_log(vec![e(ev::BATCH_BASE, 0, base)], &log[..7]).len(),
            7
        );

        let seq = [UnitBarrier {
            arrival_of: Some(0),
            counts: 1,
        }];
        let with = |units: &[u32], times: &[u64]| {
            let mut v = pair_of_two(2, times);
            let at = v
                .iter()
                .rposition(|x| ev::split(x.token).1 == ev::BATCH_TIME)
                .unwrap();
            for (i, &u) in units.iter().enumerate() {
                v.insert(at + 1 + i, e(ev::BATCH_TOTAL, u, 416));
            }
            unit_pipes(&v, &seq, 0, 0).unwrap()
        };
        let found = with(&units, &ROLE_TIMES);
        let batches = &found.ops[0].3;
        let want = RoleTotals::from_words(&units.map(|u| u64::from(u) << 6));
        assert_eq!(batches[0].roles, RoleTotals::default());
        assert_eq!(batches[1].roles, want);
        assert_eq!(want.push, [5 << 6, 12 << 6, 2 << 6]);
        assert_eq!(want.retire, [3 << 6, 3 << 6, 3 << 6]);
        let p = PipeStats::of(100, 430, batches);
        assert_eq!(p.roles, want);
        assert_eq!(p.roles.cycles_a_word(0), Some(5.0));
        assert_eq!(p.roles.cycles_a_word(1), None, "T1 counted no words");
        assert_eq!(p.roles.cycles_a_word(2), Some(2.0));
        // Short of a role's: nothing attached.
        let short = with(&units[..14], &ROLE_TIMES);
        assert!(short.ops[0].3.iter().all(|b| !b.roles.any()));
        // After a table that is dropped (its times out of the protocol's order): nowhere.
        let mut bad = ROLE_TIMES;
        bad.swap(1, 2);
        let dropped = with(&units, &bad);
        assert!(dropped.ops.is_empty() && dropped.told == 0);
    }

    /// The host puts each logged table in place of its base: the header as a `BATCH_TABLE`, each
    /// clock read on the full counter, counting back from the base's (across a wrap of the low
    /// word too); a base without a record, or with the log full, stays.
    #[test]
    fn a_logged_table_takes_its_bases_place() {
        let base = (7u64 << 32) + 100;
        let log = [
            0xdead,
            1 | ev::BATCH_MISMATCHED,
            50,
            80,
            90,
            u32::MAX - 9, // 110 cycles before the base, across the low word's wrap
            60,
            95,
        ];
        let stream = vec![
            e(ev::KICK, 1, base - 500),
            e(ev::BATCH_BASE, 1, base),
            e(ev::BATCH_BASE, 1, base + 2), // the timestamper's repeat
            e(ev::BATCH_BASE, ev::BATCH_LOG_FULL, base + 10),
            e(ev::BATCH_BASE, 40, base + 20),
        ];
        let out = splice_batch_log(stream.clone(), &log);
        let at = |t: u64| e(ev::BATCH_TIME, 0, t);
        assert_eq!(
            out,
            vec![
                stream[0],
                e(ev::BATCH_TABLE, 1 | ev::BATCH_MISMATCHED, base),
                at((7 << 32) + 50),
                at((7 << 32) + 80),
                at((7 << 32) + 90),
                at(base - 110),
                at((7 << 32) + 60),
                at((7 << 32) + 95),
                e(ev::BATCH_REPEAT, 0, base + 2),
                stream[3],
                stream[4],
            ]
        );
    }

    /// A table that cannot be joined is dropped and counted, not misattributed: its count against
    /// the pair's credits, a time past what a detail can say, the roles' counts differing, or more
    /// batches than the table held.
    #[test]
    fn a_batch_table_that_does_not_join_is_dropped() {
        let seq = [UnitBarrier {
            arrival_of: Some(0),
            counts: 1,
        }];
        let dropped = |v: Vec<TraceEvent>| {
            let found = unit_pipes(&v, &seq, 0, 0).unwrap();
            assert!(found.ops.is_empty());
            assert_eq!(
                found.dropped_ops.iter().map(|d| d.1).sum::<u32>(),
                1,
                "op 0's"
            );
            found
                .dropped
                .iter()
                .position(|&n| n == 1)
                .filter(|_| found.dropped.iter().sum::<u32>() == 1)
                .map(|why| DROP_REASONS[why])
        };
        assert_eq!(
            dropped(pair_of_two(1, &ROLE_TIMES[..6])),
            Some("more credits"),
            "one batch for two"
        );
        // A base the host found no record for stays in the stream.
        let mut unlogged = pair_of_two(2, &ROLE_TIMES);
        let at = unlogged
            .iter()
            .position(|x| ev::split(x.token).1 == ev::BATCH_TABLE)
            .unwrap();
        unlogged.truncate(at);
        unlogged.push(e(ev::BATCH_BASE, ev::BATCH_LOG_FULL, 416));
        unlogged.push(e(ev::ENTRY_END, op::KERNEL_WAIT, 420));
        unlogged.extend(entry(op::BARRIER, 430, 440));
        assert_eq!(dropped(unlogged), Some("not in the log"));
        assert_eq!(
            dropped(pair_of_two(2 | ev::BATCH_MISMATCHED, &ROLE_TIMES)),
            Some("mismatched")
        );
        assert_eq!(
            dropped(pair_of_two(2 | ev::BATCH_TRUNCATED, &ROLE_TIMES)),
            Some("truncated")
        );
        // A join out of the protocol's order: T2 pushing batch 0 (at 40) before T0 saw it (192),
        // further apart than the stamps' resolution (`CROSS_CORE_SLACK`).
        let mut early = ROLE_TIMES;
        early[3..6].copy_from_slice(&[16, 32, 40]);
        const { assert!(40 + CROSS_CORE_SLACK < 192) };
        assert_eq!(dropped(pair_of_two(2, &early)), Some("disordered"));
        // Three batches' tables against the pair's two batches of credits.
        let three: Vec<u64> = ROLE_TIMES.iter().chain(&ROLE_TIMES[..6]).copied().collect();
        assert_eq!(dropped(pair_of_two(3, &three)), Some("fewer credits"));
        // And barriers that do not line up with the stream refuse the replay.
        let two = [seq[0], seq[0]];
        assert_eq!(unit_pipes(&pair_of_two(2, &ROLE_TIMES), &two, 0, 0), None);
    }

    /// The pipeline detail stamps as `Ops` does, one base more after each kernel's wait, and B's
    /// credits.
    #[test]
    fn the_pipeline_detail_adds_a_base_to_each_wait() {
        let (ops, pipeline) = (
            ProfileOptions::default(),
            ProfileOptions {
                detail: Detail::Pipeline,
                ..ProfileOptions::default()
            },
        );
        assert_eq!(
            pipeline.trace_mode() & tt_isa::dm::trace_mode::MODE,
            tt_isa::dm::trace_mode::OPS
        );
        for o in [op::KERNEL, op::KERNEL_WAIT] {
            assert_eq!(pipeline.stamps(o), ops.stamps(o) + 1);
        }
        for o in [op::BARRIER, op::CB, op::LAUNCH, op::READ] {
            assert_eq!(pipeline.stamps(o), ops.stamps(o));
        }
        // And B's credits, which `Ops` does not stamp.
        for o in [op::WAIT_CREDIT, op::CREDIT] {
            assert_eq!((ops.stamps(o), pipeline.stamps(o)), (0, 3));
        }
        let m = tt_isa::dm::trace_mode::CREDITS | tt_isa::dm::trace_mode::NC_LOG;
        assert_eq!(pipeline.trace_mode() & m, m);
        assert_eq!(ops.trace_mode() & m, 0);
    }

    #[test]
    fn a_units_stamps_are_told_apart_by_its_barriers() {
        // Whole: every barrier stamped, from the replay's list start at 100.
        let mut v = vec![e(ev::LIST_BEGIN, 1, 0)];
        v.extend(entry(op::BARRIER, 1, 3));
        v.push(e(ev::LIST_END, 1, 4));
        v.push(e(ev::LIST_BEGIN, 1, 100));
        v.extend(entry(op::BARRIER, 130, 150)); // arrives at 0
        v.extend(entry(op::BARRIER, 200, 201)); // waits for 1 and 2
        v.extend(entry(op::KERNEL_WAIT, 210, 240));
        v.extend(entry(op::BARRIER, 260, 300)); // arrives at 3
        v.extend(entry(op::BARRIER, 400, 401)); // waits for 4
        v.push(e(ev::LIST_END, 1, 402));
        let t = |work, wait| UnitTime {
            unit: 5,
            work,
            wait,
            push: 0,
            drain: 0,
            words: 0,
            writer: 0,
            // The barrier's entry is the whole wait: no split here.
            release: ReleasePhases {
                entry: Some(wait),
                ..ReleasePhases::default()
            },
        };
        assert_eq!(
            unit_times(&v, &sat_out(), 5, 0, 0),
            Some(vec![(0, t(30, 20)), (3, t(59, 40))])
        );
        // A window of ops 2..4: the wait (counted 1 and 2) starts outside it, so op 3's work has
        // no start; the trace's last wait (count 4) is stamped.
        let mut w = vec![e(ev::LIST_BEGIN, 1, 100)];
        w.extend(entry(op::BARRIER, 260, 300));
        w.extend(entry(op::BARRIER, 400, 401));
        assert_eq!(unit_times(&w, &sat_out(), 5, 2, 5), Some(Vec::new()));
        // A window of ops 1..4: the wait is stamped, so op 3 is.
        let mut x = vec![e(ev::LIST_BEGIN, 1, 100)];
        x.extend(entry(op::BARRIER, 200, 201));
        x.extend(entry(op::BARRIER, 260, 300));
        x.extend(entry(op::BARRIER, 400, 401));
        assert_eq!(
            unit_times(&x, &sat_out(), 5, 1, 5),
            Some(vec![(3, t(59, 40))])
        );
        // Stamps that do not line up with the stream are refused, not misattributed.
        assert_eq!(unit_times(&w, &sat_out(), 5, 1, 5), None, "one stamp short");
        // B's waits for its writer go to the op whose arrival they precede (F3), and a begin
        // repeated by the timestamper counts from the later one.
        use tt_isa::dm::trace_mode::WRITER_WAIT;
        let mut y = vec![e(ev::LIST_BEGIN, 1, 100)];
        y.extend(entry(WRITER_WAIT, 120, 127));
        y.extend(entry(op::BARRIER, 130, 150)); // arrives at 0
        y.extend(entry(op::BARRIER, 200, 201)); // waits for 1 and 2
        y.push(e(ev::ENTRY_BEGIN, WRITER_WAIT, 240));
        y.extend(entry(WRITER_WAIT, 250, 255));
        y.extend(entry(op::BARRIER, 260, 300)); // arrives at 3
        y.extend(entry(op::BARRIER, 400, 401)); // waits for 4
        let writer = |w, (k, t): (usize, UnitTime)| (k, UnitTime { writer: w, ..t });
        assert_eq!(
            unit_times(&y, &sat_out(), 5, 0, 0),
            Some(vec![writer(7, (0, t(30, 20))), writer(5, (3, t(59, 40)))])
        );
        assert_eq!(unit_times(&x, &sat_out(), 5, 2, 5), None, "one stamp over");
    }

    /// A barrier's phase stamp (`ev::RELEASE`) at `t` with `cycles` in its detail.
    fn phase(phase: u32, cycles: u32, t: u64) -> TraceEvent {
        e(ev::RELEASE, phase | cycles << ev::RELEASE_CYCLES_SHIFT, t)
    }

    #[test]
    fn a_release_is_taken_apart_on_the_last_unit_and_unit_0() {
        use ev::release as p;
        // Unit 0 arrives at 50 (its moves land by 54, its atomic round trip 4), sees its count
        // at 130 with its check before 6 cycles old, has its acks at 132 and its multicast out at
        // 140, and ends the entry at 142: a wait of 92.
        let mut u0 = vec![e(ev::LIST_BEGIN, 1, 0)];
        u0.push(e(ev::ENTRY_BEGIN, op::BARRIER, 50));
        u0.extend([
            phase(p::ISSUE, 0, 54),
            phase(p::LANDED, 0, 58),
            phase(p::DETECT, 6, 130),
            phase(p::ACKS, 0, 132),
            phase(p::RELEASED, 0, 140),
        ]);
        u0.push(e(ev::ENTRY_END, op::BARRIER, 142));
        // Unit 1, last, on its own clock: arrives at 1000, issues at 1010, its atomic back at
        // 1030 (a round trip of 20), sees the release at 1060 with its check before 8 old, ends at
        // 1063.
        let mut u1 = vec![e(ev::LIST_BEGIN, 1, 900)];
        u1.push(e(ev::ENTRY_BEGIN, op::BARRIER, 1000));
        u1.extend([
            phase(p::ISSUE, 0, 1010),
            phase(p::LANDED, 0, 1030),
            phase(p::SEEN, 8, 1060),
        ]);
        u1.push(e(ev::ENTRY_END, op::BARRIER, 1063));
        let seq = [UnitBarrier {
            arrival_of: Some(0),
            counts: 1,
        }];
        let since = |u: &[TraceEvent], unit| unit_times(u, &seq, unit, 0, 0).unwrap()[0].1;
        let (t0, t1) = (since(&u0, 0), since(&u1, 1));
        assert_eq!(
            t1.release,
            ReleasePhases {
                issue: Some(10),
                landed: Some(30),
                seen: Some((60, 8)),
                entry: Some(63),
                ..ReleasePhases::default()
            }
        );
        assert_eq!(t0.release.detect, Some((80, 6)));
        let r = ReleaseSample::of(&[t0, t1]).unwrap();
        assert_eq!(
            r,
            ReleaseSample {
                units: 2,
                last: 1,
                coordinator_last: false,
                wait: 63,
                drain: 10,
                arrival: 20,
                sight: 30,
                sight_lag: 8,
                tail: 3,
                detect_lag: 6,
                acks: 2,
                multicast: 8,
                overlapped: 0,
                flight: 30 + 10 - 2 - 8 - 3 - 4,
            }
        );
        // Flight: its sight 30 and half its round trip 10, less unit 0's acks 2 and multicast 8,
        // and half each lag (3 and 4).
        assert_eq!(r.flight(), 30 + 10 - 2 - 8 - 3 - 4);
        // Unit 0 last (unit 1's wait the longer): its own parts, no flight.
        let slow = UnitTime { wait: 200, ..t1 };
        let r = ReleaseSample::of(&[t0, slow]).unwrap();
        assert!(r.coordinator_last);
        assert_eq!(
            (
                r.wait,
                r.drain,
                r.arrival,
                r.sight,
                r.sight_lag,
                r.tail,
                r.flight()
            ),
            (92, 4, 4, 72, 6, 2, 0)
        );
        // Without unit 0's phases (the ops detail), nothing.
        let plain = |t: UnitTime| UnitTime {
            release: ReleasePhases::default(),
            ..t
        };
        assert_eq!(ReleaseSample::of(&[plain(t0), plain(t1)]), None);
        // The detail asks for the stamps, and counts them in a barrier's budget.
        let release = ProfileOptions {
            detail: Detail::Release,
            ..ProfileOptions::default()
        };
        assert_ne!(release.trace_mode() & tt_isa::dm::trace_mode::RELEASE, 0);
        assert_eq!(
            release.trace_mode() & tt_isa::dm::trace_mode::MODE,
            tt_isa::dm::trace_mode::OPS
        );
        assert_eq!(
            release.stamps(op::BARRIER),
            ProfileOptions::default().stamps(op::BARRIER) + 5
        );
        assert_eq!(release.stamps(op::READ), 0);
    }

    #[test]
    fn a_units_work_over_replays_gives_its_median_and_its_10th_and_90th_percentiles() {
        // Eleven replays of one unit, in no order: 10..=110 us of work.
        let replays = [70, 10, 110, 40, 20, 100, 30, 60, 90, 50, 80].map(|work| UnitTime {
            unit: 3,
            work,
            wait: 0,
            push: 0,
            drain: 0,
            words: 0,
            writer: 0,
            release: ReleasePhases::default(),
        });
        let mut t = TraceSamples {
            units: vec![replays.to_vec()],
            ..TraceSamples::default()
        };
        let m = t.unit_medians()[0][0];
        assert_eq!(
            (m.unit, m.samples, m.work_p10, m.work, m.work_p90),
            (3, 11, 20, 60, 100)
        );
        // One replay: every quantile is that replay.
        t.units[0].truncate(1);
        let m = t.unit_medians()[0][0];
        assert_eq!((m.work_p10, m.work, m.work_p90), (70, 70, 70));
    }

    #[test]
    fn every_units_reads_land_in_the_ops_spans_on_unit_0s_clock() {
        let arrive = |k| UnitBarrier {
            arrival_of: Some(k),
            counts: 1,
        };
        let marks = |t, bytes: u32| e(ev::READ_BYTES, bytes >> ev::READ_UNIT_SHIFT, t);
        // Unit 0 runs ops 0 and 1, spans 100..150 and 150..250, and reads 4,000 B before its
        // first arrival.
        let seq0 = vec![arrive(0), arrive(1)];
        let mut u0 = vec![e(ev::LIST_BEGIN, 1, 100), marks(100, 64 * 3)];
        u0.extend([marks(140, 4000), e(ev::ENTRY_BEGIN, op::BARRIER, 140)]);
        u0.extend([marks(150, 0), e(ev::ENTRY_END, op::BARRIER, 150)]);
        u0.extend([marks(240, 0), e(ev::ENTRY_BEGIN, op::BARRIER, 240)]);
        u0.extend([marks(250, 0), e(ev::ENTRY_END, op::BARRIER, 250)]);
        // Unit 1, its clock 1,000 ahead, waits out both ops and meanwhile issues an 8,000 B
        // prefetch from 150 to 200 on unit 0's clock.
        let seq1 = vec![UnitBarrier {
            arrival_of: None,
            counts: 2,
        }];
        let mut u1 = vec![e(ev::LIST_BEGIN, 1, 1100), marks(1100, 0)];
        u1.extend([marks(1100, 0), e(ev::ENTRY_BEGIN, op::BARRIER, 1100)]);
        u1.extend([marks(1150, 0), marks(1200, 8000)]);
        u1.extend([marks(1250, 0), e(ev::ENTRY_END, op::BARRIER, 1250)]);

        let r0 = unit_reads(&u0, &seq0, 0, 0).unwrap();
        // The first mark counts from before the replay: left out.
        assert_eq!(r0.spans[0], (100, 140, 4000 / 64 * 64));
        assert_eq!(r0.releases, vec![(0, 150), (1, 250)]);
        let r1 = unit_reads(&u1, &seq1, 0, 0).unwrap();
        assert_eq!(
            r1.releases,
            vec![(1, 1250)],
            "a wait releases at its last barrier"
        );

        assert_eq!(r0.arrivals, vec![(0, 140), (1, 240)]);
        assert!(r1.arrivals.is_empty(), "a wait is no arrival");

        let got = card_reads(&[Some(r0), Some(r1)], &seq0, 0, 0);
        let b = 4000 / 64 * 64;
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].0, 0);
        // 6.25 cycles an eighth of op 0: six whole eighths at 100 B a cycle, then 2.5 cycles.
        let part = b as f64 * 6.25 / 40.0;
        assert_eq!(
            got[0].1.own, got[0].1.all,
            "op 0's reads are its own unit's"
        );
        // Unit 0 arrives at 140, in op 0's seventh eighth (137.5..143.75).
        assert_eq!(got[0].1.working, [1, 1, 1, 1, 1, 1, 1, 0]);
        for (i, &v) in got[0].1.all.iter().enumerate() {
            let want = match i {
                0..=5 => part,
                6 => b as f64 * 2.5 / 40.0,
                _ => 0.0,
            };
            assert!(
                (v as f64 - want).abs() <= 1.0,
                "op 0 eighth {i}: {v} vs {want}"
            );
        }
        // Unit 1's prefetch, moved onto unit 0's clock, is the first half of op 1.
        assert_eq!(got[1].0, 1);
        assert_eq!(got[1].1.all, [2000, 2000, 2000, 2000, 0, 0, 0, 0]);
        assert_eq!(got[1].1.own, [0; READ_BINS], "a prefetch is not op 1's own");
        // Unit 0 arrives at 240, in op 1's last eighth (237.5..250).
        assert_eq!(got[1].1.working, [1; READ_BINS]);

        // Stamps that do not line up with the stream are refused.
        assert_eq!(unit_reads(&u0, &seq0[..1], 0, 0), None);
    }

    #[test]
    fn a_tails_slack_is_the_capacity_unused_after_the_first_unit_arrives() {
        // Four units: all at work for four eighths, then two, then one. An eighth of 10 us.
        let mut r = ReadBins {
            working: [4, 4, 4, 4, 2, 2, 1, 1],
            ..Default::default()
        };
        let full = (CARD_READ_GBPS * 10.0 * 1e3) as u64;
        r.all = [full, full, 0, 0, full / 2, full, 0, full * 2];
        let slack: Vec<f64> = (0..READ_BINS)
            .map(|i| ProfileReport::tail_slack(&r, i, 10.0))
            .collect();
        // Nothing before a unit has arrived, however little is read; half an eighth at half the
        // rate; none at or above it.
        assert_eq!(slack, [0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 10.0, 0.0]);
    }

    #[test]
    fn the_math_roles_totals_go_to_the_op_whose_kernel_they_follow() {
        // A kernel's three totals, in units of 64.
        let totals = |push: u32, drain: u32, words: u32| {
            [
                (ev::ROLE_PUSH, push),
                (ev::ROLE_DRAIN, drain),
                (ev::ROLE_WORDS, words),
            ]
            .map(|(event, units)| TraceEvent {
                token: ev::token_with(ev::MOVER, event, units),
                cycles: 0,
            })
        };
        let mut v = vec![e(ev::LIST_BEGIN, 1, 100)];
        v.extend(entry(op::KERNEL_WAIT, 110, 140));
        v.extend(totals(3, 1, 1));
        v.extend(entry(op::BARRIER, 150, 160)); // arrives at 0
        v.extend(entry(op::BARRIER, 200, 201)); // waits for 1 and 2
        v.extend(entry(op::KERNEL_WAIT, 210, 240));
        v.extend(totals(5, 0, 2));
        v.extend(entry(op::KERNEL_WAIT, 245, 250));
        v.extend(totals(2, 2, 1));
        v.extend(entry(op::BARRIER, 260, 300)); // arrives at 3
        v.extend(entry(op::BARRIER, 400, 401)); // waits for 4
        let got = unit_times(&v, &sat_out(), 5, 0, 0).unwrap();
        let sums: Vec<_> = got
            .iter()
            .map(|(k, t)| (*k, t.push, t.drain, t.words))
            .collect();
        assert_eq!(sums, vec![(0, 3 * 64, 64, 64), (3, 7 * 64, 2 * 64, 3 * 64)]);
        // Unit 0's own op times carry them too.
        let ops = attribute_replay(&v, 0, Detail::Ops);
        assert_eq!((ops[0].push, ops[0].drain, ops[0].words), (3 * 64, 64, 64));
        // A wait now stamps three more events when the totals are on.
        let on = ProfileOptions::default();
        let off = ProfileOptions { push: false, ..on };
        assert_eq!(
            (on.stamps(op::KERNEL_WAIT), off.stamps(op::KERNEL_WAIT)),
            (6, 3)
        );
        assert_eq!(on.stamps(op::LAUNCH), 3);
    }

    #[test]
    fn full_detail_times_data_entries_and_keeps_the_gaps_apart() {
        let mut v = vec![e(ev::LIST_BEGIN, 3, 0)];
        v.extend(entry(record::GATHER, 1, 21));
        v.extend(entry(op::KERNEL_WAIT, 22, 52));
        v.push(e(ev::LIST_END, 3, 60));
        let t = attribute_eager(&v, Detail::Full).unwrap();
        assert_eq!((t.span, t.data, t.kernels, t.other), (60, 20, 30, 10));
        let t = attribute_eager(&v, Detail::Ops).unwrap();
        assert_eq!(t.data, 30, "Ops detail charges the unstamped rest to data");
    }

    /// The sections' table: sums by section, costliest span first, untimed ops counted but not
    /// timed, crossings summed, no section named `(no section)`; nothing when no op names one.
    #[test]
    fn section_tables_sum_by_section_and_rank_call_sites() {
        let op = |section, label, entries, crossed| OpInfo {
            section,
            sections_crossed: crossed,
            entries,
            label,
            what: "",
            units: 1,
            bytes: OpBytes {
                read: 2_000_000,
                ..OpBytes::default()
            },
            unit_bytes: Vec::new(),
            writes_unread: Vec::new(),
            ..OpInfo::default()
        };
        let ops = [
            op("attn.qkv", "float_matmul", 10, 0),
            op("router", "row_products", 1, 0),
            op("attn.qkv", "float_mul", 5, 2),
            op("", "float_add", 100, 0),
        ];
        let spans = [Some(300), Some(500), None, Some(100)];
        let mut out = String::new();
        section_tables(&mut out, &ops, &spans, |c| c as f64 / 10.0);
        let row = |name: &str| {
            out.lines()
                .find(|l| l.starts_with(&format!("| {name} |")))
                .unwrap_or_else(|| panic!("{name}: {out}"))
                .to_string()
        };
        assert_eq!(
            row("attn.qkv"),
            "| attn.qkv | 2 | 1 | 30.0 | 33.3 | 15 | 12.9 | 4.0 | 0.0 | 2 |"
        );
        assert!(row("(no section)").starts_with("| (no section) | 1 | 1 | 10.0 |"));
        let order: Vec<usize> = ["router", "attn.qkv", "(no section)"]
            .iter()
            .map(|n| out.find(&format!("| {n} | ")).unwrap())
            .collect();
        assert!(order.windows(2).all(|w| w[0] < w[1]), "by time: {out}");
        assert!(
            out.contains("2 ops merged across a section boundary"),
            "{out}"
        );
        let by_entries = out.split("Call sites by entries").nth(1).unwrap();
        assert!(
            by_entries
                .lines()
                .nth(4)
                .unwrap()
                .starts_with("| (no section) | float_add |"),
            "{by_entries}"
        );
        let mut none = String::new();
        let plain: Vec<OpInfo> = ops
            .iter()
            .map(|o| OpInfo {
                section: "",
                ..o.clone()
            })
            .collect();
        section_tables(&mut none, &plain, &spans, |c| c as f64);
        assert!(none.is_empty(), "no section, no table: {none}");
    }

    #[test]
    fn windows_cover_a_trace_and_fit_the_buffer() {
        let mut p = Profiler::new(ProfileOptions::default(), 0);
        let n = 500;
        p.know_trace(7, || {
            (
                (0..n)
                    .map(|_| OpInfo {
                        section: "",
                        sections_crossed: 0,
                        entries: 0,
                        label: "x",
                        what: "y",
                        units: 1,
                        bytes: OpBytes::default(),
                        unit_bytes: Vec::new(),
                        writes_unread: Vec::new(),
                        ..OpInfo::default()
                    })
                    .collect(),
                vec![9; n],
                true,
                Vec::new(),
            )
        });
        let mut seen = vec![false; n];
        let mut replays = 0;
        loop {
            let w = p.next_window(7);
            let (lo, hi) = ((w & 0xFFFF) as usize, (w >> 16) as usize);
            let first = if lo == 0 && seen.iter().all(|s| !s) {
                0
            } else {
                lo + 1
            };
            assert!(
                9 * (hi - lo) as u32 <= WINDOW_EVENTS,
                "window {lo}..{hi} overflows"
            );
            // Each op's barrier and the one before the first each write B a row.
            assert!(
                hi - lo <= tt_isa::dm::b_totals::ROWS as usize,
                "window {lo}..{hi} outruns B's rows"
            );
            for s in &mut seen[first..hi] {
                *s = true;
            }
            replays += 1;
            p.mailbox.pending = None;
            if hi == n {
                break;
            }
        }
        assert!(seen.iter().all(|&s| s), "every op covered");
        assert!(replays >= n * 9 / WINDOW_EVENTS as usize);
    }

    /// F3's ceiling: the writer waits whose writes the next op leaves alone, whole where any
    /// merged op does (the upper bound) and by the share that do (pro rata), on unit 0 and on the
    /// unit that arrives last (the least wait at the barrier).
    #[test]
    fn f3s_ceiling_counts_the_writer_waits_the_next_op_need_not_wait_for() {
        let info = |unread: Vec<(u16, [u16; 2])>| OpInfo {
            section: "",
            sections_crossed: 0,
            entries: 0,
            label: "x",
            what: "y",
            units: 2,
            bytes: OpBytes::default(),
            unit_bytes: Vec::new(),
            writes_unread: unread,
            ..OpInfo::default()
        };
        let unit = |unit, wait, writer| UnitTime {
            unit,
            work: 0,
            wait,
            push: 0,
            drain: 0,
            words: 0,
            writer,
            release: ReleasePhases::default(),
        };
        let t = TraceSamples {
            ops: vec![
                // Unit 0: one of two merged ops leaves its writes alone; unit 1 arrives last.
                info(vec![(0, [1, 2]), (1, [0, 1])]),
                // Unit 0 arrives last; both leave theirs alone.
                info(vec![(0, [1, 1]), (1, [1, 1])]),
            ],
            units: vec![
                vec![unit(0, 50, 40), unit(1, 0, 30)],
                vec![unit(0, 0, 20), unit(1, 9, 10)],
            ],
            ..TraceSamples::default()
        };
        let time = |writer| OpTime {
            span: 500,
            writer,
            ..OpTime::default()
        };
        let report = ProfileReport {
            ticks_per_us: 1.0,
            ..Default::default()
        };
        let mut out = String::new();
        report.f3_lines(&mut out, &t, &[Some(time(40)), Some(time(20))]);
        // Unit 0: 60 us in all, 40 + 20 an upper bound, 20 + 20 pro rata, of 1,000.
        assert!(
            out.contains("| 0 | 0.060 | 2 | 0.060 (6.0%) | 0.040 (4.0%) |"),
            "{out}"
        );
        // The last unit: op 0's is unit 1 (30, none left alone), op 1's unit 0 (20, all).
        assert!(
            out.contains("| last to arrive | 0.050 | 1 | 0.020 (2.0%) | 0.020 (2.0%) |"),
            "{out}"
        );
        assert!(
            out.contains("2 of 2 covered ops' footprints known"),
            "{out}"
        );
        // Unknown footprints: no lines.
        let mut none = String::new();
        let blind = TraceSamples {
            ops: vec![info(Vec::new())],
            ..TraceSamples::default()
        };
        report.f3_lines(&mut none, &blind, &[Some(time(40))]);
        assert!(none.is_empty());
    }

    /// A product whose `B` was read ahead shows none of it in its slowest unit's span,
    /// one that reads in its span shows its unit's rate over its own work, and an op that reads no
    /// `B` is no product.
    #[test]
    fn the_products_table_sets_a_units_reads_against_its_span() {
        let bytes = |read: u64, b: u64, ahead: u64| OpBytes {
            read,
            b,
            ahead,
            ..OpBytes::default()
        };
        let op = |what, b: u64, ahead: u64, per_unit: Vec<(u16, OpBytes)>| OpInfo {
            section: "",
            sections_crossed: 0,
            entries: 0,
            label: "float_matmul",
            what,
            units: 2,
            bytes: bytes(b, b, ahead),
            unit_bytes: per_unit,
            writes_unread: Vec::new(),
            ..OpInfo::default()
        };
        let unit = |unit, work, push| UnitTime {
            unit,
            work,
            wait: 0,
            push,
            drain: 1,
            words: 0,
            writer: 0,
            release: ReleasePhases::default(),
        };
        let t = TraceSamples {
            ops: vec![
                // `o`: 2 MB of `B`, all read ahead; unit 1 the slowest.
                op(
                    "ahead",
                    2_000_000,
                    2_000_000,
                    vec![
                        (0, bytes(1_000_000, 1_000_000, 1_000_000)),
                        (1, bytes(1_000_000, 1_000_000, 1_000_000)),
                    ],
                ),
                // `down`: 2 MB read in the span; unit 0 the slowest, 1 MB in 200 us.
                op(
                    "in span",
                    2_000_000,
                    0,
                    vec![
                        (0, bytes(1_000_000, 1_000_000, 0)),
                        (1, bytes(1_000_000, 1_000_000, 0)),
                    ],
                ),
                // A product whose reads were skipped: still a product, nothing read ahead.
                OpInfo {
                    section: "",
                    sections_crossed: 0,
                    entries: 0,
                    label: "float_matmul",
                    what: "matmul gather",
                    units: 2,
                    bytes: bytes(0, 0, 0),
                    unit_bytes: Vec::new(),
                    writes_unread: Vec::new(),
                    ..OpInfo::default()
                },
                // No `B`: not a product.
                OpInfo {
                    section: "",
                    sections_crossed: 0,
                    entries: 0,
                    label: "float_add",
                    what: "eltwise",
                    units: 2,
                    bytes: bytes(4096, 0, 0),
                    unit_bytes: Vec::new(),
                    writes_unread: Vec::new(),
                    ..OpInfo::default()
                },
            ],
            units: vec![
                vec![unit(0, 10, 4), unit(1, 12, 5)],
                vec![unit(0, 200, 150), unit(1, 100, 80)],
                vec![unit(0, 8, 6), unit(1, 7, 5)],
                vec![unit(0, 5, 0), unit(1, 5, 0)],
            ],
            ..TraceSamples::default()
        };
        let time = |span, barrier| OpTime {
            span,
            barrier,
            kernels: 3,
            control: 1,
            data: span - barrier - 4,
            ..OpTime::default()
        };
        let report = ProfileReport {
            ticks_per_us: 1.0,
            ..Default::default()
        };
        let mut out = String::new();
        report.products_table(
            &mut out,
            &t,
            &[
                Some(time(100, 20)),
                Some(time(250, 40)),
                Some(time(10, 1)),
                Some(time(9, 2)),
            ],
        );
        // 1 MB a unit over a 100 us span reads as 10 GB/s; the slowest unit read none of it there.
        assert!(
            out.contains(
                "| float_matmul | ahead | 1 | 2 | 1000.0 | 100% | 100.0 | 20.0 / 3.0 / 1.0 / 76.0 | \
                 10.0 | 12.0 | 5.0 | 1.0 | 0.0 | 0.0 | 12.0 |"
            ),
            "{out}"
        );
        // Read in the span: the slowest unit's 1 MB over its 200 us is 5 GB/s.
        assert!(
            out.contains(
                "| float_matmul | in span | 1 | 2 | 1000.0 | 0% | 250.0 | 40.0 / 3.0 / 1.0 / 206.0 | \
                 4.0 | 200.0 | 150.0 | 1.0 | 1000.0 | 5.0 | 200.0 |"
            ),
            "{out}"
        );
        assert!(
            out.contains(
                "| float_matmul | matmul gather | 1 | 2 | 0.0 | - | 10.0 | 1.0 / 3.0 / 1.0 / 5.0 | \
                 0.0 | 8.0 | 6.0 | 1.0 | 0.0 | 0.0 | 8.0 |"
            ),
            "{out}"
        );
        assert!(!out.contains("float_add"), "{out}");
        // The longest span first.
        assert!(out.find("in span").unwrap() < out.find("| ahead |").unwrap());
        // Nothing that reads a `B`: no table.
        let mut none = String::new();
        let small = TraceSamples {
            ops: vec![t.ops[3].clone()],
            units: vec![t.units[3].clone()],
            ..TraceSamples::default()
        };
        report.products_table(&mut none, &small, &[Some(time(9, 2))]);
        assert!(none.is_empty());
    }

    /// A profiler that knows trace 7: three ops of nine stamps, ending in barriers on unit 0.
    fn three_ops() -> Profiler {
        let mut p = Profiler::new(ProfileOptions::default(), 0);
        p.know_trace(7, || {
            (
                (0..3)
                    .map(|_| OpInfo {
                        section: "",
                        sections_crossed: 0,
                        entries: 0,
                        label: "x",
                        what: "y",
                        units: 2,
                        bytes: OpBytes::default(),
                        unit_bytes: Vec::new(),
                        writes_unread: Vec::new(),
                        ..OpInfo::default()
                    })
                    .collect(),
                vec![9; 3],
                true,
                Vec::new(),
            )
        });
        p
    }

    /// `replay()` on another unit, its replay list `extra` cycles longer.
    fn longer(extra: u64) -> Vec<TraceEvent> {
        let mut v = replay();
        v.last_mut().unwrap().cycles += extra;
        v
    }

    #[test]
    fn a_replays_wall_is_its_list_after_the_lists_before_it() {
        assert_eq!(replay_wall(&replay()), Some((100, 151)));
        assert_eq!(replay_wall(&[]), None);
        // A replay list that never ended (its unit stopped) has no wall.
        let mut open = replay();
        open.pop();
        assert_eq!(replay_wall(&open), None);
    }

    #[test]
    fn every_replay_is_recorded_with_its_wall_beside_its_spans() {
        let mut p = three_ops();
        assert_eq!(p.next_window(7), 3 << 16, "one window holds the trace");
        p.drained(&[replay(), longer(30)]);
        p.note_replay_host(replays::ReplayHost {
            host: std::time::Duration::from_micros(500),
            drain: std::time::Duration::from_micros(200),
            mover_bytes: 64,
            unit_records: [1, 2, 3],
            ..Default::default()
        });
        let t = &p.traces[&7];
        assert_eq!(t.replay_records[0].unit_records, [1, 2, 3]);
        assert_eq!(t.covered(), 3);
        let r = &t.replay_records[0];
        assert_eq!((r.lo, r.hi, r.estimated), (0, 3, 27));
        assert!(r.overflowed.is_empty());
        assert_eq!(
            (r.wall, r.lead, r.wall_max),
            (Some(151), Some(100), Some((1, 181)))
        );
        assert_eq!((r.ops, r.spans), (3, 150));
        assert!(r.spans <= r.wall.unwrap(), "spans lie within the wall");
        assert_eq!(
            (r.host_us, r.drain_us, r.restore_mover_bytes),
            (500.0, 200.0, 64)
        );
        let report = ProfileReport {
            ticks_per_us: 1.0,
            traces: p.traces.clone(),
            ..Default::default()
        };
        assert_eq!(report.replay_wall_us(7), Some(151.0));
        let s = report.summary(&|_| "T".into());
        assert!(s.contains("**151.0 us** on unit 0"), "{s}");
        assert!(s.contains("**1.0 us** is in no covered span"), "{s}");
        assert!(!s.contains("Ops no replay stamped"), "{s}");
        assert!(report.thin_coverage().is_empty(), "150 of 151 us");
        assert!(!s.contains("Warning"), "{s}");
        // The host's reading of the stamps back, said before anything else: 0.2 of 0.5 ms.
        let said = "## A profiled run's walls are not timings";
        assert!(s.find(said) < s.find("## Trace"), "{s}");
        assert!(
            s.contains("**0.2 ms** of its 0.5 ms from queueing to attribution (40%)"),
            "{s}"
        );
        assert!(s.contains("| T | 1 | 0.5 | 0.2 | 0.2 to 0.2 |"), "{s}");
        // Control: a run that read nothing back says nothing of it.
        let mut none = report.clone();
        for t in none.traces.values_mut() {
            t.replay_records.iter_mut().for_each(|r| r.drain_us = 0.0);
        }
        assert!(!none.summary(&|_| "T".into()).contains(said));
        let tsv = report.replays_tsv(&|_| "T".into());
        assert_eq!(tsv.lines().count(), 2, "{tsv}");
        let mut lines = tsv.lines();
        assert!(lines
            .next()
            .unwrap()
            .ends_with("\tunits_kept\tunits_moved\tunits_walked"));
        assert!(lines.next().unwrap().ends_with("\t1\t2\t3"), "{tsv}");
        assert!(
            tsv.lines().nth(1).unwrap().starts_with(
                "T\t0\t0\t3\t27\t\t151.000\t181.000\t1\t100.000\t3\t150.000\t64\t0\t500.0\t200.0"
            ),
            "{tsv}"
        );
    }

    /// An op whose stamps outrun a window by themselves is timed whole, by its barriers, in a bare
    /// window of its own; the op before a too-big one, or after it, is a bare lead. The summary
    /// names it and puts coverage first; ops.tsv marks its row `whole`.
    /// **Control:** ops that fit are windowed as before, flags clear.
    #[test]
    fn an_op_too_big_for_a_window_is_timed_whole_by_its_barriers() {
        use tt_isa::dm::{trace_window, TRACE_WINDOW_BARE as BARE, TRACE_WINDOW_LEAD_BARE as LEAD};
        let w = WINDOW_EVENTS;
        // Op 1 alone outruns a window; op 2 fits only with op 1 a bare lead.
        let stamps = [9, w, 9, 9];
        assert_eq!(
            window_at(&stamps, 0),
            Window {
                end: 1,
                lead_bare: false,
                bare: false
            }
        );
        assert_eq!(
            window_at(&stamps, 1),
            Window {
                end: 2,
                lead_bare: false,
                bare: true
            }
        );
        assert_eq!(
            window_at(&stamps, 2),
            Window {
                end: 4,
                lead_bare: true,
                bare: false
            }
        );
        assert_eq!(windows(&stamps, 0), 3);
        // Two ops that fit alone but not together: the second's lead is bare, not lost.
        assert_eq!(
            window_at(&[w - 20, w - 20], 1),
            Window {
                end: 2,
                lead_bare: true,
                bare: false
            }
        );
        assert!(outruns_a_window(w) && !outruns_a_window(w - BARE_STAMPS));
        // Control: small ops, one window, no flags.
        assert_eq!(
            window_at(&[9, 9, 9], 0),
            Window {
                end: 3,
                lead_bare: false,
                bare: false
            }
        );

        let mut p = three_ops();
        let t = p.traces.get_mut(&7).unwrap();
        t.stamps = vec![9, w, 9];
        t.ops[1].units_over = 2;
        let words: Vec<u32> = (0..3)
            .map(|_| {
                let word = p.next_window(7);
                p.mailbox.pending = None;
                word
            })
            .collect();
        assert_eq!(
            words.iter().map(|&x| trace_window(x)).collect::<Vec<_>>(),
            [(0, 1, 0), (0, 2, BARE), (1, 3, LEAD)]
        );
        // The bare window's replay, `lo` 0: op 0's barrier, then op 1's, and nothing of their
        // entries. Op 1's span alone is kept, apart from the stamped ops'.
        let bare = || {
            let mut v = vec![e(ev::LIST_BEGIN, 1, 0)];
            v.extend(entry(op::BARRIER, 1, 3));
            v.push(e(ev::LIST_END, 1, 4));
            v.push(e(ev::LIST_BEGIN, 1, 100));
            v.extend(entry(op::BARRIER, 141, 145));
            v.extend(entry(op::BARRIER, 201, 230));
            v.push(e(ev::LIST_END, 1, 251));
            v
        };
        p.next_window(7);
        p.mailbox.pending = None;
        p.next_window(7);
        p.drained(&[bare(), bare()]);
        let t = &p.traces[&7];
        assert_eq!(
            t.whole[1],
            [230 - 145],
            "op 1, from op 0's barrier to its own"
        );
        assert_eq!(t.bare_strays, 0, "barriers alone stamped");
        // The replay holds both spans it attributed, op 0's from its start and op 1's, within its
        // wall; one cycle more is told.
        let r = t.replay_records.last().unwrap();
        assert_eq!((r.ops, r.spans), (2, 145 - 100 + 230 - 145));
        assert!(spans_past_walls(&t.replay_records).is_empty());
        let mut forged = t.replay_records.clone();
        let last = forged.len() - 1;
        forged[last].spans = forged[last].wall.unwrap() + 1;
        assert_eq!(spans_past_walls(&forged), [last]);
        // Control: a replay that stamped every entry, read as a bare window and as a bare lead.
        assert_eq!(
            bare_strays(&replay(), true),
            3 * 2,
            "each op's launch and kernel wait"
        );
        assert_eq!(
            bare_strays(&replay(), false),
            2,
            "op 0's, up to its barrier"
        );
        assert!(t.samples.iter().all(Vec::is_empty), "nothing of its parts");
        assert_eq!(t.whole_medians(), [None, Some(85), None]);
        assert_eq!(t.covered_spans(), 85);
        let report = ProfileReport {
            ticks_per_us: 1.0,
            traces: p.traces.clone(),
            ..Default::default()
        };
        let s = report.summary(&|_| "T".into());
        let trace = &s[s.find("## Trace T").expect("the trace's section")..];
        assert!(
            trace.starts_with(
                "## Trace T\n\n**Covered: 1 of 3 ops (1 of them whole, by their barriers), 0.09 of \
                 0.15 ms a replay on the card.**"
            ),
            "{trace}"
        );
        assert!(
            s.contains("op 1 `x` (2 units, 928 stamps on the busiest): 85.0 us"),
            "{s}"
        );
        // Named beside the tables its stamps would have filled, not left as a blank there.
        assert!(
            s.contains(
                "**Not in the table above and the parts and kernel tables below: the ops whose \
                 stamps outran a window by themselves (1, 85.0 us a replay)"
            ) && s.contains("op 1 `x`, 85.0 us (928 stamps on its busiest unit,"),
            "{s}"
        );
        let tsv = report.tsv(&|_| "T".into());
        let rows: Vec<&str> = tsv.lines().skip(1).collect();
        assert_eq!(rows.len(), 1, "{tsv}");
        assert!(
            rows[0].starts_with("T\t1\tx\t") && rows[0].ends_with("\twhole"),
            "{tsv}"
        );
        assert!(tsv.lines().next().unwrap().ends_with("\ttimed"));
        // A window that starts timing at op 1 (`lo` 0, its lead bare) gives op 1 its own span,
        // not op 0's, timed from the replay's start. Control: the window from op 0.
        let mut p = three_ops();
        p.traces.get_mut(&7).unwrap().stamps = vec![w - 20, w - 20, 9];
        p.next_window(7);
        p.mailbox.pending = None;
        assert_eq!(trace_window(p.next_window(7)), (0, 3, LEAD));
        p.drained(&[bare(), bare()]);
        let t = &p.traces[&7];
        assert!(t.samples[0].is_empty());
        assert_eq!(
            t.samples[1].iter().map(|o| o.span).collect::<Vec<_>>(),
            [85]
        );
        let mut p = three_ops();
        p.traces.get_mut(&7).unwrap().stamps = vec![w - 20, w - 20, 9];
        assert_eq!(trace_window(p.next_window(7)), (0, 1, 0));
        p.drained(&[bare(), bare()]);
        assert_eq!(
            p.traces[&7].samples[0]
                .iter()
                .map(|o| o.span)
                .collect::<Vec<_>>(),
            [45]
        );
    }

    /// A window start (`TT_PROFILE_FROM`): the windows start at that op and wrap back to it, never
    /// to those before it, which the summary names as never stamped. By label or section, the
    /// first op that has it; a name no op has, or an index past the end, starts at the first.
    /// **Control:** without it, the windows wrap to op 0.
    #[test]
    fn windows_start_at_the_op_asked_for() {
        let ops: Vec<OpInfo> = ["embed", "attn", "mlp", "attn"]
            .iter()
            .map(|&label| OpInfo {
                label,
                section: if label == "mlp" { "layer.1" } else { "" },
                ..OpInfo::default()
            })
            .collect();
        assert_eq!(WindowFrom::Op(2).index(&ops), 2);
        assert_eq!(WindowFrom::Op(9).index(&ops), 0);
        assert_eq!(WindowFrom::Named("attn").index(&ops), 1);
        assert_eq!(WindowFrom::Named("layer.1").index(&ops), 2);
        assert_eq!(WindowFrom::Named("none").index(&ops), 0);
        let firsts = |from| {
            let options = ProfileOptions {
                from,
                ..ProfileOptions::default()
            };
            let mut p = Profiler::new(options, 0);
            let ops = ops.clone();
            // One op a window: each op's stamps fill one.
            p.know_trace(7, || (ops, vec![WINDOW_EVENTS - 4; 4], true, Vec::new()));
            let firsts: Vec<u32> = (0..4)
                .map(|_| {
                    let w = p.next_window(7);
                    p.mailbox.pending = None;
                    tt_isa::dm::trace_window(w).1
                })
                .collect();
            (firsts, p.traces[&7].windows())
        };
        assert_eq!(
            firsts(Some(WindowFrom::Named("attn"))),
            (vec![2, 3, 4, 2], 3)
        );
        assert_eq!(firsts(None), (vec![1, 2, 3, 4], 4), "the control");
        let mut out = String::new();
        let mut p = three_ops();
        p.traces.get_mut(&7).unwrap().from = 1;
        let r = p.report(0);
        r.left_out_line(&mut out, &r.traces[&7], "this table");
        assert!(
            out.contains("ops 0 to 0") && out.contains("op 1 `x`"),
            "{out}"
        );
        out.clear();
        let r = three_ops().report(0);
        r.left_out_line(&mut out, &r.traces[&7], "this table");
        assert!(out.is_empty(), "the control: {out}");
    }

    /// A profile that stopped after one window of three says so, with the replays it would take.
    /// **Control:** once every op is stamped, it says nothing.
    #[test]
    fn a_partial_profile_says_what_it_covers() {
        let mut p = three_ops();
        p.traces.get_mut(&7).unwrap().stamps = vec![WINDOW_EVENTS - 4, WINDOW_EVENTS, 9];
        assert_eq!(windows(&p.traces[&7].stamps, 0), 3);
        let seen: Vec<u32> = (0..3)
            .map(|_| {
                let w = p.next_window(7);
                p.mailbox.pending = None;
                tt_isa::dm::trace_window(w).1
            })
            .collect();
        assert_eq!(seen, [1, 2, 3], "the windows counted are the windows taken");
        p.next_window(7);
        p.drained(&[replay(), replay()]);
        // `replay` stamps all three ops, the window only the first.
        for ops in &mut p.traces.get_mut(&7).unwrap().samples[1..] {
            ops.clear();
        }
        let report = |p: &Profiler| ProfileReport {
            ticks_per_us: 1.0,
            traces: p.traces.clone(),
            ..Default::default()
        };
        let thin = report(&p).thin_coverage();
        assert_eq!(thin.len(), 1);
        assert_eq!(
            (thin[0].trace, thin[0].covered, thin[0].ops),
            (7, p.traces[&7].covered(), 3)
        );
        assert_eq!((thin[0].replays, thin[0].needed), (1, 3));
        assert!(thin[0].share < COVERED_SHARE, "{thin:?}");
        let s = report(&p).summary(&|_| "T".into());
        assert!(s.contains("**Warning: this profile covers"), "{s}");
        assert!(
            s.contains("1 replays were stamped and one pass takes 3"),
            "{s}"
        );
        let mut whole = three_ops();
        whole.next_window(7);
        whole.drained(&[replay(), replay()]);
        assert!(report(&whole).thin_coverage().is_empty());
    }

    /// The negative control: a replay whose stamps outran unit 0's buffer attributes nothing (its
    /// spans are timed there; its wall too, so only the longest other unit's is kept), and its ops
    /// are named with the unit that overflowed.
    #[test]
    fn an_overflowed_replays_time_shows_as_uncovered_and_its_ops_are_named() {
        let mut p = three_ops();
        p.next_window(7);
        p.overflowed(0);
        p.drained(&[Vec::new(), replay()]);
        let t = &p.traces[&7];
        assert_eq!((t.replays, t.overflowed, t.covered()), (1, 1, 0));
        let r = &t.replay_records[0];
        assert_eq!(r.overflowed, vec![0]);
        assert_eq!((r.wall, r.wall_max, r.ops), (None, Some((1, 151)), 0));
        let report = ProfileReport {
            ticks_per_us: 1.0,
            traces: p.traces.clone(),
            ..Default::default()
        };
        let s = report.summary(&|_| "T".into());
        assert!(s.contains("Ops no replay stamped (3)"), "{s}");
        assert!(
            s.contains("0 `x` (y, 9 stamps est., overflowed on unit 0)"),
            "{s}"
        );
        // The next replay starts clean: no overflow carried over.
        p.next_window(7);
        p.drained(&[replay(), replay()]);
        let t = &p.traces[&7];
        assert!(t.replay_records[1].overflowed.is_empty());
        assert_eq!(t.covered(), 3);
    }

    /// A replay whose stamps outran another unit's buffer (an op of more stamps there than a
    /// window holds, as a top-k's sort on two units) still gives its ops' spans from unit 0, where
    /// spans are timed, and nothing of the overflowed unit.
    #[test]
    fn a_replay_that_overflowed_on_another_unit_is_timed_on_unit_0() {
        let mut p = three_ops();
        p.next_window(7);
        p.overflowed(1);
        p.drained(&[replay(), Vec::new()]);
        let t = &p.traces[&7];
        assert_eq!((t.replays, t.overflowed, t.spans_only), (1, 1, 1));
        assert_eq!(t.covered(), 3);
        let r = &t.replay_records[0];
        assert_eq!(r.overflowed, vec![1]);
        assert_eq!((r.wall, r.ops), (Some(151), 3));
        assert!(
            t.units.iter().all(Vec::is_empty),
            "no unit's work from a partial replay"
        );
        let report = ProfileReport {
            ticks_per_us: 1.0,
            traces: p.traces.clone(),
            ..Default::default()
        };
        let s = report.summary(&|_| "T".into());
        assert!(
            s.contains("(1 overflowed, 1 of them timed on unit 0 alone)"),
            "{s}"
        );
        assert!(!s.contains("Ops no replay stamped"), "{s}");
    }
}
