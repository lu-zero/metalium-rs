//! Core B's stamps attributed to ops: each op's span, split by the kind of entry it was spent in.

use std::collections::BTreeMap;

use tt_device::trace::TraceEvent;
use tt_isa::dm::op;
use tt_isa::mailbox::trace as ev;

use super::options::Detail;
use crate::profile::{Event, RoleTotal};

#[cfg(doc)]
use super::{breakdown, ProfileOptions};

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

/// The sums of core B's rows that hold its entries' own time (`tt_isa::dm::b_totals::ENTRIES` to
/// `CYCLES`).
pub const TIMED: usize = tt_isa::dm::b_totals::CYCLES - tt_isa::dm::b_totals::ENTRIES;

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

pub(super) fn mover(e: &TraceEvent) -> Option<(Event, u64)> {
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
