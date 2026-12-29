//! Each unit's arrival at an op's barrier and its release: how uneven the units were, and what a
//! release was made of.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use tt_device::trace::TraceEvent;
use tt_isa::dm::op;

use super::attribute::mover;
use super::bytes::{OpBytes, CHANNELS};
use super::op_tables::{words_pushed, CARD_READ_GBPS};
use super::samples::TraceSamples;
use super::{gbps, median, ProfileReport};
use crate::profile::Event;

#[cfg(doc)]
use super::{quantile, Detail, OpInfo, OpTime};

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

impl ProfileReport {
    /// A trace's units against each other, by label: per op, each unit's median work (from its
    /// previous barrier's release to its arrival at the op's), the fastest, the median and the
    /// slowest unit's summed over the label's ops, and the units slowest most often.
    pub(super) fn skew_table(&self, out: &mut String, t: &TraceSamples) {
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
}
