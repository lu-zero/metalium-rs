//! The card's GDDR reads over a replay: every unit's read marks put on unit 0's clock.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use tt_device::trace::TraceEvent;
use tt_isa::dm::op;

use super::attribute::{mover, OpTime};
use super::barriers::UnitBarrier;
use super::bytes::{CHANNELS, PORTS};
use super::op_tables::CARD_READ_GBPS;
use super::samples::{OpInfo, TraceSamples};
use super::{gbps, ProfileReport};
use crate::profile::Event;

#[cfg(doc)]
use super::{attribute_replay, unit_times};

/// The `READ_BYTES` marks a prefetch `GATHER` (`tt_isa::dm::record::GATHER_PREFETCH`) stamps: when
/// it is queued and when its last read is issued, which may be under a later op.
pub const PREFETCH_MARKS: u32 = 2;

/// Parts of an op's span the card's read rate is told in ([`TraceSamples::reads`]).
pub const READ_BINS: usize = 8;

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

impl ProfileReport {
    /// A trace's GDDR reads card-wide over its replays ([`TraceSamples::reads`]): in all, how long
    /// the card read at what share of [`CARD_READ_GBPS`] (each op's span in [`READ_BINS`] parts),
    /// and by label, against what the label's ops read in their own spans.
    pub(super) fn reads_table(
        &self,
        out: &mut String,
        t: &TraceSamples,
        medians: &[Option<OpTime>],
    ) {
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
    pub(super) fn tail_slack(r: &ReadBins, i: usize, part: f64) -> f64 {
        if r.working[i] >= r.working[0] {
            return 0.0;
        }
        part * (1.0 - gbps(r.all[i], part) / CARD_READ_GBPS).max(0.0)
    }

    /// A trace's product tails ([`ReadBins`]): by label, the GDDR rate in eighths of the span split
    /// into the op's own units and units reading ahead, its own units still at work, and the
    /// capacity unused while some of them wait at its barrier ([`ProfileReport::tail_slack`]).
    /// Their sum is an upper bound on what starting freed units' reads early could save (H4).
    pub(super) fn tails_table(
        &self,
        out: &mut String,
        t: &TraceSamples,
        medians: &[Option<OpTime>],
    ) {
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
}
