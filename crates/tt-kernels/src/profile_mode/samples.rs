//! What a profile keeps of each op and replay, and its medians.

use std::collections::BTreeMap;

use tt_device::trace::TraceEvent;

use super::attribute::{mover, EntryCosts, OpTime};
use super::barriers::{ReleaseSample, UnitBarrier, UnitMedian, UnitTime};
use super::bytes::{OpBytes, Reuse};
use super::nc::NcCounts;
use super::pipes::{unit_pipes, PipeSample, PipeStats, UnitBatches, DROP_REASONS};
use super::reads::{ReadBins, READ_BINS};
use super::windows::windows;
use super::{entries, median, pairs, quantile, replays, traffic, waits};
use crate::profile::Event;

#[cfg(doc)]
use super::{
    attribute_entries, card_reads, outruns_a_window, probe_window_unflagged, Detail,
    ProfileOptions, UnitPipes,
};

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
    pub(super) unit_barriers: Vec<Vec<UnitBarrier>>,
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
    pub(super) stamps: Vec<u32>,
    /// The first op of the next replay's window.
    pub(super) cursor: usize,
    /// The op its windows start at and wrap back to ([`ProfileOptions::from`]); those before it
    /// are not stamped.
    pub from: usize,
    /// Its ops end in barriers on unit 0, so a replay can be split into ops.
    pub(super) segmented: bool,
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
    pub(super) fn pipelines(&mut self, units: &[Vec<TraceEvent>], lo: u32, hi: u32) {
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
