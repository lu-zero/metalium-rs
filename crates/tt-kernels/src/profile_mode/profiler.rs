//! The recorder: what a session tells it before each run and the stamps it drains after.

use std::collections::BTreeMap;

use tt_device::trace::TraceEvent;

use super::attribute::{attribute_eager, attribute_entries, attribute_replay, EntryCosts};
use super::barriers::{unit_times, ReleaseSample, UnitBarrier, UnitTime};
use super::nc::NcCounts;
use super::options::{Detail, ProfileOptions};
use super::reads::{card_reads, unit_reads, UnitReads};
use super::samples::{replay_wall, EagerSample, OpInfo, ReplayRecord, TraceSamples};
use super::windows::{bare_strays, window_at, Window, PROBE_WINDOW_UNFLAGGED};
use super::{replays, waits, ProfileReport};

#[cfg(doc)]
use super::CounterTable;

/// What the profile is waiting to attribute when the next drain comes.
#[derive(Clone, Copy, Debug)]
pub(super) enum Pending {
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
pub(super) struct Mailbox {
    /// The eager op or replay the next drain attributes.
    pub(super) pending: Option<Pending>,
    /// The units whose stamps since the last attribution outran their buffer.
    overflow: Vec<u16>,
}

/// The profile mode's state in a session: see the module documentation.
#[derive(Debug)]
pub struct Profiler {
    pub options: ProfileOptions,
    eager: Vec<EagerSample>,
    /// Eager ops whose stamps outran a unit's buffer, by label: not attributed.
    eager_overflowed: BTreeMap<&'static str, u32>,
    /// The pending attribution and the units whose stamps outran their buffer for it.
    pub(super) mailbox: Mailbox,
    /// B's rows since the last attribution, by unit ([`waits`]).
    rows: Vec<waits::UnitRows>,
    pub(super) traces: BTreeMap<u64, TraceSamples>,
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
