//! What a profile covers: the ops no window timed, and its spans beside the replays' own walls.

use std::fmt::Write as _;

use super::samples::{ReplayRecord, TraceSamples};
use super::windows::{window_events, windows};
use super::{median, replays, ProfileReport};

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

impl ProfileReport {
    /// The ops timed whole by their barriers ([`TraceSamples::whole_medians`]): their stamps outran a
    /// window by themselves, so no table built from an op's stamps holds them. Said beside such a
    /// table (`what`), so a short table or a blank column is not read as an op that took nothing.
    pub(super) fn left_out_line(&self, out: &mut String, t: &TraceSamples, what: &str) {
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
    pub(super) fn coverage_lines(&self, out: &mut String, t: &TraceSamples, covered: u64) {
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
    pub(super) fn readback_lines(&self, out: &mut String, name: &dyn Fn(u64) -> String) {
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
    pub(super) fn wall_lines(&self, out: &mut String, t: &TraceSamples, covered: u64) {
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
