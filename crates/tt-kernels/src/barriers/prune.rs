//! Taking the unneeded barriers out of a capture.

use std::collections::{BTreeMap, BTreeSet};

use tt_isa::dm::op;

use crate::trace::Capture;

use super::{Analysis, Class, PRUNE_ALL, UNORDERED};

/// The barriers [`analyse`] found unneeded, as `keep` (one per op: is the barrier after it kept?
/// the last op's always is). With [`probe_prune_every_barrier`] on (a negative control), every
/// barrier but the last is dropped, needed or not.
///
/// [`analyse`]: super::analyse
/// [`probe_prune_every_barrier`]: super::probe_prune_every_barrier
pub(crate) fn keep_from(a: &Analysis) -> Vec<bool> {
    let all = PRUNE_ALL.load(std::sync::atomic::Ordering::Relaxed);
    let unordered = UNORDERED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let free = |k: usize| a.ops.get(k).is_some_and(|op| unordered.contains(&op.0));
    let n = a.ops.len();
    (0..n)
        .map(|k| {
            k + 1 == n || (!all && a.classes[k] != Class::Unneeded && !free(k) && !free(k + 1))
        })
        .collect()
}

/// Labels of merged ops ("a + b"), interned: an `OpRecord` names its op by a `&'static str`.
fn intern(s: String) -> &'static str {
    static NAMES: std::sync::Mutex<BTreeSet<&'static str>> = std::sync::Mutex::new(BTreeSet::new());
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&n) = names.get(s.as_str()) {
        return n;
    }
    let n: &'static str = Box::leak(s.into_boxed_str());
    names.insert(n);
    n
}

/// What [`prune`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pruned {
    /// Ops before, and after merging the runs between kept barriers.
    pub ops: [usize; 2],
    /// Arrivals a replay adds, before and after.
    pub arrivals: [u32; 2],
    /// `BARRIER` entries removed from the streams.
    pub entries: usize,
}

/// Drop the barriers `keep` does not keep from capture `c`'s streams (`docs/guide/traced-execution.md`).
/// The ops between two kept barriers become one op (a run): every unit that ran any of
/// them arrives once, after its last, at the run's barrier; its earlier arrivals in the run go. A
/// wait-only entry waits for the last kept barrier at or before the one it waited for (none: it
/// goes), and stands for the runs since the unit's last count; one that stands for none goes. The
/// cumulative targets, the trace's arrivals, the ops' stream ranges, the `PAIR_CALL` positions and
/// the lists read ahead follow. Nothing changes unless every check holds: each arrival's target is
/// its op's, each wait's names an op's, no wait waits for a run its unit has still to arrive at,
/// and every unit's count ends at the number of runs.
/// A kept barrier in a rewritten unit stream: an arrival, or a wait standing
/// for the runs up to its target. `at` is the record's index in `out`.
enum Mark {
    Arrival { at: usize, run: usize },
    Wait { at: usize, run: usize },
}

impl Mark {
    fn arrival(at: usize, run: usize) -> Self {
        Self::Arrival { at, run }
    }

    fn wait(at: usize, run: usize) -> Self {
        Self::Wait { at, run }
    }

    fn at(&self) -> usize {
        match self {
            Self::Arrival { at, .. } | Self::Wait { at, .. } => *at,
        }
    }

    fn run(&self) -> usize {
        match self {
            Self::Arrival { run, .. } | Self::Wait { run, .. } => *run,
        }
    }
}

pub(crate) fn prune(c: &mut Capture, keep: &[bool]) -> Result<Pruned, String> {
    let n = c.ops.len();
    if n == 0 || keep.len() != n || !keep[n - 1] {
        return Err("no ops, or the last barrier not kept".into());
    }
    if c.ops.iter().any(|o| !o.barrier) {
        return Err("an op without a barrier".into());
    }
    let is_barrier = |e: &[u32; 8]| e[0] == op::BARRIER;
    let arrival = |e: &[u32; 8]| is_barrier(e) && e[4] == 0;
    // Each op's arrivals, from the streams: the units with an arrival in its range.
    let mut arrivals: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (k, o) in c.ops.iter().enumerate() {
        for (u, r) in o.entries.iter().enumerate() {
            let stream = &c.units[u].stream;
            let found = r.clone().filter(|&i| arrival(&stream[i])).count();
            match found {
                0 => {}
                1 => arrivals[k].push(u),
                _ => return Err(format!("op {k}: unit {u} arrives twice")),
            }
        }
        if arrivals[k].is_empty() {
            return Err(format!("op {k}: no unit arrives"));
        }
    }
    let mut target = Vec::with_capacity(n);
    let mut sum = 0u32;
    for a in &arrivals {
        sum += a.len() as u32;
        target.push(sum);
    }
    if sum != c.barriers {
        return Err(format!(
            "{sum} arrivals in the streams, {} counted",
            c.barriers
        ));
    }
    let op_of = |t: u32| target.binary_search(&t).ok();
    // Runs.
    let mut run = Vec::with_capacity(n);
    let mut g = 0usize;
    for &kept in keep {
        run.push(g);
        g += kept as usize;
    }
    let runs = g;
    let mut run_units: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); runs];
    // Each unit's last op with an arrival, per run.
    let mut last_in_run: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for (k, a) in arrivals.iter().enumerate() {
        for &u in a {
            run_units[run[k]].insert(u);
            last_in_run.insert((u, run[k]), k);
        }
    }
    let mut new_target = Vec::with_capacity(runs);
    let mut sum = 0u32;
    for us in &run_units {
        sum += us.len() as u32;
        new_target.push(sum);
    }
    let new_arrivals = sum;
    // The kept barrier at or before op `b`'s: its run.
    let kept_at_or_before = |b: usize| -> Option<usize> {
        if keep[b] {
            Some(run[b])
        } else {
            run[b].checked_sub(1)
        }
    };
    // Each op's owner on each unit, to tell which op an arrival belongs to.
    let mut streams: Vec<Vec<[u32; 8]>> = Vec::with_capacity(c.units.len());
    let mut maps: Vec<Vec<usize>> = Vec::with_capacity(c.units.len());
    let mut removed = 0usize;
    for (u, uc) in c.units.iter().enumerate() {
        let mut owner: Vec<Option<usize>> = vec![None; uc.stream.len()];
        for (k, o) in c.ops.iter().enumerate() {
            for i in o.entries[u].clone() {
                owner[i] = Some(k);
            }
        }
        let mut out = Vec::with_capacity(uc.stream.len());
        let mut map = Vec::with_capacity(uc.stream.len() + 1);
        // Each wait kept so far, and each arrival, with its index in `out`.
        let mut marks: Vec<Mark> = Vec::new();
        let mut i = 0;
        while i < uc.stream.len() {
            let e = uc.stream[i];
            let len = tt_isa::dm::entry_span(e);
            map.push(out.len());
            if is_barrier(&e) {
                if e[4] == 0 {
                    let k =
                        owner[i].ok_or_else(|| format!("unit {u}: an arrival outside every op"))?;
                    if target[k] != e[1] {
                        return Err(format!(
                            "unit {u}, op {k}: arrival target {} is not {}",
                            e[1], target[k]
                        ));
                    }
                    if last_in_run.get(&(u, run[k])) == Some(&k) {
                        let mut a = e;
                        a[1] = new_target[run[k]];
                        marks.push(Mark::arrival(out.len(), run[k]));
                        out.push(a);
                    } else {
                        removed += 1;
                    }
                } else {
                    let b = op_of(e[1])
                        .ok_or_else(|| format!("unit {u}: a wait for {}, no op's target", e[1]))?;
                    match kept_at_or_before(b) {
                        Some(h) => {
                            let mut w = e;
                            w[1] = new_target[h];
                            marks.push(Mark::wait(out.len(), h));
                            out.push(w);
                        }
                        None => removed += 1,
                    }
                }
            } else {
                let at = out.len();
                let end = (i + len).min(uc.stream.len());
                out.extend_from_slice(&uc.stream[i..end]);
                for j in 1..end - i {
                    map.push(at + j);
                }
            }
            i += len;
        }
        map.push(out.len());
        // No wait for a run the unit arrives at later; counts: arrivals one, waits what they stand for.
        let mut accounted = 0u32;
        let mut drop = BTreeSet::new();
        // Each mark's next arrival's run, found once from the end (a search forward from every
        // wait grew with the square of a unit's marks).
        let mut next_arrival: Vec<Option<usize>> = vec![None; marks.len()];
        let mut seen = None;
        for (m, mark) in marks.iter().enumerate().rev() {
            next_arrival[m] = seen;
            if matches!(mark, Mark::Arrival { .. }) {
                seen = Some(mark.run());
            }
        }
        for (m, mark) in marks.iter().enumerate() {
            let at = mark.at();
            let h = mark.run();
            if matches!(mark, Mark::Arrival { .. }) {
                if (h as u32) < accounted {
                    return Err(format!(
                        "unit {u}: arrives at run {h} after counting {accounted}"
                    ));
                }
                if h as u32 != accounted {
                    return Err(format!(
                        "unit {u}: arrives at run {h} with {accounted} counted, no wait between"
                    ));
                }
                accounted = h as u32 + 1;
            } else {
                if let Some(later) = next_arrival[m] {
                    if h >= later {
                        return Err(format!(
                            "unit {u}: waits for run {h} before arriving at run {later}"
                        ));
                    }
                }
                let stands = (h as u32 + 1).saturating_sub(accounted);
                if stands == 0 {
                    drop.insert(at);
                } else {
                    out[at][tt_isa::dm::BARRIER_STANDS_FOR] = stands;
                    accounted = h as u32 + 1;
                }
            }
        }
        if !uc.stream.is_empty() && accounted as usize != runs {
            return Err(format!("unit {u}: counts {accounted} runs of {runs}"));
        }
        // Drop the waits that stand for nothing, and shift the map past them.
        if !drop.is_empty() {
            removed += drop.len();
            let mut shift = vec![0usize; out.len() + 1];
            let mut kept = Vec::with_capacity(out.len());
            for (j, e) in out.iter().enumerate() {
                shift[j] = kept.len();
                if !drop.contains(&j) {
                    kept.push(*e);
                }
            }
            shift[out.len()] = kept.len();
            for m in map.iter_mut() {
                *m = shift[*m];
            }
            out = kept;
        }
        streams.push(out);
        maps.push(map);
    }
    // Every check held: rewrite.
    let remap = |map: &Vec<usize>, r: &std::ops::Range<usize>| map[r.start]..map[r.end];
    // Each run's label and list name, joined once ("a + b + c"): joined an op at a time, each
    // step's string was interned and kept, growing with the square of a run's length.
    let mut joined: Vec<(Vec<&'static str>, Vec<&'static str>)> = vec![Default::default(); runs];
    for (k, o) in c.ops.iter().enumerate() {
        joined[run[k]].0.push(o.label);
        joined[run[k]].1.push(o.what);
    }
    let names: Vec<(&'static str, &'static str)> = joined
        .into_iter()
        .map(|(labels, whats)| match labels.len() {
            1 => (labels[0], whats[0]),
            _ => (intern(labels.join(" + ")), intern(whats.join(" + "))),
        })
        .collect();
    let mut merged: Vec<crate::trace::OpRecord> = Vec::with_capacity(runs);
    for (k, o) in c.ops.iter().enumerate() {
        let mut o = o.clone();
        for (u, r) in o.entries.iter_mut().enumerate() {
            *r = remap(&maps[u], r);
        }
        for (u, r) in o.ahead.iter_mut() {
            *r = remap(&maps[*u], r);
        }
        for (_, t) in o.ahead_waits.iter_mut() {
            if let Some(h) = op_of(*t).and_then(kept_at_or_before) {
                *t = new_target[h];
            }
        }
        if k > 0 && run[k] == run[k - 1] {
            let m = merged.last_mut().expect("a run's first op");
            (m.label, m.what) = names[run[k]];
            // The run keeps its first op's section; each op from another one is a crossing.
            m.sections_crossed += o.sections_crossed + u32::from(o.section != c.ops[k - 1].section);
            for (r, s) in m.entries.iter_mut().zip(&o.entries) {
                if r.start >= r.end {
                    *r = s.clone();
                } else if s.start < s.end {
                    *r = r.start.min(s.start)..r.end.max(s.end);
                }
            }
            m.ahead.extend(o.ahead);
            m.ahead_waits.extend(o.ahead_waits);
            m.l1_top = m.l1_top.max(o.l1_top);
            m.l1_need = m.l1_need.max(o.l1_need);
            m.allocs = m.allocs.max(o.allocs);
            m.cost.add(&o.cost);
            m.programs.extend(o.programs);
            m.products.extend(o.products);
            for (u, [free, of]) in o.writes_unread {
                match m.writes_unread.iter_mut().find(|(v, _)| *v == u) {
                    Some((_, c)) => {
                        c[0] += free;
                        c[1] += of;
                    }
                    None => m.writes_unread.push((u, [free, of])),
                }
            }
        } else {
            merged.push(o);
        }
    }
    for (uc, (stream, map)) in c.units.iter_mut().zip(streams.into_iter().zip(&maps)) {
        for p in uc.pair_calls.iter_mut() {
            *p = map[*p];
        }
        uc.stream = stream;
        uc.barriers_accounted = runs as u32;
    }
    let out = Pruned {
        ops: [n, runs],
        arrivals: [c.barriers, new_arrivals],
        entries: removed,
    };
    c.ops = merged;
    c.barriers = new_arrivals;
    c.barrier_ops = runs as u32;
    Ok(out)
}
