//! The analysis in its first, slow form.

use super::access::{accesses, Access, Space};
use super::Class;
use crate::trace::Capture;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use tt_isa::dm::op;

/// What the reference found: [`super::Analysis`]'s fields, every op's dependencies whole.
#[derive(Debug)]
pub(crate) struct Reference {
    pub(crate) ops: Vec<(&'static str, &'static str, Vec<u16>)>,
    pub(crate) deps: Vec<BTreeMap<u16, BTreeMap<u16, u32>>>,
    pub(crate) classes: Vec<Class>,
    pub(crate) unknown: u64,
    pub(crate) unseen: Vec<(usize, crate::graph::TensorId)>,
    pub(crate) unread: Vec<BTreeMap<u16, bool>>,
}

/// A segment of an address space: the last writer and each unit's latest reader since.
#[derive(Clone, Debug, Default)]
struct Seg {
    end: u64,
    writer: Option<(u16, u32)>,
    readers: Vec<(u16, u32)>,
}

/// Per space, segments by start; only the ranges some op writes are tracked (a range nothing
/// writes orders nothing).
#[derive(Default)]
struct Memory {
    spaces: HashMap<Space, BTreeMap<u64, Seg>>,
}

impl Memory {
    /// Split so that a segment starts at `at`, if one covers it.
    fn split(map: &mut BTreeMap<u64, Seg>, at: u64) {
        let Some((&start, seg)) = map.range(..at).next_back() else {
            return;
        };
        if seg.end > at {
            let right = seg.clone();
            map.get_mut(&start).unwrap().end = at;
            map.insert(at, right);
        }
    }

    /// Op `k` on unit `u` touches `lo..hi`: the other units' earlier ops it must follow go to
    /// `deps`; with `apply`, the access is recorded instead (after every unit of the op has found
    /// its dependencies: an op's units run together, and none follows another's share of it).
    fn touch(
        &mut self,
        space: Space,
        range: std::ops::Range<u64>,
        write: bool,
        (u, k): (u16, u32),
        deps: &mut BTreeMap<u16, u32>,
        apply: bool,
    ) {
        let (lo, hi) = (range.start, range.end);
        let Some(map) = self.spaces.get_mut(&space) else {
            return;
        };
        Self::split(map, lo);
        Self::split(map, hi);
        let mut need = |p: u16, j: u32| {
            if p != u {
                let e = deps.entry(p).or_insert(j);
                *e = (*e).max(j);
            }
        };
        for (_, seg) in map.range_mut(lo..hi) {
            if !apply {
                if let Some((p, j)) = seg.writer {
                    need(p, j);
                }
                if write {
                    for &(p, j) in &seg.readers {
                        need(p, j);
                    }
                }
                continue;
            }
            if write {
                seg.writer = Some((u, k));
                seg.readers.clear();
            } else {
                match seg.readers.iter_mut().find(|r| r.0 == u) {
                    Some(r) => r.1 = k,
                    None => seg.readers.push((u, k)),
                }
            }
        }
    }
}

/// The footprint of the stream range `range` of a captured unit `uc`, its pair calls' sections
/// expanded as the mover expands them.
fn range_accesses(
    uc: &crate::trace::UnitCapture,
    range: std::ops::Range<usize>,
    coords: &[(u8, u8)],
    out: &mut Vec<Access>,
) {
    let stream = &uc.stream[range.clone()];
    let mut i = 0;
    while i < stream.len() {
        if stream[i][0] == op::PAIR_CALL {
            match uc.pair_calls.iter().position(|&at| at == range.start + i) {
                Some(p) => {
                    for section in uc.pending_sections.iter().skip(2 * p).take(2) {
                        accesses(section, coords, out);
                    }
                }
                None => out.push(Access::Unknown),
            }
            i += 1;
            continue;
        }
        let n = tt_isa::dm::entry_span(stream[i]);
        accesses(&stream[i..(i + n).min(stream.len())], coords, out);
        i += n;
    }
}

/// Whether any of `accs` moves GDDR within one of `gddr`'s `(channel, base, bytes)` extents.
fn reaches(accs: &[Access], gddr: &[(u8, u64, u64)]) -> bool {
    accs.iter().any(|a| match *a {
        Access::Range {
            space: Space::Gddr(ch),
            lo,
            hi,
            ..
        } => gddr
            .iter()
            .any(|&(c, base, bytes)| c == ch && lo < base + bytes && base < hi),
        _ => false,
    })
}

/// The tensors op `rec` declares that none of its moves `per` reaches, less those in `skip`
/// (moved into L1 by a residency plan) and those declared with no extents.
fn unseen_tensors(
    rec: &crate::trace::OpRecord,
    per: &BTreeMap<u16, Vec<Access>>,
    skip: &BTreeSet<crate::graph::TensorId>,
) -> Vec<crate::graph::TensorId> {
    let moves: Vec<Access> = per.values().flatten().copied().collect();
    let mut out: Vec<crate::graph::TensorId> = Vec::new();
    for d in rec.desc.reads.iter().chain(&rec.desc.writes) {
        if d.gddr.is_empty() || skip.contains(&d.id) || out.contains(&d.id) {
            continue;
        }
        if !reaches(&moves, &d.gddr) {
            out.push(d.id);
        }
    }
    out
}

/// The dependencies and barrier classes of capture `c`, whose units are at `coords`. `in_l1`
/// names the tensors a planned capture's residency plan moved into L1, whose declarations are not
/// checked against the moves (the moves now name L1).
pub(crate) fn analyse(
    c: &Capture,
    coords: &[(u8, u8)],
    in_l1: &BTreeSet<crate::graph::TensorId>,
) -> Reference {
    let check_declared = !super::IGNORE_DECLARED.load(std::sync::atomic::Ordering::Relaxed);
    let mut unseen = Vec::new();
    // Each (op, unit)'s footprint.
    let mut feet: Vec<BTreeMap<u16, Vec<Access>>> = Vec::with_capacity(c.ops.len());
    let mut ops = Vec::with_capacity(c.ops.len());
    let mut unknown = 0u64;
    for rec in &c.ops {
        let mut per: BTreeMap<u16, Vec<Access>> = BTreeMap::new();
        let mut units = Vec::new();
        for (u, (uc, range)) in c.units.iter().zip(&rec.entries).enumerate() {
            if range.is_empty() {
                continue;
            }
            units.push(u as u16);
            range_accesses(uc, range.clone(), coords, per.entry(u as u16).or_default());
        }
        for (u, r) in &rec.ahead {
            if !rec.entries[*u].contains(&r.start) {
                let out = per.entry(*u as u16).or_default();
                accesses(&c.units[*u].stream[r.clone()], coords, out);
            }
        }
        unknown += per
            .values()
            .flatten()
            .filter(|a| !matches!(a, Access::Range { .. }))
            .count() as u64;
        // A tensor it declares that none of its moves reaches: something the streams do not show
        // moves it, so the op orders against every unit, both ways.
        if check_declared && !per.is_empty() {
            let missed = unseen_tensors(rec, &per, in_l1);
            if !missed.is_empty() {
                for accs in per.values_mut() {
                    accs.push(Access::Unknown);
                }
                let k = ops.len();
                unseen.extend(missed.into_iter().map(|t| (k, t)));
            }
        }
        feet.push(per);
        ops.push((rec.label, rec.what, units));
    }
    // What is written anywhere: only those ranges are tracked.
    let mut memory = Memory::default();
    for per in &feet {
        for a in per.values().flatten() {
            if let Access::Range {
                space,
                lo,
                hi,
                write: true,
            } = *a
            {
                let map = memory.spaces.entry(space).or_default();
                Memory::split(map, lo);
                Memory::split(map, hi);
                // Fill the gaps in `lo..hi` with fresh segments.
                let mut at = lo;
                let starts: Vec<(u64, u64)> = map.range(lo..hi).map(|(&s, g)| (s, g.end)).collect();
                for (s, e) in starts {
                    if s > at {
                        map.insert(
                            at,
                            Seg {
                                end: s,
                                ..Seg::default()
                            },
                        );
                    }
                    at = at.max(e);
                }
                if at < hi {
                    map.insert(
                        at,
                        Seg {
                            end: hi,
                            ..Seg::default()
                        },
                    );
                }
            }
        }
    }
    // The latest op each unit ran so far: what "everything" means for an unplaced move.
    let mut latest: BTreeMap<u16, u32> = BTreeMap::new();
    // The ops since an unplaced move, which every later access must follow.
    let mut deps_all: Vec<BTreeMap<u16, BTreeMap<u16, u32>>> = Vec::with_capacity(feet.len());
    let mut last_unknown: Option<BTreeMap<u16, u32>> = None;
    for (k, per) in feet.iter().enumerate() {
        let k32 = k as u32;
        let mut op_deps: BTreeMap<u16, BTreeMap<u16, u32>> = BTreeMap::new();
        for (&u, accs) in per {
            let mut d: BTreeMap<u16, u32> = BTreeMap::new();
            let add = |d: &mut BTreeMap<u16, u32>, from: &BTreeMap<u16, u32>| {
                for (&p, &j) in from {
                    if p != u {
                        let e = d.entry(p).or_insert(j);
                        *e = (*e).max(j);
                    }
                }
            };
            if let Some(all) = &last_unknown {
                add(&mut d, all);
            }
            for a in accs {
                match *a {
                    Access::Range {
                        space,
                        lo,
                        hi,
                        write,
                    } => {
                        memory.touch(space, lo..hi, write, (u, k32), &mut d, false);
                    }
                    Access::Unknown => {
                        add(&mut d, &latest.clone());
                    }
                }
            }
            op_deps.insert(u, d);
        }
        let mut unknown_floor: Option<BTreeMap<u16, u32>> = None;
        for (&u, accs) in per {
            let mut none = BTreeMap::new();
            for a in accs {
                if let Access::Range {
                    space,
                    lo,
                    hi,
                    write,
                } = *a
                {
                    memory.touch(space, lo..hi, write, (u, k32), &mut none, true);
                }
            }
            if accs.iter().any(|a| matches!(a, Access::Unknown)) {
                unknown_floor
                    .get_or_insert_with(|| latest.clone())
                    .insert(u, k32);
            }
        }
        if let Some(all) = unknown_floor {
            last_unknown = Some(all);
        }
        for &u in per.keys() {
            latest.insert(u, k32);
        }
        deps_all.push(op_deps);
    }
    // Keep barriers greedily: op `k` joins the run since the last kept barrier unless one of its
    // units depends on another unit's op in that run.
    let mut classes = Vec::with_capacity(feet.len().saturating_sub(1));
    let mut start = 0u32;
    for (k, deps) in deps_all.iter().enumerate().skip(1) {
        let since: BTreeSet<u16> = feet[start as usize..k]
            .iter()
            .flat_map(|p| p.keys().copied())
            .collect();
        let needs = deps.values().any(|d| d.values().any(|&j| j >= start));
        if !needs {
            classes.push(Class::Unneeded);
            continue;
        }
        let full = deps.iter().any(|(u, d)| {
            let from: BTreeSet<u16> = d
                .iter()
                .filter(|&(_, &j)| j >= start)
                .map(|(&p, _)| p)
                .collect();
            since.iter().all(|p| p == u || from.contains(p))
        });
        classes.push(if full { Class::Full } else { Class::Sparse });
        start = k as u32;
    }
    let unread = super::unread(&feet);
    Reference {
        ops,
        deps: deps_all,
        classes,
        unknown,
        unseen,
        unread,
    }
}
