//! The dependencies between a capture's ops, and the class of each barrier.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::trace::Capture;

use super::access::Access;
use super::footprint::{build_tracked_segments, footprint, SpaceAccess};
use super::memory::{
    merge_intervals, overlaps_any, space_index, DepAcc, SpaceMemory, Units, MAX_SPACES,
};
use super::{Analysis, Class, OpDeps, IGNORE_DECLARED, NONE};

/// One dependency edge discovered by a per-space walk: in `op`, `unit` must follow `peer`'s `dep_op`.
#[derive(Clone, Copy)]
struct DepEdge {
    op: u32,
    unit: u16,
    peer: u16,
    dep_op: u32,
}

/// `f` over `items`, in order, on up to the host's threads, each a contiguous share.
pub(crate) fn parallel_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(items.len() / 64)
        .max(1);
    if threads == 1 {
        return items.iter().map(&f).collect();
    }
    let f = &f;
    std::thread::scope(|scope| {
        let shares: Vec<_> = (0..threads)
            .map(|t| {
                let share = &items[t * items.len() / threads..(t + 1) * items.len() / threads];
                scope.spawn(move || share.iter().map(f).collect::<Vec<R>>())
            })
            .collect();
        shares
            .into_iter()
            .flat_map(|h| h.join().expect("a footprint thread"))
            .collect()
    })
}

/// Walk all bucketed accesses of one active space `bucket` in `(op, unit)` order and return its
/// dependency edges (sorted by `op` ascending).
fn walk_space(
    tracked: &[(u64, u64)],
    chunks: &[Vec<Vec<SpaceAccess>>],
    bucket: usize,
) -> Vec<DepEdge> {
    let mut mem = SpaceMemory::from_intervals(tracked);
    let mut acc = DepAcc::default();
    let mut edges = Vec::new();
    for chunk in chunks {
        let accesses = &chunk[bucket];
        let mut i = 0;
        while i < accesses.len() {
            let op = accesses[i].op;
            let mut j = i + 1;
            while j < accesses.len() && accesses[j].op == op {
                j += 1;
            }
            // Phase 1: find every unit's dependencies before any unit of `op` records its own.
            let mut p = i;
            while p < j {
                let u = accesses[p].unit;
                acc.clear();
                while p < j && accesses[p].unit == u {
                    let a = &accesses[p];
                    mem.depends(a.lo, a.hi, a.write, &mut acc);
                    p += 1;
                }
                let mask = acc.mask.without(u);
                if !mask.is_empty() {
                    mask.for_each(|peer| {
                        edges.push(DepEdge {
                            op,
                            unit: u,
                            peer,
                            dep_op: acc.vals[usize::from(peer)],
                        });
                    });
                }
            }
            // Phase 2: record all accesses of `op` in stream `(unit, access)` order.
            for a in &accesses[i..j] {
                mem.record(a.lo, a.hi, a.write, a.unit, op);
            }
            i = j;
        }
    }
    edges
}

/// The dependencies and barrier classes of capture `c`, whose units are at `coords`. `in_l1`
/// names the tensors a planned capture's residency plan moved into L1, whose declarations are not
/// checked against the moves (the moves now name L1).
pub(crate) fn analyse(
    c: &Capture,
    coords: &[(u8, u8)],
    in_l1: &BTreeSet<crate::graph::TensorId>,
) -> Analysis {
    let n_units = coords.len().max(c.units.len());
    assert!(n_units <= 256, "at most 256 units are analysed");
    let check_declared = !IGNORE_DECLARED.load(std::sync::atomic::Ordering::Relaxed);
    use crate::startup::{span, Stage};
    let stage = span(Stage::Footprints);
    // Each (op, unit)'s footprint: each op's read-only over the capture, so in parallel.
    let pairs: Vec<crate::trace::CallIndex> =
        c.units.iter().map(crate::trace::CallIndex::of).collect();
    let found = parallel_map(&c.ops, |rec| {
        footprint(c, rec, &pairs, coords, check_declared, in_l1)
    });
    let mut feet: Vec<BTreeMap<u16, Vec<Access>>> = Vec::with_capacity(c.ops.len());
    let mut ops = Vec::with_capacity(c.ops.len());
    let mut unknown = 0u64;
    let mut unseen = Vec::new();
    for (k, ((per, units, n, missed), rec)) in found.into_iter().zip(&c.ops).enumerate() {
        unknown += n;
        unseen.extend(missed.into_iter().map(|t| (k, t)));
        feet.push(per);
        ops.push((rec.label, rec.what, units));
    }
    drop(stage);
    let stage = span(Stage::Segments);
    // What is written anywhere: only those maximal disjoint ranges are tracked, without
    // pre-splitting on every write boundary.
    let tracked = build_tracked_segments(&feet);
    drop(stage);
    let stage = span(Stage::Dependencies);
    // Each space's segments order only the moves in it: partition all accesses once by active
    // space (dropping reads that miss every tracked interval of their space), then process each
    // non-empty space independently with dynamic longest-first scheduling across host threads.
    let active_spaces: Vec<usize> = (0..tracked.len())
        .filter(|&s| !tracked[s].is_empty())
        .collect();
    let all_edges: Vec<Vec<DepEdge>> = if active_spaces.is_empty() {
        Vec::new()
    } else {
        let mut bucket_of = [u16::MAX; MAX_SPACES];
        for (b, &s) in active_spaces.iter().enumerate() {
            bucket_of[s] = b as u16;
        }
        let n_buckets = active_spaces.len();
        let bucket_chunk =
            |start_op: usize, chunk: &[BTreeMap<u16, Vec<Access>>]| -> Vec<Vec<SpaceAccess>> {
                let mut local: Vec<Vec<SpaceAccess>> = vec![Vec::new(); n_buckets];
                for (off, per) in chunk.iter().enumerate() {
                    let op = (start_op + off) as u32;
                    for (&unit, accs) in per {
                        for a in accs {
                            if let Access::Range {
                                space,
                                lo,
                                hi,
                                write,
                            } = *a
                            {
                                if lo >= hi {
                                    continue;
                                }
                                let s = space_index(space);
                                let b = bucket_of[s];
                                if b == u16::MAX {
                                    continue;
                                }
                                if !write && !overlaps_any(&tracked[s], lo, hi) {
                                    continue;
                                }
                                local[usize::from(b)].push(SpaceAccess {
                                    op,
                                    unit,
                                    write,
                                    lo,
                                    hi,
                                });
                            }
                        }
                    }
                }
                local
            };
        let bucket_threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(feet.len() / 64)
            .max(1);
        let chunks: Vec<Vec<Vec<SpaceAccess>>> = if bucket_threads == 1 {
            vec![bucket_chunk(0, &feet)]
        } else {
            std::thread::scope(|scope| {
                let bucket_chunk = &bucket_chunk;
                let handles: Vec<_> = (0..bucket_threads)
                    .map(|t| {
                        let start = t * feet.len() / bucket_threads;
                        let end = (t + 1) * feet.len() / bucket_threads;
                        let share = &feet[start..end];
                        scope.spawn(move || bucket_chunk(start, share))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a bucketing thread"))
                    .collect()
            })
        };
        let mut counts: Vec<(usize, usize)> = (0..n_buckets)
            .filter_map(|b| {
                let count: usize = chunks.iter().map(|c| c[b].len()).sum();
                (count > 0).then_some((b, count))
            })
            .collect();
        // Longest processing time first: heavy GDDR channels start immediately on distinct cores
        // while lighter L1 spaces fill remaining cores.
        counts.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
        let total_accesses: usize = counts.iter().map(|&(_, c)| c).sum();
        let walk_threads = if total_accesses < 512 || counts.len() <= 1 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(counts.len())
                .max(1)
        };
        if walk_threads == 1 {
            counts
                .into_iter()
                .filter_map(|(b, _)| {
                    let edges = walk_space(&tracked[active_spaces[b]], &chunks, b);
                    (!edges.is_empty()).then_some(edges)
                })
                .collect()
        } else {
            let next = AtomicUsize::new(0);
            let order: Vec<usize> = counts.into_iter().map(|(b, _)| b).collect();
            let tracked_ref = &tracked;
            let active_ref = &active_spaces;
            let chunks_ref = &chunks;
            let order_ref = &order;
            let next_ref = &next;
            let per_thread: Vec<Vec<Vec<DepEdge>>> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..walk_threads)
                    .map(|_| {
                        scope.spawn(move || {
                            let mut out = Vec::new();
                            loop {
                                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                                if idx >= order_ref.len() {
                                    break;
                                }
                                let b = order_ref[idx];
                                let edges = walk_space(&tracked_ref[active_ref[b]], chunks_ref, b);
                                if !edges.is_empty() {
                                    out.push(edges);
                                }
                            }
                            out
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a dependency thread"))
                    .collect()
            });
            per_thread.into_iter().flatten().collect()
        }
    };
    // The latest op each unit ran so far (`NONE`: none): what "everything" means for an unplaced
    // move.
    let mut latest: Vec<u32> = vec![NONE; n_units];
    let mut deps_all: Vec<OpDeps> = Vec::with_capacity(feet.len());
    let mut floor_of: Vec<Option<u32>> = Vec::with_capacity(feet.len());
    let mut floors: Vec<Vec<u32>> = Vec::new();
    let mut cursors: Vec<usize> = vec![0; all_edges.len()];
    let mut unit_accs: Vec<DepAcc> = vec![DepAcc::default(); n_units];
    for (k, per) in feet.iter().enumerate() {
        let k32 = k as u32;
        floor_of.push(floors.len().checked_sub(1).map(|f| f as u32));
        let mut active_units = Units::default();
        for (edges, cur) in all_edges.iter().zip(cursors.iter_mut()) {
            while *cur < edges.len() && edges[*cur].op == k32 {
                let e = edges[*cur];
                let ui = usize::from(e.unit);
                if !active_units.contains(e.unit) {
                    active_units.insert(e.unit);
                    unit_accs[ui].clear();
                }
                unit_accs[ui].need(e.peer, e.dep_op);
                *cur += 1;
            }
        }
        // An unplaced move follows every unit's latest op, and every unit of `k` with an unplaced
        // move must be recorded at `k32` in the new floor so later ops (even on one of those
        // units) wait for all the other units with unplaced moves in `k`.
        let mut floor: Option<Vec<u32>> = None;
        for (&u, accs) in per {
            if !accs.iter().any(|a| matches!(a, Access::Unknown)) {
                continue;
            }
            floor.get_or_insert_with(|| latest.clone())[usize::from(u)] = k32;
            let ui = usize::from(u);
            if !active_units.contains(u) {
                active_units.insert(u);
                unit_accs[ui].clear();
            }
            for (p, &j) in latest.iter().enumerate() {
                let p = p as u16;
                if j != NONE && p != u {
                    unit_accs[ui].need(p, j);
                }
            }
        }
        if let Some(floor) = floor {
            floors.push(floor);
        }
        let mut op_deps: Vec<(u16, Vec<(u16, u32)>)> = Vec::with_capacity(per.len());
        for &u in per.keys() {
            let mut d = Vec::new();
            if active_units.contains(u) {
                let acc = &unit_accs[usize::from(u)];
                acc.mask.for_each(|p| {
                    d.push((p, acc.vals[usize::from(p)]));
                });
            }
            op_deps.push((u, d));
        }
        for &u in per.keys() {
            latest[usize::from(u)] = k32;
        }
        deps_all.push(op_deps);
    }
    drop(stage);
    let stage = span(Stage::Classes);
    // Keep barriers greedily: op `k` joins the run since the last kept barrier unless one of its
    // units depends on another unit's op in that run. `since` is the run's units so far, kept as
    // the run grows, not gathered again an op (that grew with the square of a run's length).
    let mut classes = Vec::with_capacity(feet.len().saturating_sub(1));
    let mut start = 0u32;
    let mut since = Units::default();
    for (k, deps) in deps_all.iter().enumerate().skip(1) {
        for &p in feet[k - 1].keys() {
            since.insert(p);
        }
        // The units a floor puts in the run: every unit of the op follows them (but itself).
        let floor: Units = match floor_of[k] {
            Some(f) => {
                let mut set = Units::default();
                for (p, &j) in floors[f as usize].iter().enumerate() {
                    if j != NONE && j >= start {
                        set.insert(p as u16);
                    }
                }
                set
            }
            None => Units::default(),
        };
        let needs = deps
            .iter()
            .any(|(u, d)| d.iter().any(|&(_, j)| j >= start) || !floor.without(*u).is_empty());
        if !needs {
            classes.push(Class::Unneeded);
            continue;
        }
        let missing = since.minus(&floor);
        let full = deps.iter().any(|(u, d)| {
            let mut from = Units::default();
            for &(p, j) in d {
                if j >= start {
                    from.insert(p);
                }
            }
            missing.without(*u).minus(&from).is_empty()
        });
        classes.push(if full { Class::Full } else { Class::Sparse });
        start = k as u32;
        since = Units::default();
    }
    drop(stage);
    let unread = crate::startup::timed(Stage::Unread, || unread(&feet));
    Analysis {
        ops,
        deps: deps_all,
        floor_of,
        floors,
        classes,
        unknown,
        unseen,
        unread,
    }
}

/// Per op `k`, per unit `u` it ran on: whether op `k + 1` touches (reads or writes, on any unit)
/// none of what op `k` wrote on `u`. A move that cannot be placed touches everything; the last op
/// has no next op here, so is `false`.
pub(super) fn unread(feet: &[BTreeMap<u16, Vec<Access>>]) -> Vec<BTreeMap<u16, bool>> {
    let run_range = |range: std::ops::Range<usize>| -> Vec<BTreeMap<u16, bool>> {
        let mut spaces: Vec<Vec<(u64, u64)>> = vec![Vec::new(); MAX_SPACES];
        let mut used: Vec<usize> = Vec::new();
        let mut out = Vec::with_capacity(range.len());
        for k in range {
            let per = &feet[k];
            let Some(next_per) = feet.get(k + 1) else {
                out.push(per.keys().map(|&u| (u, false)).collect());
                continue;
            };
            for s in used.drain(..) {
                spaces[s].clear();
            }
            let mut anything = false;
            for a in next_per.values().flatten() {
                match *a {
                    Access::Range { space, lo, hi, .. } => {
                        let s = space_index(space);
                        if s >= spaces.len() {
                            spaces.resize_with(s + 1, Vec::new);
                        }
                        if spaces[s].is_empty() {
                            used.push(s);
                        }
                        spaces[s].push((lo, hi));
                    }
                    Access::Unknown => {
                        anything = true;
                        break;
                    }
                }
            }
            if anything {
                out.push(per.keys().map(|&u| (u, false)).collect());
                continue;
            }
            for &s in &used {
                merge_intervals(&mut spaces[s]);
            }
            let free = |accs: &[Access]| -> bool {
                accs.iter().all(|a| match *a {
                    Access::Range {
                        space,
                        lo,
                        hi,
                        write,
                    } => {
                        if !write {
                            return true;
                        }
                        let Some(ranges) = spaces.get(space_index(space)) else {
                            return true;
                        };
                        if ranges.is_empty() {
                            return true;
                        }
                        // The first range ending past `lo`: overlaps if it starts before `hi`.
                        let i = ranges.partition_point(|&(_, end)| end <= lo);
                        ranges.get(i).is_none_or(|&(start, _)| start >= hi)
                    }
                    Access::Unknown => false,
                })
            };
            out.push(per.iter().map(|(&u, accs)| (u, free(accs))).collect());
        }
        out
    };
    let n = feet.len();
    let threads = std::thread::available_parallelism()
        .map_or(1, |t| t.get())
        .min(n / 64)
        .max(1);
    if threads == 1 {
        return run_range(0..n);
    }
    std::thread::scope(|scope| {
        let run_range = &run_range;
        let shares: Vec<_> = (0..threads)
            .map(|t| {
                let start = t * n / threads;
                let end = (t + 1) * n / threads;
                scope.spawn(move || run_range(start..end))
            })
            .collect();
        shares
            .into_iter()
            .flat_map(|h| h.join().expect("an unread thread"))
            .collect()
    })
}
