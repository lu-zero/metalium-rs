//! Each op's footprint on each unit, and the byte ranges worth tracking.

use std::collections::{BTreeMap, BTreeSet};

use tt_isa::dm::op;

use crate::trace::Capture;

use super::access::{accesses, route_multicasts, Access, Space};
use super::memory::{merge_intervals, space_index, MAX_SPACES};

/// One range access bucketed by address space.
#[derive(Clone, Copy)]
pub(super) struct SpaceAccess {
    pub(super) op: u32,
    pub(super) unit: u16,
    pub(super) write: bool,
    pub(super) lo: u64,
    pub(super) hi: u64,
}

/// The footprint of the stream range `range` of a captured unit `uc`, its pair calls' sections
/// expanded as the mover expands them.
pub(super) fn range_accesses(
    uc: &crate::trace::UnitCapture,
    range: std::ops::Range<usize>,
    coords: &[(u8, u8)],
    out: &mut Vec<Access>,
) {
    range_accesses_indexed(uc, None, range, coords, out)
}

/// [`range_accesses`], each `PAIR_CALL` found in `pairs` where given.
fn range_accesses_indexed(
    uc: &crate::trace::UnitCapture,
    pairs: Option<&crate::trace::CallIndex>,
    range: std::ops::Range<usize>,
    coords: &[(u8, u8)],
    out: &mut Vec<Access>,
) {
    let stream = &uc.stream[range.clone()];
    let mut i = 0;
    while i < stream.len() {
        if stream[i][0] == op::PAIR_CALL {
            let at = range.start + i;
            let found = match pairs {
                Some(index) => index.get(at),
                None => uc.pair_calls.iter().position(|&p| p == at),
            };
            match found {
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

/// An op's GDDR moves, for asking whether any reaches an extent: per channel, the moves sorted
/// by their first byte, with the furthest last byte of each prefix. A move `lo..hi` reaches
/// `base..base + bytes` iff `lo < base + bytes` and `base < hi`; the moves with `lo` below the
/// end are a prefix, so one search answers it, exactly as a scan of every move did (an empty move
/// inside an extent included).
struct GddrMoves(Vec<Vec<(u64, u64)>>);

impl GddrMoves {
    fn of(accs: impl Iterator<Item = Access>) -> Self {
        let mut by: Vec<Vec<(u64, u64)>> = Vec::new();
        for a in accs {
            if let Access::Range {
                space: Space::Gddr(ch),
                lo,
                hi,
                ..
            } = a
            {
                let ch = usize::from(ch);
                if by.len() <= ch {
                    by.resize_with(ch + 1, Vec::new);
                }
                by[ch].push((lo, hi));
            }
        }
        for moves in &mut by {
            moves.sort_unstable();
            let mut most = 0;
            for m in moves.iter_mut() {
                most = most.max(m.1);
                m.1 = most;
            }
        }
        GddrMoves(by)
    }

    /// Whether a move reaches one of `gddr`'s `(channel, base, bytes)` extents.
    fn reach(&self, gddr: &[(u8, u64, u64)]) -> bool {
        gddr.iter().any(|&(c, base, bytes)| {
            let Some(moves) = self.0.get(usize::from(c)) else {
                return false;
            };
            let below = moves.partition_point(|&(lo, _)| lo < base + bytes);
            below > 0 && moves[below - 1].1 > base
        })
    }
}

/// The tensors op `rec` declares that none of its moves `per` reaches, less those in `skip`
/// (moved into L1 by a residency plan) and those declared with no extents.
fn unseen_tensors(
    rec: &crate::trace::OpRecord,
    per: &BTreeMap<u16, Vec<Access>>,
    skip: &BTreeSet<crate::graph::TensorId>,
) -> Vec<crate::graph::TensorId> {
    let moves = GddrMoves::of(per.values().flatten().copied());
    let mut out: Vec<crate::graph::TensorId> = Vec::new();
    for d in rec.desc.reads.iter().chain(&rec.desc.writes) {
        if d.gddr.is_empty() || skip.contains(&d.id) || out.contains(&d.id) {
            continue;
        }
        if !moves.reach(&d.gddr) {
            out.push(d.id);
        }
    }
    out
}

/// Op `rec`'s footprint in capture `c`, per unit (its lists read ahead included), its units, its
/// moves that could not be placed, and what it declares that none of them reaches.
pub(super) fn footprint(
    c: &Capture,
    rec: &crate::trace::OpRecord,
    pairs: &[crate::trace::CallIndex],
    coords: &[(u8, u8)],
    check_declared: bool,
    in_l1: &BTreeSet<crate::graph::TensorId>,
) -> (
    BTreeMap<u16, Vec<Access>>,
    Vec<u16>,
    u64,
    Vec<crate::graph::TensorId>,
) {
    let mut per: BTreeMap<u16, Vec<Access>> = BTreeMap::new();
    let mut units = Vec::new();
    for (u, (uc, range)) in c.units.iter().zip(&rec.entries).enumerate() {
        if range.is_empty() {
            continue;
        }
        units.push(u as u16);
        let out = per.entry(u as u16).or_default();
        range_accesses_indexed(uc, Some(&pairs[u]), range.clone(), coords, out);
    }
    for (u, r) in &rec.ahead {
        if !rec.entries[*u].contains(&r.start) {
            let out = per.entry(*u as u16).or_default();
            accesses(&c.units[*u].stream[r.clone()], coords, out);
        }
    }
    let unknown = per
        .values()
        .flatten()
        .filter(|a| !matches!(a, Access::Range { .. }))
        .count() as u64;
    for (&u, accs) in per.iter_mut() {
        route_multicasts(accs, coords[usize::from(u)]);
        coalesce(accs);
    }
    // A tensor it declares that none of its moves reaches: something the streams do not show
    // moves it, so the op orders against every unit, both ways.
    let mut missed = Vec::new();
    if check_declared && !per.is_empty() {
        missed = unseen_tensors(rec, &per, in_l1);
        if !missed.is_empty() {
            for accs in per.values_mut() {
                accs.push(Access::Unknown);
            }
        }
    }
    (per, units, unknown, missed)
}

/// One unit's accesses in one op, each kind's ranges merged where they overlap or meet, in
/// (space, start) order; `Unknown` kept once. What the dependency walk finds and records is the
/// same: an op's accesses on a unit all carry the same `(unit, op)`, so a range met twice adds
/// nothing, nor does the seam between two that meet, and their order within the op does not
/// matter (a write's `(unit, op)` already orders whatever a read of it by the same would). A
/// gather whose rows are chosen on the card (`matmul_grouped`'s pages) reads its whole source a
/// page: unmerged, each of those reads walked every segment of it again (an 87x slower build).
fn coalesce(accs: &mut Vec<Access>) {
    if accs.len() < 2 {
        return;
    }
    let unknown = accs.iter().any(|a| matches!(a, Access::Unknown));
    let mut ranges: Vec<(bool, Space, u64, u64)> = accs
        .iter()
        .filter_map(|a| match *a {
            Access::Range {
                space,
                lo,
                hi,
                write,
            } if lo < hi => Some((write, space, lo, hi)),
            _ => None,
        })
        .collect();
    ranges.sort_unstable_by_key(|&(w, s, lo, _)| (w, s, lo));
    accs.clear();
    let mut last: Option<(bool, Space, u64, u64)> = None;
    for r in ranges {
        match &mut last {
            Some((w, s, _, hi)) if *w == r.0 && *s == r.1 && r.2 <= *hi => *hi = (*hi).max(r.3),
            _ => {
                if let Some((write, space, lo, hi)) = last.replace(r) {
                    accs.push(Access::Range {
                        space,
                        lo,
                        hi,
                        write,
                    });
                }
            }
        }
    }
    if let Some((write, space, lo, hi)) = last {
        accs.push(Access::Range {
            space,
            lo,
            hi,
            write,
        });
    }
    if unknown {
        accs.push(Access::Unknown);
    }
}

/// Per space (indexed by [`space_index`]), the maximal disjoint intervals written anywhere in
/// `feet`. Spaces with no writes are empty.
pub(super) fn build_tracked_segments(feet: &[BTreeMap<u16, Vec<Access>>]) -> Vec<Vec<(u64, u64)>> {
    let collect_chunk = |chunk: &[BTreeMap<u16, Vec<Access>>]| -> Vec<Vec<(u64, u64)>> {
        let mut by_space: Vec<Vec<(u64, u64)>> = vec![Vec::new(); MAX_SPACES];
        for per in chunk {
            for a in per.values().flatten() {
                if let Access::Range {
                    space,
                    lo,
                    hi,
                    write: true,
                } = *a
                {
                    if lo < hi {
                        by_space[space_index(space)].push((lo, hi));
                    }
                }
            }
        }
        for ranges in &mut by_space {
            merge_intervals(ranges);
        }
        by_space
    };
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(feet.len() / 64)
        .max(1);
    if threads == 1 {
        return collect_chunk(feet);
    }
    let parts: Vec<Vec<Vec<(u64, u64)>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let share = &feet[t * feet.len() / threads..(t + 1) * feet.len() / threads];
                scope.spawn(move || collect_chunk(share))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a segment thread"))
            .collect()
    });
    let mut by_space: Vec<Vec<(u64, u64)>> = vec![Vec::new(); MAX_SPACES];
    for part in parts {
        for (s, ranges) in part.into_iter().enumerate() {
            if !ranges.is_empty() {
                by_space[s].extend(ranges);
            }
        }
    }
    let active: Vec<usize> = (0..MAX_SPACES).filter(|&s| by_space[s].len() > 1).collect();
    if active.len() <= 1 {
        for s in active {
            merge_intervals(&mut by_space[s]);
        }
    } else {
        let work_threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(active.len());
        let mut taken: Vec<(usize, Vec<(u64, u64)>)> = active
            .into_iter()
            .map(|s| (s, std::mem::take(&mut by_space[s])))
            .collect();
        std::thread::scope(|scope| {
            let chunk_size = taken.len().div_ceil(work_threads);
            for slice in taken.chunks_mut(chunk_size) {
                scope.spawn(move || {
                    for (_, ranges) in slice.iter_mut() {
                        merge_intervals(ranges);
                    }
                });
            }
        });
        for (s, ranges) in taken {
            by_space[s] = ranges;
        }
    }
    by_space
}
