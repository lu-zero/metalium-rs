//! The addresses of a plan's classes: the first fit, and the repair that sets near ones apart.

use super::ALIGN;

/// The bytes of the classes live at each op, under range additions: a segment tree's maximum.
pub(super) struct LiveBytes {
    n: usize,
    max: Vec<i64>,
    add: Vec<i64>,
}

impl LiveBytes {
    pub(super) fn new(ops: usize) -> Self {
        let n = ops.max(1).next_power_of_two();
        LiveBytes {
            n,
            max: vec![0; 2 * n],
            add: vec![0; 2 * n],
        }
    }

    /// Add `v` at every op of `a..=b`.
    pub(super) fn add(&mut self, a: usize, b: usize, v: i64) {
        self.add_at(1, 0, self.n - 1, a, b, v);
    }

    fn add_at(&mut self, node: usize, lo: usize, hi: usize, a: usize, b: usize, v: i64) {
        if b < lo || hi < a {
            return;
        }
        if a <= lo && hi <= b {
            self.max[node] += v;
            self.add[node] += v;
            return;
        }
        let mid = (lo + hi) / 2;
        self.add_at(2 * node, lo, mid, a, b, v);
        self.add_at(2 * node + 1, mid + 1, hi, a, b, v);
        self.max[node] = self.add[node] + self.max[2 * node].max(self.max[2 * node + 1]);
    }

    /// The most at any op.
    pub(super) fn max(&self) -> i64 {
        self.max[1]
    }
}

/// Ops a bucket of [`first_fit`]'s holds: a placed class is found by the buckets its lifetimes
/// touch.
pub(super) const BUCKET_OPS: usize = 64;

/// First fit of the classes `kept` over their lifetimes `lives` (ops `0..ops`), earliest first (then
/// largest, then first): each class's offset (indexed as `lives`), and the region's bytes. A class
/// goes at the lowest of `0` and the conflicting classes' aligned ends where it meets none of the
/// classes placed before it whose lifetimes it meets. Those are found by buckets of ops, and the
/// lowest free place by the conflicts sorted by their starts: the same places as a scan of every
/// placed class against every candidate.
pub(super) fn first_fit(
    lives: &[Vec<(usize, usize)>],
    bytes: &[u64],
    kept: &[usize],
    ops: usize,
) -> (Vec<u64>, u64) {
    let mut order: Vec<usize> = kept.to_vec();
    order.sort_by_key(|&c| {
        let start = lives[c].iter().map(|l| l.0).min().unwrap_or(0);
        (start, std::cmp::Reverse(bytes[c]), c)
    });
    let meet = |a: &[(usize, usize)], b: &[(usize, usize)]| {
        a.iter()
            .any(|&(sa, ea)| b.iter().any(|&(sb, eb)| sa <= eb && sb <= ea))
    };
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); ops / BUCKET_OPS + 1];
    let bucket = |op: usize| (op / BUCKET_OPS).min(ops / BUCKET_OPS);
    let mut offsets = vec![0u64; lives.len()];
    let mut seen = vec![usize::MAX; lives.len()];
    let mut region = 0;
    let mut conflicts: Vec<(u64, u64)> = Vec::new();
    for c in order {
        conflicts.clear();
        for &(s, e) in &lives[c] {
            for placed in &buckets[bucket(s)..=bucket(e)] {
                for &d in placed {
                    if seen[d] != c {
                        seen[d] = c;
                        if meet(&lives[c], &lives[d]) {
                            conflicts.push((offsets[d], offsets[d] + bytes[d]));
                        }
                    }
                }
            }
        }
        let at = lowest_free(&mut conflicts, bytes[c]);
        offsets[c] = at;
        region = region.max(at + bytes[c]);
        for &(s, e) in &lives[c] {
            for placed in &mut buckets[bucket(s)..=bucket(e)] {
                if placed.last() != Some(&c) {
                    placed.push(c);
                }
            }
        }
    }
    (offsets, region)
}

/// Ops within which two classes' lifetimes are near
/// (`docs/guide/l1-residency.md`): a class whose bytes another one's last read left fewer
/// than this many ops before is written by an op that waits for that read on every unit that made
/// it (a write-after-read barrier the GDDR round trip used to hide). 2 measured -0.1 ms ahead of 1.
pub(super) const NEAR_OPS: usize = 2;

/// Whether lifetimes `a` and `b` come within `near` ops of each other (`0`: they overlap).
pub(super) fn near(a: &[(usize, usize)], b: &[(usize, usize)], near: usize) -> bool {
    a.iter()
        .any(|&(sa, ea)| b.iter().any(|&(sb, eb)| sa <= eb + near && sb <= ea + near))
}

/// The repair after a fit that fits: the classes `kept`, earliest first (then first), each
/// sharing bytes with a class whose lifetimes come within `near` ops of its own, move to the lowest
/// place that shares bytes with none of the classes within `near` ops of it -- those it overlaps in
/// time among them -- where that place ends within `budget`. A class with no such place stays where
/// it is, as does every other class: so no class leaves the region, the region stays within
/// `budget`, and the fit's rule (no two classes live at once in the same bytes) still holds. The
/// classes near one are found by [`first_fit`]'s buckets of ops. Returns the region's bytes.
pub(super) fn repair(
    lives: &[Vec<(usize, usize)>],
    bytes: &[u64],
    kept: &[usize],
    ops: usize,
    near_by: usize,
    offsets: &mut [u64],
    budget: u64,
) -> u64 {
    let mut order: Vec<usize> = kept.to_vec();
    order.sort_by_key(|&c| (lives[c].iter().map(|l| l.0).min().unwrap_or(0), c));
    let last = ops / BUCKET_OPS;
    let bucket = |op: usize| (op / BUCKET_OPS).min(last);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); last + 1];
    for &c in &order {
        for &(s, e) in &lives[c] {
            for placed in &mut buckets[bucket(s)..=bucket(e)] {
                if placed.last() != Some(&c) {
                    placed.push(c);
                }
            }
        }
    }
    let mut seen = vec![usize::MAX; lives.len()];
    let mut conflicts: Vec<(u64, u64)> = Vec::new();
    for &c in &order {
        conflicts.clear();
        let here = (offsets[c], offsets[c] + bytes[c]);
        let mut shares = false;
        for &(s, e) in &lives[c] {
            for placed in &buckets[bucket(s.saturating_sub(near_by))..=bucket(e + near_by)] {
                for &d in placed {
                    if d != c && seen[d] != c {
                        seen[d] = c;
                        if near(&lives[c], &lives[d], near_by) {
                            let range = (offsets[d], offsets[d] + bytes[d]);
                            shares |= here.0 < range.1 && range.0 < here.1;
                            conflicts.push(range);
                        }
                    }
                }
            }
        }
        if !shares {
            continue;
        }
        let at = lowest_free(&mut conflicts, bytes[c]);
        if at + bytes[c] <= budget {
            offsets[c] = at;
        }
    }
    kept.iter()
        .map(|&c| offsets[c] + bytes[c])
        .max()
        .unwrap_or(0)
}

/// The lowest of `0` and the `conflicts`' aligned ends where `bytes` meet none of them: none of
/// those starting below its end reaches past its start (their ends' running maximum).
pub(super) fn lowest_free(conflicts: &mut [(u64, u64)], bytes: u64) -> u64 {
    conflicts.sort_unstable();
    let mut reach = Vec::with_capacity(conflicts.len());
    let mut most = 0;
    for &(_, e) in conflicts.iter() {
        most = most.max(e);
        reach.push(most);
    }
    let mut candidates: Vec<u64> = std::iter::once(0)
        .chain(
            conflicts
                .iter()
                .map(|&(_, end)| end.div_ceil(ALIGN) * ALIGN),
        )
        .collect();
    candidates.sort_unstable();
    candidates
        .into_iter()
        .find(|&at| {
            let below = conflicts.partition_point(|&(s, _)| s < at + bytes);
            below == 0 || reach[below - 1] <= at
        })
        .expect("past every conflict fits")
}
