//! The last writer and the readers since, of every byte of one space.

use std::collections::BTreeMap;
use std::rc::Rc;

use super::access::Space;

/// Where `space` lives in a flat per-space array: GDDR channels from 0, the routers at 255, unit L1s
/// `256..512`.
#[inline]
pub(super) fn space_index(space: Space) -> usize {
    match space {
        Space::Gddr(c) => usize::from(c),
        Space::Routers => 255,
        Space::L1(u) => 256 + usize::from(u),
    }
}

pub(super) const MAX_SPACES: usize = 512;

/// Sort and merge overlapping or adjacent `[lo, hi)` intervals in place.
pub(super) fn merge_intervals(ranges: &mut Vec<(u64, u64)>) {
    if ranges.len() < 2 {
        return;
    }
    ranges.sort_unstable();
    let mut out = 0usize;
    for i in 0..ranges.len() {
        let (lo, hi) = ranges[i];
        if out > 0 && lo <= ranges[out - 1].1 {
            ranges[out - 1].1 = ranges[out - 1].1.max(hi);
        } else {
            ranges[out] = (lo, hi);
            out += 1;
        }
    }
    ranges.truncate(out);
}

/// Whether `[lo, hi)` (`lo < hi`) overlaps any interval in sorted disjoint `tracked`.
#[inline]
pub(super) fn overlaps_any(tracked: &[(u64, u64)], lo: u64, hi: u64) -> bool {
    let i = tracked.partition_point(|&(_, end)| end <= lo);
    i < tracked.len() && tracked[i].0 < hi
}

/// Flat per-unit dependency accumulator for a single `(op, unit)` (at most 256 units).
#[derive(Clone)]
pub(super) struct DepAcc {
    pub(super) mask: Units,
    pub(super) vals: [u32; 256],
}

impl Default for DepAcc {
    fn default() -> Self {
        Self {
            mask: Units::default(),
            vals: [0; 256],
        }
    }
}

impl DepAcc {
    #[inline]
    pub(super) fn clear(&mut self) {
        self.mask = Units::default();
    }

    #[inline]
    pub(super) fn need(&mut self, p: u16, j: u32) {
        let idx = usize::from(p);
        if self.mask.contains(p) {
            if j > self.vals[idx] {
                self.vals[idx] = j;
            }
        } else {
            self.mask.insert(p);
            self.vals[idx] = j;
        }
    }
}

/// Dense reader table for segments read by 5 or more units (at most 256 units).
#[derive(Clone, Debug)]
struct ReaderMap {
    mask: Units,
    ops: [u32; 256],
}

impl PartialEq for ReaderMap {
    fn eq(&self, other: &Self) -> bool {
        self.mask == other.mask
            && self
                .mask
                .all(|u| self.ops[usize::from(u)] == other.ops[usize::from(u)])
    }
}

impl Eq for ReaderMap {}

/// Each unit's latest reader op on a segment since its last write. Canonical by cardinality
/// (`Empty` = 0, `Small` = 1..=4 sorted by unit, `Many` >= 5), so `PartialEq` is exact. `Many`
/// uses `Rc` copy-on-write so segment splits do not clone 1 KiB reader tables unnecessarily.
#[derive(Clone, Debug, Default)]
enum Readers {
    #[default]
    Empty,
    Small {
        len: u8,
        units: [u16; 4],
        ops: [u32; 4],
    },
    Many(Rc<ReaderMap>),
}

impl PartialEq for Readers {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Empty, Self::Empty) => true,
            (
                Self::Small {
                    len: l1,
                    units: u1,
                    ops: o1,
                },
                Self::Small {
                    len: l2,
                    units: u2,
                    ops: o2,
                },
            ) => {
                let n = usize::from(*l1);
                l1 == l2 && u1[..n] == u2[..n] && o1[..n] == o2[..n]
            }
            (Self::Many(a), Self::Many(b)) => Rc::ptr_eq(a, b) || a == b,
            _ => false,
        }
    }
}

impl Eq for Readers {}

impl Readers {
    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline]
    fn clear(&mut self) {
        *self = Self::Empty;
    }

    #[inline]
    fn has(&self, u: u16, k: u32) -> bool {
        match self {
            Self::Empty => false,
            Self::Small { len, units, ops } => {
                let n = usize::from(*len);
                for i in 0..n {
                    if units[i] == u {
                        return ops[i] == k;
                    }
                }
                false
            }
            Self::Many(m) => m.mask.contains(u) && m.ops[usize::from(u)] == k,
        }
    }

    #[inline]
    fn set(&mut self, u: u16, k: u32) {
        match self {
            Self::Empty => {
                *self = Self::Small {
                    len: 1,
                    units: [u, 0, 0, 0],
                    ops: [k, 0, 0, 0],
                };
            }
            Self::Small { len, units, ops } => {
                let n = usize::from(*len);
                let mut pos = n;
                for i in 0..n {
                    if units[i] == u {
                        ops[i] = k;
                        return;
                    }
                    if units[i] > u {
                        pos = i;
                        break;
                    }
                }
                if n < 4 {
                    for i in (pos..n).rev() {
                        units[i + 1] = units[i];
                        ops[i + 1] = ops[i];
                    }
                    units[pos] = u;
                    ops[pos] = k;
                    *len += 1;
                } else {
                    let mut map = ReaderMap {
                        mask: Units::default(),
                        ops: [0; 256],
                    };
                    for i in 0..4 {
                        map.mask.insert(units[i]);
                        map.ops[usize::from(units[i])] = ops[i];
                    }
                    map.mask.insert(u);
                    map.ops[usize::from(u)] = k;
                    *self = Self::Many(Rc::new(map));
                }
            }
            Self::Many(rc) => {
                if rc.mask.contains(u) && rc.ops[usize::from(u)] == k {
                    return;
                }
                let map = Rc::make_mut(rc);
                map.mask.insert(u);
                map.ops[usize::from(u)] = k;
            }
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(u16, u32)) {
        match self {
            Self::Empty => {}
            Self::Small { len, units, ops } => {
                for i in 0..usize::from(*len) {
                    f(units[i], ops[i]);
                }
            }
            Self::Many(m) => {
                m.mask.for_each(|u| f(u, m.ops[usize::from(u)]));
            }
        }
    }
}

/// A segment of an address space: the last writer and each unit's latest reader since.
#[derive(Clone, Debug, Default)]
struct Seg {
    end: u64,
    writer: Option<(u16, u32)>,
    readers: Readers,
}

impl Seg {
    #[inline]
    fn has_read(&self, u: u16, k: u32) -> bool {
        self.writer == Some((u, k)) || self.readers.has(u, k)
    }

    #[inline]
    fn same_state(&self, other: &Self) -> bool {
        self.writer == other.writer && self.readers == other.readers
    }
}

/// Tracked segments for one address space: only ranges some op writes are present (a range
/// nothing writes orders nothing). Seeded from maximal disjoint written intervals and kept
/// coalesced across writes and identical-state reads.
pub(super) struct SpaceMemory {
    map: BTreeMap<u64, Seg>,
    scratch: Vec<(u64, u64)>,
}

impl SpaceMemory {
    pub(super) fn from_intervals(intervals: &[(u64, u64)]) -> Self {
        let map = intervals
            .iter()
            .map(|&(lo, hi)| {
                (
                    lo,
                    Seg {
                        end: hi,
                        writer: None,
                        readers: Readers::Empty,
                    },
                )
            })
            .collect();
        Self {
            map,
            scratch: Vec::new(),
        }
    }

    /// Split so that a segment starts at `at`, if one strictly covers it.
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

    /// Op `k` on unit `u` touches `lo..hi`: earlier ops it may need to follow go into `acc`
    /// (caller excludes `u` itself when draining `acc`). Reads segments without splitting.
    pub(super) fn depends(&self, lo: u64, hi: u64, write: bool, acc: &mut DepAcc) {
        if lo >= hi || self.map.is_empty() {
            return;
        }
        let mut see = |seg: &Seg| {
            if let Some((p, j)) = seg.writer {
                acc.need(p, j);
            }
            if write {
                seg.readers.for_each(|p, j| acc.need(p, j));
            }
        };
        if let Some((_, seg)) = self.map.range(..=lo).next_back() {
            if seg.end > lo {
                see(seg);
                if seg.end >= hi {
                    return;
                }
            }
        }
        use std::ops::Bound::{Excluded, Included};
        for (_, seg) in self.map.range((Excluded(lo), Included(hi - 1))) {
            see(seg);
        }
    }

    /// Op `k` on unit `u` touches `lo..hi`: recorded (after every unit of the op has found its
    /// dependencies: an op's units run together, and none follows another's share of it).
    /// Coalesces contiguous tracked spans on writes and adjacent identical segments on reads,
    /// preserving untracked gaps exactly.
    pub(super) fn record(&mut self, lo: u64, hi: u64, write: bool, u: u16, k: u32) {
        if lo >= hi || self.map.is_empty() {
            return;
        }
        if write {
            if let Some((&s, seg)) = self.map.range(..=lo).next_back() {
                if seg.end >= hi {
                    if seg.writer == Some((u, k)) && seg.readers.is_empty() {
                        return;
                    }
                    if s == lo && seg.end == hi {
                        let seg = self.map.get_mut(&s).unwrap();
                        seg.writer = Some((u, k));
                        seg.readers.clear();
                        return;
                    }
                }
            }
            Self::split(&mut self.map, lo);
            Self::split(&mut self.map, hi);
            self.scratch.clear();
            for (&s, seg) in self.map.range(lo..hi) {
                self.scratch.push((s, seg.end));
            }
            match self.scratch.len() {
                0 => {}
                1 => {
                    let seg = self.map.get_mut(&self.scratch[0].0).unwrap();
                    seg.writer = Some((u, k));
                    seg.readers.clear();
                }
                _ => {
                    let mut i = 0;
                    while i < self.scratch.len() {
                        let span_start = self.scratch[i].0;
                        let mut span_end = self.scratch[i].1;
                        let mut j = i + 1;
                        while j < self.scratch.len() && self.scratch[j].0 == span_end {
                            span_end = self.scratch[j].1;
                            self.map.remove(&self.scratch[j].0);
                            j += 1;
                        }
                        let seg = self.map.get_mut(&span_start).unwrap();
                        seg.end = span_end;
                        seg.writer = Some((u, k));
                        seg.readers.clear();
                        i = j;
                    }
                }
            }
            return;
        }

        // Read (`write == false`): avoid splitting a covering segment that already records `(u, k)`.
        if let Some((&s, seg)) = self.map.range(..=lo).next_back() {
            if seg.end >= hi {
                if seg.has_read(u, k) {
                    return;
                }
                if s == lo && seg.end == hi {
                    self.map.get_mut(&s).unwrap().readers.set(u, k);
                    return;
                }
            }
        }
        let split_lo = self
            .map
            .range(..lo)
            .next_back()
            .is_some_and(|(_, seg)| seg.end > lo && !seg.has_read(u, k));
        if split_lo {
            Self::split(&mut self.map, lo);
        }
        let split_hi = self
            .map
            .range(..hi)
            .next_back()
            .is_some_and(|(_, seg)| seg.end > hi && !seg.has_read(u, k));
        if split_hi {
            Self::split(&mut self.map, hi);
        }
        let mut same_writer_adj = false;
        let mut prev = (0u64, None);
        for (count, (&s, seg)) in self.map.range_mut(lo..hi).enumerate() {
            if seg.writer != Some((u, k)) {
                seg.readers.set(u, k);
            }
            if count > 0 && prev.0 == s && prev.1 == seg.writer {
                same_writer_adj = true;
            }
            prev = (seg.end, seg.writer);
        }
        if same_writer_adj {
            let mut merges: Vec<(u64, u64)> = Vec::new();
            self.scratch.clear();
            let mut keep: Option<(u64, u64, &Seg)> = None;
            for (&s, seg) in self.map.range(lo..hi) {
                if let Some((ks, ke, kseg)) = keep {
                    if ke == s && kseg.same_state(seg) {
                        keep = Some((ks, seg.end, kseg));
                        self.scratch.push((s, 0));
                        match merges.last_mut() {
                            Some(last) if last.0 == ks => last.1 = seg.end,
                            _ => merges.push((ks, seg.end)),
                        }
                        continue;
                    }
                }
                keep = Some((s, seg.end, seg));
            }
            for &(rm, _) in &self.scratch {
                self.map.remove(&rm);
            }
            for (ks, new_end) in merges {
                self.map.get_mut(&ks).unwrap().end = new_end;
            }
        }
    }
}

/// A set of a session's units (at most 256).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Units([u64; 4]);

impl Units {
    #[inline]
    pub(super) fn insert(&mut self, u: u16) {
        self.0[usize::from(u) / 64] |= 1 << (u % 64);
    }

    #[inline]
    pub(super) fn contains(&self, u: u16) -> bool {
        self.0[usize::from(u) / 64] & (1 << (u % 64)) != 0
    }

    #[inline]
    pub(super) fn without(mut self, u: u16) -> Self {
        self.0[usize::from(u) / 64] &= !(1 << (u % 64));
        self
    }

    #[inline]
    pub(super) fn minus(mut self, other: &Units) -> Self {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a &= !b;
        }
        self
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    #[inline]
    pub(super) fn for_each(&self, mut f: impl FnMut(u16)) {
        for (i, &word) in self.0.iter().enumerate() {
            let mut w = word;
            let base = (i * 64) as u16;
            while w != 0 {
                let tz = w.trailing_zeros() as u16;
                f(base + tz);
                w &= w - 1;
            }
        }
    }

    #[inline]
    fn all(&self, mut f: impl FnMut(u16) -> bool) -> bool {
        for (i, &word) in self.0.iter().enumerate() {
            let mut w = word;
            let base = (i * 64) as u16;
            while w != 0 {
                let tz = w.trailing_zeros() as u16;
                if !f(base + tz) {
                    return false;
                }
                w &= w - 1;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `SpaceMemory` coalesces contiguous tracked spans on writes and adjacent identical segments
    /// on reads, avoids splitting when a read is already recorded, preserves untracked gaps, and
    /// handles `Readers` promotion (`Empty` -> `Small` -> `Many`) with copy-on-write splits.
    #[test]
    fn space_memory_coalesces_preserving_gaps_and_cow_readers() {
        let mut mem = SpaceMemory::from_intervals(&[(0, 1000), (2000, 3000)]);
        assert_eq!(mem.map.len(), 2);

        // Fragment 0..1000 across 8 writers and 8 readers (promotes `Readers` to `Many`).
        for i in 0..8u64 {
            mem.record(i * 100, (i + 1) * 100, true, i as u16, i as u32 + 1);
        }
        for r in 0..8u16 {
            mem.record(50, 950, false, r, 10 + u32::from(r));
        }
        assert!(mem.map.len() > 4);

        // Split a `Many` segment and mutate one side: the other side must stay unchanged (COW).
        mem.record(200, 250, false, 9, 50);
        let mut acc_left = DepAcc::default();
        mem.depends(200, 250, true, &mut acc_left);
        assert!(acc_left.mask.contains(9) && acc_left.vals[9] == 50);
        let mut acc_right = DepAcc::default();
        mem.depends(250, 300, true, &mut acc_right);
        assert!(!acc_right.mask.contains(9));
        for r in 0..8u16 {
            assert!(acc_right.mask.contains(r));
            assert_eq!(acc_right.vals[usize::from(r)], 10 + u32::from(r));
        }

        // Write across both tracked spans and the untracked gap: collapses back to 2 segments,
        // keeping the gap 1000..2000 untracked.
        mem.record(0, 3000, true, 12, 100);
        let spans: Vec<(u64, u64)> = mem.map.iter().map(|(&s, g)| (s, g.end)).collect();
        assert_eq!(spans, vec![(0, 1000), (2000, 3000)]);

        // Partial read splits 0..1000; subsequent broader read by the same unit coalesces back.
        mem.record(0, 500, false, 3, 101);
        assert_eq!(mem.map.len(), 3);
        mem.record(0, 1000, false, 3, 102);
        assert_eq!(mem.map.len(), 2);

        // Re-reading an interior subrange already recorded for `(3, 102)` does not split.
        mem.record(100, 400, false, 3, 102);
        assert_eq!(mem.map.len(), 2);
    }
}
