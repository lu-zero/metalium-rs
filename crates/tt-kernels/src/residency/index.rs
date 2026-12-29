//! Which of a capture's tensors holds a GDDR address, at each op.

use std::collections::BTreeMap;

use crate::tensor::Slots;

/// One channel's share of a tensor's slots.
#[derive(Copy, Clone)]
pub(super) struct Extent {
    pub(super) end: u64,
    pub(super) tensor: usize,
    /// The channel's place among the tensor's, of how many.
    pos: usize,
    n: usize,
    slot_bytes: u64,
}

/// One channel's live GDDR extents: pairwise disjoint `[base, end)` ranges.
struct ChannelIndex {
    extents: BTreeMap<u64, Extent>,
    /// Conservative bounding box of all non-empty extents in `extents`: any offset outside
    /// `[min_base, max_end)` misses without touching the map.
    min_base: u64,
    max_end: u64,
}

impl ChannelIndex {
    fn new() -> Self {
        ChannelIndex {
            extents: BTreeMap::new(),
            min_base: u64::MAX,
            max_end: 0,
        }
    }
}

/// Which GDDR slots belong to which of a capture's tensors: each address, the latest allocation
/// that holds it. A capture that reuses its tensors' GDDR allocates a tensor over the slots of one
/// it freed, whose last reader was already queued (`docs/guide/l1-residency.md`); grown op by
/// op ([`Index::extend`] to [`crate::trace::OpRecord::allocs`]), it names the tensor an address
/// held at each op.
#[derive(Default)]
pub(crate) struct Index {
    /// Per chip channel index, by start.
    channels: Vec<ChannelIndex>,
    /// How many of the allocations it holds.
    len: usize,
}

impl Index {
    #[cfg(test)]
    pub(crate) fn new(allocs: &[Slots]) -> Self {
        let mut index = Index::default();
        index.extend(allocs);
        index
    }

    /// Add the allocations of `allocs` past those it holds (`allocs` the same log, grown), each
    /// over whatever it overlaps: those slots were free when it was allocated, so the tensors that
    /// held them before are dead.
    pub(crate) fn extend(&mut self, allocs: &[Slots]) {
        for (tensor, p) in allocs.iter().enumerate().skip(self.len) {
            let n = p.extents().count();
            for (pos, (c, base, bytes)) in p.extents().enumerate() {
                let ci = usize::from(c);
                if ci >= self.channels.len() {
                    self.channels.resize_with(ci + 1, ChannelIndex::new);
                }
                let ch = &mut self.channels[ci];
                let end = base + bytes;
                let dead: Vec<u64> = ch
                    .extents
                    .range(..end)
                    .rev()
                    .take_while(|(_, e)| e.end > base)
                    .map(|(&start, _)| start)
                    .collect();
                for start in dead {
                    ch.extents.remove(&start);
                }
                if bytes > 0 {
                    ch.min_base = ch.min_base.min(base);
                    ch.max_end = ch.max_end.max(end);
                }
                ch.extents.insert(
                    base,
                    Extent {
                        end,
                        tensor,
                        pos,
                        n,
                        slot_bytes: p.slot_bytes(),
                    },
                );
            }
        }
        self.len = self.len.max(allocs.len());
    }

    /// The tensor and tile GDDR `(channel, offset)` is in.
    #[cfg(test)]
    pub(super) fn find(&self, channel: u32, offset: u32) -> Option<(usize, u32)> {
        self.locate(channel, offset).map(|(t, tile, _)| (t, tile))
    }

    /// Like [`Index::find`], using a caller-owned per-channel 1-entry cache valid while `self` is
    /// not mutated.
    pub(super) fn find_cached(
        &self,
        channel: u32,
        offset: u32,
        cache: &mut [Option<(u64, Extent)>; 16],
    ) -> Option<(usize, u32)> {
        let ci = channel as usize;
        let at = u64::from(offset);
        if let Some(Some((start, e))) = cache.get(ci) {
            if *start <= at && at < e.end {
                let slot = ((at - *start) / e.slot_bytes) as usize;
                return Some((e.tensor, (slot * e.n + e.pos) as u32));
            }
        }
        let ch = self.channels.get(ci)?;
        if at < ch.min_base || at >= ch.max_end {
            return None;
        }
        let (&start, &e) = ch.extents.range(..=at).next_back()?;
        if at >= e.end {
            return None;
        }
        if let Some(slot) = cache.get_mut(ci) {
            *slot = Some((start, e));
        }
        let slot = ((at - start) / e.slot_bytes) as usize;
        Some((e.tensor, (slot * e.n + e.pos) as u32))
    }

    /// [`Index::find`], and the byte of the tile's slot.
    pub(crate) fn locate(&self, channel: u32, offset: u32) -> Option<(usize, u32, u64)> {
        let ch = self.channels.get(channel as usize)?;
        let at = u64::from(offset);
        if at < ch.min_base || at >= ch.max_end {
            return None;
        }
        let (&start, e) = ch.extents.range(..=at).next_back()?;
        if at >= e.end {
            return None;
        }
        let slot = ((at - start) / e.slot_bytes) as usize;
        let byte = (at - start) % e.slot_bytes;
        Some((e.tensor, (slot * e.n + e.pos) as u32, byte))
    }
}

/// An extent with its exact `[born, died)` lifetime in allocation-count units (`1..=allocs.len()`).
#[derive(Copy, Clone)]
pub(super) struct TimedExtent {
    pub(super) base: u64,
    pub(super) extent: Extent,
    pub(super) born: usize,
    pub(super) died: usize,
}

/// Immutable history of [`Index::extend`] over `allocs`, built once so worker threads can
/// reconstruct the exact live [`Index`] at any op's allocation prefix without replaying from 0.
pub(super) struct TimedIndex {
    pub(super) channels: Vec<Vec<TimedExtent>>,
}

impl TimedIndex {
    pub(super) fn build(allocs: &[Slots]) -> Self {
        let mut channels: Vec<Vec<TimedExtent>> = Vec::new();
        let mut active: Vec<BTreeMap<u64, usize>> = Vec::new();
        for (tensor, p) in allocs.iter().enumerate() {
            let born = tensor + 1;
            let n = p.extents().count();
            for (pos, (c, base, bytes)) in p.extents().enumerate() {
                let ci = usize::from(c);
                if ci >= channels.len() {
                    channels.resize_with(ci + 1, Vec::new);
                    active.resize_with(ci + 1, BTreeMap::new);
                }
                let list = &mut channels[ci];
                let map = &mut active[ci];
                let end = base + bytes;
                let dead: Vec<u64> = map
                    .range(..end)
                    .rev()
                    .take_while(|(_, &idx)| list[idx].extent.end > base)
                    .map(|(&start, _)| start)
                    .collect();
                for start in dead {
                    if let Some(idx) = map.remove(&start) {
                        list[idx].died = born;
                    }
                }
                let idx = list.len();
                list.push(TimedExtent {
                    base,
                    extent: Extent {
                        end,
                        tensor,
                        pos,
                        n,
                        slot_bytes: p.slot_bytes(),
                    },
                    born,
                    died: usize::MAX,
                });
                if let Some(old_idx) = map.insert(base, idx) {
                    list[old_idx].died = born;
                }
            }
        }
        TimedIndex { channels }
    }

    /// Reconstruct the exact [`Index`] after `allocs_len` allocations.
    pub(super) fn snapshot_at(&self, allocs_len: usize) -> Index {
        let channels = self
            .channels
            .iter()
            .map(|list| {
                let mut ch = ChannelIndex::new();
                for e in list {
                    if e.born <= allocs_len && allocs_len < e.died {
                        if e.extent.end > e.base {
                            ch.min_base = ch.min_base.min(e.base);
                            ch.max_end = ch.max_end.max(e.extent.end);
                        }
                        ch.extents.insert(e.base, e.extent);
                    }
                }
                ch
            })
            .collect();
        Index {
            channels,
            len: allocs_len,
        }
    }
}
