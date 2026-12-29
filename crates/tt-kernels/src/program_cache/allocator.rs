//! Where a program goes: a free run of the region, or one made by eviction.

use std::collections::BTreeMap;
use std::sync::Arc;

use super::log::{Event, Outcome};
use super::{hash, CacheError, Placed, ProgramCache, Resident, ALIGN};

impl ProgramCache {
    /// Place `words`, pinning it until [`ProgramCache::unpin_all`].
    pub fn place(&mut self, words: &[u32]) -> Result<Placed, CacheError> {
        self.place_hashed(&Arc::from(words), hash(words))
    }

    /// [`ProgramCache::place`] of words whose [`hash`] the caller kept: a
    /// hit on the same allocation costs no pass over the words (a role
    /// program is up to eight thousand of them, and every kernel of every
    /// list looks its three up).
    pub fn place_hashed(&mut self, words: &Arc<[u32]>, h: u64) -> Result<Placed, CacheError> {
        self.place_hashed_evicting(words, h, false)
    }

    /// [`ProgramCache::place_hashed`], evicting programs traces hold too when `held_too` (and
    /// nothing else makes room): only where nothing in flight can name one, since a queued
    /// replay does not pin its programs.
    pub fn place_hashed_evicting(
        &mut self,
        words: &Arc<[u32]>,
        h: u64,
        held_too: bool,
    ) -> Result<Placed, CacheError> {
        let r = self.place_inner(words, h, held_too);
        self.note(|_| Event::Place {
            hash: h,
            words: words.len() as u32,
            held_too,
            result: Outcome::of(&r),
        });
        r
    }

    fn place_inner(
        &mut self,
        words: &Arc<[u32]>,
        h: u64,
        held_too: bool,
    ) -> Result<Placed, CacheError> {
        self.edits += 1;
        self.idle = false;
        if !self.admits(words.len()) {
            self.stats.bypassed += 1;
            return Ok(Placed::Bypass);
        }
        self.clock += 1;
        if let Some(&i) = self.by_hash.get(&h).and_then(|v| {
            v.iter().find(|&&i| {
                let r = &self.resident[i].words;
                Arc::ptr_eq(r, words) || **r == **words
            })
        }) {
            let r = &mut self.resident[i];
            r.last_use = self.clock;
            r.pinned = true;
            r.reserved |= self.reserving;
            self.stats.hits += 1;
            return Ok(Placed::Hit(r.at));
        }
        let bytes = (words.len() as u64 * 4).next_multiple_of(ALIGN);
        let at = self.free_run(bytes, held_too)?;
        self.carve(at, bytes);
        self.resident.push(Resident {
            words: words.clone(),
            hash: h,
            at,
            last_use: self.clock,
            pinned: true,
            held: 0,
            protected: false,
            reserved: self.reserving,
        });
        self.by_hash
            .entry(h)
            .or_default()
            .push(self.resident.len() - 1);
        self.stats.misses += 1;
        self.stats.bytes_uploaded += words.len() as u64 * 4;
        Ok(Placed::Upload(at))
    }

    /// The lowest free run of `bytes`, after evicting the least recently used programs
    /// nothing in flight names and the capture in progress does not hold (those no trace holds
    /// first) until one fits.
    pub(super) fn free_run(&mut self, bytes: u64, held_too: bool) -> Result<u64, CacheError> {
        if let Some((&at, _)) = self.free.iter().find(|(_, &len)| len >= bytes) {
            return Ok(at);
        }
        // Fast path for a single eviction: no allocation, and only the newly coalesced free run
        // can reach `bytes` (every other free run was checked `< bytes` above).
        let first = self
            .resident
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.pinned && !r.protected && !r.reserved && (r.held == 0 || held_too))
            .min_by_key(|(_, r)| (r.held > 0, r.last_use))
            .map(|(i, _)| i)
            .ok_or(CacheError::Full { bytes })?;
        let (start, len) = self.evict(first);
        if len >= bytes {
            return Ok(start);
        }
        // Multiple evictions needed: sort all remaining evictable residents once in exact
        // `(held > 0, last_use)` order when keys are distinct (the normal case, since `clock`
        // increments on every placement/hit/restore), tracking `swap_remove` moves in O(1).
        let mut order: Vec<(bool, u64, usize)> = self
            .resident
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.pinned && !r.protected && !r.reserved && (r.held == 0 || held_too))
            .map(|(i, r)| (r.held > 0, r.last_use, i))
            .collect();
        order.sort_unstable_by_key(|&(held, last_use, i)| (held, last_use, i));
        let has_ties = order
            .windows(2)
            .any(|w| (w[0].0, w[0].1) == (w[1].0, w[1].1));
        if !has_ties {
            let n = self.resident.len();
            let mut loc: Vec<usize> = (0..n).collect();
            let mut id_at: Vec<usize> = (0..n).collect();
            for (_, _, orig_id) in order {
                let idx = loc[orig_id];
                let last = self.resident.len() - 1;
                let (start, len) = self.evict(idx);
                if idx != last {
                    let moved_id = id_at[last];
                    id_at[idx] = moved_id;
                    loc[moved_id] = idx;
                }
                if len >= bytes {
                    return Ok(start);
                }
            }
            return Err(CacheError::Full { bytes });
        }
        // Fallback when duplicate `(held > 0, last_use)` keys exist: preserve exact
        // `swap_remove`-order tie-breaking while still skipping full `self.free` scans.
        loop {
            let victim = self
                .resident
                .iter()
                .enumerate()
                .filter(|(_, r)| {
                    !r.pinned && !r.protected && !r.reserved && (r.held == 0 || held_too)
                })
                .min_by_key(|(_, r)| (r.held > 0, r.last_use))
                .map(|(i, _)| i)
                .ok_or(CacheError::Full { bytes })?;
            let (start, len) = self.evict(victim);
            if len >= bytes {
                return Ok(start);
            }
        }
    }

    /// Evict every resident across `[at, at + bytes)`.
    pub(super) fn evict_across(&mut self, at: u64, bytes: u64) {
        let across = |r: &Resident| {
            let len = (r.words.len() as u64 * 4).next_multiple_of(ALIGN);
            r.at < at + bytes && at < r.at + len
        };
        // Highest index first: each eviction moves the last resident into its index, which is
        // then never one still to evict.
        let mut evicted: Vec<usize> = (0..self.resident.len())
            .filter(|&i| across(&self.resident[i]))
            .collect();
        evicted.sort_unstable_by(|a, b| b.cmp(a));
        for i in evicted {
            self.evict(i);
        }
    }

    /// Take `[at, at + bytes)` out of the free range that holds it.
    pub(super) fn carve(&mut self, at: u64, bytes: u64) {
        let (&start, &len) = self
            .free
            .range(..=at)
            .next_back()
            .filter(|(&s, &l)| s + l >= at + bytes)
            .expect("the bytes are free");
        self.free.remove(&start);
        if at > start {
            self.free.insert(start, at - start);
        }
        if start + len > at + bytes {
            self.free.insert(at + bytes, start + len - at - bytes);
        }
    }

    /// Evict resident `i`. The last resident takes its index, and the hash index is mended for
    /// both, rather than rebuilt (a restore evicts many; a rebuild a time cost a 120-unit
    /// generation tens of milliseconds, `docs/plans/roadmap.md` item 1a). Returns the coalesced
    /// free range `(start, len)` containing the evicted program.
    pub(super) fn evict(&mut self, i: usize) -> (u64, u64) {
        self.edits += 1;
        let last = self.resident.len() - 1;
        let r = self.resident.swap_remove(i);
        if let Some(v) = self.by_hash.get_mut(&r.hash) {
            v.retain(|&j| j != i);
            if v.is_empty() {
                self.by_hash.remove(&r.hash);
            }
        }
        if i != last {
            let moved = self.resident[i].hash;
            for j in self.by_hash.get_mut(&moved).into_iter().flatten() {
                if *j == last {
                    *j = i;
                }
            }
        }
        let bytes = (r.words.len() as u64 * 4).next_multiple_of(ALIGN);
        let coalesced = release(&mut self.free, r.at, bytes);
        self.stats.evictions += 1;
        if r.held > 0 {
            self.stats.held_evictions += 1;
            self.stats.held_evicted_bytes += bytes;
        }
        self.changes += 1;
        coalesced
    }
}

pub(super) fn release(free: &mut BTreeMap<u64, u64>, at: u64, len: u64) -> (u64, u64) {
    let (mut at, mut len) = (at, len);
    if let Some((&p, &plen)) = free.range(..at).next_back() {
        if p + plen == at {
            free.remove(&p);
            at = p;
            len += plen;
        }
    }
    if let Some(&nlen) = free.get(&(at + len)) {
        free.remove(&(at + len));
        len += nlen;
    }
    free.insert(at, len);
    (at, len)
}
