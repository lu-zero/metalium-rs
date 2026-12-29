//! Putting a trace's programs back where it runs them.

use std::sync::Arc;

use super::allocator::release;
use super::log::{Event, Outcome};
use super::{CacheError, Kept, Placed, ProgramCache, Resident, ALIGN};

impl ProgramCache {
    /// Evict every program, the ones the capture in progress protects too: the caller has kept
    /// them ([`ProgramCache::programs`]) and waited for whatever could run them.
    pub fn take_out(&mut self) {
        self.unprotect_all();
        self.unpin_all();
        self.clear_unprotected();
    }

    /// Put a program [`ProgramCache::programs`] kept back where it was, as it was held and
    /// protected, unpinned once [`ProgramCache::unpin_all`] says so: [`Placed::Upload`] if the
    /// caller must write it.
    pub fn put_back(&mut self, p: &Kept) -> Result<Placed, CacheError> {
        let placed = self.restore(&p.words, p.hash, p.at, true)?;
        // Restored, it is held once.
        match p.held {
            0 => self.release(p.at),
            n => (1..n).for_each(|_| {
                self.hold(p.at);
            }),
        }
        if p.protected {
            self.protect(p.at);
        }
        Ok(placed)
    }

    /// Put `words` (of [`hash`] `h`) back at `at`, where a trace names it, pinned and held:
    /// [`Placed::Hit`] if it is there, else [`Placed::Upload`] once whatever lay
    /// across its bytes is evicted, the caller to write it before any list runs it.
    /// [`CacheError::Full`] if a pinned or protected program lies across them, or any does and
    /// not `evict` (a queued replay may run it: the caller drains first).
    ///
    /// [`hash`]: super::hash
    pub fn restore(
        &mut self,
        words: &Arc<[u32]>,
        h: u64,
        at: u64,
        evict: bool,
    ) -> Result<Placed, CacheError> {
        let r = self.restore_inner(words, h, at, evict);
        self.note(|_| Event::Restore {
            hash: h,
            words: words.len() as u32,
            at,
            evict,
            result: Outcome::of(&r),
        });
        r
    }

    fn restore_inner(
        &mut self,
        words: &Arc<[u32]>,
        h: u64,
        at: u64,
        evict: bool,
    ) -> Result<Placed, CacheError> {
        let bytes = (words.len() as u64 * 4).next_multiple_of(ALIGN);
        self.edits += 1;
        self.idle = false;
        self.clock += 1;
        let hit = self.by_hash.get(&h).and_then(|v| {
            v.iter().copied().find(|&i| {
                let r = &self.resident[i];
                r.at == at && (Arc::ptr_eq(&r.words, words) || *r.words == **words)
            })
        });
        if let Some(i) = hit {
            let r = &mut self.resident[i];
            r.last_use = self.clock;
            r.pinned = true;
            r.held = r.held.max(1);
            self.stats.hits += 1;
            return Ok(Placed::Hit(at));
        }
        assert!(
            at % ALIGN == 0 && self.region.contains(at, bytes),
            "a program restored where none could have been placed"
        );
        let across = |r: &Resident| {
            let len = (r.words.len() as u64 * 4).next_multiple_of(ALIGN);
            r.at < at + bytes && at < r.at + len
        };
        if self
            .resident
            .iter()
            .any(|r| across(r) && (r.pinned || r.protected || r.reserved || !evict))
            || (!evict && self.fenced_across(at, bytes))
        {
            return Err(CacheError::Full { bytes });
        }
        // Every byte across it is free then, in one coalesced range.
        self.evict_across(at, bytes);
        self.unfence(at, bytes);
        self.carve(at, bytes);
        self.resident.push(Resident {
            words: words.clone(),
            hash: h,
            at,
            last_use: self.clock,
            pinned: true,
            held: 1,
            protected: false,
            reserved: false,
        });
        self.by_hash
            .entry(h)
            .or_default()
            .push(self.resident.len() - 1);
        self.stats.misses += 1;
        self.stats.bytes_uploaded += words.len() as u64 * 4;
        Ok(Placed::Upload(at))
    }

    /// [`ProgramCache::restore`] by a copy queued behind everything in flight -- a B mover's
    /// `READ` before a replay or inside a segmented trace's stream -- which lands only once the
    /// lists queued before it have run: whatever lies across `at` is evicted, pinned or not, and
    /// the bytes so evicted that the program does not cover are fenced until
    /// [`ProgramCache::unpin_all`] (a list queued before the copy may still run from them, so no
    /// placement may give them to a program the host writes now). The program is pinned and held,
    /// as [`ProgramCache::restore`] leaves it. [`CacheError::Full`] only if a program the capture
    /// in progress protects lies across.
    pub fn restore_queued(
        &mut self,
        words: &Arc<[u32]>,
        h: u64,
        at: u64,
    ) -> Result<Placed, CacheError> {
        let r = self.restore_queued_inner(words, h, at);
        self.note(|_| Event::RestoreQueued {
            hash: h,
            words: words.len() as u32,
            at,
            result: Outcome::of(&r),
        });
        r
    }

    fn restore_queued_inner(
        &mut self,
        words: &Arc<[u32]>,
        h: u64,
        at: u64,
    ) -> Result<Placed, CacheError> {
        let bytes = (words.len() as u64 * 4).next_multiple_of(ALIGN);
        self.edits += 1;
        self.idle = false;
        self.clock += 1;
        let hit = self.by_hash.get(&h).and_then(|v| {
            v.iter().copied().find(|&i| {
                let r = &self.resident[i];
                r.at == at && (Arc::ptr_eq(&r.words, words) || *r.words == **words)
            })
        });
        if let Some(i) = hit {
            let r = &mut self.resident[i];
            r.last_use = self.clock;
            r.pinned = true;
            r.held = r.held.max(1);
            self.stats.hits += 1;
            return Ok(Placed::Hit(at));
        }
        assert!(
            at % ALIGN == 0 && self.region.contains(at, bytes),
            "a program restored where none could have been placed"
        );
        let len_of = |r: &Resident| (r.words.len() as u64 * 4).next_multiple_of(ALIGN);
        let across = |r: &Resident| r.at < at + bytes && at < r.at + len_of(r);
        if self
            .resident
            .iter()
            .any(|r| across(r) && (r.protected || r.reserved))
        {
            return Err(CacheError::Full { bytes });
        }
        let evicted: Vec<(u64, u64)> = self
            .resident
            .iter()
            .filter(|r| across(r))
            .map(|r| (r.at, len_of(r)))
            .collect();
        self.evict_across(at, bytes);
        self.unfence(at, bytes);
        self.carve(at, bytes);
        self.resident.push(Resident {
            words: words.clone(),
            hash: h,
            at,
            last_use: self.clock,
            pinned: true,
            held: 1,
            protected: false,
            reserved: false,
        });
        self.by_hash
            .entry(h)
            .or_default()
            .push(self.resident.len() - 1);
        // What the evicted programs covered beyond this one is free now: fenced.
        for (start, len) in evicted {
            let free: Vec<(u64, u64)> = self
                .free
                .range(..start + len)
                .filter(|(&s, &l)| s + l > start)
                .map(|(&s, &l)| (s.max(start), (s + l).min(start + len)))
                .collect();
            for (lo, hi) in free {
                self.carve(lo, hi - lo);
                self.fenced.push((lo, hi - lo));
            }
        }
        self.stats.misses += 1;
        self.stats.bytes_uploaded += words.len() as u64 * 4;
        Ok(Placed::Upload(at))
    }

    /// Does a fenced byte lie in `[at, at + bytes)`?
    fn fenced_across(&self, at: u64, bytes: u64) -> bool {
        self.fenced
            .iter()
            .any(|&(s, l)| s < at + bytes && at < s + l)
    }

    /// Give the fenced bytes in `[at, at + bytes)` back to the free ranges (a program is about to
    /// be carved over them).
    fn unfence(&mut self, at: u64, bytes: u64) {
        if !self.fenced_across(at, bytes) {
            return;
        }
        let end = at + bytes;
        let mut kept = Vec::with_capacity(self.fenced.len() + 1);
        for (s, l) in std::mem::take(&mut self.fenced) {
            if s >= end || at >= s + l {
                kept.push((s, l));
                continue;
            }
            let (lo, hi) = (s.max(at), (s + l).min(end));
            release(&mut self.free, lo, hi - lo);
            if s < lo {
                kept.push((s, lo - s));
            }
            if hi < s + l {
                kept.push((hi, s + l - hi));
            }
        }
        self.fenced = kept;
    }
}
