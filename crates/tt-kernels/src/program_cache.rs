//! Resident kernel programs: the host's mirror of one tile's program cache.
//!
//! A role program is a few hundred to eight thousand instruction words, and a
//! tile used to hold exactly one per role, rewritten whenever consecutive
//! kernels differed -- which, for the blocks of one matmul, they do at every
//! ragged edge. [`ProgramCache`] keeps any number of programs resident in
//! `tt_isa::l1::PROGRAM_CACHE`, and a `KERNEL` list entry names which one each
//! role runs (`tt_isa::dm::op::KERNEL`), so a block of a shape the tile has
//! seen costs no upload and no new list.
//!
//! The host wrote every byte of the region, so it knows exactly what is there;
//! the device keeps no bookkeeping. The policy, chosen against the working
//! sets measured in the checklist (an MNIST step's kernels: 117 KB on one
//! tile, 34 KB on eight, in a 252 KB region (240 KB since the trace buffer grew, X3)):
//!
//! * **Keyed by the program's words**, compared exactly, as the fixed slots
//!   already were.
//! * **First fit**, coalescing on free.
//! * **Least recently used** evicted first.
//! * **Pinned** while a list in flight names it: [`ProgramCache::place`] pins,
//!   [`ProgramCache::unpin_all`] releases once the list has finished. Evicting a
//!   program a submitted list still names would run whatever replaced it.
//! * **Held** by the traces that name it, which only orders eviction: an unheld
//!   program goes first, but a held one goes too when nothing else makes room. A
//!   trace keeps its programs' words and puts back what is missing before it
//!   replays ([`ProgramCache::restore`]), so the traces of a generator need not
//!   fit the cache together, only each alone (`docs/guide/traced-execution.md`).
//! * **Protected** while the capture in progress holds it
//!   ([`ProgramCache::protect`]): a trace's own programs must all be resident at
//!   once, so a capture never evicts one it took -- within a program segment: where
//!   they fill the region, the capture unprotects them and begins another, and its
//!   stream copies back what the later segments need (`Session::set_program_segments`).
//! * **Admission**: a program larger than half the region is not cached
//!   ([`Placed::Bypass`]); it runs from the fixed slot, as before, so one huge
//!   kernel cannot flush everything else.
//! * **Reserved** while an op whose units wait on each other's credits is queued
//!   ([`ProgramCache::set_reserving`]): every program its lists name is placed before any unit's
//!   list is queued (`Session::place_linked`), and kept through the drains its queueing makes,
//!   which unpin everything ([`ProgramCache::unreserve_all`] once the op is queued). Unreserved,
//!   a later list's placement could evict an earlier list's programs of the same op, and its
//!   own placement be refused after partners' lists were queued, which then wait forever.
//! * **Invalidated** whenever the tile is reset ([`ProgramCache::clear`]).
//! * **Settled** by a segmented trace replayed again and again ([`ProgramCache::settle`]): its replay
//!   leaves the programs it found, so what its walk records (pins, use order, fences, counters) is
//!   the same each time, kept once and put back whole.
//! * **Fenced** where a copy queued behind what is in flight took a program's place
//!   ([`ProgramCache::restore_queued`]: a segmented trace's B-mover copies): the bytes of what it
//!   evicted that it does not cover are given to nothing until [`ProgramCache::unpin_all`], since a
//!   list queued before the copy may still run from them.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use tt_isa::l1::Region;

use crate::codec::{Reader, Writer};

mod allocator;
mod log;
mod restore;
#[cfg(test)]
mod restore_cost;
#[cfg(test)]
mod tests;
mod transitions;

use allocator::release;
pub use log::{Event, Outcome};
pub use transitions::{Before, Settled, Start, Transition};

/// What a cache has done, for a gate or a profile.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes_uploaded: u64,
    pub evictions: u64,
    /// Evictions of programs some trace held: each costs that trace a restore at its next replay.
    pub held_evictions: u64,
    /// Their bytes.
    pub held_evicted_bytes: u64,
    /// Programs too large to admit.
    pub bypassed: u64,
}

impl CacheStats {
    fn each(self, o: Self, f: impl Fn(u64, u64) -> u64) -> Self {
        CacheStats {
            hits: f(self.hits, o.hits),
            misses: f(self.misses, o.misses),
            bytes_uploaded: f(self.bytes_uploaded, o.bytes_uploaded),
            evictions: f(self.evictions, o.evictions),
            held_evictions: f(self.held_evictions, o.held_evictions),
            held_evicted_bytes: f(self.held_evicted_bytes, o.held_evicted_bytes),
            bypassed: f(self.bypassed, o.bypassed),
        }
    }

    fn since(self, before: Self) -> Self {
        self.each(before, |a, b| a - b)
    }

    fn add(&mut self, more: Self) {
        *self = self.each(more, |a, b| a + b);
    }
}

/// Where a program is, and whether the caller must write it there.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Placed {
    /// Already resident at this address.
    Hit(u64),
    /// Given this address; the caller writes the program there before any
    /// list names it.
    Upload(u64),
    /// Not cached: run it from the fixed slot.
    Bypass,
}

/// Why a program could not be placed.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CacheError {
    /// Everything resident is pinned, and what is free is not enough.
    Full { bytes: u64 },
}

#[derive(Clone)]
struct Resident {
    words: Arc<[u32]>,
    hash: u64,
    at: u64,
    last_use: u64,
    pinned: bool,
    /// Traces that name it (`crate::trace`): evicted after every unheld program.
    held: u32,
    /// Held by the capture in progress: never evicted until it ends.
    protected: bool,
    /// Named by a list of the op being queued ([`ProgramCache::set_reserving`]): never evicted,
    /// whatever unpins it, until [`ProgramCache::unreserve_all`].
    reserved: bool,
}

/// A resident program as [`ProgramCache::programs`] lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kept {
    pub at: u64,
    pub words: Arc<[u32]>,
    pub hash: u64,
    pub held: u32,
    pub protected: bool,
}

/// One tile's program cache: see the module documentation.
#[derive(Clone)]
pub struct ProgramCache {
    region: Region,
    /// Free byte ranges, `offset -> bytes`, coalesced.
    free: BTreeMap<u64, u64>,
    resident: Vec<Resident>,
    by_hash: HashMap<u64, Vec<usize>>,
    clock: u64,
    stats: CacheStats,
    /// How many times the cache was forgotten ([`ProgramCache::clear`]): a
    /// hold taken before one names a program that is no longer there.
    clears: u64,
    /// Moved on whenever a program may have left or lost its holds (an eviction, a
    /// release, a clear): a trace restored at the same count needs no restoring.
    changes: u64,
    /// Moved on by every call that may change what is resident, held, protected, reserved or last
    /// used: at the same count the cache is as it was, but for what [`ProgramCache::unpin_all`]
    /// and [`ProgramCache::replay_settled`] do, which repeat themselves.
    edits: u64,
    /// Nothing is pinned or fenced ([`ProgramCache::unpin_all`] ran last).
    idle: bool,
    /// Whether anything may be protected: [`ProgramCache::protected_across`] costs nothing where
    /// nothing is.
    any_protected: bool,
    /// Every call, while logging ([`ProgramCache::set_log`]).
    log: Option<Vec<Event>>,
    /// Byte ranges `(offset, bytes)` taken out of `free` though nothing resident covers them: what
    /// a queued copy evicted that a list queued before it may still run from
    /// ([`ProgramCache::restore_queued`]). Free again at [`ProgramCache::unpin_all`].
    fenced: Vec<(u64, u64)>,
    /// Whether what is placed now is reserved ([`ProgramCache::set_reserving`]).
    reserving: bool,
    /// Whether anything was reserved since [`ProgramCache::unreserve_all`]: every op calls it, so
    /// it costs nothing where none was.
    any_reserved: bool,
}

/// Is a role program of `words` words cached on a tile, rather than run from
/// its fixed slot? The admission rule of a cache over
/// `tt_isa::l1::PROGRAM_CACHE`, known before any cache exists.
pub fn admitted(words: usize) -> bool {
    words > 0 && words as u64 * 4 <= tt_isa::l1::PROGRAM_CACHE.len() / 2
}

/// Programs start on 16-byte boundaries (`tt_isa::dm::Entry::decode` refuses
/// anything else).
const ALIGN: u64 = 16;

/// The key [`ProgramCache::place_hashed`] takes with a program's words.
pub fn hash(words: &[u32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    words.hash(&mut h);
    h.finish()
}

impl ProgramCache {
    /// An empty cache over `region` (`tt_isa::l1::PROGRAM_CACHE` on a tile).
    pub fn new(region: Region) -> Self {
        let base = region.base.next_multiple_of(ALIGN);
        ProgramCache {
            region,
            free: BTreeMap::from([(base, region.end - base)]),
            resident: Vec::new(),
            by_hash: HashMap::new(),
            clock: 0,
            stats: CacheStats::default(),
            clears: 0,
            changes: 0,
            edits: 0,
            idle: true,
            any_protected: false,
            log: None,
            fenced: Vec::new(),
            reserving: false,
            any_reserved: false,
        }
    }

    /// Whether every program is only resident or held: none pinned, protected or reserved, no fence.
    pub(crate) fn at_rest(&self) -> bool {
        let open = |r: &Resident| r.pinned || r.protected || r.reserved;
        self.fenced.is_empty() && !self.resident.iter().any(open)
    }

    /// Its contents in a snapshot (`Session::take_snapshot`), a program as `number` numbers its words
    /// and hash. Of a cache [`ProgramCache::at_rest`].
    pub(crate) fn write_to(
        &self,
        w: &mut Writer,
        number: &mut impl FnMut(&Arc<[u32]>, u64) -> usize,
    ) {
        w.u64(self.region.base);
        w.u64(self.region.end);
        w.len(self.free.len());
        for (&at, &len) in &self.free {
            w.u64(at);
            w.u64(len);
        }
        w.all(&self.resident, |w, r| {
            w.len(number(&r.words, r.hash));
            w.u64(r.at);
            w.u64(r.last_use);
            w.u64(r.held.into());
        });
        w.u64(self.clock);
    }

    /// The cache [`ProgramCache::write_to`] wrote, its programs among `programs`, in place of this one:
    /// a later life of it ([`ProgramCache::generation`]), so that no hold and no record of this one's is
    /// taken for its. The caller writes each program it lists ([`ProgramCache::programs`]) to L1 before
    /// anything runs it. `None` for a cache of another region.
    pub(crate) fn read_from(
        &self,
        r: &mut Reader,
        programs: &[(Arc<[u32]>, u64)],
    ) -> Option<ProgramCache> {
        let mut c = ProgramCache::new(self.region);
        if [r.u64()?, r.u64()?] != [self.region.base, self.region.end] {
            return None;
        }
        c.free = r.all(|r| Some((r.u64()?, r.u64()?)))?.into_iter().collect();
        c.resident = r.all(|r| {
            let (words, hash) = programs.get(r.size()?)?.clone();
            let (at, last_use) = (r.u64()?, r.u64()?);
            let bytes = (words.len() as u64 * 4).next_multiple_of(ALIGN);
            (at % ALIGN == 0 && self.region.contains(at, bytes)).then_some(Resident {
                words,
                hash,
                at,
                last_use,
                pinned: false,
                held: r.u32()?,
                protected: false,
                reserved: false,
            })
        })?;
        for (i, p) in c.resident.iter().enumerate() {
            c.by_hash.entry(p.hash).or_default().push(i);
        }
        c.clock = r.u64()?;
        c.stats = self.stats;
        c.clears = self.clears + 1;
        c.changes = self.changes + 1;
        c.edits = self.edits + 1;
        Some(c)
    }

    /// Will a program of `words` words be cached rather than bypassed?
    pub fn admits(&self, words: usize) -> bool {
        words > 0 && words as u64 * 4 <= self.region.len() / 2
    }

    /// The region the cache covers.
    pub fn region(&self) -> Region {
        self.region
    }

    /// A trace names the program at `at`: it stays resident, whatever is
    /// placed after it, until [`ProgramCache::release`]. Returns whether one
    /// is there.
    pub fn hold(&mut self, at: u64) -> bool {
        self.edits += 1;
        self.note(|c| Event::Hold {
            hash: c.hash_at(at),
            at,
        });
        match self.resident.iter_mut().find(|r| r.at == at) {
            Some(r) => {
                r.held += 1;
                true
            }
            None => false,
        }
    }

    /// Which life of the cache a hold is taken in: [`ProgramCache::clear`]
    /// starts the next, and a hold from an earlier one is gone with it.
    pub fn generation(&self) -> u64 {
        self.clears
    }

    /// [`ProgramCache::release`] for a hold taken in `generation`: nothing if
    /// the cache was cleared since, when `at` may hold another trace's program.
    pub fn release_held(&mut self, generation: u64, at: u64) {
        if generation == self.clears {
            self.release(at);
        }
    }

    /// One trace no longer names the program at `at`.
    pub fn release(&mut self, at: u64) {
        self.edits += 1;
        self.note(|c| Event::Release {
            hash: c.hash_at(at),
            at,
        });
        if let Some(r) = self.resident.iter_mut().find(|r| r.at == at) {
            r.held = r.held.saturating_sub(1);
            self.changes += 1;
        }
    }

    /// The count [`ProgramCache::restore`]s are stamped with: unchanged, every program restored
    /// since is still there and held.
    pub fn changes(&self) -> u64 {
        self.changes
    }

    /// The capture in progress holds the program at `at`: it stays until
    /// [`ProgramCache::unprotect_all`].
    pub fn protect(&mut self, at: u64) {
        self.edits += 1;
        self.any_protected = true;
        self.note(|c| Event::Protect {
            hash: c.hash_at(at),
            at,
        });
        if let Some(r) = self.resident.iter_mut().find(|r| r.at == at) {
            r.protected = true;
        }
    }

    /// The capture ended: its programs are held as any trace's are.
    pub fn unprotect_all(&mut self) {
        self.note(|_| Event::UnprotectAll);
        self.edits += 1;
        self.any_protected = false;
        for r in &mut self.resident {
            r.protected = false;
        }
    }

    /// The words and hash of the program at `at`, if one is resident there.
    pub fn resident_at(&self, at: u64) -> Option<(Arc<[u32]>, u64)> {
        self.resident
            .iter()
            .find(|r| r.at == at)
            .map(|r| (r.words.clone(), r.hash))
    }

    /// Every program resident, the least recently used first: what
    /// `Session::programs_aside` takes out for a measurement and puts back.
    pub fn programs(&self) -> Vec<Kept> {
        let mut all: Vec<&Resident> = self.resident.iter().collect();
        all.sort_by_key(|r| r.last_use);
        all.into_iter()
            .map(|r| Kept {
                at: r.at,
                words: r.words.clone(),
                hash: r.hash,
                held: r.held,
                protected: r.protected,
            })
            .collect()
    }

    /// Does a program the capture in progress protects lie in `[at, at + bytes)`?
    pub fn protected_across(&self, at: u64, bytes: u64) -> bool {
        if !self.any_protected {
            return false;
        }
        self.resident.iter().any(|r| {
            let len = (r.words.len() as u64 * 4).next_multiple_of(ALIGN);
            r.protected && r.at < at + bytes && at < r.at + len
        })
    }

    /// Bytes fenced ([`ProgramCache::restore_queued`]) until nothing queued runs.
    pub fn fenced_bytes(&self) -> u64 {
        self.fenced.iter().map(|&(_, l)| l).sum()
    }

    /// Nothing in flight names any program any more: the fenced bytes are free again too.
    pub fn unpin_all(&mut self) {
        self.note(|_| Event::UnpinAll);
        self.idle = true;
        for r in &mut self.resident {
            r.pinned = false;
        }
        for (at, len) in std::mem::take(&mut self.fenced) {
            release(&mut self.free, at, len);
        }
    }

    /// From now until `set_reserving(false)`, every program placed or hit is reserved: kept
    /// whatever unpins or clears, until [`ProgramCache::unreserve_all`]. For an op whose units
    /// wait on each other's credits (`Session::place_linked`): all its lists' programs must stay
    /// resident together until every unit's lists are queued.
    pub fn set_reserving(&mut self, on: bool) {
        self.note(|_| Event::Reserving(on));
        self.edits += 1;
        self.reserving = on;
        self.any_reserved |= on;
    }

    /// The op whose programs were reserved is queued: they are pinned or held as any are.
    pub fn unreserve_all(&mut self) {
        if !self.any_reserved {
            return;
        }
        self.note(|_| Event::UnreserveAll);
        self.edits += 1;
        (self.reserving, self.any_reserved) = (false, false);
        for r in &mut self.resident {
            r.reserved = false;
        }
    }

    /// Bytes reserved ([`ProgramCache::set_reserving`]).
    pub fn reserved_bytes(&self) -> u64 {
        self.resident
            .iter()
            .filter(|r| r.reserved)
            .map(|r| (r.words.len() as u64 * 4).next_multiple_of(ALIGN))
            .sum()
    }

    /// Evict everything no trace holds: room made at once, as
    /// [`ProgramCache::clear`] would, but for the programs a trace names.
    pub fn clear_unheld(&mut self) {
        self.note(|_| Event::ClearUnheld);
        while let Some(i) = self
            .resident
            .iter()
            .position(|r| r.held == 0 && !r.reserved)
        {
            self.evict(i);
        }
    }

    /// Evict everything nothing in flight runs and the capture in progress does not protect,
    /// programs traces hold too (a replay restores them, `Session::replay`): what a capture
    /// refused by its own programs scattered between others' ([`Room::largest`]) is taken again
    /// in, so first fit packs its programs from the region's base.
    pub fn clear_unprotected(&mut self) {
        self.note(|_| Event::ClearUnprotected);
        while let Some(i) = self
            .resident
            .iter()
            .position(|r| !r.pinned && !r.protected && !r.reserved)
        {
            self.evict(i);
        }
    }

    /// [`ProgramCache::clear`], over `region` from now on: a gate's smaller cache. Its counters go
    /// on (a trace's holds and restore stamp name the cache's earlier life, so it restores).
    pub fn resize(&mut self, region: Region) {
        self.clear();
        let mut resized = ProgramCache::new(region);
        resized.stats = self.stats;
        (resized.clears, resized.changes) = (self.clears, self.changes);
        resized.edits = self.edits + 1;
        resized.log = self.log.take();
        *self = resized;
    }

    /// Forget everything: the tile was reset, and what is in its L1 is no
    /// longer the host's to vouch for.
    pub fn clear(&mut self) {
        self.note(|_| Event::Clear);
        let (stats, clears, changes) = (self.stats, self.clears + 1, self.changes + 1);
        let edits = self.edits + 1;
        let log = self.log.take();
        *self = ProgramCache::new(self.region);
        self.stats = stats;
        self.clears = clears;
        self.changes = changes;
        self.edits = edits;
        self.log = log;
    }

    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    /// Bytes of programs resident.
    pub fn resident_bytes(&self) -> u64 {
        self.resident.iter().map(|r| r.words.len() as u64 * 4).sum()
    }

    /// Bytes of the program at `at`, if one is resident there.
    pub fn program_bytes(&self, at: u64) -> Option<u64> {
        self.resident
            .iter()
            .find(|r| r.at == at)
            .map(|r| r.words.len() as u64 * 4)
    }

    /// Bytes of programs some trace holds: what no placement may evict.
    pub fn held_bytes(&self) -> u64 {
        self.resident
            .iter()
            .filter(|r| r.held > 0)
            .map(|r| r.words.len() as u64 * 4)
            .sum()
    }

    /// What the cache holds, and the room left once everything the capture in progress does not
    /// protect is evicted: those bytes' largest run (placement is first fit with no compaction, so
    /// protected programs scattered over the region can refuse a program that fits the bytes).
    pub fn room(&self) -> Room {
        let size = |r: &Resident| (r.words.len() as u64 * 4).next_multiple_of(ALIGN);
        let held = self.resident.iter().filter(|r| r.held > 0).map(size).sum();
        let mut kept: Vec<(u64, u64)> = self
            .resident
            .iter()
            .filter(|r| r.protected)
            .map(|r| (r.at, size(r)))
            .collect();
        kept.sort_unstable();
        let (mut at, mut largest, mut protected) = (self.region.base.next_multiple_of(ALIGN), 0, 0);
        for &(start, bytes) in &kept {
            largest = largest.max(start.saturating_sub(at));
            protected += bytes;
            at = at.max(start + bytes);
        }
        largest = largest.max(self.region.end.saturating_sub(at));
        let (mut others, mut busy, mut used) = (0, 0, 0);
        for r in &self.resident {
            used += size(r);
            if r.protected {
            } else if r.held > 0 {
                others += size(r);
            } else if r.pinned || r.reserved {
                busy += size(r);
            }
        }
        Room {
            region: self.region.len(),
            held,
            protected,
            largest,
            others,
            busy,
            used,
        }
    }
}

/// [`ProgramCache::room`]: what the programs traces hold leave of a cache.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Room {
    /// The region's bytes.
    pub region: u64,
    /// Bytes held by traces, as placed (aligned): evictable, restored by a replay.
    pub held: u64,
    /// Bytes the capture in progress protects.
    pub protected: u64,
    /// The largest run of bytes no protected program covers.
    pub largest: u64,
    /// Bytes other traces hold that the capture in progress does not: evictable once nothing
    /// queued runs them, a replay of theirs putting them back.
    pub others: u64,
    /// Bytes neither protected nor held that queued lists, or the op being queued, run (pinned
    /// or reserved).
    pub busy: u64,
    /// Bytes every resident program takes, as placed: the rest of the region is free.
    pub used: u64,
}

impl Room {
    /// Who has the region's bytes, for a refusal: the capture's, other traces', in flight, and
    /// free (the rest resident is unheld and evictable).
    pub fn who(&self) -> String {
        format!(
            "of its {} bytes the capture in progress holds {}, other traces {}, queued work {}, \
             {} are free",
            self.region,
            self.protected,
            self.others,
            self.busy,
            self.region.saturating_sub(self.used)
        )
    }
}
