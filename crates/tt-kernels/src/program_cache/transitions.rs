//! What a trace's replay leaves of the cache, kept once and put back whole.

use std::collections::{BTreeMap, HashMap};

use super::allocator::release;
use super::{CacheStats, ProgramCache};

/// What one replay of a segmented trace does to a cache that the same trace's last replay left, with
/// nothing between ([`ProgramCache::settle`]): all of it relative, so each such replay repeats it.
/// A few words a resident program, and the cache's region bounds those.
#[derive(Clone, Debug)]
pub struct Settled {
    /// The cache's [`ProgramCache::edits`] it holds at.
    pub(super) edits: u64,
    /// The cache's contents it holds at ([`ProgramCache::fingerprint`]), once known: a cache that
    /// other traces' walks left as this replay finds it, by another path, takes it too. Noted at
    /// its first replay at [`Settled::edits`] ([`ProgramCache::note_settled`]).
    pub(super) holds_at: Option<u64>,
    /// For each resident, by address: how far past the clock the replay last used it, none if
    /// never. By address, not by index: a cache of the same contents by another path may list
    /// its residents in another order.
    uses: Vec<(u64, Option<u64>)>,
    clock: u64,
    changes: u64,
    stats: CacheStats,
    /// The free ranges and the fences while the replay runs.
    free: BTreeMap<u64, u64>,
    fenced: Vec<(u64, u64)>,
}

impl Settled {
    /// The bytes it keeps on the host, about.
    pub fn host_bytes(&self) -> u64 {
        (self.uses.len() * 16 + (self.free.len() + self.fenced.len()) * 16) as u64
    }

    /// For a gate: the same with its last used program's use forgotten and its fences dropped, as a
    /// wrong record would have it.
    #[doc(hidden)]
    pub fn probe_wrong(&mut self) {
        if let Some((_, u)) = self.uses.iter_mut().rev().find(|(_, u)| u.is_some()) {
            *u = None;
        }
        self.fenced.clear();
    }
}

/// A cache where a walk begins, for [`ProgramCache::transition`]: its fingerprint and counts.
#[derive(Clone, Copy, Debug)]
pub struct Start {
    from: u64,
    clock: u64,
    changes: u64,
    edits: u64,
    stats: CacheStats,
}

/// What a walk did to a cache it found at one fingerprint ([`ProgramCache::fingerprint`]),
/// whatever calls left it there: a walk of the same calls from a cache of that fingerprint does
/// the same ([`ProgramCache::transit`]). A trace's replay after another trace's, recorded once:
/// the cache it leaves, with its clock and counts relative to where it began.
#[derive(Clone)]
pub struct Transition {
    from: u64,
    /// The clock the walk began at: what the cache it left last used after it, the walk used.
    start: u64,
    end: ProgramCache,
    changes: u64,
    edits: u64,
    stats: CacheStats,
}

impl Transition {
    /// The fingerprint it starts from.
    pub fn from(&self) -> u64 {
        self.from
    }

    /// For a gate: the same with the last program the walk used forgotten, as a wrong record would
    /// have it.
    #[doc(hidden)]
    pub fn probe_wrong(&mut self) {
        let start = self.start;
        if let Some(r) = (self.end.resident.iter_mut())
            .filter(|r| r.last_use > start)
            .max_by_key(|r| r.last_use)
        {
            r.last_use = start;
        }
    }
}

/// A cache before a replay's walk, for [`ProgramCache::settle`].
pub struct Before {
    cache: ProgramCache,
}

impl ProgramCache {
    /// The count that says whether anything but the same trace's replay touched the cache.
    pub fn edits(&self) -> u64 {
        self.edits
    }

    /// The cache as it is before a replay's walk, for [`ProgramCache::settle`] after it.
    pub fn before(&self) -> Before {
        Before {
            cache: ProgramCache {
                log: None,
                ..self.clone()
            },
        }
    }

    /// What the walk since `before` did, if a replay that finds the cache as this one leaves it
    /// would do exactly the same: the walk began with nothing in flight, and the programs resident,
    /// their addresses and holds are what they were. `None` otherwise (the trace's first replay
    /// after anything else used the cache), and while logging: a log holds every call.
    pub fn settle(&self, before: &Before) -> Option<Settled> {
        let b = &before.cache;
        let programs = |c: &ProgramCache| {
            let mut v: Vec<_> = c
                .resident
                .iter()
                .map(|r| (r.at, r.hash, r.words.len(), r.held, r.protected, r.reserved))
                .collect();
            v.sort_unstable();
            v
        };
        if !b.idle || b.any_protected || b.any_reserved || self.log.is_some() {
            return None;
        }
        if b.clears != self.clears || programs(b) != programs(self) {
            return None;
        }
        let mut uses: Vec<(u64, Option<u64>)> = self
            .resident
            .iter()
            .map(|r| (r.at, r.last_use.checked_sub(b.clock).filter(|&d| d > 0)))
            .collect();
        uses.sort_unstable_by_key(|&(at, _)| at);
        Some(Settled {
            edits: self.edits,
            holds_at: None,
            uses,
            clock: self.clock - b.clock,
            changes: self.changes - b.changes,
            stats: self.stats.since(b.stats),
            free: self.free.clone(),
            fenced: self.fenced.clone(),
        })
    }

    /// Would [`ProgramCache::replay_settled`] take `s`: nothing touched the cache since the replay
    /// it records, and nothing of it is in flight.
    pub fn is_settled(&self, s: &Settled) -> bool {
        self.idle
            && self.log.is_none()
            && (self.edits == s.edits || s.holds_at == Some(self.fingerprint()))
    }

    /// Note in `s` the contents it holds at ([`Settled::holds_at`]), if this cache is at its
    /// edits: nothing but the same trace's replays touched it since `s` was made.
    pub fn note_settled(&self, s: &mut Settled) {
        if s.holds_at.is_none() && self.edits == s.edits && self.idle && self.log.is_none() {
            s.holds_at = Some(self.fingerprint());
        }
    }

    /// Nothing is pinned or fenced: [`ProgramCache::unpin_all`] would change nothing.
    pub fn idle(&self) -> bool {
        self.idle
    }

    /// Where a walk begins, for [`ProgramCache::transition`] after it. `with`: anything else its
    /// calls read (a restore's leave to evict), kept with the fingerprint.
    pub fn start(&self, with: u64) -> Start {
        Start {
            from: self.key(with),
            clock: self.clock,
            changes: self.changes,
            edits: self.edits,
            stats: self.stats,
        }
    }

    /// What the walk since `start` did, for a walk of the same calls from a cache of the same
    /// fingerprint: `None` while logging (a log holds every call).
    pub fn transition(&self, start: &Start) -> Option<Transition> {
        if self.log.is_some() {
            return None;
        }
        Some(Transition {
            from: start.from,
            start: start.clock,
            end: ProgramCache {
                log: None,
                ..self.clone()
            },
            changes: self.changes - start.changes,
            edits: self.edits - start.edits,
            stats: self.stats.since(start.stats),
        })
    }

    /// Of `transitions`, the one a walk from this cache, of calls that also read `with`, would
    /// take. None while logging.
    pub fn transition_from<'a>(
        &self,
        transitions: impl IntoIterator<Item = &'a Transition>,
        with: u64,
    ) -> Option<usize> {
        let mut transitions = transitions.into_iter().peekable();
        if self.log.is_some() || transitions.peek().is_none() {
            return None;
        }
        let f = self.key(with);
        transitions.position(|t| t.from == f)
    }

    fn key(&self, with: u64) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.fingerprint(), with).hash(&mut h);
        h.finish()
    }

    /// Take `t` as its walk would ([`ProgramCache::transition_from`] first): the cache it left,
    /// with what the walk used last used past this clock in its order, and what it did not as
    /// this cache last used it.
    pub fn transit(&mut self, t: &Transition, with: u64) {
        assert_eq!(self.key(with), t.from, "a transition from another cache");
        let before: HashMap<u64, u64> = self.resident.iter().map(|r| (r.at, r.last_use)).collect();
        let mut end = ProgramCache {
            log: None,
            ..t.end.clone()
        };
        for r in &mut end.resident {
            r.last_use = match r.last_use > t.start {
                true => self.clock + (r.last_use - t.start),
                // Untouched, so resident before at the same fingerprint; a wrong record may name
                // what was not, which the check against the walk tells.
                false => before.get(&r.at).copied().unwrap_or_default(),
            };
        }
        end.clock = self.clock + (t.end.clock - t.start);
        end.changes = self.changes + t.changes;
        end.edits = self.edits + t.edits;
        end.stats = self.stats;
        end.stats.add(t.stats);
        *self = end;
    }

    /// Everything placement reads, hashed: the region, the free ranges and fences, the clears, the
    /// flags, and each resident's address, program, length, holds, pin, protection, reservation
    /// and rank by last use (evictions read only the order of last uses, and
    /// [`ProgramCache::settle`] only uses past its walk's start). Residents by address, so the
    /// order they are listed in does not count. Not the clock, the last uses themselves, the
    /// counts of edits and changes, or the statistics: two caches of one fingerprint place, evict
    /// and restore alike. By rank, a program no replay touches does not age the fingerprint.
    pub fn fingerprint(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.region.base, self.region.end).hash(&mut h);
        self.free.hash(&mut h);
        let mut fenced = self.fenced.clone();
        fenced.sort_unstable();
        fenced.hash(&mut h);
        (
            self.clears,
            self.idle,
            self.any_protected,
            self.reserving,
            self.any_reserved,
        )
            .hash(&mut h);
        let mut uses: Vec<u64> = self.resident.iter().map(|r| r.last_use).collect();
        uses.sort_unstable();
        uses.dedup();
        let rank = |at: u64| uses.binary_search(&at).unwrap_or_default();
        let mut resident: Vec<_> = self
            .resident
            .iter()
            .map(|r| {
                (
                    r.at,
                    r.hash,
                    r.words.len(),
                    r.held,
                    r.pinned,
                    r.protected,
                    r.reserved,
                    rank(r.last_use),
                )
            })
            .collect();
        resident.sort_unstable();
        resident.hash(&mut h);
        h.finish()
    }

    /// Record a replay of the trace `s` is of, as its walk would ([`ProgramCache::is_settled`]
    /// first): the programs it used pinned and last used in its order, its fences up.
    pub fn replay_settled(&mut self, s: &Settled) {
        assert!(
            self.is_settled(s),
            "a settled replay of a cache since touched"
        );
        for r in &mut self.resident {
            let used = s.uses.binary_search_by_key(&r.at, |&(at, _)| at).ok();
            if let Some(d) = used.and_then(|i| s.uses[i].1) {
                r.last_use = self.clock + d;
                r.pinned = true;
            }
        }
        self.clock += s.clock;
        self.changes += s.changes;
        self.stats.add(s.stats);
        self.free.clone_from(&s.free);
        self.fenced.clone_from(&s.fenced);
        self.idle = false;
    }

    /// How `self` and `other` differ in anything a later call could tell, by name; the order
    /// residents lie in is not.
    pub fn differs(&self, other: &ProgramCache) -> Option<&'static str> {
        let programs = |c: &ProgramCache| {
            let mut v: Vec<_> = c
                .resident
                .iter()
                .map(|r| {
                    let flags = (r.held, r.pinned, r.protected, r.reserved);
                    (r.at, r.hash, r.words.len(), r.last_use, flags)
                })
                .collect();
            v.sort_unstable();
            v
        };
        let fences = |c: &ProgramCache| {
            let mut v = BTreeMap::new();
            c.fenced.iter().for_each(|&(at, len)| {
                release(&mut v, at, len);
            });
            v
        };
        let what = [
            (programs(self) != programs(other), "the resident programs"),
            (self.free != other.free, "the free ranges"),
            (fences(self) != fences(other), "the fenced ranges"),
            (self.clock != other.clock, "the clock"),
            (
                (self.clears, self.changes) != (other.clears, other.changes),
                "the change counts",
            ),
            (self.stats != other.stats, "the counters"),
            (self.idle != other.idle, "whether anything is in flight"),
        ];
        what.into_iter().find(|w| w.0).map(|w| w.1)
    }
}
