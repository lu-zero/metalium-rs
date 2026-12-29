//! The log of what a cache did, for the tools that replay it.

use super::{CacheError, Placed, ProgramCache, Resident};

/// What a placement or a restore did, as an [`Event`] records it.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Outcome {
    Hit(u64),
    Upload(u64),
    Bypass,
    Full,
}

impl Outcome {
    pub(super) fn of(r: &Result<Placed, CacheError>) -> Self {
        match r {
            Ok(Placed::Hit(at)) => Outcome::Hit(*at),
            Ok(Placed::Upload(at)) => Outcome::Upload(*at),
            Ok(Placed::Bypass) => Outcome::Bypass,
            Err(CacheError::Full { .. }) => Outcome::Full,
        }
    }
}

/// One call a cache took, recorded while [`ProgramCache::set_log`] is on (what a failed build of
/// `silicon_bench_models` writes, `TT_GEN_PROGRAM_LOG`). Programs are named by their [`hash`] and
/// word count.
///
/// [`hash`]: super::hash
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Event {
    Place {
        hash: u64,
        words: u32,
        held_too: bool,
        result: Outcome,
    },
    Restore {
        hash: u64,
        words: u32,
        at: u64,
        evict: bool,
        result: Outcome,
    },
    /// [`ProgramCache::restore_queued`].
    RestoreQueued {
        hash: u64,
        words: u32,
        at: u64,
        result: Outcome,
    },
    Hold {
        hash: u64,
        at: u64,
    },
    Release {
        hash: u64,
        at: u64,
    },
    Protect {
        hash: u64,
        at: u64,
    },
    UnprotectAll,
    UnpinAll,
    /// [`ProgramCache::set_reserving`].
    Reserving(bool),
    /// [`ProgramCache::unreserve_all`].
    UnreserveAll,
    ClearUnheld,
    ClearUnprotected,
    Clear,
    /// A program resident when logging began, as it was: the state the log starts from, least
    /// recently used first (the order eviction takes them in).
    Resident {
        hash: u64,
        words: u32,
        at: u64,
        held: u32,
        protected: bool,
        pinned: bool,
    },
}

impl Event {
    /// One line of tab-separated fields: the kind, then its fields in order ([`Event::parse`]).
    pub fn line(&self) -> String {
        let o = |r: &Outcome| match r {
            Outcome::Hit(at) => format!("hit\t{at}"),
            Outcome::Upload(at) => format!("upload\t{at}"),
            Outcome::Bypass => "bypass\t0".into(),
            Outcome::Full => "full\t0".into(),
        };
        match self {
            Event::Place {
                hash,
                words,
                held_too,
                result,
            } => format!("place\t{hash}\t{words}\t{}\t{}", *held_too as u8, o(result)),
            Event::Restore {
                hash,
                words,
                at,
                evict,
                result,
            } => format!(
                "restore\t{hash}\t{words}\t{at}\t{}\t{}",
                *evict as u8,
                o(result)
            ),
            Event::RestoreQueued {
                hash,
                words,
                at,
                result,
            } => format!("restore_queued\t{hash}\t{words}\t{at}\t{}", o(result)),
            Event::Hold { hash, at } => format!("hold\t{hash}\t{at}"),
            Event::Release { hash, at } => format!("release\t{hash}\t{at}"),
            Event::Protect { hash, at } => format!("protect\t{hash}\t{at}"),
            Event::UnprotectAll => "unprotect_all".into(),
            Event::UnpinAll => "unpin_all".into(),
            Event::Reserving(on) => format!("reserving\t{}", *on as u8),
            Event::UnreserveAll => "unreserve_all".into(),
            Event::ClearUnheld => "clear_unheld".into(),
            Event::ClearUnprotected => "clear_unprotected".into(),
            Event::Clear => "clear".into(),
            Event::Resident {
                hash,
                words,
                at,
                held,
                protected,
                pinned,
            } => format!(
                "resident\t{hash}\t{words}\t{at}\t{held}\t{}\t{}",
                *protected as u8, *pinned as u8
            ),
        }
    }

    /// The event [`Event::line`] wrote, if `line` is one.
    pub fn parse(line: &str) -> Option<Event> {
        let f: Vec<&str> = line.split('\t').collect();
        let n = |i: usize| f.get(i)?.parse::<u64>().ok();
        let b = |i: usize| Some(n(i)? != 0);
        let o = |i: usize| {
            let at = n(i + 1)?;
            Some(match *f.get(i)? {
                "hit" => Outcome::Hit(at),
                "upload" => Outcome::Upload(at),
                "bypass" => Outcome::Bypass,
                "full" => Outcome::Full,
                _ => return None,
            })
        };
        Some(match *f.first()? {
            "place" => Event::Place {
                hash: n(1)?,
                words: n(2)? as u32,
                held_too: b(3)?,
                result: o(4)?,
            },
            "restore" => Event::Restore {
                hash: n(1)?,
                words: n(2)? as u32,
                at: n(3)?,
                evict: b(4)?,
                result: o(5)?,
            },
            "restore_queued" => Event::RestoreQueued {
                hash: n(1)?,
                words: n(2)? as u32,
                at: n(3)?,
                result: o(4)?,
            },
            "hold" => Event::Hold {
                hash: n(1)?,
                at: n(2)?,
            },
            "release" => Event::Release {
                hash: n(1)?,
                at: n(2)?,
            },
            "protect" => Event::Protect {
                hash: n(1)?,
                at: n(2)?,
            },
            "unprotect_all" => Event::UnprotectAll,
            "unpin_all" => Event::UnpinAll,
            "reserving" => Event::Reserving(b(1)?),
            "unreserve_all" => Event::UnreserveAll,
            "clear_unheld" => Event::ClearUnheld,
            "clear_unprotected" => Event::ClearUnprotected,
            "clear" => Event::Clear,
            "resident" => Event::Resident {
                hash: n(1)?,
                words: n(2)? as u32,
                at: n(3)?,
                held: n(4)? as u32,
                protected: b(5)?,
                pinned: b(6)?,
            },
            _ => return None,
        })
    }
}

impl ProgramCache {
    /// Record every call from now on ([`Event`]), or stop and drop what was recorded. A log
    /// begun on a cache that holds programs starts with them ([`Event::Resident`]).
    pub fn set_log(&mut self, on: bool) {
        self.log = match (on, self.log.take()) {
            (false, _) => None,
            (true, Some(log)) => Some(log),
            (true, None) => {
                let mut by_use: Vec<&Resident> = self.resident.iter().collect();
                by_use.sort_by_key(|r| r.last_use);
                Some(
                    by_use
                        .into_iter()
                        .map(|r| Event::Resident {
                            hash: r.hash,
                            words: r.words.len() as u32,
                            at: r.at,
                            held: r.held,
                            protected: r.protected,
                            pinned: r.pinned,
                        })
                        .collect(),
                )
            }
        };
    }

    /// What was recorded since the last take, emptied (logging stays as it was).
    pub fn take_log(&mut self) -> Vec<Event> {
        self.log.as_mut().map(std::mem::take).unwrap_or_default()
    }

    pub(super) fn note(&mut self, event: impl FnOnce(&Self) -> Event) {
        if let Some(mut log) = self.log.take() {
            log.push(event(self));
            self.log = Some(log);
        }
    }

    pub(super) fn hash_at(&self, at: u64) -> u64 {
        self.resident
            .iter()
            .find(|r| r.at == at)
            .map_or(0, |r| r.hash)
    }
}
