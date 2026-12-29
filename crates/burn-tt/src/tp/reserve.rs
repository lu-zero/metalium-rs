//! The gather reserve: destinations of exchanges, handed out by the cross-card rules (the module docs of
//! [`super`]).

use tt_kernels::tensor::Elem;

/// Who may take a free run of a reserve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Owner {
    /// Eager work, or a capture (which then keeps it).
    Eager,
    /// Capture (then trace) `k` alone, until it is released: its replays write it. Not shared
    /// between traces: a trace's outputs are held past its replays, and another trace's replay
    /// reusing their slots as a temporary would overwrite them. So the reserve is the eager
    /// work's plus each kept trace's own, each bounded by its gathers in flight (a run is free
    /// again two exchanges on) and its outputs.
    Trace(u64),
}

/// A free run of tiles of a reserve, `t0` counted over its chunks end to end.
#[derive(Clone, Copy, Debug)]
pub(super) struct Run {
    t0: usize,
    n: usize,
    /// The first exchange count at which it may be a destination again.
    pub(super) ready: u64,
    pub(super) owner: Owner,
}

/// One element's gather destinations: chunks of `[1, tiles * 32]` a card, never freed, grown as
/// the work needs them (a full sync of both cards first: the new slots have no reader on
/// either), whose runs of tiles are handed out by the cross-card rules (module docs).
pub(super) struct Reserve {
    pub(super) elem: Elem,
    /// Each chunk's first tile and tiles.
    chunks: Vec<(usize, usize)>,
    pub(super) free: Vec<Run>,
}

impl Reserve {
    pub(super) fn new(elem: Elem) -> Self {
        Reserve {
            elem,
            chunks: Vec::new(),
            free: Vec::new(),
        }
    }

    pub(super) fn tiles(&self) -> usize {
        self.chunks.iter().map(|c| c.1).sum()
    }

    /// The chunk tile `t` is in, and its place there.
    pub(super) fn chunk_of(&self, t: usize) -> (usize, usize) {
        let i = self
            .chunks
            .iter()
            .position(|&(s, n)| (s..s + n).contains(&t))
            .expect("a tile of the reserve");
        (i, t - self.chunks[i].0)
    }

    pub(super) fn grow(&mut self, tiles: usize) -> usize {
        let start = self.tiles();
        self.chunks.push((start, tiles));
        self.free.push(Run {
            t0: start,
            n: tiles,
            ready: 0,
            owner: Owner::Eager,
        });
        self.merge();
        self.chunks.len() - 1
    }

    /// A run of `n` tiles at exchange count `now`, for eager work or capture `capture`.
    pub(super) fn take(&mut self, n: usize, now: u64, capture: Option<u64>) -> Option<usize> {
        let i = self.free.iter().position(|r| {
            r.n >= n
                && r.ready <= now
                && (r.owner == Owner::Eager || capture.is_some_and(|k| r.owner == Owner::Trace(k)))
        })?;
        let r = self.free[i];
        if r.n == n {
            self.free.remove(i);
        } else {
            self.free[i].t0 += n;
            self.free[i].n -= n;
        }
        Some(r.t0)
    }

    pub(super) fn give(&mut self, t0: usize, n: usize, ready: u64, owner: Owner) {
        self.free.push(Run {
            t0,
            n,
            ready,
            owner,
        });
        self.merge();
    }

    /// Adjacent free runs of one chunk, one owner and one readiness made one (a run's readiness is
    /// never raised to its neighbour's: the whole reserve would wait for its last freed run).
    pub(super) fn merge(&mut self) {
        self.free.sort_by_key(|r| r.t0);
        let mut merged: Vec<Run> = Vec::new();
        for r in std::mem::take(&mut self.free) {
            match merged.last_mut() {
                Some(m)
                    if m.t0 + m.n == r.t0
                        && m.owner == r.owner
                        && m.ready == r.ready
                        && self.chunk_of(m.t0).0 == self.chunk_of(r.t0).0 =>
                {
                    m.n += r.n;
                }
                _ => merged.push(r),
            }
        }
        self.free = merged;
    }
}

/// A gather's destination: a run of a reserve.
#[derive(Clone, Copy, Debug)]
pub(super) struct Gather {
    pub(super) reserve: usize,
    pub(super) t0: usize,
    pub(super) n: usize,
    /// Made in capture `k`: trace `k`'s, which its replays write.
    pub(super) trace: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reserve(tiles: usize) -> Reserve {
        let mut r = Reserve::new(Elem::F32);
        r.grow(tiles);
        r
    }

    #[test]
    fn a_freed_destination_waits_two_exchanges() {
        let mut r = reserve(4);
        assert_eq!(r.take(4, 0, None), Some(0));
        // Freed after exchange 3: free again for exchange 5, not 4.
        r.give(0, 4, 4, Owner::Eager);
        assert!(r.take(4, 3, None).is_none(), "the next exchange");
        assert!(r.take(4, 4, None).is_some(), "the one after");
    }

    #[test]
    fn a_freed_run_holds_back_only_itself() {
        let mut r = reserve(8);
        r.take(2, 0, None).unwrap();
        r.give(0, 2, 5, Owner::Eager);
        assert_eq!(r.take(6, 1, None), Some(2));
    }

    #[test]
    fn a_traces_runs_are_its_own() {
        let mut r = reserve(4);
        let t0 = r.take(2, 0, Some(1)).unwrap();
        r.give(t0, 2, 0, Owner::Trace(1));
        // Eager work takes the other two tiles, never the trace's; nor does another capture.
        assert!(
            r.take(4, 9, Some(1)).is_none(),
            "two runs of two owners stay two"
        );
        assert_eq!(r.take(2, 9, None), Some(2));
        assert!(r.take(2, 9, None).is_none());
        assert!(r.take(2, 9, Some(2)).is_none(), "another trace's");
        assert_eq!(r.take(2, 9, Some(1)), Some(0));
    }

    #[test]
    fn runs_never_span_chunks() {
        let mut r = reserve(2);
        r.grow(2);
        assert_eq!(r.chunks, [(0, 2), (2, 2)]);
        assert!(
            r.take(3, 0, None).is_none(),
            "two chunks of two are not three tiles"
        );
        assert_eq!(r.chunk_of(3), (1, 1));
    }
}
