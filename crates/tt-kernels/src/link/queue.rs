//! Queue mode: a list of transfers on the sender's end, sent as its doorbell is rung
//! (`tt_isa::eth::mover::queue`).

use tt_device::{Device, Transport, Window};
use tt_isa::eth::mover;
use tt_isa::noc::{Noc0, NocCoord};

use super::error::{LinkError, Result};
use super::transfer::{
    check_credit_word, check_lengths, dest_words, signal_words, source_words, stage_offsets,
    vectored_bytes, Dest, Doorbell, Encoded, Entry, Source, Transfer,
};
use super::{Dir, Mover};

impl Mover {
    /// Load `list` into the sending end of `dir` and turn queue mode on
    /// ([`mover::queue`]): the next transfer this end sends is the list's
    /// first entry, and transfer `n` goes once `doorbell` reaches `n` and every
    /// earlier send is acknowledged. `limit`, when nonzero, is the last
    /// transfer to send. Returns [`mover::queue::ISSUED`], the count the
    /// list starts after: its first entry goes once the doorbell passes it.
    ///
    /// After host-posted sends in that direction only once every one is
    /// acknowledged (its numbers go on from theirs). A list may be
    /// reloaded only while the end is idle -- its old doorbell not ahead of
    /// what it has sent -- so nothing pending is dropped or sent from the wrong
    /// list. A new doorbell already past it sends from the new list at once:
    /// that is how a chain whose doorbells are also its arrival words starts
    /// (set each word, then load), since a host write to a word an E1 adds to
    /// can overwrite an addition in flight (`silicon_bench_eth_hop`'s
    /// `exchange`, run `1795962449`). Every entry is checked here, so the mover
    /// is never handed one it would refuse.
    pub fn load_queue<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        doorbell: Doorbell,
        list: &[Transfer],
        limit: u32,
    ) -> Result<u32> {
        let entries: Vec<Entry> = list.iter().map(|&t| Entry::One(t)).collect();
        self.load_entries(d, w, dir, doorbell, &entries, limit)
    }

    /// [`Mover::load_queue`] for a list that may hold vectored entries
    /// ([`Entry::Pieces`]), whose pieces are laid from the first of
    /// `mover::queue::PIECES_AT`, right after the entries (`mover::queue::fits`).
    /// A list the region does not hold is streamed instead ([`Mover::stream_start`]).
    pub fn load_entries<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        doorbell: Doorbell,
        list: &[Entry],
        limit: u32,
    ) -> Result<u32> {
        self.queue_may_follow_posts(d, w, dir)?;
        if list.is_empty() || list.len() > mover::queue::MAX as usize {
            return Err(LinkError::Invalid("a queue holds 1..=queue::MAX transfers"));
        }
        let encoded = self.encode(list)?;
        let mut bytes = Vec::with_capacity(list.len() * mover::queue::ENTRY_BYTES as usize);
        let mut pieces: Vec<u8> = Vec::new();
        let mut n_pieces = 0u32;
        for e in &encoded {
            bytes.extend_from_slice(&e.entry_bytes(n_pieces));
            pieces.extend_from_slice(&e.piece_bytes());
            n_pieces += e.pieces();
        }
        if !mover::queue::fits(list.len() as u32, n_pieces) {
            return Err(LinkError::Invalid(
                "a queue's entries and pieces exceed its descriptors (queue::fits)",
            ));
        }
        self.configure(
            d,
            w,
            dir,
            doorbell,
            list.len() as u32,
            (&bytes, &pieces),
            |_| limit,
        )
    }

    /// A queue (loaded or streamed) may start in `dir`: its sends number on from the end's `SENT`
    /// and wait for `ACKED == SENT`, so host-posted sends before it are harmless once every one
    /// is acknowledged (a mesh's bring-up proof, `crate::mesh`); after it none is taken
    /// ([`Mover::post`]), so only the first queue asks.
    pub(crate) fn queue_may_follow_posts<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
    ) -> Result<()> {
        if self.one_way.is_some_and(|(way, _)| way != dir) {
            return Err(LinkError::Invalid(
                "this link's queue sends the other way (Mover::start_one_way)",
            ));
        }
        let (tile, i) = self.end(dir);
        if self.posted[i] && !self.queued[i] {
            let acked = d.read32(w, tile.coord(), mover::ACKED)?;
            if acked != self.seq[i] {
                return Err(LinkError::Invalid(
                    "a queue follows host-posted sends in its direction only once every one \
                     is acknowledged",
                ));
            }
        }
        Ok(())
    }

    /// Check and encode each entry of a list, as the mover would read it
    /// ([`Mover::load_entries`] and [`Mover::stream_start`] alike): every
    /// coordinate, length and alignment the mover checks, and no piece naming
    /// the staging or landing buffer, so the mover is never handed an entry it
    /// would refuse.
    pub fn encode(&self, list: &[Entry]) -> Result<Vec<Encoded>> {
        list.iter().map(|e| self.encode_one(e)).collect()
    }

    fn encode_one(&self, e: &Entry) -> Result<Encoded> {
        Ok(match e {
            Entry::One(_) if self.one_way.is_some() => {
                return Err(LinkError::Invalid(
                    "a window's transfers are vectored entries (Entry::Pieces)",
                ));
            }
            Entry::One(t) => {
                let (sx, sy, sa) = source_words(t.src, t.len, self.niu)?;
                let (dx, dy, da) = dest_words(t.dst, t.len, self.niu)?;
                check_lengths(t.len, sa, da)?;
                let (sig, sig_addr) = signal_words(t.signal, self.niu)?;
                Encoded {
                    words: [
                        mover::queue::xy(sx as u8, sy as u8),
                        sa,
                        mover::queue::xy(dx as u8, dy as u8),
                        da,
                        t.len,
                        sig,
                        sig_addr,
                        0,
                    ],
                    pieces: Vec::new(),
                }
            }
            Entry::Pieces { pieces: ps, signal } => {
                if ps.is_empty() {
                    return Err(LinkError::Invalid("a vectored entry with no pieces"));
                }
                if vectored_bytes(ps) > u64::from(self.max_transfer()) {
                    return Err(LinkError::Invalid(
                        "a vectored entry's data and pieces exceed one transfer",
                    ));
                }
                let (offs, data) = stage_offsets(ps);
                let mut pieces = Vec::with_capacity(ps.len());
                for (p, off) in ps.iter().zip(offs) {
                    if matches!(p.src, Source::Staged) || matches!(p.dst, Dest::Landed) {
                        return Err(LinkError::Invalid(
                            "a piece names the staging or landing buffer",
                        ));
                    }
                    let (sx, sy, sa) = source_words(p.src, p.len, self.niu)?;
                    let (dx, dy, da) = dest_words(p.dst, p.len, self.niu)?;
                    check_lengths(p.len, sa, da)?;
                    pieces.push(mover::queue::piece_words(
                        mover::queue::xy(sx as u8, sy as u8),
                        sa,
                        mover::queue::xy(dx as u8, dy as u8),
                        da,
                        off,
                        p.len,
                    ));
                }
                let (sig, sig_addr) = signal_words(*signal, self.niu)?;
                let v = mover::queue::xy(mover::queue::VECTORED as u8, 0);
                // `words[1]`, the first piece, is set where the pieces are laid.
                Encoded {
                    words: [v, 0, v, ps.len() as u32, data, sig, sig_addr, 0],
                    pieces,
                }
            }
        })
    }

    /// Turn the end of `dir`'s queue on with `slots` entries: the end idle
    /// (a reload's rule), `entries` (from [`mover::queue::LIST`]) and
    /// `pieces` (from [`mover::queue::pieces_at`]`(slots)`) written and
    /// fenced, the doorbell, `limit(issued)`, `READY` and `BASE` written and
    /// fenced, then `LEN`. Returns `ISSUED`, the count the list starts after.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn configure<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        doorbell: Doorbell,
        slots: u32,
        (entries, pieces): (&[u8], &[u8]),
        limit: impl FnOnce(u32) -> u32,
    ) -> Result<u32> {
        let (tile, i) = self.end(dir);
        let (bx, by, baddr) = match doorbell {
            Doorbell::Ready => (mover::NO_TILE, 0, 0),
            Doorbell::Tensix(c, addr) => {
                check_credit_word(c, addr)?;
                (c.x() as u32, c.y() as u32, addr)
            }
        };
        let c = tile.coord();
        let issued = d.read32(w, c, mover::queue::ISSUED)?;
        let ahead = |v: u32| (v.wrapping_sub(issued) as i32) > 0;
        if self.queued[i] {
            let old = self.doorbell_value(d, w, c)?;
            if ahead(old) {
                return Err(LinkError::Invalid(
                    "the queue still has transfers to send: reload only when idle",
                ));
            }
            d.write32(w, c, mover::queue::LEN, 0)?;
            let _ = d.read32(w, c, mover::queue::LEN)?;
        }
        // The local doorbell is raised to what has been sent, never lowered:
        // a count the host set before the load (fenced, while nothing can add
        // to it) stays, as a Tensix doorbell's does.
        let ready = {
            let r = d.read32(w, c, mover::queue::READY)?;
            if ahead(r) {
                r
            } else {
                issued
            }
        };
        let pieces_at = mover::queue::pieces_at(slots);
        if mover::queue::LIST + entries.len() as u64 == pieces_at {
            // One write when the pieces follow the entries (a loaded list).
            let bytes = [entries, pieces].concat();
            d.eth_write_fenced(w, tile, mover::queue::LIST, &bytes)?;
        } else {
            d.eth_write_fenced(w, tile, mover::queue::LIST, entries)?;
            if !pieces.is_empty() {
                d.eth_write_fenced(w, tile, pieces_at, pieces)?;
            }
        }
        for (addr, v) in [
            (mover::queue::PIECES_AT, pieces_at as u32),
            (mover::queue::DOORBELL_X, bx),
            (mover::queue::DOORBELL_Y, by),
            (mover::queue::DOORBELL_ADDR, baddr),
            (mover::queue::LIMIT, limit(issued)),
            (mover::queue::READY, ready),
            (mover::queue::BASE, issued),
        ] {
            d.write32(w, c, addr, v)?;
        }
        // Posted: every word above must have landed before E1 sees `LEN`.
        let _ = d.read32(w, c, mover::queue::BASE)?;
        d.write32(w, c, mover::queue::LEN, slots)?;
        let _ = d.read32(w, c, mover::queue::LEN)?;
        self.queued[i] = true;
        Ok(issued)
    }

    /// The doorbell an end's queue is configured with, read now.
    pub(super) fn doorbell_value<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        c: NocCoord<Noc0>,
    ) -> Result<u32> {
        let x = d.read32(w, c, mover::queue::DOORBELL_X)?;
        if x == mover::NO_TILE {
            return Ok(d.read32(w, c, mover::queue::READY)?);
        }
        let y = d.read32(w, c, mover::queue::DOORBELL_Y)?;
        let addr = d.read32(w, c, mover::queue::DOORBELL_ADDR)?;
        let at = NocCoord::<Noc0>::new(x as u8, y as u8)
            .ok_or(LinkError::Invalid("the configured doorbell's coordinate"))?;
        Ok(d.read32(w, at, u64::from(addr))?)
    }

    /// Set the sending end's local doorbell ([`Doorbell::Ready`]) to `count`:
    /// transfers up to `count` may go.
    pub fn ring<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        count: u32,
    ) -> Result<()> {
        let c = self.end(dir).0.coord();
        d.write32(w, c, mover::queue::READY, count)?;
        Ok(())
    }

    /// Move the sending end's bound ([`mover::queue::LIMIT`]).
    pub fn set_queue_limit<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        limit: u32,
    ) -> Result<()> {
        let c = self.end(dir).0.coord();
        d.write32(w, c, mover::queue::LIMIT, limit)?;
        Ok(())
    }

    /// Transfers the sending end of `dir` has sent from its queue.
    pub fn queue_issued<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
    ) -> Result<u32> {
        Ok(d.read32(w, self.end(dir).0.coord(), mover::queue::ISSUED)?)
    }
}
