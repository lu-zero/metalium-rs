//! The queue: lists placed in the mover's ring, run behind one another, and waited for.

use tt_device::{Device, Transport, Window};
use tt_isa::dm::{self, op};
use tt_isa::noc::NocId;

use super::error::{DmError, Result};
use super::DataMover;

#[cfg(doc)]
use tt_isa::dm::Entry;

/// Where a list of `n` entries fits in the queue's ring (`tt_isa::dm::LIST`,
/// `LIST_MAX` entries) beside the lists in flight, oldest first, the next
/// free entry being `write_at`: after the newest, or wrapped to the start
/// before the oldest. Never across the end: the mover reads a list as one run.
fn ring_room(
    in_flight: &std::collections::VecDeque<(u32, u32, u32)>,
    write_at: u32,
    n: u32,
) -> Option<u32> {
    let max = dm::LIST_MAX;
    let Some(&(_, oldest, _)) = in_flight.front() else {
        return Some(0);
    };
    if write_at > oldest {
        if write_at + n <= max {
            Some(write_at)
        } else if n <= oldest {
            Some(0)
        } else {
            None
        }
    } else if write_at + n <= oldest {
        Some(write_at)
    } else {
        None
    }
}

impl<N: NocId> DataMover<N> {
    /// Run a list of entries ([`Entry`]: reads, writes, transposed tile reads)
    /// as one descriptor: the list is written to L1 in one bulk write, and the
    /// mover waits for all of it before reporting done.
    pub fn run_list<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        entries: &[[u32; 8]],
    ) -> Result<()> {
        for chunk in entries.chunks(dm::LIST_MAX as usize) {
            self.submit_list(d, w, chunk)?;
            self.wait(d, w)?;
        }
        Ok(())
    }

    /// The first half of [`DataMover::run_list`] for at most
    /// `tt_isa::dm::LIST_MAX` entries: check them, write them and start the
    /// mover, without waiting. [`DataMover::wait`] is the other half; the host
    /// can start other tiles' work in between.
    pub fn submit_list<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        entries: &[[u32; 8]],
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        if entries.len() > dm::LIST_MAX as usize {
            return Err(DmError::Invalid(dm::error::LENGTH));
        }
        // The mover's own checks, run first, so a bad entry costs no PCIe.
        self.check(entries)?;
        let bytes: Vec<u8> = entries
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        d.l1_write(w, self.tile, self.mover.list, &bytes)?;
        d.write32(w, self.tile, self.mover.at(dm::OP), op::LIST)?;
        d.write32(w, self.tile, self.mover.at(dm::LEN), entries.len() as u32)?;
        self.seq = self.seq.wrapping_add(1).max(1);
        d.write32(w, self.tile, self.mover.at(dm::SEQ), self.seq)?;
        Ok(())
    }

    /// Queue a list (`tt_isa::self.mover.at(dm::QUEUE_HEAD)`) and return its number, without
    /// waiting for it -- only, if the ring or the slots are full, for the
    /// oldest lists to finish. [`DataMover::wait_for`] waits for a number.
    /// The single-descriptor path ([`DataMover::submit_list`]) must not be in
    /// use meanwhile.
    pub fn enqueue<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        entries: &[[u32; 8]],
    ) -> Result<u32> {
        self.check(entries)?;
        self.enqueue_checked(d, w, entries)
    }

    /// [`DataMover::enqueue`] for a list whose completion **the host** must enable -- one held at
    /// a gate (`op::WAIT_CREDIT` on a word the host sets once everything is queued) or any other
    /// wait only the host ends. It must fit the ring now, with nothing to wait for; and until
    /// [`DataMover::release_held`], an enqueue that would have to wait for room is refused
    /// ([`DmError::RingFull`]) rather than left waiting for a list that cannot finish (two gated
    /// benches deadlocked so: a 513-entry list in two chunks behind the 512-entry ring,
    /// `docs/learnings/silicon-operating-notes.md`).
    pub fn enqueue_held<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        entries: &[[u32; 8]],
    ) -> Result<u32> {
        self.check(entries)?;
        let n = entries.len() as u32;
        let fits = |m: &Self| m.room(n).is_some() && m.in_flight.len() < dm::QUEUE_LEN as usize;
        if !fits(self) {
            self.refresh(d, w)?;
        }
        if !fits(self) {
            return Err(DmError::RingFull {
                need: n,
                ring: dm::LIST_MAX,
                held: self
                    .held
                    .first()
                    .copied()
                    .or(self.in_flight.front().map(|f| f.0))
                    .unwrap_or(0),
            });
        }
        let list = self.enqueue_checked(d, w, entries)?;
        self.held.push(list);
        Ok(list)
    }

    /// The host has enabled list `list` ([`DataMover::enqueue_held`]): its gate is open, and an
    /// enqueue may wait for it again.
    pub fn release_held(&mut self, list: u32) {
        self.held.retain(|&h| h != list);
    }

    /// [`DataMover::enqueue`] for entries [`DataMover::check_list`] passed on
    /// this mover just now. Nothing checks them again: an unchecked list can
    /// hang a card, so a caller passes the very entries it checked.
    pub fn enqueue_checked<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        entries: &[[u32; 8]],
    ) -> Result<u32> {
        self.enqueue_form(d, w, entries)
    }

    /// [`DataMover::enqueue`] with nothing checked at all: for the gates that send a card a
    /// malformed or forged entry on purpose, to see that the card refuses it. Never for a list
    /// that came from anywhere else.
    #[doc(hidden)]
    pub fn enqueue_raw<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        entries: &[[u32; 8]],
    ) -> Result<u32> {
        self.enqueue_form(d, w, entries)
    }

    /// Queue `reads`, each a program's words that the B mover copies from GDDR into this unit's
    /// program cache (`Session::restore_programs`, `docs/plans/roadmap.md` item 1a). The one list
    /// that may write the program cache: every other list's moves stay in the arena
    /// ([`contained`]), and lists never name the cache (`tt_isa::l1::LISTED`). Each entry must be
    /// a plain `READ` on B whose whole L1 range lies in `tt_isa::l1::PROGRAM_CACHE`; which ranges,
    /// and that the words are a program the session placed there, is the caller's bookkeeping
    /// (`ProgramCache::restore` returned `Upload` for exactly that range). A kernel after them
    /// waits for them to land (the mover's `KERNEL` and `LAUNCH` wait for B's reads).
    pub fn enqueue_program_restore<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        reads: &[[u32; 8]],
    ) -> Result<u32> {
        self.check_program_restore(reads)?;
        self.enqueue_form(d, w, reads)
    }

    /// Queue `entries` as they are: what [`DataMover::enqueue_checked`] and the others share.
    fn enqueue_form<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        entries: &[[u32; 8]],
    ) -> Result<u32> {
        let n = entries.len() as u32;
        let mut refreshed = false;
        let first = loop {
            // The host's own record of what is in flight is conservative --
            // a list it has not seen finish holds its slot -- so it only
            // reads the queue's progress (two uncached PCIe reads, most of an
            // enqueue's cost on many tiles, checklist 9.17) when that record
            // says the ring or the slots are full. A failed list is reported
            // at the next wait or sync instead.
            if let Some(at) = self.room(n) {
                if self.in_flight.len() < dm::QUEUE_LEN as usize {
                    break at;
                }
            }
            if !refreshed {
                self.refresh(d, w)?;
                refreshed = true;
                continue;
            }
            // Full: wait for the oldest list, which frees its slot and entries -- unless a
            // list the host must enable is still queued: then the wait would never end.
            self.held
                .retain(|h| self.in_flight.iter().any(|f| f.0 == *h));
            if let Some(&held) = self.held.first() {
                return Err(DmError::RingFull {
                    need: n,
                    ring: dm::LIST_MAX,
                    held,
                });
            }
            let oldest = self
                .in_flight
                .front()
                .expect("full means something in flight")
                .0;
            self.wait_for(d, w, oldest)?;
        };
        let bytes: Vec<u8> = entries
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        d.l1_write(
            w,
            self.tile,
            self.mover.list + first as u64 * dm::ENTRY_BYTES,
            &bytes,
        )?;
        let slot = self.mover.at(dm::QUEUE_SLOTS) + (self.head % dm::QUEUE_LEN) as u64 * 4;
        d.write32(w, self.tile, slot, dm::queue_slot(first, n))?;
        self.head = self.head.wrapping_add(1);
        d.write32(w, self.tile, self.mover.at(dm::QUEUE_HEAD), self.head)?;
        self.in_flight.push_back((self.head, first, n));
        self.write_at = first + n;
        Ok(self.head)
    }

    fn room(&self, n: u32) -> Option<u32> {
        ring_room(&self.in_flight, self.write_at, n)
    }

    /// Read how far the queue has got, forgetting the lists that finished;
    /// a failed list is reported, with its number.
    ///
    /// `QUEUE_DONE` first, and the error word only while a list is left: the mover counts a list
    /// done only once it has succeeded, and stops at one that fails, so a queue done through its
    /// last list has nothing to report. One uncached read a unit for a drained queue, where it was
    /// two (and three more in [`DataMover::wait_for`]): a sync is a read a unit
    /// (`docs/guide/traced-execution.md`, "Replay").
    pub fn refresh<T: Transport>(&mut self, d: &mut Device<T>, w: &Window) -> Result<u32> {
        if self.in_flight.is_empty() {
            return Ok(self.head);
        }
        let done = d.read32(w, self.tile, self.mover.at(dm::QUEUE_DONE))?;
        while let Some(&(number, _, _)) = self.in_flight.front() {
            if (done.wrapping_sub(number) as i32) >= 0 {
                self.in_flight.pop_front();
            } else {
                break;
            }
        }
        if !self.in_flight.is_empty() {
            let error = d.read32(w, self.tile, self.mover.at(dm::QUEUE_ERROR))?;
            if error != dm::error::NONE {
                let at = d.read32(w, self.tile, self.mover.at(dm::QUEUE_ERROR_AT))?;
                return Err(DmError::Queued {
                    list: at,
                    code: error,
                });
            }
        }
        Ok(done)
    }

    /// Wait until list `number` (from [`DataMover::enqueue`]) has finished.
    /// Fails if a list fails, or if the queue makes no progress for the
    /// deadline (on ttsim, for a budget of simulated cycles).
    pub fn wait_for<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        number: u32,
    ) -> Result<()> {
        self.wait_for_watching(d, w, number, None)
    }

    /// Wait for every list enqueued so far.
    pub fn drain<T: Transport>(&mut self, d: &mut Device<T>, w: &Window) -> Result<()> {
        self.wait_for(d, w, self.head)
    }

    /// Are lists enqueued and not yet seen finished?
    pub fn busy(&self) -> bool {
        !self.in_flight.is_empty()
    }
}

#[cfg(test)]
mod ring {
    use super::ring_room;
    use std::collections::VecDeque;
    use tt_isa::dm::LIST_MAX;

    /// Lists go after the newest, wrap to the start once the end is too
    /// near, never overlap a list in flight, and never cross the end.
    #[test]
    fn lists_fit_beside_what_is_in_flight() {
        let mut q = VecDeque::new();
        assert_eq!(ring_room(&q, 77, 10), Some(0), "empty: from the start");
        q.push_back((1, 0, 300));
        assert_eq!(ring_room(&q, 300, 200), Some(300));
        assert_eq!(
            ring_room(&q, 300, 213),
            None,
            "past the end, and nothing at the start"
        );
        q.push_back((2, 300, 200));
        q.pop_front(); // list 1 done: 0..300 free
        assert_eq!(ring_room(&q, 500, 100), Some(0), "wrapped");
        q.push_back((3, 0, 100));
        assert_eq!(ring_room(&q, 100, 200), Some(100), "up to the oldest");
        assert_eq!(ring_room(&q, 100, 201), None, "into the oldest");
        // A random soak: whatever is placed never overlaps what is in flight.
        let mut s = 12345u32;
        let (mut q, mut at, mut number) = (VecDeque::new(), 0u32, 0u32);
        for _ in 0..10_000 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let n = 1 + (s >> 8) % 200;
            if s % 3 == 0 && !q.is_empty() {
                q.pop_front();
                continue;
            }
            if let Some(first) = ring_room(&q, at, n) {
                assert!(first + n <= LIST_MAX);
                for &(_, f, len) in &q {
                    assert!(
                        first + n <= f || f + len <= first,
                        "{first}+{n} over {f}+{len}"
                    );
                }
                number += 1;
                q.push_back((number, first, n));
                at = first + n;
            } else {
                q.pop_front();
            }
        }
    }
}
