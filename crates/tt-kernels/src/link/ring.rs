//! Ring mode: pages streamed through slots on both ends (`tt_isa::eth::mover::ring`).

use std::time::Instant;

use tt_device::core_control::CYCLES_PER_POLL;
use tt_device::{Device, Transport, Window};
use tt_isa::eth::{mover, EthTile};
use tt_isa::noc::{Noc0, NocCoord};

use super::error::{LinkError, Result};
use super::transfer::{
    check_credit_word, check_lengths, dest_words, signal_words, source_words, Dest, Doorbell,
    Signal, Source,
};
use super::{Dir, Mover};

/// A ring's slots ([`mover::ring`]): `depth` slots of `slot_bytes` each way.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RingGeometry {
    pub depth: u32,
    pub slot_bytes: u32,
}

impl RingGeometry {
    pub(super) fn check(self) -> Result<()> {
        let r = mover::ring::SLOTS_BYTES;
        if self.depth == 0
            || self.depth > mover::ring::MAX_DEPTH
            || self.slot_bytes == 0
            || self.slot_bytes % 64 != 0
            || self.slot_bytes > mover::ring::SLOT_MAX
            || u64::from(self.depth) * u64::from(self.slot_bytes) > r
        {
            return Err(LinkError::Invalid(
                "a ring is 1..=8 slots of 64-byte multiples up to 32 KiB, 128 KiB at most",
            ));
        }
        Ok(())
    }
}

/// Where a ring page's bytes come from on the sending chip.
#[derive(Clone, Debug)]
pub enum Fill {
    /// A producer writes the slot itself (a Tensix NC's `WRITE_L1` at the
    /// tile's translated coordinate, `crate::channel::Ring::eth`) and credits
    /// [`mover::ring::READY`]: E1 reads nothing.
    Pushed,
    /// E1 reads each `(source, offset in the slot, len)` into the slot over
    /// NoC #1 once the doorbell lets the page go.
    Pieces(Vec<(Source, u32, u32)>),
}

/// One page of a ring ([`Mover::load_ring`]): `len` bytes from the slot's
/// start go over the wire; on arrival each `(offset, len, dest)` of `out` is
/// written out (none: the page stays in the RX slot), then `signal`.
#[derive(Clone, Debug)]
pub struct RingPage {
    pub fill: Fill,
    pub len: u32,
    pub out: Vec<(u32, u32, Dest)>,
    pub signal: Signal,
}

/// Ring mode's counts at one end ([`Mover::ring_state`]).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct RingState {
    pub error: u32,
    pub ready: u32,
    pub filled: u32,
    pub sent: u32,
    pub acked: u32,
    pub seen: u32,
    pub done: u32,
    pub phase: u32,
    /// The meter: passes the receiver's landing watermark held (the RX
    /// queue's writes outstanding), and passes the sender found its queue
    /// busy with a command to give (`ring::RX_LAND_STALLS`, `TX_QUEUE_BUSY`).
    pub land_stalls: u32,
    pub queue_busy: u32,
}

impl Mover {
    /// The ring's geometry, if this mover runs one.
    pub fn ring_geometry(&self) -> Option<RingGeometry> {
        self.ring
    }

    /// Load `pages` into `dir`'s ring: the sender's TX entries on chip `s`
    /// (`ds`), the receiver's RX entries on the other (`dr`). The ring's next
    /// page is the list's first, and page `k` after it is entry `k % len`,
    /// so a list that holds one replay's pages serves every replay unloaded.
    /// Page `k` goes once `doorbell` reaches `k + 1`. With `freed`, the
    /// sender increments that Tensix credit word on chip `s` by one for each
    /// slot the receiver frees: a pushing producer's `channel::Ring::freed`.
    ///
    /// Only while the ring is idle: every page filled has been sent and
    /// written out, and the doorbell is not ahead of them. Every page and
    /// piece is checked here, so E1 is never handed one it would refuse.
    #[allow(clippy::too_many_arguments)]
    pub fn load_ring<T: Transport, U: Transport>(
        &mut self,
        ds: &mut Device<T>,
        ws: &Window,
        dr: &mut Device<U>,
        wr: &Window,
        dir: Dir,
        doorbell: Doorbell,
        freed: Option<(NocCoord<Noc0>, u32)>,
        pages: &[RingPage],
    ) -> Result<u32> {
        self.load_ring_with(ds, ws, dr, wr, dir, doorbell, freed, pages)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_ring_with<T: Transport, U: Transport>(
        &mut self,
        ds: &mut Device<T>,
        ws: &Window,
        dr: &mut Device<U>,
        wr: &Window,
        dir: Dir,
        doorbell: Doorbell,
        freed: Option<(NocCoord<Noc0>, u32)>,
        pages: &[RingPage],
    ) -> Result<u32> {
        use mover::ring as r;
        let g = self
            .ring
            .ok_or(LinkError::Invalid("this mover runs no ring"))?;
        let (tx, _) = self.end(dir);
        let rx = match dir {
            Dir::AToB => self.link.b,
            Dir::BToA => self.link.a,
        };
        if pages.is_empty() || pages.len() > r::MAX_ENTRIES as usize {
            return Err(LinkError::Invalid(
                "a ring holds 1..=ring::MAX_ENTRIES pages",
            ));
        }
        let word = |v: &mut Vec<u8>, w: u32| v.extend_from_slice(&w.to_le_bytes());
        let (mut tx_entries, mut rx_entries) = (Vec::new(), Vec::new());
        let (mut tx_pieces, mut rx_pieces) = (Vec::new(), Vec::new());
        let (mut ntx, mut nrx) = (0u32, 0u32);
        let requests = |lens: &mut dyn Iterator<Item = u32>| -> u32 {
            lens.map(|l| l.div_ceil(tt_isa::noc::niu::MAX_REQUEST_BYTES))
                .sum()
        };
        for p in pages {
            let pulled = match &p.fill {
                Fill::Pieces(ps) => requests(&mut ps.iter().map(|x| x.2)),
                Fill::Pushed => 0,
            };
            if pulled > r::MAX_PAGE_REQUESTS
                || requests(&mut p.out.iter().map(|x| x.1)) > r::MAX_PAGE_REQUESTS
            {
                return Err(LinkError::Invalid(
                    "a page's pieces take over 128 NoC requests",
                ));
            }
            if p.len == 0 || p.len % 16 != 0 || p.len > g.slot_bytes {
                return Err(LinkError::Invalid(
                    "a page is whole 16-byte units, at most a slot",
                ));
            }
            let in_page = |off: u32, len: u32| {
                len > 0
                    && len % 16 == 0
                    && off % 16 == 0
                    && off.checked_add(len).is_some_and(|e| e <= p.len)
            };
            let first = ntx;
            if let Fill::Pieces(ps) = &p.fill {
                if ps.is_empty() || ps.len() > r::MAX_PAGE_PIECES as usize {
                    return Err(LinkError::Invalid("a pulled page has 1..=64 pieces"));
                }
                for &(src, off, len) in ps {
                    if !in_page(off, len) {
                        return Err(LinkError::Invalid("a piece outside its page"));
                    }
                    if let Source::Dram(range) = src {
                        if range.offset() % 64 != u64::from(off % 64) {
                            return Err(LinkError::Invalid(
                                "a GDDR piece's offset is congruent with its slot offset mod 64",
                            ));
                        }
                    }
                    if matches!(src, Source::Staged) {
                        return Err(LinkError::Invalid(
                            "a ring piece reads a Tensix tile or GDDR",
                        ));
                    }
                    let (sx, sy, sa) = source_words(src, len, self.niu)?;
                    check_lengths(len, sa, 0)?;
                    for v in [mover::queue::xy(sx as u8, sy as u8), sa, off, len] {
                        word(&mut tx_pieces, v);
                    }
                    ntx += 1;
                }
            }
            let n = ntx - first;
            for v in [first, n, p.len, 0, 0, 0, 0, 0] {
                word(&mut tx_entries, v);
            }
            let first = nrx;
            if p.out.len() > r::MAX_PAGE_PIECES as usize {
                return Err(LinkError::Invalid(
                    "a page is written out in at most 64 pieces",
                ));
            }
            for &(off, len, dst) in &p.out {
                if !in_page(off, len) || matches!(dst, Dest::Landed) {
                    return Err(LinkError::Invalid(
                        "a write-out outside its page, or to no place",
                    ));
                }
                let (dx, dy, da) = dest_words(dst, len, self.niu)?;
                check_lengths(len, 0, da)?;
                for v in [off, len, mover::queue::xy(dx as u8, dy as u8), da] {
                    word(&mut rx_pieces, v);
                }
                nrx += 1;
            }
            let (sig, sig_addr) = signal_words(p.signal, self.niu)?;
            if matches!(p.signal, Signal::PartnerReady | Signal::Ethernet(_)) {
                return Err(LinkError::Invalid(
                    "a ring page signals a Tensix credit word or nothing",
                ));
            }
            for v in [first, nrx - first, p.len, sig, sig_addr, 0, 0, 0] {
                word(&mut rx_entries, v);
            }
        }
        // Each side's tables in the descriptors' region: the TX side from its
        // start, the RX side down from its end, refused where they would meet
        // the other direction's on the same E1.
        let region = r::DESCRIPTORS;
        let tx_entry_at = region.start;
        let tx_piece_at = tx_entry_at + tx_entries.len() as u64;
        let tx_end = tx_piece_at + tx_pieces.len() as u64;
        let rx_piece_at = region.end - rx_pieces.len() as u64;
        let rx_entry_at = rx_piece_at - rx_entries.len() as u64;
        if tx_end > region.end || rx_entry_at < region.start {
            return Err(LinkError::Invalid(
                "the pages' descriptors exceed ring::DESCRIPTORS",
            ));
        }
        let (fx, faddr) = match freed {
            None => (mover::NO_TILE, 0),
            Some((c, addr)) => {
                check_credit_word(c, addr)?;
                (mover::queue::xy(c.x(), c.y()), addr)
            }
        };
        let (bx, by, baddr) = match doorbell {
            Doorbell::Ready => (mover::NO_TILE, 0, 0),
            Doorbell::Tensix(c, addr) => {
                check_credit_word(c, addr)?;
                (c.x() as u32, c.y() as u32, addr)
            }
        };
        // Idle: everything filled is sent and written out.
        let (ct, cr) = (tx.coord(), rx.coord());
        let sent = ds.read32(ws, ct, r::TX_SENT)?;
        let filled = ds.read32(ws, ct, r::TX_FILLED)?;
        let done = dr.read32(wr, cr, r::RX_DONE)?;
        let acked = ds.read32(ws, ct, r::TX_ACKED)?;
        if filled != sent || done != sent || acked != sent {
            return Err(LinkError::Invalid(
                "the ring is not idle: reload only when it is",
            ));
        }
        if ds.read32(ws, ct, r::TX_LEN)? != 0 {
            // The ring's own doorbell is `ring::READY`, not the queue's.
            let old = if ds.read32(ws, ct, mover::queue::DOORBELL_X)? == mover::NO_TILE {
                ds.read32(ws, ct, r::READY)?
            } else {
                self.doorbell_value(ds, ws, ct)?
            };
            if (old.wrapping_sub(sent) as i32) > 0 {
                return Err(LinkError::Invalid(
                    "the ring's doorbell is ahead of what it sent",
                ));
            }
        }
        // The other direction's tables on the same E1s, if loaded.
        if dr.read32(wr, cr, r::TX_LEN)? != 0 {
            let end = u64::from(dr.read32(wr, cr, r::TX_PIECE_AT)?)
                + u64::from(dr.read32(wr, cr, r::TX_PIECE_N)?) * r::PIECE_BYTES;
            if end > rx_entry_at {
                return Err(LinkError::Invalid(
                    "the receiver's descriptors would meet its own ring's",
                ));
            }
        }
        if ds.read32(ws, ct, r::RX_LEN)? != 0
            && u64::from(ds.read32(ws, ct, r::RX_ENTRY_AT)?) < tx_end
        {
            return Err(LinkError::Invalid(
                "the sender's descriptors would meet its partner ring's",
            ));
        }
        // The receiver first, so no record finds it without its entries.
        dr.write32(wr, cr, r::RX_LEN, 0)?;
        let _ = dr.read32(wr, cr, r::RX_LEN)?;
        dr.eth_write_fenced(wr, rx, rx_entry_at, &rx_entries)?;
        if !rx_pieces.is_empty() {
            dr.eth_write_fenced(wr, rx, rx_piece_at, &rx_pieces)?;
        }
        for (addr, v) in [
            (r::RX_ENTRY_AT, rx_entry_at as u32),
            (r::RX_PIECE_AT, rx_piece_at as u32),
            (r::RX_PIECE_N, nrx),
        ] {
            dr.write32(wr, cr, addr, v)?;
        }
        dr.write32(wr, cr, r::RX_BASE, sent)?;
        let _ = dr.read32(wr, cr, r::RX_BASE)?;
        dr.write32(wr, cr, r::RX_LEN, pages.len() as u32)?;
        let _ = dr.read32(wr, cr, r::RX_LEN)?;
        ds.write32(ws, ct, r::TX_LEN, 0)?;
        let _ = ds.read32(ws, ct, r::TX_LEN)?;
        ds.eth_write_fenced(ws, tx, tx_entry_at, &tx_entries)?;
        if !tx_pieces.is_empty() {
            ds.eth_write_fenced(ws, tx, tx_piece_at, &tx_pieces)?;
        }
        for (addr, v) in [
            (r::TX_ENTRY_AT, tx_entry_at as u32),
            (r::TX_PIECE_AT, tx_piece_at as u32),
            (r::TX_PIECE_N, ntx),
            (mover::queue::DOORBELL_X, bx),
            (mover::queue::DOORBELL_Y, by),
            (mover::queue::DOORBELL_ADDR, baddr),
            (r::TX_FREED_XY, fx),
            (r::TX_FREED_ADDR, faddr),
            (r::TX_BASE, sent),
        ] {
            ds.write32(ws, ct, addr, v)?;
        }
        let _ = ds.read32(ws, ct, r::TX_BASE)?;
        ds.write32(ws, ct, r::TX_LEN, pages.len() as u32)?;
        let _ = ds.read32(ws, ct, r::TX_LEN)?;
        Ok(sent)
    }

    /// Set the sending end's ring doorbell ([`mover::ring::READY`]) to `count`
    /// ([`Doorbell::Ready`]): pages before `count` may go.
    pub fn ring_ready<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        count: u32,
    ) -> Result<()> {
        let c = self.end(dir).0.coord();
        d.write32(w, c, mover::ring::READY, count)?;
        Ok(())
    }

    /// Wait until `dir`'s receiver has written out `pages` pages (its
    /// `RX_DONE`, modulo 2^32) and the sender has their acknowledgement (the
    /// ring settled: its slots free, a reload allowed), reporting a mover
    /// error at either end, and [`LinkError::RingStalled`] with both ends'
    /// counts past the deadline.
    #[allow(clippy::too_many_arguments)]
    pub fn wait_ring<T: Transport, U: Transport>(
        &self,
        ds: &mut Device<T>,
        ws: &Window,
        dr: &mut Device<U>,
        wr: &Window,
        dir: Dir,
        pages: u32,
    ) -> Result<()> {
        let (tx, _) = self.end(dir);
        let rx = match dir {
            Dir::AToB => self.link.b,
            Dir::BToA => self.link.a,
        };
        let started = Instant::now();
        let simulated = ds.transport().is_simulated();
        let mut ticks = 0u64;
        loop {
            let r = Self::ring_state(dr, wr, rx)?;
            let s = Self::ring_state(ds, ws, tx)?;
            let at = |v: u32| (v.wrapping_sub(pages) as i32) >= 0;
            if at(r.done) && at(s.acked) {
                return Ok(());
            }
            for code in [s.error, r.error] {
                if code != 0 {
                    return Err(LinkError::Mover { code });
                }
            }
            let expired = if simulated {
                ticks > 2_000_000
            } else {
                started.elapsed() > self.deadline
            };
            if expired {
                return Err(LinkError::RingStalled {
                    want: pages,
                    sender: s,
                    receiver: r,
                });
            }
            ds.tick(CYCLES_PER_POLL / 2);
            dr.tick(CYCLES_PER_POLL / 2);
            ticks += CYCLES_PER_POLL as u64;
        }
    }

    /// `end`'s ring counts ([`RingState`]). Reads only.
    pub fn ring_state<T: Transport>(
        d: &mut Device<T>,
        w: &Window,
        end: EthTile,
    ) -> Result<RingState> {
        use mover::ring as r;
        let c = end.coord();
        let mut q = |addr: u64| d.read32(w, c, addr);
        Ok(RingState {
            error: q(mover::ERROR)?,
            ready: q(r::READY)?,
            filled: q(r::TX_FILLED)?,
            sent: q(r::TX_SENT)?,
            acked: q(r::TX_ACKED)?,
            seen: q(r::RX_SEEN)?,
            done: q(r::RX_DONE)?,
            phase: q(mover::queue::PHASE)?,
            land_stalls: q(r::RX_LAND_STALLS)?,
            queue_busy: q(r::TX_QUEUE_BUSY)?,
        })
    }
}
