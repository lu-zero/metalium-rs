//! Moving data between chips over Ethernet.
//!
//! A [`Link`] is a pair of cabled Ethernet tiles, one on each of two chips. A
//! [`Mover`] is the `eth_e1` image (`tt_isa::eth::mover`) running on E1 at both
//! ends of it. With one, a buffer in a Tensix tile of one chip reaches a Tensix
//! tile of the other with no host access to the second chip: the sender pulls
//! it over the NoC, TT-link carries it, the receiver checks it against the
//! record's checksum and pushes it over its own NoC, then acknowledges. The host
//! waits for that acknowledgement on the *sending* chip.

use std::time::{Duration, Instant};

use tt_device::core_control::CYCLES_PER_POLL;
use tt_device::{Device, Transport, Window};
use tt_isa::eth::{mover, EthTile, Ethernet};
use tt_isa::noc::niu::Niu;
use tt_isa::noc::{Noc0, NocCoord};

mod error;
mod health;
mod queue;
mod ring;
mod start;
mod stream;
mod transfer;

pub use error::{LinkError, Result};
pub use health::{EndState, EthEvent, LinkHealth, NiuState};
pub use ring::{Fill, RingGeometry, RingPage, RingState};
pub use start::{park_quiesced, probe_seq_start};
pub use stream::{QueueStream, RingShape, StreamFault, StreamStats};
use transfer::{check_lengths, dest_words, source_words};
pub use transfer::{
    vectored_bytes, Dest, Doorbell, Encoded, Entry, Piece, Signal, Source, Transfer,
};

/// A cabled pair: `a` is a tile of the first chip, `b` of the second.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Link {
    pub a: EthTile,
    pub b: EthTile,
}

/// Every cabled pair between two chips, read from the chips.
///
/// A tile on `a` and one on `b` are a pair when each is Up and each names the
/// other's MAC as its partner (the base firmware's chip-info exchange). Both
/// directions are required, so a tile whose exchange is stale cannot pair.
pub fn discover<T: Transport, U: Transport>(
    a: &mut Device<T>,
    wa: &Window,
    ga: &Ethernet,
    b: &mut Device<U>,
    wb: &Window,
    gb: &Ethernet,
) -> Result<Vec<Link>> {
    let mut theirs = Vec::new();
    for t in gb.tiles().filter_map(|x| gb.tile(x)) {
        let s = b.eth_link_state(wb, t)?;
        if s.is_up() {
            theirs.push((t, s));
        }
    }
    let mut links = Vec::new();
    for t in ga.tiles().filter_map(|x| ga.tile(x)) {
        let s = a.eth_link_state(wa, t)?;
        if !s.is_up() {
            continue;
        }
        if let Some((u, _)) = theirs
            .iter()
            .find(|(_, o)| Some(o.own_mac) == s.peer_mac && o.peer_mac == Some(s.own_mac))
        {
            links.push(Link { a: t, b: *u });
        }
    }
    Ok(links)
}

/// Which end sends.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Dir {
    AToB,
    BToA,
}

/// The mover running on both ends of a link.
pub struct Mover {
    link: Link,
    /// Each direction's last sequence number: its start ([`Mover::start_seq`])
    /// until the first send.
    seq: [u32; 2],
    /// Each direction's first sequence number less one: what its sender's
    /// `SENT` and `ACKED` and its receiver's `RECEIVED` start at.
    start: [u32; 2],
    /// Whether a host-posted send has been made in each direction.
    posted: [bool; 2],
    /// Whether each direction's end has a queue loaded: no host-posted send
    /// follows a queue in one start (a queue may follow posted sends once
    /// they are acknowledged).
    queued: [bool; 2],
    /// The NoC both ends issue on (`mover::queue::NOC`).
    niu: Niu,
    deadline: Duration,
    /// Ring mode's geometry, the same at both ends ([`Mover::start_ring`]).
    ring: Option<RingGeometry>,
    /// The one direction a queue may send in and its window ([`Mover::start_one_way`]).
    one_way: Option<(Dir, u32)>,
}

impl Mover {
    /// The most bytes a queue's transfer takes, its data and its pieces ([`vectored_bytes`]).
    pub fn max_transfer(&self) -> u32 {
        match self.one_way {
            Some((_, window)) => mover::queue::window_slot_bytes(window),
            None => mover::MAX_LEN,
        }
    }

    pub fn link(&self) -> Link {
        self.link
    }

    /// `dir`'s start: its first send is numbered `mover::next_seq` of it, and
    /// each later one the next (`mover::seq_count` counts them); a window's
    /// `k`th transfer (`queue::ISSUED`) is numbered this plus `k`. Random for
    /// each mover ([`probe_seq_start`] fixes it), never 0; 0 in ring mode.
    pub fn start_seq(&self, dir: Dir) -> u32 {
        self.start[self.end(dir).1]
    }

    /// Name the Tensix tile `tile` on `end`'s chip whose `dataflow::ABORT` word
    /// `end`'s E1 writes `mover::ANOMALY_ABORT` into, once, when a record or
    /// acknowledgement comes out of sequence ([`mover::ABORT_TILE`]): the tile
    /// whose credit waits a stopped mover would otherwise leave waiting (a
    /// mesh's unit 0). `None`: none, an anomaly only stops E1. Read back.
    pub fn set_abort_tile<T: Transport>(
        d: &mut Device<T>,
        w: &Window,
        end: EthTile,
        tile: Option<NocCoord<Noc0>>,
    ) -> Result<()> {
        let word = match tile {
            None => 0,
            Some(c) => {
                if !tt_isa::noc::grid::is_tensix_geometry(c.x(), c.y()) {
                    return Err(LinkError::Invalid(
                        "an anomaly's abort goes to a Tensix tile's coordinate",
                    ));
                }
                mover::signal_word(c.x(), c.y())
            }
        };
        let c = end.coord();
        d.write32(w, c, mover::ABORT_TILE, word)?;
        if d.read32(w, c, mover::ABORT_TILE)? != word {
            return Err(LinkError::Invalid(
                "the E1's abort tile did not read back as written",
            ));
        }
        Ok(())
    }

    fn end(&self, dir: Dir) -> (EthTile, usize) {
        match dir {
            Dir::AToB => (self.link.a, 0),
            Dir::BToA => (self.link.b, 1),
        }
    }

    /// Write `data` into the sending end's staging buffer, for [`Source::Staged`].
    pub fn stage<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        data: &[u8],
    ) -> Result<()> {
        if data.len() > mover::MAX_LEN as usize {
            return Err(LinkError::Invalid("more than one transfer's worth"));
        }
        let t = self.end(dir).0;
        // Host writes are posted: without a read back, E1 can be told to send
        // before the last of them has landed, and would send stale bytes. This
        // is the silicon hazard `silicon_eth_bench::raw_no_receiver_polling`
        // measured (57 of 480 transfers with a late tail, 0 of 480 fenced).
        d.eth_write_fenced(w, t, mover::TX_STAGE, data)?;
        Ok(())
    }

    /// Read `out.len()` bytes of the receiving end's landing buffer.
    pub fn landed<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        out: &mut [u8],
    ) -> Result<()> {
        let to = match dir {
            Dir::AToB => self.link.b,
            Dir::BToA => self.link.a,
        };
        d.eth_read(w, to, mover::RX_LAND, out)?;
        Ok(())
    }

    /// Move `len` bytes from `src` on the sending chip to `dst` on the other,
    /// and wait for the receiver's acknowledgement -- which arrives on the
    /// sending chip, so `d` is the only device this touches.
    pub fn send<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        src: Source,
        dst: Dest,
        len: u32,
    ) -> Result<()> {
        let seq = self.post(d, w, dir, src, dst, len)?;
        self.wait(d, w, dir, seq)
    }

    /// [`Mover::wait`] for `seq`, the last [`Mover::post`] in `dir`.
    pub fn wait<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        seq: u32,
    ) -> Result<()> {
        self.wait_acked(d, w, self.end(dir).0, seq)
    }

    /// The first half of [`Mover::send`]: hand the sender its descriptor and
    /// return the sequence number to [`Mover::wait`] for, without waiting.
    /// The sender takes one transfer at a time: wait for this one before the
    /// next post in the same direction. Between the two, the host is free to
    /// post on another link, or the other direction.
    pub fn post<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        src: Source,
        dst: Dest,
        len: u32,
    ) -> Result<u32> {
        let (tile, i) = self.end(dir);
        // A window's slots are both ends' every buffer: once it runs, none is left for a post.
        let window_runs = self.one_way.is_some() && self.queued != [false, false];
        if self.queued[i] || window_runs {
            return Err(LinkError::Invalid(
                "this end runs a queue: host-posted sends do not mix with it",
            ));
        }
        let (sx, sy, sa) = source_words(src, len, self.niu)?;
        let (dx, dy, da) = dest_words(dst, len, self.niu)?;
        check_lengths(len, sa, da)?;
        let c = tile.coord();
        // One send at a time: a descriptor written over one not yet sent, or
        // a second send before the first's acknowledgement, is refused here
        // (its acknowledgement would be out of sequence on the card).
        if self.posted[i] && d.read32(w, c, mover::ACKED)? != self.seq[i] {
            return Err(LinkError::Invalid(
                "a host-posted send waits for the last one's acknowledgement (Mover::wait)",
            ));
        }
        self.posted[i] = true;
        self.seq[i] = mover::next_seq(self.seq[i]);
        let seq = self.seq[i];
        for (addr, v) in [
            (mover::SEND_SRC_X, sx),
            (mover::SEND_SRC_Y, sy),
            (mover::SEND_SRC_ADDR, sa),
            (mover::SEND_LEN, len),
            (mover::SEND_DST_X, dx),
            (mover::SEND_DST_Y, dy),
            (mover::SEND_DST_ADDR, da),
            (mover::SEND_SEQ, seq),
        ] {
            d.write32(w, c, addr, v)?;
        }
        Ok(seq)
    }

    /// Wait until the word at `addr` in `end`'s L1 or mailbox (on the chip `d`
    /// opens) reaches `target`, compared modulo 2^32, reporting a mover error
    /// at `end` rather than waiting past the deadline.
    pub fn wait_word<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        end: EthTile,
        at: NocCoord<Noc0>,
        addr: u64,
        target: u32,
    ) -> Result<u32> {
        let started = Instant::now();
        let simulated = d.transport().is_simulated();
        let mut ticks = 0u64;
        loop {
            let v = d.read32(w, at, addr)?;
            if (v.wrapping_sub(target) as i32) >= 0 {
                return Ok(v);
            }
            let code = d.read32(w, end.coord(), mover::ERROR)?;
            if code != 0 {
                return Err(LinkError::Mover { code });
            }
            let expired = if simulated {
                ticks > 20_000_000
            } else {
                started.elapsed() > self.deadline
            };
            if expired {
                return Err(LinkError::TimedOut {
                    seq: target,
                    acked: v,
                });
            }
            d.tick(CYCLES_PER_POLL);
            ticks += CYCLES_PER_POLL as u64;
        }
    }

    /// Whether the receiving end of `dir` waits for its RX queue's writes
    /// to drain before trusting a record's data (`mover::LANDING_WAIT`, on by
    /// default on silicon). Off is a **probe** only (the Z1 meter's A/B,
    /// review H6): it trusts the TX queue's order alone, as tt-metal does.
    #[doc(hidden)]
    pub fn set_landing_wait<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        on: bool,
    ) -> Result<()> {
        let rx = match dir {
            Dir::AToB => self.link.b,
            Dir::BToA => self.link.a,
        };
        d.write32(w, rx.coord(), mover::LANDING_WAIT, u32::from(on))?;
        let _ = d.read32(w, rx.coord(), mover::LANDING_WAIT)?;
        Ok(())
    }

    fn wait_acked<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        t: EthTile,
        seq: u32,
    ) -> Result<()> {
        let started = Instant::now();
        let simulated = d.transport().is_simulated();
        let mut ticks = 0u64;
        loop {
            let acked = d.read32(w, t.coord(), mover::ACKED)?;
            if acked == seq {
                return Ok(());
            }
            let code = d.read32(w, t.coord(), mover::ERROR)?;
            if code != 0 {
                return Err(LinkError::Mover { code });
            }
            let expired = if simulated {
                ticks > 20_000_000
            } else {
                started.elapsed() > self.deadline
            };
            if expired {
                return Err(LinkError::TimedOut { seq, acked });
            }
            d.tick(CYCLES_PER_POLL);
            ticks += CYCLES_PER_POLL as u64;
        }
    }
}
