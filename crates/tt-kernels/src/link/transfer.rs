//! What a mover is asked to move, and the words its descriptors and queue entries are made of.

use tt_isa::eth::{mover, EthTile};
use tt_isa::noc::niu::Niu;
use tt_isa::noc::{Noc0, NocCoord};

use super::error::{LinkError, Result};

#[cfg(doc)]
use super::Mover;

/// Where data comes from on the sending chip.
#[derive(Copy, Clone, Debug)]
pub enum Source {
    /// A Tensix tile's L1.
    Tensix(NocCoord<Noc0>, u32),
    /// A checked DRAM range; NoC pulls it directly into E1's send buffer.
    Dram(tt_isa::dram::DramRange),
    /// The sender's staging buffer, as the host left it ([`Mover::stage`]).
    Staged,
}

/// Where data goes on the receiving chip.
#[derive(Copy, Clone, Debug)]
pub enum Dest {
    Tensix(NocCoord<Noc0>, u32),
    /// A checked DRAM range on the receiving chip.
    Dram(tt_isa::dram::DramRange),
    /// Left in the receiver's landing buffer ([`mover::RX_LAND`]).
    Landed,
}

/// What a queue transfer's receiver adds one to once the data is written
/// ([`mover::queue`]).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Signal {
    None,
    /// A credit word (`tt_isa::dm::credit_addr`) in a Tensix tile's L1 on the
    /// receiving chip, by a NoC atomic increment: what a consumer's
    /// `dm::op::WAIT_CREDIT` waits on.
    Tensix(NocCoord<Noc0>, u32),
    /// The doorbell ([`mover::queue::READY`]) of another Ethernet tile's E1
    /// on the receiving chip: a chain of queues with nothing else in the loop.
    Ethernet(EthTile),
    /// The receiving E1's own doorbell.
    PartnerReady,
}

/// What a queue's sends wait for ([`mover::queue`]).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Doorbell {
    /// The sending E1's own [`mover::queue::READY`], rung by the host
    /// ([`Mover::ring`]) or by a [`Signal::PartnerReady`] or
    /// [`Signal::Ethernet`].
    Ready,
    /// A credit word in a Tensix tile's L1 on the sending chip, which E1
    /// reads over the NoC: rung by the producing card's movers
    /// (`dm::op::CREDIT`), with no host in the loop.
    Tensix(NocCoord<Noc0>, u32),
}

/// One entry of a queue.
#[derive(Copy, Clone, Debug)]
pub struct Transfer {
    pub src: Source,
    pub dst: Dest,
    pub len: u32,
    pub signal: Signal,
}

/// One piece of a vectored entry ([`Entry::Pieces`]): GDDR or Tensix L1 on
/// each side (never the staging or landing buffer).
#[derive(Copy, Clone, Debug)]
pub struct Piece {
    pub src: Source,
    pub dst: Dest,
    pub len: u32,
}

/// An entry of a queue: one transfer, or many pieces gathered into one send
/// and scattered on arrival, with one acknowledgement and one signal
/// (`mover::queue::VECTORED`).
#[derive(Clone, Debug)]
pub enum Entry {
    One(Transfer),
    Pieces { pieces: Vec<Piece>, signal: Signal },
}

impl From<Transfer> for Entry {
    fn from(t: Transfer) -> Self {
        Entry::One(t)
    }
}

/// The stage offsets of `pieces`, in order, each 16-aligned and, for a GDDR
/// source, congruent with it mod 64; and the bytes the data takes.
pub(super) fn stage_offsets(pieces: &[Piece]) -> (Vec<u32>, u32) {
    let mut at = 0u32;
    let mut offs = Vec::with_capacity(pieces.len());
    for p in pieces {
        let mut off = at.next_multiple_of(16);
        if let Source::Dram(r) = p.src {
            let want = (r.offset() % 64) as u32;
            off += (want + 64 - off % 64) % 64;
        }
        offs.push(off);
        at = off + p.len;
    }
    (offs, at.next_multiple_of(16))
}

/// The bytes a vectored entry stages: its data and its pieces.
pub fn vectored_bytes(pieces: &[Piece]) -> u64 {
    u64::from(stage_offsets(pieces).1) + pieces.len() as u64 * mover::queue::PIECE_BYTES
}

/// One list entry checked and encoded ([`Mover::encode`]): its eight words
/// and, for a vectored entry, its pieces' words. Where the pieces are laid
/// is set when the entry is written ([`Encoded::entry_bytes`]).
#[derive(Clone, Debug)]
pub struct Encoded {
    pub(super) words: [u32; 8],
    pub(super) pieces: Vec<[u32; 4]>,
}

impl Encoded {
    /// Its pieces (0 for a single transfer).
    pub fn pieces(&self) -> u32 {
        self.pieces.len() as u32
    }

    /// The entry's 32 bytes, its pieces laid from piece `first`
    /// (counted from [`mover::queue::PIECES_AT`]).
    pub(super) fn entry_bytes(&self, first: u32) -> [u8; mover::queue::ENTRY_BYTES as usize] {
        let mut words = self.words;
        if !self.pieces.is_empty() {
            words[1] = first;
        }
        let mut out = [0u8; mover::queue::ENTRY_BYTES as usize];
        for (o, v) in out.chunks_exact_mut(4).zip(words) {
            o.copy_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Its pieces' bytes, in order.
    pub(super) fn piece_bytes(&self) -> Vec<u8> {
        self.pieces
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect()
    }
}

/// `(x, y, addr)` of a send's source on the sending chip, as the mover takes it.
pub(super) fn source_words(src: Source, len: u32, niu: Niu) -> Result<(u32, u32, u32)> {
    Ok(match src {
        Source::Tensix(c, addr) => (c.x() as u32, c.y() as u32, addr),
        Source::Dram(range) => {
            if range.len() != u64::from(len) || range.offset() % 64 != 0 {
                return Err(LinkError::Invalid("DRAM source length/alignment"));
            }
            dram_words(range, niu)
        }
        Source::Staged => (mover::NO_TILE, 0, 0),
    })
}

/// `(x, y, addr)` of a send's destination on the receiving chip.
pub(super) fn dest_words(dst: Dest, len: u32, niu: Niu) -> Result<(u32, u32, u32)> {
    Ok(match dst {
        Dest::Tensix(c, addr) => (c.x() as u32, c.y() as u32, addr),
        Dest::Dram(range) => {
            if range.len() != u64::from(len) {
                return Err(LinkError::Invalid("DRAM destination length"));
            }
            dram_words(range, niu)
        }
        Dest::Landed => (mover::NO_TILE, 0, 0),
    })
}

/// A GDDR range's endpoint for E1 on `niu`: only a port `niu` owns
/// (`DramChannel::endpoint` refuses the others: one endpoint fed by both NoCs is
/// the SYS-1419 hang), so on NoC #1 the channel's one NoC #1 port.
fn dram_words(range: tt_isa::dram::DramRange, niu: Niu) -> (u32, u32, u32) {
    let c = (0..tt_isa::dram::PORTS)
        .find_map(|port| range.channel().endpoint(niu, port))
        .expect("an endpoint the NoC owns");
    (c.x() as u32, c.y() as u32, range.offset() as u32)
}

pub(super) fn check_lengths(len: u32, sa: u32, da: u32) -> Result<()> {
    if len == 0 || len % 16 != 0 || len > mover::MAX_LEN {
        return Err(LinkError::Invalid(
            "length must be a nonzero multiple of 16, at most MAX_LEN",
        ));
    }
    if sa % 16 != 0 || da % 16 != 0 {
        return Err(LinkError::Invalid(
            "Tensix addresses must be 16-byte aligned",
        ));
    }
    Ok(())
}

/// A credit word in a Tensix tile, as `dm::op::CREDIT` and `WAIT_CREDIT` take it.
pub(super) fn check_credit_word(c: NocCoord<Noc0>, addr: u32) -> Result<()> {
    if !tt_isa::noc::grid::is_tensix_geometry(c.x(), c.y()) {
        return Err(LinkError::Invalid("not a Tensix tile's coordinate"));
    }
    if !tt_isa::dm::credit_addr(addr) {
        return Err(LinkError::Invalid(
            "not a credit word (tt_isa::dm::credit_addr)",
        ));
    }
    Ok(())
}

/// Record words 5 and 6 for `signal`.
pub(super) fn signal_words(signal: Signal, niu: Niu) -> Result<(u32, u32)> {
    Ok(match signal {
        Signal::None => (0, 0),
        Signal::Tensix(c, addr) => {
            check_credit_word(c, addr)?;
            (mover::signal_word(c.x(), c.y()), addr)
        }
        Signal::Ethernet(_) if niu == Niu::Noc1 => {
            return Err(LinkError::Invalid(
                "an Ethernet tile's NoC #1 coordinate is not established: Signal::Ethernet is NoC #0 only",
            ))
        }
        Signal::Ethernet(t) => {
            let c = t.coord();
            (mover::signal_word(c.x(), c.y()), mover::queue::READY as u32)
        }
        Signal::PartnerReady => (
            mover::SIGNAL_VALID | mover::SIGNAL_SELF,
            mover::queue::READY as u32,
        ),
    })
}
