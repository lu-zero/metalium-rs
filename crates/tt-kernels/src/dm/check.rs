//! What the host refuses before a list reaches a mover: an entry outside its arena, a write to a tile
//! that is not the session's, a packet that breaks its ownership rules.

use tt_isa::dataflow::{Channel, Endpoint};
use tt_isa::dm::{self, op, record, Entry, Mover, Transform};
use tt_isa::noc::NocId;

use super::error::{DmError, Result};
use super::{DataMover, WriteNoc};

/// What the host does about a list that reads or writes L1 outside the data arena
/// (`tt_isa::l1::DATA`): the mover's own regions, the images and the mailboxes are not a list's to name.
/// Enforced unless `TT_CONTAIN` is `report` (print each violation and carry on, the survey that found
/// the whole simulator suite names none) or `off`. Both modes' hosts; a list that was checked cannot
/// aim a read at the mover's key, ring or image.
#[derive(Copy, Clone, Eq, PartialEq)]
enum Containment {
    Off,
    /// Print each violation to stderr (the survey of which lists name other regions).
    Report,
    Enforce,
}

fn containment() -> Containment {
    use std::sync::OnceLock;
    static MODE: OnceLock<Containment> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("TT_CONTAIN").as_deref() {
        Ok("report") => Containment::Report,
        Ok("off") => Containment::Off,
        _ => Containment::Enforce,
    })
}

/// A program-restore list's check ([`DataMover::enqueue_program_restore`]): on B, at most
/// `dm::LIST_MAX` entries, each a plain `READ` (no transform) whose whole L1 range lies in
/// `tt_isa::l1::PROGRAM_CACHE`, decoded against the chip's `usable` channels as the mover will.
pub fn check_program_restore(mover: Mover, usable: u32, reads: &[[u32; 8]]) -> Result<()> {
    if reads.is_empty() || reads.len() > dm::LIST_MAX as usize {
        return Err(DmError::Invalid(dm::error::LENGTH));
    }
    if mover != Mover::B {
        return Err(DmError::Invalid(dm::error::DIRECTION));
    }
    for e in reads {
        if e[0] != op::READ {
            return Err(DmError::Invalid(dm::error::OP));
        }
        match Entry::decode(usable, *e).map_err(DmError::Invalid)? {
            Entry::Move {
                descriptor,
                transform: Transform::None,
            } if tt_isa::l1::PROGRAM_CACHE
                .contains(descriptor.l1 as u64, descriptor.range.len()) => {}
            _ => return Err(DmError::Invalid(dm::error::RANGE)),
        }
    }
    Ok(())
}

/// `op`'s access of `len` bytes at L1 address `l1` lies in `arena`: the data arena, or the trace
/// arena while a capture plans into it ([`DataMover::set_arena`]).
fn contained(arena: tt_isa::l1::Region, op: u32, l1: u32, len: u64) -> Result<()> {
    let mode = containment();
    if mode == Containment::Off || arena.contains(l1 as u64, len) {
        return Ok(());
    }
    if mode == Containment::Report {
        eprintln!("CONTAIN op={op:#x} l1={l1:#x} len={len}");
        return Ok(());
    }
    Err(DmError::Invalid(dm::error::RANGE))
}

/// [`Entry::decode`], and a read or write's L1 range must be in `arena` ([`contained`]).
fn decode_contained(
    arena: tt_isa::l1::Region,
    usable: u32,
    e: [u32; 8],
) -> std::result::Result<(), u32> {
    match Entry::decode(usable, e)? {
        Entry::Move { descriptor, .. } => {
            contained(arena, e[0], descriptor.l1, descriptor.range.len())
                .map_err(|_| dm::error::RANGE)?;
        }
        Entry::CopyWords {
            src,
            dst,
            count,
            src_stride,
            dst_stride,
            reps,
            src_rep,
            dst_rep,
            halfwords,
        } => {
            let width = if halfwords { 2u64 } else { 4u64 };
            for (at, stride, step) in [(src, src_stride, src_rep), (dst, dst_stride, dst_rep)] {
                let end = at as u64
                    + (reps - 1) as u64 * step as u64
                    + (count - 1) as u64 * stride as u64
                    + width;
                if (at as u64) < arena.base || end > arena.end {
                    return Err(dm::error::RANGE);
                }
            }
        }
        _ => {}
    }
    Ok(())
}

impl<N: NocId> DataMover<N> {
    /// Check `entries` as the mover will, so a bad entry costs no PCIe: a
    /// plain entry decoded, a record expanded and every entry it makes decoded.
    pub(super) fn check(&self, entries: &[[u32; 8]]) -> Result<()> {
        self.check_as(self.mover, entries)
    }

    /// [`DataMover::check`] for `mover`'s direction: a packet's writer
    /// section is NC's, whichever mover it is queued on.
    fn check_as(&self, mover: Mover, entries: &[[u32; 8]]) -> Result<()> {
        if entries.is_empty() || entries.len() > dm::LIST_MAX as usize {
            return Err(DmError::Invalid(dm::error::LENGTH));
        }
        let usable = self.usable as u32;
        if entries[0][0] == op::PAIR {
            if self.mover != Mover::B
                || tt_isa::dataflow::packet_length(entries[0]).map_err(DmError::Invalid)?
                    != entries.len()
            {
                return Err(DmError::Invalid(dm::error::LENGTH));
            }
            self.check_as(Mover::B, &entries[1..1 + entries[0][1] as usize])?;
            let writer_end = 1 + entries[0][1] as usize + entries[0][2] as usize;
            self.check_as(Mover::NC, &entries[1 + entries[0][1] as usize..writer_end])?;
            check_pair(&entries[..writer_end]).map_err(DmError::Invalid)?;
            if entries[0][4] != 0 {
                if entries[writer_end][0] != op::BARRIER {
                    return Err(DmError::Invalid(dm::error::OP));
                }
                self.check_as(Mover::B, &entries[writer_end..])?;
            }
            return Ok(());
        }
        let mut i = 0;
        while i < entries.len() {
            if entries[i][0] == op::LOOP {
                if mover != Mover::B {
                    return Err(DmError::Invalid(dm::error::DIRECTION));
                }
                let check_one = |e: [u32; 8]| {
                    decode_contained(self.arena, usable, e)?;
                    let ethernet = matches!(e[0], op::WRITE_L1 | op::CREDIT)
                        && u8::try_from(e[1])
                            .ok()
                            .zip(u8::try_from(e[2]).ok())
                            .is_some_and(|(x, y)| tt_isa::noc::grid::is_ethernet_translated(x, y));
                    if ethernet {
                        return Err(dm::error::DIRECTION);
                    }
                    if matches!(
                        e[0],
                        op::WRITE_L1 | op::WRITE_L1_MCAST | op::READ_L1 | op::CREDIT
                    ) && !self.l1_writes.admits(e)
                    {
                        return Err(dm::error::RANGE);
                    }
                    let credits = tt_isa::dm::CREDITS..tt_isa::dm::CREDITS_END;
                    if e[0] == op::WAIT_CREDIT && !credits.contains(&(e[1] as u64)) {
                        contained(self.arena, op::WAIT_CREDIT, e[1], 4)
                            .map_err(|_| dm::error::RANGE)?;
                    }
                    Ok(())
                };
                let (reps, delta_entries, body_len, _gen_step) =
                    dm::validate_loop(&entries[i..]).map_err(DmError::Invalid)?;
                let total = 1 + delta_entries + body_len;
                let mut body = [[0u32; 8]; dm::TRACE_CHUNK_ENTRIES as usize];
                body[..body_len].copy_from_slice(&entries[i + 1 + delta_entries..i + total]);
                let deltas = &entries[i + 1..i + 1 + delta_entries];
                for iter in 0..reps {
                    if iter > 0 {
                        for d in deltas {
                            for pair in d.chunks_exact(2) {
                                let (pos, step) = (pair[0], pair[1]);
                                if pos == 0 && step == 0 {
                                    continue;
                                }
                                let (ei, wi) = dm::loop_delta_unpack(pos);
                                body[ei][wi] = body[ei][wi].wrapping_add(step);
                            }
                        }
                    }
                    let mut k = 0;
                    while k < body_len {
                        let n = record::len(body[k][0]).max(1);
                        if n == 1 {
                            check_one(body[k]).map_err(DmError::Invalid)?;
                        } else {
                            record::expand(&body[k..k + n], check_one).map_err(DmError::Invalid)?;
                        }
                        k += n;
                    }
                }
                i += total;
                continue;
            }
            let n = record::len(entries[i][0]);
            if !mover.permits(entries[i][0]) {
                return Err(DmError::Invalid(dm::error::DIRECTION));
            }
            if n == 1 {
                decode_contained(self.arena, usable, entries[i]).map_err(DmError::Invalid)?;
                let e = entries[i];
                let ethernet = matches!(e[0], op::WRITE_L1 | op::CREDIT)
                    && u8::try_from(e[1])
                        .ok()
                        .zip(u8::try_from(e[2]).ok())
                        .is_some_and(|(x, y)| tt_isa::noc::grid::is_ethernet_translated(x, y));
                if ethernet {
                    if mover != dm::Mover::NC || self.write_noc.get() != WriteNoc::Noc1 {
                        return Err(DmError::Invalid(dm::error::DIRECTION));
                    }
                    if !self.eth_writes.tiles.contains(&(e[1] as u8, e[2] as u8)) {
                        return Err(DmError::Invalid(dm::error::RANGE));
                    }
                } else if matches!(
                    entries[i][0],
                    op::WRITE_L1 | op::WRITE_L1_MCAST | op::READ_L1 | op::CREDIT
                ) && !self.l1_writes.admits(entries[i])
                {
                    return Err(DmError::Invalid(dm::error::RANGE));
                }
                // A credit word waited on is this tile's, in what its lists may name, or one of
                // its op-level credit words (`tt_isa::dm::CREDITS`), which no arena holds.
                let credits = tt_isa::dm::CREDITS..tt_isa::dm::CREDITS_END;
                if entries[i][0] == op::WAIT_CREDIT && !credits.contains(&(entries[i][1] as u64)) {
                    contained(self.arena, op::WAIT_CREDIT, entries[i][1], 4)?;
                }
            } else {
                let rec = entries
                    .get(i..i + n)
                    .ok_or(DmError::Invalid(dm::error::LENGTH))?;
                record::expand(rec, |e| decode_contained(self.arena, usable, e))
                    .map_err(DmError::Invalid)?;
            }
            i += n;
        }
        Ok(())
    }

    /// Check `entries` as [`DataMover::enqueue`] will before it writes them:
    /// the same decode, so a caller that times the check apart from the queue
    /// ([`DataMover::enqueue_checked`]) refuses exactly what `enqueue` would.
    pub fn check_list(&self, entries: &[[u32; 8]]) -> Result<()> {
        self.check(entries)
    }

    /// [`DataMover::enqueue_program_restore`]'s check ([`check_program_restore`]).
    pub fn check_program_restore(&self, reads: &[[u32; 8]]) -> Result<()> {
        check_program_restore(self.mover, self.usable as u32, reads)
    }
}

/// The Ethernet tiles a mover may write and credit ([`DataMover::set_eth_writes`]): each by
/// its translated coordinate (`tt_isa::eth::EthTile::translated`), which only an enabled tile
/// of this chip's ARC set has, and only those whose E1 runs a ring. What in them is the card's
/// decode (the ring's TX slots and doorbell).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EthWrites {
    pub tiles: Vec<(u8, u8)>,
}

impl EthWrites {
    /// The translated coordinates of `tiles`; `None` if one has none (ttsim's E12 and E13).
    pub fn of(tiles: &[tt_isa::eth::EthTile]) -> Option<Self> {
        let tiles = tiles
            .iter()
            .map(|t| t.translated())
            .collect::<Option<Vec<_>>>()?;
        Some(EthWrites { tiles })
    }
}

/// Where a mover's [`op::WRITE_L1`] entries may write: into `window` of the L1 of one of `tiles`.
/// The card checks only that a destination could be a Tensix tile and lies in `DATA`; a coordinate
/// of a tile this chip does not have is a NoC access nothing answers, which hangs the NoC and can
/// take the host down (`docs/learnings/ttsim-divergence.md` row 35). So the host refuses every
/// `WRITE_L1` but those into the tiles its session runs on (each read off the chip's grid) and the
/// window it keeps for them (a capture's persistent region, `docs/guide/l1-residency.md`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct L1Writes {
    /// `(x, y)` as the session names its tiles.
    pub tiles: Vec<(u8, u8)>,
    /// Inside `tt_isa::l1::DATA`; empty refuses every write.
    pub window: std::ops::Range<u64>,
    /// Where an [`op::READ_L1`] may also read, beyond `window`: a holder's slots, which its
    /// readers copy (`crate::tile_op::reuse`), wherever the op's arena placed them. Inside
    /// `tt_isa::l1::LISTED`; empty admits reads only inside `window`. Reading moves nothing into
    /// the tile read, so a capture's narrower write window (planned residency) leaves it.
    pub reads: std::ops::Range<u64>,
}

impl L1Writes {
    /// Whether [`op::WRITE_L1`] or [`op::WRITE_L1_MCAST`] entry `e` writes inside the window of
    /// the tiles (one of them, or a rectangle all of whose tiles are), [`op::READ_L1`] entry
    /// `e` reads inside the window or the read window of one of them, or [`op::CREDIT`] entry
    /// `e` credits a word inside the window of one of them or of its [`tt_isa::dm::CREDITS`] (as
    /// a 16-byte [`op::WRITE_L1_MCAST`] may set one of those).
    pub fn admits(&self, e: [u32; 8]) -> bool {
        let (to, len) = if e[0] == op::CREDIT {
            (e[3] as u64, 4)
        } else {
            (e[3] as u64, e[5] as u64)
        };
        let ours = |x: u8, y: u8| self.tiles.contains(&(x, y));
        let tiles = match e[0] {
            op::WRITE_L1 | op::READ_L1 | op::CREDIT => u8::try_from(e[1])
                .ok()
                .zip(u8::try_from(e[2]).ok())
                .is_some_and(|(x, y)| ours(x, y)),
            op::WRITE_L1_MCAST => {
                let [x0, y0, x1, y1] = e[1].to_le_bytes();
                x0 <= x1 && y0 <= y1 && (y0..=y1).all(|y| (x0..=x1).all(|x| ours(x, y)))
            }
            _ => false,
        };
        // The op-level credit words are no op's L1 (`tt_isa::dm::CREDITS`): a credit to one of a
        // session tile's is admitted whatever the window, as is a multicast of one word's 16
        // bytes into them (a sender's ready count, `crate::tile_op::multicast`).
        let in_credits = to >= tt_isa::dm::CREDITS && to + len <= tt_isa::dm::CREDITS_END;
        let credits = in_credits
            && (e[0] == op::CREDIT || (e[0] == op::WRITE_L1_MCAST && len == 16 && to % 16 == 0));
        let inside = |w: &std::ops::Range<u64>| to >= w.start && to + len <= w.end;
        let read = e[0] == op::READ_L1 && inside(&self.reads);
        tiles && (credits || read || inside(&self.window))
    }
}

/// A shared packet's ownership rules, beyond what each entry's decode checks:
/// every credit names the header's capacity (the role scripts carry it too,
/// from the same header), and the writer section only writes -- to GDDR, or
/// to other tiles' L1 ([`op::WRITE_L1`], checked against the mover's
/// [`L1Writes`]) -- so NC stays on NoC #1: an NC read would share B's NoC #0
/// initiator. `entries` is the header, the reader section and the writer
/// section.
pub fn check_pair(entries: &[[u32; 8]]) -> std::result::Result<(), u32> {
    let header = entries.first().ok_or(dm::error::LENGTH)?;
    let capacity = header[3];
    let readers = header[1] as usize;
    if entries.len() != 1 + readers + header[2] as usize {
        return Err(dm::error::LENGTH);
    }
    let endpoint = |writer: bool| {
        if writer {
            Endpoint::Writer
        } else {
            Endpoint::Reader
        }
    };
    // One pass over entry heads: the sections were each checked entry by
    // entry already (`DataMover::check`), so a record is judged by its kind.
    let each = |section: &[[u32; 8]], writer: bool| -> std::result::Result<(), u32> {
        let mut index = 0;
        while index < section.len() {
            let head = section[index];
            if head[0] == op::LOOP {
                if writer {
                    return Err(dm::error::DIRECTION);
                }
                index += dm::loop_span(head).ok_or(dm::error::LENGTH)?;
                continue;
            }
            let count = record::len(head[0]);
            if count > 1 {
                // Only the L1 -> GDDR records may be the writer's.
                if writer && record::direction(head[0]) != Some(record::Direction::Write) {
                    return Err(dm::error::OP);
                }
            } else {
                match Entry::decode(u32::MAX, head)? {
                    // The reader holds the producer's credits (input,
                    // transfer) and the writer the consumer's (output,
                    // transfer), every one at the header's capacity.
                    Entry::Buffer {
                        stream,
                        action,
                        capacity: c,
                    } if c as u32 == capacity
                        && Channel::of(stream, c)
                            .is_some_and(|ch| ch.permits(endpoint(writer), action)) => {}
                    Entry::Buffer { .. } => return Err(dm::error::OP),
                    Entry::Move { descriptor, .. } if writer && descriptor.op == op::WRITE => {}
                    Entry::L1Write { .. } | Entry::L1Multicast { .. } if writer => {}
                    // A cross-core channel's credits, either way (`crate::channel`).
                    Entry::Credit { .. } | Entry::WaitCredit { .. } if writer => {}
                    Entry::CheckFlags { .. } | Entry::Compact(_) if writer => {}
                    _ if writer => return Err(dm::error::OP),
                    _ => {}
                }
            }
            index += count;
        }
        Ok(())
    };
    each(&entries[1..1 + readers], false)?;
    each(&entries[1 + readers..], true)
}

#[cfg(test)]
mod l1_writes {
    use super::L1Writes;
    use tt_isa::dm::op;

    /// A read window admits reads only: a holder's slots may be copied from, never written,
    /// and a read outside both windows, or of a tile not the session's, is refused.
    #[test]
    fn the_read_window_admits_reads_and_no_writes() {
        let w = L1Writes {
            tiles: vec![(1, 2)],
            window: 0x9_0000..0xA_0000,
            reads: 0x2_0000..0x8_0000,
        };
        let read = |x, from, len| [op::READ_L1, x, 2, from, 0x3_0000, len, 0, 0];
        let write = |to, len| [op::WRITE_L1, 1, 2, to, 0x3_0000, len, 0, 0];
        assert!(
            w.admits(read(1, 0x2_0000, 0x1000)),
            "a read in the read window"
        );
        assert!(
            w.admits(read(1, 0x9_0000, 0x1000)),
            "a read in the write window"
        );
        assert!(
            !w.admits(read(1, 0x7_F000, 0x2000)),
            "a read past the read window"
        );
        assert!(
            !w.admits(read(1, 0x8_0000, 0x1000)),
            "a read between the windows"
        );
        assert!(
            !w.admits(read(3, 0x2_0000, 0x1000)),
            "a read of a tile not ours"
        );
        assert!(
            !w.admits(write(0x2_0000, 0x1000)),
            "a write in the read window"
        );
        assert!(
            w.admits(write(0x9_0000, 0x1000)),
            "a write in the write window"
        );
        let none = L1Writes { reads: 0..0, ..w };
        assert!(!none.admits(read(1, 0x2_0000, 0x1000)), "no read window");
    }
}

#[cfg(test)]
mod program_restore {
    use super::{check_program_restore, DmError};
    use tt_isa::dm::{self, op, Mover};
    use tt_isa::l1::{DATA, PROGRAM_CACHE};

    const USABLE: u32 = 0xff;

    fn read(l1: u64, len: u32) -> [u32; 8] {
        // GDDR offset with the L1 address's 64-byte residue, as the session stores it.
        [
            op::READ,
            0,
            0,
            0x10_0000 + (l1 % 64) as u32,
            l1 as u32,
            len,
            0,
            0,
        ]
    }

    fn code(r: Result<(), DmError>) -> u32 {
        match r {
            Ok(()) => dm::error::NONE,
            Err(DmError::Invalid(c)) => c,
            Err(e) => panic!("{e:?}"),
        }
    }

    #[test]
    fn a_read_into_the_program_cache_passes() {
        let at = PROGRAM_CACHE.base + 0x40;
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &[read(at, 4096)])),
            0
        );
        let last = PROGRAM_CACHE.end - 64;
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &[read(last, 64)])),
            0
        );
    }

    #[test]
    fn anything_else_is_refused() {
        let at = PROGRAM_CACHE.base + 0x40;
        // Out of the cache: the arena, a range that starts in it and runs below, and past L1.
        for e in [read(DATA.base, 4096), read(PROGRAM_CACHE.base - 64, 128)] {
            assert_eq!(
                code(check_program_restore(Mover::B, USABLE, &[e])),
                dm::error::RANGE,
                "{e:x?}"
            );
        }
        assert_ne!(
            code(check_program_restore(
                Mover::B,
                USABLE,
                &[read(PROGRAM_CACHE.end - 64, 128)]
            )),
            dm::error::NONE
        );
        // Not a plain read.
        let mut w = read(at, 64);
        w[0] = op::WRITE;
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &[w])),
            dm::error::OP
        );
        // On NC, which only writes.
        assert_eq!(
            code(check_program_restore(Mover::NC, USABLE, &[read(at, 64)])),
            dm::error::DIRECTION
        );
        // A misaligned GDDR offset, an empty list and one too long.
        let mut m = read(at, 64);
        m[3] += 16;
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &[m])),
            dm::error::ALIGNMENT
        );
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &[])),
            dm::error::LENGTH
        );
        let long = vec![read(at, 64); dm::LIST_MAX as usize + 1];
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &long)),
            dm::error::LENGTH
        );
    }
}
