//! Units that read the same keys and values: one reads GDDR, the others copy from its L1.

use tt_isa::dm::op;

use super::{Block, Chain};

/// Units that share one's reads of the keys and values: it reads them from GDDR, the others copy them
/// from its L1. 960 rows over 263,040 keys (card 0): 46.9 ms alone (`1798094379`), 27.9 in fours
/// (`1798098157`); twos and eights timed within 1.5% of fours (`1798094405`, `1798094418`).
pub(super) const SHARED: usize = 4;

/// The credit words of the copies ([`tt_isa::dm::CREDITS`]): a reader's count of the blocks its holder
/// has read, and a holder's of the copies taken of each half's.
const READY: u32 = 0;
const FREED: [u32; 2] = [1, 2];

/// Blocks copied from another unit's L1 in this process: what a gate reads to know that units shared.
static COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn copies() -> u64 {
    COPIES.load(std::sync::atomic::Ordering::Relaxed)
}

/// What is done to every copy, for a gate: two faults that must show, and a delay that must not.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyFault {
    /// It reads a unit that holds other keys.
    WrongHolder = 1,
    /// It does not wait for its holder's reads.
    BeforeReady = 2,
    /// It is taken long after its holder's reads, whose next ones must still wait for it.
    Late = 3,
}

static FAULT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[doc(hidden)]
pub fn probe_copies(fault: Option<CopyFault>) {
    FAULT.store(
        fault.map_or(0, |f| f as u8),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Times a late copy ([`CopyFault::Late`]) first reads its block from GDDR.
const LATE: usize = 6;

fn faulty(fault: CopyFault) -> bool {
    FAULT.load(std::sync::atomic::Ordering::Relaxed) == fault as u8
}

/// A unit's part in a group whose units read the same keys and values, block for block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Part {
    Alone,
    /// Reads them, for the units at these tiles as well.
    Holder(Vec<(u8, u8)>),
    /// Copies them from the unit at `from`, crediting its `holder`: one unit, but for a gate's fault.
    Reader {
        holder: (u8, u8),
        from: (u8, u8),
    },
}

/// What one unit reads of the keys and values: each block's place, and the half it lands in.
pub(super) type Reads = Vec<(Block, usize)>;

/// Each unit's part: the units whose `reads` are the same in groups of `most`, the first the holder.
/// Nobody shares where `tiles` does not name every unit's tile.
pub(super) fn parts(reads: &[Reads], tiles: &[(u8, u8)], most: usize) -> Vec<Part> {
    let mut parts = vec![Part::Alone; reads.len()];
    if tiles.len() < reads.len() || most < 2 {
        return parts;
    }
    let mut same: std::collections::HashMap<&Reads, Vec<usize>> = std::collections::HashMap::new();
    for (u, r) in reads.iter().enumerate().filter(|(_, r)| !r.is_empty()) {
        same.entry(r).or_default().push(u);
    }
    for group in same.values().flat_map(|units| units.chunks(most)) {
        if let [holder, readers @ ..] = group {
            if !readers.is_empty() {
                parts[*holder] = Part::Holder(readers.iter().map(|&u| tiles[u]).collect());
            }
            for &u in readers {
                let (holder, from) = (tiles[*holder], tiles[*holder]);
                parts[u] = Part::Reader { holder, from };
            }
        }
    }
    if faulty(CopyFault::WrongHolder) {
        let holders: Vec<usize> = (0..parts.len())
            .filter(|&u| matches!(parts[u], Part::Holder(_)))
            .collect();
        for (u, part) in parts.iter_mut().enumerate() {
            if let Part::Reader { from, .. } = part {
                let other = holders.iter().find(|&&h| reads[h] != reads[u]);
                *from = other.map_or(*from, |&h| tiles[h]);
            }
        }
    }
    parts
}

/// What each unit reads of the keys and values, and of a bias where it is `shared`: any other is the
/// unit's own to read.
pub(super) fn reads_of(
    chains: &[Chain],
    halves: &[Vec<usize>],
    units: usize,
    shared: impl Fn(&Block) -> Option<[usize; 2]>,
) -> Vec<Reads> {
    let mut reads: Vec<Reads> = vec![Vec::new(); units.min(chains.len())];
    for (n, (chain, halves)) in chains.iter().zip(halves).enumerate() {
        let same = |b: &Block| Block {
            bias: shared(b).unwrap_or_default(),
            ..*b
        };
        reads[n % units].extend(chain.blocks.iter().map(same).zip(halves.iter().copied()));
    }
    reads
}

/// A unit's counts in its credit words as its lists are built.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Counts {
    ready: u32,
    freed: [u32; 2],
}

fn credit((x, y): (u8, u8), word: u32, by: u32) -> [u32; 8] {
    let word = tt_isa::dm::credit_word(word);
    [op::CREDIT, x as u32, y as u32, word, by, 0, 0, 0]
}

fn wait_credit(word: u32, count: u32) -> [u32; 8] {
    let word = tt_isa::dm::credit_word(word);
    [op::WAIT_CREDIT, word, count, 0, 0, 0, 0, 0]
}

/// The entries that bring one block to half `half`: `own`, the unit's own reads into it, and its keys and
/// values, by `gathers`, which read `slots` (address and bytes), or by copies of them.
///
/// A holder reads anything into a half, its `own` too, only once every copy of what it last read there
/// is taken: a shorter block's bias lies where a longer one's keys did. It credits its readers when
/// the reads have landed ([`op::CREDIT`] waits for them); a reader waits for that, copies, and
/// credits the half free. A reader's copy waits only for its holder's reads, a holder's reads only
/// for copies of blocks before, so the waits cannot cycle.
pub(super) fn shared_reads(
    part: &Part,
    counts: &mut Counts,
    half: usize,
    own: Vec<[u32; 8]>,
    gathers: Vec<[u32; 8]>,
    slots: &[(u64, u64)],
) -> Vec<[u32; 8]> {
    let mut p = Vec::new();
    match part {
        Part::Alone => {
            p.extend(own);
            p.extend(gathers);
        }
        Part::Holder(readers) => {
            if counts.freed[half] > 0 {
                p.push(wait_credit(FREED[half], counts.freed[half]));
            }
            p.extend(own);
            p.extend(gathers);
            p.extend(readers.iter().map(|&at| credit(at, READY, 1)));
            counts.freed[half] += readers.len() as u32;
        }
        &Part::Reader { holder, from: unit } => {
            counts.ready += 1;
            p.extend(own);
            if faulty(CopyFault::Late) {
                // Into slots the copy then fills.
                (0..LATE).for_each(|_| p.extend(&gathers));
            }
            if !faulty(CopyFault::BeforeReady) {
                p.push(wait_credit(READY, counts.ready));
            }
            COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let max = tt_isa::noc::niu::MAX_REQUEST_BYTES as u64;
            for &(from, bytes) in slots {
                for off in (0..bytes).step_by(max as usize) {
                    let (at, len) = ((from + off) as u32, (bytes - off).min(max) as u32);
                    p.push([op::READ_L1, unit.0 as u32, unit.1 as u32, at, at, len, 0, 0]);
                }
            }
            p.push(credit(holder, FREED[half], 1));
        }
    }
    p
}

/// A unit's credit words back to zero, for its last list: a holder's once every copy is counted.
pub(super) fn restore(at: (u8, u8), counts: Counts) -> Vec<[u32; 8]> {
    let mut p = Vec::new();
    if counts.ready > 0 {
        p.push(credit(at, READY, counts.ready.wrapping_neg()));
    }
    for (word, n) in FREED.into_iter().zip(counts.freed).filter(|&(_, n)| n > 0) {
        p.push(wait_credit(word, n));
        p.push(credit(at, word, n.wrapping_neg()));
    }
    p
}
