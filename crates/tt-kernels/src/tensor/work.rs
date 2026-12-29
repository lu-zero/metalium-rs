//! What a builder returns: an op's jobs and their steps ([`Work`], [`Job`], [`Step`]), and the
//! helpers that deal them out.

use std::sync::Arc;

use tt_isa::dm::TILE_SLOT;
use tt_isa::isa::Instruction;

use super::error::{Result, TensorError};
use super::DramTensor;
use crate::matmul::{self, Fidelity, SrcRoute, Staging};

/// One step of a [`Job`], run on one tile.
#[derive(Clone, Debug)]
pub enum Step {
    /// A data-mover list on the tile's RISCV B: entries (`tt_isa::dm::Entry`)
    /// and op records (`tt_isa::dm::record`), which the mover expands. Any
    /// length: the session splits it into lists the mover takes, never inside
    /// a record.
    List {
        /// What it is, for [`stats`].
        what: &'static str,
        entries: Vec<[u32; 8]>,
    },
    /// A kernel on the tile's resident roles: its three role programs, run
    /// concurrently, and the semaphores its plan gave it as a run initialises
    /// them (`crate::l1::Plan::semaphore_init`). It must leave every one where
    /// it started (`Kernel::restores_semaphores`), since the mover runs it
    /// back to back with no setup between runs.
    Kernel {
        roles: Arc<[Vec<Instruction>; 3]>,
        init: Vec<crate::runtime::SemaphoreInit>,
        /// Each role's MOP Expander configuration (`runtime::Kernel::mop`):
        /// the kernels of one list share it, so a list ends where it changes.
        mop: Box<[Option<tt_isa::frontend::mop::MopConfig>; 3]>,
        /// Each role's block repeats (`runtime::Kernel::loops`): shared by a
        /// list's kernels as `mop` is, since the table is a descriptor word.
        loops: Arc<[Vec<crate::code::Loop>; 3]>,
        /// Which half of a double-buffered pair this kernel's block is staged
        /// in (`matmul::Staging::SlotsHalf`), if it is: the session may then
        /// overlap the moves of a unit's next and last blocks with it
        /// (checklist 9.15). `None` runs it as one `KERNEL`.
        half: Option<u8>,
    },
    /// A standalone transfer through L1: B reads each batch in and NC writes
    /// it out, one credit a batch (`tt_isa::dataflow::Stream::Transfer`).
    /// Consecutive transfers of the same depth on a tile share one shared
    /// packet (`dm::op::PAIR`) with no kernel in it, so B only reads and NC
    /// only writes GDDR.
    Transfer {
        /// What it is, for [`stats`].
        what: &'static str,
        /// Batches in flight: 1, the next batch reads only after this one's
        /// writes are acknowledged, or 2, alternating halves of a staging
        /// area. The builder places each batch's slots to match.
        depth: u16,
        batches: Vec<TransferBatch>,
    },
}

/// One credit of a [`Step::Transfer`]: the entries B runs to fill its slots
/// (reads, and what shapes them: host moves, tilizes, padding fills) and the
/// entries NC runs to write them out (`WRITE` entries and writing records).
/// Each side must stay within [`TRANSFER_SIDE_MAX`] entries, so a batch fits a
/// packet.
#[derive(Clone, Debug)]
pub struct TransferBatch {
    pub read: Vec<[u32; 8]>,
    pub write: Vec<[u32; 8]>,
}

/// Most entries either side of a [`TransferBatch`] may hold: with its two
/// credits, a batch's side stays under half a packet (`tt_isa::dm::LIST_MAX`).
pub const TRANSFER_SIDE_MAX: usize = 240;

/// Steps that must run in order on one tile, from one L1 staging area. The
/// jobs of one op are independent of each other: each reads only GDDR and
/// writes only its own output tiles, so they may run on different tiles, in
/// any order, and give the same bits.
pub type Job = Vec<Step>;

/// What an op leaves to run: its output, already allocated, and its jobs.
pub struct Work {
    pub out: DramTensor,
    pub jobs: Vec<Job>,
    /// What the op is, for the L2 graph ([`crate::graph`]): every op says.
    pub desc: crate::graph::OpDesc,
}

/// `0..len` in contiguous runs: one per unit while there is an item for each,
/// more if a run would exceed `max` items, and as even as integer division
/// allows (no two runs differ by more than one item).
pub fn runs(len: usize, units: usize, max: usize) -> Vec<std::ops::Range<usize>> {
    let parts = units.max(1).min(len).max(len.div_ceil(max.max(1)));
    (0..parts)
        .map(|p| p * len / parts..(p + 1) * len / parts)
        .collect()
}

/// `[mc, nc]` output tiles per block, shrunk from the one-tile plan's until
/// there are at least `units` blocks or no output tile is left to split.
/// Shrinking only ever makes a block smaller, so it still fits wherever the
/// plan's did, and `K` is never touched: each output tile is the same
/// accumulation, in the same order, whichever block it falls in.
pub fn blocks([mt, nt]: [usize; 2], [mc, nc]: [usize; 2], units: usize) -> [usize; 2] {
    let (mut pm, mut pn) = (mt.div_ceil(mc), nt.div_ceil(nc));
    let (mut mc, mut nc) = (mc, nc);
    while mt.div_ceil(mc) * nt.div_ceil(nc) < units && (mc > 1 || nc > 1) {
        // Split the wider side of the block, so blocks stay square-ish and
        // each tile's gather reuses as much of its operands as it can.
        if nc >= mc && nc > 1 {
            pn += 1;
            nc = nt.div_ceil(pn);
        } else {
            pm += 1;
            mc = mt.div_ceil(pm);
        }
    }
    [mc, nc]
}

/// Whether a GDDR matmul gains by pipelining (`Staging::SlotsHalf`): `K`
/// still whole in half the arena, at least two blocks a unit to overlap, and
/// no more than twice the operand tiles gathered. Half-arena blocks are
/// smaller, so each output block re-gathers its operands more often; past
/// twice, card 0 found the gathers outweigh the overlap (1024^3 on 8 tiles:
/// 1x2-tile blocks, x2.18 the tiles, 1.3x slower), and below two blocks a
/// unit there is nothing to overlap.
pub fn pipelining_pays(
    [m, k, n]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
) -> bool {
    let [mt, kt, nt] = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    // What each staging's plan needs of the arena: noted below only where both answers decide.
    let floors = std::cell::Cell::new(0);
    // Tiles gathered over the whole op, and blocks, for a staging.
    let gathered = |st: Staging| -> Option<(usize, usize)> {
        let (s, floor) = matmul::plan_floor([m, k, n], route, fidelity, st);
        let s = s?;
        if s.tiles[1] < kt {
            return None;
        }
        floors.set(floors.get().max(floor));
        let [mc, nc] = blocks([mt, nt], [s.tiles[0], s.tiles[2]], units);
        let (mut tiles, mut count) = (0, 0);
        for i0 in (0..mt).step_by(mc) {
            for j0 in (0..nt).step_by(nc) {
                tiles += (mc.min(mt - i0) + nc.min(nt - j0)) * kt;
                count += 1;
            }
        }
        Some((tiles, count))
    };
    let (Some((full, _)), Some((half, count))) =
        (gathered(Staging::Slots), gathered(Staging::SlotsHalf))
    else {
        // A staging that cannot hold `K` whole cannot in a smaller arena either: no smaller arena
        // changes the answer.
        return false;
    };
    // Both plans decide; a smaller arena that narrowed either could change the answer
    // (`docs/guide/l1-residency.md`).
    crate::l1::note_planned(crate::l1::Planned {
        top: 0,
        need: floors.get(),
    });
    count >= 2 * units.max(1) && half <= 2 * full
}

/// `slots` tile slots of scratch for the mover's own use, planned in the data
/// arena (`crate::l1`): where an element-wise run or a column sum stages its
/// tiles.
/// `want` staging slots, or as many as the arena holds ([`crate::l1::arena`]) where fewer: an even
/// number, at least two, so batches can alternate halves.
pub(super) fn arena_group(want: usize) -> usize {
    let slots = (crate::l1::arena().len() / TILE_SLOT) as usize;
    want.min(slots / 2 * 2).max(2)
}

pub(super) fn staging(name: &'static str, slots: usize) -> Result<u64> {
    let mut req = crate::l1::Requirements::new(1);
    let b = req.scratch(name, slots as u64 * TILE_SLOT, tt_isa::dram::ALIGN, 0..1);
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    Ok(plan.addr(b))
}

/// One semaphore initialisation for every kernel of `job`, where their plans agree on each
/// semaphore's starting value (the matmul's, SFPU's and reduction's do: theirs number from zero in
/// the same order). A kernel leaves every semaphore as it found it, those it never takes
/// included, so the union is each one's own. Consecutive blocks join one ownership region only
/// with equal initialisations: one region a job, not one a kernel (~3.5 us each). Where two
/// disagree, `job` is left as it is.
pub(crate) fn share_semaphore_init(job: &mut Job) {
    let mut all: Vec<crate::runtime::SemaphoreInit> = Vec::new();
    for step in job.iter() {
        if let Step::Kernel { init, .. } = step {
            for &(sem, value, max) in init {
                match all.iter().find(|(s, _, _)| *s == sem) {
                    Some(&(_, v, m)) if (v, m) != (value, max) => return,
                    Some(_) => {}
                    None => all.push((sem, value, max)),
                }
            }
        }
    }
    all.sort_by_key(|(s, _, _)| s.index());
    for step in job.iter_mut() {
        if let Step::Kernel { init, .. } = step {
            *init = all.clone();
        }
    }
}
