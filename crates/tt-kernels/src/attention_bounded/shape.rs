//! A chain's L1, and the choice of how many items a chain and keys a block take.

use tt_isa::dm::TILE_SLOT;
use tt_isa::sync::Semaphore;

use super::{Block, Chain};
use crate::l1::Requirements;
use crate::matmul::{self, MatmulSemaphores, SrcRoute};
use crate::tensor::Elem;
use crate::tile_op::dst::DstPlan;

/// A chain's L1.
#[derive(Clone, Debug)]
pub(super) struct Slots {
    pub(super) q: u64,
    pub(super) first: u64,
    pub(super) eye: u64,
    /// Keys (their bias's tiles after them) and values, a half a block in turn.
    pub(super) k: [u64; 2],
    /// The tile of ones, both halves of the values in the slots after it.
    pub(super) ones_b: u64,
    pub(super) v: [u64; 2],
    pub(super) p: u64,
    pub(super) o: u64,
    pub(super) l: u64,
    pub(super) sems: MatmulSemaphores,
    pub(super) cleared: Semaphore,
    pub(super) loaded: Semaphore,
    pub(super) stored: Semaphore,
    /// The quotient's own, starting at one where the blocks' starts at a section each: with one set
    /// of starting values it joins their region.
    pub(super) quotient_free: Semaphore,
    pub(super) init: Vec<crate::runtime::SemaphoreInit>,
}

pub(super) fn plan(tiles: [usize; 3], g: usize, kv_slot: u64) -> Option<Slots> {
    plan_in(crate::l1::arena(), tiles, g, kv_slot)
}

fn plan_in(
    arena: tt_isa::l1::Region,
    [kt, nt, dvt]: [usize; 3],
    g: usize,
    kv_slot: u64,
) -> Option<Slots> {
    let mut req = Requirements::new(1);
    let mut take = |name, tiles: usize, slot: u64| {
        req.scratch(name, tiles as u64 * slot, tt_isa::dram::ALIGN, 0..1)
    };
    let q = take("bounded q", g * kt, TILE_SLOT);
    let first = take("bounded first column", 1, TILE_SLOT);
    let eye = take("bounded identity", 1, TILE_SLOT);
    // The bias's tiles follow the keys'.
    let k = [0; 2].map(|_| take("bounded k", (kt + 1) * nt, kv_slot));
    let v = take("bounded ones and values", 1 + 2 * nt * dvt, kv_slot);
    let p = take("bounded p", g * nt.max(dvt), TILE_SLOT);
    let o = take("bounded o", g * dvt, TILE_SLOT);
    let l = take("bounded l", g, TILE_SLOT);
    let sems = MatmulSemaphores::declare(&mut req, 0..1);
    let cleared = req.semaphore("bounded cleared", 0, 0..1);
    let loaded = req.semaphore("bounded loaded", 0, 0..1);
    let stored = req.semaphore("bounded stored", 0, 0..1);
    let quotient_free = req.semaphore("bounded quotient free", 1, 0..1);
    let plan = req.plan(arena).ok()?;
    let sems = MatmulSemaphores::planned(&plan, sems);
    Some(Slots {
        q: plan.addr(q),
        first: plan.addr(first),
        eye: plan.addr(eye),
        k: k.map(|k| plan.addr(k)),
        ones_b: plan.addr(v),
        v: [0, 1].map(|half| plan.addr(v) + (1 + half * nt * dvt) as u64 * kv_slot),
        p: plan.addr(p),
        o: plan.addr(o),
        l: plan.addr(l),
        sems,
        cleared: plan.semaphore(cleared),
        loaded: plan.semaphore(loaded),
        stored: plan.semaphore(stored),
        quotient_free: plan.semaphore(quotient_free),
        init: matmul::subblock_init(&plan.semaphore_init(), sems, DstPlan::HALF),
    })
}

pub(super) fn kv_route(kv: Elem) -> Option<SrcRoute> {
    use tt_isa::format::TileFormat;
    match kv {
        Elem::F32 => Some(SrcRoute::Tf32FromFp32),
        Elem::BF16 => SrcRoute::edges(TileFormat::FP32, TileFormat::BF16),
        _ => None,
    }
}

/// Whether a chain of `g` items of `d`, blocks of `lb` keys and values of `dv` in `kv` fits.
pub fn fits([d, lb, dv]: [usize; 3], g: usize, kv: Elem) -> bool {
    let whole = |x: usize| x > 0 && x % 32 == 0;
    g > 0
        && [d, lb, dv].into_iter().all(whole)
        && kv_route(kv).is_some_and(|r| plan([d / 32, lb / 32, dv / 32], g, r.b_slot()).is_some())
}

/// `chains` over blocks short enough for the arena as it is, and their length: each block that is longer
/// cut into some that are not, its keys in the same order. `None` where `lb` fits, or nothing does.
///
/// Whoever cut the chains may have done so for the whole arena, on a thread that does not know what of
/// it the capture on the card's own keeps for its plan ([`crate::l1::arena`]).
pub fn shortened(
    chains: &[Chain],
    [d, lb, dv]: [usize; 3],
    kv: Elem,
) -> Option<(Vec<Chain>, usize)> {
    let g = chains.first()?.q.len();
    if fits([d, lb, dv], g, kv) {
        return None;
    }
    let mut shorter = BLOCKS.into_iter().filter(|&shorter| shorter < lb);
    let most = shorter.find(|&shorter| fits([d, shorter, dv], g, kv))?;
    let cut = |b: &Block| {
        let b = *b;
        (0..b.keys).step_by(most).map(move |at| Block {
            segment: b.segment,
            keys: most.min(b.keys - at),
            k: [b.k[0] + at, b.k[1]],
            v: [b.v[0] + at, b.v[1]],
            bias: [b.bias[0] + at, b.bias[1]],
        })
    };
    let chains = chains.iter().map(|c| Chain {
        blocks: c.blocks.iter().flat_map(cut).collect(),
        ..c.clone()
    });
    Some((chains.collect(), most))
}

/// Whether such a block lies in the arena's first two thirds, clear of the ring's half that the next
/// product's first chunk of weights is read into (`matmul::BlockStreamLayout::placed`): its units
/// then read those weights under this op.
pub(super) fn leaves_room([d, lb, dv]: [usize; 3], g: usize, kv: Elem) -> bool {
    let mut arena = crate::l1::arena();
    arena.end -= arena.len() / 3;
    let tiles = [d / 32, lb / 32, dv / 32];
    kv_route(kv)
        .is_some_and(|r| crate::l1::unnoted(|| plan_in(arena, tiles, g, r.b_slot())).is_some())
}

/// The longest block no longer than `lb` that leaves the next product room ([`leaves_room`]), or
/// `lb`.
///
/// For chains with a unit for every block, where shorter blocks cost the chain only more partials to
/// add up. A unit with several blocks would read its partials back more often, and at long contexts
/// lose more than the product gains.
pub(super) fn with_room([d, lb, dv]: [usize; 3], g: usize, kv: Elem) -> usize {
    [lb].into_iter()
        .chain(BLOCKS)
        .find(|&shorter| shorter <= lb && leaves_room([d, shorter, dv], g, kv))
        .unwrap_or(lb)
}

/// Cycles of an item's part of a block: its partials read back and packed, and each tile of keys'
/// products and exponential. Fitted to `d = dv = 128`, BF16 keys and values, HiFi2, 30 tile rows of 16
/// heads over 8,192 and 65,536 keys (card 0, 2026-12-23): within 25% of all seven shapes measured. The
/// exponential's two row groups at a time then took 150 cycles off a tile of keys at three of them.
const ITEM_CYCLES: u64 = 3630;
const KEY_TILE_CYCLES: u64 = 810;
/// Bytes read a cycle of an op's time that the reads add beside the arithmetic: 0.55 of their time at
/// 450 GB/s. The same fit's.
const READ_BYTES_A_CYCLE: u64 = 606;

/// The keys a block may hold.
const BLOCKS: [usize; 11] = [384, 352, 320, 288, 256, 224, 192, 160, 128, 64, 32];

/// The `(g, lb)` expected to take least: `groups` query heads a key/value head, `rows` tile rows of
/// positions over all key/value heads, each against `segments` keys, on `units` units.
///
/// More heads a chain read the keys fewer times; more keys a block read the partials back fewer
/// times. Both take L1, and which binds depends on the units there are for the chains. Where a chain
/// is cut among units, the length that divides its keys evenly among them wins ([`BLOCKS`]).
pub fn shape(
    [d, dv]: [usize; 2],
    groups: usize,
    rows: usize,
    segments: &[usize],
    kv: Elem,
    units: usize,
) -> Option<(usize, usize)> {
    let slot = kv_route(kv)?.b_slot();
    let tiles = (d / 32 + 1 + dv / 32) as u64;
    let cycles = |g: usize, lb: usize| {
        let chains = rows * (groups / g);
        let blocks: usize = segments.iter().map(|l| l.div_ceil(lb)).sum();
        let pieces = (units / chains.max(1)).min(blocks).max(1);
        // `Session::attention_bounded` cuts chains only where there are units for the pieces.
        let deep = match pieces {
            1 => chains.div_ceil(units) * blocks,
            n => blocks.div_ceil(n),
        };
        let nt = (lb / 32) as u64;
        let work = (deep * g) as u64 * (ITEM_CYCLES + KEY_TILE_CYCLES * nt);
        work + (chains * blocks) as u64 * nt * tiles * slot / READ_BYTES_A_CYCLE
    };
    let (g, lb) = (1..=groups)
        .rev()
        .filter(|g| groups % g == 0)
        .flat_map(|g| BLOCKS.map(|lb| (g, lb)))
        .filter(|&(g, lb)| fits([d, lb, dv], g, kv))
        .min_by_key(|&(g, lb)| cycles(g, lb))?;
    let chains = rows * (groups / g);
    let blocks: usize = segments.iter().map(|l| l.div_ceil(lb)).sum();
    Some(match chains * blocks <= units {
        true => (g, with_room([d, lb, dv], g, kv)),
        false => (g, lb),
    })
}

/// Keys a block of [`shape_of_rows`]'s chains where each has blocks enough for its units.
const SHORT_BLOCK: usize = 96;
/// Pieces a chain, and keys over all chains' rows, from which and up to which tile rows are left a
/// chain each ([`shape_of_rows`]).
const APART_PIECES: usize = 12;
const APART_KEYS: usize = 2 * 17_280;

/// How `rows` stacks of `deep` tile rows, a stack's all behind the same columns of every mask, are
/// made chains: `(tile rows a chain, items a chain, lb)`, an item a query head's tile row.
///
/// One chain a stack reads its keys once. A chain a tile row leaves them to be read by a unit in
/// [`SHARED`] of those that want them, but cuts a short cache into fewer pieces to add up. Rounds of
/// five tile rows of one head, `d = dv = 128`, BF16, 120 units, performance contract (card 0,
/// 2026-12-25, us, one run a shape; `1798166917`, `1798168649`..`1798169111`):
///
/// | keys, stacks | a chain a tile row | one a stack, 384 keys a block | 96 |
/// |---|--:|--:|--:|
/// | 4,800 x 2, x 3 | 102, 170 | 117, 123 | |
/// | 17,280 x 1, x 2, x 3 | 144, 185, 417 | 142, 193, 278 | 190, 205, 244 |
/// | 66,240 x 1, x 3 | 304, 1,374 | 305, 520 | 268, 433 |
/// | 263,040 x 1, x 3 | 890, 5,266 | 607, 1,523 | 524, 1,198 |
///
/// So a chain a stack, but where a chain a row has [`APART_PIECES`] and the keys are few. Its blocks
/// are the longest that leave the next product room ([`with_room`]) where the longest leave it units
/// without one, for there are fewer pieces then;
/// where every unit has several, short ones, whose reads and arithmetic overlap sooner.
/// Where L1 does not hold a stack's items at once, [`shape`]'s chains of one tile row.
///
/// [`SHARED`]: super::share::SHARED
pub fn shape_of_rows(
    [d, dv]: [usize; 2],
    [groups, deep]: [usize; 2],
    rows: usize,
    segments: &[usize],
    kv: Elem,
    units: usize,
) -> Option<(usize, usize, usize)> {
    let (g, lb) = shape([d, dv], groups, rows * deep, segments, kv, units)?;
    let apart = Some((1, g, lb));
    let chains = rows * deep * (groups / g);
    let keys: usize = segments.iter().sum();
    let few = units / chains.max(1) >= APART_PIECES && rows * keys <= APART_KEYS;
    if deep == 1 || few || rows > units {
        return apart;
    }
    let items = groups * deep;
    let holds = |lb: &usize| fits([d, *lb, dv], items, kv);
    let Some(longest) = BLOCKS.into_iter().find(holds) else {
        return apart;
    };
    let blocks: usize = segments.iter().map(|l| l.div_ceil(longest)).sum();
    let lb = match blocks < units / rows.max(1) {
        true => with_room([d, longest, dv], items, kv),
        false => longest.min(SHORT_BLOCK),
    };
    Some((deep, items, lb))
}
