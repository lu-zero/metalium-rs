//! The modelled time of a product's blocks, and the plan it was given ([`ProductPlan`]).

use super::block_stream::model_shapes;
use super::k_blocks::k_block_size;
use super::measured::BlockSource;
use crate::matmul::{self, Fidelity, SrcRoute, Staging};
use crate::tensor::error::{Result, TensorError};
use crate::tensor::work::pipelining_pays;

/// What [`block_stream_plan`]'s model takes a unit to spend on a K-tile pair, on an output tile's
/// reload and pack a chunk, and on a chunk's batch (its launch, credits and retire), in us; and
/// GDDR's read rates, a card's and one unit's, in bytes a us. From card 0's sweeps
/// (`docs/guide/matmul.md`; a `kq` sweep of a `4 x 6` block of `down`,
/// `1792857249`-`1792857286`, ~3-5 us a chunk of 24 outputs; blocks of 24-64 outputs, 0.4-0.6 us a
/// pair at HiFi4). The card's rate is what a product reading under its compute reached: shapes
/// that asked ~400 GB/s ran slower than their compute, none of the fast ones read more than ~315.
/// The pair re-fitted for the tiles order (`matmul::PairOrder::Tiles`, P4, card 1): its kernel alone,
/// gathers left out, runs a pair in ~0.14-0.23 us at HiFi4 (`silicon_probe_pair_cost::without_gathers`,
/// `1793037314`); at 0.4 the model kept blocks that read more than they need (`down` at 1,024 rows:
/// `[4, 4, 6]` 18.5 TFLOPS with a BF16 `B`, the re-fitted model's `[6, 4, 6]` 22.2, `1793039350`-`1793039358`).
const BLOCK_PAIR_US: f64 = 0.2;
const BLOCK_OUTPUT_US: f64 = 0.15;
const BLOCK_BATCH_US: f64 = 2.0;
const CARD_READ_BYTES_PER_US: f64 = 320_000.0;
const UNIT_READ_BYTES_PER_US: f64 = 7_000.0;
const TILE_BYTES: f64 = 4096.0;

/// The longest side of a block [`block_stream_plan`] considers: the kernel's programs are
/// unrolled an output tile (P1b loops them).
pub const BLOCK_SIDE_MAX: usize = 16;

/// The programs [`block_stream_plan`] builds to check a candidate's fit, at most, before it gives
/// up on a product.
pub(super) const BLOCK_FIT_TRIES: usize = 8;

/// A K-streamed blocked product's shape ([`BlockStream`]): `[mb, kq, nb]`, its chunks a job, and
/// what [`block_stream_plan`]'s model makes of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockStreamShape {
    pub tiles: [usize; 3],
    pub chunks: usize,
    /// Modelled time, us.
    pub us: f64,
    /// GDDR bytes read.
    pub bytes: f64,
}

/// How a captured op's product was cut into work, by what it was chosen, and what the model gave it
/// and its nearest rivals: so that a profile can set the modelled time beside the measured one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductPlan {
    /// `[M, K, N]` in tiles, of each of `items` products, on `units` units each.
    pub tiles: [usize; 3],
    pub items: usize,
    pub units: usize,
    /// `block stream` (blocks with `K` streamed in chunks, partial results kept in L1), `K blocks`
    /// (one output tile a job, partial results through GDDR) or `whole K`.
    pub form: &'static str,
    /// `[M, K, N]` tiles a piece of work takes; the pieces a job is, one after another; the jobs.
    pub block: [usize; 3],
    pub chunks: usize,
    pub jobs: usize,
    pub by: BlockSource,
    /// Its modelled time in nanoseconds; `None` where no model was asked.
    pub model_ns: Option<u64>,
    /// Of the block streams the model was given: how many it puts at the same time as the one that
    /// runs (itself included), the one among them of the fewest chunks, and the best after it.
    pub tied: usize,
    pub fewest: Option<Rival>,
    pub next: Option<Rival>,
}

/// A block that could have run ([`ProductPlan`]): its tiles, its chunks a job, its modelled time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rival {
    pub block: [usize; 3],
    pub chunks: usize,
    pub model_ns: u64,
}

impl ProductPlan {
    /// Times its units go round: more products than units take turns.
    pub fn rounds(&self, units: usize) -> usize {
        (self.items * self.units).div_ceil(units.max(1)).max(1)
    }

    /// The jobs a unit runs, at most.
    pub fn jobs_a_unit(&self, units: usize) -> usize {
        self.jobs.div_ceil(self.units.max(1)) * self.rounds(units)
    }
}

/// Whether products built are to say how they were planned ([`ProductPlan`]): while a capture counts
/// its ops, in the profile mode or for a plan.
static COUNT_PRODUCTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn count_products(on: bool) {
    COUNT_PRODUCTS.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn ns(us: f64) -> u64 {
    (us * 1e3).round() as u64
}

/// The form and block of a product of `tiles` that runs `[mc, kc, nc]` without streaming `K`
/// ([`blocked_paths_model`]'s two).
pub(super) fn other_form(tiles: [usize; 3], block: [usize; 3]) -> (&'static str, [usize; 3]) {
    match block[1] < tiles[1] {
        true => ("K blocks", [1, block[1], 1]),
        false => ("whole K", block),
    }
}

/// The [`ProductPlan`] of a product about to be built; none where nothing counts. `model_us`: the
/// modelled time of what runs, where the model was asked.
pub(super) fn planned_product(
    tiles: [usize; 3],
    [items, units]: [usize; 2],
    (form, block): (&'static str, [usize; 3]),
    by: BlockSource,
    model_us: Option<f64>,
    route: SrcRoute,
) -> Vec<ProductPlan> {
    if !COUNT_PRODUCTS.load(std::sync::atomic::Ordering::Relaxed) {
        return Vec::new();
    }
    let rivals = match model_us {
        Some(_) if tiles[0] > 1 && tiles[1] > 1 => {
            crate::l1::unnoted(|| model_shapes(tiles, units, route))
        }
        _ => Vec::new(),
    };
    let rival = |s: &BlockStreamShape| Rival {
        block: s.tiles,
        chunks: s.chunks,
        model_ns: ns(s.us),
    };
    let streams = form == "block stream";
    let same = |s: &&BlockStreamShape| streams && Some(ns(s.us)) == model_us.map(ns);
    vec![ProductPlan {
        tiles,
        items,
        units,
        form,
        block,
        chunks: tiles[1].div_ceil(block[1].max(1)),
        jobs: tiles[0].div_ceil(block[0].max(1)) * tiles[2].div_ceil(block[2].max(1)),
        by,
        model_ns: model_us.map(ns),
        tied: rivals.iter().filter(same).count(),
        fewest: rivals
            .iter()
            .filter(same)
            .min_by_key(|s| s.chunks)
            .map(rival),
        next: rivals
            .iter()
            .find(|s| !streams || s.tiles != block)
            .map(rival),
    }]
}

/// [`BlockStreamShape`] of `[mt, kt, nt]` tiles in `[mb, kq, nb]` blocks over `units` units: `None`
/// where the chunks a job are odd (a unit's chunks must alternate halves from job to job) or the
/// block is wider than the product.
pub fn block_stream_model(
    [mt, kt, nt]: [usize; 3],
    [mb, kq, nb]: [usize; 3],
    units: usize,
) -> Option<BlockStreamShape> {
    if mb == 0 || kq == 0 || nb == 0 || mb > mt || nb > nt || kq > kt {
        return None;
    }
    let chunks = kt.div_ceil(kq);
    if chunks % 2 != 0 {
        return None;
    }
    let (row_blocks, col_blocks) = (mt.div_ceil(mb), nt.div_ceil(nb));
    let jobs = row_blocks * col_blocks;
    let rounds = jobs.div_ceil(units.max(1)) as f64;
    // Every block reads its rows' `A` and its columns' `B` once, over the whole of `K`.
    let bytes = (col_blocks * mt + row_blocks * nt) as f64 * kt as f64 * TILE_BYTES;
    let compute = chunks as f64 * BLOCK_BATCH_US
        + (mb * nb) as f64 * (kt as f64 * BLOCK_PAIR_US + chunks as f64 * BLOCK_OUTPUT_US);
    let read = (mb + nb) as f64 * kt as f64 * TILE_BYTES / UNIT_READ_BYTES_PER_US;
    // A chunk's reads run under the chunk before's compute.
    let us = (bytes / CARD_READ_BYTES_PER_US).max(rounds * compute.max(read));
    Some(BlockStreamShape {
        tiles: [mb, kq, nb],
        chunks,
        us,
        bytes,
    })
}

/// The same model of the product's other paths: `[mc, kc, nc]` as `matmul_dram_prefetching`
/// runs it (after [`blocks`]), `K` whole (its reads and compute one after another under
/// [`Staging::Slots`]) or in K blocks of one output tile, the partial through GDDR.
pub fn blocked_paths_model(
    [mt, kt, nt]: [usize; 3],
    [mc, kc, nc]: [usize; 3],
    units: usize,
) -> f64 {
    let units = units.max(1);
    if kc >= kt {
        let (row_blocks, col_blocks) = (mt.div_ceil(mc), nt.div_ceil(nc));
        let rounds = (row_blocks * col_blocks).div_ceil(units) as f64;
        let bytes = (col_blocks * mt + row_blocks * nt) as f64 * kt as f64 * TILE_BYTES;
        let job = BLOCK_BATCH_US
            + (mc * nc) as f64 * (kt as f64 * BLOCK_PAIR_US + BLOCK_OUTPUT_US)
            + (mc + nc) as f64 * kt as f64 * TILE_BYTES / UNIT_READ_BYTES_PER_US;
        (bytes / CARD_READ_BYTES_PER_US).max(rounds * job)
    } else {
        let blocks = kt.div_ceil(kc) as f64;
        let rounds = (mt * nt).div_ceil(units) as f64;
        let tiles = 2.0 * kt as f64 + 2.0 * (blocks - 1.0);
        let bytes = (mt * nt) as f64 * tiles * TILE_BYTES;
        let job = blocks * (BLOCK_BATCH_US + BLOCK_OUTPUT_US)
            + kt as f64 * BLOCK_PAIR_US
            + tiles * TILE_BYTES / UNIT_READ_BYTES_PER_US;
        (bytes / CARD_READ_BYTES_PER_US).max(rounds * job)
    }
}

/// A GDDR product's chunk plan before a packed `A`'s `K` blocks, as
/// [`matmul_dram_prefetching`] makes it: its staging, the arena's floor for it
/// ([`matmul::plan_floor`]) and its `[mc, kc, nc]` tiles.
pub(super) fn chunk_plan(
    [m, k, n]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    pipeline: bool,
    max_k_tiles: Option<std::num::NonZeroUsize>,
) -> Result<(Staging, u64, [usize; 3])> {
    let kt = k.div_ceil(32);
    // Pipelined (checklist 9.15): each block in half the arena, consecutive
    // blocks of a unit alternating halves, so the session can move the next
    // block in and the last one out while one computes -- if `K` still fits
    // whole in half the arena.
    let staging = if pipeline && pipelining_pays([m, k, n], route, fidelity, units) {
        Staging::SlotsHalf
    } else {
        Staging::Slots
    };
    let (shape, floor) = matmul::plan_floor([m, k, n], route, fidelity, staging);
    let shape = shape
        .ok_or_else(|| TensorError::Shape(format!("[{m}, {k}] @ [{k}, {n}] fits no chunk")))?;
    let [mc, kc, nc] = shape.tiles;
    let kc = max_k_tiles.map_or(kc, |limit| kc.min(limit.get()));
    let kc = if kc < kt {
        k_block_size(kc, route, fidelity)?
    } else {
        kc
    };
    Ok((staging, floor, [mc, kc, nc]))
}
