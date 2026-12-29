//! Blocked products: the blocks that fit, the candidates to time, and the plan taken.

use super::block_model::{
    block_stream_model, blocked_paths_model, chunk_plan, BlockStreamShape, BLOCK_FIT_TRIES,
    BLOCK_SIDE_MAX,
};
use super::measured::{BlockChoice, BlockQuestion};
use super::reads::{BlockStream, Reuse};
use crate::matmul::{self, Fidelity, SrcRoute};
use crate::tensor::error::Result;
use crate::tensor::work::blocks;

/// The question of a `[mt, kt, nt]`-tile product whose other paths are `[mc, kc, nc]` chunks
/// on `units` units, in the current arena.
pub(super) fn block_question(
    [mt, kt, nt]: [usize; 3],
    [mc, kc, nc]: [usize; 3],
    transposed: [bool; 2],
    units: usize,
    route: SrcRoute,
    fidelity: Fidelity,
) -> BlockQuestion {
    let [bmc, bnc] = blocks([mt, nt], [mc, nc], units);
    BlockQuestion {
        tiles: [mt, kt, nt],
        transposed,
        units,
        route,
        fidelity,
        other_bits: blocked_paths_model([mt, kt, nt], [bmc, kc, bnc], units).to_bits(),
    }
}

/// Whether `q`'s product can run as `block` here: inside the product, its chunks a job even, its
/// layout and programs fitting the current arena ([`measured_fits`]). A sweep's filter.
pub fn block_stream_fits(q: &BlockQuestion, block: [usize; 3]) -> bool {
    let ([mt, kt, nt], [mb, kq, nb]) = (q.tiles, block);
    (1..=mt).contains(&mb)
        && (1..=nt).contains(&nb)
        && (1..=kt).contains(&kq)
        && mb.max(nb) <= 63
        && kt.div_ceil(kq) % 2 == 0
        && measured_fits(q, block)
}

/// Whether `q`'s product fits `block` in the current arena, its layout and programs as
/// [`block_stream_plan`] checks them.
pub(super) fn measured_fits(q: &BlockQuestion, block: [usize; 3]) -> bool {
    let arena = crate::l1::arena();
    matmul::block_stream_bytes(block, q.route.slots()) + 256 <= arena.len()
        && crate::l1::unnoted(|| {
            matmul::block_stream_layout(block, q.route.slots())
                .is_ok_and(|layout| block_stream_programs_fit(&layout, q.route, q.fidelity))
        })
}

/// The question [`matmul_dram_prefetching`] asks of `op(A) @ op(B)`, `[m, k, n]`, `transposed`
/// saying which operands are, on `units` units, where it may run as 2-D blocks: `None` for one
/// tile row or one `K` tile.
pub fn product_question(
    [m, k, n]: [usize; 3],
    transposed: [bool; 2],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    pipeline: bool,
) -> Result<Option<BlockQuestion>> {
    let tiles = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    if tiles[0] < 2 || tiles[1] < 2 {
        return Ok(None);
    }
    let (_, _, chunks) = chunk_plan([m, k, n], route, fidelity, units, pipeline, None)?;
    Ok(Some(block_question(
        tiles, chunks, transposed, units, route, fidelity,
    )))
}

/// The blocks [`BlockStream::Measured`] times first, `[mb, kq, nb]` and whether `A` is pulled:
/// re-swept for the subblocked kernel (`docs/guide/matmul.md`;
/// `silicon_probe_block_sweep`, card 0, 2026-10-30, `1793346207`-`1793351145`) over the four F4b
/// shapes with an FP32, BF16 and BFP8 `B` and three model shapes (the MOSS-Image DiT's qkv and
/// down projections at 1,024 tokens, Qwen3.5's gate at 512) with an FP32 and BF16 `B`: the fewest
/// blocks that, with `Auto`'s own, come within 4% of each sweep's best (greedy, every case 96% or
/// more); the list before reached 79-92% at four of the 18. Two kept from it: the packed formats'
/// `[6, 4, 12]` (BFP4 and BFP2 were not re-swept) and a 512-row prefill's `[4, 4, 18]`. The
/// analytical models rank none of these near their top, and the peaks are narrow.
pub const MEASURED_BLOCKS: [([usize; 3], bool); 16] = [
    // Deep `K` chunks at large blocks, beside both FP32 sets (review K1, 2026-11-26): a climb
    // from `[8,3,9]` cannot reach them (`[8,5,9]` and deeper do not fit). `[2048,8192]@[8192,2048]`
    // LoFi takes `[8,8,6]`, -9-11%; the 1.7B's 1,024-row `gate|up` too (performance-log.md).
    ([8, 8, 6], true),
    ([6, 8, 8], true),
    ([7, 8, 7], true),
    ([8, 8, 5], true),
    ([8, 4, 6], true),
    ([8, 2, 9], true),
    ([7, 4, 4], true),
    ([4, 8, 5], true),
    ([4, 4, 10], true),
    ([4, 4, 8], true),
    ([7, 4, 9], true),
    ([5, 8, 8], true),
    ([5, 3, 16], true),
    ([8, 1, 10], true),
    ([6, 4, 12], true),
    // A 512-row prefill's: few block rows over many units.
    ([4, 4, 18], false),
];

/// Products of at most this many tile rows also time [`SHORT_MEASURED_BLOCKS`]: a short prefill
/// chunk's (64-256 rows).
pub const SHORT_ROWS: usize = 8;

/// The blocks [`BlockStream::Measured`] times first for a product of at most [`SHORT_ROWS`] tile
/// rows, after [`MEASURED_BLOCKS`] (H14, `docs/learnings/dataflow-compiler.md` §13): swept with a
/// BF16 `B` (`silicon_probe_block_sweep`, card 1, 2026-10-31, `1793473918`, `1793474596`,
/// `1793475537`, `1793475578`, `1793475681`) over the SmolLM2-1.7B's four products at 64, 128 and
/// 256 rows and Qwen3.5-4B's `gate|up` and `down` at 64 and 128: the fewest blocks that, with
/// `Auto`'s own, come within 4% of each sweep's best (greedy; every case within 1.4%). Every block
/// of [`MEASURED_BLOCKS`] is four rows or more, so at 64 rows none fitted and only
/// `Auto`'s block and a climb from it were timed: the climb stops at `K` chunks of 4-5 where these
/// stream 8-16, and a 1.7B layer's four 64-row products ran 835 us against these blocks' 691.
/// Re-swept at the performance contract (BF16 `A`, BFP8 `B`, HiFi2; every block a climb can reach,
/// `silicon_probe_performance_contract::prefill_map`, card 0, 2026-11-17, `1794928260`-`1794938195`):
/// the 1.7B's eight products at 128 and 256 rows chose within 2% of their sweep's best but the
/// 256-row `gate|up`, `[8,4,8]` at 276 us against `[4,8,9]` pulled at 252.6; `[4,4,9]` pulled is
/// listed, and a climb from it stops at `K` chunks of 5 and 6, which gain nothing.
pub const SHORT_MEASURED_BLOCKS: [([usize; 3], bool); 12] = [
    ([2, 8, 9], false),
    ([2, 16, 3], false),
    ([1, 16, 2], false),
    ([2, 8, 4], false),
    ([2, 8, 3], false),
    ([2, 8, 2], false),
    ([2, 16, 5], false),
    ([2, 16, 2], false),
    ([4, 8, 4], false),
    ([4, 4, 10], false),
    ([4, 4, 9], true),
    ([4, 8, 9], true),
];

/// The sides and `K` chunks a measured climb steps between ([`block_stream_neighbours`]).
const MEASURE_SIDES: [usize; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 24];
const MEASURE_KQS: [usize; 9] = [1, 2, 3, 4, 5, 6, 8, 12, 16];

/// `c` with `A` pulled as `pull` says, or not.
pub(in crate::tensor) fn choice(
    block: [usize; 3],
    pulled: bool,
    pull: Option<Reuse>,
) -> Option<BlockChoice> {
    match (pulled, pull) {
        (false, _) => Some(BlockChoice {
            block,
            reuse: Reuse::Off,
        }),
        (true, Some(reuse)) => Some(BlockChoice { block, reuse }),
        (true, None) => None,
    }
}

/// What [`BlockStream::Measured`] times first for `q`: [`BlockStream::Auto`]'s block, unpulled
/// and pulled, then [`MEASURED_BLOCKS`] (and [`SHORT_MEASURED_BLOCKS`] for a short chunk's),
/// each `kq` the longest at most its own whose chunks a job are even here, those that fit ([`block_stream_fits`]). A pulled one runs with `pull`
/// (`None`: the session shares nothing, and none is pulled). Empty where `Auto` blocks nothing:
/// the other paths run, measured or not.
pub fn block_stream_candidates(q: &BlockQuestion, pull: Option<Reuse>) -> Vec<BlockChoice> {
    let Some((first, _)) = block_stream_plan(
        BlockStream::Auto,
        q.tiles,
        q.units,
        q.other_us(),
        q.route,
        q.fidelity,
    ) else {
        return Vec::new();
    };
    let kt = q.tiles[1];
    let short: &[([usize; 3], bool)] = if q.tiles[0] <= SHORT_ROWS {
        &SHORT_MEASURED_BLOCKS
    } else {
        &[]
    };
    let listed = MEASURED_BLOCKS
        .iter()
        .chain(short)
        .filter_map(|&([mb, kq, nb], pulled)| {
            even_chunks(kt, kq)
                .filter(|&k| k <= kq)
                .map(|k| ([mb, k, nb], pulled))
        });
    let mut out: Vec<BlockChoice> = Vec::new();
    for (block, pulled) in [(first.tiles, false), (first.tiles, true)]
        .into_iter()
        .chain(listed)
    {
        if let Some(c) = choice(block, pulled, pull) {
            if !out.contains(&c) && block_stream_fits(q, block) {
                out.push(c);
            }
        }
    }
    out
}

/// The blocks one step from `c` that fit `q`: the next side or chunk below and above each of
/// `mb`, `kq` and `nb` ([`MEASURE_SIDES`], [`MEASURE_KQS`]), and `c` with `A` pulled or not.
pub fn block_stream_neighbours(
    q: &BlockQuestion,
    c: BlockChoice,
    pull: Option<Reuse>,
) -> Vec<BlockChoice> {
    let steps = |v: usize, grid: &[usize]| {
        [
            grid.iter().rev().find(|&&g| g < v).copied(),
            grid.iter().find(|&&g| g > v).copied(),
        ]
    };
    let [mb, kq, nb] = c.block;
    let pulled = c.reuse != Reuse::Off;
    let mut blocks: Vec<([usize; 3], bool)> = vec![(c.block, !pulled)];
    for m in steps(mb, &MEASURE_SIDES).into_iter().flatten() {
        blocks.push(([m, kq, nb], pulled));
    }
    for k in steps(kq, &MEASURE_KQS).into_iter().flatten() {
        blocks.push(([mb, k, nb], pulled));
    }
    for n in steps(nb, &MEASURE_SIDES).into_iter().flatten() {
        blocks.push(([mb, kq, n], pulled));
    }
    blocks
        .into_iter()
        .filter_map(|(block, pulled)| choice(block, pulled, pull))
        .filter(|n| block_stream_fits(q, n.block))
        .collect()
}

/// Every block of `[mt, kt, nt]` tiles on `units` units that fits the arena with `route`'s
/// slots, by [`block_stream_model`]'s time, then its bytes; sides up to [`BLOCK_SIDE_MAX`].
pub(super) fn model_shapes(
    [mt, kt, nt]: [usize; 3],
    units: usize,
    route: SrcRoute,
) -> Vec<BlockStreamShape> {
    let arena = crate::l1::arena();
    let fits_arena = |tiles: [usize; 3]| {
        // Two semaphores pairs' worth of slack past the slots.
        matmul::block_stream_bytes(tiles, route.slots()) + 256 <= arena.len()
    };
    let mut kqs: Vec<usize> = (1..=kt).filter(|&kq| kt.div_ceil(kq) % 2 == 0).collect();
    // Of the `kq`s with the same chunks a job, the shortest: the same work and reloads
    // in fewer slots.
    kqs.dedup_by_key(|kq| kt.div_ceil(*kq));
    let mut all = Vec::new();
    for mb in 1..=mt.min(BLOCK_SIDE_MAX) {
        for nb in 1..=nt.min(BLOCK_SIDE_MAX) {
            for &kq in &kqs {
                if fits_arena([mb, kq, nb]) {
                    all.extend(block_stream_model([mt, kt, nt], [mb, kq, nb], units));
                }
            }
        }
    }
    all.sort_by(|a, b| a.us.total_cmp(&b.us).then(a.bytes.total_cmp(&b.bytes)));
    all
}

/// The largest `kq <= limit` whose chunks a job are even, or the smallest above it.
fn even_chunks(kt: usize, limit: usize) -> Option<usize> {
    let even = |kq: usize| kt.div_ceil(kq) % 2 == 0;
    (1..=limit.min(kt))
        .rev()
        .find(|&kq| even(kq))
        .or_else(|| (limit + 1..=kt).find(|&kq| even(kq)))
}

/// Whether a block's first and continuing chunks' programs, as they run
/// ([`matmul::block_stream_programs`]), fit a role's program slot and half the program cache, as
/// [`k_block_size`] asks of a K block's.
fn block_stream_programs_fit(
    layout: &matmul::BlockStreamLayout,
    route: SrcRoute,
    fidelity: Fidelity,
) -> bool {
    let dst = matmul::dst_row_plan(layout.tiles[2]);
    // Either `B` order (`BlockStreamLayout::b_by_column`): by column adds a word a subblock.
    let orders = [false, true].map(|b_by_column| matmul::BlockStreamLayout {
        b_by_column,
        ..layout.clone()
    });
    (0..2).all(|c| {
        orders.iter().all(|layout| {
            let (roles, loops, _) = matmul::block_stream_programs(
                layout,
                c,
                layout.tiles,
                route,
                fidelity,
                false,
                matmul::LiveRows::All,
                dst.as_ref(),
                crate::matmul::Out::Fp32,
            );
            roles.iter().zip(loops.iter()).all(|(p, l)| {
                let code = crate::code::Code {
                    ins: p.clone(),
                    loops: l.clone(),
                };
                code.stored().is_ok_and(|(words, _)| {
                    words.len() <= tt_isa::mailbox::PROGRAM_MAX as usize
                        && crate::program_cache::admitted(words.len())
                })
            })
        })
    })
}

/// The shape and layout a `[mt, kt, nt]`-tile product runs in under `mode` ([`BlockStream`]) on
/// `units` units, in the current arena; `None` where it runs another way: [`BlockStream::Off`], a
/// product of one tile row or one `K` tile, no shape that fits, or under [`BlockStream::Auto`] none
/// whose modelled time beats `other_us` (the other paths', [`blocked_paths_model`]) by a tenth.
/// Planned once a process for each question.
pub(crate) fn block_stream_plan(
    mode: BlockStream,
    [mt, kt, nt]: [usize; 3],
    units: usize,
    other_us: f64,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Option<(BlockStreamShape, matmul::BlockStreamLayout)> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    // What is measured is chosen before ([`measured_choice`]); before it is, `Auto`'s.
    let mode = match mode {
        BlockStream::Measured => BlockStream::Auto,
        m => m,
    };
    // One tile row (a batch's decode, W3) only as a gate or a sweep asks (`Fixed`): `Auto`'s model
    // was fitted to products of several (`docs/guide/matmul.md`).
    let one_row = mt == 1 && matches!(mode, BlockStream::Fixed(_));
    if mode == BlockStream::Off || (mt < 2 && !one_row) || kt < 2 {
        return None;
    }
    type Key = (BlockStream, [usize; 3], usize, u64, SrcRoute, Fidelity, u64);
    type Value = Option<(BlockStreamShape, matmul::BlockStreamLayout)>;
    static CACHE: OnceLock<Mutex<HashMap<Key, Value>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let arena = crate::l1::arena();
    let key = (
        mode,
        [mt, kt, nt],
        units,
        other_us.to_bits(),
        route,
        fidelity,
        arena.end,
    );
    if let Some(v) = cache.lock().unwrap().get(&key) {
        return v.clone();
    }
    let fits_arena = |tiles: [usize; 3]| {
        // Two semaphores pairs' worth of slack past the slots.
        matmul::block_stream_bytes(tiles, route.slots()) + 256 <= arena.len()
    };
    let mut candidates: Vec<BlockStreamShape> = match mode {
        BlockStream::Off | BlockStream::Measured => Vec::new(),
        BlockStream::Fixed([mb, kq, nb]) => {
            // The program cache's variant holds six bits a side (`tile_op::matmul::Schedule::BlockStream`).
            let (mb, nb) = (mb.min(mt).min(63), nb.min(nt).min(63));
            even_chunks(kt, kq)
                .and_then(|kq| block_stream_model([mt, kt, nt], [mb, kq, nb], units))
                .into_iter()
                .collect()
        }
        BlockStream::Auto => model_shapes([mt, kt, nt], units, route),
    };
    candidates.sort_by(|a, b| a.us.total_cmp(&b.us).then(a.bytes.total_cmp(&b.bytes)));
    // The candidates' layouts are measurements: the chosen one is noted where it is placed
    // (`tile_op::allocate`).
    let value = crate::l1::unnoted(|| {
        candidates
            .into_iter()
            .filter(|s| mode != BlockStream::Auto || s.us < 0.9 * other_us)
            .filter(|s| fits_arena(s.tiles))
            .take(BLOCK_FIT_TRIES)
            .find_map(|s| {
                matmul::block_stream_layout(s.tiles, route.slots())
                    .ok()
                    .filter(|layout| block_stream_programs_fit(layout, route, fidelity))
                    .map(|layout| (s, layout))
            })
    });
    if let (BlockStream::Fixed(asked), None) = (mode, &value) {
        // Once a question (the cache keeps the answer): a sweep must not time the other paths
        // as if they were the blocked one.
        eprintln!(
            "TT_MATMUL_BLOCK={asked:?}: no such blocked product of {mt} x {kt} x {nt} tiles \
             fits (L1 or a role's program); it runs the other paths"
        );
    }
    cache.lock().unwrap().insert(key, value.clone());
    value
}

/// The shape [`block_stream_plan`] chooses, without its layout: what a gate or a benchmark reports.
pub fn block_stream_choice(
    mode: BlockStream,
    tiles: [usize; 3],
    units: usize,
    other_us: f64,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Option<BlockStreamShape> {
    crate::l1::unnoted(|| block_stream_plan(mode, tiles, units, other_us, route, fidelity))
        .map(|(s, _)| s)
}
