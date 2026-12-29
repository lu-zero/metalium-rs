//! Sums of element-wise products over rows or columns.

use std::sync::Arc;

use tt_isa::dm::{record, TILE_SLOT};

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::work::{runs, Step, Work};
use super::{DramTensor, Elem};

/// Reads of the tiles whose GDDR slots are `slots` into L1 slots from `at` on, in as few reads as
/// their placement allows: the tiles grouped by channel, each run of consecutive slots on one
/// channel one span, read as plain `READ`s of up to `MAX_REQUEST_BYTES` (a unit's read rate is set
/// by its entries, not their bytes: `docs/learnings/performance-log.md`, 2026-11-30), landing in
/// consecutive L1 slots. Returns the entries and each tile's L1 slot. An interleaved column of
/// tiles is a few spans (a matrix of 4 tile columns over 8 channels: its even rows on one channel,
/// its odd on another, each run consecutive); a placement without runs is a read a tile.
fn span_reads(slots: &[tt_isa::dram::DramRange], at: u64) -> Result<(Vec<[u32; 8]>, Vec<u64>)> {
    let max = tt_isa::noc::niu::MAX_REQUEST_BYTES as u64;
    let mut order: Vec<usize> = (0..slots.len()).collect();
    order.sort_by_key(|&k| (slots[k].channel().index(), slots[k].offset()));
    let mut addr = vec![0u64; slots.len()];
    let mut entries = Vec::new();
    let (mut next, mut i) = (at, 0);
    while i < order.len() {
        let first = slots[order[i]];
        if first.len() != TILE_SLOT || first.offset() % tt_isa::dram::ALIGN != next % 64 {
            return Err(TensorError::Shape(format!(
                "a span read of {} bytes at {:#x} into {next:#x}",
                first.len(),
                first.offset()
            )));
        }
        let mut j = i + 1;
        while j < order.len() {
            let (p, q) = (slots[order[j - 1]], slots[order[j]]);
            if q.channel() != p.channel() || q.offset() != p.offset() + TILE_SLOT {
                break;
            }
            j += 1;
        }
        for (n, &k) in order[i..j].iter().enumerate() {
            addr[k] = next + n as u64 * TILE_SLOT;
        }
        let bytes = (j - i) as u64 * TILE_SLOT;
        let mut done = 0;
        while done < bytes {
            let len = (bytes - done).min(max);
            entries.push([
                tt_isa::dm::op::READ,
                first.channel().index() as u32,
                (entries.len() % tt_isa::dram::PORTS as usize) as u32,
                (first.offset() + done) as u32,
                (next + done) as u32,
                len as u32,
                0,
                0,
            ]);
            done += len;
        }
        next += bytes;
        i = j;
    }
    Ok((entries, addr))
}

/// The column sums of `w`'s products with the column `x` broadcast across it, `[1, w.cols]`:
/// bit for bit `MUL` with `x` broadcast by column ([`crate::sfpu::ops::Broadcast::Col`]) then
/// [`sum_rows`] in `burn-flex`'s order, without the product in GDDR. One job a run of output
/// tile columns; each column's tile rows in chunks ([`products_chunks`]), a chunk's matrix and
/// column tiles read into one half of L1 while the last chunk's kernel works on the other
/// ([`crate::sfpu::reduce::roles_products`]), the running sums carried between them in L1.
/// Refused unless [`sum_products_fits`] (the caller composes the two ops). A router's scores
/// (`docs/guide/mixture-of-experts.md`).
pub fn sum_products_rows(
    alloc: &mut DramAlloc,
    w: &DramTensor,
    x: &DramTensor,
    units: usize,
) -> Result<Work> {
    if x.cols != 1 {
        return Err(TensorError::Shape(format!(
            "a sum of products of [{}, {}] by a column [{}, {}]",
            w.rows, w.cols, x.rows, x.cols
        )));
    }
    sum_products_columns(alloc, w, x, units)
}

/// [`sum_products_rows`] for each column of `x` (`[w.rows, n]`): column `j`'s sums (its products
/// with `w`, bit for bit as [`sum_products_rows`] sums column 0's) are row `32 j` of the result,
/// `[32 n, w.cols]` (`[1, w.cols]` for one column), each other row zero. One job a run of
/// (column, output tile column) pairs, each the one-column jobs' steps with column `j` broadcast
/// ([`crate::sfpu::reduce::accumulate_products_of_column`]): a router's `t` rows of logits as one
/// op, `x` its hidden rows transposed (`docs/guide/mixture-of-experts.md`). Refused as
/// [`sum_products_rows`] is.
pub fn sum_products_columns(
    alloc: &mut DramAlloc,
    w: &DramTensor,
    x: &DramTensor,
    units: usize,
) -> Result<Work> {
    use crate::sfpu::reduce::{
        accumulate_products_of_column, finish, products_prior, products_requirements,
        roles_products, Axis, ProductsLayout, ReduceOp,
    };
    w.expect("a sum of products' matrix", Elem::F32)?;
    x.expect("a sum of products' columns", Elem::F32)?;
    if x.rows != w.rows || x.cols == 0 {
        return Err(TensorError::Shape(format!(
            "a sum of products of [{}, {}] by columns [{}, {}]",
            w.rows, w.cols, x.rows, x.cols
        )));
    }
    let n = x.cols;
    if !sum_products_fits(w.rows, w.cols) {
        return Err(TensorError::Shape(format!(
            "a sum of products of [{}, {}]: a chunk of its column does not fit",
            w.rows, w.cols
        )));
    }
    if n > 1 {
        if let Some(work) = sum_products_lanes(alloc, w, x, units)? {
            return Ok(work);
        }
    }
    let [rt, ct] = w.grid();
    let valid = match (w.rows % 32) as u32 {
        0 => 32,
        v => v,
    };
    let chunks = products_chunks(rt);
    let kq = chunks.iter().map(|c| c.len()).max().unwrap_or(rt);
    let req = Arc::new(products_requirements(kq));
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let l1 = crate::l1::Placed::new(req, plan, 0);
    let layout = ProductsLayout::placed(kq, &l1);
    let fin = finish(ReduceOp::Sum, Axis::Rows);
    let out = DramTensor::alloc(alloc, if n == 1 { 1 } else { 32 * n }, w.cols)?;
    let ro = out.tensor_ref();
    // The roles of chunk `k` of a column in half `h`, `x`'s column `j` broadcast, its tiles where
    // `at` says.
    let roles = |k: usize, h: usize, j: usize, at: &[[u64; 2]]| {
        let tiles = chunks[k].clone();
        let last = k + 1 == chunks.len();
        let mut inputs = Vec::new();
        if k > 0 {
            inputs.push(products_prior());
        }
        for n in tiles.clone() {
            let v = if n + 1 == rt { valid } else { 32 };
            inputs.push(accumulate_products_of_column(
                n == 0,
                n + 1 == rt,
                v,
                (j % 32) as u32,
            ));
        }
        let pack_at = if last {
            layout.out_at
        } else {
            layout.prior_at[h ^ 1]
        };
        let no_finish: [tt_isa::isa::Instruction; 0] = [];
        roles_products(
            &layout,
            h,
            (k > 0).then_some(layout.prior_at[h]),
            at,
            pack_at,
            &inputs,
            if last { &fin } else { &no_finish },
        )
    };
    let mut jobs = Vec::new();
    for run in runs(n * ct, units, ct) {
        let mut steps = Vec::new();
        let mut h = 0;
        for pair in run {
            // Column `j` of `x`, output tile column `col`.
            let (j, col) = (pair / ct, pair % ct);
            for (k, tiles) in chunks.iter().enumerate() {
                if pair > 0 || k > 0 {
                    h ^= 1;
                }
                // The chunk's matrix and column tiles, each in as few reads as their channels
                // allow ([`span_reads`]); the unpacker takes each where it landed.
                let w_slots: Vec<_> = tiles.clone().map(|r| w.tile(r, col)).collect();
                let x_slots: Vec<_> = tiles.clone().map(|r| x.tile(r, j / 32)).collect();
                let (mut gather, w_at) = span_reads(&w_slots, layout.w_at[h])?;
                let (x_reads, x_at) = span_reads(&x_slots, layout.x_at[h])?;
                gather.extend(x_reads);
                let at: Vec<[u64; 2]> = w_at.into_iter().zip(x_at).map(|(w, x)| [w, x]).collect();
                let (code, loops) = roles(k, h, j, &at);
                let scatter = if k + 1 == chunks.len() {
                    vec![
                        [
                            record::WRITE_RUN,
                            (j * ct + col) as u32,
                            1,
                            layout.out_at as u32,
                            0,
                            0,
                            0,
                            0,
                        ],
                        ro.encode()[0],
                        ro.encode()[1],
                    ]
                } else {
                    Vec::new()
                };
                steps.extend([
                    Step::List {
                        what: "products gather",
                        entries: gather,
                    },
                    Step::Kernel {
                        roles: Arc::new(code),
                        init: layout.init.clone(),
                        mop: Box::new([None; 3]),
                        loops: Arc::new(loops),
                        half: Some(h as u8),
                    },
                    Step::List {
                        what: "products scatter",
                        entries: scatter,
                    },
                ]);
            }
        }
        jobs.push(steps);
    }
    let name = if n == 1 {
        "sum_products_rows"
    } else {
        "sum_products_columns"
    };
    let desc = crate::graph::OpDesc::new(name, [w, x], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Columns of `x` one job of [`sum_products_lanes`] carries at most: a half of an `x` tile's 32, so
/// a unit's math roles (one a column and chunk kind, ~2.5 KB each) fit its program cache.
pub const PRODUCTS_LANES: usize = 16;

/// [`sum_products_columns`] at many columns, the same result bit for bit: each job a run of up to
/// [`PRODUCTS_LANES`] columns of one `x` tile column against one output tile column, chunk by
/// chunk, each chunk's matrix and column tiles read once for all of the job's columns (not once a
/// column: 2.18 GB at Qwen4's 512-row router) and each column's
/// running sum carried in its own L1 slot. Each column's kernels are the one-column jobs' (the
/// same inputs in the same order), so only the order of the work changes. The tiles land in their
/// rows' order, so a kernel's program depends on its chunk and column alone. `None` where the
/// slots do not fit (the caller takes the one-column jobs).
fn sum_products_lanes(
    alloc: &mut DramAlloc,
    w: &DramTensor,
    x: &DramTensor,
    units: usize,
) -> Result<Option<Work>> {
    use crate::sfpu::reduce::{
        finish, lane_runs, products_lanes_requirements, roles_products_lanes, Axis, ProductsLayout,
        ReduceOp,
    };
    let n = x.cols;
    let [rt, ct] = w.grid();
    let valid = match (w.rows % 32) as u32 {
        0 => 32,
        v => v,
    };
    let chunks = products_chunks(rt);
    let kq = chunks.iter().map(|c| c.len()).max().unwrap_or(rt);
    let groups = n.div_ceil(32);
    // Columns a job: the most (up to `PRODUCTS_LANES`, dividing 32) that still give every unit a job.
    let mut lanes = PRODUCTS_LANES;
    while lanes > 1 && ct * groups * (32 / lanes) < units {
        lanes /= 2;
    }
    // Two sets of `lanes` slots, a queue's jobs alternating: a job's first kernels pack where the
    // queue's last job but one scattered from, which the output credits (two batches) have released.
    let req = Arc::new(products_lanes_requirements(kq, 2 * lanes));
    let Ok(plan) = req.plan(crate::l1::arena()) else {
        return Ok(None);
    };
    let l1 = crate::l1::Placed::new(req, plan, 0);
    let layout = ProductsLayout::placed(kq, &l1);
    let prior_base = l1.addr("products prior");
    let fin = finish(ReduceOp::Sum, Axis::Rows);
    let no_finish: [tt_isa::isa::Instruction; 0] = [];
    let out = DramTensor::alloc(alloc, 32 * n, w.cols)?;
    let ro = out.tensor_ref();
    let subsets = 32 / lanes;
    // Job `p subsets + s`: subset `s` of the columns of pair `p` (`x` tile column `p / ct`, output
    // tile column `p % ct`). A unit takes every `width`-th job, so with `width` a multiple of
    // `subsets` each unit keeps one subset (one set of math roles).
    let jobs_n = groups * ct * subsets;
    let width = units.clamp(1, jobs_n);
    // Each queue's last half: a chunk's tiles go to the other half from the one the queue's last
    // kernel read, whichever job that was (a queue's jobs run as one stream).
    let mut last_half = vec![1usize; width];
    let mut last_set = vec![1usize; width];
    let mut jobs = Vec::with_capacity(jobs_n);
    for job in 0..jobs_n {
        let (p, s) = (job / subsets, job % subsets);
        let (g, col) = (p / ct, p % ct);
        let cols: Vec<usize> = (32 * g + s * lanes..(32 * g + (s + 1) * lanes).min(n)).collect();
        let mut steps = Vec::new();
        if cols.is_empty() {
            jobs.push(steps);
            continue;
        }
        let q = job % width;
        last_set[q] ^= 1;
        let slots = prior_base + (last_set[q] * lanes) as u64 * TILE_SLOT;
        let tile_cols: Vec<u32> = cols.iter().map(|&j| (j % 32) as u32).collect();
        let (runs, order) = lane_runs(&tile_cols);
        for (k, tiles) in chunks.iter().enumerate() {
            let h = last_half[q] ^ 1;
            last_half[q] = h;
            let last = k + 1 == chunks.len();
            // The chunk's tiles, each in its own read, slot `i` of the half row `tiles.start + i`.
            let mut gather = Vec::with_capacity(2 * tiles.len());
            let mut at = Vec::with_capacity(tiles.len());
            for (i, r) in tiles.clone().enumerate() {
                let (wa, xa) = (
                    layout.w_at[h] + i as u64 * TILE_SLOT,
                    layout.x_at[h] + i as u64 * TILE_SLOT,
                );
                gather.extend(span_reads(&[w.tile(r, col)], wa)?.0);
                gather.extend(span_reads(&[x.tile(r, g)], xa)?.0);
                at.push([wa, xa]);
            }
            // One kernel takes all the job's columns, each from its own slot.
            let (code, loops) = roles_products_lanes(
                &layout,
                h,
                k > 0,
                &at,
                tiles.clone(),
                rt,
                valid,
                &runs,
                slots,
                if last { &fin } else { &no_finish },
            );
            let scatter = if last {
                order
                    .iter()
                    .enumerate()
                    .flat_map(|(i, &c)| {
                        let j = 32 * g + c as usize;
                        [
                            [
                                record::WRITE_RUN,
                                (j * ct + col) as u32,
                                1,
                                (slots + i as u64 * TILE_SLOT) as u32,
                                0,
                                0,
                                0,
                                0,
                            ],
                            ro.encode()[0],
                            ro.encode()[1],
                        ]
                    })
                    .collect()
            } else {
                Vec::new()
            };
            // Blocks alternate their halves as a group's must; the reads' half is the chunk's,
            // which the last chunk's kernel did not read.
            steps.extend([
                Step::List {
                    what: "products gather",
                    entries: gather,
                },
                Step::Kernel {
                    roles: Arc::new(code),
                    init: layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops: Arc::new(loops),
                    half: Some(((steps.len() / 3) % 2) as u8),
                },
                Step::List {
                    what: "products scatter",
                    entries: scatter,
                },
            ]);
        }
        jobs.push(steps);
    }
    let desc = crate::graph::OpDesc::new("sum_products_columns", [w, x], [&out]);
    Ok(Some(Work { out, jobs, desc }))
}

/// The most tile rows a chunk of [`sum_products_rows`] takes.
pub const PRODUCTS_CHUNK: usize = 24;

/// A column's `rt` tile rows as [`sum_products_rows`]' chunks: as few as [`PRODUCTS_CHUNK`]
/// allows, of near-equal size, each at least three (a first input, a middle, a last).
pub fn products_chunks(rt: usize) -> Vec<std::ops::Range<usize>> {
    let n = rt.div_ceil(PRODUCTS_CHUNK).min(rt / 3).max(1);
    (0..n).map(|i| i * rt / n..(i + 1) * rt / n).collect()
}

/// Whether [`sum_products_rows`] takes a `[rows, cols]` matrix: at least three tile rows (a
/// first input, a middle, a last), and a chunk's slots in the data arena.
pub fn sum_products_fits(rows: usize, cols: usize) -> bool {
    let rt = rows.div_ceil(32);
    let kq = products_chunks(rt)
        .iter()
        .map(|c| c.len())
        .max()
        .unwrap_or(0);
    rows > 0
        && cols > 0
        && rt >= 3
        && crate::sfpu::reduce::products_requirements(kq)
            .plan(crate::l1::arena())
            .is_ok()
}
