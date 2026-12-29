//! Attention over blocks of positions, each block's partial results written out to be combined.

use tt_isa::dm::{op, record, TILE_DATA};

use super::kernels::kernels;
use super::plan::{fits_with, kv_route, plan_slots, slot_at};
use super::{shape_error, Softmax};
use crate::matmul::{Fidelity, LiveRows};
use crate::tensor::{block_ref, DramAlloc, DramTensor, Elem, Result, Step, TensorError, Work};

/// One block of one key/value head for [`attention_partials`]: `q`, the first of its query rows
/// (row `r` at `q + [r, 0]`); `k` and `v`, the first of its block's keys and values; `c0`, the
/// block's first column in the bias and the mask; `o`, where its row `r` goes in the result,
/// `o + (r / t) stride + r % t` for the [`attention_partials`] call's `[t, stride]`; `row`, its
/// first row's mask row (row `r`'s is `(row + r) % mask rows`; with one mask row, zero); `block`,
/// with the call's `index`, the register (`0..32`) of the index tensor's row 0 naming the block of
/// `lb` positions the card reads (`record::GATHER_INDEXED`): `k` and `v` are then the head's block
/// 0 (its keys' and values' first row and column; the index's `bound` blocks from there lie in
/// them), and the bias and mask columns from `c0` the block's (the model's window coordinates).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BlockItem {
    pub q: [usize; 2],
    pub k: [usize; 2],
    pub v: [usize; 2],
    pub c0: usize,
    pub o: usize,
    pub row: usize,
    pub block: Option<u32>,
}

/// The columns of an [`attention_partials`] result past `dv`: the block's maximum `m` at column
/// `dv`, its sum `l` at `dv + 32` (each the first column of its own tile).
pub const PARTIALS_EXTRA: usize = 64;

/// Whether a partials job reads each row its own mask row (`Broadcast::None` in its programs): a
/// mask of more than one row, and in a job of face rows a mask of one too (each row reading row
/// 0), so that a decode step's jobs and a chunk's run the same programs (one cache's worth for
/// both: Inkling's chunk capture beside its step traces filled a unit's program cache with two
/// sets, run `1797364311`). A tile row's job broadcasts a one-row mask.
pub fn partials_row_mask(mask_rows: usize, tiled: bool) -> bool {
    mask_rows > 1 || !tiled
}

/// The rows a partials job's programs compute for its `m`: the matmul's live rows (8, 16 or 32),
/// so jobs of any `m` in one class share programs ([`partials_row_mask`]). Each row's arithmetic is
/// its own; rows past `m` are computed on what their slots hold and never written.
fn partials_rows(m: usize) -> usize {
    match LiveRows::for_rows(m) {
        LiveRows::Eight => 8,
        LiveRows::Sixteen => 16,
        _ => 32,
    }
}

/// The bound of a call's index (blocks), 0 without one.
fn bound_of(index: Option<(&DramTensor, usize)>) -> usize {
    index.map_or(0, |(_, bound)| bound)
}

/// `t`'s reference from `at` (whole tiles; `extent` inside it), its tile row taken into the
/// channels and bases so that `first` is the column's alone (`< ct`): tile `(i, j)` of the block is
/// where it is in `t`. A record that moves its `B` by whole blocks ([`record::GATHER_INDEXED`]'s
/// rows) checks `first` against one block; a head's block 0 is then its start, wherever the head
/// lies. Interleaved tensors only (tile `x` on channel `x % n` at slot `x / n`).
fn rebased_ref(
    t: &DramTensor,
    at: [usize; 2],
    extent: [usize; 2],
    what: &str,
) -> Result<record::TensorRef> {
    let x = block_ref(t, at, extent, what)?;
    if x.col_tiles != 0 {
        return Err(shape_error(format!("{what}: laid by column")));
    }
    let n = x.n as u32;
    let ct = x.ct;
    let row_start = x.first - x.first % ct.max(1);
    let slot = match x.slot {
        0 => tt_isa::dm::TILE_SLOT as u32,
        s => s,
    };
    let mut y = x;
    for c in 0..n {
        let y_c = row_start % n + c;
        let from = (y_c % n) as usize;
        y.channels[c as usize] = x.channels[from];
        y.base[c as usize] = x.base[from] + (row_start / n + y_c / n) * slot;
    }
    y.first = x.first - row_start;
    Ok(y)
}

/// The most rounds (items of one key block) a partials job runs: its block read once for all.
pub const PARTIALS_MAX_ROUNDS: usize = 8;

/// [`attention_partials`]' rounds a job for `items` over `units`: as many as leave each unit at
/// least four jobs (the deal's balance), at most [`PARTIALS_MAX_ROUNDS`], at least one; or the
/// gate's override ([`probe_partials_rounds`]).
fn partials_rounds(items: usize, units: usize) -> usize {
    match PARTIALS_ROUNDS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => (items / (4 * units.max(1))).clamp(1, PARTIALS_MAX_ROUNDS),
        n => n,
    }
}

/// `items` in jobs: those that read one block of keys and values (the same `k`, `v`, columns and
/// chosen block), in order, at most `rounds` a job. Every item once.
fn rounds_of_a_block(items: &[BlockItem], rounds: usize) -> Vec<Vec<&BlockItem>> {
    type Key = ([usize; 2], [usize; 2], usize, Option<u32>);
    let mut groups: Vec<Vec<&BlockItem>> = Vec::new();
    let mut open: std::collections::HashMap<Key, usize> = std::collections::HashMap::new();
    for item in items {
        let key: Key = (item.k, item.v, item.c0, item.block);
        match open.get(&key) {
            Some(&g) if groups[g].len() < rounds.max(1) => groups[g].push(item),
            _ => {
                open.insert(key, groups.len());
                groups.push(vec![item]);
            }
        }
    }
    groups
}

/// The last [`attention_partials`]' items (high half) and jobs (low half), for a gate.
static PARTIALS_LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The last [`attention_partials`] built in this process: its items and its jobs. Dev-facing.
#[doc(hidden)]
pub fn probe_partials_last() -> (usize, usize) {
    let x = PARTIALS_LAST.load(std::sync::atomic::Ordering::Relaxed);
    ((x >> 32) as usize, (x & 0xffff_ffff) as usize)
}

/// [`probe_partials_rounds`]' override, 0 for none.
static PARTIALS_ROUNDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Fix [`attention_partials`]' rounds a job (`None`: its own rule again), for a gate that compares
/// one round a job with several. Dev-facing.
#[doc(hidden)]
pub fn probe_partials_rounds(rounds: Option<usize>) {
    PARTIALS_ROUNDS.store(rounds.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
}

/// A flash-style attention's block part, as one op: for each item, a key/value head's `m` query
/// rows against one block of `lb` keys (`Softmax::BiasPartials`): `s = q K_b^T * scale + bias_b`,
/// masked; `m_b = max(max_dim(s), -f32::MAX)`; `p = exp(s - m_b)`; `l_b = sum(p)`; `o_b = p V_b`.
/// The result is `[rows, dv + PARTIALS_EXTRA]`: row `r` of item `i` at row
/// `i.o + (r / t) stride + r % t` ([`BlockItem`]), its `o_b` in columns `0..dv`, `m_b` at column `dv`
/// and `l_b` at column `dv + 32`; the rest of each row is undefined. `bias` is `[q rows, l]`, row
/// for row with `q`; `mask` one `[1, l]` row for every query row, or `[n t, l]`, a job's row `r`
/// its row `(item.row + r) % (n t)` (a chunk's causal rows, or every query row's own mask: `true`
/// not attended). Each item a
/// job, dealt over `units`. Bit for bit `tt_models::attention_sinks::attention_sinks_flash`'s block
/// part, under the same refusals as [`attention_rows`]' bias and sinks.
///
/// [`attention_rows`]: super::attention_rows
#[allow(clippy::too_many_arguments)]
pub fn attention_partials(
    alloc: &mut DramAlloc,
    q: &DramTensor,
    k: &DramTensor,
    v: &DramTensor,
    mask: &DramTensor,
    bias: &DramTensor,
    items: &[BlockItem],
    index: Option<(&DramTensor, usize)>,
    [m, d, lb, dv]: [usize; 4],
    [t, stride]: [usize; 2],
    rows: usize,
    scale: f32,
    fidelity: Fidelity,
    units: usize,
) -> Result<Work> {
    // A job a whole tile row: its rows on a tile in the queries, the bias, the mask and the result.
    let tiled = m == 32
        && t % 32 == 0
        && items
            .iter()
            .all(|i| i.q[0] % 32 == 0 && i.o % 32 == 0 && (mask.rows == 1 || i.row % 32 == 0));
    let row_mask = partials_row_mask(mask.rows, tiled);
    let softmax = Softmax::BiasPartials { row_mask, tiled };
    q.expect("attention partials' queries", Elem::F32)?;
    bias.expect("attention partials' bias", Elem::F32)?;
    v.expect("attention partials' values", k.elem)?;
    mask.expect("attention partials' mask", Elem::Bool)?;
    let route = kv_route(k.elem)
        .ok_or_else(|| shape_error(format!("keys and values of {:?}: F32 or BF16", k.elem)))?;
    let b_format = match route.packed_b() {
        Some(format) => record::gather_b_format(format.l1())
            .ok_or_else(|| shape_error(format!("no gather reads a {format:?} `B`")))?,
        None => 0,
    };
    let l = mask.cols;
    if items.is_empty()
        || t == 0
        || (m % t != 0 && t % m != 0)
        || (mask.rows != 1 && mask.rows % t != 0)
        || [bias.rows, bias.cols] != [q.rows, l]
        || !fits_with([m, d, lb, dv], 0, k.elem, softmax)
    {
        return Err(shape_error(format!(
            "{} blocks of [{m}, {d}] rows over {lb} of {l} keys ({t} a head), a [{}, {}] bias",
            items.len(),
            bias.rows,
            bias.cols
        )));
    }
    let [kt, nt, dvt] = [d / 32, lb / 32, dv / 32];
    let out_row = |item: &BlockItem, r: usize| item.o + (r / t) * stride + r % t;
    if let Some((ix, _)) = index {
        ix.expect("an attention's block index", Elem::I32)?;
    }
    for item in items {
        let bad_q = item.q[1] != 0 || item.q[0] + m > q.rows;
        let bad_c = item.c0 % 32 != 0 || item.c0 + lb > l;
        let bad_o = (0..m).any(|r| out_row(item, r) >= rows);
        // A job of fewer rows than a head's lies inside one head (its result rows one run).
        let bad_r = (m < t && item.o % t + m > t) || item.row >= mask.rows;
        // A block the card chooses: register `0..32` of an I32 index, from row 0 of a position-major
        // cache whose `bound` blocks all lie in its tensors.
        let bad_i = item.block.is_some_and(|r| match index {
            Some((ix, bound)) => {
                r >= 32
                    || r as usize >= ix.cols
                    || bound == 0
                    || lb % 32 != 0
                    || item.k[0] % 32 != 0
                    || item.v[0] % 32 != 0
                    || item.k[0] + bound * lb > k.rows
                    || item.v[0] + bound * lb > v.rows
            }
            None => true,
        });
        if bad_q || bad_c || bad_o || bad_r || bad_i {
            return Err(shape_error(format!("block {item:?}")));
        }
    }
    let mut written: Vec<usize> = items
        .iter()
        .flat_map(|item| (0..m).map(move |r| out_row(item, r)))
        .collect();
    written.sort_unstable();
    if written.windows(2).any(|w| w[0] == w[1]) {
        return Err(shape_error("two blocks' rows written to one row"));
    }
    let out = DramTensor::alloc(alloc, rows, dv + PARTIALS_EXTRA)?;
    let jobs = {
        let rq = q.tensor_ref().encode();
        let steps = kernels(
            [kt, nt, dvt],
            1,
            partials_rows(m),
            scale,
            route,
            fidelity,
            true,
            softmax,
        )?;
        let at = plan_slots([kt, nt, dvt], 1, route.b_slot(), softmax)
            .ok_or_else(|| shape_error("the job does not fit L1"))?;
        let face_row = |r: u64, half: u64| TILE_DATA + (2 * (r / 16) + half) * 1024 + (r % 16) * 64;
        // A row's 64-byte face row `half` of tile `(row / 32, col)` of `src` into row `r` of `at`.
        let read_face = |src: &DramTensor, row: usize, col: usize, r: u64, half: u64, at: u64| {
            let tile = src.tile(row / 32, col);
            [
                op::READ,
                tile.channel().index() as u32,
                ((r + half) % tt_isa::dram::PORTS as u64) as u32,
                (tile.offset() + face_row((row % 32) as u64, half)) as u32,
                (at + face_row(r, half)) as u32,
                64,
                0,
                0,
            ]
        };
        // One round of a job: an item's reads, its kernels and its writes. `with_kv`: the round
        // that reads the block's keys and values; a later round of the same block finds them in
        // their slots, which nothing between writes.
        let round = |item: &BlockItem, with_kv: bool| -> Result<Vec<Step>> {
            let mut gather = Vec::with_capacity(if tiled { 32 } else { 2 * m * (kt + nt) + 16 });
            // A tile row: the query tiles, the block's bias and mask tiles, whole.
            let run = |x: &DramTensor, at_: [usize; 2], extent: [usize; 2], slot: u64, what| {
                let r = block_ref(x, at_, extent, what)?;
                let n = (extent[1] / 32) as u32;
                Ok::<_, TensorError>([
                    [record::READ_RUN, 0, n, slot as u32, 0, n, 0, 0],
                    r.encode()[0],
                    r.encode()[1],
                ])
            };
            if tiled {
                gather.extend(run(q, item.q, [32, d], at.q, "a tile row of queries")?);
                gather.extend(run(
                    bias,
                    [item.q[0], item.c0],
                    [32, lb],
                    at.bias,
                    "a block's bias",
                )?);
                if row_mask {
                    gather.extend(run(
                        mask,
                        [item.row, item.c0],
                        [32, lb],
                        at.mask,
                        "a block's mask",
                    )?);
                }
            }
            // The query rows and the block's bias rows, into rows `0..m` of their slots.
            for r in (0..m).filter(|_| !tiled) {
                let row = item.q[0] + r;
                for kk in 0..kt {
                    for half in 0..2 {
                        gather.push(read_face(q, row, kk, r as u64, half, slot_at(at.q, kk)));
                    }
                }
                for j in 0..nt {
                    for half in 0..2 {
                        let col = item.c0 / 32 + j;
                        gather.push(read_face(
                            bias,
                            row,
                            col,
                            r as u64,
                            half,
                            slot_at(at.bias, j),
                        ));
                    }
                }
            }
            // The mask: one row for every row, a run of whole tiles; or each row's own (row `r`
            // its row `r % t`), as the bias is read.
            if tiled && row_mask {
                // Read whole above.
            } else if row_mask {
                for r in 0..m {
                    for j in 0..nt {
                        for half in 0..2 {
                            let col = item.c0 / 32 + j;
                            let at_j = slot_at(at.mask, j);
                            let mr = (item.row + r) % mask.rows;
                            gather.push(read_face(mask, mr, col, r as u64, half, at_j));
                        }
                    }
                }
            } else {
                let rmask = block_ref(mask, [0, item.c0], [1, lb], "a block's mask")?;
                gather.extend([
                    [
                        record::READ_RUN,
                        0,
                        nt as u32,
                        at.mask as u32,
                        0,
                        nt as u32,
                        0,
                        0,
                    ],
                    rmask.encode()[0],
                    rmask.encode()[1],
                ]);
            }
            // Chosen by the card, the references start at the head's block 0 (its tile row taken
            // into the bases): the record moves them down by whole blocks from there.
            if with_kv {
                let (rk, rv) = match item.block {
                    Some(_) => (
                        rebased_ref(k, item.k, [bound_of(index) * lb, d], "a head's keys")?,
                        rebased_ref(v, item.v, [bound_of(index) * lb, dv], "a head's values")?,
                    ),
                    None => (
                        block_ref(k, item.k, [lb, d], "a block's keys")?,
                        block_ref(v, item.v, [lb, dv], "a block's values")?,
                    ),
                };
                let first_kv = gather.len();
                gather.extend([
                    [
                        record::GATHER,
                        1 << 1
                            | (kt as u32) << 8
                            | record::GATHER_A_RESIDENT
                            | b_format
                            | record::GATHER_B_UNPACK_TRANSPOSE,
                        at.q as u32,
                        at.k as u32,
                        0,
                        1,
                        0,
                        nt as u32,
                    ],
                    rq[0],
                    rq[1],
                    rk.encode()[0],
                    rk.encode()[1],
                    [
                        record::GATHER,
                        (nt as u32) << 8 | record::GATHER_A_RESIDENT | b_format,
                        at.s as u32,
                        at.v as u32,
                        0,
                        1,
                        0,
                        dvt as u32,
                    ],
                    rq[0],
                    rq[1],
                    rv.encode()[0],
                    rv.encode()[1],
                ]);
                // The block the card chooses: the index tile read into the sink's slot (unused by the
                // partials) before the two gathers, each then a `GATHER_INDEXED` moving its `B` down
                // `v` blocks of `lb / 32` tile rows (the keys transposed by the unpacker).
                if let (Some(r), Some((ix, bound))) = (item.block, index) {
                    let refs = ix.tensor_ref().encode();
                    let read = [
                        [
                            record::READ_RUN,
                            0,
                            1,
                            at.sink as u32,
                            0,
                            ix.grid()[1] as u32,
                            0,
                            0,
                        ],
                        refs[0],
                        refs[1],
                    ];
                    let tail = gather.split_off(first_kv);
                    gather.extend(read);
                    for rec in tail.chunks(5) {
                        let mut rec = rec.to_vec();
                        rec[0][0] = record::GATHER_INDEXED;
                        rec.push([
                            at.sink as u32,
                            r,
                            (lb / 32) as u32,
                            bound as u32,
                            record::GATHER_INDEXED_ROWS,
                            0,
                            0,
                            0,
                        ]);
                        gather.extend(rec);
                    }
                }
            }
            // Each row's `o_b` (`dvt` tiles), then `m_b` and `l_b` (the left face row of their
            // tiles: column 0 is the value, every column of the row holds it).
            let mut writes = Vec::with_capacity(if tiled { 9 } else { 2 * m * (dvt + 2) });
            if tiled {
                // Rows `o..o + 32`, a tile row of the result: `o_b`'s tiles, then `m_b`'s and `l_b`'s.
                for (src, col, n) in [(at.o, 0, dvt), (at.max, dvt, 1), (at.sum, dvt + 1, 1)] {
                    let x = block_ref(&out, [item.o, 32 * col], [32, 32 * n], "a tile row out")?;
                    writes.extend([
                        [record::WRITE_RUN, 0, n as u32, src as u32, 0, 0, 0, 0],
                        x.encode()[0],
                        x.encode()[1],
                    ]);
                }
            }
            for r in (0..m).filter(|_| !tiled) {
                let or = out_row(item, r);
                let sources = (0..dvt)
                    .map(|j| (slot_at(at.o, j), j, 2))
                    .chain([(at.max, dvt, 1), (at.sum, dvt + 1, 1)]);
                for (src, col, halves) in sources {
                    let dst = out.tile(or / 32, col);
                    for half in 0..halves {
                        writes.push([
                            op::WRITE,
                            dst.channel().index() as u32,
                            0,
                            (dst.offset() + face_row((or % 32) as u64, half)) as u32,
                            (src + face_row(r as u64, half)) as u32,
                            64,
                            0,
                            0,
                        ]);
                    }
                }
            }
            let last = steps.len() - 1;
            let mut job = Vec::with_capacity(3 * steps.len());
            for (s, kernel) in steps.iter().enumerate() {
                job.push(Step::List {
                    what: "attention partials gather",
                    entries: if s == 0 {
                        std::mem::take(&mut gather)
                    } else {
                        Vec::new()
                    },
                });
                job.push(kernel.clone());
                job.push(Step::List {
                    what: "attention partials scatter",
                    entries: if s == last {
                        std::mem::take(&mut writes)
                    } else {
                        Vec::new()
                    },
                });
            }
            Ok(job)
        };
        // The items that read one block of keys and values (the same `k`, `v`, columns and chosen
        // block), in order, up to `rounds` a job: the block is read once a job, not once an item.
        // A chunk's query rows are many tile rows a key/value head (Qwen4's 1,024-row chunk at
        // eight groups, 256), each of which read the block again as a job of its own (screen
        // `1797872768`: read-bound at ~2.6 GB/s a unit).
        let groups = rounds_of_a_block(items, partials_rounds(items.len(), units));
        PARTIALS_LAST.store(
            (items.len() as u64) << 32 | groups.len() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        let mut jobs = Vec::with_capacity(groups.len());
        for group in groups {
            let mut job = Vec::new();
            for (n, item) in group.into_iter().enumerate() {
                job.extend(round(item, n == 0)?);
            }
            crate::tensor::share_semaphore_init(&mut job);
            jobs.push(job);
        }
        jobs
    };
    Ok(Work {
        desc: crate::graph::OpDesc::new(
            "attention_partials",
            [q, k, v, mask, bias]
                .into_iter()
                .chain(index.map(|(ix, _)| ix)),
            [&out],
        ),
        out,
        jobs,
    })
}

#[cfg(test)]
mod rounds_tests {
    use super::{partials_rounds, rounds_of_a_block, BlockItem, PARTIALS_MAX_ROUNDS};

    fn item(block: usize, row: usize) -> BlockItem {
        BlockItem {
            q: [32 * row, 0],
            k: [256 * block, 0],
            v: [256 * block, 0],
            c0: 256 * block,
            o: 32 * row,
            row: 32 * row,
            block: None,
        }
    }

    /// Items in burn-tt's order (rows outer, blocks inner): each job one block's, at most `rounds`,
    /// every item once, in order within a block.
    #[test]
    fn a_job_is_one_blocks_rows() {
        let items: Vec<BlockItem> = (0..20)
            .flat_map(|r| (0..3).map(move |b| item(b, r)))
            .collect();
        for rounds in [1, 3, 8, 64] {
            let groups = rounds_of_a_block(&items, rounds);
            let mut seen: Vec<(usize, usize)> =
                groups.iter().flatten().map(|i| (i.o, i.c0)).collect();
            assert_eq!(seen.len(), items.len(), "rounds {rounds}: items in jobs");
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(
                seen.len(),
                items.len(),
                "rounds {rounds}: an item lost or twice"
            );
            for g in &groups {
                assert!(g.len() <= rounds, "rounds {rounds}: a job of {}", g.len());
                assert!(
                    g.iter().all(|i| i.k == g[0].k && i.c0 == g[0].c0),
                    "rounds {rounds}: mixed blocks"
                );
                assert!(
                    g.windows(2).all(|w| w[0].o < w[1].o),
                    "rounds {rounds}: out of order"
                );
            }
            assert_eq!(
                groups.len(),
                3 * 20usize.div_ceil(rounds),
                "rounds {rounds}"
            );
        }
        // A chosen block is its own key: the same `k` with another register is another block.
        let mut a = item(0, 0);
        a.block = Some(1);
        let b = item(0, 1);
        assert_eq!(rounds_of_a_block(&[a, b], 8).len(), 2);
    }

    #[test]
    fn rounds_leave_each_unit_four_jobs() {
        assert_eq!(partials_rounds(18_432, 120), PARTIALS_MAX_ROUNDS);
        assert_eq!(partials_rounds(64, 2), 8);
        assert_eq!(partials_rounds(40, 2), 5);
        assert_eq!(partials_rounds(3, 8), 1);
    }
}
