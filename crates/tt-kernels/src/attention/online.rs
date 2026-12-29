//! Attention over whole rows with a running softmax, a block of keys at a time, and the merge of a
//! chain's pieces.

use tt_isa::dm::record;

use super::kernels::kernels;
use super::plan::{kv_route, plan_slots, slot_at};
use super::{shape_error, Softmax};
use crate::matmul::Fidelity;
use crate::tensor::{block_ref, DramAlloc, DramTensor, Elem, Result, Step, TensorError, Work};

/// [`Softmax::Online`]'s steps as `build_kernels` lays them: the block's part (`0..part`), the
/// combine of parity `p` (`part + p combine..`, `combine` long), the state's start (`init..`, 3
/// long), the result from parity `p` (`result[p]..`, 2 long).
pub(super) struct OnlineSteps {
    part: usize,
    combine: usize,
    init: usize,
    pub(super) result: [usize; 2],
}

/// The online steps' SFPU trim, bit for bit (`docs/learnings/performance-log.md`, the online
/// attention's SFPU trim), always taken: (E) the scale folded into the queries, once a chain, where
/// it is a power of two (`(q s) k = (q k) s` exactly), so a block has no scale step; (A) the
/// combine's column steps (`M`'s merge, its two exponentials, `L`'s update) computed in column 0
/// alone, which is all their readers read ([`crate::sfpu::with_col0`]); (B1) the exponentials of
/// the scores less their maximum and of `M - M'`, `m_b - M'`, whose arguments are never positive
/// or NaN, with the lower range check alone ([`crate::sfpu::ops::with_nonpositive_exp`]); and `a`
/// and `c` made whole tiles where they are computed (column 0 copied into every column, once a
/// head), so the `O` rescale and `L`'s update hold each head's tile over its run instead of
/// copying the column out again tile by tile.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct OnlineTrim {
    /// The scale is a power of two, so it folds into the queries (E).
    pub(super) fold_scale: bool,
    /// The gate's negative controls (**results wrong**, [`probe_attn_trim_wrong`]): the `O`
    /// rescale, whose every column is read, computed in column 0 alone (`wrong`); the `O` rescale
    /// by the first head's `c` for every head (`wrong_head`).
    pub(super) wrong: bool,
    pub(super) wrong_head: bool,
}

/// [`probe_attn_trim_wrong`]'s setting: 0 none, 1 `wrong`, 2 `wrong_head`.
static ATTN_TRIM_WRONG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The trim's negative controls for a gate (**results wrong**): 0 none (the default), 1 the `O`
/// rescale in column 0 alone, 2 the `O` rescale by the first head's `c` for every head.
#[doc(hidden)]
pub fn probe_attn_trim_wrong(mode: u8) {
    ATTN_TRIM_WRONG.store(mode.min(2), std::sync::atomic::Ordering::Relaxed);
}

/// The trim the online steps take for `scale`: the fold only for a power of two.
pub(super) fn online_trim(scale: f32) -> OnlineTrim {
    let wrong = ATTN_TRIM_WRONG.load(std::sync::atomic::Ordering::Relaxed);
    OnlineTrim {
        fold_scale: scale.is_normal() && scale.to_bits() & 0x007f_ffff == 0,
        wrong: wrong == 1,
        wrong_head: wrong == 2,
    }
}

pub(super) const ONLINE_STEPS: OnlineSteps = OnlineSteps {
    part: 7,
    combine: 10,
    init: 27,
    result: [30, 32],
};

/// One chain of [`attention_online`]: `g` query heads of one key/value head, one tile row of
/// positions each, against `blocks` in order, on one unit.
#[derive(Clone, Debug)]
pub struct OnlineChain {
    /// Each head's tile row of queries: its first row in the queries (a multiple of 32).
    pub q: Vec<usize>,
    /// The key/value head's first key and value: `[row, col]` of its position 0.
    pub k: [usize; 2],
    pub v: [usize; 2],
    /// The positions' first mask row (a multiple of 32) where the mask has a row a position.
    pub row: usize,
    /// Each block's first key, in the order the blocks are taken.
    pub blocks: Vec<usize>,
    /// Each head's first result row (a multiple of 32).
    pub o: Vec<usize>,
    /// A piece of a chain (its `blocks` a contiguous part of the chain's): its index among the
    /// pieces of [`attention_online`]'s `partials`, where its last block writes the running state
    /// (`O`, `L`, `M`) instead of `O / L`, for [`attention_online_merge`] to combine. `None`: a
    /// whole chain, its result written at `o`.
    pub partial: Option<usize>,
}

/// One merge of [`attention_online_merge`]: a chain's pieces' states (indices into `partials`, in
/// the chain's block order) combined in that order, `O / L` written at each head's `o`.
#[derive(Clone, Debug)]
pub struct OnlineMerge {
    pub pieces: Vec<usize>,
    pub o: Vec<usize>,
}

/// Columns of [`attention_online`]'s `partials` a head's state takes: `O` (`dv`), then `L` and `M`
/// a tile each (a tile row of 32 positions a head and piece, at rows `(piece g + head) 32`).
pub fn online_partial_cols(dv: usize) -> usize {
    dv + 64
}

/// The negative control of the split's gate: each merge leaves its last piece out (**results
/// wrong**).
static MERGE_DROP_LAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[doc(hidden)]
pub fn probe_online_merge_drop_last(on: bool) {
    MERGE_DROP_LAST.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn merge_drop_last() -> bool {
    MERGE_DROP_LAST.load(std::sync::atomic::Ordering::Relaxed)
}

/// Merges [`attention_online_merge`] has built in this process: a gate's proof the split ran.
static ONLINE_MERGES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[doc(hidden)]
pub fn online_merges() -> usize {
    ONLINE_MERGES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether [`attention_online`] takes `g` heads of `d`, blocks of `lb` keys and values of `dv` and
/// `kv`: whole tiles, the scores' runs as long as a head's result (they hold the combine's terms),
/// and the job inside the data arena.
pub fn online_fits([d, lb, dv]: [usize; 3], g: usize, kv: Elem) -> bool {
    let Some(route) = kv_route(kv) else {
        return false;
    };
    let tiles = [d / 32, lb / 32, dv / 32];
    [d, lb, dv].iter().all(|&x| x > 0 && x % 32 == 0)
        && lb >= dv
        && plan_slots(tiles, g, route.b_slot(), Softmax::Online { row_mask: true }).is_some()
}

/// A flash-style attention's whole rows as one op (`Softmax::Online`): for each chain, its `g`
/// heads' tile rows against its blocks in order on one unit, each block a job that reads the
/// block's keys, values and mask once for all `g` heads and folds it into a running maximum, sum
/// and output kept in L1; the last writes `O / L`, each head's 32 rows of `dv` (F32) at its `o`.
/// The queries are read by a chain's first job and stay. `mask` is Bool, one row (every row's) or
/// a row a position from the chains' `row`; `k` and `v` F32 or BF16 (read as they lie).
#[allow(clippy::too_many_arguments)]
pub fn attention_online(
    alloc: &mut DramAlloc,
    q: &DramTensor,
    k: &DramTensor,
    v: &DramTensor,
    mask: &DramTensor,
    chains: &[OnlineChain],
    partials: Option<&DramTensor>,
    [d, lb, dv]: [usize; 3],
    rows: usize,
    scale: f32,
    fidelity: Fidelity,
    units: usize,
) -> Result<Work> {
    let g = chains.first().map_or(0, |c| c.q.len());
    let row_mask = mask.rows > 1;
    let softmax = Softmax::Online { row_mask };
    q.expect("an online attention's queries", Elem::F32)?;
    v.expect("an online attention's values", k.elem)?;
    mask.expect("an online attention's mask", Elem::Bool)?;
    let route = kv_route(k.elem)
        .ok_or_else(|| shape_error(format!("keys and values of {:?}: F32 or BF16", k.elem)))?;
    let b_format = match route.packed_b() {
        Some(format) => record::gather_b_format(format.l1())
            .ok_or_else(|| shape_error(format!("no gather reads a {format:?} `B`")))?,
        None => 0,
    };
    let l = mask.cols;
    if g == 0 || !online_fits([d, lb, dv], g, k.elem) || q.cols != d {
        return Err(shape_error(format!(
            "{} chains of {g} heads of {d} over blocks of {lb} keys, values of {dv}",
            chains.len()
        )));
    }
    let tile_row = |x: usize, n: usize| x % 32 == 0 && x + 32 <= n;
    for c in chains {
        let bad = c.q.len() != g
            || c.o.len() != g
            || c.blocks.is_empty()
            || c.q.iter().any(|&r| !tile_row(r, q.rows))
            || c.o.iter().any(|&r| !tile_row(r, rows))
            || (row_mask && !tile_row(c.row, mask.rows))
            || c.partial.is_some_and(|pi| {
                partials.is_none_or(|p| {
                    p.elem != Elem::F32
                        || p.cols != online_partial_cols(dv)
                        || (pi + 1) * g * 32 > p.rows
                })
            })
            || c.blocks.iter().any(|&c0| {
                c0 % 32 != 0
                    || c0 + lb > l
                    || c.k[0] + c0 + lb > k.rows
                    || c.v[0] + c0 + lb > v.rows
                    || c.k[1] + d > k.cols
                    || c.v[1] + dv > v.cols
            });
        if bad {
            return Err(shape_error(format!("chain {c:?}")));
        }
    }
    let mut written: Vec<usize> = chains
        .iter()
        .filter(|c| c.partial.is_none())
        .flat_map(|c| c.o.iter().copied())
        .collect();
    written.sort_unstable();
    if written.windows(2).any(|w| w[0] == w[1]) {
        return Err(shape_error("two chains' rows written to one row"));
    }
    let [kt, nt, dvt] = [d / 32, lb / 32, dv / 32];
    let out = DramTensor::alloc(alloc, rows, dv)?;
    let jobs = {
        let rq = q.tensor_ref().encode();
        let steps = kernels([kt, nt, dvt], g, 32, scale, route, fidelity, true, softmax)?;
        let folded = online_trim(scale).fold_scale;
        let at = plan_slots([kt, nt, dvt], g, route.b_slot(), softmax)
            .ok_or_else(|| shape_error("the job does not fit L1"))?;
        let run = |x: &DramTensor, at_: [usize; 2], extent: [usize; 2], slot: u64, what| {
            let r = block_ref(x, at_, extent, what)?;
            let n = (extent[1] / 32) as u32;
            Ok::<_, TensorError>([
                [record::READ_RUN, 0, n, slot as u32, 0, n, 0, 0],
                r.encode()[0],
                r.encode()[1],
            ])
        };
        let OnlineSteps {
            part,
            combine,
            init,
            result,
        } = ONLINE_STEPS;
        // Each chain's jobs in order on one unit (job `j` runs on unit `j % units`), the chains
        // dealt over the units in turn; a unit with fewer, empty jobs.
        let units = units.max(1);
        let mut per_unit: Vec<Vec<crate::tensor::Job>> = vec![Vec::new(); units];
        for (n, chain) in chains.iter().enumerate() {
            let nb = chain.blocks.len();
            for (b, &c0) in chain.blocks.iter().enumerate() {
                let mut gather = Vec::with_capacity(16 + 3 * g);
                if b == 0 {
                    for (i, &r) in chain.q.iter().enumerate() {
                        gather.extend(run(
                            q,
                            [r, 0],
                            [32, d],
                            slot_at(at.q, i * kt),
                            "a head's tile row of queries",
                        )?);
                    }
                }
                gather.extend(if row_mask {
                    run(mask, [chain.row, c0], [32, lb], at.mask, "a block's mask")?
                } else {
                    run(mask, [0, c0], [1, lb], at.mask, "a block's mask row")?
                });
                let rk = block_ref(k, [chain.k[0] + c0, chain.k[1]], [lb, d], "a block's keys")?;
                let rv = block_ref(
                    v,
                    [chain.v[0] + c0, chain.v[1]],
                    [lb, dv],
                    "a block's values",
                )?;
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
                let mut writes = Vec::new();
                if b + 1 == nb {
                    if let (Some(pi), Some(p)) = (chain.partial, partials) {
                        // A piece: its state from the parity its last combine left, each head's
                        // `O` (`dvt` tiles), `L` and `M` (a tile each) on its tile row.
                        let s = nb % 2;
                        for i in 0..g {
                            let row = (pi * g + i) * 32;
                            for (slot, col, tiles) in [
                                (slot_at(at.os[s], i * dvt), 0, dvt),
                                (slot_at(at.ls[s], i), dv, 1),
                                (slot_at(at.mm[s], i), dv + 32, 1),
                            ] {
                                let x =
                                    block_ref(p, [row, col], [32, tiles * 32], "a piece's state")?;
                                writes.extend([
                                    [record::WRITE_RUN, 0, tiles as u32, slot as u32, 0, 0, 0, 0],
                                    x.encode()[0],
                                    x.encode()[1],
                                ]);
                            }
                        }
                    }
                    let whole = chain.partial.is_none();
                    for (i, &r) in chain.o.iter().enumerate().filter(|_| whole) {
                        let x = block_ref(&out, [r, 0], [32, dv], "a head's tile row out")?;
                        writes.extend([
                            [
                                record::WRITE_RUN,
                                0,
                                dvt as u32,
                                slot_at(at.s, i * dvt) as u32,
                                0,
                                0,
                                0,
                                0,
                            ],
                            x.encode()[0],
                            x.encode()[1],
                        ]);
                    }
                }
                // The state started on the first block; each block's part, then the combine of
                // its parity; after the last, the result from the parity it left.
                let p = b % 2;
                let mut chosen: Vec<&Step> = Vec::new();
                if b == 0 {
                    chosen.extend(&steps[init..init + 3]);
                    if folded {
                        // The queries scaled once, before the chain's first products.
                        chosen.push(&steps[1]);
                    }
                }
                // Folded, the part has no scale step.
                chosen.extend(
                    steps[..part]
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| !(folded && i == 1))
                        .map(|(_, s)| s),
                );
                chosen.extend(&steps[part + p * combine..part + (p + 1) * combine]);
                if b + 1 == nb && chain.partial.is_none() {
                    let r = result[nb % 2];
                    chosen.extend(&steps[r..r + 2]);
                }
                let last = chosen.len() - 1;
                let mut job = Vec::with_capacity(3 * chosen.len());
                for (s, kernel) in chosen.into_iter().enumerate() {
                    job.push(Step::List {
                        what: "online attention gather",
                        entries: if s == 0 {
                            std::mem::take(&mut gather)
                        } else {
                            Vec::new()
                        },
                    });
                    job.push(kernel.clone());
                    job.push(Step::List {
                        what: "online attention scatter",
                        entries: if s == last {
                            std::mem::take(&mut writes)
                        } else {
                            Vec::new()
                        },
                    });
                }
                crate::tensor::share_semaphore_init(&mut job);
                per_unit[n % units].push(job);
            }
        }
        let depth = per_unit.iter().map(Vec::len).max().unwrap_or(0);
        let mut laid: Vec<crate::tensor::Job> = vec![Vec::new(); depth * units];
        for (u, js) in per_unit.into_iter().enumerate() {
            for (r, job) in js.into_iter().enumerate() {
                laid[r * units + u] = job;
            }
        }
        laid
    };
    Ok(Work {
        desc: match partials {
            Some(p) => crate::graph::OpDesc::new("attention_online", [q, k, v, mask], [&out, p]),
            None => crate::graph::OpDesc::new("attention_online", [q, k, v, mask], [&out]),
        },
        out,
        jobs,
    })
}

/// The pieces of split chains ([`OnlineChain::partial`]) combined, each [`OnlineMerge`] on one unit:
/// the first piece's state (`O`, `L`, `M`) read as the running state, each next piece's as a
/// block's (`o_b`, `l_b`, `m_b`) and folded in by [`attention_online`]'s own combine steps, in the
/// chain's block order; the last writes `O / L` at each head's `o` in `out`, in place (the rows
/// [`attention_online`] left to the pieces). The same steps as a whole chain's, in another
/// association: [`Softmax::Online`]'s performance contract (ADR 0008), each block's weight through
/// at most as many exponentials and roundings as along the whole chain.
#[allow(clippy::too_many_arguments)]
pub fn attention_online_merge(
    partials: &DramTensor,
    out: &DramTensor,
    merges: &[OnlineMerge],
    g: usize,
    kv: Elem,
    [d, lb, dv]: [usize; 3],
    scale: f32,
    fidelity: Fidelity,
    units: usize,
) -> Result<(Vec<crate::tensor::Job>, crate::graph::OpDesc)> {
    partials.expect("an online attention's pieces", Elem::F32)?;
    out.expect("an online attention's result", Elem::F32)?;
    let route = kv_route(kv).ok_or_else(|| shape_error(format!("keys and values of {kv:?}")))?;
    let softmax = Softmax::Online { row_mask: true };
    let tile_row = |x: usize, n: usize| x % 32 == 0 && x + 32 <= n;
    if g == 0
        || !online_fits([d, lb, dv], g, kv)
        || partials.cols != online_partial_cols(dv)
        || out.cols != dv
        || merges.iter().any(|m| {
            m.pieces.len() < 2
                || m.o.len() != g
                || m.o.iter().any(|&r| !tile_row(r, out.rows))
                || m.pieces.iter().any(|&p| (p + 1) * g * 32 > partials.rows)
        })
    {
        return Err(shape_error(format!(
            "{} merges of {g} heads into [{}, {}] from [{}, {}]",
            merges.len(),
            out.rows,
            out.cols,
            partials.rows,
            partials.cols
        )));
    }
    let [kt, nt, dvt] = [d / 32, lb / 32, dv / 32];
    let steps = kernels([kt, nt, dvt], g, 32, scale, route, fidelity, true, softmax)?;
    let at = plan_slots([kt, nt, dvt], g, route.b_slot(), softmax)
        .ok_or_else(|| shape_error("the job does not fit L1"))?;
    let OnlineSteps {
        part,
        combine,
        result,
        ..
    } = ONLINE_STEPS;
    // A piece's state, head by head: `O` into `o` (`dvt` slots a head), `L` into `l`, `M` into `m`.
    let state = |piece: usize, [o, l, m]: [u64; 3]| -> Result<Vec<[u32; 8]>> {
        let mut entries = Vec::new();
        for i in 0..g {
            let row = (piece * g + i) * 32;
            for (slot, col, tiles) in [
                (slot_at(o, i * dvt), 0, dvt),
                (slot_at(l, i), dv, 1),
                (slot_at(m, i), dv + 32, 1),
            ] {
                let r = block_ref(partials, [row, col], [32, tiles * 32], "a piece's state")?;
                let n = tiles as u32;
                entries.extend([
                    [record::READ_RUN, 0, n, slot as u32, 0, n, 0, 0],
                    r.encode()[0],
                    r.encode()[1],
                ]);
            }
        }
        Ok(entries)
    };
    let units = units.max(1);
    let mut per_unit: Vec<Vec<crate::tensor::Job>> = vec![Vec::new(); units];
    for (n, merge) in merges.iter().enumerate() {
        let pieces: &[usize] = if merge_drop_last() {
            &merge.pieces[..merge.pieces.len() - 1]
        } else {
            &merge.pieces
        };
        let folds = pieces.len() - 1;
        for j in 1..=folds.max(1) {
            let mut gather = Vec::new();
            if j == 1 {
                gather.extend(state(pieces[0], [at.os[0], at.ls[0], at.mm[0]])?);
            }
            if j <= folds {
                gather.extend(state(pieces[j], [at.o, at.sum, at.max])?);
            }
            let mut chosen: Vec<&Step> = Vec::new();
            if j <= folds {
                let p = (j - 1) % 2;
                chosen.extend(&steps[part + p * combine..part + (p + 1) * combine]);
            }
            let mut writes = Vec::new();
            if j == folds.max(1) {
                let r = result[folds % 2];
                chosen.extend(&steps[r..r + 2]);
                for (i, &row) in merge.o.iter().enumerate() {
                    let x = block_ref(out, [row, 0], [32, dv], "a head's tile row out")?;
                    writes.extend([
                        [
                            record::WRITE_RUN,
                            0,
                            dvt as u32,
                            slot_at(at.s, i * dvt) as u32,
                            0,
                            0,
                            0,
                            0,
                        ],
                        x.encode()[0],
                        x.encode()[1],
                    ]);
                }
            }
            let last = chosen.len() - 1;
            let mut job = Vec::with_capacity(3 * chosen.len());
            for (s, kernel) in chosen.into_iter().enumerate() {
                job.push(Step::List {
                    what: "online attention merge gather",
                    entries: if s == 0 {
                        std::mem::take(&mut gather)
                    } else {
                        Vec::new()
                    },
                });
                job.push(kernel.clone());
                job.push(Step::List {
                    what: "online attention merge scatter",
                    entries: if s == last {
                        std::mem::take(&mut writes)
                    } else {
                        Vec::new()
                    },
                });
            }
            crate::tensor::share_semaphore_init(&mut job);
            per_unit[n % units].push(job);
        }
    }
    ONLINE_MERGES.fetch_add(merges.len(), std::sync::atomic::Ordering::Relaxed);
    let depth = per_unit.iter().map(Vec::len).max().unwrap_or(0);
    let mut laid: Vec<crate::tensor::Job> = vec![Vec::new(); depth * units];
    for (u, js) in per_unit.into_iter().enumerate() {
        for (r, job) in js.into_iter().enumerate() {
            laid[r * units + u] = job;
        }
    }
    let desc = crate::graph::OpDesc::new("attention_online merge", [partials, out], [out]);
    Ok((laid, desc))
}
