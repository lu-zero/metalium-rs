//! Attention for a few query rows a head, one job a head or several: a decode step's.

use tt_isa::dm::{op, record, TILE_DATA, TILE_SLOT};

use super::kernels::kernels;
use super::plan::{
    deal, fits_with, gather_entries, items_per_job, job_units, kv_route, plan_slots, slot_at,
};
use super::probe::{
    probe_runs, PROBE_HEADS_A_JOB, PROBE_SKIP_GATHERS, PROBE_SKIP_MASK, PROBE_STAGES,
};
use super::{shape_error, Item, Placement, Sinks, Softmax};
use crate::matmul::{Fidelity, SrcRoute};
use crate::tensor::{block_ref, DramAlloc, DramTensor, Elem, Result, Step, Work};

/// `softmax(scale q_i K_i^T, masked) V_i` for each key/value head `i` of `items`, as one op:
/// `q_i` is `[m, d]`, `K_i` `[l, d]`, `V_i` `[l, dv]`, `mask` the `[1, l]` positions not
/// attended (`true`), the same for every row. The result is `place.out`, each head's output rows
/// where `place` puts them ([`Placement`]; [`Placement::stacked`] makes the `[1, items.len() m dv]`
/// row, the `[items.len() m, dv]` stack of the heads' rows in row-major order, which is the row a
/// projection after attention reads); its padding is undefined. `twin`, if given for a result of
/// one row (`[cols / 32, 32]`), receives the row packed (`tensor::pack_row`'s layout), as an
/// element-wise op's packed twin.
///
/// The placement moves bytes only: each head's query rows are read into rows `0..m` of its `A`
/// slots, and its output rows written from rows `0..m` of its result, wherever they lie, so every
/// placement computes the same bits.
///
/// The heads are dealt in jobs for `units` units: one job a unit, each of up to
/// [`items_per_job`] heads in order, more jobs where a unit's heads would not fit one.
///
/// Refused unless [`fits_as`] holds for every head, and for F32 queries on the TF32 route. The keys
/// and values are F32, or BF16 (a BF16 KV cache) read as they lie: their products those of the
/// widened keys and values, bit for bit (`SrcRoute::Edges`), the keys' transpose the unpacker's
/// (`unpack_b` must be on).
///
/// [`fits_as`]: super::fits_as
#[allow(clippy::too_many_arguments)]
pub fn attention_rows(
    alloc: &mut DramAlloc,
    q: &DramTensor,
    k: &DramTensor,
    v: &DramTensor,
    mask: &DramTensor,
    items: &[Item],
    place: Placement,
    [m, d, l, dv]: [usize; 4],
    scale: f32,
    route: SrcRoute,
    fidelity: Fidelity,
    unpack_b: bool,
    twin: Option<&DramTensor>,
    units: usize,
    sinks: Option<Sinks<'_>>,
) -> Result<Work> {
    attention_rows_into(
        alloc,
        q,
        k,
        v,
        mask,
        items,
        place,
        [m, d, l, dv],
        scale,
        route,
        fidelity,
        unpack_b,
        twin,
        units,
        sinks,
        None,
    )
}

/// [`attention_rows`] with its result written into `into` where given (a tensor the caller holds,
/// of `place.out`'s dims, F32): only the items' output rows are written, the rest of `into` left
/// as it is. Tensor parallelism runs each card's key/value heads into its columns of one
/// whole-width context this way (`docs/guide/multi-card.md`). The work's `out` then
/// owns none of `into`'s slots; no twin is made.
#[allow(clippy::too_many_arguments)]
pub fn attention_rows_into(
    alloc: &mut DramAlloc,
    q: &DramTensor,
    k: &DramTensor,
    v: &DramTensor,
    mask: &DramTensor,
    items: &[Item],
    place: Placement,
    [m, d, l, dv]: [usize; 4],
    scale: f32,
    route: SrcRoute,
    fidelity: Fidelity,
    unpack_b: bool,
    twin: Option<&DramTensor>,
    units: usize,
    sinks: Option<Sinks<'_>>,
    into: Option<&DramTensor>,
) -> Result<Work> {
    q.expect("attention rows' queries", Elem::F32)?;
    let softmax = match sinks {
        None => Softmax::Clamped,
        Some(x) => {
            x.bias.expect("attention rows' bias", Elem::F32)?;
            x.sink.expect("attention rows' sink logits", Elem::F32)?;
            if [x.bias.rows, x.bias.cols] != [q.rows, l]
                || ![[q.rows, 1], [1, q.rows]].contains(&[x.sink.rows, x.sink.cols])
            {
                return Err(shape_error(format!(
                    "a [{}, {}] bias and [{}, {}] sinks for [{}, {}] queries over {l} positions",
                    x.bias.rows, x.bias.cols, x.sink.rows, x.sink.cols, q.rows, q.cols
                )));
            }
            // The bias's and sinks' rows are the queries' rows: each head's rows down `q`, from
            // its column 0.
            if place.q_step != [1, 0] || items.iter().any(|item| item.q[1] != 0) {
                return Err(shape_error(format!(
                    "a bias and sinks for query rows a step of {:?} apart",
                    place.q_step
                )));
            }
            Softmax::BiasSink
        }
    };
    v.expect("attention rows' values", k.elem)?;
    mask.expect("attention rows' mask", Elem::Bool)?;
    if route != SrcRoute::Tf32FromFp32 {
        return Err(shape_error(format!("route {route:?}")));
    }
    let route = kv_route(k.elem)
        .ok_or_else(|| shape_error(format!("keys and values of {:?}: F32 or BF16", k.elem)))?;
    let packed = route.packed_b().is_some();
    // The mover transposes FP32 datums alone: BF16 keys are transposed by the unpacker.
    if packed && !unpack_b {
        return Err(shape_error(
            "BF16 keys are read transposed by the unpacker, which is off",
        ));
    }
    let b_format = match route.packed_b() {
        Some(format) => record::gather_b_format(format.l1())
            .ok_or_else(|| shape_error(format!("no gather reads a {format:?} `B`")))?,
        None => 0,
    };
    if items.is_empty() {
        return Err(shape_error("no heads"));
    }
    if (mask.rows, mask.cols) != (1, l) {
        return Err(shape_error(format!(
            "a [{}, {}] mask for {l} positions",
            mask.rows, mask.cols
        )));
    }
    let [kt, nt, dvt] = [d / 32, l / 32, dv / 32];
    let row_at =
        |at: [usize; 2], step: [usize; 2], r: usize| [at[0] + r * step[0], at[1] + r * step[1]];
    // Every output row inside the result, on whole tiles of columns, and no two overlapping: the
    // jobs write them concurrently.
    let [out_rows, out_cols] = place.out;
    let mut written: Vec<[usize; 2]> = items
        .iter()
        .flat_map(|item| (0..m).map(move |r| row_at(item.o, place.o_step, r)))
        .collect();
    written.sort_unstable();
    if let Some([or, oc]) = written
        .iter()
        .copied()
        .find(|&[or, oc]| or >= out_rows || oc % 32 != 0 || oc + dv > out_cols)
    {
        return Err(shape_error(format!(
            "an output row at [{or}, {oc}] of [{out_rows}, {out_cols}]"
        )));
    }
    if let Some(w) = written
        .windows(2)
        .find(|w| w[0][0] == w[1][0] && w[0][1] + dv > w[1][1])
    {
        return Err(shape_error(format!(
            "output rows at {:?} and {:?} overlap",
            w[0], w[1]
        )));
    }
    let out = match into {
        Some(t) => {
            if [t.rows, t.cols] != [out_rows, out_cols] || t.elem != Elem::F32 || twin.is_some() {
                return Err(shape_error(format!(
                    "attention rows' [{out_rows}, {out_cols}] F32 result into a [{}, {}] {:?} \
                     tensor{}",
                    t.rows,
                    t.cols,
                    t.elem,
                    if twin.is_some() { " with a twin" } else { "" }
                )));
            }
            t.alias()
        }
        None => DramTensor::alloc(alloc, out_rows, out_cols)?,
    };
    if let Some(t) = twin {
        if out_rows != 1 || (t.rows, t.cols) != (out_cols / 32, 32) {
            return Err(shape_error(format!(
                "a twin [{}, {}] for a result of [{out_rows}, {out_cols}]",
                t.rows, t.cols
            )));
        }
    }
    // A bias and sinks are the whole row's: no split of its positions.
    let runs = if sinks.is_some() { 1 } else { probe_runs(l) };
    let (l, nt) = (l / runs, nt / runs);
    // Each run of positions (`probe_split`) of each head, dealt in jobs of up to `per_job` heads:
    // one a unit while there is a head for each, more if a unit's would not fit one job.
    let heads: Vec<(usize, Item)> = (0..runs)
        .flat_map(|run| {
            items.iter().enumerate().map(move |(i, item)| {
                (
                    i,
                    Item {
                        k: [item.k[0] + run * l, item.k[1]],
                        v: [item.v[0] + run * l, item.v[1]],
                        ..*item
                    },
                )
            })
        })
        .collect();
    let per_job = if runs > 1 || sinks.is_some() {
        1
    } else {
        let cap = PROBE_HEADS_A_JOB.load(std::sync::atomic::Ordering::Relaxed);
        let fits = items_per_job([m, d, l, dv], k.elem).max(1);
        if cap == 0 {
            fits
        } else {
            fits.min(cap)
        }
    };
    let jobs = {
        let rmask = mask.tensor_ref();
        let rq = q.tensor_ref().encode();
        let deal = deal(heads.len(), units, per_job);
        // Job `j` runs on unit `j % spread`, its jobs in order: the first `spread` are each unit's
        // first, and only they read the mask. A unit's later jobs find it in the same slot (the
        // arena's base, `plan_slots`), which no job writes: the same bytes in the same place, so
        // the same bits, and `nt` tiles a unit rather than a job (attention's read rate,
        // `docs/guide/attention.md`: ~40 MB a layer at batch 32's Step(512)).
        let spread = job_units(units, deal.len());
        let mut jobs = Vec::with_capacity(deal.len());
        for (j, job) in deal.into_iter().enumerate() {
            let job_heads: Vec<(usize, Item)> = job.iter().map(|&h| heads[h]).collect();
            let g = job_heads.len();
            let at = plan_slots([kt, nt, dvt], g, route.b_slot(), softmax)
                .ok_or_else(|| shape_error("the job does not fit L1"))?;
            let steps = kernels(
                [kt, nt, dvt],
                g,
                m,
                scale,
                route,
                fidelity,
                unpack_b,
                softmax,
            )?;
            let gather_flags = |a_t: bool, b_t: bool, kk: usize| {
                u32::from(a_t) | u32::from(b_t) << 1 | (kk as u32) << 8
            };
            let mut gather = Vec::with_capacity(gather_entries(g, m, kt));
            let mut values = Vec::with_capacity(5 * g);
            let mut writes = Vec::with_capacity(4 * m * dvt * g);
            for (p, &(i, item)) in job_heads.iter().enumerate() {
                // Each query row on its own: any row of its tile.
                let rows_q: Vec<[usize; 2]> =
                    (0..m).map(|r| row_at(item.q, place.q_step, r)).collect();
                if !fits_with([m, d, l, dv], 0, k.elem, softmax)
                    || rows_q
                        .iter()
                        .any(|&[qr, qc]| qr >= q.rows || qc % 32 != 0 || qc + d > q.cols)
                {
                    return Err(shape_error(format!(
                        "head {i}'s [{m}, {d}] query rows at {:?} (a step of {:?}) of [{}, {}]",
                        item.q, place.q_step, q.rows, q.cols
                    )));
                }
                let rk = block_ref(k, item.k, [l, d], "a head's keys")?;
                let rv = block_ref(v, item.v, [l, dv], "a head's values")?;
                let q_at = slot_at(at.q, p * kt);
                let k_at = at.k + (p * kt * nt) as u64 * route.b_slot();
                let t_at = slot_at(at.t, p * nt);
                let v_at = at.v + (p * nt * dvt) as u64 * route.b_slot();
                let o_at = slot_at(at.o, p * dvt);
                // The head's query rows into rows `0..m` of its `A` slots, two 64-byte face rows
                // a row and `K` tile, wherever they sit in `q`: every head then computes only its
                // own rows (a product's output row is its `A` row's alone).
                for (r, &[qr, qc]) in rows_q.iter().enumerate() {
                    let rr = (qr % 32) as u64;
                    for kk in 0..kt {
                        let src = q.tile(qr / 32, qc / 32 + kk);
                        for half in 0..2u64 {
                            gather.push([
                                op::READ,
                                src.channel().index() as u32,
                                ((r + kk) % tt_isa::dram::PORTS as usize) as u32,
                                (src.offset()
                                    + TILE_DATA
                                    + (2 * (rr / 16) + half) * 1024
                                    + (rr % 16) * 64) as u32,
                                (q_at
                                    + kk as u64 * TILE_SLOT
                                    + TILE_DATA
                                    + (2 * (r as u64 / 16) + half) * 1024
                                    + (r as u64 % 16) * 64) as u32,
                                64,
                                0,
                                0,
                            ]);
                        }
                    }
                }
                // A bias and sinks (one head a job): the head's rows of each, as its query rows
                // (rows `0..m` of their slots, two 64-byte face rows a row and tile; the sinks'
                // column 0 is the left face).
                if let Some(x) = sinks {
                    let face =
                        |t: &DramTensor, row: usize, col: usize, r: u64, half: u64, at: u64| {
                            let src = t.tile(row / 32, col);
                            let rr = (row % 32) as u64;
                            [
                                op::READ,
                                src.channel().index() as u32,
                                ((r + half) % tt_isa::dram::PORTS as u64) as u32,
                                (src.offset()
                                    + TILE_DATA
                                    + (2 * (rr / 16) + half) * 1024
                                    + (rr % 16) * 64) as u32,
                                (at + TILE_DATA + (2 * (r / 16) + half) * 1024 + (r % 16) * 64)
                                    as u32,
                                64,
                                0,
                                0,
                            ]
                        };
                    let as_row = x.sink.rows == 1 && q.rows > 1;
                    for (r, &[qr, _]) in rows_q.iter().enumerate() {
                        let r = r as u64;
                        for j in 0..nt {
                            for half in 0..2 {
                                gather.push(face(x.bias, qr, j, r, half, slot_at(at.bias, j)));
                            }
                        }
                        if !as_row {
                            gather.push(face(x.sink, qr, 0, r, 0, at.sink));
                            continue;
                        }
                        // A row: the 64-byte face row holding column `qr` into `lt` (free until
                        // the comparison), then that word into column 0 of row `r`.
                        let src = x.sink.tile(0, qr / 32);
                        let c = (qr % 32) as u64;
                        let staged = at.lt + TILE_DATA + r * 64;
                        gather.push([
                            op::READ,
                            src.channel().index() as u32,
                            (r % tt_isa::dram::PORTS as u64) as u32,
                            (src.offset() + TILE_DATA + (c / 16) * 1024) as u32,
                            staged as u32,
                            64,
                            0,
                            0,
                        ]);
                        gather.push([
                            op::COPY_WORDS,
                            (staged + (c % 16) * 4) as u32,
                            (at.sink + TILE_DATA + 4 * tt_isa::dm::face_index(r as usize, 0) as u64)
                                as u32,
                            1,
                            4,
                            4,
                            0,
                            0,
                        ]);
                    }
                }
                // The keys: `B` of the first product, its `A` already in L1.
                gather.extend([
                    [
                        record::GATHER,
                        gather_flags(false, true, kt)
                            | record::GATHER_A_RESIDENT
                            | b_format
                            | if unpack_b {
                                record::GATHER_B_UNPACK_TRANSPOSE
                            } else {
                                0
                            },
                        q_at as u32,
                        k_at as u32,
                        0,
                        1,
                        0,
                        nt as u32,
                    ],
                    // `A` is resident, so its reference is not read; it is the queries' (FP32),
                    // which agrees with `A`'s slot where the keys' (BF16) would not.
                    rq[0],
                    rq[1],
                    rk.encode()[0],
                    rk.encode()[1],
                ]);
                // The values: `B` of the last product, its `A` (`P`) already in L1.
                values.extend([
                    [
                        record::GATHER,
                        gather_flags(false, false, nt) | record::GATHER_A_RESIDENT | b_format,
                        t_at as u32,
                        v_at as u32,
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
                // Each of the head's rows into its place in the result: row `or`, tile column
                // `oc / 32 + j`, two 64-byte face rows a tile; and into the twin of a one-row
                // result, if there is one, as `tensor::pack_row` lays the row out (tile `kk`'s
                // data row its row `kk`).
                let face_row =
                    |r: u64, half: u64| TILE_DATA + (2 * (r / 16) + half) * 1024 + (r % 16) * 64;
                for r in 0..m {
                    let [or, oc] = row_at(item.o, place.o_step, r);
                    for j in 0..dvt {
                        let kk = oc / 32 + j;
                        let src = o_at + j as u64 * TILE_SLOT;
                        let mut targets = vec![(out.tile(or / 32, kk), (or % 32) as u64)];
                        if let Some(twin) = twin {
                            targets.push((twin.tile(kk / 32, 0), (kk % 32) as u64));
                        }
                        for (dst, dr) in targets {
                            for half in 0..2u64 {
                                writes.push([
                                    op::WRITE,
                                    dst.channel().index() as u32,
                                    0,
                                    (dst.offset() + face_row(dr, half)) as u32,
                                    (src + face_row(r as u64, half)) as u32,
                                    64,
                                    0,
                                    0,
                                ]);
                            }
                        }
                    }
                }
            }
            // The mask, the same row for every head, once a unit: in its first job, between the
            // keys and the values, where a job of one head has always read it.
            if j < spread && !PROBE_SKIP_MASK.load(std::sync::atomic::Ordering::Relaxed) {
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
            gather.extend(values);
            if PROBE_SKIP_GATHERS.load(std::sync::atomic::Ordering::Relaxed) {
                gather.clear();
            }
            let stages = PROBE_STAGES.load(std::sync::atomic::Ordering::Relaxed);
            let steps: Vec<&Step> = steps
                .iter()
                .enumerate()
                .filter(|(s, _)| stages >> s & 1 != 0)
                .map(|(_, k)| k)
                .collect();
            let last = steps.len() - 1;
            let mut job = Vec::with_capacity(3 * steps.len());
            for (s, &kernel) in steps.iter().enumerate() {
                job.push(Step::List {
                    what: "attention rows gather",
                    entries: if s == 0 {
                        std::mem::take(&mut gather)
                    } else {
                        Vec::new()
                    },
                });
                job.push(kernel.clone());
                job.push(Step::List {
                    what: "attention rows scatter",
                    entries: if s == last {
                        std::mem::take(&mut writes)
                    } else {
                        Vec::new()
                    },
                });
            }
            crate::tensor::share_semaphore_init(&mut job);
            jobs.push(job);
        }
        jobs
    };
    Ok(Work {
        desc: crate::graph::OpDesc::new(
            "attention_rows",
            [q, k, v, mask]
                .into_iter()
                .chain(sinks.iter().flat_map(|x| [x.bias, x.sink])),
            [&out].into_iter().chain(twin),
        ),
        out,
        jobs,
    })
}
