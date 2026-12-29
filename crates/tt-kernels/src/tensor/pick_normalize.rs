//! The scores an index picks from each row, normalised as one op.

use std::sync::Arc;

use tt_isa::dm::{record, TILE_SLOT};

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::reduce::finishing;
use super::work::{share_semaphore_init, Job, Step, Work};
use super::{DramTensor, Elem};

/// Most source tiles a row [`pick_normalize_rows`] takes: a router's scores over its experts
/// (Inkling's 128, four tiles), its list a few entries a tile and an index.
pub const PICK_NORMALIZE_TILES: usize = 16;

/// Whether [`pick_normalize_rows`] takes `k` picks a row of a `[rows, cols]` input: 2 to
/// `index::PICK_MANY_MAX` picks, up to [`PICK_NORMALIZE_TILES`] tiles a row, any rows.
pub fn pick_normalize_fits(rows: usize, cols: usize, k: usize) -> bool {
    rows > 0
        && (1..=32 * PICK_NORMALIZE_TILES).contains(&cols)
        && (2..=crate::index::PICK_MANY_MAX).contains(&k)
}

/// For the gate's negative control: the scale applied to the picks before the division
/// (`(p s) / sum`, a reordering a contract lever might make), not to the quotient.
#[doc(hidden)]
static PROBE_PICK_NORMALIZE_SCALE_FIRST: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// For `step323`'s negative control only: [`PROBE_PICK_NORMALIZE_SCALE_FIRST`].
#[doc(hidden)]
pub fn probe_pick_normalize_scale_first(on: bool) {
    PROBE_PICK_NORMALIZE_SCALE_FIRST.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// A router's weights from its picks (`docs/guide/mixture-of-experts.md`): `p = x[r, ids[r, j]]`,
/// then `p / (sum_j p + eps)`, then that times `scale` -- Burn's `x.gather(1, ids)`, `sum_dim(1)`,
/// `add_scalar(eps)`, the division by that column and `mul_scalar(scale)`, each step optional but
/// the pick, the sum and the division -- as one op. Inkling's router (`tt_models::inkling::route`,
/// both); a softmax router's renormalisation (`tt_models::moe::softmax_routing`, neither).
///
/// One job a tile row, on one unit: the mover picks into one tile where it lies in L1, as
/// [`crate::index::pick_many_jobs`] does but zeroing the output's padding with one `FILL` of it
/// (the separate op's output initialization is a `FILL` and a 1,024-word copy), then the
/// reduction's own programs (`sfpu::reduce::math_programs`, columns past `k` masked), `ADD_SCALAR`,
/// `DIV` by that column and `MUL_SCALAR` run on it in L1 (the programs `Session::eltwise` builds,
/// over whole tiles), and the mover writes the result. Bit for bit the separate ops, each
/// intermediate tile packed and unpacked raw FP32 in L1 where they pack and read it in GDDR. The
/// result's padding is what the kernels left (`Pad::Undefined`, as the separate ops leave it).
///
/// Refused unless [`pick_normalize_fits`] with `ids` `[rows, k]` I32 and `x` F32, and where a
/// kernel's program does not exist.
pub fn pick_normalize_rows(
    alloc: &mut DramAlloc,
    x: &DramTensor,
    ids: &DramTensor,
    eps: Option<f32>,
    scale: Option<f32>,
) -> Result<Work> {
    pick_normalize_check(x, ids)?;
    let out = DramTensor::alloc_elem(alloc, x.rows, ids.cols, Elem::F32)?;
    let jobs = pick_normalize_jobs(x, ids, &out, eps, scale, None, crate::l1::arena())?;
    let desc = crate::graph::OpDesc::new("pick_normalize_rows", [x, ids], [&out]);
    Ok(Work { out, jobs, desc })
}

fn pick_normalize_check(x: &DramTensor, ids: &DramTensor) -> Result<()> {
    x.expect("a pick's normalisation", Elem::F32)?;
    ids.expect("a pick's normalisation indices", Elem::I32)?;
    let k = ids.cols;
    if !pick_normalize_fits(x.rows, x.cols, k) || ids.rows != x.rows {
        return Err(TensorError::Shape(format!(
            "a pick's normalisation of [{}, {}] by [{}, {k}] indices: 2 to {} picks a row, up to \
             {} columns",
            x.rows,
            x.cols,
            ids.rows,
            crate::index::PICK_MANY_MAX,
            32 * PICK_NORMALIZE_TILES
        )));
    }
    Ok(())
}

/// [`pick_normalize_rows`]' jobs, writing `out`, their slots planned in `arena`. With `from`
/// (`[indices, source]`, L1 slots this unit's job filled before them, one tile row): the indices'
/// tile and `x`'s tiles (from `source`, consecutive slots) are already in L1, and nothing is read.
pub(super) fn pick_normalize_jobs(
    x: &DramTensor,
    ids: &DramTensor,
    out: &DramTensor,
    eps: Option<f32>,
    scale: Option<f32>,
    from: Option<[u64; 2]>,
    arena: tt_isa::l1::Region,
) -> Result<Vec<Job>> {
    use crate::sfpu::kernel::{self as sk, Formats, Operands};
    use crate::sfpu::ops::{code_for_rows_as, kind_sfpu, Broadcast};
    use crate::sfpu::reduce::{self, Axis, ReduceOp};
    use tt_isa::dm::{fill, op};
    pick_normalize_check(x, ids)?;
    let k = ids.cols;
    let scale_first = PROBE_PICK_NORMALIZE_SCALE_FIRST.load(std::sync::atomic::Ordering::Relaxed);
    let [rt, tiles] = x.grid();
    let fp32 = Formats::FP32;
    let program = |kind: u32, s: f32, bcast: Broadcast| {
        code_for_rows_as(kind, [s, 0.0], bcast, 32, fp32.out.quantized())
            .ok_or_else(|| TensorError::Shape(format!("no program for a pick's {kind:#x}")))
    };
    let (div_operands, div_code) = program(kind_sfpu::DIV, 0.0, Broadcast::Col)?;
    let add = eps
        .map(|s| program(crate::kind::ADD_SCALAR, s, Broadcast::None))
        .transpose()?;
    let mul = scale
        .map(|s| program(crate::kind::MUL_SCALAR, s, Broadcast::None))
        .transpose()?;
    let valid = k as u32;
    let (inputs_sum, _) = reduce::math_programs(ReduceOp::Sum, Axis::Cols, 1, valid);
    let fin_sum = finishing(ReduceOp::Sum, Axis::Cols, None).expect("a plain fold");
    let req = {
        let mut req = crate::l1::Requirements::new(1);
        let align = tt_isa::dram::ALIGN;
        req.scratch("pick indices", TILE_SLOT, align, 0..1);
        req.scratch(
            "pick source",
            PICK_SOURCE_TILES as u64 * TILE_SLOT,
            align,
            0..1,
        );
        for name in [
            "picks",
            "pick sum",
            "pick denominator",
            "pick quotient",
            "pick out",
        ] {
            req.scratch(name, TILE_SLOT, align, 0..1);
        }
        Arc::new(req)
    };
    let plan = req
        .plan(arena)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let l1 = crate::l1::Placed::new(req, plan, 0);
    let [idx_at, src_at, picks_at, sum_at, den_at, quo_at, out_at] = [
        "pick indices",
        "pick source",
        "picks",
        "pick sum",
        "pick denominator",
        "pick quotient",
        "pick out",
    ]
    .map(|n| l1.addr(n));
    let planned_reduce =
        reduce::plan_layout(1, 1).map_err(|e| TensorError::Shape(e.to_string()))?;
    let reduction = |from: u64, to: u64| {
        let layout = reduce::Layout {
            in_at: from,
            out_at: to,
            ..planned_reduce.clone()
        };
        let (roles, loops) = reduce::roles_code(&layout, &inputs_sum, &fin_sum);
        Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        }
    };
    // An element-wise kernel over one tile: `b` a column held once, for a binary one.
    let kernel = |operands: Operands, code: &crate::code::Code, b: Option<u64>, a_at, to| {
        let planned =
            sk::plan_layout(1, operands).map_err(|e| TensorError::Shape(e.to_string()))?;
        let layout = sk::Layout {
            tiles: 1,
            a_at,
            b_at: b,
            b_once: b.is_some(),
            b_per: None,
            c_at: None,
            out_at: to,
            sems: planned.sems,
            init: planned.init,
        };
        let (roles, loops) = sk::roles_code_as(&layout, operands, code, fp32);
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        })
    };
    let empty = |what: &'static str| Step::List {
        what,
        entries: Vec::new(),
    };
    let read = |range: tt_isa::dram::DramRange, at: u64| {
        [
            op::READ,
            range.channel().index() as u32,
            0,
            range.offset() as u32,
            at as u32,
            range.len() as u32,
            0,
            0,
        ]
    };
    if from.is_some() && rt != 1 {
        return Err(TensorError::Shape(format!(
            "a pick from L1 of [{}, {}]: one tile row",
            x.rows, x.cols
        )));
    }
    let idx_at = from.map_or(idx_at, |[i, _]| i);
    let ro = out.tensor_ref();
    let mut jobs = Vec::with_capacity(rt);
    for r in 0..rt {
        let rows = match (r + 1 == rt, x.rows % 32) {
            (true, v) if v != 0 => v,
            _ => 32,
        };
        let mut gather = Vec::new();
        if from.is_none() {
            gather.push(read(ids.tile(r, 0), idx_at));
        }
        gather.extend([
            // Every datum but the picks' `[rows, k]`, which the picks write.
            [
                op::FILL,
                0,
                fill::param(rows as u32, k as u32),
                picks_at as u32,
                0,
                0,
                0,
                0,
            ],
        ]);
        // Each group of up to `PICK_SOURCE_TILES` source tiles, consecutive in L1, one pick of
        // all `k` index columns into the picks' same columns (`op::INDEX_PICK`).
        for t0 in (0..tiles).step_by(PICK_SOURCE_TILES) {
            let n = (tiles - t0).min(PICK_SOURCE_TILES);
            let at = match from {
                Some([_, source]) => source + t0 as u64 * TILE_SLOT,
                None => {
                    for t in 0..n {
                        gather.push(read(x.tile(r, t0 + t), src_at + t as u64 * TILE_SLOT));
                    }
                    src_at
                }
            };
            gather.push([
                op::INDEX_PICK,
                idx_at as u32,
                at as u32,
                picks_at as u32,
                x.cols as u32,
                (t0 * 32) as u32,
                rows as u32,
                tt_isa::dm::index_pick_flags(4, k as u32, n as u32),
            ]);
        }
        let mut job = vec![Step::List {
            what: "pick gather",
            entries: gather,
        }];
        // A block is a list, a kernel and a list (`execution_groups`): two empty lists between
        // kernels, the one closing a block and the one opening the next.
        let then = |job: &mut Vec<Step>, step: Step, what: &'static str| {
            if job.len() > 1 {
                job.push(empty(what));
                job.push(empty(what));
            }
            job.push(step);
        };
        // The probe's reordering scales the picks first (into the quotient's slot).
        let num_at = match (&mul, scale_first) {
            (Some((o, code)), true) => {
                then(
                    &mut job,
                    kernel(*o, code, None, picks_at, quo_at)?,
                    "pick scaled",
                );
                quo_at
            }
            _ => picks_at,
        };
        then(&mut job, reduction(picks_at, sum_at), "pick sum");
        let den = match &add {
            Some((o, code)) => {
                then(
                    &mut job,
                    kernel(*o, code, None, sum_at, den_at)?,
                    "pick eps",
                );
                den_at
            }
            None => sum_at,
        };
        match (&mul, scale_first) {
            (Some((o, code)), false) => {
                let div = kernel(div_operands, &div_code, Some(den), num_at, quo_at)?;
                then(&mut job, div, "pick div");
                then(
                    &mut job,
                    kernel(*o, code, None, quo_at, out_at)?,
                    "pick scale",
                );
            }
            _ => {
                let div = kernel(div_operands, &div_code, Some(den), num_at, out_at)?;
                then(&mut job, div, "pick div");
            }
        }
        job.push(Step::List {
            what: "pick scatter",
            entries: vec![
                [record::WRITE_RUN, r as u32, 1, out_at as u32, 0, 0, 0, 0],
                ro.encode()[0],
                ro.encode()[1],
            ],
        });
        share_semaphore_init(&mut job);
        jobs.push(job);
    }
    Ok(jobs)
}

/// The source tiles one of [`pick_normalize_rows`]' picks reads (`op::INDEX_PICK`'s `tiles`):
/// a `[rows, 256]` row of tiles a pick, its slots 32 KiB of L1.
const PICK_SOURCE_TILES: usize = 8;
