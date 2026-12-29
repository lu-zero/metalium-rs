//! Softmax over rows of a few tiles as one op.

use std::sync::Arc;

use tt_isa::dm::record::TensorRef;
use tt_isa::dm::{record, TILE_SLOT};
use tt_isa::isa::Instruction;

use super::alloc::DramAlloc;
use super::eltwise::Eltwise;
use super::error::{Result, TensorError};
use super::programs::sfpu_group;
use super::reduce::finishing;
use super::work::{share_semaphore_init, Step, Work};
use super::{DramTensor, Elem};

/// The widest row, in tiles, whose plain softmax runs as one op ([`softmax_short_rows`]): a job
/// holds its tile row three times over in L1 (the row, `e` and the result).
pub const SOFTMAX_SHORT_TILES: usize = 8;

static PROBE_SOFTMAX_SHORT_UNZEROED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for gates: [`softmax_short_rows`] leaves its padding as `DIV` left it,
/// though the session still declares it zero (`Session::softmax_short`), so a product along the
/// softmax's columns sums it. **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_softmax_short_unzeroed(on: bool) {
    PROBE_SOFTMAX_SHORT_UNZEROED.store(on, std::sync::atomic::Ordering::Relaxed);
}

static PROBE_SOFTMAX_SHORT_ROWS_SHORT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for gates: [`softmax_short_rows`]' row-limited programs also take a tile row of 5 to 8 live rows, at one 4-row group, one group fewer than its live
/// rows, so its last live rows are left as `Dst` held them. **Results wrong.** Process-wide; never
/// for real work.
#[doc(hidden)]
pub fn probe_softmax_short_rows_short(on: bool) {
    PROBE_SOFTMAX_SHORT_ROWS_SHORT.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether rows of `[rows, cols]` take [`softmax_short_rows`]: 2 to `32 SOFTMAX_SHORT_TILES`
/// columns, any rows.
pub fn softmax_short_fits(rows: usize, cols: usize) -> bool {
    rows > 0 && (2..=32 * SOFTMAX_SHORT_TILES).contains(&cols)
}

/// The zero mask [`softmax_short_rows`] reads for a tile row of `rows` rows of `cols` columns:
/// `[rows, cols]` of `1.0`, its padding zero. Made with zero padding (`Session::metadata`) and kept
/// by the session, one a shape: data, so the programs are every shape's.
pub fn softmax_short_mask_words(rows: usize, cols: usize) -> Vec<u32> {
    vec![1.0f32.to_bits(); rows * cols]
}

/// Burn's plain softmax over each row of `x` (F32 `[rows, cols]`, `ActivationOps::softmax`'s
/// default: the row maximum, `exp(x - max)`, its row sum, the division), as one op, its padding
/// written as zeros (the result claims `Pad::Zero`; `docs/guide/kernel-fusion.md`).
///
/// One job a tile row, on one unit: the mover reads the tile row once, then four kernels run on
/// it where it lies in L1 -- the maximum over columns (the reduction's own programs,
/// `sfpu::reduce::math_programs`, its padding columns masked), `SUB_EXP` by that column, the sum
/// over columns of `e`, and `DIV` of `e` by the sum (the column broadcast's programs,
/// `sfpu::ops::code_for_rows_as`, as `Session::eltwise3_as` builds them) -- and the mover writes
/// the result. Bit for bit [`Session::reduce`], the element-wise ops by their columns, the
/// second reduction and the division as separate ops, with each statistic's tile and `e`
/// packed and unpacked in L1 where the separate ops pack and read them in GDDR (raw FP32, as
/// [`row_statistic_apply`] carries its statistic).
///
/// The only addition: where the tile row has padding (fewer than 32 rows, or a ragged last
/// column tile), a fifth kernel, the stock `MASK_WHERE` (a predicated move of raw words), takes
/// each datum of `DIV`'s result where `masks`' tile row for its rows (`[rows, cols]` of `1.0`,
/// zero padding: [`softmax_short_mask_words`]) is non-zero, and the mask's own `+0.0` elsewhere.
/// The data's bits are `DIV`'s; every padding datum is `+0.0`, where the separate ops left
/// whatever `Dst` held, so a product whose `K` is the columns (a residual mix's `P S`) needs no
/// refill of `P`'s padding. The shape is in the mask, not in a program: every shape of `per` tiles
/// a row runs the same element-wise programs (over whole tiles, the live rows' bits the
/// row-limited programs'), and only the reductions' masked columns specialise a program, as the
/// separate ops' own do; a trace of many shapes keeps fewer programs a unit than the separate ops
/// (`step321`'s footprint check; the per-shape zeroing program it replaced filled a unit's
/// program cache on the card, run `1796861221`).
///
/// `scale`, where given, is attention's `softmax(x * scale)`: a sixth kernel first, `MUL_SCALAR`
/// on the row in L1 (the program `Session::eltwise` builds for it), bit for bit the separate
/// `mul_scalar` whose result the separate ops read back from GDDR.
///
/// `masks`: `[the mask for 32 rows, the mask for the last tile row's rows]`, each where a tile
/// row of that height has padding. Refused unless [`softmax_short_fits`], where a needed mask is
/// missing or of another shape, and where a kernel's programs do not fit.
pub fn softmax_short_rows(
    alloc: &mut DramAlloc,
    x: &DramTensor,
    masks: [Option<&DramTensor>; 2],
    scale: Option<f32>,
) -> Result<Work> {
    use crate::sfpu::kernel::{self as sk, Formats, Operands};
    use crate::sfpu::ops::{code_for_rows_as, kind_sfpu, Broadcast};
    use crate::sfpu::reduce::{self, Axis, ReduceOp};
    x.expect("a short-row softmax", Elem::F32)?;
    if !softmax_short_fits(x.rows, x.cols) {
        return Err(TensorError::Shape(format!(
            "a short-row softmax of [{}, {}]: 2 to {} columns",
            x.rows,
            x.cols,
            32 * SOFTMAX_SHORT_TILES
        )));
    }
    let [rt, per] = x.grid();
    let valid = match x.cols % 32 {
        0 => 32,
        v => v as u32,
    };
    let rows_of = |k: usize| match (k + 1 == rt, x.rows % 32) {
        (true, r) if r != 0 => r,
        _ => 32,
    };
    let unzeroed = PROBE_SOFTMAX_SHORT_UNZEROED.load(std::sync::atomic::Ordering::Relaxed);
    // The mask a tile row of `rows` rows reads, where it has padding.
    let mask_for = |rows: usize| -> Result<Option<TensorRef>> {
        if rows == 32 && valid == 32 {
            return Ok(None);
        }
        let m = masks[usize::from(rows < 32)].ok_or_else(|| {
            TensorError::Shape(format!("a short-row softmax's [{rows}, {}] mask", x.cols))
        })?;
        if [m.rows, m.cols] != [rows, x.cols] || m.elem != Elem::F32 {
            return Err(TensorError::Shape(format!(
                "a short-row softmax's mask is [{}, {}] {:?}, not [{rows}, {}] F32",
                m.rows, m.cols, m.elem, x.cols
            )));
        }
        Ok(Some(m.tensor_ref()))
    };
    let fp32 = Formats::FP32;
    // Whole tiles, whatever the rows: a row-limited program computes its rows bit for bit as the
    // whole-tile one does (`sfpu::ops::row_limited_programs_keep_the_computed_rows`), and the
    // mask writes the padding rows. One program a kind for every shape, where the separate ops
    // build one for each count of live rows (and a joined list's script names each).
    let colwise = |kind: u32| {
        code_for_rows_as(kind, [0.0, 0.0], Broadcast::Col, 32, fp32.out.quantized())
            .ok_or_else(|| TensorError::Shape("no column-broadcast program for a softmax".into()))
    };
    // Every run of an element-wise kernel here is at most the row's tiles.
    let sub_exp = Eltwise {
        kind: kind_sfpu::SUB_EXP,
        scalar: 0.0,
        scalar2: 0.0,
    };
    let div = Eltwise {
        kind: kind_sfpu::DIV,
        ..sub_exp
    };
    let (sub_exp_operands, sub_exp_code) = colwise(sub_exp.kind)?;
    let (div_operands, div_code) = colwise(div.kind)?;
    // The scale, over whole tiles or a tile row's live rows.
    let scaled = |s: f32, rows: u32| {
        code_for_rows_as(
            crate::kind::MUL_SCALAR,
            [s, 0.0],
            Broadcast::None,
            rows,
            fp32.out.quantized(),
        )
        .filter(|(o, _)| *o == Operands::Unary)
        .map(|(_, c)| c)
        .ok_or_else(|| TensorError::Shape("no MUL_SCALAR program for a softmax".into()))
    };
    let scale_code = scale.map(|s| scaled(s, 32)).transpose()?;
    // A tile row with padding rows (masked) computes its live rows only,
    // rounded up to the SFPU's 4-row group, in its element-wise kernels: the scale, `SUB_EXP` and
    // `DIV` by their row-limited programs (`sfpu::ops::row_limited_programs_keep_the_computed_rows`).
    // The padding rows' results are left as `Dst` held them and `MASK_WHERE`, whole-tile, writes
    // them `+0.0` as before: the result's bits are unchanged. The reductions keep their
    // whole-tile programs: theirs depend on the columns, so a row-limited twin is a program a
    // column count (step321's footprint gate), where the element-wise ones are one a kind.
    //
    // Only a tile row of one group (1 to 4 live rows: a decode step's 1 to 3 queries) is limited;
    // more rows run the whole-tile programs. A limit for every group count put a program a kind,
    // group and column count in a prefill chunk's trace: its fullest unit's program cache went
    // from 217,716 to 237,488 of 245,760 bytes (runs `1797181578`, `1797181817`).
    let limited = |rows: usize| -> Option<u32> {
        let short = PROBE_SOFTMAX_SHORT_ROWS_SHORT.load(std::sync::atomic::Ordering::Relaxed);
        let most = if short { 8 } else { 4 };
        (rows <= most).then_some(4)
    };
    type RowPrograms = (
        crate::code::Code,
        crate::code::Code,
        Option<crate::code::Code>,
    );
    let programs_for = |limit: u32| -> Result<RowPrograms> {
        let rowwise = |kind: u32, operands: Operands| {
            code_for_rows_as(
                kind,
                [0.0, 0.0],
                Broadcast::Col,
                limit,
                fp32.out.quantized(),
            )
            .filter(|(o, _)| *o == operands)
            .map(|(_, c)| c)
            .ok_or_else(|| TensorError::Shape("no row-limited program for a softmax".into()))
        };
        Ok((
            rowwise(sub_exp.kind, sub_exp_operands)?,
            rowwise(div.kind, div_operands)?,
            scale.map(|s| scaled(s, limit)).transpose()?,
        ))
    };
    // The mask's move over whole tiles: every row, the padding's included.
    let (where_operands, where_code) = code_for_rows_as(
        kind_sfpu::MASK_WHERE,
        [0.0, 0.0],
        Broadcast::None,
        32,
        fp32.out.quantized(),
    )
    .filter(|(o, _)| *o == Operands::Ternary)
    .ok_or_else(|| TensorError::Shape("no MASK_WHERE program for a softmax".into()))?;
    let mut group = sfpu_group(sub_exp, Broadcast::Col, sub_exp_operands, false, fp32)
        .min(sfpu_group(div, Broadcast::Col, div_operands, false, fp32));
    if let Some(s) = scale {
        let mul = Eltwise {
            kind: crate::kind::MUL_SCALAR,
            scalar: s,
            scalar2: 0.0,
        };
        group = group.min(sfpu_group(
            mul,
            Broadcast::None,
            Operands::Unary,
            false,
            fp32,
        ));
    }
    if group < per {
        return Err(TensorError::Shape(format!(
            "a short-row softmax of {per} tiles a row: element-wise runs take {group}"
        )));
    }
    let (inputs_max, _) = reduce::math_programs(ReduceOp::Max, Axis::Cols, per, valid);
    let (inputs_sum, _) = reduce::math_programs(ReduceOp::Sum, Axis::Cols, per, valid);
    let fin_max = finishing(ReduceOp::Max, Axis::Cols, None).expect("a plain fold");
    let fin_sum = finishing(ReduceOp::Sum, Axis::Cols, None).expect("a plain fold");
    // The slots: the same for every shape of `per` tiles a row.
    let req = {
        let mut req = crate::l1::Requirements::new(1);
        let align = tt_isa::dram::ALIGN;
        let slots = |n: usize| n as u64 * TILE_SLOT;
        req.scratch("softmax row", slots(per), align, 0..1);
        req.scratch("softmax maximum", slots(1), align, 0..1);
        req.scratch("softmax e", slots(per), align, 0..1);
        req.scratch("softmax sum", slots(1), align, 0..1);
        req.scratch("softmax mask", slots(per), align, 0..1);
        req.scratch("softmax out", slots(per), align, 0..1);
        Arc::new(req)
    };
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let l1 = crate::l1::Placed::new(req, plan, 0);
    let [row_at, max_at, e_at, sum_at, mask_at, out_at] = [
        "softmax row",
        "softmax maximum",
        "softmax e",
        "softmax sum",
        "softmax mask",
        "softmax out",
    ]
    .map(|n| l1.addr(n));
    let planned_reduce =
        reduce::plan_layout(1, per).map_err(|e| TensorError::Shape(e.to_string()))?;
    let reduction = |inputs: &[Vec<Instruction>], fin: &[Instruction], from: u64, to: u64| {
        let layout = reduce::Layout {
            in_at: from,
            out_at: to,
            ..planned_reduce.clone()
        };
        let (roles, loops) = reduce::roles_code(&layout, inputs, fin);
        Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        }
    };
    // An element-wise kernel over the row's tiles.
    let kernel = |operands: Operands,
                  code: &crate::code::Code,
                  b: Option<(u64, bool)>,
                  c_at: Option<u64>,
                  a_at: u64,
                  to: u64| {
        let planned =
            sk::plan_layout(per, operands).map_err(|e| TensorError::Shape(e.to_string()))?;
        let layout = sk::Layout {
            tiles: per,
            a_at,
            b_at: b.map(|b| b.0),
            b_once: b.is_some_and(|b| b.1),
            b_per: None,
            c_at,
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
    let out = DramTensor::alloc_elem(alloc, x.rows, x.cols, Elem::F32)?;
    let (rx, ro) = (x.tensor_ref(), out.tensor_ref());
    let empty = |what: &'static str| Step::List {
        what,
        entries: Vec::new(),
    };
    let read_run = |r: &TensorRef, first: usize, at: u64| {
        [
            [
                record::READ_RUN,
                first as u32,
                per as u32,
                at as u32,
                0,
                per as u32,
                0,
                0,
            ],
            r.encode()[0],
            r.encode()[1],
        ]
    };
    let mut jobs = Vec::with_capacity(rt);
    for k in 0..rt {
        let mask = mask_for(rows_of(k))?.filter(|_| !unzeroed);
        // Row-limited programs only where the mask writes the padding rows.
        let row_programs = match limited(rows_of(k)).filter(|_| mask.is_some()) {
            Some(limit) => Some(programs_for(limit)?),
            None => None,
        };
        let (sub_exp_code, div_code, scale_code) = match &row_programs {
            Some((se, d, sc)) => (se, d, sc.as_ref()),
            None => (&sub_exp_code, &div_code, scale_code.as_ref()),
        };
        let mut gather = read_run(&rx, k * per, row_at).to_vec();
        if let Some(m) = &mask {
            gather.extend(read_run(m, 0, mask_at));
        }
        let scatter = vec![
            [
                record::WRITE_RUN,
                (k * per) as u32,
                per as u32,
                out_at as u32,
                0,
                0,
                0,
                0,
            ],
            ro.encode()[0],
            ro.encode()[1],
        ];
        let mut job = vec![Step::List {
            what: "softmax row gather",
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
        // Scaled, `x * scale` goes to the `e` slot and `e` to the row's: the slots swap.
        let (x_at, e_at) = match scale_code {
            Some(code) => {
                then(
                    &mut job,
                    kernel(Operands::Unary, code, None, None, row_at, e_at)?,
                    "softmax scale",
                );
                (e_at, row_at)
            }
            None => (row_at, e_at),
        };
        // `DIV` writes the result, or (masked) into `x`'s slot, `x` read by then.
        let divided_at = if mask.is_some() { x_at } else { out_at };
        then(
            &mut job,
            reduction(&inputs_max, &fin_max, x_at, max_at),
            "softmax maximum",
        );
        then(
            &mut job,
            kernel(
                sub_exp_operands,
                sub_exp_code,
                Some((max_at, true)),
                None,
                x_at,
                e_at,
            )?,
            "softmax sub_exp",
        );
        then(
            &mut job,
            reduction(&inputs_sum, &fin_sum, e_at, sum_at),
            "softmax sum",
        );
        then(
            &mut job,
            kernel(
                div_operands,
                div_code,
                Some((sum_at, true)),
                None,
                e_at,
                divided_at,
            )?,
            "softmax div",
        );
        if mask.is_some() {
            // `MASK_WHERE(A, B, C)`: `A`, or `C` where `B` is non-zero; `A` and `B` the mask.
            then(
                &mut job,
                kernel(
                    where_operands,
                    &where_code,
                    Some((mask_at, false)),
                    Some(divided_at),
                    mask_at,
                    out_at,
                )?,
                "softmax masked",
            );
        }
        job.push(Step::List {
            what: "softmax row scatter",
            entries: scatter,
        });
        share_semaphore_init(&mut job);
        jobs.push(job);
    }
    let desc = crate::graph::OpDesc::new(
        "softmax_short_rows",
        [x].into_iter().chain(masks.into_iter().flatten()),
        [&out],
    );
    Ok(Work { out, jobs, desc })
}
