//! Rows divided by, or otherwise given, their own statistic in one op.

use std::sync::Arc;

use tt_isa::dm::record::TensorRef;
use tt_isa::dm::{record, TILE_SLOT};

use super::alloc::DramAlloc;
use super::eltwise::{bf16_result, eltwise_rows, result_elem, Eltwise};
use super::error::{Result, TensorError};
use super::matmul_dram::batched::block_ref;
use super::programs::sfpu_group;
use super::row_statistic::{statistic_roles, StatRoles};
use super::row_twins::packed_twin_writes;
use super::work::{runs, share_semaphore_init, Step, Work};
use super::{DramTensor, Elem};

/// `a / sqrt(mean(a a) + eps)` for a decode row `a` (`[1, K]`) whose packed row (`[K / 32, 32]`,
/// [`pack_row`]) is `packed`: RMSNorm up to its scale, as one op. Each job takes a run of `a`'s
/// tiles and computes the statistic itself from `packed` ([`sfpu_rms_packed`]'s kernel), then
/// divides its tiles by it (`kind_sfpu::DIV`, the column broadcast, one row): bit for bit the
/// statistic op and the `DIV` after it, with no barrier between them and no unit waiting on one
/// that computed the statistic alone. With `gamma` (`[1, K]`), each job then multiplies its tiles
/// by `gamma`'s (`kind::MUL`, the element-wise op's program): bit for bit the norm, then the
/// product by its scale. `twin`, if given, receives the result's packed row. `out` is the result's
/// type: `Elem::BF16` rounds the last kernel's result once in `Dst` and packs it BF16 (its twin
/// too), bit for bit the F32 norm narrowed (`Session::bf16_from_f32`); every value before it stays
/// FP32.
#[allow(clippy::too_many_arguments)]
pub fn rms_divide(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    packed: &DramTensor,
    gamma: Option<&DramTensor>,
    eps: f32,
    units: usize,
    twin: Option<&DramTensor>,
    out: Elem,
) -> Result<Work> {
    use crate::sfpu::kernel::{self as sk, Formats, Operands};
    use crate::sfpu::ops::{code_for_rows_as, kind_sfpu, Broadcast};
    use crate::sfpu::{norm, reduce};
    a.expect("an RMS division", Elem::F32)?;
    let last = match out {
        Elem::F32 => Formats::FP32,
        Elem::BF16 => Formats {
            input: crate::sfpu::kernel::Input::Fp32,
            out: bf16_result(),
        },
        other => {
            return Err(TensorError::Elem {
                op: "an RMS norm's result".into(),
                got: other,
                wants: Elem::F32,
            })
        }
    };
    if let Some(t) = twin {
        t.expect(
            "an RMS norm's packed twin",
            result_elem(kind_sfpu::DIV, last),
        )?;
    }
    // The quotient's formats: the last kernel's without a scale, else FP32.
    let quotient = if gamma.is_some() { Formats::FP32 } else { last };
    packed.expect("a packed RMS statistic", Elem::F32)?;
    let cols = a.cols;
    if a.rows != 1 || cols % 32 != 0 || (packed.rows, packed.cols) != (cols / 32, 32) {
        return Err(TensorError::Shape(format!(
            "an RMS division of [{}, {cols}] by the packed row [{}, {}]",
            a.rows, packed.rows, packed.cols
        )));
    }
    if let Some(g) = gamma {
        g.expect("an RMS norm's scale", Elem::F32)?;
        if (g.rows, g.cols) != (1, cols) {
            return Err(TensorError::Shape(format!(
                "an RMS norm of [1, {cols}] scaled by [{}, {}]",
                g.rows, g.cols
            )));
        }
    }
    let [pt, _] = packed.grid();
    let ct = a.grid()[1];
    let div = Eltwise {
        kind: kind_sfpu::DIV,
        scalar: 0.0,
        scalar2: 0.0,
    };
    // A run's slots: the packed row, the statistic, its tiles of `a` and of the quotient, and
    // with a scale its tiles of `gamma` and of the product.
    let per_tile = if gamma.is_some() { 4 } else { 2 };
    let by_slots =
        ((crate::l1::arena().len() / TILE_SLOT) as usize).saturating_sub(pt + 1) / per_tile;
    let group = sfpu_group(
        div,
        Broadcast::Col,
        Operands::ColBroadcast,
        false,
        crate::sfpu::kernel::Formats::FP32,
    )
    .min(by_slots);
    if group == 0 {
        return Err(TensorError::Shape(format!(
            "an RMS division's packed row of {pt} tiles leaves no slots"
        )));
    }
    let stat_layout = reduce::plan_layout(1, pt).map_err(|e| TensorError::Shape(e.to_string()))?;
    let stat_layout = reduce::Layout {
        in_at: tt_isa::l1::DATA.base,
        out_at: tt_isa::l1::DATA.base + pt as u64 * TILE_SLOT,
        ..stat_layout
    };
    let a_at = stat_layout.out_at + TILE_SLOT;
    let (squares, fin) = norm::math_packed(cols, eps);
    let stat_roles = Arc::new(reduce::roles(&stat_layout, &squares, &fin));
    let (_, code) = code_for_rows_as(
        div.kind,
        [0.0, 0.0],
        Broadcast::Col,
        eltwise_rows(div.kind, 1),
        quotient.out.quantized(),
    )
    .ok_or_else(|| TensorError::Shape("no column-broadcast DIV program".into()))?;
    let scale = match gamma {
        Some(_) => Some(
            code_for_rows_as(
                crate::kind::MUL,
                [0.0, 0.0],
                Broadcast::None,
                eltwise_rows(crate::kind::MUL, 1),
                last.out.quantized(),
            )
            .ok_or_else(|| TensorError::Shape("no MUL program".into()))?
            .1,
        ),
        None => None,
    };
    let out = DramTensor::alloc_elem(alloc, 1, cols, result_elem(kind_sfpu::DIV, last))?;
    let (rp, ra, ro) = (packed.tensor_ref(), a.tensor_ref(), out.tensor_ref());
    let rg = gamma.map(|g| g.tensor_ref());
    let mut jobs = Vec::new();
    for run in runs(ct, units, group) {
        let len = run.len();
        let planned = sk::plan_layout(len, Operands::ColBroadcast)
            .map_err(|e| TensorError::Shape(e.to_string()))?;
        let layout = sk::Layout {
            tiles: len,
            a_at,
            b_at: Some(stat_layout.out_at),
            b_once: true,
            b_per: None,
            c_at: None,
            out_at: a_at + len as u64 * TILE_SLOT,
            sems: planned.sems,
            init: planned.init,
        };
        // The product by the scale: `gamma`'s tiles after the quotient's, the product's after
        // those.
        let slots = len as u64 * TILE_SLOT;
        let scaled = match &scale {
            Some(mul) => {
                let planned = sk::plan_layout(len, Operands::Binary)
                    .map_err(|e| TensorError::Shape(e.to_string()))?;
                let product = sk::Layout {
                    tiles: len,
                    a_at: layout.out_at,
                    b_at: Some(layout.out_at + slots),
                    b_once: false,
                    b_per: None,
                    c_at: None,
                    out_at: layout.out_at + 2 * slots,
                    sems: planned.sems,
                    init: planned.init,
                };
                let (roles, loops) = sk::roles_code_as(&product, Operands::Binary, mul, last);
                Some((product, roles, loops))
            }
            None => None,
        };
        let result_at = scaled
            .as_ref()
            .map_or(layout.out_at, |(product, _, _)| product.out_at);
        crate::l1::note_planned_top(result_at + slots);
        let (roles, loops) = sk::roles_code_as(&layout, Operands::ColBroadcast, &code, quotient);
        let read = |x: &TensorRef, start: usize, n: usize, at: u64, grid_ct: usize| {
            [
                [
                    record::READ_RUN,
                    start as u32,
                    n as u32,
                    at as u32,
                    0,
                    grid_ct as u32,
                    0,
                    0,
                ],
                x.encode()[0],
                x.encode()[1],
            ]
        };
        let mut gather = read(&rp, 0, pt, stat_layout.in_at, 1).to_vec();
        gather.extend(read(&ra, run.start, len, a_at, ct));
        if let (Some(rg), Some((product, _, _))) = (&rg, &scaled) {
            let g_at = product.b_at.expect("a binary layout");
            gather.extend(read(rg, run.start, len, g_at, ct));
        }
        let mut scatter = vec![
            [
                record::WRITE_RUN,
                run.start as u32,
                len as u32,
                result_at as u32,
                0,
                0,
                0,
                0,
            ],
            ro.encode()[0],
            ro.encode()[1],
        ];
        if let Some(twin) = twin {
            scatter.extend(packed_twin_writes(twin, run.start, len, result_at));
        }
        let mut job = vec![
            Step::List {
                what: "rms divide gather",
                entries: gather,
            },
            Step::Kernel {
                roles: stat_roles.clone(),
                init: stat_layout.init.clone(),
                mop: Box::new([None; 3]),
                loops: Default::default(),
                half: None,
            },
            Step::List {
                what: "rms divide statistic",
                entries: Vec::new(),
            },
            Step::List {
                what: "rms divide",
                entries: Vec::new(),
            },
            Step::Kernel {
                roles: Arc::new(roles),
                init: layout.init.clone(),
                mop: Box::new([None; 3]),
                loops: Arc::new(loops),
                half: None,
            },
        ];
        if let Some((product, roles, loops)) = scaled {
            job.extend([
                Step::List {
                    what: "rms divide quotient",
                    entries: Vec::new(),
                },
                Step::List {
                    what: "rms divide scale",
                    entries: Vec::new(),
                },
                Step::Kernel {
                    roles: Arc::new(roles),
                    init: product.init,
                    mop: Box::new([None; 3]),
                    loops: Arc::new(loops),
                    half: None,
                },
            ]);
        }
        job.push(Step::List {
            what: "rms divide scatter",
            entries: scatter,
        });
        jobs.push(job);
        share_semaphore_init(jobs.last_mut().expect("just pushed"));
    }
    let desc = crate::graph::OpDesc::new(
        "rms_divide",
        [packed, a].into_iter().chain(gamma),
        [&out].into_iter().chain(twin),
    );
    Ok(Work { out, jobs, desc })
}

/// `a` (F32 `[rows, cols]`) with each row's statistic of its sum of squares applied to it, as one
/// op: RMSNorm up to its scale (`Statistic::Rms`, the row divided by its statistic,
/// `kind_sfpu::DIV`) or an L2 clip (`Statistic::L2Clip`, the row times its factor, `kind::MUL`).
/// With `gamma` (`[1, cols]`), the result is then multiplied by it (`kind::MUL`, a row broadcast
/// down `a`'s rows). `out` is the result's type: `Elem::BF16` rounds the last kernel's result once
/// in `Dst` before a BF16 pack; every value before it stays FP32.
///
/// Each job takes a tile row and a run of its tiles (`runs(cols / 32, units, ..)`): it reads the
/// tile row's tiles once, computes every row's statistic from them ([`sfpu_row_statistic`]'s
/// kernel, its programs for the tile row's rows), divides or multiplies its run of those same tiles
/// by it (the column broadcast's kernel, its operand the statistic's tile where the statistic's
/// packer left it), then multiplies by `gamma`'s tiles, and writes its run. Bit for bit
/// [`sfpu_row_statistic`], the element-wise op by its column, the product by `gamma` and a BF16
/// result's narrowing as separate ops (`Session::rms_norm_as` and `Session::l2_clip` off this
/// path): the same programs on the same tiles, the statistic's tile packed and unpacked in L1 as
/// the separate ops pack and read it in GDDR. A job that shares a tile row with others computes
/// the same statistic again, so no unit waits on another's: no barrier inside the op.
///
/// Its slots (the tile row's tiles, the statistic, the run's results, `gamma`'s and the product's
/// tiles) are declared as one set of `l1::Requirements`. Refused for a row that does not fit one
/// statistic job (`sfpu::norm::fits`), for one column (whose divisor is no broadcast), and where
/// the tile row leaves no slots for a run.
pub fn row_statistic_apply(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    stat: crate::sfpu::norm::Statistic,
    gamma: Option<&DramTensor>,
    units: usize,
    out: Elem,
) -> Result<Work> {
    row_statistic_apply_grouped(alloc, a, stat, gamma, 1, units, out)
}

/// [`row_statistic_apply`] with each row split into `groups` groups of `cols / groups` columns,
/// each with a statistic of its own: a grouped RMSNorm (`Statistic::Rms`), each group divided by
/// its own statistic and the whole row then scaled by `gamma` (`[1, cols]`, a scale a column).
/// Each job takes a tile row, a group and a run of that group's tiles (`runs(group tiles, units,
/// ..)`, `units` a group): it reads only its group's tiles, so the jobs of different groups
/// share no reads. Bit for bit, group by group, [`sfpu_row_statistic`] of the group's columns,
/// the division by its column and the product by `gamma`'s columns as separate ops. One group is
/// [`row_statistic_apply`] itself, its records unchanged. More than one group: the group's
/// width a whole number of tiles (no tile holds two groups) that fits one statistic job
/// (`sfpu::norm::fits`), and each tile row as tall as the tensor's (rows in any number: a
/// ragged last tile row has its own statistic programs, as [`sfpu_row_statistic`]'s).
pub fn row_statistic_apply_grouped(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    stat: crate::sfpu::norm::Statistic,
    gamma: Option<&DramTensor>,
    groups: usize,
    units: usize,
    out: Elem,
) -> Result<Work> {
    row_statistic_apply_from(alloc, &RowSource::Whole(a), stat, gamma, groups, units, out)
}

/// What [`row_statistic_apply_from`] reads its rows from.
#[derive(Clone, Debug)]
pub enum RowSource<'a> {
    /// A tensor's rows, its groups side by side.
    Whole(&'a DramTensor),
    /// Each group's `[rows, width]` block of `tensor`, read where it lies at its own origin
    /// (whole tiles: R1-general's read in place, `restores/r1-general-spec.md` step 1): the
    /// groups of a row as the tile-aligned column blocks a view names (attention's heads of a
    /// joined projection, a head-major tensor's heads read token-major), with no copy made of
    /// them first. The result is `[rows, groups width]`, as the copy's would be.
    Blocks {
        tensor: &'a DramTensor,
        rows: usize,
        width: usize,
        at: Vec<[usize; 2]>,
    },
}

impl RowSource<'_> {
    fn tensor(&self) -> &DramTensor {
        match self {
            RowSource::Whole(t) | RowSource::Blocks { tensor: t, .. } => t,
        }
    }

    /// `[rows, cols]` of the rows read.
    fn dims(&self) -> [usize; 2] {
        match self {
            RowSource::Whole(t) => [t.rows, t.cols],
            RowSource::Blocks {
                rows, width, at, ..
            } => [*rows, width * at.len()],
        }
    }
}

/// [`row_statistic_apply_grouped`] over a [`RowSource`]: a tensor, or each group's block of one.
/// With blocks, `gamma` is `[1, cols]` (each group its own columns of it) or `[1, width]` (every
/// group the same scale), and `groups` is the blocks' count.
pub fn row_statistic_apply_from(
    alloc: &mut DramAlloc,
    source: &RowSource<'_>,
    stat: crate::sfpu::norm::Statistic,
    gamma: Option<&DramTensor>,
    groups: usize,
    units: usize,
    out: Elem,
) -> Result<Work> {
    let a = source.tensor();
    let [a_rows, a_cols] = source.dims();
    use crate::session::RowStatProbe;
    use crate::sfpu::kernel::{self as sk, Formats};
    use crate::sfpu::norm::{self, Statistic};
    use crate::sfpu::ops::{code_for_rows_as, kind_sfpu, Broadcast};
    use crate::sfpu::reduce;
    let probe = crate::session::probing_row_stat();
    let gamma = gamma.filter(|_| probe != RowStatProbe::SkipGamma);
    a.expect("a row statistic's apply", Elem::F32)?;
    if let RowSource::Blocks { at, width, .. } = source {
        if at.len() != groups || width % 32 != 0 {
            return Err(TensorError::Shape(format!(
                "a row statistic over {} blocks of {width} columns in {groups} groups: one whole \
                 number of tiles a group",
                at.len()
            )));
        }
    }
    if (groups == 1 && !norm::fits(a_cols)) || a_cols < 2 {
        return Err(TensorError::Shape(format!(
            "a row statistic applied to rows of {} columns: one job takes 2 to {}",
            a_cols,
            32 * norm::MAX_TILES
        )));
    }
    if groups == 0 || a_cols % groups != 0 {
        return Err(TensorError::Shape(format!(
            "{} columns in {groups} groups: not a whole number of columns a group",
            a_cols
        )));
    }
    let width = a_cols / groups;
    if groups > 1 && (width % 32 != 0 || !norm::fits(width)) {
        return Err(TensorError::Shape(format!(
            "groups of {width} columns: a grouped statistic takes whole tiles a group, 32 to {}",
            32 * norm::MAX_TILES
        )));
    }
    let last = match out {
        Elem::F32 => Formats::FP32,
        Elem::BF16 => Formats {
            input: crate::sfpu::kernel::Input::Fp32,
            out: bf16_result(),
        },
        other => {
            return Err(TensorError::Elem {
                op: "a row statistic's apply".into(),
                got: other,
                wants: Elem::F32,
            })
        }
    };
    let apply = Eltwise {
        kind: match stat {
            Statistic::Rms { .. } => kind_sfpu::DIV,
            Statistic::L2Clip { .. } => crate::kind::MUL,
        },
        scalar: 0.0,
        scalar2: 0.0,
    };
    // The applied op's formats: the last kernel's without a scale, else FP32.
    let applied = if gamma.is_some() { Formats::FP32 } else { last };
    if let Some(g) = gamma {
        g.expect("a row statistic's scale", Elem::F32)?;
        let shared = matches!(source, RowSource::Blocks { width, .. } if g.cols == *width);
        if g.rows != 1 || (g.cols != a_cols && !shared) {
            return Err(TensorError::Shape(format!(
                "a row statistic of [{}, {}] scaled by [{}, {}]",
                a_rows, a_cols, g.rows, g.cols
            )));
        }
    }
    let [rt, per] = [a_rows.div_ceil(32), a_cols.div_ceil(32)];
    // The tiles of a group: all of them for one group.
    let tpg = per / groups;
    // The programs the separate ops run (`tile_op::eltwise_as`): the column broadcast of the
    // statistic, then `gamma` as `broadcast_of` meets it -- the same shape for one row, a row
    // broadcast for more -- each over the rows `eltwise_rows` gives `a`'s.
    let (apply_operands, apply_code) = code_for_rows_as(
        apply.kind,
        [0.0, 0.0],
        Broadcast::Col,
        eltwise_rows(apply.kind, a_rows),
        applied.out.quantized(),
    )
    .ok_or_else(|| TensorError::Shape("no column-broadcast program to apply".into()))?;
    let mul = Eltwise {
        kind: crate::kind::MUL,
        scalar: 0.0,
        scalar2: 0.0,
    };
    let scale_bcast = if a_rows == 1 {
        Broadcast::None
    } else {
        Broadcast::Row
    };
    let scale = match gamma {
        Some(_) => Some(
            code_for_rows_as(
                mul.kind,
                [0.0, 0.0],
                scale_bcast,
                eltwise_rows(mul.kind, a_rows),
                last.out.quantized(),
            )
            .ok_or_else(|| TensorError::Shape("no MUL program for a scale".into()))?,
        ),
        None => None,
    };
    // A run's slots beside the tile row's and the statistic's: its results, and with a scale its
    // tiles of `gamma` and of the product.
    let per_tile = if gamma.is_some() { 3 } else { 1 };
    let by_slots =
        ((crate::l1::arena().len() / TILE_SLOT) as usize).saturating_sub(tpg + 1) / per_tile;
    let mut group = sfpu_group(apply, Broadcast::Col, apply_operands, false, applied).min(by_slots);
    if let Some((operands, _)) = &scale {
        group = group.min(sfpu_group(mul, scale_bcast, *operands, false, last));
    }
    if group == 0 {
        return Err(TensorError::Shape(format!(
            "a row statistic's group of {tpg} tiles leaves no slots"
        )));
    }
    let runs = runs(tpg, units, group);
    let longest = runs.iter().map(|r| r.len()).max().unwrap_or(1);
    let req = {
        let mut req = crate::l1::Requirements::new(1);
        let align = tt_isa::dram::ALIGN;
        let slots = |n: usize| n as u64 * TILE_SLOT;
        req.scratch("row tiles", slots(tpg), align, 0..1);
        req.scratch("row statistic", slots(1), align, 0..1);
        req.scratch("row applied", slots(longest), align, 0..1);
        if gamma.is_some() {
            req.scratch("row scale", slots(longest), align, 0..1);
            req.scratch("row scaled", slots(longest), align, 0..1);
        }
        Arc::new(req)
    };
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let l1 = crate::l1::Placed::new(req, plan, 0);
    let (tiles_at, stat_at, applied_at) = (
        l1.addr("row tiles"),
        l1.addr("row statistic"),
        l1.addr("row applied"),
    );
    let scale_at = gamma.map(|_| (l1.addr("row scale"), l1.addr("row scaled")));
    // The statistic's kernel reads the tile row where the gather put it, and packs where the
    // applied kernel reads its column.
    let stat_layout = reduce::Layout {
        in_at: tiles_at,
        out_at: stat_at,
        ..reduce::plan_layout(1, tpg).map_err(|e| TensorError::Shape(e.to_string()))?
    };
    // A group's columns: a whole row's, its last tile ragged, for one group; whole tiles else.
    let valid = match width % 32 {
        0 => 32,
        v => v as u32,
    };
    let (whole, last_roles) = match probe {
        RowStatProbe::FirstRows => {
            let (squares, fin) = norm::math_of(tpg, valid, stat, 1);
            let (roles, loops) = reduce::roles_code(&stat_layout, &squares, &fin);
            let roles: StatRoles = (Arc::new(roles), Arc::new(loops));
            (Some(roles.clone()), roles)
        }
        _ => statistic_roles(a_rows, tpg, valid, stat, &stat_layout),
    };
    let result = DramTensor::alloc_elem(alloc, a_rows, a_cols, result_elem(apply.kind, last))?;
    let (ra, ro) = (a.tensor_ref(), result.tensor_ref());
    // Where group `s` of tile row `k` is read: the tensor's row at the group's columns, or the
    // group's block at its tile row.
    let group_refs: Option<Vec<TensorRef>> = match source {
        RowSource::Whole(_) => None,
        RowSource::Blocks {
            tensor,
            rows,
            width,
            at,
        } => Some(
            at.iter()
                .map(|&o| block_ref(tensor, o, [*rows, *width], "a row statistic's group"))
                .collect::<Result<_>>()?,
        ),
    };
    // A scale `[1, width]` every group shares: read from its own first tile for each group.
    let gamma_shared = gamma.is_some_and(|g| g.cols != a_cols);
    let rg = gamma.map(|g| g.tensor_ref());
    let read = |x: &TensorRef, start: usize, n: usize, at: u64, grid_ct: usize| {
        [
            [
                record::READ_RUN,
                start as u32,
                n as u32,
                at as u32,
                0,
                grid_ct as u32,
                0,
                0,
            ],
            x.encode()[0],
            x.encode()[1],
        ]
    };
    let gather_what = match stat {
        Statistic::Rms { .. } => "rms apply gather",
        Statistic::L2Clip { .. } => "l2 clip gather",
    };
    let mut jobs = Vec::new();
    for (k, s) in (0..rt).flat_map(|k| (0..groups).map(move |s| (k, s))) {
        let stat_roles = match &whole {
            Some(w) if k + 1 < rt => w.clone(),
            _ => last_roles.clone(),
        };
        // The group's first tile in the row; the probe reads group 0's tiles for every group.
        let (first, read_first) = match probe {
            RowStatProbe::FirstGroup => (s * tpg, 0),
            _ => (s * tpg, s * tpg),
        };
        for run in &runs {
            let len = run.len();
            let planned = sk::plan_layout(len, apply_operands)
                .map_err(|e| TensorError::Shape(e.to_string()))?;
            let layout = sk::Layout {
                tiles: len,
                a_at: tiles_at + run.start as u64 * TILE_SLOT,
                b_at: Some(stat_at),
                b_once: true,
                b_per: None,
                c_at: None,
                out_at: applied_at,
                sems: planned.sems,
                init: planned.init,
            };
            let (roles, loops) = sk::roles_code_as(&layout, apply_operands, &apply_code, applied);
            let scaled = match (&scale, scale_at) {
                (Some((operands, code)), Some((g_at, p_at))) => {
                    let planned = sk::plan_layout(len, *operands)
                        .map_err(|e| TensorError::Shape(e.to_string()))?;
                    let product = sk::Layout {
                        tiles: len,
                        a_at: applied_at,
                        b_at: Some(g_at),
                        b_once: false,
                        b_per: None,
                        c_at: None,
                        out_at: p_at,
                        sems: planned.sems,
                        init: planned.init,
                    };
                    let (roles, loops) = sk::roles_code_as(&product, *operands, code, last);
                    Some((product, roles, loops))
                }
                _ => None,
            };
            let result_at = scaled
                .as_ref()
                .map_or(applied_at, |(product, _, _)| product.out_at);
            let mut gather = match &group_refs {
                None => read(&ra, k * per + read_first, tpg, tiles_at, per).to_vec(),
                Some(refs) => read(&refs[read_first / tpg], k * tpg, tpg, tiles_at, tpg).to_vec(),
            };
            if let (Some(rg), Some((g_at, _))) = (&rg, scale_at) {
                let (at, grid) = if gamma_shared {
                    (run.start, tpg)
                } else {
                    (first + run.start, per)
                };
                gather.extend(read(rg, at, len, g_at, grid));
            }
            let scatter = vec![
                [
                    record::WRITE_RUN,
                    (k * per + first + run.start) as u32,
                    len as u32,
                    result_at as u32,
                    0,
                    0,
                    0,
                    0,
                ],
                ro.encode()[0],
                ro.encode()[1],
            ];
            let mut job = vec![
                Step::List {
                    what: gather_what,
                    entries: gather,
                },
                Step::Kernel {
                    roles: stat_roles.0.clone(),
                    init: stat_layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops: stat_roles.1.clone(),
                    half: None,
                },
                Step::List {
                    what: "row statistic",
                    entries: Vec::new(),
                },
                Step::List {
                    what: "row statistic apply",
                    entries: Vec::new(),
                },
                Step::Kernel {
                    roles: Arc::new(roles),
                    init: layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops: Arc::new(loops),
                    half: None,
                },
            ];
            if let Some((product, roles, loops)) = scaled {
                job.extend([
                    Step::List {
                        what: "row statistic applied",
                        entries: Vec::new(),
                    },
                    Step::List {
                        what: "row statistic scale",
                        entries: Vec::new(),
                    },
                    Step::Kernel {
                        roles: Arc::new(roles),
                        init: product.init,
                        mop: Box::new([None; 3]),
                        loops: Arc::new(loops),
                        half: None,
                    },
                ]);
            }
            job.push(Step::List {
                what: "row statistic scatter",
                entries: scatter,
            });
            share_semaphore_init(&mut job);
            jobs.push(job);
        }
    }
    let desc = crate::graph::OpDesc::new(
        match groups {
            1 => "row_statistic_apply",
            _ => "grouped_row_statistic_apply",
        },
        [a].into_iter().chain(gamma),
        [&result],
    );
    Ok(Work {
        out: result,
        jobs,
        desc,
    })
}
