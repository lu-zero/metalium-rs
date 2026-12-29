//! The kernels of an attention job, for each softmax.

use std::sync::Arc;

use tt_isa::dm::{TILE_DATA, TILE_SLOT};
use tt_isa::tile::L1Format;

use super::online::{online_trim, OnlineTrim, ONLINE_STEPS};
use super::plan::{bytes_needed, plan_slots};
use super::{shape_error, Softmax};
use crate::matmul::{self, Fidelity, LiveRows, OutputTile, SrcRoute, Staging};
use crate::sfpu::kernel as sk;
use crate::sfpu::ops::{kind_sfpu, Broadcast};
use crate::sfpu::reduce::{self, ReduceOp};
use crate::tensor::{Result, Step, TensorError};

/// The kernels of a job of `g` heads, memoised: they name only L1 addresses, so every job of
/// every step with the same tiles, heads, rows and scale shares them.
#[allow(clippy::too_many_arguments)]
pub(super) fn kernels(
    tiles: [usize; 3],
    g: usize,
    rows: usize,
    scale: f32,
    route: SrcRoute,
    fidelity: Fidelity,
    unpack_b: bool,
    softmax: Softmax,
) -> Result<Arc<Vec<Step>>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (
        [usize; 3],
        usize,
        usize,
        u32,
        SrcRoute,
        Fidelity,
        bool,
        u64,
        Softmax,
        OnlineTrim,
    );
    // Each job's steps with what their plans reached and needed, noted again on every hit
    // (`crate::l1::note_planned`); by the arena's end too, where they were planned.
    type Built = (Arc<Vec<Step>>, crate::l1::Planned);
    static MEMO: OnceLock<Mutex<HashMap<Key, Built>>> = OnceLock::new();
    let key = (
        tiles,
        g,
        rows,
        scale.to_bits(),
        route,
        fidelity,
        unpack_b,
        crate::l1::arena().end,
        softmax,
        online_trim(scale),
    );
    let memo = MEMO.get_or_init(Default::default);
    if let Some((k, p)) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        crate::l1::note_planned(*p);
        return Ok(k.clone());
    }
    let before = crate::l1::take_planned();
    let built = build_kernels(tiles, g, rows, scale, route, fidelity, unpack_b, softmax);
    let p = crate::l1::take_planned();
    crate::l1::note_planned(before);
    crate::l1::note_planned(p);
    let built = Arc::new(built?);
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, (built.clone(), p));
    Ok(built)
}

#[allow(clippy::too_many_arguments)]
fn build_kernels(
    [kt, nt, dvt]: [usize; 3],
    g: usize,
    rows: usize,
    scale: f32,
    route: SrcRoute,
    fidelity: Fidelity,
    unpack_b: bool,
    softmax: Softmax,
) -> Result<Vec<Step>> {
    let kv_slot = route.b_slot();
    let at = plan_slots([kt, nt, dvt], g, kv_slot, softmax)
        .ok_or_else(|| shape_error("the job does not fit L1"))?;
    // The job's slots, up to its last: what the op reaches in `DATA` (`trace::OpRecord::l1_top`).
    // Its products' and reductions' own layouts note far less, and a busy unit's weight prefetch
    // lands above the highest top the ops before its product noted (`Session::busy_start`): left
    // out, a 1.7B step at 512 positions read `B` over its own `K` and `V` slots and chose other
    // tokens (found 2026-10-26, `silicon_bench_models::traced_generation`, 256-token prompt).
    crate::l1::note_planned_top(
        crate::l1::arena().base + bytes_needed([kt, nt, dvt], g, kv_slot, softmax),
    );
    let fmts = route.src_formats();
    let live = LiveRows::for_rows(rows);
    let slot = |base: u64, n: usize| base + n as u64 * TILE_SLOT;
    let kv = |base: u64, n: usize| base + n as u64 * kv_slot;
    let matmul_step = |outputs: Vec<OutputTile>, shape: [usize; 3], b_transposed: bool| {
        let layout =
            matmul::plan_layout_in(shape, L1Format::Fp32, Staging::Slots).map_err(shape_error)?;
        let (roles, mop) = matmul::matmul_kernel_with(
            &outputs,
            layout.sems,
            fmts,
            fidelity,
            false,
            b_transposed,
            live,
        );
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init,
            mop: Box::new(mop),
            loops: Default::default(),
            half: None,
        })
    };
    // `S = q K^T`: head `i`'s output tile `j` accumulates `K` tile `kk` of its `q` row with its
    // key tile `(kk, j)` of `K^T`, as `record::GATHER` lays them.
    let qk = (0..g)
        .flat_map(|i| {
            (0..nt).map(move |j| OutputTile {
                pairs: (0..kt)
                    .map(|kk| (slot(at.q, i * kt + kk), kv(at.k, i * kt * nt + kk * nt + j)))
                    .collect(),
                out: slot(at.s, i * nt + j) + TILE_DATA,
            })
        })
        .collect();
    let qk = matmul_step(qk, [1, kt, g * nt], unpack_b)?;
    // Over every head's `nt` scores in turn: a column (the maximum, the sum) one slot a head, the
    // mask's run of `nt` the same for each.
    let sfpu_step = |kind: u32, scalars: [f32; 2], bcast: Broadcast, a: u64, b: u64, out: u64| {
        let (operands, code) =
            crate::sfpu::ops::code_for_rows(kind, scalars, bcast, rows as u32)
                .ok_or_else(|| shape_error(format!("no program for kind {kind:#x}")))?;
        let planned = sk::plan_layout(g * nt, operands).map_err(shape_error)?;
        let layout = sk::Layout {
            tiles: g * nt,
            a_at: a,
            b_at: Some(b),
            b_once: bcast == Broadcast::Col,
            b_per: Some(nt),
            c_at: None,
            out_at: out,
            sems: planned.sems,
            init: planned.init,
        };
        let (roles, loops) = sk::roles_code(&layout, operands, &code);
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init,
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        })
    };
    // Any element-wise kind over `tiles` tiles of a job of one head: `a`, then `b` (a column held
    // once where `bcast` is `Col`) and `c` where the kind takes them.
    let sfpu_on = |kind: u32,
                   scalars: [f32; 2],
                   bcast: Broadcast,
                   tiles: usize,
                   [a, b, c]: [Option<u64>; 3],
                   out: u64| {
        let (operands, code) =
            crate::sfpu::ops::code_for_rows(kind, scalars, bcast, rows as u32)
                .ok_or_else(|| shape_error(format!("no program for kind {kind:#x}")))?;
        let planned = sk::plan_layout(tiles, operands).map_err(shape_error)?;
        let layout = sk::Layout {
            tiles,
            a_at: a.ok_or_else(|| shape_error("an element-wise step with no operand"))?,
            b_at: b,
            b_once: bcast == Broadcast::Col,
            b_per: None,
            c_at: c,
            out_at: out,
            sems: planned.sems,
            init: planned.init,
        };
        let (roles, loops) = sk::roles_code(&layout, operands, &code);
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init,
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        })
    };
    // [`sfpu_on`] over runs of `per` tiles, an item's `B` each (`sk::Layout::b_per`): a column a
    // head where `bcast` is `Col`, else one run every head reads in turn.
    let sfpu_per = |kind: u32,
                    scalars: [f32; 2],
                    bcast: Broadcast,
                    tiles: usize,
                    [a, b, c]: [Option<u64>; 3],
                    per: usize,
                    out: u64| {
        let (operands, code) =
            crate::sfpu::ops::code_for_rows(kind, scalars, bcast, rows as u32)
                .ok_or_else(|| shape_error(format!("no program for kind {kind:#x}")))?;
        let planned = sk::plan_layout(tiles, operands).map_err(shape_error)?;
        let layout = sk::Layout {
            tiles,
            a_at: a.ok_or_else(|| shape_error("an element-wise step with no operand"))?,
            b_at: b,
            b_once: bcast == Broadcast::Col,
            b_per: Some(per),
            c_at: c,
            out_at: out,
            sems: planned.sems,
            init: planned.init,
        };
        let (roles, loops) = sk::roles_code(&layout, operands, &code);
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init,
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        })
    };
    // An element-wise kernel of `operands` running `code` over `tiles` tiles: `b` held once (each
    // item's, over runs of `per`, where `per` is given) or a tile each.
    let kernel_of = |operands: sk::Operands,
                     code: crate::code::Code,
                     tiles: usize,
                     [a, b, c]: [Option<u64>; 3],
                     b_once: bool,
                     b_per: Option<usize>,
                     out: u64| {
        let planned = sk::plan_layout(tiles, operands).map_err(shape_error)?;
        let layout = sk::Layout {
            tiles,
            a_at: a.ok_or_else(|| shape_error("an element-wise step with no operand"))?,
            b_at: b,
            b_once,
            b_per,
            c_at: c,
            out_at: out,
            sems: planned.sems,
            init: planned.init,
        };
        let (roles, loops) = sk::roles_code(&layout, operands, &code);
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init,
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        })
    };
    let program = |kind: u32, bcast: Broadcast| {
        crate::sfpu::ops::code_for_rows(kind, [0.0, 0.0], bcast, rows as u32)
            .ok_or_else(|| shape_error(format!("no program for kind {kind:#x}")))
    };
    // A column step whose result is then copied from column 0 into every column
    // ([`crate::sfpu::Program::broadcast_col0`], raw bits): a whole tile its readers need not
    // broadcast again, tile by tile ([`OnlineTrim`]).
    let col_whole = |kind: u32, abc: [Option<u64>; 3], out: u64| {
        let (operands, code) = program(kind, Broadcast::None)?;
        let mut p = crate::sfpu::Program::new();
        p.broadcast_col0(sk::OUT_ROW);
        kernel_of(
            operands,
            code.then(p.finish_code()),
            g,
            abc,
            false,
            None,
            out,
        )
    };
    // `kind` of `a`, `tiles` of them a head, by its head's whole-tile `b` (from [`col_whole`]),
    // held over the head's run; `per_item: false` (the trim's negative control) holds the first
    // head's for every head.
    let held = |kind: u32, a: u64, b: u64, tiles: usize, per_item: bool, out: u64| {
        let (operands, code) = program(kind, Broadcast::None)?;
        kernel_of(
            operands,
            code,
            g * tiles,
            [Some(a), Some(b), None],
            true,
            per_item.then_some(tiles),
            out,
        )
    };
    // A head's `nt` scores into its own output slot.
    let reduce_step = |op: ReduceOp, clamp: Option<f32>, input: u64, out: u64| {
        let planned = reduce::plan_layout(g, nt).map_err(shape_error)?;
        let layout = reduce::Layout {
            in_at: input,
            out_at: out,
            ..planned
        };
        // Only the row groups of the head's rows: the reduction and its clamp leave the others.
        let (inputs, mut fin) = reduce::math_programs_rows(op, nt, 32, rows as u32);
        if let Some(clamp) = clamp {
            let clamp = crate::sfpu::with_rows(rows as u32, || {
                crate::sfpu::ops::exact_in_place(kind_sfpu::CLAMP_MIN, [clamp, 0.0], sk::OUT_ROW)
            })
            .ok_or_else(|| shape_error("a reduction's clamp is no exact kind"))?;
            fin.extend(clamp);
        }
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(reduce::roles(&layout, &inputs, &fin)),
            init: layout.init,
            mop: Box::new([None; 3]),
            loops: Default::default(),
            half: None,
        })
    };
    // `O = P V`: `P` is the division's output, `K` tile `kk` of head `i`'s output tile `j` its
    // value tile `(kk, j)`.
    let pv = (0..g)
        .flat_map(|i| {
            (0..dvt).map(move |j| OutputTile {
                pairs: (0..nt)
                    .map(|kk| {
                        (
                            slot(at.t, i * nt + kk),
                            kv(at.v, i * nt * dvt + kk * dvt + j),
                        )
                    })
                    .collect(),
                out: slot(at.o, i * dvt + j) + TILE_DATA,
            })
        })
        .collect();
    let pv = matmul_step(pv, [1, nt, g * dvt], false)?;
    if let Softmax::Online { row_mask } = softmax {
        // [`ONLINE_STEPS`]' order: the block's part, each parity's combine, the state's start,
        // each parity's result.
        let mask_bcast = if row_mask {
            Broadcast::None
        } else {
            Broadcast::Row
        };
        let none = None;
        let gn = g * nt;
        // The trim ([`OnlineTrim`]): with the scale folded into the queries, the products land in
        // `t`, where the scale's step would have put the scaled scores.
        let trim = online_trim(scale);
        let scores = if trim.fold_scale { at.t } else { at.s };
        // One block of keys and values for every head.
        let qk = (0..g)
            .flat_map(|i| {
                (0..nt).map(move |j| OutputTile {
                    pairs: (0..kt)
                        .map(|kk| (slot(at.q, i * kt + kk), kv(at.k, kk * nt + j)))
                        .collect(),
                    out: slot(scores, i * nt + j) + TILE_DATA,
                })
            })
            .collect();
        let pv = (0..g)
            .flat_map(|i| {
                (0..dvt).map(move |j| OutputTile {
                    pairs: (0..nt)
                        .map(|kk| (slot(at.t, i * nt + kk), kv(at.v, kk * dvt + j)))
                        .collect(),
                    out: slot(at.o, i * dvt + j) + TILE_DATA,
                })
            })
            .collect();
        // Column-0 programs for the combine's column steps, and the scores' exponentials over
        // arguments known `<= 0` ([`OnlineTrim`]).
        let col0 = |on: bool, f: &dyn Fn() -> Result<Step>| match on {
            true => crate::sfpu::with_col0(f),
            false => f(),
        };
        let nonpos = |f: &dyn Fn() -> Result<Step>| crate::sfpu::ops::with_nonpositive_exp(f);
        let mut steps = vec![
            matmul_step(qk, [1, kt, gn], unpack_b)?,
            if trim.fold_scale {
                // Not a block's step: the queries scaled in place once a chain, before its first
                // block's products (`(q s) k = (q k) s` exactly for `s` a power of two).
                sfpu_on(
                    crate::kind::MUL_SCALAR,
                    [scale, 0.0],
                    Broadcast::None,
                    g * kt,
                    [Some(at.q), none, none],
                    at.q,
                )?
            } else {
                sfpu_on(
                    crate::kind::MUL_SCALAR,
                    [scale, 0.0],
                    Broadcast::None,
                    gn,
                    [Some(at.s), none, none],
                    at.t,
                )?
            },
            sfpu_per(
                kind_sfpu::MASK_FILL,
                [f32::NEG_INFINITY, 0.0],
                mask_bcast,
                gn,
                [Some(at.t), Some(at.mask), none],
                nt,
                at.s,
            )?,
            // The block's maximum, clamped below at `-f32::MAX` (a block all masked: `p` 0).
            reduce_step(ReduceOp::Max, Some(-f32::MAX), at.s, at.max)?,
            nonpos(&|| {
                sfpu_per(
                    kind_sfpu::SUB_EXP,
                    [0.0, 0.0],
                    Broadcast::Col,
                    gn,
                    [Some(at.s), Some(at.max), none],
                    nt,
                    at.t,
                )
            })?,
            reduce_step(ReduceOp::Sum, None, at.t, at.sum)?,
            matmul_step(pv, [1, nt, g * dvt], false)?,
        ];
        let col = |kind, abc, out| sfpu_on(kind, [0.0, 0.0], Broadcast::None, g, abc, out);
        for p in 0..2 {
            let (m_in, m_out) = (at.mm[p], at.mm[1 - p]);
            steps.extend([
                // `M' = max_pair(M, m_b)`: `mask_where(M < m_b, m_b)`. Column steps: their every
                // reader reads column 0 (a column broadcast, or the next block's column steps).
                col0(true, &|| {
                    col(kind_sfpu::LT, [Some(m_in), Some(at.max), none], at.lt)
                })?,
                col0(true, &|| {
                    col(
                        kind_sfpu::MASK_WHERE,
                        [Some(m_in), Some(at.lt), Some(at.max)],
                        m_out,
                    )
                })?,
                // `a` and `c`, made whole tiles here, once a head.
                col0(true, &|| {
                    nonpos(&|| {
                        col_whole(kind_sfpu::SUB_EXP, [Some(m_in), Some(m_out), none], at.top)
                    })
                })?,
                col0(true, &|| {
                    nonpos(&|| {
                        col_whole(kind_sfpu::SUB_EXP, [Some(at.max), Some(m_out), none], at.se)
                    })
                })?,
                // `O' = O a + o_b c` (the scores' runs free by now: `x` in `s`, `y` in `t`), each
                // head's whole `c` and `a` held over its run. Every column is read: column 0 alone
                // here is a negative control (`wrong`), as is the first head's `c` for every head
                // (`wrong_head`).
                col0(trim.wrong, &|| {
                    held(crate::kind::MUL, at.o, at.se, dvt, !trim.wrong_head, at.s)
                })?,
                held(crate::kind::MUL, at.os[p], at.top, dvt, true, at.t)?,
                sfpu_on(
                    crate::kind::ADD,
                    [0.0, 0.0],
                    Broadcast::None,
                    g * dvt,
                    [Some(at.s), Some(at.t), none],
                    at.os[1 - p],
                )?,
                // `L' = L a + l_b c`: column steps.
                col0(true, &|| {
                    held(crate::kind::MUL, at.sum, at.se, 1, true, at.x1)
                })?,
                col0(true, &|| {
                    held(crate::kind::MUL, at.ls[p], at.top, 1, true, at.y1)
                })?,
                col0(true, &|| {
                    col(
                        crate::kind::ADD,
                        [Some(at.x1), Some(at.y1), none],
                        at.ls[1 - p],
                    )
                })?,
            ]);
        }
        let fill = |value: f32, tiles: usize, out: u64| {
            sfpu_on(
                kind_sfpu::FILL,
                [value, 0.0],
                Broadcast::None,
                tiles,
                [Some(at.max), none, none],
                out,
            )
        };
        steps.extend([
            fill(-f32::MAX, g, at.mm[0])?,
            fill(0.0, g * dvt, at.os[0])?,
            fill(0.0, g, at.ls[0])?,
        ]);
        for p in 0..2 {
            steps.extend([
                sfpu_on(
                    kind_sfpu::CLAMP_MIN,
                    [f32::MIN_POSITIVE, 0.0],
                    Broadcast::None,
                    g,
                    [Some(at.ls[p]), none, none],
                    at.x1,
                )?,
                sfpu_per(
                    kind_sfpu::DIV,
                    [0.0, 0.0],
                    Broadcast::Col,
                    g * dvt,
                    [Some(at.os[p]), Some(at.x1), none],
                    dvt,
                    at.s,
                )?,
            ]);
        }
        debug_assert_eq!(steps.len(), ONLINE_STEPS.result[1] + 2);
        return Ok(steps);
    }
    if let Softmax::BiasPartials { row_mask, .. } = softmax {
        let mask_bcast = if row_mask {
            Broadcast::None
        } else {
            Broadcast::Row
        };
        // One head: the steps `tt_models::attention_sinks::attention_sinks_flash`'s block part
        // runs, on the same values in the same order; `P` is the exponentials, in `s`.
        let one = |kind, scalars, bcast, a, out| sfpu_on(kind, scalars, bcast, nt, a, out);
        let none = None;
        let pv_s = (0..dvt)
            .map(|j| OutputTile {
                pairs: (0..nt)
                    .map(|kk| (slot(at.s, kk), kv(at.v, kk * dvt + j)))
                    .collect(),
                out: slot(at.o, j) + TILE_DATA,
            })
            .collect();
        return Ok(vec![
            qk,
            one(
                crate::kind::MUL_SCALAR,
                [scale, 0.0],
                Broadcast::None,
                [Some(at.s), none, none],
                at.t,
            )?,
            one(
                crate::kind::ADD,
                [0.0, 0.0],
                Broadcast::None,
                [Some(at.t), Some(at.bias), none],
                at.s,
            )?,
            one(
                kind_sfpu::MASK_FILL,
                [f32::NEG_INFINITY, 0.0],
                mask_bcast,
                [Some(at.s), Some(at.mask), none],
                at.t,
            )?,
            // The block's maximum, clamped below at `-f32::MAX` (a block all masked: `p` 0, not NaN).
            reduce_step(ReduceOp::Max, Some(-f32::MAX), at.t, at.max)?,
            one(
                kind_sfpu::SUB_EXP,
                [0.0, 0.0],
                Broadcast::Col,
                [Some(at.t), Some(at.max), none],
                at.s,
            )?,
            reduce_step(ReduceOp::Sum, None, at.s, at.sum)?,
            matmul_step(pv_s, [1, nt, dvt], false)?,
        ]);
    }
    if softmax == Softmax::BiasSink {
        // One head (`plan_slots`). Each step the op a model's composition runs, on the same
        // values in the same order.
        let one = |kind, scalars, bcast, a, out| sfpu_on(kind, scalars, bcast, nt, a, out);
        let col = |kind, a, out| sfpu_on(kind, [0.0, 0.0], Broadcast::None, 1, a, out);
        let none = None;
        return Ok(vec![
            qk,
            // `s * scale`, `+ bias`, then the mask.
            one(
                crate::kind::MUL_SCALAR,
                [scale, 0.0],
                Broadcast::None,
                [Some(at.s), none, none],
                at.t,
            )?,
            one(
                crate::kind::ADD,
                [0.0, 0.0],
                Broadcast::None,
                [Some(at.t), Some(at.bias), none],
                at.s,
            )?,
            one(
                kind_sfpu::MASK_FILL,
                [f32::NEG_INFINITY, 0.0],
                Broadcast::Row,
                [Some(at.s), Some(at.mask), none],
                at.t,
            )?,
            // The row's maximum, then `max_pair` with the sink: `mask_where(max < sink, sink)`.
            reduce_step(ReduceOp::Max, None, at.t, at.max)?,
            col(kind_sfpu::LT, [Some(at.max), Some(at.sink), none], at.lt)?,
            col(
                kind_sfpu::MASK_WHERE,
                [Some(at.max), Some(at.lt), Some(at.sink)],
                at.top,
            )?,
            // `e = exp(s - top)`, its sum, plus `exp(sink - top)`, then `e / denom`.
            one(
                kind_sfpu::SUB_EXP,
                [0.0, 0.0],
                Broadcast::Col,
                [Some(at.t), Some(at.top), none],
                at.s,
            )?,
            reduce_step(ReduceOp::Sum, None, at.s, at.sum)?,
            col(
                kind_sfpu::SUB_EXP,
                [Some(at.sink), Some(at.top), none],
                at.se,
            )?,
            col(crate::kind::ADD, [Some(at.sum), Some(at.se), none], at.max)?,
            one(
                kind_sfpu::DIV,
                [0.0, 0.0],
                Broadcast::Col,
                [Some(at.s), Some(at.max), none],
                at.t,
            )?,
            pv,
        ]);
    }
    let scale_mask = sfpu_step(
        kind_sfpu::SCALE_MASK_FILL,
        [scale, f32::NEG_INFINITY],
        Broadcast::Row,
        at.s,
        at.mask,
        at.t,
    )?;
    let max = reduce_step(ReduceOp::Max, Some(-f32::MAX), at.t, at.max)?;
    let sub_exp = sfpu_step(
        kind_sfpu::SUB_EXP,
        [0.0, 0.0],
        Broadcast::Col,
        at.t,
        at.max,
        at.s,
    )?;
    let sum = reduce_step(ReduceOp::Sum, Some(f32::MIN_POSITIVE), at.s, at.sum)?;
    let div = sfpu_step(
        kind_sfpu::DIV,
        [0.0, 0.0],
        Broadcast::Col,
        at.s,
        at.sum,
        at.t,
    )?;
    Ok(vec![qk, scale_mask, max, sub_exp, sum, div, pv])
}
