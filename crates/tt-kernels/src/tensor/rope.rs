//! Rotary position embedding as one op.

use std::sync::Arc;

use tt_isa::dm::record::TensorRef;
use tt_isa::dm::{record, TILE_SLOT};

use super::alloc::DramAlloc;
use super::eltwise::{bf16_result, eltwise_rows, result_elem, BlockOperand};
use super::error::{Result, TensorError};
use super::work::{runs, share_semaphore_init, Step, Work};
use super::{DramTensor, Elem};

/// Rotary position embedding in the rotate-half layout, as one op: `x cos + rotate(x) sin` over
/// the `[rows, cols]` block `x`, whose columns are heads of `head` columns each, `cos` and `sin`
/// laid out as `x` is (each head's table row), `sin` carrying `rotate_half`'s sign. `rotate(x)`
/// is each head's halves swapped, read as `x`'s own tiles at the swapped place: no copy. Each job
/// is two kernels on its run of tiles, `MUL` then `MUL_ADD` (`c + a b`, two roundings): bit for
/// bit the product, the product and the sum. `head / 2` must be whole tiles. `out` is the result's
/// type: `Elem::BF16` rounds the sum once in `Dst` and packs it BF16 (a BF16 KV cache's keys),
/// bit for bit the F32 result narrowed.
pub fn rope_blocks(
    alloc: &mut DramAlloc,
    x: BlockOperand<'_>,
    cos: BlockOperand<'_>,
    sin: BlockOperand<'_>,
    head: usize,
    units: usize,
    out: Elem,
) -> Result<Work> {
    rope_blocks_into(alloc, x, cos, sin, head, units, out, None)
}

/// [`rope_blocks`] with its result written into `into` where given (a tensor the caller holds or
/// a column view of one, `DramTensor::cols_view`), of `x`'s block's dims and the element `out`:
/// tensor parallelism's RoPE on each card's heads into its columns of a whole-width tensor
/// (`docs/guide/multi-card.md`). The work's `out` then owns none of `into`'s slots.
#[allow(clippy::too_many_arguments)]
pub fn rope_blocks_into(
    alloc: &mut DramAlloc,
    x: BlockOperand<'_>,
    cos: BlockOperand<'_>,
    sin: BlockOperand<'_>,
    head: usize,
    units: usize,
    out: Elem,
    into: Option<&DramTensor>,
) -> Result<Work> {
    use crate::sfpu::kernel::{self as sk, Formats, Operands};
    use crate::sfpu::ops::{code_for_rows, code_for_rows_as, kind_sfpu, Broadcast};
    let last = match out {
        Elem::F32 => Formats::FP32,
        Elem::BF16 => Formats {
            input: crate::sfpu::kernel::Input::Fp32,
            out: bf16_result(),
        },
        other => {
            return Err(TensorError::Elem {
                op: "RoPE's result".into(),
                got: other,
                wants: Elem::F32,
            })
        }
    };
    let [rows, cols] = x.dims;
    if head == 0 || head % 64 != 0 || cols % head != 0 || [cos.dims, sin.dims] != [x.dims; 2] {
        return Err(TensorError::Shape(format!(
            "RoPE over [{rows}, {cols}] in heads of {head}: halves of whole tiles, tables of x's \
             shape"
        )));
    }
    for t in [x.tensor, cos.tensor, sin.tensor] {
        t.expect("RoPE", Elem::F32)?;
    }
    let what = "a RoPE operand";
    let (rx, rc, rs) = (
        x.tensor_ref(what)?,
        cos.tensor_ref(what)?,
        sin.tensor_ref(what)?,
    );
    let shape = x.shape_only();
    let [rt, ct] = shape.grid();
    let (dt, half) = (head / 32, head / 64);
    let live = eltwise_rows(kind_sfpu::MUL_ADD, rows);
    let (_, mul) = code_for_rows(crate::kind::MUL, [0.0, 0.0], Broadcast::None, live)
        .ok_or_else(|| TensorError::Shape("no MUL program".into()))?;
    let (_, mul_add) = code_for_rows_as(
        kind_sfpu::MUL_ADD,
        [0.0, 0.0],
        Broadcast::None,
        live,
        last.out.quantized(),
    )
    .ok_or_else(|| TensorError::Shape("no MUL_ADD program".into()))?;
    // A run's slots: `x`, `cos`, `rotate(x)`, `sin`, the product and the result.
    let group = (((crate::l1::arena().len() / TILE_SLOT) as usize) / 6).min(64);
    let elem = result_elem(kind_sfpu::MUL_ADD, last);
    let out = match into {
        Some(t) => {
            if [t.rows, t.cols] != [rows, cols] || t.elem != elem {
                return Err(TensorError::Shape(format!(
                    "RoPE's [{rows}, {cols}] {elem:?} result into a [{}, {}] {:?} tensor",
                    t.rows, t.cols, t.elem
                )));
            }
            t.alias()
        }
        None => DramTensor::alloc_elem(alloc, rows, cols, elem)?,
    };
    let ro = out.tensor_ref();
    let mut jobs = Vec::new();
    for run in runs(rt * ct, units, group) {
        let len = run.len();
        let slots = len as u64 * TILE_SLOT;
        let base = tt_isa::l1::DATA.base;
        let [x_at, c_at, r_at, s_at, p_at, o_at] = std::array::from_fn(|k| base + k as u64 * slots);
        crate::l1::note_planned_top(o_at + slots);
        let planned = |operands| {
            sk::plan_layout(len, operands).map_err(|e| TensorError::Shape(e.to_string()))
        };
        let (pb, pt) = (planned(Operands::Binary)?, planned(Operands::Ternary)?);
        let product = sk::Layout {
            tiles: len,
            a_at: x_at,
            b_at: Some(c_at),
            b_once: false,
            b_per: None,
            c_at: None,
            out_at: p_at,
            sems: pb.sems,
            init: pb.init,
        };
        let sum = sk::Layout {
            tiles: len,
            a_at: r_at,
            b_at: Some(s_at),
            b_once: false,
            b_per: None,
            c_at: Some(p_at),
            out_at: o_at,
            sems: pt.sems,
            init: pt.init,
        };
        let (product_roles, product_loops) = sk::roles_code(&product, Operands::Binary, &mul);
        let (sum_roles, sum_loops) = sk::roles_code_as(&sum, Operands::Ternary, &mul_add, last);
        let read_run = |r: &TensorRef, at: u64| {
            [
                [
                    record::READ_RUN,
                    run.start as u32,
                    len as u32,
                    at as u32,
                    0,
                    ct as u32,
                    0,
                    0,
                ],
                r.encode()[0],
                r.encode()[1],
            ]
        };
        let mut gather = read_run(&rx, x_at).to_vec();
        gather.extend(read_run(&rc, c_at));
        gather.extend(read_run(&rs, s_at));
        // `rotate(x)`'s tile `n` is `x`'s tile across the head's halves.
        for n in 0..len {
            let t = run.start + n;
            let (i, j) = (t / ct, t % ct);
            let (h, k) = (j / dt, j % dt);
            let src = x
                .tensor
                .tile(x.at[0] / 32 + i, x.at[1] / 32 + h * dt + (k + half) % dt);
            gather.push([
                tt_isa::dm::op::READ,
                src.channel().index() as u32,
                (n % tt_isa::dram::PORTS as usize) as u32,
                src.offset() as u32,
                (r_at + n as u64 * TILE_SLOT) as u32,
                TILE_SLOT as u32,
                0,
                0,
            ]);
        }
        let scatter = [
            [
                record::WRITE_RUN,
                run.start as u32,
                len as u32,
                o_at as u32,
                0,
                0,
                0,
                0,
            ],
            ro.encode()[0],
            ro.encode()[1],
        ];
        let kernel = |roles, loops, init| Step::Kernel {
            roles: Arc::new(roles),
            init,
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        };
        let mut job = vec![
            Step::List {
                what: "rope gather",
                entries: gather,
            },
            kernel(product_roles, product_loops, product.init),
            Step::List {
                what: "rope product",
                entries: Vec::new(),
            },
            Step::List {
                what: "rope sum",
                entries: Vec::new(),
            },
            kernel(sum_roles, sum_loops, sum.init),
            Step::List {
                what: "rope scatter",
                entries: scatter.to_vec(),
            },
        ];
        share_semaphore_init(&mut job);
        jobs.push(job);
    }
    let desc = crate::graph::OpDesc::new("rope", [x.tensor, cos.tensor, sin.tensor], [&out]);
    Ok(Work { out, jobs, desc })
}
