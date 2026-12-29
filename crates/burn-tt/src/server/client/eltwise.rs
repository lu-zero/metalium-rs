//! Element-wise ops, over whole buffers and over blocks.

use crate::error::TtError;
use crate::server::ids::dims_of;
use crate::server::queue::submit;
use crate::server::{BlockArg, BufferId, PowArg};
use crate::TtDevice;

/// Element-wise on the device -- the whole op, both scalars, and a ternary
/// Element-wise on the device -- the whole op, both scalars, and a ternary
/// op's third operand -- without waiting: the result is `a`'s shape.
pub(crate) fn eltwise_op(
    device: TtDevice,
    op: tt_kernels::tensor::Eltwise,
    a: BufferId,
    b: Option<BufferId>,
    c: Option<BufferId>,
) -> (BufferId, [usize; 2]) {
    eltwise_op_as(device, op, a, b, c, false)
}

/// [`eltwise_op`], its F32 result rounded once to BF16 on the card where `bf16`
/// (`Engine::eltwise_op_as`), without waiting.
pub(crate) fn eltwise_op_as(
    device: TtDevice,
    op: tt_kernels::tensor::Eltwise,
    a: BufferId,
    b: Option<BufferId>,
    c: Option<BufferId>,
    bf16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "eltwise",
        device,
        dims_of(a),
        move || match bf16 {
            false => format!("element-wise {:#x}", op.kind),
            true => format!("element-wise {:#x}, a BF16 result", op.kind),
        },
        move |engine, ids| {
            let b = b.map(|b| ids.get(b)).transpose()?;
            let c = c.map(|c| ids.get(c)).transpose()?;
            match bf16 {
                false => engine.eltwise_op(op, ids.get(a)?, b, c),
                true => engine.eltwise_op_as(op, ids.get(a)?, b, c, true),
            }
        },
    )
}

/// [`eltwise_op_as`] of an element-wise chain (`tt_kernels::sfpu::chain`), without waiting:
/// the result is `dims`, `a`'s matrix or its one row where the chain sums rows
/// (`Chain::reduces`).
pub(crate) fn chain_op(
    device: TtDevice,
    op: tt_kernels::tensor::Eltwise,
    a: BufferId,
    b: Option<BufferId>,
    c: Option<BufferId>,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "eltwise",
        device,
        dims,
        move || format!("element-wise chain {:#x}", op.kind),
        move |engine, ids| {
            let b = b.map(|b| ids.get(b)).transpose()?;
            let c = c.map(|c| ids.get(c)).transpose()?;
            engine.eltwise_op(op, ids.get(a)?, b, c)
        },
    )
}

/// [`eltwise_op`] over blocks of resident buffers, without waiting: the
/// result is `a`'s block's dims, its F32 result rounded once to BF16 on the card where `bf16`
/// (`Engine::eltwise_blocks_as`).
pub(crate) fn eltwise_blocks_as(
    device: TtDevice,
    op: tt_kernels::tensor::Eltwise,
    a: BlockArg,
    b: Option<BlockArg>,
    c: Option<BlockArg>,
    bf16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "eltwise",
        device,
        a.dims,
        move || match bf16 {
            false => format!("element-wise {:#x} on blocks", op.kind),
            true => format!("element-wise {:#x} on blocks, a BF16 result", op.kind),
        },
        move |engine, ids| {
            let get = |x: BlockArg| -> Result<BlockArg, TtError> {
                Ok(BlockArg {
                    id: ids.get(x.id)?,
                    ..x
                })
            };
            let (b, c) = (b.map(get).transpose()?, c.map(get).transpose()?);
            match bf16 {
                false => engine.eltwise_blocks(op, get(a)?, b, c),
                true => engine.eltwise_blocks_as(op, get(a)?, b, c, true),
            }
        },
    )
}

/// Rotary position embedding as one op on the device, without waiting: `x`'s block's dims.
pub(crate) fn rope_blocks(
    device: TtDevice,
    x: BlockArg,
    cos: BlockArg,
    sin: BlockArg,
    head: usize,
    bf16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "rope",
        device,
        x.dims,
        move || format!("rope, heads of {head}"),
        move |engine, ids| {
            let get = |b: BlockArg| -> Result<BlockArg, TtError> {
                Ok(BlockArg {
                    id: ids.get(b.id)?,
                    ..b
                })
            };
            engine.rope_blocks(get(x)?, get(cos)?, get(sin)?, head, bf16)
        },
    )
}

/// `x^y` on the device, without waiting: `x`'s shape.
pub(crate) fn pow(device: TtDevice, x: BufferId, y: PowArg) -> (BufferId, [usize; 2]) {
    submit(
        "pow",
        device,
        dims_of(x),
        || "pow".into(),
        move |engine, ids| {
            let y = match y {
                PowArg::Tensor(t) => PowArg::Tensor(ids.get(t)?),
                PowArg::Int(t) => PowArg::Int(ids.get(t)?),
                s @ PowArg::Scalar(_) => s,
            };
            engine.pow(ids.get(x)?, y)
        },
    )
}

/// [`chain_op`] where `b` or `c` is a column-block operand of `spread`'s tiles a block
/// (`Session::eltwise3_spread`), without waiting: the result is `dims`, `a`'s matrix.
pub(crate) fn eltwise_spread(
    device: TtDevice,
    op: tt_kernels::tensor::Eltwise,
    a: BufferId,
    b: Option<BufferId>,
    c: Option<BufferId>,
    spread: [usize; 2],
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "eltwise",
        device,
        dims,
        move || format!("element-wise {:#x} over column blocks", op.kind),
        move |engine, ids| {
            let b = b.map(|b| ids.get(b)).transpose()?;
            let c = c.map(|c| ids.get(c)).transpose()?;
            engine.eltwise_spread(op, ids.get(a)?, b, c, spread)
        },
    )
}
