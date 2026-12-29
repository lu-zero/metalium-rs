//! Element-wise ops on the device: broadcasting, block views read where they lie, masks and
//! powers.

use super::*;

/// `mask ? value : tensor` for the raw-word kinds: the three operands broadcast to one shape
/// (device copies, as `expand` does), then one ternary SFPU op.
pub(super) fn mask_where_native(
    op: &str,
    kind: u32,
    tensor: TtTensor,
    mask: TtTensor,
    value: TtTensor,
) -> TtTensor {
    let fail_with = |why: &str| -> ! {
        fail(
            op,
            format_args!(
                "tensor=({}), mask=({}), value=({}): {why}",
                context(&tensor),
                context(&mask),
                context(&value)
            ),
        )
    };
    let shape = broadcast_shape(&tensor.shape().to_vec(), &mask.shape().to_vec())
        .and_then(|s| broadcast_shape(&s, &value.shape().to_vec()))
        .unwrap_or_else(|| fail_with("shapes do not broadcast"));
    let shape = burn_backend::Shape::from(shape);
    let (tensor, mask, value) = (
        expanded(&tensor, shape.clone(), op),
        expanded(&mask, shape.clone(), op),
        expanded(&value, shape, op),
    );
    let eltwise = tt_kernels::tensor::Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    };
    device_op(eltwise, &tensor, Some(&mask), Some(&value))
        .unwrap_or_else(|| fail_with("operands are not resident-compatible"))
}

/// `mask ? scalar : tensor`, `scalar` the raw 32-bit pattern (`f32::from_bits`, never a float
/// conversion).
pub(super) fn mask_fill_native(
    op: &str,
    kind: u32,
    bits: u32,
    tensor: TtTensor,
    mask: TtTensor,
) -> TtTensor {
    device_eltwise(kind, f32::from_bits(bits), &tensor, Some(&mask)).unwrap_or_else(|| {
        fail(
            op,
            format_args!("tensor=({}), mask=({})", context(&tensor), context(&mask)),
        )
    })
}

// Native approximations are held to the bounds in the SFPU operation gates.
// Supported inputs upload as needed; there is no reference-backend mode.

/// The shape `a` and `b` broadcast to (NumPy's rule, which Burn's binary ops
/// follow), or `None` if they do not.
/// Two operands of different shapes expanded to their broadcast shape by device
/// copies (`expanded`), for a binary kernel that takes equal shapes only. `None`
/// if the shapes already agree or do not broadcast.
pub(super) fn broadcast_pair(op: &str, a: &TtTensor, b: &TtTensor) -> Option<(TtTensor, TtTensor)> {
    if a.shape() == b.shape() {
        return None;
    }
    let shape =
        burn_backend::Shape::from(broadcast_shape(&a.shape().to_vec(), &b.shape().to_vec())?);
    Some((expanded(a, shape.clone(), op), expanded(b, shape, op)))
}

/// Read-in-place R1: [`device_op_as`] with each operand that is a broadcast view
/// (`TtTensor::as_broadcast`) taken as the tensor it repeats, where the op's result keeps its
/// shape: the op then broadcasts it itself (a row, a column or a block of the other's matrix) or
/// copies it as before. The same values either way. `None` if no operand is one, or if the op
/// does not take them so (the caller then makes the views matrices).
fn unbroadcast_operands(
    op: tt_kernels::tensor::Eltwise,
    a: &TtTensor,
    b: Option<&TtTensor>,
    c: Option<&TtTensor>,
    out: Option<DType>,
) -> Option<TtTensor> {
    let b = b?;
    // A third operand must have the first's shape: leave the first as it is then.
    let ua = if c.is_none() { a.as_broadcast() } else { None };
    let ub = b.as_broadcast();
    if ua.is_none() && ub.is_none() {
        return None;
    }
    let (sa, sb) = (a.shape().to_vec(), b.shape().to_vec());
    let shape = broadcast_shape(&sa, &sb)?;
    let keeps = |x: &TtTensor, other: &[usize]| {
        broadcast_shape(&x.shape().to_vec(), other).is_some_and(|s| s == shape)
    };
    let ub = ub.filter(|u| keeps(u, &sa));
    let ua = ua.filter(|u| keeps(u, &ub.as_ref().map_or(sb.clone(), |u| u.shape().to_vec())));
    if ua.is_none() && ub.is_none() {
        return None;
    }
    device_op_as(
        op,
        ua.as_ref().unwrap_or(a),
        Some(ub.as_ref().unwrap_or(b)),
        c,
        out,
    )
}

pub(super) fn broadcast_shape(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let n = a.len().max(b.len());
    let at = |s: &[usize], i: usize| (i + s.len()).checked_sub(n).map_or(1, |j| s[j]);
    (0..n)
        .map(|i| match (at(a, i), at(b, i)) {
            (x, y) if x == y || y == 1 => Some(x),
            (1, y) => Some(y),
            _ => None,
        })
        .collect()
}

/// Run supported stored dtypes and broadcast shapes on the device, uploading
/// inputs and copying transposed layouts as needed. Return `None` when the
/// engine or kernel cannot handle the inputs; callers report their metadata.
pub(super) fn device_eltwise(
    kind: u32,
    scalar: f32,
    a: &TtTensor,
    b: Option<&TtTensor>,
) -> Option<TtTensor> {
    device_eltwise_ungated(kind, scalar, a, b)
}

/// [`device_eltwise`] for native compositions: for a composition that has
/// already decided, on its whole input, to run on the device, or one that is
/// exact as composed (a gather's masked sum).
pub(super) fn device_eltwise_ungated(
    kind: u32,
    scalar: f32,
    a: &TtTensor,
    b: Option<&TtTensor>,
) -> Option<TtTensor> {
    let op = tt_kernels::tensor::Eltwise {
        kind,
        scalar,
        scalar2: 0.0,
    };
    device_op_ungated(op, a, b, None)
}

/// [`device_eltwise`] with the whole op (both scalars) and a ternary op's
/// third operand, `a`'s shape.
pub(super) fn device_op(
    op: tt_kernels::tensor::Eltwise,
    a: &TtTensor,
    b: Option<&TtTensor>,
    c: Option<&TtTensor>,
) -> Option<TtTensor> {
    device_op_ungated(op, a, b, c)
}

fn device_op_ungated(
    op: tt_kernels::tensor::Eltwise,
    a: &TtTensor,
    b: Option<&TtTensor>,
    c: Option<&TtTensor>,
) -> Option<TtTensor> {
    device_op_as(op, a, b, c, None)
}

/// [`device_op_ungated`] with its result's dtype asked for: `None` the op's own; `Some(BF16)` for
/// an op whose result is F32 on F32 operands rounds it once on the card before its BF16 pack
/// (`Session::eltwise3_as`), bit for bit the op then `cast_native(.., BF16)`, as one op. `None`
/// returned where the op does not run so (the caller composes it).
pub(crate) fn device_op_as(
    op: tt_kernels::tensor::Eltwise,
    a: &TtTensor,
    b: Option<&TtTensor>,
    c: Option<&TtTensor>,
    out: Option<DType>,
) -> Option<TtTensor> {
    use tt_kernels::kind as k;
    let kind = op.kind;
    let device = a.device;
    if let Some(t) = unbroadcast_operands(op, a, b, c, out) {
        return Some(t);
    }
    // Any rank: each operand as the matrix it is stored as
    // (`crate::tensor::stored_dims`), of the element type the kind computes on.
    let sig = tt_kernels::sfpu::ops::elems(kind);
    // BF16 operands (roadmap W1, native BF16 arithmetic): read as they lie where the kind takes
    // F32 alone and every operand is BF16 -- the op is then its widened op rounded once
    // (`Session::eltwise3`), the composition below bit for bit -- else widened and narrowed.
    let operands = || [Some(a), b, c].into_iter().flatten();
    // The free-op probe (`crate::probe`) before any path the op could take: a kind that keeps its
    // element type, its result the operands' broadcast shape in the asked-for (or `a`'s) dtype.
    if sig.inputs.first() == Some(&sig.out) {
        let shape = operands().try_fold(a.shape().to_vec(), |s, t| broadcast_shape(&s, &t.shape()));
        if let Some(shape) = shape {
            let all: Vec<&TtTensor> = operands().collect();
            let dtype = out.unwrap_or(a.dtype());
            if let Some(t) = crate::probe::freed(&all, &shape.into(), dtype, device) {
                return Some(t);
            }
        }
    }
    let bf16 = operands().any(|t| t.dtype() == DType::BF16);
    let rounded = match out {
        None => false,
        Some(DType::BF16) if !bf16 && sig.out == Elem::F32 => true,
        Some(_) => return None,
    };
    if bf16 {
        let all_f32 = sig.inputs.iter().all(|&e| e == Elem::F32);
        let all_bf16 = operands().all(|t| t.dtype() == DType::BF16);
        // A row broadcast has no BF16 form in the kernel (`sfpu::kernel::widened_rows`).
        let row = |x: &TtTensor, y: &TtTensor| {
            matches!(
                (x.stored(), y.stored()),
                (Some([xr, _]), Some([1, _])) if xr != 1
            ) && x.shape() != y.shape()
        };
        let rows = b.is_some_and(|b| row(a, b) || row(b, a));
        if !(all_f32 && all_bf16 && !rows) || kind == k::ADD_ROW {
            return bf16_widened(op, a, b, c);
        }
    }
    let fits = |t: &TtTensor, i: usize| {
        let elem = match t.dtype() {
            DType::BF16 => Some(Elem::F32),
            _ => t.elem(),
        };
        t.is_storable() && elem == sig.inputs.get(i).copied() && t.device == device
    };
    if !fits(a, 0) || b.is_some_and(|b| !fits(b, 1)) || c.is_some_and(|c| !fits(c, 2)) {
        return None;
    }
    if c.is_some_and(|c| c.shape() != a.shape()) {
        return None;
    }
    let (input, output) = (sig.inputs[0], sig.out);
    if !crate::server::supports_dram(device) {
        return None;
    }
    if let Some(t) = view_op(op, a, b, c, rounded) {
        return Some(t);
    }
    let (sa, sb) = (a.shape().to_vec(), b.map(|b| b.shape().to_vec()));
    let broadcasts = tt_kernels::sfpu::ops::broadcasts(kind);
    // `b` the same shape, or one that broadcasts to `a` as one row or one
    // column of `a`'s matrix: a row is `b` with every leading dimension 1, a
    // column `b` with `a`'s leading dimensions and a last of 1. Read on the
    // matrices, then held to the broadcast's own shape -- `[6, 1, 4] + [6, 1]`
    // is a column of `[6, 4]` by the matrices, but `[6, 6, 4]` by the rule.
    // For an op that commutes bit for bit (addition, multiplication) the
    // broadcast operand may be on the left. The session reads which from the
    // matrices.
    let broadcast_of = |x: &[usize], y: &[usize]| {
        let ([xr, xc], [yr, yc]) = (
            crate::tensor::stored_dims(x).expect("checked"),
            crate::tensor::stored_dims(y).expect("checked"),
        );
        ((yr == 1 && yc == xc) || (yc == 1 && yr == xr) || block_of(x, y))
            && broadcast_shape(x, y).is_some_and(|s| s == x)
    };
    let (a, b) = match &sb {
        None => (a, b),
        Some(s) if *s == sa => (a, b),
        Some(s) if broadcasts && broadcast_of(&sa, s) => (a, b),
        Some(s) if matches!(kind, k::ADD | k::MUL) && broadcast_of(s, &sa) => (b?, Some(a)),
        Some(s) if broadcasts => {
            let shape = broadcast_shape(&sa, s)?;
            if shape != sa {
                let lhs = expanded(a, burn_backend::Shape::from(shape), "broadcast");
                return device_op_as(op, &lhs, b, c, out);
            }
            let rhs = expanded(b?, a.shape(), "broadcast");
            return device_op_as(op, a, Some(&rhs), c, out);
        }
        _ => return None,
    };
    // The input's own dtype where the element type is kept (a bool's store
    // among them), else the output's.
    let dtype = if rounded {
        DType::BF16
    } else if output == input {
        a.dtype()
    } else {
        match output {
            Elem::F32 => DType::F32,
            Elem::I32 => DType::I32,
            Elem::Bool => DType::Bool(burn_backend::BoolStore::Native),
            Elem::Packed(_) => unreachable!("no element-wise op makes a stored packed weight"),
        }
    };
    let (da, db, dc) = (plain_dram(a), b.map(plain_dram), c.map(plain_dram));
    let (id, dims) = crate::server::eltwise_op_as(
        device,
        op,
        da.buffer.id,
        db.as_ref().map(|d| d.buffer.id),
        dc.as_ref().map(|d| d.buffer.id),
        rounded,
    );
    Some(device_result_shaped(device, id, dims, a.shape(), dtype))
}

/// [`device_op_ungated`] on BF16 operands it does not read natively: each widened, the op in F32,
/// an F32 result narrowed once -- the composition burn-tt runs for any BF16 op it has no native
/// form of.
fn bf16_widened(
    op: tt_kernels::tensor::Eltwise,
    a: &TtTensor,
    b: Option<&TtTensor>,
    c: Option<&TtTensor>,
) -> Option<TtTensor> {
    let wide = |t: &TtTensor| float_compute_input(t.clone());
    let (wa, wb, wc) = (wide(a), b.map(wide), c.map(wide));
    let out = device_op_ungated(op, &wa, wb.as_ref(), wc.as_ref())?;
    // The result's dtype is `a`'s where the kind keeps its element type, as the native op's is.
    Some(match (out.dtype(), a.dtype()) {
        (DType::F32, DType::BF16) => cast_native(out, DType::BF16),
        _ => out,
    })
}

/// Whether `y` broadcasts to `x` as a block of whole tile rows repeated down `x`'s matrix
/// (`tt_kernels::sfpu::ops::Broadcast::Block`): `y` is 1 on a run of `x`'s leading dimensions and
/// equal to `x` on the rest (`[1, 1, R, C]` against `[1, kv_heads, R, C]`, a grouped-query mask
/// over each key/value head's scores), so `y`'s matrix is `x`'s first block of rows, and its rows
/// are whole tiles. Not a dimension of 1 between others: `[kv_heads, 1, C]` against `[kv_heads,
/// R, C]` repeats each row, not the block.
pub(super) fn block_of(x: &[usize], y: &[usize]) -> bool {
    if y.len() > x.len() || x.len() < 2 {
        return false;
    }
    let mut padded = vec![1; x.len() - y.len()];
    padded.extend_from_slice(y);
    let Some(lead) = padded.iter().position(|&d| d != 1) else {
        return false;
    };
    let rows: usize = x[lead..x.len() - 1].iter().product();
    lead > 0
        && padded[lead..] == x[lead..]
        && x[..lead].iter().product::<usize>() > 1
        && rows % 32 == 0
}

/// `t`'s view and the block of its buffer it is, if it is one the card reads
/// where it lies (`Strided::as_block`: each element a different element of
/// a block on tile boundaries, every one of them named): an element-wise op
/// on it is the op on that block, whatever order the view reads it in. A
/// convolution's NHWC output viewed as NCHW is one (the whole buffer), and so
/// is a gate's columns of a fused projection, or the heads of `q` along its
/// row.
pub(super) fn block_view(t: &TtTensor) -> Option<(crate::views::Strided, [usize; 2])> {
    if !t.is_view() {
        return None;
    }
    let v = t.as_strided()?;
    if v.src.transposed || v.src.buffer.storage != crate::storage::StorageFormat::F32 {
        return None;
    }
    let dims = v.as_block(&t.shape().to_vec())?;
    Some((v, dims))
}

/// `x` broadcast to `shape` and laid out as `strides` lay a tensor of
/// `shape` out (a view's layout, filling a block one to one): a view of a new
/// buffer, built by whole-tile copies of `x` (`Strided::layout_moves`), and
/// kept beside `x` ([`TtTensor::derived`]) for every op that meets it in the
/// same layout. RoPE's `[1, 1, t, d]` table against heads laid along a
/// projection's columns is `h` copies of each of its tiles. `None` where the
/// tiles do not line up (a dimension of 16 columns) or `x` is not F32.
pub(super) fn relaid(x: &TtTensor, shape: &[usize], strides: &[[usize; 2]]) -> Option<TtTensor> {
    let sx = x.shape().to_vec();
    if sx.len() > shape.len() || x.dtype() != DType::F32 {
        return None;
    }
    let src = match x.as_strided() {
        Some(v) => v,
        None => crate::views::Strided::of(&plain_dram(x), &sx),
    };
    if src.src.transposed || src.src.buffer.storage != crate::storage::StorageFormat::F32 {
        return None;
    }
    let lead = shape.len() - sx.len();
    let expanded = crate::views::Strided {
        strides: (0..shape.len())
            .map(|k| {
                if k < lead || sx[k - lead] == 1 {
                    [0, 0]
                } else {
                    src.strides[k - lead]
                }
            })
            .collect(),
        ..src.clone()
    };
    let (dims, moves) =
        crate::views::Strided::layout_moves(&[(&expanded, shape)], 0, shape, strides)?;
    let key = format!("laid out as {shape:?} {strides:?}");
    let (device, shape, strides) = (
        x.device,
        burn_backend::Shape::from(shape.to_vec()),
        strides.to_vec(),
    );
    Some(x.derived(key, move |_| {
        let (id, dims) = crate::server::copy_blocks(device, src.src.buffer.id, moves, dims);
        let out = device_view(device, id, dims, None, DType::F32)
            .to_dram()
            .clone();
        TtTensor::view(
            crate::views::Strided {
                src: out,
                base: [0, 0],
                strides,
            },
            shape,
            DType::F32,
            device,
        )
    }))
}

/// An element-wise op on a block view ([`block_view`]) run on that block of
/// its buffer, the result a view of the output buffer with the same strides:
/// no datum moves to put the view in row-major order first. Every other
/// operand of the same shape is laid out alike -- a block view, or a plain
/// tensor, of the same block dimensions and the same strides on each
/// dimension longer than one (a gate's columns times the plain
/// `sigmoid` of them) -- or broadcasts as one row or one column of the block:
/// its dimensions longer than one are exactly those the view lays along the
/// block's columns (or rows), in the order the view lays them -- a
/// BatchNorm's `[1, C, 1, 1]` against an NHWC activation is a row of `C`.
/// Operands that are whole buffers run as any element-wise op does; a block
/// inside a buffer is read where it lies (`server::eltwise_blocks`), except
/// in the matrix element-wise mode and for integer division, which read whole
/// buffers. `None` for anything else (the caller materialises the view).
fn view_op(
    op: tt_kernels::tensor::Eltwise,
    a: &TtTensor,
    b: Option<&TtTensor>,
    c: Option<&TtTensor>,
    rounded: bool,
) -> Option<TtTensor> {
    use crate::server::BlockArg;
    use tt_kernels::kind as k;
    let kind = op.kind;
    let (a, b, (v, [rows, cols])) = if let Some(l) = block_view(a) {
        (a, b, l)
    } else {
        let rhs = b?;
        let l = block_view(rhs)?;
        if rhs.shape() == a.shape() {
            (a, b, l)
        } else if c.is_none() && matches!(kind, k::ADD | k::MUL) {
            // A commuting op with the view on the right.
            (rhs, Some(a), l)
        } else {
            return None;
        }
    };
    let sa = a.shape().to_vec();
    let broadcasts = tt_kernels::sfpu::ops::broadcasts(kind);
    // Each operand's block, whether it is its whole buffer, and the buffer,
    // kept alive until the op is queued (a broadcast row made here has no
    // other owner).
    let whole = |d: crate::tensor::DramRef| {
        let arg = BlockArg {
            id: d.buffer.id,
            at: [0, 0],
            dims: [d.buffer.rows, d.buffer.cols],
        };
        (arg, true, d)
    };
    let operand =
        |x: &TtTensor, broadcast: bool| -> Option<(BlockArg, bool, crate::tensor::DramRef)> {
            if x.device != a.device {
                return None;
            }
            let sx = x.shape().to_vec();
            if sx == sa {
                let (w, dims) = if x.is_view() {
                    block_view(x)?
                } else {
                    let d = plain_dram(x);
                    if d.buffer.storage != crate::storage::StorageFormat::F32 {
                        return None;
                    }
                    let dims = [d.buffer.rows, d.buffer.cols];
                    (crate::views::Strided::of(&d, &sx), dims)
                };
                let same = dims == [rows, cols]
                    && sa
                        .iter()
                        .zip(v.strides.iter().zip(&w.strides))
                        .all(|(&n, (s, t))| n == 1 || s == t);
                let entire = w.base == [0, 0] && dims == [w.src.buffer.rows, w.src.buffer.cols];
                let arg = BlockArg {
                    id: w.src.buffer.id,
                    at: w.base,
                    dims,
                };
                return same.then_some((arg, entire, w.src));
            }
            if !broadcast || sx.len() > sa.len() {
                return None;
            }
            // `x`'s dimensions right-aligned to `a`'s: the ones longer than one
            // must be `a`'s, and all of `a`'s along one axis of the block.
            let lead = sa.len() - sx.len();
            let long: Vec<usize> = (0..sa.len())
                .filter(|&d| d >= lead && sx[d - lead] != 1)
                .collect();
            if long.iter().any(|&d| sx[d - lead] != sa[d]) {
                return None;
            }
            for axis in 0..2 {
                let along = |d: usize| v.strides[d][axis] > 0 && v.strides[d][1 - axis] == 0;
                let spans: Vec<usize> = (0..sa.len()).filter(|&d| sa[d] > 1 && along(d)).collect();
                if spans.is_empty() || spans != long {
                    continue;
                }
                // In `x`'s row-major order: the last dimension stride 1.
                let mut stride = 1;
                for &d in long.iter().rev() {
                    if v.strides[d][axis] != stride {
                        stride = 0;
                        break;
                    }
                    stride *= sa[d];
                }
                if stride != [rows, cols][axis] {
                    continue;
                }
                let dims = if axis == 1 { [1, cols] } else { [rows, 1] };
                // Already that row (or column) of a buffer, read in order: a
                // parameter `[C]` viewed as `[1, C, 1, 1]`.
                if let Some(w) = x.as_strided() {
                    let n = dims[0] * dims[1];
                    if w.base == [0, 0]
                        && !w.src.transposed
                        && [w.src.buffer.rows, w.src.buffer.cols] == dims
                        && (0..n).all(|f| w.at(&sx, f) == if axis == 1 { [0, f] } else { [f, 0] })
                    {
                        return Some(whole(w.src));
                    }
                }
                // As every reshape is routed: a matrix made on the device is copied there into its
                // one row or column.
                let shape = burn_backend::Shape::new(dims);
                let flat = float::reshaped_strided(x, &shape)
                    .unwrap_or_else(|| reshaped(x.clone(), shape));
                return Some(whole(plain_dram(&flat)));
            }
            // Neither: `x` laid out in the view's own layout by tile copies,
            // kept beside it (RoPE's `cos` over a projection's heads, made
            // once a step and read by every layer).
            // (A plain tensor where the layout is a plain one.)
            let laid = relaid(x, &sa, &v.strides)?;
            let d = match block_view(&laid) {
                Some((w, _)) => w.src,
                None => plain_dram(&laid),
            };
            ([d.buffer.rows, d.buffer.cols] == [rows, cols]).then(|| whole(d))
        };
    let da = operand(a, false)?;
    let db = match b {
        Some(b) => Some(operand(b, broadcasts)?),
        None => None,
    };
    let dc = match c {
        Some(c) => Some(operand(c, false)?),
        None => None,
    };
    let device = a.device;
    let all_whole = [Some(&da), db.as_ref(), dc.as_ref()]
        .into_iter()
        .flatten()
        .all(|(_, w, _)| *w);
    let _held = (&da.2, db.as_ref().map(|d| &d.2), dc.as_ref().map(|d| &d.2));
    let (da, db, dc) = (da.0, db.as_ref().map(|d| d.0), dc.as_ref().map(|d| d.0));
    let (id, dims) = if all_whole {
        crate::server::eltwise_op_as(
            device,
            op,
            da.id,
            db.map(|d| d.id),
            dc.map(|d| d.id),
            rounded,
        )
    } else if tt_kernels::sfpu::integer::divides(kind)
        || matches!(
            crate::server::elementwise_mode(device),
            crate::ElementwiseMode::Matrix { .. }
        )
    {
        return None;
    } else {
        crate::server::eltwise_blocks_as(device, op, da, db, dc, rounded)
    };
    let sig = tt_kernels::sfpu::ops::elems(kind);
    let dtype = if rounded {
        DType::BF16
    } else if sig.out == sig.inputs[0] {
        a.dtype()
    } else {
        match sig.out {
            Elem::F32 => DType::F32,
            Elem::I32 => DType::I32,
            Elem::Bool => DType::Bool(burn_backend::BoolStore::Native),
            Elem::Packed(_) => unreachable!("no element-wise op makes a stored packed weight"),
        }
    };
    let out = device_view(device, id, dims, None, dtype).to_dram().clone();
    Some(TtTensor::view(
        crate::views::Strided {
            src: out,
            base: [0, 0],
            strides: v.strides,
        },
        a.shape(),
        dtype,
        device,
    ))
}

/// What [`device_pow`] raises to.
#[derive(Copy, Clone)]
pub(super) enum PowY<'a> {
    Tensor(&'a TtTensor),
    Scalar(f32),
    Int(&'a TtTensor),
}

/// `x^y` on the device (`tt_kernels::session::Session::pow`, one op), if
/// that is where the data is -- `x` an `F32` tensor, `y` one of its shape (or
/// an `I32` one) or a scalar, one of them already on the device, none a
/// transposed view; an approximation, so gated as [`device_eltwise`] gates
/// one. `None` otherwise.
pub(super) fn device_pow(x: &TtTensor, y: PowY<'_>) -> Option<TtTensor> {
    let device = x.device;
    if !x.is_storable() || x.elem() != Some(Elem::F32) {
        return None;
    }
    let yt = match y {
        PowY::Tensor(t) | PowY::Int(t) => {
            let want = if matches!(y, PowY::Int(_)) {
                Elem::I32
            } else {
                Elem::F32
            };
            if t.elem() != Some(want) || t.shape() != x.shape() || t.device != device {
                return None;
            }
            Some(t)
        }
        PowY::Scalar(_) => None,
    };
    if !crate::server::supports_dram(device) {
        return None;
    }
    let dx = x.to_dram();
    let dy = yt.map(|t| t.to_dram());
    if dx.transposed || dy.is_some_and(|d| d.transposed) {
        return None;
    }
    let arg = match y {
        PowY::Tensor(_) => crate::server::PowArg::Tensor(dy?.buffer.id),
        PowY::Int(_) => crate::server::PowArg::Int(dy?.buffer.id),
        PowY::Scalar(v) => crate::server::PowArg::Scalar(v),
    };
    let (id, dims) = crate::server::pow(device, dx.buffer.id, arg);
    Some(device_result_shaped(
        device,
        id,
        dims,
        x.shape(),
        DType::F32,
    ))
}
