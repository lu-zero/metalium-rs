//! Reductions over a dimension or a whole tensor, and the index of a row's extreme.

use super::*;

/// First extremum index, with the first NaN taking precedence. Index
/// metadata is constructed on the host; comparisons and selection stay
/// on the device. Only I32 output and rank-one/two inputs are supported.
pub fn float_argmax(tensor: TtTensor, dim: usize, out_dtype: IntDType) -> TtTensor {
    argextreme(tensor, dim, out_dtype, false)
}

/// First minimum index, with the same tie and NaN priority as argmax.
pub fn float_argmin(tensor: TtTensor, dim: usize, out_dtype: IntDType) -> TtTensor {
    argextreme(tensor, dim, out_dtype, true)
}

fn argextreme(tensor: TtTensor, dim: usize, out_dtype: IntDType, minimum: bool) -> TtTensor {
    let op = if minimum {
        "float_argmin"
    } else {
        "float_argmax"
    };
    let shape = tensor.shape().to_vec();
    if out_dtype != IntDType::I32
        || shape.is_empty()
        || dim >= shape.len()
        || shape[dim] == 0
        || shape[dim] > 8_388_608
        || !tensor.is_stored_f32()
        || !crate::server::supports_dram(tensor.device)
    {
        fail(
            op,
            format_args!("{}, dim={dim}, out_dtype={out_dtype:?}", context(&tensor)),
        );
    }
    // Up to a tile row of rows along their last dimension (a decode step's logits, or a
    // batch's, `[n <= 32, vocab]`), or any number of short ones: one native op
    // (`Session::argmax_row`), each row's choice
    // the composition's below. An argmin is the argmax of the negation, which keeps both the
    // ties and the NaNs where they were.
    let row = match shape[..] {
        [_] => true,
        [rows, cols] => dim == 1 && (rows <= 32 || cols <= 32 * tt_kernels::tensor::ARGMAX_RUN_MAX),
        _ => false,
    };
    if row && ARGMAX_ROW.load(std::sync::atomic::Ordering::Relaxed) {
        let device = tensor.device;
        let tensor = if minimum { float_neg(tensor) } else { tensor };
        let _part = crate::report::part("argmax/row");
        let d = plain_dram(&tensor);
        let rows = if shape.len() == 2 { shape[0] } else { 1 };
        let (id, dims) = crate::server::argmax_row(device, d.buffer.id, rows);
        let mut output = shape;
        output[dim] = 1;
        return device_result_shaped(
            device,
            id,
            dims,
            burn_backend::Shape::from(output),
            DType::I32,
        );
    }
    // More long rows than a tile row: a tile row at a time, each read where it lies.
    if ARGMAX_ROW.load(std::sync::atomic::Ordering::Relaxed)
        && matches!(shape[..], [rows, _] if rows > 32 && dim == 1)
    {
        let parts = (0..shape[0]).step_by(32).map(|first| {
            let end = shape[0].min(first + 32);
            let rows = [(first..end).into(), (0..shape[1]).into()];
            argextreme(float_slice(tensor.clone(), &rows), 1, out_dtype, minimum)
        });
        return super::int::int_cat(parts.collect(), 0);
    }
    if shape.len() > 2 {
        let packed = pack_axis(&tensor, dim).unwrap_or_else(|| fail(op, context(&tensor)));
        let selected = argextreme(packed, 1, out_dtype, minimum);
        let mut output = shape;
        output[dim] = 1;
        return repack_shape(&selected, output);
    }
    let tensor = if minimum { float_neg(tensor) } else { tensor };
    let axis = if shape.len() == 1 { 1 } else { dim };
    let dims = tensor.stored().expect("matrix");
    let tensor = reshaped(tensor, burn_backend::Shape::new(dims));
    let indices = (0..dims[0] * dims[1])
        .map(|i| {
            let index = if axis == 1 { i % dims[1] } else { i / dims[1] };
            -(index as f32)
        })
        .collect::<Vec<_>>();
    let bits = indices.into_iter().map(f32::to_bits).collect();
    let id = crate::server::metadata(tensor.device, bits, dims, Elem::F32);
    let indices = device_result(tensor.device, id, dims);
    let nan = device_eltwise(kind_sfpu::IS_NAN, 0.0, &tensor, None).expect("F32 predicate");
    let clean =
        device_eltwise(kind_sfpu::MASK_FILL, f32::NEG_INFINITY, &tensor, Some(&nan)).expect("mask");
    let max = float_max_dim(clean, axis);
    let unequal =
        device_eltwise(kind_sfpu::NE, 0.0, &tensor, Some(&max)).expect("comparison broadcast");
    let candidate = device_eltwise(
        kind_sfpu::MASK_FILL,
        f32::NEG_INFINITY,
        &indices,
        Some(&unequal),
    )
    .expect("mask");
    let best = float_max_dim(candidate, axis);
    let not_nan = device_eltwise(kind_sfpu::BOOL_NOT, 0.0, &nan, None).expect("predicate negation");
    let nan_indices = device_eltwise(
        kind_sfpu::MASK_FILL,
        f32::NEG_INFINITY,
        &indices,
        Some(&not_nan),
    )
    .expect("NaN index mask");
    let first_nan = float_max_dim(nan_indices, axis);
    let has_nan =
        device_eltwise(kind_sfpu::NE_S, f32::NEG_INFINITY, &first_nan, None).expect("NaN flag");
    let selected = device_op(
        tt_kernels::tensor::Eltwise {
            kind: kind_sfpu::MASK_WHERE,
            scalar: 0.0,
            scalar2: 0.0,
        },
        &best,
        Some(&has_nan),
        Some(&first_nan),
    )
    .expect("index selection");
    let positive = float_neg(selected);
    let index =
        device_eltwise(kind_sfpu::INDEX_TO_I32, 0.0, &positive, None).expect("native index cast");
    let mut output = shape;
    output[dim] = 1;
    reshaped(index, burn_backend::Shape::from(output))
}

/// All elements summed on the device: first the stored matrix's columns,
/// then its rows. Host F32 inputs are uploaded; unsupported inputs panic.
/// This native reduction uses the SFPU order.
pub fn float_sum(tensor: FloatTensor<TtBackend>) -> FloatTensor<TtBackend> {
    if let Some(result) = staged_full_reduce(&tensor, false) {
        return result;
    }
    native_full_sum(&tensor, "float_sum")
}

/// The full sum divided by the logical element count, on the device
/// where the data is. Padding is excluded by both reduction kernels.
pub fn float_mean(tensor: FloatTensor<TtBackend>) -> FloatTensor<TtBackend> {
    if let Some(result) = staged_full_reduce(&tensor, true) {
        return result;
    }
    let sum = native_full_sum(&tensor, "float_mean");
    let (id, dims) = crate::server::eltwise_op(
        tensor.device,
        tt_kernels::tensor::Eltwise {
            kind: kind_sfpu::DIV_SCALAR,
            scalar: tensor.shape().num_elements() as f32,
            scalar2: 0.0,
        },
        sum.to_dram().buffer.id,
        None,
        None,
    );
    device_result_shaped(
        tensor.device,
        id,
        dims,
        burn_backend::Shape::from(vec![1]),
        DType::F32,
    )
}

fn check_full_reduce(tensor: &TtTensor, op: &str) {
    assert!(
        tensor.is_stored_f32(),
        "{op}: native full reductions require a nonempty F32 tensor of rank one or more; got {:?} {:?}",
        tensor.dtype(),
        tensor.shape(),
    );
}

/// Mesh engines have no resident tensor storage. They still compute
/// reductions on the SFPU, staging their inputs and scalar result.
fn staged_full_reduce(tensor: &TtTensor, mean: bool) -> Option<TtTensor> {
    let op = if mean { "float_mean" } else { "float_sum" };
    check_full_reduce(tensor, op);
    if crate::server::supports_dram(tensor.device) {
        return None;
    }
    let values = tensor
        .host()
        .clone()
        .into_data()
        .to_vec::<f32>()
        .expect("checked F32 input");
    let value = crate::server::full_reduce(
        tensor.device,
        values,
        tensor.stored().expect("checked rank"),
        mean,
    );
    // HostBuffer holds the existing host storage representation.
    // Native kernels computed the value.
    Some(TtTensor::new(
        HostBuffer::from_data(TensorData::new(vec![value], [1])),
        tensor.device,
    ))
}

fn native_full_sum(tensor: &TtTensor, op: &str) -> TtTensor {
    use tt_kernels::sfpu::reduce::{Axis, ReduceOp};
    check_full_reduce(tensor, op);
    let device = tensor.device;
    let shape = tensor.shape().to_vec();
    // A full view has the same elements as its source, even when its
    // logical shape is stored differently: reduce the source directly.
    // Other views must be materialisable on the card.
    let d = match tensor.as_strided() {
        Some(view) if view.covers_source(&shape) => view.src.clone(),
        _ => tensor.to_dram().clone(),
    };
    // Preserve the full-sum's established scalar chunk order, even
    // though dimensional column reductions now support continuations.
    // Use the existing bounded chunk size for wider matrices;
    // block copies preserve ragged edges. The row sum already streams
    // long columns. Combine partial scalars in ascending column order.
    let max_cols = 32 * tt_kernels::sfpu::reduce::ROW_CHUNK;
    let [rows, cols] = [d.buffer.rows, d.buffer.cols];
    let mut acc: Option<TtTensor> = None;
    for first in (0..cols).step_by(max_cols) {
        let count = max_cols.min(cols - first);
        let chunk = if cols > max_cols {
            let (id, dims) = crate::server::copy_blocks(
                device,
                d.buffer.id,
                vec![crate::BlockMove {
                    from: [0, first],
                    to: [0, 0],
                    extent: [rows, count],
                    transposed: false,
                }],
                [rows, count],
            );
            Some(device_result(device, id, dims))
        } else {
            None
        };
        let source = chunk.as_ref().map_or(d.buffer.id, |t| {
            t.dram().expect("made on the device").buffer.id
        });
        let (id, dims) = crate::server::reduce(device, source, ReduceOp::Sum, Axis::Cols);
        let column = device_result(device, id, dims);
        let (id, dims) = crate::server::reduce(
            device,
            column.to_dram().buffer.id,
            ReduceOp::Sum,
            Axis::Rows,
        );
        let sum = device_result_shaped(
            device,
            id,
            dims,
            burn_backend::Shape::from(vec![1]),
            DType::F32,
        );
        acc = Some(match acc {
            None => sum,
            Some(prior) => {
                let (id, dims) = crate::server::eltwise_op(
                    device,
                    tt_kernels::tensor::Eltwise {
                        kind: kind::ADD,
                        scalar: 0.0,
                        scalar2: 0.0,
                    },
                    prior.to_dram().buffer.id,
                    Some(sum.to_dram().buffer.id),
                    None,
                );
                device_result_shaped(
                    device,
                    id,
                    dims,
                    burn_backend::Shape::from(vec![1]),
                    DType::F32,
                )
            }
        });
    }
    acc.expect("a nonempty stored matrix has at least one column chunk")
}

pub(in crate::ops) fn check_reduce_dim(tensor: &TtTensor, dim: usize, op: &str) {
    if dim >= tensor.shape().num_dims() || !tensor.is_stored_f32() {
        fail(op, format_args!("{}, axis={dim}", context(tensor)));
    }
}

/// The sum over rows (`dim` 0) of a matrix on the device stays there, in
/// Flex's order (`tt_kernels::sfpu::reduce::accumulate_in_order`).
/// Unsupported inputs fail with metadata.
pub fn float_sum_dim(tensor: FloatTensor<TtBackend>, dim: usize) -> FloatTensor<TtBackend> {
    check_reduce_dim(&tensor, dim, "float_sum_dim");
    use tt_kernels::sfpu::reduce::ReduceOp;
    if let Some(t) = device_reduce(&tensor, ReduceOp::Sum, dim) {
        return t;
    }
    if let Some(t) = device_sum_leading(&tensor, dim) {
        return t;
    }
    fail(
        "float_sum_dim",
        format_args!("tensor=({})", context(&tensor)),
    )
}

/// Direct product, including negative values and zero, on the SFPU.
pub fn float_prod_dim(tensor: TtTensor, dim: usize) -> TtTensor {
    check_reduce_dim(&tensor, dim, "float_prod_dim");
    device_reduce(&tensor, tt_kernels::sfpu::reduce::ReduceOp::Prod, dim)
        .unwrap_or_else(|| fail("float_prod_dim", context(&tensor)))
}

pub fn float_prod(tensor: TtTensor) -> TtTensor {
    reduce_all(
        tensor,
        tt_kernels::sfpu::reduce::ReduceOp::Prod,
        "float_prod",
    )
}

/// Reduce logical axes in descending order without flattening a strided view.
pub(crate) fn reduce_all(
    mut tensor: TtTensor,
    op: tt_kernels::sfpu::reduce::ReduceOp,
    name: &str,
) -> TtTensor {
    let rank = tensor.shape().num_dims();
    if rank == 0 {
        fail(name, context(&tensor));
    }
    for dim in (0..rank).rev() {
        tensor = device_reduce(&tensor, op, dim).unwrap_or_else(|| fail(name, context(&tensor)));
    }
    reshaped(tensor, burn_backend::Shape::from(vec![1]))
}

/// The mean along `dim`: the sum, then a multiplication by the count's
/// reciprocal -- each on the device where its operand is
/// ([`float_sum_dim`], `float_mul_scalar`; within one rounding of Flex's
/// division, inside the sum's own bound), when the tensor is on the
/// device; supported host inputs upload as needed.
pub fn float_mean_dim(tensor: FloatTensor<TtBackend>, dim: usize) -> FloatTensor<TtBackend> {
    check_reduce_dim(&tensor, dim, "float_mean_dim");
    let n = tensor.shape().to_vec()[dim];
    <TtBackend as FloatTensorOps<TtBackend>>::float_mul_scalar(
        float_sum_dim(tensor, dim),
        (1.0 / n as f32).into(),
    )
}

/// The maximum along `dim` of a device-resident matrix, on the SFPU
/// (exactly Flex's value; `step31_reduce`), unsupported inputs fail.
pub fn float_max_dim(tensor: FloatTensor<TtBackend>, dim: usize) -> FloatTensor<TtBackend> {
    check_reduce_dim(&tensor, dim, "float_max_dim");
    use tt_kernels::sfpu::reduce::ReduceOp;
    if let Some(t) = device_reduce(&tensor, ReduceOp::Max, dim) {
        return t;
    }
    fail(
        "float_max_dim",
        format_args!("tensor=({})", context(&tensor)),
    )
}

/// `tensor` reduced along `dim` on the SFPU (`Session::reduce`):
/// every logical axis of a nonempty F32 tensor. Matrix axes and existing
/// leading sums retain their order; other axes repack into matrix rows
/// and use the SFPU column fold. Only address metadata is host-side.
pub(crate) fn device_reduce(
    tensor: &TtTensor,
    op: tt_kernels::sfpu::reduce::ReduceOp,
    dim: usize,
) -> Option<TtTensor> {
    device_reduce_ungated(tensor, op, dim)
}

/// `clamp_min(reduce(tensor, dim), min)`, a softmax's guarded maximum and sum: one op over the
/// last dimension (`Session::reduce_then`, the clamp applied to the result before its pack),
/// bit for bit the two ops; the two ops elsewhere.
pub(crate) fn reduce_clamp_min(
    tensor: TtTensor,
    op: tt_kernels::sfpu::reduce::ReduceOp,
    dim: usize,
    min: f32,
) -> TtTensor {
    use tt_kernels::sfpu::reduce::{Axis, ReduceOp};
    let shape = tensor.shape().to_vec();
    let then = Some((kind_sfpu::CLAMP_MIN, min.to_bits()));
    let fits = dim + 1 == shape.len()
        && !shape.contains(&0)
        && tensor.is_storable()
        && tensor.elem() == Some(op.elem())
        && crate::server::supports_dram(tensor.device)
        && crate::tensor::stored_dims(&shape).is_some_and(|dims| {
            tt_kernels::tensor::reduce_then_fits(op, Axis::Cols, dims, then)
                || (op.any_order() || crate::numerics::reorders(tensor.device))
                    && tt_kernels::tensor::reduce_splits(op, dims, then)
        });
    if fits {
        let device = tensor.device;
        let d = plain_dram(&tensor);
        let mut out_shape = shape;
        out_shape[dim] = 1;
        let (id, dims) = crate::server::reduce_then(device, d.buffer.id, op, Axis::Cols, then);
        return device_result_shaped(
            device,
            id,
            dims,
            burn_backend::Shape::from(out_shape),
            tensor.dtype(),
        );
    }
    let reduced = match op {
        ReduceOp::Max => float::float_max_dim(tensor, dim),
        ReduceOp::Sum => float::float_sum_dim(tensor, dim),
        _ => unreachable!("a softmax's maximum or sum"),
    };
    float::float_clamp_min(reduced, min.into())
}

/// The sum over a leading dimension `dim` with nothing before it (`[n,
/// q.., c]`, every dimension before `dim` of size 1): in the matrix the
/// tensor is stored as, `n` consecutive blocks of `q` rows each, summed
/// in order. With `q = 1`, the sum over the matrix's rows; else, for `q`
/// whole tile rows, `+0` and the blocks' row views added one after
/// another -- both in Flex's order, exactly. Broadcast gradients take this path
/// (layer norm's scale and shift over `[b, s, d]`).
fn device_sum_leading(tensor: &TtTensor, dim: usize) -> Option<TtTensor> {
    use tt_kernels::sfpu::reduce::{Axis, ReduceOp};
    let shape = tensor.shape().to_vec();
    let rank = shape.len();
    if rank < 2 || dim >= rank || dim + 1 >= rank || !tensor.is_stored_f32() {
        return None;
    }
    if shape[..dim].iter().any(|&d| d != 1) || !crate::server::supports_dram(tensor.device) {
        return None;
    }
    let n = shape[dim];
    let q: usize = shape[dim + 1..rank - 1].iter().product();
    let c = shape[rank - 1];
    let device = tensor.device;
    let d = Some(tensor.to_dram()).filter(|d| !d.transposed)?.clone();
    let mut out_shape = shape.clone();
    out_shape[dim] = 1;
    let out_shape = burn_backend::Shape::from(out_shape);
    if q == 1 {
        let (id, dims) = crate::server::reduce(device, d.buffer.id, ReduceOp::Sum, Axis::Rows);
        return Some(device_result_shaped(
            device,
            id,
            dims,
            out_shape,
            DType::F32,
        ));
    }
    if q % 32 != 0 {
        return None;
    }
    let matrix = TtTensor::on_device(d, burn_backend::Shape::new([n * q, c]), DType::F32, device);
    let block = |i: usize| {
        row_view(
            &matrix,
            &[burn_backend::Slice::new(
                (i * q) as isize,
                Some(((i + 1) * q) as isize),
                1,
            )],
        )
    };
    // Flex's sum starts from `+0`: `0 + -0` is `+0`, which `x0 + x1`
    // would not give for two `-0`s.
    let mut acc = device_eltwise_ungated(kind::ADD_SCALAR, 0.0, &block(0)?, None)?;
    for i in 1..n {
        acc = device_eltwise_ungated(kind::ADD, 0.0, &acc, Some(&block(i)?))?;
    }
    let acc = acc.dram()?.clone();
    Some(TtTensor::on_device(acc, out_shape, DType::F32, device))
}

/// [`device_reduce`] without the size gate, for a composition.
pub(crate) fn device_reduce_ungated(
    tensor: &TtTensor,
    op: tt_kernels::sfpu::reduce::ReduceOp,
    dim: usize,
) -> Option<TtTensor> {
    use tt_kernels::sfpu::reduce::{Axis, ReduceOp};
    let device = tensor.device;
    let rank = tensor.shape().num_dims();
    if !tensor.is_storable()
        || tensor.elem() != Some(op.elem())
        || !crate::server::supports_dram(device)
    {
        return None;
    }
    let shape = tensor.shape().to_vec();
    if dim >= rank || shape.contains(&0) {
        return None;
    }
    // Retain the existing in-order leading-sum path when it applies.
    if op == ReduceOp::Sum && rank > 2 && dim + 1 < rank {
        if let Some(t) = device_sum_leading(tensor, dim) {
            return Some(t);
        }
    }
    let mut out_shape = shape.clone();
    out_shape[dim] = 1;
    let physical = crate::tensor::stored_dims(&out_shape)?;
    if (rank == 2 && dim == 0) || dim + 1 == rank {
        let d = plain_dram(tensor);
        let axis = if rank == 2 && dim == 0 {
            Axis::Rows
        } else {
            Axis::Cols
        };
        let (id, dims) = crate::server::reduce(device, d.buffer.id, op, axis);
        return Some(device_result_shaped(
            device,
            id,
            dims,
            burn_backend::Shape::from(out_shape),
            tensor.dtype(),
        ));
    }
    // Rows enumerate unreduced indices in logical order, columns the
    // reduced axis. Construct only addresses on the caller's thread.
    let view = tensor
        .as_strided()
        .unwrap_or_else(|| crate::views::Strided::of(tensor.to_dram(), &shape));
    let outputs = out_shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))?;
    let count = outputs.checked_mul(shape[dim])?;
    let mut sources = Vec::with_capacity(count);
    for output in 0..outputs {
        let mut remaining = output;
        let mut indices = vec![0; rank];
        for k in (0..rank).rev() {
            indices[k] = remaining % out_shape[k];
            remaining /= out_shape[k];
        }
        for index in 0..shape[dim] {
            indices[dim] = index;
            let flat = indices.iter().zip(&shape).fold(0, |n, (&i, &d)| n * d + i);
            sources.push(view.at(&shape, flat));
        }
    }
    let (id, dims) =
        crate::server::repack(device, view.src.buffer.id, sources, [outputs, shape[dim]]);
    let packed = device_view(device, id, dims, None, tensor.dtype());
    let (id, dims) = crate::server::reduce(device, packed.to_dram().buffer.id, op, Axis::Cols);
    let reduced = device_view(device, id, dims, None, tensor.dtype());
    if physical == dims {
        return Some(TtTensor::on_device(
            reduced.to_dram().clone(),
            burn_backend::Shape::from(out_shape),
            tensor.dtype(),
            device,
        ));
    }
    let (id, dims) = crate::server::repack(
        device,
        reduced.to_dram().buffer.id,
        (0..outputs).map(|i| [i, 0]).collect(),
        physical,
    );
    Some(device_result_shaped(
        device,
        id,
        dims,
        burn_backend::Shape::from(out_shape),
        tensor.dtype(),
    ))
}
