//! Burn's integer tensor ops.

pub use super::index::{int_gather_nd, int_matmul, int_scatter_nd};
pub use super::scan::{int_cummax, int_cummin, int_cumprod, int_cumsum};
pub use super::sort::{int_argsort, int_argtopk, int_sort, int_sort_with_indices, int_topk};
use super::*;
use burn_backend::Scalar;

pub fn int_gather(dim: usize, tensor: TtTensor, indices: TtTensor) -> TtTensor {
    gather_native(dim, tensor, indices)
}
pub fn int_select(tensor: TtTensor, dim: usize, indices: TtTensor) -> TtTensor {
    select_native(tensor, dim, indices)
}
pub fn int_scatter_add(
    dim: usize,
    tensor: TtTensor,
    indices: TtTensor,
    value: TtTensor,
) -> TtTensor {
    scatter_add_native(dim, tensor, indices, value)
}
pub fn int_select_add(
    tensor: TtTensor,
    dim: usize,
    indices: TtTensor,
    value: TtTensor,
) -> TtTensor {
    select_add_native(tensor, dim, indices, value)
}
use num_traits::ToPrimitive;

pub fn int_add(lhs: TtTensor, rhs: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::INT_ADD, 0.0, &lhs, Some(&rhs)).unwrap_or_else(|| {
        fail(
            "int_add",
            format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
        )
    })
}
pub fn int_add_scalar(lhs: TtTensor, rhs: burn_backend::Scalar) -> TtTensor {
    let bits = rhs.to_i64().expect("integer scalar") as i32 as u32;
    device_eltwise(kind_sfpu::INT_ADD_S, f32::from_bits(bits), &lhs, None)
        .unwrap_or_else(|| fail("int_add_scalar", context(&lhs)))
}
pub fn int_sub(lhs: TtTensor, rhs: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::INT_SUB, 0.0, &lhs, Some(&rhs)).unwrap_or_else(|| {
        fail(
            "int_sub",
            format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
        )
    })
}
pub fn int_sub_scalar(lhs: TtTensor, rhs: burn_backend::Scalar) -> TtTensor {
    let bits = rhs.to_i64().expect("integer scalar") as i32 as u32;
    device_eltwise(kind_sfpu::INT_SUB_S, f32::from_bits(bits), &lhs, None)
        .unwrap_or_else(|| fail("int_sub_scalar", context(&lhs)))
}
pub fn int_mul(lhs: TtTensor, rhs: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::INT_MUL, 0.0, &lhs, Some(&rhs)).unwrap_or_else(|| {
        fail(
            "int_mul",
            format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
        )
    })
}
pub fn int_mul_scalar(lhs: TtTensor, rhs: burn_backend::Scalar) -> TtTensor {
    let bits = rhs.to_i64().expect("integer scalar") as i32 as u32;
    device_eltwise(kind_sfpu::INT_MUL_S, f32::from_bits(bits), &lhs, None)
        .unwrap_or_else(|| fail("int_mul_scalar", context(&lhs)))
}

pub fn int_div(lhs: TtTensor, rhs: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::INT_DIV, 0.0, &lhs, Some(&rhs))
        .unwrap_or_else(|| fail("div(int)", context(&lhs)))
}
pub fn int_remainder(lhs: TtTensor, rhs: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::INT_REM, 0.0, &lhs, Some(&rhs))
        .unwrap_or_else(|| fail("remainder(int)", context(&lhs)))
}
pub fn int_div_scalar(lhs: TtTensor, rhs: burn_backend::Scalar) -> TtTensor {
    let bits = rhs.to_i64().expect("integer scalar") as i32 as u32;
    device_eltwise(kind_sfpu::INT_DIV_S, f32::from_bits(bits), &lhs, None)
        .unwrap_or_else(|| fail("div_scalar(int)", context(&lhs)))
}
pub fn int_remainder_scalar(lhs: TtTensor, rhs: burn_backend::Scalar) -> TtTensor {
    let bits = rhs.to_i64().expect("integer scalar") as i32 as u32;
    device_eltwise(kind_sfpu::INT_REM_S, f32::from_bits(bits), &lhs, None)
        .unwrap_or_else(|| fail("remainder_scalar(int)", context(&lhs)))
}
pub fn bitwise_and(lhs: TtTensor, rhs: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::INT_AND, 0.0, &lhs, Some(&rhs)).unwrap_or_else(|| {
        fail(
            "bitwise_and",
            format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
        )
    })
}
pub fn bitwise_and_scalar(lhs: TtTensor, rhs: burn_backend::Scalar) -> TtTensor {
    let bits = rhs.to_i64().expect("integer scalar") as i32 as u32;
    device_eltwise(kind_sfpu::INT_AND_S, f32::from_bits(bits), &lhs, None)
        .unwrap_or_else(|| fail("bitwise_and_scalar", context(&lhs)))
}
pub fn bitwise_or(lhs: TtTensor, rhs: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::INT_OR, 0.0, &lhs, Some(&rhs)).unwrap_or_else(|| {
        fail(
            "bitwise_or",
            format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
        )
    })
}
pub fn bitwise_or_scalar(lhs: TtTensor, rhs: burn_backend::Scalar) -> TtTensor {
    let bits = rhs.to_i64().expect("integer scalar") as i32 as u32;
    device_eltwise(kind_sfpu::INT_OR_S, f32::from_bits(bits), &lhs, None)
        .unwrap_or_else(|| fail("bitwise_or_scalar", context(&lhs)))
}
pub fn bitwise_xor(lhs: TtTensor, rhs: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::INT_XOR, 0.0, &lhs, Some(&rhs)).unwrap_or_else(|| {
        fail(
            "bitwise_xor",
            format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
        )
    })
}
pub fn bitwise_xor_scalar(lhs: TtTensor, rhs: burn_backend::Scalar) -> TtTensor {
    let bits = rhs.to_i64().expect("integer scalar") as i32 as u32;
    device_eltwise(kind_sfpu::INT_XOR_S, f32::from_bits(bits), &lhs, None)
        .unwrap_or_else(|| fail("bitwise_xor_scalar", context(&lhs)))
}
pub fn bitwise_left_shift(lhs: TtTensor, rhs: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::INT_SHL, 0.0, &lhs, Some(&rhs)).unwrap_or_else(|| {
        fail(
            "bitwise_left_shift",
            format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
        )
    })
}
pub fn bitwise_left_shift_scalar(lhs: TtTensor, rhs: burn_backend::Scalar) -> TtTensor {
    let bits = rhs.to_i64().expect("integer scalar") as i32 as u32;
    device_eltwise(kind_sfpu::INT_SHL_S, f32::from_bits(bits), &lhs, None)
        .unwrap_or_else(|| fail("bitwise_left_shift_scalar", context(&lhs)))
}
pub fn bitwise_right_shift(lhs: TtTensor, rhs: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::INT_SHR, 0.0, &lhs, Some(&rhs)).unwrap_or_else(|| {
        fail(
            "bitwise_right_shift",
            format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
        )
    })
}
pub fn bitwise_right_shift_scalar(lhs: TtTensor, rhs: burn_backend::Scalar) -> TtTensor {
    let bits = rhs.to_i64().expect("integer scalar") as i32 as u32;
    device_eltwise(kind_sfpu::INT_SHR_S, f32::from_bits(bits), &lhs, None)
        .unwrap_or_else(|| fail("bitwise_right_shift_scalar", context(&lhs)))
}
pub fn bitwise_not(tensor: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::INT_NOT, 0.0, &tensor, None)
        .unwrap_or_else(|| fail("bitwise_not", context(&tensor)))
}
pub fn int_equal(lhs: TtTensor, rhs: TtTensor, out_dtype: burn_backend::BoolDType) -> TtTensor {
    let out = device_eltwise(kind_sfpu::INT_EQ, 0.0, &lhs, Some(&rhs))
        .unwrap_or_else(|| fail("int_equal", context(&lhs)));
    retyped(out, out_dtype.into())
}
pub fn int_equal_elem(
    lhs: TtTensor,
    rhs: burn_backend::Scalar,
    out_dtype: burn_backend::BoolDType,
) -> TtTensor {
    let bits = rhs.to_i64().expect("integer scalar") as i32 as u32;
    let out = device_eltwise(kind_sfpu::INT_EQ_S, f32::from_bits(bits), &lhs, None)
        .unwrap_or_else(|| fail("int_equal_elem", context(&lhs)));
    retyped(out, out_dtype.into())
}
pub fn int_greater(lhs: TtTensor, rhs: TtTensor, out_dtype: burn_backend::BoolDType) -> TtTensor {
    let out = device_eltwise(kind_sfpu::INT_GT, 0.0, &lhs, Some(&rhs))
        .unwrap_or_else(|| fail("int_greater", context(&lhs)));
    retyped(out, out_dtype.into())
}
pub fn int_greater_elem(
    lhs: TtTensor,
    rhs: burn_backend::Scalar,
    out_dtype: burn_backend::BoolDType,
) -> TtTensor {
    let bits = rhs.to_i64().expect("integer scalar") as i32 as u32;
    let out = device_eltwise(kind_sfpu::INT_GT_S, f32::from_bits(bits), &lhs, None)
        .unwrap_or_else(|| fail("int_greater_elem", context(&lhs)));
    retyped(out, out_dtype.into())
}
pub fn int_greater_equal(
    lhs: TtTensor,
    rhs: TtTensor,
    out_dtype: burn_backend::BoolDType,
) -> TtTensor {
    let out = device_eltwise(kind_sfpu::INT_GE, 0.0, &lhs, Some(&rhs))
        .unwrap_or_else(|| fail("int_greater_equal", context(&lhs)));
    retyped(out, out_dtype.into())
}
pub fn int_greater_equal_elem(
    lhs: TtTensor,
    rhs: burn_backend::Scalar,
    out_dtype: burn_backend::BoolDType,
) -> TtTensor {
    let bits = rhs.to_i64().expect("integer scalar") as i32 as u32;
    let out = device_eltwise(kind_sfpu::INT_GE_S, f32::from_bits(bits), &lhs, None)
        .unwrap_or_else(|| fail("int_greater_equal_elem", context(&lhs)));
    retyped(out, out_dtype.into())
}
pub fn int_lower(lhs: TtTensor, rhs: TtTensor, out_dtype: burn_backend::BoolDType) -> TtTensor {
    let out = device_eltwise(kind_sfpu::INT_LT, 0.0, &lhs, Some(&rhs))
        .unwrap_or_else(|| fail("int_lower", context(&lhs)));
    retyped(out, out_dtype.into())
}
pub fn int_lower_elem(
    lhs: TtTensor,
    rhs: burn_backend::Scalar,
    out_dtype: burn_backend::BoolDType,
) -> TtTensor {
    let bits = rhs.to_i64().expect("integer scalar") as i32 as u32;
    let out = device_eltwise(kind_sfpu::INT_LT_S, f32::from_bits(bits), &lhs, None)
        .unwrap_or_else(|| fail("int_lower_elem", context(&lhs)));
    retyped(out, out_dtype.into())
}
pub fn int_lower_equal(
    lhs: TtTensor,
    rhs: TtTensor,
    out_dtype: burn_backend::BoolDType,
) -> TtTensor {
    let out = device_eltwise(kind_sfpu::INT_LE, 0.0, &lhs, Some(&rhs))
        .unwrap_or_else(|| fail("int_lower_equal", context(&lhs)));
    retyped(out, out_dtype.into())
}
pub fn int_lower_equal_elem(
    lhs: TtTensor,
    rhs: burn_backend::Scalar,
    out_dtype: burn_backend::BoolDType,
) -> TtTensor {
    let bits = rhs.to_i64().expect("integer scalar") as i32 as u32;
    let out = device_eltwise(kind_sfpu::INT_LE_S, f32::from_bits(bits), &lhs, None)
        .unwrap_or_else(|| fail("int_lower_equal_elem", context(&lhs)));
    retyped(out, out_dtype.into())
}
fn reduce_integer(
    tensor: TtTensor,
    dim: Option<usize>,
    op: tt_kernels::sfpu::reduce::ReduceOp,
) -> TtTensor {
    if let Some(dim) = dim {
        return float::device_reduce_ungated(&tensor, op, dim)
            .unwrap_or_else(|| fail("integer reduction", context(&tensor)));
    }
    let count = tensor.shape().num_elements();
    let packed = repack_shape(&tensor, vec![1, count]);
    let out = float::device_reduce_ungated(&packed, op, 1)
        .unwrap_or_else(|| fail("integer reduction", context(&tensor)));
    repack_shape(&out, vec![1])
}
pub fn int_sum(tensor: TtTensor) -> TtTensor {
    reduce_integer(tensor, None, tt_kernels::sfpu::reduce::ReduceOp::SumI32)
}
pub fn int_sum_dim(tensor: TtTensor, dim: usize) -> TtTensor {
    reduce_integer(
        tensor,
        Some(dim),
        tt_kernels::sfpu::reduce::ReduceOp::SumI32,
    )
}
pub fn int_mean_dim(tensor: TtTensor, dim: usize) -> TtTensor {
    let count = i32::try_from(tensor.shape()[dim]).expect("integer mean count fits I32");
    assert!(count > 0, "integer mean needs a nonempty axis");
    int_div_scalar(int_sum_dim(tensor, dim), count.into())
}
pub fn int_prod(tensor: TtTensor) -> TtTensor {
    reduce_integer(tensor, None, tt_kernels::sfpu::reduce::ReduceOp::ProdI32)
}
pub fn int_prod_dim(tensor: TtTensor, dim: usize) -> TtTensor {
    reduce_integer(
        tensor,
        Some(dim),
        tt_kernels::sfpu::reduce::ReduceOp::ProdI32,
    )
}
pub fn int_min_dim(tensor: TtTensor, dim: usize) -> TtTensor {
    reduce_integer(
        tensor,
        Some(dim),
        tt_kernels::sfpu::reduce::ReduceOp::MinI32,
    )
}
pub fn int_max_dim(tensor: TtTensor, dim: usize) -> TtTensor {
    reduce_integer(
        tensor,
        Some(dim),
        tt_kernels::sfpu::reduce::ReduceOp::MaxI32,
    )
}
pub fn int_from_data(data: TensorData, device: &TtDevice) -> TtTensor {
    if data.dtype != DType::I32 {
        fail("int_from_data", context(&data));
    }
    TtTensor::new(HostBuffer::from_data(data), *device)
}

pub fn int_empty(shape: burn_backend::Shape, device: &TtDevice, dtype: IntDType) -> TtTensor {
    if DType::from(dtype) != DType::I32 {
        fail(
            "int_empty",
            format_args!("shape={shape:?}, dtype={dtype:?}"),
        );
    }
    native_zeros(shape.clone(), device, dtype.into())
        .unwrap_or_else(|| int_from_data(TensorData::zeros::<i32, _>(shape), device))
}

pub fn int_random(
    shape: burn_backend::Shape,
    distribution: burn_backend::Distribution,
    device: &TtDevice,
    dtype: IntDType,
) -> TtTensor {
    if DType::from(dtype) != DType::I32 {
        fail(
            "int_random",
            format_args!("shape={shape:?}, dtype={dtype:?}"),
        );
    }
    if let Some(out) = native_random(
        &shape,
        crate::random::int_draw(distribution),
        device,
        DType::I32,
    ) {
        return out;
    }
    int_from_data(crate::random::int(*device, shape, distribution), device)
}

pub fn int_device(tensor: &IntTensor<TtBackend>) -> Device<TtBackend> {
    tensor.device
}

/// On `device`, and an `I32` tensor resident there (D3).
pub fn int_to_device(
    tensor: IntTensor<TtBackend>,
    device: &Device<TtBackend>,
) -> IntTensor<TtBackend> {
    to_device_resident(tensor, device)
}

/// `as f32` on the device where the data is (`kind_sfpu::I32_TO_F32`,
/// exact); other float dtypes are unsupported.
pub fn int_into_float(
    tensor: IntTensor<TtBackend>,
    out_dtype: burn_backend::FloatDType,
) -> FloatTensor<TtBackend> {
    if matches!(
        DType::from(out_dtype),
        DType::F32 | DType::BF16 | DType::F16
    ) {
        if let Some(t) = device_eltwise(kind_sfpu::I32_TO_F32, 0.0, &tensor, None) {
            return cast_native(t, DType::from(out_dtype));
        }
    }
    fail(
        "int_into_float",
        format_args!("tensor=({})", context(&tensor)),
    )
}

/// Broadcast I32 bytes with the native copier.
/// A broadcast view ([`super::broadcast_view`]), as `float_expand`'s: an element-wise op reads
/// it in place; any other consumer makes it a matrix by `expanded`'s copy.
pub fn int_expand(tensor: TtTensor, shape: burn_backend::Shape) -> TtTensor {
    super::broadcast_view(&tensor, &shape).unwrap_or_else(|| expanded(&tensor, shape, "int_expand"))
}

/// As `float_reshape`: a view where the stored matrix is kept or the strides
/// still express the shape, else a native copy into the new matrix.
pub fn int_reshape(
    tensor: IntTensor<TtBackend>,
    shape: burn_backend::Shape,
) -> IntTensor<TtBackend> {
    if let Some(t) = float::reshaped_strided(&tensor, &shape) {
        return t;
    }
    reshaped(tensor, shape)
}

/// Whole tile rows of a device matrix, a view; as `float_slice`.
pub fn int_slice_assign(
    tensor: TtTensor,
    slices: &[burn_backend::Slice],
    value: TtTensor,
) -> TtTensor {
    slice_assign_native(tensor, slices, value)
}

/// One device job (`region`), as `float_cat`.
pub fn int_cat(tensors: Vec<TtTensor>, dim: usize) -> TtTensor {
    let (device, dtype) = (tensors[0].device, tensors[0].dtype());
    region::cat(tensors, dim, |shape| {
        int_empty(shape, &device, dtype.into())
    })
}

/// `times` copies along `dim`, as one `cat` (`region`).
pub fn int_repeat_dim(tensor: TtTensor, dim: usize, times: usize) -> TtTensor {
    let (device, dtype) = (tensor.device, tensor.dtype());
    region::repeat_dim(tensor, dim, times, |shape| {
        int_empty(shape, &device, dtype.into())
    })
}

pub fn int_slice(
    tensor: IntTensor<TtBackend>,
    slices: &[burn_backend::Slice],
) -> IntTensor<TtBackend> {
    if let Some(v) = super::float::row_view(&tensor, slices) {
        return v;
    }
    if let Some(t) = sliced_native(&tensor, slices) {
        return t;
    }
    let device = tensor.device;
    {
        if tensor.computed_on_device() {
            fail("int_slice", context(&tensor));
        }
        TtTensor::new(tensor.into_host().slice(slices), device)
    }
}

/// A view of a device matrix transposed; as `float_swap_dims`.
pub fn int_swap_dims(
    tensor: IntTensor<TtBackend>,
    dim1: usize,
    dim2: usize,
) -> IntTensor<TtBackend> {
    if let Some(v) = super::float::swapped_strided(&tensor, dim1, dim2) {
        return v;
    }
    if let Some(v) = swapped_view(&tensor, dim1, dim2) {
        return v;
    }
    let device = tensor.device;
    {
        if tensor.computed_on_device() {
            fail("int_swap_dims", context(&tensor));
        }
        TtTensor::new(tensor.into_host().swap_dims(dim1, dim2), device)
    }
}

pub fn int_transpose(tensor: IntTensor<TtBackend>) -> IntTensor<TtBackend> {
    let n = tensor.shape().num_dims();
    if n < 2 {
        return tensor;
    }
    int_swap_dims(tensor, n - 2, n - 1)
}

pub fn int_into_data(
    tensor: IntTensor<TtBackend>,
) -> impl Future<Output = Result<TensorData, ExecutionError>> + Send {
    super::read_back(tensor)
}

/// First index of the maximum along `dim`.
pub fn int_argmax(tensor: TtTensor, dim: usize) -> TtTensor {
    int_argextreme(tensor, dim, false)
}

/// First index of the minimum along `dim`.
pub fn int_argmin(tensor: TtTensor, dim: usize) -> TtTensor {
    int_argextreme(tensor, dim, true)
}

/// First index of the signed extreme of an I32 tensor along `dim`. The
/// extreme comes from the exact integer reduction, an integer comparison
/// marks the other elements, and the first unmarked index is the minimum of
/// the negated positions (exact in F32 for an axis up to 2^23, the bound
/// `float_argmax` keeps). The comparison is on the integers themselves, never
/// on a float image of them (an I32 above 2^24 has no exact one). Index
/// metadata is the only host-built input.
fn int_argextreme(tensor: TtTensor, dim: usize, minimum: bool) -> TtTensor {
    let op = if minimum { "int_argmin" } else { "int_argmax" };
    let shape = tensor.shape().to_vec();
    if tensor.dtype() != DType::I32
        || shape.is_empty()
        || dim >= shape.len()
        || shape[dim] == 0
        || shape[dim] > 8_388_608
        || !tensor.is_storable()
        || !crate::server::supports_dram(tensor.device)
    {
        fail(op, format_args!("{}, dim={dim}", context(&tensor)));
    }
    if shape.len() > 2 {
        let packed = pack_axis(&tensor, dim).unwrap_or_else(|| fail(op, context(&tensor)));
        let selected = int_argextreme(packed, 1, minimum);
        let mut output = shape;
        output[dim] = 1;
        return repack_shape(&selected, output);
    }
    let axis = if shape.len() == 1 { 1 } else { dim };
    let dims = tensor.stored().expect("matrix");
    let tensor = reshaped(tensor, burn_backend::Shape::new(dims));
    let extreme = if minimum {
        crate::ops::int::int_min_dim(tensor.clone(), axis)
    } else {
        crate::ops::int::int_max_dim(tensor.clone(), axis)
    };
    let indices = (0..dims[0] * dims[1])
        .map(|i| {
            let index = if axis == 1 { i % dims[1] } else { i / dims[1] };
            (-(index as f32)).to_bits()
        })
        .collect();
    let id = crate::server::metadata(tensor.device, indices, dims, Elem::F32);
    let indices = device_result(tensor.device, id, dims);
    let unequal = device_eltwise(kind_sfpu::INT_NE, 0.0, &tensor, Some(&extreme))
        .unwrap_or_else(|| fail(op, context(&tensor)));
    let candidate = device_eltwise(
        kind_sfpu::MASK_FILL,
        f32::NEG_INFINITY,
        &indices,
        Some(&unequal),
    )
    .unwrap_or_else(|| fail(op, context(&tensor)));
    let best = crate::ops::float::float_max_dim(candidate, axis);
    let positive = crate::ops::float::float_neg(best);
    let index = device_eltwise(kind_sfpu::INDEX_TO_I32, 0.0, &positive, None)
        .unwrap_or_else(|| fail(op, context(&tensor)));
    let mut output = shape;
    output[dim] = 1;
    reshaped(index, burn_backend::Shape::from(output))
}

/// Reorder dimensions as strided views of the device buffer.
pub fn int_permute(tensor: TtTensor, axes: &[usize]) -> TtTensor {
    permute_with(tensor, axes, "int_permute", |t, i, j| {
        resident_for_view(&t);
        int_swap_dims(t, i, j)
    })
}

/// Reverse selected axes through bit-preserving device copies.
pub fn int_flip(tensor: TtTensor, axes: &[usize]) -> TtTensor {
    flip_native(tensor, axes, "int_flip")
}

/// Sliding windows of an `I32` tensor, every word kept.
pub fn int_unfold(tensor: TtTensor, dim: usize, size: usize, step: usize) -> TtTensor {
    unfold_native(tensor, dim, size, step)
}

/// `mask ? value : tensor` as one raw-word predicated move: denormal and NaN bit patterns and
/// `i32::MIN` survive.
pub fn int_mask_where(tensor: TtTensor, mask: TtTensor, value: TtTensor) -> TtTensor {
    mask_where_native(
        "int_mask_where",
        kind_sfpu::INT_MASK_WHERE,
        tensor,
        mask,
        value,
    )
}

/// `mask ? value : tensor` with `value` wrapped to I32 as Flex's `as i32` does and carried
/// as its raw bits: every I32 value, `16777217` and `i32::MIN` included, is filled exactly.
pub fn int_mask_fill(tensor: TtTensor, mask: TtTensor, value: Scalar) -> TtTensor {
    let Some(v) = value.to_i64() else {
        fail(
            "int_mask_fill",
            format_args!(
                "tensor=({}), mask=({}), value={value:?} is not an integer",
                context(&tensor),
                context(&mask)
            ),
        )
    };
    mask_fill_native(
        "int_mask_fill",
        kind_sfpu::INT_MASK_FILL,
        v as i32 as u32,
        tensor,
        mask,
    )
}

/// Wrapping absolute value in the integer ALU: `i32::MIN` stays `i32::MIN`, as Flex's
/// `wrapping_abs`.
pub fn int_abs(tensor: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::INT_ABS, 0.0, &tensor, None)
        .unwrap_or_else(|| fail("int_abs", context(&tensor)))
}

/// I32 to I32 is the tensor itself (as Flex); every other width is not stored on the
/// device and fails naming both dtypes.
pub fn int_cast(tensor: TtTensor, dtype: IntDType) -> TtTensor {
    if tensor.dtype() == DType::I32 && DType::from(dtype) == DType::I32 {
        return tensor;
    }
    fail(
        "int_cast",
        format_args!(
            "{}, target dtype={:?}: the device stores I32 only",
            context(&tensor),
            DType::from(dtype)
        ),
    )
}
