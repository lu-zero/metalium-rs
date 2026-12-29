//! Burn's float tensor ops.

mod arith;
mod compare;
mod fused;
mod matmul;
mod reduce;
mod shape;
mod unary;

pub use super::index::{float_cross, float_gather_nd, float_scatter_nd};
pub use super::scan::{float_cummax, float_cummin, float_cumprod, float_cumsum};
pub use super::sort::{
    float_argsort, float_argtopk, float_sort, float_sort_with_indices, float_topk,
};
use super::*;
use burn_backend::Scalar;
use num_traits::ToPrimitive;
use tt_kernels::kind;

pub use arith::{
    float_add, float_add_scalar, float_atan2, float_div, float_div_scalar, float_mul,
    float_mul_scalar, float_powf, float_powf_scalar, float_powf_scalar_impl, float_powi,
    float_powi_scalar, float_recip, float_remainder, float_remainder_scalar, float_sub,
    float_sub_scalar,
};
pub use compare::{
    float_equal, float_equal_elem, float_greater, float_greater_elem, float_greater_equal,
    float_greater_equal_elem, float_is_inf, float_is_nan, float_lower, float_lower_elem,
    float_lower_equal, float_lower_equal_elem, float_mask_fill, float_mask_where, float_not_equal,
    float_not_equal_elem, float_scale_mask_fill,
};
pub use fused::{
    float_add_relu, float_chain_f32, float_eltwise_f32, float_eltwise_f32_as, float_l2_clip,
    float_mul_add, float_rms_norm, float_silu_mul, float_sub_exp, l2_clip_applies,
};
pub use matmul::float_matmul;
pub use reduce::{
    float_argmax, float_argmin, float_max_dim, float_mean, float_mean_dim, float_prod,
    float_prod_dim, float_sum, float_sum_dim,
};
pub use shape::{
    float_cat, float_expand, float_flip, float_gather, float_grid_sample_2d, float_permute,
    float_repeat_dim, float_reshape, float_scatter_add, float_select, float_select_add,
    float_slice, float_slice_assign, float_swap_dims, float_transpose, float_unfold,
};
pub use unary::{
    float_abs, float_acos, float_acosh, float_asin, float_asinh, float_atan, float_atanh,
    float_ceil, float_clamp, float_clamp_max, float_clamp_min, float_cos, float_cosh, float_erf,
    float_exp, float_floor, float_log, float_log1p, float_neg, float_pow2_floor,
    float_pow2_floor_inv, float_round, float_sign, float_sin, float_sinh, float_sqrt, float_tan,
    float_tanh, float_trunc,
};

pub(crate) use matmul::{batched_dims, batched_matmul, batched_plan, operand_blocks};
pub(crate) use reduce::{device_reduce, device_reduce_ungated, reduce_all, reduce_clamp_min};
pub(crate) use shape::{float_gather_bits, row_view, swapped_strided};

pub(super) use reduce::check_reduce_dim;
pub(super) use shape::reshaped_strided;

pub fn float_from_data(data: TensorData, device: &TtDevice) -> TtTensor {
    if !matches!(data.dtype, DType::F32 | DType::BF16 | DType::F16) {
        fail("float_from_data", context(&data));
    }
    TtTensor::new(HostBuffer::from_data(data), *device)
}

pub fn float_empty(
    shape: burn_backend::Shape,
    device: &TtDevice,
    dtype: burn_backend::FloatDType,
) -> TtTensor {
    if let Some(out) = native_zeros(shape.clone(), device, dtype.into()) {
        return out;
    }
    if crate::tensor::is_half(DType::from(dtype)) {
        // All-zero bits are zero in BF16 and in binary16.
        let mut data = TensorData::zeros::<u16, _>(shape);
        data.dtype = dtype.into();
        return float_from_data(data, device);
    }
    if DType::from(dtype) != DType::F32 {
        fail(
            "float_empty",
            format_args!("shape={shape:?}, dtype={dtype:?}"),
        );
    }
    float_from_data(TensorData::zeros::<f32, _>(shape), device)
}

pub fn float_random(
    shape: burn_backend::Shape,
    distribution: burn_backend::Distribution,
    device: &TtDevice,
    dtype: burn_backend::FloatDType,
) -> TtTensor {
    if !matches!(DType::from(dtype), DType::F32 | DType::BF16 | DType::F16) {
        fail(
            "float_random",
            format_args!("shape={shape:?}, dtype={dtype:?}, distribution={distribution:?}"),
        );
    }
    // Drawn on the device (`crate::random`); BF16 and F16 are the
    // device's F32 draw cast on the device.
    if let Some(out) = native_random(
        &shape,
        crate::random::float_draw(distribution),
        device,
        DType::F32,
    ) {
        return if crate::tensor::is_half(DType::from(dtype)) {
            cast_native(out, dtype.into())
        } else {
            out
        };
    }
    // No resident buffers on this device: host construction data, as `from_data`.
    let host = float_from_data(crate::random::float(*device, shape, distribution), device);
    if crate::tensor::is_half(DType::from(dtype)) {
        cast_native(host, dtype.into())
    } else {
        host
    }
}

fn scalar_f32(s: Scalar) -> f32 {
    use num_traits::ToPrimitive;
    s.to_f32().expect("a float scalar")
}

fn op2(kind: u32, scalar: f32, scalar2: f32) -> tt_kernels::tensor::Eltwise {
    tt_kernels::tensor::Eltwise {
        kind,
        scalar,
        scalar2,
    }
}
pub fn float_into_int(tensor: TtTensor, out_dtype: IntDType) -> TtTensor {
    if out_dtype == IntDType::I32 {
        if let Some(t) = device_eltwise(kind_sfpu::F32_TO_I32, 0.0, &tensor, None) {
            return t;
        }
    }
    fail(
        "float_into_int",
        format_args!("{}, out_dtype={out_dtype:?}", context(&tensor)),
    )
}

pub fn float_cast(
    tensor: FloatTensor<TtBackend>,
    dtype: burn_backend::FloatDType,
) -> FloatTensor<TtBackend> {
    cast_native(tensor, DType::from(dtype))
}

pub fn float_device(tensor: &FloatTensor<TtBackend>) -> Device<TtBackend> {
    tensor.device
}

/// On `device`, and for an F32 matrix on an engine that keeps tensors,
/// resident there: `Tensor::to_device` is how a caller says "this lives on
/// the card" (a dataset, say, uploaded once).
pub fn float_to_device(
    tensor: FloatTensor<TtBackend>,
    device: &Device<TtBackend>,
) -> FloatTensor<TtBackend> {
    to_device_resident(tensor, device)
}

pub fn float_into_data(
    tensor: FloatTensor<TtBackend>,
) -> impl Future<Output = Result<TensorData, ExecutionError>> + Send {
    super::read_back(tensor)
}
