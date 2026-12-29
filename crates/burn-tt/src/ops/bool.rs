//! Burn's boolean tensor ops.

use super::*;
use burn_backend::Scalar;

pub fn bool_scatter_or(
    dim: usize,
    tensor: TtTensor,
    indices: TtTensor,
    value: TtTensor,
) -> TtTensor {
    scatter_add_native(dim, tensor, indices, value)
}
pub fn bool_select_or(
    tensor: TtTensor,
    dim: usize,
    indices: TtTensor,
    value: TtTensor,
) -> TtTensor {
    select_add_native(tensor, dim, indices, value)
}
pub fn bool_gather(dim: usize, tensor: TtTensor, indices: TtTensor) -> TtTensor {
    gather_native(dim, tensor, indices)
}
pub fn bool_select(tensor: TtTensor, dim: usize, indices: TtTensor) -> TtTensor {
    select_native(tensor, dim, indices)
}

pub fn bool_from_data(data: TensorData, device: &TtDevice) -> TtTensor {
    if !matches!(data.dtype, DType::Bool(_)) {
        fail("bool_from_data", context(&data));
    }
    TtTensor::new(HostBuffer::from_data(data), *device)
}

pub fn bool_empty(
    shape: burn_backend::Shape,
    device: &TtDevice,
    dtype: burn_backend::BoolDType,
) -> TtTensor {
    bool_zeros(shape, device, dtype)
}

pub fn bool_zeros(
    shape: burn_backend::Shape,
    device: &TtDevice,
    dtype: burn_backend::BoolDType,
) -> TtTensor {
    if let Some(out) = native_zeros(shape.clone(), device, dtype.into()) {
        return out;
    }
    bool_from_data(
        TensorData::zeros::<bool, _>(shape).convert_dtype(dtype.into()),
        device,
    )
}

pub fn bool_ones(
    shape: burn_backend::Shape,
    device: &TtDevice,
    dtype: burn_backend::BoolDType,
) -> TtTensor {
    bool_from_data(
        TensorData::ones::<bool, _>(shape).convert_dtype(dtype.into()),
        device,
    )
}

pub fn bool_device(tensor: &BoolTensor<TtBackend>) -> Device<TtBackend> {
    tensor.device
}

/// On `device`, and resident there as `0`/`1` (D3).
pub fn bool_to_device(
    tensor: BoolTensor<TtBackend>,
    device: &Device<TtBackend>,
) -> BoolTensor<TtBackend> {
    to_device_resident(tensor, device)
}

/// Broadcast Boolean bytes with the native copier.
/// As `int_expand`: a broadcast view where the device holds the tensor.
pub fn bool_expand(tensor: TtTensor, shape: burn_backend::Shape) -> TtTensor {
    super::broadcast_view(&tensor, &shape)
        .unwrap_or_else(|| expanded(&tensor, shape, "bool_expand"))
}

/// Convert device Boolean 0/1 to F32 without reading back.
pub fn bool_into_float(tensor: TtTensor, out_dtype: burn_backend::FloatDType) -> TtTensor {
    if matches!(
        out_dtype,
        burn_backend::FloatDType::F32
            | burn_backend::FloatDType::BF16
            | burn_backend::FloatDType::F16
    ) {
        if let Some(t) = device_eltwise(kind_sfpu::BOOL_TO_F32, 0.0, &tensor, None) {
            return cast_native(t, DType::from(out_dtype));
        }
    }
    fail(
        "bool_into_float",
        format_args!("{}, out_dtype={out_dtype:?}", context(&tensor)),
    )
}

/// Copy Boolean 0/1 to a typed I32 device buffer.
pub fn bool_into_int(tensor: TtTensor, out_dtype: IntDType) -> TtTensor {
    if out_dtype == IntDType::I32 {
        if let Some(t) = device_eltwise(kind_sfpu::BOOL_TO_I32, 0.0, &tensor, None) {
            return t;
        }
    }
    fail(
        "bool_into_int",
        format_args!("{}, out_dtype={out_dtype:?}", context(&tensor)),
    )
}

/// Boolean reductions preserve raw canonical 0/1 storage.
pub fn bool_any(tensor: TtTensor) -> TtTensor {
    float::reduce_all(tensor, tt_kernels::sfpu::reduce::ReduceOp::Any, "bool_any")
}

pub fn bool_all(tensor: TtTensor) -> TtTensor {
    float::reduce_all(tensor, tt_kernels::sfpu::reduce::ReduceOp::All, "bool_all")
}

pub fn bool_any_dim(tensor: TtTensor, dim: usize) -> TtTensor {
    check_bool_reduce_dim(&tensor, dim, "bool_any_dim");
    float::device_reduce(&tensor, tt_kernels::sfpu::reduce::ReduceOp::Any, dim)
        .unwrap_or_else(|| fail("bool_any_dim", context(&tensor)))
}

pub fn bool_all_dim(tensor: TtTensor, dim: usize) -> TtTensor {
    check_bool_reduce_dim(&tensor, dim, "bool_all_dim");
    float::device_reduce(&tensor, tt_kernels::sfpu::reduce::ReduceOp::All, dim)
        .unwrap_or_else(|| fail("bool_all_dim", context(&tensor)))
}

fn check_bool_reduce_dim(tensor: &TtTensor, dim: usize, op: &str) {
    if dim >= tensor.shape().num_dims() || tensor.elem() != Some(Elem::Bool) {
        fail(op, format_args!("{}, axis={dim}", context(tensor)));
    }
}

/// Boolean equality, including the existing native broadcasts.
pub fn bool_equal(lhs: TtTensor, rhs: TtTensor) -> TtTensor {
    if let Some(t) = device_eltwise(kind_sfpu::BOOL_XOR, 0.0, &lhs, Some(&rhs)) {
        return bool_not(t);
    }
    fail(
        "bool_equal",
        format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
    )
}

/// Equality with true is an identity; equality with false is native NOT.
pub fn bool_equal_elem(lhs: TtTensor, rhs: burn_backend::Scalar) -> TtTensor {
    if lhs.elem() != Some(Elem::Bool)
        || !lhs.is_storable()
        || !crate::server::supports_dram(lhs.device)
    {
        fail(
            "bool_equal_elem",
            format_args!("{}, rhs={rhs:?}", context(&lhs)),
        );
    }
    if rhs.elem::<bool>() {
        let _ = lhs.to_dram();
        lhs
    } else {
        bool_not(lhs)
    }
}

/// As `float_reshape`: a view where the stored matrix is kept or the strides
/// still express the shape, else a native copy into the new matrix.
pub fn bool_reshape(
    tensor: BoolTensor<TtBackend>,
    shape: burn_backend::Shape,
) -> BoolTensor<TtBackend> {
    if let Some(t) = float::reshaped_strided(&tensor, &shape) {
        return t;
    }
    reshaped(tensor, shape)
}

pub fn bool_slice_assign(
    tensor: TtTensor,
    slices: &[burn_backend::Slice],
    value: TtTensor,
) -> TtTensor {
    slice_assign_native(tensor, slices, value)
}

/// One device job (`region`), as `float_cat`.
pub fn bool_cat(tensors: Vec<TtTensor>, dim: usize) -> TtTensor {
    let (device, dtype) = (tensors[0].device, tensors[0].dtype());
    region::cat(tensors, dim, |shape| {
        bool_empty(shape, &device, dtype.into())
    })
}

/// `times` copies along `dim`, as one `cat` (`region`).
pub fn bool_repeat_dim(tensor: TtTensor, dim: usize, times: usize) -> TtTensor {
    let (device, dtype) = (tensor.device, tensor.dtype());
    region::repeat_dim(tensor, dim, times, |shape| {
        bool_empty(shape, &device, dtype.into())
    })
}

pub fn bool_slice(
    tensor: BoolTensor<TtBackend>,
    slices: &[burn_backend::Slice],
) -> BoolTensor<TtBackend> {
    if let Some(v) = super::float::row_view(&tensor, slices) {
        return v;
    }
    if let Some(t) = sliced_native(&tensor, slices) {
        return t;
    }
    let device = tensor.device;
    {
        if tensor.computed_on_device() {
            fail("bool_slice", context(&tensor));
        }
        TtTensor::new(tensor.into_host().slice(slices), device)
    }
}

pub fn bool_swap_dims(
    tensor: BoolTensor<TtBackend>,
    dim1: usize,
    dim2: usize,
) -> BoolTensor<TtBackend> {
    if let Some(v) = super::float::swapped_strided(&tensor, dim1, dim2) {
        return v;
    }
    if let Some(v) = swapped_view(&tensor, dim1, dim2) {
        return v;
    }
    let device = tensor.device;
    {
        if tensor.computed_on_device() {
            fail("bool_swap_dims", context(&tensor));
        }
        TtTensor::new(tensor.into_host().swap_dims(dim1, dim2), device)
    }
}

pub fn bool_transpose(tensor: BoolTensor<TtBackend>) -> BoolTensor<TtBackend> {
    let n = tensor.shape().num_dims();
    if n < 2 {
        return tensor;
    }
    bool_swap_dims(tensor, n - 2, n - 1)
}

/// `!x` on the device where the tensor is (`kind_sfpu::BOOL_NOT`).
pub fn bool_not(tensor: BoolTensor<TtBackend>) -> BoolTensor<TtBackend> {
    if let Some(t) = device_eltwise(kind_sfpu::BOOL_NOT, 0.0, &tensor, None) {
        return t;
    }
    fail("bool_not", format_args!("tensor=({})", context(&tensor)))
}

macro_rules! logic {
    ($name:ident, $kind:expr) => {
        /// On the device where the operands are, with a row or column
        /// broadcast; unsupported inputs fail.
        pub fn $name(
            lhs: BoolTensor<TtBackend>,
            rhs: BoolTensor<TtBackend>,
        ) -> BoolTensor<TtBackend> {
            if let Some(t) = device_eltwise($kind, 0.0, &lhs, Some(&rhs)) {
                return t;
            }
            fail(
                stringify!($name),
                format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
            )
        }
    };
}
logic!(bool_and, kind_sfpu::BOOL_AND);
logic!(bool_or, kind_sfpu::BOOL_OR);
logic!(bool_xor, kind_sfpu::BOOL_XOR);

pub fn bool_into_data(
    tensor: BoolTensor<TtBackend>,
) -> impl Future<Output = Result<TensorData, ExecutionError>> + Send {
    super::read_back(tensor)
}

/// The coordinates of the `true` elements, `[count, rank]` in row-major order.
///
/// The shape depends on the data, so exactly one thing is read back: the
/// count, a scalar (`host_ok`: the shape of the result is the only thing the
/// host needs). Everything else stays on the card: the flat positions of the
/// `true` elements are the first `count` of a *stable* argsort of the negated
/// mask (ties keep their order, so the positions come out ascending), and each
/// coordinate is `(position / stride) % extent`, native `I32` division and
/// remainder against two small constant rows.
///
/// The mask's element count is bounded by the device sort's axis limit; a
/// larger one fails naming the operation and the limit.
pub fn bool_argwhere(
    tensor: BoolTensor<TtBackend>,
    out_dtype: IntDType,
) -> impl Future<Output = IntTensor<TtBackend>> + 'static + Send {
    async move {
        use burn_backend::{Scalar, Slice};
        let refuse = |why: &str| -> ! {
            fail(
                "bool_argwhere",
                format_args!("{why}: {}, out_dtype={out_dtype:?}", context(&tensor)),
            )
        };
        let shape = tensor.shape().to_vec();
        let rank = shape.len();
        let n: usize = shape.iter().product();
        let device = tensor.device;
        if out_dtype != IntDType::I32 {
            refuse("only an I32 result");
        }
        if n == 0 {
            return int::int_from_data(TensorData::zeros::<i32, _>([0, rank]), &device);
        }
        let limit = tt_kernels::sfpu::sort::max_axis(true);
        if n > limit {
            refuse(&format!(
                "{n} elements exceed the device sort's limit of {limit}"
            ));
        }
        if !tensor.is_storable() || !crate::server::supports_dram(device) {
            refuse("the mask cannot be held on this device");
        }
        let flat = int::int_reshape(bool_into_int(tensor.clone(), IntDType::I32), [n].into());
        let count = crate::report::host_ok(|| int::int_sum(flat.clone()).try_into_host())
            .unwrap_or_else(|e| panic!("{e}"))
            .into_data()
            .to_vec::<i32>()
            .expect("an I32 count")[0] as usize;
        if count == 0 {
            return int::int_from_data(TensorData::zeros::<i32, _>([0, rank]), &device);
        }
        let negated = int::int_mul_scalar(flat, Scalar::Int(-1));
        let order = int::int_argsort(negated, 0, false);
        let positions = int::int_slice(order, &[Slice::new(0, Some(count as isize), 1)]);
        // `positions[k]` is the flat index of the k-th `true`; the coordinates are
        // its mixed-radix digits for `shape`.
        let strides: Vec<i32> = (0..rank)
            .map(|j| shape[j + 1..].iter().product::<usize>() as i32)
            .collect();
        let row = |v: Vec<i32>| int::int_from_data(TensorData::new(v, [1, rank]), &device);
        let wide = int::int_expand(
            int::int_reshape(positions, [count, 1].into()),
            [count, rank].into(),
        );
        let digits = int::int_div(wide, row(strides));
        int::int_remainder(digits, row(shape.iter().map(|&d| d as i32).collect()))
    }
}

/// Reorder dimensions as strided views of the device buffer.
pub fn bool_permute(tensor: TtTensor, axes: &[usize]) -> TtTensor {
    permute_with(tensor, axes, "bool_permute", |t, i, j| {
        resident_for_view(&t);
        bool_swap_dims(t, i, j)
    })
}

/// Reverse selected axes through bit-preserving device copies.
pub fn bool_flip(tensor: TtTensor, axes: &[usize]) -> TtTensor {
    flip_native(tensor, axes, "bool_flip")
}

/// Sliding windows of a `Bool` tensor, canonical `0`/`1` kept.
pub fn bool_unfold(tensor: TtTensor, dim: usize, size: usize, step: usize) -> TtTensor {
    unfold_native(tensor, dim, size, step)
}

/// `mask ? value : tensor` on canonical `0`/`1` words.
pub fn bool_mask_where(tensor: TtTensor, mask: TtTensor, value: TtTensor) -> TtTensor {
    mask_where_native(
        "bool_mask_where",
        kind_sfpu::BOOL_MASK_WHERE,
        tensor,
        mask,
        value,
    )
}

/// `mask ? value : tensor`, `value` the canonical word `0` or `1`.
pub fn bool_mask_fill(tensor: TtTensor, mask: TtTensor, value: Scalar) -> TtTensor {
    mask_fill_native(
        "bool_mask_fill",
        kind_sfpu::BOOL_MASK_FILL,
        u32::from(value.elem::<bool>()),
        tensor,
        mask,
    )
}
