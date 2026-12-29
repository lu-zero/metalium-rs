//! Storage formats and dtypes of operands and results: what an op computes in, what it stores, and
//! the native casts between F32, BF16 and F16.

use super::*;

pub(crate) fn bfp_compute_input(tensor: TtTensor) -> TtTensor {
    if tensor.storage_format() != crate::storage::StorageFormat::F32 {
        tensor.with_storage(crate::storage::StorageFormat::F32)
    } else {
        tensor
    }
}

pub(crate) fn bfp_compute_result(
    tensor: TtTensor,
    storage: crate::storage::StorageFormat,
) -> TtTensor {
    if storage == crate::storage::StorageFormat::F32 {
        tensor
    } else {
        tensor.with_storage(storage)
    }
}

pub(crate) fn bfp_result_storage(op: &str, inputs: &[&TtTensor]) -> crate::storage::StorageFormat {
    use crate::storage::StorageFormat;
    if op.contains("backward")
        || op.contains("pool")
        || matches!(
            op,
            "attention" | "softmax" | "log_softmax" | "softmin" | "embedding"
        )
        || matches!(
            op,
            "float_sum"
                | "float_mean"
                | "float_sum_dim"
                | "float_mean_dim"
                | "float_prod"
                | "float_prod_dim"
                | "float_max_dim"
                | "float_cumsum"
                | "float_cumprod"
                | "float_cast"
                | "float_permute"
                | "float_slice"
                | "float_flip"
                | "float_expand"
                | "float_unfold"
                | "unfold4d"
                | "float_gather"
                | "float_select"
                | "float_slice_assign"
                | "float_scatter_add"
                | "float_select_add"
        )
    {
        StorageFormat::F32
    } else {
        inputs
            .iter()
            .map(|t| t.storage_format())
            .max()
            .unwrap_or_default()
    }
}

/// Resident F32 <-> F16 conversion on Tensix, and BF16 <-> F16 through F32.
///
/// FP16 is IEEE binary16 in BF16's two-byte physical slots (`tt_kernels::fp16`).
/// Raw views and movement work like BF16's (the buffers are raw two-byte slots,
/// `crate::tensor::is_half`), and `float_cast` converts F32, BF16 and F16 on
/// Tensix (BF16 to or from F16 goes through F32). Arithmetic widens to F32 and
/// rounds once at the operation boundary, as BF16's does (`float_compute_input`,
/// `cast_native`); `dtype_usage` reports it `general`, not `Accelerated`.
/// F64 stays unsupported and its cast names the operation and dtype.
///
/// `None` for any pair involving neither F16 nor a supported partner dtype, so
/// the caller's explicit failure names the operation and the dtypes.
fn cast_f16(tensor: &TtTensor, dtype: DType) -> Option<TtTensor> {
    let from = tensor.dtype();
    if (from != DType::F16 && dtype != DType::F16)
        || !matches!(from, DType::F32 | DType::BF16 | DType::F16)
        || !matches!(dtype, DType::F32 | DType::BF16 | DType::F16)
        || !tensor.is_storable()
        || !crate::server::supports_dram(tensor.device)
    {
        return None;
    }
    match (from, dtype) {
        (DType::BF16, DType::F16) => {
            let wide = cast_native(tensor.clone(), DType::F32);
            cast_f16(&wide, DType::F16)
        }
        (DType::F16, DType::BF16) => {
            let wide = cast_f16(tensor, DType::F32)?;
            Some(cast_native(wide, DType::BF16))
        }
        _ => {
            let source = tensor.to_dram();
            let (id, dims) = crate::server::cast_f16(
                tensor.device,
                source.buffer.id,
                [source.buffer.rows, source.buffer.cols],
                dtype == DType::F16,
            );
            let mut result = device_view(tensor.device, id, dims, None, dtype)
                .to_dram()
                .clone();
            result.transposed = source.transposed;
            Some(TtTensor::on_device(
                result,
                tensor.shape(),
                dtype,
                tensor.device,
            ))
        }
    }
}

/// A cast of a view that covers most of its buffer (a quarter of it or more): the whole buffer
/// cast, and the same view over the result. Every element converts on its own, so the view's
/// elements are the ones a cast of the view would give, and its layout is kept: a decode step's
/// keys after RoPE (heads as column blocks of one row) stay one row, which the cache write reads
/// where it lies, where materialising the view first laid them a head a row and the write then
/// repacked them (a BF16 KV cache, roadmap W1). `None` for a plain tensor, a transposed buffer,
/// a broadcast (a stride of zero over more than one element), or a view of a small part.
///
/// A view that is a block of its buffer on tile boundaries (a value head's columns of a fused
/// projection's row) narrows that block alone (`Session::cast_block`): a third of a fused
/// `qkv`'s tiles, dealt as the cache write that reads them is, so that write needs no barrier
/// after the cast (the whole buffer's cast dealt the value tiles to other units).
fn cast_view_in_place(tensor: &TtTensor, dtype: DType) -> Option<TtTensor> {
    if !tensor.is_view() {
        return None;
    }
    if tensor.dtype() == DType::F32 && dtype == DType::BF16 {
        if let Some((w, dims)) = block_view(tensor) {
            let (id, made) = crate::server::cast_block(
                tensor.device,
                crate::server::BlockArg {
                    id: w.src.buffer.id,
                    at: w.base,
                    dims,
                },
                true,
            );
            let src = device_view(tensor.device, id, made, None, dtype)
                .to_dram()
                .clone();
            return Some(TtTensor::view(
                crate::views::Strided {
                    src,
                    base: [0, 0],
                    strides: w.strides,
                },
                tensor.shape(),
                dtype,
                tensor.device,
            ));
        }
    }
    let v = tensor.as_strided()?;
    let shape = tensor.shape().to_vec();
    let count: usize = shape.iter().product();
    let [rows, cols] = [v.src.buffer.rows, v.src.buffer.cols];
    let broadcast = shape
        .iter()
        .zip(&v.strides)
        .any(|(&n, s)| n > 1 && *s == [0, 0]);
    if v.src.transposed
        || broadcast
        || 4 * count < rows * cols
        || v.src.buffer.storage != crate::storage::StorageFormat::F32
    {
        return None;
    }
    let (id, dims) = crate::server::cast_float(
        tensor.device,
        v.src.buffer.id,
        [rows, cols],
        dtype == DType::BF16,
    );
    let src = device_view(tensor.device, id, dims, None, dtype)
        .to_dram()
        .clone();
    Some(TtTensor::view(
        crate::views::Strided {
            src,
            base: v.base,
            strides: v.strides,
        },
        tensor.shape(),
        dtype,
        tensor.device,
    ))
}

/// Resident conversion used by explicit casts and BF16 arithmetic dispatch.
/// BF16 and F16 arithmetic widens to F32 on Tensix, computes using the existing native
/// contract, then rounds its floating-point result once at the operation boundary.
pub(crate) fn cast_native(tensor: TtTensor, dtype: DType) -> TtTensor {
    if tensor.dtype() == dtype {
        return tensor;
    }
    // FP16 casts are handled above; any other pair falls through.
    if let Some(converted) = cast_f16(&tensor, dtype) {
        return converted;
    }
    if !matches!(
        (tensor.dtype(), dtype),
        (DType::F32, DType::BF16) | (DType::BF16, DType::F32)
    ) || !tensor.is_storable()
        || !crate::server::supports_dram(tensor.device)
    {
        fail(
            "float_cast",
            format_args!("{}, output={dtype:?}", context(&tensor)),
        );
    }
    if dtype == DType::F32 {
        if let Some(widened) = tensor.widened_on_host() {
            return widened;
        }
    }
    if let Some(cast) = cast_view_in_place(&tensor, dtype) {
        return cast;
    }
    if let Some(t) = crate::probe::freed(&[], &tensor.shape(), dtype, tensor.device) {
        return t;
    }
    let source = tensor.to_dram();
    let (id, dims) = crate::server::cast_float(
        tensor.device,
        source.buffer.id,
        [source.buffer.rows, source.buffer.cols],
        dtype == DType::BF16,
    );
    let mut result = device_view(tensor.device, id, dims, None, dtype)
        .to_dram()
        .clone();
    result.transposed = source.transposed;
    TtTensor::on_device(result, tensor.shape(), dtype, tensor.device)
}

pub(crate) fn float_compute_input(tensor: TtTensor) -> TtTensor {
    if crate::tensor::is_half(tensor.dtype()) {
        cast_native(tensor, DType::F32)
    } else {
        tensor
    }
}

pub(crate) fn float_compute_dtype(inputs: &[&TtTensor]) -> DType {
    let dtype = inputs[0].dtype();
    if inputs.iter().any(|input| input.dtype() != dtype) {
        fail(
            "BF16 arithmetic",
            "floating-point operands must have the same dtype",
        );
    }
    dtype
}

/// `t`, a device result, as `dtype` -- a comparison's requested bool store,
/// which every store shares on the device (`Elem::Bool`).
pub(super) fn retyped(t: TtTensor, dtype: DType) -> TtTensor {
    let d = t.dram().expect("a device result").clone();
    TtTensor::on_device(d, t.shape(), dtype, t.device)
}
