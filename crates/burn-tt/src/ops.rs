//! Native operation implementations. Required methods without an implementation
//! fail explicitly through `generated/ops.rs`. Each is listed in
//! `xtask/src/gen_burn.rs`'s `OVERRIDDEN`, which the generator checks against
//! the pinned op traits.
//!
//! Three kinds: the ones that run on the device (`float_matmul`), the ones
//! that say or change which device a tensor is on, and the ones returning
//! futures, which the generated dispatch awaits inside the operation report.

// Keep explicit Send/lifetime bounds aligned with the pinned Burn signatures.
#![allow(clippy::manual_async_fn)]

use core::future::Future;

use crate::host::HostBuffer;
use burn_backend::ops::{
    FloatTensorOps, IntTensorOps, TransactionPrimitive, TransactionPrimitiveData,
};
use burn_backend::tensor::{BoolTensor, Device, FloatTensor, IntTensor, QuantizedTensor};
use burn_backend::{DType, ExecutionError, IntDType, TensorData, TensorMetadata};

use crate::server::Elem;
use crate::unsupported::{context, fail};
use crate::{TtBackend, TtDevice, TtQTensor, TtTensor};
use tt_kernels::sfpu::ops::kind_sfpu;

pub(crate) fn bfp_compute_input(tensor: TtTensor) -> TtTensor {
    if tensor.storage_format() != crate::storage::StorageFormat::F32 {
        tensor.with_storage(crate::storage::StorageFormat::F32)
    } else {
        tensor
    }
}

pub(crate) fn bfp_matmul(a: &TtTensor, b: &TtTensor) -> Option<TtTensor> {
    // Exact and Accurate widen to F32 and take their own path.
    if crate::matmul_mode::effective(a.device) != crate::MatmulMode::Fast {
        return None;
    }
    if let Some(t) = packed_weight_matmul(a, b) {
        return Some(t);
    }
    // Any other pair of storage formats (BFP or BF16 on either side, one format or two): one
    // product of the values each decodes to, its result stored as the wider input
    // ([`bfp_result_storage`]).
    if a.shape().num_dims() != 2
        || b.shape().num_dims() != 2
        || a.is_transposed()
        || b.is_transposed()
        || a.is_view()
        || b.is_view()
        || !crate::server::supports_dram(a.device)
    {
        return None;
    }
    assert_eq!(a.device, b.device, "packed matmul devices differ");
    let (aa, bb) = (a.to_dram(), b.to_dram());
    let (id, dims) = crate::server::matmul_dram(a.device, aa.buffer.id, false, bb.buffer.id, false);
    Some(bfp_compute_result(
        device_result(a.device, id, dims),
        bfp_result_storage("float_matmul", &[a, b]),
    ))
}

/// `a @ b` for an F32 `a` and a weight `b` stored in any packed format (BF16, BFP8, BFP4, BFP2:
/// [`crate::storage::StorageFormat`]), read where it lies: `a`'s leading dimensions folded into
/// rows, one product on the card, bit for bit the product of the values `b` decodes to, in F32
/// (`Session::matmul_dram`, `SrcRoute::Tf32WithB`: the format is `b`'s edge). `None` (the
/// widening path) for anything else: a transposed or viewed `b`, `b` with a batch, a host `a`, an
/// engine without GDDR.
fn packed_weight_matmul(a: &TtTensor, b: &TtTensor) -> Option<TtTensor> {
    packed_weight_matmul_as(a, b, a.dtype())
}

/// [`packed_weight_matmul`] with its result's dtype named: an F32 `a` against a logical F32
/// weight, F32; a BF16 `a` against a weight of either, BF16 (each output rounded once); or a
/// BF16 `a` against a logical F32 weight, F32 -- the product of `a`'s values in F32, which the
/// card reads as they lie (`a` widened is exact, and a product of BF16 `A` is its widened
/// product bit for bit). `None` for any other.
pub(crate) fn packed_weight_matmul_as(a: &TtTensor, b: &TtTensor, out: DType) -> Option<TtTensor> {
    use crate::storage::StorageFormat;
    // An F32 `a` against a packed weight, an F32 result; or (roadmap W1) a BF16 `a` against a
    // packed one, with a BF16 result; or a BF16 `a` against a logical F32 one
    // with an F32 result.
    let bf16 = match (a.dtype(), b.dtype(), out) {
        (DType::F32, DType::F32 | DType::BF16, DType::F32)
        | (DType::BF16, DType::F32, DType::F32) => false,
        (DType::BF16, DType::F32 | DType::BF16, DType::BF16) => true,
        _ => return None,
    };
    if b.storage_format() == StorageFormat::F32
        || a.storage_format() != StorageFormat::F32
        || b.is_transposed()
        || b.is_view()
        || !crate::server::supports_dram(a.device)
    {
        return None;
    }
    let (ls, rs) = (a.shape().to_vec(), b.shape().to_vec());
    if ls.len() < 2 || rs.len() < 2 || rs[..rs.len() - 2].iter().any(|&d| d != 1) {
        return None;
    }
    let (k, n) = (rs[rs.len() - 2], rs[rs.len() - 1]);
    if ls[ls.len() - 1] != k {
        return None;
    }
    assert_eq!(a.device, b.device, "packed weight matmul devices differ");
    let rows: usize = ls[..ls.len() - 1].iter().product();
    let mut out = vec![1; rs.len().saturating_sub(ls.len())];
    out.extend_from_slice(&ls[..ls.len() - 1]);
    out.push(n);
    let a = float::float_reshape(a.clone(), burn_backend::Shape::new([rows, k]));
    let (da, db) = (a.to_dram().clone(), b.to_dram().clone());
    let (id, dims) = match bf16 {
        true => crate::server::matmul_dram_bf16(
            a.device,
            da.buffer.id,
            da.transposed,
            db.buffer.id,
            false,
        ),
        false => {
            crate::server::matmul_dram(a.device, da.buffer.id, da.transposed, db.buffer.id, false)
        }
    };
    Some(device_result_shaped(
        a.device,
        id,
        dims,
        burn_backend::Shape::from(out),
        if bf16 { DType::BF16 } else { DType::F32 },
    ))
}

/// `a @ b` over both operands' exact values -- each F32 or BF16, in its own slots -- with an F32
/// result: one product reading `b` where it lies, a transposed view of a BF16 one included (the
/// kernel's unpacker transposes it, `step272_transposed_bf16_b`): a tied table's head
/// `last @ table^T` reads the table that its lookup reads (roadmap W1, one tied table). `None` for
/// packed storage, a strided view, a `b` of another rank or `k`, or an engine without resident
/// buffers.
pub(crate) fn wide_matmul(a: &TtTensor, b: &TtTensor) -> Option<TtTensor> {
    use crate::storage::StorageFormat;
    let exact = |t: &TtTensor| {
        matches!(t.dtype(), DType::F32 | DType::BF16)
            && t.storage_format() == StorageFormat::F32
            && !t.is_view()
    };
    if !exact(a) || !exact(b) || a.device != b.device || !crate::server::supports_dram(a.device) {
        return None;
    }
    let (ls, rs) = (a.shape().to_vec(), b.shape().to_vec());
    let [k, n] = rs[..] else { return None };
    if ls.len() < 2 || ls[ls.len() - 1] != k {
        return None;
    }
    let rows: usize = ls[..ls.len() - 1].iter().product();
    let mut out = ls[..ls.len() - 1].to_vec();
    out.push(n);
    let a = float::float_reshape(a.clone(), burn_backend::Shape::new([rows, k]));
    let (da, db) = (plain_dram(&a), b.to_dram().clone());
    let (id, dims) =
        crate::server::matmul_dram(a.device, da.buffer.id, false, db.buffer.id, db.transposed);
    Some(device_result_shaped(
        a.device,
        id,
        dims,
        burn_backend::Shape::from(out),
        DType::F32,
    ))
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

/// Intercept floating arithmetic before the BF16 widening adapter.
pub(crate) fn matrix_float_op(
    kind: u32,
    scalar: f32,
    a: &TtTensor,
    b: Option<&TtTensor>,
) -> Option<TtTensor> {
    if !matches!(
        crate::server::elementwise_mode(a.device),
        crate::ElementwiseMode::Matrix { .. }
    ) {
        return None;
    }
    // F16 has no matrix elementwise path: it widens like any other half-precision operand.
    if a.dtype() == DType::F16 || b.is_some_and(|b| b.dtype() == DType::F16) {
        return None;
    }
    // Shapes the route does not take are declined, not refused: the caller's generic path then
    // builds one it does (a commuting op's broadcast swapped to the right, a broadcast on the left
    // expanded, a BF16 operand beside an F32 one widened) and runs that, under the same mode.
    // Operands of one dtype, F32 or BF16, stored resident on `a`'s device, and a right-hand
    // broadcast at most (the result `a`'s shape). Operands on two devices are declined too: the
    // generic path refuses them by name, as it does under the SFPU route.
    let valid = |t: &TtTensor| {
        t.is_storable()
            && matches!(t.dtype(), DType::F32 | DType::BF16)
            && t.device == a.device
            && t.dtype() == a.dtype()
    };
    if !valid(a) || b.is_some_and(|b| !valid(b)) {
        return None;
    }
    if b.is_some_and(|b| {
        broadcast_shape(&a.shape().to_vec(), &b.shape().to_vec())
            .is_none_or(|s| s != a.shape().to_vec())
    }) {
        return None;
    }
    let (da, db) = (plain_dram(a), b.map(plain_dram));
    let (id, dims) = crate::server::eltwise_op(
        a.device,
        tt_kernels::tensor::Eltwise {
            kind,
            scalar,
            scalar2: 0.0,
        },
        da.buffer.id,
        db.as_ref().map(|t| t.buffer.id),
        None,
    );
    crate::report::matrix_eltwise();
    let output = device_result_shaped(a.device, id, dims, a.shape(), DType::F32);
    Some(if a.dtype() == DType::BF16 {
        cast_native(output, DType::BF16)
    } else {
        output
    })
}

pub(crate) fn bf16_matmul(lhs: &TtTensor, rhs: &TtTensor) -> Option<TtTensor> {
    // Exact and Accurate widen to F32, take their own path and narrow once.
    if crate::matmul_mode::effective(lhs.device) != crate::MatmulMode::Fast {
        return None;
    }
    if lhs.dtype() != DType::BF16
        || rhs.dtype() != DType::BF16
        || !lhs.is_storable()
        || !rhs.is_storable()
    {
        return None;
    }
    assert_eq!(
        lhs.device, rhs.device,
        "BF16 matmul operands must share a device"
    );
    if lhs.shape().num_dims() > 2 || rhs.shape().num_dims() > 2 {
        return materialized_batched_matmul(lhs, rhs);
    }
    if !lhs.is_storable_matrix() || !rhs.is_storable_matrix() {
        return None;
    }
    // A packed `A` is read untransposed; a transposed BF16 `B` is read as it lies and transposed
    // by the kernel's unpacker (`step272_transposed_bf16_b`). It was copied plain first, through a
    // per-element map of 16 bytes an element on the host: 40 GB for Qwen3.5's tied head
    // `last @ table^T` (roadmap W1, defect 1).
    let a = plain_dram(lhs);
    let b = rhs.to_dram().clone();
    let inner = if b.transposed {
        b.buffer.cols
    } else {
        b.buffer.rows
    };
    assert_eq!(a.buffer.cols, inner, "BF16 matmul inner dimensions differ");
    // A BF16 result: each output rounded once in `Dst` and packed as BF16 (roadmap W1), bit for
    // bit the F32 product narrowed.
    let (id, dims) =
        crate::server::matmul_dram_bf16(lhs.device, a.buffer.id, false, b.buffer.id, b.transposed);
    Some(device_view(lhs.device, id, dims, None, DType::BF16))
}

/// Materialized matrix products for each logical batch, including ragged,
/// broadcast and strided operands. Repack preserves storage bits; products
/// remain F32 until the joined tensor's single output boundary conversion.
fn materialized_batched_matmul(lhs: &TtTensor, rhs: &TtTensor) -> Option<TtTensor> {
    if !lhs.is_storable() || !rhs.is_storable() || !crate::server::supports_dram(lhs.device) {
        return None;
    }
    let dtype = lhs.dtype();
    let (ls, rs) = (lhs.shape().to_vec(), rhs.shape().to_vec());
    let rank = ls.len().max(rs.len());
    if ls.len() < 2 || rs.len() < 2 {
        return None;
    }
    let (m, k, n) = (ls[ls.len() - 2], ls[ls.len() - 1], rs[rs.len() - 1]);
    if rs[rs.len() - 2] != k {
        return None;
    }
    let lead = |shape: &[usize]| {
        let mut out = vec![1; rank - shape.len()];
        out.extend_from_slice(&shape[..shape.len() - 2]);
        out
    };
    let (la, lb) = (lead(&ls), lead(&rs));
    let batch = la
        .iter()
        .zip(&lb)
        .map(|(&a, &b)| (a == b || a == 1 || b == 1).then_some(a.max(b)))
        .collect::<Option<Vec<_>>>()?;
    let count = batch.iter().try_fold(1usize, |a, &b| a.checked_mul(b))?;
    if count == 0 || [m, k, n].contains(&0) {
        return None;
    }
    let mut shape = batch.clone();
    shape.extend([m, n]);
    // A broadcast weight can consume all input rows in one packed product.
    if lb.iter().all(|&d| d == 1) && ls[..ls.len() - 2].iter().product::<usize>() == count {
        let a = repack_shape(lhs, vec![count.checked_mul(m)?, k]);
        let b = repack_shape(rhs, vec![k, n]);
        let out = if dtype == DType::BF16 {
            bf16_matmul(&a, &b)?
        } else {
            float::float_matmul(a, b)
        };
        return Some(repack_shape(&out, shape));
    }
    let view = |t: &TtTensor| {
        t.as_strided()
            .unwrap_or_else(|| crate::views::Strided::of(t.to_dram(), &t.shape().to_vec()))
    };
    let (va, vb) = (view(lhs), view(rhs));
    let device = lhs.device;
    let mut outputs = Vec::with_capacity(count);
    for batch_index in 0..count {
        let pack = |t: &TtTensor,
                    v: &crate::views::Strided,
                    original: &[usize],
                    lead: &[usize],
                    dims: [usize; 2]| {
            let mut index = batch_index;
            let mut coords = vec![0; batch.len()];
            for d in (0..batch.len()).rev() {
                coords[d] = if lead[d] == 1 { 0 } else { index % batch[d] };
                index /= batch[d];
            }
            let flat_batch = coords.iter().zip(lead).fold(0, |a, (&i, &d)| a * d + i);
            let size = dims[0] * dims[1];
            let sources = (0..size)
                .map(|i| v.at(original, flat_batch * size + i))
                .collect();
            let (id, dims) = crate::server::repack(device, v.src.buffer.id, sources, dims);
            device_result_shaped(t.device, id, dims, dims.into(), dtype)
        };
        let a = pack(lhs, &va, &ls, &la, [m, k]);
        let b = pack(rhs, &vb, &rs, &lb, [k, n]);
        // F32 or BF16 operands alike: one product of their values (F1d).
        let (id, dims) = crate::server::matmul_dram(
            device,
            a.to_dram().buffer.id,
            false,
            b.to_dram().buffer.id,
            false,
        );
        outputs.push(device_result(device, id, dims));
    }
    let ids = outputs.iter().map(|t| t.to_dram().buffer.id).collect();
    let rows = (0..count)
        .flat_map(|b| (0..m).map(move |r| (b, r)))
        .collect();
    let (id, dims) = crate::server::gather_rows(device, ids, rows, n);
    Some(cast_native(
        device_result_shaped(device, id, dims, shape.into(), DType::F32),
        dtype,
    ))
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

/// A tensor moved to `device`. The same device: unchanged. Another: its host
/// copy, retagged -- a device copy belongs to the chip that holds it.
fn retag(tensor: TtTensor, device: &TtDevice) -> TtTensor {
    if tensor.device == *device {
        return tensor;
    }
    assert_eq!(
        tensor.storage_format(),
        crate::storage::StorageFormat::F32,
        "packed BFP cross-card transfer is not supported"
    );
    TtTensor::new(tensor.into_host(), *device)
}

/// A device result as a tensor.
fn device_result(device: TtDevice, id: crate::server::BufferId, dims: [usize; 2]) -> TtTensor {
    device_view(device, id, dims, None, DType::F32)
}

/// [`device_result`] for a tensor of `shape`, stored as `dims`
/// (`crate::tensor::stored_dims`).
pub(crate) fn device_result_shaped(
    device: TtDevice,
    id: crate::server::BufferId,
    dims: [usize; 2],
    shape: burn_backend::Shape,
    dtype: DType,
) -> TtTensor {
    let t = device_view(device, id, dims, None, dtype);
    let dram = t.dram().expect("made on the device").clone();
    TtTensor::on_device(dram, shape, dtype, device)
}

/// Materialize a matrix transpose with the native block copier, preserving bits.
pub(crate) fn plain_dram(tensor: &TtTensor) -> crate::tensor::DramRef {
    let d = tensor.to_dram();
    if !d.transposed {
        return d.clone();
    }
    let dims = [d.buffer.cols, d.buffer.rows];
    let (id, dims) = crate::server::copy_blocks(
        tensor.device,
        d.buffer.id,
        vec![crate::BlockMove {
            from: [0, 0],
            to: [0, 0],
            extent: dims,
            transposed: true,
        }],
        dims,
    );
    device_view(tensor.device, id, dims, None, tensor.dtype())
        .to_dram()
        .clone()
}

fn mapped_native(
    inputs: &[&TtTensor],
    sources: Vec<(usize, usize)>,
    shape: Vec<usize>,
) -> TtTensor {
    let device = inputs[0].device;
    let dtype = inputs[0].dtype();
    let views: Vec<_> = inputs
        .iter()
        .map(|x| {
            assert_eq!(x.device, device);
            assert_eq!(x.dtype(), dtype);
            let shape = x.shape().to_vec();
            x.as_strided()
                .unwrap_or_else(|| crate::views::Strided::of(x.to_dram(), &shape))
        })
        .collect();
    let sources = sources
        .into_iter()
        .map(|(i, flat)| {
            assert!(
                flat < inputs[i].shape().num_elements(),
                "patch mapping out of range"
            );
            (i, views[i].at(&inputs[i].shape().to_vec(), flat))
        })
        .collect();
    let dims = crate::tensor::stored_dims(&shape).expect("nonempty patch shape");
    let (id, dims) = crate::server::repack_many(
        device,
        views.iter().map(|v| v.src.buffer.id).collect(),
        sources,
        dims,
    );
    device_result_shaped(device, id, dims, shape.into(), dtype)
}

/// Put the selected logical axis in matrix columns; the host constructs addresses only.
fn pack_axis(tensor: &TtTensor, dim: usize) -> Option<TtTensor> {
    let shape = tensor.shape().to_vec();
    if dim >= shape.len() || shape.contains(&0) || !tensor.is_storable() {
        return None;
    }
    let view = tensor
        .as_strided()
        .unwrap_or_else(|| crate::views::Strided::of(tensor.to_dram(), &shape));
    let mut out = shape.clone();
    out[dim] = 1;
    let outputs = out.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    let mut sources = Vec::with_capacity(outputs.checked_mul(shape[dim])?);
    for output in 0..outputs {
        let mut remaining = output;
        let mut indices = vec![0; shape.len()];
        for k in (0..shape.len()).rev() {
            indices[k] = remaining % out[k];
            remaining /= out[k];
        }
        for index in 0..shape[dim] {
            indices[dim] = index;
            let flat = indices.iter().zip(&shape).fold(0, |n, (&i, &d)| n * d + i);
            sources.push(view.at(&shape, flat));
        }
    }
    let (id, dims) = crate::server::repack(
        tensor.device,
        view.src.buffer.id,
        sources,
        [outputs, shape[dim]],
    );
    Some(device_view(tensor.device, id, dims, None, tensor.dtype()))
}

/// Retile a matrix's logical sequence into another shape without reading its data.
/// When `shape` is stored as the matrix the tensor already lies in (`[b, m, k]` and `[b m, k]`), a
/// view of the same slots, with no job: a BF16 Linear over a rank-3 input once repacked its whole
/// weight on every call through a 16-byte-a-element host map, and on Qwen3.5 that held host
/// memory without bound (roadmap W1, defect 2).
fn repack_shape(tensor: &TtTensor, shape: Vec<usize>) -> TtTensor {
    let dims = crate::tensor::stored_dims(&shape).expect("nonempty output shape");
    let source = plain_dram(tensor);
    if [source.buffer.rows, source.buffer.cols] == dims
        && source.buffer.storage == crate::storage::StorageFormat::F32
    {
        return TtTensor::on_device(
            source,
            burn_backend::Shape::from(shape),
            tensor.dtype(),
            tensor.device,
        );
    }
    let cols = source.buffer.cols;
    let sources = (0..shape.iter().product())
        .map(|i| [i / cols, i % cols])
        .collect();
    let (id, dims) = crate::server::repack(tensor.device, source.buffer.id, sources, dims);
    device_result_shaped(
        tensor.device,
        id,
        dims,
        burn_backend::Shape::from(shape),
        tensor.dtype(),
    )
}

/// A stepped logical slice on the card: a view of the same buffer when every
/// step is positive (the base moved to the first element, each stride scaled by
/// its step; no job), else a copy, negative steps traversing the selected
/// interval backward as Burn's pinned Slice contract specifies.
fn sliced_native(tensor: &TtTensor, slices: &[burn_backend::Slice]) -> Option<TtTensor> {
    let shape = tensor.shape().to_vec();
    if !tensor.is_storable()
        || slices.len() > shape.len()
        || !crate::server::supports_dram(tensor.device)
    {
        return None;
    }
    let mut ranges = Vec::new();
    let mut forward = true;
    for (dim, &n) in shape.iter().enumerate() {
        let slice = slices
            .get(dim)
            .cloned()
            .unwrap_or_else(burn_backend::Slice::full);
        let range = slice.to_range(n);
        let step = slice.step.unsigned_abs();
        if step == 0 {
            return None;
        }
        forward &= slice.step > 0;
        let indices: Vec<_> = if slice.step > 0 {
            range.step_by(step).collect()
        } else {
            range.rev().step_by(step).collect()
        };
        if indices.is_empty() {
            return None;
        }
        ranges.push(indices);
    }
    let output: Vec<_> = ranges.iter().map(Vec::len).collect();
    let count = output.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    let view = tensor
        .as_strided()
        .unwrap_or_else(|| crate::views::Strided::of(tensor.to_dram(), &shape));
    if forward {
        let mut v = view;
        for (d, r) in ranges.iter().enumerate() {
            let [sr, sc] = v.strides[d];
            v.base = [v.base[0] + r[0] * sr, v.base[1] + r[0] * sc];
            // Consecutive indices are a step apart (one index: any stride reads the same).
            let step = r.get(1).map_or(1, |&next| next - r[0]);
            v.strides[d] = [sr * step, sc * step];
        }
        return Some(TtTensor::view(
            v,
            burn_backend::Shape::from(output),
            tensor.dtype(),
            tensor.device,
        ));
    }
    let sources = (0..count)
        .map(|mut i| {
            let mut coords = vec![0; shape.len()];
            for d in (0..shape.len()).rev() {
                coords[d] = ranges[d][i % output[d]];
                i /= output[d];
            }
            let flat = coords.iter().zip(&shape).fold(0, |n, (&i, &d)| n * d + i);
            view.at(&shape, flat)
        })
        .collect();
    let dims = crate::tensor::stored_dims(&output)?;
    let (id, dims) = crate::server::repack(tensor.device, view.src.buffer.id, sources, dims);
    Some(device_result_shaped(
        tensor.device,
        id,
        dims,
        burn_backend::Shape::from(output),
        tensor.dtype(),
    ))
}

/// Reorder dimensions as a chain of `swap`s (a dimension swap is a view). Shared by the
/// float, integer and boolean permutes, which differ only in `swap`; invalid axes fail
/// naming `op`.
pub(crate) fn permute_with(
    tensor: TtTensor,
    axes: &[usize],
    op: &str,
    swap: impl Fn(TtTensor, usize, usize) -> TtTensor,
) -> TtTensor {
    let rank = tensor.shape().num_dims();
    let mut seen = vec![false; rank];
    if axes.len() != rank
        || axes.iter().any(|&a| {
            if a >= rank || seen[a] {
                true
            } else {
                seen[a] = true;
                false
            }
        })
    {
        fail(op, format_args!("{}, axes={axes:?}", context(&tensor)));
    }
    let mut order: Vec<_> = (0..rank).collect();
    let mut tensor = tensor;
    for (i, &axis) in axes.iter().enumerate() {
        let j = order
            .iter()
            .position(|&a| a == axis)
            .expect("validated axes");
        if i != j {
            tensor = swap(tensor, i, j);
            order.swap(i, j);
        }
    }
    tensor
}

/// Reverse selected logical axes through native bit-preserving copies, whatever the element
/// type; failures name `op`.
pub(crate) fn flip_native(tensor: TtTensor, axes: &[usize], op: &str) -> TtTensor {
    let mut slices = vec![burn_backend::Slice::full(); tensor.shape().num_dims()];
    for &axis in axes {
        if axis >= slices.len() {
            fail(op, context(&tensor));
        }
        slices[axis] = burn_backend::Slice::with_step(0, None, -1);
    }
    sliced_native(&tensor, &slices).unwrap_or_else(|| fail(op, context(&tensor)))
}

/// Sliding logical windows of any stored element type: payloads preserved, the window axis
/// appended.
pub(crate) fn unfold_native(tensor: TtTensor, dim: usize, size: usize, step: usize) -> TtTensor {
    let shape = tensor.shape().to_vec();
    assert!(dim < shape.len() && size > 0 && step > 0 && size <= shape[dim]);
    let mut output = shape.clone();
    output[dim] = (shape[dim] - size) / step + 1;
    output.push(size);
    let count = output
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .expect("unfold overflow");
    let view = tensor
        .as_strided()
        .unwrap_or_else(|| crate::views::Strided::of(tensor.to_dram(), &shape));
    let sources = (0..count)
        .map(|mut flat| {
            let offset = flat % size;
            flat /= size;
            let mut indices = vec![0; shape.len()];
            for d in (0..shape.len()).rev() {
                indices[d] = flat % output[d];
                flat /= output[d];
            }
            indices[dim] = indices[dim] * step + offset;
            let flat = indices.iter().zip(&shape).fold(0, |n, (&i, &d)| n * d + i);
            view.at(&shape, flat)
        })
        .collect();
    let dims = crate::tensor::stored_dims(&output).unwrap();
    let (id, dims) = crate::server::repack(tensor.device, view.src.buffer.id, sources, dims);
    device_result_shaped(tensor.device, id, dims, output.into(), tensor.dtype())
}

/// Upload a host-resident tensor first, as `float_swap_dims` does, so a dimension swap is a view
/// of a device buffer rather than a host reshuffle.
fn resident_for_view(tensor: &TtTensor) {
    if tensor.is_storable()
        && crate::server::attachable(tensor.device)
        && crate::server::supports_dram(tensor.device)
    {
        tensor.to_dram();
    }
}

/// `mask ? value : tensor` for the raw-word kinds: the three operands broadcast to one shape
/// (device copies, as `expand` does), then one ternary SFPU op.
fn mask_where_native(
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
fn mask_fill_native(op: &str, kind: u32, bits: u32, tensor: TtTensor, mask: TtTensor) -> TtTensor {
    device_eltwise(kind, f32::from_bits(bits), &tensor, Some(&mask)).unwrap_or_else(|| {
        fail(
            op,
            format_args!("tensor=({}), mask=({})", context(&tensor), context(&mask)),
        )
    })
}

/// General raw resident gather. Static staging covers every legal source;
/// B reads bounded I32 indices and rejects the domain before indexed copying.
/// `tensor`'s elements at `indices` along its last dimension, `k` indices a row (`indices` is
/// `tensor`'s shape with a last dimension of `k`): every row's picks in one op on the card
/// (`Session::pick_columns`), raw datums, the indices resident; an index outside the row is the
/// mover's `DOMAIN`. Cross-entropy's pick of each row's target (`k` 1), a mixture-of-experts
/// router's scores of its chosen experts. `None` for what it does not take (another dimension,
/// more indices a row than one op picks, `tt_kernels::index::picks_fit`; packed storage): the
/// caller stages the gather.
fn pick_columns_native(tensor: &TtTensor, indices: &TtTensor) -> Option<TtTensor> {
    let shape = tensor.shape().to_vec();
    let (&cols, lead) = shape.split_last()?;
    let rows: usize = lead.iter().product();
    let picked = indices.shape().to_vec();
    let k = *picked.last()?;
    if picked.len() != shape.len()
        || picked[..picked.len() - 1] != *lead
        || !tt_kernels::index::picks_fit(rows, cols, k)
        || indices.dtype() != DType::I32
        || tensor.elem().is_none()
        || tensor.device != indices.device
        || rows == 0
        || cols == 0
        || !tensor.is_storable()
        || !crate::server::supports_dram(tensor.device)
    {
        return None;
    }
    let (table, index) = (plain_dram(tensor), plain_dram(indices));
    let words = |d: &crate::tensor::DramRef| d.buffer.storage == crate::storage::StorageFormat::F32;
    if !words(&table)
        || !words(&index)
        || [table.buffer.rows, table.buffer.cols] != [rows, cols]
        || [index.buffer.rows, index.buffer.cols] != [rows, k]
    {
        return None;
    }
    let (id, dims) = crate::server::pick_columns(tensor.device, table.buffer.id, index.buffer.id);
    Some(device_result_shaped(
        tensor.device,
        id,
        dims,
        picked.into(),
        tensor.dtype(),
    ))
}

/// `tensor` with `value` added at `indices` along its last dimension, one index a row (`indices`
/// and `value` are `tensor`'s shape with a last dimension of 1): F32, a few ops whatever the rows
/// -- `where(column == index, tensor + value, tensor)` over the row's column numbers (geometry
/// kept for the attachment) -- after the indices' pick, whose `DOMAIN` refuses one outside the
/// row. Bit for bit Flex's loop: one addition at the indexed element, every other datum moved
/// as it was. Cross-entropy's gradient. `None` for what it does not take: the caller loops.
fn scatter_add_columns_native(
    tensor: &TtTensor,
    indices: &TtTensor,
    value: &TtTensor,
) -> Option<TtTensor> {
    let shape = tensor.shape().to_vec();
    let (&cols, lead) = shape.split_last()?;
    let rows: usize = lead.iter().product();
    let mut one = shape.clone();
    *one.last_mut()? = 1;
    if indices.shape().to_vec() != one
        || tensor.dtype() != DType::F32
        || value.dtype() != DType::F32
        || value.shape() != indices.shape()
        || tensor.storage_format() != crate::storage::StorageFormat::F32
        || value.storage_format() != crate::storage::StorageFormat::F32
        || matches!(
            crate::server::elementwise_mode(tensor.device),
            crate::ElementwiseMode::Matrix { .. }
        )
    {
        return None;
    }
    // The indices checked against the row: the pick's `DOMAIN` (its result is not needed).
    pick_columns_native(tensor, indices)?;
    let device = tensor.device;
    let columns = nhwc::cached_metadata(
        device,
        "scatter-add columns",
        vec![rows, cols],
        [rows, cols],
        burn_backend::Shape::new([rows, cols]),
        DType::I32,
        || (0..rows * cols).map(|i| (i % cols) as u32).collect(),
    );
    // `[rows, c]` as it is, or reshaped by the backend's own op (a view's too).
    let flat = |t: &TtTensor, c: usize| {
        if t.shape().to_vec() == [rows, c] {
            t.clone()
        } else {
            <TtBackend as burn_backend::ops::FloatTensorOps<TtBackend>>::float_reshape(
                t.clone(),
                vec![rows, c].into(),
            )
        }
    };
    let (t, index, v) = (flat(tensor, cols), flat(indices, 1), flat(value, 1));
    let mask =
        device_eltwise_ungated(kind_sfpu::INT_EQ, 0.0, &columns, Some(&index)).or_else(|| {
            let index = expanded(&index, [rows, cols].into(), "scatter-add indices");
            device_eltwise_ungated(kind_sfpu::INT_EQ, 0.0, &columns, Some(&index))
        })?;
    let sum = float::float_add(t.clone(), v);
    let out = float::float_mask_where(t, mask, sum);
    if out.shape().to_vec() == shape {
        return Some(out);
    }
    Some(<TtBackend as burn_backend::ops::FloatTensorOps<
        TtBackend,
    >>::float_reshape(out, shape.into()))
}

/// `gather(dim, tensor, indices)` as row lookups of single elements, in host work and card
/// work linear in the table and the indices: each output's flat element id computed on the card
/// (its other coordinates' offset, cached by geometry, plus `indices * stride`), then
/// `select_rows_native` from `tensor` viewed as one element a row. The indices are checked first
/// by their own lookup in a `0..shape[dim]` column, so an index outside the axis is the mover's
/// `DOMAIN` (queued as the device's failure, which every later read reports) and never another
/// row's element. `None` where the staged gather is no dearer (its host work is
/// `outputs x shape[dim]` addresses, this one's `table + outputs`), or for what `select_rows`
/// does not take: the caller stages it.
fn gather_flat(dim: usize, tensor: &TtTensor, indices: &TtTensor) -> Option<TtTensor> {
    let shape = tensor.shape().to_vec();
    let out = indices.shape().to_vec();
    let n: usize = out.iter().product();
    let total: usize = shape.iter().product();
    let extent = *shape.get(dim)?;
    if n == 0
        || total == 0
        || total > i32::MAX as usize
        || indices.dtype() != DType::I32
        || tensor.device != indices.device
        || !tensor.is_storable()
        || !indices.is_storable()
        || (tensor.elem().is_none() && tensor.dtype() != DType::BF16)
        || !crate::server::supports_dram(tensor.device)
        || (n as u128) * (extent as u128) <= (total + n) as u128
    {
        return None;
    }
    let device = tensor.device;
    let index = index::restack(indices, vec![n]);
    // The check: `0..extent` looked up by every index (its result is the index itself).
    let column = nhwc::cached_metadata(
        device,
        "gather: an axis's positions",
        vec![extent],
        [extent, 1],
        burn_backend::Shape::new([extent, 1]),
        DType::I32,
        || (0..extent as u32).collect(),
    );
    let checked = select_rows_native(&column, &index)?;
    drop(checked);
    // Each output's offset from its coordinates off the axis, in the table's row-major order.
    let mut strides = vec![1usize; shape.len()];
    for d in (0..shape.len() - 1).rev() {
        strides[d] = strides[d + 1] * shape[d + 1];
    }
    let mut key = shape.clone();
    key.push(usize::MAX);
    key.extend_from_slice(&out);
    key.push(dim);
    let offsets = (0..shape.len()).any(|d| d != dim && out[d] > 1);
    let scaled = if strides[dim] == 1 {
        index
    } else {
        int::int_mul_scalar(index, (strides[dim] as i32).into())
    };
    let flat = if offsets {
        let base = nhwc::cached_metadata(
            device,
            "gather: offsets off the axis",
            key,
            [1, n],
            burn_backend::Shape::new([n]),
            DType::I32,
            || {
                (0..n)
                    .map(|e| {
                        let (mut rest, mut at) = (e, 0);
                        for d in (0..out.len()).rev() {
                            if d != dim {
                                at += (rest % out[d]) * strides[d];
                            }
                            rest /= out[d];
                        }
                        at as u32
                    })
                    .collect()
            },
        );
        int::int_add(base, scaled)
    } else {
        scaled
    };
    let table = index::restack(tensor, vec![total, 1]);
    let picked = select_rows_native(&table, &flat)?;
    Some(index::restack(&picked, out))
}

fn gather_native(dim: usize, tensor: TtTensor, indices: TtTensor) -> TtTensor {
    if dim + 1 == tensor.shape().num_dims() {
        if let Some(picked) = pick_columns_native(&tensor, &indices) {
            return picked;
        }
    }
    if let Some(picked) = gather_flat(dim, &tensor, &indices) {
        return picked;
    }
    let shape = tensor.shape().to_vec();
    let output = indices.shape().to_vec();
    assert!(
        dim < shape.len()
            && output.len() == shape.len()
            && shape
                .iter()
                .zip(&output)
                .enumerate()
                .all(|(d, (&a, &b))| d == dim || a == b)
            && tensor.is_storable()
            && indices.dtype() == DType::I32
            && tensor.device == indices.device
            && shape[dim] <= i32::MAX as usize,
        "invalid native gather geometry"
    );
    let mut results = Vec::new();
    for first in (0..indices.shape().num_elements()).step_by(32) {
        let count = 32.min(indices.shape().num_elements() - first);
        let mut sources = Vec::new();
        for flat in first..first + count {
            let mut index = flat;
            let mut coordinates = vec![0; shape.len()];
            for d in (0..shape.len()).rev() {
                coordinates[d] = index % output[d];
                index /= output[d];
            }
            for k in 0..shape[dim] {
                coordinates[dim] = k;
                let at = coordinates
                    .iter()
                    .zip(&shape)
                    .fold(0, |n, (&i, &d)| n * d + i);
                sources.push((0, at));
            }
        }
        let staged = mapped_native(&[&tensor], sources, vec![count, shape[dim]]);
        let index = mapped_native(
            &[&indices],
            (first..first + count).map(|i| (0, i)).collect(),
            vec![count, 1],
        );
        let (id, dims) = crate::server::gather_indexed(
            tensor.device,
            staged.to_dram().buffer.id,
            index.to_dram().buffer.id,
            [count, 1],
        );
        results.push(device_result_shaped(
            tensor.device,
            id,
            dims,
            dims.into(),
            tensor.dtype(),
        ));
    }
    let sources = (0..indices.shape().num_elements())
        .map(|i| (i / 32, i % 32))
        .collect();
    let refs: Vec<_> = results.iter().collect();
    mapped_native(&refs, sources, output)
}

/// Rows of a 32-bit matrix chosen by 1-D resident indices
/// (`Session::select_rows`): a lookup that reads the rows it returns and builds
/// no host address, where [`gather_native`] stages the whole table for every
/// element. `None` for what the primitive does not take (the caller
/// falls back): a table of rank other than two, one packed as two-byte or
/// BFP storage, indices that are not I32, an empty selection.
fn select_rows_native(tensor: &TtTensor, indices: &TtTensor) -> Option<TtTensor> {
    select_blocks_native(tensor, indices, 1)
}

/// [`select_rows_native`] where an index names `block` rows (1, 2, 4, 8 or 16) that start at a
/// multiple of it (`Session::select_row_blocks`): `[n block, cols]`.
fn select_blocks_native(tensor: &TtTensor, indices: &TtTensor, block: usize) -> Option<TtTensor> {
    let n = indices.shape().num_elements();
    // A BF16 table in its own slots (roadmap W1): its rows moved as they are, with no staging
    // (`gather_native`'s per-element repack of the table a token, 229 s for `step167`'s BF16 run).
    if tensor.shape().num_dims() != 2
        || (tensor.elem().is_none() && tensor.dtype() != DType::BF16)
        || indices.dtype() != DType::I32
        || indices.shape().num_dims() != 1
        || n == 0
        || tensor.device != indices.device
    {
        return None;
    }
    let [rows, cols] = tensor.stored()?;
    let (table, index) = (plain_dram(tensor), plain_dram(indices));
    let f32_storage =
        |d: &crate::tensor::DramRef| d.buffer.storage == crate::storage::StorageFormat::F32;
    if !f32_storage(&table)
        || !f32_storage(&index)
        || [table.buffer.rows, table.buffer.cols] != [rows, cols]
        || [index.buffer.rows, index.buffer.cols] != [1, n]
    {
        return None;
    }
    let (id, dims) = crate::server::select_rows(
        tensor.device,
        table.buffer.id,
        index.buffer.id,
        block,
        [n * block, cols],
    );
    Some(device_result_shaped(
        tensor.device,
        id,
        dims,
        vec![n * block, cols].into(),
        tensor.dtype(),
    ))
}

fn select_native(tensor: TtTensor, dim: usize, indices: TtTensor) -> TtTensor {
    let mut shape = tensor.shape().to_vec();
    assert!(dim < shape.len() && indices.shape().num_dims() == 1);
    // The rows of the stored matrix (`[1, .., 1, rows, cols]`, `dim` the rows): a free view onto
    // `[rows, cols]`, the row select, and a free view back, where the staged gather would expand
    // the indices to the whole result and write it element by element (a `[1, 1033, 8192]`
    // state's 9 rows: 1.09 GB written).
    if dim + 2 == shape.len() && shape[..dim].iter().all(|&d| d == 1) {
        // Only where the view is free (resident, not transposed); rank 2 is the matrix itself.
        let view = tensor.dram().is_some_and(|d| !d.transposed) && tensor.is_storable();
        let matrix = match (dim, view) {
            (0, _) => Some(tensor.clone()),
            (_, true) => Some(reshaped(
                tensor.clone(),
                [shape[dim], shape[dim + 1]].into(),
            )),
            (_, false) => None,
        };
        if let Some(rows) = matrix.and_then(|m| select_rows_native(&m, &indices)) {
            shape[dim] = indices.shape().num_elements();
            return reshaped(rows, shape.into());
        }
    }
    shape[dim] = indices.shape().num_elements();
    let mut index_shape = vec![1; shape.len()];
    index_shape[dim] = shape[dim];
    let indices = reshaped(indices, index_shape.into());
    let indices = expanded(&indices, shape.into(), "resident selection indices");
    gather_native(dim, tensor, indices)
}

fn scatter_add_native(
    dim: usize,
    tensor: TtTensor,
    indices: TtTensor,
    value: TtTensor,
) -> TtTensor {
    assert_eq!(tensor.dtype(), value.dtype());
    if dim + 1 == tensor.shape().num_dims() {
        if let Some(sum) = scatter_add_columns_native(&tensor, &indices, &value) {
            return sum;
        }
    }
    let dtype = tensor.dtype();
    let stored = matches!(dtype, DType::I32 | DType::Bool(_));
    if !stored {
        float_compute_dtype(&[&tensor, &value]);
    }
    let shape = tensor.shape().to_vec();
    let output = indices.shape().to_vec();
    assert!(
        dim < shape.len()
            && output.len() == shape.len()
            && output == value.shape().to_vec()
            && shape
                .iter()
                .zip(&output)
                .enumerate()
                .all(|(d, (&a, &b))| d == dim || a == b)
    );
    let tensor = if stored {
        tensor
    } else {
        float_compute_input(tensor)
    };
    let value = if stored {
        value
    } else {
        float_compute_input(value)
    };
    let mut current = pack_axis(&tensor, dim).expect("native scatter axis");
    let values = pack_axis(&value, dim).expect("native scatter values");
    let indices = pack_axis(&indices, dim).expect("native scatter indices");
    let rows = current.shape().to_vec()[0];
    let count = output[dim];
    let width = shape[dim];
    // Integer column coordinates are replayable metadata, never tensor data.
    let id = crate::server::metadata(
        tensor.device,
        (0..width).map(|i| i as u32).collect(),
        [1, width],
        Elem::I32,
    );
    let columns =
        device_result_shaped(tensor.device, id, [1, width], [1, width].into(), DType::I32);
    let columns = expanded(&columns, [rows, width].into(), "scatter columns");
    for j in 0..count {
        let index = mapped_native(
            &[&indices],
            (0..rows).map(|r| (0, r * count + j)).collect(),
            vec![rows, 1],
        );
        // The checked raw gather is also the domain dependency of the update.
        let selected = gather_native(1, current.clone(), index.clone());
        let value = mapped_native(
            &[&values],
            (0..rows).map(|r| (0, r * count + j)).collect(),
            vec![rows, 1],
        );
        let sum = match dtype {
            DType::I32 => int::int_add(selected, value),
            DType::Bool(_) => bool::bool_or(selected, value),
            _ => float::float_add(selected, value),
        };
        let index = expanded(&index, [rows, width].into(), "scatter indices");
        let mask = device_eltwise_ungated(kind_sfpu::INT_EQ, 0.0, &columns, Some(&index))
            .expect("integer scatter equality");
        let sum = expanded(&sum, [rows, width].into(), "scatter values");
        current = match dtype {
            DType::I32 => {
                let mask =
                    int::int_mul_scalar(bool::bool_into_int(mask, IntDType::I32), (-1i32).into());
                let old = int::bitwise_and(current, int::bitwise_not(mask.clone()));
                int::bitwise_or(old, int::bitwise_and(sum, mask))
            }
            DType::Bool(_) => bool::bool_or(current, bool::bool_and(mask, sum)),
            _ => float::float_mask_where(current, mask, sum),
        };
    }
    let sources = (0..tensor.shape().num_elements())
        .map(|mut flat| {
            let mut coords = vec![0; shape.len()];
            for d in (0..shape.len()).rev() {
                coords[d] = flat % shape[d];
                flat /= shape[d];
            }
            let mut row = 0;
            for d in 0..shape.len() {
                if d != dim {
                    row = row * shape[d] + coords[d];
                }
            }
            (0, row * width + coords[dim])
        })
        .collect();
    cast_native(mapped_native(&[&current], sources, shape), dtype)
}

/// `tensor` with `value`'s rows added to the rows `indices` name, in order, the indices resident
/// (`Session::select_add_rows`: three ops an index, where the mask loop of
/// [`scatter_add_native`] takes about twenty): an embedding's gradient. `None` for what it does
/// not take (the caller runs the loop): other than a rank-2 F32 table along dim 0 with 1-D I32
/// indices, packed storage, the matrix element-wise mode.
fn select_add_rows_native(
    tensor: &TtTensor,
    indices: &TtTensor,
    value: &TtTensor,
) -> Option<TtTensor> {
    let n = indices.shape().num_elements();
    if tensor.shape().num_dims() != 2
        || tensor.dtype() != DType::F32
        || value.dtype() != DType::F32
        || indices.dtype() != DType::I32
        || indices.shape().num_dims() != 1
        || value.shape().to_vec() != [n, tensor.shape()[1]]
        || tensor.device != indices.device
        || tensor.device != value.device
        || !crate::server::supports_dram(tensor.device)
        || matches!(
            crate::server::elementwise_mode(tensor.device),
            crate::ElementwiseMode::Matrix { .. }
        )
    {
        return None;
    }
    let [rows, cols] = tensor.stored()?;
    let (table, index, rows_in) = (plain_dram(tensor), plain_dram(indices), plain_dram(value));
    let f32_storage =
        |d: &crate::tensor::DramRef| d.buffer.storage == crate::storage::StorageFormat::F32;
    if !f32_storage(&table)
        || !f32_storage(&index)
        || !f32_storage(&rows_in)
        || [table.buffer.rows, table.buffer.cols] != [rows, cols]
        || [index.buffer.rows, index.buffer.cols] != [1, n]
        || [rows_in.buffer.rows, rows_in.buffer.cols] != [n, cols]
    {
        return None;
    }
    let (id, dims) = crate::server::select_add_rows(
        tensor.device,
        table.buffer.id,
        index.buffer.id,
        rows_in.buffer.id,
    );
    Some(device_result_shaped(
        tensor.device,
        id,
        dims,
        vec![rows, cols].into(),
        DType::F32,
    ))
}

fn select_add_native(tensor: TtTensor, dim: usize, indices: TtTensor, value: TtTensor) -> TtTensor {
    assert!(indices.shape().num_dims() == 1 && dim < value.shape().num_dims());
    if dim == 0 {
        if let Some(sum) = select_add_rows_native(&tensor, &indices, &value) {
            return sum;
        }
    }
    let shape = value.shape().to_vec();
    assert_eq!(shape[dim], indices.shape().num_elements());
    let mut index_shape = vec![1; shape.len()];
    index_shape[dim] = shape[dim];
    let indices = reshaped(indices, index_shape.into());
    let indices = expanded(&indices, shape.into(), "resident select-add indices");
    scatter_add_native(dim, tensor, indices, value)
}

/// Replace a logical slice using raw resident copies, including stepped views.
fn slice_assign_native(
    tensor: TtTensor,
    slices: &[burn_backend::Slice],
    value: TtTensor,
) -> TtTensor {
    let shape = tensor.shape().to_vec();
    assert!(
        tensor.is_storable()
            && value.is_storable()
            && tensor.dtype() == value.dtype()
            && tensor.device == value.device
            && slices.len() <= shape.len()
            && crate::server::supports_dram(tensor.device),
        "invalid native slice assignment"
    );
    let ranges: Vec<Vec<usize>> = shape
        .iter()
        .enumerate()
        .map(|(d, &n)| {
            let slice = slices
                .get(d)
                .cloned()
                .unwrap_or_else(burn_backend::Slice::full);
            let step = slice.step.unsigned_abs();
            assert!(step > 0, "slice assignment step must be nonzero");
            let range = slice.to_range(n);
            if slice.step > 0 {
                range.step_by(step).collect()
            } else {
                range.rev().step_by(step).collect()
            }
        })
        .collect();
    assert_eq!(
        value.shape().to_vec(),
        ranges.iter().map(Vec::len).collect::<Vec<_>>(),
        "slice assignment value shape differs"
    );
    let tv = tensor
        .as_strided()
        .unwrap_or_else(|| crate::views::Strided::of(tensor.to_dram(), &shape));
    let vs = value.shape().to_vec();
    let vv = value
        .as_strided()
        .unwrap_or_else(|| crate::views::Strided::of(value.to_dram(), &vs));
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .expect("slice assignment overflow");
    let dims = crate::tensor::stored_dims(&shape).expect("nonempty slice assignment");
    // A region of whole rows (a cache's positions): the value's rows written over a tile copy of a
    // plain destination, else one row gather. BF16 and F16 buffers are packed, which neither reads.
    let half = crate::tensor::is_half(tensor.dtype());
    let plain = tv.as_plain(&shape).is_some_and(|d| !d.transposed);
    let whole_rows = ranges
        .last()
        .is_some_and(|r| r.iter().copied().eq(0..shape[shape.len() - 1]));
    let mut written = (!half && plain)
        .then(|| region::assign_written(&shape, &ranges, (&vv, &vs)))
        .flatten();
    let mut vv = vv;
    if written.is_none() && !half && plain && whole_rows {
        // A value that is a view of parts of rows (a key split into heads): made a plain tensor
        // first, which costs the value's elements, not the destination's.
        vv = crate::views::Strided::of(value.to_dram(), &vs);
        written = region::assign_written(&shape, &ranges, (&vv, &vs));
    }
    let buffers = vec![tv.src.buffer.id, vv.src.buffer.id];
    let rows = (!half && written.is_none())
        .then(|| region::assign_rows((&tv, &shape), &ranges, (&vv, &vs)))
        .flatten();
    let (id, dims) = match (written, rows) {
        (Some(written), _) => {
            crate::server::assign_rows(tensor.device, buffers[0], buffers[1], written, dims)
        }
        (None, Some(rows)) => crate::server::gather_rows(tensor.device, buffers, rows, dims[1]),
        (None, None) => crate::server::repack_many(
            tensor.device,
            buffers,
            region::assign_elements((&tv, &shape), &ranges, (&vv, &vs)),
            dims,
        ),
    };
    device_result_shaped(tensor.device, id, dims, shape.into(), tensor.dtype())
}

/// A stand-in for [`crate::probe`]: a zero tensor of `shape` and `dtype` on the card.
pub(crate) fn stand_in(
    shape: burn_backend::Shape,
    device: &TtDevice,
    dtype: DType,
) -> Option<TtTensor> {
    native_zeros(shape, device, dtype)
}

fn native_zeros(shape: burn_backend::Shape, device: &TtDevice, dtype: DType) -> Option<TtTensor> {
    if !crate::server::attachable(*device) || !crate::server::supports_dram(*device) {
        return None;
    }
    let elem = match dtype {
        DType::F32 | DType::BF16 | DType::F16 => Elem::F32,
        DType::I32 => Elem::I32,
        DType::Bool(_) => Elem::Bool,
        _ => return None,
    };
    let dims = crate::tensor::stored_dims(&shape.to_vec())?;
    // An empty tensor has nothing to put on the device (its buffer would have a zero
    // dimension, which the device refuses): the caller builds it on the host, as
    // `native_random` does.
    if dims.contains(&0) {
        return None;
    }
    let (id, dims) = crate::server::zeros(*device, dims, elem, crate::tensor::is_half(dtype));
    Some(device_result_shaped(*device, id, dims, shape, dtype))
}

/// A resident tensor drawn by the seeded tile kernel
/// (`tt_kernels::prng`). `None` only where the device has no resident buffers
/// (unattached, or an engine without GDDR) or the shape is empty: the caller
/// then builds host construction data. On an attached GDDR device a failed
/// draw is an error at use, never a host retry.
fn native_random(
    shape: &burn_backend::Shape,
    draw: crate::random::Draw,
    device: &TtDevice,
    dtype: DType,
) -> Option<TtTensor> {
    if !crate::server::attachable(*device) || !crate::server::supports_dram(*device) {
        return None;
    }
    let dims = crate::tensor::stored_dims(&shape.to_vec())?;
    if dims.contains(&0) {
        return None;
    }
    let base = crate::random::next_base(*device);
    let (id, dims) = crate::server::random(*device, dims, draw, base);
    Some(device_result_shaped(
        *device,
        id,
        dims,
        shape.clone(),
        dtype,
    ))
}

/// Broadcast bytes on the device using row gathers and whole-matrix transposes.
/// No arithmetic or host readback is involved, including for scalar tensors.
pub(crate) fn expanded(tensor: &TtTensor, shape: burn_backend::Shape, op: &str) -> TtTensor {
    let from = tensor.shape().to_vec();
    let to = shape.to_vec();
    if from == to {
        return tensor.clone();
    }
    if !tensor.is_storable() || to.len() < from.len() || to.contains(&0) {
        fail(
            op,
            format_args!("{}, target_shape={shape:?}", context(tensor)),
        );
    }
    let mut padded = vec![1; to.len() - from.len()];
    padded.extend(from);
    if !padded.iter().zip(&to).all(|(&a, &b)| a == b || a == 1) {
        fail(
            op,
            format_args!("{}, target_shape={shape:?}", context(tensor)),
        );
    }
    if !crate::server::supports_dram(tensor.device) {
        fail(
            op,
            format_args!("{}, engine has no resident buffers", context(tensor)),
        );
    }
    if crate::tensor::is_half(tensor.dtype()) {
        // The row gather reads F32 buffers; a half-precision one is widened (exactly),
        // expanded and narrowed back (exactly: every value is one it came from).
        let dtype = tensor.dtype();
        let wide = cast_native(tensor.clone(), DType::F32);
        return cast_native(expanded(&wide, shape, op), dtype);
    }
    let rank = to.len();
    let rows: usize = to[..rank - 1].iter().product();
    let cols = to[rank - 1];
    let input_cols = padded[rank - 1];
    let source = plain_dram(tensor);
    // Reported apart from the op that broadcasts: a row list a row of the result, which an
    // operand that is a block of whole tile rows avoids (`block_of`).
    let _part = crate::report::part("broadcast/expand");
    let indices: Vec<(usize, usize)> = (0..rows)
        .map(|mut flat| {
            let mut coords = vec![0; rank - 1];
            for d in (0..rank - 1).rev() {
                coords[d] = flat % to[d];
                flat /= to[d];
            }
            let row = coords
                .iter()
                .zip(&padded)
                .fold(0, |acc, (&i, &n)| acc * n + if n == 1 { 0 } else { i });
            (0, row)
        })
        .collect();
    if input_cols == cols {
        let (id, dims) =
            crate::server::gather_rows(tensor.device, vec![source.buffer.id], indices, input_cols);
        let gathered = device_view(tensor.device, id, dims, None, tensor.dtype());
        return TtTensor::on_device(
            gathered.to_dram().clone(),
            shape,
            tensor.dtype(),
            tensor.device,
        );
    }
    // A trailing axis of one repeated `cols` times: [rows, 1] -> [1, rows] -> [cols, rows] ->
    // [rows, cols]. The middle two are one tile row `rows / 32` tiles wide, and a record names at
    // most `MAX_EXTENT` column tiles (`tt_isa::dm::record::TensorRef::decode`): past that the
    // copy was refused (`RANGE`, a nearest upsampling of `[1, 384, 64, 64]`, roadmap W1's
    // defect 5). So the rows go in chunks of at most `EXPAND_CHUNK_ROWS`, joined by one gather.
    let chunks: Vec<_> = indices
        .chunks(EXPAND_CHUNK_ROWS)
        .map(|chunk| {
            let n = chunk.len();
            let (id, dims) = crate::server::gather_rows(
                tensor.device,
                vec![source.buffer.id],
                chunk.to_vec(),
                input_cols,
            );
            let gathered = device_view(tensor.device, id, dims, None, tensor.dtype());
            let transposed = swapped_view(&gathered, 0, 1).expect("a gathered matrix");
            let transposed = plain_dram(&transposed);
            let (id, dims) = crate::server::gather_rows(
                tensor.device,
                vec![transposed.buffer.id],
                vec![(0, 0); cols],
                n,
            );
            let repeated = device_view(tensor.device, id, dims, None, tensor.dtype());
            let transposed = swapped_view(&repeated, 0, 1).expect("a gathered matrix");
            (plain_dram(&transposed), n)
        })
        .collect();
    if let [(whole, _)] = &chunks[..] {
        return TtTensor::on_device(whole.clone(), shape, tensor.dtype(), tensor.device);
    }
    let joined: Vec<(usize, usize)> = chunks
        .iter()
        .enumerate()
        .flat_map(|(i, &(_, n))| (0..n).map(move |r| (i, r)))
        .collect();
    let (id, dims) = crate::server::gather_rows(
        tensor.device,
        chunks.iter().map(|(d, _)| d.buffer.id).collect(),
        joined,
        cols,
    );
    let result = device_view(tensor.device, id, dims, None, tensor.dtype());
    TtTensor::on_device(
        result.to_dram().clone(),
        shape,
        tensor.dtype(),
        tensor.device,
    )
}

/// The rows [`expanded`] repeats along a trailing axis at once: `[1, rows]` must be at most
/// `tt_isa::dm::record::MAX_EXTENT` (65,536) tiles wide; a power of two well inside it.
const EXPAND_CHUNK_ROWS: usize = 1 << 20;

/// `tensor` broadcast to `shape` as a view that moves nothing (`Strided::broadcast`, read-in-place
/// R1): an F32, I32 or Bool tensor (four bytes an element) already on the device. A consumer that reads a broadcast where it lies takes
/// the tensor it repeats (`TtTensor::as_broadcast`); any other makes it a matrix by [`expanded`]'s
/// copy, as before. `None` where the shapes do not broadcast or the tensor is not such a tensor.
fn broadcast_view(tensor: &TtTensor, shape: &burn_backend::Shape) -> Option<TtTensor> {
    let from = tensor.shape().to_vec();
    let to = shape.to_vec();
    let dtype = tensor.dtype();
    if from == to
        || to.len() < from.len()
        || to.contains(&0)
        || !matches!(dtype, DType::F32 | DType::I32 | DType::Bool(_))
    {
        return None;
    }
    let pad = to.len() - from.len();
    if !from.iter().zip(&to[pad..]).all(|(&a, &b)| a == b || a == 1) {
        return None;
    }
    if !tensor.is_storable() || !crate::server::supports_dram(tensor.device) {
        return None;
    }
    if from.is_empty() {
        return None;
    }
    // A host tensor is uploaded, as `expanded`'s copy would upload it.
    let v = match tensor.as_view_unmade() {
        Some(v) => v,
        None => {
            tensor.to_dram();
            tensor.as_view_unmade()?
        }
    };
    if v.src.buffer.storage != crate::storage::StorageFormat::F32 {
        return None;
    }
    Some(TtTensor::view(
        v.broadcast(&from, &to),
        shape.clone(),
        dtype,
        tensor.device,
    ))
}

/// A device result that reads `parent`'s slots, keeping it alive: a view of the contents
/// `parent` names ([`crate::tensor::DramRef::generation`]).
fn device_view(
    device: TtDevice,
    id: crate::server::BufferId,
    [m, n]: [usize; 2],
    parent: Option<&crate::tensor::DramRef>,
    dtype: DType,
) -> TtTensor {
    let buffer = std::sync::Arc::new(crate::tensor::Buffer {
        id,
        device,
        rows: m,
        cols: n,
        storage: parent.map_or(crate::storage::StorageFormat::F32, |p| p.buffer.storage),
        plain: Default::default(),
        parent: parent.map(|p| p.buffer.clone()),
    });
    TtTensor::on_device(
        crate::tensor::DramRef::of(buffer, false, parent.map_or(0, |p| p.generation)),
        burn_backend::Shape::from(vec![m, n]),
        dtype,
        device,
    )
}

// Native approximations are held to the bounds in the SFPU operation gates.
// Supported inputs upload as needed; there is no reference-backend mode.

/// The shape `a` and `b` broadcast to (NumPy's rule, which Burn's binary ops
/// follow), or `None` if they do not.
/// Two operands of different shapes expanded to their broadcast shape by device
/// copies (`expanded`), for a binary kernel that takes equal shapes only. `None`
/// if the shapes already agree or do not broadcast.
fn broadcast_pair(op: &str, a: &TtTensor, b: &TtTensor) -> Option<(TtTensor, TtTensor)> {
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

fn broadcast_shape(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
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
fn device_eltwise(kind: u32, scalar: f32, a: &TtTensor, b: Option<&TtTensor>) -> Option<TtTensor> {
    device_eltwise_ungated(kind, scalar, a, b)
}

/// [`device_eltwise`] for native compositions: for a composition that has
/// already decided, on its whole input, to run on the device, or one that is
/// exact as composed (a gather's masked sum).
fn device_eltwise_ungated(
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
fn device_op(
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
fn block_of(x: &[usize], y: &[usize]) -> bool {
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
fn block_view(t: &TtTensor) -> Option<(crate::views::Strided, [usize; 2])> {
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
fn relaid(x: &TtTensor, shape: &[usize], strides: &[[usize; 2]]) -> Option<TtTensor> {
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
/// in the matrix element-wise mode, which reads whole buffers. `None` for
/// anything else (the caller materialises the view).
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
    } else if matches!(
        crate::server::elementwise_mode(device),
        crate::ElementwiseMode::Matrix { .. }
    ) {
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
enum PowY<'a> {
    Tensor(&'a TtTensor),
    Scalar(f32),
    Int(&'a TtTensor),
}

/// `x^y` on the device (`tt_kernels::session::Session::pow`, one op), if
/// that is where the data is -- `x` an `F32` tensor, `y` one of its shape (or
/// an `I32` one) or a scalar, one of them already on the device, none a
/// transposed view; an approximation, so gated as [`device_eltwise`] gates
/// one. `None` otherwise.
fn device_pow(x: &TtTensor, y: PowY<'_>) -> Option<TtTensor> {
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

/// `t`, a device result, as `dtype` -- a comparison's requested bool store,
/// which every store shares on the device (`Elem::Bool`).
fn retyped(t: TtTensor, dtype: DType) -> TtTensor {
    let d = t.dram().expect("a device result").clone();
    TtTensor::on_device(d, t.shape(), dtype, t.device)
}

/// The two dimensions of a matrix already on the device swapped, as a view of
/// the same buffer, whatever its element type -- the device matmul reads it
/// transposed, and a host op downloads it transposed. `None` for anything else.
fn swapped_view(tensor: &TtTensor, dim1: usize, dim2: usize) -> Option<TtTensor> {
    if !(tensor.is_storable_matrix() && dim1 != dim2 && dim1 < 2 && dim2 < 2) {
        return None;
    }
    let d = tensor.dram()?;
    let d = crate::tensor::DramRef::of(d.buffer.clone(), !d.transposed, d.generation);
    let s = tensor.shape().to_vec();
    Some(TtTensor::on_device(
        d,
        burn_backend::Shape::from(vec![s[1], s[0]]),
        tensor.dtype(),
        tensor.device,
    ))
}

/// `tensor` reshaped, a view of the same slots when the new shape is stored as
/// the same matrix (`crate::tensor::stored_dims`: `[1, n]` and `[n]`, `[2, 3,
/// 4]` and `[6, 4]`), so a reshape of a device tensor costs nothing and keeps
/// it there; else `host`'s, on the host copy -- sharing the source's
/// device-copy slot where there is none yet, so a bias reshaped every forward
/// pass is uploaded once.
pub(crate) fn reshaped(tensor: TtTensor, shape: burn_backend::Shape) -> TtTensor {
    let same =
        tensor.stored().is_some() && tensor.stored() == crate::tensor::stored_dims(&shape.to_vec());
    if let Some(d) = tensor.dram().filter(|d| !d.transposed) {
        if same && tensor.is_storable() {
            assert_eq!(
                tensor.shape().num_elements(),
                shape.num_elements(),
                "invalid reshape"
            );
            return TtTensor::on_device(d.clone(), shape, tensor.dtype(), tensor.device);
        }
    }
    if tensor.storage_format() != crate::storage::StorageFormat::F32 {
        return reshaped(bfp_compute_input(tensor), shape);
    }
    if tensor.computed_on_device() && crate::server::supports_dram(tensor.device) {
        if let (Some([r, c]), Some(target)) =
            (tensor.stored(), crate::tensor::stored_dims(&shape.to_vec()))
        {
            if target == [c, r] && (r == 1 || c == 1) {
                let plain = plain_dram(&tensor);
                let view = TtTensor::on_device(
                    crate::tensor::DramRef::of(plain.buffer, true, plain.generation),
                    burn_backend::Shape::new([c, r]),
                    tensor.dtype(),
                    tensor.device,
                );
                return TtTensor::on_device(
                    plain_dram(&view),
                    shape,
                    tensor.dtype(),
                    tensor.device,
                );
            }
        }
    }
    if tensor.computed_on_device() {
        fail(
            "reshape",
            format_args!("{}, target_shape={shape:?}", context(&tensor)),
        );
    }
    let host = tensor.host().clone().reshape(shape.clone());
    if same && tensor.is_storable() && tensor.dram().is_none() {
        return tensor.reshaped_host(host, shape);
    }
    TtTensor::new(host, tensor.device)
}

/// On `device`, and for a tensor the device stores on an engine that keeps
/// tensors, resident there: `Tensor::to_device` is how a caller says "this
/// lives on the card" (a dataset, its labels, a mask).
fn to_device_resident(tensor: TtTensor, device: &TtDevice) -> TtTensor {
    let t = retag(tensor, device);
    if t.is_storable() && crate::server::supports_dram(*device) {
        let _ = t.to_dram();
    }
    t
}

/// A tensor's data, for `into_data`: a failed download is the future's
/// `ExecutionError` -- what `try_into_data` returns -- unless strict mode asks
/// for the panic at the failing call.
fn read_back(tensor: TtTensor) -> impl Future<Output = Result<TensorData, ExecutionError>> + Send {
    let strict = crate::report::strict_here();
    async move {
        match tensor.try_into_host() {
            Ok(host) => Ok(host.into_data()),
            Err(e) if strict => panic!("{e}"),
            Err(e) => Err(ExecutionError::WithContext {
                reason: e.to_string(),
            }),
        }
    }
}

pub mod float {
    pub use super::index::{float_cross, float_gather_nd, float_scatter_nd};
    pub use super::scan::{float_cummax, float_cummin, float_cumprod, float_cumsum};
    pub use super::sort::{
        float_argsort, float_argtopk, float_sort, float_sort_with_indices, float_topk,
    };
    use super::*;
    use burn_backend::Scalar;
    use num_traits::ToPrimitive;
    use tt_kernels::kind;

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
            [rows, cols] => {
                dim == 1 && (rows <= 32 || cols <= 32 * tt_kernels::tensor::ARGMAX_RUN_MAX)
            }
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
        let clean = device_eltwise(kind_sfpu::MASK_FILL, f32::NEG_INFINITY, &tensor, Some(&nan))
            .expect("mask");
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
        let not_nan =
            device_eltwise(kind_sfpu::BOOL_NOT, 0.0, &nan, None).expect("predicate negation");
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
        let index = device_eltwise(kind_sfpu::INDEX_TO_I32, 0.0, &positive, None)
            .expect("native index cast");
        let mut output = shape;
        output[dim] = 1;
        reshaped(index, burn_backend::Shape::from(output))
    }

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

    pub fn float_expand(tensor: TtTensor, shape: burn_backend::Shape) -> TtTensor {
        broadcast_view(&tensor, &shape).unwrap_or_else(|| expanded(&tensor, shape, "float_expand"))
    }

    macro_rules! binary {
        ($name:ident, $kind:expr) => {
            /// On the device where the data is ([`super::device_eltwise`]),
            /// unsupported inputs fail.
            pub fn $name(
                lhs: FloatTensor<TtBackend>,
                rhs: FloatTensor<TtBackend>,
            ) -> FloatTensor<TtBackend> {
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
    binary!(float_add, kind::ADD);
    binary!(float_sub, kind::SUB);
    binary!(float_mul, kind::MUL);
    // Within one ulp of Flex's correctly rounded quotient, not bit for bit:
    // an SFPU approximation (`tt_kernels::sfpu::ops::kind_sfpu::DIV`).
    binary!(float_div, tt_kernels::sfpu::ops::kind_sfpu::DIV);

    /// `exp(lhs - rhs)` in one SFPU pass (`kind_sfpu::SUB_EXP`), bit for bit the two ops: a
    /// softmax's numerator, `rhs` its rows' maximum. Burn's composition where the pass does not
    /// apply.
    pub fn float_sub_exp(
        lhs: FloatTensor<TtBackend>,
        rhs: FloatTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        if let Some(t) = device_eltwise(
            tt_kernels::sfpu::ops::kind_sfpu::SUB_EXP,
            0.0,
            &lhs,
            Some(&rhs),
        ) {
            return t;
        }
        float_exp(float_sub(lhs, rhs))
    }

    /// Compound fused addition and ReLU (`relu(lhs + rhs)`) executed in a single SFPU pass.
    pub fn float_add_relu(
        lhs: FloatTensor<TtBackend>,
        rhs: FloatTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        if let Some(t) = device_eltwise(
            tt_kernels::sfpu::ops::kind_sfpu::ADD_RELU,
            0.0,
            &lhs,
            Some(&rhs),
        ) {
            return t;
        }
        super::activation::relu(float_add(lhs, rhs))
    }

    /// `silu(x) * y` (`SILU_MUL`), or `x * sigmoid(x)` (`SILU`) without `y`, in one SFPU pass:
    /// bit for bit `sigmoid(x)`, `float_mul(x, s)` and `float_mul(t, y)` on this backend, for
    /// F32 operands of one shape where those run as SFPU ops (not the matrix element-wise
    /// mode). `None` where they would not: the caller runs the separate ops, whose own paths
    /// (widening, block-float storage, broadcasts) then apply.
    pub fn float_silu_mul(x: &TtTensor, y: Option<&TtTensor>) -> Option<TtTensor> {
        use tt_kernels::sfpu::ops::kind_sfpu;
        let plain = |t: &TtTensor| {
            t.dtype() == DType::F32 && t.storage_format() == crate::storage::StorageFormat::F32
        };
        if !plain(x)
            || y.is_some_and(|y| !plain(y) || y.shape() != x.shape())
            || matches!(
                crate::server::elementwise_mode(x.device),
                crate::ElementwiseMode::Matrix { .. }
            )
        {
            return None;
        }
        let kind = if y.is_some() {
            kind_sfpu::SILU_MUL
        } else {
            kind_sfpu::SILU
        };
        device_eltwise(kind, 0.0, x, y)
    }

    /// `c + a * b` in one SFPU pass (`kind_sfpu::MUL_ADD`), bit for bit `float_mul` then
    /// `float_add(c, product)` where those run as SFPU ops on plain F32 of one shape. `None`
    /// elsewhere: the caller runs the separate ops.
    pub fn float_mul_add(a: &TtTensor, b: &TtTensor, c: &TtTensor) -> Option<TtTensor> {
        use tt_kernels::sfpu::ops::kind_sfpu;
        let f32 = |t: &TtTensor| {
            t.dtype() == DType::F32 && t.storage_format() == crate::storage::StorageFormat::F32
        };
        // A `b` that broadcasts to `a` (RoPE's table over the heads) laid out as `a` is, by the
        // tile copies `float_mul` makes and keeps beside it (`relaid`): the kernel then reads
        // three operands of one layout.
        let laid;
        let b = if b.shape() == a.shape() {
            b
        } else {
            let v = a.as_strided()?;
            laid = super::relaid(b, &a.shape().to_vec(), &v.strides)?;
            &laid
        };
        if !f32(a)
            || !f32(b)
            || !f32(c)
            || c.shape() != a.shape()
            || matches!(
                crate::server::elementwise_mode(a.device),
                crate::ElementwiseMode::Matrix { .. }
            )
        {
            return None;
        }
        let op = tt_kernels::tensor::Eltwise {
            kind: kind_sfpu::MUL_ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        device_op(op, a, Some(b), Some(c))
    }

    /// One element-wise op of `kind` with its `scalars` over `args` (one to three, one shape):
    /// an SFPU kind or an interned chain (`tt_kernels::sfpu::chain`), only on plain F32 operands
    /// in `ElementwiseMode::Sfpu`, where it is bit for bit the ops it stands for. `None` elsewhere:
    /// the caller runs those ops.
    pub fn float_eltwise_f32(kind: u32, scalars: [f32; 2], args: &[&TtTensor]) -> Option<TtTensor> {
        float_eltwise_f32_as(kind, scalars, args, None)
    }

    /// [`float_eltwise_f32`], its result rounded once to `out` as [`device_op_as`] does.
    pub fn float_eltwise_f32_as(
        kind: u32,
        scalars: [f32; 2],
        args: &[&TtTensor],
        out: Option<DType>,
    ) -> Option<TtTensor> {
        let (&a, rest) = args.split_first()?;
        let plain = |t: &&TtTensor| {
            t.dtype() == DType::F32
                && t.storage_format() == crate::storage::StorageFormat::F32
                && t.shape() == a.shape()
                && t.device == a.device
        };
        if rest.len() > 2
            || !args.iter().all(plain)
            || !matches!(
                crate::server::elementwise_mode(a.device),
                crate::ElementwiseMode::Sfpu
            )
        {
            return None;
        }
        let op = tt_kernels::tensor::Eltwise {
            kind,
            scalar: scalars[0],
            scalar2: scalars[1],
        };
        device_op_as(op, a, rest.first().copied(), rest.get(1).copied(), out)
    }

    /// An element-wise chain (`tt_kernels::sfpu::chain`) past one shape, its result `out`'s
    /// shape (roadmap G2.2): a chain with a row sum over the rows of one tile row (`[.., r, c]`
    /// to `[.., 1, c]`, the operands read before the sum `r` rows, those read after it one), or a
    /// two-operand chain whose second operand is a column of the first's matrix
    /// (`tt_kernels::sfpu::ops::Broadcast::Col`). Only on plain F32 operands in
    /// `ElementwiseMode::Sfpu`, where it is bit for bit the ops it stands for; `None` elsewhere
    /// (the caller runs those ops).
    pub fn float_chain_f32(
        kind: u32,
        args: &[&TtTensor],
        out: burn_backend::Shape,
    ) -> Option<TtTensor> {
        let (&a, _) = args.split_first()?;
        let device = a.device;
        let plain = |t: &&TtTensor| {
            t.dtype() == DType::F32
                && t.storage_format() == crate::storage::StorageFormat::F32
                && t.device == device
                && t.is_storable()
        };
        if args.len() > 3
            || !args.iter().all(plain)
            || !crate::server::supports_dram(device)
            || !matches!(
                crate::server::elementwise_mode(device),
                crate::ElementwiseMode::Sfpu
            )
        {
            return None;
        }
        let chain = tt_kernels::sfpu::chain::get(kind)?;
        if chain.inputs() != args.len() {
            return None;
        }
        let stored = |t: &TtTensor| crate::tensor::stored_dims(&t.shape().to_vec());
        let dims: Vec<[usize; 2]> = args.iter().map(|t| stored(t)).collect::<Option<_>>()?;
        let cols = dims[0][1];
        let reduction = chain.reduces();
        match &reduction {
            Some(r) => {
                let fits = dims
                    .iter()
                    .enumerate()
                    .all(|(k, &d)| d == [if r.before[k] { r.rows as usize } else { 1 }, cols]);
                if !fits || crate::tensor::stored_dims(&out.to_vec())? != [1, cols] {
                    return None;
                }
            }
            None => {
                let same = args.iter().all(|t| t.shape() == a.shape());
                let column = args.len() == 2
                    && dims[1] == [dims[0][0], 1]
                    && broadcast_shape(&a.shape().to_vec(), &args[1].shape().to_vec())
                        .is_some_and(|s| s == a.shape().to_vec());
                if !(same || column) || out != a.shape() {
                    return None;
                }
            }
        }
        // Held until the op is queued: a transposed view's copy is freed when dropped.
        let drams: Vec<_> = args.iter().map(|t| plain_dram(t)).collect();
        let ids: Vec<_> = drams.iter().map(|d| d.buffer.id).collect();
        let op = tt_kernels::tensor::Eltwise {
            kind,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let (id, got) = crate::server::chain_op(
            device,
            op,
            ids[0],
            ids.get(1).copied(),
            ids.get(2).copied(),
            [if reduction.is_some() { 1 } else { dims[0][0] }, cols],
        );
        drop(drams);
        Some(device_result_shaped(device, id, got, out, DType::F32))
    }

    /// Whether [`float_l2_clip`] runs on `x`: F32 stored as F32 on a device with GDDR, the
    /// element-wise ops on the SFPU, a row that fits a job, and a bound that is a number.
    pub fn l2_clip_applies(x: &TtTensor, cap: f32) -> bool {
        let shape = x.shape().to_vec();
        x.dtype() == DType::F32
            && x.storage_format() == crate::storage::StorageFormat::F32
            && !shape.is_empty()
            && !shape.contains(&0)
            && !cap.is_nan()
            && x.is_storable()
            && crate::server::supports_dram(x.device)
            && !matches!(
                crate::server::elementwise_mode(x.device),
                crate::ElementwiseMode::Matrix { .. }
            )
            && tt_kernels::sfpu::norm::fits(shape[shape.len() - 1])
    }

    /// An L2 clip, `x min(scale / (|x| + eps), cap)` with `|x|` the L2 norm over the last
    /// dimension, as one call (`Session::l2_clip`): the factor in one kernel
    /// (`tt_kernels::sfpu::norm::Statistic::L2Clip`) and the product by it, one op on a decode
    /// step's heads (`tt_kernels::tensor::row_statistic_apply`), else two. Bit for bit
    /// `float_mul(x, x)`, `float_sum_dim`, `float_sqrt`, `float_add_scalar(eps)`, `float_recip`,
    /// `float_mul_scalar(scale)`, `float_greater_elem(cap)`, `float_mask_fill(cap)` and `float_mul`
    /// on this backend (Burn's `clamp_max` as burn-fusion lowers it), where those run as SFPU ops
    /// on F32 and a row fits one job. `None` where they would not: the caller runs the separate
    /// ops.
    pub fn float_l2_clip(x: &TtTensor, eps: f32, scale: f32, cap: f32) -> Option<TtTensor> {
        if !l2_clip_applies(x, cap) {
            return None;
        }
        let d = plain_dram(x);
        let (id, dims) = crate::server::l2_clip(x.device, d.buffer.id, eps, scale, cap);
        Some(device_result_shaped(
            x.device,
            id,
            dims,
            x.shape(),
            DType::F32,
        ))
    }

    /// Burn's `RmsNorm` without its scale, `x / sqrt(mean(x x) + eps)` over the last dimension,
    /// as two ops: the statistic in one kernel (`tt_kernels::sfpu::norm`), then `float_div` by
    /// it. Bit for bit `float_mul(x, x)`, `float_mean_dim`, `float_add_scalar(eps)`, `float_sqrt`
    /// and `float_div` on this backend, where those run as SFPU ops on F32 (not the matrix
    /// element-wise mode) and a row fits one job. `None` where they would not: the caller runs
    /// the separate ops.
    pub fn float_rms_norm(x: &TtTensor, eps: f32) -> Option<TtTensor> {
        let shape = x.shape().to_vec();
        let cols = *shape.last()?;
        if x.dtype() != DType::F32
            || x.storage_format() != crate::storage::StorageFormat::F32
            || shape.contains(&0)
            || !x.is_storable()
            || !crate::server::supports_dram(x.device)
            || matches!(
                crate::server::elementwise_mode(x.device),
                crate::ElementwiseMode::Matrix { .. }
            )
            || !norm::takes_width(x, cols, cols)
        {
            return None;
        }
        // The statistic and the division as one op where the session can
        // (`Session::rms_norm`), else the two: bit for bit either way.
        let d = plain_dram(x);
        let (id, dims) = crate::server::rms_norm(x.device, d.buffer.id, None, eps);
        Some(device_result_shaped(
            x.device,
            id,
            dims,
            burn_backend::Shape::from(shape),
            DType::F32,
        ))
    }

    /// `atan2(lhs, rhs)` on the device where the data is, within
    /// `ops::ATAN2_BOUND`, a denormal operand read as a zero of its sign; else
    /// Flex's. Operands of one shape only: a broadcast is refused, not sent to
    /// the host -- the device has no program for it (its row form would not
    /// fit a slot, `isa-coverage.md` 10.2f), and burn-flex is not to be
    /// relied on.
    pub fn float_atan2(
        lhs: FloatTensor<TtBackend>,
        rhs: FloatTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        if lhs.shape() != rhs.shape() {
            fail("float_atan2", format_args!("lhs=({}), rhs=({}); expand operands to one shape first (isa-coverage.md 10.2f)", context(&lhs), context(&rhs)));
        }
        let kind = tt_kernels::sfpu::ops::kind_sfpu::ATAN2;
        if let Some(t) = device_eltwise(kind, 0.0, &lhs, Some(&rhs)) {
            return t;
        }
        fail(
            "float_atan2",
            format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
        )
    }

    /// `1/x` on the device where the data is, within one ulp of Flex's
    /// (`kind_sfpu::RECIP`), unsupported inputs fail.
    pub fn float_recip(tensor: FloatTensor<TtBackend>) -> FloatTensor<TtBackend> {
        if let Some(t) = device_eltwise(tt_kernels::sfpu::ops::kind_sfpu::RECIP, 0.0, &tensor, None)
        {
            return t;
        }
        fail("float_recip", format_args!("tensor=({})", context(&tensor)))
    }

    macro_rules! unary_sfpu {
        ($name:ident, $kind:expr, $doc:literal) => {
            #[doc = $doc]
            pub fn $name(tensor: FloatTensor<TtBackend>) -> FloatTensor<TtBackend> {
                if let Some(t) = device_eltwise($kind, 0.0, &tensor, None) {
                    return t;
                }
                fail(
                    stringify!($name),
                    format_args!("tensor=({})", context(&tensor)),
                )
            }
        };
    }
    unary_sfpu!(
        float_exp,
        tt_kernels::sfpu::ops::kind_sfpu::EXP,
        "`e^x` on the device where the data is, within `ops::EXP_BOUND` of the exact value, unsupported inputs fail."
    );
    unary_sfpu!(
        float_log,
        tt_kernels::sfpu::ops::kind_sfpu::LOG,
        "`ln x` on the device where the data is, within `ops::LOG_BOUND` of the exact value, unsupported inputs fail."
    );

    /// `x / s` on the device where the data is, within one ulp of Flex's
    /// (`kind_sfpu::DIV_SCALAR`), unsupported inputs fail.
    pub fn float_div_scalar(lhs: FloatTensor<TtBackend>, rhs: Scalar) -> FloatTensor<TtBackend> {
        use num_traits::ToPrimitive;
        let s = rhs.to_f64().expect("a float scalar") as f32;
        if let Some(t) = device_eltwise(tt_kernels::sfpu::ops::kind_sfpu::DIV_SCALAR, s, &lhs, None)
        {
            return t;
        }
        fail("float_div_scalar", format_args!("lhs=({})", context(&lhs)))
    }

    /// On the device where the data is, unsupported inputs fail. The scalar is converted
    /// exactly as Flex converts it (`to_f64() as f32`, `burn-flex`
    /// `ops/binary.rs:454`).
    pub fn float_mul_scalar(lhs: FloatTensor<TtBackend>, rhs: Scalar) -> FloatTensor<TtBackend> {
        use num_traits::ToPrimitive;
        let s = rhs.to_f64().expect("a float scalar") as f32;
        if let Some(t) = device_eltwise(kind::MUL_SCALAR, s, &lhs, None) {
            return t;
        }
        fail("float_mul_scalar", format_args!("lhs=({})", context(&lhs)))
    }

    /// On the device where the data is, unsupported inputs fail; the scalar converted as
    /// Flex converts it.
    pub fn float_add_scalar(lhs: FloatTensor<TtBackend>, rhs: Scalar) -> FloatTensor<TtBackend> {
        use num_traits::ToPrimitive;
        let s = rhs.to_f64().expect("a float scalar") as f32;
        if let Some(t) = device_eltwise(kind::ADD_SCALAR, s, &lhs, None) {
            return t;
        }
        fail("float_add_scalar", format_args!("lhs=({})", context(&lhs)))
    }

    /// `x - s` as `x + (-s)`: the same bits in IEEE arithmetic, signed zeros
    /// included (`ADD_SCALAR`). On the device where the data is, unsupported inputs fail.
    pub fn float_sub_scalar(lhs: FloatTensor<TtBackend>, rhs: Scalar) -> FloatTensor<TtBackend> {
        use num_traits::ToPrimitive;
        let s = rhs.to_f64().expect("a float scalar") as f32;
        if let Some(t) = device_eltwise(kind::ADD_SCALAR, -s, &lhs, None) {
            return t;
        }
        fail("float_sub_scalar", format_args!("lhs=({})", context(&lhs)))
    }

    /// `lhs @ rhs` over the last two dimensions, with the leading ones
    /// broadcast as Burn broadcasts them, on the device both are tagged with.
    ///
    /// F32 only: other dtypes fail explicitly because the device path
    /// stages FP32 operands and nothing narrower has been gated yet. Each
    /// `[m, k] @ [k, n]` in the batch is one [`crate::server::matmul`] call.
    pub fn float_matmul(
        lhs: FloatTensor<TtBackend>,
        rhs: FloatTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        let device = lhs.device;
        assert_eq!(
            device, rhs.device,
            "float_matmul: operands on different devices ({} and {})",
            lhs.device, rhs.device
        );
        if lhs.dtype() != DType::F32 || rhs.dtype() != DType::F32 {
            fail(
                "float_matmul",
                format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
            );
        }
        // `MatmulMode::Exact`: F32 products summed in order on the SFPU, not the Matrix Unit.
        if let Some(t) = super::exact_matmul::exact_matmul(&lhs, &rhs) {
            return t;
        }
        // `MatmulMode::Accurate`: integer slices with shared exponents on the Matrix Unit.
        if let Some(t) = super::accurate_matmul::accurate_matmul(&lhs, &rhs) {
            return t;
        }
        // Phase 9: two matrices on an engine that keeps tensors on the device
        // stay there -- operands uploaded once, the result never downloaded
        // unless a host op asks for it (`tensor.rs`).
        if lhs.is_matrix_f32() && rhs.is_matrix_f32() && crate::server::supports_dram(device) {
            let a = lhs.to_dram().clone();
            let b = rhs.to_dram().plain_for_matmul(|| plain_dram(&rhs));
            let (id, [m, n]) = crate::server::matmul_dram(
                device,
                a.buffer.id,
                a.transposed,
                b.buffer.id,
                b.transposed,
            );
            return device_result(device, id, [m, n]);
        }
        // A view on the left is read where it lies by the batched product
        // (its blocks may be transposed: a gradient through `K^T`); folding
        // it would first make it a plain matrix.
        if lhs.is_view() {
            if let Some(t) = batched_matmul(&lhs, &rhs) {
                return t;
            }
        }
        if let Some(t) = folded_matmul(&lhs, &rhs) {
            return t;
        }
        if let Some(t) = batched_matmul(&lhs, &rhs) {
            return t;
        }
        if let Some(t) = materialized_batched_matmul(&lhs, &rhs) {
            return t;
        }
        let ls = lhs.shape().to_vec();
        let rs = rhs.shape().to_vec();
        let rank = ls.len().max(rs.len());
        assert!(
            rank >= 2 && ls.len() >= 2 && rs.len() >= 2,
            "float_matmul needs rank >= 2"
        );
        let (m, k) = (ls[ls.len() - 2], ls[ls.len() - 1]);
        let (k2, n) = (rs[rs.len() - 2], rs[rs.len() - 1]);
        assert_eq!(k, k2, "float_matmul: [.., {m}, {k}] @ [.., {k2}, {n}]");

        // Broadcast the batch dimensions, right-aligned, as Burn does.
        let pad = |s: &[usize]| -> Vec<usize> {
            let mut v = vec![1; rank - s.len()];
            v.extend_from_slice(&s[..s.len() - 2]);
            v
        };
        let (lb, rb) = (pad(&ls), pad(&rs));
        let batch: Vec<usize> = lb
            .iter()
            .zip(&rb)
            .map(|(&a, &b)| {
                assert!(
                    a == b || a == 1 || b == 1,
                    "float_matmul: batch {lb:?} vs {rb:?}"
                );
                a.max(b)
            })
            .collect();
        let expand = |t: HostBuffer, mut tail: Vec<usize>| -> Vec<f32> {
            let mut shape = batch.clone();
            shape.append(&mut tail);
            t.expand(burn_backend::Shape::from(shape))
                .into_data()
                .to_vec::<f32>()
                .expect("F32 input")
        };
        let a = expand(lhs.into_host(), vec![m, k]);
        let b = expand(rhs.into_host(), vec![k, n]);
        let count: usize = batch.iter().product();
        let mut out = Vec::with_capacity(count * m * n);
        for i in 0..count {
            let c = crate::server::matmul(
                device,
                &a[i * m * k..(i + 1) * m * k],
                &b[i * k * n..(i + 1) * k * n],
                [m, k, n],
            );
            out.extend_from_slice(&c);
        }
        let mut shape = batch;
        shape.extend([m, n]);
        TtTensor::new(HostBuffer::from_data(TensorData::new(out, shape)), device)
    }

    /// `[.., m, k] @ [1, .., 1, k, n]` -- a Linear over a rank-N input, whose
    /// weight Burn's `linear` unsqueezes to the input's rank -- as one matrix
    /// product: the batch folds into the rows, `[prod(..) m, k] @ [k, n]`,
    /// exactly the product per batch element, and the reshapes on either side
    /// are views of resident data (`stored_dims`). On the device whenever the
    /// rank-2 product is; `None` when the rhs has a real batch (B6).
    fn folded_matmul(lhs: &TtTensor, rhs: &TtTensor) -> Option<TtTensor> {
        use burn_backend::Shape;
        let (ls, rs) = (lhs.shape().to_vec(), rhs.shape().to_vec());
        if ls.len() < 2 || rs.len() < 2 || ls.len().max(rs.len()) == 2 {
            return None;
        }
        if rs[..rs.len() - 2].iter().any(|&b| b != 1) {
            return None;
        }
        let (k, n) = (rs[rs.len() - 2], rs[rs.len() - 1]);
        if ls[ls.len() - 1] != k {
            return None;
        }
        let rows: usize = ls[..ls.len() - 1].iter().product();
        let mut out = vec![1; rs.len().saturating_sub(ls.len())];
        out.extend_from_slice(&ls[..ls.len() - 1]);
        out.push(n);
        let a = float_reshape(lhs.clone(), Shape::new([rows, k]));
        let b = float_reshape(rhs.clone(), Shape::new([k, n]));
        Some(float_reshape(float_matmul(a, b), Shape::from(out)))
    }

    /// A batched matmul of resident operands, or views of them -- attention's
    /// heads, `K^T` -- on the card: each batch element's operands a block of
    /// its operand's buffer, read where it lies, the products stacked into
    /// one `[batch m, n]` buffer (`Session::matmul_dram_batched`). Operands
    /// still on the host are uploaded, as the 2-D path does. `None` -- the
    /// host-staged path -- when a batch dimension broadcasts other than
    /// from 1, the last two dimensions of an operand are not a block of its
    /// buffer, or its blocks are neither whole tiles nor whole rows of it
    /// (`Strided::matrix_blocks`).
    pub(crate) fn batched_matmul(lhs: &TtTensor, rhs: &TtTensor) -> Option<TtTensor> {
        let plan = batched_plan(lhs, rhs)?;
        let (id, dims) =
            crate::server::matmul_dram_batched(lhs.device, plan.a, plan.b, plan.items, plan.mkn);
        let mut shape = plan.batch;
        shape.extend([plan.mkn[0], plan.mkn[2]]);
        Some(device_result_shaped(
            lhs.device,
            id,
            dims,
            burn_backend::Shape::from(shape),
            DType::F32,
        ))
    }

    /// What [`batched_matmul`] submits: the operands' buffers, a pair of
    /// blocks a product, `[m, k, n]`, and the broadcast batch dimensions.
    pub(crate) struct BatchedPlan {
        pub(crate) a: crate::BufferId,
        pub(crate) b: crate::BufferId,
        pub(crate) items: Vec<(crate::Block, crate::Block)>,
        pub(crate) mkn: [usize; 3],
        pub(crate) batch: Vec<usize>,
    }

    /// [`batched_matmul`]'s plan for `lhs @ rhs`, or `None` where it takes
    /// another path.
    pub(crate) fn batched_plan(lhs: &TtTensor, rhs: &TtTensor) -> Option<BatchedPlan> {
        let (mkn, batch) = batched_dims(lhs, rhs)?;
        let (a, ba) = operand_blocks(lhs, &batch)?;
        let (b, bb) = operand_blocks(rhs, &batch)?;
        Some(BatchedPlan {
            a,
            b,
            items: ba.into_iter().zip(bb).collect(),
            mkn,
            batch,
        })
    }

    /// `[m, k, n]` and the broadcast batch dimensions of [`batched_plan`]'s `lhs @ rhs`, where
    /// it takes them (the operands' dtypes and shapes), before any operand is laid out.
    pub(crate) fn batched_dims(lhs: &TtTensor, rhs: &TtTensor) -> Option<([usize; 3], Vec<usize>)> {
        let device = lhs.device;
        let (ls, rs) = (lhs.shape().to_vec(), rhs.shape().to_vec());
        let rank = ls.len().max(rs.len());
        if rank <= 2 || ls.len() < 2 || rs.len() < 2 || !crate::server::supports_dram(device) {
            return None;
        }
        // A BF16 `B` (a BF16 KV cache's keys or values) is read as it lies, the product over its
        // exact values with an F32 result: bit for bit the widened `B`'s.
        let wide_rhs = rhs.dtype() == DType::BF16
            && rhs.is_storable()
            && rhs.storage_format() == crate::storage::StorageFormat::F32;
        if !(lhs.is_stored_f32() && (rhs.is_stored_f32() || wide_rhs)) {
            return None;
        }
        let (m, k, n) = (ls[ls.len() - 2], ls[ls.len() - 1], rs[rs.len() - 1]);
        if rs[rs.len() - 2] != k {
            return None;
        }
        let lead = |s: &[usize]| -> Vec<usize> {
            let mut v = vec![1; rank - s.len()];
            v.extend_from_slice(&s[..s.len() - 2]);
            v
        };
        let (la, lb) = (lead(&ls), lead(&rs));
        let batch: Vec<usize> = la
            .iter()
            .zip(&lb)
            .map(|(&a, &b)| (a == b || a == 1 || b == 1).then_some(a.max(b)))
            .collect::<Option<_>>()?;
        Some(([m, k, n], batch))
    }

    /// The buffer a batched matmul reads `t` from, and `t`'s block for each
    /// index of `batch` (`Strided::matrix_blocks`). A view whose matrices are
    /// not blocks of its buffer is made plain first, once: grouped-query
    /// attention's `q`, heads laid along a projection's row and regrouped
    /// `[kv, groups, d]`, whose groups' rows lie along the buffer's columns.
    pub(crate) fn operand_blocks(
        t: &TtTensor,
        batch: &[usize],
    ) -> Option<(crate::BufferId, Vec<crate::Block>)> {
        let shape = t.shape().to_vec();
        let v = t.as_strided().or_else(|| {
            t.to_dram();
            t.as_strided()
        })?;
        // A half operand's blocks are read where they lie, as whole tiles of its buffer: no row
        // gather moves two-byte rows into padded blocks (`Session::matmul_dram_batched_with`).
        let whole = |v: &crate::views::Strided, blocks: &[crate::Block]| {
            !crate::tensor::is_half(t.dtype())
                || blocks
                    .iter()
                    .all(|b| half_block_fits(v, b, &shape[shape.len() - 2..]))
        };
        if let Some(blocks) = v.matrix_blocks(&shape, batch) {
            return whole(&v, &blocks).then_some((v.src.buffer.id, blocks));
        }
        if !t.is_view() {
            return None;
        }
        t.to_dram();
        let v = t.as_strided()?;
        let blocks = v.matrix_blocks(&shape, batch)?;
        whole(&v, &blocks).then_some((v.src.buffer.id, blocks))
    }

    /// Whether `block` of a `[r, c]` matrix (`dims`) starts on a tile of `v`'s buffer and ends on
    /// one or at the buffer's edge (`tt_kernels::tensor::block_fits`).
    fn half_block_fits(v: &crate::views::Strided, block: &crate::Block, dims: &[usize]) -> bool {
        let [rows, cols] = [v.src.buffer.rows, v.src.buffer.cols];
        let [er, ec] = if block.transposed {
            [dims[1], dims[0]]
        } else {
            [dims[0], dims[1]]
        };
        let [r0, c0] = block.at;
        let ends = |at: usize, extent: usize, edge: usize| {
            at + extent <= edge && ((at + extent) % 32 == 0 || at + extent == edge)
        };
        r0 % 32 == 0 && c0 % 32 == 0 && ends(r0, er, rows) && ends(c0, ec, cols)
    }

    /// `tensor` with dimensions `dim1` and `dim2` swapped, as a view of its
    /// device copy, if it is stored and has one (or is a view itself): nothing
    /// moves, at any rank. A swap that leaves it a plain matrix or its 2-D
    /// transpose is that, as before.
    pub(crate) fn swapped_strided(tensor: &TtTensor, dim1: usize, dim2: usize) -> Option<TtTensor> {
        if !tensor.is_storable() || dim1 == dim2 {
            return None;
        }
        let v = tensor.as_strided()?;
        let mut shape = tensor.shape().to_vec();
        shape.swap(dim1, dim2);
        Some(TtTensor::view(
            v.swapped(dim1, dim2),
            burn_backend::Shape::from(shape),
            tensor.dtype(),
            tensor.device,
        ))
    }

    /// A reshape of a device-resident tensor (or a view) that changes the
    /// matrix it is stored as: a view when strides still express it -- the
    /// heads split out of a projection -- else a native copy/repack into the
    /// new matrix. F32, BF16, F16, I32 and Bool: the copies move stored words
    /// and never look at them, so the int and Boolean reshapes are the float's
    /// (`int_reshape`, `bool_reshape`). Invalid shapes return `None`. A reshape
    /// that keeps a plain tensor's matrix is [`reshaped`]'s.
    pub(super) fn reshaped_strided(
        tensor: &TtTensor,
        shape: &burn_backend::Shape,
    ) -> Option<TtTensor> {
        if !matches!(
            tensor.dtype(),
            DType::F32 | DType::BF16 | DType::F16 | DType::I32 | DType::Bool(_)
        ) {
            return None;
        }
        let (from, to) = (tensor.shape().to_vec(), shape.to_vec());
        let keeps = crate::tensor::stored_dims(&from) == crate::tensor::stored_dims(&to);
        if keeps && !tensor.is_view() && !tensor.is_transposed() {
            return None;
        }
        let v = tensor.as_strided()?;
        if let Some(r) = v.reshaped(&from, &to) {
            return Some(TtTensor::view(
                r,
                shape.clone(),
                tensor.dtype(),
                tensor.device,
            ));
        }
        let dims = crate::tensor::stored_dims(&to)?;
        let split = v.row_split(&from, &to).filter(|_| {
            crate::views::split_row_on()
                && v.src.buffer.storage == crate::storage::StorageFormat::F32
        });
        let (id, dims) = if let Some(moves) = v.tile_moves(&from, &to) {
            crate::server::copy_blocks(tensor.device, v.src.buffer.id, moves, dims)
        } else if let Some(s) = split {
            crate::server::split_row(tensor.device, v.src.buffer.id, s)
        } else {
            let sources = (0..from.iter().product()).map(|f| v.at(&from, f)).collect();
            crate::server::repack(tensor.device, v.src.buffer.id, sources, dims)
        };
        Some(device_result_shaped(
            tensor.device,
            id,
            dims,
            shape.clone(),
            tensor.dtype(),
        ))
    }

    /// Swapping the two dimensions of a matrix already on the device is a view
    /// of the same buffer: the device matmul reads it transposed, and a host op
    /// downloads it transposed. Unsupported inputs fail with metadata.
    pub fn float_swap_dims(
        tensor: FloatTensor<TtBackend>,
        dim1: usize,
        dim2: usize,
    ) -> FloatTensor<TtBackend> {
        let tensor = if tensor.shape().num_dims() > 2 {
            bfp_compute_input(tensor)
        } else {
            tensor
        };
        // A tensor with no device copy is uploaded so the swap can be a view of it; a
        // view is swapped as it is, not materialised first.
        if tensor.as_strided().is_none()
            && tensor.is_storable()
            && crate::server::attachable(tensor.device)
            && crate::server::supports_dram(tensor.device)
        {
            tensor.to_dram();
        }
        if let Some(v) = swapped_strided(&tensor, dim1, dim2) {
            return v;
        }
        if let Some(v) = swapped_view(&tensor, dim1, dim2) {
            return v;
        }
        let device = tensor.device;
        {
            if tensor.computed_on_device() {
                fail("float_swap_dims", context(&tensor));
            }
            TtTensor::new(tensor.into_host().swap_dims(dim1, dim2), device)
        }
    }

    /// Reorder dimensions as existing strided views or host staging layouts.
    pub fn float_permute(tensor: TtTensor, axes: &[usize]) -> TtTensor {
        permute_with(tensor, axes, "float_permute", float_swap_dims)
    }

    /// The last two dimensions swapped; see [`float_swap_dims`].
    pub fn float_transpose(tensor: FloatTensor<TtBackend>) -> FloatTensor<TtBackend> {
        let n = tensor.shape().num_dims();
        if n < 2 {
            return tensor;
        }
        float_swap_dims(tensor, n - 2, n - 1)
    }

    /// A view of the same slots when the new shape is stored as the same
    /// matrix (`crate::tensor::stored_dims`: `[1, n]` and `[n]`, `[2, 3, 4]` and
    /// `[6, 4]`), so a reshape of a device tensor costs nothing and keeps it
    /// there; unsupported inputs fail, on the host copy.
    pub fn float_reshape(
        tensor: FloatTensor<TtBackend>,
        shape: burn_backend::Shape,
    ) -> FloatTensor<TtBackend> {
        // The same shape: the tensor itself, view or not (a view's reshape would otherwise copy
        // it out: `Llama`'s multi-head `q` folded to `[n, kv, groups t, d]` is its own shape).
        if tensor.shape() == shape {
            return tensor;
        }
        let tensor = if tensor.storage_format() != crate::storage::StorageFormat::F32
            && (tensor.is_transposed()
                || tensor.stored() != crate::tensor::stored_dims(&shape.to_vec()))
        {
            bfp_compute_input(tensor)
        } else {
            tensor
        };
        if let Some(t) = reshaped_strided(&tensor, &shape) {
            return t;
        }
        reshaped(tensor, shape)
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

    pub(super) fn check_reduce_dim(tensor: &TtTensor, dim: usize, op: &str) {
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
            tensor =
                device_reduce(&tensor, op, dim).unwrap_or_else(|| fail(name, context(&tensor)));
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
        let matrix =
            TtTensor::on_device(d, burn_backend::Shape::new([n * q, c]), DType::F32, device);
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

    /// Whole tile rows, all columns, of a matrix on the device: a view of the
    /// same slots, nothing copied -- how a batch is taken from a dataset
    /// uploaded once. Unsupported inputs fail with metadata.
    /// Reverse selected logical axes through native bit-preserving copies.
    pub fn float_flip(tensor: TtTensor, axes: &[usize]) -> TtTensor {
        flip_native(tensor, axes, "float_flip")
    }

    pub fn float_slice_assign(
        tensor: TtTensor,
        slices: &[burn_backend::Slice],
        value: TtTensor,
    ) -> TtTensor {
        slice_assign_native(tensor, slices, value)
    }

    /// One device job (`region`): a row gather off the last dimension, else one element
    /// repack. Block floating point pieces are decoded first and the result re-encoded, as
    /// the generated wrappers do for a single operand.
    pub fn float_cat(tensors: Vec<TtTensor>, dim: usize) -> TtTensor {
        if tensors
            .iter()
            .any(|t| t.storage_format() != crate::storage::StorageFormat::F32)
        {
            let storage = bfp_result_storage("float_cat", &tensors.iter().collect::<Vec<_>>());
            let tensors = tensors.into_iter().map(bfp_compute_input).collect();
            return bfp_compute_result(float_cat(tensors, dim), storage);
        }
        let (device, dtype) = (tensors[0].device, tensors[0].dtype());
        region::cat(tensors, dim, |shape| {
            float_empty(shape, &device, dtype.into())
        })
    }

    /// `times` copies along `dim`, as one `cat` (`region`).
    pub fn float_repeat_dim(tensor: TtTensor, dim: usize, times: usize) -> TtTensor {
        let (device, dtype) = (tensor.device, tensor.dtype());
        region::repeat_dim(tensor, dim, times, |shape| {
            float_empty(shape, &device, dtype.into())
        })
    }

    /// Sliding logical windows: preserve payloads and append the window axis.
    pub fn float_unfold(tensor: TtTensor, dim: usize, size: usize, step: usize) -> TtTensor {
        unfold_native(tensor, dim, size, step)
    }

    /// Burn's default bilinear `grid_sample_2d`, composed of this backend's primitives.
    ///
    /// Overridden only so that a half-precision operand takes the generated wrapper's path: widen to F32,
    /// compose, round once. The default composition in the half type rounds the sampling coordinates and
    /// every weight to it, and BF16's 8 significant bits put the result more than one step from the
    /// correctly rounded one (`should_pad_reflection_grid_sample_2d`: 1.3047 where the BF16 grid gives 1.3003).
    pub fn float_grid_sample_2d(
        tensor: FloatTensor<TtBackend>,
        grid: FloatTensor<TtBackend>,
        options: burn_backend::ops::GridSampleOptions,
    ) -> FloatTensor<TtBackend> {
        burn_backend::ops::grid_sample::float_grid_sample_2d_ref::<TtBackend>(tensor, grid, options)
    }

    pub fn float_slice(
        tensor: FloatTensor<TtBackend>,
        slices: &[burn_backend::Slice],
    ) -> FloatTensor<TtBackend> {
        let device = tensor.device;
        if let Some(view) = row_view(&tensor, slices) {
            return view;
        }
        if let Some(t) = sliced_native(&tensor, slices) {
            return t;
        }
        {
            if tensor.computed_on_device() {
                fail("float_slice", context(&tensor));
            }
            TtTensor::new(tensor.into_host().slice(slices), device)
        }
    }

    pub(crate) fn row_view(tensor: &TtTensor, slices: &[burn_backend::Slice]) -> Option<TtTensor> {
        if !tensor.is_storable_matrix() || slices.is_empty() || slices.len() > 2 {
            return None;
        }
        if !crate::server::supports_dram(tensor.device) {
            return None;
        }
        let d = Some(tensor.to_dram()).filter(|d| !d.transposed)?;
        let [rows, cols] = [d.buffer.rows, d.buffer.cols];
        let r = &slices[0];
        let end = r.end.unwrap_or(rows as isize);
        if r.step != 1 || r.start < 0 || end < r.start || end as usize > rows {
            return None;
        }
        if let Some(c) = slices.get(1) {
            let cend = c.end.unwrap_or(cols as isize);
            if c.step != 1 || c.start != 0 || cend != cols as isize {
                return None;
            }
        }
        let (first, n) = (r.start as usize, (end - r.start) as usize);
        if first % 32 != 0 || (end as usize % 32 != 0 && end as usize != rows) || n == 0 {
            return None;
        }
        if !crate::server::supports_dram(tensor.device) {
            return None;
        }
        let (id, dims) = crate::server::slice_rows(tensor.device, d.buffer.id, first, n);
        Some(device_view(
            tensor.device,
            id,
            dims,
            Some(d),
            tensor.dtype(),
        ))
    }

    // S2 (10.2c): exact native bit operations, at any supported size.
    unary_sfpu!(
        float_neg,
        kind_sfpu::NEG,
        "`-x`, the sign bit flipped (NaNs too), on the device where the data is, unsupported inputs fail."
    );
    unary_sfpu!(
        float_abs,
        kind_sfpu::ABS,
        "`|x|`, the sign bit cleared (NaNs too), on the device where the data is, unsupported inputs fail."
    );
    unary_sfpu!(
        float_pow2_floor,
        kind_sfpu::POW2_FLOOR,
        "`2^floor(log2 |x|)`, the exponent field alone, exact; `+0` for a zero or a denormal. The scale `MatmulMode::Accurate` slices by."
    );
    unary_sfpu!(
        float_pow2_floor_inv,
        kind_sfpu::POW2_FLOOR_INV,
        "`2^-floor(log2 |x|)`, exact, so `|x|` times it is in `[1, 2)`; `2^127` for a zero or a denormal, `2^-126` from `|x| >= 2^127`."
    );
    unary_sfpu!(
        float_sign,
        kind_sfpu::SIGN,
        "Flex's `sign` (a NaN itself, `+0` for a zero) on the device where the data is."
    );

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

    /// On the device where the data is, as `f32::clamp`; bounds `f32::clamp`
    /// rejects (a NaN or crossed bounds) fail explicitly.
    pub fn float_clamp(
        tensor: FloatTensor<TtBackend>,
        min: Scalar,
        max: Scalar,
    ) -> FloatTensor<TtBackend> {
        let (lo, hi) = (scalar_f32(min), scalar_f32(max));
        if !(lo.is_nan() || hi.is_nan() || lo > hi) {
            if let Some(t) = device_op(op2(kind_sfpu::CLAMP, lo, hi), &tensor, None, None) {
                return t;
            }
        }
        fail("float_clamp", format_args!("tensor=({})", context(&tensor)))
    }

    pub fn float_clamp_min(tensor: FloatTensor<TtBackend>, min: Scalar) -> FloatTensor<TtBackend> {
        let s = scalar_f32(min);
        if let Some(t) = device_eltwise(kind_sfpu::CLAMP_MIN, s, &tensor, None) {
            return t;
        }
        fail(
            "float_clamp_min",
            format_args!("tensor=({})", context(&tensor)),
        )
    }

    pub fn float_clamp_max(tensor: FloatTensor<TtBackend>, max: Scalar) -> FloatTensor<TtBackend> {
        let s = scalar_f32(max);
        if let Some(t) = device_eltwise(kind_sfpu::CLAMP_MAX, s, &tensor, None) {
            return t;
        }
        fail(
            "float_clamp_max",
            format_args!("tensor=({})", context(&tensor)),
        )
    }

    macro_rules! compare {
        ($name:ident, $kind:expr) => {
            /// An IEEE comparison on the device where the data is (a row or
            /// column broadcast on the right), its `Bool` resident; unsupported inputs fail.
            pub fn $name(
                lhs: FloatTensor<TtBackend>,
                rhs: FloatTensor<TtBackend>,
                out_dtype: burn_backend::BoolDType,
            ) -> BoolTensor<TtBackend> {
                if let Some(t) = device_eltwise($kind, 0.0, &lhs, Some(&rhs)) {
                    return retyped(t, out_dtype.into());
                }
                fail(
                    stringify!($name),
                    format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
                )
            }
        };
    }
    compare!(float_equal, kind_sfpu::EQ);
    compare!(float_not_equal, kind_sfpu::NE);
    compare!(float_greater, kind_sfpu::GT);
    compare!(float_greater_equal, kind_sfpu::GE);
    compare!(float_lower, kind_sfpu::LT);
    compare!(float_lower_equal, kind_sfpu::LE);

    macro_rules! compare_elem {
        ($name:ident, $kind:expr) => {
            /// Against a scalar converted as Flex converts it (`f64`, then
            /// `f32`), on the device where the data is; unsupported inputs fail.
            pub fn $name(
                lhs: FloatTensor<TtBackend>,
                rhs: Scalar,
                out_dtype: burn_backend::BoolDType,
            ) -> BoolTensor<TtBackend> {
                use num_traits::ToPrimitive;
                let s = rhs.to_f64().expect("a float scalar") as f32;
                if let Some(t) = device_eltwise($kind, s, &lhs, None) {
                    return retyped(t, out_dtype.into());
                }
                fail(stringify!($name), format_args!("lhs=({})", context(&lhs)))
            }
        };
    }
    compare_elem!(float_equal_elem, kind_sfpu::EQ_S);
    compare_elem!(float_not_equal_elem, kind_sfpu::NE_S);
    compare_elem!(float_greater_elem, kind_sfpu::GT_S);
    compare_elem!(float_greater_equal_elem, kind_sfpu::GE_S);
    compare_elem!(float_lower_elem, kind_sfpu::LT_S);
    compare_elem!(float_lower_equal_elem, kind_sfpu::LE_S);

    macro_rules! predicate {
        ($name:ident, $kind:expr) => {
            /// On the device where the data is, its `Bool` resident; unsupported inputs fail.
            pub fn $name(
                tensor: FloatTensor<TtBackend>,
                out_dtype: burn_backend::BoolDType,
            ) -> BoolTensor<TtBackend> {
                if let Some(t) = device_eltwise($kind, 0.0, &tensor, None) {
                    return retyped(t, out_dtype.into());
                }
                fail(
                    stringify!($name),
                    format_args!("tensor=({})", context(&tensor)),
                )
            }
        };
    }
    predicate!(float_is_nan, kind_sfpu::IS_NAN);
    predicate!(float_is_inf, kind_sfpu::IS_INF);

    /// Select raw datums on B with checked resident indices along any logical axis.
    pub fn float_gather(
        dim: usize,
        tensor: FloatTensor<TtBackend>,
        indices: IntTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        gather_native(dim, tensor, indices)
    }

    /// Pooling uses the same bit-preserving resident selection.
    pub(crate) fn float_gather_bits(dim: usize, tensor: TtTensor, indices: TtTensor) -> TtTensor {
        gather_native(dim, tensor, indices)
    }

    /// Fold duplicate indices in logical axis order; additions stay on Tensix.
    pub fn float_scatter_add(
        dim: usize,
        tensor: FloatTensor<TtBackend>,
        indices: IntTensor<TtBackend>,
        value: FloatTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        scatter_add_native(dim, tensor, indices, value)
    }

    /// Select slices with resident indices along any logical axis.
    pub fn float_select(
        tensor: FloatTensor<TtBackend>,
        dim: usize,
        indices: IntTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        select_native(tensor, dim, indices)
    }

    /// Add selected slices in index order without downloading indices.
    pub fn float_select_add(
        tensor: FloatTensor<TtBackend>,
        dim: usize,
        indices: IntTensor<TtBackend>,
        value: FloatTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        select_add_native(tensor, dim, indices, value)
    }

    /// `mask ? value : x` on the device where the data is (the mask may be a
    /// row or column of `x`'s matrix), every bit of `x` kept; unsupported inputs fail.
    pub fn float_mask_fill(
        tensor: FloatTensor<TtBackend>,
        mask: BoolTensor<TtBackend>,
        value: Scalar,
    ) -> FloatTensor<TtBackend> {
        if let Some(t) = device_eltwise(
            kind_sfpu::MASK_FILL,
            scalar_f32(value),
            &tensor,
            Some(&mask),
        ) {
            return t;
        }
        fail(
            "float_mask_fill",
            format_args!("tensor=({}), mask=({})", context(&tensor), context(&mask)),
        )
    }

    /// `mask ? value : tensor * scale` in one SFPU pass (`kind_sfpu::SCALE_MASK_FILL`), bit for
    /// bit `float_mask_fill(float_mul_scalar(tensor, scale), mask, value)`: an attention's scaled,
    /// masked scores. That composition where the pass does not apply.
    pub fn float_scale_mask_fill(
        tensor: FloatTensor<TtBackend>,
        scale: Scalar,
        mask: BoolTensor<TtBackend>,
        value: Scalar,
    ) -> FloatTensor<TtBackend> {
        let op = op2(
            kind_sfpu::SCALE_MASK_FILL,
            scalar_f32(scale),
            scalar_f32(value),
        );
        if let Some(t) = device_op(op, &tensor, Some(&mask), None) {
            return t;
        }
        float_mask_fill(float_mul_scalar(tensor, scale), mask, value)
    }

    /// `mask ? value : x`, all three one shape, on the device where the data is;
    /// unsupported inputs fail.
    pub fn float_mask_where(
        tensor: FloatTensor<TtBackend>,
        mask: BoolTensor<TtBackend>,
        value: FloatTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        let op = op2(kind_sfpu::MASK_WHERE, 0.0, 0.0);
        if mask.shape() == tensor.shape() {
            if let Some(t) = device_op(op, &tensor, Some(&mask), Some(&value)) {
                return t;
            }
        }
        // An operand that needs broadcasting -- a `[1, t, t]` score against a
        // `[batch, t, t]` mask, a row of values -- is expanded by device copies
        // to the common shape, as the integer and Boolean variants do; what the
        // device cannot take fails there, naming the operation and operands.
        mask_where_native(
            "float_mask_where",
            kind_sfpu::MASK_WHERE,
            tensor,
            mask,
            value,
        )
    }

    // S4 (10.2d): approximations within their derived bounds.
    unary_sfpu!(
        float_sqrt,
        kind_sfpu::SQRT,
        "`sqrt x` on the device where the data is, within one ulp of the correctly rounded root, unsupported inputs fail."
    );
    unary_sfpu!(
        float_log1p,
        kind_sfpu::LOG1P,
        "`ln(1 + x)` on the device where the data is, within `ops::LOG1P_BOUND`, unsupported inputs fail."
    );
    // S4 (10.2e).
    unary_sfpu!(
        float_tanh,
        kind_sfpu::TANH,
        "`tanh x` on the device where the data is, within `ops::TANH_BOUND`, unsupported inputs fail."
    );
    unary_sfpu!(
        float_erf,
        kind_sfpu::ERF,
        "`erf x` on the device where the data is, within `ops::ERF_BOUND`, unsupported inputs fail."
    );
    unary_sfpu!(
        float_sinh,
        kind_sfpu::SINH,
        "`sinh x` on the device where the data is, within `ops::SINH_BOUND`, unsupported inputs fail."
    );
    unary_sfpu!(
        float_cosh,
        kind_sfpu::COSH,
        "`cosh x` on the device where the data is, within `ops::COSH_BOUND`, unsupported inputs fail."
    );
    unary_sfpu!(
        float_asinh,
        kind_sfpu::ASINH,
        "`asinh x` on the device where the data is, within `ops::ASINH_BOUND`, unsupported inputs fail."
    );
    unary_sfpu!(
        float_acosh,
        kind_sfpu::ACOSH,
        "`acosh x` on the device where the data is, within `ops::ACOSH_BOUND`, unsupported inputs fail."
    );
    unary_sfpu!(
        float_atanh,
        kind_sfpu::ATANH,
        "`atanh x` on the device where the data is, within `ops::ATANH_BOUND`, unsupported inputs fail."
    );
    unary_sfpu!(
        float_sin,
        kind_sfpu::SIN,
        "`sin x` on the device where the data is, within `ops::SIN_BOUND` for every finite `x`, unsupported inputs fail."
    );
    unary_sfpu!(
        float_cos,
        kind_sfpu::COS,
        "`cos x` on the device where the data is, within `ops::COS_BOUND` for every finite `x`, unsupported inputs fail."
    );
    unary_sfpu!(
        float_tan,
        kind_sfpu::TAN,
        "`tan x` on the device where the data is, within `ops::TAN_BOUND` for every finite `x`, unsupported inputs fail."
    );
    unary_sfpu!(
        float_atan,
        kind_sfpu::ATAN,
        "`atan x` on the device where the data is, within `ops::ATAN_BOUND`, unsupported inputs fail."
    );
    unary_sfpu!(
        float_asin,
        kind_sfpu::ASIN,
        "`asin x` on the device where the data is, within `ops::ASIN_BOUND`, unsupported inputs fail."
    );
    unary_sfpu!(
        float_acos,
        kind_sfpu::ACOS,
        "`acos x` on the device where the data is, within `ops::ACOS_BOUND`, unsupported inputs fail."
    );

    /// `x^y`, `y` a tensor of `x`'s shape, on the device where the data is
    /// (within `ops::pow_bound`); unsupported inputs fail.
    pub fn float_powf(
        lhs: FloatTensor<TtBackend>,
        rhs: FloatTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        if let Some(t) = device_pow(&lhs, PowY::Tensor(&rhs)) {
            return t;
        }
        if let Some((l, r)) = broadcast_pair("float_powf", &lhs, &rhs) {
            if let Some(t) = device_pow(&l, PowY::Tensor(&r)) {
                return t;
            }
        }
        fail(
            "float_powf",
            format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
        )
    }

    /// `x^y`, `y` an integer tensor, as Flex's `powf(x, y as f32)`.
    pub fn float_powi(
        lhs: FloatTensor<TtBackend>,
        rhs: IntTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        if let Some(t) = device_pow(&lhs, PowY::Int(&rhs)) {
            return t;
        }
        if let Some((l, r)) = broadcast_pair("float_powi", &lhs, &rhs) {
            if let Some(t) = device_pow(&l, PowY::Int(&r)) {
                return t;
            }
        }
        fail(
            "float_powi",
            format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
        )
    }

    /// `x^v` for a non-integer `v`, as Flex's `float_powf_scalar_impl`.
    pub fn float_powf_scalar_impl(
        tensor: FloatTensor<TtBackend>,
        value: Scalar,
    ) -> FloatTensor<TtBackend> {
        use num_traits::ToPrimitive;
        let v = value.to_f64().expect("a float scalar") as f32;
        if let Some(t) = device_pow(&tensor, PowY::Scalar(v)) {
            return t;
        }
        fail(
            "float_powf_scalar_impl",
            format_args!("tensor=({})", context(&tensor)),
        )
    }

    /// Flex's dispatch, on the device's ops: `0` ones, `1` the tensor, `2` a
    /// product, `-1` and `-2` reciprocals, anything else `powf`.
    pub fn float_powi_scalar(lhs: FloatTensor<TtBackend>, rhs: Scalar) -> FloatTensor<TtBackend> {
        use num_traits::ToPrimitive;
        match rhs.to_i64().expect("an integer exponent") {
            0 => {
                if let Some(t) = device_eltwise(kind_sfpu::FILL, 1.0, &lhs, None) {
                    return t;
                }
                fail("float_powi_scalar", format_args!("lhs=({})", context(&lhs)))
            }
            1 => lhs,
            2 => float_mul(lhs.clone(), lhs),
            -1 => float_recip(lhs),
            -2 => float_recip(float_mul(lhs.clone(), lhs)),
            _ => float_powf_scalar_impl(lhs, rhs),
        }
    }

    /// Flex's: an integer exponent is `powi_scalar`'s.
    pub fn float_powf_scalar(
        tensor: FloatTensor<TtBackend>,
        value: Scalar,
    ) -> FloatTensor<TtBackend> {
        match value.try_as_integer() {
            Some(exp) => float_powi_scalar(tensor, exp),
            None => float_powf_scalar_impl(tensor, value),
        }
    }

    /// A cast to the tensor's own dtype is the tensor -- Burn's compositions
    /// cast to `F32` what already is (`hard_sigmoid`, forward and backward),
    /// and a host round trip for nothing would undo residency. Other casts are
    /// unsupported (S6).
    pub fn float_round(tensor: TtTensor) -> TtTensor {
        device_eltwise(kind_sfpu::ROUND, 0.0, &tensor, None)
            .unwrap_or_else(|| fail("float_round", context(&tensor)))
    }
    pub fn float_floor(tensor: TtTensor) -> TtTensor {
        device_eltwise(kind_sfpu::FLOOR, 0.0, &tensor, None)
            .unwrap_or_else(|| fail("float_floor", context(&tensor)))
    }
    pub fn float_ceil(tensor: TtTensor) -> TtTensor {
        device_eltwise(kind_sfpu::CEIL, 0.0, &tensor, None)
            .unwrap_or_else(|| fail("float_ceil", context(&tensor)))
    }
    pub fn float_trunc(tensor: TtTensor) -> TtTensor {
        device_eltwise(kind_sfpu::TRUNC, 0.0, &tensor, None)
            .unwrap_or_else(|| fail("float_trunc", context(&tensor)))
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

    /// `((lhs % rhs) + rhs) % rhs` element-wise, Flex's formula, on the device
    /// where the data is; operands that do not fit the device's element-wise
    /// path fail, naming the operation and both operands.
    pub fn float_remainder(
        lhs: FloatTensor<TtBackend>,
        rhs: FloatTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        let (sl, sr) = (lhs.shape().to_vec(), rhs.shape().to_vec());
        let (lhs, rhs) = if sl == sr {
            (lhs, rhs)
        } else {
            let Some(common) = broadcast_shape(&sl, &sr) else {
                fail(
                    "float_remainder",
                    format_args!(
                        "lhs=({}), rhs=({}): the shapes do not broadcast",
                        context(&lhs),
                        context(&rhs)
                    ),
                )
            };
            let shape = burn_backend::Shape::from(common);
            (
                expanded(&lhs, shape.clone(), "float_remainder"),
                expanded(&rhs, shape, "float_remainder"),
            )
        };
        device_eltwise(kind_sfpu::REM, 0.0, &lhs, Some(&rhs)).unwrap_or_else(|| {
            fail(
                "float_remainder",
                format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
            )
        })
    }

    /// `((lhs % s) + s) % s` with the scalar converted as Flex converts it
    /// (`to_f64() as f32`, `burn-flex` `ops/binary.rs`), on the device where
    /// the data is.
    pub fn float_remainder_scalar(
        lhs: FloatTensor<TtBackend>,
        rhs: Scalar,
    ) -> FloatTensor<TtBackend> {
        let s = rhs.to_f64().expect("a float scalar") as f32;
        device_eltwise(kind_sfpu::REM_S, s, &lhs, None).unwrap_or_else(|| {
            fail(
                "float_remainder_scalar",
                format_args!("lhs=({}), rhs={rhs:?}", context(&lhs)),
            )
        })
    }
}

mod accurate_matmul;
pub(crate) mod block_cache;
pub(crate) mod chosen;
mod conv;
mod ctc;
mod deform_conv;
mod exact_matmul;
pub use accurate_matmul::set_slicing as set_accurate_matmul_slicing;

/// Whether a row's argmax runs as one native op (`Session::argmax_row`); on unless turned off.
static ARGMAX_ROW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Turn off (or back on) a row's argmax as one native op, process-wide: off, it is the
/// composition of predicates, masks and reductions. For gates' comparisons. Dev-facing.
#[doc(hidden)]
pub fn set_argmax_row(on: bool) {
    ARGMAX_ROW.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// The indices of each row's `k` largest elements of `x` (`[rows, n]`, F32), **ascending**, as
/// `[rows, k]` I32, chosen on the card as one op (`Session::top_k_ids`): argmax's order (any NaN
/// above every number, `-0` and `+0` equal, of equal values the first), so they are a stable
/// descending sort's first `k`, sorted. A mixture-of-experts router's choice, which the routed
/// products read where it is (`docs/guide/mixture-of-experts.md`), and sampling's top-k over a vocabulary
/// (partials over units, then levels, then a choice). `None` on another backend or for `k` past
/// `tt_kernels::sfpu::topk::MAX_K`: the caller composes it (a descending sort's first `k`, sorted).
///
/// Burn's own `topk` gives values in descending order (`float_topk`), and `topk_with_indices` is a
/// sort's composition in Burn's tensor API, not a backend method; neither is this contract.
pub fn top_k_ids<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 2>,
    k: usize,
) -> Option<burn_tensor::Tensor<B, 2, burn_tensor::Int>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let [rows, n] = x.dims();
    let fits = (1..=tt_kernels::sfpu::topk::MAX_K).contains(&k) && k <= n;
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() && x.dtype() == DType::F32 && fits {
        let x: Tensor<crate::Tt, 2> = cast(x.clone())?;
        let TensorPrimitive::Float(fx) = x.into_primitive() else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:top_k_ids",
            vec![fx],
            &[(burn_backend::Shape::new([rows, k]), DType::I32)],
            std::sync::Arc::new(move |desc, h| {
                let ([x], [out]) = desc.as_fixed::<1, 1>();
                let x = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(x),
                ));
                let ids = top_k_ids(&x, k).expect("a top-k the stream took");
                h.register_int_tensor::<crate::TtBackend>(&out.id, ids.into_primitive());
            }),
        );
        return cast(Tensor::<crate::Tt, 2, Int>::from_primitive(
            out.into_iter().next()?,
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() || x.dtype() != DType::F32 {
        return None;
    }
    let x: Tensor<crate::TtBackend, 2> = cast(x.clone())?;
    let TensorPrimitive::Float(t) = x.into_primitive() else {
        return None;
    };
    if !fits || !t.is_stored_f32() || !crate::server::supports_dram(t.device) {
        return None;
    }
    let device = t.device;
    let _op = crate::report::enter("topk/ids", true);
    let d = plain_dram(&t);
    let (id, dims) = crate::server::top_k_ids(device, d.buffer.id, rows, k);
    crate::report::made(true);
    let ids = device_result_shaped(
        device,
        id,
        dims,
        burn_backend::Shape::new([rows, k]),
        DType::I32,
    );
    cast(Tensor::<crate::TtBackend, 2, Int>::from_primitive(ids))
}

/// The columns each row of `scores` (`[rows, cols]`, F32, each at least 0) leaves out when it keeps
/// its `k` best among its first `limits[r]` (`[rows, 1]`), of equals the earliest: `true` where a
/// column before the limit is left out (`Session::leave_out`, `tt_kernels::sfpu::choose`). Qwen4's
/// key groups (`tt_models::qwen4::qsa`), bit for bit the choice by a sort's `k`-th value, its
/// comparisons and a running count. `None` on another backend, for rows that are not whole tiles or
/// are wider than the op takes, or for `k` past 2,047: the caller composes it.
pub fn leave_out<B: burn_backend::Backend>(
    scores: &burn_tensor::Tensor<B, 2>,
    limits: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    k: usize,
) -> Option<burn_tensor::Tensor<B, 2, burn_tensor::Bool>> {
    use burn_tensor::{Bool, Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let [rows, cols] = scores.dims();
    let fits = cols % 32 == 0
        && cols > 0
        && tt_kernels::sfpu::choose::tiles(cols) <= tt_kernels::sfpu::choose::MAX_TILES
        && (1..2048).contains(&k)
        && limits.dims() == [rows, 1]
        && scores.dtype() == DType::F32
        && limits.dtype() == DType::I32;
    if !fits {
        return None;
    }
    let dtype = DType::Bool(burn_backend::BoolStore::Native);
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let x: Tensor<crate::Tt, 2> = cast(scores.clone())?;
        let l: Tensor<crate::Tt, 2, Int> = cast(limits.clone())?;
        let TensorPrimitive::Float(fx) = x.into_primitive() else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:leave_out",
            vec![fx, l.into_primitive()],
            &[(burn_backend::Shape::new([rows, cols]), dtype)],
            std::sync::Arc::new(move |desc, h| {
                let ([x, l], [out]) = desc.as_fixed::<2, 1>();
                let x = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(x),
                ));
                let l = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(l),
                );
                let y = leave_out(&x, &l, k).expect("a choice the stream took");
                h.register_bool_tensor::<crate::TtBackend>(&out.id, y.into_primitive());
            }),
        );
        return cast(Tensor::<crate::Tt, 2, Bool>::from_primitive(
            out.into_iter().next()?,
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let x: Tensor<crate::TtBackend, 2> = cast(scores.clone())?;
    let l: Tensor<crate::TtBackend, 2, Int> = cast(limits.clone())?;
    let TensorPrimitive::Float(tx) = x.into_primitive() else {
        return None;
    };
    let tl = l.into_primitive();
    if !tx.is_stored_f32() || tx.device != tl.device || !crate::server::supports_dram(tx.device) {
        return None;
    }
    let device = tx.device;
    let _op = crate::report::enter("leave_out", true);
    let (dx, dl) = (plain_dram(&tx), plain_dram(&tl));
    let (id, dims) = crate::server::leave_out(device, dx.buffer.id, dl.buffer.id, [rows, cols], k);
    drop((dx, dl));
    crate::report::made(true);
    let shape = burn_backend::Shape::new([rows, cols]);
    let out = device_result_shaped(device, id, dims, shape, dtype);
    cast(Tensor::<crate::TtBackend, 2, Bool>::from_primitive(out))
}

/// A router's choice and its weights as one op, `(ids, weights)`: the ascending indices of each
/// row's `k` largest elements of `select` ([`top_k_ids`]), and `source`'s elements at them divided
/// by their sum plus `eps` (if given) and times `scale` (if given) -- bit for bit [`top_k_ids`] then
/// Burn's `source.gather(1, ids)`, `sum_dim(1)`, `add_scalar(eps)`, the division and
/// `mul_scalar(scale)` on `Tt` (`fusion::chain::PICK_NORMALIZE`), on one unit, the pick reading the
/// top-k's indices and `source` from its L1 (`Session::top_k_pick_normalize`,
/// `docs/guide/mixture-of-experts.md`). `select` a sigmoid router's scores
/// plus its selection bias, `source` its scores; or both a softmax router's probabilities. `None`
/// on another backend or where the one op does not take the shape (more than four rows, wider
/// than the top-k or the pick takes, not F32), for the caller to compose; on `Tt` the stream's
/// op composes them itself where the card refuses (not stored F32, the matrix mode).
pub fn top_k_pick_normalize<B: burn_backend::Backend>(
    select: &burn_tensor::Tensor<B, 2>,
    source: &burn_tensor::Tensor<B, 2>,
    k: usize,
    eps: Option<f64>,
    scale: Option<f64>,
) -> Option<(
    burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    burn_tensor::Tensor<B, 2>,
)> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let [rows, n] = select.dims();
    if !route_joined()
        || source.dims() != [rows, n]
        || select.dtype() != DType::F32
        || source.dtype() != DType::F32
        || !tt_kernels::tensor::top_k_pick_normalize_fits(rows, n, k)
    {
        return None;
    }
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let float = |t: &Tensor<B, 2>| -> Option<_> {
            let t: Tensor<crate::Tt, 2> = cast(t.clone())?;
            match t.into_primitive() {
                TensorPrimitive::Float(f) => Some(f),
                _ => None,
            }
        };
        let (fs, fx) = (float(select)?, float(source)?);
        let out = crate::fusion::custom::register(
            "burn-tt:top_k_pick_normalize",
            vec![fs, fx],
            &[
                (burn_backend::Shape::new([rows, k]), DType::I32),
                (burn_backend::Shape::new([rows, k]), DType::F32),
            ],
            std::sync::Arc::new(move |desc, h| {
                let ([s, x], [ids_out, w_out]) = desc.as_fixed::<2, 2>();
                let s = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(s),
                ));
                let x = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(x),
                ));
                let (ids, w) = top_k_pick_normalize(&s, &x, k, eps, scale).unwrap_or_else(|| {
                    // The composition, as the stream would run it.
                    let ids = top_k_ids(&s, k).expect("a top-k the stream took");
                    let picked = x.gather(1, ids.clone());
                    let mut sum = picked.clone().sum_dim(1);
                    if let Some(e) = eps {
                        sum = sum.add_scalar(e);
                    }
                    let mut w = picked / sum;
                    if let Some(c) = scale {
                        w = w.mul_scalar(c);
                    }
                    (ids, w)
                });
                h.register_int_tensor::<crate::TtBackend>(&ids_out.id, ids.into_primitive());
                let TensorPrimitive::Float(w) = w.into_primitive() else {
                    unreachable!("a float tensor");
                };
                h.register_float_tensor::<crate::TtBackend>(&w_out.id, w);
            }),
        );
        let mut out = out.into_iter();
        let ids = Tensor::<crate::Tt, 2, Int>::from_primitive(out.next()?);
        let w = Tensor::<crate::Tt, 2>::from_primitive(TensorPrimitive::Float(out.next()?));
        return Some((cast(ids)?, cast(w)?));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let prim = |t: &Tensor<B, 2>| -> Option<TtTensor> {
        let t: Tensor<crate::TtBackend, 2> = cast(t.clone())?;
        match t.into_primitive() {
            TensorPrimitive::Float(f) => Some(f),
            _ => None,
        }
    };
    let (ts, tx) = (prim(select)?, prim(source)?);
    if !ts.is_stored_f32()
        || !tx.is_stored_f32()
        || ts.device != tx.device
        || !crate::server::supports_dram(ts.device)
        || !matches!(
            crate::server::elementwise_mode(ts.device),
            crate::ElementwiseMode::Sfpu
        )
    {
        return None;
    }
    let device = ts.device;
    let _op = crate::report::enter("topk/pick_normalize", true);
    let (ds, dx) = (plain_dram(&ts), plain_dram(&tx));
    // Converted as `float_add_scalar` and `float_mul_scalar` convert them.
    let [(ids, idims), (w, wdims)] = crate::server::top_k_pick_normalize(
        device,
        ds.buffer.id,
        dx.buffer.id,
        k,
        eps.map(|v| v as f32),
        scale.map(|v| v as f32),
    );
    drop((ds, dx));
    crate::report::made(true);
    let shape = burn_backend::Shape::new([rows, k]);
    let ids = device_result_shaped(device, ids, idims, shape.clone(), DType::I32);
    let w = device_result_shaped(device, w, wdims, shape, DType::F32);
    Some((
        cast(Tensor::<crate::TtBackend, 2, Int>::from_primitive(ids))?,
        cast(Tensor::<crate::TtBackend, 2>::from_primitive(
            TensorPrimitive::Float(w),
        ))?,
    ))
}

/// `x` (`[1, n]`, F32) laid out `[ceil(n / cols), cols]` row-major (`cols` a multiple of 32), the
/// positions past `n` `fill`, on the card as one op (`Session::fold_row`): a wide row's tiles, which
/// hold one row of 32 each, folded into tiles that hold 32, with host work a few entries a row
/// where a reshape (a repack) builds one an element and a `cat`'s padding more. A sampled token's
/// logits laid out for its cut-offs (`tt_models::generate::choose`: a 200,058-token row is 6,252
/// tiles, folded 224). Bit for bit `cat([x, fill...]).reshape(..)`. `None` on another backend or
/// for a row it does not take (not a stored F32 row), for the caller to compose.
pub fn fold_row<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 2>,
    cols: usize,
    fill: f32,
) -> Option<burn_tensor::Tensor<B, 2>> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let [one, n] = x.dims();
    if one != 1 || n == 0 || cols == 0 || cols % 32 != 0 || x.dtype() != DType::F32 {
        return None;
    }
    let rows = n.div_ceil(cols);
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let x: Tensor<crate::Tt, 2> = cast(x.clone())?;
        let TensorPrimitive::Float(fx) = x.into_primitive() else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:fold_row",
            vec![fx],
            &[(burn_backend::Shape::new([rows, cols]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([x], [out]) = desc.as_fixed::<1, 1>();
                let x = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(x),
                ));
                let folded = fold_row(&x, cols, fill).expect("a fold the stream took");
                h.register_float_tensor::<crate::TtBackend>(
                    &out.id,
                    folded.into_primitive().tensor(),
                );
            }),
        );
        return cast(Tensor::<crate::Tt, 2>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let x: Tensor<crate::TtBackend, 2> = cast(x.clone())?;
    let TensorPrimitive::Float(t) = x.into_primitive() else {
        return None;
    };
    if !t.is_stored_f32() || !crate::server::supports_dram(t.device) {
        return None;
    }
    let d = plain_dram(&t);
    if [d.buffer.rows, d.buffer.cols] != [1, n] {
        return None;
    }
    let device = t.device;
    let _op = crate::report::enter("fold_row", true);
    let (id, dims) = crate::server::fold_row(device, d.buffer.id, [rows, cols], fill.to_bits());
    crate::report::made(true);
    let out = device_result_shaped(
        device,
        id,
        dims,
        burn_backend::Shape::new([rows, cols]),
        DType::F32,
    );
    cast(Tensor::<crate::TtBackend, 2>::from_primitive(
        TensorPrimitive::Float(out),
    ))
}

/// The most rows one [`matmul_routed`] takes at once with `b` as its weight:
/// `tt_kernels::tensor::ROUTED_ROWS_MAX` (one tile row), or on two cards 16
/// (`tt_kernels::tensor::DENSE_ROWS_MAX`: `down`'s halves of the rows cross in their dense form).
pub fn routed_rows_max<B: burn_backend::Backend, const D: usize>(
    b: &burn_tensor::Tensor<B, D>,
) -> usize {
    match crate::tp::cards_of(b) {
        0 | 1 => tt_kernels::tensor::ROUTED_ROWS_MAX,
        _ => tt_kernels::tensor::DENSE_ROWS_MAX,
    }
}

/// A routed product on the card as one op (`Session::matmul_routed`; `docs/guide/mixture-of-experts.md`):
/// `a` (one row, F32) against the blocks of the whole matrix `b` (`block` tiles each, columns or
/// rows, `mode`) that row `row` of `ids` (I32) names, its first `k` -- a mixture-of-experts
/// layer's `gate`/`up` (`[1, k block 32]`) or `down` (`[1, N]`), reading only the chosen experts'
/// weights, inside a trace. Bit for bit the dense product over the chosen blocks (the unchosen
/// ones adding exact zeros). `None` on another backend or a shape it does not take, for the caller
/// to compose.
///
/// `a` of `t` rows (at most `tt_kernels::tensor::ROUTED_ROWS_MAX`, a prompt chunk's or a batch's
/// tokens): row `i` of the `[t, n]` result is row `i` of `a` against the blocks of `ids`' row
/// `row + i`, bit for bit the one-row product of that row, in one op
/// (`docs/guide/mixture-of-experts.md`). On two cards with the experts dealt by expert,
/// `down`'s halves of the `t` rows cross as one exchange.
pub fn matmul_routed<B: burn_backend::Backend>(
    a: &burn_tensor::Tensor<B, 2>,
    b: &burn_tensor::Tensor<B, 2>,
    ids: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    [row, k]: [usize; 2],
    block: usize,
    mode: tt_kernels::tensor::Routed,
) -> Option<burn_tensor::Tensor<B, 2>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([ar, ac], [br, bc], [ir, ic]) = (a.dims(), b.dims(), ids.dims());
    let fits = (1..=tt_kernels::tensor::ROUTED_ROWS_MAX).contains(&ar)
        && row + ar <= ir
        && (1..=ic.min(32)).contains(&k)
        && block > 0
        && match mode {
            tt_kernels::tensor::Routed::Columns => br == ac && bc % (32 * block) == 0,
            tt_kernels::tensor::Routed::Rows => ac == k * block * 32 && br % (32 * block) == 0,
        };
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() && a.dtype() == DType::F32 && fits {
        let n = match mode {
            tt_kernels::tensor::Routed::Columns => k * block * 32,
            tt_kernels::tensor::Routed::Rows => bc,
        };
        let a: Tensor<crate::Tt, 2> = cast(a.clone())?;
        let b: Tensor<crate::Tt, 2> = cast(b.clone())?;
        let ids: Tensor<crate::Tt, 2, Int> = cast(ids.clone())?;
        let (TensorPrimitive::Float(fa), TensorPrimitive::Float(fb)) =
            (a.into_primitive(), b.into_primitive())
        else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:matmul_routed",
            vec![fa, fb, ids.into_primitive()],
            &[(burn_backend::Shape::new([ar, n]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([a, b, ids], [out]) = desc.as_fixed::<3, 1>();
                let f =
                    |t| Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(t));
                let (a, b) = (
                    f(h.get_float_tensor::<crate::TtBackend>(a)),
                    f(h.get_float_tensor::<crate::TtBackend>(b)),
                );
                let ids = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(ids),
                );
                let y = matmul_routed(&a, &b, &ids, [row, k], block, mode)
                    .expect("a routed product the stream took");
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float product")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        return cast(Tensor::<crate::Tt, 2>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() || a.dtype() != DType::F32 {
        return None;
    }
    if !fits {
        return None;
    }
    let a: Tensor<crate::TtBackend, 2> = cast(a.clone())?;
    let b: Tensor<crate::TtBackend, 2> = cast(b.clone())?;
    let ids: Tensor<crate::TtBackend, 2, Int> = cast(ids.clone())?;
    let (TensorPrimitive::Float(ta), TensorPrimitive::Float(tb)) =
        (a.into_primitive(), b.into_primitive())
    else {
        return None;
    };
    let ti = ids.into_primitive();
    if !crate::server::supports_dram(ta.device) {
        return None;
    }
    let device = ta.device;
    let _op = crate::report::enter("matmul_routed", true);
    let (da, db, di) = (plain_dram(&ta), tb.to_dram(), plain_dram(&ti));
    if db.transposed {
        return None;
    }
    let (id, dims) = crate::server::matmul_routed(
        device,
        da.buffer.id,
        db.buffer.id,
        di.buffer.id,
        [row, k],
        block,
        mode,
    );
    crate::report::made(true);
    let out = device_result(device, id, dims);
    cast(Tensor::<crate::TtBackend, 2>::from_primitive(
        TensorPrimitive::Float(out),
    ))
}

/// A chunk's route table on the card (`Session::route_pages`): the pages of up to 32
/// picks each, every page one expert's, that [`matmul_grouped`] reads.
#[derive(Clone, Debug)]
pub struct Pages<B: burn_backend::Backend> {
    /// `[P, 1]`: each page's expert block, a grouped product's `pid`.
    pub ids: burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    /// `[32 P]`: each slot's token row (an unused slot's, any token's).
    pub rows: burn_tensor::Tensor<B, 1, burn_tensor::Int>,
    /// `[32 P]`: each slot's flat pick `token k + j` (an unused slot's, `t k`: the caller's zero
    /// weight past the picks).
    pub picks: burn_tensor::Tensor<B, 1, burn_tensor::Int>,
    /// `[t, k]`: each pick's slot; a pick not on this card the last slot, which no pick takes.
    pub slots: burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    /// The block an unused page names, for [`matmul_grouped`]'s `skip`: the zero block of a halves
    /// layout, or on one card's experts with no zero block their count, past the weight's blocks
    /// (`tt_kernels::route::Unused::Skipped`), which only a product skipping it may be given.
    pub unused: Option<usize>,
}

/// The route table of a chunk's picks `ids` (`[t, k]` I32 on the card, each row's experts
/// distinct) over `experts` experts laid out as `halves` says ([`Pages`]): counting-sorted by
/// expert on the card, exact. On experts dealt by expert over `cards` cards (2, the expert
/// matrices' `tp::cards_of`), each card's table of its own. `None` where the backend is not the
/// card's.
pub fn route_pages<B: burn_backend::Backend>(
    ids: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    experts: usize,
    zeros: crate::Zeros,
    cards: usize,
) -> Option<Pages<B>> {
    use burn_tensor::{Int, Tensor};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let [t, k] = ids.dims();
    let halves = zeros == crate::Zeros::Halves;
    let held = if halves && cards >= 2 {
        experts / 2
    } else {
        experts
    };
    let p = (t * k).div_ceil(32) + held;
    let n = 32 * p;
    let shapes = [[p, 1], [1, n], [1, n], [t, k]];
    // The zero block past the experts, past a card's own half, or on one card past the second half;
    // on one card with no zero block the experts' count, past the weight's blocks
    // (`one_card_unused`), every product skipping it.
    let unused = match zeros {
        crate::Zeros::None => (cards < 2).then_some(experts),
        crate::Zeros::Last => Some(experts),
        crate::Zeros::Halves => Some(if cards >= 2 { held } else { experts + 1 }),
    };
    let wrap = |v: Vec<Tensor<B, 2, Int>>| -> Option<Pages<B>> {
        let mut it = v.into_iter();
        let ids = it.next()?;
        let rows = it.next()?.reshape([n]);
        let picks = it.next()?.reshape([n]);
        let slots = it.next()?;
        Some(Pages {
            ids,
            rows,
            picks,
            slots,
            unused,
        })
    };
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let ids: Tensor<crate::Tt, 2, Int> = cast(ids.clone())?;
        let outs = crate::fusion::custom::register(
            "burn-tt:route_pages",
            vec![ids.into_primitive()],
            &shapes.map(|d| (burn_backend::Shape::new(d), DType::I32)),
            std::sync::Arc::new(move |desc, h| {
                let ([ids], outs) = desc.as_fixed::<1, 4>();
                let ids = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(ids),
                );
                let pages = route_pages(&ids, experts, zeros, cards)
                    .expect("a route table the stream took");
                let made = [
                    pages.ids,
                    pages.rows.reshape([1, n]),
                    pages.picks.reshape([1, n]),
                    pages.slots,
                ];
                for (o, y) in outs.iter().zip(made) {
                    h.register_int_tensor::<crate::TtBackend>(&o.id, y.into_primitive());
                }
            }),
        );
        let v: Vec<Tensor<B, 2, Int>> = outs
            .into_iter()
            .map(|o| cast(Tensor::<crate::Tt, 2, Int>::from_primitive(o)))
            .collect::<Option<_>>()?;
        return wrap(v);
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let ids: Tensor<crate::TtBackend, 2, Int> = cast(ids.clone())?;
    let ti = ids.into_primitive();
    if !crate::server::supports_dram(ti.device) {
        return None;
    }
    let device = ti.device;
    let _op = crate::report::enter("route_pages", true);
    let di = plain_dram(&ti);
    let made = crate::server::route_pages(device, di.buffer.id, experts, zeros);
    crate::report::made(true);
    let v: Vec<Tensor<B, 2, Int>> = made
        .into_iter()
        .map(|(id, dims)| {
            cast(Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                device_result_shaped(device, id, dims, burn_backend::Shape::new(dims), DType::I32),
            ))
        })
        .collect::<Option<_>>()?;
    debug_assert!(v.iter().zip(&shapes).all(|(t, d)| t.dims() == *d));
    wrap(v)
}

/// Each card's own partial `t` (a tensor local to each card: the grouped experts' combine on
/// experts dealt by expert) summed over the cards, card 0's first, replicated after. On one card,
/// `t` itself. `None` where the backend is not the card's.
pub fn sum_cards<B: burn_backend::Backend>(
    t: &burn_tensor::Tensor<B, 2>,
) -> Option<burn_tensor::Tensor<B, 2>> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    if crate::tp::cards_of(t) < 2 {
        return Some(t.clone());
    }
    let dims = t.dims();
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() && t.dtype() == DType::F32 {
        let a: Tensor<crate::Tt, 2> = cast(t.clone())?;
        let TensorPrimitive::Float(fa) = a.into_primitive() else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:sum_cards",
            vec![fa],
            &[(burn_backend::Shape::new(dims), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([a], [out]) = desc.as_fixed::<1, 1>();
                let a = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(a),
                ));
                let y = sum_cards(&a).expect("the cards' sum the stream took");
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float sum")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        return cast(Tensor::<crate::Tt, 2>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() || t.dtype() != DType::F32 {
        return None;
    }
    let a: Tensor<crate::TtBackend, 2> = cast(t.clone())?;
    let TensorPrimitive::Float(ta) = a.into_primitive() else {
        return None;
    };
    let device = ta.device;
    let _op = crate::report::enter("sum_cards", true);
    let da = plain_dram(&ta);
    let (id, dims) = crate::server::sum_cards(device, da.buffer.id);
    crate::report::made(true);
    let out = device_result(device, id, dims);
    cast(Tensor::<crate::TtBackend, 2>::from_primitive(
        TensorPrimitive::Float(out),
    ))
}

/// A grouped product on the card as one op (`Session::matmul_grouped`;
/// `docs/guide/mixture-of-experts.md`): `a`'s tile rows are pages of up
/// to 32 tokens routed to one expert, and page `p` is multiplied by the block of
/// `b` that row `p` of `pid` (I32 `[pages, 1]`) names on the card: `Columns`, `[pages 32, K] @
/// [K, block 32]` (a mixture-of-experts layer's `gate`/`up`); `Rows`, `[pages 32, block 32] @
/// [block 32, N]` (its `down`). Each page streams its expert's block once. Pages naming `skip`
/// ([`Pages::unused`]) hold no tokens: they read nothing and their rows are undefined, but the last
/// page's, which are computed (`docs/guide/mixture-of-experts.md`). Under the performance contract
/// (ADR 0008).
/// `None` where the card does not take it (another backend, `a` not F32, shapes not whole pages
/// and blocks).
pub fn matmul_grouped<B: burn_backend::Backend>(
    a: &burn_tensor::Tensor<B, 2>,
    b: &burn_tensor::Tensor<B, 2>,
    pid: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    block: usize,
    mode: tt_kernels::tensor::Routed,
    skip: Option<usize>,
) -> Option<burn_tensor::Tensor<B, 2>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([ar, ac], [br, bc], [pr, _]) = (a.dims(), b.dims(), pid.dims());
    let fits = ar % 32 == 0
        && ar > 0
        && pr * 32 >= ar
        && block > 0
        && match mode {
            tt_kernels::tensor::Routed::Columns => br == ac && bc % (32 * block) == 0,
            tt_kernels::tensor::Routed::Rows => ac == block * 32 && br % (32 * block) == 0,
        };
    let n = match mode {
        tt_kernels::tensor::Routed::Columns => block * 32,
        tt_kernels::tensor::Routed::Rows => bc,
    };
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() && a.dtype() == DType::F32 && fits {
        let a: Tensor<crate::Tt, 2> = cast(a.clone())?;
        let b: Tensor<crate::Tt, 2> = cast(b.clone())?;
        let pid: Tensor<crate::Tt, 2, Int> = cast(pid.clone())?;
        let (TensorPrimitive::Float(fa), TensorPrimitive::Float(fb)) =
            (a.into_primitive(), b.into_primitive())
        else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:matmul_grouped",
            vec![fa, fb, pid.into_primitive()],
            &[(burn_backend::Shape::new([ar, n]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([a, b, pid], [out]) = desc.as_fixed::<3, 1>();
                let f =
                    |t| Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(t));
                let (a, b) = (
                    f(h.get_float_tensor::<crate::TtBackend>(a)),
                    f(h.get_float_tensor::<crate::TtBackend>(b)),
                );
                let pid = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(pid),
                );
                let y = matmul_grouped(&a, &b, &pid, block, mode, skip)
                    .expect("a grouped product the stream took");
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float product")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        return cast(Tensor::<crate::Tt, 2>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() || a.dtype() != DType::F32 || !fits {
        return None;
    }
    let a: Tensor<crate::TtBackend, 2> = cast(a.clone())?;
    let b: Tensor<crate::TtBackend, 2> = cast(b.clone())?;
    let pid: Tensor<crate::TtBackend, 2, Int> = cast(pid.clone())?;
    let (TensorPrimitive::Float(ta), TensorPrimitive::Float(tb)) =
        (a.into_primitive(), b.into_primitive())
    else {
        return None;
    };
    let tp = pid.into_primitive();
    if !crate::server::supports_dram(ta.device) {
        return None;
    }
    let device = ta.device;
    let _op = crate::report::enter("matmul_grouped", true);
    let (da, db, dp) = (plain_dram(&ta), tb.to_dram(), plain_dram(&tp));
    if db.transposed {
        return None;
    }
    let (id, dims) = crate::server::matmul_grouped(
        device,
        da.buffer.id,
        db.buffer.id,
        dp.buffer.id,
        block,
        mode,
        skip,
    );
    crate::report::made(true);
    let out = device_result(device, id, dims);
    cast(Tensor::<crate::TtBackend, 2>::from_primitive(
        TensorPrimitive::Float(out),
    ))
}

/// A grouped product's result with its **rows laid dense** ([`matmul_grouped_dense`]; the
/// "Dense rows" of `docs/guide/storage-formats.md`): storage that [`select_dense`] picks rows
/// from, one read of up to 2 KB a pick, not a matrix. Its rows and columns are the product's.
#[derive(Clone, Debug)]
pub struct DenseRows<B: burn_backend::Backend> {
    /// The slots (`tt_kernels::index::DenseRows`), held as a tensor of their own shape.
    slots: burn_tensor::Tensor<B, 2>,
    rows: usize,
    cols: usize,
}

impl<B: burn_backend::Backend> DenseRows<B> {
    /// The product's `[rows, cols]`.
    pub fn dims(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }
}

/// [`matmul_grouped`] written as dense rows (`Session::matmul_grouped_dense`): the same reads
/// and the same datums, its result's rows laid for [`select_dense`] to pick with no copy. An FP32
/// result with `K` whole in `Dst` (the card refuses the product otherwise). `None` where
/// [`matmul_grouped`] would be.
pub fn matmul_grouped_dense<B: burn_backend::Backend>(
    a: &burn_tensor::Tensor<B, 2>,
    b: &burn_tensor::Tensor<B, 2>,
    pid: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    block: usize,
    mode: tt_kernels::tensor::Routed,
    skip: Option<usize>,
) -> Option<DenseRows<B>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([ar, ac], [br, bc], [pr, _]) = (a.dims(), b.dims(), pid.dims());
    let fits = ar % 32 == 0
        && ar > 0
        && pr * 32 >= ar
        && block > 0
        && match mode {
            tt_kernels::tensor::Routed::Columns => br == ac && bc % (32 * block) == 0,
            tt_kernels::tensor::Routed::Rows => ac == block * 32 && br % (32 * block) == 0,
        };
    let n = match mode {
        tt_kernels::tensor::Routed::Columns => block * 32,
        tt_kernels::tensor::Routed::Rows => bc,
    };
    // The slots' own shape: a tile row a product row, a tile for every 32 tile columns.
    let dims = [ar * 32, n.div_ceil(32).div_ceil(32) * 32];
    let wrap = |slots| DenseRows {
        slots,
        rows: ar,
        cols: n,
    };
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() && a.dtype() == DType::F32 && fits {
        let a: Tensor<crate::Tt, 2> = cast(a.clone())?;
        let b: Tensor<crate::Tt, 2> = cast(b.clone())?;
        let pid: Tensor<crate::Tt, 2, Int> = cast(pid.clone())?;
        let (TensorPrimitive::Float(fa), TensorPrimitive::Float(fb)) =
            (a.into_primitive(), b.into_primitive())
        else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:matmul_grouped_dense",
            vec![fa, fb, pid.into_primitive()],
            &[(burn_backend::Shape::new(dims), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([a, b, pid], [out]) = desc.as_fixed::<3, 1>();
                let f =
                    |t| Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(t));
                let (a, b) = (
                    f(h.get_float_tensor::<crate::TtBackend>(a)),
                    f(h.get_float_tensor::<crate::TtBackend>(b)),
                );
                let pid = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(pid),
                );
                let y = matmul_grouped_dense(&a, &b, &pid, block, mode, skip)
                    .expect("a grouped product the stream took");
                let TensorPrimitive::Float(y) = y.slots.into_primitive() else {
                    unreachable!("float slots")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        let slots: Tensor<crate::Tt, 2> =
            Tensor::from_primitive(TensorPrimitive::Float(out.into_iter().next()?));
        return Some(wrap(cast(slots)?));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() || a.dtype() != DType::F32 || !fits {
        return None;
    }
    let a: Tensor<crate::TtBackend, 2> = cast(a.clone())?;
    let b: Tensor<crate::TtBackend, 2> = cast(b.clone())?;
    let pid: Tensor<crate::TtBackend, 2, Int> = cast(pid.clone())?;
    let (TensorPrimitive::Float(ta), TensorPrimitive::Float(tb)) =
        (a.into_primitive(), b.into_primitive())
    else {
        return None;
    };
    let tp = pid.into_primitive();
    if !crate::server::supports_dram(ta.device) {
        return None;
    }
    let device = ta.device;
    let _op = crate::report::enter("matmul_grouped_dense", true);
    let (da, db, dp) = (plain_dram(&ta), tb.to_dram(), plain_dram(&tp));
    if db.transposed {
        return None;
    }
    let (id, made) = crate::server::matmul_grouped_dense(
        device,
        da.buffer.id,
        db.buffer.id,
        dp.buffer.id,
        block,
        mode,
        skip,
    );
    debug_assert_eq!(made, dims);
    crate::report::made(true);
    let slots = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
        device_result(device, id, made),
    ));
    Some(wrap(cast(slots)?))
}

/// Fused L1-resident grouped MoE expert-page stage (`Session::moe_grouped_fused`): gathers each
/// page's 32 token rows from `x` directly into L1, runs `gate`, `up`, `silu(g) * u * wp`, and
/// `down` wholly in L1, writing dense output rows consumed unchanged by [`combine_dense`].
/// `None` where the backend is not the card's or the shape does not fit the L1 arena.
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_fused<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 2>,
    page_rows: &burn_tensor::Tensor<B, 1, burn_tensor::Int>,
    wp: &burn_tensor::Tensor<B, 2>,
    gate: &burn_tensor::Tensor<B, 2>,
    up: &burn_tensor::Tensor<B, 2>,
    down: &burn_tensor::Tensor<B, 2>,
    pid: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    block: usize,
    skip: Option<usize>,
) -> Option<DenseRows<B>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([xr, xc], [p32], [wpr, wpc]) = (x.dims(), page_rows.dims(), wp.dims());
    let ([gr, gc], [ur, uc], [dr, dc], [pr, _]) = (gate.dims(), up.dims(), down.dims(), pid.dims());
    let ff = block.checked_mul(32)?;
    let fits_shape = xr > 0
        && xc > 0
        && xc % 32 == 0
        && block > 0
        && pr > 0
        && p32 == pr * 32
        && wpr == p32
        && wpc == 1
        && gr == xc
        && ur == xc
        && dc == xc
        && gc == uc
        && gc % ff == 0
        && dr == gc
        && page_rows.dtype() == DType::I32
        && pid.dtype() == DType::I32
        && wp.dtype() == DType::F32
        && tt_kernels::moe_fused::fits(
            xc,
            ff,
            tt_isa::format::TileFormat::FP32,
            tt_isa::format::TileFormat::FP32,
            tt_kernels::tensor::Elem::F32,
            tt_kernels::tensor::RowsWrite::FaceRows,
        );
    let dims = [p32 * 32, xc.div_ceil(32).div_ceil(32) * 32];
    let wrap = |slots| DenseRows {
        slots,
        rows: p32,
        cols: xc,
    };
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() && x.dtype() == DType::F32 && fits_shape {
        let dev: &dyn std::any::Any = &x.device();
        let caller_numerics = dev
            .downcast_ref::<crate::TtDevice>()
            .and_then(|&d| crate::numerics::numerics(d).ok())
            .unwrap_or(crate::Numerics::Reference);
        let x: Tensor<crate::Tt, 2> = cast(x.clone())?;
        let page_rows: Tensor<crate::Tt, 1, Int> = cast(page_rows.clone())?;
        let wp: Tensor<crate::Tt, 2> = cast(wp.clone())?;
        let gate: Tensor<crate::Tt, 2> = cast(gate.clone())?;
        let up: Tensor<crate::Tt, 2> = cast(up.clone())?;
        let down: Tensor<crate::Tt, 2> = cast(down.clone())?;
        let pid: Tensor<crate::Tt, 2, Int> = cast(pid.clone())?;
        let (
            TensorPrimitive::Float(fx),
            TensorPrimitive::Float(fwp),
            TensorPrimitive::Float(fg),
            TensorPrimitive::Float(fu),
            TensorPrimitive::Float(fd),
        ) = (
            x.into_primitive(),
            wp.into_primitive(),
            gate.into_primitive(),
            up.into_primitive(),
            down.into_primitive(),
        )
        else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:moe_grouped_fused",
            vec![
                fx,
                page_rows.into_primitive(),
                fwp,
                fg,
                fu,
                fd,
                pid.into_primitive(),
            ],
            &[(burn_backend::Shape::new(dims), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([x, page_rows, wp, gate, up, down, pid], [out]) = desc.as_fixed::<7, 1>();
                let f =
                    |t| Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(t));
                let (x, wp, gate, up, down) = (
                    f(h.get_float_tensor::<crate::TtBackend>(x)),
                    f(h.get_float_tensor::<crate::TtBackend>(wp)),
                    f(h.get_float_tensor::<crate::TtBackend>(gate)),
                    f(h.get_float_tensor::<crate::TtBackend>(up)),
                    f(h.get_float_tensor::<crate::TtBackend>(down)),
                );
                let page_rows = Tensor::<crate::TtBackend, 1, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(page_rows),
                );
                let pid = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(pid),
                );
                let y = crate::numerics::with_numerics(caller_numerics, || {
                    moe_grouped_fused(&x, &page_rows, &wp, &gate, &up, &down, &pid, block, skip)
                })
                .expect("a fused grouped MoE stage the stream took");
                let TensorPrimitive::Float(y) = y.slots.into_primitive() else {
                    unreachable!("float slots")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        let slots: Tensor<crate::Tt, 2> =
            Tensor::from_primitive(TensorPrimitive::Float(out.into_iter().next()?));
        return Some(wrap(cast(slots)?));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>()
        || x.dtype() != DType::F32
        || !fits_shape
    {
        return None;
    }
    let x: Tensor<crate::TtBackend, 2> = cast(x.clone())?;
    let page_rows: Tensor<crate::TtBackend, 1, Int> = cast(page_rows.clone())?;
    let wp: Tensor<crate::TtBackend, 2> = cast(wp.clone())?;
    let gate: Tensor<crate::TtBackend, 2> = cast(gate.clone())?;
    let up: Tensor<crate::TtBackend, 2> = cast(up.clone())?;
    let down: Tensor<crate::TtBackend, 2> = cast(down.clone())?;
    let pid: Tensor<crate::TtBackend, 2, Int> = cast(pid.clone())?;
    let (
        TensorPrimitive::Float(tx),
        TensorPrimitive::Float(twp),
        TensorPrimitive::Float(tg),
        TensorPrimitive::Float(tu),
        TensorPrimitive::Float(td),
    ) = (
        x.into_primitive(),
        wp.into_primitive(),
        gate.into_primitive(),
        up.into_primitive(),
        down.into_primitive(),
    )
    else {
        return None;
    };
    let (tpr, tp) = (page_rows.into_primitive(), pid.into_primitive());
    if !crate::server::supports_dram(tx.device) {
        return None;
    }
    let device = tx.device;
    let _op = crate::report::enter("moe_grouped_fused", true);
    let (dx, dpr, dwp, dg, du, dd, dp) = (
        plain_dram(&tx),
        plain_dram(&tpr),
        plain_dram(&twp),
        tg.to_dram(),
        tu.to_dram(),
        td.to_dram(),
        plain_dram(&tp),
    );
    if dg.transposed || du.transposed || dd.transposed {
        return None;
    }
    let (id, made) = crate::server::moe_grouped_fused(
        device,
        dx.buffer.id,
        dpr.buffer.id,
        dwp.buffer.id,
        dg.buffer.id,
        du.buffer.id,
        dd.buffer.id,
        dp.buffer.id,
        block,
        skip,
    );
    debug_assert_eq!(made, dims);
    crate::report::made(true);
    let slots = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
        device_result(device, id, made),
    ));
    Some(wrap(cast(slots)?))
}

/// Fused L1-resident hyper-connection write + grouped RMSNorm (`Session::hyper_write_norm`):
/// computes `x_next = x + w_s * y` and `xn = rms_norm_grouped(x_next, scale, H, eps)` keeping
/// `x_next` wholly in L1 between the two phases. Returns `None` on non-`burn-tt` backends or
/// shapes that do not fit the L1 arena.
pub fn hyper_write_norm<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 3>,
    y: &burn_tensor::Tensor<B, 3>,
    w: &burn_tensor::Tensor<B, 3>,
    scale: &burn_tensor::Tensor<B, 1>,
    streams: usize,
    eps: f64,
) -> Option<(burn_tensor::Tensor<B, 3>, burn_tensor::Tensor<B, 3>)> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([n, t, width], [yn, yt, h], [wn, wt, ws], [sc]) =
        (x.dims(), y.dims(), w.dims(), scale.dims());
    let rows = n * t;
    let fits = rows > 0
        && streams > 0
        && streams <= 32
        && width > 0
        && width % streams == 0
        && h == width / streams
        && h % 32 == 0
        && yn == n
        && yt == t
        && wn == n
        && wt == t
        && ws == streams
        && sc == width
        && x.dtype() == DType::F32
        && y.dtype() == DType::F32
        && w.dtype() == DType::F32
        && scale.dtype() == DType::F32
        && tt_kernels::hyper_fused::write_norm_fits(h, streams);
    if !fits {
        return None;
    }
    let eps = eps as f32;
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let x: Tensor<crate::Tt, 3> = cast(x.clone())?;
        let y: Tensor<crate::Tt, 3> = cast(y.clone())?;
        let w: Tensor<crate::Tt, 3> = cast(w.clone())?;
        let scale: Tensor<crate::Tt, 1> = cast(scale.clone())?;
        let (
            TensorPrimitive::Float(fx),
            TensorPrimitive::Float(fy),
            TensorPrimitive::Float(fw),
            TensorPrimitive::Float(fs),
        ) = (
            x.into_primitive(),
            y.into_primitive(),
            w.into_primitive(),
            scale.into_primitive(),
        )
        else {
            return None;
        };
        let shape = burn_backend::Shape::new([n, t, width]);
        let outs = crate::fusion::custom::register(
            "burn-tt:hyper_write_norm",
            vec![fx, fy, fw, fs],
            &[(shape.clone(), DType::F32), (shape, DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([x, y, w, scale], [o0, o1]) = desc.as_fixed::<4, 2>();
                let x = Tensor::<crate::TtBackend, 3>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(x),
                ));
                let y = Tensor::<crate::TtBackend, 3>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(y),
                ));
                let w = Tensor::<crate::TtBackend, 3>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(w),
                ));
                let scale = Tensor::<crate::TtBackend, 1>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(scale),
                ));
                let (x_next, xn) = hyper_write_norm(&x, &y, &w, &scale, streams, eps as f64)
                    .expect("hyper_write_norm the stream took");
                let (TensorPrimitive::Float(x_next), TensorPrimitive::Float(xn)) =
                    (x_next.into_primitive(), xn.into_primitive())
                else {
                    unreachable!("float outputs")
                };
                h.register_float_tensor::<crate::TtBackend>(&o0.id, x_next);
                h.register_float_tensor::<crate::TtBackend>(&o1.id, xn);
            }),
        );
        let mut it = outs.into_iter();
        let o0: Tensor<crate::Tt, 3> = Tensor::from_primitive(TensorPrimitive::Float(it.next()?));
        let o1: Tensor<crate::Tt, 3> = Tensor::from_primitive(TensorPrimitive::Float(it.next()?));
        return Some((cast(o0)?, cast(o1)?));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let x: Tensor<crate::TtBackend, 3> = cast(x.clone())?;
    let y: Tensor<crate::TtBackend, 3> = cast(y.clone())?;
    let w: Tensor<crate::TtBackend, 3> = cast(w.clone())?;
    let scale: Tensor<crate::TtBackend, 1> = cast(scale.clone())?;
    let (
        TensorPrimitive::Float(tx),
        TensorPrimitive::Float(ty),
        TensorPrimitive::Float(tw),
        TensorPrimitive::Float(ts),
    ) = (
        x.reshape([rows, width]).into_primitive(),
        y.reshape([rows, h]).into_primitive(),
        w.reshape([rows, streams]).into_primitive(),
        scale.reshape([1, width]).into_primitive(),
    )
    else {
        return None;
    };
    if !crate::server::supports_dram(tx.device) {
        return None;
    }
    let device = tx.device;
    let _op = crate::report::enter("hyper_write_norm", true);
    let (dx, dy, dw, ds) = (
        plain_dram(&tx),
        plain_dram(&ty),
        plain_dram(&tw),
        plain_dram(&ts),
    );
    let outs = crate::server::hyper_write_norm(
        device,
        dx.buffer.id,
        dy.buffer.id,
        dw.buffer.id,
        ds.buffer.id,
        streams,
        eps,
    );
    crate::report::made(true);
    let mut it = outs.into_iter();
    let (id0, d0) = it.next()?;
    let (id1, d1) = it.next()?;
    let x_next = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
        device_result(device, id0, d0),
    ))
    .reshape([n, t, width]);
    let xn = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(device_result(
        device, id1, d1,
    )))
    .reshape([n, t, width]);
    Some((cast(x_next)?, cast(xn)?))
}

/// Fused L1-resident hyper-connection read mix (`Session::hyper_read_mix`): computes
/// `mean_s(sigmoid(m_low @ w_up_s) * xn_s)` keeping `W_up` for all streams, `m_low`, `logits`,
/// and the running sum wholly in L1. Returns `None` on non-`burn-tt` backends or shapes that do
/// not fit the L1 arena.
pub fn hyper_read_mix<B: burn_backend::Backend>(
    m_low: &burn_tensor::Tensor<B, 3>,
    w_up: &burn_tensor::Tensor<B, 2>,
    xn: &burn_tensor::Tensor<B, 3>,
    streams: usize,
) -> Option<burn_tensor::Tensor<B, 3>> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([n, t, r], [wr, wc], [xn_n, xn_t, width]) = (m_low.dims(), w_up.dims(), xn.dims());
    let rows = n * t;
    let h = width.checked_div(streams)?;
    let fits = rows > 0
        && streams > 0
        && width > 0
        && width % streams == 0
        && h % 32 == 0
        && r > 0
        && r % 32 == 0
        && xn_n == n
        && xn_t == t
        && wr == r
        && wc == width
        && m_low.dtype() == DType::F32
        && xn.dtype() == DType::F32
        && tt_kernels::hyper_fused::read_mix_fits(h, r, streams, tt_isa::format::TileFormat::FP32);
    if !fits {
        return None;
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let m_low: Tensor<crate::Tt, 3> = cast(m_low.clone())?;
        let w_up: Tensor<crate::Tt, 2> = cast(w_up.clone())?;
        let xn: Tensor<crate::Tt, 3> = cast(xn.clone())?;
        let (TensorPrimitive::Float(fm), TensorPrimitive::Float(fw), TensorPrimitive::Float(fx)) = (
            m_low.into_primitive(),
            w_up.into_primitive(),
            xn.into_primitive(),
        ) else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:hyper_read_mix",
            vec![fm, fw, fx],
            &[(burn_backend::Shape::new([n, t, h]), DType::F32)],
            std::sync::Arc::new(move |desc, hd| {
                let ([m_low, w_up, xn], [out]) = desc.as_fixed::<3, 1>();
                let m_low = Tensor::<crate::TtBackend, 3>::from_primitive(TensorPrimitive::Float(
                    hd.get_float_tensor::<crate::TtBackend>(m_low),
                ));
                let w_up = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                    hd.get_float_tensor::<crate::TtBackend>(w_up),
                ));
                let xn = Tensor::<crate::TtBackend, 3>::from_primitive(TensorPrimitive::Float(
                    hd.get_float_tensor::<crate::TtBackend>(xn),
                ));
                let y = hyper_read_mix(&m_low, &w_up, &xn, streams)
                    .expect("hyper_read_mix the stream took");
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("float output")
                };
                hd.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        let y: Tensor<crate::Tt, 3> =
            Tensor::from_primitive(TensorPrimitive::Float(out.into_iter().next()?));
        return cast(y);
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let m_low: Tensor<crate::TtBackend, 3> = cast(m_low.clone())?;
    let w_up: Tensor<crate::TtBackend, 2> = cast(w_up.clone())?;
    let xn: Tensor<crate::TtBackend, 3> = cast(xn.clone())?;
    let (TensorPrimitive::Float(tm), TensorPrimitive::Float(tw), TensorPrimitive::Float(tx)) = (
        m_low.reshape([rows, r]).into_primitive(),
        w_up.into_primitive(),
        xn.reshape([rows, width]).into_primitive(),
    ) else {
        return None;
    };
    if !crate::server::supports_dram(tm.device) {
        return None;
    }
    let device = tm.device;
    let _op = crate::report::enter("hyper_read_mix", true);
    let (dm, dw, dx) = (plain_dram(&tm), tw.to_dram(), plain_dram(&tx));
    if dw.transposed {
        return None;
    }
    let (id, made) =
        crate::server::hyper_read_mix(device, dm.buffer.id, dw.buffer.id, dx.buffer.id, streams);
    crate::report::made(true);
    let y = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(device_result(
        device, id, made,
    )))
    .reshape([n, t, h]);
    cast(y)
}
/// the card): `out[i] = table[indices[i]]`, `[n, cols]`, bit for bit the row a select from the
/// product's tiles gives (`Session::select_dense`; each pick one read of up to 2 KB). An index
/// outside the table's rows stops the mover (`DOMAIN`). `None` where the backend is not the card's
/// or the indices are not a resident I32 row.
pub fn select_dense<B: burn_backend::Backend>(
    table: &DenseRows<B>,
    indices: &burn_tensor::Tensor<B, 1, burn_tensor::Int>,
) -> Option<burn_tensor::Tensor<B, 2>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([n], [rows, cols]) = (indices.dims(), table.dims());
    if n == 0 || indices.dtype() != DType::I32 {
        return None;
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let slots: Tensor<crate::Tt, 2> = cast(table.slots.clone())?;
        let idx: Tensor<crate::Tt, 1, Int> = cast(indices.clone())?;
        let TensorPrimitive::Float(fs) = slots.into_primitive() else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:select_dense",
            vec![fs, idx.into_primitive()],
            &[(burn_backend::Shape::new([n, cols]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([slots, idx], [out]) = desc.as_fixed::<2, 1>();
                let table = DenseRows {
                    slots: Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                        h.get_float_tensor::<crate::TtBackend>(slots),
                    )),
                    rows,
                    cols,
                };
                let idx = Tensor::<crate::TtBackend, 1, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(idx),
                );
                let y = select_dense(&table, &idx).expect("a dense select the stream took");
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float select")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        return cast(Tensor::<crate::Tt, 2>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let slots: Tensor<crate::TtBackend, 2> = cast(table.slots.clone())?;
    let idx: Tensor<crate::TtBackend, 1, Int> = cast(indices.clone())?;
    let TensorPrimitive::Float(ts) = slots.into_primitive() else {
        return None;
    };
    let ti = idx.into_primitive();
    if !crate::server::supports_dram(ts.device) || ts.device != ti.device {
        return None;
    }
    let device = ts.device;
    let (ds, di) = (plain_dram(&ts), plain_dram(&ti));
    let f32_storage =
        |d: &crate::tensor::DramRef| d.buffer.storage == crate::storage::StorageFormat::F32;
    if !f32_storage(&ds) || !f32_storage(&di) || [di.buffer.rows, di.buffer.cols] != [1, n] {
        return None;
    }
    let _op = crate::report::enter("select_dense", true);
    let (id, dims) =
        crate::server::select_dense(device, ds.buffer.id, [rows, cols], di.buffer.id, n);
    crate::report::made(true);
    cast(Tensor::<crate::TtBackend, 2>::from_primitive(
        TensorPrimitive::Float(device_result(device, id, dims)),
    ))
}

/// The MoE combine as **one op** (`Session::combine_dense`;
/// `docs/guide/mixture-of-experts.md`): `out[i]` the sum, in pick order from the first, of the rows
/// `picks[i][0..k]` (I32 `[t, k]`, on the card) of a product laid dense
/// ([`matmul_grouped_dense`]), `[t, cols]`. Bit for bit [`select_dense`] of each pick column
/// added in order from the first (`float_add(sum, pick)`, F32), with no pick written out. An
/// index outside the table's rows stops the mover (`DOMAIN`). `None` where the backend is not the
/// card's or the picks are not a resident I32 `[t, k]` tensor of at most
/// `tt_kernels::tensor::COMBINE_PICKS_MAX` picks a row.
pub fn combine_dense<B: burn_backend::Backend>(
    table: &DenseRows<B>,
    picks: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
) -> Option<burn_tensor::Tensor<B, 2>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([t, k], [rows, cols]) = (picks.dims(), table.dims());
    if t == 0 || k == 0 || k > tt_kernels::tensor::COMBINE_PICKS_MAX || picks.dtype() != DType::I32
    {
        return None;
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let slots: Tensor<crate::Tt, 2> = cast(table.slots.clone())?;
        let picks: Tensor<crate::Tt, 2, Int> = cast(picks.clone())?;
        let TensorPrimitive::Float(fs) = slots.into_primitive() else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:combine_dense",
            vec![fs, picks.into_primitive()],
            &[(burn_backend::Shape::new([t, cols]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([slots, picks], [out]) = desc.as_fixed::<2, 1>();
                let table = DenseRows {
                    slots: Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                        h.get_float_tensor::<crate::TtBackend>(slots),
                    )),
                    rows,
                    cols,
                };
                let picks = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(picks),
                );
                let y = combine_dense(&table, &picks).expect("a dense combine the stream took");
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float combine")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        return cast(Tensor::<crate::Tt, 2>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let slots: Tensor<crate::TtBackend, 2> = cast(table.slots.clone())?;
    let picks: Tensor<crate::TtBackend, 2, Int> = cast(picks.clone())?;
    let TensorPrimitive::Float(ts) = slots.into_primitive() else {
        return None;
    };
    let tp = picks.into_primitive();
    if !crate::server::supports_dram(ts.device) || ts.device != tp.device {
        return None;
    }
    let device = ts.device;
    let (ds, dp) = (plain_dram(&ts), plain_dram(&tp));
    let f32_storage =
        |d: &crate::tensor::DramRef| d.buffer.storage == crate::storage::StorageFormat::F32;
    if !f32_storage(&ds) || !f32_storage(&dp) || [dp.buffer.rows, dp.buffer.cols] != [t, k] {
        return None;
    }
    let _op = crate::report::enter("combine_dense", true);
    let (id, dims) =
        crate::server::combine_dense(device, ds.buffer.id, [rows, cols], dp.buffer.id, t);
    crate::report::made(true);
    cast(Tensor::<crate::TtBackend, 2>::from_primitive(
        TensorPrimitive::Float(device_result(device, id, dims)),
    ))
}

/// [`matmul_routed`] of one `a` against two matrices of one shape (a mixture-of-experts layer's
/// `gate` and `up`) as **one joined op** (`Session::matmul_routed_many`;
/// `docs/guide/mixture-of-experts.md`): `a` packed once, each product's jobs its own, so each
/// result is bit for bit [`matmul_routed`]'s alone; the two share one launch and one barrier. On
/// two cards with the experts dealt by expert, each card runs its half of both as one op, its ids
/// remapped once. `None` where [`matmul_routed`] would be, or the matrices differ in shape.
pub fn matmul_routed_pair<B: burn_backend::Backend>(
    a: &burn_tensor::Tensor<B, 2>,
    b0: &burn_tensor::Tensor<B, 2>,
    b1: &burn_tensor::Tensor<B, 2>,
    ids: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    [row, k]: [usize; 2],
    block: usize,
    mode: tt_kernels::tensor::Routed,
) -> Option<[burn_tensor::Tensor<B, 2>; 2]> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([ar, ac], [br, bc], [ir, ic]) = (a.dims(), b0.dims(), ids.dims());
    let fits = b1.dims() == [br, bc]
        && b0.dtype() == b1.dtype()
        && (1..=tt_kernels::tensor::ROUTED_ROWS_MAX).contains(&ar)
        && row + ar <= ir
        && (1..=ic.min(32)).contains(&k)
        && block > 0
        && match mode {
            tt_kernels::tensor::Routed::Columns => br == ac && bc % (32 * block) == 0,
            tt_kernels::tensor::Routed::Rows => ac == k * block * 32 && br % (32 * block) == 0,
        };
    // In `Tt`'s fusion stream: one custom op of two outputs, run on `TtBackend` where the stream
    // reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() && a.dtype() == DType::F32 && fits {
        let n = match mode {
            tt_kernels::tensor::Routed::Columns => k * block * 32,
            tt_kernels::tensor::Routed::Rows => bc,
        };
        let a: Tensor<crate::Tt, 2> = cast(a.clone())?;
        let b0: Tensor<crate::Tt, 2> = cast(b0.clone())?;
        let b1: Tensor<crate::Tt, 2> = cast(b1.clone())?;
        let ids: Tensor<crate::Tt, 2, Int> = cast(ids.clone())?;
        let (TensorPrimitive::Float(fa), TensorPrimitive::Float(f0), TensorPrimitive::Float(f1)) =
            (a.into_primitive(), b0.into_primitive(), b1.into_primitive())
        else {
            return None;
        };
        let shape = (burn_backend::Shape::new([ar, n]), DType::F32);
        let outs = crate::fusion::custom::register(
            "burn-tt:matmul_routed_pair",
            vec![fa, f0, f1, ids.into_primitive()],
            &[shape.clone(), shape],
            std::sync::Arc::new(move |desc, h| {
                let ([a, b0, b1, ids], [o0, o1]) = desc.as_fixed::<4, 2>();
                let f =
                    |t| Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(t));
                let (a, b0, b1) = (
                    f(h.get_float_tensor::<crate::TtBackend>(a)),
                    f(h.get_float_tensor::<crate::TtBackend>(b0)),
                    f(h.get_float_tensor::<crate::TtBackend>(b1)),
                );
                let ids = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(ids),
                );
                let [y0, y1] = matmul_routed_pair(&a, &b0, &b1, &ids, [row, k], block, mode)
                    .expect("a joined routed product the stream took");
                for (y, o) in [(y0, o0), (y1, o1)] {
                    let TensorPrimitive::Float(y) = y.into_primitive() else {
                        unreachable!("a float product")
                    };
                    h.register_float_tensor::<crate::TtBackend>(&o.id, y);
                }
            }),
        );
        let mut outs = outs.into_iter();
        let (o0, o1) = (outs.next()?, outs.next()?);
        let g = |o| Tensor::<crate::Tt, 2>::from_primitive(TensorPrimitive::Float(o));
        return cast([g(o0), g(o1)]);
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() || a.dtype() != DType::F32 {
        return None;
    }
    if !fits {
        return None;
    }
    let a: Tensor<crate::TtBackend, 2> = cast(a.clone())?;
    let b0: Tensor<crate::TtBackend, 2> = cast(b0.clone())?;
    let b1: Tensor<crate::TtBackend, 2> = cast(b1.clone())?;
    let ids: Tensor<crate::TtBackend, 2, Int> = cast(ids.clone())?;
    let (TensorPrimitive::Float(ta), TensorPrimitive::Float(t0), TensorPrimitive::Float(t1)) =
        (a.into_primitive(), b0.into_primitive(), b1.into_primitive())
    else {
        return None;
    };
    let ti = ids.into_primitive();
    if !crate::server::supports_dram(ta.device) {
        return None;
    }
    let device = ta.device;
    let _op = crate::report::enter("matmul_routed", true);
    let (da, d0, d1, di) = (plain_dram(&ta), t0.to_dram(), t1.to_dram(), plain_dram(&ti));
    if d0.transposed || d1.transposed {
        return None;
    }
    let made = crate::server::matmul_routed_many(
        device,
        da.buffer.id,
        vec![d0.buffer.id, d1.buffer.id],
        di.buffer.id,
        [row, k],
        block,
        mode,
    );
    crate::report::made(true);
    let mut outs = made.into_iter().map(|(id, dims)| {
        Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(device_result(
            device, id, dims,
        )))
    });
    let (y0, y1) = (outs.next()?, outs.next()?);
    cast([y0, y1])
}

/// Attention with an additive bias and sink logits, a decode step's rows, as one op on the card
/// (`module::attention_sinks_rows`, `tt_kernels::attention::Softmax::BiasSink`), bit for bit the
/// composition a model writes in Burn:
///
/// ```text
/// s = q.matmul(k^T).mul_scalar(scale) + bias;  s = s.mask_fill(mask, -inf)
/// top = s.max_dim(3).max_pair(sink);  e = (s - top).exp()
/// (e / (e.sum_dim(3) + (sink - top).exp())).matmul(v)
/// ```
///
/// `q` `[b, h, m, d]` (a key/value head's query rows folded into `m`), `k`/`v` `[b, h, l, d]` /
/// `[b, h, l, dv]` (F32, or BF16 read as they lie), `mask` `[1, 1, 1, l]` (one row for every query
/// row), `bias` `[b, h, m, l]`, `sink` `[b, h, m, 1]`. `None` on another backend, with attention as
/// one op turned off, or where the op does not take the shapes or layouts: the caller composes.
#[allow(clippy::too_many_arguments)]
pub fn attention_sinks<B: burn_backend::Backend>(
    q: &burn_tensor::Tensor<B, 4>,
    k: &burn_tensor::Tensor<B, 4>,
    v: &burn_tensor::Tensor<B, 4>,
    mask: &burn_tensor::Tensor<B, 4, burn_tensor::Bool>,
    bias: &burn_tensor::Tensor<B, 4>,
    sink: &burn_tensor::Tensor<B, 4>,
    scale: f64,
) -> Option<burn_tensor::Tensor<B, 4>> {
    use burn_tensor::{Bool, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    if !ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it: the
    // op where it takes the layouts it finds, else the same composition over the folded rows.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let f = |t: &Tensor<B, 4>| -> Option<burn_fusion::FusionTensor<crate::fusion::TtFusionRuntime>> {
            let t: Tensor<crate::Tt, 4> = cast(t.clone())?;
            match t.into_primitive() {
                TensorPrimitive::Float(x) => Some(x),
                _ => None,
            }
        };
        let (fq, fk, fv, fb, fs) = (f(q)?, f(k)?, f(v)?, f(bias)?, f(sink)?);
        let fm: Tensor<crate::Tt, 4, Bool> = cast(mask.clone())?;
        let out = crate::fusion::custom::register(
            "burn-tt:attention_sinks",
            vec![fq, fk, fv, fm.into_primitive(), fb, fs],
            &[(
                burn_backend::Shape::new([q.dims()[0], q.dims()[1], q.dims()[2], v.dims()[3]]),
                DType::F32,
            )],
            std::sync::Arc::new(move |desc, h| {
                let ([q, k, v, mask, bias, sink], [out]) = desc.as_fixed::<6, 1>();
                type T4 = Tensor<crate::TtBackend, 4>;
                let mut g = |t| {
                    T4::from_primitive(TensorPrimitive::Float(
                        h.get_float_tensor::<crate::TtBackend>(t),
                    ))
                };
                let (q, k, v, bias, sink) = (g(q), g(k), g(v), g(bias), g(sink));
                let mask = Tensor::<crate::TtBackend, 4, Bool>::from_primitive(
                    h.get_bool_tensor::<crate::TtBackend>(mask),
                );
                let y = attention_sinks(&q, &k, &v, &mask, &bias, &sink, scale)
                    .unwrap_or_else(|| attention_sinks_folded(q, k, v, mask, bias, sink, scale));
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float attention")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        return cast(Tensor::<crate::Tt, 4>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let f = |t: &Tensor<B, 4>| -> Option<TtTensor> {
        let t: Tensor<crate::TtBackend, 4> = cast(t.clone())?;
        match t.into_primitive() {
            TensorPrimitive::Float(x) => Some(x),
            _ => None,
        }
    };
    let (tq, tk, tv, tb, ts) = (f(q)?, f(k)?, f(v)?, f(bias)?, f(sink)?);
    let tm: Tensor<crate::TtBackend, 4, Bool> = cast(mask.clone())?;
    let tm = tm.into_primitive();
    if !crate::server::supports_dram(tq.device) {
        return None;
    }
    let _op = crate::report::enter("attention/sinks", true);
    let out = module::attention_sinks_rows(&tq, &tk, &tv, &tm, &tb, &ts, scale)?;
    crate::report::made(true);
    cast(Tensor::<crate::TtBackend, 4>::from_primitive(
        TensorPrimitive::Float(out),
    ))
}

/// [`attention_sinks`]' composition over its folded rows (`q` `[b, h, m, d]` against `k`/`v`
/// `[b, h, l, _]`, each key/value head's query rows its own): the same ops a model writes over
/// its query heads, each row's arithmetic the same (a product's output row is its query row's
/// alone; the reductions are a row's), the keys and values widened to F32.
pub fn attention_sinks_folded<B: burn_backend::Backend>(
    q: burn_tensor::Tensor<B, 4>,
    k: burn_tensor::Tensor<B, 4>,
    v: burn_tensor::Tensor<B, 4>,
    mask: burn_tensor::Tensor<B, 4, burn_tensor::Bool>,
    bias: burn_tensor::Tensor<B, 4>,
    sink: burn_tensor::Tensor<B, 4>,
    scale: f64,
) -> burn_tensor::Tensor<B, 4> {
    let [b, h, m, _] = q.dims();
    let l = k.dims()[2];
    let (k, v) = (k.cast(DType::F32), v.cast(DType::F32));
    let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale) + bias;
    let scores = scores.mask_fill(mask.expand([b, h, m, l]), f32::NEG_INFINITY);
    let top = scores.clone().max_dim(3).max_pair(sink.clone());
    let e = (scores - top.clone().expand([b, h, m, l])).exp();
    let denom = e.clone().sum_dim(3) + (sink - top).exp();
    (e / denom.expand([b, h, m, l])).matmul(v)
}

/// The most blocks [`attention_partials`]' one op reads where the card chooses them (`blocks`: an
/// index's registers, `0..32`): more are composed ([`ATTENTION_COMPOSED`]), and said so
/// ([`fallback_named`]). Every block in order (no `blocks`) has no such limit.
pub const ATTENTION_MAX_BLOCKS: usize = 32;

/// The report's, a capture's and the profile's name for the jobs of [`attention_partials`]'
/// composition run in its place on `Tt` (`docs/guide/attention.md`): every op of the
/// composed path is charged to it, not to its own Burn op.
pub const ATTENTION_COMPOSED: &str = "attention/partials composed";

/// How many distinct refusals [`fallback_named`] has reported.
static FALLBACKS_NAMED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// Say once (on standard error, `burn-tt:`) why [`attention_partials`]' one op refused a shape it
/// otherwise takes: a limit of the op, not a choice, so the composed path that runs instead is
/// slower without anything else saying so. Each distinct reason and shape is said once.
fn fallback_named(why: String) {
    let mut named = FALLBACKS_NAMED.lock().unwrap_or_else(|e| e.into_inner());
    if !named.contains(&why) {
        eprintln!(
            "burn-tt: attention as one op refused: {why}; composing it ({ATTENTION_COMPOSED})"
        );
        named.push(why);
    }
}

/// Every refusal [`fallback_named`] has reported, in order. Dev-facing, for gates.
#[doc(hidden)]
pub fn attention_fallbacks_named() -> Vec<String> {
    FALLBACKS_NAMED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// A flash-style attention's block part (`tt_models::attention_sinks::attention_sinks_flash`) as
/// one op on the card (`module::attention_partials_rows`), bit for bit its composition
/// ([`attention_partials_folded`]): `q` `[b, kv, m, d]` (a key/value head's `m = groups t` query rows
/// folded), `k`/`v` `[b, kv, l, d]`/`[b, kv, l, dv]` (F32, or BF16 read as they lie), `mask`
/// `[1, 1, 1, l]` (one row for every row), `[1, 1, t, l]` (each head's row `r` its row `r`, a
/// chunk's causal ends) or `[1, 1, m, l]` (every folded row its own, the same for every key/value
/// head), `bias` `[b, kv, m, l]`, blocks of `lb` keys. With `blocks` (`[1, nb]`, I32), the blocks
/// the card chooses: block `j` is `k`'s and `v`'s block `blocks[j]` (`0..l / lb`), and `mask` and
/// `bias` are `nb lb` columns wide, block `j`'s at `j lb` (a sliding layer's window). The result
/// `[o_b, m_b, l_b]`, each `[b kv groups, nb, t, _]` (`nb = l / lb` without `blocks`). `None` on
/// another backend or with attention as one op turned off:
/// the caller composes. In `Tt`'s fusion stream one custom op, its composition where the card's op
/// does not take the layouts it finds.
#[allow(clippy::too_many_arguments)]
pub fn attention_partials<B: burn_backend::Backend>(
    q: &burn_tensor::Tensor<B, 4>,
    k: &burn_tensor::Tensor<B, 4>,
    v: &burn_tensor::Tensor<B, 4>,
    mask: &burn_tensor::Tensor<B, 4, burn_tensor::Bool>,
    bias: &burn_tensor::Tensor<B, 4>,
    blocks: Option<&burn_tensor::Tensor<B, 2, burn_tensor::Int>>,
    scale: f64,
    lb: usize,
    t: usize,
) -> Option<[burn_tensor::Tensor<B, 4>; 3]> {
    use burn_tensor::{Bool, Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    if !ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let [b, kv, m, _] = q.dims();
    let [l, dv] = [k.dims()[2], v.dims()[3]];
    if t == 0 || m % t != 0 || lb == 0 || l % lb != 0 {
        return None;
    }
    let nb = blocks.map_or(l / lb, |x| x.dims()[1]);
    if blocks.is_some_and(|x| x.dims()[0] != 1 || nb == 0) {
        return None;
    }
    let shapes = |cols: usize| burn_backend::Shape::new([b * kv * (m / t), nb, t, cols]);
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let f = |x: &Tensor<B, 4>| -> Option<burn_fusion::FusionTensor<crate::fusion::TtFusionRuntime>> {
            let x: Tensor<crate::Tt, 4> = cast(x.clone())?;
            match x.into_primitive() {
                TensorPrimitive::Float(x) => Some(x),
                _ => None,
            }
        };
        let (fq, fk, fv, fb) = (f(q)?, f(k)?, f(v)?, f(bias)?);
        let fm: Tensor<crate::Tt, 4, Bool> = cast(mask.clone())?;
        let mut inputs = vec![fq, fk, fv, fm.into_primitive(), fb];
        if let Some(x) = blocks {
            let x: Tensor<crate::Tt, 2, Int> = cast(x.clone())?;
            inputs.push(x.into_primitive());
        }
        let indexed = blocks.is_some();
        let outs = crate::fusion::custom::register(
            "burn-tt:attention_partials",
            inputs,
            &[
                (shapes(dv), DType::F32),
                (shapes(1), DType::F32),
                (shapes(1), DType::F32),
            ],
            std::sync::Arc::new(move |desc, h| {
                let (ins, outs) = (&desc.inputs, &desc.outputs);
                let [q, k, v, mask, bias] = [&ins[0], &ins[1], &ins[2], &ins[3], &ins[4]];
                let ix = indexed.then(|| {
                    Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                        h.get_int_tensor::<crate::TtBackend>(&ins[5]),
                    )
                });
                type T4 = Tensor<crate::TtBackend, 4>;
                let mut g = |x| {
                    T4::from_primitive(TensorPrimitive::Float(
                        h.get_float_tensor::<crate::TtBackend>(x),
                    ))
                };
                let (q, k, v, bias) = (g(q), g(k), g(v), g(bias));
                let mask = Tensor::<crate::TtBackend, 4, Bool>::from_primitive(
                    h.get_bool_tensor::<crate::TtBackend>(mask),
                );
                let ys = attention_partials(&q, &k, &v, &mask, &bias, ix.as_ref(), scale, lb, t)
                    .unwrap_or_else(|| {
                        let _charged = crate::report::charge(ATTENTION_COMPOSED);
                        attention_partials_folded(q, k, v, mask, bias, ix, scale, lb, t)
                    });
                for (y, out) in ys.into_iter().zip(outs) {
                    let TensorPrimitive::Float(y) = y.into_primitive() else {
                        unreachable!("a float partial")
                    };
                    h.register_float_tensor::<crate::TtBackend>(&out.id, y);
                }
            }),
        );
        let mut outs = outs.into_iter().map(|x| {
            cast::<_, Tensor<B, 4>>(Tensor::<crate::Tt, 4>::from_primitive(
                TensorPrimitive::Float(x),
            ))
        });
        return Some([outs.next()??, outs.next()??, outs.next()??]);
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let f = |x: &Tensor<B, 4>| -> Option<TtTensor> {
        let x: Tensor<crate::TtBackend, 4> = cast(x.clone())?;
        match x.into_primitive() {
            TensorPrimitive::Float(x) => Some(x),
            _ => None,
        }
    };
    let (tq, tk, tv, tb) = (f(q)?, f(k)?, f(v)?, f(bias)?);
    let tm: Tensor<crate::TtBackend, 4, Bool> = cast(mask.clone())?;
    let ti = match blocks {
        Some(x) => Some(cast::<_, Tensor<crate::TtBackend, 2, Int>>(x.clone())?.into_primitive()),
        None => None,
    };
    if !crate::server::supports_dram(tq.device) {
        return None;
    }
    let _op = crate::report::enter("attention/partials", true);
    let ys = module::attention_partials_rows(
        &tq,
        &tk,
        &tv,
        &tm.into_primitive(),
        &tb,
        ti.as_ref(),
        scale,
        lb,
        t,
    )?;
    crate::report::made(true);
    let [o, mm, ll] = ys.map(|y| {
        cast::<_, Tensor<B, 4>>(Tensor::<crate::TtBackend, 4>::from_primitive(
            TensorPrimitive::Float(y),
        ))
    });
    Some([o?, mm?, ll?])
}

/// A flash-style attention's whole rows as one op on the card (`module::attention_online_rows`,
/// `tt_kernels::attention::attention_online`): `q` `[b, kv, m, d]` (a key/value head's
/// `m = groups t` query rows folded, `t` whole tile rows), `k`/`v` `[b, kv, l, d]`/`[b, kv, l, dv]`
/// (F32, or BF16 read as they lie), `mask` `[1, 1, 1, l]` (one row for every row) or `[1, 1, t, l]`
/// (each head's row `r` its row `r`, a chunk's causal ends), blocks of `lb` keys:
/// `softmax(q k^T scale, masked) v`, `[b, kv, m, dv]`, its blocks combined as they come (a running
/// maximum and sum, `tt_kernels::attention::Softmax::Online`). The performance contract's: not
/// bit for bit [`attention_online_folded`], within the bound its gate derives. `None` on another
/// backend, with attention as one op turned off, or where the card's op does not take the shapes:
/// the caller composes. In `Tt`'s fusion stream one custom op, its composition where the card's op
/// does not take the layouts it finds.
pub fn attention_online<B: burn_backend::Backend>(
    q: &burn_tensor::Tensor<B, 4>,
    k: &burn_tensor::Tensor<B, 4>,
    v: &burn_tensor::Tensor<B, 4>,
    mask: &burn_tensor::Tensor<B, 4, burn_tensor::Bool>,
    scale: f64,
    lb: usize,
    t: usize,
) -> Option<burn_tensor::Tensor<B, 4>> {
    use burn_tensor::{Bool, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    if !ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let [b, kv, m, _] = q.dims();
    let [l, dv] = [k.dims()[2], v.dims()[3]];
    let rows = mask.dims()[2];
    if t == 0 || t % 32 != 0 || m % t != 0 || lb == 0 || l % lb != 0 || ![1, t].contains(&rows) {
        fallback_named(format!(
            "online attention: {t} rows a head, blocks of {lb}, a mask of {rows} rows, queries {:?}, keys {:?}",
            q.dims(),
            k.dims()
        ));
        return None;
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let dev: &dyn Any = &q.device();
        let caller_numerics = dev
            .downcast_ref::<crate::TtDevice>()
            .and_then(|&d| crate::numerics::numerics(d).ok())
            .unwrap_or(crate::Numerics::Reference);
        let f = |x: &Tensor<B, 4>| -> Option<burn_fusion::FusionTensor<crate::fusion::TtFusionRuntime>> {
            let x: Tensor<crate::Tt, 4> = cast(x.clone())?;
            match x.into_primitive() {
                TensorPrimitive::Float(x) => Some(x),
                _ => None,
            }
        };
        let (fq, fk, fv) = (f(q)?, f(k)?, f(v)?);
        let fm: Tensor<crate::Tt, 4, Bool> = cast(mask.clone())?;
        let outs = crate::fusion::custom::register(
            "burn-tt:attention_online",
            vec![fq, fk, fv, fm.into_primitive()],
            &[(burn_backend::Shape::new([b, kv, m, dv]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let (ins, outs) = (&desc.inputs, &desc.outputs);
                type T4 = Tensor<crate::TtBackend, 4>;
                let mut g = |x| {
                    T4::from_primitive(TensorPrimitive::Float(
                        h.get_float_tensor::<crate::TtBackend>(x),
                    ))
                };
                let (q, k, v) = (g(&ins[0]), g(&ins[1]), g(&ins[2]));
                let mask = Tensor::<crate::TtBackend, 4, Bool>::from_primitive(
                    h.get_bool_tensor::<crate::TtBackend>(&ins[3]),
                );
                let y = crate::numerics::with_numerics(caller_numerics, || {
                    attention_online(&q, &k, &v, &mask, scale, lb, t).unwrap_or_else(|| {
                        let _charged = crate::report::charge(ATTENTION_COMPOSED);
                        attention_online_folded(q, k, v, mask, scale, t)
                    })
                });
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float attention")
                };
                h.register_float_tensor::<crate::TtBackend>(&outs[0].id, y);
            }),
        );
        return cast::<_, Tensor<B, 4>>(Tensor::<crate::Tt, 4>::from_primitive(
            TensorPrimitive::Float(outs.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let f = |x: &Tensor<B, 4>| -> Option<TtTensor> {
        let x: Tensor<crate::TtBackend, 4> = cast(x.clone())?;
        match x.into_primitive() {
            TensorPrimitive::Float(x) => Some(x),
            _ => None,
        }
    };
    let (tq, tk, tv) = (f(q)?, f(k)?, f(v)?);
    let tm: Tensor<crate::TtBackend, 4, Bool> = cast(mask.clone())?;
    if !crate::server::supports_dram(tq.device) {
        return None;
    }
    let _op = crate::report::enter("attention/online", true);
    let y = module::attention_online_rows(&tq, &tk, &tv, &tm.into_primitive(), scale, lb, t)?;
    crate::report::made(true);
    cast::<_, Tensor<B, 4>>(Tensor::<crate::TtBackend, 4>::from_primitive(
        TensorPrimitive::Float(y),
    ))
}

/// [`attention_online`]'s composition: each query head's `t` rows against the mask's (one row, or
/// row `r` its row `r`), the row's maximum clamped below at `-f32::MAX`, `exp(s - m)`, its sum
/// clamped below at `f32::MIN_POSITIVE`, the product with the values over the sum (the keys and
/// values widened to F32). Its rounding is not the op's: the op sums its blocks as they come.
pub fn attention_online_folded<B: burn_backend::Backend>(
    q: burn_tensor::Tensor<B, 4>,
    k: burn_tensor::Tensor<B, 4>,
    v: burn_tensor::Tensor<B, 4>,
    mask: burn_tensor::Tensor<B, 4, burn_tensor::Bool>,
    scale: f64,
    t: usize,
) -> burn_tensor::Tensor<B, 4> {
    let [b, kv, m, _] = q.dims();
    let [l, dv] = [k.dims()[2], v.dims()[3]];
    let groups = m / t;
    let s = q
        .matmul(k.cast(DType::F32).swap_dims(2, 3))
        .mul_scalar(scale)
        .reshape([b, kv * groups, t, l]);
    let s = s
        .mask_fill(mask.expand([b, kv * groups, t, l]), f32::NEG_INFINITY)
        .reshape([b, kv, m, l]);
    let mx = s.clone().max_dim(3).clamp_min(-f32::MAX);
    let p = (s - mx.expand([b, kv, m, l])).exp();
    let sum = p.clone().sum_dim(3).clamp_min(f32::MIN_POSITIVE);
    p.matmul(v.cast(DType::F32)) / sum.expand([b, kv, m, dv])
}

/// Keys and values an [`attention_bounded`] reads: a cache's, or a chunk's own.
#[derive(Clone, Debug)]
pub struct BoundedKeys<B: burn_backend::Backend> {
    /// `[b, kv, l, d]` and `[b, kv, l, dv]`, F32 or BF16.
    pub k: burn_tensor::Tensor<B, 4>,
    pub v: burn_tensor::Tensor<B, 4>,
    /// Added to the scores before the scale, of the keys' dtype: zero for a key seen and
    /// [`BOUNDED_MASKED`] for one that is not. `None`: every key is seen.
    pub bias: Option<BoundedBias<B>>,
}

/// The bias of an [`attention_bounded`]'s keys, a row a key.
#[derive(Clone, Debug)]
pub enum BoundedBias<B: burn_backend::Backend> {
    /// `[l, 1]`: every query alike.
    Shared(burn_tensor::Tensor<B, 2>),
    /// `[l, t]`: column `r` each head's row `r`.
    Position(burn_tensor::Tensor<B, 2>),
    /// `[l, b]`: column `s` every query of sequence `s`.
    Sequence(burn_tensor::Tensor<B, 2>),
    /// `[l, 32 b]`: column `32 s + r` row `r` of every tile of sequence `s`'s queries.
    Tile(burn_tensor::Tensor<B, 2>),
}

impl<B: burn_backend::Backend> BoundedBias<B> {
    fn tensor(&self) -> &burn_tensor::Tensor<B, 2> {
        match self {
            Self::Shared(x) | Self::Position(x) | Self::Sequence(x) | Self::Tile(x) => x,
        }
    }
}

/// Which [`BoundedBias`] a tensor is.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum BiasKind {
    Shared,
    Position,
    Sequence,
    Tile,
}

impl BiasKind {
    fn of<B: burn_backend::Backend>(bias: &BoundedBias<B>) -> Self {
        match bias {
            BoundedBias::Shared(_) => Self::Shared,
            BoundedBias::Position(_) => Self::Position,
            BoundedBias::Sequence(_) => Self::Sequence,
            BoundedBias::Tile(_) => Self::Tile,
        }
    }

    #[cfg(feature = "fusion")]
    fn over<B: burn_backend::Backend>(self, x: burn_tensor::Tensor<B, 2>) -> BoundedBias<B> {
        match self {
            Self::Shared => BoundedBias::Shared(x),
            Self::Position => BoundedBias::Position(x),
            Self::Sequence => BoundedBias::Sequence(x),
            Self::Tile => BoundedBias::Tile(x),
        }
    }

    /// Its columns for `b` sequences of `t` positions.
    fn cols(self, [b, t]: [usize; 2]) -> usize {
        match self {
            Self::Shared => 1,
            Self::Position => t,
            Self::Sequence => b,
            Self::Tile => 32 * b,
        }
    }
}

/// The bias of a key a query does not see.
pub const BOUNDED_MASKED: f32 = tt_kernels::attention_bounded::MASKED;

/// Attention over many positions for a head whose scores are bounded, one kernel a block of keys
/// (`tt_kernels::attention_bounded`): `q` `[b, h, t, d]`, `t` whole tile rows, each key/value
/// head's `h / kv` query heads together, against the keys of every segment: `softmax((q k^T + bias)
/// scale) v`, `[b, h, t, dv]`. On the card the queries are read where they lie if each head's are
/// whole tiles of a buffer (a projection's columns), and the result lies as a projection reads it,
/// a position's heads along one row.
///
/// **The caller answers for the bound**: `|q k^T scale| <=` [`tt_kernels::attention_bounded::MAX_SCORE`]
/// for every query and key (normed ones, say), and every query sees a key. The performance
/// contract's. `None` on another backend, under the reference contract, or where the card's op
/// does not take the shapes (named, `attention_fallbacks_named`): the caller composes. In `Tt`'s
/// fusion stream one custom op.
pub fn attention_bounded<B: burn_backend::Backend>(
    q: &burn_tensor::Tensor<B, 4>,
    segments: &[BoundedKeys<B>],
    scale: f64,
) -> Option<burn_tensor::Tensor<B, 4>> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    if !ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed) || segments.is_empty() {
        return None;
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        type Fused = burn_fusion::FusionTensor<crate::fusion::TtFusionRuntime>;
        fn fused<B: burn_backend::Backend, const D: usize>(x: &Tensor<B, D>) -> Option<Fused> {
            let x: Tensor<crate::Tt, D> = cast(x.clone())?;
            match x.into_primitive() {
                TensorPrimitive::Float(x) => Some(x),
                _ => None,
            }
        }
        let dev: &dyn Any = &q.device();
        let numerics = dev
            .downcast_ref::<crate::TtDevice>()
            .and_then(|&d| crate::numerics::numerics(d).ok())
            .unwrap_or(crate::Numerics::Reference);
        if numerics != crate::Numerics::Performance {
            return None;
        }
        let [b, h, t, _] = q.dims();
        let dv = segments[0].v.dims()[3];
        let mut inputs = vec![fused(q)?];
        for s in segments {
            inputs.extend([fused(&s.k)?, fused(&s.v)?]);
            if let Some(bias) = &s.bias {
                inputs.push(fused(bias.tensor())?);
            }
        }
        let kinds: Vec<Option<BiasKind>> = segments
            .iter()
            .map(|s| s.bias.as_ref().map(BiasKind::of))
            .collect();
        let outs = crate::fusion::custom::register(
            "burn-tt:attention_bounded",
            inputs,
            &[(burn_backend::Shape::new([b, h, t, dv]), DType::F32)],
            std::sync::Arc::new(move |desc, handles| {
                let mut ins = desc.inputs.iter();
                let mut next = || {
                    let x = ins.next().expect("an operand a declared input");
                    TensorPrimitive::Float(handles.get_float_tensor::<crate::TtBackend>(x))
                };
                let q = Tensor::from_primitive(next());
                let segments: Vec<BoundedKeys<crate::TtBackend>> = kinds
                    .iter()
                    .map(|kind| BoundedKeys {
                        k: Tensor::from_primitive(next()),
                        v: Tensor::from_primitive(next()),
                        bias: kind.map(|kind| kind.over(Tensor::from_primitive(next()))),
                    })
                    .collect();
                let y = crate::numerics::with_numerics(numerics, || {
                    attention_bounded(&q, &segments, scale).unwrap_or_else(|| {
                        let _charged = crate::report::charge(ATTENTION_COMPOSED);
                        attention_bounded_folded(q, &segments, scale)
                    })
                });
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float attention")
                };
                handles.register_float_tensor::<crate::TtBackend>(&desc.outputs[0].id, y);
            }),
        );
        return cast::<_, Tensor<B, 4>>(Tensor::<crate::Tt, 4>::from_primitive(
            TensorPrimitive::Float(outs.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    fn native<B: burn_backend::Backend, const D: usize>(x: &Tensor<B, D>) -> Option<TtTensor> {
        let x: Tensor<crate::TtBackend, D> = cast(x.clone())?;
        match x.into_primitive() {
            TensorPrimitive::Float(x) => Some(x),
            _ => None,
        }
    }
    let tq = native(q)?;
    if !crate::server::supports_dram(tq.device) {
        return None;
    }
    let segments = segments
        .iter()
        .map(|s| {
            let bias = match &s.bias {
                Some(b) => Some((native(b.tensor())?, BiasKind::of(b))),
                None => None,
            };
            Some((native(&s.k)?, native(&s.v)?, bias))
        })
        .collect::<Option<Vec<_>>>()?;
    let _op = crate::report::enter("attention/bounded", true);
    let y = module::attention_bounded_rows(&tq, &segments, scale)?;
    crate::report::made(true);
    cast::<_, Tensor<B, 4>>(Tensor::<crate::TtBackend, 4>::from_primitive(
        TensorPrimitive::Float(y),
    ))
}

/// Whether [`attention_bounded`] is an op of `device`'s: a `burn-tt` device with GDDR execution
/// under the performance contract (a trace's capture included). What a caller asks before it makes
/// the biases.
pub fn attention_bounded_on<B: burn_backend::Backend>(device: &B::Device) -> bool {
    let device: &dyn std::any::Any = device;
    ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed)
        && device
            .downcast_ref::<crate::TtDevice>()
            .is_some_and(|&d| crate::server::supports_dram(d) && crate::numerics::reorders(d))
}

/// [`attention_bounded`]'s composition, whose rounding is not the op's: the segments' keys end to
/// end, a softmax over the biased scores, the product with the values (all widened to F32).
pub fn attention_bounded_folded<B: burn_backend::Backend>(
    q: burn_tensor::Tensor<B, 4>,
    segments: &[BoundedKeys<B>],
    scale: f64,
) -> burn_tensor::Tensor<B, 4> {
    use burn_tensor::Tensor;
    let [b, h, t, d] = q.dims();
    let kv = segments[0].k.dims()[1];
    let m = h / kv * t;
    let q = q.reshape([b, kv, m, d]);
    let scores = segments.iter().map(|s| {
        let l = s.k.dims()[2];
        let y = q
            .clone()
            .matmul(s.k.clone().cast(DType::F32).swap_dims(2, 3));
        match &s.bias {
            None => y,
            Some(bias) => {
                let columns = bias.tensor().clone().cast(DType::F32).swap_dims(0, 1);
                let bias = match bias {
                    BoundedBias::Shared(_) => columns.reshape([1, 1, 1, l]),
                    BoundedBias::Position(_) => columns.reshape([1, 1, t, l]),
                    BoundedBias::Sequence(_) => columns.reshape([b, 1, 1, l]),
                    BoundedBias::Tile(_) => {
                        columns.reshape([b, 1, 32, l]).repeat_dim(2, t.div_ceil(32))
                    }
                };
                let y = y.reshape([b, h, t, l]) + bias;
                y.reshape([b, kv, m, l])
            }
        }
    });
    let s = Tensor::cat(scores.collect(), 3).mul_scalar(scale);
    let v = segments.iter().map(|s| s.v.clone().cast(DType::F32));
    let v = Tensor::cat(v.collect(), 2);
    burn_tensor::activation::softmax(s, 3)
        .matmul(v)
        .reshape([b as i32, h as i32, t as i32, -1])
}

/// [`attention_partials`]' composition over its folded rows, the block part of
/// `tt_models::attention_sinks::attention_sinks_flash` row for row: each row's scores over each
/// block, its maximum clamped below at `-f32::MAX`, `exp(s - m_b)`, their sum and their product
/// with the block's values (the keys and values widened to F32). With `blocks`, the keys and
/// values are first those blocks' rows, in order.
#[allow(clippy::too_many_arguments)]
pub fn attention_partials_folded<B: burn_backend::Backend>(
    q: burn_tensor::Tensor<B, 4>,
    k: burn_tensor::Tensor<B, 4>,
    v: burn_tensor::Tensor<B, 4>,
    mask: burn_tensor::Tensor<B, 4, burn_tensor::Bool>,
    bias: burn_tensor::Tensor<B, 4>,
    blocks: Option<burn_tensor::Tensor<B, 2, burn_tensor::Int>>,
    scale: f64,
    lb: usize,
    t: usize,
) -> [burn_tensor::Tensor<B, 4>; 3] {
    let (k, v) = match blocks {
        Some(ix) => {
            let nb = ix.dims()[1];
            let device = ix.device();
            let at = ix.reshape([nb, 1]).mul_scalar(lb as i64).expand([nb, lb])
                + burn_tensor::Tensor::<B, 1, burn_tensor::Int>::arange(0..lb as i64, &device)
                    .reshape([1, lb])
                    .expand([nb, lb]);
            let at = at.reshape([nb * lb]);
            (k.select(2, at.clone()), v.select(2, at))
        }
        None => (k, v),
    };
    let [b, kv, m, _] = q.dims();
    let [l, dv] = [k.dims()[2], v.dims()[3]];
    let (nb, n, groups) = (l / lb, b * kv, m / t);
    // The scores masked as they lie (each query head's `t` rows against the mask's), then in
    // blocks, `[b kv, nb, groups t, lb]`.
    let s = q
        .matmul(k.cast(DType::F32).swap_dims(2, 3))
        .mul_scalar(scale)
        + bias;
    let s = if mask.dims()[2] == m && m > t {
        // Every folded row its own mask row.
        s.mask_fill(mask.expand([b, kv, m, l]), f32::NEG_INFINITY)
    } else {
        s.reshape([b, kv * groups, t, l])
            .mask_fill(mask.expand([b, kv * groups, t, l]), f32::NEG_INFINITY)
    };
    let s = s.reshape([n, m, nb, lb]).swap_dims(1, 2);
    let vb = v.cast(DType::F32).reshape([n, nb, lb, dv]);
    let mm = s.clone().max_dim(3).clamp_min(-f32::MAX);
    let p = (s - mm.clone().expand([n, nb, m, lb])).exp();
    let ll = p.clone().sum_dim(3);
    let o = p.matmul(vb);
    // `[b kv, nb, groups t, _]` -> `[b kv groups, nb, t, _]`.
    let unfold = |x: burn_tensor::Tensor<B, 4>, c: usize| {
        x.reshape([n, nb, groups, t * c])
            .swap_dims(1, 2)
            .reshape([n * groups, nb, t, c])
    };
    [unfold(o, dv), unfold(mm, 1), unfold(ll, 1)]
}

/// Whether attention for a few query rows a key/value head runs as one op
/// (`module::attention_rows`, `Session::attention_rows`); on unless turned off.
static ATTENTION_ROWS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Turn off (or back on) attention as one op for a decode step's rows, process-wide: off,
/// attention runs as its composition of products, scale, mask and softmax. For gates' and
/// benches' comparisons. Dev-facing.
#[doc(hidden)]
pub fn set_attention_rows(on: bool) {
    ATTENTION_ROWS.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Which rows take attention's softmax as one op. Stored as its `u8`
/// discriminant so the process-wide knob stays a lock-free atomic; the values
/// are the ones `TT_SOFTMAX_ROWS` has always used.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SoftmaxRows {
    Off = 0,
    On = 1,
    Auto = 2,
}

impl SoftmaxRows {
    fn from_stored(v: u8) -> Self {
        match v {
            0 => Self::Off,
            1 => Self::On,
            _ => Self::Auto,
        }
    }
}

/// When attention's scale, mask and softmax run as one op over each row of the scores
/// (`module::softmax_rows`, `Session::softmax_rows`): `Auto` by default, on rows
/// too long for one reduction run, where the composition's maximum and sum each stream the row
/// through GDDR again on a unit a tile row (`tensor::reduce_chunked`); `TT_SOFTMAX_ROWS=1` on
/// every row it takes, `0` never. On short rows the composition's own reductions read each row
/// once on every unit, and the one op measured slower there
/// (`docs/guide/attention.md`).
static SOFTMAX_ROWS: std::sync::LazyLock<std::sync::atomic::AtomicU8> =
    std::sync::LazyLock::new(|| {
        let when = match std::env::var("TT_SOFTMAX_ROWS").as_deref() {
            Ok("1") => SoftmaxRows::On,
            Ok("0") => SoftmaxRows::Off,
            _ => SoftmaxRows::Auto,
        };
        std::sync::atomic::AtomicU8::new(when as u8)
    });

/// Turn attention's softmax as one op on for every row it takes (`true`) or off (`false`),
/// process-wide: off, the scale and mask, the maximum, `SUB_EXP`, the sum and `DIV` run as their
/// own ops. For gates' and benches' comparisons; [`set_softmax_rows_auto`] restores the default.
/// Dev-facing.
#[doc(hidden)]
pub fn set_softmax_rows(on: bool) {
    let when = if on {
        SoftmaxRows::On
    } else {
        SoftmaxRows::Off
    };
    SOFTMAX_ROWS.store(when as u8, std::sync::atomic::Ordering::SeqCst);
}

/// Attention's softmax as one op on long rows only, the default ([`SOFTMAX_ROWS`]). Dev-facing.
#[doc(hidden)]
pub fn set_softmax_rows_auto() {
    SOFTMAX_ROWS.store(SoftmaxRows::Auto as u8, std::sync::atomic::Ordering::SeqCst);
}
/// Whether Burn's plain softmax over rows of at most `32 tt_kernels::tensor::SOFTMAX_SHORT_TILES`
/// columns runs as one op (`Session::softmax_short`: the maximum, `SUB_EXP`, the sum and `DIV` in
/// one job a tile row, its padding zeroed), eagerly ([`activation::softmax`]) and on `Tt`'s
/// fusion stream (`fusion::chain::SOFTMAX`): `docs/guide/kernel-fusion.md`.
/// Inkling 2 Mini -3.19% one card, -3.0% two. On; off only for gates ([`set_softmax_short`]).
static SOFTMAX_SHORT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// [`SOFTMAX_SHORT`]: whether a short-row plain softmax runs as one op.
pub fn softmax_short() -> bool {
    SOFTMAX_SHORT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Turn the short-row softmax as one op on or off, process-wide ([`SOFTMAX_SHORT`]). For gates'
/// and benches' A/B. Dev-facing.
#[doc(hidden)]
pub fn set_softmax_short(on: bool) {
    SOFTMAX_SHORT.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Whether a router's weights from its picks -- Burn's `x.gather(last, ids)`, its `sum_dim`, an
/// optional `add_scalar(eps)`, the division by that column and an optional `mul_scalar(scale)` --
/// run as one op on `Tt`'s fusion stream (`fusion::chain::PICK_NORMALIZE`,
/// `Session::pick_normalize`: the picks and the four kernels in one job a tile row):
/// `docs/guide/mixture-of-experts.md`. On; off only for gates' comparisons
/// ([`set_pick_normalize`]).
static PICK_NORMALIZE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// [`PICK_NORMALIZE`]: whether a router's picks and their normalisation run as one op.
pub fn pick_normalize() -> bool {
    PICK_NORMALIZE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Turn a router's picks and their normalisation as one op on or off, process-wide
/// ([`PICK_NORMALIZE`]). For gates' and benches' A/B. Dev-facing.
#[doc(hidden)]
pub fn set_pick_normalize(on: bool) {
    PICK_NORMALIZE.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// `x.gather(last, ids)` normalised as a router does, as one op (`Session::pick_normalize`):
/// `p / (sum_last(p) + eps) * scale`, `eps` and `scale` each applied only if given, bit for bit
/// the pick ([`pick_columns_native`]), the reduction, `ADD_SCALAR`, `DIV` by the column and
/// `MUL_SCALAR` as the separate ops run them. `None` where those would not run so: not plain F32
/// rows and I32 indices on a device that keeps tensors in GDDR, the element-wise ops in the
/// matrix mode, or a shape `tt_kernels::tensor::pick_normalize_fits` or the pick refuses. The
/// knob is not read here.
pub(crate) fn pick_normalize_native(
    x: &TtTensor,
    ids: &TtTensor,
    eps: Option<f32>,
    scale: Option<f32>,
) -> Option<TtTensor> {
    let shape = x.shape().to_vec();
    let (&cols, lead) = shape.split_last()?;
    let rows: usize = lead.iter().product();
    let picked = ids.shape().to_vec();
    let k = *picked.last()?;
    if picked.len() != shape.len()
        || picked[..picked.len() - 1] != *lead
        || rows == 0
        || cols == 0
        || x.dtype() != DType::F32
        || ids.dtype() != DType::I32
        || x.device != ids.device
        || !x.is_storable()
        || !crate::server::supports_dram(x.device)
        || matches!(
            crate::server::elementwise_mode(x.device),
            crate::ElementwiseMode::Matrix { .. }
        )
        || !tt_kernels::index::picks_fit(rows, cols, k)
        || !tt_kernels::tensor::pick_normalize_fits(rows, cols, k)
    {
        return None;
    }
    let (table, index) = (plain_dram(x), plain_dram(ids));
    let words = |d: &crate::tensor::DramRef| d.buffer.storage == crate::storage::StorageFormat::F32;
    if !words(&table)
        || !words(&index)
        || [table.buffer.rows, table.buffer.cols] != [rows, cols]
        || [index.buffer.rows, index.buffer.cols] != [rows, k]
    {
        return None;
    }
    let (id, dims) =
        crate::server::pick_normalize(x.device, table.buffer.id, index.buffer.id, eps, scale);
    Some(device_result_shaped(
        x.device,
        id,
        dims,
        picked.into(),
        DType::F32,
    ))
}

/// Whether a router runs joined (`docs/guide/mixture-of-experts.md`,
/// "The router"): its scores -- `(x * w).sum_dim(0)`, `x` a column -- as one
/// op on `Tt`'s fusion stream (`fusion::chain::SUM_PRODUCTS`, `Session::sum_products_rows`), and
/// its top-k with the pick normalised as one ([`top_k_pick_normalize`]). On; off only for gates'
/// comparisons ([`set_route_joined`]).
static ROUTE_JOINED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// [`ROUTE_JOINED`]: whether a router runs joined.
pub fn route_joined() -> bool {
    ROUTE_JOINED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Turn a router's joined ops on or off, process-wide ([`ROUTE_JOINED`]). For gates' and benches'
/// A/B. Dev-facing.
#[doc(hidden)]
pub fn set_route_joined(on: bool) {
    ROUTE_JOINED.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// `(x * w).sum_dim(0)`, `x` a `[rows, 1]` column broadcast across `w` `[rows, cols]`, as one op
/// (`Session::sum_products_rows`): bit for bit `float_mul` then `float_sum_dim(0)` as the
/// separate ops run them on plain F32 in the SFPU mode, the product never written. `None` where
/// those would not run so (not plain F32 on a device that keeps tensors in GDDR, the matrix
/// mode), or where `tt_kernels::tensor::sum_products_fits` refuses the shape.
pub(crate) fn sum_products_native(x: &TtTensor, w: &TtTensor) -> Option<TtTensor> {
    let (xs, ws) = (x.shape().to_vec(), w.shape().to_vec());
    let plain = |t: &TtTensor| {
        t.dtype() == DType::F32
            && t.storage_format() == crate::storage::StorageFormat::F32
            && t.is_storable()
    };
    if xs.len() != 2
        || ws.len() != 2
        || xs != [ws[0], 1]
        || ws[1] < 2
        || x.device != w.device
        || !plain(x)
        || !plain(w)
        || !crate::server::supports_dram(x.device)
        || !matches!(
            crate::server::elementwise_mode(x.device),
            crate::ElementwiseMode::Sfpu
        )
        || !tt_kernels::tensor::sum_products_fits(ws[0], ws[1])
    {
        return None;
    }
    // Held until the op is queued: a transposed view's copy is freed when dropped.
    let (dx, dw) = (plain_dram(x), plain_dram(w));
    if [dx.buffer.rows, dx.buffer.cols] != [ws[0], 1]
        || [dw.buffer.rows, dw.buffer.cols] != [ws[0], ws[1]]
    {
        return None;
    }
    let (id, dims) = crate::server::sum_products(x.device, dw.buffer.id, dx.buffer.id);
    drop((dx, dw));
    Some(device_result_shaped(
        x.device,
        id,
        dims,
        [1, ws[1]].into(),
        DType::F32,
    ))
}

/// Each row of `x` (`[t, h]`, F32) times `w` (`[h, e]`, F32), summed over `h`, `[t, e]` F32: a
/// router's logits, `(x.narrow(0, i, 1).reshape([h, 1]) * w).sum_dim(0)` for every row `i` as
/// one op on the card (`Session::sum_products_columns`, `docs/guide/mixture-of-experts.md`) where that
/// composition runs as `float_mul` then `float_sum_dim(0)` on plain F32: each sum bit for bit the
/// composition's (each product rounded once, the rows added in order from `+0.0`), the products
/// never written. `x` is transposed once (its rows the op's columns), the `t` rows' sums are rows
/// `32 i` of the op's result, selected back to `[t, e]`. `None` on another backend, with the
/// router's joined ops off ([`set_route_joined`]), or where the one op does not take the shape
/// (not F32, the matrix mode, `tt_kernels::tensor::sum_products_fits`): the caller composes.
pub fn row_products<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 2>,
    w: &burn_tensor::Tensor<B, 2>,
) -> Option<burn_tensor::Tensor<B, 2>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    // `TT_ROW_PRODUCTS=0`: off, for the Qwen4 loop's A/B only (deleted with its verdict).
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("TT_ROW_PRODUCTS").as_deref() == Ok("0")) {
        return None;
    }
    let ([t, h], [h2, e]) = (x.dims(), w.dims());
    if h != h2
        || t == 0
        || x.dtype() != DType::F32
        || w.dtype() != DType::F32
        || !route_joined()
        || !tt_kernels::tensor::sum_products_fits(h, e)
    {
        return None;
    }
    let rows = if t == 1 { 1 } else { 32 * t };
    let out: Tensor<B, 2> = 'out: {
        // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
        #[cfg(feature = "fusion")]
        if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
            type F = burn_fusion::FusionTensor<crate::fusion::TtFusionRuntime>;
            let prim = |t: &Tensor<B, 2>| -> Option<F> {
                let t: Tensor<crate::Tt, 2> = cast(t.clone())?;
                match t.into_primitive() {
                    TensorPrimitive::Float(x) => Some(x),
                    _ => None,
                }
            };
            let out = crate::fusion::custom::register(
                "burn-tt:row_products",
                vec![prim(x)?, prim(w)?],
                &[(burn_backend::Shape::new([rows, e]), DType::F32)],
                std::sync::Arc::new(move |desc, h| {
                    let ([x, w], [out]) = desc.as_fixed::<2, 1>();
                    let x = h.get_float_tensor::<crate::TtBackend>(x);
                    let w = h.get_float_tensor::<crate::TtBackend>(w);
                    let y = row_products_tt(&x, &w).unwrap_or_else(|| {
                        crate::unsupported::fail(
                            "row_products",
                            format_args!("{} by {}", context(&x), context(&w)),
                        )
                    });
                    h.register_float_tensor::<crate::TtBackend>(&out.id, y);
                }),
            );
            let y = Tensor::<crate::Tt, 2>::from_primitive(TensorPrimitive::Float(
                out.into_iter().next()?,
            ));
            break 'out cast(y)?;
        }
        if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
            return None;
        }
        let prim = |t: &Tensor<B, 2>| -> Option<TtTensor> {
            let t: Tensor<crate::TtBackend, 2> = cast(t.clone())?;
            match t.into_primitive() {
                TensorPrimitive::Float(x) => Some(x),
                _ => None,
            }
        };
        let y = row_products_tt(&prim(x)?, &prim(w)?)?;
        cast(Tensor::<crate::TtBackend, 2>::from_primitive(
            TensorPrimitive::Float(y),
        ))?
    };
    Some(match t {
        1 => out,
        _ => out.select(
            0,
            Tensor::<B, 1, Int>::arange_step(0..rows as i64, 32, &x.device()),
        ),
    })
}

/// [`row_products`] on `TtBackend`'s tensors: the op's result, `[1, e]` for one row, else
/// `[32 t, e]` (row `i`'s sums in row `32 i`). `None` where it does not apply (nothing queued).
pub(crate) fn row_products_tt(x: &TtTensor, w: &TtTensor) -> Option<TtTensor> {
    let (xs, ws) = (x.shape().to_vec(), w.shape().to_vec());
    let plain = |t: &TtTensor| {
        t.dtype() == DType::F32
            && t.storage_format() == crate::storage::StorageFormat::F32
            && t.is_storable()
    };
    if xs.len() != 2
        || ws.len() != 2
        || xs[1] != ws[0]
        || x.device != w.device
        || !plain(x)
        || !plain(w)
        || !crate::server::supports_dram(x.device)
        || !matches!(
            crate::server::elementwise_mode(x.device),
            crate::ElementwiseMode::Sfpu
        )
        || !tt_kernels::tensor::sum_products_fits(ws[0], ws[1])
    {
        return None;
    }
    let (t, h, e) = (xs[0], ws[0], ws[1]);
    // Charged from here on: `x`'s transpose is this op's copy.
    let _op = crate::report::enter("row_products", true);
    let xt = float::float_transpose(x.clone());
    // Held until the op is queued: a transposed view's copy is freed when dropped.
    let (dx, dw) = (plain_dram(&xt), plain_dram(w));
    if [dx.buffer.rows, dx.buffer.cols] != [h, t] || [dw.buffer.rows, dw.buffer.cols] != [h, e] {
        return None;
    }
    let (id, dims) = crate::server::sum_products(x.device, dw.buffer.id, dx.buffer.id);
    drop((dx, dw));
    crate::report::made(true);
    Some(device_result_shaped(
        x.device,
        id,
        dims,
        dims.into(),
        DType::F32,
    ))
}

pub use exact_matmul::set_chunk_products as set_exact_matmul_chunk_products;
mod index;
pub use index::{kv_write_fused, set_kv_write_fused};
pub(crate) mod delta_rule;
mod interpolate;
mod nhwc;
pub(crate) mod norm;
mod pool;
mod region;
pub(crate) mod rope;
pub(crate) mod rounded;
pub(crate) mod sandwich;
mod scan;
pub(crate) mod short_conv;
pub(crate) mod sigmoid;
mod sort;

pub mod module {
    pub use super::conv::{
        conv2d, conv2d_bias_backward, conv2d_weight_backward, conv2d_x_backward, conv3d,
        conv3d_bias_backward, conv3d_weight_backward, conv3d_x_backward, conv_transpose2d,
        conv_transpose2d_bias_backward, conv_transpose2d_weight_backward,
        conv_transpose2d_x_backward, conv_transpose3d, conv_transpose3d_bias_backward,
        conv_transpose3d_weight_backward, conv_transpose3d_x_backward, unfold4d,
    };
    pub use super::ctc::{ctc_loss, ctc_loss_backward, has_ctc_loss_backward};
    pub use super::deform_conv::{deform_conv2d, deform_conv2d_backward};
    pub use super::interpolate::{interpolate, interpolate_backward};
    pub use super::pool::{
        adaptive_avg_pool2d, adaptive_avg_pool2d_backward, avg_pool2d, avg_pool2d_backward,
        max_pool2d, max_pool2d_with_indices, max_pool2d_with_indices_backward,
    };
    use super::*;
    use burn_backend::Shape;

    /// Pinned Burn's attention ordering, with replayable causal geometry.
    /// BF16 inputs widen once; every intermediate remains F32 until the output.
    ///
    /// An F32 query over BF16 keys and values (a BF16 KV cache, [`crate::attention_wide`]) is
    /// computed over the keys' and values' exact values with an F32 result, bit for bit the
    /// attention of the widened keys and values: the products read them where they lie
    /// (`SrcRoute::Edges`), and they are widened only where no product does.
    pub fn attention(
        query: TtTensor,
        key: TtTensor,
        value: TtTensor,
        mask: Option<TtTensor>,
        attn_bias: Option<TtTensor>,
        options: burn_backend::ops::AttentionModuleOptions,
    ) -> TtTensor {
        let wide = query.dtype() == DType::F32
            && key.dtype() == DType::BF16
            && value.dtype() == DType::BF16;
        let dtype = match wide {
            true => DType::F32,
            false => float_compute_dtype(&[&query, &key, &value]),
        };
        let qs = query.shape().to_vec();
        let ks = key.shape().to_vec();
        let vs = value.shape().to_vec();
        assert!(
            qs.len() == 4 && ks.len() == 4 && vs.len() == 4,
            "attention requires rank four"
        );
        assert_eq!(qs[3], ks[3], "attention head dimensions differ");
        assert_eq!(ks[2], vs[2], "attention key/value sequence lengths differ");
        assert!(
            !qs.contains(&0) && !ks.contains(&0) && !vs.contains(&0),
            "attention requires nonempty inputs"
        );
        assert_eq!(query.device, key.device, "attention devices differ");
        assert_eq!(query.device, value.device, "attention devices differ");
        if let Some(cap) = options.softcap {
            assert!(cap > 0.0, "softcap must be positive");
        }
        let device = query.device;
        let scale = options.scale.unwrap_or_else(|| 1.0 / (qs[3] as f64).sqrt());
        // Each stage's jobs are charged to a part of `attention` of its own
        // (`report::part`), so a report says which of them the cost is.
        let part = crate::report::part;
        let (query, key, value) = match wide {
            true => (query, key, value),
            false => {
                let _part = part("attention/widen");
                (
                    float_compute_input(query),
                    float_compute_input(key),
                    float_compute_input(value),
                )
            }
        };
        if mask.is_none() && attn_bias.is_none() {
            if let Some(out) = padded_attention(&query, &key, &value, &options, scale) {
                let _part = part("attention/narrow");
                return cast_native(out, dtype);
            }
        }
        if let (Some(m), None, None, false) =
            (&mask, &attn_bias, options.softcap, options.is_causal)
        {
            if let Some(out) = {
                let _part = part("attention/rows");
                attention_rows(&query, &key, &value, m, scale)
            } {
                let _part = part("attention/narrow");
                return cast_native(out, dtype);
            }
        }
        let scores = {
            let _part = part("attention/qk");
            wide_product(query, float::float_transpose(key))
        };
        if let Some(mask) = &mask {
            assert_eq!(device, mask.device, "attention mask device differs");
        }
        // The caller's mask, then the causal one: with no softcap between them, the scale and the
        // first are one pass.
        let mut causal = options.is_causal.then(|| causal_mask(device, &qs, &ks));
        let mask = mask.or_else(|| causal.take());
        // One mask and nothing between the scale and the softmax: the scale, the mask and the
        // softmax as one op over each row, where it takes the shapes.
        if let (Some(m), None, None, None) = (&mask, options.softcap, &causal, &attn_bias) {
            let probabilities = {
                let _part = part("attention/softmax");
                softmax_rows(&scores, m, scale)
            };
            if let Some(probabilities) = probabilities {
                let out = {
                    let _part = part("attention/pv");
                    wide_product(probabilities, value)
                };
                let _part = part("attention/narrow");
                return cast_native(out, dtype);
            }
        }
        let (mut scores, mask) = match (mask, options.softcap) {
            (Some(mask), None) => {
                let _part = part("attention/scale");
                let scores = float::float_scale_mask_fill(
                    scores,
                    scale.into(),
                    mask,
                    f32::NEG_INFINITY.into(),
                );
                (scores, None)
            }
            (mask, softcap) => {
                let _part = part("attention/scale");
                let mut scores = float::float_mul_scalar(scores, scale.into());
                if let Some(cap) = softcap {
                    scores = float::float_mul_scalar(
                        float::float_tanh(float::float_div_scalar(scores, cap.into())),
                        cap.into(),
                    );
                }
                (scores, mask)
            }
        };
        let _part = part("attention/mask");
        for mask in [mask, causal].into_iter().flatten() {
            scores = float::float_mask_fill(scores, mask, f32::NEG_INFINITY.into());
        }
        if let Some(bias) = attn_bias {
            assert_eq!(device, bias.device, "attention bias device differs");
            assert_eq!(dtype, bias.dtype(), "attention bias dtype differs");
            scores = float::float_add(scores, float_compute_input(bias));
        }
        drop(_part);
        let probabilities = {
            let _part = part("attention/softmax");
            let max = float::reduce_clamp_min(
                scores.clone(),
                tt_kernels::sfpu::reduce::ReduceOp::Max,
                3,
                -f32::MAX,
            );
            let exp = float::float_sub_exp(scores, max);
            let sum = float::reduce_clamp_min(
                exp.clone(),
                tt_kernels::sfpu::reduce::ReduceOp::Sum,
                3,
                f32::MIN_POSITIVE,
            );
            float::float_div(exp, sum)
        };
        let out = {
            let _part = part("attention/pv");
            wide_product(probabilities, value)
        };
        let _part = part("attention/narrow");
        cast_native(out, dtype)
    }

    /// `a @ b` for an F32 `a` and a `b` of F32 or BF16 (attention's keys or values over a BF16
    /// cache): a BF16 `b` read as it lies by the batched product, else widened once (bit for bit
    /// the same product).
    fn wide_product(a: TtTensor, b: TtTensor) -> TtTensor {
        if b.dtype() != DType::BF16 {
            return float::float_matmul(a, b);
        }
        if let Some(t) = float::batched_matmul(&a, &b) {
            return t;
        }
        let b = {
            let _part = crate::report::part("attention/widen");
            cast_native(b, DType::F32)
        };
        float::float_matmul(a, b)
    }

    /// The bottom-right causal mask of `[b, h, sq, _]` queries over
    /// `[_, _, sk, _]` keys (`true` where a key is later than the query's
    /// position, offset by `sk - sq`), laid out as the scores are -- each
    /// `[sq, sk]` block repeated for every batch and head, so `mask_fill` needs
    /// no broadcast copy -- and kept for the attachment
    /// (`nhwc::cached_metadata`): a decode loop's prefill, and every layer of
    /// it, makes it once. Past a million elements only one block is kept and
    /// `mask_fill` broadcasts it.
    fn causal_mask(device: TtDevice, qs: &[usize], ks: &[usize]) -> TtTensor {
        const WHOLE: usize = 1 << 20;
        let [sq, sk] = [qs[2], ks[2]];
        let count = if qs[0] * qs[1] * sq * sk <= WHOLE {
            qs[0] * qs[1]
        } else {
            1
        };
        let shape = if count == 1 {
            [1, 1, sq, sk]
        } else {
            [qs[0], qs[1], sq, sk]
        };
        causal_blocks(device, count, [sq, sk], sq, shape.into())
    }

    /// `count` causal `[sq, sk]` blocks, each from a row `stride` past the
    /// last (rows past `sq` in a block unmasked), as a tensor of `shape`, kept
    /// for the attachment.
    fn causal_blocks(
        device: TtDevice,
        count: usize,
        [sq, sk]: [usize; 2],
        stride: usize,
        shape: Shape,
    ) -> TtTensor {
        let offset = sk as i128 - sq as i128;
        let block = move || {
            (0..stride).flat_map(move |r| {
                (0..sk).map(move |c| u32::from(r < sq && c as i128 > r as i128 + offset))
            })
        };
        let bool_dtype = burn_backend::get_device_settings::<TtBackend>(&device).bool_dtype;
        nhwc::cached_metadata(
            device,
            "attention causal mask",
            vec![count, sq, sk, stride],
            [count * stride, sk],
            shape,
            bool_dtype.into(),
            || (0..count).flat_map(|_| block()).collect(),
        )
    }

    /// Attention whose scores never leave the products' own tile rows: `Q K^T`
    /// leaves each head's `[m, sk]` block from a tile row of its own (a plain
    /// `[heads mt 32, sk]` tensor, the rows past `m` in each block those of `Q`'s
    /// zero padding), the scale, causal mask and softmax run on that tensor
    /// row by row, and `P V` reads it in place and stacks the heads' rows once
    /// (`Session::matmul_dram_batched_with`). Each row's arithmetic is the
    /// composition's, in its order, so the result is the same bits; what is
    /// saved is the gather that stacks the scores and the one that pads them
    /// again for `P V`. `None` (the composition) for a mesh, a matmul mode
    /// other than `Fast`, a mask or bias (the caller's), a causal mask past a
    /// million elements, or where padding would grow the scores by more than a
    /// quarter (one query a head: 32 rows for 1).
    /// Attention for a few query rows a key/value head under one mask row -- a decode step's --
    /// as one op (`Session::attention_rows`): bit for bit the composition below, a head's
    /// scores, softmax and `P V` on one unit with nothing in GDDR between them. `None` where
    /// it does not apply: the composition runs.
    fn attention_rows(
        query: &TtTensor,
        key: &TtTensor,
        value: &TtTensor,
        mask: &TtTensor,
        scale: f64,
    ) -> Option<TtTensor> {
        use tt_kernels::attention::{fits_as, Item};
        use tt_kernels::tensor::Elem;
        let device = query.device;
        // F32 keys and values, or BF16 ones (a BF16 KV cache) read as they lie.
        let kv = match (key.dtype(), value.dtype()) {
            (DType::F32, DType::F32) => Elem::F32,
            (DType::BF16, DType::BF16) => Elem::BF16,
            _ => return None,
        };
        let fits = |dims, r0| fits_as(dims, r0, kv);
        if !ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed)
            || crate::matmul_mode::effective(device) != crate::MatmulMode::Fast
            || crate::matmul_mode::fidelity_override().is_some()
            || !crate::server::supports_batched_layout(device)
        {
            return None;
        }
        let (qs, ks, vs, ms) = (
            query.shape().to_vec(),
            key.shape().to_vec(),
            value.shape().to_vec(),
            mask.shape().to_vec(),
        );
        let dims = [qs[2], qs[3], ks[2], vs[3]];
        let [m, d, l, dv] = dims;
        // One mask row for every query row of every head.
        if ms.len() != 4 || ms[..3].iter().any(|&x| x != 1) || ms[3] != l || !fits(dims, 0) {
            return None;
        }
        let key_t = float::float_transpose(key.clone());
        let mask_dram = plain_dram(mask);
        if [mask_dram.buffer.rows, mask_dram.buffer.cols] != [1, l] {
            return None;
        }
        let (mkn, batch) = float::batched_dims(query, &key_t)?;
        if mkn != [m, d, l] {
            return None;
        }
        // The queries read where they lie and the context written where they lay, where that is
        // a layout of its own: a batch's queries as RoPE leaves them, sequence `b` on row `b`,
        // whose context is then the projection's rows. Neither is repacked.
        if let Some((qv, rows)) = placed_rows(query, &batch, [m, d], dv) {
            if !fits(dims, 0) {
                return None;
            }
            let (kb, key_blocks) = float::operand_blocks(&key_t, &batch)?;
            let (vb, value_blocks) = float::operand_blocks(value, &batch)?;
            let items: Vec<Item> = rows
                .origins
                .iter()
                .zip(key_blocks.iter().zip(&value_blocks))
                .map(|(&q, (bk, bv))| {
                    (bk.transposed && !bv.transposed).then_some(Item {
                        q,
                        k: bk.at,
                        v: bv.at,
                        o: q,
                    })
                })
                .collect::<Option<_>>()?;
            let place = tt_kernels::attention::Placement {
                q_step: rows.step,
                o_step: rows.step,
                out: [qv.src.buffer.rows, qv.src.buffer.cols],
            };
            let (id, out_dims) = crate::server::attention_rows(
                device,
                [qv.src.buffer.id, kb, vb, mask_dram.buffer.id],
                items,
                place,
                dims,
                scale as f32,
                None,
            );
            let out = device_view(device, id, out_dims, None, DType::F32)
                .to_dram()
                .clone();
            return Some(TtTensor::view(
                crate::views::Strided {
                    src: out,
                    base: qv.base,
                    strides: qv.strides,
                },
                Shape::new([qs[0], qs[1], m, dv]),
                DType::F32,
                device,
            ));
        }
        let qk = float::batched_plan(query, &key_t)?;
        let (vb, value_blocks) = float::operand_blocks(value, &qk.batch)?;
        if value_blocks.len() != qk.items.len() {
            return None;
        }
        let items: Vec<Item> = qk
            .items
            .iter()
            .zip(&value_blocks)
            .enumerate()
            .map(|(i, ((bq, bk), bv))| {
                (!bq.transposed && bk.transposed && !bv.transposed && fits(dims, bq.at[0] % 32))
                    .then_some(Item::stacked(i, m, dv, bq.at, bk.at, bv.at))
            })
            .collect::<Option<_>>()?;
        let place = tt_kernels::attention::Placement::stacked(items.len(), m, dv);
        let (id, out_dims) = crate::server::attention_rows(
            device,
            [qk.a, qk.b, vb, mask_dram.buffer.id],
            items,
            place,
            dims,
            scale as f32,
            None,
        );
        // The heads' rows in row-major order along one row: `[b, heads, m, dv]` viewed over it,
        // so the context's `swap_dims(1, 2).reshape([b, t, heads dv])` is the row itself.
        let out = device_view(device, id, out_dims, None, DType::F32)
            .to_dram()
            .clone();
        Some(TtTensor::view(
            crate::views::Strided {
                src: out,
                base: [0, 0],
                strides: vec![[0, qs[1] * m * dv], [0, m * dv], [0, dv], [0, 1]],
            },
            Shape::new([qs[0], qs[1], m, dv]),
            DType::F32,
            device,
        ))
    }

    /// [`attention_rows`] with an additive bias and sink logits (`attention::Softmax::BiasSink`):
    /// `query` `[b, h, m, d]` (a key/value head's query rows folded into `m`), `key`/`value`
    /// `[b, h, l, d]`/`[b, h, l, dv]`, `mask` one `[l]` row for every query row, `bias`
    /// `[b, h, m, l]` and `sink` `[b, h, m, 1]` row for row with the queries. `None` where it does
    /// not apply.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_sinks_rows(
        query: &TtTensor,
        key: &TtTensor,
        value: &TtTensor,
        mask: &TtTensor,
        bias: &TtTensor,
        sink: &TtTensor,
        scale: f64,
    ) -> Option<TtTensor> {
        use tt_kernels::attention::{fits_with, Item, Placement, Softmax};
        use tt_kernels::tensor::Elem;
        let device = query.device;
        let kv = match (key.dtype(), value.dtype()) {
            (DType::F32, DType::F32) => Elem::F32,
            (DType::BF16, DType::BF16) => Elem::BF16,
            _ => return None,
        };
        if crate::matmul_mode::effective(device) != crate::MatmulMode::Fast
            || crate::matmul_mode::fidelity_override().is_some()
            || !crate::server::supports_batched_layout(device)
            || query.dtype() != DType::F32
            || bias.dtype() != DType::F32
            || sink.dtype() != DType::F32
            || [bias.device, sink.device, mask.device] != [device; 3]
        {
            return None;
        }
        let (qs, ks, vs, ms) = (
            query.shape().to_vec(),
            key.shape().to_vec(),
            value.shape().to_vec(),
            mask.shape().to_vec(),
        );
        let dims = [qs[2], qs[3], ks[2], vs[3]];
        let [m, d, l, dv] = dims;
        let rows = qs[0] * qs[1] * m;
        if ms.len() != 4
            || ms[..3].iter().any(|&x| x != 1)
            || ms[3] != l
            || bias.shape().to_vec() != [qs[0], qs[1], m, l]
            || sink.shape().to_vec() != [qs[0], qs[1], m, 1]
            || !fits_with(dims, 0, kv, Softmax::BiasSink)
        {
            return None;
        }
        // The queries, bias and sinks as stored, row for row: `[b h m, d]`, `[b h m, l]`, `[b h m, 1]`.
        let (dq, db, ds) = (plain_dram(query), plain_dram(bias), plain_dram(sink));
        let words = |x: &crate::tensor::DramRef, cols: usize| {
            x.buffer.storage == crate::storage::StorageFormat::F32
                && !x.transposed
                && [x.buffer.rows, x.buffer.cols] == [rows, cols]
        };
        // The sinks a column, or a row (a projection's output, `[1, b h m]`).
        let sink_row = ds.buffer.storage == crate::storage::StorageFormat::F32
            && !ds.transposed
            && [ds.buffer.rows, ds.buffer.cols] == [1, rows];
        if !words(&dq, d) || !words(&db, l) || !(words(&ds, 1) || sink_row) {
            return None;
        }
        let key_t = float::float_transpose(key.clone());
        let qk = float::batched_plan(query, &key_t)?;
        let (vb, value_blocks) = float::operand_blocks(value, &qk.batch)?;
        if qk.mkn != [m, d, l] || value_blocks.len() != qk.items.len() || qk.a != dq.buffer.id {
            return None;
        }
        let items: Vec<Item> = qk
            .items
            .iter()
            .zip(&value_blocks)
            .enumerate()
            .map(|(i, ((bq, bk), bv))| {
                (!bq.transposed
                    && bk.transposed
                    && !bv.transposed
                    && bq.at == [i * m, 0]
                    && fits_with(dims, bq.at[0] % 32, kv, Softmax::BiasSink))
                .then_some(Item::stacked(i, m, dv, bq.at, bk.at, bv.at))
            })
            .collect::<Option<_>>()?;
        let mask_dram = plain_dram(mask);
        if [mask_dram.buffer.rows, mask_dram.buffer.cols] != [1, l] {
            return None;
        }
        let (id, out_dims) = crate::server::attention_rows(
            device,
            [qk.a, qk.b, vb, mask_dram.buffer.id],
            items,
            Placement::stacked(qk.items.len(), m, dv),
            dims,
            scale as f32,
            Some([db.buffer.id, ds.buffer.id]),
        );
        let out = device_view(device, id, out_dims, None, DType::F32)
            .to_dram()
            .clone();
        Some(TtTensor::view(
            crate::views::Strided {
                src: out,
                base: [0, 0],
                strides: vec![[0, qs[1] * m * dv], [0, m * dv], [0, dv], [0, 1]],
            },
            Shape::new([qs[0], qs[1], m, dv]),
            DType::F32,
            device,
        ))
    }

    /// A flash-style attention's block part as one op (`Session::attention_partials`,
    /// `tt_kernels::attention::Softmax::BiasPartials`): `query` `[b, kv, m, d]` (a key/value head's
    /// `m = groups t` query rows folded), `key`/`value` `[b, kv, l, d]`/`[b, kv, l, dv]`, `mask`
    /// `[1, 1, 1, l]`, `[1, 1, t, l]` or `[1, 1, m, l]` (as [`crate::attention_partials`]'), `bias`
    /// `[b, kv, m, l]`; blocks of `lb` keys. The result `[o_b, m_b, l_b]`, each `[b kv groups, l / lb, t, _]` (`dv`, 1, 1 columns): views of one buffer. `None` where it
    /// does not apply.
    #[allow(clippy::too_many_arguments)]
    /// [`super::attention_online`] on the card: the chains of `g` query heads (the most of 4, 2 and
    /// 1 that divide the groups and fit L1), each a key/value head's tile row of positions against
    /// every block in order.
    pub(crate) fn attention_online_rows(
        query: &TtTensor,
        key: &TtTensor,
        value: &TtTensor,
        mask: &TtTensor,
        scale: f64,
        lb: usize,
        t: usize,
    ) -> Option<TtTensor> {
        use tt_kernels::attention::{online_fits, OnlineChain};
        let device = query.device;
        let (qs, ks, vs, ms) = (
            query.shape().to_vec(),
            key.shape().to_vec(),
            value.shape().to_vec(),
            mask.shape().to_vec(),
        );
        // Every refusal named and counted (`attention_fallbacks_named`, the composition charged to
        // `ATTENTION_COMPOSED`): a shape that misses the op is a cliff to see.
        let refuse = |why: &str| {
            fallback_named(format!(
                "online attention: {why}, queries {qs:?}, keys {ks:?}, values {vs:?}, mask {ms:?}"
            ));
            None
        };
        let kv_elem = match (key.dtype(), value.dtype()) {
            (DType::F32, DType::F32) => tt_kernels::tensor::Elem::F32,
            (DType::BF16, DType::BF16) => tt_kernels::tensor::Elem::BF16,
            (a, b) => return refuse(&format!("keys and values of {a:?} and {b:?}")),
        };
        // Its sums are another association than the composition's: the performance contract's.
        if !crate::numerics::reorders(device) {
            return refuse("the reference contract, which composes bit for bit");
        }
        if crate::matmul_mode::effective(device) != crate::MatmulMode::Fast
            || crate::matmul_mode::fidelity_override().is_some()
            || !crate::server::supports_batched_layout(device)
            || query.dtype() != DType::F32
            || [key.device, value.device, mask.device] != [device; 3]
        {
            return refuse("not the fast matmul mode, an F32 query, or one device");
        }
        let [b, kv, m, d] = [qs[0], qs[1], qs[2], qs[3]];
        let (l, dv) = (ks[2], vs[3]);
        if ks[..2] != [b, kv]
            || vs[..3] != [b, kv, l]
            || ks[3] != d
            || ms[..2] != [1, 1]
            || ms[3] != l
            || ![1, t].contains(&ms[2])
            || t == 0
            || t % 32 != 0
            || m % t != 0
            || lb == 0
            || l % lb != 0
        {
            return refuse(&format!(
                "shapes it does not take ({t} rows a head, blocks of {lb})"
            ));
        }
        let groups = m / t;
        let Some(g) = [4, 2, 1]
            .into_iter()
            .find(|&g| groups % g == 0 && online_fits([d, lb, dv], g, kv_elem))
        else {
            return refuse(&format!(
                "its heads and a block of {lb} keys do not fit L1 (head dims {d}, {dv})"
            ));
        };
        let rows = b * kv * m;
        let (dq, dm) = (plain_dram(query), plain_dram(mask));
        if dq.buffer.storage != crate::storage::StorageFormat::F32
            || dq.transposed
            || [dq.buffer.rows, dq.buffer.cols] != [rows, d]
            || [dm.buffer.rows, dm.buffer.cols] != [ms[2], l]
        {
            return refuse("the queries or the mask not laid as plain F32 rows");
        }
        let Some((kb, key_blocks)) = float::operand_blocks(key, &[b, kv]) else {
            return refuse("keys not in blocks it reads");
        };
        let Some((vb, value_blocks)) = float::operand_blocks(value, &[b, kv]) else {
            return refuse("values not in blocks it reads");
        };
        if key_blocks.iter().chain(&value_blocks).any(|x| x.transposed) {
            return refuse("transposed keys or values");
        }
        let nb = l / lb;
        let mut chains = Vec::with_capacity(b * kv * (t / 32) * (groups / g));
        for (i, (bk, bv)) in key_blocks.iter().zip(&value_blocks).enumerate() {
            for tr in (0..t).step_by(32) {
                for first in (0..groups).step_by(g) {
                    let heads: Vec<usize> =
                        (first..first + g).map(|h| i * m + h * t + tr).collect();
                    chains.push(OnlineChain {
                        q: heads.clone(),
                        k: bk.at,
                        v: bv.at,
                        row: if ms[2] == 1 { 0 } else { tr },
                        blocks: (0..nb).map(|blk| blk * lb).collect(),
                        o: heads,
                        partial: None,
                    });
                }
            }
        }
        let (id, out_dims) = crate::server::attention_online(
            device,
            [dq.buffer.id, kb, vb, dm.buffer.id],
            chains,
            [d, lb, dv],
            rows,
            scale as f32,
        );
        debug_assert_eq!(out_dims, [rows, dv]);
        let out = device_view(device, id, out_dims, None, DType::F32)
            .to_dram()
            .clone();
        Some(TtTensor::view(
            crate::views::Strided {
                src: out,
                base: [0, 0],
                strides: vec![[kv * m, 0], [m, 0], [1, 0], [0, 1]],
            },
            Shape::new([b, kv, m, dv]),
            DType::F32,
            device,
        ))
    }

    /// A segment of [`attention_bounded`]: keys, values and their bias.
    pub(crate) type BoundedTensors = (TtTensor, TtTensor, Option<(TtTensor, BiasKind)>);

    /// [`super::attention_bounded`] on the card: chains of as many items as fit L1 beside a block of
    /// keys, an item a query head's tile row of positions. A chain's are of one key/value head, and of
    /// one tile row where a mask has a column a position.
    pub(crate) fn attention_bounded_rows(
        query: &TtTensor,
        segments: &[BoundedTensors],
        scale: f64,
    ) -> Option<TtTensor> {
        use tt_kernels::attention_bounded::{shape_of_rows, Bias, Block, Chain};
        /// A card's units, for the shape's estimate only: the session spreads over what there are.
        const UNITS: usize = 120;
        use tt_kernels::tensor::Elem;
        let device = query.device;
        let qs = query.shape().to_vec();
        let refuse = |why: &str| {
            let keys: Vec<_> = segments
                .iter()
                .map(|(k, v, b)| (k.shape(), v.shape(), b.as_ref().map(|(b, _)| b.shape())))
                .collect();
            fallback_named(format!(
                "bounded attention: {why}, queries {qs:?}, keys {keys:?}"
            ));
            None
        };
        if !crate::numerics::reorders(device) {
            return refuse("the reference contract");
        }
        let dtype = segments[0].0.dtype();
        let kv_elem = match dtype {
            DType::F32 => Elem::F32,
            DType::BF16 => Elem::BF16,
            _ => return refuse("keys that are neither F32 nor BF16"),
        };
        let mut parts = segments
            .iter()
            .flat_map(|(k, v, b)| [Some(k), Some(v), b.as_ref().map(|(b, _)| b)])
            .flatten();
        if crate::matmul_mode::effective(device) != crate::MatmulMode::Fast
            || crate::matmul_mode::fidelity_override().is_some()
            || !crate::server::supports_batched_layout(device)
            || query.dtype() != DType::F32
            || parts.any(|x| x.device != device || x.dtype() != dtype)
        {
            return refuse("not the fast matmul mode, an F32 query, or one device and dtype");
        }
        let [b, h, t, d] = [qs[0], qs[1], qs[2], qs[3]];
        let kv = segments[0].0.shape()[1];
        let dv = segments[0].1.shape()[3];
        let sound = |(k, v, bias): &BoundedTensors| {
            let l = k.shape()[2];
            k.shape().to_vec() == [b, kv, l, d]
                && v.shape().to_vec() == [b, kv, l, dv]
                && l > 0
                && l % 32 == 0
                && bias
                    .as_ref()
                    .is_none_or(|(x, kind)| x.shape().to_vec() == [l, kind.cols([b, t])])
        };
        if t == 0 || t % 32 != 0 || kv == 0 || h % kv != 0 || !segments.iter().all(sound) {
            return refuse("shapes it does not take");
        }
        let has = |kind: Option<BiasKind>| {
            let mut kinds = segments
                .iter()
                .filter_map(|(.., bias)| Some(bias.as_ref()?.1));
            kinds.any(|k| kind.is_none_or(|kind| k == kind))
        };
        if has(None) && (scale as f32) < tt_kernels::attention_bounded::MASKED_SCALE {
            return refuse("a mask at so small a scale");
        }
        // A kernel's rows read one column of every one-column bias: a sequence's own, or the first.
        if b > 1 && has(Some(BiasKind::Sequence)) && has(Some(BiasKind::Shared)) {
            return refuse("a sequence's own mask beside a shared one");
        }
        let groups = h / kv;
        // Tile rows that see the same columns of every bias may be one chain's items; a column a
        // position keeps them apart.
        let apart = has(Some(BiasKind::Position));
        let [stacks, deep] = if apart { [t / 32, 1] } else { [1, t / 32] };
        let lengths: Vec<_> = segments.iter().map(|(k, ..)| k.shape()[2]).collect();
        let rows = b * kv * stacks;
        let shape = shape_of_rows([d, dv], [groups, deep], rows, &lengths, kv_elem, UNITS);
        let Some((deep, g, lb)) = shape else {
            return refuse("no block of its keys fits L1");
        };
        let (stacks, items) = (t / 32 / deep, groups * deep);
        let Some((queries, heads)) = float::operand_blocks(query, &[b, h]) else {
            return refuse("queries not in blocks it reads");
        };
        let whole = |x: &crate::Block| !x.transposed && x.at.iter().all(|at| at % 32 == 0);
        if !heads.iter().all(whole) {
            return refuse("a head's queries not whole tiles");
        }
        // Each segment's buffers, and where each key/value head's keys and values begin.
        let mut buffers = Vec::with_capacity(segments.len());
        let mut starts = Vec::with_capacity(segments.len());
        for (k, v, bias) in segments {
            let (Some((kb, ks)), Some((vb, vs))) = (
                float::operand_blocks(k, &[b, kv]),
                float::operand_blocks(v, &[b, kv]),
            ) else {
                return refuse("keys or values not in blocks it reads");
            };
            if !ks.iter().chain(&vs).all(whole) {
                return refuse("keys or values not whole tiles, or transposed");
            }
            let bias = match bias {
                None => None,
                Some((x, kind)) => match float::operand_blocks(x, &[]) {
                    Some((id, at)) if at.len() == 1 && !at[0].transposed && at[0].at == [0, 0] => {
                        let by = match kind {
                            BiasKind::Position | BiasKind::Tile => Bias::Each,
                            BiasKind::Shared | BiasKind::Sequence => Bias::One,
                        };
                        Some((id, by))
                    }
                    _ => return refuse("a bias not laid as plain rows"),
                },
            };
            buffers.push((kb, vb, bias));
            let heads = ks.iter().zip(&vs).map(|(k, v)| (k.at, v.at));
            starts.push(heads.collect::<Vec<_>>());
        }
        let mut chains = Vec::with_capacity(b * kv * stacks * (items / g));
        for i in 0..b * kv {
            for tr in (0..t).step_by(deep * 32) {
                let mut blocks = Vec::new();
                for (segment, (k, _, bias)) in segments.iter().enumerate() {
                    let (k0, v0) = starts[segment][i];
                    let l = k.shape()[2];
                    let col = match bias {
                        Some((_, BiasKind::Position)) => tr,
                        Some((_, BiasKind::Sequence)) => i / kv,
                        Some((_, BiasKind::Tile)) => i / kv * 32,
                        _ => 0,
                    };
                    blocks.extend((0..l).step_by(lb).map(|at| Block {
                        segment,
                        keys: lb.min(l - at),
                        k: [k0[0] + at, k0[1]],
                        v: [v0[0] + at, v0[1]],
                        bias: [at, col],
                    }));
                }
                for first in (0..items).step_by(g) {
                    let items = first..first + g;
                    // Item `n` of the chains here: its tile row, then its head.
                    let row_of = |n: usize| tr + n / groups * 32;
                    let query = |n: usize| {
                        let [row, col] = heads[i * groups + n % groups].at;
                        [row + row_of(n), col]
                    };
                    let result = |n: usize| {
                        let head = i % kv * groups + n % groups;
                        [i / kv * t + row_of(n), head * dv]
                    };
                    chains.push(Chain {
                        q: items.clone().map(query).collect(),
                        o: items.map(result).collect(),
                        blocks: blocks.clone(),
                        partial: None,
                    });
                }
            }
        }
        let (id, out_dims) = crate::server::attention_bounded(
            device,
            queries,
            buffers,
            chains,
            [d, lb, dv],
            [b * t, h * dv],
            scale as f32,
        );
        let out = device_view(device, id, out_dims, None, DType::F32)
            .to_dram()
            .clone();
        Some(TtTensor::view(
            crate::views::Strided {
                src: out,
                base: [0, 0],
                strides: vec![[t, 0], [0, dv], [1, 0], [0, 1]],
            },
            Shape::new([b, h, t, dv]),
            DType::F32,
            device,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_partials_rows(
        query: &TtTensor,
        key: &TtTensor,
        value: &TtTensor,
        mask: &TtTensor,
        bias: &TtTensor,
        blocks: Option<&TtTensor>,
        scale: f64,
        lb: usize,
        t: usize,
    ) -> Option<[TtTensor; 3]> {
        use tt_kernels::attention::{fits_with, BlockItem, Softmax, PARTIALS_EXTRA};
        let device = query.device;
        let kv_elem = match (key.dtype(), value.dtype()) {
            (DType::F32, DType::F32) => tt_kernels::tensor::Elem::F32,
            (DType::BF16, DType::BF16) => tt_kernels::tensor::Elem::BF16,
            _ => return None,
        };
        if crate::matmul_mode::effective(device) != crate::MatmulMode::Fast
            || crate::matmul_mode::fidelity_override().is_some()
            || !crate::server::supports_batched_layout(device)
            || query.dtype() != DType::F32
            || bias.dtype() != DType::F32
            || [key.device, value.device, bias.device, mask.device] != [device; 4]
        {
            return None;
        }
        let (qs, ks, vs) = (
            query.shape().to_vec(),
            key.shape().to_vec(),
            value.shape().to_vec(),
        );
        let [b, kv, m, d] = [qs[0], qs[1], qs[2], qs[3]];
        let (lk, dv) = (ks[2], vs[3]);
        if lb == 0 || lk % lb != 0 {
            return None;
        }
        // The blocks read: every one of the keys', or those `blocks` names (`l` the columns of the
        // mask and bias, `nb lb`).
        let nb = match blocks {
            Some(x) if x.shape().to_vec() == [1, x.shape().to_vec()[1]] && x.device == device => {
                x.shape().to_vec()[1]
            }
            Some(_) => return None,
            None => lk / lb,
        };
        let l = nb * lb;
        let ms = mask.shape().to_vec();
        if ks[..2] != [b, kv]
            || vs[..3] != [b, kv, lk]
            || ks[3] != d
            || ms[..2] != [1, 1]
            || ms[3] != l
            || ![1, t, m].contains(&ms[2])
            || bias.shape().to_vec() != [b, kv, m, l]
            || t == 0
            || m % t != 0
        {
            return None;
        }
        // Blocks the card chooses are named by an index's registers, `0..32`
        // (`tt_kernels::attention::BlockItem::block`); every block in order has no limit.
        if blocks.is_some() && nb > ATTENTION_MAX_BLOCKS {
            fallback_named(format!(
                "{nb} chosen key blocks of {lb} (an index holds {ATTENTION_MAX_BLOCKS}), queries {qs:?}, keys {ks:?}"
            ));
            return None;
        }
        // A chunk's rows (`t` whole tile rows a head) a tile row a job, read and written whole;
        // else a key/value head's rows a job where they fit one list, or each query head's `t`.
        let tiled = t % 32 == 0;
        let row_mask = tt_kernels::attention::partials_row_mask(ms[2], tiled);
        let softmax = Softmax::BiasPartials { row_mask, tiled };
        let per_job = if tiled {
            fits_with([32, d, lb, dv], 0, kv_elem, softmax).then_some(32)
        } else {
            [m, t]
                .into_iter()
                .find(|&r| fits_with([r, d, lb, dv], 0, kv_elem, softmax))
        };
        let Some(per_job) = per_job else {
            fallback_named(format!(
                "a job's rows and a block of {lb} keys do not fit L1 (head dims {d}, {dv}), queries {qs:?}"
            ));
            return None;
        };
        let groups = m / t;
        let rows = b * kv * m;
        let index = match blocks.map(plain_dram) {
            Some(x) if !x.transposed && [x.buffer.rows, x.buffer.cols] == [1, nb] => {
                Some((x.buffer.id, lk / lb))
            }
            Some(_) => return None,
            None => None,
        };
        let (dq, db, dm) = (plain_dram(query), plain_dram(bias), plain_dram(mask));
        let words = |x: &crate::tensor::DramRef, r: usize, c: usize| {
            x.buffer.storage == crate::storage::StorageFormat::F32
                && !x.transposed
                && [x.buffer.rows, x.buffer.cols] == [r, c]
        };
        if !words(&dq, rows, d)
            || !words(&db, rows, l)
            || [dm.buffer.rows, dm.buffer.cols] != [ms[2], l]
        {
            return None;
        }
        let (kb, key_blocks) = float::operand_blocks(key, &[b, kv])?;
        let (vb, value_blocks) = float::operand_blocks(value, &[b, kv])?;
        if key_blocks.iter().chain(&value_blocks).any(|x| x.transposed) {
            return None;
        }
        // A job's rows `per_job` from row `r0` of head `g` (all `m` of a key/value head: `g`, `r0`
        // zero; one query head's `t`; or a tile row of them).
        let starts: Vec<(usize, usize)> = if per_job >= t {
            (0..groups).step_by(per_job / t).map(|g| (g, 0)).collect()
        } else {
            (0..groups)
                .flat_map(|g| (0..t).step_by(per_job).map(move |r0| (g, r0)))
                .collect()
        };
        let mut items = Vec::with_capacity(b * kv * nb * starts.len());
        for (i, (bk, bv)) in key_blocks.iter().zip(&value_blocks).enumerate() {
            for &(g, r0) in &starts {
                for blk in 0..nb {
                    // Chosen by the card, block `blk` is the index's register `blk`, read from the
                    // head's block 0.
                    let fixed = if index.is_some() { 0 } else { blk * lb };
                    items.push(BlockItem {
                        q: [i * m + g * t + r0, 0],
                        k: [bk.at[0] + fixed, bk.at[1]],
                        v: [bv.at[0] + fixed, bv.at[1]],
                        c0: blk * lb,
                        o: ((i * groups + g) * nb + blk) * t + r0,
                        // One mask row; a head's `t` (a chunk's causal rows); or every row's own.
                        row: match ms[2] {
                            1 => 0,
                            x if x == m && m > t => g * t + r0,
                            _ => r0,
                        },
                        block: index.is_some().then_some(blk as u32),
                    });
                }
            }
        }
        let out_rows = b * kv * groups * nb * t;
        let (id, out_dims) = crate::server::attention_partials(
            device,
            [dq.buffer.id, kb, vb, dm.buffer.id, db.buffer.id],
            items,
            index,
            [per_job, d, lb, dv],
            [t, nb * t],
            out_rows,
            scale as f32,
        );
        debug_assert_eq!(out_dims, [out_rows, dv + PARTIALS_EXTRA]);
        let out = device_view(device, id, out_dims, None, DType::F32)
            .to_dram()
            .clone();
        let bh = b * kv * groups;
        let view = |col: usize, cols: usize| {
            TtTensor::view(
                crate::views::Strided {
                    src: out.clone(),
                    base: [0, col],
                    strides: vec![[nb * t, 0], [t, 0], [1, 0], [0, 1]],
                },
                Shape::new([bh, nb, t, cols]),
                DType::F32,
                device,
            )
        };
        Some([view(0, dv), view(dv, 1), view(dv + 32, 1)])
    }

    /// Where [`attention_rows`] reads each head's query rows: the first row of each index of
    /// `batch` and the step from one row to the next.
    struct PlacedRows {
        origins: Vec<[usize; 2]>,
        step: [usize; 2],
    }

    /// `query` (`[b, heads, m, d]`, F32) as rows of its buffer read where they lie, and its view,
    /// where the context can be laid out as the queries are (`d == dv`): each row whole tiles of
    /// columns at any row, and the rows covering the buffer once, so the context written there
    /// is a whole matrix of the buffer's shape with no element left unwritten and no two heads'
    /// rows on one place (no batch dimension broadcast). `None` otherwise: the heads' blocks are
    /// then made plain and stacked (`batched_plan`).
    fn placed_rows(
        query: &TtTensor,
        batch: &[usize],
        [m, d]: [usize; 2],
        dv: usize,
    ) -> Option<(crate::views::Strided, PlacedRows)> {
        let shape = query.shape().to_vec();
        if d != dv || !query.is_stored_f32() || shape.len() != 4 || batch.len() != 2 {
            return None;
        }
        let v = query.as_strided()?;
        if v.strides[3] != [0, 1] || (0..2).any(|k| shape[k] != batch[k]) {
            return None;
        }
        let [rows, cols] = [v.src.buffer.rows, v.src.buffer.cols];
        let step = if m == 1 { [1, 0] } else { v.strides[2] };
        let origins: Vec<[usize; 2]> = (0..batch[0] * batch[1])
            .map(|flat| {
                let [b0, b1] = [flat / batch[1], flat % batch[1]];
                [
                    v.base[0] + b0 * v.strides[0][0] + b1 * v.strides[1][0],
                    v.base[1] + b0 * v.strides[0][1] + b1 * v.strides[1][1],
                ]
            })
            .collect();
        let mut at: Vec<[usize; 2]> = origins
            .iter()
            .flat_map(|o| (0..m).map(move |r| [o[0] + r * step[0], o[1] + r * step[1]]))
            .collect();
        at.sort_unstable();
        let whole = at.len() * d == rows * cols
            && at
                .iter()
                .all(|&[r, c]| r < rows && c % 32 == 0 && c + d <= cols)
            && at
                .windows(2)
                .all(|w| w[0][0] != w[1][0] || w[0][1] + d <= w[1][1]);
        whole.then_some((v, PlacedRows { origins, step }))
    }

    /// `softmax(scale scores, masked)` over the last dimension as one op
    /// (`Session::softmax_rows`): bit for bit the scale and mask (`SCALE_MASK_FILL`), the clamped
    /// maximum, `SUB_EXP`, the clamped sum and `DIV` the composition runs, with the scores read
    /// three times instead of eleven and no row too long. `mask` is the scores' shape or a block of
    /// whole tile rows repeated down them ([`block_of`]). `None` where it does not apply: F32
    /// scores and a `Bool` mask, whole tiles, SFPU element-wise ops (not the matrix mode).
    fn softmax_rows(scores: &TtTensor, mask: &TtTensor, scale: f64) -> Option<TtTensor> {
        let device = scores.device;
        let when =
            SoftmaxRows::from_stored(SOFTMAX_ROWS.load(std::sync::atomic::Ordering::Relaxed));
        if when == SoftmaxRows::Off
            || !scores.is_storable()
            || !mask.is_storable()
            || scores.elem() != Some(Elem::F32)
            || mask.elem() != Some(Elem::Bool)
            || mask.device != device
            || !crate::server::supports_dram(device)
            || matches!(
                crate::server::elementwise_mode(device),
                crate::ElementwiseMode::Matrix { .. }
            )
        {
            return None;
        }
        let (ss, ms) = (scores.shape().to_vec(), mask.shape().to_vec());
        let ([xr, xc], [yr, yc]) = (
            crate::tensor::stored_dims(&ss)?,
            crate::tensor::stored_dims(&ms)?,
        );
        if !(ms == ss || block_of(&ss, &ms))
            || xc != yc
            || [xr, xc, yr].iter().any(|d| d % 32 != 0 || *d == 0)
            || xr % yr != 0
        {
            return None;
        }
        // Auto: only where the composition's clamped reductions would not run as one pass.
        let clamp = (kind_sfpu::CLAMP_MIN, (-f32::MAX).to_bits());
        if when == SoftmaxRows::Auto
            && tt_kernels::tensor::reduce_then_fits(
                tt_kernels::sfpu::reduce::ReduceOp::Max,
                tt_kernels::sfpu::reduce::Axis::Cols,
                [xr, xc],
                Some(clamp),
            )
        {
            return None;
        }
        let (dx, dm) = (plain_dram(scores), plain_dram(mask));
        let (id, dims) =
            crate::server::softmax_rows(device, dx.buffer.id, dm.buffer.id, scale as f32);
        Some(device_result_shaped(
            device,
            id,
            dims,
            scores.shape(),
            DType::F32,
        ))
    }

    fn padded_attention(
        query: &TtTensor,
        key: &TtTensor,
        value: &TtTensor,
        options: &burn_backend::ops::AttentionModuleOptions,
        scale: f64,
    ) -> Option<TtTensor> {
        use tt_kernels::session::BatchedLayout;
        let device = query.device;
        if crate::matmul_mode::effective(device) != crate::MatmulMode::Fast
            || crate::matmul_mode::fidelity_override().is_some()
            || !crate::server::supports_batched_layout(device)
        {
            return None;
        }
        let part = crate::report::part;
        let key_t = float::float_transpose(key.clone());
        let qk = float::batched_plan(query, &key_t)?;
        let [m, _, sk] = qk.mkn;
        let count = qk.items.len();
        // One product is never padded (`matmul_dram_batched_with`).
        let stride = if count == 1 { m } else { m.div_ceil(32) * 32 };
        if 4 * count * stride > 5 * (count * m).div_ceil(32) * 32 {
            return None;
        }
        let (vb, value_blocks) = float::operand_blocks(value, &qk.batch)?;
        let dv = value.shape()[3];
        if value.shape()[2] != sk || value_blocks.len() != count {
            return None;
        }
        let rows = count * stride;
        if options.is_causal && count * stride * sk > 1 << 20 {
            return None;
        }
        let scores = {
            let _part = part("attention/qk");
            let (id, dims) = crate::server::matmul_dram_batched_layout(
                device,
                qk.a,
                qk.b,
                qk.items,
                qk.mkn,
                BatchedLayout {
                    lhs_padded: false,
                    stacked: false,
                },
            );
            device_result_shaped(device, id, dims, Shape::new([rows, sk]), DType::F32)
        };
        let causal = options
            .is_causal
            .then(|| causal_blocks(device, count, [m, sk], stride, Shape::new([rows, sk])));
        // With no softcap between them, the scale and the causal mask are one pass.
        let scores = match (causal, options.softcap) {
            (Some(mask), None) => {
                let _part = part("attention/scale");
                float::float_scale_mask_fill(scores, scale.into(), mask, f32::NEG_INFINITY.into())
            }
            (causal, softcap) => {
                let _part = part("attention/scale");
                let mut scores = float::float_mul_scalar(scores, scale.into());
                if let Some(cap) = softcap {
                    scores = float::float_mul_scalar(
                        float::float_tanh(float::float_div_scalar(scores, cap.into())),
                        cap.into(),
                    );
                }
                match causal {
                    Some(mask) => {
                        let _part = part("attention/mask");
                        float::float_mask_fill(scores, mask, f32::NEG_INFINITY.into())
                    }
                    None => scores,
                }
            }
        };
        let probabilities = {
            let _part = part("attention/softmax");
            let max = float::reduce_clamp_min(
                scores.clone(),
                tt_kernels::sfpu::reduce::ReduceOp::Max,
                1,
                -f32::MAX,
            );
            let exp = float::float_sub_exp(scores, max);
            let sum = float::reduce_clamp_min(
                exp.clone(),
                tt_kernels::sfpu::reduce::ReduceOp::Sum,
                1,
                f32::MIN_POSITIVE,
            );
            float::float_div(exp, sum)
        };
        let _part = part("attention/pv");
        let p = probabilities.to_dram();
        if p.transposed || [p.buffer.rows, p.buffer.cols] != [rows, sk] {
            return None;
        }
        let items = value_blocks
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                (
                    crate::Block {
                        at: [i * stride, 0],
                        transposed: false,
                    },
                    v,
                )
            })
            .collect();
        let (id, dims) = crate::server::matmul_dram_batched_layout(
            device,
            p.buffer.id,
            vb,
            items,
            [m, sk, dv],
            BatchedLayout {
                lhs_padded: true,
                stacked: true,
            },
        );
        let mut shape = qk.batch;
        shape.extend([m, dv]);
        let out = device_result_shaped(device, id, dims, Shape::from(shape), DType::F32);
        drop(probabilities);
        Some(out)
    }

    /// Burn's own composition (`ModuleOps::embedding`'s default: a
    /// `select` of the table's rows, reshaped), through this backend's ops,
    /// so the lookup runs on the device where the table is
    /// (`float::float_select`); unsupported lookups fail with metadata.
    pub fn embedding(
        weights: FloatTensor<TtBackend>,
        indices: IntTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        let [batch, seq] = indices.shape().dims();
        let d_model = weights.shape().to_vec()[1];
        let indices =
            <TtBackend as IntTensorOps<TtBackend>>::int_reshape(indices, Shape::new([batch * seq]));
        let out = <TtBackend as FloatTensorOps<TtBackend>>::float_select(weights, 0, indices);
        <TtBackend as FloatTensorOps<TtBackend>>::float_reshape(
            out,
            Shape::new([batch, seq, d_model]),
        )
    }

    /// Burn's own composition (`ModuleOps::embedding_backward`'s default: a
    /// `select_add` of the gradient's rows into zeros), through this
    /// backend's ops (`float::float_select_add`).
    pub fn embedding_backward(
        weights: FloatTensor<TtBackend>,
        output_grad: FloatTensor<TtBackend>,
        indices: IntTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        let [batch, seq] = indices.shape().dims();
        let [n, d] = weights.shape().dims();
        let device = weights.device;
        let dtype = output_grad.dtype();
        let indices =
            <TtBackend as IntTensorOps<TtBackend>>::int_reshape(indices, Shape::new([batch * seq]));
        let grad = <TtBackend as FloatTensorOps<TtBackend>>::float_reshape(
            output_grad,
            Shape::new([batch * seq, d]),
        );
        let zeros = <TtBackend as FloatTensorOps<TtBackend>>::float_zeros(
            Shape::new([n, d]),
            &device,
            dtype.into(),
        );
        <TtBackend as FloatTensorOps<TtBackend>>::float_select_add(zeros, 0, indices, grad)
    }

    /// `dW = x^T @ dY` over every row of every batch element at once:
    /// `[d, prod(..)] @ [prod(..), e]`, one matrix product that the device
    /// runs on resident operands (the transpose is a view). Burn's default
    /// takes a batched product per element and sums over the batch, which
    /// for a rank-N input never reaches the device's rank-2 path. The same
    /// sum, in one accumulation rather than per element then across; for a
    /// rank-2 input, the default's exact computation.
    pub fn linear_weight_backward(
        x: FloatTensor<TtBackend>,
        output_grad: FloatTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        let (xs, gs) = (x.shape().to_vec(), output_grad.shape().to_vec());
        let (d, e) = (xs[xs.len() - 1], gs[gs.len() - 1]);
        let rows: usize = xs[..xs.len() - 1].iter().product();
        let x = float::float_reshape(x, Shape::new([rows, d]));
        let g = float::float_reshape(output_grad, Shape::new([rows, e]));
        float::float_matmul(float::float_swap_dims(x, 0, 1), g)
    }

    /// `db`, the sum of `dY` over every row of every batch element: one sum
    /// over the rows of `[prod(..), e]` -- on the device, in Flex's order
    /// over those rows (`float_sum_dim`) -- where Burn's default sums one
    /// leading dimension at a time, and a rank-N sum is not a device one.
    pub fn linear_bias_backward(output_grad: FloatTensor<TtBackend>) -> FloatTensor<TtBackend> {
        let gs = output_grad.shape().to_vec();
        let e = gs[gs.len() - 1];
        let rows: usize = gs[..gs.len() - 1].iter().product();
        let g = float::float_reshape(output_grad, Shape::new([rows, e]));
        float::float_reshape(float::float_sum_dim(g, 0), Shape::new([e]))
    }
}

pub mod activation {
    use super::*;
    use burn_backend::Scalar;
    use tt_kernels::kind;

    /// On the device where the data is, unsupported inputs fail.
    pub fn relu(tensor: FloatTensor<TtBackend>) -> FloatTensor<TtBackend> {
        if let Some(t) = device_eltwise(kind::RELU, 0.0, &tensor, None) {
            return t;
        }
        fail("relu", format_args!("tensor=({})", context(&tensor)))
    }

    /// Burn's own composition (`ActivationOps::softmax`'s default) -- a max, a
    /// broadcast subtract, `exp`, a sum and a broadcast divide -- through this
    /// backend's ops, so on a device-resident matrix every step runs on the
    /// device; unsupported inputs fail with metadata.
    pub fn softmax(tensor: FloatTensor<TtBackend>, dim: usize) -> FloatTensor<TtBackend> {
        match device_softmax(&tensor, dim, SoftmaxKind::Plain) {
            Some(t) => t,
            None => fail("softmax", format_args!("tensor=({})", context(&tensor))),
        }
    }

    /// Burn's own composition (`ActivationOps::log_softmax`'s default: the
    /// max-shifted log-sum-exp), on the device; unsupported inputs fail.
    pub fn log_softmax(tensor: FloatTensor<TtBackend>, dim: usize) -> FloatTensor<TtBackend> {
        match device_softmax(&tensor, dim, SoftmaxKind::Log) {
            Some(t) => t,
            None => fail("log_softmax", format_args!("tensor=({})", context(&tensor))),
        }
    }

    /// Burn's own composition (`ActivationOps::softmin`'s default: the
    /// softmax of `-x`), on the device -- the negation exact; unsupported inputs fail.
    pub fn softmin(tensor: FloatTensor<TtBackend>, dim: usize) -> FloatTensor<TtBackend> {
        match device_softmax(&tensor, dim, SoftmaxKind::Softmin) {
            Some(t) => t,
            None => fail("softmin", format_args!("tensor=({})", context(&tensor))),
        }
    }

    /// Which of the three softmax compositions [`device_softmax`] runs: the
    /// plain softmax, the log-softmax (max-shifted log-sum-exp), or the
    /// softmin (the softmax of the negation).
    #[derive(Copy, Clone, Debug)]
    enum SoftmaxKind {
        Plain,
        Log,
        Softmin,
    }

    impl SoftmaxKind {
        /// The `(log, negate)` pair the composition's steps take.
        fn flags(self) -> (bool, bool) {
            match self {
                Self::Plain => (false, false),
                Self::Log => (true, false),
                Self::Softmin => (false, true),
            }
        }
    }

    /// Softmax (or log-softmax) of `t` along `dim` -- or the softmin, the
    /// softmax of its negation -- every step on the device.
    ///
    /// A plain resident matrix goes straight to [`device_softmax_matrix`]. Any
    /// other float tensor on the device -- another rank (an attention score
    /// `[batch, heads, t, t]`), a transposed matrix, an axis that is not the
    /// last -- has `dim` moved last and the rest flattened into rows, so the
    /// same device composition runs on a `[rows, len]` matrix, and the result
    /// is put back by the inverse reshape and swap. Each step is the
    /// backend's own device op (a view where the strides allow it, else a
    /// native copy), so nothing visits the host. `None` for what the matrix
    /// path refuses: another dtype, an empty tensor, a device without GDDR.
    fn device_softmax(t: &TtTensor, dim: usize, kind: SoftmaxKind) -> Option<TtTensor> {
        if resident_matrix(t) && dim <= 1 {
            return device_softmax_matrix(t, dim, kind);
        }
        let shape = t.shape().to_vec();
        let rank = shape.len();
        if dim >= rank
            || shape.contains(&0)
            || t.dtype() != DType::F32
            || !t.is_storable()
            || !crate::server::supports_dram(t.device)
        {
            return None;
        }
        let len = shape[dim];
        let rows = shape.iter().product::<usize>() / len;
        let last = rank - 1;
        let moved = if dim == last {
            t.clone()
        } else {
            float::float_swap_dims(t.clone(), dim, last)
        };
        let moved_shape = moved.shape().to_vec();
        let matrix = float::float_reshape(moved, burn_backend::Shape::new([rows, len]));
        // A transposed matrix (a `transpose()` of the input) is read through its
        // strides: copy it to a plain one, which is what the composition takes.
        let matrix = if matrix.is_transposed() {
            TtTensor::on_device(
                plain_dram(&matrix),
                burn_backend::Shape::new([rows, len]),
                DType::F32,
                matrix.device,
            )
        } else {
            matrix
        };
        let out = device_softmax_matrix(&matrix, 1, kind)?;
        let out = float::float_reshape(out, burn_backend::Shape::from(moved_shape));
        Some(if dim == last {
            out
        } else {
            float::float_swap_dims(out, dim, last)
        })
    }

    /// [`device_softmax`] of a plain resident rank-2 matrix along its own
    /// `dim` (0 or 1): decided once, on the whole input, so the small per-row
    /// statistics in the middle stay on the device too.
    fn device_softmax_matrix(t: &TtTensor, dim: usize, kind: SoftmaxKind) -> Option<TtTensor> {
        use super::float::device_reduce_ungated as reduce;
        use tt_kernels::sfpu::ops::kind_sfpu;
        use tt_kernels::sfpu::reduce::ReduceOp;
        if !resident_matrix(t) || dim > 1 {
            return None;
        }
        let (log, negate) = kind.flags();
        let neg;
        let t = if negate {
            neg = device_eltwise_ungated(kind_sfpu::NEG, 0.0, t, None)?;
            &neg
        } else {
            t
        };
        if !log && !negate && dim == 1 {
            if let Some(p) = softmax_short_rows(t) {
                return Some(p);
            }
        }
        let max = reduce(t, ReduceOp::Max, dim)?;
        if log {
            let shifted = device_eltwise_ungated(kind::SUB, 0.0, t, Some(&max))?;
            let exp = device_eltwise_ungated(kind_sfpu::EXP, 0.0, &shifted, None)?;
            let sum = reduce(&exp, ReduceOp::Sum, dim)?;
            let log_sum = device_eltwise_ungated(kind_sfpu::LOG, 0.0, &sum, None)?;
            device_eltwise_ungated(kind::SUB, 0.0, &shifted, Some(&log_sum))
        } else {
            // `exp(t - max)` in one pass, bit for bit `SUB` then `EXP`.
            let exp = device_eltwise_ungated(kind_sfpu::SUB_EXP, 0.0, t, Some(&max))?;
            let sum = reduce(&exp, ReduceOp::Sum, dim)?;
            device_eltwise_ungated(kind_sfpu::DIV, 0.0, &exp, Some(&sum))
        }
    }

    /// The plain softmax over each row of `t` as one op where [`super::softmax_short`] is on and
    /// it takes `t` ([`softmax_short_applies`]): bit for bit the composition below, its padding
    /// zeroed (`Session::softmax_short`).
    fn softmax_short_rows(t: &TtTensor) -> Option<TtTensor> {
        if !super::softmax_short() {
            return None;
        }
        let _op = crate::report::enter("tt_softmax", true);
        softmax_short_last(t, None)
    }

    /// Whether `t` (any rank, the softmax over its last dimension) takes the short-row softmax
    /// as one op: plain F32 storage on a device that keeps tensors in GDDR, the element-wise ops
    /// on the SFPU (not the matrix mode, whose composition differs), and rows of
    /// `tt_kernels::tensor::softmax_short_fits`. The knob is not read here.
    pub(crate) fn softmax_short_applies(t: &TtTensor) -> bool {
        let shape = t.shape().to_vec();
        let Some(&cols) = shape.last() else {
            return false;
        };
        let rows = shape.iter().product::<usize>() / cols.max(1);
        t.dtype() == DType::F32
            && t.storage_format() == crate::storage::StorageFormat::F32
            && !shape.contains(&0)
            && t.is_storable()
            && crate::server::supports_dram(t.device)
            && !matches!(
                crate::server::elementwise_mode(t.device),
                crate::ElementwiseMode::Matrix { .. }
            )
            && tt_kernels::tensor::softmax_short_fits(rows, cols)
    }

    /// The plain softmax over the last dimension of `t` (of `t * scale`, where given: attention's
    /// scores and their scale) as one op (`Session::softmax_short`, on `t` stored as
    /// `[rows, last]`), eagerly and for `Tt`'s fusion stream (`fusion::chain::SOFTMAX` and
    /// `SCALED_SOFTMAX`): `None` where [`softmax_short_applies`] does not hold.
    pub(crate) fn softmax_short_last(t: &TtTensor, scale: Option<f32>) -> Option<TtTensor> {
        if !softmax_short_applies(t) {
            return None;
        }
        let d = plain_dram(t);
        let (id, dims) = crate::server::softmax_short(t.device, d.buffer.id, scale);
        Some(device_result_shaped(
            t.device,
            id,
            dims,
            t.shape(),
            DType::F32,
        ))
    }

    /// Is `t` an F32 matrix on a device that keeps tensors in GDDR, with a
    /// supported device storage (softmax is an approximation)?
    fn resident_matrix(t: &TtTensor) -> bool {
        t.is_matrix_f32() && crate::server::supports_dram(t.device) && !t.to_dram().transposed
    }

    /// On the device where the data is, unsupported inputs fail.
    pub fn relu_backward(
        output: FloatTensor<TtBackend>,
        grad: FloatTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        if let Some(t) = device_eltwise(kind::RELU_BACKWARD, 0.0, &output, Some(&grad)) {
            return t;
        }
        fail(
            "relu_backward",
            format_args!("output=({}), grad=({})", context(&output), context(&grad)),
        )
    }

    /// Flex's `x >= 0 ? x : slope * x`, one op on the device where the data
    /// is; unsupported inputs fail.
    pub fn leaky_relu(
        tensor: FloatTensor<TtBackend>,
        negative_slope: Scalar,
    ) -> FloatTensor<TtBackend> {
        use num_traits::ToPrimitive;
        let ns = negative_slope.to_f32().expect("a float scalar");
        if let Some(t) = device_eltwise(
            tt_kernels::sfpu::ops::kind_sfpu::LEAKY_RELU,
            ns,
            &tensor,
            None,
        ) {
            return t;
        }
        fail("leaky_relu", format_args!("tensor=({})", context(&tensor)))
    }

    /// Flex's `(alpha * x + beta).clamp(0, 1)`, one op on the device; unsupported inputs fail.
    pub fn hard_sigmoid(
        tensor: FloatTensor<TtBackend>,
        alpha: Scalar,
        beta: Scalar,
    ) -> FloatTensor<TtBackend> {
        use num_traits::ToPrimitive;
        let (a, b) = (
            alpha.to_f32().expect("a float"),
            beta.to_f32().expect("a float"),
        );
        let op = tt_kernels::tensor::Eltwise {
            kind: tt_kernels::sfpu::ops::kind_sfpu::HARD_SIGMOID,
            scalar: a,
            scalar2: b,
        };
        if let Some(t) = device_op(op, &tensor, None, None) {
            return t;
        }
        fail(
            "hard_sigmoid",
            format_args!("tensor=({})", context(&tensor)),
        )
    }

    /// Flex's `x >= 0 ? x : alpha * x`, one op on the device -- `alpha` the
    /// same shape, or a row of per-channel slopes; unsupported inputs fail.
    pub fn prelu(
        tensor: FloatTensor<TtBackend>,
        alpha: FloatTensor<TtBackend>,
    ) -> FloatTensor<TtBackend> {
        if let Some(t) = device_eltwise(
            tt_kernels::sfpu::ops::kind_sfpu::PRELU,
            0.0,
            &tensor,
            Some(&alpha),
        ) {
            return t;
        }
        fail(
            "prelu",
            format_args!("tensor=({}), alpha=({})", context(&tensor), context(&alpha)),
        )
    }

    // S4 (10.2e): one SFPU op each, as Flex's fused closures are.
    macro_rules! unary {
        ($name:ident, $kind:ident, $doc:literal) => {
            #[doc = $doc]
            pub fn $name(tensor: FloatTensor<TtBackend>) -> FloatTensor<TtBackend> {
                use tt_kernels::sfpu::ops::kind_sfpu;
                if let Some(t) = device_eltwise(kind_sfpu::$kind, 0.0, &tensor, None) {
                    return t;
                }
                fail(
                    stringify!($name),
                    format_args!("tensor=({})", context(&tensor)),
                )
            }
        };
    }
    macro_rules! binary {
        ($name:ident, $kind:ident, $doc:literal) => {
            #[doc = $doc]
            pub fn $name(
                a: FloatTensor<TtBackend>,
                grad: FloatTensor<TtBackend>,
            ) -> FloatTensor<TtBackend> {
                use tt_kernels::sfpu::ops::kind_sfpu;
                if a.shape() == grad.shape() {
                    if let Some(t) = device_eltwise(kind_sfpu::$kind, 0.0, &a, Some(&grad)) {
                        return t;
                    }
                }
                fail(
                    stringify!($name),
                    format_args!("a=({}), grad=({})", context(&a), context(&grad)),
                )
            }
        };
    }
    unary!(
        sigmoid,
        SIGMOID,
        "Flex's two-branch `sigmoid` on the device where the data is, within `ops::SIGMOID_BOUND`; unsupported inputs fail."
    );
    binary!(
        sigmoid_backward,
        SIGMOID_BACKWARD,
        "Flex's `g * s * (1 - s)`, exact, on the device where the data is; unsupported inputs fail."
    );
    unary!(
        gelu,
        GELU,
        "Flex's `0.5 x (1 + erf(x / sqrt 2))` on the device where the data is, within `ops::GELU_BOUND`; unsupported inputs fail."
    );
    binary!(
        gelu_backward,
        GELU_BACKWARD,
        "`g (Phi(x) + x phi(x))` on the device where the data is, within `ops::gelu_backward_bound`; unsupported inputs fail."
    );
    unary!(
        log_sigmoid,
        LOG_SIGMOID,
        "Flex's two-branch `log_sigmoid` on the device where the data is, within `ops::LOG_SIGMOID_BOUND`; unsupported inputs fail."
    );
    binary!(
        log_sigmoid_backward,
        LOG_SIGMOID_BACKWARD,
        "Flex's `g * sigmoid(-x)` on the device where the data is, within `ops::SIGMOID_BOUND` and the product's rounding; unsupported inputs fail."
    );
}

pub mod int {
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
    pub fn int_greater(
        lhs: TtTensor,
        rhs: TtTensor,
        out_dtype: burn_backend::BoolDType,
    ) -> TtTensor {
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
        super::broadcast_view(&tensor, &shape)
            .unwrap_or_else(|| expanded(&tensor, shape, "int_expand"))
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
}

pub mod bool {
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
}

pub mod quantized {
    use super::*;

    pub fn q_device(tensor: &QuantizedTensor<TtBackend>) -> Device<TtBackend> {
        tensor.device
    }

    pub fn q_to_device(
        tensor: QuantizedTensor<TtBackend>,
        device: &Device<TtBackend>,
    ) -> QuantizedTensor<TtBackend> {
        TtQTensor {
            shape: tensor.shape,
            scheme: tensor.scheme,
            device: *device,
        }
    }

    pub fn q_into_data(
        tensor: QuantizedTensor<TtBackend>,
    ) -> impl Future<Output = Result<TensorData, ExecutionError>> + Send {
        async move {
            Err(ExecutionError::WithContext {
                reason: format!("unsupported operation q_into_data: {}", context(&tensor)),
            })
        }
    }
}

pub mod transaction {
    use super::*;

    pub fn tr_execute(
        transaction: TransactionPrimitive<TtBackend>,
    ) -> impl Future<Output = Result<TransactionPrimitiveData, ExecutionError>> + Send {
        async move {
            let mut data = TransactionPrimitiveData::default();
            for t in transaction.read_floats {
                data.read_floats.push(float::float_into_data(t).await?);
            }
            for t in transaction.read_ints {
                data.read_ints.push(int::int_into_data(t).await?);
            }
            for t in transaction.read_bools {
                data.read_bools.push(bool::bool_into_data(t).await?);
            }
            for t in transaction.read_qfloats {
                data.read_qfloats.push(quantized::q_into_data(t).await?);
            }
            Ok(data)
        }
    }
}

#[cfg(test)]
mod softmax_rows_tests {
    use super::SoftmaxRows;

    #[test]
    fn softmax_rows_stored_values_keep_the_env_contract() {
        assert_eq!(SoftmaxRows::Off as u8, 0);
        assert_eq!(SoftmaxRows::On as u8, 1);
        assert_eq!(SoftmaxRows::Auto as u8, 2);
        assert_eq!(SoftmaxRows::from_stored(0), SoftmaxRows::Off);
        assert_eq!(SoftmaxRows::from_stored(1), SoftmaxRows::On);
        assert_eq!(SoftmaxRows::from_stored(2), SoftmaxRows::Auto);
        assert_eq!(SoftmaxRows::from_stored(u8::MAX), SoftmaxRows::Auto);
    }
}
