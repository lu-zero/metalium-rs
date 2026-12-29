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

mod accurate_matmul;
pub mod activation;
pub(crate) mod block_cache;
pub mod bool;
mod bounded_attention;
pub(crate) mod chosen;
mod conv;
mod ctc;
mod deform_conv;
pub(crate) mod delta_rule;
mod eltwise;
mod exact_matmul;
mod expert_combine;
pub mod float;
mod gather_scatter;
pub(crate) mod grouped_filter;
mod grouped_matmul;
mod hyper_connections;
pub(crate) mod index;
pub mod int;
mod interpolate;
mod matmul;
pub mod module;
mod nhwc;
pub(crate) mod norm;
mod pool;
pub mod quantized;
mod region;
pub(crate) mod rope;
pub(crate) mod rounded;
mod routed_matmul;
mod router;
pub(crate) mod sandwich;
mod scan;
pub(crate) mod short_conv;
pub(crate) mod sigmoid;
mod sink_attention;
mod sort;
mod storage_cast;
mod switches;
mod top_k;
pub mod transaction;
mod views;

pub use accurate_matmul::set_slicing as set_accurate_matmul_slicing;
pub use exact_matmul::set_chunk_products as set_exact_matmul_chunk_products;
pub use index::{kv_write_fused, set_kv_write_fused};

pub use bounded_attention::{
    attention_bounded, attention_bounded_folded, attention_bounded_on, BoundedBias, BoundedKeys,
    BOUNDED_MASKED,
};
pub use expert_combine::{combine_dense, select_dense, sum_cards};
pub use grouped_matmul::{
    matmul_grouped, matmul_grouped_dense, moe_grouped_fused, route_pages, DenseRows, Pages,
};
pub use hyper_connections::{hyper_read_mix, hyper_write_norm};
pub use routed_matmul::{matmul_routed, matmul_routed_pair, routed_rows_max};
pub use router::{row_products, top_k_pick_normalize};
pub use sink_attention::{
    attention_fallbacks_named, attention_online, attention_online_folded, attention_partials,
    attention_partials_folded, attention_sinks, attention_sinks_folded, ATTENTION_COMPOSED,
    ATTENTION_MAX_BLOCKS,
};
pub use switches::{
    pick_normalize, route_joined, set_argmax_row, set_attention_rows, set_pick_normalize,
    set_route_joined, set_softmax_rows, set_softmax_rows_auto, set_softmax_short, softmax_short,
};
pub use top_k::{fold_row, leave_out, top_k_ids};

pub(crate) use bounded_attention::BiasKind;
pub(crate) use eltwise::device_op_as;
pub(crate) use matmul::{
    bf16_matmul, bfp_matmul, matrix_float_op, packed_weight_matmul_as, packed_weight_matmul_into,
    wide_matmul,
};
pub(crate) use router::{pick_normalize_native, sum_products_native};
pub(crate) use storage_cast::{
    bfp_compute_input, bfp_compute_result, bfp_result_storage, cast_native, float_compute_dtype,
    float_compute_input,
};
pub(crate) use views::{expanded, flip_native, permute_with, reshaped, unfold_native};

use eltwise::{
    block_of, block_view, broadcast_pair, broadcast_shape, device_eltwise, device_eltwise_ungated,
    device_op, device_pow, mask_fill_native, mask_where_native, relaid, PowY,
};
use gather_scatter::{
    gather_native, scatter_add_native, select_add_native, select_blocks_native, select_native,
};
use matmul::materialized_batched_matmul;
use sink_attention::fallback_named;
use storage_cast::retyped;
use switches::{SoftmaxRows, ARGMAX_ROW, ATTENTION_ROWS, SOFTMAX_ROWS};
use views::{
    broadcast_view, device_view, mapped_native, pack_axis, repack_shape, resident_for_view,
    slice_assign_native, sliced_native, swapped_view,
};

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
