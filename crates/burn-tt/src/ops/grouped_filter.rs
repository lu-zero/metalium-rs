//! `burn_tt::grouped_filter`: a dynamic causal filter of two taps over blocks of rows, as one op of
//! the card's (`Session::grouped_filter`, `tt_kernels::grouped_filter`).

use burn_backend::{Backend, Shape};
use burn_tensor::{DType, Tensor, TensorPrimitive};
use std::any::{Any, TypeId};
use tt_kernels::grouped_filter::GROUP;
use tt_kernels::tensor::Elem;

use super::{bfp_compute_input, device_result_shaped, plain_dram};
use crate::server::GroupedFilter;
use crate::storage::StorageFormat;
use crate::{TtBackend, TtTensor};

/// The columns that share a projected coefficient in [`grouped_filter`].
pub const FILTER_GROUP: usize = GROUP;

/// Whether `device` has [`grouped_filter`] over `cols` columns in blocks of `block` rows: a `burn-tt`
/// device with GDDR execution. What a caller asks before it lays the fixed coefficients as tile rows.
pub fn grouped_filter_on<B: Backend>(device: &B::Device, cols: usize, block: usize) -> bool {
    let device: &dyn Any = device;
    tt_kernels::grouped_filter::takes(cols, block)
        && device
            .downcast_ref::<crate::TtDevice>()
            .is_some_and(|&d| crate::server::supports_dram(d))
}

/// `y[i] = add[i] + (fixed0 + k0[i]) x[i] + (fixed1 + k1[i]) x[i - 1]` over the rows of `x`, the sum of
/// `parts` (one or two, `[1, t, cols]`), in blocks of `block` rows, the first of which has no row
/// before it. `projected` is `[t, _]` F32: tap `n`'s `k`, one for each [`FILTER_GROUP`] columns, are its columns from
/// `taps[n]` on, whole tiles. The fixed coefficients are `[32, cols]` F32, every row the same. The
/// result is `out`, F32 or BF16.
///
/// The performance contract, not bit for bit the ops composed (`tt_kernels::grouped_filter`). `None`
/// under the reference contract, where the device has no such op ([`grouped_filter_on`]), or a shape or
/// dtype is another.
pub fn grouped_filter<B: Backend>(
    parts: &[&Tensor<B, 3>],
    projected: &Tensor<B, 2>,
    taps: [usize; 2],
    fixed: [&Tensor<B, 2>; 2],
    add: Option<&Tensor<B, 3>>,
    block: usize,
    out: DType,
) -> Option<Tensor<B, 3>> {
    let first = parts.first()?;
    let dims @ [one, t, cols] = first.dims();
    let device: Box<dyn Any> = Box::new(first.device());
    let reorders = device
        .downcast_ref::<crate::TtDevice>()
        .is_some_and(|&d| crate::numerics::reorders(d));
    let [rows, width] = projected.dims();
    let takes = reorders
        && one == 1
        && t > 0
        && t % block.max(1) == 0
        && parts.len() <= 2
        && parts
            .iter()
            .all(|p| p.dims() == dims && p.dtype() == first.dtype())
        && matches!(
            (first.dtype(), parts.len()),
            (DType::F32, _) | (DType::BF16, 2)
        )
        && rows == t
        && taps
            .iter()
            .all(|k| k % 32 == 0 && k + cols / GROUP <= width)
        && projected.dtype() == DType::F32
        && fixed
            .iter()
            .all(|f| f.dims() == [32, cols] && f.dtype() == DType::F32)
        && add.is_none_or(|z| z.dims() == dims && z.dtype() == DType::F32)
        && matches!(out, DType::F32 | DType::BF16)
        && grouped_filter_on::<B>(&first.device(), cols, block);
    if !takes {
        return None;
    }
    let shape = GroupedFilter {
        taps,
        add: add.is_some(),
        block,
        out: match out {
            DType::BF16 => Elem::BF16,
            _ => Elem::F32,
        },
    };
    let mut inputs: Vec<Box<dyn Any>> = vec![Box::new(projected.clone())];
    inputs.extend(fixed.map(|f| Box::new(f.clone()) as Box<dyn Any>));
    inputs.extend(
        add.into_iter()
            .chain(parts.iter().copied())
            .map(|t| Box::new(t.clone()) as Box<dyn Any>),
    );
    let made: Box<dyn Any> = if TypeId::of::<B>() == TypeId::of::<TtBackend>() {
        let inputs = inputs.into_iter().map(primitive::<TtBackend>);
        boxed::<TtBackend>(native(
            inputs.collect::<Option<_>>()?,
            shape,
            dims,
            width,
            out,
        ))
    } else {
        fused(inputs, shape, dims, width, out)?
    };
    made.downcast::<Tensor<B, 3>>().ok().map(|t| *t)
}

/// The float primitive of rows or coefficients on `B`.
fn primitive<B: Backend>(t: Box<dyn Any>) -> Option<B::FloatTensorPrimitive> {
    let t = match t.downcast::<Tensor<B, 3>>() {
        Ok(t) => t.into_primitive(),
        Err(t) => t.downcast::<Tensor<B, 2>>().ok()?.into_primitive(),
    };
    match t {
        TensorPrimitive::Float(t) => Some(t),
        _ => None,
    }
}

fn boxed<B: Backend>(t: B::FloatTensorPrimitive) -> Box<dyn Any> {
    Box::new(Tensor::<B, 3>::from_primitive(TensorPrimitive::Float(t)))
}

#[cfg(feature = "fusion")]
fn fused(
    inputs: Vec<Box<dyn Any>>,
    shape: GroupedFilter,
    dims: [usize; 3],
    width: usize,
    out: DType,
) -> Option<Box<dyn Any>> {
    use crate::Tt;
    let inputs: Vec<_> = inputs
        .into_iter()
        .map(primitive::<Tt>)
        .collect::<Option<_>>()?;
    let made = crate::fusion::custom::register(
        "burn-tt:grouped_filter",
        inputs,
        &[(Shape::new(dims), out)],
        std::sync::Arc::new(move |desc, h| {
            let inputs = desc.inputs.iter();
            let inputs = inputs.map(|t| h.get_float_tensor::<TtBackend>(t)).collect();
            let made = native(inputs, shape, dims, width, out);
            h.register_float_tensor::<TtBackend>(&desc.outputs[0].id, made);
        }),
    );
    made.into_iter().next().map(boxed::<Tt>)
}

#[cfg(not(feature = "fusion"))]
fn fused(
    _: Vec<Box<dyn Any>>,
    _: GroupedFilter,
    _: [usize; 3],
    _: usize,
    _: DType,
) -> Option<Box<dyn Any>> {
    None
}

/// The op on the device: `inputs` the projected coefficients, the fixed ones, the stream added and the
/// parts, as `Engine::grouped_filter` takes them.
fn native(
    inputs: Vec<TtTensor>,
    shape: GroupedFilter,
    dims @ [_, t, cols]: [usize; 3],
    width: usize,
    out: DType,
) -> TtTensor {
    let _op = crate::report::enter("grouped_filter", true);
    let device = inputs[0].device;
    // Two parts are read in one format, F32, BF16 or BFP8; the rest is F32's.
    let first = 3 + usize::from(shape.add);
    let format = inputs[first].storage_format();
    let parts = inputs.len() == first + 2
        && matches!(format, StorageFormat::F32 | StorageFormat::Bfp8)
        && inputs[first + 1].storage_format() == format;
    let held: Vec<_> = inputs
        .into_iter()
        .enumerate()
        .map(|(i, x)| {
            let x = if parts && i >= first {
                x
            } else {
                bfp_compute_input(x)
            };
            let dims = match i {
                0 => [t, width],
                1 | 2 => [32, cols],
                _ => [t, cols],
            };
            let flat = <TtBackend as burn_backend::ops::FloatTensorOps<TtBackend>>::float_reshape(
                x,
                Shape::new(dims),
            );
            plain_dram(&flat)
        })
        .collect();
    let ids: Vec<_> = held.iter().map(|d| d.buffer.id).collect();
    let (id, stored) = crate::server::grouped_filter(device, ids, shape, [t, cols]);
    crate::report::made(true);
    device_result_shaped(device, id, stored, Shape::new(dims), out)
}
