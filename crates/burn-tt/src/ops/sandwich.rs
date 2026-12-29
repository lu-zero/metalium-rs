//! `burn_tt::sum_norm_add`: what lies between two products of a decoder with sandwich norms, as one
//! op of the card's (`Session::sum_norm_add`, `tt_kernels::sandwich`).

use burn_backend::{Backend, Shape};
use burn_tensor::{DType, Tensor, TensorPrimitive};
use std::any::{Any, TypeId};
use tt_kernels::tensor::Elem;

use super::{bfp_compute_input, device_result_shaped, plain_dram};
use crate::storage::StorageFormat;
use crate::{TtBackend, TtTensor};

/// A scale an RMSNorm multiplies by, `[32, cols]` F32 and every row the same (a tile row, as the
/// card's op reads it), and its epsilon.
#[derive(Clone, Copy, Debug)]
pub struct NormScale<'a, B: Backend> {
    pub scale: &'a Tensor<B, 2>,
    pub eps: f64,
}

/// Whether `device` has [`sum_norm_add`] over streams of `cols` columns: a `burn-tt` device with GDDR
/// execution. What a caller asks before it lays its scales as tile rows.
pub fn sum_norm_add_on<B: Backend>(device: &B::Device, cols: usize) -> bool {
    let device: &dyn Any = device;
    tt_kernels::sandwich::takes(cols)
        && device
            .downcast_ref::<crate::TtDevice>()
            .is_some_and(|&d| crate::server::supports_dram(d))
}

/// `y = x + rms_norm(a + b) scale` over streams `[n, t, cols]`, and with `then` (the next norm and
/// the dtype its product reads, F32 or BF16) `rms_norm(y) scale`: the performance contract, not bit
/// for bit the ops composed (`tt_kernels::sandwich`). The parts F32 or both BF16, `x` F32; two F32
/// parts stored BFP8 ([`crate::matmul_stored`]) are read as they lie. `None`
/// under the reference contract, where the device has no such op ([`sum_norm_add_on`]), or a shape
/// or dtype is another.
#[allow(clippy::type_complexity)]
pub fn sum_norm_add<B: Backend>(
    [a, b]: [&Tensor<B, 3>; 2],
    norm: NormScale<'_, B>,
    x: &Tensor<B, 3>,
    then: Option<(NormScale<'_, B>, DType)>,
) -> Option<(Tensor<B, 3>, Option<Tensor<B, 3>>)> {
    let dims = x.dims();
    let [n, t, cols] = dims;
    let device: Box<dyn Any> = Box::new(x.device());
    let reorders = device
        .downcast_ref::<crate::TtDevice>()
        .is_some_and(|&d| crate::numerics::reorders(d));
    let scaled =
        |s: &NormScale<'_, B>| s.scale.dims() == [32, cols] && s.scale.dtype() == DType::F32;
    let takes = reorders
        && n * t > 0
        && a.dims() == dims
        && b.dims() == dims
        && a.dtype() == b.dtype()
        && matches!(a.dtype(), DType::F32 | DType::BF16)
        && x.dtype() == DType::F32
        && scaled(&norm)
        && then
            .as_ref()
            .is_none_or(|(s, out)| scaled(s) && matches!(out, DType::F32 | DType::BF16))
        && sum_norm_add_on::<B>(&x.device(), cols);
    if !takes {
        return None;
    }
    let out = then.as_ref().map(|t| t.1);
    let eps = [
        norm.eps as f32,
        then.as_ref().map_or(0.0, |t| t.0.eps as f32),
    ];
    let mut inputs: Vec<Box<dyn Any>> = vec![
        Box::new(a.clone()),
        Box::new(b.clone()),
        Box::new(x.clone()),
    ];
    let scales = [Some(&norm), then.as_ref().map(|t| &t.0)];
    for s in scales.into_iter().flatten() {
        inputs.push(Box::new(s.scale.clone()));
    }
    let made: Vec<Box<dyn Any>> = if TypeId::of::<B>() == TypeId::of::<TtBackend>() {
        let inputs = inputs.into_iter().map(primitive::<TtBackend>);
        let made = native(inputs.collect::<Option<_>>()?, eps, dims, out);
        made.into_iter().map(boxed::<TtBackend>).collect()
    } else {
        fused(inputs, eps, dims, out)?
    };
    let mut made = made.into_iter().map(|t| t.downcast::<Tensor<B, 3>>());
    let y = *made.next()?.ok()?;
    let normed = match out {
        Some(_) => Some(*made.next()?.ok()?),
        None => None,
    };
    Some((y, normed))
}

/// The float primitive of a stream or a scale on `B`.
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
    eps: [f32; 2],
    dims: [usize; 3],
    out: Option<DType>,
) -> Option<Vec<Box<dyn Any>>> {
    use crate::Tt;
    let inputs: Vec<_> = inputs
        .into_iter()
        .map(primitive::<Tt>)
        .collect::<Option<_>>()?;
    let outputs: Vec<(Shape, DType)> = std::iter::once(DType::F32)
        .chain(out)
        .map(|dtype| (Shape::new(dims), dtype))
        .collect();
    let made = crate::fusion::custom::register(
        "burn-tt:sum_norm_add",
        inputs,
        &outputs,
        std::sync::Arc::new(move |desc, h| {
            let inputs = desc.inputs.iter();
            let inputs = inputs.map(|t| h.get_float_tensor::<TtBackend>(t)).collect();
            let made = native(inputs, eps, dims, out);
            for (t, made) in desc.outputs.iter().zip(made) {
                h.register_float_tensor::<TtBackend>(&t.id, made);
            }
        }),
    );
    Some(made.into_iter().map(boxed::<Tt>).collect())
}

#[cfg(not(feature = "fusion"))]
fn fused(
    _: Vec<Box<dyn Any>>,
    _: [f32; 2],
    _: [usize; 3],
    _: Option<DType>,
) -> Option<Vec<Box<dyn Any>>> {
    None
}

/// The op on the device: `inputs` the parts, the stream, the scale and the next norm's.
fn native(
    inputs: Vec<TtTensor>,
    eps: [f32; 2],
    dims @ [n, t, cols]: [usize; 3],
    out: Option<DType>,
) -> Vec<TtTensor> {
    let _op = crate::report::enter("sum_norm_add", true);
    let device = inputs[0].device;
    // The parts are read in one format, F32, BF16 or BFP8; the rest is F32's.
    let format = inputs[0].storage_format();
    let parts = matches!(format, StorageFormat::F32 | StorageFormat::Bfp8)
        && inputs[1].storage_format() == format;
    let held: Vec<_> = inputs
        .into_iter()
        .enumerate()
        .map(|(i, x)| {
            let x = if parts && i < 2 {
                x
            } else {
                bfp_compute_input(x)
            };
            let rows = if i < 3 { n * t } else { 32 };
            let flat = <TtBackend as burn_backend::ops::FloatTensorOps<TtBackend>>::float_reshape(
                x,
                Shape::new([rows, cols]),
            );
            plain_dram(&flat)
        })
        .collect();
    let ids: Vec<_> = held.iter().map(|d| d.buffer.id).collect();
    let then = out.map(|dtype| match dtype {
        DType::BF16 => Elem::BF16,
        _ => Elem::F32,
    });
    let made = crate::server::sum_norm_add(device, ids, eps, then, [n * t, cols]);
    crate::report::made(true);
    let dtypes = std::iter::once(DType::F32).chain(out);
    made.into_iter()
        .zip(dtypes)
        .map(|((id, stored), dtype)| {
            device_result_shaped(device, id, stored, Shape::new(dims), dtype)
        })
        .collect()
}
