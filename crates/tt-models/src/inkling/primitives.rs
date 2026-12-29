//! What the layers are built of: initialisers, RMS norms, clips, caps and scales.

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Distribution, Tensor};

pub(super) fn linear<B: Backend>(inp: usize, out: usize, device: &B::Device) -> Linear<B> {
    LinearConfig::new(inp, out).with_bias(false).init(device)
}

pub(super) fn param<B: Backend, const D: usize>(
    shape: [usize; D],
    device: &B::Device,
) -> Param<Tensor<B, D>> {
    Param::from_tensor(Tensor::random(
        shape,
        Distribution::Normal(0.0, 0.2),
        device,
    ))
}
#[cfg(doc)]
use super::Inkling;

/// `x rsqrt(mean(x^2) + eps)` over the last dimension, in F32 (`Inkling2LoopUnweightedRMSNorm`).
fn rms<B: Backend, const D: usize>(x: Tensor<B, D>, eps: f64) -> Tensor<B, D> {
    let x = x.cast(DType::F32);
    let mean_square = (x.clone() * x.clone()).mean_dim(D - 1);
    x * mean_square.add_scalar(eps).sqrt().recip()
}

/// [`rms`] as one op on the card (`burn_tt::rms_norm` with a scale of ones, `ones` as wide as `x`'s
/// last dimension), the composition elsewhere.
pub(super) fn unit<B: Backend, const D: usize>(
    x: Tensor<B, D>,
    ones: &Tensor<B, 1>,
    eps: f64,
) -> Tensor<B, D> {
    let x = x.cast(DType::F32);
    if let Some(y) = burn_tt::rms_norm(&x, ones, eps) {
        return y;
    }
    rms(x, eps)
}

/// The scales of ones [`unit`] norms with, made once on the model's device (a step makes no
/// constant): as wide as the hidden state and as a head ([`Inkling`]'s `ones_*`).
#[derive(Clone, Debug)]
pub struct Ones<B: Backend> {
    pub(super) hidden: Tensor<B, 1>,
    pub(super) head: Tensor<B, 1>,
}

/// `x min(threshold / (|x| + 1e-6), 1)`, `|x|` the L2 norm over the last dimension
/// (`Inkling2LoopL2Clip`).
pub(super) fn l2_clip<B: Backend, const D: usize>(x: Tensor<B, D>, threshold: f64) -> Tensor<B, D> {
    let norm = (x.clone() * x.clone()).sum_dim(D - 1).sqrt();
    x * norm
        .add_scalar(1e-6)
        .recip()
        .mul_scalar(threshold)
        .clamp_max(1.0)
}

/// `c tanh(x / c)`.
pub(super) fn softcap<B: Backend, const D: usize>(x: Tensor<B, D>, cap: f64) -> Tensor<B, D> {
    x.div_scalar(cap).tanh().mul_scalar(cap)
}

/// An RMSNorm with a scale: `weight rms(x)` in F32 (`Inkling2LoopRMSNorm`).
#[derive(Module, Debug)]
pub struct Norm<B: Backend> {
    weight: Param<Tensor<B, 1>>,
    eps: f64,
}

impl<B: Backend> Norm<B> {
    pub(super) fn new(width: usize, eps: f64, device: &B::Device) -> Self {
        Self {
            weight: Param::from_tensor(Tensor::random(
                [width],
                Distribution::Normal(1.0, 0.1),
                device,
            )),
            eps,
        }
    }

    pub(super) fn forward<const D: usize>(&self, x: Tensor<B, D>) -> Tensor<B, D> {
        let scale = self.weight.val().cast(DType::F32);
        if let Some(y) = burn_tt::rms_norm(&x, &scale, self.eps) {
            return y;
        }
        rms(x, self.eps) * scale.unsqueeze::<D>()
    }
}

/// A learned per-head scale before an L2 clip (`q_l2_clip`, `rel_l2_clip`): `[heads, width]`.
#[derive(Module, Debug)]
pub struct Scale<B: Backend> {
    pub(super) scale: Param<Tensor<B, 2>>,
}
