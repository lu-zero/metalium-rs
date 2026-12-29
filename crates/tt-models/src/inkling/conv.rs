//! The short causal convolutions, over the hidden width and over the keys and values, and their
//! state.

use burn::module::{Module, Param};
use burn::nn::Linear;
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor};

#[cfg(doc)]
use super::attention::KvSlot;
use super::config::InklingConfig;
#[cfg(doc)]
use super::Inkling;
use crate::llama::project;

/// A depthwise causal convolution's taps, `[channels, 1, kernel]` (PyTorch `Conv1d`), and once
/// prepared ([`Inkling::prepared`]) as rows, `[1, kernel, channels]`, row `j` the tap of the window's
/// `j`th input (the oldest first).
#[derive(Module, Debug)]
pub struct Conv<B: Backend> {
    pub(super) weight: Param<Tensor<B, 3>>,
    pub(super) taps: Option<Param<Tensor<B, 3>>>,
}

impl<B: Backend> Conv<B> {
    pub(super) fn prepare(&mut self) {
        if self.taps.is_none() {
            self.taps = Some(Param::from_tensor(taps_of(&self.weight)));
        }
    }
}

/// A `[channels, 1, kernel]` weight's taps as rows, `[1, kernel, channels]`.
fn taps_of<B: Backend>(weight: &Param<Tensor<B, 3>>) -> Tensor<B, 3> {
    let w = weight.val().cast(DType::F32);
    let [c, _, kernel] = w.dims();
    let rows = w.reshape([c, kernel]).transpose();
    Tensor::cat(
        (0..kernel)
            .map(|j| rows.clone().narrow(0, j, 1).reshape([1, 1, c]))
            .collect(),
        1,
    )
}

/// A key or value convolution: static taps (sliding layers, `weight`), or static taps by lag
/// (`static_w`, `[kernel, channels]`, lag 0 the current token) plus a per-token, per-head projection
/// of the input (`weight_proj`, `[hidden] -> [kv_heads kernel]`) in the full layers.
#[derive(Module, Debug)]
pub struct KvConv<B: Backend> {
    pub(super) weight: Option<Param<Tensor<B, 3>>>,
    pub(super) static_w: Option<Param<Tensor<B, 2>>>,
    pub(super) weight_proj: Option<Linear<B>>,
    /// Prepared: the static taps as rows, `[1, kernel, channels]`, the oldest input's first.
    pub(super) taps: Option<Param<Tensor<B, 3>>>,
    /// Prepared where the taps are dynamic (`weight_proj`): the static taps by head, `[1, kernel,
    /// kv_heads, head_dim]`, to which a decode row's dynamic taps add as a column a head.
    pub(super) heads: Option<Param<Tensor<B, 4>>>,
}

impl<B: Backend> KvConv<B> {
    pub(super) fn prepare(&mut self, kv_heads: usize) {
        if self.taps.is_some() {
            return;
        }
        let taps = match (&self.weight, &self.static_w) {
            (Some(w), _) => taps_of(w),
            (None, Some(s)) => {
                // `static_w` is by lag (row 0 the current token): reversed into window order.
                let s = s.val().cast(DType::F32);
                let [k, c] = s.dims();
                Tensor::cat(
                    (0..k)
                        .map(|j| s.clone().narrow(0, k - 1 - j, 1).reshape([1, 1, c]))
                        .collect(),
                    1,
                )
            }
            _ => unreachable!("a convolution has taps"),
        };
        if self.weight_proj.is_some() {
            let [_, k, c] = taps.dims();
            let heads = taps.clone().reshape([1, k, kv_heads, c / kv_heads]);
            self.heads = Some(Param::from_tensor(heads));
        }
        self.taps = Some(Param::from_tensor(taps));
    }
}

impl<B: Backend> Conv<B> {
    /// `(conv(x) + x) / sqrt(kernel + 1)` (`Inkling2LoopShortConvolution`).
    pub(super) fn forward(
        &self,
        x: Tensor<B, 3>,
        state: &mut Tensor<B, 3>,
        carry: Option<&crate::short_conv::Carry<B>>,
    ) -> Tensor<B, 3> {
        let taps = self
            .taps
            .as_ref()
            .map_or_else(|| taps_of(&self.weight), |t| t.val());
        let kernel = taps.dims()[1];
        crate::short_conv::residual(x, state, taps, None, ((kernel + 1) as f64).sqrt(), carry)
    }
}

impl<B: Backend> KvConv<B> {
    /// The key or value convolution of `x` (the projection, `[1, t, kv]`), with `input` (the
    /// projection's input) for the dynamic taps.
    pub(super) fn forward(
        &self,
        cfg: &InklingConfig,
        x: Tensor<B, 3>,
        input: Tensor<B, 3>,
        state: &mut Tensor<B, 3>,
        carry: Option<&crate::short_conv::Carry<B>>,
    ) -> Tensor<B, 3> {
        let k = cfg.conv_kernel;
        let prepared = match &self.taps {
            Some(_) => None,
            None => {
                let mut prepared = self.clone();
                prepared.prepare(cfg.kv_heads);
                Some(prepared)
            }
        };
        let this = prepared.as_ref().unwrap_or(self);
        let taps = this.taps.as_ref().expect("prepared").val();
        let Some(proj) = &self.weight_proj else {
            return crate::short_conv::residual(
                x,
                state,
                taps,
                None,
                ((k + 1) as f64).sqrt(),
                carry,
            );
        };
        let [_, t, c] = x.dims();
        let kh = cfg.kv_heads;
        let per_head = c / kh;
        // `dynamic[t, head, lag]`, lag 0 the current token; input `j` of the window is
        // `kernel - 1 - j` tokens back.
        let dynamic = project(input, proj).cast(DType::F32).reshape([1, t, kh, k]);
        let scale = ((2 * k + 1) as f64).sqrt();
        if t == 1 {
            // A decode row's taps at once: `dynamic`'s lags in window order (`flip`), a column a
            // head, added to the static taps by head -- the sums the rows below make, as one op.
            let heads = this.heads.as_ref().expect("prepared").val();
            let lags = dynamic.flip([3]).swap_dims(2, 3).reshape([1, k, kh, 1]);
            let taps = (heads + lags).reshape([1, k, c]);
            return crate::short_conv::residual(x, state, taps, None, scale, carry);
        }
        let extra = |j: usize| {
            dynamic
                .clone()
                .narrow(3, k - 1 - j, 1)
                .expand([1, t, kh, per_head])
                .reshape([1, t, c])
        };
        crate::short_conv::residual(x, state, taps, Some(&extra), scale, carry)
    }
}

/// One visit's state: its keys and values (as its [`KvSlot`] keeps them) and four convolution
/// states (key, value, after the attention, after the MoE), `[1, kernel - 1, channels]`.
#[derive(Clone)]
pub struct Convs<B: Backend> {
    pub k: Tensor<B, 3>,
    pub v: Tensor<B, 3>,
    pub attn: Tensor<B, 3>,
    pub mlp: Tensor<B, 3>,
}

impl<B: Backend> Convs<B> {
    pub(super) fn zeros(cfg: &InklingConfig, device: &B::Device) -> Self {
        let past = cfg.conv_kernel - 1;
        let kv = cfg.kv_heads * cfg.head_dim;
        let z = |c: usize| Tensor::zeros([1, past, c], (device, DType::F32));
        Self {
            k: z(kv),
            v: z(kv),
            attn: z(cfg.hidden),
            mlp: z(cfg.hidden),
        }
    }
}
