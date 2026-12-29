//! Qwen4's hashed n-gram embedding (PLE). The host side is the hash from token ids to table rows
//! ([`NgramHash`]) and the table itself ([`NgramTable`]). The layer that consumes the rows
//! ([`PleLayer`]) is ordinary Burn and runs on the card. The table stays in the memory-mapped
//! checkpoint on the SSD and is never uploaded whole: 160 million rows of 128 FP8 values, 20.5 GB
//! (ADR 0007). `TT_NGRAM_TABLE=ram` reads it into host memory at load instead, for a checkpoint on
//! a slow disk ([`TablePlacement`]); on the host either way, never on the card.
//!
//! A token's lookup reads 16 rows, one per hash head, decodes them to BF16, and concatenates them
//! to 2048 values ([`NgramTable::lookup`]). That is the only host computation the model has. The
//! projections, gates and convolution that consume it run on the card.
//!
//! The hash, from `transformers`' `Qwen4MoeTextNGramEmbedding` (`modeling_qwen4_moe.py` at
//! `08641c5b43aff7e606734299c606e3a62171bc5f`):
//! - **History.** `s_p(t)` is the token `p` places back, or EOS when an EOS lies between it and
//!   `t` (`_shift_right_ignore_eos`). A sequence starts after two EOS ids.
//! - **Mixing.** For order `n` (2 and 3), `mix_n = s_0 m_0 ^ s_1 m_1 ^ ... ^ s_(n-1) m_(n-1)`. Each
//!   multiplier `m_i` is odd and derived from the seed by splitmix64. It is bounded so every
//!   product is below 2^63, so `mix_n` is non-negative and torch's int64 `remainder` is plain `%`.
//! - **Rows.** Head `h` of order `n` reads row `mix_n % P_h + O_h`. `P_h` is the `(h+1)`th prime
//!   that is at least `ngram_vocab_base`, and `O_h` is the sum of the earlier moduli. The table's
//!   rows are those moduli's sum, padded to a multiple of `ngram_pad`.

mod hash;
mod keep_awake;
mod table;

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::{sigmoid, silu};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Distribution, Tensor};

use super::hyper::GroupedNorm;
use super::Qwen4Config;
use crate::short_conv::After;

pub use hash::{NgramContext, NgramHash};
pub use table::{NgramRows, NgramTable, SyntheticTable, TablePlacement};

/// The rows from which per-stream gating uses column slices instead of a 4-D reshape
/// (matching `hyper::SLICED_ROWS`).
const SLICED_ROWS: usize = 32;

/// The PLE layer (`Qwen4MoeTextPLELayer`). It turns a token's looked-up rows `e` (`[n, t,
/// ple_dim]`, from [`NgramTable::lookup`]) into an addition to the streams `x` (`[n, t,
/// streams * hidden]`):
/// - `k_s = norm_key(key_proj(e))_s` and `q_s = norm_query(x)_s`, one per stream;
/// - `v = value_proj(e)`, shared by the streams;
/// - `g_s = sum(k_s q_s) / sqrt(hidden)`, then the signed square root `sign(g) sqrt(max(|g|, 1e-6))`;
/// - `u_s = sigmoid(g_s) v`;
/// - the output is `u + silu(conv(norm_conv(u)))`. The convolution is causal, depthwise over
///   `streams * hidden` channels, with `kernel` taps `dilation` (the n-gram order) apart.
///
/// Everything is computed in F32.
#[derive(Module, Debug)]
pub struct PleLayer<B: Backend> {
    pub(crate) key_proj: Linear<B>,
    pub(crate) value_proj: Linear<B>,
    pub(crate) norm_key: GroupedNorm<B>,
    pub(crate) norm_query: GroupedNorm<B>,
    pub(crate) norm_conv: GroupedNorm<B>,
    /// The convolution's taps as the checkpoint stores them, `[channels, 1, kernel]`.
    pub(crate) conv1d: Param<Tensor<B, 3>>,
    streams: usize,
    hidden: usize,
    dilation: usize,
}

impl<B: Backend> PleLayer<B> {
    pub fn new(cfg: &Qwen4Config, device: &B::Device) -> Self {
        let (h, w) = (cfg.mixer.hidden, cfg.streams());
        let linear = |i, o| LinearConfig::new(i, o).with_bias(false).init(device);
        Self {
            key_proj: linear(cfg.ple_dim, w),
            value_proj: linear(cfg.ple_dim, h),
            norm_key: GroupedNorm::new(w, h, cfg.mixer.eps, device),
            norm_query: GroupedNorm::new(w, h, cfg.mixer.eps, device),
            norm_conv: GroupedNorm::new(w, h, cfg.mixer.eps, device),
            conv1d: Param::from_tensor(Tensor::random(
                [w, 1, cfg.ple_conv_kernel],
                Distribution::Normal(0.0, 0.1),
                device,
            )),
            streams: cfg.hc_count,
            hidden: h,
            dilation: cfg.ngram,
        }
    }

    /// The inputs the convolution carries between calls: `(kernel - 1) * dilation`.
    pub fn past(&self) -> usize {
        (self.conv1d.dims()[2] - 1) * self.dilation
    }

    /// A fresh sequence's convolution state, `[n, past, streams * hidden]` zeros in F32.
    pub fn state(&self, n: usize, device: &B::Device) -> Tensor<B, 3> {
        Tensor::zeros([n, self.past(), self.streams * self.hidden], device)
    }

    /// The addition to the streams `x` for the rows `rows`. `state` holds the convolution's last
    /// [`Self::past`] inputs, and becomes what `after` says of `[state, x]`'s convolution
    /// inputs.
    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        rows: Tensor<B, 3>,
        state: &mut Tensor<B, 3>,
        after: &After<B>,
    ) -> Tensor<B, 3> {
        let query = self.norm_query.forward(x);
        self.forward_with_query(query, rows, state, after)
    }

    /// [`Self::forward`] starting from already-normalised streams `query = norm_query(x)`.
    /// From [`SLICED_ROWS`] rows, per-stream dot products and gating stay on whole-tile column
    /// slices (avoiding the 4-D reshape and broadcast that produced 524,288 tiny reads).
    pub(crate) fn forward_with_query(
        &self,
        query: Tensor<B, 3>,
        rows: Tensor<B, 3>,
        state: &mut Tensor<B, 3>,
        after: &After<B>,
    ) -> Tensor<B, 3> {
        let [n, t, width] = query.dims();
        let (s, h) = (self.streams, self.hidden);
        let rows = rows.cast(DType::F32);
        let key = self.norm_key.forward(self.key_proj.forward(rows.clone()));
        let value = self.value_proj.forward(rows);
        let gated = if n * t < SLICED_ROWS {
            let key = key.reshape([n, t, s, h]);
            let query = query.reshape([n, t, s, h]);
            let g = (key * query).sum_dim(3).div_scalar((h as f64).sqrt());
            let g = g.clone().abs().clamp_min(1e-6).sqrt() * g.sign();
            (sigmoid(g) * value.unsqueeze_dim::<4>(2)).reshape([n, t, width])
        } else {
            let kq = key * query;
            let inv_sqrt_h = (h as f64).sqrt();
            let g_parts: Vec<Tensor<B, 3>> = (0..s)
                .map(|i| kq.clone().narrow(2, i * h, h).sum_dim(2))
                .collect();
            let g = Tensor::cat(g_parts, 2).div_scalar(inv_sqrt_h);
            let g = g.clone().abs().clamp_min(1e-6).sqrt() * g.sign();
            let sig = burn_tt::sigmoid(g);
            let parts: Vec<Tensor<B, 3>> = (0..s)
                .map(|i| value.clone() * sig.clone().narrow(2, i, 1))
                .collect();
            Tensor::cat(parts, 2)
        };
        let normed = self.norm_conv.forward(gated.clone());
        gated + self.convolve(normed, state, after)
    }

    /// Fuse the previous block's residual [`super::hyper::write`] with `self.norm_query` and
    /// run [`Self::forward_with_query`]: returns `(x_next, delta)`.
    pub(crate) fn write_and_forward(
        &self,
        x: Tensor<B, 3>,
        y: Tensor<B, 3>,
        w_prev: Tensor<B, 3>,
        rows: Tensor<B, 3>,
        state: &mut Tensor<B, 3>,
        after: &After<B>,
    ) -> (Tensor<B, 3>, Tensor<B, 3>) {
        let [n, t, _] = x.dims();
        if n * t >= SLICED_ROWS {
            if let Some((x_next, query)) = burn_tt::hyper_write_norm(
                &x,
                &y,
                &w_prev,
                &self.norm_query.scale(),
                self.streams,
                self.norm_query.eps(),
            ) {
                let delta = self.forward_with_query(query, rows, state, after);
                return (x_next, delta);
            }
        }
        let x_next = super::hyper::write(x, y, w_prev);
        let delta = self.forward(x_next.clone(), rows, state, after);
        (x_next, delta)
    }

    /// `silu` of the causal dilated depthwise convolution of `x` after `state`'s inputs:
    /// `out[i] = sum_j taps[j] [state, x][i + j dilation]`.
    fn convolve(
        &self,
        x: Tensor<B, 3>,
        state: &mut Tensor<B, 3>,
        after: &After<B>,
    ) -> Tensor<B, 3> {
        let [n, t, c] = x.dims();
        let past = self.past();
        let kernel = self.conv1d.dims()[2];
        let taps = self
            .conv1d
            .val()
            .cast(DType::F32)
            .reshape([c, kernel])
            .transpose()
            .unsqueeze::<3>();
        // As one op where the card takes it: the window never built.
        let carried = state.clone().cast(DType::F32);
        let epilogue = burn_tt::ConvEpilogue::Silu;
        if let Some(y) = burn_tt::causal_conv(&x, &carried, &taps, self.dilation, epilogue) {
            debug_assert_eq!(state.dims()[1], past);
            // The next state, F32 as the window's rows are.
            *state = carried;
            after.advance(state, x);
            return y;
        }
        let padded = crate::short_conv::window(&carried, x.clone());
        let tap = |j: usize| taps.clone().slice([0..1, j..j + 1, 0..c]);
        let at = |j: usize| {
            padded
                .clone()
                .slice([0..n, j * self.dilation..j * self.dilation + t, 0..c])
        };
        let mut out = at(0) * tap(0);
        for j in 1..kernel {
            out = out + at(j) * tap(j);
        }
        let y = silu(out);
        // The next state after the window's last reader: in place on the card where it can be.
        match after {
            After::Ending(rows) => *state = padded.select(1, rows.rows.clone()),
            After::Inputs => *state = x,
            After::Advanced => {
                debug_assert_eq!(state.dims()[1], past);
                crate::short_conv::advance(state, &padded, t)
            }
        }
        y
    }
}

#[cfg(test)]
mod tests;
