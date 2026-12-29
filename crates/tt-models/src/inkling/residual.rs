//! Attention residuals, and the gates that mix in the messages between passes.

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor};

use super::primitives::{unit, Ones};
use crate::llama::project;

/// A message gate (`controllers.*`): `(1 - tanh(z F)) x + tanh(z G) m`, `z = [rms(x); rms(m)] D`.
#[derive(Module, Debug)]
pub struct Gate<B: Backend> {
    pub(super) down: Linear<B>,
    pub(super) forget: Linear<B>,
    pub(super) gain: Linear<B>,
}

#[derive(Module, Debug)]
pub struct Controllers<B: Backend> {
    pub(super) attn: Gate<B>,
    pub(super) k: Gate<B>,
    pub(super) v: Gate<B>,
    pub(super) mlp: Gate<B>,
}

// ---------------------------------------------------------------------------------------------
// Attention residuals, messages and convolutions.

/// `transformers`' `Inkling2LoopBlockAttentionResidual`: for each query (`queries`, `[q, hidden]`),
/// the softmax mix (scaled by `hidden^-0.5`) of `normed`, the states already RMS-normalised (each
/// `[1, t, hidden]`, [`unit`]), as `[1, t, hidden]` each.
pub fn attention_residual<B: Backend>(
    queries: Tensor<B, 2>,
    normed: &[Tensor<B, 3>],
) -> Vec<Tensor<B, 3>> {
    let [nq, h] = queries.dims();
    let [_, t, _] = normed[0].dims();
    if t > 1 {
        return attention_residual_rows(queries, normed);
    }
    // `[1, t, n, h]`: the position as the batch, the states as the keys and values, as the
    // reference's `eager_attention_forward` takes them.
    let stacked = Tensor::cat(
        normed
            .iter()
            .map(|s| s.clone().reshape([1, t, 1, h]))
            .collect(),
        2,
    );
    let q = queries.cast(DType::F32).reshape([1, 1, nq, h]);
    let q = if t == 1 { q } else { q.expand([1, t, nq, h]) };
    let scores = q
        .matmul(stacked.clone().swap_dims(2, 3))
        .mul_scalar((h as f64).powf(-0.5));
    let mixed = burn::tensor::activation::softmax(scores, 3).matmul(stacked); // [1, t, nq, h]
    (0..nq)
        .map(|q| mixed.clone().narrow(2, q, 1).reshape([1, t, h]))
        .collect()
}

/// [`attention_residual`] over `t > 1` rows without a product a position: each
/// state's scores for every row at once, `normed_n [t, h] x queries^T [h, nq]`, the softmax over the
/// `n` states element by element, and each query's mix `sum_n p_n[:, q] * normed_n`. The same dot
/// products over `h` as the per-position form; the softmax's sums run over the states in order
/// (ADR 0008: held to the base model, not to the per-position form's bits). Every op works on whole
/// tiles, where the per-position form's batched products read rows in pieces of ~62 bytes
/// (11% of a full-attention visit's trace entries at 32-row chunks).
pub(super) fn attention_residual_rows<B: Backend>(
    queries: Tensor<B, 2>,
    normed: &[Tensor<B, 3>],
) -> Vec<Tensor<B, 3>> {
    let [nq, h] = queries.dims();
    let [_, t, _] = normed[0].dims();
    let states: Vec<Tensor<B, 2>> = normed.iter().map(|s| s.clone().reshape([t, h])).collect();
    let qt = queries.cast(DType::F32).transpose();
    let scale = (h as f64).powf(-0.5);
    let scores: Vec<Tensor<B, 2>> = states
        .iter()
        .map(|s| s.clone().matmul(qt.clone()).mul_scalar(scale))
        .collect();
    let top = scores[1..]
        .iter()
        .fold(scores[0].clone(), |m, s| m.max_pair(s.clone()));
    let e: Vec<Tensor<B, 2>> = scores
        .into_iter()
        .map(|s| (s - top.clone()).exp())
        .collect();
    let den = e[1..].iter().fold(e[0].clone(), |d, x| d + x.clone());
    let p: Vec<Tensor<B, 2>> = e.into_iter().map(|x| x / den.clone()).collect();
    (0..nq)
        .map(|q| {
            let mixed = states
                .iter()
                .zip(&p)
                .map(|(s, p)| s.clone() * p.clone().narrow(1, q, 1))
                .reduce(|a, b| a + b)
                .expect("a state");
            mixed.reshape([1, t, h])
        })
        .collect()
}

impl<B: Backend> Gate<B> {
    /// `(1 - tanh(z F)) x + tanh(z G) m`, `z = [rms(x); rms(m)] D`, `ux` the caller's `rms(x)`
    /// (gates of one `x` share it: one norm, not one a gate).
    pub(super) fn forward(
        &self,
        x: Tensor<B, 3>,
        ux: Tensor<B, 3>,
        m: Tensor<B, 3>,
        ones: &Ones<B>,
        eps: f64,
    ) -> Tensor<B, 3> {
        let z = Tensor::cat(vec![ux, unit(m.clone(), &ones.hidden, eps)], 2);
        let z = project(z, &self.down);
        let forget = project(z.clone(), &self.forget).tanh();
        let gain = project(z, &self.gain).tanh();
        (forget.neg().add_scalar(1.0)) * x + gain * m
    }
}
