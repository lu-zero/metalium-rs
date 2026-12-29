//! DFlash-2, Muse Glimmer 1.5's own draft for speculative decoding
//! (`meta-models/Muse-Glimmer-1.5-30B-assistant`; `crates/tt-models/src/glimmer/README.md`): five
//! layers that read the target's hidden states and propose a whole block of tokens in one pass.
//!
//! Transcribed from the authors' implementation (`z-lab/dflash`, `dflash/model.py`, commit
//! `07ebd93db9f472af339b644bb70221ad8428328a`, which Meta carries as the reference of its own port),
//! and held to the transcription in `crates/tt-models/reference/glimmer_dflash_reference.py`:
//!
//! - **Target features.** The target's residual stream leaving layers 1, 13, 25, 37 and 49, not
//!   normed, one row a committed token ([`Glimmer::hidden_with_taps`]). `fc` maps the five,
//!   concatenated, to one width, and `hidden_norm` norms the result.
//! - **Context keys and values.** Every layer projects that one feature with the `k_proj` and `v_proj`
//!   its block uses; the keys are head-normed and rotated at the token's position. Only committed
//!   tokens enter. They depend on nothing the draft computes, so they are kept, in a ring of the
//!   window ([`Context`]).
//! - **The block.** The anchor (the last token chosen, not yet in the target) and copies of the mask
//!   token, at the positions after the committed ones, embedded by the target's table **without** the
//!   norm the target puts after it. Attention is bidirectional over the block, and sees the context
//!   rows fewer than `window` positions before each query.
//! - **Grouped dynamic causal convolution** ([`Conv`]) around the attention and around the MLP: a
//!   two-tap filter over the block's rows, whose coefficients are a fixed part a channel and a part a
//!   group of 16 channels projected from the sublayer's normed input. One filter runs on that input,
//!   the other on the sublayer's output. The first row has no row before it.
//! - **The selector.** The target's head gives the 16 likeliest tokens after each row but the first.
//!   A pair of tokens at two adjacent rows scores
//!   `logit(b) + sum_r before[a]_r (project(h) )_r after[b]_r`, and the draft is the greedy walk over
//!   the candidates from the anchor ([`Lattice`]).
//!
//! The draft shares the target's table and head, so [`DFlashDrafter`] borrows the target. Every shape
//! is fixed by the block's length: the ring, the mask and the lattice, whose best successor of each
//! candidate the device computes, so that the host only follows `block - 1` indices.

mod drafter;

use burn::module::{Module, Param};
use burn::nn::Linear;
use burn::tensor::activation::silu;
use burn::tensor::backend::Backend;
use burn::tensor::{Bool, Distribution, Tensor};

use super::grouped_attention;
use crate::gemma4::{Norm, ToF32};
use crate::llama::project;
use crate::load::{load_safetensors, weights_path, Layout, LoadError, Loaded};
use crate::qwen35::linear;
use crate::rope::Rope;

pub use drafter::{Context, DFlashDrafter, GlimmerVerifier, Lattice, Read};

/// The draft's shape (its `config.json`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DFlashConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// The MLP's inner width.
    pub ff: usize,
    pub eps: f64,
    pub rope_theta: f64,
    /// A row sees the context fewer than this many positions before it (`sliding_window`).
    pub window: usize,
    /// The longest block, the anchor included: `block - 1` drafts (`block_size`).
    pub block: usize,
    /// The token of the rows to be drafted (`mask_token_id`).
    pub mask_token: i32,
    /// The target's layers whose output the draft reads (`target_layer_ids`).
    pub taps: &'static [usize],
    /// The convolution's taps, and the channels that share a projected coefficient
    /// (`conv_kernel_size`, `conv_group_size`).
    pub conv_taps: usize,
    pub conv_group: usize,
    /// The selector's width and its candidates a row (`selector_rank`, `selector_top_k`).
    pub rank: usize,
    pub candidates: usize,
    pub vocab: usize,
    /// What the head's logits are multiplied by before the selector adds to them
    /// (`output_multiplier`, 1 where the configuration has none), and their soft cap
    /// (`final_logit_softcapping`).
    pub logit_scale: f64,
    pub logit_cap: Option<f64>,
}

/// `meta-models/Muse-Glimmer-1.5-30B-assistant`. Its configuration gives neither `output_multiplier`
/// nor `final_logit_softcapping`, so the head's logits go to the selector as they are, unlike the
/// target's own.
pub const MUSE_GLIMMER_1_5_DFLASH: DFlashConfig = DFlashConfig {
    hidden: 6656,
    layers: 5,
    heads: 32,
    kv_heads: 8,
    head_dim: 128,
    ff: 19968,
    eps: 1e-5,
    rope_theta: 500_000.0,
    window: 2048,
    block: 16,
    mask_token: 201_818,
    taps: &[1, 13, 25, 37, 49],
    conv_taps: 2,
    conv_group: 16,
    rank: 256,
    candidates: 16,
    vocab: 202_048,
    logit_scale: 1.0,
    logit_cap: None,
};

/// The dynamic convolution's weights.
#[derive(Module, Debug)]
pub struct Conv<B: Backend> {
    /// The fixed coefficients, `[2 (before, after), taps, hidden]`.
    base_kernel: Param<Tensor<B, 3>>,
    /// The projected ones, `[hidden, 2 taps groups]`.
    kernel_projection: Linear<B>,
}

#[derive(Module, Debug)]
pub struct Attention<B: Backend> {
    q_proj: Linear<B>,
    k_proj: Linear<B>,
    v_proj: Linear<B>,
    o_proj: Linear<B>,
    q_norm: Norm<B>,
    k_norm: Norm<B>,
}

#[derive(Module, Debug)]
pub struct Mlp<B: Backend> {
    gate_proj: Linear<B>,
    up_proj: Linear<B>,
    down_proj: Linear<B>,
}

#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    input_layernorm: Norm<B>,
    attention_conv: Conv<B>,
    self_attn: Attention<B>,
    post_attention_layernorm: Norm<B>,
    mlp_conv: Conv<B>,
    mlp: Mlp<B>,
}

#[derive(Module, Debug)]
pub struct Selector<B: Backend> {
    /// `[vocab, rank]`: a token as the one before, and as the one after.
    predecessor_codebook: Param<Tensor<B, 2>>,
    successor_codebook: Param<Tensor<B, 2>>,
    hidden_projection: Linear<B>,
}

/// The draft's weights, named as its checkpoint names them.
#[derive(Module, Debug)]
pub struct DFlash<B: Backend> {
    fc: Linear<B>,
    hidden_norm: Norm<B>,
    layers: Vec<Layer<B>>,
    norm: Norm<B>,
    candidate_selector: Selector<B>,
    /// Not a parameter.
    config: DFlashConfig,
}

fn normal<B: Backend, const D: usize>(
    shape: [usize; D],
    device: &B::Device,
) -> Param<Tensor<B, D>> {
    Param::from_tensor(Tensor::random(
        shape,
        Distribution::Normal(0.0, 0.3),
        device,
    ))
}

impl<B: Backend> Conv<B> {
    fn new(cfg: &DFlashConfig, device: &B::Device) -> Self {
        let groups = cfg.hidden / cfg.conv_group;
        Self {
            base_kernel: normal([2, cfg.conv_taps, cfg.hidden], device),
            kernel_projection: linear(cfg.hidden, 2 * cfg.conv_taps * groups, device),
        }
    }

    /// The projected coefficients both filters take, from the sublayer's normed input `x`
    /// (`[1, t, hidden]`): `[t, 2 taps, groups]`.
    fn coefficients(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [_, t, _] = x.dims();
        let taps = self.base_kernel.dims()[1];
        let c = project(x, &self.kernel_projection);
        let groups = c.dims()[2] / (2 * taps);
        c.reshape([t, 2 * taps, groups])
    }

    /// Filter `side` (0 the sublayer's input, 1 its output) over the rows of `x` (`[1, t, hidden]`):
    /// `y[i] = sum_tap (base + projected[i])[tap] x[i - tap]`, a row before the first being zero.
    fn filter(&self, x: Tensor<B, 3>, coefficients: &Tensor<B, 3>, side: usize) -> Tensor<B, 3> {
        let [one, t, h] = x.dims();
        let device = x.device();
        let [_, taps, _] = self.base_kernel.dims();
        let groups = coefficients.dims()[2];
        let base = self.base_kernel.val().cast(x.dtype());
        let mut out: Option<Tensor<B, 3>> = None;
        for tap in 0..taps.min(t) {
            let fixed = base.clone().slice([side..side + 1, tap..tap + 1, 0..h]);
            let at = side * taps + tap;
            let projected = coefficients
                .clone()
                .slice([0..t, at..at + 1, 0..groups])
                .reshape([t, groups, 1])
                .repeat_dim(2, h / groups)
                .reshape([one, t, h]);
            let shifted = if tap == 0 {
                x.clone()
            } else {
                let none = Tensor::zeros([one, tap, h], (&device, x.dtype()));
                Tensor::cat(vec![none, x.clone().slice([0..one, 0..t - tap, 0..h])], 1)
            };
            let part = (fixed + projected) * shifted;
            out = Some(match out {
                Some(sum) => sum + part,
                None => part,
            });
        }
        out.expect("a tap")
    }
}

/// `[1, t, heads d]` as `[1, heads, t, d]`, each head normed by `norm`.
fn heads<B: Backend>(x: Tensor<B, 3>, heads: usize, norm: Option<&Norm<B>>) -> Tensor<B, 4> {
    let [n, t, w] = x.dims();
    let x = x.reshape([n, t, heads, w / heads]);
    match norm {
        Some(norm) => norm.forward(x),
        None => x,
    }
    .swap_dims(1, 2)
}

impl<B: Backend> Layer<B> {
    fn new(cfg: &DFlashConfig, device: &B::Device) -> Self {
        let (h, d) = (cfg.hidden, cfg.head_dim);
        Self {
            input_layernorm: Norm::new(h, cfg.eps, device),
            attention_conv: Conv::new(cfg, device),
            self_attn: Attention {
                q_proj: linear(h, cfg.heads * d, device),
                k_proj: linear(h, cfg.kv_heads * d, device),
                v_proj: linear(h, cfg.kv_heads * d, device),
                o_proj: linear(cfg.heads * d, h, device),
                q_norm: Norm::new(d, cfg.eps, device),
                k_norm: Norm::new(d, cfg.eps, device),
            },
            post_attention_layernorm: Norm::new(h, cfg.eps, device),
            mlp_conv: Conv::new(cfg, device),
            mlp: Mlp {
                gate_proj: linear(h, cfg.ff, device),
                up_proj: linear(h, cfg.ff, device),
                down_proj: linear(cfg.ff, h, device),
            },
        }
    }

    /// The keys (normed, rotated) and values of `x` (`[1, t, hidden]`): the context's rows and the
    /// block's are made alike.
    fn keys_values(
        &self,
        cfg: &DFlashConfig,
        x: Tensor<B, 3>,
        rope: &Rope<B>,
    ) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let a = &self.self_attn;
        let k = heads(project(x.clone(), &a.k_proj), cfg.kv_heads, Some(&a.k_norm));
        let v = heads(project(x, &a.v_proj), cfg.kv_heads, None);
        (rope.apply(k), v)
    }

    /// The layer's output for the block's stream `x` (`[1, rows, hidden]`), whose attention reads the
    /// context's keys and values, then the block's own, but where `hidden` (`[1, 1, rows, context +
    /// rows]`) is true.
    fn forward(
        &self,
        cfg: &DFlashConfig,
        x: Tensor<B, 3>,
        rope: &Rope<B>,
        context: (Tensor<B, 4>, Tensor<B, 4>),
        hidden: Tensor<B, 4, Bool>,
    ) -> Tensor<B, 3> {
        let [n, t, _] = x.dims();
        let a = &self.self_attn;
        let h = self.input_layernorm.forward(x.clone());
        let c = self.attention_conv.coefficients(h.clone());
        let h = self.attention_conv.filter(h, &c, 0);
        let q = heads(project(h.clone(), &a.q_proj), cfg.heads, Some(&a.q_norm));
        let (k, v) = self.keys_values(cfg, h, rope);
        let out = grouped_attention(
            rope.apply(q),
            Tensor::cat(vec![context.0, k], 2),
            Tensor::cat(vec![context.1, v], 2),
            Some(hidden),
            (cfg.head_dim as f64).powf(-0.5),
        );
        let out = out
            .swap_dims(1, 2)
            .reshape([n, t, cfg.heads * cfg.head_dim]);
        let x = x + self.attention_conv.filter(project(out, &a.o_proj), &c, 1);

        let h = self.post_attention_layernorm.forward(x.clone());
        let c = self.mlp_conv.coefficients(h.clone());
        let h = self.mlp_conv.filter(h, &c, 0);
        let m = &self.mlp;
        let h = silu(project(h.clone(), &m.gate_proj)) * project(h, &m.up_proj);
        x + self.mlp_conv.filter(project(h, &m.down_proj), &c, 1)
    }
}

impl<B: Backend> DFlash<B> {
    /// `cfg`'s draft with random weights (a model to test the code with).
    pub fn new(cfg: &DFlashConfig, device: &B::Device) -> Self {
        assert!(
            cfg.hidden % cfg.conv_group == 0
                && cfg.heads % cfg.kv_heads == 0
                && cfg.block >= 2
                && cfg.block <= cfg.window
                && !cfg.taps.is_empty(),
            "{cfg:?}"
        );
        Self {
            fc: linear(cfg.taps.len() * cfg.hidden, cfg.hidden, device),
            hidden_norm: Norm::new(cfg.hidden, cfg.eps, device),
            layers: (0..cfg.layers).map(|_| Layer::new(cfg, device)).collect(),
            norm: Norm::new(cfg.hidden, cfg.eps, device),
            candidate_selector: Selector {
                predecessor_codebook: normal([cfg.vocab, cfg.rank], device),
                successor_codebook: normal([cfg.vocab, cfg.rank], device),
                hidden_projection: linear(cfg.hidden, cfg.rank, device),
            },
            config: *cfg,
        }
    }

    /// Muse Glimmer 1.5's draft (`cargo xtask fetch-weights --model muse-glimmer-1.5-assistant`),
    /// F32, strictly: every parameter from the file and every file tensor consumed.
    pub fn muse_glimmer_1_5(device: &B::Device) -> Result<(Self, Loaded), LoadError> {
        let mut model = Self::new(&MUSE_GLIMMER_1_5_DFLASH, device);
        let loaded = load_safetensors(
            &mut model,
            &weights_path("muse-glimmer-1.5-assistant"),
            &Layout {
                remaps: &[],
                pytorch: true,
                ignore: &|_| false,
            },
        )?;
        Ok((model.map(&mut ToF32), loaded))
    }

    pub fn config(&self) -> &DFlashConfig {
        &self.config
    }

    /// The same weights with the head's logits scaled and capped otherwise (a control: the
    /// checkpoint's configuration states how they are).
    pub fn with_logits(mut self, scale: f64, cap: Option<f64>) -> Self {
        self.config.logit_scale = scale;
        self.config.logit_cap = cap;
        self
    }

    /// The context's rows (`[1, n, hidden]`) of the target's `taps` (`[n, taps, hidden]`).
    fn features(&self, taps: Tensor<B, 3>) -> Tensor<B, 3> {
        let [n, taps_n, h] = taps.dims();
        assert!(
            taps_n == self.config.taps.len() && h == self.config.hidden,
            "{:?}",
            taps.dims()
        );
        self.hidden_norm
            .forward(project(taps.reshape([1, n, taps_n * h]), &self.fc))
    }
}

#[cfg(test)]
pub(crate) mod tests;
