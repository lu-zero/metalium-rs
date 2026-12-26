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

use burn::module::{Module, Param};
use burn::nn::Linear;
use burn::tensor::activation::silu;
use burn::tensor::backend::Backend;
use burn::tensor::{Bool, DType, Distribution, Int, Tensor, TensorData};

use super::{grouped_attention, Cache, Glimmer};
use crate::acceptance::{Law, Sampling};
use crate::gemma4::{Norm, ToF32};
use crate::generate::argmax;
use crate::llama::project;
use crate::load::{load_safetensors, weights_path, Layout, LoadError, Loaded};
use crate::qwen35::linear;
use crate::rope::Rope;
use crate::speculative::{Drafter, Extended, Verifier};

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

/// The committed tokens' keys and values, each layer's `[1, kv_heads, window, head_dim]`: position
/// `p` in row `p % window`, over the one a window earlier, which no query can see any more (a query
/// is after every committed position, so it sees `window - 1` of them at most).
pub struct Context<B: Backend> {
    layers: Vec<(Tensor<B, 4>, Tensor<B, 4>)>,
    len: usize,
}

impl<B: Backend> Context<B> {
    fn new(cfg: &DFlashConfig, device: &B::Device) -> Self {
        let empty = || {
            Tensor::zeros(
                [1, cfg.kv_heads, cfg.window, cfg.head_dim],
                (device, DType::F32),
            )
        };
        Self {
            layers: (0..cfg.layers).map(|_| (empty(), empty())).collect(),
            len: 0,
        }
    }

    /// Which of the ring's rows, then of the block's, a block row does not see, `rows (window +
    /// rows)`, row by row. The ring's row `r` holds the last committed position that is `r` modulo
    /// the window, if there is one yet.
    fn hidden(&self, window: usize, rows: usize) -> Vec<bool> {
        let (len, w) = (self.len as i64, window as i64);
        let held = |r: i64| (len - 1) - (len - 1 - r).rem_euclid(w);
        (0..rows as i64)
            .flat_map(|j| {
                let ring = (0..w).map(move |r| held(r) < 0 || len + j - held(r) >= w);
                ring.chain((0..rows).map(|_| false))
            })
            .collect()
    }
}

/// What the selector chooses from: for each row to be drafted, its candidates, and the score of each
/// after each candidate of the row before.
pub struct Lattice<B: Backend> {
    /// The likeliest tokens by the head alone, likeliest first, `[drafts, candidates]`.
    pub candidates: Tensor<B, 2, Int>,
    /// Their logits (scaled and capped as the configuration says).
    pub unary: Tensor<B, 2>,
    /// `[drafts, candidates (before), candidates (after)]`. The first row's candidates all follow the
    /// anchor, so its rows are equal.
    pub scores: Tensor<B, 3>,
}

/// A [`Lattice`] read to the host.
#[derive(Clone, Debug)]
pub struct Read {
    pub width: usize,
    pub candidates: Vec<i32>,
    pub unary: Vec<f32>,
    pub scores: Vec<f32>,
}

fn floats<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
    t.into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .expect("f32 values")
}

fn ints<B: Backend, const D: usize>(t: Tensor<B, D, Int>) -> Vec<i32> {
    t.into_data()
        .convert::<i32>()
        .to_vec::<i32>()
        .expect("i32 values")
}

impl<B: Backend> Lattice<B> {
    /// The greedy draft: the best token after the anchor, the best after that, and so on. The device
    /// finds the best successor of every candidate, so the host follows one index a row.
    pub fn drafts(&self) -> Vec<i32> {
        let [drafts, width] = self.candidates.dims();
        let best = ints(self.scores.clone().argmax(2).reshape([drafts, width]));
        let tokens = ints(self.candidates.clone());
        let mut at = 0;
        (0..drafts)
            .map(|s| {
                at = best[s * width + at] as usize;
                tokens[s * width + at]
            })
            .collect()
    }

    pub fn read(&self) -> Read {
        Read {
            width: self.candidates.dims()[1],
            candidates: ints(self.candidates.clone()),
            unary: floats(self.unary.clone()),
            scores: floats(self.scores.clone()),
        }
    }
}

impl Read {
    /// Row `row`'s candidates.
    pub fn row(&self, row: usize) -> &[i32] {
        &self.candidates[row * self.width..(row + 1) * self.width]
    }

    /// Row `row`'s scores after its predecessor candidate `before` (any, for the first row).
    pub fn after(&self, row: usize, before: usize) -> &[f32] {
        let at = (row * self.width + before) * self.width;
        &self.scores[at..at + self.width]
    }

    /// The draft's law of row `row` after the token `before` (the anchor, for the first row, needs no
    /// name), as sampled drafting draws it; `None` when `before` is no candidate of the row before.
    pub fn law(&self, row: usize, before: Option<i32>, sampling: &Sampling) -> Option<Law> {
        let before = match before {
            Some(token) => self.row(row - 1).iter().position(|&c| c == token)?,
            None => 0,
        };
        Some(sampling.draft(self.row(row), self.after(row, before)))
    }
}

/// DFlash-2 beside its target: a [`Drafter`] over the target's taps.
pub struct DFlashDrafter<'a, B: Backend> {
    pub draft: &'a DFlash<B>,
    pub target: &'a Glimmer<B>,
    context: Context<B>,
    device: B::Device,
}

impl<'a, B: Backend> DFlashDrafter<'a, B> {
    pub fn new(draft: &'a DFlash<B>, target: &'a Glimmer<B>, device: &B::Device) -> Self {
        let (cfg, of) = (&draft.config, target.config());
        assert_eq!(
            (cfg.hidden, cfg.vocab),
            (of.hidden, of.vocab),
            "the draft's width and vocabulary are the target's"
        );
        Self {
            draft,
            target,
            context: Context::new(cfg, device),
            device: device.clone(),
        }
    }

    /// Committed tokens, the prompt's included.
    pub fn len(&self) -> usize {
        self.context.len
    }

    pub fn is_empty(&self) -> bool {
        self.context.len == 0
    }

    /// Append the context of the next committed tokens, given the target's `taps` of them (`[n, taps,
    /// hidden]`).
    pub fn inject(&mut self, taps: Tensor<B, 3>) {
        let cfg = &self.draft.config;
        let [n, count, h] = taps.dims();
        let w = cfg.window;
        // Of more tokens than the ring holds only the last can be read.
        let skip = n.saturating_sub(w);
        let (start, n) = (self.context.len + skip, n - skip);
        let x = self
            .draft
            .features(taps.slice([skip..skip + n, 0..count, 0..h]));
        let rope = Rope::<B>::new(
            start,
            n,
            cfg.head_dim,
            cfg.rope_theta,
            DType::F32,
            &self.device,
        );
        // Rows `row..`, then from the ring's front those that pass its end.
        let row = start % w;
        let first = n.min(w - row);
        let put = |ring: Tensor<B, 4>, new: Tensor<B, 4>| {
            let [a, b, _, d] = ring.dims();
            let part = |from, to| new.clone().slice([0..a, 0..b, from..to, 0..d]);
            let ring = ring.slice_assign([0..a, 0..b, row..row + first, 0..d], part(0, first));
            match n - first {
                0 => ring,
                rest => ring.slice_assign([0..a, 0..b, 0..rest, 0..d], part(first, n)),
            }
        };
        for (layer, (k, v)) in self.draft.layers.iter().zip(&mut self.context.layers) {
            let (new_k, new_v) = layer.keys_values(cfg, x.clone(), &rope);
            *k = put(k.clone(), new_k);
            *v = put(v.clone(), new_v);
        }
        self.context.len = start + n;
    }

    /// The final normed rows (`[rows, hidden]`) of the block of `anchor`, at the committed length,
    /// and `rows - 1` masks.
    pub fn block(&self, anchor: i32, rows: usize) -> Tensor<B, 2> {
        let cfg = &self.draft.config;
        assert!(rows >= 2 && rows <= cfg.block, "a block of {rows}");
        assert!(
            !self.is_empty(),
            "the draft holds the prompt's context first"
        );
        let mut ids = vec![cfg.mask_token; rows];
        ids[0] = anchor;
        let ids = Tensor::<B, 2, Int>::from_data(TensorData::new(ids, [1, rows]), &self.device);
        let mut x = self.target.table_rows(ids, DType::F32);
        let rope = Rope::<B>::new(
            self.context.len,
            rows,
            cfg.head_dim,
            cfg.rope_theta,
            DType::F32,
            &self.device,
        );
        let hidden = Tensor::<B, 4, Bool>::from_data(
            TensorData::new(
                self.context.hidden(cfg.window, rows),
                [1, 1, rows, cfg.window + rows],
            ),
            &self.device,
        );
        for (layer, context) in self.draft.layers.iter().zip(&self.context.layers) {
            x = layer.forward(cfg, x, &rope, context.clone(), hidden.clone());
        }
        self.draft.norm.forward(x).reshape([rows, cfg.hidden])
    }

    /// The candidates and their scores for `drafts` tokens after `anchor`.
    pub fn lattice(&self, anchor: i32, drafts: usize) -> Lattice<B> {
        let cfg = &self.draft.config;
        let (h, r, c) = (cfg.hidden, cfg.rank, cfg.candidates);
        let selector = &self.draft.candidate_selector;
        let rows = self.block(anchor, drafts + 1).slice([1..drafts + 1, 0..h]);
        let logits = self.target.head(rows.clone()).mul_scalar(cfg.logit_scale);
        let logits = match cfg.logit_cap {
            Some(cap) => logits.div_scalar(cap).tanh().mul_scalar(cap),
            None => logits,
        };
        let (unary, candidates) = logits.topk_with_indices(c, 1);
        // The candidates of the row before: for the first row, the anchor in every place.
        let anchors =
            Tensor::<B, 2, Int>::from_data(TensorData::new(vec![anchor; c], [1, c]), &self.device);
        let before = if drafts == 1 {
            anchors
        } else {
            let earlier = candidates.clone().slice([0..drafts - 1, 0..c]);
            Tensor::cat(vec![anchors, earlier], 0)
        };
        let code = |book: &Param<Tensor<B, 2>>, of: Tensor<B, 2, Int>| {
            book.val()
                .select(0, of.reshape([drafts * c]))
                .cast(DType::F32)
                .reshape([drafts, c, r])
        };
        let hidden = project(rows.reshape([1, drafts, h]), &selector.hidden_projection)
            .reshape([drafts, 1, r]);
        let pairs = (code(&selector.predecessor_codebook, before) * hidden)
            .matmul(code(&selector.successor_codebook, candidates.clone()).swap_dims(1, 2));
        let scores = pairs + unary.clone().reshape([drafts, 1, c]);
        Lattice {
            candidates,
            unary,
            scores,
        }
    }
}

impl<B: Backend> Drafter<Tensor<B, 3>> for DFlashDrafter<'_, B> {
    fn commit(&mut self, taps: &Tensor<B, 3>, rows: usize) {
        self.inject(taps.clone().narrow(0, 0, rows));
    }

    fn propose(&mut self, anchor: i32, position: usize, k: usize) -> Vec<i32> {
        assert_eq!(
            position,
            self.len(),
            "the draft holds every committed token"
        );
        self.lattice(anchor, k).drafts()
    }
}

/// Glimmer as a [`Verifier`], eagerly: its greedy choices and its taps. Its state is its caches
/// alone, whose rows past the length are never read and are written over by the next pass, so rolling
/// back is setting the length.
pub struct GlimmerVerifier<'a, B: Backend> {
    model: &'a Glimmer<B>,
    cache: Cache<B>,
    taps: &'static [usize],
    device: B::Device,
}

impl<'a, B: Backend> GlimmerVerifier<'a, B> {
    pub fn new(
        model: &'a Glimmer<B>,
        taps: &'static [usize],
        max_len: usize,
        device: &B::Device,
    ) -> Self {
        Self {
            model,
            cache: model.cache(max_len, DType::F32, device),
            taps,
            device: device.clone(),
        }
    }
}

impl<B: Backend> Verifier for GlimmerVerifier<'_, B> {
    type Features = Tensor<B, 3>;

    fn len(&self) -> usize {
        self.cache.len
    }

    fn extend(&mut self, tokens: &[i32]) -> Extended<Tensor<B, 3>> {
        let t = tokens.len();
        let ids = Tensor::from_data(TensorData::new(tokens.to_vec(), [1, t]), &self.device);
        let (x, features) =
            self.model
                .hidden_with_taps(ids, &mut self.cache, self.taps, DType::F32);
        let logits = self
            .model
            .logits(x.reshape([t, self.model.config().hidden]));
        let vocab = logits.dims()[1];
        Extended {
            next: floats(logits)
                .chunks(vocab)
                .map(|row| argmax(row) as i32)
                .collect(),
            features,
        }
    }

    fn rollback(&mut self, len: usize) {
        assert!(len <= self.cache.len, "a rollback goes back");
        self.cache.len = len;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::acceptance::{agreeing, replay};
    use crate::generate::EagerDecoder;
    use crate::glimmer::tests::{ids, model, TINY};
    use crate::llama::Precision;
    use crate::speculative::speculate;
    use burn_flex::{Flex, FlexDevice};

    type B = Flex;
    const DEV: FlexDevice = FlexDevice;

    /// The draft for [`TINY`]: a window shorter than the prompt, a block shorter than the window.
    pub(crate) const TOY: DFlashConfig = DFlashConfig {
        hidden: 32,
        layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        ff: 48,
        eps: 1e-5,
        rope_theta: 10_000.0,
        window: 7,
        block: 6,
        mask_token: 63,
        taps: &[0, 2, 5],
        conv_taps: 2,
        conv_group: 8,
        rank: 12,
        candidates: 5,
        vocab: 64,
        logit_scale: 1.0,
        logit_cap: None,
    };

    /// The draft as a source of weights, named as in its file.
    impl crate::glimmer::sharded::Weights for DFlash<B> {
        fn joined(
            &self,
            parts: &[(&str, std::ops::Range<usize>)],
            inputs: std::ops::Range<usize>,
        ) -> std::sync::Arc<dyn burn_tt::storage::RowSource> {
            let s = &self.candidate_selector;
            let matrix = |name: &str| match name {
                "fc" => self.fc.weight.val(),
                "candidate_selector.hidden_projection" => s.hidden_projection.weight.val(),
                "candidate_selector.predecessor_codebook" => s.predecessor_codebook.val(),
                "candidate_selector.successor_codebook" => s.successor_codebook.val(),
                _ => {
                    let (l, name) = self.layer_of(name);
                    let a = &l.self_attn;
                    match name {
                        "self_attn.q_proj" => &a.q_proj,
                        "self_attn.k_proj" => &a.k_proj,
                        "self_attn.v_proj" => &a.v_proj,
                        "self_attn.o_proj" => &a.o_proj,
                        "attention_conv.kernel_projection" => &l.attention_conv.kernel_projection,
                        "mlp_conv.kernel_projection" => &l.mlp_conv.kernel_projection,
                        "mlp.gate_proj" => &l.mlp.gate_proj,
                        "mlp.up_proj" => &l.mlp.up_proj,
                        "mlp.down_proj" => &l.mlp.down_proj,
                        other => panic!("{other}"),
                    }
                    .weight
                    .val()
                }
            };
            let parts = parts.iter();
            let parts = parts.map(|(name, out)| matrix(name).slice([inputs.clone(), out.clone()]));
            let joined: Tensor<B, 2> = Tensor::cat(parts.collect(), 1);
            let shape = joined.dims();
            std::sync::Arc::new(burn_tt::storage::Rows::new(floats(joined), shape))
        }

        fn vector(&self, name: &str) -> Vec<f32> {
            let norm = |n: &Norm<B>| floats(n.weight().expect("a scaled norm"));
            match name {
                "norm" => return norm(&self.norm),
                "hidden_norm" => return norm(&self.hidden_norm),
                _ => {}
            }
            let (l, name) = self.layer_of(name);
            match name {
                "input_layernorm" => norm(&l.input_layernorm),
                "post_attention_layernorm" => norm(&l.post_attention_layernorm),
                "self_attn.q_norm" => norm(&l.self_attn.q_norm),
                "self_attn.k_norm" => norm(&l.self_attn.k_norm),
                "attention_conv.base_kernel" => floats(l.attention_conv.base_kernel.val()),
                "mlp_conv.base_kernel" => floats(l.mlp_conv.base_kernel.val()),
                other => panic!("{other}"),
            }
        }
    }

    impl DFlash<B> {
        fn layer_of<'a>(&self, name: &'a str) -> (&Layer<B>, &'a str) {
            let mut path = name.splitn(3, '.').skip(1);
            let l: usize = path.next().unwrap().parse().unwrap();
            (&self.layers[l], path.next().unwrap())
        }
    }

    pub(crate) fn toy() -> (Glimmer<B>, DFlash<B>) {
        let target = model(&TINY);
        (target, DFlash::<B>::new(&TOY, &DEV))
    }

    fn prompt() -> Vec<i32> {
        vec![3, 17, 42, 8, 61, 5, 29, 7, 12, 40, 33]
    }

    pub(crate) fn taps_of(target: &Glimmer<B>, tokens: &[i32]) -> Tensor<B, 3> {
        let mut cache = target.cache(tokens.len(), DType::F32, &DEV);
        target
            .hidden_with_taps(ids(tokens), &mut cache, TOY.taps, DType::F32)
            .1
    }

    /// The drafter after `tokens`.
    fn primed<'a>(
        target: &'a Glimmer<B>,
        draft: &'a DFlash<B>,
        tokens: &[i32],
    ) -> DFlashDrafter<'a, B> {
        let mut d = DFlashDrafter::new(draft, target, &DEV);
        d.inject(taps_of(target, tokens));
        d
    }

    fn worst(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    }

    /// Tap `l` is what a model of only the first `l + 1` layers leaves (before the final norm, which
    /// is why that norm is applied here), bit for bit, and so not the next layer's nor the last's; a
    /// streamed pass in pieces taps the same.
    #[test]
    fn a_tap_is_the_stream_leaving_its_layer() {
        let (target, _) = toy();
        let p = prompt();
        let taps = taps_of(&target, &p);
        assert_eq!(taps.dims(), [p.len(), 3, TINY.hidden]);
        let tap = |i| {
            floats(
                target
                    .norm
                    .forward(taps.clone().narrow(1, i, 1).swap_dims(0, 1)),
            )
        };
        let after = |depth: usize| {
            let short = Glimmer {
                layers: target.layers[..depth].to_vec(),
                ..target.clone()
            };
            let mut cache = short.cache(p.len(), DType::F32, &DEV);
            floats(short.hidden(ids(&p), &mut cache, DType::F32))
        };
        for (i, &layer) in TOY.taps.iter().enumerate() {
            assert_eq!(tap(i), after(layer + 1), "tap {i}");
            assert_ne!(tap(i), after(layer), "the stream entering layer {layer}");
        }

        let streamed = target
            .streamed_with_taps(&[&p], TINY.layers, TOY.taps, 4, DType::F32, &DEV, |i| {
                Ok(target.layers[i].clone())
            })
            .unwrap()
            .remove(0);
        let worst = worst(&floats(streamed.1), &floats(taps));
        eprintln!("streamed four rows at a time: {worst:e}");
        // Summation order only, as in `a_prompt_at_once_leaves_the_cache_its_tokens_one_at_a_time_do`.
        assert!(worst < 1e-4, "{worst}");
    }

    /// The filter against its definition, element by element; its first row reads no other, and no
    /// row reads a later one.
    #[test]
    fn the_filter_is_causal_and_its_definition() {
        let (_, draft) = toy();
        let conv = &draft.layers[0].attention_conv;
        let (t, h, groups) = (5, TOY.hidden, TOY.hidden / TOY.conv_group);
        let x = Tensor::<B, 3>::random([1, t, h], Distribution::Normal(0.0, 1.0), &DEV);
        let c = conv.coefficients(x.clone());
        let (xs, cs) = (floats(x.clone()), floats(c.clone()));
        let base = floats(conv.base_kernel.val());
        for side in 0..2 {
            let got = floats(conv.filter(x.clone(), &c, side));
            for i in 0..t {
                for ch in 0..h {
                    let mut want = 0f64;
                    for tap in 0..2.min(i + 1) {
                        let fixed = base[(side * 2 + tap) * h + ch] as f64;
                        let at = (i * 4 + side * 2 + tap) * groups + ch / TOY.conv_group;
                        want += (fixed + cs[at] as f64) * xs[(i - tap) * h + ch] as f64;
                    }
                    // Five roundings of terms below ten.
                    let diff = (got[i * h + ch] as f64 - want).abs();
                    assert!(diff < 5.0 * 10.0 * f64::powi(2.0, -24), "{diff:e}");
                }
            }
            let last = x.clone().slice([0..1, t - 1..t, 0..h]).mul_scalar(3.0);
            let later = x.clone().slice_assign([0..1, t - 1..t, 0..h], last);
            let moved = floats(conv.filter(later, &c, side));
            assert_eq!(moved[..(t - 1) * h], got[..(t - 1) * h]);
            assert_ne!(moved, got);
        }
    }

    /// The block's rows see one another: another mask token changes the anchor's own row, which its
    /// causal filters cannot carry back.
    #[test]
    fn the_block_attends_both_ways() {
        let (target, draft) = toy();
        let first =
            |d: &DFlash<B>| floats(primed(&target, d, &prompt()).block(4, 5).narrow(0, 0, 1));
        let mut other = draft.clone();
        other.config.mask_token = 11;
        assert_ne!(first(&draft), first(&other));
    }

    /// Committing the context in pieces is committing it at once, whatever ring rows they start at.
    #[test]
    fn context_in_pieces_is_context_at_once() {
        let (target, draft) = toy();
        let p = prompt();
        let taps = taps_of(&target, &p);
        let whole = primed(&target, &draft, &p);
        let mut pieces = DFlashDrafter::new(&draft, &target, &DEV);
        for (from, n) in [(0, 5), (5, 4), (9, 1), (10, 1)] {
            pieces.inject(taps.clone().narrow(0, from, n));
        }
        assert_eq!(whole.len(), pieces.len());
        let worst = worst(&floats(whole.block(4, 6)), &floats(pieces.block(4, 6)));
        eprintln!("in pieces: {worst:e}");
        assert!(worst < 1e-4, "{worst}");
    }

    /// The upstream implementation's attention, written out with no ring: every committed row, those
    /// `window` or more before a query hidden. The ring gives the same block, before it is full, when
    /// it is, and after it wraps. The control's window is one longer.
    #[test]
    fn the_ring_is_the_window_of_an_endless_cache() {
        let (target, draft) = toy();
        let p = prompt();
        let endless = |tokens: &[i32], window: usize, rows: usize| {
            let cfg = &draft.config;
            let len = tokens.len();
            let x = draft.features(taps_of(&target, tokens));
            let past = Rope::<B>::new(0, len, cfg.head_dim, cfg.rope_theta, DType::F32, &DEV);
            let rope = Rope::<B>::new(len, rows, cfg.head_dim, cfg.rope_theta, DType::F32, &DEV);
            let hidden: Vec<bool> = (0..rows)
                .flat_map(|j| (0..len + rows).map(move |k| len + j >= k + window))
                .collect();
            let hidden = Tensor::<B, 4, Bool>::from_data(
                TensorData::new(hidden, [1, 1, rows, len + rows]),
                &DEV,
            );
            let mut block = vec![cfg.mask_token; rows];
            block[0] = 4;
            let mut h = target.table_rows(ids(&block), DType::F32);
            for layer in &draft.layers {
                let context = layer.keys_values(cfg, x.clone(), &past);
                h = layer.forward(cfg, h, &rope, context, hidden.clone());
            }
            floats(draft.norm.forward(h))
        };
        let mut largest = 0f32;
        for len in [1, 6, 7, 8, 11] {
            let got = floats(primed(&target, &draft, &p[..len]).block(4, 6));
            largest = largest.max(worst(&got, &endless(&p[..len], TOY.window, 6)));
            if len >= 7 {
                let moved = worst(&got, &endless(&p[..len], TOY.window + 1, 6));
                assert!(moved > 1e-3, "{len}: a window of one more moves {moved:e}");
            }
        }
        eprintln!("ring against endless: {largest:e}");
        assert!(largest < 1e-4, "{largest}");
    }

    /// The lattice and the walk against the definition, one token at a time: the head's likeliest
    /// tokens, then the best of `logit(b) + sum_r before[a] project(h) after[b]` from the anchor. The
    /// pair term decides: without it the walk is another.
    #[test]
    fn the_walk_is_the_selectors_definition() {
        let (target, mut draft) = toy();
        // The toy's weights are drawn from a generator every test shares: a pair term large enough
        // to decide some choice whatever the draw.
        let s = &mut draft.candidate_selector;
        s.successor_codebook = s.successor_codebook.clone().map(|t| t * 16.);
        let d = primed(&target, &draft, &prompt());
        let s = &draft.candidate_selector;
        let (r, drafts) = (TOY.rank, 5);
        let before = floats(s.predecessor_codebook.val());
        let after = floats(s.successor_codebook.val());
        let (mut walked_apart, mut unary_apart) = (false, false);
        for anchor in 0..12 {
            let rows = d
                .block(anchor, drafts + 1)
                .slice([1..drafts + 1, 0..TOY.hidden]);
            let logits = floats(target.head(rows.clone()));
            let h = floats(project(
                rows.reshape([1, drafts, TOY.hidden]),
                &s.hidden_projection,
            ));
            let mut previous = anchor as usize;
            let mut want = Vec::new();
            let mut unary = Vec::new();
            for i in 0..drafts {
                let row = &logits[i * TOY.vocab..(i + 1) * TOY.vocab];
                let mut order: Vec<usize> = (0..TOY.vocab).collect();
                order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                let score = |b: usize| {
                    let pair: f64 = (0..r)
                        .map(|c| {
                            before[previous * r + c] as f64
                                * h[i * r + c] as f64
                                * after[b * r + c] as f64
                        })
                        .sum();
                    row[b] as f64 + pair
                };
                let best = order[..TOY.candidates]
                    .iter()
                    .copied()
                    .max_by(|&a, &b| score(a).total_cmp(&score(b)))
                    .unwrap();
                unary.push(order[0] as i32);
                want.push(best as i32);
                previous = best;
            }
            let lattice = d.lattice(anchor, drafts);
            assert_eq!(lattice.drafts(), want, "anchor {anchor}");
            unary_apart |= want != unary;
            // The scores read to the host walk the same way.
            let read = lattice.read();
            let mut at = 0;
            for (i, &token) in want.iter().enumerate() {
                at = argmax(read.after(i, at));
                assert_eq!(read.row(i)[at], token);
            }
            walked_apart |= want != d.lattice((anchor + 1) % 12, drafts).drafts();
        }
        assert!(unary_apart, "the pair term changes a walk");
        assert!(walked_apart, "the anchor changes a walk");
    }

    /// Speculative greedy decoding with the (random) draft gives the target's own greedy tokens,
    /// whatever it accepts, for every block; and replaying it over them, from taps of one pass over
    /// the whole transcript, gives the same rounds. A random draft is seldom right;
    /// `a_right_draft_is_taken_whole` has the other end.
    #[test]
    fn speculation_is_greedy_decoding_and_its_replay() {
        let (target, draft) = toy();
        let p = prompt();
        let steps = 40;
        let plain = target.generate(&p, steps, Precision::F32, &DEV).tokens;
        for k in [1, 3, 5] {
            let mut v = GlimmerVerifier::new(&target, TOY.taps, p.len() + steps + k + 1, &DEV);
            let mut d = DFlashDrafter::new(&draft, &target, &DEV);
            let run = speculate(&mut v, &mut d, &p, steps, k);
            assert_eq!(run.tokens, plain, "k {k}");

            let mut all = p.clone();
            all.extend(&plain);
            let taps = taps_of(&target, &all);
            let mut d = DFlashDrafter::new(&draft, &target, &DEV);
            let rounds = replay(
                p.len(),
                all.len(),
                k,
                1,
                |at| {
                    let held = d.len();
                    d.inject(taps.clone().narrow(0, held, at - held));
                    d.propose(all[at], at, k)
                },
                |_, at, drafts| agreeing(drafts, &all[at + 1..]),
            )
            .remove(0);
            let whole: Vec<usize> = rounds
                .iter()
                .filter(|r| r.whole)
                .map(|r| r.accepted)
                .collect();
            eprintln!("k {k}: accepted {:?}", run.accepted);
            assert!(whole.len() > 5);
            assert_eq!(whole, run.accepted[..whole.len()], "k {k}");
        }
    }

    /// The verifier's two extremes: the greedy tokens as drafts are all taken, wrong ones all rolled
    /// back, and both write the greedy tokens.
    #[test]
    fn a_right_draft_is_taken_whole() {
        struct Fixed {
            all: Vec<i32>,
            wrong: bool,
        }
        impl Drafter<Tensor<B, 3>> for Fixed {
            fn commit(&mut self, _: &Tensor<B, 3>, _: usize) {}
            fn propose(&mut self, anchor: i32, position: usize, k: usize) -> Vec<i32> {
                assert_eq!(anchor, self.all[position]);
                (position + 1..=position + k)
                    .map(|i| {
                        let right = *self.all.get(i).unwrap_or(&0);
                        (right + self.wrong as i32) % TINY.vocab as i32
                    })
                    .collect()
            }
        }
        let (target, _) = toy();
        let p = prompt();
        let steps = 21;
        let plain = target.generate(&p, steps, Precision::F32, &DEV).tokens;
        let mut all = p.clone();
        all.extend(&plain);
        for wrong in [false, true] {
            let mut v = GlimmerVerifier::new(&target, TOY.taps, p.len() + steps + 5, &DEV);
            let mut d = Fixed {
                all: all.clone(),
                wrong,
            };
            let s = speculate(&mut v, &mut d, &p, steps, 4);
            assert_eq!(s.tokens, plain, "wrong {wrong}");
            let want = if wrong { 0 } else { 4 };
            assert!(
                s.accepted[..s.accepted.len() - 1]
                    .iter()
                    .all(|&a| a == want),
                "{:?}",
                s.accepted
            );
        }
    }
}
