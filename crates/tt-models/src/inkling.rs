//! Inkling 2 Mini's text model (Thinking Machines, `thinkingmachines/Inkling-2-Mini`): a 24-layer
//! **looped mixture-of-experts** decoder. Layers 0-5 run once, layers 6-17 three times with the same
//! weights (each pass its own keys, values and convolution state), layers 18-23 once: 48 **layer
//! visits** a token ([`InklingConfig::visits`]). [`INKLING_2_MINI`] is the checkpoint the gates
//! load; `crates/tt-models/src/inkling/README.md` describes it.
//!
//! The reference is HuggingFace `transformers`' `modeling_inkling2_loop.py` (5.24.1). What it does,
//! which the configuration does not say:
//!
//! * **Attention residuals instead of a residual stream.** Layers come in blocks of six. A
//!   sublayer's input is a softmax mix, with one learned query, over the RMS-normalised **block
//!   states** (the embedding, each finished block's output) and the running sum of the current
//!   block ([`attention_residual`]). At a block's first layer the running sum restarts from the
//!   attention output (no residual add), and the layer's input becomes a block state. The final norm
//!   reads such a mix too (`output_query`).
//! * **Messages between passes.** Passes 2 and 3 restart from layer 5's output and read the previous
//!   pass's last two states (`[h11, h17]`) with four queries a layer (query, key, value and MLP
//!   inputs), mixed in by rank-64 gates: `(1 - tanh(F z)) x + tanh(G z) m`,
//!   `z = D [rms(x); rms(m)]` ([`Gate`]).
//! * **Attention** has no rotary embedding. A learned **relative position bias**: each head's
//!   L2-clipped `d_rel`-wide state of the query's input times a `[d_rel, extent]` bank of profiles,
//!   read at the query-key distance, zero at or past the extent ([`RelativeIndex`]). A per-token
//!   **sink** logit (an extra softmax term with no value), queries L2-clipped after a learned scale,
//!   keys L2-clipped, values RMS-normalised without a scale, and a sigmoid **output gate** of the
//!   query's input. Keys and values pass a **short causal convolution** (kernel 4) after their
//!   projection, `(conv(x) + x) / sqrt(5)`; in the full-attention layers the taps are **dynamic**
//!   (static plus a per-token, per-head projection of the input) and the scale `1 / 3`, and the
//!   queries and position states are log-scaled past position `log_floor - 1`. Sliding layers see
//!   the latest `window` positions, their own included.
//! * **After** the attention and after the MoE, a short convolution over the hidden width,
//!   `(conv(x) + x) / sqrt(5)`.
//! * **The MoE**: top `top_k` of `experts` by `sigmoid(router) + bias`; the weights are the unbiased
//!   scores of those, normalised and scaled by `route_scale`. An expert is
//!   `down(softcap(g, 4) sigmoid(g) softcap(u, 25))`, `softcap(x, c) = c tanh(x / c)`. No shared
//!   expert ([`moe_experts`]).
//! * **The head** is untied and padded: `unpadded_vocab` of its `vocab` rows are read; the logits are
//!   soft-capped at `logit_softcap`.
//!
//! **Experts are not module parameters.** The checkpoint stores them NVFP4 (layers 0-19) and MXFP8
//! (20-23), 98 GB as F32: an [`ExpertBank`] keeps them packed in the memory-mapped file and
//! dequantises an expert, exactly as `transformers` does, when it is needed. On the host the MoE
//! reads the routed experts from the bank (the oracle); on the card a layer's experts are three
//! whole matrices stored in a block floating-point format ([`Inkling::with_dense_experts`]), of
//! which each token's products read only its routed experts' blocks, chosen on the card
//! (`burn_tt::top_k_ids`, `burn_tt::matmul_routed`; `docs/guide/mixture-of-experts.md`): bit for bit the
//! dense form, every expert computed and the unrouted ones weighted zero, one arithmetic with the
//! bank's ([`moe_experts`]).
//!
//! Text only: the vision tower (`model.visual.*`) is left in the file.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};

use burn::module::{Module, ModuleMapper, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::{Bool, DType, Distribution, Int, Tensor, TensorData};
use burn_tt::storage::RowSource;
use rayon::prelude::*;

use crate::fp8::e4m3;
use crate::generate::{eager, EagerDecoder, FixedShapeCache, FixedShapeDecoder, Generation};
use crate::kv_cache::{CacheLayout, FixedCache, FixedWrite};
use crate::llama::{project, Precision};
use crate::load::{weights_files, LoadError, Loaded};
pub use crate::moe::{top_k_ids, Routing};
use crate::quant::{bfp_round_trip, Format};

/// The shape of an Inkling 2 text model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InklingConfig {
    pub hidden: usize,
    pub layers: usize,
    /// Query heads, key/value heads and their width; the sliding and full layers share them.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Positions a sliding layer sees, its own included; also its position bias's extent.
    pub window: usize,
    /// Every `full_every`th layer (`i + 1` a multiple) attends to every position.
    pub full_every: usize,
    /// Each head's position state's width, and the full layers' position bias's extent.
    pub d_rel: usize,
    pub rel_extent: usize,
    /// The full layers' queries and position states are scaled by
    /// `1 + log_alpha ln(max((position + 1) / log_floor, 1))`.
    pub log_floor: usize,
    pub log_alpha: f64,
    /// The largest L2 norm of a query or key head, and of a position state head.
    pub qk_clip: f64,
    pub rel_clip: f64,
    pub conv_kernel: usize,
    /// Layers a block of the attention residuals sums.
    pub block: usize,
    /// Layers `loop_start..loop_end` run `passes` times.
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes: usize,
    pub gate_rank: usize,
    pub experts: usize,
    pub top_k: usize,
    pub expert_ff: usize,
    /// The experts laid out as two halves, each closed by a zero block (`[E0..h, Z, Eh..2h, Z]`,
    /// `docs/guide/multi-card.md`): the layout two cards deal by expert
    /// ([`Inkling::place_experts`]), each card's routed products over its own experts and
    /// `down`'s two halves summed card 0's first. On one card the same layout runs the two cards'
    /// oracle: each half's experts in turn, then the halves' sum.
    pub expert_halves: bool,
    pub route_scale: f64,
    pub gate_softcap: f64,
    pub up_softcap: f64,
    pub logit_softcap: f64,
    /// The head's stored rows, and the rows that are tokens.
    pub vocab: usize,
    pub unpadded_vocab: usize,
    pub eps: f64,
}

/// `thinkingmachines/Inkling-2-Mini`'s `text_config`.
pub const INKLING_2_MINI: InklingConfig = InklingConfig {
    hidden: 2304,
    layers: 24,
    heads: 24,
    kv_heads: 8,
    head_dim: 128,
    window: 1024,
    full_every: 6,
    d_rel: 16,
    rel_extent: 1024,
    log_floor: 8192,
    log_alpha: 0.1,
    qk_clip: 22.627416997969522,
    rel_clip: 8.0,
    conv_kernel: 4,
    block: 6,
    loop_start: 6,
    loop_end: 18,
    passes: 3,
    gate_rank: 64,
    experts: 128,
    top_k: 8,
    expert_ff: 1152,
    expert_halves: false,
    route_scale: 8.0,
    gate_softcap: 4.0,
    up_softcap: 25.0,
    logit_softcap: 30.0,
    vocab: 201024,
    unpadded_vocab: 200058,
    eps: 1e-6,
};

/// The full structure (two blocks of prelude, the loop of two blocks thrice, a block after) at
/// toy widths, its window and log floor short enough for a short prompt to pass them: a model to test
/// the code with (random weights, [`Inkling::new`]). Every expert is routed to (`top_k` is
/// `experts`): a random model's sigmoid scores crowd together, and where two backends' hidden
/// states differ by a rounding a near-tie at the k-th expert would choose differently, so a gate
/// comparing them token for token could not hold. The selection is the pretrained model's to show.
pub const TOY: InklingConfig = InklingConfig {
    hidden: 64,
    layers: 24,
    heads: 4,
    kv_heads: 2,
    head_dim: 32,
    window: 8,
    full_every: 6,
    d_rel: 16,
    rel_extent: 8,
    log_floor: 12,
    log_alpha: 0.1,
    qk_clip: 4.0,
    rel_clip: 2.0,
    conv_kernel: 4,
    block: 6,
    loop_start: 6,
    loop_end: 18,
    passes: 3,
    gate_rank: 32,
    experts: 8,
    top_k: 8,
    expert_ff: 32,
    expert_halves: false,
    route_scale: 8.0,
    gate_softcap: 4.0,
    up_softcap: 25.0,
    logit_softcap: 30.0,
    vocab: 96,
    unpadded_vocab: 90,
    eps: 1e-6,
};

/// One run of a layer: its weights, which pass of the loop, and the slot of the keys, values and
/// convolution states it owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visit {
    pub layer: usize,
    pub pass: usize,
    pub slot: usize,
}

impl InklingConfig {
    /// The prelude only: the first `layers` layers (at most `loop_start`), then the final mix, norm
    /// and head. A model of the checkpoint's own computation up to there, for gates that cannot hold
    /// the whole model's F32 experts.
    pub fn prelude(self, layers: usize) -> Self {
        assert!(
            (1..=self.loop_start).contains(&layers),
            "a prelude of {layers} layers"
        );
        Self { layers, ..self }
    }

    /// Experts a [`DenseChunk`] holds: all of them, one matrix a projection a layer, so a routed
    /// product can read any expert's block of it (`burn_tt::matmul_routed`). (Chunks of 32 kept
    /// the dense form's programs in a trace's program cache; the trace now runs the routed form.)
    pub fn expert_chunk(&self) -> usize {
        self.experts
    }

    /// The expert blocks of one [`DenseChunk`]'s matrices: its experts, and with
    /// [`InklingConfig::expert_halves`] the two halves' zero blocks.
    pub fn expert_blocks(&self) -> usize {
        self.expert_chunk() + if self.expert_halves { 2 } else { 0 }
    }

    /// `v`, a `[rows, cols]` row-major matrix of the experts' blocks along `dim` (1: `gate`/`up`'s
    /// columns, 0: `down`'s rows), laid out as [`InklingConfig::expert_halves`] has it: a zero
    /// block after each half. Unchanged without it.
    pub fn expert_layout(&self, v: Vec<f32>, rows: usize, cols: usize, dim: usize) -> Vec<f32> {
        self.layout().lay_out(v, rows, cols, dim)
    }

    /// How a layer's experts lie in its dense matrices ([`crate::moe::ExpertLayout`]).
    pub fn layout(&self) -> crate::moe::ExpertLayout {
        crate::moe::ExpertLayout {
            experts: self.experts,
            ff: self.expert_ff,
            zeros: match self.expert_halves {
                true => burn_tt::Zeros::Halves,
                false => burn_tt::Zeros::None,
            },
        }
    }

    pub fn is_full(&self, layer: usize) -> bool {
        (layer + 1) % self.full_every == 0
    }

    pub fn is_loop(&self, layer: usize) -> bool {
        self.loop_end <= self.layers && (self.loop_start..self.loop_end).contains(&layer)
    }

    fn loop_len(&self) -> usize {
        if self.loop_end <= self.layers {
            self.loop_end - self.loop_start
        } else {
            0
        }
    }

    /// The layer visits in order, each with the slot of its state: a layer's first (or only) pass
    /// uses slot `layer`, pass `p > 0` of a looped layer slot
    /// `layers + (p - 1) loop_len + (layer - loop_start)` (`transformers`' cache layer).
    pub fn visits(&self) -> Vec<Visit> {
        let mut out = Vec::new();
        let first = self.layers.min(self.loop_start);
        for layer in 0..first {
            out.push(Visit {
                layer,
                pass: 0,
                slot: layer,
            });
        }
        if self.loop_len() > 0 {
            for pass in 0..self.passes {
                for layer in self.loop_start..self.loop_end {
                    let slot = if pass == 0 {
                        layer
                    } else {
                        self.layers + (pass - 1) * self.loop_len() + layer - self.loop_start
                    };
                    out.push(Visit { layer, pass, slot });
                }
            }
            for layer in self.loop_end..self.layers {
                out.push(Visit {
                    layer,
                    pass: 0,
                    slot: layer,
                });
            }
        }
        out
    }

    /// Slots of state: one a visit.
    pub fn slots(&self) -> usize {
        self.layers + (self.passes - 1) * self.loop_len()
    }

    fn check(&self) {
        assert!(self.heads % self.kv_heads == 0, "{self:?}");
        assert!(
            self.conv_kernel >= 1 && self.top_k <= self.experts,
            "{self:?}"
        );
        assert!(
            self.loop_start % self.block == 0 && self.loop_end % self.block == 0,
            "the loop is whole blocks: {self:?}"
        );
        assert!(
            self.layers <= self.loop_start || self.layers >= self.loop_end,
            "a model stops before the loop or contains it: {self:?}"
        );
        assert!(self.loop_start > 0 && self.passes >= 1, "{self:?}");
        assert!(self.unpadded_vocab <= self.vocab, "{self:?}");
    }
}

fn linear<B: Backend>(inp: usize, out: usize, device: &B::Device) -> Linear<B> {
    LinearConfig::new(inp, out).with_bias(false).init(device)
}

fn param<B: Backend, const D: usize>(shape: [usize; D], device: &B::Device) -> Param<Tensor<B, D>> {
    Param::from_tensor(Tensor::random(
        shape,
        Distribution::Normal(0.0, 0.2),
        device,
    ))
}

/// `x rsqrt(mean(x^2) + eps)` over the last dimension, in F32 (`Inkling2LoopUnweightedRMSNorm`).
fn rms<B: Backend, const D: usize>(x: Tensor<B, D>, eps: f64) -> Tensor<B, D> {
    let x = x.cast(DType::F32);
    let mean_square = (x.clone() * x.clone()).mean_dim(D - 1);
    x * mean_square.add_scalar(eps).sqrt().recip()
}

/// [`rms`] as one op on the card (`burn_tt::rms_norm` with a scale of ones, `ones` as wide as `x`'s
/// last dimension), the composition elsewhere.
fn unit<B: Backend, const D: usize>(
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
    hidden: Tensor<B, 1>,
    head: Tensor<B, 1>,
}

/// `x min(threshold / (|x| + 1e-6), 1)`, `|x|` the L2 norm over the last dimension
/// (`Inkling2LoopL2Clip`).
fn l2_clip<B: Backend, const D: usize>(x: Tensor<B, D>, threshold: f64) -> Tensor<B, D> {
    let norm = (x.clone() * x.clone()).sum_dim(D - 1).sqrt();
    x * norm
        .add_scalar(1e-6)
        .recip()
        .mul_scalar(threshold)
        .clamp_max(1.0)
}

/// `c tanh(x / c)`.
fn softcap<B: Backend, const D: usize>(x: Tensor<B, D>, cap: f64) -> Tensor<B, D> {
    x.div_scalar(cap).tanh().mul_scalar(cap)
}

/// An RMSNorm with a scale: `weight rms(x)` in F32 (`Inkling2LoopRMSNorm`).
#[derive(Module, Debug)]
pub struct Norm<B: Backend> {
    weight: Param<Tensor<B, 1>>,
    eps: f64,
}

impl<B: Backend> Norm<B> {
    fn new(width: usize, eps: f64, device: &B::Device) -> Self {
        Self {
            weight: Param::from_tensor(Tensor::random(
                [width],
                Distribution::Normal(1.0, 0.1),
                device,
            )),
            eps,
        }
    }

    fn forward<const D: usize>(&self, x: Tensor<B, D>) -> Tensor<B, D> {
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
    scale: Param<Tensor<B, 2>>,
}

/// The relative position bias's bank of profiles, `[d_rel, extent]`, and once prepared
/// ([`Inkling::prepared`]) as rows, `[extent, d_rel]` in F32: row `d` the profile at distance `d`,
/// what a one-query step gathers; and as a prompt chunk's Toeplitz band.
#[derive(Module, Debug)]
pub struct RelProj<B: Backend> {
    proj: Param<Tensor<B, 2>>,
    rows: Option<Param<Tensor<B, 2>>>,
    /// The band's table, `[(band_tiles + 1) 32, 32 d_rel]` ([`band_tiles`]): row `(t, j)`
    /// (distance tile `t`, key column `j`), column `(m, k)` (query row `m` of its tile, component
    /// `k`), the profile `proj[k, 32 t + m - j]` where that distance lies in `0..extent`, zero
    /// elsewhere; the last tile's rows all zero ([`band_bias`]).
    band: Option<Param<Tensor<B, 2>>>,
    /// `[d_rel, 32 d_rel]`: `[k == k']` at column `(m, k')`, each component repeated for every
    /// row of a tile.
    band_spread: Option<Param<Tensor<B, 2>>>,
    /// `[32, 32 d_rel]`: `[m == m']` at column `(m', k)`, a tile row's own row kept.
    band_diagonal: Option<Param<Tensor<B, 2>>>,
}

/// Distance tiles a query tile's band covers for profiles `extent` positions long, when the tile's
/// first position is a multiple of 32: the key tile `t` tiles back holds distances
/// `32 t - 31 ..= 32 t + 31`, so tiles `0 ..= ceil(extent / 32)` (33 at Inkling's 1,024).
pub fn band_tiles(extent: usize) -> usize {
    extent.div_ceil(32) + 1
}

impl<B: Backend> RelProj<B> {
    fn prepare(&mut self) {
        if self.rows.is_none() {
            // Times one (exact, signed zeros too): a tensor of its own, where the transpose alone
            // would stay a view that every step's row select copies first.
            let rows = self.proj.val().cast(DType::F32).transpose().mul_scalar(1.0);
            self.rows = Some(Param::from_tensor(rows));
        }
        if self.band.is_none() {
            let [dr, extent] = self.proj.dims();
            let device = self.proj.device();
            let rows = self.rows.as_ref().expect("rows").val();
            // The profiles' rows with a zero row after them: where a distance lies outside the
            // extent the band reads it.
            let padded = Tensor::cat(vec![rows, Tensor::zeros([1, dr], &device)], 0);
            let tiles = band_tiles(extent);
            let mut at = Vec::with_capacity((tiles + 1) * 32 * 32);
            for t in 0..=tiles {
                for j in 0..32 {
                    for m in 0..32 {
                        let d = 32 * t as i64 + m - j;
                        let inside = t < tiles && (0..extent as i64).contains(&d);
                        at.push(if inside { d } else { extent as i64 });
                    }
                }
            }
            let n = at.len();
            let at = Tensor::<B, 1, Int>::from_data(TensorData::new(at, [n]), &device);
            let band = padded.select(0, at).reshape([(tiles + 1) * 32, 32 * dr]);
            let pattern = |rows: usize, f: &dyn Fn(usize, usize, usize) -> bool| {
                let v: Vec<f32> = (0..rows)
                    .flat_map(|r| {
                        (0..32 * dr)
                            .map(move |c| (c / dr, c % dr))
                            .map(move |(m, k)| (r, m, k))
                    })
                    .map(|(r, m, k)| if f(r, m, k) { 1.0 } else { 0.0 })
                    .collect();
                Tensor::<B, 2>::from_data(TensorData::new(v, [rows, 32 * dr]), &device)
            };
            self.band = Some(Param::from_tensor(band));
            self.band_spread = Some(Param::from_tensor(pattern(dr, &|r, _, k| r == k)));
            self.band_diagonal = Some(Param::from_tensor(pattern(32, &|r, m, _| r == m)));
        }
    }
}

/// A prompt chunk's position bias as a band (Lottolabs' Toeplitz table): for
/// `rs`, each query row's `d_rel` components (`[t heads, d_rel]`, rows `(query, head)`), the bias
/// `[1, heads, t, n]` over the keys `at` names ([`RelativeIndex`]'s `band`, one index a query
/// tile). A query tile's bias at distance tile `t` is `sum_k diag(rs[:, k]) W[t, k]`, every
/// distance tile at once as one product, `D [t heads, 32 d_rel] x band^T`, `D`'s row `(Q, h, m)`
/// holding row `m`'s components at columns `(m, k)` (`rs (Q, h, m) x spread`, times `diagonal`).
/// Each key's column of the result is then a row select of the product's transpose, its index
/// the pair's distance tile and column, so no op here works on pieces smaller than a tile row
/// and none grows with `rows x keys`, where the dense table's did (56% of a 32-row visit's
/// trace entries). Its sums are `d_rel` products each, as the dense table's, and zero where
/// the distance lies past the extent (the far pairs).
fn band_bias<B: Backend>(
    proj: &RelProj<B>,
    rs: Tensor<B, 2>,
    at: &Tensor<B, 1, Int>,
    [t, hs, n]: [usize; 3],
) -> Tensor<B, 4> {
    let dr = rs.dims()[1];
    let nq = t / 32;
    let val = |p: &Option<Param<Tensor<B, 2>>>| p.as_ref().expect("prepared").val();
    let rows = rs
        .reshape([nq, 32, hs, dr])
        .swap_dims(1, 2)
        .reshape([t * hs, dr]);
    // The diagonal, one `[32, 32 d_rel]` block, read again down every query tile's rows as it lies
    // (a block broadcast), where an `expand` copied it `nq heads` times on the card.
    let diagonal = val(&proj.band_diagonal).reshape([1, 32, 32 * dr]);
    let d = (rows
        .matmul(val(&proj.band_spread))
        .reshape([nq * hs, 32, 32 * dr])
        * diagonal)
        .reshape([t * hs, 32 * dr]);
    // `[(band_tiles + 1) 32, t heads]`: row `(t, j)`, column `(Q, h, m)`; then stacked by query
    // tile, `[nq (band_tiles + 1) 32, heads 32]` (whole tiles move), for one select of every
    // tile's rows (`at`, [`band_rows`]): `[nq n, heads 32]`, rows `(Q, key)`.
    let r = val(&proj.band).dims()[0];
    let picked = val(&proj.band)
        .matmul(d.transpose())
        .reshape([r, nq, hs * 32])
        .swap_dims(0, 1)
        .reshape([nq * r, hs * 32])
        .select(0, at.clone());
    // `[nq, heads 32, n]` -> `[heads, nq, 32, n]`, whole `[32, n]` slabs.
    picked
        .reshape([nq, n, hs * 32])
        .swap_dims(1, 2)
        .reshape([nq, hs, 32, n])
        .swap_dims(0, 1)
        .reshape([1, hs, t, n])
}

/// The rows of the band stacked by query tile ([`band_bias`]) for the keys at `keys` (`[n]`,
/// positions), the queries' first position `start` (`[1]`, a multiple of 32): `[t / 32 n]`, query
/// tile `Q`'s keys from `Q n`. Key `p` in tile `kt` at column `j = p % 32`, from query tile `Q`
/// (position tile `Q'`), lies `Q' - kt` tiles back: its row of `Q`'s block is `32 (Q' - kt) + j`
/// while `Q' - kt` is below `tiles` ([`band_tiles`]), else the zero tile's row `j`.
/// `32 (Q' - kt) = start + 32 Q - p + j`, so no division.
fn band_rows<B: Backend>(
    start: Tensor<B, 1, Int>,
    keys: Tensor<B, 1, Int>,
    t: usize,
    tiles: usize,
) -> Tensor<B, 1, Int> {
    let [n] = keys.dims();
    let nq = t / 32;
    let device = keys.device();
    let j = keys
        .clone()
        .remainder_scalar(32)
        .reshape([1, n])
        .expand([nq, n]);
    let q = Tensor::<B, 1, Int>::arange(0..nq as i64, &device).reshape([nq, 1]);
    // `32 (Q' - kt)`, `[nq, n]`.
    let back = (start.expand([n]) - keys).reshape([1, n]).expand([nq, n])
        + j.clone()
        + q.clone().mul_scalar(32).expand([nq, n]);
    let outside = back
        .clone()
        .lower_elem(0)
        .bool_or(back.clone().greater_elem(32 * (tiles as i64 - 1)));
    // Query tile `Q`'s block starts at `Q (tiles + 1) 32`.
    let block = q.mul_scalar(32 * (tiles as i64 + 1)).expand([nq, n]);
    let zero = j.clone().add_scalar(32 * tiles as i64);
    ((back + j).mask_where(outside, zero) + block).reshape([nq * n])
}

/// A depthwise causal convolution's taps, `[channels, 1, kernel]` (PyTorch `Conv1d`), and once
/// prepared ([`Inkling::prepared`]) as rows, `[1, kernel, channels]`, row `j` the tap of the window's
/// `j`th input (the oldest first).
#[derive(Module, Debug)]
pub struct Conv<B: Backend> {
    weight: Param<Tensor<B, 3>>,
    taps: Option<Param<Tensor<B, 3>>>,
}

impl<B: Backend> Conv<B> {
    fn prepare(&mut self) {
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
    weight: Option<Param<Tensor<B, 3>>>,
    static_w: Option<Param<Tensor<B, 2>>>,
    weight_proj: Option<Linear<B>>,
    /// Prepared: the static taps as rows, `[1, kernel, channels]`, the oldest input's first.
    taps: Option<Param<Tensor<B, 3>>>,
    /// Prepared where the taps are dynamic (`weight_proj`): the static taps by head, `[1, kernel,
    /// kv_heads, head_dim]`, to which a decode row's dynamic taps add as a column a head.
    heads: Option<Param<Tensor<B, 4>>>,
}

impl<B: Backend> KvConv<B> {
    fn prepare(&mut self, kv_heads: usize) {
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

#[derive(Module, Debug)]
pub struct Attention<B: Backend> {
    wq_du: Linear<B>,
    wk_dv: Linear<B>,
    wv_dv: Linear<B>,
    wo_ud: Linear<B>,
    /// The output gate's projection of the query's input.
    gate_attn: Linear<B>,
    /// The position state's projection, `[hidden] -> [heads d_rel]`.
    wr_du: Linear<B>,
    attn_sink_proj: Linear<B>,
    q_l2_clip: Scale<B>,
    rel_l2_clip: Scale<B>,
    rel_logits_proj: RelProj<B>,
    k_sconv: KvConv<B>,
    v_sconv: KvConv<B>,
}

/// A message gate (`controllers.*`): `(1 - tanh(z F)) x + tanh(z G) m`, `z = [rms(x); rms(m)] D`.
#[derive(Module, Debug)]
pub struct Gate<B: Backend> {
    down: Linear<B>,
    forget: Linear<B>,
    gain: Linear<B>,
}

#[derive(Module, Debug)]
pub struct Controllers<B: Backend> {
    attn: Gate<B>,
    k: Gate<B>,
    v: Gate<B>,
    mlp: Gate<B>,
}

/// The MoE's router and, on the card, its experts as dense matrices
/// ([`Inkling::with_dense_experts`]), in chunks of [`InklingConfig::expert_chunk`] experts.
#[derive(Module, Debug)]
pub struct Moe<B: Backend> {
    gate: Linear<B>,
    /// The selection bias (`e_score_correction_bias`): it chooses experts, it does not weight them.
    gate_bias: Param<Tensor<B, 1>>,
    dense: Vec<DenseChunk<B>>,
}

/// A chunk of experts as three dense matrices ([`crate::moe::DenseExperts`]). One chunk holds every
/// expert ([`InklingConfig::expert_chunk`]): a routed product reads any expert's block of it. Its
/// dense products are the routed form's reference, eager: one over all 128 of Inkling 2 Mini's
/// experts in a trace filled a unit's program cache with two layers (card 1, 2026-11-25).
pub use crate::moe::DenseExperts as DenseChunk;

#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    attn: Attention<B>,
    /// The sliding layers' input norm.
    attn_norm: Option<Norm<B>>,
    /// The full layers' query, key and value input norms.
    q_input_norm: Option<Norm<B>>,
    k_input_norm: Option<Norm<B>>,
    v_input_norm: Option<Norm<B>>,
    mlp_norm: Norm<B>,
    attn_sconv: Conv<B>,
    mlp_sconv: Conv<B>,
    mlp: Moe<B>,
    /// The looped layers' message gates.
    controllers: Option<Controllers<B>>,
    /// The attention input's query (a sliding layer past the first), or the q, k and v inputs'
    /// three (a full layer), `[3, hidden]`.
    attn_query: Option<Param<Tensor<B, 1>>>,
    attn_queries: Option<Param<Tensor<B, 2>>>,
    mlp_query: Param<Tensor<B, 1>>,
}

/// The Inkling 2 text model.
#[derive(Module, Debug)]
pub struct Inkling<B: Backend> {
    embed: Embedding<B>,
    embed_norm: Norm<B>,
    layers: Vec<Layer<B>>,
    norm: Norm<B>,
    unembed: Linear<B>,
    output_query: Param<Tensor<B, 1>>,
    /// Each looped layer's message queries, two rows a layer: `[query, mlp]` and `[key, value]`.
    message_queries: Option<Param<Tensor<B, 2>>>,
    message_kv_queries: Option<Param<Tensor<B, 2>>>,
    #[module(skip)]
    config: InklingConfig,
    /// The experts, where they are not dense matrices on the module.
    #[module(skip)]
    bank: Option<Arc<ExpertBank>>,
    /// The embedding table and the head as row and column pieces of one shape (bar the last), where
    /// [`Inkling::pretrained_for_inference_in_parts`] made them so (each a run a channel holds
    /// beside 27 GB of BFP8 experts, where the whole table's 232 MB a channel finds none); then
    /// `embed` and `unembed` are never made on the device.
    embed_parts: Vec<Param<Tensor<B, 2>>>,
    unembed_parts: Vec<Param<Tensor<B, 2>>>,
    /// The scales of ones the unit norms take on the card ([`unit`]): not the checkpoint's.
    ones_hidden: Param<Tensor<B, 1>>,
    ones_head: Param<Tensor<B, 1>>,
    /// The numeric contract the model was made for ([`Inkling::for_inference`]), or `None`.
    #[module(skip)]
    numerics: Option<burn_tt::Numerics>,
    /// What it was loaded from ([`burn_tt::snapshot::files`]); empty where that is not known, and it keeps no
    /// trace snapshot then.
    #[module(skip)]
    files: String,
}

impl<B: Backend> Layer<B> {
    fn new(cfg: &InklingConfig, index: usize, device: &B::Device) -> Self {
        let (h, hd) = (cfg.hidden, cfg.head_dim);
        let full = cfg.is_full(index);
        let kv = cfg.kv_heads * hd;
        let kv_conv = || {
            if full {
                KvConv {
                    weight: None,
                    static_w: Some(param([cfg.conv_kernel, kv], device)),
                    weight_proj: Some(linear(h, cfg.kv_heads * cfg.conv_kernel, device)),
                    taps: None,
                    heads: None,
                }
            } else {
                KvConv {
                    weight: Some(param([kv, 1, cfg.conv_kernel], device)),
                    static_w: None,
                    weight_proj: None,
                    taps: None,
                    heads: None,
                }
            }
        };
        let extent = if full { cfg.rel_extent } else { cfg.window };
        let gate = || Gate {
            down: linear(2 * h, cfg.gate_rank, device),
            forget: linear(cfg.gate_rank, h, device),
            gain: linear(cfg.gate_rank, h, device),
        };
        let norm = || Norm::new(h, cfg.eps, device);
        Self {
            attn: Attention {
                wq_du: linear(h, cfg.heads * hd, device),
                wk_dv: linear(h, kv, device),
                wv_dv: linear(h, kv, device),
                wo_ud: linear(cfg.heads * hd, h, device),
                gate_attn: linear(h, cfg.heads * hd, device),
                wr_du: linear(h, cfg.heads * cfg.d_rel, device),
                attn_sink_proj: linear(h, cfg.heads, device),
                q_l2_clip: Scale {
                    scale: param([cfg.heads, hd], device),
                },
                rel_l2_clip: Scale {
                    scale: param([cfg.heads, cfg.d_rel], device),
                },
                rel_logits_proj: RelProj {
                    proj: param([cfg.d_rel, extent], device),
                    rows: None,
                    band: None,
                    band_spread: None,
                    band_diagonal: None,
                },
                k_sconv: kv_conv(),
                v_sconv: kv_conv(),
            },
            attn_norm: (!full).then(norm),
            q_input_norm: full.then(norm),
            k_input_norm: full.then(norm),
            v_input_norm: full.then(norm),
            mlp_norm: norm(),
            attn_sconv: Conv {
                weight: param([h, 1, cfg.conv_kernel], device),
                taps: None,
            },
            mlp_sconv: Conv {
                weight: param([h, 1, cfg.conv_kernel], device),
                taps: None,
            },
            mlp: Moe {
                gate: linear(h, cfg.experts, device),
                gate_bias: param([cfg.experts], device),
                dense: Vec::new(),
            },
            controllers: cfg.is_loop(index).then(|| Controllers {
                attn: gate(),
                k: gate(),
                v: gate(),
                mlp: gate(),
            }),
            attn_query: (index > 0 && !full).then(|| param([h], device)),
            attn_queries: (index > 0 && full).then(|| param([3, h], device)),
            mlp_query: param([h], device),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The experts.

/// One expert's dequantised weights, each `[in, out]` row-major (a product's `B`): `gate` and `up`
/// `[hidden, expert_ff]`, `down` `[expert_ff, hidden]`.
pub use crate::moe::ExpertWeights as Expert;

/// Where a packed expert tensor lies in the file: `[experts, rows, ...]`.
#[derive(Clone, Debug)]
enum Packed {
    /// NVFP4: two E2M1 codes a byte (the even element in the low nibble), an E4M3 scale a 16
    /// values, and a factor an expert, `amax / denominator`.
    Nvfp4 {
        codes: usize,
        scales: usize,
        factor: Vec<f32>,
    },
    /// MXFP8: E4M3 values, an E8M0 scale (`2^(s - 127)`) a 32.
    Mxfp8 { values: usize, scales: usize },
}

#[derive(Clone, Debug)]
struct PackedLayer {
    /// `[experts, 2 expert_ff, hidden]`, the gate and up rows interleaved (`g0, u0, g1, ...`).
    w13: Packed,
    /// `[experts, hidden, expert_ff]`.
    w2: Packed,
}

/// The E2M1 values of the 16 codes.
const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// An E8M0 byte's power of two, `2^(s - 127)`, for the exponents a checkpoint's scales use: the
/// subnormal `2^-127` and the NaN 255 are refused rather than guessed.
fn e8m0(s: u8) -> f32 {
    assert!(
        (1..255).contains(&s),
        "an MXFP8 scale of {s}: not a normal power of two"
    );
    f32::from_bits((s as u32) << 23)
}

/// The experts of every layer, packed as the checkpoint stores them in the memory-mapped file,
/// each dequantised when asked for (`transformers`' `Inkling2LoopDequantizeExperts`, value for
/// value), the most recently used kept. With [`ExpertBank::rounded`], each expert is also put through
/// a block floating-point format as the card would hold it ([`bfp_round_trip`]): the host
/// reference of a performance-contract model.
pub struct ExpertBank {
    path: std::path::PathBuf,
    file: memmap2::Mmap,
    layers: Vec<PackedLayer>,
    hidden: usize,
    ff: usize,
    experts: usize,
    format: Option<Format>,
    cache: Mutex<ExpertCache>,
    capacity: usize,
}

impl std::fmt::Debug for ExpertBank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertBank")
            .field("layers", &self.layers.len())
            .field("experts", &self.experts)
            .field("format", &self.format)
            .finish()
    }
}

/// Finds the packed experts' tensors in the file, recording what does not match.
struct Lookup<'a> {
    tensors: &'a safetensors::SafeTensors<'a>,
    base: usize,
    problems: Vec<String>,
}

impl Lookup<'_> {
    /// The offset of `name` in the file, if it is a `dtype` tensor of `shape`.
    fn at(&mut self, name: &str, dtype: safetensors::Dtype, shape: &[usize]) -> Option<usize> {
        match self.tensors.tensor(name) {
            Ok(t) if t.dtype() == dtype && t.shape() == shape => {
                Some(t.data().as_ptr() as usize - self.base)
            }
            Ok(t) => {
                self.problems.push(format!(
                    "'{name}' is {:?} {:?}, not {dtype:?} {shape:?}",
                    t.dtype(),
                    t.shape()
                ));
                None
            }
            Err(err) => {
                self.problems.push(format!("'{name}': {err}"));
                None
            }
        }
    }

    /// The F32 values of `name`, a `[len]` tensor.
    fn floats(&mut self, name: &str, len: usize) -> Option<Vec<f32>> {
        self.at(name, safetensors::Dtype::F32, &[len])?;
        let t = self.tensors.tensor(name).ok()?;
        Some(
            t.data()
                .chunks(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        )
    }

    /// Expert tensor `w` of the layer whose names start `prefix`, `[experts, rows, cols]` as values:
    /// NVFP4 (`nv`) or MXFP8.
    fn packed(
        &mut self,
        prefix: &str,
        w: &str,
        nv: bool,
        [e, rows, cols]: [usize; 3],
    ) -> Option<Packed> {
        let name = format!("{prefix}{w}");
        if nv {
            let codes = self.at(&name, safetensors::Dtype::U8, &[e, rows, cols / 2]);
            let scales = self.at(
                &format!("{name}_scale"),
                safetensors::Dtype::F8_E4M3,
                &[e, rows, cols / 16],
            );
            let amax = self.floats(&format!("{name}_amax"), e);
            let denom = self.floats(&format!("{name}_outer_scale_denominator"), 1);
            let denom = denom?[0];
            Some(Packed::Nvfp4 {
                codes: codes?,
                scales: scales?,
                // `amax.float() / denominator.float()`, as the reference divides.
                factor: amax?.iter().map(|a| a / denom).collect(),
            })
        } else {
            let values = self.at(&name, safetensors::Dtype::F8_E4M3, &[e, rows, cols]);
            let scales = self.at(
                &format!("{name}_scale"),
                safetensors::Dtype::U8,
                &[e, rows, cols / 32],
            );
            Some(Packed::Mxfp8 {
                values: values?,
                scales: scales?,
            })
        }
    }
}

/// The bank's dequantised experts and the order they were made in (the oldest evicted first).
type ExpertCache = (
    HashMap<(usize, usize), Arc<Expert>>,
    VecDeque<(usize, usize)>,
);

impl ExpertBank {
    /// The experts of `cfg.layers` layers in the checkpoint at `path`, every shape checked.
    pub fn open(path: &Path, cfg: &InklingConfig) -> Result<Self, LoadError> {
        if !path.exists() {
            return Err(LoadError::NotFetched(path.to_path_buf()));
        }
        let f = std::fs::File::open(path).map_err(|e| LoadError::Store(e.to_string()))?;
        // SAFETY: the pinned checkpoint is read-only and verified; nothing writes it while mapped.
        let file =
            unsafe { memmap2::Mmap::map(&f) }.map_err(|e| LoadError::Store(e.to_string()))?;
        let tensors = safetensors::SafeTensors::deserialize(&file)
            .map_err(|e| LoadError::Store(e.to_string()))?;
        let (e, h, ff) = (cfg.experts, cfg.hidden, cfg.expert_ff);
        let mut find = Lookup {
            tensors: &tensors,
            base: file.as_ptr() as usize,
            problems: Vec::new(),
        };
        let mut layers = Vec::new();
        for layer in 0..cfg.layers {
            let p = format!("model.llm.layers.{layer}.mlp.experts.");
            let nv = tensors.tensor(&format!("{p}w13_weight_amax")).is_ok();
            let w13 = find.packed(&p, "w13_weight", nv, [e, 2 * ff, h]);
            let w2 = find.packed(&p, "w2_weight", nv, [e, h, ff]);
            match (w13, w2) {
                (Some(w13), Some(w2)) => layers.push(PackedLayer { w13, w2 }),
                _ => find
                    .problems
                    .push(format!("layer {layer}'s experts are incomplete")),
            }
        }
        let problems = find.problems;
        if !problems.is_empty() {
            return Err(LoadError::Mismatch(problems));
        }
        Ok(Self {
            path: path.to_path_buf(),
            file,
            layers,
            hidden: h,
            ff,
            experts: e,
            format: None,
            cache: Mutex::new((HashMap::new(), VecDeque::new())),
            // 128 experts of 32 MB (F32): 4 GB, a token's top 8 at sixteen layers.
            capacity: 128,
        })
    }

    /// The same experts put through `format` (a block floating-point format) as they are read, as
    /// the card holds them: the host reference of a model whose experts the card stores so.
    pub fn rounded(&self, format: Format) -> Self {
        // A second mapping of the same file: each bank owns its map.
        let f = std::fs::File::open(&self.path).expect("the checkpoint");
        // SAFETY: as in `open`.
        let file = unsafe { memmap2::Mmap::map(&f) }.expect("mapping the checkpoint");
        Self {
            path: self.path.clone(),
            file,
            layers: self.layers.clone(),
            hidden: self.hidden,
            ff: self.ff,
            experts: self.experts,
            format: Some(format),
            cache: Mutex::new((HashMap::new(), VecDeque::new())),
            capacity: self.capacity,
        }
    }

    pub fn format(&self) -> Option<Format> {
        self.format
    }

    /// The dequantised rows of `w` (`rows x cols` of expert `expert`), PyTorch's `[out, in]`.
    fn rows(&self, w: &Packed, expert: usize, rows: usize, cols: usize) -> Vec<f32> {
        let bytes = &self.file[..];
        let mut out = vec![0f32; rows * cols];
        match w {
            Packed::Nvfp4 {
                codes,
                scales,
                factor,
            } => {
                let codes = &bytes[codes + expert * rows * cols / 2..][..rows * cols / 2];
                let scales = &bytes[scales + expert * rows * cols / 16..][..rows * cols / 16];
                let factor = factor[expert];
                for (i, (dst, pair)) in out.chunks_mut(2).zip(codes).enumerate() {
                    let scale = e4m3(scales[i * 2 / 16]);
                    dst[0] = (E2M1[(pair & 0xf) as usize] * scale) * factor;
                    dst[1] = (E2M1[(pair >> 4) as usize] * scale) * factor;
                }
            }
            Packed::Mxfp8 { values, scales } => {
                let values = &bytes[values + expert * rows * cols..][..rows * cols];
                let scales = &bytes[scales + expert * rows * cols / 32..][..rows * cols / 32];
                for (i, (dst, &v)) in out.iter_mut().zip(values).enumerate() {
                    *dst = e4m3(v) * e8m0(scales[i / 32]);
                }
            }
        }
        out
    }

    /// Expert `expert` of layer `layer`, dequantised (and rounded, [`Self::rounded`]).
    fn dequantise(&self, layer: usize, expert: usize) -> Expert {
        let (h, ff) = (self.hidden, self.ff);
        let packed = &self.layers[layer];
        // w13: `[2 ff, h]`, gate row `f` at `2 f`, up row `f` at `2 f + 1` (`Interleave(dim=1)`).
        let w13 = self.rows(&packed.w13, expert, 2 * ff, h);
        let w2 = self.rows(&packed.w2, expert, h, ff);
        let mut gate = vec![0f32; h * ff];
        let mut up = vec![0f32; h * ff];
        for f in 0..ff {
            for c in 0..h {
                gate[c * ff + f] = w13[2 * f * h + c];
                up[c * ff + f] = w13[(2 * f + 1) * h + c];
            }
        }
        let mut down = vec![0f32; ff * h];
        for r in 0..h {
            for c in 0..ff {
                down[c * h + r] = w2[r * ff + c];
            }
        }
        if let Some(format) = self.format {
            gate = bfp_round_trip(&gate, ff, format);
            up = bfp_round_trip(&up, ff, format);
            down = bfp_round_trip(&down, h, format);
        }
        Expert { gate, up, down }
    }

    /// Expert `expert` of layer `layer`, from the cache or dequantised.
    pub fn expert(&self, layer: usize, expert: usize) -> Arc<Expert> {
        let key = (layer, expert);
        if let Some(e) = self.cache.lock().unwrap().0.get(&key) {
            return e.clone();
        }
        let made = Arc::new(self.dequantise(layer, expert));
        let mut cache = self.cache.lock().unwrap();
        let (map, order) = &mut *cache;
        if map.insert(key, made.clone()).is_none() {
            order.push_back(key);
        }
        while order.len() > self.capacity {
            if let Some(old) = order.pop_front() {
                map.remove(&old);
            }
        }
        made
    }

    /// Layer `layer`'s experts `range` as the three dense matrices of a [`DenseChunk`]: `gate` and
    /// `up` `[hidden, n ff]` and `down` `[n ff, hidden]`, row-major, `n` the range's length.
    pub fn dense(&self, layer: usize, range: std::ops::Range<usize>) -> [Vec<f32>; 3] {
        if self.format.is_some() {
            return self.dense_by_expert(layer, range);
        }
        // Each value dequantised straight into its place, in parallel over disjoint rows of each
        // result: `rows`' values, bit for bit, with no expert's own copy.
        [0, 1, 2].map(|which| {
            crate::fp8::whole(&Projection {
                bank: self,
                layer,
                range: range.clone(),
                which,
            })
        })
    }

    /// Value `i` (row-major) of `w`'s `rows x cols` matrix of expert `expert`, as [`Self::rows`]
    /// dequantises it.
    fn reader<'a>(
        &'a self,
        w: &'a Packed,
        expert: usize,
        rows: usize,
        cols: usize,
    ) -> impl Fn(usize) -> f32 + 'a {
        let bytes = &self.file[..];
        let e4m3 = crate::fp8::e4m3_looked_up;
        let (a, b, factor, nvfp4) = match w {
            Packed::Nvfp4 {
                codes,
                scales,
                factor,
            } => (
                &bytes[codes + expert * rows * cols / 2..][..rows * cols / 2],
                &bytes[scales + expert * rows * cols / 16..][..rows * cols / 16],
                factor[expert],
                true,
            ),
            Packed::Mxfp8 { values, scales } => (
                &bytes[values + expert * rows * cols..][..rows * cols],
                &bytes[scales + expert * rows * cols / 32..][..rows * cols / 32],
                1.0,
                false,
            ),
        };
        move |i| {
            if nvfp4 {
                let pair = a[i / 2];
                let code = if i % 2 == 0 { pair & 0xf } else { pair >> 4 };
                (E2M1[code as usize] * e4m3(b[i / 16])) * factor
            } else {
                e4m3(a[i]) * e8m0(b[i / 32])
            }
        }
    }

    /// [`Self::dense`] an expert at a time ([`Self::dequantise`], rounded where the bank rounds),
    /// then copied into place: what a rounded bank gives, and the fused one's oracle.
    fn dense_by_expert(&self, layer: usize, range: std::ops::Range<usize>) -> [Vec<f32>; 3] {
        let (h, ff, e) = (self.hidden, self.ff, range.len());
        let experts: Vec<Expert> = range
            .into_par_iter()
            .map(|x| self.dequantise(layer, x))
            .collect();
        let mut gate = vec![0f32; h * e * ff];
        let mut up = vec![0f32; h * e * ff];
        gate.par_chunks_mut(e * ff)
            .zip(up.par_chunks_mut(e * ff))
            .enumerate()
            .for_each(|(c, (g, u))| {
                for (x, ex) in experts.iter().enumerate() {
                    g[x * ff..][..ff].copy_from_slice(&ex.gate[c * ff..][..ff]);
                    u[x * ff..][..ff].copy_from_slice(&ex.up[c * ff..][..ff]);
                }
            });
        let mut down = Vec::with_capacity(e * ff * h);
        for ex in &experts {
            down.extend_from_slice(&ex.down);
        }
        [gate, up, down]
    }
}

/// One of [`ExpertBank::dense`]'s three matrices of a layer (0 `gate`, 1 `up`, 2 `down`), dequantised by the block from
/// the mapped file. Not of a bank that rounds.
pub struct Projection<B> {
    pub bank: B,
    pub layer: usize,
    pub range: std::ops::Range<usize>,
    pub which: usize,
}

impl<B: std::ops::Deref<Target = ExpertBank> + Send + Sync> RowSource for Projection<B> {
    fn shape(&self) -> [usize; 2] {
        let wide = self.range.len() * self.bank.ff;
        match self.which {
            2 => [wide, self.bank.hidden],
            _ => [self.bank.hidden, wide],
        }
    }

    fn fill(
        &self,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        out: &mut [f32],
        stride: usize,
    ) {
        let bank = &*self.bank;
        assert!(bank.format.is_none(), "a bank that rounds gives no source");
        let (h, ff) = (bank.hidden, bank.ff);
        let packed = &bank.layers[self.layer];
        // The experts lie along `gate` and `up`'s columns and `down`'s rows, `ff` each.
        let down = self.which == 2;
        let along = if down { rows.clone() } else { cols.clone() };
        let mut at = along.start;
        while at < along.end {
            let x = at / ff;
            let until = ((x + 1) * ff).min(along.end);
            let expert = self.range.start + x;
            if down {
                // w2 is `[h, ff]`: its columns are the block's rows.
                let w2 = bank.reader(&packed.w2, expert, h, ff);
                for (k, r) in cols.clone().enumerate() {
                    for row in at..until {
                        out[(row - rows.start) * stride + k] = w2(r * ff + row - x * ff);
                    }
                }
            } else {
                // w13 is `[2 ff, h]`, gate's row `f` at `2 f` and up's at `2 f + 1`.
                let w13 = bank.reader(&packed.w13, expert, 2 * ff, h);
                for col in at..until {
                    let row = (2 * (col - x * ff) + self.which) * h;
                    for (k, c) in rows.clone().enumerate() {
                        out[k * stride + col - cols.start] = w13(row + c);
                    }
                }
            }
            at = until;
        }
    }
}

/// The checkpoint: its directory under `vendor/weights/` and its file.
const INKLING_FILES: (&str, &str) = ("inkling-2-mini", "model-00001-of-00001.safetensors");

// ---------------------------------------------------------------------------------------------
// The MoE.

/// The routing of `x` (`[t, hidden]`): [`crate::moe::sigmoid_routing`] with this layer's router
/// (`mlp.gate`, F32), its selection bias, `top_k` and `route_scale`.
/// The model code's section on `device` for the ops queued until it is dropped
/// ([`burn_tt::profile::section`], `TT_SECTIONS=1`; nothing otherwise).
fn section<B: Backend>(device: &B::Device, name: &'static str) -> burn_tt::profile::Section {
    burn_tt::profile::section::<B>(device, name)
}

pub fn route<B: Backend>(cfg: &InklingConfig, moe: &Moe<B>, x: Tensor<B, 2>) -> Routing<B> {
    crate::moe::sigmoid_routing(
        x,
        moe.gate.weight.val(),
        moe.gate_bias.val(),
        cfg.top_k,
        cfg.route_scale,
    )
}

/// Whether [`moe_experts`] takes the routed form on the card; on unless turned off.
static ROUTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Turn the routed form off (or back on), process-wide: off, the card computes every expert (the
/// dense form). For gates' comparisons. Dev-facing.
#[doc(hidden)]
pub fn set_routed_experts(on: bool) {
    ROUTED.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// The MoE's output `[t, hidden]` for `x` (`[t, hidden]`, normed) and its routing (each token's
/// experts and their weights, [`route`]'s). One arithmetic for both forms of the experts:
/// `sum_e (w_e act_e) @ down_e`, `act_e = softcap(x gate_e, 4) sigmoid(x gate_e) softcap(x up_e, 25)`,
/// the sum the product's over the chosen experts' rows in ascending expert order (a zero-weighted
/// expert adds exact zeros).
///
/// - **Dense** ([`Moe`]'s three matrices, the card): every expert computed, two products of width
///   `experts expert_ff` and one of depth `experts expert_ff`.
/// - **From the bank** (the host): expert by expert, each routed expert's tokens through its own
///   three products, the contributions added in ascending expert order: the same sum, apart from
///   where its roundings fall. Reads the weights back: for a backend whose tensors are on the host.
///
/// The dense form and the bank take the weights as `[t, experts]` ([`Routing::dense`]); the routed
/// form takes the ids and their weights as they are.
pub fn moe_experts<B: Backend>(
    cfg: &InklingConfig,
    moe: &Moe<B>,
    bank: Option<(&ExpertBank, usize)>,
    x: Tensor<B, 2>,
    routing: &Routing<B>,
) -> Tensor<B, 2> {
    let ff = cfg.expert_ff;
    let act = |g: Tensor<B, 2>, u: Tensor<B, 2>| {
        softcap(g.clone(), cfg.gate_softcap) * sigmoid(g) * softcap(u, cfg.up_softcap)
    };
    // The routed form: each token's products read only its experts' blocks of the whole matrices,
    // chosen on the card -- the dense form's arithmetic over the chosen blocks, bit for bit.
    if moe.dense.len() == 1 && ROUTED.load(std::sync::atomic::Ordering::Relaxed) {
        if let Some(y) =
            crate::moe::routed_experts(cfg.layout(), &moe.dense[0], x.clone(), routing, &act)
        {
            return y;
        }
    }
    if !moe.dense.is_empty() {
        return crate::moe::dense_experts(cfg.layout(), &moe.dense, x, routing, &act);
    }
    let (bank, layer) = bank.expect("the experts: dense on the module, or a bank");
    crate::moe::bank_experts(x, routing, ff, &|j| bank.expert(layer, j), &act)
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
fn attention_residual_rows<B: Backend>(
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
    fn forward(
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

impl<B: Backend> Conv<B> {
    /// `(conv(x) + x) / sqrt(kernel + 1)` (`Inkling2LoopShortConvolution`).
    fn forward(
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
    fn forward(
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

// ---------------------------------------------------------------------------------------------
// Attention.

/// What every attention of one pass shares, made once from its tokens' positions.
pub struct RelativeIndex<B: Backend> {
    /// Rows of the per-pass `[t extent, heads]` table each `(query, key)` reads: the query's row
    /// times `extent`, plus the distance clamped into `0..extent`. With a band, none.
    index: Option<Tensor<B, 1, Int>>,
    /// `(query, key)` pairs at or past the extent, whose bias is zero: `[1, 1, t, len]`. With a
    /// band, none (its zeros are the far pairs').
    far: Option<Tensor<B, 4, Bool>>,
    /// A prompt chunk of whole query tiles: the band's rows ([`band_rows`]), over every position,
    /// where the bias is made as a band ([`band_bias`]) and neither `index` nor `far` is.
    band: Option<Tensor<B, 1, Int>>,
    /// Keys a full layer's query must not see (later positions), and a sliding layer's (later, or
    /// `window` or more back): `[1, 1, t, len]`.
    full_mask: Tensor<B, 4, Bool>,
    sliding_mask: Tensor<B, 4, Bool>,
    /// The full layers' log scale of each query, one a head, `[1, t, heads, 1]`: a column of the
    /// `[1, t, heads, d]` queries and position states, read as it lies by their product (made once a
    /// chunk; an `expand` to their width at each full layer was a copy on the card). `None` where
    /// every position is below the floor (the scale is exactly 1).
    tau: Option<Tensor<B, 4>>,
    len: usize,
    /// Where attention runs flash-style and a sliding layer's window is fewer blocks than every
    /// one: those blocks (`attention_sinks::window_blocks`) and the pairs over their positions
    /// alone, as `index`, `far` and `sliding_mask` over every position.
    window: Option<Window<B>>,
}

/// A sliding layer's blocks and its pairs over their positions ([`RelativeIndex::window`]).
struct Window<B: Backend> {
    blocks: Tensor<B, 2, Int>,
    index: Option<Tensor<B, 1, Int>>,
    far: Option<Tensor<B, 4, Bool>>,
    band: Option<Tensor<B, 1, Int>>,
    sliding_mask: Tensor<B, 4, Bool>,
    len: usize,
}

impl<B: Backend> RelativeIndex<B> {
    /// For queries at `positions` (`[t]`, consecutive) over the first `len` positions;
    /// `below_floor` when every position is known to be below `log_floor - 1`; `tile_start` when
    /// the first position is known to be a multiple of 32, where a chunk of whole query tiles
    /// makes its bias as a band ([`band_bias`]).
    pub fn new(
        cfg: &InklingConfig,
        positions: Tensor<B, 1, Int>,
        len: usize,
        below_floor: bool,
        tile_start: bool,
    ) -> Self {
        let [t] = positions.dims();
        let device = positions.device();
        assert_eq!(
            cfg.window, cfg.rel_extent,
            "one position table extent for both kinds of layer"
        );
        let extent = cfg.rel_extent as i64;
        // A chunk of whole query tiles from a tile's start makes its bias as a
        // band.
        let banded = tile_start && t >= 32 && t % 32 == 0;
        let tiles = band_tiles(cfg.rel_extent);
        // Each query's pairs with the keys at `keys` (`n` of them): the table rows and the far
        // pairs (or the band's rows), the later keys and the sliding layers' mask.
        let pairs = |keys: Tensor<B, 1, Int>, n: usize| {
            let d = positions.clone().reshape([t, 1]).expand([t, n])
                - keys.clone().reshape([1, n]).expand([t, n]);
            let later = d.clone().lower_elem(0);
            let sliding_mask = later
                .clone()
                .bool_or(d.clone().greater_equal_elem(cfg.window as i64));
            if banded {
                let band = band_rows(positions.clone().narrow(0, 0, 1), keys, t, tiles);
                return (None, None, Some(band), later, sliding_mask);
            }
            let far = d.clone().greater_equal_elem(extent);
            let rows = Tensor::<B, 1, Int>::arange(0..t as i64, &device)
                .mul_scalar(extent)
                .reshape([t, 1])
                .expand([t, n]);
            let index = (d.clamp(0, extent - 1) + rows).reshape([t * n]);
            (Some(index), Some(far), None, later, sliding_mask)
        };
        let (index, far, band, later, sliding_mask) =
            pairs(Tensor::<B, 1, Int>::arange(0..len as i64, &device), len);
        let window = crate::attention_sinks::flash_window(&positions, cfg.window, len).map(
            |(blocks, keys)| {
                let n = keys.dims()[0];
                let (index, far, band, _, sliding_mask) = pairs(keys, n);
                Window {
                    blocks,
                    index,
                    far: far.map(|f| f.reshape([1, 1, t, n])),
                    band,
                    sliding_mask: sliding_mask.reshape([1, 1, t, n]),
                    len: n,
                }
            },
        );
        let tau = (!below_floor).then(|| {
            let p = positions
                .float()
                .add_scalar(1.0)
                .div_scalar(cfg.log_floor as f64);
            p.clamp_min(1.0)
                .log()
                .mul_scalar(cfg.log_alpha)
                .add_scalar(1.0)
                .reshape([1, t, 1, 1])
                .expand([1, t, cfg.heads, 1])
        });
        Self {
            index,
            far: far.map(|f| f.reshape([1, 1, t, len])),
            band,
            full_mask: later.reshape([1, 1, t, len]),
            sliding_mask: sliding_mask.reshape([1, 1, t, len]),
            tau,
            len,
            window,
        }
    }
}

/// The attention's keys and values: what is attended, given this pass's new ones.
pub trait KvSlot<B: Backend> {
    /// Store `k` and `v` (`[1, kv_heads, t, head_dim]`) and return every attended position's,
    /// `[1, kv_heads, len, head_dim]`.
    fn store(&mut self, k: Tensor<B, 4>, v: Tensor<B, 4>) -> (Tensor<B, 4>, Tensor<B, 4>);
}

impl<B: Backend> Attention<B> {
    /// The attention of a layer: queries, gate, sink and position bias from `q_in`, keys from
    /// `k_in`, values from `v_in` (each `[1, t, hidden]`, normed).
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        cfg: &InklingConfig,
        full: bool,
        q_in: Tensor<B, 3>,
        k_in: Tensor<B, 3>,
        v_in: Tensor<B, 3>,
        kv: &mut dyn KvSlot<B>,
        conv: [&mut Tensor<B, 3>; 2],
        carry: Option<&crate::short_conv::Carry<B>>,
        at: &RelativeIndex<B>,
        ones: &Ones<B>,
    ) -> Tensor<B, 3> {
        let [_, t, _] = q_in.dims();
        let (hs, kvh, hd, dr) = (cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.d_rel);
        let [k_state, v_state] = conv;
        let dev = q_in.device();
        let s = section::<B>(&dev, "attn.qkv");
        let log_scaled = |x: Tensor<B, 4>| match (&at.tau, full) {
            (Some(tau), true) => x * tau.clone(),
            _ => x,
        };
        // Queries: `[1, heads, t, hd]`, clipped after their learned scale.
        let q = project(q_in.clone(), &self.wq_du).cast(DType::F32)
            * self
                .q_l2_clip
                .scale
                .val()
                .cast(DType::F32)
                .reshape([1, 1, hs * hd]);
        let q = l2_clip(q.reshape([1, t, hs, hd]), cfg.qk_clip);
        let q = log_scaled(q).swap_dims(1, 2);
        // Keys and values: projected, convolved, then clipped (keys) or normed (values).
        let kp = project(k_in.clone(), &self.wk_dv);
        let k = self.k_sconv.forward(cfg, kp, k_in, k_state, carry);
        let k = l2_clip(k.reshape([1, t, kvh, hd]), cfg.qk_clip).swap_dims(1, 2);
        let vp = project(v_in.clone(), &self.wv_dv);
        let v = self.v_sconv.forward(cfg, vp, v_in, v_state, carry);
        let v = unit(v.reshape([1, t, kvh, hd]), &ones.head, cfg.eps).swap_dims(1, 2);
        drop(s);
        let s = section::<B>(&dev, "attn.kv_write");
        let (k, v) = kv.store(k, v);
        drop(s);
        let s = section::<B>(&dev, "attn.bias");
        // A sliding layer whose window is fewer blocks than all reads those alone (bit for bit
        // every block's attention: the rest are masked for every query).
        let window = at.window.as_ref().filter(|_| !full);
        let (len, index, far, band) = match window {
            Some(w) => (w.len, &w.index, &w.far, &w.band),
            None => (at.len, &at.index, &at.far, &at.band),
        };
        // The position bias: each head's state times the profiles, read at each pair's distance.
        let rs = project(q_in.clone(), &self.wr_du).cast(DType::F32)
            * self
                .rel_l2_clip
                .scale
                .val()
                .cast(DType::F32)
                .reshape([1, 1, hs * dr]);
        let rs = l2_clip(rs.reshape([1, t, hs, dr]), cfg.rel_clip);
        let rs = log_scaled(rs).reshape([t * hs, dr]);
        let bias = match (band, index, far) {
            // A prompt chunk of whole query tiles: the band, its far pairs zero.
            (Some(band), ..) => {
                let rel = &self.rel_logits_proj;
                let prepared;
                let rel = if rel.band.is_some() {
                    rel
                } else {
                    prepared = {
                        let mut r = rel.clone();
                        r.prepare();
                        r
                    };
                    &prepared
                };
                band_bias(rel, rs, band, [t, hs, len])
            }
            (None, Some(index), Some(far)) => match &self.rel_logits_proj.rows {
                // One query: each key's profile gathered (its distance's row), then one product
                // per head and key, `[heads, len]` as the scores lie: the same sums of `d_rel`
                // products as the table's below, without the table's two transposes.
                Some(rows) if t == 1 => rs
                    .matmul(rows.val().select(0, index.clone()).transpose())
                    .reshape([1, hs, 1, len]),
                _ => {
                    let proj = self.rel_logits_proj.proj.val().cast(DType::F32);
                    let extent = proj.dims()[1];
                    // `[t, heads, extent]` -> rows `(query, distance)`, a column a head.
                    let table = rs
                        .matmul(proj)
                        .reshape([t, hs, extent])
                        .swap_dims(1, 2)
                        .reshape([t * extent, hs]);
                    table
                        .select(0, index.clone())
                        .reshape([1, t, len, hs])
                        .permute([0, 3, 1, 2])
                }
            }
            .mask_fill(far.clone().expand([1, hs, t, len]), 0.0),
            _ => unreachable!("a relative index has a band or a table's rows and far pairs"),
        };
        drop(s);
        let s = section::<B>(&dev, "attn.scores");
        let sink = project(q_in.clone(), &self.attn_sink_proj)
            .cast(DType::F32)
            .reshape([1, t, hs])
            .swap_dims(1, 2)
            .reshape([1, hs, t, 1]);
        let mask = match (full, window) {
            (true, _) => &at.full_mask,
            (false, Some(w)) => &w.sliding_mask,
            (false, None) => &at.sliding_mask,
        };
        // The softmax over the scores and the sink, the sink's column dropped: over at most 512
        // positions one softmax (one op a decode step on the card), past them flash-style blocks,
        // each block's part one op, combined with the sink in order (ADR 0006's amendment).
        let scale = (hd as f64).powf(-0.5);
        let o = match window {
            Some(w) => crate::attention_sinks::attention_sinks_window(
                q,
                k,
                v,
                mask.clone(),
                bias,
                sink,
                scale,
                w.blocks.clone(),
            ),
            None => crate::attention_sinks::attention_sinks_by_length(
                q,
                k,
                v,
                mask.clone(),
                bias,
                sink,
                scale,
            ),
        };
        drop(s);
        let _s = section::<B>(&dev, "attn.out");
        let o = o.swap_dims(1, 2).reshape([1, t, hs * hd]);
        let gate = sigmoid(project(q_in, &self.gate_attn).cast(DType::F32));
        project(o * gate, &self.wo_ud).cast(DType::F32)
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
    fn zeros(cfg: &InklingConfig, device: &B::Device) -> Self {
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

impl<B: Backend> Inkling<B> {
    /// One layer visit: `x` the running state (`[1, t, hidden]`) and `nx` its RMS-normalised form,
    /// `blocks` the finished block states (normalised), `messages` the previous pass's four (query,
    /// key, value, MLP) in passes after the first. Returns the layer's output.
    #[allow(clippy::too_many_arguments)]
    fn visit(
        &self,
        layer: usize,
        x: Tensor<B, 3>,
        nx: &Tensor<B, 3>,
        blocks: &[Tensor<B, 3>],
        messages: Option<&[Tensor<B, 3>; 4]>,
        kv: &mut dyn KvSlot<B>,
        convs: &mut Convs<B>,
        carry: Option<&crate::short_conv::Carry<B>>,
        at: &RelativeIndex<B>,
    ) -> Tensor<B, 3> {
        let cfg = &self.config;
        let l = &self.layers[layer];
        let full = cfg.is_full(layer);
        let ones = &self.ones();
        let eps = cfg.eps;
        let with = |more: &[&Tensor<B, 3>]| {
            let mut s = blocks.to_vec();
            s.extend(more.iter().map(|t| (*t).clone()));
            s
        };
        let gates = l.controllers.as_ref().filter(|_| messages.is_some());
        let u = |t: &Tensor<B, 3>| unit(t.clone(), &ones.hidden, eps);
        let dev = x.device();
        // The attention's inputs: the block residual's mix, the message gates and the norms.
        let s = section::<B>(&dev, "attn.in");
        let (q_in, k_in, v_in) = if full {
            let (q, k, v) = match &l.attn_queries {
                None => (x.clone(), x.clone(), x.clone()),
                Some(queries) => {
                    let mut out = attention_residual(queries.val(), &with(&[nx])).into_iter();
                    let q = out.next().unwrap();
                    let k = out.next().unwrap();
                    (q, k, out.next().unwrap())
                }
            };
            let (q, k, v) = match (gates, messages) {
                (Some(g), Some(m)) => {
                    // Without queries the three inputs are `x`: one norm for the three gates.
                    let uq = u(&q);
                    let (uk, uv) = match &l.attn_queries {
                        None => (uq.clone(), uq.clone()),
                        Some(_) => (u(&k), u(&v)),
                    };
                    (
                        g.attn.forward(q, uq, m[0].clone(), ones, eps),
                        g.k.forward(k, uk, m[1].clone(), ones, eps),
                        g.v.forward(v, uv, m[2].clone(), ones, eps),
                    )
                }
                _ => (q, k, v),
            };
            (
                l.q_input_norm.as_ref().unwrap().forward(q),
                l.k_input_norm.as_ref().unwrap().forward(k),
                l.v_input_norm.as_ref().unwrap().forward(v),
            )
        } else {
            let h = match &l.attn_query {
                None => x.clone(),
                Some(query) => {
                    attention_residual(query.val().unsqueeze::<2>(), &with(&[nx])).remove(0)
                }
            };
            let norm = l.attn_norm.as_ref().unwrap();
            match (gates, messages) {
                (Some(g), Some(m)) => {
                    let uh = u(&h);
                    (
                        norm.forward(g.attn.forward(
                            h.clone(),
                            uh.clone(),
                            m[0].clone(),
                            ones,
                            eps,
                        )),
                        norm.forward(g.k.forward(h.clone(), uh.clone(), m[1].clone(), ones, eps)),
                        norm.forward(g.v.forward(h, uh, m[2].clone(), ones, eps)),
                    )
                }
                _ => {
                    let h = norm.forward(h);
                    (h.clone(), h.clone(), h)
                }
            }
        };
        drop(s);
        let a = l.attn.forward(
            cfg,
            full,
            q_in,
            k_in,
            v_in,
            kv,
            [&mut convs.k, &mut convs.v],
            carry,
            at,
            ones,
        );
        let s = section::<B>(&dev, "attn.conv");
        let a = l.attn_sconv.forward(a, &mut convs.attn, carry);
        drop(s);
        // The MoE's input: the residual, the block residual's mix, the message gate and the norm.
        let s = section::<B>(&dev, "mlp.in");
        let boundary = layer % cfg.block == 0;
        let residual = if boundary { a } else { x.cast(DType::F32) + a };
        let nr = unit(residual.clone(), &ones.hidden, eps);
        let states = if boundary {
            with(&[nx, &nr])
        } else {
            with(&[&nr])
        };
        let m_in = attention_residual(l.mlp_query.val().unsqueeze::<2>(), &states).remove(0);
        let m_in = match (gates, messages) {
            (Some(g), Some(m)) => {
                let um = u(&m_in);
                g.mlp.forward(m_in, um, m[3].clone(), ones, eps)
            }
            _ => m_in,
        };
        let m_in = l.mlp_norm.forward(m_in);
        let [_, t, h] = m_in.dims();
        let flat = m_in.reshape([t, h]);
        drop(s);
        let s = section::<B>(&dev, "router");
        let routing = route(cfg, &l.mlp, flat.clone());
        drop(s);
        let s = section::<B>(&dev, "experts");
        let bank = self.bank.as_deref().map(|b| (b, layer));
        let y = moe_experts(cfg, &l.mlp, bank, flat, &routing).reshape([1, t, h]);
        drop(s);
        let _s = section::<B>(&dev, "mlp.out");
        let y = l.mlp_sconv.forward(y, &mut convs.mlp, carry);
        residual + y
    }

    /// Every visit of `x` (embedded, `[1, t, hidden]`), each with its slot's keys, values and
    /// convolution states, then the final mix and norm: `[1, t, hidden]`. Block states are kept
    /// RMS-normalised, each normalised once where it is made: every read of one normalises it.
    fn decode(
        &self,
        x: Tensor<B, 3>,
        kv: &mut [Box<dyn KvSlot<B> + '_>],
        convs: &mut [Convs<B>],
        carry: Option<&crate::short_conv::Carry<B>>,
        at: &RelativeIndex<B>,
    ) -> Tensor<B, 3> {
        self.decode_tapped(x, kv, convs, carry, at, &[], &mut Vec::new())
    }

    /// [`Self::decode`], pushing onto `taps_out` the residual stream entering each visit whose index
    /// (in [`InklingConfig::visits`] order) is in `taps`, `[1, t, hidden]`, in visit order: the
    /// target features a draft reads (SGLang's `state.partial` at `layers_to_capture`).
    #[allow(clippy::too_many_arguments)]
    fn decode_tapped(
        &self,
        x: Tensor<B, 3>,
        kv: &mut [Box<dyn KvSlot<B> + '_>],
        convs: &mut [Convs<B>],
        carry: Option<&crate::short_conv::Carry<B>>,
        at: &RelativeIndex<B>,
        taps: &[usize],
        taps_out: &mut Vec<Tensor<B, 3>>,
    ) -> Tensor<B, 3> {
        let cfg = &self.config;
        let ones = &self.ones();
        let eps = cfg.eps;
        let norm = |t: &Tensor<B, 3>| unit(t.clone(), &ones.hidden, eps);
        let mut h = x;
        let mut blocks: Vec<Tensor<B, 3>> = Vec::new();
        let mut pre: Option<(Tensor<B, 3>, Vec<Tensor<B, 3>>)> = None;
        let mut messages_from: Option<Vec<Tensor<B, 3>>> = None;
        let pre_blocks = cfg.loop_start / cfg.block;
        for (index, visit) in cfg.visits().into_iter().enumerate() {
            let Visit { layer, pass, slot } = visit;
            if layer == cfg.loop_start && cfg.is_loop(layer) {
                if pass == 0 {
                    pre = Some((h.clone(), blocks.clone()));
                } else {
                    // The previous pass's block states past its first (`transformers` skips the one
                    // the pass appended at its first layer) and its output; restart from the
                    // prelude's state.
                    let mut from = blocks[pre_blocks + 1..].to_vec();
                    from.push(norm(&h));
                    messages_from = Some(from);
                    let (ph, pb) = pre.clone().expect("the prelude's state");
                    h = ph;
                    blocks = pb;
                }
            }
            let messages = match (&messages_from, pass > 0) {
                (Some(from), true) => {
                    let i = layer - cfg.loop_start;
                    let rows = |q: &Option<Param<Tensor<B, 2>>>, r: usize| {
                        q.as_ref()
                            .expect("message queries")
                            .val()
                            .narrow(0, 2 * i + r, 1)
                    };
                    let queries = Tensor::cat(
                        vec![
                            rows(&self.message_queries, 0),
                            rows(&self.message_kv_queries, 0),
                            rows(&self.message_kv_queries, 1),
                            rows(&self.message_queries, 1),
                        ],
                        0,
                    );
                    let _s = section::<B>(&h.device(), "messages");
                    let m = attention_residual(queries, from);
                    Some([m[0].clone(), m[1].clone(), m[2].clone(), m[3].clone()])
                }
                _ => None,
            };
            if taps.contains(&index) {
                taps_out.push(h.clone());
            }
            let nh = {
                let _s = section::<B>(&h.device(), "norm");
                norm(&h)
            };
            let out = self.visit(
                layer,
                h,
                &nh,
                &blocks,
                messages.as_ref(),
                kv[slot].as_mut(),
                &mut convs[slot],
                carry,
                at,
            );
            if layer % cfg.block == 0 {
                blocks.push(nh);
            }
            h = out;
        }
        let _s = section::<B>(&h.device(), "final");
        let mut states = blocks;
        states.push(norm(&h));
        let mixed = attention_residual(self.output_query.val().unsqueeze::<2>(), &states).remove(0);
        self.norm.forward(mixed)
    }

    /// The logits `[1, unpadded_vocab]` of a normed row `[1, hidden]`, soft-capped.
    fn head(&self, last: Tensor<B, 2>) -> Tensor<B, 2> {
        softcap(self.unembed_rows(last), self.config.logit_softcap)
    }

    /// The output projection of rows `[n, hidden]`, `[n, unpadded_vocab]` F32, not soft-capped: the
    /// head a draft shares (`tt_models::inkling_dspark`).
    pub fn unembed_rows(&self, last: Tensor<B, 2>) -> Tensor<B, 2> {
        let cfg = &self.config;
        let product = |last: Tensor<B, 2>, weight: Tensor<B, 2>| {
            if weight.dtype() == DType::BF16 {
                // The BF16 table read where it lies, an F32 result (`burn_tt::matmul_wide`).
                let last = last.cast(DType::F32);
                burn_tt::matmul_wide(&last, &weight)
                    .unwrap_or_else(|| last.matmul(weight.cast(DType::F32)))
            } else {
                last.matmul(weight).cast(DType::F32)
            }
        };
        let logits = if self.unembed_parts.is_empty() {
            product(last, self.unembed.weight.val())
        } else {
            Tensor::cat(
                self.unembed_parts
                    .iter()
                    .map(|w| product(last.clone(), w.val()))
                    .collect(),
                1,
            )
        };
        if logits.dims()[1] > cfg.unpadded_vocab {
            logits.narrow(1, 0, cfg.unpadded_vocab)
        } else {
            logits
        }
    }

    /// The normed embedding rows of `tokens` (`[1, t]`), F32.
    pub fn embed(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        if self.embed_parts.is_empty() {
            return self
                .embed_norm
                .forward(self.embed.forward(tokens).cast(DType::F32));
        }
        // Each piece's rows of the tokens it holds, the others' masked to zero, summed.
        let [n, t] = tokens.dims();
        let ids = tokens.reshape([t]);
        let mut rows: Option<Tensor<B, 2>> = None;
        let mut first = 0i64;
        for part in &self.embed_parts {
            let w = part.val();
            let len = w.dims()[0] as i64;
            let local = ids.clone().sub_scalar(first);
            let inside = local
                .clone()
                .greater_equal_elem(0)
                .bool_and(local.clone().lower_elem(len));
            let got = w
                .select(0, local.clamp(0, len - 1))
                .cast(DType::F32)
                .mask_fill(
                    inside
                        .bool_not()
                        .reshape([t, 1])
                        .expand([t, self.config.hidden]),
                    0.0,
                );
            rows = Some(match rows {
                None => got,
                Some(r) => r + got,
            });
            first += len;
        }
        let x = rows.expect("a piece").reshape([n, t, self.config.hidden]);
        self.embed_norm.forward(x)
    }
}

// ---------------------------------------------------------------------------------------------
// Construction and loading.

/// Widens every float parameter to F32 that is not F32 already, but for the tables when
/// `keep_tables` (the BF16 embedding table and head of [`Inkling::pretrained_for_inference`]).
struct ToF32 {
    keep_tables: bool,
    path: Vec<String>,
}

impl<B: Backend> ModuleMapper<B> for ToF32 {
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let table = matches!(
            self.path.first().map(String::as_str),
            Some("embed" | "unembed")
        );
        if self.keep_tables && table {
            return param;
        }
        param.map(|t| {
            if t.dtype() == DType::F32 {
                t
            } else {
                t.cast(DType::F32)
            }
        })
    }
}

impl<B: Backend> Inkling<B> {
    /// The architecture `config` describes, with random weights and random dense experts (a model to
    /// test the code on, not to run).
    pub fn new(config: &InklingConfig, device: &B::Device) -> Self {
        let mut model = Self::skeleton(config, device);
        let (h, e, ff) = (config.hidden, config.experts, config.expert_ff);
        // With the halves' layout ([`InklingConfig::expert_halves`]) the same random experts, then
        // the zero blocks put in on the host.
        let laid = |t: Tensor<B, 2>, dim: usize| -> Param<Tensor<B, 2>> {
            if !config.expert_halves {
                return Param::from_tensor(t);
            }
            let [rows, cols] = t.dims();
            let v = t.into_data().convert::<f32>().to_vec::<f32>().unwrap();
            let v = config.expert_layout(v, rows, cols, dim);
            let (r, c) = match dim {
                0 => (rows + 2 * ff, cols),
                _ => (rows, cols + 2 * ff),
            };
            Param::from_tensor(Tensor::from_data(TensorData::new(v, [r, c]), device))
        };
        for l in &mut model.layers {
            let n = config.expert_chunk();
            l.mlp.dense = (0..e / n)
                .map(|_| DenseChunk {
                    gate: laid(param([h, n * ff], device).val(), 1),
                    up: laid(param([h, n * ff], device).val(), 1),
                    down: laid(
                        Tensor::random([n * ff, h], Distribution::Normal(0.0, 0.05), device),
                        0,
                    ),
                })
                .collect();
        }
        model.prepared()
    }

    /// The architecture without its experts (a pretrained model's bank holds them).
    fn skeleton(config: &InklingConfig, device: &B::Device) -> Self {
        config.check();
        let looped = config.loop_len() > 0;
        Self {
            embed: EmbeddingConfig::new(config.vocab, config.hidden).init(device),
            embed_norm: Norm::new(config.hidden, config.eps, device),
            layers: (0..config.layers)
                .map(|i| Layer::new(config, i, device))
                .collect(),
            norm: Norm::new(config.hidden, config.eps, device),
            unembed: linear(config.hidden, config.vocab, device),
            output_query: param([config.hidden], device),
            message_queries: looped.then(|| param([2 * config.loop_len(), config.hidden], device)),
            message_kv_queries: looped
                .then(|| param([2 * config.loop_len(), config.hidden], device)),
            config: *config,
            bank: None,
            embed_parts: Vec::new(),
            unembed_parts: Vec::new(),
            ones_hidden: Param::from_tensor(Tensor::ones([config.hidden], device)),
            ones_head: Param::from_tensor(Tensor::ones([config.head_dim], device)),
            numerics: None,
            files: String::new(),
        }
    }

    fn ones(&self) -> Ones<B> {
        Ones {
            hidden: self.ones_hidden.val(),
            head: self.ones_head.val(),
        }
    }

    /// The same model with what each step would otherwise make again made once: every
    /// convolution's taps as rows. A model is made prepared ([`Self::new`], [`Self::pretrained`]).
    pub fn prepared(mut self) -> Self {
        for l in &mut self.layers {
            l.attn_sconv.prepare();
            l.mlp_sconv.prepare();
            l.attn.k_sconv.prepare(self.config.kv_heads);
            l.attn.v_sconv.prepare(self.config.kv_heads);
            l.attn.rel_logits_proj.prepare();
        }
        self
    }

    /// Deal every layer's experts by expert over a tensor-parallel device's two cards
    /// (`docs/guide/multi-card.md`, `burn_tt::tp::place_experts`): each card
    /// holds half the experts (its `gate`, `up` and `down` blocks and a zero block), and its
    /// routed products read only those; everything else stays replicated. Needs the halves'
    /// layout ([`InklingConfig::expert_halves`]); on one card it does nothing.
    pub fn place_experts(self) -> Result<Self, burn_tt::TtError> {
        if !self.config.expert_halves {
            return Err(burn_tt::TtError::unsupported(
                "Inkling's experts dealt by expert need the halves' layout \
                 (`InklingConfig::expert_halves`)",
            ));
        }
        let e = self.config.experts;
        for layer in &self.layers {
            for chunk in &layer.mlp.dense {
                burn_tt::tp::place_experts(&chunk.gate.val(), 1, e)?;
                burn_tt::tp::place_experts(&chunk.up.val(), 1, e)?;
                burn_tt::tp::place_experts(&chunk.down.val(), 0, e)?;
            }
        }
        Ok(self)
    }

    /// [`Inkling::place_experts`] where the experts are in two halves; else the model as it is.
    pub fn place_experts_if_halves(self) -> Result<Self, burn_tt::TtError> {
        match self.config.expert_halves {
            true => self.place_experts(),
            false => Ok(self),
        }
    }

    pub fn config(&self) -> &InklingConfig {
        &self.config
    }

    pub fn device(&self) -> B::Device {
        self.ones_hidden.val().device()
    }

    /// The pretrained checkpoint (`cargo xtask fetch-weights --model inkling-2-mini`) with the shape
    /// `config` gives (the whole model, or a [`InklingConfig::prelude`]), in F32, its experts in an
    /// [`ExpertBank`]. Every tensor of the file is consumed but the vision tower's and the experts'
    /// (the bank reads those), and those of layers a prelude drops.
    pub fn pretrained(
        config: &InklingConfig,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let path = weights_files(INKLING_FILES.0, &[INKLING_FILES.1]);
        let bank = ExpertBank::open(&path[0], config)?;
        Self::load(config, device, path, bank, false)
    }

    fn load(
        config: &InklingConfig,
        device: &B::Device,
        path: Vec<std::path::PathBuf>,
        bank: ExpertBank,
        bf16_tables: bool,
    ) -> Result<(Self, Loaded), LoadError> {
        Self::load_in(config, device, path, bank, bf16_tables, 1)
    }

    /// [`Self::load`] with the tables in `parts` pieces of the vocabulary (1: whole).
    fn load_in(
        config: &InklingConfig,
        device: &B::Device,
        path: Vec<std::path::PathBuf>,
        bank: ExpertBank,
        bf16_tables: bool,
        parts: usize,
    ) -> Result<(Self, Loaded), LoadError> {
        let model = Self::skeleton(config, device);
        let (model, loaded, stashed) =
            load_checkpoint(model, &path[0], config, bf16_tables, parts > 1)?;
        let mut model = model
            .map(&mut ToF32 {
                keep_tables: bf16_tables,
                path: Vec::new(),
            })
            .prepared();
        model.files = burn_tt::snapshot::files(&path).unwrap_or_default();
        // The pieces, each `width` rows of the vocabulary (whole tiles), the last the rest.
        let width = config.vocab.div_ceil(parts).div_ceil(32) * 32;
        for (name, bits, shape) in stashed {
            let bf16 = |v: Vec<u32>, shape: [usize; 2]| {
                let v: Vec<burn::tensor::bf16> = v
                    .into_iter()
                    .map(|b| burn::tensor::bf16::from_bits(b as u16))
                    .collect();
                // BF16 named: `from_data` with a bare device converts to the default float dtype.
                Param::from_tensor(Tensor::<B, 2>::from_data(
                    TensorData::new(v, shape),
                    (device, DType::BF16),
                ))
            };
            let (r, c) = (shape[0], shape[1]);
            if name.ends_with(".unembed.weight") {
                // `[hidden, vocab]`: pieces of columns.
                model.unembed_parts = (0..c)
                    .step_by(width)
                    .map(|j0| {
                        let w = width.min(c - j0);
                        let mut v = Vec::with_capacity(r * w);
                        for i in 0..r {
                            v.extend_from_slice(&bits[i * c + j0..i * c + j0 + w]);
                        }
                        bf16(v, [r, w])
                    })
                    .collect();
            } else {
                // `[vocab, hidden]`: pieces of rows.
                model.embed_parts = (0..r)
                    .step_by(width)
                    .map(|i0| {
                        let n = width.min(r - i0);
                        bf16(bits[i0 * c..(i0 + n) * c].to_vec(), [n, c])
                    })
                    .collect();
            }
        }
        model.bank = Some(Arc::new(bank));
        if bf16_tables {
            model.tables_are_bf16()?;
        }
        Ok((model, loaded))
    }

    /// Refuses, by name, a table that reached the device as anything but the BF16 asked for: a
    /// widened table costs its bytes twice in GDDR on every card and in every head read.
    fn tables_are_bf16(&self) -> Result<(), LoadError> {
        // Only the tables in use: a whole table beside its pieces is a skeleton parameter never
        // made, and its `val` would make it.
        let mut tables = Vec::new();
        if self.embed_parts.is_empty() {
            tables.push(("embed", self.embed.weight.val().dtype()));
        }
        if self.unembed_parts.is_empty() {
            tables.push(("unembed", self.unembed.weight.val().dtype()));
        }
        tables.extend(
            self.embed_parts
                .iter()
                .map(|p| ("an embed piece", p.val().dtype())),
        );
        tables.extend(
            self.unembed_parts
                .iter()
                .map(|p| ("an unembed piece", p.val().dtype())),
        );
        let wrong: Vec<String> = tables
            .into_iter()
            .filter(|&(_, d)| d != DType::BF16)
            .map(|(name, d)| format!("{name} is {d:?} on the device, not the BF16 table asked for"))
            .collect();
        if wrong.is_empty() {
            Ok(())
        } else {
            Err(LoadError::Mismatch(wrong))
        }
    }

    /// The same model on another backend's `device`: every parameter's values copied (in the
    /// module's visiting order), the bank shared. For a gate that runs one random model on two
    /// backends.
    /// Layer `layer`'s MoE: its router and experts, for [`route`] and [`moe_experts`].
    pub fn moe(&self, layer: usize) -> &Moe<B> {
        &self.layers[layer].mlp
    }

    pub fn copied_to<B2: Backend>(&self, device: &B2::Device) -> Inkling<B2> {
        use burn::module::ModuleVisitor;
        struct Collect(Vec<TensorData>);
        impl<B: Backend> ModuleVisitor<B> for Collect {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
                self.0.push(param.val().into_data());
            }
        }
        struct Fill(std::vec::IntoIter<TensorData>);
        impl<B: Backend> ModuleMapper<B> for Fill {
            fn map_float<const D: usize>(
                &mut self,
                param: Param<Tensor<B, D>>,
            ) -> Param<Tensor<B, D>> {
                let data = self.0.next().expect("as many parameters");
                param.map(|t| {
                    assert_eq!(t.dims().to_vec(), data.shape.to_vec(), "the same shapes");
                    Tensor::from_data(data, &t.device())
                })
            }
        }
        let mut collect = Collect(Vec::new());
        Module::visit(self, &mut collect);
        let dense = self.layers.iter().any(|l| !l.mlp.dense.is_empty());
        let target = if dense {
            Inkling::<B2>::new(&self.config, device)
        } else {
            Inkling::<B2>::skeleton(&self.config, device)
        };
        let mut fill = Fill(collect.0.into_iter());
        let mut out = target.map(&mut fill);
        assert!(fill.0.next().is_none(), "as many parameters");
        out.bank = self.bank.clone();
        out
    }

    /// The experts' bank, where the module does not hold them dense.
    pub fn bank(&self) -> Option<&Arc<ExpertBank>> {
        self.bank.as_ref()
    }

    /// The same model reading its experts from `bank` (a [`ExpertBank::rounded`] one, say).
    pub fn with_bank(mut self, bank: Arc<ExpertBank>) -> Self {
        self.bank = Some(bank);
        self
    }
}

impl<B: Backend> Inkling<B> {
    /// The host reference of [`Inkling::for_inference`]: the same values in F32, every matrix the
    /// card would store in a block format rounded as the card holds it (`quant::Emulated`), and
    /// the bank's experts rounded to `experts` ([`ExpertBank::rounded`]). What the card's model
    /// is checked against (the KV cache's BF16 rounding is the card's alone).
    pub fn emulating(self, numerics: burn_tt::Numerics, experts: Format) -> Self {
        let mut model =
            crate::quant::apply(self, &plan(numerics, experts), &crate::quant::Emulated);
        if experts != Format::F32 {
            let bank = model.bank.as_ref().expect("a bank");
            model.bank = Some(Arc::new(bank.rounded(experts)));
        }
        model
    }
}

impl<B: burn_tt::storage::StorageBackend> Inkling<B> {
    /// The model as inference runs it on the card under the numeric contract `numerics` (ADR 0006),
    /// its experts dense matrices ([`Self::with_dense_experts`]):
    ///
    /// - **Reference**: the experts F32 (an NVFP4 value is not a BF16 one), the checkpoint's BF16
    ///   matrices stored BF16 (exact), the embedding table BF16.
    /// - **Performance**: the experts in `experts` (BFP8, or BFP4 the option), the attention's
    ///   and the message gates' matrices BFP8, the embedding table BF16, the head as loaded, the KV
    ///   cache BF16 ([`FixedShapeDecoder::new_cache`]).
    ///
    /// Under both the router, the sinks, the dynamic taps' projections, the queries and every
    /// scale stay F32: small, and the routing is the reference's own F32 ([`route`]).
    pub fn for_inference(self, numerics: burn_tt::Numerics, experts: Format) -> Self {
        let model = self.with_dense_experts(experts);
        model.storing(numerics, experts)
    }

    /// The pretrained checkpoint on `device` as [`Self::for_inference`] makes it, the experts stored
    /// before anything else is on the card: each layer's F32 matrix (1.36 GB) goes up to be stored
    /// and the next one fits the hole it leaves. Loading the other weights first (their random
    /// initialisation then the checkpoint's values, then their formats) leaves holes of every size,
    /// and a later layer's F32 matrix found no run long enough in a channel (2026-11-25, card 1:
    /// 668 MB free in the channel, its longest run 125 MB).
    pub fn pretrained_for_inference(
        config: &InklingConfig,
        numerics: burn_tt::Numerics,
        experts: Format,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let _load = burn_tt::startup::span(burn_tt::startup::Stage::Load);
        let path = weights_files(INKLING_FILES.0, &[INKLING_FILES.1]);
        let bank = Arc::new(ExpertBank::open(&path[0], config)?);
        let dense: Vec<Vec<DenseChunk<B>>> = (0..config.layers)
            .map(|i| dense_layer::<B>(&bank, i, config, experts, device))
            .collect();
        let bank_for_load = ExpertBank::open(&path[0], config)?;
        let (mut model, loaded) = Self::load(config, device, path, bank_for_load, true)?;
        for (l, chunks) in model.layers.iter_mut().zip(dense) {
            l.mlp.dense = chunks;
        }
        model.bank = None;
        Ok((model.storing(numerics, experts), loaded))
    }

    /// [`Self::pretrained_for_inference`] with the embedding table and the head in `parts` pieces:
    /// what fits BFP8 experts on one card (run eagerly: its traces do not fit beside them). Stored
    /// first, the experts leave ~611 MB a channel in runs shorter than a whole table's 232 MB.
    pub fn pretrained_for_inference_in_parts(
        config: &InklingConfig,
        numerics: burn_tt::Numerics,
        experts: Format,
        device: &B::Device,
        parts: usize,
    ) -> Result<(Self, Loaded), LoadError> {
        let _load = burn_tt::startup::span(burn_tt::startup::Stage::Load);
        let path = weights_files(INKLING_FILES.0, &[INKLING_FILES.1]);
        let bank = Arc::new(ExpertBank::open(&path[0], config)?);
        let dense: Vec<Vec<DenseChunk<B>>> = (0..config.layers)
            .map(|i| dense_layer::<B>(&bank, i, config, experts, device))
            .collect();
        let bank_for_load = ExpertBank::open(&path[0], config)?;
        let (mut model, loaded) = Self::load_in(config, device, path, bank_for_load, true, parts)?;
        for (l, chunks) in model.layers.iter_mut().zip(dense) {
            l.mlp.dense = chunks;
        }
        model.bank = None;
        Ok((model.storing(numerics, experts), loaded))
    }

    /// A model whose experts are dense already ([`Self::new`]'s random ones) as
    /// [`Self::for_inference`] makes it: the experts stored in `experts`, the rest in `numerics`'
    /// formats. For probes of the card's model at other shapes.
    pub fn with_formats(mut self, numerics: burn_tt::Numerics, experts: Format) -> Self {
        use burn_tt::storage::TensorStorageExt;
        if experts != Format::F32 {
            for l in &mut self.layers {
                for c in &mut l.mlp.dense {
                    for p in [&mut c.gate, &mut c.up, &mut c.down] {
                        *p = p.clone().map(|t| t.with_storage(experts.storage()));
                    }
                }
            }
        }
        self.storing(numerics, experts)
    }

    /// The non-expert matrices put into `numerics`' formats (the experts are already dense).
    fn storing(self, numerics: burn_tt::Numerics, experts: Format) -> Self {
        // Tables in pieces: the whole ones are never made, so the plan must not touch them.
        let plan = if self.embed_parts.is_empty() {
            plan(numerics, experts)
        } else {
            let p = crate::quant::Plan::new().rule("embed.weight", Format::F32);
            plan_onto(p, numerics, experts)
        };
        let mut model = crate::quant::apply(self, &plan, &crate::quant::Native);
        model.numerics = Some(numerics);
        model
    }

    /// Every layer's experts made dense matrices on the module from the bank, stored in `format`
    /// (F32, or a block floating-point format the card's products read where it lies): what the
    /// card computes the MoE with. A layer's three F32 matrices pass through the host one at a time.
    pub fn with_dense_experts(mut self, format: Format) -> Self {
        let bank = self.bank.clone().expect("a bank to read the experts from");
        let device = self.device();
        let config = self.config;
        for (i, l) in self.layers.iter_mut().enumerate() {
            l.mlp.dense = dense_layer::<B>(&bank, i, &config, format, &device);
        }
        self.bank = None;
        self
    }
}

/// The checkpoint's name of a parameter at `path` (the module's), and whether the file holds it
/// transposed (a PyTorch `Linear`'s `[out, in]`).
fn checkpoint_name(path: &[String], containers: &[String]) -> (String, bool) {
    let joined = path.join(".");
    let linear = containers.last().is_some_and(|c| c.ends_with("Linear"));
    let field = |i: usize| path.get(i).map(String::as_str);
    let name = match (field(0), field(2)) {
        (Some("layers"), Some("attn_query" | "attn_queries")) => {
            let layer: usize = path[1].parse().expect("a layer index");
            format!("attn_res.attn_queries.{}", layer - 1)
        }
        (Some("layers"), Some("mlp_query")) => format!("attn_res.mlp_queries.{}", path[1]),
        (Some("layers"), Some("mlp")) if field(3) == Some("gate_bias") => {
            format!("layers.{}.mlp.gate.bias", path[1])
        }
        (Some("layers"), Some("controllers")) => {
            // `controllers.attn.down.weight` is the file's `controllers.attn.down_weight`.
            format!(
                "layers.{}.controllers.{}.{}_weight",
                path[1], path[3], path[4]
            )
        }
        (Some("layers"), Some("attn"))
            if field(4) == Some("weight_proj") && field(5) == Some("weight") =>
        {
            format!("layers.{}.attn.{}.weight_proj", path[1], path[3])
        }
        (Some("output_query"), _) => "attn_res.output_query".into(),
        (Some("message_queries"), _) => "middle_cycle_cross_pass_queries".into(),
        (Some("message_kv_queries"), _) => "middle_cycle_cross_pass_kv_queries".into(),
        _ => joined,
    };
    (format!("model.llm.{name}"), linear)
}

/// Fills a module's float parameters from the mapped checkpoint by [`checkpoint_name`], each in the
/// file's values (BF16 or F32, read as F32), refusing a missing tensor or a shape mismatch.
struct FromCheckpoint<'a> {
    tensors: &'a safetensors::SafeTensors<'a>,
    /// The embedding table and the head kept in the file's BF16 (logical BF16 tensors).
    bf16_tables: bool,
    /// The tables' values set aside (BF16 bits, the head transposed) rather than made whole on the
    /// device: [`Inkling::pretrained_for_inference_in_parts`] makes them pieces.
    stash_tables: bool,
    stashed: Vec<(String, Vec<u32>, Vec<usize>)>,
    path: Vec<String>,
    containers: Vec<String>,
    consumed: Vec<String>,
    problems: Vec<String>,
}

impl<B: Backend> ModuleMapper<B> for FromCheckpoint<'_> {
    fn enter_module(&mut self, name: &str, container: &str) {
        self.path.push(name.to_string());
        self.containers.push(container.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
        self.containers.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        if self.path.first().is_some_and(|f| f.starts_with("ones_")) {
            return param; // the unit norms' constants, not the checkpoint's
        }
        // The container a field is entered with is the struct that holds it: a `Linear`'s
        // `weight` is entered with `Struct:Linear`.
        let (name, transposed) = checkpoint_name(&self.path, &self.containers);
        let view = match self.tensors.tensor(&name) {
            Ok(v) => v,
            Err(_) => {
                self.problems.push(format!(
                    "'{}' ({name}) is not in the file",
                    self.path.join(".")
                ));
                return param;
            }
        };
        // The shape without initialising the parameter: a lazy one is never made on the device,
        // so nothing but the checkpoint's values takes room there.
        let want = param.lazy_shape().to_vec();
        let device = param.lazy_device();
        let table = matches!(
            name.as_str(),
            "model.llm.embed.weight" | "model.llm.unembed.weight"
        );
        let bf16 = view.dtype() == safetensors::Dtype::BF16;
        let mut shape = view.shape().to_vec();
        let transpose = |bits: Vec<u32>, shape: &mut Vec<usize>| -> Vec<u32> {
            if !(transposed && shape.len() == 2) {
                return bits;
            }
            let (r, c) = (shape[0], shape[1]);
            let mut t = vec![0u32; r * c];
            for i in 0..r {
                for j in 0..c {
                    t[j * r + i] = bits[i * c + j];
                }
            }
            *shape = vec![c, r];
            t
        };
        let bits: Vec<u32> = match view.dtype() {
            safetensors::Dtype::BF16 => view
                .data()
                .chunks(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]) as u32)
                .collect(),
            safetensors::Dtype::F32 => view
                .data()
                .chunks(4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            other => {
                self.problems.push(format!("'{name}' is {other:?}"));
                return param;
            }
        };
        let bits = transpose(bits, &mut shape);
        if shape != want {
            self.problems
                .push(format!("'{name}' is {shape:?}, the module's {want:?}"));
            return param;
        }
        if table && self.stash_tables {
            assert!(bf16, "the checkpoint's tables are BF16");
            self.stashed.push((name.clone(), bits, want));
            self.consumed.push(name);
            return param; // never made on the device
        }
        let data = if bf16 && table && self.bf16_tables {
            let v: Vec<burn::tensor::bf16> = bits
                .iter()
                .map(|&b| burn::tensor::bf16::from_bits(b as u16))
                .collect();
            TensorData::new(v, want)
        } else if bf16 {
            let v: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b << 16)).collect();
            TensorData::new(v, want)
        } else {
            let v: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
            TensorData::new(v, want)
        };
        self.consumed.push(name);
        // The data's own dtype (a kept table BF16): `from_data` with a bare device would convert
        // to the default float dtype, holding (and reading) the table at twice its bytes.
        let dtype = data.dtype;
        Param::from_tensor(Tensor::from_data(data, (&device, dtype)))
    }
}

/// `model` with every float parameter read from the checkpoint at `path` (F32 values), strictly: a
/// parameter the file lacks, a shape that differs, or a tensor of the file nothing reads is an
/// error, but for the experts (an [`ExpertBank`] reads them), the vision tower and the layers a
/// prelude drops.
#[allow(clippy::type_complexity)]
fn load_checkpoint<B: Backend>(
    model: Inkling<B>,
    path: &Path,
    cfg: &InklingConfig,
    bf16_tables: bool,
    stash_tables: bool,
) -> Result<(Inkling<B>, Loaded, Vec<(String, Vec<u32>, Vec<usize>)>), LoadError> {
    let f = std::fs::File::open(path).map_err(|e| LoadError::Store(e.to_string()))?;
    // SAFETY: the pinned checkpoint is read-only and verified; nothing writes it while mapped.
    let file = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| LoadError::Store(e.to_string()))?;
    let tensors = safetensors::SafeTensors::deserialize(&file)
        .map_err(|e| LoadError::Store(e.to_string()))?;
    let mut mapper = FromCheckpoint {
        tensors: &tensors,
        bf16_tables,
        stash_tables,
        stashed: Vec::new(),
        path: Vec::new(),
        containers: Vec::new(),
        consumed: Vec::new(),
        problems: Vec::new(),
    };
    let model = model.map(&mut mapper);
    let consumed: std::collections::HashSet<&str> =
        mapper.consumed.iter().map(String::as_str).collect();
    let mut problems = mapper.problems.clone();
    let layer_of = |name: &str, prefix: &str| {
        name.strip_prefix(prefix)
            .and_then(|rest| rest.split('.').next())
            .and_then(|i| i.parse::<usize>().ok())
    };
    let looped = cfg.loop_len() > 0;
    let dropped = |name: &str| {
        layer_of(name, "model.llm.layers.").is_some_and(|i| i >= cfg.layers)
            || layer_of(name, "model.llm.attn_res.attn_queries.")
                .is_some_and(|i| i + 1 >= cfg.layers)
            || layer_of(name, "model.llm.attn_res.mlp_queries.").is_some_and(|i| i >= cfg.layers)
            || (!looped && name.starts_with("model.llm.middle_cycle_cross_pass_"))
    };
    let mut ignored = Vec::new();
    for name in tensors.names() {
        if consumed.contains(name) {
            continue;
        }
        if name.starts_with("model.visual.") || name.contains(".mlp.experts.") || dropped(name) {
            ignored.push(name.to_string());
        } else {
            problems.push(format!(
                "'{name}' is in the file and the model has no such parameter"
            ));
        }
    }
    if problems.is_empty() {
        let stashed = std::mem::take(&mut mapper.stashed);
        Ok((
            model,
            Loaded {
                applied: consumed.len(),
                ignored,
            },
            stashed,
        ))
    } else {
        Err(LoadError::Mismatch(problems))
    }
}

/// The formats `numerics` stores the non-expert matrices in ([`Inkling::for_inference`]), its
/// experts in `experts`.
fn plan(numerics: burn_tt::Numerics, experts: Format) -> crate::quant::Plan {
    plan_onto(crate::quant::Plan::new(), numerics, experts)
}

/// [`plan`]'s rules after `first`'s.
fn plan_onto(
    first: crate::quant::Plan,
    numerics: burn_tt::Numerics,
    experts: Format,
) -> crate::quant::Plan {
    let stored = match numerics {
        burn_tt::Numerics::Reference => {
            assert_eq!(
                experts,
                Format::F32,
                "the reference contract's experts are F32"
            );
            Format::Bf16Stored
        }
        burn_tt::Numerics::Performance => {
            assert!(
                matches!(experts, Format::Bfp8 | Format::Bfp4 | Format::Bfp2),
                "a block format for the experts"
            );
            Format::Bfp8
        }
    };
    // The head stays as loaded: the checkpoint's BF16 values as a BF16 table
    // (`pretrained_for_inference`, read with an F32 result) or F32.
    let mut plan = first.rule("unembed", Format::F32);
    for m in [
        ".wq_du",
        ".wk_dv",
        ".wv_dv",
        ".wo_ud",
        ".gate_attn",
        ".wr_du",
        "controllers",
    ] {
        plan = plan.rule(m, stored);
    }
    plan.rule("embed.weight", Format::Bf16)
}

/// Layer `layer`'s experts from `bank` as [`Moe`]'s dense chunks on `device`, stored in `format`:
/// each matrix passes through the card as F32 once, one at a time.
fn dense_layer<B: burn_tt::storage::StorageBackend>(
    bank: &Arc<ExpertBank>,
    layer: usize,
    cfg: &InklingConfig,
    format: Format,
    device: &B::Device,
) -> Vec<DenseChunk<B>> {
    use burn_tt::storage::TensorStorageExt;
    let (h, ff, n) = (cfg.hidden, cfg.expert_ff, cfg.expert_chunk());
    let blocks = cfg.expert_blocks();
    // With the halves' layout each matrix is dealt by expert as soon as it is on the card (on two
    // cards: a layer's matrices whole on both would not fit beside the others'; on one card
    // nothing), and dealt as F32, before its stored format lays it out for the products: each
    // card's half is then stored on its own, as a split weight's parts are.
    let store = |v: Vec<f32>, r: usize, c: usize, dim: usize| {
        let t = Tensor::<B, 2>::from_data(TensorData::new(v, [r, c]), device);
        if cfg.expert_halves {
            burn_tt::tp::place_experts(&t, dim, cfg.experts)
                .unwrap_or_else(|e| panic!("layer {layer}'s experts dealt by expert: {e}"));
        }
        let t = if format == Format::F32 {
            t
        } else {
            t.with_storage(format.storage())
        };
        Param::from_tensor(t)
    };
    // To a block format on one card each goes straight from the file, packed as it is read.
    let packed = matches!(format, Format::Bfp8 | Format::Bfp4 | Format::Bfp2);
    if packed && !cfg.expert_halves {
        return (0..cfg.experts / n)
            .map(|c| {
                let [gate, up, down] = [0, 1, 2].map(|which| {
                    let source = Projection {
                        bank: bank.clone(),
                        layer,
                        range: c * n..(c + 1) * n,
                        which,
                    };
                    let source = Arc::new(source);
                    burn_tt::storage::from_source::<B>(source, format.storage(), device)
                });
                let [gate, up, down] = [gate, up, down].map(Param::from_tensor);
                DenseChunk { gate, up, down }
            })
            .collect();
    }
    (0..cfg.experts / n)
        .map(|c| {
            use burn_tt::startup::{timed, Stage};
            let [gate, up, down] = timed(Stage::Decode, || bank.dense(layer, c * n..(c + 1) * n));
            let [gate, up, down] = timed(Stage::HostCopy, || {
                [
                    cfg.expert_layout(gate, h, n * ff, 1),
                    cfg.expert_layout(up, h, n * ff, 1),
                    cfg.expert_layout(down, n * ff, h, 0),
                ]
            });
            DenseChunk {
                gate: store(gate, h, blocks * ff, 1),
                up: store(up, h, blocks * ff, 1),
                down: store(down, blocks * ff, h, 0),
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Eager decoding: a state that grows.

/// A visit's keys and values, grown by concatenation.
#[derive(Clone)]
struct Grown<B: Backend> {
    k: Option<Tensor<B, 4>>,
    v: Option<Tensor<B, 4>>,
}

impl<B: Backend> KvSlot<B> for Grown<B> {
    fn store(&mut self, k: Tensor<B, 4>, v: Tensor<B, 4>) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let grow = |old: &Option<Tensor<B, 4>>, new: Tensor<B, 4>| match old {
            None => new,
            Some(old) => Tensor::cat(vec![old.clone(), new], 2),
        };
        let k = grow(&self.k, k);
        let v = grow(&self.v, v);
        self.k = Some(k.clone());
        self.v = Some(v.clone());
        (k, v)
    }
}

/// The state of one sequence for eager decoding: each slot's keys, values and convolution states.
/// A clone is a snapshot to return to (speculative decoding's rollback): the tensors are shared,
/// never written in place.
#[derive(Clone)]
pub struct State<B: Backend> {
    kv: Vec<Grown<B>>,
    convs: Vec<Convs<B>>,
    len: usize,
}

impl<B: Backend> State<B> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<B: Backend> Inkling<B> {
    pub fn state(&self, device: &B::Device) -> State<B> {
        let n = self.config.slots();
        State {
            kv: (0..n).map(|_| Grown { k: None, v: None }).collect(),
            convs: (0..n).map(|_| Convs::zeros(&self.config, device)).collect(),
            len: 0,
        }
    }

    /// The final hidden states `[1, t, hidden]` of `tokens` (`[1, t]`), appended to `state`.
    pub fn hidden(&self, tokens: Tensor<B, 2, Int>, state: &mut State<B>) -> Tensor<B, 3> {
        let [_, t] = tokens.dims();
        let device = tokens.device();
        let start = state.len;
        let len = start + t;
        let positions = Tensor::<B, 1, Int>::arange(start as i64..len as i64, &device);
        let at = RelativeIndex::new(
            &self.config,
            positions,
            len,
            len <= self.config.log_floor,
            start % 32 == 0,
        );
        let x = self.embed(tokens);
        let mut kv: Vec<Box<dyn KvSlot<B> + '_>> = state
            .kv
            .iter_mut()
            .map(|g| Box::new(GrownRef(g)) as Box<dyn KvSlot<B> + '_>)
            .collect();
        let out = self.decode(x, &mut kv, &mut state.convs, None, &at);
        state.len = len;
        out
    }

    /// [`Self::hidden`] with the target features a draft reads: `[1, t, taps, hidden]`, one row a
    /// tap, each the residual stream entering that visit (an index of [`InklingConfig::visits`]),
    /// or, for the index one past the last visit, the final normed state the head reads.
    pub fn hidden_with_taps(
        &self,
        tokens: Tensor<B, 2, Int>,
        state: &mut State<B>,
        taps: &[usize],
    ) -> (Tensor<B, 3>, Tensor<B, 4>) {
        let [_, t] = tokens.dims();
        let visits = self.config.visits().len();
        assert!(
            taps.windows(2).all(|w| w[0] < w[1]) && taps.iter().all(|&i| i <= visits),
            "taps must be increasing visit indices up to {visits}, got {taps:?}"
        );
        let device = tokens.device();
        let start = state.len;
        let len = start + t;
        let positions = Tensor::<B, 1, Int>::arange(start as i64..len as i64, &device);
        let at = RelativeIndex::new(
            &self.config,
            positions,
            len,
            len <= self.config.log_floor,
            start % 32 == 0,
        );
        let x = self.embed(tokens);
        let mut kv: Vec<Box<dyn KvSlot<B> + '_>> = state
            .kv
            .iter_mut()
            .map(|g| Box::new(GrownRef(g)) as Box<dyn KvSlot<B> + '_>)
            .collect();
        let mut rows = Vec::new();
        let out = self.decode_tapped(x, &mut kv, &mut state.convs, None, &at, taps, &mut rows);
        state.len = len;
        if taps.last() == Some(&visits) {
            rows.push(out.clone());
        }
        let h = self.config.hidden;
        let rows = rows.into_iter().map(|r| r.reshape([1, t, 1, h])).collect();
        (out, Tensor::cat(rows, 2))
    }

    /// The logits `[t, unpadded_vocab]` at every one of `tokens` (`[1, t]`), appended to `state`: a
    /// teacher-forced reference in one pass.
    pub fn logits_all(&self, tokens: Tensor<B, 2, Int>, state: &mut State<B>) -> Tensor<B, 2> {
        let [_, t] = tokens.dims();
        let h = self.config.hidden;
        let x = self.hidden(tokens, state);
        self.head(x.reshape([t, h]))
    }

    /// The soft-capped logits `[t, unpadded_vocab]` of final hidden rows `[1, t, hidden]`
    /// ([`Self::hidden`]'s).
    pub fn logits_of(&self, hidden: Tensor<B, 3>) -> Tensor<B, 2> {
        let [_, t, h] = hidden.dims();
        self.head(hidden.reshape([t, h]))
    }

    /// The logits `[1, unpadded_vocab]` after the last of `tokens` (`[1, t]`), appended to `state`.
    pub fn forward(&self, tokens: Tensor<B, 2, Int>, state: &mut State<B>) -> Tensor<B, 2> {
        let [_, t] = tokens.dims();
        let h = self.config.hidden;
        let x = self.hidden(tokens, state);
        self.head(x.narrow(1, t - 1, 1).reshape([1, h]))
    }
}

/// A borrowed [`Grown`].
struct GrownRef<'a, B: Backend>(&'a mut Grown<B>);

impl<B: Backend> KvSlot<B> for GrownRef<'_, B> {
    fn store(&mut self, k: Tensor<B, 4>, v: Tensor<B, 4>) -> (Tensor<B, 4>, Tensor<B, 4>) {
        self.0.store(k, v)
    }
}

impl<B: Backend> EagerDecoder<B> for Inkling<B> {
    fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        _precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let mut state = self.state(device);
        eager(prompt, steps, None, device, |ids| {
            self.forward(ids, &mut state)
        })
    }

    fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        _precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let mut state = self.state(device);
        eager(prompt, 0, Some(continuation), device, |ids| {
            self.forward(ids, &mut state)
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Fixed-shape steps: what a trace captures.

/// Inkling's state for fixed-shape steps ([`FixedShapeDecoder`]): a [`FixedCache`] of every
/// slot's keys and values (a visit a layer of it), and every slot's four convolution states
/// (`[1, 1, kernel - 1, channels]`: key, value, after the attention, after the MoE).
#[derive(Clone, Debug)]
pub struct InklingCache<B: Backend> {
    kv: FixedCache<B>,
    /// `[k0, v0, attn0, mlp0, k1, ...]` by slot.
    convs: Vec<Tensor<B, 4>>,
    /// `0..max_len`: a chunk's rows, compared with its last.
    positions: Tensor<B, 1, Int>,
    max_len: usize,
}

impl<B: Backend> InklingCache<B> {
    pub fn kv(&self) -> &FixedCache<B> {
        &self.kv
    }
}

impl<B: Backend> FixedShapeCache<B> for InklingCache<B> {
    fn max_len(&self) -> usize {
        self.max_len
    }

    /// The keys and values, `[k0, v0, ...]` by slot, then the convolution states.
    fn state(&self) -> Vec<Tensor<B, 4>> {
        let mut state = self.kv.state();
        state.extend(self.convs.iter().cloned());
        state
    }

    fn set_state(&mut self, mut state: Vec<Tensor<B, 4>>) {
        let convs = state.split_off(2 * self.kv.layers());
        assert_eq!(
            convs.len(),
            self.convs.len(),
            "four convolution states a slot"
        );
        self.convs = convs;
        self.kv.set_state(state);
    }

    /// The convolutions'.
    fn running(&self) -> Vec<usize> {
        let at = 2 * self.kv.layers();
        (at..at + self.convs.len()).collect()
    }
}

/// A slot's keys and values in a [`FixedCache`]: the step's written where it writes, every attended
/// position's read.
struct FixedSlot<'a, B: Backend> {
    write: &'a FixedWrite<B>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
}

impl<B: Backend> KvSlot<B> for FixedSlot<'_, B> {
    fn store(&mut self, k: Tensor<B, 4>, v: Tensor<B, 4>) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let dtype = self.k.dtype();
        self.k = self.write.write(self.k.clone(), k.cast(dtype));
        self.v = self.write.write(self.v.clone(), v.cast(dtype));
        (
            self.write.attended(self.k.clone()),
            self.write.attended(self.v.clone()),
        )
    }
}

impl<B: Backend> Inkling<B> {
    /// An empty [`InklingCache`] of `max_len` positions, keys and values in `kv`.
    pub fn cache(&self, max_len: usize, kv: DType, device: &B::Device) -> InklingCache<B> {
        let cfg = &self.config;
        assert!(max_len >= cfg.conv_kernel, "a cache of {max_len} positions");
        let past = cfg.conv_kernel - 1;
        let kvw = cfg.kv_heads * cfg.head_dim;
        let convs = (0..cfg.slots())
            .flat_map(|_| {
                [kvw, kvw, cfg.hidden, cfg.hidden]
                    .map(|c| Tensor::zeros([1, 1, past, c], (device, DType::F32)))
            })
            .collect();
        InklingCache {
            // Whole on each card of a tensor-parallel device: its attention, with a bias and sinks,
            // runs replicated there, not by head (`docs/guide/multi-card.md`).
            kv: FixedCache::zeros_whole_in(
                cfg.slots(),
                CacheLayout::for_heads(cfg.kv_heads, cfg.head_dim),
                max_len,
                kv,
                device,
            ),
            convs,
            positions: Tensor::arange(0..max_len as i64, device),
            max_len,
        }
    }

    /// [`FixedShapeDecoder::chunk`], its convolution states zeroed at a prompt's start when
    /// `fresh` (else continued: [`FixedShapeDecoder::chunk_continued_with`]).
    fn fixed_chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &InklingCache<B>,
        fresh: bool,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let [_, c] = tokens.dims();
        let (write, own) = cache.kv.chunk_write_within(start.clone(), c, len);
        // The convolutions carry the inputs that end at the prompt's last token: rows
        // `last + 1 ..= last + kernel - 1` of `[state, chunk]`.
        let past = self.config.conv_kernel - 1;
        let carry = crate::short_conv::carry(&cache.positions, &last, past);
        let x = {
            let _s = section::<B>(&tokens.device(), "embed");
            self.embed(tokens)
        };
        self.fixed(
            x,
            own,
            &write,
            len,
            cache,
            FixedAt::Chunk {
                carry,
                fresh: fresh.then_some(start),
                last,
            },
        )
    }

    /// One fixed-shape pass: the embedded `x` (`[1, t, hidden]`) at `own` positions (`[t]`), its
    /// keys and values written by `write`. A prompt chunk carries the convolution inputs from
    /// `carry`, zeroes them at `fresh`, and reads its logits from row `last`; a decode step does
    /// none of that. The new state is returned beside the logits.
    fn fixed(
        &self,
        x: Tensor<B, 3>,
        own: Tensor<B, 1, Int>,
        write: &FixedWrite<B>,
        len: usize,
        cache: &InklingCache<B>,
        at: FixedAt<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let cfg = &self.config;
        let [_, t, hidden] = x.dims();
        let below_floor = cache.max_len <= cfg.log_floor;
        // A chunk of whole tiles starts on a tile (`generate::schedule`).
        let rel = RelativeIndex::new(cfg, own, len, below_floor, true);
        let kv = cache.kv.state();
        let mut convs: Vec<Convs<B>> = cache
            .convs
            .chunks(4)
            .map(|c| {
                let flat = |s: &Tensor<B, 4>| {
                    let [_, _, p, w] = s.dims();
                    let s = match &at {
                        // A prompt's first chunk starts from zeros, whatever the state held;
                        // a continued chunk keeps it (the prompt started apart: `fresh_state`).
                        FixedAt::Chunk {
                            fresh: Some(fresh), ..
                        } => {
                            let zero = fresh.clone().equal_elem(0).reshape([1, 1, 1, 1]);
                            s.clone().mask_fill(zero.expand([1, 1, p, w]), 0.0)
                        }
                        FixedAt::Chunk { fresh: None, .. } | FixedAt::Step => s.clone(),
                    };
                    s.reshape([1, p, w])
                };
                Convs {
                    k: flat(&c[0]),
                    v: flat(&c[1]),
                    attn: flat(&c[2]),
                    mlp: flat(&c[3]),
                }
            })
            .collect();
        let mut slots: Vec<FixedSlot<'_, B>> = kv
            .chunks(2)
            .map(|kv| FixedSlot {
                write,
                k: kv[0].clone(),
                v: kv[1].clone(),
            })
            .collect();
        let out = {
            let mut boxed: Vec<Box<dyn KvSlot<B> + '_>> = slots
                .iter_mut()
                .map(|s| Box::new(SlotRef(s)) as Box<dyn KvSlot<B> + '_>)
                .collect();
            let carry = match &at {
                FixedAt::Chunk { carry, .. } => Some(carry),
                FixedAt::Step => None,
            };
            self.decode(x, &mut boxed, &mut convs, carry, &rel)
        };
        let row = match &at {
            FixedAt::Step => out.reshape([1, hidden]),
            FixedAt::Chunk { last, .. } => out
                .reshape([t, hidden])
                .select(0, last.clone())
                .reshape([1, hidden]),
        };
        let mut state = Vec::with_capacity(2 * slots.len() + 4 * convs.len());
        for s in slots {
            state.push(s.k);
            state.push(s.v);
        }
        for c in convs {
            for s in [c.k, c.v, c.attn, c.mlp] {
                let [_, p, w] = s.dims();
                state.push(s.reshape([1, 1, p, w]));
            }
        }
        let _s = section::<B>(&row.device(), "head");
        (self.head(row), state)
    }
}

/// Where a fixed-shape pass's tokens are. The three tensors a chunk needs used
/// to be three `Option`s that were always all present or all absent.
enum FixedAt<B: Backend> {
    /// One token at its own position.
    Step,
    /// A chunk: carry the convolution inputs ending at the prompt's last token
    /// (`carry`), zero the states at its first chunk (`fresh`, its start; `None` for a
    /// chunk that continues the state, the prompt started apart), read logits from row
    /// `last`.
    Chunk {
        carry: crate::short_conv::Carry<B>,
        fresh: Option<Tensor<B, 1, Int>>,
        last: Tensor<B, 1, Int>,
    },
}

/// A borrowed [`FixedSlot`].
struct SlotRef<'a, 'b, B: Backend>(&'a mut FixedSlot<'b, B>);

impl<B: Backend> KvSlot<B> for SlotRef<'_, '_, B> {
    fn store(&mut self, k: Tensor<B, 4>, v: Tensor<B, 4>) -> (Tensor<B, 4>, Tensor<B, 4>) {
        self.0.store(k, v)
    }
}

impl<B: Backend> FixedShapeDecoder<B> for Inkling<B> {
    type Cache = InklingCache<B>;

    fn numerics(&self) -> Option<burn_tt::Numerics> {
        self.numerics
    }

    /// All that is skipped as no parameter. A model of random weights keeps none.
    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        (!self.files.is_empty()).then(|| burn_tt::snapshot::Identity {
            model: format!(
                "Inkling {:?} {:?} {} {}",
                self.config,
                self.numerics,
                self.embed_parts.len(),
                self.bank.is_some()
            ),
            files: self.files.clone(),
        })
    }

    /// A cache whose keys and values are in the contract's dtype: BF16 under the performance
    /// contract, F32 otherwise.
    fn new_cache(&self, max_len: usize, device: &B::Device) -> InklingCache<B> {
        let kv = match self.numerics {
            Some(burn_tt::Numerics::Performance) => DType::BF16,
            _ => DType::F32,
        };
        self.cache(max_len, kv, device)
    }

    /// Past `attention_sinks::FLASH_PAST` positions, `attention_sinks::FLASH_BLOCK`: its
    /// flash-style attention's whole blocks.
    fn length_block(&self, len: usize) -> usize {
        if len > crate::attention_sinks::FLASH_PAST {
            crate::attention_sinks::FLASH_BLOCK
        } else {
            1
        }
    }

    fn chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &InklingCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.fixed_chunk(tokens, start, last, len, cache, true)
    }

    /// The convolution states are zeroed apart, once a prompt ([`Self::fresh_state`]), not by a
    /// mask in every chunk (48 slot visits x 4 states): the 56-token prefill -5.5% on two cards
    /// (`docs/learnings/performance-log.md`).
    fn has_fresh_state(&self) -> bool {
        true
    }

    fn fresh_state(&self, cache: &InklingCache<B>) -> Vec<Tensor<B, 4>> {
        let mut state = cache.kv.state();
        state.extend(cache.convs.iter().map(|s| s.zeros_like()));
        state
    }

    fn chunk_continued_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &InklingCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        assert!(rows.is_none(), "Inkling takes no host rows");
        self.fixed_chunk(tokens, start, last, len, cache, false)
    }

    fn step(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &InklingCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let write = cache.kv.step_write_within(position.clone(), len);
        let x = self.embed(token);
        self.fixed(x, position, &write, len, cache, FixedAt::Step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bank over a file of arbitrary bytes (E8M0 scales kept normal): NVFP4 in layer 0, MXFP8 in
    /// layer 1, as the checkpoint packs them.
    fn synthetic_bank(
        hidden: usize,
        ff: usize,
        experts: usize,
    ) -> (ExpertBank, std::path::PathBuf) {
        let w13 = experts * 2 * ff * hidden;
        let w2 = experts * hidden * ff;
        let mut bytes = Vec::new();
        let at = |n: usize, f: &dyn Fn(usize) -> u8, bytes: &mut Vec<u8>| {
            let start = bytes.len();
            bytes.extend((0..n).map(f));
            start
        };
        let raw = |i: usize| (i * 131 + i / 3) as u8;
        // Scales: E4M3 bytes without NaN; E8M0 within 100..150.
        let e4 = |i: usize| ((i * 29) % 0x7e) as u8 | if i % 3 == 0 { 0x80 } else { 0 };
        let e8 = |i: usize| (100 + i % 50) as u8;
        let n13 = Packed::Nvfp4 {
            codes: at(w13 / 2, &raw, &mut bytes),
            scales: at(w13 / 16, &e4, &mut bytes),
            factor: (0..experts).map(|x| 1.0 + x as f32 * 0.37).collect(),
        };
        let n2 = Packed::Nvfp4 {
            codes: at(w2 / 2, &raw, &mut bytes),
            scales: at(w2 / 16, &e4, &mut bytes),
            factor: (0..experts).map(|x| 0.5 + x as f32 * 0.11).collect(),
        };
        let m13 = Packed::Mxfp8 {
            values: at(w13, &raw, &mut bytes),
            scales: at(w13 / 32, &e8, &mut bytes),
        };
        let m2 = Packed::Mxfp8 {
            values: at(w2, &raw, &mut bytes),
            scales: at(w2 / 32, &e8, &mut bytes),
        };
        let path =
            std::env::temp_dir().join(format!("inkling-bank-test-{}.bin", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let f = std::fs::File::open(&path).unwrap();
        // SAFETY: the test's own file, not written while mapped.
        let file = unsafe { memmap2::Mmap::map(&f) }.unwrap();
        let bank = ExpertBank {
            path: path.clone(),
            file,
            layers: vec![
                PackedLayer { w13: n13, w2: n2 },
                PackedLayer { w13: m13, w2: m2 },
            ],
            hidden,
            ff,
            experts,
            format: None,
            cache: Mutex::new(Default::default()),
            capacity: 4,
        };
        (bank, path)
    }

    #[test]
    fn the_fused_dense_chunk_is_the_per_expert_one_bit_for_bit() {
        let (bank, path) = synthetic_bank(96, 64, 6);
        for layer in 0..2 {
            for range in [0..6, 2..5] {
                let (fused, by_expert) = (
                    bank.dense(layer, range.clone()),
                    bank.dense_by_expert(layer, range.clone()),
                );
                for (m, (a, b)) in fused.iter().zip(&by_expert).enumerate() {
                    assert_eq!(a.len(), b.len());
                    assert!(
                        a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                        "layer {layer} {range:?} matrix {m}"
                    );
                    // By a block that begins and ends inside experts.
                    let source = Projection {
                        bank: &bank,
                        layer,
                        range: range.clone(),
                        which: m,
                    };
                    let [rows, cols] = source.shape();
                    let (r, c) = (5..rows - 7, 9..cols - 3);
                    let mut out = vec![f32::NAN; r.len() * c.len()];
                    source.fill(r.clone(), c.clone(), &mut out, c.len());
                    for (row, line) in r.zip(out.chunks(c.len())) {
                        let want = &b[row * cols..][c.clone()];
                        assert!(line
                            .iter()
                            .zip(want)
                            .all(|(x, y)| x.to_bits() == y.to_bits()));
                    }
                }
            }
        }
        drop(bank);
        let _ = std::fs::remove_file(path);
    }
    use burn_flex::{Flex, FlexDevice};

    #[test]
    fn the_visits_are_the_references_cache_layers() {
        let v = INKLING_2_MINI.visits();
        assert_eq!(v.len(), 48);
        assert_eq!(INKLING_2_MINI.slots(), 48);
        // The prelude, the loop's first pass, its second and third (slots 24..48), the rest.
        assert_eq!(
            v[6],
            Visit {
                layer: 6,
                pass: 0,
                slot: 6
            }
        );
        assert_eq!(
            v[18],
            Visit {
                layer: 6,
                pass: 1,
                slot: 24
            }
        );
        assert_eq!(
            v[30],
            Visit {
                layer: 6,
                pass: 2,
                slot: 36
            }
        );
        assert_eq!(
            v[41],
            Visit {
                layer: 17,
                pass: 2,
                slot: 47
            }
        );
        assert_eq!(
            v[42],
            Visit {
                layer: 18,
                pass: 0,
                slot: 18
            }
        );
        let mut slots: Vec<usize> = v.iter().map(|v| v.slot).collect();
        slots.sort_unstable();
        assert_eq!(slots, (0..48).collect::<Vec<_>>());
        assert_eq!(INKLING_2_MINI.prelude(6).visits().len(), 6);
        assert!((0..24)
            .filter(|&i| INKLING_2_MINI.is_full(i))
            .eq([5, 11, 17, 23]));
    }

    #[test]
    fn the_formats_decode_as_the_reference_does() {
        assert_eq!(e4m3(0x00), 0.0);
        assert_eq!(e4m3(0x38), 1.0); // e 7, m 0
        assert_eq!(e4m3(0x7e), 448.0); // the largest
        assert_eq!(e4m3(0x01), 2f32.powi(-9)); // the smallest subnormal
        assert_eq!(e4m3(0xb8), -1.0);
        assert!(e4m3(0x7f).is_nan());
        assert_eq!(e8m0(127), 1.0);
        assert_eq!(e8m0(130), 8.0);
        assert_eq!(e8m0(1), 2f32.powi(-126));
    }

    fn ids(tokens: &[i32]) -> Tensor<Flex, 2, Int> {
        Tensor::from_data(
            TensorData::new(tokens.to_vec(), [1, tokens.len()]),
            &FlexDevice,
        )
    }

    fn logits(model: &Inkling<Flex>, state: &mut State<Flex>, tokens: &[i32]) -> Vec<f32> {
        model
            .forward(ids(tokens), state)
            .into_data()
            .to_vec::<f32>()
            .unwrap()
    }

    fn worst(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    /// A prompt at once and its tokens one at a time leave the same state: what the next token
    /// predicts agrees, through the loop's three passes, the window (longer than it), the convolutions'
    /// carried inputs and the log scale (positions past its floor).
    #[test]
    fn a_prompt_at_once_leaves_the_state_its_tokens_one_at_a_time_do() {
        let model = Inkling::<Flex>::new(&TOY, &FlexDevice);
        let prompt: Vec<i32> = (0..14).map(|i| (i * 7 + 3) % 90).collect();
        let mut whole = model.state(&FlexDevice);
        let a = logits(&model, &mut whole, &prompt);
        let mut steps = model.state(&FlexDevice);
        let mut b = Vec::new();
        for &tok in &prompt {
            b = logits(&model, &mut steps, &[tok]);
        }
        assert_eq!(whole.len(), steps.len());
        let w = worst(&a, &b);
        assert!(w < 1e-3, "{w}");
        // And the next token too.
        let a = logits(&model, &mut whole, &[5]);
        let b = logits(&model, &mut steps, &[5]);
        let w = worst(&a, &b);
        assert!(w < 1e-3, "{w}");
    }

    /// The MoE's two forms are one arithmetic: dense experts with zero weights, and the chosen
    /// experts' columns gathered.
    #[test]
    fn dense_and_gathered_experts_agree() {
        let cfg = InklingConfig { top_k: 2, ..TOY };
        let model = Inkling::<Flex>::new(&cfg, &FlexDevice);
        let moe = &model.layers[3].mlp;
        let x: Tensor<Flex, 2> =
            Tensor::random([5, cfg.hidden], Distribution::Normal(0.0, 1.0), &FlexDevice);
        let routing = route(&cfg, moe, x.clone());
        // Exactly top_k chosen a row, weights summing to route_scale.
        let wv = routing.dense().into_data().to_vec::<f32>().unwrap();
        for row in wv.chunks(cfg.experts) {
            assert_eq!(row.iter().filter(|&&v| v != 0.0).count(), cfg.top_k);
            let s: f32 = row.iter().sum();
            assert!((s - cfg.route_scale as f32).abs() < 1e-4, "{s}");
        }
        let dense = moe_experts(&cfg, moe, None, x.clone(), &routing);
        // The same experts, gathered per token from host copies of the dense matrices.
        let (h, e, ff) = (cfg.hidden, cfg.experts, cfg.expert_ff);
        // The toy model's experts are one chunk.
        assert_eq!(moe.dense.len(), 1);
        let host = |p: &Param<Tensor<Flex, 2>>| p.val().into_data().to_vec::<f32>().unwrap();
        let chunk = &moe.dense[0];
        let (g, u, d) = (host(&chunk.gate), host(&chunk.up), host(&chunk.down));
        let mut rows = Vec::new();
        for (i, row) in wv.chunks(e).enumerate() {
            let chosen: Vec<usize> = (0..e).filter(|&x| row[x] != 0.0).collect();
            let k = chosen.len();
            let pick = |m: &[f32]| {
                let mut out = vec![0f32; h * k * ff];
                for c in 0..h {
                    for (j, &x) in chosen.iter().enumerate() {
                        out[c * k * ff + j * ff..][..ff]
                            .copy_from_slice(&m[c * e * ff + x * ff..][..ff]);
                    }
                }
                Tensor::<Flex, 2>::from_data(TensorData::new(out, [h, k * ff]), &FlexDevice)
            };
            let mut down = Vec::new();
            let mut scale = Vec::new();
            for &x in &chosen {
                down.extend_from_slice(&d[x * ff * h..][..ff * h]);
                scale.extend(std::iter::repeat_n(row[x], ff));
            }
            let xi = x.clone().narrow(0, i, 1);
            let gi = xi.clone().matmul(pick(&g));
            let ui = xi.matmul(pick(&u));
            let a =
                softcap(gi.clone(), cfg.gate_softcap) * sigmoid(gi) * softcap(ui, cfg.up_softcap);
            let a =
                a * Tensor::<Flex, 2>::from_data(TensorData::new(scale, [1, k * ff]), &FlexDevice);
            rows.push(a.matmul(Tensor::from_data(
                TensorData::new(down, [k * ff, h]),
                &FlexDevice,
            )));
        }
        let gathered = Tensor::cat(rows, 0);
        let a = dense.into_data().to_vec::<f32>().unwrap();
        let b = gathered.into_data().to_vec::<f32>().unwrap();
        let w = worst(&a, &b);
        assert!(w < 1e-4, "{w}");
    }

    /// The fixed-shape steps (a prompt in padded chunks, then a token a step over a preallocated
    /// cache) compute what the growing state does: the padding rows' keys masked, the convolutions'
    /// carried inputs the prompt's own, positions past the window and the log floor.
    #[test]
    fn the_fixed_shape_steps_compute_what_the_growing_state_does() {
        use crate::generate::{generate_fixed, Shapes};
        let model = Inkling::<Flex>::new(&TOY, &FlexDevice);
        let prompt: Vec<i32> = (0..14).map(|i| (i * 7 + 3) % 90).collect();
        let eager = model.generate(&prompt, 5, Precision::F32, &FlexDevice);
        let shapes = Shapes::new(32, &[8]);
        let fixed = generate_fixed(&model, &prompt, 5, &shapes, &FlexDevice).unwrap();
        assert_eq!(fixed.tokens, eager.tokens);
        for (a, b) in fixed.logits.iter().zip(&eager.logits) {
            let w = worst(a, b);
            assert!(w < 1e-3, "{w}");
        }
    }

    /// Past `attention_sinks::FLASH_PAST` positions, the sliding layers read their window's blocks
    /// alone (`attention_sinks::flash_window`: two of the 1,024-position cache's four): the steps
    /// and chunks still compute what the growing state does, its attention one softmax a layer
    /// (each within its roundings: the tokens the same, the logits close).
    #[test]
    fn sliding_layers_on_their_window_s_blocks_compute_what_the_growing_state_does() {
        use crate::generate::{generate_fixed, Shapes};
        let model = Inkling::<Flex>::new(&TOY, &FlexDevice);
        let prompt: Vec<i32> = (0..600).map(|i| (i * 7 + 3) % 90).collect();
        let positions = Tensor::<Flex, 1, Int>::arange(600..601, &FlexDevice);
        assert!(
            crate::attention_sinks::flash_window(&positions, TOY.window, 1024).is_some(),
            "the window is fewer blocks than all"
        );
        let eager = model.generate(&prompt, 4, Precision::F32, &FlexDevice);
        let shapes = Shapes::new(1024, &[8]);
        let fixed = generate_fixed(&model, &prompt, 4, &shapes, &FlexDevice).unwrap();
        assert_eq!(fixed.tokens, eager.tokens);
        for (a, b) in fixed.logits.iter().zip(&eager.logits) {
            let w = worst(a, b);
            assert!(w < 1e-3, "{w}");
        }
    }

    /// A prompt started apart (`fresh_state`, then chunks that continue the state) computes what
    /// chunks zeroing the convolution states at position 0 do, bit for bit, over a cache another
    /// prompt left dirty; and continued chunks with no fresh start do not (the control).
    #[test]
    fn a_prompt_started_apart_is_the_chunk_that_resets_bit_for_bit() {
        use crate::generate::{schedule, FixedShapeCache, FixedShapeDecoder, Shapes};
        let model = Inkling::<Flex>::new(&TOY, &FlexDevice);
        let shapes = Shapes::new(32, &[8]);
        let ids = |t: &[i32]| {
            Tensor::<Flex, 2, Int>::from_data(
                TensorData::new(t.to_vec(), [1, t.len()]),
                &FlexDevice,
            )
        };
        let at = |i: usize| {
            Tensor::<Flex, 1, Int>::from_data(TensorData::new(vec![i as i32], [1]), &FlexDevice)
        };
        // Run `prompt` in chunks of 8 over `cache`: the last chunk's logits, the state left.
        let run = |cache: &mut InklingCache<Flex>, prompt: &[i32], reset: bool| {
            let mut last = None;
            for chunk in schedule(prompt.len(), &shapes.chunks) {
                let mut padded = prompt[chunk.start..chunk.start + chunk.n].to_vec();
                padded.resize(chunk.c, 0);
                let len = shapes.chunk_len(chunk);
                let (l, state) = match reset {
                    true => model.chunk(ids(&padded), at(chunk.start), at(chunk.n - 1), len, cache),
                    false => model.chunk_continued_with(
                        ids(&padded),
                        at(chunk.start),
                        at(chunk.n - 1),
                        None,
                        len,
                        cache,
                    ),
                };
                cache.set_state(state);
                last = Some(l.into_data().to_vec::<f32>().unwrap());
            }
            let state: Vec<Vec<f32>> = cache
                .state()
                .into_iter()
                .map(|s| s.cast(DType::F32).into_data().to_vec::<f32>().unwrap())
                .collect();
            (last.unwrap(), state)
        };
        let first: Vec<i32> = (0..11).map(|i| (i * 13 + 5) % 90).collect();
        let second: Vec<i32> = (0..14).map(|i| (i * 7 + 3) % 90).collect();
        let dirty = |model: &Inkling<Flex>| {
            let mut c = model.new_cache(32, &FlexDevice);
            let _ = run(&mut c, &first, true);
            c
        };
        let mut resetting = dirty(&model);
        let want = run(&mut resetting, &second, true);
        let mut apart = dirty(&model);
        let fresh = model.fresh_state(&apart);
        apart.set_state(fresh);
        let got = run(&mut apart, &second, false);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got.0), bits(&want.0), "the logits");
        for (i, (g, w)) in got.1.iter().zip(&want.1).enumerate() {
            assert_eq!(bits(g), bits(w), "state {i}");
        }
        // Control: the continued chunks over the dirty cache, not started apart, differ.
        let mut stale = dirty(&model);
        let control = run(&mut stale, &second, false);
        assert_ne!(bits(&control.0), bits(&want.0), "the control must differ");
    }

    /// The tables in pieces (the lookup a masked select a piece, summed; the head a product a
    /// piece, concatenated) compute what the whole tables do.
    #[test]
    fn tables_in_pieces_are_the_whole_tables() {
        let whole = Inkling::<Flex>::new(&TOY, &FlexDevice);
        let mut parts = whole.copied_to::<Flex>(&FlexDevice);
        let e = whole.embed.weight.val();
        let u = whole.unembed.weight.val();
        parts.embed_parts = (0..3)
            .map(|i| Param::from_tensor(e.clone().narrow(0, i * 32, 32)))
            .collect();
        parts.unembed_parts = (0..3)
            .map(|i| Param::from_tensor(u.clone().narrow(1, i * 32, 32)))
            .collect();
        let prompt: Vec<i32> = vec![3, 40, 77, 89, 0, 63];
        let mut a = whole.state(&FlexDevice);
        let mut b = parts.state(&FlexDevice);
        let w = worst(
            &logits(&whole, &mut a, &prompt),
            &logits(&parts, &mut b, &prompt),
        );
        assert_eq!(w, 0.0, "{w}");
    }

    /// A table that reaches the device as anything but BF16 is refused by name (the F32 tables of
    /// `new` are the negative control); BF16 tables, whole or in pieces, pass.
    #[test]
    fn a_widened_table_is_refused() {
        let mut model = Inkling::<Flex>::new(&TOY, &FlexDevice);
        let e = model.tables_are_bf16().unwrap_err().to_string();
        assert!(
            e.contains("embed is F32") && e.contains("unembed is F32"),
            "{e}"
        );
        let half = |p: Param<Tensor<Flex, 2>>| p.map(|t| t.cast(DType::BF16));
        model.embed.weight = half(model.embed.weight.clone());
        model.unembed.weight = half(model.unembed.weight.clone());
        model.tables_are_bf16().unwrap();
        let u = model.unembed.weight.val();
        model.unembed_parts = (0..3)
            .map(|i| Param::from_tensor(u.clone().narrow(1, i * 32, 32)))
            .collect();
        model.tables_are_bf16().unwrap();
        model.unembed_parts[1] = Param::from_tensor(u.narrow(1, 32, 32).cast(DType::F32));
        let e = model.tables_are_bf16().unwrap_err().to_string();
        assert!(e.contains("an unembed piece is F32"), "{e}");
    }

    #[test]
    fn a_prelude_stops_before_the_loop() {
        let cfg = TOY.prelude(4);
        let model = Inkling::<Flex>::new(&cfg, &FlexDevice);
        let mut s = model.state(&FlexDevice);
        let l = logits(&model, &mut s, &[1, 2, 3]);
        assert_eq!(l.len(), cfg.unpadded_vocab);
        assert!(l.iter().all(|v| v.is_finite() && v.abs() <= 30.0));
    }

    /// The per-row block residual ([`attention_residual_rows`]) against an F64 reference,
    /// within a derived bound. With `u = 2^-24`, a state `n`'s score is a dot product over `h`
    /// times the scale: its error is at most `sigma_n = (h + 1) u scale sum_i |s_ni q_i|` (the dot
    /// product's `gamma_h`, the scale's rounding). The top is one of the scores, so each
    /// `s_n - top` errs by at most `sigma_n + sigma_max + u |s_n - top|`, and its `exp` (1 ulp,
    /// `2u`) carries that as a relative error `eps_n`. The denominator's `n - 1` additions add
    /// `(n - 1) u` and the division `u`, so `|p_n - exact| <= (2 eps_max + n u) p_n`. The mix's
    /// products and `n - 1` additions add `(n + 1) u`:
    /// `|out - exact| <= (2 eps_max + (2 n + 1) u) sum_n p_n |s_n|`.
    /// The banded position bias against its definition in F64: for query `q`
    /// (position `start + q`) and key `p`, `sum_k rs[(q, h), k] proj[k, d]` at distance
    /// `d = start + q - p` in `0..extent`, zero at or past it. Each is a sum of `d_rel` products
    /// among the band product's zero ones; a product rounds once and an exact zero adds without
    /// rounding, so whatever the summation order `|band - exact| <= gamma_{d_rel} sum_k |rs proj|`
    /// (`gamma_n = n u / (1 - n u)`). Later keys (`d < 0`, masked by every caller) are zero too.
    /// Starts at the first tile, inside the extent, at its end and past it; every key, and a
    /// window's keys that start inside tiles (a flash block of 8).
    #[test]
    fn the_banded_bias_is_its_definition() {
        use burn::tensor::TensorData;
        use burn_flex::{Flex, FlexDevice};
        type F = Flex;
        let dev = FlexDevice;
        let values = |n: usize, seed: u64| -> Vec<f32> {
            let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
                })
                .collect()
        };
        let u = f64::from(f32::EPSILON) / 2.0;
        for (extent, t, hs, start, keys) in [
            (1024, 64, 2, 0, None),
            (1024, 32, 3, 32, None),
            (1024, 96, 2, 992, None),
            (1024, 64, 2, 2080, None),
            (
                1024,
                64,
                1,
                1056,
                Some((1100..1108).chain(40..48).chain(1100..1160).collect()),
            ),
            (8, 32, 4, 64, None),
        ] {
            let dr = 16;
            let len = start + t;
            let keys: Vec<i64> = keys.unwrap_or_else(|| (0..len as i64).collect());
            let n = keys.len();
            let proj_v = values(dr * extent, 7 + extent as u64);
            let rs_v = values(t * hs * dr, 11 + start as u64);
            let mut rel = RelProj::<F> {
                proj: Param::from_tensor(Tensor::from_data(
                    TensorData::new(proj_v.clone(), [dr, extent]),
                    &dev,
                )),
                rows: None,
                band: None,
                band_spread: None,
                band_diagonal: None,
            };
            rel.prepare();
            let rs = Tensor::<F, 2>::from_data(TensorData::new(rs_v.clone(), [t * hs, dr]), &dev);
            let start_t =
                Tensor::<F, 1, Int>::from_data(TensorData::new(vec![start as i64], [1]), &dev);
            let keys_t = Tensor::<F, 1, Int>::from_data(TensorData::new(keys.clone(), [n]), &dev);
            let rows = band_rows(start_t, keys_t, t, band_tiles(extent));
            let got = band_bias(&rel, rs, &rows, [t, hs, n])
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(got.len(), hs * t * n);
            for h in 0..hs {
                for q in 0..t {
                    for (i, &p) in keys.iter().enumerate() {
                        let d = (start + q) as i64 - p;
                        let g = f64::from(got[(h * t + q) * n + i]);
                        if !(0..extent as i64).contains(&d) {
                            assert_eq!(g, 0.0, "extent {extent} start {start} h {h} q {q} key {p}");
                            continue;
                        }
                        let (mut exact, mut mag) = (0.0f64, 0.0f64);
                        for k in 0..dr {
                            let x = f64::from(rs_v[(q * hs + h) * dr + k])
                                * f64::from(proj_v[k * extent + d as usize]);
                            exact += x;
                            mag += x.abs();
                        }
                        let bound = dr as f64 * u / (1.0 - dr as f64 * u) * mag;
                        assert!(
                            (g - exact).abs() <= bound,
                            "extent {extent} start {start} h {h} q {q} key {p}: {g} vs {exact} (bound {bound})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_rows_block_residual_is_within_its_bound() {
        use burn::tensor::TensorData;
        use burn_flex::{Flex, FlexDevice};
        let dev = FlexDevice;
        let values = |n: usize, seed: u64| -> Vec<f32> {
            let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
                })
                .collect()
        };
        let u = f64::from(f32::EPSILON) / 2.0;
        for (t, h, n, nq, seed) in [
            (32, 256, 3, 1, 1u64),
            (64, 2304, 5, 2, 7),
            (33, 96, 1, 4, 11),
        ] {
            // Scores of a few units: inputs scaled so the softmax is neither flat nor one-hot.
            let q = values(nq * h, seed);
            let states: Vec<Vec<f32>> = (0..n)
                .map(|k| {
                    values(t * h, seed + 1 + k as u64)
                        .iter()
                        .map(|x| 2.0 * x)
                        .collect()
                })
                .collect();
            let qt = Tensor::<Flex, 2>::from_data(TensorData::new(q.clone(), [nq, h]), &dev);
            let normed: Vec<Tensor<Flex, 3>> = states
                .iter()
                .map(|s| Tensor::from_data(TensorData::new(s.clone(), [1, t, h]), &dev))
                .collect();
            let got = attention_residual_rows(qt, &normed);
            let scale = (h as f64).powf(-0.5);
            for (qi, out) in got.into_iter().enumerate() {
                let out: Vec<f32> = out.into_data().to_vec().unwrap();
                for r in 0..t {
                    let dot = |s: &[f32]| -> (f64, f64) {
                        (0..h).fold((0.0, 0.0), |(v, a), i| {
                            let p = f64::from(s[r * h + i]) * f64::from(q[qi * h + i]);
                            (v + p, a + p.abs())
                        })
                    };
                    let (sc, sig): (Vec<f64>, Vec<f64>) = states
                        .iter()
                        .map(|s| {
                            let (v, a) = dot(s);
                            (v * scale, (h + 1) as f64 * u * scale * a)
                        })
                        .unzip();
                    let top = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let sig_max = sig.iter().copied().fold(0.0, f64::max);
                    let eps = (0..n)
                        .map(|k| {
                            let x = sig[k] + sig_max + u * (sc[k] - top).abs();
                            x.exp_m1() + 2.0 * u * x.exp()
                        })
                        .fold(0.0, f64::max);
                    let e: Vec<f64> = sc.iter().map(|x| (x - top).exp()).collect();
                    let den: f64 = e.iter().sum();
                    for c in 0..h {
                        let (want, mag) = (0..n).fold((0.0, 0.0), |(w, m), k| {
                            let v = f64::from(states[k][r * h + c]);
                            (w + e[k] / den * v, m + e[k] / den * v.abs())
                        });
                        let bound = (2.0 * eps + (2 * n + 1) as f64 * u) * mag;
                        let have = f64::from(out[r * h + c]);
                        assert!(
                            (have - want).abs() <= bound,
                            "t {t} h {h} n {n} q {qi} row {r} col {c}: {have} against {want}, bound {bound}"
                        );
                    }
                }
            }
        }
    }
}
