//! The Qwen3.5 text model: a decoder whose layers alternate two token mixers. Most layers are a
//! **Gated DeltaNet** (linear attention): a short causal convolution, then a recurrent state per
//! head, `[k_dim, v_dim]`, decayed and corrected by the delta rule at every token, so a layer
//! carries a fixed-size state rather than a cache that grows with the sequence. Every
//! [`Qwen35Config::full_every`]th layer is full softmax attention with q/k RMSNorm, rotary
//! embeddings on part of each head, and a sigmoid **output gate** that the query projection
//! computes beside the queries. The MLP is SwiGLU. `Qwen/Qwen3.5-4B` ([`QWEN3_5_4B`]) is the
//! checkpoint the gates load; the code is the architecture's, which the MOSS-Image text encoder
//! shares at another width.
//!
//! The reference is HuggingFace `transformers`' `modeling_qwen3_5.py` (5.19.0), and these are its
//! details the configuration does not state:
//!
//! * The layer norms are zero-centred: the scale is `1 + weight`, applied in F32
//!   ([`CenteredNorm`]). The DeltaNet's output norm is not: its scale is `weight`, and its result
//!   is gated by `silu(z)` ([`GatedNorm`]).
//! * `q_proj` emits `2 head_dim` per head, the query then the gate, interleaved by head.
//! * The rotary embedding is multimodal (mRoPE), but for text the three position streams are equal,
//!   so it is the ordinary rotate-half embedding over the first `rotary_dim` of each head's
//!   dimensions with frequencies `theta^(-2i / rotary_dim)`, the rest passing through.
//! * The DeltaNet's queries and keys are L2-normalised in F32 (`x rsqrt(sum x^2 + 1e-6)`), the
//!   queries then scaled by `k_dim^-0.5`. The decay is `g = -exp(A_log) softplus(a + dt_bias)`
//!   (log space) and the write strength `beta = sigmoid(b)`. Per token, per head:
//!   `S <- exp(g) S`, `S <- S + k (beta (v - k^T S))^T`, `o = q^T S`. The state is F32
//!   (`mamba_ssm_dtype`).
//! * The key heads are repeated (`repeat_interleave`) to the value heads' count.
//!
//! The recurrence is computed a token at a time, for a prompt as for a decode step. The reference
//! computes a prompt in chunks of 64 (the WY form, `torch_chunk_gated_delta_rule`), which is the
//! same function summed in another order.
//!
//! Text only: the checkpoint's vision tower (`model.visual.*`) and its multi-token-prediction head
//! (`mtp.*`) are left in the file, by name ([`Qwen35::pretrained`]).

use burn::module::{Module, ModuleMapper, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::tensor::activation::{sigmoid, silu};
use burn::tensor::backend::Backend;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{Bool, DType, Distribution, Int, Tensor, TensorData};

use crate::chosen_keys::{ChosenKeys, BY_ROW};
use crate::generate::{eager, EagerDecoder, FixedShapeCache, FixedShapeDecoder, Generation};
use crate::kv_cache::{CacheLayout, FixedCache, FixedWrite};
use crate::llama::{project, repeat_kv, Precision};
use crate::load::{load_safetensors_shards, weights_files, Layout, LoadError, Loaded};
use crate::rope::Rope;
use crate::short_conv::After;

/// The shape of a Qwen3.5 text model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35Config {
    /// The residual stream's width.
    pub hidden: usize,
    /// Full attention: query heads, key/value heads, each head's width, and how many of its
    /// leading dimensions are rotated.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    /// Gated DeltaNet: key heads and their width, value heads and theirs, and the convolution's
    /// width in tokens.
    pub linear_k_heads: usize,
    pub linear_k_dim: usize,
    pub linear_v_heads: usize,
    pub linear_v_dim: usize,
    pub conv_kernel: usize,
    /// Layer `i` is full attention when `(i + 1) % full_every == 0`, else a DeltaNet.
    pub full_every: usize,
    /// The MLP's inner width.
    pub ff: usize,
    pub vocab: usize,
    pub layers: usize,
    /// The layers of the checkpoint, which [`Self::with_layers`] leaves as they are: what a run of
    /// a few layers is scaled to (`burn_tt::profile::layer`).
    pub model_layers: usize,
    /// Every RMSNorm's epsilon.
    pub eps: f64,
    /// The output projection is the embedding table (`tie_word_embeddings`).
    pub tied_head: bool,
    /// The DeltaNet output norm's gate: `silu(z)` in Qwen3.5, `sigmoid(z)` in Qwen4
    /// (`output_gate_type`).
    pub output_gate: GateActivation,
}

/// The activation of the DeltaNet output norm's gate ([`GatedNorm`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateActivation {
    Silu,
    Sigmoid,
}

/// Qwen3.5-4B (`Qwen/Qwen3.5-4B`, text): 32 layers of width 2560, every fourth full attention
/// (16 query and 4 key/value heads of 256, 64 of them rotated), the others DeltaNets (16 key heads
/// and 32 value heads of 128, a 4-token convolution), an MLP of 9,216, a 248,320-token vocabulary,
/// the head tied to the embedding. Checked against the checkpoint's `config.json` by
/// `crates/tt-models/reference/qwen35_reference.py` (`tests/qwen35_host.rs`).
pub const QWEN3_5_4B: Qwen35Config = Qwen35Config {
    hidden: 2560,
    heads: 16,
    kv_heads: 4,
    head_dim: 256,
    rotary_dim: 64,
    rope_theta: 10_000_000.0,
    linear_k_heads: 16,
    linear_k_dim: 128,
    linear_v_heads: 32,
    linear_v_dim: 128,
    conv_kernel: 4,
    full_every: 4,
    ff: 9216,
    vocab: 248_320,
    layers: 32,
    model_layers: 32,
    eps: 1e-6,
    tied_head: true,
    output_gate: GateActivation::Silu,
};

/// MOSS-Image-Base's text encoder (`text_encoder/` of `OpenMOSS-Team/MOSS-Image-Base`, Qwen3.5-9B's
/// shape): [`QWEN3_5_4B`]'s heads and layer pattern at width 4096 with an MLP of 12,288. It is read
/// for its last hidden states, so it has no output head ([`Qwen35::text_encoder`]); `tied_head` is
/// the checkpoint's `false`. Checked against its `config.json` by
/// `crates/tt-models/reference/moss_image_reference.py` (`tests/moss_image_host.rs`).
pub const MOSS_TEXT_ENCODER: Qwen35Config = Qwen35Config {
    hidden: 4096,
    ff: 12288,
    tied_head: false,
    ..QWEN3_5_4B
};

impl Qwen35Config {
    /// The same architecture with its first `layers` layers.
    pub fn with_layers(self, layers: usize) -> Self {
        Self { layers, ..self }
    }

    /// The model's layer `index`'s kind for the profile, and the layers of that kind among `here`
    /// (those this card runs: all of this configuration's, or a pipeline stage's) and in the whole
    /// model.
    pub fn layer_kind(
        &self,
        index: usize,
        here: std::ops::Range<usize>,
    ) -> (&'static str, usize, usize) {
        let full = self.is_full(index);
        let count =
            |layers: std::ops::Range<usize>| layers.filter(|&i| self.is_full(i) == full).count();
        let name = if full { "attention" } else { "deltanet" };
        (name, count(here), count(0..self.model_layers))
    }

    /// Whether layer `index` is full attention (else a Gated DeltaNet).
    pub fn is_full(&self, index: usize) -> bool {
        (index + 1) % self.full_every == 0
    }

    /// The DeltaNet's query and key width, and its value width (all heads).
    fn key_dim(&self) -> usize {
        self.linear_k_heads * self.linear_k_dim
    }

    fn value_dim(&self) -> usize {
        self.linear_v_heads * self.linear_v_dim
    }

    /// The convolution's channels: queries, keys and values.
    pub(crate) fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    pub(crate) fn check(&self) {
        assert!(self.layers >= 1 && self.full_every >= 1, "{self:?}");
        assert!(
            self.heads % self.kv_heads == 0,
            "{} query heads do not group over {} key/value heads",
            self.heads,
            self.kv_heads
        );
        assert!(
            self.linear_v_heads % self.linear_k_heads == 0,
            "{} value heads do not group over {} key heads",
            self.linear_v_heads,
            self.linear_k_heads
        );
        assert!(
            self.rotary_dim % 2 == 0 && self.rotary_dim <= self.head_dim,
            "rotating {} of {} dimensions",
            self.rotary_dim,
            self.head_dim
        );
        assert!(self.conv_kernel >= 1, "{self:?}");
    }
}

pub(crate) fn linear<B: Backend>(inp: usize, out: usize, device: &B::Device) -> Linear<B> {
    LinearConfig::new(inp, out).with_bias(false).init(device)
}

/// `x rsqrt(mean(x^2) + eps)` over the last dimension, in F32.
pub(crate) fn rms<B: Backend, const D: usize>(x: Tensor<B, D>, eps: f64) -> Tensor<B, D> {
    let x = x.cast(DType::F32);
    let mean_square = (x.clone() * x.clone()).mean_dim(D - 1);
    x * mean_square.add_scalar(eps).sqrt().recip()
}

/// A zero-centred RMSNorm: `rms(x) (1 + weight)` in F32, returned in `x`'s dtype. On the card
/// one op (`burn_tt::rms_norm`, `x / sqrt(mean(x x) + eps) (1 + weight)`) where it takes the row.
#[derive(Module, Debug)]
pub struct CenteredNorm<B: Backend> {
    weight: Param<Tensor<B, 1>>,
    eps: f64,
    /// `weight` already holds `1 + weight` in F32 ([`Qwen35::prepared`]): the sum made once, the
    /// same F32 addition a step would make.
    shifted: bool,
}

impl<B: Backend> CenteredNorm<B> {
    pub(crate) fn new(width: usize, eps: f64, device: &B::Device) -> Self {
        Self {
            weight: Param::from_tensor(Tensor::zeros([width], device)),
            eps,
            shifted: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn weight(&self) -> Tensor<B, 1> {
        assert!(!self.shifted, "the weight as loaded");
        self.weight.val()
    }

    /// `1 + weight`, in F32.
    fn scale(&self) -> Tensor<B, 1> {
        let w = self.weight.val().cast(DType::F32);
        if self.shifted {
            w
        } else {
            w.add_scalar(1.0)
        }
    }

    pub(crate) fn shift(&mut self) {
        if !self.shifted {
            self.weight = Param::from_tensor(self.scale());
            self.shifted = true;
        }
    }

    pub fn forward<const D: usize>(&self, x: Tensor<B, D>) -> Tensor<B, D> {
        let dtype = x.dtype();
        let scale = self.scale();
        // Heads `[n, t, heads, d]` that are tile-aligned blocks of one buffer (a chunk's q and k
        // heads of the joined projection): normed where they lie, no copy of the view first
        // (`burn_tt::rms_norm_heads`, R1-general); a decode step's heads are not such blocks.
        if D == 4 {
            let x4 = Tensor::<B, 4>::from_primitive(x.clone().into_primitive());
            if let Some(y) = burn_tt::rms_norm_heads(&x4, &scale, self.eps) {
                return Tensor::<B, D>::from_primitive(y.into_primitive());
            }
        }
        if let Some(y) = burn_tt::rms_norm(&x, &scale, self.eps) {
            return y;
        }
        (rms(x, self.eps) * scale.unsqueeze::<D>()).cast(dtype)
    }
}

/// The DeltaNet's output norm: `rms(x) weight act(z)`, the RMS in F32, the scale in `x`'s dtype;
/// `act` is [`Qwen35Config::output_gate`].
#[derive(Module, Debug)]
pub struct GatedNorm<B: Backend> {
    weight: Param<Tensor<B, 1>>,
    /// `weight` over every head's columns, `[heads width]` ([`Qwen35::prepared`]): the norm as one
    /// grouped norm over token-major rows ([`Self::forward_grouped`]).
    weight_heads: Option<Param<Tensor<B, 1>>>,
    eps: f64,
    /// The gate is `sigmoid(z)` ([`GateActivation::Sigmoid`]) rather than `silu(z)`.
    sigmoid_gate: bool,
}

impl<B: Backend> GatedNorm<B> {
    fn new(width: usize, eps: f64, gate: GateActivation, device: &B::Device) -> Self {
        Self {
            weight: Param::from_tensor(Tensor::ones([width], device)),
            weight_heads: None,
            eps,
            sigmoid_gate: gate == GateActivation::Sigmoid,
        }
    }

    fn gate<const D: usize>(&self, z: Tensor<B, D>) -> Tensor<B, D> {
        let z = z.cast(DType::F32);
        if self.sigmoid_gate {
            sigmoid(z)
        } else {
            silu(z)
        }
    }

    fn forward(&self, x: Tensor<B, 4>, z: Tensor<B, 4>) -> Tensor<B, 4> {
        let dtype = x.dtype();
        let weight = self.weight.val();
        // On the card: the scaled norm as one op (`burn_tt::rms_norm`), then the gate as
        // `act(z) * normed`, the chain `Tt`'s fuser runs as one op.
        if dtype == DType::F32 && weight.dtype() == DType::F32 {
            if let Some(normed) = burn_tt::rms_norm(&x, &weight, self.eps) {
                return self.gate(z) * normed;
            }
        }
        let normed = rms(x, self.eps).cast(dtype) * weight.cast(dtype).unsqueeze::<4>();
        (normed.cast(DType::F32) * self.gate(z)).cast(dtype)
    }

    /// [`Self::forward`] over token-major rows `[n, t, heads width]` of `x` and `z`: on the card one
    /// grouped norm in groups of `width` (`burn_tt::rms_norm_grouped`, gamma `weight_heads`), so
    /// neither `x`, `z` nor the result is laid out by head; else the heads' norms as rows.
    /// [`Self::forward_grouped`] over heads `x` `[n, t, heads, width]` read where they lie
    /// (`burn_tt::rms_norm_heads`, gamma `weight_heads`), `z` and the result `[n, t, heads
    /// width]`; `None` where the heads are not tile-aligned blocks of one buffer.
    fn forward_heads(&self, x: Tensor<B, 4>, z: Tensor<B, 3>) -> Option<Tensor<B, 3>> {
        let [n, t, heads, width] = x.dims();
        let w = self.weight_heads.as_ref().map(Param::val)?;
        if x.dtype() != DType::F32 || w.dtype() != DType::F32 {
            return None;
        }
        let normed = burn_tt::rms_norm_heads(&x, &w, self.eps)?.reshape([n, t, heads * width]);
        Some(self.gate(z) * normed)
    }

    fn forward_grouped(&self, x: Tensor<B, 3>, z: Tensor<B, 3>, heads: usize) -> Tensor<B, 3> {
        let [n, t, cols] = x.dims();
        let width = cols / heads;
        if let Some(w) = self.weight_heads.as_ref().map(Param::val) {
            if x.dtype() == DType::F32 && w.dtype() == DType::F32 {
                if let Some(normed) = burn_tt::rms_norm_grouped(&x, &w, width, self.eps) {
                    return self.gate(z) * normed;
                }
            }
        }
        let rows = |x: Tensor<B, 3>| x.reshape([n, t, heads, width]);
        self.forward(rows(x), rows(z)).reshape([n, t, cols])
    }
}

/// Full attention with q/k norms, partial rotary embeddings and a sigmoid output gate.
#[derive(Module, Debug)]
pub struct GatedAttention<B: Backend> {
    /// `[hidden, heads 2 head_dim]`: each head's query, then its gate.
    q_proj: Option<Linear<B>>,
    k_proj: Option<Linear<B>>,
    v_proj: Option<Linear<B>>,
    /// `q|k|v` as one `[hidden, 2 q + 2 kv]` matrix, the three then `None` ([`Qwen35::prepared`]).
    qkv: Option<Linear<B>>,
    o_proj: Linear<B>,
    q_norm: CenteredNorm<B>,
    k_norm: CenteredNorm<B>,
}

/// A Gated DeltaNet: linear attention with a recurrent state per value head.
#[derive(Module, Debug)]
pub struct GatedDeltaNet<B: Backend> {
    /// `[hidden, 2 key_dim + value_dim]`: queries, keys and values, before the convolution.
    in_proj_qkv: Option<Linear<B>>,
    /// The output gate, `[hidden, value_dim]`.
    in_proj_z: Option<Linear<B>>,
    /// The write strength and the decay, one per value head.
    in_proj_b: Option<Linear<B>>,
    in_proj_a: Option<Linear<B>>,
    /// `qkv|z|b|a` as one `[hidden, conv_dim + value_dim + 2 v_heads]` matrix, the four parts then
    /// `None` ([`Qwen35::prepared`]): one product where there were four.
    in_proj: Option<Linear<B>>,
    /// The depthwise causal convolution's taps, `[conv_dim, 1, conv_kernel]` (no bias).
    conv1d: Param<Tensor<B, 3>>,
    /// The taps as rows, `[1, conv_kernel, conv_dim]` ([`Qwen35::prepared`]).
    taps: Option<Param<Tensor<B, 3>>>,
    /// The decay's rate and bias per value head (`A_log`, `dt_bias`).
    a_log: Param<Tensor<B, 1>>,
    dt_bias: Param<Tensor<B, 1>>,
    /// `-exp(A_log)` in F32 ([`Qwen35::prepared`]): the same bits as each step's `exp` then the
    /// product's negation.
    neg_rate: Option<Param<Tensor<B, 1>>>,
    /// The scales that make an RMS norm over `k_dim` (with `eps / k_dim`) the L2 norm the queries
    /// and keys take, `1 / k_dim` and `k_dim^-0.5` ([`Qwen35::prepared`]): one op on the card.
    q_scale: Option<Param<Tensor<B, 1>>>,
    k_scale: Option<Param<Tensor<B, 1>>>,
    /// The same scales over every key head's columns, `[key_dim]` ([`Qwen35::prepared`]): the
    /// norm as one grouped norm over the projection's token-major rows, in groups of `k_dim`
    /// (`burn_tt::rms_norm_grouped`), where a norm over `k_dim` lays the heads out as rows.
    q_scale_heads: Option<Param<Tensor<B, 1>>>,
    k_scale_heads: Option<Param<Tensor<B, 1>>>,
    norm: GatedNorm<B>,
    out_proj: Linear<B>,
}

#[derive(Module, Debug)]
pub struct Mlp<B: Backend> {
    gate_proj: Option<Linear<B>>,
    up_proj: Option<Linear<B>>,
    down_proj: Linear<B>,
    /// `gate|up` as one `[hidden, 2 ff]` matrix, the two then `None` ([`Qwen35::prepared`]).
    gate_up: Option<Linear<B>>,
}

/// One decoder layer: exactly one of `linear_attn` and `self_attn` is present
/// ([`Qwen35Config::is_full`]).
#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    input_layernorm: CenteredNorm<B>,
    linear_attn: Option<GatedDeltaNet<B>>,
    self_attn: Option<GatedAttention<B>>,
    post_attention_layernorm: CenteredNorm<B>,
    mlp: Mlp<B>,
}

/// What one layer keeps between steps.
#[derive(Clone, Debug)]
pub enum LayerState<B: Backend> {
    /// Full attention: keys and values, `[1, kv_heads, max_len, head_dim]`, filled front to back.
    Attention { k: Tensor<B, 4>, v: Tensor<B, 4> },
    /// A DeltaNet: the convolution's last `conv_kernel - 1` inputs, `[1, conv_kernel - 1,
    /// conv_dim]` (zeros before the first token), and the recurrent state, `[1, v_heads, k_dim,
    /// v_dim]`, F32.
    Recurrent { conv: Tensor<B, 3>, s: Tensor<B, 4> },
}

/// The state of every layer after the positions a model has seen.
pub struct State<B: Backend> {
    layers: Vec<LayerState<B>>,
    len: usize,
    max_len: usize,
}

impl<B: Backend> State<B> {
    /// Positions already seen.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn layers(&self) -> &[LayerState<B>] {
        &self.layers
    }
}

impl<B: Backend> GatedAttention<B> {
    pub(crate) fn new(cfg: &Qwen35Config, device: &B::Device) -> Self {
        let (h, q, kv) = (
            cfg.hidden,
            cfg.heads * cfg.head_dim,
            cfg.kv_heads * cfg.head_dim,
        );
        Self {
            q_proj: Some(linear(h, 2 * q, device)),
            k_proj: Some(linear(h, kv, device)),
            v_proj: Some(linear(h, kv, device)),
            qkv: None,
            o_proj: linear(q, h, device),
            q_norm: CenteredNorm::new(cfg.head_dim, cfg.eps, device),
            k_norm: CenteredNorm::new(cfg.head_dim, cfg.eps, device),
        }
    }

    /// The queries with their gates, the keys and the values of `x`.
    fn project_in(&self, cfg: &Qwen35Config, x: Tensor<B, 3>) -> [Tensor<B, 3>; 3] {
        match (&self.qkv, &self.q_proj, &self.k_proj, &self.v_proj) {
            (Some(w), ..) => {
                let (q, kv) = (2 * cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
                split_columns(project(x, w), [0, q, q + kv])
            }
            (None, Some(q), Some(k), Some(v)) => {
                [project(x.clone(), q), project(x.clone(), k), project(x, v)]
            }
            _ => unreachable!("the attention's products, fused or apart"),
        }
    }

    /// The q/k norms' `1 + weight` made once, and `q|k|v` as one product ([`Qwen35::prepared`]).
    pub(crate) fn prepare(&mut self) {
        self.q_norm.shift();
        self.k_norm.shift();
        self.fuse();
    }

    fn fuse(&mut self) {
        if let (Some(q), Some(k), Some(v)) =
            (self.q_proj.take(), self.k_proj.take(), self.v_proj.take())
        {
            self.qkv = Some(concat(&[q, k, v]));
        }
    }

    /// `x` (`[1, t, heads, head_dim]`, transposed to `[1, heads, t, head_dim]`) with its first
    /// `rotary_dim` dimensions rotated.
    fn rotate(cfg: &Qwen35Config, x: Tensor<B, 4>, rope: &Rope<B>) -> Tensor<B, 4> {
        let [n, h, t, d] = x.dims();
        if cfg.rotary_dim == d {
            return rope.apply(x);
        }
        let rotated = rope.apply(x.clone().slice([0..n, 0..h, 0..t, 0..cfg.rotary_dim]));
        let passed = x.slice([0..n, 0..h, 0..t, cfg.rotary_dim..d]);
        Tensor::cat(vec![rotated, passed], 3)
    }

    /// The mixer's output `[1, t, hidden]` for the normed `x`, the step's keys and values written
    /// into `k`/`v` at `start..start + t`. With `unselected` (`[t, start + t]`, a sparse attention's
    /// keys a query leaves out, Qwen4's QSA), each query also skips those, its other keys summed
    /// in position order as the dense attention sums them.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        rope: &Rope<B>,
        start: usize,
        k_cache: &mut Tensor<B, 4>,
        v_cache: &mut Tensor<B, 4>,
        unselected: Option<Tensor<B, 2, Bool>>,
    ) -> Tensor<B, 3> {
        let [n, t, _] = x.dims();
        let (heads, kv_heads, d) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
        let [qg, k, v] = self.project_in(cfg, x);
        let qg = qg.reshape([n, t, heads, 2 * d]);
        let q = qg.clone().slice([0..n, 0..t, 0..heads, 0..d]);
        let gate = qg
            .slice([0..n, 0..t, 0..heads, d..2 * d])
            .reshape([n, t, heads * d]);
        let k = k.reshape([n, t, kv_heads, d]);
        let v = v.reshape([n, t, kv_heads, d]);
        let q = Self::rotate(cfg, self.q_norm.forward(q).swap_dims(1, 2), rope);
        let k = Self::rotate(cfg, self.k_norm.forward(k).swap_dims(1, 2), rope);
        let v = v.swap_dims(1, 2);

        let total = start + t;
        *k_cache = k_cache
            .clone()
            .slice_assign([0..n, 0..kv_heads, start..total, 0..d], k);
        *v_cache = v_cache
            .clone()
            .slice_assign([0..n, 0..kv_heads, start..total, 0..d], v);
        let groups = heads / kv_heads;
        let keys = repeat_kv(
            k_cache.clone().slice([0..n, 0..kv_heads, 0..total, 0..d]),
            groups,
        );
        let values = repeat_kv(
            v_cache.clone().slice([0..n, 0..kv_heads, 0..total, 0..d]),
            groups,
        );
        // A prompt attends causally to itself; one new token attends to everything cached.
        let device = q.device();
        let (mask, is_causal) = match unselected {
            None => (None, t > 1),
            Some(skip) => {
                // Query `i` (position `start + i`) skips every later key, and those it leaves out.
                let later = Tensor::<B, 1, Int>::arange(0..total as i64, &device)
                    .reshape([1, total])
                    .expand([t, total])
                    .greater(
                        Tensor::<B, 1, Int>::arange(start as i64..total as i64, &device)
                            .reshape([t, 1])
                            .expand([t, total]),
                    );
                (Some(later.bool_or(skip).reshape([1, 1, t, total])), false)
            }
        };
        let out = attention(
            q,
            keys,
            values,
            mask,
            None,
            AttentionModuleOptions {
                scale: None,
                softcap: None,
                is_causal,
            },
        );
        let context = out.swap_dims(1, 2).reshape([n, t, heads * d]);
        project(context * sigmoid(gate), &self.o_proj)
    }

    /// The layer's new keys and values with the projections `k` and `v` (`[n, t, kv_heads d]`)
    /// written: in the cache's dtype, rounded once here, after RoPE, where the cache is narrower than
    /// the stream (a BF16 cache, `Qwen35::for_inference`).
    fn written(
        &self,
        cfg: &Qwen35Config,
        [k, v]: [Tensor<B, 3>; 2],
        rope: &Rope<B>,
        [cache_k, cache_v]: [Tensor<B, 4>; 2],
        write: &FixedWrite<B>,
    ) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let [n, t, _] = k.dims();
        let k = k.reshape([n, t, cfg.kv_heads, cfg.head_dim]);
        let v = v.reshape([n, t, cfg.kv_heads, cfg.head_dim]);
        let kv_dtype = cache_k.dtype();
        let in_cache = |t: Tensor<B, 4>| match t.dtype() == kv_dtype {
            true => t,
            false => t.cast(kv_dtype),
        };
        let k = Self::rotate(cfg, self.k_norm.forward(k).swap_dims(1, 2), rope);
        let (k, v) = (in_cache(k), in_cache(v.swap_dims(1, 2)));
        (write.write(cache_k, k), write.write(cache_v, v))
    }

    /// [`Self::forward_fixed`]'s keys and values without its output.
    pub(crate) fn keys_fixed(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        rope: &Rope<B>,
        cache_k: Tensor<B, 4>,
        cache_v: Tensor<B, 4>,
        write: &FixedWrite<B>,
    ) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let [_, k, v] = self.project_in(cfg, x);
        self.written(cfg, [k, v], rope, [cache_k, cache_v], write)
    }

    /// [`Self::forward`] over a [`FixedCache`] layer (`cache_k`, `cache_v`, as it stores them):
    /// the keys and values written where `write` says, each query attending to the positions
    /// `reads` says, with each group of query heads folded into the rows, as
    /// `crate::llama::Layer::forward` does. The output and the layer's new keys and values.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_fixed(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        rope: &Rope<B>,
        cache_k: Tensor<B, 4>,
        cache_v: Tensor<B, 4>,
        write: &FixedWrite<B>,
        reads: Reads<'_, B>,
        online: bool,
    ) -> (Tensor<B, 3>, Tensor<B, 4>, Tensor<B, 4>) {
        let [n, t, _] = x.dims();
        let (heads, kv_heads, d) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
        let groups = heads / kv_heads;
        let [qg, k, v] = self.project_in(cfg, x);
        let qg = qg.reshape([n, t, heads, 2 * d]);
        let q = qg.clone().slice([0..n, 0..t, 0..heads, 0..d]);
        let gate = qg
            .slice([0..n, 0..t, 0..heads, d..2 * d])
            .reshape([n, t, heads * d]);
        let q = Self::rotate(cfg, self.q_norm.forward(q).swap_dims(1, 2), rope);
        let (new_k, new_v) = self.written(cfg, [k, v], rope, [cache_k, cache_v], write);
        let q = q.reshape([n, kv_heads, groups * t, d]);
        let out_of = |out: Tensor<B, 4>, gate: Tensor<B, 3>| {
            let context = out
                .reshape([n, heads, t, d])
                .swap_dims(1, 2)
                .reshape([n, t, heads * d]);
            project(context * sigmoid(gate), &self.o_proj)
        };
        let one;
        let (keys, values, mask) = match &reads {
            Reads::Prefix(mask) => (
                write.attended(new_k.clone()),
                write.attended(new_v.clone()),
                *mask,
            ),
            // The written cache's rows: a query's own block holds its own keys.
            Reads::Chosen(chosen, ids) if t == 1 => {
                one = chosen.skip();
                (
                    chosen.gather(write.layout(), new_k.clone(), ids),
                    chosen.gather(write.layout(), new_v.clone(), ids),
                    &one,
                )
            }
            Reads::Chosen(chosen, ids) if t <= BY_ROW => {
                let out = chosen.attend_by_row(write.layout(), q, [&new_k, &new_v], ids);
                return (out_of(out, gate), new_k, new_v);
            }
            Reads::Chosen(chosen, ids) => {
                let kv = [new_k.clone(), new_v.clone()];
                let scale = (d as f64).powf(-0.5);
                let out = burn_tt::attention_chosen(q, kv, ids, chosen.skips(), scale);
                return (out_of(out, gate), new_k, new_v);
            }
        };
        // `online`: a chunk's rows (whole tile rows a head) as one op on the card, its key blocks
        // combined as they come (`burn_tt::attention_online`, the performance contract; the cache
        // read as it lies). `None` (another backend, the reference contract, a shape it refuses, by
        // name) composes.
        let len = keys.dims()[2];
        let fast = (online && t >= ONLINE_ROWS && t % 32 == 0)
            .then(|| {
                let block = crate::attention_sinks::flash_block(len);
                let scale = (d as f64).powf(-0.5);
                burn_tt::attention_online(&q, &keys, &values, mask, scale, block, t)
            })
            .flatten();
        let out = fast.unwrap_or_else(|| {
            // The mask over every folded row: a query head's `t` rows each, the same for each head.
            let mask = match mask.dims()[2] {
                rows if rows == t && groups > 1 && t > 1 => mask.clone().repeat_dim(2, groups),
                _ => mask.clone(),
            };
            crate::chosen_keys::composed(q, keys, values, mask)
        });
        (out_of(out, gate), new_k, new_v)
    }
}

/// What of a layer's written cache a fixed-shape pass's queries attend to.
pub(crate) enum Reads<'a, B: Backend> {
    /// The positions the write reads but those the mask (`[1, 1, groups t, len]`, or
    /// `[1, 1, 1, len]` for one token) sets.
    Prefix(&'a Tensor<B, 4, Bool>),
    /// Each query's chosen blocks, by their ids ([`ChosenKeys::choose`]): a step's one query's
    /// gathered, a chunk's each read by the attention itself (`burn_tt::attention_chosen`, a cache
    /// laid by block).
    Chosen(&'a ChosenKeys<B>, Tensor<B, 2, Int>),
}

/// The fewest chunk rows a head [`GatedAttention::forward_fixed`] runs as the online attention
/// (`burn_tt::attention_online`): its chains, a key/value head's tile row of positions for two query
/// heads each, are `kv t / 32 groups / 2`, at Qwen4's heads `t / 4`: 128 at 512 rows, about the
/// grid's units. Fewer leave units idle while each chain walks every block (the screen measured
/// 1,024 rows, 256 chains: 16.66 ms against composed 19.72, `1797882482`); a shorter chunk composes.
pub(crate) const ONLINE_ROWS: usize = 512;

/// `softplus(x) = log(1 + exp(x))`, and `x` itself above 20, as `torch.nn.functional.softplus`
/// computes it (its default threshold).
fn softplus<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    let above = x.clone().greater_elem(20.0);
    x.clone().exp().log1p().mask_where(above, x)
}

/// `x rsqrt(sum(x^2) + 1e-6)` over the last dimension (F32 in, F32 out).
fn l2norm<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    let sum_square = (x.clone() * x.clone()).sum_dim(D - 1);
    x * sum_square.add_scalar(1e-6).sqrt().recip()
}

impl<B: Backend> GatedDeltaNet<B> {
    pub(crate) fn new(cfg: &Qwen35Config, device: &B::Device) -> Self {
        let (h, vh) = (cfg.hidden, cfg.linear_v_heads);
        Self {
            in_proj_qkv: Some(linear(h, cfg.conv_dim(), device)),
            in_proj_z: Some(linear(h, cfg.value_dim(), device)),
            in_proj_b: Some(linear(h, vh, device)),
            in_proj_a: Some(linear(h, vh, device)),
            in_proj: None,
            taps: None,
            neg_rate: None,
            q_scale: None,
            k_scale: None,
            q_scale_heads: None,
            k_scale_heads: None,
            // As PyTorch initialises them: `Conv1d`'s uniform bound for `conv_kernel` inputs a
            // channel, and `A` uniform in `[0.01, 16]` (here its logarithm).
            conv1d: Param::from_tensor(Tensor::random(
                [cfg.conv_dim(), 1, cfg.conv_kernel],
                Distribution::Uniform(
                    -(cfg.conv_kernel as f64).powf(-0.5),
                    (cfg.conv_kernel as f64).powf(-0.5),
                ),
                device,
            )),
            a_log: Param::from_tensor(Tensor::random(
                [vh],
                Distribution::Uniform(0.01f64.ln(), 16f64.ln()),
                device,
            )),
            dt_bias: Param::from_tensor(Tensor::ones([vh], device)),
            norm: GatedNorm::new(cfg.linear_v_dim, cfg.eps, cfg.output_gate, device),
            out_proj: linear(cfg.value_dim(), h, device),
        }
    }

    /// The depthwise causal convolution of `x` (`[1, t, conv_dim]`) after the `conv_kernel - 1`
    /// inputs in `state`, then SiLU; `state` becomes what `after` says.
    fn convolve(
        &self,
        x: Tensor<B, 3>,
        state: &mut Tensor<B, 3>,
        after: &After<B>,
    ) -> Tensor<B, 3> {
        crate::short_conv::silu(x, state, self.taps(), after)
    }

    /// The taps as rows, `[1, conv_kernel, conv_dim]`.
    fn taps(&self) -> Tensor<B, 3> {
        match &self.taps {
            Some(taps) => taps.val(),
            None => {
                let taps = self.conv1d.val();
                let [c, _, kernel] = taps.dims();
                taps.reshape([c, kernel])
                    .swap_dims(0, 1)
                    .reshape([1, kernel, c])
            }
        }
    }

    /// The products of `x` (`[1, t, hidden]`): the convolution's inputs, the output gate, the
    /// write strength's and the decay's logits.
    fn project_in(&self, cfg: &Qwen35Config, x: Tensor<B, 3>) -> [Tensor<B, 3>; 4] {
        fn part<B: Backend>(p: &Option<Linear<B>>) -> &Linear<B> {
            p.as_ref().expect("the in-projections, fused or apart")
        }
        match &self.in_proj {
            Some(w) => {
                let (c, v) = (cfg.conv_dim(), cfg.value_dim());
                let vh = cfg.linear_v_heads;
                split_columns(project(x, w), [0, c, c + v, c + v + vh])
            }
            None => [
                project(x.clone(), part(&self.in_proj_qkv)),
                project(x.clone(), part(&self.in_proj_z)),
                project(x.clone(), part(&self.in_proj_b)),
                project(x, part(&self.in_proj_a)),
            ],
        }
    }

    /// `x` (`[1, t, heads, k_dim]`, F32) L2-normed over `k_dim` and times `scale`: one op on the
    /// card where `gamma` (`scale / k_dim^0.5` as a row) is made (an RMS norm with `1e-6 / k_dim`),
    /// else the composition.
    fn unit(x: Tensor<B, 4>, gamma: &Option<Param<Tensor<B, 1>>>, scale: f64) -> Tensor<B, 4> {
        let width = x.dims()[3];
        if let Some(gamma) = gamma {
            if let Some(y) = burn_tt::rms_norm(&x, &gamma.val(), 1e-6 / width as f64) {
                return y;
            }
        }
        let y = l2norm(x);
        if scale == 1.0 {
            y
        } else {
            y.mul_scalar(scale)
        }
    }

    /// For gates: a DeltaNet of `cfg` with random weights, prepared as a loaded model's is (its
    /// in-projections fused, the grouped norms' scales made), every parameter made: a clone is
    /// then the same layer (a random parameter not yet read is made when first read, a clone's
    /// apart).
    #[doc(hidden)]
    pub fn random_prepared(cfg: &Qwen35Config, device: &B::Device) -> Self {
        struct Made;
        impl<B: Backend> ModuleMapper<B> for Made {
            fn map_float<const D: usize>(
                &mut self,
                param: Param<Tensor<B, D>>,
            ) -> Param<Tensor<B, D>> {
                Param::from_tensor(param.val())
            }
        }
        let mut net = Self::new(cfg, device);
        net.prepare(cfg);
        net.map(&mut Made)
    }

    /// For gates: this DeltaNet without the grouped norms' scales, so its q/k norms and its gated
    /// norm run per head, the heads as rows (the token-major path the grouped norms replaced).
    #[doc(hidden)]
    pub fn heads_as_rows(mut self) -> Self {
        self.q_scale_heads = None;
        self.k_scale_heads = None;
        self.norm.weight_heads = None;
        self
    }

    /// For gates: the forward pass of a chunk `x` (`[1, t, hidden]`) with the chunkwise rule,
    /// from the convolution inputs `conv` (`[1, conv_kernel - 1, conv_dim]`) and the state `s`
    /// (`[1, v_heads, k_dim, v_dim]`), both advanced; the rows from `fed` on are a fixed chunk's
    /// padding (decay 1, write 0; the convolution keeps the inputs that end at row `fed - 1`).
    #[doc(hidden)]
    pub fn chunk_for_gate(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        conv: &mut Tensor<B, 3>,
        s: &mut Tensor<B, 4>,
        fed: usize,
    ) -> Tensor<B, 3> {
        let [_, t, _] = x.dims();
        assert!(fed >= 1 && fed <= t, "{fed} rows fed of {t}");
        let device = x.device();
        let padding = (fed < t).then(|| Padding {
            rows: Tensor::<B, 1, Int>::arange(0..t as i64, &device)
                .greater_elem(fed as i64 - 1)
                .reshape([1, t, 1])
                .expand([1, t, cfg.linear_v_heads]),
            conv_rows: burn_tt::WindowRows::new(
                Tensor::<B, 1, Int>::arange(0..(cfg.conv_kernel - 1) as i64, &device)
                    .add_scalar(fed as i64),
            ),
        });
        self.forward(cfg, x, conv, s, padding.as_ref(), true)
    }

    /// The constants a step would otherwise make again ([`Qwen35::prepared`]).
    pub(crate) fn prepare(&mut self, cfg: &Qwen35Config) {
        if let (Some(qkv), Some(z), Some(b), Some(a)) = (
            self.in_proj_qkv.take(),
            self.in_proj_z.take(),
            self.in_proj_b.take(),
            self.in_proj_a.take(),
        ) {
            self.in_proj = Some(concat(&[qkv, z, b, a]));
        }
        if self.taps.is_none() {
            self.taps = Some(Param::from_tensor(self.taps()));
        }
        if self.neg_rate.is_none() {
            let rate = self.a_log.val().cast(DType::F32).exp().neg();
            self.neg_rate = Some(Param::from_tensor(rate));
        }
        let kd = cfg.linear_k_dim;
        let device = self.a_log.val().device();
        let row = |n: usize, v: f64| Param::from_tensor(Tensor::full([n], v, &device));
        let (q, k) = (1.0 / kd as f64, (kd as f64).powf(-0.5));
        if self.q_scale.is_none() {
            self.q_scale = Some(row(kd, q));
            self.k_scale = Some(row(kd, k));
        }
        if self.q_scale_heads.is_none() {
            let key_dim = cfg.key_dim();
            self.q_scale_heads = Some(row(key_dim, q));
            self.k_scale_heads = Some(row(key_dim, k));
        }
        if self.norm.weight_heads.is_none() {
            let (vh, vd) = (cfg.linear_v_heads, cfg.linear_v_dim);
            let w = self.norm.weight.val().unsqueeze::<2>().repeat_dim(0, vh);
            self.norm.weight_heads = Some(Param::from_tensor(w.reshape([vh * vd])));
        }
    }

    /// The mixer's output `[1, t, hidden]` for the normed `x`, the convolution's inputs and the
    /// recurrent state carried in `conv` and `s`.
    /// A chunk's padding rows (`padding`) leave `conv` and `s` as the prompt's last row left them:
    /// their decay is 1 and their write strength 0, so the recurrence carries the state through
    /// them unchanged, and the convolution keeps the inputs that end at the prompt's last token.
    /// `blocks`: from [`DELTA_BLOCK_ROWS`] rows, the rule chunkwise ([`delta_rule_blocks`]: the
    /// performance contract's prefill), else a token at a time.
    pub(crate) fn forward(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        conv: &mut Tensor<B, 3>,
        s: &mut Tensor<B, 4>,
        padding: Option<&Padding<B>>,
        blocks: bool,
    ) -> Tensor<B, 3> {
        let rows = padding.map_or(Rows::Tokens, Rows::Padded);
        self.pass(cfg, x, conv, s, rows, blocks).0
    }

    /// [`Self::forward`] of tokens that may yet be refused: `conv` and `s` are left as they are
    /// (never written over, on the card either), and what the tokens would do to them is
    /// returned, `[1, t, held_width]`, for [`Self::settle`].
    pub(crate) fn forward_held(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        conv: &Tensor<B, 3>,
        s: &Tensor<B, 4>,
        blocks: bool,
    ) -> (Tensor<B, 3>, Tensor<B, 3>) {
        let (mut conv, mut s) = (conv.clone(), s.clone());
        let (y, held) = self.pass(cfg, x, &mut conv, &mut s, Rows::Held, blocks);
        (y, held.expect("a held pass's updates"))
    }

    /// The columns of a held token ([`Self::forward_held`]): its convolution inputs, key, value,
    /// log decay and write strength.
    pub(crate) fn held_width(cfg: &Qwen35Config) -> usize {
        cfg.conv_dim() + cfg.key_dim() + cfg.value_dim() + 2 * cfg.linear_v_heads
    }

    /// `conv` and `s` past the first tokens of `held` ([`Self::forward_held`]), the others given as
    /// padding in `refused`: their decay is 1 and their write strength 0.
    pub(crate) fn settle(
        &self,
        cfg: &Qwen35Config,
        held: Tensor<B, 3>,
        refused: &Padding<B>,
        conv: &mut Tensor<B, 3>,
        s: &mut Tensor<B, 4>,
        blocks: bool,
    ) {
        let [n, t, _] = held.dims();
        let (c, kw, vw) = (cfg.conv_dim(), cfg.key_dim(), cfg.value_dim());
        let vh = cfg.linear_v_heads;
        let at = [0, c, c + kw, c + kw + vw, c + kw + vw + vh];
        let [x, k, v, g, beta] = split_columns(held, at);
        let inputs = x.cast(conv.dtype());
        After::Ending(refused.conv_rows.clone()).advance(conv, inputs);
        let g = g.mask_fill(refused.rows.clone(), 0.0);
        let beta = beta.mask_fill(refused.rows.clone(), 0.0);
        // The rule's outputs are not read, so any queries do.
        if blocks && n == 1 {
            if let Some((_, next)) = burn_tt::delta_wy_raw(s, &k, &k, &v, &g, &beta) {
                *s = next;
                return;
            }
        }
        let k = k.reshape([n, t, cfg.linear_k_heads, cfg.linear_k_dim]);
        let v = v.reshape([n, t, vh, cfg.linear_v_dim]);
        let decay = g.exp().mask_fill(refused.rows.clone(), 1.0);
        match burn_tt::delta_rule(s, &k, &k, &v, &decay, &beta) {
            Some((_, next)) => *s = next,
            None => {
                delta_rule_composed(s, k.clone(), k, v, decay, beta);
            }
        }
    }

    /// [`Self::forward`] and [`Self::forward_held`]: the output, and a held pass's updates.
    fn pass(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        conv: &mut Tensor<B, 3>,
        s: &mut Tensor<B, 4>,
        rows: Rows<'_, B>,
        blocks: bool,
    ) -> (Tensor<B, 3>, Option<Tensor<B, 3>>) {
        let padding = match rows {
            Rows::Padded(p) => Some(p),
            Rows::Tokens | Rows::Held => None,
        };
        let holds = matches!(rows, Rows::Held);
        let [n, t, _] = x.dims();
        let stream = x.dtype();
        let (kh, kd, vh, vd) = (
            cfg.linear_k_heads,
            cfg.linear_k_dim,
            cfg.linear_v_heads,
            cfg.linear_v_dim,
        );
        let (key_dim, value_dim) = (cfg.key_dim(), cfg.value_dim());
        // The model's sections (`burn_tt::profile::section`, `TT_SECTIONS=1`; nothing otherwise).
        let dev = x.device();
        let section = |name| burn_tt::profile::section::<B>(&dev, name);
        let in_section = section("deltanet.in");
        let [qkv, z, b, a] = self.project_in(cfg, x);
        drop(in_section);
        let conv_section = section("deltanet.conv");
        let after = match rows {
            Rows::Tokens => After::Advanced,
            Rows::Padded(p) => After::Ending(p.conv_rows.clone()),
            Rows::Held => After::Inputs,
        };
        let mixed = self.convolve(qkv, conv, &after);
        drop(conv_section);
        let prep = section("deltanet.prep");
        let beta = sigmoid(b).cast(DType::F32);
        let a = a.cast(DType::F32);
        let neg_rate = match &self.neg_rate {
            Some(r) => r.val(),
            None => self.a_log.val().cast(DType::F32).exp().neg(),
        }
        .unsqueeze::<3>();
        let bias = self.dt_bias.val().cast(DType::F32).unsqueeze::<3>();
        // The decay, in log space, `[1, t, v_heads]`: `-(exp(A_log) softplus)`, the negation on
        // the rate (the same bits).
        let g = neg_rate * softplus(a + bias);
        // Per token and head, `[1, t, v_heads]`: the decay factor and the write strength, a
        // padding row's 1 and 0 (exact: `s 1 = s`, and the update it adds is zeros). The chunkwise
        // rule takes the log decay, a padding row's 0 (its decay `exp(0)`, its update zeros all
        // the same).
        let chunkwise = blocks && n * t >= DELTA_BLOCK_ROWS;
        let log_decay = |g: Tensor<B, 3>| match padding {
            Some(p) => g.mask_fill(p.rows.clone(), 0.0),
            None => g,
        };
        let beta = match padding {
            Some(p) => beta.mask_fill(p.rows.clone(), 0.0),
            None => beta,
        };

        let split = |from: usize, to: usize, heads: usize, width: usize| {
            mixed
                .clone()
                .slice([0..n, 0..t, from..to])
                .reshape([n, t, heads, width])
                .cast(DType::F32)
        };
        // The queries and keys L2-normed per head: one grouped norm over the projection's rows as
        // they lie, so each head stays a run of whole tile columns of its token's row (the rule's
        // head-major blocks are then whole tiles), else [`Self::unit`] over each head's `k_dim`.
        type Scale<B> = Option<Param<Tensor<B, 1>>>;
        let normed_flat = |from: usize, gamma: &Scale<B>, heads: &Scale<B>, scale: f64| {
            let x = mixed
                .clone()
                .slice([0..n, 0..t, from..from + key_dim])
                .cast(DType::F32);
            if let Some(y) = heads
                .as_ref()
                .and_then(|w| burn_tt::rms_norm_grouped(&x, &w.val(), kd, 1e-6 / kd as f64))
            {
                return y;
            }
            Self::unit(x.reshape([n, t, kh, kd]), gamma, scale).reshape([n, t, key_dim])
        };
        let q_flat = normed_flat(
            0,
            &self.q_scale,
            &self.q_scale_heads,
            (kd as f64).powf(-0.5),
        );
        let k_flat = normed_flat(key_dim, &self.k_scale, &self.k_scale_heads, 1.0);
        let v_flat = mixed
            .clone()
            .slice([0..n, 0..t, 2 * key_dim..2 * key_dim + value_dim])
            .cast(DType::F32);
        let held = holds.then(|| {
            let inputs = conv.clone().cast(DType::F32);
            let of = [
                inputs,
                k_flat.clone(),
                v_flat.clone(),
                g.clone(),
                beta.clone(),
            ];
            Tensor::cat(of.to_vec(), 2)
        });
        drop(prep);
        let rule = section("deltanet.rule");
        // Under `blocks`, one sequence's rows go through the fused raw WY block op, which takes any
        // number of them (a decode step's row alone too: 0.10 ms a layer against the token-at-a-time
        // op's 0.24, Qwen4 on card 1): no `wy_wide` intermediates, a token-major output fed straight
        // into the grouped norm. Where it does not run, `delta_rule_blocks` or the token-at-a-time op.
        let raw_out = if blocks && n == 1 {
            let g = log_decay(g.clone());
            match holds {
                true => burn_tt::delta_wy_raw_from(s, &q_flat, &k_flat, &v_flat, &g, &beta),
                false => burn_tt::delta_wy_raw(s, &q_flat, &k_flat, &v_flat, &g, &beta).map(
                    |(out, next)| {
                        *s = next;
                        out
                    },
                ),
            }
        } else {
            None
        };
        if let Some(out_tok) = raw_out {
            drop(rule);
            let _out = section("deltanet.out");
            let out = self.norm.forward_grouped(out_tok.cast(stream), z, vh);
            return (project(out, &self.out_proj), held);
        }
        let q = q_flat.reshape([n, t, kh, kd]);
        let k = k_flat.reshape([n, t, kh, kd]);
        let v = split(2 * key_dim, 2 * key_dim + value_dim, vh, vd);
        let out = if holds {
            // The other forms write the next state over `s` where a capture owns it.
            delta_rule_composed(s, q, k, v, g.exp(), beta)
        } else if chunkwise {
            delta_rule_blocks(s, q, k, v, log_decay(g), beta)
        } else {
            let decay = match padding {
                Some(p) => g.exp().mask_fill(p.rows.clone(), 1.0),
                None => g.exp(),
            };
            match burn_tt::delta_rule(s, &q, &k, &v, &decay, &beta) {
                Some((out, next)) => {
                    *s = next;
                    out
                }
                None => delta_rule_composed(s, q, k, v, decay, beta),
            }
        };
        drop(rule);
        let _out = section("deltanet.out");
        // From a tile row of tokens (a prompt chunk): token-major again, `[n, t, value_dim]`, each
        // tile one tile of the rule's head-major output (a head is whole tile columns of its
        // token's row), one copy of whole tiles; the gated norm then runs over those rows as they
        // lie, as `z` lies. Under it (a decode step) the heads as rows, `[n, t, vh, vd]`: one
        // token's 32 heads fill a tile row, where its one row would be 1/32 of each of
        // `value_dim / 32` tiles (+0.27 ms a four-layer step on the card).
        let out = if t >= GROUPED_NORM_ROWS {
            // The rule's head-major heads normed where they lie (`burn_tt::rms_norm_heads`,
            // R1-general: no token-major copy first), else that copy and the grouped norm.
            let heads = (out.dtype() == stream)
                .then(|| self.norm.forward_heads(out.clone(), z.clone()))
                .flatten();
            match heads {
                Some(y) => y,
                None => {
                    let out = out.reshape([n, t, value_dim]);
                    self.norm.forward_grouped(out.cast(stream), z, vh)
                }
            }
        } else {
            let z = z.reshape([n, t, vh, vd]);
            self.norm
                .forward(out.cast(stream), z)
                .reshape([n, t, value_dim])
        };
        (project(out, &self.out_proj), held)
    }
}

/// The Gated DeltaNet's delta rule composed of Burn ops, token after token: for each token and
/// value head `h` (its key head `h / (vh / kh)`), `S = S decay`, `d = (v - k S) beta`,
/// `S = S + k^T d`, `o = q S`. `s` is `[n, vh, kd, vd]` and advanced past the tokens, `q` and `k`
/// `[n, t, kh, kd]` (the key heads), `v` `[n, t, vh, vd]`, `decay` and `beta` `[n, t, vh]`. The
/// outputs `[n, t, vh, vd]`. What `burn_tt::delta_rule` computes as one op, bit for bit, and its
/// gate's reference (`step325_delta_rule`).
pub fn delta_rule_composed<B: Backend>(
    s: &mut Tensor<B, 4>,
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    decay: Tensor<B, 3>,
    beta: Tensor<B, 3>,
) -> Tensor<B, 4> {
    let [n, t, kh, kd] = q.dims();
    let [_, vh, _, vd] = s.dims();
    // Each key head repeated for its value heads, `repeat_interleave` order.
    let groups = vh / kh;
    let widen = |x: Tensor<B, 4>| {
        if groups == 1 {
            x
        } else {
            x.reshape([n, t, kh, 1, kd])
                .repeat_dim(3, groups)
                .reshape([n, t, vh, kd])
        }
    };
    let (q, k) = (widen(q), widen(k));
    // `[1, v_heads, t, width]`, and the per-token scalars `[1, v_heads, t, 1]`.
    let (q, k, v) = (q.swap_dims(1, 2), k.swap_dims(1, 2), v.swap_dims(1, 2));
    // Each token's decay as a column of the state's `[v_heads k_dim, v_dim]` matrix, `[1, t,
    // v_heads, k_dim]`: the card multiplies the state by a column where it lies, where a
    // scalar a head would first be expanded to the state's whole size.
    let decay = decay.unsqueeze_dim::<4>(3).expand([n, t, vh, kd]);
    let beta = beta.swap_dims(1, 2).unsqueeze_dim::<4>(3);

    let mut outs = Vec::with_capacity(t);
    for i in 0..t {
        let row =
            |x: &Tensor<B, 4>, width: usize| x.clone().slice([0..n, 0..vh, i..i + 1, 0..width]);
        let (q_i, k_i, v_i) = (row(&q, kd), row(&k, kd), row(&v, vd));
        let decay_i = decay
            .clone()
            .slice([0..n, i..i + 1, 0..vh, 0..kd])
            .reshape([n, vh, kd, 1]);
        let state = s.clone() * decay_i;
        // What the state already predicts for this key, and the correction written for it
        // (the key as a column: `k^T`, the same values).
        let predicted = k_i.clone().matmul(state.clone());
        let delta = (v_i - predicted) * row(&beta, 1);
        let state = state + k_i.reshape([n, vh, kd, 1]).matmul(delta);
        outs.push(q_i.matmul(state.clone()));
        *s = state;
    }
    Tensor::cat(outs, 2).swap_dims(1, 2)
}

/// The delta rule of [`delta_rule_composed`] computed a block of up to `block` tokens at a time
/// (the chunkwise, WY form: `torch_chunk_gated_delta_rule`, flash-linear-attention's, and
/// `ttnn.transformer.chunk_gated_delta_rule`'s): the same function, its sums taken in another
/// order, so it agrees with the token-at-a-time rule to rounding (`delta_bound`), not bit for
/// bit. `g` is the log of the decay (`decay = exp(g)`; a padding row's 0, its `beta` 0), the other
/// shapes [`delta_rule_composed`]'s. Per value head and block, `G` the running sum of `g` in the
/// block and `Kb = beta K`:
/// - `A = strictly_lower((Kb K^T) exp(G_i - G_j))`, `T = (I + A)^-1` by doubling
///   (`(I + N)(I + N^2)(I + N^4)...`, `N = -A` nilpotent): `log2 block` squarings, no per-row step;
/// - `W = T (Kb exp(G))`, `U = T (beta V)`, `V' = U - W S`;
/// - `O = (Q exp(G)) S + lower((Q K^T) exp(G_i - G_j)) V'`;
/// - `S = exp(G_last) S + (K exp(G_last - G))^T V'`.
///
/// Every `exp` argument is at most 0: the triangle's are masked before it.
///
/// No model runs it (`docs/learnings/failed-approaches.md`): composed of Burn ops on the card it has
/// no block both within Qwen4's quality floor and faster than `burn_tt::delta_rule` (the Matrix
/// Unit's products lose `T` of alike keys at blocks of 8 or more; blocks of 4 are 17% slower).
/// Retried 2026-12-18 at blocks of 64 with `MatmulMode::Accurate`
/// products and `T` merged from blocks of 16 ([`unit_lower_inverse`]): numerically it holds (ttsim,
/// step341's `probe_accurate_products_at_large_blocks`), but composed it multiplies a 32-row chunk's
/// ops tenfold (four layers on the dummy: 500 to 4,796 ops, 2.9M to 29M entries, estimate +77%).
/// It is the oracle of [`delta_rule_blocks`], the same form at blocks of 32 as a wide part of
/// batched ops and one op for the recurrence, which the model runs.
pub fn delta_rule_chunkwise<B: Backend>(
    s: &mut Tensor<B, 4>,
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    g: Tensor<B, 3>,
    beta: Tensor<B, 3>,
    block: usize,
) -> Tensor<B, 4> {
    delta_rule_chunkwise_with(s, q, k, v, g, beta, block, |a, b| a.matmul(b))
}

/// The largest diagonal block [`delta_rule_chunkwise`]'s [`unit_lower_inverse`] inverts by its
/// power product.
pub const POWER_BLOCK: usize = 16;

/// `(I + A)^-1` for each strictly lower triangular `[c, c]` matrix `A` of `a` (`[n, h, c, c]`, F32),
/// each product `mm`.
///
/// Blocks of up to `leaf` rows are the power product `(I + N)(I + N^2)(I + N^4)...` of `N = -A`,
/// which ends once the power passes the block (`N^c = 0`). Larger blocks are split in two and
/// merged as `[[T11, 0], [-T22 A21 T11, T22]]` (FLA's `solve_tril`), the two halves' inverses one
/// batch where they are the same size. The power product alone is unstable past 16 rows
/// ([`POWER_BLOCK`]): when keys are alike its powers grow like `|N|^k` and cancel, and the error on
/// the card went from the token op's 1e-3 to 1e5-1e10 at 32 and 64 rows (step341's
/// `probe_accurate_products_at_large_blocks`, 2026-12-18).
pub fn unit_lower_inverse<B: Backend>(
    a: Tensor<B, 4>,
    leaf: usize,
    mm: &dyn Fn(Tensor<B, 4>, Tensor<B, 4>) -> Tensor<B, 4>,
) -> Tensor<B, 4> {
    let [n, h, c, _] = a.dims();
    let device = a.device();
    if c > leaf {
        let half = (c / 2).div_ceil(leaf) * leaf;
        let (a11, a22) = (
            a.clone().slice([0..n, 0..h, 0..half, 0..half]),
            a.clone().slice([0..n, 0..h, half..c, half..c]),
        );
        let (t11, t22) = if c - half == half {
            let both = unit_lower_inverse(Tensor::cat(vec![a11, a22], 1), leaf, mm);
            (
                both.clone().slice([0..n, 0..h, 0..half, 0..half]),
                both.slice([0..n, h..2 * h, 0..half, 0..half]),
            )
        } else {
            (
                unit_lower_inverse(a11, leaf, mm),
                unit_lower_inverse(a22, leaf, mm),
            )
        };
        let a21 = a.slice([0..n, 0..h, half..c, 0..half]);
        let t21 = mm(t22.clone(), mm(a21, t11.clone())).neg();
        let zeros = Tensor::<B, 4>::zeros([n, h, half, c - half], (&device, DType::F32));
        return Tensor::cat(
            vec![
                Tensor::cat(vec![t11, zeros], 3),
                Tensor::cat(vec![t21, t22], 3),
            ],
            2,
        );
    }
    let index = Tensor::<B, 1, Int>::arange(0..c as i64, &device);
    let row = index.clone().reshape([c, 1]).expand([c, c]);
    let col = index.reshape([1, c]).expand([c, c]);
    let eye = Tensor::<B, 2>::zeros([c, c], (&device, DType::F32))
        .mask_fill(row.equal(col), 1.0)
        .unsqueeze::<4>()
        .expand([n, h, c, c]);
    let neg = a.neg();
    let mut inverse = eye + neg.clone();
    let mut power = neg;
    let mut reach = 2;
    while reach < c {
        power = mm(power.clone(), power);
        inverse = inverse.clone() + mm(inverse, power.clone());
        reach *= 2;
    }
    inverse
}

/// [`delta_rule_chunkwise`] with each of its products `a b` computed as `product(a, b)`.
#[allow(clippy::too_many_arguments)]
pub fn delta_rule_chunkwise_with<B: Backend>(
    s: &mut Tensor<B, 4>,
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    g: Tensor<B, 3>,
    beta: Tensor<B, 3>,
    block: usize,
    product: impl Fn(Tensor<B, 4>, Tensor<B, 4>) -> Tensor<B, 4>,
) -> Tensor<B, 4> {
    let mm = product;
    let [n, t, kh, kd] = q.dims();
    let [_, vh, _, vd] = s.dims();
    assert!(block > 0, "a block of at least one token");
    let device = q.device();
    let groups = vh / kh;
    let widen = |x: Tensor<B, 4>| {
        if groups == 1 {
            x
        } else {
            x.reshape([n, t, kh, 1, kd])
                .repeat_dim(3, groups)
                .reshape([n, t, vh, kd])
        }
    };
    // `[n, v_heads, t, width]`, and the per-token scalars `[n, v_heads, t]`.
    let (q, k, v) = (
        widen(q).swap_dims(1, 2),
        widen(k).swap_dims(1, 2),
        v.swap_dims(1, 2),
    );
    let (g, beta) = (g.swap_dims(1, 2), beta.swap_dims(1, 2));

    let mut outs = Vec::with_capacity(t.div_ceil(block));
    for start in (0..t).step_by(block) {
        let c = block.min(t - start);
        let rows = |x: &Tensor<B, 4>, width: usize| {
            x.clone().slice([0..n, 0..vh, start..start + c, 0..width])
        };
        let (qb, kb, vb) = (rows(&q, kd), rows(&k, kd), rows(&v, vd));
        let gb = g.clone().slice([0..n, 0..vh, start..start + c]);
        let bb = beta
            .clone()
            .slice([0..n, 0..vh, start..start + c])
            .unsqueeze_dim::<4>(3);
        // The running log decay `[n, vh, c]`, and `G_i - G_j` `[n, vh, c, c]`.
        let big_g = gb.cumsum(2);
        let diff = big_g.clone().unsqueeze_dim::<4>(3) - big_g.clone().unsqueeze_dim::<4>(2);
        // Row and column indices `[c, c]`, made on the device (no upload inside a capture).
        let index = Tensor::<B, 1, Int>::arange(0..c as i64, &device);
        let row = index.clone().reshape([c, 1]).expand([c, c]);
        let col = index.reshape([1, c]).expand([c, c]);
        let decays = |offset: i64| {
            // Zero where `j > i - offset` (above the triangle), `exp(G_i - G_j)` on and below it,
            // the exponent masked first so that every `exp` argument is at most 0.
            let above = col
                .clone()
                .greater(row.clone().sub_scalar(offset))
                .unsqueeze::<4>()
                .expand([n, vh, c, c]);
            diff.clone()
                .mask_fill(above.clone(), 0.0)
                .exp()
                .mask_fill(above, 0.0)
        };
        let strict = decays(1);
        let lower = decays(0);
        let k_t = kb.clone().swap_dims(2, 3);
        let kbeta = kb.clone() * bb.clone();
        let inverse = unit_lower_inverse(mm(kbeta.clone(), k_t.clone()) * strict, POWER_BLOCK, &mm);
        let grow = big_g.clone().exp().unsqueeze_dim::<4>(3);
        let w = mm(inverse.clone(), kbeta * grow.clone());
        let u = mm(inverse, vb * bb);
        let fresh = u - mm(w, s.clone());
        let attn = mm(qb.clone(), k_t) * lower;
        outs.push(mm(qb * grow, s.clone()) + mm(attn, fresh.clone()));
        let last = big_g.clone().slice([0..n, 0..vh, c - 1..c]);
        let carry = last.clone().exp().unsqueeze_dim::<4>(3);
        let tail = (last.expand([n, vh, c]) - big_g)
            .exp()
            .unsqueeze_dim::<4>(3);
        *s = s.clone() * carry + mm((kb * tail).swap_dims(2, 3), fresh);
    }
    Tensor::cat(outs, 2).swap_dims(1, 2)
}

/// The rows of a block of [`delta_rule_blocks`]: one tile, the step of the card's recurrence
/// (`tt_kernels::delta_blocks`).
pub const DELTA_BLOCK_ROWS: usize = 32;

/// The fewest tokens whose DeltaNet output is normed token-major, as one grouped norm over
/// `[n, t, value_dim]` ([`GatedNorm::forward_grouped`]): a tile row of them. Fewer (a decode step)
/// norm the heads as rows, which fill a tile row where one token's row fills 1/32 of each tile.
pub const GROUPED_NORM_ROWS: usize = 32;

/// The chunkwise delta rule's wide part ([`delta_blocks_wide`]): what its in-order part reads for
/// every value head and block of [`DELTA_BLOCK_ROWS`] rows, `nb` blocks over `tp = nb 32` rows
/// (the chunk's rows, padded with zero rows), all F32. Block `b` of head `h` is rows
/// `b 32 .. b 32 + 32` of `[n, vh, tp, _]`, `kd` rows from `b kd` of `kdt`.
#[derive(Clone, Debug)]
pub struct DeltaBlocks<B: Backend> {
    /// `T (beta K exp(G))`, `[n, vh, tp, kd]`.
    pub w: Tensor<B, 4>,
    /// `T (beta V)`, `[n, vh, tp, vd]`.
    pub u: Tensor<B, 4>,
    /// `Q exp(G)`, `[n, vh, tp, kd]`.
    pub qg: Tensor<B, 4>,
    /// `lower_incl(Q K^T exp(G_i - G_j))`, `[n, vh, tp, 32]`.
    pub p: Tensor<B, 4>,
    /// `(K exp(G_last - G))^T`, each block's `[kd, 32]` stacked: `[n, vh, nb kd, 32]`.
    pub kdt: Tensor<B, 4>,
    /// `exp(G_last)`, each block's value on its 32 rows: `[n, vh, tp, 1]`.
    pub gamma: Tensor<B, 4>,
}

/// The wide part of the chunkwise delta rule ([`delta_rule_chunkwise`] at blocks of
/// [`DELTA_BLOCK_ROWS`]): everything that does not read the state, for every value head and block
/// at once, as batched Burn ops whose count does not grow with the rows (the blocks are a tensor
/// axis, `[n, vh nb, 32, _]`). `q`, `k` `[n, t, kh, kd]`, `v` `[n, t, vh, vd]`, `g` (log decay)
/// and `beta` `[n, t, vh]`, a padding row's `g` and `beta` 0; the rows are padded to whole blocks
/// with zero rows (which, with `beta` 0, write nothing and, with `g` 0, decay nothing).
///
/// The products of `A`, `T`, `W` and `U` are the backend's own (on the card the fast ones;
/// `MatmulMode::Accurate` was slower than the token recurrence and still missed the agreement
/// floor: failed-approaches.md), `T` from [`unit_lower_inverse`]. Every `exp` argument is at
/// most 0, the triangle's masked before it.
pub fn delta_blocks_wide<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    g: Tensor<B, 3>,
    beta: Tensor<B, 3>,
) -> DeltaBlocks<B> {
    blocks_from(wy_wide(q, k, v, g, beta))
}

/// [`DeltaBlocks`] from the wide part's tensors before `T`: `T` from [`unit_lower_inverse`] (power
/// products on blocks of up to 4 rows), `W` and `U` one product of it.
fn blocks_from<B: Backend>(x: Wide<B>) -> DeltaBlocks<B> {
    let kdt = x.kdt();
    let [n, h, c, kd] = x.rw.dims();
    let vd = x.ru.dims()[3];
    let vh = x.vh;
    let tp = h / vh * c;
    let inverse = unit_lower_inverse(x.a, 4, &|a, b| a.matmul(b));
    let wu = inverse.matmul(Tensor::cat(vec![x.rw, x.ru], 3));
    let (w, u) = (
        wu.clone().slice([0..n, 0..h, 0..c, 0..kd]),
        wu.slice([0..n, 0..h, 0..c, kd..kd + vd]),
    );
    DeltaBlocks {
        w: w.reshape([n, vh, tp, kd]),
        u: u.reshape([n, vh, tp, vd]),
        qg: x.qg,
        p: x.p,
        kdt,
        gamma: x.gamma,
    }
}

/// The chunkwise delta rule's wide part for the fused op ([`delta_wy_wide`]): [`DeltaBlocks`]'s
/// `qg`, `p`, `kdt` and `gamma`, and instead of `W` and `U` what the op solves them from, all F32
/// in the same layouts (block `b` of head `h` is rows `b 32 .. b 32 + 32` of `[n, vh, tp, _]`).
#[derive(Clone, Debug)]
pub struct DeltaWy<B: Backend> {
    /// `strictly_lower(beta K K^T exp(G_i - G_j))`, `[n, vh, tp, 32]`: zero on and above each
    /// block's diagonal.
    pub a: Tensor<B, 4>,
    /// `beta K exp(G)`, `[n, vh, tp, kd]`: `W`'s right-hand side.
    pub rw: Tensor<B, 4>,
    /// `beta V`, `[n, vh, tp, vd]`: `U`'s right-hand side.
    pub ru: Tensor<B, 4>,
    pub qg: Tensor<B, 4>,
    pub p: Tensor<B, 4>,
    pub kdt: Tensor<B, 4>,
    pub gamma: Tensor<B, 4>,
}

/// The wide part's tensors before `T`: `a`, `rw` and `ru` per block (`[n, vh nb, 32, _]`), the
/// rest in [`DeltaBlocks`]' layouts, and the value heads.
#[derive(Clone)]
struct Wide<B: Backend> {
    a: Tensor<B, 4>,
    rw: Tensor<B, 4>,
    ru: Tensor<B, 4>,
    qg: Tensor<B, 4>,
    p: Tensor<B, 4>,
    /// `Kd` per block, `[n, vh nb, 32, kd]`: `Kd^T` is its blocks transposed ([`Wide::kdt`]).
    kd: Tensor<B, 4>,
    gamma: Tensor<B, 4>,
    vh: usize,
}

impl<B: Backend> Wide<B> {
    /// `Kd^T` stacked, `[n, vh, nb kd, 32]`: each block's `Kd` transposed (a copy).
    fn kdt(&self) -> Tensor<B, 4> {
        let [n, h, c, kd] = self.kd.dims();
        self.kd
            .clone()
            .swap_dims(2, 3)
            .reshape([n, self.vh, h / self.vh * kd, c])
    }
}

/// Everything of the wide part but `T` and its products.
fn wy_wide<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    g: Tensor<B, 3>,
    beta: Tensor<B, 3>,
) -> Wide<B> {
    const C: usize = DELTA_BLOCK_ROWS;
    let [n, t, kh, kd] = q.dims();
    let [_, _, vh, vd] = v.dims();
    let device = q.device();
    let nb = t.div_ceil(C);
    let (tp, h) = (nb * C, vh * nb);
    // Zero rows to whole blocks.
    let pad4 = |x: Tensor<B, 4>| {
        if tp == t {
            return x;
        }
        let [a, _, b, c] = x.dims();
        let zeros = Tensor::<B, 4>::zeros([a, tp - t, b, c], (&device, DType::F32));
        Tensor::cat(vec![x, zeros], 1)
    };
    let pad3 = |x: Tensor<B, 3>| {
        if tp == t {
            return x;
        }
        let zeros = Tensor::<B, 3>::zeros([n, tp - t, vh], (&device, DType::F32));
        Tensor::cat(vec![x, zeros], 1)
    };
    let groups = vh / kh;
    // Each head's rows as blocks, `[n, heads, nb, 32, width]`: the token-major projection seen
    // head-major, a view on the card (a head is a run of whole tile columns of its rows; splitting
    // the rows into blocks keeps it one), where merging the heads with the blocks would copy.
    let heads = |x: Tensor<B, 4>, heads: usize, width: usize| {
        x.swap_dims(1, 2).reshape([n, heads, nb, C, width])
    };
    // `q` and `k` head-major with each key head repeated for its value heads (`repeat_interleave`
    // order), `[n, vh nb, 32, kd]`: the repeat a broadcast view, then one copy of whole tiles (each
    // output tile is one tile of the projection, whose heads are whole tile columns once normed as
    // they lie), where repeating token rows and then transposing them copied twice.
    let widened = |x: Tensor<B, 4>| {
        let x = heads(pad4(x), kh, kd);
        let x = if groups == 1 {
            x
        } else {
            x.unsqueeze_dim::<6>(2)
                .expand([n, kh, groups, nb, C, kd])
                .reshape([n, vh, nb, C, kd])
        };
        x.reshape([n, h, C, kd])
    };
    let (q, k) = (widened(q), widened(k));
    // `v` stays a view until `beta`'s product writes it head-major.
    let v = heads(pad4(v), vh, vd);
    let blocks3 = |x: Tensor<B, 3>| x.swap_dims(1, 2).reshape([n, h, C]);
    let (g, beta) = (blocks3(pad3(g)), blocks3(pad3(beta)));
    // The running log decay in each block, and `G_i - G_j` `[n, h, 32, 32]`.
    let big_g = g.cumsum(2);
    let diff = big_g.clone().unsqueeze_dim::<4>(3) - big_g.clone().unsqueeze_dim::<4>(2);
    let index = Tensor::<B, 1, Int>::arange(0..C as i64, &device);
    let row = index.clone().reshape([C, 1]).expand([C, C]);
    let col = index.reshape([1, C]).expand([C, C]);
    let decays = |offset: i64| {
        let above = col
            .clone()
            .greater(row.clone().sub_scalar(offset))
            .unsqueeze::<4>()
            .expand([n, h, C, C]);
        diff.clone()
            .mask_fill(above.clone(), 0.0)
            .exp()
            .mask_fill(above, 0.0)
    };
    let (strict, lower) = (decays(1), decays(0));
    let bb = beta.unsqueeze_dim::<4>(3);
    let k_t = k.clone().swap_dims(2, 3);
    let kbeta = k.clone() * bb.clone();
    let grow = big_g.clone().exp().unsqueeze_dim::<4>(3);
    let a = kbeta.clone().matmul(k_t.clone()) * strict;
    let p = q.clone().matmul(k_t) * lower;
    let qg = q * grow.clone();
    let last = big_g.clone().slice([0..n, 0..h, C - 1..C]);
    let gamma = last.clone().exp().expand([n, h, C]).reshape([n, vh, tp, 1]);
    let tail = (last.expand([n, h, C]) - big_g).exp().unsqueeze_dim::<4>(3);
    Wide {
        a,
        rw: kbeta * grow,
        ru: (v * bb.clone().reshape([n, vh, nb, C, 1])).reshape([n, h, C, vd]),
        qg: qg.reshape([n, vh, tp, kd]),
        p: p.reshape([n, vh, tp, C]),
        kd: k * tail,
        gamma,
        vh,
    }
}

/// The wide part of the chunkwise delta rule for the fused op (`burn_tt::delta_wy`): what
/// [`delta_blocks_wide`] computes but `T` and its products, which the op solves in F32 on the card
/// (`A` and the right-hand sides instead of `W` and `U`). The same inputs; `A`'s product is the
/// backend's own.
pub fn delta_wy_wide<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    g: Tensor<B, 3>,
    beta: Tensor<B, 3>,
) -> DeltaWy<B> {
    wy_from(wy_wide(q, k, v, g, beta))
}

/// [`DeltaWy`] from the wide part's tensors before `T`.
fn wy_from<B: Backend>(x: Wide<B>) -> DeltaWy<B> {
    let kdt = x.kdt();
    let [n, h, c, kd] = x.rw.dims();
    let vd = x.ru.dims()[3];
    let tp = h / x.vh * c;
    DeltaWy {
        a: x.a.reshape([n, x.vh, tp, c]),
        rw: x.rw.reshape([n, x.vh, tp, kd]),
        ru: x.ru.reshape([n, x.vh, tp, vd]),
        qg: x.qg,
        p: x.p,
        kdt,
        gamma: x.gamma,
    }
}

/// The chunkwise delta rule's in-order part composed of Burn ops, block after block: for each
/// block `b`, `V' = U - W S`, `O = Qg S + P V'`, `S = gamma S + Kd^T V'`. `s` `[n, vh, kd, vd]` is
/// advanced past the blocks; the outputs `[n, vh, tp, vd]`. The stand-in, after
/// [`delta_blocks_wide`], where `burn_tt::delta_wy` does not apply (another backend).
pub fn delta_blocks_composed<B: Backend>(s: &mut Tensor<B, 4>, x: &DeltaBlocks<B>) -> Tensor<B, 4> {
    const C: usize = DELTA_BLOCK_ROWS;
    let [n, vh, kd, vd] = s.dims();
    let tp = x.w.dims()[2];
    let mut outs = Vec::with_capacity(tp / C);
    for b in 0..tp / C {
        let rows = |t: &Tensor<B, 4>, width: usize| {
            t.clone().slice([0..n, 0..vh, b * C..(b + 1) * C, 0..width])
        };
        let (w, u, qg, p) = (
            rows(&x.w, kd),
            rows(&x.u, vd),
            rows(&x.qg, kd),
            rows(&x.p, C),
        );
        let kdt = x
            .kdt
            .clone()
            .slice([0..n, 0..vh, b * kd..(b + 1) * kd, 0..C]);
        let gamma = x.gamma.clone().slice([0..n, 0..vh, b * C..b * C + 1, 0..1]);
        let fresh = u - w.matmul(s.clone());
        outs.push(qg.matmul(s.clone()) + p.matmul(fresh.clone()));
        *s = s.clone() * gamma + kdt.matmul(fresh);
    }
    Tensor::cat(outs, 2)
}

/// The delta rule of [`delta_rule_composed`] chunkwise in blocks of [`DELTA_BLOCK_ROWS`] (the
/// performance contract's prefill). On the card one fused op a
/// chunk: the wide part's element-wise work and `A`, `P` as batched ops
/// ([`delta_wy_wide`]), then `burn_tt::delta_wy`, which solves each block's `W` and `U` in F32 and
/// runs the recurrence, each head's state through L1 once. Where it does not apply (another
/// backend, a shape it does not take; each said once by name), composed of Burn ops: `T`'s products
/// ([`delta_blocks_wide`]), then the recurrence ([`delta_blocks_composed`]). The same function as [`delta_rule_chunkwise`] at blocks of
/// 32, its sums in another order. `g` is the log decay (a padding row's 0, its `beta` 0), the
/// other shapes [`delta_rule_composed`]'s; the outputs `[n, t, vh, vd]`.
pub fn delta_rule_blocks<B: Backend>(
    s: &mut Tensor<B, 4>,
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    g: Tensor<B, 3>,
    beta: Tensor<B, 3>,
) -> Tensor<B, 4> {
    let [n, t, vh, vd] = v.dims();
    let wide = wy_wide(q, k, v, g, beta);
    let x = wy_from(wide.clone());
    let out = match burn_tt::delta_wy(s, &x.a, &x.rw, &x.ru, &x.qg, &x.p, &x.kdt, &x.gamma) {
        Some((out, next)) => {
            *s = next;
            out
        }
        None => {
            // Each refused shape said once.
            static SAID: std::sync::Mutex<Vec<Vec<usize>>> = std::sync::Mutex::new(Vec::new());
            let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
            let shape = s.dims().to_vec();
            if !said.contains(&shape) {
                eprintln!(
                    "delta rule WY: the fused op does not take a state of {shape:?} on this \
                     backend; the rule is composed of Burn ops instead"
                );
                said.push(shape);
            }
            drop(said);
            delta_blocks_composed(s, &blocks_from(wide))
        }
    }
    .swap_dims(1, 2);
    if out.dims()[1] == t {
        out
    } else {
        out.slice([0..n, 0..t, 0..vh, 0..vd])
    }
}

impl<B: Backend> Mlp<B> {
    /// A SwiGLU MLP of inner width `ff`.
    pub(crate) fn new(hidden: usize, ff: usize, device: &B::Device) -> Self {
        Self {
            gate_proj: Some(linear(hidden, ff, device)),
            up_proj: Some(linear(hidden, ff, device)),
            down_proj: linear(ff, hidden, device),
            gate_up: None,
        }
    }

    pub(crate) fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let (gate, up) = match (&self.gate_up, &self.gate_proj, &self.up_proj) {
            (Some(gate_up), _, _) => {
                let y = project(x, gate_up);
                let ff = y.dims()[2] / 2;
                let [gate, up] = split_columns(y, [0, ff]);
                (gate, up)
            }
            (None, Some(gate), Some(up)) => (project(x.clone(), gate), project(x, up)),
            _ => unreachable!("the MLP's products, fused or apart"),
        };
        project(silu(gate) * up, &self.down_proj)
    }

    /// `gate|up` as one product.
    pub(crate) fn fuse(&mut self) {
        if let (Some(gate), Some(up)) = (self.gate_proj.take(), self.up_proj.take()) {
            self.gate_up = Some(concat(&[gate, up]));
        }
    }
}

/// The projections `parts` (no bias) as one, their weights side by side along the outputs.
fn concat<B: Backend>(parts: &[Linear<B>]) -> Linear<B> {
    assert!(
        parts.iter().all(|p| p.bias.is_none()),
        "projections without a bias"
    );
    // On the host's data, one matrix at a time: a freshly loaded weight is still host data on the
    // card's backend, and a device `cat` would upload each part first.
    let first = parts[0].weight.val();
    let (device, dtype, rows) = (first.device(), first.dtype(), first.dims()[0]);
    let datas: Vec<(Vec<f32>, usize)> = parts
        .iter()
        .map(|p| {
            let w = p.weight.val();
            let [r, cols] = w.dims();
            assert_eq!(r, rows, "projections of one input width");
            let v = w.into_data().convert::<f32>().into_vec::<f32>();
            (v.expect("a float weight"), cols)
        })
        .collect();
    let width: usize = datas.iter().map(|(_, c)| c).sum();
    let mut out = Vec::with_capacity(rows * width);
    for r in 0..rows {
        for (v, cols) in &datas {
            out.extend_from_slice(&v[r * cols..(r + 1) * cols]);
        }
    }
    drop(datas);
    let whole = Tensor::<B, 2>::from_data(TensorData::new(out, [rows, width]), &device);
    Linear {
        weight: Param::from_tensor(if dtype == DType::F32 {
            whole
        } else {
            whole.cast(dtype)
        }),
        bias: None,
    }
}

/// `y`'s last dimension cut at the column offsets `at` (ascending, the first 0) into `N` parts.
fn split_columns<B: Backend, const N: usize>(y: Tensor<B, 3>, at: [usize; N]) -> [Tensor<B, 3>; N] {
    let [n, t, w] = y.dims();
    std::array::from_fn(|i| {
        let end = if i + 1 < N { at[i + 1] } else { w };
        y.clone().slice([0..n, 0..t, at[i]..end])
    })
}

impl<B: Backend> Layer<B> {
    fn new(cfg: &Qwen35Config, index: usize, device: &B::Device) -> Self {
        let full = cfg.is_full(index);
        Self {
            input_layernorm: CenteredNorm::new(cfg.hidden, cfg.eps, device),
            linear_attn: (!full).then(|| GatedDeltaNet::new(cfg, device)),
            self_attn: full.then(|| GatedAttention::new(cfg, device)),
            post_attention_layernorm: CenteredNorm::new(cfg.hidden, cfg.eps, device),
            mlp: Mlp::new(cfg.hidden, cfg.ff, device),
        }
    }

    fn forward(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        rope: &Rope<B>,
        start: usize,
        state: &mut LayerState<B>,
    ) -> Tensor<B, 3> {
        let h = self.input_layernorm.forward(x.clone());
        let mixed = match (state, &self.linear_attn, &self.self_attn) {
            (LayerState::Recurrent { conv, s }, Some(net), None) => {
                net.forward(cfg, h, conv, s, None, false)
            }
            (LayerState::Attention { k, v }, None, Some(attn)) => {
                attn.forward(cfg, h, rope, start, k, v, None)
            }
            _ => unreachable!("a layer's state is of its mixer's kind"),
        };
        let x = x + mixed;
        let h = self.post_attention_layernorm.forward(x.clone());
        x + self.mlp.forward(h)
    }

    /// [`Self::forward`] over a [`HybridCache`]: the layer's state tensors in (`state`, its two:
    /// keys and values, or convolution inputs `[1, 1, conv_kernel - 1, conv_dim]` and recurrent
    /// state), the output and the new state out.
    fn forward_fixed(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        state: [Tensor<B, 4>; 2],
        at: &FixedAt<B>,
    ) -> (Tensor<B, 3>, [Tensor<B, 4>; 2]) {
        let h = self.input_layernorm.forward(x.clone());
        let [a, b] = state;
        let (mixed, state) = match (&self.linear_attn, &self.self_attn) {
            (Some(net), None) => {
                let [_, _, past, c] = a.dims();
                let mut conv = a.reshape([1, past, c]);
                let mut s = b;
                let y = net.forward(cfg, h, &mut conv, &mut s, at.padding.as_ref(), false);
                (y, [conv.reshape([1, 1, past, c]), s])
            }
            (None, Some(attn)) => {
                let write = at.attend.as_ref().expect("a write for an attention layer");
                let reads = Reads::Prefix(&write.later());
                let (y, k, v) = attn.forward_fixed(cfg, h, &at.rope, a, b, write, reads, false);
                (y, [k, v])
            }
            _ => unreachable!("a layer has one mixer"),
        };
        let x = x + mixed;
        let h = self.post_attention_layernorm.forward(x.clone());
        (x + self.mlp.forward(h), state)
    }
}

/// What a DeltaNet's pass leaves in its state ([`GatedDeltaNet::pass`]).
#[derive(Clone, Copy)]
enum Rows<'a, B: Backend> {
    /// Every row a token.
    Tokens,
    /// Padding after the tokens.
    Padded(&'a Padding<B>),
    /// Tokens that may yet be refused: the state stays, the updates are returned.
    Held,
}

/// A padded chunk's rows past the prompt, for a DeltaNet ([`GatedDeltaNet::forward`]).
#[derive(Clone, Debug)]
pub(crate) struct Padding<B: Backend> {
    /// `[1, c, v_heads]`: set on the rows past the prompt's last.
    rows: Tensor<B, 3, Bool>,
    /// The `conv_kernel - 1` rows of `[carried inputs, chunk]` that end at the prompt's last token,
    /// and their reads, made once a chunk for every DeltaNet layer.
    conv_rows: crate::short_conv::Carry<B>,
}

/// What every layer of a fixed-shape step shares: where an attention layer writes and what it
/// attends to, the rotary rows of the step's positions, and a chunk's padding.
pub(crate) struct FixedAt<B: Backend> {
    /// Where the keys and values go, and that write's mask, a row a position (`[1, 1, t, len]`),
    /// but where the pass asked for none (`None` for a model without attention layers).
    pub(crate) attend: Option<FixedWrite<B>>,
    pub(crate) rope: Rope<B>,
    pub(crate) padding: Option<Padding<B>>,
}

/// The Qwen3.5 text model.
#[derive(Module, Debug)]
pub struct Qwen35<B: Backend> {
    embed_tokens: Embedding<B>,
    layers: Vec<Layer<B>>,
    norm: CenteredNorm<B>,
    /// The output projection, absent when it is the embedding table ([`Qwen35Config::tied_head`]).
    lm_head: Option<Linear<B>>,
    /// Not a parameter: the module derive skips it.
    config: Qwen35Config,
    /// The numeric contract the model was made for ([`Qwen35::for_inference`]), or `None`. Not a
    /// parameter.
    numerics: Option<burn_tt::Numerics>,
    /// The residual stream's dtype where it is not the embedding table's ([`Qwen35::for_inference`]
    /// keeps the stream F32 and stores the table BF16): the looked-up rows are widened to it
    /// (exactly), and the cache is made in it. `None`: the table's. Not a parameter.
    stream: Option<DType>,
    /// The full-attention layers' KV cache dtype where it is not the stream's: BF16 under the
    /// performance contract ([`Qwen35::for_inference`], as `Llama`'s). Not a parameter.
    kv: Option<DType>,
    /// What it was loaded from ([`burn_tt::snapshot::files`]); empty where that is not known, and it keeps no
    /// trace snapshot then.
    #[module(skip)]
    files: String,
}

/// Widens every float parameter to F32.
pub(crate) struct ToF32;

impl<B: Backend> ModuleMapper<B> for ToF32 {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.map(|t| t.cast(DType::F32))
    }
}

/// The shards of `Qwen/Qwen3.5-4B` (`cargo xtask fetch-weights --model qwen3.5-4b`).
const QWEN3_5_4B_FILES: [&str; 2] = [
    "model.safetensors-00001-of-00002.safetensors",
    "model.safetensors-00002-of-00002.safetensors",
];

impl<B: Backend> Qwen35<B> {
    /// The architecture `config` describes, with its initialiser's weights.
    pub fn new(config: &Qwen35Config, device: &B::Device) -> Self {
        config.check();
        Self {
            embed_tokens: EmbeddingConfig::new(config.vocab, config.hidden).init(device),
            layers: (0..config.layers)
                .map(|i| Layer::new(config, i, device))
                .collect(),
            norm: CenteredNorm::new(config.hidden, config.eps, device),
            lm_head: (!config.tied_head).then(|| linear(config.hidden, config.vocab, device)),
            config: *config,
            numerics: None,
            files: String::new(),
            stream: None,
            kv: None,
        }
    }

    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }

    /// The embedding table, `[vocab, hidden]` (also the output head when it is tied).
    pub fn embed_table(&self) -> Tensor<B, 2> {
        self.embed_tokens.weight.val()
    }

    /// The device the parameters are on.
    pub fn device(&self) -> B::Device {
        self.embed_tokens.weight.val().device()
    }

    /// A pretrained Qwen3.5 checkpoint in `files` of `vendor/weights/<weights>/` whose text shape
    /// `config` gives, keeping its first `config.layers` layers, computing in `precision`. The
    /// language model's tensors live under `model.language_model.` (or `language_model.`, a
    /// checkpoint of the base model alone); the vision tower (`model.visual.`, `visual.`), the
    /// multi-token-prediction head (`mtp.`) and the dropped layers are the only tensors the file may
    /// hold besides.
    pub fn pretrained(
        config: &Qwen35Config,
        weights: &str,
        files: &[&str],
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let _load = burn_tt::startup::span(burn_tt::startup::Stage::Load);
        Self::load(Self::new(config, device), weights, files, precision)
    }

    /// A pretrained Qwen3.5 base model without an output head, read for its last hidden states
    /// ([`Self::hidden`]): a text encoder, such as [`MOSS_TEXT_ENCODER`].
    pub fn text_encoder(
        config: &Qwen35Config,
        weights: &str,
        files: &[&str],
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let mut model = Self::new(config, device);
        model.lm_head = None;
        Self::load(model, weights, files, precision)
    }

    fn load(
        mut model: Self,
        weights: &str,
        files: &[&str],
        precision: Precision,
    ) -> Result<(Self, Loaded), LoadError> {
        let layers = model.config.layers;
        let ignore = move |name: &str| {
            name.starts_with("model.visual.")
                || name.starts_with("visual.")
                || name.starts_with("mtp.")
                || name
                    .strip_prefix("layers.")
                    .and_then(|rest| rest.split('.').next())
                    .and_then(|i| i.parse::<usize>().ok())
                    .is_some_and(|i| i >= layers)
        };
        let loaded = load_safetensors_shards(
            &mut model,
            &weights_files(weights, files),
            &Layout {
                remaps: &[
                    (r"^(model\.)?language_model\.", ""),
                    (r"\.linear_attn\.A_log$", ".linear_attn.a_log"),
                    (r"\.linear_attn\.conv1d\.weight$", ".linear_attn.conv1d"),
                ],
                pytorch: true,
                ignore: &ignore,
            },
        )?;
        let mut model = match precision {
            Precision::Bf16 => model,
            Precision::F32 => model.map(&mut ToF32),
        };
        let files = weights_files(weights, files);
        model.files = burn_tt::snapshot::files(&files).unwrap_or_default();
        Ok((model.prepared(), loaded))
    }

    /// The same model with what each step would otherwise make again made once, the same
    /// arithmetic: the zero-centred norms' `1 + weight`, each DeltaNet's four in-projections and
    /// each MLP's two as one product, the convolution's taps as rows, the decay's `-exp(A_log)`
    /// and the scales that make the queries' and keys' L2 norms one op on the card. A pretrained
    /// model is loaded prepared; apply before storing weights in another format
    /// ([`Self::with_bf16_weights`]), so the fused matrices are what is stored.
    pub fn prepared(mut self) -> Self {
        let cfg = self.config;
        for layer in &mut self.layers {
            layer.input_layernorm.shift();
            layer.post_attention_layernorm.shift();
            if let Some(attn) = &mut layer.self_attn {
                attn.prepare();
            }
            if let Some(net) = &mut layer.linear_attn {
                net.prepare(&cfg);
            }
            layer.mlp.fuse();
        }
        self.norm.shift();
        self
    }

    /// Qwen3.5-4B ([`QWEN3_5_4B`], `cargo xtask fetch-weights --model qwen3.5-4b`), its first
    /// `layers` layers of thirty-two.
    pub fn qwen3_5_4b(
        layers: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        Self::pretrained(
            &QWEN3_5_4B.with_layers(layers),
            "qwen3.5-4b",
            &QWEN3_5_4B_FILES,
            precision,
            device,
        )
    }

    /// The embedding rows of `tokens` `[1, t]`, as `[1, t, hidden]`, in the stream's dtype: a BF16
    /// table's rows widened (exactly) to an F32 stream ([`Qwen35::for_inference`]).
    pub fn embed(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let rows = self.embed_tokens.forward(tokens);
        match self.stream {
            Some(stream) if rows.dtype() != stream => rows.cast(stream),
            _ => rows,
        }
    }

    /// The residual stream's dtype: the embedding table's, unless [`Qwen35::for_inference`] stored
    /// the table in another.
    fn stream_dtype(&self) -> DType {
        self.stream
            .unwrap_or_else(|| self.embed_tokens.weight.val().dtype())
    }

    /// The full-attention layers' KV cache dtype: [`Qwen35::for_inference`]'s choice, else the
    /// stream's.
    pub fn kv_dtype(&self) -> DType {
        self.kv.unwrap_or_else(|| self.stream_dtype())
    }

    /// An empty state for `max_len` positions of one sequence: keys and values in `dtype`, the
    /// convolutions' inputs in their taps' dtype, the recurrent states in F32.
    pub fn state(&self, max_len: usize, dtype: DType, device: &B::Device) -> State<B> {
        let cfg = &self.config;
        let layers = self
            .layers
            .iter()
            .map(|layer| match &layer.linear_attn {
                Some(net) => LayerState::Recurrent {
                    conv: Tensor::zeros(
                        [1, cfg.conv_kernel - 1, cfg.conv_dim()],
                        (device, net.conv1d.val().dtype()),
                    ),
                    s: Tensor::zeros(
                        [1, cfg.linear_v_heads, cfg.linear_k_dim, cfg.linear_v_dim],
                        (device, DType::F32),
                    ),
                },
                None => {
                    let shape = [1, cfg.kv_heads, max_len, cfg.head_dim];
                    LayerState::Attention {
                        k: Tensor::zeros(shape, (device, dtype)),
                        v: Tensor::zeros(shape, (device, dtype)),
                    }
                }
            })
            .collect();
        State {
            layers,
            len: 0,
            max_len,
        }
    }

    /// The final hidden states `[1, t, hidden]` (after the last norm) of `x` (`[1, t, hidden]`,
    /// embedded), whose positions follow `state`'s, which they are appended to.
    pub fn hidden(&self, mut x: Tensor<B, 3>, state: &mut State<B>, dtype: DType) -> Tensor<B, 3> {
        let [n, t, _] = x.dims();
        assert_eq!(n, 1, "one sequence at a time");
        let start = state.len;
        assert!(start + t <= state.max_len, "the state is full");
        if x.dtype() != dtype {
            x = x.cast(dtype);
        }
        let cfg = &self.config;
        let rope = Rope::new(start, t, cfg.rotary_dim, cfg.rope_theta, dtype, &x.device());
        for (layer, s) in self.layers.iter().zip(state.layers.iter_mut()) {
            x = layer.forward(cfg, x, &rope, start, s);
        }
        state.len += t;
        self.norm.forward(x)
    }

    /// The logits `[1, vocab]` after the last of `tokens` (`[1, t]`), which are appended to
    /// `state`.
    pub fn forward(
        &self,
        tokens: Tensor<B, 2, Int>,
        state: &mut State<B>,
        dtype: DType,
    ) -> Tensor<B, 2> {
        let [_, t] = tokens.dims();
        let hidden = self.config.hidden;
        let x = self.hidden(self.embed(tokens), state, dtype);
        let last = x.slice([0..1, t - 1..t, 0..hidden]).reshape([1, hidden]);
        self.project_out(last)
    }

    /// The logits `[1, vocab]` of a normed hidden row `[1, hidden]`, in the head's dtype: a tied
    /// head is `last @ table^T`, the table read where it lies (transposed by the product's
    /// unpacker, F32 or BF16 alike), so its row is a plain one, which a trace can return. A BF16
    /// table was once computed as `table @ last^T`: burn-tt copied a transposed BF16 right operand
    /// plain first, and for this 248,320 x 2,560 table that copy's host bookkeeping passed 40 GB
    /// (roadmap W1's defect 1, read as it lies since 2026-11-12, `step272_transposed_bf16_b`).
    fn project_out(&self, last: Tensor<B, 2>) -> Tensor<B, 2> {
        let to = |x: Tensor<B, 2>, dtype: DType| if x.dtype() == dtype { x } else { x.cast(dtype) };
        match &self.lm_head {
            Some(head) => {
                let weight = head.weight.val();
                to(last, weight.dtype()).matmul(weight)
            }
            None => {
                // A BF16 table under an F32 stream ([`Qwen35::for_inference`]: the table stored
                // once, for its lookup and this head) is multiplied as its values are, with an F32
                // result, one product reading it where it lies (`burn_tt::matmul_wide`).
                let table = self.embed_tokens.weight.val();
                if last.dtype() == DType::F32 && table.dtype() == DType::BF16 {
                    let t = table.transpose();
                    return burn_tt::matmul_wide(&last, &t)
                        .unwrap_or_else(|| last.matmul(t.cast(DType::F32)));
                }
                to(last, table.dtype()).matmul(table.transpose())
            }
        }
    }
}

impl<B: burn_tt::storage::StorageBackend> Qwen35<B> {
    /// The model as inference runs it under the numeric contract `numerics` (ADR 0006): every
    /// matrix in the contract's format ([`crate::quant::Plan::for_numerics`]: BF16 under the
    /// reference contract, BFP8 under the performance one, BFP4 `gate|up` with
    /// [`WeightOptions::mlp_bfp4`]), each a product's weight read where it lies, and the embedding
    /// table a BF16 tensor, its rows widened to the F32 stream. A tied head reads that table,
    /// stored once (roadmap W1: half the F32 table's bytes a step, and no head of its own beside
    /// it). For a loaded (prepared) model of BF16 values.
    ///
    /// [`WeightOptions::mlp_bfp4`]: crate::quant::WeightOptions::mlp_bfp4
    pub fn for_inference(
        self,
        numerics: burn_tt::Numerics,
        options: crate::quant::WeightOptions,
    ) -> Self {
        let stream = self.stream_dtype();
        let mut model = crate::quant::apply(
            self,
            &crate::quant::Plan::for_numerics(numerics, options),
            &crate::quant::Native,
        );
        model.numerics = Some(numerics);
        model.stream = Some(stream);
        // The performance contract's KV cache is BF16, as `Llama`'s
        // ([`crate::quant::WeightOptions::f32_kv_cache`] opts out).
        if numerics == burn_tt::Numerics::Performance && !options.f32_kv_cache {
            model.kv = Some(DType::BF16);
        }
        model
    }

    /// Every matrix but the embedding table stored BF16 ([`crate::quant::Plan::bf16_weights`]),
    /// for an F32 model ([`Precision::F32`]): half the bytes a decode step reads, the arithmetic
    /// F32 on the checkpoint's own BF16 values. That this gives the F32 model's logits bit for bit
    /// is shown for the Llama (`step240`), not yet for this model; `step260_qwen35` checks it
    /// against burn-flex as it checks the F32 model.
    pub fn with_bf16_weights(self) -> Self {
        crate::quant::apply(
            self,
            &crate::quant::Plan::bf16_weights(),
            &crate::quant::Native,
        )
    }
}

impl<B: Backend> EagerDecoder<B> for Qwen35<B> {
    fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let dtype = precision.dtype();
        let len = prompt.len() + steps;
        let mut state = self.state(len, dtype, device);
        eager(prompt, steps, None, device, |ids| {
            self.forward(ids, &mut state, dtype)
        })
    }

    fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let dtype = precision.dtype();
        let len = prompt.len() + continuation.len() + 1;
        let mut state = self.state(len, dtype, device);
        eager(prompt, 0, Some(continuation), device, |ids| {
            self.forward(ids, &mut state, dtype)
        })
    }
}

/// Qwen3.5's state for fixed-shape steps ([`crate::generate::FixedShapeDecoder`]): a
/// [`FixedCache`] of the full-attention layers' keys and values, each DeltaNet's convolution
/// inputs (`[1, 1, conv_kernel - 1, conv_dim]`) and recurrent state (`[1, v_heads, k_dim, v_dim]`,
/// F32), and the rotary table the steps select their rows from.
///
/// Unlike keys and values, a recurrent state cannot be overwritten later, so a chunk's padding rows
/// must leave it as the prompt's last token did: their decay is 1 and their write strength 0, and
/// the carried convolution inputs are the ones that end at the prompt's last token ([`Padding`]).
/// A chunk from position 0 starts from zeros whatever the state held, as a prompt does.
#[derive(Clone, Debug)]
pub struct HybridCache<B: Backend> {
    /// The full-attention layers' keys and values, in layer order (`None` without any).
    kv: Option<FixedCache<B>>,
    /// `[conv0, s0, conv1, s1, ...]`, in the DeltaNets' layer order.
    recurrent: Vec<Tensor<B, 4>>,
    rope: Rope<B>,
    /// `0..max_len`: a chunk's rows, compared with its last.
    positions: Tensor<B, 1, Int>,
    max_len: usize,
}

impl<B: Backend> HybridCache<B> {
    /// An empty cache for `max_len` positions of a model shaped as `cfg`, its DeltaNets'
    /// convolution inputs in `convs`' dtypes (one a DeltaNet, in layer order): keys and values in
    /// `kv` (laid out as [`CacheLayout::for_heads`] says), the rotary table in `dtype`, the
    /// recurrent states in F32. With `whole`, the keys and values are kept whole on every card of
    /// a tensor-parallel device ([`FixedCache::zeros_whole_in`]: a model whose attention such a
    /// device runs replicated), else placed by heads ([`FixedCache::zeros_in`]). `layers` are the
    /// layers the cache serves, all of the model's or a pipeline stage's. With `blocks`, attention
    /// past some length chooses its keys by blocks of that many positions, and the cache is laid by
    /// them where it can be ([`CacheLayout::for_chosen_blocks`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        cfg: &Qwen35Config,
        layers: std::ops::Range<usize>,
        convs: impl Iterator<Item = DType>,
        max_len: usize,
        dtype: DType,
        (kv, whole): (DType, bool),
        blocks: Option<usize>,
        device: &B::Device,
    ) -> Self {
        let full = layers.filter(|&i| cfg.is_full(i)).count();
        assert!(max_len >= cfg.conv_kernel, "a cache of {max_len} positions");
        let layout = match blocks {
            Some(block) => CacheLayout::for_chosen_blocks(cfg.kv_heads, cfg.head_dim, block),
            None => CacheLayout::for_heads(cfg.kv_heads, cfg.head_dim),
        };
        let kv = (full > 0).then(|| match whole {
            true => FixedCache::zeros_whole_in(full, layout, max_len, kv, device),
            false => FixedCache::zeros_in(full, layout, max_len, kv, device),
        });
        let recurrent = convs
            .flat_map(|conv| {
                [
                    Tensor::zeros([1, 1, cfg.conv_kernel - 1, cfg.conv_dim()], (device, conv)),
                    Tensor::zeros(
                        [1, cfg.linear_v_heads, cfg.linear_k_dim, cfg.linear_v_dim],
                        (device, DType::F32),
                    ),
                ]
            })
            .collect();
        HybridCache {
            kv,
            recurrent,
            rope: Rope::table(max_len, cfg.rotary_dim, cfg.rope_theta, dtype, device),
            positions: Tensor::arange(0..max_len as i64, device),
            max_len,
        }
    }

    /// What every layer of a fixed-shape pass of `t` rows at `at`, attending to the first `len`
    /// positions, shares ([`FixedAt`]): where an attention layer writes and what it attends to,
    /// the rotary rows, and a chunk's padding. And the DeltaNets' states it starts from: zeros for
    /// a chunk from position 0, whatever the cache held. Without `masked` the write has no mask over
    /// the cache ([`FixedCache::step_write_rows`]): its layers choose what they read.
    pub(crate) fn fixed_at(
        &self,
        cfg: &Qwen35Config,
        at: &At<B>,
        t: usize,
        len: usize,
        masked: bool,
    ) -> (FixedAt<B>, Vec<Tensor<B, 4>>) {
        let rows = || self.positions.clone().narrow(0, 0, t);
        // Each token's position, where its keys and values go, and what each query attends to.
        // The mask is a row a position, `[1, 1, t, len]`: what the online attention reads, and what
        // QSA's skip is or-ed into; the composition repeats it over the groups itself
        // (`GatedAttention::forward_fixed`).
        let (own, attend) = match at {
            At::Step(position) => (
                position.clone(),
                self.kv.as_ref().map(|kv| match masked {
                    true => kv.step_write_within(position.clone(), len),
                    false => kv.step_write_rows(position.clone(), len),
                }),
            ),
            At::Chunk { start, .. } | At::Held { start } => match &self.kv {
                Some(kv) => {
                    let (write, own) = match masked {
                        true => kv.chunk_write_within(start.clone(), t, len),
                        false => kv.chunk_write_rows(start.clone(), t, len),
                    };
                    (own, Some(write))
                }
                None => (start.clone().expand([t]) + rows(), None),
            },
        };
        // A padding row's rotary row is clamped into the table (its keys land past the prompt and
        // are overwritten before anything reads them).
        let rope = self.rope.at(own.clamp_max(self.max_len as i64 - 1));

        let mut recurrent = self.recurrent.clone();
        let padding = match at {
            At::Step(_) | At::Held { .. } => None,
            At::Chunk { start, last, mask } => {
                // A prompt's first chunk starts from zeros, whatever the state held.
                let fresh = start.clone().equal_elem(0).reshape([1, 1, 1, 1]);
                for s in &mut recurrent {
                    let shape = s.dims();
                    *s = s.clone().mask_fill(fresh.clone().expand(shape), 0.0);
                }
                mask.then(|| self.padding_after(cfg, last, t))
            }
        };
        let at_all = FixedAt {
            attend,
            rope,
            padding,
        };

        (at_all, recurrent)
    }

    /// The rows of `t` after row `last` (`[1]`; -1: all of them) as padding.
    pub(crate) fn padding_after(
        &self,
        cfg: &Qwen35Config,
        last: &Tensor<B, 1, Int>,
        t: usize,
    ) -> Padding<B> {
        let rows = self.positions.clone().narrow(0, 0, t);
        Padding {
            rows: rows
                .greater(last.clone().expand([t]))
                .reshape([1, t, 1])
                .expand([1, t, cfg.linear_v_heads]),
            conv_rows: crate::short_conv::carry(&self.positions, last, cfg.conv_kernel - 1),
        }
    }

    /// The rotary table every position's rows are selected from.
    pub(crate) fn rope(&self) -> &Rope<B> {
        &self.rope
    }

    /// `0..max_len`, as indices.
    pub(crate) fn positions(&self) -> &Tensor<B, 1, Int> {
        &self.positions
    }

    pub fn kv(&self) -> Option<&FixedCache<B>> {
        self.kv.as_ref()
    }

    /// The DeltaNets' convolution inputs and recurrent states, `[conv0, s0, conv1, s1, ...]`.
    pub fn recurrent(&self) -> &[Tensor<B, 4>] {
        &self.recurrent
    }

    fn kv_tensors(&self) -> usize {
        self.kv.as_ref().map_or(0, |kv| 2 * kv.layers())
    }
}

impl<B: Backend> FixedShapeCache<B> for HybridCache<B> {
    fn max_len(&self) -> usize {
        self.max_len
    }

    /// The keys and values, `[k0, v0, ...]` of the attention layers, then
    /// [`HybridCache::recurrent`].
    fn state(&self) -> Vec<Tensor<B, 4>> {
        let mut state = self.kv.as_ref().map_or_else(Vec::new, |kv| kv.state());
        state.extend(self.recurrent.iter().cloned());
        state
    }

    fn set_state(&mut self, mut state: Vec<Tensor<B, 4>>) {
        let recurrent = state.split_off(self.kv_tensors());
        assert_eq!(
            recurrent.len(),
            self.recurrent.len(),
            "a state tensor a layer side"
        );
        for (new, old) in recurrent.iter().zip(&self.recurrent) {
            assert_eq!(new.dims(), old.dims(), "the recurrent state's shape");
        }
        self.recurrent = recurrent;
        if let Some(kv) = &mut self.kv {
            kv.set_state(state);
        }
    }

    /// The DeltaNets'.
    fn running(&self) -> Vec<usize> {
        let at = self.kv_tensors();
        (at..at + self.recurrent.len()).collect()
    }
}

/// Where a fixed-shape pass's tokens are.
#[derive(Clone)]
pub(crate) enum At<B: Backend> {
    /// One token at this position (`[1]`).
    Step(Tensor<B, 1, Int>),
    /// A chunk from `start` (`[1]`) whose prompt ends at row `last` (`[1]`); with `mask` false, its
    /// padding rows run through the recurrence as tokens (wrong by construction: the negative
    /// control of [`Padding`]).
    Chunk {
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        mask: bool,
    },
    /// Tokens from `start` (`[1]`, not 0) that may yet be refused ([`GatedDeltaNet::forward_held`]).
    Held { start: Tensor<B, 1, Int> },
}

impl<B: Backend> Qwen35<B> {
    /// An empty [`HybridCache`] for `max_len` positions: keys and values in `dtype` (laid out as
    /// [`CacheLayout::for_heads`] says), the convolutions' inputs in their taps' dtype, the
    /// recurrent states in F32.
    pub fn hybrid_cache(&self, max_len: usize, dtype: DType, device: &B::Device) -> HybridCache<B> {
        self.hybrid_cache_as(max_len, dtype, dtype, device)
    }

    /// [`Self::hybrid_cache`] with the keys and values in `kv` and the rotary table in the
    /// stream's `dtype` (a BF16 cache beside an F32 stream: the performance contract's).
    pub fn hybrid_cache_as(
        &self,
        max_len: usize,
        dtype: DType,
        kv: DType,
        device: &B::Device,
    ) -> HybridCache<B> {
        let convs = self
            .layers
            .iter()
            .filter_map(|layer| layer.linear_attn.as_ref())
            .map(|net| net.conv1d.val().dtype());
        HybridCache::new(
            &self.config,
            0..self.config.layers,
            convs,
            max_len,
            dtype,
            (kv, false),
            None,
            device,
        )
    }

    /// One fixed-shape pass over `cache`: the embedded `x` (`[1, t, hidden]`) at `at`, attending
    /// to the cache's first `len` positions. The logits `[1, vocab]` of the step's token or the
    /// chunk's row `last`, and the new state. Each row's arithmetic is [`Self::forward`]'s.
    fn fixed(
        &self,
        mut x: Tensor<B, 3>,
        at: At<B>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let cfg = &self.config;
        let [n, t, hidden] = x.dims();
        let max_len = cache.max_len;
        assert!(
            n == 1 && hidden == cfg.hidden && t <= len && len <= max_len,
            "{t} tokens attending to {len} of {max_len} positions"
        );
        let dtype = cache.rope.tables().0.dtype();
        if x.dtype() != dtype {
            x = x.cast(dtype);
        }
        let (at_all, recurrent) = cache.fixed_at(cfg, &at, t, len, true);

        let kv = cache.kv.as_ref().map_or_else(Vec::new, |kv| kv.state());
        let (mut kv_new, mut rec_new) = (Vec::with_capacity(kv.len()), Vec::new());
        let (mut kv_at, mut rec_at) = (0, 0);
        for layer in &self.layers {
            let (a, b) = if layer.self_attn.is_some() {
                kv_at += 2;
                (kv[kv_at - 2].clone(), kv[kv_at - 1].clone())
            } else {
                rec_at += 2;
                (recurrent[rec_at - 2].clone(), recurrent[rec_at - 1].clone())
            };
            let (y, [a, b]) = layer.forward_fixed(cfg, x, [a, b], &at_all);
            x = y;
            if layer.self_attn.is_some() {
                kv_new.extend([a, b]);
            } else {
                rec_new.extend([a, b]);
            }
        }
        let normed = self.norm.forward(x);
        let row = match at {
            At::Held { .. } => unreachable!("Qwen3.5 runs no pass of guesses"),
            At::Step(_) => normed.reshape([1, hidden]),
            At::Chunk { last, .. } => normed
                .reshape([t, hidden])
                .select(0, last)
                .reshape([1, hidden]),
        };
        kv_new.extend(rec_new);
        (self.project_out(row), kv_new)
    }

    /// [`crate::generate::FixedShapeDecoder::chunk`] with the padding rows run through the
    /// recurrence as tokens when `mask` is false: wrong by construction for a padded chunk, the
    /// negative control of the padding mask ([`UnmaskedPadding`]).
    fn fixed_chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &HybridCache<B>,
        mask: bool,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let x = self.embed(tokens);
        self.fixed(x, At::Chunk { start, last, mask }, len, cache)
    }
}

impl<B: Backend> FixedShapeDecoder<B> for Qwen35<B> {
    type Cache = HybridCache<B>;

    fn numerics(&self) -> Option<burn_tt::Numerics> {
        self.numerics
    }

    /// All that is skipped as no parameter. A model of random weights keeps none.
    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        (!self.files.is_empty()).then(|| burn_tt::snapshot::Identity {
            model: format!(
                "Qwen35 {:?} {:?} {:?} {:?}",
                self.config, self.numerics, self.stream, self.kv
            ),
            files: self.files.clone(),
        })
    }

    /// A cache whose keys and values are in the contract's dtype ([`Qwen35::kv_dtype`]), its
    /// rotary table in the stream's.
    fn new_cache(&self, max_len: usize, device: &B::Device) -> HybridCache<B> {
        self.hybrid_cache_as(max_len, self.stream_dtype(), self.kv_dtype(), device)
    }

    fn chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.fixed_chunk(tokens, start, last, len, cache, true)
    }

    fn step(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let x = self.embed(token);
        self.fixed(x, At::Step(position), len, cache)
    }
}

/// A [`Qwen35`] whose chunks run their padding rows through the DeltaNets' recurrence and
/// convolution as if they were prompt tokens: what a hybrid cache without the padding mask would
/// compute, wrong by construction for a prompt that pads a chunk. The negative control of the mask
/// (`step263_qwen35_traced`).
#[doc(hidden)]
pub struct UnmaskedPadding<'a, B: Backend>(pub &'a Qwen35<B>);

impl<B: Backend> FixedShapeDecoder<B> for UnmaskedPadding<'_, B> {
    type Cache = HybridCache<B>;

    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        None
    }

    fn new_cache(&self, max_len: usize, device: &B::Device) -> HybridCache<B> {
        self.0.new_cache(max_len, device)
    }

    fn chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.0.fixed_chunk(tokens, start, last, len, cache, false)
    }

    fn step(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.0.step(token, position, len, cache)
    }
}

#[cfg(test)]
fn ids<B: Backend>(tokens: &[i32], device: &B::Device) -> Tensor<B, 2, Int> {
    Tensor::from_data(
        burn::tensor::TensorData::new(tokens.to_vec(), [1, tokens.len()]),
        device,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_flex::{Flex, FlexDevice};

    /// Every part at a few dimensions: two DeltaNets with grouped key heads and two full-attention
    /// layers with grouped key/value heads and half of each head rotated.
    const TINY: Qwen35Config = Qwen35Config {
        hidden: 32,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        rotary_dim: 4,
        rope_theta: 10_000.0,
        linear_k_heads: 2,
        linear_k_dim: 8,
        linear_v_heads: 4,
        linear_v_dim: 4,
        conv_kernel: 4,
        full_every: 2,
        ff: 48,
        vocab: 64,
        layers: 4,
        model_layers: 4,
        eps: 1e-6,
        tied_head: true,
        output_gate: GateActivation::Silu,
    };

    /// A pipeline's stage names its layers by the model's numbers and counts only its own, so each
    /// card's profile scales to the whole model.
    #[test]
    fn a_stages_layers_are_the_models() {
        // Every fourth of 32 layers is attention; the stage holds layers 2 to 6, so only its
        // second (the model's layer 3) is.
        let kinds: Vec<_> = (2..7).map(|i| QWEN3_5_4B.layer_kind(i, 2..7)).collect();
        let linear = ("deltanet", 4, 24);
        assert_eq!(kinds, [linear, ("attention", 1, 8), linear, linear, linear]);
        // A run of the first four layers is scaled to all 32.
        let run = QWEN3_5_4B.with_layers(4);
        assert_eq!(run.layer_kind(3, 0..run.layers), ("attention", 1, 8));
        assert_eq!(run.layer_kind(0, 0..run.layers), ("deltanet", 3, 24));
    }

    fn logits(model: &Qwen35<Flex>, state: &mut State<Flex>, ids: &[i32]) -> Vec<f32> {
        model
            .forward(super::ids(ids, &FlexDevice), state, DType::F32)
            .into_data()
            .to_vec::<f32>()
            .unwrap()
    }

    /// The state a prompt leaves (every DeltaNet's convolution inputs and recurrence, every
    /// attention layer's keys and values) is what feeding its tokens one at a time leaves: the
    /// last token's logits agree. They are the same F32 operations on the same values, the
    /// attention's and the projections' sums taken over other shapes, so they agree to a few
    /// rounding errors of the logits' size (measured: below 1e-6 here); a state carried wrongly
    /// (a convolution tap off by a token, a decay applied twice) moves them by tenths.
    #[test]
    fn a_prompt_at_once_leaves_the_state_its_tokens_one_at_a_time_do() {
        let model = Qwen35::<Flex>::new(&TINY, &FlexDevice);
        let prompt = [3, 17, 42, 5, 9, 60, 1];

        let mut whole = model.state(prompt.len(), DType::F32, &FlexDevice);
        let at_once = logits(&model, &mut whole, &prompt);

        let mut stepped = model.state(prompt.len(), DType::F32, &FlexDevice);
        let mut one_at_a_time = Vec::new();
        for &token in &prompt {
            one_at_a_time = logits(&model, &mut stepped, &[token]);
        }
        let worst = at_once
            .iter()
            .zip(&one_at_a_time)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("largest logit difference: {worst:e}");
        assert!(worst < 1e-4, "{worst}");

        // The control: a prompt with one token changed predicts something else, so the
        // comparison above can fail.
        let mut other = model.state(prompt.len(), DType::F32, &FlexDevice);
        let mut changed = prompt;
        changed[2] = 43;
        let moved = logits(&model, &mut other, &changed)
            .iter()
            .zip(&at_once)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(moved > 1e-3, "{moved}");
    }

    fn worst(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    }

    /// The fixed-shape schedule over a [`HybridCache`] (chunks of 4 and 8, the last one padded,
    /// then a step a token) predicts what the growing state does, at prompt lengths that pad a
    /// chunk by 1, 3 and 3 rows and one that fills it. The same operations on the same values
    /// a row, summed over other shapes: agreement to rounding (measured below 1e-6).
    ///
    /// The control: without the padding mask, a padded chunk's padding rows run through the
    /// recurrence and the convolution as tokens, and every decode step after it is wrong by tenths
    /// (the prompt's own logits are not: no row reads a later one).
    #[test]
    fn the_hybrid_cache_steps_as_the_growing_state_does() {
        use crate::generate::{generate_fixed, Shapes};
        let model = Qwen35::<Flex>::new(&TINY, &FlexDevice);
        let prepared = model.clone().prepared();
        let shapes = Shapes::new(16, &[4, 8]);
        let steps = 4;
        let pairs: Vec<(&Qwen35<Flex>, i32)> = [&model, &prepared]
            .into_iter()
            .flat_map(|m| [3, 4, 5, 9].map(move |len| (m, len)))
            .collect();
        for (model, len) in pairs {
            let prompt: Vec<i32> = (0..len).map(|i| (7 + 13 * i * i) % 64).collect();
            let growing = model.generate(&prompt, steps, Precision::F32, &FlexDevice);
            let fixed = generate_fixed(model, &prompt, steps, &shapes, &FlexDevice).unwrap();
            let w = worst(&growing.logits, &fixed.logits);
            eprintln!("prompt {len}: largest logit difference {w:e}");
            assert!(w < 1e-4, "prompt {len}: {w}");
            assert_eq!(growing.tokens, fixed.tokens, "prompt {len}");
            if len != 4 {
                let unmasked = generate_fixed(
                    &UnmaskedPadding(model),
                    &prompt,
                    steps,
                    &shapes,
                    &FlexDevice,
                )
                .unwrap();
                let prefill = worst(&growing.logits[..1], &unmasked.logits[..1]);
                let decode = worst(&growing.logits[1..], &unmasked.logits[1..]);
                eprintln!("prompt {len} unmasked: prefill {prefill:e}, decode {decode:e}");
                assert!(prefill < 1e-4 && decode > 1e-3, "{prefill} {decode}");
            }
        }
    }

    /// A chunk from position 0 starts from zeros whatever the cache held: a prompt fed after
    /// another, on the same cache, predicts what it does on a fresh one, bit for bit.
    #[test]
    fn a_prompt_from_position_zero_forgets_the_last() {
        let model = Qwen35::<Flex>::new(&TINY, &FlexDevice);
        let int = |v: i32| Tensor::<Flex, 1, Int>::from_data([v], &FlexDevice);
        let run = |cache: &mut HybridCache<Flex>, prompt: &[i32]| -> Vec<f32> {
            let (logits, state) = model.chunk(
                super::ids(prompt, &FlexDevice),
                int(0),
                int(prompt.len() as i32 - 1),
                16,
                cache,
            );
            cache.set_state(state);
            let (logits2, state) = model.step(
                super::ids(&[5], &FlexDevice),
                int(prompt.len() as i32),
                16,
                cache,
            );
            cache.set_state(state);
            let mut v = logits.into_data().to_vec::<f32>().unwrap();
            v.extend(logits2.into_data().to_vec::<f32>().unwrap());
            v
        };
        let mut fresh = model.new_cache(16, &FlexDevice);
        let want = run(&mut fresh, &[9, 8, 7, 6]);
        let mut used = model.new_cache(16, &FlexDevice);
        let other = run(&mut used, &[1, 2, 3, 4]);
        let got = run(&mut used, &[9, 8, 7, 6]);
        assert_eq!(got, want);
        assert_ne!(other, want);
    }

    /// [`Qwen35::prepared`] (the constants made once, the products fused) predicts what the model
    /// did: on burn-flex the same arithmetic (measured: identical), the products' columns computed
    /// apart or side by side.
    #[test]
    fn a_prepared_model_predicts_what_it_did() {
        let model = Qwen35::<Flex>::new(&TINY, &FlexDevice);
        let prompt = [3, 17, 42, 5, 9];
        let want = model.generate(&prompt, 4, Precision::F32, &FlexDevice);
        let prepared = model.clone().prepared();
        assert!(prepared.layers.iter().all(|l| l.mlp.gate_up.is_some()
            && l.self_attn.as_ref().is_none_or(|a| a.qkv.is_some())
            && l.linear_attn.as_ref().is_none_or(|n| n.in_proj.is_some())));
        let got = prepared.generate(&prompt, 4, Precision::F32, &FlexDevice);
        let w = worst(&want.logits, &got.logits);
        eprintln!("prepared: largest logit difference {w:e}");
        assert!(w < 1e-5, "{w}");
        assert_eq!(want.tokens, got.tokens);
    }

    #[test]
    fn the_layers_alternate_as_the_configuration_says() {
        let model = Qwen35::<Flex>::new(&QWEN3_5_4B.with_layers(8), &FlexDevice);
        let full: Vec<usize> = (0..8)
            .filter(|&i| model.layers[i].self_attn.is_some())
            .collect();
        assert_eq!(full, [3, 7]);
        assert!(model
            .layers
            .iter()
            .all(|l| l.self_attn.is_some() != l.linear_attn.is_some()));
    }
}

#[cfg(test)]
mod chunkwise_tests {
    use super::*;
    use crate::delta_bound::{chunkwise_head, sequential_head, Bounded, Units};
    use burn_flex::{Flex, FlexDevice};

    struct Case {
        kh: usize,
        kd: usize,
        vh: usize,
        vd: usize,
        t: usize,
        /// Rows past this are padding (log decay 0, write strength 0).
        fed: usize,
    }

    fn values(x: &Tensor<Flex, 4>) -> Vec<f32> {
        x.to_data().to_vec::<f32>().unwrap()
    }

    /// Inputs as the model makes them: unit keys and queries (the queries scaled by
    /// `kd^-0.5`), log decays in [-0.3, 0] (long memory) with one row's near the bottom of `exp`'s
    /// range (-30), write strengths in (0, 1) with one row's 0 and one's 1, padding rows past
    /// `fed`. `alike`: every key the same direction but for a tenth's noise, so that the inverse's
    /// high powers count (the doubling's negative control).
    fn inputs(c: &Case, seed: u64, alike: bool) -> [Tensor<Flex, 4>; 6] {
        let d = FlexDevice;
        // A stream of its own (splitmix64), not flex's process-wide one, which tests running
        // beside this one draw from too.
        let state = std::cell::Cell::new(seed);
        let next = || {
            let x = state.get().wrapping_add(0x9E37_79B9_7F4A_7C15);
            state.set(x);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let uniform = |n: usize, lo: f64, hi: f64| -> Vec<f32> {
            (0..n).map(|_| (lo + (hi - lo) * next()) as f32).collect()
        };
        let unit = |x: Tensor<Flex, 4>| {
            let n = (x.clone() * x.clone()).sum_dim(3).sqrt();
            x / n
        };
        // Box-Muller.
        let normal = |shape: [usize; 4]| {
            let n = shape.iter().product::<usize>();
            let x: Vec<f32> = (0..n)
                .map(|_| {
                    let (a, b) = (1.0 - next(), next());
                    ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
                })
                .collect();
            Tensor::<Flex, 4>::from_data(TensorData::new(x, shape), &d)
        };
        let q = unit(normal([1, c.t, c.kh, c.kd])).mul_scalar((c.kd as f64).powf(-0.5));
        let k = match alike {
            false => unit(normal([1, c.t, c.kh, c.kd])),
            true => unit(
                normal([1, 1, c.kh, c.kd]).expand([1, c.t, c.kh, c.kd])
                    + normal([1, c.t, c.kh, c.kd]).mul_scalar(0.1),
            ),
        };
        let v = normal([1, c.t, c.vh, c.vd]);
        let s = normal([1, c.vh, c.kd, c.vd]).mul_scalar(0.3);
        let mut g = uniform(c.t * c.vh, -0.3, 0.0);
        let mut beta = uniform(c.t * c.vh, 0.0, 1.0);
        for h in 0..c.vh {
            g[3 * c.vh + h] = -30.0;
            beta[5 * c.vh + h] = 0.0;
            beta[6 * c.vh + h] = 1.0;
            for r in c.fed..c.t {
                g[r * c.vh + h] = 0.0;
                beta[r * c.vh + h] = 0.0;
            }
        }
        let scalars =
            |x: Vec<f32>| Tensor::<Flex, 4>::from_data(TensorData::new(x, [1, c.t, c.vh, 1]), &d);
        [s, q, k, v, scalars(g), scalars(beta)]
    }

    /// Value head `h`'s inputs as [`Bounded`] exact values.
    fn head(c: &Case, x: &[Tensor<Flex, 4>; 6], h: usize) -> [Bounded; 6] {
        let kh = h / (c.vh / c.kh);
        let f = |x: &Tensor<Flex, 4>| values(x).into_iter().map(f64::from).collect::<Vec<_>>();
        let [s, q, k, v, g, beta] = x;
        let pick = |all: Vec<f64>, heads: usize, which: usize, width: usize| -> Vec<f64> {
            (0..c.t)
                .flat_map(|r| {
                    all[(r * heads + which) * width..(r * heads + which + 1) * width].to_vec()
                })
                .collect()
        };
        let s = f(s)[h * c.kd * c.vd..(h + 1) * c.kd * c.vd].to_vec();
        [
            Bounded::exact(c.kd, c.vd, s),
            Bounded::exact(c.t, c.kd, pick(f(q), c.kh, kh, c.kd)),
            Bounded::exact(c.t, c.kd, pick(f(k), c.kh, kh, c.kd)),
            Bounded::exact(c.t, c.vd, pick(f(v), c.vh, h, c.vd)),
            Bounded::exact(c.t, 1, pick(f(g), c.vh, h, 1)),
            Bounded::exact(c.t, 1, pick(f(beta), c.vh, h, 1)),
        ]
    }

    /// The flex evaluation's outputs `[t, vh, vd]` and state `[vh, kd, vd]` against each head's
    /// bound: the worst ratio of distance to bound over all heads (at most 1 where it holds).
    fn worst(
        c: &Case,
        x: &[Tensor<Flex, 4>; 6],
        out: &[f32],
        state: &[f32],
        block: usize,
        less: usize,
    ) -> f64 {
        let mut worst = 0.0f64;
        for h in 0..c.vh {
            let [s, q, k, v, g, beta] = head(c, x, h);
            let (o, s_after) =
                chunkwise_head(&s, &q, &k, &v, &g, &beta, block, less, Units::FLEX_F32);
            let got_o: Vec<f64> = (0..c.t)
                .flat_map(|r| {
                    out[(r * c.vh + h) * c.vd..(r * c.vh + h + 1) * c.vd]
                        .iter()
                        .map(|&x| x as f64)
                })
                .collect();
            let got_s: Vec<f64> = state[h * c.kd * c.vd..(h + 1) * c.kd * c.vd]
                .iter()
                .map(|&x| x as f64)
                .collect();
            worst = worst
                .max(o.worst_against(&got_o).0)
                .max(s_after.worst_against(&got_s).0);
            // The bound's f64 value is the token-at-a-time rule's, to f64's rounding.
            if less == 0 {
                let (so, ss) = sequential_head(&s.v, &q.v, &k.v, &v.v, &g.v, &beta.v, c.kd, c.vd);
                assert!(o.worst_against(&so).0 <= 1.0 && s_after.worst_against(&ss).0 <= 1.0);
            }
        }
        worst
    }

    fn run(x: &[Tensor<Flex, 4>; 6], c: &Case, block: usize) -> (Vec<f32>, Vec<f32>) {
        let [s, q, k, v, g, beta] = x.clone();
        let mut s = s;
        let g = g.reshape([1, c.t, c.vh]);
        let beta = beta.reshape([1, c.t, c.vh]);
        let o = delta_rule_chunkwise(&mut s, q, k, v, g, beta, block);
        (values(&o), values(&s))
    }

    fn run_blocks(x: &[Tensor<Flex, 4>; 6], c: &Case) -> (Vec<f32>, Vec<f32>) {
        let [s, q, k, v, g, beta] = x.clone();
        let mut s = s;
        let g = g.reshape([1, c.t, c.vh]);
        let beta = beta.reshape([1, c.t, c.vh]);
        let o = delta_rule_blocks(&mut s, q, k, v, g, beta);
        (values(&o), values(&s))
    }

    /// The worst `|a - b|` over the bound `2 e` of the chunkwise rule at blocks of 32, outputs and
    /// state over every head (at most 1 where both are evaluations within the bound).
    fn apart(
        c: &Case,
        x: &[Tensor<Flex, 4>; 6],
        a: &(Vec<f32>, Vec<f32>),
        b: &(Vec<f32>, Vec<f32>),
    ) -> f64 {
        let mut worst = 0f64;
        for h in 0..c.vh {
            let [s, q, k, v, g, beta] = head(c, x, h);
            let (o, s_after) = chunkwise_head(
                &s,
                &q,
                &k,
                &v,
                &g,
                &beta,
                DELTA_BLOCK_ROWS,
                0,
                Units::FLEX_F32,
            );
            let outs = |all: &[f32]| -> Vec<f64> {
                (0..c.t)
                    .flat_map(|r| {
                        all[(r * c.vh + h) * c.vd..(r * c.vh + h + 1) * c.vd]
                            .iter()
                            .map(|&x| x as f64)
                    })
                    .collect()
            };
            let state = |all: &[f32]| -> Vec<f64> {
                all[h * c.kd * c.vd..(h + 1) * c.kd * c.vd]
                    .iter()
                    .map(|&x| x as f64)
                    .collect()
            };
            for (bound, x, y) in [
                (&o, outs(&a.0), outs(&b.0)),
                (&s_after, state(&a.1), state(&b.1)),
            ] {
                for i in 0..x.len() {
                    let d = (x[i] - y[i]).abs();
                    if d > 0.0 {
                        worst = worst.max(d / (2.0 * bound.e[i]));
                    }
                }
            }
        }
        worst
    }

    /// Q3: the chunkwise rule as a wide part and an in-order part ([`delta_rule_blocks`], on flex
    /// its in-order part composed) lies within the derived bound of the exact value at blocks of
    /// 32, and within the bound's `2 e` of the oracle ([`delta_rule_chunkwise`] at 32) and of the
    /// token-at-a-time composition ([`delta_rule_composed`]): the toy's heads and Qwen4's head
    /// shape, a chunk not a multiple of 32 (its rows padded), padding rows, a decay near `exp`'s
    /// floor, write strengths 0 and 1, keys unrelated and alike. Negative controls, each outside
    /// the bound: a head's `gamma` 1 (not decayed), two blocks run out of order, and two adjacent
    /// rows' decays swapped.
    #[test]
    fn the_blocked_delta_rule_is_the_chunkwise_rule_within_its_bound() {
        let cases = [
            Case {
                kh: 2,
                kd: 8,
                vh: 4,
                vd: 4,
                t: 37,
                fed: 33,
            },
            Case {
                kh: 1,
                kd: 128,
                vh: 2,
                vd: 128,
                t: 70,
                fed: 66,
            },
        ];
        for (n, c) in cases.iter().enumerate() {
            for alike in [false, true] {
                let x = inputs(c, 17 + n as u64, alike);
                let blocks = run_blocks(&x, c);
                let w = worst(c, &x, &blocks.0, &blocks.1, DELTA_BLOCK_ROWS, 0);
                let oracle = run(&x, c, DELTA_BLOCK_ROWS);
                let composed = {
                    let [s, q, k, v, g, beta] = x.clone();
                    let mut s = s;
                    let decay = g.reshape([1, c.t, c.vh]).exp();
                    let o =
                        delta_rule_composed(&mut s, q, k, v, decay, beta.reshape([1, c.t, c.vh]));
                    (values(&o), values(&s))
                };
                let (wo, wc) = (
                    apart(c, &x, &blocks, &oracle),
                    apart(c, &x, &blocks, &composed),
                );
                eprintln!(
                    "kd {} alike {alike}: {w:.3e} of the bound; {wo:.3e} from the oracle, {wc:.3e} \
                     from the composition",
                    c.kd
                );
                assert!(w <= 1.0, "kd {} alike {alike}: {w} of the bound", c.kd);
                assert!(wo <= 1.0, "kd {} alike {alike}: {wo} from the oracle", c.kd);
                assert!(
                    wc <= 1.0,
                    "kd {} alike {alike}: {wc} from the composition",
                    c.kd
                );
            }
            // The in-order part fed wrong: one block's `gamma`, and blocks 0 and 1
            // swapped (every operand of theirs).
            let x = inputs(c, 17 + n as u64, false);
            let [s, q, k, v, g, beta] = x.clone();
            let parts = delta_blocks_wide(
                q,
                k,
                v,
                g.reshape([1, c.t, c.vh]),
                beta.reshape([1, c.t, c.vh]),
            );
            let fed = |parts: &DeltaBlocks<Flex>| {
                let mut s = s.clone();
                let o = delta_blocks_composed(&mut s, parts).swap_dims(1, 2).slice([
                    0..1,
                    0..c.t,
                    0..c.vh,
                    0..c.vd,
                ]);
                (values(&o), values(&s))
            };
            let good = fed(&parts);
            let w = worst(c, &x, &good.0, &good.1, DELTA_BLOCK_ROWS, 0);
            assert!(
                w <= 1.0,
                "kd {}: the parts composed, {w} of the bound",
                c.kd
            );
            let tp = parts.w.dims()[2];
            // Head 0's blocks not decayed (`gamma` 1: the state carried whole), and block 1's
            // `gamma` moved by a relative `d` (the resolution: printed, not asserted).
            let with_gamma =
                |b: std::ops::Range<usize>, f: &dyn Fn(Tensor<Flex, 4>) -> Tensor<Flex, 4>| {
                    let at = [0..1, 0..1, b.start * 32..b.end * 32, 0..1];
                    let moved = DeltaBlocks {
                        gamma: parts
                            .gamma
                            .clone()
                            .slice_assign(at.clone(), f(parts.gamma.clone().slice(at))),
                        ..parts.clone()
                    };
                    let bad = fed(&moved);
                    worst(c, &x, &bad.0, &bad.1, DELTA_BLOCK_ROWS, 0)
                };
            let w = with_gamma(0..tp / 32, &|g| g.ones_like());
            eprintln!("kd {}: head 0's gamma 1 {w:.3e} of the bound", c.kd);
            assert!(w > 1.0, "kd {}: head 0's gamma 1 passes ({w})", c.kd);
            for d in [1e-3f64, 1e-2, 1e-1] {
                let w = with_gamma(1..2, &|g| g.mul_scalar(1.0 + d));
                eprintln!(
                    "kd {}: a block's gamma moved by {d} {w:.3e} of the bound",
                    c.kd
                );
            }
            let swap = |t: &Tensor<Flex, 4>, rows: usize| {
                let [a, b, _, d] = t.dims();
                let mut parts = vec![
                    t.clone().slice([0..a, 0..b, rows..2 * rows, 0..d]),
                    t.clone().slice([0..a, 0..b, 0..rows, 0..d]),
                ];
                if t.dims()[2] > 2 * rows {
                    parts.push(t.clone().slice([0..a, 0..b, 2 * rows..t.dims()[2], 0..d]));
                }
                Tensor::cat(parts, 2)
            };
            assert!(tp >= 64, "two blocks to swap");
            let swapped = DeltaBlocks {
                w: swap(&parts.w, 32),
                u: swap(&parts.u, 32),
                qg: swap(&parts.qg, 32),
                p: swap(&parts.p, 32),
                kdt: swap(&parts.kdt, c.kd),
                gamma: swap(&parts.gamma, 32),
            };
            let bad = fed(&swapped);
            let w = worst(c, &x, &bad.0, &bad.1, DELTA_BLOCK_ROWS, 0);
            eprintln!("kd {}: two blocks out of order {w:.3e} of the bound", c.kd);
            assert!(w > 1.0, "kd {}: blocks out of order pass ({w})", c.kd);
            let mut gs = values(&x[4]);
            gs.swap(10 * c.vh, 11 * c.vh);
            let mut moved = x.clone();
            moved[4] = Tensor::from_data(TensorData::new(gs, [1, c.t, c.vh, 1]), &FlexDevice);
            let bad = run_blocks(&moved, c);
            let w = worst(c, &x, &bad.0, &bad.1, DELTA_BLOCK_ROWS, 0);
            eprintln!("kd {}: two decays swapped {w:.3e} of the bound", c.kd);
            assert!(w > 1.0, "kd {}: two swapped decays pass ({w})", c.kd);
        }
    }

    /// 6.13a: the chunkwise rule on flex lies within its derived bound of the exact value (the
    /// token-at-a-time rule's), for the toy's heads and Qwen4's head shape, blocks of 1 (the
    /// token-at-a-time rule), 7 (a chunk not a multiple of the block), 16 and 64, a decay near
    /// `exp`'s floor, write strengths 0 and 1 and padding rows. Negative controls: a decay moved
    /// by 1e-3 on one row, and the inverse one doubling short, fall outside it.
    #[test]
    fn the_chunkwise_delta_rule_is_the_token_at_a_time_rule_within_its_bound() {
        let cases = [
            Case {
                kh: 2,
                kd: 8,
                vh: 4,
                vd: 4,
                t: 37,
                fed: 33,
            },
            Case {
                kh: 1,
                kd: 128,
                vh: 2,
                vd: 128,
                t: 70,
                fed: 66,
            },
        ];
        for (n, c) in cases.iter().enumerate() {
            let x = inputs(c, 7 + n as u64, false);
            for block in [1usize, 7, 16, 64] {
                let (o, s) = run(&x, c, block);
                let w = worst(c, &x, &o, &s, block, 0);
                eprintln!("kd {} block {block}: worst {w:.3e} of the bound", c.kd);
                assert!(w <= 1.0, "kd {}, block {block}: {w} of the bound", c.kd);
            }
            // The inverse one doubling short (a block of 4 needs 1: `I + N` alone), on keys alike.
            let alike = inputs(c, 70 + n as u64, true);
            let (o, s) = run(&alike, c, 4);
            assert!(
                worst(c, &alike, &o, &s, 4, 0) <= 1.0,
                "kd {}: keys alike",
                c.kd
            );
            let w = worst(c, &alike, &o, &s, 4, 1);
            eprintln!("kd {}: one doubling short {w:.3e} of the bound", c.kd);
            assert!(w > 1.0, "kd {}: one doubling short passes ({w})", c.kd);
            // Two adjacent rows' decays swapped (a decay a row out of step), and the resolution:
            // one row's decay moved by `d` (printed, not asserted).
            let with_g = |edit: &dyn Fn(&mut Vec<f32>)| {
                let mut moved = x.clone();
                let mut g = values(&moved[4]);
                edit(&mut g);
                moved[4] = Tensor::from_data(TensorData::new(g, [1, c.t, c.vh, 1]), &FlexDevice);
                let (o, s) = run(&moved, c, 16);
                worst(c, &x, &o, &s, 16, 0)
            };
            let w = with_g(&|g| g.swap(10 * c.vh, 11 * c.vh));
            eprintln!("kd {}: two decays swapped {w:.3e} of the bound", c.kd);
            assert!(w > 1.0, "kd {}: two swapped decays pass ({w})", c.kd);
            for d in [1e-3f32, 1e-2, 3e-2] {
                let w = with_g(&|g| g[10 * c.vh] += d);
                eprintln!("kd {}: a decay moved by {d} {w:.3e} of the bound", c.kd);
            }
        }
    }
}
