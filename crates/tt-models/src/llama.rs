//! A decoder-only Llama-architecture language model, its shape a [`LlamaConfig`]: pre-norm layers
//! of grouped-query attention with rotary position embeddings and a SwiGLU MLP, the output head
//! either the embedding table (`tie_word_embeddings`) or an `lm_head`. SmolLM2-135M
//! ([`SMOLLM2_135M`]) is the checkpoint the gates load; the code is the architecture's, not that
//! model's.
//!
//! Written with Burn's own `Embedding`, `Linear` and `RmsNorm`, so it exercises what a real model
//! uses: RMSNorm, SiLU, RoPE (`sin` and `cos` computed on the device from the positions),
//! `cat`/`slice` for the rotation, and a key/value cache kept in preallocated tensors. Two caches:
//! a growing one filled with `slice_assign` at host positions ([`Llama::forward`], the eager
//! reference), and a [`FixedCache`] whose steps have the same shapes at every position
//! ([`Llama::step_fixed`], [`Llama::step_chunk`]), so they can be traced
//! ([`crate::generate::TracedGenerator`]).
//!
//! Field names follow the HuggingFace checkpoints, so only the `model.` prefix and the norms'
//! `weight` need remapping on load (`Layout::remaps`: Burn's `RmsNorm` calls its scale `gamma`, and
//! `burn-store`'s PyTorch adapter renames only batch, layer and group norms).
//!
//! A checkpoint in BF16 stays so under [`Precision::Bf16`], and every activation follows;
//! [`Precision::F32`] widens each parameter once after loading (lossless), which is what makes a
//! comparison with burn-flex a comparison of the same arithmetic on the same values.

use burn::module::{Module, ModuleMapper, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::tensor::activation::silu;
use burn::tensor::backend::Backend;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{DType, Int, Tensor, TensorData};

pub use crate::generate::Generation;
use crate::generate::{argmax, FixedShapeCache, FixedShapeDecoder};
use crate::kv_cache::{CacheLayout, FixedCache, FixedWrite};
use crate::load::{load_safetensors, weights_path, Layout, LoadError, Loaded};
use crate::rope::Rope;

/// The shape of a Llama-architecture model: what differs between SmolLM2, Llama 2 and 3,
/// Mistral (bar its sliding window) and their kin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LlamaConfig {
    /// The residual stream's width.
    pub hidden: usize,
    /// Query heads, key/value heads (grouped-query attention when fewer), and each head's width.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// The MLP's inner width.
    pub ff: usize,
    pub vocab: usize,
    pub layers: usize,
    pub rope_theta: f64,
    /// RMSNorm's epsilon.
    pub eps: f64,
    /// The output projection is the embedding table (`tie_word_embeddings`), not an `lm_head`.
    pub tied_head: bool,
}

/// SmolLM2-135M (`HuggingFaceTB/SmolLM2-135M`): 30 layers of 9 query and 3 key/value heads of 64,
/// a 49,152-token vocabulary, the head tied to the embedding.
pub const SMOLLM2_135M: LlamaConfig = LlamaConfig {
    hidden: 576,
    heads: 9,
    kv_heads: 3,
    head_dim: 64,
    ff: 1536,
    vocab: 49_152,
    layers: 30,
    rope_theta: 100_000.0,
    eps: 1e-5,
    tied_head: true,
};

/// SmolLM2-1.7B-Instruct (`HuggingFaceTB/SmolLM2-1.7B-Instruct`): 24 layers of 32 query and 32
/// key/value heads of 64 (multi-head attention), width 2048, an MLP of 8,192, SmolLM2's
/// 49,152-token vocabulary, the head tied to the embedding. Checked against the checkpoint's
/// `config.json` by `crates/tt-models/reference/llama_reference.py`
/// (`tests/llama_1_7b_host.rs`).
pub const SMOLLM2_1_7B_INSTRUCT: LlamaConfig = LlamaConfig {
    hidden: 2048,
    heads: 32,
    kv_heads: 32,
    head_dim: 64,
    ff: 8192,
    vocab: 49_152,
    layers: 24,
    rope_theta: 130_000.0,
    eps: 1e-5,
    tied_head: true,
};

impl LlamaConfig {
    /// The same architecture with its first `layers` layers.
    pub fn with_layers(self, layers: usize) -> Self {
        Self { layers, ..self }
    }

    /// Query heads that share a key/value head.
    pub fn groups(&self) -> usize {
        self.heads / self.kv_heads
    }

    fn check(&self) {
        assert!(
            self.layers >= 1 && self.heads >= 1 && self.kv_heads >= 1,
            "{self:?}"
        );
        assert!(
            self.heads % self.kv_heads == 0,
            "{} query heads do not group over {} key/value heads",
            self.heads,
            self.kv_heads
        );
        assert!(
            self.head_dim % 2 == 0,
            "a rotary head of odd width {}",
            self.head_dim
        );
    }
}

/// The dtype the model computes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// The checkpoint's own BF16: parameters, activations and the cache.
    Bf16,
    /// Parameters widened to F32 after loading.
    F32,
}

impl Precision {
    pub fn dtype(self) -> DType {
        match self {
            Precision::Bf16 => DType::BF16,
            Precision::F32 => DType::F32,
        }
    }
}

fn linear<B: Backend>(inp: usize, out: usize, device: &B::Device) -> Linear<B> {
    LinearConfig::new(inp, out).with_bias(false).init(device)
}

fn rms_norm<B: Backend>(cfg: &LlamaConfig, device: &B::Device) -> RmsNorm<B> {
    RmsNormConfig::new(cfg.hidden)
        .with_epsilon(cfg.eps)
        .init(device)
}

/// `norm.forward(x)`: on the card one op with its scale where it can be (`burn_tt::rms_norm`, bit
/// for bit the module), else the module.
fn normed<B: Backend, const D: usize>(norm: &RmsNorm<B>, x: Tensor<B, D>) -> Tensor<B, D> {
    burn_tt::rms_norm(&x, &norm.gamma.val(), norm.epsilon).unwrap_or_else(|| norm.forward(x))
}

/// [`normed`], rounded once to `operand` where it is given (the dtype the products after it read
/// their activations in): bit for bit `normed(norm, x).cast(operand)`, on the card one op
/// (`burn_tt::rms_norm_as`).
fn normed_as<B: Backend, const D: usize>(
    norm: &RmsNorm<B>,
    x: Tensor<B, D>,
    operand: Option<DType>,
) -> Tensor<B, D> {
    match operand {
        Some(dtype) if dtype != x.dtype() => {
            burn_tt::rms_norm_as(&x, &norm.gamma.val(), norm.epsilon, dtype)
                .unwrap_or_else(|| normed(norm, x).cast(dtype))
        }
        _ => normed(norm, x),
    }
}

#[derive(Module, Debug)]
pub struct SelfAttn<B: Backend> {
    /// The three projections as loaded; `None` once fused into [`SelfAttn::qkv`].
    q_proj: Option<Linear<B>>,
    k_proj: Option<Linear<B>>,
    v_proj: Option<Linear<B>>,
    o_proj: Linear<B>,
    /// `q|k|v` as one `[hidden, q + 2 kv]` matrix ([`Llama::fused`]), in place of the three
    /// projections above. `None` as loaded.
    qkv: Option<Linear<B>>,
}

#[derive(Module, Debug)]
pub struct Mlp<B: Backend> {
    /// The two projections as loaded; `None` once fused into [`Mlp::gate_up`].
    gate_proj: Option<Linear<B>>,
    up_proj: Option<Linear<B>>,
    down_proj: Linear<B>,
    /// `gate|up` as one `[hidden, 2 ff]` matrix ([`Llama::fused`]), as `qkv` is.
    gate_up: Option<Linear<B>>,
}

/// The projections `parts` as one matrix, their weights concatenated along the outputs, the parts
/// themselves dropped: the fused matrix is the only copy of their weights. `None`, and `parts`
/// untouched, unless every part is present, of one dtype and without a bias.
fn fuse<B: Backend>(parts: &mut [&mut Option<Linear<B>>]) -> Option<Linear<B>> {
    let weights = parts
        .iter()
        .map(|p| p.as_ref().map(|l| (l.weight.val(), l.bias.is_some())))
        .collect::<Option<Vec<_>>>()?;
    let dtype = weights[0].0.dtype();
    if weights.iter().any(|(w, bias)| *bias || w.dtype() != dtype) {
        return None;
    }
    let whole = Tensor::cat(weights.into_iter().map(|(w, _)| w).collect(), 1);
    for p in parts.iter_mut() {
        **p = None;
    }
    Some(Linear {
        weight: Param::from_tensor(whole),
        bias: None,
    })
}

/// A projection of an unfused layer: present unless [`Llama::fused`] replaced it, and a fused
/// layer reads its fused matrix instead.
fn part<B: Backend>(p: &Option<Linear<B>>) -> &Linear<B> {
    p.as_ref()
        .expect("a projection fused away is read only through its fused matrix")
}

/// `x @ W` for the fused `whole`, split back into the parts' outputs, `widths` columns each, the
/// product in `stream` ([`project_into`]).
fn project_split<B: Backend, const N: usize>(
    x: Tensor<B, 3>,
    whole: &Linear<B>,
    widths: [usize; N],
    stream: DType,
) -> [Tensor<B, 3>; N] {
    split(project_into(x, whole, stream), widths)
}

/// `y`'s column blocks of `widths`, left to right: views of it.
fn split<B: Backend, const N: usize>(y: Tensor<B, 3>, widths: [usize; N]) -> [Tensor<B, 3>; N] {
    let [n, t, _] = y.dims();
    let mut at = 0;
    widths.map(|w| {
        let part = y.clone().slice([0..n, 0..t, at..at + w]);
        at += w;
        part
    })
}

#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    input_layernorm: RmsNorm<B>,
    self_attn: SelfAttn<B>,
    post_attention_layernorm: RmsNorm<B>,
    mlp: Mlp<B>,
}

/// Each key/value head repeated for its group of query heads (`repeat_interleave`).
pub fn repeat_kv<B: Backend>(x: Tensor<B, 4>, groups: usize) -> Tensor<B, 4> {
    let [n, kv, l, d] = x.dims();
    let mut heads = Vec::with_capacity(kv * groups);
    for h in 0..kv {
        let one = x.clone().slice([0..n, h..h + 1, 0..l, 0..d]);
        heads.extend((0..groups).map(|_| one.clone()));
    }
    Tensor::cat(heads, 1)
}

/// A named activation boundary: `"layers.3.mlp_hidden"` and `"layers.3.attn_ctx"` pass through it,
/// so a precision plan can hold an activation in another format ([`crate::quant`]).
pub type ActFn<B> = std::sync::Arc<dyn Fn(&str, Tensor<B, 3>) -> Tensor<B, 3> + Send + Sync>;

/// [`project`] with its result in `stream` where `x` is in another dtype (a BF16 operand of an F32
/// stream, [`Llama::operand`]): `x`'s values multiplied in the weight's dtype and the result cast
/// to `stream`, bit for bit; on the card one product reading `x` as it lies
/// (`burn_tt::matmul_as`).
pub(crate) fn project_into<B: Backend>(
    x: Tensor<B, 3>,
    linear: &Linear<B>,
    stream: DType,
) -> Tensor<B, 3> {
    if x.dtype() == stream {
        return project(x, linear);
    }
    let weight = linear.weight.val();
    let y = burn_tt::matmul_as(&x, &weight, stream).unwrap_or_else(|| {
        let dtype = weight.dtype();
        Tensor::matmul(x.cast(dtype), weight.unsqueeze()).cast(stream)
    });
    match &linear.bias {
        Some(b) => y + b.val().cast(stream).unsqueeze(),
        None => y,
    }
}

/// `x @ W` for a projection, computed in the weight's own dtype: the activation is cast in and the
/// result cast back to the residual stream's dtype, so matrices held in different formats (F32,
/// BF16, F16, block floating point) share one stream.
pub(crate) fn project<B: Backend>(x: Tensor<B, 3>, linear: &Linear<B>) -> Tensor<B, 3> {
    let stream = x.dtype();
    let weight = linear.weight.val().dtype();
    if weight == stream {
        linear.forward(x)
    } else {
        linear.forward(x.cast(weight)).cast(stream)
    }
}

impl<B: Backend> Layer<B> {
    fn new(cfg: &LlamaConfig, device: &B::Device) -> Self {
        let (h, q, kv) = (
            cfg.hidden,
            cfg.heads * cfg.head_dim,
            cfg.kv_heads * cfg.head_dim,
        );
        Self {
            input_layernorm: rms_norm(cfg, device),
            self_attn: SelfAttn {
                q_proj: Some(linear(h, q, device)),
                k_proj: Some(linear(h, kv, device)),
                v_proj: Some(linear(h, kv, device)),
                o_proj: linear(q, h, device),
                qkv: None,
            },
            post_attention_layernorm: rms_norm(cfg, device),
            mlp: Mlp {
                gate_proj: Some(linear(h, cfg.ff, device)),
                up_proj: Some(linear(h, cfg.ff, device)),
                down_proj: linear(cfg.ff, h, device),
                gate_up: None,
            },
        }
    }

    /// [`Llama::fused`] for one layer.
    fn fuse(&mut self) {
        let a = &mut self.self_attn;
        if a.qkv.is_none() {
            a.qkv = fuse(&mut [&mut a.q_proj, &mut a.k_proj, &mut a.v_proj]);
        }
        let m = &mut self.mlp;
        if m.gate_up.is_none() {
            m.gate_up = fuse(&mut [&mut m.gate_proj, &mut m.up_proj]);
        }
    }

    /// The layer's output, and its cache's keys and values (`cache_k`, `cache_v`: `[1, kv_heads,
    /// max_len, head_dim]` for a growing cache, as a [`FixedCache`] stores them for a fixed one)
    /// with this step's written as `write` says. `operand`: the dtype the products of the norms'
    /// and the MLP's outputs read them in, where not the stream's ([`Llama::operand`]).
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        cfg: &LlamaConfig,
        x: Tensor<B, 3>,
        rope: &Rope<B>,
        cache_k: &Tensor<B, 4>,
        cache_v: &Tensor<B, 4>,
        write: &Write<'_, B>,
        index: usize,
        act: Option<&ActFn<B>>,
        operand: Option<DType>,
    ) -> (Tensor<B, 3>, Tensor<B, 4>, Tensor<B, 4>) {
        let hook = |name: &str, t: Tensor<B, 3>| match act {
            Some(f) => f(&format!("layers.{index}.{name}"), t),
            None => t,
        };
        let (kv_heads, head_dim, groups) = (cfg.kv_heads, cfg.head_dim, cfg.groups());
        let [n, t, _] = x.dims();
        let stream = x.dtype();
        let h = normed_as(&self.input_layernorm, x.clone(), operand);
        let a = &self.self_attn;
        let heads =
            |p: Tensor<B, 3>, count: usize| p.reshape([n, t, count, head_dim]).swap_dims(1, 2);
        let (qw, kvw) = (cfg.heads * head_dim, kv_heads * head_dim);
        let [q, k, v] = match &a.qkv {
            Some(qkv) => project_split(h, qkv, [qw, kvw, kvw], stream),
            None => [
                project_into(h.clone(), part(&a.q_proj), stream),
                project_into(h.clone(), part(&a.k_proj), stream),
                project_into(h, part(&a.v_proj), stream),
            ],
        };
        let q = rope.apply(heads(q, cfg.heads));
        // The keys and values in the cache's dtype: rounded once here, after RoPE, where the
        // cache is narrower than the stream (a BF16 cache, `Llama::for_inference`).
        let kv_dtype = cache_k.dtype();
        let in_cache = |t: Tensor<B, 4>| match t.dtype() == kv_dtype {
            true => t,
            false => t.cast(kv_dtype),
        };
        let k = rope.apply_as(heads(k, kv_heads), kv_dtype);
        let v = in_cache(heads(v, kv_heads));

        let (q, new_k, new_v, keys, values, mask, is_causal) = match write {
            Write::At(start) => {
                let total = start + t;
                let new_k = cache_k
                    .clone()
                    .slice_assign([0..n, 0..kv_heads, *start..total, 0..head_dim], k);
                let new_v = cache_v
                    .clone()
                    .slice_assign([0..n, 0..kv_heads, *start..total, 0..head_dim], v);
                let keys = repeat_kv(
                    new_k
                        .clone()
                        .slice([0..n, 0..kv_heads, 0..total, 0..head_dim]),
                    groups,
                );
                let values = repeat_kv(
                    new_v
                        .clone()
                        .slice([0..n, 0..kv_heads, 0..total, 0..head_dim]),
                    groups,
                );
                // A prompt attends causally to itself; one new token attends to everything cached.
                (q, new_k, new_v, keys, values, None, t > 1)
            }
            Write::Fixed { write, mask } => {
                // The new keys and values land where the step writes, every other position kept;
                // each query attends to every position not later than its own. Grouped-query
                // attention reads the cache's own key/value heads: each group of query heads is
                // folded into the rows (query head `h groups + g` is `repeat_kv`'s order, its row
                // `i` is row `g t + i`), so nothing repeats the cache, and each score and each sum
                // is the one `repeat_kv`'s attention computes.
                let new_k = write.write(cache_k.clone(), k);
                let new_v = write.write(cache_v.clone(), v);
                let q = q.reshape([n, kv_heads, groups * t, head_dim]);
                let (keys, values) = (write.attended(new_k.clone()), write.attended(new_v.clone()));
                (q, new_k, new_v, keys, values, Some(mask.clone()), false)
            }
        };
        // Keys and values narrower than the query (a BF16 cache) are read as they lie where the
        // backend's attention takes them (`burn_tt::attention_wide`, bit for bit their widened
        // values'), else widened.
        let (keys, values) = if keys.dtype() == q.dtype() || burn_tt::attention_wide::<B>() {
            (keys, values)
        } else {
            (keys.cast(q.dtype()), values.cast(q.dtype()))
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
        // Unfolded (a no-op unless the query heads were folded into rows above).
        let out = out.reshape([n, cfg.heads, t, head_dim]);
        let context = hook(
            "attn_ctx",
            out.swap_dims(1, 2).reshape([n, t, cfg.heads * head_dim]),
        );
        let x = x + project_into(context, &a.o_proj, stream);

        let h = normed_as(&self.post_attention_layernorm, x.clone(), operand);
        let m = &self.mlp;
        let [gate, up] = match &m.gate_up {
            Some(gate_up) => project_split(h, gate_up, [cfg.ff, cfg.ff], stream),
            None => [
                project_into(h.clone(), part(&m.gate_proj), stream),
                project_into(h, part(&m.up_proj), stream),
            ],
        };
        let hidden = match operand {
            // Rounded once where it is made (`burn_tt::silu_mul_as`): the F32 product then the cast,
            // bit for bit but under the performance contract, whose BF16 one has a shorter exponential.
            Some(dtype) if dtype != gate.dtype() => burn_tt::silu_mul_as(&gate, &up, dtype)
                .unwrap_or_else(|| (silu(gate) * up).cast(dtype)),
            _ => silu(gate) * up,
        };
        let hidden = hook("mlp_hidden", hidden);
        (x + project_into(hidden, &m.down_proj, stream), new_k, new_v)
    }
}

/// One layer's keys and values, `[batch, kv_heads, max_len, head_dim]`, filled front to back.
struct LayerCache<B: Backend> {
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
}

/// How a step puts its keys and values into a layer's cache, and which of them it attends to.
enum Write<'a, B: Backend> {
    /// At positions `start..start + t`, known on the host; the query attends to positions
    /// `..start + t` (causally within the new ones).
    At(usize),
    /// Where a [`FixedCache`] step writes: positions given as tensors, so the step's shapes do not
    /// depend on them.
    Fixed {
        write: &'a FixedWrite<B>,
        /// `write`'s attention mask with each row repeated for the query heads folded into it
        /// (`[1, 1, groups t, max_len]`): made once a step.
        mask: Tensor<B, 4, burn::tensor::Bool>,
    },
}

/// A [`FixedCache`] and the rotary table its steps select their rows from: what
/// [`Llama::step_fixed`] and [`Llama::step_chunk`] read.
#[derive(Clone, Debug)]
pub struct LlamaCache<B: Backend> {
    kv: FixedCache<B>,
    rope: Rope<B>,
}

impl<B: Backend> LlamaCache<B> {
    pub fn max_len(&self) -> usize {
        self.kv.max_len()
    }

    /// Every layer's keys and values, in layer order: the state a traced step writes back.
    pub fn state(&self) -> Vec<Tensor<B, 4>> {
        self.kv.state()
    }

    /// Replace the state with what a step returned.
    pub fn set_state(&mut self, state: Vec<Tensor<B, 4>>) {
        self.kv.set_state(state)
    }

    pub fn kv(&self) -> &FixedCache<B> {
        &self.kv
    }

    /// The sequences the cache holds ([`Llama::fixed_batched_cache_as`]).
    pub fn batch(&self) -> usize {
        self.kv.batch()
    }
}

impl<B: Backend> FixedShapeCache<B> for LlamaCache<B> {
    fn max_len(&self) -> usize {
        self.kv.max_len()
    }
    fn state(&self) -> Vec<Tensor<B, 4>> {
        self.kv.state()
    }
    fn set_state(&mut self, state: Vec<Tensor<B, 4>>) {
        self.kv.set_state(state)
    }
    fn running(&self) -> Vec<usize> {
        Vec::new()
    }
}

/// The keys and values of every position a model has seen.
pub struct KvCache<B: Backend> {
    layers: Vec<LayerCache<B>>,
    len: usize,
    max_len: usize,
    act: Option<ActFn<B>>,
}

impl<B: Backend> KvCache<B> {
    /// Pass every named activation of the run through `act`.
    pub fn with_activations(mut self, act: ActFn<B>) -> Self {
        self.act = Some(act);
        self
    }

    /// Positions already cached.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Module, Debug)]
pub struct Llama<B: Backend> {
    embed_tokens: Embedding<B>,
    layers: Vec<Layer<B>>,
    norm: RmsNorm<B>,
    /// The output projection, absent when it is the embedding table ([`LlamaConfig::tied_head`]).
    lm_head: Option<Linear<B>>,
    /// Not a parameter: the module derive skips it.
    config: LlamaConfig,
    /// The numeric contract the model was made for ([`Llama::for_inference`]), or `None` for one
    /// put together otherwise. Not a parameter.
    numerics: Option<burn_tt::Numerics>,
    /// The dtype the products of the norms' and the MLP's outputs read them in where it is not
    /// the stream's: BF16 under `WeightOptions::bf16_activations`, each such output rounded once
    /// where it is made, the residual stream and every op's arithmetic F32. Not a parameter.
    operand: Option<DType>,
    /// The residual stream's dtype where it is not the embedding table's ([`Llama::for_inference`]
    /// keeps the stream F32 and stores the table BF16): the looked-up rows are widened to it
    /// (exactly), and the cache is made in it. `None`: the table's. Not a parameter.
    stream: Option<DType>,
    /// The KV cache's dtype where it is not the stream's: BF16 under the performance contract
    /// ([`Llama::for_inference`]), each step's keys and values rounded once as they are written
    /// and attention reading them as they lie (`burn_tt::attention_wide`). Not a parameter.
    kv: Option<DType>,
    /// What it was loaded from ([`burn_tt::snapshot::files`]); empty where that is not known, and it keeps no
    /// trace snapshot then.
    #[module(skip)]
    files: String,
}

/// Widens every float parameter to F32.
struct ToF32;

impl<B: Backend> ModuleMapper<B> for ToF32 {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.map(|t| t.cast(DType::F32))
    }
}

impl<B: Backend> Llama<B> {
    /// The architecture `config` describes, with its initialiser's weights.
    pub fn new(config: &LlamaConfig, device: &B::Device) -> Self {
        config.check();
        Self {
            embed_tokens: EmbeddingConfig::new(config.vocab, config.hidden).init(device),
            layers: (0..config.layers)
                .map(|_| Layer::new(config, device))
                .collect(),
            norm: rms_norm(config, device),
            lm_head: (!config.tied_head).then(|| linear(config.hidden, config.vocab, device)),
            config: *config,
            numerics: None,
            files: String::new(),
            operand: None,
            stream: None,
            kv: None,
        }
    }

    pub fn config(&self) -> &LlamaConfig {
        &self.config
    }

    /// The same model with each layer's `q|k|v` and `gate|up` projections one matrix each, their
    /// outputs split back by column views: three products and two become one each, so a decode
    /// step's narrow `m = 1` products spread over more of the card. Every output column keeps its
    /// own accumulation over the hidden dimension, so the logits are the unfused model's **bit for
    /// bit** (`step191_fused_projections`). The separate matrices are dropped: the fused ones are
    /// the only copy of their weights (`step240`'s footprint gate), and a save of a fused model
    /// holds `qkv` and `gate_up` in their place. A group whose matrices differ in dtype stays
    /// unfused. Fuse **before** a [`crate::quant`] plan is applied, whose rules then name the fused
    /// matrices (`qkv`, `gate_up`); not after, since block-float storage is invisible here (the
    /// dtype is F32) and the parts would be concatenated by widening.
    pub fn fused(mut self) -> Self {
        for layer in &mut self.layers {
            layer.fuse();
        }
        self
    }

    /// Each projection dealt over a tensor-parallel device's cards (`burn_tt::tp::place_split`,
    /// `docs/guide/multi-card.md`): a fused `q|k|v` and `gate|up` by their segments
    /// (each card its share of each), the unfused projections, `o` and `down` by their `K` (below),
    /// an untied head by vocabulary. On one card it does nothing. Call it after [`Llama::fused`] and before
    /// a [`crate::quant`] plan stores the weights, which then stores each card's parts. The
    /// embedding table stays on both cards (its lookup reads any row); a tied head reading it is
    /// dealt by the engine itself. Model-generic: it names `Linear`s and their fused widths.
    ///
    /// `q`, `k` and `v` are dealt by heads (attention by head): `k` and `v` in whole
    /// `head_dim`s and `q` in whole groups of a key/value head's query heads (`groups head_dim`),
    /// so each card holds whole key/value heads and their query heads, as the cache placed by
    /// heads ([`FixedCache`]) does: RoPE, the cache's writes and attention then run on each card's
    /// heads with no exchange. Where `head_dim` is not whole tiles, by tile columns.
    ///
    /// `o` and `down` are named **row-parallel** (`dim` 0), their `K` split exactly
    /// where their `A`'s producer deals its columns: `o`'s by `q`'s units (each card's heads'
    /// context is its `K` half), `down`'s by `gate|up`'s tile columns (each card's `silu * up`
    /// columns). The engine decides what that means: two cards deal their rows (the Megatron
    /// layout), each card its `K` half's partial and one cross-card sum; one card holds them whole,
    /// or as two `K` halves under `TT_ROW_PARALLEL=halves` (the Megatron layout's arithmetic on one
    /// card, its oracle).
    pub fn place_split(self) -> Result<Self, burn_tt::TtError> {
        let split =
            |l: &Linear<B>, widths: &[usize]| burn_tt::tp::place_split(&l.weight.val(), 1, widths);
        let by = |l: &Linear<B>, segments: &[(usize, usize)]| {
            burn_tt::tp::place_split_units(&l.weight.val(), 1, segments)
        };
        let rows = |l: &Linear<B>, segments: &[(usize, usize)]| {
            burn_tt::tp::place_split_units(&l.weight.val(), 0, segments)
        };
        let c = self.config;
        let (q, kv) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let (qu, ku) = match c.head_dim % 32 {
            0 => (c.groups() * c.head_dim, c.head_dim),
            _ => (32, 32),
        };
        for layer in &self.layers {
            let a = &layer.self_attn;
            match &a.qkv {
                Some(qkv) => by(qkv, &[(q, qu), (kv, ku), (kv, ku)])?,
                None => {
                    for (p, w, u) in [(&a.q_proj, q, qu), (&a.k_proj, kv, ku), (&a.v_proj, kv, ku)]
                    {
                        by(part(p), &[(w, u)])?;
                    }
                }
            }
            rows(&a.o_proj, &[(q, qu)])?;
            let m = &layer.mlp;
            match &m.gate_up {
                Some(gu) => split(gu, &[c.ff, c.ff])?,
                None => {
                    split(part(&m.gate_proj), &[c.ff])?;
                    split(part(&m.up_proj), &[c.ff])?;
                }
            }
            rows(&m.down_proj, &[(c.ff, 32)])?;
        }
        // A head of its own; a tied table's transpose (`Llama::untied`) is the table, dealt by the
        // engine as it is read.
        if let (Some(head), false) = (&self.lm_head, c.tied_head) {
            split(head, &[c.vocab])?;
        }
        Ok(self)
    }

    /// The same model with a tied output head made a projection of its own: the embedding table,
    /// transposed, as `lm_head`'s weight (the same values; a lookup still reads the table). A
    /// model whose head is its own already is returned as it is. What lets the head be stored in
    /// another format than the table ([`crate::quant::Plan::bf16_weights`]).
    pub fn untied(mut self) -> Self {
        if self.lm_head.is_none() {
            self.lm_head = Some(Linear {
                weight: Param::from_tensor(self.embed_tokens.weight.val().transpose()),
                bias: None,
            });
        }
        self
    }

    /// A pretrained Llama-architecture checkpoint (`cargo xtask fetch-weights --model <weights>`)
    /// whose shape `config` gives, keeping its first `config.layers` layers, computing in
    /// `precision`. Every tensor the kept layers need must be in the file, and the file must hold
    /// nothing else but the dropped layers.
    pub fn pretrained(
        config: &LlamaConfig,
        weights: &str,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let _load = burn_tt::startup::span(burn_tt::startup::Stage::Load);
        let mut model = Self::new(config, device);
        let layers = config.layers;
        let dropped = move |name: &str| {
            name.strip_prefix("layers.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|i| i.parse::<usize>().ok())
                .is_some_and(|i| i >= layers)
        };
        let loaded = load_safetensors(
            &mut model,
            &weights_path(weights),
            &Layout {
                remaps: &[
                    (
                        r"^model\.layers\.(\d+)\.(input_layernorm|post_attention_layernorm)\.weight$",
                        "layers.$1.$2.gamma",
                    ),
                    (r"^model\.norm\.weight$", "norm.gamma"),
                    (r"^model\.", ""),
                ],
                pytorch: true,
                ignore: &dropped,
            },
        )?;
        let model = match precision {
            Precision::Bf16 => model,
            Precision::F32 => model.map(&mut ToF32),
        };
        let files = burn_tt::snapshot::files(&[weights_path(weights)]).unwrap_or_default();
        Ok((Self { files, ..model }, loaded))
    }

    /// SmolLM2-1.7B-Instruct ([`SMOLLM2_1_7B_INSTRUCT`], `cargo xtask fetch-weights --model
    /// smollm2-1.7b-instruct`), its first `layers` layers of twenty-four.
    pub fn smollm2_1_7b_instruct(
        layers: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        Self::pretrained(
            &SMOLLM2_1_7B_INSTRUCT.with_layers(layers),
            "smollm2-1.7b-instruct",
            precision,
            device,
        )
    }

    /// SmolLM2-135M ([`SMOLLM2_135M`], `cargo xtask fetch-weights --model smollm2-135m`), its
    /// first `layers` layers of thirty.
    pub fn smollm2_135m(
        layers: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        Self::pretrained(
            &SMOLLM2_135M.with_layers(layers),
            "smollm2-135m",
            precision,
            device,
        )
    }

    /// The embedding rows of `tokens` `[1, t]`, as `[1, t, hidden]`, in the stream's dtype: a BF16
    /// table's rows widened (exactly) to an F32 stream ([`Llama::for_inference`]).
    pub fn embed(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let rows = self.embed_tokens.forward(tokens);
        match self.stream {
            Some(stream) if rows.dtype() != stream => rows.cast(stream),
            _ => rows,
        }
    }

    /// The residual stream's dtype: the embedding table's, unless [`Llama::for_inference`] stored
    /// the table in another.
    fn stream_dtype(&self) -> DType {
        self.stream
            .unwrap_or_else(|| self.embed_tokens.weight.val().dtype())
    }

    /// The KV cache's dtype: [`Llama::for_inference`]'s choice, else the stream's.
    pub fn kv_dtype(&self) -> DType {
        self.kv.unwrap_or_else(|| self.stream_dtype())
    }

    /// An empty cache for `max_len` positions of one sequence.
    pub fn cache(&self, max_len: usize, dtype: DType, device: &B::Device) -> KvCache<B> {
        let shape = [1, self.config.kv_heads, max_len, self.config.head_dim];
        KvCache {
            layers: self
                .layers
                .iter()
                .map(|_| LayerCache {
                    k: Tensor::zeros(shape, (device, dtype)),
                    v: Tensor::zeros(shape, (device, dtype)),
                })
                .collect(),
            len: 0,
            max_len,
            act: None,
        }
    }

    /// The logits `[1, vocab]` after the last of `tokens` (`[1, t]`), which are appended to
    /// `cache`. Either a prompt into an empty cache, or one token into a filled one.
    pub fn forward(
        &self,
        tokens: Tensor<B, 2, Int>,
        cache: &mut KvCache<B>,
        dtype: DType,
    ) -> Tensor<B, 2> {
        let x = self.embed(tokens);
        self.forward_embedded(x, cache, dtype)
    }

    /// [`Self::forward`] from the embedded tokens `[1, t, hidden]`: everything after the table
    /// lookup. It exists to time the model apart from the lookup (`silicon_bench_models`).
    pub fn forward_embedded(
        &self,
        mut x: Tensor<B, 3>,
        cache: &mut KvCache<B>,
        dtype: DType,
    ) -> Tensor<B, 2> {
        let [n, t, _] = x.dims();
        assert_eq!(n, 1, "one sequence at a time");
        let start = cache.len;
        assert!(
            start == 0 || t == 1,
            "a cache holding {start} positions takes one token, not {t}"
        );
        assert!(start + t <= cache.max_len, "the cache is full");
        let device = x.device();

        if x.dtype() != dtype {
            x = x.cast(dtype);
        }
        let cfg = &self.config;
        let rope = Rope::new(start, t, cfg.head_dim, cfg.rope_theta, dtype, &device);
        let act = cache.act.clone();
        let write = Write::At(start);
        for (index, (layer, c)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            let (y, k, v) = layer.forward(
                cfg,
                x,
                &rope,
                &c.k,
                &c.v,
                &write,
                index,
                act.as_ref(),
                self.operand,
            );
            (x, c.k, c.v) = (y, k, v);
        }
        cache.len += t;
        self.head(x, t)
    }

    /// An empty [`LlamaCache`] for `max_len` positions, in the layout the heads take
    /// ([`CacheLayout::for_heads`]).
    pub fn fixed_cache(&self, max_len: usize, dtype: DType, device: &B::Device) -> LlamaCache<B> {
        self.fixed_cache_as(max_len, dtype, dtype, device)
    }

    /// [`Self::fixed_cache`] with the keys and values in `kv` and the rotary table in the stream's
    /// `dtype` (a BF16 cache beside an F32 stream: the performance contract's).
    pub fn fixed_cache_as(
        &self,
        max_len: usize,
        dtype: DType,
        kv: DType,
        device: &B::Device,
    ) -> LlamaCache<B> {
        let cfg = &self.config;
        let layout = CacheLayout::for_heads(cfg.kv_heads, cfg.head_dim);
        self.fixed_cache_in_as(max_len, layout, dtype, kv, device)
    }

    /// An empty [`LlamaCache`] for `max_len` positions, laid out as `layout` says (of the model's
    /// key/value heads).
    pub fn fixed_cache_in(
        &self,
        max_len: usize,
        layout: CacheLayout,
        dtype: DType,
        device: &B::Device,
    ) -> LlamaCache<B> {
        self.fixed_cache_in_as(max_len, layout, dtype, dtype, device)
    }

    /// [`Self::fixed_cache_in`] with the keys and values in `kv` ([`Self::fixed_cache_as`]).
    pub fn fixed_cache_in_as(
        &self,
        max_len: usize,
        layout: CacheLayout,
        dtype: DType,
        kv: DType,
        device: &B::Device,
    ) -> LlamaCache<B> {
        self.fixed_batched_cache_in_as(max_len, 1, layout, dtype, kv, device)
    }

    /// An empty [`LlamaCache`] for `max_len` positions of each of `batch` sequences, decoded
    /// together, a step at one shared position ([`Self::fixed_step_within`]); the keys and
    /// values in `kv`, the rotary table in `dtype`.
    pub fn fixed_batched_cache_as(
        &self,
        max_len: usize,
        batch: usize,
        dtype: DType,
        kv: DType,
        device: &B::Device,
    ) -> LlamaCache<B> {
        let cfg = &self.config;
        let layout = CacheLayout::for_heads(cfg.kv_heads, cfg.head_dim);
        self.fixed_batched_cache_in_as(max_len, batch, layout, dtype, kv, device)
    }

    /// [`Self::fixed_batched_cache_as`] laid out as `layout` says.
    pub fn fixed_batched_cache_in_as(
        &self,
        max_len: usize,
        batch: usize,
        layout: CacheLayout,
        dtype: DType,
        kv: DType,
        device: &B::Device,
    ) -> LlamaCache<B> {
        let cfg = &self.config;
        assert_eq!(
            layout.heads(),
            (cfg.kv_heads, cfg.head_dim),
            "a layout of the model's key/value heads"
        );
        LlamaCache {
            kv: FixedCache::zeros_batched_in(cfg.layers, layout, max_len, batch, kv, device),
            rope: Rope::table(max_len, cfg.head_dim, cfg.rope_theta, dtype, device),
        }
    }

    /// One decode step whose shapes do not depend on its position: the embedded token `x`
    /// (`[1, 1, hidden]`) at `position` (`[1]`, below `cache.max_len()`), its keys and values
    /// written into `cache` there, the logits `[1, vocab]` returned. The position is a tensor,
    /// so the step can be captured once and replayed at every position
    /// ([`crate::generate::TracedGenerator`]).
    pub fn step_fixed(
        &self,
        x: Tensor<B, 3>,
        position: Tensor<B, 1, Int>,
        cache: &mut LlamaCache<B>,
        dtype: DType,
    ) -> Tensor<B, 2> {
        let (logits, state) = self.fixed_step(x, position, cache, dtype);
        cache.set_state(state);
        logits
    }

    /// [`Self::step_fixed`] that returns the new state instead of writing it.
    pub fn fixed_step(
        &self,
        x: Tensor<B, 3>,
        position: Tensor<B, 1, Int>,
        cache: &LlamaCache<B>,
        dtype: DType,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.fixed_step_within(x, position, cache.max_len(), cache, dtype)
    }

    /// [`Self::fixed_step`] attending only to the cache's first `len` positions (`position` below
    /// `len`): the same logits, at a cost that follows `len` (`FixedCache::step_write_within`).
    ///
    /// Over a batched cache (`n` sequences, [`Self::fixed_batched_cache_as`]), `x` is `[n, 1,
    /// hidden]`, a token of each sequence, every one at `position`, and the logits are `[n,
    /// vocab]`: each sequence's row bit for bit its own step's alone, since every op keeps a row
    /// to itself and attention reads each sequence's own block (`crates/tt-models/README.md`).
    pub fn fixed_step_within(
        &self,
        mut x: Tensor<B, 3>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &LlamaCache<B>,
        dtype: DType,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let n = cache.batch();
        assert_eq!(
            x.dims(),
            [n, 1, self.config.hidden],
            "one token a sequence a step"
        );
        if x.dtype() != dtype {
            x = x.cast(dtype);
        }
        let write = cache.kv.step_write_within(position.clone(), len);
        // A batch's tables one row a sequence (`Rope::each`), as its keys' rows are, so RoPE is
        // one native op that writes the keys as rows the cache write takes in place.
        let rope = match n {
            1 => cache.rope.at(position),
            _ => cache.rope.each(position.expand([n])),
        };
        let (x, state) = self.layers_fixed(x, &rope, cache, &write);
        (self.head(x, 1), state)
    }

    /// `c` tokens of a prompt (`x`, `[1, c, hidden]`) from position `start` (`[1]`) on, with shapes
    /// that depend on neither: their keys and values written into `cache` at `start..start + c`,
    /// the logits `[1, vocab]` of chunk row `last` (`[1]`) returned. A prompt is its chunks in
    /// order, the last one padded (padding tokens write cache rows past the prompt, which a decode
    /// step overwrites before it reads them, and their rotary rows are clamped into the table);
    /// `last` is the prompt's last token within it. Like [`Self::step_fixed`], it can be captured
    /// once for a chunk size and replayed at every start, and each row's arithmetic is
    /// [`Self::forward_embedded`]'s.
    pub fn step_chunk(
        &self,
        x: Tensor<B, 3>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        cache: &mut LlamaCache<B>,
        dtype: DType,
    ) -> Tensor<B, 2> {
        let (logits, state) = self.fixed_chunk(x, start, last, cache, dtype);
        cache.set_state(state);
        logits
    }

    /// [`Self::step_chunk`] that returns the new state instead of writing it.
    pub fn fixed_chunk(
        &self,
        x: Tensor<B, 3>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        cache: &LlamaCache<B>,
        dtype: DType,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.fixed_chunk_within(x, start, last, cache.max_len(), cache, dtype)
    }

    /// [`Self::fixed_chunk`] attending only to the cache's first `len` positions (every row of
    /// the chunk below `len`): the same logits, at a cost that follows `len`
    /// (`FixedCache::chunk_write_within`).
    ///
    /// Over a batched cache (`n` sequences, [`Self::fixed_batched_cache_as`]), `x` is `[n, c,
    /// hidden]`, a chunk of each sequence's prompt, every one from `start` with its last token at
    /// row `last`, and the logits are `[n, vocab]`: several prompts in one chunk (W3), the
    /// products on all their rows together. Each sequence's row is bit for bit its own chunk's
    /// alone, since every op keeps a row to itself and attention reads each sequence's own block
    /// (an item a sequence and head), so no sequence sees another's keys.
    pub fn fixed_chunk_within(
        &self,
        mut x: Tensor<B, 3>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &LlamaCache<B>,
        dtype: DType,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let [n, c, h] = x.dims();
        let hidden = self.config.hidden;
        let max_len = cache.max_len();
        assert!(
            n == cache.batch() && h == hidden && c <= len && len <= max_len,
            "a chunk of {c} tokens of {n} sequences attending to {len} of {max_len} positions \
             of a cache of {}",
            cache.batch()
        );
        if x.dtype() != dtype {
            x = x.cast(dtype);
        }
        let (write, own) = cache.kv.chunk_write_within(start, c, len);
        // Every sequence at the same positions: one `[1, 1, c, d]` table for all of them.
        let rope = cache.rope.at(own.clamp_max(max_len as i64 - 1));
        let (x, state) = self.layers_fixed(x, &rope, cache, &write);
        let row = match n {
            1 => normed(&self.norm, x)
                .reshape([c, hidden])
                .select(0, last)
                .reshape([1, hidden]),
            // Row `last` of each sequence's chunk: rows `b c + last` of the `[n c, hidden]` rows,
            // a select of rows as batch 1's (a select along another dimension is staged).
            _ => {
                let rows = Tensor::<B, 1, Int>::arange(0..n as i64, &last.device())
                    .mul_scalar(c as i64)
                    + last.expand([n]);
                normed(&self.norm, x)
                    .reshape([n * c, hidden])
                    .select(0, rows)
            }
        };
        (self.project_out(row), state)
    }

    /// Every layer over a [`LlamaCache`] step: the last layer's output and the new state.
    fn layers_fixed(
        &self,
        mut x: Tensor<B, 3>,
        rope: &Rope<B>,
        cache: &LlamaCache<B>,
        write: &FixedWrite<B>,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 4>>) {
        let groups = self.config.groups();
        let later = write.later();
        // A query row of every folded head shares its position's mask row (`Layer::forward`).
        let mask = if groups == 1 || later.dims()[2] == 1 {
            later
        } else {
            later.repeat_dim(2, groups)
        };
        let write = Write::Fixed { write, mask };
        let mut state = Vec::with_capacity(2 * self.layers.len());
        for (index, layer) in self.layers.iter().enumerate() {
            let (k, v) = cache.kv.layer(index);
            let (y, k, v) = layer.forward(
                &self.config,
                x,
                rope,
                &k,
                &v,
                &write,
                index,
                None,
                self.operand,
            );
            x = y;
            state.extend([k, v]);
        }
        (x, state)
    }

    /// The logits `[n, vocab]` of the last of `t` positions of each of `x`'s `n` sequences.
    fn head(&self, x: Tensor<B, 3>, t: usize) -> Tensor<B, 2> {
        let hidden = self.config.hidden;
        let n = x.dims()[0];
        let last = normed(&self.norm, x)
            .slice([0..n, t - 1..t, 0..hidden])
            .reshape([n, hidden]);
        self.project_out(last)
    }

    /// The logits `[n, vocab]` of normed hidden rows `[n, hidden]`.
    fn project_out(&self, last: Tensor<B, 2>) -> Tensor<B, 2> {
        if let Some(head) = &self.lm_head {
            let weight = head.weight.val().dtype();
            let x = if weight == last.dtype() {
                last
            } else {
                last.cast(weight)
            };
            return head.forward(x);
        }
        // The output projection is the embedding table, transposed. A BF16 table under an F32
        // stream ([`Llama::for_inference`]: the table stored once, for its lookup and this head)
        // is multiplied as its values are, with an F32 result (bit for bit the F32 table's head),
        // one product reading the table where it lies (`burn_tt::matmul_wide`); else the head is
        // computed in the table's dtype.
        let table = self.embed_tokens.weight.val();
        if last.dtype() == DType::F32 && table.dtype() == DType::BF16 {
            let t = table.transpose();
            return burn_tt::matmul_wide(&last, &t)
                .unwrap_or_else(|| last.matmul(t.cast(DType::F32)));
        }
        let last = if table.dtype() == last.dtype() {
            last
        } else {
            last.cast(table.dtype())
        };
        last.matmul(table.transpose())
    }
}

impl<B: Backend> FixedShapeDecoder<B> for Llama<B> {
    type Cache = LlamaCache<B>;

    fn numerics(&self) -> Option<burn_tt::Numerics> {
        self.numerics
    }

    /// All that is skipped as no parameter. A model of random weights keeps none.
    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        (!self.files.is_empty()).then(|| burn_tt::snapshot::Identity {
            model: format!(
                "Llama {:?} {:?} {:?} {:?} {:?}",
                self.config, self.numerics, self.operand, self.stream, self.kv
            ),
            files: self.files.clone(),
        })
    }

    /// A cache in the contract's dtype ([`Llama::kv_dtype`]), its rotary table in the stream's.
    fn new_cache(&self, max_len: usize, device: &B::Device) -> LlamaCache<B> {
        self.fixed_cache_as(max_len, self.stream_dtype(), self.kv_dtype(), device)
    }

    fn new_batched_cache(
        &self,
        max_len: usize,
        batch: usize,
        device: &B::Device,
    ) -> Result<LlamaCache<B>, crate::generate::GenerateError> {
        Ok(self.fixed_batched_cache_as(
            max_len,
            batch,
            self.stream_dtype(),
            self.kv_dtype(),
            device,
        ))
    }

    fn chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &LlamaCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let x = self.embed(tokens);
        self.fixed_chunk_within(x, start, last, len, cache, self.stream_dtype())
    }

    fn step(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &LlamaCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let x = self.embed(token);
        self.fixed_step_within(x, position, len, cache, self.stream_dtype())
    }
}

fn ids<B: Backend>(tokens: &[i32], device: &B::Device) -> Tensor<B, 2, Int> {
    Tensor::from_data(TensorData::new(tokens.to_vec(), [1, tokens.len()]), device)
}

impl<B: Backend> Llama<B> {
    /// Greedy decoding: `steps` tokens after `prompt`, each chosen from the previous step's logits.
    pub fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        self.generate_with(prompt, steps, precision, None, device)
    }

    /// [`Self::generate`] with named activations passed through `act`.
    pub fn generate_with(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: Precision,
        act: Option<ActFn<B>>,
        device: &B::Device,
    ) -> Generation {
        assert!(steps >= 1);
        let dtype = precision.dtype();
        let mut cache = self.cache(prompt.len() + steps, dtype, device);
        if let Some(act) = act {
            cache = cache.with_activations(act);
        }
        let mut out = Generation {
            times: Vec::new(),
            tokens: Vec::with_capacity(steps),
            logits: Vec::with_capacity(steps),
        };
        out.step(|| self.forward(ids(prompt, device), &mut cache, dtype));
        for step in 0..steps {
            let next = argmax(out.logits.last().expect("one prediction per step")) as i32;
            out.tokens.push(next);
            if step + 1 < steps {
                out.step(|| self.forward(ids(&[next], device), &mut cache, dtype));
            }
        }
        out
    }

    /// The predictions after `prompt` and after each prefix of `continuation`, feeding the
    /// continuation's own tokens, so two backends are compared on the same inputs at every step
    /// however their own argmax would have gone.
    pub fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        self.forced_with(prompt, continuation, precision, None, device)
    }

    /// [`Self::forced`] with named activations passed through `act`.
    pub fn forced_with(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        precision: Precision,
        act: Option<ActFn<B>>,
        device: &B::Device,
    ) -> Generation {
        let dtype = precision.dtype();
        let mut cache = self.cache(prompt.len() + continuation.len() + 1, dtype, device);
        if let Some(act) = act {
            cache = cache.with_activations(act);
        }
        let mut out = Generation {
            times: Vec::new(),
            tokens: continuation.to_vec(),
            logits: Vec::with_capacity(continuation.len() + 1),
        };
        out.step(|| self.forward(ids(prompt, device), &mut cache, dtype));
        for &token in continuation {
            out.step(|| self.forward(ids(&[token], device), &mut cache, dtype));
        }
        out
    }
}

impl<B: Backend> crate::generate::EagerDecoder<B> for Llama<B> {
    fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        Llama::generate(self, prompt, steps, precision, device)
    }

    fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        Llama::forced(self, prompt, continuation, precision, device)
    }
}

impl<B: burn_tt::storage::StorageBackend> Llama<B> {
    /// The model as inference runs it under the numeric contract `numerics` (ADR 0006): fused
    /// ([`Llama::fused`]), every matrix stored in the contract's format
    /// ([`crate::quant::Plan::for_numerics`]: BF16 under the reference contract, BFP8 under the
    /// performance one, and BFP4 for `gate|up` with [`WeightOptions::mlp_bfp4`]), and the
    /// embedding table a BF16 tensor, its rows widened to the F32 stream. A tied head reads that
    /// table, stored once (roadmap W1; [`WeightOptions::untied_head`] stores a head of its own
    /// beside it).
    /// For a checkpoint of BF16 values, as every one `tt-models` loads. A traced generator captures
    /// the model's steps under its contract ([`FixedShapeDecoder::numerics`]).
    ///
    /// [`WeightOptions::mlp_bfp4`]: crate::quant::WeightOptions::mlp_bfp4
    /// [`WeightOptions::untied_head`]: crate::quant::WeightOptions::untied_head
    pub fn for_inference(
        self,
        numerics: burn_tt::Numerics,
        options: crate::quant::WeightOptions,
    ) -> Self {
        let stream = self.stream_dtype();
        // On a tensor-parallel device each projection is dealt over the cards before it is
        // stored (nothing on one card).
        let model = self.fused();
        let model = if options.untied_head {
            model.untied()
        } else {
            model
        };
        let model = model
            .place_split()
            .unwrap_or_else(|e| panic!("dealing the projections over the cards: {e}"));
        let mut model = crate::quant::apply(
            model,
            &crate::quant::Plan::for_numerics(numerics, options),
            &crate::quant::Native,
        );
        model.stream = Some(stream);
        // The performance contract's products read BF16 activations, each rounded once where it
        // is made ([`crate::quant::WeightOptions::f32_activations`] opts out); the reference
        // contract's read F32, bit for bit.
        if numerics == burn_tt::Numerics::Performance && !options.f32_activations {
            model.operand = Some(DType::BF16);
        }
        // The performance contract's KV cache is BF16 ([`crate::quant::WeightOptions::f32_kv_cache`]
        // opts out); the reference contract's is the stream's, F32.
        if numerics == burn_tt::Numerics::Performance && !options.f32_kv_cache {
            model.kv = Some(DType::BF16);
        }
        model.numerics = Some(numerics);
        model
    }

    /// Every weight but the embedding table stored BF16, the output head untied first
    /// ([`Llama::untied`], [`crate::quant::Plan::bf16_weights`]): half the bytes a decode step
    /// reads, and for a BF16 checkpoint widened to F32 ([`Precision::F32`]) the same logits **bit
    /// for bit**, since BF16 storage holds those values exactly and burn-tt multiplies them as it
    /// multiplies F32 (`docs/guide/storage-formats.md`). Apply after [`Llama::fused`], so the
    /// fused matrices are the ones stored.
    pub fn with_bf16_weights(self) -> Self {
        self.with_stored_weights(crate::quant::Format::Bf16Stored)
    }

    /// Every weight but the embedding table stored in `format` (BF16 or BFP8/4/2), the output
    /// head untied first ([`crate::quant::Plan::stored_weights`]). Each product reads its weight in
    /// that format where it lies and computes the values it decodes to in F32, so the logits equal
    /// the F32 model's whose weights hold those values, bit for bit
    /// (`docs/guide/storage-formats.md`). Apply after [`Llama::fused`].
    pub fn with_stored_weights(self, format: crate::quant::Format) -> Self {
        crate::quant::apply(
            self.untied(),
            &crate::quant::Plan::stored_weights(format),
            &crate::quant::Native,
        )
    }
}
