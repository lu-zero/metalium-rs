//! One decoder layer ([`Layer`]) with its attention, MLP and cache.

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::activation::{sigmoid, silu};
use burn::tensor::backend::Backend;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{Bool, DType, Tensor};

use super::config::GlimmerConfig;
use crate::gemma4::{mask, Norm, ToF32};
use crate::llama::{project, Precision};
use crate::load::{load_safetensors_shards, weights_files, Layout, LoadError, Loaded};
use crate::qwen35::{linear, CenteredNorm};
use crate::rope::Rope;

#[derive(Module, Debug)]
pub struct Attention<B: Backend> {
    pub(super) q_proj: Linear<B>,
    pub(super) k_proj: Linear<B>,
    pub(super) v_proj: Linear<B>,
    /// The output gate, `[hidden, heads head_dim]`.
    pub(super) gate_proj: Linear<B>,
    pub(super) o_proj: Linear<B>,
}

#[derive(Module, Debug)]
pub struct Mlp<B: Backend> {
    pub(super) gate_proj: Linear<B>,
    pub(super) up_proj: Linear<B>,
    pub(super) down_proj: Linear<B>,
}

#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    pub(super) input_layernorm: CenteredNorm<B>,
    pub(super) self_attn: Attention<B>,
    pub(super) post_attention_layernorm: CenteredNorm<B>,
    pub(super) pre_feedforward_layernorm: CenteredNorm<B>,
    pub(super) mlp: Mlp<B>,
    pub(super) post_feedforward_layernorm: CenteredNorm<B>,
}

/// One layer's keys and values, `[1, kv_heads, max_len, head_dim]`, filled front to back.
#[derive(Clone, Debug)]
pub struct LayerCache<B: Backend> {
    pub k: Tensor<B, 4>,
    pub v: Tensor<B, 4>,
    /// Threads a call's query rows are parted over ([`parted_attention`]).
    pub(super) threads: usize,
}

/// Sees a named activation of a layer ([`Layer::forward_seen`]).
pub type Seen<'a, B> = dyn FnMut(&'static str, &Tensor<B, 3>) + 'a;

impl<B: Backend> LayerCache<B> {
    pub(super) fn new(
        cfg: &GlimmerConfig,
        max_len: usize,
        dtype: DType,
        device: &B::Device,
    ) -> Self {
        Self::for_sequences(1, cfg, max_len, dtype, device)
    }

    fn for_sequences(
        n: usize,
        cfg: &GlimmerConfig,
        max_len: usize,
        dtype: DType,
        device: &B::Device,
    ) -> Self {
        let shape = [n, cfg.kv_heads, max_len, cfg.head_dim];
        Self {
            k: Tensor::zeros(shape, (device, dtype)),
            v: Tensor::zeros(shape, (device, dtype)),
            threads: 1,
        }
    }
}

/// Grouped-query attention without copying the keys and values: `q` (`[n, heads, t, d]`) over
/// `k` and `v` (`[n, kv_heads, l, d]`), query head `h` reading key/value head `h / (heads /
/// kv_heads)` (`repeat_kv`'s order), `mask` (`[1, 1, t, l]`, `true` hidden) shared by every head.
/// Each key/value head's query heads are folded into its rows (`[n, kv_heads, groups t, d]`, row
/// `g t + i` query head `kv groups + g`'s position `i`) and the mask repeated over the groups, as
/// Llama's fixed-shape step and `burn_tt::attention_sinks` / `attention_partials` fold them, so
/// attention reads the cache's own heads. Each score, softmax and sum is the one attention over
/// the repeated keys and values computes (`a_grouped_fold_is_the_repeated_attention`).
pub fn grouped_attention<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    mask: Option<Tensor<B, 4, Bool>>,
    scale: f64,
) -> Tensor<B, 4> {
    let [n, heads, t, d] = q.dims();
    let kv_heads = k.dims()[1];
    assert!(
        kv_heads >= 1 && heads % kv_heads == 0,
        "{heads} query heads over {kv_heads} key/value heads"
    );
    let groups = heads / kv_heads;
    let q = q.reshape([n, kv_heads, groups * t, d]);
    let mask = mask.map(|m| {
        if groups == 1 {
            m
        } else {
            m.repeat_dim(2, groups)
        }
    });
    let out = attention(
        q,
        k,
        v,
        mask,
        None,
        AttentionModuleOptions {
            scale: Some(scale),
            softcap: None,
            is_causal: false,
        },
    );
    let dv = out.dims()[3];
    out.reshape([n, heads, t, dv])
}

/// [`grouped_attention`] with the query rows parted over `threads` threads, for a host backend whose
/// attention runs on one (burn-flex 0.21's does): a row's output reads no other row.
pub(super) fn parted_attention<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    mask: Option<Tensor<B, 4, Bool>>,
    scale: f64,
    threads: usize,
) -> Tensor<B, 4> {
    let t = q.dims()[2];
    if threads == 1 || t == 1 {
        return grouped_attention(q, k, v, mask, scale);
    }
    let rows = t.div_ceil(threads);
    let parts = std::thread::scope(|s| {
        let part = |from: usize| {
            let n = rows.min(t - from);
            let q = q.clone().narrow(2, from, n);
            let mask = mask.clone().map(|m| m.narrow(2, from, n));
            let (k, v) = (k.clone(), v.clone());
            s.spawn(move || grouped_attention(q, k, v, mask, scale))
        };
        let running: Vec<_> = (0..t).step_by(rows).map(part).collect();
        let done = running.into_iter().map(|r| r.join().expect("a part"));
        done.collect::<Vec<_>>()
    });
    Tensor::cat(parts, 2)
}

impl<B: Backend> Attention<B> {
    fn new(cfg: &GlimmerConfig, device: &B::Device) -> Self {
        let (q, kv) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
        Self {
            q_proj: linear(cfg.hidden, q, device),
            k_proj: linear(cfg.hidden, kv, device),
            v_proj: linear(cfg.hidden, kv, device),
            gate_proj: linear(cfg.hidden, q, device),
            o_proj: linear(q, cfg.hidden, device),
        }
    }

    /// The attention's output for the normed `x` (`[1, t, hidden]`) at positions `start..`, this
    /// step's keys and values written into `cache` there. `rope` is `None` for an unrotated layer.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        cfg: &GlimmerConfig,
        index: usize,
        x: Tensor<B, 3>,
        rope: Option<&Rope<B>>,
        start: usize,
        cache: &mut LayerCache<B>,
        see: &mut Seen<'_, B>,
    ) -> Tensor<B, 3> {
        see("attn_in", &x);
        let [n, t, _] = x.dims();
        let (heads, kv_heads, d) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
        let total = start + t;
        let unit = Norm::unscaled(cfg.eps);
        let q = project(x.clone(), &self.q_proj).reshape([n, t, heads, d]);
        let k = project(x.clone(), &self.k_proj).reshape([n, t, kv_heads, d]);
        let v = project(x.clone(), &self.v_proj).reshape([n, t, kv_heads, d]);
        let q = unit.forward(q).mul_scalar(cfg.qk_scale).swap_dims(1, 2);
        let k = unit.forward(k).swap_dims(1, 2);
        let (q, k) = match rope {
            Some(rope) => (rope.apply(q), rope.apply(k)),
            None => (q, k),
        };
        let at = [0..n, 0..kv_heads, start..total, 0..d];
        cache.k = cache.k.clone().slice_assign(at.clone(), k);
        cache.v = cache.v.clone().slice_assign(at, v.swap_dims(1, 2));
        let seen = [0..n, 0..kv_heads, 0..total, 0..d];
        let window = (!cfg.is_global(index)).then_some(cfg.sliding_window);
        let out = parted_attention(
            q,
            cache.k.clone().slice(seen.clone()),
            cache.v.clone().slice(seen),
            mask(start, t, window, &x.device()),
            (d as f64).powf(-0.5),
            cache.threads,
        );
        let context = out.swap_dims(1, 2).reshape([n, t, heads * d]);
        let context = context * sigmoid(project(x, &self.gate_proj));
        see("attn_ctx", &context);
        project(context, &self.o_proj)
    }
}

impl<B: Backend> Layer<B> {
    /// A layer with its initialiser's weights.
    pub fn new(cfg: &GlimmerConfig, device: &B::Device) -> Self {
        Self {
            input_layernorm: CenteredNorm::new(cfg.hidden, cfg.eps, device),
            self_attn: Attention::new(cfg, device),
            post_attention_layernorm: CenteredNorm::new(cfg.hidden, cfg.post_norm_eps, device),
            pre_feedforward_layernorm: CenteredNorm::new(cfg.hidden, cfg.eps, device),
            mlp: Mlp {
                gate_proj: linear(cfg.hidden, cfg.ff, device),
                up_proj: linear(cfg.hidden, cfg.ff, device),
                down_proj: linear(cfg.ff, cfg.hidden, device),
            },
            post_feedforward_layernorm: CenteredNorm::new(cfg.hidden, cfg.post_norm_eps, device),
        }
    }

    /// Layer `index` of a checkpoint (its `model.language_model.layers.{index}.` tensors, every
    /// other tensor of the files left unread), computing in `precision`.
    pub fn pretrained(
        config: &GlimmerConfig,
        index: usize,
        weights: &str,
        files: &[&str],
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        config.check();
        assert!(index < config.layers, "layer {index} of {}", config.layers);
        let mut layer = Self::new(config, device);
        let prefix = format!(r"^model\.language_model\.layers\.{index}\.");
        // Every name the remap did not shorten belongs to another part of the model.
        let ignore = |name: &str| name.starts_with("model.") || name == "lm_head.weight";
        let loaded = load_safetensors_shards(
            &mut layer,
            &weights_files(weights, files),
            &Layout {
                remaps: &[(prefix.as_str(), "")],
                pytorch: true,
                ignore: &ignore,
            },
        )?;
        let layer = match precision {
            Precision::Bf16 => layer,
            Precision::F32 => layer.map(&mut ToF32),
        };
        Ok((layer, loaded))
    }

    /// The layer's output for the stream `x` at positions `start..`, its keys and values written
    /// into `cache`.
    pub fn forward(
        &self,
        cfg: &GlimmerConfig,
        index: usize,
        x: Tensor<B, 3>,
        rope: Option<&Rope<B>>,
        start: usize,
        cache: &mut LayerCache<B>,
    ) -> Tensor<B, 3> {
        self.forward_seen(cfg, index, x, rope, start, cache, &mut |_, _| {})
    }

    /// Layer `index`'s output for whole sequences `x` (`[n, t, hidden]`) from position 0, `see` as in
    /// [`Layer::forward_seen`]: a run a layer at a time, many sequences through one before the next.
    pub fn whole(
        &self,
        cfg: &GlimmerConfig,
        index: usize,
        x: Tensor<B, 3>,
        see: &mut Seen<'_, B>,
    ) -> Tensor<B, 3> {
        let [n, t, _] = x.dims();
        let (dtype, device) = (x.dtype(), x.device());
        let rope = cfg
            .rope_theta_of(index)
            .map(|theta| Rope::new(0, t, cfg.head_dim, theta, dtype, &device));
        let mut cache = LayerCache::for_sequences(n, cfg, t, dtype, &device);
        self.forward_seen(cfg, index, x, rope.as_ref(), 0, &mut cache, see)
    }

    /// [`Layer::forward`], handing `see` what each of the layer's matrices reads (`attn_in` for the
    /// query, key, value and gate projections, `attn_ctx` for the output's, `mlp_in` for the MLP's
    /// gate and up, `mlp_hidden` for down): what a quantizer calibrates on.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_seen(
        &self,
        cfg: &GlimmerConfig,
        index: usize,
        x: Tensor<B, 3>,
        rope: Option<&Rope<B>>,
        start: usize,
        cache: &mut LayerCache<B>,
        see: &mut Seen<'_, B>,
    ) -> Tensor<B, 3> {
        let h = self.input_layernorm.forward(x.clone());
        let h = self
            .self_attn
            .forward(cfg, index, h, rope, start, cache, see);
        let x = x + self.post_attention_layernorm.forward(h);

        let h = self.pre_feedforward_layernorm.forward(x.clone());
        let m = &self.mlp;
        see("mlp_in", &h);
        let h = silu(project(h.clone(), &m.gate_proj)) * project(h, &m.up_proj);
        see("mlp_hidden", &h);
        x + self
            .post_feedforward_layernorm
            .forward(project(h, &m.down_proj))
    }
}
