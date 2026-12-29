//! One pre-norm layer: grouped-query attention and the MLP, their projections apart or fused.

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::tensor::activation::silu;
use burn::tensor::backend::Backend;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{DType, Tensor};

use super::cache::Write;
use super::config::LlamaConfig;
use crate::rope::Rope;

pub(super) fn linear<B: Backend>(inp: usize, out: usize, device: &B::Device) -> Linear<B> {
    LinearConfig::new(inp, out).with_bias(false).init(device)
}

pub(super) fn rms_norm<B: Backend>(cfg: &LlamaConfig, device: &B::Device) -> RmsNorm<B> {
    RmsNormConfig::new(cfg.hidden)
        .with_epsilon(cfg.eps)
        .init(device)
}
#[cfg(doc)]
use super::Llama;
#[cfg(doc)]
use crate::kv_cache::FixedCache;

/// `norm.forward(x)`: on the card one op with its scale where it can be (`burn_tt::rms_norm`, bit
/// for bit the module), else the module.
pub(super) fn normed<B: Backend, const D: usize>(
    norm: &RmsNorm<B>,
    x: Tensor<B, D>,
) -> Tensor<B, D> {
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
    pub(super) q_proj: Option<Linear<B>>,
    pub(super) k_proj: Option<Linear<B>>,
    pub(super) v_proj: Option<Linear<B>>,
    pub(super) o_proj: Linear<B>,
    /// `q|k|v` as one `[hidden, q + 2 kv]` matrix ([`Llama::fused`]), in place of the three
    /// projections above. `None` as loaded.
    pub(super) qkv: Option<Linear<B>>,
}

#[derive(Module, Debug)]
pub struct Mlp<B: Backend> {
    /// The two projections as loaded; `None` once fused into [`Mlp::gate_up`].
    pub(super) gate_proj: Option<Linear<B>>,
    pub(super) up_proj: Option<Linear<B>>,
    pub(super) down_proj: Linear<B>,
    /// `gate|up` as one `[hidden, 2 ff]` matrix ([`Llama::fused`]), as `qkv` is.
    pub(super) gate_up: Option<Linear<B>>,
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
pub(super) fn part<B: Backend>(p: &Option<Linear<B>>) -> &Linear<B> {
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
pub(super) fn split<B: Backend, const N: usize>(
    y: Tensor<B, 3>,
    widths: [usize; N],
) -> [Tensor<B, 3>; N] {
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
    pub(super) self_attn: SelfAttn<B>,
    post_attention_layernorm: RmsNorm<B>,
    pub(super) mlp: Mlp<B>,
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

/// A named activation boundary: what each of a layer's products reads passes through it
/// (`"layers.3.attn_in"`, `attn_ctx`, `mlp_in` and `mlp_hidden`), so a precision plan can hold an
/// activation in another format ([`crate::quant`]) and a quantizer can see it (`tt-quant`).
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
    pub(super) fn new(cfg: &LlamaConfig, device: &B::Device) -> Self {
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
    pub(super) fn fuse(&mut self) {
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
    pub(super) fn forward(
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
        let h = hook(
            "attn_in",
            normed_as(&self.input_layernorm, x.clone(), operand),
        );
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

        let h = hook(
            "mlp_in",
            normed_as(&self.post_attention_layernorm, x.clone(), operand),
        );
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
