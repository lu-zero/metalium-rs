//! One shard ([`Shard`]) and its part of a layer's attention and MLP.

use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{Bool, DType, Tensor};
use burn_tt::{BoundedBias, BoundedKeys};

use super::super::GlimmerConfig;
use super::cache::{Access, Seen};
use super::norm::{ScaledNorm, TILE_ROWS};
use super::product::{cast, product, split, swiglu, Part};
use super::weights::{projection, Storage, Weights};
use crate::parallel::ShardSpec;
use crate::rope::Rope;

#[derive(Clone, Debug)]
pub(super) struct ShardLayer<B: Backend> {
    pub(super) input_norm: ScaledNorm<B>,
    /// `q | k | v | gate`, one product of the normed stream: queries and keys are normed a head at a
    /// time where it leaves them.
    pub(super) qkvg: Tensor<B, 2>,
    pub(super) o: Tensor<B, 2>,
    pub(super) attention_norm: ScaledNorm<B>,
    pub(super) mlp_norm: ScaledNorm<B>,
    pub(super) gate_up: Tensor<B, 2>,
    pub(super) down: Tensor<B, 2>,
    pub(super) output_norm: ScaledNorm<B>,
}

/// One shard: its part of every layer and of the ends, on its device.
#[derive(Clone, Debug)]
pub(super) struct Shard<B: Backend> {
    /// `[vocab, hidden / n]`.
    pub(super) table: Tensor<B, 2>,
    pub(super) embed_norm: ScaledNorm<B>,
    pub(super) layers: Vec<ShardLayer<B>>,
    /// The scale a column of `q | k`, each head normed on its own: queries to
    /// `qk_scale / sqrt(head_dim)`, so that attention scales by 1, keys to 1.
    qk_norm: ScaledNorm<B>,
    /// The same norm of a head laid along a row, unscaled, and the scale its scores then take.
    head_norm: ScaledNorm<B>,
    q_scale: f32,
    pub(super) norm: ScaledNorm<B>,
    /// `[hidden, vocab / n]`.
    pub(super) head: Tensor<B, 2>,
    pub(super) device: B::Device,
}

impl<B: Backend> Shard<B> {
    pub(super) fn new(
        cfg: &GlimmerConfig,
        depth: usize,
        shard: ShardSpec,
        weights: &dyn Weights,
        storage: &Storage<'_, B>,
        device: &B::Device,
    ) -> Self {
        let h = cfg.hidden;
        let d = cfg.head_dim;
        let centred = |name: String, eps: f64| {
            let scale = weights.vector(&name).into_iter().map(|w| 1.0 + w).collect();
            match shard.world {
                2 => ScaledNorm::of_stream(scale, eps, device),
                _ => ScaledNorm::new(scale, eps, device),
            }
        };
        let (q, kv) = (shard.share(cfg.heads * d), shard.share(cfg.kv_heads * d));
        let held = |l: usize, name: &str| projection(cfg, shard, l, name, weights, storage, device);
        let layers = (0..depth)
            .map(|l| {
                let at = |name: &str| format!("layers.{l}.{name}");
                ShardLayer {
                    input_norm: centred(at("input_layernorm"), cfg.eps),
                    qkvg: held(l, "self_attn.qkvg"),
                    o: held(l, "self_attn.o_proj"),
                    attention_norm: centred(at("post_attention_layernorm"), cfg.post_norm_eps),
                    mlp_norm: centred(at("pre_feedforward_layernorm"), cfg.eps),
                    gate_up: held(l, "mlp.gate_up"),
                    down: held(l, "mlp.down_proj"),
                    output_norm: centred(at("post_feedforward_layernorm"), cfg.post_norm_eps),
                }
            })
            .collect();
        let table = weights.joined(&[("embed_tokens", shard.share(h))], 0..cfg.vocab);
        let q_scale = (cfg.qk_scale / (d as f64).sqrt()) as f32;
        Self {
            table: (storage.table)(table, device),
            embed_norm: ScaledNorm::new(vec![1.0; h], cfg.eps, device),
            layers,
            qk_norm: ScaledNorm::new(
                [vec![q_scale; q.len()], vec![1.0; kv.len()]].concat(),
                cfg.eps,
                device,
            ),
            head_norm: ScaledNorm::new(vec![1.0; d], cfg.eps, device),
            q_scale,
            norm: ScaledNorm::new(weights.vector("norm"), cfg.eps, device),
            head: (storage.matrix)(
                weights.joined(&[("lm_head", shard.share(cfg.vocab))], 0..h),
                weights.format("lm_head"),
                device,
            ),
            device: device.clone(),
        }
    }
}

/// A shard's heads as attention folds them.
#[derive(Clone, Copy, Debug)]
pub(super) struct Heads {
    /// Query heads and key/value heads on the shard.
    pub(super) q: usize,
    pub(super) kv: usize,
    pub(super) d: usize,
}

impl Heads {
    /// The rows a step of `r` tokens a sequence lays each key/value head's queries and its keys along,
    /// `r` a head: whole tiles.
    pub(super) fn filled(self, r: usize) -> usize {
        ((self.q / self.kv + 1) * r).next_multiple_of(TILE_ROWS)
    }
}

impl<B: Backend> ShardLayer<B> {
    /// The shard's part of the attention's output for the normed stream `h`, and the layer's new keys
    /// and values.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_part(
        &self,
        shard: &Shard<B>,
        heads: Heads,
        rope: Option<&Rope<B>>,
        access: &Access<B>,
        [cache_k, cache_v]: [Tensor<B, 4>; 2],
        h: Tensor<B, 3>,
        part: Part,
    ) -> (Tensor<B, 3>, [Tensor<B, 4>; 2]) {
        let [n, t, _] = h.dims();
        let Heads { q: qh, kv, d } = heads;
        let kv_dtype = cache_k.dtype();
        let projected = product(h, &self.qkvg);
        let [qk, v, gate] = split(projected, [(qh + kv) * d, kv * d, qh * d]);
        if let Seen::Stepped { bias, fill } = &access.seen {
            // Each key/value head's queries, then its keys, a row each of whole tiles, a head's `t`
            // together: normed and turned together, and one block of queries.
            let groups = qh / kv;
            let [q, k] = split(qk, [qh * d, kv * d]);
            // `[n, t, h d]` as `[n, h, t, d]`, and back.
            let apart = |x: Tensor<B, 3>, h: usize| match t {
                1 => x.reshape([n, h, 1, d]),
                _ => x.reshape([n, t, h, d]).swap_dims(1, 2),
            };
            let beside = |x: Tensor<B, 4>, h: usize| match t {
                1 => x.reshape([n, 1, h * d]),
                _ => x
                    .reshape([n, h, t, d])
                    .swap_dims(1, 2)
                    .reshape([n, t, h * d]),
            };
            let mut rows = vec![
                apart(q, qh).reshape([n, kv, groups * t, d]),
                apart(k, kv).reshape([n, kv, t, d]),
            ];
            rows.extend(fill.clone());
            let filled = heads.filled(t);
            let rows = Tensor::cat(rows, 2).reshape([n * kv, filled, d]);
            let rows = shard.head_norm.forward(rows, DType::F32);
            let rows = rows.reshape([n, kv, filled, d]);
            let rows = match rope {
                Some(rope) => rope.apply(rows),
                None => rows,
            };
            let k = beside(rows.clone().narrow(2, groups * t, t), kv);
            let new = [
                access.write(cache_k, cast(k, kv_dtype)),
                access.write(cache_v, cast(v, kv_dtype)),
            ];
            let [k, v] = new.clone().map(|x| access.read(x, d));
            let bias = Some(bias.clone());
            let context = bounded(rows, &[BoundedKeys { k, v, bias }], shard.q_scale);
            let context = beside(context.narrow(2, 0, groups * t), qh);
            let context = cast(context * sigmoid(gate), part.operand);
            return (part.product(context, &self.o), new);
        }
        // Each head normed and turned where its projection left it.
        let [q, k] = split(shard.qk_norm.grouped(qk, d), [qh * d, kv * d]);
        let heads = |x: Tensor<B, 3>, h: usize| x.reshape([n, t, h, d]).swap_dims(1, 2);
        let rows = |x: Tensor<B, 4>, h: usize| x.swap_dims(1, 2).reshape([n, t, h * d]);
        let (q, k) = match rope {
            Some(rope) => (
                rope.apply(heads(q, qh)),
                rows(rope.apply_as(heads(k, kv), kv_dtype), kv),
            ),
            None => (heads(q, qh), cast(k, kv_dtype)),
        };
        let v = cast(v, kv_dtype);
        let new = [
            access.write(cache_k, k.clone()),
            access.write(cache_v, v.clone()),
        ];
        let [keys, values] = new.clone().map(|x| access.read(x, d));
        let context = match &access.seen {
            Seen::Marked(mask) => attend(q, keys, values, mask.clone()),
            Seen::Biased { cache, own } => {
                let mut segments = vec![BoundedKeys {
                    k: keys,
                    v: values,
                    bias: Some(match own {
                        Some(_) => BoundedBias::Shared(cache.clone()),
                        None => BoundedBias::Position(cache.clone()),
                    }),
                }];
                if let Some(own) = own {
                    segments.push(BoundedKeys {
                        k: heads(k, kv),
                        v: heads(v, kv),
                        bias: Some(BoundedBias::Position(own.clone())),
                    });
                }
                bounded(q, &segments, 1.0)
            }
            Seen::Stepped { .. } => unreachable!("returned above"),
        };
        let context = cast(rows(context, qh) * sigmoid(gate), part.operand);
        (part.product(context, &self.o), new)
    }

    /// The shard's part of the MLP's output for the normed stream `h`.
    pub(super) fn mlp_part(&self, h: Tensor<B, 3>, part: Part) -> Tensor<B, 3> {
        swiglu(h, &self.gate_up, &self.down, part)
    }
}

/// Attention over bounded scores: the card's op, or its composition.
pub(super) fn bounded<B: Backend>(
    q: Tensor<B, 4>,
    keys: &[BoundedKeys<B>],
    scale: f32,
) -> Tensor<B, 4> {
    let scale = f64::from(scale);
    burn_tt::attention_bounded(&q, keys, scale)
        .unwrap_or_else(|| burn_tt::attention_bounded_folded(q, keys, scale))
}

/// Attention scaled by 1 over keys and values as the cache holds them: `q` `[n, h, t, d]`, each
/// key/value head's query heads together, `mask` `[n, 1, t, l]`.
fn attend<B: Backend>(
    q: Tensor<B, 4>,
    keys: Tensor<B, 4>,
    values: Tensor<B, 4>,
    mask: Tensor<B, 4, Bool>,
) -> Tensor<B, 4> {
    let [n, h, t, d] = q.dims();
    let kv = keys.dims()[1];
    let groups = h / kv;
    let (keys, values) = if burn_tt::attention_wide::<B>() {
        (keys, values)
    } else {
        (cast(keys, q.dtype()), cast(values, q.dtype()))
    };
    let mask = if t > 1 && groups > 1 {
        mask.repeat_dim(2, groups)
    } else {
        mask
    };
    attention(
        q.reshape([n, kv, groups * t, d]),
        keys,
        values,
        Some(mask),
        None,
        AttentionModuleOptions {
            scale: Some(1.0),
            softcap: None,
            is_causal: false,
        },
    )
    .reshape([n, h, t, d])
}

/// A shard's stream between two products.
pub(super) struct Stream<B: Backend> {
    /// `[n, t, hidden]`, F32.
    pub(super) x: Tensor<B, 3>,
    /// `x` as the next product's norm leaves it, where it was made with `x`.
    pub(super) normed: Option<Tensor<B, 3>>,
}

impl<B: Backend> Stream<B> {
    /// The stream normed for its next product, by `norm` unless it was made so.
    pub(super) fn normed(&mut self, norm: &ScaledNorm<B>, operand: DType) -> Tensor<B, 3> {
        let made = self.normed.take();
        made.unwrap_or_else(|| norm.forward(self.x.clone(), operand))
    }
}
