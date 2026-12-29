//! The full-attention mixer ([`GatedAttention`]), eager and over a fixed-shape cache.

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{Bool, Int, Tensor};

use super::config::Qwen35Config;
use super::norm::CenteredNorm;
use super::projection::{concat, linear, split_columns};
use crate::chosen_keys::{ChosenKeys, BY_ROW};
use crate::kv_cache::FixedWrite;
use crate::llama::{project, repeat_kv};
use crate::rope::Rope;

/// Full attention with q/k norms, partial rotary embeddings and a sigmoid output gate.
#[derive(Module, Debug)]
pub struct GatedAttention<B: Backend> {
    /// `[hidden, heads 2 head_dim]`: each head's query, then its gate.
    q_proj: Option<Linear<B>>,
    k_proj: Option<Linear<B>>,
    v_proj: Option<Linear<B>>,
    /// `q|k|v` as one `[hidden, 2 q + 2 kv]` matrix, the three then `None` ([`Qwen35::prepared`]).
    pub(super) qkv: Option<Linear<B>>,
    o_proj: Linear<B>,
    q_norm: CenteredNorm<B>,
    k_norm: CenteredNorm<B>,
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
