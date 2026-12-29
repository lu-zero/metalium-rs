//! DFlash-2 ([`super::super::dflash`]) in the target's shards: a [`ShardedGlimmer`] with a draft
//! drafts a block of every sequence and checks it in **one** pass ([`ShardedGlimmer::round`]).
//!
//! **Shards.** Shard `c` of `n` holds, of every draft layer, the attention heads and the part of the
//! MLP's width a target's shard does, and `1/n` of `fc`'s outputs; the target's shares of the table
//! and the head serve the draft too. The filters, the norms, the selector and its codebooks are whole
//! on each shard. Every shard computes the same drafts from the same bits.
//!
//! **Context.** A draft layer's keys and values lie in a ring as a sliding layer's do, of the same
//! rows, but a row a head: `[sequences, heads, ring, head_dim]`. Every pass of the target ends by
//! writing its tokens' rows there from the streams it tapped. A block writes its own at the rows of
//! its positions, which the pass that checks it then writes over; a block sees by position, so what
//! refused tokens left is written over before anything reads it.

use std::ops::Range;
use std::sync::Arc;

use burn::tensor::backend::Backend;
use burn::tensor::{Bool, DType, Int, Tensor, TensorData};
use burn_tt::storage::Rows;
use burn_tt::{BoundedBias, BoundedKeys};

use super::super::dflash::DFlashConfig;
use super::cache::{Index, Pass};
use super::layer::bounded;
use super::norm::{ScaledNorm, TILE_ROWS};
use super::product::{cast, product, product_as, split, swiglu, Part};
use super::{ShardedCache, ShardedGlimmer, Storage, Weights, STEP_ROWS};
use crate::generate::{float_input, input, TracedBackend};
use crate::parallel::ShardSpec;
use crate::rope::Rope;

/// A shard's storage of the matrices named, side by side, of the input rows given.
type Matrices<'a, B> = &'a dyn Fn(&[(&str, Range<usize>)], Range<usize>) -> Tensor<B, 2>;

/// The two-tap filters around a sublayer.
#[derive(Clone, Debug)]
struct Conv<B: Backend> {
    /// `[side][tap]`, `[_, hidden]`: one row, or a tile row of equal rows where the card's op for a
    /// filter reads them (`burn_tt::grouped_filter`).
    fixed: [[Tensor<B, 2>; 2]; 2],
    /// `[hidden, 2 sides x 2 taps x groups]`.
    projection: Tensor<B, 2>,
    /// Columns of a group.
    group: usize,
}

#[derive(Clone, Debug)]
struct DraftLayer<B: Backend> {
    input_norm: ScaledNorm<B>,
    attention_conv: Conv<B>,
    q: Tensor<B, 2>,
    /// `k | v`, of the block's rows and of the context's.
    kv: Tensor<B, 2>,
    o: Tensor<B, 2>,
    /// Its gains with the scores' `1 / sqrt(head_dim)`.
    q_norm: ScaledNorm<B>,
    k_norm: ScaledNorm<B>,
    mlp_norm: ScaledNorm<B>,
    mlp_conv: Conv<B>,
    gate_up: Tensor<B, 2>,
    down: Tensor<B, 2>,
}

#[derive(Clone, Debug)]
struct DraftShard<B: Backend> {
    /// `[taps x hidden, hidden / n]`.
    fc: Tensor<B, 2>,
    context_norm: ScaledNorm<B>,
    layers: Vec<DraftLayer<B>>,
    norm: ScaledNorm<B>,
    /// Each group's coefficient to its channels: ones, `[groups, hidden]`.
    spread: Tensor<B, 2>,
    /// The selector's projection, `[hidden, rank]`, and its codebooks, `[vocab, rank]`.
    selector: Tensor<B, 2>,
    /// What makes the places [`largest`] gives in the shard's part of the vocabulary places in the
    /// whole: zeros for the values, the part's first token for the places, `[1, 2 candidates]`.
    starts: Tensor<B, 2>,
    before: Tensor<B, 2>,
    after: Tensor<B, 2>,
}

/// A draft over a [`ShardedGlimmer`]'s shards.
#[derive(Clone, Debug)]
pub(super) struct ShardedDraft<B: Backend> {
    pub(super) config: DFlashConfig,
    shards: Vec<DraftShard<B>>,
    /// Query heads, and key/value heads, a shard.
    q: usize,
    pub(super) kv: usize,
}

/// What blocks index a shard's rings and their own rows with.
#[derive(Clone, Debug)]
pub(super) struct DraftIndex<B: Backend> {
    /// Sequence `s`'s head `h`'s first row in a ring, `[sequences, heads, 1]`.
    first: Tensor<B, 3, Int>,
    blocks: Vec<Block<B>>,
}

/// The constants of blocks of `r` rows a sequence.
#[derive(Clone, Debug)]
struct Block<B: Backend> {
    r: usize,
    /// The row before each of the sequences' rows, `[sequences r]`; a first row's is itself, and
    /// `follows` (`[1, sequences r, 1]`) zero for it, one for the others.
    before: Tensor<B, 1, Int>,
    follows: Tensor<B, 3>,
    /// The first rows, `[sequences r, candidates]`.
    first: Tensor<B, 2, Bool>,
    /// A mask token for each row after a first, `[sequences, r - 1]`.
    masks: Tensor<B, 2, Int>,
    /// Each sequence's first candidate of its second row, in all of them end to end.
    second: Tensor<B, 1, Int>,
    /// The rows of zeros that fill each key/value head's queries up to whole tiles, where they are not.
    fill: Option<Tensor<B, 4>>,
}

impl<B: Backend> DraftIndex<B> {
    pub(super) fn new(
        draft: &ShardedDraft<B>,
        batch: usize,
        ring: usize,
        device: &B::Device,
    ) -> Self {
        let k = draft.config.candidates;
        let ints = |v: Vec<i32>| {
            let n = v.len();
            Tensor::<B, 1, Int>::from_data(TensorData::new(v, [n]), device)
        };
        let first = (0..batch * draft.kv).map(|h| (h * ring) as i32).collect();
        let block = |r: usize| {
            let m = batch * r;
            let begins = |i: usize| i % r == 0;
            let before = (0..m).map(|i| (i - usize::from(!begins(i))) as i32);
            let follows: Vec<f32> = (0..m).map(|i| f32::from(!begins(i))).collect();
            let queries = draft.q / draft.kv * r;
            let fill = queries.next_multiple_of(TILE_ROWS) - queries;
            let fill = (fill > 0).then(|| {
                let dims = [batch, draft.kv, fill, draft.config.head_dim];
                Tensor::zeros(dims, (device, DType::F32))
            });
            let first: Vec<bool> = (0..m * k).map(|i| begins(i / k)).collect();
            Block {
                r,
                before: ints(before.collect()),
                follows: Tensor::from_data(
                    TensorData::new(follows, [1, m, 1]),
                    (device, DType::F32),
                ),
                first: Tensor::from_data(TensorData::new(first, [m, k]), device),
                masks: ints(vec![draft.config.mask_token; batch * (r - 1)]).reshape([batch, r - 1]),
                second: ints((0..batch).map(|s| ((s * r + 1) * k) as i32).collect()),
                fill,
            }
        };
        Self {
            first: ints(first).reshape([batch, draft.kv, 1]),
            blocks: STEP_ROWS
                .into_iter()
                .filter(|&r| r > 1)
                .map(block)
                .collect(),
        }
    }

    /// Every table put on its card as a round reads it. A table reshaped is another tensor, so one
    /// uploaded in another shape would still be uploaded, and laid out, by the first capture.
    pub(super) fn upload(&self)
    where
        B: TracedBackend,
    {
        input(&self.first);
        for b in &self.blocks {
            input(&b.before);
            input(&b.masks);
            input(&b.second);
            float_input(&b.follows);
            b.fill.iter().for_each(|f| drop(float_input(f)));
            // A mask has no upload of its own: the op that reads it, once.
            let zeros = Tensor::<B, 2, Int>::zeros(b.first.dims(), &b.first.device());
            let read = zeros.clone().mask_where(b.first.clone(), zeros);
            let _ = read.into_data();
        }
    }
}

/// What a round leaves on each shard.
pub struct Round<B: Backend> {
    /// The tokens it checked, `[n, r]`: each sequence's last one, then its drafts. Every shard's are
    /// the same.
    pub tokens: Vec<Tensor<B, 2, Int>>,
    /// The target's logits after each, as [`ShardedGlimmer::step`]'s.
    pub logits: Vec<Tensor<B, 2>>,
    pub state: Vec<Vec<Tensor<B, 4>>>,
}

impl<B: Backend> Conv<B> {
    fn new(
        name: &str,
        cfg: &DFlashConfig,
        weights: &dyn Weights,
        matrix: Matrices<'_, B>,
        device: &B::Device,
    ) -> Self {
        let h = cfg.hidden;
        let base = weights.vector(&format!("{name}.base_kernel"));
        let rows = match burn_tt::grouped_filter_on::<B>(device, h, cfg.block) {
            true => TILE_ROWS,
            false => 1,
        };
        let fixed = |side: usize, tap: usize| {
            let at = (2 * side + tap) * h;
            let row = TensorData::new(base[at..at + h].repeat(rows), [rows, h]);
            Tensor::from_data(row, (device, DType::F32))
        };
        let projection = format!("{name}.kernel_projection");
        Self {
            fixed: [0, 1].map(|side| [0, 1].map(|tap| fixed(side, tap))),
            projection: matrix(&[(&projection, 0..4 * (h / cfg.conv_group))], 0..h),
            group: cfg.conv_group,
        }
    }

    /// Filter `side` over the block's rows, the sum of `parts` (`[1, m, hidden]`), by the projected
    /// `coefficients`, and the stream `add` added: the card's one op, or its composition, which is
    /// not bit for bit the same. The result is rounded once to `dtype`.
    #[allow(clippy::too_many_arguments)]
    fn filter(
        &self,
        spread: &Tensor<B, 2>,
        block: &Block<B>,
        parts: Vec<Tensor<B, 3>>,
        coefficients: &Tensor<B, 3>,
        side: usize,
        add: Option<&Tensor<B, 3>>,
        dtype: DType,
    ) -> Tensor<B, 3> {
        let [one, m, h] = parts[0].dims();
        let groups = spread.dims()[0];
        let taps = [0, 1].map(|tap| (2 * side + tap) * groups);
        let fixed = &self.fixed[side];
        let rows = coefficients.clone().reshape([m, 4 * groups]);
        let one_op = (self.group == burn_tt::FILTER_GROUP).then(|| {
            let parts: Vec<_> = parts.iter().collect();
            let fixed = [&fixed[0], &fixed[1]];
            burn_tt::grouped_filter(&parts, &rows, taps, fixed, add, block.r, dtype)
        });
        if let Some(y) = one_op.flatten() {
            return y;
        }
        let x = parts.into_iter().map(|p| cast(p, DType::F32));
        let x = x.reduce(|a, b| a + b).expect("a part a shard");
        let at = |tap: usize| {
            let own = coefficients.clone().narrow(2, taps[tap], groups);
            let fixed = fixed[tap].clone().narrow(0, 0, 1).reshape([1, 1, h]);
            fixed + product(own, spread)
        };
        let before = x.clone().reshape([m, h]).select(0, block.before.clone());
        let before = before.reshape([one, m, h]) * block.follows.clone();
        let y = at(0) * x + at(1) * before;
        let y = match add {
            Some(add) => add.clone() + y,
            None => y,
        };
        cast(y, dtype)
    }
}

impl<B: Backend> DraftShard<B> {
    fn new(
        cfg: &DFlashConfig,
        shard: ShardSpec,
        weights: &dyn Weights,
        storage: &Storage<'_, B>,
        device: &B::Device,
    ) -> Self {
        let (h, d) = (cfg.hidden, cfg.head_dim);
        let matrix = |parts: &[(&str, Range<usize>)], inputs: Range<usize>| {
            (storage.matrix)(weights.joined(parts, inputs), None, device)
        };
        let norm = |name: &str| ScaledNorm::new(weights.vector(name), cfg.eps, device);
        // The scores' `1 / sqrt(d)` lies in the queries' gains: attention then scales by 1, as the
        // target's does, and the card's op takes its mask.
        let scaled = |name: &str| {
            let gains = weights.vector(name).into_iter();
            gains.map(|g| g * (d as f32).powf(-0.5)).collect()
        };
        let (q, kv) = (shard.share(cfg.heads * d), shard.share(cfg.kv_heads * d));
        let ff = shard.share(cfg.ff);
        let layers = (0..cfg.layers).map(|l| {
            let at = |name: &str| format!("layers.{l}.{name}");
            let conv = |name: &str| Conv::new(&at(name), cfg, weights, &matrix, device);
            DraftLayer {
                input_norm: norm(&at("input_layernorm")),
                attention_conv: conv("attention_conv"),
                q: matrix(&[(&at("self_attn.q_proj"), q.clone())], 0..h),
                kv: matrix(
                    &[
                        (&at("self_attn.k_proj"), kv.clone()),
                        (&at("self_attn.v_proj"), kv.clone()),
                    ],
                    0..h,
                ),
                o: matrix(&[(&at("self_attn.o_proj"), 0..h)], q.clone()),
                q_norm: ScaledNorm::new(scaled(&at("self_attn.q_norm")), cfg.eps, device),
                k_norm: norm(&at("self_attn.k_norm")),
                mlp_norm: norm(&at("post_attention_layernorm")),
                mlp_conv: conv("mlp_conv"),
                gate_up: matrix(
                    &[
                        (&at("mlp.gate_proj"), ff.clone()),
                        (&at("mlp.up_proj"), ff.clone()),
                    ],
                    0..h,
                ),
                down: matrix(&[(&at("mlp.down_proj"), 0..h)], ff.clone()),
            }
        });
        let groups = h / cfg.conv_group;
        let spread = (0..groups * h).map(|i| f32::from(i / h == i % h / cfg.conv_group));
        let spread = Rows::new(spread.collect::<Vec<f32>>(), [groups, h]);
        let book = |name: &str| {
            let name = format!("candidate_selector.{name}");
            (storage.table)(
                weights.joined(&[(&name, 0..cfg.rank)], 0..cfg.vocab),
                device,
            )
        };
        Self {
            fc: matrix(&[("fc", shard.share(h))], 0..cfg.taps.len() * h),
            context_norm: norm("hidden_norm"),
            layers: layers.collect(),
            norm: norm("norm"),
            spread: (storage.matrix)(Arc::new(spread), None, device),
            selector: matrix(
                &[("candidate_selector.hidden_projection", 0..cfg.rank)],
                0..h,
            ),
            starts: {
                let first = shard.share(cfg.vocab).start as f32;
                let row = [0.0, first].map(|x| vec![x; cfg.candidates]).concat();
                let row = TensorData::new(row, [1, 2 * cfg.candidates]);
                Tensor::from_data(row, (device, DType::F32))
            },
            before: book("predecessor_codebook"),
            after: book("successor_codebook"),
        }
    }
}

/// Each row's `k` largest of `y`, best first, and after them their places as numbers: `[rows, 2 k]`.
fn largest<B: Backend>(y: Tensor<B, 2>, k: usize) -> Tensor<B, 2> {
    let one = (k == burn_tt::TOP_PAIRS).then(|| burn_tt::top_k_pairs(&y));
    one.flatten().unwrap_or_else(|| {
        let (values, at) = y.topk_with_indices(k, 1);
        Tensor::cat(vec![values, at.float().cast(DType::F32)], 1)
    })
}

/// The `k` largest of all of `parts`' ([`largest`]'s results side by side), in its form.
fn largest_of<B: Backend>(parts: Tensor<B, 2>, k: usize) -> Tensor<B, 2> {
    let n = parts.dims()[1] / (2 * k);
    let one = (k == burn_tt::TOP_PAIRS).then(|| burn_tt::top_k_of_pairs(&parts));
    one.flatten().unwrap_or_else(|| {
        let pick = |from: usize| {
            let each = (0..n).map(|c| parts.clone().narrow(1, 2 * k * c + from, k));
            Tensor::cat(each.collect(), 1)
        };
        let (values, at) = pick(0).topk_with_indices(k, 1);
        Tensor::cat(vec![values, pick(k).gather(1, at)], 1)
    })
}

impl<B: Backend> ShardedDraft<B> {
    /// An empty ring's shape for `batch` sequences.
    pub(super) fn ring(&self, batch: usize, ring: usize) -> [usize; 4] {
        [batch, self.kv, ring, self.config.head_dim]
    }

    /// The keys and values `layer` makes of `t` rows `h` of each of `n` sequences, at `rope`'s
    /// positions: `[n kv t, head_dim]`, a head's rows together.
    fn keys_values(
        &self,
        layer: &DraftLayer<B>,
        h: Tensor<B, 3>,
        n: usize,
        rope: &Rope<B>,
        dtype: DType,
    ) -> [Tensor<B, 2>; 2] {
        let (kv, d) = (self.kv, self.config.head_dim);
        let t = h.dims()[1] / n;
        let [k, v] = split(product(h, &layer.kv), [kv * d, kv * d]);
        // The heads of a sequence one after another, as one head's rows: whole tiles of a block's.
        let apart = |x: Tensor<B, 3>| {
            let x = x.reshape([n, t, kv, d]).swap_dims(1, 2);
            x.reshape([n, 1, kv * t, d])
        };
        let k = layer.k_norm.forward(apart(k), DType::F32);
        let k = rope.repeated(kv).apply_as(k, dtype);
        [k, cast(apart(v), dtype)].map(|x| x.reshape([n * kv * t, d]))
    }

    /// The rows of a ring's heads (all end to end) a pass writes, whose own rows are `own % ring`.
    fn rows(&self, ix: &DraftIndex<B>, own: Tensor<B, 1, Int>, n: usize) -> Tensor<B, 2, Int> {
        let t = own.dims()[0] / n;
        let shape = [n, self.kv, t];
        let own = own.reshape([n, 1, t]).expand(shape);
        (own + ix.first.clone().expand(shape)).reshape([n * self.kv * t, 1])
    }

    fn write(cache: Tensor<B, 4>, rows: &Tensor<B, 2, Int>, new: Tensor<B, 2>) -> Tensor<B, 4> {
        let shape @ [n, kv, ring, d] = cache.dims();
        burn_tt::write_rows(cache.reshape([n * kv * ring, d]), rows, new).reshape(shape)
    }
}

impl<B: Backend> ShardedCache<B> {
    /// Which of a ring's rows the rows of a block see, whose positions `own` (`[n r]`) are and whose
    /// own keys are written: `r` columns repeated down a tile a sequence, as [`BoundedBias::Tile`].
    fn block_bias(&self, ix: &Index<B>, own: Tensor<B, 1, Int>, window: usize) -> BoundedBias<B> {
        let (n, ring) = (self.batch, self.ring);
        let r = own.dims()[0] / n;
        let m = n * TILE_ROWS;
        let own = own.reshape([n, r]);
        let last = own.clone().narrow(1, r - 1, 1).expand([n, TILE_ROWS]);
        let last = last.reshape([1, m]);
        let own = own.repeat_dim(1, TILE_ROWS / r).reshape([1, m]);
        let rows = ix.column.clone().narrow(0, 0, ring).expand([ring, m]);
        // How long before the block's last row a ring's was written: since the sequence began, and
        // less than a window before the row that asks.
        let age = self.ages(last.clone(), rows);
        let within = last.clone() - own + (window as i64 - 1);
        let oldest = last.clone().mask_where(within.clone().lower(last), within);
        BoundedBias::Tile(self.bias(age.greater(oldest.expand([ring, m]))))
    }
}

impl<B: Backend> ShardedGlimmer<B> {
    /// The model with `config`'s draft, which every later cache keeps a context for.
    pub fn with_draft(
        mut self,
        config: &DFlashConfig,
        weights: &dyn Weights,
        storage: &Storage<'_, B>,
    ) -> Self {
        let of = self.of;
        let target = &self.config;
        assert_eq!(
            (
                config.hidden,
                config.vocab,
                config.head_dim,
                config.rope_theta
            ),
            (
                target.hidden,
                target.vocab,
                target.head_dim,
                target.rope_theta
            ),
            "the target's widths and rotary base"
        );
        assert!(
            config.kv_heads % of == 0
                && config.heads % config.kv_heads == 0
                && config.taps.iter().all(|&l| l < self.depth())
                && config.taps.is_sorted()
                && config.conv_taps == 2
                && (config.logit_scale, config.logit_cap) == (1.0, None),
            "{config:?} over {of} shards of {} layers",
            self.depth()
        );
        let shard = |(rank, device)| {
            let shard = ShardSpec { rank, world: of };
            DraftShard::new(config, shard, weights, storage, device)
        };
        let devices = self.devices();
        self.draft = Some(ShardedDraft {
            config: *config,
            shards: devices.iter().enumerate().map(shard).collect(),
            q: config.heads / of,
            kv: config.kv_heads / of,
        });
        self.files = match (&*self.files, &*weights.files()) {
            ("", _) | (_, "") => String::new(),
            (target, draft) => format!("{target}{draft}"),
        };
        self
    }

    /// Its draft's shape, if it has one.
    pub fn draft_config(&self) -> Option<&DFlashConfig> {
        self.draft.as_ref().map(|d| &d.config)
    }

    /// `state` with the rows of a pass's tokens written to the draft's context, from the streams the
    /// pass `tapped` (`[shard][tap]`, each `[n, t, hidden]`).
    pub(super) fn committed(
        &self,
        tapped: Vec<Vec<Tensor<B, 3>>>,
        passes: &[Pass<B>],
        cache: &ShardedCache<B>,
        mut state: Vec<Vec<Tensor<B, 4>>>,
    ) -> Vec<Vec<Tensor<B, 4>>> {
        let Some(draft) = &self.draft else {
            return state;
        };
        let n = cache.batch;
        let parts = tapped.into_iter().zip(&draft.shards).map(|(taps, shard)| {
            let [s, t, h] = taps[0].dims();
            let taps = taps.into_iter().map(|x| x.reshape([1, s * t, h])).collect();
            product_as(
                cast(Tensor::cat(taps, 2), self.operand),
                &shard.fc,
                self.operand,
            )
        });
        let features = self.gather(parts.collect());
        for (s, x) in features.into_iter().enumerate() {
            let shard = &draft.shards[s];
            let x = shard
                .context_norm
                .forward(cast(x, DType::F32), self.operand);
            let ix = cache.index[s]
                .draft
                .as_ref()
                .expect("a cache with a context");
            let rows = draft.rows(ix, passes[s].ring_rows.clone(), n);
            for (l, layer) in shard.layers.iter().enumerate() {
                let new = draft.keys_values(layer, x.clone(), n, &passes[s].own_rope, self.kv);
                for (i, new) in new.into_iter().enumerate() {
                    let at = 2 * (self.depth() + l) + i;
                    state[s][at] = ShardedDraft::write(state[s][at].clone(), &rows, new);
                }
            }
        }
        state
    }

    /// The tokens a round checks (`[n, r]` a shard) and the state with the block's own rows in the
    /// draft's rings: each sequence's `last` token (`[n]`), and `r - 1` drafts after it.
    #[allow(clippy::type_complexity)]
    fn drafted(
        &self,
        draft: &ShardedDraft<B>,
        last: &[Tensor<B, 1, Int>],
        r: usize,
        own: &[Tensor<B, 1, Int>],
        passes: &[Pass<B>],
        cache: &ShardedCache<B>,
    ) -> (Vec<Tensor<B, 2, Int>>, Vec<Vec<Tensor<B, 4>>>) {
        let (cfg, n) = (&draft.config, cache.batch);
        let (h, d, m) = (cfg.hidden, cfg.head_dim, n * r);
        let groups = draft.q / draft.kv;
        let index: Vec<_> = cache
            .index
            .iter()
            .map(|ix| ix.draft.as_ref().expect("a cache with a context"))
            .collect();
        let blocks: Vec<&Block<B>> = index
            .iter()
            .map(|ix| ix.blocks.iter().find(|b| b.r == r).expect("a block's rows"))
            .collect();
        let tokens: Vec<_> = last
            .iter()
            .zip(&blocks)
            .map(|(t, b)| Tensor::cat(vec![t.clone().reshape([n, 1]), b.masks.clone()], 1))
            .collect();
        let rows = self.embedded(&tokens).into_iter();
        let mut xs: Vec<Tensor<B, 3>> = rows
            .map(|x| cast(x.reshape([1, m, h]), DType::F32))
            .collect();
        let at: Vec<_> = (0..xs.len())
            .map(|s| {
                (
                    draft.rows(index[s], passes[s].ring_rows.clone(), n),
                    cache.block_bias(&cache.index[s], own[s].clone(), cfg.window),
                )
            })
            .collect();
        let mut state = cache.state.clone();
        // Every shard's parts of a row-parallel product, on each.
        let crossed = |parts: Vec<Tensor<B, 3>>| -> Vec<Vec<Tensor<B, 3>>> {
            match self.of {
                1 => parts.into_iter().map(|p| vec![p]).collect(),
                _ => self.link.all(parts),
            }
        };
        for l in 0..cfg.layers {
            let (mut parts, mut coefficients) = (Vec::new(), Vec::new());
            for (s, shard) in draft.shards.iter().enumerate() {
                let layer = &shard.layers[l];
                let x = layer.input_norm.forward(xs[s].clone(), DType::F32);
                let conv = &layer.attention_conv;
                let c = product(cast(x.clone(), self.operand), &conv.projection);
                let (spread, block) = (&shard.spread, blocks[s]);
                let x = conv.filter(spread, block, vec![x], &c, 0, None, self.operand);
                let rope = &passes[s].own_rope;
                let (rows, bias) = &at[s];
                let new = draft.keys_values(layer, x.clone(), n, rope, self.kv);
                let mut new = new.into_iter().enumerate().map(|(i, new)| {
                    let at = 2 * (self.depth() + l) + i;
                    state[s][at] = ShardedDraft::write(state[s][at].clone(), rows, new);
                    state[s][at].clone()
                });
                let [k, v] = [new.next(), new.next()].map(|x| x.expect("keys and values"));
                let q = product(x, &layer.q).reshape([n, r, draft.q, d]);
                let q = q.swap_dims(1, 2).reshape([n, draft.kv, groups * r, d]);
                let q = rope
                    .repeated(groups)
                    .apply(layer.q_norm.forward(q, DType::F32));
                let q = match &blocks[s].fill {
                    Some(fill) => Tensor::cat(vec![q, fill.clone()], 2),
                    None => q,
                };
                let bias = Some(bias.clone());
                let y = bounded(q, &[BoundedKeys { k, v, bias }], 1.0);
                let y = y.narrow(2, 0, groups * r);
                let y = y.reshape([n, draft.q, r, d]).swap_dims(1, 2);
                let y = cast(y.reshape([1, m, draft.q * d]), self.operand);
                parts.push(product_as(y, &layer.o, self.operand));
                coefficients.push(c);
            }
            for (s, parts) in crossed(parts).into_iter().enumerate() {
                let shard = &draft.shards[s];
                let conv = &shard.layers[l].attention_conv;
                let (c, x) = (&coefficients[s], Some(&xs[s]));
                xs[s] = conv.filter(&shard.spread, blocks[s], parts, c, 1, x, DType::F32);
            }
            let (mut parts, mut coefficients) = (Vec::new(), Vec::new());
            for (s, shard) in draft.shards.iter().enumerate() {
                let layer = &shard.layers[l];
                let x = layer.mlp_norm.forward(xs[s].clone(), DType::F32);
                let conv = &layer.mlp_conv;
                let c = product(cast(x.clone(), self.operand), &conv.projection);
                let (spread, block) = (&shard.spread, blocks[s]);
                let x = conv.filter(spread, block, vec![x], &c, 0, None, self.operand);
                let part = Part {
                    operand: self.operand,
                    stored: None,
                };
                parts.push(swiglu(x, &layer.gate_up, &layer.down, part));
                coefficients.push(c);
            }
            for (s, parts) in crossed(parts).into_iter().enumerate() {
                let shard = &draft.shards[s];
                let conv = &shard.layers[l].mlp_conv;
                let (c, x) = (&coefficients[s], Some(&xs[s]));
                xs[s] = conv.filter(&shard.spread, blocks[s], parts, c, 1, x, DType::F32);
            }
        }
        // Each shard's likeliest tokens of its share of the vocabulary, then of all of them.
        let k = cfg.candidates;
        let mut hidden = Vec::new();
        let parts = xs.into_iter().enumerate().map(|(s, x)| {
            let x = draft.shards[s].norm.forward(x, self.operand);
            let y = product(x.clone(), &self.shards[s].head);
            hidden.push(product(x, &draft.shards[s].selector));
            let part = y.dims()[2];
            let best = largest(y.reshape([m, part]), k);
            // Places in the whole vocabulary: the first shard's are already.
            let best = match self.of {
                1 => best,
                _ => best + draft.shards[s].starts.clone(),
            };
            best.reshape([1, m, 2 * k])
        });
        let parts = parts.collect();
        let all = match self.of {
            1 => parts,
            _ => self.gather(parts),
        };
        let tokens = all
            .into_iter()
            .zip(hidden)
            .enumerate()
            .map(|(s, (all, h))| {
                let all = all.reshape([m, 2 * k * self.of]);
                let best = match self.of {
                    1 => all,
                    _ => largest_of(all, k),
                };
                let (values, ids) = (best.clone().narrow(1, 0, k), best.narrow(1, k, k));
                draft.shards[s].walk(cfg, blocks[s], last[s].clone(), values, ids.int(), h)
            });
        let tokens = tokens.collect();
        (tokens, state)
    }

    /// A round of `r` tokens a sequence (of [`STEP_ROWS`], more than one): the draft's `r - 1` after
    /// each sequence's `last` token (`[n]` a shard) and its position in `positions`, checked by a
    /// [`Self::step`] of them all, whose tokens enter the draft's context. A sequence keeps the drafts
    /// the target agrees with and the target's own next token; its next round starts there.
    pub fn round(
        &self,
        last: &[Tensor<B, 1, Int>],
        positions: &[Tensor<B, 1, Int>],
        r: usize,
        len: usize,
        cache: &ShardedCache<B>,
    ) -> Round<B> {
        let draft = self.draft.as_ref().expect("a model with a draft");
        assert!(
            r > 1 && r <= draft.config.block && STEP_ROWS.contains(&r),
            "a block of {r} rows"
        );
        let (own, passes) = self.step_passes(positions, r, len, cache);
        let (tokens, state) = self.drafted(draft, last, r, &own, &passes, cache);
        let drafted = ShardedCache {
            state,
            ..cache.clone()
        };
        let (logits, state) = self.stepped(&tokens, &passes, &drafted);
        Round {
            tokens,
            logits,
            state,
        }
    }
}

impl<B: Backend> DraftShard<B> {
    /// The tokens of the blocks, `[n, r]`: each sequence's `last` one, then the greedy walk over its
    /// rows' candidates `ids` (`[n r, k]`, with the head's `values`), each the best after the one
    /// before by the head and by the selector over `h` (`[1, n r, rank]`).
    fn walk(
        &self,
        cfg: &DFlashConfig,
        block: &Block<B>,
        last: Tensor<B, 1, Int>,
        values: Tensor<B, 2>,
        ids: Tensor<B, 2, Int>,
        h: Tensor<B, 3>,
    ) -> Tensor<B, 2, Int> {
        let [m, k] = ids.dims();
        let (n, r, rank) = (m / block.r, block.r, cfg.rank);
        let lasts = last.clone().reshape([n, 1]).expand([n, r * k]);
        let before = ids
            .clone()
            .mask_where(block.first.clone(), lasts.reshape([m, k]))
            .select(0, block.before.clone());
        let code = |book: &Tensor<B, 2>, of: Tensor<B, 2, Int>| {
            let rows = book.clone().select(0, of.reshape([m * k]));
            cast(rows, DType::F32).reshape([m, k, rank])
        };
        let pairs = (code(&self.before, before) * h.reshape([m, 1, rank]))
            .matmul(code(&self.after, ids.clone()).swap_dims(1, 2));
        let scores = pairs + values.reshape([m, 1, k]);
        let best = scores.reshape([m * k, k]).argmax(1).reshape([m * k]);
        // The place of a row's first candidate, then of the one chosen, in all rows' end to end.
        let mut first = block.second.clone();
        let mut at = first.clone();
        let mut chosen = Vec::new();
        for _ in 1..r {
            let place = best.clone().select(0, at);
            let here = first.clone() + place.clone();
            chosen.push(here.clone().reshape([n, 1]));
            first = first.add_scalar(k as i64);
            at = first.clone() + place;
        }
        let chosen = Tensor::cat(chosen, 1).reshape([n * (r - 1)]);
        let drafts = ids.reshape([m * k]).select(0, chosen).reshape([n, r - 1]);
        Tensor::cat(vec![last.reshape([n, 1]), drafts], 1)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::dflash::tests::{taps_of, toy, TOY};
    use super::super::super::dflash::DFlashDrafter;
    use super::super::super::tests::{ids, TINY};
    use super::super::tests::{at, joined, run, sharded};
    use super::*;
    use burn_flex::{Flex, FlexDevice};

    const ROUND: usize = 4;
    const RING: usize = 12;
    const LEN: usize = 48;

    /// Rounds of three sequences at their own positions, on one shard and two: each one's drafts are
    /// the reference draft's after the tokens it has, whatever was refused before and through steps
    /// that keep some of their tokens, and the logits after its last token are its own step's. The
    /// rings wrap. The control: with the draft's context as the prompts left it, drafts differ.
    #[test]
    fn rounds_draft_what_the_draft_does_and_check_as_a_step() {
        let (target, draft) = toy();
        for shards in [1, 2] {
            let plain = sharded(&target, shards);
            let storage = Storage {
                matrix: &|s, _, d| super::super::f32s::<Flex>(&*s, d),
                table: &|s, d| super::super::f32s::<Flex>(&*s, d),
                operand: DType::F32,
                parts: None,
                kv: DType::F32,
            };
            let m = sharded(&target, shards).with_draft(&TOY, &draft, &storage);
            let mut texts: Vec<Vec<i32>> = [5usize, 17, 11]
                .iter()
                .map(|&n| {
                    (0..n)
                        .map(|i| ((i * i * 7 + 13 * i + n) % 61) as i32)
                        .collect()
                })
                .collect();
            let mut cache = m.cache_of(LEN, 3, RING);
            let filled: Vec<_> = texts
                .iter()
                .map(|p| {
                    let mut one = m.cache_of(LEN, 1, RING);
                    run(&m, &mut one, p, &[], 4);
                    one
                })
                .collect();
            let beside = |s: usize| -> Vec<Tensor<Flex, 4>> {
                let each = |i: usize| filled.iter().map(move |c| c.state[s][i].clone());
                (0..2 * (TINY.layers + TOY.layers))
                    .map(|i| Tensor::cat(each(i).collect(), 0))
                    .collect()
            };
            cache.set_state((0..shards).map(beside).collect());
            let prompts = cache.state.clone();
            let mut last = [3, 30, 44];
            let (mut worst, mut apart, mut drafts) = (0f32, 0, 0);
            for pass in 0..6 {
                let first: Vec<i64> = texts.iter().map(|t| t.len() as i64).collect();
                let anchors: Vec<i64> = last.iter().map(|&t| i64::from(t)).collect();
                let [anchors, first] = [&anchors, &first].map(|x| vec![at(x); shards]);
                let round = m.round(&anchors, &first, ROUND, LEN, &cache);
                let tokens = |r: &Round<Flex>, s: usize| -> Vec<i32> {
                    let t = r.tokens[s].clone().into_data().convert::<i32>();
                    t.to_vec().unwrap()
                };
                let got = tokens(&round, 0);
                assert_eq!(got, tokens(&round, shards - 1), "the shards' drafts");
                let stale = ShardedCache {
                    state: cache
                        .state
                        .iter()
                        .zip(&prompts)
                        .map(|(now, then)| {
                            let own = 2 * TINY.layers;
                            [&now[..own], &then[own..]].concat()
                        })
                        .collect(),
                    ..cache.clone()
                };
                let stale = tokens(&m.round(&anchors, &first, ROUND, LEN, &stale), 0);
                for (s, text) in texts.iter().enumerate() {
                    let mut reference = DFlashDrafter::new(&draft, &target, &FlexDevice);
                    reference.inject(taps_of(&target, text));
                    let want = reference.lattice(last[s], ROUND - 1).drafts();
                    let row = &got[s * ROUND..(s + 1) * ROUND];
                    assert_eq!(row[0], last[s]);
                    assert_eq!(row[1..], want, "{shards} shards, pass {pass}, sequence {s}");
                    apart += usize::from(stale[s * ROUND + 1..(s + 1) * ROUND] != want);
                    drafts += 1;
                }
                // What the target says to its own last token and the drafts, against a model without
                // the draft that reads the same text.
                let logits = joined(&m, round.logits);
                for (s, rows) in logits.chunks(ROUND * TINY.vocab).enumerate() {
                    let row = &got[s * ROUND..(s + 1) * ROUND];
                    let mut alone = plain.cache_of(LEN, 1, RING);
                    let want = run(&plain, &mut alone, &texts[s], row, 4);
                    let rows = rows.chunks(TINY.vocab).zip(&want[1..]);
                    for (x, y) in rows.flat_map(|(a, b)| a.iter().zip(b)) {
                        worst = worst.max((x - y).abs());
                    }
                }
                cache.set_state(round.state);
                if pass % 2 == 0 {
                    // The round's drafts all refused: the last token alone is kept.
                    for (text, last) in texts.iter_mut().zip(&mut last) {
                        text.push(*last);
                        *last = (*last * 5 + 11) % 61;
                    }
                } else {
                    // A step over the same rows, of whose four tokens each sequence keeps three.
                    let row = |t: i32| [t, (t + 9) % 61, (t + 23) % 61, (t + 40) % 61];
                    let rows: Vec<i32> = last.iter().flat_map(|&t| row(t)).collect();
                    let rows = ids(&rows).reshape([3, ROUND]);
                    let (_, state) = m.step(&vec![rows; shards], &first, LEN, &cache);
                    cache.set_state(state);
                    for (text, last) in texts.iter_mut().zip(&mut last) {
                        text.extend(&row(*last)[..3]);
                        *last = row(*last)[3];
                    }
                }
            }
            eprintln!("{shards} shards: {worst:e}, {apart} of {drafts} blocks need their context");
            assert!(worst < 1e-4, "{worst}");
            assert!(apart > drafts / 3, "{apart} of {drafts}");
        }
    }
}
