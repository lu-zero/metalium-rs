//! [`ShardedCache`]: every shard's keys and values, and what a pass writes and reads them by.

use burn::tensor::backend::Backend;
use burn::tensor::{Bool, DType, Int, Tensor, TensorData};
use burn_tt::BoundedBias;

use super::super::GlimmerConfig;
use super::draft::DraftIndex;
use super::layer::Heads;
use super::norm::TILE_ROWS;
use super::{ShardedGlimmer, STEP_ROWS};
use crate::generate::{float_input, input, TracedBackend};
use crate::rope::{LongRope, Rope};

/// Rows a ring is whole multiples of: the most keys the card's op takes a block.
const RING_BLOCK: usize = 256;

impl GlimmerConfig {
    /// The rows of a sliding layer's ring for chunks of up to `chunk` rows.
    pub fn ring(&self, chunk: usize) -> usize {
        (self.sliding_window - 1 + chunk.max(1)).next_multiple_of(RING_BLOCK)
    }
}

/// Every shard's keys and values, and what its steps index them with.
#[derive(Clone, Debug)]
pub struct ShardedCache<B: Backend> {
    /// `[shard][k0, v0, k1, v1, ..]`, each `[batch, 1, rows, kv_heads / n head_dim]`, `rows` the
    /// ring's for a sliding layer and `max_len` for a global one; then a draft's layers', a row a
    /// head and the ring's rows ([`draft`]).
    pub(super) state: Vec<Vec<Tensor<B, 4>>>,
    pub(super) index: Vec<Index<B>>,
    pub(super) batch: usize,
    pub(super) max_len: usize,
    pub(super) ring: usize,
    pub(super) window: usize,
    pub(super) kv: DType,
    pub(super) heads: Heads,
}

/// A shard's constants: positions, block starts and rotary tables.
#[derive(Clone, Debug)]
pub(super) struct Index<B: Backend> {
    /// `0..max(max_len, ring)`, and the same as a column.
    pub(super) positions: Tensor<B, 1, Int>,
    pub(super) column: Tensor<B, 2, Int>,
    /// Sequence `b`'s first row in a global layer's rows, and in a ring's; `[batch]`.
    global: Tensor<B, 1, Int>,
    ring: Tensor<B, 1, Int>,
    rope: LongRope<B>,
    /// The rows of zeros that fill a step's heads up to whole tiles ([`Heads::filled`]), by the
    /// step's rows a sequence; none where there is nothing to fill.
    pub(super) fills: Vec<(usize, Tensor<B, 4>)>,
    /// Row `i` all `i`, as F32 (exact to 2^24): a column a sequence, and for a model that drafts a
    /// tile's columns a sequence. A step's bias is made from these ([`ShardedCache::later`]).
    pub(super) counted: Vec<Tensor<B, 2>>,
    pub(super) draft: Option<DraftIndex<B>>,
}

/// What one pass reads its caches by, on one shard.
pub(super) struct Pass<B: Backend> {
    pub(super) global: Access<B>,
    pub(super) sliding: Access<B>,
    pub(super) rope: Rope<B>,
    /// The rotary rows of its own positions, a sequence's together, and their rows in a ring.
    pub(super) own_rope: Rope<B>,
    pub(super) ring_rows: Tensor<B, 1, Int>,
}

/// How a pass writes one kind of layer's cache and reads it back.
pub(super) struct Access<B: Backend> {
    /// The cache's row (sequences end to end) each of the pass's rows is written at, `[rows, 1]`.
    rows: Tensor<B, 2, Int>,
    /// The rows read of each sequence's.
    len: usize,
    pub(super) seen: Seen<B>,
}

/// Which keys each query sees.
pub(super) enum Seen<B: Backend> {
    /// Not those marked: `[1, 1, t, len]`, or `[n, 1, r, len]` for `r` tokens of each sequence.
    Marked(Tensor<B, 4, Bool>),
    /// A step's, for `burn_tt::attention_bounded`: a row a key, and the rows of zeros its heads are
    /// filled with ([`Index::fills`]).
    Stepped {
        bias: BoundedBias<B>,
        fill: Option<Tensor<B, 4>>,
    },
    /// A chunk's, for `burn_tt::attention_bounded`: the cache's, a row a key, and, where the cache's
    /// admits only what was there before the pass, the pass's own keys'.
    Biased {
        cache: Tensor<B, 2>,
        own: Option<Tensor<B, 2>>,
    },
}

impl<B: Backend> Access<B> {
    /// `cache` (`[n, 1, rows, w]`) with the pass's keys or values `[n, t, w]` at their rows.
    pub(super) fn write(&self, cache: Tensor<B, 4>, new: Tensor<B, 3>) -> Tensor<B, 4> {
        let shape = cache.dims();
        let [n, t, w] = new.dims();
        assert_eq!(
            [shape[0], shape[3]],
            [n, w],
            "the cache's sequences and width"
        );
        let cache = cache.reshape([n * shape[2], w]);
        burn_tt::write_rows(cache, &self.rows, new.reshape([n * t, w])).reshape(shape)
    }

    /// The rows read of `cache`, each key/value head's `d` columns apart: `[n, kv, len, d]`.
    pub(super) fn read(&self, cache: Tensor<B, 4>, d: usize) -> Tensor<B, 4> {
        let [n, _, rows, w] = cache.dims();
        let cache = match self.len < rows {
            true => cache.narrow(2, 0, self.len),
            false => cache,
        };
        cache.reshape([n, self.len, w / d, d]).swap_dims(1, 2)
    }
}

impl<B: TracedBackend> ShardedCache<B> {
    /// The tables its passes index it with, on the device now rather than at their first use.
    pub(crate) fn upload_tables(&self) {
        for ix in &self.index {
            for t in [&ix.positions, &ix.global, &ix.ring] {
                input(t);
            }
            input(&ix.column);
            for t in ix.rope.tables().iter().chain(ix.fills.iter().map(|f| &f.1)) {
                float_input(t);
            }
            for t in &ix.counted {
                float_input(t);
            }
            if let Some(draft) = &ix.draft {
                draft.upload();
            }
        }
    }
}

impl<B: Backend> ShardedCache<B> {
    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn max_len(&self) -> usize {
        self.max_len
    }

    pub fn ring(&self) -> usize {
        self.ring
    }

    pub fn state(&self) -> &[Vec<Tensor<B, 4>>] {
        &self.state
    }

    /// Tensors as [`Self::state`]'s, apart from it: a sliding layer's of its shape, a global layer's of
    /// one row, not to be used.
    pub(crate) fn rings_apart(&self) -> Vec<Vec<Tensor<B, 4>>> {
        let apart = |t: &Tensor<B, 4>| {
            let [n, one, rows, w] = t.dims();
            let rows = if rows == self.ring { rows } else { 32 };
            Tensor::zeros([n, one, rows, w], (&t.device(), t.dtype()))
        };
        let shards = self.state.iter();
        shards.map(|s| s.iter().map(apart).collect()).collect()
    }

    pub fn set_state(&mut self, state: Vec<Vec<Tensor<B, 4>>>) {
        assert_eq!(state.len(), self.state.len(), "a state a shard");
        for (new, old) in state.iter().flatten().zip(self.state.iter().flatten()) {
            assert_eq!(new.dims(), old.dims(), "the cache's shape");
        }
        self.state = state;
    }

    /// The pass on shard `s` of positions `own` (`[rows]`): a chunk of one sequence, or, with `step`,
    /// as many of each sequence, end to end; consecutive in each. Global layers attend to the first
    /// `len` positions.
    pub(super) fn pass(
        &self,
        s: usize,
        own: Tensor<B, 1, Int>,
        len: usize,
        bounded: bool,
        step: bool,
    ) -> Pass<B> {
        let [m] = own.dims();
        let n = self.batch;
        assert!(
            m % n == 0 && (n == 1 || step),
            "a chunk of one sequence or as many tokens of each"
        );
        // The rows of a sequence.
        let r = m / n;
        assert!(len <= self.max_len, "{len} of {} positions", self.max_len);
        let ix = &self.index[s];
        let ring = self.ring;
        let at = |rows: Tensor<B, 1, Int>, first: &Tensor<B, 1, Int>| {
            let rows = match (n, r) {
                (1, _) => rows,
                (_, 1) => rows + first.clone(),
                _ => rows + first.clone().reshape([n, 1]).expand([n, r]).reshape([m]),
            };
            rows.reshape([m, 1])
        };
        let global_rows = at(own.clone(), &ix.global);
        let ring_rows = own.clone().remainder_scalar(ring as i64);
        let sliding_rows = at(ring_rows.clone(), &ix.ring);
        let step = bounded && step;
        let rope = match (n, r) {
            (1, _) if !step => ix.rope.at(own.clone()),
            (_, 1) => ix.rope.each(own.clone()),
            _ => ix.rope.at(own.clone()).of_sequences(n),
        };
        let own_rope = rope.clone();
        let rope = match step {
            true => rope.repeated(self.heads.filled(r) / r),
            false => rope,
        };
        let (global, sliding) = if step {
            self.step_biases(ix, own, len)
        } else if bounded {
            assert_eq!(n, 1, "a chunk of one sequence");
            self.biases(ix, own, len)
        } else {
            let [global, sliding] = self.marks(ix, own, len);
            (Seen::Marked(global), Seen::Marked(sliding))
        };
        Pass {
            global: Access {
                rows: global_rows,
                len,
                seen: global,
            },
            sliding: Access {
                rows: sliding_rows,
                len: ring,
                seen: sliding,
            },
            rope,
            own_rope,
            ring_rows,
        }
    }
}

impl<B: Backend> ShardedGlimmer<B> {
    /// An empty cache of `max_len` positions for each of `batch` sequences, written by steps and by
    /// chunks of up to `chunk` rows.
    pub fn cache(&self, max_len: usize, batch: usize, chunk: usize) -> ShardedCache<B> {
        let config = GlimmerConfig {
            sliding_window: self.window(),
            ..self.config
        };
        self.cache_of(max_len, batch, config.ring(chunk))
    }

    pub(super) fn cache_of(&self, max_len: usize, batch: usize, ring: usize) -> ShardedCache<B> {
        let cfg = &self.config;
        assert!(batch >= 1 && (1..=LongRope::<B>::MAX_LEN).contains(&max_len));
        let heads = self.heads();
        let width = heads.kv * cfg.head_dim;
        let state = self
            .shards
            .iter()
            .map(|s| {
                (0..2 * self.depth())
                    .map(|i| {
                        let rows = if cfg.is_global(i / 2) { max_len } else { ring };
                        [batch, 1, rows, width]
                    })
                    .chain(self.draft.iter().flat_map(|d| {
                        std::iter::repeat_n(d.ring(batch, ring), 2 * d.config.layers)
                    }))
                    .map(|dims| Tensor::zeros(dims, (&s.device, self.kv)))
                    .collect()
            })
            .collect();
        let index = self
            .shards
            .iter()
            .map(|s| {
                let starts = |rows: usize| {
                    Tensor::arange(0..batch as i64, &s.device).mul_scalar(rows as i64)
                };
                let longest = max_len.max(ring) as i64;
                let positions: Tensor<B, 1, Int> = Tensor::arange(0..longest, &s.device);
                let column: Vec<i32> = (0..longest as i32).collect();
                Index {
                    column: Tensor::from_data(
                        TensorData::new(column, [longest as usize, 1]),
                        &s.device,
                    ),
                    positions,
                    global: starts(max_len),
                    ring: starts(ring),
                    rope: LongRope::new(cfg.head_dim, cfg.rope_theta, &s.device),
                    fills: STEP_ROWS
                        .into_iter()
                        .filter_map(|r| {
                            let fill = heads.filled(r) - (heads.q / heads.kv + 1) * r;
                            let dims = [batch, heads.kv, fill, heads.d];
                            let zeros = |_| Tensor::zeros(dims, (&s.device, DType::F32));
                            Some((r, (fill > 0).then_some(()).map(zeros)?))
                        })
                        .collect(),
                    counted: [batch, batch * TILE_ROWS]
                        .into_iter()
                        .take(1 + self.draft.is_some() as usize)
                        .map(|columns| {
                            let rows = 0..longest as usize;
                            let rows = rows.flat_map(|i| std::iter::repeat_n(i as f32, columns));
                            let dims = [longest as usize, columns];
                            let data = TensorData::new(rows.collect::<Vec<_>>(), dims);
                            Tensor::from_data(data, (&s.device, DType::F32))
                        })
                        .collect(),
                    draft: self
                        .draft
                        .as_ref()
                        .map(|d| DraftIndex::new(d, batch, ring, &s.device)),
                }
            })
            .collect();
        ShardedCache {
            state,
            index,
            batch,
            max_len,
            ring,
            window: cfg.sliding_window,
            kv: self.kv,
            heads,
        }
    }
}
