//! Muse Glimmer in shards that run in lockstep, with steps of one shape at every position: the form
//! a card runs ([`ShardedGlimmer`]).
//!
//! **Shards.** Shard `c` of `n` holds, of every layer, key/value heads `c kv/n ..` with the query
//! heads that read them, and `1/n` of the MLP's inner width; of the ends, `1/n` of the token table's
//! columns and of the head's vocabulary. The norms are whole on each. Every shard runs the same
//! operations on the same stream; the attention's and the MLP's last products give each shard a part
//! of the sum over the split width, and the parts cross ([`Link`]) and are summed in shard order on
//! every shard, so the streams stay equal bit for bit. One shard is the whole model and exchanges
//! nothing.
//!
//! **Caches.** Keys and values are position-major: a row a position, every head's side by side. A global layer keeps every
//! position. A sliding layer keeps a ring of [`GlimmerConfig::ring`] rows: position `p` is written
//! at row `p mod R`, so with `last` the latest position written, row `r` holds position
//! `last - ((last - r) mod R)`, and a query at `q` sees it when that is in `q - window < p <= q` and
//! not negative. With `R >= window - 1 + c` a chunk of `c` rows never overwrites a position one of
//! its rows still sees, a padded chunk's rows past its prompt included.
//!
//! **Sequences.** A chunk is `c` positions of one sequence. A step is `r` consecutive tokens of each of
//! `n` sequences, each from its own position on: one, or a drafted token's and those before it, which
//! a step checks. What it writes past the tokens a sequence keeps is overwritten or masked before
//! anything reads it: a row holds a position later than every query, or one a ring has not reached.

mod draft;

use std::ops::Range;
use std::sync::Arc;

use burn::tensor::activation::{sigmoid, silu};
use burn::tensor::backend::Backend;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{Bool, DType, IndexingUpdateOp, Int, Tensor, TensorData};
use burn_tt::storage::RowSource;
use burn_tt::{BoundedBias, BoundedKeys, BOUNDED_MASKED};

pub use draft::Round;
use draft::{DraftIndex, ShardedDraft};

use super::GlimmerConfig;
use crate::generate::{float_input, input, TracedBackend};
use crate::qwen35::rms;
use crate::rope::{LongRope, Rope};

/// The fewest rows a head whose attention runs as the card's op for many positions
/// (`burn_tt::attention_bounded`, the performance contract); fewer compose. Its bound holds by the
/// model's shape: unit-normed queries and keys of `d` give `|q k| <= qk_scale sqrt(d)`, 43.8.
const BOUNDED_ROWS: usize = 128;

/// The tokens of a sequence a step may take: those a tile's rows are whole multiples of.
pub const STEP_ROWS: [usize; 5] = [1, 4, 8, 16, 32];

/// Rows a ring is whole multiples of: the most keys the card's op takes a block.
const RING_BLOCK: usize = 256;

/// How the shards' tensors reach each other.
pub trait Link<B: Backend>: Send + Sync {
    /// Shard `c`'s `parts[c]` on every shard: `out[c][i]` is shard `i`'s part on shard `c`'s
    /// device, bit for bit.
    fn all(&self, parts: Vec<Tensor<B, 3>>) -> Vec<Vec<Tensor<B, 3>>>;
}

/// Shards that share one device: a host test's, or a model of one shard.
#[derive(Clone, Copy, Debug)]
pub struct SameDevice;

impl<B: Backend> Link<B> for SameDevice {
    fn all(&self, parts: Vec<Tensor<B, 3>>) -> Vec<Vec<Tensor<B, 3>>> {
        parts.iter().map(|_| parts.clone()).collect()
    }
}

/// One shard run alone as shard 0 of `n`: every other shard's part is taken to be its own, so the
/// arithmetic, its shapes and its cost on a card are a shard's and **the result is not the
/// model's**. For timing half a model on one card.
#[derive(Clone, Copy, Debug)]
pub struct Echo(pub usize);

impl<B: Backend> Link<B> for Echo {
    fn all(&self, parts: Vec<Tensor<B, 3>>) -> Vec<Vec<Tensor<B, 3>>> {
        parts.into_iter().map(|p| vec![p; self.0]).collect()
    }
}

/// Where a shard's weights come from: a checkpoint, or a model in memory. A matrix is named as in
/// the checkpoint without its prefix (`layers.3.self_attn.q_proj`) and read as Burn lays it out,
/// `[inputs, outputs]`.
pub trait Weights {
    /// Rows `inputs` of the matrices `parts` (each with the outputs wanted of it) side by side:
    /// `[inputs, sum of the outputs]`.
    fn joined(&self, parts: &[(&str, Range<usize>)], inputs: Range<usize>) -> Arc<dyn RowSource>;
    fn vector(&self, name: &str) -> Vec<f32>;
    /// The files they are read from ([`burn_tt::snapshot::files`]), if they are.
    fn files(&self) -> String {
        String::new()
    }
}

/// Puts the matrix a source gives on a device, in the format it is held in.
pub type Stored<B, D> = dyn Fn(Arc<dyn RowSource>, &D) -> Tensor<B, 2>;

/// How a shard holds its values.
pub struct Storage<'a, B: Backend> {
    /// A projection's matrix on a device.
    pub matrix: &'a Stored<B, B::Device>,
    /// The token table on one.
    pub table: &'a Stored<B, B::Device>,
    /// The dtype the products read their activations in; the stream is F32 either way.
    pub operand: DType,
    /// The keys' and values' dtype.
    pub kv: DType,
}

impl GlimmerConfig {
    /// The rows of a sliding layer's ring for chunks of up to `chunk` rows.
    pub fn ring(&self, chunk: usize) -> usize {
        (self.sliding_window - 1 + chunk.max(1)).next_multiple_of(RING_BLOCK)
    }
}

/// An RMSNorm by a scale held as it multiplies: `1 + weight` of a centred norm, a constant of a
/// unit norm.
#[derive(Clone, Debug)]
struct ScaledNorm<B: Backend> {
    scale: Tensor<B, 1>,
    /// The scale as a tile row, [`TILE_ROWS`] equal rows, where the card's op for a stream's sum and
    /// norm reads it (`burn_tt::sum_norm_add`); `scale` is then its first row, not held apart.
    rows: Option<Tensor<B, 2>>,
    eps: f64,
}

/// The rows of a tile.
const TILE_ROWS: usize = 32;

impl<B: Backend> ScaledNorm<B> {
    fn new(scale: Vec<f32>, eps: f64, device: &B::Device) -> Self {
        let n = scale.len();
        Self {
            scale: Tensor::from_data(TensorData::new(scale, [n]), (device, DType::F32)),
            rows: None,
            eps,
        }
    }

    /// The norm of a stream the shards sum: its scale a tile row where the card's op reads it.
    fn of_stream(scale: Vec<f32>, eps: f64, device: &B::Device) -> Self {
        let n = scale.len();
        if !burn_tt::sum_norm_add_on::<B>(device, n) {
            return Self::new(scale, eps, device);
        }
        let rows = TensorData::new(scale.repeat(TILE_ROWS), [TILE_ROWS, n]);
        let rows = Tensor::<B, 2>::from_data(rows, (device, DType::F32));
        Self {
            scale: rows.clone().narrow(0, 0, 1).reshape([n]),
            rows: Some(rows),
            eps,
        }
    }

    fn as_rows(&self) -> Option<burn_tt::NormScale<'_, B>> {
        self.rows.as_ref().map(|scale| burn_tt::NormScale {
            scale,
            eps: self.eps,
        })
    }

    /// `x` and the norm of the sum of `parts`, and with `next` the norm of that, rounded once to its
    /// dtype: the card's one op, which is not bit for bit the composition. `None` where it has none.
    fn settle(
        &self,
        parts: &[Tensor<B, 3>],
        x: &Tensor<B, 3>,
        next: Option<(&Self, DType)>,
    ) -> Option<(Tensor<B, 3>, Option<Tensor<B, 3>>)> {
        let [a, b] = parts else { return None };
        let next = match next {
            Some((norm, dtype)) => Some((norm.as_rows()?, dtype)),
            None => None,
        };
        burn_tt::sum_norm_add([a, b], self.as_rows()?, x, next)
    }

    /// The norm of F32 `x`, rounded once to `dtype`.
    fn forward<const D: usize>(&self, x: Tensor<B, D>, dtype: DType) -> Tensor<B, D> {
        let one = if dtype == DType::F32 {
            burn_tt::rms_norm(&x, &self.scale, self.eps)
        } else {
            burn_tt::rms_norm_as(&x, &self.scale, self.eps, dtype)
        };
        one.unwrap_or_else(|| {
            cast(
                rms(x, self.eps) * self.scale.clone().unsqueeze::<D>(),
                dtype,
            )
        })
    }

    /// The norm of each `group` columns of F32 `x` on their own, the scale one a column: on the card
    /// read from the wider product `x` is columns of.
    fn grouped(&self, x: Tensor<B, 3>, group: usize) -> Tensor<B, 3> {
        burn_tt::rms_norm_grouped(&x, &self.scale, group, self.eps).unwrap_or_else(|| {
            let [n, t, cols] = x.dims();
            let normed = rms(x.reshape([n, t, cols / group, group]), self.eps);
            normed.reshape([n, t, cols]) * self.scale.clone().unsqueeze::<3>()
        })
    }
}

fn cast<B: Backend, const D: usize>(x: Tensor<B, D>, dtype: DType) -> Tensor<B, D> {
    if x.dtype() == dtype {
        x
    } else {
        x.cast(dtype)
    }
}

/// `x @ w` in F32.
fn product<B: Backend>(x: Tensor<B, 3>, w: &Tensor<B, 2>) -> Tensor<B, 3> {
    product_as(x, w, DType::F32)
}

/// `x @ w`, rounded once to `dtype`.
fn product_as<B: Backend>(x: Tensor<B, 3>, w: &Tensor<B, 2>, dtype: DType) -> Tensor<B, 3> {
    burn_tt::matmul_as(&x, w, dtype)
        .unwrap_or_else(|| cast(cast(x, w.dtype()).matmul(w.clone().unsqueeze()), dtype))
}

/// `y`'s column blocks of `widths`, left to right.
fn split<B: Backend, const N: usize>(y: Tensor<B, 3>, widths: [usize; N]) -> [Tensor<B, 3>; N] {
    let mut at = 0;
    widths.map(|w| {
        at += w;
        y.clone().narrow(2, at - w, w)
    })
}

#[derive(Clone, Debug)]
struct ShardLayer<B: Backend> {
    input_norm: ScaledNorm<B>,
    /// `q | k | v | gate`, one product of the normed stream: queries and keys are normed a head at a
    /// time where it leaves them.
    qkvg: Tensor<B, 2>,
    o: Tensor<B, 2>,
    attention_norm: ScaledNorm<B>,
    mlp_norm: ScaledNorm<B>,
    gate_up: Tensor<B, 2>,
    down: Tensor<B, 2>,
    output_norm: ScaledNorm<B>,
}

/// One shard: its part of every layer and of the ends, on its device.
#[derive(Clone, Debug)]
struct Shard<B: Backend> {
    /// `[vocab, hidden / n]`.
    table: Tensor<B, 2>,
    embed_norm: ScaledNorm<B>,
    layers: Vec<ShardLayer<B>>,
    /// The scale a column of `q | k`, each head normed on its own: queries to
    /// `qk_scale / sqrt(head_dim)`, so that attention scales by 1, keys to 1.
    qk_norm: ScaledNorm<B>,
    /// The same norm of a head laid along a row, unscaled, and the scale its scores then take.
    head_norm: ScaledNorm<B>,
    q_scale: f32,
    norm: ScaledNorm<B>,
    /// `[hidden, vocab / n]`.
    head: Tensor<B, 2>,
    device: B::Device,
}

/// The model's first `depth` layers in shards. See the module's documentation.
pub struct ShardedGlimmer<B: Backend> {
    config: GlimmerConfig,
    shards: Vec<Shard<B>>,
    /// The shards the model is dealt over: `shards.len()`, or more for [`Self::lone`].
    of: usize,
    link: Arc<dyn Link<B>>,
    operand: DType,
    kv: DType,
    /// Whether passes attend by `burn_tt::attention_bounded`: `None`, where a card has it.
    bounded: Option<bool>,
    /// Its draft for speculative decoding ([`Self::with_draft`]).
    draft: Option<ShardedDraft<B>>,
    /// [`Weights::files`], its draft's too: empty, and no trace snapshot is kept, where either has none.
    files: String,
}

/// Every shard's keys and values, and what its steps index them with.
#[derive(Clone, Debug)]
pub struct ShardedCache<B: Backend> {
    /// `[shard][k0, v0, k1, v1, ..]`, each `[batch, 1, rows, kv_heads / n head_dim]`, `rows` the
    /// ring's for a sliding layer and `max_len` for a global one; then a draft's layers', a row a
    /// head and the ring's rows ([`draft`]).
    state: Vec<Vec<Tensor<B, 4>>>,
    index: Vec<Index<B>>,
    batch: usize,
    max_len: usize,
    ring: usize,
    window: usize,
    kv: DType,
    heads: Heads,
}

/// A shard's constants: positions, block starts and rotary tables.
#[derive(Clone, Debug)]
struct Index<B: Backend> {
    /// `0..max(max_len, ring)`, and the same as a column.
    positions: Tensor<B, 1, Int>,
    column: Tensor<B, 2, Int>,
    /// Sequence `b`'s first row in a global layer's rows, and in a ring's; `[batch]`.
    global: Tensor<B, 1, Int>,
    ring: Tensor<B, 1, Int>,
    rope: LongRope<B>,
    /// The rows of zeros that fill a step's heads up to whole tiles ([`Heads::filled`]), by the
    /// step's rows a sequence; none where there is nothing to fill.
    fills: Vec<(usize, Tensor<B, 4>)>,
    /// Row `i` all `i`, as F32 (exact to 2^24): a column a sequence, and for a model that drafts a
    /// tile's columns a sequence. A step's bias is made from these ([`ShardedCache::later`]).
    counted: Vec<Tensor<B, 2>>,
    draft: Option<DraftIndex<B>>,
}

/// What one pass reads its caches by, on one shard.
struct Pass<B: Backend> {
    global: Access<B>,
    sliding: Access<B>,
    rope: Rope<B>,
    /// The rotary rows of its own positions, a sequence's together, and their rows in a ring.
    own_rope: Rope<B>,
    ring_rows: Tensor<B, 1, Int>,
}

/// How a pass writes one kind of layer's cache and reads it back.
struct Access<B: Backend> {
    /// The cache's row (sequences end to end) each of the pass's rows is written at, `[rows, 1]`.
    rows: Tensor<B, 2, Int>,
    /// The rows read of each sequence's.
    len: usize,
    seen: Seen<B>,
}

/// Which keys each query sees.
enum Seen<B: Backend> {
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
    fn write(&self, cache: Tensor<B, 4>, new: Tensor<B, 3>) -> Tensor<B, 4> {
        let shape = cache.dims();
        let [n, t, w] = new.dims();
        assert_eq!(
            [shape[0], shape[3]],
            [n, w],
            "the cache's sequences and width"
        );
        cache
            .reshape([n * shape[2], w])
            .scatter_nd(
                self.rows.clone(),
                new.reshape([n * t, w]),
                IndexingUpdateOp::Assign,
            )
            .reshape(shape)
    }

    /// The rows read of `cache`, each key/value head's `d` columns apart: `[n, kv, len, d]`.
    fn read(&self, cache: Tensor<B, 4>, d: usize) -> Tensor<B, 4> {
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
    fn pass(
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

    /// The keys queries at `own` do not see, of a global layer's first `len` and of a ring's:
    /// each query's own mask row, `[n, 1, r, l]` for `r` rows of each sequence.
    fn marks(&self, ix: &Index<B>, own: Tensor<B, 1, Int>, len: usize) -> [Tensor<B, 4, Bool>; 2] {
        let [m] = own.dims();
        let (n, ring) = (self.batch, self.ring);
        let r = m / n;
        let shape = |l: usize| [n, 1, r, l];
        let against = |l: usize| own.clone().reshape([m, 1]).expand([m, l]);
        let global = ix
            .positions
            .clone()
            .narrow(0, 0, len)
            .reshape([1, len])
            .expand([m, len])
            .greater(against(len))
            .reshape(shape(len));
        // The position each ring row holds once this pass has written, from each sequence's last row:
        // `[1, R]` for a chunk's rows alike, else a row a query.
        let (lasts, last) = match (n, r) {
            (1, _) => (1, own.clone().narrow(0, m - 1, 1)),
            (_, 1) => (n, own.clone()),
            _ => {
                let last = own.clone().reshape([n, r]).narrow(1, r - 1, 1);
                (m, last.expand([n, r]).reshape([m]))
            }
        };
        let last = last.reshape([lasts, 1]).expand([lasts, ring]);
        let rows = ix
            .positions
            .clone()
            .narrow(0, 0, ring)
            .reshape([1, ring])
            .expand([lasts, ring]);
        let held = self.held(last, rows).expand([m, ring]);
        let own = against(ring);
        let passed = held
            .clone()
            .lower_equal(own.clone().sub_scalar(self.window as i64));
        [
            global,
            held.greater(own).bool_or(passed).reshape(shape(ring)),
        ]
    }

    /// The position each of a ring's `rows` holds once a pass ending at `last` has written; past
    /// every query where the sequence had not begun.
    fn held(&self, last: Tensor<B, 2, Int>, rows: Tensor<B, 2, Int>) -> Tensor<B, 2, Int> {
        let held = last.clone() - (last - rows).remainder_scalar(self.ring as i64);
        let unwritten = held.clone().lower_elem(0);
        held.mask_fill(unwritten, i32::MAX as i64)
    }

    /// `(last - row) mod ring` for the ring's rows `rows` (`[ring, m]`) and positions `last`
    /// (`[1, m]`): how long before each the row was written. A remainder of the positions alone, then
    /// a turn of the ring where the row comes after: a remainder of every element is a slow op.
    fn ages(&self, last: Tensor<B, 2, Int>, rows: Tensor<B, 2, Int>) -> Tensor<B, 2, Int> {
        let ring = self.ring as i64;
        let apart = last.remainder_scalar(ring).expand(rows.dims()) - rows;
        let after = apart.clone().lower_elem(0);
        apart.clone().mask_where(after, apart.add_scalar(ring))
    }

    /// [`BOUNDED_MASKED`] where `hidden`, zero elsewhere.
    fn bias(&self, hidden: Tensor<B, 2, Bool>) -> Tensor<B, 2> {
        let dims = hidden.dims();
        let zeros = Tensor::<B, 2>::zeros(dims, (&hidden.device(), DType::F32));
        cast(zeros.mask_fill(hidden, BOUNDED_MASKED), self.kv)
    }

    /// The bias of a global layer's first `len` keys for queries at `own` (`[1, m]`), a column a
    /// query: [`BOUNDED_MASKED`] for a key after it, else zero. One pass over a table that has it
    /// all but the queries: positions are whole numbers, so 0 and 1 are the clamp's two answers.
    /// A key seen adds `-0`, which changes no score.
    fn later(&self, ix: &Index<B>, own: Tensor<B, 2, Int>, len: usize) -> Tensor<B, 2> {
        let m = own.dims()[1];
        let rows = match ix.counted.iter().find(|t| t.dims()[1] == m) {
            Some(rows) => rows.clone().narrow(0, 0, len),
            None => {
                let rows = ix.column.clone().narrow(0, 0, len).expand([len, m]);
                rows.float().cast(DType::F32)
            }
        };
        // The table on the left: a row broadcast is read where it lies only on the right.
        let after = rows - own.float().cast(DType::F32);
        cast(after.clamp(0.0, 1.0) * BOUNDED_MASKED, self.kv)
    }

    /// [`Self::marks`] of a step's rows as biases, a row a key: a column a sequence where each has one
    /// row, else a column a row of a tile of its queries, which [`ShardLayer::attention_part`] lays
    /// `r` to a head.
    fn step_biases(&self, ix: &Index<B>, own: Tensor<B, 1, Int>, len: usize) -> (Seen<B>, Seen<B>) {
        let n = self.batch;
        let r = own.dims()[0] / n;
        let (m, own) = match r {
            1 => (n, own.reshape([1, n])),
            _ => {
                let tiles = own.reshape([n, r]).repeat_dim(1, TILE_ROWS / r);
                (n * TILE_ROWS, tiles.reshape([1, n * TILE_ROWS]))
            }
        };
        let later = self.later(ix, own.clone(), len);
        let rows = |l: usize| ix.column.clone().narrow(0, 0, l).expand([l, m]);
        // How long before a query a ring row was written: seen within the window, and not before the
        // sequence began. What the step's later rows wrote is a ring less a few rows old, which no
        // window reaches ([`ShardedGlimmer::step`]'s check).
        let ring = self.ring;
        let age = self.ages(own.clone(), rows(ring));
        let oldest = own.clamp_max(self.window as i64 - 1).expand([ring, m]);
        let fill = ix.fills.iter().find(|f| f.0 == r).map(|f| f.1.clone());
        let seen = |bias| Seen::Stepped {
            bias: match r {
                1 => BoundedBias::Sequence(bias),
                _ => BoundedBias::Tile(bias),
            },
            fill: fill.clone(),
        };
        (seen(later), seen(self.bias(age.greater(oldest))))
    }

    /// [`Self::marks`] of a chunk as biases, a row a key. A global layer's cache admits what came
    /// before the chunk, one column for every query, and the chunk's own keys a column a query.
    fn biases(&self, ix: &Index<B>, own: Tensor<B, 1, Int>, len: usize) -> (Seen<B>, Seen<B>) {
        let [t] = own.dims();
        let ring = self.ring;
        let bias = |hidden| self.bias(hidden);
        let column = |l: usize| ix.column.clone().narrow(0, 0, l);
        let start = own.clone().narrow(0, 0, 1).reshape([1, 1]).expand([len, 1]);
        let cache = bias(column(len).greater_equal(start));
        let row = |l: usize, x: Tensor<B, 1, Int>| x.reshape([1, t]).expand([l, t]);
        let ordinal = ix.positions.clone().narrow(0, 0, t);
        let later = column(t).expand([t, t]).greater(row(t, ordinal));
        let last = own.clone().narrow(0, t - 1, 1);
        let last = last.reshape([1, 1]).expand([ring, 1]);
        let held = self.held(last, column(ring)).expand([ring, t]);
        let own_row = row(ring, own);
        let passed = held
            .clone()
            .lower_equal(own_row.clone().sub_scalar(self.window as i64));
        let global = Seen::Biased {
            cache,
            own: Some(bias(later)),
        };
        let sliding = Seen::Biased {
            cache: bias(held.greater(own_row).bool_or(passed)),
            own: None,
        };
        (global, sliding)
    }
}

/// The whole of `source` on `device`, in F32.
pub(super) fn f32s<B: Backend>(source: &dyn RowSource, device: &B::Device) -> Tensor<B, 2> {
    let data = TensorData::new(crate::fp8::whole(source), source.shape());
    Tensor::from_data(data, (device, DType::F32))
}

/// `i`th of `n` equal parts of `0..total`.
fn share(total: usize, i: usize, n: usize) -> Range<usize> {
    assert_eq!(total % n, 0, "{total} in {n} equal parts");
    total / n * i..total / n * (i + 1)
}

impl<B: Backend> Shard<B> {
    fn new(
        cfg: &GlimmerConfig,
        depth: usize,
        [i, n]: [usize; 2],
        weights: &dyn Weights,
        storage: &Storage<'_, B>,
        device: &B::Device,
    ) -> Self {
        let h = cfg.hidden;
        let d = cfg.head_dim;
        let matrix = |parts: &[(&str, Range<usize>)], inputs: Range<usize>| {
            (storage.matrix)(weights.joined(parts, inputs), device)
        };
        let centred = |name: String, eps: f64| {
            let scale = weights.vector(&name).into_iter().map(|w| 1.0 + w).collect();
            match n {
                2 => ScaledNorm::of_stream(scale, eps, device),
                _ => ScaledNorm::new(scale, eps, device),
            }
        };
        let (q, kv) = (share(cfg.heads * d, i, n), share(cfg.kv_heads * d, i, n));
        let ff = share(cfg.ff, i, n);
        let layers = (0..depth)
            .map(|l| {
                let at = |name: &str| format!("layers.{l}.{name}");
                ShardLayer {
                    input_norm: centred(at("input_layernorm"), cfg.eps),
                    qkvg: matrix(
                        &[
                            (&at("self_attn.q_proj"), q.clone()),
                            (&at("self_attn.k_proj"), kv.clone()),
                            (&at("self_attn.v_proj"), kv.clone()),
                            (&at("self_attn.gate_proj"), q.clone()),
                        ],
                        0..h,
                    ),
                    o: matrix(&[(&at("self_attn.o_proj"), 0..h)], q.clone()),
                    attention_norm: centred(at("post_attention_layernorm"), cfg.post_norm_eps),
                    mlp_norm: centred(at("pre_feedforward_layernorm"), cfg.eps),
                    gate_up: matrix(
                        &[
                            (&at("mlp.gate_proj"), ff.clone()),
                            (&at("mlp.up_proj"), ff.clone()),
                        ],
                        0..h,
                    ),
                    down: matrix(&[(&at("mlp.down_proj"), 0..h)], ff.clone()),
                    output_norm: centred(at("post_feedforward_layernorm"), cfg.post_norm_eps),
                }
            })
            .collect();
        let table = weights.joined(&[("embed_tokens", share(h, i, n))], 0..cfg.vocab);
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
            head: matrix(&[("lm_head", share(cfg.vocab, i, n))], 0..h),
            device: device.clone(),
        }
    }
}

/// A shard's heads as attention folds them.
#[derive(Clone, Copy, Debug)]
struct Heads {
    /// Query heads and key/value heads on the shard.
    q: usize,
    kv: usize,
    d: usize,
}

impl Heads {
    /// The rows a step of `r` tokens a sequence lays each key/value head's queries and its keys along,
    /// `r` a head: whole tiles.
    fn filled(self, r: usize) -> usize {
        ((self.q / self.kv + 1) * r).next_multiple_of(TILE_ROWS)
    }
}

impl<B: Backend> ShardLayer<B> {
    /// The shard's part of the attention's output for the normed stream `h`, and the layer's new keys
    /// and values.
    #[allow(clippy::too_many_arguments)]
    fn attention_part(
        &self,
        shard: &Shard<B>,
        heads: Heads,
        rope: Option<&Rope<B>>,
        access: &Access<B>,
        [cache_k, cache_v]: [Tensor<B, 4>; 2],
        h: Tensor<B, 3>,
        operand: DType,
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
            let context = cast(context * sigmoid(gate), operand);
            return (product_as(context, &self.o, operand), new);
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
        let context = cast(rows(context, qh) * sigmoid(gate), operand);
        (product_as(context, &self.o, operand), new)
    }

    /// The shard's part of the MLP's output for the normed stream `h`.
    fn mlp_part(&self, h: Tensor<B, 3>, operand: DType) -> Tensor<B, 3> {
        swiglu(h, &self.gate_up, &self.down, operand)
    }
}

/// `(silu(h gate) * h up) down`, the products' operand and the last one's result `operand`.
fn swiglu<B: Backend>(
    h: Tensor<B, 3>,
    gate_up: &Tensor<B, 2>,
    down: &Tensor<B, 2>,
    operand: DType,
) -> Tensor<B, 3> {
    let gate_up = product(h, gate_up);
    let ff = gate_up.dims()[2] / 2;
    let [gate, up] = split(gate_up, [ff, ff]);
    let hidden = (operand != DType::F32)
        .then(|| burn_tt::silu_mul_as(&gate, &up, operand))
        .flatten()
        .unwrap_or_else(|| cast(silu(gate) * up, operand));
    product_as(hidden, down, operand)
}

/// Attention over bounded scores: the card's op, or its composition.
fn bounded<B: Backend>(q: Tensor<B, 4>, keys: &[BoundedKeys<B>], scale: f32) -> Tensor<B, 4> {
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
struct Stream<B: Backend> {
    /// `[n, t, hidden]`, F32.
    x: Tensor<B, 3>,
    /// `x` as the next product's norm leaves it, where it was made with `x`.
    normed: Option<Tensor<B, 3>>,
}

impl<B: Backend> Stream<B> {
    /// The stream normed for its next product, by `norm` unless it was made so.
    fn normed(&mut self, norm: &ScaledNorm<B>, operand: DType) -> Tensor<B, 3> {
        let made = self.normed.take();
        made.unwrap_or_else(|| norm.forward(self.x.clone(), operand))
    }
}

impl<B: Backend> ShardedGlimmer<B> {
    /// The first `depth` layers of the model `weights` holds, shard `c` of `devices.len()` on
    /// `devices[c]`.
    pub fn new(
        config: &GlimmerConfig,
        depth: usize,
        weights: &dyn Weights,
        storage: &Storage<'_, B>,
        devices: &[B::Device],
        link: Arc<dyn Link<B>>,
    ) -> Self {
        let of = devices.len();
        Self::dealt(config, depth, weights, storage, devices, of, link)
    }

    /// Shard 0 of `of` alone on `device` ([`Echo`]): what a card of a pair computes, without the
    /// other card. **Its results are not the model's.**
    pub fn lone(
        config: &GlimmerConfig,
        depth: usize,
        weights: &dyn Weights,
        storage: &Storage<'_, B>,
        device: &B::Device,
        of: usize,
    ) -> Self {
        let devices = std::slice::from_ref(device);
        Self::dealt(
            config,
            depth,
            weights,
            storage,
            devices,
            of,
            Arc::new(Echo(of)),
        )
    }

    fn dealt(
        config: &GlimmerConfig,
        depth: usize,
        weights: &dyn Weights,
        storage: &Storage<'_, B>,
        devices: &[B::Device],
        of: usize,
        link: Arc<dyn Link<B>>,
    ) -> Self {
        config.check();
        assert!(
            depth <= config.layers,
            "{depth} of {} layers",
            config.layers
        );
        assert!(
            of >= 1 && config.kv_heads % of == 0,
            "{} key/value heads over {of} shards",
            config.kv_heads
        );
        if let Some(theta) = config.global_rope_theta {
            assert_eq!(theta, config.rope_theta, "one rotary base");
        }
        let shards = devices
            .iter()
            .enumerate()
            .map(|(i, device)| Shard::new(config, depth, [i, of], weights, storage, device))
            .collect();
        Self {
            config: *config,
            shards,
            of,
            link,
            operand: storage.operand,
            kv: storage.kv,
            bounded: None,
            draft: None,
            files: weights.files(),
        }
    }

    pub fn config(&self) -> &GlimmerConfig {
        &self.config
    }

    /// What its traces' snapshots are of (`FixedShapeDecoder::snapshot_identity`).
    pub fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        (!self.files.is_empty()).then(|| burn_tt::snapshot::Identity {
            model: format!(
                "Glimmer {:?} {} {} {} {:?} {:?} {:?} {:?}",
                self.config,
                self.depth(),
                self.shards.len(),
                self.of,
                self.operand,
                self.kv,
                self.bounded,
                self.draft_config()
            ),
            files: self.files.clone(),
        })
    }

    pub fn depth(&self) -> usize {
        self.shards[0].layers.len()
    }

    /// The shards the model is dealt over.
    pub fn shards(&self) -> usize {
        self.of
    }

    /// Each shard's device.
    pub fn devices(&self) -> Vec<B::Device> {
        self.shards.iter().map(|s| s.device.clone()).collect()
    }

    /// The most positions before a row that a ring keeps for it: the sliding layers' window, or the
    /// draft's.
    fn window(&self) -> usize {
        let draft = self.draft.as_ref().map_or(0, |d| d.config.window);
        self.config.sliding_window.max(draft)
    }

    fn heads(&self) -> Heads {
        Heads {
            q: self.config.heads / self.of,
            kv: self.config.kv_heads / self.of,
            d: self.config.head_dim,
        }
    }

    /// An empty cache of `max_len` positions for each of `batch` sequences, written by steps and by
    /// chunks of up to `chunk` rows.
    pub fn cache(&self, max_len: usize, batch: usize, chunk: usize) -> ShardedCache<B> {
        let config = GlimmerConfig {
            sliding_window: self.window(),
            ..self.config
        };
        self.cache_of(max_len, batch, config.ring(chunk))
    }

    fn cache_of(&self, max_len: usize, batch: usize, ring: usize) -> ShardedCache<B> {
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

    /// Whether shard `s` attends by `burn_tt::attention_bounded`, which takes a pass's rows if
    /// `whole`.
    fn bounded(&self, s: usize, whole: bool) -> bool {
        self.bounded
            .unwrap_or_else(|| whole && burn_tt::attention_bounded_on::<B>(&self.shards[s].device))
    }

    /// Each shard's stream with the norm of the shards' `parts` added, and, where the card makes it
    /// with that, the stream normed by `next` for its next product. The parts cross as the
    /// activations' dtype, each shard adding the same rounded parts, its own included, in F32 in shard
    /// order.
    fn settle<'a>(
        &'a self,
        parts: Vec<Tensor<B, 3>>,
        streams: &mut [Stream<B>],
        norm: impl Fn(&'a Shard<B>) -> &'a ScaledNorm<B>,
        next: impl Fn(&'a Shard<B>) -> Option<&'a ScaledNorm<B>>,
    ) {
        let all = match self.of {
            1 => parts.into_iter().map(|p| vec![p]).collect(),
            _ => self.link.all(parts),
        };
        for ((parts, stream), shard) in all.into_iter().zip(streams).zip(&self.shards) {
            let norm = norm(shard);
            let next = next(shard).map(|n| (n, self.operand));
            *stream = match norm.settle(&parts, &stream.x, next) {
                Some((x, normed)) => Stream { x, normed },
                None => {
                    let parts = parts.into_iter().map(|p| cast(p, DType::F32));
                    let sum = parts.reduce(|a, b| a + b).expect("a part a shard");
                    Stream {
                        x: stream.x.clone() + norm.forward(sum, DType::F32),
                        normed: None,
                    }
                }
            };
        }
    }

    /// Shards' columns of one value, side by side on every shard.
    fn gather(&self, parts: Vec<Tensor<B, 3>>) -> Vec<Tensor<B, 3>> {
        if self.of == 1 {
            return parts;
        }
        let all = self.link.all(parts).into_iter();
        all.map(|p| Tensor::cat(p, 2)).collect()
    }

    /// The token table's rows of `tokens[c]` (the same ids `[n, t]` on each shard), whole on each.
    fn embedded(&self, tokens: &[Tensor<B, 2, Int>]) -> Vec<Tensor<B, 3>> {
        let rows = self.shards.iter().zip(tokens).map(|(s, t)| {
            let [n, c] = t.dims();
            let width = s.table.dims()[1];
            let rows = s.table.clone().select(0, t.clone().reshape([n * c]));
            rows.reshape([n, c, width])
        });
        self.gather(rows.collect())
    }

    /// `tokens[c]` (the same ids `[n, t]` on each shard) through every layer, reading `cache` by
    /// each shard's pass: the streams `[n, t, hidden]` and the new state.
    fn layers(
        &self,
        tokens: &[Tensor<B, 2, Int>],
        passes: &[Pass<B>],
        cache: &ShardedCache<B>,
    ) -> (Vec<Tensor<B, 3>>, Vec<Vec<Tensor<B, 4>>>) {
        let cfg = &self.config;
        let heads = self.heads();
        let mut xs: Vec<Stream<B>> = self
            .embedded(tokens)
            .into_iter()
            .zip(&self.shards)
            .map(|(x, s)| Stream {
                x: s.embed_norm.forward(cast(x, DType::F32), DType::F32),
                normed: None,
            })
            .collect();
        let mut state: Vec<Vec<Tensor<B, 4>>> = vec![Vec::new(); self.shards.len()];
        let taps = self.draft.as_ref().map_or(&[][..], |d| d.config.taps);
        let mut tapped: Vec<Vec<Tensor<B, 3>>> = vec![Vec::new(); self.shards.len()];
        for l in 0..self.depth() {
            let mut parts = Vec::with_capacity(self.shards.len());
            for (s, shard) in self.shards.iter().enumerate() {
                let pass = &passes[s];
                let access = if cfg.is_global(l) {
                    &pass.global
                } else {
                    &pass.sliding
                };
                let kv = [2 * l, 2 * l + 1].map(|i| cache.state[s][i].clone());
                let layer = &shard.layers[l];
                let h = xs[s].normed(&layer.input_norm, self.operand);
                let (part, new) = layer.attention_part(
                    shard,
                    heads,
                    cfg.rope_theta_of(l).map(|_| &pass.rope),
                    access,
                    kv,
                    h,
                    self.operand,
                );
                parts.push(part);
                state[s].extend(new);
            }
            self.settle(
                parts,
                &mut xs,
                |s| &s.layers[l].attention_norm,
                |s| Some(&s.layers[l].mlp_norm),
            );
            let parts = self.shards.iter().zip(&mut xs).map(|(s, x)| {
                let h = x.normed(&s.layers[l].mlp_norm, self.operand);
                s.layers[l].mlp_part(h, self.operand)
            });
            let parts = parts.collect();
            self.settle(
                parts,
                &mut xs,
                |s| &s.layers[l].output_norm,
                |s| s.layers.get(l + 1).map(|next| &next.input_norm),
            );
            for _ in taps.iter().filter(|&&tap| tap == l) {
                for (tapped, stream) in tapped.iter_mut().zip(&xs) {
                    tapped.push(stream.x.clone());
                }
            }
        }
        for (new, old) in state.iter_mut().zip(&cache.state) {
            new.extend_from_slice(&old[2 * self.depth()..]);
        }
        let state = self.committed(tapped, passes, cache, state);
        (xs.into_iter().map(|s| s.x).collect(), state)
    }

    /// Each shard's part of the logits of the streams `[1, n, hidden]`: `[n, vocab / of]`, shard
    /// `s`'s from token `s vocab / of` on. Nothing crosses: a choice over them all takes each
    /// shard's best.
    fn logits(&self, xs: Vec<Tensor<B, 3>>) -> Vec<Tensor<B, 2>> {
        let cfg = &self.config;
        self.shards
            .iter()
            .zip(xs)
            .map(|(s, x)| {
                let y = product(s.norm.forward(x, self.operand), &s.head);
                let [_, n, vocab] = y.dims();
                y.reshape([n, vocab])
                    .mul_scalar(cfg.output_multiplier / cfg.logit_cap)
                    .tanh()
                    .mul_scalar(cfg.logit_cap)
            })
            .collect()
    }

    fn check(&self, tokens: &[Tensor<B, 2, Int>], cache: &ShardedCache<B>, dims: [usize; 2]) {
        assert_eq!(tokens.len(), self.shards.len(), "the tokens on each shard");
        assert!(
            tokens.iter().all(|t| t.dims() == dims),
            "tokens of {dims:?}"
        );
        assert_eq!(cache.state.len(), self.shards.len(), "a cache a shard");
    }

    /// `c` consecutive tokens of the cache's one sequence from position `start` on, the last of them
    /// at chunk row `last`, attending in the global layers to the first `len` positions
    /// (`start + c <= len`): each shard's logits after row `last` ([`Self::logits`]), `[1, vocab /
    /// of]`, and the new state. Each
    /// argument is the same value on each shard (`[1, c]`, `[1]`, `[1]`). Rows past `last` are
    /// padding: what they write is overwritten or masked before anything reads it.
    pub fn chunk(
        &self,
        tokens: &[Tensor<B, 2, Int>],
        start: &[Tensor<B, 1, Int>],
        last: &[Tensor<B, 1, Int>],
        len: usize,
        cache: &ShardedCache<B>,
    ) -> (Vec<Tensor<B, 2>>, Vec<Vec<Tensor<B, 4>>>) {
        let c = tokens[0].dims()[1];
        self.check(tokens, cache, [1, c]);
        assert_eq!(cache.batch, 1, "a chunk is one sequence's");
        assert!(
            c <= len && self.window() - 1 + c <= cache.ring,
            "a chunk of {c} rows over {len} positions and a ring of {}",
            cache.ring
        );
        let passes: Vec<Pass<B>> = (0..self.shards.len())
            .map(|s| {
                let rows = cache.index[s].positions.clone().narrow(0, 0, c);
                let own = start[s].clone().expand([c]) + rows;
                let whole = c >= BOUNDED_ROWS && c % 32 == 0;
                cache.pass(s, own, len, self.bounded(s, whole), false)
            })
            .collect();
        let (xs, state) = self.layers(tokens, &passes, cache);
        let hidden = self.config.hidden;
        let rows = xs
            .into_iter()
            .zip(last)
            .map(|(x, last)| {
                x.reshape([c, hidden])
                    .select(0, last.clone())
                    .reshape([1, 1, hidden])
            })
            .collect();
        (self.logits(rows), state)
    }

    /// `r` consecutive tokens of each sequence (`[n, r]`, `r` of [`STEP_ROWS`]) from its own position on
    /// (`[n]`), attending in the global layers to the first `len` positions (every position below
    /// `len`): each shard's logits after each token ([`Self::logits`]), `[n r, vocab / of]`, a
    /// sequence's together, and the new state.
    pub fn step(
        &self,
        tokens: &[Tensor<B, 2, Int>],
        positions: &[Tensor<B, 1, Int>],
        len: usize,
        cache: &ShardedCache<B>,
    ) -> (Vec<Tensor<B, 2>>, Vec<Vec<Tensor<B, 4>>>) {
        let n = cache.batch;
        let r = tokens[0].dims()[1];
        self.check(tokens, cache, [n, r]);
        assert!(
            STEP_ROWS.contains(&r) && self.window() - 1 + r <= cache.ring,
            "a step of {r} rows a sequence over a ring of {}",
            cache.ring
        );
        let (_, passes) = self.step_passes(positions, r, len, cache);
        self.stepped(tokens, &passes, cache)
    }

    /// Each shard's positions of a step's rows, `[n r]`, and its pass of them.
    #[allow(clippy::type_complexity)]
    fn step_passes(
        &self,
        positions: &[Tensor<B, 1, Int>],
        r: usize,
        len: usize,
        cache: &ShardedCache<B>,
    ) -> (Vec<Tensor<B, 1, Int>>, Vec<Pass<B>>) {
        let n = cache.batch;
        (0..self.shards.len())
            .map(|s| {
                let own = match r {
                    1 => positions[s].clone(),
                    _ => {
                        let rows = cache.index[s].positions.clone().narrow(0, 0, r);
                        let first = positions[s].clone().reshape([n, 1]).expand([n, r]);
                        (first + rows.reshape([1, r]).expand([n, r])).reshape([n * r])
                    }
                };
                let pass = cache.pass(s, own.clone(), len, self.bounded(s, true), true);
                (own, pass)
            })
            .unzip()
    }

    /// [`Self::step`] by its passes.
    fn stepped(
        &self,
        tokens: &[Tensor<B, 2, Int>],
        passes: &[Pass<B>],
        cache: &ShardedCache<B>,
    ) -> (Vec<Tensor<B, 2>>, Vec<Vec<Tensor<B, 4>>>) {
        let [n, r] = tokens[0].dims();
        let (xs, state) = self.layers(tokens, passes, cache);
        let hidden = self.config.hidden;
        let rows = xs
            .into_iter()
            .map(|x| x.reshape([1, n * r, hidden]))
            .collect();
        (self.logits(rows), state)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::tests::{ids, model, TINY};
    use super::super::Glimmer;
    use super::*;
    use burn_flex::{Flex, FlexDevice};
    use burn_tt::storage::Rows;

    /// A model in memory as a source of weights.
    struct InMemory<'a>(&'a Glimmer<Flex>);

    impl InMemory<'_> {
        fn matrix(&self, name: &str) -> Tensor<Flex, 2> {
            let m = self.0;
            if name == "embed_tokens" {
                return m.embed_tokens.weight.val();
            }
            if name == "lm_head" {
                return m.lm_head.weight.val();
            }
            let mut path = name.splitn(3, '.');
            let layer = path.nth(1).unwrap().parse::<usize>().unwrap();
            let l = &m.layers[layer];
            match path.next().unwrap() {
                "self_attn.q_proj" => &l.self_attn.q_proj,
                "self_attn.k_proj" => &l.self_attn.k_proj,
                "self_attn.v_proj" => &l.self_attn.v_proj,
                "self_attn.gate_proj" => &l.self_attn.gate_proj,
                "self_attn.o_proj" => &l.self_attn.o_proj,
                "mlp.gate_proj" => &l.mlp.gate_proj,
                "mlp.up_proj" => &l.mlp.up_proj,
                "mlp.down_proj" => &l.mlp.down_proj,
                other => panic!("{other}"),
            }
            .weight
            .val()
        }
    }

    impl Weights for InMemory<'_> {
        fn joined(
            &self,
            parts: &[(&str, Range<usize>)],
            inputs: Range<usize>,
        ) -> Arc<dyn RowSource> {
            let parts = parts
                .iter()
                .map(|(name, out)| self.matrix(name).slice([inputs.clone(), out.clone()]))
                .collect();
            let joined = Tensor::cat(parts, 1);
            let shape = joined.dims();
            let values: Vec<f32> = joined.into_data().to_vec().unwrap();
            Arc::new(Rows::new(values, shape))
        }

        fn vector(&self, name: &str) -> Vec<f32> {
            self.0.norm_weight(name).into_data().to_vec().unwrap()
        }
    }

    pub(crate) fn sharded(model: &Glimmer<Flex>, shards: usize) -> ShardedGlimmer<Flex> {
        let same = |s: Arc<dyn RowSource>, d: &FlexDevice| f32s(&*s, d);
        let storage = Storage {
            matrix: &same,
            table: &same,
            operand: DType::F32,
            kv: DType::F32,
        };
        // `TINY`'s heads are narrower than a tile, which only a card minds.
        ShardedGlimmer::new(
            model.config(),
            model.depth(),
            &InMemory(model),
            &storage,
            &vec![FlexDevice; shards],
            Arc::new(SameDevice),
        )
    }

    pub(crate) fn at(x: &[i64]) -> Tensor<Flex, 1, Int> {
        Tensor::from_data(x, &FlexDevice)
    }

    /// The shards' logits side by side; a lone shard's are taken for every shard's.
    pub(crate) fn joined(m: &ShardedGlimmer<Flex>, mut parts: Vec<Tensor<Flex, 2>>) -> Vec<f32> {
        while parts.len() < m.of {
            parts.push(parts[0].clone());
        }
        read(&Tensor::cat(parts, 1))
    }

    fn read(t: &Tensor<Flex, 2>) -> Vec<f32> {
        t.clone().into_data().to_vec().unwrap()
    }

    /// `prompt` in chunks of `c`, the last padded with a token of its own, then `forced` a token a
    /// step: the logits after the prompt and after each forced token.
    pub(crate) fn run(
        m: &ShardedGlimmer<Flex>,
        cache: &mut ShardedCache<Flex>,
        prompt: &[i32],
        forced: &[i32],
        c: usize,
    ) -> Vec<Vec<f32>> {
        let shards = m.devices().len();
        let len = cache.max_len();
        let mut out = Vec::new();
        for (i, part) in prompt.chunks(c).enumerate() {
            let mut padded = part.to_vec();
            padded.resize(c, 63);
            let (logits, state) = m.chunk(
                &vec![ids(&padded); shards],
                &vec![at(&[(i * c) as i64]); shards],
                &vec![at(&[part.len() as i64 - 1]); shards],
                len,
                cache,
            );
            cache.set_state(state);
            out = vec![joined(m, logits)];
        }
        for (i, &token) in forced.iter().enumerate() {
            let (logits, state) = m.step(
                &vec![ids(&[token]); shards],
                &vec![at(&[(prompt.len() + i) as i64]); shards],
                len,
                cache,
            );
            cache.set_state(state);
            out.push(joined(m, logits));
        }
        out
    }

    fn reference(model: &Glimmer<Flex>, prompt: &[i32], forced: &[i32]) -> Vec<Vec<f32>> {
        let mut cache = model.cache(prompt.len() + forced.len(), DType::F32, &FlexDevice);
        let mut out = vec![read(&model.forward(ids(prompt), &mut cache, DType::F32))];
        for &token in forced {
            out.push(read(&model.forward(ids(&[token]), &mut cache, DType::F32)));
        }
        out
    }

    fn worst(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        assert_eq!(a.len(), b.len());
        let pairs = a.iter().flatten().zip(b.iter().flatten());
        pairs.map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    fn tokens(n: usize, seed: usize) -> Vec<i32> {
        (0..n)
            .map(|i| ((i * i * 7 + 13 * i + seed) % 61) as i32)
            .collect()
    }

    /// Far above rounding (the runs differ by about 1e-6: products of other shapes sum in other
    /// orders) and far below what a wrong position, window or part moves (tenths): the controls of
    /// each test below assert the second half.
    const SAME: f32 = 1e-4;
    const OTHER: f32 = 1e-2;

    /// Chunks and steps over a ring that wraps several times are the eager model with every position
    /// kept, on one shard and on two, the last chunk padded. The ring is the shortest a chunk of 4
    /// allows (window 3: 6 rows); the control, a ring one row shorter, loses a position a chunk's
    /// first row still sees.
    #[test]
    fn chunks_and_steps_over_a_ring_are_the_eager_model() {
        let eager = model(&TINY);
        let (prompt, forced) = (tokens(18, 3), tokens(9, 5));
        let want = reference(&eager, &prompt, &forced);
        for (shards, bounded) in [(1, false), (2, false), (1, true), (2, true)] {
            let mut m = sharded(&eager, shards);
            m.bounded = Some(bounded);
            let mut cache = m.cache_of(32, 1, 6);
            let got = run(&m, &mut cache, &prompt, &forced, 4);
            let d = worst(&got, &want);
            eprintln!("{shards} shards, bounded {bounded}, ring 6: {d:e}");
            assert!(d < SAME, "{shards} shards, bounded {bounded}: {d}");
        }
        let m = sharded(&eager, 1);
        let mut short = m.cache_of(32, 1, 6);
        // The check that refuses such a chunk, passed by naming a narrower window for it alone.
        let mut lax = sharded(&eager, 1);
        lax.config.sliding_window = 2;
        short = ShardedCache {
            ring: 5,
            state: short
                .state
                .iter()
                .map(|s| {
                    s.iter()
                        .enumerate()
                        .map(|(i, t)| match TINY.is_global(i / 2) {
                            true => t.clone(),
                            false => t.clone().narrow(2, 0, 5),
                        })
                        .collect()
                })
                .collect(),
            ..short
        };
        let d = worst(&run(&lax, &mut short, &prompt, &forced, 4), &want);
        eprintln!("a ring one row short: {d:e}");
        assert!(d > OTHER, "{d}");
    }

    /// Two shards' parts summed are the whole model; one part taken twice ([`Echo`]) is not.
    #[test]
    fn the_shards_parts_sum_to_the_whole() {
        let eager = model(&TINY);
        let (prompt, forced) = (tokens(8, 1), tokens(2, 9));
        let mut two = sharded(&eager, 2);
        let mut cache = two.cache(16, 1, 8);
        let want = run(
            &sharded(&eager, 1),
            &mut cache_one(&eager),
            &prompt,
            &forced,
            8,
        );
        let d = worst(&run(&two, &mut cache, &prompt, &forced, 8), &want);
        assert!(d < SAME, "{d}");
        two.shards.truncate(1);
        two.link = Arc::new(Echo(2));
        let mut cache = two.cache(16, 1, 8);
        let d = worst(&run(&two, &mut cache, &prompt, &forced, 8), &want);
        assert!(d > OTHER, "{d}");
    }

    fn cache_one(eager: &Glimmer<Flex>) -> ShardedCache<Flex> {
        sharded(eager, 1).cache(16, 1, 8)
    }

    /// A step of three sequences at three positions, one of them past a ring's wrap, gives each its
    /// own step's logits; the control swaps two sequences' caches.
    #[test]
    fn a_step_of_sequences_at_their_own_positions_is_each_alone() {
        let eager = model(&TINY);
        for (shards, bounded) in [(1, false), (2, false), (1, true), (2, true)] {
            let mut m = sharded(&eager, shards);
            m.bounded = Some(bounded);
            let prompts = [tokens(3, 1), tokens(17, 2), tokens(9, 4)];
            let forced = tokens(4, 8);
            let (mut alone, mut caches) = (Vec::new(), Vec::new());
            for p in &prompts {
                let mut cache = m.cache_of(24, 1, 6);
                run(&m, &mut cache, p, &[], 4);
                caches.push(cache.clone());
                let all = run(&m, &mut cache.clone(), p, &forced, 4);
                alone.push(all[1..].to_vec());
            }
            let batched = |order: [usize; 3]| {
                let mut cache = m.cache_of(24, 3, 6);
                let state = (0..shards)
                    .map(|s| {
                        (0..2 * TINY.layers)
                            .map(|i| {
                                let each = order.map(|b| caches[b].state[s][i].clone());
                                Tensor::cat(each.to_vec(), 0)
                            })
                            .collect()
                    })
                    .collect();
                cache.set_state(state);
                let mut worst = 0f32;
                for (i, &token) in forced.iter().enumerate() {
                    let tokens = ids(&[token; 3]).reshape([3, 1]);
                    let positions: Vec<i64> =
                        prompts.iter().map(|p| (p.len() + i) as i64).collect();
                    let (logits, state) = m.step(
                        &vec![tokens; shards],
                        &vec![at(&positions); shards],
                        24,
                        &cache,
                    );
                    cache.set_state(state);
                    for (row, want) in joined(&m, logits).chunks(TINY.vocab).zip(&alone) {
                        let d = row.iter().zip(&want[i]).map(|(x, y)| (x - y).abs());
                        worst = d.fold(worst, f32::max);
                    }
                }
                worst
            };
            let d = batched([0, 1, 2]);
            eprintln!("{shards} shards, three sequences: {d:e}");
            assert!(d < SAME, "{d}");
            let d = batched([1, 0, 2]);
            assert!(d > OTHER, "{d}");
        }
    }

    /// A step of four tokens a sequence gives after each the logits its own step gives, on one shard
    /// and two, by both attentions, over rings that wrap; and tokens refused leave nothing behind: the
    /// next step starts at the first of them, over their rows. The control keeps one refused token.
    #[test]
    fn a_step_of_drafted_tokens_is_a_step_each_and_refused_ones_leave_nothing() {
        let eager = model(&TINY);
        for (shards, bounded) in [(1, false), (2, false), (1, true), (2, true)] {
            let mut m = sharded(&eager, shards);
            m.bounded = Some(bounded);
            let prompts = [tokens(3, 1), tokens(17, 2), tokens(9, 4)];
            let forced = tokens(14, 8);
            let (mut alone, mut caches) = (Vec::new(), Vec::new());
            for p in &prompts {
                let mut cache = m.cache_of(36, 1, 6);
                run(&m, &mut cache, p, &[], 4);
                caches.push(cache.clone());
                let all = run(&m, &mut cache.clone(), p, &forced, 4);
                alone.push(all[1..].to_vec());
            }
            // Each pass's tokens right (its `kept` first) and then others, the next going on after `on`.
            let drafted = |passes: [(usize, usize); 4]| {
                let mut cache = m.cache_of(36, 3, 6);
                let side_by_side = |s: usize| {
                    let each = |i: usize| caches.iter().map(move |c| c.state[s][i].clone());
                    (0..2 * TINY.layers)
                        .map(|i| Tensor::cat(each(i).collect(), 0))
                        .collect()
                };
                cache.set_state((0..shards).map(side_by_side).collect());
                let (mut worst, mut at_token) = (0f32, 0);
                for (kept, on) in passes {
                    let row: Vec<i32> = (0..4)
                        .map(|i| match i < kept {
                            true => forced[at_token + i],
                            false => (forced[at_token + i] + 7) % 61,
                        })
                        .collect();
                    let tokens = ids(&row.repeat(3)).reshape([3, 4]);
                    let first: Vec<i64> = prompts
                        .iter()
                        .map(|p| (p.len() + at_token) as i64)
                        .collect();
                    let (logits, state) =
                        m.step(&vec![tokens; shards], &vec![at(&first); shards], 36, &cache);
                    cache.set_state(state);
                    let got = joined(&m, logits);
                    assert_eq!(got.len(), 12 * TINY.vocab);
                    for (rows, want) in got.chunks(4 * TINY.vocab).zip(&alone) {
                        for (i, row) in rows.chunks(TINY.vocab).take(kept).enumerate() {
                            let d = row.iter().zip(&want[at_token + i]);
                            let d = d.map(|(x, y)| (x - y).abs());
                            worst = d.fold(worst, f32::max);
                        }
                    }
                    at_token += on;
                }
                worst
            };
            let d = drafted([(2, 2), (1, 1), (4, 4), (3, 3)]);
            eprintln!("{shards} shards, bounded {bounded}, drafted: {d:e}");
            assert!(d < SAME, "{d}");
            let d = drafted([(2, 3), (1, 1), (4, 4), (3, 3)]);
            assert!(d > OTHER, "a refused token kept: {d}");
        }
    }
}
