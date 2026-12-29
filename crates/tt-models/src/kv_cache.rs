//! A key/value cache whose steps have the same shapes at every position, so a step can be traced
//! once and replayed: any decoder whose attention reads per-layer keys and values `[n, kv_heads,
//! len, head_dim]` can use it.
//!
//! A cache holds one sequence, or a batch of `n` ([`FixedCache::zeros_batched_in`],
//! `crates/tt-models/README.md`): sequence `b`'s positions are the cache's `b`-th block, and a
//! batched step writes and attends to every sequence at one shared position. A chunk fills one
//! sequence's cache.
//!
//! The cache is stored position-major, `[1, 1, max_len, kv_heads head_dim]` (a position's row is
//! every head's key or value, as a projection's row lays them out), when `head_dim` is a multiple
//! of 32 ([`CacheLayout`]): a step's write is then its projection's row as it is, with nothing
//! relaid, and each head's keys are a tile-aligned column block that attention reads in place.
//! Otherwise (a head's block would not be whole tiles) it is head-major, `[1, kv_heads, max_len,
//! head_dim]`. [`FixedWrite::write`] and [`FixedWrite::attended`] take and give the head-major
//! form either way, so a decoder does not depend on the layout.
//!
//! On a tensor-parallel device (`burn_tt::tp`) a position-major cache is placed by heads when it
//! is made (`burn_tt::tp::place_heads`): each card holds its key/value heads' columns only, half
//! the cache a card, and the cache's writes and attention run on each card's heads. A model's
//! projections are dealt alike (`Llama::place_split`). On one card nothing changes.
//!
//! A step's position (or a chunk's start) is a tensor. A step's keys and values are written at
//! the rows that tensor names (`scatter_nd` with `Assign`: one row a head, not the whole cache),
//! and a chunk's `c` at the `c` rows from its start the same way, so neither costs the cache's
//! length (`docs/guide/attention.md`). Attention reads
//! the positions a step attends to with those later than each query masked. A masked position adds an exact zero to a
//! softmax's sum and to `P V`, so the step's arithmetic on the positions it attends to is a
//! growing cache's (`step185_fixed_decode`).
//!
//! The cache is functional: a step reads [`FixedCache::state`] and returns the new state rather
//! than writing it, so traces of several steps can share one cache on the card
//! (`burn_tt::SharedStateTraces`) and an eager caller writes it back with
//! [`FixedCache::set_state`].
//!
//! Rows past what a step attends to are never read before a step at their position overwrites
//! them, so a chunk's padding rows (and whatever a trace capture's own run wrote) need no mask
//! of their own.

use burn::tensor::backend::Backend;
use burn::tensor::{Bool, DType, Int, Tensor};

/// Every layer's keys and values, and the positions `0..max_len` a step's position is compared
/// with.
#[derive(Clone, Debug)]
pub struct FixedCache<B: Backend> {
    /// `[k0, v0, k1, v1, ...]`, each of [`CacheLayout::batched_shape`].
    state: Vec<Tensor<B, 4>>,
    max_len: usize,
    layout: CacheLayout,
    positions: Tensor<B, 1, Int>,
    /// The sequences the cache holds.
    batch: usize,
    /// For a batch of more than one, the first row of each block a step writes, `[blocks]`:
    /// `b max_len` position-major (a block a sequence), `(b kv_heads + h) max_len` head-major (a
    /// block a sequence and head). `None` for one sequence, whose steps are as they always were.
    blocks: Option<Tensor<B, 1, Int>>,
}

/// How a [`FixedCache`] lays out each layer's keys and values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheLayout {
    /// `[1, kv_heads, max_len, head_dim]`: each head's positions together.
    HeadMajor { kv_heads: usize, head_dim: usize },
    /// `[1, 1, max_len, kv_heads head_dim]`: each position's heads together, as a projection's
    /// row holds them.
    PositionMajor { kv_heads: usize, head_dim: usize },
    /// `[1, 1, 32 max_len / block, 32 kv_heads]`: each `block` positions of a head one tile
    /// (`burn_tt::block_cache_shape`), for a sparse attention that chooses its keys by block: a
    /// chosen one is then one read. Attention that reads a prefix has it copied out as rows first.
    /// One sequence; `block head_dim` is 1,024.
    Blocks {
        kv_heads: usize,
        head_dim: usize,
        block: usize,
    },
}

impl CacheLayout {
    /// Position-major where each head's block is whole tiles (`head_dim` a multiple of 32), else
    /// head-major.
    pub fn for_heads(kv_heads: usize, head_dim: usize) -> Self {
        if head_dim % 32 == 0 {
            CacheLayout::PositionMajor { kv_heads, head_dim }
        } else {
            CacheLayout::HeadMajor { kv_heads, head_dim }
        }
    }

    /// [`CacheLayout::Blocks`] where `block` positions of a head are one tile, else
    /// [`Self::for_heads`]: for a cache long enough that its attention chooses blocks of `block`.
    pub fn for_chosen_blocks(kv_heads: usize, head_dim: usize, block: usize) -> Self {
        match burn_tt::blocks_fit(block, head_dim) {
            true => CacheLayout::Blocks {
                kv_heads,
                head_dim,
                block,
            },
            false => Self::for_heads(kv_heads, head_dim),
        }
    }

    /// `(kv_heads, head_dim)`.
    pub fn heads(self) -> (usize, usize) {
        match self {
            CacheLayout::HeadMajor { kv_heads, head_dim }
            | CacheLayout::PositionMajor { kv_heads, head_dim }
            | CacheLayout::Blocks {
                kv_heads, head_dim, ..
            } => (kv_heads, head_dim),
        }
    }

    /// The stored shape of a layer's keys or values over `max_len` positions of one sequence.
    pub fn shape(self, max_len: usize) -> [usize; 4] {
        self.batched_shape(1, max_len)
    }

    /// The stored shape of a layer's keys or values over `max_len` positions of each of `batch`
    /// sequences.
    pub fn batched_shape(self, batch: usize, max_len: usize) -> [usize; 4] {
        match self {
            CacheLayout::HeadMajor { kv_heads, head_dim } => [batch, kv_heads, max_len, head_dim],
            CacheLayout::PositionMajor { kv_heads, head_dim } => {
                [batch, 1, max_len, kv_heads * head_dim]
            }
            CacheLayout::Blocks {
                kv_heads, block, ..
            } => {
                assert_eq!(batch, 1, "a cache laid by block holds one sequence");
                burn_tt::block_cache_shape(max_len, block, kv_heads)
            }
        }
    }

    /// The cache's row blocks a step writes one row of each: one a sequence position-major, one a
    /// sequence and head head-major.
    fn blocks(self, batch: usize) -> usize {
        match self {
            CacheLayout::HeadMajor { kv_heads, .. } => batch * kv_heads,
            CacheLayout::PositionMajor { .. } | CacheLayout::Blocks { .. } => batch,
        }
    }
}

/// How a step's keys and values reach a layer's cache, and which positions each query attends to.
#[derive(Clone, Debug)]
pub enum FixedWrite<B: Backend> {
    /// `t` tokens at consecutive positions: a step's one, or a chunk's `c`. Position-major, token
    /// `i`'s row of every head goes to row `rows[i]` (`[t, 1]`, its position) of the cache's
    /// `[max_len, kv_heads head_dim]` rows; head-major, head `h`'s key or value of token `i` goes
    /// to row `rows[h t + i]` (`[kv_heads t, 1]`, `h max_len + position`: made once a step, not
    /// once a layer) of its `[kv_heads max_len, head_dim]` rows. Query `i` attends to the first
    /// `len` positions but those set in row `i` of `later` (`[1, 1, t, len]`; `None` for a write
    /// whose query says itself what it reads, [`FixedCache::step_write_rows`]).
    Masked {
        layout: CacheLayout,
        rows: Tensor<B, 2, Int>,
        later: Option<Tensor<B, 4, Bool>>,
        len: usize,
    },
}

impl<B: Backend> FixedCache<B> {
    /// An empty cache of `layers` layers, `max_len` positions.
    pub fn zeros(
        layers: usize,
        kv_heads: usize,
        head_dim: usize,
        max_len: usize,
        dtype: DType,
        device: &B::Device,
    ) -> Self {
        Self::zeros_in(
            layers,
            CacheLayout::for_heads(kv_heads, head_dim),
            max_len,
            dtype,
            device,
        )
    }

    /// An empty cache of `layers` layers, `max_len` positions, laid out as `layout` says.
    pub fn zeros_in(
        layers: usize,
        layout: CacheLayout,
        max_len: usize,
        dtype: DType,
        device: &B::Device,
    ) -> Self {
        Self::zeros_batched_in(layers, layout, max_len, 1, dtype, device)
    }

    /// An empty cache of `layers` layers, `max_len` positions of each of `batch` sequences, laid
    /// out as `layout` says: sequence `b`'s keys or values are block `b` of each layer's tensor
    /// ([`CacheLayout::batched_shape`]).
    pub fn zeros_batched_in(
        layers: usize,
        layout: CacheLayout,
        max_len: usize,
        batch: usize,
        dtype: DType,
        device: &B::Device,
    ) -> Self {
        Self::zeros_placed(layers, layout, max_len, batch, dtype, device, true)
    }

    /// [`FixedCache::zeros_in`] kept whole on every card of a tensor-parallel device: for a model
    /// whose attention such a device runs replicated, not by head (Inkling 2 Mini's, with a bias
    /// and sinks: `docs/guide/multi-card.md`).
    pub fn zeros_whole_in(
        layers: usize,
        layout: CacheLayout,
        max_len: usize,
        dtype: DType,
        device: &B::Device,
    ) -> Self {
        Self::zeros_placed(layers, layout, max_len, 1, dtype, device, false)
    }

    fn zeros_placed(
        layers: usize,
        layout: CacheLayout,
        max_len: usize,
        batch: usize,
        dtype: DType,
        device: &B::Device,
        by_heads: bool,
    ) -> Self {
        assert!(layers >= 1, "a cache of no layers");
        assert!(batch >= 1, "a cache of no sequences");
        if let CacheLayout::HeadMajor { kv_heads, .. } = layout {
            assert!(
                max_len >= kv_heads,
                "a cache of {max_len} positions for {kv_heads} key/value heads"
            );
        }
        let shape = layout.batched_shape(batch, max_len);
        let blocks = (batch > 1).then(|| {
            Tensor::arange(0..layout.blocks(batch) as i64, device).mul_scalar(max_len as i64)
        });
        let state: Vec<Tensor<B, 4>> = (0..2 * layers)
            .map(|_| Tensor::zeros(shape, (device, dtype)))
            .collect();
        // On a tensor-parallel device each card holds its key/value heads' columns only: half the
        // cache a card (`burn_tt::tp::place_heads`; nothing on one card or another backend). A
        // head-major cache's heads are rows, not columns: it stays whole.
        if let (CacheLayout::PositionMajor { head_dim, .. }, true) = (layout, by_heads) {
            for t in &state {
                burn_tt::tp::place_heads(t, head_dim)
                    .unwrap_or_else(|e| panic!("the KV cache placed by heads: {e}"));
            }
        }
        Self {
            state,
            max_len,
            layout,
            positions: Tensor::arange(0..max_len as i64, device),
            batch,
            blocks,
        }
    }

    /// The sequences the cache holds.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// How each layer's keys and values are laid out.
    pub fn layout(&self) -> CacheLayout {
        self.layout
    }

    pub fn max_len(&self) -> usize {
        self.max_len
    }

    pub fn layers(&self) -> usize {
        self.state.len() / 2
    }

    /// The cache's dtype.
    pub fn dtype(&self) -> DType {
        self.state[0].dtype()
    }

    /// Every layer's keys and values, `[k0, v0, k1, v1, ...]`: the state a traced step writes back.
    pub fn state(&self) -> Vec<Tensor<B, 4>> {
        self.state.clone()
    }

    /// Replace the state with what a step returned (an eager step's write-back).
    pub fn set_state(&mut self, state: Vec<Tensor<B, 4>>) {
        assert_eq!(state.len(), self.state.len(), "a state tensor a layer side");
        for (new, old) in state.iter().zip(&self.state) {
            assert_eq!(new.dims(), old.dims(), "the cache's shape");
        }
        self.state = state;
    }

    /// Layer `i`'s keys and values, as stored ([`Self::layout`]).
    pub fn layer(&self, i: usize) -> (Tensor<B, 4>, Tensor<B, 4>) {
        (self.state[2 * i].clone(), self.state[2 * i + 1].clone())
    }

    /// The write of one token at `position` (`[1]`, below [`Self::max_len`]), attending to every
    /// position of the cache.
    pub fn step_write(&self, position: Tensor<B, 1, Int>) -> FixedWrite<B> {
        self.step_write_within(position, self.max_len)
    }

    /// The write of one token at `position` (`[1]`, below `len`), attending only to the cache's
    /// first `len` positions: what a step costs then follows `len`, not [`Self::max_len`]. A
    /// batched cache writes one token of each sequence, every one at `position`. The
    /// keys and values are still written into the whole cache; only what attention reads is cut
    /// ([`FixedWrite::attended`]). A position past `len` is not attended to (wrong by construction:
    /// choose `len` above the position). With `len` and `max_len` multiples of 32, attention reads
    /// the cache's prefix in place.
    pub fn step_write_within(&self, position: Tensor<B, 1, Int>, len: usize) -> FixedWrite<B> {
        let max_len = self.max_len;
        let FixedWrite::Masked { layout, rows, .. } = self.step_write_rows(position.clone(), len);
        let at = position.clone().expand([max_len]);
        let later = if len == max_len {
            self.positions.clone().greater(at)
        } else {
            self.positions
                .clone()
                .narrow(0, 0, len)
                .greater(position.expand([len]))
        }
        .reshape([1, 1, 1, len]);
        FixedWrite::Masked {
            layout,
            rows,
            later: Some(later),
            len,
        }
    }

    /// [`Self::step_write_within`] without its mask, which is as long as the cache: for a query that
    /// reads chosen rows (`crate::chosen_keys`). [`FixedWrite::later`] of it panics.
    pub fn step_write_rows(&self, position: Tensor<B, 1, Int>, len: usize) -> FixedWrite<B> {
        let max_len = self.max_len;
        assert!(
            (1..=max_len).contains(&len),
            "attending to {len} of {max_len} positions"
        );
        let layout = self.layout;
        let rows = match (layout, &self.blocks) {
            // Each block's row at the position (a sequence's, or a sequence's head's), in the
            // order the new keys and values reshape to: built once a step, not once a layer.
            (_, Some(blocks)) => {
                let n = blocks.dims()[0];
                (blocks.clone() + position.clone().expand([n])).reshape([n, 1])
            }
            (CacheLayout::PositionMajor { .. } | CacheLayout::Blocks { .. }, None) => {
                position.clone().reshape([1, 1])
            }
            // Each head's row of the cache's rows, built here once rather than in each layer.
            (CacheLayout::HeadMajor { kv_heads, .. }, None) => (self
                .positions
                .clone()
                .narrow(0, 0, kv_heads)
                .mul_scalar(max_len as i64)
                + position.clone().expand([kv_heads]))
            .reshape([kv_heads, 1]),
        };
        FixedWrite::Masked {
            layout,
            rows,
            later: None,
            len,
        }
    }

    /// The write of `c` tokens from `start` (`[1]`) on, attending to every position of the cache,
    /// and each token's own position (`[c]`). Every row must be below `max_len`: a generation's
    /// schedule keeps them there where `max_len` is a multiple of its largest chunk
    /// (`generate::Shapes`). Written as a step's are, at the chunk's rows only.
    pub fn chunk_write(
        &self,
        start: Tensor<B, 1, Int>,
        c: usize,
    ) -> (FixedWrite<B>, Tensor<B, 1, Int>) {
        self.chunk_write_within(start, c, self.max_len)
    }

    /// [`Self::chunk_write`] attending only to the cache's first `len` positions (`c <= len`). A
    /// batched cache writes `c` tokens of each sequence, every one from `start` (prompts of one
    /// length, W3), each into its own block; the mask is every sequence's.
    ///
    /// Attending only to the first `len` positions:
    /// what a chunk's attention costs then follows `len`, not [`Self::max_len`]. For a chunk whose
    /// rows are all below `len` the result is the whole cache's bit for bit, since every position
    /// at or past `len` is later than each of its tokens, and a masked position adds an exact zero
    /// (`docs/guide/attention.md`). A row at or past `len` does not see itself: wrong by
    /// construction (choose `len` at or above `start + c`).
    pub fn chunk_write_within(
        &self,
        start: Tensor<B, 1, Int>,
        c: usize,
        len: usize,
    ) -> (FixedWrite<B>, Tensor<B, 1, Int>) {
        self.chunk_write_masked(start, c, len, None)
    }

    /// [`Self::chunk_write_within`] with its causal mask (`[1, 1, c, len]`) taken from another
    /// cache's write of the same chunk over the same `len` positions, rather than built again: the
    /// mask depends only on the chunk's positions and `len`, so it is the same value for value
    /// (a model with a second cache beside its keys and values, as Qwen4's indexer keys).
    pub fn chunk_write_sharing(
        &self,
        start: Tensor<B, 1, Int>,
        c: usize,
        len: usize,
        later: Tensor<B, 4, Bool>,
    ) -> FixedWrite<B> {
        assert_eq!(later.dims(), [1, 1, c, len], "a shared causal mask's shape");
        self.chunk_write_masked(start, c, len, Some(later)).0
    }

    /// [`Self::chunk_write_within`] without its mask, `c` rows as long as the cache: for queries that
    /// read chosen blocks (`crate::chosen_keys`). [`FixedWrite::later`] of it panics.
    pub fn chunk_write_rows(
        &self,
        start: Tensor<B, 1, Int>,
        c: usize,
        len: usize,
    ) -> (FixedWrite<B>, Tensor<B, 1, Int>) {
        let own = start.expand([c]) + self.positions.clone().narrow(0, 0, c);
        (self.chunk_write_at(own.clone(), c, len, None), own)
    }

    fn chunk_write_masked(
        &self,
        start: Tensor<B, 1, Int>,
        c: usize,
        len: usize,
        later: Option<Tensor<B, 4, Bool>>,
    ) -> (FixedWrite<B>, Tensor<B, 1, Int>) {
        let max_len = self.max_len;
        assert!(
            c <= len && len <= max_len,
            "a chunk of {c} tokens attending to {len} of {max_len} positions"
        );
        let positions = self.positions.clone();
        let own = start.expand([c]) + positions.clone().narrow(0, 0, c);
        let later = later.unwrap_or_else(|| {
            let attended = if len == max_len {
                positions.clone()
            } else {
                positions.clone().narrow(0, 0, len)
            };
            attended
                .reshape([1, len])
                .expand([c, len])
                .greater(own.clone().reshape([c, 1]).expand([c, len]))
                .reshape([1, 1, c, len])
        });
        (self.chunk_write_at(own.clone(), c, len, Some(later)), own)
    }

    /// The write of a chunk whose tokens' positions are `own` (`[c]`).
    fn chunk_write_at(
        &self,
        own: Tensor<B, 1, Int>,
        c: usize,
        len: usize,
        later: Option<Tensor<B, 4, Bool>>,
    ) -> FixedWrite<B> {
        let max_len = self.max_len;
        assert!(
            c <= len && len <= max_len,
            "a chunk of {c} tokens attending to {len} of {max_len} positions"
        );
        let layout = self.layout;
        let positions = self.positions.clone();
        let rows = match (layout, &self.blocks) {
            // A batch's sequences all at one start: each block's rows at the chunk's positions,
            // block by block, in the order a `[n, c]` (position-major) or `[n kv_heads, c]`
            // (head-major) reshape of the new keys gives them.
            (_, Some(blocks)) => {
                let n = blocks.dims()[0];
                (blocks.clone().reshape([n, 1]).expand([n, c])
                    + own.clone().reshape([1, c]).expand([n, c]))
                .reshape([n * c, 1])
            }
            (CacheLayout::PositionMajor { .. } | CacheLayout::Blocks { .. }, None) => {
                own.clone().reshape([c, 1])
            }
            // Head `h`'s token `i` at `h max_len + own[i]`, in the order a `[kv_heads, c]`
            // reshape of the new keys gives them.
            (CacheLayout::HeadMajor { kv_heads, .. }, None) => (positions
                .narrow(0, 0, kv_heads)
                .mul_scalar(max_len as i64)
                .reshape([kv_heads, 1])
                .expand([kv_heads, c])
                + own.clone().reshape([1, c]).expand([kv_heads, c]))
            .reshape([kv_heads * c, 1]),
        };
        FixedWrite::Masked {
            layout,
            rows,
            later,
            len,
        }
    }
}

impl<B: Backend> FixedWrite<B> {
    /// The cache's layout this write was made for.
    pub fn layout(&self) -> CacheLayout {
        match self {
            FixedWrite::Masked { layout, .. } => *layout,
        }
    }

    /// `cache` (a layer's keys or values, as the cache stores them) with the step's `new` keys or
    /// values (`[n, kv_heads, t, head_dim]`, `n` the cache's sequences) written where the step
    /// writes.
    pub fn write(&self, cache: Tensor<B, 4>, new: Tensor<B, 4>) -> Tensor<B, 4> {
        let shape = cache.dims();
        let n = shape[0];
        let (kv, d) = self.layout().heads();
        let [_, _, t, _] = new.dims();
        assert_eq!(
            new.dims(),
            [n, kv, t, d],
            "the new keys or values, head-major"
        );
        match (self, self.layout()) {
            (FixedWrite::Masked { rows, .. }, CacheLayout::PositionMajor { .. }) => {
                // Each token's row (every head's, as its projection laid them out) written over the
                // cache's row at its position: nothing else is read, moved or relaid. The rows are
                // named as `[positions, kv_heads, head_dim]`, a view of the cache's, so the new
                // keys or values go as they lie: one row already (a projection's), or a head a row
                // as a per-head norm or RoPE leaves them, which a backend may write into the row
                // without relaying them first (burn-tt's segment scatter).
                let [_, _, max_len, w] = shape;
                assert_eq!(rows.dims(), [n * t, 1], "a row a token");
                debug_assert_eq!(w, kv * d);
                let new = new.swap_dims(1, 2).reshape([n * t, kv, d]);
                burn_tt::write_rows(cache.reshape([n * max_len, kv, d]), rows, new).reshape(shape)
            }
            // Few rows go one at a time, as a step's: three at once took 0.53 ms a layer on one
            // unit (`1798146028`), a step's some 0.02 each.
            (FixedWrite::Masked { rows, .. }, CacheLayout::Blocks { .. })
                if (2..=crate::chosen_keys::BY_ROW).contains(&t) =>
            {
                (0..t).fold(cache, |cache, p| {
                    let row = rows.clone().narrow(0, p, 1);
                    burn_tt::write_block_cache(cache, &row, new.clone().narrow(2, p, 1))
                })
            }
            (FixedWrite::Masked { rows, .. }, CacheLayout::Blocks { .. }) => {
                burn_tt::write_block_cache(cache, rows, new)
            }
            (FixedWrite::Masked { rows, .. }, CacheLayout::HeadMajor { .. }) => {
                // Each head's new rows written over the cache's: nothing else is read or moved.
                let [_, _, max_len, _] = shape;
                assert_eq!(rows.dims(), [n * kv * t, 1], "a row a head and token");
                let new = new.reshape([n * kv * t, d]);
                burn_tt::write_rows(cache.reshape([n * kv * max_len, d]), rows, new).reshape(shape)
            }
        }
    }

    /// The keys or values a query reads from `cache` (as [`Self::write`] left it), head-major
    /// (`[n, kv_heads, len, head_dim]`): its first `len` positions for a step that attends to
    /// fewer than the whole cache, else all of it. A view, no copy, but of a cache laid by block,
    /// which is copied out as rows. Position-major, head `h` is the column block `h head_dim` of the
    /// positions' rows.
    pub fn attended(&self, cache: Tensor<B, 4>) -> Tensor<B, 4> {
        let [n, c1, max_len, c3] = cache.dims();
        let FixedWrite::Masked { len, .. } = self;
        let len = *len;
        if let CacheLayout::Blocks {
            head_dim, block, ..
        } = self.layout()
        {
            assert_eq!(len % block, 0, "{len} positions in blocks of {block}");
            let ids = Tensor::arange(0..(len / block) as i64, &cache.device());
            return burn_tt::take_blocks(cache, &ids, head_dim);
        }
        let cache = if len < max_len {
            cache.slice([0..n, 0..c1, 0..len, 0..c3])
        } else {
            cache
        };
        match self.layout() {
            CacheLayout::HeadMajor { .. } | CacheLayout::Blocks { .. } => cache,
            CacheLayout::PositionMajor { kv_heads, head_dim } => {
                cache.reshape([n, len, kv_heads, head_dim]).swap_dims(1, 2)
            }
        }
    }

    /// The positions each query must not attend to, of those it reads: an attention mask.
    pub fn later(&self) -> Tensor<B, 4, Bool> {
        match self {
            FixedWrite::Masked { later, .. } => later.clone().expect("a write made with a mask"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_flex::{Flex, FlexDevice};

    type B = Flex;

    /// A cache laid by block holds what a position-major one does: after chunks and steps, aligned to
    /// its blocks and not, every prefix reads back the same bits. Control: a write one position on
    /// does not.
    #[test]
    fn a_cache_laid_by_block_reads_back_as_the_position_major_one() {
        let device = FlexDevice;
        let (kv, d, block, max_len) = (2usize, 128usize, 8usize, 96usize);
        let run = |layout: CacheLayout, off: i64| -> Vec<Vec<f32>> {
            let mut cache = FixedCache::<B>::zeros_in(1, layout, max_len, DType::F32, &device);
            let mut read = Vec::new();
            for (start, t, len) in [
                (0i64, 32usize, 32usize),
                (32, 40, 96),
                (72, 1, 80),
                (73, 1, 96),
                (74, 3, 96),
            ] {
                let at = Tensor::<B, 1, Int>::from_data([start + off], &device);
                let write = match t {
                    1 => cache.step_write_rows(at, len),
                    _ => cache.chunk_write_rows(at, t, len).0,
                };
                let new = Tensor::<B, 1, Int>::arange(0..(kv * t * d) as i64, &device)
                    .add_scalar(1 + start * 100_000)
                    .float()
                    .reshape([1, kv, t, d]);
                let (k, v) = cache.layer(0);
                let (k, v) = (write.write(k, new.clone()), write.write(v, new.neg()));
                for x in [&k, &v] {
                    let x = write.attended(x.clone());
                    assert_eq!(x.dims(), [1, kv, len, d]);
                    read.push(x.into_data().to_vec().unwrap());
                }
                cache.set_state(vec![k, v]);
            }
            read
        };
        let blocks = CacheLayout::for_chosen_blocks(kv, d, block);
        assert!(matches!(blocks, CacheLayout::Blocks { .. }));
        assert_eq!(blocks.shape(max_len), [1, 1, 384, 64]);
        let want = run(CacheLayout::for_heads(kv, d), 0);
        assert!(run(blocks, 0) == want);
        assert!(run(blocks, 1) != want, "the control");
    }

    /// A write given another cache's causal mask of the same chunk ([`FixedCache::chunk_write_sharing`])
    /// is the write that builds its own: the same rows and the same mask, whatever the two caches'
    /// layouts. And each query's count of visible positions (what its mask leaves) is
    /// `min(own + 1, len)`, as Qwen4's indexer now takes it, with padding rows at or past `len`.
    #[test]
    fn a_shared_mask_is_the_write_s_own_and_visible_is_own_plus_one() {
        let d = FlexDevice;
        let kv = FixedCache::<B>::zeros(1, 2, 8, 96, DType::F32, &d);
        let keys = FixedCache::<B>::zeros_in(
            1,
            CacheLayout::PositionMajor {
                kv_heads: 1,
                head_dim: 8,
            },
            96,
            DType::F32,
            &d,
        );
        for (start, c, len) in [
            (0i64, 32usize, 64usize),
            (32, 32, 64),
            (40, 32, 64),
            (0, 32, 96),
            (64, 32, 96),
        ] {
            let s = Tensor::<B, 1, Int>::from_data([start], &d);
            let (attend, own) = kv.chunk_write_within(s.clone(), c, len);
            let (built, _) = keys.chunk_write_within(s.clone(), c, len);
            let shared = keys.chunk_write_sharing(s.clone(), c, len, attend.later());
            let (
                FixedWrite::Masked {
                    rows: r0,
                    later: l0,
                    ..
                },
                FixedWrite::Masked {
                    rows: r1,
                    later: l1,
                    ..
                },
            ) = (&built, &shared);
            r0.clone()
                .into_data()
                .assert_eq(&r1.clone().into_data(), true);
            let (l0, l1) = (l0.clone().unwrap(), l1.clone().unwrap());
            l0.clone().into_data().assert_eq(&l1.into_data(), true);
            let counted = l0.clone().bool_not().int().sum_dim(3).reshape([c]);
            let visible = own.add_scalar(1).clamp_max(len as i64);
            counted.into_data().assert_eq(&visible.into_data(), true);
        }
    }
}
