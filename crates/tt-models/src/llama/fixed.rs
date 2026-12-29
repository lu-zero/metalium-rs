//! Fixed-shape steps and chunks over a [`LlamaCache`], which a trace captures.

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};

use super::cache::{LlamaCache, Write};
use super::layer::normed;
use super::Llama;
use crate::generate::FixedShapeDecoder;
use crate::kv_cache::{CacheLayout, FixedCache, FixedWrite};
use crate::rope::Rope;

impl<B: Backend> Llama<B> {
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
