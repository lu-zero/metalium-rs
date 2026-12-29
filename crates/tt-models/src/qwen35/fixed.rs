//! [`Qwen35`] over a [`HybridCache`]: the chunk and the step that traces capture.

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};

use super::hybrid_cache::HybridCache;
use super::Qwen35;
use crate::generate::FixedShapeDecoder;

/// Where a fixed-shape pass's tokens are.
#[derive(Clone)]
pub(crate) enum At<B: Backend> {
    /// One token at this position (`[1]`).
    Step(Tensor<B, 1, Int>),
    /// A chunk from `start` (`[1]`) whose prompt ends at row `last` (`[1]`); with `mask` false, its
    /// padding rows run through the recurrence as tokens (wrong by construction: the negative
    /// control of [`Padding`]).
    Chunk {
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        mask: bool,
    },
    /// Tokens from `start` (`[1]`, not 0) that may yet be refused ([`GatedDeltaNet::forward_held`]).
    Held { start: Tensor<B, 1, Int> },
}

impl<B: Backend> Qwen35<B> {
    /// An empty [`HybridCache`] for `max_len` positions: keys and values in `dtype` (laid out as
    /// [`CacheLayout::for_heads`] says), the convolutions' inputs in their taps' dtype, the
    /// recurrent states in F32.
    pub fn hybrid_cache(&self, max_len: usize, dtype: DType, device: &B::Device) -> HybridCache<B> {
        self.hybrid_cache_as(max_len, dtype, dtype, device)
    }

    /// [`Self::hybrid_cache`] with the keys and values in `kv` and the rotary table in the
    /// stream's `dtype` (a BF16 cache beside an F32 stream: the performance contract's).
    pub fn hybrid_cache_as(
        &self,
        max_len: usize,
        dtype: DType,
        kv: DType,
        device: &B::Device,
    ) -> HybridCache<B> {
        let convs = self
            .layers
            .iter()
            .filter_map(|layer| layer.linear_attn.as_ref())
            .map(|net| net.conv1d.val().dtype());
        HybridCache::new(
            &self.config,
            0..self.config.layers,
            convs,
            max_len,
            dtype,
            (kv, false),
            None,
            device,
        )
    }

    /// One fixed-shape pass over `cache`: the embedded `x` (`[1, t, hidden]`) at `at`, attending
    /// to the cache's first `len` positions. The logits `[1, vocab]` of the step's token or the
    /// chunk's row `last`, and the new state. Each row's arithmetic is [`Self::forward`]'s.
    fn fixed(
        &self,
        mut x: Tensor<B, 3>,
        at: At<B>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let cfg = &self.config;
        let [n, t, hidden] = x.dims();
        let max_len = cache.max_len;
        assert!(
            n == 1 && hidden == cfg.hidden && t <= len && len <= max_len,
            "{t} tokens attending to {len} of {max_len} positions"
        );
        let dtype = cache.rope.tables().0.dtype();
        if x.dtype() != dtype {
            x = x.cast(dtype);
        }
        let (at_all, recurrent) = cache.fixed_at(cfg, &at, t, len, true);

        let kv = cache.kv.as_ref().map_or_else(Vec::new, |kv| kv.state());
        let (mut kv_new, mut rec_new) = (Vec::with_capacity(kv.len()), Vec::new());
        let (mut kv_at, mut rec_at) = (0, 0);
        for layer in &self.layers {
            let (a, b) = if layer.self_attn.is_some() {
                kv_at += 2;
                (kv[kv_at - 2].clone(), kv[kv_at - 1].clone())
            } else {
                rec_at += 2;
                (recurrent[rec_at - 2].clone(), recurrent[rec_at - 1].clone())
            };
            let (y, [a, b]) = layer.forward_fixed(cfg, x, [a, b], &at_all);
            x = y;
            if layer.self_attn.is_some() {
                kv_new.extend([a, b]);
            } else {
                rec_new.extend([a, b]);
            }
        }
        let normed = self.norm.forward(x);
        let row = match at {
            At::Held { .. } => unreachable!("Qwen3.5 runs no pass of guesses"),
            At::Step(_) => normed.reshape([1, hidden]),
            At::Chunk { last, .. } => normed
                .reshape([t, hidden])
                .select(0, last)
                .reshape([1, hidden]),
        };
        kv_new.extend(rec_new);
        (self.project_out(row), kv_new)
    }

    /// [`crate::generate::FixedShapeDecoder::chunk`] with the padding rows run through the
    /// recurrence as tokens when `mask` is false: wrong by construction for a padded chunk, the
    /// negative control of the padding mask ([`UnmaskedPadding`]).
    fn fixed_chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &HybridCache<B>,
        mask: bool,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let x = self.embed(tokens);
        self.fixed(x, At::Chunk { start, last, mask }, len, cache)
    }
}

impl<B: Backend> FixedShapeDecoder<B> for Qwen35<B> {
    type Cache = HybridCache<B>;

    fn numerics(&self) -> Option<burn_tt::Numerics> {
        self.numerics
    }

    /// All that is skipped as no parameter. A model of random weights keeps none.
    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        (!self.files.is_empty()).then(|| burn_tt::snapshot::Identity {
            model: format!(
                "Qwen35 {:?} {:?} {:?} {:?}",
                self.config, self.numerics, self.stream, self.kv
            ),
            files: self.files.clone(),
        })
    }

    /// A cache whose keys and values are in the contract's dtype ([`Qwen35::kv_dtype`]), its
    /// rotary table in the stream's.
    fn new_cache(&self, max_len: usize, device: &B::Device) -> HybridCache<B> {
        self.hybrid_cache_as(max_len, self.stream_dtype(), self.kv_dtype(), device)
    }

    fn chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.fixed_chunk(tokens, start, last, len, cache, true)
    }

    fn step(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let x = self.embed(token);
        self.fixed(x, At::Step(position), len, cache)
    }
}

/// A [`Qwen35`] whose chunks run their padding rows through the DeltaNets' recurrence and
/// convolution as if they were prompt tokens: what a hybrid cache without the padding mask would
/// compute, wrong by construction for a prompt that pads a chunk. The negative control of the mask
/// (`step263_qwen35_traced`).
#[doc(hidden)]
pub struct UnmaskedPadding<'a, B: Backend>(pub &'a Qwen35<B>);

impl<B: Backend> FixedShapeDecoder<B> for UnmaskedPadding<'_, B> {
    type Cache = HybridCache<B>;

    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        None
    }

    fn new_cache(&self, max_len: usize, device: &B::Device) -> HybridCache<B> {
        self.0.new_cache(max_len, device)
    }

    fn chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.0.fixed_chunk(tokens, start, last, len, cache, false)
    }

    fn step(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &HybridCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.0.step(token, position, len, cache)
    }
}
