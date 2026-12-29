//! [`Qwen4`] as the traced runners take it: whole ([`FixedShapeDecoder`]) or in stages ([`StagedDecoder`]).

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};

use super::cache::Qwen4Cache;
use super::eager::host_ids;
use super::Qwen4;
use crate::fp8::bf16;
use crate::generate::{FixedShapeCache, FixedShapeDecoder};
use crate::pipeline::{Enter, StagedDecoder};
use crate::qwen35::At;

impl<B: Backend> StagedDecoder<B> for Qwen4<B> {
    fn ends(&self) -> [bool; 2] {
        [self.embed_tokens.is_some(), self.lm_head.is_some()]
    }

    fn width(&self) -> usize {
        self.config.streams()
    }

    fn chunk_from(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let at = At::Chunk {
            start,
            last,
            mask: true,
        };
        self.fixed(enter, rows, at, None, len, cache).outputs()
    }

    fn step_from(
        &self,
        enter: Enter<B>,
        position: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.fixed(enter, rows, At::Step(position), None, len, cache)
            .outputs()
    }

    fn guesses(&self) -> usize {
        self.guesser().map_or(0, |_| self.held_rows - 1)
    }

    fn chunk_before(
        &self,
        enter: Enter<B>,
        [start, last]: [Tensor<B, 1, Int>; 2],
        next: Tensor<B, 2, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let at = At::Chunk {
            start,
            last,
            mask: true,
        };
        self.fixed(enter, rows, at, Some(next), len, cache)
            .outputs()
    }

    fn round_from(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        kept: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let mut settled = cache.clone();
        settled.set_state(self.settle_held(kept, cache));
        self.held_pass(enter, start, rows, len, &settled).outputs()
    }

    fn guess(
        &self,
        chosen: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Vec<Tensor<B, 2, Int>>, Vec<Tensor<B, 4>>) {
        self.guesses_after(chosen, start, last, len, cache)
    }
}

impl<B: Backend> FixedShapeDecoder<B> for Qwen4<B> {
    type Cache = Qwen4Cache<B>;

    fn numerics(&self) -> Option<burn_tt::Numerics> {
        self.numerics
    }

    /// All that is skipped as no parameter, but what is made from the rest. A model of random weights keeps
    /// none.
    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        (!self.files.is_empty()).then(|| burn_tt::snapshot::Identity {
            model: format!(
                "Qwen4 {:?} {:?} {:?} {} {} {} {}",
                self.config,
                self.span,
                self.zeros,
                self.delta_blocks,
                self.blocks_from,
                self.held_rows,
                self.guesser.is_some()
            ),
            files: self.files.clone(),
        })
    }

    /// The keys and values BF16 under the performance contract, else F32.
    fn new_cache(&self, max_len: usize, device: &B::Device) -> Qwen4Cache<B> {
        let kv = match self.numerics {
            Some(burn_tt::Numerics::Performance) => DType::BF16,
            _ => DType::F32,
        };
        self.fixed_cache(max_len, kv, device)
    }

    fn chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.chunk_with(tokens, start, last, None, len, cache)
    }

    fn step(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.step_with(token, position, None, len, cache)
    }

    /// Past the dense range, where a pass selects: only such a pass writes the group keys (6.12).
    fn catch_up_past(&self, max_len: usize) -> Option<usize> {
        let indexed = self.layers.iter().any(|l| l.indexer.is_some());
        let limit = self.config.dense_limit();
        (indexed && max_len > limit).then_some(limit)
    }

    /// Every group a pass in the dense range can write a row of, its keys pooled from the raw keys
    /// the passes wrote (a group not yet complete pooled from whatever its rows hold, finite, and
    /// rewritten by the pass that completes it): what a selecting pass would have left there,
    /// bit for bit.
    fn caught_up(&self, cache: &Qwen4Cache<B>) -> Vec<Tensor<B, 4>> {
        let cfg = &self.config;
        let (c, d) = (cfg.indexer_compress, cfg.indexer_dim);
        let max_len = cache.max_len();
        let groups = cfg.dense_limit().div_ceil(c);
        let keys = cache
            .index_keys
            .as_ref()
            .expect("a long cache's keys")
            .state();
        let indexers = self.layers.iter().filter_map(|l| l.indexer.as_ref());
        let pooled: Vec<_> = indexers
            .zip(keys)
            .zip(&cache.pooled)
            .map(|((indexer, raw), old)| {
                let raw = raw
                    .reshape([1, 1, max_len, d])
                    .slice([0..1, 0..1, 0..groups * c, 0..d]);
                let fresh = indexer.pool_prefix(cfg, raw, cache.hybrid.rope());
                let [_, _, slots, _] = old.dims();
                match slots - groups {
                    0 => fresh,
                    _ => Tensor::cat(
                        vec![fresh, old.clone().slice([0..1, 0..1, groups..slots, 0..d])],
                        2,
                    ),
                }
            })
            .collect();
        assert_eq!(
            pooled.len(),
            cache.pooled.len(),
            "a group key state a layer"
        );
        let mut state = cache.own_state();
        let end = state.len() - cache.held.len() - usize::from(cache.ple.is_some());
        state.splice(end - pooled.len()..end, pooled);
        if let (Some(mtp), Some(g)) = (self.guesser(), &cache.guessing) {
            state.extend(mtp.layer().caught_up(&g.cache));
            state.push(g.seen.clone());
        }
        state
    }

    fn held_rows(&self) -> usize {
        self.held_rows
    }

    fn round_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        kept: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.round_from(Enter::Tokens(tokens), start, kept, rows, len, cache)
    }

    fn settled(&self, kept: Tensor<B, 1, Int>, cache: &Qwen4Cache<B>) -> Vec<Tensor<B, 4>> {
        self.settle_held(kept, cache)
    }

    /// The n-gram rows, `ple_dim` a token, where the model has its n-gram layer.
    fn host_rows(&self) -> usize {
        self.host_rows_width()
    }

    fn prefetch_host_rows(&self, tokens: &[i32]) {
        if self.host_rows() == 0 {
            return;
        }
        if let Some(table) = &self.table {
            let ids = self.hash.ids(&mut self.hash.context(), &host_ids(tokens));
            table.clone().prefetch(ids);
        }
    }

    fn host_input(&self, history: &[i32], tokens: &[i32]) -> Vec<f32> {
        let table = self.table.as_ref().expect("the n-gram table");
        let mut context = self.hash.context_after(&host_ids(history));
        let ids = self.hash.ids(&mut context, &host_ids(tokens));
        table.lookup(&ids).into_iter().map(bf16).collect()
    }

    fn chunk_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.chunk_from(Enter::Tokens(tokens), start, last, rows, len, cache)
    }

    fn step_with(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.step_from(Enter::Tokens(token), position, rows, len, cache)
    }
}
