//! [`Qwen4Cache`]: what every layer keeps for the fixed-shape passes, and what it takes to make one.

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor};

use super::Qwen4;
use crate::generate::FixedShapeCache;
use crate::kv_cache::{CacheLayout, FixedCache};
use crate::qwen35::{GatedDeltaNet, HybridCache};

/// What a fixed-shape pass of `t` rows returns.
pub struct Passed<B: Backend> {
    /// The logits (`[1, vocab]`, or a held pass's `[t, vocab]`), or before the last layers the
    /// streams `[t, streams]`.
    pub out: Tensor<B, 2>,
    /// The streams `[t, streams]` as they leave the last layer, before the mixer, beside the logits:
    /// what the multi-token-prediction layer reads (`super::mtp`).
    pub streams: Option<Tensor<B, 2>>,
    /// The cache's new state.
    pub state: Vec<Tensor<B, 4>>,
}

impl<B: Backend> Passed<B> {
    pub(super) fn outputs(self) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        (self.out, self.state)
    }
}

/// Qwen4's state for fixed-shape steps ([`FixedShapeDecoder`]): Qwen3.5's [`HybridCache`] of its
/// mixers (the attention layers' keys and values, each DeltaNet's convolution inputs and
/// recurrent state, the rotary table), and the n-gram layer's dilated convolution inputs,
/// `[1, 1, past, streams * hidden]` in F32. As a DeltaNet's, they cannot be overwritten later:
/// a padded chunk carries the ones that end at its prompt's last token, and a chunk from
/// position 0 starts from zeros.
#[derive(Clone, Debug)]
pub struct Qwen4Cache<B: Backend> {
    pub(super) hybrid: HybridCache<B>,
    /// The attention layers' indexer keys, for a cache longer than [`Qwen4Config::dense_limit`]:
    /// a [`FixedCache`] of `[1, 1, max_len, indexer_dim]` F32 layers whose keys and values are
    /// two attention layers' (attention layer `a`'s is state `a`), so a pass writes and attends to
    /// them as to the keys.
    pub(super) index_keys: Option<FixedCache<B>>,
    /// How many of `index_keys`' tensors are attention layers' (an odd count leaves one spare).
    pub(super) index_layers: usize,
    /// Each attention layer's indexer group keys, with `index_keys`: `[1, 1, max_len / compress,
    /// indexer_dim]` F32, group `g`'s at row `g` ([`QsaIndexer::pool`]'s,
    /// `docs/guide/attention.md`). The pass that writes a group's last row writes the group
    /// whole; until then it holds a partial or stale key no query reads.
    pub(super) pooled: Vec<Tensor<B, 4>>,
    pub(super) ple: Option<Tensor<B, 4>>,
    /// The last held pass's updates ([`Qwen4::held_pass`]), which the states above do not have yet:
    /// each DeltaNet's (`[1, 1, held_rows, GatedDeltaNet::held_width]`), then the n-gram layer's
    /// convolution inputs (`[1, 1, held_rows, streams * hidden]`), F32. Empty without
    /// [`Qwen4::set_held_rows`].
    pub(super) held: Vec<Tensor<B, 4>>,
    /// With a guesser ([`Qwen4::set_guesser`]).
    pub(super) guessing: Option<Box<Guessing<B>>>,
}

/// What a guesser keeps between passes.
#[derive(Clone, Debug)]
pub(super) struct Guessing<B: Backend> {
    /// Its own keys and values, a row a position.
    pub(super) cache: Qwen4Cache<B>,
    /// The streams the last pass left (`[1, 1, held_rows, streams * hidden]`, F32): a pass of guesses'
    /// rows, or a chunk's last token's and a step's one row in each.
    pub(super) seen: Tensor<B, 4>,
}

impl<B: Backend> Qwen4Cache<B> {
    /// The model's own state, a guesser's apart: the hybrid cache's, the indexers' keys and group
    /// keys, the n-gram layer's convolution inputs, then the held updates.
    pub(super) fn own_state(&self) -> Vec<Tensor<B, 4>> {
        let mut state = self.hybrid.state();
        state.extend(self.index_keys.iter().flat_map(|c| c.state()));
        state.extend(self.pooled.iter().cloned());
        state.extend(self.ple.iter().cloned());
        state.extend(self.held.iter().cloned());
        state
    }

    fn set_own_state(&mut self, mut state: Vec<Tensor<B, 4>>) {
        let at = state.len().checked_sub(self.held.len());
        let held = state.split_off(at.expect("the held updates"));
        for (new, old) in held.into_iter().zip(&mut self.held) {
            assert_eq!(new.dims(), old.dims(), "the held updates' shape");
            *old = new;
        }
        if let Some(ple) = &mut self.ple {
            let new = state.pop().expect("the n-gram layer's state");
            assert_eq!(new.dims(), ple.dims(), "the n-gram state's shape");
            *ple = new;
        }
        let at = state
            .len()
            .checked_sub(self.pooled.len())
            .expect("the group keys");
        for (new, old) in state.split_off(at).into_iter().zip(&mut self.pooled) {
            assert_eq!(new.dims(), old.dims(), "the group keys' shape");
            *old = new;
        }
        if let Some(keys) = &mut self.index_keys {
            let n = 2 * keys.layers();
            let at = state.len().checked_sub(n).expect("the indexers' keys");
            keys.set_state(state.split_off(at));
        }
        self.hybrid.set_state(state);
    }
}

impl<B: Backend> FixedShapeCache<B> for Qwen4Cache<B> {
    fn max_len(&self) -> usize {
        self.hybrid.max_len()
    }

    /// The model's own state, then its guesser's keys and the streams it is to guess from.
    fn state(&self) -> Vec<Tensor<B, 4>> {
        let mut state = self.own_state();
        if let Some(g) = &self.guessing {
            state.extend(g.cache.state());
            state.push(g.seen.clone());
        }
        state
    }

    fn set_state(&mut self, mut state: Vec<Tensor<B, 4>>) {
        let own = self.own_state().len();
        if let Some(g) = &mut self.guessing {
            let seen = state.pop().expect("the streams a guess is made from");
            assert_eq!(seen.dims(), g.seen.dims(), "the guesser's streams' shape");
            g.seen = seen;
            g.cache.set_state(state.split_off(own));
        }
        self.set_own_state(state);
    }

    /// The DeltaNets' and the n-gram layer's. The indexers' keys and group keys hold a row a
    /// position and a group, and the held updates are no part of a sequence that has none pending
    /// ([`Qwen4::settle_held`]).
    fn running(&self) -> Vec<usize> {
        let mut running = self.hybrid.running();
        let ple = self.own_state().len() - self.held.len();
        running.extend(self.ple.iter().map(|_| ple - 1));
        running
    }

    /// The held updates and the streams a guess is made from.
    fn passing(&self) -> Vec<usize> {
        let own = self.own_state().len();
        let seen = self.guessing.iter().map(|_| self.state().len() - 1);
        (own - self.held.len()..own).chain(seen).collect()
    }
}

impl<B: Backend> Qwen4<B> {
    /// An empty [`Qwen4Cache`] for `max_len` positions: keys and values in `kv`, the rotary table
    /// and the DeltaNets' convolution inputs in F32 (the stream's), every other state F32.
    pub fn fixed_cache(&self, max_len: usize, kv: DType, device: &B::Device) -> Qwen4Cache<B> {
        let m = &self.config.mixer;
        let convs = self
            .layers
            .iter()
            .filter(|l| l.linear_attn.is_some())
            .map(|_| DType::F32);
        // Kept whole on each card of a tensor-parallel device: the attention runs replicated
        // there (only the routed experts are dealt, by expert), as Inkling's.
        let index_layers = self.layers.iter().filter(|l| l.indexer.is_some()).count();
        let selects = index_layers > 0 && max_len > self.config.dense_limit();
        let hybrid = HybridCache::new(
            m,
            self.span.clone(),
            convs,
            max_len,
            DType::F32,
            (kv, true),
            (selects && max_len >= self.blocks_from).then_some(self.config.indexer_compress),
            device,
        );
        let ple = self.layers.iter().find_map(|l| l.ple.as_ref()).map(|ple| {
            assert!(max_len >= ple.past(), "a cache of {max_len} positions");
            ple.state(1, device).unsqueeze_dim::<4>(1)
        });
        let index_keys = selects.then(|| {
            let layout = CacheLayout::for_heads(1, self.config.indexer_dim);
            FixedCache::zeros_whole_in(
                index_layers.div_ceil(2),
                layout,
                max_len,
                DType::F32,
                device,
            )
        });
        let c = self.config.indexer_compress;
        let pooled = match index_keys {
            Some(_) => {
                assert_eq!(
                    max_len % c,
                    0,
                    "a cache of {max_len} positions in groups of {c}"
                );
                let shape = [1, 1, max_len / c, self.config.indexer_dim];
                (0..index_layers)
                    .map(|_| Tensor::zeros(shape, (device, DType::F32)))
                    .collect()
            }
            None => Vec::new(),
        };
        let held = match self.held_rows {
            0 => Vec::new(),
            t => {
                let nets = self.layers.iter().filter(|l| l.linear_attn.is_some());
                let nets = nets.map(|_| GatedDeltaNet::<B>::held_width(m));
                nets.chain(ple.iter().map(|_| self.config.streams()))
                    .map(|w| Tensor::zeros([1, 1, t, w], (device, DType::F32)))
                    .collect()
            }
        };
        let guessing = self.guesser().map(|mtp| {
            let seen = [1, 1, self.held_rows, self.config.streams()];
            Box::new(Guessing {
                cache: mtp.layer().fixed_cache(max_len, kv, device),
                seen: Tensor::zeros(seen, (device, DType::F32)),
            })
        });
        Qwen4Cache {
            hybrid,
            index_keys,
            index_layers,
            pooled,
            ple,
            held,
            guessing,
        }
    }
}
