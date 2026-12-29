//! Eager decoding over a state that grows ([`State`]).

use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor};

use super::attention::{KvSlot, RelativeIndex};
#[cfg(doc)]
use super::config::InklingConfig;
use super::conv::Convs;
use super::Inkling;
use crate::generate::{eager, EagerDecoder, Generation};
use crate::llama::Precision;

// ---------------------------------------------------------------------------------------------
// Eager decoding: a state that grows.

/// A visit's keys and values, grown by concatenation.
#[derive(Clone)]
struct Grown<B: Backend> {
    k: Option<Tensor<B, 4>>,
    v: Option<Tensor<B, 4>>,
}

impl<B: Backend> KvSlot<B> for Grown<B> {
    fn store(&mut self, k: Tensor<B, 4>, v: Tensor<B, 4>) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let grow = |old: &Option<Tensor<B, 4>>, new: Tensor<B, 4>| match old {
            None => new,
            Some(old) => Tensor::cat(vec![old.clone(), new], 2),
        };
        let k = grow(&self.k, k);
        let v = grow(&self.v, v);
        self.k = Some(k.clone());
        self.v = Some(v.clone());
        (k, v)
    }
}

/// The state of one sequence for eager decoding: each slot's keys, values and convolution states.
/// A clone is a snapshot to return to (speculative decoding's rollback): the tensors are shared,
/// never written in place.
#[derive(Clone)]
pub struct State<B: Backend> {
    kv: Vec<Grown<B>>,
    convs: Vec<Convs<B>>,
    len: usize,
}

impl<B: Backend> State<B> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<B: Backend> Inkling<B> {
    pub fn state(&self, device: &B::Device) -> State<B> {
        let n = self.config.slots();
        State {
            kv: (0..n).map(|_| Grown { k: None, v: None }).collect(),
            convs: (0..n).map(|_| Convs::zeros(&self.config, device)).collect(),
            len: 0,
        }
    }

    /// The final hidden states `[1, t, hidden]` of `tokens` (`[1, t]`), appended to `state`.
    pub fn hidden(&self, tokens: Tensor<B, 2, Int>, state: &mut State<B>) -> Tensor<B, 3> {
        let [_, t] = tokens.dims();
        let device = tokens.device();
        let start = state.len;
        let len = start + t;
        let positions = Tensor::<B, 1, Int>::arange(start as i64..len as i64, &device);
        let at = RelativeIndex::new(
            &self.config,
            positions,
            len,
            len <= self.config.log_floor,
            start % 32 == 0,
        );
        let x = self.embed(tokens);
        let mut kv: Vec<Box<dyn KvSlot<B> + '_>> = state
            .kv
            .iter_mut()
            .map(|g| Box::new(GrownRef(g)) as Box<dyn KvSlot<B> + '_>)
            .collect();
        let out = self.decode(x, &mut kv, &mut state.convs, None, &at);
        state.len = len;
        out
    }

    /// [`Self::hidden`] with the target features a draft reads: `[1, t, taps, hidden]`, one row a
    /// tap, each the residual stream entering that visit (an index of [`InklingConfig::visits`]),
    /// or, for the index one past the last visit, the final normed state the head reads.
    pub fn hidden_with_taps(
        &self,
        tokens: Tensor<B, 2, Int>,
        state: &mut State<B>,
        taps: &[usize],
    ) -> (Tensor<B, 3>, Tensor<B, 4>) {
        let [_, t] = tokens.dims();
        let visits = self.config.visits().len();
        assert!(
            taps.windows(2).all(|w| w[0] < w[1]) && taps.iter().all(|&i| i <= visits),
            "taps must be increasing visit indices up to {visits}, got {taps:?}"
        );
        let device = tokens.device();
        let start = state.len;
        let len = start + t;
        let positions = Tensor::<B, 1, Int>::arange(start as i64..len as i64, &device);
        let at = RelativeIndex::new(
            &self.config,
            positions,
            len,
            len <= self.config.log_floor,
            start % 32 == 0,
        );
        let x = self.embed(tokens);
        let mut kv: Vec<Box<dyn KvSlot<B> + '_>> = state
            .kv
            .iter_mut()
            .map(|g| Box::new(GrownRef(g)) as Box<dyn KvSlot<B> + '_>)
            .collect();
        let mut rows = Vec::new();
        let out = self.decode_tapped(x, &mut kv, &mut state.convs, None, &at, taps, &mut rows);
        state.len = len;
        if taps.last() == Some(&visits) {
            rows.push(out.clone());
        }
        let h = self.config.hidden;
        let rows = rows.into_iter().map(|r| r.reshape([1, t, 1, h])).collect();
        (out, Tensor::cat(rows, 2))
    }

    /// The logits `[t, unpadded_vocab]` at every one of `tokens` (`[1, t]`), appended to `state`: a
    /// teacher-forced reference in one pass.
    pub fn logits_all(&self, tokens: Tensor<B, 2, Int>, state: &mut State<B>) -> Tensor<B, 2> {
        let [_, t] = tokens.dims();
        let h = self.config.hidden;
        let x = self.hidden(tokens, state);
        self.head(x.reshape([t, h]))
    }

    /// The soft-capped logits `[t, unpadded_vocab]` of final hidden rows `[1, t, hidden]`
    /// ([`Self::hidden`]'s).
    pub fn logits_of(&self, hidden: Tensor<B, 3>) -> Tensor<B, 2> {
        let [_, t, h] = hidden.dims();
        self.head(hidden.reshape([t, h]))
    }

    /// The logits `[1, unpadded_vocab]` after the last of `tokens` (`[1, t]`), appended to `state`.
    pub fn forward(&self, tokens: Tensor<B, 2, Int>, state: &mut State<B>) -> Tensor<B, 2> {
        let [_, t] = tokens.dims();
        let h = self.config.hidden;
        let x = self.hidden(tokens, state);
        self.head(x.narrow(1, t - 1, 1).reshape([1, h]))
    }
}

/// A borrowed [`Grown`].
struct GrownRef<'a, B: Backend>(&'a mut Grown<B>);

impl<B: Backend> KvSlot<B> for GrownRef<'_, B> {
    fn store(&mut self, k: Tensor<B, 4>, v: Tensor<B, 4>) -> (Tensor<B, 4>, Tensor<B, 4>) {
        self.0.store(k, v)
    }
}

impl<B: Backend> EagerDecoder<B> for Inkling<B> {
    fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        _precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let mut state = self.state(device);
        eager(prompt, steps, None, device, |ids| {
            self.forward(ids, &mut state)
        })
    }

    fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        _precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let mut state = self.state(device);
        eager(prompt, 0, Some(continuation), device, |ids| {
            self.forward(ids, &mut state)
        })
    }
}
