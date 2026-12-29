//! The two key/value caches: the growing [`KvCache`] and the fixed-shape [`LlamaCache`].

use burn::tensor::backend::Backend;
use burn::tensor::Tensor;

use super::layer::ActFn;
#[cfg(doc)]
use super::Llama;
use crate::generate::FixedShapeCache;
use crate::kv_cache::{FixedCache, FixedWrite};
use crate::rope::Rope;

/// One layer's keys and values, `[batch, kv_heads, max_len, head_dim]`, filled front to back.
pub(super) struct LayerCache<B: Backend> {
    pub(super) k: Tensor<B, 4>,
    pub(super) v: Tensor<B, 4>,
}

/// How a step puts its keys and values into a layer's cache, and which of them it attends to.
pub(super) enum Write<'a, B: Backend> {
    /// At positions `start..start + t`, known on the host; the query attends to positions
    /// `..start + t` (causally within the new ones).
    At(usize),
    /// Where a [`FixedCache`] step writes: positions given as tensors, so the step's shapes do not
    /// depend on them.
    Fixed {
        write: &'a FixedWrite<B>,
        /// `write`'s attention mask with each row repeated for the query heads folded into it
        /// (`[1, 1, groups t, max_len]`): made once a step.
        mask: Tensor<B, 4, burn::tensor::Bool>,
    },
}

/// A [`FixedCache`] and the rotary table its steps select their rows from: what
/// [`Llama::step_fixed`] and [`Llama::step_chunk`] read.
#[derive(Clone, Debug)]
pub struct LlamaCache<B: Backend> {
    pub(super) kv: FixedCache<B>,
    pub(super) rope: Rope<B>,
}

impl<B: Backend> LlamaCache<B> {
    pub fn max_len(&self) -> usize {
        self.kv.max_len()
    }

    /// Every layer's keys and values, in layer order: the state a traced step writes back.
    pub fn state(&self) -> Vec<Tensor<B, 4>> {
        self.kv.state()
    }

    /// Replace the state with what a step returned.
    pub fn set_state(&mut self, state: Vec<Tensor<B, 4>>) {
        self.kv.set_state(state)
    }

    pub fn kv(&self) -> &FixedCache<B> {
        &self.kv
    }

    /// The sequences the cache holds ([`Llama::fixed_batched_cache_as`]).
    pub fn batch(&self) -> usize {
        self.kv.batch()
    }
}

impl<B: Backend> FixedShapeCache<B> for LlamaCache<B> {
    fn max_len(&self) -> usize {
        self.kv.max_len()
    }
    fn state(&self) -> Vec<Tensor<B, 4>> {
        self.kv.state()
    }
    fn set_state(&mut self, state: Vec<Tensor<B, 4>>) {
        self.kv.set_state(state)
    }
    fn running(&self) -> Vec<usize> {
        Vec::new()
    }
}

/// The keys and values of every position a model has seen.
pub struct KvCache<B: Backend> {
    pub(super) layers: Vec<LayerCache<B>>,
    pub(super) len: usize,
    pub(super) max_len: usize,
    pub(super) act: Option<ActFn<B>>,
}

impl<B: Backend> KvCache<B> {
    /// Pass every named activation of the run through `act`.
    pub fn with_activations(mut self, act: ActFn<B>) -> Self {
        self.act = Some(act);
        self
    }

    /// Positions already cached.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}
