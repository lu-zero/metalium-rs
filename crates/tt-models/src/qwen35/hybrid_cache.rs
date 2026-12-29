//! [`HybridCache`]: the fixed-shape state of a model whose layers are attention and DeltaNets.

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};

use super::config::Qwen35Config;
use super::fixed::At;
use super::layer::{FixedAt, Padding};
use crate::generate::FixedShapeCache;
use crate::kv_cache::{CacheLayout, FixedCache};
use crate::rope::Rope;

/// Qwen3.5's state for fixed-shape steps ([`crate::generate::FixedShapeDecoder`]): a
/// [`FixedCache`] of the full-attention layers' keys and values, each DeltaNet's convolution
/// inputs (`[1, 1, conv_kernel - 1, conv_dim]`) and recurrent state (`[1, v_heads, k_dim, v_dim]`,
/// F32), and the rotary table the steps select their rows from.
///
/// Unlike keys and values, a recurrent state cannot be overwritten later, so a chunk's padding rows
/// must leave it as the prompt's last token did: their decay is 1 and their write strength 0, and
/// the carried convolution inputs are the ones that end at the prompt's last token ([`Padding`]).
/// A chunk from position 0 starts from zeros whatever the state held, as a prompt does.
#[derive(Clone, Debug)]
pub struct HybridCache<B: Backend> {
    /// The full-attention layers' keys and values, in layer order (`None` without any).
    pub(super) kv: Option<FixedCache<B>>,
    /// `[conv0, s0, conv1, s1, ...]`, in the DeltaNets' layer order.
    recurrent: Vec<Tensor<B, 4>>,
    pub(super) rope: Rope<B>,
    /// `0..max_len`: a chunk's rows, compared with its last.
    positions: Tensor<B, 1, Int>,
    pub(super) max_len: usize,
}

impl<B: Backend> HybridCache<B> {
    /// An empty cache for `max_len` positions of a model shaped as `cfg`, its DeltaNets'
    /// convolution inputs in `convs`' dtypes (one a DeltaNet, in layer order): keys and values in
    /// `kv` (laid out as [`CacheLayout::for_heads`] says), the rotary table in `dtype`, the
    /// recurrent states in F32. With `whole`, the keys and values are kept whole on every card of
    /// a tensor-parallel device ([`FixedCache::zeros_whole_in`]: a model whose attention such a
    /// device runs replicated), else placed by heads ([`FixedCache::zeros_in`]). `layers` are the
    /// layers the cache serves, all of the model's or a pipeline stage's. With `blocks`, attention
    /// past some length chooses its keys by blocks of that many positions, and the cache is laid by
    /// them where it can be ([`CacheLayout::for_chosen_blocks`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        cfg: &Qwen35Config,
        layers: std::ops::Range<usize>,
        convs: impl Iterator<Item = DType>,
        max_len: usize,
        dtype: DType,
        (kv, whole): (DType, bool),
        blocks: Option<usize>,
        device: &B::Device,
    ) -> Self {
        let full = layers.filter(|&i| cfg.is_full(i)).count();
        assert!(max_len >= cfg.conv_kernel, "a cache of {max_len} positions");
        let layout = match blocks {
            Some(block) => CacheLayout::for_chosen_blocks(cfg.kv_heads, cfg.head_dim, block),
            None => CacheLayout::for_heads(cfg.kv_heads, cfg.head_dim),
        };
        let kv = (full > 0).then(|| match whole {
            true => FixedCache::zeros_whole_in(full, layout, max_len, kv, device),
            false => FixedCache::zeros_in(full, layout, max_len, kv, device),
        });
        let recurrent = convs
            .flat_map(|conv| {
                [
                    Tensor::zeros([1, 1, cfg.conv_kernel - 1, cfg.conv_dim()], (device, conv)),
                    Tensor::zeros(
                        [1, cfg.linear_v_heads, cfg.linear_k_dim, cfg.linear_v_dim],
                        (device, DType::F32),
                    ),
                ]
            })
            .collect();
        HybridCache {
            kv,
            recurrent,
            rope: Rope::table(max_len, cfg.rotary_dim, cfg.rope_theta, dtype, device),
            positions: Tensor::arange(0..max_len as i64, device),
            max_len,
        }
    }

    /// What every layer of a fixed-shape pass of `t` rows at `at`, attending to the first `len`
    /// positions, shares ([`FixedAt`]): where an attention layer writes and what it attends to,
    /// the rotary rows, and a chunk's padding. And the DeltaNets' states it starts from: zeros for
    /// a chunk from position 0, whatever the cache held. Without `masked` the write has no mask over
    /// the cache ([`FixedCache::step_write_rows`]): its layers choose what they read.
    pub(crate) fn fixed_at(
        &self,
        cfg: &Qwen35Config,
        at: &At<B>,
        t: usize,
        len: usize,
        masked: bool,
    ) -> (FixedAt<B>, Vec<Tensor<B, 4>>) {
        let rows = || self.positions.clone().narrow(0, 0, t);
        // Each token's position, where its keys and values go, and what each query attends to.
        // The mask is a row a position, `[1, 1, t, len]`: what the online attention reads, and what
        // QSA's skip is or-ed into; the composition repeats it over the groups itself
        // (`GatedAttention::forward_fixed`).
        let (own, attend) = match at {
            At::Step(position) => (
                position.clone(),
                self.kv.as_ref().map(|kv| match masked {
                    true => kv.step_write_within(position.clone(), len),
                    false => kv.step_write_rows(position.clone(), len),
                }),
            ),
            At::Chunk { start, .. } | At::Held { start } => match &self.kv {
                Some(kv) => {
                    let (write, own) = match masked {
                        true => kv.chunk_write_within(start.clone(), t, len),
                        false => kv.chunk_write_rows(start.clone(), t, len),
                    };
                    (own, Some(write))
                }
                None => (start.clone().expand([t]) + rows(), None),
            },
        };
        // A padding row's rotary row is clamped into the table (its keys land past the prompt and
        // are overwritten before anything reads them).
        let rope = self.rope.at(own.clamp_max(self.max_len as i64 - 1));

        let mut recurrent = self.recurrent.clone();
        let padding = match at {
            At::Step(_) | At::Held { .. } => None,
            At::Chunk { start, last, mask } => {
                // A prompt's first chunk starts from zeros, whatever the state held.
                let fresh = start.clone().equal_elem(0).reshape([1, 1, 1, 1]);
                for s in &mut recurrent {
                    let shape = s.dims();
                    *s = s.clone().mask_fill(fresh.clone().expand(shape), 0.0);
                }
                mask.then(|| self.padding_after(cfg, last, t))
            }
        };
        let at_all = FixedAt {
            attend,
            rope,
            padding,
        };

        (at_all, recurrent)
    }

    /// The rows of `t` after row `last` (`[1]`; -1: all of them) as padding.
    pub(crate) fn padding_after(
        &self,
        cfg: &Qwen35Config,
        last: &Tensor<B, 1, Int>,
        t: usize,
    ) -> Padding<B> {
        let rows = self.positions.clone().narrow(0, 0, t);
        Padding {
            rows: rows
                .greater(last.clone().expand([t]))
                .reshape([1, t, 1])
                .expand([1, t, cfg.linear_v_heads]),
            conv_rows: crate::short_conv::carry(&self.positions, last, cfg.conv_kernel - 1),
        }
    }

    /// The rotary table every position's rows are selected from.
    pub(crate) fn rope(&self) -> &Rope<B> {
        &self.rope
    }

    /// `0..max_len`, as indices.
    pub(crate) fn positions(&self) -> &Tensor<B, 1, Int> {
        &self.positions
    }

    pub fn kv(&self) -> Option<&FixedCache<B>> {
        self.kv.as_ref()
    }

    /// The DeltaNets' convolution inputs and recurrent states, `[conv0, s0, conv1, s1, ...]`.
    pub fn recurrent(&self) -> &[Tensor<B, 4>] {
        &self.recurrent
    }

    fn kv_tensors(&self) -> usize {
        self.kv.as_ref().map_or(0, |kv| 2 * kv.layers())
    }
}

impl<B: Backend> FixedShapeCache<B> for HybridCache<B> {
    fn max_len(&self) -> usize {
        self.max_len
    }

    /// The keys and values, `[k0, v0, ...]` of the attention layers, then
    /// [`HybridCache::recurrent`].
    fn state(&self) -> Vec<Tensor<B, 4>> {
        let mut state = self.kv.as_ref().map_or_else(Vec::new, |kv| kv.state());
        state.extend(self.recurrent.iter().cloned());
        state
    }

    fn set_state(&mut self, mut state: Vec<Tensor<B, 4>>) {
        let recurrent = state.split_off(self.kv_tensors());
        assert_eq!(
            recurrent.len(),
            self.recurrent.len(),
            "a state tensor a layer side"
        );
        for (new, old) in recurrent.iter().zip(&self.recurrent) {
            assert_eq!(new.dims(), old.dims(), "the recurrent state's shape");
        }
        self.recurrent = recurrent;
        if let Some(kv) = &mut self.kv {
            kv.set_state(state);
        }
    }

    /// The DeltaNets'.
    fn running(&self) -> Vec<usize> {
        let at = self.kv_tensors();
        (at..at + self.recurrent.len()).collect()
    }
}
