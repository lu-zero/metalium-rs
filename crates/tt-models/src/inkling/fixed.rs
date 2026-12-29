//! Fixed-shape steps and chunks over an [`InklingCache`], which a trace captures.

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};

use super::attention::{KvSlot, RelativeIndex};
use super::conv::Convs;
use super::moe::section;
use super::Inkling;
use crate::generate::{FixedShapeCache, FixedShapeDecoder};
use crate::kv_cache::{CacheLayout, FixedCache, FixedWrite};

// ---------------------------------------------------------------------------------------------
// Fixed-shape steps: what a trace captures.

/// Inkling's state for fixed-shape steps ([`FixedShapeDecoder`]): a [`FixedCache`] of every
/// slot's keys and values (a visit a layer of it), and every slot's four convolution states
/// (`[1, 1, kernel - 1, channels]`: key, value, after the attention, after the MoE).
#[derive(Clone, Debug)]
pub struct InklingCache<B: Backend> {
    kv: FixedCache<B>,
    /// `[k0, v0, attn0, mlp0, k1, ...]` by slot.
    convs: Vec<Tensor<B, 4>>,
    /// `0..max_len`: a chunk's rows, compared with its last.
    positions: Tensor<B, 1, Int>,
    max_len: usize,
}

impl<B: Backend> InklingCache<B> {
    pub fn kv(&self) -> &FixedCache<B> {
        &self.kv
    }
}

impl<B: Backend> FixedShapeCache<B> for InklingCache<B> {
    fn max_len(&self) -> usize {
        self.max_len
    }

    /// The keys and values, `[k0, v0, ...]` by slot, then the convolution states.
    fn state(&self) -> Vec<Tensor<B, 4>> {
        let mut state = self.kv.state();
        state.extend(self.convs.iter().cloned());
        state
    }

    fn set_state(&mut self, mut state: Vec<Tensor<B, 4>>) {
        let convs = state.split_off(2 * self.kv.layers());
        assert_eq!(
            convs.len(),
            self.convs.len(),
            "four convolution states a slot"
        );
        self.convs = convs;
        self.kv.set_state(state);
    }

    /// The convolutions'.
    fn running(&self) -> Vec<usize> {
        let at = 2 * self.kv.layers();
        (at..at + self.convs.len()).collect()
    }
}

/// A slot's keys and values in a [`FixedCache`]: the step's written where it writes, every attended
/// position's read.
struct FixedSlot<'a, B: Backend> {
    write: &'a FixedWrite<B>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
}

impl<B: Backend> KvSlot<B> for FixedSlot<'_, B> {
    fn store(&mut self, k: Tensor<B, 4>, v: Tensor<B, 4>) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let dtype = self.k.dtype();
        self.k = self.write.write(self.k.clone(), k.cast(dtype));
        self.v = self.write.write(self.v.clone(), v.cast(dtype));
        (
            self.write.attended(self.k.clone()),
            self.write.attended(self.v.clone()),
        )
    }
}

impl<B: Backend> Inkling<B> {
    /// An empty [`InklingCache`] of `max_len` positions, keys and values in `kv`.
    pub fn cache(&self, max_len: usize, kv: DType, device: &B::Device) -> InklingCache<B> {
        let cfg = &self.config;
        assert!(max_len >= cfg.conv_kernel, "a cache of {max_len} positions");
        let past = cfg.conv_kernel - 1;
        let kvw = cfg.kv_heads * cfg.head_dim;
        let convs = (0..cfg.slots())
            .flat_map(|_| {
                [kvw, kvw, cfg.hidden, cfg.hidden]
                    .map(|c| Tensor::zeros([1, 1, past, c], (device, DType::F32)))
            })
            .collect();
        InklingCache {
            // Whole on each card of a tensor-parallel device: its attention, with a bias and sinks,
            // runs replicated there, not by head (`docs/guide/multi-card.md`).
            kv: FixedCache::zeros_whole_in(
                cfg.slots(),
                CacheLayout::for_heads(cfg.kv_heads, cfg.head_dim),
                max_len,
                kv,
                device,
            ),
            convs,
            positions: Tensor::arange(0..max_len as i64, device),
            max_len,
        }
    }

    /// [`FixedShapeDecoder::chunk`], its convolution states zeroed at a prompt's start when
    /// `fresh` (else continued: [`FixedShapeDecoder::chunk_continued_with`]).
    fn fixed_chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &InklingCache<B>,
        fresh: bool,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let [_, c] = tokens.dims();
        let (write, own) = cache.kv.chunk_write_within(start.clone(), c, len);
        // The convolutions carry the inputs that end at the prompt's last token: rows
        // `last + 1 ..= last + kernel - 1` of `[state, chunk]`.
        let past = self.config.conv_kernel - 1;
        let carry = crate::short_conv::carry(&cache.positions, &last, past);
        let x = {
            let _s = section::<B>(&tokens.device(), "embed");
            self.embed(tokens)
        };
        self.fixed(
            x,
            own,
            &write,
            len,
            cache,
            FixedAt::Chunk {
                carry,
                fresh: fresh.then_some(start),
                last,
            },
        )
    }

    /// One fixed-shape pass: the embedded `x` (`[1, t, hidden]`) at `own` positions (`[t]`), its
    /// keys and values written by `write`. A prompt chunk carries the convolution inputs from
    /// `carry`, zeroes them at `fresh`, and reads its logits from row `last`; a decode step does
    /// none of that. The new state is returned beside the logits.
    fn fixed(
        &self,
        x: Tensor<B, 3>,
        own: Tensor<B, 1, Int>,
        write: &FixedWrite<B>,
        len: usize,
        cache: &InklingCache<B>,
        at: FixedAt<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let cfg = &self.config;
        let [_, t, hidden] = x.dims();
        let below_floor = cache.max_len <= cfg.log_floor;
        // A chunk of whole tiles starts on a tile (`generate::schedule`).
        let rel = RelativeIndex::new(cfg, own, len, below_floor, true);
        let kv = cache.kv.state();
        let mut convs: Vec<Convs<B>> = cache
            .convs
            .chunks(4)
            .map(|c| {
                let flat = |s: &Tensor<B, 4>| {
                    let [_, _, p, w] = s.dims();
                    let s = match &at {
                        // A prompt's first chunk starts from zeros, whatever the state held;
                        // a continued chunk keeps it (the prompt started apart: `fresh_state`).
                        FixedAt::Chunk {
                            fresh: Some(fresh), ..
                        } => {
                            let zero = fresh.clone().equal_elem(0).reshape([1, 1, 1, 1]);
                            s.clone().mask_fill(zero.expand([1, 1, p, w]), 0.0)
                        }
                        FixedAt::Chunk { fresh: None, .. } | FixedAt::Step => s.clone(),
                    };
                    s.reshape([1, p, w])
                };
                Convs {
                    k: flat(&c[0]),
                    v: flat(&c[1]),
                    attn: flat(&c[2]),
                    mlp: flat(&c[3]),
                }
            })
            .collect();
        let mut slots: Vec<FixedSlot<'_, B>> = kv
            .chunks(2)
            .map(|kv| FixedSlot {
                write,
                k: kv[0].clone(),
                v: kv[1].clone(),
            })
            .collect();
        let out = {
            let mut boxed: Vec<Box<dyn KvSlot<B> + '_>> = slots
                .iter_mut()
                .map(|s| Box::new(SlotRef(s)) as Box<dyn KvSlot<B> + '_>)
                .collect();
            let carry = match &at {
                FixedAt::Chunk { carry, .. } => Some(carry),
                FixedAt::Step => None,
            };
            self.decode(x, &mut boxed, &mut convs, carry, &rel)
        };
        let row = match &at {
            FixedAt::Step => out.reshape([1, hidden]),
            FixedAt::Chunk { last, .. } => out
                .reshape([t, hidden])
                .select(0, last.clone())
                .reshape([1, hidden]),
        };
        let mut state = Vec::with_capacity(2 * slots.len() + 4 * convs.len());
        for s in slots {
            state.push(s.k);
            state.push(s.v);
        }
        for c in convs {
            for s in [c.k, c.v, c.attn, c.mlp] {
                let [_, p, w] = s.dims();
                state.push(s.reshape([1, 1, p, w]));
            }
        }
        let _s = section::<B>(&row.device(), "head");
        (self.head(row), state)
    }
}

/// Where a fixed-shape pass's tokens are. The three tensors a chunk needs used
/// to be three `Option`s that were always all present or all absent.
enum FixedAt<B: Backend> {
    /// One token at its own position.
    Step,
    /// A chunk: carry the convolution inputs ending at the prompt's last token
    /// (`carry`), zero the states at its first chunk (`fresh`, its start; `None` for a
    /// chunk that continues the state, the prompt started apart), read logits from row
    /// `last`.
    Chunk {
        carry: crate::short_conv::Carry<B>,
        fresh: Option<Tensor<B, 1, Int>>,
        last: Tensor<B, 1, Int>,
    },
}

/// A borrowed [`FixedSlot`].
struct SlotRef<'a, 'b, B: Backend>(&'a mut FixedSlot<'b, B>);

impl<B: Backend> KvSlot<B> for SlotRef<'_, '_, B> {
    fn store(&mut self, k: Tensor<B, 4>, v: Tensor<B, 4>) -> (Tensor<B, 4>, Tensor<B, 4>) {
        self.0.store(k, v)
    }
}

impl<B: Backend> FixedShapeDecoder<B> for Inkling<B> {
    type Cache = InklingCache<B>;

    fn numerics(&self) -> Option<burn_tt::Numerics> {
        self.numerics
    }

    /// All that is skipped as no parameter. A model of random weights keeps none.
    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        (!self.files.is_empty()).then(|| burn_tt::snapshot::Identity {
            model: format!(
                "Inkling {:?} {:?} {} {}",
                self.config,
                self.numerics,
                self.embed_parts.len(),
                self.bank.is_some()
            ),
            files: self.files.clone(),
        })
    }

    /// A cache whose keys and values are in the contract's dtype: BF16 under the performance
    /// contract, F32 otherwise.
    fn new_cache(&self, max_len: usize, device: &B::Device) -> InklingCache<B> {
        let kv = match self.numerics {
            Some(burn_tt::Numerics::Performance) => DType::BF16,
            _ => DType::F32,
        };
        self.cache(max_len, kv, device)
    }

    /// Past `attention_sinks::FLASH_PAST` positions, `attention_sinks::FLASH_BLOCK`: its
    /// flash-style attention's whole blocks.
    fn length_block(&self, len: usize) -> usize {
        if len > crate::attention_sinks::FLASH_PAST {
            crate::attention_sinks::FLASH_BLOCK
        } else {
            1
        }
    }

    fn chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &InklingCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.fixed_chunk(tokens, start, last, len, cache, true)
    }

    /// The convolution states are zeroed apart, once a prompt ([`Self::fresh_state`]), not by a
    /// mask in every chunk (48 slot visits x 4 states): the 56-token prefill -5.5% on two cards
    /// (`docs/learnings/performance-log.md`).
    fn has_fresh_state(&self) -> bool {
        true
    }

    fn fresh_state(&self, cache: &InklingCache<B>) -> Vec<Tensor<B, 4>> {
        let mut state = cache.kv.state();
        state.extend(cache.convs.iter().map(|s| s.zeros_like()));
        state
    }

    fn chunk_continued_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &InklingCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        assert!(rows.is_none(), "Inkling takes no host rows");
        self.fixed_chunk(tokens, start, last, len, cache, false)
    }

    fn step(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &InklingCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let write = cache.kv.step_write_within(position.clone(), len);
        let x = self.embed(token);
        self.fixed(x, position, &write, len, cache, FixedAt::Step)
    }
}
