//! [`TracedTexts`]: whole texts read by one trace while the matrices under it change.

use burn::tensor::{Tensor, TensorPrimitive};
use burn_tt::InputPayload;

use super::super::sharded::{Reads, ShardedCache, ShardedGlimmer, Weights};
use super::{by_card, card_storage, native_state, on_each, Set, LOGITS};
use crate::generate::{clear_unprotected_programs, float, GenerateError, Key, TracedBackend};

/// [`Reads`] as one trace: texts of one length, and matrices changed in the buffers it reads. Each is
/// held in BFP8, whatever it was rounded for: BFP8 has every value of BFP4 and of BFP2, and one buffer
/// takes them all.
pub struct TracedTexts<'m, B: TracedBackend> {
    model: &'m ShardedGlimmer<B>,
    _cache: ShardedCache<B>,
    set: Set,
    key: Key,
    rows: Vec<u32>,
}

impl<'m, B: TracedBackend> TracedTexts<'m, B> {
    /// For texts of `tokens` tokens and the logits after `rows` of each. Every matrix of `model` is in
    /// BFP8.
    pub fn new(
        model: &'m ShardedGlimmer<B>,
        tokens: usize,
        rows: &[usize],
    ) -> Result<Self, GenerateError> {
        let devices = model.devices();
        let key = Key::Chunk {
            c: tokens,
            len: tokens,
        };
        let on = |values: Vec<usize>| {
            let n = values.len();
            on_each::<B, 1>(values.iter().map(|&v| v as i32).collect(), [n], &devices)
        };
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            let (ids, t) = on_each::<B, 2>(vec![0; tokens], [1, tokens], &devices);
            let (start, s) = on(vec![0]);
            let (last, l) = on(rows.to_vec());
            // Once untraced first, as `Traced::build` does and why.
            let warm = model.cache(tokens, 1, tokens);
            for y in model.chunk(&ids, &start, &last, tokens, &warm).0 {
                let _ = y.into_data();
            }
            drop(warm);
            let cache = model.cache(tokens, 1, tokens);
            cache.upload_tables();
            let mut set = Set::new(&devices, native_state(cache.state().to_vec()))?;
            devices.iter().try_for_each(clear_unprotected_programs)?;
            set.capture(key, &by_card([t, s, l]), || {
                let (y, state) = model.chunk(&ids, &start, &last, tokens, &cache);
                let outs = y.into_iter().map(|y| vec![float(y)]);
                (outs.collect(), native_state(state))
            })?;
            Ok(Self {
                model,
                _cache: cache,
                set,
                key,
                rows: rows.iter().map(|&r| r as u32).collect(),
            })
        })
    }
}

impl<B: TracedBackend> Reads<B> for TracedTexts<'_, B> {
    fn model(&self) -> &ShardedGlimmer<B> {
        self.model
    }

    fn read(&mut self, text: &[i32]) -> Result<Vec<Tensor<B, 2>>, GenerateError> {
        let inputs = [
            text.iter().map(|&t| t as u32).collect(),
            vec![0],
            self.rows.clone(),
        ];
        self.set
            .replay(self.key, inputs.map(InputPayload::Bits).into(), &[])?;
        let left = self.set.output_tensors(self.key, LOGITS)?.into_iter();
        let logits =
            left.map(|t| Tensor::from_primitive(TensorPrimitive::Float(B::from_native(t))));
        Ok(logits.collect())
    }

    fn hold(&mut self, l: usize, name: &str, weights: &dyn Weights) -> Result<(), GenerateError> {
        let storage = super::super::sharded::Storage {
            matrix: &|s, _, d| {
                burn_tt::storage::from_source(s, burn_tt::storage::StorageFormat::Bfp8, d)
            },
            ..card_storage()
        };
        let new = self.model.matrix(l, name, weights, &storage);
        for (held, new) in self.model.held(l, name).into_iter().zip(new) {
            burn_tt::overwrite(&float(held), &float(new))?;
        }
        Ok(())
    }
}
