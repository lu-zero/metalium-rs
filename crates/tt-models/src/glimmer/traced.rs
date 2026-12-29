//! Muse Glimmer's chunks and steps captured once and replayed ([`Traced`]): a prompt prefilled a
//! chunk a replay into one staging cache, and a token of each of several sequences a step.

mod build;
mod plan;
mod slots;
mod steps;
mod texts;

use std::cell::{Cell, RefCell};

use burn::tensor::{DType, Int, Tensor, TensorData, TensorPrimitive};
use burn_tt::{OutputPayload, TtBackend, TtDevice, TtTensor};
use rayon::prelude::*;

use super::sharded::{ShardedCache, ShardedGlimmer};
use crate::generate::{
    check_sampler, choose_allowed, chunk_inputs, float, input, try_read, Choices, Chunk, Draws,
    GenerateError, Key, Sampler, TracedBackend,
};
use crate::parallel::StateTraces;
use crate::quant::Format;
use crate::saved::Host;
use crate::speculative::Rounds;
use steps::outputs;

pub use plan::Plan;
pub use steps::Pick;
pub use texts::TracedTexts;

/// How the model's products run on a card: the two phases that take all of a BFP8 weight and all of a
/// BF16 activation but its last bit (the model's README has the agreement it is held to).
pub const FIDELITY: burn_tt::Fidelity = burn_tt::Fidelity::HiFi2;

/// Traces over one cache, on one card or on each shard's.
type Set = StateTraces<Key>;

/// A pass's outputs and new state, by shard.
type Passed = (Vec<Vec<TtTensor>>, Vec<Vec<TtTensor>>);

/// Each card's part of the logits that `key`'s last replay in `set` left there, read back.
fn left_logits(set: &Set, key: Key) -> Result<Vec<Vec<f32>>, GenerateError> {
    let read = |t| {
        try_read(Tensor::<TtBackend, 2>::from_primitive(
            TensorPrimitive::Float(t),
        ))
    };
    let left = set.output_tensors(key, LOGITS)?;
    left.into_iter().map(read).collect()
}

/// A model's chunks over a staging cache of one sequence and its steps over a cache of
/// [`Plan::slots`], each captured once. With one slot the two are one cache.
pub struct Traced<'m, B: TracedBackend> {
    model: &'m ShardedGlimmer<B>,
    plan: Plan,
    devices: Vec<TtDevice>,
    _caches: Vec<ShardedCache<B>>,
    /// The staging cache's set, and the slots' where they are not one.
    sets: Vec<Set>,
    /// Beside slots of their own, the sliding layers' rings as each slot's prompt left them, `[card]`
    /// a tensor for each of [`Set::state`]'s in its order, a global layer's a token one: a reply's
    /// steps write round the slot's own rings, and what follows may share the prompt alone, not the
    /// reply.
    rings: Vec<Vec<TtTensor>>,
    /// The tokens of the prompt committed to each slot.
    prompts: Vec<std::cell::Cell<usize>>,
    /// What the staging cache holds, and what each slot does.
    staged: RefCell<Staged>,
    fed: RefCell<Vec<Vec<i32>>>,
    /// Earlier prompts in the host's memory ([`Self::keep_on_host`]).
    host: RefCell<Option<Host>>,
    /// The last pass, where it chose.
    chose: RefCell<Option<Chose>>,
    /// The rounds of slots that had a request, so far.
    rounds: Cell<Rounds>,
    /// [`Self::taken`].
    taken: Vec<(String, u64)>,
}

/// The staging cache's sequence: its tokens, and the position its rings were written up to, padding
/// and all.
#[derive(Default)]
struct Staged {
    tokens: Vec<i32>,
    written: usize,
}

/// A pass whose logits are on the cards until the next.
struct Chose {
    set: usize,
    key: Key,
    /// The position each of its rows fed: a slot's each for a step, as many a slot for a round, one for a
    /// chunk.
    positions: Vec<usize>,
}

fn ints<B: TracedBackend, const D: usize>(
    values: Vec<i32>,
    dims: [usize; D],
    device: &TtDevice,
) -> Tensor<B, D, Int> {
    Tensor::from_data(TensorData::new(values, dims), device)
}

/// The same ids on every card, and the trace inputs they are.
fn on_each<B: TracedBackend, const D: usize>(
    values: Vec<i32>,
    dims: [usize; D],
    devices: &[TtDevice],
) -> (Vec<Tensor<B, D, Int>>, Vec<TtTensor>) {
    let each: Vec<_> = devices
        .iter()
        .map(|d| ints(values.clone(), dims, d))
        .collect();
    let native = each.iter().map(input).collect();
    (each, native)
}

/// `[argument][card]` as `[card][argument]`.
fn by_card<const N: usize>(args: [Vec<TtTensor>; N]) -> Vec<Vec<TtTensor>> {
    let cards = args[0].len();
    (0..cards)
        .map(|c| args.iter().map(|a| a[c].clone()).collect())
        .collect()
}

fn native_state<B: TracedBackend>(state: Vec<Vec<Tensor<B, 4>>>) -> Vec<Vec<TtTensor>> {
    let native = |s: Vec<Tensor<B, 4>>| s.into_iter().map(float).collect();
    state.into_iter().map(native).collect()
}

impl<'m, B: TracedBackend> Traced<'m, B> {
    pub fn model(&self) -> &'m ShardedGlimmer<B> {
        self.model
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// The first card's GDDR bytes the caches took, then each trace, in the order they were made: a
    /// trace keeps its lists, its programs and the tensors its replays write.
    pub fn taken(&self) -> &[(String, u64)] {
        &self.taken
    }

    /// Of a lone card's traces, the bytes of [`Self::taken`] that are lists and that are programs.
    pub fn lists(&self) -> Result<Vec<(String, [u64; 2])>, GenerateError> {
        let mut all = Vec::new();
        for set in &self.sets {
            let Set::One(set) = set else { continue };
            for (key, units) in set.footprint()?.traces {
                let units = units.iter().flatten();
                let bytes = units.fold([0; 2], |[l, p], u| {
                    [l + u.gddr_bytes, p + u.program_store_bytes]
                });
                all.push((format!("{key:?}"), bytes));
            }
        }
        Ok(all)
    }

    pub fn devices(&self) -> &[TtDevice] {
        &self.devices
    }

    /// `tokens` (at most the largest chunk) written into the staging cache from `start` on, by the
    /// smallest chunk that holds them; with `last`, the token it chooses after them.
    pub fn chunk(
        &self,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError> {
        let mut picks = [last];
        let outs = self.run_chunk(tokens, start, outputs(&picks))?;
        if picks[0].is_none() {
            return Ok(None);
        }
        let (c, len) = self.plan.chunk_for(tokens.len(), start)?;
        let key = Key::Chunk { c, len };
        let next = self.choose(outs, &mut picks, (0, key))?[0];
        *self.chose.borrow_mut() = Some(Chose {
            set: 0,
            key,
            positions: vec![start + tokens.len() - 1],
        });
        Ok(Some(next))
    }

    /// Choose again after the token at `position`, only from those `allowed` ([`choose_allowed`]): one that
    /// the last pass fed, `slot`'s of a step or the last of a prompt, whose slot is not known before it is
    /// committed. Every row's logits are read back for one's.
    pub fn choose_again(
        &self,
        slot: usize,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        check_sampler(sampler)?;
        let chose = self.chose.borrow();
        let of = chose.as_ref().and_then(|of| {
            let rows = match of.key {
                Key::Chunk { .. } => 0..1,
                _ => {
                    let each = of.positions.len() / self.plan.slots;
                    slot * each..(slot + 1) * each
                }
            };
            let mut rows = rows.into_iter();
            let row = rows.find(|&r| of.positions.get(r) == Some(&position))?;
            Some((of, row))
        });
        let (of, row) = of.ok_or_else(|| {
            GenerateError::Refused(format!(
                "another choice after position {position} of slot {slot}"
            ))
        })?;
        let part = self.model.config().vocab / self.model.shards();
        let mut logits = Vec::with_capacity(self.model.config().vocab);
        for card in left_logits(&self.sets[of.set], of.key)? {
            if card.len() != of.positions.len() * part {
                return Err(GenerateError::Refused("a pass's logits".into()));
            }
            logits.extend_from_slice(&card[row * part..(row + 1) * part]);
        }
        choose_allowed(&mut logits, allowed, sampler, draws)
    }

    /// [`Self::chunk`] for its logits after `tokens`, the whole vocabulary's.
    pub fn chunk_logits(&self, tokens: &[i32], start: usize) -> Result<Vec<f32>, GenerateError> {
        let outs = self.run_chunk(tokens, start, &[LOGITS])?;
        Ok(self.rows(outs, 1)?.remove(0))
    }

    /// The cards' `wanted` outputs of the smallest chunk that holds `tokens`, run from `start`.
    fn run_chunk(
        &self,
        tokens: &[i32],
        start: usize,
        wanted: &[usize],
    ) -> Result<Vec<Vec<OutputPayload>>, GenerateError> {
        *self.chose.borrow_mut() = None;
        let (c, len) = self.plan.chunk_for(tokens.len(), start)?;
        let mut padded: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        padded.resize(c, 0);
        let chunk = Chunk {
            start,
            c,
            n: tokens.len(),
        };
        let inputs = chunk_inputs(padded, chunk);
        let mut staged = self.staged.borrow_mut();
        // What a prompt has read goes to the host as it is read on, a chunk at a time: at its end, all at
        // once, the copy of a long one would hold up every reply.
        if start == staged.tokens.len() {
            if let Some(host) = self.host.borrow_mut().as_mut() {
                host.begin(&staged.tokens, &self.sets[0].state());
            }
        }
        // Of a chunk that fails nothing says what it wrote.
        let mut before = std::mem::take(&mut *staged).tokens;
        let outs = self.sets[0].replay(Key::Chunk { c, len }, inputs, wanted)?;
        // Past a gap the rows are another sequence's.
        if start <= before.len() {
            before.truncate(start);
            before.extend_from_slice(tokens);
            staged.tokens = before;
        }
        staged.written = start + c;
        Ok(outs)
    }

    /// `n` rows of logits, each the cards' parts side by side ([`LOGITS`] alone read back).
    fn rows(
        &self,
        cards: Vec<Vec<OutputPayload>>,
        n: usize,
    ) -> Result<Vec<Vec<f32>>, GenerateError> {
        let part = self.part();
        let mut rows = vec![Vec::with_capacity(self.model.config().vocab); n];
        for outs in cards {
            match outs.first() {
                Some(OutputPayload::F32(v)) if v.len() == n * part => rows
                    .iter_mut()
                    .zip(v.chunks(part))
                    .for_each(|(row, v)| row.extend_from_slice(v)),
                _ => return Err(GenerateError::Refused("a pass's logits".into())),
            }
        }
        Ok(rows)
    }

    /// Each row's token by its pick, of what the cards' passes of `key` in set `i` left
    /// ([`Self::passed`]): the first largest where it has none.
    fn choose(
        &self,
        cards: Vec<Vec<OutputPayload>>,
        picks: &mut [Option<Pick<'_>>],
        (i, key): (usize, Key),
    ) -> Result<Vec<i32>, GenerateError> {
        let of = self.choices(cards, picks.len())?;
        self.choose_rows(of, (i, key), picks, |of, r, pick| match pick {
            Some((sampler, draws)) => of.choose(r, sampler, draws),
            None => Some(of.greedy[r]),
        })
    }

    /// `choose(of, i, pick)` for each pick, on the host's cores, and again with the logits that `key`'s
    /// replay in set `i` left on the cards for those it says `None` of: the short lists were not enough
    /// for them. Their draws are as they were before.
    fn choose_rows<T: Send>(
        &self,
        mut of: Choices,
        (i, key): (usize, Key),
        picks: &mut [Option<Pick<'_>>],
        choose: impl Fn(&Choices, usize, Option<(&Sampler, &mut Draws)>) -> Option<T> + Sync,
    ) -> Result<Vec<T>, GenerateError> {
        let ask = |of: &Choices, i: usize, pick: &mut Option<Pick<'_>>| {
            let before = pick.as_ref().map(|p| p.1.clone());
            let chosen = choose(of, i, pick.as_mut().map(|(s, d)| (*s, &mut **d)));
            if let (None, Some((_, draws)), Some(before)) = (&chosen, pick, before) {
                **draws = before;
            }
            chosen
        };
        let asked = picks.par_iter_mut().enumerate();
        let mut chosen: Vec<Option<T>> = asked.map(|(i, pick)| ask(&of, i, pick)).collect();
        if chosen.iter().any(Option::is_none) {
            of.logits = left_logits(&self.sets[i], key)?;
            for (i, (chosen, pick)) in chosen.iter_mut().zip(picks).enumerate() {
                if chosen.is_none() {
                    *chosen = ask(&of, i, pick);
                }
            }
        }
        let chosen: Option<Vec<T>> = chosen.into_iter().collect();
        chosen.ok_or_else(|| GenerateError::Refused("a choice from every logit".into()))
    }

    /// A card's part of the vocabulary.
    fn part(&self) -> usize {
        self.model.config().vocab / self.model.shards()
    }

    /// Each of `n` rows' first largest token over the cards' parts ([`BEST`]), and what else was read
    /// back after them to draw from ([`outputs`]): their short lists, or the parts of the logits.
    fn choices(&self, cards: Vec<Vec<OutputPayload>>, n: usize) -> Result<Choices, GenerateError> {
        let refused = |what: &str| GenerateError::Refused(format!("a pass's {what}"));
        let part = self.part();
        let mut best = vec![(0, f32::NEG_INFINITY); n];
        let mut of = Choices {
            rows: n,
            ..Default::default()
        };
        for (card, outs) in cards.into_iter().enumerate() {
            let mut outs = outs.into_iter();
            let (ids, values) = match (outs.next(), outs.next()) {
                (Some(OutputPayload::Bits(i)), Some(OutputPayload::F32(v)))
                    if i.len() == n && v.len() == n =>
                {
                    (i, v)
                }
                _ => return Err(refused("choices")),
            };
            for ((best, id), value) in best.iter_mut().zip(ids).zip(values) {
                // A tie is the lower token's, as `argmax` breaks it.
                if value > best.1 {
                    *best = ((card * part) as i32 + id as i32, value);
                }
            }
            match outs.next() {
                None => {}
                Some(OutputPayload::F32(v)) if v.len() == n * part => of.logits.push(v),
                Some(OutputPayload::F32(v)) if !v.is_empty() && v.len() % n == 0 => {
                    of.lists.push((card * part, v));
                }
                Some(_) => return Err(refused("logits")),
            }
        }
        of.greedy = best.into_iter().map(|b| b.0).collect();
        Ok(of)
    }
}

/// A pass's outputs on each card ([`Traced::passed`]).
const LOGITS: usize = 0;

const BEST: [usize; 2] = [1, 2];

const LISTS: usize = 3;

/// A round's tokens, each slot's last and its drafts.
const DRAFTED: usize = 4;

/// How a card holds the model: matrices in the format they were rounded for, BFP8 where they were
/// for none, a BF16 token table, BF16 activations into the products and BF16 keys and values; a chunk's
/// parts cross between the cards in BFP8.
pub fn card_storage<B: TracedBackend>() -> super::sharded::Storage<'static, B> {
    use burn_tt::storage::{from_source, BfpFormat, StorageFormat};
    super::sharded::Storage {
        matrix: &|s, format, d| {
            from_source(s, format.map_or(StorageFormat::Bfp8, Format::storage), d)
        },
        table: &|s, d| super::sharded::f32s(&*s, d).cast(DType::BF16),
        operand: DType::BF16,
        parts: Some(BfpFormat::Bfp8),
        kv: DType::BF16,
    }
}

#[cfg(test)]
mod tests;
