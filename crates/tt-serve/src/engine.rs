//! What the server's engine is given and answers with ([`Job`], [`Event`]), and a generator of one
//! sequence ([`Decoder`]) as the scheduler of [`crate::slots`] drives it: a decoder of one slot
//! ([`OneSlot`]).

use std::sync::atomic::AtomicUsize;
use std::sync::{mpsc, Arc};

use tokio::sync::mpsc::UnboundedSender;
use tt_models::generate::TracedGenerator;
use tt_models::generate::{FixedShapeDecoder, GenerateError, Sampler, TracedBackend};
use tt_models::pipeline::{Prompted, ShardedDecoder, TracedPipeline};

use crate::grammar::Rules;
use crate::slots::{self, IsLost, Pick, Policy, SlotDecoder};

/// A generator of one sequence at a time: a traced one, or a test's stand-in.
pub trait Decoder {
    /// Positions the cache holds: a prompt and its reply together fit in them.
    fn max_len(&self) -> usize;
    /// [`SlotDecoder::chunk_rows`].
    fn chunk_rows(&self) -> usize;
    /// [`SlotDecoder::turn_rows`].
    fn turn_rows(&self) -> usize {
        self.chunk_rows()
    }
    /// The furthest position a prompt can be read on from, its first `common` tokens the last
    /// prompt's: a multiple of [`Self::chunk_rows`], at most `common`. 0, the default, is always right.
    fn resumes(&self, common: usize) -> usize {
        let _ = common;
        0
    }
    /// [`SlotDecoder::recalls`].
    fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        let _ = (prompt, common);
        0
    }
    /// [`SlotDecoder::recall`]: [`Self::resumes`] is then of `prompt`.
    fn recall(&self, prompt: &[i32], common: usize) -> Result<usize, GenerateError> {
        let _ = (prompt, common);
        Ok(0)
    }
    /// Keep earlier prompts, as many as fit in `bytes` of each card: the positions there is room for
    /// (`TracedGenerator::keep_sequences`).
    fn keep_sequences(&self, bytes: u64) -> Result<usize, GenerateError> {
        let _ = bytes;
        Ok(0)
    }
    /// Read a prompt's `tokens` from position `start` on: 0, where [`Self::resumes`] said, or where
    /// the call before ended. With `last`, they are the prompt's last, and the token after them is
    /// chosen and returned.
    fn read(
        &self,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError>;
    /// [`SlotDecoder::chunk_while`].
    fn read_while(
        &self,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        let _ = go_on;
        self.read(tokens, start, last).map(Prompted::All)
    }
    /// Feed `token` at `position` and choose the token after it.
    fn next(&self, token: i32, position: usize, pick: Pick<'_>) -> Result<i32, GenerateError>;
    /// [`SlotDecoder::choose_again`].
    fn choose_again(
        &self,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        pick: Pick<'_>,
    ) -> Result<i32, GenerateError> {
        let _ = (position, allowed, pick);
        Err(slots::no_second_choice())
    }
    /// Sampled picks replay their captured choices, or run them eagerly
    /// (`TracedGenerator::set_sampler_capture`): a gate's comparison of the two. Nothing for a
    /// decoder that captures nothing.
    fn set_sampler_capture(&self, on: bool) {
        let _ = on;
    }
    /// `steps` greedy tokens after `prompt` by the generator's own loop
    /// (`TracedGenerator::generate_tokens`, which the model gates hold to HuggingFace): the
    /// oracle a gate checks the engine's replies against. `None` for a decoder that has none.
    fn reference_greedy(
        &self,
        prompt: &[i32],
        steps: usize,
    ) -> Option<Result<Vec<i32>, GenerateError>> {
        let _ = (prompt, steps);
        None
    }
}

impl<M: FixedShapeDecoder<B>, B: TracedBackend> Decoder for TracedGenerator<'_, M, B> {
    fn max_len(&self) -> usize {
        TracedGenerator::max_len(self)
    }

    fn chunk_rows(&self) -> usize {
        self.shapes().largest_chunk()
    }

    fn turn_rows(&self) -> usize {
        // A chunk's host rows are made while the chunk before it runs, within one call.
        match self.model().host_rows() {
            0 => self.chunk_rows(),
            _ => usize::MAX,
        }
    }

    fn resumes(&self, common: usize) -> usize {
        TracedGenerator::resumes(self, common)
    }

    fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        TracedGenerator::recalls(self, prompt, common)
    }

    fn recall(&self, prompt: &[i32], common: usize) -> Result<usize, GenerateError> {
        TracedGenerator::recall(self, prompt, common)
    }

    fn keep_sequences(&self, bytes: u64) -> Result<usize, GenerateError> {
        TracedGenerator::keep_sequences(self, bytes)
    }

    fn read(
        &self,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError> {
        self.prefill_on(tokens, start, last.map(|p| (p.sampler, p.draws)))
    }

    fn next(&self, token: i32, position: usize, pick: Pick<'_>) -> Result<i32, GenerateError> {
        self.decode_token_with(token, position, pick.sampler, pick.draws)
    }

    fn choose_again(
        &self,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        pick: Pick<'_>,
    ) -> Result<i32, GenerateError> {
        TracedGenerator::choose_again(self, position, allowed, pick.sampler, pick.draws)
    }

    fn set_sampler_capture(&self, on: bool) {
        TracedGenerator::set_sampler_capture(self, on);
    }

    fn reference_greedy(
        &self,
        prompt: &[i32],
        steps: usize,
    ) -> Option<Result<Vec<i32>, GenerateError>> {
        // The server's generators are built by `TracedGenerator::new`: their own sampler is greedy.
        Some(self.generate_tokens(prompt, steps).map(|t| t.tokens))
    }
}

/// A model's layers in two stages, one on each of two cards (Qwen4).
impl<B: TracedBackend, M: ShardedDecoder<B>> Decoder for TracedPipeline<'_, M, B> {
    fn max_len(&self) -> usize {
        TracedPipeline::max_len(self)
    }

    fn chunk_rows(&self) -> usize {
        self.shapes().largest_chunk()
    }

    fn turn_rows(&self) -> usize {
        // The chunks of one call overlap on the two cards.
        usize::MAX
    }

    fn resumes(&self, common: usize) -> usize {
        TracedPipeline::resumes(self, common)
    }

    fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        TracedPipeline::recalls(self, prompt, common)
    }

    fn recall(&self, prompt: &[i32], common: usize) -> Result<usize, GenerateError> {
        TracedPipeline::recall(self, prompt, common)
    }

    fn keep_sequences(&self, bytes: u64) -> Result<usize, GenerateError> {
        TracedPipeline::keep_sequences(self, bytes)
    }

    fn read(
        &self,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError> {
        self.prefill_on(tokens, start, last.map(|p| (p.sampler, p.draws)))
    }

    fn next(&self, token: i32, position: usize, pick: Pick<'_>) -> Result<i32, GenerateError> {
        self.decode_token_with(token, position, pick.sampler, pick.draws)
    }

    fn read_while(
        &self,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        let pick = last.map(|p| (p.sampler, p.draws));
        self.prefill_while(0, tokens, start, pick, go_on)
    }

    fn choose_again(
        &self,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        pick: Pick<'_>,
    ) -> Result<i32, GenerateError> {
        TracedPipeline::choose_again(self, 0, position, allowed, pick.sampler, pick.draws)
    }

    fn set_sampler_capture(&self, on: bool) {
        TracedPipeline::set_sampler_capture(self, on);
    }

    fn reference_greedy(
        &self,
        prompt: &[i32],
        steps: usize,
    ) -> Option<Result<Vec<i32>, GenerateError>> {
        Some(self.generate_tokens(prompt, steps).map(|t| t.tokens))
    }
}

/// A [`Decoder`] as a decoder of one slot, whose cache is the staging cache too.
pub struct OneSlot<'d, D: ?Sized>(pub &'d D);

impl<D: Decoder + ?Sized> SlotDecoder for OneSlot<'_, D> {
    fn slots(&self) -> usize {
        1
    }

    fn max_len(&self) -> usize {
        self.0.max_len()
    }

    fn chunk_rows(&self) -> usize {
        self.0.chunk_rows()
    }

    fn turn_rows(&self, _decoding: bool) -> usize {
        self.0.turn_rows()
    }

    fn resumes(&self, _held: usize, common: usize) -> usize {
        self.0.resumes(common)
    }

    fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        self.0.recalls(prompt, common)
    }

    fn recall(
        &self,
        _staging: usize,
        prompt: &[i32],
        common: usize,
    ) -> Result<usize, GenerateError> {
        self.0.recall(prompt, common)
    }

    fn chunk(
        &self,
        _staging: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError> {
        self.0.read(tokens, start, last)
    }

    fn chunk_while(
        &self,
        _staging: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        self.0.read_while(tokens, start, last, go_on)
    }

    fn commit(&self, _staging: usize, _slot: usize, _len: usize) -> Result<(), GenerateError> {
        Ok(())
    }

    fn choose_again(
        &self,
        _slot: usize,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        pick: Pick<'_>,
    ) -> Result<i32, GenerateError> {
        self.0.choose_again(position, allowed, pick)
    }

    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        let [Some(pick)] = picks else {
            return Err(GenerateError::Refused("a step of no sequence".into()));
        };
        let pick = Pick {
            sampler: pick.sampler,
            draws: &mut *pick.draws,
        };
        Ok(vec![vec![self.0.next(tokens[0], positions[0], pick)?]])
    }
}

/// A layer pipeline of several slots (`TracedPipeline::with_slots`), two of them in it at once.
pub struct Overlapped<'p, 'm, M: ShardedDecoder<B>, B: TracedBackend>(
    pub &'p TracedPipeline<'m, M, B>,
);

/// The chunks of a prompt read in one turn beside replies: together they overlap on the two cards, all
/// but the first's and the last's halves, and a reply waits for them all.
const TURN_CHUNKS: usize = 4;

impl<B: TracedBackend, M: ShardedDecoder<B>> SlotDecoder for Overlapped<'_, '_, M, B> {
    fn slots(&self) -> usize {
        self.0.slots()
    }

    fn max_len(&self) -> usize {
        self.0.max_len()
    }

    fn chunk_rows(&self) -> usize {
        self.0.shapes().largest_chunk()
    }

    fn turn_rows(&self, decoding: bool) -> usize {
        match decoding {
            true => TURN_CHUNKS * self.chunk_rows(),
            false => usize::MAX,
        }
    }

    fn in_place(&self) -> bool {
        true
    }

    fn resumes_slot(&self, slot: usize, _held: usize, common: usize) -> usize {
        self.0.resumes_slot(slot, common)
    }

    fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        self.0.recalls(prompt, common)
    }

    fn recall(&self, slot: usize, prompt: &[i32], common: usize) -> Result<usize, GenerateError> {
        self.0.recall_slot(slot, prompt, common)
    }

    fn chunk(
        &self,
        slot: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError> {
        self.0
            .prefill_slot(slot, tokens, start, last.map(|p| (p.sampler, p.draws)))
    }

    fn chunk_while(
        &self,
        slot: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        let pick = last.map(|p| (p.sampler, p.draws));
        self.0.prefill_while(slot, tokens, start, pick, go_on)
    }

    fn commit(&self, _staging: usize, _slot: usize, _len: usize) -> Result<(), GenerateError> {
        Ok(())
    }

    fn choose_again(
        &self,
        slot: usize,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        pick: Pick<'_>,
    ) -> Result<i32, GenerateError> {
        self.0
            .choose_again(slot, position, allowed, pick.sampler, pick.draws)
    }

    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        let fed: Vec<_> = tokens
            .iter()
            .copied()
            .zip(positions.iter().copied())
            .collect();
        // An idle slot is fed nothing: what it holds stays as it is.
        let fed: Vec<_> = fed
            .iter()
            .zip(&*picks)
            .map(|(&f, p)| p.is_some().then_some(f))
            .collect();
        let mut picks: Vec<_> = picks
            .iter_mut()
            .map(|p| p.as_mut().map(|p| (p.sampler, &mut *p.draws)))
            .collect();
        self.0.step_slots(&fed, &mut picks)
    }
}

/// Serve `jobs` on `decoder`, one at a time in the order they come, until every sender is gone.
pub fn run<D: Decoder + ?Sized>(
    decoder: &D,
    jobs: mpsc::Receiver<Job>,
    is_lost: IsLost<'_>,
) -> Result<(), String> {
    slots::run(&OneSlot(decoder), jobs, Policy::default(), is_lost)
}

/// Why a reply ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// An end id: OpenAI's `stop`.
    Stop,
    /// `max_tokens`, or the cache's last position: OpenAI's `length`.
    Length,
}

/// What the engine sends about a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// The next token of the reply (an end id is not sent).
    Token(u32),
    /// The reply's end.
    End(Finish),
    /// The card refused or failed the request; nothing follows.
    Failed(String),
}

/// One request.
pub struct Job {
    pub prompt: Vec<u32>,
    /// The most tokens the reply takes; fewer where the cache ends first.
    pub max_tokens: usize,
    pub sampler: Sampler,
    /// Ids that end the reply.
    pub stops: Vec<u32>,
    /// What the reply is held to, where it has tools; of a decoder that can
    /// [choose again](SlotDecoder::choose_again).
    pub rules: Option<Rules>,
    /// Told, before the first event, how many of the prompt's tokens did not have to be read: those of an
    /// earlier one that it goes on from.
    pub cached: Arc<AtomicUsize>,
    pub events: UnboundedSender<Event>,
}

/// The tokens a reply after a prompt of `prompt` tokens can take in a cache of `max_len`
/// positions: the prompt's positions, and one for each token fed back (the last is not).
pub fn room(prompt: usize, max_len: usize) -> usize {
    (max_len + 1).saturating_sub(prompt)
}

/// How many tokens `job`'s reply may take in a cache of `max_len` positions, or why it is refused.
pub(crate) fn budget(job: &Job, max_len: usize) -> Result<usize, String> {
    let n = job.prompt.len();
    if n == 0 {
        return Err("an empty prompt".into());
    }
    match job.max_tokens.min(room(n, max_len)) {
        0 if job.max_tokens == 0 => Err("max_tokens is 0".into()),
        0 => Err(format!(
            "a prompt of {n} tokens: the model's context holds {max_len} positions"
        )),
        budget => Ok(budget),
    }
}

#[cfg(test)]
mod tests;
