//! Tokens after a prompt, for one sequence: steps, rounds of guesses, and whole generations.

use std::time::Instant;

use burn_tt::{InputPayload, OutputPayload};

use super::decoder::ShardedDecoder;
#[cfg(doc)]
use super::decoder::StagedDecoder;
use super::stage::{one, Pass};
use super::{Entered, TracedPipeline};
use crate::generate::{
    check_request, check_sampler, choose_on_host, logits, token, Choices, Draws, GenerateError,
    Generation, Key, Sampler, Tokens, TracedBackend,
};
use crate::speculative::accept;

/// `sampler`'s token from one row's logits read back: a model that guesses chooses every token so
/// ([`choose_on_host`]), since a round has up to a choice a row, each a pass of its own on the card
/// (~10 ms at 248,320 tokens), and one read brings them all.
pub(super) fn on_host(
    out: Vec<OutputPayload>,
    sampler: &Sampler,
    draws: &mut Draws,
) -> Result<i32, GenerateError> {
    Ok(choose_on_host(&[&logits(out)?], sampler, draws.uniform()) as i32)
}

impl<'m, B: TracedBackend, M: ShardedDecoder<B>> TracedPipeline<'m, M, B> {
    /// One token at `position`, every earlier one already fed: the logits after it.
    pub fn decode(&self, token: i32, position: usize) -> Result<Vec<f32>, GenerateError> {
        logits(self.step(token, position, &[0])?)
    }

    /// [`Self::decode`]'s greedy token, chosen on the card.
    pub fn decode_token(&self, fed: i32, position: usize) -> Result<i32, GenerateError> {
        token(self.step(fed, position, &[1])?)
    }

    /// [`Self::decode_token`] choosing by `sampler` ([`Self::prefill_token_with`]). A model that
    /// guesses ([`StagedDecoder::guesses`]) runs a round instead of a step where the cache has room for
    /// one, and the tokens it chose beyond this one are the next calls': the same tokens from the same
    /// draws as a step each, up to what a pass of several rows rounds otherwise than one of one.
    pub fn decode_token_with(
        &self,
        fed: i32,
        position: usize,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        check_sampler(sampler)?;
        if self.guesses() > 0 {
            if let Some(next) = self.sequences[0].already_chosen(fed, position) {
                return Ok(next);
            }
            if let Some(chosen) = self.round(fed, position, sampler, draws)? {
                let next = chosen[0];
                *self.sequences[0].ahead.borrow_mut() = Some((position + 1, chosen));
                return Ok(next);
            }
        }
        if !sampler.draws() {
            return self.decode_token(fed, position);
        }
        if self.guesses() > 0 {
            return on_host(self.step(fed, position, &[0])?, sampler, draws);
        }
        self.step(fed, position, &[])?;
        self.choose(0, Key::Step(self.shapes.step_len(position)), sampler, draws)
    }

    /// A round: the guesses after `fed`, the token at `position`, then `fed` and they through the
    /// stages at once, and `sampler`'s token after each up to the first that is not the guess: at least
    /// one, the last of them not fed yet. `None` where the cache has no room for one, or the last pass
    /// left nothing to guess from.
    fn round(
        &self,
        fed: i32,
        position: usize,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<Option<Vec<i32>>, GenerateError> {
        let Some(tokens) = self.guess(0, fed, position)? else {
            return Ok(None);
        };
        let out = self.pass(&tokens, position, usize::from(!sampler.draws()))?;
        self.chosen(0, &tokens, out, sampler, draws).map(Some)
    }

    /// `fed`, the token at `position` in `lane`, and the guesses after it, made from the rows the last
    /// pass left and the token after each. `None` as [`Self::round`]'s.
    pub(super) fn guess(
        &self,
        lane: usize,
        fed: i32,
        position: usize,
    ) -> Result<Option<Vec<i32>>, GenerateError> {
        let t = self.guesses() + 1;
        let sequence = &self.sequences[lane];
        let Some((start, rows)) = sequence.seen.get().filter(|_| t > 1) else {
            return Ok(None);
        };
        let last = match position.checked_sub(start + 1) {
            Some(last) if last < rows && position + t <= self.shapes.max_len => last,
            _ => return Ok(None),
        };
        let t0 = Instant::now();
        let mut chosen: Vec<u32> = {
            let mut history = sequence.history.lock().unwrap();
            if history.len() < position {
                return Err(GenerateError::Refused(format!(
                    "a round at position {position} after {} tokens",
                    history.len()
                )));
            }
            history.truncate(position);
            history[start + 1..].iter().map(|&x| x as u32).collect()
        };
        chosen.push(fed as u32);
        chosen.resize(t, 0);
        let inputs = vec![Some(InputPayload::Bits(chosen)), one(start), one(last)];
        let which: Vec<usize> = (0..t - 1).collect();
        let key = Key::Guess(self.shapes.step_len(position + t - 1));
        let mut passes = self.idle();
        passes[self.stages.len() - 1] = Some((lane, key, inputs, true));
        let out = self.slot(passes, &which, t0)?;
        let mut tokens = vec![fed];
        for guess in out.expect("the guesses") {
            tokens.push(token(vec![guess])?);
        }
        Ok(Some(tokens))
    }

    /// The choices of a round of `tokens` in `lane` from what its last stage gave (every row's logits
    /// where `sampler` draws, else its greedy tokens), a draw each as a step's, until one is not the
    /// guess.
    pub(super) fn chosen(
        &self,
        lane: usize,
        tokens: &[i32],
        out: Vec<OutputPayload>,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<Vec<i32>, GenerateError> {
        let t = tokens.len();
        let (greedy, logits) = match sampler.draws() {
            true => (Vec::new(), vec![logits(out)?]),
            false => match out.into_iter().next() {
                Some(OutputPayload::Bits(v)) if v.len() == t => {
                    (v.into_iter().map(|x| x as i32).collect(), Vec::new())
                }
                _ => return Err(GenerateError::Refused(format!("not a round's {t} choices"))),
            },
        };
        let of = Choices {
            greedy,
            logits,
            rows: t,
            ..Default::default()
        };
        let next = accept(&tokens[1..], |row| {
            let token = of.choose(row, sampler, draws);
            token.expect("a round that draws reads its logits")
        });
        let mut history = self.sequences[lane].history.lock().unwrap();
        history.extend(&tokens[..next.len()]);
        if t > 1 {
            self.rounds.set(self.rounds.get().and(next.len()));
        }
        Ok(next)
    }

    /// The logits after each of `tokens` (one more than [`Self::guesses`]) from `position` in one pass,
    /// a row each: a round of tokens given, not guessed. The caller keeps as many as the next call's
    /// position says. Dev-facing: what a gate holds a round to.
    #[doc(hidden)]
    pub fn round_logits(
        &self,
        tokens: &[i32],
        position: usize,
    ) -> Result<Vec<Vec<f32>>, GenerateError> {
        let t = self.guesses() + 1;
        let history = self.sequences[0].history.lock().unwrap().len();
        if t == 1 || tokens.len() != t || position == 0 || position > history {
            return Err(GenerateError::Refused(format!(
                "a round of {} tokens at position {position} of {history}: this model's take {t}",
                tokens.len()
            )));
        }
        if position + t > self.shapes.max_len {
            return Err(GenerateError::Capacity {
                needed: position + t,
                max_len: self.shapes.max_len,
            });
        }
        self.sequences[0].history.lock().unwrap().truncate(position);
        let all = logits(self.pass(tokens, position, 0)?)?;
        self.sequences[0].history.lock().unwrap().extend(tokens);
        let vocab = all.len() / t;
        Ok(all.chunks(vocab).map(<[f32]>::to_vec).collect())
    }

    /// `tokens` from `position` through the stages at once, the tokens of the round before it that are
    /// kept settled first; the last stage's output `which`: 0 its logits, 1 its greedy tokens.
    fn pass(
        &self,
        tokens: &[i32],
        position: usize,
        which: usize,
    ) -> Result<Vec<OutputPayload>, GenerateError> {
        let t0 = Instant::now();
        let (entered, first) = self.enter(0, tokens.to_vec(), position)?;
        self.through(&entered, first, &[which], t0)
    }

    /// The pass that `entered` through every stage in turn, the first running `first`: the last one's
    /// outputs `which`.
    pub(super) fn through(
        &self,
        entered: &Entered,
        first: Pass,
        which: &[usize],
        mut began: Instant,
    ) -> Result<Vec<OutputPayload>, GenerateError> {
        let mut first = Some(first);
        let mut out = None;
        for s in 0..self.stages.len() {
            let mut passes = self.idle();
            passes[s] = Some(first.take().unwrap_or_else(|| self.later(entered, s)));
            out = self.slot(passes, which, began)?;
            began = Instant::now();
        }
        self.arrive(entered);
        out.ok_or_else(|| GenerateError::Refused("a pass without the last stage's output".into()))
    }

    /// No stage's pass.
    fn idle(&self) -> Vec<Option<Pass>> {
        self.stages.iter().map(|_| None).collect()
    }

    /// What the first stage runs of a round of `tokens` in `lane` from `position` ([`Self::pass`]), or
    /// of a step of one. Until the last stage has run ([`Self::arrive`]) nothing is known of the
    /// caches; an error leaves it so.
    pub(super) fn enter(
        &self,
        lane: usize,
        tokens: Vec<i32>,
        position: usize,
    ) -> Result<(Entered, Pass), GenerateError> {
        let sequence = &self.sequences[lane];
        let kept = match tokens.len() {
            1 => {
                self.settle(lane, position)?;
                None
            }
            _ => Some(sequence.kept_before(position, self.guesses() + 1)?),
        };
        for stage in &self.stages {
            stage.lanes[lane].leave();
        }
        let ids = tokens.iter().map(|&x| x as u32).collect();
        let mut first = vec![Some(InputPayload::Bits(ids)), one(position)];
        first.extend(kept.map(one));
        let model = self.stages[0].model;
        if model.host_rows() > 0 {
            let mut history = sequence.history.lock().unwrap();
            if history.len() < position {
                return Err(GenerateError::Refused(format!(
                    "a pass at position {position} after {} tokens: the host's rows need every \
                     earlier token",
                    history.len()
                )));
            }
            history.truncate(position);
            let rows = model.host_input(&history, &tokens, tokens.len());
            first.extend(rows.map(|r| Some(InputPayload::F32(r))));
        }
        sequence.leave();
        let entered = Entered {
            lane,
            tokens,
            position,
            kept,
        };
        let key = self.key_of(&entered);
        Ok((entered, (lane, key, first, self.stages.len() == 1)))
    }

    /// What stage `s`, not the first, runs of the pass that `entered`.
    pub(super) fn later(&self, entered: &Entered, s: usize) -> Pass {
        let mut inputs = vec![None, one(entered.position)];
        inputs.extend(entered.kept.map(one));
        let last = s + 1 == self.stages.len();
        (entered.lane, self.key_of(entered), inputs, last)
    }

    /// Every stage has run the pass that `entered`.
    pub(super) fn arrive(&self, entered: &Entered) {
        let (sequence, at) = (&self.sequences[entered.lane], entered.position);
        sequence.pending.set(entered.kept.map(|_| at));
        sequence.seen.set(Some((at, entered.tokens.len())));
        sequence.chose.set(Some(self.key_of(entered)));
    }

    fn key_of(&self, entered: &Entered) -> Key {
        let len = |rows: usize| self.shapes.step_len(entered.position + rows - 1);
        match entered.kept {
            Some(_) => Key::Round(len(entered.tokens.len())),
            None => Key::Step(len(1)),
        }
    }

    /// Before a step at `position` in `lane`: the pending round's tokens before it settled on every card.
    fn settle(&self, lane: usize, position: usize) -> Result<(), GenerateError> {
        let sequence = &self.sequences[lane];
        let kept = sequence.kept_before(position, self.guesses() + 1)?;
        if sequence.pending.take().is_some() {
            for stage in &self.stages {
                let kept = vec![InputPayload::Bits(vec![kept as u32])];
                stage.lanes[lane].set.replay(Key::Settle, kept, &[])?;
            }
        }
        Ok(())
    }

    /// `steps` greedy tokens after `prompt` with every prediction's logits, as
    /// [`crate::generate::TracedGenerator::generate`].
    pub fn generate(&self, prompt: &[i32], steps: usize) -> Result<Generation, GenerateError> {
        check_request(prompt, steps, self.shapes.max_len)?;
        let mut out = Generation::new(steps);
        out.step_with(|| self.prefill(prompt))?;
        out.decode(steps, |token, step| self.decode(token, prompt.len() + step))?;
        Ok(out)
    }

    /// `steps` greedy tokens after `prompt`, only the tokens read back.
    pub fn generate_tokens(&self, prompt: &[i32], steps: usize) -> Result<Tokens, GenerateError> {
        check_request(prompt, steps, self.shapes.max_len)?;
        let mut out = Tokens {
            times: Vec::with_capacity(steps),
            readback: Vec::with_capacity(steps),
            tokens: Vec::with_capacity(steps),
        };
        let mut next = 0;
        for step in 0..steps {
            let (t0, r0) = (Instant::now(), burn_tt::profile::readback_took());
            next = match step {
                0 => self.prefill_token(prompt)?,
                _ => self.decode_token(next, prompt.len() + step - 1)?,
            };
            out.times.push(t0.elapsed());
            out.readback.push(burn_tt::profile::readback_took() - r0);
            out.tokens.push(next);
        }
        Ok(out)
    }
}
