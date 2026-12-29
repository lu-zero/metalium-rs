//! Tokens after a prompt: one at a time, chosen or chosen again, in rounds, and whole generations.

use std::time::Instant;

use burn_tt::{InputPayload, OutputPayload};

use super::super::decoder::FixedShapeDecoder;
#[cfg(doc)]
use super::super::fixed::generate_fixed;
#[cfg(doc)]
use super::super::sampler::choose;
use super::super::sampler::{check_sampler, choose_among, Draws, Sampler};
use super::super::shapes::check_request;
#[cfg(doc)]
use super::super::shapes::Shapes;
use super::super::trace_io::{logits, token, TracedBackend};
use super::super::{GenerateError, Generation, Tokens};
use super::{Key, TracedGenerator};

impl<'m, B: TracedBackend, M: FixedShapeDecoder<B>> TracedGenerator<'m, M, B> {
    /// Replay `trace` with `inputs` and choose its next token on the card: greedy, its own
    /// token output; a sampler, [`choose`] run on the card over its logits where it left them,
    /// with the draw `u`. Only the token is read back. Every trace outputs both its logits and
    /// its greedy token, so any `sampler` chooses from any trace.
    pub(super) fn pick(
        &self,
        trace: &burn_tt::TracedInference,
        inputs: Vec<InputPayload>,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        if !sampler.draws() {
            return token(trace.run_outputs(inputs, &[1])?.outputs);
        }
        trace.run_outputs(inputs, &[])?;
        let of = std::ptr::from_ref(trace) as usize;
        let left = (of, trace.output_tensor(0)?);
        self.choices.choose(left, sampler, draws)
    }

    /// Feed `prompt` from position 0 and return the token the sampler chooses after its last,
    /// on the card (a sampler's noise read from `draws`): only the token is read back.
    pub fn prefill_token(&self, prompt: &[i32], draws: &mut Draws) -> Result<i32, GenerateError> {
        self.prefill_token_with(prompt, &self.sampler, draws)
    }

    /// [`Self::prefill_token`] choosing by `sampler` rather than the generator's own: a request's
    /// sampling (a server's per-request temperature, top-k, top-p), its choice captured after the
    /// trace at its first sampled pick ([`Self::set_sampler_capture`]).
    pub fn prefill_token_with(
        &self,
        prompt: &[i32],
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        let picked = self.prefill_on(prompt, 0, Some((sampler, draws)))?;
        Ok(picked.expect("a prompt has a chunk"))
    }

    /// One token at `position`: the next token the sampler chooses, on the card (`u` its draw),
    /// from the step attending to the fewest positions that include it. Only the token is read
    /// back.
    pub fn decode_token(
        &self,
        token_in: i32,
        position: usize,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        self.decode_token_with(token_in, position, &self.sampler, draws)
    }

    /// [`Self::decode_token`] choosing by `sampler` rather than the generator's own
    /// ([`Self::prefill_token_with`]).
    pub fn decode_token_with(
        &self,
        token_in: i32,
        position: usize,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        check_sampler(sampler)?;
        if position >= self.shapes.max_len {
            return Err(GenerateError::Capacity {
                needed: position + 1,
                max_len: self.shapes.max_len,
            });
        }
        let len = self.shapes.step_len(position);
        let trace = self.step_trace(len)?;
        let fixed = self.step_payloads(token_in, position)?;
        self.chose.set(None);
        let next = self.pick(trace, fixed, sampler, draws)?;
        self.chose.set(Some((Key::Step(len), position)));
        Ok(next)
    }

    /// Choose again after the token at `position`, the last that was fed, only from those `allowed`
    /// ([`choose_among`]).
    pub fn choose_again(
        &self,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        check_sampler(sampler)?;
        let chose = self.chose.get().filter(|&(_, at)| at == position);
        let trace = chose.and_then(|(key, _)| match key {
            Key::Chunk { .. } => self.sets[self.prefill].get(key),
            _ => self.sets[0].get(key),
        });
        let trace = trace.ok_or_else(|| {
            GenerateError::Refused(format!("another choice after position {position}"))
        })?;
        choose_among(trace.output_tensor(0)?, [0, 1], allowed, sampler, draws)
    }

    /// The tokens a [`Self::round`] takes, 0 where the model has none.
    pub fn round_tokens(&self) -> usize {
        self.model.held_rows()
    }

    /// Feed `tokens` ([`Self::round_tokens`] of them: the last token chosen, then guesses at those
    /// after it) from `position` on and return the greedy choice after each. Those from the first
    /// wrong guess on are the caller's to refuse, by feeding what follows from an earlier position:
    /// the next round's or step's `position` says how many of these were kept.
    pub fn round(&self, tokens: &[i32], position: usize) -> Result<Vec<i32>, GenerateError> {
        let out = self.run_round(tokens, position, 1)?;
        match out.into_iter().next() {
            Some(OutputPayload::Bits(v)) if v.len() == tokens.len() => {
                Ok(v.into_iter().map(|t| t as i32).collect())
            }
            other => Err(GenerateError::Refused(format!(
                "a round's {} choices came back as {other:?}",
                tokens.len()
            ))),
        }
    }

    /// [`Self::round`]'s logits, a row of the vocabulary a token.
    pub fn round_logits(
        &self,
        tokens: &[i32],
        position: usize,
    ) -> Result<Vec<Vec<f32>>, GenerateError> {
        let all = logits(self.run_round(tokens, position, 0)?)?;
        let row = all.len() / tokens.len();
        Ok(all.chunks(row).map(<[f32]>::to_vec).collect())
    }

    /// A round's output `which`: 0 its logits, 1 its choices.
    fn run_round(
        &self,
        tokens: &[i32],
        position: usize,
        which: usize,
    ) -> Result<Vec<OutputPayload>, GenerateError> {
        let t = self.model.held_rows();
        if t == 0 || tokens.len() != t || position == 0 {
            return Err(GenerateError::Refused(format!(
                "a round of {} tokens at position {position}: this model's take {t}, after a prompt",
                tokens.len()
            )));
        }
        if position + t > self.shapes.max_len {
            return Err(GenerateError::Capacity {
                needed: position + t,
                max_len: self.shapes.max_len,
            });
        }
        let len = self.shapes.step_len(position + t - 1);
        let trace = self.sets[0]
            .get(Key::Round(len))
            .ok_or_else(|| GenerateError::Refused(format!("no round attending to {len}")))?;
        let kept = self.kept_before(position)?;
        self.catch_up(0, len)?;
        let mut inputs = self.payloads(tokens, position)?;
        inputs.insert(2, InputPayload::Bits(vec![kept as u32]));
        // Until the round has run, what is pending is not known; an error leaves it so.
        self.pending.set(None);
        let out = trace.run_outputs(inputs, &[which])?.outputs;
        self.pending.set(Some(position));
        Ok(out)
    }

    /// How many of the last round's tokens lie before `position`: 0 with none pending.
    fn kept_before(&self, position: usize) -> Result<usize, GenerateError> {
        let Some(start) = self.pending.get() else {
            return Ok(0);
        };
        let kept = position.checked_sub(start);
        kept.filter(|&k| k <= self.model.held_rows())
            .ok_or_else(|| {
                GenerateError::Refused(format!(
                    "tokens at position {position} after a round of {} from {start}",
                    self.model.held_rows()
                ))
            })
    }

    /// Before a step at `position`: the last round's tokens before it settled.
    pub(super) fn settle(&self, position: usize) -> Result<(), GenerateError> {
        let kept = self.kept_before(position)?;
        if self.pending.take().is_some() {
            let trace = self.sets[0].get(Key::Settle);
            let trace = trace.expect("a model with rounds has their settling's trace");
            trace.run_outputs(vec![InputPayload::Bits(vec![kept as u32])], &[])?;
        }
        Ok(())
    }

    /// `steps` tokens after `prompt`, each chosen on the card by the generator's sampler, only
    /// the tokens read back: the greedy ones are [`Self::generate`]'s.
    pub fn generate_tokens(&self, prompt: &[i32], steps: usize) -> Result<Tokens, GenerateError> {
        check_request(prompt, steps, self.shapes.max_len)?;
        let mut draws = match self.sampler {
            Sampler::Sample { seed, .. } => Draws::new(seed),
            Sampler::Greedy => Draws::new(0),
        };
        let mut out = Tokens {
            times: Vec::with_capacity(steps),
            readback: Vec::with_capacity(steps),
            tokens: Vec::with_capacity(steps),
        };
        let (t0, r0) = (Instant::now(), burn_tt::profile::readback_took());
        let mut next = self.prefill_token(prompt, &mut draws)?;
        out.times.push(t0.elapsed());
        out.readback.push(burn_tt::profile::readback_took() - r0);
        out.tokens.push(next);
        for step in 1..steps {
            let (t0, r0) = (Instant::now(), burn_tt::profile::readback_took());
            next = self.decode_token(next, prompt.len() + step - 1, &mut draws)?;
            out.times.push(t0.elapsed());
            out.readback.push(burn_tt::profile::readback_took() - r0);
            out.tokens.push(next);
        }
        Ok(out)
    }

    /// One token at `position` (every earlier position already fed): the logits after it, from
    /// the step attending to the fewest positions that include it ([`Shapes::step_len`]).
    pub fn decode(&self, token: i32, position: usize) -> Result<Vec<f32>, GenerateError> {
        if position >= self.shapes.max_len {
            return Err(GenerateError::Capacity {
                needed: position + 1,
                max_len: self.shapes.max_len,
            });
        }
        self.decode_within(token, position, self.shapes.step_len(position))
    }

    /// [`Self::decode`] by the step attending to `len` positions, whatever the position: for a
    /// position at or past `len` the token does not see itself, a wrong result by construction
    /// (the negative control of the step lengths).
    #[doc(hidden)]
    pub fn decode_within(
        &self,
        token: i32,
        position: usize,
        len: usize,
    ) -> Result<Vec<f32>, GenerateError> {
        let trace = self.step_trace(len)?;
        let fixed = self.step_payloads(token, position)?;
        logits(trace.run_outputs(fixed, &[0])?.outputs)
    }

    /// Greedy decoding: `steps` tokens after `prompt`, as [`generate_fixed`] with the same chunk
    /// sizes computes them (and as the model's growing-cache generation, for a model whose fixed
    /// steps equal it).
    pub fn generate(&self, prompt: &[i32], steps: usize) -> Result<Generation, GenerateError> {
        check_request(prompt, steps, self.shapes.max_len)?;
        let mut out = Generation::new(steps);
        out.step_with(|| self.prefill(prompt))?;
        out.decode(steps, |token, step| self.decode(token, prompt.len() + step))?;
        Ok(out)
    }
}
