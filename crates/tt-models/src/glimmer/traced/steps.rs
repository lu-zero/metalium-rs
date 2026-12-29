//! [`Traced`]'s steps: a token of each slot, drafted tokens checked, and whole rounds.

use burn_tt::{InputPayload, OutputPayload};

use super::{Chose, Traced, BEST, DRAFTED, LISTS, LOGITS};
use crate::generate::{Draws, GenerateError, Key, Sampler, TracedBackend};
use crate::speculative::accept;

impl<'m, B: TracedBackend> Traced<'m, B> {
    /// One token of each slot at its position: each one's next by its pick, the greedy one where none
    /// has any. Where some have, a slot without is idle: written to at its position like the others,
    /// but the step attends no further for it, and what it chose there means nothing.
    pub fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<i32>, GenerateError> {
        if picks.len() != self.plan.slots {
            return Err(GenerateError::Refused(format!(
                "{} picks for {} slots",
                picks.len(),
                self.plan.slots
            )));
        }
        let wanted = match outputs(picks) {
            [] => &BEST,
            wanted => wanted,
        };
        let live = |i: usize| picks[i].is_some() || picks.iter().all(Option::is_none);
        let live = positions.iter().enumerate().filter(|&(i, _)| live(i));
        let furthest = live.map(|(_, &p)| p).max().unwrap_or(0);
        let outs = self.run_step(tokens, positions, furthest, wanted)?;
        let (set, key) = (
            self.sets.len() - 1,
            Key::Step(self.plan.len_for(furthest + 1)?),
        );
        let next = self.choose(outs, picks, (set, key))?;
        *self.chose.borrow_mut() = Some(Chose {
            set,
            key,
            positions: positions.to_vec(),
        });
        Ok(next)
    }

    /// [`Self::step`] for each slot's logits, the whole vocabulary's.
    pub fn step_logits(
        &self,
        tokens: &[i32],
        positions: &[usize],
    ) -> Result<Vec<Vec<f32>>, GenerateError> {
        let furthest = positions.iter().copied().max().unwrap_or(0);
        let outs = self.run_step(tokens, positions, furthest, &[LOGITS])?;
        self.rows(outs, self.plan.slots)
    }

    /// The greedy token after each of `tokens`, `r` ([`Plan::checks`]) consecutive ones a slot from its
    /// position in `positions` on: where the tokens are drafted ones, what the model says to each.
    /// Those a slot refuses need no undoing: its next pass starts at the first of them. A slot not
    /// `live` is written to like the others, but the pass attends no further for it.
    pub fn check(
        &self,
        tokens: &[i32],
        positions: &[usize],
        live: &[bool],
    ) -> Result<Vec<i32>, GenerateError> {
        let r = tokens.len() / self.plan.slots;
        let lasts = positions.iter().zip(live).filter(|&(_, &live)| live);
        let furthest = lasts.map(|(&p, _)| p + r - 1).max().unwrap_or(r - 1);
        let outs = self.run_step(tokens, positions, furthest, &BEST)?;
        Ok(self.choices(outs, tokens.len())?.greedy)
    }

    /// A round of `rows` ([`Plan::rounds`]) tokens a slot after its `last` token, which goes at its
    /// position: what each writes, by its pick, the greedy tokens where none has any. Each slot's
    /// tokens are the model's own choices, a draw a token: its drafts as far as the model chooses the
    /// same, and its choice after them. The logits are a pass of `rows` rows', which round otherwise
    /// than [`Self::step`]'s one: tokens a few hundredths apart may fall the other way. A slot without a
    /// pick, where some have one, is idle as a step's is, and writes nothing.
    ///
    /// A slot's next round takes the last of its tokens, at the position after the others.
    pub fn round(
        &self,
        rows: usize,
        last: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        let n = self.plan.slots;
        if picks.len() != n || last.len() != n {
            return Err(GenerateError::Refused(format!(
                "{} picks and {} tokens for {n} slots",
                picks.len(),
                last.len()
            )));
        }
        let all = picks.iter().all(Option::is_none);
        let live: Vec<bool> = picks.iter().map(|p| all || p.is_some()).collect();
        let lasts = positions.iter().zip(&live).filter(|&(_, &live)| live);
        let furthest = lasts.map(|(&p, _)| p + rows - 1).max().unwrap_or(rows - 1);
        let mut wanted = vec![DRAFTED];
        wanted.extend(match outputs(picks) {
            [] => &BEST,
            of => of,
        });
        let key = |len| Key::DraftRound { rows, len };
        let mut outs = self.run(key, rows, last, positions, furthest, &wanted)?;
        let drafted: Vec<OutputPayload> = outs.iter_mut().map(|o| o.remove(0)).collect();
        // The cards draft each on its own from the same bits.
        let drafts = match &drafted[..] {
            [OutputPayload::Bits(first), rest @ ..]
                if first.len() == n * rows
                    && rest
                        .iter()
                        .all(|o| matches!(o, OutputPayload::Bits(o) if o == first)) =>
            {
                first.iter().map(|&t| t as i32).collect::<Vec<_>>()
            }
            _ => return Err(GenerateError::Refused("the cards drafted apart".into())),
        };
        let of = self.choices(outs, n * rows)?;
        let left = (self.sets.len() - 1, key(self.plan.len_for(furthest + 1)?));
        let next = self.choose_rows(of, left, picks, |of, s, pick| {
            if !live[s] {
                return Some(Vec::new());
            }
            let guesses = &drafts[s * rows + 1..(s + 1) * rows];
            let Some((sampler, draws)) = pick else {
                return Some(accept(guesses, |row| of.greedy[s * rows + row]));
            };
            // No token is negative: a round ends at a choice that could not be made.
            let mut made = true;
            let next = accept(guesses, |row| {
                let token = of.choose(s * rows + row, sampler, draws);
                made = token.is_some();
                token.unwrap_or(-1)
            });
            made.then_some(next)
        })?;
        for ((fed, next), &p) in self.fed.borrow_mut().iter_mut().zip(&next).zip(positions) {
            if let ([kept @ .., _], true) = (&next[..], fed.len() == p + 1) {
                fed.extend_from_slice(kept);
            }
        }
        let chose = next.iter().filter(|next| !next.is_empty());
        self.rounds
            .set(chose.fold(self.rounds.get(), |sum, next| sum.and(next.len())));
        *self.chose.borrow_mut() = Some(Chose {
            set: self.sets.len() - 1,
            key: key(self.plan.len_for(furthest + 1)?),
            positions: positions.iter().flat_map(|&p| p..p + rows).collect(),
        });
        Ok(next)
    }

    /// [`Self::check`], every slot live, for the logits after each token, the whole vocabulary's.
    pub fn check_logits(
        &self,
        tokens: &[i32],
        positions: &[usize],
    ) -> Result<Vec<Vec<f32>>, GenerateError> {
        let rows = tokens.len() / self.plan.slots;
        let furthest = positions.iter().copied().max().unwrap_or(0) + rows - 1;
        let outs = self.run_step(tokens, positions, furthest, &[LOGITS])?;
        self.rows(outs, tokens.len())
    }

    /// The cards' `wanted` outputs of the shortest step that attends to position `furthest`.
    fn run_step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        furthest: usize,
        wanted: &[usize],
    ) -> Result<Vec<Vec<OutputPayload>>, GenerateError> {
        let rows = tokens.len() / self.plan.slots;
        let key = |len| match rows {
            1 => Key::Step(len),
            _ => Key::Check { rows, len },
        };
        self.run(key, rows, tokens, positions, furthest, wanted)
    }

    /// The cards' `wanted` outputs of `key`'s trace at the shortest length that attends to position
    /// `furthest`: of `rows` positions a slot from its own in `positions` on.
    fn run(
        &self,
        key: impl Fn(usize) -> Key,
        rows: usize,
        tokens: &[i32],
        positions: &[usize],
        furthest: usize,
        wanted: &[usize],
    ) -> Result<Vec<Vec<OutputPayload>>, GenerateError> {
        *self.chose.borrow_mut() = None;
        let n = self.plan.slots;
        if rows == 0 || tokens.is_empty() || tokens.len() % n != 0 || positions.len() != n {
            return Err(GenerateError::Refused(format!(
                "{} tokens at {} positions for {n} slots",
                tokens.len(),
                positions.len()
            )));
        }
        // An idle slot's position too must be a row of its own cache.
        if let Some(p) = positions
            .iter()
            .map(|p| p + rows - 1)
            .find(|&p| p >= self.plan.max_len)
        {
            return Err(GenerateError::Capacity {
                needed: p + 1,
                max_len: self.plan.max_len,
            });
        }
        let len = self.plan.len_for(furthest + 1)?;
        let bits = |v: Vec<u32>| InputPayload::Bits(v);
        let inputs = vec![
            bits(tokens.iter().map(|&t| t as u32).collect()),
            bits(positions.iter().map(|&p| p as u32).collect()),
        ];
        let each = tokens.chunks(tokens.len() / n);
        for ((fed, tokens), &p) in self.fed.borrow_mut().iter_mut().zip(each).zip(positions) {
            // Past a gap the rows are another sequence's.
            if p <= fed.len() {
                fed.truncate(p);
                fed.extend_from_slice(tokens);
            }
        }
        let set = &self.sets[self.sets.len() - 1];
        Ok(set.replay(key(len), inputs, wanted)?)
    }
}

/// How a row's next token is chosen: its sampler, and the draws it reads on.
pub type Pick<'a> = (&'a Sampler, &'a mut Draws);

/// The outputs `picks` choose from: the short lists where one draws, or every logit where one draws from
/// more than those hold.
pub(super) fn outputs(picks: &[Option<Pick<'_>>]) -> &'static [usize] {
    let any = |of: fn(&Sampler) -> bool| picks.iter().flatten().any(|p| of(p.0));
    if any(Sampler::needs_logits) {
        &[BEST[0], BEST[1], LOGITS]
    } else if any(Sampler::draws) {
        &[BEST[0], BEST[1], LISTS]
    } else if picks.iter().any(Option::is_some) {
        &BEST
    } else {
        &[]
    }
}
