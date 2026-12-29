//! Muse Glimmer's traces as a [`SlotDecoder`].

use tt_models::generate::GenerateError;
use tt_models::glimmer::traced::Traced;

use crate::slots::{Pick, SlotDecoder};

/// Muse Glimmer's traces as the scheduler drives them: one staging cache, and a cache a slot.
pub(super) struct Glimmer<'m>(pub(super) Traced<'m, burn_tt::Tt>);

impl Glimmer<'_> {
    /// The tokens of a slot a round checks, where the model drafts.
    fn block(&self) -> Option<usize> {
        self.0.plan().rounds.first().copied()
    }
}

impl SlotDecoder for Glimmer<'_> {
    fn slots(&self) -> usize {
        self.0.plan().slots
    }

    fn max_len(&self) -> usize {
        // A round's last draft has a row too.
        self.0.plan().max_len - self.block().map_or(0, |r| r - 1)
    }

    fn chunk_rows(&self) -> usize {
        self.0.plan().chunks.iter().copied().max().unwrap_or(1)
    }

    fn resumes(&self, held: usize, common: usize) -> usize {
        // One slot's own cache is the staging cache, and its replies are written round the rings.
        match self.slots() {
            1 => 0,
            _ => self.0.resumes_staged(held, common),
        }
    }

    fn chunk(
        &self,
        _staging: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError> {
        self.0
            .chunk(tokens, start, last.map(|p| (p.sampler, p.draws)))
    }

    fn commit(&self, _staging: usize, slot: usize, len: usize) -> Result<(), GenerateError> {
        self.0.commit(slot, len)
    }

    fn parks(&self) -> bool {
        self.slots() > 1
    }

    fn park(&self, _staging: usize, slot: usize, at: usize) -> Result<(), GenerateError> {
        self.0.park(slot, at)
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

    fn keeps_slots(&self) -> bool {
        self.slots() > 1
    }

    fn resumes_slot(&self, slot: usize, held: usize, common: usize) -> usize {
        self.0.resumes(slot, held, common)
    }

    fn reload(
        &self,
        slot: usize,
        held: usize,
        _staging: usize,
        at: usize,
    ) -> Result<(), GenerateError> {
        self.0.reload(slot, held, at)
    }

    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        let mut picks: Vec<_> = picks
            .iter_mut()
            .map(|p| p.as_mut().map(|p| (p.sampler, &mut *p.draws)))
            .collect();
        if let Some(rows) = self.block() {
            return self.0.round(rows, tokens, positions, &mut picks);
        }
        let next = self.0.step(tokens, positions, &mut picks)?;
        Ok(next.into_iter().map(|t| vec![t]).collect())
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
}
