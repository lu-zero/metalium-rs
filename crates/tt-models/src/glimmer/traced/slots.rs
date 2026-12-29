//! What a [`Traced`] model's sequences keep: prompts copied between the staging cache, the slots and the host,
//! and where a prompt can go on from.

use burn::tensor::TensorMetadata;
use burn_tt::{SharedStateTraces, TtTensor};

use super::{Staged, Traced};
use crate::generate::{GenerateError, Key, TracedBackend};
use crate::saved::{Host, PageShapes};
use crate::speculative::Rounds;

/// On each card, block `slot` of every tensor of `slots` that `which` picks by its place, copied to
/// or from the tensor of `one` in the same place, a block of its own.
fn copy_block(
    slots: &[&[TtTensor]],
    slot: usize,
    one: &[&[TtTensor]],
    which: impl Fn(usize) -> bool,
    way: Way,
) -> Result<(), GenerateError> {
    for (slots, one) in slots.iter().zip(one) {
        let picked = |t: &[TtTensor]| -> Vec<TtTensor> {
            let picked = t.iter().enumerate().filter(|&(i, _)| which(i));
            picked.map(|(_, t)| t.clone()).collect()
        };
        let set = SharedStateTraces::<Key>::new(picked(slots))?;
        match way {
            Way::In => set.write_state_block(slot, &picked(one))?,
            Way::Out => set.read_state_block(slot, &picked(one))?,
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Way {
    In,
    Out,
}

impl<'m, B: TracedBackend> Traced<'m, B> {
    /// The staging cache's sequence, a prompt of `len` tokens, copied into `slot`, and what of it can be
    /// gone on from into the host's memory. With one slot, whose cache is the staging cache, only that.
    pub fn commit(&self, slot: usize, len: usize) -> Result<(), GenerateError> {
        self.park(slot, len)?;
        self.keep(len);
        Ok(())
    }

    /// The staging cache's first `len` tokens, a prompt or whole largest chunks of one, copied into `slot`
    /// alone: [`Self::reload`] brings them back.
    pub fn park(&self, slot: usize, len: usize) -> Result<(), GenerateError> {
        if self.sets.len() > 1 {
            let (staged, slots) = (self.sets[0].state(), self.sets[1].state());
            copy_block(&slots, slot, &staged, |_| true, Way::In)?;
            copy_block(&self.rings(), slot, &staged, |i| self.slides(i), Way::In)?;
            self.prompts[slot].set(len);
        }
        self.fed.borrow_mut()[slot].clone_from(&self.staged.borrow().tokens);
        Ok(())
    }

    /// Keep prompts from here on in `bytes` of the host's memory, so that one that goes on from an earlier
    /// one is not read again though its slot has been given to another: the positions there is room for,
    /// or 0 and none kept where one whole sequence would not fit.
    pub fn keep_on_host(&self, bytes: u64) -> Result<usize, GenerateError> {
        *self.host.borrow_mut() = None;
        let (states, chunk) = (self.sets[0].state(), self.largest());
        let of = |state: &&[TtTensor]| {
            let dims = |t: &TtTensor| {
                let d: Result<[usize; 4], _> = t.shape().to_vec().try_into();
                (d.expect("a cache's tensors"), t.dtype())
            };
            let state: Vec<_> = state.iter().map(dims).collect();
            let rings: Vec<_> = (0..state.len()).filter(|&i| self.slides(i)).collect();
            PageShapes::of_state(&state, &rings, &[], self.plan.max_len, chunk)
        };
        let Some(shapes) = states.iter().map(of).collect::<Option<Vec<_>>>() else {
            return Ok(0);
        };
        let host = Host::new(chunk, shapes, bytes, self.plan.max_len / chunk, &states)?;
        let pages = host.as_ref().map_or(0, Host::pages);
        *self.host.borrow_mut() = host;
        Ok(pages * chunk)
    }

    fn largest(&self) -> usize {
        self.plan.chunks.iter().copied().max().unwrap_or(1)
    }

    /// The staging cache's rings, on each card.
    fn staged_rings(&self) -> Vec<Vec<&TtTensor>> {
        let states = self.sets[0].state().into_iter();
        let rings = states.map(|s| s.iter().enumerate().filter(|&(i, _)| self.slides(i)));
        rings.map(|s| s.map(|(_, t)| t).collect()).collect()
    }

    /// The staging cache's prompt of `len` tokens into the host's memory, as far as its last boundary
    /// that the rings can be gone on from.
    fn keep(&self, len: usize) {
        let mut host = self.host.borrow_mut();
        let (Some(host), staged) = (host.as_mut(), self.staged.borrow()) else {
            return;
        };
        let at = self.resumes_staged(len, len);
        if at == 0 || staged.tokens.len() != len {
            return;
        }
        let rings = self.staged_rings();
        host.save(&staged.tokens, &[at], &self.sets[0].state(), |card, _| {
            Ok(rings[card].clone())
        });
    }

    /// The furthest position `prompt` can go on from, its first `common` tokens at most, by what the
    /// host's memory holds of earlier ones ([`Self::keep_on_host`]).
    pub fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        let host = self.host.borrow();
        host.as_ref().map_or(0, |h| h.furthest(prompt, common))
    }

    /// The staging cache's sequence made what the host's memory holds of `prompt`: where it goes on from,
    /// as [`Self::recalls`] said.
    pub fn recall(&self, prompt: &[i32], common: usize) -> Result<usize, GenerateError> {
        let mut host = self.host.borrow_mut();
        let Some(host) = host.as_mut() else {
            return Ok(0);
        };
        let mut staged = self.staged.borrow_mut();
        let before = std::mem::take(&mut *staged).tokens;
        let live = before.iter().zip(prompt).take_while(|(a, b)| a == b);
        let (live, states) = (live.count(), self.sets[0].state());
        let (at, _) = host.load(prompt, common, live, &states, &self.staged_rings())?;
        staged.tokens = prompt[..at].to_vec();
        // The rings as the kept prompt's last chunk left them.
        staged.written = at + self.largest();
        Ok(at)
    }

    /// [`Plan::resumes`] in the staging cache, which holds `held` tokens and may have been written on
    /// past them.
    pub fn resumes_staged(&self, held: usize, common: usize) -> usize {
        let written = held.max(self.staged.borrow().written);
        self.plan.resumes(self.model.config(), written, common)
    }

    /// The rounds of slots that had a request ([`Self::round`]), and the tokens they chose.
    pub fn rounds(&self) -> Rounds {
        self.rounds.get()
    }

    /// The positions a slot's pass writes: a step's one, or a round's.
    fn step_rows(&self) -> usize {
        self.plan.rounds.iter().copied().max().unwrap_or(1)
    }

    /// Where a prompt may start that shares its first `common` tokens with the `held` of `slot`, whose
    /// idle steps were given the position after them: where the slot's own rings allow
    /// ([`Plan::resumes`]), or those its prompt left.
    pub fn resumes(&self, slot: usize, held: usize, common: usize) -> usize {
        let of = |written, common| {
            let config = self.model.config();
            self.plan.resumes(config, written, common)
        };
        let prompt = self.prompts[slot].get();
        of(held + self.step_rows(), common).max(of(prompt, common.min(prompt)))
    }

    /// `slot`'s sequence of `held` tokens copied into the staging cache for a prompt that starts at
    /// `at`, which [`Self::resumes`] gave.
    pub fn reload(&self, slot: usize, held: usize, at: usize) -> Result<(), GenerateError> {
        if self.sets.len() > 1 {
            *self.staged.borrow_mut() = Staged::default();
            let (staged, slots) = (self.sets[0].state(), self.sets[1].state());
            let own = self
                .plan
                .resumes(self.model.config(), held + self.step_rows(), at)
                == at;
            let from_own = |i: usize| own || !self.slides(i);
            copy_block(&slots, slot, &staged, from_own, Way::Out)?;
            if !own {
                copy_block(&self.rings(), slot, &staged, |i| self.slides(i), Way::Out)?;
            }
            let fed = &self.fed.borrow()[slot];
            *self.staged.borrow_mut() = Staged {
                tokens: fed[..at.min(fed.len())].to_vec(),
                written: at + self.largest(),
            };
        }
        Ok(())
    }

    fn rings(&self) -> Vec<&[TtTensor]> {
        self.rings.iter().map(Vec::as_slice).collect()
    }

    /// Whether a cache's `i`th tensor is a sliding layer's.
    fn slides(&self, i: usize) -> bool {
        // A draft's layers follow the model's, and theirs are rings too.
        i / 2 >= self.model.depth() || !self.model.config().is_global(i / 2)
    }
}
