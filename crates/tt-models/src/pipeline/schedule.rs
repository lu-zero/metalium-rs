//! Which chunk each card works on, slot by slot: [`Schedule`], which knows nothing of the model.

/// One stage of one chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Visit {
    pub chunk: usize,
    pub stage: usize,
}

/// What each card runs, slot by slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    /// The card of each stage; for stages in shards, the cards that hold them, as one.
    pub cards: Vec<usize>,
    /// By slot, then by card.
    pub slots: Vec<Vec<Option<Visit>>>,
}

/// Why a [`Schedule`] would compute something else ([`Schedule::check`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// A visit is on another card than its stage's layers.
    WrongCard(Visit),
    /// A visit is missing, or there twice.
    NotOnce(Visit),
    /// A visit runs no later than the stage before it of the same chunk.
    BeforeItsInput(Visit),
    /// A visit runs no later than the previous chunk's visit of the same stage, whose keys, values
    /// and recurrent states it reads.
    BeforeItsState(Visit),
    /// The results a visit reads were overwritten by the next chunk's before it ran.
    InputOverwritten(Visit),
}

impl Schedule {
    /// The shortest schedule of `chunks` chunks over stages on `cards` (numbered from 0) in which
    /// every chunk starts the same number of slots after the one before, as many as the busiest card
    /// has stages: after the first chunks that card never waits.
    pub fn new(cards: &[usize], chunks: usize) -> Schedule {
        assert!(!cards.is_empty(), "a schedule of no stages");
        let width = width(cards);
        let period = (0..width)
            .map(|c| cards.iter().filter(|&&x| x == c).count())
            .max()
            .unwrap_or(0);
        let mut offsets = Vec::with_capacity(cards.len());
        let last = (cards.len() - 1..)
            .find(|&last| place(cards, period, last, &mut offsets))
            .expect("a slot of each period is free for every stage");
        let mut slots = vec![vec![None; width]; (chunks.max(1) - 1) * period + last + 1];
        for chunk in 0..chunks {
            for (stage, (&at, &card)) in offsets.iter().zip(cards).enumerate() {
                slots[chunk * period + at][card] = Some(Visit { chunk, stage });
            }
        }
        Schedule {
            cards: cards.to_vec(),
            slots,
        }
    }

    /// The chunks begun before slot `slot`: where no more are begun, the last of them still goes through
    /// every stage, and all stages end after the same one.
    pub(super) fn begun(&self, slot: usize) -> usize {
        let visits = self.slots[..slot].iter().flatten().flatten();
        visits.map(|v| v.chunk + 1).max().unwrap_or(0)
    }

    /// `chunks` chunks each through every stage before the next begins: nothing overlaps. What a gate
    /// holds [`Schedule::new`]'s results to; a prompt is never run so.
    #[doc(hidden)]
    pub fn one_at_a_time(cards: &[usize], chunks: usize) -> Schedule {
        let visits =
            (0..chunks).flat_map(|chunk| (0..cards.len()).map(move |stage| (chunk, stage)));
        let slots = visits.map(|(chunk, stage)| {
            let mut slot = vec![None; width(cards)];
            slot[cards[stage]] = Some(Visit { chunk, stage });
            slot
        });
        Schedule {
            cards: cards.to_vec(),
            slots: slots.collect(),
        }
    }

    /// The slot of each visit, by chunk then stage; `None` for one that is not there exactly once.
    pub(super) fn at(&self, chunks: usize) -> Vec<Vec<Option<usize>>> {
        let mut at = vec![vec![None; self.cards.len()]; chunks];
        let mut twice = Vec::new();
        for (k, slot) in self.slots.iter().enumerate() {
            for v in slot.iter().flatten() {
                match &mut at[v.chunk][v.stage] {
                    Some(_) => twice.push(*v),
                    empty => *empty = Some(k),
                }
            }
        }
        for v in twice {
            at[v.chunk][v.stage] = None;
        }
        at
    }

    /// Whether running the slots in order computes what `chunks` chunks through every stage in turn
    /// compute. Each stage has one set of input buffers, written as soon as the stage before it is
    /// done.
    pub fn check(&self, chunks: usize) -> Result<(), Fault> {
        for slot in &self.slots {
            for (card, v) in slot.iter().enumerate() {
                if let Some(v) = v.filter(|v| self.cards[v.stage] != card) {
                    return Err(Fault::WrongCard(v));
                }
            }
        }
        let at = self.at(chunks);
        let slot = |chunk: usize, stage: usize| {
            at[chunk][stage].ok_or(Fault::NotOnce(Visit { chunk, stage }))
        };
        for chunk in 0..chunks {
            for stage in 0..self.cards.len() {
                let v = Visit { chunk, stage };
                let k = slot(chunk, stage)?;
                if stage > 0 && slot(chunk, stage - 1)? >= k {
                    return Err(Fault::BeforeItsInput(v));
                }
                if chunk > 0 && slot(chunk - 1, stage)? >= k {
                    return Err(Fault::BeforeItsState(v));
                }
                // The next chunk's stage before this one writes this one's inputs when it ends, so
                // it may share this visit's slot and not come before it.
                if stage > 0 && chunk + 1 < chunks && slot(chunk + 1, stage - 1)? < k {
                    return Err(Fault::InputOverwritten(v));
                }
            }
        }
        Ok(())
    }
}

/// How many cards stages on `cards` are on.
pub(super) fn width(cards: &[usize]) -> usize {
    cards.iter().max().map_or(0, |c| c + 1)
}

/// Slots for the stages of one chunk, ascending from 0 to `last`, no two on one card in the same slot
/// of a `period`, and no stage more than a period after the one before (whose next results would
/// overwrite what it reads). The earliest such slots, into `offsets`; `false` if there are none.
fn place(cards: &[usize], period: usize, last: usize, offsets: &mut Vec<usize>) -> bool {
    let s = offsets.len();
    if s == cards.len() {
        return offsets.last() == Some(&last);
    }
    let (from, to) = match offsets.last() {
        None => (0, 0),
        Some(&before) => (before + 1, (before + period).min(last)),
    };
    for at in from..=to {
        let taken = offsets
            .iter()
            .zip(cards)
            .any(|(&o, &c)| c == cards[s] && o % period == at % period);
        if taken {
            continue;
        }
        offsets.push(at);
        if place(cards, period, last, offsets) {
            return true;
        }
        offsets.pop();
    }
    false
}
