//! Several sequences at once, a stage each, and one slot's passes run on every card.

use std::time::{Duration, Instant};

use burn_tt::mesh_group::{run_groups, run_slot, send_into, GroupSlot, Slot};
use burn_tt::{GenericTraceRun, OutputPayload, TtDevice};

use super::decoder::ShardedDecoder;
use super::stage::Pass;
use super::{Entered, SlotTime, TracedPipeline};
use crate::generate::{
    check_sampler, choose_among, Draws, GenerateError, Key, Sampler, TracedBackend,
};
use crate::parallel::StateTraces;

impl<'m, B: TracedBackend, M: ShardedDecoder<B>> TracedPipeline<'m, M, B> {
    /// Sequences decoded at once ([`Self::with_slots`]).
    pub fn slots(&self) -> usize {
        self.sequences.len()
    }

    /// Whether `slot`'s pass is between two stages.
    pub fn is_under_way(&self, slot: usize) -> bool {
        let under_way = self.under_way.borrow();
        let found = under_way.iter().flatten().any(|e| e.lane == slot);
        found
    }

    /// Each pass under way through its next stage, and beside them another slot's through the first.
    /// `fed[s]`
    /// is slot `s`'s token and its position, `None` for a slot that is idle; `picks[s]` chooses for it.
    /// The tokens after it, for the slot whose pass ended: at least one, all but the last of them fed.
    /// None for the others, which are fed the same again until theirs has.
    pub fn step_slots(
        &self,
        fed: &[Option<(i32, usize)>],
        picks: &mut [Option<(&Sampler, &mut Draws)>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        let slots = self.slots();
        if fed.len() != slots || picks.len() != slots {
            return Err(GenerateError::Refused(format!(
                "{} tokens and {} samplers for {slots} slots",
                fed.len(),
                picks.len()
            )));
        }
        for (sampler, _) in picks.iter().flatten() {
            check_sampler(sampler)?;
        }
        // A pass whose request has left ends here; its slot is written again before it is used.
        let same = |e: &Entered| fed[e.lane] == Some((e.tokens[0], e.position));
        let mut under_way = std::mem::take(&mut *self.under_way.borrow_mut());
        // An error leaves nothing under way.
        *self.under_way.borrow_mut() = under_way.iter().map(|_| None).collect();
        under_way
            .iter_mut()
            .for_each(|e| *e = e.take().filter(same));
        let from = self.entered.get() + 1;
        let next = (from..from + slots).map(|s| s % slots);
        let next = next.filter(|&s| !under_way.iter().flatten().any(|e| e.lane == s));
        let begins = next.filter_map(|s| fed[s].map(|f| (s, f))).next();
        let mut first = None;
        let mut entered = None;
        if let Some((slot, (token, position))) = begins {
            if position >= self.shapes.max_len {
                return Err(GenerateError::Capacity {
                    needed: position + 1,
                    max_len: self.shapes.max_len,
                });
            }
            let guessed = self.guess(slot, token, position)?;
            let tokens = guessed.unwrap_or_else(|| vec![token]);
            let (e, pass) = self.enter(slot, tokens, position)?;
            (entered, first) = (Some(e), Some(pass));
            self.entered.set(slot);
        }
        // By the stage each runs now; the last one's ends.
        let mut running = vec![entered];
        running.append(&mut under_way);
        let last = running.len() - 1;
        let mut pick = running[last].as_ref().and_then(|e| picks[e.lane].take());
        let which = usize::from(!pick.as_ref().is_some_and(|(sampler, _)| sampler.draws()));
        let mut passes = vec![first];
        for (s, e) in running.iter().enumerate().skip(1) {
            passes.push(e.as_ref().map(|e| self.later(e, s)));
        }
        let mut out = vec![Vec::new(); slots];
        if passes.iter().all(Option::is_none) {
            return Ok(out);
        }
        let read = self.slot(passes, &[which], Instant::now())?;
        let ended = running.pop().expect("a stage");
        if let (Some(e), Some(read), Some((sampler, draws))) = (&ended, read, pick.as_mut()) {
            self.arrive(e);
            out[e.lane] = self.chosen(e.lane, &e.tokens, read, sampler, draws)?;
        }
        *self.under_way.borrow_mut() = running;
        Ok(out)
    }

    /// `sampler`'s token from the logits the last stage's trace of `key` left on its card.
    pub(super) fn choose(
        &self,
        lane: usize,
        key: Key,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        let left = self.last().lanes[lane].set.left(key, 0)?;
        self.choices.choose(left, sampler, draws)
    }

    /// Choose again after the token `slot` was fed at `position`, one of its last pass's, only from those
    /// `allowed` ([`choose_among`]). What was chosen after it before is the caller's to drop: the next
    /// pass is given this token at `position + 1`. Between two calls no other slot's pass has written over
    /// the logits, for each has traces of its own.
    pub fn choose_again(
        &self,
        slot: usize,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        check_sampler(sampler)?;
        let sequence = &self.sequences[slot];
        let of = sequence.seen.get().zip(sequence.chose.get());
        let of = of.and_then(|((first, rows), key)| {
            let row = position.checked_sub(first).filter(|&r| r < rows)?;
            let (_, logits) = self.last().lanes[slot].set.left(key, 0).ok()?;
            Some((logits, [row, rows]))
        });
        let (logits, row) = of.ok_or_else(|| {
            GenerateError::Refused(format!(
                "another choice after position {position} of slot {slot}"
            ))
        })?;
        choose_among(logits, row, allowed, sampler, draws)
    }

    /// One token through the stages in turn: outputs `which` of the last.
    pub(super) fn step(
        &self,
        token: i32,
        position: usize,
        which: &[usize],
    ) -> Result<Vec<OutputPayload>, GenerateError> {
        if position >= self.shapes.max_len {
            return Err(GenerateError::Capacity {
                needed: position + 1,
                max_len: self.shapes.max_len,
            });
        }
        let t0 = Instant::now();
        let (entered, first) = self.enter(0, vec![token], position)?;
        let out = self.through(&entered, first, which, t0)?;
        if self.stages[0].model.host_rows() > 0 {
            self.sequences[0].history.lock().unwrap().push(token);
        }
        Ok(out)
    }

    /// One slot: each card's pass, if it has one, at once, then each stage's streams sent to the
    /// next one's card, all in one exchange. The outputs `which` of the pass that reads them. The host began on its inputs at
    /// `began`.
    pub(super) fn slot(
        &self,
        passes: Vec<Option<Pass>>,
        which: &[usize],
        began: Instant,
    ) -> Result<Option<Vec<OutputPayload>>, GenerateError> {
        let last = self.stages.len() - 1;
        let mut hops = Vec::new();
        let mut reads = false;
        for (s, pass) in passes.iter().enumerate() {
            let Some((lane, key, _, read)) = pass else {
                continue;
            };
            self.stages[s].catch_up(*lane, *key)?;
            // A trace that is no pass sends nothing on: a round's guesses are the last stage's.
            if s < last {
                hops.push((s, *lane, *key));
            }
            reads |= read;
        }
        let t0 = Instant::now();
        let mut runs = match self.shards {
            1 => self.run_cards(passes, which)?,
            _ => self.run_shards(passes, which)?,
        };
        // A stage's shards end together: its times are its slowest card's.
        let slowest = |s: &[GenericTraceRun], f: fn(&GenericTraceRun) -> Duration| {
            s.iter().map(f).max().unwrap_or_default()
        };
        let of = |f: fn(&GenericTraceRun) -> Duration| {
            runs.iter().map(|s| slowest(s, f)).collect::<Vec<_>>()
        };
        let mut time = SlotTime {
            host: t0 - began,
            replay: runs
                .iter()
                .map(|s| s.iter().map(|r| r.replay).max())
                .collect(),
            write: of(|r| r.write),
            read: of(|r| r.read),
            wall: t0.elapsed(),
            hop: Duration::ZERO,
            kept: vec![Duration::ZERO; self.stages.len()],
        };
        if !hops.is_empty() {
            let t0 = Instant::now();
            let mut ends = Vec::with_capacity(hops.len() * self.shards);
            for (s, lane, key) in hops {
                let into = &self.stages[s + 1].taken[&self.stages[s].rows_of(key)];
                let left = self.stages[s].lanes[lane].set.output_tensors(key, 0)?;
                ends.extend(left.into_iter().zip(into).map(|(a, b)| ([a], [b.clone()])));
            }
            let sends: Vec<_> = ends.iter().map(|(a, b)| (&a[..], &b[..])).collect();
            send_into(&sends)?;
            time.hop = t0.elapsed();
        }
        self.times.borrow_mut().push(time);
        let out = runs.pop().and_then(|last| last.into_iter().next());
        Ok(out.filter(|_| reads).map(|r| r.outputs))
    }

    /// Each stage's pass at once, a card each: its run, none for an idle stage.
    fn run_cards(
        &self,
        passes: Vec<Option<Pass>>,
        which: &[usize],
    ) -> Result<Vec<Vec<GenericTraceRun>>, GenerateError> {
        let mut slots = Vec::with_capacity(passes.len());
        for (stage, pass) in self.stages.iter().zip(passes) {
            let Some((lane, key, inputs, read)) = pass else {
                slots.push(None);
                continue;
            };
            let StateTraces::One(set) = &stage.lanes[lane].set else {
                unreachable!("a stage of one shard");
            };
            slots.push(Some(Slot {
                trace: set.get(key).ok_or_else(|| StateTraces::missing(key))?,
                inputs,
                outputs: if read { which } else { &[] },
            }));
        }
        let devices: Vec<TtDevice> = self.stages.iter().map(|s| s.devices[0]).collect();
        let runs = run_slot(&devices, slots)?;
        Ok(runs.into_iter().map(|r| r.into_iter().collect()).collect())
    }

    /// Each stage's pass at once, a card a shard: its shards' runs, none for an idle stage. Every shard is
    /// given the same inputs; the first one's outputs are read.
    fn run_shards(
        &self,
        passes: Vec<Option<Pass>>,
        which: &[usize],
    ) -> Result<Vec<Vec<GenericTraceRun>>, GenerateError> {
        let mut out: Vec<Vec<GenericTraceRun>> = passes.iter().map(|_| Vec::new()).collect();
        let (mut slots, mut of) = (Vec::new(), Vec::new());
        for (s, pass) in passes.into_iter().enumerate() {
            let Some((lane, key, inputs, read)) = pass else {
                continue;
            };
            let StateTraces::Group(set) = &self.stages[s].lanes[lane].set else {
                unreachable!("a stage of several shards");
            };
            let mut outputs: Vec<&[usize]> = vec![&[]; self.shards];
            if read {
                outputs[0] = which;
            }
            slots.push(GroupSlot {
                trace: set.get(key).ok_or_else(|| StateTraces::missing(key))?,
                inputs: vec![inputs; self.shards],
                outputs,
            });
            of.push(s);
        }
        for (s, run) in of.into_iter().zip(run_groups(slots)?) {
            out[s] = run.runs;
        }
        Ok(out)
    }
}
