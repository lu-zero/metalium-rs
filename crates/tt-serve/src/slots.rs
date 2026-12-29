//! Continuous batching: several requests at once over a decoder with several slots
//! ([`SlotDecoder`]), each prefilled in chunks between the others' decode steps ([`run`]).
//!
//! A request waits in one queue until there is a free slot and a free staging cache, both of which
//! it takes at once. Its prompt goes into the staging cache a chunk at a time; the last chunk
//! chooses its first token, the staging cache is committed into its slot, and from then on every
//! step feeds it. Its slot is free again as soon as it ends, fails, or its client leaves (seen
//! between any two card calls).
//!
//! # Who gets the card ([`Policy`])
//!
//! One card call runs at a time, so while a prompt is prefilled the others wait. A **prefill turn**
//! is one chunk ([`SlotDecoder::turn_rows`]: more, for a decoder of one slot that asks for it), and
//! with a prompt's last chunk its commit too.
//! - **A stall is bounded:** while anyone is decoding, two prefill turns never run without a step
//!   between them. The longest gap between two of a reply's tokens is one prefill turn and one step.
//! - **Decoding gets its share:** a prefill turn that took `t` while someone was decoding is
//!   followed by steps for at least `t * share / (1 - share)`.
//! - **Prefill never starves:** those steps end at that time, give or take one step, and the next
//!   prefill turn follows. So prefill keeps at least about `1 - share` of the time, less a step a
//!   chunk; prompts in several staging caches divide it.
//! - **First come, first served:** a free slot goes to the first waiting request that has a staging
//!   cache to go to. With one staging cache that is arrival order. With several, a request can pass
//!   one ahead of it only if that one fits none of the free staging caches; the one passed is
//!   still first for the next slot once such a cache is free. Prompts in several staging caches take
//!   turns, a chunk each, so a short one is not behind the whole of a long one. A decoder that parks
//!   lets a short prompt ahead (below).
//!
//! # A short prompt goes ahead of the rest of a long one
//!
//! With one staging cache a short prompt would wait for the whole of a long one. A decoder that
//! [parks](SlotDecoder::parks) has the long one set aside, between two of its chunks, in the slot kept for
//! it, and later brought back to go on where it was. Whoever has the staging cache next is asked anew
//! before every turn, of those part-way and, where a slot is free, those waiting ([`Scheduler::choose`]):
//! - **Order of arrival is the rule.** A prompt goes ahead of an earlier one only with at most one
//!   [`SHORTER`]th as much left to read, and of several that may, the one with the least.
//! - **A long prompt is never starved:** it lets others ahead for no more tokens in all than it had to
//!   read itself when the first of them passed it.
//!
//! # What a failed card call means
//!
//! - A failed **chunk** or **commit** concerns its own request, which fails. Its slot was not live,
//!   and the next commit overwrites it whole.
//! - A failed **step** fails every live request: the step feeds them all, none got a token, and
//!   nothing says which slots' caches it wrote. Requests waiting or being prefilled go on, since a
//!   step does not touch a staging cache.
//! - Where the **device itself** is lost its error stays, and no later call can succeed: every request
//!   fails, those waiting too, and [`run`] returns the error, on which the server exits.
//!
//! # A prompt that goes on from the one before it
//!
//! A staging cache keeps what it held after its commit. The next prompt given to it starts at the last
//! chunk boundary the two prompts share, where the decoder says its caches still serve it
//! ([`SlotDecoder::resumes`]), not at 0: a conversation's next turn, or one long document asked about
//! again, reads only what is new. Every chunk before that boundary was a whole one of the same tokens
//! at the same positions, so the reply is the one the whole prompt gives. A request takes, of the staging
//! caches its size allows, one it can go on in.
//!
//! # A prompt that goes on from an earlier one
//!
//! A decoder may keep earlier prompts beside its caches ([`SlotDecoder::recalls`]), as many as it has
//! room for. A prompt that shares more with one of those than with any staging cache or slot has it put
//! back into its staging cache and goes on there, so conversations taking turns need not have a slot
//! each.
//!
//! # A prompt that goes on from a slot
//!
//! A decoder that [keeps its slots](SlotDecoder::keeps_slots) serves conversations that take turns the
//! same way. A slot's tokens, the prompt and the reply fed to it, are remembered past the reply's end. A
//! prompt that shares more with a slot than with any free staging cache has that slot copied back into
//! one ([`SlotDecoder::reload`]) and goes on there. It then takes the same slot, if that is free, so a
//! conversation keeps one; the slot of a request that goes on from none is the one unused longest. A
//! live slot can be gone on from as well: two readers of one document share its reading.
//!
//! # Prompts read into their slots
//!
//! A decoder may have no staging cache: each slot's prompts are read [in place](SlotDecoder::in_place), which
//! saves a context's memory and both copies. Each free slot then is a staging cache as above says of them, of
//! the slot of its own number: a prompt takes the one that leaves it least to read, else the one unused longest,
//! and prompts in several slots take turns.
//!
//! The reply's own positions were written by steps, not by a prompt's chunks. The two round alike but
//! not always the same, so such a reply can differ in a late token from the one the whole prompt gives.

use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant};

use tt_models::generate::{Draws, GenerateError, Sampler};
use tt_models::pipeline::Prompted;

use crate::engine::{Event, Job};

mod admission;
mod request;
mod turns;

use request::{Live, Prefill, Request};
use turns::Turn;

/// How one sequence's next token is chosen: its request's sampler, and that request's own draws. A
/// decoder takes noise for a sequence from its `draws` and from nowhere else, and as much for each
/// token whatever the other slots hold. The logits it chooses from can differ in their last bits with
/// the company: a decoder may run every slot at the length the furthest one needs, whose sums are
/// grouped otherwise. So a seed gives the same reply beside the same lengths, and nearly always beside
/// any.
pub struct Pick<'a> {
    pub sampler: &'a Sampler,
    pub draws: &'a mut Draws,
}

/// A decoder of several sequences: prompts go through a staging cache into a slot, and a step feeds
/// a token to every slot at once.
pub trait SlotDecoder {
    /// Sequences a step decodes; at least 1.
    fn slots(&self) -> usize;
    /// Positions a slot holds: a prompt and its reply together fit in them.
    fn max_len(&self) -> usize;
    /// The most prompt tokens a chunk takes. Every chunk of a prompt but its last has exactly this
    /// many, so every chunk starts at a multiple of it. A decoder with smaller chunks too picks
    /// one for the tokens it is given. A last chunk must be taken wherever its *tokens* fit the
    /// staging cache, its padding included (so `max_len` is a multiple of this, or a smaller chunk
    /// fits the rest).
    fn chunk_rows(&self) -> usize;
    /// The most prompt tokens [`Self::chunk`] is given in one call, a multiple of
    /// [`Self::chunk_rows`]: one chunk, the default, lets the other requests and a client that left be
    /// seen between any two. A decoder whose chunks gain by being given together takes more, the more
    /// where no reply is `decoding` meanwhile; `usize::MAX` is the whole prompt.
    fn turn_rows(&self, decoding: bool) -> usize {
        let _ = decoding;
        self.chunk_rows()
    }
    /// Whether each slot's prompts are read into the slot's own cache: `staging` is then the slot itself
    /// wherever it is named, a slot is gone on from ([`Self::resumes_slot`]) without being copied, and
    /// [`Self::commit`] has nothing to do. A step must then write to no slot whose pick is `None`: a prompt may
    /// be part-way into it, or it holds one that a later prompt goes on from.
    fn in_place(&self) -> bool {
        false
    }
    /// Prompts that can be part-way through prefill at once; at least 1. One is enough. A second,
    /// which may be much shorter ([`Self::staging_len`]), lets a short prompt through while a long
    /// one is prefilled.
    fn stagings(&self) -> usize {
        1
    }
    /// Positions `staging` holds, for a prompt alone. At least one staging cache holds `max_len`.
    fn staging_len(&self, staging: usize) -> usize {
        let _ = staging;
        self.max_len()
    }
    /// Whether a prompt part-way into the one staging cache can be set aside in the slot kept for it
    /// ([`Self::park`]) while another is read, and brought back by [`Self::reload`]. Only of a decoder with
    /// one staging cache that [keeps its slots](Self::keeps_slots): steps pass the slot by meanwhile, as
    /// they do an idle one that holds a sequence.
    fn parks(&self) -> bool {
        false
    }
    /// The first `at` positions of `staging`, whole chunks of a prompt, into `slot`: a
    /// [commit](Self::commit) of a prompt that is not at its end.
    fn park(&self, staging: usize, slot: usize, at: usize) -> Result<(), GenerateError> {
        self.commit(staging, slot, at)
    }
    /// The position a prompt may start at in a staging cache that holds `held` tokens, the first
    /// `common` of them its own too: a multiple of [`Self::chunk_rows`], at most `common`. Every
    /// position a chunk there attends to must still be in the cache. 0, the default, is always right.
    fn resumes(&self, held: usize, common: usize) -> usize {
        let _ = (held, common);
        0
    }
    /// Whether a later prompt can go on from what a slot was left with. An idle slot that holds a
    /// sequence is then fed its dummy at the position after it, however far beyond the live ones that
    /// is; what it holds must survive that, and the step need not attend that far.
    fn keeps_slots(&self) -> bool {
        false
    }
    /// [`Self::resumes`] for a prompt that shares its first `common` tokens with the `held` of `slot`:
    /// its prompt's, then its reply's as far as steps fed it.
    fn resumes_slot(&self, slot: usize, held: usize, common: usize) -> usize {
        let _ = slot;
        self.resumes(held + 1, common)
    }
    /// Make `staging`, which has room for all of the `held` tokens of `slot`, what a prompt needs that
    /// starts at `at` ([`Self::resumes_slot`]): the reverse of [`Self::commit`]. Asked only of a decoder
    /// that [keeps its slots](Self::keeps_slots).
    fn reload(
        &self,
        slot: usize,
        held: usize,
        staging: usize,
        at: usize,
    ) -> Result<(), GenerateError> {
        Err(GenerateError::Refused(format!(
            "slot {slot}'s first {at} of {held} positions back into staging cache {staging}"
        )))
    }
    /// The furthest position, within its first `common` tokens, that `prompt` can start at by what the
    /// decoder keeps of earlier prompts beside its caches, once [`Self::recall`] has put that into a
    /// staging cache: a multiple of [`Self::chunk_rows`]. 0, the default, is nothing.
    fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        let _ = (prompt, common);
        0
    }
    /// Put what is kept of `prompt` within its first `common` tokens into `staging`, in place of what
    /// that held: the position the prompt goes on from, that [`Self::recalls`] said.
    fn recall(
        &self,
        staging: usize,
        prompt: &[i32],
        common: usize,
    ) -> Result<usize, GenerateError> {
        let _ = (staging, prompt, common);
        Ok(0)
    }
    /// Write a prompt's `tokens` into `staging` from position `start` on; with `last`, they are the
    /// prompt's last, and the token after them is chosen and returned. A prompt's first chunk is at 0,
    /// whatever the staging cache held, or where [`Self::resumes`] said.
    fn chunk(
        &self,
        staging: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError>;
    /// [`Self::chunk`] as long as `go_on` says so, by a decoder that takes several chunks in a call
    /// ([`Self::turn_rows`]): asked between two, and once it does not, the rest are not read. What was is
    /// in the cache, as after a call of those tokens alone.
    fn chunk_while(
        &self,
        staging: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        let _ = go_on;
        self.chunk(staging, tokens, start, last).map(Prompted::All)
    }
    /// Copy the `len` positions prefilled into `staging` to `slot`. Nothing `slot` held before
    /// may be seen by a later step: idle slots have been written to ([`Self::step`]).
    ///
    /// With one slot, the staging cache may be the slot's own cache and this do nothing: a prompt
    /// holds its slot from its first chunk, so the slot is then never live during a chunk.
    fn commit(&self, staging: usize, slot: usize, len: usize) -> Result<(), GenerateError>;
    /// Feed `tokens[s]` at `positions[s]` to every slot `s`, and return the tokens that follow it in
    /// each, chosen by `picks[s]`, a draw a token. Where there are several (a decoder that drafts), the
    /// slot has been fed all of them but the last. Where there are none, the slot's pass is still under
    /// way (a pipeline, whose stages work on different slots at once): the next step is given the same
    /// token and position for it again, unless its request has ended. Every slot's come within
    /// [`Self::slots`] steps. A slot whose pick is `None` is idle: its
    /// cache may be written from the position given on, and what is returned for it is ignored. A step
    /// writes to no staging cache (but see [`Self::commit`] for one slot).
    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError>;
    /// Another token than the one chosen after the token `slot` was fed at `position`, by `pick` from
    /// those `allowed`: `position` is one of those of the slot's last step that gave tokens, or its
    /// prompt's last. What was chosen after it before is forgotten: the slot goes on with this one at
    /// `position + 1`. The default refuses.
    fn choose_again(
        &self,
        slot: usize,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        pick: Pick<'_>,
    ) -> Result<i32, GenerateError> {
        let _ = (slot, position, allowed, pick);
        Err(no_second_choice())
    }
}

pub(crate) fn no_second_choice() -> GenerateError {
    GenerateError::Refused("this model's decoder cannot choose again among some tokens".into())
}

/// Where an idle slot's dummy token is written. An idle slot is retired, or reserved for a prompt
/// still in a staging cache; the commit that makes it live again overwrites it whole, so any
/// position is harmless, but where it [holds a sequence](SlotDecoder::keeps_slots) to go on from. The first is the cheapest: a decoder whose steps attend to a prefix
/// that holds the furthest position is not made to take a longer one.
const IDLE_POSITION: usize = 0;
const IDLE_TOKEN: i32 = 0;

/// How the card's time is shared between decode steps and prompt chunks while both are wanted (the
/// module's documentation says what follows from it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    decode_share: f64,
}

impl Policy {
    /// The largest share decoding may have: past it a long prompt would hardly move.
    pub const MAX_DECODE_SHARE: f64 = 0.9;

    /// Decoding's share of the time while a prompt is being prefilled, 0 to
    /// [`Self::MAX_DECODE_SHARE`]. At 0 a single step runs between two prefill turns.
    pub fn new(decode_share: f64) -> Result<Policy, String> {
        if (0.0..=Self::MAX_DECODE_SHARE).contains(&decode_share) {
            Ok(Policy { decode_share })
        } else {
            Err(format!(
                "a decode share of {decode_share}: 0 to {}",
                Self::MAX_DECODE_SHARE
            ))
        }
    }

    /// The time steps are owed after a prefill turn of `t`.
    fn owed(&self, t: Duration) -> Duration {
        t.mul_f64(self.decode_share / (1.0 - self.decode_share))
    }
}

impl Default for Policy {
    /// Half: a long prompt takes twice its time alone, and the others decode at half their speed.
    fn default() -> Self {
        Policy { decode_share: 0.5 }
    }
}

/// A prompt goes ahead of an earlier one with at most this part of what that one has left to read.
const SHORTER: usize = 4;

/// Whether a card call's error means that no later one can succeed, and why.
pub type IsLost<'a> = &'a dyn Fn(&GenerateError) -> Option<String>;

struct Scheduler<'d, D: SlotDecoder + ?Sized> {
    /// What [`run`] takes.
    is_lost: IsLost<'d>,
    decoder: &'d D,
    policy: Policy,
    now: &'d dyn Fn() -> Duration,
    waiting: VecDeque<Request>,
    /// By staging cache.
    prefills: Vec<Option<Prefill>>,
    /// Prompts set aside part-way, in the slots kept for them.
    parked: Vec<Prefill>,
    /// Requests that have arrived.
    arrived: u64,
    /// The tokens each staging cache holds from position 0 on.
    held: Vec<Vec<i32>>,
    /// By slot.
    live: Vec<Option<Live>>,
    /// The tokens each slot holds from position 0 on, where the decoder keeps them.
    kept: Vec<Vec<i32>>,
    /// When each slot last took a token, in turns of the scheduler; 0 for never.
    used: Vec<u64>,
    turns: u64,
    /// The staging cache whose turn it is, or the first after it that is in use.
    next_staging: usize,
    /// Steps are owed this much time before the next prefill turn, and at least one step.
    owed: Duration,
    step_due: bool,
    /// Why no later card call can succeed.
    lost: Option<String>,
}

impl<'d, D: SlotDecoder + ?Sized> Scheduler<'d, D> {
    fn new(
        decoder: &'d D,
        policy: Policy,
        now: &'d dyn Fn() -> Duration,
        is_lost: IsLost<'d>,
    ) -> Self {
        let stagings = match decoder.in_place() {
            true => decoder.slots(),
            false => decoder.stagings(),
        };
        Scheduler {
            is_lost,
            decoder,
            policy,
            now,
            waiting: VecDeque::new(),
            prefills: (0..stagings).map(|_| None).collect(),
            parked: Vec::new(),
            arrived: 0,
            held: vec![Vec::new(); stagings],
            live: (0..decoder.slots()).map(|_| None).collect(),
            kept: vec![Vec::new(); decoder.slots()],
            used: vec![0; decoder.slots()],
            turns: 0,
            next_staging: 0,
            owed: Duration::ZERO,
            step_due: false,
            lost: None,
        }
    }

    /// A card call failed: is that the call's own failure, or the cards'?
    fn failed(&mut self, e: &GenerateError) {
        self.lost = self.lost.take().or_else(|| (self.is_lost)(e));
    }

    /// Fail every request that is left, and those in `jobs`, where the cards are lost.
    fn give_up(&mut self, why: &str, jobs: &Receiver<Job>) {
        let live = self.live.iter_mut().filter_map(Option::take);
        let prefills = self.prefills.iter_mut().filter_map(Option::take);
        let events = live
            .map(|l| l.request.events)
            .chain(prefills.map(|p| p.request.events))
            .chain(self.parked.drain(..).map(|p| p.request.events))
            .chain(self.waiting.drain(..).map(|r| r.events))
            .chain(jobs.try_iter().map(|j| j.events));
        for e in events {
            let _ = e.send(Event::Failed(format!("the cards are lost: {why}")));
        }
    }

    /// Queue `job`, or refuse it: before it takes a slot, whoever is ahead of it.
    fn arrive(&mut self, job: Job) {
        if let Some(mut request) = Request::new(job, self.decoder.max_len()) {
            request.order = self.arrived;
            self.arrived += 1;
            self.waiting.push_back(request);
        }
    }

    /// Let go of the requests whose clients have left.
    fn drop_gone(&mut self) {
        self.waiting.retain(|r| !r.gone());
        self.parked.retain(|p| !p.request.gone());
        for p in &mut self.prefills {
            p.take_if(|p| p.request.gone());
        }
        for l in &mut self.live {
            l.take_if(|l| l.request.gone());
        }
    }
}

/// Serve `jobs` on `decoder`, up to [`SlotDecoder::slots`] at once, until every sender is gone and
/// every request has ended.
///
/// After a failed card call `is_lost` says whether, and why, no later one can succeed. Then every
/// request fails, those waiting too, and that is the error: only a new process can serve again.
pub fn run<D: SlotDecoder + ?Sized>(
    decoder: &D,
    jobs: Receiver<Job>,
    policy: Policy,
    is_lost: IsLost<'_>,
) -> Result<(), String> {
    let t0 = Instant::now();
    run_by(decoder, jobs, policy, &|| t0.elapsed(), is_lost)
}

/// [`run`] by the clock `now`.
fn run_by<D: SlotDecoder + ?Sized>(
    decoder: &D,
    jobs: Receiver<Job>,
    policy: Policy,
    now: &dyn Fn() -> Duration,
    is_lost: IsLost<'_>,
) -> Result<(), String> {
    let max_len = decoder.max_len();
    assert!(
        decoder.slots() > 0
            && decoder.chunk_rows() > 0
            && (decoder.in_place()
                || (0..decoder.stagings()).any(|s| decoder.staging_len(s) >= max_len)),
        "a decoder has a slot, a chunk size and a staging cache of its {max_len} positions"
    );
    assert!(
        !decoder.parks()
            || (decoder.keeps_slots() && decoder.stagings() == 1 && !decoder.in_place()),
        "a decoder that parks has one staging cache and keeps its slots"
    );
    let mut s = Scheduler::new(decoder, policy, now, is_lost);
    loop {
        // What has arrived, between any two card calls.
        let open = loop {
            match jobs.try_recv() {
                Ok(job) => s.arrive(job),
                Err(TryRecvError::Empty) => break true,
                Err(TryRecvError::Disconnected) => break false,
            }
        };
        s.drop_gone();
        if s.lost.is_none() {
            s.admit();
        }
        if let Some(why) = s.lost.take() {
            s.give_up(&why, &jobs);
            return Err(why);
        }
        if !s.decoding() {
            // Nobody is left to owe steps to.
            (s.owed, s.step_due) = (Duration::ZERO, false);
        }
        match s.turn() {
            Turn::Prefill { staging } => s.prefill(staging),
            Turn::Step => s.step(),
            // Nothing is running, so nothing can be waiting either: every slot and staging cache
            // is free, and a request that fits none of them was refused.
            Turn::Nothing if open => match jobs.recv() {
                Ok(job) => s.arrive(job),
                Err(_) => return Ok(()),
            },
            Turn::Nothing => return Ok(()),
        }
    }
}

#[cfg(test)]
mod tests;
