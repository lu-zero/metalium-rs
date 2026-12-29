//! The scheduler over a decoder whose next token is a hash of every row its sequence's cache holds:
//! a token in a wrong slot, at a wrong position, or a commit of the wrong prompt changes the reply.
//! What each request must be answered is computed apart from the scheduler ([`alone`]).

use std::cell::{Cell, RefCell};
use std::sync::mpsc;

use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

use super::*;
use crate::engine::Finish;

mod endings;
mod replies;
mod resuming;
mod rules;
mod sharing;

const CHUNK: Duration = Duration::from_millis(500);
const COMMIT: Duration = Duration::from_millis(100);
const STEP: Duration = Duration::from_millis(60);
const RELOAD: Duration = Duration::from_millis(100);

/// Token ids are below this; `STOP` ends a reply.
const VOCAB: u64 = 60;
const STOP: u32 = 7;

/// What a cache row holds before anything is written to it.
const UNWRITTEN: i32 = -1;

/// The token after the sequence in `rows`, and the draw it takes where it is sampled.
fn next_token(rows: &[i32], pick: &mut Pick<'_>) -> i32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |x: u64| h = (h ^ x).wrapping_mul(0x0100_0000_01b3).rotate_left(23);
    rows.iter().for_each(|&t| mix(t as u32 as u64));
    if let Sampler::Sample { temperature, .. } = pick.sampler {
        mix(u64::from(temperature.to_bits()));
        mix(u64::from(pick.draws.draw().to_bits()));
    }
    ((h >> 17) % VOCAB) as i32
}

/// The token after the sequence in `rows` among those `allowed`.
fn among(rows: &[i32], allowed: &dyn Fn(usize) -> bool, pick: &mut Pick<'_>) -> i32 {
    let from = next_token(rows, pick) as usize;
    let mut near = (0..VOCAB as usize).map(|i| (from + i) % VOCAB as usize);
    near.find(|&t| allowed(t)).unwrap() as i32
}

/// A bug put into the decoder, as if the scheduler had it: the tests must see each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bug {
    /// A step feeds slot 0's token to slot 1 and the other way round.
    SwappedSlots,
    /// A step writes one position further than asked.
    PositionOff,
    /// A commit goes to the slot after the one asked for.
    CommitElsewhere,
    /// An idle slot's dummy is written to the next slot.
    DummyInANeighbour,
    /// A step also writes to the staging cache (several slots, one of them the staging cache).
    DummyInStaging,
    /// A commit leaves the slot's first row as it was.
    CommitKeepsARow,
    /// Every sampled slot draws from the first live one's draws.
    SharedDraws,
    /// An idle slot's dummy is written at the first position, whatever it holds.
    DummyInAKeptSlot,
    /// A slot is copied back into a staging cache from the one after it.
    ReloadElsewhere,
}

#[derive(Clone, Debug, PartialEq)]
enum Call {
    Chunk {
        staging: usize,
        start: usize,
        tokens: Vec<i32>,
        last: bool,
    },
    Commit {
        staging: usize,
        slot: usize,
        len: usize,
    },
    Reload {
        slot: usize,
        staging: usize,
        at: usize,
    },
    Recall {
        staging: usize,
        at: usize,
    },
    /// The position each live slot was fed at.
    Step(Vec<Option<usize>>),
}

type Act = Box<dyn FnOnce()>;

/// A slot, and the token and position it was fed.
type Fed = (usize, (i32, usize));

struct Script {
    chunk_rows: usize,
    max_len: usize,
    staging: RefCell<Vec<Vec<i32>>>,
    slots: RefCell<Vec<Vec<i32>>>,
    /// A prompt goes on from the last chunk boundary it shares with the one its staging cache holds.
    resumes: bool,
    /// A slot can be copied back into a staging cache.
    keeps: bool,
    /// A prompt part-way into the one staging cache can be set aside in its slot.
    parks: bool,
    /// Prompts kept beside the caches once read, where `Some`.
    recalls: Option<RefCell<Vec<Vec<i32>>>>,
    /// The one slot's cache is the staging cache, as `glimmer::traced::Traced` has it.
    one_cache: bool,
    clock: Cell<Duration>,
    calls: RefCell<Vec<Call>>,
    /// What happens during the call of that number: a request arrives, a client leaves.
    acts: RefCell<Vec<(usize, Act)>>,
    /// Calls that fail.
    fail: Vec<usize>,
    bug: Option<Bug>,
    /// The tokens of a slot a step checks: the one fed and those drafted after it, some of them wrong.
    block: usize,
    /// Prompts are read into their slots, and a step writes to no idle one.
    in_place: bool,
    /// A slot's token takes two steps, a stage of a pipeline each: the slot between them, and what it was fed.
    under_way: Option<RefCell<Option<Fed>>>,
    /// A prompt is read in one call, its chunks each a [`Call`].
    whole: bool,
    /// The slot that entered the first stage last.
    entered: Cell<usize>,
    /// The choices made again.
    again: Cell<usize>,
}

impl Script {
    fn new(slots: usize, chunk_rows: usize, stagings: &[usize], max_len: usize) -> Script {
        Script {
            chunk_rows,
            max_len,
            staging: RefCell::new(stagings.iter().map(|&n| vec![UNWRITTEN; n]).collect()),
            slots: RefCell::new(vec![vec![UNWRITTEN; max_len]; slots]),
            resumes: true,
            keeps: false,
            parks: false,
            recalls: None,
            one_cache: false,
            clock: Cell::new(Duration::ZERO),
            calls: RefCell::default(),
            acts: RefCell::default(),
            fail: Vec::new(),
            bug: None,
            block: 1,
            in_place: false,
            under_way: None,
            whole: false,
            entered: Cell::new(0),
            again: Cell::new(0),
        }
    }

    fn at(&self, call: usize, act: impl FnOnce() + 'static) {
        self.acts.borrow_mut().push((call, Box::new(act)));
    }

    /// The caches prompts are read into.
    fn read_into(&self) -> std::cell::RefMut<'_, Vec<Vec<i32>>> {
        match self.in_place {
            true => self.slots.borrow_mut(),
            false => self.staging.borrow_mut(),
        }
    }

    fn call(&self, call: Call, took: Duration) -> Result<(), GenerateError> {
        let i = self.calls.borrow().len();
        self.calls.borrow_mut().push(call);
        self.clock.set(self.clock.get() + took);
        let (now, later) = self.acts.take().into_iter().partition(|(at, _)| *at == i);
        self.acts.replace(later);
        for (_, act) in now {
            act();
        }
        if self.fail.contains(&i) {
            return Err(GenerateError::Refused(format!("call {i} was made to fail")));
        }
        Ok(())
    }

    fn serve_until(
        &self,
        jobs: mpsc::Receiver<Job>,
        policy: Policy,
        is_lost: IsLost<'_>,
    ) -> Result<(), String> {
        run_by(self, jobs, policy, &|| self.clock.get(), is_lost)
    }

    fn serve(&self, jobs: mpsc::Receiver<Job>, policy: Policy) {
        self.serve_until(jobs, policy, &|_| None).unwrap();
        assert!(self.acts.borrow().is_empty(), "an act never happened");
    }
}

impl SlotDecoder for Script {
    fn slots(&self) -> usize {
        self.slots.borrow().len()
    }
    fn max_len(&self) -> usize {
        // A step's last draft has a row too.
        self.max_len - (self.block - 1)
    }
    fn chunk_rows(&self) -> usize {
        self.chunk_rows
    }
    fn turn_rows(&self, _decoding: bool) -> usize {
        match self.whole {
            true => usize::MAX,
            false => self.chunk_rows,
        }
    }
    fn chunk_while(
        &self,
        staging: usize,
        tokens: &[i32],
        start: usize,
        mut last: Option<Pick<'_>>,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        let chunks = tokens.len().div_ceil(self.chunk_rows);
        let mut next = None;
        for (i, chunk) in tokens.chunks(self.chunk_rows).enumerate() {
            if !go_on() {
                return Ok(Prompted::Part(i * self.chunk_rows));
            }
            let pick = last.take_if(|_| i + 1 == chunks);
            next = self.chunk(staging, chunk, start + i * self.chunk_rows, pick)?;
        }
        Ok(Prompted::All(next))
    }
    fn in_place(&self) -> bool {
        self.in_place
    }
    fn stagings(&self) -> usize {
        self.staging.borrow().len()
    }
    fn staging_len(&self, staging: usize) -> usize {
        self.staging.borrow()[staging].len()
    }
    fn resumes(&self, _held: usize, common: usize) -> usize {
        match self.resumes {
            true => common / self.chunk_rows * self.chunk_rows,
            false => 0,
        }
    }

    fn keeps_slots(&self) -> bool {
        self.keeps
    }

    fn parks(&self) -> bool {
        self.parks
    }

    fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        let Some(kept) = &self.recalls else { return 0 };
        let shared = |k: &Vec<i32>| prompt.iter().zip(k).take_while(|(a, b)| a == b).count();
        let most = kept.borrow().iter().map(shared).max().unwrap_or(0);
        most.min(common) / self.chunk_rows * self.chunk_rows
    }

    fn recall(
        &self,
        staging: usize,
        prompt: &[i32],
        common: usize,
    ) -> Result<usize, GenerateError> {
        let at = self.recalls(prompt, common);
        let failed = self.call(Call::Recall { staging, at }, RELOAD);
        let mut caches = self.read_into();
        caches[staging].fill(UNWRITTEN);
        failed?;
        caches[staging][..at].copy_from_slice(&prompt[..at]);
        Ok(at)
    }

    fn reload(
        &self,
        slot: usize,
        held: usize,
        staging: usize,
        at: usize,
    ) -> Result<(), GenerateError> {
        assert!(at > 0 && at <= held && held <= self.staging.borrow()[staging].len());
        let failed = self.call(Call::Reload { slot, staging, at }, RELOAD);
        let slots = self.slots.borrow();
        let slot = match self.bug {
            Some(Bug::ReloadElsewhere) => (slot + 1) % slots.len(),
            _ => slot,
        };
        let mut caches = self.staging.borrow_mut();
        caches[staging].fill(UNWRITTEN);
        failed?;
        caches[staging][..at].copy_from_slice(&slots[slot][..at]);
        Ok(())
    }

    fn chunk(
        &self,
        staging: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError> {
        let call = Call::Chunk {
            staging,
            start,
            tokens: tokens.to_vec(),
            last: last.is_some(),
        };
        if let Err(e) = self.call(call, CHUNK) {
            // Nothing is known of a staging cache after a chunk that failed.
            self.read_into()[staging].fill(UNWRITTEN);
            return Err(e);
        }
        assert_eq!(start % self.chunk_rows, 0);
        assert!(!tokens.is_empty() && tokens.len() <= self.chunk_rows);
        assert!(last.is_some() || tokens.len() == self.chunk_rows);
        if let (true, Some(under_way)) = (self.in_place, &self.under_way) {
            // Nobody waits for the pass of the sequence that was there.
            under_way.borrow_mut().take_if(|(s, _)| *s == staging);
        }
        let mut caches = self.read_into();
        let rows = &mut caches[staging];
        // Padded to a whole chunk, as a trace's fixed shape is.
        for i in 0..self.chunk_rows.min(rows.len() - start) {
            rows[start + i] = tokens.get(i).copied().unwrap_or(0);
        }
        let whole = &rows[..start + tokens.len()];
        if let (Some(kept), Some(_)) = (&self.recalls, &last) {
            kept.borrow_mut().push(whole.to_vec());
        }
        Ok(last.map(|mut p| next_token(whole, &mut p)))
    }

    fn commit(&self, staging: usize, slot: usize, len: usize) -> Result<(), GenerateError> {
        self.call(Call::Commit { staging, slot, len }, COMMIT)?;
        if self.one_cache || self.in_place {
            return Ok(());
        }
        let mut slots = self.slots.borrow_mut();
        let slot = match self.bug {
            Some(Bug::CommitElsewhere) => (slot + 1) % slots.len(),
            _ => slot,
        };
        let from = usize::from(self.bug == Some(Bug::CommitKeepsARow));
        // Only the prompt's rows are promised: the rest is what no one may read.
        slots[slot][from..].fill(UNWRITTEN);
        slots[slot][from..len].copy_from_slice(&self.staging.borrow()[staging][from..len]);
        Ok(())
    }

    fn choose_again(
        &self,
        slot: usize,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        mut pick: Pick<'_>,
    ) -> Result<i32, GenerateError> {
        self.again.set(self.again.get() + 1);
        let slots = self.slots.borrow();
        let staging = self.staging.borrow();
        // A prompt's end is in the cache it was read into, until it is moved.
        let prompt = match self.calls.borrow().last() {
            Some(Call::Chunk { staging, .. }) => Some(*staging),
            _ => None,
        };
        let rows = match (prompt, self.in_place) {
            (Some(s), false) => &staging[s],
            _ if self.one_cache => &staging[0],
            _ => &slots[slot],
        };
        Ok(among(&rows[..=position], allowed, &mut pick))
    }

    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        let live: Vec<bool> = picks.iter().map(Option::is_some).collect();
        let fed = live.iter().zip(positions).map(|(&l, &p)| l.then_some(p));
        let failed = self.call(Call::Step(fed.collect()), STEP);
        let mut slots = self.slots.borrow_mut();
        let n = slots.len();
        assert!(tokens.len() == n && positions.len() == n && live.contains(&true));
        // An idle slot does not make the step attend further than a live one does, unless it is told
        // where the idle one's sequence ends.
        let furthest = (0..n).filter(|&s| live[s]).map(|s| positions[s]).max();
        assert!(self.keeps || positions.iter().copied().max() == furthest);
        if failed.is_err() {
            // Nothing is known of the slots after a step that failed.
            let written = slots.iter_mut().zip(&live);
            let written = written.filter(|(_, &live)| live || !self.in_place);
            written.for_each(|(s, _)| s.fill(UNWRITTEN));
        }
        failed?;
        // Over a pipeline: the slot in the second stage has its token, and another enters the first. The
        // others are not written to, nor chosen for.
        let mut ends = vec![true; n];
        if let Some(under_way) = &self.under_way {
            let fed = |s: usize| live[s].then_some((tokens[s], positions[s]));
            let mut under_way = under_way.borrow_mut();
            let second = under_way.take().filter(|&(s, _)| live[s]);
            if let Some((s, first)) = second {
                assert_eq!(
                    Some(first),
                    fed(s),
                    "slot {s} fed otherwise the second time"
                );
            }
            let second = second.map(|(s, _)| s);
            ends = (0..n).map(|s| Some(s) == second).collect();
            let from = self.entered.get() + 1;
            let mut next = (from..from + n).map(|s| s % n);
            if let Some(s) = next.find(|&s| live[s] && Some(s) != second) {
                *under_way = Some((s, fed(s).unwrap()));
                self.entered.set(s);
            }
        }
        let mut none = None;
        let mut picks: Vec<_> = (picks.iter_mut().zip(&ends))
            .map(|(p, &ends)| if ends { p.take() } else { none.take() })
            .collect();
        let mut one = self.staging.borrow_mut();
        let caches = if self.one_cache {
            &mut *one
        } else {
            &mut *slots
        };
        let spares = self.in_place && self.bug != Some(Bug::DummyInAKeptSlot);
        for s in (0..n).filter(|&s| if live[s] { ends[s] } else { !spares }) {
            let (mut to, mut at) = (s, positions[s]);
            match self.bug {
                Some(Bug::SwappedSlots) if s < 2 && n > 1 => to = 1 - s,
                Some(Bug::PositionOff) => at = (at + 1) % self.max_len,
                Some(Bug::DummyInANeighbour) if !live[s] => to = (s + 1) % n,
                _ => {}
            }
            if self.bug == Some(Bug::DummyInAKeptSlot) && !live[s] {
                at = 0;
            }
            caches[to][at] = tokens[s];
        }
        if self.bug == Some(Bug::DummyInStaging) {
            for s in (0..n).filter(|&s| !live[s]) {
                one[0][positions[s]] = tokens[s];
            }
            let next = self.choose(&slots, positions, &mut picks)?;
            return Ok(next.into_iter().map(|t| vec![t]).collect());
        }
        let first = self.choose(caches, positions, &mut picks)?;
        let slots = first.into_iter().zip(&mut picks).enumerate();
        Ok(slots
            .map(|(s, (first, pick))| match ends[s] && (live[s] || !spares) {
                true => self.drafted(&mut caches[s], positions[s], first, pick),
                false => Vec::new(),
            })
            .collect())
    }
}

impl Script {
    /// What a slot whose token at `at` is followed by `first` goes on with: as many of the drafts as
    /// are right, each written after it, and the token after them. A wrong draft and the rows after it
    /// stay in the cache.
    fn drafted(
        &self,
        rows: &mut [i32],
        at: usize,
        first: i32,
        pick: &mut Option<Pick<'_>>,
    ) -> Vec<i32> {
        let mut next = vec![first];
        let mut right = true;
        for at in at + 1..at + self.block {
            let last = next[next.len() - 1];
            right &= at % 5 != 0;
            rows[at] = if right { last } else { last + 1 };
            if let (true, Some(pick)) = (right, pick.as_mut()) {
                next.push(next_token(&rows[..=at], pick));
            }
        }
        next
    }

    fn choose(
        &self,
        caches: &[Vec<i32>],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<i32>, GenerateError> {
        let mut shared: Option<Draws> = None;
        let mut next = Vec::new();
        for (s, pick) in picks.iter_mut().enumerate() {
            next.push(match pick {
                // An idle slot's choice: a token that would show, were it used.
                None => 1_000_000,
                Some(p) if self.bug == Some(Bug::SharedDraws) => {
                    let draws = shared.get_or_insert_with(|| p.draws.clone());
                    let sampler = p.sampler;
                    next_token(&caches[s][..=positions[s]], &mut Pick { sampler, draws })
                }
                Some(p) => next_token(&caches[s][..=positions[s]], p),
            });
        }
        Ok(next)
    }
}

/// A request to make.
#[derive(Clone, Debug)]
struct Ask {
    prompt: Vec<u32>,
    max_tokens: usize,
    sampler: Sampler,
}

/// A prompt of `n` tokens that no other seed gives.
fn ask(seed: u32, n: usize, max_tokens: usize) -> Ask {
    let token = |i: u32| (seed.wrapping_mul(31) ^ i.wrapping_mul(2_654_435_761)) % 50_000;
    let sampler = match seed % 3 {
        0 => Sampler::Greedy,
        s => Sampler::Sample {
            temperature: s as f32,
            top_k: None,
            top_p: None,
            seed: u64::from(seed),
        },
    };
    Ask {
        prompt: (0..n as u32).map(token).collect(),
        max_tokens,
        sampler,
    }
}

impl Ask {
    fn job(&self) -> (Job, UnboundedReceiver<Event>) {
        let (events, rx) = unbounded_channel();
        let job = Job {
            prompt: self.prompt.clone(),
            max_tokens: self.max_tokens,
            sampler: self.sampler,
            stops: vec![STOP],
            rules: None,
            cached: Default::default(),
            events,
        };
        (job, rx)
    }
}

/// What `ask` must be answered in a cache of `max_len` positions, whoever else is served.
fn alone(ask: &Ask, max_len: usize) -> Vec<Event> {
    let mut rows: Vec<i32> = ask.prompt.iter().map(|&t| t as i32).collect();
    let mut draws = Draws::new(match ask.sampler {
        Sampler::Sample { seed, .. } => seed,
        Sampler::Greedy => 0,
    });
    let mut events = Vec::new();
    while events.len() < ask.max_tokens && rows.len() <= max_len {
        let mut pick = Pick {
            sampler: &ask.sampler,
            draws: &mut draws,
        };
        let t = next_token(&rows, &mut pick);
        if t as u32 == STOP {
            events.push(Event::End(Finish::Stop));
            return events;
        }
        events.push(Event::Token(t as u32));
        rows.push(t);
    }
    events.push(Event::End(Finish::Length));
    events
}

fn drain(rx: &mut UnboundedReceiver<Event>) -> Vec<Event> {
    std::iter::from_fn(|| rx.try_recv().ok()).collect()
}

/// Serve `asks`, all there from the start, and return each one's events.
fn serve(d: &Script, asks: &[Ask], policy: Policy) -> Vec<Vec<Event>> {
    let (tx, jobs) = mpsc::channel();
    let mut rxs = Vec::new();
    for a in asks {
        let (job, rx) = a.job();
        tx.send(job).unwrap();
        rxs.push(rx);
    }
    drop(tx);
    d.serve(jobs, policy);
    rxs.iter_mut().map(drain).collect()
}

fn mixed_asks() -> Vec<Ask> {
    let lens = [5, 40, 1, 17, 8, 33, 16, 9, 25, 3];
    lens.iter()
        .enumerate()
        .map(|(i, &n)| ask(i as u32 + 1, n, 20 + 3 * i))
        .collect()
}

/// From the calls alone: the most chunks between two tokens of one reply (its slot fed at one
/// position, then at the next), and the most steps between two chunks of one prompt.
fn waits(calls: &[Call]) -> (usize, usize) {
    let (mut chunks, mut steps) = (0, 0);
    for (i, c) in calls.iter().enumerate() {
        let after = &calls[i + 1..];
        match c {
            Call::Step(fed) => {
                let next = after.iter().position(|c| matches!(c, Call::Step(_)));
                let Some(between) = next else { continue };
                let Call::Step(then) = &after[between] else {
                    unreachable!()
                };
                let goes_on = |s: usize| {
                    let moved = |c: &Call| matches!(c, Call::Commit { slot, .. } if *slot == s);
                    fed[s].is_some_and(|p| then[s] == Some(p + 1))
                        && !after[..between].iter().any(moved)
                };
                if (0..fed.len()).any(goes_on) {
                    let chunk = |c: &&Call| matches!(c, Call::Chunk { .. });
                    chunks = chunks.max(after[..between].iter().filter(chunk).count());
                }
            }
            Call::Chunk {
                staging,
                start,
                last: false,
                tokens,
            } => {
                // The staging cache's next chunk: another prompt's where this one's client left.
                let next = after
                    .iter()
                    .position(|c| matches!(c, Call::Chunk { staging: s, .. } if s == staging))
                    .filter(|&i| {
                        matches!(&after[i], Call::Chunk { start: t, .. }
                            if *t == start + tokens.len())
                    });
                let step = |c: &&Call| matches!(c, Call::Step(_));
                steps = steps.max(after[..next.unwrap_or(0)].iter().filter(step).count());
            }
            _ => {}
        }
    }
    (chunks, steps)
}

/// Where each prompt of `calls` began to be read, in order.
fn starts(calls: &[Call]) -> Vec<usize> {
    let mut begins = true;
    let mut out = Vec::new();
    for c in calls {
        if let Call::Chunk { start, last, .. } = c {
            out.extend(begins.then_some(*start));
            begins = *last;
        }
    }
    out
}

/// A reply of `n` tokens that no end id cuts short, so a test can count on its length.
fn talker(from: u32, prompt: usize, n: usize, max_len: usize) -> Ask {
    (from..from + 10_000)
        .map(|seed| ask(seed, prompt, n))
        .find(|a| alone(a, max_len).len() == n + 1)
        .expect("some reply is that long")
}

fn failure(events: &[Event]) -> (&[Event], &str) {
    match events.split_last() {
        Some((Event::Failed(e), before)) => (before, e),
        other => panic!("not a failure: {other:?}"),
    }
}
