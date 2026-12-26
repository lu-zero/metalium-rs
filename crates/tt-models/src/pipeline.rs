//! A layer pipeline over two cards (`docs/guide/multi-card.md`): which chunk of a prompt each
//! card works on, slot by slot ([`Schedule`], which knows nothing of the model), and a decoder in
//! two stages run that way ([`TracedPipeline`]).
//!
//! A model is a list of **stages**, each a run of layers on one card, and a chunk goes through them
//! in order. A looped model names a stage once a pass. In a slot each card runs one stage of one
//! chunk; between slots a stage's results cross to the next stage where that is on the other card.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};
use burn_tt::mesh_pair::{run_slot, send_into, Slot};
use burn_tt::snapshot::Point;
use burn_tt::{InputPayload, OutputPayload, SharedStateTraces, Tt, TtDevice, TtTensor};

use crate::generate::{
    cache_over, check_request, check_sampler, choose_among, choose_on_host, chunk_inputs,
    clear_unprotected_programs, float, float_input, greedy, host_rows, host_tensor, ids, index,
    input, keeps, logits, noted, padded, schedule_from, sequence, snapshot_point, token, try_read,
    with_chunk_reuse, CatchUp, Choices, Chunk, Draws, FixedShapeCache, FixedShapeDecoder,
    GenerateError, Generation, Kept, Key, SampledChoices, Sampler, Shapes, Tokens, TracedBackend,
};
use crate::saved::{self, PageShapes, Saved};
use crate::speculative::{accept, Rounds};

/// One stage of one chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Visit {
    pub chunk: usize,
    pub stage: usize,
}

/// What each card runs, slot by slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    /// The card of each stage.
    pub cards: Vec<usize>,
    pub slots: Vec<[Option<Visit>; 2]>,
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
    /// The shortest schedule of `chunks` chunks over stages on `cards` (0 or 1 each) in which every
    /// chunk starts the same number of slots after the one before, as many as the busier card has
    /// stages: after the first chunks that card never waits.
    pub fn new(cards: &[usize], chunks: usize) -> Schedule {
        assert!(
            !cards.is_empty() && cards.iter().all(|&c| c < 2),
            "stages on two cards: {cards:?}"
        );
        let period = (0..2)
            .map(|c| cards.iter().filter(|&&x| x == c).count())
            .max()
            .unwrap_or(0);
        let mut offsets = Vec::with_capacity(cards.len());
        let last = (cards.len() - 1..)
            .find(|&last| place(cards, period, last, &mut offsets))
            .expect("a slot of each period is free for every stage");
        let mut slots = vec![[None, None]; (chunks.max(1) - 1) * period + last + 1];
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
    fn begun(&self, slot: usize) -> usize {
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
            let mut slot = [None, None];
            slot[cards[stage]] = Some(Visit { chunk, stage });
            slot
        });
        Schedule {
            cards: cards.to_vec(),
            slots: slots.collect(),
        }
    }

    /// The slot of each visit, by chunk then stage; `None` for one that is not there exactly once.
    fn at(&self, chunks: usize) -> Vec<Vec<Option<usize>>> {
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

/// What a stage's pass starts from.
pub enum Enter<B: Backend> {
    /// The tokens' ids `[1, t]`: the first stage.
    Tokens(Tensor<B, 2, Int>),
    /// What the stage before left, `[t, width]` F32 ([`StagedDecoder::width`]).
    Streams(Tensor<B, 2>),
}

/// A run of a decoder's layers, with the cache of those layers alone. Its passes are
/// [`FixedShapeDecoder`]'s, from [`Enter`] to the logits `[1, vocab]`, or before the last stage to
/// the streams `[t, width]` the next one enters with.
pub trait StagedDecoder<B: Backend>: FixedShapeDecoder<B> {
    /// Whether the model's first layers and its last are here.
    fn ends(&self) -> [bool; 2];

    /// The values a token carries from one stage to the next.
    fn width(&self) -> usize;

    /// [`FixedShapeDecoder::chunk_with`] of these layers.
    fn chunk_from(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>);

    /// [`FixedShapeDecoder::step_with`] of these layers.
    fn step_from(
        &self,
        enter: Enter<B>,
        position: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>);

    /// How many tokens the last stage guesses ([`Self::guess`]) for a round of
    /// [`FixedShapeDecoder::held_rows`], one fewer; 0: it guesses none.
    fn guesses(&self) -> usize {
        0
    }

    /// [`Self::chunk_from`] of a stage that guesses, with the token after each row (`next`, `[1, t]`).
    fn chunk_before(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        next: Tensor<B, 2, Int>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let _ = (enter, start, last, next, len, cache);
        unreachable!("{} guesses nothing", std::any::type_name::<Self>())
    }

    /// [`FixedShapeDecoder::round_with`] of these layers.
    fn round_from(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        kept: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let _ = (enter, start, kept, rows, len, cache);
        unreachable!("{} has no pass of guesses", std::any::type_name::<Self>())
    }

    /// [`Self::guesses`] tokens (`[1, 1]` each) after `chosen[last]`, and the new state. `chosen`
    /// (`[1, held_rows]`) are the tokens after each row of the last pass (a round's rows; a chunk's
    /// last token or a step's first), whose first row was at position `start`; those past `last` are
    /// anything.
    fn guess(
        &self,
        chosen: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Vec<Tensor<B, 2, Int>>, Vec<Tensor<B, 4>>) {
        let _ = (chosen, start, last, len, cache);
        unreachable!("{} guesses nothing", std::any::type_name::<Self>())
    }
}

/// The host's times of one slot ([`TracedPipeline::slot_times`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct SlotTime {
    /// The host's work for the slot that both cards waited for: its inputs, where they were not ready.
    pub host: Duration,
    /// Each card's replay, from its start to its end; `None` for an idle card.
    pub replay: [Option<Duration>; 2],
    /// Each card's inputs written before its replay, and its outputs read after it.
    pub write: [Duration; 2],
    pub read: [Duration; 2],
    /// Both cards' inputs written, replays and outputs read.
    pub wall: Duration,
    /// The hop after it, both cards idle; zero without one.
    pub hop: Duration,
    /// Each card's running state kept after it, for a later prompt to go on from, until its copies
    /// are handed over.
    pub kept: [Duration; 2],
}

impl SlotTime {
    /// The least the two replays can have run at the same time: what does not fit in the slot one
    /// after the other.
    pub fn overlap(&self) -> Duration {
        let [a, b] = self.replay.map(Option::unwrap_or_default);
        (a + b).saturating_sub(self.wall)
    }

    /// How much longer one card worked than the other, which waited.
    pub fn difference(&self) -> Duration {
        let [a, b] = self.replay.map(Option::unwrap_or_default);
        a.abs_diff(b)
    }
}

/// A chunk's inputs at `stage`: its tokens, its position and the host's `rows` of it at the first,
/// whose streams are already at the second.
fn chunk_payloads(
    prompt: &[i32],
    chunk: Chunk,
    stage: usize,
    rows: Option<Vec<f32>>,
    guesses: bool,
) -> Vec<Option<InputPayload>> {
    let tokens = match stage {
        0 => padded(prompt, chunk).iter().map(|&t| t as u32).collect(),
        _ => Vec::new(),
    };
    let mut inputs: Vec<_> = chunk_inputs(tokens, chunk).into_iter().map(Some).collect();
    if stage > 0 {
        inputs[0] = None;
    }
    if stage > 0 && guesses {
        // The token after each row; after the prompt's last, not known yet, anything
        // ([`StagedDecoder::guess`] writes that row again).
        let after = prompt[chunk.start + 1..].iter().map(|&t| t as u32);
        let after = after.chain(std::iter::repeat(0)).take(chunk.c).collect();
        inputs.push(Some(InputPayload::Bits(after)));
    }
    inputs.extend(rows.map(|r| Some(InputPayload::F32(r))));
    inputs
}

/// One sequence's cache on a stage's card, and the traces over it.
struct Lane<C> {
    cache: C,
    set: SharedStateTraces<Key>,
    catch_up: RefCell<CatchUp>,
    /// Where its cache can be gone on from: the same positions on both stages.
    kept: RefCell<Kept>,
}

/// One stage on its card: its caches and its traces over them.
struct Stage<'m, M: FixedShapeDecoder<B>, B: TracedBackend> {
    model: &'m M,
    /// A slot's each ([`TracedPipeline::with_slots`]); one for a pipeline of one sequence.
    lanes: Vec<Lane<M::Cache>>,
    /// The second stage's streams a hop writes, by a chunk's rows (`None`: a step's one row):
    /// the input buffer of every trace of that many.
    taken: BTreeMap<Option<usize>, TtTensor>,
    /// The tokens a round takes; 0: it runs none.
    held: usize,
}

/// A stage's pass: its lane, its trace, its inputs (`None`: what is there), and whether its outputs are
/// read.
type Pass = (usize, Key, Vec<Option<InputPayload>>, bool);

/// The name in a snapshot of slot `lane`'s trace of `key`.
fn snapshot_name(lane: usize, key: Key) -> String {
    format!("{lane} {key:?}")
}

/// Both stages of a pipeline loaded at once, each on a thread of its own (in turn where they are on one card):
/// `load(s, device)` is stage `s`. What a card is sent and in which order is as if they were loaded in turn. The
/// first stage's error if both have one.
pub fn load_stages<M: Send, E: Send>(
    devices: [TtDevice; 2],
    load: impl Fn(usize, TtDevice) -> Result<M, E> + Sync,
) -> Result<[M; 2], E> {
    if devices[0] == devices[1] {
        return Ok([load(0, devices[0])?, load(1, devices[1])?]);
    }
    let load = &load;
    let [a, b] = std::thread::scope(|scope| {
        let threads = [0, 1].map(|s| {
            let thread = std::thread::Builder::new().name(format!("load stage {s}"));
            let run = move || load(s, devices[s]);
            thread
                .spawn_scoped(scope, run)
                .expect("a thread to load on")
        });
        threads.map(|t| t.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
    });
    Ok([a?, b?])
}

/// One index, as a trace's input.
fn one(x: usize) -> Option<InputPayload> {
    Some(InputPayload::Bits(vec![x as u32]))
}

/// `sampler`'s token from one row's logits read back: a model that guesses chooses every token so
/// ([`choose_on_host`]), since a round has up to a choice a row, each a pass of its own on the card
/// (~10 ms at 248,320 tokens), and one read brings them all.
fn on_host(
    out: Vec<OutputPayload>,
    sampler: &Sampler,
    draws: &mut Draws,
) -> Result<i32, GenerateError> {
    Ok(choose_on_host(&[&logits(out)?], sampler, draws.uniform()) as i32)
}

/// The rows a pass of `key` enters a stage with, `None` for a step's one; a round's are `held`.
fn rows_of(key: Key, held: usize) -> Option<usize> {
    match key {
        Key::Chunk { c, .. } => Some(c),
        Key::Round(_) => Some(held),
        _ => None,
    }
}

/// What the host knows of the sequence in a pipeline's caches.
#[derive(Default)]
struct Sequence {
    /// Its tokens, as far as they were fed: what a pass's host rows are computed after.
    history: Mutex<Vec<i32>>,
    /// The first position of a round whose tokens are not settled yet.
    pending: Cell<Option<usize>>,
    /// The first position of the last pass's rows a guess can be made after, and how many there are.
    seen: Cell<Option<(usize, usize)>>,
    /// The last pass, whose logits of those rows the last stage's card still has.
    chose: Cell<Option<Key>>,
    /// The tokens the last round chose that the caller has not asked for: a position, and the tokens
    /// from there on.
    ahead: RefCell<Option<(usize, Vec<i32>)>>,
}

impl Sequence {
    /// The token after `fed` at `position`, where the last round chose both.
    fn already_chosen(&self, fed: i32, position: usize) -> Option<i32> {
        let ahead = self.ahead.borrow();
        let (from, tokens) = ahead.as_ref()?;
        let i = position.checked_sub(*from)?;
        (tokens.get(i) == Some(&fed)).then(|| tokens.get(i + 1).copied())?
    }

    /// How many of the pending round's tokens come before `position`, the ones kept, of a round of
    /// `rows`; 0 without one.
    fn kept_before(&self, position: usize, rows: usize) -> Result<usize, GenerateError> {
        let Some(start) = self.pending.get() else {
            return Ok(0);
        };
        let kept = position.checked_sub(start);
        kept.filter(|&k| k <= rows).ok_or_else(|| {
            GenerateError::Refused(format!("position {position} after a round from {start}"))
        })
    }

    /// A pass or a prompt replaces what is in the caches: nothing said of them before holds.
    fn leave(&self) {
        self.pending.set(None);
        self.seen.set(None);
        self.chose.set(None);
        *self.ahead.borrow_mut() = None;
    }
}

/// What became of a prompt's tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prompted<T> {
    /// All were read, and this came of them.
    All(T),
    /// The first so many were, whole chunks; nobody waits for the rest.
    Part(usize),
}

/// A pass between its two stages: what the second is run with. A round's tokens, or a step's one.
struct Entered {
    lane: usize,
    tokens: Vec<i32>,
    position: usize,
    /// How many of the round before it are kept; `None` for a step.
    kept: Option<usize>,
}

/// A decoder in two stages, each on a card of one mesh pair (`burn_tt::mesh_pair`), its traces
/// captured once and replayed for any prompt. A prompt's chunks overlap: while the second card runs
/// a chunk's later layers, the first runs the next chunk's earlier ones ([`Schedule`]). A decode step
/// is the two stages in turn. The other way to use two cards, every layer on both
/// (`burn_tt::Topology::TensorParallel`), is [`crate::generate::TracedGenerator`]'s; this one is
/// chosen by loading the model as stages.
///
/// The last stage chooses the token on its card: greedily in its own trace, or by a request's
/// sampler from the logits that trace leaves ([`Self::prefill_token_with`]).
pub struct TracedPipeline<'m, M: FixedShapeDecoder<B>, B: TracedBackend = Tt> {
    stages: [Stage<'m, M, B>; 2],
    devices: [TtDevice; 2],
    shapes: Shapes,
    /// By lane.
    sequences: Vec<Sequence>,
    /// The slot's pass between its two stages, and the slot that entered last ([`Self::step_slots`]).
    under_way: RefCell<Option<Entered>>,
    entered: Cell<usize>,
    times: RefCell<Vec<SlotTime>>,
    /// The sampled choices captured after the last stage's traces, on its card.
    choices: SampledChoices,
    /// Earlier sequences ([`Self::keep_sequences`]).
    saved: RefCell<Saved>,
    /// The rounds run and the tokens they chose.
    rounds: Cell<Rounds>,
}

impl<'m, B: TracedBackend, M: StagedDecoder<B> + Sync> TracedPipeline<'m, M, B> {
    /// Capture each of `models`' steps and chunks on its card, `devices[0]` the first stage's.
    pub fn new(
        models: [&'m M; 2],
        shapes: &Shapes,
        devices: [TtDevice; 2],
    ) -> Result<Self, GenerateError>
    where
        M::Cache: Send,
    {
        Self::with_slots(models, shapes, devices, 1)
    }

    /// [`Self::new`] for `slots` sequences at once, each with its own caches and its own traces over them:
    /// its prompts are read there ([`Self::prefill_slot`]) and decoded there, two slots overlapped, one in
    /// each stage ([`Self::step_slots`]). Each step is captured for every slot in turn, and all before any
    /// slot's chunks: their programs then lie where the first slot's do, and going from one to another puts
    /// back no more than one slot's own steps do. The
    /// calls that name no slot are of slot 0.
    pub fn with_slots(
        models: [&'m M; 2],
        shapes: &Shapes,
        devices: [TtDevice; 2],
        slots: usize,
    ) -> Result<Self, GenerateError>
    where
        M::Cache: Send,
    {
        let lanes = slots.max(1);
        let ends = models.map(|m| m.ends());
        if ends != [[true, false], [false, true]] || models[0].width() != models[1].width() {
            return Err(GenerateError::Refused(format!(
                "a pipeline of two stages takes a model's first layers, then its last: {ends:?}"
            )));
        }
        if models.iter().any(|m| m.has_fresh_state()) {
            return Err(GenerateError::Refused(
                "a pipeline of a decoder that starts a prompt apart from its first chunk".into(),
            ));
        }
        if models[1].host_rows() > 0 {
            return Err(GenerateError::Refused(
                "a pipeline whose second stage takes the host's rows".into(),
            ));
        }
        let (rows, guesses) = (models.map(|m| m.held_rows()), models[1].guesses());
        if guesses > 0 && rows != [guesses + 1; 2] {
            return Err(GenerateError::Refused(format!(
                "{guesses} guesses a round, in stages whose rounds take {rows:?} tokens"
            )));
        }
        let shapes = shapes.rounded(|l| models[0].length_block(l)).checked()?;
        // Propagate each model's contract (or any caller-scoped `with_numerics` when the model
        // leaves it to the device) into the thread that builds its stage: `with_numerics` is
        // thread-local.
        let numerics = [0, 1].map(|s| {
            models[s]
                .numerics()
                .or_else(|| burn_tt::numerics(devices[s]).ok())
        });
        let stage = |s: usize| {
            let build = || Stage::kept(models[s], s, &shapes, guesses, lanes, &devices[s]);
            match numerics[s] {
                Some(n) => burn_tt::with_numerics(n, build),
                None => build(),
            }
        };
        // `burn_tt::profile::section` (`TT_SECTIONS=1`) uses a process-wide current section name,
        // and two stages on the same `TtDevice` would collide on its single capture slot; build
        // sequentially in those cases and concurrently across the two cards otherwise.
        let stages = if devices[0] == devices[1] || burn_tt::profile::sections_on() {
            [stage(0)?, stage(1)?]
        } else {
            let [s0, s1] = std::thread::scope(|scope| {
                let h0 = std::thread::Builder::new()
                    .name("pipeline stage 0".into())
                    .spawn_scoped(scope, || stage(0))
                    .expect("spawn pipeline stage 0 thread");
                let h1 = std::thread::Builder::new()
                    .name("pipeline stage 1".into())
                    .spawn_scoped(scope, || stage(1))
                    .expect("spawn pipeline stage 1 thread");
                let r0 = h0.join();
                let r1 = h1.join();
                let r0 = r0.unwrap_or_else(|e| std::panic::resume_unwind(e));
                let r1 = r1.unwrap_or_else(|e| std::panic::resume_unwind(e));
                [r0, r1]
            });
            [s0?, s1?]
        };
        Ok(Self {
            stages,
            devices,
            shapes,
            sequences: (0..lanes).map(|_| Sequence::default()).collect(),
            under_way: RefCell::new(None),
            entered: Cell::new(0),
            times: RefCell::new(Vec::new()),
            choices: SampledChoices::new(),
            saved: RefCell::default(),
            rounds: Cell::default(),
        })
    }

    /// How many tokens [`Self::decode_token_with`] guesses at a time; 0: it runs a step a token.
    pub fn guesses(&self) -> usize {
        self.stages[1].model.guesses()
    }

    /// The rounds run so far and the tokens they chose, those the caller did not ask for included.
    pub fn rounds(&self) -> Rounds {
        self.rounds.get()
    }

    /// The cache's positions.
    pub fn max_len(&self) -> usize {
        self.shapes.max_len
    }

    /// As [`crate::generate::TracedGenerator::set_sampler_capture`]. Dev-facing.
    #[doc(hidden)]
    pub fn set_sampler_capture(&self, on: bool) {
        self.choices.set_capture(on);
    }

    /// As [`crate::generate::TracedGenerator::sampler_traces`].
    pub fn sampler_traces(&self) -> (usize, usize) {
        self.choices.counts()
    }

    pub fn shapes(&self) -> &Shapes {
        &self.shapes
    }

    /// Each card's traces' room ([`burn_tt::SetFootprint`]).
    pub fn footprint(&self) -> Result<[burn_tt::SetFootprint<String>; 2], GenerateError> {
        let [a, b] = &self.stages;
        Ok([a.footprint()?, b.footprint()?])
    }

    /// A line a trace: its card, its fullest unit's program-cache bytes, its stream's GDDR and the
    /// programs a replay writes back into the cache.
    pub fn fit_report(&self) -> Result<String, GenerateError> {
        let mut out = String::new();
        for (card, set) in self.footprint()?.iter().enumerate() {
            for (name, units) in &set.traces {
                let units = || units.iter().flatten();
                let held = units().map(|f| f.cache_held_bytes).max().unwrap_or(0);
                let cache = units().map(|f| f.cache_bytes).max().unwrap_or(0);
                let gddr: u64 = units().map(|f| f.gddr_bytes).sum();
                let restores: u64 = units().map(|f| f.stream_restores as u64).sum();
                out += &format!(
                    "FIT card {card}, {name}: {held} of {cache} program bytes on the fullest unit, \
                     {:.2} GB of trace, {restores} program restores a replay\n",
                    gddr as f64 / 1e9
                );
            }
        }
        Ok(out)
    }

    /// The slots since the last prompt began, in order: the prompt's, then each step's two, or a
    /// round's three (its guesses on the second card, then the two stages).
    pub fn slot_times(&self) -> Vec<SlotTime> {
        self.times.borrow().clone()
    }

    /// Feed `prompt` from position 0: the logits after its last token.
    pub fn prefill(&self, prompt: &[i32]) -> Result<Vec<f32>, GenerateError> {
        logits(self.prompt(0, prompt, 0, &[0], None)?)
    }

    /// As [`crate::generate::TracedGenerator::resumes`].
    pub fn resumes(&self, common: usize) -> usize {
        self.resumes_slot(0, common)
    }

    /// [`Self::resumes`] for a prompt read into `slot`, whose last one began with the same `common` tokens.
    pub fn resumes_slot(&self, slot: usize, common: usize) -> usize {
        let largest = self.shapes.largest_chunk();
        let [a, b] = [0, 1].map(|s| {
            self.stages[s].lanes[slot]
                .kept
                .borrow()
                .resumes(common, largest)
        });
        // They differ where a prompt failed between the two.
        match a == b {
            true => a,
            false => 0,
        }
    }

    /// As [`crate::generate::TracedGenerator::keep_sequences`], in `bytes` of each card.
    pub fn keep_sequences(&self, bytes: u64) -> Result<usize, GenerateError> {
        let chunk = self.shapes.largest_chunk();
        let shapes = [0, 1].map(|s| PageShapes::of::<B, _>(&self.stages[s].lanes[0].cache, chunk));
        self.saved.borrow_mut().leave_card();
        let Some(room) = saved::room(&shapes, bytes, self.shapes.max_len / chunk) else {
            return Ok(0);
        };
        let caches = shapes.into_iter().flatten().zip(&self.devices);
        let caches = caches
            .map(|(s, d)| s.make::<B>(room, d))
            .collect::<Result<_, _>>()?;
        self.saved.borrow_mut().keep_on_card(chunk, caches);
        Ok(room[0] * chunk)
    }

    /// As [`crate::generate::TracedGenerator::keep_on_host`], both cards' in `bytes`.
    pub fn keep_on_host(&self, bytes: u64) -> Result<usize, GenerateError> {
        let chunk = self.shapes.largest_chunk();
        let lanes = [0, 1].map(|s| &self.stages[s].lanes[0]);
        let shapes = lanes.map(|l| PageShapes::of::<B, _>(&l.cache, chunk));
        let of = lanes.map(|l| &l.set);
        let least = self.shapes.max_len / chunk;
        let mut saved = self.saved.borrow_mut();
        Ok(saved.keep_on_host(chunk, shapes.into(), bytes, least, &of)? * chunk)
    }

    /// Keep the prompt just read into `lane` ([`Self::keep_sequences`]).
    fn save(&self, lane: usize) {
        let [mut a, mut b] = [0, 1].map(|s| self.stages[s].lanes[lane].kept.borrow_mut());
        let mut of = [
            (&self.stages[0].lanes[lane].set, &mut *a),
            (&self.stages[1].lanes[lane].set, &mut *b),
        ];
        let history = self.sequences[lane].history.lock().unwrap();
        self.saved.borrow_mut().save(&history, &mut of);
    }

    /// As [`crate::generate::TracedGenerator::recalls`].
    pub fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        self.saved.borrow().furthest(prompt, common)
    }

    /// As [`crate::generate::TracedGenerator::recall`].
    pub fn recall(&self, prompt: &[i32], common: usize) -> Result<usize, GenerateError> {
        self.recall_slot(0, prompt, common)
    }

    /// [`Self::recall`] into `slot`.
    pub fn recall_slot(
        &self,
        slot: usize,
        prompt: &[i32],
        common: usize,
    ) -> Result<usize, GenerateError> {
        let mut saved = self.saved.borrow_mut();
        if saved.is_empty() {
            return Ok(0);
        }
        let mut history = self.sequences[slot].history.lock().unwrap();
        let live = std::mem::take(&mut *history);
        let live = live.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let [mut a, mut b] = [0, 1].map(|s| self.stages[s].lanes[slot].kept.borrow_mut());
        let mut of = [
            (&self.stages[0].lanes[slot].set, &mut *a),
            (&self.stages[1].lanes[slot].set, &mut *b),
        ];
        let loaded = saved.load(prompt, common, live, &mut of);
        match loaded {
            Ok(at) => *history = prompt[..at].to_vec(),
            Err(_) => [a, b].iter_mut().for_each(|k| k.forget()),
        }
        loaded
    }

    /// As [`crate::generate::TracedGenerator::prefill_on`], the chunks of `tokens` overlapped as a
    /// prompt's: the fewer the calls a prompt is fed in, the more of them overlap.
    pub fn prefill_on(
        &self,
        tokens: &[i32],
        start: usize,
        pick: Option<(&Sampler, &mut Draws)>,
    ) -> Result<Option<i32>, GenerateError> {
        self.prefill_slot(0, tokens, start, pick)
    }

    /// [`Self::prefill_on`] into `slot`. A pass of the sequence it held that is between the stages is
    /// dropped: nobody waits for it.
    pub fn prefill_slot(
        &self,
        slot: usize,
        tokens: &[i32],
        start: usize,
        pick: Option<(&Sampler, &mut Draws)>,
    ) -> Result<Option<i32>, GenerateError> {
        match self.prefill_while(slot, tokens, start, pick, &|| true)? {
            Prompted::All(next) => Ok(next),
            Prompted::Part(n) => unreachable!("{n} tokens read, and none refused"),
        }
    }

    /// [`Self::prefill_slot`] as long as `go_on` says so, which is asked before each chunk enters the first
    /// stage. Once it does not, those begun go through both, and what was read is kept as a prompt of so
    /// many tokens is: a later one goes on from it.
    pub fn prefill_while(
        &self,
        slot: usize,
        tokens: &[i32],
        start: usize,
        pick: Option<(&Sampler, &mut Draws)>,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Option<i32>>, GenerateError> {
        if let Some((sampler, _)) = &pick {
            check_sampler(sampler)?;
        }
        let which: &[usize] = match &pick {
            Some((sampler, _)) if !sampler.draws() => &[1],
            Some(_) if self.guesses() > 0 => &[0],
            _ => &[],
        };
        let out = match self.prompt_while(slot, tokens, start, which, None, go_on)? {
            Prompted::All(out) => out,
            Prompted::Part(n) => {
                self.save(slot);
                return Ok(Prompted::Part(n));
            }
        };
        let Some((sampler, draws)) = pick else {
            return Ok(Prompted::All(None));
        };
        if !sampler.draws() {
            let picked = token(out)?;
            self.save(slot);
            return Ok(Prompted::All(Some(picked)));
        }
        self.save(slot);
        if self.guesses() > 0 {
            return on_host(out, sampler, draws).map(|t| Prompted::All(Some(t)));
        }
        let chunks = schedule_from(start, tokens.len(), &self.shapes.chunks);
        let last = *chunks.last().expect("a prompt has a chunk");
        let len = self.shapes.chunk_len(last);
        self.choose(slot, Key::Chunk { c: last.c, len }, sampler, draws)
            .map(|t| Prompted::All(Some(t)))
    }

    /// Feed `prompt` from position 0: the greedy token after its last, chosen on the card.
    pub fn prefill_token(&self, prompt: &[i32]) -> Result<i32, GenerateError> {
        token(self.prompt(0, prompt, 0, &[1], None)?)
    }

    /// [`Self::prefill`] in the slots of `plan`, whatever it would compute ([`Schedule::check`] is the
    /// caller's): a gate's other schedules, the wrong ones it must tell from the right one included.
    #[doc(hidden)]
    pub fn probe_prefill_on(
        &self,
        prompt: &[i32],
        plan: Schedule,
    ) -> Result<Vec<f32>, GenerateError> {
        logits(self.prompt(0, prompt, 0, &[0], Some(plan))?)
    }

    /// One token at `position`, every earlier one already fed: the logits after it.
    pub fn decode(&self, token: i32, position: usize) -> Result<Vec<f32>, GenerateError> {
        logits(self.step(token, position, &[0])?)
    }

    /// [`Self::decode`]'s greedy token, chosen on the card.
    pub fn decode_token(&self, fed: i32, position: usize) -> Result<i32, GenerateError> {
        token(self.step(fed, position, &[1])?)
    }

    /// [`Self::prefill_token`] choosing by `sampler`, a sampler's noise read from `draws`: a request's
    /// sampling, on the last stage's card from the logits where its trace left them, the choice
    /// captured after that trace at its first sampled pick, only the token read back; for a model that
    /// guesses, on the host ([`on_host`]).
    pub fn prefill_token_with(
        &self,
        prompt: &[i32],
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        let picked = self.prefill_on(prompt, 0, Some((sampler, draws)))?;
        Ok(picked.expect("a prompt has a chunk"))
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

    /// A round: the guesses after `fed`, the token at `position`, then `fed` and they through both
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
    fn guess(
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
        let out = self.slot([None, Some((lane, key, inputs, true))], &which, t0)?;
        let mut tokens = vec![fed];
        for guess in out.expect("the guesses") {
            tokens.push(token(vec![guess])?);
        }
        Ok(Some(tokens))
    }

    /// The choices of a round of `tokens` in `lane` from what its last stage gave (every row's logits
    /// where `sampler` draws, else its greedy tokens), a draw each as a step's, until one is not the
    /// guess.
    fn chosen(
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
        };
        let next = accept(&tokens[1..], |row| of.choose(row, sampler, draws));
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

    /// `tokens` from `position` through both stages at once, the tokens of the round before it that are
    /// kept settled first; the last stage's output `which`: 0 its logits, 1 its greedy tokens.
    fn pass(
        &self,
        tokens: &[i32],
        position: usize,
        which: usize,
    ) -> Result<Vec<OutputPayload>, GenerateError> {
        let t0 = Instant::now();
        let (entered, first) = self.enter(0, tokens.to_vec(), position)?;
        self.slot([Some(first), None], &[], t0)?;
        let t0 = Instant::now();
        let out = self.slot([None, Some(self.second(&entered))], &[which], t0)?;
        self.arrive(&entered);
        out.ok_or_else(|| GenerateError::Refused("a pass without the last stage's output".into()))
    }

    /// What the first stage runs of a round of `tokens` in `lane` from `position` ([`Self::pass`]), or
    /// of a step of one. Until the second stage has run ([`Self::arrive`]) nothing is known of the
    /// caches; an error leaves it so.
    fn enter(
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
            stage.lanes[lane].kept.borrow_mut().leave();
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
            let rows = host_rows(model, &history, &tokens, tokens.len());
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
        Ok((entered, (lane, key, first, false)))
    }

    /// What the second stage runs of the pass that `entered`.
    fn second(&self, entered: &Entered) -> Pass {
        let mut inputs = vec![None, one(entered.position)];
        inputs.extend(entered.kept.map(one));
        (entered.lane, self.key_of(entered), inputs, true)
    }

    /// Both stages have run the pass that `entered`.
    fn arrive(&self, entered: &Entered) {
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

    /// Before a step at `position` in `lane`: the pending round's tokens before it settled on both cards.
    fn settle(&self, lane: usize, position: usize) -> Result<(), GenerateError> {
        let sequence = &self.sequences[lane];
        let kept = sequence.kept_before(position, self.guesses() + 1)?;
        if sequence.pending.take().is_some() {
            for stage in &self.stages {
                let kept = vec![InputPayload::Bits(vec![kept as u32])];
                stage.trace(lane, Key::Settle)?.run_outputs(kept, &[])?;
            }
        }
        Ok(())
    }

    /// Sequences decoded at once ([`Self::with_slots`]).
    pub fn slots(&self) -> usize {
        self.sequences.len()
    }

    /// Whether `slot`'s pass is between the two stages.
    pub fn is_under_way(&self, slot: usize) -> bool {
        self.under_way
            .borrow()
            .as_ref()
            .is_some_and(|e| e.lane == slot)
    }

    /// One slot's pass through the second stage, and another's through the first beside it. `fed[s]`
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
        let ends = self.under_way.borrow_mut().take().filter(same);
        let ending = ends.as_ref().map(|e| e.lane);
        let from = self.entered.get() + 1;
        let next = (from..from + slots).map(|s| s % slots);
        let next = next.filter(|&s| Some(s) != ending);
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
        let mut pick = ending.and_then(|s| picks[s].take());
        let which = usize::from(!pick.as_ref().is_some_and(|(sampler, _)| sampler.draws()));
        let second = ends.as_ref().map(|e| self.second(e));
        let mut out = vec![Vec::new(); slots];
        if first.is_none() && second.is_none() {
            return Ok(out);
        }
        let read = self.slot([first, second], &[which], Instant::now())?;
        if let (Some(e), Some(read), Some((sampler, draws))) = (&ends, read, pick.as_mut()) {
            self.arrive(e);
            out[e.lane] = self.chosen(e.lane, &e.tokens, read, sampler, draws)?;
        }
        *self.under_way.borrow_mut() = entered;
        Ok(out)
    }

    /// `sampler`'s token from the logits the last stage's trace of `key` left on its card.
    fn choose(
        &self,
        lane: usize,
        key: Key,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        let trace = self.stages[1].lanes[lane]
            .set
            .get(key)
            .ok_or_else(|| GenerateError::Refused(format!("no trace of {key:?}")))?;
        self.choices.choose(trace, sampler, draws)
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
            Some((self.stages[1].lanes[slot].set.get(key)?, [row, rows]))
        });
        let (trace, row) = of.ok_or_else(|| {
            GenerateError::Refused(format!(
                "another choice after position {position} of slot {slot}"
            ))
        })?;
        choose_among(trace, row, allowed, sampler, draws)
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

    /// `tokens` from position `start` on ([`Self::prefill_on`]) through both stages, as [`Schedule`]
    /// orders their chunks: outputs `which` of the last chunk's last stage. `plan`: a gate's schedule
    /// instead.
    fn prompt(
        &self,
        lane: usize,
        tokens: &[i32],
        start: usize,
        which: &[usize],
        plan: Option<Schedule>,
    ) -> Result<Vec<OutputPayload>, GenerateError> {
        match self.prompt_while(lane, tokens, start, which, plan, &|| true)? {
            Prompted::All(out) => Ok(out),
            Prompted::Part(n) => unreachable!("{n} tokens read, and none refused"),
        }
    }

    /// [`Self::prompt`] as long as `go_on` says so ([`Self::prefill_while`]).
    fn prompt_while(
        &self,
        lane: usize,
        tokens: &[i32],
        start: usize,
        which: &[usize],
        plan: Option<Schedule>,
        go_on: &dyn Fn() -> bool,
    ) -> Result<Prompted<Vec<OutputPayload>>, GenerateError> {
        // Until every token is fed, the sequence is the one before `start`.
        let mut whole = {
            let mut history = self.sequences[lane].history.lock().unwrap();
            let whole = sequence(&history, tokens, start, &self.shapes)?;
            history.truncate(start);
            whole
        };
        let prompt = &whole[..];
        self.under_way.borrow_mut().take_if(|e| e.lane == lane);
        // The running state is put back where it was at `start`: nothing is pending there.
        self.sequences[lane].leave();
        let guesses = self.guesses() > 0;
        self.stages[0].model.prefetch_host_rows(prompt);
        for stage in &self.stages {
            let mut kept = stage.lanes[lane].kept.borrow_mut();
            kept.go_to(&stage.lanes[lane].set, start)?;
            kept.leave();
        }
        let largest = self.shapes.largest_chunk();
        let chunks = schedule_from(start, tokens.len(), &self.shapes.chunks);
        let plan = plan.unwrap_or_else(|| Schedule::new(&[0, 1], chunks.len()));
        self.times.borrow_mut().clear();
        let model = self.stages[0].model;
        // The chunk that enters the first stage in slot `i`, and the host's rows of it.
        let enters = |i: usize| plan.slots.get(i)?.iter().flatten().find(|v| v.stage == 0);
        let rows = |v: &Visit| {
            let chunk = chunks[v.chunk];
            let fed = &prompt[chunk.start..chunk.start + chunk.n];
            host_rows(model, &prompt[..chunk.start], fed, chunk.c)
        };
        // The chunks that are read: all, or those begun when nobody wanted the rest.
        let mut read = chunks.len();
        let out = std::thread::scope(|scope| {
            let mut out = None;
            // Each chunk's rows are made while the slot before it runs: made between slots, both
            // cards wait for them.
            let mut ahead = enters(0).map(|v| scope.spawn(move || rows(v)));
            for (i, slot) in plan.slots.iter().enumerate() {
                if read == chunks.len() && plan.begun(i) < read && !go_on() {
                    read = plan.begun(i);
                    // The first stage is there already, and can be gone on from there.
                    if let Some(last) = read.checked_sub(1) {
                        let (of, end) = (&self.stages[0].lanes[lane], chunks[last]);
                        let end = end.start + end.n;
                        of.kept.borrow_mut().arrived(&of.set, end, true)?;
                    }
                }
                let slot = slot.map(|v| v.filter(|v| v.chunk < read));
                if slot.iter().flatten().next().is_none() {
                    break;
                }
                let t0 = Instant::now();
                let mut made = ahead
                    .take()
                    .and_then(|made| made.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
                ahead = enters(i + 1).map(|v| scope.spawn(move || rows(v)));
                let passes = slot.map(|v| {
                    v.map(|v| {
                        let chunk = chunks[v.chunk];
                        let key = Key::Chunk {
                            c: chunk.c,
                            len: self.shapes.chunk_len(chunk),
                        };
                        let reads = v.chunk + 1 == chunks.len() && v.stage == 1;
                        let rows = if v.stage == 0 { made.take() } else { None };
                        (
                            lane,
                            key,
                            chunk_payloads(prompt, chunk, v.stage, rows, guesses),
                            reads,
                        )
                    })
                });
                out = self.slot(passes, which, t0)?.or(out);
                // Between two slots: the next runs each stage's next chunk over the state.
                for v in slot.iter().flatten() {
                    let (of, chunk) = (&self.stages[v.stage].lanes[lane], chunks[v.chunk]);
                    let t0 = Instant::now();
                    of.kept.borrow_mut().arrived(
                        &of.set,
                        chunk.start + chunk.n,
                        keeps(&chunks[..read], v.chunk, largest),
                    )?;
                    if let Some(time) = self.times.borrow_mut().last_mut() {
                        time.kept[v.stage] = t0.elapsed();
                    }
                }
            }
            Ok::<_, GenerateError>(out)
        })?;
        if read < chunks.len() {
            let n = chunks[..read].iter().map(|c| c.n).sum();
            whole.truncate(start + n);
            *self.sequences[lane].history.lock().unwrap() = whole;
            return Ok(Prompted::Part(n));
        }
        self.sequences[lane].seen.set(Some((whole.len() - 1, 1)));
        let last = *chunks.last().expect("a prompt has a chunk");
        let (c, len) = (last.c, self.shapes.chunk_len(last));
        self.sequences[lane].chose.set(Some(Key::Chunk { c, len }));
        *self.sequences[lane].history.lock().unwrap() = whole;
        Ok(Prompted::All(out.expect("a prompt has a chunk")))
    }

    /// One token through both stages in turn: outputs `which` of the last.
    fn step(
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
        self.slot([Some(first), None], &[], t0)?;
        let t0 = Instant::now();
        let out = self.slot([None, Some(self.second(&entered))], which, t0)?;
        self.arrive(&entered);
        if self.stages[0].model.host_rows() > 0 {
            self.sequences[0].history.lock().unwrap().push(token);
        }
        Ok(out.expect("the last stage's output"))
    }

    /// One slot: each card's pass, if it has one, at once, then the first stage's streams sent to the
    /// second's card. The outputs `which` of the pass that reads them. The host began on its inputs at
    /// `began`.
    fn slot(
        &self,
        passes: [Option<Pass>; 2],
        which: &[usize],
        began: Instant,
    ) -> Result<Option<Vec<OutputPayload>>, GenerateError> {
        let mut slots = [None, None];
        let mut sent = None;
        let mut reads = false;
        for (s, pass) in passes.into_iter().enumerate() {
            let Some((lane, key, inputs, read)) = pass else {
                continue;
            };
            let trace = self.stages[s].trace(lane, key)?;
            if s == 0 {
                sent = Some((key, trace));
            }
            reads |= read;
            slots[s] = Some(Slot {
                trace,
                inputs,
                outputs: if read { which } else { &[] },
            });
        }
        let t0 = Instant::now();
        let runs = run_slot(self.devices, slots)?;
        let mut time = SlotTime {
            host: t0 - began,
            replay: [0, 1].map(|c| runs[c].as_ref().map(|r| r.replay)),
            write: [0, 1].map(|c| runs[c].as_ref().map_or(Duration::ZERO, |r| r.write)),
            read: [0, 1].map(|c| runs[c].as_ref().map_or(Duration::ZERO, |r| r.read)),
            wall: t0.elapsed(),
            hop: Duration::ZERO,
            kept: [Duration::ZERO; 2],
        };
        if let Some((key, trace)) = sent {
            let t0 = Instant::now();
            let into = self.stages[1].taken[&self.stages[0].rows_of(key)].clone();
            send_into(&[trace.output_tensor(0)?], &[into])?;
            time.hop = t0.elapsed();
        }
        self.times.borrow_mut().push(time);
        let [_, last] = runs;
        Ok(last.filter(|_| reads).map(|r| r.outputs))
    }
}

impl<'m, B: TracedBackend, M: StagedDecoder<B>> Stage<'m, M, B> {
    /// [`Stage::build`], kept for the next process ([`burn_tt::snapshot`]) once what it made in passing
    /// is gone from the card.
    fn kept(
        model: &'m M,
        s: usize,
        shapes: &Shapes,
        guesses: usize,
        lanes: usize,
        device: &TtDevice,
    ) -> Result<Self, GenerateError> {
        let (stage, point) = Self::build(model, s, shapes, guesses, lanes, device)?;
        if let Some(point) = point {
            B::sync(device)
                .map_err(|e| GenerateError::Refused(format!("stage {s}, its build: {e:?}")))?;
            stage.keep(point);
        }
        Ok(stage)
    }

    /// Stage `s` of two, captured on `device`, and where its build began if it is to be kept
    /// ([`Stage::keep`]): as `TracedGenerator`'s build, every shape run eagerly
    /// first, so what the model keeps between calls is made before the captures.
    fn build(
        model: &'m M,
        s: usize,
        shapes: &Shapes,
        guesses: usize,
        lanes: usize,
        device: &TtDevice,
    ) -> Result<(Self, Option<Point>), GenerateError> {
        use burn_tt::startup::{span, Stage as Time};
        let _build = span(Time::Build);
        let past = model.catch_up_past(shapes.max_len);
        // Rounds only where the last stage guesses for them.
        let held = if guesses > 0 { guesses + 1 } else { 0 };
        let last_stage = model.ends()[1];
        let rounds = shapes.steps.iter().filter(|_| held > 0);
        let keys: Vec<Key> = (shapes.steps.iter().map(|&len| Key::Step(len)))
            .chain(rounds.clone().map(|&len| Key::Round(len)))
            .chain(
                shapes
                    .chunk_keys()
                    .into_iter()
                    .map(|(c, len)| Key::Chunk { c, len }),
            )
            .collect();
        // Whether this stage's chunks take the token after each row.
        let follows = last_stage && held > 0;
        // Where a build that is the last one's begins, that one's traces are put back in its place.
        let build = format!("stage {s}, {lanes} slots of {shapes:?}, {guesses} guesses");
        let point = snapshot_point::<B, M>(model, &build, device)?;
        let every: Vec<Key> = (keys.iter().copied())
            .chain((rounds.clone().filter(|_| follows)).map(|&len| Key::Guess(len)))
            .chain((held > 0).then_some(Key::Settle))
            .chain(past.is_some().then_some(Key::CatchUp))
            .collect();
        let sizes: std::collections::BTreeSet<Option<usize>> = (keys.iter().filter(|_| s > 0))
            .map(|&key| rows_of(key, held))
            .collect();
        if let Some(point) = &point {
            let named = |i: usize| every.iter().map(move |key| snapshot_name(i, *key));
            let named: Vec<String> = (0..lanes).flat_map(named).collect();
            if let Some(kept) = point.restore(&[named]) {
                let stage = Self::put_back(model, kept, &every, &sizes, shapes, lanes, device);
                if let Some(stage) = stage? {
                    return Ok((Self { held, ..stage }, None));
                }
            }
        }
        let mut cache = model.new_cache(shapes.max_len, device);
        // A pass's inputs: what it enters with, its position, a chunk's last row, the host's rows.
        let rows_of = |key: Key| rows_of(key, held);
        let mut entered: BTreeMap<Option<usize>, Tensor<B, 2>> = BTreeMap::new();
        if s > 0 {
            for &key in &keys {
                let rows = rows_of(key);
                entered.entry(rows).or_insert_with(|| {
                    Tensor::zeros([rows.unwrap_or(1), model.width()], (device, DType::F32))
                });
            }
        }
        let tokens = |key: Key| ids::<B>(&vec![0; rows_of(key).unwrap_or(1)], device);
        let pass = |key: Key,
                    tokens: &Tensor<B, 2, Int>,
                    at: &[Tensor<B, 1, Int>; 2],
                    next: &Tensor<B, 2, Int>,
                    rows: &Option<Tensor<B, 3>>,
                    cache: &M::Cache| {
            let enter = match entered.get(&rows_of(key)) {
                Some(x) => Enter::Streams(x.clone()),
                None => Enter::Tokens(tokens.clone()),
            };
            let [start, last] = at.clone();
            match key {
                Key::Chunk { len, .. } if follows => {
                    model.chunk_before(enter, start, last, next.clone(), len, cache)
                }
                // Its second place is the tokens kept of the round before.
                Key::Round(len) => model.round_from(enter, start, last, rows.clone(), len, cache),
                Key::Chunk { len, .. } => {
                    model.chunk_from(enter, start, last, rows.clone(), len, cache)
                }
                Key::Step(len) => model.step_from(enter, start, rows.clone(), len, cache),
                Key::Fresh
                | Key::CatchUp
                | Key::Guess(_)
                | Key::Settle
                | Key::Check { .. }
                | Key::DraftRound { .. } => {
                    unreachable!("not a pass of a pipeline")
                }
            }
        };
        for &key in &keys {
            burn_tt::may_build()?;
            let _warm = span(Time::WarmUp);
            noted(format!("stage {s}, warm-up {key:?}"), || {
                let rows = host_tensor(model, &[], &[0], rows_of(key).unwrap_or(1), device);
                let at = [index(0, device), index(0, device)];
                let (y, state) = pass(key, &tokens(key), &at, &tokens(key), &rows, &cache);
                cache.set_state(state);
                try_read(y).map_err(|e| GenerateError::Refused(format!("stage {s}, {key:?}: {e}")))
            })?;
        }
        if past.is_some() {
            burn_tt::may_build()?;
            let _warm = span(Time::WarmUp);
            cache.set_state(model.caught_up(&cache));
        }
        let zero = || index::<B>(0, device);
        if follows {
            for &len in rounds.clone() {
                burn_tt::may_build()?;
                let _warm = span(Time::WarmUp);
                let (out, state) =
                    model.guess(ids(&vec![0; held], device), zero(), zero(), len, &cache);
                cache.set_state(state);
                for guess in out {
                    guess.try_into_data().map_err(|e| {
                        GenerateError::Refused(format!("stage {s}, the guesses for {len}: {e}"))
                    })?;
                }
            }
        }
        if held > 0 {
            burn_tt::may_build()?;
            let _warm = span(Time::WarmUp);
            cache.set_state(model.settled(zero(), &cache));
        }
        // Every slot's cache is made before any capture, as the first's.
        let caches = (1..lanes).map(|_| model.new_cache(shapes.max_len, device));
        let caches: Vec<M::Cache> = std::iter::once(cache)
            .chain(caches.collect::<Vec<_>>())
            .collect();
        let mut lanes = Vec::new();
        for cache in caches {
            let state = cache.state().into_iter().map(float).collect();
            let mut set = SharedStateTraces::new(state)?;
            set.set_plan_scope({
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                (std::any::type_name::<M>(), model as *const M as usize, s).hash(&mut h);
                h.finish()
            });
            set.set_plan_name(format!("{}, stage {s}", std::any::type_name::<M>()));
            lanes.push(Lane {
                kept: RefCell::new(Kept::new::<B, _>(&cache, device)),
                catch_up: RefCell::new(CatchUp::new(past)),
                cache,
                set,
            });
        }
        let taken: BTreeMap<_, _> = entered.iter().map(|(&c, x)| (c, float_input(x))).collect();
        let capture = |lane: &mut Lane<M::Cache>, key: Key| {
            let Lane { cache, set, .. } = lane;
            let fed = tokens(key);
            let at = [index::<B>(0, device), index::<B>(0, device)];
            let rows = host_tensor(model, &[], &[0], rows_of(key).unwrap_or(1), device);
            let mut held = vec![match taken.get(&rows_of(key)) {
                Some(x) => x.clone(),
                None => input(&fed),
            }];
            held.push(input(&at[0]));
            let next = tokens(key);
            if matches!(key, Key::Chunk { .. } | Key::Round(_)) {
                held.push(input(&at[1]));
            }
            if follows && matches!(key, Key::Chunk { .. }) {
                held.push(input(&next));
            }
            held.extend(rows.as_ref().map(float_input));
            let inputs: Vec<&TtTensor> = held.iter().collect();
            if matches!(key, Key::Chunk { .. }) {
                clear_unprotected_programs(device)?;
            }
            noted(format!("stage {s}, capture {key:?}"), || {
                set.capture(key, &inputs, || {
                    let (y, state) = pass(key, &fed, &at, &next, &rows, cache);
                    let mut out = vec![float(y.clone())];
                    if model.ends()[1] {
                        out.push(B::int_native(greedy(y).into_primitive()));
                    }
                    (out, state.into_iter().map(float).collect())
                })
            })
            .map(|_| ())
            .map_err(GenerateError::from)
        };
        let is_chunk = |key: &&Key| matches!(key, Key::Chunk { .. });
        // The steps first: a plan pass keeps the L1 region of the planned capture before it
        // (`Session::begin_trace_plan_pass`), and a small trace's lies at `DATA`'s top, where the
        // step's products would be narrowed to stay below it.
        //
        // Every slot's trace of a key before the next key's: a slot's then finds the programs where the slot
        // before left them, though that capture cleared the caches to pack its own
        // (`TtError::ProgramsScattered`). A slot after a slot, they lay elsewhere, and two slots decoded in
        // turn put 10-13 MB of them back a round on the second card, against 0.06 MB for one.
        for &key in keys.iter().filter(|k| !is_chunk(k)) {
            lanes.iter_mut().try_for_each(|lane| capture(lane, key))?;
        }
        for &len in rounds.clone().filter(|_| follows) {
            for lane in &mut lanes {
                let chosen = ids::<B>(&vec![0; held], device);
                let (start, last) = (zero(), zero());
                let inputs = [input(&chosen), input(&start), input(&last)];
                noted(format!("stage {s}, capture {:?}", Key::Guess(len)), || {
                    lane.set.capture(Key::Guess(len), &inputs.each_ref(), || {
                        let (chosen, start, last) = (chosen.clone(), start.clone(), last.clone());
                        let (out, state) = model.guess(chosen, start, last, len, &lane.cache);
                        let out = out.into_iter().map(|t| B::int_native(t.into_primitive()));
                        (out.collect(), state.into_iter().map(float).collect())
                    })
                })?;
            }
        }
        for lane in lanes.iter_mut().filter(|_| held > 0) {
            let kept = zero();
            noted(format!("stage {s}, capture {:?}", Key::Settle), || {
                lane.set.capture(Key::Settle, &[&input(&kept)], || {
                    let state = model.settled(kept.clone(), &lane.cache);
                    (Vec::new(), state.into_iter().map(float).collect())
                })
            })?;
        }
        with_chunk_reuse(device, || {
            lanes.iter_mut().try_for_each(|lane| {
                let mut chunks = keys.iter().filter(is_chunk);
                chunks.try_for_each(|&key| capture(lane, key))
            })
        })?;
        for lane in lanes.iter_mut().filter(|_| past.is_some()) {
            let start = input(&index::<B>(0, device));
            noted(format!("stage {s}, capture {:?}", Key::CatchUp), || {
                lane.set.capture(Key::CatchUp, &[&start], || {
                    let state = model.caught_up(&lane.cache);
                    (Vec::new(), state.into_iter().map(float).collect())
                })
            })?;
        }
        let stage = Self {
            model,
            lanes,
            taken,
            held,
        };
        Ok((stage, point))
    }

    /// Keep the stage just built for the next process ([`Stage::put_back`]).
    fn keep(&self, point: Point) {
        let mut tensors = Vec::new();
        for lane in &self.lanes {
            tensors.extend_from_slice(lane.set.state());
            tensors.extend(lane.kept.borrow().tensors().cloned());
        }
        tensors.extend(self.taken.values().cloned());
        let lanes = self.lanes.iter().enumerate();
        let traces = lanes.flat_map(|(i, lane)| {
            let traces = lane.set.traces();
            traces.map(move |(&key, trace)| (snapshot_name(i, key), trace.into()))
        });
        point.save(&tensors, &traces.collect::<Vec<_>>());
    }

    /// The stage [`Stage::keep`] kept, of the traces `every` a slot and the entered rows `sizes`: its caches
    /// over the state its traces read. `None` where what was kept is not this stage's: nothing of it is left on
    /// the card then.
    fn put_back(
        model: &'m M,
        mut kept: burn_tt::snapshot::Restored,
        every: &[Key],
        sizes: &std::collections::BTreeSet<Option<usize>>,
        shapes: &Shapes,
        lanes: usize,
        device: &TtDevice,
    ) -> Result<Option<Self>, GenerateError> {
        let past = model.catch_up_past(shapes.max_len);
        let mut tensors = std::mem::take(&mut kept.tensors).into_iter();
        let mut built = Vec::with_capacity(lanes);
        for i in 0..lanes {
            let max_len = shapes.max_len;
            let Some((cache, state, own)) =
                cache_over::<B, M>(model, max_len, &mut tensors, device)
            else {
                return Ok(None);
            };
            let mut traces = Vec::with_capacity(every.len());
            for &key in every {
                match kept.traces.remove(&snapshot_name(i, key)) {
                    Some(trace) => traces.push((key, trace)),
                    None => return Ok(None),
                }
            }
            built.push(Lane {
                kept: RefCell::new(own),
                catch_up: RefCell::new(CatchUp::new(past)),
                cache,
                set: SharedStateTraces::new(state)?.with_traces(traces)?,
            });
        }
        let taken: BTreeMap<_, _> = sizes.iter().copied().zip(tensors.by_ref()).collect();
        if taken.len() != sizes.len() || tensors.next().is_some() {
            return Ok(None);
        }
        Ok(Some(Self {
            model,
            lanes: built,
            taken,
            held: 0,
        }))
    }

    fn rows_of(&self, key: Key) -> Option<usize> {
        rows_of(key, self.held)
    }

    /// The trace of `key` over `lane`, the cache caught up for it ([`FixedShapeDecoder::catch_up_past`]).
    fn trace(&self, lane: usize, key: Key) -> Result<&burn_tt::TracedInference, GenerateError> {
        let lane = &self.lanes[lane];
        let get = |key: Key| {
            let trace = lane.set.get(key);
            trace.ok_or_else(|| GenerateError::Refused(format!("no trace of {key:?}")))
        };
        let trace = get(key)?;
        let (Key::Step(len) | Key::Chunk { len, .. } | Key::Round(len) | Key::Guess(len)) = key
        else {
            return Ok(trace);
        };
        if lane.catch_up.borrow_mut().before(len) {
            let start = vec![InputPayload::Bits(vec![0])];
            if let Err(e) = get(Key::CatchUp)?.run_outputs(start, &[]) {
                lane.catch_up.borrow_mut().forget();
                return Err(e.into());
            }
        }
        Ok(trace)
    }

    fn footprint(&self) -> Result<burn_tt::SetFootprint<String>, GenerateError> {
        let mut traces = Vec::new();
        for (i, lane) in self.lanes.iter().enumerate() {
            let of = match self.lanes.len() {
                1 => String::new(),
                _ => format!("slot {i}, "),
            };
            let f = lane.set.footprint()?;
            traces.extend((f.traces.into_iter()).map(|(k, u)| (format!("{of}{k:?}"), u)));
        }
        Ok(burn_tt::SetFootprint {
            traces: traces.into_iter().collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen4: layers 0-19, then 20-39.
    const QWEN4: &[usize] = &[0, 1];
    /// Inkling 2 Mini, whose middle layers run three times (`docs/guide/multi-card.md`).
    const LOOPED: &[usize] = &[0, 0, 1, 0, 1, 0, 1, 1];

    fn visit(chunk: usize, stage: usize) -> Option<Visit> {
        Some(Visit { chunk, stage })
    }

    #[test]
    fn two_stages_overlap_by_one_chunk() {
        let s = Schedule::new(QWEN4, 3);
        assert_eq!(
            s.slots,
            [
                [visit(0, 0), None],
                [visit(1, 0), visit(0, 1)],
                [visit(2, 0), visit(1, 1)],
                [None, visit(2, 1)],
            ]
        );
        assert_eq!(Schedule::new(QWEN4, 16).slots.len(), 17);
    }

    #[test]
    fn a_looped_model_takes_the_designs_slots() {
        let s = Schedule::new(LOOPED, 16);
        assert_eq!(s.slots.len(), 69);
        let first: Vec<usize> = s.at(16)[0].iter().map(|k| k.unwrap()).collect();
        assert_eq!(first, [0, 1, 2, 3, 5, 6, 7, 8]);
    }

    /// Every list of up to seven stages, for a few chunk counts, passes the check.
    #[test]
    fn every_schedule_made_is_sound() {
        for n in 1..=7u32 {
            for bits in 0..1usize << n {
                let cards: Vec<usize> = (0..n).map(|i| bits >> i & 1).collect();
                for chunks in [1, 2, 3, 9] {
                    let s = Schedule::new(&cards, chunks);
                    assert_eq!(s.check(chunks), Ok(()), "{cards:?}, {chunks} chunks");
                }
            }
        }
        assert_eq!(Schedule::new(LOOPED, 16).check(16), Ok(()));
    }

    #[test]
    fn one_chunk_at_a_time_is_sound_and_overlaps_nothing() {
        for cards in [QWEN4, LOOPED] {
            let s = Schedule::one_at_a_time(cards, 5);
            assert_eq!(s.check(5), Ok(()));
            assert_eq!(s.slots.len(), 5 * cards.len());
            assert!(s.slots.iter().all(|s| s.iter().flatten().count() == 1));
        }
    }

    /// The control: any visit moved to the slot before or after, where its card is free or by
    /// changing places with what is there, is refused.
    #[test]
    fn a_visit_moved_by_one_slot_is_refused() {
        for cards in [QWEN4, LOOPED] {
            let chunks = 5;
            let good = Schedule::new(cards, chunks);
            let (mut moved, mut kept) = (0, Vec::new());
            for k in 0..good.slots.len() - 1 {
                for card in 0..2 {
                    if good.slots[k][card] == good.slots[k + 1][card] {
                        continue;
                    }
                    let mut bad = good.clone();
                    let v = bad.slots[k][card];
                    bad.slots[k][card] = bad.slots[k + 1][card];
                    bad.slots[k + 1][card] = v;
                    match bad.check(chunks) {
                        Err(_) => moved += 1,
                        Ok(()) => kept.push((k, card)),
                    }
                }
            }
            // Two stages leave no slack at all. The looped model has idle slots a visit can move
            // into and still follow its input and its state.
            assert!(moved > 0);
            if cards == QWEN4 {
                assert!(kept.is_empty(), "{kept:?}");
            }
        }
        // Each rule by name.
        let faults = |f: &dyn Fn(&mut Schedule)| {
            let mut s = Schedule::new(QWEN4, 3);
            f(&mut s);
            s.check(3)
        };
        assert_eq!(
            faults(&|s| s.slots.swap(0, 1)),
            Err(Fault::BeforeItsInput(Visit { chunk: 0, stage: 1 }))
        );
        assert_eq!(
            faults(&|s| s.slots[3][1] = None),
            Err(Fault::NotOnce(Visit { chunk: 2, stage: 1 }))
        );
        assert_eq!(
            faults(&|s| s.slots[0].swap(0, 1)),
            Err(Fault::WrongCard(Visit { chunk: 0, stage: 0 }))
        );
        // Chunk 0's second stage held back while chunk 1's first overwrites its input.
        assert_eq!(
            faults(&|s| {
                s.slots.insert(2, [None, visit(0, 1)]);
                s.slots[1][1] = None;
            }),
            Err(Fault::InputOverwritten(Visit { chunk: 0, stage: 1 }))
        );
        // The second stage of chunks 0 and 1 in the wrong order.
        assert_eq!(
            faults(&|s| {
                s.slots[2][1] = visit(1, 1);
                s.slots[1][1] = None;
                s.slots[3][1] = visit(0, 1);
                s.slots.push([None, visit(2, 1)]);
            }),
            Err(Fault::InputOverwritten(Visit { chunk: 0, stage: 1 }))
        );
    }

    mod parallel_build {
        use super::*;
        use crate::generate::TracedGenerator;
        use burn_tt::{attach, AttachGuard, BufferId, Elem, Engine, Numerics, TtBackend, TtError};
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicU16, Ordering};
        use std::sync::{Arc, Condvar};

        static NEXT_CHIP: AtomicU16 = AtomicU16::new(200);

        fn fresh_device() -> TtDevice {
            TtDevice::new(NEXT_CHIP.fetch_add(1, Ordering::Relaxed))
        }

        #[derive(Clone, Debug, PartialEq, Eq)]
        enum MockEvent {
            Clear,
            ClearUnsupported,
            BeginTrace { cleared: bool },
        }

        #[derive(Clone)]
        enum ClearMode {
            Ok,
            Unsupported,
            Fail(&'static str),
        }

        struct MockEngine {
            next_buf: BufferId,
            bufs: HashMap<BufferId, (Vec<u32>, usize, usize)>,
            next_trace: u64,
            cleared: bool,
            reuse: bool,
            clear_mode: ClearMode,
            fail_begin_trace: Option<&'static str>,
            events: Arc<Mutex<Vec<MockEvent>>>,
        }

        impl MockEngine {
            fn insert(&mut self, bits: Vec<u32>, r: usize, c: usize) -> BufferId {
                self.next_buf += 1;
                self.bufs.insert(self.next_buf, (bits, r, c));
                self.next_buf
            }

            fn get(&self, id: BufferId) -> Result<&(Vec<u32>, usize, usize), TtError> {
                self.bufs
                    .get(&id)
                    .ok_or_else(|| TtError::Device(format!("missing mock buffer {id}")))
            }
        }

        impl Engine for MockEngine {
            fn matmul(&mut self, _: &[f32], _: &[f32], _: [usize; 3]) -> Result<Vec<f32>, TtError> {
                Err(TtError::Device("unused".into()))
            }
            fn supports_dram(&self) -> bool {
                true
            }
            fn upload(&mut self, v: &[f32], r: usize, c: usize) -> Result<BufferId, TtError> {
                Ok(self.insert(v.iter().map(|x| x.to_bits()).collect(), r, c))
            }
            fn upload_bits(
                &mut self,
                bits: &[u32],
                r: usize,
                c: usize,
                _: Elem,
            ) -> Result<BufferId, TtError> {
                Ok(self.insert(bits.to_vec(), r, c))
            }
            fn download(&mut self, id: BufferId) -> Result<Vec<f32>, TtError> {
                Ok(self.get(id)?.0.iter().map(|&b| f32::from_bits(b)).collect())
            }
            fn download_bits(&mut self, id: BufferId) -> Result<Vec<u32>, TtError> {
                Ok(self.get(id)?.0.clone())
            }
            fn free(&mut self, id: BufferId) {
                self.bufs.remove(&id);
            }
            fn copy_into(&mut self, src: BufferId, dst: BufferId) -> Result<(), TtError> {
                let data = self.get(src)?.clone();
                self.bufs.insert(dst, data);
                Ok(())
            }
            fn eltwise(
                &mut self,
                _: u32,
                _: f32,
                a: BufferId,
                _: Option<BufferId>,
            ) -> Result<(BufferId, [usize; 2]), TtError> {
                let (bits, r, c) = self.get(a)?.clone();
                Ok((self.insert(bits, r, c), [r, c]))
            }
            fn argmax_row(&mut self, _: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
                Ok((self.insert(vec![0], 1, 1), [1, 1]))
            }
            fn begin_trace(&mut self) -> Result<(), TtError> {
                self.events.lock().unwrap().push(MockEvent::BeginTrace {
                    cleared: self.cleared,
                });
                if let Some(msg) = self.fail_begin_trace {
                    return Err(TtError::Device(msg.into()));
                }
                Ok(())
            }
            fn end_trace(&mut self) -> Result<u64, TtError> {
                self.cleared = false;
                self.next_trace += 1;
                Ok(self.next_trace)
            }
            fn set_capture_reuse(&mut self, on: bool) -> Result<bool, TtError> {
                Ok(std::mem::replace(&mut self.reuse, on))
            }
            fn clear_unprotected_programs(&mut self) -> Result<(), TtError> {
                match self.clear_mode {
                    ClearMode::Ok => {
                        self.events.lock().unwrap().push(MockEvent::Clear);
                        self.cleared = true;
                        Ok(())
                    }
                    ClearMode::Unsupported => {
                        self.events
                            .lock()
                            .unwrap()
                            .push(MockEvent::ClearUnsupported);
                        Err(TtError::unsupported("mock engine has no program cache"))
                    }
                    ClearMode::Fail(msg) => Err(TtError::Device(msg.into())),
                }
            }
        }

        fn attach_mock(
            device: TtDevice,
            clear_mode: ClearMode,
            fail_begin_trace: Option<&'static str>,
        ) -> (AttachGuard, Arc<Mutex<Vec<MockEvent>>>) {
            let events = Arc::new(Mutex::new(Vec::new()));
            let log = Arc::clone(&events);
            let guard = attach(device, move |serve| {
                serve.serve(&mut MockEngine {
                    next_buf: 0,
                    bufs: HashMap::new(),
                    next_trace: 0,
                    cleared: false,
                    reuse: false,
                    clear_mode,
                    fail_begin_trace,
                    events: log,
                });
                Ok(())
            })
            .unwrap();
            (guard, events)
        }

        struct MockCache {
            max_len: usize,
            state: Vec<Tensor<TtBackend, 4>>,
        }

        impl FixedShapeCache<TtBackend> for MockCache {
            fn max_len(&self) -> usize {
                self.max_len
            }
            fn state(&self) -> Vec<Tensor<TtBackend, 4>> {
                self.state.clone()
            }
            fn set_state(&mut self, state: Vec<Tensor<TtBackend, 4>>) {
                self.state = state;
            }
            fn running(&self) -> Vec<usize> {
                Vec::new()
            }
        }

        struct Rendezvous {
            arrived: Mutex<usize>,
            cv: Condvar,
        }

        impl Rendezvous {
            fn new() -> Arc<Self> {
                Arc::new(Self {
                    arrived: Mutex::new(0),
                    cv: Condvar::new(),
                })
            }

            fn meet(&self) -> bool {
                let mut n = self.arrived.lock().unwrap();
                *n += 1;
                self.cv.notify_all();
                let (n, _) = self
                    .cv
                    .wait_timeout_while(n, Duration::from_secs(2), |n| *n < 2)
                    .unwrap();
                *n >= 2
            }
        }

        struct MockStage {
            ends: [bool; 2],
            numerics: Option<Numerics>,
            rendezvous: Option<Arc<Rendezvous>>,
            met_concurrently: Mutex<Option<bool>>,
            seen_numerics: Mutex<Vec<Numerics>>,
        }

        impl MockStage {
            fn new(
                ends: [bool; 2],
                numerics: Option<Numerics>,
                rendezvous: Option<Arc<Rendezvous>>,
            ) -> Self {
                Self {
                    ends,
                    numerics,
                    rendezvous,
                    met_concurrently: Mutex::new(None),
                    seen_numerics: Mutex::new(Vec::new()),
                }
            }

            fn produce(
                &self,
                rows: usize,
                cache: &MockCache,
            ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
                let device = cache.state[0].device();
                self.seen_numerics
                    .lock()
                    .unwrap()
                    .push(burn_tt::numerics(device).unwrap());
                // A device op on the cache produces a resident output tensor on `device`.
                let out_rows = if self.ends[1] { 1 } else { rows };
                let y = Tensor::<TtBackend, 2>::zeros([out_rows, 4], &device)
                    .to_device(&device)
                    .mul_scalar(1.0);
                let state = cache
                    .state
                    .iter()
                    .map(|s| s.clone().mul_scalar(1.0))
                    .collect();
                (y, state)
            }
        }

        impl FixedShapeDecoder<TtBackend> for MockStage {
            type Cache = MockCache;

            fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
                None
            }

            fn numerics(&self) -> Option<Numerics> {
                self.numerics
            }

            fn new_cache(&self, max_len: usize, device: &TtDevice) -> MockCache {
                if let Some(rv) = &self.rendezvous {
                    *self.met_concurrently.lock().unwrap() = Some(rv.meet());
                }
                let t = Tensor::<TtBackend, 4>::zeros([1, 1, 1, 4], device)
                    .to_device(device)
                    .mul_scalar(1.0);
                MockCache {
                    max_len,
                    state: vec![t],
                }
            }

            fn chunk(
                &self,
                tokens: Tensor<TtBackend, 2, Int>,
                _: Tensor<TtBackend, 1, Int>,
                _: Tensor<TtBackend, 1, Int>,
                _: usize,
                cache: &MockCache,
            ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
                self.produce(tokens.dims()[1], cache)
            }

            fn step(
                &self,
                _: Tensor<TtBackend, 2, Int>,
                _: Tensor<TtBackend, 1, Int>,
                _: usize,
                cache: &MockCache,
            ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
                self.produce(1, cache)
            }
        }

        impl StagedDecoder<TtBackend> for MockStage {
            fn ends(&self) -> [bool; 2] {
                self.ends
            }
            fn width(&self) -> usize {
                4
            }
            fn chunk_from(
                &self,
                enter: Enter<TtBackend>,
                _: Tensor<TtBackend, 1, Int>,
                _: Tensor<TtBackend, 1, Int>,
                _: Option<Tensor<TtBackend, 3>>,
                _: usize,
                cache: &MockCache,
            ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
                let rows = match enter {
                    Enter::Tokens(t) => t.dims()[1],
                    Enter::Streams(s) => s.dims()[0],
                };
                self.produce(rows, cache)
            }
            fn step_from(
                &self,
                _: Enter<TtBackend>,
                _: Tensor<TtBackend, 1, Int>,
                _: Option<Tensor<TtBackend, 3>>,
                _: usize,
                cache: &MockCache,
            ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
                self.produce(1, cache)
            }
        }

        #[test]
        fn stages_build_concurrently_with_per_thread_numerics_and_preclear() {
            let d = [fresh_device(), fresh_device()];
            let (_g0, e0) = attach_mock(d[0], ClearMode::Ok, None);
            let (_g1, e1) = attach_mock(d[1], ClearMode::Ok, None);
            let rv = Rendezvous::new();
            let s0 = MockStage::new([true, false], Some(Numerics::Performance), Some(rv.clone()));
            let s1 = MockStage::new([false, true], Some(Numerics::Reference), Some(rv));
            let shapes = Shapes::new(16, &[4, 8]).with_prefixes(&[]);

            let pipe = TracedPipeline::<_, TtBackend>::new([&s0, &s1], &shapes, d).unwrap();
            assert_eq!(*s0.met_concurrently.lock().unwrap(), Some(true));
            assert_eq!(*s1.met_concurrently.lock().unwrap(), Some(true));
            assert_eq!(pipe.stages[0].model.ends(), [true, false]);
            assert_eq!(pipe.stages[1].model.ends(), [false, true]);
            assert!(s0
                .seen_numerics
                .lock()
                .unwrap()
                .iter()
                .all(|&n| n == Numerics::Performance));
            assert!(s1
                .seen_numerics
                .lock()
                .unwrap()
                .iter()
                .all(|&n| n == Numerics::Reference));

            // Step(16) captures without clearing; both Chunk(4) and Chunk(8) pre-clear first.
            let expected = vec![
                MockEvent::BeginTrace { cleared: false },
                MockEvent::Clear,
                MockEvent::BeginTrace { cleared: true },
                MockEvent::Clear,
                MockEvent::BeginTrace { cleared: true },
            ];
            assert_eq!(*e0.lock().unwrap(), expected);
            assert_eq!(*e1.lock().unwrap(), expected);

            // Single-card TracedGenerator also pre-clears before every chunk capture.
            let d_gen = fresh_device();
            let (_g, ev) = attach_mock(d_gen, ClearMode::Ok, None);
            let single = MockStage::new([true, true], Some(Numerics::Reference), None);
            let _gen = TracedGenerator::<_, TtBackend>::new(&single, &shapes, &d_gen).unwrap();
            assert_eq!(*ev.lock().unwrap(), expected);
        }

        #[test]
        fn parent_with_numerics_reaches_both_stage_threads() {
            let d = [fresh_device(), fresh_device()];
            let (_g0, _) = attach_mock(d[0], ClearMode::Ok, None);
            let (_g1, _) = attach_mock(d[1], ClearMode::Ok, None);
            let s0 = MockStage::new([true, false], None, None);
            let s1 = MockStage::new([false, true], None, None);
            let shapes = Shapes::new(8, &[4]).with_prefixes(&[]);

            burn_tt::with_numerics(Numerics::Performance, || {
                TracedPipeline::<_, TtBackend>::new([&s0, &s1], &shapes, d).unwrap()
            });
            for (i, s) in [&s0, &s1].iter().enumerate() {
                let seen = s.seen_numerics.lock().unwrap();
                assert!(!seen.is_empty());
                assert!(
                    seen.iter().all(|&n| n == Numerics::Performance),
                    "stage {i}: {seen:?}"
                );
            }
        }

        #[test]
        fn errors_propagate_from_either_stage_in_stage_order() {
            let shapes = Shapes::new(8, &[4]).with_prefixes(&[]);
            for (f0, f1, want) in [
                (Some("stage 0 failed"), None, "stage 0 failed"),
                (None, Some("stage 1 failed"), "stage 1 failed"),
                (
                    Some("stage 0 failed"),
                    Some("stage 1 failed"),
                    "stage 0 failed",
                ),
            ] {
                let d = [fresh_device(), fresh_device()];
                let (_g0, _) = attach_mock(d[0], ClearMode::Ok, f0);
                let (_g1, _) = attach_mock(d[1], ClearMode::Ok, f1);
                let s0 = MockStage::new([true, false], Some(Numerics::Reference), None);
                let s1 = MockStage::new([false, true], Some(Numerics::Reference), None);
                let err = match TracedPipeline::<_, TtBackend>::new([&s0, &s1], &shapes, d) {
                    Ok(_) => panic!("expected build failure ({want})"),
                    Err(e) => e.to_string(),
                };
                assert!(err.contains(want), "got {err:?}, wanted {want:?}");
            }
        }

        #[test]
        fn preclear_ignores_unsupported_and_propagates_device_errors() {
            let shapes = Shapes::new(8, &[4]).with_prefixes(&[]);

            // Unsupported clear is skipped gracefully for both TracedPipeline and TracedGenerator.
            let d = [fresh_device(), fresh_device()];
            let (_g0, e0) = attach_mock(d[0], ClearMode::Unsupported, None);
            let (_g1, e1) = attach_mock(d[1], ClearMode::Unsupported, None);
            let s0 = MockStage::new([true, false], Some(Numerics::Reference), None);
            let s1 = MockStage::new([false, true], Some(Numerics::Reference), None);
            TracedPipeline::<_, TtBackend>::new([&s0, &s1], &shapes, d).unwrap();
            assert!(e0.lock().unwrap().contains(&MockEvent::ClearUnsupported));
            assert!(e1.lock().unwrap().contains(&MockEvent::ClearUnsupported));

            let d_gen = fresh_device();
            let (_g, ev) = attach_mock(d_gen, ClearMode::Unsupported, None);
            let single = MockStage::new([true, true], Some(Numerics::Reference), None);
            TracedGenerator::<_, TtBackend>::new(&single, &shapes, &d_gen).unwrap();
            assert!(ev.lock().unwrap().contains(&MockEvent::ClearUnsupported));

            // Real device errors from clear_unprotected_programs propagate immediately.
            let d_fail = [fresh_device(), fresh_device()];
            let (_g0, _) = attach_mock(d_fail[0], ClearMode::Ok, None);
            let (_g1, _) = attach_mock(d_fail[1], ClearMode::Fail("cache clear boom"), None);
            let s0 = MockStage::new([true, false], Some(Numerics::Reference), None);
            let s1 = MockStage::new([false, true], Some(Numerics::Reference), None);
            let err = match TracedPipeline::<_, TtBackend>::new([&s0, &s1], &shapes, d_fail) {
                Ok(_) => panic!("expected clear error"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains("cache clear boom"), "{err}");

            let d_gen_fail = fresh_device();
            let (_g, _) = attach_mock(d_gen_fail, ClearMode::Fail("gen clear boom"), None);
            let single = MockStage::new([true, true], Some(Numerics::Reference), None);
            let err = match TracedGenerator::<_, TtBackend>::new(&single, &shapes, &d_gen_fail) {
                Ok(_) => panic!("expected clear error"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains("gen clear boom"), "{err}");
        }
    }
}
