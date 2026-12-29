//! A layer pipeline over several cards (`docs/guide/multi-card.md`): which chunk of a prompt each
//! card works on, slot by slot ([`Schedule`], which knows nothing of the model), and a decoder in
//! stages run that way ([`TracedPipeline`]).
//!
//! A model is a list of **stages**, each a run of layers on one card, and a chunk goes through them
//! in order. A looped model names a stage once a pass. In a slot each card runs one stage of one
//! chunk; between slots a stage's results cross to the next stage where that is on another card.

use std::cell::{Cell, RefCell};
use std::sync::Mutex;
use std::time::Duration;

use burn_tt::{Tt, TtDevice};

use crate::generate::{logits, GenerateError, Key, SampledChoices, Shapes, TracedBackend};
use crate::saved::{self, PageShapes, Saved};
use crate::speculative::Rounds;

mod decode;
mod decoder;
mod prompt;
mod schedule;
mod slots;
mod stage;
#[cfg(test)]
mod tests;

pub use decoder::{Chosen, Enter, Fed, Guessed, Left, ShardedDecoder, StagedDecoder};
pub use schedule::{Fault, Schedule, Visit};
pub use stage::load_stages;
use stage::{each_stage, Stage};

/// The host's times of one slot ([`TracedPipeline::slot_times`]). What is a card's is by stage.
#[derive(Clone, Debug, Default)]
pub struct SlotTime {
    /// The host's work for the slot that every card waited for: its inputs, where they were not
    /// ready.
    pub host: Duration,
    /// Each card's replay, from its start to its end; `None` for an idle card.
    pub replay: Vec<Option<Duration>>,
    /// Each card's inputs written before its replay, and its outputs read after it.
    pub write: Vec<Duration>,
    pub read: Vec<Duration>,
    /// Every card's inputs written, replays and outputs read.
    pub wall: Duration,
    /// The hops after it, every card idle; zero without one.
    pub hop: Duration,
    /// Each card's running state kept after it, for a later prompt to go on from, until its copies
    /// are handed over.
    pub kept: Vec<Duration>,
}

impl SlotTime {
    fn replays(&self) -> impl Iterator<Item = Duration> + '_ {
        self.replay.iter().map(|r| r.unwrap_or_default())
    }

    /// The least that replays can have run at the same time: what does not fit in the slot one after
    /// the other.
    pub fn overlap(&self) -> Duration {
        self.replays().sum::<Duration>().saturating_sub(self.wall)
    }

    /// How much longer the busiest card worked than the idlest, which waited.
    pub fn difference(&self) -> Duration {
        let most = self.replays().max().unwrap_or_default();
        most - self.replays().min().unwrap_or_default()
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

/// A pass between two stages: what the stages after the first are run with. A round's tokens, or a
/// step's one.
struct Entered {
    lane: usize,
    tokens: Vec<i32>,
    position: usize,
    /// How many of the round before it are kept; `None` for a step.
    kept: Option<usize>,
}

/// A decoder in stages, each on a card of one mesh and a neighbour of the one before, or in shards on as
/// many cards ([`ShardedDecoder`]), each shard's a neighbour of the same shard's of the stage before
/// (`burn_tt::LayoutSpec::stage_cards`, `burn_tt::mesh_group`), its traces captured once and replayed for any prompt. A prompt's chunks
/// overlap: while a card runs a chunk's later layers, the one before runs the next chunk's earlier
/// ones ([`Schedule`]). A decode step is the stages in turn. One stage is the whole model on one card.
/// The other way to use several cards, every layer on all of them, is
/// (`burn_tt::Topology::TensorParallel`) [`crate::generate::TracedGenerator`]'s; this one is chosen by
/// loading the model as stages.
///
/// The last stage chooses the token on its card: greedily in its own trace, or by a request's
/// sampler from the logits that trace leaves ([`Self::prefill_token_with`]).
pub struct TracedPipeline<'m, M: ShardedDecoder<B>, B: TracedBackend = Tt> {
    stages: Vec<Stage<'m, M, B>>,
    /// The shards of every stage.
    shards: usize,
    shapes: Shapes,
    /// By lane.
    sequences: Vec<Sequence>,
    /// The pass that the next call runs through each stage after the first, and the slot that entered
    /// last ([`Self::step_slots`]).
    under_way: RefCell<Vec<Option<Entered>>>,
    entered: Cell<usize>,
    times: RefCell<Vec<SlotTime>>,
    /// The sampled choices captured after the last stage's traces, on its card.
    choices: SampledChoices,
    /// Earlier sequences ([`Self::keep_sequences`]).
    saved: RefCell<Saved>,
    /// The rounds run and the tokens they chose.
    rounds: Cell<Rounds>,
}

impl<'m, B: TracedBackend, M: ShardedDecoder<B>> TracedPipeline<'m, M, B> {
    /// Capture each of `models`' steps and chunks on its card, `devices[0]` the first stage's; of stages in
    /// shards on their cards, the first stage's shards' first.
    pub fn new(
        models: impl AsRef<[&'m M]>,
        shapes: &Shapes,
        devices: impl AsRef<[TtDevice]>,
    ) -> Result<Self, GenerateError>
    where
        M::Cache: Send,
    {
        Self::with_slots(models, shapes, devices, 1)
    }

    /// [`Self::new`] for `slots` sequences at once, each with its own caches and its own traces over them:
    /// its prompts are read there ([`Self::prefill_slot`]) and decoded there, as many slots overlapped as
    /// there are stages, one in each ([`Self::step_slots`]). Each step is captured for every slot in turn, and all before any
    /// slot's chunks: their programs then lie where the first slot's do, and going from one to another puts
    /// back no more than one slot's own steps do. The
    /// calls that name no slot are of slot 0.
    pub fn with_slots(
        models: impl AsRef<[&'m M]>,
        shapes: &Shapes,
        devices: impl AsRef<[TtDevice]>,
        slots: usize,
    ) -> Result<Self, GenerateError>
    where
        M::Cache: Send,
    {
        let lanes = slots.max(1);
        let (models, devices) = (models.as_ref(), devices.as_ref());
        let n = models.len();
        let ends = models.iter().map(|m| m.ends());
        let whole = ends
            .clone()
            .enumerate()
            .all(|(s, e)| e == [s == 0, s + 1 == n]);
        let shards = models.first().map_or(1, |m| m.shards());
        if models.iter().any(|m| m.shards() != shards) {
            return Err(GenerateError::Refused(
                "a pipeline of stages in different numbers of shards".into(),
            ));
        }
        if n == 0 || shards == 0 || devices.len() != n * shards || !whole {
            return Err(GenerateError::Refused(format!(
                "a pipeline of {n} stages of {shards} shards on {} cards takes a model's first layers, then the next, \
                 then its last: {:?}",
                devices.len(),
                ends.collect::<Vec<_>>()
            )));
        }
        if models.iter().any(|m| m.width() != models[0].width()) {
            return Err(GenerateError::Refused(
                "a pipeline of stages of several widths".into(),
            ));
        }
        if models.iter().any(|m| m.has_fresh_state()) {
            return Err(GenerateError::Refused(
                "a pipeline of a decoder that starts a prompt apart from its first chunk".into(),
            ));
        }
        if models[1..].iter().any(|m| m.host_rows() > 0) {
            return Err(GenerateError::Refused(
                "a pipeline whose stages after the first take the host's rows".into(),
            ));
        }
        let guesses = models[n - 1].guesses();
        let rows: Vec<usize> = models.iter().map(|m| m.held_rows()).collect();
        if guesses > 0 && rows.iter().any(|&r| r != guesses + 1) {
            return Err(GenerateError::Refused(format!(
                "{guesses} guesses a round, in stages whose rounds take {rows:?} tokens"
            )));
        }
        let shapes = shapes.rounded(|l| models[0].length_block(l)).checked()?;
        // Propagate each model's contract (or any caller-scoped `with_numerics` when the model
        // leaves it to the device) into the thread that builds its stage: `with_numerics` is
        // thread-local.
        let numerics = models.iter().zip(devices.iter().step_by(shards));
        let numerics = numerics.map(|(m, d)| m.numerics().or_else(|| burn_tt::numerics(*d).ok()));
        let numerics: Vec<_> = numerics.collect();
        let stage = |s: usize| {
            let on = &devices[s * shards..][..shards];
            let build = || Stage::kept(models[s], s, &shapes, guesses, lanes, on);
            match numerics[s] {
                Some(n) => burn_tt::with_numerics(n, build),
                None => build(),
            }
        };
        // `burn_tt::profile::section` (`TT_SECTIONS=1`) uses a process-wide current section name.
        // One capture at a time is a mesh's, if it is of several cards.
        let in_turn = burn_tt::profile::sections_on() || shards > 1;
        let first: Vec<TtDevice> = devices.iter().copied().step_by(shards).collect();
        let stages = each_stage(&first, "pipeline", in_turn, stage)?;
        Ok(Self {
            stages,
            shards,
            shapes,
            sequences: (0..lanes).map(|_| Sequence::default()).collect(),
            under_way: RefCell::new((1..n).map(|_| None).collect()),
            entered: Cell::new(0),
            times: RefCell::new(Vec::new()),
            choices: SampledChoices::new(),
            saved: RefCell::default(),
            rounds: Cell::default(),
        })
    }

    fn last(&self) -> &Stage<'m, M, B> {
        self.stages.last().expect("a stage")
    }

    /// How many tokens [`Self::decode_token_with`] guesses at a time; 0: it runs a step a token.
    pub fn guesses(&self) -> usize {
        self.last().model.guesses()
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
    pub fn footprint(&self) -> Result<Vec<burn_tt::SetFootprint<String>>, GenerateError> {
        self.stages.iter().map(Stage::footprint).collect()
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

    /// The slots since the last prompt began, in order: the prompt's, then each step's, one a stage, or
    /// a round's (its guesses on the last card, then the stages).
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
        let of = |s: &Stage<'m, M, B>| {
            let kept = s.lanes[slot].kept.borrow();
            let each = kept.iter().map(|k| k.resumes(common, largest));
            each.collect::<Vec<_>>()
        };
        let each: Vec<usize> = self.stages.iter().flat_map(of).collect();
        // They differ where a prompt failed between two.
        match each.iter().all(|&at| at == each[0]) {
            true => each[0],
            false => 0,
        }
    }

    /// Each card's cache's pages, a stage's shards after another's.
    fn page_shapes(&self) -> Vec<Option<PageShapes>> {
        let chunk = self.shapes.largest_chunk();
        let caches = self.stages.iter().flat_map(|s| &s.lanes[0].caches);
        caches.map(|c| PageShapes::of::<B, _>(c, chunk)).collect()
    }

    /// As [`crate::generate::TracedGenerator::keep_sequences`], in `bytes` of each card.
    pub fn keep_sequences(&self, bytes: u64) -> Result<usize, GenerateError> {
        let chunk = self.shapes.largest_chunk();
        let shapes = self.page_shapes();
        self.saved.borrow_mut().leave_card();
        let Some(room) = saved::room(&shapes, bytes, self.shapes.max_len / chunk) else {
            return Ok(0);
        };
        let devices = self.stages.iter().flat_map(|s| &s.devices);
        let caches = shapes.into_iter().flatten().zip(devices);
        let caches = caches
            .map(|(s, d)| s.make::<B>(room, d))
            .collect::<Result<_, _>>()?;
        self.saved.borrow_mut().keep_on_card(chunk, caches);
        Ok(room[0] * chunk)
    }

    /// As [`crate::generate::TracedGenerator::keep_on_host`], every card's in `bytes`.
    pub fn keep_on_host(&self, bytes: u64) -> Result<usize, GenerateError> {
        let chunk = self.shapes.largest_chunk();
        let shapes = self.page_shapes();
        let lanes = self.stages.iter().map(|s| &s.lanes[0]);
        let of = lanes.flat_map(|l| (0..self.shards).map(|c| l.set.card(c)));
        let of: Vec<_> = of.collect();
        let least = self.shapes.max_len / chunk;
        let mut saved = self.saved.borrow_mut();
        Ok(saved.keep_on_host(chunk, shapes, bytes, least, &of)? * chunk)
    }

    /// Keep the prompt just read into `lane` ([`Self::keep_sequences`]).
    fn save(&self, lane: usize) {
        let lanes = || self.stages.iter().map(|s| &s.lanes[lane]);
        let mut kept: Vec<_> = lanes().map(|l| l.kept.borrow_mut()).collect();
        let of = lanes().zip(&mut kept).flat_map(|(l, k)| {
            let each = k.iter_mut().enumerate();
            each.map(|(c, k)| (l.set.card(c), k))
        });
        let mut of: Vec<_> = of.collect();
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
        let lanes = || self.stages.iter().map(|s| &s.lanes[slot]);
        let mut kept: Vec<_> = lanes().map(|l| l.kept.borrow_mut()).collect();
        let loaded = {
            let of = lanes().zip(&mut kept).flat_map(|(l, k)| {
                let each = k.iter_mut().enumerate();
                each.map(|(c, k)| (l.set.card(c), k))
            });
            saved.load(prompt, common, live, &mut of.collect::<Vec<_>>())
        };
        match loaded {
            Ok(at) => *history = prompt[..at].to_vec(),
            Err(_) => (kept.iter_mut().flat_map(|k| k.iter_mut())).for_each(|k| k.forget()),
        }
        loaded
    }
}
