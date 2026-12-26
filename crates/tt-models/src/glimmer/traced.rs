//! Muse Glimmer's chunks and steps captured once and replayed ([`Traced`]): a prompt prefilled a
//! chunk a replay into one staging cache, and a token of each of several sequences a step.

use std::cell::{Cell, RefCell};

use burn::tensor::TensorMetadata;
use burn::tensor::{DType, Int, Tensor, TensorData, TensorPrimitive};
use burn_tt::mesh_pair::{exchange_many, PairStateTraces};
use burn_tt::snapshot::Point;
use burn_tt::{InputPayload, OutputPayload, SharedStateTraces, TtBackend, TtDevice, TtTensor};
use rayon::prelude::*;

use super::sharded::{Link, ShardedCache, ShardedGlimmer, STEP_ROWS};
use crate::generate::{
    check_sampler, choose_allowed, chunk_inputs, clear_unprotected_programs, float, greedy, input,
    try_read, with_chunk_reuse, Choices, Chunk, Draws, GenerateError, Key, Sampler, TracedBackend,
};
use crate::saved::{Host, PageShapes};
use crate::speculative::{accept, Rounds};

/// How the model's products run on a card: the two phases that take all of a BFP8 weight and all of a
/// BF16 activation but its last bit (the model's README has the agreement it is held to).
pub const FIDELITY: burn_tt::Fidelity = burn_tt::Fidelity::HiFi2;

/// The shortest length [`Plan::for_context`] attends to is at least this.
const SHORTEST_LEN: usize = 4096;

/// The longest length a chunk smaller than the plan's largest attends to. Such a chunk makes a short
/// prompt's first token sooner; past this many positions the chunks before it took seconds, and its
/// trace, whose GDDR grows with the length, buys nothing.
const SMALL_CHUNK_LEN: usize = 32_768;

/// The shapes a [`Traced`] model's passes come in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Positions a sequence may take.
    pub max_len: usize,
    /// Sequences a step decodes.
    pub slots: usize,
    /// Rows a chunk of a prompt may have.
    pub chunks: Vec<usize>,
    /// The lengths the global layers attend to: a pass takes the shortest that holds its
    /// positions, the longest being `max_len`.
    pub lens: Vec<usize>,
    /// The tokens a slot of the passes that check drafted ones ([`Traced::check`]), of
    /// [`STEP_ROWS`]; none where nothing drafts.
    pub checks: Vec<usize>,
    /// The tokens a slot of the rounds a model with a draft takes ([`Traced::round`]), of
    /// [`STEP_ROWS`]. With any, the plan has no steps: a round does what a step does and drafts.
    pub rounds: Vec<usize>,
}

impl Plan {
    /// A plan for `slots` sequences of at least `positions` each, prompts in chunks of `chunks`: a
    /// cache of whole largest chunks, attended to by quarters of it down to about 8,192 positions,
    /// so that a short sequence does not pay for a long one's cache.
    pub fn for_context(positions: usize, slots: usize, chunks: &[usize]) -> Self {
        let largest = chunks.iter().copied().max().unwrap_or(32).max(32);
        let max_len = positions.next_multiple_of(largest);
        let mut lens = vec![max_len];
        while let Some(&l) = lens.last().filter(|&&l| l / 4 >= SHORTEST_LEN) {
            let shorter = (l / 4).next_multiple_of(largest);
            // A chunk near a quarter of the cache rounds back up to it.
            if shorter >= l {
                break;
            }
            lens.push(shorter);
        }
        Self {
            max_len,
            slots,
            chunks: chunks.to_vec(),
            lens,
            checks: Vec::new(),
            rounds: Vec::new(),
        }
    }

    /// The chunks the plan has traces of, each size at the lengths it attends to: the largest at
    /// every one, a smaller one at those up to [`SMALL_CHUNK_LEN`].
    fn chunk_keys(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let largest = self.chunks.iter().copied().max().unwrap_or(0);
        self.chunks.iter().flat_map(move |&c| {
            let lens = self.lens.iter().copied();
            lens.filter(move |&len| len >= c && (c == largest || len <= SMALL_CHUNK_LEN))
                .map(move |len| (c, len))
        })
    }

    /// The smallest chunk for `rows` tokens from position `start` on, and the shortest length that
    /// holds it.
    fn chunk_for(&self, rows: usize, start: usize) -> Result<(usize, usize), GenerateError> {
        let holds = |&(c, len): &(usize, usize)| c >= rows && start + c <= len;
        let key = self.chunk_keys().filter(holds).min();
        key.filter(|_| rows > 0).ok_or_else(|| {
            GenerateError::Refused(format!("a chunk of {rows} tokens from position {start}"))
        })
    }

    /// Where a prompt may start whose first `common` tokens are those of a staged prompt of `held`:
    /// the last boundary of largest chunks they share, or 0 where a sliding layer's ring of `config`'s
    /// has lost a row of the window before it. A ring's rows are written on by the staged prompt's
    /// chunks past the boundary, padding too; the global layers keep every position. So too for a
    /// slot's sequence, whose rows past its prompt steps wrote.
    pub fn resumes(
        &self,
        config: &crate::glimmer::GlimmerConfig,
        held: usize,
        common: usize,
    ) -> usize {
        let largest = self.chunks.iter().copied().max().unwrap_or(1);
        let at = common / largest * largest;
        let written = held.next_multiple_of(largest);
        let spare = config.ring(largest) - (config.sliding_window - 1);
        if written.saturating_sub(at) <= spare {
            at
        } else {
            0
        }
    }

    /// The shortest length that holds `positions` of them.
    pub fn len_for(&self, positions: usize) -> Result<usize, GenerateError> {
        let holds = self.lens.iter().copied().filter(|&l| l >= positions);
        holds.min().ok_or(GenerateError::Capacity {
            needed: positions,
            max_len: self.max_len,
        })
    }

    fn check(&self) -> Result<(), GenerateError> {
        let whole = |x: usize| x >= 32 && x % 32 == 0;
        let ok = self.slots >= 1
            && !self.chunks.is_empty()
            && self.chunks.iter().all(|&c| whole(c) && c <= self.max_len)
            && self.lens.iter().all(|&l| whole(l) && l <= self.max_len)
            && self.lens.contains(&self.max_len)
            && self
                .checks
                .iter()
                .chain(&self.rounds)
                .all(|r| *r > 1 && STEP_ROWS.contains(r));
        ok.then_some(())
            .ok_or_else(|| GenerateError::Refused(format!("{self:?}")))
    }
}

/// Two shards on the cards of a mesh pair (`burn_tt::mesh_pair`): their parts cross over Ethernet,
/// both ways in one exchange.
#[derive(Clone, Copy, Debug)]
pub struct Ethernet;

impl<B: TracedBackend> Link<B> for Ethernet {
    fn all(&self, parts: Vec<Tensor<B, 3>>) -> Vec<Vec<Tensor<B, 3>>> {
        let own: [Tensor<B, 3>; 2] = parts.try_into().expect("a part on each of two cards");
        let native = own.clone().map(|t| [float(t)]);
        let [on0, on1] = exchange_many([&native[0], &native[1]])
            .unwrap_or_else(|e| panic!("the shards' exchange: {e}"));
        let wrap = |mut t: Vec<TtTensor>| {
            Tensor::from_primitive(TensorPrimitive::Float(B::from_native(t.remove(0))))
        };
        let [p0, p1] = own;
        vec![vec![p0, wrap(on0)], vec![wrap(on1), p1]]
    }
}

/// The name in a snapshot of set `i`'s trace of `key`.
fn kept_name(i: usize, key: Key) -> String {
    format!("{i} {key:?}")
}

/// Traces over one state: a card's, or both cards'.
enum Set {
    One(SharedStateTraces<Key>),
    Pair(Box<PairStateTraces<Key>>),
}

/// A pass's outputs and new state, by shard.
type Passed = (Vec<Vec<TtTensor>>, Vec<Vec<TtTensor>>);

/// `[card 0's, card 1's]` of a pair's two.
fn both<T>(v: Vec<T>) -> [T; 2] {
    v.try_into().ok().expect("one a card")
}

impl Set {
    fn new<B: TracedBackend>(
        devices: &[TtDevice],
        cache: &ShardedCache<B>,
    ) -> Result<Self, GenerateError> {
        Self::over(devices, native_state(cache.state().to_vec()))
    }

    /// Traces over `state`, `[card]` its tensors.
    fn over(devices: &[TtDevice], mut state: Vec<Vec<TtTensor>>) -> Result<Self, GenerateError> {
        Ok(match *devices {
            [_] => Set::One(SharedStateTraces::new(state.remove(0))?),
            [a, b] => Set::Pair(Box::new(PairStateTraces::new([a, b], both(state))?)),
            _ => {
                return Err(GenerateError::Refused(format!(
                    "a model on {} cards",
                    devices.len()
                )))
            }
        })
    }

    /// Every trace it has, by its name as set `i`'s.
    fn traces(&self, i: usize) -> Vec<(String, burn_tt::snapshot::Trace<'_>)> {
        match self {
            Set::One(set) => (set.traces())
                .map(|(&key, t)| (kept_name(i, key), t.into()))
                .collect(),
            Set::Pair(set) => (set.traces())
                .map(|(&key, t)| (kept_name(i, key), t.into()))
                .collect(),
        }
    }

    /// The traces of `keys` that [`Self::traces`] named, taken from `kept`, which has them.
    fn with_traces(
        self,
        i: usize,
        keys: &[Key],
        kept: &mut burn_tt::snapshot::Restored,
    ) -> Result<Self, GenerateError> {
        fn of<T>(
            i: usize,
            keys: &[Key],
            traces: &mut std::collections::HashMap<String, T>,
        ) -> Vec<(Key, T)> {
            let take = |&key: &Key| Some((key, traces.remove(&kept_name(i, key))?));
            keys.iter().filter_map(take).collect()
        }
        Ok(match self {
            Set::One(set) => Set::One(set.with_traces(of(i, keys, &mut kept.traces))?),
            Set::Pair(set) => Set::Pair(Box::new(set.with_traces(of(i, keys, &mut kept.pairs))?)),
        })
    }

    /// Keep its passes' residency plans for later processes (`SharedStateTraces::set_plan_name`).
    fn set_plan_name(&mut self, name: String) {
        match self {
            Set::One(set) => set.set_plan_name(name),
            Set::Pair(set) => set.set_plan_name(name),
        }
    }

    fn capture(
        &mut self,
        key: Key,
        inputs: &[Vec<TtTensor>],
        mut f: impl FnMut() -> Passed,
    ) -> Result<(), GenerateError> {
        match self {
            Set::One(set) => {
                let inputs: Vec<&TtTensor> = inputs[0].iter().collect();
                set.capture(key, &inputs, || {
                    let (mut outs, mut new) = f();
                    (outs.remove(0), new.remove(0))
                })?;
            }
            Set::Pair(set) => {
                set.capture(key, [&inputs[0], &inputs[1]], || {
                    let (outs, new) = f();
                    (both(outs), both(new))
                })?;
            }
        }
        Ok(())
    }

    /// Replay `key` with the same `inputs` on every card, reading back `wanted` of each card's
    /// outputs.
    fn replay(
        &self,
        key: Key,
        inputs: Vec<InputPayload>,
        wanted: &[usize],
    ) -> Result<Vec<Vec<OutputPayload>>, GenerateError> {
        let missing = || GenerateError::Refused(format!("no trace of {key:?}"));
        Ok(match self {
            Set::One(set) => {
                let trace = set.get(key).ok_or_else(missing)?;
                vec![trace.run_outputs(inputs, wanted)?.outputs]
            }
            Set::Pair(set) => {
                let trace = set.get(key).ok_or_else(missing)?;
                let run = trace.run_outputs([inputs.clone(), inputs], [wanted, wanted])?;
                run.runs.into_iter().map(|r| r.outputs).collect()
            }
        })
    }

    /// Each card's part of the logits that `key`'s last replay left there, read back.
    fn logits(&self, key: Key) -> Result<Vec<Vec<f32>>, GenerateError> {
        let missing = || GenerateError::Refused(format!("no trace of {key:?}"));
        let left = match self {
            Set::One(set) => vec![set.get(key).ok_or_else(missing)?.output_tensor(LOGITS)?],
            Set::Pair(set) => {
                let trace = set.get(key).ok_or_else(missing)?;
                vec![
                    trace.output_tensor(0, LOGITS)?,
                    trace.output_tensor(1, LOGITS)?,
                ]
            }
        };
        let read = |t| {
            try_read(Tensor::<TtBackend, 2>::from_primitive(
                TensorPrimitive::Float(t),
            ))
        };
        left.into_iter().map(read).collect()
    }

    /// Each card's state.
    fn state(&self) -> Vec<&[TtTensor]> {
        match self {
            Set::One(set) => vec![set.state()],
            Set::Pair(set) => set.state().iter().map(Vec::as_slice).collect(),
        }
    }
}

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

/// A model's chunks over a staging cache of one sequence and its steps over a cache of
/// [`Plan::slots`], each captured once. With one slot the two are one cache.
pub struct Traced<'m, B: TracedBackend> {
    model: &'m ShardedGlimmer<B>,
    plan: Plan,
    devices: Vec<TtDevice>,
    _caches: Vec<ShardedCache<B>>,
    /// The staging cache's set, and the slots' where they are not one.
    sets: Vec<Set>,
    /// Beside slots of their own, the sliding layers' rings as each slot's prompt left them, `[card]`
    /// a tensor for each of [`Set::state`]'s in its order, a global layer's a token one: a reply's
    /// steps write round the slot's own rings, and what follows may share the prompt alone, not the
    /// reply.
    rings: Vec<Vec<TtTensor>>,
    /// The tokens of the prompt committed to each slot.
    prompts: Vec<std::cell::Cell<usize>>,
    /// What the staging cache holds, and what each slot does.
    staged: RefCell<Staged>,
    fed: RefCell<Vec<Vec<i32>>>,
    /// Earlier prompts in the host's memory ([`Self::keep_on_host`]).
    host: RefCell<Option<Host>>,
    /// The last pass, where it chose.
    chose: RefCell<Option<Chose>>,
    /// The rounds of slots that had a request, so far.
    rounds: Cell<Rounds>,
    /// [`Self::taken`].
    taken: Vec<(String, u64)>,
}

/// The staging cache's sequence: its tokens, and the position its rings were written up to, padding
/// and all.
#[derive(Default)]
struct Staged {
    tokens: Vec<i32>,
    written: usize,
}

/// A pass whose logits are on the cards until the next.
struct Chose {
    set: usize,
    key: Key,
    /// The position each of its rows fed: a slot's each for a step, as many a slot for a round, one for a
    /// chunk.
    positions: Vec<usize>,
}

fn ints<B: TracedBackend, const D: usize>(
    values: Vec<i32>,
    dims: [usize; D],
    device: &TtDevice,
) -> Tensor<B, D, Int> {
    Tensor::from_data(TensorData::new(values, dims), device)
}

/// The same ids on every card, and the trace inputs they are.
fn on_each<B: TracedBackend, const D: usize>(
    values: Vec<i32>,
    dims: [usize; D],
    devices: &[TtDevice],
) -> (Vec<Tensor<B, D, Int>>, Vec<TtTensor>) {
    let each: Vec<_> = devices
        .iter()
        .map(|d| ints(values.clone(), dims, d))
        .collect();
    let native = each.iter().map(input).collect();
    (each, native)
}

/// `[argument][card]` as `[card][argument]`.
fn by_card<const N: usize>(args: [Vec<TtTensor>; N]) -> Vec<Vec<TtTensor>> {
    let cards = args[0].len();
    (0..cards)
        .map(|c| args.iter().map(|a| a[c].clone()).collect())
        .collect()
}

fn native_state<B: TracedBackend>(state: Vec<Vec<Tensor<B, 4>>>) -> Vec<Vec<TtTensor>> {
    let native = |s: Vec<Tensor<B, 4>>| s.into_iter().map(float).collect();
    state.into_iter().map(native).collect()
}

impl<'m, B: TracedBackend> Traced<'m, B> {
    /// Capture every pass `plan` names, under the performance contract.
    pub fn new(model: &'m ShardedGlimmer<B>, plan: &Plan) -> Result<Self, GenerateError> {
        plan.check()?;
        if !plan.rounds.is_empty() && model.draft_config().is_none() {
            return Err(GenerateError::Refused(
                "rounds of a model without a draft".into(),
            ));
        }
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            let devices = model.devices();
            let landed = |what: &str| -> Result<(), GenerateError> {
                for d in &devices {
                    B::sync(d).map_err(|e| GenerateError::Refused(format!("{what}: {e:?}")))?;
                }
                Ok(())
            };
            // Where a build that is the last one's begins, that one's traces are put back in its place.
            let point = match model.snapshot_identity() {
                Some(of) if burn_tt::snapshot::enabled() => {
                    landed("the weights")?;
                    Point::here(&devices, &of, &format!("{plan:?}"))
                }
                _ => None,
            };
            if let Some(point) = &point {
                if let Some(kept) = point.restore(&[Self::named(plan)]) {
                    if let Some(traced) = Self::put_back(model, plan, &devices, kept)? {
                        return Ok(traced);
                    }
                }
            }
            let built = Self::build(model, plan)?;
            if let Some(point) = point {
                landed("the traces' build")?;
                built.save_build(point);
            }
            Ok(built)
        })
    }

    /// The sets a build over `plan` has: the staging cache's, and the slots' where they are not one.
    fn sets_of(plan: &Plan) -> usize {
        1 + usize::from(plan.slots > 1)
    }

    /// Set `i`'s traces.
    fn keys(plan: &Plan, i: usize) -> Vec<Key> {
        let passes = plan.lens.iter().flat_map(|&len| {
            let step = plan.rounds.is_empty().then_some(Key::Step(len));
            let rounds = plan.rounds.iter();
            let rounds = rounds.map(move |&rows| Key::DraftRound { rows, len });
            let checks = plan.checks.iter();
            let checks = checks.map(move |&rows| Key::Check { rows, len });
            step.into_iter().chain(rounds).chain(checks)
        });
        let passes = passes.filter(|_| i + 1 == Self::sets_of(plan));
        let chunks = plan.chunk_keys().map(|(c, len)| Key::Chunk { c, len });
        passes.chain(chunks.filter(|_| i == 0)).collect()
    }

    /// The names in a snapshot of every trace of a build.
    fn named(plan: &Plan) -> Vec<String> {
        let of = |i| {
            Self::keys(plan, i)
                .into_iter()
                .map(move |key| kept_name(i, key))
        };
        (0..Self::sets_of(plan)).flat_map(of).collect()
    }

    /// Keep what was just built for the next process ([`Self::put_back`]): each set's state on each card,
    /// then the slots' own rings, which are as many tensors.
    fn save_build(&self, point: Point) {
        // Rings of zeros nothing has read yet are not on the cards.
        self.rings
            .iter()
            .flatten()
            .for_each(TtTensor::ensure_resident);
        let states = self.sets.iter().flat_map(Set::state);
        let tensors: Vec<TtTensor> = (states.flatten().cloned())
            .chain(self.rings.iter().flatten().cloned())
            .collect();
        let sets = self.sets.iter().enumerate();
        let traces: Vec<_> = sets.flat_map(|(i, set)| set.traces(i)).collect();
        point.save(&tensors, &traces);
    }

    /// The build [`Self::save_build`] kept. `None` where it is not one over `plan`: nothing of it is left on the cards
    /// then.
    fn put_back(
        model: &'m ShardedGlimmer<B>,
        plan: &Plan,
        devices: &[TtDevice],
        mut kept: burn_tt::snapshot::Restored,
    ) -> Result<Option<Self>, GenerateError> {
        let (n, cards) = (Self::sets_of(plan), devices.len());
        let groups = n + usize::from(plan.slots > 1);
        let drafts = model.draft_config().map_or(0, |d| d.layers);
        let each = 2 * (model.depth() + drafts);
        if kept.tensors.len() != groups * cards * each {
            return Ok(None);
        }
        let mut tensors = std::mem::take(&mut kept.tensors).into_iter();
        let mut on_cards = || -> Vec<Vec<TtTensor>> {
            let card = |_| tensors.by_ref().take(each).collect();
            (0..cards).map(card).collect()
        };
        let mut sets = Vec::with_capacity(n);
        for i in 0..n {
            let keys = Self::keys(plan, i);
            sets.push(Set::over(devices, on_cards())?.with_traces(i, &keys, &mut kept)?);
        }
        let rings = match plan.slots {
            1 => Vec::new(),
            _ => on_cards(),
        };
        Ok(Some(Self {
            model,
            plan: plan.clone(),
            devices: devices.to_vec(),
            _caches: Vec::new(),
            sets,
            rings,
            prompts: vec![Default::default(); plan.slots],
            staged: RefCell::default(),
            fed: RefCell::new(vec![Vec::new(); plan.slots]),
            host: RefCell::default(),
            chose: RefCell::default(),
            rounds: Cell::default(),
            taken: Vec::new(),
        }))
    }

    fn build(model: &'m ShardedGlimmer<B>, plan: &Plan) -> Result<Self, GenerateError> {
        let devices = model.devices();
        let largest = plan.chunks.iter().copied().max().unwrap_or(1);
        let slots = plan.slots;
        // An eager pass of each kind first, so what the model's ops keep between calls (a scale's
        // upload, a table laid out again) is in place before a capture reads it: made in a capture
        // that plans L1, it is missing from the one that applies the plan, which is then refused.
        // Over caches of one chunk: an eager pass writes into a copy of its caches, which beside
        // long ones there is no room for.
        {
            let c = largest;
            let zero = on_each::<B, 1>(vec![0], [1], &devices).0;
            let tokens = on_each::<B, 2>(vec![0; c], [1, c], &devices).0;
            let (y, _) = model.chunk(&tokens, &zero, &zero, c, &model.cache(c, 1, c));
            let tokens = on_each::<B, 2>(vec![0; slots], [slots, 1], &devices).0;
            let positions = on_each::<B, 1>(vec![0; slots], [slots], &devices).0;
            let (stepped, _) = model.step(&tokens, &positions, c, &model.cache(c, slots, c));
            for y in y.into_iter().chain(stepped) {
                let _ = y.into_data();
            }
            for &rows in &plan.checks {
                let tokens = on_each::<B, 2>(vec![0; slots * rows], [slots, rows], &devices).0;
                let (y, _) = model.step(&tokens, &positions, c, &model.cache(c, slots, c));
                for y in y {
                    let _ = y.into_data();
                }
            }
            for &rows in &plan.rounds {
                let last = on_each::<B, 1>(vec![0; slots], [slots], &devices).0;
                let cache = model.cache(c, slots, c);
                for y in model.round(&last, &positions, rows, c, &cache).logits {
                    let _ = y.into_data();
                }
            }
        }
        // What is left where the engine says so (not a simulator's).
        let free = || burn_tt::gddr_free_bytes(devices[0]).map_or(0, |(_, all)| all);
        let (mut left, mut taken) = (free(), Vec::new());
        let mut took = |what: String| {
            let now = free();
            taken.push((what, left.saturating_sub(now)));
            left = now;
        };
        let mut caches = vec![model.cache(plan.max_len, 1, largest)];
        if slots > 1 {
            caches.push(model.cache(plan.max_len, slots, largest));
        }
        for cache in &caches {
            cache.upload_tables();
        }
        let rings = match slots {
            1 => Vec::new(),
            _ => native_state(caches[1].rings_apart()),
        };
        took(format!("the caches of {} positions", plan.max_len));
        let mut sets = Vec::new();
        for (i, cache) in caches.iter().enumerate() {
            let mut set = Set::new(&devices, cache)?;
            let model = std::any::type_name::<ShardedGlimmer<B>>();
            set.set_plan_name(format!("{model}, set {i} of {}", caches.len()));
            sets.push(set);
        }
        let last = sets.len() - 1;
        // Before each capture: one whose programs would lie scattered between others' is refused, and
        // only a lone card's is taken again by itself.
        let room = || devices.iter().try_for_each(clear_unprotected_programs);
        for &len in &plan.lens {
            if plan.rounds.is_empty() {
                room()?;
                let (tokens, t) = on_each::<B, 2>(vec![0; slots], [slots, 1], &devices);
                let (positions, p) = on_each::<B, 1>(vec![0; slots], [slots], &devices);
                sets[last].capture(Key::Step(len), &by_card([t, p]), || {
                    Self::passed(model.step(&tokens, &positions, len, &caches[last]))
                })?;
                took(format!("{:?}", Key::Step(len)));
            }
            for &rows in &plan.rounds {
                room()?;
                let (tokens, t) = on_each::<B, 1>(vec![0; slots], [slots], &devices);
                let (positions, p) = on_each::<B, 1>(vec![0; slots], [slots], &devices);
                sets[last].capture(Key::DraftRound { rows, len }, &by_card([t, p]), || {
                    let round = model.round(&tokens, &positions, rows, len, &caches[last]);
                    let (mut outs, state) = Self::passed((round.logits, round.state));
                    for (outs, tokens) in outs.iter_mut().zip(round.tokens) {
                        outs.push(B::int_native(tokens.into_primitive()));
                    }
                    (outs, state)
                })?;
                took(format!("{:?}", Key::DraftRound { rows, len }));
            }
            for &rows in &plan.checks {
                room()?;
                let (tokens, t) = on_each::<B, 2>(vec![0; slots * rows], [slots, rows], &devices);
                let (positions, p) = on_each::<B, 1>(vec![0; slots], [slots], &devices);
                sets[last].capture(Key::Check { rows, len }, &by_card([t, p]), || {
                    Self::passed(model.step(&tokens, &positions, len, &caches[last]))
                })?;
                took(format!("{:?}", Key::Check { rows, len }));
            }
        }
        let mut capture_chunks = || {
            for (c, len) in plan.chunk_keys() {
                room()?;
                let (tokens, t) = on_each::<B, 2>(vec![0; c], [1, c], &devices);
                let (start, s) = on_each::<B, 1>(vec![0], [1], &devices);
                let (end, e) = on_each::<B, 1>(vec![0], [1], &devices);
                sets[0].capture(Key::Chunk { c, len }, &by_card([t, s, e]), || {
                    Self::passed(model.chunk(&tokens, &start, &end, len, &caches[0]))
                })?;
                took(format!("{:?}", Key::Chunk { c, len }));
            }
            Ok(())
        };
        match devices[..] {
            [a, b] => with_chunk_reuse(&a, || with_chunk_reuse(&b, &mut capture_chunks)),
            _ => with_chunk_reuse(&devices[0], capture_chunks),
        }?;
        Ok(Self {
            model,
            plan: plan.clone(),
            devices,
            _caches: caches,
            sets,
            rings,
            prompts: vec![Default::default(); slots],
            staged: RefCell::default(),
            fed: RefCell::new(vec![Vec::new(); slots]),
            host: RefCell::default(),
            chose: RefCell::default(),
            rounds: Cell::default(),
            taken,
        })
    }

    /// A pass's results as a trace leaves them, on each card: its part of the logits ([`LOGITS`]),
    /// each row's first largest of them and its value ([`BEST`]), and the new state.
    fn passed((logits, state): (Vec<Tensor<B, 2>>, Vec<Vec<Tensor<B, 4>>>)) -> Passed {
        let outs = logits.into_iter().map(|y| {
            // The value by a reduction: a `gather` of one column reads the whole row on one unit.
            let next = greedy(y.clone());
            let value = y.clone().max_dim(1);
            vec![float(y), B::int_native(next.into_primitive()), float(value)]
        });
        (outs.collect(), native_state(state))
    }

    pub fn model(&self) -> &'m ShardedGlimmer<B> {
        self.model
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// The first card's GDDR bytes the caches took, then each trace, in the order they were made: a
    /// trace keeps its lists, its programs and the tensors its replays write.
    pub fn taken(&self) -> &[(String, u64)] {
        &self.taken
    }

    /// Of a lone card's traces, the bytes of [`Self::taken`] that are lists and that are programs.
    pub fn lists(&self) -> Result<Vec<(String, [u64; 2])>, GenerateError> {
        let mut all = Vec::new();
        for set in &self.sets {
            let Set::One(set) = set else { continue };
            for (key, units) in set.footprint()?.traces {
                let units = units.iter().flatten();
                let bytes = units.fold([0; 2], |[l, p], u| {
                    [l + u.gddr_bytes, p + u.program_store_bytes]
                });
                all.push((format!("{key:?}"), bytes));
            }
        }
        Ok(all)
    }

    pub fn devices(&self) -> &[TtDevice] {
        &self.devices
    }

    /// `tokens` (at most the largest chunk) written into the staging cache from `start` on, by the
    /// smallest chunk that holds them; with `last`, the token it chooses after them.
    pub fn chunk(
        &self,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError> {
        let mut picks = [last];
        let outs = self.run_chunk(tokens, start, outputs(&picks))?;
        if picks[0].is_none() {
            return Ok(None);
        }
        let next = self.choose(outs, &mut picks)?[0];
        let (c, len) = self.plan.chunk_for(tokens.len(), start)?;
        *self.chose.borrow_mut() = Some(Chose {
            set: 0,
            key: Key::Chunk { c, len },
            positions: vec![start + tokens.len() - 1],
        });
        Ok(Some(next))
    }

    /// Choose again after the token at `position`, only from those `allowed` ([`choose_allowed`]): one that
    /// the last pass fed, `slot`'s of a step or the last of a prompt, whose slot is not known before it is
    /// committed. Every row's logits are read back for one's.
    pub fn choose_again(
        &self,
        slot: usize,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        check_sampler(sampler)?;
        let chose = self.chose.borrow();
        let of = chose.as_ref().and_then(|of| {
            let rows = match of.key {
                Key::Chunk { .. } => 0..1,
                _ => {
                    let each = of.positions.len() / self.plan.slots;
                    slot * each..(slot + 1) * each
                }
            };
            let mut rows = rows.into_iter();
            let row = rows.find(|&r| of.positions.get(r) == Some(&position))?;
            Some((of, row))
        });
        let (of, row) = of.ok_or_else(|| {
            GenerateError::Refused(format!(
                "another choice after position {position} of slot {slot}"
            ))
        })?;
        let part = self.model.config().vocab / self.model.shards();
        let mut logits = Vec::with_capacity(self.model.config().vocab);
        for card in self.sets[of.set].logits(of.key)? {
            if card.len() != of.positions.len() * part {
                return Err(GenerateError::Refused("a pass's logits".into()));
            }
            logits.extend_from_slice(&card[row * part..(row + 1) * part]);
        }
        choose_allowed(&mut logits, allowed, sampler, draws)
    }

    /// [`Self::chunk`] for its logits after `tokens`, the whole vocabulary's.
    pub fn chunk_logits(&self, tokens: &[i32], start: usize) -> Result<Vec<f32>, GenerateError> {
        let outs = self.run_chunk(tokens, start, &[LOGITS])?;
        Ok(self.rows(outs, 1)?.remove(0))
    }

    /// The cards' `wanted` outputs of the smallest chunk that holds `tokens`, run from `start`.
    fn run_chunk(
        &self,
        tokens: &[i32],
        start: usize,
        wanted: &[usize],
    ) -> Result<Vec<Vec<OutputPayload>>, GenerateError> {
        *self.chose.borrow_mut() = None;
        let (c, len) = self.plan.chunk_for(tokens.len(), start)?;
        let mut padded: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        padded.resize(c, 0);
        let chunk = Chunk {
            start,
            c,
            n: tokens.len(),
        };
        let inputs = chunk_inputs(padded, chunk);
        let mut staged = self.staged.borrow_mut();
        // Of a chunk that fails nothing says what it wrote.
        let mut before = std::mem::take(&mut *staged).tokens;
        let outs = self.sets[0].replay(Key::Chunk { c, len }, inputs, wanted)?;
        // Past a gap the rows are another sequence's.
        if start <= before.len() {
            before.truncate(start);
            before.extend_from_slice(tokens);
            staged.tokens = before;
        }
        staged.written = start + c;
        Ok(outs)
    }

    /// `n` rows of logits, each the cards' parts side by side ([`LOGITS`] alone read back).
    fn rows(
        &self,
        cards: Vec<Vec<OutputPayload>>,
        n: usize,
    ) -> Result<Vec<Vec<f32>>, GenerateError> {
        let part = self.part();
        let mut rows = vec![Vec::with_capacity(self.model.config().vocab); n];
        for outs in cards {
            match outs.first() {
                Some(OutputPayload::F32(v)) if v.len() == n * part => rows
                    .iter_mut()
                    .zip(v.chunks(part))
                    .for_each(|(row, v)| row.extend_from_slice(v)),
                _ => return Err(GenerateError::Refused("a pass's logits".into())),
            }
        }
        Ok(rows)
    }

    /// Each row's token by its pick, of what the cards' passes left ([`Self::passed`]): the first
    /// largest where it has none.
    fn choose(
        &self,
        cards: Vec<Vec<OutputPayload>>,
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<i32>, GenerateError> {
        let of = self.best(cards, picks.len())?;
        // A row at a time on the host's cores: a draw reads every logit of its row.
        let rows = picks.par_iter_mut().enumerate().map(|(r, pick)| {
            pick.as_mut().map_or(of.greedy[r], |(sampler, draws)| {
                of.choose(r, sampler, draws)
            })
        });
        Ok(rows.collect())
    }

    /// A card's part of the vocabulary.
    fn part(&self) -> usize {
        self.model.config().vocab / self.model.shards()
    }

    /// Each of `n` rows' first largest token over the cards' parts ([`BEST`]), and the parts of the
    /// logits where they were read back after them.
    fn best(&self, cards: Vec<Vec<OutputPayload>>, n: usize) -> Result<Choices, GenerateError> {
        let refused = |what: &str| GenerateError::Refused(format!("a pass's {what}"));
        let part = self.part();
        let mut best = vec![(0, f32::NEG_INFINITY); n];
        let mut logits = Vec::new();
        for (card, outs) in cards.into_iter().enumerate() {
            let mut outs = outs.into_iter();
            let (ids, values) = match (outs.next(), outs.next()) {
                (Some(OutputPayload::Bits(i)), Some(OutputPayload::F32(v)))
                    if i.len() == n && v.len() == n =>
                {
                    (i, v)
                }
                _ => return Err(refused("choices")),
            };
            for ((best, id), value) in best.iter_mut().zip(ids).zip(values) {
                // A tie is the lower token's, as `argmax` breaks it.
                if value > best.1 {
                    *best = ((card * part) as i32 + id as i32, value);
                }
            }
            match outs.next() {
                None => {}
                Some(OutputPayload::F32(v)) if v.len() == n * part => logits.push(v),
                Some(_) => return Err(refused("logits")),
            }
        }
        Ok(Choices {
            greedy: best.into_iter().map(|b| b.0).collect(),
            logits,
            rows: n,
        })
    }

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
        let next = self.choose(outs, picks)?;
        *self.chose.borrow_mut() = Some(Chose {
            set: self.sets.len() - 1,
            key: Key::Step(self.plan.len_for(furthest + 1)?),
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
        let mut none: Vec<Option<Pick<'_>>> = (0..tokens.len()).map(|_| None).collect();
        self.choose(outs, &mut none)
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
        let drawn = picks.iter().flatten().any(|p| p.0.draws());
        let wanted: &[usize] = match drawn {
            true => &[DRAFTED, BEST[0], BEST[1], LOGITS],
            false => &[DRAFTED, BEST[0], BEST[1]],
        };
        let key = |len| Key::DraftRound { rows, len };
        let mut outs = self.run(key, rows, last, positions, furthest, wanted)?;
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
        let of = self.best(outs, n * rows)?;
        let each = picks.par_iter_mut().zip(live).enumerate();
        let next: Vec<Vec<i32>> = each
            .map(|(s, (pick, live))| {
                if !live {
                    return Vec::new();
                }
                let guesses = &drafts[s * rows + 1..(s + 1) * rows];
                accept(guesses, |row| match pick {
                    Some((sampler, draws)) => of.choose(s * rows + row, sampler, draws),
                    None => of.greedy[s * rows + row],
                })
            })
            .collect();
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
        set.replay(key(len), inputs, wanted)
    }
}

/// How a row's next token is chosen: its sampler, and the draws it reads on.
pub type Pick<'a> = (&'a Sampler, &'a mut Draws);

/// A pass's outputs on each card ([`Traced::passed`]).
const LOGITS: usize = 0;
const BEST: [usize; 2] = [1, 2];
/// A round's tokens, each slot's last and its drafts.
const DRAFTED: usize = 3;

/// The outputs `picks` choose from: the logits only where one draws.
fn outputs(picks: &[Option<Pick<'_>>]) -> &'static [usize] {
    let drawn = picks.iter().flatten().any(|p| p.0.draws());
    match (drawn, picks.iter().any(Option::is_some)) {
        (true, _) => &[BEST[0], BEST[1], LOGITS],
        (false, true) => &BEST,
        (false, false) => &[],
    }
}

/// How a card holds the model: BFP8 matrices, a BF16 token table, BF16 activations into the
/// products and BF16 keys and values.
pub fn card_storage<B: TracedBackend>() -> super::sharded::Storage<'static, B> {
    use burn_tt::storage::{from_source, StorageFormat};
    super::sharded::Storage {
        matrix: &|s, d| from_source(s, StorageFormat::Bfp8, d),
        table: &|s, d| super::sharded::f32s(&*s, d).cast(DType::BF16),
        operand: DType::BF16,
        kv: DType::BF16,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A long prompt's last few tokens go in a large chunk where no small one attends that far, and
    /// every prompt's schedule (whole largest chunks, then the rest) has its trace.
    #[test]
    fn a_chunk_runs_the_smallest_trace_that_holds_it() {
        let plan = Plan::for_context(262_144, 4, &[128, 960]);
        assert_eq!(plan.lens, [263_040, 66_240, 17_280, 4_800]);
        let small: Vec<_> = plan.chunk_keys().filter(|k| k.0 == 128).collect();
        assert_eq!(small, [(128, 17_280), (128, 4_800)]);
        assert_eq!(plan.chunk_keys().count(), 6);
        assert_eq!(plan.chunk_for(20, 0).unwrap(), (128, 4_800));
        assert_eq!(plan.chunk_for(129, 0).unwrap(), (960, 4_800));
        assert_eq!(plan.chunk_for(128, 16_320).unwrap(), (128, 17_280));
        assert_eq!(plan.chunk_for(1, 17_280).unwrap(), (960, 66_240));
        assert_eq!(plan.chunk_for(1, 262_080).unwrap(), (960, 263_040));
        assert!(plan.chunk_for(1, 263_040).is_err());
        assert!(plan.chunk_for(0, 0).is_err());
        assert!(plan.chunk_for(961, 0).is_err());
        // One size attends to every length, however small it is.
        let one = Plan::for_context(262_144, 1, &[128]);
        assert_eq!(one.chunk_keys().count(), one.lens.len());
        // A chunk of a quarter of the cache or more: no length rounds back up to the one before.
        for chunk in [16_384, 65_536, 262_144] {
            let lens = Plan::for_context(262_144, 4, &[chunk]).lens;
            assert!(lens.windows(2).all(|w| w[1] < w[0]), "{chunk}: {lens:?}");
        }
    }

    /// Every start [`Plan::resumes`] gives finds the whole window before it in a ring that the staged
    /// prompt's chunks, padding and all, were written round; and a prompt that goes on from the whole
    /// of the staged one never starts over, but where that ends within a chunk past the boundary.
    #[test]
    fn a_prompt_resumes_only_where_the_ring_still_holds_the_window() {
        let plan = Plan::for_context(262_144, 4, &[128, 960]);
        let config = &crate::glimmer::MUSE_GLIMMER_1_5;
        let (ring, window) = (config.ring(960), config.sliding_window);
        let (mut resumed, mut over) = (0, 0);
        for held in (1..12_000).step_by(37) {
            // The position each row holds after the staged prompt.
            let mut rows = vec![usize::MAX; ring];
            for start in (0..held).step_by(960) {
                let c = plan.chunk_for((held - start).min(960), start).unwrap().0;
                (start..start + c).for_each(|p| rows[p % ring] = p);
            }
            for common in [held, held - held / 9, held / 2, 0] {
                let at = plan.resumes(config, held, common);
                assert!(at <= common && at % 960 == 0);
                let seen = (at + 1).saturating_sub(window)..at;
                assert!(
                    seen.into_iter().all(|p| rows[p % ring] == p),
                    "{held}, {common}: {at}"
                );
                resumed += usize::from(at > 0);
                over += usize::from(at == 0 && common >= 960);
            }
            assert_eq!(plan.resumes(config, held, held), held / 960 * 960);
        }
        assert!(
            resumed > 300 && over > 100,
            "{resumed} resumed, {over} started over"
        );
    }
}
