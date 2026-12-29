//! One stage on its cards: its caches, a slot's each, and the traces captured over them.

use std::cell::RefCell;
use std::collections::BTreeMap;

use burn::tensor::{DType, Int, Tensor, TensorData};
use burn_tt::snapshot::Point;
use burn_tt::{InputPayload, TtDevice, TtTensor};

use super::decoder::{Chosen, Enter, Fed, Guessed, Left, ShardedDecoder};
#[cfg(doc)]
use super::TracedPipeline;
#[cfg(doc)]
use crate::generate::FixedShapeDecoder;
use crate::generate::{
    cache_over, chunk_inputs, clear_unprotected_programs, float, float_input, greedy, ids, index,
    input, noted, padded, snapshot_point, try_read, CatchUp, Chunk, FixedShapeCache, GenerateError,
    Kept, Key, Shapes, TracedBackend,
};
use crate::parallel::{with_reuse_on, StateTraces};

/// A chunk's inputs at `stage`: its tokens, its position and the host's `rows` of it at the first;
/// at a later one its streams are there already. `follows`: with the token after each row, which the
/// last stage takes where it guesses.
pub(super) fn chunk_payloads(
    prompt: &[i32],
    chunk: Chunk,
    stage: usize,
    rows: Option<Vec<f32>>,
    follows: bool,
) -> Vec<Option<InputPayload>> {
    let tokens = match stage {
        0 => padded(prompt, chunk).iter().map(|&t| t as u32).collect(),
        _ => Vec::new(),
    };
    let mut inputs: Vec<_> = chunk_inputs(tokens, chunk).into_iter().map(Some).collect();
    if stage > 0 {
        inputs[0] = None;
    }
    if follows {
        // The token after each row; after the prompt's last, not known yet, anything
        // ([`StagedDecoder::guess`] writes that row again).
        let after = prompt[chunk.start + 1..].iter().map(|&t| t as u32);
        let after = after.chain(std::iter::repeat(0)).take(chunk.c).collect();
        inputs.push(Some(InputPayload::Bits(after)));
    }
    inputs.extend(rows.map(|r| Some(InputPayload::F32(r))));
    inputs
}

/// One sequence's caches on a stage's cards, and the traces over them.
pub(super) struct Lane<C> {
    /// A shard's each.
    pub(super) caches: Vec<C>,
    pub(super) set: StateTraces<Key>,
    catch_up: RefCell<CatchUp>,
    /// Where each shard's cache can be gone on from: the same positions on every one of every stage.
    pub(super) kept: RefCell<Vec<Kept>>,
}

impl<C> Lane<C> {
    /// [`Kept::go_to`] on every card.
    pub(super) fn go_to(&self, start: usize) -> Result<(), GenerateError> {
        let mut kept = self.kept.borrow_mut();
        let mut each = kept.iter_mut().enumerate();
        each.try_for_each(|(c, k)| k.go_to(self.set.card(c), start))
    }

    /// [`Kept::leave`] on every card.
    pub(super) fn leave(&self) {
        self.kept.borrow_mut().iter_mut().for_each(Kept::leave);
    }

    /// [`Kept::arrived`] on every card.
    pub(super) fn arrived(&self, position: usize, keep: bool) -> Result<(), GenerateError> {
        let mut kept = self.kept.borrow_mut();
        let mut each = kept.iter_mut().enumerate();
        each.try_for_each(|(c, k)| k.arrived(self.set.card(c), position, keep))
    }
}

/// One stage on its cards, one a shard: its caches and its traces over them.
pub(super) struct Stage<'m, M: ShardedDecoder<B>, B: TracedBackend> {
    pub(super) model: &'m M,
    /// By shard.
    pub(super) devices: Vec<TtDevice>,
    /// A slot's each ([`TracedPipeline::with_slots`]); one for a pipeline of one sequence.
    pub(super) lanes: Vec<Lane<M::Cache>>,
    /// The streams a hop writes for a stage after the first, by a chunk's rows (`None`: a step's one row):
    /// the input buffer of every trace of that many, by shard.
    pub(super) taken: BTreeMap<Option<usize>, Vec<TtTensor>>,
    /// The tokens a round takes; 0: it runs none.
    held: usize,
}

/// A stage's pass: its lane, its trace, its inputs (`None`: what is there), and whether its outputs are
/// read.
pub(super) type Pass = (usize, Key, Vec<Option<InputPayload>>, bool);

/// The name in a snapshot of slot `lane`'s trace of `key`.
fn snapshot_name(lane: usize, key: Key) -> String {
    format!("{lane} {key:?}")
}

/// The stages of a pipeline loaded at once, each on a thread of its own (in turn where two are on one
/// card): `load(s, device)` is stage `s`. What a card is sent and in which order is as if they were
/// loaded in turn. The first stage's error if several have one.
pub fn load_stages<M: Send, E: Send>(
    devices: &[TtDevice],
    load: impl Fn(usize, TtDevice) -> Result<M, E> + Sync,
) -> Result<Vec<M>, E> {
    each_stage(devices, "load", false, |s| load(s, devices[s]))
}

/// `f` of every stage, each on a thread of its own; `in_turn`, or where two are on one card, one after
/// another on this one, up to the first error.
pub(super) fn each_stage<T: Send, E: Send>(
    devices: &[TtDevice],
    what: &str,
    in_turn: bool,
    f: impl Fn(usize) -> Result<T, E> + Sync,
) -> Result<Vec<T>, E> {
    let shared = (1..devices.len()).any(|s| devices[..s].contains(&devices[s]));
    if in_turn || shared || devices.len() < 2 {
        return (0..devices.len()).map(f).collect();
    }
    let f = &f;
    let all: Vec<Result<T, E>> = std::thread::scope(|scope| {
        let threads = (0..devices.len()).map(|s| {
            std::thread::Builder::new()
                .name(format!("{what} stage {s}"))
                .spawn_scoped(scope, move || f(s))
                .expect("a thread a stage")
        });
        let threads: Vec<_> = threads.collect();
        // Every one joined before any panic goes on.
        let ended: Vec<_> = threads.into_iter().map(|t| t.join()).collect();
        let ended = ended.into_iter();
        ended
            .map(|t| t.unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect()
    });
    all.into_iter().collect()
}

/// One index, as a trace's input.
pub(super) fn one(x: usize) -> Option<InputPayload> {
    Some(InputPayload::Bits(vec![x as u32]))
}

/// The rows a pass of `key` enters a stage with, `None` for a step's one; a round's are `held`.
fn rows_of(key: Key, held: usize) -> Option<usize> {
    match key {
        Key::Chunk { c, .. } => Some(c),
        Key::Round(_) => Some(held),
        _ => None,
    }
}

impl<'m, B: TracedBackend, M: ShardedDecoder<B>> Stage<'m, M, B> {
    /// [`Stage::build`], kept for the next process ([`burn_tt::snapshot`]) once what it made in passing
    /// is gone from the card.
    pub(super) fn kept(
        model: &'m M,
        s: usize,
        shapes: &Shapes,
        guesses: usize,
        lanes: usize,
        devices: &[TtDevice],
    ) -> Result<Self, GenerateError> {
        let (stage, point) = Self::build(model, s, shapes, guesses, lanes, devices)?;
        if let Some(point) = point {
            for device in devices {
                B::sync(device)
                    .map_err(|e| GenerateError::Refused(format!("stage {s}, its build: {e:?}")))?;
            }
            stage.keep(point);
        }
        Ok(stage)
    }

    /// Stage `s`, captured on `devices`, a shard each, and where its build began if it is to be kept
    /// ([`Stage::keep`]): as `TracedGenerator`'s build, every shape run eagerly
    /// first, so what the model keeps between calls is made before the captures.
    fn build(
        model: &'m M,
        s: usize,
        shapes: &Shapes,
        guesses: usize,
        lanes: usize,
        devices: &[TtDevice],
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
        let point = snapshot_point::<B>(model.snapshot_identity(), &build, devices)?;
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
                let stage = Self::put_back(model, kept, &every, &sizes, shapes, lanes, devices);
                if let Some(stage) = stage? {
                    return Ok((Self { held, ..stage }, None));
                }
            }
        }
        let new_caches = || -> Vec<M::Cache> {
            let each = devices.iter().enumerate();
            each.map(|(r, d)| model.new_cache(r, shapes.max_len, d))
                .collect()
        };
        let mut caches = new_caches();
        let set_states = |caches: &mut [M::Cache], states: Vec<Vec<Tensor<B, 4>>>| {
            assert_eq!(states.len(), caches.len(), "a state a shard");
            let each = caches.iter_mut().zip(states);
            each.for_each(|(cache, state)| cache.set_state(state));
        };
        let rows_of = |key: Key| rows_of(key, held);
        let mut entered: BTreeMap<Option<usize>, Vec<Tensor<B, 2>>> = BTreeMap::new();
        if s > 0 {
            for &key in &keys {
                let rows = rows_of(key);
                entered.entry(rows).or_insert_with(|| {
                    let of = [rows.unwrap_or(1), model.width()];
                    let zeros = |d| Tensor::zeros(of, (d, DType::F32));
                    devices.iter().map(zeros).collect()
                });
            }
        }
        let taken: BTreeMap<Option<usize>, Vec<TtTensor>> = (entered.iter())
            .map(|(&rows, x)| (rows, x.iter().map(float_input).collect()))
            .collect();
        // What each shard is fed of a pass of `key`.
        let feed = |key: Key| -> Vec<Fed<B>> {
            let rows = rows_of(key).unwrap_or(1);
            let on = |(r, d): (usize, &TtDevice)| Fed {
                enter: match entered.get(&rows_of(key)) {
                    Some(x) => Enter::Streams(x[r].clone()),
                    None => Enter::Tokens(ids(&vec![0; rows], d)),
                },
                start: index(0, d),
                last: index(0, d),
                next: (follows && matches!(key, Key::Chunk { .. })).then(|| ids(&vec![0; rows], d)),
                rows: model.host_input(&[], &[0], rows).map(|v| {
                    let of = [1, rows, model.host_rows()];
                    Tensor::from_data(TensorData::new(v, of), d)
                }),
            };
            devices.iter().enumerate().map(on).collect()
        };
        let pass = |key: Key, fed: Vec<Fed<B>>, caches: &[M::Cache]| match key {
            Key::Chunk { len, .. } => model.chunk_on(fed, len, caches),
            Key::Round(len) => model.round_on(fed, len, caches),
            Key::Step(len) => model.step_on(fed, len, caches),
            Key::Fresh
            | Key::CatchUp
            | Key::Guess(_)
            | Key::Settle
            | Key::Check { .. }
            | Key::DraftRound { .. } => unreachable!("not a pass of a pipeline"),
        };
        for &key in &keys {
            burn_tt::may_build()?;
            let _warm = span(Time::WarmUp);
            noted(format!("stage {s}, warm-up {key:?}"), || {
                let (out, states): (Vec<_>, _) = pass(key, feed(key), &caches).into_iter().unzip();
                set_states(&mut caches, states);
                for y in out {
                    try_read(y)
                        .map_err(|e| GenerateError::Refused(format!("stage {s}, {key:?}: {e}")))?;
                }
                Ok::<_, GenerateError>(())
            })?;
        }
        if past.is_some() {
            burn_tt::may_build()?;
            let _warm = span(Time::WarmUp);
            let states = model.caught_up_on(&caches);
            set_states(&mut caches, states);
        }
        let zeros = || -> Vec<Tensor<B, 1, Int>> { devices.iter().map(|d| index(0, d)).collect() };
        // The tokens after each row, and the first row's position and the last row.
        let after = || -> Vec<Chosen<B>> {
            let on = |d| (ids(&vec![0; held], d), [index(0, d), index(0, d)]);
            devices.iter().map(on).collect()
        };
        if follows {
            for &len in rounds.clone() {
                burn_tt::may_build()?;
                let _warm = span(Time::WarmUp);
                let (out, states): (Vec<_>, _) =
                    model.guess_on(after(), len, &caches).into_iter().unzip();
                set_states(&mut caches, states);
                for guess in out.into_iter().flatten() {
                    guess.try_into_data().map_err(|e| {
                        GenerateError::Refused(format!("stage {s}, the guesses for {len}: {e}"))
                    })?;
                }
            }
        }
        if held > 0 {
            burn_tt::may_build()?;
            let _warm = span(Time::WarmUp);
            let states = model.settled_on(zeros(), &caches);
            set_states(&mut caches, states);
        }
        // Every slot's cache is made before any capture, as the first's.
        let others: Vec<_> = (1..lanes).map(|_| new_caches()).collect();
        let native =
            |state: Vec<Tensor<B, 4>>| -> Vec<TtTensor> { state.into_iter().map(float).collect() };
        let mut lanes = Vec::new();
        for caches in std::iter::once(caches).chain(others) {
            let state: Vec<_> = caches.iter().map(|c| native(c.state())).collect();
            let mut set = StateTraces::new(devices, state)?;
            set.set_plan_scope({
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                (std::any::type_name::<M>(), model as *const M as usize, s).hash(&mut h);
                h.finish()
            });
            set.set_plan_name(format!("{}, stage {s}", std::any::type_name::<M>()));
            let kept = caches.iter().zip(devices);
            let kept = kept.map(|(cache, d)| Kept::new::<B, _>(cache, d));
            lanes.push(Lane {
                kept: RefCell::new(kept.collect()),
                catch_up: RefCell::new(CatchUp::new(past)),
                caches,
                set,
            });
        }
        let states = |states: Vec<Vec<Tensor<B, 4>>>| -> Vec<Vec<TtTensor>> {
            states.into_iter().map(native).collect()
        };
        let nothing = || -> Vec<Vec<TtTensor>> { devices.iter().map(|_| Vec::new()).collect() };
        let capture = |lane: &mut Lane<M::Cache>, key: Key| {
            let Lane { caches, set, .. } = lane;
            let fed = feed(key);
            let held = |(r, fed): (usize, &Fed<B>)| {
                let mut held = vec![match (&fed.enter, taken.get(&rows_of(key))) {
                    (Enter::Tokens(t), _) => input(t),
                    (Enter::Streams(_), Some(x)) => x[r].clone(),
                    (Enter::Streams(_), None) => unreachable!("the streams a stage enters with"),
                }];
                held.push(input(&fed.start));
                if matches!(key, Key::Chunk { .. } | Key::Round(_)) {
                    held.push(input(&fed.last));
                }
                held.extend(fed.next.as_ref().map(input));
                held.extend(fed.rows.as_ref().map(float_input));
                held
            };
            let inputs: Vec<Vec<TtTensor>> = fed.iter().enumerate().map(held).collect();
            if matches!(key, Key::Chunk { .. }) {
                devices.iter().try_for_each(clear_unprotected_programs)?;
            }
            noted(format!("stage {s}, capture {key:?}"), || {
                set.capture(key, &inputs, || {
                    let left = pass(key, fed.clone(), caches).into_iter();
                    let on = |(y, state): Left<B>| {
                        let mut out = vec![float(y.clone())];
                        if last_stage {
                            out.push(B::int_native(greedy(y).into_primitive()));
                        }
                        (out, native(state))
                    };
                    left.map(on).unzip()
                })
            })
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
                let chosen = after();
                let of = chosen.iter();
                let inputs = of.map(|(t, [start, last])| vec![input(t), input(start), input(last)]);
                let inputs: Vec<_> = inputs.collect();
                noted(format!("stage {s}, capture {:?}", Key::Guess(len)), || {
                    lane.set.capture(Key::Guess(len), &inputs, || {
                        let left = model.guess_on(chosen.clone(), len, &lane.caches);
                        let on = |(out, state): Guessed<B>| {
                            let out = out.into_iter().map(|t| B::int_native(t.into_primitive()));
                            (out.collect(), native(state))
                        };
                        left.into_iter().map(on).unzip()
                    })
                })?;
            }
        }
        for lane in lanes.iter_mut().filter(|_| held > 0) {
            let kept = zeros();
            let inputs: Vec<_> = kept.iter().map(|k| vec![input(k)]).collect();
            noted(format!("stage {s}, capture {:?}", Key::Settle), || {
                lane.set.capture(Key::Settle, &inputs, || {
                    let state = model.settled_on(kept.clone(), &lane.caches);
                    (nothing(), states(state))
                })
            })?;
        }
        with_reuse_on(devices, &mut || {
            lanes.iter_mut().try_for_each(|lane| {
                let mut chunks = keys.iter().filter(is_chunk);
                chunks.try_for_each(|&key| capture(lane, key))
            })
        })?;
        for lane in lanes.iter_mut().filter(|_| past.is_some()) {
            let start: Vec<_> = zeros().iter().map(|k| vec![input(k)]).collect();
            noted(format!("stage {s}, capture {:?}", Key::CatchUp), || {
                lane.set.capture(Key::CatchUp, &start, || {
                    (nothing(), states(model.caught_up_on(&lane.caches)))
                })
            })?;
        }
        let stage = Self {
            model,
            devices: devices.to_vec(),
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
            for (state, kept) in lane.set.state().into_iter().zip(&*lane.kept.borrow()) {
                tensors.extend_from_slice(state);
                tensors.extend(kept.tensors().cloned());
            }
        }
        tensors.extend(self.taken.values().flatten().cloned());
        let lanes = self.lanes.iter().enumerate();
        let traces = lanes.flat_map(|(i, lane)| {
            let traces = lane.set.traces().into_iter();
            traces.map(move |(key, trace)| (snapshot_name(i, key), trace))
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
        devices: &[TtDevice],
    ) -> Result<Option<Self>, GenerateError> {
        let past = model.catch_up_past(shapes.max_len);
        let mut tensors = std::mem::take(&mut kept.tensors).into_iter();
        let mut built = Vec::with_capacity(lanes);
        for i in 0..lanes {
            let (mut caches, mut states, mut own) = (Vec::new(), Vec::new(), Vec::new());
            for (r, device) in devices.iter().enumerate() {
                // For what a cache is besides its state; the state it made is dropped.
                let cache = model.new_cache(r, shapes.max_len, device);
                let Some((cache, state, kept)) = cache_over::<B, _>(cache, &mut tensors) else {
                    return Ok(None);
                };
                caches.push(cache);
                states.push(state);
                own.push(kept);
            }
            let named = every.iter().map(|&key| (key, snapshot_name(i, key)));
            let set = StateTraces::new(devices, states)?.with_traces(named, &mut kept)?;
            if set.traces().len() != every.len() {
                return Ok(None);
            }
            built.push(Lane {
                kept: RefCell::new(own),
                catch_up: RefCell::new(CatchUp::new(past)),
                caches,
                set,
            });
        }
        let mut taken = BTreeMap::new();
        for &rows in sizes {
            let each: Vec<TtTensor> = tensors.by_ref().take(devices.len()).collect();
            if each.len() != devices.len() {
                return Ok(None);
            }
            taken.insert(rows, each);
        }
        if tensors.next().is_some() {
            return Ok(None);
        }
        Ok(Some(Self {
            model,
            devices: devices.to_vec(),
            lanes: built,
            taken,
            held: 0,
        }))
    }

    pub(super) fn rows_of(&self, key: Key) -> Option<usize> {
        rows_of(key, self.held)
    }

    /// Before a replay of `key` over `lane`: the caches caught up for it
    /// ([`FixedShapeDecoder::catch_up_past`]).
    pub(super) fn catch_up(&self, lane: usize, key: Key) -> Result<(), GenerateError> {
        let lane = &self.lanes[lane];
        let (Key::Step(len) | Key::Chunk { len, .. } | Key::Round(len) | Key::Guess(len)) = key
        else {
            return Ok(());
        };
        if lane.catch_up.borrow_mut().before(len) {
            let start = vec![InputPayload::Bits(vec![0])];
            if let Err(e) = lane.set.replay(Key::CatchUp, start, &[]) {
                lane.catch_up.borrow_mut().forget();
                return Err(e.into());
            }
        }
        Ok(())
    }

    pub(super) fn footprint(&self) -> Result<burn_tt::SetFootprint<String>, GenerateError> {
        let mut traces = Vec::new();
        for (i, lane) in self.lanes.iter().enumerate() {
            let of = match self.lanes.len() {
                1 => String::new(),
                _ => format!("slot {i}, "),
            };
            let StateTraces::One(set) = &lane.set else {
                return Err(GenerateError::Refused(
                    "the footprint of the traces of a stage in shards".into(),
                ));
            };
            let f = set.footprint()?;
            traces.extend((f.traces.into_iter()).map(|(k, u)| (format!("{of}{k:?}"), u)));
        }
        Ok(burn_tt::SetFootprint {
            traces: traces.into_iter().collect(),
        })
    }
}
