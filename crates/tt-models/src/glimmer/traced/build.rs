//! [`Traced`] made: every pass its plan names captured, or put back from a snapshot.

use std::cell::{Cell, RefCell};

use burn::tensor::Tensor;
use burn_tt::snapshot::Point;
use burn_tt::{TtDevice, TtTensor};

use super::super::sharded::ShardedGlimmer;
use super::plan::Plan;
use super::{by_card, native_state, on_each, Passed, Set, Traced};
use crate::generate::{
    clear_unprotected_programs, float, greedy, GenerateError, Key, TracedBackend,
};
use crate::parallel::with_reuse_on;

/// The name in a snapshot of set `i`'s trace of `key`.
fn kept_name(i: usize, key: Key) -> String {
    format!("{i} {key:?}")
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
        let states = self.sets.iter().flat_map(Set::state);
        let tensors: Vec<TtTensor> = (states.flatten().cloned())
            .chain(self.rings.iter().flatten().cloned())
            .collect();
        let sets = self.sets.iter().enumerate();
        let traces: Vec<_> = sets
            .flat_map(|(i, set)| {
                let traces = set.traces().into_iter();
                traces.map(move |(key, t)| (kept_name(i, key), t))
            })
            .collect();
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
            let named = keys.iter().map(|&key| (key, kept_name(i, key)));
            sets.push(Set::new(devices, on_cards())?.with_traces(named, &mut kept)?);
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
        // Zeros stay on the host until something reads them: here, not in front of the first request, and
        // before the captures share out what GDDR is left.
        rings.iter().flatten().for_each(TtTensor::ensure_resident);
        took(format!("the caches of {} positions", plan.max_len));
        let mut sets = Vec::new();
        for (i, cache) in caches.iter().enumerate() {
            let mut set = Set::new(&devices, native_state(cache.state().to_vec()))?;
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
        with_reuse_on(&devices, &mut capture_chunks)?;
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
    /// each row's first largest of them and its value ([`BEST`]), its short lists of the largest
    /// ([`LISTS`]), and the new state.
    fn passed((logits, state): (Vec<Tensor<B, 2>>, Vec<Vec<Tensor<B, 4>>>)) -> Passed {
        let outs = logits.into_iter().map(|y| {
            // The value by a reduction: a `gather` of one column reads the whole row on one unit.
            let next = greedy(y.clone());
            let value = y.clone().max_dim(1);
            let lists = burn_tt::top_k_candidates(&y).expect("a card's logits are F32 rows");
            vec![
                float(y),
                B::int_native(next.into_primitive()),
                float(value),
                float(lists),
            ]
        });
        (outs.collect(), native_state(state))
    }
}
