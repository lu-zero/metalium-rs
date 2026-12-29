//! Building a [`TracedGenerator`]: its traces captured, or put back from a snapshot.

use burn::tensor::DType;
use burn_tt::{SharedStateTraces, TtDevice};

use super::super::decoder::{FixedShapeCache, FixedShapeDecoder};
use super::super::host_rows::host_tensor;
use super::super::kept::{cache_over, CatchUp, Kept};
use super::super::sampled_choices::SampledChoices;
use super::super::sampler::{greedy, Sampler};
#[cfg(doc)]
use super::super::shapes::schedule;
use super::super::shapes::{Shapes, PROBE_REFUSE_CHUNKS_FROM};
use super::super::trace_io::{
    clear_unprotected_programs, float, float_input, ids, index, input, snapshot_point,
    with_chunk_reuse, TracedBackend,
};
use super::super::{noted, try_read, GenerateError};
use super::{Key, TracedGenerator};

impl<'m, B: TracedBackend, M: FixedShapeDecoder<B>> TracedGenerator<'m, M, B> {
    /// [`Self::build_under`] under the model's contract, if it was made for one.
    pub(super) fn build(
        model: &'m M,
        shapes: &Shapes,
        device: &TtDevice,
        private: bool,
        sampler: Sampler,
    ) -> Result<Self, GenerateError> {
        let build = || {
            let (built, point) = Self::build_under(model, shapes, device, private, sampler)?;
            // Once what the build made in passing is gone from the card.
            if let Some(point) = point {
                B::sync(device)
                    .map_err(|e| GenerateError::Refused(format!("the traces' build: {e:?}")))?;
                built.keep(point);
            }
            Ok(built)
        };
        match model.numerics() {
            Some(numerics) => burn_tt::with_numerics(numerics, build),
            None => build(),
        }
    }

    /// The traces a build of `shapes` makes, over one cache.
    fn keys(model: &M, shapes: &Shapes) -> Vec<Key> {
        let steps = shapes.steps.iter();
        let held = model.held_rows() > 0;
        let rounds = steps.clone().filter(|_| held).map(|&l| Key::Round(l));
        let past = model.catch_up_past(shapes.max_len);
        (steps.map(|&l| Key::Step(l)))
            .chain(rounds)
            .chain(held.then_some(Key::Settle))
            .chain(model.has_fresh_state().then_some(Key::Fresh))
            .chain(
                shapes
                    .chunk_keys()
                    .into_iter()
                    .map(|(c, len)| Key::Chunk { c, len }),
            )
            .chain(past.is_some().then_some(Key::CatchUp))
            .collect()
    }

    /// Keep what was just built for the next process ([`Self::put_back`]).
    fn keep(&self, point: burn_tt::snapshot::Point) {
        let set = &self.sets[0];
        let mut tensors = set.state().to_vec();
        tensors.extend(self.kept.borrow().tensors().cloned());
        let traces = set.traces().map(|(key, t)| (format!("{key:?}"), t.into()));
        point.save(&tensors, &traces.collect::<Vec<_>>());
    }

    /// The build [`Self::keep`] kept where `point` is, if there is one of `shapes`: all its chunk sizes, or
    /// those the card took of them ([`Self::capture_chunks`]).
    fn put_back(
        model: &'m M,
        point: &burn_tt::snapshot::Point,
        shapes: &Shapes,
        device: &TtDevice,
        sampler: &Sampler,
        numerics: burn_tt::Numerics,
    ) -> Result<Option<Self>, GenerateError> {
        let fewer = |n: usize| Shapes {
            chunks: shapes.chunks[..n].to_vec(),
            ..shapes.clone()
        };
        let of: Vec<(Shapes, Vec<Key>)> = (1..=shapes.chunks.len())
            .rev()
            .map(fewer)
            .map(|s| (s.clone(), Self::keys(model, &s)))
            .collect();
        let named = |keys: &Vec<Key>| keys.iter().map(|key| format!("{key:?}")).collect();
        let sets: Vec<Vec<String>> = of.iter().map(|(_, keys)| named(keys)).collect();
        let Some(mut kept) = point.restore(&sets) else {
            return Ok(None);
        };
        let which = (sets.iter()).position(|s| {
            s.len() == kept.traces.len() && s.iter().all(|n| kept.traces.contains_key(n))
        });
        let (shapes, keys) = &of[which.expect("restored as one of them")];
        let mut tensors = kept.tensors.into_iter();
        let Some((cache, state, own)) =
            cache_over::<B, _>(model.new_cache(shapes.max_len, device), &mut tensors)
        else {
            return Ok(None);
        };
        if tensors.next().is_some() {
            return Ok(None);
        }
        let traces = keys.iter().map(|&key| {
            let trace = kept.traces.remove(&format!("{key:?}"));
            (key, trace.expect("restored by these names"))
        });
        let set = SharedStateTraces::new(state)?.with_traces(traces.collect::<Vec<_>>())?;
        let past = model.catch_up_past(shapes.max_len);
        Ok(Some(Self {
            model,
            shapes: shapes.clone(),
            caches: vec![cache],
            sets: vec![set],
            prefill: 0,
            sampler: *sampler,
            numerics,
            choices: SampledChoices::new(),
            history: Default::default(),
            catch_up: vec![std::cell::RefCell::new(CatchUp::new(past))],
            pending: Default::default(),
            chose: Default::default(),
            kept: std::cell::RefCell::new(own),
            saved: Default::default(),
        }))
    }

    fn build_under(
        model: &'m M,
        shapes: &Shapes,
        device: &TtDevice,
        private: bool,
        sampler: Sampler,
    ) -> Result<(Self, Option<burn_tt::snapshot::Point>), GenerateError> {
        use burn_tt::startup::{span, Stage};
        let _build = span(Stage::Build);
        let numerics = burn_tt::numerics(*device)?;
        let mut shapes = shapes.rounded(|l| model.length_block(l)).checked()?;
        let max_len = shapes.max_len;
        let point = match private {
            true => None,
            false => snapshot_point::<B>(
                model.snapshot_identity(),
                &format!("a card's, {shapes:?}"),
                &[*device],
            )?,
        };
        if let Some(point) = &point {
            let back = Self::put_back(model, point, &shapes, device, &sampler, numerics)?;
            if let Some(back) = back {
                return Ok((back, None));
            }
        }
        let mut caches = vec![model.new_cache(max_len, device)];
        if private {
            caches.push(model.new_cache(max_len, device));
        }
        for cache in &mut caches {
            if let Some(t) = cache
                .state()
                .iter()
                .find(|t| !matches!(t.dtype(), DType::F32 | DType::BF16))
            {
                return Err(GenerateError::Refused(format!(
                    "a cache in {:?}: traced generation keeps an F32 or BF16 cache",
                    t.dtype()
                )));
            }
            // An eager step of each length and chunk of each size first, so what the model keeps
            // between calls (a weight transposed once for its product, a zero row) is in place
            // before the captures, which then read it rather than make it. Each one is needed even
            // where nothing is kept beside a source (Qwen4's four layers,
            // 2026-12-08): with none, the first capture refused a model table's first upload
            // (run `1796692371`); with the first only, each chunk's plan pass made that chunk's
            // state, Chunk(8)'s planned capture was refused for it, and every trace's words moved
            // with the allocations (run `1796692421`). A shape the card refuses is returned by
            // name, so a caller can choose a shorter cache.
            for &len in &shapes.steps {
                burn_tt::may_build()?;
                let _warm = span(Stage::WarmUp);
                noted(format!("warm-up {:?}", Key::Step(len)), || {
                    let rows = host_tensor(model, &[], &[0], 1, device);
                    let (l, state) =
                        model.step_with(ids(&[0], device), index(0, device), rows, len, cache);
                    cache.set_state(state);
                    try_read(l).map_err(|e| {
                        GenerateError::Refused(format!(
                            "the step attending to {len} positions: {e}"
                        ))
                    })
                })?;
            }
            for &len in shapes.steps.iter().filter(|_| model.held_rows() > 0) {
                burn_tt::may_build()?;
                let _warm = span(Stage::WarmUp);
                noted(format!("warm-up {:?}", Key::Round(len)), || {
                    let t = model.held_rows();
                    let rows = host_tensor(model, &[], &vec![0; t], t, device);
                    let (tokens, at) = (ids(&vec![0; t], device), index(1, device));
                    let none = index(0, device);
                    let (l, state) = model.round_with(tokens, at, none, rows, len, cache);
                    cache.set_state(state);
                    cache.set_state(model.settled(index(1, device), cache));
                    try_read(l).map_err(|e| {
                        GenerateError::Refused(format!(
                            "the pass of {t} tokens attending to {len} positions: {e}"
                        ))
                    })
                })?;
            }
            if model.has_fresh_state() {
                burn_tt::may_build()?;
                let _warm = span(Stage::WarmUp);
                cache.set_state(model.fresh_state(cache));
            }
            for (c, len) in shapes.chunk_keys() {
                burn_tt::may_build()?;
                let _warm = span(Stage::WarmUp);
                noted(format!("warm-up {:?}", Key::Chunk { c, len }), || {
                    let rows = host_tensor(model, &[], &[0], c, device);
                    let chunk = match model.has_fresh_state() {
                        true => M::chunk_continued_with,
                        false => M::chunk_with,
                    };
                    let (l, state) = chunk(
                        model,
                        ids(&vec![0; c], device),
                        index(0, device),
                        index(0, device),
                        rows,
                        len,
                        cache,
                    );
                    cache.set_state(state);
                    try_read(l).map_err(|e| {
                        GenerateError::Refused(format!(
                            "the chunk of {c} tokens attending to {len} positions: {e}"
                        ))
                    })
                })?;
            }
            if model.catch_up_past(max_len).is_some() {
                burn_tt::may_build()?;
                let _warm = span(Stage::WarmUp);
                cache.set_state(model.caught_up(cache));
            }
        }
        let mut sets = Vec::with_capacity(caches.len());
        // Plans kept for this model's steps are this model's: another model's steps have the same
        // keys and shapes (`SharedStateTraces::set_plan_scope`).
        let scope = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (
                std::any::type_name::<M>(),
                model as *const M as usize,
                private,
            )
                .hash(&mut h);
            h.finish()
        };
        for cache in &caches {
            let mut set = SharedStateTraces::new(cache.state().into_iter().map(float).collect())?;
            set.set_plan_scope(scope);
            // Whether a prompt has a cache of its own is part of the name: the two builds' first
            // traces find the arena and the units' program caches as differently.
            set.set_plan_name(format!("{}, private {private}", std::any::type_name::<M>()));
            sets.push(set);
        }

        let kept = Kept::new::<B, _>(&caches[caches.len() - 1], device);

        // Each trace's outputs: its logits, then its greedy next token chosen on the card. A
        // sampler draws on the card from the logits where the trace left them
        // ([`Self::decode_token`]): its sort's programs, all held by a capture, would not fit the
        // program cache beside a model's traces.
        let cache = &caches[0];
        for &len in &shapes.steps {
            let token = ids::<B>(&[0], device);
            let position = index::<B>(0, device);
            let rows = host_tensor(model, &[], &[0], 1, device);
            let (tp, pp) = (input(&token), input(&position));
            let rp = rows.as_ref().map(float_input);
            let mut inputs = vec![&tp, &pp];
            inputs.extend(rp.as_ref());
            // The step may be captured twice (a residency plan, then the plan applied: `burn_tt::
            // set_residency`), each run over the same inputs.
            noted(format!("capture {:?}", Key::Step(len)), || {
                sets[0].capture(Key::Step(len), &inputs, || {
                    let (y, state) =
                        model.step_with(token.clone(), position.clone(), rows.clone(), len, cache);
                    let next = greedy(y.clone());
                    (
                        vec![float(y), B::int_native(next.into_primitive())],
                        state.into_iter().map(float).collect(),
                    )
                })
            })?;
        }

        if model.held_rows() > 0 {
            Self::capture_rounds(model, &shapes, &mut sets[0], cache, device)?;
        }

        let prefill = caches.len() - 1;
        let cache = &caches[prefill];
        shapes.chunks = with_chunk_reuse(device, || {
            Self::capture_chunks(model, &shapes, &mut sets[prefill], cache, device)
        })?;
        // The catch-up of each cache, last: its one input, a position (0), names the device.
        let past = model.catch_up_past(max_len);
        if past.is_some() {
            for (set, cache) in sets.iter_mut().zip(&caches) {
                let start = index::<B>(0, device);
                let sp = input(&start);
                noted(format!("capture {:?}", Key::CatchUp), || {
                    set.capture(Key::CatchUp, &[&sp], || {
                        let state = model.caught_up(cache);
                        (Vec::new(), state.into_iter().map(float).collect())
                    })
                })?;
            }
        }
        let catch_up = sets
            .iter()
            .map(|_| std::cell::RefCell::new(CatchUp::new(past)))
            .collect();
        let built = Self {
            model,
            shapes,
            caches,
            sets,
            prefill,
            sampler,
            numerics,
            choices: SampledChoices::new(),
            history: std::sync::Mutex::new(Vec::new()),
            catch_up,
            pending: Default::default(),
            chose: Default::default(),
            kept: std::cell::RefCell::new(kept),
            saved: Default::default(),
        };
        Ok((built, point))
    }

    /// Capture a round ([`Self::round`]) at each length the steps attend to, and [`Key::Settle`].
    fn capture_rounds(
        model: &M,
        shapes: &Shapes,
        set: &mut SharedStateTraces<Key>,
        cache: &M::Cache,
        device: &TtDevice,
    ) -> Result<(), GenerateError> {
        let t = model.held_rows();
        let kept = index::<B>(0, device);
        let kp = input(&kept);
        for &len in &shapes.steps {
            let tokens = ids::<B>(&vec![0; t], device);
            let start = index::<B>(1, device);
            let rows = host_tensor(model, &[], &vec![0; t], t, device);
            let (tp, sp) = (input(&tokens), input(&start));
            let rp = rows.as_ref().map(float_input);
            let mut inputs = vec![&tp, &sp, &kp];
            inputs.extend(rp.as_ref());
            noted(format!("capture {:?}", Key::Round(len)), || {
                set.capture(Key::Round(len), &inputs, || {
                    let (tokens, start) = (tokens.clone(), start.clone());
                    let (y, state) =
                        model.round_with(tokens, start, kept.clone(), rows.clone(), len, cache);
                    let next = greedy(y.clone());
                    (
                        vec![float(y), B::int_native(next.into_primitive())],
                        state.into_iter().map(float).collect(),
                    )
                })
            })?;
        }
        noted(format!("capture {:?}", Key::Settle), || {
            set.capture(Key::Settle, &[&kp], || {
                let state = model.settled(kept.clone(), cache);
                (Vec::new(), state.into_iter().map(float).collect())
            })
        })?;
        Ok(())
    }

    /// Capture a chunk trace for each size and length `shapes` names, over `cache`: the sizes
    /// captured, ascending. A size whose capture the device refuses (a chunk's exchanges past a
    /// sender's descriptors, its programs past the cache) is dropped with every larger one, named
    /// on stderr, its traces released: prompts take the largest that fit ([`schedule`]). The
    /// smallest refused is the build's error.
    fn capture_chunks(
        model: &M,
        shapes: &Shapes,
        set: &mut SharedStateTraces<Key>,
        cache: &M::Cache,
        device: &TtDevice,
    ) -> Result<Vec<usize>, GenerateError> {
        if model.has_fresh_state() {
            // The pass reads the cache alone; its one input, the prompt's start (0), names the
            // device (a trace takes at least one). Its first run, the capture's, starts the next
            // prompt as `prefill` would.
            let start = index::<B>(0, device);
            let sp = input(&start);
            noted(format!("capture {:?}", Key::Fresh), || {
                set.capture(Key::Fresh, &[&sp], || {
                    let state = model.fresh_state(cache);
                    (Vec::new(), state.into_iter().map(float).collect())
                })
            })?;
        }
        let mut kept = shapes.chunks.clone();
        for (c, len) in shapes.chunk_keys() {
            if !kept.contains(&c) {
                break;
            }
            let tokens = ids::<B>(&vec![0; c], device);
            let start = index::<B>(0, device);
            let last = index::<B>(0, device);
            let rows = host_tensor(model, &[], &[0], c, device);
            let (tp, sp, lp) = (input(&tokens), input(&start), input(&last));
            let rp = rows.as_ref().map(float_input);
            let mut inputs = vec![&tp, &sp, &lp];
            inputs.extend(rp.as_ref());
            let probe = PROBE_REFUSE_CHUNKS_FROM.load(std::sync::atomic::Ordering::Relaxed);
            if c < probe {
                clear_unprotected_programs(device)?;
            }
            let got = noted(format!("capture {:?}", Key::Chunk { c, len }), || {
                if c >= probe {
                    return Err(burn_tt::TtError::Device(format!(
                        "chunks of {c} rows (probe_refuse_chunks_from)"
                    )));
                }
                set.capture(Key::Chunk { c, len }, &inputs, || {
                    let chunk = match model.has_fresh_state() {
                        true => M::chunk_continued_with,
                        false => M::chunk_with,
                    };
                    let (y, state) = chunk(
                        model,
                        tokens.clone(),
                        start.clone(),
                        last.clone(),
                        rows.clone(),
                        len,
                        cache,
                    );
                    let next = greedy(y.clone());
                    (
                        vec![float(y), B::int_native(next.into_primitive())],
                        state.into_iter().map(float).collect(),
                    )
                })
            });
            if let Err(e) = got {
                let smaller: Vec<usize> = kept.iter().copied().filter(|&k| k < c).collect();
                // The cache must stay a multiple of the largest chunk (`Shapes::checked`).
                match smaller.last() {
                    Some(&largest) if shapes.max_len % largest == 0 => {
                        eprintln!(
                            "tt-models: chunks of {c} rows refused ({e}); prompts take chunks of \
                             up to {largest}"
                        );
                        for key in set.keys() {
                            if matches!(key, Key::Chunk { c: k, .. } if k >= c) {
                                set.remove(key);
                            }
                        }
                        kept = smaller;
                    }
                    _ => return Err(e.into()),
                }
            }
        }
        Ok(kept)
    }
}
