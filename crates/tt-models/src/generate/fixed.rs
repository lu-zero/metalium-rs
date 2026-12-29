//! The fixed-shape schedule run eagerly ([`generate_fixed`]): the reference of a traced generation.

use burn::tensor::backend::Backend;

use super::decoder::{FixedShapeCache, FixedShapeDecoder};
use super::host_rows::host_tensor;
use super::kept::CatchUp;
use super::shapes::{check_request, padded, schedule, Shapes};
use super::trace_io::{ids, index};
#[cfg(doc)]
use super::traced::TracedGenerator;
use super::{try_read, GenerateError, Generation};

/// Greedy decoding with `model`'s fixed-shape steps, eagerly: the prompt fed as
/// [`schedule`] says, then a step a token, in `shapes`. What a [`TracedGenerator`] with the same
/// shapes computes, op for op, and so under the contract its traces are captured under: the model's
/// ([`FixedShapeDecoder::numerics`]), else what is in force.
pub fn generate_fixed<B: Backend, M: FixedShapeDecoder<B>>(
    model: &M,
    prompt: &[i32],
    steps: usize,
    shapes: &Shapes,
    device: &B::Device,
) -> Result<Generation, GenerateError> {
    generate_fixed_cached(model, prompt, steps, shapes, device).map(|(out, _)| out)
}

/// [`generate_fixed`], and the cache it leaves.
pub(crate) fn generate_fixed_cached<B: Backend, M: FixedShapeDecoder<B>>(
    model: &M,
    prompt: &[i32],
    steps: usize,
    shapes: &Shapes,
    device: &B::Device,
) -> Result<(Generation, M::Cache), GenerateError> {
    let run = || run_fixed(model, prompt, steps, shapes, device);
    match model.numerics() {
        Some(numerics) => burn_tt::with_numerics(numerics, run),
        None => run(),
    }
}

fn run_fixed<B: Backend, M: FixedShapeDecoder<B>>(
    model: &M,
    prompt: &[i32],
    steps: usize,
    shapes: &Shapes,
    device: &B::Device,
) -> Result<(Generation, M::Cache), GenerateError> {
    // Rounded as a traced generation's ([`TracedGenerator::new`]), so it computes the same shapes.
    let shapes = shapes.rounded(|l| model.length_block(l)).checked()?;
    check_request(prompt, steps, shapes.max_len)?;
    let mut cache = model.new_cache(shapes.max_len, device);
    let mut out = Generation::new(steps);
    let mut history = prompt.to_vec();
    // As the traced generator catches up before a longer pass ([`CatchUp`]).
    let catch_up = std::cell::RefCell::new(CatchUp::new(model.catch_up_past(shapes.max_len)));
    let before = |cache: &mut M::Cache, len: usize| {
        if catch_up.borrow_mut().before(len) {
            let state = model.caught_up(cache);
            cache.set_state(state);
        }
    };
    out.step_with(|| {
        let mut logits = None;
        // As the traced generator starts a prompt ([`TracedGenerator::prefill`]).
        let chunk_fn = match model.has_fresh_state() {
            true => {
                let fresh = model.fresh_state(&cache);
                cache.set_state(fresh);
                M::chunk_continued_with
            }
            false => M::chunk_with,
        };
        for chunk in schedule(prompt.len(), &shapes.chunks) {
            let fed = &prompt[chunk.start..chunk.start + chunk.n];
            let rows = host_tensor(model, &prompt[..chunk.start], fed, chunk.c, device);
            let len = shapes.chunk_len(chunk);
            before(&mut cache, len);
            let (l, state) = chunk_fn(
                model,
                ids(&padded(prompt, chunk), device),
                index(chunk.start, device),
                index(chunk.n - 1, device),
                rows,
                len,
                &cache,
            );
            cache.set_state(state);
            logits = Some(l);
        }
        try_read(logits.expect("a chunk"))
    })?;
    out.decode(steps, |token, step| {
        let position = prompt.len() + step;
        let rows = host_tensor(model, &history, &[token], 1, device);
        history.push(token);
        let len = shapes.step_len(position);
        before(&mut cache, len);
        let (l, state) = model.step_with(
            ids(&[token], device),
            index(position, device),
            rows,
            len,
            &cache,
        );
        cache.set_state(state);
        try_read(l)
    })?;
    Ok((out, cache))
}
