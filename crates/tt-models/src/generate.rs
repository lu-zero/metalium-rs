//! Generating text with any decoder whose steps have fixed shapes, eagerly or as traces.
//!
//! A decoder that implements [`FixedShapeDecoder`] gives two steps over a cache it owns, both
//! functional (the cache's state in, the new state out):
//! - a **chunk**: `c` prompt tokens from a start position, the logits of one of its rows;
//! - a **step**: one token at a position.
//!
//! The positions are tensors, so the shapes depend only on `c` and on the cache's length. The trait
//! assumes nothing about the architecture (rotary or learned positions, grouped-query or multi-head
//! attention, which norm) beyond a state of rank-4 tensors.
//!
//! [`TracedGenerator`] captures, once, as traces over one shared cache on the card
//! (`burn_tt::SharedStateTraces`), what [`Shapes`] names: a chunk of each size for each attended
//! length, and a step for each attended length. It then serves any prompt:
//! 1. a prompt is fed as chunks: the smallest size that covers it, or chunks of the largest
//!    then the smallest size that covers the rest, the last chunk padded; each chunk attends to
//!    the fewest positions that include its rows;
//! 2. each later token is a replay of the step attending to the fewest positions that include
//!    it, so a step costs the context so far, not the cache's length.
//!
//! Token ids go in and logits come out: the embedding lookup runs inside the trace, the cache
//! never leaves the card, and the host builds no op after the captures. [`generate_fixed`] runs
//! the same schedule eagerly, the reference a traced generation equals bit for bit.

use std::time::{Duration, Instant};

use burn::tensor::backend::Backend;
use burn::tensor::Tensor;
use burn_tt::TtError;

mod decoder;
mod fixed;
mod host_rows;
mod kept;
mod sampled_choices;
mod sampler;
mod shapes;
#[cfg(test)]
mod tests;
mod trace_io;
mod traced;

pub(crate) use decoder::{eager, eager_tokens};
pub use decoder::{EagerDecoder, FixedShapeCache, FixedShapeDecoder};
pub use fixed::generate_fixed;
#[cfg(test)]
pub(crate) use fixed::generate_fixed_cached;
pub(crate) use host_rows::host_rows;
pub use host_rows::rows_waited;
pub(crate) use kept::{cache_over, keeps, sequence, CatchUp, Kept};
pub(crate) use sampled_choices::SampledChoices;
pub(crate) use sampler::{argmax, choose_allowed, choose_among, Choices};
pub use sampler::{
    check_sampler, choose, choose_on_host, choose_with, cut_offs, greedy, gumbel_tensor,
    gumbel_values, sample_layout, Draws, Sampler, SamplerInputs, CUT_HALVINGS, CUT_RESOLUTION,
    DENSE, REACH,
};
pub(crate) use shapes::{check_request, padded, schedule_from};
pub use shapes::{
    probe_refuse_chunks_from, schedule, score_cap, Chunk, Shapes, LARGEST_DEFAULT_CHUNK, LONG_CACHE,
};
pub use trace_io::TracedBackend;
pub(crate) use trace_io::{
    chunk_inputs, clear_unprotected_programs, float, float_input, ids, index, input, logits,
    snapshot_point, token, with_chunk_reuse,
};
pub(crate) use traced::Key;
pub use traced::TracedGenerator;

/// The logits a run of next-token predictions produced.
#[derive(Debug)]
pub struct Generation {
    /// Wall time of each forward pass, the prompt's first, including reading its logits back.
    pub times: Vec<Duration>,
    /// The tokens chosen (greedy), or fed (teacher-forced), after the prompt.
    pub tokens: Vec<i32>,
    /// `logits[i]` is the prediction for the position after `prompt + tokens[..i]`, `[vocab]`.
    pub logits: Vec<Vec<f32>>,
}

impl Generation {
    pub(crate) fn new(steps: usize) -> Self {
        Self {
            times: Vec::new(),
            tokens: Vec::with_capacity(steps),
            logits: Vec::with_capacity(steps),
        }
    }

    /// Run one forward pass, read its logits back and record the wall time of both.
    pub(crate) fn step<B: Backend>(&mut self, forward: impl FnOnce() -> Tensor<B, 2>) {
        let _ = self.step_with(|| Ok::<_, std::convert::Infallible>(read(forward())));
    }

    /// [`Self::step`] for a pass that reads its own logits.
    pub(crate) fn step_with<E>(
        &mut self,
        forward: impl FnOnce() -> Result<Vec<f32>, E>,
    ) -> Result<(), E> {
        let t0 = Instant::now();
        self.logits.push(forward()?);
        self.times.push(t0.elapsed());
        if std::env::var_os("TT_MODELS_TRACE").is_some() {
            eprintln!("forward {}: {:.2?}", self.times.len() - 1, t0.elapsed());
        }
        Ok(())
    }

    /// Greedy decoding: `steps` tokens, each chosen from the last logits, `forward(token)` run
    /// for each but the last (the last chosen token is not fed back).
    pub(crate) fn decode<E>(
        &mut self,
        steps: usize,
        mut forward: impl FnMut(i32, usize) -> Result<Vec<f32>, E>,
    ) -> Result<(), E> {
        for step in 0..steps {
            let next = argmax(self.logits.last().expect("one prediction per step")) as i32;
            self.tokens.push(next);
            if step + 1 < steps {
                self.step_with(|| forward(next, step))?;
            }
        }
        Ok(())
    }
}

/// The tokens a run of next-token choices on the card produced ([`TracedGenerator::generate_tokens`]).
#[derive(Debug)]
pub struct Tokens {
    /// Wall time of each forward pass, the prompt's first, including reading its token back.
    pub times: Vec<Duration>,
    /// Of each of [`Self::times`], the profile mode's reading its stamps back
    /// (`burn_tt::profile::readback_took`): zero unprofiled. A profiled pass's time is not its
    /// time without the profile.
    pub readback: Vec<Duration>,
    pub tokens: Vec<i32>,
}

pub(crate) fn read<B: Backend>(logits: Tensor<B, 2>) -> Vec<f32> {
    try_read(logits).unwrap_or_else(|e| panic!("{e}"))
}

/// [`read`], a device's failure (a gather that never came, say) returned by name.
pub(crate) fn try_read<B: Backend>(logits: Tensor<B, 2>) -> Result<Vec<f32>, GenerateError> {
    // BF16 logits widen exactly; F32 ones are unchanged.
    let data = logits
        .try_into_data()
        .map_err(|e| GenerateError::Refused(format!("reading the logits back: {e:?}")))?;
    data.convert::<f32>()
        .to_vec::<f32>()
        .map_err(|e| GenerateError::Refused(format!("the logits came back as {e:?}")))
}

/// Why a generation was refused or failed.
#[derive(Debug)]
pub enum GenerateError {
    /// The request does not fit the cache.
    Capacity { needed: usize, max_len: usize },
    /// A request this driver does not take, named.
    Refused(String),
    /// The device failed (an op's error is sticky, so reattach before retrying; a refused
    /// capture's is not: it goes with the capture).
    Device(TtError),
}

impl std::fmt::Display for GenerateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GenerateError::Capacity { needed, max_len } => write!(
                f,
                "the generation needs {needed} cache positions, the cache holds {max_len}"
            ),
            GenerateError::Refused(why) => write!(f, "refused: {why}"),
            GenerateError::Device(e) => write!(f, "device: {e}"),
        }
    }
}

impl std::error::Error for GenerateError {}

impl From<TtError> for GenerateError {
    fn from(e: TtError) -> Self {
        GenerateError::Device(e)
    }
}

/// `f` timed as a build event named `label` (`burn_tt::startup::note`), with the tensors it made
/// and kept beside their sources (`burn_tt::kept_made`): what a warm-up is for, and what a capture
/// should no longer make.
pub(crate) fn noted<R>(label: String, f: impl FnOnce() -> R) -> R {
    let (transposes, derived) = burn_tt::kept_made();
    let at = std::time::Instant::now();
    let r = f();
    let (t, d) = burn_tt::kept_made();
    burn_tt::startup::note(
        label,
        at.elapsed(),
        format!(
            "kept {} transposes, {} derived",
            t - transposes,
            d - derived
        ),
    );
    r
}
