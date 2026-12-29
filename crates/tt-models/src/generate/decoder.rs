//! What a decoder implements to be generated from: [`EagerDecoder`], or [`FixedShapeDecoder`] and
//! its cache ([the module above](super) says how the two steps are used).

use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor, TensorData};

#[cfg(doc)]
use super::kept::Kept;
use super::sampler::argmax;
#[cfg(doc)]
use super::shapes::Shapes;
#[cfg(doc)]
use super::traced::TracedGenerator;
use super::{GenerateError, Generation};

/// A decoder's cache: state tensors that a step reads and returns anew.
pub trait FixedShapeCache<B: Backend> {
    /// Positions the cache holds.
    fn max_len(&self) -> usize;
    /// The tensors a step reads and whose new values it returns, in a fixed order.
    fn state(&self) -> Vec<Tensor<B, 4>>;
    /// Take a step's new state (an eager step's write-back).
    fn set_state(&mut self, state: Vec<Tensor<B, 4>>);
    /// Which of [`Self::state`]'s tensors every pass replaces, so that they say what the tokens so
    /// far left and nothing of any earlier position: a recurrence's state, a convolution's last
    /// inputs. The others hold a row a position (keys and values), and a pass writes only its own. To
    /// go on from an earlier position a sequence needs these as they were there ([`Kept`]).
    fn running(&self) -> Vec<usize>;
    /// Which of [`Self::state`]'s tensors are only of the last pass, for the next one, and no part of
    /// a sequence that is gone on from later.
    fn passing(&self) -> Vec<usize> {
        Vec::new()
    }
}

/// A language model run eagerly, a prompt then a token a step, with a cache it grows: what a gate
/// compares between two backends whatever the architecture (`tt-tests`'s `ladder_support`).
pub trait EagerDecoder<B: Backend> {
    /// Greedy decoding: `steps` tokens after `prompt`, each chosen from the previous step's logits.
    fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: crate::llama::Precision,
        device: &B::Device,
    ) -> Generation;

    /// The predictions after `prompt` and after each prefix of `continuation`, feeding the
    /// continuation's own tokens, so two backends are compared on the same inputs at every step.
    fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        precision: crate::llama::Precision,
        device: &B::Device,
    ) -> Generation;
}

/// The steps of [`EagerDecoder`] over one forward function: the prompt, then each next token,
/// chosen greedily (`continuation: None`) or fed.
pub(crate) fn eager<B: Backend>(
    prompt: &[i32],
    steps: usize,
    continuation: Option<&[i32]>,
    device: &B::Device,
    mut forward: impl FnMut(Tensor<B, 2, Int>) -> Tensor<B, 2>,
) -> Generation {
    eager_tokens(prompt, steps, continuation, |tokens| {
        forward(Tensor::<B, 2, Int>::from_data(
            TensorData::new(tokens.to_vec(), [1, tokens.len()]),
            device,
        ))
    })
}

/// [`eager`] for a forward function that takes the tokens as the host holds them (a model that
/// also needs them there, such as Qwen4's n-gram hash).
pub(crate) fn eager_tokens<B: Backend>(
    prompt: &[i32],
    steps: usize,
    continuation: Option<&[i32]>,
    mut forward: impl FnMut(&[i32]) -> Tensor<B, 2>,
) -> Generation {
    let mut out = Generation::new(steps);
    out.step(|| forward(prompt));
    match continuation {
        None => {
            assert!(steps >= 1);
            for step in 0..steps {
                let next = argmax(out.logits.last().expect("one prediction per step")) as i32;
                out.tokens.push(next);
                if step + 1 < steps {
                    out.step(|| forward(&[next]));
                }
            }
        }
        Some(fed) => {
            out.tokens = fed.to_vec();
            for &token in fed {
                out.step(|| forward(&[token]));
            }
        }
    }
    out
}

/// A decoder whose steps have shapes that depend only on how many tokens they take: see the
/// module documentation.
pub trait FixedShapeDecoder<B: Backend>: Sync {
    type Cache: FixedShapeCache<B>;

    /// The numeric contract the model was made for (ADR 0006), if it was made for one: a
    /// [`TracedGenerator`] captures its steps under it (`burn_tt::with_numerics`), and each trace
    /// records it. `None`: whatever the device's attachment is under.
    fn numerics(&self) -> Option<burn_tt::Numerics> {
        None
    }

    /// What the model's trace snapshots are of (`burn_tt::snapshot`): its name and setup, and the files it
    /// was loaded from. Everything about it that its traces follow from, but its code and its weights' places
    /// on the card, must be in one of the two. `None`: it keeps none, and is built each time.
    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity>;

    /// An empty cache of `max_len` positions, in the model's dtype.
    fn new_cache(&self, max_len: usize, device: &B::Device) -> Self::Cache;

    /// The positions a length `len` the decoder attends to is best a multiple of (1: any): a
    /// [`TracedGenerator`] rounds its cache and the lengths its steps and chunks attend to up to it
    /// ([`Shapes::rounded`]). The positions it adds are past every request's, masked as every
    /// position not yet written is. Inkling's flash-style attention cuts its keys in blocks of
    /// `attention_sinks::FLASH_BLOCK` only where the length is a multiple of it: 8,320 positions
    /// cut in 65 blocks of 128, 920 blocks a 128-row chunk where 8,448 cut in 504 (profile
    /// `1797668322`, card 0).
    fn length_block(&self, len: usize) -> usize {
        let _ = len;
        1
    }

    /// An empty cache of `max_len` positions for each of `batch` sequences, whose [`Self::step`]
    /// takes a token of each (`[batch, 1]`) at one shared position and gives each one's logits
    /// (`[batch, vocab]`), each row its own step's alone bit for bit (`crate::batched`,
    /// `crates/tt-models/README.md`). A decoder that steps one sequence at a time refuses a
    /// batch by name.
    fn new_batched_cache(
        &self,
        max_len: usize,
        batch: usize,
        device: &B::Device,
    ) -> Result<Self::Cache, GenerateError> {
        if batch == 1 {
            return Ok(self.new_cache(max_len, device));
        }
        Err(GenerateError::Refused(format!(
            "{} decodes one sequence at a time, not a batch of {batch}",
            std::any::type_name::<Self>()
        )))
    }

    /// `tokens` (`[1, c]` ids) from position `start` (`[1]`) on, attending only to the cache's
    /// first `len` positions (`start + c <= len`): the logits `[1, vocab]` of chunk row `last`
    /// (`[1]`), and the cache's new state with the chunk's positions written. Rows of a padded
    /// chunk past the prompt may write positions past it (a later step overwrites them before
    /// anything reads them), but none at or past `max_len`: [`Shapes`] keeps a schedule's chunks
    /// inside the cache. As for [`Self::step`], the cost should follow `len`
    /// (`FixedCache::chunk_write_within`), and for rows below `len` the logits must not depend
    /// on it. Over a batched cache ([`Self::new_batched_cache`]), a chunk of each sequence's
    /// prompt (`[batch, c]`), every one from `start` with its last token at row `last`, and each
    /// sequence's logits (`[batch, vocab]`), each row its own chunk's alone bit for bit
    /// (`crate::batched`).
    fn chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>);

    /// One token (`[1, 1]`) at `position` (`[1]`, below `len`), attending only to the cache's
    /// first `len` positions: its logits `[1, vocab]` and the new state. Over a batched cache
    /// ([`Self::new_batched_cache`]), a token of each sequence (`[batch, 1]`), each sequence's
    /// logits (`[batch, vocab]`). A step's cost should
    /// follow `len`, not the cache's length (`FixedCache::step_write_within`); for a position
    /// below `len`, the logits must not depend on `len`.
    fn step(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>);

    /// The width of the rows the host computes for each token besides its id, if the decoder
    /// takes any (ADR 0007: Qwen4's n-gram rows). Its steps and chunks then take them
    /// ([`Self::step_with`], [`Self::chunk_with`]), and a traced one has them as one more input,
    /// `[1, c, width]` F32, which each replay uploads.
    fn host_rows(&self) -> usize {
        0
    }

    /// Start fetching the host's rows of a prompt (`tokens`, from its sequence's start) in the
    /// background and return at once, for a decoder whose rows are read from storage (ADR 0007):
    /// each chunk's own [`Self::host_input`] then finds them in memory. Nothing by default.
    fn prefetch_host_rows(&self, tokens: &[i32]) {
        let _ = tokens;
    }

    /// The host's rows of `tokens`, which follow `history` in their sequence: `tokens.len()` rows
    /// of [`Self::host_rows`] values, row-major.
    fn host_input(&self, history: &[i32], tokens: &[i32]) -> Vec<f32> {
        let _ = (history, tokens);
        unreachable!("{} takes no host rows", std::any::type_name::<Self>())
    }

    /// [`Self::chunk`] with the host's rows of its tokens (`[1, c, width]`, padding rows
    /// anything), for a decoder that takes them ([`Self::host_rows`]).
    fn chunk_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        assert!(
            rows.is_none(),
            "{} takes no host rows",
            std::any::type_name::<Self>()
        );
        self.chunk(tokens, start, last, len, cache)
    }

    /// Whether a prompt's start is a separate pass ([`Self::fresh_state`]) rather than part of its
    /// first chunk: a decoder with recurrent state its chunks would otherwise reset at position 0
    /// in every chunk (a traced chunk cannot tell the first from the rest). A traced generator
    /// then captures that pass once and runs it before a prompt's first chunk, and its chunks
    /// are [`Self::chunk_continued_with`], which never reset.
    fn has_fresh_state(&self) -> bool {
        false
    }

    /// The state a prompt starts from ([`Self::has_fresh_state`]), one tensor for each of the
    /// cache's state tensors, in its order and of its shape and dtype: what a chunk from position
    /// 0 resets, reset; the rest as the cache holds it.
    fn fresh_state(&self, cache: &Self::Cache) -> Vec<Tensor<B, 4>> {
        let _ = cache;
        unreachable!(
            "{} starts a prompt in its first chunk",
            std::any::type_name::<Self>()
        )
    }

    /// The attended length past which a pass reads state that passes attending to no more leave
    /// unwritten (Qwen4's grouped indexer keys, 6.12: only a pass that selects writes them), or
    /// `None`. A generator runs [`Self::caught_up`] once before the first such pass after a
    /// shorter one.
    fn catch_up_past(&self, max_len: usize) -> Option<usize> {
        let _ = max_len;
        None
    }

    /// The cache's state with what the shorter passes left unwritten written
    /// ([`Self::catch_up_past`]), one tensor for each of the cache's state tensors, in its order
    /// and of its shape and dtype. Run where nothing is left unwritten, it changes nothing.
    fn caught_up(&self, cache: &Self::Cache) -> Vec<Tensor<B, 4>> {
        let _ = cache;
        unreachable!(
            "{} leaves nothing for a longer pass to catch up",
            std::any::type_name::<Self>()
        )
    }

    /// [`Self::chunk_with`] that continues the cache's state whatever `start` is: after
    /// [`Self::fresh_state`] at a prompt's start, the same as [`Self::chunk_with`] bit for bit.
    fn chunk_continued_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.chunk_with(tokens, start, last, rows, len, cache)
    }

    /// The tokens a pass takes that may yet be refused ([`Self::round_with`]): the last token
    /// chosen and the guesses after it. 0: the decoder has no such pass, or its caches no room for one.
    fn held_rows(&self) -> usize {
        0
    }

    /// The first `kept` (`[1]`) tokens of the last round settled ([`Self::settled`]), then
    /// [`Self::held_rows`]' tokens (`[1, t]`) from `start` (`[1]`, not 0) that may yet be refused,
    /// attending to the first `len` positions: the logits after each, `[t, vocab]`, and the new
    /// state. What later tokens overwrite (keys and values) is written; what they cannot (a
    /// recurrence's state) stays as the settling left it, the tokens' updates of it held beside it.
    fn round_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        kept: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let _ = (tokens, start, kept, rows, len, cache);
        unreachable!("{} has no pass of guesses", std::any::type_name::<Self>())
    }

    /// The cache's state past the first `kept` (`[1]`, 0 to all) tokens of its last
    /// [`Self::round_with`], as [`Self::caught_up`]'s tensors: their held updates applied, the
    /// others' dropped.
    fn settled(&self, kept: Tensor<B, 1, Int>, cache: &Self::Cache) -> Vec<Tensor<B, 4>> {
        let _ = (kept, cache);
        unreachable!("{} has no pass of guesses", std::any::type_name::<Self>())
    }

    /// [`Self::step`] with the host's row of its token (`[1, 1, width]`).
    fn step_with(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        assert!(
            rows.is_none(),
            "{} takes no host rows",
            std::any::type_name::<Self>()
        );
        self.step(token, position, len, cache)
    }
}
