//! [`TracedGenerator`]: a decoder's chunks and steps as traces over one cache, replayed for any
//! prompt ([the module above](super) says how a prompt is fed).

use burn_tt::{InputPayload, SharedStateTraces, Tt, TtDevice, TtTensor};

use super::decoder::FixedShapeDecoder;
use super::host_rows::{chunk_payloads, host_rows, with_rows_ahead};
use super::kept::{keeps, sequence, CatchUp, Kept};
use super::sampled_choices::SampledChoices;
use super::sampler::{check_sampler, Draws, Sampler};
#[cfg(doc)]
use super::shapes::schedule;
use super::shapes::{schedule_from, Chunk, Shapes};
use super::trace_io::{logits, TracedBackend};
use super::GenerateError;
use crate::saved::{self, PageShapes, Saved};

mod build;
mod decode;

/// Which trace of a [`TracedGenerator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Key {
    /// The one-token step attending to this many positions.
    Step(usize),
    /// A chunk of `c` tokens attending to `len` positions.
    Chunk { c: usize, len: usize },
    /// A step of `rows` tokens a sequence, drafted ones it checks, attending to `len` positions.
    Check { rows: usize, len: usize },
    /// A block of `rows` tokens a sequence, drafted and checked, attending to `len` positions.
    DraftRound { rows: usize, len: usize },
    /// A prompt's start ([`FixedShapeDecoder::fresh_state`]), before its first chunk.
    Fresh,
    /// The state caught up for a longer pass ([`FixedShapeDecoder::caught_up`]).
    CatchUp,
    /// The kept tokens of the last round settled, then a pass of tokens that may yet be refused,
    /// attending to this many positions ([`FixedShapeDecoder::round_with`]).
    Round(usize),
    /// The guesses for the round after it, attending to this many positions.
    Guess(usize),
    /// The kept tokens of the last round settled ([`FixedShapeDecoder::settled`]).
    Settle,
}

/// A decoder's step and its prefill chunks, captured once as traces over one cache on the card,
/// then replayed for any prompt and any number of tokens: see the module documentation.
///
/// Building one captures a trace per chunk size and one per step length; they share the program
/// cache (`burn_tt::SharedStateTraces`), so the sizes a model can keep together are bounded by it
/// (`footprint`). A capture runs its step once and writes the cache, which a generation never
/// relies on: every position it reads was written by its own prompt or steps first.
///
/// `B` is the backend the model runs on while it is captured: `burn_tt::Tt` (the default, whose
/// fusion stream each capture runs to its end before the capture closes, and whose fusers make the
/// step `TtBackend`'s bit for bit or faster), or `TtBackend`.
pub struct TracedGenerator<'m, M: FixedShapeDecoder<B>, B: TracedBackend = Tt> {
    model: &'m M,
    shapes: Shapes,
    /// The caches the traces read and write: one, or two for
    /// [`TracedGenerator::with_private_prefill`].
    caches: Vec<M::Cache>,
    sets: Vec<SharedStateTraces<Key>>,
    /// Which of `sets` holds the chunks.
    prefill: usize,
    /// How each trace's second output, its next token, is chosen.
    sampler: Sampler,
    /// The numeric contract every trace was captured under ([`Self::numerics`]).
    numerics: burn_tt::Numerics,
    /// The sampled choices captured after the traces.
    choices: SampledChoices,
    /// The sequence's tokens fed so far, for a decoder that takes host rows
    /// ([`FixedShapeDecoder::host_rows`]): what each one's rows are computed after.
    history: std::sync::Mutex<Vec<i32>>,
    /// Whether each of `sets`' caches is caught up for a longer pass
    /// ([`FixedShapeDecoder::catch_up_past`]), whose trace is [`Key::CatchUp`].
    catch_up: Vec<std::cell::RefCell<CatchUp>>,
    /// Where the last round's tokens begin ([`Self::round`]), until they are settled.
    pending: std::cell::Cell<Option<usize>>,
    /// The trace that chose last, and the position of the token it was fed last.
    chose: std::cell::Cell<Option<(Key, usize)>>,
    /// Where the chunks' cache can be gone on from ([`Self::resumes`]).
    kept: std::cell::RefCell<Kept>,
    /// Earlier sequences ([`Self::keep_sequences`]).
    saved: std::cell::RefCell<Saved>,
}

impl<'m, B: TracedBackend, M: FixedShapeDecoder<B>> TracedGenerator<'m, M, B> {
    /// Capture `model`'s step at each length and a chunk of each size `shapes` names, over one
    /// cache on `device`. The cache's state is F32 or BF16 (the performance contract's cache, in
    /// two-byte slots); a block-float one would be unpacked by each replay's write-back.
    pub fn new(model: &'m M, shapes: &Shapes, device: &TtDevice) -> Result<Self, GenerateError> {
        Self::build(model, shapes, device, false, Sampler::Greedy)
    }

    /// [`Self::new`] choosing each next token on the card by `sampler`
    /// ([`Self::generate_tokens`]); [`Self::new`] chooses greedily.
    pub fn with_sampler(
        model: &'m M,
        shapes: &Shapes,
        device: &TtDevice,
        sampler: Sampler,
    ) -> Result<Self, GenerateError> {
        Self::build(model, shapes, device, false, sampler)
    }

    /// [`Self::new`] with the chunks capturing over a second cache that the step never reads: a
    /// generation that is wrong by construction, the negative control of the shared cache.
    #[doc(hidden)]
    pub fn with_private_prefill(
        model: &'m M,
        shapes: &Shapes,
        device: &TtDevice,
    ) -> Result<Self, GenerateError> {
        Self::build(model, shapes, device, true, Sampler::Greedy)
    }

    /// Sampled picks replay their captured choices (`true`, the default), or run them eagerly:
    /// for gates that compare the two on one generator. Dev-facing.
    #[doc(hidden)]
    pub fn set_sampler_capture(&self, on: bool) {
        self.choices.set_capture(on);
    }

    /// The sampled choices captured after the traces so far, and those whose capture was refused
    /// (their picks eager): a gate's evidence that a sampled generation replayed its choices.
    pub fn sampler_traces(&self) -> (usize, usize) {
        self.choices.counts()
    }

    /// The numeric contract the traces were captured under (ADR 0006): the model's
    /// ([`FixedShapeDecoder::numerics`]), else the device attachment's.
    pub fn numerics(&self) -> burn_tt::Numerics {
        self.numerics
    }

    pub fn max_len(&self) -> usize {
        self.shapes.max_len
    }

    /// The chunk sizes and step lengths captured, ascending.
    pub fn shapes(&self) -> &Shapes {
        &self.shapes
    }

    pub fn model(&self) -> &M {
        self.model
    }

    /// The cache the traces share (the step's, for [`Self::with_private_prefill`]).
    pub fn cache(&self) -> &M::Cache {
        &self.caches[0]
    }

    /// The state the chunks write, on the card: after [`Self::prefill`], the prompt's cache
    /// (what `crate::batched::TracedBatch` copies into a sequence's slot).
    pub fn prefill_state(&self) -> &[TtTensor] {
        self.sets[self.prefill].state()
    }

    /// What the traces cost each unit: the program-cache bytes they hold together (the bound on
    /// which chunk sizes fit beside each other), and their streams' GDDR bytes.
    pub fn footprint(&self) -> Result<Vec<burn_tt::SetFootprint<String>>, GenerateError> {
        self.sets
            .iter()
            .map(|s| {
                let f = s.footprint()?;
                Ok(burn_tt::SetFootprint {
                    traces: f
                        .traces
                        .into_iter()
                        .map(|(k, u)| (format!("{k:?}"), u))
                        .collect(),
                })
            })
            .collect()
    }

    /// Each trace's name, as `footprint` and `trace_ops` name them, and its number in its
    /// session's startup records (`burn_tt::TracedInference::record_id`; `None` on a device of
    /// several sessions): what joins a trace to its `startup::TraceRecord`.
    pub fn trace_ids(&self) -> Vec<(String, Option<u64>)> {
        let mut out = Vec::new();
        for set in &self.sets {
            for key in set.keys() {
                if let Some(t) = set.get(key) {
                    out.push((format!("{key:?}"), t.record_id().ok()));
                }
            }
        }
        out
    }

    /// Each trace's ops as captured (`burn_tt::TracedInference::ops`), named as `footprint` names
    /// the traces (`Step(64)`, `Chunk { c: 32, len: 64 }`): with their GDDR bytes when the capture counted them
    /// (the profile mode, or `burn_tt::set_count_trace_bytes`).
    pub fn trace_ops(&self) -> Result<Vec<(String, Vec<burn_tt::OpRecord>)>, GenerateError> {
        let mut out = Vec::new();
        for set in &self.sets {
            for key in set.keys() {
                if let Some(t) = set.get(key) {
                    out.push((format!("{key:?}"), t.ops()?));
                }
            }
        }
        Ok(out)
    }

    /// Feed `prompt` from position 0 (as [`schedule`] says) and return the logits after its last
    /// token. Whatever the cache held is overwritten as it is reached.
    pub fn prefill(&self, prompt: &[i32]) -> Result<Vec<f32>, GenerateError> {
        let mut out = None;
        self.feed(prompt, 0, |trace, inputs, last| {
            out = match last {
                true => Some(trace.run_outputs(inputs, &[0])?.outputs),
                false => {
                    trace.run_outputs(inputs, &[])?;
                    None
                }
            };
            Ok(())
        })?;
        logits(out.expect("a chunk"))
    }

    /// The furthest position [`Self::prefill_on`] can go on from, for a prompt whose first `common`
    /// tokens are the last prompt's: a multiple of the largest chunk, at most `common`.
    pub fn resumes(&self, common: usize) -> usize {
        // Steps over a cache of their own leave the chunks' as it was.
        self.kept
            .borrow()
            .resumes(common, self.shapes.largest_chunk())
    }

    /// Keep the prompts read from here on beside the last one, as many as fit in `bytes` of GDDR, the
    /// least recently used given up first, so that sequences taking turns each go on from their own
    /// ([`Self::recalls`]). The positions there is room for: 0, and nothing is kept, where that is less
    /// than one whole cache, or a chunk is not whole tile rows of every state tensor. What was kept on the
    /// card is dropped.
    pub fn keep_sequences(&self, bytes: u64) -> Result<usize, GenerateError> {
        let chunk = self.shapes.largest_chunk();
        let device = self.sets[self.prefill].device();
        let shapes = [PageShapes::of::<B, _>(&self.caches[self.prefill], chunk)];
        self.saved.borrow_mut().leave_card();
        let Some(room) = saved::room(&shapes, bytes, self.shapes.max_len / chunk) else {
            return Ok(0);
        };
        let caches = shapes.into_iter().flatten();
        let caches = caches
            .map(|s| s.make::<B>(room, &device))
            .collect::<Result<_, _>>()?;
        self.saved.borrow_mut().keep_on_card(chunk, caches);
        Ok(room[0] * chunk)
    }

    /// [`Self::keep_sequences`] in `bytes` of the host's memory as well, or instead: what the card gives up
    /// is still there, and comes back by its DMA. The memory is taken as prompts come.
    pub fn keep_on_host(&self, bytes: u64) -> Result<usize, GenerateError> {
        let chunk = self.shapes.largest_chunk();
        let shapes = vec![PageShapes::of::<B, _>(&self.caches[self.prefill], chunk)];
        let of = [&self.sets[self.prefill]];
        let least = self.shapes.max_len / chunk;
        let mut saved = self.saved.borrow_mut();
        Ok(saved.keep_on_host(chunk, shapes, bytes, least, &of)? * chunk)
    }

    /// The furthest position, within its first `common` tokens, that `prompt` can go on from by what
    /// is kept of earlier sequences ([`Self::keep_sequences`]), once [`Self::recall`] has put it back.
    pub fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        self.saved.borrow().furthest(prompt, common)
    }

    /// Put back what is kept of `prompt` within its first `common` tokens in place of the last
    /// prompt's: [`Self::prefill_on`] goes on from the position returned. After an error, only from 0.
    pub fn recall(&self, prompt: &[i32], common: usize) -> Result<usize, GenerateError> {
        let mut saved = self.saved.borrow_mut();
        if saved.is_empty() {
            return Ok(0);
        }
        let mut history = self.history.lock().unwrap();
        let live = std::mem::take(&mut *history);
        let live = live.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let mut kept = self.kept.borrow_mut();
        let loaded = saved.load(
            prompt,
            common,
            live,
            &mut [(&self.sets[self.prefill], &mut kept)],
        );
        match loaded {
            Ok(at) => *history = prompt[..at].to_vec(),
            Err(_) => kept.forget(),
        }
        loaded
    }

    /// Feed `tokens` from position `start` on, the tokens before it the last prompt's
    /// ([`Self::resumes`] says from where) or fed just before: with `pick`, the token its sampler
    /// chooses after them, as [`Self::prefill_token_with`] of the whole prompt chooses it.
    pub fn prefill_on(
        &self,
        tokens: &[i32],
        start: usize,
        pick: Option<(&Sampler, &mut Draws)>,
    ) -> Result<Option<i32>, GenerateError> {
        if let Some((sampler, _)) = &pick {
            check_sampler(sampler)?;
        }
        let (mut pick, mut picked) = (pick, None);
        self.feed(tokens, start, |trace, inputs, last| {
            match pick.take_if(|_| last) {
                Some((sampler, draws)) => picked = Some(self.pick(trace, inputs, sampler, draws)?),
                None => drop(trace.run_outputs(inputs, &[])?),
            }
            Ok(())
        })?;
        if picked.is_some() {
            let mut kept = self.kept.borrow_mut();
            let of = &mut [(&self.sets[self.prefill], &mut *kept)];
            self.saved
                .borrow_mut()
                .save(&self.history.lock().unwrap(), of);
        }
        Ok(picked)
    }

    /// Each chunk of `tokens`, from position `start` on, to `run`: its trace, its inputs, and
    /// whether it is the last. The state is left as [`Kept`] can go on from.
    fn feed(
        &self,
        tokens: &[i32],
        start: usize,
        mut run: impl FnMut(
            &burn_tt::TracedInference,
            Vec<InputPayload>,
            bool,
        ) -> Result<(), GenerateError>,
    ) -> Result<(), GenerateError> {
        // Until every token is fed, the sequence is the one before `start`.
        let whole = {
            let mut history = self.history.lock().unwrap();
            let whole = sequence(&history, tokens, start, &self.shapes)?;
            history.truncate(start);
            whole
        };
        let largest = self.shapes.largest_chunk();
        self.model.prefetch_host_rows(&whole);
        let mut kept = self.kept.borrow_mut();
        let set = &self.sets[self.prefill];
        kept.go_to(set, start)?;
        kept.leave();
        // The state is the one kept at `start`, before any round.
        if self.prefill == 0 {
            self.pending.set(None);
        }
        if start == 0 {
            self.start_prompt()?;
        }
        let chunks = schedule_from(start, tokens.len(), &self.shapes.chunks);
        let mut i = 0;
        with_rows_ahead(self.model, &whole, &chunks, |chunk, rows| {
            let trace = self.chunk_trace(chunk)?;
            let last = i + 1 == chunks.len();
            self.chose.set(None);
            run(trace, chunk_payloads(&whole, chunk, rows), last)?;
            let (c, len) = (chunk.c, self.shapes.chunk_len(chunk));
            self.chose
                .set(Some((Key::Chunk { c, len }, chunk.start + chunk.n - 1)));
            kept.arrived(set, chunk.start + chunk.n, keeps(&chunks, i, largest))?;
            i += 1;
            Ok(())
        })?;
        *self.history.lock().unwrap() = whole;
        Ok(())
    }

    /// A step's inputs: its token and position, and the host's row of the token where the model
    /// takes them, computed after the sequence's tokens before `position`, which it then joins.
    fn step_payloads(
        &self,
        token: i32,
        position: usize,
    ) -> Result<Vec<InputPayload>, GenerateError> {
        self.settle(position)?;
        self.payloads(&[token], position)
    }

    /// [`Self::step_payloads`] of several tokens from `position` on.
    fn payloads(
        &self,
        tokens: &[i32],
        position: usize,
    ) -> Result<Vec<InputPayload>, GenerateError> {
        if self.prefill == 0 {
            self.kept.borrow_mut().leave();
        }
        let mut inputs = vec![
            InputPayload::Bits(tokens.iter().map(|&t| t as u32).collect()),
            InputPayload::Bits(vec![position as u32]),
        ];
        if self.model.host_rows() > 0 {
            let mut history = self.history.lock().unwrap();
            if history.len() < position {
                return Err(GenerateError::Refused(format!(
                    "a step at position {position} after {} tokens: the host's rows need every \
                     earlier token",
                    history.len()
                )));
            }
            history.truncate(position);
            let t0 = std::time::Instant::now();
            let rows = host_rows(self.model, &history, tokens, tokens.len());
            inputs.extend(rows.map(InputPayload::F32));
            burn_tt::profile::host_inputs_took(t0.elapsed());
            history.extend(tokens);
        }
        Ok(inputs)
    }

    /// Start a prompt where the model does so apart from its first chunk
    /// ([`FixedShapeDecoder::has_fresh_state`]): replay [`Key::Fresh`].
    fn start_prompt(&self) -> Result<(), GenerateError> {
        if self.model.has_fresh_state() {
            self.sets[self.prefill]
                .get(Key::Fresh)
                .expect("a model that starts prompts apart has its trace")
                .run_outputs(vec![InputPayload::Bits(vec![0])], &[])?;
        }
        Ok(())
    }

    /// The trace of `chunk`'s size attending to the length [`Shapes::chunk_len`] chooses for it,
    /// its cache caught up for it ([`Self::catch_up`]).
    fn chunk_trace(&self, chunk: Chunk) -> Result<&burn_tt::TracedInference, GenerateError> {
        let len = self.shapes.chunk_len(chunk);
        self.catch_up(self.prefill, len)?;
        Ok(self.sets[self.prefill]
            .get(Key::Chunk { c: chunk.c, len })
            .expect("a trace for every chunk size and length"))
    }

    /// The step attending to `len` positions, its cache caught up for it ([`Self::catch_up`]).
    fn step_trace(&self, len: usize) -> Result<&burn_tt::TracedInference, GenerateError> {
        let trace = self.sets[0]
            .get(Key::Step(len))
            .ok_or_else(|| GenerateError::Refused(format!("no step attending to {len}")))?;
        self.catch_up(0, len)?;
        Ok(trace)
    }

    /// Before a pass of `set` attending to `len` positions: replay [`Key::CatchUp`] where the
    /// pass is the first longer one ([`FixedShapeDecoder::catch_up_past`]) since a shorter one.
    fn catch_up(&self, set: usize, len: usize) -> Result<(), GenerateError> {
        if self.catch_up[set].borrow_mut().before(len) {
            let run = self.sets[set]
                .get(Key::CatchUp)
                .expect("a model that catches up has its trace")
                .run_outputs(vec![InputPayload::Bits(vec![0])], &[]);
            if let Err(e) = run {
                self.catch_up[set].borrow_mut().forget();
                return Err(e.into());
            }
        }
        Ok(())
    }
}
