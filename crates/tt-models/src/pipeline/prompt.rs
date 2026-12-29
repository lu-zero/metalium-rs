//! Prompts: read in overlapping chunks, whole or for as long as somebody waits for them.

use std::time::Instant;

use burn_tt::OutputPayload;

use super::decode::on_host;
use super::decoder::ShardedDecoder;
use super::schedule::{Schedule, Visit};
use super::stage::chunk_payloads;
use super::{Prompted, TracedPipeline};
use crate::generate::{
    check_sampler, keeps, logits, schedule_from, sequence, token, Draws, GenerateError, Key,
    Sampler, TracedBackend,
};

impl<'m, B: TracedBackend, M: ShardedDecoder<B>> TracedPipeline<'m, M, B> {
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

    /// [`Self::prefill_on`] into `slot`. A pass of the sequence it held that is between two stages is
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
    /// stage. Once it does not, those begun go through them all, and what was read is kept as a prompt of so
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

    /// `tokens` from position `start` on ([`Self::prefill_on`]) through the stages, as [`Schedule`]
    /// orders their chunks: outputs `which` of the last chunk's last stage. `plan`: a gate's schedule
    /// instead.
    pub(super) fn prompt(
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
        for e in self.under_way.borrow_mut().iter_mut() {
            e.take_if(|e| e.lane == lane);
        }
        // The running state is put back where it was at `start`: nothing is pending there.
        self.sequences[lane].leave();
        let (guesses, end) = (self.guesses() > 0, self.stages.len() - 1);
        self.stages[0].model.prefetch_host_rows(prompt);
        for stage in &self.stages {
            stage.lanes[lane].go_to(start)?;
            stage.lanes[lane].leave();
        }
        let largest = self.shapes.largest_chunk();
        let chunks = schedule_from(start, tokens.len(), &self.shapes.chunks);
        let cards: Vec<usize> = (0..self.stages.len()).collect();
        let plan = plan.unwrap_or_else(|| Schedule::new(&cards, chunks.len()));
        self.times.borrow_mut().clear();
        let model = self.stages[0].model;
        // The chunk that enters the first stage in slot `i`, and the host's rows of it.
        let enters = |i: usize| plan.slots.get(i)?.iter().flatten().find(|v| v.stage == 0);
        let rows = |v: &Visit| {
            let chunk = chunks[v.chunk];
            let fed = &prompt[chunk.start..chunk.start + chunk.n];
            model.host_input(&prompt[..chunk.start], fed, chunk.c)
        };
        // The chunks that are read: all, or those begun when nobody wanted the rest.
        let mut read = chunks.len();
        let out = std::thread::scope(|scope| {
            let mut out = None;
            // Each chunk's rows are made while the slot before it runs: made between slots, every
            // card waits for them.
            let mut ahead = enters(0).map(|v| scope.spawn(move || rows(v)));
            for (i, slot) in plan.slots.iter().enumerate() {
                if read == chunks.len() && plan.begun(i) < read && !go_on() {
                    read = plan.begun(i);
                    // The first stage is there already, and can be gone on from there.
                    if let Some(last) = read.checked_sub(1) {
                        let (of, end) = (&self.stages[0].lanes[lane], chunks[last]);
                        let end = end.start + end.n;
                        of.arrived(end, true)?;
                    }
                }
                let slot = slot.iter().map(|v| v.filter(|v| v.chunk < read));
                let slot: Vec<Option<Visit>> = slot.collect();
                if slot.iter().flatten().next().is_none() {
                    break;
                }
                let t0 = Instant::now();
                let mut made = ahead
                    .take()
                    .and_then(|made| made.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
                ahead = enters(i + 1).map(|v| scope.spawn(move || rows(v)));
                let passes = slot.iter().map(|v| {
                    v.map(|v| {
                        let chunk = chunks[v.chunk];
                        let key = Key::Chunk {
                            c: chunk.c,
                            len: self.shapes.chunk_len(chunk),
                        };
                        let reads = v.chunk + 1 == chunks.len() && v.stage == end;
                        let rows = if v.stage == 0 { made.take() } else { None };
                        (
                            lane,
                            key,
                            chunk_payloads(prompt, chunk, v.stage, rows, guesses && v.stage == end),
                            reads,
                        )
                    })
                });
                out = self.slot(passes.collect(), which, t0)?.or(out);
                // Between two slots: the next runs each stage's next chunk over the state.
                for v in slot.iter().flatten() {
                    let (of, chunk) = (&self.stages[v.stage].lanes[lane], chunks[v.chunk]);
                    let t0 = Instant::now();
                    of.arrived(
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
}
