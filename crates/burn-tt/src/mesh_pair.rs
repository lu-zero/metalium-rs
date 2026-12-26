//! Two cards joined by their Ethernet, each its own Burn device: data-parallel training's
//! all-reduce off the host (`docs/guide/multi-card.md`).
//!
//! **What it is.** A [`tt_kernels::mesh::Mesh`] (the tensor-parallel lane's: a session on each
//! card, a link each way, card-to-card transfers the cards start themselves) owns both cards'
//! sessions, so both devices are attached together ([`crate::attach_together`]): each [`TtDevice`] is a [`CardEngine`] whose session is its
//! card of the mesh ([`MeshCard`]). Every burn-tt op runs on its card as on a card alone.
//!
//! **What it adds.** [`Ethernet`], a [`crate::distributed::Transport`] whose all-gather is one
//! [`Mesh::exchange`] a part: each card's tensor copied, as its stored tile slots, into a new
//! tensor on the other card, device-driven and ordered after each card's earlier ops. Nothing
//! crosses PCIe and nothing is tilized; the fold that follows is the contract's, so the bits are
//! the host-staged all-reduce's. [`PairTrace`] captures both cards' work and their exchanges as
//! one trace a card (`Mesh::begin_trace`), replayed together (`Mesh::replay`).
//!
//! **Threads.** Each card is served by its own thread, so what the two run apart (an upload, an
//! op, a capture's analysis and its store) runs at once. What both take part in ([`PairOps`]) is a
//! job of card 0's: it waits for card 1's job to end and keeps the next from starting
//! ([`Turns`]). Its caller has had card 1 answer first, so what was queued there before it is done.
//! On a simulator, one library in the process, one thread serves both.
//!
//! **Safety.** The mesh and its two engines are reached through raw pointers: a card's session and
//! buffers by its own thread during its jobs, all of the mesh by card 0's while it holds card 1's
//! turn. No reference into the mesh outlives a job.

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Condvar, Mutex};

use burn_backend::{DType, TensorMetadata};
use tt_device::Transport as Bus;
use tt_kernels::codec::{Reader, Writer};
use tt_kernels::link::Link;
use tt_kernels::mesh::{Mesh, MeshTrace};
use tt_kernels::session::Session;

use crate::error::TtError;
use crate::server::{
    self, BufferId, CardEngine, DramBuffers, Engine, GenericTraceRun, InputPayload, OutputKind,
    OutputPayload, Serve, SessionSlot,
};
use crate::{ElementwiseMode, Fidelity, MatmulMode, SrcRoute, TtDevice, TtTensor};

/// One replay of a [`PairTrace`]: each card's run (its inputs written, its outputs read; `replay`
/// the whole of both cards'), and the replay split in two on the host: `issue`, the senders'
/// lists reloaded and both cards' traces started (`Mesh::replay`), and `wait`, both cards' work
/// and both senders waited for (`Mesh::sync`).
#[derive(Clone, Debug)]
pub struct PairRun {
    pub runs: [GenericTraceRun; 2],
    pub issue: std::time::Duration,
    pub wait: std::time::Duration,
}

/// How a capture on both cards opens (`Mesh::begin_trace` and its planned forms): plainly, as a
/// residency plan pass, or applying each card's last plan (kept under the key) or the one kept
/// under a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Begin {
    Plain,
    Planning,
    Planned(u64),
    Cached(u64),
}

/// What a job on either card of a pair can ask of the pair. Buffers are the engines' numbers.
pub trait PairOps {
    /// Which card of the mesh this engine is: 0 or 1.
    fn card(&self) -> usize;
    /// Card 0's buffer `e[0]` and card 1's `e[1]` exchanged: card 0's new buffer (card 1's
    /// data) and card 1's (card 0's), in their own dtypes. Outside a capture the senders are settled before it
    /// returns, so the sent buffers may be freed.
    fn exchange(&mut self, e: [BufferId; 2]) -> Result<[BufferId; 2], TtError>;
    /// Card 0's buffers `e[0]` and card 1's `e[1]` exchanged in **one** exchange
    /// (`Mesh::exchange_many`: one ring-and-wait op a card for all of them): card 0's new
    /// buffers (card 1's, in order) and card 1's. Settled as [`PairOps::exchange`].
    fn exchange_many(&mut self, e: [Vec<BufferId>; 2]) -> Result<[Vec<BufferId>; 2], TtError>;
    /// Card `from`'s buffers `sent` copied into the other card's existing buffers `into`
    /// (`Mesh::exchange_many_into`, nothing sent the other way). Settled before it returns.
    fn send_into(
        &mut self,
        from: usize,
        sent: &[BufferId],
        into: &[BufferId],
    ) -> Result<(), TtError>;
    /// Each card's own trace replayed at once, from its inputs written to its outputs read: a
    /// slot of a layer pipeline. The traces hold no exchange, so neither card waits for the other.
    fn run_slot(
        &mut self,
        jobs: [Option<SlotJob>; 2],
    ) -> Result<[Option<GenericTraceRun>; 2], TtError>;
    /// Open a capture on both cards as `begin` says; `false`, opening nothing, where it applies a
    /// residency plan and neither card has one.
    fn begin_trace(&mut self, begin: Begin) -> Result<bool, TtError>;
    /// Each card's plan captured under `key` kept for later processes as `name`
    /// (`Mesh::keep_plan_as`).
    fn keep_plan_as(&mut self, key: u64, name: &str);
    /// Whether either card's last plan pass made a plan (`Mesh::has_pending_plan`).
    fn has_pending_plan(&mut self) -> bool;
    /// Both cards' program caches cleared of what no trace holds, and their next captures' small
    /// ops spread over the units or not (`Session::set_spread_capture`).
    fn repack_programs(&mut self, spread: bool) -> Result<(), TtError>;
    fn set_spread_capture(&mut self, on: bool);
    /// [`crate::server::Engine::set_scratch_sharing`], on both cards.
    fn set_scratch_sharing(&mut self, on: bool);
    /// Close it: the pair's trace number.
    fn end_trace(&mut self) -> Result<u64, TtError>;
    /// Write each card's inputs, replay both cards' traces with their exchanges, wait for
    /// both, read each card's outputs back.
    fn replay(
        &mut self,
        trace: u64,
        inputs: [&[(BufferId, InputPayload)]; 2],
        outputs: [&[(BufferId, OutputKind)]; 2],
    ) -> Result<PairRun, TtError>;
    /// Release a trace.
    fn release(&mut self, trace: u64);
    /// [`crate::server::Engine::snapshot_state`] of both cards, and how they are joined.
    fn snapshot_state(&mut self) -> Result<Vec<u8>, TtError>;
    /// What was made on both cards since they were `start`.
    fn take_snapshot(&mut self, start: &[u8]) -> Result<PairSnapshot, TtError>;
    /// Be the pair a snapshot was taken of, its build begun at `start`: each card's `state` and `contents`,
    /// and the pair's `traces`. Refused, and neither card changed, where one of them is not as it was.
    fn put_snapshot(
        &mut self,
        start: &[u8],
        state: [&[u8]; 2],
        traces: &[u8],
        contents: [&[u8]; 2],
    ) -> Result<(), TtError>;
}

/// What a build added to a pair ([`PairOps::take_snapshot`]).
pub struct PairSnapshot {
    pub cards: [crate::server::EngineSnapshot; 2],
    /// The traces of both cards, by number, with their exchanges.
    pub traces: Vec<u8>,
}

/// `f` on the pair of `devices`, card 1's queue drained first.
pub(crate) fn on_pair<R: Send + 'static>(
    devices: [TtDevice; 2],
    f: impl FnOnce(&mut dyn PairOps) -> Result<R, TtError> + Send + 'static,
) -> Result<R, TtError> {
    server::try_run(devices[1], |_, _| ())?;
    server::try_run(devices[0], move |e, _| {
        f(e.mesh_pair()
            .ok_or_else(|| TtError::Device("not a mesh card".into()))?)
    })?
}

/// What one card replays in a slot ([`PairOps::run_slot`]): its engine's trace number, the
/// inputs the host writes, and the outputs it reads.
#[derive(Clone, Debug)]
pub struct SlotJob {
    pub trace: u64,
    pub inputs: Vec<(BufferId, InputPayload)>,
    pub outputs: Vec<(BufferId, OutputKind)>,
}

/// Whose turn it is on card 1: its own thread's, a job at a time, or that of what card 0's thread
/// runs on both cards. One that waits for both goes before card 1's next job, however many wait.
#[derive(Default)]
struct Turns {
    state: Mutex<TurnState>,
    changed: Condvar,
}

#[derive(Default)]
struct TurnState {
    /// Card 1 runs a job of its own.
    alone: bool,
    /// Card 0's thread holds both cards, or waits to.
    both: bool,
    /// Why the mesh runs nothing more (`Mesh::usable`), as the last job of both cards left it:
    /// either card may ask, and neither reads the mesh itself for it.
    stopped: Option<TtError>,
}

impl Turns {
    /// The state once `free` holds of it, then changed by `take`.
    fn wait(&self, free: impl Fn(&TurnState) -> bool, take: impl FnOnce(&mut TurnState)) {
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        while !free(&s) {
            s = self.changed.wait(s).unwrap_or_else(|p| p.into_inner());
        }
        take(&mut s);
    }

    /// Change the state and wake who waits on it.
    fn set(&self, f: impl FnOnce(&mut TurnState)) {
        f(&mut self.state.lock().unwrap_or_else(|p| p.into_inner()));
        self.changed.notify_all();
    }

    /// Card 1's turn, until dropped.
    fn alone(&self) -> Turn<'_> {
        self.wait(|s| !s.both, |s| s.alone = true);
        Turn(self, |s| s.alone = false)
    }

    /// Both cards', until dropped.
    fn both(&self) -> Turn<'_> {
        self.set(|s| s.both = true);
        self.wait(|s| !s.alone, |_| ());
        Turn(self, |s| s.both = false)
    }
}

/// A turn held, and how it is given back.
struct Turn<'a>(&'a Turns, fn(&mut TurnState));

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

/// The mesh and its two engines' buffers.
struct Pair<T: Bus> {
    mesh: Mesh<T>,
    buffers: [*mut Option<DramBuffers>; 2],
    traces: HashMap<u64, MeshTrace>,
    next: u64,
}

/// The pair, both cards held for one of its jobs ([`MeshCard::both`]).
struct Both<'a, T: Bus> {
    pair: &'a mut Pair<T>,
    turn: Turn<'a>,
}

impl<T: Bus> Drop for Both<'_, T> {
    fn drop(&mut self) {
        // What it queued or opened on card 1 is not in the layouts card 1's thread holds.
        for c in 0..2 {
            self.pair.mesh.card(c).unclaim();
        }
        let stopped = self.pair.mesh.usable().map_err(mesh_err).err();
        self.turn.0.set(|s| s.stopped = stopped);
    }
}

/// The two engines' buffers, handed to `Mesh::each_card`'s two threads: each touches only its
/// own card's.
#[derive(Clone, Copy)]
struct Buffers([*mut Option<DramBuffers>; 2]);

// SAFETY: card `c`'s call reaches only `self.0[c]`, and the two calls are the only users while
// the pair's thread waits for them (`Mesh::each_card`).
unsafe impl Send for Buffers {}
unsafe impl Sync for Buffers {}

impl Buffers {
    /// # Safety
    ///
    /// No other reference to card `c`'s buffers may be live.
    #[allow(clippy::mut_from_ref)]
    unsafe fn card(&self, c: usize) -> Result<&mut DramBuffers, TtError> {
        unsafe { (*self.0[c]).as_mut() }
            .ok_or_else(|| TtError::unsupported("a mesh card without resident buffers"))
    }
}

/// One card of a pair: what a [`CardEngine`] holds as its session.
pub struct MeshCard<T: Bus> {
    pair: *mut Pair<T>,
    /// This card's session, in the pair's mesh.
    session: *mut Session<T>,
    turns: Arc<Turns>,
    card: usize,
}

// SAFETY: the pointers are followed only during a job of this card's, on whichever thread runs
// them: `session` with card 1's turn held or on card 0's thread, `pair` with both cards held
// (`MeshCard::both`). What they point to is `Send` and outlives the engines (`serve_pair`).
unsafe impl<T: Bus + Send> Send for MeshCard<T> {}

impl<T: Bus> MeshCard<T> {
    /// The pair, once card 1's job has ended and until this is dropped. Card 0's to ask: card 1's
    /// thread would wait for its own job.
    fn both(&mut self) -> Both<'_, T> {
        assert_eq!(self.card, 0, "what both cards do is a job of card 0's");
        let turn = self.turns.both();
        Both {
            // SAFETY: the pair outlives its engines (`serve_pair`); card 1's thread runs no job
            // while `turn` is held, and this one runs this job, so no other reference is live.
            pair: unsafe { &mut *self.pair },
            turn,
        }
    }
}

impl<T: Bus> Deref for MeshCard<T> {
    type Target = Session<T>;
    fn deref(&self) -> &Session<T> {
        // SAFETY: as the `Send` above: this card's jobs alone reach its session, or both cards'
        // while neither has one.
        unsafe { &*self.session }
    }
}

impl<T: Bus> DerefMut for MeshCard<T> {
    fn deref_mut(&mut self) -> &mut Session<T> {
        // SAFETY: as `deref`.
        unsafe { &mut *self.session }
    }
}

impl<T: Bus + Send> SessionSlot for MeshCard<T> {
    fn mesh_pair(&mut self) -> Option<&mut dyn PairOps> {
        Some(self)
    }
    fn usable(&mut self) -> Result<(), TtError> {
        let state = self.turns.state.lock().unwrap_or_else(|p| p.into_inner());
        state.stopped.clone().map_or(Ok(()), Err)
    }
}

fn mesh_err(e: tt_kernels::mesh::MeshError) -> TtError {
    TtError::Device(format!("mesh: {e}"))
}

impl<T: Bus> Pair<T> {
    #[allow(clippy::mut_from_ref)]
    fn buffers<'b>(&self, c: usize) -> Result<&'b mut DramBuffers, TtError> {
        // SAFETY: as `MeshCard::both`: the engines live as long as the pair serves them.
        unsafe { (*self.buffers[c]).as_mut() }
            .ok_or_else(|| TtError::unsupported("a mesh card without resident buffers"))
    }
}

/// `t`, received from the other card, among `b`'s buffers: its BF16 ones where the sender's was.
fn received(b: &mut DramBuffers, t: tt_kernels::tensor::DramTensor, bf16: bool) -> BufferId {
    match t.as_bf16().filter(|_| bf16) {
        Some(half) => b.insert_bf16(half).0,
        None => b.insert(t).0,
    }
}

impl<T: Bus + Send> PairOps for MeshCard<T> {
    fn card(&self) -> usize {
        self.card
    }

    fn exchange(&mut self, e: [BufferId; 2]) -> Result<[BufferId; 2], TtError> {
        let both = self.both();
        let pair = &mut *both.pair;
        let (b0, b1) = (pair.buffers(0)?, pair.buffers(1)?);
        let half = [b0.is_bf16(e[0]), b1.is_bf16(e[1])];
        let (t0, t1) = (b0.operand(e[0])?, b1.operand(e[1])?);
        let [r0, r1] = pair.mesh.exchange([&t0, &t1]).map_err(mesh_err)?;
        // Outside a capture the sources may be freed right after; inside one the trace holds
        // them. Settled either way: the capture runs the exchange now.
        pair.mesh.settle().map_err(mesh_err)?;
        Ok([received(b0, r0, half[1]), received(b1, r1, half[0])])
    }

    fn exchange_many(&mut self, e: [Vec<BufferId>; 2]) -> Result<[Vec<BufferId>; 2], TtError> {
        let both = self.both();
        let pair = &mut *both.pair;
        let (b0, b1) = (pair.buffers(0)?, pair.buffers(1)?);
        let halves = [
            e[0].iter().map(|&i| b0.is_bf16(i)).collect::<Vec<_>>(),
            e[1].iter().map(|&i| b1.is_bf16(i)).collect::<Vec<_>>(),
        ];
        let held = |b: &DramBuffers, ids: &[BufferId]| {
            ids.iter()
                .map(|&i| b.operand(i))
                .collect::<Result<Vec<_>, _>>()
        };
        let (t0, t1) = (held(b0, &e[0])?, held(b1, &e[1])?);
        let (t0, t1): (Vec<_>, Vec<_>) = (t0.iter().collect(), t1.iter().collect());
        let [r0, r1] = pair.mesh.exchange_many([&t0, &t1]).map_err(mesh_err)?;
        pair.mesh.settle().map_err(mesh_err)?;
        Ok([
            r0.into_iter()
                .zip(&halves[1])
                .map(|(t, &half)| received(b0, t, half))
                .collect(),
            r1.into_iter()
                .zip(&halves[0])
                .map(|(t, &half)| received(b1, t, half))
                .collect(),
        ])
    }

    fn send_into(
        &mut self,
        from: usize,
        sent: &[BufferId],
        into: &[BufferId],
    ) -> Result<(), TtError> {
        let both = self.both();
        let pair = &mut *both.pair;
        let (src, dst) = (pair.buffers(from)?, pair.buffers(1 - from)?);
        let src = sent
            .iter()
            .map(|&i| src.get(i))
            .collect::<Result<Vec<_>, _>>()?;
        let dst = into
            .iter()
            .map(|&i| dst.get(i))
            .collect::<Result<Vec<_>, _>>()?;
        let (mut sends, mut lands): ([&[_]; 2], [&[_]; 2]) = ([&[], &[]], [&[], &[]]);
        sends[from] = &src;
        lands[1 - from] = &dst;
        pair.mesh
            .exchange_many_into(sends, lands)
            .map_err(mesh_err)?;
        pair.mesh.settle().map_err(mesh_err)
    }

    fn run_slot(
        &mut self,
        jobs: [Option<SlotJob>; 2],
    ) -> Result<[Option<GenericTraceRun>; 2], TtError> {
        let both = self.both();
        let pair = &mut *both.pair;
        pair.mesh.sync().map_err(mesh_err)?;
        let buffers = Buffers(pair.buffers);
        let [a, b] = pair.mesh.each_card(|c, s| {
            let Some(job) = &jobs[c] else {
                return Ok(None);
            };
            // SAFETY: card `c`'s buffers only, while the pair's thread waits in `each_card`.
            let b = unsafe { buffers.card(c) }?;
            b.run_generic_trace(s, job.trace, &job.inputs, &job.outputs)
                .map(Some)
        });
        Ok([a?, b?])
    }

    fn begin_trace(&mut self, begin: Begin) -> Result<bool, TtError> {
        let both = self.both();
        let mesh = &mut both.pair.mesh;
        match begin {
            Begin::Plain => mesh.begin_trace().map(|()| true),
            Begin::Planning => mesh.begin_trace_planning().map(|()| true),
            Begin::Planned(key) => mesh.begin_trace_planned(key),
            Begin::Cached(key) => mesh.begin_trace_cached(key),
        }
        .map_err(mesh_err)
    }

    fn keep_plan_as(&mut self, key: u64, name: &str) {
        self.both().pair.mesh.keep_plan_as(key, name);
    }

    fn has_pending_plan(&mut self) -> bool {
        self.both().pair.mesh.has_pending_plan()
    }

    fn repack_programs(&mut self, spread: bool) -> Result<(), TtError> {
        let both = self.both();
        let mesh = &mut both.pair.mesh;
        for c in 0..2 {
            mesh.card(c).set_spread_capture(spread);
            mesh.card(c)
                .clear_unprotected_programs()
                .map_err(TtError::from)?;
        }
        Ok(())
    }

    fn set_scratch_sharing(&mut self, on: bool) {
        let both = self.both();
        for c in 0..2 {
            both.pair.mesh.card(c).set_scratch_sharing(on);
        }
    }

    fn set_spread_capture(&mut self, on: bool) {
        let both = self.both();
        for c in 0..2 {
            both.pair.mesh.card(c).set_spread_capture(on);
        }
    }

    fn end_trace(&mut self) -> Result<u64, TtError> {
        let both = self.both();
        let pair = &mut *both.pair;
        let t = pair.mesh.end_trace().map_err(mesh_err)?;
        pair.next += 1;
        pair.traces.insert(pair.next, t);
        Ok(pair.next)
    }

    fn replay(
        &mut self,
        trace: u64,
        inputs: [&[(BufferId, InputPayload)]; 2],
        outputs: [&[(BufferId, OutputKind)]; 2],
    ) -> Result<PairRun, TtError> {
        use std::time::Instant;
        let both = self.both();
        let pair = &mut *both.pair;
        let t = pair
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no pair trace {trace}")))?;
        pair.mesh.sync().map_err(mesh_err)?;
        // Each card's inputs written and outputs read on its own thread where the transports
        // allow it (`Mesh::each_card`): the two cards' host work at once. Each call touches
        // only its own card's buffers.
        let buffers = Buffers(pair.buffers);
        let writes = pair.mesh.each_card(|c, s| {
            let w = Instant::now();
            // SAFETY: card `c`'s buffers only, while the pair's thread waits in `each_card`.
            let b = unsafe { buffers.card(c) }?;
            b.write_trace_inputs(s, inputs[c])?;
            Ok::<_, TtError>(w.elapsed())
        });
        let [w0, w1] = writes;
        let write = [w0?, w1?];
        let t1 = Instant::now();
        pair.mesh.replay(t).map_err(mesh_err)?;
        let issue = t1.elapsed();
        let t2 = Instant::now();
        pair.mesh.sync().map_err(mesh_err)?;
        let wait = t2.elapsed();
        let replay = t1.elapsed();
        let reads = pair.mesh.each_card(|c, s| {
            let r = Instant::now();
            // SAFETY: as above.
            let b = unsafe { buffers.card(c) }?;
            let out = b.read_trace_outputs(s, outputs[c])?;
            Ok::<_, TtError>(GenericTraceRun {
                outputs: out,
                write: write[c],
                replay,
                read: r.elapsed(),
            })
        });
        let [r0, r1] = reads;
        let runs = vec![r0?, r1?];
        let [a, b]: [GenericTraceRun; 2] = runs.try_into().map_err(|_| unreachable!()).unwrap();
        Ok(PairRun {
            runs: [a, b],
            issue,
            wait,
        })
    }

    fn release(&mut self, trace: u64) {
        let both = self.both();
        let pair = &mut *both.pair;
        if let Some(t) = pair.traces.remove(&trace) {
            let _ = pair.mesh.release(t);
        }
    }

    fn snapshot_state(&mut self) -> Result<Vec<u8>, TtError> {
        let both = self.both();
        let pair = &mut *both.pair;
        pair.mesh.sync().map_err(mesh_err)?;
        let mut w = Writer::default();
        w.text(&pair.mesh.joined());
        for c in 0..2 {
            let b = pair.buffers(c)?;
            w.bytes(&b.snapshot_state(pair.mesh.card(c))?);
        }
        Ok(w.0)
    }

    fn take_snapshot(&mut self, start: &[u8]) -> Result<PairSnapshot, TtError> {
        let both = self.both();
        let pair = &mut *both.pair;
        pair.mesh.sync().map_err(mesh_err)?;
        let start = pair_start(start, &pair.mesh.joined())?;
        let mut numbers: Vec<u64> = pair.traces.keys().copied().collect();
        numbers.sort_unstable();
        let mut w = Writer::default();
        w.len(numbers.len());
        for n in &numbers {
            w.u64(*n);
            let written = pair.mesh.write_trace(&pair.traces[n], &mut w);
            written.map_err(mesh_err)?;
        }
        let of = |c: usize| pair.traces.values().map(move |t| t.traces()[c]);
        let meshed = [0, 1].map(|c| of(c).collect::<Vec<_>>());
        let buffers = Buffers(pair.buffers);
        let [a, b] = pair.mesh.each_card(|c, s| {
            // SAFETY: card `c`'s buffers only, while the pair's thread waits in `each_card`.
            let b = unsafe { buffers.card(c) }?;
            b.take_snapshot(s, start[c], &meshed[c])
        });
        Ok(PairSnapshot {
            cards: [a?, b?],
            traces: w.0,
        })
    }

    fn put_snapshot(
        &mut self,
        start: &[u8],
        state: [&[u8]; 2],
        traces: &[u8],
        contents: [&[u8]; 2],
    ) -> Result<(), TtError> {
        let both = self.both();
        let pair = &mut *both.pair;
        pair.mesh.sync().map_err(mesh_err)?;
        let start = pair_start(start, &pair.mesh.joined())?;
        let whole = || TtError::Device("a pair's snapshot that is not whole".into());
        let mut r = Reader(traces);
        let mut read = Vec::new();
        for _ in 0..r.size().ok_or_else(whole)? {
            let n = r.u64().ok_or_else(whole)?;
            let t = pair.mesh.read_trace(&mut r).map_err(mesh_err)?;
            read.push((n, t.ok_or_else(whole)?));
        }
        let mut ready = Vec::new();
        for c in 0..2 {
            let meshed: Vec<_> = read.iter().map(|(_, t)| t.traces()[c]).collect();
            let (b, s) = (pair.buffers(c)?, pair.mesh.card(c));
            let bytes = contents[c].len();
            let card = b.read_snapshot(s, start[c], state[c], bytes, &meshed)?;
            ready.push(Mutex::new(Some(card)));
        }
        let buffers = Buffers(pair.buffers);
        let [a, b] = pair.mesh.each_card(|c, s| {
            // SAFETY: as above.
            let b = unsafe { buffers.card(c) }?;
            let read = ready[c].lock().unwrap_or_else(|p| p.into_inner()).take();
            b.put_read(s, read.expect("read above, taken once"), contents[c])
        });
        a.and(b)?;
        pair.next = read.iter().map(|t| t.0).max().unwrap_or(0).max(pair.next);
        pair.traces.extend(read);
        Ok(())
    }
}

/// Each card's part of what [`PairOps::snapshot_state`] gave, of a pair joined as `joined` says.
fn pair_start<'a>(start: &'a [u8], joined: &str) -> Result<[&'a [u8]; 2], TtError> {
    let mut r = Reader(start);
    if r.text() != Some(joined) {
        return Err(TtError::Device(
            "a snapshot of cards joined by other links".into(),
        ));
    }
    let cards = r.bytes().zip(r.bytes()).map(|(a, b)| [a, b]);
    cards.ok_or_else(|| TtError::Device("a pair's start that is not whole".into()))
}

/// How each card of a pair computes: [`CardEngine`]'s fields.
#[derive(Clone, Copy, Debug)]
pub struct PairConfig {
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    /// Per-role budget for each run (`tt_kernels::runtime::run`).
    pub budget: u64,
    pub matmul: MatmulMode,
    pub elementwise: ElementwiseMode,
}

impl Default for PairConfig {
    /// What a card on its own runs by default (`crate::TtConfig::default`).
    fn default() -> Self {
        PairConfig {
            route: SrcRoute::Tf32FromFp32,
            fidelity: Fidelity::HiFi4,
            budget: 400_000,
            matmul: MatmulMode::Fast,
            elementwise: ElementwiseMode::Sfpu,
        }
    }
}

/// Serve `serves` (card 0's device, then card 1's; from [`crate::attach_together`]) on two
/// sessions joined by `links` into a mesh (`Mesh::new`: GDDR enabled on both, card 0 at each
/// link's `a` end, `e1_image` the `eth_e1` mover), a thread a card, until both devices are detached.
pub fn serve_pair<T: Bus + Send>(
    serves: Vec<Serve>,
    sessions: [Session<T>; 2],
    links: [Link; 2],
    e1_image: &[u8],
    config: PairConfig,
) -> Result<(), TtError> {
    if serves.len() != 2 {
        return Err(TtError::Device(format!(
            "a mesh pair serves two devices, not {}",
            serves.len()
        )));
    }
    // E1 issues its NoC requests on NoC #1: on NoC #0 they collide with the base firmware on E0
    // (the TP lane's H1, confirmed on silicon: 3 stalls in 3 on NoC #0, 40 of 40 clean on #1).
    let mesh =
        Mesh::new_on(sessions, links, e1_image, tt_isa::noc::niu::Niu::Noc1).map_err(mesh_err)?;
    let mut pair = Box::new(Pair {
        mesh,
        buffers: [std::ptr::null_mut(); 2],
        traces: HashMap::new(),
        next: 0,
    });
    let simulated = pair.mesh.card(0).device().transport().is_simulated();
    let sessions = [0, 1].map(|c| pair.mesh.card(c) as *mut Session<T>);
    let turns = Arc::new(Turns::default());
    let at: *mut Pair<T> = &mut *pair;
    let mut engines = Vec::with_capacity(2);
    for (card, session) in sessions.into_iter().enumerate() {
        engines.push(
            CardEngine {
                session: MeshCard {
                    pair: at,
                    session,
                    turns: turns.clone(),
                    card,
                },
                route: config.route,
                fidelity: config.fidelity,
                budget: config.budget,
                buffers: Some(DramBuffers::default()),
                matmul: config.matmul,
            }
            .with_elementwise_mode(config.elementwise)?,
        );
    }
    pair.buffers = [
        &mut engines[0].buffers as *mut _,
        &mut engines[1].buffers as *mut _,
    ];
    // `TT_PROFILE=<dir>`: the profile mode on both cards (as a card on its own,
    // `crate::profile`), written to `<dir>/card<N>/` (N the mesh's card) when the pair detaches.
    let profile_dir = std::env::var_os("TT_PROFILE").map(std::path::PathBuf::from);
    if profile_dir.is_some() {
        for e in &mut engines {
            e.profile_mode(Some(crate::profile::options_from_env()))
                .map_err(|e| TtError::Device(format!("TT_PROFILE: {e}")))?;
        }
    }
    let served = serves.into_iter().zip(engines.iter_mut());
    if simulated {
        Serve::serve_together(served.map(|(s, e)| (s, e as &mut dyn Engine)).collect());
    } else {
        let mut served = served;
        let (Some((serve0, e0)), Some((serve1, e1))) = (served.next(), served.next()) else {
            unreachable!("two devices, checked above");
        };
        std::thread::scope(|scope| {
            let turns = &turns;
            std::thread::Builder::new()
                .name(format!("burn-tt {}", serve1.device()))
                .spawn_scoped(scope, move || {
                    serve1.serve_in_turns(e1, |e| {
                        let turn = turns.alone();
                        e.claim_thread();
                        turn
                    })
                })
                .map_err(|e| TtError::Device(format!("could not start card 1's thread: {e}")))?;
            serve0.serve_in_turns(e0, |e| e.claim_thread());
            Ok::<_, TtError>(())
        })?;
    }
    if let Some(dir) = profile_dir {
        for (card, e) in engines.iter_mut().enumerate() {
            let dir = dir.join(format!("card{card}"));
            match e.profile_mode(None) {
                Ok(Some(profile)) => match profile.write(&dir) {
                    Ok(()) => eprintln!("burn-tt: profile written to {}", dir.display()),
                    Err(e) => eprintln!("burn-tt: TT_PROFILE: {e}"),
                },
                Ok(None) => {}
                Err(e) => eprintln!("burn-tt: TT_PROFILE: {e}"),
            }
        }
    }
    // The engines (and their buffers) go before the mesh, which parks its movers.
    drop(engines);
    drop(pair);
    Ok(())
}

/// Silicon: attach `devices` (cards `devices[0].chip` and `devices[1].chip`) as a mesh pair on
/// `tiles`, its links discovered. The guards detach both.
pub fn attach_kmd(
    devices: [TtDevice; 2],
    tiles: tt_kernels::session::TileChoice,
    config: PairConfig,
) -> Result<Vec<crate::AttachGuard>, TtError> {
    attach_with_opener(crate::opener::KmdOpener, devices, tiles, config)
}

/// [`attach_kmd`], the cards opened and their links found by `opener`.
pub fn attach_with_opener<O: crate::opener::CardOpener>(
    opener: O,
    devices: [TtDevice; 2],
    tiles: tt_kernels::session::TileChoice,
    config: PairConfig,
) -> Result<Vec<crate::AttachGuard>, TtError> {
    let cards = devices.map(|d| d.chip);
    server::attach_together(&devices, move |serves| {
        let open = |card: u16| {
            let mut s = opener
                .open(card, tiles)
                .map_err(|e| TtError::Device(format!("card {card}: {e}")))?;
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .map_err(|e| TtError::Device(e.to_string()))?;
            Ok::<_, TtError>(s)
        };
        let (mut a, mut b) = (open(cards[0])?, open(cards[1])?);
        let links = opener.links(cards, &mut a, &mut b)?;
        serve_pair(serves, [a, b], links, tt_firmware_images::ETH_E1, config)
    })
}

/// The pair `device` is a card of: (its card index, `None` if it is no mesh card).
fn card_of(device: TtDevice) -> Result<Option<usize>, TtError> {
    server::try_run(device, |e, _| e.mesh_pair().map(|p| p.card()))
}

/// `t`'s buffer as a plain matrix it owns: a transposed or row view copied first (by a
/// multiply by one, which flushes a subnormal as every fold's add does anyway).
fn plain(t: &TtTensor) -> TtTensor {
    let d = t.to_dram();
    if d.transposed || d.buffer.parent.is_some() {
        use burn_backend::ops::FloatTensorOps;
        <crate::TtBackend as FloatTensorOps<crate::TtBackend>>::float_mul_scalar(
            t.clone(),
            burn_backend::Scalar::Float(1.0),
        )
    } else {
        t.clone()
    }
}

/// A tensor on `device` naming the caller's buffer `id` of `like`'s shape and dtype.
fn adopt(id: BufferId, like: &TtTensor, device: TtDevice) -> TtTensor {
    let d = like.to_dram();
    let (rows, cols) = (d.buffer.rows, d.buffer.cols);
    TtTensor::on_device(
        crate::tensor::DramRef {
            buffer: Arc::new(crate::tensor::Buffer {
                id,
                device,
                rows,
                cols,
                parent: None,
                storage: d.buffer.storage,
                plain: Default::default(),
            }),
            transposed: false,
            generation: 0,
        },
        like.shape(),
        like.dtype(),
        device,
    )
}

/// Card 0's `parts[0]` and card 1's `parts[1]` exchanged over the pair's Ethernet:
/// `[on card 0 (card 1's), on card 1 (card 0's)]`, bit for bit, F32 or BF16.
pub fn exchange(parts: [&TtTensor; 2]) -> Result<[TtTensor; 2], TtError> {
    let [mut a, mut b] = exchange_many([
        std::slice::from_ref(parts[0]),
        std::slice::from_ref(parts[1]),
    ])?;
    Ok([a.remove(0), b.remove(0)])
}

/// Card 0's tensors `parts[0]` and card 1's `parts[1]` exchanged over the pair's Ethernet in
/// **one** exchange (one ring-and-wait op a card for all of them, `Mesh::exchange_many`): card
/// 0's copies of card 1's, in order, and card 1's of card 0's, bit for bit. A step's gradients
/// bucketed: one exchange's fixed cost, not one a gradient.
pub fn exchange_many(parts: [&[TtTensor]; 2]) -> Result<[Vec<TtTensor>; 2], TtError> {
    let devices = [0, 1].map(|c| parts[c].first().map(|t| t.device));
    let (Some(d0), Some(d1)) = (devices[0], devices[1]) else {
        return Err(TtError::Device(
            "an Ethernet exchange sends at least one tensor from each card".into(),
        ));
    };
    let devices = [d0, d1];
    if card_of(d0)? != Some(0) || card_of(d1)? != Some(1) {
        return Err(TtError::Device(format!(
            "an Ethernet exchange needs card 0 then card 1 of one mesh pair: {d0} and {d1}"
        )));
    }
    for (c, ps) in parts.iter().enumerate() {
        for p in *ps {
            if p.device != devices[c] {
                return Err(TtError::Device(format!(
                    "card {c}'s list holds a tensor on {}",
                    p.device
                )));
            }
            if !matches!(p.dtype(), DType::F32 | DType::BF16) || !p.is_storable() {
                return Err(TtError::unsupported(format!(
                    "an Ethernet exchange of {:?}: F32 and BF16 tensors only",
                    p.dtype()
                )));
            }
        }
    }
    let sent: [Vec<TtTensor>; 2] = [0, 1].map(|c| parts[c].iter().map(plain).collect());
    let callers = [0, 1].map(|c| {
        sent[c]
            .iter()
            .map(|t| t.to_dram().buffer.id)
            .collect::<Vec<_>>()
    });
    let dims = [0, 1].map(|c| {
        sent[c]
            .iter()
            .map(|t| {
                let d = t.to_dram();
                [d.buffer.rows, d.buffer.cols]
            })
            .collect::<Vec<_>>()
    });
    let [c0, c1] = callers;
    let [dims0, dims1] = dims;
    // Card 1's numbers for its parts: the job also runs after every op queued on card 1 before
    // it, so the exchange, queued next on card 0's queue, follows them on the thread.
    let e1 = server::try_run(devices[1], move |_, ids| {
        c1.iter()
            .map(|&c| ids.get(c))
            .collect::<Result<Vec<_>, _>>()
    })??;
    let recv_dims0 = dims1.clone();
    let (ids0, made1) = server::try_run(devices[0], move |e, ids| {
        let pair = e
            .mesh_pair()
            .ok_or_else(|| TtError::Device("not a mesh card".into()))?;
        let e0 = c0
            .iter()
            .map(|&c| ids.get(c))
            .collect::<Result<Vec<_>, _>>()?;
        let [r0, r1] = pair.exchange_many([e0, e1])?;
        let ids0: Vec<BufferId> = r0
            .into_iter()
            .zip(&recv_dims0)
            .map(|(r, &d)| {
                let id = server::name_buffer(d);
                ids.bind(id, r);
                id
            })
            .collect();
        Ok::<_, TtError>((ids0, r1))
    })??;
    let ids1 = server::try_run(devices[1], move |_, ids| {
        made1
            .into_iter()
            .zip(&dims0)
            .map(|(r, &d)| {
                let id = server::name_buffer(d);
                ids.bind(id, r);
                id
            })
            .collect::<Vec<_>>()
    })?;
    Ok([
        ids0.into_iter()
            .zip(&sent[1])
            .map(|(id, like)| adopt(id, like, devices[0]))
            .collect(),
        ids1.into_iter()
            .zip(&sent[0])
            .map(|(id, like)| adopt(id, like, devices[1]))
            .collect(),
    ])
}

/// `sent`, tensors of one card of a pair, copied bit for bit into `into`, as many tensors of the
/// other card, each of its source's shape: a pipeline stage's results handed to the next stage.
/// Nothing goes the other way and nothing is allocated. It runs after each card's earlier ops and
/// is over when this returns, so a replay may overwrite the sources next. Both sides own their
/// buffers, in F32.
///
/// A tensor of `into` made from host values still reads back those values; what the card holds is
/// [`TtTensor::download_device`]'s.
pub fn send_into(sent: &[TtTensor], into: &[TtTensor]) -> Result<(), TtError> {
    let (Some(src), Some(dst)) = (sent.first(), into.first()) else {
        return Err(TtError::Device(
            "a send between cards takes at least one tensor".into(),
        ));
    };
    let devices = [src.device, dst.device];
    let from = card_of(devices[0])?;
    let (Some(from), Some(to)) = (from, card_of(devices[1])?) else {
        return Err(TtError::Device(format!(
            "a send between cards needs the two cards of one mesh pair: {} and {}",
            devices[0], devices[1]
        )));
    };
    if from == to || sent.len() != into.len() {
        return Err(TtError::Device(format!(
            "a send of {} tensors from card {from} into {} on card {to}",
            sent.len(),
            into.len()
        )));
    }
    for (side, ts) in [sent, into].into_iter().enumerate() {
        for t in ts {
            let owned = t.is_storable() && {
                let d = t.to_dram();
                !d.transposed && d.buffer.parent.is_none()
            };
            if t.device != devices[side] || t.dtype() != DType::F32 || !owned {
                return Err(TtError::unsupported(format!(
                    "a send between cards of a {:?} tensor on {}: both sides are F32 tensors that \
                     own their buffers, each side on one card",
                    t.dtype(),
                    t.device
                )));
            }
        }
    }
    for t in into {
        server::written_in_place(t.to_dram().buffer.id);
    }
    let sources = engine_ids(devices[0], sent)?;
    let lands = engine_ids(devices[1], into)?;
    // What both cards do is card 0's job, whichever sends.
    server::try_run(devices[from], move |e, _| {
        e.mesh_pair()
            .ok_or_else(|| TtError::Device("not a mesh card".into()))?
            .send_into(from, &sources, &lands)
    })?
}

/// What one card runs in a slot of a layer pipeline ([`run_slot`]).
pub struct Slot<'a> {
    pub trace: &'a crate::TracedInference,
    /// One a trace input, in order: `None` leaves what the buffer holds, as [`send_into`] wrote it.
    pub inputs: Vec<Option<InputPayload>>,
    /// The outputs read back, as `TracedInference::run_outputs` names them.
    pub outputs: &'a [usize],
}

/// Replay one trace on each card of the pair `devices` at once, or on one of them: `slots[c]` a
/// trace captured on `devices[c]` alone. One job for both cards, so they start together. Returns when
/// both are done.
pub fn run_slot(
    devices: [TtDevice; 2],
    slots: [Option<Slot<'_>>; 2],
) -> Result<[Option<GenericTraceRun>; 2], TtError> {
    let mut jobs = [None, None];
    for (c, slot) in slots.into_iter().enumerate() {
        if card_of(devices[c])? != Some(c) {
            return Err(TtError::Device(format!(
                "a slot needs card 0 then card 1 of one mesh pair: {} and {}",
                devices[0], devices[1]
            )));
        }
        let Some(slot) = slot else { continue };
        let (trace, inputs, outputs) = slot.trace.on(devices[c], slot.inputs, slot.outputs)?;
        jobs[c] = server::try_run(devices[c], move |_, ids| {
            ids.healthy()?;
            Ok::<_, TtError>(Some(SlotJob {
                trace,
                inputs: inputs
                    .into_iter()
                    .map(|(b, p)| ids.get(b).map(|b| (b, p)))
                    .collect::<Result<_, _>>()?,
                outputs: outputs
                    .into_iter()
                    .map(|(b, k)| ids.get(b).map(|b| (b, k)))
                    .collect::<Result<_, _>>()?,
            }))
        })??;
    }
    server::try_run(devices[0], move |e, _| {
        e.mesh_pair()
            .ok_or_else(|| TtError::Device("not a mesh card".into()))?
            .run_slot(jobs)
    })?
}

/// The all-gather over a pair's Ethernet ([`exchange`]): two parts, card 0's and card 1's (in
/// either order); every part on both cards as its stored tiles, no host copy.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ethernet;

impl crate::distributed::Transport for Ethernet {
    fn name(&self) -> &'static str {
        "Ethernet"
    }

    fn all_gather(&self, parts: &[TtTensor]) -> Result<Vec<Vec<TtTensor>>, TtError> {
        let [a, b] = parts else {
            return Err(TtError::unsupported(format!(
                "the Ethernet all-gather joins two cards, not {}",
                parts.len()
            )));
        };
        // Rank order is the caller's; the exchange is card 0's then card 1's.
        let swapped = card_of(a.device)? == Some(1);
        let (p0, p1) = if swapped { (b, a) } else { (a, b) };
        let [on0, on1] = exchange([p0, p1])?;
        // out[d][r]: rank r's part on rank d's card.
        Ok(if swapped {
            // rank 0 is card 1.
            vec![vec![a.clone(), on1], vec![on0, b.clone()]]
        } else {
            vec![vec![a.clone(), on0], vec![on1, b.clone()]]
        })
    }

    /// Every group's two parts in **one** exchange (`Mesh::exchange_many`).
    fn all_gather_many(
        &self,
        groups: &[Vec<TtTensor>],
    ) -> Result<Vec<Vec<Vec<TtTensor>>>, TtError> {
        let Some(first) = groups.first() else {
            return Ok(Vec::new());
        };
        if groups.iter().any(|g| g.len() != 2) {
            return Err(TtError::unsupported(
                "the Ethernet all-gather joins two cards: two parts a group",
            ));
        }
        // Each group in the first group's rank order (every group's ranks on the same cards).
        let swapped = card_of(first[0].device)? == Some(1);
        let (r0, r1) = if swapped { (1, 0) } else { (0, 1) };
        if groups
            .iter()
            .any(|g| g[0].device != first[0].device || g[1].device != first[1].device)
        {
            return Err(TtError::Device(
                "a bucketed all-gather's groups share their cards, rank for rank".into(),
            ));
        }
        let on_card0: Vec<TtTensor> = groups.iter().map(|g| g[r0].clone()).collect();
        let on_card1: Vec<TtTensor> = groups.iter().map(|g| g[r1].clone()).collect();
        let [got0, got1] = exchange_many([&on_card0, &on_card1])?;
        Ok(groups
            .iter()
            .zip(got0.into_iter().zip(got1))
            .map(|(g, (on0, on1))| {
                if swapped {
                    vec![vec![g[0].clone(), on1], vec![on0, g[1].clone()]]
                } else {
                    vec![vec![g[0].clone(), on0], vec![on1, g[1].clone()]]
                }
            })
            .collect())
    }
}

/// A trace of both cards' work and the exchanges between them, replayed together: one trace a
/// card, no host step between the cards' halves.
pub struct PairTrace {
    devices: [TtDevice; 2],
    id: u64,
    inputs: [Vec<BufferId>; 2],
    outputs: [Vec<(BufferId, OutputKind)>; 2],
    in_tensors: [Vec<TtTensor>; 2],
    out_tensors: [Vec<TtTensor>; 2],
    _held: Vec<TtTensor>,
    /// Of a trace put back from a snapshot: every buffer its build made (`crate::snapshot`).
    _made: Option<Made>,
}

/// Every buffer a build made.
pub(crate) type Made = Arc<Vec<Arc<crate::tensor::Buffer>>>;

/// A card's half of a [`PairTrace`]: its inputs, and its outputs with how each is read.
pub(crate) type PairPart<T> = (Vec<T>, Vec<(OutputKind, T)>);

/// Each tensor's engine buffer number on its own card, in order.
fn engine_ids(device: TtDevice, ts: &[TtTensor]) -> Result<Vec<BufferId>, TtError> {
    let callers: Vec<BufferId> = ts.iter().map(|t| t.to_dram().buffer.id).collect();
    server::try_run(device, move |_, ids| {
        callers
            .iter()
            .map(|&c| ids.get(c))
            .collect::<Result<Vec<_>, _>>()
    })?
}

impl PairTrace {
    /// Capture `f` on the pair `devices` (card 0's, card 1's): `inputs[c]` are card `c`'s trace
    /// inputs (each owning its buffer: every replay writes it), and `f` returns each card's
    /// outputs and `(new, state)` pairs to write in place (a training step's parameters, either
    /// card's), as `crate::TracedInference::capture_training`. The capture runs `f` once: each
    /// card's outputs are returned, read back.
    #[allow(clippy::type_complexity)]
    pub fn capture(
        devices: [TtDevice; 2],
        inputs: [&[TtTensor]; 2],
        f: impl FnOnce() -> ([Vec<TtTensor>; 2], Vec<(TtTensor, TtTensor)>),
    ) -> Result<(Self, [Vec<OutputPayload>; 2]), TtError> {
        let taken = Self::capture_as(devices, inputs, &[], Begin::Plain, true, f)?;
        Ok(taken.expect("a plain capture always opens"))
    }

    /// One capture opened as `begin` says, of a `training` step or of an inference step that owns
    /// `donated`, the state it writes in place while it runs ([`PairStateTraces`]). `None` where
    /// `begin` has no plan to apply.
    #[allow(clippy::type_complexity)]
    fn capture_as(
        devices: [TtDevice; 2],
        inputs: [&[TtTensor]; 2],
        donated: &[TtTensor],
        begin: Begin,
        training: bool,
        f: impl FnOnce() -> ([Vec<TtTensor>; 2], Vec<(TtTensor, TtTensor)>),
    ) -> Result<Option<(Self, [Vec<OutputPayload>; 2])>, TtError> {
        crate::trace::may_build()?;
        if card_of(devices[0])? != Some(0) || card_of(devices[1])? != Some(1) {
            return Err(TtError::Device(format!(
                "a pair trace needs card 0 then card 1 of one mesh pair: {} and {}",
                devices[0], devices[1]
            )));
        }
        for (c, ins) in inputs.iter().enumerate() {
            for t in *ins {
                if t.device != devices[c] || !t.is_storable() {
                    return Err(TtError::Device(
                        "a pair trace's inputs are storable tensors on their own card".into(),
                    ));
                }
                let d = t.to_dram();
                if d.transposed || d.buffer.parent.is_some() {
                    return Err(TtError::Device(
                        "a trace input must own its buffer: not a transposed or row view".into(),
                    ));
                }
                server::written_in_place(d.buffer.id);
            }
        }
        let in_ids = [
            engine_ids(devices[0], inputs[0])?,
            engine_ids(devices[1], inputs[1])?,
        ];
        // One contract for the whole graph, on both cards (ADR 0006).
        let numerics = [crate::numerics(devices[0])?, crate::numerics(devices[1])?];
        if numerics[0] != numerics[1] {
            return Err(TtError::Device(format!(
                "a pair trace under one numeric contract, not {numerics:?}"
            )));
        }
        let donation = crate::trace::Donation::of(donated);
        // Card 1's queue drained onto the thread, then the capture opened on both cards.
        server::try_run(devices[1], |_, _| ())?;
        let opened = server::try_run(devices[0], move |e, _| {
            e.mesh_pair()
                .ok_or_else(|| TtError::Device("not a mesh card".into()))?
                .begin_trace(begin)
        })??;
        if !opened {
            return Ok(None);
        }
        // A training step's capture (as `TracedTrainingStep`'s): nothing derived from a
        // parameter is kept, since the replays write the parameters.
        let mut guards = devices.map(|d| crate::trace::Capturing::new(d, training));
        for g in &mut guards {
            g.open = false;
        }
        let end = |devices: [TtDevice; 2]| -> Result<u64, TtError> {
            server::try_run(devices[1], |_, _| ())?;
            server::try_run(devices[0], |e, _| {
                e.mesh_pair()
                    .ok_or_else(|| TtError::Device("not a mesh card".into()))?
                    .end_trace()
            })?
        };
        // If `f` panics (an op or an exchange failed inside the capture), the capture is ended
        // and released on the way out, so neither card is left capturing: a later read (the
        // profile mode's at detach, any download) is refused while a session captures.
        struct Unwind([TtDevice; 2]);
        impl Drop for Unwind {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    let devices = self.0;
                    let _ = server::try_run(devices[1], |_, _| ());
                    let _ = server::try_run(devices[0], |e, _| {
                        if let Some(p) = e.mesh_pair() {
                            if let Ok(t) = p.end_trace() {
                                p.release(t);
                            }
                        }
                    });
                }
            }
        }
        let unwind = Unwind(devices);
        // Dropped in the reverse order: each restores the thread's contract the one before it left.
        let contract0 = crate::numerics::Capture::open(devices[0], numerics[0]);
        let contract1 = crate::numerics::Capture::open(devices[1], numerics[1]);
        let (outs, updates) = f();
        drop(contract1);
        drop(contract0);
        drop(unwind);
        drop(donation);
        let mut held = Vec::new();
        for (new, state) in updates {
            if new.device != state.device {
                let _ = end(devices);
                return Err(TtError::Device(
                    "a state update must stay on its card".into(),
                ));
            }
            let (n, s) = (new.to_dram(), state.to_dram());
            if n.transposed || s.transposed || s.buffer.parent.is_some() {
                let _ = end(devices);
                return Err(TtError::Device(
                    "state must own its buffer, and neither side be a transposed view".into(),
                ));
            }
            if n.buffer.id == s.buffer.id {
                server::written_in_place(s.buffer.id);
            } else {
                server::copy_into(state.device, n.buffer.id, s.buffer.id)?;
            }
            held.push(new);
            held.push(state);
        }
        for (c, os) in outs.iter().enumerate() {
            for o in os {
                let d = o.dram().ok_or_else(|| {
                    TtError::Device("a trace output must be computed on the device".into())
                })?;
                if o.device != devices[c] || d.transposed {
                    let _ = end(devices);
                    return Err(TtError::Device(
                        "a pair trace's outputs are plain tensors on their own card".into(),
                    ));
                }
            }
        }
        let id = end(devices)?;
        drop(guards);
        let mut out_ids: [Vec<(BufferId, OutputKind)>; 2] = Default::default();
        let mut first: [Vec<OutputPayload>; 2] = Default::default();
        for c in 0..2 {
            let ids = engine_ids(devices[c], &outs[c])?;
            out_ids[c] = ids
                .into_iter()
                .zip(&outs[c])
                .map(|(i, o)| {
                    let kind = if o.is_stored_f32() {
                        OutputKind::F32
                    } else {
                        OutputKind::Bits
                    };
                    (i, kind)
                })
                .collect();
            let wanted = out_ids[c].clone();
            first[c] = server::try_run(devices[c], move |e, _| {
                wanted
                    .iter()
                    .map(|&(b, kind)| match kind {
                        OutputKind::F32 => e.download(b).map(OutputPayload::F32),
                        OutputKind::Bits => e.download_bits(b).map(OutputPayload::Bits),
                    })
                    .collect::<Result<Vec<_>, _>>()
            })??;
        }
        let out_tensors = outs.clone();
        held.extend(outs.into_iter().flatten());
        Ok(Some((
            PairTrace {
                devices,
                id,
                inputs: in_ids,
                outputs: out_ids,
                in_tensors: inputs.map(<[_]>::to_vec),
                out_tensors,
                _held: held,
                _made: None,
            },
            first,
        )))
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Its parts, for a snapshot (`crate::snapshot`).
    pub(crate) fn parts(&self) -> [PairPart<&TtTensor>; 2] {
        [0, 1].map(|c| {
            let kinds = self.outputs[c].iter().map(|o| o.1);
            let outputs = kinds.zip(&self.out_tensors[c]).collect();
            (self.in_tensors[c].iter().collect(), outputs)
        })
    }

    /// The trace [`Self::parts`] was of, put back on `devices` as number `id`.
    pub(crate) fn from_parts(
        devices: [TtDevice; 2],
        id: u64,
        parts: [PairPart<TtTensor>; 2],
        made: Made,
    ) -> Result<Self, TtError> {
        let mut trace = PairTrace {
            devices,
            id,
            inputs: Default::default(),
            outputs: Default::default(),
            in_tensors: Default::default(),
            out_tensors: Default::default(),
            _held: Vec::new(),
            _made: Some(made),
        };
        for (c, (inputs, outputs)) in parts.into_iter().enumerate() {
            let (kinds, outputs): (Vec<_>, Vec<_>) = outputs.into_iter().unzip();
            trace.inputs[c] = engine_ids(devices[c], &inputs)?;
            let ids = engine_ids(devices[c], &outputs)?;
            trace.outputs[c] = ids.into_iter().zip(kinds).collect();
            (trace.in_tensors[c], trace.out_tensors[c]) = (inputs, outputs);
        }
        Ok(trace)
    }

    /// Output `i` of card `c` as the buffer the trace writes, holding what the last replay left
    /// there (`crate::TracedInference::output_tensor`): read-only.
    pub fn output_tensor(&self, c: usize, i: usize) -> Result<TtTensor, TtError> {
        let held = &self.out_tensors[c];
        let t = held
            .get(i)
            .ok_or_else(|| TtError::Device(format!("output {i} of {}", held.len())))?;
        let dram = t
            .dram()
            .ok_or_else(|| TtError::Device("a trace output must be on the device".into()))?
            .clone();
        Ok(TtTensor::on_device(
            dram,
            t.shape().clone(),
            t.dtype(),
            t.device,
        ))
    }

    /// Replay with card `c`'s inputs written from `inputs[c]` (one payload a trace input, in
    /// order): each card's outputs, and where its time went.
    pub fn run(&self, inputs: [Vec<InputPayload>; 2]) -> Result<PairRun, TtError> {
        let all = [0, 1].map(|c| (0..self.outputs[c].len()).collect::<Vec<_>>());
        self.run_outputs(inputs, [&all[0], &all[1]])
    }

    /// [`Self::run`] reading back only the outputs `which[c]` names of card `c`'s, in that order.
    pub fn run_outputs(
        &self,
        inputs: [Vec<InputPayload>; 2],
        which: [&[usize]; 2],
    ) -> Result<PairRun, TtError> {
        for (c, (given, wanted)) in inputs.iter().zip(&self.inputs).enumerate() {
            if given.len() != wanted.len() {
                return Err(TtError::Device(format!(
                    "card {c}: {} inputs for a trace of {}",
                    given.len(),
                    wanted.len()
                )));
            }
        }
        let [i0, i1] = inputs;
        let ins: [Vec<(BufferId, InputPayload)>; 2] = [
            self.inputs[0].iter().copied().zip(i0).collect(),
            self.inputs[1].iter().copied().zip(i1).collect(),
        ];
        let mut outs: [Vec<(BufferId, OutputKind)>; 2] = Default::default();
        for (c, (out, which)) in outs.iter_mut().zip(which).enumerate() {
            for &i in which {
                let known = self.outputs[c].get(i).ok_or_else(|| {
                    TtError::Device(format!("output {i} of {}", self.outputs[c].len()))
                })?;
                out.push(*known);
            }
        }
        let id = self.id;
        server::try_run(self.devices[1], |_, _| ())?;
        server::try_run(self.devices[0], move |e, _| {
            e.mesh_pair()
                .ok_or_else(|| TtError::Device("not a mesh card".into()))?
                .replay(id, [&ins[0], &ins[1]], [&outs[0], &outs[1]])
        })?
    }
}

impl Drop for PairTrace {
    fn drop(&mut self) {
        let id = self.id;
        server::run_if_attached(self.devices[0], move |e, _| {
            if let Some(p) = e.mesh_pair() {
                p.release(id);
            }
        });
    }
}

/// Traces over both cards that share one state on each, written back in place by every replay:
/// [`crate::SharedStateTraces`] of a pair. A step that exchanges between its cards is one trace of
/// both ([`PairTrace`]), and the state its replays read is each card's own.
pub struct PairStateTraces<K: Ord + Copy + std::fmt::Debug> {
    devices: [TtDevice; 2],
    state: [Vec<TtTensor>; 2],
    traces: std::collections::BTreeMap<K, PairTrace>,
    /// [`PairStateTraces::set_plan_name`].
    plan_name: Option<String>,
}

/// Each card's outputs, and each card's new state in the order of its state.
pub type PairStep = ([Vec<TtTensor>; 2], [Vec<TtTensor>; 2]);

impl<K: Ord + Copy + std::fmt::Debug> PairStateTraces<K> {
    /// A set over card 0's state and card 1's, each tensor resident and owning its buffer.
    pub fn new(devices: [TtDevice; 2], state: [Vec<TtTensor>; 2]) -> Result<Self, TtError> {
        for (c, state) in state.iter().enumerate() {
            // The checks of a card's own set, which this one's state must pass as well.
            let own = crate::SharedStateTraces::<K>::new(state.clone())?;
            if own.device() != devices[c] {
                return Err(TtError::Device(format!(
                    "card {c}'s state on {}, not {}",
                    own.device(),
                    devices[c]
                )));
            }
        }
        Ok(Self {
            devices,
            state,
            traces: Default::default(),
            plan_name: None,
        })
    }

    pub fn state(&self) -> &[Vec<TtTensor>; 2] {
        &self.state
    }

    /// The steps `traces`, put back from a snapshot (`crate::snapshot`) with the state they were
    /// captured over.
    pub fn with_traces(
        mut self,
        traces: impl IntoIterator<Item = (K, PairTrace)>,
    ) -> Result<Self, TtError> {
        for (key, trace) in traces {
            if trace.devices != self.devices {
                return Err(TtError::Device(format!(
                    "the trace of {key:?} is on other devices than its state"
                )));
            }
            self.traces.insert(key, trace);
        }
        Ok(self)
    }

    /// Every step captured and its trace, in the order of their keys.
    pub fn traces(&self) -> impl Iterator<Item = (&K, &PairTrace)> {
        self.traces.iter()
    }

    /// Keep these steps' residency plans for later processes, each card its own
    /// (`crate::SharedStateTraces::set_plan_name`).
    pub fn set_plan_name(&mut self, name: impl Into<String>) {
        self.plan_name = Some(name.into());
    }

    pub fn get(&self, key: K) -> Option<&PairTrace> {
        self.traces.get(&key)
    }

    /// Block `index` of each card's state overwritten with that card's `values`
    /// (`crate::SharedStateTraces::write_state_block`).
    pub fn write_state_block(
        &self,
        index: usize,
        values: &[Vec<TtTensor>; 2],
    ) -> Result<(), TtError> {
        for (state, values) in self.state.iter().zip(values) {
            crate::SharedStateTraces::<K>::new(state.clone())?.write_state_block(index, values)?;
        }
        Ok(())
    }

    /// Each card's `values` overwritten with block `index` of its state
    /// (`crate::SharedStateTraces::read_state_block`).
    pub fn read_state_block(
        &self,
        index: usize,
        values: &[Vec<TtTensor>; 2],
    ) -> Result<(), TtError> {
        for (state, values) in self.state.iter().zip(values) {
            crate::SharedStateTraces::<K>::new(state.clone())?.read_state_block(index, values)?;
        }
        Ok(())
    }

    /// Capture the step keyed `key`: `f` reads the state and returns each card's outputs and new
    /// state. As a card's own set captures ([`crate::SharedStateTraces::capture`]): `f` runs once to
    /// plan which tensors live in L1 and again under the plan where residency is on, and a capture
    /// refused for room in a unit's program cache is taken again repacked, then spread.
    pub fn capture(
        &mut self,
        key: K,
        inputs: [&[TtTensor]; 2],
        mut f: impl FnMut() -> PairStep,
    ) -> Result<[Vec<OutputPayload>; 2], TtError> {
        if self.traces.contains_key(&key) {
            return Err(TtError::Device(format!(
                "a trace keyed {key:?} is already in the set"
            )));
        }
        let plan = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            let numerics = crate::numerics(self.devices[0])?;
            (format!("{key:?}"), numerics).hash(&mut h);
            for t in inputs
                .into_iter()
                .chain(self.state.each_ref().map(|s| &s[..]))
            {
                for t in t {
                    (t.shape(), format!("{:?}", t.dtype())).hash(&mut h);
                }
            }
            h.finish()
        };
        if let Some(name) = &self.plan_name {
            let tensors = inputs
                .into_iter()
                .flatten()
                .chain(self.state.iter().flatten());
            let numerics = crate::numerics(self.devices[0])?;
            let named = crate::trace::kept_plan_name(name, &key, numerics, tensors);
            self.on_pair(move |p| {
                p.keep_plan_as(plan, &named);
                Ok(())
            })?;
        }
        self.on_pair(|p| {
            p.set_scratch_sharing(crate::trace::shares_scratch());
            Ok(())
        })?;
        let taken = self.capture_passes(plan, inputs, &mut f);
        let unspread = self.on_pair(|p| {
            p.set_scratch_sharing(false);
            p.set_spread_capture(false);
            Ok(())
        });
        let (trace, first) = taken.map_err(|cause| TtError::Op {
            what: format!("the capture of {key:?} on both cards"),
            device: self.devices[0],
            cause: Arc::new(cause),
        })?;
        unspread?;
        self.traces.insert(key, trace);
        Ok(first)
    }

    fn on_pair<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut dyn PairOps) -> Result<R, TtError> + Send + 'static,
    ) -> Result<R, TtError> {
        on_pair(self.devices, f)
    }

    #[allow(clippy::type_complexity)]
    fn capture_passes(
        &self,
        plan: u64,
        inputs: [&[TtTensor]; 2],
        f: &mut impl FnMut() -> PairStep,
    ) -> Result<(PairTrace, [Vec<OutputPayload>; 2]), TtError> {
        match self.capture_packed(inputs, Begin::Cached(plan), f) {
            Ok(Some(taken)) => return Ok(taken),
            Ok(None) => {}
            Err(e) => eprintln!("burn-tt: the pair's kept residency plan was refused: {e}"),
        }
        let planned = self.capture_packed(inputs, Begin::Planning, f)?;
        let planned = planned.expect("a plan pass always opens");
        if !self.on_pair(|p| Ok(p.has_pending_plan()))? {
            return Ok(planned);
        }
        // Released first: its programs and the planned capture's would both hold the cache.
        drop(planned);
        match self.capture_packed(inputs, Begin::Planned(plan), f) {
            Ok(Some(taken)) => return Ok(taken),
            Ok(None) => {}
            Err(e) => eprintln!("burn-tt: the pair's planned capture was refused: {e}"),
        }
        let plain = self.capture_packed(inputs, Begin::Plain, f)?;
        Ok(plain.expect("a plain capture always opens"))
    }

    #[allow(clippy::type_complexity)]
    fn capture_packed(
        &self,
        inputs: [&[TtTensor]; 2],
        mut begin: Begin,
        f: &mut impl FnMut() -> PairStep,
    ) -> Result<Option<(PairTrace, [Vec<OutputPayload>; 2])>, TtError> {
        let donated: Vec<TtTensor> = self.state.iter().flatten().cloned().collect();
        let (mut packed, mut spread, mut outlived) = (false, false, 0);
        loop {
            let before = self
                .devices
                .map(|d| server::try_run(d, |_, ids| ids.first_failure()));
            let [b0, b1] = before;
            let before = [b0?, b1?];
            let mut wrong = None;
            let got = PairTrace::capture_as(self.devices, inputs, &donated, begin, false, || {
                let (outs, new) = f();
                let mut updates = Vec::new();
                for (new, state) in new.into_iter().zip(&self.state) {
                    let same = new.len() == state.len()
                        && new
                            .iter()
                            .zip(state)
                            .all(|(n, s)| n.shape() == s.shape() && n.dtype() == s.dtype());
                    if !same {
                        wrong = Some("a step's new state is not of its state's shapes");
                    }
                    updates.extend(new.into_iter().zip(state.iter().cloned()));
                }
                if wrong.is_some() {
                    updates.clear();
                }
                (outs, updates)
            });
            if let Some(why) = wrong {
                return Err(TtError::Device(why.into()));
            }
            let Err(e) = got else { return got };
            // A refused capture kept nothing: what failed in it is forgotten with it.
            for (d, before) in self.devices.into_iter().zip(before) {
                server::try_run(d, move |_, ids| ids.forget_failures_since(before))?;
            }
            match e.root() {
                TtError::Outlived { .. } if outlived < 4 => {
                    outlived += 1;
                    // Its plan held, and is kept under its key.
                    if let Begin::Planned(key) = begin {
                        begin = Begin::Cached(key);
                    }
                    continue;
                }
                TtError::ProgramsScattered { .. } if !packed => packed = true,
                TtError::ProgramsCrowded { .. } if !spread => spread = true,
                _ => return Err(e),
            }
            eprintln!("burn-tt: {e}; the pair's program caches cleared, capturing again");
            self.on_pair(move |p| p.repack_programs(spread))?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    /// Long enough that a thread free to go on has.
    const SOON: Duration = Duration::from_millis(100);

    /// What both cards do waits for card 1's job, and card 1's next job for it, though that one
    /// asked first again and again.
    #[test]
    fn a_job_of_both_cards_has_card_1_to_itself() {
        let turns = Turns::default();
        let (said, heard) = mpsc::channel();
        let first = turns.alone();
        std::thread::scope(|s| {
            let (turns, both) = (&turns, said.clone());
            let (release, held) = mpsc::channel::<()>();
            s.spawn(move || {
                let _turn = turns.both();
                both.send("both").unwrap();
                held.recv().unwrap();
                both.send("both done").unwrap();
            });
            assert!(heard.recv_timeout(SOON).is_err(), "card 1 is in a job");
            // Card 1's next job, asked for while the other waits.
            s.spawn(move || {
                drop(first);
                let _turn = turns.alone();
                said.send("alone").unwrap();
            });
            assert_eq!(heard.recv().unwrap(), "both");
            assert!(heard.recv_timeout(SOON).is_err(), "both cards are held");
            release.send(()).unwrap();
            assert_eq!(heard.recv().unwrap(), "both done");
            assert_eq!(heard.recv().unwrap(), "alone");
        });
    }

    /// A job that panics gives its turn back.
    #[test]
    fn a_panic_gives_the_turn_back() {
        let turns = Turns::default();
        for both in [false, true] {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _turn = if both { turns.both() } else { turns.alone() };
                panic!("a job's");
            }));
            assert!(r.is_err());
            drop(turns.alone());
            drop(turns.both());
        }
    }
}
