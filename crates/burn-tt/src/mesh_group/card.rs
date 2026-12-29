//! One card's side of a group: whose turn the shared mesh is, the cards' buffers, [`GroupOps`] on
//! them, and the thread that serves each card.

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex};

use tt_device::Transport as Bus;
use tt_kernels::codec::{Reader, Writer};
use tt_kernels::mesh::{Mesh, MeshTrace, Move};
use tt_kernels::session::Session;

use super::{
    mesh_err, Begin, EngineSend, GroupConfig, GroupJob, GroupOps, GroupRun, GroupSnapshot, SlotJob,
};
use crate::error::TtError;
use crate::server::{
    BufferId, CardEngine, DramBuffers, Engine, GenericTraceRun, Serve, SessionSlot,
};
use crate::TtDevice;

/// Whose turn it is on the cards but card 0: their own threads', a job at a time, or that of what
/// card 0's thread runs on several. One that waits for them all goes before their next jobs,
/// however many wait.
#[derive(Default)]
struct Turns {
    state: Mutex<TurnState>,
    changed: Condvar,
}

#[derive(Default)]
struct TurnState {
    /// How many cards run a job of their own.
    alone: usize,
    /// Card 0's thread holds every card, or waits to.
    all: bool,
    /// Why the mesh runs nothing more (`Mesh::usable`), as the last job of all the cards left it:
    /// any card may ask, and none reads the mesh itself for it.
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

    /// The turn of one card past card 0, until dropped.
    fn alone(&self) -> Turn<'_> {
        self.wait(|s| !s.all, |s| s.alone += 1);
        Turn(self, |s| s.alone -= 1)
    }

    /// Every card's, until dropped.
    fn all(&self) -> Turn<'_> {
        self.set(|s| s.all = true);
        self.wait(|s| s.alone == 0, |_| ());
        Turn(self, |s| s.all = false)
    }
}

/// A turn held, and how it is given back.
struct Turn<'a>(&'a Turns, fn(&mut TurnState));

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

/// The mesh and its engines' buffers.
struct Group<T: Bus> {
    mesh: Mesh<T>,
    buffers: CardBuffers,
    traces: HashMap<u64, MeshTrace>,
    next: u64,
}

/// The group, every card held for one of its jobs ([`MeshCard::all`]).
struct All<'a, T: Bus> {
    group: &'a mut Group<T>,
    turn: Turn<'a>,
}

impl<T: Bus> Drop for All<'_, T> {
    fn drop(&mut self) {
        // What it queued or opened on a card is not in the layouts that card's thread holds.
        for c in 0..self.group.mesh.len() {
            self.group.mesh.card(c).unclaim();
        }
        let stopped = self.group.mesh.usable().map_err(mesh_err).err();
        self.turn.0.set(|s| s.stopped = stopped);
    }
}

/// The engines' buffers, by card. A borrow of these is a borrow of the cards' buffers: whoever
/// holds the group holds every card ([`MeshCard::all`]), so what reads them needs `&self`, and what
/// changes them `&mut self`.
#[derive(Default)]
struct CardBuffers(Vec<NonNull<Option<DramBuffers>>>);

impl CardBuffers {
    /// # Safety
    ///
    /// Each of `cards` points to another engine's buffers, which stay where they are until this was
    /// last borrowed, and which nothing else reaches while this, or what it gave, is borrowed.
    unsafe fn new(cards: Vec<NonNull<Option<DramBuffers>>>) -> Self {
        Self(cards)
    }

    /// Card `c`'s.
    pub(super) fn card(&self, c: usize) -> Result<&DramBuffers, TtError> {
        let of = self.0.get(c);
        // SAFETY: valid and not changed elsewhere (`new`), and what changes them here takes
        // `&mut self`.
        let of = of.and_then(|of| unsafe { of.as_ref() }.as_ref());
        of.ok_or_else(no_buffers)
    }

    /// Card `c`'s, to change.
    fn card_mut(&mut self, c: usize) -> Result<&mut DramBuffers, TtError> {
        let of = self.0.get_mut(c);
        // SAFETY: valid and reached by nothing else (`new`), and `&mut self` is the only borrow
        // here.
        let of = of.and_then(|of| unsafe { of.as_mut() }.as_mut());
        of.ok_or_else(no_buffers)
    }

    /// Every card's at once, for the threads of `Mesh::each_card`: each locks its own card's.
    fn split(&mut self) -> SplitBuffers<'_> {
        // SAFETY: as `card_mut`, and no two point to the same engine's (`new`).
        let cards = self.0.iter_mut().map(|of| unsafe { of.as_mut() });
        SplitBuffers(cards.map(Mutex::new).collect())
    }
}

/// [`CardBuffers`], each card's behind a lock of its own. The locks are never waited for: a card is
/// one thread's.
struct SplitBuffers<'a>(Vec<Mutex<&'a mut Option<DramBuffers>>>);

impl SplitBuffers<'_> {
    /// `f` on card `c`'s.
    fn with<R>(
        &self,
        c: usize,
        f: impl FnOnce(&mut DramBuffers) -> Result<R, TtError>,
    ) -> Result<R, TtError> {
        let of = self.0.get(c).ok_or_else(no_buffers)?;
        let mut of = of.lock().unwrap_or_else(|p| p.into_inner());
        f(of.as_mut().ok_or_else(no_buffers)?)
    }
}

fn no_buffers() -> TtError {
    TtError::unsupported("a mesh card without resident buffers")
}

/// One card of a group: what a [`CardEngine`] holds as its session.
pub struct MeshCard<T: Bus> {
    group: *mut Group<T>,
    /// This card's session, in the group's mesh.
    session: *mut Session<T>,
    turns: Arc<Turns>,
    card: usize,
    devices: Arc<[TtDevice]>,
}

// SAFETY: the pointers are followed only during a job of this card's, on whichever thread runs
// them: `session` with the card's turn held or on card 0's thread, `group` with every card held
// (`MeshCard::all`). What they point to is `Send` and outlives the engines (`serve`).
unsafe impl<T: Bus + Send> Send for MeshCard<T> {}

impl<T: Bus> MeshCard<T> {
    /// The group, once the other cards' jobs have ended and until this is dropped. Card 0's to
    /// ask: another card's thread would wait for its own job.
    fn all(&mut self) -> All<'_, T> {
        assert_eq!(self.card, 0, "what several cards do is a job of card 0's");
        let turn = self.turns.all();
        All {
            // SAFETY: the group outlives its engines (`serve`); the other cards' threads run no
            // job while `turn` is held, and this one runs this job, so no other reference is live.
            group: unsafe { &mut *self.group },
            turn,
        }
    }
}

impl<T: Bus> Deref for MeshCard<T> {
    type Target = Session<T>;
    fn deref(&self) -> &Session<T> {
        // SAFETY: as the `Send` above: this card's jobs alone reach its session, or all the
        // cards' while none has one.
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
    fn mesh_group(&mut self) -> Option<&mut dyn GroupOps> {
        Some(self)
    }
    fn usable(&mut self) -> Result<(), TtError> {
        let state = self.turns.state.lock().unwrap_or_else(|p| p.into_inner());
        state.stopped.clone().map_or(Ok(()), Err)
    }
}

/// Every card's result, or the first card's failure.
pub(super) fn each<R>(of: Vec<Result<R, TtError>>) -> Result<Vec<R>, TtError> {
    of.into_iter().collect()
}

/// `t`, received from another card, among `b`'s buffers: its BF16 ones where the sender's was.
fn received(b: &mut DramBuffers, t: tt_kernels::tensor::DramTensor, bf16: bool) -> BufferId {
    match t.as_bf16().filter(|_| bf16) {
        Some(half) => b.insert_bf16(half).0,
        None => b.insert(t).0,
    }
}

impl<T: Bus + Send> GroupOps for MeshCard<T> {
    fn card(&self) -> usize {
        self.card
    }

    fn devices(&self) -> &[TtDevice] {
        &self.devices
    }

    fn all_gather(
        &mut self,
        members: &[usize],
        parts: Vec<Vec<BufferId>>,
    ) -> Result<Vec<Vec<Vec<BufferId>>>, TtError> {
        let all = self.all();
        let group = &mut *all.group;
        if let Some(c) = members.iter().find(|&&c| c >= group.mesh.len()) {
            return Err(TtError::Device(format!("no card {c} in the mesh")));
        }
        let mut halves = Vec::with_capacity(parts.len());
        let mut held = Vec::with_capacity(parts.len());
        for (&c, ids) in members.iter().zip(&parts) {
            let b = group.buffers.card(c)?;
            halves.push(ids.iter().map(|&i| b.is_bf16(i)).collect::<Vec<_>>());
            let of = ids.iter().map(|&i| b.operand(i));
            held.push(of.collect::<Result<Vec<_>, _>>()?);
        }
        let refs: Vec<Vec<_>> = held.iter().map(|ts| ts.iter().collect()).collect();
        let refs: Vec<_> = refs.iter().map(Vec::as_slice).collect();
        let got = group.mesh.all_gather(members, &refs).map_err(mesh_err)?;
        // Outside a capture the sources may be freed right after; inside one the trace holds
        // them. Settled either way: the capture runs the exchange now.
        group.mesh.settle().map_err(mesh_err)?;
        let mut out = Vec::with_capacity(got.len());
        for (&c, of) in members.iter().zip(got) {
            let b = group.buffers.card_mut(c)?;
            let named = of.into_iter().zip(&halves).map(|(ts, halves)| {
                let each = ts.into_iter().zip(halves);
                each.map(|(t, &half)| received(b, t, half)).collect()
            });
            out.push(named.collect());
        }
        Ok(out)
    }

    fn send_into(&mut self, sends: Vec<EngineSend>) -> Result<(), TtError> {
        let all = self.all();
        let group = &mut *all.group;
        let mut held = Vec::with_capacity(sends.len());
        for (from, to, sent, into) in &sends {
            let (src, dst) = (group.buffers.card(*from)?, group.buffers.card(*to)?);
            let src = sent.iter().map(|&i| src.get(i));
            let dst = into.iter().map(|&i| dst.get(i));
            held.push((
                src.collect::<Result<Vec<_>, _>>()?,
                dst.collect::<Result<Vec<_>, _>>()?,
            ));
        }
        let each = sends.iter().zip(&held);
        let moves = each.map(|(&(from, to, ..), (sent, into))| Move {
            from,
            to,
            sent,
            into,
        });
        let moves: Vec<_> = moves.collect();
        group.mesh.move_into(&moves).map_err(mesh_err)?;
        group.mesh.settle().map_err(mesh_err)
    }

    fn run_slot(
        &mut self,
        jobs: Vec<Option<SlotJob>>,
    ) -> Result<Vec<Option<GenericTraceRun>>, TtError> {
        let all = self.all();
        let group = &mut *all.group;
        group.mesh.sync().map_err(mesh_err)?;
        let buffers = group.buffers.split();
        each(group.mesh.each_card(|c, s| {
            let Some(job) = jobs.get(c).and_then(Option::as_ref) else {
                return Ok(None);
            };
            buffers.with(c, |b| {
                b.run_generic_trace(s, job.trace, &job.inputs, &job.outputs)
                    .map(Some)
            })
        }))
    }

    fn begin_trace(&mut self, cards: &[usize], begin: Begin) -> Result<bool, TtError> {
        let mesh = &mut self.all().group.mesh;
        mesh.begin_trace_as(cards, begin).map_err(mesh_err)
    }

    fn keep_plan_as(&mut self, cards: &[usize], key: u64, name: &str) {
        self.all().group.mesh.keep_plan_as(cards, key, name);
    }

    fn has_pending_plan(&mut self, cards: &[usize]) -> bool {
        self.all().group.mesh.has_pending_plan(cards)
    }

    fn repack_programs(&mut self, cards: &[usize], spread: bool) -> Result<(), TtError> {
        let all = self.all();
        for &c in cards {
            let session = all.group.mesh.card(c);
            session.set_spread_capture(spread);
            session
                .clear_unprotected_programs()
                .map_err(TtError::from)?;
        }
        Ok(())
    }

    fn set_scratch_sharing(&mut self, cards: &[usize], on: bool) {
        let all = self.all();
        for &c in cards {
            all.group.mesh.card(c).set_scratch_sharing(on);
        }
    }

    fn set_spread_capture(&mut self, cards: &[usize], on: bool) {
        let all = self.all();
        for &c in cards {
            all.group.mesh.card(c).set_spread_capture(on);
        }
    }

    fn end_trace(&mut self) -> Result<u64, TtError> {
        let all = self.all();
        let group = &mut *all.group;
        let t = group.mesh.end_trace().map_err(mesh_err)?;
        group.next += 1;
        group.traces.insert(group.next, t);
        Ok(group.next)
    }

    fn replay(&mut self, jobs: &[GroupJob]) -> Result<Vec<GroupRun>, TtError> {
        use std::time::Instant;
        let all = self.all();
        let group = &mut *all.group;
        let mut traces = Vec::with_capacity(jobs.len());
        // Which job each card is in, and its place there.
        let mut at: Vec<Option<(usize, usize)>> = vec![None; group.mesh.len()];
        for (j, job) in jobs.iter().enumerate() {
            let t = group.traces.get(&job.trace);
            let t =
                t.ok_or_else(|| TtError::Device(format!("no trace of a group {}", job.trace)))?;
            for (i, &c) in t.cards().iter().enumerate() {
                at[c] = Some((j, i));
            }
            traces.push(t);
        }
        group.mesh.sync().map_err(mesh_err)?;
        // Each card's inputs written and outputs read on its own thread where the transports
        // allow it (`Mesh::each_card`): the cards' host work at once. Each call touches
        // only its own card's buffers.
        let buffers = group.buffers.split();
        let writes = group.mesh.each_card(|c, s| {
            let w = Instant::now();
            if let Some((j, i)) = at[c] {
                buffers.with(c, |b| b.write_trace_inputs(s, &jobs[j].inputs[i]))?;
            }
            Ok::<_, TtError>(w.elapsed())
        });
        let write = each(writes)?;
        let t1 = Instant::now();
        group.mesh.replay_all(&traces).map_err(mesh_err)?;
        let issue = t1.elapsed();
        let t2 = Instant::now();
        group.mesh.sync().map_err(mesh_err)?;
        let wait = t2.elapsed();
        let replay = t1.elapsed();
        let reads = group.mesh.each_card(|c, s| {
            let Some((j, i)) = at[c] else {
                return Ok(None);
            };
            let r = Instant::now();
            let out = buffers.with(c, |b| b.read_trace_outputs(s, &jobs[j].outputs[i]))?;
            Ok::<_, TtError>(Some(GenericTraceRun {
                outputs: out,
                write: write[c],
                replay,
                read: r.elapsed(),
            }))
        });
        let mut reads = each(reads)?;
        let runs = traces.iter().map(|t| GroupRun {
            runs: (t.cards().iter())
                .map(|&c| reads[c].take().expect("a run a card"))
                .collect(),
            issue,
            wait,
        });
        Ok(runs.collect())
    }

    fn release(&mut self, trace: u64) {
        let all = self.all();
        let group = &mut *all.group;
        if let Some(t) = group.traces.remove(&trace) {
            let _ = group.mesh.release(t);
        }
    }

    fn snapshot_state(&mut self, cards: &[usize]) -> Result<Vec<u8>, TtError> {
        let all = self.all();
        let group = &mut *all.group;
        group.mesh.sync().map_err(mesh_err)?;
        let mut w = Writer::default();
        w.text(&group.mesh.joined());
        w.u64(group.next);
        for &c in cards {
            let b = group.buffers.card(c)?;
            w.bytes(&b.snapshot_state(group.mesh.card(c))?);
        }
        Ok(w.0)
    }

    fn take_snapshot(&mut self, on: &[usize], start: &[u8]) -> Result<GroupSnapshot, TtError> {
        let all = self.all();
        let group = &mut *all.group;
        group.mesh.sync().map_err(mesh_err)?;
        let (_, start) = group_start(start, &group.mesh.joined(), on.len())?;
        let mut numbers = Vec::new();
        for (&n, t) in &group.traces {
            let inside = t.cards().iter().filter(|c| on.contains(c)).count();
            if inside == t.cards().len() {
                numbers.push(n);
            } else if inside > 0 {
                return Err(TtError::Device(format!(
                    "a snapshot of cards {on:?} with a trace of cards {:?}",
                    t.cards()
                )));
            }
        }
        numbers.sort_unstable();
        let mut w = Writer::default();
        w.len(numbers.len());
        for n in &numbers {
            w.u64(*n);
            let written = group.mesh.write_trace(&group.traces[n], &mut w);
            written.map_err(mesh_err)?;
        }
        let of = |c: usize| group.traces.values().filter_map(move |t| t.on(c));
        let meshed: Vec<Vec<_>> = on.iter().map(|&c| of(c).collect()).collect();
        let buffers = group.buffers.split();
        let cards = group.mesh.each_card(|c, s| {
            let Some(i) = on.iter().position(|&of| of == c) else {
                return Ok(None);
            };
            buffers.with(c, |b| b.take_snapshot(s, start[i], &meshed[i]).map(Some))
        });
        let mut cards = each(cards)?;
        Ok(GroupSnapshot {
            cards: on.iter().filter_map(|&c| cards[c].take()).collect(),
            traces: w.0,
        })
    }

    fn put_snapshot(
        &mut self,
        on: &[usize],
        start: &[u8],
        state: &[&[u8]],
        traces: &[u8],
        contents: &[&[u8]],
    ) -> Result<(), TtError> {
        let all = self.all();
        let group = &mut *all.group;
        group.mesh.sync().map_err(mesh_err)?;
        let (next, start) = group_start(start, &group.mesh.joined(), on.len())?;
        // A trace of the snapshot would take the number of one that lives.
        if next != group.next {
            return Err(TtError::Device(format!(
                "a snapshot begun at trace {next} of a mesh at trace {}",
                group.next
            )));
        }
        let whole = || TtError::Device("a group's snapshot that is not whole".into());
        if [state.len(), contents.len()] != [on.len(); 2] {
            return Err(whole());
        }
        let mut r = Reader(traces);
        let mut read = Vec::new();
        for _ in 0..r.size().ok_or_else(whole)? {
            let n = r.u64().ok_or_else(whole)?;
            let t = group.mesh.read_trace(&mut r).map_err(mesh_err)?;
            read.push((n, t.ok_or_else(whole)?));
        }
        let mut ready = Vec::new();
        for (i, &c) in on.iter().enumerate() {
            let meshed: Vec<_> = read.iter().filter_map(|(_, t)| t.on(c)).collect();
            let (b, s) = (group.buffers.card(c)?, group.mesh.card(c));
            let bytes = contents[i].len();
            let card = b.read_snapshot(s, start[i], state[i], bytes, &meshed)?;
            ready.push(Mutex::new(Some(card)));
        }
        let buffers = group.buffers.split();
        let put = group.mesh.each_card(|c, s| {
            let Some(i) = on.iter().position(|&of| of == c) else {
                return Ok(());
            };
            let read = ready[i].lock().unwrap_or_else(|p| p.into_inner()).take();
            let read = read.expect("read above, taken once");
            buffers.with(c, |b| b.put_read(s, read, contents[i]))
        });
        each(put)?;
        group.next = read.iter().map(|t| t.0).max().unwrap_or(0).max(group.next);
        group.traces.extend(read);
        Ok(())
    }
}

/// What [`GroupOps::snapshot_state`] gave of `cards` of a mesh joined as `joined` says: the number of its
/// next trace, and each card's part.
fn group_start<'a>(
    start: &'a [u8],
    joined: &str,
    cards: usize,
) -> Result<(u64, Vec<&'a [u8]>), TtError> {
    let mut r = Reader(start);
    if r.text() != Some(joined) {
        return Err(TtError::Device(
            "a snapshot of cards joined by other links".into(),
        ));
    }
    let next = r.u64();
    let parts: Option<Vec<_>> = (0..cards).map(|_| r.bytes()).collect();
    let whole = next.zip(parts);
    whole.ok_or_else(|| TtError::Device("a group's start that is not whole".into()))
}

/// Serve `serves` (the devices of `mesh`'s cards, in its order; from [`crate::attach_together`]),
/// a thread a card, until every device is detached.
pub fn serve<T: Bus + Send>(
    serves: Vec<Serve>,
    mesh: Mesh<T>,
    config: GroupConfig,
) -> Result<(), TtError> {
    if serves.len() != mesh.len() {
        return Err(TtError::Device(format!(
            "a mesh of {} cards serves as many devices, not {}",
            mesh.len(),
            serves.len()
        )));
    }
    let devices: Arc<[TtDevice]> = serves.iter().map(Serve::device).collect();
    let mut group = Box::new(Group {
        mesh,
        buffers: CardBuffers::default(),
        traces: HashMap::new(),
        next: 0,
    });
    let simulated = group.mesh.card(0).device().transport().is_simulated();
    let cards = 0..group.mesh.len();
    let sessions = cards.map(|c| group.mesh.card(c) as *mut Session<T>);
    let sessions: Vec<_> = sessions.collect();
    let turns = Arc::new(Turns::default());
    let at: *mut Group<T> = &mut *group;
    let mut engines = Vec::with_capacity(sessions.len());
    for (card, session) in sessions.into_iter().enumerate() {
        engines.push(
            CardEngine {
                session: MeshCard {
                    group: at,
                    session,
                    turns: turns.clone(),
                    card,
                    devices: devices.clone(),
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
    let buffers = engines.iter_mut().map(|e| NonNull::from(&mut e.buffers));
    // SAFETY: an engine each, in a `Vec` that no longer grows and outlives the group's last job
    // (both are dropped below); a borrow of the group is a job's that holds every card
    // (`MeshCard::all`), so no engine reaches its own meanwhile.
    group.buffers = unsafe { CardBuffers::new(buffers.collect()) };
    // `TT_PROFILE=<dir>`: the profile mode on every card (as a card on its own,
    // `crate::profile`), written to `<dir>/card<N>/` (N the mesh's card) when the group detaches.
    let profile_dir = std::env::var_os("TT_PROFILE").map(std::path::PathBuf::from);
    if profile_dir.is_some() {
        for e in &mut engines {
            e.profile_mode(Some(crate::profile::options_from_env()))
                .map_err(|e| TtError::Device(format!("TT_PROFILE: {e}")))?;
        }
    }
    let mut served = serves.into_iter().zip(engines.iter_mut());
    if simulated {
        Serve::serve_together(served.map(|(s, e)| (s, e as &mut dyn Engine)).collect());
    } else {
        let (serve0, e0) = served.next().expect("a mesh has cards");
        std::thread::scope(|scope| {
            let turns = &turns;
            for (serve, e) in served {
                let device = serve.device();
                std::thread::Builder::new()
                    .name(format!("burn-tt {device}"))
                    .spawn_scoped(scope, move || {
                        serve.serve_in_turns(e, |e| {
                            let turn = turns.alone();
                            e.claim_thread();
                            turn
                        })
                    })
                    .map_err(|e| {
                        TtError::Device(format!("could not start {device}'s thread: {e}"))
                    })?;
            }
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
    drop(group);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ElementwiseMode, Fidelity};

    use std::sync::mpsc;
    use std::time::Duration;

    /// Long enough that a thread free to go on has.
    const SOON: Duration = Duration::from_millis(100);

    /// What all the cards do waits for the others' jobs, and their next jobs for it, though that one
    /// asked first again and again.
    #[test]
    fn a_job_of_all_cards_has_the_others_to_itself() {
        let turns = Turns::default();
        let (said, heard) = mpsc::channel();
        let first = turns.alone();
        std::thread::scope(|s| {
            let (turns, both) = (&turns, said.clone());
            let (release, held) = mpsc::channel::<()>();
            s.spawn(move || {
                let _turn = turns.all();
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

    /// Each card's thread changes its own card's buffers and no other's, and a card without any is
    /// refused by name.
    #[test]
    fn split_buffers_are_each_cards_own() {
        let mut engines = [
            Some(DramBuffers::default()),
            Some(DramBuffers::default()),
            None,
        ];
        let at = engines.iter_mut().map(NonNull::from).collect();
        // SAFETY: three places, which outlive `cards` and are read again only after it.
        let mut cards = unsafe { CardBuffers::new(at) };
        let modes = [Fidelity::HiFi2, Fidelity::HiFi4].map(|fidelity| ElementwiseMode::Matrix {
            precision: tt_kernels::matrix_eltwise::SrcPrecision::Tf32,
            fidelity,
        });
        let split = cards.split();
        std::thread::scope(|s| {
            for (c, mode) in modes.into_iter().enumerate() {
                let split = &split;
                s.spawn(move || {
                    let set = split.with(c, |b| {
                        *b = std::mem::take(b).with_elementwise_mode(mode);
                        Ok(())
                    });
                    set.unwrap();
                });
            }
        });
        for c in [2, 3] {
            assert!(split.with(c, |_| Ok(())).is_err(), "card {c} has none");
        }
        drop(split);
        for (c, mode) in modes.into_iter().enumerate() {
            assert_eq!(cards.card(c).unwrap().elementwise_mode(), mode);
        }
        assert!(cards.card(2).is_err() && cards.card_mut(3).is_err());
    }

    /// A job that panics gives its turn back.
    #[test]
    fn a_panic_gives_the_turn_back() {
        let turns = Turns::default();
        for both in [false, true] {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _turn = if both { turns.all() } else { turns.alone() };
                panic!("a job's");
            }));
            assert!(r.is_err());
            drop(turns.alone());
            drop(turns.all());
        }
    }
}
