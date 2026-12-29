//! Cards joined by their Ethernet, each its own Burn device: two, or a ring of more
//! (`docs/guide/multi-card.md`).
//!
//! **What it is.** A [`tt_kernels::mesh::Mesh`] (a session on each card, a link each way between
//! neighbours, card-to-card transfers the cards start themselves) owns the cards' sessions, so
//! their devices are attached together ([`crate::attach_together`]): each [`TtDevice`] is a
//! [`CardEngine`] whose session is its card of the mesh ([`MeshCard`]). Every burn-tt op runs on
//! its card as on a card alone.
//!
//! **What it adds.** [`all_gather`]: each card's tensors copied, as their stored tile slots, into
//! new tensors on the other cards of a group, device-driven and ordered after each card's earlier
//! ops ([`Mesh::all_gather`]). Nothing crosses PCIe and nothing is tilized. [`Ethernet`] is a
//! [`crate::distributed::Transport`] of it; the fold that follows is the contract's, so the bits
//! are the host-staged all-reduce's. [`GroupTrace`] captures every card's work and their exchanges
//! as one trace a card (`Mesh::begin_trace`), replayed together (`Mesh::replay`).
//!
//! **Threads.** Each card is served by its own thread, so what they run apart (an upload, an
//! op, a capture's analysis and its store) runs at once. What several take part in ([`GroupOps`])
//! is a job of card 0's: it waits for the other cards' jobs to end and keeps their next from
//! starting ([`Turns`]). Its caller has had the cards it is about answer first, so what was queued
//! there before it is done. On a simulator, one library in the process, one thread serves them all.
//!
//! **Safety.** The mesh and its engines are reached through raw pointers: a card's session and
//! buffers by its own thread during its jobs, all of the mesh by card 0's while it holds the other
//! cards' turns. No reference into the mesh outlives a job.

mod card;
mod collectives;
mod state_traces;
mod trace;

pub use card::{serve, MeshCard};
pub use collectives::{all_gather, run_slot, send_into, Ethernet, Slot};
pub use state_traces::{GroupStateTraces, GroupStep};
pub(crate) use trace::GroupPart;
pub use trace::{run_groups, GroupSlot, GroupTrace};

use tt_kernels::mesh::Mesh;

use crate::error::TtError;
use crate::server::{self, BufferId, GenericTraceRun, InputPayload, OutputKind};
use crate::{ElementwiseMode, Fidelity, MatmulMode, SrcRoute, TtDevice};

/// One replay of a [`GroupTrace`]: each card's run (its inputs written, its outputs read; `replay`
/// the whole of every card's), and the replay split in two on the host: `issue`, the senders'
/// lists reloaded and the cards' traces started (`Mesh::replay`), and `wait`, the cards' work
/// and the senders waited for (`Mesh::sync`).
#[derive(Clone, Debug)]
pub struct GroupRun {
    pub runs: Vec<GenericTraceRun>,
    pub issue: std::time::Duration,
    pub wait: std::time::Duration,
}

pub use tt_kernels::mesh::Begin;

/// Tensors copied into a neighbour's existing ones ([`GroupOps::send_into`]): from card, to card,
/// what is sent and what takes it, as the engines number them.
pub type EngineSend = (usize, usize, Vec<BufferId>, Vec<BufferId>);

/// What a job on a card of a group can ask of the group: a job of card 0's, but for
/// [`GroupOps::card`] and [`GroupOps::devices`]. Buffers are the engines' numbers.
pub trait GroupOps {
    /// Which card of the mesh this engine is.
    fn card(&self) -> usize;
    /// The mesh's devices, in its order.
    fn devices(&self) -> &[TtDevice];
    /// The buffers `parts[i]` of card `group[i]`, on every card of `group` (`Mesh::all_gather`):
    /// `[i][j]` are card `group[i]`'s new buffers of card `group[j]`'s, in order and in their
    /// own dtypes, none where `i == j`. Outside a capture the senders are settled before it
    /// returns, so the sent buffers may be freed.
    fn all_gather(
        &mut self,
        group: &[usize],
        parts: Vec<Vec<BufferId>>,
    ) -> Result<Vec<Vec<Vec<BufferId>>>, TtError>;
    /// Buffers copied between neighbours in one exchange (`Mesh::move_into`). Settled before it
    /// returns.
    fn send_into(&mut self, sends: Vec<EngineSend>) -> Result<(), TtError>;
    /// Each card's own trace replayed at once, from its inputs written to its outputs read: a
    /// slot of a layer pipeline. The traces hold no exchange, so no card waits for another.
    /// `jobs[c]` is card `c`'s.
    fn run_slot(
        &mut self,
        jobs: Vec<Option<SlotJob>>,
    ) -> Result<Vec<Option<GenericTraceRun>>, TtError>;
    /// Open a capture on `cards` as `begin` says; `false`, opening nothing, where it applies a
    /// residency plan and none of them has one (`Mesh::begin_trace_as`).
    fn begin_trace(&mut self, cards: &[usize], begin: Begin) -> Result<bool, TtError>;
    /// Each of `cards`' plan captured under `key` kept for later processes as `name`
    /// (`Mesh::keep_plan_as`).
    fn keep_plan_as(&mut self, cards: &[usize], key: u64, name: &str);
    /// Whether the last plan pass of any of `cards` made a plan (`Mesh::has_pending_plan`).
    fn has_pending_plan(&mut self, cards: &[usize]) -> bool;
    /// The program caches of `cards` cleared of what no trace holds, and their next captures' small
    /// ops spread over the units or not (`Session::set_spread_capture`).
    fn repack_programs(&mut self, cards: &[usize], spread: bool) -> Result<(), TtError>;
    fn set_spread_capture(&mut self, cards: &[usize], on: bool);
    /// [`crate::server::Engine::set_scratch_sharing`], on `cards`.
    fn set_scratch_sharing(&mut self, cards: &[usize], on: bool);
    /// Close it: the trace's number.
    fn end_trace(&mut self) -> Result<u64, TtError>;
    /// Write each card's inputs, replay `jobs`' traces at once with their exchanges, wait for
    /// them all, read each card's outputs back. No two traces are of the same card.
    fn replay(&mut self, jobs: &[GroupJob]) -> Result<Vec<GroupRun>, TtError>;
    /// Release a trace.
    fn release(&mut self, trace: u64);
    /// [`crate::server::Engine::snapshot_state`] of each of `cards`, how the mesh is joined, and the
    /// number its next trace gets.
    fn snapshot_state(&mut self, cards: &[usize]) -> Result<Vec<u8>, TtError>;
    /// What was made on `cards` since they were `start`, by card in their order. Refused where a trace
    /// is on one of them and on another card.
    fn take_snapshot(&mut self, cards: &[usize], start: &[u8]) -> Result<GroupSnapshot, TtError>;
    /// Let `cards` be those a snapshot was taken of, its build begun at `start`: each card's `state` and
    /// `contents`, and the group's `traces`. Refused, and no card changed, where one of them is not
    /// as it was.
    fn put_snapshot(
        &mut self,
        on: &[usize],
        start: &[u8],
        state: &[&[u8]],
        traces: &[u8],
        contents: &[&[u8]],
    ) -> Result<(), TtError>;
}

/// A trace of several cards to replay ([`GroupOps::replay`]): its number, and each of its cards'
/// inputs to write and outputs to read, in the order of the trace's cards.
#[derive(Clone, Debug)]
pub struct GroupJob {
    pub trace: u64,
    pub inputs: Vec<Vec<(BufferId, InputPayload)>>,
    pub outputs: Vec<Vec<(BufferId, OutputKind)>>,
}

/// What a build added to a group ([`GroupOps::take_snapshot`]).
pub struct GroupSnapshot {
    pub cards: Vec<crate::server::EngineSnapshot>,
    /// The traces of those cards, by number, with their exchanges.
    pub traces: Vec<u8>,
}

fn not_a_group() -> TtError {
    TtError::Device("not a mesh card".into())
}

/// `f` on the mesh of `devices`, some of its cards or all, given which cards of it they are: every
/// card's queue drained first.
pub(crate) fn on_some<R: Send + 'static>(
    devices: &[TtDevice],
    f: impl FnOnce(&mut dyn GroupOps, &[usize]) -> Result<R, TtError> + Send + 'static,
) -> Result<R, TtError> {
    Members::of(devices, "a snapshot")?.run(f)
}

/// `f` on the group whose cards are `devices`, all of them in its order: the other cards' queues
/// drained first.
fn on_group<R: Send + 'static>(
    devices: &[TtDevice],
    f: impl FnOnce(&mut dyn GroupOps) -> Result<R, TtError> + Send + 'static,
) -> Result<R, TtError> {
    let Some((first, others)) = devices.split_first() else {
        return Err(not_a_group());
    };
    for d in others {
        server::try_run(*d, |_, _| ())?;
    }
    server::try_run(*first, move |e, _| {
        f(e.mesh_group().ok_or_else(not_a_group)?)
    })?
}

/// The mesh `device` is a card of: which card, and every card's device. `None` if it is of none.
fn mesh_of(device: TtDevice) -> Result<Option<(usize, Vec<TtDevice>)>, TtError> {
    server::try_run(device, |e, _| {
        e.mesh_group().map(|g| (g.card(), g.devices().to_vec()))
    })
}

/// Which card of one mesh each of `devices` is, and the mesh's devices; `what` needs them.
fn cards_of(devices: &[TtDevice], what: &str) -> Result<(Vec<usize>, Vec<TtDevice>), TtError> {
    let mut cards = Vec::with_capacity(devices.len());
    let mut mesh: Option<Vec<TtDevice>> = None;
    for d in devices {
        let of = mesh_of(*d)?.filter(|(_, all)| mesh.as_ref().is_none_or(|m| m == all));
        let Some((card, all)) = of else {
            return Err(TtError::Device(format!(
                "{what} needs cards of one mesh: {devices:?}"
            )));
        };
        cards.push(card);
        mesh = Some(all);
    }
    Ok((cards, mesh.unwrap_or_default()))
}

/// Some cards of one mesh, or all, in an order of their own.
#[derive(Clone, Debug)]
struct Members {
    devices: Vec<TtDevice>,
    /// Which cards of the mesh they are, and all its devices.
    cards: Vec<usize>,
    mesh: Vec<TtDevice>,
}

impl Members {
    fn of(devices: &[TtDevice], what: &str) -> Result<Self, TtError> {
        let (cards, mesh) = cards_of(devices, what)?;
        if (1..cards.len()).any(|i| cards[..i].contains(&cards[i])) {
            return Err(TtError::Device(format!(
                "{what} on cards {devices:?}: each card once"
            )));
        }
        Ok(Self {
            devices: devices.to_vec(),
            cards,
            mesh,
        })
    }

    /// `f` on the mesh, given which cards of it these are.
    fn run<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut dyn GroupOps, &[usize]) -> Result<R, TtError> + Send + 'static,
    ) -> Result<R, TtError> {
        let cards = self.cards.clone();
        on_group(&self.mesh, move |g| f(g, &cards))
    }
}

/// What one card replays in a slot ([`GroupOps::run_slot`]): its engine's trace number, the
/// inputs the host writes, and the outputs it reads.
#[derive(Clone, Debug)]
pub struct SlotJob {
    pub trace: u64,
    pub inputs: Vec<(BufferId, InputPayload)>,
    pub outputs: Vec<(BufferId, OutputKind)>,
}

pub(crate) fn mesh_err(e: tt_kernels::mesh::MeshError) -> TtError {
    TtError::Device(format!("mesh: {e}"))
}

/// How each card of a group computes: [`CardEngine`]'s fields.
#[derive(Clone, Copy, Debug)]
pub struct GroupConfig {
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    /// Per-role budget for each run (`tt_kernels::runtime::run`).
    pub budget: u64,
    pub matmul: MatmulMode,
    pub elementwise: ElementwiseMode,
}

impl Default for GroupConfig {
    /// What a card on its own runs by default (`crate::TtConfig::default`).
    fn default() -> Self {
        GroupConfig {
            route: SrcRoute::Tf32FromFp32,
            fidelity: Fidelity::HiFi4,
            budget: 400_000,
            matmul: MatmulMode::Fast,
            elementwise: ElementwiseMode::Sfpu,
        }
    }
}

/// Silicon: attach `devices` (each the card its `chip` numbers), neighbours in this order, as a mesh
/// on `tiles`, its links discovered. The guards detach them all.
pub fn attach_kmd(
    devices: &[TtDevice],
    tiles: tt_kernels::session::TileChoice,
    config: GroupConfig,
) -> Result<Vec<crate::AttachGuard>, TtError> {
    attach_with_opener(crate::opener::KmdOpener, devices, tiles, config)
}

/// [`attach_kmd`], the cards opened and their links found by `opener`.
pub fn attach_with_opener<O: crate::opener::CardOpener>(
    opener: O,
    devices: &[TtDevice],
    tiles: tt_kernels::session::TileChoice,
    config: GroupConfig,
) -> Result<Vec<crate::AttachGuard>, TtError> {
    let cards: Vec<u16> = devices.iter().map(|d| d.chip).collect();
    server::attach_together(devices, move |serves| {
        let open = |&card: &u16| {
            let mut s = opener
                .open(card, tiles)
                .map_err(|e| TtError::Device(format!("card {card}: {e}")))?;
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .map_err(|e| TtError::Device(e.to_string()))?;
            Ok::<_, TtError>(s)
        };
        let mut sessions = cards.iter().map(open).collect::<Result<Vec<_>, _>>()?;
        let topology = opener.topology(&cards, &mut sessions)?;
        let mesh = Mesh::new_ring(sessions, &topology, tt_firmware_images::ETH_E1);
        serve(serves, mesh.map_err(mesh_err)?, config)
    })
}
