//! Two cards as one tensor-parallel mesh: a session on each card, on as many
//! tiles as the caller opened it with (every tile, for a model), joined by
//! card-to-card transfers the devices start themselves
//! (`docs/guide/multi-card.md`).
//!
//! **What joins the cards.** Each direction has its own Ethernet link and its
//! E1 mover in queue mode ([`crate::link`], `tt_isa::eth::mover::queue`): card
//! 0 sends on `links[0]`, card 1 on `links[1]`, so each E1 only sends or only
//! receives. An exchange ([`Mesh::exchange`]) loads each sender's list with the
//! tiles of its card's tensor and the other card's slots for them, then
//! enqueues one op on each card (unit 0, a list of three entries):
//!
//! 1. `CREDIT` the card's doorbell word by the number of transfers it sends: the
//!    op follows the producer's barrier, so its tensor is in GDDR; E1 reads the
//!    word over the NoC and sends;
//! 2. `WAIT_CREDIT` on the card's arrival word for the transfers it receives:
//!    the other card's E1 adds one by a NoC atomic after each transfer's data;
//! 3. `CREDIT` the arrival word back down by the same count, so every exchange
//!    (and every replay of a trace of them) waits for its own counts.
//!
//! The op's barrier then orders every later op on the card after the data.
//! The host loads lists and enqueues; it moves no tensor data and waits for no
//! transfer. A trace captures the ops; its replay reloads each sender's list
//! with the capture's transfers, in order ([`Mesh::replay`]).
//!
//! **Bit for bit.** A transfer copies tile slots; nothing is added. A product
//! split along `N` and joined by an exchange is the single card's product.
//!
//! **Words.** Each card's unit 0 holds the two words, credit words
//! [`BELL`] and [`ARRIVED`] (`tt_isa::dm::credit_word`), above the ones the
//! session's ops use (`tile_op::reuse`, 0-5).

use tt_device::{Transport, Window};
use tt_isa::noc::{Noc0, NocCoord};

use crate::codec::{Reader, Writer};
use crate::graph::OpDesc;
use crate::link::{
    Dest, Dir, Doorbell, Entry, Link, LinkError, Mover, Piece, QueueStream, RingShape, Signal,
    Source, StreamFault, StreamStats,
};
use crate::session::Session;
use crate::tensor::{DramTensor, Step, TensorError};
use crate::trace::TraceId;

pub mod meter;
pub use meter::{E1Rings, ExchangeRecord, ExchangeSpans, MeteredReplay, Stages};

/// Unit 0's credit word its card's sends are rung by.
pub const BELL: u32 = 6;
/// Unit 0's credit word the other card's transfers are counted in.
pub const ARRIVED: u32 = 7;
const _: () = assert!(BELL > crate::tile_op::reuse::FREED_B[1]);
const _: () = assert!(ARRIVED > crate::tile_op::reuse::FREED_B[1]);
const _: () = assert!(BELL < tt_isa::dm::CREDIT_WORDS && ARRIVED < tt_isa::dm::CREDIT_WORDS);

/// Why a mesh operation failed.
#[derive(Debug)]
pub enum MeshError {
    Link(LinkError),
    Tensor {
        card: usize,
        error: TensorError,
    },
    /// A request this mesh refuses (`why`).
    Refused(String),
    /// A replay whose sender list was streamed ([`Mesh::replay`]) failed while
    /// its cards ran: card `card`'s sender stopped short of its transfers
    /// (`why`). Both cards' exchange waits were cancelled ([`STREAM_ABORT`]),
    /// so their syncs report it rather than wait out their deadlines; the
    /// mesh's senders are not usable after it ([`MeshError::Stopped`]).
    Stream {
        card: usize,
        why: String,
    },
    /// The mesh's senders stopped at a failed streamed replay (`why`, its
    /// [`MeshError::Stream`]): an E1 was left with its doorbell ahead of what
    /// it sent, so every exchange, replay and settle is refused at once rather
    /// than wait out a deadline. Open a new mesh ([`Mesh::new`]) to exchange
    /// again.
    Stopped {
        why: String,
    },
    /// [`Mesh::new`]'s bring-up proof failed: a direction of a link did not
    /// carry a fresh payload and its acknowledgement within
    /// [`LINK_PROOF_BOUND`]. `failed` names each direction that failed and
    /// why (`link N, card X -> card Y: ...`); `ends` is the four Ethernet
    /// ends' TT-link receive state ([`tt_device::ethernet::TtLinkSeq`]),
    /// read on this path only. The usual cause on silicon: one card was reset
    /// apart from the other, so the two ends of a link disagree on TT-link
    /// sequence numbers and one end drops everything the other sends as a
    /// duplicate (`silicon-operating-notes.md`, "Reset both cards in one
    /// call").
    LinkProof {
        failed: Vec<String>,
        ends: String,
    },
}

/// How long [`Mesh::new`] waits for both links' round trips on silicon: a
/// healthy one takes microseconds; TT-link resends a lost packet after its
/// own time-out, well within this.
pub const LINK_PROOF_BOUND: std::time::Duration = std::time::Duration::from_millis(250);
/// The same bound on the simulator, in cycles ticked.
const LINK_PROOF_TICKS: u64 = 4_000_000;
/// The bytes each direction's proof carries.
pub const LINK_PROOF_BYTES: usize = 32;

/// The code a failed streamed replay cancels both cards' exchange waits with
/// (`crate::channel::cancel`, `tt_isa::dataflow::ABORT`).
pub const STREAM_ABORT: u32 = 0x5E_E1_57;

impl From<LinkError> for MeshError {
    fn from(e: LinkError) -> Self {
        MeshError::Link(e)
    }
}

impl std::fmt::Display for MeshError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MeshError::Link(e) => write!(f, "{e}"),
            MeshError::Tensor { card, error } => write!(f, "card {card}: {error}"),
            MeshError::Refused(why) => write!(f, "{why}"),
            MeshError::Stream { card, why } => {
                write!(f, "card {card}'s streamed sender list: {why}")
            }
            MeshError::Stopped { why } => write!(
                f,
                "the mesh's senders stopped at a failed streamed replay ({why}): open a new \
                 mesh (Mesh::new) to exchange again"
            ),
            MeshError::LinkProof { failed, ends } => write!(
                f,
                "{}; reset both cards in one call (cargo xtask card-reset); the four ends: {ends}",
                failed.join("; ")
            ),
        }
    }
}

impl std::error::Error for MeshError {}

pub type Result<T> = std::result::Result<T, MeshError>;

fn on(card: usize) -> impl Fn(TensorError) -> MeshError {
    move |error| MeshError::Tensor { card, error }
}

struct Card<T: Transport> {
    session: Session<T>,
    window: Window,
    /// Unit 0's tile: where [`BELL`] and [`ARRIVED`] are.
    words: NocCoord<Noc0>,
    /// The doorbell count this card's ops ring it to, once every op enqueued
    /// so far has run: what its sender's `ISSUED` reaches when it is idle.
    rung: u32,
}

/// One direction's transfers recorded during a capture, with the counts each
/// card's ops ring and wait for.
#[derive(Clone, Default)]
struct Captured {
    lists: [Vec<Entry>; 2],
    /// Each exchange's part of `lists`, in order ([`meter`]).
    exchanges: Vec<ExchangeRecord>,
}

/// Exchanges folded together: each sender's transfers and each card's
/// entries, in order, what each card's entries ring, and each card's
/// exchanged tensors (its op's description, joined).
#[derive(Default)]
struct Fold {
    lists: [Vec<Entry>; 2],
    entries: [Vec<[u32; 8]>; 2],
    k_out: [u32; 2],
    descs: [Option<OpDesc>; 2],
}

/// Card `c`'s exchange op as the L2 graph and the barrier analysis see it
/// (`crate::graph::OpDesc::moved_by`): it reads what its card sends and
/// writes what its card receives, through the E1s, not its own movers.
fn exchange_desc(name: &'static str, sent: &[&DramTensor], into: &[&DramTensor]) -> OpDesc {
    OpDesc::new(name, sent.iter().copied(), into.iter().copied()).moved_by("E1")
}

/// What an exchange's transfer rings on the card it lands on, whose words are at `words`.
fn arrived_at(words: NocCoord<Noc0>) -> Signal {
    Signal::Tensix(words, tt_isa::dm::credit_word(ARRIVED))
}

/// A mesh trace: each card's session trace and the transfers its replay
/// sends, in order.
pub struct MeshTrace {
    traces: [TraceId; 2],
    captured: Captured,
    /// This mesh's number for it: which trace's transfers a sender's list holds
    /// ([`Mesh::replay`] reloads a list only when it holds another's).
    id: u64,
}

/// Two cards, a session on each, and a link each way.
pub struct Mesh<T: Transport> {
    cards: [Card<T>; 2],
    /// `movers[s]` carries card `s`'s sends: `links[0]` `a` -> `b`, `links[1]`
    /// `b` -> `a` (card 0 at each link's `a` end).
    movers: [Mover; 2],
    capture: Option<Captured>,
    /// Exchanges being folded into one op a card ([`Mesh::fold_begin`]).
    fold: Option<Fold>,
    /// Which mesh trace's transfers each sender's list holds, loaded when the
    /// sender was idle, so that its entries line up with every replay's
    /// transfers (`queue::BASE`): `None` after any other load.
    loaded: [Option<u64>; 2],
    /// The next [`MeshTrace`] number.
    next_trace: u64,
    /// What each sender's stream saw in the last replay that streamed its
    /// list ([`Mesh::stream_stats`]).
    streamed: [Option<StreamStats>; 2],
    /// Why the senders stopped, after a streamed replay failed
    /// ([`MeshError::Stopped`]): `None` while they are usable.
    stopped: Option<String>,
    /// The thread that runs card 1's half of [`Mesh::each_card`], started
    /// on its first use on silicon and kept for the mesh's life: a thread
    /// spawned a call cost ~0.07-0.1 ms (run `1795972743`).
    worker: Option<Worker>,
    /// The last [`Mesh::on_both`]: when each card's half returned and whether it issued, for a
    /// failure's report ([`Mesh::diagnose`]). Host clock reads only; nothing on the cards.
    last_issue: [Option<(std::time::Instant, bool)>; 2],
    /// What the bring-up proof carried on each link ([`Mesh::link_proofs`]).
    proofs: [LinkProof; 2],
}

/// What [`Mesh::new`]'s bring-up proof carried on one link
/// ([`Mesh::link_proofs`]): `links[s]` carried card `s`'s proof to the other
/// card, and the other card's acknowledgement back.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LinkProof {
    /// The payload card `s` sent, fresh for every mesh: what landed in the
    /// receiving E1's landing buffer (`mover::RX_LAND`).
    pub nonce: [u8; LINK_PROOF_BYTES],
}

/// A forged failure of the bring-up proof, for the simulator's negative
/// controls ([`probe_link_proof`]): ttsim models neither link resets nor
/// TT-link sequence numbers (divergence rows 56, 62), so a lost direction is
/// forged on the E1s instead. Never for real work.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ProofFault {
    /// Link `n`'s receiving E1 parked before the proof is rung: what card `n`
    /// sends never reaches the other card's mover.
    LoseData(usize),
    /// Link `n`'s acknowledgement lost: once the receiver has the proof, the
    /// sending E1 is parked and its `ACKED` cleared, as if the
    /// acknowledgement had been dropped on the way back.
    LoseAck(usize),
    /// Link `n`'s landing buffer checked against a payload other than the one
    /// sent: a stale payload accepted in place of the proof's.
    Stale(usize),
}

static PROBE_PROOF_FAULT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Forge `fault` in every later [`Mesh::new`] of this process (`None`: none).
#[doc(hidden)]
pub fn probe_link_proof(fault: Option<ProofFault>) {
    let v = match fault {
        None => 0,
        Some(ProofFault::LoseData(n)) => 0x100 | n as u32,
        Some(ProofFault::LoseAck(n)) => 0x200 | n as u32,
        Some(ProofFault::Stale(n)) => 0x300 | n as u32,
    };
    PROBE_PROOF_FAULT.store(v, std::sync::atomic::Ordering::Relaxed);
}

fn proof_fault() -> Option<ProofFault> {
    let v = PROBE_PROOF_FAULT.load(std::sync::atomic::Ordering::Relaxed);
    let n = (v & 0xFF) as usize;
    match v >> 8 {
        1 => Some(ProofFault::LoseData(n)),
        2 => Some(ProofFault::LoseAck(n)),
        3 => Some(ProofFault::Stale(n)),
        _ => None,
    }
}

/// A payload no earlier proof carried, on any card, in any process: the
/// host's clock, the process, a count of this process's proofs and the link,
/// spread over [`LINK_PROOF_BYTES`] (SplitMix64). What a stale packet an old
/// partner resends cannot hold.
fn fresh_nonce(link: usize) -> [u8; LINK_PROOF_BYTES] {
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let clock = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut x = clock
        ^ (u64::from(std::process::id()) << 40)
        ^ count.wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ (link as u64) << 32;
    let mut out = [0u8; LINK_PROOF_BYTES];
    for chunk in out.chunks_exact_mut(8) {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        chunk.copy_from_slice(&(z ^ (z >> 31)).to_le_bytes());
    }
    out
}

/// One link's proof as the host reads it: card `s`'s sender and the other
/// card's receiver (`mover` mailbox words).
#[derive(Copy, Clone, Debug, Default)]
struct ProofRead {
    sent: u32,
    acked: u32,
    sender_error: u32,
    received: u32,
    receiver_error: u32,
}

impl ProofRead {
    /// The proof's record went, arrived and was acknowledged.
    fn done(&self) -> bool {
        self.sent != 0 && self.acked == self.sent && self.received == self.sent
    }
}

/// A job for [`Worker`]: card 1's half of one [`Mesh::each_card`], its
/// borrows' lifetimes erased (see there).
type Job = Box<dyn FnOnce() + Send + 'static>;

/// One persistent thread that runs jobs one at a time and reports each one's
/// end (a panic included) on `done`.
struct Worker {
    jobs: Option<std::sync::mpsc::Sender<Job>>,
    done: std::sync::mpsc::Receiver<std::thread::Result<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Worker {
    fn spawn() -> Worker {
        let (jobs, rx) = std::sync::mpsc::channel::<Job>();
        let (tx, done) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("mesh card 1".into())
            .spawn(move || {
                for job in rx {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                    if tx.send(r).is_err() {
                        return;
                    }
                }
            })
            .expect("the mesh's card-1 thread");
        Worker {
            jobs: Some(jobs),
            done,
            thread: Some(thread),
        }
    }
}

impl Worker {
    /// `f(0, a)` on this thread and `f(1, b)` on the worker, at once; both
    /// results, in order. A panic in either half is raised here once both
    /// have ended.
    fn both<A: Send, R: Send>(
        &self,
        a: &mut A,
        b: &mut A,
        f: &(impl Fn(usize, &mut A) -> R + Sync),
    ) -> [R; 2] {
        let mut r1: Option<R> = None;
        let r0 = {
            let slot = &mut r1;
            let job: Box<dyn FnOnce() + Send + '_> = Box::new(move || *slot = Some(f(1, b)));
            // SAFETY: the job borrows `b`, `r1` and `f` for this call only.
            // `joined` waits, on every path out of this block (a panic in the
            // first half included, through its `Drop`), until the worker has
            // run the job and dropped it, so no borrow outlives what it
            // borrows; and nothing else touches them meanwhile (the first
            // half borrows `a` only). The scoped-thread pattern, with a thread
            // kept instead of spawned a call.
            let job: Job = unsafe { std::mem::transmute(job) };
            let jobs = self.jobs.as_ref().expect("a live worker");
            jobs.send(job).expect("the mesh's card-1 thread");
            let mut joined = Joined {
                done: &self.done,
                finished: false,
            };
            let r0 = f(0, a);
            if let Err(panic) = joined.wait() {
                std::panic::resume_unwind(panic);
            }
            r0
        };
        [r0, r1.expect("the second half ran")]
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Closing the channel ends the thread's loop.
        self.jobs.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Waits, when dropped, for the job a [`Worker`] was sent: what makes the
/// job's borrows sound, on every path out of [`Mesh::each_card`] (a panic in
/// card 0's half included).
struct Joined<'a> {
    done: &'a std::sync::mpsc::Receiver<std::thread::Result<()>>,
    /// The job's end has been received.
    finished: bool,
}

impl Joined<'_> {
    /// The job's end, once: a panic in it, or the thread gone, as `Err`.
    fn wait(&mut self) -> std::thread::Result<()> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        self.done
            .recv()
            .unwrap_or_else(|_| Err(Box::new("the mesh's card-1 thread is gone")))
    }
}

impl Drop for Joined<'_> {
    fn drop(&mut self) {
        let _ = self.wait();
    }
}

/// The link direction card `s` sends in.
fn dir(s: usize) -> Dir {
    if s == 0 {
        Dir::AToB
    } else {
        Dir::BToA
    }
}

impl<T: Transport> Mesh<T> {
    /// Join two sessions with GDDR enabled (`Session::enable_dram`), card 0's
    /// and card 1's, over two links with card 0 at each one's `a` end: start
    /// `e1_image` (the `eth_e1` mover) on both ends of both, and zero each
    /// card's mesh words.
    pub fn new(sessions: [Session<T>; 2], links: [Link; 2], e1_image: &[u8]) -> Result<Self> {
        Self::new_on(sessions, links, e1_image, tt_isa::noc::niu::Niu::Noc1)
    }

    /// [`Mesh::new`], the E1s issuing every NoC request on `niu`
    /// (`Mover::start_on`: NoC #1, the default; NoC #0 is refused on silicon).
    pub fn new_on(
        sessions: [Session<T>; 2],
        links: [Link; 2],
        e1_image: &[u8],
        niu: tt_isa::noc::niu::Niu,
    ) -> Result<Self> {
        if links[0].a == links[1].a || links[0].b == links[1].b {
            return Err(MeshError::Refused(
                "the two directions need two different links".into(),
            ));
        }
        let [mut s0, mut s1] = sessions;
        let w0 = s0
            .device()
            .alloc_window(tt_device::tlb::WindowKind::TwoMib)
            .map_err(LinkError::from)?;
        let w1 = s1
            .device()
            .alloc_window(tt_device::tlb::WindowKind::TwoMib)
            .map_err(LinkError::from)?;
        let mut movers = Vec::new();
        for l in links {
            movers.push(Mover::start_on(
                s0.device(),
                &w0,
                s1.device(),
                &w1,
                l,
                e1_image,
                niu,
            )?);
        }
        let movers: [Mover; 2] = movers.try_into().map_err(|_| unreachable!()).unwrap();
        let cards = [(s0, w0), (s1, w1)].map(|(session, window)| {
            let words = session.tile();
            Card {
                session,
                window,
                words,
                rung: 0,
            }
        });
        // From here a failure drops the mesh, which parks every E1 it started.
        let mut mesh = Mesh {
            cards,
            movers,
            capture: None,
            fold: None,
            loaded: [None, None],
            next_trace: 0,
            streamed: [None, None],
            stopped: None,
            worker: None,
            last_issue: [None; 2],
            proofs: [LinkProof {
                nonce: [0; LINK_PROOF_BYTES],
            }; 2],
        };
        mesh.prove_links()?;
        for c in &mut mesh.cards {
            for w in [BELL, ARRIVED] {
                c.session
                    .device()
                    .write_fenced(
                        &c.window,
                        c.words,
                        u64::from(tt_isa::dm::credit_word(w)),
                        &[0; 16],
                    )
                    .map_err(LinkError::from)?;
            }
        }
        Ok(mesh)
    }

    /// What the bring-up proof carried on each link: `[s]` on `links[s]`,
    /// card `s`'s payload to the other card.
    pub fn link_proofs(&self) -> [LinkProof; 2] {
        self.proofs
    }

    /// The bring-up proof, before the first exchange can be issued: both
    /// directions of both links carry a checked round trip. Each sender sends
    /// one transfer of a payload no earlier proof carried ([`fresh_nonce`])
    /// from its staging buffer to the receiver's landing buffer through
    /// today's E1 protocol (a host-posted send, [`Mover::post`]: no firmware
    /// change), and the receiver acknowledges it over the same link the other
    /// way. Passed when, for both links within [`LINK_PROOF_BOUND`], the
    /// sender's record arrived, its acknowledgement came back and the landing
    /// buffer holds the payload; refused otherwise, naming each direction that
    /// failed and the four ends' TT-link receive state
    /// ([`MeshError::LinkProof`]). The exchanges' queues number their sends on
    /// from the proof's (`Mover::load_entries`); their doorbell counts
    /// (`queue::ISSUED`, [`Card::rung`]) are untouched.
    ///
    /// What it catches (silicon, 2026-12-20): after one card's reset apart
    /// from the other, a link's two ends disagree on TT-link sequence numbers;
    /// one drops everything the other sends as a duplicate yet acknowledges
    /// it, so nothing is resent and the first exchange would wait forever.
    fn prove_links(&mut self) -> Result<()> {
        let fault = proof_fault();
        let begun = std::time::Instant::now();
        let mut nonces = [[0u8; LINK_PROOF_BYTES]; 2];
        if let Some(ProofFault::LoseData(n)) = fault {
            let r = 1 - n;
            let end = self.end_on(n, r);
            let c = &mut self.cards[r];
            c.session
                .device()
                .park_e1(&c.window, end)
                .map_err(LinkError::from)?;
        }
        for s in 0..2 {
            nonces[s] = fresh_nonce(s);
            let (c, m) = (&mut self.cards[s], &mut self.movers[s]);
            let d = c.session.device();
            m.stage(d, &c.window, dir(s), &nonces[s])?;
            m.post(
                d,
                &c.window,
                dir(s),
                Source::Staged,
                Dest::Landed,
                LINK_PROOF_BYTES as u32,
            )?;
        }
        let simulated = self.cards[0].session.device().transport().is_simulated();
        let started = std::time::Instant::now();
        let mut ticks = 0u64;
        let mut ack_lost = false;
        // When the host first saw each link's round trip done.
        let mut passed: [Option<std::time::Duration>; 2] = [None; 2];
        let reads = loop {
            let reads = [self.proof_read(0)?, self.proof_read(1)?];
            for (p, r) in passed.iter_mut().zip(&reads) {
                if p.is_none() && r.done() {
                    *p = Some(begun.elapsed());
                }
            }
            if let Some(ProofFault::LoseAck(n)) = fault {
                if !ack_lost && reads[n].sent != 0 && reads[n].received == reads[n].sent {
                    ack_lost = true;
                    let end = self.end_on(n, n);
                    let c = &mut self.cards[n];
                    let d = c.session.device();
                    d.park_e1(&c.window, end).map_err(LinkError::from)?;
                    d.write32(&c.window, end.coord(), tt_isa::eth::mover::ACKED, 0)
                        .map_err(LinkError::from)?;
                    let _ = d
                        .read32(&c.window, end.coord(), tt_isa::eth::mover::ACKED)
                        .map_err(LinkError::from)?;
                    continue;
                }
            }
            let failed = reads
                .iter()
                .any(|r| r.sender_error != 0 || r.receiver_error != 0);
            if reads.iter().all(ProofRead::done) || failed {
                break reads;
            }
            let expired = if simulated {
                ticks > LINK_PROOF_TICKS
            } else {
                started.elapsed() > LINK_PROOF_BOUND
            };
            if expired {
                break reads;
            }
            let d = self.cards[0].session.device();
            d.tick(tt_device::core_control::CYCLES_PER_POLL);
            ticks += u64::from(tt_device::core_control::CYCLES_PER_POLL);
        };
        let bound = if simulated {
            format!("{LINK_PROOF_TICKS} simulated cycles")
        } else {
            format!("{} ms", LINK_PROOF_BOUND.as_millis())
        };
        let mut failed = Vec::new();
        for (s, r) in reads.iter().enumerate() {
            let (x, y) = (s, 1 - s);
            if r.sender_error != 0 || r.receiver_error != 0 {
                let (card, code) = if r.sender_error != 0 {
                    (x, r.sender_error)
                } else {
                    (y, r.receiver_error)
                };
                failed.push(format!(
                    "link {s}, card {x} -> card {y}: card {card}'s E1 mover gave up with code \
                     {code} ({})",
                    tt_isa::eth::mover::error::name(code)
                ));
            } else if r.sent == 0 {
                failed.push(format!(
                    "link {s}, card {x} -> card {y}: card {x}'s E1 sent nothing within {bound}"
                ));
            } else if r.received != r.sent {
                let why = self.arrival(s, y);
                failed.push(format!(
                    "link {s}, card {x} -> card {y}: {why}; the proof did not arrive within \
                     {bound} (card {y}'s E1 received {}, card {x}'s sent {})",
                    r.received, r.sent
                ));
            } else if r.acked != r.sent {
                let why = self.arrival(s, x);
                failed.push(format!(
                    "link {s}, card {y} -> card {x}: {why}; card {y}'s acknowledgement of the \
                     proof did not arrive within {bound} (card {x}'s E1 acked {} of {})",
                    r.acked, r.sent
                ));
            } else {
                let mut landed = [0u8; LINK_PROOF_BYTES];
                let (c, m) = (&mut self.cards[y], &self.movers[s]);
                m.landed(c.session.device(), &c.window, dir(s), &mut landed)?;
                let mut want = nonces[s];
                if fault == Some(ProofFault::Stale(s)) {
                    want[0] ^= 1;
                }
                if landed != want {
                    let why = self.arrival(s, y);
                    failed.push(format!(
                        "link {s}, card {x} -> card {y}: a stale payload landed in place of the \
                         proof's ({why})"
                    ));
                }
            }
        }
        if !failed.is_empty() {
            let ends = self.ends_seq();
            let e = MeshError::LinkProof { failed, ends };
            eprintln!("mesh bring-up: {e}");
            return Err(e);
        }
        for s in 0..2 {
            self.proofs[s] = LinkProof { nonce: nonces[s] };
        }
        // The proof's cost, one line a mesh (host clock: staging and posting both sends, then
        // polling until both round trips are seen done).
        let ms = |d: Option<std::time::Duration>| d.unwrap_or_default().as_secs_f64() * 1e3;
        eprintln!(
            "mesh: link proof passed in {:.2} ms (link 0 {:.2} ms, link 1 {:.2} ms)",
            begun.elapsed().as_secs_f64() * 1e3,
            ms(passed[0]),
            ms(passed[1])
        );
        Ok(())
    }

    /// Link `l`'s end on card `card` (card 0 at each link's `a` end).
    fn end_on(&self, l: usize, card: usize) -> tt_isa::eth::EthTile {
        let link = self.movers[l].link();
        if card == 0 {
            link.a
        } else {
            link.b
        }
    }

    /// Link `s`'s proof as it stands: card `s`'s sender's `SENT`, `ACKED`
    /// and error, the other card's receiver's `RECEIVED` and error.
    fn proof_read(&mut self, s: usize) -> Result<ProofRead> {
        use tt_isa::eth::mover;
        let (tx, rx) = (self.end_on(s, s), self.end_on(s, 1 - s));
        let mut r = ProofRead::default();
        {
            let c = &mut self.cards[s];
            let d = c.session.device();
            r.sent = d
                .read32(&c.window, tx.coord(), mover::SENT)
                .map_err(LinkError::from)?;
            r.acked = d
                .read32(&c.window, tx.coord(), mover::ACKED)
                .map_err(LinkError::from)?;
            r.sender_error = d
                .read32(&c.window, tx.coord(), mover::ERROR)
                .map_err(LinkError::from)?;
        }
        let c = &mut self.cards[1 - s];
        let d = c.session.device();
        r.received = d
            .read32(&c.window, rx.coord(), mover::RECEIVED)
            .map_err(LinkError::from)?;
        r.receiver_error = d
            .read32(&c.window, rx.coord(), mover::ERROR)
            .map_err(LinkError::from)?;
        Ok(r)
    }

    /// Link `l`'s end on card `card` as a receiver of TT-link packets: why
    /// what was sent to it did not arrive, in its RX queue's words.
    fn arrival(&mut self, l: usize, card: usize) -> String {
        let end = self.end_on(l, card);
        let c = &mut self.cards[card];
        let d = c.session.device();
        if d.transport().is_simulated() {
            return "nothing arrived (the simulator does not model TT-link sequence numbers)"
                .into();
        }
        match d.eth_data_queue_seq(&c.window, end) {
            Ok(q) if q.dropped != 0 => format!(
                "packets dropped as duplicates (receiver expects {}, dropped {})",
                q.expects, q.dropped
            ),
            Ok(q) => format!(
                "nothing arrived (receiver expects {}, dropped 0)",
                q.expects
            ),
            Err(e) => format!("nothing arrived (receive state not read: {e})"),
        }
    }

    /// The four Ethernet ends' TT-link receive state on the data queue
    /// ([`tt_device::ethernet::TtLinkSeq`]): read on a failure's path only.
    fn ends_seq(&mut self) -> String {
        if self.cards[0].session.device().transport().is_simulated() {
            return "link 0 card 0 (sender), link 0 card 1 (receiver), link 1 card 0 \
                    (receiver), link 1 card 1 (sender) not read (ttsim does not model TT-link \
                    sequence numbers, divergence row 62)"
                .into();
        }
        let mut out = Vec::new();
        for l in 0..2 {
            for card in 0..2 {
                let end = self.end_on(l, card);
                let role = if card == l { "sender" } else { "receiver" };
                let c = &mut self.cards[card];
                let q = c
                    .session
                    .device()
                    .eth_data_queue_seq(&c.window, end)
                    .map_or_else(|e| format!("not read ({e})"), |q| q.to_string());
                out.push(format!("link {l} card {card} ({role}): {q}"));
            }
        }
        out.join("; ")
    }

    /// Card `i`'s session.
    pub fn card(&mut self, i: usize) -> &mut Session<T> {
        &mut self.cards[i].session
    }

    /// Wait until card `s`'s sender has sent everything its ops have rung
    /// (its E1 has read every source), so its list may be reloaded and the
    /// sources freed.
    fn settle_sender(&mut self, s: usize) -> Result<()> {
        self.usable()?;
        let (c, m) = (&mut self.cards[s], &self.movers[s]);
        let link = m.link();
        let end = if s == 0 { link.a } else { link.b };
        m.wait_word(
            c.session.device(),
            &c.window,
            end,
            end.coord(),
            tt_isa::eth::mover::queue::ISSUED,
            c.rung,
        )?;
        Ok(())
    }

    /// Refused once the senders stopped at a failed streamed replay
    /// ([`MeshError::Stopped`]).
    pub fn usable(&self) -> Result<()> {
        match &self.stopped {
            Some(why) => Err(MeshError::Stopped { why: why.clone() }),
            None => Ok(()),
        }
    }

    /// Wait until both senders have sent everything rung so far: then every
    /// tensor an exchange sent may be freed. ([`Session::sync`] on a card
    /// waits for its ops, which wait for what it receives, not for what it
    /// sent.)
    pub fn settle(&mut self) -> Result<()> {
        self.settle_sender(0)?;
        self.settle_sender(1)
    }

    /// Each card's `sent[c]` into a new tensor of its shape on the other card:
    /// returns `[on card 0 (card 1's), on card 1 (card 0's)]`. Device-driven
    /// and asynchronous: the ops that follow on each card run after the data
    /// is there. A sent tensor may be freed only after [`Mesh::settle`] (or a
    /// later exchange, which settles first). Allocating the new tensors is an
    /// op on each card; [`Mesh::exchange_into`] writes into existing ones.
    pub fn exchange(&mut self, sent: [&DramTensor; 2]) -> Result<[DramTensor; 2]> {
        let mut out: Vec<DramTensor> = Vec::new();
        for r in 0..2 {
            let t = sent[1 - r];
            let o = self.cards[r]
                .session
                .landing(t.rows, t.cols, t.elem)
                .map_err(on(r))?;
            out.push(o);
        }
        if let Err(e) = self.exchange_into(sent, [&out[0], &out[1]]) {
            for (r, o) in out.into_iter().enumerate() {
                let _ = self.cards[r].session.free(o);
            }
            return Err(e);
        }
        let [o0, o1]: [DramTensor; 2] = out.try_into().map_err(|_| unreachable!()).unwrap();
        Ok([o0, o1])
    }

    /// [`Mesh::exchange`] into existing tensors: `into[r]`, on card `r`, takes
    /// the other card's `sent[1 - r]`, which must have its shape and element.
    /// No op but the exchange's own runs on either card.
    pub fn exchange_into(&mut self, sent: [&DramTensor; 2], into: [&DramTensor; 2]) -> Result<()> {
        let mut lists: [Vec<Entry>; 2] = Default::default();
        for r in 0..2 {
            let (t, o) = (sent[1 - r], into[r]);
            if (t.rows, t.cols, t.elem) != (o.rows, o.cols, o.elem) {
                return Err(MeshError::Refused(format!(
                    "card {r}'s destination is [{}, {}] {:?}, the other card sends [{}, {}] {:?}",
                    o.rows, o.cols, o.elem, t.rows, t.cols, t.elem
                )));
            }
            lists[1 - r] = transfers(t, o, self.cards[r].words);
        }
        for (r, o) in into.iter().enumerate() {
            self.cards[r].session.drop_twin(o).map_err(on(r))?;
        }
        let descs = [0, 1].map(|c| exchange_desc("mesh exchange", &[sent[c]], &[into[c]]));
        let both = self.fold.is_none();
        self.run_exchange(&lists, descs)?;
        for r in 0..2 {
            let session = &mut self.cards[r].session;
            session.note_exchange(&[sent[r]], both).map_err(on(r))?;
            into[r].set_pad(sent[1 - r].pad());
        }
        self.captured(lists, [0, 1].map(|c| slot_bytes([sent[c]])));
        Ok(())
    }

    /// Several tensors each way in one exchange: card `c`'s `sent[c]` (any
    /// number, any shapes) into new tensors on the other card, returned in
    /// order, `[on card 0 (card 1's), on card 1 (card 0's)]`. Every tensor's
    /// slots go in as few vectored transfers as fit, and each card runs one op
    /// (one `CREDIT`, one `WAIT_CREDIT`) for the lot, so the exchange's fixed
    /// cost is paid once, not once a tensor (the data-parallel lane's gradient
    /// exchanges).
    pub fn exchange_many(&mut self, sent: [&[&DramTensor]; 2]) -> Result<[Vec<DramTensor>; 2]> {
        let mut out: [Vec<DramTensor>; 2] = Default::default();
        for r in 0..2 {
            for t in sent[1 - r] {
                match self.cards[r].session.landing(t.rows, t.cols, t.elem) {
                    Ok(o) => out[r].push(o),
                    Err(e) => {
                        for (rr, os) in out.into_iter().enumerate() {
                            for o in os {
                                let _ = self.cards[rr].session.free(o);
                            }
                        }
                        return Err(MeshError::Tensor { card: r, error: e });
                    }
                }
            }
        }
        let into: [Vec<&DramTensor>; 2] = [out[0].iter().collect(), out[1].iter().collect()];
        if let Err(e) = self.exchange_many_into(sent, [&into[0], &into[1]]) {
            for (r, os) in out.into_iter().enumerate() {
                for o in os {
                    let _ = self.cards[r].session.free(o);
                }
            }
            return Err(e);
        }
        Ok(out)
    }

    /// [`Mesh::exchange_many`] into existing tensors: `into[r][i]`, on card
    /// `r`, takes the other card's `sent[1 - r][i]`, of its shape and element.
    pub fn exchange_many_into(
        &mut self,
        sent: [&[&DramTensor]; 2],
        into: [&[&DramTensor]; 2],
    ) -> Result<()> {
        let mut lists: [Vec<Entry>; 2] = Default::default();
        for r in 0..2 {
            let (ts, os) = (sent[1 - r], into[r]);
            if ts.len() != os.len() {
                return Err(MeshError::Refused(format!(
                    "card {r} has {} destinations for the other card's {} tensors",
                    os.len(),
                    ts.len()
                )));
            }
            for (i, (t, o)) in ts.iter().zip(os).enumerate() {
                if (t.rows, t.cols, t.elem) != (o.rows, o.cols, o.elem) {
                    return Err(MeshError::Refused(format!(
                        "card {r}'s destination {i} is [{}, {}] {:?}, the other card sends [{}, {}] {:?}",
                        o.rows, o.cols, o.elem, t.rows, t.cols, t.elem
                    )));
                }
            }
            let pairs: Vec<(&DramTensor, &DramTensor)> =
                ts.iter().copied().zip(os.iter().copied()).collect();
            lists[1 - r] = transfers_many(&pairs, self.cards[r].words);
        }
        for (r, os) in into.iter().enumerate() {
            for o in *os {
                self.cards[r].session.drop_twin(o).map_err(on(r))?;
            }
        }
        let descs = [0, 1].map(|c| exchange_desc("mesh exchange", sent[c], into[c]));
        // Folded exchanges are one op at the fold's end: none says yet where the other card is.
        let both = self.fold.is_none() && lists.iter().all(|l| !l.is_empty());
        self.run_exchange(&lists, descs)?;
        for (c, sent) in sent.iter().enumerate() {
            let session = &mut self.cards[c].session;
            session.note_exchange(sent, both).map_err(on(c))?;
        }
        for r in 0..2 {
            for (t, o) in sent[1 - r].iter().zip(into[r]) {
                o.set_pad(t.pad());
            }
        }
        self.captured(lists, [0, 1].map(|c| slot_bytes(sent[c].iter().copied())));
        Ok(())
    }

    /// An exchange's transfers kept by an open capture, with its record ([`meter`]).
    fn captured(&mut self, lists: [Vec<Entry>; 2], tensor_bytes: [u64; 2]) {
        let label = self.cards[0].session.op_label();
        if let Some(c) = self.capture.as_mut() {
            c.exchanges
                .push(ExchangeRecord::of(label, &lists, tensor_bytes));
            for (to, from) in c.lists.iter_mut().zip(lists) {
                to.extend(from);
            }
        }
    }

    /// Load each sender's list (once it is idle) and enqueue each card's
    /// ring-and-wait op for `lists` (card `s`'s sends in `lists[s]`), card
    /// `c`'s op described by `descs[c]`.
    fn run_exchange(&mut self, lists: &[Vec<Entry>; 2], descs: [OpDesc; 2]) -> Result<()> {
        self.usable()?;
        // A planned capture whose plan stopped queues no op more (`Session::plan_stopped`), and
        // its end refuses it: its card would never ring, the other card's transfers would wait
        // out their deadline, and the other card's op would wait for arrivals that never come. So
        // neither card exchanges, nothing loaded and nothing rung, where either card's plan has
        // stopped or would stop at this exchange's op (asked before anything is loaded).
        if self.fold.is_none() {
            let mut takes = true;
            for c in 0..2 {
                let (k_out, k_in) = (lists[c].len() as u32, lists[1 - c].len() as u32);
                let entries = exchange_entries(self.cards[c].words, k_out, k_in);
                if !entries.is_empty() {
                    let steps = vec![Step::List {
                        what: "mesh exchange",
                        entries,
                    }];
                    takes &= self.cards[c].session.plan_takes_signal(steps);
                }
            }
            if !takes
                || self
                    .cards
                    .iter()
                    .any(|c| c.session.plan_stopped().is_some())
            {
                return Ok(());
            }
        }
        if let Some(c) = self.capture.as_ref() {
            // A trace's list that the region does not hold whole is streamed at its replay
            // ([`Mesh::replay`]); only an entry no ring holds is refused, and the probe's room.
            let most = RingShape::with_slots(2).map_or(0, |r| r.pieces);
            for (s, (held, new)) in c.lists.iter().zip(lists).enumerate() {
                if let Some(n) = new.iter().map(|e| list_size(std::iter::once(e)).1).max() {
                    if n > most {
                        return Err(MeshError::Refused(format!(
                            "card {s}'s exchange has a transfer of {n} pieces, more than a \
                             streamed sender list's ring holds ({most})"
                        )));
                    }
                }
                let (entries, pieces) = list_size(held.iter().chain(new));
                let probe = PROBE_LIST_PIECES.load(std::sync::atomic::Ordering::Relaxed);
                if pieces > probe {
                    return Err(MeshError::Refused(format!(
                        "a mesh trace's exchanges outgrow one loaded list (the probe's {probe} \
                         pieces): card {s}'s sender would hold {entries} entries and {pieces} \
                         pieces at the capture's exchange {}",
                        c.exchanges.len() + 1,
                    )));
                }
            }
        }
        if let Some(f) = self.fold.as_mut() {
            for (c, desc) in descs.into_iter().enumerate() {
                let (k_out, k_in) = (lists[c].len() as u32, lists[1 - c].len() as u32);
                f.lists[c].extend_from_slice(&lists[c]);
                let words = self.cards[c].words;
                f.entries[c].extend(exchange_entries(words, k_out, k_in));
                f.k_out[c] += k_out;
                f.descs[c] = Some(match f.descs[c].take() {
                    Some(d) => d.join(desc),
                    None => desc,
                });
            }
            return Ok(());
        }
        for (s, list) in lists.iter().enumerate() {
            if !list.is_empty() {
                self.load(s, list)?;
            }
        }
        let mut descs = descs.map(Some);
        self.on_both(|m, c| {
            let (k_out, k_in) = (lists[c].len() as u32, lists[1 - c].len() as u32);
            let desc = descs[c].take().expect("each card's op once");
            m.ring_and_wait(c, k_out, k_in, desc)
        })
    }

    /// Run `f` for card 0, then card 1, with any sync either card's session
    /// would make at once (the profile mode, batching off) held until both
    /// have issued: each card's half of an exchange waits for the other
    /// card's data, so a card that synced before the other issued would wait
    /// out its deadline (`Session::defer_sync`).
    fn on_both(&mut self, mut f: impl FnMut(&mut Self, usize) -> Result<()>) -> Result<()> {
        for c in &mut self.cards {
            c.session.defer_sync(true);
        }
        let mut issued = Ok(());
        self.last_issue = [None; 2];
        for c in 0..2 {
            issued = f(self, c);
            self.last_issue[c] = Some((std::time::Instant::now(), issued.is_ok()));
            if issued.is_err() {
                break;
            }
        }
        let mut finished = Ok(());
        for (i, c) in self.cards.iter_mut().enumerate() {
            c.session.defer_sync(false);
            if let Err(e) = c.session.finish_deferred() {
                if finished.is_ok() {
                    finished = Err(MeshError::Tensor { card: i, error: e });
                }
            }
        }
        issued.and(finished)
    }

    /// Both cards' side of the exchanges, for a failure's report: read on the failure path only.
    /// For each card, unit 0's last list queued and finished ([`Session::probe_unit_queue`]) and
    /// its [`BELL`] and [`ARRIVED`] words (the doorbell its ops ring for its sender, and the
    /// credits the other card's sender has given it), the count its ops rang, and its sender's
    /// `ISSUED` and error words; and whether the last [`Mesh::on_both`] issued each card's half,
    /// and the host time between the two. What tells a card that lags, a half never issued and a
    /// credit sent but lost apart.
    pub fn diagnose(&mut self) -> String {
        // Each piece printed as it is read, host facts first and each card read announced before it
        // is made, so a report cut short (a read the bus refuses) still names how far it got.
        let mut out = Vec::new();
        let mut say = |line: String| {
            eprintln!("mesh diagnosis: {line}");
            out.push(line);
        };
        say(match self.last_issue {
            [Some((t0, ok0)), Some((t1, ok1))] => format!(
                "the last exchange issued card 0's half {}, card 1's {}, {:.3} ms apart",
                if ok0 { "ok" } else { "FAILED" },
                if ok1 { "ok" } else { "FAILED" },
                t1.duration_since(t0).as_secs_f64() * 1e3
            ),
            [Some((_, ok0)), None] => format!(
                "the last exchange issued card 0's half {} and NOT card 1's",
                if ok0 { "ok" } else { "FAILED" }
            ),
            _ => "no exchange issued since the mesh opened".to_string(),
        });
        for (s, c) in self.cards.iter().enumerate() {
            let queued = c.session.probe_queued(0);
            let names: Vec<String> = queued
                .iter()
                .take(20)
                .map(|(n, w)| format!("{n} {w}"))
                .collect();
            say(format!(
                "card {s} (host's record): its ops rang {:#x}; unit 0's queued lists [{}]{}",
                c.rung,
                names.join(", "),
                if queued.len() > 20 { " ..." } else { "" }
            ));
            let units = c.session.probe_unfinished();
            say(format!(
                "card {s} (host's record): {} units with lists not seen finished: {}",
                units.len(),
                units.join("; ")
            ));
        }
        for s in 0..2 {
            let link = self.movers[s].link();
            let end = if s == 0 { link.a } else { link.b };
            let Card {
                session,
                window,
                words,
                ..
            } = &mut self.cards[s];
            if s == 1 {
                say("reading card 1's ARC telemetry (is card 1 on the bus?)".to_string());
                let alive = session
                    .device()
                    .chip_telemetry(window)
                    .map_or_else(|e| format!("refused: {e}"), |_| "read".to_string());
                say(format!("card 1's ARC telemetry: {alive}"));
            }
            say(format!("reading card {s}'s unit 0 queue"));
            let queue = session.probe_unit_queue(0);
            say(format!(
                "card {s}'s unit 0 lists queued/finished {}",
                queue.map_or("(mover not running)".to_string(), |(q, f)| format!(
                    "{q:#x}/{f:#x}"
                ))
            ));
            let d = session.device();
            let mut read = |at: NocCoord<Noc0>, a: u64| {
                d.read32(window, at, a)
                    .map_or_else(|_| "?".to_string(), |v| format!("{v:#x}"))
            };
            say(format!(
                "reading card {s}'s unit 0 credit words BELL and ARRIVED"
            ));
            let bell = read(*words, tt_isa::dm::credit_word(BELL) as u64);
            let arrived = read(*words, tt_isa::dm::credit_word(ARRIVED) as u64);
            say(format!("card {s}'s unit 0 BELL {bell}, ARRIVED {arrived}"));
            // The sender's own queue words in E1's L1, read as `settle_sender` reads them: reads
            // only, nothing of E0 or the firmware's own L1 is touched.
            say(format!(
                "reading card {s}'s sender (E1) ISSUED and error words"
            ));
            let issued = read(end.coord(), tt_isa::eth::mover::queue::ISSUED);
            let error = read(end.coord(), tt_isa::eth::mover::ERROR);
            say(format!("card {s}'s sender ISSUED {issued}, error {error}"));
        }
        // Every Ethernet end (link `l` carries card `l`'s sends, card 0 at each link's `a` end):
        // its mover's words and its TT-link receive state, reads only.
        for l in 0..2 {
            for card in 0..2 {
                let tile = self.end_on(l, card);
                let role = if card == l { "sender" } else { "receiver" };
                let (x, y) = (tile.coord().x(), tile.coord().y());
                let Card {
                    session, window, ..
                } = &mut self.cards[card];
                let d = session.device();
                say(format!(
                    "reading link {l}'s {role} on card {card} (E1 at ({x}, {y}))"
                ));
                let state = Mover::state(d, window, tile)
                    .map_or_else(|e| format!("refused: {e}"), |st| format!("{st:?}"));
                let seq = d
                    .eth_data_queue_seq(window, tile)
                    .map_or_else(|e| format!("not read ({e})"), |q| q.to_string());
                say(format!(
                    "link {l}'s {role} on card {card}: TT-link {seq}; mover {state}"
                ));
            }
        }
        out.join("; ")
    }

    fn load(&mut self, s: usize, list: &[Entry]) -> Result<()> {
        self.loaded[s] = None;
        self.settle_sender(s)?;
        let (c, m) = (&mut self.cards[s], &mut self.movers[s]);
        let issued = m.load_entries(
            c.session.device(),
            &c.window,
            dir(s),
            Doorbell::Tensix(c.words, tt_isa::dm::credit_word(BELL)),
            list,
            0,
        )?;
        if issued != c.rung {
            return Err(MeshError::Refused(format!(
                "card {s}'s sender has sent {issued} transfers, its ops rang {}",
                c.rung
            )));
        }
        Ok(())
    }

    /// Card `c`'s op: ring its sender by `k_out`, wait for `k_in` arrivals and
    /// take them back off the count; `desc` names the tensors exchanged.
    fn ring_and_wait(&mut self, c: usize, k_out: u32, k_in: u32, desc: OpDesc) -> Result<()> {
        let card = &mut self.cards[c];
        let entries = exchange_entries(card.words, k_out, k_in);
        if entries.is_empty() {
            return Ok(());
        }
        signal_op(&mut card.session, "mesh exchange", entries, desc).map_err(on(c))?;
        card.rung = card.rung.wrapping_add(k_out);
        Ok(())
    }

    /// Fold the exchanges until [`Mesh::fold_end`] into one op a card
    /// (`docs/guide/multi-card.md`): each exchange's
    /// transfers and entries are kept, in order, and `fold_end` loads each
    /// sender's list once and submits one list a card with every exchange's
    /// entries -- no op and no barrier an exchange. Exchange `i + 1`'s ring
    /// follows exchange `i`'s wait on each card, so a chain keeps its order;
    /// only unit 0 waits, so the ops between folded exchanges must not be
    /// enqueued meanwhile (a probe of the exchange path's floor, not an API).
    #[doc(hidden)]
    pub fn fold_begin(&mut self) -> Result<()> {
        if self.fold.is_some() {
            return Err(MeshError::Refused("already folding".into()));
        }
        self.fold = Some(Fold::default());
        Ok(())
    }

    /// See [`Mesh::fold_begin`].
    #[doc(hidden)]
    pub fn fold_end(&mut self) -> Result<()> {
        let f = self
            .fold
            .take()
            .ok_or_else(|| MeshError::Refused("not folding".into()))?;
        for (s, list) in f.lists.iter().enumerate() {
            if !list.is_empty() {
                self.load(s, list)?;
            }
        }
        let mut descs = f.descs.clone();
        self.on_both(|m, c| {
            if f.entries[c].is_empty() {
                return Ok(());
            }
            let desc = descs[c]
                .take()
                .unwrap_or_else(|| OpDesc::new("mesh exchanges, folded", [], []).moved_by("E1"));
            let card = &mut m.cards[c];
            signal_op(
                &mut card.session,
                "mesh exchanges, folded",
                f.entries[c].clone(),
                desc,
            )
            .map_err(on(c))?;
            card.rung = card.rung.wrapping_add(f.k_out[c]);
            Ok(())
        })
    }

    /// Open a capture on both cards: the ops and exchanges until
    /// [`Mesh::end_trace`] run now and are recorded.
    pub fn begin_trace(&mut self) -> Result<()> {
        if self.capture.is_some() {
            return Err(MeshError::Refused("a mesh capture is open".into()));
        }
        for (c, card) in self.cards.iter_mut().enumerate() {
            card.session.begin_trace().map_err(on(c))?;
        }
        self.capture = Some(Captured::default());
        Ok(())
    }

    /// [`Mesh::begin_trace`] as a residency plan pass on each card (`Session::begin_trace_planning`):
    /// each card plans its own capture, the tensors its exchanges send and receive kept in GDDR
    /// (the E1s read and write them there: `crate::residency::Graph`). Where a card makes a plan,
    /// its half of the trace is not stored and the mesh trace can only be released.
    pub fn begin_trace_planning(&mut self) -> Result<()> {
        self.begin_each(|s| s.begin_trace_planning().map(|()| true))
            .map(|_| ())
    }

    /// Whether either card's last plan pass made a plan ([`Session::has_pending_plan`]).
    pub fn has_pending_plan(&self) -> bool {
        self.cards.iter().any(|c| c.session.has_pending_plan())
    }

    /// A capture applying each card's last plan ([`Session::begin_trace_planned_as`], kept under
    /// `key`); a card without one captures plainly. `false`, beginning nothing, if neither has one.
    pub fn begin_trace_planned(&mut self, key: u64) -> Result<bool> {
        if !self.has_pending_plan() {
            return Ok(false);
        }
        self.begin_each(|s| s.begin_trace_planned_as(key))
    }

    /// [`Session::keep_plan_as`] on each card, each its own half's plan.
    pub fn keep_plan_as(&mut self, key: u64, name: &str) {
        for (c, card) in self.cards.iter_mut().enumerate() {
            card.session.keep_plan_as(key, &format!("{name}, card {c}"));
        }
    }

    /// Whether [`Mesh::begin_trace_cached`] would apply a plan: a card keeps one under `key`, and
    /// each that does not is known to plan nothing. One card's file of an earlier process lost, the
    /// other's is not used either: both plan again.
    pub fn has_plan(&mut self, key: u64) -> bool {
        // Every card asked: each reads its own.
        let has: Vec<bool> = (self.cards.iter_mut())
            .map(|c| c.session.has_plan(key))
            .collect();
        let lost = (self.cards.iter().zip(&has)).any(|(c, &h)| !h && !c.session.plans_nothing(key));
        if lost {
            for c in &mut self.cards {
                c.session.drop_plan(key);
            }
        }
        !lost && has.contains(&true)
    }

    /// A capture applying each card's plan kept under `key` ([`Session::begin_trace_cached`]); a
    /// card without one captures plainly. `false`, beginning nothing, if neither keeps one.
    pub fn begin_trace_cached(&mut self, key: u64) -> Result<bool> {
        if !self.has_plan(key) {
            return Ok(false);
        }
        self.begin_each(|s| s.begin_trace_cached(key))
    }

    /// Open a capture on each card by `begin` (`true`: begun), or plainly where it begins nothing;
    /// `true` if any card's `begin` began. A card that fails ends what the others began.
    fn begin_each(
        &mut self,
        begin: impl Fn(&mut Session<T>) -> std::result::Result<bool, TensorError>,
    ) -> Result<bool> {
        if self.capture.is_some() {
            return Err(MeshError::Refused("a mesh capture is open".into()));
        }
        let mut any = false;
        for c in 0..self.cards.len() {
            let session = &mut self.cards[c].session;
            let begun = begin(session).and_then(|b| match b {
                true => Ok(true),
                false => session.begin_trace().map(|()| false),
            });
            match begun {
                Ok(b) => any |= b,
                Err(e) => {
                    for card in &mut self.cards[..c] {
                        if let Ok(t) = card.session.end_trace() {
                            let _ = card.session.release_trace(t);
                        }
                    }
                    return Err(on(c)(e));
                }
            }
        }
        self.capture = Some(Captured::default());
        Ok(any)
    }
}

impl<T: Transport> Mesh<T>
where
    Session<T>: Send,
{
    /// Close the capture: each card's end of trace (its barrier analysis, pruning and store) on
    /// its own thread at once ([`Mesh::each_card`]), as a replay is issued. Each touches only its
    /// card's session; the two halves are the same size, so one after the other half the time
    /// was serial for nothing (two-card Qwen4: ~98 s of a 389-s build). A
    /// card that fails gives back the other's trace.
    pub fn end_trace(&mut self) -> Result<MeshTrace> {
        let captured = self
            .capture
            .take()
            .ok_or_else(|| MeshError::Refused("no mesh capture is open".into()))?;
        let ended = self.each_card(|_, s| s.end_trace());
        let traces = match ended {
            [Ok(a), Ok(b)] => [a, b],
            [a, b] => {
                let mut first = None;
                for (c, r) in [a, b].into_iter().enumerate() {
                    match r {
                        Ok(t) => {
                            let _ = self.cards[c].session.release_trace(t);
                        }
                        Err(e) => {
                            first.get_or_insert(on(c)(e));
                        }
                    }
                }
                return Err(first.expect("a card failed"));
            }
        };
        let id = self.next_trace;
        self.next_trace += 1;
        // What each sender's loaded list holds against what its descriptors fit, in the startup
        // report: which trace a larger shape would push past `queue::fits`.
        let sizes = captured.lists.each_ref().map(|l| list_size(l.iter()));
        crate::startup::note(
            "mesh trace exchanges",
            std::time::Duration::ZERO,
            format!(
                "mesh trace {id}: {} exchanges; card 0's sender {} entries, {} pieces ({} B), \
                 card 1's {} entries, {} pieces ({} B), of {} B (a list past it is streamed)",
                captured.exchanges.len(),
                sizes[0].0,
                sizes[0].1,
                list_bytes(sizes[0]),
                sizes[1].0,
                sizes[1].1,
                list_bytes(sizes[1]),
                tt_isa::eth::mover::queue::DESCRIPTORS_END - tt_isa::eth::mover::queue::LIST,
            ),
        );
        Ok(MeshTrace {
            traces,
            captured,
            id,
        })
    }

    /// Run a mesh trace again: both cards' traces replayed, each sender's list
    /// holding the capture's transfers. The replayed ops ring and wait for
    /// the same counts the capture's did.
    ///
    /// **A sender's list is loaded once a trace, not once a replay.** It is
    /// loaded (once its sender is idle) only when it holds something else: a
    /// list holding exactly one replay's transfers, loaded with its first
    /// entry at the sender's next transfer (`queue::BASE`), lines up with
    /// every later replay of the same trace, each of which sends all of it.
    /// Rewriting it every replay cost the host ~95 ns a word over the BAR
    /// before either card started (run `1795968174`: ~24 us of a 39.3-us
    /// exchange at `[1, 512]`, ~0.76 ms of MNIST's data-parallel step).
    /// The sender is still settled first (its last replay's sources read).
    ///
    /// **A list the region does not hold whole is streamed** (`link::QueueStream`;
    /// `tt_isa::eth::mover::queue::fits`): a long prefill chunk's exchanges (two-card
    /// Inkling at 512 rows, ~90 KB of entries and pieces against 48 KB). Its first window is
    /// written before the cards start; while they run, the host reads each sender's
    /// `ISSUED`, rewrites the slots and pieces E1 has sent with the next entries, fences them
    /// and advances `LIMIT` (the hazard rule is `link::stream`'s). This replay then returns
    /// only once every entry is written, the host polling meanwhile. A refill that fails, or
    /// a stall ([`STREAM_STALL`]), fails the replay ([`MeshError::Stream`]) and cancels both
    /// cards' exchange waits ([`STREAM_ABORT`]). [`Mesh::stream_stats`] says how near each E1
    /// came to its bound.
    ///
    /// **Both cards' replays are issued at once** ([`Mesh::each_card`]): a
    /// replay's start is a few uncached writes a unit (~1.8 us; 120 units a
    /// card), so issued one card after the other, card 1 started ~0.22 ms
    /// after card 0 and every exchange waited for it (the data-parallel
    /// lane's meter, MNIST's 0.435-ms replay issue).
    pub fn replay(&mut self, t: &MeshTrace) -> Result<()> {
        self.usable()?;
        let mut streams: [Option<QueueStream>; 2] = [None, None];
        for s in 0..2 {
            let list = &t.captured.lists[s];
            if list.is_empty() {
                continue;
            }
            let (entries, pieces) = list_size(list.iter());
            let probe = PROBE_STREAM_SLOTS.load(std::sync::atomic::Ordering::Relaxed);
            if probe == 0 && tt_isa::eth::mover::queue::fits(entries, pieces) {
                if self.loaded[s] == Some(t.id) {
                    self.settle_sender(s)?;
                } else {
                    self.load(s, list)?;
                    self.loaded[s] = Some(t.id);
                }
            } else {
                streams[s] = Some(self.stream_start(s, list, probe)?);
            }
        }
        for c in &mut self.cards {
            c.session.defer_sync(true);
        }
        let traces = t.traces;
        let issued = self.each_card(|c, s| s.replay(traces[c]));
        // Refilled while both cards run, before any sync a card's session deferred: a sync
        // would wait for exchanges whose transfers are not yet written.
        let all_issued = issued.iter().all(|r| r.is_ok());
        let streamed = match all_issued {
            true => self.stream(&mut streams),
            false => Err(MeshError::Refused(
                "a card's replay was not issued: its streamed sender list stopped".into(),
            )),
        };
        let streamed = match streamed {
            Err(e) if streams.iter().any(Option::is_some) => {
                self.abort_exchanges();
                self.stopped = Some(e.to_string());
                Err(e)
            }
            _ => Ok(()),
        };
        for (s, st) in streams.iter().enumerate() {
            if let Some(st) = st {
                self.streamed[s] = Some(st.stats());
            }
        }
        let mut first = Ok(());
        for (c, (card, r)) in self.cards.iter_mut().zip(issued).enumerate() {
            card.session.defer_sync(false);
            let finished = card.session.finish_deferred();
            if first.is_ok() {
                first = r.and(finished).map_err(on(c));
            }
            let sent = t.captured.lists[c].len() as u32;
            card.rung = card.rung.wrapping_add(sent);
        }
        // A card whose replay was not issued says why; otherwise a failed stream does.
        match all_issued {
            true => streamed.and(first),
            false => first.and(streamed),
        }
    }

    /// What each sender's stream saw in the last replay that streamed its list: how near E1
    /// came to its bound (`min_ahead`) and how long it waited there (`stalled`). `None` for a
    /// sender whose lists were all loaded whole.
    pub fn stream_stats(&self) -> [Option<StreamStats>; 2] {
        self.streamed
    }

    /// Start streaming card `s`'s sends through its sender's ring (`link::QueueStream`): the
    /// sender settled, every entry checked, the first window written. `probe`: a ring of that
    /// many slots ([`probe_stream`]), 0 the list's own ([`RingShape::for_list`]).
    fn stream_start(&mut self, s: usize, list: &[Entry], probe: u32) -> Result<QueueStream> {
        self.loaded[s] = None;
        self.settle_sender(s)?;
        let (c, m) = (&mut self.cards[s], &mut self.movers[s]);
        let encoded = m.encode(list)?;
        let ring = match probe {
            0 => RingShape::for_list(&encoded),
            n => RingShape::with_slots(n),
        }
        .ok_or_else(|| {
            MeshError::Refused(format!("card {s}'s sender list has an entry no ring holds"))
        })?;
        let mut st = m.stream_start(
            c.session.device(),
            &c.window,
            dir(s),
            Doorbell::Tensix(c.words, tt_isa::dm::credit_word(BELL)),
            encoded,
            ring,
        )?;
        if st.base() != c.rung {
            return Err(MeshError::Refused(format!(
                "card {s}'s sender has sent {} transfers, its ops rang {}",
                st.base(),
                c.rung
            )));
        }
        st.set_fault(
            match PROBE_STREAM_FAULT.load(std::sync::atomic::Ordering::Relaxed) {
                1 => Some(StreamFault::LimitEarly),
                2 => Some(StreamFault::SlotEarly),
                3 => Some(StreamFault::NoAdvance),
                _ => None,
            },
        );
        Ok(st)
    }

    /// Refill each stream as its sender sends, until every entry is written: E1 sends the rest
    /// with no host. Fails, naming the card, on a refill's error or a stall: no stream's
    /// sender has sent anything for [`STREAM_STALL`] (on the simulator, that many polls' cycles).
    fn stream(&mut self, streams: &mut [Option<QueueStream>; 2]) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        let simulated = self
            .cards
            .iter_mut()
            .any(|c| c.session.device().transport().is_simulated());
        let delay = PROBE_STREAM_DELAY.load(Relaxed);
        let mut quiet = std::time::Instant::now();
        let mut quiet_ticks = 0u64;
        loop {
            let mut pending = None;
            let mut moved = false;
            for (s, st) in streams.iter_mut().enumerate() {
                let Some(st) = st.as_mut().filter(|st| !st.written_all()) else {
                    continue;
                };
                pending.get_or_insert(s);
                let (c, m) = (&mut self.cards[s], &self.movers[s]);
                let before = st.sent();
                m.stream_refill(c.session.device(), &c.window, st)
                    .map_err(|e| MeshError::Stream {
                        card: s,
                        why: e.to_string(),
                    })?;
                moved |= st.sent() != before;
            }
            let Some(s) = pending else {
                return Ok(());
            };
            if moved {
                quiet = std::time::Instant::now();
                quiet_ticks = 0;
            }
            let stalled = match simulated {
                true => quiet_ticks > STREAM_STALL_TICKS,
                false => quiet.elapsed() > STREAM_STALL,
            };
            if stalled {
                let st = streams[s].as_ref().expect("pending");
                let (c, m) = (&mut self.cards[s], &self.movers[s]);
                let end = m.link();
                let end = if s == 0 { end.a } else { end.b };
                let code = c
                    .session
                    .device()
                    .read32(&c.window, end.coord(), tt_isa::eth::mover::ERROR)
                    .map_err(LinkError::from)?;
                if std::env::var("TT_STALL_DUMP").is_ok_and(|v| v == "1") {
                    self.dump_ends();
                }
                return Err(MeshError::Stream {
                    card: s,
                    why: format!(
                        "its sender sent nothing for {} with {} of {} transfers written and {} \
                         sent (E1's error code {code})",
                        match simulated {
                            true => format!("{STREAM_STALL_TICKS} cycles"),
                            false => format!("{STREAM_STALL:?}"),
                        },
                        st.written(),
                        st.len(),
                        st.sent(),
                    ),
                });
            }
            if simulated {
                let ticks = tt_device::core_control::CYCLES_PER_POLL + delay;
                self.cards[0].session.device().tick(ticks);
                quiet_ticks += u64::from(ticks);
            } else if delay != 0 {
                std::thread::sleep(std::time::Duration::from_micros(u64::from(delay)));
            }
        }
    }

    /// Each card's sending Ethernet tile's NoC #1 interface, on stderr (`TT_STALL_DUMP=1`): what E1
    /// had asked of the network when its exchange stalled.
    fn dump_ends(&mut self) {
        for (s, c) in self.cards.iter_mut().enumerate() {
            for (l, m) in self.movers.iter().enumerate() {
                let end = if s == 0 { m.link().a } else { m.link().b };
                let state = Mover::niu1(c.session.device(), &c.window, end);
                eprintln!("card {s}, link {l}'s end, NoC #1: {state:x?}");
            }
        }
    }

    /// Cancel both cards' exchange waits ([`STREAM_ABORT`]): each card's exchange op waits on
    /// its unit 0's [`ARRIVED`] word, and every credit poll reads that tile's abort word.
    fn abort_exchanges(&mut self) {
        for c in &mut self.cards {
            let _ = crate::channel::cancel(c.session.device(), &c.window, c.words, STREAM_ABORT);
        }
    }

    /// [`Mesh::replay`] once with every E1's trace ring on ([`meter`]): both cards idle and
    /// both senders settled before and after, each sender's `SENT` read on either side, and
    /// the rings taken (a filled ring as its prefix). On the simulator, which does not model
    /// E1's counter, no ring is recorded: the records and the numbering alone. Slower than a
    /// replay (the host reads every ring): a meter, not a timing.
    pub fn replay_metered(&mut self, t: &MeshTrace) -> Result<MeteredReplay> {
        let simulated = self
            .cards
            .iter_mut()
            .any(|c| c.session.device().transport().is_simulated());
        self.sync()?;
        let before = self.senders_sent()?;
        if !simulated {
            self.set_e1_trace(true)?;
        }
        let replayed = self.replay(t).and_then(|()| self.sync());
        let rings = match simulated {
            true => None,
            false => {
                let taken = self.take_e1_trace_prefixes();
                let off = self.set_e1_trace(false);
                let taken = taken?;
                off?;
                Some(taken)
            }
        };
        replayed?;
        let after = self.senders_sent()?;
        let (rings, filled) = match rings {
            Some((r, f)) => (Some(r), f),
            None => (None, Default::default()),
        };
        Ok(MeteredReplay {
            exchanges: t.exchanges().to_vec(),
            first_seq: before.map(|n| n.wrapping_add(1)),
            sent: [0, 1].map(|s| after[s].wrapping_sub(before[s])),
            rings,
            filled,
        })
    }

    /// `f` on both cards' sessions at once, card 0's on this thread and card
    /// 1's on the mesh's own second thread (started once, kept), where the
    /// transports allow it (silicon: two devices, each its own file); one
    /// after the other, card 0 first, on a simulator (ttsim is one
    /// process-wide library and is not reentrant). Each card's result, in
    /// card order; a panic in either half is raised here once both ended.
    /// For the host's per-card work around a replay that need not wait for
    /// the other card: its start, a trace's inputs written, its outputs read.
    pub fn each_card<R: Send>(&mut self, f: impl Fn(usize, &mut Session<T>) -> R + Sync) -> [R; 2] {
        let simulated = self
            .cards
            .iter_mut()
            .any(|c| c.session.device().transport().is_simulated());
        let [c0, c1] = &mut self.cards;
        if simulated {
            let r0 = f(0, &mut c0.session);
            return [r0, f(1, &mut c1.session)];
        }
        let worker = self.worker.get_or_insert_with(Worker::spawn);
        worker.both(&mut c0.session, &mut c1.session, &f)
    }
}

impl MeshTrace {
    /// Each card's session trace: `[card 0's, card 1's]`.
    pub fn traces(&self) -> [TraceId; 2] {
        self.traces
    }

    /// The capture's exchanges, in order, each with what its senders send ([`meter`]).
    pub fn exchanges(&self) -> &[ExchangeRecord] {
        &self.captured.exchanges
    }
}

impl<T: Transport> Mesh<T> {
    /// The Ethernet tiles the exchanges go over: a snapshot is of a mesh joined as this one.
    pub fn joined(&self) -> String {
        let links = self.movers.each_ref().map(Mover::link);
        format!("{links:?}")
    }

    /// `t` as [`Mesh::read_trace`] reads it, for a snapshot of both cards
    /// (`Session::take_snapshot_beside`): which trace each card's is, and what its senders send.
    /// Refused where a transfer is not what a capture makes ([`pack`]).
    pub fn write_trace(&self, t: &MeshTrace, w: &mut Writer) -> Result<()> {
        t.traces.iter().for_each(|id| w.u64(id.raw()));
        for (s, list) in t.captured.lists.iter().enumerate() {
            w.len(list.len());
            for e in list {
                let made = match e {
                    Entry::Pieces { pieces, signal } => {
                        (*signal == arrived_at(self.cards[1 - s].words)).then_some(pieces)
                    }
                    Entry::One(_) => None,
                };
                let ranges = made.and_then(|pieces| {
                    let ranges = pieces.iter().map(|p| match (p.src, p.dst) {
                        (Source::Dram(from), Dest::Dram(to)) => Some((from, to)),
                        _ => None,
                    });
                    ranges.collect::<Option<Vec<_>>>()
                });
                let ranges = ranges.ok_or_else(|| {
                    MeshError::Refused("a transfer a snapshot does not hold".into())
                })?;
                w.all(&ranges, |w, (from, to)| {
                    for r in [from, to] {
                        w.u64(r.channel().index().into());
                        w.u64(r.offset());
                    }
                    w.u64(from.len());
                });
            }
        }
        w.all(&t.captured.exchanges, |w, x| {
            w.text(&x.label);
            (x.transfers.iter().chain(&x.pieces)).for_each(|&n| w.u64(n.into()));
            (x.bytes.iter().chain(&x.tensor_bytes)).for_each(|&n| w.u64(n));
        });
        Ok(())
    }

    /// The trace [`Mesh::write_trace`] wrote, of a mesh [`Mesh::joined`] as this one, once each card has its
    /// half (`Session::put_read`). `None` where `r` is not whole.
    pub fn read_trace(&mut self, r: &mut Reader) -> Result<Option<MeshTrace>> {
        let mut channels = Vec::new();
        for (c, card) in self.cards.iter_mut().enumerate() {
            channels.push(card.session.dram_channels().map_err(on(c))?);
        }
        let words = [0, 1].map(|c| self.cards[c].words);
        let read = |r: &mut Reader| {
            let traces = [TraceId::from_raw(r.u64()?), TraceId::from_raw(r.u64()?)];
            let place = |r: &mut Reader, c: usize| {
                let (channel, at) = (r.u64()?, r.u64()?);
                let mut of = channels[c].iter();
                let channel = of.find(|k| u64::from(k.index()) == channel)?;
                Some((*channel, at))
            };
            let list = |r: &mut Reader, s: usize| {
                r.all(|r| {
                    let pieces = r.all(|r| {
                        let (from, to, len) = (place(r, s)?, place(r, 1 - s)?, r.u64()?);
                        Some(Piece {
                            src: Source::Dram(from.0.range(from.1, len)?),
                            dst: Dest::Dram(to.0.range(to.1, len)?),
                            len: len.try_into().ok()?,
                        })
                    })?;
                    let signal = arrived_at(words[1 - s]);
                    Some(Entry::Pieces { pieces, signal })
                })
            };
            let lists = [list(r, 0)?, list(r, 1)?];
            let exchanges = r.all(|r| {
                Some(ExchangeRecord {
                    label: r.text()?.into(),
                    transfers: [r.u32()?, r.u32()?],
                    pieces: [r.u32()?, r.u32()?],
                    bytes: [r.u64()?, r.u64()?],
                    tensor_bytes: [r.u64()?, r.u64()?],
                })
            })?;
            Some((traces, Captured { lists, exchanges }))
        };
        Ok(read(r).map(|(traces, captured)| {
            let id = self.next_trace;
            self.next_trace += 1;
            MeshTrace {
                traces,
                captured,
                id,
            }
        }))
    }

    /// Release a mesh trace's session traces.
    pub fn release(&mut self, t: MeshTrace) -> Result<()> {
        for l in &mut self.loaded {
            if *l == Some(t.id) {
                *l = None;
            }
        }
        for c in 0..2 {
            self.cards[c]
                .session
                .release_trace(t.traces[c])
                .map_err(on(c))?;
        }
        Ok(())
    }

    /// Hold card `r`'s receiving E1 in reset: nothing sent to card `r` lands
    /// (a negative control's broken link). The mesh cannot exchange again.
    #[doc(hidden)]
    pub fn park_receiver(&mut self, r: usize) -> Result<()> {
        let link = self.movers[1 - r].link();
        let end = if r == 0 { link.a } else { link.b };
        let c = &mut self.cards[r];
        c.session
            .device()
            .park_e1(&c.window, end)
            .map_err(LinkError::from)?;
        Ok(())
    }

    /// The exchange's op with no transfer, on each card
    /// (`docs/guide/multi-card.md`): the same three entries on unit 0,
    /// `CREDIT` [`ARRIVED`] by one, `WAIT_CREDIT` for it, `CREDIT` it back
    /// down, so the wait is met at once and no E1 is involved. A trace of
    /// these times the op and its barrier alone.
    #[doc(hidden)]
    pub fn null_exchange(&mut self) -> Result<()> {
        for (c, card) in self.cards.iter_mut().enumerate() {
            // Each card's op waits only for its own word.
            let (x, y) = (card.words.x() as u32, card.words.y() as u32);
            let arrived = tt_isa::dm::credit_word(ARRIVED);
            let entries = vec![
                [tt_isa::dm::op::CREDIT, x, y, arrived, 1, 0, 0, 0],
                [tt_isa::dm::op::WAIT_CREDIT, arrived, 1, 0, 0, 0, 0, 0],
                [
                    tt_isa::dm::op::CREDIT,
                    x,
                    y,
                    arrived,
                    1u32.wrapping_neg(),
                    0,
                    0,
                    0,
                ],
            ];
            signal_op(
                &mut card.session,
                "mesh exchange, no transfer",
                entries,
                OpDesc::new("mesh exchange, no transfer", [], []),
            )
            .map_err(on(c))?;
        }
        self.captured(Default::default(), [0, 0]);
        Ok(())
    }

    /// Start (`on`) or stop recording at every E1 of the mesh (`mover::TRACE`,
    /// each E1's own cycle counter). Only between exchanges: call
    /// [`Mesh::settle`] first. Silicon-only (ttsim does not model the counter).
    pub fn set_e1_trace(&mut self, on: bool) -> Result<()> {
        for s in 0..2 {
            let link = self.movers[s].link();
            for (card, end) in [(0usize, link.a), (1, link.b)] {
                let c = &mut self.cards[card];
                self.movers[s].set_trace(c.session.device(), &c.window, end, on)?;
            }
        }
        Ok(())
    }

    /// What every E1 recorded since [`Mesh::set_e1_trace`]: `[s][0]` card `s`'s
    /// sending end, `[s][1]` the other card's receiving end of the same link.
    pub fn take_e1_traces(&mut self) -> Result<[[Vec<crate::link::EthEvent>; 2]; 2]> {
        let mut out: [[Vec<crate::link::EthEvent>; 2]; 2] = Default::default();
        for s in 0..2 {
            let link = self.movers[s].link();
            for (card, end) in [(0usize, link.a), (1, link.b)] {
                let c = &mut self.cards[card];
                let t = self.movers[s].take_trace(c.session.device(), &c.window, end)?;
                out[s][usize::from(card != s)] = t;
            }
        }
        Ok(out)
    }

    /// [`Mesh::take_e1_traces`], a ring that filled returned as the prefix it holds, flagged
    /// (`[s][0]` card `s`'s sending end, `[s][1]` the receiving end).
    pub fn take_e1_trace_prefixes(&mut self) -> Result<(E1Rings, [[bool; 2]; 2])> {
        let mut out: E1Rings = Default::default();
        let mut filled = [[false; 2]; 2];
        for s in 0..2 {
            let link = self.movers[s].link();
            for (card, end) in [(0usize, link.a), (1, link.b)] {
                let c = &mut self.cards[card];
                let (t, full) =
                    self.movers[s].take_trace_prefix(c.session.device(), &c.window, end)?;
                out[s][usize::from(card != s)] = t;
                filled[s][usize::from(card != s)] = full;
            }
        }
        Ok((out, filled))
    }

    /// Each sender's `mover::SENT`: the number of its last transfer.
    fn senders_sent(&mut self) -> Result<[u32; 2]> {
        let mut out = [0; 2];
        for (s, sent) in out.iter_mut().enumerate() {
            let link = self.movers[s].link();
            let end = if s == 0 { link.a } else { link.b };
            let c = &mut self.cards[s];
            *sent = c
                .session
                .device()
                .read32(&c.window, end.coord(), tt_isa::eth::mover::SENT)
                .map_err(LinkError::from)?;
        }
        Ok(out)
    }

    /// Wait for both cards' ops and both senders.
    pub fn sync(&mut self) -> Result<()> {
        for (c, card) in self.cards.iter_mut().enumerate() {
            card.session.sync().map_err(on(c))?;
        }
        self.settle()
    }
}

/// [`transfers`] for several tensors at once: every pair's ranges, then one
/// packing into vectored entries.
fn transfers_many(pairs: &[(&DramTensor, &DramTensor)], words: NocCoord<Noc0>) -> Vec<Entry> {
    let mut ranges = Vec::new();
    for (t, o) in pairs {
        ranges.extend(slot_ranges(t, o));
    }
    pack(ranges, words)
}

/// The transfers that copy `t`'s tile slots into `o`'s: each slot merged into
/// an earlier range that it extends on both sides (interleaved tensors of one
/// layout: a channel's slots, one range), then
/// gathered as pieces into vectored entries of up to one transfer each, each
/// signalling the receiving card's [`ARRIVED`] word once.
fn transfers(t: &DramTensor, o: &DramTensor, words: NocCoord<Noc0>) -> Vec<Entry> {
    pack(slot_ranges(t, o), words)
}

/// The bytes of `tensors`' tile slots.
fn slot_bytes<'a>(tensors: impl IntoIterator<Item = &'a DramTensor>) -> u64 {
    tensors
        .into_iter()
        .map(|t| {
            let [rt, ct] = t.grid();
            (0..rt)
                .flat_map(|r| (0..ct).map(move |c| (r, c)))
                .map(|(r, c)| t.tile(r, c).len())
                .sum::<u64>()
        })
        .sum()
}

/// `t`'s slots and `o`'s, merged into ranges each slot extends on both sides
/// (of any length: [`pack`] cuts them to its transfers).
fn slot_ranges(
    t: &DramTensor,
    o: &DramTensor,
) -> Vec<(tt_isa::dram::DramRange, tt_isa::dram::DramRange)> {
    let mut ranges: Vec<(tt_isa::dram::DramRange, tt_isa::dram::DramRange)> = Vec::new();
    let [rt, ct] = t.grid();
    for r in 0..rt {
        for c in 0..ct {
            let (src, dst) = (t.tile(r, c), o.tile(r, c));
            if let Some((a, b)) = ranges.iter_mut().rev().find(|(a, b)| {
                a.channel() == src.channel()
                    && b.channel() == dst.channel()
                    && a.offset() + a.len() == src.offset()
                    && b.offset() + b.len() == dst.offset()
            }) {
                *a = a
                    .channel()
                    .range(a.offset(), a.len() + src.len())
                    .expect("adjacent source slots");
                *b = b
                    .channel()
                    .range(b.offset(), b.len() + dst.len())
                    .expect("adjacent destination slots");
            } else {
                ranges.push((src, dst));
            }
        }
    }
    ranges
}

/// A list's entries and the pieces its vectored entries name.
fn list_size<'a>(list: impl Iterator<Item = &'a Entry>) -> (u32, u32) {
    list.fold((0, 0), |(e, p), x| match x {
        Entry::One(_) => (e + 1, p),
        Entry::Pieces { pieces, .. } => (e + 1, p + pieces.len() as u32),
    })
}

/// The descriptor bytes a sender's list of `(entries, pieces)` takes ([`list_size`]).
fn list_bytes((entries, pieces): (u32, u32)) -> u64 {
    u64::from(entries) * tt_isa::eth::mover::queue::ENTRY_BYTES
        + u64::from(pieces) * tt_isa::eth::mover::queue::PIECE_BYTES
}

/// The most pieces a mesh trace's sender list may hold, for gates of a capture refused by its
/// exchanges ([`probe_list_pieces`]); `u32::MAX`: only the descriptors' room.
static PROBE_LIST_PIECES: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(u32::MAX);

/// A probe: refuse a capture's exchange once a sender's list would hold more than `max` pieces,
/// as the descriptors' room refuses it (`None`: the room alone). Process-wide; for gates of the
/// refusal's path on the simulator, whose captures are too small to meet the room.
#[doc(hidden)]
pub fn probe_list_pieces(max: Option<u32>) {
    PROBE_LIST_PIECES.store(
        max.unwrap_or(u32::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// A streamed replay fails when no stream's sender has sent anything for this long, its cards
/// running: longer than any op between two exchanges.
const STREAM_STALL: std::time::Duration = std::time::Duration::from_secs(10);
/// [`STREAM_STALL`] on the simulator, in cycles.
const STREAM_STALL_TICKS: u64 = 10_000_000;

/// A probe: stream every mesh trace's sender list through a ring of this many slots (0: only a
/// list the region does not hold whole, through its own ring).
static PROBE_STREAM_SLOTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// A probe: the streams' hazard-rule mutation (1 `LimitEarly`, 2 `SlotEarly`, 3 `NoAdvance`).
static PROBE_STREAM_FAULT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// A probe: a slower refill, this many more cycles between polls on the simulator (µs on a card).
static PROBE_STREAM_DELAY: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A probe: stream every mesh trace's sender lists through rings of `slots` slots (`None`: only
/// lists the region does not hold, through their own), with `fault` mutating the hazard rule and
/// `delay` more cycles between refills. Process-wide; for gates on the simulator, whose captures
/// are too small to outgrow the region.
#[doc(hidden)]
pub fn probe_stream(slots: Option<u32>, fault: Option<StreamFault>, delay: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    PROBE_STREAM_SLOTS.store(slots.unwrap_or(0), Relaxed);
    PROBE_STREAM_FAULT.store(
        match fault {
            None => 0,
            Some(StreamFault::LimitEarly) => 1,
            Some(StreamFault::SlotEarly) => 2,
            Some(StreamFault::NoAdvance) => 3,
        },
        Relaxed,
    );
    PROBE_STREAM_DELAY.store(delay, Relaxed);
}

/// The least a range is cut to fill the rest of a transfer: a shorter tail
/// starts the next transfer instead (a piece costs a descriptor and a request).
const CUT_MIN: u64 = 2048;

/// Ranges as pieces of vectored entries, each filled to one transfer
/// (`mover::MAX_LEN`, its data and its pieces), a range cut at a multiple of
/// 64 bytes where it does not fit whole; each entry signals the receiving
/// card's [`ARRIVED`] word once. Full transfers: fewer of them, each one fixed
/// cost, and pieces only where a range crosses one.
fn pack(
    ranges: Vec<(tt_isa::dram::DramRange, tt_isa::dram::DramRange)>,
    words: NocCoord<Noc0>,
) -> Vec<Entry> {
    use crate::link::vectored_bytes;
    let max = u64::from(tt_isa::eth::mover::MAX_LEN);
    let signal = arrived_at(words);
    let piece =
        |src: tt_isa::dram::DramRange, dst: tt_isa::dram::DramRange, at: u64, len: u64| Piece {
            src: Source::Dram(src.channel().range(src.offset() + at, len).expect("inside")),
            dst: Dest::Dram(dst.channel().range(dst.offset() + at, len).expect("inside")),
            len: len as u32,
        };
    let mut entries = Vec::new();
    let mut pieces: Vec<Piece> = Vec::new();
    for (src, dst) in ranges {
        let mut at = 0u64;
        while at < src.len() {
            let rest = src.len() - at;
            // The most of the rest this entry takes: all of it, or a cut.
            let room = max
                .saturating_sub(vectored_bytes(&pieces) + tt_isa::eth::mover::queue::PIECE_BYTES);
            let mut take = if rest <= room { rest } else { room / 64 * 64 };
            loop {
                pieces.push(piece(src, dst, at, take));
                let fits = vectored_bytes(&pieces) <= max;
                pieces.pop();
                if fits || take < 64 {
                    break;
                }
                take = (take - 64) / 64 * 64;
            }
            let fits = take > 0 && {
                pieces.push(piece(src, dst, at, take));
                let ok = vectored_bytes(&pieces) <= max;
                pieces.pop();
                ok
            };
            if fits && (take == rest || take >= CUT_MIN || pieces.is_empty()) {
                pieces.push(piece(src, dst, at, take));
                at += take;
                if take == rest {
                    continue;
                }
            }
            assert!(!pieces.is_empty(), "a piece always fits an empty transfer");
            entries.push(Entry::Pieces {
                pieces: std::mem::take(&mut pieces),
                signal,
            });
        }
    }
    if !pieces.is_empty() {
        entries.push(Entry::Pieces { pieces, signal });
    }
    entries
}

impl<T: Transport> Drop for Mesh<T> {
    /// Park every E1 the mesh started, before the sessions close: a queue
    /// left loaded would go on reading its doorbell over the NoC.
    fn drop(&mut self) {
        for m in &self.movers {
            let l = m.link();
            for (card, tile) in [(0, l.a), (1, l.b)] {
                let c = &mut self.cards[card];
                let _ = crate::link::park_quiesced(c.session.device(), &c.window, tile);
            }
        }
    }
}

/// A card's entries for one exchange: ring its sender by `k_out`, wait for
/// `k_in` arrivals and take them back off the count.
/// Submit a card's exchange op: `entries` on its first unit, which only ring and wait on the
/// card's credit words (fixed L1, `tt_isa::dm::credit_word`), never in `DATA`. Its record says
/// so (`crate::l1::note_planned`, `DATA.base`): a capture holding it can then be planned for L1
/// residency and keep a region (`Session::set_residency`), which an op of unknown layout refuses.
fn signal_op<T: Transport>(
    session: &mut Session<T>,
    what: &'static str,
    entries: Vec<[u32; 8]>,
    desc: OpDesc,
) -> std::result::Result<(), TensorError> {
    let none = tt_isa::l1::DATA.base;
    crate::l1::note_planned(crate::l1::Planned {
        top: none,
        need: none,
    });
    session.submit_jobs_on_first(vec![vec![Step::List { what, entries }]], desc)
}

fn exchange_entries(words: NocCoord<Noc0>, k_out: u32, k_in: u32) -> Vec<[u32; 8]> {
    let (x, y) = (words.x() as u32, words.y() as u32);
    let (bell, arrived) = (
        tt_isa::dm::credit_word(BELL),
        tt_isa::dm::credit_word(ARRIVED),
    );
    let mut entries = Vec::new();
    if k_out > 0 {
        entries.push([tt_isa::dm::op::CREDIT, x, y, bell, k_out, 0, 0, 0]);
    }
    if k_in > 0 {
        entries.push([tt_isa::dm::op::WAIT_CREDIT, arrived, k_in, 0, 0, 0, 0, 0]);
        entries.push([
            tt_isa::dm::op::CREDIT,
            x,
            y,
            arrived,
            k_in.wrapping_neg(),
            0,
            0,
            0,
        ]);
    }
    entries
}

#[cfg(test)]
mod worker {
    use super::Worker;

    #[test]
    fn both_halves_run_at_once_on_one_kept_thread() {
        let w = Worker::spawn();
        let (mut a, mut b) = (vec![0u32], vec![0u32]);
        // Each half waits for the other: run one after the other, this
        // would never return.
        let meet = std::sync::Barrier::new(2);
        let ids = w.both(&mut a, &mut b, &|c, v: &mut Vec<u32>| {
            meet.wait();
            v.push(c as u32);
            std::thread::current().id()
        });
        assert_ne!(ids[0], ids[1]);
        assert_eq!((a, b), (vec![0, 0], vec![0, 1]));
        // The same thread every call.
        for _ in 0..1000 {
            let again = w.both(&mut 0u32, &mut 0u32, &|_, _| std::thread::current().id());
            assert_eq!(again[1], ids[1]);
        }
    }

    #[test]
    fn a_panic_in_either_half_is_raised_after_both_end() {
        let w = Worker::spawn();
        for bad in [0usize, 1] {
            let ended = std::sync::atomic::AtomicU32::new(0);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                w.both(&mut (), &mut (), &|c, _| {
                    if c == bad {
                        panic!("half {c}");
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    ended.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                })
            }));
            assert!(r.is_err(), "half {bad}'s panic");
            // The other half had finished before the panic left `both`.
            assert_eq!(ended.load(std::sync::atomic::Ordering::SeqCst), 1);
        }
        // The worker survives a panic in its half.
        assert_eq!(w.both(&mut 1u8, &mut 2u8, &|_, v| *v), [1, 2]);
    }
}

#[cfg(test)]
mod packing {
    use super::{list_size, pack, Entry, Source};
    use tt_isa::dram::{Dram, DramRange};
    use tt_isa::eth::mover::{queue, MAX_LEN};
    use tt_isa::noc::{Noc0, NocCoord};

    /// Each of the eight channels' run of `per` bytes, source and destination alike.
    fn runs(per: u64) -> Vec<(DramRange, DramRange)> {
        let dram = Dram::from_usable_mask(0xFF);
        dram.channels()
            .map(|c| {
                (
                    c.range(0x1000, per).unwrap(),
                    c.range(0x80_0000, per).unwrap(),
                )
            })
            .collect()
    }

    fn check(entries: &[Entry], want: &[(DramRange, DramRange)]) {
        // Every byte once, in order, each transfer within one.
        let mut got: Vec<(u8, u64, u64)> = Vec::new();
        for e in entries {
            let Entry::Pieces { pieces, .. } = e else {
                panic!("vectored entries only")
            };
            assert!(crate::link::vectored_bytes(pieces) <= u64::from(MAX_LEN));
            for p in pieces {
                let Source::Dram(r) = p.src else { panic!() };
                match got.last_mut() {
                    Some((c, at, len)) if *c == r.channel().index() && *at + *len == r.offset() => {
                        *len += r.len()
                    }
                    _ => got.push((r.channel().index(), r.offset(), r.len())),
                }
            }
        }
        let want: Vec<(u8, u64, u64)> = want
            .iter()
            .map(|(s, _)| (s.channel().index(), s.offset(), s.len()))
            .collect();
        assert_eq!(got, want);
    }

    #[test]
    fn transfers_are_filled_and_ranges_cut_only_across_them() {
        let words = NocCoord::<Noc0>::new(1, 2).unwrap();
        // A decode row's half of a gate|up product: 8 runs of 16 BF16 tiles (32 KiB).
        let small = runs(16 * 2048);
        let e = pack(small.clone(), words);
        check(&e, &small);
        assert_eq!(e.len(), 3, "256 KiB in three transfers");
        assert!(list_size(e.iter()).1 <= 8 + 2, "a cut a transfer at most");
        // The 1.7B's F32 logits half: 8 runs of 96 tiles (384 KiB), past one transfer each.
        let big = runs(96 * 4096);
        let e = pack(big.clone(), words);
        check(&e, &big);
        let (entries, pieces) = list_size(e.iter());
        assert_eq!(entries, 25, "3 MiB in 25 transfers of 128 KiB");
        assert!(pieces <= 8 + entries, "{pieces} pieces");
        // Each transfer but the last is nearly full.
        for x in &e[..e.len() - 1] {
            let Entry::Pieces { pieces, .. } = x else {
                panic!()
            };
            assert!(
                crate::link::vectored_bytes(pieces) + 2048 + queue::PIECE_BYTES
                    > u64::from(MAX_LEN)
            );
        }
    }
}
