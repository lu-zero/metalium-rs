//! Several cards as one mesh: a session on each card, on as many
//! tiles as the caller opened it with (every tile, for a model), joined by
//! card-to-card transfers the devices start themselves
//! (`docs/guide/multi-card.md`).
//!
//! **What joins the cards.** Two cards are neighbours; more are a ring
//! ([`RingTopology`]). Between neighbours is a lane each way, with its own
//! Ethernet link and E1 mover in queue mode ([`crate::link`], `tt_isa::eth::mover::queue`), so
//! each E1 only sends or only receives. An exchange ([`Mesh::move_into`]; on a
//! pair, [`Mesh::exchange`]) loads each sender's list with the
//! tiles of its card's tensor and the receiving card's slots for them, then
//! enqueues one op on each card: a list of three entries a neighbour, the
//! first neighbour's on unit 0, a second's on unit 1:
//!
//! 1. `CREDIT` the card's doorbell word by the number of transfers it sends: the
//!    op follows the producer's barrier, so its tensor is in GDDR; E1 reads the
//!    word over the NoC and sends;
//! 2. `WAIT_CREDIT` on the card's arrival word for the transfers it receives:
//!    the neighbour's E1 adds one by a NoC atomic after each transfer's data;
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
//! **Words.** A neighbour's unit holds its two words, credit words
//! [`BELL`] and [`ARRIVED`] (`tt_isa::dm::credit_word`), above the ones the
//! session's ops use (`tile_op::reuse`, 0-5).

use tt_device::{Transport, Window};
use tt_isa::noc::{Noc0, NocCoord};

use crate::link::{Link, LinkError, Mover};
use crate::session::Session;

mod diagnose;
mod error;
mod exchange;
mod lane;
pub mod meter;
mod proof;
mod ring;
mod stream;
mod trace;
mod transfers;
mod workers;

pub use error::{MeshError, Result};
use exchange::Fold;
pub use exchange::Move;
use lane::{dir, Lane};
pub use meter::{E1Rings, ExchangeRecord, ExchangeSpans, MeteredReplay, Stages};
pub use proof::{probe_link_proof, LinkProof, ProofFault, LINK_PROOF_BOUND, LINK_PROOF_BYTES};
pub use ring::RingTopology;
pub use stream::{probe_stream, STREAM_ABORT};
use trace::Captured;
pub use trace::{Begin, MeshTrace};
pub use transfers::probe_list_pieces;
use transfers::LINK_WINDOW;
use workers::{fan, Worker};

/// The credit word a card's sends to a neighbour are rung by, on that neighbour's unit.
pub const BELL: u32 = 6;
/// The credit word a neighbour's transfers are counted in, on that neighbour's unit.
pub const ARRIVED: u32 = 7;
const _: () = assert!(BELL > crate::tile_op::reuse::FREED_B[1]);
const _: () = assert!(ARRIVED > crate::tile_op::reuse::FREED_B[1]);
const _: () = assert!(BELL < tt_isa::dm::CREDIT_WORDS && ARRIVED < tt_isa::dm::CREDIT_WORDS);

struct Card<T: Transport> {
    session: Session<T>,
    window: Window,
    /// The cards it has lanes to and from, at most two, in the order of the lanes. Neighbour `p`'s
    /// [`BELL`] and [`ARRIVED`] are unit `p`'s.
    peers: Vec<usize>,
    /// Those units' tiles.
    words: Vec<NocCoord<Noc0>>,
}

impl<T: Transport> Card<T> {
    /// Which of its neighbours `peer` is.
    fn side(&self, peer: usize) -> usize {
        let at = self.peers.iter().position(|&p| p == peer);
        at.expect("a lane's cards are neighbours")
    }
}

/// Two neighbouring cards or a ring of more, a session on each, and a lane each way between
/// neighbours.
pub struct Mesh<T: Transport> {
    cards: Vec<Card<T>>,
    /// A pair's lane 0 is card 0's to card 1 and lane 1 card 1's to card 0; a ring's lanes `2 p`
    /// and `2 p + 1` are card `p`'s to the next card and back.
    lanes: Vec<Lane>,
    capture: Option<Captured>,
    /// Exchanges being folded into one op a card ([`Mesh::fold_begin`]).
    fold: Option<Fold>,
    /// The next [`MeshTrace`] number.
    next_trace: u64,
    /// Why the senders stopped, after a streamed replay failed
    /// ([`MeshError::Stopped`]): `None` while they are usable.
    stopped: Option<String>,
    /// The threads that run the cards' parts of [`Mesh::each_card`] past card
    /// 0's, one a card, started on its first use on silicon and kept for the
    /// mesh's life: a thread spawned a call cost ~0.07-0.1 ms (run `1795972743`).
    workers: Vec<Worker>,
    /// The last [`Mesh::on_every`]: when each card's part returned and whether it issued, for a
    /// failure's report ([`Mesh::diagnose`]). Host clock reads only; nothing on the cards.
    last_issue: Vec<Option<(std::time::Instant, bool)>>,
    /// What the bring-up proof carried on each link ([`Mesh::link_proofs`]).
    proofs: Vec<LinkProof>,
}

/// `v[i]` and `v[j]`, `i < j`.
fn two<X>(v: &mut [X], i: usize, j: usize) -> (&mut X, &mut X) {
    let (left, right) = v.split_at_mut(j);
    (&mut left[i], &mut right[0])
}

/// A pair's array.
fn pair<X>(v: Vec<X>) -> [X; 2] {
    let Ok(two) = v.try_into() else {
        unreachable!("a pair has two cards")
    };
    two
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
        let lanes = [(0, 1, links[0]), (1, 0, links[1])];
        Self::start(sessions.into(), &lanes, e1_image, niu)
    }

    /// Join `sessions`, two or more with GDDR enabled, as `topology` found their cards cabled:
    /// `e1_image` (the `eth_e1` mover) is started on both ends of a link each way between
    /// neighbours, and each card's mesh words are zeroed. A card of more than two needs two tiles.
    pub fn new_ring(
        sessions: Vec<Session<T>>,
        topology: &RingTopology,
        e1_image: &[u8],
    ) -> Result<Self> {
        if sessions.len() != topology.cards().len() {
            return Err(MeshError::Refused(format!(
                "{} sessions for a ring of {} cards",
                sessions.len(),
                topology.cards().len()
            )));
        }
        let lanes = topology.lanes();
        Self::start(sessions, &lanes, e1_image, tt_isa::noc::niu::Niu::Noc1)
    }

    /// `lanes`: from, to and the link, the lower-numbered card at its `a` end, no Ethernet tile on
    /// two.
    fn start(
        sessions: Vec<Session<T>>,
        lanes: &[(usize, usize, Link)],
        e1_image: &[u8],
        niu: tt_isa::noc::niu::Niu,
    ) -> Result<Self> {
        let n = sessions.len();
        let cards = sessions.into_iter().enumerate().map(|(c, mut session)| {
            let window = session
                .device()
                .alloc_window(tt_device::tlb::WindowKind::TwoMib)
                .map_err(LinkError::from)?;
            let mut peers = Vec::new();
            for &(from, to, _) in lanes {
                let peer = match c {
                    _ if c == from => to,
                    _ if c == to => from,
                    _ => continue,
                };
                if !peers.contains(&peer) {
                    peers.push(peer);
                }
            }
            debug_assert!(peers.len() <= 2, "a line's or a ring's card");
            let mut words = session.tiles();
            if words.len() < peers.len() {
                return Err(MeshError::Refused(format!(
                    "card {c} has {} neighbours, each with a tile of its own to count on, and \
                     computes on {}",
                    peers.len(),
                    words.len()
                )));
            }
            words.truncate(peers.len());
            Ok(Card {
                session,
                window,
                peers,
                words,
            })
        });
        // From here a failure drops the mesh, which parks every E1 it started.
        let mut mesh = Mesh {
            cards: cards.collect::<Result<Vec<_>>>()?,
            lanes: Vec::with_capacity(lanes.len()),
            capture: None,
            fold: None,
            next_trace: 0,
            stopped: None,
            workers: Vec::new(),
            last_issue: vec![None; n],
            proofs: Vec::new(),
        };
        for &(from, to, link) in lanes {
            let (a, b) = two(&mut mesh.cards, from.min(to), from.max(to));
            let mover = Mover::start_one_way(
                a.session.device(),
                &a.window,
                b.session.device(),
                &b.window,
                link,
                e1_image,
                niu,
                dir(from, to),
                LINK_WINDOW,
            )?;
            let words = |c: usize, peer| mesh.cards[c].words[mesh.cards[c].side(peer)];
            mesh.lanes.push(Lane {
                from,
                to,
                bell: words(from, to),
                arrived: words(to, from),
                mover,
                rung: 0,
                loaded: None,
                streamed: None,
                in_flight: Vec::new(),
            });
        }
        mesh.prove_links()?;
        for c in &mut mesh.cards {
            for (&tile, w) in (c.words.iter()).flat_map(|t| [(t, BELL), (t, ARRIVED)]) {
                c.session
                    .device()
                    .write_fenced(
                        &c.window,
                        tile,
                        u64::from(tt_isa::dm::credit_word(w)),
                        &[0; 16],
                    )
                    .map_err(LinkError::from)?;
            }
        }
        Ok(mesh)
    }

    /// How many cards it has.
    #[allow(clippy::len_without_is_empty)] // Never fewer than two.
    pub fn len(&self) -> usize {
        self.cards.len()
    }

    /// The cards that card `c` exchanges with directly.
    pub fn neighbours(&self, c: usize) -> &[usize] {
        &self.cards[c].peers
    }

    /// The lane from one card to another, if they are neighbours.
    fn lane(&self, from: usize, to: usize) -> Option<usize> {
        self.lanes.iter().position(|l| (l.from, l.to) == (from, to))
    }

    /// Card `i`'s session.
    pub fn card(&mut self, i: usize) -> &mut Session<T> {
        &mut self.cards[i].session
    }
}

impl<T: Transport> Mesh<T>
where
    Session<T>: Send,
{
    /// `f` on every card's session at once, card 0's on this thread and each
    /// other's on a thread of the mesh's own (started once, kept), where the
    /// transports allow it (silicon: each device its own file); one
    /// after the other, card 0 first, on a simulator (ttsim is one
    /// process-wide library and is not reentrant). Each card's result, in
    /// card order; a panic in any part is raised here once all ended.
    /// For the host's per-card work around a replay that need not wait for
    /// another card: its start, a trace's inputs written, its outputs read.
    pub fn each_card<R: Send>(&mut self, f: impl Fn(usize, &mut Session<T>) -> R + Sync) -> Vec<R> {
        let simulated = self
            .cards
            .iter_mut()
            .any(|c| c.session.device().transport().is_simulated());
        let sessions = self.cards.iter_mut().map(|c| &mut c.session);
        if simulated {
            return sessions.enumerate().map(|(c, s)| f(c, s)).collect();
        }
        let mut sessions: Vec<_> = sessions.collect();
        for c in self.workers.len() + 1..sessions.len() {
            self.workers.push(Worker::spawn(c));
        }
        fan(&self.workers, &mut sessions, &f)
    }

    /// [`Mesh::each_card`] on a pair: `[card 0's, card 1's]`.
    pub fn both_cards<R: Send>(
        &mut self,
        f: impl Fn(usize, &mut Session<T>) -> R + Sync,
    ) -> [R; 2] {
        assert_eq!(self.len(), 2, "a pair's two cards");
        pair(self.each_card(f))
    }
}

impl<T: Transport> Mesh<T> {
    /// The Ethernet tiles the exchanges go over: a snapshot is of a mesh joined as this one.
    pub fn joined(&self) -> String {
        let links: Vec<_> = self.lanes.iter().map(|l| l.mover.link()).collect();
        format!("{links:?}")
    }

    /// Wait for every card's ops and every sender.
    pub fn sync(&mut self) -> Result<()> {
        for c in 0..self.len() {
            if let Err(error) = self.cards[c].session.sync() {
                return Err(self.named(c, error));
            }
        }
        self.settle()
    }
}

impl<T: Transport> Drop for Mesh<T> {
    /// Park every E1 the mesh started, before the sessions close: a queue
    /// left loaded would go on reading its doorbell over the NoC.
    fn drop(&mut self) {
        for lane in &self.lanes {
            for card in lane.ends() {
                let tile = lane.end_on(card);
                let c = &mut self.cards[card];
                let _ = crate::link::park_quiesced(c.session.device(), &c.window, tile);
            }
        }
    }
}
