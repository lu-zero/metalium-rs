//! What opens a card's session for the card engines: the driver's ([`KmdOpener`], what the
//! registry and [`attach_with`](crate::attach_with) use), or another transport's.
//!
//! The engines ([`Topology::Single`](crate::Topology::Single)'s and
//! [`Topology::TensorParallel`](crate::Topology::TensorParallel)'s) are the same code over any
//! [`CardOpener`]: what differs is only how a card's `Session` comes up and how two cards find
//! their links. A development crate supplies its own -- `tt-dummy`'s card, which executes
//! nothing, builds a model's traces without one -- through [`factory_with`] and
//! [`set_default_engine`](crate::set_default_engine); nothing shipped names it.

use tt_kernels::link::Link;
use tt_kernels::mesh::{MeshError, RingTopology};
use tt_kernels::session::{Session, SessionError, TileChoice};

use crate::error::TtError;
use crate::mesh_group::mesh_err;
use crate::registry::{EngineFactory, TtConfig};
use crate::TtDevice;

/// How long a card's links have to come up after a reset.
const LINKS_UP: std::time::Duration = std::time::Duration::from_secs(10);

/// Opens card sessions for the card engines.
pub trait CardOpener: Clone + Send + Sync + 'static {
    type Transport: tt_device::Transport + Send + 'static;

    /// Card `card`'s session on `tiles`, brought up as `Session::open_card` brings a card up
    /// (GDDR not yet enabled).
    fn open(&self, card: u16, tiles: TileChoice) -> Result<Session<Self::Transport>, SessionError>;

    /// The two links between two cards' sessions, for tensor parallelism: by default discovered
    /// as a card's are (`tt_kernels::link::discover`), waiting up to 10 s for both to be up.
    fn links(
        &self,
        cards: [u16; 2],
        a: &mut Session<Self::Transport>,
        b: &mut Session<Self::Transport>,
    ) -> Result<[Link; 2], TtError> {
        discover_links(cards, a, b)
    }

    /// How `cards`, in the order they are to be neighbours, are joined
    /// (`tt_kernels::mesh::RingTopology`): a pair by [`CardOpener::links`]; a ring as found on the
    /// cards, waiting up to 10 s for every link it needs.
    fn topology(
        &self,
        cards: &[u16],
        sessions: &mut [Session<Self::Transport>],
    ) -> Result<RingTopology, TtError> {
        if let ([a, b], [x, y]) = (cards, &mut *sessions) {
            let cables = self.links([*a, *b], x, y)?.map(|l| (0, 1, l));
            return RingTopology::new(cards, &cables).map_err(mesh_err);
        }
        let started = std::time::Instant::now();
        loop {
            match RingTopology::discover(cards, sessions) {
                Err(MeshError::Topology(_)) if started.elapsed() < LINKS_UP => {
                    std::thread::sleep(std::time::Duration::from_millis(200));
                }
                found => return found.map_err(mesh_err),
            }
        }
    }

    /// A mesh of cards' engine ([`Topology::Cards`](crate::Topology::Cards)): the driver's only,
    /// refused by default.
    fn mesh_factory(
        &self,
        cards: Vec<u16>,
        compute: (u8, u8),
        relay: (u8, u8),
        route: crate::SrcRoute,
        fidelity: crate::Fidelity,
    ) -> Result<EngineFactory, TtError> {
        let _ = (cards, compute, relay, route, fidelity);
        Err(TtError::unsupported(
            "a mesh of cards (Topology::Cards) opens through the kernel driver only",
        ))
    }
}

/// `/dev/tenstorrent/{card}` through the kernel driver: `Session::open_card`.
#[derive(Clone, Copy, Debug, Default)]
pub struct KmdOpener;

impl CardOpener for KmdOpener {
    type Transport = tt_kmd::Kmd;

    fn open(&self, card: u16, tiles: TileChoice) -> Result<Session<tt_kmd::Kmd>, SessionError> {
        Session::open_card(card, tt_firmware_images::ROLES, tiles)
    }

    fn mesh_factory(
        &self,
        cards: Vec<u16>,
        compute: (u8, u8),
        relay: (u8, u8),
        route: crate::SrcRoute,
        fidelity: crate::Fidelity,
    ) -> Result<EngineFactory, TtError> {
        Ok(Box::new(crate::server::kmd_mesh_engine(
            cards, compute, relay, route, fidelity,
        )))
    }
}

/// Two cards' links, as a card's are found: both ends discovered, up to 10 s for two.
pub(crate) fn discover_links<T: tt_device::Transport>(
    cards: [u16; 2],
    a: &mut Session<T>,
    b: &mut Session<T>,
) -> Result<[Link; 2], TtError> {
    use tt_device::tlb::WindowKind;
    let (da, db) = (a.device(), b.device());
    let wa = da.alloc_window(WindowKind::TwoMib).map_err(TtError::from)?;
    let wb = db.alloc_window(WindowKind::TwoMib).map_err(TtError::from)?;
    let (ga, gb) = (
        da.ethernet_grid(&wa).map_err(TtError::from)?,
        db.ethernet_grid(&wb).map_err(TtError::from)?,
    );
    let started = std::time::Instant::now();
    loop {
        let found =
            tt_kernels::link::discover(da, &wa, &ga, db, &wb, &gb).map_err(TtError::from)?;
        if found.len() >= 2 {
            return Ok([found[0], found[1]]);
        }
        if started.elapsed() > LINKS_UP {
            return Err(TtError::Device(format!(
                "tensor parallelism: {} of 2 links between cards {} and {} up after 10 s \
                 (a link that stays down needs both cards reset in one call, \
                 `cargo xtask card-reset`)",
                found.len(),
                cards[0],
                cards[1]
            )));
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
}

/// The engine `config` asks for on `device`, its cards opened by `opener`: what
/// [`set_default_engine`](crate::set_default_engine) takes for another transport. One card
/// ([`Topology::Single`](crate::Topology::Single)) or two
/// ([`Topology::TensorParallel`](crate::Topology::TensorParallel)); a mesh of cards
/// ([`Topology::Cards`](crate::Topology::Cards)) is the driver's only.
pub fn factory_with<O: CardOpener>(
    opener: O,
    device: TtDevice,
    config: &TtConfig,
) -> Result<EngineFactory, TtError> {
    crate::registry::factory_with(opener, device, config)
}
