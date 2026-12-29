//! [`MeshEngine`]: one engine over several cards' fabric, and the factory that opens it.

mod engine;

use crate::error::TtError;
#[cfg(doc)]
use crate::server::attach;
use crate::server::settings::refuse_retired_settings;
use crate::server::{BufferId, DramBuffers, Engine, Serve};
use crate::MatmulMode;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::matrix_eltwise::ElementwiseMode;
use tt_kernels::session::{Session, TileChoice};

// --- Several chips --------------------------------------------------------------

/// An engine over a [`Fabric`](tt_kernels::shard::Fabric): every matmul split
/// along `N` across the fabric's chips, bit-identical to the single-chip
/// product. Attached as *one* Burn device -- the chips are how it computes, not
/// something Burn sees.
pub struct MeshEngine<T: tt_device::Transport> {
    pub fabric: tt_kernels::shard::Fabric<T>,
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    pub budget: u64,
    buffers: DramBuffers,
    /// The math mode every chip's session runs in ([`Engine::set_math_mode`]).
    mode: tt_kernels::sfpu::approx::MathMode,
}

impl<T: tt_device::Transport> MeshEngine<T> {
    /// A product with a BF16 operand: the fabric moves F32 tiles, so both are widened first.
    fn matmul_bf16_widened(
        &mut self,
        a: BufferId,
        b: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // The existing Ethernet fabric transports F32 physical tiles. Widen
        // on the root chip, compute BF16 Src products across the mesh, and
        // let the Burn boundary narrow the joined F32 output once.
        let mut temporary = Vec::new();
        let result = (|| {
            let (a, _) = self.cast_float(a, false)?;
            temporary.push(a);
            let (b, _) = self.cast_float(b, false)?;
            temporary.push(b);
            let a = self.buffers.get(a)?.clone();
            let b = self.buffers.get(b)?.clone();
            let out = self
                .fabric
                .matmul_resident(
                    &a,
                    false,
                    &b,
                    false,
                    SrcRoute::Bf16FromFp32,
                    self.fidelity,
                    self.budget,
                )
                .map_err(TtError::from)?;
            Ok(self.buffers.insert(out))
        })();
        for id in temporary {
            self.buffers.free(self.fabric.chips[0].session(), id);
        }
        result
    }

    /// Exact matmul would run unpartitioned on chip 0 here: refused by name.
    pub fn with_matmul_mode(self, mode: MatmulMode) -> Result<Self, TtError> {
        if mode != MatmulMode::Fast {
            return Err(TtError::unsupported(
                "exact matmul mode is unsupported on mesh engines",
            ));
        }
        Ok(self)
    }

    pub fn with_elementwise_mode(self, mode: ElementwiseMode) -> Result<Self, TtError> {
        if mode != ElementwiseMode::Sfpu {
            return Err(TtError::unsupported(
                "matrix elementwise mode is unsupported on mesh engines",
            ));
        }
        Ok(self)
    }

    pub fn new(
        mut fabric: tt_kernels::shard::Fabric<T>,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<Self, TtError> {
        fabric
            .enable_resident(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .map_err(TtError::from)?;
        let mode = fabric.chips[0].session().math_mode();
        Ok(Self {
            fabric,
            route,
            fidelity,
            budget,
            buffers: DramBuffers::default(),
            mode,
        })
    }
}

/// A factory for [`attach`] that opens every card in `cards` (the first is chip
/// 0, the host's way in and out), computes on `compute` and relays through
/// `relay` on each, finds the cabled links between them from the chips
/// (`tt_kernels::link::discover`), and serves a [`MeshEngine`].
pub(crate) fn kmd_mesh_engine(
    cards: Vec<u16>,
    compute: (u8, u8),
    relay: (u8, u8),
    route: SrcRoute,
    fidelity: Fidelity,
) -> impl FnOnce(Serve) -> Result<(), TtError> + Send + 'static {
    use tt_device::tlb::WindowKind;
    use tt_kernels::shard::{Chip, Fabric};
    move |serve| {
        refuse_retired_settings(|variable| std::env::var(variable).ok())?;
        let mut chips = Vec::new();
        for &card in &cards {
            let s = Session::open_card(
                card,
                tt_firmware_images::ROLES,
                TileChoice::Exactly(compute.0, compute.1),
            )
            .map_err(|e| crate::error::open_error(card, e))?;
            if !s.grid().contains(relay.0, relay.1) {
                return Err(TtError::Device(format!(
                    "relay tile {relay:?} is fused off on card {card}"
                )));
            }
            let tile = s.tile();
            let relay = tt_isa::noc::NocCoord::new(relay.0, relay.1).expect("a Tensix coordinate");
            chips.push(Chip::new(s.into_device(), tile, relay).map_err(TtError::from)?);
        }
        let mut links = Vec::new();
        for p in 0..chips.len() {
            for q in p + 1..chips.len() {
                let (l, r) = chips.split_at_mut(q);
                let (a, b) = (l[p].device(), r[0].device());
                let wa = a.alloc_window(WindowKind::TwoMib).map_err(TtError::from)?;
                let wb = b.alloc_window(WindowKind::TwoMib).map_err(TtError::from)?;
                let (ga, gb) = (
                    a.ethernet_grid(&wa).map_err(TtError::from)?,
                    b.ethernet_grid(&wb).map_err(TtError::from)?,
                );
                let found =
                    tt_kernels::link::discover(a, &wa, &ga, b, &wb, &gb).map_err(TtError::from)?;
                if let Some(link) = found.first() {
                    links.push((p, q, *link));
                }
            }
        }
        let fabric = Fabric::new(
            chips,
            &links,
            tt_firmware_images::ROLES,
            tt_firmware_images::ETH_E1,
        )
        .map_err(TtError::from)?;
        let mut engine = MeshEngine::new(fabric, route, fidelity, 400_000)?;
        serve.serve(&mut engine);
        Ok(())
    }
}
