//! [`CardEngine`]: the engine of one card, and the factory that opens it.

mod engine;

use crate::error::TtError;
use crate::server::settings::configure_session;
use crate::server::{DramBuffers, Engine, Serve};
use crate::{MatmulMode, TtDevice};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::matrix_eltwise::ElementwiseMode;
use tt_kernels::session::{Session, TileChoice};

// --- Silicon ------------------------------------------------------------------

/// The silicon engine: a [`Session`] on `/dev/tenstorrent/N`.
pub struct CardEngine<S> {
    /// The card's session: owned ([`SessionBox`], [`KmdEngine`]), or one card of a two-card
    /// mesh shared by several engines served on one thread (`crate::mesh_group`).
    pub session: S,
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    /// Per-role budget for each run; on silicon, a floor of one second applies
    /// (`tt_kernels::runtime::run`).
    pub budget: u64,
    /// Tensors kept in GDDR, if the session has it enabled.
    pub buffers: Option<DramBuffers>,
    /// How matmuls accumulate, fixed for the attachment.
    pub matmul: MatmulMode,
}

/// The silicon engine: one card's session, owned.
pub type KmdEngine = CardEngine<SessionBox<tt_kmd::Kmd>>;

/// A session a [`CardEngine`] owns.
pub struct SessionBox<T: tt_device::Transport>(pub Session<T>);

impl<T: tt_device::Transport> std::ops::Deref for SessionBox<T> {
    type Target = Session<T>;
    fn deref(&self) -> &Session<T> {
        &self.0
    }
}

impl<T: tt_device::Transport> std::ops::DerefMut for SessionBox<T> {
    fn deref_mut(&mut self) -> &mut Session<T> {
        &mut self.0
    }
}

/// What a [`CardEngine`]'s session can do beyond its card: by default nothing (an owned
/// session); one card of a mesh reaches the mesh (`crate::mesh_group`).
pub trait SessionSlot {
    /// The two-card mesh this session is one card of, if any.
    fn mesh_group(&mut self) -> Option<&mut dyn crate::mesh_group::GroupOps> {
        None
    }
    /// Whether what the session is part of still works ([`Engine::usable`]).
    fn usable(&mut self) -> Result<(), TtError> {
        Ok(())
    }
}

impl<T: tt_device::Transport> SessionSlot for SessionBox<T> {}

impl<S> CardEngine<S> {
    /// Consuming builder for a factory, before Serve attaches this engine.
    pub fn with_elementwise_mode(mut self, mode: ElementwiseMode) -> Result<Self, TtError> {
        if let Some(buffers) = self.buffers.take() {
            self.buffers = Some(buffers.with_elementwise_mode(mode));
        } else if mode != ElementwiseMode::Sfpu {
            return Err(TtError::unsupported(
                "matrix elementwise requires resident storage",
            ));
        }
        Ok(self)
    }
}

/// One card's engine ([`Topology::Single`](crate::Topology::Single)), its session opened by
/// `opener` (the kernel driver's, [`crate::opener::KmdOpener`], unless a development crate
/// supplies another).
pub(crate) fn card_engine_with_elementwise<O: crate::opener::CardOpener>(
    opener: O,
    device: TtDevice,
    tile: TileChoice,
    route: SrcRoute,
    fidelity: Fidelity,
    elementwise: ElementwiseMode,
    matmul: MatmulMode,
) -> impl FnOnce(Serve) -> Result<(), TtError> + Send + 'static {
    move |serve| {
        let mut session = opener
            .open(device.chip, tile)
            .map_err(|e| crate::error::open_error(device.chip, e))?;
        // Tensors live in GDDR (Phase 9). Bit-identical to the host-staged path
        // (`step18_dram_matmul`), so on by default.
        session
            .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .map_err(TtError::from)?;
        configure_session(&mut session)?;
        // `TT_PROFILE=<path>`: a device-side profile of everything this
        // attachment runs, written as Chrome trace JSON when it detaches
        // (`tt_kernels::profile`). `{chip}` in the path becomes the card.
        //
        // `TT_PROFILE=<dir>`: the profile mode (`crate::profile`): every op's device time,
        // eager and traced, by Burn op, written to `<dir>/chip<N>/` when it detaches.
        // `TT_PROFILE_DETAIL=full` times data entries one by one.
        let profile_to = std::env::var("TT_PROFILE")
            .ok()
            .map(|p| p.replace("{chip}", &device.chip.to_string()));
        let (raw_profile, profile_dir) = match profile_to {
            Some(p) if p.ends_with(".json") => (Some(p), None),
            Some(p) => (None, Some(std::path::PathBuf::from(p))),
            None => (None, None),
        };
        if raw_profile.is_some() {
            session
                .profile_start()
                .map_err(|e| TtError::Device(format!("TT_PROFILE: {e}")))?;
        }
        let mut engine = CardEngine {
            session: SessionBox(session),
            route,
            fidelity,
            budget: 400_000,
            buffers: Some(DramBuffers::default()),
            matmul,
        }
        .with_elementwise_mode(elementwise)?;
        if profile_dir.is_some() {
            engine
                .profile_mode(Some(crate::profile::options_from_env()))
                .map_err(|e| TtError::Device(format!("TT_PROFILE: {e}")))?;
        }
        let served = std::time::Instant::now();
        serve.serve(&mut engine);
        // `TT_HOST_TIMES=1`: where the server thread's time went queueing ops
        // (`Session::host_times`), against the whole attachment, and how many lists
        // each tile took, printed when it detaches.
        if std::env::var("TT_HOST_TIMES").as_deref() == Ok("1") {
            let total = served.elapsed();
            let h = engine.session.host_times();
            eprintln!(
                "burn-tt: host times, {} ops queued in {:.1} ms attached",
                h.ops,
                total.as_secs_f64() * 1e3
            );
            for (stage, t) in h.stages.iter().filter(|(_, t)| t.count > 0) {
                eprintln!(
                    "  {:<10} {:>9.1} ms  x{:<8} reads {:<8} writes {}",
                    format!("{stage:?}"),
                    t.time.as_secs_f64() * 1e3,
                    t.count,
                    t.traffic.read_calls,
                    t.traffic.write_calls
                );
            }
            let lists = engine.session.lists_per_tile();
            let used = lists.iter().filter(|&&l| l > 0).count();
            eprintln!(
                "  lists     {} on {used} of {} tiles; most on one tile {}",
                lists.iter().sum::<u64>(),
                lists.len(),
                lists.iter().max().copied().unwrap_or(0)
            );
        }
        if let Some(dir) = profile_dir {
            let dir = dir.join(format!("chip{}", device.chip));
            match engine.profile_mode(None) {
                Ok(Some(profile)) => match profile.write(&dir) {
                    Ok(()) => eprintln!("burn-tt: profile written to {}", dir.display()),
                    Err(e) => eprintln!("burn-tt: TT_PROFILE: {e}"),
                },
                Ok(None) => {}
                Err(e) => eprintln!("burn-tt: TT_PROFILE: {e}"),
            }
        }
        if let Some(path) = raw_profile {
            let written = engine
                .session
                .profile_stop()
                .map_err(|e| e.to_string())
                .and_then(|p| p.to_chrome_trace().map_err(|e| e.to_string()))
                .and_then(|json| std::fs::write(&path, json).map_err(|e| e.to_string()));
            match written {
                Ok(()) => eprintln!("burn-tt: device profile written to {path}"),
                Err(e) => eprintln!("burn-tt: TT_PROFILE: {e}"),
            }
        }
        Ok(())
    }
}
