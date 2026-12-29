//! A `burn_tt::TtDevice` attached to whatever the suite runs against: ttsim by
//! default, the card `TT_SILICON_DEVICE` names with `--features silicon`.
//!
//! The simulator engine lives here rather than in `burn-tt` so the backend never
//! depends on the simulator (`check-no-sim-in-ship`). Like every gate, a Burn
//! gate runs in a fork: the simulator is a once-per-process singleton, and on
//! silicon the child's closing file descriptor fires the driver's cleanup write.

#[cfg(not(feature = "silicon"))]
use burn_tt::attach;
use burn_tt::{Fidelity, SrcRoute, TtDevice};

/// Core models may stage creation data and layouts, but all arithmetic stays resident.
pub fn assert_native_model(report: &burn_tt::Report) {
    assert!(
        report.0.iter().any(|s| s.on_device > 0),
        "model did not execute on the device"
    );
    for op in &report.0 {
        assert!(op.hand_written, "unsupported method was called: {}", op.op);
        assert_eq!(op.staged, 0, "{} staged model computation", op.op);
        assert!(
            op.on_host == 0
                || matches!(
                    op.op,
                    "float_from_data"
                        | "float_random"
                        | "int_from_data"
                        | "int_random"
                        | "bool_from_data"
                        | "bool_zeros"
                        | "bool_ones"
                        | "float_reshape"
                        | "int_reshape"
                        | "bool_reshape"
                ),
            "{} computed a model result on the host",
            op.op
        );
        assert!(
            op.downloads == 0 || op.op.ends_with("_into_data") || op.op == "tr_execute",
            "{} downloaded a model operand",
            op.op
        );
    }
}

/// How the device multiplies.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub elementwise: burn_tt::ElementwiseMode,
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    /// Simulated cycles per role per run (`tt_kernels::runtime::run`).
    pub budget: u64,
    /// The Tensix tiles the device computes on; `None` is the gate tile
    /// (`harness::tensix_tile`), or on silicon what `TT_TILES` says.
    pub tiles: Option<burn_tt::TileChoice>,
    /// Matmuls accumulate in exact F32 (`burn_tt::MatmulMode::Exact`) instead of on the FPU.
    /// The default follows `TT_EXACT_MATMUL=1`, which is how `cargo xtask conformance --exact`
    /// selects its profile.
    pub exact_matmul: bool,
    /// Matmuls run as integer slices with shared exponents on the FPU at `Fidelity::Lo`
    /// (`burn_tt::MatmulMode::Accurate`). The default follows `TT_ACCURATE_MATMUL=1`
    /// (`cargo xtask conformance --accurate`). Setting both this and `exact_matmul` is refused.
    pub accurate_matmul: bool,
    /// The numeric contract the device is attached under; `None` is `burn_tt::TtConfig`'s default,
    /// which `TT_NUMERICS` sets. Silicon only: a simulator's attachment is under the reference
    /// contract, and one that asks for another is refused.
    pub numerics: Option<burn_tt::Numerics>,
}

impl Default for Config {
    /// What a training backend runs: TF32 operands, all four fidelity phases.
    fn default() -> Self {
        Config {
            elementwise: burn_tt::ElementwiseMode::Sfpu,
            route: SrcRoute::Tf32FromFp32,
            fidelity: Fidelity::HiFi4,
            budget: 4_000_000,
            tiles: None,
            exact_matmul: std::env::var("TT_EXACT_MATMUL").as_deref() == Ok("1"),
            accurate_matmul: std::env::var("TT_ACCURATE_MATMUL").as_deref() == Ok("1"),
            numerics: None,
        }
    }
}

impl Config {
    pub(crate) fn matmul_mode(&self) -> burn_tt::MatmulMode {
        assert!(
            !(self.exact_matmul && self.accurate_matmul),
            "exact_matmul and accurate_matmul are both set: choose one matmul mode"
        );
        if self.exact_matmul {
            burn_tt::MatmulMode::Exact
        } else if self.accurate_matmul {
            burn_tt::MatmulMode::Accurate
        } else {
            burn_tt::MatmulMode::Fast
        }
    }
}

/// Refuse, before any card opens, a test of `cards` cards under a single-card lock
/// (`tt-lock.sh 0|1` exports `TT_LOCK_CARD`): on a shared host the other card may be running
/// another job. `cargo xtask silicon` refuses such a test by name first; this catches one its names
/// miss as a refusal, not a failure part way (tt-kmd's own check, `dev-lock`, refuses the open).
/// Nothing on the simulator.
#[track_caller]
pub fn need_cards(cards: usize) {
    let lock = std::env::var("TT_LOCK_CARD").ok();
    if let Some(refusal) = cards_refusal(cfg!(feature = "silicon"), cards, lock.as_deref()) {
        panic!("{refusal}");
    }
}

/// [`need_cards`]' decision: on silicon, more than one card under a lock of `0` or `1`.
fn cards_refusal(silicon: bool, cards: usize, lock: Option<&str>) -> Option<String> {
    match lock {
        Some(lock @ ("0" | "1")) if silicon && cards > 1 => Some(format!(
            "this test opens {cards} cards, but TT_LOCK_CARD={lock} holds card {lock} only: run it \
             under `tt-lock.sh all` (and name it in xtask's TWO_CARD_WORDS or TWO_CARD_BINARIES)"
        )),
        _ => None,
    }
}

/// The cards a silicon test of several opens, by number, comma-separated (`2,3`); the first of them
/// where it takes fewer. Unset: the cards from 0 on.
pub const CARDS_ENV: &str = "TT_SILICON_CARDS";

/// The cards a test of `count` opens: on the simulator its first chips; on silicon the one card
/// `cargo xtask silicon --device` names, or [`CARDS_ENV`]'s for a test of several.
#[track_caller]
fn test_cards(count: usize) -> Vec<u16> {
    #[cfg(feature = "silicon")]
    if count == 1 {
        return vec![crate::backend::device_index()];
    }
    let named = std::env::var(CARDS_ENV).ok();
    let named = named.as_deref().filter(|_| cfg!(feature = "silicon"));
    cards_of(count, named).unwrap_or_else(|why| panic!("{why}"))
}

/// [`test_cards`]' decision for several cards.
fn cards_of(count: usize, named: Option<&str>) -> Result<Vec<u16>, String> {
    let Some(named) = named else {
        return Ok((0..count as u16).collect());
    };
    let refuse = |why: &str| format!("{CARDS_ENV}={named}: {why}");
    let cards = named.split(',').map(|c| c.trim().parse::<u16>());
    let mut cards = cards
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| refuse("not card numbers with commas between"))?;
    if (1..cards.len()).any(|i| cards[..i].contains(&cards[i])) {
        return Err(refuse("a card named twice"));
    }
    if cards.len() < count {
        return Err(refuse(&format!("this test opens {count} cards")));
    }
    cards.truncate(count);
    Ok(cards)
}

/// Run `f` in a fork with a device attached, as `f`'s argument.
///
/// Panics in `f` fail the calling test, with the child's message above.
#[track_caller]
pub fn with_device(config: Config, f: impl FnOnce(TtDevice)) {
    with_device_after(|| (), config, f);
}

/// [`with_device`] with the on-disk caches off (`TT_CACHE=0`): for a gate that counts captures or
/// reads the plans they make. Under a plan kept by an earlier process on the card a trace is
/// captured once, with no plan pass.
#[track_caller]
pub fn with_device_uncached(config: Config, f: impl FnOnce(TtDevice)) {
    // In the forked child, before its session reads the caches: the test's process keeps its own.
    with_device_after(|| std::env::set_var("TT_CACHE", "0"), config, f);
}

/// [`with_device`], `before` run in the fork before the device is attached.
#[track_caller]
fn with_device_after(before: impl FnOnce(), config: Config, f: impl FnOnce(TtDevice)) {
    if let Err(e) = tt_ttsim::fork_scope(|| {
        before();
        let device = device();
        let _guard = attach_engine(device, config)
            .unwrap_or_else(|e| panic!("could not attach {device}: {e}"));
        f(device);
    }) {
        panic!("{e}");
    }
}

/// [`with_device`], but the device computes across `chips` chips joined by
/// Ethernet (`burn_tt::MeshEngine`): on the simulator the `bh_x2` or `bh_x4`
/// build, on silicon the cards [`CARDS_ENV`] names.
#[track_caller]
pub fn with_mesh_device(config: Config, chips: usize, f: impl FnOnce(TtDevice)) {
    assert_eq!(
        config.elementwise,
        burn_tt::ElementwiseMode::Sfpu,
        "matrix mode is unsupported on mesh engines"
    );
    assert!(
        !config.exact_matmul && !config.accurate_matmul,
        "exact and accurate matmul modes are unsupported on mesh engines"
    );
    need_cards(chips);
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let device = TtDevice::new(0);
        let _guard = attach_mesh(device, config, chips)
            .unwrap_or_else(|e| panic!("could not attach a {chips}-chip {device}: {e}"));
        f(device);
    }) {
        panic!("{e}");
    }
}

/// [`with_device`] for `chips` Burn devices at once, one a chip, as
/// data-parallel training holds them: on the simulator the `bh_x2` or `bh_x4` build, every chip
/// served by the simulator's one thread (`burn_tt::attach_together`); on silicon the cards
/// [`CARDS_ENV`] names (the runner's one for one), each attached as [`with_device`] attaches one.
#[track_caller]
pub fn with_devices(config: Config, chips: usize, f: impl FnOnce(&[TtDevice])) {
    need_cards(chips);
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let devices: Vec<TtDevice> = test_cards(chips).into_iter().map(TtDevice::new).collect();
        let _guards = attach_devices(&devices, config)
            .unwrap_or_else(|e| panic!("could not attach {chips} devices: {e}"));
        f(&devices);
    }) {
        panic!("{e}");
    }
}

/// Two Burn devices as the two cards of a mesh pair ([`with_mesh_group`]).
#[track_caller]
pub fn with_mesh_pair(config: Config, f: impl FnOnce([TtDevice; 2])) {
    with_mesh_group(config, 2, |d| f([d[0], d[1]]));
}

/// `cards` Burn devices, two or four, as the cards of one mesh (`burn_tt::mesh_group`): joined by
/// their Ethernet, so `burn_tt::mesh_group::Ethernet` and `GroupTrace` work between them. On the
/// simulator the `bh_x2` or `bh_x4` build (its links two a pair), each chip on the gate tile, of
/// four on two tiles (or `config.tiles`); on silicon the cards [`CARDS_ENV`] names,
/// their links discovered.
#[track_caller]
pub fn with_mesh_group(config: Config, cards: usize, f: impl FnOnce(&[TtDevice])) {
    need_cards(cards);
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let devices: Vec<TtDevice> = test_cards(cards).into_iter().map(TtDevice::new).collect();
        let _guards = attach_mesh_group(&devices, config)
            .unwrap_or_else(|e| panic!("could not attach a mesh of {cards}: {e}"));
        f(&devices);
    }) {
        panic!("{e}");
    }
}

fn group_config(config: Config) -> burn_tt::mesh_group::GroupConfig {
    burn_tt::mesh_group::GroupConfig {
        route: config.route,
        fidelity: config.fidelity,
        budget: config.budget,
        matmul: config.matmul_mode(),
        elementwise: config.elementwise,
    }
}

#[cfg(not(feature = "silicon"))]
fn attach_mesh_group(
    devices: &[TtDevice],
    config: Config,
) -> Result<Vec<burn_tt::AttachGuard>, burn_tt::TtError> {
    use burn_tt::TtError;
    use tt_device::Device;
    use tt_kernels::mesh::{Mesh, RingTopology};
    let (lib, table): (_, &[_]) = match devices.len() {
        2 => (tt_ttsim::x2_lib_path(), &crate::topology::BH_X2_CABLES),
        4 => (tt_ttsim::x4_lib_path(), &crate::topology::BH_X4_CABLES),
        n => return Err(TtError::Device(format!("no {n}-chip simulator build"))),
    };
    let numbers: Vec<u16> = devices.iter().map(|d| d.chip).collect();
    burn_tt::attach_together(devices, move |serves| {
        let err = |e: &dyn std::fmt::Display| TtError::Device(e.to_string());
        let mut sim = tt_ttsim::Simulator::open_path(lib).map_err(|e| err(&e))?;
        let t = crate::harness::tensix_tile();
        let tiles = config.tiles.unwrap_or(match numbers.len() {
            2 => tt_kernels::session::TileChoice::Exactly(t.x(), t.y()),
            // A card between two others needs a tile a neighbour.
            _ => tt_kernels::session::TileChoice::Count(2),
        });
        let mut sessions = Vec::with_capacity(numbers.len());
        for transport in sim.transports() {
            let dev = Device::open(transport).map_err(|e| err(&e))?;
            let mut s = tt_kernels::session::Session::open(
                dev,
                tt_firmware_images::ROLES,
                tiles,
                |_, _| Ok(None),
            )
            .map_err(|e| err(&e))?;
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .map_err(|e| err(&e))?;
            sessions.push(s);
        }
        let topology = RingTopology::new(&numbers, &crate::topology::links(table));
        let topology = topology.map_err(|e| err(&e))?;
        let mesh = Mesh::new_ring(sessions, &topology, tt_firmware_images::ETH_E1);
        let mesh = mesh.map_err(|e| err(&e))?;
        burn_tt::mesh_group::serve(serves, mesh, group_config(config))
    })
}

#[cfg(feature = "silicon")]
fn attach_mesh_group(
    devices: &[TtDevice],
    config: Config,
) -> Result<Vec<burn_tt::AttachGuard>, burn_tt::TtError> {
    let (x, y) = crate::backend::GATE_TILE;
    let tiles = config
        .tiles
        .unwrap_or(tt_kernels::session::TileChoice::Exactly(x, y));
    burn_tt::mesh_group::attach_kmd(devices, tiles, group_config(config))
}

#[cfg(not(feature = "silicon"))]
fn attach_devices(
    devices: &[TtDevice],
    config: Config,
) -> Result<Vec<burn_tt::AttachGuard>, burn_tt::TtError> {
    let lib = match devices.len() {
        1 => None,
        2 => Some(tt_ttsim::x2_lib_path()),
        3 | 4 => Some(tt_ttsim::x4_lib_path()),
        n => {
            return Err(burn_tt::TtError::Device(format!(
                "no simulator build with {n} chips"
            )))
        }
    };
    burn_tt::attach_together(devices, sim_chips_factory(config, lib))
}

#[cfg(feature = "silicon")]
fn attach_devices(
    devices: &[TtDevice],
    config: Config,
) -> Result<Vec<burn_tt::AttachGuard>, burn_tt::TtError> {
    devices.iter().map(|&d| attach_engine(d, config)).collect()
}

#[cfg(not(feature = "silicon"))]
fn attach_mesh(
    device: TtDevice,
    config: Config,
    chips: usize,
) -> Result<burn_tt::AttachGuard, burn_tt::TtError> {
    use burn_tt::{MeshEngine, TtError};
    use tt_device::Device;
    use tt_kernels::shard::{Chip, Fabric};
    let (lib, table): (_, &[_]) = match chips {
        2 => (tt_ttsim::x2_lib_path(), &crate::topology::BH_X2),
        4 => (tt_ttsim::x4_lib_path(), &crate::topology::BH_X4),
        n => return Err(TtError::Device(format!("no {n}-chip simulator build"))),
    };
    attach(device, move |serve| {
        let err = |e: &dyn std::fmt::Display| TtError::Device(e.to_string());
        let mut sim = tt_ttsim::Simulator::open_path(lib).map_err(|e| err(&e))?;
        let (compute, relay) = (crate::harness::tensix_tile(), crate::harness::relay_tile());
        let mut list = Vec::new();
        for t in sim.transports() {
            let dev = Device::open(t).map_err(|e| err(&e))?;
            list.push(Chip::new(dev, compute, relay).map_err(|e| err(&e))?);
        }
        let links = crate::topology::links(table);
        let fabric = Fabric::new(
            list,
            &links,
            tt_firmware_images::ROLES,
            tt_firmware_images::ETH_E1,
        )
        .map_err(|e| err(&e))?;
        let mut engine = MeshEngine::new(fabric, config.route, config.fidelity, config.budget)?;
        serve.serve(&mut engine);
        Ok(())
    })
}

#[cfg(feature = "silicon")]
fn attach_mesh(
    device: TtDevice,
    config: Config,
    chips: usize,
) -> Result<burn_tt::AttachGuard, burn_tt::TtError> {
    burn_tt::attach_with(
        device,
        burn_tt::TtConfig::default()
            .topology(burn_tt::Topology::Cards {
                cards: test_cards(chips),
                compute: crate::backend::GATE_TILE,
                relay: crate::backend::RELAY_TILE,
            })
            .route(config.route)
            .fidelity(config.fidelity),
    )
}

#[cfg(not(feature = "silicon"))]
fn device() -> TtDevice {
    TtDevice::new(0)
}

#[cfg(feature = "silicon")]
fn device() -> TtDevice {
    TtDevice::new(crate::backend::device_index())
}

#[cfg(not(feature = "silicon"))]
fn attach_engine(
    device: TtDevice,
    config: Config,
) -> Result<burn_tt::AttachGuard, burn_tt::TtError> {
    assert!(
        config.numerics.unwrap_or_default() == burn_tt::Numerics::Reference,
        "a simulator is attached under the reference contract: use burn_tt::with_numerics"
    );
    attach(device, sim_factory(config))
}

/// Make the simulator what `burn_tt` opens for a device nobody attached
/// (`burn_tt::set_default_engine`), so a gate can use `TtDevice::default()`
/// with no `attach`, as a user's code does. Call it inside the
/// `tt_ttsim::fork_scope` child that runs the gate: the simulator is a
/// once-per-process singleton, and a parent that attached it could not fork.
#[cfg(not(feature = "silicon"))]
pub fn register_simulator(config: Config) {
    burn_tt::set_default_engine(move |_device, _burn_config| Ok(Box::new(sim_factory(config))));
}

/// The simulator engine: the same `Session` the silicon engine uses, served
/// by [`burn_tt::attach`] or the registry.
#[cfg(not(feature = "silicon"))]
fn sim_factory(
    config: Config,
) -> impl FnOnce(burn_tt::Serve) -> Result<(), burn_tt::TtError> + Send + 'static {
    let chips = sim_chips_factory(config, None);
    move |serve| chips(vec![serve])
}

/// [`sim_factory`] for one `Serve` a chip, lowest chip first, all served by the simulator's one
/// thread ([`burn_tt::Serve::serve_together`]): `lib` is a multi-chip build
/// (`tt_ttsim::x2_lib_path`, `x4_lib_path`); `None` opens the default one-chip build.
#[cfg(not(feature = "silicon"))]
fn sim_chips_factory(
    config: Config,
    lib: Option<std::path::PathBuf>,
) -> impl FnOnce(Vec<burn_tt::Serve>) -> Result<(), burn_tt::TtError> + Send + 'static {
    use burn_tt::{Engine, TtError};
    use tt_device::Device;

    // The same `Session` the silicon engine uses (`burn_tt::attach_with`), so
    // the reduced run's golden exercises the resident path on both targets.
    struct Sim<'a> {
        session: tt_kernels::session::Session<tt_ttsim::LibTtsim<'a>>,
        config: Config,
        buffers: burn_tt::DramBuffers,
    }
    impl Engine for Sim<'_> {
        fn claim_thread(&mut self) {
            self.session.claim_thread();
        }
        fn elementwise_mode(&self) -> burn_tt::ElementwiseMode {
            self.config.elementwise
        }
        fn matmul_mode(&self) -> burn_tt::MatmulMode {
            self.config.matmul_mode()
        }
        fn math_mode(&self) -> burn_tt::MathMode {
            self.session.math_mode()
        }
        fn set_math_mode(&mut self, mode: burn_tt::MathMode) -> Result<(), TtError> {
            self.session.set_math_mode(mode);
            Ok(())
        }
        fn pool_bf16(
            &mut self,
            a: burn_tt::BufferId,
            windows: &[Vec<[usize; 2]>],
            divisors: &[usize],
            dims: [usize; 2],
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .pool_bf16(&mut self.session, a, windows, divisors, dims)
        }
        fn upload_bf16(
            &mut self,
            bits: &[u16],
            rows: usize,
            cols: usize,
        ) -> Result<burn_tt::BufferId, TtError> {
            self.buffers
                .upload_bf16(&mut self.session, bits, rows, cols)
        }
        fn download_bf16(&mut self, id: burn_tt::BufferId) -> Result<Vec<u16>, TtError> {
            self.buffers.download_bf16(&mut self.session, id)
        }
        fn cast_float(
            &mut self,
            id: burn_tt::BufferId,
            bf16: bool,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.cast_float(&mut self.session, id, bf16)
        }
        fn cast_block(
            &mut self,
            a: burn_tt::BlockArg,
            bf16: bool,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.cast_block(&mut self.session, a, bf16)
        }
        fn cast_f16(
            &mut self,
            id: burn_tt::BufferId,
            to_f16: bool,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.cast_f16(&mut self.session, id, to_f16)
        }
        fn cast_bfp(
            &mut self,
            id: burn_tt::BufferId,
            format: Option<tt_kernels::bfp::BfpFormat>,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.cast_bfp(&mut self.session, id, format)
        }
        fn supports_dram(&self) -> bool {
            true
        }
        fn upload(&mut self, v: &[f32], r: usize, c: usize) -> Result<burn_tt::BufferId, TtError> {
            self.buffers.upload(&mut self.session, v, r, c)
        }
        fn upload_bfp(
            &mut self,
            v: &[f32],
            r: usize,
            c: usize,
            format: tt_kernels::bfp::BfpFormat,
        ) -> Result<burn_tt::BufferId, TtError> {
            self.buffers.upload_bfp(&mut self.session, v, r, c, format)
        }
        fn upload_bfp_source(
            &mut self,
            source: &dyn tt_kernels::source::RowSource,
            format: tt_kernels::bfp::BfpFormat,
        ) -> Result<burn_tt::BufferId, TtError> {
            self.buffers
                .upload_bfp_source(&mut self.session, source, format)
        }
        fn metadata(
            &mut self,
            bits: &[u32],
            dims: [usize; 2],
            elem: burn_tt::Elem,
        ) -> Result<burn_tt::BufferId, TtError> {
            self.buffers.metadata(&mut self.session, bits, dims, elem)
        }
        fn download(&mut self, id: burn_tt::BufferId) -> Result<Vec<f32>, TtError> {
            self.buffers.download(&mut self.session, id)
        }
        fn upload_bits(
            &mut self,
            v: &[u32],
            r: usize,
            c: usize,
            elem: burn_tt::Elem,
        ) -> Result<burn_tt::BufferId, TtError> {
            self.buffers.upload_bits(&mut self.session, v, r, c, elem)
        }
        fn download_bits(&mut self, id: burn_tt::BufferId) -> Result<Vec<u32>, TtError> {
            self.buffers.download_bits(&mut self.session, id)
        }
        fn free(&mut self, id: burn_tt::BufferId) {
            self.buffers.free(&mut self.session, id)
        }
        fn place_split(
            &mut self,
            id: burn_tt::BufferId,
            dim: usize,
            segments: &[(usize, usize)],
        ) -> Result<(), TtError> {
            self.buffers
                .place_split(&mut self.session, id, dim, segments)
        }
        fn matmul_dram(
            &mut self,
            a: burn_tt::BufferId,
            ta: bool,
            b: burn_tt::BufferId,
            tb: bool,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let c = &self.config;
            self.buffers.matmul(
                &mut self.session,
                a,
                ta,
                b,
                tb,
                c.route,
                c.fidelity,
                c.budget,
            )
        }
        fn matmul_dram_as(
            &mut self,
            a: burn_tt::BufferId,
            ta: bool,
            b: burn_tt::BufferId,
            tb: bool,
            out: tt_kernels::tensor::Elem,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let c = &self.config;
            self.buffers.matmul_as(
                &mut self.session,
                a,
                ta,
                b,
                tb,
                c.route,
                c.fidelity,
                c.budget,
                out,
            )
        }
        fn matmul_dram_at(
            &mut self,
            a: burn_tt::BufferId,
            ta: bool,
            b: burn_tt::BufferId,
            tb: bool,
            fidelity: burn_tt::Fidelity,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let c = &self.config;
            self.buffers
                .matmul(&mut self.session, a, ta, b, tb, c.route, fidelity, c.budget)
        }
        fn matmul_dram_batched_at(
            &mut self,
            a: burn_tt::BufferId,
            b: burn_tt::BufferId,
            items: &[(burn_tt::Block, burn_tt::Block)],
            mkn: [usize; 3],
            fidelity: burn_tt::Fidelity,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let c = &self.config;
            self.buffers.matmul_batched(
                &mut self.session,
                a,
                b,
                items,
                mkn,
                c.route,
                fidelity,
                c.budget,
                tt_kernels::session::BatchedLayout::STACKED,
            )
        }
        fn eltwise(
            &mut self,
            kind: u32,
            scalar: f32,
            a: burn_tt::BufferId,
            b: Option<burn_tt::BufferId>,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.eltwise(&mut self.session, kind, scalar, a, b)
        }
        fn eltwise_op(
            &mut self,
            op: tt_kernels::tensor::Eltwise,
            a: burn_tt::BufferId,
            b: Option<burn_tt::BufferId>,
            c: Option<burn_tt::BufferId>,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.eltwise_op(&mut self.session, op, a, b, c)
        }
        fn eltwise_blocks(
            &mut self,
            op: tt_kernels::tensor::Eltwise,
            a: burn_tt::BlockArg,
            b: Option<burn_tt::BlockArg>,
            c: Option<burn_tt::BlockArg>,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.eltwise_blocks(&mut self.session, op, a, b, c)
        }
        fn rope_blocks(
            &mut self,
            x: burn_tt::BlockArg,
            cos: burn_tt::BlockArg,
            sin: burn_tt::BlockArg,
            head: usize,
            bf16: bool,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .rope_blocks(&mut self.session, x, cos, sin, head, bf16)
        }
        fn pow(
            &mut self,
            x: burn_tt::BufferId,
            y: burn_tt::PowArg,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.pow(&mut self.session, x, y)
        }
        fn sum_rows(
            &mut self,
            a: burn_tt::BufferId,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.sum_rows(&mut self.session, a)
        }
        fn reduce(
            &mut self,
            a: burn_tt::BufferId,
            op: tt_kernels::sfpu::reduce::ReduceOp,
            axis: tt_kernels::sfpu::reduce::Axis,
            then: tt_kernels::tensor::ReduceThen,
            reorder: bool,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .reduce(&mut self.session, a, op, axis, then, reorder)
        }
        fn rms(
            &mut self,
            a: burn_tt::BufferId,
            eps: f32,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.rms(&mut self.session, a, eps)
        }
        fn l2_clip(
            &mut self,
            a: burn_tt::BufferId,
            eps: f32,
            scale: f32,
            cap: f32,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.l2_clip(&mut self.session, a, eps, scale, cap)
        }
        fn causal_conv(
            &mut self,
            x: burn_tt::BufferId,
            x_cols: Option<tt_kernels::causal_conv::Cols>,
            state: burn_tt::BufferId,
            taps: burn_tt::BufferId,
            dilation: usize,
            epilogue: tt_kernels::causal_conv::Epilogue,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.causal_conv(
                &mut self.session,
                x,
                x_cols,
                state,
                taps,
                dilation,
                epilogue,
            )
        }
        fn conv_carry(
            &mut self,
            x: burn_tt::BufferId,
            x_cols: Option<tt_kernels::causal_conv::Cols>,
            state: burn_tt::BufferId,
            index: burn_tt::BufferId,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .conv_carry(&mut self.session, x, x_cols, state, index)
        }
        fn softmax_rows(
            &mut self,
            x: burn_tt::BufferId,
            mask: burn_tt::BufferId,
            scale: f32,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.softmax_rows(&mut self.session, x, mask, scale)
        }
        fn softmax_short(
            &mut self,
            x: burn_tt::BufferId,
            scale: Option<f32>,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.softmax_short(&mut self.session, x, scale)
        }
        fn pick_normalize(
            &mut self,
            x: burn_tt::BufferId,
            ids: burn_tt::BufferId,
            eps: Option<f32>,
            scale: Option<f32>,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .pick_normalize(&mut self.session, x, ids, eps, scale)
        }
        fn top_k_pick_normalize(
            &mut self,
            select: burn_tt::BufferId,
            source: burn_tt::BufferId,
            k: usize,
            eps: Option<f32>,
            scale: Option<f32>,
        ) -> Result<[(burn_tt::BufferId, [usize; 2]); 2], TtError> {
            self.buffers
                .top_k_pick_normalize(&mut self.session, select, source, k, eps, scale)
        }
        fn sum_products(
            &mut self,
            w: burn_tt::BufferId,
            x: burn_tt::BufferId,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.sum_products(&mut self.session, w, x)
        }
        fn rms_norm(
            &mut self,
            a: burn_tt::BufferId,
            gamma: Option<burn_tt::BufferId>,
            eps: f32,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.rms_norm(&mut self.session, a, gamma, eps)
        }
        fn rms_norm_grouped(
            &mut self,
            a: burn_tt::BufferId,
            gamma: Option<burn_tt::BufferId>,
            group: usize,
            eps: f32,
            bf16: bool,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let out = match bf16 {
                true => tt_kernels::tensor::Elem::BF16,
                false => tt_kernels::tensor::Elem::F32,
            };
            self.buffers
                .rms_norm_grouped(&mut self.session, a, gamma, group, eps, out)
        }
        fn rms_norm_blocks(
            &mut self,
            src: burn_tt::BufferId,
            rows: usize,
            width: usize,
            at: Vec<[usize; 2]>,
            gamma: Option<burn_tt::BufferId>,
            eps: f32,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .rms_norm_blocks(&mut self.session, src, rows, width, &at, gamma, eps)
        }
        fn argmax_row(
            &mut self,
            a: burn_tt::BufferId,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.argmax_row(&mut self.session, a)
        }
        fn top_k_ids(
            &mut self,
            a: burn_tt::BufferId,
            k: usize,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.top_k_ids(&mut self.session, a, k)
        }
        fn top_k_pairs(
            &mut self,
            a: burn_tt::BufferId,
            of_pairs: bool,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.top_k_pairs(&mut self.session, a, of_pairs)
        }
        fn top_k_candidates(
            &mut self,
            a: burn_tt::BufferId,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.top_k_candidates(&mut self.session, a)
        }
        fn leave_out(
            &mut self,
            a: burn_tt::BufferId,
            limits: burn_tt::BufferId,
            k: usize,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.leave_out(&mut self.session, a, limits, k)
        }
        fn wide_top_k_ids(
            &mut self,
            a: burn_tt::BufferId,
            limits: burn_tt::BufferId,
            k: usize,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.wide_top_k_ids(&mut self.session, a, limits, k)
        }
        fn attention_chosen(
            &mut self,
            buffers: [burn_tt::BufferId; 5],
            shape: tt_kernels::chosen_attention::Shape,
            t: usize,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.attention_chosen(
                &mut self.session,
                buffers,
                shape,
                t,
                self.config.fidelity,
                self.config.budget,
            )
        }
        fn write_blocks(
            &mut self,
            buffers: [burn_tt::BufferId; 3],
            heads: &[[usize; 2]],
            d: usize,
            into: bool,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .write_blocks(&mut self.session, buffers, heads, d, into)
        }
        fn take_blocks(
            &mut self,
            cache: burn_tt::BufferId,
            ids: burn_tt::BufferId,
            d: usize,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.take_blocks(&mut self.session, cache, ids, d)
        }
        fn matmul_routed(
            &mut self,
            a: burn_tt::BufferId,
            b: burn_tt::BufferId,
            ids: burn_tt::BufferId,
            row_k: [usize; 2],
            block: usize,
            mode: tt_kernels::tensor::Routed,
            fidelity: Option<tt_kernels::matmul::Fidelity>,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let f = fidelity.unwrap_or(self.config.fidelity);
            self.buffers
                .matmul_routed(&mut self.session, a, b, ids, row_k, block, mode, f)
        }
        fn matmul_routed_many(
            &mut self,
            a: burn_tt::BufferId,
            bs: &[burn_tt::BufferId],
            ids: burn_tt::BufferId,
            row_k: [usize; 2],
            block: usize,
            mode: tt_kernels::tensor::Routed,
            fidelity: Option<tt_kernels::matmul::Fidelity>,
        ) -> Result<Vec<(burn_tt::BufferId, [usize; 2])>, TtError> {
            let f = fidelity.unwrap_or(self.config.fidelity);
            self.buffers
                .matmul_routed_many(&mut self.session, a, bs, ids, row_k, block, mode, f)
        }
        fn matmul_grouped(
            &mut self,
            a: burn_tt::BufferId,
            b: burn_tt::BufferId,
            pid: burn_tt::BufferId,
            block: usize,
            mode: tt_kernels::tensor::Routed,
            fidelity: Option<tt_kernels::matmul::Fidelity>,
            skip: Option<usize>,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let f = fidelity.unwrap_or(self.config.fidelity);
            self.buffers
                .matmul_grouped(&mut self.session, a, b, pid, block, mode, f, skip)
        }
        fn matmul_grouped_dense(
            &mut self,
            a: burn_tt::BufferId,
            b: burn_tt::BufferId,
            pid: burn_tt::BufferId,
            block: usize,
            mode: tt_kernels::tensor::Routed,
            fidelity: Option<tt_kernels::matmul::Fidelity>,
            skip: Option<usize>,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let f = fidelity.unwrap_or(self.config.fidelity);
            self.buffers
                .matmul_grouped_dense(&mut self.session, a, b, pid, block, mode, f, skip)
        }
        fn moe_grouped_fused(
            &mut self,
            x: burn_tt::BufferId,
            page_rows: burn_tt::BufferId,
            wp: burn_tt::BufferId,
            gate: burn_tt::BufferId,
            up: burn_tt::BufferId,
            down: burn_tt::BufferId,
            pid: burn_tt::BufferId,
            block: usize,
            fidelity: Option<tt_kernels::matmul::Fidelity>,
            h_bf16: bool,
            skip: Option<usize>,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let f = fidelity.unwrap_or(self.config.fidelity);
            self.buffers.moe_grouped_fused(
                &mut self.session,
                x,
                page_rows,
                wp,
                gate,
                up,
                down,
                pid,
                block,
                f,
                h_bf16,
                skip,
            )
        }
        fn hyper_write_norm(
            &mut self,
            x: burn_tt::BufferId,
            y: burn_tt::BufferId,
            w: burn_tt::BufferId,
            scale: burn_tt::BufferId,
            streams: usize,
            eps: f32,
        ) -> Result<Vec<(burn_tt::BufferId, [usize; 2])>, TtError> {
            self.buffers
                .hyper_write_norm(&mut self.session, x, y, w, scale, streams, eps)
        }
        fn sum_norm_add(
            &mut self,
            ids: &[burn_tt::BufferId],
            eps: [f32; 2],
            then: Option<tt_kernels::tensor::Elem>,
        ) -> Result<Vec<(burn_tt::BufferId, [usize; 2])>, TtError> {
            self.buffers.sum_norm_add(&mut self.session, ids, eps, then)
        }
        fn grouped_filter(
            &mut self,
            ids: &[burn_tt::BufferId],
            shape: burn_tt::GroupedFilter,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.grouped_filter(&mut self.session, ids, shape)
        }
        fn hyper_read_mix(
            &mut self,
            m_low: burn_tt::BufferId,
            w_up: burn_tt::BufferId,
            xn: burn_tt::BufferId,
            streams: usize,
            fidelity: Option<tt_kernels::matmul::Fidelity>,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let f = fidelity.unwrap_or(self.config.fidelity);
            self.buffers
                .hyper_read_mix(&mut self.session, m_low, w_up, xn, streams, f)
        }
        fn select_dense(
            &mut self,
            slots: burn_tt::BufferId,
            table: [usize; 2],
            indices: burn_tt::BufferId,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .select_dense(&mut self.session, slots, table, indices)
        }
        fn combine_dense(
            &mut self,
            slots: burn_tt::BufferId,
            table: [usize; 2],
            picks: burn_tt::BufferId,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .combine_dense(&mut self.session, slots, table, picks)
        }
        fn route_pages(
            &mut self,
            ids: burn_tt::BufferId,
            experts: usize,
            zeros: burn_tt::Zeros,
        ) -> Result<Vec<(burn_tt::BufferId, [usize; 2])>, TtError> {
            self.buffers.route_pages(
                &mut self.session,
                ids,
                experts,
                burn_tt::one_card_unused(zeros),
                (zeros == burn_tt::Zeros::Halves).then_some(experts / 2),
            )
        }
        fn scan(
            &mut self,
            a: burn_tt::BufferId,
            op: tt_kernels::sfpu::scan::ScanOp,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.scan(&mut self.session, a, op)
        }
        fn sort_planes(
            &mut self,
            a: burn_tt::BufferId,
            spec: tt_kernels::sfpu::sort::Spec,
        ) -> Result<burn_tt::SortedBuffers, TtError> {
            self.buffers.sort_planes(&mut self.session, a, spec)
        }
        fn slice_rows(
            &mut self,
            a: burn_tt::BufferId,
            first: usize,
            rows: usize,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.slice_rows(a, first, rows)
        }
        fn matmul_dram_batched(
            &mut self,
            a: burn_tt::BufferId,
            b: burn_tt::BufferId,
            items: &[(burn_tt::Block, burn_tt::Block)],
            mkn: [usize; 3],
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let c = &self.config;
            self.buffers.matmul_batched(
                &mut self.session,
                a,
                b,
                items,
                mkn,
                c.route,
                c.fidelity,
                c.budget,
                tt_kernels::session::BatchedLayout::STACKED,
            )
        }
        fn supports_batched_layout(&self) -> bool {
            true
        }
        fn matmul_dram_batched_layout(
            &mut self,
            a: burn_tt::BufferId,
            b: burn_tt::BufferId,
            items: &[(burn_tt::Block, burn_tt::Block)],
            mkn: [usize; 3],
            layout: tt_kernels::session::BatchedLayout,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let c = &self.config;
            self.buffers.matmul_batched(
                &mut self.session,
                a,
                b,
                items,
                mkn,
                c.route,
                c.fidelity,
                c.budget,
                layout,
            )
        }
        fn delta_blocks(
            &mut self,
            operands: [burn_tt::BufferId; 8],
            in_place: bool,
            items: &[tt_kernels::delta_blocks::Item],
            out: [usize; 2],
            dims: [usize; 2],
        ) -> Result<Vec<(burn_tt::BufferId, [usize; 2])>, TtError> {
            let c = &self.config;
            self.buffers.delta_blocks(
                &mut self.session,
                operands,
                in_place,
                items,
                out,
                dims,
                c.route,
                c.fidelity,
                c.budget,
            )
        }
        fn delta_blocks_raw(
            &mut self,
            operands: [burn_tt::BufferId; 6],
            in_place: bool,
            dims: [usize; 4],
        ) -> Result<Vec<(burn_tt::BufferId, [usize; 2])>, TtError> {
            let c = &self.config;
            self.buffers.delta_blocks_raw(
                &mut self.session,
                operands,
                in_place,
                dims,
                c.route,
                c.fidelity,
                c.budget,
            )
        }
        fn delta_rule(
            &mut self,
            operands: [burn_tt::BufferId; 6],
            in_place: bool,
            items: &[tt_kernels::delta_rule::Item],
            out: [usize; 2],
            dims: [usize; 2],
        ) -> Result<Vec<(burn_tt::BufferId, [usize; 2])>, TtError> {
            let c = &self.config;
            self.buffers.delta_rule(
                &mut self.session,
                operands,
                in_place,
                items,
                out,
                dims,
                c.route,
                c.fidelity,
                c.budget,
            )
        }
        fn attention_rows(
            &mut self,
            buffers: [burn_tt::BufferId; 4],
            items: &[tt_kernels::attention::Item],
            place: tt_kernels::attention::Placement,
            dims: [usize; 4],
            scale: f32,
            sinks: Option<[burn_tt::BufferId; 2]>,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let c = &self.config;
            self.buffers.attention_rows(
                &mut self.session,
                buffers,
                items,
                place,
                dims,
                scale,
                c.route,
                c.fidelity,
                c.budget,
                sinks,
            )
        }
        fn attention_bounded(
            &mut self,
            q: burn_tt::BufferId,
            segments: &[burn_tt::BoundedSegment],
            chains: &[tt_kernels::attention_bounded::Chain],
            dims: [usize; 3],
            out: [usize; 2],
            scale: f32,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let c = &self.config;
            self.buffers.attention_bounded(
                &mut self.session,
                q,
                segments,
                chains,
                dims,
                out,
                scale,
                c.fidelity,
                c.budget,
            )
        }
        fn attention_online(
            &mut self,
            buffers: [burn_tt::BufferId; 4],
            chains: &[tt_kernels::attention::OnlineChain],
            dims: [usize; 3],
            rows: usize,
            scale: f32,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let c = &self.config;
            self.buffers.attention_online(
                &mut self.session,
                buffers,
                chains,
                dims,
                rows,
                scale,
                c.fidelity,
                c.budget,
            )
        }
        fn attention_partials(
            &mut self,
            buffers: [burn_tt::BufferId; 5],
            items: &[tt_kernels::attention::BlockItem],
            index: Option<(burn_tt::BufferId, usize)>,
            dims: [usize; 4],
            layout: [usize; 2],
            rows: usize,
            scale: f32,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            let c = &self.config;
            self.buffers.attention_partials(
                &mut self.session,
                buffers,
                items,
                index,
                dims,
                layout,
                rows,
                scale,
                c.fidelity,
                c.budget,
            )
        }
        fn repack(
            &mut self,
            a: burn_tt::BufferId,
            sources: &[[usize; 2]],
            dims: [usize; 2],
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.repack(&mut self.session, a, sources, dims)
        }
        fn copy_blocks(
            &mut self,
            a: burn_tt::BufferId,
            moves: &[burn_tt::BlockMove],
            dims: [usize; 2],
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.copy_blocks(&mut self.session, a, moves, dims)
        }
        fn zeros_dram(
            &mut self,
            dims: [usize; 2],
            elem: tt_kernels::tensor::Elem,
            bf16: bool,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.zeros(&mut self.session, dims, elem, bf16)
        }
        fn random_dram(
            &mut self,
            dims: [usize; 2],
            draw: burn_tt::Draw,
            base: u64,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.random(&mut self.session, dims, draw, base)
        }
        fn gather_indexed(
            &mut self,
            input: burn_tt::BufferId,
            indices: burn_tt::BufferId,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .gather_indexed(&mut self.session, input, indices)
        }
        fn select_rows(
            &mut self,
            table: burn_tt::BufferId,
            indices: burn_tt::BufferId,
            block: usize,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .select_rows(&mut self.session, table, indices, block)
        }
        fn select_taps(
            &mut self,
            table: burn_tt::BufferId,
            indices: burn_tt::BufferId,
            zero_row: bool,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .select_taps(&mut self.session, table, indices, zero_row)
        }
        fn repack_many(
            &mut self,
            inputs: &[burn_tt::BufferId],
            sources: &[(usize, [usize; 2])],
            dims: [usize; 2],
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .repack_many(&mut self.session, inputs, sources, dims)
        }
        fn fold_row(
            &mut self,
            a: burn_tt::BufferId,
            dims: [usize; 2],
            fill: u32,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.fold_row(&mut self.session, a, dims, fill)
        }
        fn spread_cols(
            &mut self,
            a: burn_tt::BufferId,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.spread_cols(&mut self.session, a)
        }
        fn eltwise_spread(
            &mut self,
            op: tt_kernels::tensor::Eltwise,
            a: burn_tt::BufferId,
            b: Option<burn_tt::BufferId>,
            c: Option<burn_tt::BufferId>,
            spread: [usize; 2],
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .eltwise_spread(&mut self.session, op, a, b, c, spread)
        }
        fn split_row(
            &mut self,
            a: burn_tt::BufferId,
            s: tt_kernels::tensor::RowSplit,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.split_row(&mut self.session, a, s)
        }
        fn read_view(
            &mut self,
            a: burn_tt::BufferId,
            first_col: usize,
            rows: usize,
            cols: usize,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.read_view(a, first_col, rows, cols)
        }
        fn gather_rows(
            &mut self,
            sources: &[burn_tt::BufferId],
            rows: &[(usize, usize)],
            cols: usize,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .gather_rows(&mut self.session, sources, rows, cols)
        }
        fn pick_columns(
            &mut self,
            input: burn_tt::BufferId,
            indices: burn_tt::BufferId,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.pick_columns(&mut self.session, input, indices)
        }
        fn select_add_rows(
            &mut self,
            t: burn_tt::BufferId,
            indices: burn_tt::BufferId,
            value: burn_tt::BufferId,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .select_add_rows(&mut self.session, t, indices, value)
        }
        fn rows_add(
            &mut self,
            t: burn_tt::BufferId,
            indices: &[usize],
            value: burn_tt::BufferId,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.rows_add(&mut self.session, t, indices, value)
        }
        fn assign_rows(
            &mut self,
            t: burn_tt::BufferId,
            value: burn_tt::BufferId,
            rows: &[(usize, usize)],
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers.assign_rows(&mut self.session, t, value, rows)
        }
        fn scatter_rows(
            &mut self,
            table: burn_tt::BufferId,
            indices: burn_tt::BufferId,
            values: burn_tt::BufferId,
            column: bool,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            self.buffers
                .scatter_rows(&mut self.session, table, indices, values, column)
        }
        fn scatter_rows_into(
            &mut self,
            table: burn_tt::BufferId,
            indices: burn_tt::BufferId,
            values: burn_tt::BlockArg,
            column: bool,
            repeats: tt_kernels::index::Repeats,
        ) -> Result<(), TtError> {
            let s = &mut self.session;
            self.buffers
                .scatter_rows_into(s, table, indices, values, column, repeats)
        }
        fn scatter_row_segments_into(
            &mut self,
            table: burn_tt::BufferId,
            indices: burn_tt::BufferId,
            values: burn_tt::BlockArg,
        ) -> Result<(), TtError> {
            self.buffers
                .scatter_row_segments_into(&mut self.session, table, indices, values)
        }
        fn write_row_runs(
            &mut self,
            table: burn_tt::BufferId,
            src: burn_tt::BufferId,
            runs: &[(usize, usize, usize)],
        ) -> Result<(), TtError> {
            self.buffers
                .write_row_runs(&mut self.session, table, src, runs)
        }
        fn device_traffic(&mut self) -> Option<tt_device::Traffic> {
            Some(self.session.device().traffic())
        }
        fn begin_trace(&mut self) -> Result<(), TtError> {
            self.buffers.begin_trace(&mut self.session)
        }
        fn end_trace(&mut self) -> Result<u64, TtError> {
            self.buffers.end_trace(&mut self.session)
        }
        fn begin_trace_planned(&mut self, key: u64) -> Result<bool, TtError> {
            self.buffers.begin_trace_planned(&mut self.session, key)
        }
        fn begin_trace_cached(&mut self, key: u64) -> Result<bool, TtError> {
            self.buffers.begin_trace_cached(&mut self.session, key)
        }
        fn begin_trace_planning(&mut self) -> Result<(), TtError> {
            self.buffers.begin_trace_planning(&mut self.session)
        }
        fn set_residency(&mut self, bytes: u64) -> Result<(), TtError> {
            self.session.set_residency(bytes);
            Ok(())
        }
        fn probe_captures(&mut self) -> Result<u64, TtError> {
            Ok(self.session.probe_captures())
        }
        fn probe_nc_waits(&mut self) -> Result<Vec<[u32; 8]>, TtError> {
            Ok(self.session.probe_nc_waits()?)
        }
        fn has_pending_plan(&mut self) -> Result<bool, TtError> {
            Ok(self.session.has_pending_plan())
        }
        fn clear_unprotected_programs(&mut self) -> Result<(), TtError> {
            Ok(self.session.clear_unprotected_programs()?)
        }
        fn run_trace(
            &mut self,
            trace: u64,
            input: burn_tt::BufferId,
            values: &[f32],
            output: burn_tt::BufferId,
        ) -> Result<burn_tt::TraceRun, TtError> {
            self.buffers
                .run_trace(&mut self.session, trace, input, values, output)
        }
        fn release_trace(&mut self, trace: u64) {
            self.buffers.release_trace(&mut self.session, trace)
        }
        fn snapshot_state(&mut self) -> Result<Vec<u8>, TtError> {
            self.buffers.snapshot_state(&mut self.session)
        }
        fn take_snapshot(&mut self, start: &[u8]) -> Result<burn_tt::EngineSnapshot, TtError> {
            self.buffers.take_snapshot(&mut self.session, start, &[])
        }
        fn put_snapshot(
            &mut self,
            start: &[u8],
            state: &[u8],
            contents: &[u8],
        ) -> Result<(), TtError> {
            let (b, s) = (&mut self.buffers, &mut self.session);
            let read = b.read_snapshot(s, start, state, contents.len(), &[])?;
            b.put_read(s, read, contents)
        }
        fn set_op_label(&mut self, label: &'static str) {
            self.session.set_op_label(label);
        }
        fn set_op_section(&mut self, section: &'static str) {
            self.session.set_op_section(section);
        }
        fn trace_ops(&mut self, trace: u64) -> Result<Vec<tt_kernels::trace::OpRecord>, TtError> {
            self.buffers.trace_ops(&self.session, trace)
        }
        fn set_count_trace_bytes(&mut self, on: bool) -> Result<(), TtError> {
            self.session.set_count_trace_bytes(on);
            Ok(())
        }
        fn set_capture_reuse(&mut self, on: bool) -> Result<bool, TtError> {
            let was = self.session.capture_reuse();
            self.session.set_capture_reuse(on);
            Ok(was)
        }
        fn set_l1_region(&mut self, bytes: u64) -> Result<(), TtError> {
            self.session.set_l1_region(bytes);
            Ok(())
        }
        fn trace_footprint(
            &mut self,
            trace: u64,
        ) -> Result<Vec<Option<tt_kernels::trace::UnitFootprint>>, TtError> {
            self.buffers.trace_footprint(&self.session, trace)
        }
        fn copy_into(
            &mut self,
            src: burn_tt::BufferId,
            dst: burn_tt::BufferId,
        ) -> Result<(), TtError> {
            self.buffers.copy_into(&mut self.session, src, dst)
        }
        fn rows_to_host(&mut self, groups: &[burn_tt::RowGroup]) -> Result<Vec<Vec<u8>>, TtError> {
            self.buffers.rows_to_host(&mut self.session, groups)
        }
        fn rows_from_host(
            &mut self,
            groups: &[burn_tt::RowGroup],
            from: &[&[u8]],
        ) -> Result<(), TtError> {
            self.buffers.rows_from_host(&mut self.session, groups, from)
        }
        fn run_generic_trace(
            &mut self,
            trace: u64,
            inputs: &[(burn_tt::BufferId, burn_tt::InputPayload)],
            outputs: &[(burn_tt::BufferId, burn_tt::OutputKind)],
        ) -> Result<burn_tt::GenericTraceRun, TtError> {
            self.buffers
                .run_generic_trace(&mut self.session, trace, inputs, outputs)
        }
        fn matmul(&mut self, a: &[f32], b: &[f32], mkn: [usize; 3]) -> Result<Vec<f32>, TtError> {
            Ok(self.session.matmul(
                a,
                b,
                mkn,
                self.config.route,
                self.config.fidelity,
                self.config.budget,
            )?)
        }
    }

    move |mut serves| {
        let mut sim = match &lib {
            Some(path) => tt_ttsim::Simulator::open_path(path),
            None => tt_ttsim::Simulator::open(),
        }
        .map_err(|e| TtError::Device(format!("could not open the simulator: {e}")))?;
        let transports = sim.transports();
        if transports.len() < serves.len() {
            return Err(TtError::Device(format!(
                "{} devices asked of a {}-chip simulator build",
                serves.len(),
                transports.len()
            )));
        }
        let t = crate::harness::tensix_tile();
        let mut engines = Vec::with_capacity(serves.len());
        for transport in transports.into_iter().take(serves.len()) {
            let dev = Device::open(transport).map_err(|e| TtError::Device(e.to_string()))?;
            let session = tt_kernels::session::Session::open(
                dev,
                tt_firmware_images::ROLES,
                config
                    .tiles
                    .unwrap_or(tt_kernels::session::TileChoice::Exactly(t.x(), t.y())),
                |_, _| Ok(None),
            )
            .map_err(|e| TtError::Device(e.to_string()))?;
            let mut session = session;
            session
                .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .map_err(|e| TtError::Device(e.to_string()))?;
            engines.push(Sim {
                session,
                config,
                buffers: burn_tt::DramBuffers::default().with_elementwise_mode(config.elementwise),
            });
        }
        if serves.len() == 1 {
            let serve = serves.pop().expect("one");
            serve.serve(&mut engines[0]);
        } else {
            burn_tt::Serve::serve_together(
                serves
                    .into_iter()
                    .zip(engines.iter_mut())
                    .map(|(s, e)| (s, e as &mut dyn Engine))
                    .collect(),
            );
        }
        Ok(())
    }
}

#[cfg(feature = "silicon")]
fn attach_engine(
    device: TtDevice,
    config: Config,
) -> Result<burn_tt::AttachGuard, burn_tt::TtError> {
    // `TT_TOPOLOGY` ("0", "0,1") picks the cards, so one benchmark runs on one
    // card or several unchanged (`burn_tt::Topology`); unset, the card this
    // gate was pointed at, on the gate tile. The gate's own `tiles`, else
    // `TT_TILES` ("8", "all"), spreads one card's work over more tiles.
    let topology = match burn_tt::Topology::from_env() {
        Some(t) => t?,
        None => {
            let (x, y) = crate::backend::GATE_TILE;
            burn_tt::Topology::Single {
                card: device.chip,
                tile: burn_tt::TileChoice::Exactly(x, y),
            }
        }
    };
    let topology = match config.tiles.map(Ok).or_else(burn_tt::tiles_from_env) {
        Some(tiles) => topology.on_tiles(tiles?)?,
        None => topology,
    };
    eprintln!("topology: {topology:?}");
    let tt = burn_tt::TtConfig::default()
        .topology(topology)
        .route(config.route)
        .fidelity(config.fidelity)
        .elementwise(config.elementwise)
        .matmul(config.matmul_mode());
    let tt = match config.numerics {
        Some(numerics) => tt.numerics(numerics),
        None => tt,
    };
    burn_tt::attach_with(device, tt)
}

#[cfg(test)]
mod lock_tests {
    use super::{cards_of, cards_refusal};

    #[test]
    fn a_test_of_several_cards_opens_those_named_or_the_first() {
        assert_eq!(cards_of(2, None), Ok(vec![0, 1]));
        assert_eq!(cards_of(2, Some("2,3")), Ok(vec![2, 3]));
        assert_eq!(cards_of(2, Some("1, 0,2")), Ok(vec![1, 0]));
        for (named, why) in [
            ("1", "opens 2 cards"),
            ("1,1", "named twice"),
            ("1,x", "not card numbers"),
            ("", "not card numbers"),
        ] {
            assert!(
                cards_of(2, Some(named)).is_err_and(|e| e.contains(why)),
                "{named}"
            );
        }
    }

    /// Two cards under a single-card lock are refused on silicon; one card, `all`, no lock or the
    /// simulator are not.
    #[test]
    fn a_two_card_test_is_refused_under_a_single_card_lock() {
        assert!(cards_refusal(true, 2, Some("1")).is_some_and(|r| r.contains("tt-lock.sh all")));
        assert!(cards_refusal(true, 4, Some("0")).is_some());
        assert_eq!(cards_refusal(true, 1, Some("0")), None);
        assert_eq!(cards_refusal(true, 2, Some("all")), None);
        assert_eq!(cards_refusal(true, 2, None), None);
        assert_eq!(cards_refusal(false, 2, Some("1")), None);
    }
}
