//! Opening a chip for compute and handing it back: finding the tiles, starting each one's roles, and GDDR.

use tt_device::tlb::WindowKind;
use tt_device::{Device, Transport, TransportError};
use tt_isa::noc::grid::Tensix;
use tt_isa::noc::{Noc0, NocCoord};
use tt_isa::tensix::{self, Core};

use super::barrier_wait::release_rects;
use super::capture::next_serial;
use super::recovery::restart_roles_or_wedged;
use super::submit::std_hash;
use super::tuning::{
    prefetch_anchor_from_env, residency_region_from_env, residency_rows_from_env, units_from_env,
};
use super::{
    refuse_retired_settings, reset_tile, restart_roles, unwedge_tile, DataflowStats, DramState,
    HostTimes, Session, SessionError, Spread, Tilize, Unit, PREFETCH_UNITS, RESIDENCY_REGION,
    THIN_STREAM_UNITS, THIN_STREAM_UNITS_BF16,
};
use crate::program_cache::ProgramCache;
use crate::runtime::{self, RoleImages, RunError};
use crate::tensor::{self, DramAlloc, TensorError};
use crate::trace::TraceError;

/// Every baby RISC-V held in reset: what the cleanup write leaves behind, and
/// the resting state between runs.
///
/// Assembled from `Core`'s own bits so it cannot drift from `set_core_reset`.
pub const ALL_BABIES_HELD: u32 = Core::B.soft_reset_mask()
    | Core::T0.soft_reset_mask()
    | Core::T1.soft_reset_mask()
    | Core::T2.soft_reset_mask()
    | Core::NC.soft_reset_mask();

/// Which of this chip's Tensix tiles a session computes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileChoice {
    /// This one, or an error if the chip does not have it.
    Exactly(u8, u8),
    /// The first surviving tile in translated order (lowest column, then row).
    First,
    /// The first `n` surviving tiles, row by row (`grid::Tensix::tiles`), or
    /// an error if the chip has fewer.
    Count(usize),
    /// Every surviving tile.
    All,
    /// A rectangle of the grid: the first `cols` surviving tiles of each of the first `rows` tile
    /// rows, row by row, so the session's units are a `rows x cols` grid
    /// (`crate::tile_op::distribute::grid_of`; roadmap W2's multicast products). An error if the
    /// chip has fewer, or if any of them is wedged: a hole would break the grid.
    Rect { cols: usize, rows: usize },
}

/// Try `candidates` in order until `want` of them pass `probe`, returning
/// those that passed and those that did not. `probe` says whether a tile came
/// out of reset (`Ok(false)`: wedged, skipped); its error ends the search.
pub(super) fn healthy_tiles<C: Copy, E>(
    candidates: &[C],
    want: usize,
    mut probe: impl FnMut(C) -> Result<bool, E>,
) -> Result<(Vec<C>, Vec<C>), E> {
    let (mut good, mut bad) = (Vec::new(), Vec::new());
    for &c in candidates {
        if good.len() == want {
            break;
        }
        if probe(c)? {
            good.push(c);
        } else {
            bad.push(c);
        }
    }
    Ok((good, bad))
}

/// This chip's Tensix grid, asked of the ARC.
///
/// Touches only the ARC tile, whose coordinate means the same thing whether or
/// not translation is on, so it is safe before anything else is known. On the
/// simulator, [`Tensix::FULL`]: ttsim models an unharvested chip (row 35) and no
/// telemetry.
pub fn tensix_grid<T: Transport>(dev: &mut Device<T>) -> Result<Tensix, TransportError> {
    if dev.transport().is_simulated() {
        return Ok(Tensix::FULL);
    }
    let w = dev.alloc_window(WindowKind::TwoMib)?;
    dev.tensix_grid(&w)
}

impl Session<tt_kmd::Kmd> {
    /// Open `/dev/tenstorrent/{index}` for compute, holding the card's driver
    /// lock until the session drops ([`SessionError::CardBusy`] if another
    /// session has it), with the driver's cleanup write as step 3: the first tile's on this descriptor, every further
    /// tile's on a descriptor of its own, since the driver keeps one per
    /// descriptor.
    pub fn open_card(
        index: u16,
        images: RoleImages<'static>,
        choice: TileChoice,
    ) -> Result<Self, SessionError> {
        let kmd = tt_kmd::Kmd::open(index)?;
        // Before anything is written to the card: a second session resetting
        // tiles under a running one would corrupt both. The lock lives as long
        // as `kmd`'s descriptor, which the `Device` and so the session keep.
        if !kmd.lock_card()? {
            return Err(SessionError::CardBusy { card: index });
        }
        let dev = Device::open(kmd)?;
        let mut first = true;
        Self::open(dev, images, choice, |kmd, tile| {
            let (x, y) = (tile.x(), tile.y());
            if std::mem::take(&mut first) {
                kmd.set_cleanup_write(x, y, 0, tensix::SOFT_RESET_0, ALL_BABIES_HELD)?;
                return Ok(None);
            }
            let extra = tt_kmd::CleanupWrite::register(
                index,
                x,
                y,
                0,
                tensix::SOFT_RESET_0,
                ALL_BABIES_HELD,
            )?;
            Ok(Some(Box::new(extra)))
        })
    }
}

impl<T: Transport> Session<T> {
    /// Bring `dev` up for compute on the tiles `choice` names.
    ///
    /// `register_cleanup` is step 3: given the transport and a chosen tile, it
    /// arranges for [`ALL_BABIES_HELD`] to be written to the tile's
    /// `SOFT_RESET_0` however the process ends, returning whatever must be
    /// kept alive for that to stay true. It is called once per tile, only once
    /// every tile is known to exist. [`Session::open_card`] supplies the
    /// driver's.
    pub fn open(
        mut dev: Device<T>,
        images: RoleImages<'static>,
        choice: TileChoice,
        mut register_cleanup: impl FnMut(
            &mut T,
            NocCoord<Noc0>,
        ) -> Result<
            Option<Box<dyn std::any::Any + Send>>,
            TransportError,
        >,
    ) -> Result<Self, SessionError> {
        refuse_retired_settings(|variable| std::env::var(variable).ok())?;
        let grid = tensix_grid(&mut dev)?;
        let have = grid.tile_count();
        // The tiles to try, in order, how many to keep, and whether a wedged
        // one is an error (a tile named exactly) or skipped with a warning.
        let (candidates, want, strict): (Vec<(u8, u8)>, usize, bool) = match choice {
            TileChoice::Exactly(x, y) => (vec![(x, y)], 1, true),
            TileChoice::First => {
                let mut all: Vec<(u8, u8)> = grid.tiles::<Noc0>().map(|t| (t.x(), t.y())).collect();
                all.sort_unstable();
                (all, 1, false)
            }
            TileChoice::Count(n) if n == 0 || n > have => {
                return Err(SessionError::TooFewTiles { asked: n, have })
            }
            TileChoice::Count(n) => (
                grid.tiles::<Noc0>().map(|t| (t.x(), t.y())).collect(),
                n,
                false,
            ),
            TileChoice::All => (
                grid.tiles::<Noc0>().map(|t| (t.x(), t.y())).collect(),
                usize::MAX,
                false,
            ),
            TileChoice::Rect { cols, rows } => {
                let all: Vec<(u8, u8)> = grid.tiles::<Noc0>().map(|t| (t.x(), t.y())).collect();
                let mut ys: Vec<u8> = all.iter().map(|t| t.1).collect();
                ys.dedup();
                let picked: Vec<(u8, u8)> = ys
                    .iter()
                    .take(rows)
                    .flat_map(|&y| all.iter().filter(move |t| t.1 == y).take(cols))
                    .copied()
                    .collect();
                if cols == 0 || rows == 0 || picked.len() != cols * rows {
                    return Err(SessionError::TooFewTiles {
                        asked: cols * rows,
                        have: picked.len(),
                    });
                }
                (picked, cols * rows, true)
            }
        };
        for &(x, y) in &candidates {
            if !grid.contains(x, y) {
                return Err(SessionError::NoSuchTile {
                    x,
                    y,
                    columns: grid.columns().collect(),
                });
            }
        }
        let math = crate::sfpu::approx::MathMode::from_env().map_err(SessionError::Math)?;
        let mut session = Session {
            dataflow: DataflowStats::default(),
            dev,
            units: Vec::new(),
            grid,
            images,
            profile: runtime::Profile::default(),
            pipeline: true,
            spread: Spread::All,
            capture_spread: None,
            matmul_k_block_limit: None,
            thin_matmul_reads: true,
            packed_thin_a: true,
            stacked_a: true,
            packed_rms: true,
            rms_divide: true,
            prefetch_keeps_units: true,
            packed_twins_on: true,
            twins: Vec::new(),
            constant_twins: Vec::new(),
            stale_twins: Vec::new(),
            volatile_twins: Vec::new(),
            capture_twins: Vec::new(),
            // `TT_BARRIER_RELEASE=0`: every unit polls unit 0's counter, as before.
            barrier_release: std::env::var("TT_BARRIER_RELEASE").map_or(true, |v| v != "0"),
            weight_stream: std::env::var("TT_WEIGHT_STREAM").map_or(true, |v| v != "0"),
            // B arrives at once and waits later (docs/learnings/streaming-dataflow-architecture.md).
            split_barriers: crate::dm::SPLIT_BARRIERS_DEFAULT,
            // `TT_BARRIER_PRUNE=0`: a capture keeps every barrier.
            barrier_prune: std::env::var("TT_BARRIER_PRUNE").map_or(true, |v| v != "0"),
            last_prune: None,
            release_rects: None,
            streamed_k: true,
            weight_prefetch: true,
            // `TT_PREFETCH_UNITS=<n>`: a development knob for the sweep of
            // `docs/guide/matmul.md`.
            prefetch_units: units_from_env("TT_PREFETCH_UNITS", PREFETCH_UNITS),
            // `TT_STREAM_PREFETCH=0` turns it off.
            stream_prefetch: std::env::var("TT_STREAM_PREFETCH").map_or(true, |v| v != "0"),
            softmax_mode: crate::softmax::Mode::default(),
            // `TT_MATMUL_BLOCK=off|auto|measured|mb,kq,nb`, `measured` when unset
            // (`docs/guide/matmul.md`, `docs/learnings/dataflow-compiler.md`).
            block_stream: tensor::BlockStream::from_env(),
            reuse: tensor::Reuse::Off,
            block_scores: None,
            measurement: true,
            pending_flops: 0,
            pending_flop_phases: 0,
            pending_sfpu_flops: 0,
            // `TT_STREAM_PREFETCH_UNITS=<n>`: as `TT_PREFETCH_UNITS`.
            stream_prefetch_units: units_from_env("TT_STREAM_PREFETCH_UNITS", PREFETCH_UNITS),
            // `TT_PREFETCH_ANCHOR=last|own-oldest`: a development knob for
            // `docs/guide/matmul.md`.
            anchor_mode: prefetch_anchor_from_env(),
            prefetch_anchor: Vec::new(),
            // The product's own units read their first job's `B` ahead too; `TT_BUSY_PREFETCH=0`
            // turns it off. On by default since NC stopped draining B's prefetch ID at a list's end
            // (`docs/learnings/performance-log.md`): a 1.7B step 19.51 -> 18.40 ms at the
            // prefetch cap of 2 (`dm::PREFETCH_CAP_DEFAULT`), nothing measured slower.
            busy_prefetch: std::env::var("TT_BUSY_PREFETCH").map_or(true, |v| v != "0"),
            // On by default since 2026-11-04 (`docs/guide/storage-formats.md`): a
            // 1.7B decode step ~10% faster on card 1, bit for bit, with prefill, eager blocks and
            // GDDR unchanged (the weight held once). `TT_WEIGHT_COLUMNS=0` turns it off.
            column_weights: std::env::var("TT_WEIGHT_COLUMNS").map_or(true, |v| v != "0"),
            // On by default since 2026-11-07 (`docs/guide/matmul.md`; the
            // owner's call over its narrow kill): a 1.7B decode step 10.04 / 11.20 ->
            // 9.82 / 10.98 ms on card 1, bit for bit. `TT_EVEN_DEAL=0` turns it off.
            even_deal: std::env::var("TT_EVEN_DEAL").map_or(true, |v| v != "0"),
            // On by default since 2026-10-29 (`docs/learnings/performance-log.md`): a 1.7B step
            // 11.32 / 12.69 -> 10.95 / 12.16 ms at 32 / 256 tokens on card 1, bit for bit;
            // `TT_READ_AHEAD_EARLY=0` turns it off.
            read_ahead_early: std::env::var("TT_READ_AHEAD_EARLY").map_or(true, |v| v != "0"),
            busy_anchor: None,
            busy_moves: Vec::new(),
            prefetch_lists: Vec::new(),
            prefetch_waits: Vec::new(),
            // `TT_L1_REGION=<bytes>`: captures keep that much of each unit's `DATA` arena, at its
            // top, for a persistent region (`docs/guide/l1-residency.md`).
            l1_region: std::env::var("TT_L1_REGION")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
            // Captures that can run twice are planned (`docs/guide/l1-residency.md`), each
            // region what its plan uses, at most 96 KiB, unless `TT_RESIDENCY=0`;
            // `TT_RESIDENCY_REGION=<bytes>` keeps that many in both passes instead,
            // for measurement.
            residency_region: match (
                std::env::var("TT_RESIDENCY").is_ok_and(|v| v == "0"),
                residency_region_from_env(),
            ) {
                (true, _) => 0,
                (false, fixed) => fixed.unwrap_or(RESIDENCY_REGION),
            },
            residency_fixed: residency_region_from_env().is_some(),
            capture_reuse: std::env::var("TT_CAPTURE_REUSE").is_ok_and(|v| v == "1"),
            scratch_sharing: false,
            lend: None,
            outlived: Default::default(),
            left_in_scratch: Default::default(),
            lent: false,
            scratch_due: Default::default(),
            mover_restore: !std::env::var("TT_MOVER_RESTORE").is_ok_and(|v| v == "0"),
            trace_piece_bytes: None,
            program_segments: true,
            cleared: Default::default(),
            scattered: Default::default(),
            uncleared: "no clear since the session opened",
            paused_protected: Vec::new(),
            mover_restored_bytes: 0,
            kept_replays: 0,
            moved_replays: 0,
            stored_restores: 0,
            probe_planned_region: None,
            planned_base: None,
            serial: next_serial(),
            claimed_by: None,
            residency_rows: residency_rows_from_env(),
            residency_drop: std::env::var("TT_RESIDENCY_DROP").map_or(true, |v| v != "0"),
            last_plan: None,
            last_graph: None,
            plans: Default::default(),
            plan_store: None,
            plan_names: Default::default(),
            spread_by_plan: false,
            captures: 0,
            l1_writes: Default::default(),
            // A region with too little room at `DATA`'s top goes above it, unless
            // `TT_TRACE_ARENA=0` (`docs/guide/l1-residency.md`).
            trace_arena: std::env::var("TT_TRACE_ARENA").map_or(true, |v| v != "0"),
            ttinsn: std::env::var("TT_TTINSN").map_or(true, |v| v != "0"),
            mover_arena: tt_isa::l1::DATA,
            pending_shape: 0,
            pending_allocs: 0,
            resident_matmul_a: true,
            unpack_transposed_b: true,
            derived_fidelity: std::env::var("TT_DERIVED_FIDELITY").is_ok_and(|v| v == "1"),
            rows_write: None,
            dense_build: None,
            thin_stream_units: true,
            // `TT_THIN_STREAM_UNITS=<n>`: as `TT_PREFETCH_UNITS`.
            thin_stream_count: units_from_env("TT_THIN_STREAM_UNITS", THIN_STREAM_UNITS),
            // `TT_THIN_STREAM_UNITS_BF16=<n>`: as `TT_THIN_STREAM_UNITS`, for a stored BF16 `B`.
            thin_stream_count_bf16: units_from_env(
                "TT_THIN_STREAM_UNITS_BF16",
                THIN_STREAM_UNITS_BF16,
            ),
            host: HostTimes::new(),
            staging: None,
            host_dma: true,
            unbarriered: false,
            last_dense_dealt: None,
            probe_scratch: None,
            op_label: "",
            op_section: "",
            pin_first: false,
            deal_seed: None,
            spread_capture: false,
            staging_at: 0,
            staging_busy: false,
            tilize: Tilize::Host,
            pipelined: 0,
            profile_roles: true,
            drains: 0,
            restored_bytes: 0,
            dram: None,
            profiling: None,
            profiler: None,
            count_trace_bytes: false,
            profile_drained: Vec::new(),
            profile_drain_time: std::time::Duration::ZERO,
            probe_generation: 0,
            defer_sync: false,
            deferred: None,
            reloads: Vec::new(),
            unit_records: [0; 3],
            replay_ended: None,
            profile_buffer: (
                tt_isa::mailbox::TRACE_BUFFER,
                tt_isa::mailbox::TRACE_BUFFER_BYTES,
            ),
            batching: std::env::var("TT_BATCH").map_or(true, |v| v != "0"),
            math,
            barriers: 0,
            pending_frees: Vec::new(),
            paused_at: Vec::new(),
            pending_bytes: 0,
            capture: None,
            traces: Default::default(),
            next_trace: 0,
            captures_begun: 0,
            epoch: 0,
            lost: None,
            recoveries: 0,
            broken: None,
            _cleanup: Vec::new(),
        };
        let (_, wedged) = healthy_tiles(&candidates, want, |(x, y)| {
            let tile = NocCoord::new(x, y).expect("a grid tile is a NoC coordinate");
            session
                ._cleanup
                .extend(register_cleanup(session.dev.transport(), tile)?);
            session.units.push(Unit {
                tile,
                resident: None,
                mover: None,
                steps: 0,
                lists: 0,
                programs: ProgramCache::new(tt_isa::l1::PROGRAM_CACHE),
                queued: Default::default(),
                nc: None,
                barrier_seen: 0,
                recovered: false,
            });
            match session.prepare_unit(session.units.len() - 1) {
                Ok(()) => Ok(true),
                Err(e @ RunError::Wedged { .. }) if !strict => {
                    eprintln!("session: {e}; skipped");
                    session.units.pop();
                    Ok(false)
                }
                Err(e) => Err(SessionError::Reset(e)),
            }
        })?;
        let tiles: Vec<(u8, u8)> = session
            .units
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        session.release_rects = release_rects(&session.grid, &tiles);
        let asked = if want == usize::MAX { 1 } else { want };
        if session.units.len() < asked {
            return Err(SessionError::TooFewHealthy {
                asked,
                healthy: session.units.len(),
                wedged,
            });
        }
        // Host state only until a mover starts (`ensure_unit` hands it the window).
        let reuse = tensor::Reuse::from_env();
        if reuse != tensor::Reuse::Off {
            session
                .set_operand_reuse(reuse)
                .expect("no mover has started, so the window is the host's alone");
        }
        Ok(session)
    }

    /// Put every tile back to a known state: step 4 again, then the role
    /// images loaded and left resident.
    pub fn prepare(&mut self) -> Result<(), RunError> {
        self.sync_run()?;
        for u in 0..self.units.len() {
            self.prepare_unit(u)?;
        }
        Ok(())
    }

    pub(super) fn prepare_unit(&mut self, u: usize) -> Result<(), RunError> {
        let profile_roles = self.profile_roles;
        let profile_batches = self.profile_batches();
        let Session {
            dev,
            units,
            images,
            epoch,
            ..
        } = self;
        let unit = &mut units[u];
        // The reset holds RISCV B too; GDDR contents survive, the mover does
        // not, and what L1 holds is no longer the host's to vouch for.
        *epoch += 1;
        unit.mover = None;
        unit.nc = None;
        unit.programs.clear();
        if let Some(r) = unit.resident.take() {
            r.stop(dev, images)?;
        }
        reset_tile(dev, unit.tile)?;
        let mut r = match restart_roles_or_wedged(dev, unit.tile, images) {
            // ttsim has no backend pulse (divergence row 16), the half of the
            // recovery that takes the fed banks back: there the tile would
            // compute from them, wrongly. It stays an error.
            Err(e @ RunError::Wedged { .. }) if dev.transport().is_simulated() => return Err(e),
            Err(RunError::Wedged { .. }) => {
                let (x, y) = (unit.tile.x(), unit.tile.y());
                let fed = unwedge_tile(dev, unit.tile, images)?;
                let again = restart_roles(dev, unit.tile, images);
                eprintln!(
                    "session: tile ({x},{y}) was wedged; fed its `Src` banks (the feeding run \
                     {}): {}",
                    if fed { "finished" } else { "did not finish" },
                    if again.is_ok() {
                        "recovered"
                    } else {
                        "still wedged"
                    }
                );
                again?
            }
            other => other?,
        };
        if self.profiling.is_some() {
            // What the stream held since the last drain belonged to the run
            // that failed; the profile goes on from an empty one.
            r.set_profiling(true);
            r.set_profile_roles(profile_roles);
            r.set_profile_push(self.profiler.as_ref().is_some_and(|p| p.options.push));
            r.set_profile_batches(profile_batches);
            // The buffer the profile reads (`set_profile_buffer` may have moved it).
            let (buffer, bytes) = self.profile_buffer;
            dev.configure_trace(r.window(), unit.tile, buffer, bytes)?;
        }
        unit.resident = Some(r);
        Ok(())
    }

    /// Enable GDDR with fixed resident B-reader / NC-writer compute ownership.
    /// Synchronizes queued work and rejects changes during capture. Both images must support
    /// the streaming protocol; NC is started lazily on participating tiles.
    pub fn enable_dram(
        &mut self,
        b_image: &'static [u8],
        nc_image: &'static [u8],
    ) -> Result<(), TensorError> {
        if self.capture.is_some() {
            return Err(TraceError::Capturing.into());
        }
        self.sync()?;
        use crate::channel::Channel;
        use tt_isa::dataflow::Stream;
        let mut requirements = crate::l1::Requirements::new(1);
        // The streams' counters are the channels' words; their depth is each packet's.
        let input = requirements.channel(
            "input page counters",
            &Channel::local(0, Stream::Input, 1),
            0..1,
        );
        let output = requirements.channel(
            "output page counters",
            &Channel::local(0, Stream::Output, 1),
            0..1,
        );
        let state = requirements.scratch(
            "stream cancellation, progress and waits",
            tt_isa::dataflow::TRANSFER - tt_isa::dataflow::ABORT,
            4,
            0..1,
        );
        let transfer = requirements.channel(
            "transfer page counters",
            &Channel::local(0, Stream::Transfer, 1),
            0..1,
        );
        let arena = tt_isa::l1::Region {
            name: "stream control",
            base: tt_isa::dataflow::INPUT,
            end: tt_isa::dataflow::END,
        };
        let plan = requirements
            .plan(arena)
            .map_err(|error| TensorError::Shape(error.to_string()))?;
        crate::l1::check(&requirements, &plan, arena).map_err(TensorError::Shape)?;
        if plan.addr(input) != tt_isa::dataflow::INPUT
            || plan.addr(output) != tt_isa::dataflow::OUTPUT
            || plan.addr(state) != tt_isa::dataflow::ABORT
            || plan.addr(transfer) != tt_isa::dataflow::TRANSFER
        {
            return Err(TensorError::Shape(
                "stream-control plan disagrees with firmware".into(),
            ));
        }
        if let Some(dram) = &self.dram {
            if dram.image != b_image || dram.nc_image != nc_image {
                return Err(TensorError::Shape(
                    "GDDR firmware is already configured".into(),
                ));
            }
            return Ok(());
        }
        let w4 = self.dev.alloc_window(WindowKind::FourGib)?;
        let window = self.dev.alloc_window(WindowKind::TwoMib)?;
        let dram = self.dev.dram_grid(&window)?;
        self.dram = Some(DramState {
            alloc: DramAlloc::new(&dram),
            dram,
            image: b_image,
            nc_image,
            w4,
            zero_rows: Vec::new(),
            attention_constants: Vec::new(),
            softmax_masks: Vec::new(),
            capture_zero_rows: Vec::new(),
            capture_softmax_masks: Vec::new(),
            contiguous_b: std::collections::HashMap::new(),
        });
        // Measured block choices made by earlier processes of the same build, under the same
        // firmware and knobs (`crate::cache::build`): on silicon only, where they are measured.
        if !self.is_simulated() {
            let firmware = |mut fp: crate::cache::Fingerprint| {
                for (core, bytes, at) in &self.images {
                    fp = fp.with_str(&format!("{core:?}@{at:#x}")).with(bytes);
                }
                fp.with(b_image).with(nc_image)
            };
            let fp = firmware(crate::cache::build("blocks", crate::cache::BLOCKS_VERSION));
            crate::tensor::use_block_cache(fp);
            // And what other builds timed fastest, checked before it is used.
            let lists = crate::cache::product("shortlists", crate::cache::SHORTLISTS_VERSION);
            crate::shortlist::use_file(firmware(lists));
            // The residency plans of the traces captured by name (`Session::keep_plan_as`).
            self.plan_store = crate::plan_store::PlanStore::of(
                crate::cache::build("plans", crate::plan_store::PLANS_VERSION)
                    .with_str(&fp.hex())
                    // What a dummy card planned is never a card's.
                    .with_str(if std::env::var_os("TT_DUMMY").is_some() {
                        "dummy"
                    } else {
                        "card"
                    })
                    .with(&std_hash().to_le_bytes()),
            );
        }
        Ok(())
    }

    pub fn into_device(mut self) -> Device<T> {
        let _ = self.sync();
        for u in &mut self.units {
            if let Some(r) = u.resident.take() {
                let _ = r.stop(&mut self.dev, &self.images);
            }
        }
        self.dev
    }
}
