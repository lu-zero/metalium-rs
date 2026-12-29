//! Capturing a trace: beginning one, recording what the units are sent, and ending it.

use std::sync::atomic::Ordering;

use tt_device::Transport;

use super::probes::{
    probing_background, probing_space, relocate_probe_background, PROBE_SHARE_OUTPUTS,
};
use super::program_bytes::program_meter_reset;
use super::programs::stored_program;
use super::segments::{capture_commands, Segment};
use super::Session;
use crate::runtime::{Kernel, Schedule};
use crate::tensor::{self, TensorError};
use crate::trace::{self, TraceError, TraceId};

/// The next session's [`Session::claim_thread`] number; zero is no session's.
pub(super) fn next_serial() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

std::thread_local! {
    /// The session whose open capture this thread's layouts are planned for
    /// ([`Session::claim_thread`]); zero: none yet.
    static CLAIMED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl<T: Transport> Session<T> {
    /// Add a segment about to be enqueued on unit `u` to the capture, as a
    /// replay will run it: before its kernel, the setup run [`Resident::reserve`]
    /// did for it, if any, as a kernel of its own, and `POKE`s for whatever
    /// of the roles' descriptors the stream has not set; then its entries,
    /// each `KERNEL`'s, `LAUNCH`'s and `KERNEL_WAIT`'s generation relative to
    /// the capture and the programs they name held, a packet's sections stored
    /// as streams of their own.
    ///
    /// [`Resident::reserve`]: crate::runtime::Resident::reserve
    pub(super) fn capture_segment(
        &mut self,
        u: usize,
        seg: &Segment,
        entries: &[[u32; 8]],
    ) -> Result<(), TensorError> {
        use tt_isa::dm::op;
        let mut kernel_descriptors = None;
        let mut setup = None;
        if let Some(roles) = seg.kernel_roles.first() {
            let [unpack, math, pack] = &**roles;
            let kernel = Kernel {
                restores_semaphores: true,
                mop: seg.mop,
                loops: [&seg.loops[0], &seg.loops[1], &seg.loops[2]],
                ..Kernel::new([unpack, math, pack], Schedule::Concurrent(&seg.init))
            };
            let Session { dev, units, .. } = self;
            let r = units[u].resident.as_mut().unwrap();
            let mut d = Vec::with_capacity(3);
            for t in 0..3 {
                d.push(r.queued_descriptor(dev, &kernel, t)?);
            }
            kernel_descriptors = Some((d, kernel.dst_fmt));
            setup = r.take_setup_run();
        }
        let mut held = Vec::new();
        // The setup's program placed before the unit's capture is taken out below: placing it may
        // begin a program segment (`Session::segment_break`), which the capture records.
        let setup_at = match (&setup, &kernel_descriptors) {
            (Some((_, program)), Some(_)) => {
                let at = self.place_held(u, program)?;
                held.push((self.units[u].programs.generation(), at));
                Some(at)
            }
            _ => None,
        };
        let mut out = std::mem::take(&mut self.capture.as_mut().unwrap().units[u]);
        let base = out.generation_base;
        // Where this segment's entries begin: a program segment's copies go there.
        let first = out.stream.len();
        let push_window = if self.dev.transport().is_simulated() {
            tt_isa::mailbox::SIM_PUSH_WINDOW
        } else {
            0
        };
        let result = (|| {
            if let (Some((generation, program)), Some((_, dst_fmt)), Some(at)) =
                (&setup, &kernel_descriptors, setup_at)
            {
                // As the host staged it (`Resident::begin`): thread 0 alone,
                // the others given nothing to run.
                out.poke_descriptor(
                    0,
                    &tt_isa::mailbox::Descriptor {
                        thread_index: 0,
                        dst_access_fmt: *dst_fmt,
                        push_window,
                        ..Default::default()
                    },
                );
                let (at, len) = (at as u32, program.len() as u32);
                let rel = generation.wrapping_sub(base);
                out.stream.push([op::KERNEL, rel, at, len, at, 0, at, 0]);
            }
            if let Some((descriptors, _)) = &kernel_descriptors {
                for (t, d) in descriptors.iter().enumerate() {
                    out.poke_descriptor(t, d);
                }
            }
            let relative = capture_commands(entries, base, |address| {
                let programs = &mut self.units[u].programs;
                if programs.hold(address) {
                    programs.protect(address);
                    held.push((programs.generation(), address));
                }
            })?;
            if seg.streaming {
                for (index, roles) in seg.kernel_roles.iter().enumerate() {
                    for role in 0..3 {
                        if roles[role].is_empty() {
                            continue;
                        }
                        let (words, _, hash) =
                            stored_program(roles, &seg.kernel_loops[index], role, self.ttinsn)?;
                        let address = match self.units[u].programs.place_hashed(&words, hash) {
                            Ok(crate::program_cache::Placed::Hit(address)) => address,
                            _ => {
                                return Err(TensorError::Shape(
                                    "stream body disappeared during capture".into(),
                                ))
                            }
                        };
                        let programs = &mut self.units[u].programs;
                        if programs.hold(address) {
                            programs.protect(address);
                            held.push((programs.generation(), address));
                        }
                    }
                }
                crate::dm::check_pair(&relative).map_err(|code| {
                    TensorError::Shape(format!(
                        "captured `{}` breaks the ownership rules: mover error {code}",
                        seg.what
                    ))
                })?;
                // The sections are stored with the stream when the capture ends, so a
                // trace takes one region a unit (`store_stream`); the offsets are
                // filled in then.
                let writer_at = 1 + relative[0][1] as usize;
                let mut counts = [0u32; 2];
                for (i, part) in [&relative[1..writer_at], &relative[writer_at..]]
                    .into_iter()
                    .enumerate()
                {
                    let words = trace::chunked(part);
                    out.sections_composition
                        .add(&trace::Composition::of(part, words.len()));
                    counts[i] = words.len() as u32;
                    out.pending_sections.push(words);
                }
                out.sections.extend(counts);
                out.pair_calls.push(out.stream.len());
                out.stream.push([
                    op::PAIR_CALL,
                    0,
                    0,
                    counts[0],
                    0,
                    0,
                    counts[1],
                    relative[0][3],
                ]);
            } else {
                out.stream.extend(relative);
            }
            Ok(())
        })();
        if result.is_ok() && out.program_segments > 0 {
            self.copy_programs(u, &mut out, first, &held);
        }
        if probing_space() {
            let (label, what) = (self.op_label, seg.what);
            out.program_owners
                .extend(held.iter().map(|&(_, at)| (at, label, what)));
        }
        out.held_programs.extend(held);
        self.capture.as_mut().unwrap().units[u] = out;
        result
    }

    pub(super) fn refuse_while_capturing(&self, what: &'static str) -> Result<(), TensorError> {
        match self.capture {
            Some(_) => Err(TraceError::HostTransfer(what).into()),
            None => Ok(()),
        }
    }

    /// Start capturing a trace (`crate::trace`): every op from here to
    /// [`Session::end_trace`] runs as usual and is recorded, to be run again
    /// by [`Session::replay`]. Only on a batching session. Waits for what is
    /// queued, and forgets what the host knows of the tiles' descriptors and
    /// semaphores, so the capture records all its kernels need.
    pub fn begin_trace(&mut self) -> Result<(), TensorError> {
        self.begin_capture(self.l1_region_base(), false)
    }

    /// [`Session::begin_trace`] as a residency plan pass: with residency on
    /// ([`Session::set_residency`]), the capture ends by planning which of its tensors could stay
    /// in L1, for [`Session::begin_trace_planned`] to apply to a capture of the same graph. It
    /// keeps no region (unless `TT_RESIDENCY_REGION` or [`Session::set_l1_region`]
    /// keeps one), so it is laid out as a plain capture is, and is the trace to keep if the planned
    /// capture is refused. Otherwise it is [`Session::begin_trace`].
    pub fn begin_trace_plan_pass(&mut self) -> Result<(), TensorError> {
        // Once a planned capture has held, a plan pass keeps its region: the programs of the
        // traces kept name addresses planned below it, and a pass in the whole arena held a second
        // set beside them (a model on 12 tiles filled the program cache).
        let base = match (self.l1_region_base(), self.planned_base) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        self.begin_capture(base, self.residency_region > 0)
    }

    /// [`Session::begin_trace_plan_pass`] for a caller that keeps the pass's trace only where it
    /// plans nothing ([`Session::has_pending_plan`] false after it), as burn-tt's planned capture
    /// does: where it makes a plan, its capture is neither analysed for barriers nor stored, and
    /// [`Session::end_trace`] returns a trace that holds what a stored one would until released
    /// and refuses a replay. Half the bytes a one-card residency build stored were such passes',
    /// dropped unreplayed (Qwen4's four layers: 486 of 949 MB, 10.6 s of a 56.5-s build:
    /// `docs/guide/traced-execution.md`).
    pub fn begin_trace_planning(&mut self) -> Result<(), TensorError> {
        self.begin_trace_plan_pass()?;
        if let Some(c) = self.capture.as_mut() {
            c.discard_if_planned = c.plan_pass;
        }
        Ok(())
    }

    /// Make this thread's layouts this session's. Where an open capture's ops plan (the arena's
    /// end, a ring's) and which op of its plan comes next are the thread's, not the session's, so a
    /// thread that serves two sessions calls this before each one's work: otherwise a capture
    /// opened or ended on one card moves the arena under the other's, whose ops then plan into
    /// their own persistent region, or unlike their plan. Where the session has it already,
    /// nothing changes. Between two ops only.
    ///
    /// A session worked on by several threads in turn (a mesh card's own, and the one that runs
    /// what both cards take part in) is claimed again by each: what another thread queued or
    /// opened since is not in this one's.
    pub fn claim_thread(&mut self) {
        let here = Some(std::thread::current().id());
        let claimed = std::mem::replace(&mut self.claimed_by, here) == here;
        if CLAIMED.with(|c| c.replace(self.serial)) == self.serial && claimed {
            return;
        }
        crate::l1::take_planned();
        crate::l1::set_ring_end(None);
        crate::graph::leave_planned();
        let data = tt_isa::l1::DATA.end;
        let capture = self.capture.as_ref();
        crate::l1::set_arena_end(
            capture
                .and_then(|c| c.region_base)
                .unwrap_or(data)
                .min(data),
        );
        if let Some(c) = capture.filter(|c| c.planned) {
            if let Some(applied) = &c.applied {
                crate::graph::enter_planned(applied.decisions.clone());
                crate::graph::op_queued(c.ops.len());
            }
        }
    }

    /// This session was worked on without being claimed: whichever thread claims it next takes its
    /// layouts anew ([`Session::claim_thread`]).
    pub fn unclaim(&mut self) {
        self.claimed_by = None;
    }

    /// Begin a capture whose ops plan below `region_base` (none: the whole arena).
    pub(super) fn begin_capture(
        &mut self,
        region_base: Option<u64>,
        plan_pass: bool,
    ) -> Result<(), TensorError> {
        if self.capture.is_some() {
            return Err(TraceError::Capturing.into());
        }
        if !self.batching {
            return Err(TraceError::NotBatching.into());
        }
        self.claim_thread();
        self.dram_state()?;
        // A constant's twin written since is its operand's again before the capture reads it.
        self.refresh_twins()?;
        self.capture_twins.clear();
        self.sync()?;
        for u in 0..self.units.len() {
            self.ensure_unit(u)?;
        }
        // The capture lays its programs out in a cache holding only what live traces hold (none
        // in flight: synced above). Programs left from before -- eager ops', a dropped trace's --
        // were hits wherever they lay, and the capture protects them there: a second build of
        // the 1.7B kept the dropped first build's addresses, its programs spread over the cache
        // with 122 KB free in runs of at most 7 KB, and a product's 24 KB list was refused
        // (run `1795037344`). Its first build, laid out among those of its measurements, held.
        // Laid out afresh, the 1.7B's 128-token generation also restores 0.99 MB of programs, not
        // 1.85 (27.71 -> 26.49 ms, ABBA, 2026-11-19).
        for unit in &mut self.units {
            unit.programs.clear_unheld();
        }
        let units = self
            .units
            .iter_mut()
            .map(|unit| {
                let r = unit.resident.as_mut().expect("started above");
                r.forget_tile_state();
                // A setup run before the capture is not the capture's.
                let _ = r.take_setup_run();
                trace::UnitCapture {
                    generation_base: r.generation(),
                    ..Default::default()
                }
            })
            .collect();
        // What was planned before the capture is no captured op's.
        crate::l1::take_planned_top();
        program_meter_reset();
        self.pending_flops = 0;
        self.pending_flop_phases = 0;
        self.pending_sfpu_flops = 0;
        tensor::count_products(self.profiler.is_some() || self.count_trace_bytes);
        self.captures_begun += 1;
        self.deal_seed = None;
        self.capture = Some(trace::Capture {
            epoch: self.epoch,
            serial: self.captures_begun,
            barriers_base: self.barriers,
            barriers: 0,
            barrier_ops: 0,
            units,
            freed: Vec::new(),
            ops: Vec::new(),
            failed: None,
            measured: Default::default(),
            scattered: false,
            crowded: false,
            weight_anchor: None,
            weight_units: 0,
            unit_anchors: Vec::new(),
            written: Vec::new(),
            region_base: None,
            applied: None,
            plan_mismatch: None,
            planned: false,
            plan_pass,
            plan_key: None,
            discard_if_planned: false,
            index: Default::default(),
            reuse: self.reuses_captures(),
            pooled: Vec::new(),
            pool: Default::default(),
            within: !self.paused_protected.is_empty(),
        });
        self.captures += 1;
        if let Some(background) = probing_background() {
            if let Err(e) = self.push_probe_background(background) {
                self.capture = None;
                crate::graph::leave_planned();
                return Err(e);
            }
        }
        // The capture's own tensors, for its residency plan (`crate::residency`).
        self.dram_state()?.alloc.start_log();
        if self.capture.as_ref().is_some_and(|c| c.reuse) {
            // Within a paused capture nothing is shared: its tensors may lie in that scratch now.
            let outer = self.paused_protected.is_empty();
            let free = outer && self.left_in_scratch.is_empty();
            let lend = self.lend.take().filter(|_| self.scratch_sharing && free);
            let shared = match &lend {
                Some(_) => self.shared_scratch(),
                None => Default::default(),
            };
            if outer {
                self.lent = shared.bytes() > 0;
            }
            let alloc = &mut self.dram_state()?.alloc;
            alloc.start_pool_over(&shared, lend.unwrap_or_default());
        }
        // Its ops plan below the persistent region, if it keeps one. A region above `DATA` (in the
        // trace arena, `Session::set_trace_arena`) narrows nothing: every layout, the products' `B`
        // rings too, is as it is outside a capture, a plan pass's and its planned capture's alike,
        // and the movers' lists may name the region (`docs/guide/l1-residency.md`).
        let region_base = region_base.filter(|&b| b < tt_isa::l1::TRACE_ARENA.end);
        if let Some(base) = region_base {
            crate::l1::set_arena_end(base.min(tt_isa::l1::DATA.end));
            if let Some(c) = self.capture.as_mut() {
                c.region_base = Some(base);
            }
            if base >= tt_isa::l1::DATA.end {
                if let Err(e) = self.set_mover_arena(tt_isa::l1::TRACE_ARENA) {
                    self.capture = None;
                    crate::graph::leave_planned();
                    // Nothing was allocated yet: what the pool holds is other traces'.
                    let alloc = &mut self.dram_state()?.alloc;
                    alloc.take_log();
                    alloc.take_pool();
                    self.end_sharing();
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// End the capture: wait for its ops, and store each unit's stream in
    /// GDDR. On any failure nothing is kept, and what the capture held is
    /// given back. Either way its programs are held as any trace's are from here
    /// on, no longer protected ([`ProgramCache::protect`]).
    ///
    /// [`ProgramCache::protect`]: crate::program_cache::ProgramCache::protect
    pub fn end_trace(&mut self) -> Result<TraceId, TensorError> {
        let result = self.end_trace_inner();
        self.cleared.clear();
        if result.is_ok() {
            self.scattered.clear();
        }
        self.uncleared = "a capture ended since the last clear";
        for unit in &mut self.units {
            unit.programs.unprotect_all();
        }
        for frame in &self.paused_protected {
            for (unit, addresses) in self.units.iter_mut().zip(frame) {
                for &at in addresses {
                    unit.programs.protect(at);
                }
            }
        }
        result
    }

    fn end_trace_inner(&mut self) -> Result<TraceId, TensorError> {
        self.claim_thread();
        crate::graph::leave_planned();
        // What was dropped in the capture is given back in it.
        self.reclaim()?;
        let Some(mut capture) = self.capture.take() else {
            return Err(TraceError::NotCapturing.into());
        };
        let allocs = self
            .dram
            .as_mut()
            .map(|d| d.alloc.take_log())
            .unwrap_or_default();
        capture.pool = self
            .dram
            .as_mut()
            .map(|d| d.alloc.take_pool())
            .unwrap_or_default();
        let within = capture.within;
        let outlived = capture.pool.outlived.clone();
        // Not the allocator's to take back, whoever frees them.
        self.left_in_scratch
            .extend(outlived.iter().filter_map(|o| o.0));
        // Ops after the capture plan in the whole arena again, their lists in `DATA`, and what the
        // capture's own run left in the program slots is not what the eager runtime last wrote there.
        crate::l1::set_arena_end(tt_isa::l1::DATA.end);
        crate::l1::set_ring_end(None);
        self.set_mover_arena(tt_isa::l1::DATA)?;
        for unit in &mut self.units {
            if let Some(r) = unit.resident.as_mut() {
                r.forget_program_slots();
            }
        }
        // For the startup meter.
        let pass = if capture.plan_pass {
            "plan pass"
        } else if capture.planned {
            "planned"
        } else {
            "plain"
        };
        let captured_ops = capture.ops.len();
        let mut analysed = std::time::Duration::ZERO;
        // A unit that sat out the trace's last ops waits for its last barrier at the end of
        // its stream, so a replay leaves every unit it ran on past all of its barriers.
        let last = self.barriers.wrapping_sub(capture.barriers_base);
        let ops = capture.barrier_ops;
        for u in 0..capture.units.len() {
            relocate_probe_background(&mut capture, u);
        }
        for uc in capture.units.iter_mut() {
            if !uc.stream.is_empty() && uc.barriers_accounted != ops {
                let mut wait = self.barrier_wait(last);
                wait[tt_isa::dm::BARRIER_STANDS_FOR] = ops - uc.barriers_accounted;
                uc.barriers_accounted = ops;
                uc.stream.push(wait);
                uc.closing += 1;
            }
        }
        let held: Vec<Vec<(u64, u64)>> = capture
            .units
            .iter()
            .map(|u| u.held_programs.clone())
            .collect();
        if probing_space() {
            self.space_report(&capture);
        }
        // With residency on, the plan reported is the one made below, which the capture applies.
        if crate::residency::probing() && self.residency_region == 0 {
            crate::residency::probe(&capture, &allocs);
        }
        // The L2 graph (G0): a plan pass's, kept for the passes that decide over it; with
        // `graph::probe` on, every unplanned capture's, beside the residency graph of the same
        // capture (the oracle). A planned capture's moves are rewritten into L1, which the oracle
        // does not read.
        let checking = crate::graph::checking();
        // A capture that failed is refused below: its ops are not what a replay would run.
        if !capture.planned
            && capture.failed.is_none()
            && (capture.plan_pass || crate::graph::probing() || checking)
        {
            let at = std::time::Instant::now();
            let g = crate::startup::timed(crate::startup::Stage::Analyse, || {
                crate::startup::timed(crate::startup::Stage::Graph, || {
                    crate::graph::Graph::from_records(&capture.ops, &allocs)
                })
            });
            analysed += at.elapsed();
            if crate::graph::probing() || checking {
                let oracle = crate::residency::Graph::from_capture_by_owner(&capture, &allocs);
                if checking {
                    if let Err(d) = crate::graph::check_against(&g, &oracle) {
                        let path = crate::graph::dump("probe", &g, &d);
                        panic!(
                            "TT_PROBE_L2_GRAPH: the graph disagrees ({}):\n{d}",
                            path.display()
                        );
                    }
                }
                if crate::graph::probing() {
                    crate::graph::keep(g.clone(), oracle);
                }
            }
            if capture.plan_pass {
                self.last_graph = Some(std::sync::Arc::new(g));
            }
        }
        // A planned capture is its plan's or refused; a plain one, with residency on, plans the
        // next ([`Session::begin_trace_planned`]).
        let refused = match capture.applied.clone() {
            Some(applied) if capture.planned => {
                if capture.failed.is_none() {
                    crate::startup::timed(crate::startup::Stage::Plan, || {
                        applied.verify(&capture, &allocs).err()
                    })
                } else {
                    None
                }
            }
            None if capture.planned => Some(
                capture
                    .plan_mismatch
                    .clone()
                    .unwrap_or_else(|| "the plan stopped applying".into()),
            ),
            _ => {
                if capture.plan_pass {
                    self.last_plan = if capture.failed.is_none() {
                        let _span = crate::startup::span(crate::startup::Stage::Plan);
                        self.plan_of(&capture, &allocs)
                    } else {
                        None
                    };
                }
                None
            }
        };
        // A joined op's parts held to its moves: parts that race across units refuse the trace
        // (`crate::barriers::check_parts`).
        let coords_parts: Vec<(u8, u8)> = self
            .units
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        let unordered = match capture.failed.is_none() && refused.is_none() {
            true => {
                let found = crate::barriers::check_parts(&capture, &coords_parts);
                (!found.is_empty()).then(|| found.join("\n"))
            }
            false => None,
        };
        if capture.planned {
            // Its write window ends with it; what the session's movers may read (operand reuse)
            // does not.
            self.set_l1_writes(crate::dm::L1Writes {
                window: 0..0,
                ..self.l1_writes.clone()
            })?;
        }
        let planned_base = capture
            .planned
            .then(|| capture.applied.as_ref().map(|a| a.region_base))
            .flatten();
        // A planned capture's plan, cached under its key while its captures are its own.
        let cached = capture.plan_key.map(|key| {
            (
                key,
                capture
                    .applied
                    .clone()
                    .filter(|_| refused.is_none() && unordered.is_none()),
            )
        });
        // A failed, refused, or unordered capture is never stored: skip barrier analysis,
        // pruning, digesting, stamps, traffic accounting, and GDDR writes.
        let refuse = !outlived.is_empty() && PROBE_SHARE_OUTPUTS.load(Ordering::Relaxed) != 2;
        let discarding =
            capture.failed.is_some() || refused.is_some() || unordered.is_some() || refuse;
        // A plan pass whose trace is wanted only if it plans nothing, its plan made: neither
        // analysed nor stored ([`Session::begin_trace_planning`]).
        let park = capture.discard_if_planned && !discarding && self.last_plan.is_some();
        // Which of its barriers its data needs (`crate::barriers`): written out for
        // `TT_PROBE_BARRIERS`, and the rest dropped from its streams unless pruning is off.
        let prune = self.barrier_prune
            && !park
            && !discarding
            && self.units.len() > 1
            && capture.ops.len() > 1;
        let coords: Vec<(u8, u8)> = self
            .units
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        let profiled = self.profiler.is_some();
        // A planned capture's resident (and dropped) tensors are moved in L1, not GDDR: their
        // declarations are not checked against the moves (the L1 half, roadmap).
        let in_l1: std::collections::BTreeSet<crate::graph::TensorId> = match &capture.applied {
            Some(applied) if capture.planned && !discarding => applied
                .plan
                .resident()
                .chain(applied.plan.dropped.iter().copied())
                .filter_map(|t| allocs.get(t))
                .map(crate::graph::TensorId::of)
                .collect(),
            _ => Default::default(),
        };
        let at = std::time::Instant::now();
        let barriers = (!discarding
            && (prune
                || (profiled && !park)
                || checking
                || crate::barriers::probe_dir().is_some()))
        .then(|| {
            crate::startup::timed(crate::startup::Stage::Analyse, || {
                crate::startup::timed(crate::startup::Stage::Barriers, || {
                    crate::barriers::analyse(&capture, &coords, &in_l1)
                })
            })
        });
        analysed += at.elapsed();
        // Under `TT_PROBE_L2_GRAPH=1`, an op whose declared tensor none of its moves reaches, and
        // which names no agent that moves it, is a declaration or a footprint the analysis gets
        // wrong: its barriers are kept, which is safe but costs a replay what pruning saves. A
        // refused planned capture is not checked: its plan stopped applying partway, so the ops
        // before that moved its tensors into L1 and nothing names them, and it is discarded.
        if let (true, Some(a)) = (checking && !discarding, &barriers) {
            let wrong: Vec<String> = a
                .unseen
                .iter()
                .filter(|(k, _)| capture.ops[*k].desc.agent.is_none())
                .map(|(k, t)| {
                    let op = &capture.ops[*k];
                    format!("op {k} `{}` ({}): {t:?}", op.label, op.desc.name)
                })
                .collect();
            assert!(
                wrong.is_empty(),
                "TT_PROBE_L2_GRAPH: declared tensors no move reaches:\n{}",
                wrong.join("\n")
            );
        }
        // In the profile mode, which writes the next op leaves alone (F3's ceiling): set before
        // pruning, which sums them over the ops it merges.
        if let (true, Some(a)) = (profiled, &barriers) {
            for (op, unread) in capture.ops.iter_mut().zip(&a.unread) {
                op.writes_unread = unread
                    .iter()
                    .map(|(&u, &free)| (u, [free as u16, 1]))
                    .collect();
            }
        }
        self.last_prune = None;
        if let (true, Some(a)) = (prune, &barriers) {
            let at = std::time::Instant::now();
            let _span = crate::startup::span(crate::startup::Stage::Analyse);
            let _prune = crate::startup::span(crate::startup::Stage::Prune);
            let keep = crate::barriers::keep_from(a);
            if keep.iter().any(|&k| !k) {
                self.last_prune = Some(crate::barriers::prune(&mut capture, &keep));
            }
            analysed += at.elapsed();
        }
        // What the startup meter keeps of it: the words as captured (each unit's stream and
        // sections before their GDDR addresses are filled in) digested under the probe.
        let streams_digest = (crate::startup::digesting() && !park && !discarding).then(|| {
            let _span = crate::startup::span(crate::startup::Stage::Digest);
            let mut d = crate::startup::Digest::default();
            for (u, uc) in capture.units.iter().enumerate() {
                if uc.stream.is_empty() {
                    continue;
                }
                d.word(u as u32);
                d.words(uc.stream.as_flattened());
                for section in &uc.pending_sections {
                    d.words(section.as_flattened());
                }
            }
            d
        });
        let reject = refused
            .clone()
            .map(TraceError::Planned)
            .or_else(|| unordered.clone().map(TraceError::UnorderedParts))
            .or_else(|| refuse.then_some(TraceError::Outlived(outlived.len())));
        let at = std::time::Instant::now();
        let measured = capture.measured;
        let result = crate::startup::timed(crate::startup::Stage::Store, || {
            self.store_trace(capture, park, reject)
        });
        let stored_in = at.elapsed();
        if let Ok(id) = &result {
            let pass = if park { "plan pass, unstored" } else { pass };
            self.record_trace(
                *id,
                pass,
                captured_ops,
                [analysed, stored_in],
                measured,
                streams_digest,
            );
        }
        if let (Some(a), Ok(id)) = (&barriers, &result) {
            crate::barriers::write_probe(id.0, a);
        }
        if let Some((key, applied)) = cached {
            match (applied, &result) {
                (Some(applied), Ok(_)) => {
                    let new = self.plans.insert(key, applied.clone());
                    if !new.is_some_and(|had| std::sync::Arc::ptr_eq(&had, &applied)) {
                        if let Some((store, name)) = self.stored_plan(key) {
                            store.write(&name, &applied, self.spread_capture);
                        }
                    }
                }
                // The plan holds: the same capture again, some of its tensors elsewhere.
                (Some(applied), Err(TensorError::Trace(TraceError::Outlived(_)))) => {
                    self.plans.insert(key, applied);
                }
                _ => {
                    self.drop_plan(key);
                    // Another graph's: the next process should not try it either. A capture
                    // refused for room says nothing against its plan.
                    if refused.is_some() {
                        if let Some((store, name)) = self.stored_plan(key) {
                            store.forget(&name);
                        }
                    }
                }
            }
        }
        if let (Some(base), Ok(_), None) = (planned_base, &result, &refused) {
            self.planned_base = Some(base);
        }
        if !within {
            match &result {
                // Taken again, it keeps these apart as well.
                Err(TensorError::Trace(TraceError::Outlived(_))) => {
                    self.outlived.0.extend(outlived.iter().map(|o| o.1));
                    self.outlived.1 += 1;
                }
                _ => self.outlived = Default::default(),
            }
            self.end_sharing();
        }
        if result.is_err() {
            for (u, held) in held.iter().enumerate() {
                for &(generation, at) in held {
                    self.units[u].programs.release_held(generation, at);
                }
            }
        }
        result
    }

    /// Name the ops queued from here on, for a capture's records
    /// ([`trace::OpRecord::label`]): a caller's own name for what it is running
    /// (burn-tt sets the Burn op whose job it is), so a replay's device time can be
    /// charged back to it. Nothing else reads it.
    pub fn set_op_label(&mut self, label: &'static str) {
        self.op_label = label;
    }

    /// Name the model code's section the ops queued from here on belong to, for a capture's
    /// records ([`trace::OpRecord::section`]): `burn_tt::profile::section`'s scope, so a
    /// replay's device time, entries and GDDR bytes can be charged to the code that asked for
    /// them. Nothing else reads it.
    pub fn set_op_section(&mut self, section: &'static str) {
        self.op_section = section;
    }

    /// The section [`Session::set_op_section`] last set (`""` before any).
    pub fn op_section(&self) -> &'static str {
        self.op_section
    }

    /// The label [`Session::set_op_label`] last set (`""` before any).
    pub fn op_label(&self) -> &'static str {
        self.op_label
    }

    /// Is a capture open?
    pub fn capturing(&self) -> bool {
        self.capture.is_some()
    }

    /// Has an op failed inside the open capture? Its [`Session::end_trace`] then refuses it,
    /// keeping nothing, whatever else is captured.
    pub fn capture_failed(&self) -> bool {
        self.capture.as_ref().is_some_and(|c| c.failed.is_some())
    }

    /// How many captures this session has begun, refused ones included. Dev-facing: a gate
    /// counting what a build captured ([`Session::begin_trace_cached`]).
    #[doc(hidden)]
    pub fn probe_captures(&self) -> u64 {
        self.captures
    }
}
