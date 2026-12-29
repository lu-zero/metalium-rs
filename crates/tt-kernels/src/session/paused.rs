//! Work in the middle of a capture that is no part of it: the capture is set aside and goes on after.

use std::sync::atomic::Ordering;

use tt_device::Transport;

use super::probes::{
    unrepaired, PROBE_PAUSE_UNREBASED, PROBE_PROFILED_MEASUREMENT, PROBE_VERIFY_ASIDE,
    PROGRAMS_VERIFIED,
};
use super::program_bytes::{program_meters_put, program_meters_take};
use super::{Session, UNREPAIRED_ROOM};
use crate::tensor::TensorError;
use crate::trace::{self, TraceError};

impl<T: Transport> Session<T> {
    /// Run `f` with the profile mode, or a bare profile, suspended: nothing `f` runs is stamped,
    /// synced op by op or attributed, so what `f` times is what an unprofiled build runs. A
    /// measured block choice ([`Session::measure_product`]) times replays: under the profile
    /// mode each replay paid its stamping and its drains, and the times chose blocks the default
    /// build never runs (2026-10-31, card 1: a 64-row `o` timed at 20.7 ms for `Auto`'s block
    /// and 2.3 ms for one of 8 units, where unprofiled it is 155 against 98 us on 64 units, runs
    /// `1793473164` and `1793472869`). What was stamped before `f` is drained into the profile
    /// first; each unit's stream starts empty after it. The firmware's own `profile` build stays.
    pub(super) fn unprofiled<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> R,
    ) -> Result<R, TensorError> {
        if (self.profiler.is_none() && self.profiling.is_none())
            || PROBE_PROFILED_MEASUREMENT.load(std::sync::atomic::Ordering::SeqCst)
        {
            return Ok(f(self));
        }
        self.sync()?;
        for u in 0..self.units.len() {
            self.drain(u)?;
        }
        self.profile_collect();
        let trace_word = self.trace_word();
        let profiler = self.profiler.take();
        let profiling = self.profiling.take();
        let stamping = |s: &mut Self, on: bool| -> Result<(), TensorError> {
            let (buffer, bytes) = s.profile_buffer;
            let (roles, push, batches) = (
                s.profile_roles,
                profiler.as_ref().is_some_and(|p| p.options.push),
                profiler
                    .as_ref()
                    .is_some_and(|p| p.options.detail == crate::profile_mode::Detail::Pipeline),
            );
            let Session { dev, units, .. } = s;
            for unit in units.iter_mut() {
                let Some(r) = unit.resident.as_mut() else {
                    continue;
                };
                r.set_profiling(on);
                if on {
                    dev.configure_trace(r.window(), unit.tile, buffer, bytes)?;
                    r.set_profile_roles(roles);
                    r.set_profile_push(push);
                    r.set_profile_batches(batches);
                }
                if unit.mover.is_some() {
                    dev.write32(
                        r.window(),
                        unit.tile,
                        tt_isa::dm::TRACE,
                        if on { trace_word } else { 0 },
                    )?;
                    dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE_WINDOW, 0)?;
                }
            }
            Ok(())
        };
        let off = stamping(self, false);
        let out = off.map(|()| f(self));
        // What `f` queued finishes before stamping resumes, and every unit started meanwhile
        // stamps too.
        let synced = self.sync();
        let on = stamping(self, true);
        self.profiler = profiler;
        self.profiling = profiling;
        let out = out?;
        synced?;
        on?;
        Ok(out)
    }

    /// Run `f` with the capture in progress, if any, paused: what `f` runs is not captured, and
    /// the capture goes on after it as if `f` had not run. It keeps the capture's tensors
    /// ([`DramAlloc::suspend`]), what it planned in L1 ([`crate::l1::unnoted`]), the arena it
    /// plans in and its movers' arena; and moves the capture's relative barrier targets and
    /// generations past what `f` ran ([`trace::Capture::barriers_base`],
    /// [`trace::UnitCapture::generation_base`]). What `f` left on the tiles is forgotten, so the
    /// capture's own run sets again every descriptor and tile state its next op needs. Its stream
    /// is as without `f`, which a replay never runs (what the stream set, it still has), but for
    /// those settings: a unit that would have carried its tile state from an earlier op of the
    /// capture into its next one (one `f` ran on, the capture's op left idle) records a setup run
    /// there, redundant on replay (`step245`). Not in a
    /// capture applying a plan, whose L1 holds tensors between ops.
    ///
    /// [`DramAlloc::suspend`]: crate::tensor::DramAlloc::suspend
    /// [`trace::Capture::barriers_base`]: crate::trace::Capture::barriers_base
    /// [`trace::UnitCapture::generation_base`]: crate::trace::UnitCapture::generation_base
    pub(super) fn paused<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> Result<R, TensorError> {
        self.paused_as(false, f)
    }

    /// Run `f`, a measurement inside a paused capture, with every program of the units' caches
    /// set aside, and put each back after it where it was, held and protected as it was: `f`'s
    /// traces find the room a capture that has nearly filled a cache leaves none of, and leave
    /// nothing of theirs between its programs. Before, a Qwen4 chunk's products were measured in
    /// the last few KB: up to 122 candidates did not capture, the captures were refused as
    /// scattered, and one for good (`1797769296`, `1797782126`, `1797782485`).
    ///
    /// Nothing may still run what is evicted: everything queued is waited for, before and after
    /// `f`, and a unit with a list left is refused by name. A unit whose cache was begun again
    /// meanwhile (its tile was reset) gets nothing back: what its captures named is gone with the
    /// cache's generation. `Err` outside: the capture may not have its programs, and must not
    /// go on.
    fn programs_aside<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> Result<R, TensorError> {
        if unrepaired(UNREPAIRED_ROOM) {
            return Ok(f(self));
        }
        self.idle_to_evict()?;
        let kept: Vec<(u64, Vec<crate::program_cache::Kept>)> = self
            .units
            .iter_mut()
            .map(|unit| {
                let kept = (unit.programs.generation(), unit.programs.programs());
                unit.programs.take_out();
                kept
            })
            .collect();
        // Nothing of a paused capture is in the caches to protect.
        let frames = std::mem::take(&mut self.paused_protected);
        let out = f(self);
        self.paused_protected = frames;
        self.idle_to_evict()?;
        let verify = cfg!(debug_assertions) || PROBE_VERIFY_ASIDE.load(Ordering::Relaxed);
        for (u, (generation, programs)) in kept.iter().enumerate() {
            let Session { dev, units, .. } = self;
            let unit = &mut units[u];
            if unit.programs.generation() != *generation {
                continue;
            }
            unit.programs.take_out();
            for p in programs {
                let placed = unit.programs.put_back(p).map_err(|e| {
                    TensorError::Shape(format!(
                        "unit {u}: the program at {:#x} cannot be put back after a measurement: \
                         {e:?}",
                        p.at
                    ))
                })?;
                if let crate::program_cache::Placed::Upload(at) = placed {
                    let w = unit.resident.as_ref().unwrap().window();
                    let bytes: Vec<u8> = p.words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    dev.l1_write(w, unit.tile, at, &bytes)?;
                }
            }
            unit.programs.unpin_all();
            let now = unit.programs.programs();
            let same = now == *programs;
            let mut wrong = (!same).then_some("the cache's list of them");
            if verify && same {
                for p in programs {
                    let w = unit.resident.as_ref().unwrap().window();
                    let mut bytes = vec![0u8; p.words.len() * 4];
                    dev.l1_read(w, unit.tile, p.at, &mut bytes)?;
                    let words = bytes
                        .chunks_exact(4)
                        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                    if !words.eq(p.words.iter().copied()) {
                        wrong = Some("their words in L1");
                    }
                }
                PROGRAMS_VERIFIED.fetch_add(programs.len() as u64, Ordering::Relaxed);
            }
            if let Some(what) = wrong {
                return Err(TensorError::Shape(format!(
                    "unit {u}: its programs put back after a measurement are not the ones set \
                     aside ({what})"
                )));
            }
        }
        Ok(out)
    }

    /// Count a measurement in the capture it paused ([`crate::startup::Measured`]): whether it
    /// answered, by an earlier build's shortlist or not, and its candidates timed and skipped.
    pub(super) fn count_measured(
        &mut self,
        answered: bool,
        short: bool,
        (timed, skipped): (u32, u32),
    ) {
        if let Some(c) = self.capture.as_mut() {
            c.measured.short += u32::from(answered && short);
            c.measured.products += u32::from(answered);
            c.measured.unmeasured += u32::from(!answered);
            c.measured.candidates += timed;
            c.measured.skipped += skipped;
        }
    }

    /// Wait for everything queued, so no unit can still run a program of its cache.
    fn idle_to_evict(&mut self) -> Result<(), TensorError> {
        self.sync()?;
        match self.units.iter().position(|u| !u.queued.is_empty()) {
            Some(u) => Err(TensorError::Shape(format!(
                "unit {u} still has lists queued: its programs cannot be set aside to measure"
            ))),
            None => Ok(()),
        }
    }

    /// [`Session::paused`] with the programs set aside ([`Session::programs_aside`]), `measured`
    /// what is. If they could not be put back the capture is refused at its end, by name.
    pub(super) fn paused_to_measure<R>(
        &mut self,
        measured: &str,
        f: impl FnOnce(&mut Self) -> R,
    ) -> Result<R, TensorError> {
        let mut lost = None;
        let out = self.paused(|s| {
            s.programs_aside(f)
                .inspect_err(|e| lost = Some(e.to_string()))
        });
        if let (Some(why), Some(c)) = (lost, self.capture.as_mut()) {
            c.failed.get_or_insert_with(|| {
                trace::CaptureFailure::Other(format!(
                    "measuring {measured}: {why}; capture again, or pin the block choices"
                ))
            });
        }
        out.and_then(|r| r)
    }

    pub(super) fn paused_as<R>(
        &mut self,
        movers_only: bool,
        f: impl FnOnce(&mut Self) -> R,
    ) -> Result<R, TensorError> {
        let Some(mut c) = self.capture.take() else {
            return Ok(f(self));
        };
        // A capture applying a plan pauses for data movement alone: a constant its plan pass would
        // have made, where an earlier process ran that pass ([`Session::keep_plan_as`]). What `f`
        // moves goes through the arena below the plan's region, and is no op or tensor of the
        // capture's. Anything else (a measurement's own captures) would run over the plan.
        if c.planned && !movers_only {
            self.capture = Some(c);
            return Err(TraceError::Capturing.into());
        }
        let planned = crate::graph::suspend_planned();
        let suspended = self.dram.as_mut().map(|d| d.alloc.suspend());
        let made = self.dram.as_ref().map_or(0, |d| d.alloc.next_serial());
        self.paused_at.push((made, Vec::new()));
        let arena_end = crate::l1::arena().end;
        let ring_end = crate::l1::set_ring_end(None);
        let mover_arena = self.mover_arena;
        // What `f` captures ends with captures of its own, and begins them with the program
        // meters afresh: the paused capture's are put back after it.
        let (cleared, uncleared) = (self.cleared.clone(), self.uncleared);
        let scattered = self.scattered.clone();
        let meters = program_meters_take();
        let barriers = self.barriers;
        let generations: Vec<Option<u32>> = self
            .units
            .iter()
            .map(|u| u.resident.as_ref().map(|r| r.generation()))
            .collect();
        let protected = self
            .units
            .iter()
            .zip(&c.units)
            .map(|(unit, uc)| {
                let generation = unit.programs.generation();
                uc.held_programs
                    .iter()
                    .filter(|&&(g, _)| g == generation)
                    .map(|&(_, at)| at)
                    .collect()
            })
            .collect();
        self.paused_protected.push(protected);
        let restored = self.set_mover_arena(tt_isa::l1::DATA);
        let out = restored.map(|()| crate::l1::unnoted(|| f(self)));
        // What `f` made and dropped is not the capture's.
        let reclaimed = self.reclaim();
        let (_, meanwhile) = self.paused_at.pop().expect("pushed above");
        self.paused_protected.pop();
        (self.cleared, self.uncleared) = (cleared, uncleared);
        self.scattered = scattered;
        program_meters_put(meters);
        if let (Some(d), Some(s)) = (self.dram.as_mut(), suspended) {
            d.alloc.resume(s);
        }
        crate::l1::set_arena_end(arena_end);
        crate::l1::set_ring_end(ring_end);
        let restored = self.set_mover_arena(mover_arena);
        let rebase = !PROBE_PAUSE_UNREBASED.load(std::sync::atomic::Ordering::Relaxed);
        if rebase {
            c.barriers_base = c
                .barriers_base
                .wrapping_add(self.barriers.wrapping_sub(barriers));
        }
        for ((unit, uc), before) in self.units.iter_mut().zip(&mut c.units).zip(generations) {
            if let (Some(r), Some(before), true) = (unit.resident.as_mut(), before, rebase) {
                uc.generation_base = uc
                    .generation_base
                    .wrapping_add(r.generation().wrapping_sub(before));
            }
            if let (Some(r), false) = (unit.resident.as_mut(), movers_only) {
                r.forget_tile_state();
                let _ = r.take_setup_run();
            }
        }
        crate::graph::resume_planned(planned);
        self.capture = Some(c);
        for p in meanwhile {
            self.free_slots(p)?;
        }
        restored?;
        reclaimed?;
        out
    }
}
