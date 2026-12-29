//! One unit's command queues: starting its movers, placing a segment's lists and programs, and sending them.

use tt_device::Transport;

use super::barrier_wait::write_barrier_words;
use super::dataflow::{clear_nc_log, write_counter_table};
use super::probes::unrepaired;
use super::programs::{no_segment, place_programs, PlaceError};
use super::segments::{fill_generations, Segment};
use super::tuning::prefetch_cap;
use super::{HostStage, QueuedList, Session, UNREPAIRED_SCATTERED};
use crate::dm::DataMover;
use crate::runtime::{self, Kernel, Schedule};
use crate::tensor::TensorError;
use crate::trace::TraceError;

/// The kernel a segment's lists run: its first `KERNEL` entry's roles (`Session::enqueue_segment`).
fn segment_kernel(seg: &Segment) -> Option<Kernel<'_>> {
    seg.kernel_roles.first().map(|roles| {
        let [unpack, math, pack] = &**roles;
        Kernel {
            restores_semaphores: true,
            mop: seg.mop,
            loops: [&seg.loops[0], &seg.loops[1], &seg.loops[2]],
            ..Kernel::new([unpack, math, pack], Schedule::Concurrent(&seg.init))
        }
    })
}

impl<T: Transport> Session<T> {
    /// Start unit `u`'s roles and mover if they are not running.
    pub(super) fn ensure_unit(&mut self, u: usize) -> Result<(), TensorError> {
        self.refuse_if_broken()?;
        if self.units[u].resident.is_none() {
            self.prepare_unit(u)?;
        }
        let trace_word = self.trace_word();
        // A unit that starts during a profile samples NC's counters as the others do: without the
        // table its pairs would go unsampled, and the counts would be the first units' alone.
        let counters = self
            .profiler
            .as_ref()
            .filter(|p| p.options.logs_nc())
            .and_then(|p| Some((p.options.counters?, p.counter_generation)));
        let Session {
            dev,
            units,
            dram,
            profiling,
            barriers,
            epoch,
            release_rects,
            l1_writes,
            mover_arena,
            column_weights,
            split_barriers,
            ..
        } = self;
        let idle = units.iter().all(|u| u.queued.is_empty());
        // The units' tiles, for unit 0's barrier words below: only when its mover starts.
        let tiles: Vec<_> = match u == 0 && units[0].mover.is_none() {
            true => units.iter().map(|u| u.tile).collect(),
            false => Vec::new(),
        };
        let unit = &mut units[u];
        let r = unit.resident.as_ref().expect("prepared above");
        let d = dram
            .as_ref()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        if unit.mover.is_none() {
            // The barrier counter starts again below, and nothing the mover
            // was running survives: traces captured before are stale.
            *epoch += 1;
            // NC may still be waiting on B's packet: it stops, and starts
            // again with B below.
            if let Some(nc) = unit.nc.take() {
                nc.stop(dev, r.window())?;
            }
            unit.mover = Some(DataMover::start(
                dev,
                r.window(),
                unit.tile,
                &d.dram,
                d.image,
            )?);
            // NC, the fixed writer every compute region needs, starts with B,
            // so the first region after a restart does not load its image.
            let nc = DataMover::start_on(
                dev,
                r.window(),
                unit.tile,
                &d.dram,
                tt_isa::dm::Mover::NC,
                d.nc_image,
            )?;
            nc.set_write_noc(dev, r.window(), crate::dm::WriteNoc::Noc1)?;
            let mut nc = nc;
            nc.set_l1_writes(l1_writes.clone())?;
            nc.set_arena(*mover_arena)?;
            if let Some(b) = unit.mover.as_mut() {
                b.set_l1_writes(l1_writes.clone())?;
                b.set_arena(*mover_arena)?;
                if let Some(cap) = prefetch_cap(*column_weights) {
                    b.set_prefetch_cap(dev, r.window(), cap)?;
                }
                b.set_split_barriers(dev, r.window(), *split_barriers)?;
                // The `profile` image compiles split barriers out: there every barrier waits whole,
                // so a profile's barrier and control are ~2 ms a step above the bench's.
            }
            unit.nc = Some(nc);
            // The op-level credit words start at zero, as every op that counts in one leaves it
            // (`tt_isa::dm::CREDITS`): L1 keeps what an earlier session or a failed op left.
            for i in 0..tt_isa::dm::CREDIT_WORDS {
                dev.write32(r.window(), unit.tile, tt_isa::dm::credit_word(i) as u64, 0)?;
            }
            if profiling.is_some() {
                clear_nc_log(dev, r.window(), unit.tile)?;
                if let Some((table, generation)) = &counters {
                    write_counter_table(dev, r.window(), unit.tile, table, *generation)?;
                }
                dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE, trace_word)?;
                dev.write32(r.window(), unit.tile, tt_isa::dm::TRACE_WINDOW, 0)?;
            }
            // Unit 0's tile holds the barrier counter, and L1 keeps whatever
            // an earlier session left there: a count already past every
            // target lets each barrier through at once, and multi-unit ops
            // overlap (silicon: a batched four-tile MNIST diverged). The count
            // and the session's barrier number start again together, with
            // nothing queued anywhere that still waits on the old count.
            if u == 0 {
                debug_assert!(idle, "the coordinator restarted under queued barriers");
                let w = r.window();
                write_barrier_words(dev, w, &tiles, release_rects.as_deref())?;
                *barriers = 0;
                // Every tile's last target was on the old count; with nothing
                // queued, none of them has anything to wait for.
                for unit in units.iter_mut() {
                    unit.barrier_seen = 0;
                }
            }
        }
        Ok(())
    }

    /// Queue one segment on unit `u`: its programs placed (and pinned until
    /// the queue drains), its kernels reserved, its list enqueued. A kernel
    /// that would write what queued runs read (`Resident::needs_idle`) waits
    /// for the unit to drain first, as does a full program cache.
    /// Place `seg`'s programs in unit `u`'s cache, pinned (`place_programs`), draining the unit
    /// first where what its queued lists pin leaves no room: each kernel's three addresses.
    fn place_segment(
        &mut self,
        u: usize,
        seg: &Segment,
    ) -> Result<Vec<[(u32, u32); 3]>, TensorError> {
        let placed = {
            let Session {
                dev,
                units,
                ttinsn,
                op_label,
                ..
            } = self;
            let unit = &mut units[u];
            let w = unit.resident.as_ref().unwrap().window();
            let in_flight = !unit.queued.is_empty();
            match place_programs(
                dev,
                w,
                unit.tile,
                &mut unit.programs,
                seg,
                in_flight,
                *ttinsn,
                op_label,
            ) {
                Ok(p) => Ok(p),
                Err(PlaceError::Full) => Err(None),
                Err(PlaceError::Failed(e)) => Err(Some(e)),
            }
        };
        let refused = match placed {
            Ok(p) => return Ok(p),
            Err(None) => {
                let d0 = self.mark();
                self.drain_unit(u)?;
                self.stage(HostStage::Drain, d0);
                let Session {
                    dev,
                    units,
                    ttinsn,
                    op_label,
                    ..
                } = self;
                let unit = &mut units[u];
                let w = unit.resident.as_ref().unwrap().window();
                match place_programs(
                    dev,
                    w,
                    unit.tile,
                    &mut unit.programs,
                    seg,
                    false,
                    *ttinsn,
                    op_label,
                ) {
                    Ok(p) => return Ok(p),
                    Err(e) => TensorError::from(e),
                }
            }
            Err(Some(e)) => e,
        };
        // Refused with the unit drained, for the capture's own programs: a new program segment
        // makes them evictable, and the list is placed again.
        if let Err(why) = self.segment_break(u, &refused) {
            return Err(no_segment(refused, &why));
        }
        let Session {
            dev,
            units,
            ttinsn,
            op_label,
            ..
        } = self;
        let unit = &mut units[u];
        let w = unit.resident.as_ref().unwrap().window();
        Ok(place_programs(
            dev,
            w,
            unit.tile,
            &mut unit.programs,
            seg,
            false,
            *ttinsn,
            op_label,
        )?)
    }

    /// Begin a program segment on unit `u` for the capture in progress, which `refused` says
    /// its own programs crowd out of the unit's cache ([`TraceError::ProgramsCrowded`], or
    /// [`TraceError::ProgramsScattered`] on a unit that has begun one already, or in a capture
    /// taken again in a cleared cache, which another clear would not pack): what the capture
    /// protects there is unprotected -- held as any trace's programs are, evictable now that the
    /// unit is drained -- and, the first time, the programs it holds there are kept as the ones a
    /// replay restores before it begins (`trace::UnitCapture::program_segments`). False, and
    /// nothing done, outside a capture, with segments off ([`Session::set_program_segments`]) or
    /// for any other refusal: why, for the refusal to say.
    pub(super) fn segment_break(&mut self, u: usize, refused: &TensorError) -> Result<(), String> {
        if !self.program_segments {
            return Err(
                "program segments are off (`Session::set_program_segments`, or a \
                        measured candidate's capture)"
                    .into(),
            );
        }
        let queued = self.units[u].queued.len();
        if queued > 0 {
            return Err(format!("{queued} lists are still queued on the unit"));
        }
        let packed = self.cleared.contains(&u);
        let cleared = packed && !unrepaired(UNREPAIRED_SCATTERED);
        let uncleared = match packed {
            true => "the repair is off (`probe_unrepaired`)",
            false => self.uncleared,
        };
        let Some(c) = self.capture.as_mut() else {
            return Err("no capture is in progress".into());
        };
        let uc = &mut c.units[u];
        match refused {
            TensorError::Trace(TraceError::ProgramsCrowded(_)) => {}
            TensorError::Trace(TraceError::ProgramsScattered(_))
                if cleared || uc.program_segments > 0 => {}
            TensorError::Trace(TraceError::ProgramsScattered(_)) => {
                self.scattered.insert(u);
                return Err(format!(
                    "scattered, the capture has begun none, and its caches were not cleared for \
                     it ({uncleared}): taken again in cleared caches, it begins one"
                ));
            }
            _ => return Err("refused for something other than room".into()),
        }
        let cache = &mut self.units[u].programs;
        if uc.program_segments == 0 {
            // Every program it holds is resident (protected since it was taken): the first
            // segment's, which a replay restores before it begins and its copies start from.
            let generation = cache.generation();
            let mut seen = std::collections::HashSet::new();
            for &(g, at) in &uc.held_programs {
                if g != generation || !seen.insert(at) {
                    continue;
                }
                if let Some((words, hash)) = cache.resident_at(at) {
                    let end = at + (words.len() as u64 * 4).next_multiple_of(16);
                    uc.live_programs.insert(at, (end, hash));
                    uc.start_programs.push((at, words, hash));
                }
            }
        }
        uc.program_segments += 1;
        cache.unprotect_all();
        // A paused capture's programs stay protected (`Session::end_trace` does the same).
        for frame in &self.paused_protected {
            for &at in frame.get(u).into_iter().flatten() {
                cache.protect(at);
            }
        }
        Ok(())
    }

    /// An op whose units hand each other data by credits (`linked`): every unit's lists' programs
    /// placed before any list is queued. One that does not fit is then refused with nothing of
    /// the op on the card; refused after its partners' lists were queued, they waited for it until
    /// the run timed out, and the recovery's reset made every trace stale (a measured candidate's,
    /// `1795029493`: `down` at 1,024 rows, `[5, 8, 9]` pulled, refused on one unit). The queueing
    /// then finds each program resident and pinned.
    pub(super) fn place_linked(
        &mut self,
        per_unit: &[std::collections::VecDeque<Option<Segment>>],
    ) -> Result<(), TensorError> {
        // Reserved, not only pinned: placing a later list, and the queueing's drains, unpin
        // everything, and an earlier list's programs of this op could then be evicted to make
        // room, its placement at queueing refused after its partners' lists were queued (which
        // then wait on its credits until the run times out: `1797680788`, a measured pulled
        // candidate on 120 units). Reserved, a unit whose lists cannot all be resident together
        // is refused here, with nothing of the op on the card. `Session::enqueue_work` releases
        // them once the op is queued or refused.
        for (u, q) in per_unit.iter().enumerate() {
            let mut reserving = false;
            for seg in q.iter().flatten() {
                if seg.resident && !seg.kernels.is_empty() {
                    self.ensure_unit(u)?;
                    if !reserving {
                        self.units[u].programs.set_reserving(true);
                        reserving = true;
                    }
                    let mut placed = self.place_segment(u, seg).map(|_| ());
                    // A capture's setup runs from the program cache as well (`enqueue_segment`):
                    // its program reserved too, whether or not the tile will need it then.
                    if placed.is_ok() && self.capture.is_some() {
                        placed = match segment_kernel(seg).map(|k| runtime::setup_program(&k)) {
                            Some(Ok(Some(setup))) => self.place_program(u, &setup).map(|_| ()),
                            Some(Err(e)) => Err(e.into()),
                            _ => Ok(()),
                        };
                    }
                    if let Err(e) = placed {
                        self.units[u].programs.set_reserving(false);
                        return Err(e);
                    }
                }
            }
            if reserving {
                self.units[u].programs.set_reserving(false);
            }
        }
        Ok(())
    }

    pub(super) fn enqueue_segment(
        &mut self,
        u: usize,
        seg: &Segment,
        budget: u64,
    ) -> Result<(), TensorError> {
        if self.capture.is_some() && !seg.kernel_roles.is_empty() && !seg.resident {
            return Err(TraceError::NotResident.into());
        }
        let start = self.mark();
        self.ensure_unit(u)?;
        if seg.streaming {
            self.ensure_nc(u)?;
        }
        self.stage(HostStage::Ensure, start);
        // A drain the descriptors need comes before the programs are placed:
        // a drain unpins every program, and those placed for this list must
        // stay pinned until it has run -- the next placement would otherwise
        // be free to evict them under it.
        let kernel = segment_kernel(seg);
        let start = self.mark();
        if let Some(kernel) = &kernel {
            let idle = {
                let Session { dev, units, .. } = self;
                let r = units[u].resident.as_ref().unwrap();
                r.needs_idle(dev, kernel, seg.resident)
            };
            if idle {
                self.stage(HostStage::IdleCheck, start);
                let start = self.mark();
                self.drain_unit(u)?;
                self.stage(HostStage::Drain, start);
            } else {
                self.stage(HostStage::IdleCheck, start);
            }
        }
        let start = self.mark();
        if seg.streaming && seg.entries[0][3] == 2 {
            self.pipelined += seg.kernel_roles.len() as u64;
        }
        let mut entries = seg.entries.clone();
        if seg.resident && !seg.kernels.is_empty() {
            let placed = self.place_segment(u, seg)?;
            for (&at, p) in seg.kernels.iter().zip(placed) {
                for (t, (addr, len)) in p.into_iter().enumerate() {
                    entries[at][2 + 2 * t] = addr;
                    entries[at][3 + 2 * t] = len;
                }
            }
        }
        self.stage(HostStage::Place, start);
        let start = self.mark();
        if let Some(kernel) = &kernel {
            // A capture's own setup runs from the program cache, never role 0's fixed slot: the
            // slots are trace data while a capture plans into them (`tt_isa::l1::TRACE_ARENA`).
            if self.capture.is_some() {
                let r = self.units[u].resident.as_ref().unwrap();
                if let Some(setup) = r.pending_setup(kernel)? {
                    let at = self.place_program(u, &setup)?;
                    let words = setup.iter().map(|i| i.word()).collect();
                    let r = self.units[u].resident.as_mut().unwrap();
                    r.setup_from_cache(words, at as u32);
                }
            }
            let Session {
                dev, units, images, ..
            } = self;
            let unit = &mut units[u];
            let r = unit.resident.as_mut().unwrap();
            let generations = r.reserve(
                dev,
                images,
                kernel,
                budget,
                seg.kernels.len() as u32,
                seg.resident,
            )?;
            fill_generations(&mut entries, seg, generations);
        }
        if self.capture.is_some() {
            if let Err(e) = self.capture_segment(u, seg, &entries) {
                let r = self.units[u].resident.as_mut().unwrap();
                if !seg.kernel_roles.is_empty() {
                    let _ = r.reserved_done(&mut self.dev, false);
                }
                return Err(e);
            }
        }
        self.stage(HostStage::Reserve, start);
        let start = self.mark();
        let checked = self.units[u].mover.as_ref().unwrap().check_list(&entries);
        self.stage(HostStage::Check, start);
        let start = self.mark();
        let Session { dev, units, .. } = self;
        let unit = &mut units[u];
        let (r, m) = (
            unit.resident.as_mut().unwrap(),
            unit.mover.as_mut().unwrap(),
        );
        // A list that fails its check is never written.
        let enqueued = match checked {
            Ok(()) => m.enqueue_checked(dev, r.window(), &entries),
            Err(e) => Err(e),
        };
        self.stage(HostStage::List, start);
        let Session { dev, units, .. } = self;
        let unit = &mut units[u];
        let r = unit.resident.as_mut().unwrap();
        let number = match enqueued {
            Ok(n) => n,
            Err(e) => {
                if !seg.kernel_roles.is_empty() {
                    let _ = r.reserved_done(dev, false);
                }
                return Err(e.into());
            }
        };
        unit.queued.push_back(QueuedList {
            roles: !seg.kernel_roles.is_empty(),
            number,
            kernels: !seg.kernel_roles.is_empty(),
            what: seg.what,
        });
        unit.lists += 1;
        unit.steps += seg.steps;
        if seg.streaming && seg.kernel_roles.is_empty() {
            self.dataflow.transfer_packets += 1;
        } else if seg.streaming {
            self.dataflow.regions += 1;
            self.dataflow.batches += seg.kernel_roles.len() as u64;
            for entry in seg
                .entries
                .iter()
                .filter(|e| e[0] == tt_isa::dm::op::RELEASED)
            {
                if entry[2] != 0 {
                    self.dataflow.pack_waits += 1;
                } else {
                    self.dataflow.release_waits += 1;
                }
            }
        }
        Ok(())
    }

    fn ensure_nc(&mut self, u: usize) -> Result<(), TensorError> {
        if self.units[u].nc.is_some() {
            return Ok(());
        }
        let Session {
            dev, units, dram, ..
        } = self;
        let d = dram
            .as_ref()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        let unit = &mut units[u];
        let window = unit.resident.as_ref().unwrap().window();
        let nc = DataMover::start_on(
            dev,
            window,
            unit.tile,
            &d.dram,
            tt_isa::dm::Mover::NC,
            d.nc_image,
        )?;
        nc.set_write_noc(dev, window, crate::dm::WriteNoc::Noc1)?;
        let mut nc = nc;
        nc.set_l1_writes(self.l1_writes.clone())?;
        nc.set_arena(self.mover_arena)?;
        unit.nc = Some(nc);
        Ok(())
    }
}
