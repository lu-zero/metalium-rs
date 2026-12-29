//! The three roles kept resident on one tile: generations of programs queued to them without a
//! reset between.

use tt_device::core_control::WaitError;
use tt_device::tlb::WindowKind;
use tt_device::{Device, Transport, TransportError};
use tt_isa::isa::Instruction;
use tt_isa::mailbox;
use tt_isa::mailbox::role::Mailbox;
use tt_isa::noc::{NocCoord, NocId};
use tt_isa::tensix::Core;

use super::{
    assemble, word_bytes, Kernel, Outcome, Phase, RoleImages, RunError, Schedule, SemaphoreInit,
    Stopwatch, DST_FMT_FP32, DUMP_SENTINEL,
};

#[cfg(doc)]
use super::run;

/// The three role images, loaded once and left running between kernels.
///
/// [`run`] loads three images and releases three cores for every kernel; on
/// silicon that is most of a short kernel's cost, and a matmul is many short
/// kernels. A `Resident` does it once: [`Resident::start`] loads the images with
/// a non-zero `mailbox::GENERATION`, which makes each runner wait for the next
/// generation instead of stopping, and [`Resident::run`] then costs only the
/// descriptor words, the programs and the operands.
///
/// Leaves state between kernels exactly as consecutive kernels in one program
/// would: every kernel this crate builds sets the configuration it depends on
/// (`matmul`'s preludes, the datapath's `*_config` programs), so nothing it
/// reads is inherited. A kernel that fails leaves the cores in an unknown
/// state; `run` refuses to go on after one, and the caller resets the tile and
/// starts again.
pub struct Resident<N: NocId> {
    tile: NocCoord<N>,
    window: tt_device::Window,
    generation: u32,
    poisoned: bool,
    /// What each role's program slot holds, as last written: a slot already
    /// holding the program is not written again. Consecutive chunks of one
    /// matmul usually share their programs, which were most of what a
    /// DRAM-resident matmul still sent over PCIe.
    /// Held as encoded words: comparing `Instruction`s compares their
    /// definitions too, which cost more than the PCIe writes it saved
    /// (`MEASURED`: 14 us per descriptor write, on silicon).
    slots: std::cell::RefCell<[Vec<u32>; 3]>,
    /// A setup program already in the program cache, as its words and address: the next setup run
    /// of exactly those words runs from there, and writes no fixed slot. A capture's own run sets
    /// it ([`Resident::setup_from_cache`]): the slots are trace data while a capture plans into them
    /// (`tt_isa::l1::TRACE_ARENA`).
    setup_from: Option<(Vec<u32>, u32)>,
    /// The semaphores the tile is known to hold, as `(semaphore, value, max)`:
    /// set by a setup run, kept by kernels that restore theirs, dropped by
    /// anything else. A kernel touches only the semaphores it declares, so the
    /// others' entries stay true across it -- which is what lets a matmul and
    /// an SFPU kernel whose initial values agree alternate with no setup run
    /// between them.
    semaphores: Option<Vec<SemaphoreInit>>,
    /// What [`Resident::semaphores`] becomes once the kernel staged by
    /// [`Resident::begin`] completes and restores its own.
    semaphores_after: Option<Vec<SemaphoreInit>>,
    /// Each role's descriptor words as last written, but for the program's
    /// address and length (which a `KERNEL` entry rewrites on the tile): a
    /// word that already holds its value is not written again.
    descriptors: std::cell::RefCell<[Option<[u32; mailbox::DESCRIPTOR_WORDS]>; 3]>,
    /// A [`Resident::submit`]ted kernel's phases so far, until it is
    /// [`Resident::complete`]d.
    pending: Option<Stopwatch>,
    /// Every run's roles record their progress through the timestamper, into
    /// a stream the host configured and drains itself (`crate::profile`).
    profiling: bool,
    /// Whether a profile records the roles' events too, or the mover's
    /// alone (`Resident::set_profile_roles`).
    profile_roles: bool,
    /// Whether a profile has the math role total its pushing for the mover to
    /// stamp (`Resident::set_profile_push`).
    profile_push: bool,
    /// Whether a profile has T0 and T2 keep their batch tables (`Resident::set_profile_batches`).
    profile_batches: bool,
    /// Whether T0 and T2 keep their batch tables with no profile (`Resident::set_batch_tables`).
    batch_tables: bool,
    /// The last setup run's generation and program, until taken: a trace's
    /// capture records it as a kernel of its own (`crate::trace`).
    last_setup: Option<(u32, Vec<Instruction>)>,
    /// Kernels [`Resident::reserve`]d and not yet closed, oldest first: their
    /// lists may be queued on the mover behind one another.
    reservations: std::collections::VecDeque<Stopwatch>,
}

impl<N: NocId> Resident<N> {
    /// Release the tile's backend, load the three role images and start them,
    /// and wait for each to acknowledge an empty first generation.
    pub fn start<T: Transport>(
        dev: &mut Device<T>,
        tile: NocCoord<N>,
        images: &RoleImages<'_>,
        budget: u64,
    ) -> Result<Self, RunError> {
        let window = dev.alloc_window(WindowKind::TwoMib)?;
        dev.release_tensix_backend(&window, tile)?;
        let r = Resident {
            tile,
            window,
            generation: 1,
            poisoned: false,
            slots: Default::default(),
            setup_from: None,
            semaphores: None,
            semaphores_after: None,
            last_setup: None,
            descriptors: Default::default(),
            pending: None,
            profiling: false,
            profile_roles: true,
            profile_push: false,
            profile_batches: false,
            batch_tables: false,
            reservations: Default::default(),
        };
        for thread in 0..3 {
            r.stage(
                dev,
                thread,
                0,
                false,
                DST_FMT_FP32,
                false,
                false,
                None,
                (Vec::new(), 0),
                None,
            )?;
            dev.write32(&r.window, tile, Mailbox::of(thread as u32).generation(), 1)?;
        }
        dev.load_and_start_together(&r.window, tile, images)?;
        let stuck = r.wait(dev, &[0, 1, 2], images, budget)?;
        if !stuck.is_empty() {
            r.hold(dev, images)?;
            return Err(RunError::Roles(stuck));
        }
        Ok(r)
    }

    pub fn tile(&self) -> NocCoord<N> {
        self.tile
    }

    /// Have every later run's roles record their progress through the tile's
    /// timestamper, whose stream the caller has configured and will read
    /// (`crate::profile`). A kernel that asks for its own trace
    /// (`Kernel::trace`) reconfigures the stream, so it is refused meanwhile.
    pub fn set_profiling(&mut self, on: bool) {
        self.profiling = on;
    }

    /// Whether a profile's runs record the roles' events as well as the
    /// mover's (the default). Off, a profile is the mover's alone: with the
    /// mover moving while the roles compute (checklist 9.15) the two store to
    /// the timestamper at once, and on card 0 such streams lost events.
    pub fn set_profile_roles(&mut self, on: bool) {
        self.profile_roles = on;
    }

    /// Whether a profile has the math role total each kernel's pushing and its
    /// waits for the coprocessor, which the mover stamps after the kernel
    /// (`mailbox::trace_word::PUSH`, `crate::profile_mode::ProfileOptions::push`).
    /// Off by default.
    pub fn set_profile_push(&mut self, on: bool) {
        self.profile_push = on;
    }

    /// Whether a profile has T0 and T2 record each streamed batch's times, which the mover
    /// stamps after the kernel (`mailbox::trace_word::BATCHES`,
    /// `crate::profile_mode::Detail::Pipeline`). Off by default.
    pub fn set_profile_batches(&mut self, on: bool) {
        self.profile_batches = on;
    }

    /// Whether T0 and T2 keep their batch tables with no profile running, for a gate to read them
    /// back (`mailbox::BATCH_TIMES`): on the simulator, which refuses the stamp stream, nothing
    /// else reads them. A `profile` image's roles only.
    pub fn set_batch_tables(&mut self, on: bool) {
        self.batch_tables = on;
    }

    fn roles_traced(&self) -> bool {
        self.profiling && self.profile_roles
    }

    /// Role `thread`'s `mailbox::TRACE` word: its runs stamped if `runs`; the math role's push
    /// totals in a profile that asks for them; and, where batch tables are kept, every role's run
    /// totals, which B appends to the tables' log record (the kernel's per-role meter).
    fn trace_word(&self, thread: usize, runs: bool) -> u32 {
        let tables = self.profiling && self.profile_batches || self.batch_tables;
        let batches = tables && thread != 1;
        let push = if thread == 1 {
            self.profiling && self.profile_push || self.batch_tables
        } else {
            batches
        };
        (if runs { mailbox::trace_word::RUNS } else { 0 })
            | if push { mailbox::trace_word::PUSH } else { 0 }
            | if batches {
                mailbox::trace_word::BATCHES
            } else {
                0
            }
    }

    /// The window this tile is reached through. A [`crate::dm::DataMover`] on
    /// the same tile shares it, so a session over every tile of a chip needs
    /// one window per tile, not two.
    pub fn window(&self) -> &tt_device::Window {
        &self.window
    }

    /// Run `kernel` on the resident roles. The same contract as [`run`], less
    /// the image loads and core releases.
    pub fn run<T: Transport>(
        &mut self,
        dev: &mut Device<T>,
        images: &RoleImages<'_>,
        kernel: &Kernel<'_>,
        budget: u64,
    ) -> Result<Outcome, RunError> {
        if let Schedule::Concurrent(_) = kernel.schedule {
            self.submit(dev, images, kernel, budget)?;
            return self.complete(dev, images, kernel, budget);
        }
        let mut clock = self.begin(dev, images, kernel, budget, false)?;
        // In order: each role runs to completion before the next moves,
        // exactly as `run` sequences them.
        let mut stuck = Vec::new();
        for thread in 0..3 {
            self.go(dev, thread)?;
            stuck = self.wait(dev, &[thread], images, budget)?;
            if !stuck.is_empty() {
                break;
            }
        }
        clock.lap(dev, Phase::Wait);
        self.finish(dev, kernel, clock, stuck, None)
    }

    /// The first half of [`Resident::run`] for a [`Schedule::Concurrent`]
    /// kernel: everything up to and including the three generation writes,
    /// with no wait for the roles to finish. [`Resident::complete`] is the
    /// other half, and must be called with the same kernel before anything
    /// else runs here. Between the two, the host is free to start work on
    /// other tiles, which is how a session computes on many at once.
    ///
    /// A setup run, when the kernel needs one, is still waited for here: it
    /// runs only when the tile's semaphores are not already the kernel's.
    pub fn submit<T: Transport>(
        &mut self,
        dev: &mut Device<T>,
        images: &RoleImages<'_>,
        kernel: &Kernel<'_>,
        budget: u64,
    ) -> Result<(), RunError> {
        if !matches!(kernel.schedule, Schedule::Concurrent(_)) {
            return Err(RunError::Transport(TransportError::Hazard {
                address: 0,
                reason: "only a concurrent kernel can be submitted without waiting",
            }));
        }
        let mut clock = self.begin(dev, images, kernel, budget, false)?;
        for thread in 0..3 {
            self.go(dev, thread)?;
        }
        clock.lap(dev, Phase::Launch);
        self.pending = Some(clock);
        Ok(())
    }

    /// The second half of a [`Resident::submit`]: wait for the three roles,
    /// then read back what `kernel` asks for.
    pub fn complete<T: Transport>(
        &mut self,
        dev: &mut Device<T>,
        images: &RoleImages<'_>,
        kernel: &Kernel<'_>,
        budget: u64,
    ) -> Result<Outcome, RunError> {
        let Some(mut clock) = self.pending.take() else {
            return Err(RunError::Transport(TransportError::Hazard {
                address: 0,
                reason: "complete without a submitted kernel",
            }));
        };
        let stuck = self.wait(dev, &[0, 1, 2], images, budget)?;
        clock.lap(dev, Phase::Wait);
        let init = match kernel.schedule {
            Schedule::Concurrent(init) => Some(init.to_vec()),
            Schedule::InOrder => None,
        };
        self.finish(dev, kernel, clock, stuck, init)
    }

    /// Stage `kernel` to be run `count` times by the tile's data mover rather
    /// than by the host (`tt_isa::dm::op::KERNEL`), and return the generations
    /// to post, in order: `first..first + count`. Nothing runs until the mover
    /// posts them; [`Resident::reserved_done`] closes the reservation once the
    /// mover's list has finished.
    ///
    /// Only for a kernel that restores its semaphores: the mover runs the
    /// kernel back to back with no setup between runs, which is right only if
    /// every run leaves them as the next expects (`Kernel::restores_semaphores`).
    /// Its setup, if the tile does not already hold them, runs here first.
    ///
    /// With `resident_programs`, `kernel`'s programs are not written to the
    /// fixed slots: every `KERNEL` entry names resident ones itself
    /// (`crate::program_cache`), and the kernels it runs may differ, as long as
    /// they share their semaphores.
    pub fn reserve<T: Transport>(
        &mut self,
        dev: &mut Device<T>,
        images: &RoleImages<'_>,
        kernel: &Kernel<'_>,
        budget: u64,
        count: u32,
        resident_programs: bool,
    ) -> Result<std::ops::Range<u32>, RunError> {
        if count == 0 || !kernel.restores_semaphores || kernel.dump_rows != 0 || kernel.trace {
            return Err(RunError::Transport(TransportError::Hazard {
                address: 0,
                reason: "only a semaphore-restoring kernel with no dump or trace can run from \
                         the data mover",
            }));
        }
        let descriptors_only = Kernel {
            roles: [&[], &[], &[]],
            ..*kernel
        };
        let staged = if resident_programs {
            &descriptors_only
        } else {
            kernel
        };
        let clock = self.begin(dev, images, staged, budget, resident_programs)?;
        let first = self.generation;
        self.generation += count - 1;
        // What the tile will hold once these runs have finished, assumed now
        // so a kernel queued behind them sees it (`reserved_done` takes it
        // back if they fail).
        self.semaphores = self.semaphores_after.take();
        self.reservations.push_back(clock);
        Ok(first..first + count)
    }

    /// Would reserving `kernel` write anything the roles read while it waits
    /// behind kernels already queued -- a setup run of its semaphores, a fixed
    /// program slot, a descriptor word? Then the caller must let the tile
    /// drain first: those are read by the runs in flight.
    pub fn needs_idle<T: Transport>(
        &self,
        dev: &mut Device<T>,
        kernel: &Kernel<'_>,
        resident_programs: bool,
    ) -> bool {
        if !resident_programs || kernel.trace || kernel.dump_rows != 0 {
            return true;
        }
        if let Schedule::Concurrent(init) = kernel.schedule {
            let holds = self
                .semaphores
                .as_ref()
                .is_some_and(|k| init.iter().all(|e| k.contains(e)));
            if !holds {
                return true;
            }
        }
        let push_window = if dev.transport().is_simulated() {
            mailbox::SIM_PUSH_WINDOW
        } else {
            0
        };
        let descs = self.descriptors.borrow();
        (0..3).any(|thread| {
            let d = mailbox::Descriptor {
                thread_index: thread as u32,
                dst_access_fmt: kernel.dst_fmt,
                trace: self.trace_word(thread, self.roles_traced()),
                push_window,
                // A MOP configuration different from the queued kernels'
                // would be rewritten under them.
                mop_cfg: kernel.mop_words(thread).ok().flatten(),
                ..Default::default()
            };
            let mb = Mailbox::of(thread as u32);
            let want = d.writes(mb);
            match descs[thread] {
                None => true,
                Some(have) => want.iter().enumerate().any(|(k, &(at, v))| {
                    at != mb.program_len() && at != mb.program_addr() && have[k] != v
                }),
            }
        })
    }

    /// Kernels reserved and not yet closed.
    /// `n` generations no kernel has had, for a trace's replay
    /// (`crate::trace`): the first of them, the next kernel's after the last.
    pub fn take_generations(&mut self, n: u32) -> u32 {
        let first = self.generation.wrapping_add(1);
        self.generation = self.generation.wrapping_add(n);
        first
    }

    /// The setup run [`Resident::reserve`] did last, if any since the last
    /// call: its generation and its thread-0 program.
    pub fn take_setup_run(&mut self) -> Option<(u32, Vec<Instruction>)> {
        self.last_setup.take()
    }

    /// The last generation handed out.
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// A replay wrote the roles' descriptors and ran its kernels without the
    /// host (`crate::trace`): what this side remembers of the tile -- the
    /// descriptor words, the semaphores -- is no longer known, so the next
    /// kernel writes and sets up everything.
    pub fn forget_tile_state(&mut self) {
        *self.descriptors.borrow_mut() = [None; 3];
        self.semaphores = None;
        self.semaphores_after = None;
        self.forget_program_slots();
    }

    /// What the fixed program slots hold is no longer known: a trace plans into them
    /// (`tt_isa::l1::TRACE_ARENA`), so after a replay or a capture the next fixed-slot kernel
    /// writes its programs again.
    pub fn forget_program_slots(&mut self) {
        self.slots.borrow_mut().iter_mut().for_each(Vec::clear);
    }

    /// The setup run [`Resident::reserve`] would run before `kernel` on this tile: its program,
    /// or `None` where `kernel` sets no semaphores or the tile already holds them.
    pub fn pending_setup(&self, kernel: &Kernel<'_>) -> Result<Option<Vec<Instruction>>, RunError> {
        let (setup, _) = assemble(kernel)?;
        Ok(setup.filter(|_| !self.setup_skipped(kernel)))
    }

    /// Run the next setup run whose program is `words` from the program cache at `at`, where the
    /// caller placed it, not from role 0's fixed slot.
    pub fn setup_from_cache(&mut self, words: Vec<u32>, at: u32) {
        self.setup_from = Some((words, at));
    }

    /// Whether `kernel` needs no setup run: it clears nothing, and the tile holds its semaphores.
    fn setup_skipped(&self, kernel: &Kernel<'_>) -> bool {
        let clears = kernel.clear_dst && kernel.dump_rows > 0;
        let holds = match (&kernel.schedule, &self.semaphores) {
            (Schedule::Concurrent(i), Some(k)) => i.iter().all(|e| k.contains(e)),
            _ => false,
        };
        !clears && holds
    }

    /// Role `thread`'s descriptor as a resident kernel runs it from a list:
    /// what [`Resident::reserve`] writes, but for the program's address and
    /// length, which the `KERNEL` entry writes on the tile. A trace stores it
    /// as `POKE` entries (`crate::trace`).
    pub fn queued_descriptor<T: Transport>(
        &self,
        dev: &mut Device<T>,
        kernel: &Kernel<'_>,
        thread: usize,
    ) -> Result<mailbox::Descriptor, RunError> {
        let push_window = if dev.transport().is_simulated() {
            mailbox::SIM_PUSH_WINDOW
        } else {
            0
        };
        Ok(mailbox::Descriptor {
            thread_index: thread as u32,
            dst_access_fmt: kernel.dst_fmt,
            trace: self.trace_word(thread, kernel.trace || self.roles_traced()),
            push_window,
            mop_cfg: kernel.mop_words(thread)?,
            ..Default::default()
        })
    }

    pub fn reserved(&self) -> usize {
        self.reservations.len()
    }

    /// The mover has run every generation [`Resident::reserve`] handed out and
    /// reported each acknowledged; with `Ok(false)` from the mover -- a role
    /// panicked or the list failed -- the tile is poisoned, as a failed
    /// [`Resident::complete`] leaves it.
    pub fn reserved_done<T: Transport>(
        &mut self,
        dev: &mut Device<T>,
        ran: bool,
    ) -> Result<(), RunError> {
        let Some(mut clock) = self.reservations.pop_front() else {
            return Err(RunError::Transport(TransportError::Hazard {
                address: 0,
                reason: "no reserved kernel to close",
            }));
        };
        clock.lap(dev, Phase::Wait);
        if !ran {
            self.poisoned = true;
            self.semaphores = None;
            self.reservations.clear();
        }
        Ok(())
    }

    /// Stage `kernel` and its programs, running its setup first if it needs
    /// one, and move to the next generation; nothing is released yet.
    fn begin<T: Transport>(
        &mut self,
        dev: &mut Device<T>,
        images: &RoleImages<'_>,
        kernel: &Kernel<'_>,
        budget: u64,
        resident_programs: bool,
    ) -> Result<Stopwatch, RunError> {
        if self.poisoned {
            return Err(RunError::Transport(TransportError::Hazard {
                address: 0,
                reason: "a resident kernel failed; reset the tile and start again",
            }));
        }
        if self.pending.is_some() {
            return Err(RunError::Transport(TransportError::Hazard {
                address: 0,
                reason: "a submitted kernel has not been completed",
            }));
        }
        // Anything but a reservation that `needs_idle` cleared writes what
        // queued runs read: only on an idle tile.
        if !self.reservations.is_empty() && !resident_programs {
            return Err(RunError::Transport(TransportError::Hazard {
                address: 0,
                reason:
                    "a host run or fixed-slot kernel behind queued kernels; drain the tile first",
            }));
        }
        let (setup, unpack) = assemble(kernel)?;
        let programs: [&[Instruction]; 3] = [&unpack, kernel.roles[1], kernel.roles[2]];
        let mut clock = Stopwatch::start(dev);
        let tile = self.tile;
        for (addr, data) in kernel.stage {
            dev.l1_write(&self.window, tile, *addr, data)?;
        }
        clock.lap(dev, Phase::Stage);

        let init = match kernel.schedule {
            Schedule::Concurrent(init) => Some(init.to_vec()),
            Schedule::InOrder => None,
        };
        // The setup only initialises semaphores (nothing to clear), and they
        // already hold that: nothing to do.
        let skip_setup = self.setup_skipped(kernel);
        let known = self.semaphores.take();
        let from = self.setup_from.take();
        // After the kernel: its own semaphores as it found them, everyone
        // else's untouched.
        self.semaphores_after = init.as_ref().map(|i| {
            let mut after: Vec<SemaphoreInit> = known
                .unwrap_or_default()
                .into_iter()
                .filter(|(s, ..)| !i.iter().any(|(t, ..)| t == s))
                .collect();
            after.extend(i.iter().copied());
            after
        });
        if let (Some(setup), false) = (&setup, skip_setup) {
            self.generation += 1;
            self.last_setup = Some((self.generation, setup.clone()));
            let stored = crate::code::Code::plain(setup.to_vec())
                .stored()
                .map_err(|e| RunError::Loops {
                    thread: 0,
                    reason: e,
                })?;
            // From the program cache, where the caller put it, or else role 0's fixed slot.
            let at = match from {
                Some((words, at)) if words == stored.0 => Some(at),
                Some(_) => {
                    return Err(RunError::Transport(TransportError::Hazard {
                        address: 0,
                        reason: "a setup program placed in the program cache is not the one run",
                    }))
                }
                None => None,
            };
            self.stage(
                dev,
                0,
                0,
                false,
                kernel.dst_fmt,
                true,
                false,
                None,
                stored,
                at,
            )?;
            let stuck = self.wait(dev, &[0], images, budget)?;
            if let Some((_, _, e)) = stuck.into_iter().next() {
                self.poisoned = true;
                return Err(RunError::Setup(e));
            }
            clock.lap(dev, Phase::Setup);
        }
        if kernel.trace && self.profiling {
            return Err(RunError::Transport(TransportError::Hazard {
                address: mailbox::TRACE_BUFFER,
                reason: "a traced kernel would reset a profile's timestamper stream",
            }));
        }
        if kernel.trace {
            dev.configure_trace(
                &self.window,
                tile,
                mailbox::TRACE_BUFFER,
                mailbox::TRACE_BUFFER_BYTES,
            )?;
        }
        self.generation += 1;
        // Every role's program and descriptor is in place before any role's
        // generation moves, so the three start as close together as the host's
        // three final writes allow.
        for (thread, program) in programs.iter().enumerate() {
            let dump = if thread == 1 { kernel.dump_rows } else { 0 };
            self.stage(
                dev,
                thread,
                dump,
                kernel.trace || self.roles_traced(),
                kernel.dst_fmt,
                false,
                resident_programs,
                kernel.mop_words(thread)?,
                kernel.stored_program(thread, program)?,
                None,
            )?;
        }
        clock.lap(dev, Phase::Programs);
        Ok(clock)
    }

    /// Move role `thread` to the current generation, so it runs.
    fn go<T: Transport>(&self, dev: &mut Device<T>, thread: usize) -> Result<(), RunError> {
        let mb = Mailbox::of(thread as u32);
        dev.write32(&self.window, self.tile, mb.generation(), self.generation)?;
        Ok(())
    }

    /// After the roles have finished (or `stuck` says which did not): record
    /// the semaphores a restoring kernel left, and read back what it asks for.
    fn finish<T: Transport>(
        &mut self,
        dev: &mut Device<T>,
        kernel: &Kernel<'_>,
        mut clock: Stopwatch,
        stuck: Vec<(usize, Core, WaitError)>,
        init: Option<Vec<SemaphoreInit>>,
    ) -> Result<Outcome, RunError> {
        if !stuck.is_empty() {
            self.poisoned = true;
            return Err(RunError::Roles(stuck));
        }
        if kernel.restores_semaphores && init.is_some() {
            self.semaphores = self.semaphores_after.take();
        } else {
            self.semaphores_after = None;
        }
        let tile = self.tile;
        let math = Mailbox::of(1);
        let mut dst = Vec::with_capacity((kernel.dump_rows * mailbox::DUMP_ROW_WORDS) as usize);
        for row in 0..kernel.dump_rows {
            for col in 0..mailbox::DUMP_ROW_WORDS {
                dst.push(dev.read32(&self.window, tile, math.dump_offset(row, col))?);
            }
        }
        let trace = if kernel.trace {
            dev.read_trace(&self.window, tile, mailbox::TRACE_BUFFER)?
        } else {
            Vec::new()
        };
        let mut l1 = Vec::with_capacity(kernel.read_back.len());
        for (addr, len) in kernel.read_back {
            let mut buf = vec![0u8; *len];
            dev.l1_read(&self.window, tile, *addr, &mut buf)?;
            l1.push(buf);
        }
        clock.lap(dev, Phase::ReadBack);
        Ok(Outcome {
            dst,
            l1,
            trace,
            profile: clock.profile,
        })
    }

    /// Hold the three role cores in reset again.
    pub fn stop<T: Transport>(
        self,
        dev: &mut Device<T>,
        images: &RoleImages<'_>,
    ) -> Result<(), RunError> {
        self.hold(dev, images)
    }

    fn hold<T: Transport>(
        &self,
        dev: &mut Device<T>,
        images: &RoleImages<'_>,
    ) -> Result<(), RunError> {
        for (core, _, _) in images.iter() {
            dev.set_core_reset(&self.window, self.tile, *core, true)?;
        }
        Ok(())
    }

    /// Write role `thread`'s descriptor and program; with `go`, also move its
    /// generation so it runs. With `program_at`, the program is already in the
    /// program cache there: the descriptor names it, and no fixed slot is written.
    #[allow(clippy::too_many_arguments)]
    fn stage<T: Transport>(
        &self,
        dev: &mut Device<T>,
        thread: usize,
        dump: u32,
        traced: bool,
        dst_fmt: u32,
        go: bool,
        resident_programs: bool,
        mop_cfg: Option<[u32; 9]>,
        stored: (Vec<u32>, u32),
        program_at: Option<u32>,
    ) -> Result<(), RunError> {
        let (w, tile) = (&self.window, self.tile);
        let mb = Mailbox::of(thread as u32);
        let (words, len) = stored;
        let push_window = if dev.transport().is_simulated() {
            mailbox::SIM_PUSH_WINDOW
        } else {
            0
        };
        // From the role's fixed slot (`program_addr` zero), unless a `KERNEL`
        // entry points it at a resident program (`mailbox::PROGRAM_ADDR`).
        let d = mailbox::Descriptor {
            thread_index: thread as u32,
            dst_access_fmt: dst_fmt,
            program_len: len,
            dump_row_count: dump,
            trace: self.trace_word(thread, traced),
            push_window,
            mop_cfg,
            program_addr: program_at.unwrap_or(0),
            ..Default::default()
        };
        let mut descs = self.descriptors.borrow_mut();
        let last = descs[thread];
        // Forget it first: if a write fails, the cache claims nothing.
        descs[thread] = None;
        let writes = d.writes(mb);
        for (k, &(at, v)) in writes.iter().enumerate() {
            let rewritten_on_tile = at == mb.program_len() || at == mb.program_addr();
            // A resident kernel's program is named by its `KERNEL` entry,
            // which the mover writes before each run: the host writing it too
            // could land between the mover's write and the role's read.
            if rewritten_on_tile && resident_programs {
                continue;
            }
            if rewritten_on_tile || last.is_none_or(|l| l[k] != v) {
                dev.write32(w, tile, at, v)?;
            }
        }
        descs[thread] = Some(writes.map(|(_, v)| v));
        drop(descs);
        let mut slots = self.slots.borrow_mut();
        if program_at.is_none() && !words.is_empty() && slots[thread] != words {
            // Forget the slot first: if the write fails, it holds neither.
            slots[thread].clear();
            dev.l1_write(w, tile, mb.program(), &word_bytes(&words))?;
            slots[thread] = words;
        }
        drop(slots);
        for row in 0..dump {
            for col in 0..mailbox::DUMP_ROW_WORDS {
                dev.write32(w, tile, mb.dump_offset(row, col), DUMP_SENTINEL)?;
            }
        }
        if go {
            dev.write32(w, tile, mb.generation(), self.generation)?;
        }
        Ok(())
    }

    /// Wait for each of `threads` to acknowledge the current generation.
    fn wait<T: Transport>(
        &self,
        dev: &mut Device<T>,
        threads: &[usize],
        images: &RoleImages<'_>,
        budget: u64,
    ) -> Result<Vec<(usize, Core, WaitError)>, RunError> {
        let mut stuck = Vec::new();
        for &thread in threads {
            let mb = Mailbox::of(thread as u32);
            let generation = self.generation;
            let r = dev.wait_for_mailbox(
                &self.window,
                self.tile,
                mb.ack(),
                mb.panic_code(),
                budget,
                |v| v == generation,
            )?;
            if let Err(e) = r {
                stuck.push((thread, images[thread].0, e));
            }
        }
        Ok(stuck)
    }
}
