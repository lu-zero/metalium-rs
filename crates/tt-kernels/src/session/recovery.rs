//! Resetting a tile between runs, and what the session does after one fails: draining its queue, dumping the units,
//! starting it again, and refusing work once a recovery did not take.

use tt_device::core_control::WaitError;
use tt_device::tlb::WindowKind;
use tt_device::{Device, Transport, TransportError};
use tt_isa::noc::{Noc0, NocCoord};
use tt_isa::tensix;

use super::dataflow::SETTLE_CYCLES;
use super::{Session, Unit, ALL_BABIES_HELD};
use crate::datapath;
use crate::runtime::{self, Kernel, Resident, RoleImages, RunError, Schedule};
use crate::tensor::TensorError;

/// Simulated cycles each role may take in the reset program. On silicon the
/// runner's one-second floor applies.
pub(crate) const RESET_BUDGET: u64 = 400_000;

/// How long a tile's first reset is given on silicon before the tile is taken for wedged and
/// freed ([`unwedge_tile`]). The reset is a few hundred instructions, microseconds on a tile that
/// answers. A tile that was only slow loses nothing: freeing a healthy one is harmless
/// (`step41_unwedge`), and the reset after it has the full second.
const FIRST_RESET: std::time::Duration = std::time::Duration::from_millis(20);

/// Hold every core on `tile` and pulse its Tensix backend, leaving the backend
/// released and the cores held.
///
/// Holding the cores alone is not enough: a program that hangs the coprocessor
/// leaves the backend stuck after its core is stopped. Entering reset aborts
/// in-flight unpacker and packer work, resets `Src` bank ownership, zeroes
/// `Src`'s data and the THCON configuration (`SoftReset.md`). The Matrix and
/// Vector Units' own bit is only ever cleared here, as setting it is undefined
/// ([`tensix::BACKEND_PULSE_MASK`]): the Vector Unit's state is
/// [`reset_thread_state`]'s to set. `Dst` survives it. A no-op on the simulator
/// (row 16).
pub fn reset_tile<T: Transport>(
    dev: &mut Device<T>,
    tile: NocCoord<Noc0>,
) -> Result<(), TransportError> {
    if dev.transport().is_simulated() {
        return Ok(());
    }
    let w = dev.alloc_window(WindowKind::TwoMib)?;
    dev.write32(
        &w,
        tile,
        tensix::SOFT_RESET_0,
        ALL_BABIES_HELD | tensix::BACKEND_PULSE_MASK,
    )?;
    dev.write32(&w, tile, tensix::SOFT_RESET_0, ALL_BABIES_HELD)
}

/// Zero `Config` and all three threads' per-thread state on `tile`
/// ([`datapath::thread_state_reset`]), and put the Vector Unit's configuration at
/// its reset values ([`datapath::vector_unit_reset`]). A no-op on the simulator,
/// which starts every run from zero and refuses parts of the program (rows 36 and
/// 49).
pub fn reset_thread_state<T: Transport>(
    dev: &mut Device<T>,
    tile: NocCoord<Noc0>,
    images: &RoleImages<'_>,
) -> Result<(), RunError> {
    reset_thread_state_within(dev, tile, images, None)
}

/// [`reset_thread_state`], waiting `patience` for each role if given.
fn reset_thread_state_within<T: Transport>(
    dev: &mut Device<T>,
    tile: NocCoord<Noc0>,
    images: &RoleImages<'_>,
    patience: Option<std::time::Duration>,
) -> Result<(), RunError> {
    if dev.transport().is_simulated() {
        return Ok(());
    }
    let program = datapath::thread_state_reset();
    // Thread 0 first releases anything a failed kernel left blocked on a
    // semaphore, which the backend pulse does not (row 65); otherwise thread 1
    // or 2's reset would queue behind it forever.
    let first = [datapath::release_semaphores(), program.clone()].concat();
    // The three threads share one Vector Unit: the math role, whose programs it is, resets it. Its
    // PRNG too, from a fixed seed (the Matrix Unit's are seeded by the same write): what draws from
    // it without a seed of its own (`Session::hardware_round`) starts a session where every other did.
    let second = [
        crate::prng::seed_program(0).to_vec(),
        program.clone(),
        datapath::vector_unit_reset(),
    ]
    .concat();
    // And the role cores, before pushing anything, release from the RISC-V
    // side a semaphore their own thread is blocked on: thread 0's reset could
    // not, queued behind the block (`mailbox::UNWEDGE`).
    let kernel = Kernel {
        dump_rows: 0,
        unwedge: true,
        patience,
        ..Kernel::new([&first, &second, &program], Schedule::InOrder)
    };
    // The reset program is a few hundred instructions on an idle tile: a role
    // that does not finish it is blocked on state a failed run left behind,
    // and no host access gets it moving again (the hazard table).
    runtime::run(dev, tile, images, &kernel, RESET_BUDGET)
        .map(|_| ())
        .map_err(|e| wedged_if_stuck(e, tile))
}

/// Roles that all timed out are a wedged tile ([`RunError::Wedged`]).
fn wedged_if_stuck(e: RunError, tile: NocCoord<Noc0>) -> RunError {
    match e {
        RunError::Roles(stuck)
            if stuck
                .iter()
                .all(|(_, _, e)| matches!(e, WaitError::TimedOut { .. })) =>
        {
            RunError::Wedged {
                tile: (tile.x(), tile.y()),
                roles: stuck.into_iter().map(|(_, core, _)| core).collect(),
            }
        }
        e => e,
    }
}

/// The per-thread reset, then the roles started resident: what a tile needs
/// after the backend pulse. A tile that does not come back is
/// [`RunError::Wedged`].
pub fn restart_roles<T: Transport>(
    dev: &mut Device<T>,
    tile: NocCoord<Noc0>,
    images: &RoleImages<'_>,
) -> Result<Resident<Noc0>, RunError> {
    reset_thread_state(dev, tile, images)?;
    Resident::start(dev, tile, images, RESET_BUDGET).map_err(|e| wedged_if_stuck(e, tile))
}

/// [`restart_roles`], taking the tile for wedged after [`FIRST_RESET`]: for a caller that frees a
/// wedged tile and tries again. A failure stops every unit of a product, so a whole card's units
/// are restarted one after another, and a second spent finding each one wedged was a minute and a
/// half before the failure was reported.
pub(super) fn restart_roles_or_wedged<T: Transport>(
    dev: &mut Device<T>,
    tile: NocCoord<Noc0>,
    images: &RoleImages<'_>,
) -> Result<Resident<Noc0>, RunError> {
    reset_thread_state_within(dev, tile, images, Some(FIRST_RESET))?;
    Resident::start(dev, tile, images, RESET_BUDGET).map_err(|e| wedged_if_stuck(e, tile))
}

/// Release a thread stuck on a Matrix Unit instruction starved of `Src` (X5b):
/// such an instruction waits for its banks by itself, and the backend pulse
/// hands them all to the unpackers, so it outlives the pulse and its thread
/// takes nothing more. Thread 0 runs [`datapath::src_feeder`] -- four plain
/// `UNPACR`s, one into each bank of each `Src` -- which gives the instruction
/// its banks; then the pulse again, which takes them back. Returns whether the
/// feeding run finished: the stuck thread, if it was one, ran on.
pub fn unwedge_tile<T: Transport>(
    dev: &mut Device<T>,
    tile: NocCoord<Noc0>,
    images: &RoleImages<'_>,
) -> Result<bool, RunError> {
    reset_tile(dev, tile)?;
    let feeder = datapath::src_feeder();
    let nothing = Vec::new();
    // In order: the feeding thread first, then the others with nothing to run
    // -- each finishes only once the instruction ahead of it in its thread has.
    let kernel = Kernel {
        dump_rows: 0,
        unwedge: true,
        ..Kernel::new([&feeder, &nothing, &nothing], Schedule::InOrder)
    };
    let fed = runtime::run(dev, tile, images, &kernel, RESET_BUDGET).is_ok();
    reset_tile(dev, tile)?;
    Ok(fed)
}

impl<T: Transport> Session<T> {
    /// Every unit's movers, credit words and NoC interfaces, a line a tile on stderr, before the
    /// recovery resets them (`TT_STALL_DUMP=1`): which tile a hang began at, where the time-out
    /// names only the one the host waited on. An interface's counters are
    /// `WormholeB0/NoC/Counters.md`'s: a request `STARTED` and not `SENT`, or sent and not
    /// acknowledged, is one the network holds. Reads only; silicon's alone (ttsim has no counters).
    pub(super) fn dump_units(&mut self) {
        use tt_isa::dm::{self, Mover};
        use tt_isa::noc::niu::{initiator, NOC0_BASE, NOC1_BASE};
        if self.dev.transport().is_simulated() {
            return;
        }
        let Session { dev, units, .. } = self;
        for unit in units.iter() {
            let Some(r) = unit.resident.as_ref() else {
                continue;
            };
            let mut read = |at: u64| dev.read32(r.window(), unit.tile, at).unwrap_or(u32::MAX);
            let mut words = |from: u64, step: u64, n: u64| -> String {
                let all: Vec<_> = (0..n)
                    .map(|i| format!("{:x}", read(from + i * step)))
                    .collect();
                all.join(" ")
            };
            let mover = |m: Mover, words: &mut dyn FnMut(u64, u64, u64) -> String| {
                [dm::SEQ, dm::DONE, dm::ERROR, dm::OP, dm::TRACE_PROGRESS]
                    .map(|o| words(m.at(o), 4, 1))
                    .join(" ")
            };
            let (b, nc) = (mover(Mover::B, &mut words), mover(Mover::NC, &mut words));
            let flow = words(tt_isa::dataflow::INPUT, 4, 15);
            let acks = words(dm::ACK_WAIT, 4, 2);
            let credits = words(dm::CREDITS, 16, u64::from(dm::CREDIT_WORDS));
            let barrier = [dm::BARRIER_COUNTER, dm::BARRIER_RELEASE].map(|a| words(a, 4, 1));
            let mut niu = |base: u64| {
                format!(
                    "cmd [{}] first [{}] ids [{}] sent [{}] served [{}]",
                    words(base + initiator::CMD_CTRL, initiator::STRIDE, 4),
                    // The first initiator's request: its addresses, tag, control and length.
                    words(base + initiator::TARG_ADDR_LO, 4, 9),
                    words(base + 0x240, 4, 16),
                    words(base + 0x200, 4, 16),
                    words(base + 0x2c0, 4, 14),
                )
            };
            let (noc0, noc1) = (niu(NOC0_BASE), niu(NOC1_BASE));
            eprintln!(
                "UNIT ({}, {}): B [seq done error op progress] {b}; NC {nc}; dataflow {flow}; \
                 ack wait [before expected] {acks}; credits {credits}; barrier [counter release] {}; \
                 NOC0 {noc0}; NOC1 {noc1}",
                unit.tile.x(),
                unit.tile.y(),
                barrier.join(" "),
            );
        }
    }

    /// Wait for unit `u`'s queue to drain, closing each list's kernels in
    /// order, and unpin its programs.
    pub(super) fn drain_unit(&mut self, u: usize) -> Result<(), TensorError> {
        if self.units[u].queued.is_empty() {
            return Ok(());
        }
        self.drains += 1;
        let Session { dev, units, .. } = self;
        // The units this one may wait for at a barrier: those with lists queued. One whose queue
        // stopped on a refusal never arrives ([`DataMover::drain_watching`]).
        let (before, rest) = units.split_at_mut(u);
        let (unit, after) = rest.split_first_mut().expect("unit u");
        let peers: Vec<_> = before
            .iter()
            .chain(after.iter())
            .filter(|p| !p.queued.is_empty())
            .filter_map(|p| {
                Some((
                    p.resident.as_ref()?,
                    p.tile,
                    p.mover.as_ref()?.queue_error_at(),
                ))
            })
            .collect();
        let (Some(r), Some(m)) = (unit.resident.as_mut(), unit.mover.as_mut()) else {
            unit.queued.clear();
            return Ok(());
        };
        let mut peer_refused = |dev: &mut tt_device::Device<T>| {
            peers.iter().any(|(r, tile, at)| {
                dev.read32(r.window(), *tile, *at)
                    .is_ok_and(|e| e != tt_isa::dm::error::NONE)
            })
        };
        let result = m.drain_watching(dev, r.window(), &mut peer_refused);
        let peer = matches!(result, Err(crate::dm::DmError::PeerRefused { .. }));
        let ok = result.is_ok();
        while let Some(q) = unit.queued.front() {
            if q.kernels {
                let _ = r.reserved_done(dev, ok);
            }
            if ok {
                unit.queued.pop_front();
            } else {
                break;
            }
        }
        if ok {
            unit.recovered = false;
            unit.programs.unpin_all();
            self.drain(u)?;
            return Ok(());
        }
        // The refusal is the other unit's: report it (its queue has stopped, so at once), once
        // every unit still at work has finished or stopped (the reset after a sync's failure
        // would otherwise catch a unit's roles mid-kernel, which ttsim cannot recover).
        if peer {
            self.settle_after_refusal();
            for v in (0..self.units.len()).filter(|&v| v != u) {
                self.refused_unit(v)?;
            }
        }
        let unit = &mut self.units[u];
        let (Some(r), Some(_)) = (unit.resident.as_ref(), unit.mover.as_ref()) else {
            unreachable!("a unit with a mover above")
        };
        let dev = &mut self.dev;
        // The list the mover names, where it is one still queued: those before it finished, and only
        // the first unfinished one is at the front of a queue that stopped otherwise.
        let named = match &result {
            Err(crate::dm::DmError::Queued { list, .. }) => {
                unit.queued.iter().find(|q| q.number == *list)
            }
            _ => None,
        };
        let failed = named.or(unit.queued.front());
        let (what, number) = failed.map_or(("", 0), |q| (q.what, q.number));
        let operation = dev
            .read32(
                r.window(),
                unit.tile,
                tt_isa::dm::MAILBOX_BASE + tt_isa::mailbox::offset::RESULT,
            )
            .unwrap_or(0);
        Err(TensorError::Shape(format!(
            "queued list {number}, `{what}`, on tile ({}, {}) failed at op {operation:#x}: {}",
            unit.tile.x(),
            unit.tile.y(),
            result.err().map_or_else(String::new, |e| e.to_string())
        )))
    }

    /// After a unit's refusal ([`DataMover::drain_watching`]): wait while any other unit still
    /// moves -- its queue, its replay's chunks, or its pair's dataflow words (credits, the roles'
    /// progress), which move inside one long list -- [`crate::dm::PEER_WATCH`] (on ttsim
    /// [`SETTLE_CYCLES`]) at a time, for all of them at once, so each has finished, refused, or
    /// stopped at the barrier the refusing unit never reaches. Bounded by the movers' deadline
    /// (ttsim: their cycle budget).
    ///
    /// [`DataMover::drain_watching`]: crate::dm::DataMover::drain_watching
    fn settle_after_refusal(&mut self) {
        use crate::dm::PEER_WATCH;
        use tt_device::core_control::CYCLES_PER_POLL;
        let simulated = self.dev.transport().is_simulated();
        let Session { dev, units, .. } = self;
        let deadline = units
            .iter()
            .filter_map(|u| u.mover.as_ref().map(|m| m.deadline))
            .max()
            .unwrap_or_default();
        let progress = |dev: &mut Device<T>, u: &mut Unit| -> Option<Vec<u32>> {
            if u.queued.is_empty() {
                return None;
            }
            let (Some(r), Some(m)) = (u.resident.as_ref(), u.mover.as_mut()) else {
                return None;
            };
            let (done, chunks) = m.progress(dev, r.window()).ok().flatten()?;
            let mut words = vec![done, chunks];
            let mut at = tt_isa::dataflow::INPUT;
            while at < tt_isa::dataflow::END {
                words.push(dev.read32(r.window(), u.tile, at).ok()?);
                at += 4;
            }
            Some(words)
        };
        let mut moving: Vec<(usize, Vec<u32>)> = (0..units.len())
            .filter_map(|v| Some((v, progress(dev, &mut units[v])?)))
            .collect();
        let (started, mut ticks) = (std::time::Instant::now(), 0u64);
        while !moving.is_empty() {
            let (since, from) = (std::time::Instant::now(), ticks);
            while match simulated {
                true => ticks < from + SETTLE_CYCLES,
                false => since.elapsed() < PEER_WATCH,
            } {
                if simulated {
                    dev.tick(CYCLES_PER_POLL);
                    ticks += CYCLES_PER_POLL as u64;
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            moving.retain_mut(|(v, last)| match progress(dev, &mut units[*v]) {
                Some(now) if now != *last => {
                    *last = now;
                    true
                }
                _ => false,
            });
            if match simulated {
                true => ticks > 50_000_000,
                false => started.elapsed() > deadline,
            } {
                break;
            }
        }
    }

    /// Unit `v`'s queued error, as [`Session::drain_unit`] reports it, if its queue has stopped on
    /// a refusal; `Ok` otherwise (nothing is waited for).
    fn refused_unit(&mut self, v: usize) -> Result<(), TensorError> {
        let unit = &self.units[v];
        let (Some(r), Some(m)) = (unit.resident.as_ref(), unit.mover.as_ref()) else {
            return Ok(());
        };
        if unit.queued.is_empty() {
            return Ok(());
        }
        let error = self
            .dev
            .read32(r.window(), unit.tile, m.queue_error_at())
            .unwrap_or(tt_isa::dm::error::NONE);
        match error {
            tt_isa::dm::error::NONE => Ok(()),
            _ => self.drain_unit(v),
        }
    }

    /// Refuse by name once a recovery did not take ([`Session::broken`]): further work would wait
    /// out its deadline on the tile that did not recover, or worse.
    pub(super) fn refuse_if_broken(&self) -> Result<(), TensorError> {
        match &self.broken {
            Some(why) => Err(TensorError::Shape(why.clone())),
            None => Ok(()),
        }
    }

    /// Why the session refuses all work, if a recovery did not take: a tile a recovery
    /// restarted failed its first work since. Only a card reset clears it.
    pub fn broken(&self) -> Option<&str> {
        self.broken.as_deref()
    }

    /// After a failed queue: restart the mover of a unit whose list failed, and
    /// reset and restart the roles of a unit whose kernel did.
    pub(super) fn recover(&mut self, failed: &[(usize, bool)]) {
        self.recoveries += 1;
        for &(u, kernel) in failed {
            if kernel {
                self.units[u].resident = None;
                if let Err(e) = self.prepare_unit(u) {
                    eprintln!("session: recovery after a failed kernel failed as well: {e}");
                }
            } else {
                // Held, not only forgotten: a mover left running keeps its stopped queue's words
                // (and waits on, or once the barrier words are reset runs past, what the failed
                // region queued) under the next `DataMover::start`, in this process or the next.
                let unit = &mut self.units[u];
                let window = unit.resident.as_ref().map(|r| r.window());
                for m in [unit.mover.take(), unit.nc.take()].into_iter().flatten() {
                    if let Some(w) = window {
                        if let Err(e) = m.stop(&mut self.dev, w) {
                            eprintln!("session: holding a failed unit's mover failed: {e}");
                        }
                    }
                }
            }
        }
    }

    /// How many times units were recovered after a failed queue (`Session::recover`). Dev-facing.
    #[doc(hidden)]
    pub fn probe_recoveries(&self) -> u64 {
        self.recoveries
    }
}
