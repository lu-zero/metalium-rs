//! Moving data between GDDR and a Tensix tile's L1, on the tile itself.
//!
//! A [`DataMover`] is the `dm_b` image (`tt_isa::dm`) resident on RISCV B of
//! one Tensix tile. With one, a tensor that lives in DRAM reaches the tile's L1
//! -- where the unpackers can read it -- and a result goes back, with only a
//! descriptor crossing PCIe. Phase 9's point: the data never does.

use std::time::{Duration, Instant};

use tt_device::core_control::CYCLES_PER_POLL;
use tt_device::{Device, Transport, Window};
use tt_isa::dm::{self, op, Descriptor, Mover};
use tt_isa::dram::DramRange;
use tt_isa::noc::niu::Niu;
use tt_isa::noc::{NocCoord, NocId};

mod check;
mod error;
mod queue;
mod stall;
mod start;

pub use check::{check_pair, check_program_restore, EthWrites, L1Writes};
pub use error::{DmError, Result};
pub use stall::{PeerQuestion, PEER_WATCH, PEER_WATCH_CYCLES};
pub use start::FOUND_WORDS;

/// What a mover's in-flight cap cost it ([`DataMover::throttle`]).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Throttle {
    /// Requests that waited for room under the cap.
    pub stalls: u32,
    /// Tile-counter cycles they waited, in total (wrapping).
    pub cycles: u32,
}

impl std::ops::Add for Throttle {
    type Output = Throttle;
    fn add(self, o: Throttle) -> Throttle {
        Throttle {
            stalls: self.stalls.wrapping_add(o.stalls),
            cycles: self.cycles.wrapping_add(o.cycles),
        }
    }
}

/// Which NIU a mover's GDDR writes go out on ([`DataMover::set_write_noc`],
/// `tt_isa::dm::write_noc`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum WriteNoc {
    Noc0,
    Noc1,
    /// Write entries take turns, NoC #0 first in each list.
    Alternate,
}

impl From<Niu> for WriteNoc {
    fn from(n: Niu) -> Self {
        match n {
            Niu::Noc0 => WriteNoc::Noc0,
            Niu::Noc1 => WriteNoc::Noc1,
        }
    }
}

/// The resident mover on one tile.
pub struct DataMover<N: NocId> {
    tile: NocCoord<N>,
    mover: Mover,
    usable: u8,
    seq: u32,
    /// Lists enqueued so far (`tt_isa::dm::QUEUE_HEAD`).
    head: u32,
    /// Enqueued lists not yet seen finished: `(number, first entry,
    /// entries)`, oldest first.
    in_flight: std::collections::VecDeque<(u32, u32, u32)>,
    /// The ring entry the next list is written from.
    write_at: u32,
    /// What the image said it can do (`dm::CAPS`), read as it started.
    caps: u32,
    /// What the mover's own words held before the host zeroed them to start it
    /// ([`DataMover::found_at_start`]).
    found: [u32; FOUND_WORDS.len()],
    /// Where this mover's [`op::WRITE_L1`] entries may write ([`DataMover::set_l1_writes`]): none
    /// until the session says.
    l1_writes: L1Writes,
    /// Lists queued whose completion the host must enable ([`DataMover::enqueue_held`]) and
    /// has not yet ([`DataMover::release_held`]).
    held: Vec<u32>,
    /// The Ethernet tiles this mover's [`op::WRITE_L1`] and [`op::CREDIT`] entries may reach
    /// ([`DataMover::set_eth_writes`]): none until a ring names them.
    eth_writes: EthWrites,
    /// The NIU its writes go out on, as last set ([`DataMover::set_write_noc`]): an Ethernet
    /// tile is written only on NoC #1.
    write_noc: std::cell::Cell<WriteNoc>,
    /// What this mover's lists may name in L1, as the host checks them: `tt_isa::l1::DATA`, or
    /// `tt_isa::l1::TRACE_ARENA` while a capture plans into it ([`DataMover::set_arena`]).
    arena: tt_isa::l1::Region,
    /// How long a descriptor may take on silicon. On ttsim the budget is
    /// simulated cycles instead, since the simulator's clock only moves when
    /// ticked.
    pub deadline: Duration,
}

impl<N: NocId> DataMover<N> {
    pub fn tile(&self) -> NocCoord<N> {
        self.tile
    }

    /// Let this mover's [`op::WRITE_L1`] entries write into `writes` (see [`L1Writes`]); the
    /// default admits none. Host state only: what a list is checked against before it is queued.
    pub fn set_l1_writes(&mut self, writes: L1Writes) -> Result<()> {
        let listed = tt_isa::l1::LISTED;
        if [&writes.window, &writes.reads]
            .into_iter()
            .any(|w| !w.is_empty() && (w.start < listed.base || w.end > listed.end))
        {
            return Err(DmError::Invalid(dm::error::RANGE));
        }
        if writes
            .tiles
            .iter()
            .any(|&(x, y)| !tt_isa::noc::grid::is_tensix_geometry(x, y))
        {
            return Err(DmError::Invalid(dm::error::RANGE));
        }
        self.l1_writes = writes;
        Ok(())
    }

    /// Let this mover's [`op::WRITE_L1`] and [`op::CREDIT`] entries reach the Ethernet tiles of
    /// `writes` (into their ring's TX slots and doorbell, which the card's decode checks:
    /// `tt_isa::eth::tensix_may_write`, `tensix_may_credit`). NC's only, and only while its writes
    /// go out on NoC #1 ([`DataMover::set_write_noc`]), checked as each list is: E1 is on NoC #1,
    /// and base firmware on E0 uses NoC #0. Host state only.
    pub fn set_eth_writes(&mut self, writes: EthWrites) -> Result<()> {
        if self.mover != dm::Mover::NC && !writes.tiles.is_empty() {
            return Err(DmError::Invalid(dm::error::DIRECTION));
        }
        self.eth_writes = writes;
        Ok(())
    }

    /// Let this mover's lists name `arena` in L1: `tt_isa::l1::DATA`, or `tt_isa::l1::TRACE_ARENA`
    /// while a capture plans into it (`docs/guide/l1-residency.md`). Host state
    /// only: what a list is checked against before it is queued.
    pub fn set_arena(&mut self, arena: tt_isa::l1::Region) -> Result<()> {
        if arena != tt_isa::l1::DATA && arena != tt_isa::l1::TRACE_ARENA {
            return Err(DmError::Invalid(dm::error::RANGE));
        }
        self.arena = arena;
        Ok(())
    }

    /// Which core's mover this is, and where its mailbox and ring are.
    pub fn mover(&self) -> Mover {
        self.mover
    }

    /// NC's waits since they were last taken, in tile cycles, in `tt_isa::dataflow::NcWait` order
    /// (`tt_isa::dataflow::NC_WAITS`; counted only by an image built with the profile feature),
    /// and zeroed. `None` for B. Dev-facing.
    pub fn take_nc_waits<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
    ) -> Result<Option<[u32; 8]>> {
        use tt_isa::dataflow::{NC_WAITS, NC_WAIT_WORDS};
        if self.mover != dm::Mover::NC {
            return Ok(None);
        }
        let mut out = [0u32; NC_WAIT_WORDS as usize];
        for (k, v) in out.iter_mut().enumerate() {
            let at = NC_WAITS + k as u64 * 4;
            *v = d.read32(w, self.tile, at)?;
            d.write32(w, self.tile, at, 0)?;
        }
        Ok(Some(out))
    }

    /// What the in-flight cap (`tt_isa::noc::niu::InFlight`) has cost this
    /// mover since it started: the requests that waited for room, and the tile
    /// cycles they waited. Two PCIe reads; not on any hot path.
    pub fn throttle<T: Transport>(&self, d: &mut Device<T>, w: &Window) -> Result<Throttle> {
        Ok(Throttle {
            stalls: d.read32(w, self.tile, self.mover.at(dm::THROTTLE_STALLS))?,
            cycles: d.read32(w, self.tile, self.mover.at(dm::THROTTLE_CYCLES))?,
        })
    }

    /// Cap this mover's prefetch reads (`dm::TXN_PREFETCH`) in flight at `cap` from its next list
    /// (0: `dm::TILE_IN_FLIGHT_CAP`). A mover starts at `dm::PREFETCH_CAP_DEFAULT`.
    pub fn set_prefetch_cap<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        cap: u32,
    ) -> Result<()> {
        d.write32(w, self.tile, self.mover.at(dm::PREFETCH_CAP), cap)?;
        Ok(())
    }

    /// Cap this mover's requests in flight at `cap` from its next list: 0 for
    /// `tt_isa::noc::niu::MAX_IN_FLIGHT`, otherwise clamped to
    /// `1..=MAX_IN_FLIGHT`. A mover starts at `dm::TILE_IN_FLIGHT_CAP`; this is
    /// for the gates that force the throttle and the benchmarks that compare
    /// caps.
    pub fn set_in_flight_cap<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        cap: u32,
    ) -> Result<()> {
        d.write32(w, self.tile, self.mover.at(dm::IN_FLIGHT_CAP), cap)?;
        Ok(())
    }

    /// Whether this mover's image can stamp its work (`dm::caps::STAMPS`, the firmware's `profile`
    /// feature): what profiling needs.
    pub fn stamps(&self) -> bool {
        self.caps & dm::caps::STAMPS != 0
    }

    /// Split each barrier from this mover's next list (`tt_isa::dm::SPLIT_BARRIERS`): arrive at
    /// once, and wait only before the first later entry that is not its own control. Only RISCV
    /// B's images have it (the `profile` image too); NC's and the gather probe's ignore it.
    pub fn set_split_barriers<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        on: bool,
    ) -> Result<()> {
        d.write32(
            w,
            self.tile,
            self.mover.at(dm::SPLIT_BARRIERS),
            u32::from(on),
        )?;
        Ok(())
    }

    /// How many entries this mover has run under a split barrier since it started
    /// (`tt_isa::dm::SPLIT_EARLY`, wrapping): RISCV B's, for gates.
    pub fn split_early<T: Transport>(&self, d: &mut Device<T>, w: &Window) -> Result<u32> {
        Ok(d.read32(w, self.tile, self.mover.at(dm::SPLIT_EARLY))?)
    }

    /// Send this mover's GDDR writes out through `noc` from its next list
    /// (`tt_isa::dm::WRITE_NOC`): NoC #0 with the reads, NoC #1 on port 1 of
    /// every channel, or each in turn. Reads and barriers stay on NoC #0.
    /// Only NC's image has the NoC #1 path: B refuses anything but NoC #0.
    pub fn set_write_noc<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        noc: impl Into<WriteNoc>,
    ) -> Result<()> {
        let noc = noc.into();
        if noc != WriteNoc::Noc0 && self.mover != dm::Mover::NC {
            return Err(DmError::WriteNoc {
                mover: self.mover,
                noc,
            });
        }
        let word = match noc {
            WriteNoc::Noc0 => dm::write_noc::NOC0,
            WriteNoc::Noc1 => dm::write_noc::NOC1,
            WriteNoc::Alternate => dm::write_noc::ALTERNATE,
        };
        d.write32(w, self.tile, self.mover.at(dm::WRITE_NOC), word)?;
        self.write_noc.set(noc);
        Ok(())
    }

    /// Copy all of `from` into this tile's L1 at `to_l1`, through the channel's
    /// endpoint `port`. Returns once the data is in L1.
    pub fn read<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        from: DramRange,
        port: u8,
        to_l1: u32,
    ) -> Result<()> {
        self.run(d, w, op::READ, from, port, to_l1)
    }

    /// Copy `to.len()` bytes of this tile's L1 at `from_l1` over all of `to`.
    /// Returns once the DRAM tile has acknowledged every write.
    pub fn write<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        from_l1: u32,
        to: DramRange,
        port: u8,
    ) -> Result<()> {
        self.run(d, w, op::WRITE, to, port, from_l1)
    }

    fn run<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        op: u32,
        range: DramRange,
        port: u8,
        l1: u32,
    ) -> Result<()> {
        let words = [
            (self.mover.at(dm::OP), op),
            (self.mover.at(dm::CHANNEL), range.channel().index() as u32),
            (self.mover.at(dm::PORT), port as u32),
            (self.mover.at(dm::DRAM_OFFSET), range.offset() as u32),
            (self.mover.at(dm::L1_ADDR), l1),
            (self.mover.at(dm::LEN), range.len() as u32),
        ];
        // The mover's own check, run first, so a bad descriptor costs no PCIe.
        let [(_, o), (_, c), (_, p), (_, off), (_, a), (_, n)] = words;
        if !self.mover.permits(o) {
            return Err(DmError::Invalid(dm::error::DIRECTION));
        }
        Descriptor::decode(self.usable as u32, o, c, p, off, a, n).map_err(DmError::Invalid)?;
        for (at, v) in words {
            d.write32(w, self.tile, at, v)?;
        }
        self.seq = self.seq.wrapping_add(1).max(1);
        d.write32(w, self.tile, self.mover.at(dm::SEQ), self.seq)?;
        self.wait(d, w)
    }

    /// Wait for the last descriptor submitted to finish, and report its error.
    /// Returns at once if nothing is outstanding.
    pub fn wait<T: Transport>(&self, d: &mut Device<T>, w: &Window) -> Result<()> {
        let started = Instant::now();
        let simulated = d.transport().is_simulated();
        let mut ticks = 0u64;
        loop {
            let done = d.read32(w, self.tile, self.mover.at(dm::DONE))?;
            if done == self.seq {
                return match d.read32(w, self.tile, self.mover.at(dm::ERROR))? {
                    dm::error::NONE => Ok(()),
                    code => Err(DmError::Mover(code)),
                };
            }
            let expired = if simulated {
                ticks > 50_000_000
            } else {
                started.elapsed() > self.deadline
            };
            if expired {
                return Err(DmError::TimedOut {
                    seq: self.seq,
                    done,
                    stuck: String::new(),
                });
            }
            d.tick(CYCLES_PER_POLL);
            ticks += CYCLES_PER_POLL as u64;
        }
    }

    /// Hold the mover's core in reset again.
    pub fn stop<T: Transport>(self, d: &mut Device<T>, w: &Window) -> Result<()> {
        d.set_core_reset(w, self.tile, self.mover.core, true)?;
        Ok(())
    }
}

/// Split barriers from a mover's start (`tt_isa::dm::SPLIT_BARRIERS`): on (Inkling
/// 2 Mini -2.73%; `docs/learnings/streaming-dataflow-architecture.md`). A session turns them off only for gates
/// comparing the two (`Session::set_split_barriers`).
pub const SPLIT_BARRIERS_DEFAULT: bool = true;
