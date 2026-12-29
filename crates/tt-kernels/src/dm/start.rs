//! Starting a mover on a tile, and what its words held before.

use std::time::Duration;

use tt_device::{Device, Transport, Window};
use tt_isa::dm::{self, Mover};
use tt_isa::dram::Dram;
use tt_isa::mailbox::{offset, status};
use tt_isa::noc::{NocCoord, NocId};

use super::check::{EthWrites, L1Writes};
use super::error::{DmError, Result};
use super::{DataMover, WriteNoc, SPLIT_BARRIERS_DEFAULT};

/// The mover's words [`DataMover::start_on`] reads before it zeroes them
/// ([`DataMover::found_at_start`]): its single descriptor's sequence, completion and error, and its
/// queue's head, completion, error and failed list.
pub const FOUND_WORDS: [u64; 7] = [
    dm::SEQ,
    dm::DONE,
    dm::ERROR,
    dm::QUEUE_HEAD,
    dm::QUEUE_DONE,
    dm::QUEUE_ERROR,
    dm::QUEUE_ERROR_AT,
];

impl<N: NocId> DataMover<N> {
    /// Load `image` (`tt_firmware_images::DM_B`'s bytes) on `tile`'s RISCV B and
    /// start it, for the channels of `dram`.
    ///
    /// `tile` must be the coordinate the host addresses the tile by: the mover
    /// uses it as the return address of its reads.
    pub fn start<T: Transport>(
        d: &mut Device<T>,
        w: &Window,
        tile: NocCoord<N>,
        dram: &Dram,
        image: &[u8],
    ) -> Result<Self> {
        Self::start_on(d, w, tile, dram, Mover::B, image)
    }

    /// [`DataMover::start`] on `mover`'s core: RISCV B, or RISCV NC with
    /// `tt_firmware_images::DM_NC`'s bytes, loaded at the top of L1 and
    /// reached through the stub at NC's reset PC
    /// (`Device::load_and_start_nc`). Each mover has its own mailbox, ring and
    /// scratch (`tt_isa::dm::Mover`), so B's and NC's run side by side.
    pub fn start_on<T: Transport>(
        d: &mut Device<T>,
        w: &Window,
        tile: NocCoord<N>,
        dram: &Dram,
        mover: Mover,
        image: &[u8],
    ) -> Result<Self> {
        if image.len() as u64 > mover.image_max {
            return Err(DmError::NotStarted);
        }
        // Held first: a mover image still running (a recovery that dropped the host's handle,
        // a session given back with `into_device`) would act on the words below as they change
        // -- a queue head zeroed under a `QUEUE_DONE` it had reached is lists to run, from slots
        // of the last process.
        d.set_core_reset(w, tile, mover.core, true)?;
        let mut found = [0u32; FOUND_WORDS.len()];
        for (f, &word) in found.iter_mut().zip(FOUND_WORDS.iter()) {
            *f = d.read32(w, tile, mover.at(word))?;
        }
        d.write32(w, tile, mover.at(dm::MY_X), tile.x() as u32)?;
        d.write32(w, tile, mover.at(dm::MY_Y), tile.y() as u32)?;
        d.write32(w, tile, mover.at(dm::USABLE), dram.usable_mask() as u32)?;
        // L1 survives between processes, and so does every word of the mover's own: a stale
        // `TRACE` from a profiled run would have the mover store to a timestamper ttsim does not
        // model; the queue's words, its slots and its single descriptor are written whole.
        let slots = (0..dm::QUEUE_LEN as u64).map(|i| dm::QUEUE_SLOTS + 4 * i);
        for word in FOUND_WORDS
            .iter()
            .copied()
            .chain([
                dm::OP,
                dm::CHANNEL,
                dm::PORT,
                dm::DRAM_OFFSET,
                dm::L1_ADDR,
                dm::LEN,
                dm::TRACE,
                dm::THROTTLE_STALLS,
                dm::THROTTLE_CYCLES,
                dm::WRITE_NOC,
                dm::CAPS,
                dm::TRACE_PROGRESS,
                dm::TRACE_WINDOW,
                dm::PROBE_GATHER,
                dm::BARRIER_POLL,
                dm::BARRIER_RET,
                dm::CREDIT_RET,
                dm::ACK_WAIT,
                dm::ACK_WAIT + 4,
            ])
            .chain(slots)
        {
            d.write32(w, tile, mover.at(word), 0)?;
        }
        // B's own reads' cap: `TILE_IN_FLIGHT_CAP`, or `TT_IN_FLIGHT_CAP` (a development knob,
        // `docs/guide/matmul.md`: whether a lower cap evens the NoC's
        // service between units). NC's writes keep the tile cap.
        let cap = match mover.core {
            tt_isa::tensix::Core::B => std::env::var("TT_IN_FLIGHT_CAP")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(dm::TILE_IN_FLIGHT_CAP),
            _ => dm::TILE_IN_FLIGHT_CAP,
        };
        d.write32(w, tile, mover.at(dm::IN_FLIGHT_CAP), cap)?;
        if mover.core == tt_isa::tensix::Core::B {
            // The prefetch reads' cap: `PREFETCH_CAP_DEFAULT`, or `TT_PREFETCH_CAP` (a development
            // knob, `docs/guide/matmul.md`; 0 is `TILE_IN_FLIGHT_CAP`).
            let cap = std::env::var("TT_PREFETCH_CAP")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(dm::PREFETCH_CAP_DEFAULT);
            d.write32(w, tile, mover.at(dm::PREFETCH_CAP), cap)?;
            // A weight stream's reads' cap: `STREAM_CAP_DEFAULT`, or `TT_STREAM_CAP` (a development
            // knob, `docs/guide/matmul.md`; 0 is `TILE_IN_FLIGHT_CAP`).
            // `TT_STREAM_CAP_BF16`, a BF16 weights' stream's (`dm::stream_caps`).
            let env = |key: &str, default: u32| {
                std::env::var(key)
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(default)
            };
            let caps = dm::stream_caps(
                env("TT_STREAM_CAP", dm::STREAM_CAP_DEFAULT),
                env("TT_STREAM_CAP_BF16", dm::STREAM_CAP_BF16_DEFAULT),
            );
            d.write32(w, tile, mover.at(dm::STREAM_CAP), caps)?;
            // Split barriers (`dm::SPLIT_BARRIERS`, on by default); a session re-applies its own
            // setting.
            d.write32(
                w,
                tile,
                mover.at(dm::SPLIT_BARRIERS),
                u32::from(SPLIT_BARRIERS_DEFAULT),
            )?;
            d.write32(w, tile, mover.at(dm::SPLIT_EARLY), 0)?;
        }
        let status_at = mover.mailbox + offset::STATUS;
        d.write32(w, tile, status_at, 0)?;
        match mover.core {
            tt_isa::tensix::Core::NC => d.load_and_start_nc(w, tile, image, mover.image_base)?,
            core => d.load_and_start(w, tile, core, image, mover.image_base)?,
        }
        let started = d.wait_for_mailbox(
            w,
            tile,
            status_at,
            mover.mailbox + offset::PANIC_CODE,
            1_000_000,
            |s| s == status::RUNNING,
        )?;
        started.map_err(|_| DmError::NotStarted)?;
        // What this image was built to do: written as `firmware_main` starts, after the
        // status word the wait above is for.
        let caps = d
            .wait_for_mailbox(
                w,
                tile,
                mover.at(dm::CAPS),
                mover.mailbox + offset::PANIC_CODE,
                1_000_000,
                |c| c & dm::caps::VALID != 0,
            )?
            .map_err(|_| DmError::NotStarted)?;
        // Nothing but this image writes them now, and it has queued nothing.
        let mut words = [0u32; 7];
        for (v, word) in words.iter_mut().zip(FOUND_WORDS) {
            *v = d.read32(w, tile, mover.at(word))?;
        }
        if words != [0; 7] {
            return Err(DmError::Unsettled { words });
        }
        Ok(DataMover {
            tile,
            mover,
            usable: dram.usable_mask(),
            seq: 0,
            head: 0,
            in_flight: Default::default(),
            write_at: 0,
            caps,
            found,
            l1_writes: L1Writes::default(),
            held: Vec::new(),
            eth_writes: EthWrites::default(),
            write_noc: std::cell::Cell::new(WriteNoc::Noc0),
            arena: tt_isa::l1::DATA,
            deadline: Duration::from_secs(1),
        })
    }

    /// What [`FOUND_WORDS`] held before the host zeroed them to start this mover: what the
    /// mover before it (this process's, or a previous process's) left behind.
    pub fn found_at_start(&self) -> [u32; FOUND_WORDS.len()] {
        self.found
    }
}
