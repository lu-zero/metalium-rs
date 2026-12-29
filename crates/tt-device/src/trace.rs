//! Reading a tile's debug timestamper from the host.
//!
//! `TensixTile/DebugTimestamper.md` (identical to Wormhole's): a 64-bit counter
//! that advances every cycle, and an event stream that appends one record to a
//! buffer in L1 per store to `RISCV_DEBUG_REG_TIMESTAMP`. The firmware makes the
//! stores (`tt_firmware::corpus`); this configures the buffer, and decodes it.
//!
//! One store per event and no software timestamp read, which is what makes it
//! strictly better than per-core `mcycle` for lining up what three cores did:
//! every event is stamped by the same counter.

use tt_isa::noc::{NocCoord, NocId};
use tt_isa::tensix::{self, timestamper as ts};

use crate::{Device, Result, Transport, TransportError, Window};

/// One event from the stream: the 29-bit token the firmware wrote, and the
/// counter when it did.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TraceEvent {
    pub token: u32,
    pub cycles: u64,
}

/// The reason [`Device::read_trace`] gives when the stream outran its buffer: the events since it was
/// configured are lost, and the buffer must be configured again.
pub const OVERFLOWED: &str = "the timestamper buffer overflowed; events were dropped";

/// How many times [`Device::wall_clock`] reads the counter before giving up. Its high half changes
/// once in 2^32 cycles, about 3 s, so a second try is already rare: a tile whose high half differs
/// on every one of these is not counting.
const WALL_CLOCK_TRIES: u32 = 8;

/// Refuse a timestamper buffer that is not whole events inside a Tensix tile's L1.
fn refuse_buffer(buffer: u64, bytes: u64) -> Result<()> {
    let whole = buffer % ts::EVENT_BYTES == 0 && bytes % ts::EVENT_BYTES == 0;
    let inside = buffer
        .checked_add(bytes)
        .is_some_and(|end| end <= tensix::L1_SIZE);
    if !whole || !inside {
        return Err(TransportError::Hazard {
            address: buffer,
            reason: "a timestamper buffer is whole 16-byte events inside Tensix L1",
        });
    }
    Ok(())
}

impl<T: Transport> Device<T> {
    /// Point the tile's timestamper stream at `bytes` of L1 from `buffer`, and
    /// start it empty.
    ///
    /// Buffer 0 only; buffer 1 is disabled so a full buffer 0 is an overflow
    /// rather than a silent switch. The stream reset is sticky and has to be
    /// pulsed (`CntlWrite`), and only a status write with the `full` bit set
    /// returns the write position to zero (`StatusWrite`).
    ///
    /// The stream writes wherever these registers say, so a buffer that is not
    /// whole 16-byte events, holds none, or leaves L1 is refused before any of
    /// them is written.
    pub fn configure_trace<N: NocId>(
        &mut self,
        window: &Window,
        tile: NocCoord<N>,
        buffer: u64,
        bytes: u64,
    ) -> Result<()> {
        refuse_buffer(buffer, bytes)?;
        if bytes == 0 {
            return Err(TransportError::Hazard {
                address: buffer,
                reason: "a timestamper buffer holds at least one event",
            });
        }
        self.write32(window, tile, ts::CNTL, 1 << 31)?;
        self.write32(window, tile, ts::BUF0_START, (buffer / 16) as u32)?;
        self.write32(
            window,
            tile,
            ts::BUF0_END,
            ((buffer + bytes) / 16 - 1) as u32,
        )?;
        // Clear buffer 0's `full` (which also zeroes its position) and
        // `overflow`, then release the reset with buffer 0 alone valid.
        self.write32(window, tile, ts::STATUS, (1 << 0) | (1 << 4))?;
        self.write32(window, tile, ts::CNTL, 1)
    }

    /// The events recorded since [`Device::configure_trace`], in order.
    ///
    /// Refuses a stream that overflowed, rather than returning the part that
    /// fitted as though it were all of it, and a write position past L1, which
    /// no buffer [`Device::configure_trace`] accepts can reach.
    pub fn read_trace<N: NocId>(
        &mut self,
        window: &Window,
        tile: NocCoord<N>,
        buffer: u64,
    ) -> Result<Vec<TraceEvent>> {
        let status = self.read32(window, tile, ts::STATUS)?;
        if ts::buf0_overflowed(status) {
            return Err(TransportError::Hazard {
                address: buffer,
                reason: OVERFLOWED,
            });
        }
        let recorded = u64::from(ts::buf0_position(status)) * ts::EVENT_BYTES;
        refuse_buffer(buffer, recorded)?;
        let mut bytes = vec![0u8; recorded as usize];
        self.read(window, tile, buffer, &mut bytes)?;
        Ok(bytes
            .chunks_exact(ts::EVENT_BYTES as usize)
            .map(|e| {
                let word = |i: usize| u32::from_le_bytes([e[i], e[i + 1], e[i + 2], e[i + 3]]);
                TraceEvent {
                    token: word(0) >> 3,
                    cycles: u64::from(word(4)) | (u64::from(word(8)) << 32),
                }
            })
            .collect())
    }

    /// The tile's 64-bit cycle counter, read with the documented retry loop
    /// for when other agents may be reading it too: again while the high half
    /// changed around the low one's read, and an error if it always does.
    pub fn wall_clock<N: NocId>(&mut self, window: &Window, tile: NocCoord<N>) -> Result<u64> {
        for _ in 0..WALL_CLOCK_TRIES {
            let hi = self.read32(window, tile, ts::WALL_CLOCK_L_PLUS_4)?;
            let lo = self.read32(window, tile, ts::WALL_CLOCK_L)?;
            if self.read32(window, tile, ts::WALL_CLOCK_L_PLUS_4)? == hi {
                return Ok(u64::from(lo) | (u64::from(hi) << 32));
            }
        }
        Err(TransportError::Io(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            format!(
                "the cycle counter of tile ({}, {}) gave a different high half on each of \
                 {WALL_CLOCK_TRIES} reads",
                tile.x(),
                tile.y()
            ),
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_control::fake::{device, tile, ScriptedTile};
    use crate::tlb::WindowKind;
    use tt_isa::mailbox::{TRACE_BUFFER, TRACE_BUFFER_BYTES};

    #[test]
    fn a_buffer_of_partial_events_or_past_l1_is_refused_before_any_write() {
        let mut d = device(ScriptedTile::default());
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let end = tensix::L1_SIZE;
        for (buffer, bytes) in [
            (TRACE_BUFFER, 0),
            (TRACE_BUFFER, 8),
            (TRACE_BUFFER, 24),
            (TRACE_BUFFER + 8, 32),
            (end - 16, 32),
            (end, 16),
            (u64::MAX - 15, 16),
            (16, u64::MAX - 15),
        ] {
            let e = d.configure_trace(&w, tile(), buffer, bytes).unwrap_err();
            assert!(
                matches!(e, TransportError::Hazard { .. }),
                "{buffer:#x}+{bytes:#x}: {e}"
            );
        }
        assert!(d.transport().writes.is_empty(), "nothing may be sent");

        d.configure_trace(&w, tile(), TRACE_BUFFER, TRACE_BUFFER_BYTES)
            .unwrap();
        d.configure_trace(&w, tile(), end - 16, 16).unwrap();
        let writes = &d.transport().writes;
        let ends = writes.iter().filter(|(at, _)| *at == ts::BUF0_END);
        let ends: Vec<_> = ends.map(|&(_, value)| u64::from(value)).collect();
        assert_eq!(
            ends,
            [(TRACE_BUFFER + TRACE_BUFFER_BYTES) / 16 - 1, end / 16 - 1]
        );
    }

    #[test]
    fn a_write_position_past_l1_is_not_followed() {
        let position = ((tensix::L1_SIZE - TRACE_BUFFER) / 16 + 1) as u32;
        let mut d = device(ScriptedTile::reading(ts::STATUS, move |_| position << 14));
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let e = d.read_trace(&w, tile(), TRACE_BUFFER).unwrap_err();
        assert!(matches!(e, TransportError::Hazard { .. }), "{e}");
        assert_eq!(d.transport().reads, [ts::STATUS]);
    }

    #[test]
    fn the_wall_clock_reads_again_over_a_carry() {
        // The high half goes from 1 to 2 between the first two reads of it.
        let mut d = device(ScriptedTile::reading(ts::WALL_CLOCK_L_PLUS_4, |read| {
            if read == 0 {
                1
            } else {
                2
            }
        }));
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        assert_eq!(d.wall_clock(&w, tile()).unwrap(), 2 << 32);
        assert_eq!(d.transport().reads.len(), 6, "two tries");
    }

    #[test]
    fn a_wall_clock_that_never_settles_is_an_error() {
        let mut d = device(ScriptedTile::reading(ts::WALL_CLOCK_L_PLUS_4, |read| read));
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let e = d.wall_clock(&w, tile()).unwrap_err();
        assert!(e.to_string().contains("cycle counter"), "{e}");
    }
}
