//! What a mover, its NoC interface and its link say of themselves, for telling why one stopped.

use tt_device::{Device, Transport, Window};
use tt_isa::eth::{mover, EthTile};

use super::error::{LinkError, Result};
use super::Mover;

/// One step an E1 mover recorded ([`mover::event`]), for send or record
/// `seq`, at `cycles` of that E1's own 32-bit counter -- which wraps, so
/// spans are `b.cycles.wrapping_sub(a.cycles)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EthEvent {
    pub event: u32,
    pub seq: u32,
    pub cycles: u32,
}

/// What one end of a mover reports in its mailbox, read in one go: for
/// telling which end of a stalled exchange stopped, and why
/// ([`Mover::state`]).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct EndState {
    /// The loop's counter: two reads apart that differ, the end is running.
    pub heartbeat: u32,
    pub error: u32,
    pub sent: u32,
    pub acked: u32,
    /// The last acknowledgement word the partner wrote.
    pub ack_word: u32,
    pub received: u32,
    /// Words 0 and 7 of the last record that landed (equal once it is whole).
    pub inbox: [u32; 2],
    pub queue_len: u32,
    pub issued: u32,
    pub limit: u32,
    pub ready: u32,
    pub signalled: u32,
    /// The step the loop is in (`mover::event`; 0 between steps).
    pub phase: u32,
    /// Requests outstanding when a NoC wait gave up (`mover::error::NOC`).
    pub noc_stuck: u32,
    /// The last signal's returned old value, the signals whose old value was
    /// not the last plus one, and the first such `[previous, returned]`.
    pub last_old: u32,
    pub anomalies: u32,
    pub anomaly: [u32; 2],
}

/// An Ethernet tile's NoC #0 interface, read from outside (`NoC/MemoryMap.md`,
/// `Counters.md`): what E1 cannot report once its loop has stopped, and what
/// E0's base firmware does on the same NIU ([`Mover::niu`]).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct NiuState {
    /// `NIU_MST_REQS_OUTSTANDING_ID(i)`, every transaction ID (E1 uses 1).
    pub outstanding: [u8; 16],
    /// The first sixteen counters (`NIU_BASE + 0x200`): atomic responses,
    /// write acknowledgements, read responses and the rest, each wrapping.
    pub counters: [u32; 16],
    /// Each request initiator's `NOC_CMD_CTRL` (bit 0: a request not yet
    /// taken).
    pub cmd_ctrl: [u32; 4],
    /// Initiator 0's target address (low), return address (low), control and
    /// `NOC_AT_LEN_BE`: the last request written through it, by whichever core.
    pub initiator0: [u32; 4],
}

/// Base firmware's view of an Ethernet tile's link, and its TX queue 2 (the
/// one E1 sends on), read from outside ([`Mover::link_health`]):
/// retrains, flaps, and a TX command that
/// never ends). Field offsets from tt-metal's Blackhole `eth_fw_api.h`
/// (`eth_live_status_t` at `BOOT_RESULTS + 512` = `0x7CE00`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct LinkHealth {
    pub retrain_count: u32,
    pub rx_link_up: u32,
    pub link_flap_count: u32,
    pub link_poll_alive_count: u32,
    /// Low words of the cumulative counters: received frames dropped,
    /// corrected and uncorrected codewords, TXQ2 resends, RXQ2 drops.
    pub frames_rxd_dropped: u32,
    pub corr_cw: u32,
    pub uncorr_cw: u32,
    pub txq2_resend: u32,
    pub rxq2_drop: u32,
    /// The PCS status register (`0xFFB9_800C`, `is_link_up`'s).
    pub pcs_status: u32,
    /// TXQ2's first sixteen registers (`CTRL`, `CMD`, `STATUS`, ...).
    pub txq2: [u32; 16],
}

impl Mover {
    /// `tile`'s NoC #0 interface registers ([`NiuState`]). Reads only, of
    /// read-only counters and of initiator registers; never a write. Refused on
    /// ttsim, which does not model them.
    pub fn niu<T: Transport>(d: &mut Device<T>, w: &Window, tile: EthTile) -> Result<NiuState> {
        Self::niu_at(d, w, tile, tt_isa::noc::niu::NOC0_BASE)
    }

    /// `tile`'s NoC #1 interface, as [`Mover::niu`] reads NoC #0's.
    pub fn niu1<T: Transport>(d: &mut Device<T>, w: &Window, tile: EthTile) -> Result<NiuState> {
        Self::niu_at(d, w, tile, tt_isa::noc::niu::NOC1_BASE)
    }

    fn niu_at<T: Transport>(
        d: &mut Device<T>,
        w: &Window,
        tile: EthTile,
        base: u64,
    ) -> Result<NiuState> {
        use tt_isa::noc::niu::initiator;
        if d.transport().is_simulated() {
            return Err(LinkError::Invalid(
                "ttsim does not model an Ethernet tile's NIU counters and ends the process on a \
                 read of most (divergence row 106): silicon-only",
            ));
        }
        let c = tile.coord();
        let mut s = NiuState::default();
        for i in 0..16u64 {
            s.counters[i as usize] = d.read32(w, c, base + 0x200 + i * 4)?;
            s.outstanding[i as usize] = d.read32(w, c, base + 0x240 + i * 4)? as u8;
        }
        for k in 0..4u64 {
            s.cmd_ctrl[k as usize] =
                d.read32(w, c, base + k * initiator::STRIDE + initiator::CMD_CTRL)?;
        }
        for (i, off) in [
            initiator::TARG_ADDR_LO,
            initiator::RET_ADDR_LO,
            initiator::CTRL,
            initiator::AT_LEN_BE,
        ]
        .into_iter()
        .enumerate()
        {
            s.initiator0[i] = d.read32(w, c, base + off)?;
        }
        Ok(s)
    }

    /// `tile`'s link health ([`LinkHealth`]): host reads of base firmware's
    /// L1 and of Ethernet registers, never a write. Silicon-only (ttsim models
    /// neither).
    pub fn link_health<T: Transport>(
        d: &mut Device<T>,
        w: &Window,
        tile: EthTile,
    ) -> Result<LinkHealth> {
        if d.transport().is_simulated() {
            return Err(LinkError::Invalid(
                "ttsim does not model base firmware's link status: silicon-only",
            ));
        }
        const LIVE: u64 = tt_isa::eth::BOOT_RESULTS + 512;
        let c = tile.coord();
        let mut r = |addr: u64| d.read32(w, c, addr);
        let word = |i: u64| LIVE + 4 * i;
        let mut h = LinkHealth {
            retrain_count: r(word(0))?,
            rx_link_up: r(word(1))?,
            link_flap_count: r(word(2))?,
            link_poll_alive_count: r(word(3))?,
            frames_rxd_dropped: r(word(26))?,
            corr_cw: r(word(36))?,
            uncorr_cw: r(word(38))?,
            txq2_resend: r(word(44))?,
            rxq2_drop: r(word(50))?,
            pcs_status: r(0xFFB9_800C)?,
            txq2: [0; 16],
        };
        for i in 0..16u64 {
            h.txq2[i as usize] = r(tt_isa::eth::txq_base(tt_isa::eth::DATA_QUEUE) + 4 * i)?;
        }
        Ok(h)
    }

    /// `end`'s mailbox words ([`EndState`]), on the chip `d` opens. Reads only.
    pub fn state<T: Transport>(d: &mut Device<T>, w: &Window, end: EthTile) -> Result<EndState> {
        let c = end.coord();
        let mut r = |addr: u64| d.read32(w, c, addr);
        Ok(EndState {
            heartbeat: r(tt_isa::eth::MAILBOX_BASE + tt_isa::mailbox::offset::HEARTBEAT)?,
            error: r(mover::ERROR)?,
            sent: r(mover::SENT)?,
            acked: r(mover::ACKED)?,
            ack_word: r(mover::ACK)?,
            received: r(mover::RECEIVED)?,
            inbox: [r(mover::INBOX)?, r(mover::INBOX + 28)?],
            queue_len: r(mover::queue::LEN)?,
            issued: r(mover::queue::ISSUED)?,
            limit: r(mover::queue::LIMIT)?,
            ready: r(mover::queue::READY)?,
            signalled: r(mover::queue::SIGNALLED)?,
            phase: r(mover::queue::PHASE)?,
            noc_stuck: r(mover::queue::NOC_STUCK)?,
            last_old: r(mover::queue::LAST_OLD)?,
            anomalies: r(mover::queue::ANOMALIES)?,
            anomaly: [
                r(mover::queue::ANOMALY_PREV)?,
                r(mover::queue::ANOMALY_OLD)?,
            ],
        })
    }

    /// Start or stop recording at `end` ([`mover::TRACE`]), emptying its
    /// ring. Only between sends: the mover appends while it works.
    ///
    /// Refused on the simulator, which does not model the cycle counter the
    /// mover stamps events with (divergence row 71).
    pub fn set_trace<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        end: EthTile,
        on: bool,
    ) -> Result<()> {
        if on && d.transport().is_simulated() {
            return Err(LinkError::Invalid(
                "ttsim does not model E1's cycle counter (divergence row 71): tracing is silicon-only",
            ));
        }
        let c = end.coord();
        d.write32(w, c, mover::TRACE_COUNT, 0)?;
        d.write32(w, c, mover::TRACE, u32::from(on))?;
        // Posted: read back so the next send finds the ring empty.
        let _ = d.read32(w, c, mover::TRACE)?;
        Ok(())
    }

    /// What `end` recorded since [`Mover::set_trace`] or the last take, in
    /// order, and empty its ring. Refuses a ring that filled, rather than
    /// returning the part that fitted as all of it.
    pub fn take_trace<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        end: EthTile,
    ) -> Result<Vec<EthEvent>> {
        match self.take_trace_prefix(d, w, end)? {
            (_, true) => Err(LinkError::Invalid(
                "the E1 trace ring filled; events were dropped",
            )),
            (events, false) => Ok(events),
        }
    }

    /// [`Mover::take_trace`], a ring that filled returned as what it holds -- the first
    /// [`mover::TRACE_EVENTS`] events, the mover having stopped there rather than wrapped --
    /// and `true`.
    pub fn take_trace_prefix<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        end: EthTile,
    ) -> Result<(Vec<EthEvent>, bool)> {
        let c = end.coord();
        let count = d.read32(w, c, mover::TRACE_COUNT)?;
        let filled = count >= mover::TRACE_EVENTS;
        let n = count.min(mover::TRACE_EVENTS);
        let mut bytes = vec![0u8; n as usize * mover::TRACE_RECORD_BYTES as usize];
        d.eth_read(w, end, mover::TRACE_RING, &mut bytes)?;
        d.write32(w, c, mover::TRACE_COUNT, 0)?;
        let _ = d.read32(w, c, mover::TRACE_COUNT)?;
        let events = bytes
            .chunks_exact(mover::TRACE_RECORD_BYTES as usize)
            .map(|r| {
                let word = |i: usize| u32::from_le_bytes([r[i], r[i + 1], r[i + 2], r[i + 3]]);
                EthEvent {
                    event: word(0),
                    seq: word(4),
                    cycles: word(8),
                }
            })
            .collect();
        Ok((events, filled))
    }
}
