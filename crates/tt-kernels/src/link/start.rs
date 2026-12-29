//! Bringing the mover up on both ends of a link, each at its session's sequence numbers.

use std::time::{Duration, Instant};

use tt_device::core_control::CYCLES_PER_POLL;
use tt_device::{Device, Transport, Window};
use tt_isa::eth::{mover, EthTile};
use tt_isa::mailbox::status;
use tt_isa::noc::niu::Niu;

use super::error::{LinkError, Result};
use super::ring::RingGeometry;
use super::{Dir, Link, Mover};

#[cfg(doc)]
use super::Signal;

/// The bytes of the mover's mailbox the host zeroes before start, so a record
/// or sequence number from a previous run cannot be mistaken for a new one.
const MAILBOX_SPAN: usize = (mover::ring::END - tt_isa::eth::MAILBOX_BASE) as usize;

static PROBE_SEQ_START: std::sync::Mutex<Option<[u32; 2]>> = std::sync::Mutex::new(None);

/// Start every later queue-mode [`Mover`] of this process at `starts`
/// (`[a -> b, b -> a]`, each nonzero) instead of at random (`None`): the
/// simulator gates' way to a start near the wrap. Never for real work.
#[doc(hidden)]
pub fn probe_seq_start(starts: Option<[u32; 2]>) {
    if let Some(s) = starts {
        assert!(s.iter().all(|&s| s != 0), "a start is never 0");
    }
    *PROBE_SEQ_START.lock().unwrap_or_else(|e| e.into_inner()) = starts;
}

/// Each direction's start for a new session of a mover: random and nonzero, so
/// a record or acknowledgement an earlier session left on the wire (or a
/// partner of one) is out of sequence for this one, not taken (`mover::INBOX`).
/// The host's clock, the process, a count of this process's starts and a
/// stack address, spread by SplitMix64.
fn session_starts() -> [u32; 2] {
    if let Some(s) = *PROBE_SEQ_START.lock().unwrap_or_else(|e| e.into_inner()) {
        return s;
    }
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let clock = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let local = 0u8;
    let mut x = clock
        ^ (u64::from(std::process::id()) << 40)
        ^ count.wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ (std::ptr::addr_of!(local) as u64).rotate_left(17);
    [0, 1].map(|_| loop {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let v = (z ^ (z >> 31)) as u32;
        if v != 0 {
            break v;
        }
    })
}

/// [`session_starts`] for a window, whose numbers do not skip 0: in the lower half, since a session
/// that passed 0 in its first lap would take a place still empty for that record.
fn window_starts() -> [u32; 2] {
    let probe = *PROBE_SEQ_START.lock().unwrap_or_else(|e| e.into_inner());
    probe.unwrap_or_else(|| session_starts().map(|s| (s >> 1).max(1)))
}

/// Start `image` on E1 at `t`: its mailbox zeroed but for its identity and
/// configuration, and, in queue mode, `seqs`: its sends' start (`SENT` and
/// `ACKED`) and its partner's (`RECEIVED`).
#[allow(clippy::too_many_arguments)]
fn start_end<T: Transport>(
    d: &mut Device<T>,
    w: &Window,
    t: EthTile,
    image: &[u8],
    niu: Niu,
    ring: Option<RingGeometry>,
    seqs: [u32; 2],
    window: u32,
) -> Result<()> {
    park_quiesced(d, w, t)?;
    let mut mb = vec![0u8; MAILBOX_SPAN];
    let put = |mb: &mut Vec<u8>, addr: u64, v: u32| {
        let i = (addr - tt_isa::eth::MAILBOX_BASE) as usize;
        mb[i..i + 4].copy_from_slice(&v.to_le_bytes());
    };
    let c = t.coord();
    put(&mut mb, mover::MY_X, c.x() as u32);
    put(&mut mb, mover::MY_Y, c.y() as u32);
    put(
        &mut mb,
        mover::LANDING_WAIT,
        u32::from(!d.transport().is_simulated()),
    );
    put(&mut mb, mover::queue::NOC, u32::from(niu == Niu::Noc1));
    put(&mut mb, mover::SENT, seqs[0]);
    put(&mut mb, mover::ACKED, seqs[0]);
    put(&mut mb, mover::RECEIVED, seqs[1]);
    put(&mut mb, mover::queue::WINDOW, window);
    if window != 0 {
        // A window's two counts acknowledged are numbers of transfers too.
        for at in [mover::ring::TX_ACKED, mover::ring::TX_ACKED + 4] {
            put(&mut mb, at, seqs[0]);
        }
    }
    if let Some(g) = ring {
        put(&mut mb, mover::ring::MODE, 1);
        put(&mut mb, mover::ring::DEPTH, g.depth);
        put(&mut mb, mover::ring::SLOT_BYTES, g.slot_bytes);
        put(&mut mb, mover::queue::DOORBELL_X, mover::NO_TILE);
        put(&mut mb, mover::ring::TX_FREED_XY, mover::NO_TILE);
    }
    d.eth_write(w, t, tt_isa::eth::MAILBOX_BASE, &mb)?;
    d.load_and_start_e1(w, t, image)?;
    match d.wait_for_e1_status(w, t, 400_000, |s| s == status::RUNNING)? {
        Ok(_) => Ok(()),
        Err(_) => Err(LinkError::NotStarted),
    }
}

/// [`Mover::start_on`]'s refusal of NoC #0 off the simulator.
fn refuse_noc0(niu: Niu, simulated: bool) -> Result<()> {
    if niu == Niu::Noc0 && !simulated {
        return Err(LinkError::Invalid(
            "E1 on NoC #0 collides with base firmware on E0 (docs/guide/multi-card.md): \
             silicon E1s issue on NoC #1 only",
        ));
    }
    Ok(())
}

/// Hold E1 at `t` in reset with no NoC request in flight: ask its loop to
/// quiesce (`mover::queue::QUIESCE`), wait (bounded) for its acknowledgement,
/// then park it. Returns whether it acknowledged: an E1 already parked, or
/// running an image without the handshake, does not, and is parked anyway --
/// as before, which is what risked a request across the reset.
pub fn park_quiesced<T: Transport>(d: &mut Device<T>, w: &Window, t: EthTile) -> Result<bool> {
    let c = t.coord();
    // An earlier acknowledgement stays in L1: clear it (and land the clear)
    // before asking, or a parked E1 would seem to answer.
    d.write32(w, c, mover::queue::QUIESCED, 0)?;
    let _ = d.read32(w, c, mover::queue::QUIESCED)?;
    d.write32(w, c, mover::queue::QUIESCE, 1)?;
    let simulated = d.transport().is_simulated();
    let started = Instant::now();
    let mut ticks = 0u64;
    let acked = loop {
        if d.read32(w, c, mover::queue::QUIESCED)? != 0 {
            break true;
        }
        let expired = if simulated {
            ticks > 200_000
        } else {
            started.elapsed() > Duration::from_millis(5)
        };
        if expired {
            break false;
        }
        d.tick(CYCLES_PER_POLL);
        ticks += CYCLES_PER_POLL as u64;
    };
    d.park_e1(w, t)?;
    Ok(acked)
}

impl Mover {
    /// Start `image` (the `eth_e1` mover) on E1 at both ends of `link`,
    /// issuing every NoC request on NoC #1 ([`Mover::start_on`]).
    #[allow(clippy::too_many_arguments)]
    pub fn start<T: Transport, U: Transport>(
        a: &mut Device<T>,
        wa: &Window,
        b: &mut Device<U>,
        wb: &Window,
        link: Link,
        image: &[u8],
    ) -> Result<Self> {
        Self::start_on(a, wa, b, wb, link, image, Niu::Noc1)
    }

    /// [`Mover::start`], both ends issuing every NoC request on `niu`.
    ///
    /// **NoC #1 on silicon, always.** Base firmware on E0 uses NoC #0
    /// continuously, through the same command-buffer numbers (tt-metal
    /// `active_erisc.cc:239-244`; this repo's `silicon_probe_eth_hang`, runs
    /// `1795964913`-`1795965347`): an E1 on NoC #0 had a request never
    /// complete in 3 of 3 runs and lost atomic additions, and one run took a
    /// link's base firmware down with it; on NoC #1, 40 of 40 processes clean.
    /// So `Niu::Noc0` is refused on silicon by name; ttsim, which runs no base
    /// firmware, keeps it for the gates of [`Signal::Ethernet`] (NoC #0 only:
    /// an Ethernet tile's NoC #1 coordinate is not established). On NoC #1,
    /// GDDR is reached only through each channel's NoC #1 port.
    #[allow(clippy::too_many_arguments)]
    pub fn start_on<T: Transport, U: Transport>(
        a: &mut Device<T>,
        wa: &Window,
        b: &mut Device<U>,
        wb: &Window,
        link: Link,
        image: &[u8],
        niu: Niu,
    ) -> Result<Self> {
        refuse_noc0(
            niu,
            a.transport().is_simulated() && b.transport().is_simulated(),
        )?;
        Self::start_unchecked(a, wa, b, wb, link, image, niu)
    }

    /// [`Mover::start_on`] without the NoC #0 refusal: **only**
    /// `silicon_probe_eth_hang`'s named negative controls, which reproduce
    /// H1's failure on purpose. Anything else on NoC #0 on silicon risks a
    /// hung E1 and a base firmware that drops its link (reset the cards after).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn start_noc0_negative_control<T: Transport, U: Transport>(
        a: &mut Device<T>,
        wa: &Window,
        b: &mut Device<U>,
        wb: &Window,
        link: Link,
        image: &[u8],
    ) -> Result<Self> {
        Self::start_unchecked(a, wa, b, wb, link, image, Niu::Noc0)
    }

    #[allow(clippy::too_many_arguments)]
    fn start_unchecked<T: Transport, U: Transport>(
        a: &mut Device<T>,
        wa: &Window,
        b: &mut Device<U>,
        wb: &Window,
        link: Link,
        image: &[u8],
        niu: Niu,
    ) -> Result<Self> {
        let start = session_starts();
        start_end(a, wa, link.a, image, niu, None, start, 0)?;
        start_end(b, wb, link.b, image, niu, None, [start[1], start[0]], 0)?;
        Ok(Mover {
            link,
            seq: start,
            start,
            posted: [false, false],
            queued: [false, false],
            niu,
            deadline: Duration::from_secs(2),
            ring: None,
            one_way: None,
        })
    }

    /// [`Mover::start_on`] for a link whose queue sends in `dir` only, `window` transfers under
    /// way at once ([`mover::queue::WINDOW`]; 0, one at a time as [`Mover::start_on`]). A
    /// transfer is then a vectored entry of at most [`Mover::max_transfer`] bytes. Host-posted
    /// sends go either way until the queue is loaded, and none after.
    #[allow(clippy::too_many_arguments)]
    pub fn start_one_way<T: Transport, U: Transport>(
        a: &mut Device<T>,
        wa: &Window,
        b: &mut Device<U>,
        wb: &Window,
        link: Link,
        image: &[u8],
        niu: Niu,
        dir: Dir,
        window: u32,
    ) -> Result<Self> {
        if !mover::queue::is_window(window) {
            return Err(LinkError::Invalid(
                "a window is 0 or a power of two up to WINDOW_MAX",
            ));
        }
        if window == 0 {
            return Self::start_on(a, wa, b, wb, link, image, niu);
        }
        refuse_noc0(
            niu,
            a.transport().is_simulated() && b.transport().is_simulated(),
        )?;
        let start = window_starts();
        start_end(a, wa, link.a, image, niu, None, start, window)?;
        let back = [start[1], start[0]];
        start_end(b, wb, link.b, image, niu, None, back, window)?;
        Ok(Mover {
            link,
            seq: start,
            start,
            posted: [false, false],
            queued: [false, false],
            niu,
            deadline: Duration::from_secs(2),
            ring: None,
            one_way: Some((dir, window)),
        })
    }

    /// Start `image` on E1 at both ends of `link` in **ring mode**
    /// ([`mover::ring`]), every NoC request on NoC #1, with `geometry`'s
    /// slots each way and every count at zero. Pages are loaded with
    /// [`Mover::load_ring`]. Queue mode and host-posted sends are off.
    #[allow(clippy::too_many_arguments)]
    pub fn start_ring<T: Transport, U: Transport>(
        a: &mut Device<T>,
        wa: &Window,
        b: &mut Device<U>,
        wb: &Window,
        link: Link,
        image: &[u8],
        geometry: RingGeometry,
    ) -> Result<Self> {
        geometry.check()?;
        let zero = [0, 0];
        start_end(a, wa, link.a, image, Niu::Noc1, Some(geometry), zero, 0)?;
        start_end(b, wb, link.b, image, Niu::Noc1, Some(geometry), zero, 0)?;
        Ok(Mover {
            link,
            seq: [0, 0],
            start: [0, 0],
            posted: [false, false],
            queued: [true, true],
            niu: Niu::Noc1,
            deadline: Duration::from_secs(2),
            ring: Some(geometry),
            one_way: None,
        })
    }
}
