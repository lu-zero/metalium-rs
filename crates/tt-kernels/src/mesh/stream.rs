//! A replay whose sender lists are too long for one load: streamed while the cards run.

use tt_device::Transport;

use super::error::{MeshError, Result};
use super::Mesh;
use crate::link::{Entry, LinkError, Mover, QueueStream, RingShape, StreamFault, StreamStats};
use crate::session::Session;

#[cfg(doc)]
use super::ARRIVED;

/// The code a failed streamed replay cancels every card's exchange waits with
/// (`crate::channel::cancel`, `tt_isa::dataflow::ABORT`).
pub const STREAM_ABORT: u32 = 0x5E_E1_57;

impl<T: Transport> Mesh<T>
where
    Session<T>: Send,
{
    /// What each lane's stream saw in the last replay that streamed its list: how near E1
    /// came to its bound (`min_ahead`) and how long it waited there (`stalled`). `None` for a
    /// sender whose lists were all loaded whole.
    pub fn stream_stats(&self) -> Vec<Option<StreamStats>> {
        self.lanes.iter().map(|l| l.streamed).collect()
    }

    /// Start streaming lane `s`'s sends through its sender's ring (`link::QueueStream`): the
    /// sender settled, every entry checked, the first window written. `probe`: a ring of that
    /// many slots ([`probe_stream`]), 0 the list's own ([`RingShape::for_list`]).
    pub(super) fn stream_start(
        &mut self,
        s: usize,
        list: &[Entry],
        probe: u32,
    ) -> Result<QueueStream> {
        self.lanes[s].loaded = None;
        self.settle_sender(s)?;
        let lane = &mut self.lanes[s];
        let (from, dir, bell) = (lane.from, lane.dir(), lane.doorbell());
        let (c, m) = (&mut self.cards[from], &mut lane.mover);
        let encoded = m.encode(list)?;
        let ring = match probe {
            0 => RingShape::for_list(&encoded),
            n => RingShape::with_slots(n),
        }
        .ok_or_else(|| {
            MeshError::Refused(format!(
                "card {from}'s sender list has an entry no ring holds"
            ))
        })?;
        let mut st = m.stream_start(c.session.device(), &c.window, dir, bell, encoded, ring)?;
        if st.base() != lane.rung {
            return Err(MeshError::Refused(format!(
                "card {from}'s sender has sent {} transfers, its ops rang {}",
                st.base(),
                lane.rung
            )));
        }
        st.set_fault(
            match PROBE_STREAM_FAULT.load(std::sync::atomic::Ordering::Relaxed) {
                1 => Some(StreamFault::LimitEarly),
                2 => Some(StreamFault::SlotEarly),
                3 => Some(StreamFault::NoAdvance),
                _ => None,
            },
        );
        Ok(st)
    }

    /// Refill each stream as its sender sends, until every entry is written: E1 sends the rest
    /// with no host. Fails, naming the card, on a refill's error or a stall: no stream's
    /// sender has sent anything for [`STREAM_STALL`] (on the simulator, that many polls' cycles).
    pub(super) fn stream(&mut self, streams: &mut [Option<QueueStream>]) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        let simulated = self
            .cards
            .iter_mut()
            .any(|c| c.session.device().transport().is_simulated());
        let delay = PROBE_STREAM_DELAY.load(Relaxed);
        let mut quiet = std::time::Instant::now();
        let mut quiet_ticks = 0u64;
        loop {
            let mut pending = None;
            let mut moved = false;
            for (s, st) in streams.iter_mut().enumerate() {
                let Some(st) = st.as_mut().filter(|st| !st.written_all()) else {
                    continue;
                };
                pending.get_or_insert(s);
                let lane = &self.lanes[s];
                let c = &mut self.cards[lane.from];
                let before = st.sent();
                (lane.mover)
                    .stream_refill(c.session.device(), &c.window, st)
                    .map_err(|e| MeshError::Stream {
                        card: lane.from,
                        why: e.to_string(),
                    })?;
                moved |= st.sent() != before;
            }
            let Some(s) = pending else {
                return Ok(());
            };
            if moved {
                quiet = std::time::Instant::now();
                quiet_ticks = 0;
            }
            let stalled = match simulated {
                true => quiet_ticks > STREAM_STALL_TICKS,
                false => quiet.elapsed() > STREAM_STALL,
            };
            if stalled {
                let st = streams[s].as_ref().expect("pending");
                let from = self.lanes[s].from;
                let end = self.lanes[s].end_on(from);
                let c = &mut self.cards[from];
                let code = c
                    .session
                    .device()
                    .read32(&c.window, end.coord(), tt_isa::eth::mover::ERROR)
                    .map_err(LinkError::from)?;
                if std::env::var("TT_STALL_DUMP").is_ok_and(|v| v == "1") {
                    self.dump_ends();
                }
                return Err(MeshError::Stream {
                    card: from,
                    why: format!(
                        "its sender sent nothing for {} with {} of {} transfers written and {} \
                         sent (E1's error code {code})",
                        match simulated {
                            true => format!("{STREAM_STALL_TICKS} cycles"),
                            false => format!("{STREAM_STALL:?}"),
                        },
                        st.written(),
                        st.len(),
                        st.sent(),
                    ),
                });
            }
            if simulated {
                let ticks = tt_device::core_control::CYCLES_PER_POLL + delay;
                self.cards[0].session.device().tick(ticks);
                quiet_ticks += u64::from(ticks);
            } else if delay != 0 {
                std::thread::sleep(std::time::Duration::from_micros(u64::from(delay)));
            }
        }
    }

    /// Each card's Ethernet tiles' NoC #1 interface, on stderr (`TT_STALL_DUMP=1`): what E1
    /// had asked of the network when its exchange stalled.
    fn dump_ends(&mut self) {
        for (s, c) in self.cards.iter_mut().enumerate() {
            let on_card = self.lanes.iter().enumerate();
            for (l, lane) in on_card.filter(|(_, l)| l.ends().contains(&s)) {
                let end = lane.end_on(s);
                let state = Mover::niu1(c.session.device(), &c.window, end);
                eprintln!("card {s}, link {l}'s end, NoC #1: {state:x?}");
            }
        }
    }

    /// Cancel every card's exchange waits ([`STREAM_ABORT`]): each card's exchange op waits on
    /// its neighbours' units' [`ARRIVED`] words, and every credit poll reads that tile's abort word.
    pub(super) fn abort_exchanges(&mut self) {
        for c in &mut self.cards {
            for &tile in &c.words {
                let _ = crate::channel::cancel(c.session.device(), &c.window, tile, STREAM_ABORT);
            }
        }
    }
}

/// A streamed replay fails when no stream's sender has sent anything for this long, its cards
/// running: longer than any op between two exchanges.
const STREAM_STALL: std::time::Duration = std::time::Duration::from_secs(10);
/// [`STREAM_STALL`] on the simulator, in cycles.
const STREAM_STALL_TICKS: u64 = 10_000_000;

/// A probe: stream every mesh trace's sender list through a ring of this many slots (0: only a
/// list the region does not hold whole, through its own ring).
pub(super) static PROBE_STREAM_SLOTS: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);
/// A probe: the streams' hazard-rule mutation (1 `LimitEarly`, 2 `SlotEarly`, 3 `NoAdvance`).
static PROBE_STREAM_FAULT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// A probe: a slower refill, this many more cycles between polls on the simulator (µs on a card).
static PROBE_STREAM_DELAY: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A probe: stream every mesh trace's sender lists through rings of `slots` slots (`None`: only
/// lists the region does not hold, through their own), with `fault` mutating the hazard rule and
/// `delay` more cycles between refills. Process-wide; for gates on the simulator, whose captures
/// are too small to outgrow the region.
#[doc(hidden)]
pub fn probe_stream(slots: Option<u32>, fault: Option<StreamFault>, delay: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    PROBE_STREAM_SLOTS.store(slots.unwrap_or(0), Relaxed);
    PROBE_STREAM_FAULT.store(
        match fault {
            None => 0,
            Some(StreamFault::LimitEarly) => 1,
            Some(StreamFault::SlotEarly) => 2,
            Some(StreamFault::NoAdvance) => 3,
        },
        Relaxed,
    );
    PROBE_STREAM_DELAY.store(delay, Relaxed);
}
