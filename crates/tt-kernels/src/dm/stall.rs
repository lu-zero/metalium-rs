//! A queue that makes no progress: the wait that asks after the other units, and what a stopped
//! mover's words say.

use std::time::{Duration, Instant};

use tt_device::core_control::CYCLES_PER_POLL;
use tt_device::{Device, Transport, Window};
use tt_isa::dm::{self};
use tt_isa::noc::NocId;

use super::error::{DmError, Result};
use super::DataMover;

/// How long a queue may make no progress before [`DataMover::drain_watching`] asks whether
/// another unit's queue has stopped on a refusal, and again every as long: short against the
/// deadline (a second), long against a list's run.
pub const PEER_WATCH: Duration = Duration::from_millis(20);

/// [`DataMover::drain_watching`]'s question: has another unit's queue stopped on a refusal?
pub type PeerQuestion<'a, T> = dyn FnMut(&mut Device<T>) -> bool + 'a;

/// [`PEER_WATCH`] on ttsim, in simulated cycles (against its 50M-cycle budget).
pub const PEER_WATCH_CYCLES: u64 = 1_000_000;

impl<N: NocId> DataMover<N> {
    /// [`DataMover::drain`], and while the queue makes no progress, every [`PEER_WATCH`] (on
    /// ttsim, [`PEER_WATCH_CYCLES`] simulated cycles) `peer_refused` asked whether another unit's
    /// queue has stopped on a refusal: if so, [`DmError::PeerRefused`] at once. A unit whose op
    /// ends at a barrier waits there for every unit of the op; one that refused never arrives, so
    /// without the question the wait ran to the deadline and reported this unit's time-out, not the
    /// refusal. A queue that moves is never asked about.
    pub fn drain_watching<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        peer_refused: &mut PeerQuestion<'_, T>,
    ) -> Result<()> {
        self.wait_for_watching(d, w, self.head, Some(peer_refused))
    }

    pub(super) fn wait_for_watching<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        number: u32,
        mut peer_refused: Option<&mut PeerQuestion<'_, T>>,
    ) -> Result<()> {
        let simulated = d.transport().is_simulated();
        let first = self.refresh(d, w)?;
        // Done already, as a sync finds most queues: no more reads.
        if (first.wrapping_sub(number) as i32) >= 0 {
            return Ok(());
        }
        let (mut last, mut since, mut ticks) = (first, Instant::now(), 0u64);
        let (mut watched, mut watched_ticks) = (Instant::now(), 0u64);
        let mut trace_progress = d.read32(w, self.tile, self.mover.at(dm::TRACE_PROGRESS))?;
        loop {
            let done = self.refresh(d, w)?;
            if (done.wrapping_sub(number) as i32) >= 0 {
                return Ok(());
            }
            if done != last {
                (last, since, ticks) = (done, Instant::now(), 0);
                (watched, watched_ticks) = (Instant::now(), 0);
            }
            let due = match simulated {
                true => ticks >= watched_ticks + PEER_WATCH_CYCLES,
                false => watched.elapsed() >= PEER_WATCH,
            };
            if let Some(refused) = peer_refused.as_mut().filter(|_| due) {
                (watched, watched_ticks) = (Instant::now(), ticks);
                if refused(d) {
                    return Err(DmError::PeerRefused { seq: number, done });
                }
            }
            let stuck = if simulated {
                ticks > 50_000_000
            } else {
                since.elapsed() > self.deadline
            };
            if stuck {
                // A replay is one queue entry, but may contain thousands of
                // kernels and copies. Completed chunks establish progress
                // without extending the budget for an actually stalled chunk.
                let progress = d.read32(w, self.tile, self.mover.at(dm::TRACE_PROGRESS))?;
                if progress != trace_progress {
                    trace_progress = progress;
                    (since, ticks) = (Instant::now(), 0);
                    continue;
                }
                if std::env::var("TT_STALL_DUMP").is_ok_and(|v| v == "1") {
                    self.dump_stall(d, w);
                }
                eprintln!(
                    "data mover: list {number} on tile ({}, {}) timed out (last finished {done}); reading the list and the credit words",
                    self.tile.x(),
                    self.tile.y()
                );
                let stuck = self.stuck_list(d, w, done);
                eprintln!("data mover: {stuck}");
                return Err(DmError::TimedOut {
                    seq: number,
                    done,
                    stuck,
                });
            }
            d.tick(CYCLES_PER_POLL);
            ticks += CYCLES_PER_POLL as u64;
        }
    }

    /// The list a time-out waited on, as the tile holds it, and the tile's credit words: read on the
    /// time-out path only, so a hang names what it waits for (a `WAIT_CREDIT` and the word it polls,
    /// a `CALL`, a barrier) where the queue's numbers alone do not. The list after `done` is the
    /// one running: the mover counts a list done only once it has finished.
    fn stuck_list<T: Transport>(&self, d: &mut Device<T>, w: &Window, done: u32) -> String {
        use tt_isa::dm::op;
        let running = done.wrapping_add(1);
        let Some(&(_, first, n)) = self.in_flight.iter().find(|f| f.0 == running) else {
            return format!("list {running} is not one this host queued");
        };
        let name = |code: u32| match code {
            op::READ => "READ".to_string(),
            op::WRITE => "WRITE".to_string(),
            op::WAIT => "WAIT".to_string(),
            op::BARRIER => "BARRIER".to_string(),
            op::CALL => "CALL".to_string(),
            op::PAIR => "PAIR".to_string(),
            op::PAIR_CALL => "PAIR_CALL".to_string(),
            op::CREDIT => "CREDIT".to_string(),
            op::WAIT_CREDIT => "WAIT_CREDIT".to_string(),
            c => format!("{c:#x}"),
        };
        // The credit word an address names, if it is one.
        let word = |a: u32| {
            (0..dm::CREDIT_WORDS)
                .find(|&i| dm::credit_word(i) == a)
                .map_or_else(|| format!("{a:#x}"), |i| format!("credit {i}"))
        };
        let shown = n.min(6);
        let mut entries = Vec::new();
        for e in 0..shown {
            let at = self.mover.list + (first + e) as u64 * dm::ENTRY_BYTES;
            let words: Vec<u32> = (0..8)
                .map(|k| d.read32(w, self.tile, at + 4 * k).unwrap_or(u32::MAX))
                .collect();
            entries.push(match words[0] {
                op::WAIT_CREDIT | op::CREDIT => {
                    format!("{} {} {:#x}", name(words[0]), word(words[1]), words[2])
                }
                c => format!(
                    "{} {}",
                    name(c),
                    words[1..]
                        .iter()
                        .map(|v| format!("{v:#x}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                ),
            });
        }
        let credits: Vec<String> = (0..dm::CREDIT_WORDS)
            .map(
                |i| match d.read32(w, self.tile, dm::credit_word(i) as u64) {
                    Ok(v) => format!("{v:#x}"),
                    Err(_) => "?".into(),
                },
            )
            .collect();
        format!(
            "list {running} ({n} entries{}) on tile ({}, {}): [{}]; credit words {credits:?}",
            if n > shown { ", the first 6 shown" } else { "" },
            self.tile.x(),
            self.tile.y(),
            entries.join("; ")
        )
    }

    /// The last list number queued and the last the mover finished: two reads, for a failure's
    /// report ([`crate::mesh::Mesh::diagnose`]), never on the normal path.
    pub fn queue_state<T: Transport>(&self, d: &mut Device<T>, w: &Window) -> Result<(u32, u32)> {
        let done = d.read32(w, self.tile, self.mover.at(dm::QUEUE_DONE))?;
        Ok((self.head, done))
    }

    /// A stalled tile's state, on stderr (`TT_STALL_DUMP=1`, a development switch read when a
    /// list times out): both movers' descriptor, queue and trace-progress words, the pair counters
    /// and NC's wait reasons (`tt_isa::dataflow`), the
    /// three roles' generation, acknowledgement, status and panic words, and the barrier words.
    /// What it shows: whether the tile waits in a pair, for its roles or at a barrier.
    fn dump_stall<T: Transport>(&self, d: &mut Device<T>, w: &Window) {
        let nc = dm::Mover::NC;
        let words = |d: &mut Device<T>, at: &[u64]| -> Vec<String> {
            at.iter()
                .map(|&a| match d.read32(w, self.tile, a) {
                    Ok(v) => format!("{v:#x}"),
                    Err(_) => "?".into(),
                })
                .collect()
        };
        let b = words(
            d,
            &[
                dm::SEQ,
                dm::DONE,
                dm::ERROR,
                dm::OP,
                dm::QUEUE_HEAD,
                dm::QUEUE_DONE,
                dm::TRACE_PROGRESS,
            ]
            .map(|o| self.mover.at(o)),
        );
        let n = words(
            d,
            &[
                dm::SEQ,
                dm::DONE,
                dm::ERROR,
                dm::OP,
                dm::L1_ADDR,
                dm::LEN,
                dm::TRACE_PROGRESS,
            ]
            .map(|o| nc.at(o)),
        );
        let flow = words(
            d,
            &(0..15)
                .map(|i| tt_isa::dataflow::INPUT + 4 * i)
                .collect::<Vec<_>>(),
        );
        use tt_isa::mailbox::role::Mailbox;
        let roles = words(
            d,
            &(0..3u32)
                .flat_map(|t| {
                    let m = Mailbox::of(t);
                    [m.generation(), m.ack(), m.status(), m.panic_code()]
                })
                .collect::<Vec<_>>(),
        );
        let barrier = words(
            d,
            &[
                dm::BARRIER_COUNTER,
                dm::BARRIER_POLL,
                dm::BARRIER_RET,
                dm::BARRIER_RELEASE,
            ],
        );
        eprintln!(
                "STALL tile {:?}: B [seq done error op qhead qdone progress] {b:?}; NC [seq done error op l1_addr len progress] {n:?}; \
                 dataflow [input2 output2 abort role_progress3 wait_reason5 transfer2] {flow:?}; \
                 roles [gen ack status panic]x3 {roles:?}; barrier [counter poll ret release] {barrier:?}",
                self.tile
            );
    }

    /// Where the queue stands: `None` once every list enqueued has finished, else the lists
    /// finished and the replay's chunks (`tt_isa::dm::TRACE_PROGRESS`), which move while it does;
    /// [`DmError::Queued`] if it stopped on a refusal. No wait.
    pub fn progress<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
    ) -> Result<Option<(u32, u32)>> {
        let done = self.refresh(d, w)?;
        if (done.wrapping_sub(self.head) as i32) >= 0 {
            return Ok(None);
        }
        let chunks = d.read32(w, self.tile, self.mover.at(dm::TRACE_PROGRESS))?;
        Ok(Some((done, chunks)))
    }

    /// Where this mover's queue error word is (`tt_isa::dm::QUEUE_ERROR`): another unit's wait
    /// reads it ([`DataMover::drain_watching`]).
    pub fn queue_error_at(&self) -> u64 {
        self.mover.at(dm::QUEUE_ERROR)
    }
}
