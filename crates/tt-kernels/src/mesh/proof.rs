//! The bring-up proof: a fresh payload and its acknowledgement each way over every link.

use tt_device::Transport;

use super::error::{MeshError, Result};
use super::Mesh;
use crate::link::{Dest, LinkError, Mover, Source};

/// How long [`Mesh::new`] waits for every link's round trip on silicon: a
/// healthy one takes microseconds; TT-link resends a lost packet after its
/// own time-out, well within this.
pub const LINK_PROOF_BOUND: std::time::Duration = std::time::Duration::from_millis(250);
/// The same bound on the simulator, in cycles ticked.
const LINK_PROOF_TICKS: u64 = 4_000_000;
/// The bytes each direction's proof carries.
pub const LINK_PROOF_BYTES: usize = 32;

/// What [`Mesh::new`]'s bring-up proof carried on one link
/// ([`Mesh::link_proofs`]): a lane's payload to its receiving card, and that
/// card's acknowledgement back.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LinkProof {
    /// The payload sent, fresh for every mesh: what landed in the
    /// receiving E1's landing buffer (`mover::RX_LAND`).
    pub nonce: [u8; LINK_PROOF_BYTES],
}

/// A forged failure of the bring-up proof, for the simulator's negative
/// controls ([`probe_link_proof`]): ttsim models neither link resets nor
/// TT-link sequence numbers (divergence rows 56, 62), so a lost direction is
/// forged on the E1s instead. Never for real work.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ProofFault {
    /// Link `n`'s receiving E1 parked before the proof is rung: what its lane
    /// sends never reaches the other card's mover.
    LoseData(usize),
    /// Link `n`'s acknowledgement lost: once the receiver has the proof, the
    /// sending E1 is parked and its `ACKED` cleared, as if the
    /// acknowledgement had been dropped on the way back.
    LoseAck(usize),
    /// Link `n`'s landing buffer checked against a payload other than the one
    /// sent: a stale payload accepted in place of the proof's.
    Stale(usize),
    /// Before link `n`'s proof is posted, a whole record out of sequence
    /// (one number ahead of the next) TT-link-written from its sending tile
    /// into the receiver's inbox, as an earlier session's would land: the
    /// receiving E1 stops (`mover::error::RECORD_SEQ`), and the proof names it.
    Anomaly(usize),
}

static PROBE_PROOF_FAULT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Forge `fault` in every later [`Mesh::new`] of this process (`None`: none).
#[doc(hidden)]
pub fn probe_link_proof(fault: Option<ProofFault>) {
    let v = match fault {
        None => 0,
        Some(ProofFault::LoseData(n)) => 0x100 | n as u32,
        Some(ProofFault::LoseAck(n)) => 0x200 | n as u32,
        Some(ProofFault::Stale(n)) => 0x300 | n as u32,
        Some(ProofFault::Anomaly(n)) => 0x400 | n as u32,
    };
    PROBE_PROOF_FAULT.store(v, std::sync::atomic::Ordering::Relaxed);
}

fn proof_fault() -> Option<ProofFault> {
    let v = PROBE_PROOF_FAULT.load(std::sync::atomic::Ordering::Relaxed);
    let n = (v & 0xFF) as usize;
    match v >> 8 {
        1 => Some(ProofFault::LoseData(n)),
        2 => Some(ProofFault::LoseAck(n)),
        3 => Some(ProofFault::Stale(n)),
        4 => Some(ProofFault::Anomaly(n)),
        _ => None,
    }
}

/// A payload no earlier proof carried, on any card, in any process: the
/// host's clock, the process, a count of this process's proofs and the link,
/// spread over [`LINK_PROOF_BYTES`] (SplitMix64). What a stale packet an old
/// partner resends cannot hold.
fn fresh_nonce(link: usize) -> [u8; LINK_PROOF_BYTES] {
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let clock = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut x = clock
        ^ (u64::from(std::process::id()) << 40)
        ^ count.wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ (link as u64) << 32;
    let mut out = [0u8; LINK_PROOF_BYTES];
    for chunk in out.chunks_exact_mut(8) {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        chunk.copy_from_slice(&(z ^ (z >> 31)).to_le_bytes());
    }
    out
}

/// One link's proof as the host reads it: its sender and its
/// receiver (`mover` mailbox words).
#[derive(Copy, Clone, Debug, Default)]
struct ProofRead {
    /// The proof's sequence number (what its post returned).
    want: u32,
    sent: u32,
    acked: u32,
    sender_error: u32,
    received: u32,
    receiver_error: u32,
}

impl ProofRead {
    /// The proof's record went, arrived and was acknowledged.
    fn done(&self) -> bool {
        self.sent == self.want && self.acked == self.want && self.received == self.want
    }
}

impl<T: Transport> Mesh<T> {
    /// What the bring-up proof carried on each link, a lane each: on a pair,
    /// `[s]` is card `s`'s payload to the other card.
    pub fn link_proofs(&self) -> Vec<LinkProof> {
        self.proofs.clone()
    }

    /// The bring-up proof, before the first exchange can be issued: both
    /// directions of every link carry a checked round trip. Each sender sends
    /// one transfer of a payload no earlier proof carried ([`fresh_nonce`])
    /// from its staging buffer to the receiver's landing buffer through
    /// today's E1 protocol (a host-posted send, [`Mover::post`]: no firmware
    /// change), and the receiver acknowledges it over the same link the other
    /// way. Passed when, for every link within [`LINK_PROOF_BOUND`], the
    /// sender's record arrived, its acknowledgement came back and the landing
    /// buffer holds the payload; refused otherwise, naming each direction that
    /// failed and every end's TT-link receive state
    /// ([`MeshError::LinkProof`]). The exchanges' queues number their sends on
    /// from the proof's (`Mover::load_entries`); their doorbell counts
    /// (`queue::ISSUED`, [`Card::rung`]) are untouched.
    ///
    /// What it catches (silicon, 2026-12-20): after one card's reset apart
    /// from the other, a link's two ends disagree on TT-link sequence numbers;
    /// one drops everything the other sends as a duplicate yet acknowledges
    /// it, so nothing is resent and the first exchange would wait forever.
    pub(super) fn prove_links(&mut self) -> Result<()> {
        let fault = proof_fault();
        let begun = std::time::Instant::now();
        let n = self.lanes.len();
        let nonces: Vec<_> = (0..n).map(fresh_nonce).collect();
        if let Some(ProofFault::Anomaly(l)) = fault {
            self.forge_record(l)?;
        }
        let mut want = Vec::with_capacity(n);
        if let Some(ProofFault::LoseData(n)) = fault {
            let r = self.lanes[n].to;
            let end = self.lanes[n].end_on(r);
            let c = &mut self.cards[r];
            c.session
                .device()
                .park_e1(&c.window, end)
                .map_err(LinkError::from)?;
        }
        for (lane, nonce) in self.lanes.iter_mut().zip(&nonces) {
            let dir = lane.dir();
            let (c, m) = (&mut self.cards[lane.from], &mut lane.mover);
            let d = c.session.device();
            m.stage(d, &c.window, dir, nonce)?;
            want.push(m.post(
                d,
                &c.window,
                dir,
                Source::Staged,
                Dest::Landed,
                LINK_PROOF_BYTES as u32,
            )?);
        }
        let simulated = self.cards[0].session.device().transport().is_simulated();
        let started = std::time::Instant::now();
        let mut ticks = 0u64;
        let mut ack_lost = false;
        // When the host first saw each link's round trip done.
        let mut passed: Vec<Option<std::time::Duration>> = vec![None; n];
        let reads = loop {
            let reads = want.iter().enumerate();
            let reads = reads.map(|(l, &want)| self.proof_read(l, want));
            let reads: Vec<_> = reads.collect::<Result<_>>()?;
            for (p, r) in passed.iter_mut().zip(&reads) {
                if p.is_none() && r.done() {
                    *p = Some(begun.elapsed());
                }
            }
            if let Some(ProofFault::LoseAck(n)) = fault {
                if !ack_lost && reads[n].received == want[n] {
                    ack_lost = true;
                    let from = self.lanes[n].from;
                    let end = self.lanes[n].end_on(from);
                    let before = self.lanes[n].start_seq();
                    let c = &mut self.cards[from];
                    let d = c.session.device();
                    d.park_e1(&c.window, end).map_err(LinkError::from)?;
                    d.write32(&c.window, end.coord(), tt_isa::eth::mover::ACKED, before)
                        .map_err(LinkError::from)?;
                    let _ = d
                        .read32(&c.window, end.coord(), tt_isa::eth::mover::ACKED)
                        .map_err(LinkError::from)?;
                    continue;
                }
            }
            let failed = reads
                .iter()
                .any(|r| r.sender_error != 0 || r.receiver_error != 0);
            if reads.iter().all(ProofRead::done) || failed {
                break reads;
            }
            let expired = if simulated {
                ticks > LINK_PROOF_TICKS
            } else {
                started.elapsed() > LINK_PROOF_BOUND
            };
            if expired {
                break reads;
            }
            let d = self.cards[0].session.device();
            d.tick(tt_device::core_control::CYCLES_PER_POLL);
            ticks += u64::from(tt_device::core_control::CYCLES_PER_POLL);
        };
        let bound = if simulated {
            format!("{LINK_PROOF_TICKS} simulated cycles")
        } else {
            format!("{} ms", LINK_PROOF_BOUND.as_millis())
        };
        let mut failed = Vec::new();
        for (s, r) in reads.iter().enumerate() {
            let (x, y) = (self.lanes[s].from, self.lanes[s].to);
            if r.sender_error != 0 || r.receiver_error != 0 {
                let (card, code) = if r.sender_error != 0 {
                    (x, r.sender_error)
                } else {
                    (y, r.receiver_error)
                };
                let numbers = self.anomaly_numbers(s, card, code);
                failed.push(format!(
                    "link {s}, card {x} -> card {y}: card {card}'s E1 mover gave up with code \
                     {code} ({}){numbers}",
                    tt_isa::eth::mover::error::name(code)
                ));
            } else if r.sent != r.want {
                failed.push(format!(
                    "link {s}, card {x} -> card {y}: card {x}'s E1 sent nothing within {bound}"
                ));
            } else if r.received != r.sent {
                let why = self.arrival(s, y);
                failed.push(format!(
                    "link {s}, card {x} -> card {y}: {why}; the proof did not arrive within \
                     {bound} (card {y}'s E1 received {}, card {x}'s sent {})",
                    r.received, r.sent
                ));
            } else if r.acked != r.sent {
                let why = self.arrival(s, x);
                failed.push(format!(
                    "link {s}, card {y} -> card {x}: {why}; card {y}'s acknowledgement of the \
                     proof did not arrive within {bound} (card {x}'s E1 acked {} of {})",
                    r.acked, r.sent
                ));
            } else {
                let mut landed = [0u8; LINK_PROOF_BYTES];
                let (c, lane) = (&mut self.cards[y], &self.lanes[s]);
                (lane.mover).landed(c.session.device(), &c.window, lane.dir(), &mut landed)?;
                let mut want = nonces[s];
                if fault == Some(ProofFault::Stale(s)) {
                    want[0] ^= 1;
                }
                if landed != want {
                    let why = self.arrival(s, y);
                    failed.push(format!(
                        "link {s}, card {x} -> card {y}: a stale payload landed in place of the \
                         proof's ({why})"
                    ));
                }
            }
        }
        if !failed.is_empty() {
            let ends = self.ends_seq();
            let e = MeshError::LinkProof { failed, ends };
            eprintln!("mesh bring-up: {e}");
            return Err(e);
        }
        let proofs = nonces.into_iter().map(|nonce| LinkProof { nonce });
        self.proofs = proofs.collect();
        // From here an E1 that takes a record or acknowledgement out of sequence cancels its
        // card's exchange waits, at the unit that faces its neighbour (`mover::ABORT_TILE`),
        // rather than stop unseen.
        for lane in &self.lanes {
            for (card, unit) in [(lane.from, lane.bell), (lane.to, lane.arrived)] {
                let (c, end) = (&mut self.cards[card], lane.end_on(card));
                Mover::set_abort_tile(c.session.device(), &c.window, end, Some(unit))?;
            }
        }
        // The proof's cost, one line a mesh (host clock: staging and posting every send, then
        // polling until every round trip is seen done).
        let ms = |d: &Option<std::time::Duration>| d.unwrap_or_default().as_secs_f64() * 1e3;
        let each = passed.iter().enumerate();
        let each: Vec<_> = each
            .map(|(l, d)| format!("link {l} {:.2} ms", ms(d)))
            .collect();
        eprintln!(
            "mesh: link proof passed in {:.2} ms ({})",
            begun.elapsed().as_secs_f64() * 1e3,
            each.join(", ")
        );
        Ok(())
    }

    /// [`ProofFault::Anomaly`]: a whole record one number past the next
    /// TT-link-written from lane `l`'s sending tile (its E1 idle, the proof not
    /// yet posted) into the receiver's inbox.
    fn forge_record(&mut self, l: usize) -> Result<()> {
        use tt_isa::eth::mover;
        let lane = &self.lanes[l];
        let bad = mover::seq_advance(lane.start_seq(), 2);
        let record = [bad, 16, mover::NO_TILE, 0, 0, 0, 0, bad];
        let bytes: Vec<u8> = record.iter().flat_map(|w| w.to_le_bytes()).collect();
        let tx = lane.end_on(lane.from);
        let c = &mut self.cards[lane.from];
        let d = c.session.device();
        let at = mover::TX_STAGE + 0x1000;
        d.eth_write_fenced(&c.window, tx, at, &bytes)
            .map_err(LinkError::from)?;
        d.eth_tt_link_write(&c.window, tx, at, mover::INBOX, bytes.len())
            .map_err(LinkError::from)?
            .map_err(|_| LinkError::Invalid("the forged record's TT-link write was not latched"))?;
        Ok(())
    }

    /// Link `s`'s proof, numbered `want`, as it stands: its sender's `SENT`, `ACKED`
    /// and error, its receiver's `RECEIVED` and error.
    fn proof_read(&mut self, s: usize, want: u32) -> Result<ProofRead> {
        use tt_isa::eth::mover;
        let lane = &self.lanes[s];
        let (from, to) = (lane.from, lane.to);
        let (tx, rx) = (lane.end_on(from), lane.end_on(to));
        let mut r = ProofRead {
            want,
            ..ProofRead::default()
        };
        {
            let c = &mut self.cards[from];
            let d = c.session.device();
            r.sent = d
                .read32(&c.window, tx.coord(), mover::SENT)
                .map_err(LinkError::from)?;
            r.acked = d
                .read32(&c.window, tx.coord(), mover::ACKED)
                .map_err(LinkError::from)?;
            r.sender_error = d
                .read32(&c.window, tx.coord(), mover::ERROR)
                .map_err(LinkError::from)?;
        }
        let c = &mut self.cards[to];
        let d = c.session.device();
        r.received = d
            .read32(&c.window, rx.coord(), mover::RECEIVED)
            .map_err(LinkError::from)?;
        r.receiver_error = d
            .read32(&c.window, rx.coord(), mover::ERROR)
            .map_err(LinkError::from)?;
        Ok(r)
    }

    /// Every Ethernet end's TT-link receive state on the data queue
    /// ([`tt_device::ethernet::TtLinkSeq`]): read on a failure's path only.
    fn ends_seq(&mut self) -> String {
        if self.cards[0].session.device().transport().is_simulated() {
            let mut names = Vec::new();
            for (l, lane) in self.lanes.iter().enumerate() {
                let ends = lane.ends();
                names.extend(ends.map(|c| format!("link {l} card {c} ({})", lane.role(c))));
            }
            return format!(
                "{} not read (ttsim does not model TT-link sequence numbers, divergence row 62)",
                names.join("; ")
            );
        }
        let mut out = Vec::new();
        for (l, lane) in self.lanes.iter().enumerate() {
            for card in lane.ends() {
                let end = lane.end_on(card);
                let role = lane.role(card);
                let c = &mut self.cards[card];
                let q = c
                    .session
                    .device()
                    .eth_data_queue_seq(&c.window, end)
                    .map_or_else(|e| format!("not read ({e})"), |q| q.to_string());
                out.push(format!("link {l} card {card} ({role}): {q}"));
            }
        }
        out.join("; ")
    }
}
