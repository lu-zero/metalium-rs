//! The mesh's bring-up proof (`Mesh::new`, `tt_kernels::mesh::LinkProof`), dual-chip simulator.
//!
//! On silicon, one card reset apart from the other leaves a link's two ends out of step on TT-link
//! sequence numbers: one end drops everything the other sends as a duplicate and acknowledges it
//! all the same, and the first exchange waits forever (silicon-operating-notes, "Reset both cards
//! in one call"). `Mesh::new` therefore proves both directions of both links, with a payload no
//! earlier proof carried, before any exchange can be issued, and refuses by name in bounded time.
//!
//! The claims:
//! * order: once `Mesh::new` returns, each link has carried its proof -- the sender sent one
//!   transfer and it was acknowledged, the receiver received it and its landing buffer holds the
//!   proof's payload (fresh: the two links' differ) -- and each card's doorbell word starts at that
//!   count; the first exchange after it is bit for bit what was sent;
//! * refusal: a direction forged lost (ttsim models neither link resets nor TT-link sequence
//!   numbers, divergence rows 56 and 62; `tt_kernels::mesh::probe_link_proof`) is refused within
//!   the bound, naming the link, the direction and why, the remedy, and the four ends:
//!   - link 1's receiver (card 0) parked: `link 1, card 1 -> card 0`, nothing arrived;
//!   - link 0's acknowledgement lost: `link 0, card 1 -> card 0`, the acknowledgement;
//!   - link 1's landing buffer not the proof's payload: a stale payload;
//!   - a record out of sequence in link 1's receiver before the proof: `RECORD_SEQ`, its numbers,
//!     no abort (none is configured before the proof passes).
//!
//! With no fault (the first claim) the same proof passes: the negative controls' control.

#![cfg(not(feature = "silicon"))]

use tt_device::tlb::WindowKind;
use tt_device::Device;
use tt_isa::eth::{mover, Ethernet};
use tt_kernels::link::{Link, Mover};
use tt_kernels::mesh::{probe_link_proof, Mesh, MeshError, ProofFault, BELL, LINK_PROOF_BYTES};
use tt_kernels::session::{Session, TileChoice};
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

/// `bh_x2`'s two links (`step13_ethernet`), card 0 at `a`.
const LINKS: [(u8, u8); 2] = [(2, 12), (15, 5)];

type S<'a> = Session<LibTtsim<'a>>;

type New<'a> = Result<Mesh<LibTtsim<'a>>, MeshError>;

/// Each direction's start when a refusal's numbers are checked (`tt_kernels::link::probe_seq_start`):
/// link 0's, then link 1's; a proof is the next.
const STARTS: [u32; 2] = [0x100, 0x200];

/// `f` with the result of `Mesh::new` on two sessions of two tiles each, `fault` forged, and how
/// long `Mesh::new` took. With a fault each link's direction starts at [`STARTS`]; with none at
/// random, as a mesh does.
fn with_new(fault: Option<ProofFault>, f: impl FnOnce(New<'_>, std::time::Duration)) {
    if let Err(e) = fork_scope(|| {
        probe_link_proof(fault);
        if fault.is_some() {
            // Every mover's `[a -> b, b -> a]`: link 0 carries card 0's sends (`a -> b`) from
            // 0x100, link 1 card 1's (`b -> a`) from 0x200.
            tt_kernels::link::probe_seq_start(Some(STARTS));
        }
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path()).unwrap();
        let sessions: Vec<S<'_>> = sim
            .transports()
            .into_iter()
            .map(|t| {
                let dev = Device::open(t).unwrap();
                let mut s = Session::open(
                    dev,
                    tt_firmware_images::ROLES,
                    TileChoice::Count(2),
                    |_, _| Ok(None),
                )
                .unwrap();
                s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                    .unwrap();
                s
            })
            .collect();
        let sessions: [S<'_>; 2] = sessions.try_into().ok().unwrap();
        let t = |x| Ethernet::FULL.tile(x).unwrap();
        let links = LINKS.map(|(a, b)| Link { a: t(a), b: t(b) });
        let started = std::time::Instant::now();
        let mesh = Mesh::new(sessions, links, tt_firmware_images::ETH_E1);
        f(mesh, started.elapsed());
    }) {
        panic!("{e}");
    }
}

fn values(seed: u32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as u32).wrapping_mul(2654435761) ^ seed) as f32 / 4096.0)
        .collect()
}

#[test]
fn the_proof_runs_before_the_first_exchange() {
    with_new(None, |mesh, took| {
        let mut mesh = mesh.unwrap();
        eprintln!("Mesh::new, the proof included: {took:?}");
        let proofs = mesh.link_proofs();
        assert_ne!(
            proofs[0].nonce, proofs[1].nonce,
            "each link's payload is its own"
        );
        assert_ne!(proofs[0].nonce, [0; LINK_PROOF_BYTES]);
        let t = |x| Ethernet::FULL.tile(x).unwrap();
        let mut proof_seq = [0u32; 2];
        for (s, &(xa, xb)) in LINKS.iter().enumerate() {
            let (tx, rx) = if s == 0 {
                (t(xa), t(xb))
            } else {
                (t(xb), t(xa))
            };
            // Card `s` sent on link `s`: one transfer, acknowledged, before any exchange.
            let session = mesh.card(s);
            let words = session.tile();
            let d = session.device();
            let w = d.alloc_window(WindowKind::TwoMib).unwrap();
            let st = Mover::state(d, &w, tx).unwrap();
            assert_eq!(
                (st.acked, st.issued, st.queue_len, st.error),
                (st.sent, 0, 0, 0),
                "link {s}'s sender after Mesh::new: one host-posted send, no queue yet: {st:?}"
            );
            assert_ne!(st.sent, 0, "link {s}: sends are never numbered 0");
            proof_seq[s] = st.sent;
            let anomaly_tile = d.read32(&w, tx.coord(), mover::ABORT_TILE).unwrap();
            assert_eq!(
                anomaly_tile,
                mover::signal_word(words.x(), words.y()),
                "link {s}'s sender aborts its own card's unit 0 on an anomaly"
            );
            let bell = d
                .read32(&w, words, u64::from(tt_isa::dm::credit_word(BELL)))
                .unwrap();
            assert_eq!(bell, 0, "card {s}'s doorbell starts at 0");
            d.free_window(w);
            // The other card received it, and its landing buffer holds the proof's payload.
            let d = mesh.card(1 - s).device();
            let w = d.alloc_window(WindowKind::TwoMib).unwrap();
            let st = Mover::state(d, &w, rx).unwrap();
            assert_eq!(
                (st.received, st.error, st.anomalies),
                (proof_seq[s], 0, 0),
                "link {s}'s receiver: {st:?}"
            );
            let mut landed = [0u8; LINK_PROOF_BYTES];
            d.eth_read(&w, rx, mover::RX_LAND, &mut landed).unwrap();
            assert_eq!(landed, proofs[s].nonce, "link {s}'s landing buffer");
            d.free_window(w);
        }
        // The first exchange after the proof: each card's tensor, whole, on the other.
        let (m, n) = (32, 64);
        let mut own = Vec::new();
        for c in 0..2 {
            let v = values(c as u32 + 1, m * n);
            let t = mesh.card(c).upload(&v, m, n).unwrap();
            own.push((v, t));
        }
        let got = mesh.exchange([&own[0].1, &own[1].1]).unwrap();
        mesh.sync().unwrap();
        for (s, &(xa, xb)) in LINKS.iter().enumerate() {
            // The exchange's window numbered its transfers from the session's start, which the
            // proof's one send followed too, and counts what the partner took in words of its own
            // (`ring::TX_ACKED`): `ACKED` stays at the proof's send.
            let tx = t(if s == 0 { xa } else { xb });
            let d = mesh.card(s).device();
            let w = d.alloc_window(WindowKind::TwoMib).unwrap();
            let st = Mover::state(d, &w, tx).unwrap();
            assert!(
                st.issued > 0
                    && st.acked == proof_seq[s]
                    && st.sent == proof_seq[s] - 1 + st.issued,
                "link {s}'s sender after the exchange: {st:?}"
            );
            d.free_window(w);
        }
        for c in 0..2 {
            let r = mesh.card(c).download(&got[c]).unwrap();
            assert!(
                r.iter()
                    .zip(&own[1 - c].0)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "card {c} received card {}'s tensor bit for bit",
                1 - c
            );
        }
    });
}

/// `Mesh::new` refused with `fault`: the error, checked for the remedy and the four ends, and how
/// long it took.
fn refused(fault: ProofFault, want: &[&str]) {
    with_new(Some(fault), |mesh, took| {
        let err = match mesh {
            Ok(_) => panic!("{fault:?}: Mesh::new passed a lost direction"),
            Err(e) => e,
        };
        let why = err.to_string();
        eprintln!("{fault:?}: refused after {took:?}: {why}");
        // The bound is in simulated cycles (`LINK_PROOF_TICKS`, named in the error); on the host's
        // clock a refusal takes seconds, a healthy `Mesh::new` under one.
        assert!(
            took < std::time::Duration::from_secs(60),
            "{fault:?}: {took:?}"
        );
        assert!(
            matches!(err, MeshError::LinkProof { .. }),
            "{fault:?}: {why}"
        );
        for w in want {
            assert!(why.contains(w), "{fault:?}: no {w:?} in {why}");
        }
        for w in [
            "reset both cards in one call (cargo xtask card-reset)",
            "the four ends: link 0 card 0 (sender)",
            "link 1 card 0 (receiver)",
        ] {
            assert!(why.contains(w), "{fault:?}: no {w:?} in {why}");
        }
    });
}

#[test]
fn a_lost_data_direction_is_refused_by_name_within_the_bound() {
    refused(
        ProofFault::LoseData(1),
        &[
            "link 1, card 1 -> card 0: nothing arrived (the simulator does not model TT-link \
             sequence numbers); ",
            "the proof did not arrive within 4000000 simulated cycles (card 0's E1 received 512, \
             card 1's sent 513)",
        ],
    );
}

#[test]
fn a_lost_acknowledgement_is_refused_by_name_within_the_bound() {
    refused(
        ProofFault::LoseAck(0),
        &[
            "link 0, card 1 -> card 0: nothing arrived",
            "card 1's acknowledgement of the proof did not arrive within 4000000 simulated \
             cycles (card 0's E1 acked 256 of 257)",
        ],
    );
}

/// A whole record out of sequence in link 1's receiver before its proof (as an earlier session's
/// would land): the receiving E1 stops rather than forward it, and before the proof completes
/// that fails the proof by name -- no card's waits are cancelled, none is configured yet.
#[test]
fn a_record_out_of_sequence_fails_the_proof_by_name() {
    refused(
        ProofFault::Anomaly(1),
        &[
            "link 1, card 1 -> card 0: card 0's E1 mover gave up with code 11 (RECORD_SEQ), \
           expected 0x201, got 0x202",
        ],
    );
}

#[test]
fn a_stale_payload_is_refused_by_name() {
    refused(
        ProofFault::Stale(1),
        &["link 1, card 1 -> card 0: a stale payload landed in place of the proof's"],
    );
}

/// The forged faults leave the other link alone: one direction lost names that direction only.
#[test]
fn only_the_lost_direction_is_named() {
    with_new(Some(ProofFault::LoseData(0)), |mesh, _| {
        let why = match mesh {
            Ok(_) => panic!("Mesh::new passed a lost direction"),
            Err(e) => e.to_string(),
        };
        assert!(why.contains("link 0, card 0 -> card 1:"), "{why}");
        assert!(!why.contains("link 1, card"), "{why}");
    });
}
