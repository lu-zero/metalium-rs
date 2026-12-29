//! The E1 sender list streamed through its region as a ring (`link::QueueStream`, [`Mesh::replay`])
//! on silicon, cards 0 and 1: the twin of `step291_mesh_gather`'s
//! `a_streamed_trace_replays_and_a_stalled_stream_fails_by_name` and `step290_eth_queue`'s
//! streamed lists. A traced chain of exchanges replays bit for bit when its lists are forced
//! through rings of 4 slots, refilled at once and refilled 2 ms late; a chain whose lists outgrow
//! the region streams through its own ring without a probe; and, as its own test so it runs last
//! and alone, a stream whose bound never advances fails by name (`MeshError::Stream`) with both
//! cards' exchange waits cancelled by their abort words, not hung.
//!
//! First run isolated on both cards (both reset first, the ARC watchdog armed, nothing else on
//! the host's cards):
//! `cargo xtask silicon --release --device all --filter silicon_mesh_stream`

#![cfg(feature = "silicon")]

use tt_device::tlb::WindowKind;
use tt_kernels::link::StreamFault;
use tt_kernels::mesh::{probe_stream, Mesh, MeshError};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::DramTensor;
use tt_ttsim::fork_scope;

fn with_mesh(f: impl FnOnce(&mut Mesh<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let mut sessions = Vec::new();
        for card in [0u16, 1] {
            let mut s = Session::open_card(card, tt_firmware_images::ROLES, TileChoice::All)
                .unwrap_or_else(|e| panic!("card {card}: {e}"));
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .unwrap();
            sessions.push(s);
        }
        let links = {
            let [a, b] = &mut sessions[..] else {
                unreachable!()
            };
            let (da, db) = (a.device(), b.device());
            let wa = da.alloc_window(WindowKind::TwoMib).unwrap();
            let wb = db.alloc_window(WindowKind::TwoMib).unwrap();
            tt_tests::bench::wait_for_links(da, &wa, db, &wb, 2, std::time::Duration::from_secs(10))
        };
        let sessions: [Session<tt_kmd::Kmd>; 2] = sessions.try_into().ok().unwrap();
        let mut mesh =
            Mesh::new(sessions, [links[0], links[1]], tt_firmware_images::ETH_E1).unwrap();
        f(&mut mesh);
    }) {
        panic!("{e}");
    }
}

fn fractions(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A chain of `chain` exchanges of `[1, cols]` captured as one mesh trace, replayed `replays`
/// times: an even chain gives each card its own start back. Returns each card's stream stats.
fn chain_replays(
    mesh: &mut Mesh<tt_kmd::Kmd>,
    chain: usize,
    cols: usize,
    replays: usize,
    seed: u64,
) -> Vec<Option<tt_kernels::link::StreamStats>> {
    assert!(chain % 2 == 0);
    let x = [fractions(seed, cols), fractions(seed + 1, cols)];
    let start: Vec<DramTensor> = (0..2)
        .map(|c| mesh.card(c).upload(&x[c], 1, cols).unwrap())
        .collect();
    mesh.sync().unwrap();
    mesh.begin_trace().unwrap();
    let mut cur = [start[0].clone(), start[1].clone()];
    for _ in 0..chain {
        cur = mesh.exchange([&cur[0], &cur[1]]).unwrap();
    }
    let trace = mesh.end_trace().unwrap();
    for _ in 0..replays {
        mesh.replay(&trace).unwrap();
        mesh.sync().unwrap();
    }
    for c in 0..2 {
        let got = mesh.card(c).download(&cur[c]).unwrap();
        assert_eq!(bits(&got), bits(&x[c]), "card {c}");
    }
    mesh.stream_stats()
}

/// Lists forced through rings of 4 slots replay bit for bit, refilled at once and refilled
/// 2 ms after each poll (E1 then waits at its bound); then a chain whose lists outgrow the
/// region (64 KiB) streams through its own ring, no probe.
#[test]
fn streamed_sender_lists_replay_bit_for_bit() {
    with_mesh(|mesh| {
        for delay in [0, 2_000] {
            probe_stream(Some(4), None, delay);
            let stats = chain_replays(mesh, 16, 2048, 3, 60);
            eprintln!("4 slots, delay {delay} us: {stats:?}");
            for (c, s) in stats.iter().enumerate() {
                let s = s.unwrap_or_else(|| panic!("card {c}: not streamed"));
                assert!(s.entries > 4, "card {c}: {s:?}: more entries than slots");
            }
        }
        probe_stream(None, None, 0);
        let stats = chain_replays(mesh, 2_000, 256, 2, 70);
        eprintln!("2,000 exchanges, the list's own ring: {stats:?}");
        for (c, s) in stats.iter().enumerate() {
            let s = s.unwrap_or_else(|| panic!("card {c}: a list past the region not streamed"));
            assert!(s.entries >= 2_000, "card {c}: {s:?}");
        }
    });
}

/// Negative control: a stream whose bound never advances past its first window fails the
/// replay by name, and both cards' cancelled exchange waits report it rather than hang.
#[test]
fn a_stalled_stream_fails_by_name() {
    with_mesh(|mesh| {
        let cols = 2048;
        let x = [fractions(80, cols), fractions(81, cols)];
        let start: Vec<DramTensor> = (0..2)
            .map(|c| mesh.card(c).upload(&x[c], 1, cols).unwrap())
            .collect();
        mesh.sync().unwrap();
        mesh.begin_trace().unwrap();
        let mut cur = [start[0].clone(), start[1].clone()];
        for _ in 0..16 {
            cur = mesh.exchange([&cur[0], &cur[1]]).unwrap();
        }
        let trace = mesh.end_trace().unwrap();
        probe_stream(Some(4), Some(StreamFault::NoAdvance), 0);
        let got = mesh.replay(&trace);
        probe_stream(None, None, 0);
        match got {
            Err(MeshError::Stream { card, why }) => {
                eprintln!("stalled: card {card}: {why}");
                assert!(why.contains("sent nothing"), "{why}");
            }
            other => panic!("a stream that never advanced: {other:?}"),
        }
        for c in 0..2 {
            assert!(
                mesh.card(c).sync().is_err(),
                "card {c}'s cancelled exchange said nothing"
            );
        }
        // The senders stopped: a later replay is refused by name at once, not waited out.
        match mesh.replay(&trace) {
            Err(MeshError::Stopped { why }) => assert!(why.contains("sent nothing"), "{why}"),
            other => panic!("a replay after a failed stream: {other:?}"),
        }
    });
}
