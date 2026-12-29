//! F2's third bench (`docs/guide/multi-card.md`): the gather a
//! split decode step pays, as the step will pay it -- a session on every tile
//! of each card ([`tt_kernels::mesh::Mesh`]), one exchange op on each card
//! (`CREDIT` the sending E1, `WAIT_CREDIT` the other card's half, its barrier),
//! vectored transfers GDDR to GDDR, inside a trace.
//!
//! `cargo xtask bench --filter silicon_bench_mesh_exchange` (cards 0 and 1)
//!
//! A trace of `CHAIN` exchanges, each sending what the last one received, so
//! each waits for the one before on both cards: a replay's host time over
//! `CHAIN` is one exchange on the critical path, `g` in the plan's prediction
//! (kill criterion 1: above 15 us). Sizes are a decode row's halves in bytes
//! (F32 `[1, 512]` and `[1, 2048]`: whole 32-row tiles, the bytes of BF16
//! `[1, 1024]` and `[1, 4096]`). Checked bit for bit after the replays (an
//! even number of swaps leaves each card its own row). The eager exchange
//! (enqueue, then sync both cards) is reported beside it: what the
//! data-parallel lane's host-driven use pays.

#![cfg(feature = "silicon")]
// `c` names a card: it indexes the mesh and each card's rows alike.
#![allow(clippy::needless_range_loop)]

use std::time::Instant;

use tt_device::tlb::WindowKind;
use tt_kernels::mesh::Mesh;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem};
use tt_tests::bench::{pattern, report, Stats};
use tt_ttsim::fork_scope;

/// Exchanges a trace holds: a 1.7B step's 96 gathers.
const CHAIN: usize = 96;
const WARMUPS: usize = 3;
const RUNS: usize = 9;
const EAGER: usize = 20;
const KILL_US: f64 = 15.0;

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

fn row(cols: usize, seed: u32) -> Vec<f32> {
    pattern(cols * 4, seed)
        .chunks_exact(4)
        .map(|b| (f32::from(b[0]) - 128.0) / 64.0)
        .collect()
}

#[test]
#[ignore = "benchmark"]
fn traced_exchange_chain() {
    with_mesh(|mesh| {
        let mut verdict = Vec::new();
        for cols in [512usize, 2048] {
            let x: [Vec<f32>; 2] = [row(cols, 1), row(cols, 2)];
            let mut start = Vec::new();
            for c in 0..2 {
                start.push(mesh.card(c).upload(&x[c], 1, cols).unwrap());
            }
            mesh.sync().unwrap();
            mesh.begin_trace().unwrap();
            let mut cur: [DramTensor; 2] = [start[0].clone(), start[1].clone()];
            let mut held = Vec::new();
            for _ in 0..CHAIN {
                let next = mesh.exchange([&cur[0], &cur[1]]).unwrap();
                held.push(cur);
                cur = next;
            }
            let trace = mesh.end_trace().unwrap();
            mesh.sync().unwrap();
            for _ in 0..WARMUPS {
                mesh.replay(&trace).unwrap();
                mesh.sync().unwrap();
            }
            let mut us = Vec::new();
            for _ in 0..RUNS {
                let t0 = Instant::now();
                mesh.replay(&trace).unwrap();
                mesh.sync().unwrap();
                us.push(t0.elapsed().as_secs_f64() * 1e6 / CHAIN as f64);
            }
            for c in 0..2 {
                let got = mesh.card(c).download(&cur[c]).unwrap();
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    x[c].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "card {c}: {CHAIN} swaps did not return its own row"
                );
            }
            let s = Stats::of(us);
            verdict.push((cols, s.median));
            report(
                &format!(
                    "F2 mesh exchange, traced, F32 [1, {cols}] a card ({} KiB of tiles), one exchange",
                    cols * 128 / 1024
                ),
                "us",
                "host",
                s,
            );
            mesh.release(trace).unwrap();
            drop(held);
        }
        for (cols, us) in verdict {
            println!(
                "MEASURE F2 mesh verdict [1, {cols}]: {us:.2} us an exchange, kill line {KILL_US} us: {}",
                if us > KILL_US { "KILLED" } else { "under" }
            );
        }
    });
}

#[test]
#[ignore = "benchmark"]
fn eager_exchange() {
    with_mesh(|mesh| {
        for cols in [512usize, 2048] {
            let x: [Vec<f32>; 2] = [row(cols, 3), row(cols, 4)];
            let t: Vec<DramTensor> = (0..2)
                .map(|c| mesh.card(c).upload(&x[c], 1, cols).unwrap())
                .collect();
            mesh.sync().unwrap();
            let mut us = Vec::new();
            for i in 0..=EAGER {
                let t0 = Instant::now();
                let got = mesh.exchange([&t[0], &t[1]]).unwrap();
                mesh.sync().unwrap();
                if i > 0 {
                    us.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                for c in 0..2 {
                    let v = mesh.card(c).download(&got[c]).unwrap();
                    assert!(
                        v.iter()
                            .zip(&x[1 - c])
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "card {c} received the other's row"
                    );
                }
                let [g0, g1] = got;
                mesh.card(0).free(g0).unwrap();
                mesh.card(1).free(g1).unwrap();
            }
            report(
                &format!("F2 mesh exchange, eager (enqueue and sync), F32 [1, {cols}] a card"),
                "us",
                "host",
                Stats::of(us),
            );
        }
    });
}

/// `traced_exchange_chain`'s exchange taken apart (run `1795962825`: 38.72 us
/// an exchange at `[1, 512]` against a 5.2-us exchange on the E1s):
/// * the exchange's op alone, its entries met at once with no transfer
///   (`Mesh::null_exchange`; `Session::empty`, the new tensor's allocation, is
///   host-only and runs no op, so nothing else of an exchange is in a trace);
/// * `into`: the chain with each exchange into preallocated buffers
///   (`Mesh::exchange_into`, two a card, alternating): the exchange op and the
///   transfer, no allocation;
/// * at one tile (`[1, 32]`, 4 KiB) and sixteen (`[1, 512]`, 64 KiB), the
///   payload's share.
///
/// `into` at one tile is the closest this stack comes today to a split decode
/// step's gather (whose halves are a row's face rows, ~2 KiB, in a tensor
/// allocated once).
#[test]
#[ignore = "benchmark"]
fn traced_exchange_decomposed() {
    with_mesh(|mesh| {
        for cols in [32usize, 128, 256, 512, 1024, 2048] {
            // The exchange's op alone: its three entries met at once, no
            // transfer, no E1 (`Mesh::null_exchange`), a chain in a trace.
            mesh.sync().unwrap();
            mesh.begin_trace().unwrap();
            for _ in 0..CHAIN {
                mesh.null_exchange().unwrap();
            }
            let ops = mesh.end_trace().unwrap();
            mesh.sync().unwrap();
            for _ in 0..WARMUPS {
                mesh.replay(&ops).unwrap();
                mesh.sync().unwrap();
            }
            let mut us = Vec::new();
            for _ in 0..RUNS {
                let t0 = Instant::now();
                mesh.replay(&ops).unwrap();
                mesh.sync().unwrap();
                us.push(t0.elapsed().as_secs_f64() * 1e6 / CHAIN as f64);
            }
            report(
                "F2 mesh decomposed: the exchange op alone (no transfer), traced, both cards",
                "us",
                "host",
                Stats::of(us),
            );
            mesh.release(ops).unwrap();
            // The exchange into preallocated buffers.
            let x: [Vec<f32>; 2] = [row(cols, 5), row(cols, 6)];
            let mut bufs = Vec::new();
            for c in 0..2 {
                let s = mesh.card(c);
                let p = s.upload(&x[c], 1, cols).unwrap();
                let q = s.empty(1, cols, Elem::F32).unwrap();
                bufs.push([p, q]);
            }
            mesh.sync().unwrap();
            mesh.begin_trace().unwrap();
            for i in 0..CHAIN {
                let (from, to) = (i % 2, 1 - i % 2);
                mesh.exchange_into(
                    [&bufs[0][from], &bufs[1][from]],
                    [&bufs[0][to], &bufs[1][to]],
                )
                .unwrap();
            }
            let trace = mesh.end_trace().unwrap();
            mesh.sync().unwrap();
            let profiling = std::env::var_os("TT_PROFILE");
            if profiling.is_some() {
                for c in 0..2 {
                    mesh.card(c)
                        .profile_mode(Some(tt_kernels::profile_mode::ProfileOptions::default()))
                        .unwrap();
                }
            }
            for _ in 0..WARMUPS {
                mesh.replay(&trace).unwrap();
                mesh.sync().unwrap();
            }
            let mut us = Vec::new();
            // The host's issue (each sender's list, loaded once a trace since
            // run 1795968174, then both cards' replays started) apart from the
            // wait for both cards and both senders, each a whole replay.
            let (mut issue, mut wait) = (Vec::new(), Vec::new());
            for _ in 0..RUNS {
                let t0 = Instant::now();
                mesh.replay(&trace).unwrap();
                let t1 = Instant::now();
                mesh.sync().unwrap();
                us.push(t0.elapsed().as_secs_f64() * 1e6 / CHAIN as f64);
                issue.push((t1 - t0).as_secs_f64() * 1e6);
                wait.push(t1.elapsed().as_secs_f64() * 1e6);
            }
            for (what, v) in [("issue", issue), ("wait", wait)] {
                report(
                    &format!(
                        "F2 mesh decomposed: a replay of {CHAIN} exchanges into preallocated tensors, F32 [1, {cols}], the host's {what}"
                    ),
                    "us",
                    "host",
                    Stats::of(v),
                );
            }
            // One more replay with every E1's trace ring on: each exchange's
            // stages on the E1s' own counters, in the profile's replays.
            mesh.settle().unwrap();
            mesh.set_e1_trace(true).unwrap();
            mesh.replay(&trace).unwrap();
            mesh.sync().unwrap();
            // A long chain's events outgrow a ring; the prefix it holds has every stage.
            let (rings, _) = mesh.take_e1_trace_prefixes().unwrap();
            mesh.set_e1_trace(false).unwrap();
            e1_stages(&rings, cols);
            if let Some(dir) = &profiling {
                for c in 0..2 {
                    let report = mesh.card(c).profile_mode(None).unwrap().unwrap();
                    let name = |id: u64| format!("exchange chain, trace {id}");
                    let base = std::path::Path::new(dir).join(format!("mesh-card{c}-cols{cols}"));
                    std::fs::create_dir_all(dir).unwrap();
                    std::fs::write(base.with_extension("summary.txt"), report.summary(&name))
                        .unwrap();
                    std::fs::write(base.with_extension("ops.tsv"), report.tsv(&name)).unwrap();
                    println!(
                        "MEASURE profile card {c}, [1, {cols}]:\n{}",
                        report.summary(&name)
                    );
                }
            }
            for c in 0..2 {
                let got = mesh.card(c).download(&bufs[c][0]).unwrap();
                assert!(
                    got.iter()
                        .zip(&x[c])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "card {c}: {CHAIN} swaps into preallocated buffers did not return its own row"
                );
            }
            report(
                &format!(
                    "F2 mesh decomposed: an exchange into preallocated tensors, traced, F32 [1, {cols}] ({} KiB of tiles)",
                    cols * 128 / 1024
                ),
                "us",
                "host",
                Stats::of(us),
            );
            mesh.release(trace).unwrap();
            // Z0's cheap prototype: the same chain folded into one op a card
            // (`Mesh::fold_begin`): no op and no barrier an exchange.
            mesh.sync().unwrap();
            mesh.begin_trace().unwrap();
            mesh.fold_begin().unwrap();
            for i in 0..CHAIN {
                let (from, to) = (i % 2, 1 - i % 2);
                mesh.exchange_into(
                    [&bufs[0][from], &bufs[1][from]],
                    [&bufs[0][to], &bufs[1][to]],
                )
                .unwrap();
            }
            mesh.fold_end().unwrap();
            let folded = mesh.end_trace().unwrap();
            mesh.sync().unwrap();
            for _ in 0..WARMUPS {
                mesh.replay(&folded).unwrap();
                mesh.sync().unwrap();
            }
            let mut us = Vec::new();
            for _ in 0..RUNS {
                let t0 = Instant::now();
                mesh.replay(&folded).unwrap();
                mesh.sync().unwrap();
                us.push(t0.elapsed().as_secs_f64() * 1e6 / CHAIN as f64);
            }
            for c in 0..2 {
                let got = mesh.card(c).download(&bufs[c][0]).unwrap();
                assert!(
                    got.iter()
                        .zip(&x[c])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "card {c}: the folded chain did not return its own row"
                );
            }
            report(
                &format!(
                    "F2 mesh decomposed: an exchange folded into one op a card (Z0 b), traced, F32 [1, {cols}] ({} KiB of tiles)",
                    cols * 128 / 1024
                ),
                "us",
                "host",
                Stats::of(us),
            );
            mesh.release(folded).unwrap();
        }
    });
}

/// A prompt chunk's exchange: whole tensors, not one row. Each size's host time an exchange, its
/// rate each way, and the stages of every transfer on the E1s' own counters (the first ones,
/// as many as the trace ring holds). Both cards send at once, as a model's do.
#[test]
#[ignore = "benchmark"]
fn large_exchange() {
    with_mesh(|mesh| {
        // F32 tiles of 4 KiB: 1.6, 6.4 and 12.8 MB (the bytes of BF16 `[960, 6656]`).
        for (rows, cols) in [(128usize, 3328usize), (480, 3328), (960, 3328)] {
            let bytes = rows * cols * 4;
            let x: [Vec<f32>; 2] = [row(rows * cols, 7), row(rows * cols, 8)];
            let mut bufs = Vec::new();
            for c in 0..2 {
                let s = mesh.card(c);
                let p = s.upload(&x[c], rows, cols).unwrap();
                let q = s.empty(rows, cols, Elem::F32).unwrap();
                bufs.push([p, q]);
            }
            mesh.sync().unwrap();
            // Two swaps, so each card ends with its own tensor.
            mesh.begin_trace().unwrap();
            for i in 0..2 {
                let (from, to) = (i % 2, 1 - i % 2);
                mesh.exchange_into(
                    [&bufs[0][from], &bufs[1][from]],
                    [&bufs[0][to], &bufs[1][to]],
                )
                .unwrap();
            }
            let trace = mesh.end_trace().unwrap();
            mesh.sync().unwrap();
            for _ in 0..WARMUPS {
                mesh.replay(&trace).unwrap();
                mesh.sync().unwrap();
            }
            let mut us = Vec::new();
            for _ in 0..RUNS {
                let t0 = Instant::now();
                mesh.replay(&trace).unwrap();
                mesh.sync().unwrap();
                us.push(t0.elapsed().as_secs_f64() * 1e6 / 2.0);
            }
            let s = Stats::of(us);
            println!(
                "MEASURE large exchange F32 [{rows}, {cols}]: {:.2} GB/s each way",
                bytes as f64 / s.median / 1e3
            );
            report(
                &format!(
                    "large exchange, traced, F32 [{rows}, {cols}] ({} KiB)",
                    bytes / 1024
                ),
                "us",
                "host",
                s,
            );
            mesh.settle().unwrap();
            mesh.set_e1_trace(true).unwrap();
            mesh.replay(&trace).unwrap();
            mesh.sync().unwrap();
            let (rings, filled) = mesh.take_e1_trace_prefixes().unwrap();
            mesh.set_e1_trace(false).unwrap();
            println!("MEASURE large exchange [{rows}, {cols}]: rings filled {filled:?}");
            e1_stages(&rings, rows * cols);
            for c in 0..2 {
                let got = mesh.card(c).download(&bufs[c][0]).unwrap();
                assert!(
                    got.iter()
                        .zip(&x[c])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "card {c}: two swaps did not return its own tensor"
                );
            }
            mesh.release(trace).unwrap();
        }
    });
}

/// E1's counter rate on these cards (`silicon_bench_eth_hop`, runs
/// `1795960778`: 1,349.8-1,350.0 MHz).
const E1_MHZ: f64 = 1350.0;

/// Each exchange's stages on the E1s' own counters, medians over the chain:
/// the sender's pickup -> pieces read -> data on the wire -> record sent ->
/// acknowledgement seen, the receiver's record seen -> landed -> pieces written
/// -> acknowledgement sent (its signal between), and the period between one
/// exchange's pickup and the next's on each sender (the chain's critical path
/// on the E1).
fn e1_stages(rings: &[[Vec<tt_kernels::link::EthEvent>; 2]], cols: usize) {
    use tt_isa::eth::mover::event as ev;
    let at = |t: &[tt_kernels::link::EthEvent], e: u32, seq: u32| {
        t.iter()
            .find(|x| x.event == e && x.seq == seq)
            .map(|x| x.cycles)
    };
    for (s, ends) in rings.iter().enumerate() {
        let (tx, rx) = (&ends[0], &ends[1]);
        let seqs: Vec<u32> = tx
            .iter()
            .filter(|e| e.event == ev::SEND_PICKUP)
            .map(|e| e.seq)
            .collect();
        let span = |t: &[tt_kernels::link::EthEvent], a: u32, b: u32| -> Vec<f64> {
            seqs.iter()
                .filter_map(|&q| Some(f64::from(at(t, b, q)?.wrapping_sub(at(t, a, q)?)) / E1_MHZ))
                .collect()
        };
        let picks: Vec<u32> = tx
            .iter()
            .filter(|e| e.event == ev::SEND_PICKUP)
            .map(|e| e.cycles)
            .collect();
        let period: Vec<f64> = picks
            .windows(2)
            .map(|w| f64::from(w[1].wrapping_sub(w[0])) / E1_MHZ)
            .collect();
        for (what, st) in [
            (
                "sender: pickup -> pieces read",
                span(tx, ev::SEND_PICKUP, ev::NOC_IN_DONE),
            ),
            (
                "sender: pieces read -> data sent",
                span(tx, ev::NOC_IN_DONE, ev::DATA_SENT),
            ),
            (
                "sender: data sent -> record sent",
                span(tx, ev::DATA_SENT, ev::RECORD_SENT),
            ),
            (
                "sender: record sent -> ack seen",
                span(tx, ev::RECORD_SENT, ev::ACK_SEEN),
            ),
            (
                "receiver: record seen -> landed",
                span(rx, ev::RECORD_SEEN, ev::LANDED),
            ),
            (
                "receiver: landed -> pieces written",
                span(rx, ev::LANDED, ev::NOC_OUT_DONE),
            ),
            (
                "receiver: pieces written -> ack sent (signal)",
                span(rx, ev::NOC_OUT_DONE, ev::ACK_SENT),
            ),
            (
                "sender: pickup to the next pickup (the chain's period)",
                period,
            ),
        ] {
            let key =
                format!("F2 mesh decomposed, E1 counter, card {s} sends, F32 [1, {cols}]: {what}");
            if st.is_empty() {
                println!("MEASURE {key}: not recorded");
            } else {
                report(&key, "us", "E1 counter", Stats::of(st));
            }
        }
    }
}
