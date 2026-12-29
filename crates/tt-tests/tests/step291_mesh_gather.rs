//! A mesh (`docs/guide/multi-card.md`), dual-chip simulator: a
//! session on each card ([`tt_kernels::mesh::Mesh`]) and the exchange that
//! joins an `N`-split product, driven by the cards (a `CREDIT` rings the
//! sending E1, the receiving E1 signals a credit word a `WAIT_CREDIT` waits
//! on), eager and traced.
//!
//! The claims:
//! * a product split along `N` over the two cards, each half exchanged, is bit
//!   for bit the single card's product (fractions, `K` = 256: any change of
//!   accumulation order would show), and equals the exact product on
//!   integers (an oracle independent of the device);
//! * an op after the exchange on each card reads the received half: it is
//!   ordered after the data by the exchange's op alone (no host sync between);
//! * a trace of products, exchange and consumer replays with new inputs equal
//!   to fresh eager runs, the replay reloading each sender's list;
//! * negative control: with the receiving card's E1 parked, the waiting card's
//!   sync is reported failed, not hung, and nothing arrives.

#![cfg(not(feature = "silicon"))]
// `c` names a card: it indexes the mesh and each card's tensors alike.
#![allow(clippy::needless_range_loop)]

use tt_device::{Device, Transport};
use tt_isa::eth::Ethernet;
use tt_kernels::link::Link;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::mesh::Mesh;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::DramTensor;
use tt_tests::harness::BUDGET;
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

const ROUTE: SrcRoute = SrcRoute::Tf32FromFp32;
/// `bh_x2`'s two links (`step13_ethernet`), card 0 at `a`.
const LINKS: [(u8, u8); 2] = [(2, 12), (15, 5)];
/// Tiles a card's session computes on: enough for products to spread.
const TILES: usize = 4;

type S<'a> = Session<LibTtsim<'a>>;

fn with_mesh(f: impl FnOnce(&mut Mesh<LibTtsim<'_>>)) {
    with_mesh_on(TILES, f)
}

fn with_mesh_on(tiles: usize, f: impl FnOnce(&mut Mesh<LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path()).unwrap();
        let sessions: Vec<S<'_>> = sim
            .transports()
            .into_iter()
            .map(|t| {
                let dev = Device::open(t).unwrap();
                let mut s = Session::open(
                    dev,
                    tt_firmware_images::ROLES,
                    TileChoice::Count(tiles),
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
        let mut mesh = Mesh::new(sessions, links, tt_firmware_images::ETH_E1).unwrap();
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

/// Integers in -2..=2: every product here (`K` <= 256), and a product of a
/// product's output (`K` 64, outputs within TF32's 11 bits), is exact.
fn integers(seed: u64, n: usize) -> Vec<f32> {
    fractions(seed, n)
        .into_iter()
        .map(|v| (v * 2.0).round())
        .collect()
}

/// Columns `c0..c0 + w` of a row-major `[rows, cols]` matrix.
fn cols(v: &[f32], cols: usize, c0: usize, w: usize) -> Vec<f32> {
    v.chunks(cols)
        .flat_map(|r| r[c0..c0 + w].iter().copied())
        .collect()
}

fn host_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f64;
            for kk in 0..k {
                s += f64::from(a[i * k + kk]) * f64::from(b[kk * n + j]);
            }
            c[i * n + j] = s as f32;
        }
    }
    c
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn product(s: &mut S<'_>, a: &DramTensor, b: &DramTensor) -> DramTensor {
    s.matmul_dram(a, false, b, false, ROUTE, Fidelity::HiFi4, BUDGET * 40)
        .unwrap()
}

/// The split: card `c` holds `A` and `B`'s columns `c n / 2..`, computes its
/// half, and the exchange gives each card the other's. Returns each card's
/// `[own half, received half]`, still on the device.
fn split_and_exchange(
    mesh: &mut Mesh<LibTtsim<'_>>,
    a: &[f32],
    b: &[f32],
    [m, k, n]: [usize; 3],
) -> [[DramTensor; 2]; 2] {
    let h = n / 2;
    let mut own = Vec::new();
    for c in 0..2 {
        let s = mesh.card(c);
        let ta = s.upload(a, m, k).unwrap();
        let tb = s.upload(&cols(b, n, c * h, h), k, h).unwrap();
        own.push(product(s, &ta, &tb));
    }
    let got = mesh.exchange([&own[0], &own[1]]).unwrap();
    let [o0, o1]: [DramTensor; 2] = own.try_into().ok().unwrap();
    let [g0, g1] = got;
    [[o0, g0], [o1, g1]]
}

/// Each card's whole row-major result, `[own | received]` for card 0 and
/// `[received | own]` for card 1.
fn whole(
    mesh: &mut Mesh<LibTtsim<'_>>,
    halves: &[[DramTensor; 2]; 2],
    m: usize,
    h: usize,
) -> [Vec<f32>; 2] {
    let mut out = Vec::new();
    for c in 0..2 {
        let s = mesh.card(c);
        let own = s.download(&halves[c][0]).unwrap();
        let got = s.download(&halves[c][1]).unwrap();
        let (left, right) = if c == 0 { (own, got) } else { (got, own) };
        out.push(
            (0..m)
                .flat_map(|i| {
                    left[i * h..(i + 1) * h]
                        .iter()
                        .chain(&right[i * h..(i + 1) * h])
                        .copied()
                        .collect::<Vec<_>>()
                })
                .collect(),
        );
    }
    out.try_into().ok().unwrap()
}

#[test]
fn an_n_split_product_joined_by_an_exchange_is_the_single_card_product() {
    with_mesh(|mesh| {
        let [m, k, n] = [32, 256, 128];
        // Fractions: bit for bit against card 0 computing the whole product.
        let (a, b) = (fractions(1, m * k), fractions(2, k * n));
        let one = {
            let s = mesh.card(0);
            let (ta, tb) = (s.upload(&a, m, k).unwrap(), s.upload(&b, k, n).unwrap());
            let c = product(s, &ta, &tb);
            s.download(&c).unwrap()
        };
        let halves = split_and_exchange(mesh, &a, &b, [m, k, n]);
        let w = whole(mesh, &halves, m, n / 2);
        assert_eq!(bits(&w[0]), bits(&one), "card 0 against one card");
        assert_eq!(bits(&w[1]), bits(&one), "card 1 against one card");
        // Integers: exact, against the host.
        let (a, b) = (integers(3, m * k), integers(4, k * n));
        let halves = split_and_exchange(mesh, &a, &b, [m, k, n]);
        let w = whole(mesh, &halves, m, n / 2);
        let exact = host_matmul(&a, &b, m, k, n);
        assert_eq!(bits(&w[0]), bits(&exact), "card 0 against the host");
        assert_eq!(bits(&w[1]), bits(&exact), "card 1 against the host");
        mesh.sync().unwrap();
    });
}

/// The consumer: each card's received half times `C`, enqueued straight after
/// the exchange with no host wait between.
#[test]
fn an_op_after_the_exchange_reads_the_received_half() {
    with_mesh(|mesh| {
        let [m, k, n] = [32, 64, 128];
        let h = n / 2;
        let (a, b, cm) = (integers(5, m * k), integers(6, k * n), integers(7, h * 32));
        let halves = split_and_exchange(mesh, &a, &b, [m, k, n]);
        let exact = host_matmul(&a, &b, m, k, n);
        for c in 0..2 {
            let s = mesh.card(c);
            let tc = s.upload(&cm, h, 32).unwrap();
            let y = product(s, &halves[c][1], &tc);
            let got = s.download(&y).unwrap();
            let other = cols(&exact, n, (1 - c) * h, h);
            assert_eq!(
                bits(&got),
                bits(&host_matmul(&other, &cm, m, h, 32)),
                "card {c}"
            );
        }
        mesh.sync().unwrap();
    });
}

#[test]
fn a_traced_exchange_replays_with_new_inputs_as_fresh_runs() {
    with_mesh(|mesh| {
        let [m, k, n] = [32, 64, 128];
        let h = n / 2;
        let b = integers(8, k * n);
        let cm = integers(9, h * 32);
        // Inputs written between replays; weights uploaded once.
        let mut ta = Vec::new();
        let mut tb = Vec::new();
        let mut tc = Vec::new();
        for c in 0..2 {
            let s = mesh.card(c);
            ta.push(s.upload(&integers(10, m * k), m, k).unwrap());
            tb.push(s.upload(&cols(&b, n, c * h, h), k, h).unwrap());
            tc.push(s.upload(&cm, h, 32).unwrap());
        }
        mesh.sync().unwrap();
        mesh.begin_trace().unwrap();
        let own: Vec<DramTensor> = (0..2)
            .map(|c| product(mesh.card(c), &ta[c], &tb[c]))
            .collect();
        let got = mesh.exchange([&own[0], &own[1]]).unwrap();
        let ys: Vec<DramTensor> = (0..2)
            .map(|c| product(mesh.card(c), &got[c], &tc[c]))
            .collect();
        let trace = mesh.end_trace().unwrap();
        mesh.sync().unwrap();
        for round in 0..3u64 {
            let a = integers(20 + round, m * k);
            for c in 0..2 {
                mesh.card(c).write(&ta[c], &a).unwrap();
            }
            mesh.replay(&trace).unwrap();
            mesh.sync().unwrap();
            let exact = host_matmul(&a, &b, m, k, n);
            for c in 0..2 {
                let s = mesh.card(c);
                let received = s.download(&got[c]).unwrap();
                let other = cols(&exact, n, (1 - c) * h, h);
                assert_eq!(
                    bits(&received),
                    bits(&other),
                    "round {round}, card {c}: the half"
                );
                let y = s.download(&ys[c]).unwrap();
                assert_eq!(
                    bits(&y),
                    bits(&host_matmul(&other, &cm, m, h, 32)),
                    "round {round}, card {c}: the consumer"
                );
            }
        }
        mesh.release(trace).unwrap();
    });
}

/// Negative control: card 0's sends never land (card 1's end of the link
/// parked), so card 1's exchange op waits for arrivals that never come. Its
/// sync is reported failed -- the wait cancelled, not left running -- and the
/// received tensor never gets card 0's half.
#[test]
fn a_withheld_half_is_reported_not_hung() {
    with_mesh(|mesh| {
        let [m, k, n] = [32, 64, 64];
        let (a, b) = (integers(11, m * k), integers(12, k * n));
        let mut own = Vec::new();
        for c in 0..2 {
            let s = mesh.card(c);
            let ta = s.upload(&a, m, k).unwrap();
            let tb = s.upload(&cols(&b, n, 0, n / 2), k, n / 2).unwrap();
            own.push(product(s, &ta, &tb));
        }
        mesh.sync().unwrap();
        mesh.park_receiver(1).unwrap();
        let got = mesh.exchange([&own[0], &own[1]]).unwrap();
        let err = mesh
            .card(1)
            .sync()
            .expect_err("card 1 waited for nothing and said nothing");
        // The time-out names what it waited for: the exchange's credit wait on ARRIVED.
        let why = err.to_string();
        eprintln!("{why}");
        let diagnosis = mesh.diagnose();
        eprintln!("{diagnosis}");
        assert!(
            why.contains("WAIT_CREDIT")
                && why.contains(&format!("credit {}", tt_kernels::mesh::ARRIVED)),
            "the time-out names its credit wait: {why}"
        );
        assert!(
            diagnosis.contains("card 0's unit 0 BELL")
                && diagnosis.contains("card 1's unit 0 BELL")
                && diagnosis.contains("unit 0's queued lists [4 mesh exchange]")
                && diagnosis.contains("link 0's receiver on card 1 (E1 at")
                && diagnosis.contains("link 1's sender on card 1 (E1 at"),
            "both cards' exchange state: {diagnosis}"
        );
        let _ = got;
    });
}

/// `silicon_bench_mesh_exchange`'s chain, short: a trace of exchanges, each
/// sending what the last received (every one waits for the one before on
/// both cards), replayed; an even number of swaps returns each card its own
/// row. Rows of 2,048 need more than one transfer's worth each.
#[test]
fn a_trace_of_chained_exchanges_replays() {
    with_mesh(|mesh| {
        const CHAIN: usize = 6;
        for cols in [512usize, 2048] {
            let x = [fractions(40, cols), fractions(41, cols)];
            let start: Vec<DramTensor> = (0..2)
                .map(|c| mesh.card(c).upload(&x[c], 1, cols).unwrap())
                .collect();
            mesh.sync().unwrap();
            mesh.begin_trace().unwrap();
            let mut cur = [start[0].clone(), start[1].clone()];
            for _ in 0..CHAIN {
                cur = mesh.exchange([&cur[0], &cur[1]]).unwrap();
            }
            let trace = mesh.end_trace().unwrap();
            for _ in 0..3 {
                mesh.replay(&trace).unwrap();
                mesh.sync().unwrap();
            }
            for c in 0..2 {
                let got = mesh.card(c).download(&cur[c]).unwrap();
                assert_eq!(bits(&got), bits(&x[c]), "[1, {cols}], card {c}");
            }
            mesh.release(trace).unwrap();
        }
    });
}

/// `silicon_bench_mesh_exchange::traced_exchange_decomposed`'s chain, short:
/// exchanges into preallocated buffers (`Mesh::exchange_into`), two a card,
/// alternating, in a trace; an even number of swaps returns each card its own
/// row. And a destination of another shape is refused.
#[test]
fn a_traced_chain_into_preallocated_buffers_replays() {
    use tt_kernels::tensor::Elem;
    with_mesh(|mesh| {
        const CHAIN: usize = 6;
        for cols in [32usize, 512] {
            let x = [fractions(50, cols), fractions(51, cols)];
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
            for _ in 0..3 {
                mesh.replay(&trace).unwrap();
                mesh.sync().unwrap();
            }
            for c in 0..2 {
                let got = mesh.card(c).download(&bufs[c][0]).unwrap();
                assert_eq!(bits(&got), bits(&x[c]), "[1, {cols}], card {c}");
            }
            mesh.release(trace).unwrap();
        }
        let wide = mesh.card(0).empty(1, 64, Elem::F32).unwrap();
        let narrow = mesh.card(1).empty(1, 32, Elem::F32).unwrap();
        let other = mesh.card(1).empty(1, 32, Elem::F32).unwrap();
        let mine = mesh.card(0).empty(1, 32, Elem::F32).unwrap();
        assert!(mesh
            .exchange_into([&mine, &narrow], [&wide, &other])
            .is_err());
    });
}

/// Exchanges of many transfers, past every slot of the links' windows (`queue::WINDOW`) several
/// times over, one behind the other in a trace: each tensor arrives bit for bit, and the exchange
/// after it sends what arrived.
#[test]
fn exchanges_past_a_links_window_arrive_bit_for_bit() {
    use tt_kernels::tensor::Elem;
    with_mesh(|mesh| {
        // 640 KiB a card: eleven transfers of a 64-KiB slot.
        let (rows, cols) = (160usize, 1024usize);
        let x = [fractions(60, rows * cols), fractions(61, rows * cols)];
        let mut bufs = Vec::new();
        for (c, x) in x.iter().enumerate() {
            let s = mesh.card(c);
            let p = s.upload(x, rows, cols).unwrap();
            let q = s.empty(rows, cols, Elem::F32).unwrap();
            bufs.push([p, q]);
        }
        mesh.sync().unwrap();
        mesh.begin_trace().unwrap();
        for i in 0..3 {
            let (from, to) = (i % 2, 1 - i % 2);
            mesh.exchange_into(
                [&bufs[0][from], &bufs[1][from]],
                [&bufs[0][to], &bufs[1][to]],
            )
            .unwrap();
        }
        let trace = mesh.end_trace().unwrap();
        // Each run leaves buffer 0 the card's own tensor again and buffer 1 the other card's.
        mesh.replay(&trace).unwrap();
        mesh.sync().unwrap();
        for c in 0..2 {
            for (i, t) in bufs[c].iter().enumerate() {
                let got = mesh.card(c).download(t).unwrap();
                let from = if i == 0 { c } else { 1 - c };
                assert_eq!(bits(&got), bits(&x[from]), "card {c}, buffer {i}");
            }
        }
        mesh.release(trace).unwrap();
    });
}

/// The simulator's twin of `silicon_tp_gather::exchanges_are_read_as_they_land`: its NoC answers at
/// once, so it holds the order of a window's transfers but not what they wait for.
#[test]
fn exchanges_are_read_as_they_land() {
    with_mesh(|mesh| {
        tt_tests::tp::exchanges_are_read_as_they_land(mesh, &[(1, 32), (32, 256), (128, 512)], 2);
    });
}

/// `Mesh::exchange_many`: several tensors of different shapes each way in one
/// exchange (one op a card on the summed counts), eager and in a trace replayed
/// with new values; each arrives bit for bit in order. A count mismatch is
/// refused.
#[test]
fn several_tensors_go_in_one_exchange() {
    use tt_kernels::tensor::Elem;
    with_mesh(|mesh| {
        let shapes = [(32usize, 64usize), (1, 512), (64, 96)];
        let vals = |seed: u64| -> Vec<Vec<f32>> {
            shapes
                .iter()
                .enumerate()
                .map(|(i, &(r, c))| fractions(seed + i as u64, r * c))
                .collect()
        };
        let mut held: Vec<Vec<DramTensor>> = Vec::new();
        for c in 0..2 {
            let v = vals(60 + 10 * c as u64);
            held.push(
                shapes
                    .iter()
                    .zip(&v)
                    .map(|(&(r, cc), x)| mesh.card(c).upload(x, r, cc).unwrap())
                    .collect(),
            );
        }
        let refs: [Vec<&DramTensor>; 2] = [held[0].iter().collect(), held[1].iter().collect()];
        let got = mesh.exchange_many([&refs[0], &refs[1]]).unwrap();
        for c in 0..2 {
            let want = vals(60 + 10 * (1 - c) as u64);
            for (i, (t, w)) in got[c].iter().zip(&want).enumerate() {
                assert_eq!(
                    bits(&mesh.card(c).download(t).unwrap()),
                    bits(w),
                    "card {c}, tensor {i}"
                );
            }
        }
        // Traced, replayed with new values written into the sent tensors.
        mesh.sync().unwrap();
        mesh.begin_trace().unwrap();
        let into: [Vec<&DramTensor>; 2] = [got[0].iter().collect(), got[1].iter().collect()];
        mesh.exchange_many_into([&refs[0], &refs[1]], [&into[0], &into[1]])
            .unwrap();
        let trace = mesh.end_trace().unwrap();
        for round in 0..2u64 {
            for c in 0..2 {
                for (t, x) in held[c].iter().zip(vals(100 + 10 * c as u64 + round)) {
                    mesh.card(c).write(t, &x).unwrap();
                }
            }
            mesh.replay(&trace).unwrap();
            mesh.sync().unwrap();
            for c in 0..2 {
                let want = vals(100 + 10 * (1 - c) as u64 + round);
                for (i, (t, w)) in got[c].iter().zip(&want).enumerate() {
                    assert_eq!(
                        bits(&mesh.card(c).download(t).unwrap()),
                        bits(w),
                        "round {round}, card {c}, tensor {i}"
                    );
                }
            }
        }
        mesh.release(trace).unwrap();
        let extra = mesh.card(0).empty(1, 32, Elem::F32).unwrap();
        let short: Vec<&DramTensor> = vec![&extra];
        assert!(mesh
            .exchange_many_into([&refs[0], &refs[1]], [&short, &into[1]])
            .is_err());
    });
}

/// `silicon_bench_mesh_exchange::traced_exchange_decomposed`'s path end to end
/// on ttsim (its first version failed on silicon, run `1795967612`, capturing
/// allocations that record no op): a trace of exchange ops with no transfer
/// (`Mesh::null_exchange`), which must capture something and leave each card's
/// arrival word where it was, then the preallocated chain in a trace.
#[test]
fn the_decomposition_benchs_traces_capture_and_replay() {
    use tt_kernels::tensor::Elem;
    with_mesh(|mesh| {
        mesh.sync().unwrap();
        mesh.begin_trace().unwrap();
        for _ in 0..6 {
            mesh.null_exchange().unwrap();
        }
        let ops = mesh.end_trace().unwrap();
        for _ in 0..3 {
            mesh.replay(&ops).unwrap();
            mesh.sync().unwrap();
        }
        mesh.release(ops).unwrap();
        // The arrival words are back at zero: a real exchange still works.
        let x = [fractions(70, 32), fractions(71, 32)];
        let t: Vec<DramTensor> = (0..2)
            .map(|c| mesh.card(c).upload(&x[c], 1, 32).unwrap())
            .collect();
        let o: Vec<DramTensor> = (0..2)
            .map(|c| mesh.card(c).empty(1, 32, Elem::F32).unwrap())
            .collect();
        mesh.exchange_into([&t[0], &t[1]], [&o[0], &o[1]]).unwrap();
        mesh.sync().unwrap();
        for c in 0..2 {
            assert_eq!(
                bits(&mesh.card(c).download(&o[c]).unwrap()),
                bits(&x[1 - c]),
                "card {c}"
            );
        }
    });
}

/// Z0's cheap prototype (`Mesh::fold_begin` / `fold_end`): a chain of
/// exchanges into preallocated buffers folded into one op a card, in a trace,
/// replayed; an even number of swaps returns each card its own row, so every
/// exchange waited for the one before it. Negative control: an odd number
/// leaves the other card's row.
#[test]
fn a_folded_chain_of_exchanges_keeps_its_order() {
    use tt_kernels::tensor::Elem;
    with_mesh(|mesh| {
        for chain in [6usize, 7] {
            let x = [
                fractions(80 + chain as u64, 512),
                fractions(90 + chain as u64, 512),
            ];
            let mut bufs = Vec::new();
            for c in 0..2 {
                let s = mesh.card(c);
                let p = s.upload(&x[c], 1, 512).unwrap();
                let q = s.empty(1, 512, Elem::F32).unwrap();
                bufs.push([p, q]);
            }
            mesh.sync().unwrap();
            mesh.begin_trace().unwrap();
            mesh.fold_begin().unwrap();
            for i in 0..chain {
                let (from, to) = (i % 2, 1 - i % 2);
                mesh.exchange_into(
                    [&bufs[0][from], &bufs[1][from]],
                    [&bufs[0][to], &bufs[1][to]],
                )
                .unwrap();
            }
            mesh.fold_end().unwrap();
            let trace = mesh.end_trace().unwrap();
            for _ in 0..3 {
                mesh.replay(&trace).unwrap();
                mesh.sync().unwrap();
            }
            let last = chain % 2;
            for c in 0..2 {
                let got = mesh.card(c).download(&bufs[c][last]).unwrap();
                let want = if chain % 2 == 0 { &x[c] } else { &x[1 - c] };
                assert_eq!(bits(&got), bits(want), "chain {chain}, card {c}");
            }
            mesh.release(trace).unwrap();
        }
    });
}

/// A sender's list is loaded once a trace, not once a replay (`Mesh::replay`):
/// two traces of different lengths (a one-transfer exchange at `[1, 32]`, and
/// two exchanges at `[1, 512]`) replayed in turn, the same one twice running,
/// with an eager exchange (a load of its own) between, each replay moving
/// the values just written, bit for bit. A list that kept the other trace's
/// entries, or whose first entry fell out of line with the replay's first
/// transfer, sends the wrong tensor's slots (or the other trace's) and fails.
#[test]
fn replays_reuse_each_senders_list_and_reload_only_on_a_change() {
    use tt_kernels::tensor::Elem;
    with_mesh(|mesh| {
        let mut p = Vec::new();
        let mut q = Vec::new();
        for c in 0..2 {
            let s = mesh.card(c);
            p.push([
                s.upload(&fractions(70 + c as u64, 32), 1, 32).unwrap(),
                s.empty(1, 32, Elem::F32).unwrap(),
            ]);
            q.push([
                s.upload(&fractions(72 + c as u64, 512), 1, 512).unwrap(),
                s.empty(1, 512, Elem::F32).unwrap(),
                s.empty(1, 512, Elem::F32).unwrap(),
            ]);
        }
        mesh.sync().unwrap();
        mesh.begin_trace().unwrap();
        mesh.exchange_into([&p[0][0], &p[1][0]], [&p[0][1], &p[1][1]])
            .unwrap();
        let a = mesh.end_trace().unwrap();
        mesh.sync().unwrap();
        mesh.begin_trace().unwrap();
        mesh.exchange_into([&q[0][0], &q[1][0]], [&q[0][1], &q[1][1]])
            .unwrap();
        mesh.exchange_into([&q[0][1], &q[1][1]], [&q[0][2], &q[1][2]])
            .unwrap();
        let b = mesh.end_trace().unwrap();
        mesh.sync().unwrap();
        // Which trace (or the eager exchange) runs, in order.
        let plan = ["a", "a", "b", "eager", "a", "b", "b", "a"];
        for (round, what) in plan.iter().enumerate() {
            let seed = 200 + 10 * round as u64;
            let (small, wide) = (
                [fractions(seed, 32), fractions(seed + 1, 32)],
                [fractions(seed + 2, 512), fractions(seed + 3, 512)],
            );
            for c in 0..2 {
                mesh.card(c).write(&p[c][0], &small[c]).unwrap();
                mesh.card(c).write(&q[c][0], &wide[c]).unwrap();
            }
            match *what {
                "a" => mesh.replay(&a).unwrap(),
                "b" => mesh.replay(&b).unwrap(),
                _ => mesh
                    .exchange_into([&p[0][0], &p[1][0]], [&p[0][1], &p[1][1]])
                    .unwrap(),
            }
            mesh.sync().unwrap();
            for c in 0..2 {
                if *what == "b" {
                    // Card c's q[1] holds the other card's row, and its q[2]
                    // its own, back from the other card.
                    let got1 = mesh.card(c).download(&q[c][1]).unwrap();
                    let got2 = mesh.card(c).download(&q[c][2]).unwrap();
                    assert_eq!(
                        bits(&got1),
                        bits(&wide[1 - c]),
                        "round {round} ({what}), card {c}, q[1]"
                    );
                    assert_eq!(
                        bits(&got2),
                        bits(&wide[c]),
                        "round {round} ({what}), card {c}, q[2]"
                    );
                } else {
                    let got = mesh.card(c).download(&p[c][1]).unwrap();
                    assert_eq!(
                        bits(&got),
                        bits(&small[1 - c]),
                        "round {round} ({what}), card {c}"
                    );
                }
            }
        }
        mesh.release(a).unwrap();
        mesh.release(b).unwrap();
    });
}

/// An exchange between sessions that sync every op at once (batching off, the
/// sync the profile mode makes too, which ttsim refuses): each card's half
/// waits for the other card's data, so the mesh issues both halves before
/// either card waits (`Session::defer_sync`). Card 0 syncing first waited out
/// its deadline for card 1's unissued half (silicon runs `1795968219`, the
/// profile mode, and the data-parallel lane's, 2026-11-29).
#[test]
fn an_exchange_between_unbatched_sessions_issues_both_halves_first() {
    with_mesh(|mesh| {
        let x = [fractions(90, 512), fractions(91, 512)];
        let sent: Vec<DramTensor> = (0..2)
            .map(|c| mesh.card(c).upload(&x[c], 1, 512).unwrap())
            .collect();
        mesh.sync().unwrap();
        for c in 0..2 {
            mesh.card(c).set_batching(false).unwrap();
        }
        let got = mesh.exchange([&sent[0], &sent[1]]).unwrap();
        for c in 0..2 {
            let back = mesh.card(c).download(&got[c]).unwrap();
            assert_eq!(bits(&back), bits(&x[1 - c]), "card {c}");
        }
    });
}

/// `Mesh::each_card`: both cards' work, results in card order (on ttsim one
/// after the other: the library is not reentrant; on silicon two threads, as
/// `Mesh::replay` issues both cards' replays). Each card's session answers for
/// its own device, and a replay issued this way runs on both (the replay
/// tests above go through it).
#[test]
fn each_card_runs_on_both_cards_in_card_order() {
    with_mesh(|mesh| {
        let got = mesh.each_card(|c, s| (c, s.tile(), s.device().transport().is_simulated()));
        assert_eq!(got[0].0, 0);
        assert_eq!(got[1].0, 1);
        assert!(got[0].2 && got[1].2);
        let x = [fractions(95, 64), fractions(96, 64)];
        let ups = mesh.each_card(|c, s| s.upload(&x[c], 1, 64).unwrap());
        for c in 0..2 {
            let back = mesh.card(c).download(&ups[c]).unwrap();
            assert_eq!(bits(&back), bits(&x[c]), "card {c}");
        }
    });
}

/// An `N`-split product gathered into one whole-width tensor a card, each card's
/// half written into its column view (`Session::matmul_dram_into`) and the exchange sending that
/// view into the same view on the other card (`Mesh::exchange_into` on views): no join op. Bit
/// for bit the single card's product and the host's; a ragged split; the performance contract's
/// operands (BF16 `A`, BFP8 `B`) on the packed-`A` path (one row, `K` 1,024). Silicon twin:
/// `silicon_tp_gather`.
#[test]
fn an_n_split_product_gathered_into_views_needs_no_join() {
    use tt_kernels::tensor::Elem;
    use tt_tests::tp::{split_gathered_is_the_whole_product, Split};
    with_mesh(|mesh| {
        for sp in [
            Split {
                m: 32,
                k: 256,
                n: 128,
                packed: false,
                out: Elem::F32,
            },
            Split {
                m: 1,
                k: 1024,
                n: 256,
                packed: false,
                out: Elem::F32,
            },
            Split {
                m: 1,
                k: 1024,
                n: 160,
                packed: true,
                out: Elem::F32,
            },
        ] {
            split_gathered_is_the_whole_product(mesh, sp);
        }
    });
}

/// As a decode step has it: a chain of split products, each gathered into views and
/// read whole as the next product's `A`, in a mesh trace replayed with new inputs: every row the
/// single card's chain, bit for bit.
#[test]
fn a_traced_chain_of_gathers_into_views_replays() {
    use tt_kernels::tensor::Elem;
    use tt_tests::tp::{a_traced_chain_of_gathers_replays, Split};
    with_mesh(|mesh| {
        for packed in [false, true] {
            a_traced_chain_of_gathers_replays(
                mesh,
                Split {
                    m: 1,
                    k: 1024,
                    n: 1024,
                    packed,
                    out: Elem::F32,
                },
            );
        }
    });
}

/// The traced chain on more units a card (12: a product's units then leave some out, so the
/// capture's barrier pruning has barriers to drop), each card in turn running behind the other (a
/// long product on it before each replay), and in step. Silicon's twin failed at its second replay
/// (`silicon_tp_gather`, run `1795981347`): the barrier analysis (`tt_kernels::barriers`) read the
/// exchange op as touching unit 0's L1 alone and pruned the barriers on both sides of it, so the
/// bell rang before the product's other units had written what it sends, and the next product
/// read the gathered row before it had come. The mesh's bell and arrival words now order against
/// every unit.
///
/// **Negative control:** with those words analysed as unit-local again
/// (`barriers::probe_mesh_words_local`) and the exchange's declared tensors not checked against
/// its moves (`barriers::probe_ignore_declared`), the second replay's gathered rows differ. Either
/// rule alone keeps the barriers (`barriers`' unit test
/// `a_mesh_exchange_keeps_the_barriers_on_both_sides`).
#[test]
fn a_traced_chain_of_gathers_keeps_its_barriers_with_a_card_behind() {
    use tt_kernels::tensor::Elem;
    use tt_tests::tp::{a_traced_chain_of_gathers_replays_lagged, Split};
    let sp = Split {
        m: 1,
        k: 1024,
        n: 1024,
        packed: false,
        out: Elem::F32,
    };
    for lag in [None, Some(0), Some(1)] {
        with_mesh_on(12, |mesh| {
            a_traced_chain_of_gathers_replays_lagged(mesh, sp, lag);
        });
    }
    let unordered = std::panic::catch_unwind(|| {
        with_mesh_on(12, |mesh| {
            tt_kernels::barriers::probe_mesh_words_local(true);
            tt_kernels::barriers::probe_ignore_declared(true);
            a_traced_chain_of_gathers_replays_lagged(mesh, sp, None);
        })
    });
    assert!(
        unordered.is_err(),
        "the exchange's barriers pruned, and the chain still matched: the gate cannot see it"
    );
}

/// A mesh trace whose sender lists are streamed ([`Mesh::replay`], `link::QueueStream`; forced
/// here through rings of 4 slots, since the simulator's captures are far smaller than the
/// region): the chain of exchanges replays bit for bit, refilled at once and refilled slowly.
/// Negative control: LIMIT never advanced past the first window, the replay fails by name
/// (`MeshError::Stream`) and both cards' exchange waits are cancelled by their abort words, so
/// each card's sync reports it rather than waiting out its deadline.
#[test]
fn a_streamed_trace_replays_and_a_stalled_stream_fails_by_name() {
    use tt_kernels::link::StreamFault;
    use tt_kernels::mesh::{probe_stream, MeshError};
    const CHAIN: usize = 6;
    const COLS: usize = 2048;
    let run = |delay: u32| {
        with_mesh(|mesh| {
            let x = [fractions(60, COLS), fractions(61, COLS)];
            let start: Vec<DramTensor> = (0..2)
                .map(|c| mesh.card(c).upload(&x[c], 1, COLS).unwrap())
                .collect();
            mesh.sync().unwrap();
            mesh.begin_trace().unwrap();
            let mut cur = [start[0].clone(), start[1].clone()];
            for _ in 0..CHAIN {
                cur = mesh.exchange([&cur[0], &cur[1]]).unwrap();
            }
            let trace = mesh.end_trace().unwrap();
            probe_stream(Some(4), None, delay);
            for _ in 0..2 {
                mesh.replay(&trace).unwrap();
                mesh.sync().unwrap();
            }
            let stats = mesh.stream_stats();
            eprintln!("delay {delay}: {stats:?}");
            for (c, s) in stats.iter().enumerate() {
                let s = s.expect("streamed");
                assert!(s.entries > 4, "card {c}: {s:?}: more entries than slots");
            }
            for c in 0..2 {
                let got = mesh.card(c).download(&cur[c]).unwrap();
                assert_eq!(bits(&got), bits(&x[c]), "card {c}");
            }
            mesh.usable().unwrap();
            probe_stream(Some(4), Some(StreamFault::NoAdvance), 0);
            match mesh.replay(&trace) {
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
            probe_stream(None, None, 0);
            // The senders stopped: a later replay is refused by name at once, not waited out, and
            // who asks is told so.
            assert!(matches!(mesh.usable(), Err(MeshError::Stopped { .. })));
            match mesh.replay(&trace) {
                Err(MeshError::Stopped { why }) => assert!(why.contains("sent nothing"), "{why}"),
                other => panic!("a replay after a failed stream: {other:?}"),
            }
        })
    };
    run(0);
    run(200_000);
}
