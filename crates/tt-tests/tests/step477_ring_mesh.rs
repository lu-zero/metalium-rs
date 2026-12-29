//! A mesh of more than two cards (`docs/guide/multi-card.md`, "Two cards, or a ring"), on the
//! four-chip simulator, whose chips are a ring 0-1-2-3-0 with two links between neighbours:
//!
//! * a gather over the whole ring, over two and three of its cards in a line, and a move
//!   between neighbours bring every part bit for bit, ragged shapes and several tensors too;
//! * the parts gathered and added in card order on each card are, bit for bit, the sum one card
//!   makes of the four;
//! * a trace of such steps, each from what the last gathered, its GDDR reused, replays with new
//!   inputs as one card computes them, in step and with each card in turn running behind;
//! * traces of two cards each, of different lengths, replay together, apart and in turn, any card
//!   of them running behind, each as one card computes it;
//! * refused by name: a move between cards that are not neighbours, a group out of order, tensors
//!   of the wrong shape, an exchange that leaves a capture's cards, a card in two replays at once;
//! * negative controls: with one card's receivers parked only the parts that reach or pass it are
//!   missing, reported and not hung;
//! * a record out of sequence from a card's second neighbour cancels the waits of the unit that
//!   faces that neighbour, and of no other, and is named.

#![cfg(not(feature = "silicon"))]
// `c` names a card: it indexes the mesh and each card's tensors alike.
#![allow(clippy::needless_range_loop)]

use tt_device::Device;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::mesh::{Begin, Mesh, MeshTrace, Move, RingTopology};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Eltwise};
use tt_tests::harness::BUDGET;
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

const N: usize = 4;
type M<'a, 'b> = &'a mut Mesh<LibTtsim<'b>>;

fn topology() -> RingTopology {
    let cables = tt_tests::topology::links(&tt_tests::topology::BH_X4_CABLES);
    RingTopology::new(&[0, 1, 2, 3], &cables).unwrap()
}

fn with_ring(tiles: usize, f: impl FnOnce(M<'_, '_>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open_path(tt_ttsim::x4_lib_path()).unwrap();
        let sessions = sim.transports().into_iter().map(|t| {
            let dev = Device::open(t).unwrap();
            let roles = tt_firmware_images::ROLES;
            let mut s =
                Session::open(dev, roles, TileChoice::Count(tiles), |_, _| Ok(None)).unwrap();
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .unwrap();
            s
        });
        let sessions = sessions.collect();
        let mut mesh = Mesh::new_ring(sessions, &topology(), tt_firmware_images::ETH_E1).unwrap();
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

const ADD: Eltwise = Eltwise {
    kind: tt_kernels::kind::ADD,
    scalar: 0.0,
    scalar2: 0.0,
};

/// `parts` added in order on `s`, each partial sum freed.
fn sum(s: &mut Session<LibTtsim<'_>>, parts: &[&DramTensor]) -> DramTensor {
    let mut acc = s.eltwise(ADD, parts[0], Some(parts[1])).unwrap();
    for p in &parts[2..] {
        let next = s.eltwise(ADD, &acc, Some(p)).unwrap();
        s.free(std::mem::replace(&mut acc, next)).unwrap();
    }
    acc
}

#[test]
fn a_gather_brings_every_part_to_every_card_bit_for_bit() {
    with_ring(2, |mesh| {
        assert_eq!(mesh.len(), N);
        assert_eq!(mesh.link_proofs().len(), 2 * N);
        assert_eq!(mesh.neighbours(0), [1, 3]);
        // Card c holds a [32 (c + 1), 40] part, wider than a tile and ragged, and a row.
        let shape = |c: usize, i: usize| [(32 * (c + 1), 40), (1, 64)][i];
        let data: Vec<Vec<Vec<f32>>> = (0..N)
            .map(|c| {
                let of = |i| fractions((10 * c + i) as u64 + 5, shape(c, i).0 * shape(c, i).1);
                (0..2).map(of).collect()
            })
            .collect();
        let held: Vec<Vec<DramTensor>> = (0..N)
            .map(|c| {
                let up = |i| {
                    let (rows, cols) = shape(c, i);
                    mesh.card(c).upload(&data[c][i], rows, cols).unwrap()
                };
                (0..2).map(up).collect()
            })
            .collect();
        let refs: Vec<Vec<&DramTensor>> = held.iter().map(|h| h.iter().collect()).collect();
        // The whole ring from either end and turned, then lines of two and three, one of them
        // across the wrap, and a card alone.
        let groups: [&[usize]; 7] = [
            &[0, 1, 2, 3],
            &[2, 3, 0, 1],
            &[3, 2, 1, 0],
            &[1, 2],
            &[3, 2],
            &[2, 3, 0],
            &[1],
        ];
        for group in groups {
            let parts: Vec<&[&DramTensor]> = group.iter().map(|&c| refs[c].as_slice()).collect();
            let got = mesh.all_gather(group, &parts).unwrap();
            mesh.settle().unwrap();
            for (i, of) in got.into_iter().enumerate() {
                let c = group[i];
                assert_eq!(of.len(), group.len());
                for (j, ts) in of.into_iter().enumerate() {
                    assert_eq!(ts.len(), if i == j { 0 } else { 2 }, "{group:?}");
                    for (t, want) in ts.into_iter().zip(&data[group[j]]) {
                        let got = mesh.card(c).download(&t).unwrap();
                        assert_eq!(bits(&got), bits(want), "{group:?}: card {c}, part {j}");
                        mesh.card(c).free(t).unwrap();
                    }
                }
            }
        }
        // One tensor between two neighbours, over the wrap, nothing sent back.
        let got = mesh.moved(&[(3, 0, &[&held[3][0]])]).unwrap();
        let got = mesh.card(0).download(&got[0][0]).unwrap();
        assert_eq!(bits(&got), bits(&data[3][0]));
    });
}

/// A sent tensor dropped as soon as its exchange is queued: its slots are nobody's until the sender
/// is known idle, whatever its own card has finished, and free after.
#[test]
fn a_sent_tensor_dropped_at_once_is_held_until_it_is_across() {
    with_ring(2, |mesh| {
        let (rows, cols) = (256, 256);
        let values = fractions(3, rows * cols);
        let free = |mesh: M<'_, '_>| {
            [0, 1].map(|c| {
                mesh.card(c).sync().unwrap();
                mesh.card(c).dram_free_bytes_by_channel().unwrap().1
            })
        };
        let before = free(mesh);
        let sent = mesh.card(0).upload(&values, rows, cols).unwrap();
        let [holding, _] = free(mesh);
        assert!(holding < before[0]);
        let got = mesh.moved(&[(0, 1, &[&sent])]).unwrap();
        drop(sent);
        assert_eq!(
            free(mesh)[0],
            holding,
            "given back while it may still be read"
        );
        // What card 0 allocates next lies elsewhere.
        let over = mesh.card(0).upload(&vec![7.0; rows * cols], rows, cols);
        let back = mesh.card(1).download(&got[0][0]).unwrap();
        assert_eq!(bits(&back), bits(&values));
        drop((over.unwrap(), got));
        mesh.settle().unwrap();
        assert_eq!(free(mesh), before);
    });
}

#[test]
fn what_a_ring_cannot_do_is_refused_by_name() {
    with_ring(2, |mesh| {
        let x: Vec<DramTensor> = (0..N)
            .map(|c| mesh.card(c).upload(&[1.0; 64], 1, 64).unwrap())
            .collect();
        let short = mesh.card(1).empty(1, 32, Elem::F32).unwrap();
        let refused = |r: Result<(), tt_kernels::mesh::MeshError>, what: &str| {
            let e = r.unwrap_err().to_string();
            assert!(e.contains(what), "{e}");
        };
        let far = mesh.moved(&[(0, 2, &[&x[0]])]).map(drop);
        refused(far, "card 0 has no link to card 2");
        let wrong = Move {
            from: 0,
            to: 1,
            sent: &[&x[0]],
            into: &[&short],
        };
        refused(
            mesh.move_into(&[wrong]),
            "card 1's destination 0 is [1, 32]",
        );
        let parts: [&[&DramTensor]; 3] = [&[&x[0]], &[&x[2]], &[&x[1]]];
        let apart = mesh.all_gather(&[0, 2, 1], &parts).map(drop);
        refused(apart, "each a neighbour of the one before");
        let twice = mesh.all_gather(&[0, 1, 0], &parts).map(drop);
        refused(twice, "each once");
        let pair = mesh.exchange([&x[0], &x[1]]).map(drop);
        refused(pair, "a mesh of 4 cards");
        // None of them queued anything: the ring still exchanges.
        let parts: Vec<[&DramTensor; 1]> = x.iter().map(|t| [t]).collect();
        let parts: Vec<&[&DramTensor]> = parts.iter().map(|p| p.as_slice()).collect();
        mesh.all_gather(&[0, 1, 2, 3], &parts).unwrap();
        mesh.sync().unwrap();
    });
}

/// `rounds` replays of a trace of three steps, each card adding every card's part in card order
/// and scaling the sum by its own weight for the next, against one card doing all four's. `behind`
/// runs a long product before each replay, and one in each step between a gather's end and the sum
/// that reads what it brought: its neighbours go on to their next sends meanwhile, which must not
/// land there (`Session::landing`).
fn traced_steps(mesh: M<'_, '_>, behind: Option<usize>) {
    const STEPS: usize = 3;
    let (rows, cols) = (64, 96);
    let len = rows * cols;
    let mul = Eltwise {
        kind: tt_kernels::kind::MUL,
        ..ADD
    };
    let weights: Vec<Vec<f32>> = (0..N).map(|c| fractions(90 + c as u64, len)).collect();
    let up = |mesh: M<'_, '_>, c: usize, v: &[f32]| mesh.card(c).upload(v, rows, cols).unwrap();
    let x: Vec<_> = (0..N).map(|c| up(mesh, c, &vec![0.0; len])).collect();
    let w: Vec<_> = (0..N).map(|c| up(mesh, c, &weights[c])).collect();
    // One card's copy of all four's.
    let xs: Vec<_> = (0..N).map(|_| up(mesh, 0, &vec![0.0; len])).collect();
    let ws: Vec<_> = (0..N).map(|c| up(mesh, 0, &weights[c])).collect();
    let long = behind.map(|c| {
        let s = mesh.card(c);
        let a = s.upload(&fractions(7, 64 * 1024), 64, 1024).unwrap();
        let b = s.upload(&fractions(8, 1024 * 256), 1024, 256).unwrap();
        (a, b)
    });
    let run_long = |mesh: M<'_, '_>| {
        if let (Some(c), Some((a, b))) = (behind, &long) {
            let route = SrcRoute::Tf32FromFp32;
            let s = mesh.card(c);
            let p = s.matmul_dram(a, false, b, false, route, Fidelity::HiFi4, BUDGET);
            s.free(p.unwrap()).unwrap();
        }
    };
    for c in 0..N {
        mesh.card(c).set_capture_reuse(true);
    }
    mesh.sync().unwrap();
    mesh.begin_trace().unwrap();
    let mut cur: Vec<DramTensor> = x.clone();
    let mut sums = Vec::new();
    for step in 0..STEPS {
        let parts: Vec<[&DramTensor; 1]> = cur.iter().map(|t| [t]).collect();
        let parts: Vec<&[&DramTensor]> = parts.iter().map(|p| p.as_slice()).collect();
        let got = mesh.all_gather(&[0, 1, 2, 3], &parts).unwrap();
        run_long(mesh);
        let mut next = Vec::new();
        for (c, of) in got.into_iter().enumerate() {
            let all: Vec<&DramTensor> = (0..N)
                .map(|r| if r == c { &cur[c] } else { &of[r][0] })
                .collect();
            let s = mesh.card(c);
            let total = sum(s, &all);
            next.push(s.eltwise(mul, &total, Some(&w[c])).unwrap());
            for t in of.into_iter().flatten() {
                s.free(t).unwrap();
            }
            match step + 1 == STEPS {
                true => sums.push(total),
                false => s.free(total).unwrap(),
            }
        }
        for (c, t) in std::mem::replace(&mut cur, next).into_iter().enumerate() {
            if step > 0 {
                mesh.card(c).free(t).unwrap();
            }
        }
    }
    let trace = mesh.end_trace().unwrap();
    mesh.sync().unwrap();
    for round in 0..3u64 {
        let input: Vec<Vec<f32>> = (0..N)
            .map(|c| fractions(200 + 10 * round + c as u64, len))
            .collect();
        for c in 0..N {
            mesh.card(c).write(&x[c], &input[c]).unwrap();
            mesh.card(0).write(&xs[c], &input[c]).unwrap();
        }
        let s = mesh.card(0);
        let mut one: Vec<DramTensor> = xs.clone();
        let mut want = Vec::new();
        for _ in 0..STEPS {
            let total = sum(s, &one.iter().collect::<Vec<_>>());
            want = bits(&s.download(&total).unwrap());
            let scaled = ws.iter().map(|w| s.eltwise(mul, &total, Some(w)).unwrap());
            one = scaled.collect();
        }
        run_long(mesh);
        mesh.replay(&trace).unwrap();
        mesh.sync().unwrap();
        for c in 0..N {
            let got = mesh.card(c).download(&sums[c]).unwrap();
            assert_eq!(
                bits(&got),
                want,
                "round {round}, card {c}, behind {behind:?}"
            );
        }
    }
    mesh.release(trace).unwrap();
}

#[test]
fn traced_gathers_and_sums_replay_as_one_card_computes_them() {
    with_ring(4, |mesh| traced_steps(mesh, None));
}

#[test]
fn a_card_behind_the_others_changes_no_traced_sum() {
    for c in 0..N {
        with_ring(4, |mesh| traced_steps(mesh, Some(c)));
    }
}

/// A trace of `cards`, two neighbours: `steps` times each adds both cards' tensors and scales the
/// sum by its own weight for the next. Its inputs, and each card's last sum.
fn pair_steps(
    mesh: M<'_, '_>,
    cards: [usize; 2],
    steps: usize,
) -> (MeshTrace, [DramTensor; 2], [DramTensor; 2]) {
    let mul = Eltwise {
        kind: tt_kernels::kind::MUL,
        ..ADD
    };
    let up = |mesh: M<'_, '_>, c: usize, v: &[f32]| mesh.card(c).upload(v, 64, 96).unwrap();
    let x = cards.map(|c| up(mesh, c, &[0.0; 64 * 96]));
    let w = cards.map(|c| up(mesh, c, &fractions(90 + c as u64, 64 * 96)));
    mesh.sync().unwrap();
    assert!(mesh.begin_trace_as(&cards, Begin::Plain).unwrap());
    let (mut cur, mut sums) = (x.clone(), x.clone());
    for _ in 0..steps {
        let mut got = mesh
            .all_gather(&cards, &[&[&cur[0]], &[&cur[1]]])
            .unwrap()
            .into_iter()
            .map(|of| of.into_iter().flatten().next().unwrap());
        let got = [got.next().unwrap(), got.next().unwrap()];
        let parts = [[&cur[0], &got[0]], [&got[1], &cur[1]]];
        sums = [0, 1].map(|i| sum(mesh.card(cards[i]), &parts[i]));
        cur = [0, 1].map(|i| {
            let s = mesh.card(cards[i]);
            s.eltwise(mul, &sums[i], Some(&w[i])).unwrap()
        });
    }
    (mesh.end_trace().unwrap(), x, sums)
}

#[test]
fn traces_of_two_cards_each_replay_at_once_and_apart() {
    with_ring(4, |mesh| {
        let mul = Eltwise {
            kind: tt_kernels::kind::MUL,
            ..ADD
        };
        // The second pair named across the ring's join, and against the order of its cards.
        let pairs = [([0, 1], 3), ([3, 2], 1)];
        let made = pairs.map(|(cards, steps)| pair_steps(mesh, cards, steps));
        for (t, (cards, _)) in made.iter().zip(&pairs) {
            assert_eq!(t.0.cards(), cards);
            assert_eq!(t.0.on(cards[1]), Some(t.0.traces()[1]));
        }
        assert_eq!(made[0].0.on(2), None);
        let long = [0, 1, 2, 3].map(|c| {
            let s = mesh.card(c);
            let a = s.upload(&fractions(7, 64 * 1024), 64, 1024).unwrap();
            let b = s.upload(&fractions(8, 1024 * 256), 1024, 256).unwrap();
            (a, b)
        });
        let rounds: [(&[usize], Option<usize>); 9] = [
            (&[0, 1], None),
            (&[0], None),
            (&[1], None),
            (&[1], None),
            (&[1, 0], None),
            (&[0, 1], Some(0)),
            (&[0, 1], Some(1)),
            (&[0, 1], Some(2)),
            (&[0, 1], Some(3)),
        ];
        // What each pair's last replay left.
        let mut left: [Option<Vec<u32>>; 2] = [None, None];
        for (round, (which, behind)) in rounds.into_iter().enumerate() {
            for &p in which {
                let ((cards, steps), (_, x, _)) = (pairs[p], &made[p]);
                let input = cards.map(|c| fractions(200 + 10 * round as u64 + c as u64, 64 * 96));
                for i in 0..2 {
                    mesh.card(cards[i]).write(&x[i], &input[i]).unwrap();
                }
                let s = mesh.card(0);
                let mut one = [0, 1].map(|i| s.upload(&input[i], 64, 96).unwrap());
                let w = cards.map(|c| fractions(90 + c as u64, 64 * 96));
                let w = w.map(|w| s.upload(&w, 64, 96).unwrap());
                for _ in 0..steps {
                    let total = sum(s, &[&one[0], &one[1]]);
                    left[p] = Some(bits(&s.download(&total).unwrap()));
                    one = [0, 1].map(|i| s.eltwise(mul, &total, Some(&w[i])).unwrap());
                }
            }
            if let Some(c) = behind {
                let ((a, b), route) = (&long[c], SrcRoute::Tf32FromFp32);
                let s = mesh.card(c);
                let p = s.matmul_dram(a, false, b, false, route, Fidelity::HiFi4, BUDGET);
                s.free(p.unwrap()).unwrap();
            }
            let ts: Vec<&MeshTrace> = which.iter().map(|&p| &made[p].0).collect();
            mesh.replay_all(&ts).unwrap();
            mesh.sync().unwrap();
            // The pair that did not replay too: nothing of the other's landed on it.
            for (p, want) in left.iter().enumerate() {
                let Some(want) = want else { continue };
                for i in 0..2 {
                    let c = pairs[p].0[i];
                    let got = mesh.card(c).download(&made[p].2[i]).unwrap();
                    assert_eq!(
                        &bits(&got),
                        want,
                        "round {round}, card {c}, {behind:?} behind"
                    );
                }
            }
        }
        let e = mesh.replay_all(&[&made[0].0, &made[0].0]).unwrap_err();
        assert!(e.to_string().contains("each card once"), "{e}");
        // An exchange that leaves the capture's cards, or is between others.
        mesh.begin_trace_as(&[0, 1], Begin::Plain).unwrap();
        let x = |p: usize, i: usize| &made[p].1[i];
        for (from, to, t) in [(1, 2, x(0, 1)), (3, 2, x(1, 0))] {
            let e = mesh.moved(&[(from, to, &[t])]).unwrap_err().to_string();
            assert!(e.contains("in a capture of cards [0, 1]"), "{e}");
        }
        // Neither ended it: the pair's own exchange is taken.
        mesh.moved(&[(0, 1, &[x(0, 0)])]).unwrap();
        let after = mesh.end_trace().unwrap();
        assert_eq!(after.cards(), [0, 1]);
        mesh.release(after).unwrap();
        for cards in [&[][..], &[0, 0], &[4]] {
            let e = mesh.begin_trace_as(cards, Begin::Plain).unwrap_err();
            assert!(e.to_string().contains("a capture of cards"), "{e}");
        }
        for (t, ..) in made {
            mesh.release(t).unwrap();
        }
    });
}

#[test]
fn a_card_that_receives_nothing_is_reported_not_hung() {
    with_ring(2, |mesh| {
        let data: Vec<Vec<f32>> = (0..N).map(|c| fractions(40 + c as u64, 64)).collect();
        let x: Vec<DramTensor> = (0..N)
            .map(|c| mesh.card(c).upload(&data[c], 1, 64).unwrap())
            .collect();
        mesh.sync().unwrap();
        mesh.park_receiver(1).unwrap();
        let moves: [(usize, usize, &[&DramTensor]); 4] = [
            (0, 1, &[&x[0]]),
            (1, 2, &[&x[1]]),
            (2, 3, &[&x[2]]),
            (3, 0, &[&x[3]]),
        ];
        let got = mesh.moved(&moves).unwrap();
        let why = mesh.card(1).sync().unwrap_err().to_string();
        assert!(
            why.contains("WAIT_CREDIT")
                && why.contains(&format!("credit {}", tt_kernels::mesh::ARRIVED)),
            "{why}"
        );
        let diagnosis = mesh.diagnose();
        assert!(
            diagnosis.contains("card 1's unit 1 BELL") && diagnosis.contains("sender to card 3"),
            "{diagnosis}"
        );
        // The others' receivers run: what was sent to them came.
        for (to, from, t) in [(2, 1, &got[1]), (3, 2, &got[2]), (0, 3, &got[3])] {
            let got = mesh.card(to).download(&t[0]).unwrap();
            assert_eq!(bits(&got), bits(&data[from]), "card {from} to card {to}");
        }
    });
}

/// An E1 names the unit that waits for its neighbour, not the card's first
/// (`Mover::set_abort_tile`).
#[test]
fn a_record_out_of_sequence_cancels_the_unit_that_faces_its_sender() {
    use tt_device::tlb::WindowKind;
    use tt_isa::eth::mover::{self, queue, ring, ANOMALY_ABORT};
    with_ring(2, |mesh| {
        let data: Vec<Vec<f32>> = (0..N).map(|c| fractions(60 + c as u64, 64)).collect();
        let x: Vec<DramTensor> = (0..N)
            .map(|c| mesh.card(c).upload(&data[c], 1, 64).unwrap())
            .collect();
        let moves: [(usize, usize, &[&DramTensor]); 2] = [(0, 1, &[&x[0]]), (2, 1, &[&x[2]])];
        let got = mesh.moved(&moves).unwrap();
        mesh.sync().unwrap();
        for (i, from) in [(0, 0), (1, 2)] {
            let got = mesh.card(1).download(&got[i][0]).unwrap();
            assert_eq!(bits(&got), bits(&data[from]), "card {from} to card 1");
        }
        // The second link of cards 1 and 2 carries card 2's sends.
        let link = topology().links(1)[1];
        let received = {
            let d = mesh.card(1).device();
            let w = d.alloc_window(WindowKind::TwoMib).unwrap();
            let n = d.read32(&w, link.a.coord(), mover::RECEIVED).unwrap();
            d.free_window(w);
            n
        };
        // One number past the next, whole, in the next one's place.
        let bad = received.wrapping_add(2);
        let record = [bad, 80, queue::VECTORED, 1, 64, 0, 0, bad];
        let bytes: Vec<u8> = record.iter().flat_map(|w| w.to_le_bytes()).collect();
        let place = ring::RX_RECORDS + u64::from(received % 4) * ring::RECORD_BYTES;
        let d = mesh.card(2).device();
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let stage = mover::TX_STAGE + 0x1000;
        d.eth_write_fenced(&w, link.b, stage, &bytes).unwrap();
        d.eth_tt_link_write(&w, link.b, stage, place, bytes.len())
            .unwrap()
            .unwrap();
        d.tick(300_000);
        d.free_window(w);
        let e = mesh.moved(&moves[1..]).and_then(|_| mesh.sync());
        let why = match e {
            Err(tt_kernels::mesh::MeshError::Anomaly { card: 1, why }) => why,
            other => panic!("an anomaly not named: {other:?}"),
        };
        assert!(
            why.contains("receiver on card 1 stopped with code 11 (RECORD_SEQ)")
                && why.contains("its unit 1's waits cancelled")
                && !why.contains("unit 0"),
            "{why}"
        );
        let tiles = mesh.card(1).tiles();
        let d = mesh.card(1).device();
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let aborts = [0, 1].map(|u| d.read32(&w, tiles[u], tt_isa::dataflow::ABORT).unwrap());
        d.free_window(w);
        assert_eq!(aborts, [0, ANOMALY_ABORT]);
    });
}

#[test]
fn a_cut_ring_is_refused_by_the_hop_it_lacks() {
    let mut cables = tt_tests::topology::links(&tt_tests::topology::BH_X4_CABLES);
    let cut = cables.iter().position(|c| (c.0, c.1) == (0, 3)).unwrap();
    cables.remove(cut);
    let e = RingTopology::new(&[0, 1, 2, 3], &cables).unwrap_err();
    assert!(
        e.to_string()
            .contains("cards 3 and 0 have 1 of the 2 links"),
        "{e}"
    );
}
