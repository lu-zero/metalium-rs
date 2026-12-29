//! A build whose traces exchange between two cards, put back by a later process (`burn_tt::snapshot`,
//! `docs/guide/traced-execution.md`, "Trace snapshots"): both halves of each trace, and what the cards' Ethernet
//! tiles send in it.
//!
//! A toy pass over a state on each card: each card's product goes to the other, which adds it to its state.
//! - **What is put back replays as what was built**: the state after each of several replays of two traces, bit
//!   for bit, in processes of their own.
//! - **Both cards are as they were or neither is changed**: one tile more on card 1 alone, or another weight
//!   there, and the build is made anew, right.
//! - **Traces of some of a mesh's cards each** (two stages of two shards) are put back on their own.
//! - **A card alone keeps no trace that exchanges**: its half would wait for a card that does not send.
//!
//! The control: the other weight gives other states, so a snapshot of the first put back would show.

use burn::tensor::{Tensor, TensorData, TensorPrimitive};
#[cfg(not(feature = "silicon"))]
use burn_tt::mesh_group::{run_groups, GroupSlot, GroupTrace};
use burn_tt::mesh_pair::{exchange_many, PairStateTraces};
use burn_tt::snapshot::{self, Identity, Point};
use burn_tt::{InputPayload, TtBackend, TtDevice, TtTensor};
#[cfg(not(feature = "silicon"))]
use tt_tests::burn_device::with_mesh_group;
use tt_tests::burn_device::{with_mesh_pair, Config};

type T2 = Tensor<TtBackend, 2>;

const ROWS: [usize; 2] = [32, 64];
const WIDTH: usize = 256;

fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % 4096) as f32 / 2048.0 - 1.0
    };
    (0..n).map(|_| next()).collect()
}

fn on(seed: u64, shape: [usize; 2], d: &TtDevice) -> T2 {
    let data = TensorData::new(values(shape[0] * shape[1], seed), shape);
    let t = T2::from_data(data, d);
    native(&t).ensure_resident();
    t
}

fn native(t: &T2) -> TtTensor {
    t.clone().into_primitive().tensor()
}

fn of(t: &TtTensor) -> T2 {
    T2::from_primitive(TensorPrimitive::Float(t.clone()))
}

/// What a process of its own reads of four replays, and whether its build was put back. `last`: the seed of card
/// 1's weight. `moved`: a tile is taken on card 1 before the build. `alone`: only card 0's half is asked to be
/// kept.
fn replayed(dir: Option<&std::path::Path>, last: u64, moved: bool, alone: bool) -> (Vec<u32>, u32) {
    let out = std::env::temp_dir().join(format!("tt-pair-replays-{}", std::process::id()));
    with_mesh_pair(Config::default(), |d| {
        match dir {
            Some(dir) => {
                std::env::set_var("TT_TRACE_SNAPSHOTS", "1");
                std::env::set_var("TT_CACHE_DIR", dir);
            }
            None => std::env::remove_var("TT_TRACE_SNAPSHOTS"),
        }
        let _more = moved.then(|| on(9, [32, 32], &d[1]));
        let w = [
            on(1, [WIDTH, WIDTH], &d[0]),
            on(last, [WIDTH, WIDTH], &d[1]),
        ];
        let of_model = Identity {
            model: "a pair's toy".into(),
            files: "none".into(),
        };
        let cards = if alone { &d[..1] } else { &d[..] };
        let point = Point::here(cards, &of_model, "both");
        let names = [ROWS.map(|n| n.to_string()).to_vec()];
        let kept = point.as_ref().and_then(|p| p.restore(&names));
        let set = match kept {
            Some(mut kept) => {
                let state: Vec<TtTensor> = std::mem::take(&mut kept.tensors);
                let state = [vec![state[0].clone()], vec![state[1].clone()]];
                let traces = ROWS.map(|n| (n, kept.groups.remove(&n.to_string()).unwrap()));
                let set = PairStateTraces::new(d, state).unwrap();
                set.with_traces(traces).unwrap()
            }
            None => {
                let state = d.map(|d| vec![native(&on(3, [64, WIDTH], &d))]);
                let mut set = PairStateTraces::new(d, state.clone()).unwrap();
                for n in ROWS {
                    let x = d.map(|d| [native(&on(4, [n, WIDTH], &d))]);
                    let pass = || {
                        let y = [0, 1].map(|c| native(&of(&x[c][0]).matmul(w[c].clone())));
                        let [y0, y1] = y;
                        let [r0, r1] = exchange_many([&[y0], &[y1]]).unwrap();
                        let got = [&r0[0], &r1[0]];
                        let new = [0, 1].map(|c| {
                            let sum = of(got[c]).sum_dim(0);
                            vec![native(&(of(&state[c][0]).mul_scalar(0.5) + sum))]
                        });
                        let out = [0, 1].map(|c| vec![native(&of(&new[c][0]).mul_scalar(1.0))]);
                        (out, new)
                    };
                    set.capture(n, [&x[0], &x[1]], pass).unwrap();
                }
                // The captures ran each pass once, over what is then the state: written anew.
                if let Some(point) = point {
                    let state: Vec<TtTensor> = set.state().iter().flatten().cloned().collect();
                    let traces = set.traces().map(|(n, t)| (n.to_string(), t.into()));
                    point.save(&state, &traces.collect::<Vec<_>>());
                }
                set
            }
        };
        let mut words = Vec::new();
        for (i, n) in [ROWS[1], ROWS[0], ROWS[0], ROWS[1]].into_iter().enumerate() {
            let x = |c: u64| {
                let seed = 20 + 2 * i as u64 + c;
                vec![InputPayload::F32(values(n * WIDTH, seed))]
            };
            let run = set.get(n).unwrap().run([x(0), x(1)]).unwrap();
            for run in run.runs {
                words.extend(run.outputs[0].as_f32().unwrap().iter().map(|x| x.to_bits()));
            }
        }
        snapshot::wait();
        words.push(snapshot::restored() as u32);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&out, bytes).unwrap();
    });
    let bytes = std::fs::read(&out).unwrap();
    std::fs::remove_file(&out).unwrap();
    let words = bytes.chunks_exact(4);
    let mut words: Vec<u32> = words
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let restored = words.pop().unwrap();
    (words, restored)
}

#[test]
fn a_pair_s_build_put_back_replays_as_the_one_that_was_made() {
    let at = std::env::temp_dir().join(format!("tt-pair-builds-{}", std::process::id()));
    let dir = Some(at.as_path());
    let kept = || std::fs::read_dir(at.join("snapshots")).map_or(0, |d| d.count());
    let (want, _) = replayed(None, 2, false, false);
    assert!(want.iter().any(|w| w << 1 != 0), "states of zeros");
    assert_eq!(
        replayed(dir, 2, false, true),
        (want.clone(), 0),
        "a card alone"
    );
    assert_eq!(kept(), 0, "half of a pair's traces were kept");
    assert_eq!(
        replayed(dir, 2, false, false),
        (want.clone(), 0),
        "the first"
    );
    assert_eq!(kept(), 1, "one file for both cards");
    for again in ["put back", "again"] {
        assert_eq!(replayed(dir, 2, false, false), (want.clone(), 1), "{again}");
    }
    // Card 0 is as it was, card 1 is not.
    let (other, _) = replayed(None, 5, false, false);
    assert_ne!(other, want, "the control: another weight, other states");
    assert_eq!(
        replayed(dir, 5, false, false),
        (other, 0),
        "another weight on card 1"
    );
    assert_eq!(
        replayed(dir, 2, true, false),
        (want.clone(), 0),
        "a tile more on card 1"
    );
    assert_eq!(
        replayed(dir, 2, true, false),
        (want, 1),
        "the same tile more"
    );
    std::fs::remove_dir_all(&at).unwrap();
}

#[cfg(not(feature = "silicon"))]
const STAGES: [[usize; 2]; 2] = [[0, 1], [3, 2]];

/// [`replayed`] of a build of four cards: a trace over cards 0 and 1 and one over 3 and 2, replayed
/// at once and then the second alone.
#[cfg(not(feature = "silicon"))]
fn staged(dir: &std::path::Path, apart: bool) -> (Vec<u32>, u32) {
    let out = std::env::temp_dir().join(format!("tt-stage-replays-{}", std::process::id()));
    with_mesh_group(Config::default(), 4, |d| {
        std::env::set_var("TT_TRACE_SNAPSHOTS", "1");
        std::env::set_var("TT_CACHE_DIR", dir);
        let w: Vec<T2> = (0..4)
            .map(|c| on(1 + c as u64, [WIDTH, WIDTH], &d[c]))
            .collect();
        let of_model = Identity {
            model: "two stages' toy".into(),
            files: "none".into(),
        };
        let capture = |cards: [usize; 2]| {
            let x = cards.map(|c| [native(&on(4, [32, WIDTH], &d[c]))]);
            let pass = || {
                let y = [0, 1].map(|i| of(&x[i][0]).matmul(w[cards[i]].clone()));
                let y = y.map(|y| native(&y));
                let [r0, r1] = exchange_many([&y[..1], &y[1..]]).unwrap();
                let sum = [(&y[0], &r0[0]), (&y[1], &r1[0])];
                let sum = sum.map(|(a, b)| vec![native(&(of(a) + of(b)))]);
                (sum, Vec::new())
            };
            let on = cards.map(|c| d[c]);
            GroupTrace::capture(on, [&x[0], &x[1]], pass).unwrap().0
        };
        // The traces `which`, captured or put back, as one build on `devices`.
        let built = |which: &[usize], devices: &[TtDevice]| -> Vec<GroupTrace> {
            let point = Point::here(devices, &of_model, &format!("{which:?}"));
            let names: Vec<String> = which.iter().map(|i| i.to_string()).collect();
            let kept = point
                .as_ref()
                .and_then(|p| p.restore(std::slice::from_ref(&names)));
            if let Some(mut kept) = kept {
                let each = names.iter().map(|n| kept.groups.remove(n).unwrap());
                return each.collect();
            }
            let of = which.iter().map(|&i| capture(STAGES[i]));
            let traces: Vec<_> = of.collect();
            if let Some(point) = point {
                let named = names.into_iter().zip(&traces);
                let named: Vec<_> = named.map(|(n, t)| (n, t.into())).collect();
                point.save(&[], &named);
            }
            traces
        };
        let traces = match apart {
            false => built(&[0, 1], d),
            true => {
                let stage = |i: usize| built(&[i], &STAGES[i].map(|c| d[c]));
                [stage(0), stage(1)].into_iter().flatten().collect()
            }
        };
        let mut words = Vec::new();
        for (round, which) in [&[0, 1][..], &[1]].into_iter().enumerate() {
            let slots = which.iter().map(|&s| {
                let seed = |c: usize| (20 + 4 * round + 2 * s + c) as u64;
                let x = |c| vec![Some(InputPayload::F32(values(32 * WIDTH, seed(c))))];
                GroupSlot {
                    trace: &traces[s],
                    inputs: vec![x(0), x(1)],
                    outputs: vec![&[0]; 2],
                }
            });
            for run in run_groups(slots.collect()).unwrap() {
                let [a, b] = &run.runs[..] else {
                    panic!("two cards a stage")
                };
                let of = |r: &burn_tt::GenericTraceRun| {
                    let y = r.outputs[0].as_f32().unwrap().iter();
                    y.map(|x| x.to_bits()).collect::<Vec<_>>()
                };
                assert_eq!(of(a), of(b), "both shards have the sum");
                words.extend(of(a));
            }
        }
        snapshot::wait();
        words.push(snapshot::restored() as u32);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&out, bytes).unwrap();
    });
    let bytes = std::fs::read(&out).unwrap();
    std::fs::remove_file(&out).unwrap();
    let words = bytes.chunks_exact(4);
    let words = words.map(|w| u32::from_le_bytes(w.try_into().unwrap()));
    let mut words: Vec<u32> = words.collect();
    let restored = words.pop().unwrap();
    (words, restored)
}

#[test]
#[cfg(not(feature = "silicon"))]
fn two_stages_traces_are_put_back_on_their_own_cards() {
    // One build on every card, then a build on each stage's own.
    for (apart, builds) in [(false, 1), (true, 2)] {
        let at = std::env::temp_dir().join(format!("tt-stage-builds-{}", std::process::id()));
        let (want, restored) = staged(&at, apart);
        assert!(want.iter().any(|w| w << 1 != 0), "sums of zeros");
        assert_eq!(restored, 0, "the first is built");
        assert_eq!(staged(&at, apart), (want, builds), "the second put back");
        std::fs::remove_dir_all(&at).unwrap();
    }
}
