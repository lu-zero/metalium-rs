//! Four Burn devices as one group (`burn_tt::mesh_group`; `docs/guide/multi-card.md`, "Mesh
//! groups"), on the four-chip simulator:
//!
//! * the all-reduce over their Ethernet is the host-staged one bit for bit, over all four and over
//!   two that leave card 0 out;
//! * a model's shards get each other's parts bit for bit over their link
//!   (`tt_models::parallel::RingLink`), four of them or two that leave card 0 out;
//! * two shards hand their results to the next stage's in one exchange, across the ring's joins as
//!   `LayoutSpec` numbers them;
//! * a step of all four cards that gathers and updates each card's state replays, its inputs new
//!   and any card held back, as the same step run on one card;
//! * a capture whose step is refused leaves no card capturing;
//! * traces of single cards run together, on some of the cards or all;
//! * two stages of two shards each, a set of traces over a stage's cards, step at once on inputs of
//!   their own and apart, as the same steps run on one card;
//! * refused by name: cards that are not neighbours, a card in two traces of one slot.

#![cfg(not(feature = "silicon"))]
// `c` names a card.
#![allow(clippy::needless_range_loop)]

use burn_tensor::{Tensor, TensorData, TensorPrimitive};
use burn_tt::distributed::{all_reduce_with, HostStaged, ReduceOp};
use burn_tt::mesh_group::{
    all_gather, run_groups, run_slot, send_into, Ethernet, GroupSlot, GroupStateTraces, Slot,
};
use burn_tt::{
    InputPayload, LayoutSpec, TileChoice, TracedInference, TtBackend, TtDevice, TtTensor,
};
use tt_models::parallel::{Link, RingLink};
use tt_tests::burn_device::{with_mesh_group, Config};

const N: usize = 4;
type T = Tensor<TtBackend, 2>;

fn four(f: impl FnOnce(&[TtDevice])) {
    on_tiles(4, f)
}

fn on_tiles(tiles: usize, f: impl FnOnce(&[TtDevice])) {
    let config = Config {
        tiles: Some(TileChoice::Count(tiles)),
        ..Config::default()
    };
    with_mesh_group(config, N, f);
}

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    (0..n).map(|_| next()).collect()
}

fn on(v: Vec<f32>, shape: [usize; 2], d: &TtDevice) -> T {
    T::from_data(TensorData::new(v, shape), d).to_device(d)
}

fn native(t: &T) -> TtTensor {
    let t = t.clone().into_primitive().tensor();
    t.ensure_resident();
    t
}

fn of(t: &TtTensor) -> T {
    T::from_primitive(TensorPrimitive::Float(t.clone()))
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// What the card holds, past any host copy.
fn read(t: &TtTensor) -> Vec<u32> {
    let data = t.clone().download_device();
    bits(&data.to_vec::<f32>().unwrap())
}

#[test]
fn an_all_reduce_over_ethernet_is_the_host_staged_one() {
    four(|d| {
        let shape = [40, 96];
        for ranks in [d, &d[2..4], &[d[3], d[0], d[1]]] {
            let part = |(r, d): (usize, &TtDevice)| {
                native(&on(values(10 + r as u64, shape[0] * shape[1]), shape, d))
            };
            let parts: Vec<TtTensor> = ranks.iter().enumerate().map(part).collect();
            for op in [ReduceOp::Sum, ReduceOp::Mean] {
                let over = all_reduce_with(&Ethernet, parts.clone(), op).unwrap();
                let host = all_reduce_with(&HostStaged, parts.clone(), op).unwrap();
                for (r, (a, b)) in over.iter().zip(&host).enumerate() {
                    assert_eq!(read(a), read(b), "{op:?} over {ranks:?}, rank {r}");
                }
            }
        }
    });
}

#[test]
fn shards_get_each_other_s_parts_in_shard_order() {
    four(|d| {
        for shards in [d, &[d[3], d[2]]] {
            let v = |r: usize| values(30 + r as u64, 40 * 64);
            let part = |(r, d): (usize, &TtDevice)| on(v(r), [40, 64], d).unsqueeze::<3>();
            let parts = shards.iter().enumerate().map(part).collect();
            let got = Link::<TtBackend>::all(&RingLink, parts);
            assert_eq!(got.len(), shards.len());
            for (c, of) in got.into_iter().enumerate() {
                assert_eq!(of.len(), shards.len());
                for (r, t) in of.into_iter().enumerate() {
                    assert_eq!(t.device(), shards[c], "shard {r}'s part on shard {c}");
                    let t = native(&t.squeeze_dim::<2>(0));
                    assert_eq!(read(&t), bits(&v(r)), "shard {r}'s part on shard {c}");
                }
            }
        }
    });
}

#[test]
fn two_shards_hand_on_to_the_next_stage_at_once() {
    four(|d| {
        let layout = LayoutSpec::parse("cards=0,1,2,3;tp=2;pp=2").unwrap();
        let at = |stage, shard| d[layout.rank_of(stage, shard)];
        let shape = [32, 64];
        let x = [0, 1].map(|s| values(50 + s as u64, 32 * 64)[..].to_vec());
        let sent = [0, 1].map(|s| [native(&on(x[s].clone(), shape, &at(0, s)))]);
        let into = [0, 1].map(|s| [native(&on(vec![0.0; 32 * 64], shape, &at(1, s)))]);
        send_into(&[(&sent[0], &into[0]), (&sent[1], &into[1])]).unwrap();
        for s in 0..2 {
            assert_eq!(read(&into[s][0]), bits(&x[s]), "shard {s}");
        }
        let far = native(&on(vec![0.0; 32 * 64], shape, &d[2]));
        let e = send_into(&[(&sent[0], std::slice::from_ref(&far))])
            .unwrap_err()
            .to_string();
        assert!(e.contains("card 0 has no link to card 2"), "{e}");
        let e = all_gather(&[&sent[0], &[far]]).unwrap_err().to_string();
        assert!(e.contains("each a neighbour of the one before"), "{e}");
    });
}

/// Every card's product, gathered and added in card order into its state: `state = state / 2 + sum`.
///
/// **Negative control**: the same without the exchange's barriers reads a stale or partial product.
#[test]
fn a_step_of_four_cards_replays_as_one_card_runs_it() {
    replays(false);
    let unordered = std::panic::catch_unwind(|| replays(true));
    assert!(
        unordered.is_err(),
        "the exchange's barriers pruned, and every replay still matched: the gate cannot see it"
    );
}

/// [`a_step_of_four_cards_replays_as_one_card_runs_it`]; `unordered`: with the exchange's words
/// taken for one unit's own and its tensors not checked, which prunes the barriers around it. The
/// product is wide enough, on twelve tiles, to be running still when the exchange would then start.
fn replays(unordered: bool) {
    on_tiles(12, |d| {
        if unordered {
            tt_kernels::barriers::probe_mesh_words_local(true);
            tt_kernels::barriers::probe_ignore_declared(true);
        }
        let (rows, width) = (32, 1024);
        let w =
            |c: usize, d: &TtDevice| on(values(70 + c as u64, width * width), [width, width], d);
        let zeros = |d: &TtDevice| native(&on(vec![0.0; rows * width], [rows, width], d));
        let ws: Vec<T> = (0..N).map(|c| w(c, &d[c])).collect();
        let x: Vec<[TtTensor; 1]> = d.iter().map(|d| [zeros(d)]).collect();
        let state: Vec<Vec<TtTensor>> = d.iter().map(|d| vec![zeros(d)]).collect();
        let sum = |parts: &[T]| {
            let mut parts = parts.iter().cloned();
            let first = parts.next().unwrap();
            parts.fold(first, |a, b| a + b)
        };
        let mut set = GroupStateTraces::new(d, state.clone()).unwrap();
        let step = || {
            let made: Vec<[TtTensor; 1]> = (0..N)
                .map(|c| [native(&of(&x[c][0]).matmul(ws[c].clone()))])
                .collect();
            let parts: Vec<&[TtTensor]> = made.iter().map(|m| &m[..]).collect();
            let got = all_gather(&parts).unwrap();
            let new: Vec<Vec<TtTensor>> = (0..N)
                .map(|c| {
                    let parts: Vec<T> = got[c].iter().map(|p| of(&p[0])).collect();
                    vec![native(&(of(&state[c][0]).mul_scalar(0.5) + sum(&parts)))]
                })
                .collect();
            let outs: Vec<Vec<TtTensor>> = new
                .iter()
                .map(|n| vec![native(&of(&n[0]).mul_scalar(1.0))])
                .collect();
            (outs, new)
        };
        set.capture(0, &x, step).unwrap();
        // One card's state, from where the capture's passes left the cards'.
        let mut one = on(
            read(&state[0][0]).into_iter().map(f32::from_bits).collect(),
            [rows, width],
            &d[0],
        );
        let all: Vec<T> = (0..N).map(|c| w(c, &d[0])).collect();
        for (round, behind) in [None, Some(0), Some(1), Some(2), Some(3)]
            .into_iter()
            .enumerate()
        {
            let xs: Vec<Vec<f32>> = (0..N)
                .map(|c| values(100 + 10 * round as u64 + c as u64, rows * width))
                .collect();
            let made =
                (0..N).map(|c| on(xs[c].clone(), [rows, width], &d[0]).matmul(all[c].clone()));
            one = one.mul_scalar(0.5) + sum(&made.collect::<Vec<_>>());
            let want = read(&native(&one));
            let _long = behind.map(|c: usize| {
                let a = on(values(7, 64 * 1024), [64, 1024], &d[c]);
                native(&a.matmul(on(values(8, 1024 * 256), [1024, 256], &d[c])))
            });
            let inputs = xs.into_iter().map(|x| vec![InputPayload::F32(x)]);
            let run = set.get(0).unwrap().run(inputs).unwrap();
            assert_eq!(run.runs.len(), N);
            for (c, run) in run.runs.iter().enumerate() {
                let got = bits(run.outputs[0].as_f32().unwrap());
                assert_eq!(got, want, "round {round}, card {c}, behind {behind:?}");
            }
        }
    });
}

/// Each refusal of what a capture's step returned ends the capture on every card: the cards' state
/// is read back, which a capturing card refuses, and the same traces then capture a good step.
#[test]
fn a_refused_capture_leaves_no_card_capturing() {
    four(|d| {
        let shape = [32, 64];
        let zeros = |d: &TtDevice| native(&on(vec![0.0; 32 * 64], shape, d));
        let x: Vec<[TtTensor; 1]> = d.iter().map(|d| [zeros(d)]).collect();
        let state: Vec<Vec<TtTensor>> = d.iter().map(|d| vec![zeros(d)]).collect();
        let mut set = GroupStateTraces::new(d, state.clone()).unwrap();
        let plus = |t: &TtTensor, by: f32| native(&of(t).add_scalar(by));
        let each = |f: &dyn Fn(usize) -> TtTensor| -> Vec<Vec<TtTensor>> {
            (0..N).map(|c| vec![f(c)]).collect()
        };
        let on_the_host = |c: usize| {
            let data = TensorData::new(vec![0.0f32; 32 * 64], shape);
            T::from_data(data, &d[c]).into_primitive().tensor()
        };
        let good = || {
            (
                each(&|c| plus(&x[c][0], 1.0)),
                each(&|c| plus(&state[c][0], 2.0)),
            )
        };
        type Made = (Vec<Vec<TtTensor>>, Vec<Vec<TtTensor>>);
        let refused: [(&str, &dyn Fn() -> Made); 3] = [
            ("computed on the device", &|| (each(&on_the_host), good().1)),
            ("on their own card", &|| {
                (each(&|c| plus(&x[(c + 1) % N][0], 1.0)), good().1)
            }),
            // Another shape than the state's: the copy into it is refused.
            ("", &|| {
                (
                    good().0,
                    each(&|c| native(&of(&state[c][0]).slice([0..32, 0..32]).add_scalar(1.0))),
                )
            }),
        ];
        for (key, (why, step)) in refused.into_iter().enumerate() {
            let e = set.capture(key, &x, step).unwrap_err().to_string();
            assert!(e.contains(why), "{e}");
            assert!(!e.contains("capturing"), "{e}");
            for (c, s) in state.iter().enumerate() {
                assert_eq!(read(&s[0]).len(), 32 * 64, "card {c} after {why:?}");
            }
            assert!(set.get(key).is_none());
        }
        set.capture(9, &x, good).unwrap();
        let inputs = (0..N).map(|c| vec![InputPayload::F32(vec![c as f32; 32 * 64])]);
        let run = set.get(9).unwrap().run(inputs).unwrap();
        for (c, run) in run.runs.iter().enumerate() {
            let got = run.outputs[0].as_f32().unwrap();
            assert!(got.iter().all(|&v| v == c as f32 + 1.0), "card {c}");
        }
    });
}

#[test]
fn a_slot_replays_a_trace_a_card_on_those_that_have_one() {
    four(|d| {
        let shape = [32, 64];
        let traces: Vec<TracedInference> = (0..N)
            .map(|c| {
                let x = native(&on(vec![0.0; 32 * 64], shape, &d[c]));
                let f = || vec![native(&of(&x).mul_scalar(1.0 + c as f32))];
                TracedInference::capture(&[&x], f).unwrap().0
            })
            .collect();
        for on in [vec![0, 1, 2, 3], vec![1, 3], vec![2]] {
            let x = |c: usize| values(300 + c as u64, 32 * 64);
            let slots = (0..N).map(|c| {
                on.contains(&c).then(|| Slot {
                    trace: &traces[c],
                    inputs: vec![Some(InputPayload::F32(x(c)))],
                    outputs: &[0],
                })
            });
            let runs = run_slot(d, slots).unwrap();
            for (c, run) in runs.iter().enumerate() {
                assert_eq!(run.is_some(), on.contains(&c), "card {c} of {on:?}");
                let Some(run) = run else { continue };
                let want: Vec<f32> = x(c).iter().map(|x| x * (1.0 + c as f32)).collect();
                assert_eq!(
                    bits(run.outputs[0].as_f32().unwrap()),
                    bits(&want),
                    "card {c}"
                );
            }
        }
    });
}

/// A stage's step on `d`, two shards: each card's product, gathered and added in shard order into
/// its state, `state = state / 2 + sum`.
fn stage(d: &[TtDevice], seed: u64) -> GroupStateTraces<u8> {
    let shape = [32, 128];
    let zeros = |d: &TtDevice| native(&on(vec![0.0; 32 * 128], shape, d));
    let w = |i: usize| on(values(seed + i as u64, 128 * 128), [128, 128], &d[i]);
    let ws = [w(0), w(1)];
    let x: Vec<[TtTensor; 1]> = d.iter().map(|d| [zeros(d)]).collect();
    let state: Vec<Vec<TtTensor>> = d.iter().map(|d| vec![zeros(d)]).collect();
    let mut set = GroupStateTraces::new(d, state.clone()).unwrap();
    let step = || {
        let made = [0, 1].map(|i| [native(&of(&x[i][0]).matmul(ws[i].clone()))]);
        let got = all_gather(&[&made[0], &made[1]]).unwrap();
        let new = [0, 1].map(|i| {
            let sum = of(&got[i][0][0]) + of(&got[i][1][0]);
            vec![native(&(of(&state[i][0]).mul_scalar(0.5) + sum))]
        });
        let outs = new
            .each_ref()
            .map(|n| vec![native(&of(&n[0]).mul_scalar(1.0))]);
        (outs, new)
    };
    set.capture(0, &x, step).unwrap();
    set
}

#[test]
fn two_stages_of_two_shards_step_at_once_and_apart() {
    four(|d| {
        let layout = LayoutSpec::parse("cards=0,1,2,3;tp=2;pp=2").unwrap();
        let on_card = |c: &u16| d[*c as usize];
        let cards = [0, 1].map(|s| {
            layout
                .stage_cards(s)
                .iter()
                .map(on_card)
                .collect::<Vec<_>>()
        });
        let sets = [stage(&cards[0], 70), stage(&cards[1], 80)];
        let traces = sets.each_ref().map(|s| s.get(0).unwrap());
        // The same on one card, from where the captures' passes left each stage's state.
        let ws =
            [70, 80].map(|seed| [0, 1].map(|i| on(values(seed + i, 128 * 128), [128, 128], &d[0])));
        let mut one = sets.each_ref().map(|s| {
            let v = read(&s.state()[0][0]).into_iter().map(f32::from_bits);
            on(v.collect(), [32, 128], &d[0])
        });
        for (round, which) in [&[0, 1][..], &[1], &[0], &[0], &[1, 0], &[0, 1]]
            .into_iter()
            .enumerate()
        {
            let x = |s: usize| {
                [0, 1].map(|i| values(100 + 10 * round as u64 + 2 * s as u64 + i, 32 * 128))
            };
            let slots = which.iter().map(|&s| GroupSlot {
                trace: traces[s],
                inputs: x(s).map(|x| vec![Some(InputPayload::F32(x))]).to_vec(),
                outputs: vec![&[0]; 2],
            });
            let runs = run_groups(slots.collect()).unwrap();
            assert_eq!(runs.len(), which.len());
            for (&s, run) in which.iter().zip(&runs) {
                let [a, b] = x(s).map(|x| on(x, [32, 128], &d[0]));
                let sum = a.matmul(ws[s][0].clone()) + b.matmul(ws[s][1].clone());
                one[s] = one[s].clone().mul_scalar(0.5) + sum;
                let want = read(&native(&one[s]));
                for (i, run) in run.runs.iter().enumerate() {
                    let got = bits(run.outputs[0].as_f32().unwrap());
                    assert_eq!(got, want, "round {round}, stage {s}, shard {i}");
                }
            }
        }
        let slot = |s: usize| GroupSlot {
            trace: traces[s],
            inputs: vec![vec![None]; 2],
            outputs: vec![&[]; 2],
        };
        let e = run_groups(vec![slot(0), slot(0)]).unwrap_err().to_string();
        assert!(e.contains("each card once"), "{e}");
    });
}
