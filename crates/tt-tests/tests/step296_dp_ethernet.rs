//! Data-parallel training's all-reduce over the cards' Ethernet (`burn_tt::mesh_pair`,
//! `docs/guide/multi-card.md`): two Burn devices as the two cards of the
//! tensor-parallel lane's mesh, each card's gradient copied to the other as its stored tiles
//! (`Mesh::exchange`), folded on each card in rank order.
//!
//! On the simulator's `bh_x2` build (its two links, the gate tile a chip) and on cards 0 and 1;
//! E1 on NoC #1 (`Mesh::new_on`), the path the TP lane measured clean on silicon.
//!
//! What is claimed:
//! * **The exchange is a copy**: each card receives the other's tensor bit for bit.
//! * **The all-reduce is the host's fold, bit for bit** (the contract, K1), and the host-staged
//!   transport's bits: ragged shapes, a transposed view as a part, Sum and Mean; one hand-written
//!   op in the report.
//! * **Bucketed, the same**: every tensor of a card in one exchange (`Mesh::exchange_many`), and
//!   the all-reduce of several tensors at once (`all_reduce_many_with`), bit for bit.
//! * **A data-parallel step over Ethernet is the host-staged one**: a `Linear` trained three
//!   steps eager with each transport, and as one trace a card (`tt_mnist::dp::TracedDpMesh`: the
//!   forward and backward pass, the exchanges, one a gradient or bucketed, the fold and SGD in one
//!   replay), every loss and both replicas' final weights bit for bit.
//!
//! Negative controls: the two cards' parts differ, so a received tensor that was the card's own
//! would fail the copy check; rank 0 trained alone ends with other weights than the pair.

use burn::backend::Autodiff;
use burn::module::{Module, Param};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::Linear;
use burn::optim::{GradientsParams, Optimizer, SgdConfig};
use burn::tensor::backend::{Backend, TensorMetadata};
use burn::tensor::DType;
use burn::tensor::{ElementConversion, Int, Tensor, TensorData, TensorPrimitive};
use burn_tt::distributed::{all_reduce, all_reduce_many_with, all_reduce_with, ReduceOp};
use burn_tt::mesh_pair::{exchange, exchange_many, Ethernet};
use burn_tt::{InputPayload, TtBackend, TtDevice, TtTensor};
use tt_mnist::dp::{self, EthReducer, Exchange, TracedDpMesh, TtReducer};
use tt_tests::burn_device::{with_mesh_pair, Config};

type Ad = Autodiff<TtBackend>;

fn normals(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            let mag = 1e-3 * 30_000f32.powf(u);
            if (s >> 20) & 1 == 1 {
                -mag
            } else {
                mag
            }
        })
        .collect()
}

fn part(values: &[f32], shape: [usize; 2], device: &TtDevice) -> TtTensor {
    Tensor::<TtBackend, 2>::from_data(TensorData::new(values.to_vec(), shape), device)
        .to_device(device)
        .into_primitive()
        .tensor()
}

fn read(t: TtTensor) -> Vec<f32> {
    Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(t))
        .into_data()
        .to_vec::<f32>()
        .unwrap()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn host_fold(parts: &[Vec<f32>], op: ReduceOp) -> Vec<f32> {
    let scale = 1.0f32 / parts.len() as f32;
    (0..parts[0].len())
        .map(|i| {
            let s = parts[1..].iter().fold(parts[0][i], |acc, p| acc + p[i]);
            match op {
                ReduceOp::Sum => s,
                ReduceOp::Mean => s * scale,
            }
        })
        .collect()
}

const SHAPES: &[[usize; 2]] = &[[1, 10], [33, 70], [64, 128], [784, 128]];

#[test]
fn the_exchange_copies_each_cards_tensor_to_the_other() {
    with_mesh_pair(Config::default(), |d| {
        for (k, &shape) in SHAPES.iter().enumerate() {
            let n = shape[0] * shape[1];
            let (a, b) = (normals(n, 2 * k as u64), normals(n, 2 * k as u64 + 1));
            assert_ne!(bits(&a), bits(&b));
            let [on0, on1] = exchange([&part(&a, shape, &d[0]), &part(&b, shape, &d[1])])
                .unwrap_or_else(|e| panic!("{shape:?}: {e}"));
            assert!(on0.computed_on_device() && on1.computed_on_device());
            assert_eq!(
                bits(&read(on0)),
                bits(&b),
                "card 0 received card 1's {shape:?}"
            );
            assert_eq!(
                bits(&read(on1)),
                bits(&a),
                "card 1 received card 0's {shape:?}"
            );
        }
    });
}

/// BF16 tensors cross as they lie, beside an F32 one in the same exchange: the same bits, still
/// BF16. A model's activations cross at half F32's bytes.
#[test]
fn bf16_tensors_cross_as_they_lie() {
    with_mesh_pair(Config::default(), |d| {
        let rounded = |n: usize, seed: u64| -> Vec<f32> {
            let v = normals(n, seed).into_iter();
            v.map(|x| f32::from_bits(x.to_bits() & 0xffff_0000))
                .collect()
        };
        for (k, &shape) in SHAPES.iter().enumerate() {
            let n = shape[0] * shape[1];
            let half = [0, 1].map(|c| rounded(n, 200 + 2 * k as u64 + c));
            let wide = [0, 1].map(|c| normals(n, 300 + 2 * k as u64 + c));
            let on = |c: usize| {
                let data = TensorData::new(half[c].clone(), shape).convert_dtype(DType::BF16);
                let t = Tensor::<TtBackend, 2>::from_data(data, (&d[c], DType::BF16));
                [t.into_primitive().tensor(), part(&wide[c], shape, &d[c])]
            };
            let got = exchange_many([&on(0), &on(1)]).unwrap_or_else(|e| panic!("{shape:?}: {e}"));
            for (c, got) in got.into_iter().enumerate() {
                let [h, w]: [TtTensor; 2] = got.try_into().expect("two tensors");
                assert_eq!((h.dtype(), w.dtype()), (DType::BF16, DType::F32));
                assert!(h.computed_on_device());
                let h = Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(h));
                let h = h.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                assert_eq!(bits(&h), bits(&half[1 - c]), "card {c}, BF16 {shape:?}");
                assert_eq!(
                    bits(&read(w)),
                    bits(&wide[1 - c]),
                    "card {c}, F32 {shape:?}"
                );
                assert_ne!(bits(&h), bits(&half[c]), "its own came back");
            }
        }
    });
}

/// Bucketed: every shape of [`SHAPES`] from each card in one exchange (`Mesh::exchange_many`),
/// each received tensor the other card's, in order.
#[test]
fn one_exchange_copies_every_tensor_of_each_card() {
    with_mesh_pair(Config::default(), |d| {
        let values: Vec<[Vec<f32>; 2]> = SHAPES
            .iter()
            .enumerate()
            .map(|(k, s)| {
                let n = s[0] * s[1];
                [
                    normals(n, 100 + 2 * k as u64),
                    normals(n, 101 + 2 * k as u64),
                ]
            })
            .collect();
        let on = |c: usize| -> Vec<TtTensor> {
            SHAPES
                .iter()
                .zip(&values)
                .map(|(&s, v)| part(&v[c], s, &d[c]))
                .collect()
        };
        let [got0, got1] = exchange_many([&on(0), &on(1)]).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((got0.len(), got1.len()), (SHAPES.len(), SHAPES.len()));
        for (k, (a, b)) in got0.into_iter().zip(got1).enumerate() {
            assert_eq!(
                bits(&read(a)),
                bits(&values[k][1]),
                "card 0 got card 1's {:?}",
                SHAPES[k]
            );
            assert_eq!(
                bits(&read(b)),
                bits(&values[k][0]),
                "card 1 got card 0's {:?}",
                SHAPES[k]
            );
        }
    });
}

#[test]
fn the_ethernet_all_reduce_is_the_host_fold() {
    with_mesh_pair(Config::default(), |d| {
        for (k, &shape) in SHAPES.iter().enumerate() {
            let n = shape[0] * shape[1];
            let values = [normals(n, 40 + k as u64), normals(n, 50 + k as u64)];
            for op in [ReduceOp::Sum, ReduceOp::Mean] {
                let parts = || {
                    vec![
                        part(&values[0], shape, &d[0]),
                        part(&values[1], shape, &d[1]),
                    ]
                };
                let (out, report) =
                    burn_tt::with_report(|| all_reduce_with(&Ethernet, parts(), op).unwrap());
                for s in &report.0 {
                    assert!(s.hand_written, "{} is not hand-written:\n{report}", s.op);
                }
                let want = host_fold(&values, op);
                let staged: Vec<Vec<u32>> = all_reduce(parts(), op)
                    .unwrap()
                    .into_iter()
                    .map(|t| bits(&read(t)))
                    .collect();
                for (r, t) in out.into_iter().enumerate() {
                    let got = bits(&read(t));
                    assert_eq!(got, bits(&want), "{op:?} of {shape:?}, rank {r}");
                    assert_eq!(got, staged[r], "{op:?} of {shape:?}, rank {r}: host-staged");
                }
            }
        }
        // Bucketed: every shape's all-reduce in one exchange, each the host fold.
        let values: Vec<[Vec<f32>; 2]> = SHAPES
            .iter()
            .enumerate()
            .map(|(k, s)| {
                let n = s[0] * s[1];
                [normals(n, 60 + k as u64), normals(n, 70 + k as u64)]
            })
            .collect();
        let groups: Vec<Vec<TtTensor>> = SHAPES
            .iter()
            .zip(&values)
            .map(|(&s, v)| vec![part(&v[0], s, &d[0]), part(&v[1], s, &d[1])])
            .collect();
        let (out, report) = burn_tt::with_report(|| {
            all_reduce_many_with(&Ethernet, groups, ReduceOp::Mean).unwrap()
        });
        for s in &report.0 {
            assert!(s.hand_written, "{} is not hand-written:\n{report}", s.op);
        }
        for (k, ranks) in out.into_iter().enumerate() {
            let want = bits(&host_fold(&values[k], ReduceOp::Mean));
            for (r, t) in ranks.into_iter().enumerate() {
                assert_eq!(bits(&read(t)), want, "bucketed {:?}, rank {r}", SHAPES[k]);
            }
        }

        // A transposed view as card 0's part: copied plain first.
        let (r, c) = (40, 96);
        let a = normals(r * c, 7);
        let b = normals(r * c, 8);
        let at = Tensor::<TtBackend, 2>::from_data(TensorData::new(a.clone(), [r, c]), &d[0])
            .to_device(&d[0])
            .transpose();
        let bt = Tensor::<TtBackend, 2>::from_data(TensorData::new(b.clone(), [r, c]), &d[1])
            .to_device(&d[1])
            .transpose();
        let want_t: Vec<f32> = {
            let s = host_fold(&[a, b], ReduceOp::Sum);
            (0..c)
                .flat_map(|j| (0..r).map(move |i| (i, j)))
                .map(|(i, j)| s[i * c + j])
                .collect()
        };
        let out = all_reduce_with(
            &Ethernet,
            vec![at.into_primitive().tensor(), bt.into_primitive().tensor()],
            ReduceOp::Sum,
        )
        .unwrap();
        for t in out {
            assert_eq!(bits(&read(t)), bits(&want_t), "transposed parts");
        }
    });
}

const ROWS: usize = 32;
const D_IN: usize = 64;
const D_OUT: usize = 16;
const STEPS: usize = 3;
const LR: f64 = 0.25;

#[derive(Module, Debug)]
struct Lin<B: Backend> {
    l: Linear<B>,
}

fn unit(s: &mut u64) -> f32 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 33) as f64 / (1u64 << 30) as f64 - 1.0) as f32
}

fn model(device: &TtDevice) -> Lin<Ad> {
    let mut s = 0x5eed;
    let w: Vec<f32> = (0..D_IN * D_OUT).map(|_| unit(&mut s) * 0.125).collect();
    let b: Vec<f32> = (0..D_OUT).map(|_| unit(&mut s) * 0.125).collect();
    Lin {
        l: Linear {
            weight: Param::from_tensor(Tensor::from_data(
                TensorData::new(w, [D_IN, D_OUT]),
                device,
            )),
            bias: Some(Param::from_tensor(Tensor::from_data(
                TensorData::new(b, [D_OUT]),
                device,
            ))),
        },
    }
}

fn batch(step: usize, r: usize) -> (Vec<f32>, Vec<i32>) {
    let mut s = (step * 7 + r * 13 + 1) as u64;
    let x = (0..ROWS * D_IN).map(|_| unit(&mut s)).collect();
    let y = (0..ROWS)
        .map(|i| ((i * 5 + step * 3 + r) % D_OUT) as i32)
        .collect();
    (x, y)
}

fn loss_of(m: &Lin<Ad>, x: Tensor<Ad, 2>, y: Tensor<Ad, 1, Int>) -> Tensor<Ad, 1> {
    CrossEntropyLossConfig::new()
        .init(&x.device())
        .forward(m.l.forward(x), y)
}

fn tensors(step: usize, r: usize, device: &TtDevice) -> (Tensor<Ad, 2>, Tensor<Ad, 1, Int>) {
    let (x, y) = batch(step, r);
    (
        Tensor::from_data(TensorData::new(x, [ROWS, D_IN]), device),
        Tensor::from_data(TensorData::new(y, [ROWS]), device),
    )
}

/// From the card: a parameter a trace writes in place keeps its stale initial host copy.
fn weights(m: &Lin<Ad>) -> Vec<u32> {
    let read = |t: Tensor<Ad, 1>| t.inner().into_primitive().tensor().download_device();
    let mut v: Vec<u32> = Vec::new();
    for t in [
        read(m.l.weight.val().flatten(0, 1)),
        read(m.l.bias.as_ref().unwrap().val()),
    ] {
        v.extend(t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits));
    }
    v
}

/// Eager data-parallel training with `reducer`: each step's losses (rank order) and the
/// replicas' final weights.
fn eager<R: dp::Reducer<TtBackend>>(
    d: [TtDevice; 2],
    reducer: &R,
) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let mut replicas = dp::replicate(model(&d[0]), &d);
    let mut optims = vec![SgdConfig::new().init(), SgdConfig::new().init()];
    let mut losses = Vec::new();
    for step in 0..STEPS {
        let (next, l) = dp::step(
            replicas,
            &mut optims,
            LR,
            reducer,
            ReduceOp::Mean,
            |m, r| {
                let (x, y) = tensors(step, r, &d[r]);
                loss_of(m, x, y)
            },
        );
        replicas = next;
        losses.push(
            l.into_iter()
                .map(|l| l.into_scalar().elem::<f32>().to_bits())
                .collect(),
        );
    }
    (losses, replicas.iter().map(weights).collect())
}

#[test]
fn a_data_parallel_step_over_ethernet_is_the_host_staged_one() {
    with_mesh_pair(Config::default(), |d| {
        let (staged_losses, staged_weights) = eager(d, &TtReducer);
        assert_eq!(
            staged_weights[0], staged_weights[1],
            "host-staged replicas diverged"
        );

        let (eth_losses, eth_weights) = eager(d, &EthReducer);
        assert_eq!(eth_losses, staged_losses, "eager over Ethernet: losses");
        assert_eq!(eth_weights, staged_weights, "eager over Ethernet: weights");

        // One trace a card, the gradients exchanged one at a time and bucketed: step 0
        // captured, the rest replayed.
        for exchange in [Exchange::PerGradient, Exchange::Bucketed] {
            let replicas = dp::replicate(model(&d[0]), &d);
            let mut optims = vec![SgdConfig::new().init(), SgdConfig::new().init()];
            let inputs: Vec<Vec<TtTensor>> = d
                .iter()
                .enumerate()
                .map(|(r, dev)| {
                    let (x, y) = tensors(0, r, dev);
                    let x = tt_mnist::trace::primitive_float(x);
                    let y = tt_mnist::trace::primitive_int(y);
                    x.ensure_resident();
                    y.ensure_resident();
                    vec![x, y]
                })
                .collect();
            let (traced, first) = TracedDpMesh::capture_with(
                d,
                replicas,
                &mut optims,
                LR,
                &inputs,
                |m, ins| {
                    let x = Tensor::<Ad, 2>::from_inner(Tensor::from_primitive(
                        TensorPrimitive::Float(ins[0].clone()),
                    ));
                    let y =
                        Tensor::<Ad, 1, Int>::from_inner(Tensor::from_primitive(ins[1].clone()));
                    loss_of(m, x, y)
                },
                exchange,
            )
            .unwrap_or_else(|e| panic!("capturing the step over Ethernet ({exchange:?}): {e}"));
            let mut traced_losses = vec![first.iter().map(|l| l.to_bits()).collect::<Vec<_>>()];
            for step in 1..STEPS {
                let batches = (0..2)
                    .map(|r| {
                        let (x, y) = batch(step, r);
                        vec![
                            InputPayload::F32(x),
                            InputPayload::Bits(y.into_iter().map(|v| v as u32).collect()),
                        ]
                    })
                    .collect();
                let t = traced
                    .step(batches)
                    .unwrap_or_else(|e| panic!("replaying step {step} ({exchange:?}): {e}"));
                traced_losses.push(t.losses.iter().map(|l| l.to_bits()).collect());
            }
            let traced_weights: Vec<Vec<u32>> = traced.replicas.iter().map(weights).collect();
            assert_eq!(
                traced_losses, staged_losses,
                "one trace a card ({exchange:?}): losses"
            );
            assert_eq!(
                traced_weights, staged_weights,
                "one trace a card ({exchange:?}): weights"
            );
        }

        // Negative control: rank 0 alone, on its own shards.
        let alone = {
            let mut m = model(&d[0]);
            let mut o = SgdConfig::new().init();
            for step in 0..STEPS {
                let (x, y) = tensors(step, 0, &d[0]);
                let g = GradientsParams::from_grads(loss_of(&m, x, y).backward(), &m);
                m = o.step(LR, m, g);
            }
            weights(&m)
        };
        assert_ne!(
            alone, staged_weights[0],
            "the peer's gradients must change the weights"
        );
    });
}

/// A capture whose step panics inside it (an op or an exchange failing mid-capture, as the
/// profile firmware's exchange did on silicon, run of 2026-11-29) leaves neither card capturing:
/// both cards then read a tensor back, and a new capture opens and replays.
#[test]
fn a_capture_that_panics_leaves_neither_card_capturing() {
    use burn_tt::mesh_pair::PairTrace;
    with_mesh_pair(Config::default(), |d| {
        let ins: [Vec<TtTensor>; 2] = [0, 1].map(|c| {
            let t = part(&normals(64, 200 + c as u64), [2, 32], &d[c]);
            t.ensure_resident();
            vec![t]
        });
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            PairTrace::capture(d, [&ins[0], &ins[1]], || -> ([Vec<TtTensor>; 2], _) {
                let _ = exchange([&ins[0][0], &ins[1][0]]).unwrap();
                panic!("a step failing inside its capture");
            })
        }));
        assert!(failed.is_err(), "the step panicked");
        // Reads are refused while a session captures: these would fail if a card still did.
        for (c, t) in ins.iter().enumerate() {
            assert_eq!(
                read(t[0].clone()).len(),
                64,
                "card {c} reads back after the panic"
            );
        }
        let (trace, _) = PairTrace::capture(d, [&ins[0], &ins[1]], || {
            let [a, b] = exchange([&ins[0][0], &ins[1][0]]).unwrap();
            ([vec![a], vec![b]], Vec::new())
        })
        .unwrap_or_else(|e| panic!("a capture after the panicked one: {e}"));
        let x = [normals(64, 300), normals(64, 301)];
        let run = trace
            .run([
                vec![InputPayload::F32(x[0].clone())],
                vec![InputPayload::F32(x[1].clone())],
            ])
            .unwrap();
        let got = |c: usize| run.runs[c].outputs[0].as_f32().unwrap().to_vec();
        assert_eq!(bits(&got(0)), bits(&x[1]), "card 0 replayed card 1's input");
        assert_eq!(bits(&got(1)), bits(&x[0]), "card 1 replayed card 0's input");
    });
}

/// The exchange's barriers survive a replay (`tt_kernels::barriers`, fixed in `tp-mesh`'s
/// `ed52c4b`): at twelve tiles a card, with gradients that span them, the traced step's replays
/// equal the eager host-staged steps bit for bit, with neither card held back, card 0 held back
/// and card 1 held back (a product queued on it before the replay). Before the fix a replay could
/// ring the sender before every unit had written the gradient, and fold the peer's gradient before
/// it arrived; the capture's own run kept every barrier, so only replays were wrong.
///
/// No negative control here: with the exchange's words analysed as unit-local again
/// (`barriers::probe_mesh_words_local`) this step still matched (ttsim, 2026-11-29). Its fold
/// reads the card's own gradient as well as the received one, and that dependency on the
/// gradient's producer keeps the barrier after the exchange whatever the exchange's words are
/// classified as. The mechanism gate below, whose consumer reads only the received tensor, is the
/// one that sees the bug.
#[test]
fn traced_dp_keeps_its_barriers_at_twelve_tiles_with_a_card_behind() {
    const W_IN: usize = 256;
    const W_OUT: usize = 384;
    const ROUNDS: usize = 4;
    let wide = |device: &TtDevice| -> Lin<Ad> {
        let mut s = 0xbeef;
        let w: Vec<f32> = (0..W_IN * W_OUT).map(|_| unit(&mut s) * 0.0625).collect();
        let b: Vec<f32> = (0..W_OUT).map(|_| unit(&mut s) * 0.0625).collect();
        Lin {
            l: Linear {
                weight: Param::from_tensor(Tensor::from_data(
                    TensorData::new(w, [W_IN, W_OUT]),
                    device,
                )),
                bias: Some(Param::from_tensor(Tensor::from_data(
                    TensorData::new(b, [W_OUT]),
                    device,
                ))),
            },
        }
    };
    let rows = |step: usize, r: usize| -> (Vec<f32>, Vec<i32>) {
        let mut s = (step * 11 + r * 17 + 3) as u64;
        let x = (0..ROWS * W_IN).map(|_| unit(&mut s)).collect();
        let y = (0..ROWS)
            .map(|i| ((i * 7 + step * 5 + r) % W_OUT) as i32)
            .collect();
        (x, y)
    };
    let batch_t = |step: usize, r: usize, dev: &TtDevice| {
        let (x, y) = rows(step, r);
        (
            Tensor::<Ad, 2>::from_data(TensorData::new(x, [ROWS, W_IN]), dev),
            Tensor::<Ad, 1, Int>::from_data(TensorData::new(y, [ROWS]), dev),
        )
    };
    // Eager, host-staged: the reference, every round's losses on both ranks.
    let eager = |d: [TtDevice; 2]| -> Vec<Vec<u32>> {
        let mut replicas = dp::replicate(wide(&d[0]), &d);
        let mut optims = vec![SgdConfig::new().init(), SgdConfig::new().init()];
        let mut losses = Vec::new();
        for step in 0..=ROUNDS {
            let (next, l) = dp::step(
                replicas,
                &mut optims,
                LR,
                &TtReducer,
                ReduceOp::Mean,
                |m, r| {
                    let (x, y) = batch_t(step, r, &d[r]);
                    loss_of(m, x, y)
                },
            );
            replicas = next;
            losses.push(
                l.into_iter()
                    .map(|l| l.into_scalar().elem::<f32>().to_bits())
                    .collect(),
            );
        }
        losses
    };
    // Traced over Ethernet, `lag` naming a card held back before each replay.
    let traced = |d: [TtDevice; 2], lag: Option<usize>| -> Vec<Vec<u32>> {
        let replicas = dp::replicate(wide(&d[0]), &d);
        let mut optims = vec![SgdConfig::new().init(), SgdConfig::new().init()];
        let inputs: Vec<Vec<TtTensor>> = d
            .iter()
            .enumerate()
            .map(|(r, dev)| {
                let (x, y) = batch_t(0, r, dev);
                let x = tt_mnist::trace::primitive_float(x);
                let y = tt_mnist::trace::primitive_int(y);
                x.ensure_resident();
                y.ensure_resident();
                vec![x, y]
            })
            .collect();
        let (t, first) = TracedDpMesh::capture(d, replicas, &mut optims, LR, &inputs, |m, ins| {
            let x = Tensor::<Ad, 2>::from_inner(Tensor::from_primitive(TensorPrimitive::Float(
                ins[0].clone(),
            )));
            let y = Tensor::<Ad, 1, Int>::from_inner(Tensor::from_primitive(ins[1].clone()));
            loss_of(m, x, y)
        })
        .unwrap_or_else(|e| panic!("capturing at twelve tiles: {e}"));
        let mut losses = vec![first.iter().map(|l| l.to_bits()).collect::<Vec<_>>()];
        for step in 1..=ROUNDS {
            // A product queued on the lagging card, unsynced: its trace starts behind the other's.
            let held = lag.map(|c| {
                let a = Tensor::<TtBackend, 2>::from_data(
                    TensorData::new(normals(64 * 1024, 7), [64, 1024]),
                    &d[c],
                );
                let b = Tensor::<TtBackend, 2>::from_data(
                    TensorData::new(normals(1024 * 256, 8), [1024, 256]),
                    &d[c],
                );
                a.matmul(b)
            });
            let batches = (0..2)
                .map(|r| {
                    let (x, y) = rows(step, r);
                    vec![
                        InputPayload::F32(x),
                        InputPayload::Bits(y.into_iter().map(|v| v as u32).collect()),
                    ]
                })
                .collect();
            let s = t
                .step(batches)
                .unwrap_or_else(|e| panic!("replay {step}, lag {lag:?}: {e}"));
            drop(held);
            losses.push(s.losses.iter().map(|l| l.to_bits()).collect());
        }
        losses
    };
    let twelve = Config {
        tiles: Some(burn_tt::TileChoice::Count(12)),
        ..Config::default()
    };
    for lag in [None, Some(0), Some(1)] {
        with_mesh_pair(twelve, |d| {
            let want = eager(d);
            assert_eq!(traced(d, lag), want, "traced at twelve tiles, lag {lag:?}");
        });
    }
}

/// The pair trace's exchange keeps its barriers (`tt_kernels::barriers`, `tp-mesh`'s `ed52c4b`) at
/// twelve tiles a card: a product over the twelve units, its result exchanged, and a consumer that
/// reads only the received tensor, captured as one trace a card through burn-tt
/// (`mesh_pair::PairTrace`), replayed with new inputs and either card held back. Each card's
/// consumer reads the other card's product bit for bit (the same product run eagerly there).
///
/// **Negative control** (simulator only): with the exchange's words analysed as unit-local again
/// (`barriers::probe_mesh_words_local`) and its declared tensors not checked against its moves
/// (`barriers::probe_ignore_declared`), a replay reads a stale or partial product (ttsim,
/// 2026-11-29: round 1, neither card held back, card 0's read wrong). Either rule alone keeps the
/// barriers (`barriers`' unit test `a_mesh_exchange_keeps_the_barriers_on_both_sides`).
#[test]
fn a_pair_trace_keeps_the_exchange_barriers_at_twelve_tiles() {
    use burn_tt::mesh_pair::PairTrace;
    const M: usize = 32;
    const K: usize = 1024;
    const N: usize = 1024;
    const ROUNDS: u64 = 3;
    let twelve = Config {
        tiles: Some(burn_tt::TileChoice::Count(12)),
        ..Config::default()
    };
    let t2 = |v: Vec<f32>, shape: [usize; 2], dev: &TtDevice| -> Tensor<TtBackend, 2> {
        Tensor::<TtBackend, 2>::from_data(TensorData::new(v, shape), dev).to_device(dev)
    };
    let run = |d: [TtDevice; 2], lag: Option<usize>| {
        let w: [Tensor<TtBackend, 2>; 2] =
            [0, 1].map(|c| t2(normals(K * N, 500 + c as u64), [K, N], &d[c]));
        let x: [TtTensor; 2] = [0, 1].map(|c| {
            let t = t2(normals(M * K, 600 + c as u64), [M, K], &d[c])
                .into_primitive()
                .tensor();
            t.ensure_resident();
            t
        });
        let as_t = |t: &TtTensor| {
            Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(t.clone()))
        };
        let (trace, _) = PairTrace::capture(d, [&x[0..1], &x[1..2]], || {
            let g: Vec<TtTensor> = (0..2)
                .map(|c| as_t(&x[c]).matmul(w[c].clone()).into_primitive().tensor())
                .collect();
            let [r0, r1] = exchange([&g[0], &g[1]]).unwrap();
            let out = [r0, r1].map(|r| as_t(&r).mul_scalar(1.0).into_primitive().tensor());
            let [o0, o1] = out;
            ([vec![o0], vec![o1]], Vec::new())
        })
        .unwrap_or_else(|e| panic!("capturing at twelve tiles: {e}"));
        for round in 1..=ROUNDS {
            let xs: [Vec<f32>; 2] = [0, 1].map(|c| normals(M * K, 700 + 10 * round + c as u64));
            // Each card's product run eagerly there: what the other card must read.
            let want: Vec<Vec<u32>> = (0..2)
                .map(|c| {
                    bits(
                        &t2(xs[c].clone(), [M, K], &d[c])
                            .matmul(w[c].clone())
                            .into_data()
                            .to_vec::<f32>()
                            .unwrap(),
                    )
                })
                .collect();
            let held = lag.map(|c| {
                t2(normals(64 * 1024, 7), [64, 1024], &d[c]).matmul(t2(
                    normals(1024 * 256, 8),
                    [1024, 256],
                    &d[c],
                ))
            });
            let r = trace
                .run([
                    vec![InputPayload::F32(xs[0].clone())],
                    vec![InputPayload::F32(xs[1].clone())],
                ])
                .unwrap_or_else(|e| panic!("replay {round}, lag {lag:?}: {e}"));
            drop(held);
            for c in 0..2 {
                let got = bits(r.runs[c].outputs[0].as_f32().unwrap());
                assert_eq!(
                    got,
                    want[1 - c],
                    "round {round}, lag {lag:?}: card {c} read card {}'s product",
                    1 - c
                );
            }
        }
    };
    for lag in [None, Some(0), Some(1)] {
        with_mesh_pair(twelve, |d| run(d, lag));
    }
    // The negative control replays a trace known to read too early: on the simulator only.
    if cfg!(feature = "silicon") {
        return;
    }
    let unordered = std::panic::catch_unwind(|| {
        with_mesh_pair(twelve, |d| {
            tt_kernels::barriers::probe_mesh_words_local(true);
            tt_kernels::barriers::probe_ignore_declared(true);
            for lag in [None, Some(0), Some(1)] {
                run(d, lag);
            }
        })
    });
    assert!(
        unordered.is_err(),
        "the exchange's barriers pruned, and every replay still matched: the gate cannot see it"
    );
}
