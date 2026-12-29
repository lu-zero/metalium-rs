//! `--data-parallel`: a replica on each card, op by op or traced, beside the same steps on burn-flex.

use std::time::{Duration, Instant};

use burn::backend::Autodiff;
use burn::module::AutodiffModule;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::SgdConfig;
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{ElementConversion, FloatDType, Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::{detach, Topology, TtBackend, TtConfig, TtDevice};

use crate::cli::Args;
use crate::dataset::{labels, resident_batch, resident_set, rows_from, Split};
use crate::model::{Classifier, Init};
use crate::print_calls;
use crate::train::Run;
use crate::{BATCH, LR, PIXELS};

/// Data-parallel training (`tt_mnist::dp`): a replica on each of `devices`, rank `r` training
/// images `[from + r * BATCH, from + (r + 1) * BATCH)` of each step's `devices.len() * BATCH`,
/// the gradients averaged across the ranks in rank order by `reducer`, then each replica's SGD
/// step. The losses reported are rank 0's; accuracy is rank 0's replica's (all replicas hold the
/// same bits).
#[allow(clippy::too_many_arguments)]
fn train_dp<B: AutodiffBackend, R: tt_mnist::dp::Reducer<B::InnerBackend>>(
    train: &Split,
    test: &Split,
    init: &Init,
    epochs: usize,
    max_steps: usize,
    devices: &[B::Device],
    reducer: &R,
    report: impl Fn(usize, f32),
) -> Run {
    use tt_mnist::dp;
    let n = devices.len();
    let t0 = Instant::now();
    let replicas = dp::replicate(Classifier::<B>::new(init, &devices[0]), devices);
    let mut optims: Vec<_> = devices.iter().map(|_| SgdConfig::new().init()).collect();
    let loss_fns: Vec<_> = devices
        .iter()
        .map(|d| CrossEntropyLossConfig::new().init(d))
        .collect();
    let per_step = n * BATCH;
    let samples = train.n - train.n % per_step;
    // Each card holds the training images once; each batch is a view of them.
    let images: Vec<Tensor<B, 2>> = devices
        .iter()
        .map(|d| {
            Tensor::from_data(
                TensorData::new(train.images[..samples * PIXELS].to_vec(), [samples, PIXELS]),
                (d, init.dtype),
            )
            .to_device(d)
        })
        .collect();
    let preload = t0.elapsed();
    let calls = burn_tt::device_time();

    let t0 = Instant::now();
    let mut first = Duration::ZERO;
    let mut losses = Vec::new();
    let mut step = 0;
    let mut replicas = replicas;
    'epochs: for _ in 0..epochs {
        for from in (0..samples).step_by(per_step) {
            if step == max_steps {
                break 'epochs;
            }
            let (next, rank_losses) = dp::step(
                replicas,
                &mut optims,
                LR,
                reducer,
                burn_tt::distributed::ReduceOp::Mean,
                |m, r| {
                    let at = from + r * BATCH;
                    let x = images[r].clone().slice([at..at + BATCH, 0..PIXELS]);
                    let y = labels::<B>(train, at, BATCH, &devices[r]);
                    loss_fns[r].forward(m.forward(x).cast(FloatDType::F32), y)
                },
            );
            replicas = next;
            if step % 100 == 0 {
                let l = rank_losses[0].clone().into_scalar().elem::<f32>();
                report(step, l);
                losses.push((step, l));
            }
            if step == 0 {
                first = t0.elapsed();
            }
            step += 1;
        }
    }
    let train_time = t0.elapsed();

    let model = replicas.swap_remove(0).valid();
    let device = &devices[0];
    let mut right = 0usize;
    let eval_batch = if init.cnn.is_some() { BATCH } else { 1000 };
    for from in (0..test.n).step_by(eval_batch) {
        let m = eval_batch.min(test.n - from);
        let x = Tensor::<B::InnerBackend, 2>::from_data(
            TensorData::new(
                test.images[from * PIXELS..(from + m) * PIXELS].to_vec(),
                [m, PIXELS],
            ),
            (device, init.dtype),
        );
        let pred = model
            .forward(x)
            .argmax(1)
            .reshape([m])
            .into_data()
            .convert::<i32>()
            .to_vec::<i32>()
            .expect("predictions");
        right += pred
            .iter()
            .zip(&test.labels[from..from + m])
            .filter(|(p, l)| **p == i32::from(**l))
            .count();
    }
    Run {
        calls,
        losses,
        accuracy: right as f64 / test.n as f64,
        preload,
        train: train_time,
        first,
        steps: step,
    }
}

/// [`train_dp`] as `tt_mnist::dp::TracedDp`: step 0 captured on every card, the steps after it
/// replayed, each card's batch written into its forward and backward trace and the peers'
/// gradients into its update trace. With `ethernet`, `tt_mnist::dp::TracedDpMesh` instead: one
/// trace a card, the gradients exchanged over the cards' Ethernet inside it.
#[allow(clippy::too_many_arguments)]
fn train_dp_traced(
    train: &Split,
    test: &Split,
    init: &Init,
    epochs: usize,
    max_steps: usize,
    devices: &[TtDevice],
    ethernet: bool,
    resident: bool,
    report: impl Fn(usize, f32),
) -> Run {
    use burn_tt::InputPayload;
    use tt_mnist::dp::{self, TracedDp, TracedDpMesh};
    use tt_mnist::trace::{primitive_float, primitive_int};
    type Ad = Autodiff<TtBackend>;
    let n = devices.len();
    let t0 = Instant::now();
    let replicas = dp::replicate(Classifier::<Ad>::new(init, &devices[0]), devices);
    let mut optims: Vec<_> = devices.iter().map(|_| SgdConfig::new().init()).collect();
    let per_step = n * BATCH;
    let samples = train.n - train.n % per_step;
    let batch = |from: usize, r: usize| {
        let at = from + r * BATCH;
        (
            train.images[at * PIXELS..(at + BATCH) * PIXELS].to_vec(),
            train.labels[at..at + BATCH]
                .iter()
                .map(|&l| i32::from(l))
                .collect::<Vec<i32>>(),
        )
    };
    let sets: Vec<burn_tt::resident::ResidentSet> = match resident {
        true => devices
            .iter()
            .map(|d| resident_set(train, samples, d))
            .collect(),
        false => Vec::new(),
    };
    let inputs: Vec<Vec<burn_tt::TtTensor>> = devices
        .iter()
        .enumerate()
        .map(|(r, d)| {
            if resident {
                let idx = sets[r]
                    .indices(&rows_from(r * BATCH))
                    .expect("rows of the set")
                    .into_primitive();
                return vec![idx];
            }
            let (x, y) = batch(0, r);
            let x = primitive_float(Tensor::<Ad, 2>::from_data(
                TensorData::new(x, [BATCH, PIXELS]),
                d,
            ));
            let y = primitive_int(Tensor::<Ad, 1, Int>::from_data(
                TensorData::new(y, [BATCH]),
                d,
            ));
            x.ensure_resident();
            y.ensure_resident();
            vec![x, y]
        })
        .collect();
    let loss_fns: Vec<_> = devices
        .iter()
        .map(|d| CrossEntropyLossConfig::new().init(d))
        .collect();
    let preload = t0.elapsed();
    let calls = burn_tt::device_time();

    let t0 = Instant::now();
    let loss = |m: &Classifier<Ad>, ins: &[burn_tt::TtTensor]| {
        // The last input is an int tensor on the rank's card: its labels, or its indices.
        let device =
            Tensor::<Ad, 1, Int>::from_inner(Tensor::from_primitive(ins[ins.len() - 1].clone()))
                .device();
        let r = devices
            .iter()
            .position(|d| *d == device)
            .expect("a rank's device");
        let (x, y) = if resident {
            resident_batch(&sets[r], &ins[0])
        } else {
            (
                Tensor::<Ad, 2>::from_inner(Tensor::from_primitive(
                    burn::tensor::TensorPrimitive::Float(ins[0].clone()),
                )),
                Tensor::<Ad, 1, Int>::from_inner(Tensor::from_primitive(ins[1].clone())),
            )
        };
        loss_fns[r].forward(m.forward(x.cast(init.dtype)).cast(FloatDType::F32), y)
    };
    /// Two traces a card, the all-reduce host-staged between them; or one, over Ethernet.
    enum Traced<M> {
        Two(TracedDp<M>),
        One(TracedDpMesh<M>),
    }
    let (traced, first_losses) = if ethernet {
        let pair = [devices[0], devices[1]];
        TracedDpMesh::capture(pair, replicas, &mut optims, LR, &inputs, loss)
            .map(|(t, l)| (Traced::One(t), l))
    } else {
        TracedDp::capture(replicas, &mut optims, LR, &inputs, loss)
            .map(|(t, l)| (Traced::Two(t), l))
    }
    .unwrap_or_else(|e| panic!("capturing the data-parallel step: {e}"));
    let first = t0.elapsed();
    report(0, first_losses[0]);
    let mut losses = vec![(0, first_losses[0])];
    let mut step = 1;
    let mut breakdown = tt_mnist::dp::DpBreakdown::default();
    'epochs: for _ in 0..epochs {
        for from in (0..samples).step_by(per_step) {
            if step >= max_steps {
                break 'epochs;
            }
            if step == 1 && from == 0 {
                continue;
            }
            let batches = (0..n)
                .map(|r| {
                    if resident {
                        return vec![InputPayload::Bits(rows_from(from + r * BATCH))];
                    }
                    let (x, y) = batch(from, r);
                    vec![
                        InputPayload::F32(x),
                        InputPayload::Bits(y.into_iter().map(|v| v as u32).collect()),
                    ]
                })
                .collect();
            let started = Instant::now();
            let t = match &traced {
                Traced::Two(t) => t.step(batches),
                Traced::One(t) => t.step(batches),
            }
            .unwrap_or_else(|e| panic!("replaying data-parallel step {step}: {e}"));
            breakdown.add(&t, started.elapsed());
            if step % 100 == 0 || step + 1 == max_steps {
                report(step, t.losses[0]);
                losses.push((step, t.losses[0]));
            }
            step += 1;
        }
    }
    let train_time = t0.elapsed();
    println!("{breakdown}");

    let model = match &traced {
        Traced::Two(t) => t.replicas[0].clone(),
        Traced::One(t) => t.replicas[0].clone(),
    }
    .valid();
    let device = &devices[0];
    let mut right = 0usize;
    let eval_batch = if init.cnn.is_some() { BATCH } else { 1000 };
    for from in (0..test.n).step_by(eval_batch) {
        let m = eval_batch.min(test.n - from);
        let x = Tensor::<TtBackend, 2>::from_data(
            TensorData::new(
                test.images[from * PIXELS..(from + m) * PIXELS].to_vec(),
                [m, PIXELS],
            ),
            (device, init.dtype),
        );
        let pred = model
            .forward(x)
            .argmax(1)
            .reshape([m])
            .into_data()
            .convert::<i32>()
            .to_vec::<i32>()
            .expect("predictions");
        right += pred
            .iter()
            .zip(&test.labels[from..from + m])
            .filter(|(p, l)| **p == i32::from(**l))
            .count();
    }
    Run {
        calls,
        losses,
        accuracy: right as f64 / test.n as f64,
        preload,
        train: train_time,
        first,
        steps: step,
    }
}

/// `--data-parallel 0,1`: [`train_dp`] on the cards, and with `--host` the same steps on
/// burn-flex (the oracle: same shards, same fold order).
/// Open `cards` for data-parallel training: each on its own, or with `--ethernet` the two as
/// a mesh pair (`burn_tt::mesh_pair`), whose guards detach them.
pub(super) fn open_cards(a: &Args, cards: &[u16]) -> (Vec<TtDevice>, Vec<burn_tt::AttachGuard>) {
    let devices: Vec<TtDevice> = cards.iter().map(|&c| TtDevice::new(c)).collect();
    let tile = match &a.topology {
        Topology::Single { tile, .. } => *tile,
        Topology::Cards { .. } | Topology::TensorParallel { .. } => {
            unreachable!("refused by args()")
        }
    };
    if a.ethernet {
        let pair = [devices[0], devices[1]];
        let guards =
            burn_tt::mesh_pair::attach_kmd(pair, tile, burn_tt::mesh_pair::PairConfig::default())
                .unwrap_or_else(|e| {
                    eprintln!("could not open cards {cards:?} as a mesh pair: {e}");
                    std::process::exit(1);
                });
        return (devices, guards);
    }
    for (&card, &device) in cards.iter().zip(&devices) {
        let topology = Topology::Single { card, tile };
        if let Err(e) = burn_tt::init(device, TtConfig::default().topology(topology)) {
            eprintln!("could not open card {card}: {e}");
            std::process::exit(1);
        }
    }
    (devices, Vec::new())
}

pub(super) fn data_parallel(a: &Args, cards: &[u16], train: &Split, test: &Split, init: &Init) {
    let (devices, guards) = open_cards(a, cards);
    let n = cards.len();
    println!(
        "data-parallel over cards {cards:?}: a replica on each, {BATCH} images a card a step \
         ({} a step), gradients averaged in card order ({} all-reduce), {}:",
        n * BATCH,
        if a.ethernet {
            "Ethernet"
        } else {
            "host-staged"
        },
        match (a.train_trace, a.ethernet) {
            (true, true) => "traced (one trace a card; step 0 captured)",
            (true, false) => "traced (two traces a card; step 0 captured)",
            _ => "eager",
        }
    );
    let before = burn_tt::tensor_traffic();
    let report = |step: usize, loss: f32| println!("  step {step:>5}   loss {loss:.4}");
    let card = if a.train_trace {
        train_dp_traced(
            train, test, init, a.epochs, a.steps, &devices, a.ethernet, a.resident, report,
        )
    } else if a.ethernet {
        train_dp::<Autodiff<TtBackend>, _>(
            train,
            test,
            init,
            a.epochs,
            a.steps,
            &devices,
            &tt_mnist::dp::EthReducer,
            report,
        )
    } else {
        train_dp::<Autodiff<TtBackend>, _>(
            train,
            test,
            init,
            a.epochs,
            a.steps,
            &devices,
            &tt_mnist::dp::TtReducer,
            report,
        )
    };
    let moved = burn_tt::tensor_traffic() - before;
    for d in devices {
        let _ = detach(d);
    }
    drop(guards);
    println!("\non the cards:");
    card.print_steps();
    println!(
        "  images a second, after the first step     {:.0}",
        (n * BATCH) as f64 / (card.steady_ms() / 1e3)
    );
    print_calls(&card.calls, card.train, card.steps.max(1), "step");
    println!(
        "  loss (rank 0)                             {:.4} -> {:.4}",
        card.losses.first().map_or(f32::NAN, |l| l.1),
        card.losses.last().map_or(f32::NAN, |l| l.1)
    );
    println!(
        "  test accuracy                             {:.2}%",
        card.accuracy * 100.0
    );
    println!(
        "  tensor data over PCIe, whole run          {:.1} MB up (incl. the datasets), {:.2} MB down",
        moved.uploaded as f64 / 1e6,
        moved.downloaded as f64 / 1e6
    );
    if a.host {
        println!(
            "\non the host CPU (burn-flex), the same data-parallel steps, same initial weights:"
        );
        let flex = vec![FlexDevice; n];
        let host = train_dp::<Autodiff<Flex>, _>(
            train,
            test,
            init,
            a.epochs,
            a.steps,
            &flex,
            &tt_mnist::dp::Fold,
            |_, _| {},
        );
        host.print_steps();
        println!(
            "  test accuracy                             {:.2}%",
            host.accuracy * 100.0
        );
        for ((s, c), (_, h)) in card.losses.iter().zip(&host.losses) {
            println!("  step {s:>5}   loss card {c:.6}   burn-flex {h:.6}");
        }
    }
}
