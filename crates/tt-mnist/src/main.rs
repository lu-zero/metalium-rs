//! `tt-mnist`: train a small neural network on MNIST, in pure Rust, on a
//! Tenstorrent Blackhole card -- one self-contained binary.
//!
//! Everything it needs is inside it: the dataset (compressed, `build.rs`), the
//! firmware for the card's RISC-V cores (`tt-firmware-images`), and the whole
//! stack between Burn and the hardware (`burn-tt` -> `tt-kernels` ->
//! `tt-device` -> `tt-kmd`). What the machine needs is the card and
//! Tenstorrent's kernel driver (`tt-kmd`, ioctl API 2); no Python, no C++, no
//! TT-Metalium.
//!
//! The model is Burn's own `nn::Linear` twice with a ReLU between, trained by
//! Burn's autodiff and SGD. On the card: every matmul (forward and backward),
//! the bias adds, the ReLU and its gradient, the bias-gradient sums and the
//! SGD updates, with the dataset, weights and activations resident in the
//! card's GDDR6. Cross-entropy and its backward pass use native kernels.
//!
//! ```text
//! tt-mnist [--card N | --cards 0,1] [--tiles T] [--epochs E] [--steps S] [--host]
//! ```

use std::time::{Duration, Instant};

use burn::backend::Autodiff;
use burn::tensor::DType;
use burn_flex::{Flex, FlexDevice};
use burn_tt::{detach, Topology, TtBackend, TtConfig, TtDevice};

mod cli;
mod dataset;
mod infer;
mod model;
mod train;
mod train_dp;
mod train_traced;
mod transformer_bench;

use cli::args;
use dataset::mnist;
use infer::{infer, infer_traced, print_infer};
use model::{init, Init};
use train::train;
use train_dp::data_parallel;
use train_traced::train_traced;
use transformer_bench::transformer_benchmark;

const PIXELS: usize = 28 * 28;
const CLASSES: usize = 10;
const BATCH: usize = 64;
const LR: f64 = 0.1;

fn main() {
    let a = match args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    if a.transformer {
        return transformer_benchmark(&a);
    }
    let cards = match &a.topology {
        Topology::Single { card, tile } => {
            let tiles = match tile {
                burn_tt::TileChoice::Count(n) => format!("{n} Tensix tiles"),
                burn_tt::TileChoice::All => "every Tensix tile".into(),
                burn_tt::TileChoice::Rect { cols, rows } => {
                    format!("a {rows} x {cols} rectangle of Tensix tiles")
                }
                _ => "one Tensix tile".into(),
            };
            format!("/dev/tenstorrent/{card}, {tiles}, tensors resident in GDDR6")
        }
        Topology::TensorParallel { cards } => format!(
            "/dev/tenstorrent/{{{},{}}}, tensor parallel over Ethernet",
            cards[0], cards[1]
        ),
        Topology::Cards { cards, .. } => format!(
            "/dev/tenstorrent/{{{}}}, matmuls sharded across the cards over Ethernet",
            cards
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(",")
        ),
    };
    let layers_str = std::iter::once(PIXELS)
        .chain(a.hidden.iter().copied())
        .chain(std::iter::once(CLASSES))
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join("-");
    let param_count: usize = {
        let mut total = 0;
        let mut prev = PIXELS;
        for &h in &a.hidden {
            total += prev * h + h;
            prev = h;
        }
        total += prev * CLASSES + CLASSES;
        total
    };
    if a.cnn {
        println!("tt-mnist: CNN, Conv2D 1→8 (5×5, stride 4), ReLU, AvgPool 2×2, Linear 72→10 ({} parameters), SGD lr {LR}, batch {BATCH}", tt_mnist::cnn::PARAMETERS);
        println!("  device   {cards}");
    } else {
        println!("tt-mnist: a {layers_str} network ({param_count} parameters) learning MNIST, in Rust, on Tenstorrent Blackhole");
        println!("  device   {cards}");
        println!(
            "  model    Burn nn::Linear x{} + {}, cross-entropy, SGD lr {LR}, batch {BATCH}",
            a.hidden.len() + 1,
            a.activation.name()
        );
    }

    let t0 = Instant::now();
    let (train_split, test_split) = mnist();
    println!(
        "  data     {} training / {} test images, embedded ({:.2?} to unpack)\n",
        train_split.n,
        test_split.n,
        t0.elapsed()
    );
    let init = Init {
        act: a.activation,
        cnn: a.cnn.then(tt_mnist::cnn::Init::default),
        dtype: if a.bf16 { DType::BF16 } else { DType::F32 },
        ..init(&a.hidden)
    };
    println!(
        "  storage  {:?}; matrix accumulation and loss F32",
        init.dtype
    );

    if let Some(cards) = &a.data_parallel {
        return data_parallel(&a, cards, &train_split, &test_split, &init);
    }

    let device = TtDevice::new(0);
    if let Err(e) = burn_tt::init(device, TtConfig::default().topology(a.topology.clone())) {
        eprintln!("could not open the card: {e}");
        std::process::exit(1);
    }
    if a.infer {
        println!(
            "inference only, batch {}, {} passes over the test set:",
            a.batch, a.passes
        );
        let before = burn_tt::tensor_traffic();
        let r = if a.trace {
            infer_traced(&test_split, &init, a.batch, a.passes, &device, a.fusion)
        } else if a.fusion {
            infer::<burn_tt::Tt>(&test_split, &init, a.batch, a.passes, &device)
        } else {
            infer::<TtBackend>(&test_split, &init, a.batch, a.passes, &device)
        };
        let moved = burn_tt::tensor_traffic() - before;
        let _ = detach(device);
        println!("\non the card:");
        print_infer(&r, a.batch);
        print_calls(&r.calls, r.first + r.rest, r.batches, "batch");
        if a.fusion {
            let fused_add_relu = burn_tt::fused_add_relu_count();
            let fused_relu = burn_tt::fused_relu_count();
            println!(
                "  kernel fusion:                            {} add_relu, {} relu executed on device",
                fused_add_relu, fused_relu
            );
        }
        println!(
            "  tensor data over PCIe, whole run          {:.1} MB up (incl. the test set), {:.2} MB down",
            moved.uploaded as f64 / 1e6,
            moved.downloaded as f64 / 1e6
        );
        if a.host {
            println!("\non the host CPU (burn-flex), same model:");
            print_infer(
                &infer::<Flex>(&test_split, &init, a.batch, a.passes, &FlexDevice),
                a.batch,
            );
        }
        return;
    }
    let before = burn_tt::tensor_traffic();
    let card = if a.train_trace {
        println!(
            "training with hardware trace (step 0 capture, subsequent steps replayed){}:",
            if a.resident {
                ", each batch selected on the card from the resident training set"
            } else {
                ""
            }
        );
        train_traced(
            &train_split,
            &test_split,
            &init,
            a.epochs,
            a.steps,
            &device,
            a.resident,
            |step, loss| println!("  step {step:>5}   loss {loss:.4}"),
        )
    } else if a.fusion {
        train::<Autodiff<burn_tt::Tt>>(
            &train_split,
            &test_split,
            &init,
            a.epochs,
            a.steps,
            &device,
            |step, loss| println!("  step {step:>5}   loss {loss:.4}"),
        )
    } else {
        train::<Autodiff<TtBackend>>(
            &train_split,
            &test_split,
            &init,
            a.epochs,
            a.steps,
            &device,
            |step, loss| println!("  step {step:>5}   loss {loss:.4}"),
        )
    };
    let moved = burn_tt::tensor_traffic() - before;
    let _ = detach(device);

    println!();
    println!("on the card:");
    if a.fusion {
        let fused_add_relu = burn_tt::fused_add_relu_count();
        let fused_relu = burn_tt::fused_relu_count();
        println!(
            "  kernel fusion:                            {} add_relu, {} relu executed on device",
            fused_add_relu, fused_relu
        );
    }
    println!(
        "  model and {} images uploaded once       {:.2?}",
        train_split.n - train_split.n % BATCH,
        card.preload
    );
    card.print_steps();
    print_calls(&card.calls, card.train, card.steps.max(1), "step");
    println!(
        "  loss                                      {:.4} -> {:.4}",
        card.losses.first().map_or(f32::NAN, |l| l.1),
        card.losses.last().map_or(f32::NAN, |l| l.1)
    );
    println!(
        "  test accuracy                             {:.2}%",
        card.accuracy * 100.0
    );
    println!(
        "  tensor data over PCIe, whole run          {:.1} MB up (incl. the dataset), {:.2} MB down",
        moved.uploaded as f64 / 1e6,
        moved.downloaded as f64 / 1e6
    );

    if a.host {
        println!("\non the host CPU (burn-flex), same model, same initial weights:");
        let host = train::<Autodiff<Flex>>(
            &train_split,
            &test_split,
            &init,
            a.epochs,
            a.steps,
            &FlexDevice,
            |_, _| {},
        );
        host.print_steps();
        println!(
            "  test accuracy                             {:.2}%",
            host.accuracy * 100.0
        );
        let same = card
            .losses
            .iter()
            .zip(&host.losses)
            .filter(|(c, h)| (c.1 - h.1).abs() <= 1e-3 * h.1.abs().max(1.0))
            .count();
        println!(
            "  loss curves agree to 0.1% at {same} of {} checkpoints",
            card.losses.len().min(host.losses.len())
        );
    }
}

/// Where the host's time went: each kind of device call burn-tt made, timed
/// on the caller's side (the server's queue, the session's work and the wait
/// for the card included), per `per` units of work, and what was left outside
/// every call -- Burn itself and the host's own ops.
fn print_calls(before: &[(&'static str, u64, Duration)], wall: Duration, per: usize, unit: &str) {
    let now = burn_tt::device_time();
    let mut inside = Duration::ZERO;
    println!("  where the time went, per {unit} (caller's side):");
    for (k, n, d) in &now {
        let (n0, d0) = before
            .iter()
            .find(|(b, ..)| b == k)
            .map_or((0, Duration::ZERO), |(_, n, d)| (*n, *d));
        let (n, d) = (n - n0, *d - d0);
        if n == 0 {
            continue;
        }
        inside += d;
        println!(
            "    {k:<14} {:>6.1} calls {:>8.1} us  ({:.1} us a call)",
            n as f64 / per as f64,
            d.as_secs_f64() * 1e6 / per as f64,
            d.as_secs_f64() * 1e6 / n as f64
        );
    }
    println!(
        "    {:<14} {:>15.1} us",
        "outside calls",
        wall.saturating_sub(inside).as_secs_f64() * 1e6 / per as f64
    );
}
