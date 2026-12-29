//! `--model transformer`: the small Burn transformer of `tt_mnist::transformer`, timed beside burn-flex.

use std::time::Duration;

use burn::backend::Autodiff;
use burn_flex::{Flex, FlexDevice};
use burn_tt::{detach, TtBackend, TtConfig, TtDevice};

use crate::cli::Args;
use crate::print_calls;
use crate::train_dp::open_cards;

/// `--model transformer`: the same steps on the card and on burn-flex, from
/// the same weights, and what burn-tt ran where.
pub(super) fn transformer_benchmark(a: &Args) {
    use tt_mnist::transformer as tf;
    let steps = if a.steps == usize::MAX {
        50
    } else {
        a.steps.max(2)
    };
    println!(
        "tt-mnist --model transformer: vocab {}, d_model {}, d_ff {}, {} heads, {} layer, \
         batch {} x seq {}, SGD lr {}",
        tf::VOCAB,
        tf::D_MODEL,
        tf::D_FF,
        tf::HEADS,
        tf::LAYERS,
        tf::BATCH,
        tf::SEQ,
        tf::LR
    );
    let weights = tf::init(59);
    if let Some(cards) = &a.data_parallel {
        return transformer_data_parallel(a, cards, &weights, steps);
    }
    let device = TtDevice::new(0);
    if let Err(e) = burn_tt::init(device, TtConfig::default().topology(a.topology.clone())) {
        eprintln!("could not open the card: {e}");
        std::process::exit(1);
    }
    let before = burn_tt::tensor_traffic();
    let calls = burn_tt::device_time();
    let (card, report) = if a.train_trace {
        println!("training with hardware trace (step 0 capture, subsequent steps replayed):");
        let r = tf::train_traced(&weights, steps, &device)
            .unwrap_or_else(|e| panic!("traced transformer training failed: {e}"));
        (r, burn_tt::Report::default())
    } else {
        burn_tt::with_report(|| tf::train::<Autodiff<TtBackend>>(&weights, steps, &device))
    };
    let card_wall: Duration = card.times.iter().sum();
    let moved = burn_tt::tensor_traffic() - before;
    let _ = detach(device);
    let host = tf::train::<Autodiff<Flex>>(&weights, steps, &FlexDevice);

    let ms = |d: Option<Duration>| d.map_or(f64::NAN, |d| d.as_secs_f64() * 1e3);
    let (c, h) = (ms(card.steady()), ms(host.steady()));
    println!("\n{steps} training steps, time per step after the first:");
    println!(
        "  burn-tt (card)     {c:8.2} ms/step   first step {:.2} ms",
        ms(card.times.first().copied())
    );
    println!(
        "  burn-flex (host)   {h:8.2} ms/step   first step {:.2} ms",
        ms(host.times.first().copied())
    );
    println!("  card / host        {:8.2}x", c / h);
    print_calls(&calls, card_wall, steps, "step");
    println!(
        "  loss               card {:.4} -> {:.4}, host {:.4} -> {:.4}",
        card.losses[0],
        card.losses[steps - 1],
        host.losses[0],
        host.losses[steps - 1]
    );
    println!(
        "  tensor data over PCIe   {:.2} MB up, {:.2} MB down ({:.1} KB a step)",
        moved.uploaded as f64 / 1e6,
        moved.downloaded as f64 / 1e6,
        (moved.uploaded + moved.downloaded) as f64 / 1e3 / steps as f64
    );
    println!("\nburn-tt per op, whole run (tt: native implementation; unsupported: required method without an implementation):");
    print!("{report}");
}

/// `--model transformer --data-parallel 0,1`: a replica on each card, rank `r` training step
/// `s * n + r`'s batch, against one card's time a step and the burn-flex data-parallel oracle.
fn transformer_data_parallel(
    a: &Args,
    cards: &[u16],
    weights: &[burn::tensor::TensorData],
    steps: usize,
) {
    use tt_mnist::transformer as tf;
    let (devices, guards) = open_cards(a, cards);
    let n = cards.len();
    println!(
        "data-parallel over cards {cards:?}: {} sequences a card a step ({} a step), {}:",
        tf::BATCH,
        n * tf::BATCH,
        match (a.train_trace, a.ethernet) {
            (true, true) => "traced, one trace a card, the all-reduce over Ethernet",
            (true, false) => "traced, two traces a card, the all-reduce host-staged",
            (false, true) => "eager, the all-reduce over Ethernet",
            (false, false) => "eager, the all-reduce host-staged",
        }
    );
    let before = burn_tt::tensor_traffic();
    let card = if a.train_trace {
        tf::train_dp_traced(weights, steps, &devices, a.ethernet)
            .unwrap_or_else(|e| panic!("traced data-parallel transformer training failed: {e}"))
    } else if a.ethernet {
        tf::train_dp::<Autodiff<TtBackend>, _>(weights, steps, &devices, &tt_mnist::dp::EthReducer)
    } else {
        tf::train_dp::<Autodiff<TtBackend>, _>(weights, steps, &devices, &tt_mnist::dp::TtReducer)
    };
    let moved = burn_tt::tensor_traffic() - before;
    for d in devices {
        let _ = detach(d);
    }
    drop(guards);
    let host = tf::train_dp::<Autodiff<Flex>, _>(
        weights,
        steps,
        &vec![FlexDevice; n],
        &tt_mnist::dp::Fold,
    );
    let ms = |d: Option<Duration>| d.map_or(f64::NAN, |d| d.as_secs_f64() * 1e3);
    let (c, h) = (ms(card.steady()), ms(host.steady()));
    println!("\n{steps} data-parallel steps, time per step after the first:");
    println!(
        "  burn-tt ({n} cards)   {c:8.2} ms/step   first step {:.2} ms   {:.0} sequences/s",
        ms(card.times.first().copied()),
        (n * tf::BATCH) as f64 / (c / 1e3)
    );
    println!("  burn-flex (host)    {h:8.2} ms/step (the same data-parallel steps)");
    println!(
        "  loss (rank 0)       cards {:.4} -> {:.4}, burn-flex {:.4} -> {:.4}",
        card.losses[0],
        card.losses[steps - 1],
        host.losses[0],
        host.losses[steps - 1]
    );
    println!(
        "  tensor data over PCIe   {:.2} MB up, {:.2} MB down ({:.1} KB a step)",
        moved.uploaded as f64 / 1e6,
        moved.downloaded as f64 / 1e6,
        (moved.uploaded + moved.downloaded) as f64 / 1e3 / steps as f64
    );
}
