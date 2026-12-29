//! `--infer`: the forward pass alone, op by op or as a trace.

use std::time::{Duration, Instant};

use burn::tensor::backend::Backend;
use burn::tensor::{FloatDType, Tensor, TensorData};
use burn_tt::{TtBackend, TtDevice};

use crate::dataset::Split;
use crate::model::{Classifier, Init};
use crate::PIXELS;

/// What an inference run measured.
pub(super) struct Infer {
    /// burn-tt's per-call timers once the test set is resident.
    pub(super) calls: Vec<(&'static str, u64, Duration)>,
    /// The test images to the device, once.
    pub(super) preload: Duration,
    /// The first batch alone: program caches and the session cold.
    pub(super) first: Duration,
    /// Every batch after the first.
    pub(super) rest: Duration,
    pub(super) batches: usize,
    pub(super) accuracy: f64,
    /// With `--trace`, every batch after the first: the input's write from
    /// the host, the replay, and the logits' read, summed -- PCIe's time and
    /// the card's, reported apart.
    pub(super) traced: Option<TraceParts>,
}

#[derive(Default)]
pub(super) struct TraceParts {
    write: Duration,
    replay: Duration,
    read: Duration,
}

/// The forward pass alone, no autodiff: the test set uploaded once, then
/// `passes` rounds over it in batches of `batch`, each batch's predictions
/// downloaded (`argmax` on the host, as a caller would read them). Untrained
/// weights unless the caller trains first; accuracy is printed only as a
/// check that the right pictures went through.
pub(super) fn infer<B: Backend>(
    test: &Split,
    init: &Init,
    batch: usize,
    passes: usize,
    device: &B::Device,
) -> Infer {
    let model = Classifier::<B>::new(init, device);
    let t0 = Instant::now();
    let n = test.n - test.n % batch;
    let images: Tensor<B, 2> = Tensor::from_data(
        TensorData::new(test.images[..n * PIXELS].to_vec(), [n, PIXELS]),
        (device, init.dtype),
    )
    .to_device(device);
    let preload = t0.elapsed();
    let calls = burn_tt::device_time();
    let (mut first, mut rest) = (Duration::ZERO, Duration::ZERO);
    let (mut batches, mut right) = (0, 0usize);
    for _ in 0..passes {
        for from in (0..n).step_by(batch) {
            let t = Instant::now();
            let x = images.clone().slice([from..from + batch, 0..PIXELS]);
            let pred: Vec<i64> = model
                .forward(x)
                .argmax(1)
                .reshape([batch])
                .into_data()
                .convert::<i64>()
                .to_vec()
                .expect("integer predictions");
            if batches == 0 {
                first = t.elapsed();
            } else {
                rest += t.elapsed();
            }
            batches += 1;
            right += pred
                .iter()
                .zip(&test.labels[from..from + batch])
                .filter(|(p, &l)| **p == i64::from(l))
                .count();
        }
    }
    Infer {
        calls,
        preload,
        first,
        rest,
        batches,
        accuracy: right as f64 / (batches * batch).max(1) as f64,
        traced: None,
    }
}

/// [`infer`], each batch run by a trace (`burn_tt::Trace`, X4d): the forward
/// pass captured once on a batch-sized input, then each batch written into
/// that input and replayed -- the logits come back, and `argmax` runs on the
/// host. A batch is written from the host each time, as a server's inputs
/// would be, where `infer` slices a test set already on the card.
pub(super) fn infer_traced(
    test: &Split,
    init: &Init,
    batch: usize,
    passes: usize,
    device: &TtDevice,
    fusion: bool,
) -> Infer {
    use burn::tensor::TensorPrimitive;
    let t0 = Instant::now();
    let n = test.n - test.n % batch;
    let (trace, _) = if fusion {
        let prim = |t: Tensor<burn_tt::Tt, 2>| match t.into_primitive() {
            TensorPrimitive::Float(p) => burn_tt::resolve_float_tensor(&p),
            _ => unreachable!("a float tensor"),
        };
        let model = Classifier::<burn_tt::Tt>::new(init, device);
        let x: Tensor<burn_tt::Tt, 2> = Tensor::from_data(
            TensorData::new(test.images[..batch * PIXELS].to_vec(), [batch, PIXELS]),
            device,
        );
        let xp = prim(x.clone());
        let _ = prim(model.forward(x.clone().cast(init.dtype)));
        burn_tt::Trace::capture(&xp, || {
            prim(
                model
                    .forward(x.clone().cast(init.dtype))
                    .cast(FloatDType::F32),
            )
        })
        .unwrap_or_else(|e| panic!("capturing the forward pass with fusion: {e}"))
    } else {
        let prim = |t: Tensor<TtBackend, 2>| match t.into_primitive() {
            TensorPrimitive::Float(p) => p,
            _ => unreachable!("a float tensor"),
        };
        let model = Classifier::<TtBackend>::new(init, device);
        let x: Tensor<TtBackend, 2> = Tensor::from_data(
            TensorData::new(test.images[..batch * PIXELS].to_vec(), [batch, PIXELS]),
            device,
        );
        let xp = prim(x.clone());
        // Pre-run forward pass to ensure weights/biases are resident in GDDR before capture
        let _ = model.forward(x.clone().cast(init.dtype));
        burn_tt::Trace::capture(&xp, || {
            prim(
                model
                    .forward(x.clone().cast(init.dtype))
                    .cast(FloatDType::F32),
            )
        })
        .unwrap_or_else(|e| panic!("capturing the forward pass: {e}"))
    };
    let classes = trace.output_dims()[1];
    let preload = t0.elapsed();
    let calls = burn_tt::device_time();
    let (mut first, mut rest) = (Duration::ZERO, Duration::ZERO);
    let (mut batches, mut right) = (0, 0usize);
    let mut parts = TraceParts::default();
    for _ in 0..passes {
        for from in (0..n).step_by(batch) {
            let t = Instant::now();
            let input = test.images[from * PIXELS..(from + batch) * PIXELS].to_vec();
            let run = trace
                .run_timed(input)
                .unwrap_or_else(|e| panic!("replaying the forward pass: {e}"));
            if batches > 0 {
                parts.write += run.write;
                parts.replay += run.replay;
                parts.read += run.read;
            }
            let logits = run.output;
            let pred: Vec<usize> = logits
                .chunks_exact(classes)
                .map(|row| {
                    (0..classes)
                        .max_by(|&a, &b| row[a].total_cmp(&row[b]).then(b.cmp(&a)))
                        .expect("classes")
                })
                .collect();
            if batches == 0 {
                first = t.elapsed();
            } else {
                rest += t.elapsed();
            }
            batches += 1;
            right += pred
                .iter()
                .zip(&test.labels[from..from + batch])
                .filter(|(p, &l)| **p == usize::from(l))
                .count();
        }
    }
    Infer {
        calls,
        preload,
        first,
        rest,
        batches,
        accuracy: right as f64 / (batches * batch).max(1) as f64,
        traced: Some(parts),
    }
}

pub(super) fn print_infer(r: &Infer, batch: usize) {
    let steady = r.rest.as_secs_f64() / (r.batches.saturating_sub(1)).max(1) as f64;
    println!(
        "  test images uploaded once                  {:.2?}",
        r.preload
    );
    println!(
        "  first batch (cold)                         {:.2?}",
        r.first
    );
    println!(
        "  {} more batches of {batch}                   {:.2?}  ({:.3} ms/batch, {:.0} images/s)",
        r.batches.saturating_sub(1),
        r.rest,
        steady * 1e3,
        batch as f64 / steady
    );
    if let Some(p) = &r.traced {
        let per = |d: Duration| d.as_secs_f64() * 1e3 / (r.batches.saturating_sub(1)).max(1) as f64;
        let replay = per(p.replay);
        println!(
            "    input written from the host            {:.3} ms/batch  (PCIe)",
            per(p.write)
        );
        println!(
            "    replay, to its end                     {replay:.3} ms/batch  ({:.0} images/s on the card alone)",
            batch as f64 / (replay / 1e3)
        );
        println!(
            "    logits read back                       {:.3} ms/batch  (PCIe)",
            per(p.read)
        );
        println!(
            "    the rest (argmax, server round trip)   {:.3} ms/batch",
            steady * 1e3 - per(p.write) - replay - per(p.read)
        );
    }
    println!(
        "  accuracy (untrained weights: a check, not a result)  {:.2}%",
        r.accuracy * 100.0
    );
}
