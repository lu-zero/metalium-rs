//! Training on one device, op by op, and what a run of any kind measures.

use std::time::{Duration, Instant};

use burn::module::AutodiffModule;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{GradientsParams, Optimizer, SgdConfig};
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{ElementConversion, FloatDType, Tensor, TensorData};

use crate::dataset::{labels, Split};
use crate::model::{Classifier, Init};
use crate::{BATCH, LR, PIXELS};

pub(super) struct Run {
    /// burn-tt's per-call timers once the dataset is resident.
    pub(super) calls: Vec<(&'static str, u64, Duration)>,
    pub(super) losses: Vec<(usize, f32)>,
    pub(super) accuracy: f64,
    pub(super) preload: Duration,
    pub(super) train: Duration,
    /// Of `train`, the first step: programs built, and a traced run's capture (its products'
    /// blocks measured on the card), which the steps after it do not pay.
    pub(super) first: Duration,
    pub(super) steps: usize,
}

impl Run {
    /// Milliseconds a step after the first, or over every step if there was only one.
    pub(super) fn steady_ms(&self) -> f64 {
        match self.steps {
            0 | 1 => self.train.as_secs_f64() * 1e3,
            n => (self.train - self.first).as_secs_f64() * 1e3 / (n - 1) as f64,
        }
    }

    /// `  N training steps   total  (a ms/step; first f, then b ms/step)`: the total over every
    /// step first, which `bench_training` and older scripts read, then the first step apart.
    pub(super) fn print_steps(&self) {
        println!(
            "  {} training steps                        {:.2?}  ({:.1} ms/step; first {:.2?}, then {:.2} ms/step)",
            self.steps,
            self.train,
            self.train.as_secs_f64() * 1e3 / self.steps.max(1) as f64,
            self.first,
            self.steady_ms()
        );
    }
}

pub(super) fn train<B: AutodiffBackend>(
    train: &Split,
    test: &Split,
    init: &Init,
    epochs: usize,
    max_steps: usize,
    device: &B::Device,
    report: impl Fn(usize, f32),
) -> Run {
    let t0 = Instant::now();
    let mut model = Classifier::<B>::new(init, device);
    let mut optim = SgdConfig::new().init();
    let loss_fn = CrossEntropyLossConfig::new().init(device);
    let samples = train.n - train.n % BATCH;
    // Uploaded once; each batch is a view of it (on the card: no copy).
    let images: Tensor<B, 2> = Tensor::from_data(
        TensorData::new(train.images[..samples * PIXELS].to_vec(), [samples, PIXELS]),
        (device, init.dtype),
    )
    .to_device(device);
    let preload = t0.elapsed();
    let calls = burn_tt::device_time();

    let t0 = Instant::now();
    let mut first = Duration::ZERO;
    let mut losses = Vec::new();
    let mut step = 0;
    'epochs: for _ in 0..epochs {
        for from in (0..samples).step_by(BATCH) {
            if step == max_steps {
                break 'epochs;
            }
            let x = images.clone().slice([from..from + BATCH, 0..PIXELS]);
            let y = labels::<B>(train, from, BATCH, device);
            // Keep cross-entropy in F32; cast gradients return to BF16 parameters.
            let loss = loss_fn.forward(model.forward(x).cast(FloatDType::F32), y);
            if step % 100 == 0 {
                let l = loss.clone().into_scalar().elem::<f32>();
                report(step, l);
                losses.push((step, l));
            }
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(LR, model, grads);
            if step == 0 {
                first = t0.elapsed();
            }
            step += 1;
        }
    }
    let train_time = t0.elapsed();

    let model = model.valid();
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
        // Predictions are an explicit application result readback. Accuracy
        // bookkeeping compares them with the dataset's labels on the host.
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
