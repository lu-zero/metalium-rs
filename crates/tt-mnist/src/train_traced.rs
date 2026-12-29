//! Training on one card with a hardware trace.

use std::time::Instant;

use burn::backend::Autodiff;
use burn::module::AutodiffModule;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{GradientsParams, Optimizer, SgdConfig};
use burn::tensor::{FloatDType, Tensor, TensorData};
use burn_tt::{TtBackend, TtDevice};

use crate::dataset::{labels, resident_batch, resident_set, rows_from, Split};
use crate::model::{Classifier, Init};
use crate::train::Run;
use crate::{BATCH, LR, PIXELS};

/// Train MNIST using hardware-traced execution (`TracedTrainingStep`).
///
/// The forward pass, cross-entropy loss, backward pass, optimizer parameter updates,
/// and in-place GDDR weight buffer updates are captured into a single hardware command stream.
/// Subsequent steps replay the stream in hardware without host op construction.
#[allow(clippy::too_many_arguments)]
pub(super) fn train_traced(
    train_split: &Split,
    test_split: &Split,
    init: &Init,
    epochs: usize,
    max_steps: usize,
    device: &TtDevice,
    resident: bool,
    report: impl Fn(usize, f32),
) -> Run {
    use burn_tt::{InputPayload, TracedTrainingStep};
    use tt_mnist::trace::{
        collect_parameter_updates, ensure_resident, primitive_float, primitive_int,
    };

    let t0 = Instant::now();
    let model = Classifier::<Autodiff<TtBackend>>::new(init, device);
    let mut optim = SgdConfig::new().init();
    let loss_fn = CrossEntropyLossConfig::new().init(device);
    let samples = train_split.n - train_split.n % BATCH;
    let preload = t0.elapsed();
    let calls = burn_tt::device_time();

    let mut losses = Vec::new();
    let mut step = 0;

    // Ensure parameters are resident in GDDR before capture
    ensure_resident(&model);

    // Step 0: Capture step
    let x0: Tensor<Autodiff<TtBackend>, 2> = Tensor::from_data(
        TensorData::new(
            train_split.images[..BATCH * PIXELS].to_vec(),
            [BATCH, PIXELS],
        ),
        device,
    );
    let y0 = labels::<Autodiff<TtBackend>>(train_split, 0, BATCH, device);
    let set = resident.then(|| resident_set(train_split, samples, device));
    let ins: Vec<burn_tt::TtTensor> = match &set {
        Some(set) => vec![set
            .indices(&rows_from(0))
            .expect("rows of the set")
            .into_primitive()],
        None => vec![primitive_float(x0.clone()), primitive_int(y0.clone())],
    };
    let refs: Vec<&burn_tt::TtTensor> = ins.iter().collect();

    let t0_train = Instant::now();
    let (traced_step, first_loss) = TracedTrainingStep::capture(&refs, || {
        let (x0, y0) = match &set {
            Some(set) => resident_batch(set, &ins[0]),
            None => (x0, y0),
        };
        let loss = loss_fn.forward(model.forward(x0.cast(init.dtype)).cast(FloatDType::F32), y0);
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let new_model = optim.step(LR, model.clone(), grads);
        let updates = collect_parameter_updates(&model, &new_model);
        (primitive_float(loss), updates)
    })
    .unwrap_or_else(|e| panic!("capturing training step: {e}"));

    let first = t0_train.elapsed();
    report(0, first_loss);
    losses.push((0, first_loss));
    step += 1;

    // Replay remaining steps
    'epochs: for _ in 0..epochs {
        for from in (0..samples).step_by(BATCH) {
            if step >= max_steps {
                break 'epochs;
            }
            if step == 1 && from == 0 {
                continue;
            }
            let payloads = if resident {
                vec![InputPayload::Bits(rows_from(from))]
            } else {
                let x_data = train_split.images[from * PIXELS..(from + BATCH) * PIXELS].to_vec();
                let y_data: Vec<u32> = train_split.labels[from..from + BATCH]
                    .iter()
                    .map(|&l| i32::from(l) as u32)
                    .collect();
                vec![InputPayload::F32(x_data), InputPayload::Bits(y_data)]
            };
            let timing = traced_step
                .step(payloads)
                .unwrap_or_else(|e| panic!("replaying training step {step}: {e}"));

            if step % 100 == 0 || step == max_steps - 1 {
                report(step, timing.loss);
                losses.push((step, timing.loss));
            }
            step += 1;
        }
    }
    let train_time = t0_train.elapsed();

    // Accuracy evaluation on test set using the in-place trained model
    let valid_model = model.valid();
    let mut right = 0usize;
    let eval_batch = if init.cnn.is_some() { BATCH } else { 1000 };
    for from in (0..test_split.n).step_by(eval_batch) {
        let m = eval_batch.min(test_split.n - from);
        let x = Tensor::<TtBackend, 2>::from_data(
            TensorData::new(
                test_split.images[from * PIXELS..(from + m) * PIXELS].to_vec(),
                [m, PIXELS],
            ),
            (device, init.dtype),
        );
        let pred = valid_model
            .forward(x)
            .argmax(1)
            .reshape([m])
            .into_data()
            .convert::<i32>()
            .to_vec::<i32>()
            .expect("predictions");
        right += pred
            .iter()
            .zip(&test_split.labels[from..from + m])
            .filter(|(p, l)| **p == i32::from(**l))
            .count();
    }

    Run {
        calls,
        losses,
        accuracy: right as f64 / test_split.n as f64,
        preload,
        train: train_time,
        first,
        steps: step,
    }
}
