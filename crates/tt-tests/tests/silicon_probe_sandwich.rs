//! What a stream's sum and norms cost as one op (`burn_tt::sum_norm_add`), by its rows.
//!
//! `cargo xtask bench --device 0 --filter silicon_probe_sandwich`
#![cfg(feature = "silicon")]

use burn::tensor::{DType, Tensor, TensorData, TensorPrimitive};
use burn_tt::storage::{StorageFormat, TensorStorageExt};
use burn_tt::{InputPayload, NormScale, Numerics, TileChoice, TracedInference, TtBackend};
use tt_tests::burn_device::{with_device, Config};

const COLS: usize = 6656;
/// Ops in a trace, each the next one's stream.
const OPS: usize = 40;
const SAMPLES: usize = 9;

fn floats(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 40) as f32 / (1u64 << 24) as f32 * 4.0 - 2.0
    };
    (0..n).map(|_| next()).collect()
}

#[test]
#[ignore = "benchmark"]
fn a_stream_s_sum_and_norms() {
    let config = Config {
        tiles: Some(TileChoice::All),
        ..Config::default()
    };
    with_device(config, |d| {
        let scale = |seed| {
            let v = floats(seed, COLS).repeat(32);
            Tensor::<TtBackend, 2>::from_data(TensorData::new(v, [32, COLS]), (&d, DType::F32))
        };
        let (g, h) = (scale(1), scale(2));
        for rows in [1, 4, 8, 16, 32, 128, 960] {
            let stream = |seed| {
                let v = TensorData::new(floats(seed, rows * COLS), [1, rows, COLS]);
                Tensor::<TtBackend, 3>::from_data(v, (&d, DType::F32))
            };
            let [a, b] = [3, 4].map(|s| stream(s).with_storage(StorageFormat::Bfp8));
            let x = stream(5);
            let run = || {
                let norm = |scale, eps| NormScale { scale, eps };
                let mut x = x.clone();
                let mut n = None;
                for _ in 0..OPS {
                    let then = Some((norm(&h, 1e-6), DType::BF16));
                    (x, n) =
                        burn_tt::sum_norm_add([&a, &b], norm(&g, 1e-5), &x, then).expect("one op");
                }
                n.expect("the next norm")
            };
            let native = |t: Tensor<TtBackend, 3>| match t.into_primitive() {
                TensorPrimitive::Float(t) => t,
                TensorPrimitive::QFloat(_) => unreachable!(),
            };
            let input = native(x.clone());
            let last = || native(run().narrow(1, 0, 1).cast(DType::F32));
            let (trace, _) = burn_tt::with_numerics(Numerics::Performance, || {
                TracedInference::capture(&[&input], || vec![last()]).unwrap()
            });
            let values = floats(5, rows * COLS);
            let mut times: Vec<f64> = (0..SAMPLES)
                .map(|_| {
                    let r = trace.run_timed(vec![InputPayload::F32(values.clone())]);
                    r.unwrap().replay.as_secs_f64() * 1e6 / OPS as f64
                })
                .collect();
            times.sort_by(f64::total_cmp);
            println!(
                "MEASURE sum_norm_add [{rows}, {COLS}]: {:.1} us an op ({:.1} to {:.1})",
                times[SAMPLES / 2],
                times[0],
                times[SAMPLES - 1]
            );
        }
    });
}
