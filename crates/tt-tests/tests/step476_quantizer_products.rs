//! `tt-quant`'s large products on a card (`tt_quant::card`) against the host's.
//!
//! Two layers one after the other, each site's moments and each layer's outputs: the second layer
//! runs in the first one's traces, so weights not replaced or sums not cleared would show. The
//! control is that very mistake: the first layer's moments against the second's.
//!
//! One token drives the MLP's neurons to hundreds of times what the others do, as real models have. How
//! much that blurs a fast product grows with the root of the width, so the MLP is a wide one.
//! A moment's error is measured against the damped moment it is used in, not against its size, which
//! such a token makes up nearly alone. The control: the fast product of the same inputs fails.

use burn::module::Module;
use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::TtBackend;
use tt_models::glimmer::{Glimmer, GlimmerConfig, Layer};
use tt_models::llama::{Llama, LlamaConfig};
use tt_quant::calibrate::{self, Activations};
use tt_quant::card::Card;
use tt_quant::glimmer::{calibrator, Streamed};
use tt_quant::gptq::DAMP;
use tt_quant::linalg::{cholesky, damped};
use tt_quant::refine::{Host, Moment, Products};
use tt_quant::stages::{replace, Stages, Whole};
use tt_tests::burn_device::{with_device, Config};

type Hidden = Tensor<Flex, 3>;

/// `|a - b| / |b|`.
fn off(a: &[f32], b: &[f32]) -> f64 {
    let sum = |f: &dyn Fn(f64, f64) -> f64| -> f64 {
        let each = a.iter().zip(b).map(|(a, b)| f(*a as f64, *b as f64));
        each.sum::<f64>().sqrt()
    };
    sum(&|a, b| (a - b).powi(2)) / sum(&|_, b| b * b)
}

/// The largest singular value of `L^-1 (a - b) L^-T`, for `h` damped `= L L^T`: how far `a` moves
/// any direction of the matrix that is factored. For a second moment, 1 can leave it indefinite; for
/// a refit's cross moment it bounds the error in the products, as a share of the products.
fn felt(a: &[f32], b: &[f32], h: &[f32], k: usize) -> f64 {
    let mut l = damped(h, &(0..k).collect::<Vec<_>>(), DAMP);
    cholesky(&mut l, k).unwrap();
    let e: Vec<f64> = a
        .iter()
        .zip(b)
        .map(|(a, b)| *a as f64 - *b as f64)
        .collect();
    // `L^-1 E`, then `L^-1 (L^-1 E)^T`.
    let under = |m: &[f64]| {
        let mut x = m.to_vec();
        for i in 0..k {
            for c in 0..k {
                let before: f64 = (0..i).map(|j| l[i * k + j] * x[j * k + c]).sum();
                x[i * k + c] = (x[i * k + c] - before) / l[i * k + i];
            }
        }
        x
    };
    let turned = |m: &[f64]| {
        (0..k * k)
            .map(|p| m[p % k * k + p / k])
            .collect::<Vec<f64>>()
    };
    let e = under(&turned(&under(&e)));
    let t = turned(&e);
    let times = |m: &[f64], v: &[f64]| -> Vec<f64> {
        let row = |r: &[f64]| r.iter().zip(v).map(|(a, b)| a * b).sum();
        m.chunks(k).map(row).collect()
    };
    let size = |v: &[f64]| v.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut v: Vec<f64> = (0..k).map(|i| (i * 37 % 11) as f64 - 5.0).collect();
    let mut top = 0.0;
    for _ in 0..200 {
        let n = size(&v);
        if n == 0.0 {
            return 0.0;
        }
        v.iter_mut().for_each(|v| *v /= n);
        let w = times(&e, &v);
        top = size(&w);
        v = times(&t, &w);
    }
    top
}

/// `h` with its lower triangle, all that is promised of it, in both.
fn whole(h: &[f32], k: usize) -> Vec<f32> {
    let at = |p: usize| (p / k).max(p % k) * k + (p / k).min(p % k);
    (0..k * k).map(|p| h[at(p)]).collect()
}

fn values(set: &[Hidden]) -> Vec<f32> {
    let each = set.iter().map(|x| x.to_data().to_vec::<f32>().unwrap());
    each.collect::<Vec<_>>().concat()
}

/// Flex's random generator, seeded for one test's draws at a time: it is the process's, and tests drawing
/// from it side by side each draw something else every run.
fn seeded(seed: u64) -> std::sync::MutexGuard<'static, ()> {
    static DRAWS: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let turn = DRAWS.lock().unwrap_or_else(|e| e.into_inner());
    Flex::seed(&FlexDevice, seed);
    turn
}

#[test]
fn a_layers_moments_and_outputs_are_the_hosts() {
    let cfg = LlamaConfig {
        hidden: 64,
        heads: 2,
        kv_heads: 2,
        head_dim: 32,
        ff: 512,
        vocab: 64,
        layers: 2,
        rope_theta: 10_000.0,
        eps: 1e-5,
        tied_head: true,
    };
    let draws = seeded(473);
    let model = Llama::<Flex>::new(&cfg, &FlexDevice);
    let parameters = model.parameters();
    // Read once, so every clone has the same draw.
    let mut drawn: Vec<_> = parameters.iter().map(|n| model.values(n)).collect();
    drop(draws);
    // Token 0 is the first channel alone, which every neuron reads strongly.
    for (name, (dims, v)) in parameters.iter().zip(&mut drawn) {
        let n = dims[dims.len() - 1];
        if name.ends_with("embed_tokens.weight") {
            v[..n].fill(0.0);
            v[0] = 60.0;
        } else if name.ends_with("gate_proj.weight") || name.ends_with("up_proj.weight") {
            for (at, v) in v[..n].iter_mut().enumerate() {
                *v = 4.0 + (at * 37 % 101) as f32 / 25.0;
            }
        }
    }
    let every = parameters.iter().cloned().zip(drawn.iter().cloned());
    let model = replace(model, every.collect());
    // The "quantized" model: every value cut to a grid as coarse as BFP2's: eighths, or half its own
    // power of two for a larger one.
    let coarse = |(dims, v): &(Vec<usize>, Vec<f32>)| {
        (
            dims.clone(),
            v.iter()
                .map(|v| {
                    let step = (v.abs().log2().floor().exp2() / 2.0).max(0.125);
                    (v / step).round() * step
                })
                .collect(),
        )
    };
    let cut = parameters.iter().cloned().zip(drawn.iter().map(coarse));
    let refined = replace(model.clone(), cut.collect());
    let set: Vec<Hidden> = (0..4)
        .map(|s: i32| {
            let ids: Vec<i32> = (0..32).map(|i| (s * 13 + i * i * 5 + i) % 64).collect();
            Stages::embed(&model, &ids)
        })
        .collect();
    // The quantized model's inputs, a little off the original's.
    let nudged: Vec<Hidden> = set
        .iter()
        .enumerate()
        .map(|(s, x)| {
            let mut v = x.to_data().to_vec::<f32>().unwrap();
            for (i, v) in v.iter_mut().enumerate() {
                *v *= 1.0 + 0.1 * ((i * 7 + s) % 5) as f32 - 0.2;
            }
            Hidden::from_data(TensorData::new(v, x.dims()), &FlexDevice)
        })
        .collect();

    with_device(Config::default(), |d| {
        let mut card = Card::new(&cfg, d, 2, true).unwrap();
        let mut host = Host::new(true);
        let (mut original, mut entering) = (set.clone(), nudged.clone());
        let mut last: Vec<Moment> = Vec::new();
        for layer in 0..cfg.layers {
            card.load(layer, Some(&model), &refined).unwrap();
            host.load(layer, Some(&model), &refined).unwrap();
            let mut now = Vec::new();
            for site in ["attn_in", "attn_ctx", "mlp_in", "mlp_hidden"] {
                let got = card.moment(site, &original, &entering).unwrap();
                let want = host.moment(site, &original, &entering).unwrap();
                let k = want.width;
                let h = whole(&want.own, k);
                let own = felt(&whole(&got.own, k), &h, &h, k);
                let shift = want.cross.as_ref().unwrap();
                // Against the correction itself: what the refit is there to make.
                let cross =
                    felt(&got.cross.unwrap(), shift, &h, k) / felt(shift, &vec![0.0; k * k], &h, k);
                eprintln!("layer {layer} {site}: own off by {own:.2e}, cross by {cross:.2e}");
                // The refit's right side is a sum of its own; the damped matrix, a tenth of what would
                // leave it indefinite.
                assert!(
                    own < 0.1 && cross < 0.1,
                    "layer {layer} {site}: {own} {cross}"
                );
                now.push(want);
            }
            let fast = {
                let x: Vec<f32> = entering
                    .iter()
                    .flat_map(|x| {
                        let seen = refined.site(layer, x.clone(), "mlp_hidden");
                        seen.into_data().to_vec::<f32>().unwrap()
                    })
                    .collect();
                let shape = [x.len() / cfg.ff, cfg.ff];
                let x = Tensor::<TtBackend, 2>::from_data(TensorData::new(x, shape), &d);
                let h = x.clone().transpose().matmul(x).into_data();
                let want = whole(&now[3].own, cfg.ff);
                felt(&h.to_vec::<f32>().unwrap(), &want, &want, cfg.ff)
            };
            eprintln!("layer {layer} mlp_hidden by the fast product: off by {fast:.2e}");
            assert!(fast > 0.1, "control: the fast product is as good, {fast}");
            for (a, b) in last.iter().zip(&now) {
                let k = b.width;
                let h = whole(&b.own, k);
                let stale = felt(&whole(&a.own, k), &h, &h, k);
                assert!(stale > 0.1, "control: another layer's moment, {stale}");
            }
            last = now;
            let got = card.step(&original, &entering).unwrap();
            let want = host.step(&original, &entering).unwrap();
            for (which, a, b) in [("original", &got.0, &want.0), ("refined", &got.1, &want.1)] {
                let e = off(&values(a), &values(b));
                eprintln!("layer {layer} {which} outputs: off by {e:.2e}");
                assert!(e < DAMP, "layer {layer} {which}: {e}");
            }
            (original, entering) = want;
        }
    });
}

/// Muse Glimmer's layers calibrated on a card a layer at a time (`tt_quant::card::Calibrator`): a
/// rotated layer, an unrotated one, and a rotated one again in the first one's trace. A site's sum is
/// taken in blocks smaller than the site, one of them ragged. The controls: another layer's moments,
/// and a sum that went on from the layer before.
#[test]
fn a_glimmer_layers_moments_are_the_hosts() {
    let cfg = GlimmerConfig {
        hidden: 64,
        heads: 4,
        kv_heads: 2,
        head_dim: 32,
        global_every: 2,
        sliding_window: 64,
        rope_theta: 10_000.0,
        global_rope_theta: None,
        ff: 176,
        vocab: 64,
        layers: 3,
        eps: 1e-5,
        post_norm_eps: 1e-8,
        qk_scale: 3.87,
        output_multiplier: 0.5,
        logit_cap: 20.0,
    };
    let draws = seeded(476);
    // Moved to its device a parameter is drawn; a clone of an undrawn one draws its own.
    let held: Vec<Layer<Flex>> = (0..cfg.layers)
        .map(|_| Layer::new(&cfg, &FlexDevice).to_device(&FlexDevice))
        .collect();
    let table = Glimmer::<Flex>::new(&cfg, 0, &FlexDevice).to_device(&FlexDevice);
    drop(draws);
    let model = Streamed::new(table, cfg.layers, move |i| Ok(held[i].clone()));
    let set: Vec<Hidden> = (0..4)
        .map(|s: i32| {
            let ids: Vec<i32> = (0..32).map(|i| (s * 13 + i * i * 5 + i) % 64).collect();
            model.embed(&ids)
        })
        .collect();
    with_device(Config::default(), |d| {
        let mut card = calibrator(&model, d, 2, 96).unwrap();
        let mut host = calibrate::Host(&model);
        let (mut on_card, mut on_host) = (set.clone(), set.clone());
        let mut last: Option<std::collections::BTreeMap<String, calibrate::Moment>> = None;
        for layer in 0..cfg.layers {
            let got = card.layer(layer, &mut on_card).unwrap();
            let want = host.layer(layer, &mut on_host).unwrap();
            assert_eq!(got.len(), 4, "layer {layer}: {:?}", got.keys());
            for (site, want) in &want {
                let (got, k) = (&got[site], want.width);
                assert_eq!((got.width, got.tokens), (k, want.tokens));
                let h = whole(&want.sum, k);
                let own = felt(&whole(&got.sum, k), &h, &h, k);
                eprintln!("layer {layer} {site}: off by {own:.2e}");
                assert!(own < 0.1, "layer {layer} {site}: {own}");
                if let Some(last) = &last {
                    let before = whole(&last[site].sum, k);
                    let stale = felt(&before, &h, &h, k);
                    let on: Vec<f32> = before.iter().zip(&h).map(|(a, b)| a + b).collect();
                    let on = felt(&on, &h, &h, k);
                    assert!(stale > 0.1 && on > 0.1, "control: {stale} {on}");
                }
            }
            let e = off(&values(&on_card), &values(&on_host));
            eprintln!("layer {layer} outputs: off by {e:.2e}");
            assert!(e < DAMP, "layer {layer}: {e}");
            last = Some(want);
        }
    });
}
