use super::*;

use std::sync::Mutex;

use burn::tensor::activation::sigmoid;
use burn::tensor::{DType, Int};
use burn_tt::storage::RowSource;

use super::attention::{band_bias, band_rows};
use super::expert_bank::{e8m0, Packed, PackedLayer};
use super::primitives::softcap;
use super::residual::attention_residual_rows;
use crate::fp8::e4m3;
use crate::generate::EagerDecoder;
use crate::llama::Precision;

/// A bank over a file of arbitrary bytes (E8M0 scales kept normal): NVFP4 in layer 0, MXFP8 in
/// layer 1, as the checkpoint packs them.
fn synthetic_bank(hidden: usize, ff: usize, experts: usize) -> (ExpertBank, std::path::PathBuf) {
    let w13 = experts * 2 * ff * hidden;
    let w2 = experts * hidden * ff;
    let mut bytes = Vec::new();
    let at = |n: usize, f: &dyn Fn(usize) -> u8, bytes: &mut Vec<u8>| {
        let start = bytes.len();
        bytes.extend((0..n).map(f));
        start
    };
    let raw = |i: usize| (i * 131 + i / 3) as u8;
    // Scales: E4M3 bytes without NaN; E8M0 within 100..150.
    let e4 = |i: usize| ((i * 29) % 0x7e) as u8 | if i % 3 == 0 { 0x80 } else { 0 };
    let e8 = |i: usize| (100 + i % 50) as u8;
    let n13 = Packed::Nvfp4 {
        codes: at(w13 / 2, &raw, &mut bytes),
        scales: at(w13 / 16, &e4, &mut bytes),
        factor: (0..experts).map(|x| 1.0 + x as f32 * 0.37).collect(),
    };
    let n2 = Packed::Nvfp4 {
        codes: at(w2 / 2, &raw, &mut bytes),
        scales: at(w2 / 16, &e4, &mut bytes),
        factor: (0..experts).map(|x| 0.5 + x as f32 * 0.11).collect(),
    };
    let m13 = Packed::Mxfp8 {
        values: at(w13, &raw, &mut bytes),
        scales: at(w13 / 32, &e8, &mut bytes),
    };
    let m2 = Packed::Mxfp8 {
        values: at(w2, &raw, &mut bytes),
        scales: at(w2 / 32, &e8, &mut bytes),
    };
    let path = std::env::temp_dir().join(format!("inkling-bank-test-{}.bin", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let f = std::fs::File::open(&path).unwrap();
    // SAFETY: the test's own file, not written while mapped.
    let file = unsafe { memmap2::Mmap::map(&f) }.unwrap();
    let bank = ExpertBank {
        path: path.clone(),
        file,
        layers: vec![
            PackedLayer { w13: n13, w2: n2 },
            PackedLayer { w13: m13, w2: m2 },
        ],
        hidden,
        ff,
        experts,
        format: None,
        cache: Mutex::new(Default::default()),
        capacity: 4,
    };
    (bank, path)
}

#[test]
fn the_fused_dense_chunk_is_the_per_expert_one_bit_for_bit() {
    let (bank, path) = synthetic_bank(96, 64, 6);
    for layer in 0..2 {
        for range in [0..6, 2..5] {
            let (fused, by_expert) = (
                bank.dense(layer, range.clone()),
                bank.dense_by_expert(layer, range.clone()),
            );
            for (m, (a, b)) in fused.iter().zip(&by_expert).enumerate() {
                assert_eq!(a.len(), b.len());
                assert!(
                    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "layer {layer} {range:?} matrix {m}"
                );
                // By a block that begins and ends inside experts.
                let source = Projection {
                    bank: &bank,
                    layer,
                    range: range.clone(),
                    which: m,
                };
                let [rows, cols] = source.shape();
                let (r, c) = (5..rows - 7, 9..cols - 3);
                let mut out = vec![f32::NAN; r.len() * c.len()];
                source.fill(r.clone(), c.clone(), &mut out, c.len());
                for (row, line) in r.zip(out.chunks(c.len())) {
                    let want = &b[row * cols..][c.clone()];
                    assert!(line
                        .iter()
                        .zip(want)
                        .all(|(x, y)| x.to_bits() == y.to_bits()));
                }
            }
        }
    }
    drop(bank);
    let _ = std::fs::remove_file(path);
}
use burn_flex::{Flex, FlexDevice};

#[test]
fn the_visits_are_the_references_cache_layers() {
    let v = INKLING_2_MINI.visits();
    assert_eq!(v.len(), 48);
    assert_eq!(INKLING_2_MINI.slots(), 48);
    // The prelude, the loop's first pass, its second and third (slots 24..48), the rest.
    assert_eq!(
        v[6],
        Visit {
            layer: 6,
            pass: 0,
            slot: 6
        }
    );
    assert_eq!(
        v[18],
        Visit {
            layer: 6,
            pass: 1,
            slot: 24
        }
    );
    assert_eq!(
        v[30],
        Visit {
            layer: 6,
            pass: 2,
            slot: 36
        }
    );
    assert_eq!(
        v[41],
        Visit {
            layer: 17,
            pass: 2,
            slot: 47
        }
    );
    assert_eq!(
        v[42],
        Visit {
            layer: 18,
            pass: 0,
            slot: 18
        }
    );
    let mut slots: Vec<usize> = v.iter().map(|v| v.slot).collect();
    slots.sort_unstable();
    assert_eq!(slots, (0..48).collect::<Vec<_>>());
    assert_eq!(INKLING_2_MINI.prelude(6).visits().len(), 6);
    assert!((0..24)
        .filter(|&i| INKLING_2_MINI.is_full(i))
        .eq([5, 11, 17, 23]));
}

#[test]
fn the_formats_decode_as_the_reference_does() {
    assert_eq!(e4m3(0x00), 0.0);
    assert_eq!(e4m3(0x38), 1.0); // e 7, m 0
    assert_eq!(e4m3(0x7e), 448.0); // the largest
    assert_eq!(e4m3(0x01), 2f32.powi(-9)); // the smallest subnormal
    assert_eq!(e4m3(0xb8), -1.0);
    assert!(e4m3(0x7f).is_nan());
    assert_eq!(e8m0(127), 1.0);
    assert_eq!(e8m0(130), 8.0);
    assert_eq!(e8m0(1), 2f32.powi(-126));
}

fn ids(tokens: &[i32]) -> Tensor<Flex, 2, Int> {
    Tensor::from_data(
        TensorData::new(tokens.to_vec(), [1, tokens.len()]),
        &FlexDevice,
    )
}

fn logits(model: &Inkling<Flex>, state: &mut State<Flex>, tokens: &[i32]) -> Vec<f32> {
    model
        .forward(ids(tokens), state)
        .into_data()
        .to_vec::<f32>()
        .unwrap()
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// A prompt at once and its tokens one at a time leave the same state: what the next token
/// predicts agrees, through the loop's three passes, the window (longer than it), the convolutions'
/// carried inputs and the log scale (positions past its floor).
#[test]
fn a_prompt_at_once_leaves_the_state_its_tokens_one_at_a_time_do() {
    let model = Inkling::<Flex>::new(&TOY, &FlexDevice);
    let prompt: Vec<i32> = (0..14).map(|i| (i * 7 + 3) % 90).collect();
    let mut whole = model.state(&FlexDevice);
    let a = logits(&model, &mut whole, &prompt);
    let mut steps = model.state(&FlexDevice);
    let mut b = Vec::new();
    for &tok in &prompt {
        b = logits(&model, &mut steps, &[tok]);
    }
    assert_eq!(whole.len(), steps.len());
    let w = worst(&a, &b);
    assert!(w < 1e-3, "{w}");
    // And the next token too.
    let a = logits(&model, &mut whole, &[5]);
    let b = logits(&model, &mut steps, &[5]);
    let w = worst(&a, &b);
    assert!(w < 1e-3, "{w}");
}

/// The MoE's two forms are one arithmetic: dense experts with zero weights, and the chosen
/// experts' columns gathered.
#[test]
fn dense_and_gathered_experts_agree() {
    let cfg = InklingConfig { top_k: 2, ..TOY };
    let model = Inkling::<Flex>::new(&cfg, &FlexDevice);
    let moe = &model.layers[3].mlp;
    let x: Tensor<Flex, 2> =
        Tensor::random([5, cfg.hidden], Distribution::Normal(0.0, 1.0), &FlexDevice);
    let routing = route(&cfg, moe, x.clone());
    // Exactly top_k chosen a row, weights summing to route_scale.
    let wv = routing.dense().into_data().to_vec::<f32>().unwrap();
    for row in wv.chunks(cfg.experts) {
        assert_eq!(row.iter().filter(|&&v| v != 0.0).count(), cfg.top_k);
        let s: f32 = row.iter().sum();
        assert!((s - cfg.route_scale as f32).abs() < 1e-4, "{s}");
    }
    let dense = moe_experts(&cfg, moe, None, x.clone(), &routing);
    // The same experts, gathered per token from host copies of the dense matrices.
    let (h, e, ff) = (cfg.hidden, cfg.experts, cfg.expert_ff);
    // The toy model's experts are one chunk.
    assert_eq!(moe.dense.len(), 1);
    let host = |p: &Param<Tensor<Flex, 2>>| p.val().into_data().to_vec::<f32>().unwrap();
    let chunk = &moe.dense[0];
    let (g, u, d) = (host(&chunk.gate), host(&chunk.up), host(&chunk.down));
    let mut rows = Vec::new();
    for (i, row) in wv.chunks(e).enumerate() {
        let chosen: Vec<usize> = (0..e).filter(|&x| row[x] != 0.0).collect();
        let k = chosen.len();
        let pick = |m: &[f32]| {
            let mut out = vec![0f32; h * k * ff];
            for c in 0..h {
                for (j, &x) in chosen.iter().enumerate() {
                    out[c * k * ff + j * ff..][..ff]
                        .copy_from_slice(&m[c * e * ff + x * ff..][..ff]);
                }
            }
            Tensor::<Flex, 2>::from_data(TensorData::new(out, [h, k * ff]), &FlexDevice)
        };
        let mut down = Vec::new();
        let mut scale = Vec::new();
        for &x in &chosen {
            down.extend_from_slice(&d[x * ff * h..][..ff * h]);
            scale.extend(std::iter::repeat_n(row[x], ff));
        }
        let xi = x.clone().narrow(0, i, 1);
        let gi = xi.clone().matmul(pick(&g));
        let ui = xi.matmul(pick(&u));
        let a = softcap(gi.clone(), cfg.gate_softcap) * sigmoid(gi) * softcap(ui, cfg.up_softcap);
        let a = a * Tensor::<Flex, 2>::from_data(TensorData::new(scale, [1, k * ff]), &FlexDevice);
        rows.push(a.matmul(Tensor::from_data(
            TensorData::new(down, [k * ff, h]),
            &FlexDevice,
        )));
    }
    let gathered = Tensor::cat(rows, 0);
    let a = dense.into_data().to_vec::<f32>().unwrap();
    let b = gathered.into_data().to_vec::<f32>().unwrap();
    let w = worst(&a, &b);
    assert!(w < 1e-4, "{w}");
}

/// The fixed-shape steps (a prompt in padded chunks, then a token a step over a preallocated
/// cache) compute what the growing state does: the padding rows' keys masked, the convolutions'
/// carried inputs the prompt's own, positions past the window and the log floor.
#[test]
fn the_fixed_shape_steps_compute_what_the_growing_state_does() {
    use crate::generate::{generate_fixed, Shapes};
    let model = Inkling::<Flex>::new(&TOY, &FlexDevice);
    let prompt: Vec<i32> = (0..14).map(|i| (i * 7 + 3) % 90).collect();
    let eager = model.generate(&prompt, 5, Precision::F32, &FlexDevice);
    let shapes = Shapes::new(32, &[8]);
    let fixed = generate_fixed(&model, &prompt, 5, &shapes, &FlexDevice).unwrap();
    assert_eq!(fixed.tokens, eager.tokens);
    for (a, b) in fixed.logits.iter().zip(&eager.logits) {
        let w = worst(a, b);
        assert!(w < 1e-3, "{w}");
    }
}

/// Past `attention_sinks::FLASH_PAST` positions, the sliding layers read their window's blocks
/// alone (`attention_sinks::flash_window`: two of the 1,024-position cache's four): the steps
/// and chunks still compute what the growing state does, its attention one softmax a layer
/// (each within its roundings: the tokens the same, the logits close).
#[test]
fn sliding_layers_on_their_window_s_blocks_compute_what_the_growing_state_does() {
    use crate::generate::{generate_fixed, Shapes};
    let model = Inkling::<Flex>::new(&TOY, &FlexDevice);
    let prompt: Vec<i32> = (0..600).map(|i| (i * 7 + 3) % 90).collect();
    let positions = Tensor::<Flex, 1, Int>::arange(600..601, &FlexDevice);
    assert!(
        crate::attention_sinks::flash_window(&positions, TOY.window, 1024).is_some(),
        "the window is fewer blocks than all"
    );
    let eager = model.generate(&prompt, 4, Precision::F32, &FlexDevice);
    let shapes = Shapes::new(1024, &[8]);
    let fixed = generate_fixed(&model, &prompt, 4, &shapes, &FlexDevice).unwrap();
    assert_eq!(fixed.tokens, eager.tokens);
    for (a, b) in fixed.logits.iter().zip(&eager.logits) {
        let w = worst(a, b);
        assert!(w < 1e-3, "{w}");
    }
}

/// A prompt started apart (`fresh_state`, then chunks that continue the state) computes what
/// chunks zeroing the convolution states at position 0 do, bit for bit, over a cache another
/// prompt left dirty; and continued chunks with no fresh start do not (the control).
#[test]
fn a_prompt_started_apart_is_the_chunk_that_resets_bit_for_bit() {
    use crate::generate::{schedule, FixedShapeCache, FixedShapeDecoder, Shapes};
    let model = Inkling::<Flex>::new(&TOY, &FlexDevice);
    let shapes = Shapes::new(32, &[8]);
    let ids = |t: &[i32]| {
        Tensor::<Flex, 2, Int>::from_data(TensorData::new(t.to_vec(), [1, t.len()]), &FlexDevice)
    };
    let at = |i: usize| {
        Tensor::<Flex, 1, Int>::from_data(TensorData::new(vec![i as i32], [1]), &FlexDevice)
    };
    // Run `prompt` in chunks of 8 over `cache`: the last chunk's logits, the state left.
    let run = |cache: &mut InklingCache<Flex>, prompt: &[i32], reset: bool| {
        let mut last = None;
        for chunk in schedule(prompt.len(), &shapes.chunks) {
            let mut padded = prompt[chunk.start..chunk.start + chunk.n].to_vec();
            padded.resize(chunk.c, 0);
            let len = shapes.chunk_len(chunk);
            let (l, state) = match reset {
                true => model.chunk(ids(&padded), at(chunk.start), at(chunk.n - 1), len, cache),
                false => model.chunk_continued_with(
                    ids(&padded),
                    at(chunk.start),
                    at(chunk.n - 1),
                    None,
                    len,
                    cache,
                ),
            };
            cache.set_state(state);
            last = Some(l.into_data().to_vec::<f32>().unwrap());
        }
        let state: Vec<Vec<f32>> = cache
            .state()
            .into_iter()
            .map(|s| s.cast(DType::F32).into_data().to_vec::<f32>().unwrap())
            .collect();
        (last.unwrap(), state)
    };
    let first: Vec<i32> = (0..11).map(|i| (i * 13 + 5) % 90).collect();
    let second: Vec<i32> = (0..14).map(|i| (i * 7 + 3) % 90).collect();
    let dirty = |model: &Inkling<Flex>| {
        let mut c = model.new_cache(32, &FlexDevice);
        let _ = run(&mut c, &first, true);
        c
    };
    let mut resetting = dirty(&model);
    let want = run(&mut resetting, &second, true);
    let mut apart = dirty(&model);
    let fresh = model.fresh_state(&apart);
    apart.set_state(fresh);
    let got = run(&mut apart, &second, false);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got.0), bits(&want.0), "the logits");
    for (i, (g, w)) in got.1.iter().zip(&want.1).enumerate() {
        assert_eq!(bits(g), bits(w), "state {i}");
    }
    // Control: the continued chunks over the dirty cache, not started apart, differ.
    let mut stale = dirty(&model);
    let control = run(&mut stale, &second, false);
    assert_ne!(bits(&control.0), bits(&want.0), "the control must differ");
}

/// The tables in pieces (the lookup a masked select a piece, summed; the head a product a
/// piece, concatenated) compute what the whole tables do.
#[test]
fn tables_in_pieces_are_the_whole_tables() {
    let whole = Inkling::<Flex>::new(&TOY, &FlexDevice);
    let mut parts = whole.copied_to::<Flex>(&FlexDevice);
    let e = whole.embed.weight.val();
    let u = whole.unembed.weight.val();
    parts.embed_parts = (0..3)
        .map(|i| Param::from_tensor(e.clone().narrow(0, i * 32, 32)))
        .collect();
    parts.unembed_parts = (0..3)
        .map(|i| Param::from_tensor(u.clone().narrow(1, i * 32, 32)))
        .collect();
    let prompt: Vec<i32> = vec![3, 40, 77, 89, 0, 63];
    let mut a = whole.state(&FlexDevice);
    let mut b = parts.state(&FlexDevice);
    let w = worst(
        &logits(&whole, &mut a, &prompt),
        &logits(&parts, &mut b, &prompt),
    );
    assert_eq!(w, 0.0, "{w}");
}

/// A table that reaches the device as anything but BF16 is refused by name (the F32 tables of
/// `new` are the negative control); BF16 tables, whole or in pieces, pass.
#[test]
fn a_widened_table_is_refused() {
    let mut model = Inkling::<Flex>::new(&TOY, &FlexDevice);
    let e = model.tables_are_bf16().unwrap_err().to_string();
    assert!(
        e.contains("embed is F32") && e.contains("unembed is F32"),
        "{e}"
    );
    let half = |p: Param<Tensor<Flex, 2>>| p.map(|t| t.cast(DType::BF16));
    model.embed.weight = half(model.embed.weight.clone());
    model.unembed.weight = half(model.unembed.weight.clone());
    model.tables_are_bf16().unwrap();
    let u = model.unembed.weight.val();
    model.unembed_parts = (0..3)
        .map(|i| Param::from_tensor(u.clone().narrow(1, i * 32, 32)))
        .collect();
    model.tables_are_bf16().unwrap();
    model.unembed_parts[1] = Param::from_tensor(u.narrow(1, 32, 32).cast(DType::F32));
    let e = model.tables_are_bf16().unwrap_err().to_string();
    assert!(e.contains("an unembed piece is F32"), "{e}");
}

#[test]
fn a_prelude_stops_before_the_loop() {
    let cfg = TOY.prelude(4);
    let model = Inkling::<Flex>::new(&cfg, &FlexDevice);
    let mut s = model.state(&FlexDevice);
    let l = logits(&model, &mut s, &[1, 2, 3]);
    assert_eq!(l.len(), cfg.unpadded_vocab);
    assert!(l.iter().all(|v| v.is_finite() && v.abs() <= 30.0));
}

/// The per-row block residual ([`attention_residual_rows`]) against an F64 reference,
/// within a derived bound. With `u = 2^-24`, a state `n`'s score is a dot product over `h`
/// times the scale: its error is at most `sigma_n = (h + 1) u scale sum_i |s_ni q_i|` (the dot
/// product's `gamma_h`, the scale's rounding). The top is one of the scores, so each
/// `s_n - top` errs by at most `sigma_n + sigma_max + u |s_n - top|`, and its `exp` (1 ulp,
/// `2u`) carries that as a relative error `eps_n`. The denominator's `n - 1` additions add
/// `(n - 1) u` and the division `u`, so `|p_n - exact| <= (2 eps_max + n u) p_n`. The mix's
/// products and `n - 1` additions add `(n + 1) u`:
/// `|out - exact| <= (2 eps_max + (2 n + 1) u) sum_n p_n |s_n|`.
/// The banded position bias against its definition in F64: for query `q`
/// (position `start + q`) and key `p`, `sum_k rs[(q, h), k] proj[k, d]` at distance
/// `d = start + q - p` in `0..extent`, zero at or past it. Each is a sum of `d_rel` products
/// among the band product's zero ones; a product rounds once and an exact zero adds without
/// rounding, so whatever the summation order `|band - exact| <= gamma_{d_rel} sum_k |rs proj|`
/// (`gamma_n = n u / (1 - n u)`). Later keys (`d < 0`, masked by every caller) are zero too.
/// Starts at the first tile, inside the extent, at its end and past it; every key, and a
/// window's keys that start inside tiles (a flash block of 8).
#[test]
fn the_banded_bias_is_its_definition() {
    use burn::tensor::TensorData;
    use burn_flex::{Flex, FlexDevice};
    type F = Flex;
    let dev = FlexDevice;
    let values = |n: usize, seed: u64| -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    };
    let u = f64::from(f32::EPSILON) / 2.0;
    for (extent, t, hs, start, keys) in [
        (1024, 64, 2, 0, None),
        (1024, 32, 3, 32, None),
        (1024, 96, 2, 992, None),
        (1024, 64, 2, 2080, None),
        (
            1024,
            64,
            1,
            1056,
            Some((1100..1108).chain(40..48).chain(1100..1160).collect()),
        ),
        (8, 32, 4, 64, None),
    ] {
        let dr = 16;
        let len = start + t;
        let keys: Vec<i64> = keys.unwrap_or_else(|| (0..len as i64).collect());
        let n = keys.len();
        let proj_v = values(dr * extent, 7 + extent as u64);
        let rs_v = values(t * hs * dr, 11 + start as u64);
        let mut rel = RelProj::<F> {
            proj: Param::from_tensor(Tensor::from_data(
                TensorData::new(proj_v.clone(), [dr, extent]),
                &dev,
            )),
            rows: None,
            band: None,
            band_spread: None,
            band_diagonal: None,
        };
        rel.prepare();
        let rs = Tensor::<F, 2>::from_data(TensorData::new(rs_v.clone(), [t * hs, dr]), &dev);
        let start_t =
            Tensor::<F, 1, Int>::from_data(TensorData::new(vec![start as i64], [1]), &dev);
        let keys_t = Tensor::<F, 1, Int>::from_data(TensorData::new(keys.clone(), [n]), &dev);
        let rows = band_rows(start_t, keys_t, t, band_tiles(extent));
        let got = band_bias(&rel, rs, &rows, [t, hs, n])
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(got.len(), hs * t * n);
        for h in 0..hs {
            for q in 0..t {
                for (i, &p) in keys.iter().enumerate() {
                    let d = (start + q) as i64 - p;
                    let g = f64::from(got[(h * t + q) * n + i]);
                    if !(0..extent as i64).contains(&d) {
                        assert_eq!(g, 0.0, "extent {extent} start {start} h {h} q {q} key {p}");
                        continue;
                    }
                    let (mut exact, mut mag) = (0.0f64, 0.0f64);
                    for k in 0..dr {
                        let x = f64::from(rs_v[(q * hs + h) * dr + k])
                            * f64::from(proj_v[k * extent + d as usize]);
                        exact += x;
                        mag += x.abs();
                    }
                    let bound = dr as f64 * u / (1.0 - dr as f64 * u) * mag;
                    assert!(
                        (g - exact).abs() <= bound,
                        "extent {extent} start {start} h {h} q {q} key {p}: {g} vs {exact} (bound {bound})"
                    );
                }
            }
        }
    }
}

#[test]
fn the_rows_block_residual_is_within_its_bound() {
    use burn::tensor::TensorData;
    use burn_flex::{Flex, FlexDevice};
    let dev = FlexDevice;
    let values = |n: usize, seed: u64| -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    };
    let u = f64::from(f32::EPSILON) / 2.0;
    for (t, h, n, nq, seed) in [
        (32, 256, 3, 1, 1u64),
        (64, 2304, 5, 2, 7),
        (33, 96, 1, 4, 11),
    ] {
        // Scores of a few units: inputs scaled so the softmax is neither flat nor one-hot.
        let q = values(nq * h, seed);
        let states: Vec<Vec<f32>> = (0..n)
            .map(|k| {
                values(t * h, seed + 1 + k as u64)
                    .iter()
                    .map(|x| 2.0 * x)
                    .collect()
            })
            .collect();
        let qt = Tensor::<Flex, 2>::from_data(TensorData::new(q.clone(), [nq, h]), &dev);
        let normed: Vec<Tensor<Flex, 3>> = states
            .iter()
            .map(|s| Tensor::from_data(TensorData::new(s.clone(), [1, t, h]), &dev))
            .collect();
        let got = attention_residual_rows(qt, &normed);
        let scale = (h as f64).powf(-0.5);
        for (qi, out) in got.into_iter().enumerate() {
            let out: Vec<f32> = out.into_data().to_vec().unwrap();
            for r in 0..t {
                let dot = |s: &[f32]| -> (f64, f64) {
                    (0..h).fold((0.0, 0.0), |(v, a), i| {
                        let p = f64::from(s[r * h + i]) * f64::from(q[qi * h + i]);
                        (v + p, a + p.abs())
                    })
                };
                let (sc, sig): (Vec<f64>, Vec<f64>) = states
                    .iter()
                    .map(|s| {
                        let (v, a) = dot(s);
                        (v * scale, (h + 1) as f64 * u * scale * a)
                    })
                    .unzip();
                let top = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sig_max = sig.iter().copied().fold(0.0, f64::max);
                let eps = (0..n)
                    .map(|k| {
                        let x = sig[k] + sig_max + u * (sc[k] - top).abs();
                        x.exp_m1() + 2.0 * u * x.exp()
                    })
                    .fold(0.0, f64::max);
                let e: Vec<f64> = sc.iter().map(|x| (x - top).exp()).collect();
                let den: f64 = e.iter().sum();
                for c in 0..h {
                    let (want, mag) = (0..n).fold((0.0, 0.0), |(w, m), k| {
                        let v = f64::from(states[k][r * h + c]);
                        (w + e[k] / den * v, m + e[k] / den * v.abs())
                    });
                    let bound = (2.0 * eps + (2 * n + 1) as f64 * u) * mag;
                    let have = f64::from(out[r * h + c]);
                    assert!(
                        (have - want).abs() <= bound,
                        "t {t} h {h} n {n} q {qi} row {r} col {c}: {have} against {want}, bound {bound}"
                    );
                }
            }
        }
    }
}
