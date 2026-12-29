use std::path::PathBuf;

use super::super::QWEN4_35B_A3B;
use super::hash::{is_prime, splitmix64, MASK63, SPLITMIX_GAMMA};
use super::keep_awake::KeepAwake;
use super::table::byte_values;
use super::*;

/// The table's per-byte values are `scaled_bf16`'s, for every byte at several scales.
#[test]
fn the_value_table_is_scaled_bf16() {
    for scale in [0x3f80u16, 0x3c23, 0x4110, 0x0001, 0x7f7f] {
        let values = byte_values(scale);
        for b in 0..=255u8 {
            assert_eq!(values[b as usize], crate::fp8::scaled_bf16(b, scale));
        }
    }
}

/// The keep-awake reads while the table is in use, stops once `window` passes with no lookup,
/// resumes on the next one, and its thread ends when it is dropped.
#[test]
fn the_keep_awake_reads_only_while_the_table_is_in_use() {
    use std::time::Duration;
    // On the target directory's filesystem: tmpfs (often `/tmp`) refuses `O_DIRECT`.
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("keep-awake-{}.bin", std::process::id()));
    std::fs::write(&path, vec![7u8; 64 * 4096]).unwrap();
    let (period, window) = (Duration::from_millis(2), Duration::from_millis(150));
    let awake = KeepAwake::new(path.clone(), 100, 60 * 4096, period, window);
    // Each claim waits for what it says, up to a deadline far past its timing, so a loaded
    // host (a workspace run beside builds) slows the test rather than failing it.
    let deadline = Duration::from_secs(10);
    let until = |what: &str, ok: &dyn Fn() -> bool| {
        let start = std::time::Instant::now();
        while !ok() {
            assert!(start.elapsed() < deadline, "{what} within {deadline:?}");
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(awake.reads(), 0, "it reads before any lookup");
    // Lookups go on while it reads, as a model in use makes them: the window counts from the
    // last, so reads slowed by a loaded host (each a disk read, `O_DIRECT`, and a thread woken
    // every `period`) still reach five. One lookup alone would allow only those that fit one
    // window, and a read slower than `window / 5` would leave the claim unmet however long it
    // waited (a workspace run beside builds, 2026-12-18).
    let touched = std::cell::Cell::new(std::time::Instant::now());
    // Reaching this needs `O_DIRECT` on the target's filesystem, as on this host's ext4.
    until("five reads while the table is in use", &|| {
        awake.touch();
        touched.set(std::time::Instant::now());
        awake.reads() >= 5
    });
    // Once the window has passed since the last lookup, the reads stop: none begins, and only the
    // one begun before may still land, however long the disk takes over it (more than 100 ms on a
    // CI runner, 2026-12-24). A reader that went on would make a hundred in this time.
    std::thread::sleep(
        (touched.get() + window + Duration::from_millis(20))
            .saturating_duration_since(std::time::Instant::now()),
    );
    let most = awake.reads() + 1;
    std::thread::sleep(Duration::from_millis(300));
    assert!(
        awake.reads() <= most,
        "{} reads, more than {most}, after the window passed",
        awake.reads()
    );
    // Past that one, so a read the next lookups caused.
    until("a read after the next lookup", &|| {
        awake.touch();
        awake.reads() > most
    });
    drop(awake);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn splitmix64_matches_its_reference_values() {
    // splitmix64's published sequence from state 0: the first outputs of `next()`, which adds
    // the gamma first, as this function does.
    assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
    assert_eq!(splitmix64(SPLITMIX_GAMMA), 0x6E78_9E6A_A1B9_65F4);
}

#[test]
fn the_moduli_are_the_sixteen_primes_from_ten_million_and_fill_the_padded_table() {
    let hash = NgramHash::new(&QWEN4_35B_A3B, 0);
    assert_eq!(hash.heads(), 16);
    assert_eq!(&hash.moduli()[..3], &[10_000_019, 10_000_079, 10_000_103]);
    assert_eq!(hash.moduli()[15], 10_000_339);
    assert!(hash.moduli().iter().all(|&p| is_prime(p)));
    assert_eq!(hash.offsets()[1], 10_000_019);
    let sum: u64 = hash.moduli().iter().sum();
    assert_eq!(sum, 160_003_086);
    // The checkpoint's 128 parts of 1,250,028 rows.
    assert_eq!(hash.rows(), 128 * 1_250_028);
}

#[test]
fn every_product_stays_below_2_63() {
    let hash = NgramHash::new(&QWEN4_35B_A3B, 0);
    let top = QWEN4_35B_A3B.mixer.vocab as u64 - 1;
    for &m in hash.multipliers() {
        assert!(m % 2 == 1);
        assert!(top.checked_mul(m).is_some_and(|p| p <= MASK63));
    }
}

#[test]
fn an_eos_cuts_the_history() {
    let cfg = QWEN4_35B_A3B;
    let hash = NgramHash::new(&cfg, 0);
    let eos = cfg.eos;
    let row = |history: [u32; 3]| {
        let mut c = hash.context();
        c.previous = history[..2].to_vec();
        hash.ids(&mut c, &history[2..])
    };
    // Behind an EOS, the order-3 context is EOS, whatever lies before it.
    assert_eq!(row([7, eos, 9]), row([8, eos, 9]));
    // Without one, it is the token.
    assert_ne!(row([7, 5, 9]), row([8, 5, 9]));
    // A fresh context is two EOS ids: the first token of a sequence after an EOS hashes as a
    // sequence's first.
    let mut fresh = hash.context();
    assert_eq!(hash.ids(&mut fresh, &[9]), row([eos, eos, 9]));
    assert_eq!(row([7, eos, 9]), row([eos, eos, 9]));
}

#[test]
fn the_context_carries_across_calls() {
    let hash = NgramHash::new(&QWEN4_35B_A3B, 0);
    let tokens = [11, 22, 33, 44, 55];
    let whole = hash.ids(&mut hash.context(), &tokens);
    let mut c = hash.context();
    let mut parts = hash.ids(&mut c, &tokens[..2]);
    parts.extend(hash.ids(&mut c, &tokens[2..3]));
    parts.extend(hash.ids(&mut c, &tokens[3..]));
    assert_eq!(whole, parts);
    assert!(whole.iter().all(|&id| id < hash.rows()));
    // Each head lands in its own range.
    for (i, &id) in whole.iter().enumerate() {
        let h = i % hash.heads();
        assert!(id >= hash.offsets()[h] && id < hash.offsets()[h] + hash.moduli()[h]);
    }
}

/// The layer against its formula in f64, and a prompt split into calls equal to it whole.
#[test]
fn the_ple_layer_is_its_formula_and_carries_its_convolution() {
    use burn_flex::{Flex, FlexDevice};
    let dev = FlexDevice;
    let mut cfg = QWEN4_35B_A3B;
    cfg.mixer.hidden = 4;
    cfg.hc_count = 2;
    cfg.ple_dim = 6;
    let mut layer = PleLayer::<Flex>::new(&cfg, &dev);
    let rand = |shape: [usize; 2], sd| {
        Tensor::<Flex, 2>::random(shape, Distribution::Normal(0.0, sd), &dev)
    };
    layer.key_proj.weight = Param::from_tensor(rand([6, 8], 0.5));
    layer.value_proj.weight = Param::from_tensor(rand([6, 4], 0.5));
    for norm in [
        &mut layer.norm_key,
        &mut layer.norm_query,
        &mut layer.norm_conv,
    ] {
        norm.weight = Param::from_tensor(Tensor::random([8], Distribution::Normal(0.0, 0.2), &dev));
    }
    let t = 11; // past the convolution's reach (9)
    let x = Tensor::<Flex, 3>::random([1, t, 8], Distribution::Normal(0.0, 1.0), &dev);
    let e = Tensor::<Flex, 3>::random([1, t, 6], Distribution::Normal(0.0, 1.0), &dev);

    let mut state = layer.state(1, &dev);
    let whole = layer.forward(x.clone(), e.clone(), &mut state, &After::Advanced);
    let mut split_state = layer.state(1, &dev);
    let mut parts = Vec::new();
    for (a, b) in [(0, 1), (1, 5), (5, 6), (6, t)] {
        parts.push(layer.forward(
            x.clone().slice([0..1, a..b, 0..8]),
            e.clone().slice([0..1, a..b, 0..6]),
            &mut split_state,
            &After::Advanced,
        ));
    }
    let flat = |v: Tensor<Flex, 3>| v.into_data().to_vec::<f32>().unwrap();
    let split = flat(Tensor::cat(parts, 1));
    let whole = flat(whole);
    for (a, b) in whole.iter().zip(&split) {
        assert!((a - b).abs() <= 1e-6 * (1.0 + a.abs()), "{a} vs {b}");
    }
    assert_eq!(flat(state), flat(split_state));

    // The formula, in f64.
    let f = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<f64>>();
    let (xv, ev) = (f(flat(x)), f(flat(e)));
    let wk = f(layer
        .key_proj
        .weight
        .val()
        .into_data()
        .to_vec::<f32>()
        .unwrap());
    let wv = f(layer
        .value_proj
        .weight
        .val()
        .into_data()
        .to_vec::<f32>()
        .unwrap());
    let gn = |n: &GroupedNorm<Flex>| f(n.weight.val().into_data().to_vec::<f32>().unwrap());
    let (gk, gq, gc) = (
        gn(&layer.norm_key),
        gn(&layer.norm_query),
        gn(&layer.norm_conv),
    );
    let taps = f(layer.conv1d.val().into_data().to_vec::<f32>().unwrap()); // [8, 1, 4]
    let norm = |v: &[f64], g: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; 8];
        for st in 0..2 {
            let p = &v[st * 4..][..4];
            let r = (p.iter().map(|a| a * a).sum::<f64>() / 4.0 + 1e-6).sqrt();
            for i in 0..4 {
                out[st * 4 + i] = p[i] / r * (1.0 + g[st * 4 + i]);
            }
        }
        out
    };
    let mm = |v: &[f64], m: &[f64], o: usize| -> Vec<f64> {
        (0..o)
            .map(|j| (0..v.len()).map(|i| v[i] * m[i * o + j]).sum())
            .collect()
    };
    let sig = |a: f64| 1.0 / (1.0 + (-a).exp());
    let mut us = Vec::new();
    let mut normed = Vec::new();
    for tok in 0..t {
        let row = &ev[tok * 6..][..6];
        let k = norm(&mm(row, &wk, 8), &gk);
        let v = mm(row, &wv, 4);
        let q = norm(&xv[tok * 8..][..8], &gq);
        let mut u = vec![0.0; 8];
        for st in 0..2 {
            let g: f64 = (0..4).map(|i| k[st * 4 + i] * q[st * 4 + i]).sum::<f64>() / 2.0;
            let g = g.abs().max(1e-6).sqrt() * g.signum();
            for i in 0..4 {
                u[st * 4 + i] = sig(g) * v[i];
            }
        }
        normed.push(norm(&u, &gc));
        us.push(u);
    }
    for tok in 0..t {
        for c in 0..8 {
            let mut acc = 0.0;
            for j in 0..4 {
                // Input `tok - (3 - j) * 3`, zero before the sequence.
                let back = (3 - j) * 3;
                if tok >= back {
                    acc += taps[c * 4 + j] * normed[tok - back][c];
                }
            }
            let want = us[tok][c] + acc * sig(acc);
            let got = whole[tok * 8 + c] as f64;
            assert!(
                (got - want).abs() <= 1e-5 * (1.0 + want.abs()),
                "{tok} {c}: {got} vs {want}"
            );
        }
    }
}

#[test]
fn a_ple_forward_of_many_rows_is_each_rows_forward() {
    use burn_flex::{Flex, FlexDevice};
    let dev = FlexDevice;
    let mut cfg = QWEN4_35B_A3B;
    cfg.mixer.hidden = 4;
    cfg.hc_count = 3;
    cfg.ple_dim = 6;
    let mut layer = PleLayer::<Flex>::new(&cfg, &dev);
    let rand = |shape: [usize; 2], sd| {
        Tensor::<Flex, 2>::random(shape, Distribution::Normal(0.0, sd), &dev)
    };
    layer.key_proj.weight = Param::from_tensor(rand([6, 12], 0.5));
    layer.value_proj.weight = Param::from_tensor(rand([6, 4], 0.5));
    for norm in [
        &mut layer.norm_key,
        &mut layer.norm_query,
        &mut layer.norm_conv,
    ] {
        norm.weight =
            Param::from_tensor(Tensor::random([12], Distribution::Normal(0.0, 0.2), &dev));
    }
    let t = 40; // >= SLICED_ROWS (32)
    let x = Tensor::<Flex, 3>::random([1, t, 12], Distribution::Normal(0.0, 1.0), &dev);
    let e = Tensor::<Flex, 3>::random([1, t, 6], Distribution::Normal(0.0, 1.0), &dev);
    let mut s_whole = layer.state(1, &dev);
    let whole = layer.forward(x.clone(), e.clone(), &mut s_whole, &After::Advanced);
    let mut s_tok = layer.state(1, &dev);
    let mut parts = Vec::with_capacity(t);
    for i in 0..t {
        parts.push(layer.forward(
            x.clone().slice([0..1, i..i + 1, 0..12]),
            e.clone().slice([0..1, i..i + 1, 0..6]),
            &mut s_tok,
            &After::Advanced,
        ));
    }
    let flat = |v: Tensor<Flex, 3>| v.into_data().to_vec::<f32>().unwrap();
    let (wv, tv) = (flat(whole), flat(Tensor::cat(parts, 1)));
    for (i, (a, b)) in wv.iter().zip(&tv).enumerate() {
        assert!((a - b).abs() <= 1e-5 * (1.0 + a.abs()), "{i}: {a} vs {b}");
    }
    for (a, b) in flat(s_whole).iter().zip(flat(s_tok)) {
        assert!((a - b).abs() <= 1e-5 * (1.0 + a.abs()), "{a} vs {b}");
    }
}

#[test]
#[should_panic(expected = "outside the")]
fn a_token_outside_the_vocabulary_is_refused() {
    let hash = NgramHash::new(&QWEN4_35B_A3B, 0);
    hash.ids(&mut hash.context(), &[248_320]);
}
