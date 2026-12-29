//! The approximated functions, each within its derived bound of an `f64` oracle.

use super::super::trig::TWO_OVER_PI;
use super::super::*;

/// Ulps between `got` and the exact value `want` (an f64), in units of
/// `got`'s binade.
fn ulps(got: f32, want: f64) -> f64 {
    let ulp = f32::from_bits((got.abs().to_bits() & 0x7f80_0000).max(0x0080_0000)) as f64
        * f64::powi(2.0, -23);
    (got as f64 - want).abs() / ulp
}

/// Every input's result within `bound` of the exact value, relative (the
/// bound derived on the program); the worst case is reported in ulps.
fn sweep(kind: u32, xs: impl Iterator<Item = f32>, exact: fn(f64) -> f64, bound: f64) {
    let xs: Vec<f32> = xs.collect();
    let mut worst = (0.0, 0.0f32);
    for chunk in xs.chunks(1024) {
        let mut a = chunk.to_vec();
        a.resize(1024, 1.0);
        let got = reference(kind, 0.0, &a, None, 32, 32);
        for (x, g) in chunk.iter().zip(&got) {
            let w = exact(*x as f64);
            if w.is_nan() {
                assert!(g.is_nan(), "kind {kind:#x}({x}): {g}");
            } else if w.is_infinite()
                || w.abs() < f32::MIN_POSITIVE as f64
                || w.abs() > f32::MAX as f64
            {
                let want = if w.abs() < f32::MIN_POSITIVE as f64 {
                    0.0
                } else {
                    w.signum() * f64::INFINITY
                };
                assert_eq!(*g as f64, want, "kind {kind:#x}({x:e})");
            } else {
                let u = ulps(*g, w);
                if u > worst.0 {
                    worst = (u, *x);
                }
                let rel = (*g as f64 - w).abs() / w.abs();
                assert!(
                    rel <= bound,
                    "kind {kind:#x}({x:e}) = {g:e}, exact {w:e}: {rel:e} ({u:.2} ulps)"
                );
            }
        }
    }
    println!(
        "kind {kind:#x}: worst {:.3} ulps at {:e} over {} inputs",
        worst.0,
        worst.1,
        xs.len()
    );
}

fn grid(lo: f32, hi: f32, n: usize) -> impl Iterator<Item = f32> {
    (0..n).map(move |i| lo + (hi - lo) * (i as f32 / n as f32))
}

#[test]
fn exp_is_within_its_derived_bound() {
    let specials = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        88.7,
        88.73,
        f32::from_bits(0x42b1_7217),
        f32::from_bits(0x42b1_7218),
        f32::from_bits(0x42b1_7219),
        f32::from_bits(0xc2ae_ac4f),
        f32::from_bits(0xc2ae_ac50),
        f32::from_bits(0xc2ae_ac51),
        -87.3,
        -87.4,
        -100.0,
        100.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    sweep(
        kind_sfpu::EXP,
        grid(-87.3, 88.7, 60_000)
            .chain(grid(-0.01, 0.01, 4096))
            .chain(specials),
        f64::exp,
        EXP_BOUND,
    );
}

#[test]
fn log_is_within_its_derived_bound() {
    let specials = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        0.5,
        1.0e-40,
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
    ];
    let ln = |x: f64| {
        if x == 0.0 || x.abs() < f32::MIN_POSITIVE as f64 {
            f64::NEG_INFINITY
        } else {
            x.ln()
        }
    };
    sweep(
        kind_sfpu::LOG,
        grid(1.0e-6, 3.0, 40_000)
            .chain(grid(0.7, 1.45, 20_000))
            .chain((0..20_000).map(|i| f32::from_bits(0x0080_0000 + i * 106_000)))
            .chain(specials),
        ln,
        LOG_BOUND,
    );
}

/// Every binade of positive normals, `n` mantissas each.
fn binades(n: u32) -> impl Iterator<Item = f32> {
    (1..255u32).flat_map(move |e| {
        (0..n).map(move |k| f32::from_bits((e << 23) | (k * (0x7f_ffff / n.max(1)))))
    })
}

/// Every binade, so the large inputs whose Newton steps once flushed
/// (`Program::recip`, `|x| > 2^100`) are held as the rest are.
#[test]
fn recip_is_within_one_ulp_in_every_binade() {
    let r = |x: f64| {
        if (1.0 / x).abs() < f32::MIN_POSITIVE as f64 {
            0.0
        } else {
            1.0 / x
        }
    };
    sweep(
        kind_sfpu::RECIP,
        binades(256).chain(binades(64).map(|x| -x)),
        r,
        1.5 / 8_388_608.0,
    );
}

/// Quotients across the whole range, the smallest normal ones included:
/// `divide`'s correction `(a - b q) y` is the quotient's error times `a/b`,
/// so it too could fall below `2^-126`.
#[test]
fn division_is_within_one_ulp_down_to_the_smallest_quotients() {
    let mut worst = 0.0f64;
    for (ai, bi) in [(0u32, 0u32), (0x3f80_0000, 0), (0x0100_0000, 0x3f80_0000)] {
        let b: Vec<f32> = binades(4).skip(bi as usize % 7).take(1024).collect();
        let mut b = b;
        b.resize(1024, 3.0);
        let a: Vec<f32> = (0..1024)
            .map(|i| f32::from_bits(ai.max(0x0080_0000) + (i as u32) * 0x0007_ffff))
            .collect();
        let got = reference(kind_sfpu::DIV, 0.0, &a, Some(&b), 32, 32);
        for i in 0..1024 {
            let q = a[i] as f64 / b[i] as f64;
            if q.abs() < f32::MIN_POSITIVE as f64 || q.abs() > f32::MAX as f64 {
                continue;
            }
            let rel = (got[i] as f64 - q).abs() / q.abs();
            worst = worst.max(rel);
            assert!(
                rel <= 1.5 / 8_388_608.0,
                "{:e} / {:e} = {:e}, exact {q:e}: {rel:e}",
                a[i],
                b[i],
                got[i]
            );
        }
    }
    println!("division: worst {:.3} ulps", worst * 8_388_608.0);
}

/// `powf`'s special values, every pairing of special bases and exponents,
/// exactly as the host's `powf` has them (the sign of a zero or infinity
/// included); finite results within [`pow_bound`] of the exact power.
/// Random pairs over the ranges where the result is normal too. A denormal
/// base is flushed first (numerics row D), as the device's arithmetic does.
#[test]
fn pow_has_powf_s_special_values_and_is_within_its_bound() {
    let ftz = |x: f32| {
        if x != 0.0 && x.abs() < f32::MIN_POSITIVE {
            f32::from_bits(x.to_bits() & 0x8000_0000)
        } else {
            x
        }
    };
    let xs = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        2.0,
        -2.0,
        0.5,
        -0.5,
        3.0,
        -3.0,
        10.0,
        -10.0,
        1.0e-30,
        -1.0e-30,
        1.0e30,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MAX,
        f32::MIN_POSITIVE,
        0.9999,
        1.0001,
    ];
    let ys = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        2.0,
        3.0,
        -2.0,
        -3.0,
        0.5,
        -0.5,
        2.5,
        -2.5,
        1.0e10,
        8_388_609.0,
        16_777_216.0,
        -8_388_609.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.1,
        100.0,
        -100.0,
    ];
    let mut pairs: Vec<(f32, f32)> = xs
        .iter()
        .flat_map(|&x| ys.iter().map(move |&y| (x, y)))
        .collect();
    let mut st = 0x2545_f491u32;
    let mut rnd = || {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        st as f32 / u32::MAX as f32
    };
    for _ in 0..20_000 {
        let x = rnd() * 20.0 - 10.0;
        let y = rnd() * 16.0 - 8.0;
        pairs.push((x, y));
        pairs.push((x, y.round()));
        pairs.push((rnd() * 1.0e3, rnd() * 25.0 - 12.5));
    }
    let mut worst = 0.0f64;
    for chunk in pairs.chunks(1024) {
        let mut x: Vec<f32> = chunk.iter().map(|p| p.0).collect();
        let mut y: Vec<f32> = chunk.iter().map(|p| p.1).collect();
        x.resize(1024, 1.0);
        y.resize(1024, 1.0);
        let got = pow_reference(&x, Some(&y), 0.0, 32, 32);
        for (i, &(xi, yi)) in chunk.iter().enumerate() {
            let host = ftz(xi).powf(yi);
            let g = got[i];
            let what = format!(
                "pow({xi:e}, {yi:e}) = {g:e} ({:#010x}), powf {host:e}",
                g.to_bits()
            );
            if host.is_nan() {
                assert!(g.is_nan(), "{what}");
            } else if g.is_nan() {
                panic!("{what}: NaN where the host has a value");
            } else if host.is_infinite() || host == 0.0 || host.abs() < f32::MIN_POSITIVE {
                // The exact power is infinite or flushes: the device's
                // must be too, with its sign -- except within the bound of
                // the range's ends, where either side may round over.
                let exact = (ftz(xi) as f64).powf(yi as f64);
                let edge = exact.is_finite()
                    && exact != 0.0
                    && ((exact.abs() / f32::MAX as f64 - 1.0).abs() < 2.0 * pow_bound(xi, yi)
                        || (exact.abs() / f32::MIN_POSITIVE as f64 - 1.0).abs()
                            < 2.0 * pow_bound(xi, yi)
                        || exact.abs() < f32::MIN_POSITIVE as f64);
                if !edge {
                    let want = if host.is_infinite() {
                        host
                    } else {
                        f32::from_bits(host.to_bits() & 0x8000_0000)
                    };
                    assert_eq!(g.to_bits(), want.to_bits(), "{what}");
                }
            } else {
                let exact = (ftz(xi) as f64).powf(yi as f64);
                let rel = (g as f64 - exact).abs() / exact.abs();
                // Within the bound of the range's ends either side may
                // round over: `e^z` saturates at the threshold `exp`
                // draws.
                let b2 = 1.0 + 2.0 * pow_bound(xi, yi);
                if exact.abs() * b2 > f32::MAX as f64 || exact.abs() < f32::MIN_POSITIVE as f64 * b2
                {
                    continue;
                }
                worst = worst.max(rel / pow_bound(xi, yi));
                assert!(
                    rel <= pow_bound(xi, yi),
                    "{what}: {rel:e} against {:e}",
                    pow_bound(xi, yi)
                );
                assert_eq!(
                    g.is_sign_negative(),
                    host.is_sign_negative(),
                    "{what}: sign"
                );
            }
        }
    }
    println!("pow: worst {worst:.3} of the bound");
    // A scalar exponent, by the same stages.
    let x: Vec<f32> = (0..1024)
        .map(|i| xs[i % xs.len()] * (1.0 + i as f32 / 1024.0))
        .collect();
    for s in [2.5f32, -0.5, 3.0, 0.0, f32::NAN, f32::INFINITY] {
        let got = pow_reference(&x, None, s, 32, 32);
        let viat = pow_reference(&x, Some(&vec![s; 1024]), 0.0, 32, 32);
        let b = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(b(&got), b(&viat), "a scalar exponent {s} is a tensor of it");
    }
}

#[test]
fn expm1_is_within_its_derived_bound() {
    let specials = [
        0.0,
        -0.0,
        1.0e-30,
        -1.0e-30,
        1.0e-7,
        0.3466,
        -0.3466,
        0.3467,
        1.0,
        -1.0,
        -17.9,
        -18.0,
        -18.1,
        88.38,
        88.7,
        f32::from_bits(0x42b1_7217),
        f32::from_bits(0x42b1_7218),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    sweep(
        kind_sfpu::EXPM1,
        grid(-18.0, 88.7, 60_000)
            .chain(grid(-1.0, 1.0, 20_000))
            .chain(binades(32).filter(|x| *x < 88.0 && *x > 1.0e-30))
            .chain(
                binades(32)
                    .filter(|x| *x < 18.0 && *x > 1.0e-30)
                    .map(|x| -x),
            )
            .chain(specials),
        f64::exp_m1,
        EXPM1_BOUND,
    );
}

#[test]
fn sigmoid_is_within_its_derived_bound() {
    let specials = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        20.0,
        -20.0,
        87.0,
        -87.0,
        -88.0,
        -103.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let sig = |x: f64| {
        let v = if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            x.exp() / (1.0 + x.exp())
        };
        // A value the device's exponential flushes.
        if (-x).exp() > f32::MAX as f64 * 1.000001 || x < -87.33 {
            0.0
        } else {
            v
        }
    };
    sweep(
        kind_sfpu::SIGMOID,
        grid(-87.0, 30.0, 60_000)
            .chain(grid(-1.0, 1.0, 20_000))
            .chain(specials),
        sig,
        SIGMOID_BOUND,
    );
}

#[test]
fn tanh_is_within_its_derived_bound() {
    let specials = [
        0.0,
        -0.0,
        2.4e-4,
        -2.4e-4,
        2.45e-4,
        0.5,
        9.0,
        9.01,
        9.02,
        20.0,
        -20.0,
        f32::MIN_POSITIVE,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    sweep(
        kind_sfpu::TANH,
        grid(-10.0, 10.0, 60_000)
            .chain(grid(-0.01, 0.01, 20_000))
            .chain(binades(64).filter(|x| *x < 10.0).flat_map(|x| [x, -x]))
            .chain(specials),
        f64::tanh,
        TANH_BOUND,
    );
}

/// The switch to `x` itself (`2^-12`), the large branch (88), `expm1`'s own
/// overflow edge (88.72) and the result's (89.4159), every binade.
fn hyperbolic_inputs() -> impl Iterator<Item = f32> {
    let specials = [
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        f32::from_bits(0x397f_ffff),
        f32::from_bits(0x3980_0000),
        0.5,
        1.0,
        9.0,
        87.99,
        88.0,
        88.38,
        88.72,
        f32::from_bits(0x42b1_7218),
        89.41,
        89.4159,
        89.416,
        89.42,
        100.0,
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
    ];
    grid(-90.0, 90.0, 60_000)
        .chain(grid(-1.0, 1.0, 20_000))
        .chain(binades(32).filter(|x| *x < 90.0))
        .chain(specials)
        .flat_map(|x| [x, -x])
}

#[test]
fn sinh_is_within_its_derived_bound() {
    sweep(kind_sfpu::SINH, hyperbolic_inputs(), f64::sinh, SINH_BOUND);
}

#[test]
fn cosh_is_within_its_derived_bound() {
    sweep(kind_sfpu::COSH, hyperbolic_inputs(), f64::cosh, COSH_BOUND);
}

/// The switches to `x` itself (`2^-12`) and to `ln(2a)` (`2^12`), every
/// binade to `f32::MAX`, the edges of `acosh`'s and `atanh`'s domains.
fn inverse_hyperbolic_inputs() -> impl Iterator<Item = f32> {
    let one = 1.0f32.to_bits();
    let specials = [
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        f32::from_bits(0x397f_ffff),
        f32::from_bits(0x3980_0000),
        0.5,
        f32::from_bits(one - 1),
        1.0,
        f32::from_bits(one + 1),
        2.0,
        f32::from_bits(0x457f_ffff),
        4096.0,
        f32::from_bits(0x4580_0001),
        16_777_216.0,
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
    ];
    grid(-4.0, 4.0, 40_000)
        .chain(grid(0.99, 1.01, 10_000))
        .chain(grid(-1.0, 1.0, 20_000))
        .chain(binades(32))
        .chain(specials)
        .flat_map(|x| [x, -x])
}

#[test]
fn asinh_is_within_its_derived_bound() {
    sweep(
        kind_sfpu::ASINH,
        inverse_hyperbolic_inputs(),
        f64::asinh,
        ASINH_BOUND,
    );
}

#[test]
fn acosh_is_within_its_derived_bound() {
    sweep(
        kind_sfpu::ACOSH,
        inverse_hyperbolic_inputs(),
        f64::acosh,
        ACOSH_BOUND,
    );
}

#[test]
fn atanh_is_within_its_derived_bound() {
    sweep(
        kind_sfpu::ATANH,
        inverse_hyperbolic_inputs(),
        f64::atanh,
        ATANH_BOUND,
    );
}

#[test]
fn log_sigmoid_is_within_its_derived_bound() {
    let specials = [
        0.0,
        -0.0,
        1.0e-30,
        -1.0e-30,
        1.0,
        -1.0,
        17.0,
        -17.0,
        87.0,
        87.3,
        87.4,
        -87.4,
        -100.0,
        1.0e30,
        -1.0e30,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let ls = |x: f64| {
        if x >= 0.0 {
            -(-x).exp().ln_1p()
        } else {
            x - x.exp().ln_1p()
        }
    };
    sweep(
        kind_sfpu::LOG_SIGMOID,
        grid(-90.0, 90.0, 60_000)
            .chain(grid(-1.0, 1.0, 20_000))
            .chain(binades(32).flat_map(|x| [x, -x]))
            .chain(specials),
        ls,
        LOG_SIGMOID_BOUND,
    );
}

/// The floats nearest a multiple of `pi/2`, in order (`|g|` from
/// `2^-29.86`): the [`trig_reduce`] inputs whose `r` cancels most.
const HARDEST_REDUCTIONS: [u32; 12] = [
    0x6f79_be45,
    0x50a3_e87f,
    0x6ff9_be45,
    0x5123_e87f,
    0x437c_e5f1,
    0x7079_be45,
    0x6a19_76f1,
    0x53b1_46a6,
    0x6589_8498,
    0x51a3_e87f,
    0x43fc_e5f1,
    0x7758_4625,
];

/// The 100-bit window of `2/pi` from bit `E - 151`: `|g|` of `a = M
/// 2^(E-150)` (`a (2/pi) = q + g`) is [`reduction_distance`]'s, exactly
/// but for the bits past the window (below `2^-74`).
fn reduction_window(e: i64) -> u128 {
    let bit = |k: i64| -> u128 {
        if k < 1 {
            0
        } else {
            let i = (k - 1) as usize;
            ((TWO_OVER_PI[i / 24] >> (23 - i % 24)) & 1) as u128
        }
    };
    (0..100).fold(0u128, |w, i| (w << 1) | bit(e - 151 + i))
}

fn reduction_distance(w: u128, bits: u32) -> f64 {
    let m = (bits & 0x7f_ffff | 0x80_0000) as u128;
    let one = 1u128 << 98;
    let fr = (m * w) & (one - 1);
    (fr.min(one - fr)) as f64 / one as f64
}

/// The premise of [`trig_reduce`]'s bound: no float from `pi/4` is nearer
/// a multiple of `pi/2` than `16367173 2^72`, `|g| = 2^-29.86` -- every
/// float scanned in a release build, every 1024th mantissa in a debug one
/// (where the twelve hardest are checked by name).
#[test]
fn no_float_reduces_closer_than_the_hardest() {
    let step = if cfg!(debug_assertions) { 1024 } else { 1 };
    let start = std::f32::consts::FRAC_PI_4.to_bits();
    let mut worst = (f64::MAX, 0u32);
    for e in 126..255u32 {
        let w = reduction_window(e as i64);
        let named = HARDEST_REDUCTIONS.into_iter().filter(|b| b >> 23 == e);
        for bits in ((e << 23)..((e + 1) << 23)).step_by(step).chain(named) {
            if bits < start {
                continue;
            }
            let g = reduction_distance(w, bits);
            if g < worst.0 {
                worst = (g, bits);
            }
        }
    }
    assert_eq!(worst.1, HARDEST_REDUCTIONS[0], "{worst:?}");
    assert!(worst.0 > f64::powf(2.0, -29.87), "{worst:?}");
    let gs: Vec<f64> = HARDEST_REDUCTIONS
        .iter()
        .map(|b| reduction_distance(reduction_window((b >> 23) as i64), *b))
        .collect();
    assert!(gs.windows(2).all(|w| w[0] <= w[1]), "{gs:?}");
}

/// The switch to `x` itself (`2^-12`) and to the reduction (`pi/4`), the
/// first windows, every binade to `f32::MAX`, and the hardest reductions
/// with their neighbours.
fn trig_inputs() -> impl Iterator<Item = f32> {
    let q = std::f32::consts::FRAC_PI_4.to_bits();
    let specials = [
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        f32::from_bits(0x397f_ffff),
        f32::from_bits(0x3980_0000),
        f32::from_bits(q - 1),
        f32::from_bits(q),
        f32::from_bits(q + 1),
        std::f32::consts::FRAC_PI_2,
        std::f32::consts::PI,
        std::f32::consts::TAU,
        1.0e5,
        1.0e10,
        16_777_216.0,
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
    ];
    let hardest = HARDEST_REDUCTIONS
        .into_iter()
        .flat_map(|b| (b - 8..=b + 8).map(f32::from_bits));
    grid(-12.6, 12.6, 60_000)
        .chain(grid(-1.0e4, 1.0e4, 20_000))
        .chain(binades(64))
        .chain(specials)
        .chain(hardest)
        .flat_map(|x| [x, -x])
}

#[test]
fn sin_is_within_its_derived_bound() {
    sweep(kind_sfpu::SIN, trig_inputs(), libm::sin, SIN_BOUND);
}

#[test]
fn cos_is_within_its_derived_bound() {
    sweep(kind_sfpu::COS, trig_inputs(), libm::cos, COS_BOUND);
}

#[test]
fn tan_is_within_its_derived_bound() {
    sweep(kind_sfpu::TAN, trig_inputs(), libm::tan, TAN_BOUND);
}

#[test]
fn atan_is_within_its_derived_bound() {
    let specials = [
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        f32::from_bits(0x397f_ffff),
        f32::from_bits(0x3980_0000),
        f32::from_bits(0x3f7f_ffff),
        1.0,
        f32::from_bits(0x3f80_0001),
        16_777_216.0,
        f32::from_bits(0x7e7f_ffff),
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
    ];
    sweep(
        kind_sfpu::ATAN,
        grid(-50.0, 50.0, 40_000)
            .chain(grid(-1.0, 1.0, 40_000))
            .chain(grid(0.98, 1.02, 10_000))
            .chain(binades(64))
            .chain(specials)
            .flat_map(|x| [x, -x]),
        libm::atan,
        ATAN_BOUND,
    );
}

/// The switches to `x` itself (`2^-12`) and to the root (0.7), the ends
/// of the domain and beyond.
fn arc_inputs() -> impl Iterator<Item = f32> {
    let (sw, one) = (0.7f32.to_bits(), 1.0f32.to_bits());
    let specials = [
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        f32::from_bits(0x397f_ffff),
        f32::from_bits(0x3980_0000),
        0.5,
        f32::from_bits(sw - 1),
        f32::from_bits(sw),
        f32::from_bits(sw + 1),
        f32::from_bits(one - 2),
        f32::from_bits(one - 1),
        1.0,
        f32::from_bits(one + 1),
        2.0,
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
    ];
    grid(-1.0, 1.0, 80_000)
        .chain(grid(0.999, 1.0, 10_000))
        .chain(grid(0.69, 0.71, 10_000))
        .chain(binades(64).filter(|x| *x < 1.0))
        .chain(specials)
        .flat_map(|x| [x, -x])
}

#[test]
fn asin_is_within_its_derived_bound() {
    sweep(kind_sfpu::ASIN, arc_inputs(), libm::asin, ASIN_BOUND);
}

#[test]
fn acos_is_within_its_derived_bound() {
    sweep(kind_sfpu::ACOS, arc_inputs(), libm::acos, ACOS_BOUND);
}

/// `atan2` over every pairing of signed specials -- as `f32::atan2` but for
/// a denormal operand, which the device reads as a zero of its sign (and
/// `f32::atan2` of the flushed pair is the answer) -- and over pairs across
/// every binade and the four quadrants, within [`ATAN2_BOUND`] of
/// `libm::atan2` in `f64`.
#[test]
fn atan2_has_ieee_s_special_values_and_is_within_its_bound() {
    let ftz = |x: f32| {
        if x != 0.0 && x.abs() < f32::MIN_POSITIVE {
            f32::from_bits(x.to_bits() & 0x8000_0000)
        } else {
            x
        }
    };
    let mags = [
        0.0f32,
        1.0e-40,
        f32::MIN_POSITIVE,
        1.0e-30,
        0.5,
        1.0,
        2.0,
        1.0e30,
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
    ];
    let signed: Vec<f32> = mags.iter().flat_map(|m| [*m, -*m]).collect();
    let mut pairs: Vec<(f32, f32)> = signed
        .iter()
        .flat_map(|&y| signed.iter().map(move |&x| (y, x)))
        .collect();
    let mut st = 0x2545_f491u32;
    let mut rnd = || {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        st
    };
    for _ in 0..60_000 {
        let (a, b) = (rnd(), rnd());
        // Any finite normal, or within a few binades of each other.
        let y = f32::from_bits(a % 0x7f00_0000 + 0x0080_0000);
        let x = if b % 2 == 0 {
            f32::from_bits(b % 0x7f00_0000 + 0x0080_0000)
        } else {
            y * (1.0 + (b >> 8) as f32 / 16_777_216.0 * 8.0)
        };
        let (sy, sx) = (rnd() % 2 == 0, rnd() % 2 == 0);
        pairs.push((if sy { -y } else { y }, if sx { -x } else { x }));
    }
    let u = 1.0 / 16_777_216.0;
    let mut worst = 0.0f64;
    for chunk in pairs.chunks(1024) {
        let mut y: Vec<f32> = chunk.iter().map(|p| p.0).collect();
        let mut x: Vec<f32> = chunk.iter().map(|p| p.1).collect();
        y.resize(1024, 1.0);
        x.resize(1024, 1.0);
        let got = reference(kind_sfpu::ATAN2, 0.0, &y, Some(&x), 32, 32);
        for (i, &(y, x)) in chunk.iter().enumerate() {
            let (fy, fx) = (ftz(y), ftz(x));
            let g = got[i];
            let want = fy.atan2(fx);
            let what = format!("atan2({y:e}, {x:e}) = {g:e}, f32::atan2 {want:e}");
            if want.is_nan() {
                assert!(g.is_nan(), "{what}");
                continue;
            }
            let w = libm::atan2(fy as f64, fx as f64);
            if w == 0.0 || w.abs() < f32::MIN_POSITIVE as f64 {
                // The zeros' signs, and a quotient below the normals
                // flushed to one.
                assert_eq!(g.to_bits() & 0x7fff_ffff, 0, "{what}");
                assert_eq!(g.is_sign_negative(), want.is_sign_negative(), "{what}");
                continue;
            }
            let rel = (g as f64 - w).abs() / w.abs();
            worst = worst.max(rel);
            assert!(rel <= ATAN2_BOUND, "{what}: {:.2}u", rel / u);
        }
    }
    println!("atan2: worst {:.3}u over {} pairs", worst / u, pairs.len());
}

/// A NaN of either sign and any payload comes out a NaN from every
/// approximation: `SFPABS` leaves a negative NaN negative, which made
/// `exp(-NaN)` `0` and `recip(-NaN)` `-inf` until 10.2e masked the sign.
#[test]
fn every_approximation_keeps_a_nan_of_either_sign() {
    let nans = [
        0x7fc0_0000u32,
        0xffc0_0000,
        0x7f80_0001,
        0xff80_0001,
        0xffff_ffff,
        0x7fff_ffff,
    ];
    let a: Vec<f32> = (0..1024)
        .map(|i| f32::from_bits(nans[i % nans.len()]))
        .collect();
    for kind in (0x100..=kind_sfpu::LAST)
        .filter(|&k| accuracy(k) == Accuracy::Approximate && operands(k) == Some(Operands::Unary))
    {
        let got = reference(kind, 0.5, &a, None, 32, 32);
        for (i, g) in got.iter().enumerate() {
            assert!(
                g.is_nan(),
                "kind {kind:#x}({:#010x}) = {g:e}",
                a[i].to_bits()
            );
        }
    }
}

/// The two measured parts of each fit's error, over every float of its
/// interval (every 64th in a debug build): the fit -- the `f32`
/// coefficients' series, summed exactly, against the function -- and its
/// evaluation -- the SFPU's Clenshaw sum (`fma_bh`) against that exact
/// sum. [`ERF_BOUND`] allows the erfc pieces 5.25u together,
/// [`ATAN_BOUND`] the atan piece [`ATAN_FIT_BOUND`].
#[test]
fn every_fit_and_its_evaluation_are_within_their_parts() {
    for piece in PIECES {
        let c = piece_cheb(piece);
        let (mid, half) = ((piece.hi + piece.lo) / 2.0, (piece.hi - piece.lo) / 2.0);
        let exact_sum = |a: f64| {
            let t = (a - mid) / half;
            let (mut b1, mut b2) = (0.0f64, 0.0f64);
            for k in (1..=piece.deg).rev() {
                let b0 = c[k] as f64 + 2.0 * t * b1 - b2;
                b2 = b1;
                b1 = b0;
            }
            c[0] as f64 + t * b1 - b2
        };
        // `[0, 1)` holds 2^30 floats: every 64th of them.
        let stride = match (piece.fit, cfg!(debug_assertions)) {
            (Fit::Erfcx, false) => 1,
            (Fit::Erfcx, true) => 64,
            (_, false) => 64,
            (_, true) => 4096,
        };
        let (lo, hi) = ((piece.lo as f32).to_bits(), (piece.hi as f32).to_bits());
        let (mut fit, mut eval) = (0.0f64, 0.0f64);
        for b in (lo..hi).step_by(stride) {
            let a = f32::from_bits(b);
            let s = exact_sum(a as f64);
            let f = piece.fit.eval(a as f64);
            fit = fit.max((s - f).abs() / f);
            eval = eval.max((piece_clenshaw_f32(piece, a) as f64 - s).abs() / s);
        }
        let u = 1.0 / 16_777_216.0;
        println!(
            "{piece:?}: fit {:.3}u, evaluation {:.3}u",
            fit / u,
            eval / u
        );
        // The erfc pieces: the evaluation's map rounding dominates the
        // first, the coefficients' rounding to `f32` the second's fit.
        let budget = match piece.fit {
            Fit::Erfcx => 5.25 * u,
            Fit::AtanSqrt => ATAN_FIT_BOUND,
            Fit::AsinSqrt => ASIN_FIT_BOUND,
        };
        assert!(
            fit + eval < budget,
            "{piece:?}: fit {fit:e}, evaluation {eval:e}"
        );
    }
}

#[test]
fn erf_is_within_its_derived_bound() {
    let specials = [
        0.0,
        -0.0,
        0.4999,
        0.5,
        0.5001,
        1.0,
        -1.0,
        3.9199,
        3.92,
        3.9201,
        6.0,
        -6.0,
        1.0e-30,
        f32::MIN_POSITIVE,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    sweep(
        kind_sfpu::ERF,
        grid(-4.5, 4.5, 80_000)
            .chain(grid(-0.6, 0.6, 20_000))
            .chain(
                binades(64)
                    .filter(|x| *x < 5.0 && *x > 1.0e-30)
                    .flat_map(|x| [x, -x]),
            )
            .chain(specials),
        libm::erf,
        ERF_BOUND,
    );
}

/// `gelu` against the exact `0.5 x erfc(-x/sqrt 2)` (Flex's formula's
/// value), relative, over its whole range: the far negative side, where
/// Flex's `1 + erf` cancels, included.
#[test]
fn gelu_is_within_its_derived_bound() {
    let mut xs: Vec<f32> = grid(-13.5, 6.0, 80_000).collect();
    xs.extend(grid(-1.5, 1.5, 20_000));
    xs.extend(
        binades(48)
            .filter(|x| *x < 13.0 && *x > 1.0e-30)
            .flat_map(|x| [x, -x]),
    );
    xs.extend([
        0.0,
        -0.0,
        0.707,
        -0.707,
        0.708,
        5.5437,
        -5.5437,
        -13.15,
        -13.2,
        1.0e-30,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ]);
    let exact = |x: f64| 0.5 * x * libm::erfc(-x / std::f64::consts::SQRT_2);
    let mut worst = 0.0f64;
    for chunk in xs.chunks(1024) {
        let mut a = chunk.to_vec();
        a.resize(1024, 1.0);
        let got = gelu_reference(&a, None, 32, 32);
        for (x, g) in chunk.iter().zip(&got) {
            let w = exact(*x as f64);
            if x.is_nan() || *x == f32::NEG_INFINITY {
                assert!(g.is_nan(), "gelu({x}) = {g}");
            } else if w.is_infinite() {
                assert_eq!(*g as f64, w, "gelu({x})");
            } else if w.abs() < f32::MIN_POSITIVE as f64 {
                assert_eq!(*g, 0.0, "gelu({x:e}) = {g:e}: a denormal flushes");
            } else {
                let rel = (*g as f64 - w).abs() / w.abs();
                worst = worst.max(rel);
                assert!(
                    rel <= GELU_BOUND,
                    "gelu({x:e}) = {g:e}, exact {w:e}: {rel:e}"
                );
            }
        }
    }
    println!("gelu: worst {:.3} ulps", worst * 8_388_608.0);
}

#[test]
fn gelu_backward_is_within_its_derived_bound() {
    let xs: Vec<f32> = grid(-13.0, 6.0, 60_000)
        .chain(grid(-1.0, 0.0, 20_000))
        .collect();
    let exact = |x: f64| {
        let phi = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
        0.5 * libm::erfc(-x / std::f64::consts::SQRT_2) + x * phi
    };
    let mut worst = 0.0f64;
    for chunk in xs.chunks(1024) {
        let mut a = chunk.to_vec();
        a.resize(1024, 1.0);
        let g: Vec<f32> = (0..1024).map(|i| [1.0f32, -2.5, 0.125][i % 3]).collect();
        let got = gelu_reference(&a, Some(&g), 32, 32);
        for i in 0..chunk.len() {
            let w = g[i] as f64 * exact(a[i] as f64);
            let err = (got[i] as f64 - w).abs();
            let bound = gelu_backward_bound(a[i], g[i]);
            if w.abs() < f32::MIN_POSITIVE as f64 {
                continue;
            }
            worst = worst.max(err / bound);
            assert!(
                err <= bound,
                "gelu'({:e}) * {} = {:e}, exact {w:e}: {err:e} > {bound:e}",
                a[i],
                g[i],
                got[i]
            );
        }
    }
    println!("gelu_backward: worst {worst:.3} of the bound");
}

#[test]
fn sqrt_is_within_one_ulp() {
    let specials = [
        0.0,
        -0.0,
        1.0,
        4.0,
        -1.0,
        1.0e-40,
        -1.0e-40,
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    // Flushed: a positive denormal's root is `+0`; a negative one is NaN.
    let root = |x: f64| {
        if x > 0.0 && x < f32::MIN_POSITIVE as f64 {
            0.0
        } else {
            x.sqrt()
        }
    };
    // One ulp of the correctly rounded root is at most 1.5 ulps of the
    // exact one: `1.5 * 2^-23` relative.
    sweep(
        kind_sfpu::SQRT,
        binades(256).chain(grid(0.0, 16.0, 20_000)).chain(specials),
        root,
        1.5 / 8_388_608.0,
    );
}

#[test]
fn rsqrt_is_within_its_derived_bound() {
    let specials = [0.0, -0.0, 1.0, 4.0, f32::MAX, f32::INFINITY, f32::NAN, -2.0];
    let r = |x: f64| {
        if x == 0.0 || (x > 0.0 && x < f32::MIN_POSITIVE as f64) {
            f64::INFINITY.copysign(x)
        } else {
            1.0 / x.sqrt()
        }
    };
    sweep(
        kind_sfpu::RSQRT,
        binades(256).chain(grid(0.01, 16.0, 20_000)).chain(specials),
        r,
        RSQRT_BOUND,
    );
}

#[test]
fn log1p_is_within_its_derived_bound() {
    // Denormal inputs come back as themselves (`log1p(x) = x` there, bits
    // and all), which the sweep's flush-to-zero rule would refuse; the
    // smallest normals are in.
    let specials = [
        0.0,
        -0.0,
        -1.0,
        -2.0,
        1.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        5.9604645e-8,
        -5.9604645e-8,
        1.0e-7,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    sweep(
        kind_sfpu::LOG1P,
        grid(-0.999, 3.0, 40_000)
            .chain(grid(-1.0e-3, 1.0e-3, 20_000))
            .chain(binades(64).filter(|x| *x > 1.0e-30))
            .chain(
                binades(64)
                    .filter(|x| *x > 1.0e-30 && *x < 0.99)
                    .map(|x| -x),
            )
            .chain(specials),
        f64::ln_1p,
        LOG1P_BOUND,
    );
}
