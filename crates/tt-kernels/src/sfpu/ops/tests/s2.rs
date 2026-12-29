//! The exact element-wise ops over every pairing of special values.

use super::super::kind_sfpu::*;
use super::super::*;

/// Both zeros, both infinities, NaNs of either sign with payloads,
/// denormals, the extremes, and ordinary values: every pairing of them
/// lands in one 32x32 tile.
const SPECIALS: [u32; 16] = [
    0x0000_0000,
    0x8000_0000,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_1234,
    0xffc0_0001,
    0x0000_0001,
    0x8040_0000,
    0x7f7f_ffff,
    0x0080_0000,
    0x3f80_0000,
    0xbf80_0000,
    0x4000_0000,
    0xbf00_0000,
    0x3e4c_cccd,
    0xc2c8_0000,
];

fn pairs() -> (Vec<f32>, Vec<f32>) {
    let a = (0..1024)
        .map(|i| f32::from_bits(SPECIALS[i % 16]))
        .collect();
    let b = (0..1024)
        .map(|i| f32::from_bits(SPECIALS[(i / 16) % 16]))
        .collect();
    (a, b)
}

fn b(x: bool) -> f32 {
    f32::from_bits(u32::from(x))
}

/// The SFPU's arithmetic flushes a denormal operand to a signed zero
/// before it computes (numerics row D): the host's arithmetic, so.
fn ftz(x: f32) -> f32 {
    if x != 0.0 && x.abs() < f32::MIN_POSITIVE {
        f32::from_bits(x.to_bits() & 0x8000_0000)
    } else {
        x
    }
}

/// The device's bits for the host's `want`: the same bits, or -- where
/// `products` says the op multiplies -- a flushed denormal's signed zero,
/// or any NaN for a NaN.
fn same(got: f32, want: f32, products: bool) -> bool {
    let (g, w) = (got.to_bits(), want.to_bits());
    g == w
        || (products && want.is_nan() && got.is_nan())
        || (products && want != 0.0 && want.abs() < f32::MIN_POSITIVE && g == w & 0x8000_0000)
}

fn check(kind: u32, scalars: [f32; 2], host: impl Fn(f32, f32) -> f32, products: bool) {
    let (a, bv) = pairs();
    let inputs: Vec<&[f32]> = match operands(kind).unwrap() {
        Operands::Unary => vec![&a],
        _ => vec![&a, &bv],
    };
    let got = reference_op(kind, scalars, Broadcast::None, &inputs, 32, 32);
    for i in 0..1024 {
        let want = host(a[i], bv[i]);
        assert!(
            same(got[i], want, products),
            "kind {kind:#x} {scalars:?}: ({:#010x}, {:#010x}) gave {:#010x}, the host {:#010x}",
            a[i].to_bits(),
            bv[i].to_bits(),
            got[i].to_bits(),
            want.to_bits()
        );
    }
}

/// The power-of-two scale kinds the accurate matmul slices with, against the one-line host
/// definitions, bit for bit on every special: zeros and denormals (`e = 0`), `f32::MAX`
/// (`e = 254`), infinities and NaNs (`e = 255`), and ordinary values of both signs.
#[test]
fn the_power_of_two_scale_kinds_are_the_exponent_field() {
    check(
        POW2_FLOOR,
        [0.0; 2],
        |x, _| f32::from_bits(x.to_bits() & 0x7f80_0000),
        false,
    );
    check(
        POW2_FLOOR_INV,
        [0.0; 2],
        |x, _| {
            let e = (x.to_bits() >> 23) & 0xff;
            f32::from_bits(if e >= 254 {
                0x0080_0000
            } else {
                (254 - e) << 23
            })
        },
        false,
    );
    // The meaning, on normal values: `x * inverse` lands in [1, 2), and `floor * inverse` is 1.
    let (a, _) = pairs();
    let inv = reference_op(POW2_FLOOR_INV, [0.0; 2], Broadcast::None, &[&a], 32, 32);
    let floor = reference_op(POW2_FLOOR, [0.0; 2], Broadcast::None, &[&a], 32, 32);
    let mut normal = 0;
    for i in 0..1024 {
        let e = (a[i].to_bits() >> 23) & 0xff;
        if (1..254).contains(&e) {
            let m = f64::from(a[i].abs()) * f64::from(inv[i]);
            assert!((1.0..2.0).contains(&m), "{:#x}: {m}", a[i].to_bits());
            assert_eq!(f64::from(floor[i]) * f64::from(inv[i]), 1.0);
            normal += 1;
        }
    }
    assert!(normal > 256, "the specials hold too few normal values");
}

#[test]
fn the_unary_ops_are_the_host_s_bit_for_bit() {
    check(NEG, [0.0; 2], |x, _| -x, false);
    check(ABS, [0.0; 2], |x, _| x.abs(), false);
    let sign = |x: f32| {
        if x.is_nan() {
            x
        } else if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            0.0
        }
    };
    check(SIGN, [0.0; 2], move |x, _| sign(x), false);
    for (lo, hi) in [(-1.0f32, 1.0f32), (0.0, 0.5), (-0.0, 0.0), (-2.0, -2.0)] {
        check(CLAMP, [lo, hi], move |x, _| x.clamp(lo, hi), false);
    }
    // Flex's `x.max(s)`, measured: a NaN on either side gives the other,
    // and equal values the scalar.
    let max = |x: f32, s: f32| {
        if s.is_nan() || x > s {
            x
        } else {
            s
        }
    };
    let min = |x: f32, s: f32| {
        if s.is_nan() || x < s {
            x
        } else {
            s
        }
    };
    for s in [0.0f32, -0.0, 1.0, -0.5, f32::NAN, f32::INFINITY] {
        check(CLAMP_MIN, [s, 0.0], move |x, _| max(x, s), false);
        check(CLAMP_MAX, [s, 0.0], move |x, _| min(x, s), false);
    }
    for ns in [0.01f32, -3.0, 0.0] {
        // The product of a flushed operand; the pass-through keeps `x`.
        let leaky = move |x: f32, _| if x >= 0.0 { x } else { ns * ftz(x) };
        check(LEAKY_RELU, [ns, 0.0], leaky, true);
    }
    for (al, be) in [(0.2f32, 0.5f32), (1.0 / 6.0, 0.5), (-1.0, 0.0)] {
        check(
            HARD_SIGMOID,
            [al, be],
            move |x, _| ftz(ftz(al * ftz(x)) + be).clamp(0.0, 1.0),
            true,
        );
    }
    let prelu = |x: f32, a: f32| if x >= 0.0 { x } else { ftz(a) * ftz(x) };
    check(PRELU, [0.0; 2], prelu, true);
    check(IS_NAN, [0.0; 2], |x, _| b(x.is_nan()), false);
    check(IS_INF, [0.0; 2], |x, _| b(x.is_infinite()), false);
}

#[test]
fn the_comparisons_are_ieee_s() {
    for (t, sk) in COMPARES {
        check(t, [0.0; 2], move |x, y| b(ieee_compare(t, x, y)), false);
        for s in [
            0.0f32,
            -0.0,
            1.0,
            -0.5,
            f32::NAN,
            f32::NEG_INFINITY,
            f32::from_bits(1),
        ] {
            check(sk, [s, 0.0], move |x, _| b(ieee_compare(t, x, s)), false);
        }
    }
}

#[test]
fn the_masks_pass_bits_through() {
    let (a, v) = pairs();
    let m: Vec<f32> = (0..1024).map(|i| b((i * 7) % 3 == 0)).collect();
    for value in [2.5f32, -0.0, f32::NAN] {
        let got = reference_op(MASK_FILL, [value, 0.0], Broadcast::None, &[&a, &m], 32, 32);
        for i in 0..1024 {
            let want = if m[i].to_bits() != 0 { value } else { a[i] };
            assert_eq!(got[i].to_bits(), want.to_bits(), "fill {i}");
        }
    }
    let got = reference_op(MASK_WHERE, [0.0; 2], Broadcast::None, &[&a, &m, &v], 32, 32);
    for i in 0..1024 {
        let want = if m[i].to_bits() != 0 { v[i] } else { a[i] };
        assert_eq!(got[i].to_bits(), want.to_bits(), "where {i}");
    }
}
