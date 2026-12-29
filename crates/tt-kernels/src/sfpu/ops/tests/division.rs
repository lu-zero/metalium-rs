//! Division and the reciprocal at the edges of the range.

use super::super::*;
use crate::sfpu::interp::Vector;
use crate::sfpu::kernel::{A_ROW, B_ROW, OUT_ROW};

/// Distance in ulps between two finite floats of the same sign.
fn ulps(a: f32, b: f32) -> u32 {
    (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs() as u32
}

fn normals(seed: u32) -> Vec<u32> {
    let mut s = seed | 1;
    (0..1024)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // Exponents well inside the range, so quotients and
            // reciprocals stay normal.
            (s & 0x8000_0000) | (((s >> 8) % 100 + 77) << 23) | (s & 0x7f_ffff)
        })
        .collect()
}

fn run(k: u32, s: f32, a: &[u32], b: &[u32]) -> Vec<u32> {
    let (_, math) = program(k, s).unwrap();
    let mut v = Vector::new();
    v.put_tile(A_ROW as usize, a);
    v.put_tile(B_ROW as usize, b);
    v.run(&math).unwrap_or_else(|e| panic!("kind {k:#x}: {e}"));
    v.tile(OUT_ROW as usize)
}

/// Within one ulp of the correctly rounded result (the bound derived on
/// `Program::recip` and `divide`), and the reported worst case.
#[test]
fn reciprocal_and_quotient_are_within_one_ulp() {
    let (a, b) = (normals(7), normals(11));
    let f = f32::from_bits;
    let recip = run(kind_sfpu::RECIP, 0.0, &a, &b);
    let div = run(kind_sfpu::DIV, 0.0, &a, &b);
    let div_s = run(kind_sfpu::DIV_SCALAR, -3.7, &a, &b);
    let (mut worst, mut exact) = (0, 0);
    for i in 0..1024 {
        for (got, want) in [
            (f(recip[i]), 1.0 / f(a[i])),
            (f(div[i]), f(a[i]) / f(b[i])),
            (f(div_s[i]), f(a[i]) / -3.7),
        ] {
            let d = ulps(got, want);
            assert!(
                d <= 1,
                "{got:e} vs {want:e}: {d} ulps (a {:#x} b {:#x})",
                a[i],
                b[i]
            );
            worst = worst.max(d);
            exact += usize::from(d == 0);
        }
    }
    println!("worst {worst} ulp; {exact} of 3072 correctly rounded");
}

/// The special cases, as IEEE has them (denormals aside: they flush).
#[test]
fn the_special_cases() {
    let f = f32::from_bits;
    let cases: [(f32, f32); 10] = [
        (1.0, 0.0),
        (1.0, -0.0),
        (-2.0, f32::INFINITY),
        (0.0, 0.0),
        (f32::INFINITY, f32::INFINITY),
        (f32::INFINITY, 2.0),
        (5.0, f32::NAN),
        (f32::NAN, 5.0),
        (0.0, 3.0),
        (1.0e-30, 1.0e20),
    ];
    let mut a = vec![1.0f32.to_bits(); 1024];
    let mut b = vec![1.0f32.to_bits(); 1024];
    for (i, (x, y)) in cases.iter().enumerate() {
        a[i] = x.to_bits();
        b[i] = y.to_bits();
    }
    let recip = run(kind_sfpu::RECIP, 0.0, &b, &a);
    let div = run(kind_sfpu::DIV, 0.0, &a, &b);
    for (i, (x, y)) in cases.iter().enumerate() {
        for (got, want, what) in [(f(recip[i]), 1.0 / y, "recip"), (f(div[i]), x / y, "div")] {
            // 1e-30 / 1e20 is denormal in IEEE and flushes here.
            let want = if want != 0.0 && want.abs() < f32::MIN_POSITIVE {
                0.0
            } else {
                want
            };
            if want.is_nan() {
                assert!(got.is_nan(), "{what} {x} / {y}: {got}");
            } else {
                assert_eq!(got, want, "{what} {x} / {y}");
                assert_eq!(
                    got.is_sign_negative(),
                    want.is_sign_negative(),
                    "{what} {x} / {y}: sign"
                );
            }
        }
    }
}
