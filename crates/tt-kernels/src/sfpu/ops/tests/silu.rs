//! Kinds that fuse an activation against the separate ops.

use super::super::*;

/// A tile of every special value (signed zeros, subnormals, infinities, NaN payloads,
/// `±f32::MAX`, sigmoid's saturation edges) among ordinary values in `[-24, 24)`.
fn tile(seed: u32) -> Vec<f32> {
    const SPECIAL: [u32; 16] = [
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x807f_ffff,
        0x0080_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0x7fc1_2345,
        0xffc0_0001,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x42b0_0000,
        0xc2b0_0000,
        0x42c8_0000,
        0xc2c8_0000,
    ];
    let mut s = seed | 1;
    (0..1024)
        .map(|i| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if i % 7 == 0 {
                f32::from_bits(SPECIAL[(s >> 8) as usize % SPECIAL.len()])
            } else {
                (s >> 8) as f32 / (1u32 << 24) as f32 * 48.0 - 24.0
            }
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `SILU` and `SILU_MUL` are `SIGMOID`, `MUL(x, s)` and `MUL(t, y)` run one by one, bit for
/// bit, as the programs run on the specification's functional model.
#[test]
fn the_fused_programs_are_the_separate_ops_bit_for_bit() {
    let one = |kind: u32, a: &[f32], b: Option<&[f32]>| reference(kind, 0.0, a, b, 32, 32);
    for seed in [1, 2, 3] {
        let (x, y) = (tile(seed), tile(seed + 100));
        let s = one(kind_sfpu::SIGMOID, &x, None);
        let t = one(kind::MUL, &x, Some(&s));
        let want = one(kind::MUL, &t, Some(&y));
        assert_eq!(
            bits(&one(kind_sfpu::SILU, &x, None)),
            bits(&t),
            "silu, seed {seed}"
        );
        assert_eq!(
            bits(&one(kind_sfpu::SILU_MUL, &x, Some(&y))),
            bits(&want),
            "silu_mul, seed {seed}"
        );
        // Control: the comparison sees a product's rounding. `(x y) s`, the same three
        // factors associated otherwise, differs somewhere.
        let other = one(kind::MUL, &one(kind::MUL, &x, Some(&y)), Some(&s));
        let differ = bits(&other)
            .iter()
            .zip(bits(&want))
            .filter(|(a, b)| **a != *b)
            .count();
        assert!(
            differ > 0,
            "control, seed {seed}: (x y) s is s x y everywhere"
        );
    }
}
