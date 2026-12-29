//! The nearest values a block-float group can hold.
//!
//! A group is 16 consecutive outputs under one exponent `e`; a datum is a sign and a magnitude
//! `m <= M` (127, 7 or 1), worth `m 2^(e - 127 - (width - 2))`. [`tt_layout::bfp`] packs any F32
//! group, but for BFP4 and BFP2 it cuts the low bits off (as the card's packer does), and it
//! always takes the largest value's exponent. Here each value is rounded to nearest and the
//! exponent is the one of least squared error: one higher lets a value just under a power of two
//! round up to it, one or more lower clamps the largest values and halves the others' step.
//!
//! The results are on the format's grid, so packing them is exact whichever exponent the packer
//! then takes: a smaller largest value only makes the packer's step finer by a power of two.

use tt_layout::bfp::BfpFormat;

/// Datums that share an exponent.
pub const GROUP: usize = 16;

/// Magnitude bits of `format`.
pub fn magnitude_bits(format: BfpFormat) -> u32 {
    match format {
        BfpFormat::Bfp8 => 7,
        BfpFormat::Bfp4 => 3,
        BfpFormat::Bfp2 => 1,
    }
}

/// Exponents tried under the group's own. A value clamped by `d` binades keeps at most `2^-d` of
/// itself, so on a group with anything large the error soon grows; sparse BFP2 groups are the ones
/// that go lowest.
const BELOW: i32 = 3;

/// The least biased exponent used: far above where a decoded datum would be subnormal (flushed by
/// the unpacker), far below any weight that matters.
const LEAST: i32 = 32;

/// `target`'s nearest representable values, into `out`; the squared error.
pub fn nearest(target: &[f32], format: BfpFormat, out: &mut [f32]) -> f32 {
    match format {
        BfpFormat::Bfp8 => nearest_bits::<7>(target, out),
        BfpFormat::Bfp4 => nearest_bits::<3>(target, out),
        BfpFormat::Bfp2 => nearest_bits::<1>(target, out),
    }
}

#[inline(always)]
fn nearest_bits<const BITS: i32>(target: &[f32], out: &mut [f32]) -> f32 {
    assert!(target.len() <= GROUP && target.len() == out.len());
    let n = target.len();
    let mut t = [0f32; GROUP];
    t[..n].copy_from_slice(target);
    let largest = t.iter().fold(0f32, |m, x| m.max(x.abs()));
    assert!(largest.is_finite(), "a non-finite weight");
    let own = (largest.to_bits() >> 23) as i32;
    let most = ((1 << BITS) - 1) as f32;
    let mut best = f32::INFINITY;
    let mut kept = [0f32; GROUP];
    for e in (own - BELOW).max(LEAST)..=(own + 1).clamp(LEAST, 254) {
        let step = f32::from_bits(((e - (BITS - 1)) as u32) << 23);
        let inverse = 1.0 / step;
        let mut candidate = [0f32; GROUP];
        let mut error = 0f32;
        for (c, &x) in candidate.iter_mut().zip(&t) {
            let m = (x.abs() * inverse + 0.5).floor().min(most);
            *c = (m * step).copysign(x);
            error += (x - *c) * (x - *c);
        }
        if error < best {
            (best, kept) = (error, candidate);
        }
    }
    for (o, k) in out.iter_mut().zip(kept) {
        // A zero has no sign once packed.
        *o = if k == 0.0 { 0.0 } else { k };
    }
    best
}

/// Every group of a `[_, cols]` matrix put on `format`'s grid by [`nearest`].
pub fn nearest_matrix(values: &[f32], cols: usize, format: BfpFormat) -> Vec<f32> {
    use rayon::prelude::*;
    let mut out = vec![0f32; values.len()];
    out.par_chunks_mut(cols)
        .zip(values.par_chunks(cols))
        .for_each(|(o, v)| {
            for (o, v) in o.chunks_mut(GROUP).zip(v.chunks(GROUP)) {
                nearest(v, format, o);
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tt_models::quant::{bfp_round_trip, Format};

    pub const FORMATS: [(BfpFormat, Format); 3] = [
        (BfpFormat::Bfp8, Format::Bfp8),
        (BfpFormat::Bfp4, Format::Bfp4),
        (BfpFormat::Bfp2, Format::Bfp2),
    ];

    /// Values a few binades apart, of every sign, with some zeros and lone outliers.
    fn weights(n: usize) -> Vec<f32> {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        (0..n)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                match i % 37 {
                    0 => 0.0,
                    1 => 6.0 * u,
                    _ => u * 2f32.powi((x % 4) as i32 - 6),
                }
            })
            .collect()
    }

    fn error(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
            .sum()
    }

    /// The claim the whole crate rests on: what is chosen here is what the card holds.
    #[test]
    fn a_nearest_group_packs_without_loss() {
        let v = weights(64 * 96);
        for (bfp, format) in FORMATS {
            let q = nearest_matrix(&v, 96, bfp);
            assert_eq!(bfp_round_trip(&q, 96, format), q, "{bfp:?}");
            assert_ne!(
                bfp_round_trip(&v, 96, format),
                v,
                "control: {bfp:?} is lossy"
            );
        }
    }

    #[test]
    fn no_group_is_further_off_than_the_packers() {
        let v = weights(16 * 4096);
        for (bfp, format) in FORMATS {
            let ours = nearest_matrix(&v, 16, bfp);
            let packers = bfp_round_trip(&v, 16, format);
            for ((v, a), b) in v.chunks(16).zip(ours.chunks(16)).zip(packers.chunks(16)) {
                assert!(error(v, a) <= error(v, b) * (1.0 + 1e-5), "{bfp:?} {v:?}");
            }
            let ratio = error(&v, &packers) / error(&v, &ours);
            eprintln!("{bfp:?}: the packer's squared error is {ratio:.2}x");
            if bfp != BfpFormat::Bfp8 {
                assert!(ratio > 1.0, "{bfp:?}: the packer truncates, yet {ratio}");
            }
        }
    }

    /// Against every magnitude and exponent there is, on groups short enough to enumerate.
    #[test]
    fn nearest_is_the_least_error_of_all_exponents() {
        let v = weights(16 * 512);
        for (bfp, _) in FORMATS {
            let bits = magnitude_bits(bfp) as i32;
            for t in v.chunks(16) {
                let mut out = [0f32; 16];
                nearest(t, bfp, &mut out);
                let brute = (90..140)
                    .map(|e| {
                        let step = 2f64.powi(e - 127 - (bits - 1));
                        t.iter()
                            .map(|&x| {
                                let m = (x.abs() as f64 / step).round();
                                let m = m.min(((1 << bits) - 1) as f64);
                                (x.abs() as f64 - m * step).powi(2)
                            })
                            .sum::<f64>()
                    })
                    .fold(f64::INFINITY, f64::min);
                let got = error(t, &out);
                assert!(
                    got <= brute * (1.0 + 1e-5) + 1e-20,
                    "{bfp:?}: {got} {brute} {t:?}"
                );
            }
        }
    }

    #[test]
    fn zeros_and_tiny_values_are_zeros() {
        for (bfp, _) in FORMATS {
            let mut out = [1f32; 16];
            nearest(&[-0.0; 16], bfp, &mut out);
            assert!(out.iter().all(|x| x.to_bits() == 0));
            nearest(&[1e-38; 16], bfp, &mut out);
            assert!(out.iter().all(|x| x.to_bits() == 0));
        }
    }
}
