//! The trigonometric functions, their inverses and the argument reduction, with the bounds they are held to.

use super::super::{Cond, Format, LReg, Program};
use super::binary::{divide, scale_large_divisor};
use super::erf::{clenshaw, split12, split12_host, Piece, ASIN_FIT, ATAN_FIT};
use super::power::sqrt_program;

/// `2/pi`'s bits after the point, 24 to an entry: fdlibm's `ipio2`, as
/// `libm`'s `rem_pio2_large` has them. 216 bits; [`trig_reduce`] reads to bit
/// 204. A wrong bit `k` moves `g` by up to `2^(E - 126 - k)`, so one to about
/// `k = 150` shows in `transcendental::sin_is_within_its_derived_bound`
/// (watched failing at `1.2e35` with bit 145 flipped); the later ones are
/// below `2^-40` in `g`, which no `f32` result can see.
pub(super) const TWO_OVER_PI: [u32; 9] = [
    0xA2F983, 0x6E4E44, 0x1529FC, 0x2757D1, 0xF534DD, 0xC0DB62, 0x95993C, 0x439041, 0xFE5163,
];

/// Limb `n` of [`trig_reduce`]'s table: bits `23n..23n + 23` of `2/pi`'s
/// expansion preceded by 25 zeros, so that limb 0 begins at bit `k = -24`
/// (`b_k` of `2/pi = sum b_k 2^-k`, `b_k = 0` for `k <= 0`).
fn two_over_pi_limb(n: u32) -> u32 {
    (23 * n..23 * n + 23).fold(0, |v, t| {
        let k = t as i64 - 25;
        let b = if k < 1 {
            0
        } else {
            let i = (k - 1) as usize;
            (TWO_OVER_PI[i / 24] >> (23 - i % 24)) & 1
        };
        (v << 1) | b
    })
}

/// [`sin_cos_program`]'s derived bound for `sin`, relative.
pub const SIN_BOUND: f64 = 2.2 / 16_777_216.0;
/// The same for `cos`.
pub const COS_BOUND: f64 = SIN_BOUND;

/// The reduction of `x` (in `L0`, raw bits; spilled at `spill`) by `pi/2`:
/// `|x| = (q + g) pi/2`, `q` an integer, `|g| <= 1/2`, into `r = |g| pi/2`
/// as `r_hi` (`L5`) + `r_lo` (`L4`), `|r_lo| <= ulp(r_hi)/2`, and `q mod 4`
/// with `g`'s sign in bit 31 into `spill + 64`. Every register scratch.
///
/// Payne and Hanek's, in exact fixed point, for every finite `a = |x| =
/// M 2^(E-150)` from `pi/4` (`M` the 24-bit mantissa, `E` the biased
/// exponent): `a (2/pi) = sum_k M b_k 2^(E-150-k)`, and the terms with `k <=
/// E - 152` are multiples of 4, so only the window `W` of 92 bits from `k =
/// E - 151` matters: `a (2/pi) = M W 2^-90 (mod 4)`, less the bits past the
/// window, under `M 2^-90 < 2^-66`. `W` is four 23-bit limbs `W3..W0` cut
/// from the table ([`two_over_pi_limb`]) at bit `t0 = E - 126` (`0..129`):
/// whole limbs `j = t0 div 23` by five conditional shifts, then the shift
/// within, `sh = t0 mod 23`, by funnelling neighbours. `M W mod 2^92`, as four
/// limbs, is `2^23 W + M' W` (`M = 2^23 + M'`): each `M' W_i` from
/// `SFPMUL24`'s two halves, then the carries; the lowest limb only adds below
/// `2^-67`, so it is left out. The top two bits are `q mod 4`, the 67 below
/// the fraction; from one half up `q + 1` and the fraction's complement (`1 -
/// F`, less `2^-67`), with the sign set.
///
/// Error: the window and the dropped limb, under `2^-65` in `g` together.
/// The closest float to a multiple of `pi/2` is `16367173 2^72`, `|g| =
/// 2^-29.86` (every float scanned; `transcendental::the_hardest_reductions_
/// are_within_their_bounds` holds it), so `g` is within `2^-35` of itself,
/// relative. Then `g` to `f32`s: three exact limb conversions, an exact
/// two-sum of the top two, the third added with one rounding (relative
/// `2^-47`), and `pi/2` as two `f32`s, the product Dekker's (12-bit halves:
/// `SFPMAD` is not fused, numerics row E) and the cross terms rounded once
/// each: `r` within `2^-34` of itself, relative -- `6e-11`, `0.001u`.
/// Below `pi/4`, `r = a` exactly and `q = 0`. Infinities and NaNs give a
/// value the caller replaces.
pub fn trig_reduce(p: &mut Program, spill: u32) {
    use LReg as R;
    let (sx, sq) = (spill, spill + 64);
    let mask23 = 0x7f_ffff;
    p.store(R::L0, Format::Int32, sx);
    // `M'` waits where `q` will go; `sh = t0` in `L5`.
    p.loadi_bits(R::L7, mask23);
    p.and(R::L0, R::L7, R::L1);
    p.store(R::L1, Format::Int32, sq);
    p.exponent(R::L0, false, R::L5);
    p.iadd_imm(R::L5, -126, R::L5);
    // `L0..L4`: limbs `j..j + 5` of the table, `j` from 0, shifted down
    // while `sh >= 23`.
    let a = [R::L0, R::L1, R::L2, R::L3, R::L4];
    for (n, r) in a.iter().enumerate() {
        p.loadi_bits(*r, two_over_pi_limb(n as u32));
    }
    p.loadi_bits(R::L6, 23);
    for j in 1..=5 {
        p.if_(Cond::LessEq(R::L6, R::L5), |p| {
            for i in 0..4 {
                p.mov(a[i + 1], a[i]);
            }
            p.loadi_bits(R::L4, two_over_pi_limb(j + 4));
            p.iadd_imm(R::L5, -23, R::L5);
        });
    }
    // `W_i = (A_i << sh | A_(i+1) >> (23 - sh)) mod 2^23`, in `A_i`: `W3`
    // in `L0` .. `W0` in `L3`. Bits pushed past 32 are above the 23 kept.
    p.iadd_imm(R::L5, -23, R::L7);
    for i in 0..4 {
        p.mov(a[i + 1], R::L6);
        p.shr_by(R::L7, R::L6);
        p.shl_by(R::L5, a[i]);
        p.or(a[i], R::L6, a[i]);
    }
    // `W3` only meets `SFPMUL24`, which reads its operands' low 23 bits.
    p.loadi_bits(R::L7, mask23);
    for r in [R::L1, R::L2, R::L3] {
        p.and(r, R::L7, r);
    }
    // Limbs 1..3 of `M W mod 2^92`, in `L3`, `L2`, `L1`: limb `i` is `W_(i-1)
    // + hi(M' W_(i-1)) + lo(M' W_i)`.
    p.load(R::L4, Format::Int32, sq);
    for (hi_of, lo_of, into) in [
        (R::L3, R::L2, R::L3),
        (R::L2, R::L1, R::L2),
        (R::L1, R::L0, R::L1),
    ] {
        p.mul24(R::L4, hi_of, true, R::L5);
        p.iadd(R::L5, into);
        p.mul24(R::L4, lo_of, false, R::L5);
        p.iadd(R::L5, into);
    }
    // The carries (each limb below `3 * 2^23 + 2`), limb 3 kept to 23 bits.
    p.loadi_bits(R::L6, (-23i32) as u32);
    for (from, into) in [(R::L3, R::L2), (R::L2, R::L1)] {
        p.mov(from, R::L5);
        p.shr_by(R::L6, R::L5);
        p.and(from, R::L7, from);
        p.iadd(R::L5, into);
    }
    p.and(R::L1, R::L7, R::L1);
    // `q` (`L0`), the half bit (`L5`), the fraction's top 21 bits (`L1`).
    p.mov(R::L1, R::L0);
    p.loadi_bits(R::L6, (-21i32) as u32);
    p.shr_by(R::L6, R::L0);
    p.loadi_bits(R::L6, 0x10_0000);
    p.and(R::L1, R::L6, R::L5);
    p.loadi_bits(R::L6, 0x1f_ffff);
    p.and(R::L1, R::L6, R::L1);
    p.if_(Cond::Ne0(R::L5), |p| {
        p.iadd_imm(R::L0, 1, R::L0);
        p.xor(R::L6, R::L1);
        p.xor(R::L7, R::L2);
        p.xor(R::L7, R::L3);
    });
    p.shl(R::L5, 11, R::L5);
    p.or(R::L0, R::L5, R::L0);
    p.store(R::L0, Format::Int32, sq);
    // `|g| = f3 + f2 + f1`, the limbs at `2^-21`, `2^-44`, `2^-67`.
    for (r, scale) in [
        (R::L1, 0x3500_0000),
        (R::L2, 0x2980_0000),
        (R::L3, 0x1e00_0000),
    ] {
        p.sm32_to_float(r, r);
        p.loadi_bits(R::L6, scale);
        p.mul(r, R::L6, r);
    }
    // `hi = f3 + f2`, `lo` its exact error (`f3 = 0` or `f3 > f2`), plus `f1`.
    let (hi, lo) = (R::L4, R::L5);
    p.add(R::L1, R::L2, hi);
    p.sub(hi, R::L1, lo);
    p.sub(R::L2, lo, lo);
    p.add(lo, R::L3, lo);
    // `r = (hi + lo) (ph + pl)`: `ph hi` exactly as `r_hi + e` (Dekker,
    // negated: `L6 = r_hi - hi ph`), then `lo ph + hi pl - L6`.
    let ph = std::f32::consts::FRAC_PI_2;
    let pl = (std::f64::consts::FRAC_PI_2 - ph as f64) as f32;
    let (phh, phl) = split12_host(ph);
    p.loadi(R::L7, 4097.0);
    split12(p, hi, R::L1, R::L2, R::L7);
    p.loadi(R::L7, ph);
    p.mul(hi, R::L7, R::L3);
    p.loadi(R::L7, phh);
    p.nmad(R::L1, R::L7, R::L3, R::L6);
    p.loadi(R::L7, phl);
    p.nmad(R::L1, R::L7, R::L6, R::L6);
    p.loadi(R::L7, phh);
    p.nmad(R::L2, R::L7, R::L6, R::L6);
    p.loadi(R::L7, phl);
    p.nmad(R::L2, R::L7, R::L6, R::L6);
    p.loadi(R::L7, ph);
    p.mul(lo, R::L7, R::L1);
    p.loadi(R::L7, pl);
    p.mad(hi, R::L7, R::L1, R::L1);
    p.sub(R::L1, R::L6, R::L1);
    // Renormalised: `r_hi` the rounded sum (`L5`), `r_lo` its error (`L4`).
    p.add(R::L3, R::L1, R::L5);
    p.sub(R::L5, R::L3, R::L2);
    p.sub(R::L1, R::L2, R::L4);
    // Below `pi/4`: `r = a`, `q = 0`.
    p.load(R::L0, Format::Int32, sx);
    p.loadi_bits(R::L7, 0x7fff_ffff);
    p.and(R::L0, R::L7, R::L0);
    p.load(R::L6, Format::Int32, sq);
    p.loadi(R::L7, std::f32::consts::FRAC_PI_4);
    p.if_(Cond::Less(R::L0, R::L7), |p| {
        p.mov(R::L0, R::L5);
        p.mov(R::ZERO, R::L4);
        p.mov(R::ZERO, R::L6);
    });
    p.store(R::L6, Format::Int32, sq);
}

/// `sin r` into `spill + 128` and `cos r` into `L6`, of `r = r_hi + r_lo`
/// ([`trig_reduce`]'s `L5`, `L4`; `|r| <= pi/4`). Every register scratch.
///
/// `sin r = r_hi + (r_hi^3 P(z) + r_lo (1 - z/2))`, `z = r_hi^2`, `P` the
/// Taylor series to `z^4` (`r^11`; the next term below `1e-11` of the sum);
/// `cos r = 1 - (z/2 - (z^2 Q(z) - r_lo r_hi))`, `Q` to `z^4` (`r^12`; the
/// next below `5e-13`). Neither cancels: `cos r >= 0.707`.
///
/// Error, relative, in `u = 2^-24` (one rounding): `sin`: `z` within `u`,
/// `r_hi^3` within `2u`, Horner's `P` within `2.1u` (its last step and `-1/6`'s
/// rounding; `z/20` damps the rest), the multiply-add `u`: the correction
/// within `5.1u` of itself, and it is at most `0.103 r`, where `sin r >=
/// 0.900 r`: `0.59u`; `r_lo (1 - z/2)` misses `r_lo cos r` by `r_lo r^4/24`,
/// `0.02u`; the last add `u`: `1.61u`. `cos`: `z/2`'s error `0.31u`
/// absolute, the tail's (`<= 0.016`, its own `7u`, and `r_lo r_hi` for `r_lo
/// sin r_hi`, `0.064u`) `0.18u`, the inner difference's rounding `0.29u` (it
/// is below `0.293`): `0.78u` over `cos r >= 0.707` is `1.10u`, and the last
/// rounding `u`: `2.10u`. Both under [`SIN_BOUND`] `= COS_BOUND = 2.2u` --
/// `sin x` is `cos r` in odd quadrants -- `r`'s own `0.001u` included.
fn sin_cos_cores(p: &mut Program, spill: u32) {
    use LReg as R;
    let (r_hi, r_lo, z, half) = (R::L5, R::L4, R::L3, R::L0);
    let mut fact = 1.0f64;
    let taylor: Vec<f32> = (0..=12)
        .map(|n| {
            if n > 0 {
                fact *= n as f64;
            }
            let sign = if (n / 2) % 2 == 0 { 1.0 } else { -1.0 };
            (sign / fact) as f32
        })
        .collect();
    p.mul(r_hi, r_hi, z);
    p.loadi(R::L2, taylor[11]);
    for n in [9, 7, 5, 3] {
        p.loadi(R::L1, taylor[n]);
        p.mad(R::L2, z, R::L1, R::L2);
    }
    p.mul(r_hi, z, R::L1);
    p.loadi(half, 0.5);
    p.mul(z, half, half);
    p.nmad(r_lo, half, r_lo, R::L6);
    p.mad(R::L1, R::L2, R::L6, R::L6);
    p.add(r_hi, R::L6, R::L7);
    p.store(R::L7, Format::Int32, spill + 128);
    p.loadi(R::L2, taylor[12]);
    for n in [10, 8, 6, 4] {
        p.loadi(R::L1, taylor[n]);
        p.mad(R::L2, z, R::L1, R::L2);
    }
    p.mul(z, z, R::L1);
    p.mul(R::L1, R::L2, R::L1);
    p.nmad(r_lo, r_hi, R::L1, R::L1);
    p.sub(half, R::L1, R::L1);
    p.sub(R::ONE, R::L1, R::L6);
}

/// `sin x` or `cos x` of `x` (in `L0`, raw bits) into `L7`, for every finite
/// `x`: [`trig_reduce`], both of [`sin_cos_cores`], and the quadrant -- `sin
/// x = sign(x) [S, C, -S, -C][q]`, `cos x = [C, -S, -C, S][q]`, `S = sin r`
/// with `g`'s sign, `C = cos r` -- as sign bits. Spills at `spill..spill +
/// 192`.
///
/// Within [`SIN_BOUND`], [`COS_BOUND`] ([`sin_cos_cores`]); the quadrant is
/// exact. `sin` is `x` itself below `|x| = 2^-12` (`x^2/6 < 2^-26`), bits and
/// all; `cos` of a zero is `1`; `±inf` and NaNs give NaN.
pub fn sin_cos_program(p: &mut Program, spill: u32, cos: bool) {
    use LReg as R;
    trig_reduce(p, spill);
    sin_cos_cores(p, spill);
    let (x, qn, s, c, t, k) = (R::L0, R::L1, R::L2, R::L6, R::L3, R::L4);
    p.load(x, Format::Int32, spill);
    p.load(qn, Format::Int32, spill + 64);
    p.load(s, Format::Int32, spill + 128);
    p.loadi_bits(k, 0x8000_0000);
    p.and(qn, k, t);
    p.xor(t, s);
    // `q` odd takes the other core.
    p.loadi_bits(k, 1);
    p.and(qn, k, t);
    let (first, other) = if cos { (c, s) } else { (s, c) };
    p.mov(first, R::L7);
    p.if_(Cond::Ne0(t), |p| p.mov(other, R::L7));
    // The sign: `sin`'s from bit 1 of `q` and `x`'s; `cos`'s from bit 1 of
    // `q + 1` (set for `q` 1 and 2).
    if cos {
        p.iadd_imm(qn, 1, t);
    } else {
        p.mov(qn, t);
    }
    p.loadi_bits(k, 2);
    p.and(t, k, t);
    p.shl(t, 30, t);
    if !cos {
        p.loadi_bits(k, 0x8000_0000);
        p.and(x, k, k);
        p.xor(k, t);
    }
    p.xor(t, R::L7);
    p.loadi_bits(k, 0x7fff_ffff);
    p.and(x, k, t);
    if !cos {
        p.loadi_bits(k, 0x3980_0000); // 2^-12
        p.if_(Cond::Less(t, k), |p| p.mov(x, R::L7));
    }
    p.loadi_bits(k, 0x7f80_0000);
    p.if_(Cond::LessEq(k, t), |p| p.loadi_bits(R::L7, 0x7fc0_0000));
}

/// [`tan_program`]'s derived bound, relative.
pub const TAN_BOUND: f64 = 5.8 / 16_777_216.0;

/// `tan x` of `x` (in `L0`, raw bits) into `L7`, for every finite `x`:
/// [`trig_reduce`], both of [`sin_cos_cores`], then `S/C` for even `q` and
/// `-C/S` for odd -- `S = sin r` with `g`'s sign, `C = cos r` -- and `x`'s
/// sign (`tan` is odd). Spills at `spill..spill + 192`.
///
/// Error, relative, in `u = 2^-24`: the cores' `1.61u` and `2.10u`
/// ([`sin_cos_cores`]), the quotient `2u` (`divide`, an ulp): under
/// [`TAN_BOUND`] `= 5.8u`, `r`'s `0.001u` included. Relative everywhere, the
/// poles' neighbours too: `r` is relative-accurate there (`|g| >= 2^-29.86`),
/// so `S` is, and `C/S` stays below `2^31`. `x` itself below `|x| = 2^-12`
/// (`x^2/3 < 2^-25`), bits and all; `±inf` and NaNs give NaN.
pub fn tan_program(p: &mut Program, spill: u32) {
    use LReg as R;
    trig_reduce(p, spill);
    sin_cos_cores(p, spill);
    let (num, den, odd) = (R::L1, R::L2, R::L5);
    p.load(R::L0, Format::Int32, spill + 64);
    p.load(R::L3, Format::Int32, spill + 128);
    p.loadi_bits(R::L4, 0x8000_0000);
    p.and(R::L0, R::L4, R::L7);
    p.xor(R::L7, R::L3);
    p.loadi_bits(R::L4, 1);
    p.and(R::L0, R::L4, odd);
    p.mov(R::L3, num);
    p.mov(R::L6, den);
    p.if_(Cond::Ne0(odd), |p| {
        p.mov(R::L6, num);
        p.mov(R::L3, den);
    });
    let (y, q) = (R::L4, R::L7);
    p.loadi_bits(R::L6, f32::MAX.to_bits());
    p.recip(den, y, R::L0, R::L3, R::L6);
    p.loadi_bits(R::L6, 0x7f80_0000);
    divide(p, num, den, y, q, R::L3, R::L0, R::L6);
    // The sign: odd `q`'s negation and `x`'s.
    let (x, t, k) = (R::L0, R::L1, R::L2);
    p.load(x, Format::Int32, spill);
    p.load(t, Format::Int32, spill + 64);
    p.loadi_bits(k, 1);
    p.and(t, k, t);
    p.shl(t, 31, t);
    p.loadi_bits(k, 0x8000_0000);
    p.and(x, k, k);
    p.xor(k, t);
    p.xor(t, q);
    p.loadi_bits(k, 0x7fff_ffff);
    p.and(x, k, t);
    p.loadi_bits(k, 0x3980_0000); // 2^-12
    p.if_(Cond::Less(t, k), |p| p.mov(x, q));
    p.loadi_bits(k, 0x7f80_0000);
    p.if_(Cond::LessEq(k, t), |p| p.loadi_bits(q, 0x7fc0_0000));
}

/// [`ATAN_FIT`]'s fit and evaluation together, relative, measured over every
/// 64th float of `[0, 1)` (0.11u and 1.41u).
pub const ATAN_FIT_BOUND: f64 = 1.6 / 16_777_216.0;
/// [`atan_program`]'s and [`atan2_program`]'s derived bound, relative.
pub const ATAN_BOUND: f64 = 6.2 / 16_777_216.0;
/// The same for `atan2`.
pub const ATAN2_BOUND: f64 = ATAN_BOUND;

/// `t G(t^2)` for `t` in `[0, sqrt piece.hi]` (in `L0`, raw bits; spilled at
/// `spill`) into `L7`, `G` `piece`'s fit by Clenshaw: `atan t` for
/// [`ATAN_FIT`], `asin t` for [`ASIN_FIT`]. Every register scratch.
fn odd_core(p: &mut Program, spill: u32, piece: Piece) {
    use LReg as R;
    p.store(R::L0, Format::Int32, spill);
    p.mul(R::L0, R::L0, R::L0);
    clenshaw(p, piece, R::L6);
    p.load(R::L1, Format::Int32, spill);
    p.mul(R::L1, R::L6, R::L7);
}

/// `asin t` for `t` in `[0, 0.7]` (in `L0`, raw bits; spilled at `spill`)
/// into `L7`: `t + t^3 K(t^2)`, `K` [`ASIN_FIT`] by Clenshaw, the last step
/// one multiply-add. Every register scratch.
fn asin_core(p: &mut Program, spill: u32) {
    use LReg as R;
    p.store(R::L0, Format::Int32, spill);
    p.mul(R::L0, R::L0, R::L0);
    clenshaw(p, ASIN_FIT, R::L6);
    p.load(R::L1, Format::Int32, spill);
    p.mul(R::L1, R::L0, R::L2);
    p.mad(R::L2, R::L6, R::L1, R::L7);
}

/// `v` (in `L7`) to `hi + lo - v`, `hi + lo` a constant split in two
/// (`pi/2`, `pi`): one rounding each. `L5` scratch.
fn from_constant(p: &mut Program, c: f64) {
    use LReg as R;
    let hi = c as f32;
    let lo = (c - hi as f64) as f32;
    p.loadi(R::L5, hi);
    p.sub(R::L5, R::L7, R::L7);
    p.loadi(R::L5, lo);
    p.add(R::L7, R::L5, R::L7);
}

/// `atan x` of `x` (in `L0`, raw bits) into `L7`: on `a = |x|`, [`odd_core`]
/// of `a` up to 1 and `pi/2 - atan(1/a)` beyond, then `x`'s sign. Spills at
/// `spill..spill + 128`.
///
/// Error, relative, in `u = 2^-24`: up to 1, `t = a` exact, `t^2` within
/// `u`, which `G` carries scaled by `|s G'/G| <= 0.18`, `G` within
/// [`ATAN_FIT_BOUND`] `= 1.6u`, the product `u`: `2.8u`. Beyond: `1/a` within
/// `2u` (`recip`), which `atan` carries as `t/((1 + t^2) atan t)` and the
/// result as `t/((1 + t^2) (pi/2 - atan t)) <= 0.64`: `1.27u`; the core's own
/// `2.8u` weighed by `atan t/(pi/2 - atan t) <= 1`; the subtraction and the
/// low part's add `2u` (the result is at least `pi/4`): under [`ATAN_BOUND`]
/// `= 6.2u`. `x` itself below `|x| = 2^-12` (`x^2/3 < 2^-25`), bits and all;
/// `±inf` give `±pi/2` (`1/inf = 0`), and so does every `|x|` from `2^126`,
/// where `1/a` flushes; a NaN stays one.
pub fn atan_program(p: &mut Program, spill: u32) {
    use LReg as R;
    let sx = spill + 64;
    p.store(R::L0, Format::Int32, sx);
    p.loadi_bits(R::L7, 0x7fff_ffff);
    p.and(R::L0, R::L7, R::L1);
    p.if_(Cond::Less(R::ONE, R::L1), |p| {
        p.loadi_bits(R::L6, f32::MAX.to_bits());
        p.recip(R::L1, R::L0, R::L3, R::L4, R::L6);
    });
    p.if_(Cond::LessEq(R::L1, R::ONE), |p| p.mov(R::L1, R::L0));
    odd_core(p, spill, ATAN_FIT);
    p.load(R::L0, Format::Int32, sx);
    p.loadi_bits(R::L4, 0x7fff_ffff);
    p.and(R::L0, R::L4, R::L1);
    p.if_(Cond::Less(R::ONE, R::L1), |p| {
        from_constant(p, std::f64::consts::FRAC_PI_2)
    });
    p.copy_sign(R::L7, R::L0, R::L4);
    p.mov(R::L4, R::L7);
    p.loadi_bits(R::L5, 0x3980_0000); // 2^-12
    p.if_(Cond::Less(R::L1, R::L5), |p| p.mov(R::L0, R::L7));
    p.loadi_bits(R::L5, 0x7f80_0000);
    p.if_(Cond::Less(R::L5, R::L1), |p| {
        p.loadi_bits(R::L7, 0x7fc0_0000)
    });
}

/// `atan2(y, x)` of `y` (in `L0`) and `x` (in `L1`), raw bits, into `L7`, as
/// `f32::atan2`: [`odd_core`] of `t = min/max` of the magnitudes, `pi/2 - v`
/// where `|y| > |x|`, `pi - v` where `x`'s sign is set (`-0` included), then
/// `y`'s sign. Spills at `spill..spill + 192`.
///
/// Error, relative, in `u = 2^-24`: `t` within `2u` (`divide`, both operands
/// scaled by `2^-64` above `2^100`, exactly, as `DIV`'s), carried as
/// in [`atan_program`]'s large branch, so each of the three forms is within
/// its `6.2u`; `pi - w` with `w` within that adds its two roundings and
/// weighs `w`'s error by `w/(pi - w) <= 1` against a result above `pi/2`:
/// under [`ATAN2_BOUND`] `= 6.2u`. Special values as IEEE's: a zero `y`
/// gives `±0` or `±pi` by `x`'s sign; a zero `x`, `±pi/2`; infinities `±pi/4`
/// or `±3pi/4` together, an infinite `y` `±pi/2`, an infinite `x` `±0` or
/// `±pi`; a NaN in either NaN. A denormal operand is a zero of its sign, as
/// `SFPMAD` would read it (numerics row D): `atan2` of two denormals is a
/// zero's, where the host's is that of their ratio.
pub fn atan2_program(p: &mut Program, spill: u32) {
    use LReg as R;
    let (sy, sx) = (spill + 64, spill + 128);
    p.store(R::L0, Format::Int32, sy);
    p.store(R::L1, Format::Int32, sx);
    // The magnitudes, a denormal as a zero.
    let mags = |p: &mut Program, ay: LReg, ax: LReg| {
        p.load(R::L0, Format::Int32, sy);
        p.load(R::L1, Format::Int32, sx);
        p.loadi_bits(R::L6, 0x7fff_ffff);
        p.and(R::L0, R::L6, ay);
        p.and(R::L1, R::L6, ax);
        p.loadi_bits(R::L6, 0x0080_0000);
        p.if_(Cond::Less(ay, R::L6), |p| p.mov(R::ZERO, ay));
        p.if_(Cond::Less(ax, R::L6), |p| p.mov(R::ZERO, ax));
    };
    let (ay, ax, num, den) = (R::L2, R::L3, R::L4, R::L5);
    mags(p, ay, ax);
    p.mov(ay, num);
    p.mov(ax, den);
    p.if_(Cond::Less(ax, ay), |p| {
        p.mov(ax, num);
        p.mov(ay, den);
    });
    // Both by `2^-64` above `2^100`: `1/den` would be denormal and flush.
    scale_large_divisor(p, num, den, R::L6, R::L7);
    p.loadi_bits(R::L6, f32::MAX.to_bits());
    p.recip(den, R::L7, R::L0, R::L1, R::L6);
    p.loadi_bits(R::L6, 0x7f80_0000);
    divide(p, num, den, R::L7, R::L0, R::L1, R::L2, R::L6);
    // `0/0` (and `0/x`) is `0`; `inf/inf`, `1`.
    p.if_(Cond::Eq0(num), |p| p.mov(R::ZERO, R::L0));
    p.if_(Cond::LessEq(R::L6, num), |p| p.mov(R::ONE, R::L0));
    odd_core(p, spill, ATAN_FIT);
    mags(p, ay, ax);
    p.if_(Cond::Less(ax, ay), |p| {
        from_constant(p, std::f64::consts::FRAC_PI_2)
    });
    p.if_(Cond::Lt0(R::L1), |p| from_constant(p, std::f64::consts::PI));
    p.copy_sign(R::L7, R::L0, R::L4);
    p.mov(R::L4, R::L7);
    p.loadi_bits(R::L6, 0x7f80_0000);
    p.if_(Cond::Less(R::L6, ay), |p| p.loadi_bits(R::L7, 0x7fc0_0000));
    p.if_(Cond::Less(R::L6, ax), |p| p.loadi_bits(R::L7, 0x7fc0_0000));
}

/// [`ASIN_FIT`]'s fit and evaluation together, relative to `K`, measured over
/// every 64th float of `[0, 0.49)` (0.41u and 1.72u).
pub const ASIN_FIT_BOUND: f64 = 2.2 / 16_777_216.0;
/// [`asin_acos_program`]'s derived bound for `asin`, relative.
pub const ASIN_BOUND: f64 = 6.8 / 16_777_216.0;
/// The same for `acos`.
pub const ACOS_BOUND: f64 = 4.7 / 16_777_216.0;

/// `asin x` or `acos x` of `x` (in `L0`, raw bits) into `L7`, on `a = |x|`
/// and `z = sqrt((1 - a)/2)` -- `1 - a` exact from `a = 1/2` (Sterbenz), the
/// halving too -- through one [`asin_core`]: up to `a = 0.7` of `a` itself,
/// `asin x = sign(x) v` and `acos x = pi/2 - sign(x) v`; beyond, of `z`,
/// `asin x = sign(x) (pi/2 - 2v)`, and `acos x = 2v` or `pi - 2v` by `x`'s
/// sign. The switch at 0.7 rather than 1/2 keeps `2v` below the result it is
/// taken from (`2 asin(0.387) = 0.80 < pi/2 - 0.80`). Spills at `spill..spill
/// + 128`.
///
/// Error, relative, in `u = 2^-24`: the core of `t` exact: `t^3` within `2u`
/// (`t^2` and the product), `K` within [`ASIN_FIT_BOUND`] `= 2.2u`, the
/// multiply-add's product a further `u`: the correction within `5.2u` of
/// itself and at most `0.105` of the result, `0.55u`, and the last rounding
/// `u`: `1.55u`. `z` is within `3u` (`sqrt_program`, 1.5 ulps), which
/// `asin` carries by `z/(sqrt(1 - z^2) asin z) <= 1.03`: the core of `z`
/// within `4.64u`. `asin`: up to 0.7, `1.55u`; beyond, `2v`'s `4.64u` weighed
/// by `2v/(pi/2 - 2v) <= 1.03`, and two roundings: `6.78u`. `acos`: up to
/// 0.7, `v`'s `1.55u` weighed by `v/(pi/2 - |v|) <= 0.98`, and two roundings:
/// `3.52u`; beyond, `2v` itself (`4.64u`) or `pi - 2v` (weight `0.34`, two
/// roundings: `3.58u`). Under [`ASIN_BOUND`] `= 6.8u`, [`ACOS_BOUND`] `=
/// 4.7u`. `asin` is `x` itself below `|x| = 2^-12` (`x^2/6 < 2^-25`), bits
/// and all; beyond 1, `±inf` included, NaN by name; a NaN stays one.
pub fn asin_acos_program(p: &mut Program, spill: u32, acos: bool) {
    use LReg as R;
    let sx = spill + 64;
    let switch = 0.7f32;
    p.store(R::L0, Format::Int32, sx);
    p.loadi_bits(R::L7, 0x7fff_ffff);
    p.and(R::L0, R::L7, R::L1);
    p.sub(R::ONE, R::L1, R::L2);
    p.loadi(R::L3, 0.5);
    p.mul(R::L2, R::L3, R::L2);
    sqrt_program(p, R::L2, R::L0, false);
    p.load(R::L3, Format::Int32, sx);
    p.loadi_bits(R::L7, 0x7fff_ffff);
    p.and(R::L3, R::L7, R::L1);
    p.loadi(R::L7, switch);
    p.if_(Cond::LessEq(R::L1, R::L7), |p| p.mov(R::L1, R::L0));
    asin_core(p, spill);
    let (x, a, k) = (R::L0, R::L1, R::L2);
    p.load(x, Format::Int32, sx);
    p.loadi_bits(k, 0x7fff_ffff);
    p.and(x, k, a);
    p.loadi(k, switch);
    if acos {
        p.if_else(
            Cond::LessEq(a, k),
            |p| {
                // `pi/2 - sign(x) v`.
                p.if_(Cond::Lt0(x), |p| p.neg(R::L7, R::L7));
                from_constant(p, std::f64::consts::FRAC_PI_2);
            },
            |p| {
                p.add(R::L7, R::L7, R::L7);
                p.if_(Cond::Lt0(x), |p| from_constant(p, std::f64::consts::PI));
            },
        );
    } else {
        p.if_(Cond::Less(k, a), |p| {
            p.add(R::L7, R::L7, R::L7);
            from_constant(p, std::f64::consts::FRAC_PI_2);
        });
        p.copy_sign(R::L7, x, R::L4);
        p.mov(R::L4, R::L7);
        p.loadi_bits(k, 0x3980_0000); // 2^-12
        p.if_(Cond::Less(a, k), |p| p.mov(x, R::L7));
    }
    p.if_(Cond::Less(R::ONE, a), |p| p.loadi_bits(R::L7, 0x7fc0_0000));
}
