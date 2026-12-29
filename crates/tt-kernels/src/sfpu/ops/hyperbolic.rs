//! The sigmoids, the hyperbolic functions and their inverses, with the bounds they are held to.

use super::super::{Cond, Format, LReg, Program};
use super::binary::divide;
use super::exp_log::{exp_program, expm1_program, log1p_program, EXP_BOUND, LOG1P_BOUND};
use super::power::sqrt_program;

/// [`sigmoid_program`]'s derived bound, relative.
pub const SIGMOID_BOUND: f64 = EXP_BOUND + 4.0 / 16_777_216.0;

/// The sigmoid of `x` (in `L0`, spilled at `spill`) into `L7`, as Flex has it:
/// `1/(1 + e)` for `x >= 0` and `e/(1 + e)` below, `e = e^-|x|` -- one
/// exponential, never of a positive argument.
///
/// Error: `e` within `EXP_BOUND`, which `1/(1 + e)` carries scaled by `e/(1 +
/// e) <= 1/2` and `e/(1 + e)` by `1/(1 + e) <= 1`; `1 + e` rounds once, the
/// reciprocal is within an ulp (`2u`), the product rounds once: under
/// [`SIGMOID_BOUND`] `= EXP_BOUND + 4u`. `±inf` give `1` and `0`; a NaN stays
/// one; below `-87.3`, where the value would be denormal, `0`.
pub fn sigmoid_program(p: &mut Program, spill: u32) {
    use LReg as R;
    p.store(R::L0, Format::Int32, spill);
    p.abs(R::L0, R::L1);
    p.neg(R::L1, R::L1);
    exp_program(p, R::L1, R::L2);
    // `e` in `L2`; `den = 1 + e`; `y = 1/den`.
    p.add(R::L2, R::ONE, R::L3);
    p.loadi_bits(R::L6, f32::MAX.to_bits());
    p.recip(R::L3, R::L7, R::L4, R::L5, R::L6);
    p.load(R::L0, Format::Int32, spill);
    p.if_(Cond::Lt0(R::L0), |p| p.mul(R::L2, R::L7, R::L7));
    // `-0` is `>= 0`: `1/2`, which the `x >= 0` branch gave.
    p.if_(Cond::Lt0(R::L0), |p| {
        p.loadi_bits(R::L5, 0x7fff_ffff);
        p.and(R::L0, R::L5, R::L4);
        p.if_(Cond::Eq0(R::L4), |p| p.loadi(R::L7, 0.5));
    });
}

/// [`tanh_program`]'s derived bound, relative.
pub const TANH_BOUND: f64 = 7.5 / 16_777_216.0;

/// `tanh x` of `x` (in `L0`, raw bits, spilled at `spill`) into `L7`: `sign(x) t/(t + 2)`, `t = e^(2|x|)
/// - 1` ([`expm1_program`], so no cancellation near zero).
///
/// Error: `t` within `EXPM1_BOUND` (`2|x|` exact), which the quotient carries
/// scaled by `2/(t + 2) <= 1`; `t + 2` rounds once (`u`), the quotient is
/// within an ulp (`2u`): under [`TANH_BOUND`] `= 7.5u`. Below `|x| = 2^-12`
/// the result is `x` itself (`tanh x = x (1 - x^2/3 + ...)`, `x^2/3 < 2^-26`),
/// bits and all -- a denormal kept, as the host keeps it; from `|x| = 9.01`
/// it is `±1` (`1 - tanh 9.01 < 2^-25`); a NaN stays one.
pub fn tanh_program(p: &mut Program, spill: u32) {
    use LReg as R;
    let x = R::L0;
    // `expm1` keeps only its input and output: `x` waits in `Dst`.
    p.store(x, Format::Int32, spill);
    p.abs(x, R::L1);
    p.add(R::L1, R::L1, R::L1);
    expm1_program(p, R::L1, R::L7);
    p.load(x, Format::Int32, spill);
    let (t, den, y, q) = (R::L7, R::L2, R::L3, R::L4);
    p.loadi(den, 2.0);
    p.add(t, den, den);
    p.loadi_bits(R::L6, f32::MAX.to_bits());
    p.recip(den, y, R::L1, R::L5, R::L6);
    p.loadi_bits(R::L6, 0x7f80_0000);
    divide(p, t, den, y, q, R::L5, R::L1, R::L6);
    p.copy_sign(q, x, R::L7);
    // Small: `x`. Large: `±1`. NaN: NaN (the quotient `inf/inf` is one too,
    // but its sign is not the input's).
    p.loadi_bits(R::L5, 0x7fff_ffff);
    p.and(x, R::L5, R::L1);
    p.loadi_bits(R::L5, 0x3980_0000); // 2^-12
    p.if_(Cond::Less(R::L1, R::L5), |p| p.mov(x, R::L7));
    p.loadi(R::L5, 9.01);
    p.if_(Cond::LessEq(R::L5, R::L1), |p| {
        p.copy_sign(R::ONE, x, R::L7)
    });
    p.loadi_bits(R::L5, 0x7f80_0000);
    p.if_(Cond::Less(R::L5, R::L1), |p| {
        p.loadi_bits(R::L7, 0x7fc0_0000)
    });
}

/// [`sinh_cosh_program`]'s derived bound for `sinh`, relative.
pub const SINH_BOUND: f64 = 12.5 / 16_777_216.0;
/// The same for `cosh`.
pub const COSH_BOUND: f64 = SINH_BOUND;

/// `sinh x` (or `cosh x` where `cosh`) of `x` (in `L0`, raw bits, spilled at
/// `spill`) into `L7`, from one [`expm1_program`] of `a = |x|`: `t = e^a - 1`,
/// `e = t + 1`, `sinh a = (t + t/e)/2` (no cancellation near zero) and `cosh a
/// = (e + 1/e)/2`. From `a = 88`, where `e^a` nears `f32::MAX`, the argument
/// is `a/2` (exact) and the result `w (w/2)`, `w = e^(a/2)`: `e^-a` is then
/// below `2^-126` of `e^a`, and the product overflows only where the result
/// does (`a > 89.4159`).
///
/// Error, relative, in `u = 2^-24`, `E = EXPM1_BOUND = 4.5u` (`a` exact).
/// Below 88: `e = t + 1` is within `E t/(t+1) + u <= E + u`. `sinh`: `t/e`
/// within `E/(t+1) + u + 2u` (the quotient an ulp, `divide`), which the sum
/// `t + t/e` weighs by at most `1/2` (`t/e <= t`); the sum rounds once, the
/// halving is exact: `E + 1.5u + u = 7u`. `cosh`: `1/e` within `E + u + 2u`
/// (`recip`, an ulp), weighed by at most `1/2`; the sum rounds once: `E + 3u =
/// 7.5u`. From 88: `w` within `E + u`, twice in the product, which rounds
/// once: `2E + 3u = 12u`, and dropping `e^-a` costs below `2^-250`. Under
/// [`SINH_BOUND`] `= 12.5u` both, the second-order terms (products of these,
/// below `1e-13`) included. Below `|x| = 2^-12` `sinh x` is `x` itself (`x^2/6
/// < 2^-26`), bits and all; `±inf` give `±inf` (`cosh`: `+inf`), a NaN stays
/// one.
pub fn sinh_cosh_program(p: &mut Program, spill: u32, cosh: bool) {
    use LReg as R;
    let (x, a) = (R::L0, R::L1);
    // `expm1` keeps only its input and output: `x` waits in `Dst`.
    p.store(x, Format::Int32, spill);
    // The magnitude by mask (`SFPABS` leaves a negative NaN negative).
    p.loadi_bits(R::L5, 0x7fff_ffff);
    p.and(x, R::L5, a);
    p.loadi(R::L5, 88.0);
    p.if_(Cond::LessEq(R::L5, a), |p| {
        p.loadi(R::L5, 0.5);
        p.mul(a, R::L5, a);
    });
    expm1_program(p, a, R::L7);
    let (t, e, y, q) = (R::L7, R::L2, R::L3, R::L4);
    p.add(t, R::ONE, e);
    p.loadi_bits(R::L6, f32::MAX.to_bits());
    p.recip(e, y, R::L1, R::L5, R::L6);
    if cosh {
        p.add(e, y, q);
    } else {
        p.loadi_bits(R::L6, 0x7f80_0000);
        divide(p, t, e, y, q, R::L5, R::L1, R::L6);
        p.add(t, q, q);
    }
    p.loadi(R::L5, 0.5);
    p.mul(q, R::L5, q);
    p.load(x, Format::Int32, spill);
    p.loadi_bits(R::L5, 0x7fff_ffff);
    p.and(x, R::L5, a);
    p.loadi(R::L5, 88.0);
    p.if_(Cond::LessEq(R::L5, a), |p| {
        p.loadi(R::L5, 0.5);
        p.mul(e, R::L5, y);
        p.mul(e, y, q);
    });
    if cosh {
        p.mov(q, R::L7);
    } else {
        p.copy_sign(q, x, R::L7);
        p.loadi_bits(R::L5, 0x3980_0000); // 2^-12
        p.if_(Cond::Less(a, R::L5), |p| p.mov(x, R::L7));
    }
    p.loadi_bits(R::L5, 0x7f80_0000);
    p.if_(Cond::Less(R::L5, a), |p| p.loadi_bits(R::L7, 0x7fc0_0000));
}

/// [`asinh_acosh_program`]'s derived bound for `asinh`, relative.
pub const ASINH_BOUND: f64 = 16.2 / 16_777_216.0;
/// The same for `acosh`.
pub const ACOSH_BOUND: f64 = ASINH_BOUND;

/// `asinh x` (or `acosh x` where `acosh`) of `x` (in `L0`, raw bits) into
/// `L7`, as one [`log1p_program`] of an argument `w` chosen per lane, `a =
/// |x|`: `asinh a = log1p(a + a^2/(1 + sqrt(1 + a^2)))` and, with `t = a - 1`
/// (exact below `2^24`), `acosh a = log1p(t + sqrt(t (t + 2)))` -- neither
/// cancels; from `a = 2^12` both are `ln(2a)` to within `1/(4a^2) < 2^-26`,
/// computed as `log1p(a - 1) + ln 2` so that `2a` never overflows. Spills at
/// `spill..spill + 192` (`log1p`'s own at `spill`).
///
/// Error, relative, in `u = 2^-24`; `log1p` carries its argument's relative
/// error scaled by `w/((1 + w) ln(1 + w)) <= 1`, and adds [`LOG1P_BOUND`] `=
/// 11.12u`; `sqrt` is within `3u` (an ulp and a half of the exact root, at
/// worst). `asinh`: `1 + a^2` within `2u`, its root `u + 3u`, `1 + root`
/// `5u`, the quotient `a^2/(..)` `u + 5u + 2u` (`divide`), weighed in `w` by
/// at most `1/2` (the quotient is below `a`), and `w`'s rounding: `5u`.
/// `acosh`: `t (t + 2)` within `2u`, its root `4u`, `w` `5u`. So `16.12u`
/// below `2^12`; above, `ln a` within `11.12u`, `ln 2`'s rounding and the
/// sum's: under `12.2u`. Under [`ASINH_BOUND`] `= 16.2u`. `asinh` is `x`
/// itself below `2^-12` (`x^2/6 < 2^-26`), odd, `±inf` for `±inf`; `acosh(1) =
/// +0`, below `1` NaN, `+inf` for `+inf`; a NaN stays one.
pub fn asinh_acosh_program(p: &mut Program, spill: u32, acosh: bool) {
    use LReg as R;
    let (x, a) = (R::L0, R::L1);
    let (sx, sv) = (spill + 64, spill + 128);
    p.store(x, Format::Int32, sx);
    p.loadi_bits(R::L5, 0x7fff_ffff);
    p.and(x, R::L5, a);
    if acosh {
        // `t = a - 1`; `w = t + sqrt(t (t + 2))`.
        p.sub(a, R::ONE, a);
        p.store(a, Format::Int32, sv);
        p.loadi(R::L5, 2.0);
        p.add(a, R::L5, R::L2);
        p.mul(R::L2, a, R::L2);
        sqrt_program(p, R::L2, R::L3, false);
        p.load(R::L1, Format::Int32, sv);
        p.add(R::L1, R::L3, R::L0);
    } else {
        // `m = a^2`; `w = a + m/(1 + sqrt(1 + m))`.
        p.mul(a, a, R::L2);
        p.store(R::L2, Format::Int32, sv);
        p.add(R::L2, R::ONE, R::L2);
        sqrt_program(p, R::L2, R::L3, false);
        let (m, den, y, q) = (R::L1, R::L2, R::L3, R::L4);
        p.add(R::L3, R::ONE, den);
        p.load(m, Format::Int32, sv);
        p.loadi_bits(R::L6, f32::MAX.to_bits());
        p.recip(den, y, R::L0, R::L5, R::L6);
        p.loadi_bits(R::L6, 0x7f80_0000);
        divide(p, m, den, y, q, R::L5, R::L0, R::L6);
        p.load(x, Format::Int32, sx);
        p.loadi_bits(R::L5, 0x7fff_ffff);
        p.and(x, R::L5, a);
        p.add(a, q, R::L0);
    }
    // From `a = 2^12`: `w = a - 1`, so that `log1p(w)` is `ln a`.
    p.load(R::L2, Format::Int32, sx);
    p.loadi_bits(R::L5, 0x7fff_ffff);
    p.and(R::L2, R::L5, a);
    p.loadi_bits(R::L5, 0x4580_0000); // 2^12
    p.if_(Cond::LessEq(R::L5, a), |p| p.sub(a, R::ONE, R::L0));
    log1p_program(p, R::L0, R::L7, spill);
    p.load(x, Format::Int32, sx);
    p.loadi_bits(R::L5, 0x7fff_ffff);
    p.and(x, R::L5, a);
    p.loadi_bits(R::L5, 0x4580_0000);
    p.if_(Cond::LessEq(R::L5, a), |p| {
        p.loadi(R::L5, std::f32::consts::LN_2);
        p.add(R::L7, R::L5, R::L7);
    });
    if acosh {
        // Below `1` in the total order: everything negative too.
        p.if_(Cond::Less(x, R::ONE), |p| p.loadi_bits(R::L7, 0x7fc0_0000));
    } else {
        p.mov(R::L7, R::L4);
        p.copy_sign(R::L4, x, R::L7);
        p.loadi_bits(R::L5, 0x3980_0000); // 2^-12
        p.if_(Cond::Less(a, R::L5), |p| p.mov(x, R::L7));
    }
    p.loadi_bits(R::L5, 0x7f80_0000);
    p.if_(Cond::Less(R::L5, a), |p| p.loadi_bits(R::L7, 0x7fc0_0000));
}

/// [`atanh_program`]'s derived bound, relative.
pub const ATANH_BOUND: f64 = 14.2 / 16_777_216.0;

/// `atanh x` of `x` (in `L0`, raw bits) into `L7`: `sign(x) log1p(2a/(1 -
/// a))/2`, `a = |x|` -- one [`log1p_program`], no cancellation (`1 - a` exact
/// from `a = 1/2`, Sterbenz). Spills at `spill..spill + 128`.
///
/// Error, relative, in `u = 2^-24`: `1 - a` within `u`, `2a` exact, the
/// quotient `2u` (`divide`): `w` within `3u`, which `log1p` carries scaled by
/// at most 1, adding [`LOG1P_BOUND`] `= 11.12u`; the halving is exact: under
/// [`ATANH_BOUND`] `= 14.2u`. `x` itself below `|x| = 2^-12` (`x^2/3 <
/// 2^-25`), bits and all; `±1` give `±inf` (`1/(+0)` is `+inf`, and so is
/// `log1p(+inf)`); beyond `1` NaN, by name; a NaN stays one.
pub fn atanh_program(p: &mut Program, spill: u32) {
    use LReg as R;
    let (x, a) = (R::L0, R::L1);
    let sx = spill + 64;
    p.store(x, Format::Int32, sx);
    p.loadi_bits(R::L5, 0x7fff_ffff);
    p.and(x, R::L5, a);
    let (den, y, q) = (R::L2, R::L3, R::L4);
    p.sub(R::ONE, a, den);
    p.add(a, a, a);
    p.loadi_bits(R::L6, f32::MAX.to_bits());
    p.recip(den, y, R::L0, R::L5, R::L6);
    p.loadi_bits(R::L6, 0x7f80_0000);
    divide(p, a, den, y, q, R::L5, R::L0, R::L6);
    p.mov(q, R::L0);
    log1p_program(p, R::L0, R::L7, spill);
    p.loadi(R::L5, 0.5);
    p.mul(R::L7, R::L5, R::L4);
    p.load(x, Format::Int32, sx);
    p.copy_sign(R::L4, x, R::L7);
    p.loadi_bits(R::L5, 0x7fff_ffff);
    p.and(x, R::L5, a);
    p.loadi_bits(R::L5, 0x3980_0000); // 2^-12
    p.if_(Cond::Less(a, R::L5), |p| p.mov(x, R::L7));
    // Beyond `1`, NaNs and `±inf` included: NaN. The quotient alone does not
    // say so from `|x| ~ 2^126`, where `1/(1 - a)` flushes to a zero.
    p.if_(Cond::Less(R::ONE, a), |p| p.loadi_bits(R::L7, 0x7fc0_0000));
}

/// [`log_sigmoid_program`]'s derived bound, relative.
pub const LOG_SIGMOID_BOUND: f64 = EXP_BOUND + LOG1P_BOUND + 1.0 / 16_777_216.0;

/// `ln(sigmoid x)` of `x` (in `L0`, raw bits) into `L7`, Flex's two branches
/// as one: `-l` for `x >= 0` and `x - l` below, `l = log1p(e)`, `e =
/// e^-|x|` -- one exponential, never of a positive argument, and one
/// [`log1p_program`]; neither side cancels (`x - l` adds magnitudes). Spills
/// at `spill..spill + 128`.
///
/// Error, relative: `e` within `EXP_BOUND` (`-|x|` exact), which `log1p`
/// carries scaled by `e/((1 + e) ln(1 + e)) <= 1`, adding [`LOG1P_BOUND`];
/// `x - l` weighs `l`'s error by `l/(|x| + l) <= 1` and rounds once: under
/// [`LOG_SIGMOID_BOUND`] `= EXP_BOUND + LOG1P_BOUND + u` (`14.3u`). From `x =
/// 87.3`, where `e` would be denormal, `-0`; `-inf` gives `-inf`, `+inf`
/// `-0`; a NaN stays one.
pub fn log_sigmoid_program(p: &mut Program, spill: u32) {
    use LReg as R;
    let x = R::L0;
    let sx = spill + 64;
    p.store(x, Format::Int32, sx);
    p.loadi_bits(R::L5, 0x7fff_ffff);
    p.and(x, R::L5, R::L1);
    p.neg(R::L1, R::L1);
    exp_program(p, R::L1, R::L2);
    p.mov(R::L2, R::L0);
    log1p_program(p, R::L0, R::L7, spill);
    p.load(x, Format::Int32, sx);
    p.neg(R::L7, R::L1);
    p.if_(Cond::Lt0(x), |p| p.add(x, R::L1, R::L1));
    p.mov(R::L1, R::L7);
    p.loadi_bits(R::L5, 0x7fff_ffff);
    p.and(x, R::L5, R::L1);
    p.loadi_bits(R::L5, 0x7f80_0000);
    p.if_(Cond::Less(R::L5, R::L1), |p| {
        p.loadi_bits(R::L7, 0x7fc0_0000)
    });
}
