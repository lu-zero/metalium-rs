//! `exp`, `log`, `log1p` and `expm1`, with the bounds they are held to.

use super::super::{Cond, Format, LReg, Program};
use super::binary::divide;

std::thread_local! {
    /// Whether [`exp_program`]s built now take arguments known `<= 0` and not NaN
    /// ([`with_nonpositive_exp`]).
    static NONPOSITIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `f`'s [`exp_program`]s (`EXP`, `SUB_EXP`, and what else calls it) for arguments known to be
/// `<= 0` or `-inf`, never NaN or `+inf`: a softmax's scores less their row's maximum, a running
/// maximum less a larger one. Their range keeps only its lower bound (below `ln 2^-126` a zero),
/// since the upper bound (`+inf` from `88.72284`) and the NaN restore cannot fire on such an
/// argument: bit for bit [`exp_program`]'s result there (`nonpositive_exp_is_exp_bit_for_bit`),
/// a few words a row group shorter. An argument outside that domain (a NaN, `+inf`, a positive
/// one past the bound) gets what the dropped checks would have replaced.
pub fn with_nonpositive_exp<R>(f: impl FnOnce() -> R) -> R {
    let old = NONPOSITIVE.with(|c| c.replace(true));
    let out = f();
    NONPOSITIVE.with(|c| c.set(old));
    out
}

/// `e^x` of `x` into `d`, every register but `x` and `d` scratch.
///
/// `n = round(x log2 e)` by the magic-number rounding (adding `1.5 * 2^23`
/// leaves `n` in the low mantissa bits, round to nearest even), `r = x - n ln 2`
/// by Cody and Waite's two-part `ln 2` (the high part has nine significant
/// bits, so `n * ln2_hi` is exact for `|n| <= 128`), `|r| <= ln 2 / 2`; then
/// `e^r` by its degree-7 Taylor polynomial in Horner form, and `2^n` added to
/// the exponent field as an integer.
///
/// Error, as a fraction of `e^x`: the polynomial's remainder `r^8/8! * e^|r|`
/// is below `7.4e-9`; Horner's seven roundings, with `|r| <= 0.347` damping
/// all but the last two, contribute below `1.7 * 2^-24` (`1.0e-7`); the
/// reduction's rounding of `r` (one rounding of the low product, `|n ln2_lo|
/// < 2.8e-2`) moves `r` by under `2^-24 * |r| + 2^-30`, which `e^r` carries
/// one for one (`2.3e-8`). In all under [`EXP_BOUND`] `= 1.3e-7` of `e^x`
/// (about two ulps where the result's mantissa is near 2, one near 1).
/// Outside `[-87.34, 88.72]` the result is `+0`
/// (it would be denormal, which flushes) or `+inf`; a NaN stays one.
pub fn exp_program(p: &mut Program, x: LReg, d: LReg) {
    let [k, magic, t, nf, r, c] = exp_registers(x, d);
    exp_reduce(p, x, [k, magic, t, nf, r]);
    exp_poly(p, d, [magic, t, r, c]);
    exp_range(p, x, d, [k, t]);
}

/// The scratch registers [`exp_program`] takes for `x` and `d`, in its order: `k`, `magic`, `t`,
/// `nf`, `r`, `c`.
pub(super) fn exp_registers(x: LReg, d: LReg) -> [LReg; 6] {
    use LReg as R;
    let regs: Vec<LReg> = [R::L0, R::L1, R::L2, R::L3, R::L4, R::L5, R::L6, R::L7]
        .into_iter()
        .filter(|r| *r != x && *r != d)
        .collect();
    [regs[0], regs[1], regs[2], regs[3], regs[4], regs[5]]
}

/// The magic number [`exp_program`] rounds `x log2 e` with: `1.5 * 2^23`.
pub(super) const EXP_MAGIC: u32 = 0x4b40_0000;

/// [`exp_program`]'s first stage: `t = x log2 e + magic` and `r = x - n ln 2`; `magic` holds
/// [`EXP_MAGIC`] after it.
pub(super) fn exp_reduce(p: &mut Program, x: LReg, [k, magic, t, nf, r]: [LReg; 5]) {
    p.loadi(k, std::f32::consts::LOG2_E);
    p.loadi_bits(magic, EXP_MAGIC);
    p.mad(x, k, magic, t);
    p.sub(t, magic, nf);
    p.loadi_bits(k, 0x3f31_8000); // ln2_hi = 0.693359375
    p.nmad(nf, k, x, r);
    p.loadi_bits(k, 0xb95e_8083); // ln2_lo = -2.12194440e-4
    p.nmad(nf, k, r, r);
}

/// [`exp_program`]'s second stage: `d = e^r 2^n` from `r` and `t`, `magic` holding
/// [`EXP_MAGIC`].
pub(super) fn exp_poly(p: &mut Program, d: LReg, [magic, t, r, c]: [LReg; 4]) {
    // e^r = 1 + r(1 + r(1/2 + r(1/6 + r(1/24 + r(1/120 + r(1/720 + r/5040))))))
    p.loadi(d, 1.0 / 5040.0);
    for coeff in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5] {
        p.loadi(c, coeff);
        p.mad(d, r, c, d);
    }
    p.mad(d, r, LReg::ONE, d);
    p.mad(d, r, LReg::ONE, d);
    // `n = bits(t) - bits(magic)`, into the exponent field.
    p.isub_from(t, magic);
    p.shl(magic, 23, magic);
    p.iadd(magic, d);
}

/// [`exp_program`]'s last stage: `d` where `x` is out of range or a NaN.
pub(super) fn exp_range(p: &mut Program, x: LReg, d: LReg, [k, t]: [LReg; 2]) {
    // The range: below `ln 2^-126` a zero, above `ln f32::MAX` infinity
    // (which a positive NaN also passes), and a NaN restored.
    p.loadi_bits(k, 0xc2ae_ac50); // -87.336544
    p.if_(Cond::Less(x, k), |p| p.mov(LReg::ZERO, d));
    if NONPOSITIVE.with(|c| c.get()) {
        return;
    }
    // `0x42b1_7218` (88.72284) is the first float above `ln f32::MAX`: from it
    // on, `n = 128` would carry the exponent field into 255 -- an infinity's,
    // or with mantissa bits a NaN's. (It was `>` alone until 10.2d's `pow`
    // met `e^(ln f32::MAX)`, whose `z` rounds to exactly this.)
    p.loadi_bits(k, 0x42b1_7218); // 88.72284
    p.if_(Cond::LessEq(k, x), |p| p.loadi_bits(d, 0x7f80_0000));
    // The magnitude by mask: `SFPABS` leaves a negative NaN negative, and
    // `e^-NaN` came out `0` (found in 10.2e).
    p.loadi_bits(k, 0x7fff_ffff);
    p.and(x, k, t);
    p.loadi_bits(k, 0x7f80_0000);
    p.if_(Cond::Less(k, t), |p| p.loadi_bits(d, 0x7fc0_0000));
}

/// [`exp_program`]'s derived bound, relative to `e^x`.
pub const EXP_BOUND: f64 = 1.3e-7;

/// [`log_program`]'s derived bound, relative to `ln x`.
pub const LOG_BOUND: f64 = 7.12 / 16_777_216.0;

/// `ln x` of `x` into `d`, every register but `x` and `d` scratch.
///
/// `x = 2^e m` with `m` in `[sqrt(2)/2, sqrt(2))` (`SFPEXEXP`, `SFPSETEXP`, and
/// a halving where `m` comes out above `sqrt 2`); `f = m - 1` exactly
/// (Sterbenz); `ln m = 2 atanh(s)`, `s = f / (2 + f)`, `|s| <= 0.1716`, by
/// `2s(1 + s^2/3 + s^4/5 + s^6/7 + s^8/9)` -- the next term, `s^10/11`, is
/// below `2.0e-9` of the sum -- and `ln x = e ln2_hi + (e ln2_lo + ln m)`.
///
/// Error, relative, in units of `u = 2^-24`: `fl(2 + f)` is within `u` of
/// `2 + f`, and `s` within 1.5 ulps (`3u`) of `f / fl(2 + f)` (`divide`), so
/// `4u` of `f/(2+f)`; `ln m` is `2s (1 + O(s^2))` and carries that one for one
/// (`4.12u` with the `s^2 < 0.03` term), the series' own roundings damped by
/// `s^2` to under `0.04u`, plus `u` for the fma that adds them; the two final
/// fmas round once each, and `e ln 2` and `ln m` never cancel to less than
/// `|ln m|` (they share a sign unless `|e| = 1`, where `|ln x| >= 0.34 >=
/// |ln m|`). Under [`LOG_BOUND`] `= 7.12u` (`4.3e-7`) of `ln x` in all. `ln(±0)` (and
/// a denormal, which flushes) is `-inf`, `ln` of a negative number NaN,
/// `ln(+inf) = +inf`, a NaN stays one.
pub fn log_program(p: &mut Program, x: LReg, d: LReg) {
    use LReg as R;
    let regs: Vec<LReg> = [R::L0, R::L1, R::L2, R::L3, R::L4, R::L5, R::L6, R::L7]
        .into_iter()
        .filter(|r| *r != x && *r != d)
        .collect();
    let (e, m, f, den, y, q) = (regs[0], regs[1], regs[2], regs[3], regs[4], regs[5]);
    p.exponent(x, true, e);
    p.set_exponent(x, 127, m);
    // Positive: `SFPSETEXP` keeps the sign, and a negative `x` is a NaN below.
    p.set_sign(m, false, m);
    p.loadi_bits(f, 0x3fb5_04f3); // sqrt(2)
    p.if_(Cond::Less(f, m), |p| {
        p.set_exponent(m, 126, m);
        p.iadd_imm(e, 1, e);
    });
    p.sub(m, LReg::ONE, f);
    p.loadi(den, 2.0);
    p.add(f, den, den);
    // `s = f / (2 + f)`: `y = 1/den` uses `m` and `q` as scratch, `d` holds
    // `f32::MAX`; then the quotient into `q`, `m` and `d` scratch, `inf` in
    // `den` once it is spent.
    p.loadi_bits(d, f32::MAX.to_bits());
    p.recip(den, y, m, q, d);
    p.mul(f, y, q);
    p.abs(q, m);
    p.if_(Cond::Less(LReg::ZERO, m), |p| {
        p.nmad(den, q, f, m);
        p.mad(m, y, q, q);
    });
    // `s` in `q`; `s^2` into `f`; the series into `d`.
    p.mul(q, q, f);
    p.loadi(d, 1.0 / 9.0);
    for coeff in [1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0] {
        p.loadi(m, coeff);
        p.mad(d, f, m, d);
    }
    // ln m = 2(s + s * (s^2 * series)).
    p.mul(d, f, d);
    p.mad(q, d, q, d);
    p.add(d, d, d);
    // `e` as a float: `bits(1.5 * 2^23) + e` is `1.5 * 2^23 + e` exactly.
    p.loadi_bits(m, 0x4b40_0000);
    p.iadd(m, e);
    p.sub(e, m, e);
    p.loadi_bits(m, 0xb95e_8083); // ln2_lo
    p.mad(e, m, d, d);
    p.loadi_bits(m, 0x3f31_8000); // ln2_hi
    p.mad(e, m, d, d);
    // The special cases, each its own lanes (the total order of `SFPGT`).
    p.abs(x, m);
    // A zero or a denormal (which the arithmetic flushes): `-inf`.
    p.loadi_bits(f, 0x0080_0000);
    p.if_(Cond::Less(m, f), |p| p.loadi_bits(d, 0xff80_0000));
    // Anything else negative -- below minus the largest denormal in the total
    // order, `-inf` and negative NaNs included (whose `SFPABS` stays negative
    // and so took the branch above first): NaN.
    p.loadi_bits(f, 0x807f_ffff);
    p.if_(Cond::Less(x, f), |p| p.loadi_bits(d, 0x7fc0_0000));
    // `+inf`: `+inf`; a positive NaN: NaN.
    p.loadi_bits(f, f32::MAX.to_bits());
    p.if_(Cond::Less(f, x), |p| p.loadi_bits(d, 0x7f80_0000));
    p.loadi_bits(f, 0x7f80_0000);
    p.if_(Cond::Less(f, x), |p| p.loadi_bits(d, 0x7fc0_0000));
}

/// [`log1p_program`]'s derived bound, relative to `ln(1 + x)`.
pub const LOG1P_BOUND: f64 = 11.12 / 16_777_216.0;

/// `ln(1 + x)` of `x` into `d`, `x` read as raw bits and spilled to `Dst` at
/// `spill` (it outlives [`log_program`], which takes every register).
///
/// Kahan's: `u = fl(1 + x)`; where `u = 1` (`|x| <= 2^-24`, where
/// `ln(1 + x) = x (1 - x/2 + ...)` is `x` to under `2^-25` relative) the
/// result is `x` itself, bits and all; elsewhere `ln(u) * x / (u - 1)`. The
/// quotient `g(u) = ln(u)/(u - 1)` varies slowly enough that evaluating it at
/// `u` instead of `1 + x` costs at most `|g'/g| |u - (1 + x)| <= u` (`u =
/// 2^-24`, the rounding of `1 + x` being at most half an ulp of `u`), and `u -
/// 1` is exact (Sterbenz below 2; `1` a multiple of `u`'s ulp up to `2^24`).
/// Error, in units of `u`: `ln u` within `7.12` (`LOG_BOUND`), the quotient
/// `x / (u - 1)` within `2` (`divide`, one ulp), the product `1`, the
/// evaluation point `1`: under [`LOG1P_BOUND`] `= 11.12u` (`6.6e-7`). From `x =
/// 2^24` the result is `ln u` alone (`u = x`, and `ln(1 + x)` is `ln x` to
/// within `1/(x ln x) < 2^-27` relative).
/// `log1p(-1) = -inf`, below `-1` NaN, `log1p(+inf) = +inf`, a NaN stays one.
pub fn log1p_program(p: &mut Program, x: LReg, d: LReg, spill: u32) {
    use LReg as R;
    assert!(
        x == R::L0 && d == R::L7,
        "log1p_program's registers are fixed"
    );
    p.store(x, Format::Int32, spill);
    let u = R::L1;
    p.add(x, LReg::ONE, u);
    log_program(p, u, d);
    p.load(x, Format::Int32, spill);
    // `den = u - 1`; `q = x / den`; `d = ln(u) q`.
    let (den, y, q) = (R::L2, R::L3, R::L4);
    p.sub(u, LReg::ONE, den);
    p.loadi_bits(R::L6, f32::MAX.to_bits());
    p.recip(den, y, R::L4, R::L5, R::L6);
    p.loadi_bits(R::L6, 0x7f80_0000);
    divide(p, x, den, y, q, R::L5, u, R::L6);
    // `ln u` in `d` survives: `divide` and `recip` use none of it. From
    // `x = 2^24` on, `u = x` and `ln(1 + x) = ln(x) (1 + O(1/x))`: `ln u` as it
    // is -- the quotient, `x / x`, would need `1/x`, which flushes from `2^126`.
    p.loadi_bits(y, 0x4b80_0000); // 2^24
    p.if_(Cond::Less(x, y), |p| p.mul(d, q, d));
    // Where `u = 1`: `x`. `u - 1` is then exactly `+0`.
    p.if_(Cond::Eq0(den), |p| p.mov(x, d));
    // `+inf`: `+inf` (the quotient `inf/inf` would be NaN).
    p.loadi_bits(y, 0x7f80_0000);
    p.if_(Cond::LessEq(y, x), |p| {
        p.if_(Cond::LessEq(x, y), |p| p.mov(y, d))
    });
}

/// [`expm1_program`]'s derived bound, relative to `e^x - 1`.
pub const EXPM1_BOUND: f64 = 4.5 / 16_777_216.0;

/// `e^x - 1` of `x` into `d`, every register but `x` and `d` scratch: accurate
/// near zero, where `e^x` then a subtraction would cancel.
///
/// The reduction is `exp_program`'s (`n = round(x log2 e)`, `r = x - n ln 2`
/// by Cody and Waite, `|r| <= ln2/2`); `p = e^r - 1 = r + r^2 q(r)`, `q` the
/// Taylor series of `(e^r - 1 - r)/r^2` to `r^6/8!` in Horner form (remainder
/// below `5.7e-10` of `p`); then `e^x - 1 = 2 (h p + (h - 1/2))` with `h =
/// 2^(n-1)`, one rounding in the fma, the doubling exact -- `h` rather than
/// `2^n` so that `n = 128` (`x` from 88.38) does not overflow, and `h - 1/2`
/// exact up to `n = 24`, beyond which the result is `e^x` to `2^-24` anyway.
///
/// Error, relative, in `u = 2^-24`: at `n = 0`, `r = x` exactly and the result
/// is `p` alone (`q`'s roundings damped by `r^2/2 / r <= 0.17`, `r^2`'s by the
/// same: `0.42u`, the fma `u`). Elsewhere `r` carries the reduction's rounding,
/// `2^-24 |r| + 2^-30 <= 2.2e-8` absolute, which the result amplifies by at
/// most `2^n e^r / |e^x - 1| <= 6.83` (at `n = 1`): `2.47u`; `p`'s error
/// enters as `2^n |p| / |e^x - 1| <= 2` times `0.42u`, and the fma rounds once:
/// under [`EXPM1_BOUND`] `= 4.5u` in all. Below `-18` the result is `-1`
/// (`e^-18 < 2^-25`), from 88.72284 `+inf`; a NaN stays one.
pub fn expm1_program(p: &mut Program, x: LReg, d: LReg) {
    use LReg as R;
    let regs: Vec<LReg> = [R::L0, R::L1, R::L2, R::L3, R::L4, R::L5, R::L6, R::L7]
        .into_iter()
        .filter(|r| *r != x && *r != d)
        .collect();
    let (k, magic, t, nf, r, c) = (regs[0], regs[1], regs[2], regs[3], regs[4], regs[5]);
    p.loadi(k, std::f32::consts::LOG2_E);
    p.loadi_bits(magic, 0x4b40_0000);
    p.mad(x, k, magic, t);
    p.sub(t, magic, nf);
    p.loadi_bits(k, 0x3f31_8000); // ln2_hi
    p.nmad(nf, k, x, r);
    p.loadi_bits(k, 0xb95e_8083); // ln2_lo
    p.nmad(nf, k, r, r);
    // q = 1/2 + r(1/6 + r(1/24 + r(1/120 + r(1/720 + r(1/5040 + r/40320)))))
    p.loadi(d, 1.0 / 40320.0);
    for coeff in [
        1.0 / 5040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
    ] {
        p.loadi(c, coeff);
        p.mad(d, r, c, d);
    }
    // p = r + r^2 q, into `d`.
    p.mul(r, r, nf);
    p.mad(nf, d, r, d);
    // h = 2^(n-1): `n = bits(t) - bits(magic)`, into the exponent of 0.5.
    p.isub_from(t, magic);
    p.shl(magic, 23, magic);
    p.loadi_bits(c, 0x3f00_0000);
    p.iadd(c, magic);
    p.loadi(c, 0.5);
    p.sub(magic, c, nf);
    p.mad(magic, d, nf, d);
    p.add(d, d, d);
    // The range, and a NaN.
    p.loadi(k, -18.0);
    p.if_(Cond::Less(x, k), |p| p.loadi(d, -1.0));
    p.loadi_bits(k, 0x42b1_7218); // 88.72284
    p.if_(Cond::LessEq(k, x), |p| p.loadi_bits(d, 0x7f80_0000));
    // The magnitude by mask: `SFPABS` leaves a negative NaN negative, and
    // `e^-NaN` came out `0` (found in 10.2e).
    p.loadi_bits(k, 0x7fff_ffff);
    p.and(x, k, t);
    p.loadi_bits(k, 0x7f80_0000);
    p.if_(Cond::Less(k, t), |p| p.loadi_bits(d, 0x7fc0_0000));
}
