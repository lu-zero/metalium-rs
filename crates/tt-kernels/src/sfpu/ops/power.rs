//! `sqrt`, `rsqrt` and `pow` with its special values.

use super::super::{Cond, Format, LReg, Program};
use super::exp_log::{exp_program, log_program, EXP_BOUND, LOG_BOUND};

/// [`sqrt_program`]'s bound for the reciprocal root, relative.
pub const RSQRT_BOUND: f64 = 4.1 / 16_777_216.0;

/// `sqrt x` (or, `inverse`, `1/sqrt x`) of `x` into `d`; `x` kept, every
/// other register scratch.
///
/// The seed is the bit trick `0x5f3759df - bits(x) / 2` (within `e0 <=
/// 0.0344` of `1/sqrt x` for every positive normal `x`); three Newton steps
/// `y += y/2 (1 - x y^2)`, each taking `e` to `1.5 e^2` plus its four
/// roundings: `e1 <= 1.78e-3`, `e2 <= 4.8e-6`, `e3 <= 3.5e-11 + 4u` (`u =
/// 2^-24`) -- `x y` is formed before `y` multiplies it again, so `x y^2` never
/// leaves the normal range. So `1/sqrt x` within [`RSQRT_BOUND`] `= 4.1u`. The
/// root is `s = x y`, then one correction `s += (y/2)(x - s^2)` with the
/// residual in one rounding (`SFPMAD`): `s` within `5.1u` before it, so within
/// half an ulp plus `O(25u^2)` after -- at most one ulp from the correctly
/// rounded root, as `Program::recip` is from its reciprocal.
///
/// `sqrt(±0) = ±0`, `sqrt(+inf) = +inf`, anything negative (a negative
/// denormal included, as Flex has it) NaN, a NaN stays one; a positive
/// denormal flushes, so its root is `+0` (numerics row D). `1/sqrt`: `±inf`
/// for `±0`, `+0` for `+inf`, NaN as `sqrt`.
pub fn sqrt_program(p: &mut Program, x: LReg, d: LReg, inverse: bool) {
    use LReg as R;
    let regs: Vec<LReg> = [R::L0, R::L1, R::L2, R::L3, R::L4, R::L5, R::L6, R::L7]
        .into_iter()
        .filter(|r| *r != x && *r != d)
        .collect();
    let (y, t, h, c) = (regs[0], regs[1], regs[2], regs[3]);
    // The seed: `magic - (bits(x) >> 1)`.
    p.mov(x, y);
    p.loadi_bits(c, (-1i32) as u32);
    p.shr_by(c, y);
    p.loadi_bits(c, 0x5f37_59df);
    p.isub_from(c, y);
    p.loadi(c, 0.5);
    for _ in 0..3 {
        // `h = x y`, `t = 1 - h y`, `y += (y/2) t`.
        p.mul(x, y, h);
        p.nmad(h, y, LReg::ONE, t);
        p.mul(y, c, h);
        p.mad(h, t, y, y);
    }
    if inverse {
        p.mov(y, d);
    } else {
        // `s = x y`; `s += (y/2)(x - s^2)`.
        p.mul(x, y, d);
        p.nmad(d, d, x, t);
        p.mul(y, c, h);
        p.mad(h, t, d, d);
    }
    // The special lanes, in the total order: `±0` and a positive denormal
    // (`|x| < 2^-126`), `+inf`, then everything negative but `-0`, and NaNs.
    p.abs(x, t);
    p.loadi_bits(c, 0x0080_0000);
    p.if_(Cond::Less(t, c), |p| {
        if inverse {
            p.loadi_bits(h, 0x7f80_0000);
            p.copy_sign(h, x, d);
        } else {
            // `±0` (a positive denormal flushes to `+0`).
            p.loadi_bits(h, 0x8000_0000);
            p.and(x, h, d);
        }
    });
    p.loadi_bits(c, 0x7f80_0000);
    p.if_(Cond::LessEq(c, x), |p| {
        if inverse {
            p.mov(LReg::ZERO, d);
        } else {
            p.mov(c, d);
        }
    });
    // Negative and not `-0`: below `-0` in the total order; a NaN above
    // `+inf` or below `-inf`.
    p.loadi_bits(c, 0x8000_0000);
    p.if_(Cond::Less(x, c), |p| p.loadi_bits(d, 0x7fc0_0000));
    p.loadi_bits(c, 0x7f80_0000);
    p.if_(Cond::Less(c, x), |p| p.loadi_bits(d, 0x7fc0_0000));
}

/// `n`, a two's-complement `i32`, as FP32 in place, rounding to nearest even
/// as `as f32` does: the magnitude made sign-magnitude for `SFPCAST`, the sign
/// put back; `i32::MIN`, whose magnitude has no 31-bit form, by name. `t`, `c`
/// scratch.
pub(super) fn i32_to_float(p: &mut Program, n: LReg, t: LReg, c: LReg) {
    p.mov(n, t);
    p.if_(Cond::Lt0(n), |p| p.isub_from(LReg::ZERO, t));
    p.sm32_to_float(t, t);
    p.if_(Cond::Lt0(n), |p| p.neg(t, t));
    p.loadi_bits(c, 0x8000_0000);
    p.xor(n, c);
    p.if_(Cond::Eq0(c), |p| p.loadi(t, -2_147_483_648.0));
    p.mov(t, n);
}

/// `pow`'s bound at `(x, y)`, relative: the chain computes `e^z`,
/// `z = y ln|x|`, and `ln|x|` (within `LOG_BOUND`) and the product's rounding
/// (`2^-24`) move `z` by `|z| (LOG_BOUND + 2^-24)` -- which `e^z` turns into
/// that relative error -- on top of `exp`'s own `EXP_BOUND`; the factor
/// `1.01` covers the products of the small terms. So a large `|z|` (a result
/// near the range's ends) carries a large bound: `4.3e-5` at `|z| = 88`.
pub fn pow_bound(x: f32, y: f32) -> f64 {
    // `0 ln 0` and the like: a special value, exact.
    let z = (y as f64 * (x.abs() as f64).ln()).abs();
    let z = if z.is_finite() { z } else { 0.0 };
    z * (LOG_BOUND + 1.0 / 16_777_216.0) * 1.01 + EXP_BOUND
}

/// Where [`pow_program`] reads `y`, for one row group.
#[derive(Copy, Clone, Debug)]
pub(super) enum PowY {
    Row(u32),
    IntRow(u32),
    Scalar(f32),
}

impl PowY {
    pub(super) fn at(self, o: u32) -> Self {
        match self {
            PowY::Row(r) => PowY::Row(r + o),
            PowY::IntRow(r) => PowY::IntRow(r + o),
            s => s,
        }
    }

    /// `y` into `d` as FP32 raw bits; `t`, `c` scratch.
    pub(super) fn load(self, p: &mut Program, d: LReg, t: LReg, c: LReg) {
        match self {
            PowY::Row(r) => p.load(d, Format::Int32, r),
            PowY::IntRow(r) => {
                p.load(d, Format::Int32, r);
                i32_to_float(p, d, t, c);
            }
            PowY::Scalar(s) => p.loadi_bits(d, s.to_bits()),
        }
    }
}

/// `powf(x, y)` of `x` at `Dst` row `x_row` into `L7` (raw bits): `e^(y
/// ln|x|)` by [`log_program`], a multiply and [`exp_program`] -- one program
/// since the runner repeats a long row loop (X8) -- then [`pow_fix`]'s
/// special values over it; within [`pow_bound`].
pub(super) fn pow_program(p: &mut Program, x_row: u32, y: PowY) {
    use LReg as R;
    p.load(R::L0, Format::Fp32, x_row);
    p.abs(R::L0, R::L0);
    log_program(p, R::L0, R::L7);
    // A denormal `y` is flushed as the multiply's operand (numerics row D).
    y.load(p, R::L1, R::L2, R::L3);
    p.mul(R::L7, R::L1, R::L0);
    exp_program(p, R::L0, R::L7);
    p.load(R::L0, Format::Int32, x_row);
    y.load(p, R::L1, R::L2, R::L3);
    pow_fix(p);
}

/// `powf`'s special values over `e = e^(y ln|x|)` ([`pow_program`]'s general
/// case): `x` in `L0`, `y` in `L1`, `e` in `L7` (raw bits), the result in `L7`.
///
/// Each scope over the last: a negative finite non-zero base gives NaN for a
/// non-integer `y` and is negated for an odd one (`-inf` and `-0` take only
/// the sign: their magnitudes, `inf` and `0` from `e^(±inf)`, are already
/// right); `y = ±inf` is `1` at `|x| = 1`, else `+inf` where `|x| > 1` meets
/// `y > 0` or `|x| < 1` meets `y < 0`, else `+0`; a NaN anywhere NaN; `x = 1`
/// gives `1`, and `y = ±0` gives `1`, whatever the other. `y` is an integer
/// where `|y| >= 2^23`, or where `|y| + 2^23` rounded back is `|y|`; odd where
/// the integer's last bit is (`|y| < 2^24`).
pub fn pow_fix(p: &mut Program) {
    use LReg as R;
    let (x, y, res, ax, ay, flags, t, c) = (R::L0, R::L1, R::L7, R::L2, R::L3, R::L4, R::L5, R::L6);
    p.loadi_bits(c, 0x7fff_ffff);
    p.and(x, c, ax);
    p.and(y, c, ay);
    // `flags`: 0 not an integer, 1 an even integer, 3 an odd one.
    p.mov(R::ZERO, flags);
    p.loadi_bits(c, 0x4b00_0000); // 2^23
    p.if_(Cond::Less(ay, c), |p| {
        p.add(ay, c, t);
        p.sub(t, c, c);
        p.if_(Cond::LessEq(c, ay), |p| {
            p.if_(Cond::LessEq(ay, c), |p| {
                p.loadi_bits(flags, 1);
                p.loadi_bits(c, 1);
                p.and(t, c, c);
                p.if_(Cond::Ne0(c), |p| p.loadi_bits(flags, 3));
            })
        });
    });
    p.loadi_bits(c, 0x4b00_0000);
    p.if_(Cond::LessEq(c, ay), |p| {
        p.loadi_bits(t, 0x7f80_0000);
        p.if_(Cond::Less(ay, t), |p| {
            p.loadi_bits(flags, 1);
            p.loadi_bits(t, 0x4b80_0000); // 2^24
            p.if_(Cond::Less(ay, t), |p| {
                p.loadi_bits(c, 1);
                p.and(ay, c, c);
                p.if_(Cond::Ne0(c), |p| p.loadi_bits(flags, 3));
            });
        });
    });
    // A negative base.
    p.loadi_bits(c, 0x7f80_0000);
    p.if_(Cond::Lt0(x), |p| {
        p.if_else(
            Cond::Eq0(flags),
            // Not an integer: NaN, unless the base is `-0` or `-inf`.
            |p| {
                p.if_(Cond::Ne0(ax), |p| {
                    p.if_(Cond::Less(ax, c), |p| p.loadi_bits(res, 0x7fc0_0000))
                })
            },
            |p| {
                p.loadi_bits(t, 2);
                p.and(flags, t, t);
                p.if_(Cond::Ne0(t), |p| p.neg(res, res));
            },
        )
    });
    // `y = ±inf`.
    p.if_(Cond::LessEq(c, ay), |p| {
        p.if_(Cond::LessEq(ay, c), |p| {
            p.mov(R::ZERO, res);
            p.if_(Cond::Lt0(y), |p| {
                p.if_(Cond::Less(ax, R::ONE), |p| p.mov(c, res))
            });
            p.if_(Cond::Gte0(y), |p| {
                p.if_(Cond::Less(R::ONE, ax), |p| p.mov(c, res))
            });
            p.if_(Cond::LessEq(ax, R::ONE), |p| {
                p.if_(Cond::LessEq(R::ONE, ax), |p| p.mov(R::ONE, res))
            });
        })
    });
    // NaNs.
    p.if_(Cond::Less(c, ax), |p| p.loadi_bits(res, 0x7fc0_0000));
    p.if_(Cond::Less(c, ay), |p| p.loadi_bits(res, 0x7fc0_0000));
    // `1^y` and `x^0`.
    p.if_(Cond::LessEq(x, R::ONE), |p| {
        p.if_(Cond::LessEq(R::ONE, x), |p| p.mov(R::ONE, res))
    });
    p.if_(Cond::Eq0(ay), |p| p.mov(R::ONE, res));
}
