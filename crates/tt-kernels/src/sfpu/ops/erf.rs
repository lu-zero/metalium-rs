//! `erf` and `gelu`, and the Chebyshev fits they and the inverse trigonometric functions evaluate.

use super::super::{Cond, Format, LReg, Program};
use super::exp_log::exp_program;

/// The function a [`Piece`] fits, in `f64`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Fit {
    /// `erfcx(a) = e^(a^2) erfc(a)` ([`erfcx64`]).
    Erfcx,
    /// `atan(sqrt s) / sqrt s`, `1` at `s = 0` (10.2f): `atan t = t G(t^2)`.
    AtanSqrt,
    /// `(asin(sqrt s)/sqrt s - 1)/s`, `1/6` at `s = 0`: `asin t = t + t^3
    /// K(t^2)`, the fit's roundings only in the correction (`asin t/t` near
    /// 1.05 would cost an ulp of a binade it barely enters).
    AsinSqrt,
}

impl Fit {
    pub fn eval(self, x: f64) -> f64 {
        match self {
            Fit::Erfcx => erfcx64(x),
            Fit::AtanSqrt if x == 0.0 => 1.0,
            Fit::AtanSqrt => libm::atan(x.sqrt()) / x.sqrt(),
            // The series below `1e-3`, where the difference would cancel:
            // `asin y / y = sum (2n)!/(4^n n!^2 (2n + 1)) y^2n`, to `n = 6`.
            Fit::AsinSqrt if x < 1.0e-3 => [
                1.0 / 6.0,
                3.0 / 40.0,
                5.0 / 112.0,
                35.0 / 1152.0,
                63.0 / 2816.0,
                231.0 / 13312.0,
            ]
            .iter()
            .rev()
            .fold(0.0, |acc, c| acc * x + c),
            Fit::AsinSqrt => (libm::asin(x.sqrt()) / x.sqrt() - 1.0) / x,
        }
    }
}

/// A Chebyshev fit of `fit` over `[lo, hi)`, of degree `deg`: its error over
/// every float of the interval is measured by
/// `transcendental::every_fit_and_its_evaluation_are_within_their_parts`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Piece {
    pub lo: f64,
    pub hi: f64,
    pub deg: usize,
    pub fit: Fit,
}

/// The fit [`erfc_mid`] uses: where `erf` is `1 - erfc` without loss.
pub const ERFC_MID: Piece = Piece {
    lo: 0.5,
    hi: 3.92,
    deg: 16,
    fit: Fit::Erfcx,
};
/// The fit beyond it, for `erfc` itself (the normal CDF's far tail, `gelu`):
/// to 9.3, past which `erfc` is below `2^-126` relative to anything it
/// multiplies there.
pub const ERFC_TAIL: Piece = Piece {
    lo: 3.92,
    hi: 9.3,
    deg: 12,
    fit: Fit::Erfcx,
};
/// `atan`'s core on `[0, 1]` ([`atan_program`](super::atan_program)): `atan(sqrt s)/sqrt s` is
/// analytic but for the branch point at `s = -1`, so the series falls as
/// `(3 + sqrt 8)^-k`.
pub const ATAN_FIT: Piece = Piece {
    lo: 0.0,
    hi: 1.0,
    deg: 13,
    fit: Fit::AtanSqrt,
};
/// `asin`'s core on `[0, 0.49]` ([`asin_acos_program`](super::asin_acos_program)): [`Fit::AsinSqrt`],
/// its branch point at `s = 1`.
pub const ASIN_FIT: Piece = Piece {
    lo: 0.0,
    hi: 0.49,
    deg: 16,
    fit: Fit::AsinSqrt,
};
/// Every piece a program uses, each fitted once.
pub const PIECES: [Piece; 4] = [ERFC_MID, ERFC_TAIL, ATAN_FIT, ASIN_FIT];
pub const ERFC_LO: f64 = ERFC_MID.lo;
pub const ERFC_HI: f64 = ERFC_MID.hi;
pub const ERFC_DEG: usize = ERFC_MID.deg;

/// `erfcx(x) = e^(x^2) erfc(x)` in `f64`, from `libm`'s `erfc`.
pub fn erfcx64(x: f64) -> f64 {
    libm::erfc(x) * (x * x).exp()
}

/// The Chebyshev coefficients of `erfcx` on `[ERFC_LO, ERFC_HI]` ([`piece_cheb`]
/// of [`ERFC_MID`]).
pub fn erfcx_cheb() -> &'static [f32] {
    piece_cheb(ERFC_MID)
}

/// The Chebyshev coefficients of `piece`'s function on its interval, `c_0`
/// halved (`f = c_0 + sum c_k T_k(t)`), as `f32`, computed once from
/// [`Fit::eval`] at 64 Chebyshev nodes -- in the builder, so no coefficient
/// is transcribed from anywhere. Each function is smooth on its interval, so
/// the series converges fast; the truncation and the rounding of each
/// coefficient to `f32` are both inside the measured fit error.
pub fn piece_cheb(piece: Piece) -> &'static [f32] {
    static CELLS: [std::sync::OnceLock<Vec<f32>>; PIECES.len()] =
        [const { std::sync::OnceLock::new() }; PIECES.len()];
    let i = PIECES
        .iter()
        .position(|q| *q == piece)
        .expect("a piece of `PIECES`");
    CELLS[i].get_or_init(|| {
        let m = 64usize;
        let (mid, half) = ((piece.hi + piece.lo) / 2.0, (piece.hi - piece.lo) / 2.0);
        let f: Vec<f64> = (0..m)
            .map(|j| {
                let th = std::f64::consts::PI * (j as f64 + 0.5) / m as f64;
                piece.fit.eval(mid + half * th.cos())
            })
            .collect();
        (0..=piece.deg)
            .map(|k| {
                let c: f64 = (0..m)
                    .map(|j| {
                        let th = std::f64::consts::PI * (j as f64 + 0.5) / m as f64;
                        f[j] * (k as f64 * th).cos()
                    })
                    .sum::<f64>()
                    * 2.0
                    / m as f64;
                (if k == 0 { c / 2.0 } else { c }) as f32
            })
            .collect()
    })
}

/// The Clenshaw sum of [`erfcx_cheb`] at `a` as the SFPU computes it, in
/// `f32` with `fma_bh`: what the program's `Q` is, for the tests to hold.
pub fn erfcx_clenshaw_f32(a: f32) -> f32 {
    piece_clenshaw_f32(ERFC_MID, a)
}

/// [`erfcx_clenshaw_f32`] for any [`Piece`].
pub fn piece_clenshaw_f32(piece: Piece, a: f32) -> f32 {
    use tt_isa::numerics::fma_bh;
    let (s1, s0) = clenshaw_map(piece);
    let f = |x: f32| x.to_bits();
    let g = f32::from_bits;
    let t = g(fma_bh(f(a), f(s1), f(s0)));
    let tt = g(fma_bh(f(t), f(1.0), f(t)));
    let c = piece_cheb(piece);
    let (mut b1, mut b2) = (0.0f32, 0.0f32);
    for k in (1..=piece.deg).rev() {
        let tmp = g(fma_bh(f(1.0), f(c[k]), f(-b2)));
        let b0 = g(fma_bh(f(tt), f(b1), f(tmp)));
        b2 = b1;
        b1 = b0;
    }
    let tmp = g(fma_bh(f(1.0), f(c[0]), f(-b2)));
    g(fma_bh(f(t), f(b1), f(tmp)))
}

/// `t = s1 a + s0` maps `piece`'s interval to `[-1, 1]`.
fn clenshaw_map(piece: Piece) -> (f32, f32) {
    let s1 = 2.0 / (piece.hi - piece.lo);
    let s0 = -(piece.hi + piece.lo) / (piece.hi - piece.lo);
    (s1 as f32, s0 as f32)
}

/// `erfc(a)` for `a` in `[ERFC_LO, ERFC_HI)` (`a` in `L0`, which is spilled at
/// `spill` and `spill + 64`) into `L7`: `e^(-a^2) erfcx(a)`, the square split
/// exactly (`a^2 = hi + lo`, `lo` by an fma) so the exponential's argument is
/// exact to first order -- `e^(-hi)(1 - lo)` -- and `erfcx` by the Clenshaw
/// recurrence over [`erfcx_cheb`] (stable where Horner on the monomial form
/// of a degree-16 fit would not be). Lanes outside the interval get a finite
/// value the caller replaces. Every register scratch.
pub fn erfc_mid(p: &mut Program, spill: u32) {
    use LReg as R;
    erfc_exp(p, spill, false);
    p.load(R::L0, Format::Int32, spill);
    clenshaw(p, ERFC_MID, R::L6);
    p.load(R::L0, Format::Int32, spill + 64);
    // `E (1 - lo)` as a product of normals: `E - E lo` would form `E lo`,
    // which is denormal from `E < 2^-110` and which `SFPMAD` then drops (found
    // in 10.2e, `gelu` near `x = -13`).
    p.sub(R::ONE, R::L0, R::L0);
    p.mul(R::L7, R::L0, R::L7);
    p.mul(R::L7, R::L6, R::L7);
}

/// Veltkamp's split of `a` into `hi + lo`, twelve significant bits each, `c`
/// holding `4097` (`2^12 + 1`): every product of two halves is exact even in
/// `SFPMAD`'s 27-bit product, which is what Dekker's exact product needs here
/// -- the SFPU's multiply-add is not fused (`VectorUnitMAD.md`: the
/// product keeps four extra bits, then a sticky one), so `fma(a, b, -fl(a b))`
/// is not the product's rounding error on this hardware (found in 10.2e).
/// `a` times 4097 must be finite.
pub(super) fn split12(p: &mut Program, a: LReg, hi: LReg, lo: LReg, c: LReg) {
    p.mul(a, c, lo);
    p.sub(lo, a, hi);
    p.sub(lo, hi, hi);
    p.sub(a, hi, lo);
}

/// [`split12`] of an `f32` on the host, as the SFPU computes it.
pub(super) fn split12_host(a: f32) -> (f32, f32) {
    let t = a * 4097.0;
    let hi = t - (t - a);
    (hi, a - hi)
}

/// `e^(-hi)` into `L7`, `a` in `L0` spilled at `spill` and `lo` -- with
/// `a^2 = hi + lo` exactly to the last term (Dekker: `a = ah + al` split,
/// `hi = fl(ah^2 + 2 ah al)`, `lo` its exact remainder plus `al^2`; each
/// product of halves exact), plus a correction already at `spill + 128` if
/// `extra` (`2 v_hi v_lo`, where `a` is the high part of a split argument) --
/// at `spill + 64`. `a < 2^115`. Every register scratch.
fn erfc_exp(p: &mut Program, spill: u32, extra: bool) {
    use LReg as R;
    let (sa, slo) = (spill, spill + 64);
    p.store(R::L0, Format::Int32, sa);
    p.loadi(R::L6, 4097.0);
    split12(p, R::L0, R::L1, R::L2, R::L6);
    // `p2 = 2 ah al` (exact); `hi = fl(ah^2 + p2)`; `d = hi - ah^2` (exact,
    // Fast2Sum, `ah^2 >= p2`); `lo = (p2 - d) + al^2`.
    p.mul(R::L1, R::L2, R::L3);
    p.add(R::L3, R::L3, R::L3);
    p.mad(R::L1, R::L1, R::L3, R::L4);
    p.nmad(R::L1, R::L1, R::L4, R::L5);
    p.sub(R::L3, R::L5, R::L3);
    p.mad(R::L2, R::L2, R::L3, R::L3);
    if extra {
        p.load(R::L5, Format::Int32, spill + 128);
        p.add(R::L3, R::L5, R::L3);
    }
    p.store(R::L3, Format::Int32, slo);
    p.neg(R::L4, R::L2);
    exp_program(p, R::L2, R::L7);
}

/// The Clenshaw sum of `piece`'s fit at `a` (`L0`, kept) into `out`;
/// `L1..L6` but `out` and `L7` scratch.
pub(super) fn clenshaw(p: &mut Program, piece: Piece, out: LReg) {
    use LReg as R;
    let (s1, s0) = clenshaw_map(piece);
    p.loadi(R::L1, s1);
    p.loadi(R::L2, s0);
    p.mad(R::L0, R::L1, R::L2, R::L1);
    p.add(R::L1, R::L1, R::L2);
    let (t, tt) = (R::L1, R::L2);
    let free: Vec<LReg> = [R::L3, R::L4, R::L5, R::L6]
        .into_iter()
        .filter(|r| *r != out)
        .collect();
    let (mut b1, mut b2, tmp) = (free[0], free[1], free[2]);
    p.mov(R::ZERO, b1);
    p.mov(R::ZERO, b2);
    let c = piece_cheb(piece);
    for k in (1..=piece.deg).rev() {
        p.loadi(tmp, c[k]);
        p.sub(tmp, b2, tmp);
        // `b0` into `b2`'s register; then the names rotate.
        p.mad(tt, b1, tmp, b2);
        std::mem::swap(&mut b1, &mut b2);
    }
    p.loadi(tmp, c[0]);
    p.sub(tmp, b2, tmp);
    p.mad(t, b1, tmp, out);
}

/// `erf`'s Taylor series below [`ERFC_LO`]: `x P(x^2)`, `P` to `t^8` (the next
/// term under `2.5e-11` of the sum at `|x| = 1/2`), in Horner form. `x` in
/// `L0` (kept), the result in `d`, `L1..L5` scratch.
fn erf_taylor(p: &mut Program, d: LReg) {
    use LReg as R;
    p.mul(R::L0, R::L0, R::L1);
    let two_rtpi = 2.0 / std::f64::consts::PI.sqrt();
    let mut fact = 1.0f64;
    let coeff: Vec<f32> = (0..=8)
        .map(|n| {
            if n > 0 {
                fact *= n as f64;
            }
            (two_rtpi * if n % 2 == 0 { 1.0 } else { -1.0 } / (fact * (2 * n + 1) as f64)) as f32
        })
        .collect();
    p.loadi(d, coeff[8]);
    for n in (0..8).rev() {
        p.loadi(R::L2, coeff[n]);
        p.mad(d, R::L1, R::L2, d);
    }
    p.mul(d, R::L0, d);
}

/// [`erf_program`]'s derived bound, relative.
pub const ERF_BOUND: f64 = 10.5 / 16_777_216.0;

/// [`erfc_mid`]'s relative bound (and its tail piece's): `EXP_BOUND` (2.2u),
/// `lo`'s correction (u), the measured evaluation and fit together (under
/// 5.25u: 5.07u on [`ERFC_MID`], 3.48u on [`ERFC_TAIL`]), two roundings (2u).
pub const ERFC_BOUND: f64 = 10.5 / 16_777_216.0;

/// `erf x` of `x` (in `L0`, raw bits, spilled at `spill..spill + 192`) into `L7`.
///
/// Below `|x| = 1/2` the Taylor series ([`erf_taylor`]); from there to 3.92,
/// `1 - erfc(|x|)` with the sign ([`erfc_mid`]: `erfc <= 0.48`, so its
/// relative error reaches `erf` scaled by `erfc/erf <= 0.92`); from 3.92 `±1`
/// (`erfc(3.92) < 2^-24`). Error, in `u = 2^-24`: the series' Horner roundings
/// are damped by `t = x^2 <= 1/4` to under `1.2u`, the square and the final
/// product `u` each; the tail's `erfc` is within `EXP_BOUND` (2.2u, the
/// exponential of an exact argument), `u` (`lo`'s first-order correction drops
/// `lo^2/2 < 2^-46`), the Clenshaw sum's measured error (under 5u, mostly the
/// interval map `t = s1 a + s0` rounded) and the fit's (under 0.25u; both over
/// every float, `every_fit_and_its_evaluation_are_within_their_parts`), and
/// two roundings, `2u` -- [`ERFC_BOUND`] `= 10.5u` -- of which `erf` takes at
/// most `0.92`, plus the subtraction's `u`: under [`ERF_BOUND`] `= 10.5u` in
/// all. A denormal flushes
/// (its `erf` is `+0`/`-0`); a NaN stays one.
pub fn erf_program(p: &mut Program, spill: u32) {
    use LReg as R;
    let sx = spill + 128;
    p.store(R::L0, Format::Int32, sx);
    p.loadi_bits(R::L1, 0x7fff_ffff);
    p.and(R::L0, R::L1, R::L0);
    erfc_mid(p, spill);
    // `1 - erfc`, magnitude, into `L7`.
    p.sub(R::ONE, R::L7, R::L7);
    p.load(R::L0, Format::Int32, sx);
    erf_taylor(p, R::L6);
    p.copy_sign(R::L7, R::L0, R::L5);
    p.mov(R::L5, R::L7);
    p.loadi_bits(R::L1, 0x7fff_ffff);
    p.and(R::L0, R::L1, R::L2);
    p.loadi(R::L1, ERFC_LO as f32);
    p.if_(Cond::Less(R::L2, R::L1), |p| p.mov(R::L6, R::L7));
    p.loadi(R::L1, ERFC_HI as f32);
    p.if_(Cond::LessEq(R::L1, R::L2), |p| {
        p.copy_sign(R::ONE, R::L0, R::L7)
    });
    p.loadi_bits(R::L1, 0x7f80_0000);
    p.if_(Cond::Less(R::L1, R::L2), |p| {
        p.loadi_bits(R::L7, 0x7fc0_0000)
    });
}

/// [`gelu_program`]'s derived bound for `gelu`, relative.
pub const GELU_BOUND: f64 = 12.5 / 16_777_216.0;

/// The bound on `gelu_backward(x, g)`'s error, absolute: the derivative `Phi +
/// x phi` can cancel (it is zero near `x = -0.75`), so its bound is on each
/// term's magnitude -- `GELU_BOUND` of `Phi`, `5.2u` of `|x| phi` (the
/// exponential of an exact argument, `lo`'s correction, the constant's and the
/// product's roundings), a rounding of the sum -- times `|g|`, and the final
/// product's rounding.
pub fn gelu_backward_bound(x: f32, g: f32) -> f64 {
    let u = 1.0 / 16_777_216.0;
    let (x, g) = (x as f64, (g as f64).abs());
    let phi = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let cdf = 0.5 * libm::erfc(-x / std::f64::consts::SQRT_2);
    let d = cdf + x * phi;
    (GELU_BOUND * cdf + 5.2 * u * x.abs() * phi + u * d.abs()) * g + u * (g * d).abs()
}

/// Flex's `gelu` (`0.5 x (1 + erf(x/sqrt 2))`) of `x` (in `L0`, raw bits) into
/// `L7` -- or with `grad` (a `Dst` row) its `gelu_backward`, `g (Phi + x
/// phi)`. Spills at `spill..spill + 256`.
///
/// `2 Phi = 1 + erf(v)`, `v = x/sqrt 2`, each range by the branch that does
/// not cancel: below `|v| = 1/2` `1 + erf(v)` by the series; above it
/// `erfc(|v|)` (for `v < 0`) or `2 - erfc(v)`, `erfc` by [`ERFC_MID`] to 3.92
/// and [`ERFC_TAIL`] to 9.3 -- so the far negative side, where Flex's own `1 +
/// erf` cancels, is relatively accurate. `v` is split, `v_hi + v_lo` with the
/// constant's own error in `v_lo`, and `e^(-v^2)` takes `2 v_hi v_lo` in its
/// first-order correction: the argument is exact to `2^-47`, which the tail's
/// `e^(-v^2)` would otherwise amplify by `2 v^2`. Error of `gelu`, relative, in
/// `u`: `erfc` within `ERFC_BOUND` (10.5u; the fits evaluated at `v_hi`, `u`
/// more), its complement `2 - erfc` within a third of that, the series path
/// `4.5u`, the product `h 2Phi` (`h = x/2`, exact) `u`: under [`GELU_BOUND`] `=
/// 12.5u`. The derivative's density is `e^(-v^2)/sqrt(2 pi)`, from the same
/// exponential ([`gelu_backward_bound`]). `gelu(-inf)` is NaN as Flex's is (`-inf
/// * 0`), `+inf` itself, a NaN stays one.
pub fn gelu_exp_program(p: &mut Program, spill: u32) {
    use LReg as R;
    let (s_a, s_lo, s_x2, s_x) = (spill, spill + 64, spill + 128, spill + 192);
    let c = std::f32::consts::FRAC_1_SQRT_2;
    let c_tail = (std::f64::consts::FRAC_1_SQRT_2 - c as f64) as f32;
    let (c_hi, c_lo) = split12_host(c);
    p.store(R::L0, Format::Int32, s_x);
    // Dekker's product `x c = v_hi + err`, `x` split (`x_hi`, `x_lo`), `c`'s
    // halves from the host; `v_lo = err + x c_tail`, the constant's own error.
    p.loadi(R::L6, 4097.0);
    split12(p, R::L0, R::L1, R::L2, R::L6);
    p.loadi(R::L6, c);
    p.mul(R::L0, R::L6, R::L3);
    p.neg(R::L3, R::L4);
    p.loadi(R::L6, c_hi);
    p.mad(R::L1, R::L6, R::L4, R::L4);
    p.loadi(R::L5, c_lo);
    p.mad(R::L1, R::L5, R::L4, R::L4);
    p.mad(R::L2, R::L6, R::L4, R::L4);
    p.mad(R::L2, R::L5, R::L4, R::L4);
    p.loadi(R::L6, c_tail);
    p.mad(R::L0, R::L6, R::L4, R::L4);
    // `v_hi` in `L3`, `v_lo` in `L4`; the correction `2 v_hi v_lo`.
    p.mul(R::L3, R::L4, R::L5);
    p.add(R::L5, R::L5, R::L5);
    p.store(R::L5, Format::Int32, s_x2);
    p.loadi_bits(R::L5, 0x7fff_ffff);
    p.and(R::L3, R::L5, R::L0);
    // Beyond 9.3 (and where `a 4097` would overflow) `e^(-v^2)` is `0`: the
    // split's arithmetic is then not to be trusted, and nothing needs it.
    p.loadi(R::L5, ERFC_TAIL.hi as f32);
    p.if_(Cond::LessEq(R::L5, R::L0), |p| p.mov(R::ZERO, R::L0));
    erfc_exp(p, s_a, true);
    // `E = e^(-hi) (1 - lo)` into `L7`.
    p.load(R::L1, Format::Int32, s_lo);
    // `E (1 - lo)` as a product of normals: `E - E lo` would form `E lo`,
    // which is denormal from `E < 2^-110` and which `SFPMAD` then drops (found
    // in 10.2e, `gelu` near `x = -13`).
    p.sub(R::ONE, R::L1, R::L1);
    p.mul(R::L7, R::L1, R::L7);
    p.load(R::L0, Format::Int32, s_x);
    p.loadi(R::L1, std::f32::consts::FRAC_1_SQRT_2);
    p.mul(R::L0, R::L1, R::L1);
    p.loadi_bits(R::L2, 0x7fff_ffff);
    p.and(R::L1, R::L2, R::L1);
    p.loadi(R::L2, ERFC_TAIL.hi as f32);
    p.if_(Cond::LessEq(R::L2, R::L1), |p| p.mov(R::ZERO, R::L7));
    // A NaN sorts above 9.3 too: it stays one.
    p.loadi_bits(R::L2, 0x7f80_0000);
    p.if_(Cond::Less(R::L2, R::L1), |p| {
        p.loadi_bits(R::L7, 0x7fc0_0000)
    });
}

/// [`gelu_exp_program`]'s output, `e` in `L7` -- with `x` in `L0`, as it
/// leaves them -- to `gelu` into `L7`, or with `grad` (a `Dst` row) to
/// `gelu_backward`. Spills at `spill..spill + 256`, [`gelu_exp_program`]'s.
pub fn gelu_program(p: &mut Program, spill: u32, grad: Option<u32>) {
    use LReg as R;
    let (s_a, s_e, s_q, s_x) = (spill, spill + 64, spill + 128, spill + 192);
    let c = std::f32::consts::FRAC_1_SQRT_2;
    p.store(R::L0, Format::Int32, s_x);
    p.loadi(R::L1, c);
    p.mul(R::L0, R::L1, R::L1);
    p.loadi_bits(R::L3, 0x7fff_ffff);
    p.and(R::L1, R::L3, R::L0);
    p.store(R::L0, Format::Int32, s_a);
    p.store(R::L7, Format::Int32, s_e);
    // Both fits at `a = |v_hi|`; the first waits in a slot.
    clenshaw(p, ERFC_MID, R::L6);
    p.store(R::L6, Format::Int32, s_q);
    clenshaw(p, ERFC_TAIL, R::L6);
    p.loadi(R::L1, ERFC_MID.hi as f32);
    p.if_(Cond::Less(R::L0, R::L1), |p| {
        p.load(R::L6, Format::Int32, s_q)
    });
    // `Q` waits in its slot, `E` in `L7` (and its slot).
    p.store(R::L6, Format::Int32, s_q);
    // The series at `v_hi` (`L0`), into `L6`: `2 Phi` below `|v| = 1/2`.
    p.load(R::L1, Format::Int32, s_x);
    p.loadi(R::L2, c);
    p.mul(R::L1, R::L2, R::L0);
    erf_taylor(p, R::L6);
    p.add(R::L6, R::ONE, R::L6);
    // `v >= 1/2`: `2 - E Q`, and `2` from 3.92.
    p.load(R::L7, Format::Int32, s_e);
    p.load(R::L5, Format::Int32, s_q);
    p.loadi_bits(R::L3, 0x7fff_ffff);
    p.and(R::L0, R::L3, R::L4);
    p.loadi(R::L3, ERFC_MID.lo as f32);
    p.if_(Cond::LessEq(R::L3, R::L4), |p| {
        p.if_(Cond::Gte0(R::L0), |p| {
            p.mul(R::L7, R::L5, R::L2);
            p.loadi(R::L3, 2.0);
            p.sub(R::L3, R::L2, R::L6);
        })
    });
    p.loadi(R::L3, ERFC_MID.hi as f32);
    p.if_(Cond::LessEq(R::L3, R::L4), |p| {
        p.if_(Cond::Gte0(R::L0), |p| p.loadi(R::L6, 2.0))
    });
    // `x` into `L0`, the branches' flag `a >= 1/2 and v < 0` kept as `L4`
    // (`a`) and `L1` (`v`'s sign, from `x`).
    p.load(R::L0, Format::Int32, s_x);
    p.loadi(R::L1, 0.5);
    p.mul(R::L0, R::L1, R::L2);
    let negative_far = |p: &mut Program, then: &dyn Fn(&mut Program)| {
        p.loadi(R::L3, ERFC_MID.lo as f32);
        p.if_(Cond::LessEq(R::L3, R::L4), |p| {
            p.if_(Cond::Lt0(R::L0), then)
        });
    };
    let beyond = |p: &mut Program, then: &dyn Fn(&mut Program)| {
        p.loadi(R::L3, ERFC_TAIL.hi as f32);
        p.if_(Cond::LessEq(R::L3, R::L4), |p| {
            p.if_(Cond::Lt0(R::L0), then)
        });
    };
    match grad {
        None => {
            // `(x/2) 2Phi`; on the negative side `((x/2) E) Q`, which no
            // intermediate underflows (`E Q` alone would, from `x` near -13).
            p.mul(R::L2, R::L6, R::L7);
            negative_far(p, &|p| {
                p.load(R::L6, Format::Int32, s_e);
                p.mul(R::L2, R::L6, R::L6);
                p.mul(R::L6, R::L5, R::L7);
            });
            beyond(p, &|p| p.mul(R::L2, R::ZERO, R::L7));
        }
        Some(g) => {
            // `Phi + x phi`, `phi = E / sqrt(2 pi)`; on the negative side
            // `E (Q/2 + x / sqrt(2 pi))`, for the same reason.
            let k = (1.0 / (2.0 * std::f64::consts::PI).sqrt()) as f32;
            p.mul(R::L6, R::L1, R::L6);
            p.loadi(R::L3, k);
            p.mul(R::L7, R::L3, R::L2);
            p.mad(R::L0, R::L2, R::L6, R::L6);
            negative_far(p, &|p| {
                p.mul(R::L5, R::L1, R::L5);
                p.loadi(R::L3, k);
                p.mad(R::L0, R::L3, R::L5, R::L5);
                p.load(R::L7, Format::Int32, s_e);
                p.mul(R::L7, R::L5, R::L6);
            });
            beyond(p, &|p| p.mov(R::ZERO, R::L6));
            // `±inf`: Flex's `x * pdf` is `inf * 0`, a NaN.
            p.loadi_bits(R::L3, 0x7fff_ffff);
            p.and(R::L0, R::L3, R::L4);
            p.loadi_bits(R::L3, 0x7f80_0000);
            p.if_(Cond::LessEq(R::L3, R::L4), |p| {
                p.loadi_bits(R::L6, 0x7fc0_0000)
            });
            p.load(R::L1, Format::Fp32, g);
            p.mul(R::L1, R::L6, R::L7);
        }
    }
}
