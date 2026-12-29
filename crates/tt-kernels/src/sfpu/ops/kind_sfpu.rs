//! The element-wise ops beyond `crate::kind`'s, numbered above them.

/// Explicit SFPSTOCHRND modes: BF16 nearest/stochastic/toward-zero,
/// then TF32 nearest/stochastic/toward-zero. These preserve hardware bugs.
pub const HARDWARE_ROUND: u32 = 0x1b0;
/// `1 / a`, within one ulp of the correctly rounded reciprocal
/// (`Program::recip`).
pub const RECIP: u32 = 0x100;
/// `a / b`, within one ulp of the correctly rounded quotient.
pub const DIV: u32 = 0x101;
/// `a / s`.
pub const DIV_SCALAR: u32 = 0x102;
/// `e^a` (`exp_program`).
pub const EXP: u32 = 0x103;
/// `ln a` (`log_program`).
pub const LOG: u32 = 0x104;
/// `!a` of a `Bool` tensor (`isa-coverage.md` D3).
pub const BOOL_NOT: u32 = 0x105;
/// `a && b`, `Bool`.
pub const BOOL_AND: u32 = 0x106;
/// `a || b`, `Bool`.
pub const BOOL_OR: u32 = 0x107;
/// `a != b`, `Bool`.
pub const BOOL_XOR: u32 = 0x108;
/// `-a`: the sign bit flipped, NaNs included (S2; 10.2c).
pub const NEG: u32 = 0x109;
/// `|a|`: the sign bit cleared, NaNs included.
pub const ABS: u32 = 0x10a;
/// `1`, `-1`, `+0` for `a > 0`, `a < 0`, `±0`; a NaN itself.
pub const SIGN: u32 = 0x10b;
/// `a.clamp(scalar, scalar2)`, as `f32::clamp`: bounds neither NaN nor
/// crossed (a program is refused otherwise, as `f32::clamp` panics).
pub const CLAMP: u32 = 0x10c;
/// `a.max(scalar)` as Flex's `float_clamp_min`: a NaN on either side gives
/// the other, and equal values (`±0`) give the scalar.
pub const CLAMP_MIN: u32 = 0x10d;
/// `a.min(scalar)`, as [`CLAMP_MIN`] mirrored.
pub const CLAMP_MAX: u32 = 0x10e;
/// `a >= 0 ? a : scalar * a`.
pub const LEAKY_RELU: u32 = 0x10f;
/// `(scalar * a + scalar2).clamp(0, 1)`, two roundings.
pub const HARD_SIGMOID: u32 = 0x110;
/// IEEE comparisons, `F32` with `F32` to `Bool`: `-0 == +0`, a NaN
/// unordered (every one false but `NE`).
pub const EQ: u32 = 0x111;
pub const NE: u32 = 0x112;
pub const GT: u32 = 0x113;
pub const GE: u32 = 0x114;
pub const LT: u32 = 0x115;
pub const LE: u32 = 0x116;
/// The same against `scalar`.
pub const EQ_S: u32 = 0x117;
pub const NE_S: u32 = 0x118;
pub const GT_S: u32 = 0x119;
pub const GE_S: u32 = 0x11a;
pub const LT_S: u32 = 0x11b;
pub const LE_S: u32 = 0x11c;
/// `F32` to `Bool`.
pub const IS_NAN: u32 = 0x11d;
pub const IS_INF: u32 = 0x11e;
/// `mask ? scalar : a`, `a` `F32`, `mask` `Bool` (as `B`, which may be a
/// row or a column).
pub const MASK_FILL: u32 = 0x11f;
/// `mask ? c : a`: `F32`, `Bool`, `F32`, all one shape (ternary).
pub const MASK_WHERE: u32 = 0x120;
/// `a >= 0 ? a : b * a`, Flex's `prelu`: `LEAKY_RELU` with the slope a
/// tensor -- a row of per-channel slopes, broadcast.
pub const PRELU: u32 = 0x121;
/// `scalar` everywhere, exact (Flex's `ones` for `powi_scalar(x, 0)`).
pub const FILL: u32 = 0x122;
/// `sqrt(a)`, within one ulp of the correctly rounded root (S4, 10.2d).
pub const SQRT: u32 = 0x123;
/// `1 / sqrt(a)`, within [`super::RSQRT_BOUND`].
pub const RSQRT: u32 = 0x124;
/// `ln(1 + a)`, within [`super::LOG1P_BOUND`].
pub const LOG1P: u32 = 0x125;
/// `a^b` as `powf` (`super::pow_program`), within [`super::pow_bound`].
pub const POW: u32 = 0x126;
/// `a^s`, `s` the scalar.
pub const POW_S: u32 = 0x127;
/// `a^b`, `b` an `I32` tensor (`as f32` first, as Flex's `powi`).
pub const POW_I: u32 = 0x128;
/// An `I32` as `F32`, `as f32`'s rounding (Flex's `int_into_float`).
pub const I32_TO_F32: u32 = 0x129;
/// Exact nonnegative integral F32 index below 2^23 to I32 bits.
pub const INDEX_TO_I32: u32 = 0x160;
// Integer and boolean selects.
// Every one moves raw 32-bit words (`Format::Int32` loads and stores): no
// float conversion ever sees a datum, so denormals and NaN payloads survive.
/// `mask ? c : a`: `I32`, `Bool`, `I32`, all one shape (ternary).
pub const INT_MASK_WHERE: u32 = 0x161;
/// `mask ? c : a`: `Bool`, `Bool`, `Bool`, all one shape (ternary).
pub const BOOL_MASK_WHERE: u32 = 0x162;
/// `mask ? scalar : a`, `a` `I32` and `scalar` the raw 32-bit pattern
/// (`f32::from_bits`; never a float conversion). `mask` as `MASK_FILL`'s.
pub const INT_MASK_FILL: u32 = 0x163;
/// `mask ? scalar : a`, `a` `Bool` and `scalar`'s bits `0` or `1`.
pub const BOOL_MASK_FILL: u32 = 0x164;
/// `|a|` of an `I32`, wrapping: `i32::MIN` stays `i32::MIN` (Flex's
/// `wrapping_abs`).
pub const INT_ABS: u32 = 0x165;
/// `e^a - 1`, within [`super::EXPM1_BOUND`] (10.2e).
pub const EXPM1: u32 = 0x12a;
/// `1 / (1 + e^-a)` in Flex's two branches, within [`super::SIGMOID_BOUND`].
pub const SIGMOID: u32 = 0x12b;
/// `g * s * (1 - s)`, `s` the sigmoid's output (`A`) and `g` the gradient
/// (`B`), exact as Flex's order.
pub const SIGMOID_BACKWARD: u32 = 0x12c;
/// `tanh a`, within [`super::TANH_BOUND`].
pub const TANH: u32 = 0x12d;
/// `erf a`, within [`super::ERF_BOUND`].
pub const ERF: u32 = 0x12e;
/// `0.5 a (1 + erf(a/sqrt 2))` (Flex's `gelu`), within
/// [`super::GELU_BOUND`].
pub const GELU: u32 = 0x12f;
/// `g (Phi(a) + a phi(a))` from `a` (`A`) and the gradient `g` (`B`), within
/// [`super::gelu_backward_bound`].
pub const GELU_BACKWARD: u32 = 0x130;
/// `sinh a`, within [`super::SINH_BOUND`] (`super::sinh_cosh_program`).
pub const SINH: u32 = 0x131;
/// `cosh a`, within [`super::COSH_BOUND`].
pub const COSH: u32 = 0x132;
/// `asinh a`, within [`super::ASINH_BOUND`] (`super::asinh_acosh_program`).
pub const ASINH: u32 = 0x133;
/// `acosh a`, within [`super::ACOSH_BOUND`].
pub const ACOSH: u32 = 0x134;
/// `atanh a`, within [`super::ATANH_BOUND`] (`super::atanh_program`).
pub const ATANH: u32 = 0x135;
/// `ln(sigmoid a)` (Flex's `log_sigmoid`), within
/// [`super::LOG_SIGMOID_BOUND`] (`super::log_sigmoid_program`).
pub const LOG_SIGMOID: u32 = 0x136;
/// `g sigmoid(-a)` from `a` (`A`) and the gradient `g` (`B`), Flex's
/// `log_sigmoid_backward`, within [`super::SIGMOID_BOUND`] and the
/// product's rounding.
pub const LOG_SIGMOID_BACKWARD: u32 = 0x137;
/// `sin a`, within [`super::SIN_BOUND`] for every finite `a`
/// (`super::sin_cos_program`; 10.2f).
pub const SIN: u32 = 0x138;
/// `cos a`, within [`super::COS_BOUND`].
pub const COS: u32 = 0x139;
/// `tan a`, within [`super::TAN_BOUND`] for every finite `a`
/// (`super::tan_program`).
pub const TAN: u32 = 0x13a;
/// `atan a`, within [`super::ATAN_BOUND`] (`super::atan_program`).
pub const ATAN: u32 = 0x13b;
/// `atan2(a, b)` as `f32::atan2` (`a` the `y`), within
/// [`super::ATAN2_BOUND`] (`super::atan2_program`).
pub const ATAN2: u32 = 0x13c;
/// `asin a`, within [`super::ASIN_BOUND`] (`super::asin_acos_program`).
pub const ASIN: u32 = 0x13d;
/// `acos a`, within [`super::ACOS_BOUND`].
pub const ACOS: u32 = 0x13e;
/// Boolean integer 0/1 to F32, exact.
pub const BOOL_TO_F32: u32 = 0x13f;
/// Boolean integer 0/1 copied to a typed I32 buffer, exact.
pub const BOOL_TO_I32: u32 = 0x140;
/// `((a % b) + b) % b` in `f32`, `burn-flex`'s `float_remainder`, bit for
/// bit (`super::rem`).
pub const REM: u32 = 0x141;
/// [`REM`] with a scalar `b` (`float_remainder_scalar`).
pub const REM_S: u32 = 0x142;
pub const ROUND: u32 = 0x190;
pub const FLOOR: u32 = 0x191;
pub const CEIL: u32 = 0x192;
pub const TRUNC: u32 = 0x193;
pub const F32_TO_I32: u32 = 0x194;
/// `2^floor(log2 |a|)`: the exponent field alone (`a & 0x7f800000`), exact. Zero and
/// denormals give `+0`; infinities and NaNs give `+inf`.
pub const POW2_FLOOR: u32 = 0x195;
/// `2^-floor(log2 |a|)`: the exponent field `254 - e` (`0x7f000000 - (a & 0x7f800000)`), exact,
/// so `a * POW2_FLOOR_INV(a)` is in `[1, 2)`. Zero and denormals (`e = 0`) give `2^127`;
/// `e >= 254` (`|a| >= 2^127`, whose inverse is not a normal number, and infinities and
/// NaNs) saturate to `2^-126`.
pub const POW2_FLOOR_INV: u32 = 0x196;
// I32 operations; scalar immediates carry raw I32 bits.
pub const INT_ADD: u32 = 0x170;
pub const INT_SUB: u32 = 0x171;
pub const INT_MUL: u32 = 0x172;
pub const INT_AND: u32 = 0x173;
pub const INT_OR: u32 = 0x174;
pub const INT_XOR: u32 = 0x175;
pub const INT_SHL: u32 = 0x176;
pub const INT_SHR: u32 = 0x177;
pub const INT_EQ: u32 = 0x178;
pub const INT_NE: u32 = 0x179;
pub const INT_GT: u32 = 0x17a;
pub const INT_GE: u32 = 0x17b;
pub const INT_LT: u32 = 0x17c;
pub const INT_LE: u32 = 0x17d;
pub const INT_NOT: u32 = 0x17e;
pub const INT_DIV: u32 = 0x18e;
pub const INT_REM: u32 = 0x18f;
pub const INT_DIV_S: u32 = 0x1a0;
pub const INT_REM_S: u32 = 0x1a1;
pub const INT_ADD_S: u32 = 0x180;
pub const INT_SUB_S: u32 = 0x181;
pub const INT_MUL_S: u32 = 0x182;
pub const INT_AND_S: u32 = 0x183;
pub const INT_OR_S: u32 = 0x184;
pub const INT_XOR_S: u32 = 0x185;
pub const INT_SHL_S: u32 = 0x186;
pub const INT_SHR_S: u32 = 0x187;
pub const INT_EQ_S: u32 = 0x188;
pub const INT_NE_S: u32 = 0x189;
pub const INT_GT_S: u32 = 0x18a;
pub const INT_GE_S: u32 = 0x18b;
pub const INT_LT_S: u32 = 0x18c;
pub const INT_LE_S: u32 = 0x18d;
/// `relu(a + b)`: compound fused addition and ReLU in one SFPU pass.
pub const ADD_RELU: u32 = 0x1f0;
/// `x * sigmoid(x)`: Burn's `silu`, as `SIGMOID` then `MUL(x, s)` compute it, in one pass
/// (the same instructions, the sigmoid kept in a register: bit for bit the two ops).
pub const SILU: u32 = 0x1f1;
/// `silu(x) * y`: `SILU` then `MUL(t, y)`, in one pass, bit for bit the three ops.
pub const SILU_MUL: u32 = 0x1f2;
/// `exp(x - y)`: `SUB` then `EXP` in one pass, the difference kept in a register -- bit for
/// bit the two ops (every `SFPMAD` result is flushed, so the difference is never a
/// denormal the FP32 store would keep). A softmax's numerator, `y` its row's maximum as a
/// column broadcast.
pub const SUB_EXP: u32 = 0x1f3;
/// `c + a * b`: `MUL` then `ADD(c, product)`, in one pass, two roundings -- bit for bit the
/// two ops (the product is an `SFPMAD` result, flushed, so its FP32 store would keep no
/// denormal). RoPE's `x cos + rotate(x) sin`, `c` the first product.
pub const MUL_ADD: u32 = 0x1f4;
/// `mask ? fill : a * scale`, the scalars `[scale, fill]`: `MUL_SCALAR` then `MASK_FILL`, in one
/// pass -- bit for bit the two ops (the product is stored as `MUL_SCALAR` stores it, and the
/// fill as an FP32 store keeps it: a zero, a normal number or an infinity; [`code_for`]
/// refuses any other). An attention's scaled, masked scores, `mask` (as `MASK_FILL`'s) a row.
pub const SCALE_MASK_FILL: u32 = 0x1f5;
/// `c + (a + b)`: `ADD` then `ADD(c, sum)`, in one pass, two roundings -- bit for bit the two
/// ops (the first sum is an `SFPMAD` result, flushed, so its FP32 store would keep no
/// denormal). A row-parallel product's halves summed into the residual (`a`, `b` the two
/// cards' partials, `c` the residual: `docs/guide/multi-card.md`).
pub const ADD_ADD: u32 = 0x1f6;
/// End of the original contiguous activation range. Additional kinds
/// occupy the documented integer, rounding and index ranges below.
pub const LAST: u32 = BOOL_TO_I32;
