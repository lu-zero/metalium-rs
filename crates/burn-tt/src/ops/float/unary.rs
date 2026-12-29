//! Unary functions, clamps and rounding, one SFPU op each.

use super::*;

macro_rules! unary_sfpu {
    ($name:ident, $kind:expr, $doc:literal) => {
        #[doc = $doc]
        pub fn $name(tensor: FloatTensor<TtBackend>) -> FloatTensor<TtBackend> {
            if let Some(t) = device_eltwise($kind, 0.0, &tensor, None) {
                return t;
            }
            fail(
                stringify!($name),
                format_args!("tensor=({})", context(&tensor)),
            )
        }
    };
}
unary_sfpu!(
    float_exp,
    tt_kernels::sfpu::ops::kind_sfpu::EXP,
    "`e^x` on the device where the data is, within `ops::EXP_BOUND` of the exact value, unsupported inputs fail."
);
unary_sfpu!(
    float_log,
    tt_kernels::sfpu::ops::kind_sfpu::LOG,
    "`ln x` on the device where the data is, within `ops::LOG_BOUND` of the exact value, unsupported inputs fail."
);

// S2 (10.2c): exact native bit operations, at any supported size.
unary_sfpu!(
    float_neg,
    kind_sfpu::NEG,
    "`-x`, the sign bit flipped (NaNs too), on the device where the data is, unsupported inputs fail."
);
unary_sfpu!(
    float_abs,
    kind_sfpu::ABS,
    "`|x|`, the sign bit cleared (NaNs too), on the device where the data is, unsupported inputs fail."
);
unary_sfpu!(
    float_pow2_floor,
    kind_sfpu::POW2_FLOOR,
    "`2^floor(log2 |x|)`, the exponent field alone, exact; `+0` for a zero or a denormal. The scale `MatmulMode::Accurate` slices by."
);
unary_sfpu!(
    float_pow2_floor_inv,
    kind_sfpu::POW2_FLOOR_INV,
    "`2^-floor(log2 |x|)`, exact, so `|x|` times it is in `[1, 2)`; `2^127` for a zero or a denormal, `2^-126` from `|x| >= 2^127`."
);
unary_sfpu!(
    float_sign,
    kind_sfpu::SIGN,
    "Flex's `sign` (a NaN itself, `+0` for a zero) on the device where the data is."
);

/// On the device where the data is, as `f32::clamp`; bounds `f32::clamp`
/// rejects (a NaN or crossed bounds) fail explicitly.
pub fn float_clamp(
    tensor: FloatTensor<TtBackend>,
    min: Scalar,
    max: Scalar,
) -> FloatTensor<TtBackend> {
    let (lo, hi) = (scalar_f32(min), scalar_f32(max));
    if !(lo.is_nan() || hi.is_nan() || lo > hi) {
        if let Some(t) = device_op(op2(kind_sfpu::CLAMP, lo, hi), &tensor, None, None) {
            return t;
        }
    }
    fail("float_clamp", format_args!("tensor=({})", context(&tensor)))
}

pub fn float_clamp_min(tensor: FloatTensor<TtBackend>, min: Scalar) -> FloatTensor<TtBackend> {
    let s = scalar_f32(min);
    if let Some(t) = device_eltwise(kind_sfpu::CLAMP_MIN, s, &tensor, None) {
        return t;
    }
    fail(
        "float_clamp_min",
        format_args!("tensor=({})", context(&tensor)),
    )
}

pub fn float_clamp_max(tensor: FloatTensor<TtBackend>, max: Scalar) -> FloatTensor<TtBackend> {
    let s = scalar_f32(max);
    if let Some(t) = device_eltwise(kind_sfpu::CLAMP_MAX, s, &tensor, None) {
        return t;
    }
    fail(
        "float_clamp_max",
        format_args!("tensor=({})", context(&tensor)),
    )
}

// S4 (10.2d): approximations within their derived bounds.
unary_sfpu!(
    float_sqrt,
    kind_sfpu::SQRT,
    "`sqrt x` on the device where the data is, within one ulp of the correctly rounded root, unsupported inputs fail."
);
unary_sfpu!(
    float_log1p,
    kind_sfpu::LOG1P,
    "`ln(1 + x)` on the device where the data is, within `ops::LOG1P_BOUND`, unsupported inputs fail."
);
// S4 (10.2e).
unary_sfpu!(
    float_tanh,
    kind_sfpu::TANH,
    "`tanh x` on the device where the data is, within `ops::TANH_BOUND`, unsupported inputs fail."
);
unary_sfpu!(
    float_erf,
    kind_sfpu::ERF,
    "`erf x` on the device where the data is, within `ops::ERF_BOUND`, unsupported inputs fail."
);
unary_sfpu!(
    float_sinh,
    kind_sfpu::SINH,
    "`sinh x` on the device where the data is, within `ops::SINH_BOUND`, unsupported inputs fail."
);
unary_sfpu!(
    float_cosh,
    kind_sfpu::COSH,
    "`cosh x` on the device where the data is, within `ops::COSH_BOUND`, unsupported inputs fail."
);
unary_sfpu!(
    float_asinh,
    kind_sfpu::ASINH,
    "`asinh x` on the device where the data is, within `ops::ASINH_BOUND`, unsupported inputs fail."
);
unary_sfpu!(
    float_acosh,
    kind_sfpu::ACOSH,
    "`acosh x` on the device where the data is, within `ops::ACOSH_BOUND`, unsupported inputs fail."
);
unary_sfpu!(
    float_atanh,
    kind_sfpu::ATANH,
    "`atanh x` on the device where the data is, within `ops::ATANH_BOUND`, unsupported inputs fail."
);
unary_sfpu!(
    float_sin,
    kind_sfpu::SIN,
    "`sin x` on the device where the data is, within `ops::SIN_BOUND` for every finite `x`, unsupported inputs fail."
);
unary_sfpu!(
    float_cos,
    kind_sfpu::COS,
    "`cos x` on the device where the data is, within `ops::COS_BOUND` for every finite `x`, unsupported inputs fail."
);
unary_sfpu!(
    float_tan,
    kind_sfpu::TAN,
    "`tan x` on the device where the data is, within `ops::TAN_BOUND` for every finite `x`, unsupported inputs fail."
);
unary_sfpu!(
    float_atan,
    kind_sfpu::ATAN,
    "`atan x` on the device where the data is, within `ops::ATAN_BOUND`, unsupported inputs fail."
);
unary_sfpu!(
    float_asin,
    kind_sfpu::ASIN,
    "`asin x` on the device where the data is, within `ops::ASIN_BOUND`, unsupported inputs fail."
);
unary_sfpu!(
    float_acos,
    kind_sfpu::ACOS,
    "`acos x` on the device where the data is, within `ops::ACOS_BOUND`, unsupported inputs fail."
);

/// A cast to the tensor's own dtype is the tensor -- Burn's compositions
/// cast to `F32` what already is (`hard_sigmoid`, forward and backward),
/// and a host round trip for nothing would undo residency. Other casts are
/// unsupported (S6).
pub fn float_round(tensor: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::ROUND, 0.0, &tensor, None)
        .unwrap_or_else(|| fail("float_round", context(&tensor)))
}

pub fn float_floor(tensor: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::FLOOR, 0.0, &tensor, None)
        .unwrap_or_else(|| fail("float_floor", context(&tensor)))
}

pub fn float_ceil(tensor: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::CEIL, 0.0, &tensor, None)
        .unwrap_or_else(|| fail("float_ceil", context(&tensor)))
}

pub fn float_trunc(tensor: TtTensor) -> TtTensor {
    device_eltwise(kind_sfpu::TRUNC, 0.0, &tensor, None)
        .unwrap_or_else(|| fail("float_trunc", context(&tensor)))
}
