//! Comparisons, predicates and masks.

use super::*;

macro_rules! compare {
    ($name:ident, $kind:expr) => {
        /// An IEEE comparison on the device where the data is (a row or
        /// column broadcast on the right), its `Bool` resident; unsupported inputs fail.
        pub fn $name(
            lhs: FloatTensor<TtBackend>,
            rhs: FloatTensor<TtBackend>,
            out_dtype: burn_backend::BoolDType,
        ) -> BoolTensor<TtBackend> {
            if let Some(t) = device_eltwise($kind, 0.0, &lhs, Some(&rhs)) {
                return retyped(t, out_dtype.into());
            }
            fail(
                stringify!($name),
                format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
            )
        }
    };
}
compare!(float_equal, kind_sfpu::EQ);
compare!(float_not_equal, kind_sfpu::NE);
compare!(float_greater, kind_sfpu::GT);
compare!(float_greater_equal, kind_sfpu::GE);
compare!(float_lower, kind_sfpu::LT);
compare!(float_lower_equal, kind_sfpu::LE);

macro_rules! compare_elem {
    ($name:ident, $kind:expr) => {
        /// Against a scalar converted as Flex converts it (`f64`, then
        /// `f32`), on the device where the data is; unsupported inputs fail.
        pub fn $name(
            lhs: FloatTensor<TtBackend>,
            rhs: Scalar,
            out_dtype: burn_backend::BoolDType,
        ) -> BoolTensor<TtBackend> {
            use num_traits::ToPrimitive;
            let s = rhs.to_f64().expect("a float scalar") as f32;
            if let Some(t) = device_eltwise($kind, s, &lhs, None) {
                return retyped(t, out_dtype.into());
            }
            fail(stringify!($name), format_args!("lhs=({})", context(&lhs)))
        }
    };
}
compare_elem!(float_equal_elem, kind_sfpu::EQ_S);
compare_elem!(float_not_equal_elem, kind_sfpu::NE_S);
compare_elem!(float_greater_elem, kind_sfpu::GT_S);
compare_elem!(float_greater_equal_elem, kind_sfpu::GE_S);
compare_elem!(float_lower_elem, kind_sfpu::LT_S);
compare_elem!(float_lower_equal_elem, kind_sfpu::LE_S);

macro_rules! predicate {
    ($name:ident, $kind:expr) => {
        /// On the device where the data is, its `Bool` resident; unsupported inputs fail.
        pub fn $name(
            tensor: FloatTensor<TtBackend>,
            out_dtype: burn_backend::BoolDType,
        ) -> BoolTensor<TtBackend> {
            if let Some(t) = device_eltwise($kind, 0.0, &tensor, None) {
                return retyped(t, out_dtype.into());
            }
            fail(
                stringify!($name),
                format_args!("tensor=({})", context(&tensor)),
            )
        }
    };
}
predicate!(float_is_nan, kind_sfpu::IS_NAN);
predicate!(float_is_inf, kind_sfpu::IS_INF);

/// `mask ? value : x` on the device where the data is (the mask may be a
/// row or column of `x`'s matrix), every bit of `x` kept; unsupported inputs fail.
pub fn float_mask_fill(
    tensor: FloatTensor<TtBackend>,
    mask: BoolTensor<TtBackend>,
    value: Scalar,
) -> FloatTensor<TtBackend> {
    if let Some(t) = device_eltwise(
        kind_sfpu::MASK_FILL,
        scalar_f32(value),
        &tensor,
        Some(&mask),
    ) {
        return t;
    }
    fail(
        "float_mask_fill",
        format_args!("tensor=({}), mask=({})", context(&tensor), context(&mask)),
    )
}

/// `mask ? value : tensor * scale` in one SFPU pass (`kind_sfpu::SCALE_MASK_FILL`), bit for
/// bit `float_mask_fill(float_mul_scalar(tensor, scale), mask, value)`: an attention's scaled,
/// masked scores. That composition where the pass does not apply.
pub fn float_scale_mask_fill(
    tensor: FloatTensor<TtBackend>,
    scale: Scalar,
    mask: BoolTensor<TtBackend>,
    value: Scalar,
) -> FloatTensor<TtBackend> {
    let op = op2(
        kind_sfpu::SCALE_MASK_FILL,
        scalar_f32(scale),
        scalar_f32(value),
    );
    if let Some(t) = device_op(op, &tensor, Some(&mask), None) {
        return t;
    }
    float_mask_fill(float_mul_scalar(tensor, scale), mask, value)
}

/// `mask ? value : x`, all three one shape, on the device where the data is;
/// unsupported inputs fail.
pub fn float_mask_where(
    tensor: FloatTensor<TtBackend>,
    mask: BoolTensor<TtBackend>,
    value: FloatTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    let op = op2(kind_sfpu::MASK_WHERE, 0.0, 0.0);
    if mask.shape() == tensor.shape() {
        if let Some(t) = device_op(op, &tensor, Some(&mask), Some(&value)) {
            return t;
        }
    }
    // An operand that needs broadcasting -- a `[1, t, t]` score against a
    // `[batch, t, t]` mask, a row of values -- is expanded by device copies
    // to the common shape, as the integer and Boolean variants do; what the
    // device cannot take fails there, naming the operation and operands.
    mask_where_native(
        "float_mask_where",
        kind_sfpu::MASK_WHERE,
        tensor,
        mask,
        value,
    )
}
