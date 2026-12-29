//! Binary and scalar arithmetic, remainders and powers.

use super::*;

macro_rules! binary {
    ($name:ident, $kind:expr) => {
        /// On the device where the data is ([`super::device_eltwise`]),
        /// unsupported inputs fail.
        pub fn $name(
            lhs: FloatTensor<TtBackend>,
            rhs: FloatTensor<TtBackend>,
        ) -> FloatTensor<TtBackend> {
            if let Some(t) = device_eltwise($kind, 0.0, &lhs, Some(&rhs)) {
                return t;
            }
            fail(
                stringify!($name),
                format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
            )
        }
    };
}
binary!(float_add, kind::ADD);
binary!(float_sub, kind::SUB);
binary!(float_mul, kind::MUL);
// Within one ulp of Flex's correctly rounded quotient, not bit for bit:
// an SFPU approximation (`tt_kernels::sfpu::ops::kind_sfpu::DIV`).
binary!(float_div, tt_kernels::sfpu::ops::kind_sfpu::DIV);

/// `atan2(lhs, rhs)` on the device where the data is, within
/// `ops::ATAN2_BOUND`, a denormal operand read as a zero of its sign; else
/// Flex's. Operands of one shape only: a broadcast is refused, not sent to
/// the host -- the device has no program for it (its row form would not
/// fit a slot, `isa-coverage.md` 10.2f), and burn-flex is not to be
/// relied on.
pub fn float_atan2(
    lhs: FloatTensor<TtBackend>,
    rhs: FloatTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    if lhs.shape() != rhs.shape() {
        fail(
            "float_atan2",
            format_args!(
                "lhs=({}), rhs=({}); expand operands to one shape first (isa-coverage.md 10.2f)",
                context(&lhs),
                context(&rhs)
            ),
        );
    }
    let kind = tt_kernels::sfpu::ops::kind_sfpu::ATAN2;
    if let Some(t) = device_eltwise(kind, 0.0, &lhs, Some(&rhs)) {
        return t;
    }
    fail(
        "float_atan2",
        format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
    )
}

/// `1/x` on the device where the data is, within one ulp of Flex's
/// (`kind_sfpu::RECIP`), unsupported inputs fail.
pub fn float_recip(tensor: FloatTensor<TtBackend>) -> FloatTensor<TtBackend> {
    if let Some(t) = device_eltwise(tt_kernels::sfpu::ops::kind_sfpu::RECIP, 0.0, &tensor, None) {
        return t;
    }
    fail("float_recip", format_args!("tensor=({})", context(&tensor)))
}

/// `x / s` on the device where the data is, within one ulp of Flex's
/// (`kind_sfpu::DIV_SCALAR`), unsupported inputs fail.
pub fn float_div_scalar(lhs: FloatTensor<TtBackend>, rhs: Scalar) -> FloatTensor<TtBackend> {
    use num_traits::ToPrimitive;
    let s = rhs.to_f64().expect("a float scalar") as f32;
    if let Some(t) = device_eltwise(tt_kernels::sfpu::ops::kind_sfpu::DIV_SCALAR, s, &lhs, None) {
        return t;
    }
    fail("float_div_scalar", format_args!("lhs=({})", context(&lhs)))
}

/// On the device where the data is, unsupported inputs fail. The scalar is converted
/// exactly as Flex converts it (`to_f64() as f32`, `burn-flex`
/// `ops/binary.rs:454`).
pub fn float_mul_scalar(lhs: FloatTensor<TtBackend>, rhs: Scalar) -> FloatTensor<TtBackend> {
    use num_traits::ToPrimitive;
    let s = rhs.to_f64().expect("a float scalar") as f32;
    if let Some(t) = device_eltwise(kind::MUL_SCALAR, s, &lhs, None) {
        return t;
    }
    fail("float_mul_scalar", format_args!("lhs=({})", context(&lhs)))
}

/// On the device where the data is, unsupported inputs fail; the scalar converted as
/// Flex converts it.
pub fn float_add_scalar(lhs: FloatTensor<TtBackend>, rhs: Scalar) -> FloatTensor<TtBackend> {
    use num_traits::ToPrimitive;
    let s = rhs.to_f64().expect("a float scalar") as f32;
    if let Some(t) = device_eltwise(kind::ADD_SCALAR, s, &lhs, None) {
        return t;
    }
    fail("float_add_scalar", format_args!("lhs=({})", context(&lhs)))
}

/// `x - s` as `x + (-s)`: the same bits in IEEE arithmetic, signed zeros
/// included (`ADD_SCALAR`). On the device where the data is, unsupported inputs fail.
pub fn float_sub_scalar(lhs: FloatTensor<TtBackend>, rhs: Scalar) -> FloatTensor<TtBackend> {
    use num_traits::ToPrimitive;
    let s = rhs.to_f64().expect("a float scalar") as f32;
    if let Some(t) = device_eltwise(kind::ADD_SCALAR, -s, &lhs, None) {
        return t;
    }
    fail("float_sub_scalar", format_args!("lhs=({})", context(&lhs)))
}

/// `x^y`, `y` a tensor of `x`'s shape, on the device where the data is
/// (within `ops::pow_bound`); unsupported inputs fail.
pub fn float_powf(
    lhs: FloatTensor<TtBackend>,
    rhs: FloatTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    if let Some(t) = device_pow(&lhs, PowY::Tensor(&rhs)) {
        return t;
    }
    if let Some((l, r)) = broadcast_pair("float_powf", &lhs, &rhs) {
        if let Some(t) = device_pow(&l, PowY::Tensor(&r)) {
            return t;
        }
    }
    fail(
        "float_powf",
        format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
    )
}

/// `x^y`, `y` an integer tensor, as Flex's `powf(x, y as f32)`.
pub fn float_powi(
    lhs: FloatTensor<TtBackend>,
    rhs: IntTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    if let Some(t) = device_pow(&lhs, PowY::Int(&rhs)) {
        return t;
    }
    if let Some((l, r)) = broadcast_pair("float_powi", &lhs, &rhs) {
        if let Some(t) = device_pow(&l, PowY::Int(&r)) {
            return t;
        }
    }
    fail(
        "float_powi",
        format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
    )
}

/// `x^v` for a non-integer `v`, as Flex's `float_powf_scalar_impl`.
pub fn float_powf_scalar_impl(
    tensor: FloatTensor<TtBackend>,
    value: Scalar,
) -> FloatTensor<TtBackend> {
    use num_traits::ToPrimitive;
    let v = value.to_f64().expect("a float scalar") as f32;
    if let Some(t) = device_pow(&tensor, PowY::Scalar(v)) {
        return t;
    }
    fail(
        "float_powf_scalar_impl",
        format_args!("tensor=({})", context(&tensor)),
    )
}

/// Flex's dispatch, on the device's ops: `0` ones, `1` the tensor, `2` a
/// product, `-1` and `-2` reciprocals, anything else `powf`.
pub fn float_powi_scalar(lhs: FloatTensor<TtBackend>, rhs: Scalar) -> FloatTensor<TtBackend> {
    use num_traits::ToPrimitive;
    match rhs.to_i64().expect("an integer exponent") {
        0 => {
            if let Some(t) = device_eltwise(kind_sfpu::FILL, 1.0, &lhs, None) {
                return t;
            }
            fail("float_powi_scalar", format_args!("lhs=({})", context(&lhs)))
        }
        1 => lhs,
        2 => float_mul(lhs.clone(), lhs),
        -1 => float_recip(lhs),
        -2 => float_recip(float_mul(lhs.clone(), lhs)),
        _ => float_powf_scalar_impl(lhs, rhs),
    }
}

/// Flex's: an integer exponent is `powi_scalar`'s.
pub fn float_powf_scalar(tensor: FloatTensor<TtBackend>, value: Scalar) -> FloatTensor<TtBackend> {
    match value.try_as_integer() {
        Some(exp) => float_powi_scalar(tensor, exp),
        None => float_powf_scalar_impl(tensor, value),
    }
}

/// `((lhs % rhs) + rhs) % rhs` element-wise, Flex's formula, on the device
/// where the data is; operands that do not fit the device's element-wise
/// path fail, naming the operation and both operands.
pub fn float_remainder(
    lhs: FloatTensor<TtBackend>,
    rhs: FloatTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    let (sl, sr) = (lhs.shape().to_vec(), rhs.shape().to_vec());
    let (lhs, rhs) = if sl == sr {
        (lhs, rhs)
    } else {
        let Some(common) = broadcast_shape(&sl, &sr) else {
            fail(
                "float_remainder",
                format_args!(
                    "lhs=({}), rhs=({}): the shapes do not broadcast",
                    context(&lhs),
                    context(&rhs)
                ),
            )
        };
        let shape = burn_backend::Shape::from(common);
        (
            expanded(&lhs, shape.clone(), "float_remainder"),
            expanded(&rhs, shape, "float_remainder"),
        )
    };
    device_eltwise(kind_sfpu::REM, 0.0, &lhs, Some(&rhs)).unwrap_or_else(|| {
        fail(
            "float_remainder",
            format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
        )
    })
}

/// `((lhs % s) + s) % s` with the scalar converted as Flex converts it
/// (`to_f64() as f32`, `burn-flex` `ops/binary.rs`), on the device where
/// the data is.
pub fn float_remainder_scalar(lhs: FloatTensor<TtBackend>, rhs: Scalar) -> FloatTensor<TtBackend> {
    let s = rhs.to_f64().expect("a float scalar") as f32;
    device_eltwise(kind_sfpu::REM_S, s, &lhs, None).unwrap_or_else(|| {
        fail(
            "float_remainder_scalar",
            format_args!("lhs=({}), rhs={rhs:?}", context(&lhs)),
        )
    })
}
