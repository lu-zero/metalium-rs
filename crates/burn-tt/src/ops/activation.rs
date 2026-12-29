//! Burn's activation functions on the device.

use super::*;
use burn_backend::Scalar;
use tt_kernels::kind;

/// On the device where the data is, unsupported inputs fail.
pub fn relu(tensor: FloatTensor<TtBackend>) -> FloatTensor<TtBackend> {
    if let Some(t) = device_eltwise(kind::RELU, 0.0, &tensor, None) {
        return t;
    }
    fail("relu", format_args!("tensor=({})", context(&tensor)))
}

/// Burn's own composition (`ActivationOps::softmax`'s default) -- a max, a
/// broadcast subtract, `exp`, a sum and a broadcast divide -- through this
/// backend's ops, so on a device-resident matrix every step runs on the
/// device; unsupported inputs fail with metadata.
pub fn softmax(tensor: FloatTensor<TtBackend>, dim: usize) -> FloatTensor<TtBackend> {
    match device_softmax(&tensor, dim, SoftmaxKind::Plain) {
        Some(t) => t,
        None => fail("softmax", format_args!("tensor=({})", context(&tensor))),
    }
}

/// Burn's own composition (`ActivationOps::log_softmax`'s default: the
/// max-shifted log-sum-exp), on the device; unsupported inputs fail.
pub fn log_softmax(tensor: FloatTensor<TtBackend>, dim: usize) -> FloatTensor<TtBackend> {
    match device_softmax(&tensor, dim, SoftmaxKind::Log) {
        Some(t) => t,
        None => fail("log_softmax", format_args!("tensor=({})", context(&tensor))),
    }
}

/// Burn's own composition (`ActivationOps::softmin`'s default: the
/// softmax of `-x`), on the device -- the negation exact; unsupported inputs fail.
pub fn softmin(tensor: FloatTensor<TtBackend>, dim: usize) -> FloatTensor<TtBackend> {
    match device_softmax(&tensor, dim, SoftmaxKind::Softmin) {
        Some(t) => t,
        None => fail("softmin", format_args!("tensor=({})", context(&tensor))),
    }
}

/// Which of the three softmax compositions [`device_softmax`] runs: the
/// plain softmax, the log-softmax (max-shifted log-sum-exp), or the
/// softmin (the softmax of the negation).
#[derive(Copy, Clone, Debug)]
enum SoftmaxKind {
    Plain,
    Log,
    Softmin,
}

impl SoftmaxKind {
    /// The `(log, negate)` pair the composition's steps take.
    fn flags(self) -> (bool, bool) {
        match self {
            Self::Plain => (false, false),
            Self::Log => (true, false),
            Self::Softmin => (false, true),
        }
    }
}

/// Softmax (or log-softmax) of `t` along `dim` -- or the softmin, the
/// softmax of its negation -- every step on the device.
///
/// A plain resident matrix goes straight to [`device_softmax_matrix`]. Any
/// other float tensor on the device -- another rank (an attention score
/// `[batch, heads, t, t]`), a transposed matrix, an axis that is not the
/// last -- has `dim` moved last and the rest flattened into rows, so the
/// same device composition runs on a `[rows, len]` matrix, and the result
/// is put back by the inverse reshape and swap. Each step is the
/// backend's own device op (a view where the strides allow it, else a
/// native copy), so nothing visits the host. `None` for what the matrix
/// path refuses: another dtype, an empty tensor, a device without GDDR.
fn device_softmax(t: &TtTensor, dim: usize, kind: SoftmaxKind) -> Option<TtTensor> {
    if resident_matrix(t) && dim <= 1 {
        return device_softmax_matrix(t, dim, kind);
    }
    let shape = t.shape().to_vec();
    let rank = shape.len();
    if dim >= rank
        || shape.contains(&0)
        || t.dtype() != DType::F32
        || !t.is_storable()
        || !crate::server::supports_dram(t.device)
    {
        return None;
    }
    let len = shape[dim];
    let rows = shape.iter().product::<usize>() / len;
    let last = rank - 1;
    let moved = if dim == last {
        t.clone()
    } else {
        float::float_swap_dims(t.clone(), dim, last)
    };
    let moved_shape = moved.shape().to_vec();
    let matrix = float::float_reshape(moved, burn_backend::Shape::new([rows, len]));
    // A transposed matrix (a `transpose()` of the input) is read through its
    // strides: copy it to a plain one, which is what the composition takes.
    let matrix = if matrix.is_transposed() {
        TtTensor::on_device(
            plain_dram(&matrix),
            burn_backend::Shape::new([rows, len]),
            DType::F32,
            matrix.device,
        )
    } else {
        matrix
    };
    let out = device_softmax_matrix(&matrix, 1, kind)?;
    let out = float::float_reshape(out, burn_backend::Shape::from(moved_shape));
    Some(if dim == last {
        out
    } else {
        float::float_swap_dims(out, dim, last)
    })
}

/// [`device_softmax`] of a plain resident rank-2 matrix along its own
/// `dim` (0 or 1): decided once, on the whole input, so the small per-row
/// statistics in the middle stay on the device too.
fn device_softmax_matrix(t: &TtTensor, dim: usize, kind: SoftmaxKind) -> Option<TtTensor> {
    use super::float::device_reduce_ungated as reduce;
    use tt_kernels::sfpu::ops::kind_sfpu;
    use tt_kernels::sfpu::reduce::ReduceOp;
    if !resident_matrix(t) || dim > 1 {
        return None;
    }
    let (log, negate) = kind.flags();
    let neg;
    let t = if negate {
        neg = device_eltwise_ungated(kind_sfpu::NEG, 0.0, t, None)?;
        &neg
    } else {
        t
    };
    if !log && !negate && dim == 1 {
        if let Some(p) = softmax_short_rows(t) {
            return Some(p);
        }
    }
    let max = reduce(t, ReduceOp::Max, dim)?;
    if log {
        let shifted = device_eltwise_ungated(kind::SUB, 0.0, t, Some(&max))?;
        let exp = device_eltwise_ungated(kind_sfpu::EXP, 0.0, &shifted, None)?;
        let sum = reduce(&exp, ReduceOp::Sum, dim)?;
        let log_sum = device_eltwise_ungated(kind_sfpu::LOG, 0.0, &sum, None)?;
        device_eltwise_ungated(kind::SUB, 0.0, &shifted, Some(&log_sum))
    } else {
        // `exp(t - max)` in one pass, bit for bit `SUB` then `EXP`.
        let exp = device_eltwise_ungated(kind_sfpu::SUB_EXP, 0.0, t, Some(&max))?;
        let sum = reduce(&exp, ReduceOp::Sum, dim)?;
        device_eltwise_ungated(kind_sfpu::DIV, 0.0, &exp, Some(&sum))
    }
}

/// The plain softmax over each row of `t` as one op where [`super::softmax_short`] is on and
/// it takes `t` ([`softmax_short_applies`]): bit for bit the composition below, its padding
/// zeroed (`Session::softmax_short`).
fn softmax_short_rows(t: &TtTensor) -> Option<TtTensor> {
    if !super::softmax_short() {
        return None;
    }
    let _op = crate::report::enter("tt_softmax", true);
    softmax_short_last(t, None)
}

/// Whether `t` (any rank, the softmax over its last dimension) takes the short-row softmax
/// as one op: plain F32 storage on a device that keeps tensors in GDDR, the element-wise ops
/// on the SFPU (not the matrix mode, whose composition differs), and rows of
/// `tt_kernels::tensor::softmax_short_fits`. The knob is not read here.
pub(crate) fn softmax_short_applies(t: &TtTensor) -> bool {
    let shape = t.shape().to_vec();
    let Some(&cols) = shape.last() else {
        return false;
    };
    let rows = shape.iter().product::<usize>() / cols.max(1);
    t.dtype() == DType::F32
        && t.storage_format() == crate::storage::StorageFormat::F32
        && !shape.contains(&0)
        && t.is_storable()
        && crate::server::supports_dram(t.device)
        && !matches!(
            crate::server::elementwise_mode(t.device),
            crate::ElementwiseMode::Matrix { .. }
        )
        && tt_kernels::tensor::softmax_short_fits(rows, cols)
}

/// The plain softmax over the last dimension of `t` (of `t * scale`, where given: attention's
/// scores and their scale) as one op (`Session::softmax_short`, on `t` stored as
/// `[rows, last]`), eagerly and for `Tt`'s fusion stream (`fusion::chain::SOFTMAX` and
/// `SCALED_SOFTMAX`): `None` where [`softmax_short_applies`] does not hold.
pub(crate) fn softmax_short_last(t: &TtTensor, scale: Option<f32>) -> Option<TtTensor> {
    if !softmax_short_applies(t) {
        return None;
    }
    let d = plain_dram(t);
    let (id, dims) = crate::server::softmax_short(t.device, d.buffer.id, scale);
    Some(device_result_shaped(
        t.device,
        id,
        dims,
        t.shape(),
        DType::F32,
    ))
}

/// Is `t` an F32 matrix on a device that keeps tensors in GDDR, with a
/// supported device storage (softmax is an approximation)?
fn resident_matrix(t: &TtTensor) -> bool {
    t.is_matrix_f32() && crate::server::supports_dram(t.device) && !t.to_dram().transposed
}

/// On the device where the data is, unsupported inputs fail.
pub fn relu_backward(
    output: FloatTensor<TtBackend>,
    grad: FloatTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    if let Some(t) = device_eltwise(kind::RELU_BACKWARD, 0.0, &output, Some(&grad)) {
        return t;
    }
    fail(
        "relu_backward",
        format_args!("output=({}), grad=({})", context(&output), context(&grad)),
    )
}

/// Flex's `x >= 0 ? x : slope * x`, one op on the device where the data
/// is; unsupported inputs fail.
pub fn leaky_relu(
    tensor: FloatTensor<TtBackend>,
    negative_slope: Scalar,
) -> FloatTensor<TtBackend> {
    use num_traits::ToPrimitive;
    let ns = negative_slope.to_f32().expect("a float scalar");
    if let Some(t) = device_eltwise(
        tt_kernels::sfpu::ops::kind_sfpu::LEAKY_RELU,
        ns,
        &tensor,
        None,
    ) {
        return t;
    }
    fail("leaky_relu", format_args!("tensor=({})", context(&tensor)))
}

/// Flex's `(alpha * x + beta).clamp(0, 1)`, one op on the device; unsupported inputs fail.
pub fn hard_sigmoid(
    tensor: FloatTensor<TtBackend>,
    alpha: Scalar,
    beta: Scalar,
) -> FloatTensor<TtBackend> {
    use num_traits::ToPrimitive;
    let (a, b) = (
        alpha.to_f32().expect("a float"),
        beta.to_f32().expect("a float"),
    );
    let op = tt_kernels::tensor::Eltwise {
        kind: tt_kernels::sfpu::ops::kind_sfpu::HARD_SIGMOID,
        scalar: a,
        scalar2: b,
    };
    if let Some(t) = device_op(op, &tensor, None, None) {
        return t;
    }
    fail(
        "hard_sigmoid",
        format_args!("tensor=({})", context(&tensor)),
    )
}

/// Flex's `x >= 0 ? x : alpha * x`, one op on the device -- `alpha` the
/// same shape, or a row of per-channel slopes; unsupported inputs fail.
pub fn prelu(
    tensor: FloatTensor<TtBackend>,
    alpha: FloatTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    if let Some(t) = device_eltwise(
        tt_kernels::sfpu::ops::kind_sfpu::PRELU,
        0.0,
        &tensor,
        Some(&alpha),
    ) {
        return t;
    }
    fail(
        "prelu",
        format_args!("tensor=({}), alpha=({})", context(&tensor), context(&alpha)),
    )
}

// S4 (10.2e): one SFPU op each, as Flex's fused closures are.
macro_rules! unary {
    ($name:ident, $kind:ident, $doc:literal) => {
        #[doc = $doc]
        pub fn $name(tensor: FloatTensor<TtBackend>) -> FloatTensor<TtBackend> {
            use tt_kernels::sfpu::ops::kind_sfpu;
            if let Some(t) = device_eltwise(kind_sfpu::$kind, 0.0, &tensor, None) {
                return t;
            }
            fail(
                stringify!($name),
                format_args!("tensor=({})", context(&tensor)),
            )
        }
    };
}
macro_rules! binary {
    ($name:ident, $kind:ident, $doc:literal) => {
        #[doc = $doc]
        pub fn $name(
            a: FloatTensor<TtBackend>,
            grad: FloatTensor<TtBackend>,
        ) -> FloatTensor<TtBackend> {
            use tt_kernels::sfpu::ops::kind_sfpu;
            if a.shape() == grad.shape() {
                if let Some(t) = device_eltwise(kind_sfpu::$kind, 0.0, &a, Some(&grad)) {
                    return t;
                }
            }
            fail(
                stringify!($name),
                format_args!("a=({}), grad=({})", context(&a), context(&grad)),
            )
        }
    };
}
unary!(
    sigmoid,
    SIGMOID,
    "Flex's two-branch `sigmoid` on the device where the data is, within `ops::SIGMOID_BOUND`; unsupported inputs fail."
);
binary!(
    sigmoid_backward,
    SIGMOID_BACKWARD,
    "Flex's `g * s * (1 - s)`, exact, on the device where the data is; unsupported inputs fail."
);
unary!(
    gelu,
    GELU,
    "Flex's `0.5 x (1 + erf(x / sqrt 2))` on the device where the data is, within `ops::GELU_BOUND`; unsupported inputs fail."
);
binary!(
    gelu_backward,
    GELU_BACKWARD,
    "`g (Phi(x) + x phi(x))` on the device where the data is, within `ops::gelu_backward_bound`; unsupported inputs fail."
);
unary!(
    log_sigmoid,
    LOG_SIGMOID,
    "Flex's two-branch `log_sigmoid` on the device where the data is, within `ops::LOG_SIGMOID_BOUND`; unsupported inputs fail."
);
binary!(
    log_sigmoid_backward,
    LOG_SIGMOID_BACKWARD,
    "Flex's `g * sigmoid(-x)` on the device where the data is, within `ops::SIGMOID_BOUND` and the product's rounding; unsupported inputs fail."
);
