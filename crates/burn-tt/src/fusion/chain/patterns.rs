//! The chains the fuser knows: each pattern's operations, where it may end, and what it runs as.

use burn_ir::{NumericOperationIr, OperationIr};
use serde::{Deserialize, Serialize};

/// An operand of a binary step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Arg {
    /// The previous step's result.
    Chain,
    /// Step `k`'s result (from 0), an earlier step than the previous one.
    Step(usize),
    /// The `k`th tensor from outside the chain, bound where it is first read. Input 0 is what
    /// the first step reads.
    Input(usize),
}

/// What a scalar must be.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Expect {
    /// Exactly this value (as Burn binds it, an `f64`).
    Exact(f64),
    /// Any value; the optimization reads it.
    Bind,
}

/// One operation of a pattern. Unary steps read the chain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Step {
    /// A cast to F32.
    CastF32,
    /// A cast back to input 0's dtype.
    CastBack,
    MulScalar(Expect),
    AddScalar(Expect),
    Exp,
    Log,
    Sqrt,
    /// The mean over the last dimension.
    MeanLast,
    /// The sum over the last dimension.
    SumLast,
    /// The sum over the dimension before the last: a matrix's over its rows.
    SumRows,
    /// The maximum over the last dimension.
    MaxLast,
    Recip,
    /// `chain > scalar`, a `Bool`.
    GreaterElem(Expect),
    /// `mask ? scalar : tensor` (`tensor`, `mask`).
    MaskFill(Arg, Arg, Expect),
    Mul(Arg, Arg),
    Add(Arg, Arg),
    Sub(Arg, Arg),
    Div(Arg, Arg),
    /// `tensor.gather(last, indices)` (`tensor`, `indices`).
    Gather(Arg, Arg),
}

/// What a complete match computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChainKind {
    /// Burn's default `sigmoid(x)`.
    Sigmoid,
    /// `x * sigmoid(x)`, Burn's `silu`.
    Silu,
    /// `silu(x) * y`.
    SiluMul,
    /// Burn's `RmsNorm` without its scale: `x / sqrt(mean(x x) + eps)` over the last dimension.
    RmsNorm,
    /// `a b + c d`, both products dying in the sum (RoPE's `x cos + rotate(x) sin`).
    MulAdd,
    /// `x min(t / (|x| + eps), cap)`, `|x|` the L2 norm over the last dimension: an L2 clip.
    L2Clip,
    /// Burn's plain `softmax` over the last dimension (`ActivationOps::softmax`'s default).
    Softmax,
    /// A router's weights from its picks: `p = x.gather(last, ids)`, `p / (sum(p) [+ eps])
    /// [* scale]` (the bound scalars say which are there).
    PickNormalize,
    /// `(x * w).sum_dim(0)`, `x` a column broadcast across the matrix `w`: a router's scores
    /// in Flex's order (`tt_models::moe::sigmoid_routing`).
    SumProducts,
}

impl ChainKind {
    /// The name burn-fusion and the fusion counters know it by.
    pub fn name(self) -> &'static str {
        match self {
            ChainKind::Sigmoid => "tt_sigmoid",
            ChainKind::Silu => "tt_silu",
            ChainKind::SiluMul => "tt_silu_mul",
            ChainKind::RmsNorm => "tt_rms_norm",
            ChainKind::MulAdd => "tt_mul_add",
            ChainKind::L2Clip => "tt_l2_clip",
            ChainKind::Softmax => "tt_softmax",
            ChainKind::PickNormalize => "tt_pick_normalize",
            ChainKind::SumProducts => "tt_sum_products",
        }
    }
}

/// A chain and where it may end.
#[derive(Debug)]
pub(crate) struct Pattern {
    pub steps: &'static [Step],
    /// `(steps matched, what the match is)`, shortest first.
    pub ends: &'static [(usize, ChainKind)],
    /// Steps whose results may be read after the match: registered with its result
    /// ([`ChainMatch::kept`]). Every other tensor it makes must die inside it.
    pub keep: &'static [usize],
    /// Whether the pattern is looked for at all (a temporary knob's): `None`, always. Off, its
    /// fuser closes on a block's first operation, so the stream is fused as without it.
    pub gate: Option<fn() -> bool>,
    /// A block's first operation the chain may also pass over ([`MAX_LEAD`]), besides those that
    /// open another fuser: one that no fuser takes alone, whose block would otherwise run as its
    /// operations with the chain inside it.
    pub passes: Option<fn(&OperationIr) -> bool>,
}

/// Burn's default `sigmoid` (`burn-backend` `ActivationOps::sigmoid`), which burn-fusion 0.21 does
/// not forward to the backend: `exp(-log(exp(-x) + 1))` in F32 between two casts (`float_neg`
/// is `mul_scalar(-1)`). Then `silu` (`x * sigmoid(x)`) and `silu(x) * y`, in Burn's operand
/// order. A chain written by hand through the tensor API has no casts, and is left alone.
pub(crate) const SILU_MUL: Pattern = Pattern {
    steps: &[
        Step::CastF32,
        Step::MulScalar(Expect::Exact(-1.0)),
        Step::Exp,
        Step::AddScalar(Expect::Exact(1.0)),
        Step::Log,
        Step::MulScalar(Expect::Exact(-1.0)),
        Step::Exp,
        Step::CastBack,
        Step::Mul(Arg::Input(0), Arg::Chain),
        Step::Mul(Arg::Chain, Arg::Input(1)),
    ],
    ends: &[
        (8, ChainKind::Sigmoid),
        (9, ChainKind::Silu),
        (10, ChainKind::SiluMul),
    ],
    keep: &[],
    gate: None,
    passes: None,
};

/// Burn's `RmsNorm::forward` (`burn-nn` `norm/rms.rs`) on F32, up to its scale: `x.cast(F32)` and
/// `rms.cast(dtype)` are no ops then (`Tensor::cast` skips a cast to the same dtype), and
/// `square` is `x * x`. The scale is not part of it: its `unsqueeze` is a `Reshape` of a tensor
/// the chain never read, which burn-fusion puts in a block of its own, and the product by it then
/// joins neither block (observed with `BURN_FUSION_LOG=full`).
pub(crate) const RMS_NORM: Pattern = Pattern {
    steps: &[
        Step::Mul(Arg::Input(0), Arg::Input(0)),
        Step::MeanLast,
        Step::AddScalar(Expect::Bind),
        Step::Sqrt,
        Step::Div(Arg::Input(0), Arg::Chain),
    ],
    ends: &[(5, ChainKind::RmsNorm)],
    keep: &[],
    gate: None,
    passes: None,
};

/// `a b + c d`, each product read only by the sum: RoPE's `x cos + cat(x2, x1) sin`, which
/// reaches the stream as `Mul(x, cos)`, `Mul(rotated, sin)`, `Add(first, second)` (the `cat`
/// before them ends the block before). The first product runs as itself and the second with
/// the sum as one pass of `MUL_ADD` (`a b` its `c`): one op fewer, bit for bit.
pub(crate) const MUL_ADD: Pattern = Pattern {
    steps: &[
        Step::Mul(Arg::Input(0), Arg::Input(1)),
        Step::Mul(Arg::Input(2), Arg::Input(3)),
        Step::Add(Arg::Step(0), Arg::Chain),
    ],
    ends: &[(3, ChainKind::MulAdd)],
    keep: &[],
    gate: None,
    passes: None,
};

/// An L2 clip as Burn composes it on `Tt`: `x * (sum(x x) over the last dimension).sqrt()
/// .add_scalar(eps).recip().mul_scalar(t).clamp_max(cap)`, the `clamp_max` lowered by
/// burn-fusion to `greater_elem(cap)` and `mask_fill(cap)` (Inkling's `Inkling2LoopL2Clip`, a
/// QK-clip). The factor and the product as one call (`Session::l2_clip`): one op on a decode
/// step's heads, two elsewhere, where nine were.
pub(crate) const L2_CLIP: Pattern = Pattern {
    steps: &[
        Step::Mul(Arg::Input(0), Arg::Input(0)),
        Step::SumLast,
        Step::Sqrt,
        Step::AddScalar(Expect::Bind),
        Step::Recip,
        Step::MulScalar(Expect::Bind),
        Step::GreaterElem(Expect::Bind),
        Step::MaskFill(Arg::Step(5), Arg::Chain, Expect::Bind),
        Step::Mul(Arg::Input(0), Arg::Chain),
    ],
    ends: &[(9, ChainKind::L2Clip)],
    keep: &[],
    gate: None,
    passes: None,
};

/// Burn's plain `softmax` over the last dimension as burn-fusion records it
/// (`ActivationOps::softmax`'s default; `float_detach` records nothing): `max_dim`, the subtraction
/// of that column, `exp`, `sum_dim` of `e` and the division of `e` by it, every intermediate dying
/// inside. Inkling's attention residual mix (`softmax(q S^T) S`); a router's softmax over its
/// experts. One op where the row fits (`tt_kernels::tensor::softmax_short_rows`), bit for bit.
pub(crate) const SOFTMAX: Pattern = Pattern {
    steps: &[
        Step::MaxLast,
        Step::Sub(Arg::Input(0), Arg::Chain),
        Step::Exp,
        Step::SumLast,
        Step::Div(Arg::Step(2), Arg::Chain),
    ],
    ends: &[(5, ChainKind::Softmax)],
    keep: &[],
    gate: Some(crate::ops::softmax_short),
    passes: Some(scales),
};

/// Attention's scores scaled, then [`SOFTMAX`]: `softmax(x * scale)` over the last dimension
/// (Inkling's `attention_residual`, `softmax(q S^T * h^-0.5)`), the product dying inside. One op
/// where the row fits, the scale a kernel on the row in L1 (`tt_kernels::tensor::softmax_short_rows`),
/// bit for bit the six; one batch and a GDDR round trip fewer than the product run before
/// [`SOFTMAX`]. Above it (60 to 50) where both match (Inkling 2 Mini:
/// -1.44% one card, -1.40% two; `docs/learnings/performance-log.md`).
pub(crate) const SCALED_SOFTMAX: Pattern = Pattern {
    steps: &[
        Step::MulScalar(Expect::Bind),
        Step::MaxLast,
        Step::Sub(Arg::Step(0), Arg::Chain),
        Step::Exp,
        Step::SumLast,
        Step::Div(Arg::Step(3), Arg::Chain),
    ],
    ends: &[(6, ChainKind::Softmax)],
    keep: &[],
    gate: Some(crate::ops::softmax_short),
    passes: None,
};

/// A router's weights from its picks as Burn composes them: `x.gather(1, ids)`, its `sum_dim(1)`,
/// `add_scalar(eps)`, the division of the picks by that column, `mul_scalar(scale)` (Inkling's
/// `route`; without the scale, a router that only renormalises with an `eps`). One op where the
/// picks fit (`tt_kernels::tensor::pick_normalize_rows`), bit for bit:
/// `docs/guide/mixture-of-experts.md`.
pub(crate) const PICK_NORMALIZE: Pattern = Pattern {
    steps: &[
        Step::Gather(Arg::Input(0), Arg::Input(1)),
        Step::SumLast,
        Step::AddScalar(Expect::Bind),
        Step::Div(Arg::Step(0), Arg::Chain),
        Step::MulScalar(Expect::Bind),
    ],
    ends: &[(4, ChainKind::PickNormalize), (5, ChainKind::PickNormalize)],
    keep: &[],
    gate: Some(crate::ops::pick_normalize),
    passes: None,
};

/// A softmax router's renormalisation of its picks: `p = probs.gather(1, ids)`, `p / p.sum_dim(1)`
/// (`tt_models::moe::softmax_routing`), as [`PICK_NORMALIZE`] with neither scalar.
pub(crate) const PICK_RENORMALIZE: Pattern = Pattern {
    steps: &[
        Step::Gather(Arg::Input(0), Arg::Input(1)),
        Step::SumLast,
        Step::Div(Arg::Step(0), Arg::Chain),
    ],
    ends: &[(3, ChainKind::PickNormalize)],
    keep: &[],
    gate: Some(crate::ops::pick_normalize),
    passes: None,
};

/// A router's scores as `tt_models::moe::sigmoid_routing` composes them for each token: its
/// hidden row as a column times the router's matrix, summed over the rows,
/// `(x.reshape([h, 1]) * w).sum_dim(0)`. One op where the matrix's column fits L1
/// (`tt_kernels::tensor::sum_products_rows`), bit for bit, the product never written:
/// `docs/guide/mixture-of-experts.md`.
pub(crate) const SUM_PRODUCTS: Pattern = Pattern {
    steps: &[Step::Mul(Arg::Input(0), Arg::Input(1)), Step::SumRows],
    ends: &[(2, ChainKind::SumProducts)],
    keep: &[],
    gate: Some(crate::ops::route_joined),
    passes: None,
};

/// A product by a scalar: attention's `scores * h^-0.5` before its softmax. No fuser takes it
/// alone, so the block it opens (the softmax's operations with it, graph-connected) would run as
/// operations.
fn scales(operation: &OperationIr) -> bool {
    matches!(
        operation,
        OperationIr::NumericFloat(_, NumericOperationIr::MulScalar(_))
    )
}
