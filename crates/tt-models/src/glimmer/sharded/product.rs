//! A shard's products: whole ones, its [`Part`] of a sum over the shards, and the SwiGLU of them.

use burn::tensor::activation::silu;
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor};
use burn_tt::storage::BfpFormat;

pub(super) fn cast<B: Backend, const D: usize>(x: Tensor<B, D>, dtype: DType) -> Tensor<B, D> {
    if x.dtype() == dtype {
        x
    } else {
        x.cast(dtype)
    }
}

/// `x @ w` in F32.
pub(super) fn product<B: Backend>(x: Tensor<B, 3>, w: &Tensor<B, 2>) -> Tensor<B, 3> {
    product_as(x, w, DType::F32)
}

/// `x @ w`, rounded once to `dtype`.
pub(super) fn product_as<B: Backend>(
    x: Tensor<B, 3>,
    w: &Tensor<B, 2>,
    dtype: DType,
) -> Tensor<B, 3> {
    burn_tt::matmul_as(&x, w, dtype)
        .unwrap_or_else(|| cast(cast(x, w.dtype()).matmul(w.clone().unsqueeze()), dtype))
}

/// How a shard's part of a sum leaves its product ([`Storage`]).
#[derive(Clone, Copy, Debug)]
pub(super) struct Part {
    pub(super) operand: DType,
    pub(super) stored: Option<BfpFormat>,
}

impl Part {
    /// `x @ w`, a shard's part.
    pub(super) fn product<B: Backend>(self, x: Tensor<B, 3>, w: &Tensor<B, 2>) -> Tensor<B, 3> {
        let stored = self.stored.and_then(|f| burn_tt::matmul_stored(&x, w, f));
        stored.unwrap_or_else(|| product_as(x, w, self.operand))
    }

    /// The sum of the shards' `parts`, in F32: a stored one's values are BF16's, and widened before
    /// they are added, or the sum would be stored as they are.
    pub(super) fn sum<B: Backend>(self, parts: Vec<Tensor<B, 3>>) -> Tensor<B, 3> {
        let parts = parts.into_iter().map(|p| match self.stored {
            Some(_) => cast(cast(p, DType::BF16), DType::F32),
            None => cast(p, DType::F32),
        });
        parts.reduce(|a, b| a + b).expect("a part a shard")
    }
}

/// `y`'s column blocks of `widths`, left to right.
pub(super) fn split<B: Backend, const N: usize>(
    y: Tensor<B, 3>,
    widths: [usize; N],
) -> [Tensor<B, 3>; N] {
    let mut at = 0;
    widths.map(|w| {
        at += w;
        y.clone().narrow(2, at - w, w)
    })
}

/// `(silu(h gate) * h up) down`, the last product a shard's `part`.
pub(super) fn swiglu<B: Backend>(
    h: Tensor<B, 3>,
    gate_up: &Tensor<B, 2>,
    down: &Tensor<B, 2>,
    part: Part,
) -> Tensor<B, 3> {
    let operand = part.operand;
    let gate_up = product(h, gate_up);
    let ff = gate_up.dims()[2] / 2;
    let [gate, up] = split(gate_up, [ff, ff]);
    let hidden = (operand != DType::F32)
        .then(|| burn_tt::silu_mul_as(&gate, &up, operand))
        .flatten()
        .unwrap_or_else(|| cast(silu(gate) * up, operand));
    part.product(hidden, down)
}
