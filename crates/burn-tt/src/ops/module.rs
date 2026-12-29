//! Burn's neural-network module ops.

mod biased_attention;
mod dot_product_attention;

pub use super::conv::{
    conv2d, conv2d_bias_backward, conv2d_weight_backward, conv2d_x_backward, conv3d,
    conv3d_bias_backward, conv3d_weight_backward, conv3d_x_backward, conv_transpose2d,
    conv_transpose2d_bias_backward, conv_transpose2d_weight_backward, conv_transpose2d_x_backward,
    conv_transpose3d, conv_transpose3d_bias_backward, conv_transpose3d_weight_backward,
    conv_transpose3d_x_backward, unfold4d,
};
pub use super::ctc::{ctc_loss, ctc_loss_backward, has_ctc_loss_backward};
pub use super::deform_conv::{deform_conv2d, deform_conv2d_backward};
pub use super::interpolate::{interpolate, interpolate_backward};
pub use super::pool::{
    adaptive_avg_pool2d, adaptive_avg_pool2d_backward, avg_pool2d, avg_pool2d_backward, max_pool2d,
    max_pool2d_with_indices, max_pool2d_with_indices_backward,
};
use super::*;
use burn_backend::Shape;

pub use dot_product_attention::attention;

pub(crate) use biased_attention::{
    attention_bounded_rows, attention_online_rows, attention_partials_rows, attention_sinks_rows,
};

/// Burn's own composition (`ModuleOps::embedding`'s default: a
/// `select` of the table's rows, reshaped), through this backend's ops,
/// so the lookup runs on the device where the table is
/// (`float::float_select`); unsupported lookups fail with metadata.
pub fn embedding(
    weights: FloatTensor<TtBackend>,
    indices: IntTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    let [batch, seq] = indices.shape().dims();
    let d_model = weights.shape().to_vec()[1];
    let indices =
        <TtBackend as IntTensorOps<TtBackend>>::int_reshape(indices, Shape::new([batch * seq]));
    let out = <TtBackend as FloatTensorOps<TtBackend>>::float_select(weights, 0, indices);
    <TtBackend as FloatTensorOps<TtBackend>>::float_reshape(out, Shape::new([batch, seq, d_model]))
}

/// Burn's own composition (`ModuleOps::embedding_backward`'s default: a
/// `select_add` of the gradient's rows into zeros), through this
/// backend's ops (`float::float_select_add`).
pub fn embedding_backward(
    weights: FloatTensor<TtBackend>,
    output_grad: FloatTensor<TtBackend>,
    indices: IntTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    let [batch, seq] = indices.shape().dims();
    let [n, d] = weights.shape().dims();
    let device = weights.device;
    let dtype = output_grad.dtype();
    let indices =
        <TtBackend as IntTensorOps<TtBackend>>::int_reshape(indices, Shape::new([batch * seq]));
    let grad = <TtBackend as FloatTensorOps<TtBackend>>::float_reshape(
        output_grad,
        Shape::new([batch * seq, d]),
    );
    let zeros = <TtBackend as FloatTensorOps<TtBackend>>::float_zeros(
        Shape::new([n, d]),
        &device,
        dtype.into(),
    );
    <TtBackend as FloatTensorOps<TtBackend>>::float_select_add(zeros, 0, indices, grad)
}

/// `dW = x^T @ dY` over every row of every batch element at once:
/// `[d, prod(..)] @ [prod(..), e]`, one matrix product that the device
/// runs on resident operands (the transpose is a view). Burn's default
/// takes a batched product per element and sums over the batch, which
/// for a rank-N input never reaches the device's rank-2 path. The same
/// sum, in one accumulation rather than per element then across; for a
/// rank-2 input, the default's exact computation.
pub fn linear_weight_backward(
    x: FloatTensor<TtBackend>,
    output_grad: FloatTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    let (xs, gs) = (x.shape().to_vec(), output_grad.shape().to_vec());
    let (d, e) = (xs[xs.len() - 1], gs[gs.len() - 1]);
    let rows: usize = xs[..xs.len() - 1].iter().product();
    let x = float::float_reshape(x, Shape::new([rows, d]));
    let g = float::float_reshape(output_grad, Shape::new([rows, e]));
    float::float_matmul(float::float_swap_dims(x, 0, 1), g)
}

/// `db`, the sum of `dY` over every row of every batch element: one sum
/// over the rows of `[prod(..), e]` -- on the device, in Flex's order
/// over those rows (`float_sum_dim`) -- where Burn's default sums one
/// leading dimension at a time, and a rank-N sum is not a device one.
pub fn linear_bias_backward(output_grad: FloatTensor<TtBackend>) -> FloatTensor<TtBackend> {
    let gs = output_grad.shape().to_vec();
    let e = gs[gs.len() - 1];
    let rows: usize = gs[..gs.len() - 1].iter().product();
    let g = float::float_reshape(output_grad, Shape::new([rows, e]));
    float::float_reshape(float::float_sum_dim(g, 0), Shape::new([e]))
}
