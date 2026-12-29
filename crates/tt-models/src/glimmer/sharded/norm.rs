//! [`ScaledNorm`]: an RMSNorm by a scale held as it multiplies.

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor, TensorData};

use super::product::cast;
use crate::qwen35::rms;

/// An RMSNorm by a scale held as it multiplies: `1 + weight` of a centred norm, a constant of a
/// unit norm.
#[derive(Clone, Debug)]
pub(super) struct ScaledNorm<B: Backend> {
    scale: Tensor<B, 1>,
    /// The scale as a tile row, [`TILE_ROWS`] equal rows, where the card's op for a stream's sum and
    /// norm reads it (`burn_tt::sum_norm_add`); `scale` is then its first row, not held apart.
    rows: Option<Tensor<B, 2>>,
    eps: f64,
}

/// The rows of a tile.
pub(super) const TILE_ROWS: usize = 32;

impl<B: Backend> ScaledNorm<B> {
    pub(super) fn new(scale: Vec<f32>, eps: f64, device: &B::Device) -> Self {
        let n = scale.len();
        Self {
            scale: Tensor::from_data(TensorData::new(scale, [n]), (device, DType::F32)),
            rows: None,
            eps,
        }
    }

    /// The norm of a stream the shards sum: its scale a tile row where the card's op reads it.
    pub(super) fn of_stream(scale: Vec<f32>, eps: f64, device: &B::Device) -> Self {
        let n = scale.len();
        if !burn_tt::sum_norm_add_on::<B>(device, n) {
            return Self::new(scale, eps, device);
        }
        let rows = TensorData::new(scale.repeat(TILE_ROWS), [TILE_ROWS, n]);
        let rows = Tensor::<B, 2>::from_data(rows, (device, DType::F32));
        Self {
            scale: rows.clone().narrow(0, 0, 1).reshape([n]),
            rows: Some(rows),
            eps,
        }
    }

    fn as_rows(&self) -> Option<burn_tt::NormScale<'_, B>> {
        self.rows.as_ref().map(|scale| burn_tt::NormScale {
            scale,
            eps: self.eps,
        })
    }

    /// `x` and the norm of the sum of `parts`, and with `next` the norm of that, rounded once to its
    /// dtype: the card's one op, which is not bit for bit the composition. `None` where it has none.
    pub(super) fn settle(
        &self,
        parts: &[Tensor<B, 3>],
        x: &Tensor<B, 3>,
        next: Option<(&Self, DType)>,
    ) -> Option<(Tensor<B, 3>, Option<Tensor<B, 3>>)> {
        let [a, b] = parts else { return None };
        let next = match next {
            Some((norm, dtype)) => Some((norm.as_rows()?, dtype)),
            None => None,
        };
        burn_tt::sum_norm_add([a, b], self.as_rows()?, x, next)
    }

    /// The norm of F32 `x`, rounded once to `dtype`.
    pub(super) fn forward<const D: usize>(&self, x: Tensor<B, D>, dtype: DType) -> Tensor<B, D> {
        let one = if dtype == DType::F32 {
            burn_tt::rms_norm(&x, &self.scale, self.eps)
        } else {
            burn_tt::rms_norm_as(&x, &self.scale, self.eps, dtype)
        };
        one.unwrap_or_else(|| {
            cast(
                rms(x, self.eps) * self.scale.clone().unsqueeze::<D>(),
                dtype,
            )
        })
    }

    /// The norm of each `group` columns of F32 `x` on their own, the scale one a column: on the card
    /// read from the wider product `x` is columns of.
    pub(super) fn grouped(&self, x: Tensor<B, 3>, group: usize) -> Tensor<B, 3> {
        burn_tt::rms_norm_grouped(&x, &self.scale, group, self.eps).unwrap_or_else(|| {
            let [n, t, cols] = x.dims();
            let normed = rms(x.reshape([n, t, cols / group, group]), self.eps);
            normed.reshape([n, t, cols]) * self.scale.clone().unsqueeze::<3>()
        })
    }
}
