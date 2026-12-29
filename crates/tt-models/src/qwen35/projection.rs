//! Projections without a bias: made, joined into one matrix, and a joined product cut into its parts.

use burn::module::Param;
use burn::nn::{Linear, LinearConfig};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor, TensorData};

pub(crate) fn linear<B: Backend>(inp: usize, out: usize, device: &B::Device) -> Linear<B> {
    LinearConfig::new(inp, out).with_bias(false).init(device)
}

/// The projections `parts` (no bias) as one, their weights side by side along the outputs.
pub(super) fn concat<B: Backend>(parts: &[Linear<B>]) -> Linear<B> {
    assert!(
        parts.iter().all(|p| p.bias.is_none()),
        "projections without a bias"
    );
    // On the host's data, one matrix at a time: a freshly loaded weight is still host data on the
    // card's backend, and a device `cat` would upload each part first.
    let first = parts[0].weight.val();
    let (device, dtype, rows) = (first.device(), first.dtype(), first.dims()[0]);
    let datas: Vec<(Vec<f32>, usize)> = parts
        .iter()
        .map(|p| {
            let w = p.weight.val();
            let [r, cols] = w.dims();
            assert_eq!(r, rows, "projections of one input width");
            let v = w.into_data().convert::<f32>().into_vec::<f32>();
            (v.expect("a float weight"), cols)
        })
        .collect();
    let width: usize = datas.iter().map(|(_, c)| c).sum();
    let mut out = Vec::with_capacity(rows * width);
    for r in 0..rows {
        for (v, cols) in &datas {
            out.extend_from_slice(&v[r * cols..(r + 1) * cols]);
        }
    }
    drop(datas);
    let whole = Tensor::<B, 2>::from_data(TensorData::new(out, [rows, width]), &device);
    Linear {
        weight: Param::from_tensor(if dtype == DType::F32 {
            whole
        } else {
            whole.cast(dtype)
        }),
        bias: None,
    }
}

/// `y`'s last dimension cut at the column offsets `at` (ascending, the first 0) into `N` parts.
pub(super) fn split_columns<B: Backend, const N: usize>(
    y: Tensor<B, 3>,
    at: [usize; N],
) -> [Tensor<B, 3>; N] {
    let [n, t, w] = y.dims();
    std::array::from_fn(|i| {
        let end = if i + 1 < N { at[i + 1] } else { w };
        y.clone().slice([0..n, 0..t, at[i]..end])
    })
}
