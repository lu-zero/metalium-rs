//! Shapes, slices and lookups: views where the layout allows, else native copies.

use super::*;

pub fn float_expand(tensor: TtTensor, shape: burn_backend::Shape) -> TtTensor {
    broadcast_view(&tensor, &shape).unwrap_or_else(|| expanded(&tensor, shape, "float_expand"))
}

/// `tensor` with dimensions `dim1` and `dim2` swapped, as a view of its
/// device copy, if it is stored and has one (or is a view itself): nothing
/// moves, at any rank. A swap that leaves it a plain matrix or its 2-D
/// transpose is that, as before.
pub(crate) fn swapped_strided(tensor: &TtTensor, dim1: usize, dim2: usize) -> Option<TtTensor> {
    if !tensor.is_storable() || dim1 == dim2 {
        return None;
    }
    let v = tensor.as_strided()?;
    let mut shape = tensor.shape().to_vec();
    shape.swap(dim1, dim2);
    Some(TtTensor::view(
        v.swapped(dim1, dim2),
        burn_backend::Shape::from(shape),
        tensor.dtype(),
        tensor.device,
    ))
}

/// A reshape of a device-resident tensor (or a view) that changes the
/// matrix it is stored as: a view when strides still express it -- the
/// heads split out of a projection -- else a native copy/repack into the
/// new matrix. F32, BF16, F16, I32 and Bool: the copies move stored words
/// and never look at them, so the int and Boolean reshapes are the float's
/// (`int_reshape`, `bool_reshape`). Invalid shapes return `None`. A reshape
/// that keeps a plain tensor's matrix is [`reshaped`]'s.
pub(in crate::ops) fn reshaped_strided(
    tensor: &TtTensor,
    shape: &burn_backend::Shape,
) -> Option<TtTensor> {
    if !matches!(
        tensor.dtype(),
        DType::F32 | DType::BF16 | DType::F16 | DType::I32 | DType::Bool(_)
    ) {
        return None;
    }
    let (from, to) = (tensor.shape().to_vec(), shape.to_vec());
    let keeps = crate::tensor::stored_dims(&from) == crate::tensor::stored_dims(&to);
    if keeps && !tensor.is_view() && !tensor.is_transposed() {
        return None;
    }
    let v = tensor.as_strided()?;
    if let Some(r) = v.reshaped(&from, &to) {
        return Some(TtTensor::view(
            r,
            shape.clone(),
            tensor.dtype(),
            tensor.device,
        ));
    }
    let dims = crate::tensor::stored_dims(&to)?;
    let split = v.row_split(&from, &to).filter(|_| {
        crate::views::split_row_on() && v.src.buffer.storage == crate::storage::StorageFormat::F32
    });
    let (id, dims) = if let Some(moves) = v.tile_moves(&from, &to) {
        crate::server::copy_blocks(tensor.device, v.src.buffer.id, moves, dims)
    } else if let Some(s) = split {
        crate::server::split_row(tensor.device, v.src.buffer.id, s)
    } else {
        let sources = (0..from.iter().product()).map(|f| v.at(&from, f)).collect();
        crate::server::repack(tensor.device, v.src.buffer.id, sources, dims)
    };
    Some(device_result_shaped(
        tensor.device,
        id,
        dims,
        shape.clone(),
        tensor.dtype(),
    ))
}

/// Swapping the two dimensions of a matrix already on the device is a view
/// of the same buffer: the device matmul reads it transposed, and a host op
/// downloads it transposed. Unsupported inputs fail with metadata.
pub fn float_swap_dims(
    tensor: FloatTensor<TtBackend>,
    dim1: usize,
    dim2: usize,
) -> FloatTensor<TtBackend> {
    let tensor = if tensor.shape().num_dims() > 2 {
        bfp_compute_input(tensor)
    } else {
        tensor
    };
    // A tensor with no device copy is uploaded so the swap can be a view of it; a
    // view is swapped as it is, not materialised first.
    if tensor.as_strided().is_none()
        && tensor.is_storable()
        && crate::server::attachable(tensor.device)
        && crate::server::supports_dram(tensor.device)
    {
        tensor.to_dram();
    }
    if let Some(v) = swapped_strided(&tensor, dim1, dim2) {
        return v;
    }
    if let Some(v) = swapped_view(&tensor, dim1, dim2) {
        return v;
    }
    let device = tensor.device;
    {
        if tensor.computed_on_device() {
            fail("float_swap_dims", context(&tensor));
        }
        TtTensor::new(tensor.into_host().swap_dims(dim1, dim2), device)
    }
}

/// Reorder dimensions as existing strided views or host staging layouts.
pub fn float_permute(tensor: TtTensor, axes: &[usize]) -> TtTensor {
    permute_with(tensor, axes, "float_permute", float_swap_dims)
}

/// The last two dimensions swapped; see [`float_swap_dims`].
pub fn float_transpose(tensor: FloatTensor<TtBackend>) -> FloatTensor<TtBackend> {
    let n = tensor.shape().num_dims();
    if n < 2 {
        return tensor;
    }
    float_swap_dims(tensor, n - 2, n - 1)
}

/// A view of the same slots when the new shape is stored as the same
/// matrix (`crate::tensor::stored_dims`: `[1, n]` and `[n]`, `[2, 3, 4]` and
/// `[6, 4]`), so a reshape of a device tensor costs nothing and keeps it
/// there; unsupported inputs fail, on the host copy.
pub fn float_reshape(
    tensor: FloatTensor<TtBackend>,
    shape: burn_backend::Shape,
) -> FloatTensor<TtBackend> {
    // The same shape: the tensor itself, view or not (a view's reshape would otherwise copy
    // it out: `Llama`'s multi-head `q` folded to `[n, kv, groups t, d]` is its own shape).
    if tensor.shape() == shape {
        return tensor;
    }
    let tensor = if tensor.storage_format() != crate::storage::StorageFormat::F32
        && (tensor.is_transposed()
            || tensor.stored() != crate::tensor::stored_dims(&shape.to_vec()))
    {
        bfp_compute_input(tensor)
    } else {
        tensor
    };
    if let Some(t) = reshaped_strided(&tensor, &shape) {
        return t;
    }
    reshaped(tensor, shape)
}

/// Whole tile rows, all columns, of a matrix on the device: a view of the
/// same slots, nothing copied -- how a batch is taken from a dataset
/// uploaded once. Unsupported inputs fail with metadata.
/// Reverse selected logical axes through native bit-preserving copies.
pub fn float_flip(tensor: TtTensor, axes: &[usize]) -> TtTensor {
    flip_native(tensor, axes, "float_flip")
}

pub fn float_slice_assign(
    tensor: TtTensor,
    slices: &[burn_backend::Slice],
    value: TtTensor,
) -> TtTensor {
    slice_assign_native(tensor, slices, value)
}

/// One device job (`region`): a row gather off the last dimension, else one element
/// repack. Block floating point pieces are decoded first and the result re-encoded, as
/// the generated wrappers do for a single operand.
pub fn float_cat(tensors: Vec<TtTensor>, dim: usize) -> TtTensor {
    if tensors
        .iter()
        .any(|t| t.storage_format() != crate::storage::StorageFormat::F32)
    {
        let storage = bfp_result_storage("float_cat", &tensors.iter().collect::<Vec<_>>());
        let tensors = tensors.into_iter().map(bfp_compute_input).collect();
        return bfp_compute_result(float_cat(tensors, dim), storage);
    }
    let (device, dtype) = (tensors[0].device, tensors[0].dtype());
    region::cat(tensors, dim, |shape| {
        float_empty(shape, &device, dtype.into())
    })
}

/// `times` copies along `dim`, as one `cat` (`region`).
pub fn float_repeat_dim(tensor: TtTensor, dim: usize, times: usize) -> TtTensor {
    let (device, dtype) = (tensor.device, tensor.dtype());
    region::repeat_dim(tensor, dim, times, |shape| {
        float_empty(shape, &device, dtype.into())
    })
}

/// Sliding logical windows: preserve payloads and append the window axis.
pub fn float_unfold(tensor: TtTensor, dim: usize, size: usize, step: usize) -> TtTensor {
    unfold_native(tensor, dim, size, step)
}

/// Burn's default bilinear `grid_sample_2d`, composed of this backend's primitives.
///
/// Overridden only so that a half-precision operand takes the generated wrapper's path: widen to F32,
/// compose, round once. The default composition in the half type rounds the sampling coordinates and
/// every weight to it, and BF16's 8 significant bits put the result more than one step from the
/// correctly rounded one (`should_pad_reflection_grid_sample_2d`: 1.3047 where the BF16 grid gives 1.3003).
pub fn float_grid_sample_2d(
    tensor: FloatTensor<TtBackend>,
    grid: FloatTensor<TtBackend>,
    options: burn_backend::ops::GridSampleOptions,
) -> FloatTensor<TtBackend> {
    burn_backend::ops::grid_sample::float_grid_sample_2d_ref::<TtBackend>(tensor, grid, options)
}

pub fn float_slice(
    tensor: FloatTensor<TtBackend>,
    slices: &[burn_backend::Slice],
) -> FloatTensor<TtBackend> {
    let device = tensor.device;
    if let Some(view) = row_view(&tensor, slices) {
        return view;
    }
    if let Some(t) = sliced_native(&tensor, slices) {
        return t;
    }
    {
        if tensor.computed_on_device() {
            fail("float_slice", context(&tensor));
        }
        TtTensor::new(tensor.into_host().slice(slices), device)
    }
}

pub(crate) fn row_view(tensor: &TtTensor, slices: &[burn_backend::Slice]) -> Option<TtTensor> {
    if !tensor.is_storable_matrix() || slices.is_empty() || slices.len() > 2 {
        return None;
    }
    if !crate::server::supports_dram(tensor.device) {
        return None;
    }
    let d = Some(tensor.to_dram()).filter(|d| !d.transposed)?;
    let [rows, cols] = [d.buffer.rows, d.buffer.cols];
    let r = &slices[0];
    let end = r.end.unwrap_or(rows as isize);
    if r.step != 1 || r.start < 0 || end < r.start || end as usize > rows {
        return None;
    }
    if let Some(c) = slices.get(1) {
        let cend = c.end.unwrap_or(cols as isize);
        if c.step != 1 || c.start != 0 || cend != cols as isize {
            return None;
        }
    }
    let (first, n) = (r.start as usize, (end - r.start) as usize);
    if first % 32 != 0 || (end as usize % 32 != 0 && end as usize != rows) || n == 0 {
        return None;
    }
    if !crate::server::supports_dram(tensor.device) {
        return None;
    }
    let (id, dims) = crate::server::slice_rows(tensor.device, d.buffer.id, first, n);
    Some(device_view(
        tensor.device,
        id,
        dims,
        Some(d),
        tensor.dtype(),
    ))
}

/// Select raw datums on B with checked resident indices along any logical axis.
pub fn float_gather(
    dim: usize,
    tensor: FloatTensor<TtBackend>,
    indices: IntTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    gather_native(dim, tensor, indices)
}

/// Pooling uses the same bit-preserving resident selection.
pub(crate) fn float_gather_bits(dim: usize, tensor: TtTensor, indices: TtTensor) -> TtTensor {
    gather_native(dim, tensor, indices)
}

/// Fold duplicate indices in logical axis order; additions stay on Tensix.
pub fn float_scatter_add(
    dim: usize,
    tensor: FloatTensor<TtBackend>,
    indices: IntTensor<TtBackend>,
    value: FloatTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    scatter_add_native(dim, tensor, indices, value)
}

/// Select slices with resident indices along any logical axis.
pub fn float_select(
    tensor: FloatTensor<TtBackend>,
    dim: usize,
    indices: IntTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    select_native(tensor, dim, indices)
}

/// Add selected slices in index order without downloading indices.
pub fn float_select_add(
    tensor: FloatTensor<TtBackend>,
    dim: usize,
    indices: IntTensor<TtBackend>,
    value: FloatTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    select_add_native(tensor, dim, indices, value)
}
