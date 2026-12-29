//! Gathers, selects and their scatter-adds by resident indices.

use super::*;

/// General raw resident gather. Static staging covers every legal source;
/// B reads bounded I32 indices and rejects the domain before indexed copying.
/// `tensor`'s elements at `indices` along its last dimension, `k` indices a row (`indices` is
/// `tensor`'s shape with a last dimension of `k`): every row's picks in one op on the card
/// (`Session::pick_columns`), raw datums, the indices resident; an index outside the row is the
/// mover's `DOMAIN`. Cross-entropy's pick of each row's target (`k` 1), a mixture-of-experts
/// router's scores of its chosen experts. `None` for what it does not take (another dimension,
/// more indices a row than one op picks, `tt_kernels::index::picks_fit`; packed storage): the
/// caller stages the gather.
fn pick_columns_native(tensor: &TtTensor, indices: &TtTensor) -> Option<TtTensor> {
    let shape = tensor.shape().to_vec();
    let (&cols, lead) = shape.split_last()?;
    let rows: usize = lead.iter().product();
    let picked = indices.shape().to_vec();
    let k = *picked.last()?;
    if picked.len() != shape.len()
        || picked[..picked.len() - 1] != *lead
        || !tt_kernels::index::picks_fit(rows, cols, k)
        || indices.dtype() != DType::I32
        || tensor.elem().is_none()
        || tensor.device != indices.device
        || rows == 0
        || cols == 0
        || !tensor.is_storable()
        || !crate::server::supports_dram(tensor.device)
    {
        return None;
    }
    let (table, index) = (plain_dram(tensor), plain_dram(indices));
    let words = |d: &crate::tensor::DramRef| d.buffer.storage == crate::storage::StorageFormat::F32;
    if !words(&table)
        || !words(&index)
        || [table.buffer.rows, table.buffer.cols] != [rows, cols]
        || [index.buffer.rows, index.buffer.cols] != [rows, k]
    {
        return None;
    }
    let (id, dims) = crate::server::pick_columns(tensor.device, table.buffer.id, index.buffer.id);
    Some(device_result_shaped(
        tensor.device,
        id,
        dims,
        picked.into(),
        tensor.dtype(),
    ))
}

/// `tensor` with `value` added at `indices` along its last dimension, one index a row (`indices`
/// and `value` are `tensor`'s shape with a last dimension of 1): F32, a few ops whatever the rows
/// -- `where(column == index, tensor + value, tensor)` over the row's column numbers (geometry
/// kept for the attachment) -- after the indices' pick, whose `DOMAIN` refuses one outside the
/// row. Bit for bit Flex's loop: one addition at the indexed element, every other datum moved
/// as it was. Cross-entropy's gradient. `None` for what it does not take: the caller loops.
fn scatter_add_columns_native(
    tensor: &TtTensor,
    indices: &TtTensor,
    value: &TtTensor,
) -> Option<TtTensor> {
    let shape = tensor.shape().to_vec();
    let (&cols, lead) = shape.split_last()?;
    let rows: usize = lead.iter().product();
    let mut one = shape.clone();
    *one.last_mut()? = 1;
    if indices.shape().to_vec() != one
        || tensor.dtype() != DType::F32
        || value.dtype() != DType::F32
        || value.shape() != indices.shape()
        || tensor.storage_format() != crate::storage::StorageFormat::F32
        || value.storage_format() != crate::storage::StorageFormat::F32
        || matches!(
            crate::server::elementwise_mode(tensor.device),
            crate::ElementwiseMode::Matrix { .. }
        )
    {
        return None;
    }
    // The indices checked against the row: the pick's `DOMAIN` (its result is not needed).
    pick_columns_native(tensor, indices)?;
    let device = tensor.device;
    let columns = nhwc::cached_metadata(
        device,
        "scatter-add columns",
        vec![rows, cols],
        [rows, cols],
        burn_backend::Shape::new([rows, cols]),
        DType::I32,
        || (0..rows * cols).map(|i| (i % cols) as u32).collect(),
    );
    // `[rows, c]` as it is, or reshaped by the backend's own op (a view's too).
    let flat = |t: &TtTensor, c: usize| {
        if t.shape().to_vec() == [rows, c] {
            t.clone()
        } else {
            <TtBackend as burn_backend::ops::FloatTensorOps<TtBackend>>::float_reshape(
                t.clone(),
                vec![rows, c].into(),
            )
        }
    };
    let (t, index, v) = (flat(tensor, cols), flat(indices, 1), flat(value, 1));
    let mask =
        device_eltwise_ungated(kind_sfpu::INT_EQ, 0.0, &columns, Some(&index)).or_else(|| {
            let index = expanded(&index, [rows, cols].into(), "scatter-add indices");
            device_eltwise_ungated(kind_sfpu::INT_EQ, 0.0, &columns, Some(&index))
        })?;
    let sum = float::float_add(t.clone(), v);
    let out = float::float_mask_where(t, mask, sum);
    if out.shape().to_vec() == shape {
        return Some(out);
    }
    Some(<TtBackend as burn_backend::ops::FloatTensorOps<
        TtBackend,
    >>::float_reshape(out, shape.into()))
}

/// `gather(dim, tensor, indices)` as row lookups of single elements, in host work and card
/// work linear in the table and the indices: each output's flat element id computed on the card
/// (its other coordinates' offset, cached by geometry, plus `indices * stride`), then
/// `select_rows_native` from `tensor` viewed as one element a row. The indices are checked first
/// by their own lookup in a `0..shape[dim]` column, so an index outside the axis is the mover's
/// `DOMAIN` (queued as the device's failure, which every later read reports) and never another
/// row's element. `None` where the staged gather is no dearer (its host work is
/// `outputs x shape[dim]` addresses, this one's `table + outputs`), or for what `select_rows`
/// does not take: the caller stages it.
fn gather_flat(dim: usize, tensor: &TtTensor, indices: &TtTensor) -> Option<TtTensor> {
    let shape = tensor.shape().to_vec();
    let out = indices.shape().to_vec();
    let n: usize = out.iter().product();
    let total: usize = shape.iter().product();
    let extent = *shape.get(dim)?;
    if n == 0
        || total == 0
        || total > i32::MAX as usize
        || indices.dtype() != DType::I32
        || tensor.device != indices.device
        || !tensor.is_storable()
        || !indices.is_storable()
        || (tensor.elem().is_none() && tensor.dtype() != DType::BF16)
        || !crate::server::supports_dram(tensor.device)
        || (n as u128) * (extent as u128) <= (total + n) as u128
    {
        return None;
    }
    let device = tensor.device;
    let index = index::restack(indices, vec![n]);
    // The check: `0..extent` looked up by every index (its result is the index itself).
    let column = nhwc::cached_metadata(
        device,
        "gather: an axis's positions",
        vec![extent],
        [extent, 1],
        burn_backend::Shape::new([extent, 1]),
        DType::I32,
        || (0..extent as u32).collect(),
    );
    let checked = select_rows_native(&column, &index)?;
    drop(checked);
    // Each output's offset from its coordinates off the axis, in the table's row-major order.
    let mut strides = vec![1usize; shape.len()];
    for d in (0..shape.len() - 1).rev() {
        strides[d] = strides[d + 1] * shape[d + 1];
    }
    let mut key = shape.clone();
    key.push(usize::MAX);
    key.extend_from_slice(&out);
    key.push(dim);
    let offsets = (0..shape.len()).any(|d| d != dim && out[d] > 1);
    let scaled = if strides[dim] == 1 {
        index
    } else {
        int::int_mul_scalar(index, (strides[dim] as i32).into())
    };
    let flat = if offsets {
        let base = nhwc::cached_metadata(
            device,
            "gather: offsets off the axis",
            key,
            [1, n],
            burn_backend::Shape::new([n]),
            DType::I32,
            || {
                (0..n)
                    .map(|e| {
                        let (mut rest, mut at) = (e, 0);
                        for d in (0..out.len()).rev() {
                            if d != dim {
                                at += (rest % out[d]) * strides[d];
                            }
                            rest /= out[d];
                        }
                        at as u32
                    })
                    .collect()
            },
        );
        int::int_add(base, scaled)
    } else {
        scaled
    };
    let table = index::restack(tensor, vec![total, 1]);
    let picked = select_rows_native(&table, &flat)?;
    Some(index::restack(&picked, out))
}

pub(super) fn gather_native(dim: usize, tensor: TtTensor, indices: TtTensor) -> TtTensor {
    if dim + 1 == tensor.shape().num_dims() {
        if let Some(picked) = pick_columns_native(&tensor, &indices) {
            return picked;
        }
    }
    if let Some(picked) = gather_flat(dim, &tensor, &indices) {
        return picked;
    }
    let shape = tensor.shape().to_vec();
    let output = indices.shape().to_vec();
    assert!(
        dim < shape.len()
            && output.len() == shape.len()
            && shape
                .iter()
                .zip(&output)
                .enumerate()
                .all(|(d, (&a, &b))| d == dim || a == b)
            && tensor.is_storable()
            && indices.dtype() == DType::I32
            && tensor.device == indices.device
            && shape[dim] <= i32::MAX as usize,
        "invalid native gather geometry"
    );
    let mut results = Vec::new();
    for first in (0..indices.shape().num_elements()).step_by(32) {
        let count = 32.min(indices.shape().num_elements() - first);
        let mut sources = Vec::new();
        for flat in first..first + count {
            let mut index = flat;
            let mut coordinates = vec![0; shape.len()];
            for d in (0..shape.len()).rev() {
                coordinates[d] = index % output[d];
                index /= output[d];
            }
            for k in 0..shape[dim] {
                coordinates[dim] = k;
                let at = coordinates
                    .iter()
                    .zip(&shape)
                    .fold(0, |n, (&i, &d)| n * d + i);
                sources.push((0, at));
            }
        }
        let staged = mapped_native(&[&tensor], sources, vec![count, shape[dim]]);
        let index = mapped_native(
            &[&indices],
            (first..first + count).map(|i| (0, i)).collect(),
            vec![count, 1],
        );
        let (id, dims) = crate::server::gather_indexed(
            tensor.device,
            staged.to_dram().buffer.id,
            index.to_dram().buffer.id,
            [count, 1],
        );
        results.push(device_result_shaped(
            tensor.device,
            id,
            dims,
            dims.into(),
            tensor.dtype(),
        ));
    }
    let sources = (0..indices.shape().num_elements())
        .map(|i| (i / 32, i % 32))
        .collect();
    let refs: Vec<_> = results.iter().collect();
    mapped_native(&refs, sources, output)
}

/// Rows of a 32-bit matrix chosen by 1-D resident indices
/// (`Session::select_rows`): a lookup that reads the rows it returns and builds
/// no host address, where [`gather_native`] stages the whole table for every
/// element. `None` for what the primitive does not take (the caller
/// falls back): a table of rank other than two, one packed as two-byte or
/// BFP storage, indices that are not I32, an empty selection.
fn select_rows_native(tensor: &TtTensor, indices: &TtTensor) -> Option<TtTensor> {
    select_blocks_native(tensor, indices, 1)
}

/// [`select_rows_native`] where an index names `block` rows (1, 2, 4, 8 or 16) that start at a
/// multiple of it (`Session::select_row_blocks`): `[n block, cols]`.
pub(super) fn select_blocks_native(
    tensor: &TtTensor,
    indices: &TtTensor,
    block: usize,
) -> Option<TtTensor> {
    let n = indices.shape().num_elements();
    // A BF16 table in its own slots (roadmap W1): its rows moved as they are, with no staging
    // (`gather_native`'s per-element repack of the table a token, 229 s for `step167`'s BF16 run).
    if tensor.shape().num_dims() != 2
        || (tensor.elem().is_none() && tensor.dtype() != DType::BF16)
        || indices.dtype() != DType::I32
        || indices.shape().num_dims() != 1
        || n == 0
        || tensor.device != indices.device
    {
        return None;
    }
    let [rows, cols] = tensor.stored()?;
    let (table, index) = (plain_dram(tensor), plain_dram(indices));
    let f32_storage =
        |d: &crate::tensor::DramRef| d.buffer.storage == crate::storage::StorageFormat::F32;
    if !f32_storage(&table)
        || !f32_storage(&index)
        || [table.buffer.rows, table.buffer.cols] != [rows, cols]
        || [index.buffer.rows, index.buffer.cols] != [1, n]
    {
        return None;
    }
    let (id, dims) = crate::server::select_rows(
        tensor.device,
        table.buffer.id,
        index.buffer.id,
        block,
        [n * block, cols],
    );
    Some(device_result_shaped(
        tensor.device,
        id,
        dims,
        vec![n * block, cols].into(),
        tensor.dtype(),
    ))
}

pub(super) fn select_native(tensor: TtTensor, dim: usize, indices: TtTensor) -> TtTensor {
    let mut shape = tensor.shape().to_vec();
    assert!(dim < shape.len() && indices.shape().num_dims() == 1);
    // The rows of the stored matrix (`[1, .., 1, rows, cols]`, `dim` the rows): a free view onto
    // `[rows, cols]`, the row select, and a free view back, where the staged gather would expand
    // the indices to the whole result and write it element by element (a `[1, 1033, 8192]`
    // state's 9 rows: 1.09 GB written).
    if dim + 2 == shape.len() && shape[..dim].iter().all(|&d| d == 1) {
        // Only where the view is free (resident, not transposed); rank 2 is the matrix itself.
        let view = tensor.dram().is_some_and(|d| !d.transposed) && tensor.is_storable();
        let matrix = match (dim, view) {
            (0, _) => Some(tensor.clone()),
            (_, true) => Some(reshaped(
                tensor.clone(),
                [shape[dim], shape[dim + 1]].into(),
            )),
            (_, false) => None,
        };
        if let Some(rows) = matrix.and_then(|m| select_rows_native(&m, &indices)) {
            shape[dim] = indices.shape().num_elements();
            return reshaped(rows, shape.into());
        }
    }
    shape[dim] = indices.shape().num_elements();
    let mut index_shape = vec![1; shape.len()];
    index_shape[dim] = shape[dim];
    let indices = reshaped(indices, index_shape.into());
    let indices = expanded(&indices, shape.into(), "resident selection indices");
    gather_native(dim, tensor, indices)
}

pub(super) fn scatter_add_native(
    dim: usize,
    tensor: TtTensor,
    indices: TtTensor,
    value: TtTensor,
) -> TtTensor {
    assert_eq!(tensor.dtype(), value.dtype());
    if dim + 1 == tensor.shape().num_dims() {
        if let Some(sum) = scatter_add_columns_native(&tensor, &indices, &value) {
            return sum;
        }
    }
    let dtype = tensor.dtype();
    let stored = matches!(dtype, DType::I32 | DType::Bool(_));
    if !stored {
        float_compute_dtype(&[&tensor, &value]);
    }
    let shape = tensor.shape().to_vec();
    let output = indices.shape().to_vec();
    assert!(
        dim < shape.len()
            && output.len() == shape.len()
            && output == value.shape().to_vec()
            && shape
                .iter()
                .zip(&output)
                .enumerate()
                .all(|(d, (&a, &b))| d == dim || a == b)
    );
    let tensor = if stored {
        tensor
    } else {
        float_compute_input(tensor)
    };
    let value = if stored {
        value
    } else {
        float_compute_input(value)
    };
    let mut current = pack_axis(&tensor, dim).expect("native scatter axis");
    let values = pack_axis(&value, dim).expect("native scatter values");
    let indices = pack_axis(&indices, dim).expect("native scatter indices");
    let rows = current.shape().to_vec()[0];
    let count = output[dim];
    let width = shape[dim];
    // Integer column coordinates are replayable metadata, never tensor data.
    let id = crate::server::metadata(
        tensor.device,
        (0..width).map(|i| i as u32).collect(),
        [1, width],
        Elem::I32,
    );
    let columns =
        device_result_shaped(tensor.device, id, [1, width], [1, width].into(), DType::I32);
    let columns = expanded(&columns, [rows, width].into(), "scatter columns");
    for j in 0..count {
        let index = mapped_native(
            &[&indices],
            (0..rows).map(|r| (0, r * count + j)).collect(),
            vec![rows, 1],
        );
        // The checked raw gather is also the domain dependency of the update.
        let selected = gather_native(1, current.clone(), index.clone());
        let value = mapped_native(
            &[&values],
            (0..rows).map(|r| (0, r * count + j)).collect(),
            vec![rows, 1],
        );
        let sum = match dtype {
            DType::I32 => int::int_add(selected, value),
            DType::Bool(_) => bool::bool_or(selected, value),
            _ => float::float_add(selected, value),
        };
        let index = expanded(&index, [rows, width].into(), "scatter indices");
        let mask = device_eltwise_ungated(kind_sfpu::INT_EQ, 0.0, &columns, Some(&index))
            .expect("integer scatter equality");
        let sum = expanded(&sum, [rows, width].into(), "scatter values");
        current = match dtype {
            DType::I32 => {
                let mask =
                    int::int_mul_scalar(bool::bool_into_int(mask, IntDType::I32), (-1i32).into());
                let old = int::bitwise_and(current, int::bitwise_not(mask.clone()));
                int::bitwise_or(old, int::bitwise_and(sum, mask))
            }
            DType::Bool(_) => bool::bool_or(current, bool::bool_and(mask, sum)),
            _ => float::float_mask_where(current, mask, sum),
        };
    }
    let sources = (0..tensor.shape().num_elements())
        .map(|mut flat| {
            let mut coords = vec![0; shape.len()];
            for d in (0..shape.len()).rev() {
                coords[d] = flat % shape[d];
                flat /= shape[d];
            }
            let mut row = 0;
            for d in 0..shape.len() {
                if d != dim {
                    row = row * shape[d] + coords[d];
                }
            }
            (0, row * width + coords[dim])
        })
        .collect();
    cast_native(mapped_native(&[&current], sources, shape), dtype)
}

/// `tensor` with `value`'s rows added to the rows `indices` name, in order, the indices resident
/// (`Session::select_add_rows`: three ops an index, where the mask loop of
/// [`scatter_add_native`] takes about twenty): an embedding's gradient. `None` for what it does
/// not take (the caller runs the loop): other than a rank-2 F32 table along dim 0 with 1-D I32
/// indices, packed storage, the matrix element-wise mode.
fn select_add_rows_native(
    tensor: &TtTensor,
    indices: &TtTensor,
    value: &TtTensor,
) -> Option<TtTensor> {
    let n = indices.shape().num_elements();
    if tensor.shape().num_dims() != 2
        || tensor.dtype() != DType::F32
        || value.dtype() != DType::F32
        || indices.dtype() != DType::I32
        || indices.shape().num_dims() != 1
        || value.shape().to_vec() != [n, tensor.shape()[1]]
        || tensor.device != indices.device
        || tensor.device != value.device
        || !crate::server::supports_dram(tensor.device)
        || matches!(
            crate::server::elementwise_mode(tensor.device),
            crate::ElementwiseMode::Matrix { .. }
        )
    {
        return None;
    }
    let [rows, cols] = tensor.stored()?;
    let (table, index, rows_in) = (plain_dram(tensor), plain_dram(indices), plain_dram(value));
    let f32_storage =
        |d: &crate::tensor::DramRef| d.buffer.storage == crate::storage::StorageFormat::F32;
    if !f32_storage(&table)
        || !f32_storage(&index)
        || !f32_storage(&rows_in)
        || [table.buffer.rows, table.buffer.cols] != [rows, cols]
        || [index.buffer.rows, index.buffer.cols] != [1, n]
        || [rows_in.buffer.rows, rows_in.buffer.cols] != [n, cols]
    {
        return None;
    }
    let (id, dims) = crate::server::select_add_rows(
        tensor.device,
        table.buffer.id,
        index.buffer.id,
        rows_in.buffer.id,
    );
    Some(device_result_shaped(
        tensor.device,
        id,
        dims,
        vec![rows, cols].into(),
        DType::F32,
    ))
}

pub(super) fn select_add_native(
    tensor: TtTensor,
    dim: usize,
    indices: TtTensor,
    value: TtTensor,
) -> TtTensor {
    assert!(indices.shape().num_dims() == 1 && dim < value.shape().num_dims());
    if dim == 0 {
        if let Some(sum) = select_add_rows_native(&tensor, &indices, &value) {
            return sum;
        }
    }
    let shape = value.shape().to_vec();
    assert_eq!(shape[dim], indices.shape().num_elements());
    let mut index_shape = vec![1; shape.len()];
    index_shape[dim] = shape[dim];
    let indices = reshaped(indices, index_shape.into());
    let indices = expanded(&indices, shape.into(), "resident select-add indices");
    scatter_add_native(dim, tensor, indices, value)
}
