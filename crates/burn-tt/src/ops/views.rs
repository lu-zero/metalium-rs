//! Logical movement of any stored element type: reshapes, permutations, slices, windows and
//! broadcasts, as views of the same slots where the layout allows, else by native copies.

use super::*;

pub(super) fn mapped_native(
    inputs: &[&TtTensor],
    sources: Vec<(usize, usize)>,
    shape: Vec<usize>,
) -> TtTensor {
    let device = inputs[0].device;
    let dtype = inputs[0].dtype();
    let views: Vec<_> = inputs
        .iter()
        .map(|x| {
            assert_eq!(x.device, device);
            assert_eq!(x.dtype(), dtype);
            let shape = x.shape().to_vec();
            x.as_strided()
                .unwrap_or_else(|| crate::views::Strided::of(x.to_dram(), &shape))
        })
        .collect();
    let sources = sources
        .into_iter()
        .map(|(i, flat)| {
            assert!(
                flat < inputs[i].shape().num_elements(),
                "patch mapping out of range"
            );
            (i, views[i].at(&inputs[i].shape().to_vec(), flat))
        })
        .collect();
    let dims = crate::tensor::stored_dims(&shape).expect("nonempty patch shape");
    let (id, dims) = crate::server::repack_many(
        device,
        views.iter().map(|v| v.src.buffer.id).collect(),
        sources,
        dims,
    );
    device_result_shaped(device, id, dims, shape.into(), dtype)
}

/// Put the selected logical axis in matrix columns; the host constructs addresses only.
pub(super) fn pack_axis(tensor: &TtTensor, dim: usize) -> Option<TtTensor> {
    let shape = tensor.shape().to_vec();
    if dim >= shape.len() || shape.contains(&0) || !tensor.is_storable() {
        return None;
    }
    let view = tensor
        .as_strided()
        .unwrap_or_else(|| crate::views::Strided::of(tensor.to_dram(), &shape));
    let mut out = shape.clone();
    out[dim] = 1;
    let outputs = out.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    let mut sources = Vec::with_capacity(outputs.checked_mul(shape[dim])?);
    for output in 0..outputs {
        let mut remaining = output;
        let mut indices = vec![0; shape.len()];
        for k in (0..shape.len()).rev() {
            indices[k] = remaining % out[k];
            remaining /= out[k];
        }
        for index in 0..shape[dim] {
            indices[dim] = index;
            let flat = indices.iter().zip(&shape).fold(0, |n, (&i, &d)| n * d + i);
            sources.push(view.at(&shape, flat));
        }
    }
    let (id, dims) = crate::server::repack(
        tensor.device,
        view.src.buffer.id,
        sources,
        [outputs, shape[dim]],
    );
    Some(device_view(tensor.device, id, dims, None, tensor.dtype()))
}

/// Retile a matrix's logical sequence into another shape without reading its data.
/// When `shape` is stored as the matrix the tensor already lies in (`[b, m, k]` and `[b m, k]`), a
/// view of the same slots, with no job: a BF16 Linear over a rank-3 input once repacked its whole
/// weight on every call through a 16-byte-a-element host map, and on Qwen3.5 that held host
/// memory without bound (roadmap W1, defect 2).
pub(super) fn repack_shape(tensor: &TtTensor, shape: Vec<usize>) -> TtTensor {
    let dims = crate::tensor::stored_dims(&shape).expect("nonempty output shape");
    let source = plain_dram(tensor);
    if [source.buffer.rows, source.buffer.cols] == dims
        && source.buffer.storage == crate::storage::StorageFormat::F32
    {
        return TtTensor::on_device(
            source,
            burn_backend::Shape::from(shape),
            tensor.dtype(),
            tensor.device,
        );
    }
    let cols = source.buffer.cols;
    let sources = (0..shape.iter().product())
        .map(|i| [i / cols, i % cols])
        .collect();
    let (id, dims) = crate::server::repack(tensor.device, source.buffer.id, sources, dims);
    device_result_shaped(
        tensor.device,
        id,
        dims,
        burn_backend::Shape::from(shape),
        tensor.dtype(),
    )
}

/// A stepped logical slice on the card: a view of the same buffer when every
/// step is positive (the base moved to the first element, each stride scaled by
/// its step; no job), else a copy, negative steps traversing the selected
/// interval backward as Burn's pinned Slice contract specifies.
pub(super) fn sliced_native(tensor: &TtTensor, slices: &[burn_backend::Slice]) -> Option<TtTensor> {
    let shape = tensor.shape().to_vec();
    if !tensor.is_storable()
        || slices.len() > shape.len()
        || !crate::server::supports_dram(tensor.device)
    {
        return None;
    }
    let mut ranges = Vec::new();
    let mut forward = true;
    for (dim, &n) in shape.iter().enumerate() {
        let slice = slices
            .get(dim)
            .cloned()
            .unwrap_or_else(burn_backend::Slice::full);
        let range = slice.to_range(n);
        let step = slice.step.unsigned_abs();
        if step == 0 {
            return None;
        }
        forward &= slice.step > 0;
        let indices: Vec<_> = if slice.step > 0 {
            range.step_by(step).collect()
        } else {
            range.rev().step_by(step).collect()
        };
        if indices.is_empty() {
            return None;
        }
        ranges.push(indices);
    }
    let output: Vec<_> = ranges.iter().map(Vec::len).collect();
    let count = output.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    let view = tensor
        .as_strided()
        .unwrap_or_else(|| crate::views::Strided::of(tensor.to_dram(), &shape));
    if forward {
        let mut v = view;
        for (d, r) in ranges.iter().enumerate() {
            let [sr, sc] = v.strides[d];
            v.base = [v.base[0] + r[0] * sr, v.base[1] + r[0] * sc];
            // Consecutive indices are a step apart (one index: any stride reads the same).
            let step = r.get(1).map_or(1, |&next| next - r[0]);
            v.strides[d] = [sr * step, sc * step];
        }
        return Some(TtTensor::view(
            v,
            burn_backend::Shape::from(output),
            tensor.dtype(),
            tensor.device,
        ));
    }
    let sources = (0..count)
        .map(|mut i| {
            let mut coords = vec![0; shape.len()];
            for d in (0..shape.len()).rev() {
                coords[d] = ranges[d][i % output[d]];
                i /= output[d];
            }
            let flat = coords.iter().zip(&shape).fold(0, |n, (&i, &d)| n * d + i);
            view.at(&shape, flat)
        })
        .collect();
    let dims = crate::tensor::stored_dims(&output)?;
    let (id, dims) = crate::server::repack(tensor.device, view.src.buffer.id, sources, dims);
    Some(device_result_shaped(
        tensor.device,
        id,
        dims,
        burn_backend::Shape::from(output),
        tensor.dtype(),
    ))
}

/// Reorder dimensions as a chain of `swap`s (a dimension swap is a view). Shared by the
/// float, integer and boolean permutes, which differ only in `swap`; invalid axes fail
/// naming `op`.
pub(crate) fn permute_with(
    tensor: TtTensor,
    axes: &[usize],
    op: &str,
    swap: impl Fn(TtTensor, usize, usize) -> TtTensor,
) -> TtTensor {
    let rank = tensor.shape().num_dims();
    let mut seen = vec![false; rank];
    if axes.len() != rank
        || axes.iter().any(|&a| {
            if a >= rank || seen[a] {
                true
            } else {
                seen[a] = true;
                false
            }
        })
    {
        fail(op, format_args!("{}, axes={axes:?}", context(&tensor)));
    }
    let mut order: Vec<_> = (0..rank).collect();
    let mut tensor = tensor;
    for (i, &axis) in axes.iter().enumerate() {
        let j = order
            .iter()
            .position(|&a| a == axis)
            .expect("validated axes");
        if i != j {
            tensor = swap(tensor, i, j);
            order.swap(i, j);
        }
    }
    tensor
}

/// Reverse selected logical axes through native bit-preserving copies, whatever the element
/// type; failures name `op`.
pub(crate) fn flip_native(tensor: TtTensor, axes: &[usize], op: &str) -> TtTensor {
    let mut slices = vec![burn_backend::Slice::full(); tensor.shape().num_dims()];
    for &axis in axes {
        if axis >= slices.len() {
            fail(op, context(&tensor));
        }
        slices[axis] = burn_backend::Slice::with_step(0, None, -1);
    }
    sliced_native(&tensor, &slices).unwrap_or_else(|| fail(op, context(&tensor)))
}

/// Sliding logical windows of any stored element type: payloads preserved, the window axis
/// appended.
pub(crate) fn unfold_native(tensor: TtTensor, dim: usize, size: usize, step: usize) -> TtTensor {
    let shape = tensor.shape().to_vec();
    assert!(dim < shape.len() && size > 0 && step > 0 && size <= shape[dim]);
    let mut output = shape.clone();
    output[dim] = (shape[dim] - size) / step + 1;
    output.push(size);
    let count = output
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .expect("unfold overflow");
    let view = tensor
        .as_strided()
        .unwrap_or_else(|| crate::views::Strided::of(tensor.to_dram(), &shape));
    let sources = (0..count)
        .map(|mut flat| {
            let offset = flat % size;
            flat /= size;
            let mut indices = vec![0; shape.len()];
            for d in (0..shape.len()).rev() {
                indices[d] = flat % output[d];
                flat /= output[d];
            }
            indices[dim] = indices[dim] * step + offset;
            let flat = indices.iter().zip(&shape).fold(0, |n, (&i, &d)| n * d + i);
            view.at(&shape, flat)
        })
        .collect();
    let dims = crate::tensor::stored_dims(&output).unwrap();
    let (id, dims) = crate::server::repack(tensor.device, view.src.buffer.id, sources, dims);
    device_result_shaped(tensor.device, id, dims, output.into(), tensor.dtype())
}

/// Upload a host-resident tensor first, as `float_swap_dims` does, so a dimension swap is a view
/// of a device buffer rather than a host reshuffle.
pub(super) fn resident_for_view(tensor: &TtTensor) {
    if tensor.is_storable()
        && crate::server::attachable(tensor.device)
        && crate::server::supports_dram(tensor.device)
    {
        tensor.to_dram();
    }
}

/// Replace a logical slice using raw resident copies, including stepped views.
pub(super) fn slice_assign_native(
    tensor: TtTensor,
    slices: &[burn_backend::Slice],
    value: TtTensor,
) -> TtTensor {
    let shape = tensor.shape().to_vec();
    assert!(
        tensor.is_storable()
            && value.is_storable()
            && tensor.dtype() == value.dtype()
            && tensor.device == value.device
            && slices.len() <= shape.len()
            && crate::server::supports_dram(tensor.device),
        "invalid native slice assignment"
    );
    let ranges: Vec<Vec<usize>> = shape
        .iter()
        .enumerate()
        .map(|(d, &n)| {
            let slice = slices
                .get(d)
                .cloned()
                .unwrap_or_else(burn_backend::Slice::full);
            let step = slice.step.unsigned_abs();
            assert!(step > 0, "slice assignment step must be nonzero");
            let range = slice.to_range(n);
            if slice.step > 0 {
                range.step_by(step).collect()
            } else {
                range.rev().step_by(step).collect()
            }
        })
        .collect();
    assert_eq!(
        value.shape().to_vec(),
        ranges.iter().map(Vec::len).collect::<Vec<_>>(),
        "slice assignment value shape differs"
    );
    let tv = tensor
        .as_strided()
        .unwrap_or_else(|| crate::views::Strided::of(tensor.to_dram(), &shape));
    let vs = value.shape().to_vec();
    let vv = value
        .as_strided()
        .unwrap_or_else(|| crate::views::Strided::of(value.to_dram(), &vs));
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .expect("slice assignment overflow");
    let dims = crate::tensor::stored_dims(&shape).expect("nonempty slice assignment");
    // A region of whole rows (a cache's positions): the value's rows written over a tile copy of a
    // plain destination, else one row gather. BF16 and F16 buffers are packed, which neither reads.
    let half = crate::tensor::is_half(tensor.dtype());
    let plain = tv.as_plain(&shape).is_some_and(|d| !d.transposed);
    let whole_rows = ranges
        .last()
        .is_some_and(|r| r.iter().copied().eq(0..shape[shape.len() - 1]));
    let mut written = (!half && plain)
        .then(|| region::assign_written(&shape, &ranges, (&vv, &vs)))
        .flatten();
    let mut vv = vv;
    if written.is_none() && !half && plain && whole_rows {
        // A value that is a view of parts of rows (a key split into heads): made a plain tensor
        // first, which costs the value's elements, not the destination's.
        vv = crate::views::Strided::of(value.to_dram(), &vs);
        written = region::assign_written(&shape, &ranges, (&vv, &vs));
    }
    let buffers = vec![tv.src.buffer.id, vv.src.buffer.id];
    let rows = (!half && written.is_none())
        .then(|| region::assign_rows((&tv, &shape), &ranges, (&vv, &vs)))
        .flatten();
    let (id, dims) = match (written, rows) {
        (Some(written), _) => {
            crate::server::assign_rows(tensor.device, buffers[0], buffers[1], written, dims)
        }
        (None, Some(rows)) => crate::server::gather_rows(tensor.device, buffers, rows, dims[1]),
        (None, None) => crate::server::repack_many(
            tensor.device,
            buffers,
            region::assign_elements((&tv, &shape), &ranges, (&vv, &vs)),
            dims,
        ),
    };
    device_result_shaped(tensor.device, id, dims, shape.into(), tensor.dtype())
}

/// Broadcast bytes on the device using row gathers and whole-matrix transposes.
/// No arithmetic or host readback is involved, including for scalar tensors.
pub(crate) fn expanded(tensor: &TtTensor, shape: burn_backend::Shape, op: &str) -> TtTensor {
    let from = tensor.shape().to_vec();
    let to = shape.to_vec();
    if from == to {
        return tensor.clone();
    }
    if !tensor.is_storable() || to.len() < from.len() || to.contains(&0) {
        fail(
            op,
            format_args!("{}, target_shape={shape:?}", context(tensor)),
        );
    }
    let mut padded = vec![1; to.len() - from.len()];
    padded.extend(from);
    if !padded.iter().zip(&to).all(|(&a, &b)| a == b || a == 1) {
        fail(
            op,
            format_args!("{}, target_shape={shape:?}", context(tensor)),
        );
    }
    if !crate::server::supports_dram(tensor.device) {
        fail(
            op,
            format_args!("{}, engine has no resident buffers", context(tensor)),
        );
    }
    if crate::tensor::is_half(tensor.dtype()) {
        // The row gather reads F32 buffers; a half-precision one is widened (exactly),
        // expanded and narrowed back (exactly: every value is one it came from).
        let dtype = tensor.dtype();
        let wide = cast_native(tensor.clone(), DType::F32);
        return cast_native(expanded(&wide, shape, op), dtype);
    }
    let rank = to.len();
    let rows: usize = to[..rank - 1].iter().product();
    let cols = to[rank - 1];
    let input_cols = padded[rank - 1];
    let source = plain_dram(tensor);
    // Reported apart from the op that broadcasts: a row list a row of the result, which an
    // operand that is a block of whole tile rows avoids (`block_of`).
    let _part = crate::report::part("broadcast/expand");
    let indices: Vec<(usize, usize)> = (0..rows)
        .map(|mut flat| {
            let mut coords = vec![0; rank - 1];
            for d in (0..rank - 1).rev() {
                coords[d] = flat % to[d];
                flat /= to[d];
            }
            let row = coords
                .iter()
                .zip(&padded)
                .fold(0, |acc, (&i, &n)| acc * n + if n == 1 { 0 } else { i });
            (0, row)
        })
        .collect();
    if input_cols == cols {
        let (id, dims) =
            crate::server::gather_rows(tensor.device, vec![source.buffer.id], indices, input_cols);
        let gathered = device_view(tensor.device, id, dims, None, tensor.dtype());
        return TtTensor::on_device(
            gathered.to_dram().clone(),
            shape,
            tensor.dtype(),
            tensor.device,
        );
    }
    // A trailing axis of one repeated `cols` times: [rows, 1] -> [1, rows] -> [cols, rows] ->
    // [rows, cols]. The middle two are one tile row `rows / 32` tiles wide, and a record names at
    // most `MAX_EXTENT` column tiles (`tt_isa::dm::record::TensorRef::decode`): past that the
    // copy was refused (`RANGE`, a nearest upsampling of `[1, 384, 64, 64]`, roadmap W1's
    // defect 5). So the rows go in chunks of at most `EXPAND_CHUNK_ROWS`, joined by one gather.
    let chunks: Vec<_> = indices
        .chunks(EXPAND_CHUNK_ROWS)
        .map(|chunk| {
            let n = chunk.len();
            let (id, dims) = crate::server::gather_rows(
                tensor.device,
                vec![source.buffer.id],
                chunk.to_vec(),
                input_cols,
            );
            let gathered = device_view(tensor.device, id, dims, None, tensor.dtype());
            let transposed = swapped_view(&gathered, 0, 1).expect("a gathered matrix");
            let transposed = plain_dram(&transposed);
            let (id, dims) = crate::server::gather_rows(
                tensor.device,
                vec![transposed.buffer.id],
                vec![(0, 0); cols],
                n,
            );
            let repeated = device_view(tensor.device, id, dims, None, tensor.dtype());
            let transposed = swapped_view(&repeated, 0, 1).expect("a gathered matrix");
            (plain_dram(&transposed), n)
        })
        .collect();
    if let [(whole, _)] = &chunks[..] {
        return TtTensor::on_device(whole.clone(), shape, tensor.dtype(), tensor.device);
    }
    let joined: Vec<(usize, usize)> = chunks
        .iter()
        .enumerate()
        .flat_map(|(i, &(_, n))| (0..n).map(move |r| (i, r)))
        .collect();
    let (id, dims) = crate::server::gather_rows(
        tensor.device,
        chunks.iter().map(|(d, _)| d.buffer.id).collect(),
        joined,
        cols,
    );
    let result = device_view(tensor.device, id, dims, None, tensor.dtype());
    TtTensor::on_device(
        result.to_dram().clone(),
        shape,
        tensor.dtype(),
        tensor.device,
    )
}

/// The rows [`expanded`] repeats along a trailing axis at once: `[1, rows]` must be at most
/// `tt_isa::dm::record::MAX_EXTENT` (65,536) tiles wide; a power of two well inside it.
const EXPAND_CHUNK_ROWS: usize = 1 << 20;

/// `tensor` broadcast to `shape` as a view that moves nothing (`Strided::broadcast`, read-in-place
/// R1): an F32, I32 or Bool tensor (four bytes an element) already on the device. A consumer that reads a broadcast where it lies takes
/// the tensor it repeats (`TtTensor::as_broadcast`); any other makes it a matrix by [`expanded`]'s
/// copy, as before. `None` where the shapes do not broadcast or the tensor is not such a tensor.
pub(super) fn broadcast_view(tensor: &TtTensor, shape: &burn_backend::Shape) -> Option<TtTensor> {
    let from = tensor.shape().to_vec();
    let to = shape.to_vec();
    let dtype = tensor.dtype();
    if from == to
        || to.len() < from.len()
        || to.contains(&0)
        || !matches!(dtype, DType::F32 | DType::I32 | DType::Bool(_))
    {
        return None;
    }
    let pad = to.len() - from.len();
    if !from.iter().zip(&to[pad..]).all(|(&a, &b)| a == b || a == 1) {
        return None;
    }
    if !tensor.is_storable() || !crate::server::supports_dram(tensor.device) {
        return None;
    }
    if from.is_empty() {
        return None;
    }
    // A host tensor is uploaded, as `expanded`'s copy would upload it.
    let v = match tensor.as_view_unmade() {
        Some(v) => v,
        None => {
            tensor.to_dram();
            tensor.as_view_unmade()?
        }
    };
    if v.src.buffer.storage != crate::storage::StorageFormat::F32 {
        return None;
    }
    Some(TtTensor::view(
        v.broadcast(&from, &to),
        shape.clone(),
        dtype,
        tensor.device,
    ))
}

/// A device result that reads `parent`'s slots, keeping it alive: a view of the contents
/// `parent` names ([`crate::tensor::DramRef::generation`]).
pub(super) fn device_view(
    device: TtDevice,
    id: crate::server::BufferId,
    [m, n]: [usize; 2],
    parent: Option<&crate::tensor::DramRef>,
    dtype: DType,
) -> TtTensor {
    let buffer = std::sync::Arc::new(crate::tensor::Buffer {
        id,
        device,
        rows: m,
        cols: n,
        storage: parent.map_or(crate::storage::StorageFormat::F32, |p| p.buffer.storage),
        plain: Default::default(),
        parent: parent.map(|p| p.buffer.clone()),
    });
    TtTensor::on_device(
        crate::tensor::DramRef::of(buffer, false, parent.map_or(0, |p| p.generation)),
        burn_backend::Shape::from(vec![m, n]),
        dtype,
        device,
    )
}

/// The two dimensions of a matrix already on the device swapped, as a view of
/// the same buffer, whatever its element type -- the device matmul reads it
/// transposed, and a host op downloads it transposed. `None` for anything else.
pub(super) fn swapped_view(tensor: &TtTensor, dim1: usize, dim2: usize) -> Option<TtTensor> {
    if !(tensor.is_storable_matrix() && dim1 != dim2 && dim1 < 2 && dim2 < 2) {
        return None;
    }
    let d = tensor.dram()?;
    let d = crate::tensor::DramRef::of(d.buffer.clone(), !d.transposed, d.generation);
    let s = tensor.shape().to_vec();
    Some(TtTensor::on_device(
        d,
        burn_backend::Shape::from(vec![s[1], s[0]]),
        tensor.dtype(),
        tensor.device,
    ))
}

/// `tensor` reshaped, a view of the same slots when the new shape is stored as
/// the same matrix (`crate::tensor::stored_dims`: `[1, n]` and `[n]`, `[2, 3,
/// 4]` and `[6, 4]`), so a reshape of a device tensor costs nothing and keeps
/// it there; else `host`'s, on the host copy -- sharing the source's
/// device-copy slot where there is none yet, so a bias reshaped every forward
/// pass is uploaded once.
pub(crate) fn reshaped(tensor: TtTensor, shape: burn_backend::Shape) -> TtTensor {
    let same =
        tensor.stored().is_some() && tensor.stored() == crate::tensor::stored_dims(&shape.to_vec());
    if let Some(d) = tensor.dram().filter(|d| !d.transposed) {
        if same && tensor.is_storable() {
            assert_eq!(
                tensor.shape().num_elements(),
                shape.num_elements(),
                "invalid reshape"
            );
            return TtTensor::on_device(d.clone(), shape, tensor.dtype(), tensor.device);
        }
    }
    if tensor.storage_format() != crate::storage::StorageFormat::F32 {
        return reshaped(bfp_compute_input(tensor), shape);
    }
    if tensor.computed_on_device() && crate::server::supports_dram(tensor.device) {
        if let (Some([r, c]), Some(target)) =
            (tensor.stored(), crate::tensor::stored_dims(&shape.to_vec()))
        {
            if target == [c, r] && (r == 1 || c == 1) {
                let plain = plain_dram(&tensor);
                let view = TtTensor::on_device(
                    crate::tensor::DramRef::of(plain.buffer, true, plain.generation),
                    burn_backend::Shape::new([c, r]),
                    tensor.dtype(),
                    tensor.device,
                );
                return TtTensor::on_device(
                    plain_dram(&view),
                    shape,
                    tensor.dtype(),
                    tensor.device,
                );
            }
        }
    }
    if tensor.computed_on_device() {
        fail(
            "reshape",
            format_args!("{}, target_shape={shape:?}", context(&tensor)),
        );
    }
    let host = tensor.host().clone().reshape(shape.clone());
    if same && tensor.is_storable() && tensor.dram().is_none() {
        return tensor.reshaped_host(host, shape);
    }
    TtTensor::new(host, tensor.device)
}
