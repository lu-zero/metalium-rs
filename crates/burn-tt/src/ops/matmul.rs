//! Matrix products over stored formats: packed (BFP, BF16) weights read where they lie, and the BF16
//! and batched routes.

use super::*;

pub(crate) fn bfp_matmul(a: &TtTensor, b: &TtTensor) -> Option<TtTensor> {
    // Exact and Accurate widen to F32 and take their own path.
    if crate::matmul_mode::effective(a.device) != crate::MatmulMode::Fast {
        return None;
    }
    if let Some(t) = packed_weight_matmul(a, b) {
        return Some(t);
    }
    // Any other pair of storage formats (BFP or BF16 on either side, one format or two): one
    // product of the values each decodes to, its result stored as the wider input
    // ([`bfp_result_storage`]).
    if a.shape().num_dims() != 2
        || b.shape().num_dims() != 2
        || a.is_transposed()
        || b.is_transposed()
        || a.is_view()
        || b.is_view()
        || !crate::server::supports_dram(a.device)
    {
        return None;
    }
    assert_eq!(a.device, b.device, "packed matmul devices differ");
    let (aa, bb) = (a.to_dram(), b.to_dram());
    let (id, dims) = crate::server::matmul_dram(a.device, aa.buffer.id, false, bb.buffer.id, false);
    Some(bfp_compute_result(
        device_result(a.device, id, dims),
        bfp_result_storage("float_matmul", &[a, b]),
    ))
}

/// `a @ b` for an F32 `a` and a weight `b` stored in any packed format (BF16, BFP8, BFP4, BFP2:
/// [`crate::storage::StorageFormat`]), read where it lies: `a`'s leading dimensions folded into
/// rows, one product on the card, bit for bit the product of the values `b` decodes to, in F32
/// (`Session::matmul_dram`, `SrcRoute::Tf32WithB`: the format is `b`'s edge). `None` (the
/// widening path) for anything else: a transposed or viewed `b`, `b` with a batch, a host `a`, an
/// engine without GDDR.
fn packed_weight_matmul(a: &TtTensor, b: &TtTensor) -> Option<TtTensor> {
    packed_weight_matmul_as(a, b, a.dtype())
}

/// [`packed_weight_matmul`] with its result's dtype named: an F32 `a` against a logical F32
/// weight, F32; a BF16 `a` against a weight of either, BF16 (each output rounded once); or a
/// BF16 `a` against a logical F32 weight, F32 -- the product of `a`'s values in F32, which the
/// card reads as they lie (`a` widened is exact, and a product of BF16 `A` is its widened
/// product bit for bit). `None` for any other.
pub(crate) fn packed_weight_matmul_as(a: &TtTensor, b: &TtTensor, out: DType) -> Option<TtTensor> {
    // An F32 `a` against a packed weight, an F32 result; or (roadmap W1) a BF16 `a` against a
    // packed one, with a BF16 result; or a BF16 `a` against a logical F32 one
    // with an F32 result.
    let out = match (a.dtype(), b.dtype(), out) {
        (DType::F32, DType::F32 | DType::BF16, DType::F32)
        | (DType::BF16, DType::F32, DType::F32) => Elem::F32,
        (DType::BF16, DType::F32 | DType::BF16, DType::BF16) => Elem::BF16,
        _ => return None,
    };
    packed_weight_matmul_into(a, b, out)
}

/// The product of [`packed_weight_matmul_as`] for operands of any dtypes it takes, its result in
/// `out`: F32, BF16, or BFP8 -- a logical F32 tensor stored so.
pub(crate) fn packed_weight_matmul_into(a: &TtTensor, b: &TtTensor, out: Elem) -> Option<TtTensor> {
    use crate::storage::StorageFormat;
    if b.storage_format() == StorageFormat::F32
        || a.storage_format() != StorageFormat::F32
        || b.is_transposed()
        || b.is_view()
        || !crate::server::supports_dram(a.device)
    {
        return None;
    }
    let (ls, rs) = (a.shape().to_vec(), b.shape().to_vec());
    if ls.len() < 2 || rs.len() < 2 || rs[..rs.len() - 2].iter().any(|&d| d != 1) {
        return None;
    }
    let (k, n) = (rs[rs.len() - 2], rs[rs.len() - 1]);
    if ls[ls.len() - 1] != k {
        return None;
    }
    assert_eq!(a.device, b.device, "packed weight matmul devices differ");
    let rows: usize = ls[..ls.len() - 1].iter().product();
    let mut shape = vec![1; rs.len().saturating_sub(ls.len())];
    shape.extend_from_slice(&ls[..ls.len() - 1]);
    shape.push(n);
    let shape = burn_backend::Shape::from(shape);
    let a = float::float_reshape(a.clone(), burn_backend::Shape::new([rows, k]));
    let (device, da, db) = (a.device, a.to_dram().clone(), b.to_dram().clone());
    let (ia, ta, ib) = (da.buffer.id, da.transposed, db.buffer.id);
    let (id, dims) = match out {
        Elem::F32 => crate::server::matmul_dram(device, ia, ta, ib, false),
        _ => crate::server::matmul_dram_as(device, ia, ta, ib, false, out),
    };
    Some(match out {
        Elem::BFP8 => TtTensor::held_as(id, dims, StorageFormat::Bfp8, shape, device),
        Elem::BF16 => device_result_shaped(device, id, dims, shape, DType::BF16),
        _ => device_result_shaped(device, id, dims, shape, DType::F32),
    })
}

/// `a @ b` over both operands' exact values -- each F32 or BF16, in its own slots -- with an F32
/// result: one product reading `b` where it lies, a transposed view of a BF16 one included (the
/// kernel's unpacker transposes it, `step272_transposed_bf16_b`): a tied table's head
/// `last @ table^T` reads the table that its lookup reads (roadmap W1, one tied table). `None` for
/// packed storage, a strided view, a `b` of another rank or `k`, or an engine without resident
/// buffers.
pub(crate) fn wide_matmul(a: &TtTensor, b: &TtTensor) -> Option<TtTensor> {
    use crate::storage::StorageFormat;
    let exact = |t: &TtTensor| {
        matches!(t.dtype(), DType::F32 | DType::BF16)
            && t.storage_format() == StorageFormat::F32
            && !t.is_view()
    };
    if !exact(a) || !exact(b) || a.device != b.device || !crate::server::supports_dram(a.device) {
        return None;
    }
    let (ls, rs) = (a.shape().to_vec(), b.shape().to_vec());
    let [k, n] = rs[..] else { return None };
    if ls.len() < 2 || ls[ls.len() - 1] != k {
        return None;
    }
    let rows: usize = ls[..ls.len() - 1].iter().product();
    let mut out = ls[..ls.len() - 1].to_vec();
    out.push(n);
    let a = float::float_reshape(a.clone(), burn_backend::Shape::new([rows, k]));
    let (da, db) = (plain_dram(&a), b.to_dram().clone());
    let (id, dims) =
        crate::server::matmul_dram(a.device, da.buffer.id, false, db.buffer.id, db.transposed);
    Some(device_result_shaped(
        a.device,
        id,
        dims,
        burn_backend::Shape::from(out),
        DType::F32,
    ))
}

/// Intercept floating arithmetic before the BF16 widening adapter.
pub(crate) fn matrix_float_op(
    kind: u32,
    scalar: f32,
    a: &TtTensor,
    b: Option<&TtTensor>,
) -> Option<TtTensor> {
    if !matches!(
        crate::server::elementwise_mode(a.device),
        crate::ElementwiseMode::Matrix { .. }
    ) {
        return None;
    }
    // F16 has no matrix elementwise path: it widens like any other half-precision operand.
    if a.dtype() == DType::F16 || b.is_some_and(|b| b.dtype() == DType::F16) {
        return None;
    }
    // Shapes the route does not take are declined, not refused: the caller's generic path then
    // builds one it does (a commuting op's broadcast swapped to the right, a broadcast on the left
    // expanded, a BF16 operand beside an F32 one widened) and runs that, under the same mode.
    // Operands of one dtype, F32 or BF16, stored resident on `a`'s device, and a right-hand
    // broadcast at most (the result `a`'s shape). Operands on two devices are declined too: the
    // generic path refuses them by name, as it does under the SFPU route.
    let valid = |t: &TtTensor| {
        t.is_storable()
            && matches!(t.dtype(), DType::F32 | DType::BF16)
            && t.device == a.device
            && t.dtype() == a.dtype()
    };
    if !valid(a) || b.is_some_and(|b| !valid(b)) {
        return None;
    }
    if b.is_some_and(|b| {
        broadcast_shape(&a.shape().to_vec(), &b.shape().to_vec())
            .is_none_or(|s| s != a.shape().to_vec())
    }) {
        return None;
    }
    let (da, db) = (plain_dram(a), b.map(plain_dram));
    let (id, dims) = crate::server::eltwise_op(
        a.device,
        tt_kernels::tensor::Eltwise {
            kind,
            scalar,
            scalar2: 0.0,
        },
        da.buffer.id,
        db.as_ref().map(|t| t.buffer.id),
        None,
    );
    crate::report::matrix_eltwise();
    let output = device_result_shaped(a.device, id, dims, a.shape(), DType::F32);
    Some(if a.dtype() == DType::BF16 {
        cast_native(output, DType::BF16)
    } else {
        output
    })
}

pub(crate) fn bf16_matmul(lhs: &TtTensor, rhs: &TtTensor) -> Option<TtTensor> {
    // Exact and Accurate widen to F32, take their own path and narrow once.
    if crate::matmul_mode::effective(lhs.device) != crate::MatmulMode::Fast {
        return None;
    }
    if lhs.dtype() != DType::BF16
        || rhs.dtype() != DType::BF16
        || !lhs.is_storable()
        || !rhs.is_storable()
    {
        return None;
    }
    assert_eq!(
        lhs.device, rhs.device,
        "BF16 matmul operands must share a device"
    );
    if lhs.shape().num_dims() > 2 || rhs.shape().num_dims() > 2 {
        return materialized_batched_matmul(lhs, rhs);
    }
    if !lhs.is_storable_matrix() || !rhs.is_storable_matrix() {
        return None;
    }
    // A packed `A` is read untransposed; a transposed BF16 `B` is read as it lies and transposed
    // by the kernel's unpacker (`step272_transposed_bf16_b`). It was copied plain first, through a
    // per-element map of 16 bytes an element on the host: 40 GB for Qwen3.5's tied head
    // `last @ table^T` (roadmap W1, defect 1).
    let a = plain_dram(lhs);
    let b = rhs.to_dram().clone();
    let inner = if b.transposed {
        b.buffer.cols
    } else {
        b.buffer.rows
    };
    assert_eq!(a.buffer.cols, inner, "BF16 matmul inner dimensions differ");
    // A BF16 result: each output rounded once in `Dst` and packed as BF16 (roadmap W1), bit for
    // bit the F32 product narrowed.
    let (id, dims) = crate::server::matmul_dram_as(
        lhs.device,
        a.buffer.id,
        false,
        b.buffer.id,
        b.transposed,
        Elem::BF16,
    );
    Some(device_view(lhs.device, id, dims, None, DType::BF16))
}

/// Materialized matrix products for each logical batch, including ragged,
/// broadcast and strided operands. Repack preserves storage bits; products
/// remain F32 until the joined tensor's single output boundary conversion.
pub(super) fn materialized_batched_matmul(lhs: &TtTensor, rhs: &TtTensor) -> Option<TtTensor> {
    if !lhs.is_storable() || !rhs.is_storable() || !crate::server::supports_dram(lhs.device) {
        return None;
    }
    let dtype = lhs.dtype();
    let (ls, rs) = (lhs.shape().to_vec(), rhs.shape().to_vec());
    let rank = ls.len().max(rs.len());
    if ls.len() < 2 || rs.len() < 2 {
        return None;
    }
    let (m, k, n) = (ls[ls.len() - 2], ls[ls.len() - 1], rs[rs.len() - 1]);
    if rs[rs.len() - 2] != k {
        return None;
    }
    let lead = |shape: &[usize]| {
        let mut out = vec![1; rank - shape.len()];
        out.extend_from_slice(&shape[..shape.len() - 2]);
        out
    };
    let (la, lb) = (lead(&ls), lead(&rs));
    let batch = la
        .iter()
        .zip(&lb)
        .map(|(&a, &b)| (a == b || a == 1 || b == 1).then_some(a.max(b)))
        .collect::<Option<Vec<_>>>()?;
    let count = batch.iter().try_fold(1usize, |a, &b| a.checked_mul(b))?;
    if count == 0 || [m, k, n].contains(&0) {
        return None;
    }
    let mut shape = batch.clone();
    shape.extend([m, n]);
    // A broadcast weight can consume all input rows in one packed product.
    if lb.iter().all(|&d| d == 1) && ls[..ls.len() - 2].iter().product::<usize>() == count {
        let a = repack_shape(lhs, vec![count.checked_mul(m)?, k]);
        let b = repack_shape(rhs, vec![k, n]);
        let out = if dtype == DType::BF16 {
            bf16_matmul(&a, &b)?
        } else {
            float::float_matmul(a, b)
        };
        return Some(repack_shape(&out, shape));
    }
    let view = |t: &TtTensor| {
        t.as_strided()
            .unwrap_or_else(|| crate::views::Strided::of(t.to_dram(), &t.shape().to_vec()))
    };
    let (va, vb) = (view(lhs), view(rhs));
    let device = lhs.device;
    let mut outputs = Vec::with_capacity(count);
    for batch_index in 0..count {
        let pack = |t: &TtTensor,
                    v: &crate::views::Strided,
                    original: &[usize],
                    lead: &[usize],
                    dims: [usize; 2]| {
            let mut index = batch_index;
            let mut coords = vec![0; batch.len()];
            for d in (0..batch.len()).rev() {
                coords[d] = if lead[d] == 1 { 0 } else { index % batch[d] };
                index /= batch[d];
            }
            let flat_batch = coords.iter().zip(lead).fold(0, |a, (&i, &d)| a * d + i);
            let size = dims[0] * dims[1];
            let sources = (0..size)
                .map(|i| v.at(original, flat_batch * size + i))
                .collect();
            let (id, dims) = crate::server::repack(device, v.src.buffer.id, sources, dims);
            device_result_shaped(t.device, id, dims, dims.into(), dtype)
        };
        let a = pack(lhs, &va, &ls, &la, [m, k]);
        let b = pack(rhs, &vb, &rs, &lb, [k, n]);
        // F32 or BF16 operands alike: one product of their values (F1d).
        let (id, dims) = crate::server::matmul_dram(
            device,
            a.to_dram().buffer.id,
            false,
            b.to_dram().buffer.id,
            false,
        );
        outputs.push(device_result(device, id, dims));
    }
    let ids = outputs.iter().map(|t| t.to_dram().buffer.id).collect();
    let rows = (0..count)
        .flat_map(|b| (0..m).map(move |r| (b, r)))
        .collect();
    let (id, dims) = crate::server::gather_rows(device, ids, rows, n);
    Some(cast_native(
        device_result_shaped(device, id, dims, shape.into(), DType::F32),
        dtype,
    ))
}
