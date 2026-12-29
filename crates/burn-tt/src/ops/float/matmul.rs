//! Burn's `float_matmul`: its routes, and the plan of a batched product.

use super::*;

/// `lhs @ rhs` over the last two dimensions, with the leading ones
/// broadcast as Burn broadcasts them, on the device both are tagged with.
///
/// F32 only: other dtypes fail explicitly because the device path
/// stages FP32 operands and nothing narrower has been gated yet. Each
/// `[m, k] @ [k, n]` in the batch is one [`crate::server::matmul`] call.
pub fn float_matmul(
    lhs: FloatTensor<TtBackend>,
    rhs: FloatTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    let device = lhs.device;
    assert_eq!(
        device, rhs.device,
        "float_matmul: operands on different devices ({} and {})",
        lhs.device, rhs.device
    );
    if lhs.dtype() != DType::F32 || rhs.dtype() != DType::F32 {
        fail(
            "float_matmul",
            format_args!("lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
        );
    }
    // `MatmulMode::Exact`: F32 products summed in order on the SFPU, not the Matrix Unit.
    if let Some(t) = super::exact_matmul::exact_matmul(&lhs, &rhs) {
        return t;
    }
    // `MatmulMode::Accurate`: integer slices with shared exponents on the Matrix Unit.
    if let Some(t) = super::accurate_matmul::accurate_matmul(&lhs, &rhs) {
        return t;
    }
    // Phase 9: two matrices on an engine that keeps tensors on the device
    // stay there -- operands uploaded once, the result never downloaded
    // unless a host op asks for it (`tensor/transfer.rs`).
    if lhs.is_matrix_f32() && rhs.is_matrix_f32() && crate::server::supports_dram(device) {
        let a = lhs.to_dram().clone();
        let b = rhs.to_dram().plain_for_matmul(|| plain_dram(&rhs));
        let (id, [m, n]) = crate::server::matmul_dram(
            device,
            a.buffer.id,
            a.transposed,
            b.buffer.id,
            b.transposed,
        );
        return device_result(device, id, [m, n]);
    }
    // A view on the left is read where it lies by the batched product
    // (its blocks may be transposed: a gradient through `K^T`); folding
    // it would first make it a plain matrix.
    if lhs.is_view() {
        if let Some(t) = batched_matmul(&lhs, &rhs) {
            return t;
        }
    }
    if let Some(t) = folded_matmul(&lhs, &rhs) {
        return t;
    }
    if let Some(t) = batched_matmul(&lhs, &rhs) {
        return t;
    }
    if let Some(t) = materialized_batched_matmul(&lhs, &rhs) {
        return t;
    }
    let ls = lhs.shape().to_vec();
    let rs = rhs.shape().to_vec();
    let rank = ls.len().max(rs.len());
    assert!(
        rank >= 2 && ls.len() >= 2 && rs.len() >= 2,
        "float_matmul needs rank >= 2"
    );
    let (m, k) = (ls[ls.len() - 2], ls[ls.len() - 1]);
    let (k2, n) = (rs[rs.len() - 2], rs[rs.len() - 1]);
    assert_eq!(k, k2, "float_matmul: [.., {m}, {k}] @ [.., {k2}, {n}]");

    // Broadcast the batch dimensions, right-aligned, as Burn does.
    let pad = |s: &[usize]| -> Vec<usize> {
        let mut v = vec![1; rank - s.len()];
        v.extend_from_slice(&s[..s.len() - 2]);
        v
    };
    let (lb, rb) = (pad(&ls), pad(&rs));
    let batch: Vec<usize> = lb
        .iter()
        .zip(&rb)
        .map(|(&a, &b)| {
            assert!(
                a == b || a == 1 || b == 1,
                "float_matmul: batch {lb:?} vs {rb:?}"
            );
            a.max(b)
        })
        .collect();
    let expand = |t: HostBuffer, mut tail: Vec<usize>| -> Vec<f32> {
        let mut shape = batch.clone();
        shape.append(&mut tail);
        t.expand(burn_backend::Shape::from(shape))
            .into_data()
            .to_vec::<f32>()
            .expect("F32 input")
    };
    let a = expand(lhs.into_host(), vec![m, k]);
    let b = expand(rhs.into_host(), vec![k, n]);
    let count: usize = batch.iter().product();
    let mut out = Vec::with_capacity(count * m * n);
    for i in 0..count {
        let c = crate::server::matmul(
            device,
            &a[i * m * k..(i + 1) * m * k],
            &b[i * k * n..(i + 1) * k * n],
            [m, k, n],
        );
        out.extend_from_slice(&c);
    }
    let mut shape = batch;
    shape.extend([m, n]);
    TtTensor::new(HostBuffer::from_data(TensorData::new(out, shape)), device)
}

/// `[.., m, k] @ [1, .., 1, k, n]` -- a Linear over a rank-N input, whose
/// weight Burn's `linear` unsqueezes to the input's rank -- as one matrix
/// product: the batch folds into the rows, `[prod(..) m, k] @ [k, n]`,
/// exactly the product per batch element, and the reshapes on either side
/// are views of resident data (`stored_dims`). On the device whenever the
/// rank-2 product is; `None` when the rhs has a real batch (B6).
fn folded_matmul(lhs: &TtTensor, rhs: &TtTensor) -> Option<TtTensor> {
    use burn_backend::Shape;
    let (ls, rs) = (lhs.shape().to_vec(), rhs.shape().to_vec());
    if ls.len() < 2 || rs.len() < 2 || ls.len().max(rs.len()) == 2 {
        return None;
    }
    if rs[..rs.len() - 2].iter().any(|&b| b != 1) {
        return None;
    }
    let (k, n) = (rs[rs.len() - 2], rs[rs.len() - 1]);
    if ls[ls.len() - 1] != k {
        return None;
    }
    let rows: usize = ls[..ls.len() - 1].iter().product();
    let mut out = vec![1; rs.len().saturating_sub(ls.len())];
    out.extend_from_slice(&ls[..ls.len() - 1]);
    out.push(n);
    let a = float_reshape(lhs.clone(), Shape::new([rows, k]));
    let b = float_reshape(rhs.clone(), Shape::new([k, n]));
    Some(float_reshape(float_matmul(a, b), Shape::from(out)))
}

/// A batched matmul of resident operands, or views of them -- attention's
/// heads, `K^T` -- on the card: each batch element's operands a block of
/// its operand's buffer, read where it lies, the products stacked into
/// one `[batch m, n]` buffer (`Session::matmul_dram_batched`). Operands
/// still on the host are uploaded, as the 2-D path does. `None` -- the
/// host-staged path -- when a batch dimension broadcasts other than
/// from 1, the last two dimensions of an operand are not a block of its
/// buffer, or its blocks are neither whole tiles nor whole rows of it
/// (`Strided::matrix_blocks`).
pub(crate) fn batched_matmul(lhs: &TtTensor, rhs: &TtTensor) -> Option<TtTensor> {
    let plan = batched_plan(lhs, rhs)?;
    let (id, dims) =
        crate::server::matmul_dram_batched(lhs.device, plan.a, plan.b, plan.items, plan.mkn);
    let mut shape = plan.batch;
    shape.extend([plan.mkn[0], plan.mkn[2]]);
    Some(device_result_shaped(
        lhs.device,
        id,
        dims,
        burn_backend::Shape::from(shape),
        DType::F32,
    ))
}

/// What [`batched_matmul`] submits: the operands' buffers, a pair of
/// blocks a product, `[m, k, n]`, and the broadcast batch dimensions.
pub(crate) struct BatchedPlan {
    pub(crate) a: crate::BufferId,
    pub(crate) b: crate::BufferId,
    pub(crate) items: Vec<(crate::Block, crate::Block)>,
    pub(crate) mkn: [usize; 3],
    pub(crate) batch: Vec<usize>,
}

/// [`batched_matmul`]'s plan for `lhs @ rhs`, or `None` where it takes
/// another path.
pub(crate) fn batched_plan(lhs: &TtTensor, rhs: &TtTensor) -> Option<BatchedPlan> {
    let (mkn, batch) = batched_dims(lhs, rhs)?;
    let (a, ba) = operand_blocks(lhs, &batch)?;
    let (b, bb) = operand_blocks(rhs, &batch)?;
    Some(BatchedPlan {
        a,
        b,
        items: ba.into_iter().zip(bb).collect(),
        mkn,
        batch,
    })
}

/// `[m, k, n]` and the broadcast batch dimensions of [`batched_plan`]'s `lhs @ rhs`, where
/// it takes them (the operands' dtypes and shapes), before any operand is laid out.
pub(crate) fn batched_dims(lhs: &TtTensor, rhs: &TtTensor) -> Option<([usize; 3], Vec<usize>)> {
    let device = lhs.device;
    let (ls, rs) = (lhs.shape().to_vec(), rhs.shape().to_vec());
    let rank = ls.len().max(rs.len());
    if rank <= 2 || ls.len() < 2 || rs.len() < 2 || !crate::server::supports_dram(device) {
        return None;
    }
    // A BF16 `B` (a BF16 KV cache's keys or values) is read as it lies, the product over its
    // exact values with an F32 result: bit for bit the widened `B`'s.
    let wide_rhs = rhs.dtype() == DType::BF16
        && rhs.is_storable()
        && rhs.storage_format() == crate::storage::StorageFormat::F32;
    if !(lhs.is_stored_f32() && (rhs.is_stored_f32() || wide_rhs)) {
        return None;
    }
    let (m, k, n) = (ls[ls.len() - 2], ls[ls.len() - 1], rs[rs.len() - 1]);
    if rs[rs.len() - 2] != k {
        return None;
    }
    let lead = |s: &[usize]| -> Vec<usize> {
        let mut v = vec![1; rank - s.len()];
        v.extend_from_slice(&s[..s.len() - 2]);
        v
    };
    let (la, lb) = (lead(&ls), lead(&rs));
    let batch: Vec<usize> = la
        .iter()
        .zip(&lb)
        .map(|(&a, &b)| (a == b || a == 1 || b == 1).then_some(a.max(b)))
        .collect::<Option<_>>()?;
    Some(([m, k, n], batch))
}

/// The buffer a batched matmul reads `t` from, and `t`'s block for each
/// index of `batch` (`Strided::matrix_blocks`). A view whose matrices are
/// not blocks of its buffer is made plain first, once: grouped-query
/// attention's `q`, heads laid along a projection's row and regrouped
/// `[kv, groups, d]`, whose groups' rows lie along the buffer's columns.
pub(crate) fn operand_blocks(
    t: &TtTensor,
    batch: &[usize],
) -> Option<(crate::BufferId, Vec<crate::Block>)> {
    let shape = t.shape().to_vec();
    let v = t.as_strided().or_else(|| {
        t.to_dram();
        t.as_strided()
    })?;
    // A half operand's blocks are read where they lie, as whole tiles of its buffer: no row
    // gather moves two-byte rows into padded blocks (`Session::matmul_dram_batched_with`).
    let whole = |v: &crate::views::Strided, blocks: &[crate::Block]| {
        !crate::tensor::is_half(t.dtype())
            || blocks
                .iter()
                .all(|b| half_block_fits(v, b, &shape[shape.len() - 2..]))
    };
    if let Some(blocks) = v.matrix_blocks(&shape, batch) {
        return whole(&v, &blocks).then_some((v.src.buffer.id, blocks));
    }
    if !t.is_view() {
        return None;
    }
    t.to_dram();
    let v = t.as_strided()?;
    let blocks = v.matrix_blocks(&shape, batch)?;
    whole(&v, &blocks).then_some((v.src.buffer.id, blocks))
}

/// Whether `block` of a `[r, c]` matrix (`dims`) starts on a tile of `v`'s buffer and ends on
/// one or at the buffer's edge (`tt_kernels::tensor::block_fits`).
fn half_block_fits(v: &crate::views::Strided, block: &crate::Block, dims: &[usize]) -> bool {
    let [rows, cols] = [v.src.buffer.rows, v.src.buffer.cols];
    let [er, ec] = if block.transposed {
        [dims[1], dims[0]]
    } else {
        [dims[0], dims[1]]
    };
    let [r0, c0] = block.at;
    let ends = |at: usize, extent: usize, edge: usize| {
        at + extent <= edge && ((at + extent) % 32 == 0 || at + extent == edge)
    };
    r0 % 32 == 0 && c0 % 32 == 0 && ends(r0, er, rows) && ends(c0, ec, cols)
}
