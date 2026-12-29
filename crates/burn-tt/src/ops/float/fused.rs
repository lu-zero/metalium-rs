//! Several element-wise ops as one, for the fusers and the layers built on them.

use super::*;

/// `exp(lhs - rhs)` in one SFPU pass (`kind_sfpu::SUB_EXP`), bit for bit the two ops: a
/// softmax's numerator, `rhs` its rows' maximum. Burn's composition where the pass does not
/// apply.
pub fn float_sub_exp(
    lhs: FloatTensor<TtBackend>,
    rhs: FloatTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    if let Some(t) = device_eltwise(
        tt_kernels::sfpu::ops::kind_sfpu::SUB_EXP,
        0.0,
        &lhs,
        Some(&rhs),
    ) {
        return t;
    }
    float_exp(float_sub(lhs, rhs))
}

/// Compound fused addition and ReLU (`relu(lhs + rhs)`) executed in a single SFPU pass.
pub fn float_add_relu(
    lhs: FloatTensor<TtBackend>,
    rhs: FloatTensor<TtBackend>,
) -> FloatTensor<TtBackend> {
    if let Some(t) = device_eltwise(
        tt_kernels::sfpu::ops::kind_sfpu::ADD_RELU,
        0.0,
        &lhs,
        Some(&rhs),
    ) {
        return t;
    }
    super::activation::relu(float_add(lhs, rhs))
}

/// `silu(x) * y` (`SILU_MUL`), or `x * sigmoid(x)` (`SILU`) without `y`, in one SFPU pass:
/// bit for bit `sigmoid(x)`, `float_mul(x, s)` and `float_mul(t, y)` on this backend, for
/// F32 operands of one shape where those run as SFPU ops (not the matrix element-wise
/// mode). `None` where they would not: the caller runs the separate ops, whose own paths
/// (widening, block-float storage, broadcasts) then apply.
pub fn float_silu_mul(x: &TtTensor, y: Option<&TtTensor>) -> Option<TtTensor> {
    use tt_kernels::sfpu::ops::kind_sfpu;
    let plain = |t: &TtTensor| {
        t.dtype() == DType::F32 && t.storage_format() == crate::storage::StorageFormat::F32
    };
    if !plain(x)
        || y.is_some_and(|y| !plain(y) || y.shape() != x.shape())
        || matches!(
            crate::server::elementwise_mode(x.device),
            crate::ElementwiseMode::Matrix { .. }
        )
    {
        return None;
    }
    let kind = if y.is_some() {
        kind_sfpu::SILU_MUL
    } else {
        kind_sfpu::SILU
    };
    device_eltwise(kind, 0.0, x, y)
}

/// `c + a * b` in one SFPU pass (`kind_sfpu::MUL_ADD`), bit for bit `float_mul` then
/// `float_add(c, product)` where those run as SFPU ops on plain F32 of one shape. `None`
/// elsewhere: the caller runs the separate ops.
pub fn float_mul_add(a: &TtTensor, b: &TtTensor, c: &TtTensor) -> Option<TtTensor> {
    use tt_kernels::sfpu::ops::kind_sfpu;
    let f32 = |t: &TtTensor| {
        t.dtype() == DType::F32 && t.storage_format() == crate::storage::StorageFormat::F32
    };
    // A `b` that broadcasts to `a` (RoPE's table over the heads) laid out as `a` is, by the
    // tile copies `float_mul` makes and keeps beside it (`relaid`): the kernel then reads
    // three operands of one layout.
    let laid;
    let b = if b.shape() == a.shape() {
        b
    } else {
        let v = a.as_strided()?;
        laid = super::relaid(b, &a.shape().to_vec(), &v.strides)?;
        &laid
    };
    if !f32(a)
        || !f32(b)
        || !f32(c)
        || c.shape() != a.shape()
        || matches!(
            crate::server::elementwise_mode(a.device),
            crate::ElementwiseMode::Matrix { .. }
        )
    {
        return None;
    }
    let op = tt_kernels::tensor::Eltwise {
        kind: kind_sfpu::MUL_ADD,
        scalar: 0.0,
        scalar2: 0.0,
    };
    device_op(op, a, Some(b), Some(c))
}

/// One element-wise op of `kind` with its `scalars` over `args` (one to three, one shape):
/// an SFPU kind or an interned chain (`tt_kernels::sfpu::chain`), only on plain F32 operands
/// in `ElementwiseMode::Sfpu`, where it is bit for bit the ops it stands for. `None` elsewhere:
/// the caller runs those ops.
pub fn float_eltwise_f32(kind: u32, scalars: [f32; 2], args: &[&TtTensor]) -> Option<TtTensor> {
    float_eltwise_f32_as(kind, scalars, args, None)
}

/// [`float_eltwise_f32`], its result rounded once to `out` as [`device_op_as`] does.
pub fn float_eltwise_f32_as(
    kind: u32,
    scalars: [f32; 2],
    args: &[&TtTensor],
    out: Option<DType>,
) -> Option<TtTensor> {
    let (&a, rest) = args.split_first()?;
    let plain = |t: &&TtTensor| {
        t.dtype() == DType::F32
            && t.storage_format() == crate::storage::StorageFormat::F32
            && t.shape() == a.shape()
            && t.device == a.device
    };
    if rest.len() > 2
        || !args.iter().all(plain)
        || !matches!(
            crate::server::elementwise_mode(a.device),
            crate::ElementwiseMode::Sfpu
        )
    {
        return None;
    }
    let op = tt_kernels::tensor::Eltwise {
        kind,
        scalar: scalars[0],
        scalar2: scalars[1],
    };
    device_op_as(op, a, rest.first().copied(), rest.get(1).copied(), out)
}

/// An element-wise chain (`tt_kernels::sfpu::chain`) past one shape, its result `out`'s
/// shape (roadmap G2.2): a chain with a row sum over the rows of one tile row (`[.., r, c]`
/// to `[.., 1, c]`, the operands read before the sum `r` rows, those read after it one), or a
/// two-operand chain whose second operand is a column of the first's matrix
/// (`tt_kernels::sfpu::ops::Broadcast::Col`). Only on plain F32 operands in
/// `ElementwiseMode::Sfpu`, where it is bit for bit the ops it stands for; `None` elsewhere
/// (the caller runs those ops).
pub fn float_chain_f32(
    kind: u32,
    args: &[&TtTensor],
    out: burn_backend::Shape,
) -> Option<TtTensor> {
    let (&a, _) = args.split_first()?;
    let device = a.device;
    let plain = |t: &&TtTensor| {
        t.dtype() == DType::F32
            && t.storage_format() == crate::storage::StorageFormat::F32
            && t.device == device
            && t.is_storable()
    };
    if args.len() > 3
        || !args.iter().all(plain)
        || !crate::server::supports_dram(device)
        || !matches!(
            crate::server::elementwise_mode(device),
            crate::ElementwiseMode::Sfpu
        )
    {
        return None;
    }
    let chain = tt_kernels::sfpu::chain::get(kind)?;
    if chain.inputs() != args.len() {
        return None;
    }
    let stored = |t: &TtTensor| crate::tensor::stored_dims(&t.shape().to_vec());
    let dims: Vec<[usize; 2]> = args.iter().map(|t| stored(t)).collect::<Option<_>>()?;
    let cols = dims[0][1];
    let reduction = chain.reduces();
    match &reduction {
        Some(r) => {
            let fits = dims
                .iter()
                .enumerate()
                .all(|(k, &d)| d == [if r.before[k] { r.rows as usize } else { 1 }, cols]);
            if !fits || crate::tensor::stored_dims(&out.to_vec())? != [1, cols] {
                return None;
            }
        }
        None => {
            let same = args.iter().all(|t| t.shape() == a.shape());
            let column = args.len() == 2
                && dims[1] == [dims[0][0], 1]
                && broadcast_shape(&a.shape().to_vec(), &args[1].shape().to_vec())
                    .is_some_and(|s| s == a.shape().to_vec());
            if !(same || column) || out != a.shape() {
                return None;
            }
        }
    }
    // Held until the op is queued: a transposed view's copy is freed when dropped.
    let drams: Vec<_> = args.iter().map(|t| plain_dram(t)).collect();
    let ids: Vec<_> = drams.iter().map(|d| d.buffer.id).collect();
    let op = tt_kernels::tensor::Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    };
    let (id, got) = crate::server::chain_op(
        device,
        op,
        ids[0],
        ids.get(1).copied(),
        ids.get(2).copied(),
        [if reduction.is_some() { 1 } else { dims[0][0] }, cols],
    );
    drop(drams);
    Some(device_result_shaped(device, id, got, out, DType::F32))
}

/// Whether [`float_l2_clip`] runs on `x`: F32 stored as F32 on a device with GDDR, the
/// element-wise ops on the SFPU, a row that fits a job, and a bound that is a number.
pub fn l2_clip_applies(x: &TtTensor, cap: f32) -> bool {
    let shape = x.shape().to_vec();
    x.dtype() == DType::F32
        && x.storage_format() == crate::storage::StorageFormat::F32
        && !shape.is_empty()
        && !shape.contains(&0)
        && !cap.is_nan()
        && x.is_storable()
        && crate::server::supports_dram(x.device)
        && !matches!(
            crate::server::elementwise_mode(x.device),
            crate::ElementwiseMode::Matrix { .. }
        )
        && tt_kernels::sfpu::norm::fits(shape[shape.len() - 1])
}

/// An L2 clip, `x min(scale / (|x| + eps), cap)` with `|x|` the L2 norm over the last
/// dimension, as one call (`Session::l2_clip`): the factor in one kernel
/// (`tt_kernels::sfpu::norm::Statistic::L2Clip`) and the product by it, one op on a decode
/// step's heads (`tt_kernels::tensor::row_statistic_apply`), else two. Bit for bit
/// `float_mul(x, x)`, `float_sum_dim`, `float_sqrt`, `float_add_scalar(eps)`, `float_recip`,
/// `float_mul_scalar(scale)`, `float_greater_elem(cap)`, `float_mask_fill(cap)` and `float_mul`
/// on this backend (Burn's `clamp_max` as burn-fusion lowers it), where those run as SFPU ops
/// on F32 and a row fits one job. `None` where they would not: the caller runs the separate
/// ops.
pub fn float_l2_clip(x: &TtTensor, eps: f32, scale: f32, cap: f32) -> Option<TtTensor> {
    if !l2_clip_applies(x, cap) {
        return None;
    }
    let d = plain_dram(x);
    let (id, dims) = crate::server::l2_clip(x.device, d.buffer.id, eps, scale, cap);
    Some(device_result_shaped(
        x.device,
        id,
        dims,
        x.shape(),
        DType::F32,
    ))
}

/// Burn's `RmsNorm` without its scale, `x / sqrt(mean(x x) + eps)` over the last dimension,
/// as two ops: the statistic in one kernel (`tt_kernels::sfpu::norm`), then `float_div` by
/// it. Bit for bit `float_mul(x, x)`, `float_mean_dim`, `float_add_scalar(eps)`, `float_sqrt`
/// and `float_div` on this backend, where those run as SFPU ops on F32 (not the matrix
/// element-wise mode) and a row fits one job. `None` where they would not: the caller runs
/// the separate ops.
pub fn float_rms_norm(x: &TtTensor, eps: f32) -> Option<TtTensor> {
    let shape = x.shape().to_vec();
    let cols = *shape.last()?;
    if x.dtype() != DType::F32
        || x.storage_format() != crate::storage::StorageFormat::F32
        || shape.contains(&0)
        || !x.is_storable()
        || !crate::server::supports_dram(x.device)
        || matches!(
            crate::server::elementwise_mode(x.device),
            crate::ElementwiseMode::Matrix { .. }
        )
        || !norm::takes_width(x, cols, cols)
    {
        return None;
    }
    // The statistic and the division as one op where the session can
    // (`Session::rms_norm`), else the two: bit for bit either way.
    let d = plain_dram(x);
    let (id, dims) = crate::server::rms_norm(x.device, d.buffer.id, None, eps);
    Some(device_result_shaped(
        x.device,
        id,
        dims,
        burn_backend::Shape::from(shape),
        DType::F32,
    ))
}
