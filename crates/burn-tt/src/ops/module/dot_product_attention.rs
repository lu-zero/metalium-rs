//! Burn's scaled dot-product attention: a decode step's rows as one op, or a composition
//! whose scores stay in the products' own tile rows.

use super::*;

/// Pinned Burn's attention ordering, with replayable causal geometry.
/// BF16 inputs widen once; every intermediate remains F32 until the output.
///
/// An F32 query over BF16 keys and values (a BF16 KV cache, [`crate::attention_wide`]) is
/// computed over the keys' and values' exact values with an F32 result, bit for bit the
/// attention of the widened keys and values: the products read them where they lie
/// (`SrcRoute::Edges`), and they are widened only where no product does.
pub fn attention(
    query: TtTensor,
    key: TtTensor,
    value: TtTensor,
    mask: Option<TtTensor>,
    attn_bias: Option<TtTensor>,
    options: burn_backend::ops::AttentionModuleOptions,
) -> TtTensor {
    let wide =
        query.dtype() == DType::F32 && key.dtype() == DType::BF16 && value.dtype() == DType::BF16;
    let dtype = match wide {
        true => DType::F32,
        false => float_compute_dtype(&[&query, &key, &value]),
    };
    let qs = query.shape().to_vec();
    let ks = key.shape().to_vec();
    let vs = value.shape().to_vec();
    assert!(
        qs.len() == 4 && ks.len() == 4 && vs.len() == 4,
        "attention requires rank four"
    );
    assert_eq!(qs[3], ks[3], "attention head dimensions differ");
    assert_eq!(ks[2], vs[2], "attention key/value sequence lengths differ");
    assert!(
        !qs.contains(&0) && !ks.contains(&0) && !vs.contains(&0),
        "attention requires nonempty inputs"
    );
    assert_eq!(query.device, key.device, "attention devices differ");
    assert_eq!(query.device, value.device, "attention devices differ");
    if let Some(cap) = options.softcap {
        assert!(cap > 0.0, "softcap must be positive");
    }
    let device = query.device;
    let scale = options.scale.unwrap_or_else(|| 1.0 / (qs[3] as f64).sqrt());
    // Each stage's jobs are charged to a part of `attention` of its own
    // (`report::part`), so a report says which of them the cost is.
    let part = crate::report::part;
    let (query, key, value) = match wide {
        true => (query, key, value),
        false => {
            let _part = part("attention/widen");
            (
                float_compute_input(query),
                float_compute_input(key),
                float_compute_input(value),
            )
        }
    };
    if mask.is_none() && attn_bias.is_none() {
        if let Some(out) = padded_attention(&query, &key, &value, &options, scale) {
            let _part = part("attention/narrow");
            return cast_native(out, dtype);
        }
    }
    if let (Some(m), None, None, false) = (&mask, &attn_bias, options.softcap, options.is_causal) {
        if let Some(out) = {
            let _part = part("attention/rows");
            attention_rows(&query, &key, &value, m, scale)
        } {
            let _part = part("attention/narrow");
            return cast_native(out, dtype);
        }
    }
    let scores = {
        let _part = part("attention/qk");
        wide_product(query, float::float_transpose(key))
    };
    if let Some(mask) = &mask {
        assert_eq!(device, mask.device, "attention mask device differs");
    }
    // The caller's mask, then the causal one: with no softcap between them, the scale and the
    // first are one pass.
    let mut causal = options.is_causal.then(|| causal_mask(device, &qs, &ks));
    let mask = mask.or_else(|| causal.take());
    // One mask and nothing between the scale and the softmax: the scale, the mask and the
    // softmax as one op over each row, where it takes the shapes.
    if let (Some(m), None, None, None) = (&mask, options.softcap, &causal, &attn_bias) {
        let probabilities = {
            let _part = part("attention/softmax");
            softmax_rows(&scores, m, scale)
        };
        if let Some(probabilities) = probabilities {
            let out = {
                let _part = part("attention/pv");
                wide_product(probabilities, value)
            };
            let _part = part("attention/narrow");
            return cast_native(out, dtype);
        }
    }
    let (mut scores, mask) = match (mask, options.softcap) {
        (Some(mask), None) => {
            let _part = part("attention/scale");
            let scores =
                float::float_scale_mask_fill(scores, scale.into(), mask, f32::NEG_INFINITY.into());
            (scores, None)
        }
        (mask, softcap) => {
            let _part = part("attention/scale");
            let mut scores = float::float_mul_scalar(scores, scale.into());
            if let Some(cap) = softcap {
                scores = float::float_mul_scalar(
                    float::float_tanh(float::float_div_scalar(scores, cap.into())),
                    cap.into(),
                );
            }
            (scores, mask)
        }
    };
    let _part = part("attention/mask");
    for mask in [mask, causal].into_iter().flatten() {
        scores = float::float_mask_fill(scores, mask, f32::NEG_INFINITY.into());
    }
    if let Some(bias) = attn_bias {
        assert_eq!(device, bias.device, "attention bias device differs");
        assert_eq!(dtype, bias.dtype(), "attention bias dtype differs");
        scores = float::float_add(scores, float_compute_input(bias));
    }
    drop(_part);
    let probabilities = {
        let _part = part("attention/softmax");
        let max = float::reduce_clamp_min(
            scores.clone(),
            tt_kernels::sfpu::reduce::ReduceOp::Max,
            3,
            -f32::MAX,
        );
        let exp = float::float_sub_exp(scores, max);
        let sum = float::reduce_clamp_min(
            exp.clone(),
            tt_kernels::sfpu::reduce::ReduceOp::Sum,
            3,
            f32::MIN_POSITIVE,
        );
        float::float_div(exp, sum)
    };
    let out = {
        let _part = part("attention/pv");
        wide_product(probabilities, value)
    };
    let _part = part("attention/narrow");
    cast_native(out, dtype)
}

/// `a @ b` for an F32 `a` and a `b` of F32 or BF16 (attention's keys or values over a BF16
/// cache): a BF16 `b` read as it lies by the batched product, else widened once (bit for bit
/// the same product).
fn wide_product(a: TtTensor, b: TtTensor) -> TtTensor {
    if b.dtype() != DType::BF16 {
        return float::float_matmul(a, b);
    }
    if let Some(t) = float::batched_matmul(&a, &b) {
        return t;
    }
    let b = {
        let _part = crate::report::part("attention/widen");
        cast_native(b, DType::F32)
    };
    float::float_matmul(a, b)
}

/// The bottom-right causal mask of `[b, h, sq, _]` queries over
/// `[_, _, sk, _]` keys (`true` where a key is later than the query's
/// position, offset by `sk - sq`), laid out as the scores are -- each
/// `[sq, sk]` block repeated for every batch and head, so `mask_fill` needs
/// no broadcast copy -- and kept for the attachment
/// (`nhwc::cached_metadata`): a decode loop's prefill, and every layer of
/// it, makes it once. Past a million elements only one block is kept and
/// `mask_fill` broadcasts it.
fn causal_mask(device: TtDevice, qs: &[usize], ks: &[usize]) -> TtTensor {
    const WHOLE: usize = 1 << 20;
    let [sq, sk] = [qs[2], ks[2]];
    let count = if qs[0] * qs[1] * sq * sk <= WHOLE {
        qs[0] * qs[1]
    } else {
        1
    };
    let shape = if count == 1 {
        [1, 1, sq, sk]
    } else {
        [qs[0], qs[1], sq, sk]
    };
    causal_blocks(device, count, [sq, sk], sq, shape.into())
}

/// `count` causal `[sq, sk]` blocks, each from a row `stride` past the
/// last (rows past `sq` in a block unmasked), as a tensor of `shape`, kept
/// for the attachment.
fn causal_blocks(
    device: TtDevice,
    count: usize,
    [sq, sk]: [usize; 2],
    stride: usize,
    shape: Shape,
) -> TtTensor {
    let offset = sk as i128 - sq as i128;
    let block = move || {
        (0..stride).flat_map(move |r| {
            (0..sk).map(move |c| u32::from(r < sq && c as i128 > r as i128 + offset))
        })
    };
    let bool_dtype = burn_backend::get_device_settings::<TtBackend>(&device).bool_dtype;
    nhwc::cached_metadata(
        device,
        "attention causal mask",
        vec![count, sq, sk, stride],
        [count * stride, sk],
        shape,
        bool_dtype.into(),
        || (0..count).flat_map(|_| block()).collect(),
    )
}

/// Attention whose scores never leave the products' own tile rows: `Q K^T`
/// leaves each head's `[m, sk]` block from a tile row of its own (a plain
/// `[heads mt 32, sk]` tensor, the rows past `m` in each block those of `Q`'s
/// zero padding), the scale, causal mask and softmax run on that tensor
/// row by row, and `P V` reads it in place and stacks the heads' rows once
/// (`Session::matmul_dram_batched_with`). Each row's arithmetic is the
/// composition's, in its order, so the result is the same bits; what is
/// saved is the gather that stacks the scores and the one that pads them
/// again for `P V`. `None` (the composition) for a mesh, a matmul mode
/// other than `Fast`, a mask or bias (the caller's), a causal mask past a
/// million elements, or where padding would grow the scores by more than a
/// quarter (one query a head: 32 rows for 1).
/// Attention for a few query rows a key/value head under one mask row -- a decode step's --
/// as one op (`Session::attention_rows`): bit for bit the composition below, a head's
/// scores, softmax and `P V` on one unit with nothing in GDDR between them. `None` where
/// it does not apply: the composition runs.
fn attention_rows(
    query: &TtTensor,
    key: &TtTensor,
    value: &TtTensor,
    mask: &TtTensor,
    scale: f64,
) -> Option<TtTensor> {
    use tt_kernels::attention::{fits_as, Item};
    use tt_kernels::tensor::Elem;
    let device = query.device;
    // F32 keys and values, or BF16 ones (a BF16 KV cache) read as they lie.
    let kv = match (key.dtype(), value.dtype()) {
        (DType::F32, DType::F32) => Elem::F32,
        (DType::BF16, DType::BF16) => Elem::BF16,
        _ => return None,
    };
    let fits = |dims, r0| fits_as(dims, r0, kv);
    if !ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed)
        || crate::matmul_mode::effective(device) != crate::MatmulMode::Fast
        || crate::matmul_mode::fidelity_override().is_some()
        || !crate::server::supports_batched_layout(device)
    {
        return None;
    }
    let (qs, ks, vs, ms) = (
        query.shape().to_vec(),
        key.shape().to_vec(),
        value.shape().to_vec(),
        mask.shape().to_vec(),
    );
    let dims = [qs[2], qs[3], ks[2], vs[3]];
    let [m, d, l, dv] = dims;
    // One mask row for every query row of every head.
    if ms.len() != 4 || ms[..3].iter().any(|&x| x != 1) || ms[3] != l || !fits(dims, 0) {
        return None;
    }
    let key_t = float::float_transpose(key.clone());
    let mask_dram = plain_dram(mask);
    if [mask_dram.buffer.rows, mask_dram.buffer.cols] != [1, l] {
        return None;
    }
    let (mkn, batch) = float::batched_dims(query, &key_t)?;
    if mkn != [m, d, l] {
        return None;
    }
    // The queries read where they lie and the context written where they lay, where that is
    // a layout of its own: a batch's queries as RoPE leaves them, sequence `b` on row `b`,
    // whose context is then the projection's rows. Neither is repacked.
    if let Some((qv, rows)) = placed_rows(query, &batch, [m, d], dv) {
        if !fits(dims, 0) {
            return None;
        }
        let (kb, key_blocks) = float::operand_blocks(&key_t, &batch)?;
        let (vb, value_blocks) = float::operand_blocks(value, &batch)?;
        let items: Vec<Item> = rows
            .origins
            .iter()
            .zip(key_blocks.iter().zip(&value_blocks))
            .map(|(&q, (bk, bv))| {
                (bk.transposed && !bv.transposed).then_some(Item {
                    q,
                    k: bk.at,
                    v: bv.at,
                    o: q,
                })
            })
            .collect::<Option<_>>()?;
        let place = tt_kernels::attention::Placement {
            q_step: rows.step,
            o_step: rows.step,
            out: [qv.src.buffer.rows, qv.src.buffer.cols],
        };
        let (id, out_dims) = crate::server::attention_rows(
            device,
            [qv.src.buffer.id, kb, vb, mask_dram.buffer.id],
            items,
            place,
            dims,
            scale as f32,
            None,
        );
        let out = device_view(device, id, out_dims, None, DType::F32)
            .to_dram()
            .clone();
        return Some(TtTensor::view(
            crate::views::Strided {
                src: out,
                base: qv.base,
                strides: qv.strides,
            },
            Shape::new([qs[0], qs[1], m, dv]),
            DType::F32,
            device,
        ));
    }
    let qk = float::batched_plan(query, &key_t)?;
    let (vb, value_blocks) = float::operand_blocks(value, &qk.batch)?;
    if value_blocks.len() != qk.items.len() {
        return None;
    }
    let items: Vec<Item> = qk
        .items
        .iter()
        .zip(&value_blocks)
        .enumerate()
        .map(|(i, ((bq, bk), bv))| {
            (!bq.transposed && bk.transposed && !bv.transposed && fits(dims, bq.at[0] % 32))
                .then_some(Item::stacked(i, m, dv, bq.at, bk.at, bv.at))
        })
        .collect::<Option<_>>()?;
    let place = tt_kernels::attention::Placement::stacked(items.len(), m, dv);
    let (id, out_dims) = crate::server::attention_rows(
        device,
        [qk.a, qk.b, vb, mask_dram.buffer.id],
        items,
        place,
        dims,
        scale as f32,
        None,
    );
    // The heads' rows in row-major order along one row: `[b, heads, m, dv]` viewed over it,
    // so the context's `swap_dims(1, 2).reshape([b, t, heads dv])` is the row itself.
    let out = device_view(device, id, out_dims, None, DType::F32)
        .to_dram()
        .clone();
    Some(TtTensor::view(
        crate::views::Strided {
            src: out,
            base: [0, 0],
            strides: vec![[0, qs[1] * m * dv], [0, m * dv], [0, dv], [0, 1]],
        },
        Shape::new([qs[0], qs[1], m, dv]),
        DType::F32,
        device,
    ))
}

/// Where [`attention_rows`] reads each head's query rows: the first row of each index of
/// `batch` and the step from one row to the next.
struct PlacedRows {
    origins: Vec<[usize; 2]>,
    step: [usize; 2],
}

/// `query` (`[b, heads, m, d]`, F32) as rows of its buffer read where they lie, and its view,
/// where the context can be laid out as the queries are (`d == dv`): each row whole tiles of
/// columns at any row, and the rows covering the buffer once, so the context written there
/// is a whole matrix of the buffer's shape with no element left unwritten and no two heads'
/// rows on one place (no batch dimension broadcast). `None` otherwise: the heads' blocks are
/// then made plain and stacked (`batched_plan`).
fn placed_rows(
    query: &TtTensor,
    batch: &[usize],
    [m, d]: [usize; 2],
    dv: usize,
) -> Option<(crate::views::Strided, PlacedRows)> {
    let shape = query.shape().to_vec();
    if d != dv || !query.is_stored_f32() || shape.len() != 4 || batch.len() != 2 {
        return None;
    }
    let v = query.as_strided()?;
    if v.strides[3] != [0, 1] || (0..2).any(|k| shape[k] != batch[k]) {
        return None;
    }
    let [rows, cols] = [v.src.buffer.rows, v.src.buffer.cols];
    let step = if m == 1 { [1, 0] } else { v.strides[2] };
    let origins: Vec<[usize; 2]> = (0..batch[0] * batch[1])
        .map(|flat| {
            let [b0, b1] = [flat / batch[1], flat % batch[1]];
            [
                v.base[0] + b0 * v.strides[0][0] + b1 * v.strides[1][0],
                v.base[1] + b0 * v.strides[0][1] + b1 * v.strides[1][1],
            ]
        })
        .collect();
    let mut at: Vec<[usize; 2]> = origins
        .iter()
        .flat_map(|o| (0..m).map(move |r| [o[0] + r * step[0], o[1] + r * step[1]]))
        .collect();
    at.sort_unstable();
    let whole = at.len() * d == rows * cols
        && at
            .iter()
            .all(|&[r, c]| r < rows && c % 32 == 0 && c + d <= cols)
        && at
            .windows(2)
            .all(|w| w[0][0] != w[1][0] || w[0][1] + d <= w[1][1]);
    whole.then_some((v, PlacedRows { origins, step }))
}

/// `softmax(scale scores, masked)` over the last dimension as one op
/// (`Session::softmax_rows`): bit for bit the scale and mask (`SCALE_MASK_FILL`), the clamped
/// maximum, `SUB_EXP`, the clamped sum and `DIV` the composition runs, with the scores read
/// three times instead of eleven and no row too long. `mask` is the scores' shape or a block of
/// whole tile rows repeated down them ([`block_of`]). `None` where it does not apply: F32
/// scores and a `Bool` mask, whole tiles, SFPU element-wise ops (not the matrix mode).
fn softmax_rows(scores: &TtTensor, mask: &TtTensor, scale: f64) -> Option<TtTensor> {
    let device = scores.device;
    let when = SoftmaxRows::from_stored(SOFTMAX_ROWS.load(std::sync::atomic::Ordering::Relaxed));
    if when == SoftmaxRows::Off
        || !scores.is_storable()
        || !mask.is_storable()
        || scores.elem() != Some(Elem::F32)
        || mask.elem() != Some(Elem::Bool)
        || mask.device != device
        || !crate::server::supports_dram(device)
        || matches!(
            crate::server::elementwise_mode(device),
            crate::ElementwiseMode::Matrix { .. }
        )
    {
        return None;
    }
    let (ss, ms) = (scores.shape().to_vec(), mask.shape().to_vec());
    let ([xr, xc], [yr, yc]) = (
        crate::tensor::stored_dims(&ss)?,
        crate::tensor::stored_dims(&ms)?,
    );
    if !(ms == ss || block_of(&ss, &ms))
        || xc != yc
        || [xr, xc, yr].iter().any(|d| d % 32 != 0 || *d == 0)
        || xr % yr != 0
    {
        return None;
    }
    // Auto: only where the composition's clamped reductions would not run as one pass.
    let clamp = (kind_sfpu::CLAMP_MIN, (-f32::MAX).to_bits());
    if when == SoftmaxRows::Auto
        && tt_kernels::tensor::reduce_then_fits(
            tt_kernels::sfpu::reduce::ReduceOp::Max,
            tt_kernels::sfpu::reduce::Axis::Cols,
            [xr, xc],
            Some(clamp),
        )
    {
        return None;
    }
    let (dx, dm) = (plain_dram(scores), plain_dram(mask));
    let (id, dims) = crate::server::softmax_rows(device, dx.buffer.id, dm.buffer.id, scale as f32);
    Some(device_result_shaped(
        device,
        id,
        dims,
        scores.shape(),
        DType::F32,
    ))
}

fn padded_attention(
    query: &TtTensor,
    key: &TtTensor,
    value: &TtTensor,
    options: &burn_backend::ops::AttentionModuleOptions,
    scale: f64,
) -> Option<TtTensor> {
    use tt_kernels::session::BatchedLayout;
    let device = query.device;
    if crate::matmul_mode::effective(device) != crate::MatmulMode::Fast
        || crate::matmul_mode::fidelity_override().is_some()
        || !crate::server::supports_batched_layout(device)
    {
        return None;
    }
    let part = crate::report::part;
    let key_t = float::float_transpose(key.clone());
    let qk = float::batched_plan(query, &key_t)?;
    let [m, _, sk] = qk.mkn;
    let count = qk.items.len();
    // One product is never padded (`matmul_dram_batched_with`).
    let stride = if count == 1 { m } else { m.div_ceil(32) * 32 };
    if 4 * count * stride > 5 * (count * m).div_ceil(32) * 32 {
        return None;
    }
    let (vb, value_blocks) = float::operand_blocks(value, &qk.batch)?;
    let dv = value.shape()[3];
    if value.shape()[2] != sk || value_blocks.len() != count {
        return None;
    }
    let rows = count * stride;
    if options.is_causal && count * stride * sk > 1 << 20 {
        return None;
    }
    let scores = {
        let _part = part("attention/qk");
        let (id, dims) = crate::server::matmul_dram_batched_layout(
            device,
            qk.a,
            qk.b,
            qk.items,
            qk.mkn,
            BatchedLayout {
                lhs_padded: false,
                stacked: false,
            },
        );
        device_result_shaped(device, id, dims, Shape::new([rows, sk]), DType::F32)
    };
    let causal = options
        .is_causal
        .then(|| causal_blocks(device, count, [m, sk], stride, Shape::new([rows, sk])));
    // With no softcap between them, the scale and the causal mask are one pass.
    let scores = match (causal, options.softcap) {
        (Some(mask), None) => {
            let _part = part("attention/scale");
            float::float_scale_mask_fill(scores, scale.into(), mask, f32::NEG_INFINITY.into())
        }
        (causal, softcap) => {
            let _part = part("attention/scale");
            let mut scores = float::float_mul_scalar(scores, scale.into());
            if let Some(cap) = softcap {
                scores = float::float_mul_scalar(
                    float::float_tanh(float::float_div_scalar(scores, cap.into())),
                    cap.into(),
                );
            }
            match causal {
                Some(mask) => {
                    let _part = part("attention/mask");
                    float::float_mask_fill(scores, mask, f32::NEG_INFINITY.into())
                }
                None => scores,
            }
        }
    };
    let probabilities = {
        let _part = part("attention/softmax");
        let max = float::reduce_clamp_min(
            scores.clone(),
            tt_kernels::sfpu::reduce::ReduceOp::Max,
            1,
            -f32::MAX,
        );
        let exp = float::float_sub_exp(scores, max);
        let sum = float::reduce_clamp_min(
            exp.clone(),
            tt_kernels::sfpu::reduce::ReduceOp::Sum,
            1,
            f32::MIN_POSITIVE,
        );
        float::float_div(exp, sum)
    };
    let _part = part("attention/pv");
    let p = probabilities.to_dram();
    if p.transposed || [p.buffer.rows, p.buffer.cols] != [rows, sk] {
        return None;
    }
    let items = value_blocks
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            (
                crate::Block {
                    at: [i * stride, 0],
                    transposed: false,
                },
                v,
            )
        })
        .collect();
    let (id, dims) = crate::server::matmul_dram_batched_layout(
        device,
        p.buffer.id,
        vb,
        items,
        [m, sk, dv],
        BatchedLayout {
            lhs_padded: true,
            stacked: true,
        },
    );
    let mut shape = qk.batch;
    shape.extend([m, dv]);
    let out = device_result_shaped(device, id, dims, Shape::from(shape), DType::F32);
    drop(probabilities);
    Some(out)
}
