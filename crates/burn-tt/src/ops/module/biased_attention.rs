//! Attention with an additive bias on the keys, one op each: sink logits, a flash-style attention's
//! block parts and whole rows, and bounded scores.

use super::*;

/// [`attention_rows`] with an additive bias and sink logits (`attention::Softmax::BiasSink`):
/// `query` `[b, h, m, d]` (a key/value head's query rows folded into `m`), `key`/`value`
/// `[b, h, l, d]`/`[b, h, l, dv]`, `mask` one `[l]` row for every query row, `bias`
/// `[b, h, m, l]` and `sink` `[b, h, m, 1]` row for row with the queries. `None` where it does
/// not apply.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_sinks_rows(
    query: &TtTensor,
    key: &TtTensor,
    value: &TtTensor,
    mask: &TtTensor,
    bias: &TtTensor,
    sink: &TtTensor,
    scale: f64,
) -> Option<TtTensor> {
    use tt_kernels::attention::{fits_with, Item, Placement, Softmax};
    use tt_kernels::tensor::Elem;
    let device = query.device;
    let kv = match (key.dtype(), value.dtype()) {
        (DType::F32, DType::F32) => Elem::F32,
        (DType::BF16, DType::BF16) => Elem::BF16,
        _ => return None,
    };
    if crate::matmul_mode::effective(device) != crate::MatmulMode::Fast
        || crate::matmul_mode::fidelity_override().is_some()
        || !crate::server::supports_batched_layout(device)
        || query.dtype() != DType::F32
        || bias.dtype() != DType::F32
        || sink.dtype() != DType::F32
        || [bias.device, sink.device, mask.device] != [device; 3]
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
    let rows = qs[0] * qs[1] * m;
    if ms.len() != 4
        || ms[..3].iter().any(|&x| x != 1)
        || ms[3] != l
        || bias.shape().to_vec() != [qs[0], qs[1], m, l]
        || sink.shape().to_vec() != [qs[0], qs[1], m, 1]
        || !fits_with(dims, 0, kv, Softmax::BiasSink)
    {
        return None;
    }
    // The queries, bias and sinks as stored, row for row: `[b h m, d]`, `[b h m, l]`, `[b h m, 1]`.
    let (dq, db, ds) = (plain_dram(query), plain_dram(bias), plain_dram(sink));
    let words = |x: &crate::tensor::DramRef, cols: usize| {
        x.buffer.storage == crate::storage::StorageFormat::F32
            && !x.transposed
            && [x.buffer.rows, x.buffer.cols] == [rows, cols]
    };
    // The sinks a column, or a row (a projection's output, `[1, b h m]`).
    let sink_row = ds.buffer.storage == crate::storage::StorageFormat::F32
        && !ds.transposed
        && [ds.buffer.rows, ds.buffer.cols] == [1, rows];
    if !words(&dq, d) || !words(&db, l) || !(words(&ds, 1) || sink_row) {
        return None;
    }
    let key_t = float::float_transpose(key.clone());
    let qk = float::batched_plan(query, &key_t)?;
    let (vb, value_blocks) = float::operand_blocks(value, &qk.batch)?;
    if qk.mkn != [m, d, l] || value_blocks.len() != qk.items.len() || qk.a != dq.buffer.id {
        return None;
    }
    let items: Vec<Item> = qk
        .items
        .iter()
        .zip(&value_blocks)
        .enumerate()
        .map(|(i, ((bq, bk), bv))| {
            (!bq.transposed
                && bk.transposed
                && !bv.transposed
                && bq.at == [i * m, 0]
                && fits_with(dims, bq.at[0] % 32, kv, Softmax::BiasSink))
            .then_some(Item::stacked(i, m, dv, bq.at, bk.at, bv.at))
        })
        .collect::<Option<_>>()?;
    let mask_dram = plain_dram(mask);
    if [mask_dram.buffer.rows, mask_dram.buffer.cols] != [1, l] {
        return None;
    }
    let (id, out_dims) = crate::server::attention_rows(
        device,
        [qk.a, qk.b, vb, mask_dram.buffer.id],
        items,
        Placement::stacked(qk.items.len(), m, dv),
        dims,
        scale as f32,
        Some([db.buffer.id, ds.buffer.id]),
    );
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

/// A flash-style attention's block part as one op (`Session::attention_partials`,
/// `tt_kernels::attention::Softmax::BiasPartials`): `query` `[b, kv, m, d]` (a key/value head's
/// `m = groups t` query rows folded), `key`/`value` `[b, kv, l, d]`/`[b, kv, l, dv]`, `mask`
/// `[1, 1, 1, l]`, `[1, 1, t, l]` or `[1, 1, m, l]` (as [`crate::attention_partials`]'), `bias`
/// `[b, kv, m, l]`; blocks of `lb` keys. The result `[o_b, m_b, l_b]`, each `[b kv groups, l / lb, t, _]` (`dv`, 1, 1 columns): views of one buffer. `None` where it
/// does not apply.
#[allow(clippy::too_many_arguments)]
/// [`super::attention_online`] on the card: the chains of `g` query heads (the most of 4, 2 and
/// 1 that divide the groups and fit L1), each a key/value head's tile row of positions against
/// every block in order.
pub(crate) fn attention_online_rows(
    query: &TtTensor,
    key: &TtTensor,
    value: &TtTensor,
    mask: &TtTensor,
    scale: f64,
    lb: usize,
    t: usize,
) -> Option<TtTensor> {
    use tt_kernels::attention::{online_fits, OnlineChain};
    let device = query.device;
    let (qs, ks, vs, ms) = (
        query.shape().to_vec(),
        key.shape().to_vec(),
        value.shape().to_vec(),
        mask.shape().to_vec(),
    );
    // Every refusal named and counted (`attention_fallbacks_named`, the composition charged to
    // `ATTENTION_COMPOSED`): a shape that misses the op is a cliff to see.
    let refuse = |why: &str| {
        fallback_named(format!(
            "online attention: {why}, queries {qs:?}, keys {ks:?}, values {vs:?}, mask {ms:?}"
        ));
        None
    };
    let kv_elem = match (key.dtype(), value.dtype()) {
        (DType::F32, DType::F32) => tt_kernels::tensor::Elem::F32,
        (DType::BF16, DType::BF16) => tt_kernels::tensor::Elem::BF16,
        (a, b) => return refuse(&format!("keys and values of {a:?} and {b:?}")),
    };
    // Its sums are another association than the composition's: the performance contract's.
    if !crate::numerics::reorders(device) {
        return refuse("the reference contract, which composes bit for bit");
    }
    if crate::matmul_mode::effective(device) != crate::MatmulMode::Fast
        || crate::matmul_mode::fidelity_override().is_some()
        || !crate::server::supports_batched_layout(device)
        || query.dtype() != DType::F32
        || [key.device, value.device, mask.device] != [device; 3]
    {
        return refuse("not the fast matmul mode, an F32 query, or one device");
    }
    let [b, kv, m, d] = [qs[0], qs[1], qs[2], qs[3]];
    let (l, dv) = (ks[2], vs[3]);
    if ks[..2] != [b, kv]
        || vs[..3] != [b, kv, l]
        || ks[3] != d
        || ms[..2] != [1, 1]
        || ms[3] != l
        || ![1, t].contains(&ms[2])
        || t == 0
        || t % 32 != 0
        || m % t != 0
        || lb == 0
        || l % lb != 0
    {
        return refuse(&format!(
            "shapes it does not take ({t} rows a head, blocks of {lb})"
        ));
    }
    let groups = m / t;
    let Some(g) = [4, 2, 1]
        .into_iter()
        .find(|&g| groups % g == 0 && online_fits([d, lb, dv], g, kv_elem))
    else {
        return refuse(&format!(
            "its heads and a block of {lb} keys do not fit L1 (head dims {d}, {dv})"
        ));
    };
    let rows = b * kv * m;
    let (dq, dm) = (plain_dram(query), plain_dram(mask));
    if dq.buffer.storage != crate::storage::StorageFormat::F32
        || dq.transposed
        || [dq.buffer.rows, dq.buffer.cols] != [rows, d]
        || [dm.buffer.rows, dm.buffer.cols] != [ms[2], l]
    {
        return refuse("the queries or the mask not laid as plain F32 rows");
    }
    let Some((kb, key_blocks)) = float::operand_blocks(key, &[b, kv]) else {
        return refuse("keys not in blocks it reads");
    };
    let Some((vb, value_blocks)) = float::operand_blocks(value, &[b, kv]) else {
        return refuse("values not in blocks it reads");
    };
    if key_blocks.iter().chain(&value_blocks).any(|x| x.transposed) {
        return refuse("transposed keys or values");
    }
    let nb = l / lb;
    let mut chains = Vec::with_capacity(b * kv * (t / 32) * (groups / g));
    for (i, (bk, bv)) in key_blocks.iter().zip(&value_blocks).enumerate() {
        for tr in (0..t).step_by(32) {
            for first in (0..groups).step_by(g) {
                let heads: Vec<usize> = (first..first + g).map(|h| i * m + h * t + tr).collect();
                chains.push(OnlineChain {
                    q: heads.clone(),
                    k: bk.at,
                    v: bv.at,
                    row: if ms[2] == 1 { 0 } else { tr },
                    blocks: (0..nb).map(|blk| blk * lb).collect(),
                    o: heads,
                    partial: None,
                });
            }
        }
    }
    let (id, out_dims) = crate::server::attention_online(
        device,
        [dq.buffer.id, kb, vb, dm.buffer.id],
        chains,
        [d, lb, dv],
        rows,
        scale as f32,
    );
    debug_assert_eq!(out_dims, [rows, dv]);
    let out = device_view(device, id, out_dims, None, DType::F32)
        .to_dram()
        .clone();
    Some(TtTensor::view(
        crate::views::Strided {
            src: out,
            base: [0, 0],
            strides: vec![[kv * m, 0], [m, 0], [1, 0], [0, 1]],
        },
        Shape::new([b, kv, m, dv]),
        DType::F32,
        device,
    ))
}

/// A segment of [`attention_bounded`]: keys, values and their bias.
pub(crate) type BoundedTensors = (TtTensor, TtTensor, Option<(TtTensor, BiasKind)>);

/// [`super::attention_bounded`] on the card: chains of as many items as fit L1 beside a block of
/// keys, an item a query head's tile row of positions. A chain's are of one key/value head, and of
/// one tile row where a mask has a column a position.
pub(crate) fn attention_bounded_rows(
    query: &TtTensor,
    segments: &[BoundedTensors],
    scale: f64,
) -> Option<TtTensor> {
    use tt_kernels::attention_bounded::{shape_of_rows, Bias, Block, Chain};
    /// A card's units, for the shape's estimate only: the session spreads over what there are.
    const UNITS: usize = 120;
    use tt_kernels::tensor::Elem;
    let device = query.device;
    let qs = query.shape().to_vec();
    let refuse = |why: &str| {
        let keys: Vec<_> = segments
            .iter()
            .map(|(k, v, b)| (k.shape(), v.shape(), b.as_ref().map(|(b, _)| b.shape())))
            .collect();
        fallback_named(format!(
            "bounded attention: {why}, queries {qs:?}, keys {keys:?}"
        ));
        None
    };
    if !crate::numerics::reorders(device) {
        return refuse("the reference contract");
    }
    let dtype = segments[0].0.dtype();
    let kv_elem = match dtype {
        DType::F32 => Elem::F32,
        DType::BF16 => Elem::BF16,
        _ => return refuse("keys that are neither F32 nor BF16"),
    };
    let mut parts = segments
        .iter()
        .flat_map(|(k, v, b)| [Some(k), Some(v), b.as_ref().map(|(b, _)| b)])
        .flatten();
    if crate::matmul_mode::effective(device) != crate::MatmulMode::Fast
        || crate::matmul_mode::fidelity_override().is_some()
        || !crate::server::supports_batched_layout(device)
        || query.dtype() != DType::F32
        || parts.any(|x| x.device != device || x.dtype() != dtype)
    {
        return refuse("not the fast matmul mode, an F32 query, or one device and dtype");
    }
    let [b, h, t, d] = [qs[0], qs[1], qs[2], qs[3]];
    let kv = segments[0].0.shape()[1];
    let dv = segments[0].1.shape()[3];
    let sound = |(k, v, bias): &BoundedTensors| {
        let l = k.shape()[2];
        k.shape().to_vec() == [b, kv, l, d]
            && v.shape().to_vec() == [b, kv, l, dv]
            && l > 0
            && l % 32 == 0
            && bias
                .as_ref()
                .is_none_or(|(x, kind)| x.shape().to_vec() == [l, kind.cols([b, t])])
    };
    if t == 0 || t % 32 != 0 || kv == 0 || h % kv != 0 || !segments.iter().all(sound) {
        return refuse("shapes it does not take");
    }
    let has = |kind: Option<BiasKind>| {
        let mut kinds = segments
            .iter()
            .filter_map(|(.., bias)| Some(bias.as_ref()?.1));
        kinds.any(|k| kind.is_none_or(|kind| k == kind))
    };
    if has(None) && (scale as f32) < tt_kernels::attention_bounded::MASKED_SCALE {
        return refuse("a mask at so small a scale");
    }
    // A kernel's rows read one column of every one-column bias: a sequence's own, or the first.
    if b > 1 && has(Some(BiasKind::Sequence)) && has(Some(BiasKind::Shared)) {
        return refuse("a sequence's own mask beside a shared one");
    }
    let groups = h / kv;
    // Tile rows that see the same columns of every bias may be one chain's items; a column a
    // position keeps them apart.
    let apart = has(Some(BiasKind::Position));
    let [stacks, deep] = if apart { [t / 32, 1] } else { [1, t / 32] };
    let lengths: Vec<_> = segments.iter().map(|(k, ..)| k.shape()[2]).collect();
    let rows = b * kv * stacks;
    let shape = shape_of_rows([d, dv], [groups, deep], rows, &lengths, kv_elem, UNITS);
    let Some((deep, g, lb)) = shape else {
        return refuse("no block of its keys fits L1");
    };
    let (stacks, items) = (t / 32 / deep, groups * deep);
    let Some((queries, heads)) = float::operand_blocks(query, &[b, h]) else {
        return refuse("queries not in blocks it reads");
    };
    let whole = |x: &crate::Block| !x.transposed && x.at.iter().all(|at| at % 32 == 0);
    if !heads.iter().all(whole) {
        return refuse("a head's queries not whole tiles");
    }
    // Each segment's buffers, and where each key/value head's keys and values begin.
    let mut buffers = Vec::with_capacity(segments.len());
    let mut starts = Vec::with_capacity(segments.len());
    for (k, v, bias) in segments {
        let (Some((kb, ks)), Some((vb, vs))) = (
            float::operand_blocks(k, &[b, kv]),
            float::operand_blocks(v, &[b, kv]),
        ) else {
            return refuse("keys or values not in blocks it reads");
        };
        if !ks.iter().chain(&vs).all(whole) {
            return refuse("keys or values not whole tiles, or transposed");
        }
        let bias = match bias {
            None => None,
            Some((x, kind)) => match float::operand_blocks(x, &[]) {
                Some((id, at)) if at.len() == 1 && !at[0].transposed && at[0].at == [0, 0] => {
                    let by = match kind {
                        BiasKind::Position | BiasKind::Tile => Bias::Each,
                        BiasKind::Shared | BiasKind::Sequence => Bias::One,
                    };
                    Some((id, by))
                }
                _ => return refuse("a bias not laid as plain rows"),
            },
        };
        buffers.push((kb, vb, bias));
        let heads = ks.iter().zip(&vs).map(|(k, v)| (k.at, v.at));
        starts.push(heads.collect::<Vec<_>>());
    }
    let mut chains = Vec::with_capacity(b * kv * stacks * (items / g));
    for i in 0..b * kv {
        for tr in (0..t).step_by(deep * 32) {
            let mut blocks = Vec::new();
            for (segment, (k, _, bias)) in segments.iter().enumerate() {
                let (k0, v0) = starts[segment][i];
                let l = k.shape()[2];
                let col = match bias {
                    Some((_, BiasKind::Position)) => tr,
                    Some((_, BiasKind::Sequence)) => i / kv,
                    Some((_, BiasKind::Tile)) => i / kv * 32,
                    _ => 0,
                };
                blocks.extend((0..l).step_by(lb).map(|at| Block {
                    segment,
                    keys: lb.min(l - at),
                    k: [k0[0] + at, k0[1]],
                    v: [v0[0] + at, v0[1]],
                    bias: [at, col],
                }));
            }
            for first in (0..items).step_by(g) {
                let items = first..first + g;
                // Item `n` of the chains here: its tile row, then its head.
                let row_of = |n: usize| tr + n / groups * 32;
                let query = |n: usize| {
                    let [row, col] = heads[i * groups + n % groups].at;
                    [row + row_of(n), col]
                };
                let result = |n: usize| {
                    let head = i % kv * groups + n % groups;
                    [i / kv * t + row_of(n), head * dv]
                };
                chains.push(Chain {
                    q: items.clone().map(query).collect(),
                    o: items.map(result).collect(),
                    blocks: blocks.clone(),
                    partial: None,
                });
            }
        }
    }
    let (id, out_dims) = crate::server::attention_bounded(
        device,
        queries,
        buffers,
        chains,
        [d, lb, dv],
        [b * t, h * dv],
        scale as f32,
    );
    let out = device_view(device, id, out_dims, None, DType::F32)
        .to_dram()
        .clone();
    Some(TtTensor::view(
        crate::views::Strided {
            src: out,
            base: [0, 0],
            strides: vec![[t, 0], [0, dv], [1, 0], [0, 1]],
        },
        Shape::new([b, h, t, dv]),
        DType::F32,
        device,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_partials_rows(
    query: &TtTensor,
    key: &TtTensor,
    value: &TtTensor,
    mask: &TtTensor,
    bias: &TtTensor,
    blocks: Option<&TtTensor>,
    scale: f64,
    lb: usize,
    t: usize,
) -> Option<[TtTensor; 3]> {
    use tt_kernels::attention::{fits_with, BlockItem, Softmax, PARTIALS_EXTRA};
    let device = query.device;
    let kv_elem = match (key.dtype(), value.dtype()) {
        (DType::F32, DType::F32) => tt_kernels::tensor::Elem::F32,
        (DType::BF16, DType::BF16) => tt_kernels::tensor::Elem::BF16,
        _ => return None,
    };
    if crate::matmul_mode::effective(device) != crate::MatmulMode::Fast
        || crate::matmul_mode::fidelity_override().is_some()
        || !crate::server::supports_batched_layout(device)
        || query.dtype() != DType::F32
        || bias.dtype() != DType::F32
        || [key.device, value.device, bias.device, mask.device] != [device; 4]
    {
        return None;
    }
    let (qs, ks, vs) = (
        query.shape().to_vec(),
        key.shape().to_vec(),
        value.shape().to_vec(),
    );
    let [b, kv, m, d] = [qs[0], qs[1], qs[2], qs[3]];
    let (lk, dv) = (ks[2], vs[3]);
    if lb == 0 || lk % lb != 0 {
        return None;
    }
    // The blocks read: every one of the keys', or those `blocks` names (`l` the columns of the
    // mask and bias, `nb lb`).
    let nb = match blocks {
        Some(x) if x.shape().to_vec() == [1, x.shape().to_vec()[1]] && x.device == device => {
            x.shape().to_vec()[1]
        }
        Some(_) => return None,
        None => lk / lb,
    };
    let l = nb * lb;
    let ms = mask.shape().to_vec();
    if ks[..2] != [b, kv]
        || vs[..3] != [b, kv, lk]
        || ks[3] != d
        || ms[..2] != [1, 1]
        || ms[3] != l
        || ![1, t, m].contains(&ms[2])
        || bias.shape().to_vec() != [b, kv, m, l]
        || t == 0
        || m % t != 0
    {
        return None;
    }
    // Blocks the card chooses are named by an index's registers, `0..32`
    // (`tt_kernels::attention::BlockItem::block`); every block in order has no limit.
    if blocks.is_some() && nb > ATTENTION_MAX_BLOCKS {
        fallback_named(format!(
            "{nb} chosen key blocks of {lb} (an index holds {ATTENTION_MAX_BLOCKS}), queries {qs:?}, keys {ks:?}"
        ));
        return None;
    }
    // A chunk's rows (`t` whole tile rows a head) a tile row a job, read and written whole;
    // else a key/value head's rows a job where they fit one list, or each query head's `t`.
    let tiled = t % 32 == 0;
    let row_mask = tt_kernels::attention::partials_row_mask(ms[2], tiled);
    let softmax = Softmax::BiasPartials { row_mask, tiled };
    let per_job = if tiled {
        fits_with([32, d, lb, dv], 0, kv_elem, softmax).then_some(32)
    } else {
        [m, t]
            .into_iter()
            .find(|&r| fits_with([r, d, lb, dv], 0, kv_elem, softmax))
    };
    let Some(per_job) = per_job else {
        fallback_named(format!(
            "a job's rows and a block of {lb} keys do not fit L1 (head dims {d}, {dv}), queries {qs:?}"
        ));
        return None;
    };
    let groups = m / t;
    let rows = b * kv * m;
    let index = match blocks.map(plain_dram) {
        Some(x) if !x.transposed && [x.buffer.rows, x.buffer.cols] == [1, nb] => {
            Some((x.buffer.id, lk / lb))
        }
        Some(_) => return None,
        None => None,
    };
    let (dq, db, dm) = (plain_dram(query), plain_dram(bias), plain_dram(mask));
    let words = |x: &crate::tensor::DramRef, r: usize, c: usize| {
        x.buffer.storage == crate::storage::StorageFormat::F32
            && !x.transposed
            && [x.buffer.rows, x.buffer.cols] == [r, c]
    };
    if !words(&dq, rows, d)
        || !words(&db, rows, l)
        || [dm.buffer.rows, dm.buffer.cols] != [ms[2], l]
    {
        return None;
    }
    let (kb, key_blocks) = float::operand_blocks(key, &[b, kv])?;
    let (vb, value_blocks) = float::operand_blocks(value, &[b, kv])?;
    if key_blocks.iter().chain(&value_blocks).any(|x| x.transposed) {
        return None;
    }
    // A job's rows `per_job` from row `r0` of head `g` (all `m` of a key/value head: `g`, `r0`
    // zero; one query head's `t`; or a tile row of them).
    let starts: Vec<(usize, usize)> = if per_job >= t {
        (0..groups).step_by(per_job / t).map(|g| (g, 0)).collect()
    } else {
        (0..groups)
            .flat_map(|g| (0..t).step_by(per_job).map(move |r0| (g, r0)))
            .collect()
    };
    let mut items = Vec::with_capacity(b * kv * nb * starts.len());
    for (i, (bk, bv)) in key_blocks.iter().zip(&value_blocks).enumerate() {
        for &(g, r0) in &starts {
            for blk in 0..nb {
                // Chosen by the card, block `blk` is the index's register `blk`, read from the
                // head's block 0.
                let fixed = if index.is_some() { 0 } else { blk * lb };
                items.push(BlockItem {
                    q: [i * m + g * t + r0, 0],
                    k: [bk.at[0] + fixed, bk.at[1]],
                    v: [bv.at[0] + fixed, bv.at[1]],
                    c0: blk * lb,
                    o: ((i * groups + g) * nb + blk) * t + r0,
                    // One mask row; a head's `t` (a chunk's causal rows); or every row's own.
                    row: match ms[2] {
                        1 => 0,
                        x if x == m && m > t => g * t + r0,
                        _ => r0,
                    },
                    block: index.is_some().then_some(blk as u32),
                });
            }
        }
    }
    let out_rows = b * kv * groups * nb * t;
    let (id, out_dims) = crate::server::attention_partials(
        device,
        [dq.buffer.id, kb, vb, dm.buffer.id, db.buffer.id],
        items,
        index,
        [per_job, d, lb, dv],
        [t, nb * t],
        out_rows,
        scale as f32,
    );
    debug_assert_eq!(out_dims, [out_rows, dv + PARTIALS_EXTRA]);
    let out = device_view(device, id, out_dims, None, DType::F32)
        .to_dram()
        .clone();
    let bh = b * kv * groups;
    let view = |col: usize, cols: usize| {
        TtTensor::view(
            crate::views::Strided {
                src: out.clone(),
                base: [0, col],
                strides: vec![[nb * t, 0], [t, 0], [1, 0], [0, 1]],
            },
            Shape::new([bh, nb, t, cols]),
            DType::F32,
            device,
        )
    };
    Some([view(0, dv), view(dv, 1), view(dv + 32, 1)])
}
