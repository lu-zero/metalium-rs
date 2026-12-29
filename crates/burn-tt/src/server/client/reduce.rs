//! Reductions, norms, softmax, top-k, pooling and sorts.

use std::sync::Arc;

use crate::error::TtError;
use crate::server::ids::{dims_of, name};
use crate::server::queue::{send, submit, submit_many, timed_run};
use crate::server::{BufferId, SortedBuffers};
use crate::TtDevice;

/// A sort of `a`'s planes on the device, without waiting: the keys'
/// and, if `spec.indices`, the indices' buffers are named now, both `dims`.
pub(crate) fn sort_planes(
    device: TtDevice,
    a: BufferId,
    spec: tt_kernels::sfpu::sort::Spec,
    dims: [usize; 2],
) -> SortedBuffers {
    let keys = name(dims);
    let indices = spec.indices.then(|| name(dims));
    crate::traffic::timed("sort", || {
        send(
            device,
            Box::new(move |engine, ids| {
                let made = ids
                    .get(a)
                    .and_then(|a| engine.sort_planes(a, spec))
                    .and_then(|s| {
                        if s.keys.1 == dims && s.indices.as_ref().is_none_or(|i| i.1 == dims) {
                            Ok(s)
                        } else {
                            engine.free(s.keys.0);
                            if let Some(i) = s.indices {
                                engine.free(i.0);
                            }
                            Err(TtError::Device(format!("sorted planes are not {dims:?}")))
                        }
                    });
                match made {
                    Ok(s) => {
                        ids.map.insert(keys, Ok(s.keys.0));
                        if let (Some(id), Some(i)) = (indices, s.indices) {
                            ids.map.insert(id, Ok(i.0));
                        }
                    }
                    Err(e) => {
                        let why = Arc::new(TtError::Op {
                            what: format!("sort {spec:?}"),
                            device,
                            cause: Arc::new(e),
                        });
                        if ids.failed.is_none() {
                            if let Some(context) = engine.failure_context() {
                                eprintln!(
                                    "burn-tt: the first failure ({why}), the devices: {context}"
                                );
                            }
                        }
                        ids.failed.get_or_insert_with(|| why.clone());
                        ids.map.insert(keys, Err(why.clone()));
                        if let Some(id) = indices {
                            ids.map.insert(id, Err(why));
                        }
                    }
                }
            }),
        )
    });
    SortedBuffers {
        keys: (keys, dims),
        indices: indices.map(|i| (i, dims)),
    }
}

/// A native full reduction for an engine without resident tensor storage.
pub(crate) fn full_reduce(device: TtDevice, values: Vec<f32>, dims: [usize; 2], mean: bool) -> f32 {
    crate::report::staged_reduce(dims);
    timed_run("full_reduce", device, move |engine, _| {
        engine.full_reduce(&values, dims, mean)
    })
    .unwrap_or_else(|e| panic!("native full reduction {dims:?} on {device}: {e}"))
}

pub(crate) fn pool_bf16(
    device: TtDevice,
    a: BufferId,
    windows: Vec<Vec<[usize; 2]>>,
    divisors: Vec<usize>,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "pool_bf16",
        device,
        dims,
        || "BF16 GAPOOL windows".into(),
        move |engine, ids| engine.pool_bf16(ids.get(a)?, &windows, &divisors, dims),
    )
}

/// A reduction on the device, without waiting: one row (over rows) or one
/// column (over columns) of `a`'s.
pub(crate) fn reduce(
    device: TtDevice,
    a: BufferId,
    op: tt_kernels::sfpu::reduce::ReduceOp,
    axis: tt_kernels::sfpu::reduce::Axis,
) -> (BufferId, [usize; 2]) {
    reduce_then(device, a, op, axis, None)
}

/// [`reduce`] with `then`'s exact unary kind on the result before its pack
/// (`tt_kernels::tensor::sfpu_reduce_then`): a softmax's clamps. A few long rows are split over
/// units (`Session::reduce_in`), a sum's only under the performance contract.
pub(crate) fn reduce_then(
    device: TtDevice,
    a: BufferId,
    op: tt_kernels::sfpu::reduce::ReduceOp,
    axis: tt_kernels::sfpu::reduce::Axis,
    then: tt_kernels::tensor::ReduceThen,
) -> (BufferId, [usize; 2]) {
    use tt_kernels::sfpu::reduce::Axis;
    let [r, c] = dims_of(a);
    let dims = match axis {
        Axis::Rows => [1, c],
        Axis::Cols => [r, 1],
    };
    let reorder = crate::numerics::reorders(device);
    submit(
        "reduce",
        device,
        dims,
        move || format!("{op:?} over {axis:?}"),
        move |engine, ids| engine.reduce(ids.get(a)?, op, axis, then, reorder),
    )
}

/// RMSNorm's statistic on the device, without waiting: each row's `sqrt(mean(a a) + eps)`,
/// `[rows, 1]`. The caller has checked the row fits one job (`tt_kernels::sfpu::norm::fits`).
/// The index of each of `rows` rows' largest element on the device (`[rows, 1]`, `rows` up to
/// 32), without waiting.
pub(crate) fn argmax_row(device: TtDevice, a: BufferId, rows: usize) -> (BufferId, [usize; 2]) {
    submit(
        "argmax_row",
        device,
        [rows, 1],
        || "argmax row".into(),
        move |engine, ids| engine.argmax_row(ids.get(a)?),
    )
}

/// The indices of each row's `k` largest elements on the device, ascending, without waiting.
pub(crate) fn top_k_ids(
    device: TtDevice,
    a: BufferId,
    rows: usize,
    k: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "top_k_ids",
        device,
        [rows, k],
        move || format!("top-{k} ids of {rows} rows"),
        move |engine, ids| engine.top_k_ids(ids.get(a)?, k),
    )
}

/// Each row's 16 largest elements with their indices on the device, `[rows, 32]`, or the best of
/// such pairs, without waiting (`Engine::top_k_pairs`).
pub(crate) fn top_k_pairs(
    device: TtDevice,
    a: BufferId,
    rows: usize,
    of_pairs: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "top_k_pairs",
        device,
        [rows, 32],
        move || format!("top-16 pairs of {rows} rows"),
        move |engine, ids| engine.top_k_pairs(ids.get(a)?, of_pairs),
    )
}

/// Each row's short lists of its largest elements on the device, `dims`, without waiting
/// (`Engine::top_k_candidates`).
pub(crate) fn top_k_candidates(
    device: TtDevice,
    a: BufferId,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "top_k_candidates",
        device,
        dims,
        move || format!("the candidates of {} rows", dims[0]),
        move |engine, ids| engine.top_k_candidates(ids.get(a)?),
    )
}

/// The columns each row of `a` (`[rows, cols]`) leaves out on the device, without waiting
/// (`Engine::leave_out`).
pub(crate) fn leave_out(
    device: TtDevice,
    a: BufferId,
    limits: BufferId,
    [rows, cols]: [usize; 2],
    k: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "leave_out",
        device,
        [rows, cols],
        move || format!("what {rows} rows of {cols} leave out keeping {k}"),
        move |engine, ids| engine.leave_out(ids.get(a)?, ids.get(limits)?, k),
    )
}

/// The ids of each of `rows` rows' `k` largest scores on the device, without waiting
/// (`Engine::wide_top_k_ids`).
pub(crate) fn wide_top_k_ids(
    device: TtDevice,
    a: BufferId,
    limits: BufferId,
    rows: usize,
    k: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "wide_top_k_ids",
        device,
        [rows, k],
        move || format!("the ids of the {k} best of each of {rows} rows"),
        move |engine, ids| engine.wide_top_k_ids(ids.get(a)?, ids.get(limits)?, k),
    )
}

/// `softmax(scale x, masked)` over each row of `x` on the device, without waiting
/// (`Session::softmax_rows`).
pub(crate) fn softmax_rows(
    device: TtDevice,
    x: BufferId,
    mask: BufferId,
    scale: f32,
) -> (BufferId, [usize; 2]) {
    submit(
        "softmax_rows",
        device,
        dims_of(x),
        move || format!("scale {scale:e}"),
        move |engine, ids| engine.softmax_rows(ids.get(x)?, ids.get(mask)?, scale),
    )
}

/// `a / sqrt(mean(a a) + eps)` over each row on the device, without waiting.
pub(crate) fn rms_norm(
    device: TtDevice,
    a: BufferId,
    gamma: Option<BufferId>,
    eps: f32,
) -> (BufferId, [usize; 2]) {
    rms_norm_as(device, a, gamma, eps, false)
}

/// [`rms_norm`], its F32 result rounded once to BF16 on the card where `bf16`
/// (`Engine::rms_norm_as`), without waiting.
pub(crate) fn rms_norm_as(
    device: TtDevice,
    a: BufferId,
    gamma: Option<BufferId>,
    eps: f32,
    bf16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "rms_norm",
        device,
        dims_of(a),
        move || format!("eps {eps:e}, scaled {}, BF16 {bf16}", gamma.is_some()),
        move |engine, ids| {
            let gamma = match gamma {
                Some(g) => Some(ids.get(g)?),
                None => None,
            };
            match bf16 {
                false => engine.rms_norm(ids.get(a)?, gamma, eps),
                true => engine.rms_norm_as(ids.get(a)?, gamma, eps, true),
            }
        },
    )
}

/// A grouped RMSNorm over each group's block of `src` (`Engine::rms_norm_blocks`), without
/// waiting: the result `[rows, at.len() width]`.
pub(crate) fn rms_norm_blocks(
    device: TtDevice,
    src: BufferId,
    rows: usize,
    width: usize,
    at: Vec<[usize; 2]>,
    gamma: Option<BufferId>,
    eps: f32,
) -> (BufferId, [usize; 2]) {
    let dims = [rows, width * at.len()];
    submit(
        "rms_norm_blocks",
        device,
        dims,
        move || {
            format!(
                "{rows} rows, groups of {width}, eps {eps:e}, scaled {}",
                gamma.is_some()
            )
        },
        move |engine, ids| {
            let gamma = match gamma {
                Some(g) => Some(ids.get(g)?),
                None => None,
            };
            engine.rms_norm_blocks(ids.get(src)?, rows, width, at, gamma, eps)
        },
    )
}

/// A grouped RMSNorm on the device (`Engine::rms_norm_grouped`), without waiting.
pub(crate) fn rms_norm_grouped(
    device: TtDevice,
    a: BufferId,
    gamma: Option<BufferId>,
    group: usize,
    eps: f32,
    bf16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "rms_norm_grouped",
        device,
        dims_of(a),
        move || {
            format!(
                "group {group}, eps {eps:e}, scaled {}, BF16 {bf16}",
                gamma.is_some()
            )
        },
        move |engine, ids| {
            let gamma = match gamma {
                Some(g) => Some(ids.get(g)?),
                None => None,
            };
            engine.rms_norm_grouped(ids.get(a)?, gamma, group, eps, bf16)
        },
    )
}

/// Each row's `sqrt(mean(a a) + eps)`, `[rows, 1]` F32 (`Engine::rms`, `Session::rms`), without
/// waiting.
pub(crate) fn rms_stat(device: TtDevice, a: BufferId, eps: f32) -> (BufferId, [usize; 2]) {
    let [rows, _] = dims_of(a);
    submit(
        "rms",
        device,
        [rows, 1],
        move || format!("RMS statistic, eps {eps:e}"),
        move |engine, ids| engine.rms(ids.get(a)?, eps),
    )
}

/// Burn's plain softmax over each row of `x` (of `x * scale`, where given), `x`'s dims, F32, as
/// one op (`Engine::softmax_short`), without waiting.
pub(crate) fn softmax_short(
    device: TtDevice,
    x: BufferId,
    scale: Option<f32>,
) -> (BufferId, [usize; 2]) {
    submit(
        "softmax_short",
        device,
        dims_of(x),
        move || match scale {
            Some(s) => format!("plain softmax over short rows, scale {s:e}"),
            None => "plain softmax over short rows".to_string(),
        },
        move |engine, ids| engine.softmax_short(ids.get(x)?, scale),
    )
}

/// A router's weights from its picks, `ids`' dims, F32 (`Engine::pick_normalize`), without
/// waiting.
pub(crate) fn pick_normalize(
    device: TtDevice,
    x: BufferId,
    picks: BufferId,
    eps: Option<f32>,
    scale: Option<f32>,
) -> (BufferId, [usize; 2]) {
    submit(
        "pick_normalize",
        device,
        dims_of(picks),
        || "a router's picks normalised".to_string(),
        move |engine, ids| engine.pick_normalize(ids.get(x)?, ids.get(picks)?, eps, scale),
    )
}

/// A router's choice and weights, `[rows, k]` I32 and F32 (`Engine::top_k_pick_normalize`),
/// without waiting.
pub(crate) fn top_k_pick_normalize(
    device: TtDevice,
    select: BufferId,
    source: BufferId,
    k: usize,
    eps: Option<f32>,
    scale: Option<f32>,
) -> [(BufferId, [usize; 2]); 2] {
    let rows = dims_of(select)[0];
    let made = submit_many(
        "top_k_pick_normalize",
        device,
        vec![[rows, k], [rows, k]],
        move || format!("a top-{k} of {rows} rows and its picks normalised"),
        move |engine, ids| {
            engine
                .top_k_pick_normalize(ids.get(select)?, ids.get(source)?, k, eps, scale)
                .map(Vec::from)
        },
    );
    [made[0], made[1]]
}

/// A router's scores, F32 (`Engine::sum_products`), without waiting: `[1, w.cols]` for a column
/// `x`, else `[32 n, w.cols]` for `n` columns (column `j`'s in row `32 j`).
pub(crate) fn sum_products(device: TtDevice, w: BufferId, x: BufferId) -> (BufferId, [usize; 2]) {
    let cols = dims_of(w)[1];
    let rows = match dims_of(x)[1] {
        1 => 1,
        n => 32 * n,
    };
    submit(
        "sum_products",
        device,
        [rows, cols],
        || "a column's products with a matrix summed over rows".to_string(),
        move |engine, ids| engine.sum_products(ids.get(w)?, ids.get(x)?),
    )
}

/// An L2 clip of each row, `a`'s dims, F32 (`Engine::l2_clip`), without waiting.
pub(crate) fn l2_clip(
    device: TtDevice,
    a: BufferId,
    eps: f32,
    scale: f32,
    cap: f32,
) -> (BufferId, [usize; 2]) {
    submit(
        "l2_clip",
        device,
        dims_of(a),
        move || format!("eps {eps:e}, scale {scale:e}, cap {cap:e}"),
        move |engine, ids| engine.l2_clip(ids.get(a)?, eps, scale, cap),
    )
}

pub(crate) fn scan(
    device: TtDevice,
    a: BufferId,
    op: tt_kernels::sfpu::scan::ScanOp,
) -> (BufferId, [usize; 2]) {
    submit(
        "scan",
        device,
        dims_of(a),
        move || format!("{op:?} scan"),
        move |engine, ids| engine.scan(ids.get(a)?, op),
    )
}
