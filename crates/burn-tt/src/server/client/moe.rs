//! Mixture-of-experts layers and hyper-connections: route tables, routed and grouped products.

use crate::server::ids::dims_of;
use crate::server::query::cards;
use crate::server::queue::{submit, submit_many};
use crate::server::{BufferId, GroupedFilter, Zeros};
use crate::TtDevice;
use tt_kernels::tensor::Elem;

/// A routed product on the device, without waiting: `a` (`[t, K]` or `[t, k block 32]`, `t` at
/// most 32) against the blocks of `b` that rows `row..row + t` of `ids` name, their first `k`,
/// row `i` of the result row `i` of `a`'s (`Engine::matmul_routed`).
pub(crate) fn matmul_routed(
    device: TtDevice,
    a: BufferId,
    b: BufferId,
    ids: BufferId,
    [row, k]: [usize; 2],
    block: usize,
    mode: tt_kernels::tensor::Routed,
) -> (BufferId, [usize; 2]) {
    let n = match mode {
        tt_kernels::tensor::Routed::Columns => k * block * 32,
        tt_kernels::tensor::Routed::Rows => dims_of(b)[1],
    };
    submit(
        "matmul_routed",
        device,
        [dims_of(a)[0], n],
        move || format!("routed matmul ({mode:?})"),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, i| {
                engine.matmul_routed(
                    i.get(a)?,
                    i.get(b)?,
                    i.get(ids)?,
                    [row, k],
                    block,
                    mode,
                    fidelity,
                )
            }
        },
    )
}

/// A chunk's route table on the device, without waiting (`Engine::route_pages`): four results.
pub(crate) fn route_pages(
    device: TtDevice,
    ids: BufferId,
    experts: usize,
    zeros: Zeros,
) -> Vec<(BufferId, [usize; 2])> {
    let [t, k] = dims_of(ids);
    let halves = zeros == Zeros::Halves;
    let held = if halves { experts / 2 } else { experts };
    let pages = (t * k).div_ceil(32)
        + if halves && cards(device) >= 2 {
            held
        } else {
            experts
        };
    submit_many(
        "route_pages",
        device,
        vec![[pages, 1], [1, 32 * pages], [1, 32 * pages], [t, k]],
        move || format!("the route table of {t} tokens' {k} picks"),
        move |engine, i| engine.route_pages(i.get(ids)?, experts, zeros),
    )
}

/// Each card's partial `a` summed over the cards on the device, without waiting
/// (`Engine::sum_cards`).
pub(crate) fn sum_cards(device: TtDevice, a: BufferId) -> (BufferId, [usize; 2]) {
    submit(
        "sum_cards",
        device,
        dims_of(a),
        move || "the cards' partials summed".to_string(),
        move |engine, i| engine.sum_cards(i.get(a)?),
    )
}

/// A grouped product on the device, without waiting (`Engine::matmul_grouped`): `a`
/// (`[pages 32, K]`) page by page against the blocks of `b` that `pid` (`[pages, 1]`) names,
/// pages naming `skip` or past it read nothing.
pub(crate) fn matmul_grouped(
    device: TtDevice,
    a: BufferId,
    b: BufferId,
    pid: BufferId,
    block: usize,
    mode: tt_kernels::tensor::Routed,
    skip: Option<usize>,
) -> (BufferId, [usize; 2]) {
    let n = match mode {
        tt_kernels::tensor::Routed::Columns => block * 32,
        tt_kernels::tensor::Routed::Rows => dims_of(b)[1],
    };
    submit(
        "matmul_grouped",
        device,
        [dims_of(a)[0], n],
        move || format!("grouped matmul ({mode:?})"),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, i| {
                engine.matmul_grouped(
                    i.get(a)?,
                    i.get(b)?,
                    i.get(pid)?,
                    block,
                    mode,
                    fidelity,
                    skip,
                )
            }
        },
    )
}

/// [`matmul_grouped`] with its result's rows laid dense, without waiting
/// (`Engine::matmul_grouped_dense`): the slots, `[pages 32 32, ceil(N / 1024) 32]`.
pub(crate) fn matmul_grouped_dense(
    device: TtDevice,
    a: BufferId,
    b: BufferId,
    pid: BufferId,
    block: usize,
    mode: tt_kernels::tensor::Routed,
    skip: Option<usize>,
) -> (BufferId, [usize; 2]) {
    let n = match mode {
        tt_kernels::tensor::Routed::Columns => block * 32,
        tt_kernels::tensor::Routed::Rows => dims_of(b)[1],
    };
    submit(
        "matmul_grouped_dense",
        device,
        [dims_of(a)[0] * 32, n.div_ceil(32).div_ceil(32) * 32],
        move || format!("grouped matmul ({mode:?}) to dense rows"),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, i| {
                engine.matmul_grouped_dense(
                    i.get(a)?,
                    i.get(b)?,
                    i.get(pid)?,
                    block,
                    mode,
                    fidelity,
                    skip,
                )
            }
        },
    )
}

/// Fused L1-resident grouped MoE expert-page stage, without waiting
/// (`Engine::moe_grouped_fused`): the slots, `[pages 32 32, ceil(H / 1024) 32]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_grouped_fused(
    device: TtDevice,
    x: BufferId,
    page_rows: BufferId,
    wp: BufferId,
    gate: BufferId,
    up: BufferId,
    down: BufferId,
    pid: BufferId,
    block: usize,
    skip: Option<usize>,
) -> (BufferId, [usize; 2]) {
    let p32 = dims_of(wp)[0];
    let n = dims_of(down)[1];
    let h_bf16 = crate::numerics::reorders(device);
    submit(
        "moe_grouped_fused",
        device,
        [p32 * 32, n.div_ceil(32).div_ceil(32) * 32],
        || "fused L1-resident grouped MoE stage".into(),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, i| {
                engine.moe_grouped_fused(
                    i.get(x)?,
                    i.get(page_rows)?,
                    i.get(wp)?,
                    i.get(gate)?,
                    i.get(up)?,
                    i.get(down)?,
                    i.get(pid)?,
                    block,
                    fidelity,
                    h_bf16,
                    skip,
                )
            }
        },
    )
}

/// Fused L1-resident hyper-connection write + grouped RMSNorm (`Engine::hyper_write_norm`).
pub(crate) fn hyper_write_norm(
    device: TtDevice,
    x: BufferId,
    y: BufferId,
    w: BufferId,
    scale: BufferId,
    streams: usize,
    eps: f32,
) -> Vec<(BufferId, [usize; 2])> {
    let dims = dims_of(x);
    submit_many(
        "hyper_write_norm",
        device,
        vec![dims, dims],
        || "fused hyper-connection write and grouped RMSNorm".into(),
        move |engine, i| {
            engine.hyper_write_norm(i.get(x)?, i.get(y)?, i.get(w)?, i.get(scale)?, streams, eps)
        },
    )
}

/// What lies between two products of a stream with sandwich norms (`Engine::sum_norm_add`), without
/// waiting: the stream `dims`, and with `then` its norm.
pub(crate) fn sum_norm_add(
    device: TtDevice,
    ids: Vec<BufferId>,
    eps: [f32; 2],
    then: Option<Elem>,
    dims: [usize; 2],
) -> Vec<(BufferId, [usize; 2])> {
    submit_many(
        "sum_norm_add",
        device,
        vec![dims; 1 + usize::from(then.is_some())],
        || "a stream's sum and norms".into(),
        move |engine, map| {
            let ids: Vec<_> = ids.iter().map(|&i| map.get(i)).collect::<Result<_, _>>()?;
            engine.sum_norm_add(&ids, eps, then)
        },
    )
}

/// A filter of two taps over blocks of rows (`Engine::grouped_filter`), without waiting: `dims`.
pub(crate) fn grouped_filter(
    device: TtDevice,
    ids: Vec<BufferId>,
    shape: GroupedFilter,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "grouped_filter",
        device,
        dims,
        || "a grouped filter".into(),
        move |engine, map| {
            let ids: Vec<_> = ids.iter().map(|&i| map.get(i)).collect::<Result<_, _>>()?;
            engine.grouped_filter(&ids, shape)
        },
    )
}

/// Fused L1-resident hyper-connection read mix (`Engine::hyper_read_mix`).
pub(crate) fn hyper_read_mix(
    device: TtDevice,
    m_low: BufferId,
    w_up: BufferId,
    xn: BufferId,
    streams: usize,
) -> (BufferId, [usize; 2]) {
    let [t, _] = dims_of(m_low);
    let h_cols = dims_of(xn)[1] / streams;
    submit(
        "hyper_read_mix",
        device,
        [t, h_cols],
        || "fused hyper-connection read mix".into(),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, i| {
                engine.hyper_read_mix(i.get(m_low)?, i.get(w_up)?, i.get(xn)?, streams, fidelity)
            }
        },
    )
}

/// Rows of the `table`-shaped product whose dense rows are `slots`, chosen by `indices` (a
/// resident `[1, n]` I32 buffer), without waiting (`Engine::select_dense`): `[n, cols]`.
pub(crate) fn select_dense(
    device: TtDevice,
    slots: BufferId,
    table: [usize; 2],
    indices: BufferId,
    n: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "select_dense",
        device,
        [n, table[1]],
        || "a row select from dense rows".into(),
        move |engine, i| engine.select_dense(i.get(slots)?, table, i.get(indices)?),
    )
}

/// The sum, in pick order from the first, of the rows of the `table`-shaped product whose dense
/// rows are `slots` that `picks` (a resident `[t, k]` I32 buffer) names, without waiting
/// (`Engine::combine_dense`): `[t, cols]`.
pub(crate) fn combine_dense(
    device: TtDevice,
    slots: BufferId,
    table: [usize; 2],
    picks: BufferId,
    t: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "combine_dense",
        device,
        [t, table[1]],
        || "the MoE combine from dense rows".into(),
        move |engine, i| engine.combine_dense(i.get(slots)?, table, i.get(picks)?),
    )
}

/// Routed products of `a` against `bs` as one joined op on the device, without waiting
/// (`Engine::matmul_routed_many`): a result each, as [`matmul_routed`]'s.
pub(crate) fn matmul_routed_many(
    device: TtDevice,
    a: BufferId,
    bs: Vec<BufferId>,
    ids: BufferId,
    [row, k]: [usize; 2],
    block: usize,
    mode: tt_kernels::tensor::Routed,
) -> Vec<(BufferId, [usize; 2])> {
    let n = match mode {
        tt_kernels::tensor::Routed::Columns => k * block * 32,
        tt_kernels::tensor::Routed::Rows => dims_of(bs[0])[1],
    };
    let count = bs.len();
    submit_many(
        "matmul_routed",
        device,
        vec![[dims_of(a)[0], n]; count],
        move || format!("{count} routed matmuls ({mode:?}) as one op"),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, i| {
                let bs = bs
                    .iter()
                    .map(|&b| i.get(b))
                    .collect::<Result<Vec<_>, _>>()?;
                engine.matmul_routed_many(
                    i.get(a)?,
                    &bs,
                    i.get(ids)?,
                    [row, k],
                    block,
                    mode,
                    fidelity,
                )
            }
        },
    )
}
