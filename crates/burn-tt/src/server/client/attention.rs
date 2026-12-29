//! Attention, the delta rule and the short convolution.

use crate::error::TtError;
#[cfg(doc)]
use crate::server::donation::{donate, write_row_runs_into};
use crate::server::donation::{donated_since, next_generation};
use crate::server::ids::dims_of;
use crate::server::queue::{submit, submit_many};
use crate::server::{BoundedSegment, BufferId};
use crate::TtDevice;

/// The causal depthwise convolution of `x` (`[t, c]`, F32) after `state` with `taps` at
/// `dilation`, then `epilogue`, `x`'s dims (`Engine::causal_conv`), without waiting.
pub(crate) fn causal_conv(
    device: TtDevice,
    x: BufferId,
    x_cols: Option<tt_kernels::causal_conv::Cols>,
    state: BufferId,
    taps: BufferId,
    dilation: usize,
    epilogue: tt_kernels::causal_conv::Epilogue,
) -> (BufferId, [usize; 2]) {
    let [rows, cols] = dims_of(x);
    let dims = [rows, x_cols.map_or(cols, |w| w.cols)];
    submit(
        "causal_conv",
        device,
        dims,
        move || {
            format!(
                "[{}, {}] at dilation {dilation}, then {epilogue:?}",
                dims[0], dims[1]
            )
        },
        move |engine, ids| {
            engine.causal_conv(
                ids.get(x)?,
                x_cols,
                ids.get(state)?,
                ids.get(taps)?,
                dilation,
                epilogue,
            )
        },
    )
}

/// A padded chunk's next convolution state, `[past, c]` (`state`'s dims): the rows of the window
/// `[state, x]` that `index` names (`Engine::conv_carry`), without waiting.
pub(crate) fn conv_carry(
    device: TtDevice,
    x: BufferId,
    x_cols: Option<tt_kernels::causal_conv::Cols>,
    state: BufferId,
    index: BufferId,
) -> (BufferId, [usize; 2]) {
    let dims = dims_of(state);
    submit(
        "conv_carry",
        device,
        dims,
        move || format!("[{}, {}] from the window", dims[0], dims[1]),
        move |engine, ids| engine.conv_carry(ids.get(x)?, x_cols, ids.get(state)?, ids.get(index)?),
    )
}

/// Attention for a few query rows a key/value head as one op on the device
/// (`Session::attention_rows`), without waiting: `[q, k, v, mask]`, the result `place.out`.
pub(crate) fn attention_rows(
    device: TtDevice,
    buffers: [BufferId; 4],
    items: Vec<tt_kernels::attention::Item>,
    place: tt_kernels::attention::Placement,
    dims: [usize; 4],
    scale: f32,
    sinks: Option<[BufferId; 2]>,
) -> (BufferId, [usize; 2]) {
    submit(
        "attention_rows",
        device,
        place.out,
        || "attention rows".into(),
        move |engine, ids| {
            let buffers = [
                ids.get(buffers[0])?,
                ids.get(buffers[1])?,
                ids.get(buffers[2])?,
                ids.get(buffers[3])?,
            ];
            let sinks = match sinks {
                Some([bias, sink]) => Some([ids.get(bias)?, ids.get(sink)?]),
                None => None,
            };
            engine.attention_rows(buffers, &items, place, dims, scale, sinks)
        },
    )
}

/// The Gated DeltaNet's delta rule for one token as one op (`Engine::delta_rule`), without
/// waiting: `[s, q, k, v, decay, beta]`; the heads' output rows `out` and the new state (`s`'s
/// dims).
pub(crate) fn delta_rule(
    device: TtDevice,
    operands: [BufferId; 6],
    items: Vec<tt_kernels::delta_rule::Item>,
    out: [usize; 2],
    dims: [usize; 2],
) -> [(BufferId, [usize; 2]); 2] {
    let state = dims_of(operands[0]);
    let made = submit_many(
        "delta_rule",
        device,
        vec![out, state],
        || "the delta rule".to_string(),
        move |engine, ids| {
            let o = |i: usize| ids.get(operands[i]);
            let ops = [o(0)?, o(1)?, o(2)?, o(3)?, o(4)?, o(5)?];
            engine.delta_rule(ops, false, &items, out, dims)
        },
    );
    [made[0], made[1]]
}

/// [`delta_rule`] with the state written over `s`'s own buffer, a state of the open capture
/// ([`donate`]), without waiting: the heads' output rows `out`, and the write's generation of `s`
/// (as [`write_row_runs_into`]'s).
pub(crate) fn delta_rule_in_place(
    device: TtDevice,
    operands: [BufferId; 6],
    items: Vec<tt_kernels::delta_rule::Item>,
    out: [usize; 2],
    dims: [usize; 2],
) -> Result<((BufferId, [usize; 2]), u64), TtError> {
    let s = operands[0];
    if donated_since(s).is_none() {
        return Err(TtError::Device(format!(
            "buffer {s} is not state of the open capture: it is not written in place"
        )));
    }
    let made = submit(
        "delta_rule",
        device,
        out,
        || "the delta rule, its state in place".to_string(),
        move |engine, ids| {
            let o = |i: usize| ids.get(operands[i]);
            let ops = [o(0)?, o(1)?, o(2)?, o(3)?, o(4)?, o(5)?];
            let made = engine.delta_rule(ops, true, &items, out, dims)?;
            Ok(made[0])
        },
    );
    Ok((made, next_generation(s)))
}

/// The chunkwise delta rule's in-order part as one op (`Engine::delta_blocks`), without waiting:
/// `[s, w, u, qg, p, kdt, gamma, a]`; the blocks' outputs `out` and the new state
/// (`s`'s dims).
pub(crate) fn delta_blocks(
    device: TtDevice,
    operands: [BufferId; 8],
    items: Vec<tt_kernels::delta_blocks::Item>,
    out: [usize; 2],
    dims: [usize; 2],
) -> [(BufferId, [usize; 2]); 2] {
    let state = dims_of(operands[0]);
    let made = submit_many(
        "delta_blocks",
        device,
        vec![out, state],
        || "the delta rule's blocks".to_string(),
        move |engine, ids| {
            let o = |i: usize| ids.get(operands[i]);
            let ops = [o(0)?, o(1)?, o(2)?, o(3)?, o(4)?, o(5)?, o(6)?, o(7)?];
            engine.delta_blocks(ops, false, &items, out, dims)
        },
    );
    [made[0], made[1]]
}

/// [`delta_blocks`] with the state written over `s`'s own buffer, a state of the open capture
/// ([`donate`]), without waiting: the blocks' outputs `out`, and the write's generation of `s`
/// (as [`delta_rule_in_place`]'s).
pub(crate) fn delta_blocks_in_place(
    device: TtDevice,
    operands: [BufferId; 8],
    items: Vec<tt_kernels::delta_blocks::Item>,
    out: [usize; 2],
    dims: [usize; 2],
) -> Result<((BufferId, [usize; 2]), u64), TtError> {
    let s = operands[0];
    if donated_since(s).is_none() {
        return Err(TtError::Device(format!(
            "buffer {s} is not state of the open capture: it is not written in place"
        )));
    }
    let made = submit(
        "delta_blocks",
        device,
        out,
        || "the delta rule's blocks, its state in place".to_string(),
        move |engine, ids| {
            let o = |i: usize| ids.get(operands[i]);
            let ops = [o(0)?, o(1)?, o(2)?, o(3)?, o(4)?, o(5)?, o(6)?, o(7)?];
            let made = engine.delta_blocks(ops, true, &items, out, dims)?;
            Ok(made[0])
        },
    );
    Ok((made, next_generation(s)))
}

/// The fused raw chunkwise delta rule (`Engine::delta_blocks_raw`), returning token-major output
/// `[T, vh * vd]` and next state (`s`'s dims).
pub(crate) fn delta_blocks_raw(
    device: TtDevice,
    operands: [BufferId; 6],
    dims: [usize; 4],
) -> [(BufferId, [usize; 2]); 2] {
    let state = dims_of(operands[0]);
    let out = [dims_of(operands[1])[0], dims[1] * dims[3]];
    let made = submit_many(
        "delta_blocks_raw",
        device,
        vec![out, state],
        || "the raw delta rule's blocks".to_string(),
        move |engine, ids| {
            let ops = [
                ids.get(operands[0])?,
                ids.get(operands[1])?,
                ids.get(operands[2])?,
                ids.get(operands[3])?,
                ids.get(operands[4])?,
                ids.get(operands[5])?,
            ];
            engine.delta_blocks_raw(ops, false, dims)
        },
    );
    [made[0], made[1]]
}

/// [`delta_blocks_raw`] writing `s` in place (for state of an open capture).
pub(crate) fn delta_blocks_raw_in_place(
    device: TtDevice,
    operands: [BufferId; 6],
    dims: [usize; 4],
) -> Result<((BufferId, [usize; 2]), u64), TtError> {
    let s = operands[0];
    if donated_since(s).is_none() {
        return Err(TtError::Device(format!(
            "buffer {s} is not state of the open capture: it is not written in place"
        )));
    }
    let out = [dims_of(operands[1])[0], dims[1] * dims[3]];
    let made = submit(
        "delta_blocks_raw",
        device,
        out,
        || "the raw delta rule's blocks, its state in place".to_string(),
        move |engine, ids| {
            let ops = [
                ids.get(operands[0])?,
                ids.get(operands[1])?,
                ids.get(operands[2])?,
                ids.get(operands[3])?,
                ids.get(operands[4])?,
                ids.get(operands[5])?,
            ];
            let made = engine.delta_blocks_raw(ops, true, dims)?;
            Ok(made[0])
        },
    );
    Ok((made, next_generation(s)))
}

/// Rows that each chose their keys, on the device, without waiting (`Engine::attention_chosen`).
pub(crate) fn attention_chosen(
    device: TtDevice,
    buffers: [BufferId; 5],
    shape: tt_kernels::chosen_attention::Shape,
    t: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "attention_chosen",
        device,
        [shape.kv * shape.per * t, shape.d],
        move || format!("{t} rows' attention over blocks of their own"),
        move |engine, ids| {
            let mut b = buffers;
            for x in &mut b {
                *x = ids.get(*x)?;
            }
            engine.attention_chosen(b, shape, t)
        },
    )
}

/// A copy of a cache laid by block (`dims` as stored) with positions written into it, without
/// waiting (`Engine::write_blocks`).
pub(crate) fn write_blocks(
    device: TtDevice,
    buffers: [BufferId; 3],
    heads: Vec<[usize; 2]>,
    d: usize,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "write_blocks",
        device,
        dims,
        || "positions written into a cache laid by block".into(),
        move |engine, ids| {
            let mut b = buffers;
            for x in &mut b {
                *x = ids.get(*x)?;
            }
            engine.write_blocks(b, &heads, d, false)
        },
    )
}

/// Blocks of a cache laid by block, as rows, without waiting (`Engine::take_blocks`).
pub(crate) fn take_blocks(
    device: TtDevice,
    cache: BufferId,
    ids_at: BufferId,
    d: usize,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "take_blocks",
        device,
        dims,
        || "blocks taken from a cache".into(),
        move |engine, ids| engine.take_blocks(ids.get(cache)?, ids.get(ids_at)?, d),
    )
}

/// A flash-style attention's block part on the device, without waiting.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_online(
    device: TtDevice,
    buffers: [BufferId; 4],
    chains: Vec<tt_kernels::attention::OnlineChain>,
    dims: [usize; 3],
    rows: usize,
    scale: f32,
) -> (BufferId, [usize; 2]) {
    submit(
        "attention_online",
        device,
        [rows, dims[2]],
        || "online attention".into(),
        move |engine, ids| {
            let mut b = [buffers[0]; 4];
            for (x, &id) in b.iter_mut().zip(&buffers) {
                *x = ids.get(id)?;
            }
            engine.attention_online(b, &chains, dims, rows, scale)
        },
    )
}

/// Attention whose scores are bounded on the device, without waiting.
pub(crate) fn attention_bounded(
    device: TtDevice,
    q: BufferId,
    segments: Vec<BoundedSegment>,
    chains: Vec<tt_kernels::attention_bounded::Chain>,
    dims: [usize; 3],
    out: [usize; 2],
    scale: f32,
) -> (BufferId, [usize; 2]) {
    submit(
        "attention_bounded",
        device,
        out,
        || "bounded attention".into(),
        move |engine, ids| {
            let segments = segments
                .iter()
                .map(|&(k, v, bias)| {
                    let bias = bias
                        .map(|(b, by)| Ok::<_, TtError>((ids.get(b)?, by)))
                        .transpose()?;
                    Ok((ids.get(k)?, ids.get(v)?, bias))
                })
                .collect::<Result<Vec<_>, TtError>>()?;
            engine.attention_bounded(ids.get(q)?, &segments, &chains, dims, out, scale)
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_partials(
    device: TtDevice,
    buffers: [BufferId; 5],
    items: Vec<tt_kernels::attention::BlockItem>,
    index: Option<(BufferId, usize)>,
    dims: [usize; 4],
    layout: [usize; 2],
    rows: usize,
    scale: f32,
) -> (BufferId, [usize; 2]) {
    let out = [rows, dims[3] + tt_kernels::attention::PARTIALS_EXTRA];
    submit(
        "attention_partials",
        device,
        out,
        || "attention partials".into(),
        move |engine, ids| {
            let mut b = [buffers[0]; 5];
            for (x, &id) in b.iter_mut().zip(&buffers) {
                *x = ids.get(id)?;
            }
            let ix = match index {
                Some((id, bound)) => Some((ids.get(id)?, bound)),
                None => None,
            };
            engine.attention_partials(b, &items, ix, dims, layout, rows, scale)
        },
    )
}
