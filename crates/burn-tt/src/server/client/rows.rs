//! Rows, columns and blocks moved between buffers, and views.

use crate::server::ids::dims_of;
use crate::server::queue::submit;
use crate::server::BufferId;
use crate::TtDevice;
use tt_kernels::tensor::BlockMove;

/// A row view on the device, without waiting.
pub(crate) fn slice_rows(
    device: TtDevice,
    a: BufferId,
    first: usize,
    rows: usize,
) -> (BufferId, [usize; 2]) {
    let [_, c] = dims_of(a);
    submit(
        "slice_rows",
        device,
        [rows, c],
        move || format!("row view {first}..{}", first + rows),
        move |engine, ids| engine.slice_rows(ids.get(a)?, first, rows),
    )
}

/// A row gather on the device, without waiting.
pub(crate) fn gather_rows(
    device: TtDevice,
    sources: Vec<BufferId>,
    rows: Vec<(usize, usize)>,
    cols: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "gather_rows",
        device,
        [rows.len(), cols],
        || "row gather".into(),
        move |engine, ids| {
            let sources = sources
                .iter()
                .map(|&s| ids.get(s))
                .collect::<Result<Vec<_>, _>>()?;
            engine.gather_rows(&sources, &rows, cols)
        },
    )
}

/// Each row's elements at its resident indices (`[rows, k]`) on the device, without waiting:
/// `[rows, k]`.
pub(crate) fn pick_columns(
    device: TtDevice,
    input: BufferId,
    indices: BufferId,
) -> (BufferId, [usize; 2]) {
    let dims = dims_of(indices);
    submit(
        "pick_columns",
        device,
        dims,
        || "a pick of columns a row".into(),
        move |engine, ids| engine.pick_columns(ids.get(input)?, ids.get(indices)?),
    )
}

/// Rows added at resident indices on the device, in order, without waiting: `t`'s shape.
pub(crate) fn select_add_rows(
    device: TtDevice,
    t: BufferId,
    indices: BufferId,
    value: BufferId,
) -> (BufferId, [usize; 2]) {
    submit(
        "select_add_rows",
        device,
        dims_of(t),
        || "rows added at resident indices".into(),
        move |engine, ids| engine.select_add_rows(ids.get(t)?, ids.get(indices)?, ids.get(value)?),
    )
}

/// Rows added by index on the device, without waiting: `t`'s shape.
pub(crate) fn rows_add(
    device: TtDevice,
    t: BufferId,
    indices: Vec<usize>,
    value: BufferId,
) -> (BufferId, [usize; 2]) {
    submit(
        "rows_add",
        device,
        dims_of(t),
        || "rows added by index".into(),
        move |engine, ids| engine.rows_add(ids.get(t)?, &indices, ids.get(value)?),
    )
}

/// A copy of `t` with rows of `value` written over it (`Engine::assign_rows`),
/// without waiting: `dims` is `t`'s.
pub(crate) fn assign_rows(
    device: TtDevice,
    t: BufferId,
    value: BufferId,
    rows: Vec<(usize, usize)>,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "assign_rows",
        device,
        dims,
        || "rows written over a copy".into(),
        move |engine, ids| engine.assign_rows(ids.get(t)?, ids.get(value)?, &rows),
    )
}

/// A copy of `table` with `values`' row `i` at its row `indices[i]`
/// (`Engine::scatter_rows`), the indices a resident I32 buffer, `[1, n]` or
/// (`column`) `[n, 1]`, without waiting: `dims` is `table`'s.
pub(crate) fn scatter_rows(
    device: TtDevice,
    table: BufferId,
    indices: BufferId,
    values: BufferId,
    column: bool,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "scatter_rows",
        device,
        dims,
        || "checked resident row scatter".into(),
        move |engine, ids| {
            engine.scatter_rows(ids.get(table)?, ids.get(indices)?, ids.get(values)?, column)
        },
    )
}

/// A block copy on the device, without waiting.
pub(crate) fn copy_blocks(
    device: TtDevice,
    a: BufferId,
    moves: Vec<BlockMove>,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "copy_blocks",
        device,
        dims,
        || "block copy".into(),
        move |engine, ids| engine.copy_blocks(ids.get(a)?, &moves, dims),
    )
}

pub(crate) fn repack(
    device: TtDevice,
    a: BufferId,
    sources: Vec<[usize; 2]>,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "repack",
        device,
        dims,
        || "native repack".into(),
        move |engine, ids| engine.repack(ids.get(a)?, &sources, dims),
    )
}

pub(crate) fn gather_indexed(
    device: TtDevice,
    input: BufferId,
    indices: BufferId,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "gather_indexed",
        device,
        dims,
        || "checked resident indices".into(),
        move |engine, ids| engine.gather_indexed(ids.get(input)?, ids.get(indices)?),
    )
}

/// `table`'s rows chosen by `indices` (a resident `[1, n]` I32 buffer), `block` of them an index:
/// the result is `dims`, `[n block, table columns]`.
pub(crate) fn select_rows(
    device: TtDevice,
    table: BufferId,
    indices: BufferId,
    block: usize,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "select_rows",
        device,
        dims,
        || "checked resident row select".into(),
        move |engine, ids| engine.select_rows(ids.get(table)?, ids.get(indices)?, block),
    )
}

/// `table`'s rows for each tap of `indices` (a resident `[taps, n]` I32
/// buffer), side by side: `dims` is `[n, tt_kernels::index::select_taps_cols(..)]`.
pub(crate) fn select_taps(
    device: TtDevice,
    table: BufferId,
    indices: BufferId,
    zero_row: bool,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "select_taps",
        device,
        dims,
        || "checked resident tap select".into(),
        move |engine, ids| engine.select_taps(ids.get(table)?, ids.get(indices)?, zero_row),
    )
}

/// A `[1, n]` 32-bit row folded into `dims` on the card, the tail `fill`'s bits
/// (`Session::fold_row`): a new buffer, named before the job runs.
pub(crate) fn fold_row(
    device: TtDevice,
    a: BufferId,
    dims: [usize; 2],
    fill: u32,
) -> (BufferId, [usize; 2]) {
    submit(
        "fold_row",
        device,
        dims,
        || "a resident row".into(),
        move |engine, ids| engine.fold_row(ids.get(a)?, dims, fill),
    )
}

/// `a` (`[rows, k]`, 32-bit) laid out as a column-block operand on the card
/// (`Session::spread_cols`): a new buffer of `dims` (`[ceil(rows / 32) k 32, 32]`), named
/// before the job runs.
pub(crate) fn spread_cols(
    device: TtDevice,
    a: BufferId,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "spread_cols",
        device,
        dims,
        || "a column spread".into(),
        move |engine, ids| engine.spread_cols(ids.get(a)?),
    )
}

/// One row's runs of `a` as the rows of a new buffer on the card (`Session::split_row`), without
/// waiting: a head split, spread over the source tiles.
pub(crate) fn split_row(
    device: TtDevice,
    a: BufferId,
    s: tt_kernels::tensor::RowSplit,
) -> (BufferId, [usize; 2]) {
    submit(
        "split_row",
        device,
        [s.rows, s.w],
        || "split row".into(),
        move |engine, ids| engine.split_row(ids.get(a)?, s),
    )
}

/// `[rows, cols]` of the one-tile-row buffer `a` from column `first_col` as a view to be read
/// (`DramTensor::read_view`), without waiting: no job.
pub(crate) fn read_view(
    device: TtDevice,
    a: BufferId,
    first_col: usize,
    rows: usize,
    cols: usize,
) -> (BufferId, [usize; 2]) {
    submit(
        "read_view",
        device,
        [rows, cols],
        move || format!("read view of columns {first_col}..{}", first_col + cols),
        move |engine, ids| engine.read_view(ids.get(a)?, first_col, rows, cols),
    )
}

pub(crate) fn repack_many(
    device: TtDevice,
    inputs: Vec<BufferId>,
    sources: Vec<(usize, [usize; 2])>,
    dims: [usize; 2],
) -> (BufferId, [usize; 2]) {
    submit(
        "repack_many",
        device,
        dims,
        || "multiple resident sources".into(),
        move |engine, ids| {
            let inputs = inputs
                .iter()
                .map(|&a| ids.get(a))
                .collect::<Result<Vec<_>, _>>()?;
            engine.repack_many(&inputs, &sources, dims)
        },
    )
}
