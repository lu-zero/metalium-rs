//! Rows added into a tensor at the rows an index names.

use std::sync::Arc;

use tt_isa::dm::{record, TILE_SLOT};

use super::eltwise::eltwise_rows;
use super::error::{Result, TensorError};
use super::work::{Job, Step};
use super::{DramTensor, Elem};

/// `out`'s rows plus `values`' rows at the rows `indices` name, in index order, written over
/// `out` in place: Burn's `select_add` along rows (an embedding's gradient), the indices resident
/// (`[n, 1]` I32) and never read by the host. One job a group of `out`'s tile columns (no two
/// jobs touch one byte), and in it one block an index: the index's tile read, `SELECT_ROWS` of
/// `out`'s row `indices[j]` and of `values`' row `j` (`positions`, `[n, 1]` I32, holds `j`), an
/// `ADD` of the two (`kind::ADD`, the row's tiles), and `SCATTER_ROWS` of the sum back to row
/// `indices[j]`. Both records' slots are unknown to the region's footprint check, so each
/// block's gather waits for the block before to be written out and released
/// (`RELEASED`, `Release::Written`) and a row repeated reads the sum the last one wrote: each row's
/// additions are made in index order, bit for bit Flex's loop. An index outside `out`'s rows is
/// the select's `DOMAIN`.
pub(crate) fn select_add_rows_jobs(
    out: &DramTensor,
    indices: &DramTensor,
    positions: &DramTensor,
    values: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    use crate::sfpu::kernel::{self as sk, Operands};
    use crate::sfpu::ops::{code_for_rows, Broadcast};
    use tt_isa::dm::op;
    let n = indices.rows;
    out.expect("a select-add's table", Elem::F32)?;
    values.expect("a select-add's values", Elem::F32)?;
    indices.expect("a select-add's indices", Elem::I32)?;
    positions.expect("a select-add's positions", Elem::I32)?;
    if n == 0
        || indices.cols != 1
        || (positions.rows, positions.cols) != (n, 1)
        || (values.rows, values.cols) != (n, out.cols)
        || out.rows == 0
        || out.rows > i32::MAX as usize
        || !out.placement.owned()
    {
        return Err(TensorError::Shape(format!(
            "a select-add of [{n}, {}] indices and [{}, {}] values into an owned [{}, {}] table",
            indices.cols, values.rows, values.cols, out.rows, out.cols
        )));
    }
    let ct = out.grid()[1];
    // A block's slots: the index and position tiles, then a group's columns of `out`'s row,
    // `values`' row and their sum.
    let room = ((crate::l1::arena().len() / TILE_SLOT) as usize).saturating_sub(2) / 3;
    let width = ct
        .div_ceil(units.max(1))
        .clamp(1, room.min(SELECT_ADD_TILES));
    let base = tt_isa::l1::DATA.base;
    let (idx_at, pos_at) = (base, base + TILE_SLOT);
    let slots = width as u64 * TILE_SLOT;
    let [a_at, b_at, o_at] = [0, 1, 2].map(|k| base + 2 * TILE_SLOT + k * slots);
    if !tt_isa::l1::DATA.contains(base, 2 * TILE_SLOT + 3 * slots) {
        return Err(TensorError::Shape(
            "a select-add's slots are outside the data arena".into(),
        ));
    }
    crate::l1::note_planned_top(o_at + slots);
    let (_, add) = code_for_rows(
        crate::kind::ADD,
        [0.0, 0.0],
        Broadcast::None,
        eltwise_rows(crate::kind::ADD, 1),
    )
    .ok_or_else(|| TensorError::Shape("no ADD program".into()))?;
    let (out_ref, values_ref) = (out.tensor_ref().encode(), values.tensor_ref().encode());
    let read_tile = |range: tt_isa::dram::DramRange, at: u64, port: u32| {
        [
            op::READ,
            range.channel().index() as u32,
            port % tt_isa::dram::PORTS as u32,
            range.offset() as u32,
            at as u32,
            range.len() as u32,
            0,
            0,
        ]
    };
    let mut jobs = Vec::new();
    for g in 0..ct.div_ceil(width) {
        let (j0, j1) = (g * width, ((g + 1) * width).min(ct));
        let cols = j1 - j0;
        let planned = sk::plan_layout(cols, Operands::Binary)
            .map_err(|e| TensorError::Shape(e.to_string()))?;
        let layout = sk::Layout {
            tiles: cols,
            a_at,
            b_at: Some(b_at),
            b_once: false,
            b_per: None,
            c_at: None,
            out_at: o_at,
            sems: planned.sems,
            init: planned.init,
        };
        let (roles, loops) = sk::roles_code(&layout, Operands::Binary, &add);
        let (roles, loops) = (Arc::new(roles), Arc::new(loops));
        let mut job = Vec::new();
        for j in 0..n {
            // Index `j` is row `q` of its tile: the records read it at `(0, 0)` of the slot that
            // row starts.
            let q = (j % 32) as u64;
            let row = (q / 16 * 512 + q % 16 * 16) * 4;
            let mut gather = vec![
                read_tile(indices.tile(j / 32, 0), idx_at, 0),
                read_tile(positions.tile(j / 32, 0), pos_at, 1),
                [
                    record::SELECT_ROWS,
                    (idx_at + row) as u32,
                    1,
                    out.rows as u32,
                    j0 as u32,
                    cols as u32,
                    a_at as u32,
                    0,
                ],
            ];
            gather.extend(out_ref);
            gather.push([
                record::SELECT_ROWS,
                (pos_at + row) as u32,
                1,
                n as u32,
                j0 as u32,
                cols as u32,
                b_at as u32,
                0,
            ]);
            gather.extend(values_ref);
            let mut scatter = vec![[
                record::SCATTER_ROWS,
                (idx_at + row) as u32,
                1,
                out.rows as u32,
                j0 as u32,
                cols as u32,
                o_at as u32,
                0,
            ]];
            scatter.extend(out_ref);
            job.extend([
                Step::List {
                    what: "select-add gather",
                    entries: gather,
                },
                Step::Kernel {
                    roles: roles.clone(),
                    init: layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops: loops.clone(),
                    half: None,
                },
                Step::List {
                    what: "select-add scatter",
                    entries: scatter,
                },
            ]);
        }
        jobs.push(job);
    }
    Ok(jobs)
}

/// The most tile columns one [`select_add_rows_jobs`] job takes: as a row select's group.
const SELECT_ADD_TILES: usize = 24;
