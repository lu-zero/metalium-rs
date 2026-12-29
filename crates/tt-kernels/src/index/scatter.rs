//! Rows, or segments of rows, written in place where an index the card holds says.

use tt_isa::dm::{fill, op, record, TILE_DATA, TILE_SLOT};

use crate::tensor::{DramTensor, Elem, Job, Result, Step, TensorError, TransferBatch};

/// Tile columns a [`scatter_rows_jobs`] batch stages, as [`SELECT_TILES`].
///
/// [`SELECT_TILES`]: super::select::SELECT_TILES
const SCATTER_TILES: usize = 24;

/// The fewest indices a [`scatter_rows_jobs`] job writes when it splits one batch's indices
/// between jobs.
pub(crate) const SCATTER_SPLIT_ROWS: usize = 4;

/// What a row scatter promises where an index repeats ([`scatter_rows_jobs`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Repeats {
    /// The last one's row is written: past 32 indices, one unit holds every batch of a tile column.
    LastWins,
    /// No promise for that row, whose datums may come from any of its indices; every row named
    /// once is written exactly. The batches are then dealt over the units. For a caller whose
    /// repeats all name one spare row it writes itself afterwards (`Session::route_pages`).
    Unordered,
}

/// The most indices whose batches a session writes as one op after another ([`scatter_batches`]).
const SCATTER_BATCHED_ROWS: usize = 256;

/// Whether a scatter of `n` indices over `ct` tile columns, the last of equal ones winning, is
/// better as an op a batch of 32, one after another, than as one op whose every batch waits on a
/// unit a tile column: few batches, and units enough that a batch's own index ranges
/// ([`SCATTER_SPLIT_ROWS`]) take at least four times the columns'. Measured on narrow rows (a
/// draft's 128 head rows of 128 BF16 columns): 101 us a write as one op on four units, 9 us an op
/// of 32 rows on 32.
pub(crate) fn scatter_batches(n: usize, ct: usize, units: usize) -> bool {
    n > 32 && n <= SCATTER_BATCHED_ROWS && units.min(ct * 32 / SCATTER_SPLIT_ROWS) >= 4 * ct
}

/// The work [`scatter_rows_jobs`] can share between units, for a session to choose them by:
/// each job's tile columns, and for one batch of indices (32 or fewer) its index ranges too.
pub(crate) fn scatter_rows_work(dst: &DramTensor, n: usize, values_tiles: usize) -> usize {
    if n <= 32 {
        dst.grid()[1] * n.div_ceil(SCATTER_SPLIT_ROWS)
    } else {
        values_tiles
    }
}

/// `values`' rows written over rows of `dst` in place, `dst` row `indices[i]`
/// becoming `values` row `i` -- Burn's `scatter_nd` with `Assign` over whole
/// rows, a cache write at a position the card holds -- with no host address:
/// each batch reads one tile of 32 indices and the values' tile row, and NC's
/// [`record::SCATTER_ROWS`] turns them into the destination's face-row
/// writes. `indices` is a resident I32 tensor, `[1, n]` or (`column`) `[n,
/// 1]`, and `values` is `[n, dst.cols]` of `dst`'s element.
///
/// The job list depends on the shapes alone (the indices are read where they
/// run), so a trace replays it with the indices it finds. An index outside
/// `0..dst.rows` stops the mover with `DOMAIN` before that batch writes a
/// datum. When indices repeat, the last one's row is written, at any spread:
/// each job owns a group of tile columns for every index (no two units write
/// one address), its batches in index order, a batch's writes acknowledged
/// before the next batch's are issued (the writer's credit pop), and within a
/// batch the record writes a repeated row once, from its last index. With one
/// batch of indices (32 or fewer: a decode step's row a head), units left
/// over after the column groups split the indices into ranges, at least
/// [`SCATTER_SPLIT_ROWS`] each: every job reads every index, and a
/// repeated row is written only by the job whose range holds its last index
/// (`record::scatter_rows_range`), so still once.
///
/// That order keeps more than 32 indices of one tile column on one unit. Under
/// [`Repeats::Unordered`] the units past the column groups take runs of the batches instead, up
/// to one unit a batch. Units then write different rows of one tile, and neighbouring face rows
/// share a 64-byte GDDR word (a tile's data starts 16 bytes into one): writes of 64 bytes at
/// 16-byte congruence, as one unit's own through several ports.
pub(crate) fn scatter_rows_jobs(
    dst: &DramTensor,
    indices: &DramTensor,
    values: crate::tensor::BlockOperand<'_>,
    column: bool,
    repeats: Repeats,
    units: usize,
) -> Result<Vec<Job>> {
    // The values' block: whole tiles of its tensor, each tile read where it lies.
    if !crate::tensor::block_fits(values.tensor, values.at, values.dims) {
        return Err(TensorError::Shape(format!(
            "a row scatter's values: a [{}, {}] block at {:?} of a [{}, {}] tensor is not whole \
             tiles",
            values.dims[0], values.dims[1], values.at, values.tensor.rows, values.tensor.cols
        )));
    }
    let (v0, vt) = ([values.at[0] / 32, values.at[1] / 32], values.tensor);
    indices.expect("resident row scatter indices", Elem::I32)?;
    let n = if column { indices.rows } else { indices.cols };
    let one = if column { indices.cols } else { indices.rows };
    if !dst.placement.owned() {
        return Err(TensorError::Shape(
            "a view's slots are another tensor's: write that one".into(),
        ));
    }
    if n == 0
        || one != 1
        || dst.rows == 0
        || dst.cols == 0
        || dst.rows > i32::MAX as usize
        || values.dims != [n, dst.cols]
        || vt.elem != dst.elem
    {
        return Err(TensorError::Shape(format!(
            "a resident row scatter needs [1, n] or [n, 1] indices and [n, {}] values of {:?}: \
             got {:?} indices of [{}, {}] and [{}, {}] {:?} values",
            dst.cols,
            dst.elem,
            [indices.rows, indices.cols],
            indices.rows,
            indices.cols,
            values.dims[0],
            values.dims[1],
            vt.elem,
        )));
    }
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("row scatter index tiles", 2 * TILE_SLOT, 64, 0..1);
    let slots = req.scratch(
        "row scatter staged tiles",
        2 * SCATTER_TILES as u64 * TILE_SLOT,
        64,
        0..1,
    );
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, stage) = (layout.addr(idx), layout.addr(slots));
    // The mover does not check that `SCATTER_ROWS`'s slots are in the data
    // arena (`record::SCATTER_ROWS`); they come from this plan, and this is
    // the check that says so.
    if !tt_isa::l1::DATA.contains(idx, 2 * TILE_SLOT)
        || !tt_isa::l1::DATA.contains(stage, 2 * SCATTER_TILES as u64 * TILE_SLOT)
    {
        return Err(TensorError::Shape(
            "the row scatter's slots are outside the data arena".into(),
        ));
    }
    let ct = dst.grid()[1];
    // Column groups, as many as there are units to share them (each a job):
    // a job holds every index batch of its columns, in order.
    let width = ct.div_ceil(units.max(1)).clamp(1, SCATTER_TILES);
    let groups = ct.div_ceil(width);
    // One batch: the units past the groups split its indices.
    let parts = if n <= 32 {
        (units.max(1) / groups).clamp(1, n.div_ceil(SCATTER_SPLIT_ROWS))
    } else {
        1
    };
    let ranges: Vec<std::ops::Range<usize>> = (0..parts)
        .map(|p| p * n / parts..(p + 1) * n / parts)
        .collect();
    // More batches: one job a group holds them all, in order, or runs of them dealt over the units.
    let total = n.div_ceil(32);
    let shares = match repeats {
        Repeats::Unordered => (units.max(1) / groups).clamp(1, total),
        Repeats::LastWins => 1,
    };
    let shares: Vec<std::ops::Range<usize>> = (0..shares)
        .map(|q| q * total / shares..(q + 1) * total / shares)
        .collect();
    let dst_ref = dst.tensor_ref().encode();
    // A BF16 tensor's rows are 32-byte face-rows (a BF16 KV cache); no other packed one is taken.
    let half = match dst.elem {
        Elem::BF16 => record::SCATTER_ROWS_BF16,
        Elem::Packed(_) => {
            return Err(TensorError::Elem {
                op: "a resident row scatter".into(),
                got: dst.elem,
                wants: Elem::F32,
            })
        }
        _ => 0,
    };
    let flags = half
        | if column {
            record::SCATTER_ROWS_COLUMN
        } else {
            0
        };
    let read = |range: tt_isa::dram::DramRange, at: u64, port: usize| {
        [
            op::READ,
            range.channel().index() as u32,
            (port % tt_isa::dram::PORTS as usize) as u32,
            range.offset() as u32,
            at as u32,
            range.len() as u32,
            0,
            0,
        ]
    };
    let jobs = (0..groups)
        .flat_map(|g| shares.iter().map(move |q| (g, q.clone())))
        .flat_map(|(g, q)| ranges.iter().map(move |r| (g, q.clone(), r.clone())))
        .map(|(g, share, rows)| {
            let (j0, j1) = (g * width, ((g + 1) * width).min(ct));
            let flags = if parts > 1 {
                flags | record::scatter_rows_range(rows.start as u32..rows.end as u32)
            } else {
                flags
            };
            let batches = share
                .enumerate()
                .map(|(i, b)| {
                    let at = idx + (i % 2) as u64 * TILE_SLOT;
                    let first = stage + (i % 2 * SCATTER_TILES) as u64 * TILE_SLOT;
                    let index_tile = if column {
                        indices.tile(b, 0)
                    } else {
                        indices.tile(0, b)
                    };
                    // Sixteen indices or fewer sit in face 0, which the record reads alone:
                    // its row 0 (`[1, n]`), or its first rows' column 0 (`[n, 1]`), from
                    // `TILE_DATA` on. A decode step's one position is 64 bytes, not the tile.
                    let count = 32.min(n - b * 32) as u64;
                    let read_index = if count <= 16 {
                        let len = if column { count * 64 } else { 64 };
                        let mut r = read(index_tile, at, 0);
                        r[3] = (index_tile.offset() + TILE_DATA) as u32;
                        r[4] = (at + TILE_DATA) as u32;
                        r[5] = len as u32;
                        r
                    } else {
                        read(index_tile, at, 0)
                    };
                    let mut read_side = vec![read_index];
                    for j in j0..j1 {
                        let slot = first + (j - j0) as u64 * TILE_SLOT;
                        read_side.push(read(vt.tile(v0[0] + b, v0[1] + j), slot, j - j0 + 1));
                    }
                    let mut write = vec![[
                        record::SCATTER_ROWS,
                        at as u32,
                        32.min(n - b * 32) as u32,
                        dst.rows as u32,
                        j0 as u32,
                        (j1 - j0) as u32,
                        first as u32,
                        flags,
                    ]];
                    write.extend(dst_ref);
                    TransferBatch {
                        read: read_side,
                        write,
                    }
                })
                .collect();
            vec![Step::Transfer {
                what: "resident row scatter",
                depth: 2,
                batches,
            }]
        })
        .collect();
    Ok(jobs)
}

/// The tile columns of a segment a [`scatter_row_segments_jobs`] job takes, to deal its jobs by.
pub(crate) fn scatter_row_segments_work(values: crate::tensor::BlockOperand<'_>) -> usize {
    values.dims[1].div_ceil(32)
}

/// One row of `dst` written in place from values that lie as `g` stored rows, side by side:
/// `values` is a `[g, S]` block, and its row `k` (a *segment*) becomes `dst`'s columns
/// `k S..(k + 1) S` of row `indices[0]` -- [`scatter_rows_jobs`]'s write of the `[1, g S]` row
/// those segments make, with no repack of them into that row first. A decode step's keys or
/// values as a per-head norm or RoPE leaves them (`[kv_heads, head_dim]`, a head a stored row),
/// written into a position-major cache's row (`[max_len, kv_heads head_dim]`): any model, any
/// head count up to 32 and any head width that is whole tiles.
///
/// `indices` is one resident I32 index (`[1, 1]`), read where it lies, so a trace replays the job
/// list with the index it finds; one outside `0..dst.rows` stops the mover with `DOMAIN` before a
/// datum is written. `S` is a multiple of 32 and `g S` is `dst`'s width; the block starts on a tile
/// column, and its `g` rows lie in one tile row (from any row of it: a card's heads of a cache
/// placed by heads). `values` and `dst` share an element: 32-bit, or BF16 (32-byte face-rows).
/// Anything else is refused by name.
///
/// Each job takes a group of the block's tile columns, in order over the units (as many as the
/// block's tile columns, at most), and reads them whole, with the index. B then copies the index into the index slot's first `r + 1` words (`r` the block's
/// last row in its tile row; `op::COPY_WORDS`, which waits for the reads), and NC writes each
/// segment by its own [`record::SCATTER_ROWS`]: staged row `r_k` (segment `k`'s) at the index in
/// word `r_k`, the record's indices `0..=r_k` (each the step's index) and its range `r_k` alone.
/// No later index of a record names its row, so the record writes it, once (the record's
/// last-index rule), and no two records or jobs write one address.
pub(crate) fn scatter_row_segments_jobs(
    dst: &DramTensor,
    indices: &DramTensor,
    values: crate::tensor::BlockOperand<'_>,
    units: usize,
) -> Result<Vec<Job>> {
    let vt = values.tensor;
    let [g, width] = values.dims;
    let [a0, a1] = values.at;
    indices.expect("resident segment scatter index", Elem::I32)?;
    if !dst.placement.owned() {
        return Err(TensorError::Shape(
            "a view's slots are another tensor's: write that one".into(),
        ));
    }
    let r0 = a0 % 32;
    if [indices.rows, indices.cols] != [1, 1]
        || g == 0
        || width == 0
        || width % 32 != 0
        || a1 % 32 != 0
        || r0 + g > 32
        || a0 + g > vt.rows
        || a1 + width > vt.cols
        || g.checked_mul(width) != Some(dst.cols)
        || dst.rows == 0
        || dst.rows > i32::MAX as usize
        || vt.elem != dst.elem
    {
        return Err(TensorError::Shape(format!(
            "a resident segment scatter needs one index ([1, 1]) and a [g, S] block of {:?} \
             values, S whole tiles and g S = {} (the row's width), its rows in one tile row from \
             a tile column: got [{}, {}] indices and a [{g}, {width}] {:?} block at {:?} of a \
             [{}, {}] tensor",
            dst.elem, dst.cols, indices.rows, indices.cols, vt.elem, values.at, vt.rows, vt.cols,
        )));
    }
    let half = match dst.elem {
        Elem::BF16 => record::SCATTER_ROWS_BF16,
        Elem::Packed(_) => {
            return Err(TensorError::Elem {
                op: "a resident segment scatter".into(),
                got: dst.elem,
                wants: Elem::F32,
            })
        }
        _ => 0,
    };
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("segment scatter index tile", TILE_SLOT, 64, 0..1);
    let slots = req.scratch(
        "segment scatter staged tiles",
        SCATTER_TILES as u64 * TILE_SLOT,
        64,
        0..1,
    );
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, stage) = (layout.addr(idx), layout.addr(slots));
    // As `scatter_rows_jobs`: the mover does not check `SCATTER_ROWS`'s slots are in the data
    // arena; this plan placed them, and this is the check that says so.
    if !tt_isa::l1::DATA.contains(idx, TILE_SLOT)
        || !tt_isa::l1::DATA.contains(stage, SCATTER_TILES as u64 * TILE_SLOT)
    {
        return Err(TensorError::Shape(
            "the segment scatter's slots are outside the data arena".into(),
        ));
    }
    let ct = width / 32;
    let (tr, c0) = (a0 / 32, a1 / 32);
    let per_job = ct.div_ceil(units.max(1)).clamp(1, SCATTER_TILES);
    let dst_ref = dst.tensor_ref().encode();
    let read = |range: tt_isa::dram::DramRange, at: u64, port: usize| {
        [
            op::READ,
            range.channel().index() as u32,
            (port % tt_isa::dram::PORTS as usize) as u32,
            range.offset() as u32,
            at as u32,
            range.len() as u32,
            0,
            0,
        ]
    };
    // The index: its first face-row (64 bytes, the step's one index in word 0), then copied into
    // words `1..=r` of the slot as `SCATTER_ROWS` reads them (`(0, r)`: words `0..16`, then
    // `16..32` a face on).
    let index_tile = indices.tile(0, 0);
    let mut index_read = read(index_tile, idx, 0);
    index_read[3] = (index_tile.offset() + TILE_DATA) as u32;
    index_read[4] = (idx + TILE_DATA) as u32;
    index_read[5] = 64;
    let words = (r0 + g) as u32;
    let word0 = (idx + TILE_DATA) as u32;
    let mut index_side = vec![index_read];
    if words > 1 {
        index_side.push([
            op::COPY_WORDS,
            word0,
            word0 + 4,
            words.min(16) - 1,
            0,
            4,
            0,
            0,
        ]);
    }
    if words > 16 {
        index_side.push([op::COPY_WORDS, word0, word0 + 1024, words - 16, 0, 4, 0, 0]);
    }
    let jobs = (0..ct)
        .step_by(per_job)
        .map(|j0| {
            let j1 = (j0 + per_job).min(ct);
            let mut read_side = index_side.clone();
            for j in j0..j1 {
                let slot = stage + (j - j0) as u64 * TILE_SLOT;
                read_side.push(read(vt.tile(tr, c0 + j), slot, j - j0 + 1));
            }
            let mut write = Vec::new();
            for k in 0..g {
                let r = (r0 + k) as u32;
                write.push([
                    record::SCATTER_ROWS,
                    idx as u32,
                    r + 1,
                    dst.rows as u32,
                    (k * ct + j0) as u32,
                    (j1 - j0) as u32,
                    stage as u32,
                    half | record::scatter_rows_range(r..r + 1),
                ]);
                write.extend(dst_ref);
            }
            vec![Step::Transfer {
                what: "resident row scatter (segments)",
                depth: 1,
                batches: vec![TransferBatch {
                    read: read_side,
                    write,
                }],
            }]
        })
        .collect();
    Ok(jobs)
}

/// Tile row `tile_row` of `out` all zeros, padding too: one staged tile made
/// zero on the card (a `FILL` leaves datum `(0, 0)` and zeroes the rest; a
/// `COPY_WORDS` spreads datum `(0, 1)` over all of them) and written to each
/// tile of the row. For [`crate::session::Session::select_taps`]'s zero row,
/// where a table with whole tile rows is copied into one a row longer.
pub(crate) fn zero_tile_row_jobs(out: &DramTensor, tile_row: usize) -> Result<Vec<Job>> {
    let [rt, ct] = out.grid();
    if tile_row >= rt {
        return Err(TensorError::Shape(format!(
            "tile row {tile_row} of a tensor of {rt}"
        )));
    }
    let mut req = crate::l1::Requirements::new(1);
    let zero = req.scratch("zero tile", TILE_SLOT, 64, 0..1);
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let zero = layout.addr(zero);
    let batches = (0..ct)
        .collect::<Vec<_>>()
        .chunks(128)
        .map(|js| TransferBatch {
            read: vec![
                [op::FILL, 0, fill::param(1, 1), zero as u32, 0, 0, 0, 0],
                [
                    op::COPY_WORDS,
                    (zero + TILE_DATA + 4) as u32,
                    (zero + TILE_DATA) as u32,
                    1024,
                    0,
                    4,
                    0,
                    0,
                ],
            ],
            write: js
                .iter()
                .enumerate()
                .map(|(k, &j)| {
                    let to = out.tile(tile_row, j);
                    [
                        op::WRITE,
                        to.channel().index() as u32,
                        k as u32 % tt_isa::dram::PORTS as u32,
                        (to.offset() + TILE_DATA) as u32,
                        (zero + TILE_DATA) as u32,
                        4096,
                        0,
                        0,
                    ]
                })
                .collect(),
        })
        .collect();
    Ok(vec![vec![Step::Transfer {
        what: "zero tile row",
        depth: 1,
        batches,
    }]])
}
