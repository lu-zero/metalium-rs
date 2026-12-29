//! Rows of a table picked by an index the card holds, whole or a few taps of each.

use tt_isa::dm::{fill, op, record, TILE_DATA, TILE_SLOT};

use crate::tensor::{runs, DramTensor, Elem, Job, Result, Step, TensorError, TransferBatch};

/// Output tile columns a [`select_rows_jobs`] batch stages: each half of the
/// staging holds this many tiles (about 100 KB), and the two halves alternate
/// so NC writes one out while B reads the next.
pub(super) const SELECT_TILES: usize = 24;

/// The tiles of one [`select_taps_jobs`] batch, for an output of `rows` tile rows of `tiles`: a
/// batch is part of one row. As narrow as gives every unit a batch where the rows alone do not (a
/// decode step's one row of 64 tiles is 64 batches, not 3: a ragged batch fills its staged tiles'
/// other rows a word at a time, ~10 us a tile). Narrower where the unit with the most tiles then has
/// a tenth fewer: 65 rows of 16 on 120 units are 65 batches of 16, one a unit and 55 units idle, or
/// 1,040 of 1, 9 a unit. A tenth, since each batch reads its indices again and lengthens a trace.
pub(super) fn select_width(tiles: usize, rows: usize, units: usize) -> usize {
    let (rows, units) = (rows.max(1), units.max(1));
    // The most a unit does, in quarter tiles: a batch's own reads are taken as one.
    let most = |w: usize| (rows * tiles.div_ceil(w)).div_ceil(units) * (4 * w + 1);
    let whole = tiles.div_ceil((units / rows).max(1)).clamp(1, SELECT_TILES);
    let best = (1..=whole).rev().min_by_key(|&w| most(w)).unwrap_or(whole);
    if 10 * most(best) <= 9 * most(whole) {
        best
    } else {
        whole
    }
}

/// Batches a job of [`select_rows_jobs`] may hold before the work is split
/// over more tiles than there are.
pub(super) const SELECT_BATCHES: usize = 64;

/// A new `[n, table.cols]` tensor whose row `i` is row `indices[i]` of
/// `table`, bit for bit, `indices` an `[1, n]` I32 tensor on the card -- an
/// embedding's lookup, with no address built on the host: each batch reads
/// one tile of 32 indices and B's [`record::SELECT_ROWS`] turns them into
/// the table's face-row reads, so a lookup is `2 x` tile columns reads a
/// row, however many rows the table has. The job list depends on the shapes
/// alone (the index is read where it runs), so a trace replays it with the
/// indices it finds. An index outside `0..table.rows` stops the mover with
/// `DOMAIN` before it reads a datum.
///
/// `output`'s rows past `n` in its last tile row are zero (the batch's
/// `FILL`), its columns past `cols` are the table's.
///
/// With `block` (2, 4, 8 or 16; 1: as above) an index names that many rows, from a multiple of it
/// on: `output`, `[n block, table.cols]`, holds block `indices[i]` at rows `i block` on, each block
/// one read a face of a tile column (`record::select_rows_block`), and an index outside the
/// table's `table.rows / block` whole blocks is `DOMAIN`.
pub(crate) fn select_rows_jobs(
    table: &DramTensor,
    indices: &DramTensor,
    block: usize,
    output: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    if indices.rows != 1 || !block.is_power_of_two() || block > 16 || table.rows < block {
        return Err(TensorError::Shape(format!(
            "blocks of {block} rows of [{}, {}] at [{}, {}] indices: 1, 2, 4, 8 or 16 rows, one \
             row of indices",
            table.rows, table.cols, indices.rows, indices.cols
        )));
    }
    select_taps_jobs(table, indices, table.rows / block, block, output, units)
}

/// The columns of a [`select_taps_jobs`] output for `taps` taps of `table`:
/// every tap but the last a whole number of tile columns, so each tap's
/// first column is a tile's.
pub fn select_taps_cols(table_cols: usize, taps: usize) -> usize {
    (taps - 1) * table_cols.div_ceil(32) * 32 + table_cols
}

/// [`select_rows_jobs`] for several index rows at once: `indices` is a
/// `[taps, n]` I32 tensor and `output`, `[n, select_taps_cols(table.cols,
/// taps)]`, holds at row `i` the rows `indices[t][i]` of `table` side by side,
/// tap `t` from tile column `t * ct` (`ct` the table's tile columns) -- an
/// im2col's patch matrix when the table is an NHWC activation and the
/// indices its windows. A tap's columns past `table.cols` are the table's
/// padding, as the last tap's are.
///
/// `bound` is the number of rows an index may name: `table.rows`, or one more
/// when the table's first padding row is in its last tile row (`table.rows %
/// 32 != 0`) and the caller has made it zero, so a padding tap reads zeros.
///
/// Tap `t`'s index is row `t % 32` of its index tile: the record reads its 32
/// indices from row 0 of the slot at `idx_at`, so `idx_at` is moved by that
/// row's place in the face layout. A batch is one output tile row and up to
/// [`SELECT_TILES`] of its tiles; it reads the (at most two) index tiles its
/// taps are in, then one record a tap.
///
/// `block` is how many rows an index names (one tap: [`select_blocks_jobs`]), `bound` in blocks. An
/// output tile row's `32 / block` indices are then part of their tile's row, which `idx_at` is moved
/// to in the same way.
pub(crate) fn select_taps_jobs(
    table: &DramTensor,
    indices: &DramTensor,
    bound: usize,
    block: usize,
    output: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    indices.expect("resident row select indices", Elem::I32)?;
    let (taps, n) = (indices.rows, indices.cols);
    let [trt, ct] = table.grid();
    if n == 0
        || taps == 0
        || table.rows == 0
        || table.cols == 0
        || (block > 1 && taps > 1)
        || bound < table.rows / block
        || bound * block > trt * 32
        || bound * block > i32::MAX as usize
        || [output.rows, output.cols] != [n * block, select_taps_cols(table.cols, taps)]
        || output.elem != table.elem
    {
        return Err(TensorError::Shape(
            "a resident row select needs [taps, n] indices, a bound within the table's tile \
             rows and an [n, taps x cols] output of the table's"
                .into(),
        ));
    }
    // A BF16 table (roadmap W1, the BF16 lookup): its tiles staged at the FP32 slots' stride,
    // its rows of the other face-row parity read into an aside region first
    // (`record::SELECT_ROWS_BF16`), one for every record in turn: B finishes a record's copies
    // before it reads for the next.
    let half = match table.elem {
        Elem::BF16 => true,
        Elem::F32 | Elem::I32 | Elem::Bool => false,
        other => {
            return Err(TensorError::Elem {
                op: "a resident row select's table".into(),
                got: other,
                wants: Elem::F32,
            })
        }
    };
    let aside_bytes = if half && block == 1 {
        SELECT_TILES as u64 * 32 * 128
    } else {
        0
    };
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("row select index tiles", 2 * TILE_SLOT, 64, 0..1);
    let slots = req.scratch(
        "row select staged tiles",
        2 * SELECT_TILES as u64 * TILE_SLOT,
        64,
        0..1,
    );
    let aside =
        (aside_bytes > 0).then(|| req.scratch("row select BF16 aside rows", aside_bytes, 64, 0..1));
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, stage) = (layout.addr(idx), layout.addr(slots));
    let aside = aside.map_or(0, |a| layout.addr(a));
    // The mover does not check that `SELECT_ROWS`'s slots are in the data
    // arena (`record::SELECT_ROWS`); they come from its plan, and this is the
    // check that says so.
    if !tt_isa::l1::DATA.contains(idx, 2 * TILE_SLOT)
        || !tt_isa::l1::DATA.contains(stage, 2 * SELECT_TILES as u64 * TILE_SLOT)
        || (aside_bytes > 0 && !tt_isa::l1::DATA.contains(aside, aside_bytes))
    {
        return Err(TensorError::Shape(
            "the row select's slots are outside the data arena".into(),
        ));
    }
    let ort = output.grid()[0];
    // One batch a tile row of the output and a group of its tap-major tiles: groups narrow
    // enough that the units share the tiles evenly ([`select_width`]).
    let tiles = taps * ct;
    let width = select_width(tiles, ort, units);
    let groups = tiles.div_ceil(width);
    let table_ref = table.tensor_ref().encode();
    let mut jobs = Vec::new();
    for run in runs(ort * groups, units, SELECT_BATCHES) {
        let batches = run
            .enumerate()
            .map(|(b, item)| {
                let (oi, g) = (item / groups, item % groups);
                let (k0, k1) = (g * width, ((g + 1) * width).min(tiles));
                let count = 32.min(n * block - oi * 32);
                let first = stage + (b % 2 * SELECT_TILES) as u64 * TILE_SLOT;
                // The first of this tile row's indices, in the index tile's row.
                let index_at = tt_isa::dm::face_index(0, oi % block * (32 / block)) as u64 * 4;
                // The index tile rows this group's taps are in: at most two,
                // as a group holds at most `SELECT_TILES` < 32 taps.
                let tile_rows = [k0 / ct / 32, (k1 - 1) / ct / 32];
                let mut read = Vec::new();
                for (s, &tr) in tile_rows.iter().enumerate() {
                    if s == 1 && tr == tile_rows[0] {
                        break;
                    }
                    let range = indices.tile(tr, oi / block);
                    read.push([
                        op::READ,
                        range.channel().index() as u32,
                        0,
                        range.offset() as u32,
                        (idx + s as u64 * TILE_SLOT) as u32,
                        range.len() as u32,
                        0,
                        0,
                    ]);
                }
                if count < 32 {
                    for k in 0..k1 - k0 {
                        let at = first + k as u64 * TILE_SLOT;
                        read.push([
                            if half { op::FILL_HALFWORDS } else { op::FILL },
                            0,
                            fill::param(count as u32, 32),
                            at as u32,
                            0,
                            0,
                            0,
                            0,
                        ]);
                    }
                }
                // One record a tap: its tile columns in this group.
                let mut k = k0;
                while k < k1 {
                    let (t, j0) = (k / ct, k % ct);
                    let j1 = ct.min(j0 + (k1 - k));
                    let slot = idx + if t / 32 == tile_rows[0] { 0 } else { TILE_SLOT };
                    let q = (t % 32) as u64;
                    let row = (q / 16 * 512 + q % 16 * 16) * 4;
                    read.push([
                        record::SELECT_ROWS,
                        (slot + row + index_at) as u32,
                        (count / block) as u32,
                        bound as u32,
                        j0 as u32,
                        (j1 - j0) as u32,
                        (first + (k - k0) as u64 * TILE_SLOT) as u32,
                        record::select_rows_block(block as u32)
                            | if half {
                                record::SELECT_ROWS_BF16
                                    | ((aside / 64) as u32) << record::SELECT_ROWS_ASIDE_SHIFT
                            } else {
                                0
                            },
                    ]);
                    read.extend(table_ref);
                    k += j1 - j0;
                }
                let write = (k0..k1)
                    .map(|k| {
                        let to = output.tile(oi, k);
                        let slot = first + (k - k0) as u64 * TILE_SLOT;
                        [
                            op::WRITE,
                            to.channel().index() as u32,
                            (k - k0) as u32 % tt_isa::dram::PORTS as u32,
                            (to.offset() + TILE_DATA) as u32,
                            (slot + TILE_DATA) as u32,
                            if half { 2048 } else { 4096 },
                            0,
                            0,
                        ]
                    })
                    .collect();
                TransferBatch { read, write }
            })
            .collect();
        jobs.push(vec![Step::Transfer {
            what: "resident row select",
            depth: 2,
            batches,
        }]);
    }
    Ok(jobs)
}
