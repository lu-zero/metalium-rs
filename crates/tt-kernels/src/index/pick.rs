//! Several picked datums a row.

use tt_isa::dm::{op, TILE_DATA, TILE_SLOT};

use crate::tensor::{DramTensor, Elem, Job, Placement, Result, Step, TensorError, TransferBatch};

/// Most indices a row [`pick_many_jobs`] takes (its L1 holds two tiles an index column).
pub const PICK_MANY_MAX: usize = 16;

/// The list entries one [`pick_many_jobs`] batch takes for a block of `rows` rows (at most 32),
/// `cols` columns and `k` indices a row: the indices' read and the output's zeroing, each index
/// column copied in and out (a copy a face's rows), and each source tile's read and `k` picks.
fn pick_many_entries(rows: usize, cols: usize, k: usize) -> usize {
    let halves = rows.min(32).div_ceil(16);
    3 + 2 * k * halves + cols.div_ceil(32) * (1 + k)
}

/// Whether [`crate::session::Session::pick_columns`] takes `k` indices a row of a `[rows, cols]`
/// input in one op: `k` 1 (any row), or 2 to [`PICK_MANY_MAX`] where a block's picks fit one
/// transfer batch (`tt_isa::dm::LIST_MAX`; at `k` 8, rows of up to 26 tiles).
pub fn picks_fit(rows: usize, cols: usize, k: usize) -> bool {
    k == 1
        || ((2..=PICK_MANY_MAX).contains(&k)
            && rows > 0
            && pick_many_entries(rows, cols, k) + 2 < tt_isa::dm::LIST_MAX as usize / 2)
}

/// `input[r, indices[r, j]]` into `output[r, j]` for a block of at most 32 rows and `k` (2 to
/// [`PICK_MANY_MAX`]) indices a row, one batch, raw 32-bit datums. The mover's `INDEX_PICK`
/// picks column 0 of its index tile into column 0 of its output, so each index column `j` is
/// copied to column 0 of a tile of its own first (`COPY_WORDS`, a face's rows a copy), picked
/// from every source tile into column 0 of another, then copied into column `j` of the output,
/// which starts zero. An index outside `0..cols` stops the mover (`DOMAIN`) at its first pick,
/// before the output is written, as [`jobs`]' do.
///
/// [`jobs`]: super::jobs
pub(crate) fn pick_many_jobs(
    input: &Placement,
    indices: &DramTensor,
    output: &Placement,
    [rows, cols]: [usize; 2],
) -> Result<Vec<Job>> {
    indices.expect("resident gather indices", Elem::I32)?;
    let k = indices.cols;
    let tiles = cols.div_ceil(32);
    if rows == 0
        || rows > 32
        || cols == 0
        || cols > i32::MAX as usize
        || k < 2
        || !picks_fit(rows, cols, k)
        || indices.rows != rows
    {
        return Err(TensorError::Shape(format!(
            "a pick of {k} columns a row from [{rows}, {cols}]: up to 32 rows, 2 to \
             {PICK_MANY_MAX} indices a row, one transfer batch's picks"
        )));
    }
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("resident indices", TILE_SLOT, 64, 0..1);
    let src = req.scratch("indexed source tile", TILE_SLOT, 64, 0..1);
    let out = req.scratch("indexed output tile", TILE_SLOT, 64, 0..1);
    let zero = req.scratch("indexed output initialization", TILE_SLOT, 64, 0..1);
    let column_idx: Vec<_> = (0..k)
        .map(|_| req.scratch("an index column", TILE_SLOT, 64, 0..1))
        .collect();
    let column_out: Vec<_> = (0..k)
        .map(|_| req.scratch("a picked column", TILE_SLOT, 64, 0..1))
        .collect();
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, src, out, zero) = (
        layout.addr(idx),
        layout.addr(src),
        layout.addr(out),
        layout.addr(zero),
    );
    let column_idx: Vec<u64> = column_idx.into_iter().map(|s| layout.addr(s)).collect();
    let column_out: Vec<u64> = column_out.into_iter().map(|s| layout.addr(s)).collect();
    let transfer = |range: tt_isa::dram::DramRange, at: u64, read| {
        [
            if read { op::READ } else { op::WRITE },
            range.channel().index() as u32,
            0,
            range.offset() as u32,
            at as u32,
            range.len() as u32,
            0,
            0,
        ]
    };
    // Column `from` of tile `a`'s rows to column `to` of tile `b`, a face's rows a copy.
    let column = |a: u64, from: usize, b: u64, to: usize| {
        (0..rows.div_ceil(16)).map(move |half| {
            let at = |t: u64, c: usize| {
                (t + TILE_DATA + 4 * tt_isa::dm::face_index(16 * half, c) as u64) as u32
            };
            [
                op::COPY_WORDS,
                at(a, from),
                at(b, to),
                (rows - 16 * half).min(16) as u32,
                64,
                64,
                0,
                0,
            ]
        })
    };
    let mut read = vec![
        transfer(indices.tile(0, 0), idx, true),
        [op::FILL, 0, 1 | (1 << 8), zero as u32, 0, 0, 0, 0],
        [
            op::COPY_WORDS,
            (zero + TILE_DATA + 4) as u32,
            (out + TILE_DATA) as u32,
            1024,
            0,
            4,
            0,
            0,
        ],
    ];
    for (j, &c) in column_idx.iter().enumerate() {
        read.extend(column(idx, j, c, 0));
    }
    for tile in 0..tiles {
        read.push(transfer(input.slot(tile), src, true));
        for (&c, &o) in column_idx.iter().zip(&column_out) {
            read.push([
                op::INDEX_PICK,
                c as u32,
                src as u32,
                o as u32,
                cols as u32,
                (tile * 32) as u32,
                rows as u32,
                4,
            ]);
        }
    }
    for (j, &o) in column_out.iter().enumerate() {
        read.extend(column(o, 0, out, j));
    }
    Ok(vec![vec![Step::Transfer {
        what: "resident indexed copies",
        depth: 1,
        batches: vec![TransferBatch {
            read,
            write: vec![transfer(output.slot(0), out, false)],
        }],
    }]])
}
