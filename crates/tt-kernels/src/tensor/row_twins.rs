//! A one-row result also written as its packed twin.

use tt_isa::dm::{record, TILE_DATA, TILE_SLOT};

use super::error::{Result, TensorError};
use super::packed_rows::packed_row_bytes;
use super::repack::PROBE_TWIN_ROW_SHIFT;
use super::work::{Job, Step};
use super::DramTensor;

/// A product's jobs (`c` one tile row, `[1, n]`) also writing `c`'s packed twin
/// ([`packed_twin_writes`]): after each list's [`record::SCATTER`] of `c`'s one tile row from
/// slots a tile apart, the writes of those tiles' data rows, on the same writer from the same
/// slots. Only if those scatters cover every one of `c`'s tile columns; `false`, and the jobs
/// untouched, otherwise (the twin is then not `c`'s).
pub(crate) fn twin_one_row_scatters(jobs: &mut [Job], c: &DramTensor, twin: &DramTensor) -> bool {
    let enc = c.tensor_ref().encode();
    let nt = c.grid()[1];
    // `c`'s one-row scatters in `entries`: (index, slot of the first tile, first column, columns).
    let scatters = |entries: &[[u32; 8]]| -> Vec<(usize, u64, usize, usize)> {
        (0..entries.len())
            .filter(|&i| {
                entries[i][0] == record::SCATTER
                    && entries.get(i + 1) == Some(&enc[0])
                    && entries.get(i + 2) == Some(&enc[1])
            })
            .filter_map(|i| {
                let [_, at, stride, i0, rows, j0, cols, _] = entries[i].map(|w| w as usize);
                (i0 == 0
                    && rows == 1
                    && stride as u64 == TILE_SLOT
                    && at as u64 >= TILE_DATA
                    && j0 + cols <= nt)
                    .then_some((i, at as u64, j0, cols))
            })
            .collect()
    };
    let mut covered = vec![false; nt];
    for job in jobs.iter() {
        for step in job {
            if let Step::List { entries, .. } = step {
                for (_, _, j0, cols) in scatters(entries) {
                    covered[j0..j0 + cols].iter_mut().for_each(|c| *c = true);
                }
            }
        }
    }
    if !covered.iter().all(|&c| c) {
        return false;
    }
    for job in jobs.iter_mut() {
        for step in job.iter_mut() {
            let Step::List { entries, .. } = step else {
                continue;
            };
            // From the last, so the earlier indices stay put.
            // A product's `out_at` is its first output's datums, a slot's `TILE_DATA` in.
            for (i, at, j0, cols) in scatters(entries).into_iter().rev() {
                let writes = packed_twin_writes(twin, j0, cols, at - TILE_DATA);
                entries.splice(i + 3..i + 3, writes);
            }
        }
    }
    true
}

/// A one-tile-row product's jobs, built to write `c` (`[rows <= 32, n]`, a stand-in whose tiles
/// are never written), made to write `whole`'s tile columns `runs` instead (`(first tile column,
/// tiles)` of `whole`, in the product's column order): the product's tile column `j` goes to
/// the run holding it, counted over the runs end to end ([`Session::matmul_dram_into_runs`]).
/// Each [`record::SCATTER`] of `c` is cut where its columns cross from one run to the next,
/// each piece naming `whole` at its own columns from its own slots; each reload of a partial
/// ([`record::READ_RUN`] of `c`, a K-blocked product's) is mapped alike. Nothing an output
/// column computes changes: its `K` chain is its own whichever columns share the product.
/// Refused by name where a record names `c` in any other way, where a scatter is not one tile
/// row, or where the scatters leave one of `c`'s columns unwritten.
///
/// [`Session::matmul_dram_into_runs`]: crate::session::Session::matmul_dram_into_runs
pub(crate) fn scatter_one_row_into_runs(
    jobs: &mut [Job],
    c: &DramTensor,
    whole: &DramTensor,
    runs: &[(usize, usize)],
) -> Result<()> {
    let enc = c.tensor_ref().encode();
    let to = whole.tensor_ref().encode();
    let nt = c.grid()[1];
    if runs.iter().map(|r| r.1).sum::<usize>() != nt || c.grid()[0] != 1 {
        return Err(TensorError::Shape(format!(
            "a product's {nt} tile columns into runs {runs:?} of tile columns"
        )));
    }
    // `c`'s tile columns `j0..j0 + cols` as pieces: (offset in the range, whole's column, tiles).
    let pieces = |j0: usize, cols: usize| -> Vec<(usize, usize, usize)> {
        let mut out = Vec::new();
        let mut at = 0;
        for &(first, tiles) in runs {
            let (lo, hi) = (j0.max(at), (j0 + cols).min(at + tiles));
            if lo < hi {
                out.push((lo - j0, first + lo - at, hi - lo));
            }
            at += tiles;
        }
        out
    };
    let names_c =
        |e: &[[u32; 8]], i: usize| e.get(i + 1) == Some(&enc[0]) && e.get(i + 2) == Some(&enc[1]);
    let mut covered = vec![false; nt];
    for job in jobs.iter_mut() {
        for step in job.iter_mut() {
            let Step::List { entries, .. } = step else {
                continue;
            };
            let mut out = Vec::with_capacity(entries.len());
            let mut i = 0;
            while i < entries.len() {
                let h = entries[i];
                if !names_c(entries, i) {
                    out.push(h);
                    i += 1;
                    continue;
                }
                match h[0] {
                    record::SCATTER => {
                        let [_, at, stride, i0, rows, j0, cols, _] = h.map(|w| w as usize);
                        if i0 != 0 || rows != 1 || j0 + cols > nt {
                            return Err(TensorError::Shape(format!(
                                "a product into runs of columns scatters tile rows {i0}..{} \
                                 and columns {j0}..{} of a one-tile-row result of {nt}",
                                i0 + rows,
                                j0 + cols
                            )));
                        }
                        covered[j0..j0 + cols].iter_mut().for_each(|c| *c = true);
                        for (o, g, n) in pieces(j0, cols) {
                            out.push([
                                record::SCATTER,
                                (at + o * stride) as u32,
                                stride as u32,
                                0,
                                1,
                                g as u32,
                                n as u32,
                                0,
                            ]);
                            out.extend(to);
                        }
                    }
                    record::READ_RUN if h[4] == 0 && h[6] == 0 => {
                        let [_, first, count, at, ..] = h.map(|w| w as usize);
                        if first + count > nt {
                            return Err(TensorError::Shape(format!(
                                "a product into runs of columns reloads tiles {first}..{} of {nt}",
                                first + count
                            )));
                        }
                        for (o, g, n) in pieces(first, count) {
                            let slot = (at as u64 + o as u64 * TILE_SLOT) as u32;
                            out.push([record::READ_RUN, g as u32, n as u32, slot, 0, h[5], 0, 0]);
                            out.extend(to);
                        }
                    }
                    other => {
                        return Err(TensorError::Shape(format!(
                            "a product into runs of columns: its record {other:#x} names its \
                             result, which only its scatters and reloads may"
                        )))
                    }
                }
                i += 3;
            }
            *entries = out;
        }
    }
    match covered.iter().position(|&c| !c) {
        Some(j) => Err(TensorError::Shape(format!(
            "a product into runs of columns leaves its tile column {j} unwritten"
        ))),
        None => Ok(()),
    }
}

/// The writes that put one-row tiles' data rows, packed, into `twin` (`[K / 32, 32]`, as
/// [`pack_row`] lays them out): output tiles `first..first + count`, each in the slot after the
/// last from `at` with its data in row 0, two face-row writes a tile on the writer -- 64 bytes
/// for an FP32 twin, 32 for a BF16 one (a BF16 result's tiles are packed as BF16, their faces
/// 512 bytes apart; roadmap W1).
pub fn packed_twin_writes(twin: &DramTensor, first: usize, count: usize, at: u64) -> Vec<[u32; 8]> {
    use tt_isa::dm::op;
    let row = packed_row_bytes(twin.format());
    let face = 16 * row;
    // The negative control's shift: the face row after the data row.
    let shift = match PROBE_TWIN_ROW_SHIFT.load(std::sync::atomic::Ordering::Relaxed) {
        true => row,
        false => 0,
    };
    (0..count)
        .flat_map(|n| {
            let (kk, slot) = (first + n, at + shift + n as u64 * TILE_SLOT);
            let (dst, r) = (twin.tile(kk / 32, 0), (kk % 32) as u64);
            (0..2u64).map(move |half| {
                [
                    op::WRITE,
                    dst.channel().index() as u32,
                    0,
                    (dst.offset() + TILE_DATA + (2 * (r / 16) + half) * face + (r % 16) * row)
                        as u32,
                    (slot + TILE_DATA + half * face) as u32,
                    row as u32,
                    0,
                    0,
                ]
            })
        })
        .collect()
}
