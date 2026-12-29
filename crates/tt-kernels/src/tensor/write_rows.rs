//! Rows written over a tensor's own rows in place.

use tt_isa::dm::TILE_SLOT;

use super::error::{Result, TensorError};
use super::padding::{OpPadding, Pad, PadNeed};
use super::work::{runs, staging, Job, Step, TransferBatch, TRANSFER_SIDE_MAX};
use super::{DramTensor, Elem};

/// Rows of `src` written over rows of `dst` in place: `dst` row `d` becomes
/// `src` row `s` for each `(d, s)` of `rows` (each `d` at most once), every
/// other row untouched -- how a scatter of rows (an embedding's gradient)
/// lands in a copy of its table without moving the rest. Each face-row is
/// read into a staging slot at its own offset in a tile (64-byte reads, as
/// [`gather_rows`]'s) by B and written straight to its place in `dst` by NC
/// (64-byte writes: the mod-16 congruence a write needs holds), a batch of
/// them to a credit ([`Step::Transfer`]). The jobs only: the session runs them on `dst` itself.
pub fn write_rows(
    dst: &DramTensor,
    src: &DramTensor,
    rows: &[(usize, usize)],
    units: usize,
) -> Result<Vec<Job>> {
    use tt_isa::dm::{op, TILE_DATA};
    const GROUP: usize = 64;
    if !dst.placement.owned {
        return Err(TensorError::Shape(
            "a view's slots are another tensor's: write that one".into(),
        ));
    }
    if dst.cols != src.cols || dst.elem != src.elem {
        return Err(TensorError::Shape(format!(
            "rows of a [{}, {}] {:?} over a [{}, {}] {:?}",
            src.rows, src.cols, src.elem, dst.rows, dst.cols, dst.elem
        )));
    }
    let mut seen = std::collections::HashSet::new();
    for &(d, s) in rows {
        if d >= dst.rows || s >= src.rows || !seen.insert(d) {
            return Err(TensorError::Shape(format!(
                "a row write of row {s} over row {d}: out of range or twice"
            )));
        }
    }
    let stage = staging("row write slots", GROUP)?;
    let ct = dst.grid()[1];
    let face_row =
        |r: usize, h: usize| TILE_DATA + (((r / 16) * 2 + h) * 1024 + (r % 16) * 64) as u64;
    // One staging slot per (row, tile column) pair, its face-rows at the
    // offsets they have in the destination tile: `GROUP` slots hold `32
    // GROUP` such rows, one per slot row.
    let per_slot = 32;
    let pieces: Vec<(usize, usize, usize)> = rows
        .iter()
        .flat_map(|&(d, s)| (0..ct).map(move |j| (d, s, j)))
        .collect();
    // Batches of `PER_BATCH` pieces (two reads and two writes each, inside a
    // packet's side), alternating halves of the staging.
    const PER_BATCH: usize = TRANSFER_SIDE_MAX / 2 - 1;
    let slots_per_batch = PER_BATCH.div_ceil(per_slot);
    const _: () = assert!(2 * PER_BATCH.div_ceil(32) <= GROUP);
    let mut jobs = Vec::new();
    for run in runs(pieces.len(), units, GROUP * per_slot) {
        let batches = pieces[run]
            .chunks(PER_BATCH)
            .enumerate()
            .map(|(b, batch)| {
                let half = stage + (b % 2 * slots_per_batch) as u64 * TILE_SLOT;
                let mut read = Vec::new();
                let mut write = Vec::new();
                for (k, &(d, s, j)) in batch.iter().enumerate() {
                    // Piece `k` is staged at row `k % 32` of slot `k / 32`: its
                    // own place, and every face-row offset is `TILE_DATA` mod 64
                    // wherever it is, so the read's and the write's congruences
                    // hold.
                    let slot = half + (k / per_slot) as u64 * TILE_SLOT;
                    let r = k % per_slot;
                    let from = src.tile(s / 32, j);
                    let to = dst.tile(d / 32, j);
                    for h in 0..2 {
                        read.push([
                            op::READ,
                            from.channel().index() as u32,
                            (2 * k + h) as u32 % tt_isa::dram::PORTS as u32,
                            (from.offset() + face_row(s % 32, h)) as u32,
                            (slot + face_row(r, h)) as u32,
                            64,
                            0,
                            0,
                        ]);
                        write.push([
                            op::WRITE,
                            to.channel().index() as u32,
                            (2 * k + h) as u32 % tt_isa::dram::PORTS as u32,
                            (to.offset() + face_row(d % 32, h)) as u32,
                            (slot + face_row(r, h)) as u32,
                            64,
                            0,
                            0,
                        ]);
                    }
                }
                TransferBatch { read, write }
            })
            .collect();
        jobs.push(vec![Step::Transfer {
            what: "row write list",
            depth: 2,
            batches,
        }]);
    }
    Ok(jobs)
}

/// The pieces of a run of rows `(d, s, n)` (`dst` rows `d..d + n` from `src` rows `s..s + n`)
/// that stay inside one face band (16 rows) of both tensors, where a face column's rows lie
/// contiguous: `(d, s, rows)` each.
fn row_run_pieces(runs: &[(usize, usize, usize)]) -> Vec<(usize, usize, usize)> {
    let mut pieces = Vec::new();
    for &(mut d, mut s, mut n) in runs {
        while n > 0 {
            let take = n.min(16 - d % 16).min(16 - s % 16);
            pieces.push((d, s, take));
            (d, s, n) = (d + take, s + take, n - take);
        }
    }
    pieces
}

/// Runs of rows of `src` written over rows of `dst` in place: `(d, s, n)` makes `dst` rows
/// `d..d + n` `src` rows `s..s + n`, every other row of `dst` untouched. A short (causal
/// depthwise) convolution's state advanced by a step: `[state, x]`'s last `kernel - 1` rows over
/// the state's own, with no copy of them and no write-back after the step
/// (`crates/tt-models/src/inkling/README.md`, the short convolution with its state in place).
///
/// As [`write_rows`], each face-row is read into a staging slot at its own offset in a tile
/// (B) and written from there to its place in `dst` (NC), a batch to a credit
/// ([`Step::Transfer`]); but the rows of a run that share a face band in both tensors lie
/// contiguous in each face column and move as **one** read and **one** write, so a three-row
/// shift is two reads and two writes a tile column, not six and six. A unit takes whole tile
/// columns: one staging slot for each (source tile row, tile column) a run reads. `dst` and
/// `src` must be different tensors (a shift of a tensor over itself would read rows another
/// piece has already written); each `dst` row is written at most once. 32-bit datums only. The
/// jobs only: the session runs them on `dst` itself ([`RowRunWrite`] is its padding).
pub fn write_row_runs(
    dst: &DramTensor,
    src: &DramTensor,
    runs: &[(usize, usize, usize)],
    units: usize,
) -> Result<Vec<Job>> {
    use tt_isa::dm::{op, TILE_DATA};
    const GROUP: usize = 64;
    if !dst.placement.owned {
        return Err(TensorError::Shape(
            "a view's slots are another tensor's: write that one".into(),
        ));
    }
    if dst.cols != src.cols || dst.elem != src.elem || matches!(dst.elem, Elem::Packed(_)) {
        return Err(TensorError::Shape(format!(
            "row runs of a [{}, {}] {:?} over a [{}, {}] {:?}: 32-bit datums of one width only",
            src.rows, src.cols, src.elem, dst.rows, dst.cols, dst.elem
        )));
    }
    if dst.placement == src.placement {
        return Err(TensorError::Shape(
            "row runs of a tensor over itself: write them from a copy".into(),
        ));
    }
    let mut written = vec![false; dst.rows];
    for &(d, s, n) in runs {
        if n == 0 || d + n > dst.rows || s + n > src.rows {
            return Err(TensorError::Shape(format!(
                "a run of {n} rows from row {s} of {} over row {d} of {}",
                src.rows, dst.rows
            )));
        }
        for w in &mut written[d..d + n] {
            if std::mem::replace(w, true) {
                return Err(TensorError::Shape(format!(
                    "a run of {n} rows over row {d} writes a row twice"
                )));
            }
        }
    }
    let pieces = row_run_pieces(runs);
    // One work item a (source tile row, tile column): its pieces staged in one slot, each at its
    // own rows' offsets (distinct source rows never overlap there).
    let mut tile_rows: Vec<usize> = pieces.iter().map(|&(_, s, _)| s / 32).collect();
    tile_rows.sort_unstable();
    tile_rows.dedup();
    let ct = dst.grid()[1];
    let items: Vec<(usize, usize)> = tile_rows
        .iter()
        .flat_map(|&st| (0..ct).map(move |j| (st, j)))
        .collect();
    let most = tile_rows
        .iter()
        .map(|&st| pieces.iter().filter(|p| p.1 / 32 == st).count())
        .max()
        .unwrap_or(0);
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let stage = staging("row run slots", GROUP)?;
    let face_row =
        |r: usize, h: usize| TILE_DATA + (((r / 16) * 2 + h) * 1024 + (r % 16) * 64) as u64;
    // Items a batch: half the staging, and two entries a piece a face column either side.
    let per_batch = (GROUP / 2).min((TRANSFER_SIDE_MAX - 2) / (2 * most)).max(1);
    let mut jobs = Vec::new();
    for run in self::runs(items.len(), units, GROUP * per_batch) {
        let batches = items[run]
            .chunks(per_batch)
            .enumerate()
            .map(|(b, batch)| {
                let half = stage + (b % 2 * per_batch) as u64 * TILE_SLOT;
                let mut read = Vec::new();
                let mut write = Vec::new();
                for (k, &(st, j)) in batch.iter().enumerate() {
                    let slot = half + k as u64 * TILE_SLOT;
                    let from = src.tile(st, j);
                    for &(d, s, n) in pieces.iter().filter(|p| p.1 / 32 == st) {
                        let to = dst.tile(d / 32, j);
                        // Both offsets are `TILE_DATA` mod 64, where the read's and the
                        // write's congruences hold.
                        for h in 0..2 {
                            let port = (read.len() as u32) % tt_isa::dram::PORTS as u32;
                            read.push([
                                op::READ,
                                from.channel().index() as u32,
                                port,
                                (from.offset() + face_row(s % 32, h)) as u32,
                                (slot + face_row(s % 32, h)) as u32,
                                (64 * n) as u32,
                                0,
                                0,
                            ]);
                            write.push([
                                op::WRITE,
                                to.channel().index() as u32,
                                port,
                                (to.offset() + face_row(d % 32, h)) as u32,
                                (slot + face_row(s % 32, h)) as u32,
                                (64 * n) as u32,
                                0,
                                0,
                            ]);
                        }
                    }
                }
                TransferBatch { read, write }
            })
            .collect();
        jobs.push(vec![Step::Transfer {
            what: "row run write list",
            depth: 2,
            batches,
        }]);
    }
    Ok(jobs)
}

/// [`write_row_runs`]' padding, its inputs `[dst, src]`: only valid rows of `dst` are written,
/// so its row padding is untouched; a ragged column edge's padding columns of a written row are
/// `src`'s, so `dst` keeps its claim where the two agree or there is no such edge.
pub struct RowRunWrite;

impl OpPadding for RowRunWrite {
    fn requires(&self, _input: usize) -> PadNeed {
        PadNeed::Any
    }
    fn produces(&self, inputs: &[&DramTensor]) -> Pad {
        let (dst, src) = (inputs[0], inputs[1]);
        if dst.cols % 32 == 0 || src.pad() == dst.pad() {
            dst.pad()
        } else {
            Pad::Undefined
        }
    }
}
