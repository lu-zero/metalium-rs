//! Datums rearranged on the card: any map of elements, repeated columns, a folded row.

use tt_isa::dm::{record, TILE_SLOT};

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::row_twins::packed_twin_writes;
use super::work::{Step, TransferBatch, Work, TRANSFER_SIDE_MAX};
use super::{DramTensor, Elem};

#[cfg(test)]
mod tests;

/// Repack logical elements on the card, preserving every bit. `sources`
/// names a source coordinate for each output element in row-major order.
/// Only address metadata is built on the host; B copies words after aligned
/// tile reads and NC writes complete output tiles. Large maps are split into
/// ordered transfer batches, reloading the partially assembled output tile.
///
/// With `twin` (a one-row result's packed twin, [`packed_row_tensor`]'s `[cols / 32, 32]` F32),
/// each output tile's last batch also writes the tile's data row into it, from the slot its own
/// `WRITE_RUN` writes out ([`packed_twin_writes`]): a product's packed `A` then reads the row with
/// no packing op (`docs/learnings/performance-log.md`).
pub fn repack(
    alloc: &mut DramAlloc,
    t: &DramTensor,
    sources: &[[usize; 2]],
    [rows, cols]: [usize; 2],
    twin: Option<&DramTensor>,
) -> Result<Work> {
    let mapping: Vec<_> = sources.iter().copied().map(|at| (0, at)).collect();
    repack_many(alloc, &[t], &mapping, [rows, cols], twin)
}

/// The source tiles a [`repack_many`] batch reads before it copies: their reads are in flight
/// together.
const REPACK_SLOTS: usize = 32;

/// Whether element-wise ops take column-block operands (`docs/learnings/performance-log.md`): an
/// element-wise graph reads `x.reshape([.., k, w]) (op) s.reshape([.., k, 1])` as one op over `x`
/// as it lies, `s` spread ([`spread_cols`]), and a one-row routed product reads its `A`'s packed
/// twin where it has one. On, kept on 2026-12-09 (-3.18% one card, -3.46% two); off only through
/// [`set_column_blocks`], for gates comparing against the old path (the reshapes copy, the product
/// packs its `A`).
pub fn column_blocks() -> bool {
    COLUMN_BLOCKS.load(std::sync::atomic::Ordering::Relaxed)
}

/// [`column_blocks`] set for this process: gates comparing the two paths. Dev-facing.
#[doc(hidden)]
pub fn set_column_blocks(on: bool) {
    COLUMN_BLOCKS.store(on, std::sync::atomic::Ordering::Relaxed);
}

static COLUMN_BLOCKS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether every one-row result writes its packed twin (`docs/learnings/performance-log.md`;
/// on): a native repack's one-row result ([`repack_many`]), a reducing chain's one-row
/// result (its twin sized by the result's rows, not its operand's), and, in a capture, a product's
/// one-row `A` that the capture neither made nor wrote (a constant: its pack made once, outside the
/// capture, and kept as the operand's twin). On; [`set_row_twins`] turns it off for gates
/// comparing the old path (a `pack_row` before each such product).
pub fn row_twins() -> bool {
    ROW_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// [`row_twins`] set for this process: gates comparing the two paths. Dev-facing.
#[doc(hidden)]
pub fn set_row_twins(on: bool) {
    ROW_TWINS.store(on, std::sync::atomic::Ordering::Relaxed);
}

static ROW_TWINS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub(super) static PROBE_TWIN_ROW_SHIFT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for gates: every [`packed_twin_writes`] takes its tile's data from the face
/// row after the one that holds it (row 1, not row 0), so a twin's reader reads another row.
/// **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_twin_row_shift(on: bool) {
    PROBE_TWIN_ROW_SHIFT.store(on, std::sync::atomic::Ordering::Relaxed);
}

static PROBE_SPREAD_ROTATED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for gates: [`spread_cols`] gives block `j` the column of block
/// `(j + 1) % k`. Dev-facing.
#[doc(hidden)]
pub fn probe_spread_rotated(on: bool) {
    PROBE_SPREAD_ROTATED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// `t` (`[rows, k]`, 32-bit) laid out as a column-block operand (`tile_op::Dim::Blocks`,
/// `tile_op::eltwise_spread`): `[ceil(rows / 32) k 32, 32]`, its tile `i k + j` holding, in every
/// datum of its row `r`, `t`'s datum `(32 i + r, j)` -- the value row `32 i + r` takes over block
/// `j` of a `[rows, k by 32]` tensor, a tile of it beside each of that block's `by` tiles. Rows
/// past `t`'s are left undefined. A job an output tile: the source tile read, then two copies a
/// row (`op::COPY_WORDS` with a source stride of 0: a face row of 16 datums from one), the tile
/// written. Data movement only, bit for bit.
pub fn spread_cols(alloc: &mut DramAlloc, t: &DramTensor) -> Result<Work> {
    use tt_isa::dm::{face_index, op, TILE_DATA};
    if t.rows == 0 || t.cols == 0 || !matches!(t.elem, Elem::F32 | Elem::I32) {
        return Err(TensorError::Shape(format!(
            "a column spread of [{}, {}] {:?}: 32-bit datums",
            t.rows, t.cols, t.elem
        )));
    }
    let mut req = crate::l1::Requirements::new(1);
    let input = req.scratch("column spread source tile", TILE_SLOT, 64, 0..1);
    let output = req.scratch("column spread destination tile", TILE_SLOT, 64, 0..1);
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (input, output) = (layout.addr(input), layout.addr(output));
    let (k, rt) = (t.cols, t.rows.div_ceil(32));
    let out = DramTensor::alloc_elem(alloc, rt * k * 32, 32, t.elem)?;
    let rotated = PROBE_SPREAD_ROTATED.load(std::sync::atomic::Ordering::Relaxed);
    let mut jobs = Vec::new();
    for i in 0..rt {
        for j in 0..k {
            let col = if rotated { (j + 1) % k } else { j };
            let src = t.tile(i, col / 32);
            let mut read = vec![[
                op::READ,
                src.channel().index() as u32,
                0,
                src.offset() as u32,
                input as u32,
                TILE_SLOT as u32,
                0,
                0,
            ]];
            for r in 0..32.min(t.rows - i * 32) {
                let from = input + TILE_DATA + 4 * face_index(r, col % 32) as u64;
                for half in 0..2 {
                    read.push([
                        op::COPY_WORDS,
                        from as u32,
                        (output + TILE_DATA + 4 * face_index(r, 16 * half) as u64) as u32,
                        16,
                        0,
                        4,
                        0,
                        0,
                    ]);
                }
            }
            let write = vec![
                [
                    record::WRITE_RUN,
                    (i * k + j) as u32,
                    1,
                    output as u32,
                    0,
                    0,
                    0,
                    0,
                ],
                out.tensor_ref().encode()[0],
                out.tensor_ref().encode()[1],
            ];
            jobs.push(vec![Step::Transfer {
                what: "column spread",
                depth: 1,
                batches: vec![TransferBatch { read, write }],
            }]);
        }
    }
    let desc = crate::graph::OpDesc::new("spread_cols", [t], [&out]);
    Ok(Work { out, jobs, desc })
}

/// A `[1, n]` row of 32-bit datums `t` laid out `[rows, cols]` row-major (`cols` a multiple of 32,
/// `rows` the fewest that hold `n`), the positions past `n` set to `fill`'s bits: a wide row's
/// tiles, which hold one row of 32 each, folded into tiles that hold 32 (a 200,058-token
/// vocabulary's logits are 6,252 tiles as a row, 224 folded). Built from the geometry alone, a
/// batch an output tile: its 32 rows' source tiles read (each row is one source tile's first row,
/// two face rows of 64 bytes) into [`REPACK_SLOTS`] slots, then two copies a row; a tile holding
/// a position past `n` filled first (`op::FILL`, then a word copied into the one datum it skips).
/// Where [`repack`] builds a source an element (host work by the element, ~11 ms for 200k), this
/// builds a few entries a row. Bit for bit.
pub fn fold_row(
    alloc: &mut DramAlloc,
    t: &DramTensor,
    [rows, cols]: [usize; 2],
    fill: u32,
) -> Result<Work> {
    use tt_isa::dm::{face_index, fill as fill_param, op, TILE_DATA};
    let n = t.cols;
    if t.rows != 1
        || n == 0
        || cols == 0
        || cols % 32 != 0
        || rows != n.div_ceil(cols)
        || !matches!(t.elem, Elem::F32 | Elem::I32)
    {
        return Err(TensorError::Shape(format!(
            "a row fold of [{}, {}] {:?} into [{rows}, {cols}]: a 32-bit row, 32-column multiples, \
             the fewest rows that hold it",
            t.rows, t.cols, t.elem
        )));
    }
    let mut req = crate::l1::Requirements::new(1);
    let input = req.scratch(
        "row fold source tiles",
        REPACK_SLOTS as u64 * TILE_SLOT,
        64,
        0..1,
    );
    let output = req.scratch("row fold destination tile", TILE_SLOT, 64, 0..1);
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (input, output) = (layout.addr(input), layout.addr(output));
    let out = DramTensor::alloc_elem(alloc, rows, cols, t.elem)?;
    let [rt, ct] = out.grid();
    let copy = |src: u64, dst: u64, count: usize| {
        [
            op::COPY_WORDS,
            src as u32,
            dst as u32,
            count as u32,
            4,
            4,
            0,
            0,
        ]
    };
    let mut jobs = Vec::new();
    for i in 0..rt {
        for j in 0..ct {
            let mut read = Vec::new();
            let mut copies = Vec::new();
            // Positions past `n` in this tile's logical rows: filled before the copies land.
            let last = (i * 32 + 31).min(rows - 1);
            if (last * cols + j * 32 + 32) > n {
                copies.push([
                    op::FILL,
                    fill,
                    fill_param::param(1, 1),
                    output as u32,
                    0,
                    0,
                    0,
                    0,
                ]);
                copies.push(copy(
                    output + TILE_DATA + 4 * face_index(0, 1) as u64,
                    output + TILE_DATA,
                    1,
                ));
            }
            for r in 0..32.min(rows - i * 32) {
                let start = (i * 32 + r) * cols + j * 32;
                if start >= n {
                    break;
                }
                let count = 32.min(n - start);
                // A slot a row: 32 rows, [`REPACK_SLOTS`] slots.
                let slot = input + r as u64 * TILE_SLOT;
                let src = t.tile(0, start / 32);
                // The source's first row: face 0's row 0 (16 words), face 1's row 0 (16 more).
                for (face_col, words) in [(0usize, count.min(16)), (16, count.saturating_sub(16))] {
                    if words == 0 {
                        continue;
                    }
                    let lo = TILE_DATA + 4 * face_index(0, face_col) as u64;
                    let (lo64, hi64) = (lo / 64 * 64, (lo + 4 * words as u64).next_multiple_of(64));
                    read.push([
                        op::READ,
                        src.channel().index() as u32,
                        0,
                        (src.offset() + lo64) as u32,
                        (slot + lo64) as u32,
                        (hi64 - lo64) as u32,
                        0,
                        0,
                    ]);
                    copies.push(copy(
                        slot + lo,
                        output + TILE_DATA + 4 * face_index(r, face_col) as u64,
                        words,
                    ));
                }
            }
            read.append(&mut copies);
            let write = vec![
                [
                    record::WRITE_RUN,
                    (i * ct + j) as u32,
                    1,
                    output as u32,
                    0,
                    0,
                    0,
                    0,
                ],
                out.tensor_ref().encode()[0],
                out.tensor_ref().encode()[1],
            ];
            jobs.push(vec![Step::Transfer {
                what: "row fold",
                depth: 1,
                batches: vec![TransferBatch { read, write }],
            }]);
        }
    }
    let desc = crate::graph::OpDesc::new("fold_row", [t], [&out]);
    Ok(Work { out, jobs, desc })
}

/// One `COPY_WORDS` (`width` 4) or `COPY_HALFWORDS` (2) of a repack, its addresses in bytes
/// from the source slot's and the output slot's data: `count` datums `src_stride` /
/// `dst_stride` apart, repeated `reps` times, each `src_rep` / `dst_rep` past the one before
/// (`tt_isa::dm::op::COPY_WORDS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WordCopy {
    width: u32,
    src: u32,
    dst: u32,
    count: u32,
    src_stride: u32,
    dst_stride: u32,
    reps: u32,
    src_rep: u32,
    dst_rep: u32,
}

impl WordCopy {
    /// The source bytes it reads, as a range from the slot's data.
    pub(crate) fn src_span(&self) -> [u64; 2] {
        let last = (self.reps - 1) as u64 * self.src_rep as u64
            + (self.count - 1) as u64 * self.src_stride as u64;
        [self.src as u64, self.src as u64 + last + self.width as u64]
    }

    /// Its entry, from the source slot's data at `src` to the output slot's at `dst`.
    pub(crate) fn entry(&self, src: u32, dst: u32) -> [u32; 8] {
        use tt_isa::dm::op;
        let (reps, steps) = if self.reps == 1 {
            (0, 0)
        } else {
            (
                self.reps,
                op::copy_rep_strides(self.src_rep as u16, self.dst_rep as u16),
            )
        };
        [
            if self.width == 2 {
                op::COPY_HALFWORDS
            } else {
                op::COPY_WORDS
            },
            src + self.src,
            dst + self.dst,
            self.count,
            self.src_stride,
            self.dst_stride,
            reps,
            steps,
        ]
    }

    /// The `(source datum, destination datum)` pairs it copies, in order.
    #[cfg(test)]
    fn words(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        (0..self.reps).flat_map(move |r| {
            (0..self.count).map(move |n| {
                (
                    (self.src + r * self.src_rep + n * self.src_stride) / self.width,
                    (self.dst + r * self.dst_rep + n * self.dst_stride) / self.width,
                )
            })
        })
    }
}

/// A repack's runs of consecutive datums of `width` bytes, `(source datum, destination datum,
/// count)` in the order they are copied, as the fewest copies a greedy pass finds, the datums and
/// their order kept: single words a constant step apart on both sides become one strided copy,
/// and copies of one shape a constant step apart become one repeated copy (steps under 64 KiB,
/// the destination's moving forward).
pub(crate) fn fold_copies(runs: &[(usize, usize, usize)], width: u32) -> Vec<WordCopy> {
    use tt_isa::dm::op::COPY_REPS_MAX;
    let plain = |(src, dst, count): (usize, usize, usize)| WordCopy {
        width,
        src: width * src as u32,
        dst: width * dst as u32,
        count: count as u32,
        src_stride: width,
        dst_stride: width,
        reps: 1,
        src_rep: 0,
        dst_rep: 0,
    };
    // Whether the last copy is single words gathered by step (so a next word may extend it).
    let mut strided: Vec<WordCopy> = Vec::with_capacity(runs.len());
    let mut open = false;
    for &run in runs {
        let c = plain(run);
        if c.count == 1 {
            let step = |a: u32, b: u32| b.checked_sub(a).filter(|&d| d > 0);
            if let Some(last) = strided.last_mut() {
                let end = (
                    last.src + (last.count - 1) * last.src_stride,
                    last.dst + (last.count - 1) * last.dst_stride,
                );
                if let (Some(ds), Some(dd)) = (step(end.0, c.src), step(end.1, c.dst)) {
                    if last.count == 1 {
                        *last = WordCopy {
                            count: 2,
                            src_stride: ds,
                            dst_stride: dd,
                            ..*last
                        };
                        open = true;
                        continue;
                    }
                    if open && last.count < 1024 && (ds, dd) == (last.src_stride, last.dst_stride) {
                        last.count += 1;
                        continue;
                    }
                }
            }
        }
        open = false;
        strided.push(c);
    }
    let mut out: Vec<WordCopy> = Vec::with_capacity(strided.len());
    for c in strided {
        if let Some(last) = out.last_mut() {
            let shape = |w: &WordCopy| (w.count, w.src_stride, w.dst_stride);
            if shape(last) == shape(&c) && last.reps < COPY_REPS_MAX {
                let at = (
                    last.src + (last.reps - 1) * last.src_rep,
                    last.dst + (last.reps - 1) * last.dst_rep,
                );
                let (ds, dd) = (c.src.wrapping_sub(at.0), c.dst.wrapping_sub(at.1));
                let fits = c.src >= at.0 && c.dst > at.1 && ds <= 0xffff && dd <= 0xffff;
                if fits && (last.reps == 1 || (ds, dd) == (last.src_rep, last.dst_rep)) {
                    *last = WordCopy {
                        reps: last.reps + 1,
                        src_rep: ds,
                        dst_rep: dd,
                        ..*last
                    };
                    continue;
                }
            }
        }
        out.push(c);
    }
    out
}

/// The source tile `(input, tile row, tile column)` whose datums output tile `(i, j)` of `[rows,
/// cols]` takes each at its own place, where `source` (an output datum's input and `[row, column]`
/// there) says so of all 1,024: that tile moves as it lies, no datum copied by itself.
pub(crate) fn whole_source_tile(
    source: impl Fn(usize) -> Option<(usize, [usize; 2])>,
    [rows, cols]: [usize; 2],
    [i, j]: [usize; 2],
) -> Option<(usize, [usize; 2])> {
    if (i + 1) * 32 > rows || (j + 1) * 32 > cols {
        return None;
    }
    let first @ (input, [r0, c0]) = source(i * 32 * cols + j * 32)?;
    let whole = r0 % 32 == 0
        && c0 % 32 == 0
        && (0..1024).all(|k| {
            let (r, c) = (k / 32, k % 32);
            source((i * 32 + r) * cols + j * 32 + c) == Some((first.0, [r0 + r, c0 + c]))
        });
    whole.then_some((input, [r0 / 32, c0 / 32]))
}

/// Assemble raw datums from multiple resident tensors using static geometry.
///
/// An output tile that is one source tile is read and written, its datums not copied one by one.
/// With `twin`, a one-row F32 result's packed twin is written as [`repack`] describes.
pub fn repack_many(
    alloc: &mut DramAlloc,
    inputs: &[&DramTensor],
    sources: &[(usize, [usize; 2])],
    [rows, cols]: [usize; 2],
    twin: Option<&DramTensor>,
) -> Result<Work> {
    use tt_isa::dm::{face_index, op, TILE_DATA};
    let t = inputs
        .first()
        .ok_or_else(|| TensorError::Shape("repack has no inputs".into()))?;
    if inputs.iter().any(|x| x.elem != t.elem)
        || rows == 0
        || cols == 0
        || rows.checked_mul(cols) != Some(sources.len())
        || sources
            .iter()
            .any(|&(i, [r, c])| inputs.get(i).is_none_or(|x| r >= x.rows || c >= x.cols))
    {
        return Err(TensorError::Shape("invalid native repack mapping".into()));
    }
    if let Some(twin) = twin {
        if rows != 1
            || cols % 32 != 0
            || t.elem != Elem::F32
            || twin.elem != Elem::F32
            || [twin.rows, twin.cols] != [cols / 32, 32]
        {
            return Err(TensorError::Shape(format!(
                "a packed twin [{}, {}] {:?} for a [{rows}, {cols}] {:?} repack: one F32 row of \
                 whole tiles",
                twin.rows, twin.cols, twin.elem, t.elem
            )));
        }
    }
    let mut req = crate::l1::Requirements::new(1);
    let input = req.scratch(
        "repack source tiles",
        REPACK_SLOTS as u64 * TILE_SLOT,
        64,
        0..1,
    );
    let output = req.scratch("repack destination tile", TILE_SLOT, 64, 0..1);
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (input, output) = (layout.addr(input), layout.addr(output));
    let out = DramTensor::alloc_elem(alloc, rows, cols, t.elem)?;
    let [rt, ct] = out.grid();
    let mut jobs = Vec::new();
    let mut rereads = false;
    for i in 0..rt {
        for j in 0..ct {
            if let Some((source, [si, sj])) =
                whole_source_tile(|at| Some(sources[at]), [rows, cols], [i, j])
            {
                let from = inputs[source].tile(si, sj);
                let [t0, t1] = out.tensor_ref().encode();
                let run = record::WRITE_RUN;
                jobs.push(vec![Step::Transfer {
                    what: "native repack",
                    depth: 1,
                    batches: vec![TransferBatch {
                        read: vec![[
                            op::READ,
                            from.channel().index() as u32,
                            0,
                            from.offset() as u32,
                            output as u32,
                            TILE_SLOT as u32,
                            0,
                            0,
                        ]],
                        write: vec![
                            [run, (i * ct + j) as u32, 1, output as u32, 0, 0, 0, 0],
                            t0,
                            t1,
                        ],
                    }],
                }]);
                continue;
            }
            let mut tiles =
                std::collections::BTreeMap::<(usize, usize), Vec<(usize, usize)>>::new();
            for r in 0..32.min(rows - i * 32) {
                for c in 0..32.min(cols - j * 32) {
                    let (source, [sr, sc]) = sources[(i * 32 + r) * cols + j * 32 + c];
                    tiles
                        .entry((source, sr / 32 * inputs[source].grid()[1] + sc / 32))
                        .or_default()
                        .push((face_index(sr % 32, sc % 32), face_index(r, c)));
                }
            }
            let range = out.tile(i, j);
            // Read where a batch follows another: it reloads the tile the one before wrote.
            let read_prior = [
                op::READ,
                range.channel().index() as u32,
                0,
                range.offset() as u32,
                output as u32,
                TILE_SLOT as u32,
                0,
                0,
            ];
            let write = vec![
                [
                    record::WRITE_RUN,
                    (i * ct + j) as u32,
                    1,
                    output as u32,
                    0,
                    0,
                    0,
                    0,
                ],
                out.tensor_ref().encode()[0],
                out.tensor_ref().encode()[1],
            ];
            // A batch reads its source tiles into slots of their own, all of them before any copy
            // (B waits for the preceding reads before a `COPY_WORDS`, so the reads are in flight
            // together), then copies their words in the order one slot would have.
            let mut batches = Vec::new();
            let (mut reads, mut copies) = (Vec::new(), Vec::<[u32; 8]>::new());
            let flush = |reads: &mut Vec<[u32; 8]>,
                         copies: &mut Vec<[u32; 8]>,
                         batches: &mut Vec<TransferBatch>| {
                if reads.is_empty() {
                    return;
                }
                let mut read = std::mem::take(reads);
                read.append(copies);
                batches.push(TransferBatch {
                    read,
                    write: write.clone(),
                });
            };
            for ((source, tile), mut words) in tiles {
                let t = inputs[source];
                words.sort_unstable();
                let src = t.tile(tile / t.grid()[1], tile % t.grid()[1]);
                // Consecutive words commonly cover a face-row. Merge
                // them without assuming a tile-coherent logical view.
                let mut merged = Vec::new();
                let mut n = 0;
                while n < words.len() {
                    let (sr, dst) = words[n];
                    let mut count = 1;
                    while n + count < words.len() && words[n + count] == (sr + count, dst + count) {
                        count += 1;
                    }
                    merged.push((sr, dst, count));
                    n += count;
                }
                let folded = fold_copies(&merged, 4);
                // A tile whose copies do not fit one batch is read again for each part.
                for part in folded.chunks(TRANSFER_SIDE_MAX - 2) {
                    if reads.len() == REPACK_SLOTS
                        || 1 + reads.len() + 1 + copies.len() + part.len() > TRANSFER_SIDE_MAX
                    {
                        flush(&mut reads, &mut copies, &mut batches);
                    }
                    if reads.is_empty() && !batches.is_empty() {
                        reads.push(read_prior);
                        rereads = true;
                    }
                    let slot = input + (reads.len() as u64) * TILE_SLOT;
                    // Only the 64-byte span of the slot that holds the part's words (a decode row's
                    // two face rows are 1,152 bytes of 4,160): a unit's reads are bound by its own
                    // stream (~7 GB/s), not by their count. Slot offsets on both sides, so the read
                    // keeps the C64 congruence.
                    let (lo, hi) = part.iter().fold((u64::MAX, 0), |(lo, hi), c| {
                        let [from, to] = c.src_span();
                        (lo.min(TILE_DATA + from), hi.max(TILE_DATA + to))
                    });
                    let (lo, hi) = (lo / 64 * 64, hi.next_multiple_of(64).min(TILE_SLOT));
                    reads.push([
                        op::READ,
                        src.channel().index() as u32,
                        0,
                        (src.offset() + lo) as u32,
                        (slot + lo) as u32,
                        (hi - lo) as u32,
                        0,
                        0,
                    ]);
                    copies.extend(
                        part.iter().map(|c| {
                            c.entry((slot + TILE_DATA) as u32, (output + TILE_DATA) as u32)
                        }),
                    );
                }
            }
            flush(&mut reads, &mut copies, &mut batches);
            // The tile is whole after its last batch: its data row (row 0, the result one row)
            // goes to the twin from the slot that batch writes out.
            if let (Some(twin), Some(last)) = (twin, batches.last_mut()) {
                last.write.extend(packed_twin_writes(twin, j, 1, output));
            }
            jobs.push(vec![Step::Transfer {
                what: "native repack",
                depth: 1,
                batches,
            }]);
        }
    }
    // The inputs a source names, each once.
    let used: std::collections::BTreeSet<usize> = sources.iter().map(|&(i, _)| i).collect();
    let mut desc = crate::graph::OpDesc::new("repack", used.into_iter().map(|i| inputs[i]), [&out]);
    if rereads {
        desc = desc.reading(&out);
    }
    if let Some(twin) = twin {
        desc = desc.writing(twin);
    }
    Ok(Work { out, jobs, desc })
}
