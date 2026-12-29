//! Rows gathered from tensors into a new one.

use tt_isa::dm::TILE_SLOT;

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::work::{runs, staging, Step, TransferBatch, Work, TRANSFER_SIDE_MAX};
use super::{DramTensor, Elem};

/// [`gather_rows`]'s source for a row it leaves as its slot held it (nothing read).
pub const GATHER_HOLE: usize = usize::MAX;

/// Whether a row gather zeroes its output's padding rows and declares them zero
/// (`docs/learnings/performance-log.md`): each edge tile's rows past the last read, as two or three
/// contiguous ranges, from a kept all-zero row ([`gather_rows`]'s `zero`), so a product whose `K`
/// is the gathered rows (attention over a stack of states, `softmax(q S^T) S`) or a reduction
/// over them finds nothing to refill (`Session::meet`'s `fill-pad list`). On (kept 2026-12-09:
/// -2.55% one card, -2.4% two); off only for gates comparing the two paths.
pub fn gather_pad_zero() -> bool {
    GATHER_PAD_ZERO.load(std::sync::atomic::Ordering::Relaxed)
}

/// [`gather_pad_zero`] set for this process: gates comparing the two paths. Dev-facing.
#[doc(hidden)]
pub fn set_gather_pad_zero(on: bool) {
    GATHER_PAD_ZERO.store(on, std::sync::atomic::Ordering::Relaxed);
}

static GATHER_PAD_ZERO: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

static PROBE_GATHER_PAD_SKIP: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for gates: [`gather_rows`] reads no zeros into its padding rows, though the
/// session still declares them zero ([`gather_pad_zero`]), so a product over the gathered rows
/// sums what the slot held. **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_gather_pad_skip(on: bool) {
    PROBE_GATHER_PAD_SKIP.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The padding of a tile whose first `rows` rows are data (`0 < rows < 32`), as byte ranges
/// `(offset from TILE_DATA, length)`: a row is two 64-byte face-rows, 1,024 bytes apart, and a
/// face's rows are contiguous, so rows `rows..32` are the tails of two faces and, below row 16,
/// the whole of the lower two (one range: faces 2 and 3 are adjacent).
fn pad_row_ranges(rows: usize) -> Vec<(u64, u32)> {
    debug_assert!(rows > 0 && rows < 32);
    let (face, r) = if rows < 16 { (0, rows) } else { (2, rows - 16) };
    let tail = (1024 - r * 64) as u32;
    let mut ranges = vec![
        ((face * 1024 + r * 64) as u64, tail),
        (((face + 1) * 1024 + r * 64) as u64, tail),
    ];
    if face == 0 {
        ranges.push((2048, 2048));
    }
    ranges
}

/// The `sources` a row gather's `rows` read from, each once (a [`GATHER_HOLE`] reads none).
fn row_sources<'a>(sources: &[&'a DramTensor], rows: &[(usize, usize)]) -> Vec<&'a DramTensor> {
    let used: std::collections::BTreeSet<usize> = rows
        .iter()
        .map(|&(k, _)| k)
        .filter(|&k| k != GATHER_HOLE)
        .collect();
    used.into_iter().map(|k| sources[k]).collect()
}

/// The fewest rows a unit takes when [`gather_rows`] deals rows, not tiles: each unit in an op
/// costs it a barrier arrival.
pub const GATHER_DEAL_ROWS: usize = 4;

/// A new `[rows.len(), cols]` tensor whose row `i` is row `rows[i].1` of
/// `sources[rows[i].0]`, bit for bit: an embedding's lookup, and the rows a
/// gradient scatters, gathered on the card.
///
/// A tile's row is two 64-byte face-rows (`TILE_DATA + ((r / 16) 2 + h)
/// 1024 + (r % 16) 64`, `h` the half), each congruent to `TILE_DATA` mod 64
/// in every slot, so any source row's face-row moves straight into any
/// output row's with one 64-byte [`dm::op::READ`] -- the mod-64 congruence a
/// GDDR read needs (`tt_isa::dram::ALIGN`), whatever the rows. Output tiles
/// are built in staging slots (64-aligned) by B, then written out by NC, a few
/// tiles to a batch ([`Step::Transfer`]). Two read entries a row a tile
/// column, ~316 cycles each on the mover, except where the rows repeat (a broadcast, `expand`):
/// an output tile whose 32 rows are one aligned source tile's, in order, is one read of the
/// tile's data, and an output tile whose rows and column a slot of its batch already holds is
/// read not at all, that slot written again (tile rows that repeat are dealt a column at a time,
/// so a unit's batches meet their repeats). The same bytes either way. Rows past the last in the last tile row are left as the
/// slot held them: the output's padding is undefined there. So is a row whose source is
/// [`GATHER_HOLE`]: nothing is read for it. With fewer output tiles than `units`, rows are dealt
/// instead (at least [`GATHER_DEAL_ROWS`] a unit), and only the rows gathered are written: the
/// others keep what GDDR held, as undefined.
///
/// With `zero` (a `[1, cols]` tensor of `sources`' datum kind whose tiles are zero throughout,
/// padding included: `Session`'s kept zero row), the padding rows of the last tile row are zeros
/// instead ([`gather_pad_zero`]): read from `zero`'s tile in the same column as two or three
/// contiguous ranges ([`pad_row_ranges`]) -- into each edge tile's slot before it is written out,
/// or, rows dealt, into one slot a unit and written into place. Its columns' padding is still the
/// sources' (each row moved whole).
pub fn gather_rows(
    alloc: &mut DramAlloc,
    sources: &[&DramTensor],
    rows: &[(usize, usize)],
    cols: usize,
    units: usize,
    zero: Option<&DramTensor>,
) -> Result<Work> {
    use tt_isa::dm::{op, TILE_DATA};
    const GROUP: usize = 64;
    let Some(first) = sources.first() else {
        return Err(TensorError::Shape("a row gather with no source".into()));
    };
    let elem = first.elem;
    for (k, t) in sources.iter().enumerate() {
        if t.cols != cols || t.elem != elem {
            return Err(TensorError::Shape(format!(
                "a row gather's source {k} is [{}, {}] {:?}, not [_, {cols}] {elem:?}",
                t.rows, t.cols, t.elem
            )));
        }
    }
    if rows.is_empty() || cols == 0 {
        return Err(TensorError::Shape("a row gather of nothing".into()));
    }
    if let Some((i, &(k, r))) = rows
        .iter()
        .enumerate()
        .find(|(_, &(k, r))| k != GATHER_HOLE && (k >= sources.len() || r >= sources[k].rows))
    {
        return Err(TensorError::Shape(format!(
            "a row gather's row {i} names row {r} of source {k}, which has none"
        )));
    }
    if let Some(z) = zero {
        if z.cols != cols || z.elem != elem || z.rows != 1 || matches!(elem, Elem::Packed(_)) {
            return Err(TensorError::Shape(format!(
                "a row gather's zero row is [{}, {}] {:?}, not [1, {cols}] {elem:?}",
                z.rows, z.cols, z.elem
            )));
        }
    }
    // The padding rows' ranges in an edge tile, read from `zero` (none: whole tiles, or no `zero`,
    // or the negative control's skip).
    let pad = match zero {
        Some(_)
            if rows.len() % 32 != 0
                && !PROBE_GATHER_PAD_SKIP.load(std::sync::atomic::Ordering::Relaxed) =>
        {
            pad_row_ranges(rows.len() % 32)
        }
        _ => Vec::new(),
    };
    // What the padding is read from: only where there are ranges to read.
    let zero = zero.filter(|_| !pad.is_empty());
    let stage = staging("row gather slots", GROUP)?;
    if stage % tt_isa::dram::ALIGN != 0 {
        return Err(TensorError::Shape(
            "row gather staging not 64-aligned".into(),
        ));
    }
    let out = DramTensor::alloc_elem(alloc, rows.len(), cols, elem)?;
    let [ort, oct] = out.grid();
    let face_row =
        |r: usize, h: usize| TILE_DATA + (((r / 16) * 2 + h) * 1024 + (r % 16) * 64) as u64;
    if ort * oct < units {
        // Fewer output tiles than units (a stacked product's `[heads, n]`): a tile's 32 rows on
        // one unit would cost it 64 entries. Dealt by rows instead, each a read of its two face
        // rows (1,024 bytes apart in any tile, so one 1,088-byte read lands both where the
        // output row's go) into a slot of its own, and two 64-byte writes into place.
        // An item `(i, oj, k, sr)`; `k` `GATHER_HOLE` with `i` past the rows: the padding of
        // column `oj`'s edge tile, zeroed after the column's rows.
        let items: Vec<(usize, usize, usize, usize)> = (0..oct)
            .flat_map(|oj| {
                rows.iter()
                    .enumerate()
                    .filter(|(_, &(k, _))| k != GATHER_HOLE)
                    .map(move |(i, &(k, sr))| (i, oj, k, sr))
                    .chain(zero.map(|_| (rows.len(), oj, GATHER_HOLE, 0)))
            })
            .collect();
        let per = items.len().div_ceil(units).clamp(GATHER_DEAL_ROWS, GROUP);
        let jobs = items
            .chunks(per)
            .map(|chunk| {
                let (mut read, mut write) = (Vec::new(), Vec::new());
                // The slot the unit's zeros are read into, once: every column's are alike.
                let mut zeros: Option<u64> = None;
                for (q, &(i, oj, k, sr)) in chunk.iter().enumerate() {
                    if let (GATHER_HOLE, Some(zero)) = (k, zero) {
                        let to = out.tile(ort - 1, oj);
                        let slot = *zeros.get_or_insert_with(|| {
                            let (from, slot) = (zero.tile(0, oj), stage + q as u64 * TILE_SLOT);
                            for (z, &(off, len)) in pad.iter().enumerate() {
                                read.push([
                                    op::READ,
                                    from.channel().index() as u32,
                                    (z % tt_isa::dram::PORTS as usize) as u32,
                                    (from.offset() + TILE_DATA + off) as u32,
                                    (slot + TILE_DATA + off) as u32,
                                    len,
                                    0,
                                    0,
                                ]);
                            }
                            slot
                        });
                        for &(off, len) in &pad {
                            write.push([
                                op::WRITE,
                                to.channel().index() as u32,
                                0,
                                (to.offset() + TILE_DATA + off) as u32,
                                (slot + TILE_DATA + off) as u32,
                                len,
                                0,
                                0,
                            ]);
                        }
                        continue;
                    }
                    let (from, slot) = (sources[k].tile(sr / 32, oj), stage + q as u64 * TILE_SLOT);
                    let r = i % 32;
                    read.push([
                        op::READ,
                        from.channel().index() as u32,
                        (q % tt_isa::dram::PORTS as usize) as u32,
                        (from.offset() + face_row(sr % 32, 0)) as u32,
                        (slot + face_row(r, 0)) as u32,
                        1024 + 64,
                        0,
                        0,
                    ]);
                    let to = out.tile(i / 32, oj);
                    for h in 0..2 {
                        write.push([
                            op::WRITE,
                            to.channel().index() as u32,
                            0,
                            (to.offset() + face_row(r, h)) as u32,
                            (slot + face_row(r, h)) as u32,
                            64,
                            0,
                            0,
                        ]);
                    }
                }
                vec![Step::Transfer {
                    what: "row gather list",
                    depth: 1,
                    batches: vec![TransferBatch { read, write }],
                }]
            })
            .collect();
        let desc = gather_desc(sources, rows, zero, &out);
        return Ok(Work { out, jobs, desc });
    }
    // Each output tile is built in a staging slot by B and written out by NC, a batch of tiles a
    // credit, two batches alternating halves of the staging so NC writes one out while B reads the
    // next. A tile takes the cheapest of three ways to the same bytes:
    // - a slot of its batch already holds the same rows of the same tile column (a broadcast's
    //   repeated tile): nothing is read, and NC writes that slot again;
    // - its 32 rows are one aligned source tile's, in order (a broadcast of whole tiles): one read
    //   of the tile's data brings all 64 face rows;
    // - else a read a face row (two a row), and the edge tile's padding zeros.
    // A batch's sides must each fit a packet's side, and its slots half the staging.
    const SIDE: usize = TRANSFER_SIDE_MAX - 2;
    const HALF: usize = GROUP / 2;
    const _: () = assert!(64 + 3 <= SIDE);
    // Packed tiles are not laid out as 32-bit face rows: their tiles are never read whole here.
    let whole_tiles = !matches!(elem, Elem::Packed(_));
    // Output tile rows whose rows are alike (the same sources, and both or neither the edge tile
    // row), each named by the first such row: every column's tiles there are the same bytes.
    let class: Vec<usize> = {
        // A tile row's rows and whether it is the edge row: its key.
        type TileRow<'a> = (&'a [(usize, usize)], bool);
        let mut first: std::collections::HashMap<TileRow, usize> = Default::default();
        (0..ort)
            .map(|oi| {
                let key = (
                    &rows[oi * 32..(oi * 32 + 32).min(rows.len())],
                    oi == ort - 1,
                );
                *first.entry(key).or_insert(oi)
            })
            .collect()
    };
    // The source tile output tile row `oi` reads whole, if its rows are one, in order:
    // `(source, tile row)`.
    let whole: Vec<Option<(usize, usize)>> = (0..ort)
        .map(|oi| {
            let tile = &rows[oi * 32..(oi * 32 + 32).min(rows.len())];
            let (k, sr) = *tile.first()?;
            (whole_tiles
                && tile.len() == 32
                && k != GATHER_HOLE
                && sr % 32 == 0
                && tile
                    .iter()
                    .enumerate()
                    .all(|(r, &(kr, s))| kr == k && s == sr + r))
            .then_some((k, sr / 32))
        })
        .collect();
    // Where tile rows repeat, a unit takes a column's tiles together, so its batches find them
    // staged; else row by row, as the output lies.
    let distinct = class.iter().enumerate().filter(|&(oi, &c)| c == oi).count();
    let by_column = distinct < ort;
    let tile_at = |t: usize| {
        if by_column {
            (t % ort, t / ort)
        } else {
            (t / oct, t % oct)
        }
    };
    let mut jobs = Vec::new();
    for run in runs(ort * oct, units, GROUP) {
        let mut batches: Vec<TransferBatch> = Vec::new();
        // The open batch: its two sides, and what its slots hold, `(class, column)` in slot order.
        let mut read = Vec::new();
        let mut write = Vec::new();
        let mut staged: Vec<(usize, usize)> = Vec::new();
        let mut n = 0u32;
        for t in run {
            let (oi, oj) = tile_at(t);
            let key = (class[oi], oj);
            let held = staged.contains(&key);
            let reads = match (held, whole[oi]) {
                (true, _) => 0,
                (false, Some(_)) => 1,
                (false, None) => {
                    let edge = if oi == ort - 1 && zero.is_some() {
                        pad.len()
                    } else {
                        0
                    };
                    2 * 32usize.min(rows.len() - oi * 32) + edge
                }
            };
            if !held && staged.len() == HALF || read.len() + reads > SIDE || write.len() + 1 > SIDE
            {
                batches.push(TransferBatch {
                    read: std::mem::take(&mut read),
                    write: std::mem::take(&mut write),
                });
                staged.clear();
                n = 0;
            }
            let first_slot = stage + (batches.len() % 2 * HALF) as u64 * TILE_SLOT;
            let at = match staged.iter().position(|&s| s == key) {
                Some(at) => at,
                None => {
                    staged.push(key);
                    let slot = first_slot + (staged.len() - 1) as u64 * TILE_SLOT;
                    if let Some((src, ti)) = whole[oi] {
                        let from = sources[src].tile(ti, oj);
                        read.push([
                            op::READ,
                            from.channel().index() as u32,
                            n % tt_isa::dram::PORTS as u32,
                            (from.offset() + TILE_DATA) as u32,
                            (slot + TILE_DATA) as u32,
                            4096,
                            0,
                            0,
                        ]);
                        n += 1;
                    } else {
                        for r in 0..32.min(rows.len() - oi * 32) {
                            let (src, sr) = rows[oi * 32 + r];
                            if src == GATHER_HOLE {
                                continue;
                            }
                            let from = sources[src].tile(sr / 32, oj);
                            for h in 0..2 {
                                read.push([
                                    op::READ,
                                    from.channel().index() as u32,
                                    n % tt_isa::dram::PORTS as u32,
                                    (from.offset() + face_row(sr % 32, h)) as u32,
                                    (slot + face_row(r, h)) as u32,
                                    64,
                                    0,
                                    0,
                                ]);
                                n += 1;
                            }
                        }
                        if oi == ort - 1 {
                            if let Some(zero) = zero {
                                // The edge tile's padding rows, zeros from the kept row.
                                let from = zero.tile(0, oj);
                                for &(off, len) in &pad {
                                    read.push([
                                        op::READ,
                                        from.channel().index() as u32,
                                        n % tt_isa::dram::PORTS as u32,
                                        (from.offset() + TILE_DATA + off) as u32,
                                        (slot + TILE_DATA + off) as u32,
                                        len,
                                        0,
                                        0,
                                    ]);
                                    n += 1;
                                }
                            }
                        }
                    }
                    staged.len() - 1
                }
            };
            let slot = first_slot + at as u64 * TILE_SLOT;
            let to = out.tile(oi, oj);
            write.push([
                op::WRITE,
                to.channel().index() as u32,
                write.len() as u32 % tt_isa::dram::PORTS as u32,
                (to.offset() + TILE_DATA) as u32,
                (slot + TILE_DATA) as u32,
                4096,
                0,
                0,
            ]);
        }
        if !write.is_empty() {
            batches.push(TransferBatch { read, write });
        }
        jobs.push(vec![Step::Transfer {
            what: "row gather list",
            depth: 2,
            batches,
        }]);
    }
    let desc = gather_desc(sources, rows, zero, &out);
    Ok(Work { out, jobs, desc })
}

/// A row gather's node: the sources its rows read, and the zero row its padding is read from.
fn gather_desc(
    sources: &[&DramTensor],
    rows: &[(usize, usize)],
    zero: Option<&DramTensor>,
    out: &DramTensor,
) -> crate::graph::OpDesc {
    let mut inputs = row_sources(sources, rows);
    if let Some(z) = zero {
        if !inputs.iter().any(|t| t.placement == z.placement) {
            inputs.push(z);
        }
    }
    crate::graph::OpDesc::new("gather_rows", inputs, [out])
}
