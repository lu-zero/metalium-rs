//! Rows packed into whole tiles: one row, several, stacks of them, and a row split into tiles.

use tt_isa::dm::{TILE_DATA, TILE_SLOT};
use tt_isa::dram::DramRange;
use tt_isa::format::TileFormat;

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::padding::Pad;
use super::repack::PROBE_TWIN_ROW_SHIFT;
use super::work::{runs, staging, Job, Step, TransferBatch, Work};
use super::{DramTensor, Elem};

/// Bytes of one face row (16 datums) of a packed row's tiles ([`pack_row`]): 64 in FP32, 32 in
/// BF16. A packed `A`'s pairs start `K` tile `kk`'s unpack this many bytes a row into its packed
/// face ([`crate::matmul::packed_a_pairs`]). Only FP32 and BF16 rows are packed.
pub const fn packed_row_bytes(format: TileFormat) -> u64 {
    match format.l1() {
        tt_isa::tile::L1Format::Bf16 => 32,
        _ => 64,
    }
}

/// One row of `K` values (`t`, `[1, K]`, `K` a multiple of 32) laid out `[K / 32, 32]`: row
/// `kk` is `t`'s columns `32 kk..32 kk + 32`, the row of `t`'s tile `kk` that holds data. A
/// product's packed `A` ([`Reads::packed_a`]): it reads `K / 1024` tiles, where a thin read
/// reads `K / 32`, an entry each. Spread over `units`: each reads its tiles' rows (one entry a
/// tile) and writes each row's two face rows into place (two `WRITE`s), B reading and NC
/// writing ([`Step::Transfer`]), no kernel. Data movement only, so bit for bit; the last tile's
/// rows past `K / 32` are not written (padding, `Undefined`).
///
/// FP32 or BF16 (a BF16 activation, roadmap W1): the packed row keeps `t`'s format, its face
/// rows [`packed_row_bytes`] long. A BFP row is refused: its exponents are shared along 16
/// datums of a face row, which one row's move cannot carry alone.
/// The tensor a packed row of `kt` tiles of `elem` (F32 or BF16) is laid in ([`pack_row`], a
/// packed twin): `[kt, 32]` in FP32-sized slots whatever the format, which a product reads with
/// `READ_RUN` a `TILE_SLOT` a tile; its padding undefined.
pub(crate) fn packed_row_tensor(
    alloc: &mut DramAlloc,
    kt: usize,
    elem: Elem,
) -> Result<DramTensor> {
    Ok(DramTensor {
        rows: kt,
        cols: 32,
        elem,
        placement: alloc.alloc_slots(kt.div_ceil(32), TILE_SLOT)?,
        pad: std::cell::Cell::new(Pad::Undefined),
    })
}

pub fn pack_row(alloc: &mut DramAlloc, t: &DramTensor, units: usize) -> Result<Work> {
    if t.rows != 1 || t.cols % 32 != 0 {
        return Err(TensorError::Shape(format!(
            "a packed row is [1, K] with K whole tiles, not [{}, {}]",
            t.rows, t.cols
        )));
    }
    pack_rows(alloc, t, units)
}

/// [`pack_row`] of each of `t`'s rows (`[rows, K]`, `K` whole tiles) in one op: row
/// `r`'s packed row is the `ceil(K / 1024)` tiles from tile `r ceil(K / 1024)` of the result (laid
/// as [`packed_row_tensor`] lays one), a product's packed `A` for that row alone (a routed product
/// of several rows, [`matmul_routed_rows`]). Row `r` of each of `t`'s tiles is read from its first
/// face-row on (faces `2 (r / 16)` and the next) and its two face rows written into place, as
/// [`pack_row`] moves row 0's: for one row, [`pack_row`]'s jobs exactly.
pub fn pack_rows(alloc: &mut DramAlloc, t: &DramTensor, units: usize) -> Result<Work> {
    pack_rows_to(Some(alloc), t, None, units)
}

/// [`pack_rows`] undone: `dense`'s `rows` packed rows of `cols` (whole tiles) datums as a
/// `[rows, cols]` tensor of the same element type, its rows past the last undefined. Data movement
/// only, bit for bit.
pub fn unpack_rows(
    alloc: &mut DramAlloc,
    dense: &DramTensor,
    rows: usize,
    cols: usize,
    units: usize,
) -> Result<Work> {
    let row_bytes = face_row_bytes(dense, UNPACK_ROWS)?;
    let face = 16 * row_bytes;
    let (kt, s) = (cols / 32, cols.div_ceil(1024));
    if rows == 0 || cols == 0 || cols % 32 != 0 || dense.grid() != [rows * s, 1] {
        return Err(TensorError::Shape(format!(
            "[{}, {}] is not {rows} packed rows of {cols} (whole tiles)",
            dense.rows, dense.cols
        )));
    }
    let out = DramTensor::alloc_elem(alloc, rows, cols, dense.elem)?;
    let jobs = face_row_jobs(
        dense,
        rows * kt,
        |item| (item / kt * s * 32 + item % kt, 0),
        |item, half| {
            let (r, kk) = (item / kt, item % kt);
            let in_tile = (r % 32) as u64;
            let f = 2 * (in_tile / 16) + half;
            Some((
                out.tile(r / 32, kk),
                TILE_DATA + f * face + (in_tile % 16) * row_bytes,
            ))
        },
        None,
        units,
        UNPACK_ROWS,
    );
    let jobs = jobs?;
    out.set_pad(Pad::Undefined);
    let desc = crate::graph::OpDesc::new("unpack_rows", [dense], [&out]);
    Ok(Work { out, jobs, desc })
}

/// [`pack_row`] of `t` into `out`, a packed row already made for it ([`packed_row_tensor`] of
/// `t`'s tiles and element type): a constant's packed twin refreshed after it was written in
/// place (`Session::replay`). The same jobs, so the same bytes.
pub(crate) fn pack_row_into(t: &DramTensor, out: &DramTensor, units: usize) -> Result<Work> {
    if t.rows != 1
        || t.cols % 32 != 0
        || out.elem != t.elem
        || [out.rows, out.cols] != [t.cols / 32, 32]
    {
        return Err(TensorError::Shape(format!(
            "a packed row of [{}, {}] {:?} into [{}, {}] {:?}",
            t.rows, t.cols, t.elem, out.rows, out.cols, out.elem
        )));
    }
    pack_rows_to(None, t, Some(out), units)
}

fn pack_rows_to(
    alloc: Option<&mut DramAlloc>,
    t: &DramTensor,
    into: Option<&DramTensor>,
    units: usize,
) -> Result<Work> {
    let row_bytes = face_row_bytes(t, "a packed row")?;
    if t.rows == 0 || t.cols % 32 != 0 {
        return Err(TensorError::Shape(format!(
            "packed rows are [rows, K] with K whole tiles, not [{}, {}]",
            t.rows, t.cols
        )));
    }
    // A face is 16 face rows.
    let face = 16 * row_bytes;
    let (kt, rows) = (t.cols / 32, t.rows);
    let s = kt.div_ceil(32);
    let out = match (into, alloc) {
        (Some(out), _) => out.clone(),
        (None, Some(alloc)) if rows == 1 => packed_row_tensor(alloc, kt, t.elem)?,
        (None, Some(alloc)) => DramTensor {
            rows: rows * s * 32,
            cols: 32,
            elem: t.elem,
            placement: alloc.alloc_slots(rows * s, TILE_SLOT)?,
            pad: std::cell::Cell::new(Pad::Undefined),
        },
        (None, None) => unreachable!("a packed row is made or given"),
    };
    let jobs = face_row_jobs(
        t,
        rows * kt,
        |item| (item / kt, item % kt),
        |item, half| {
            let (r, kk) = (item / kt, item % kt);
            let (dst, d) = (out.tile(r * s + kk / 32, 0), (kk % 32) as u64);
            let f = 2 * (d / 16) + half;
            Some((dst, TILE_DATA + f * face + (d % 16) * row_bytes))
        },
        None,
        units,
        "packed row",
    )?;
    out.set_pad(Pad::Undefined);
    let desc = crate::graph::OpDesc::new("pack_row", [t], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Bytes of one face row of `t`'s tiles ([`packed_row_bytes`]) for a move of whole face rows
/// ([`pack_rows`], [`split_row`]): FP32 or BF16 for a packed row, any 32-bit element or BF16 for a
/// split. A BFP tensor is refused: its exponents are shared along 16 datums of a face row, which
/// one row's move cannot carry alone.
fn face_row_bytes(t: &DramTensor, what: &str) -> Result<u64> {
    let ok = match t.elem {
        Elem::F32 | Elem::BF16 => true,
        Elem::I32 | Elem::Bool => [SPLIT_ROW, UNPACK_ROWS].contains(&what),
        _ => false,
    };
    if !ok {
        return Err(TensorError::Elem {
            op: what.into(),
            got: t.elem,
            wants: Elem::F32,
        });
    }
    Ok(packed_row_bytes(t.format()))
}

/// The rows a tile of a stack ([`stack_rows`]) gives each tile of a tensor of `rows` rows, where one
/// may be made: a power of two, 2 to 8. (One row has a packing of its own, [`pack_row`]; more than
/// eight would halve the reads at best.)
pub(crate) fn stack_height(rows: usize) -> Option<usize> {
    (2..=8).contains(&rows).then(|| rows.next_power_of_two())
}

/// Whether chunks of `kq` tiles may be read from a stack: its tiles, a [`TILE_SLOT`] each in L1 and
/// one more than a chunk fills where the chunk starts inside one, then fit where `kq` BF16 tiles do.
pub(crate) fn stacks(kq: usize) -> bool {
    kq >= 4
}

/// Products built to read a stack in this process: what a gate reads to know one did.
pub(super) static STACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Stacks made by an op of their own ([`stack_rows`]) in this process.
static STACKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many stacks an op of their own has made in this process, not the op whose result it is.
pub fn stacks_made() -> u64 {
    STACKED.load(std::sync::atomic::Ordering::Relaxed)
}

/// How many products have been built to read a stack ([`stack_rows`]) in this process.
pub fn stacks_read() -> u64 {
    STACKS.load(std::sync::atomic::Ordering::Relaxed)
}

static PROBE_STACK_SHIFT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A gate's negative control, never a result: each tile's rows stacked from its second row on.
#[doc(hidden)]
pub fn probe_stack_shift(on: bool) {
    PROBE_STACK_SHIFT.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// The tensor `kt` tiles' first `rows` rows are stacked in ([`stack_rows`], a producer's twin): one
/// tile row of BF16 tiles, its padding undefined.
pub(crate) fn stack_tensor(alloc: &mut DramAlloc, kt: usize, rows: usize) -> Result<DramTensor> {
    let out = DramTensor::alloc_elem(alloc, 32, 32 * (kt * rows).div_ceil(32), Elem::BF16)?;
    out.set_pad(Pad::Undefined);
    Ok(out)
}

/// Whether a result's twin ([`Session::set_packed_twins`]) is a stack: two tiles or more side
/// by side (of [`crate::session::PACKED_A_K_TILES`] or more), where a packed row's are a column.
///
/// [`Session::set_packed_twins`]: crate::session::Session::set_packed_twins
pub(crate) fn twin_stacks(twin: &DramTensor) -> bool {
    twin.cols > 32
}

/// The writes that put tiles `tiles`' first `rows` rows into `stack` ([`stack_rows`]): BF16 tiles
/// whose datums lie from `at` in L1, `step` apart; two writes a tile, a face's rows each.
pub(crate) fn stack_writes(
    stack: &DramTensor,
    rows: usize,
    tiles: std::ops::Range<usize>,
    at: u64,
    step: u64,
) -> Vec<[u32; 8]> {
    let line = packed_row_bytes(TileFormat::BF16);
    let face = 16 * line;
    let shift = match PROBE_STACK_SHIFT.load(std::sync::atomic::Ordering::Relaxed) {
        true => line,
        false => 0,
    };
    let write = |(q, kk): (usize, usize)| {
        let (dst, r) = (stack.tile(0, kk * rows / 32), (kk * rows % 32) as u64);
        [0, 1].map(|half| {
            let to = (2 * (r / 16) + half) * face + (r % 16) * line;
            [
                tt_isa::dm::op::WRITE,
                dst.channel().index() as u32,
                0,
                (dst.offset() + TILE_DATA + to) as u32,
                (at + q as u64 * step + half * face + shift) as u32,
                (rows as u64 * line) as u32,
                0,
                0,
            ]
        })
    };
    tiles.enumerate().flat_map(write).collect()
}

/// `t` (BF16, `[2..=8, K]`, `K` whole tiles) with the rows it has stacked: tile `kk`'s first
/// `rows` ([`stack_height`]) rows are rows `kk rows % 32` on of tile `kk rows / 32` of the result, one
/// tile row of BF16 tiles. What the units of a product of few rows read of `A` is then a tile for
/// `32 / rows` of `K`, not two faces of each, most of which it does not use
/// (`matmul::BlockStreamLayout::a_offset`). Data movement alone (a read and two writes a tile), so bit
/// for bit; rows past `t`'s are what its padding holds.
pub fn stack_rows(alloc: &mut DramAlloc, t: &DramTensor, units: usize) -> Result<Work> {
    use tt_isa::dm::op;
    let rows = stack_height(t.rows).filter(|_| t.elem == Elem::BF16 && t.cols % 32 == 0);
    let Some(rows) = rows.filter(|_| t.cols > 0) else {
        return Err(TensorError::Shape(format!(
            "a stack of [{}, {}] {:?}: 2 to 8 rows of whole BF16 tiles",
            t.rows, t.cols, t.elem
        )));
    };
    let (kt, line) = (t.cols / 32, packed_row_bytes(TileFormat::BF16));
    let group = 64.min(kt);
    let stage = staging("stacked rows", group)? + TILE_DATA;
    let out = stack_tensor(alloc, kt, rows)?;
    let jobs = runs(kt, units, group)
        .into_iter()
        .map(|run| {
            let write = stack_writes(&out, rows, run.clone(), stage, TILE_SLOT);
            let read = run
                .enumerate()
                .map(|(q, kk)| {
                    let src = t.tile(0, kk);
                    [
                        op::READ,
                        src.channel().index() as u32,
                        (kk % tt_isa::dram::PORTS as usize) as u32,
                        (src.offset() + TILE_DATA) as u32,
                        (stage + q as u64 * TILE_SLOT) as u32,
                        ((16 + rows as u64 + 1) * line) as u32,
                        0,
                        0,
                    ]
                })
                .collect();
            vec![Step::Transfer {
                what: "stacked rows",
                depth: 1,
                batches: vec![TransferBatch { read, write }],
            }]
        })
        .collect();
    STACKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let desc = crate::graph::OpDesc::new("stack_rows", [t], [&out]);
    Ok(Work { out, jobs, desc })
}

const SPLIT_ROW: &str = "split row";
const UNPACK_ROWS: &str = "unpacked rows";

/// Where a face row half goes ([`face_row_jobs`]'s `dst`): a slot's range and the byte offset
/// inside it.
type FaceRowDst<'a> = dyn Fn(usize, u64) -> Option<(DramRange, u64)> + 'a;

/// The jobs of a move of one row of each of `n` source tiles of `t` ([`pack_rows`],
/// [`split_row`]): item `q`'s source tile is `t.tile(r / 32, kk)` and its row `r % 32`
/// (`source(q)` gives `(r, kk)`), read from that row's first face row on (faces `2 (r % 32 / 16)`
/// and the next) into a slot of its own, then its two face rows written each where `dst(q, half)`
/// says (a slot's range and the byte offset inside it), or not at all for `None`, and again
/// where `also(q, half)` says (a one-row split's packed twin). Spread over `units`, at most 64
/// tiles a job, 32 with `also` (two writes a tile each: a batch's side stays within
/// `TRANSFER_SIDE_MAX`): B reads, NC writes ([`Step::Transfer`]), no kernel, so bit for bit.
pub(crate) fn face_row_jobs(
    t: &DramTensor,
    n: usize,
    source: impl Fn(usize) -> (usize, usize),
    dst: impl Fn(usize, u64) -> Option<(DramRange, u64)>,
    also: Option<&FaceRowDst<'_>>,
    units: usize,
    what: &'static str,
) -> Result<Vec<Job>> {
    use tt_isa::dm::op;
    let group: usize = if also.is_some() { 32 } else { 64 };
    let row_bytes = face_row_bytes(t, what)?;
    let face = 16 * row_bytes;
    let stage = staging("packed row slots", group.min(n))?;
    Ok(runs(n, units, group)
        .into_iter()
        .map(|run| {
            let (mut read, mut write) = (Vec::new(), Vec::new());
            for (q, item) in run.enumerate() {
                let (r, kk) = source(item);
                let (src, slot) = (t.tile(r / 32, kk), stage + q as u64 * TILE_SLOT);
                let r = (r % 32) as u64;
                // Row `r` of faces `2 (r / 16)` and the next: the first's rows from `r` on, then
                // the second's row `r` (row 0: face 0 whole, then face 1's first row).
                let from = TILE_DATA + 2 * (r / 16) * face + (r % 16) * row_bytes;
                read.push([
                    op::READ,
                    src.channel().index() as u32,
                    (kk % tt_isa::dram::PORTS as usize) as u32,
                    (src.offset() + from) as u32,
                    (slot + from) as u32,
                    (face + row_bytes) as u32,
                    0,
                    0,
                ]);
                for (half, to) in (0..2u64)
                    .flat_map(|half| [Some(dst(item, half)), also.map(|f| f(item, half))])
                    .enumerate()
                {
                    let half = half as u64 / 2;
                    let Some(Some((to, at))) = to else {
                        continue;
                    };
                    write.push([
                        op::WRITE,
                        to.channel().index() as u32,
                        0,
                        (to.offset() + at) as u32,
                        (slot + from + half * face) as u32,
                        row_bytes as u32,
                        0,
                        0,
                    ]);
                }
            }
            vec![Step::Transfer {
                what,
                depth: 1,
                batches: vec![TransferBatch { read, write }],
            }]
        })
        .collect())
}

/// [`split_row`]'s negative controls (`step312_split_row`). Process-wide; a gate's control,
/// never a result.
static PROBE_SPLIT_ROW: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// A [`split_row`] control ([`probe_split_row`]).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitRowProbe {
    /// The move as built.
    Off = 0,
    /// Each face row lands one output row further on (a head off by one), the last row's in the
    /// first.
    RowShifted = 1,
    /// Each source tile's two face rows land in each other's place.
    HalvesSwapped = 2,
}

/// Turn a [`split_row`] control on, or off with [`SplitRowProbe::Off`].
#[doc(hidden)]
pub fn probe_split_row(p: SplitRowProbe) {
    PROBE_SPLIT_ROW.store(p as u8, std::sync::atomic::Ordering::SeqCst);
}

/// One source row's runs of `w` values laid out as the rows of a `[rows, w]` tensor
/// ([`split_row`]): output row `j` is row `at[0]`'s columns `at[1] + j stride..at[1] + j stride +
/// w`. `stride == w` is one run of `rows w` consecutive values (attention's heads split out of a
/// one-row projection, `[1, h hd]` as `[h, hd]`); a wider stride takes every head's first `w`
/// columns (Qwen3.5's queries, each head's `hd` beside its gate's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowSplit {
    pub at: [usize; 2],
    pub rows: usize,
    pub w: usize,
    pub stride: usize,
}

impl RowSplit {
    /// One run of `rows w` values from `at`, in rows of `w`.
    pub fn run(at: [usize; 2], rows: usize, w: usize) -> Self {
        RowSplit {
            at,
            rows,
            w,
            stride: w,
        }
    }

    /// The source columns it reads past `at[1]`: up to the last row's end.
    fn span(&self) -> usize {
        self.rows
            .saturating_sub(1)
            .saturating_mul(self.stride)
            .saturating_add(self.w)
    }

    /// The source tiles [`split_row`] reads, counted from `at[1]`'s: those that hold a value it
    /// takes, an entry each, which its units are spread over.
    fn tiles(&self) -> Vec<usize> {
        (0..self.span().div_ceil(32))
            .filter(|kk| (0..2).any(|half| self.place(32 * kk + 16 * half).is_some()))
            .collect()
    }

    /// Where source column `at[1] + x` goes, if anywhere: its output row and column.
    fn place(&self, x: usize) -> Option<(usize, usize)> {
        let (j, y) = (x / self.stride, x % self.stride);
        (j < self.rows && y < self.w).then_some((j, y))
    }
}

/// Row `s.at[0]`'s runs of `t` from column `s.at[1]` (a multiple of 32) laid out `[s.rows, s.w]`
/// ([`RowSplit`]): attention's head split of a one-row projection, which changes the stored
/// matrix, so no view in tiles holds it. `w` and the stride are multiples of 16, so every 16 datums
/// of a source tile's face row land as one face row of the output, or nowhere; `w = 32` of a whole
/// row is [`pack_row`]'s layout, in a tensor of `t`'s own slot size.
///
/// Spread over the source tiles that hold a value it takes, one entry a tile on `units`: each reads
/// its row (one read) and writes its face rows into place (up to two `WRITE`s), B reading and NC
/// writing ([`Step::Transfer`]), no kernel, as [`pack_rows`] moves. Where the per-element
/// [`repack`] builds a job an output tile (a 24-head row's 4 tiles: 4 units, each reading 24
/// source tiles), this spreads the same bytes over as many units as there are source tiles. Data
/// movement only, so bit for bit, any 32-bit element or BF16; BFP is refused
/// ([`face_row_bytes`]). The output's padding (past `w` columns in its last tile column, past
/// `rows` rows) is not written: [`Pad::Undefined`].
///
/// `twin`, for one output row of F32 whole tiles: the row's packed twin (`[w / 32, 32]`, as
/// [`pack_row`] lays it out, [`Session::packed_twin`]) written by the same jobs, each face row
/// also written to its place there, as [`repack_many`]'s twin: a norm or a product after it
/// reads the row with no packing op.
///
/// [`Session::packed_twin`]: crate::session::Session::packed_twin
pub fn split_row(
    alloc: &mut DramAlloc,
    t: &DramTensor,
    s: RowSplit,
    units: usize,
    twin: Option<&DramTensor>,
) -> Result<Work> {
    let row_bytes = face_row_bytes(t, SPLIT_ROW)?;
    let RowSplit {
        at: [r, c0],
        rows,
        w,
        stride,
    } = s;
    if r >= t.rows
        || c0 % 32 != 0
        || rows == 0
        || w == 0
        || w % 16 != 0
        || stride < w
        || stride % 16 != 0
        || c0 + s.span() > t.cols
        || t.placement.by_column.is_some()
    {
        return Err(TensorError::Shape(format!(
            "a split row: row {r} of [{}, {}] from column {c0} as {rows} rows of {w} a stride of \
             {stride} apart (columns from a tile, w and the stride multiples of 16, the stride at \
             least w, inside an interleaved tensor)",
            t.rows, t.cols
        )));
    }
    if let Some(twin) = twin {
        if rows != 1
            || w % 32 != 0
            || t.elem != Elem::F32
            || twin.elem != Elem::F32
            || [twin.rows, twin.cols] != [w / 32, 32]
        {
            return Err(TensorError::Shape(format!(
                "a packed twin [{}, {}] {:?} for a split row of {rows} rows of {w} {:?}: one F32 \
                 row of whole tiles",
                twin.rows, twin.cols, twin.elem, t.elem
            )));
        }
    }
    let face = 16 * row_bytes;
    let out = DramTensor::alloc_elem(alloc, rows, w, t.elem)?;
    let probe = PROBE_SPLIT_ROW.load(std::sync::atomic::Ordering::Relaxed);
    // The twin's control ([`probe_twin_row_shift`]): each face row one twin row on, in its face.
    let shift = PROBE_TWIN_ROW_SHIFT.load(std::sync::atomic::Ordering::Relaxed) as usize;
    // The source tiles that hold a value it takes (with a stride wider than `w`, a head's other
    // columns may fill whole tiles).
    let tiles = s.tiles();
    // Output column `y` of the one row at the twin's row `y / 32`, column `y % 32`.
    let to_twin = twin.map(|twin| {
        let tiles = &tiles;
        move |q: usize, half: u64| {
            let (_, y) = s.place(32 * tiles[q] + 16 * half as usize)?;
            let (tr, tc) = (y / 32, y % 32);
            let f = 2 * ((tr % 32) / 16) + tc / 16;
            Some((
                twin.tile(tr / 32, 0),
                TILE_DATA + f as u64 * face + ((tr + shift) % 16) as u64 * row_bytes,
            ))
        }
    });
    let jobs = face_row_jobs(
        t,
        tiles.len(),
        |q| (r, c0 / 32 + tiles[q]),
        |q, half| {
            let half = match probe == SplitRowProbe::HalvesSwapped as u8 {
                true => 1 - half,
                false => half,
            };
            // The source face row's first datum, counted from `c0`: its output row and column.
            let (mut j, y) = s.place(32 * tiles[q] + 16 * half as usize)?;
            if probe == SplitRowProbe::RowShifted as u8 {
                j = (j + 1) % rows;
            }
            let f = 2 * ((j % 32) / 16) + (y % 32) / 16;
            Some((
                out.tile(j / 32, y / 32),
                TILE_DATA + f as u64 * face + (j % 16) as u64 * row_bytes,
            ))
        },
        to_twin.as_ref().map(|f| f as &FaceRowDst<'_>),
        units,
        SPLIT_ROW,
    );
    let jobs = jobs?;
    out.set_pad(Pad::Undefined);
    let mut desc = crate::graph::OpDesc::new("split_row", [t], [&out]);
    if let Some(twin) = twin {
        desc = desc.writing(twin);
    }
    Ok(Work { out, jobs, desc })
}
