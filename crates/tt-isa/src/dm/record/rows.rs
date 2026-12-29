//! Records whose rows are chosen by indices in L1: [`SELECT_ROWS`] reads them, [`SCATTER_ROWS`] writes them.

use super::*;

/// Whole rows of a table, chosen by indices already in L1, GDDR -> L1:
/// `[SELECT_ROWS, idx_at, count, bound, j0, cols, stage_at, flags]` + `X`.
/// The slot at `idx_at` holds one tile of I32 indices, in tile row 0 (a
/// `[1, n]` index tensor's tile): index `r` is the datum at `(0, r)`. Row `q`
/// of a slot is read as row 0 of one `idx_at` moved by that row's place in
/// the face layout, `(q / 16 * 512 + q % 16 * 16) * 4` bytes, which is how a
/// `[taps, n]` index tensor gives each tap its own row
/// (`tt_kernels::index::select_taps_jobs`, a convolution's im2col). For each
/// of the first `count` (1..=32) indices `v`, row `v` of `X` (a table of
/// `bound` rows) goes to row `r` of the output tile, for tile columns
/// `j0..j0 + cols` of `X`, into the slot `j - j0` from `stage_at` -- two
/// 64-byte face-row reads a tile column, as `tensor::gather_rows` makes them,
/// except that the source tile is found here, from the index the card holds.
/// The mover refuses an index at or past `bound` ([`super::error::DOMAIN`])
/// before it issues a read, the contract of [`op::INDEX_PICK`] (which reads
/// the index as `u32`, so a negative one is refused too). Rows `count..32` of
/// each output tile are left as the slot held them.
///
/// `flags` is `0` for 32-bit datums (F32, I32, Bool), or [`SELECT_ROWS_BF16`] with an aside
/// region for a table of BF16 slots (roadmap W1, the BF16 embedding lookup). A BF16 face-row is 32
/// bytes, so a source row and its output row are congruent mod 64 (what a GDDR read needs) only
/// when their face-rows have the same parity, which the index decides: such a row is read where it
/// goes, and any other into the aside region, at `aside + ((j * count + r) * 2 + h) * 64 +
/// from % 64`, then moved to its place by one [`op::COPY_HALFWORDS`] of 16 datums once every read
/// is issued (B waits for the reads before its first copy). The aside region is
/// `(flags >> SELECT_ROWS_ASIDE_SHIFT) * 64`, `cols x count x 128` bytes of the data arena.
/// The output tiles are BF16 tiles at the FP32 slots' stride from `stage_at`.
///
/// With [`select_rows_block`] in its flags an index names a **block** of 2, 4, 8 or 16 rows, aligned
/// to its size: `count` blocks (their rows at most 32), `bound` of them, block `v`'s rows `v` times
/// the size and on, going to the output tile's rows in order. Such rows are one piece of a face, so
/// each is one read of `size x 64` bytes a face (32 a row of BF16, which needs no aside region: two
/// rows or more keep every address's place mod 64).
///
/// The slots are not checked against the data arena here (the mover's image has
/// no room for it; `tt_kernels::index::select_rows_jobs` places them from its
/// plan and refuses any outside it); each read's L1 range is checked as any
/// read's is.
///
/// The one record whose expansion depends on L1 data: the reader the caller
/// gives [`expand_reads`] says what an index word holds. The host's
/// [`expand`] has no L1, reads every index as `0` and so checks the record's
/// geometry (alignment, range) and nothing about the indices.
pub const SELECT_ROWS: u32 = 0x18;
/// [`SELECT_ROWS`]'s flag for a table of BF16 slots: 32-byte face-rows, some moved through the
/// aside region its flags name ([`SELECT_ROWS_ASIDE_SHIFT`]).
pub const SELECT_ROWS_BF16: u32 = 1;
/// [`SELECT_ROWS`]'s flag for a table whose rows are laid dense
/// (`tt_kernels::index::dense_rows_jobs`): row `v` of the table is tile row `v` of `X`, its
/// 32-bit datums in order, 1,024 a slot. `j0` is then the slot (the tile column of `X`), and the
/// flags from [`SELECT_ROWS_ASIDE_SHIFT`] up the first of its `cols` columns of 32 datums
/// (`at + cols <= 32`); index `r`'s are one read of `cols x 128` bytes to `stage_at + r x cols x
/// 128`, a row-major block for [`op::TILIZE`] (`stage_at` its first datum, `TILE_DATA` mod 64 as
/// the slots' datums are). The host works out the slot, which keeps the mover's code small (`dm_b`
/// with the profile's stamps has little room).
///
/// With [`SELECT_ROWS_BF16`] the table's slots are BF16 ones and every length above is half: a whole
/// slot is one read of 2,048 bytes. No other flag bit goes with it, and neither form has an aside
/// region: a dense row's place mod 64 is its column's, not its index's.
pub const SELECT_ROWS_DENSE: u32 = 2;

/// Whether a [`SELECT_ROWS`] record's flags are [`SELECT_ROWS_DENSE`]'s (its upper bits a
/// column, not an aside region).
pub const fn select_rows_dense(flags: u32) -> bool {
    flags & ((1 << SELECT_ROWS_ASIDE_SHIFT) - 1) & !SELECT_ROWS_BF16 == SELECT_ROWS_DENSE
}

/// The indices whose rows lie in one tile row of the tensor of an indexed record (`head`
/// [`SELECT_ROWS`] or [`SCATTER_ROWS`]) with these flags: 32 rows in face order, or as many as a
/// slot holds dense. (A [`select_rows_block`] index is counted as its rows are.)
pub const fn indices_a_tile_row(head: u32, flags: u32) -> u32 {
    if head == SELECT_ROWS && select_rows_dense(flags) {
        1
    } else if head == SCATTER_ROWS && flags & SCATTER_ROWS_DENSE != 0 {
        1 << (flags >> SCATTER_ROWS_DENSE_SHIFT)
    } else {
        32
    }
}
/// [`SELECT_ROWS`]'s flags bits from which the aside region's address, in 64-byte units, is held
/// (with [`SELECT_ROWS_BF16`]; no other bit is defined).
pub const SELECT_ROWS_ASIDE_SHIFT: u32 = 8;
/// [`SELECT_ROWS`]'s flags bits that hold the base-2 logarithm of an index's rows, 0 for one row.
pub(super) const SELECT_ROWS_BLOCK_SHIFT: u32 = 4;
pub(super) const SELECT_ROWS_BLOCK: u32 = 7 << SELECT_ROWS_BLOCK_SHIFT;

/// [`SELECT_ROWS`]'s flags for indices of `rows` rows each: 1, 2, 4, 8 or 16.
pub const fn select_rows_block(rows: u32) -> u32 {
    assert!(rows.is_power_of_two() && rows <= 16);
    rows.trailing_zeros() << SELECT_ROWS_BLOCK_SHIFT
}
/// Whole rows written over a tensor's rows chosen by indices already in L1,
/// L1 -> GDDR: [`SELECT_ROWS`] the other way, on the writer. `[SCATTER_ROWS,
/// idx_at, count, bound, j0, cols, stage_at, flags]` + `X`. For each of the
/// first `count` (1..=32) indices `v` (index `r` at `(0, r)` of the slot at
/// `idx_at`, or at `(r, 0)` with [`SCATTER_ROWS_COLUMN`]: an `[n, 1]` index
/// tensor's tile), row `r` of the slots `j - j0` from `stage_at` goes to row
/// `v` of `X` (a tensor of `bound` rows), for tile columns `j0..j0 + cols` --
/// two 64-byte face-row writes a tile column, as `tensor::write_rows` makes
/// them, except that the destination is found here, from the index the card
/// holds. Every other datum of `X` is left as it was.
///
/// An index at or past `bound`, or a negative one (read as `u32`), is
/// [`super::error::DOMAIN`] before any write is issued. When two of the
/// record's indices name one row, **the later one's row is written** and the
/// earlier one's is not: writes to one address through different ports are not
/// ordered, so the record, not the NoC, decides. Between records the writer's
/// credit pop waits for its writes (`Action::Pop`), so a later batch's row
/// lands after an earlier batch's.
///
/// `flags`: [`SCATTER_ROWS_COLUMN`], and a range of the indices to write
/// ([`scatter_rows_range`]): only the rows `r` in it are written, while a
/// repeated row is still written only from the last of all `count` indices,
/// so records that split one batch's indices between them write each address
/// once, from the same index one record would (a row's writer is the record
/// whose range holds its last index). With [`SCATTER_ROWS_BF16`], `X` and the
/// staged tiles are BF16 (`X` naming its BF16 slots, the staged ones at their
/// FP32 stride): two 32-byte face-row writes a tile column, which need no
/// aside region (a write's addresses need only 16-byte congruence, and every
/// BF16 face-row sits at 16 or 48 mod 64). Any other bit is
/// [`super::error::RANGE`].
///
/// **A whole tile row:** when all 32 indices are written by this record (32 of
/// them and no range short of all) and they are `v0, v0 + 1, ..., v0 + 31`
/// with `v0` a multiple of 32, the staged tiles are the destination tiles of
/// tile row `v0 / 32` row for row, so each tile column is one write of its data
/// (4,096 bytes, or 2,048 BF16) instead of 64 face-row writes: the same bytes
/// to the same addresses (a prefill chunk's keys or values into a
/// position-major cache, whose start the card holds). Decided per record from
/// the indices read here, so a trace replayed at other indices takes whichever
/// form those make. As with [`SELECT_ROWS`], the
/// slots are not checked against the data arena here
/// (`tt_kernels::index::scatter_rows_jobs` places them from its plan); each
/// write's L1 range is checked as any write's is. The host's [`expand`] reads
/// every index as `0`, so it checks the geometry only.
pub const SCATTER_ROWS: u32 = 0x1A;

/// [`SCATTER_ROWS`]'s indices are a column, `(r, 0)` of the slot: an `[n, 1]`
/// index tensor, read where it is with no repack.
pub const SCATTER_ROWS_COLUMN: u32 = 1 << 1;
/// [`SCATTER_ROWS`]'s flag for a tensor of BF16 slots (a BF16 KV cache): 32-byte face-rows.
pub const SCATTER_ROWS_BF16: u32 = 1;
/// [`SCATTER_ROWS`]'s flag for a tensor whose slots hold rows laid dense, `2^k` rows of
/// `1,024 / 2^k` datums each ([`scatter_rows_dense`]; `tt_kernels::blocks`, a cache of blocks of
/// positions): index `v` names row `v % 2^k` of the slots of tile row `v / 2^k`. Row `r`'s part for
/// slot `j0 + j` is staged at `stage_at + (r x cols + j) x len`, `len` a part's bytes (4,096 / 2^k,
/// or half with [`SCATTER_ROWS_BF16`]), and is one write. Ranges and repeated indices are as in face
/// order.
pub const SCATTER_ROWS_DENSE: u32 = 1 << 2;
/// [`SCATTER_ROWS`]'s flags bits from which a dense tensor's `k` is held.
pub(super) const SCATTER_ROWS_DENSE_SHIFT: u32 = 24;

/// [`SCATTER_ROWS`]'s flags for a tensor of `rows` rows a slot laid dense: 1, 2, 4, 8 or 16.
pub const fn scatter_rows_dense(rows: u32) -> u32 {
    assert!(rows.is_power_of_two() && rows <= 16);
    SCATTER_ROWS_DENSE | rows.trailing_zeros() << SCATTER_ROWS_DENSE_SHIFT
}
/// The bits of a [`SCATTER_ROWS`] index range ([`scatter_rows_range`]).
pub(super) const SCATTER_ROWS_RANGE: u32 = 0x3f << 8 | 0x3f << 16;

/// [`SCATTER_ROWS`]'s flags for writing only indices `rows` (within `0..32`,
/// not empty) of its `count`: the first at bits 8..14, the end at bits 16..22.
/// No range (both zero) is every index.
pub const fn scatter_rows_range(rows: core::ops::Range<u32>) -> u32 {
    rows.start << 8 | rows.end << 16
}

/// [`SELECT_ROWS`] of a BF16 table, its indices checked: each index's two face-rows of every tile
/// column read where they go when their parity agrees, else into the aside region, then the aside
/// ones moved to their places (the record's documentation). Out of line, as its own code: the F32
/// arm's loop is the hot one.
#[inline(never)]
pub(super) fn select_bf16_rows(
    table: &TensorRef,
    index: &mut dyn FnMut(u32) -> u32,
    [idx_at, count, j0, cols, stage_at, flags]: [u32; 6],
    emit: &mut dyn FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    const DATA: u32 = TILE_DATA as u32;
    let aside = (flags >> SELECT_ROWS_ASIDE_SHIFT) * 64;
    let slot = table.slot_bytes();
    let word = |r: u32| idx_at + DATA + (r / 16 * 256 + r % 16) * 4;
    // A BF16 tile's face-row `h` of row `r`: 32 bytes, at 16 or 48 mod 64.
    let face_row = |r: u32, h: u32| DATA + ((r / 16 * 2 + h) * 16 + r % 16) * 32;
    // Where row `r`'s face-row `h` of tile column `j` lands (`from` its source), and whether that
    // is the aside region.
    let at = |from: u32, r: u32, j: u32, h: u32| {
        let to = stage_at + j * TILE_SLOT as u32 + face_row(r, h);
        if (from ^ to) % 64 == 0 {
            (to, to, false)
        } else {
            (aside + ((j * count + r) * 2 + h) * 64 + from % 64, to, true)
        }
    };
    let mut port = 0;
    for copies in [false, true] {
        for r in 0..count {
            let v = index(word(r));
            let mut row = table.cursor(v / 32, j0)?;
            for j in 0..cols {
                let (ch, off) = row.next_with_slot(slot)?;
                for h in 0..2 {
                    let from = off + face_row(v % 32, h);
                    let (got, to, aside) = at(from, r, j, h);
                    if !copies {
                        emit([op::READ, ch, port, from, got, 32, 0, 0])?;
                        port = if port + 1 == PORTS { 0 } else { port + 1 };
                    } else if aside {
                        emit([super::op::COPY_HALFWORDS, got, to, 16, 2, 2, 0, 0])?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// The indices a [`SCATTER_ROWS`] with these flags writes: a range of them, or (none given) all.
#[inline(always)]
pub(super) fn scattered_range(flags: u32) -> Result<(u32, u32), u32> {
    match (flags >> 8 & 0x3f, flags >> 16 & 0x3f) {
        (0, 0) => Ok((0, 32)),
        (first, end) if first < end && end <= 32 => Ok((first, end)),
        _ => Err(super::error::RANGE),
    }
}

/// Index `r`'s byte within the datums of a [`SCATTER_ROWS`]' index slot: along row 0, or down
/// column 0 ([`SCATTER_ROWS_COLUMN`]).
#[inline(always)]
pub(super) fn scattered_index(flags: u32, r: u32) -> u32 {
    if flags & SCATTER_ROWS_COLUMN != 0 {
        (r / 16 * 512 + r % 16 * 16) * 4
    } else {
        (r / 16 * 256 + r % 16) * 4
    }
}

/// [`SELECT_ROWS`]'s and [`SCATTER_ROWS`]'s shared header checks: `count` indices of a tensor of
/// `bound` rows, `2^log` a tile row, tile columns `j0..j0 + cols` of the record's tensor, whose
/// slots are BF16's where `half` says so. Out of line: one copy an image.
#[inline(never)]
pub(super) fn indexed_rows(
    rec: &[[u32; 8]],
    count: u32,
    [bound, log]: [u32; 2],
    [j0, cols]: [u32; 2],
    half: bool,
) -> Result<TensorRef, u32> {
    if count == 0 || count > 32 || bound == 0 || bound > i32::MAX as u32 {
        return Err(super::error::LENGTH);
    }
    let cols = extent(cols)?;
    let x = tensor_slotted(rec, 1)?;
    // Every tile number a checked index can name fits a `u32` (the cursor
    // adds without checking: an index comes from L1).
    let tiles = bound
        .div_ceil(1 << log)
        .checked_mul(x.ct)
        .and_then(|t| t.checked_add(x.first));
    if x.ct == 0
        || tiles.is_none()
        || j0.checked_add(cols).is_none_or(|end| end > x.ct)
        || half != (x.slot != 0)
    {
        return Err(super::error::RANGE);
    }
    Ok(x)
}
