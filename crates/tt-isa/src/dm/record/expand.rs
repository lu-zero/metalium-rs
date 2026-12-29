//! A record's expansion into the entries it stands for, the same code on the host and on the movers.

use super::by_column::{gather_by_column, gather_span, gather_span_reads};
use super::*;

/// Expand the record `rec` (exactly [`len`] entries) into list entries, handing
/// each to `emit` in order, and stop at the first error either returns.
///
/// The entries are what `tt_kernels::tensor`'s list builders produced before
/// records existed, with an [`op::WAIT`] wherever one of their lists ended
/// inside a job: exactly the list the session used to send.
///
/// The host's expansion, for validation: it has no L1, so a [`SELECT_ROWS`]
/// or [`SCATTER_ROWS`] index reads as `0` (see there).
pub fn expand(rec: &[[u32; 8]], emit: impl FnMut([u32; 8]) -> Result<(), u32>) -> Result<(), u32> {
    let mut zero = |_| 0;
    match rec.first() {
        Some(h) if h[0] == GATHER_INDEXED => {
            let g = indexed_gather(rec, &mut zero)?;
            expand_for::<true, true>(&g, &mut zero, &mut Entries(emit))
        }
        _ => expand_for::<true, true>(rec, &mut zero, &mut Entries(emit)),
    }
}

/// [`expand`] of the reading records only ([`Direction::Read`]): what RISCV
/// B's firmware calls, so the writing records' code is not in its image. A
/// writing record is [`super::error::DIRECTION`]. `index` reads the L1 word
/// at an address, for [`SELECT_ROWS`]; the caller has made the indices
/// visible (waited for the reads that fetched them) before it calls.
pub fn expand_reads(
    rec: &[[u32; 8]],
    mut index: impl FnMut(u32) -> u32,
    emit: impl FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    match rec.first() {
        Some(h) if h[0] == GATHER_INDEXED => {
            let g = indexed_gather(rec, &mut index)?;
            expand_for::<true, false>(&g, &mut index, &mut Entries(emit))
        }
        _ => expand_for::<true, false>(rec, &mut index, &mut Entries(emit)),
    }
}

/// [`expand_reads`] into a [`Sink`], which may take a gather's whole-tile reads as their words
/// ([`Sink::read`]) rather than as entries: what RISCV B's firmware calls. A [`GATHER_INDEXED`] is
/// the caller's to resolve first ([`indexed_gather`]); here it is [`super::error::OP`].
pub fn expand_reads_into(
    rec: &[[u32; 8]],
    mut index: impl FnMut(u32) -> u32,
    sink: &mut impl Sink,
) -> Result<(), u32> {
    expand_for::<true, false>(rec, &mut index, sink)
}

/// [`expand`] of the writing records only: what RISCV NC's firmware calls.
/// `index` reads the L1 word at an address, for [`SCATTER_ROWS`]; the caller
/// has made the indices visible before it calls.
pub fn expand_writes(
    rec: &[[u32; 8]],
    mut index: impl FnMut(u32) -> u32,
    emit: impl FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    expand_for::<false, true>(rec, &mut index, &mut Entries(emit))
}

/// Where a record's expansion goes ([`expand_reads_into`]): each entry in order, and a
/// [`GATHER`]'s whole-tile reads as the words of their [`op::READ`] entries, which by default
/// are those entries ([`Sink::read`]). A sink that takes the words makes the same reads from
/// them, in the same order among the entries, without the entry between.
pub trait Sink {
    fn entry(&mut self, e: [u32; 8]) -> Result<(), u32>;

    /// `[op::READ, channel, port, offset, to, len, 0, 0]`.
    #[inline(always)]
    fn read(&mut self, channel: u32, port: u32, offset: u32, to: u32, len: u32) -> Result<(), u32> {
        self.entry([op::READ, channel, port, offset, to, len, 0, 0])
    }

    /// `count` whole tiles of a tensor's row from `cursor`, `len` bytes each, tile `k` into
    /// `to + k len` through port `(port0 + k) % PORTS`: by default each a [`Sink::read`], in
    /// order. A sink may read the row its own way (RISCV B's, one call a row), making the same
    /// reads in the same order and refusing where these would.
    #[inline(always)]
    fn row(
        &mut self,
        cursor: &mut Cursor<'_>,
        count: u32,
        port0: u32,
        to: u32,
        len: u32,
    ) -> Result<(), u32> {
        let mut port = port0 % PORTS;
        for k in 0..count {
            let (ch, off) = cursor.next_with_slot(len as u64)?;
            self.read(ch, port, off, to + k * len, len)?;
            port = if port + 1 == PORTS { 0 } else { port + 1 };
        }
        Ok(())
    }
}

/// A closure that takes every entry, a gather's reads among them.
struct Entries<F>(F);

impl<F: FnMut([u32; 8]) -> Result<(), u32>> Sink for Entries<F> {
    #[inline(always)]
    fn entry(&mut self, e: [u32; 8]) -> Result<(), u32> {
        (self.0)(e)
    }
}

#[inline(always)]
fn expand_for<const READS: bool, const WRITES: bool>(
    rec: &[[u32; 8]],
    index: &mut impl FnMut(u32) -> u32,
    sink: &mut impl Sink,
) -> Result<(), u32> {
    let h = rec[0];
    if rec.len() != len(h[0]) || !is_record(h[0]) {
        return Err(super::error::OP);
    }
    match direction(h[0]) {
        Some(Direction::Read) if !READS => return Err(super::error::DIRECTION),
        Some(Direction::Write) if !WRITES => return Err(super::error::DIRECTION),
        _ => {}
    }
    match h[0] {
        GATHER => {
            let [_, flags, a_at, b_at, i0, rows, j0, cols] = h;
            let (a_t, b_t, kt) = (flags & 1 != 0, flags & 2 != 0, extent(gather_kt(flags))?);
            let resident = flags & GATHER_A_RESIDENT != 0;
            let b_resident = flags & GATHER_B_RESIDENT != 0;
            // A prefetch or a stream reads `B` with a cap of its own: it has `B` to read.
            if b_resident && flags & (GATHER_PREFETCH | GATHER_STREAM) != 0 {
                return Err(super::error::RANGE);
            }
            let b_unpacked = flags & GATHER_B_UNPACK_TRANSPOSE != 0;
            if b_unpacked && !b_t {
                return Err(super::error::RANGE);
            }
            let b_slot = gather_b_slot(flags)?;
            if gather_b_transpose_refused(flags) {
                return Err(super::error::RANGE);
            }
            let a_slot = gather_a_slot(flags)?;
            // A prefetch's reads stay in flight under the entries after it: plain reads only,
            // never a transposing move (through the scratch, after draining the mover's own ID).
            if flags & GATHER_PREFETCH != 0
                && ((a_t && !resident) || (b_t && !b_unpacked) || flags & GATHER_STREAM != 0)
            {
                return Err(super::error::RANGE);
            }
            let (rows, cols) = (extent(rows)?, extent(cols)?);
            let (a, b) = (tensor_any(rec, 1)?, tensor_any(rec, 3)?);
            if !slot_agrees(&a, a_slot) || !slot_agrees(&b, b_slot) {
                return Err(super::error::RANGE);
            }
            // Tile (i, j) of op(X), into L1 at `to`.
            let fetch =
                |x: &TensorRef, t: bool, i: u32, j: u32, to: u32| -> Result<[u32; 8], u32> {
                    let ((ch, off), op) = if t {
                        (x.tile(j, i)?, op::READ_TRANSPOSED)
                    } else {
                        (x.tile(i, j)?, op::READ)
                    };
                    Ok([op, ch, (i + j) % PORTS, off, to, TILE_SLOT as u32, 0, 0])
                };
            // An untransposed operand's row is consecutive tiles: a cursor steps along it, each
            // tile a whole read in its slot, port `(i + j) % PORTS` ([`Sink::read`]). A
            // transposed one is read down a column.
            let thin = (flags >> GATHER_ROWS_SHIFT) & 0x1f;
            if thin > 16 || (thin != 0 && a_t) {
                return Err(super::error::RANGE);
            }
            // A by-column operand the record reads, or a mark of the L1 order on one, goes out of
            // line once a record: what follows is the interleaved code as it was before the
            // layout, byte for byte (tests in its per-tile loops, or its blocks spread apart, cost
            // every model 2-3%: the movers' code shares L1 with the compute cores' instruction
            // fetches). A resident operand's layout names nothing read: a multicast sender of `A`
            // beside a resident weight reads its `A` here, inline. A mark on `A` is refused there.
            // A `B` taken into L1 by column ([`BSpan`]) beside an interleaved (or resident) `A`
            // stays too: `A`'s tiles take the loop below ([`Sink::read`]), and `B`'s span, checked
            // before anything is read, is read out of line after them ([`gather_span_reads`]).
            let b_span = !b_resident
                && l1_by_column(rec, 3)
                && !l1_by_column(rec, 1)
                && (resident || a.col_tiles == 0);
            if !b_span
                && (l1_by_column(rec, 1)
                    || (!resident && a.col_tiles != 0)
                    || (!b_resident && (b.col_tiles != 0 || l1_by_column(rec, 3))))
            {
                let slots = [a_slot as u32, b_slot as u32];
                return gather_by_column(rec, &a, &b, slots, &mut |e| sink.entry(e));
            }
            // Checked before anything is read; `Some` for a `B` read and marked.
            let span = match b_span {
                true => gather_span(rec, &b, flags, b_at, kt, j0, cols, b_slot as u32)?,
                false => None,
            };
            for i in (0..rows).filter(|_| !resident) {
                let mut row = if a_t {
                    None
                } else {
                    Some(a.cursor(i0 + i, 0)?)
                };
                let r = if i + 1 == rows { thin } else { 0 };
                // A whole row of whole tiles: one call.
                if let Some(c) = row.as_mut().filter(|_| r == 0) {
                    let to = a_at + i * kt * a_slot as u32;
                    sink.row(c, kt, (i0 + i) % PORTS, to, a_slot as u32)?;
                    continue;
                }
                for kk in 0..kt {
                    let to = a_at + (i * kt + kk) * a_slot as u32;
                    match row.as_mut() {
                        // One read of the datums through row `r - 1` of face 1:
                        // face 0 whole (its rows past `r` reach only the
                        // output's padding), then face 1's first `r` rows. One
                        // entry a tile, as a whole tile is: the mover's cost is
                        // per entry as much as per byte (two face-row reads a
                        // tile measured slower on small products).
                        Some(c) => {
                            let (ch, off) = c.next_with_slot(a_slot)?;
                            const DATA: u32 = TILE_DATA as u32;
                            let port = (i0 + i + kk) % PORTS;
                            sink.entry([
                                op::READ,
                                ch,
                                port,
                                off + DATA,
                                to + DATA,
                                thin_bytes(a_slot as u32, r),
                                0,
                                0,
                            ])?;
                        }
                        None => sink.entry(fetch(&a, a_t, i0 + i, kk, to)?)?,
                    }
                }
            }
            if let Some(span) = span {
                return gather_span_reads(&span, &b, &mut |e| sink.entry(e));
            }
            for kk in (0..kt).filter(|_| !b_resident) {
                let mut row = if b_t { None } else { Some(b.cursor(kk, j0)?) };
                // An untransposed row of whole tiles: one call.
                if let Some(r) = row.as_mut() {
                    let to = b_at + kk * cols * b_slot as u32;
                    sink.row(r, cols, (kk + j0) % PORTS, to, b_slot as u32)?;
                    continue;
                }
                for j in 0..cols {
                    let to = b_at + (kk * cols + j) * b_slot as u32;
                    let port = (kk + j0 + j) % PORTS;
                    match row.as_mut() {
                        // Untransposed: a whole tile in its slot (a packed `B`'s its own).
                        Some(r) => {
                            let (ch, off) = r.next_with_slot(b_slot)?;
                            sink.read(ch, port, off, to, b_slot as u32)?;
                        }
                        // The kernel transposes it: the tile as it lies, in its own slot.
                        None if b_unpacked => {
                            let (ch, off) = b.tile_in(j0 + j, kk, b_slot)?;
                            sink.read(ch, port, off, to, b_slot as u32)?;
                        }
                        None => sink.entry(fetch(&b, b_t, kk, j0 + j, to)?)?,
                    }
                }
            }
        }
        SCATTER => {
            let [_, out_at, stride, i0, rows, j0, cols, _] = h;
            let (rows, cols) = (extent(rows)?, extent(cols)?);
            let c = tensor_slotted(rec, 1)?;
            let (whole, data) = (c.slot_bytes(), c.data_bytes());
            for i in 0..rows {
                let mut row = c.cursor(i0 + i, j0)?;
                for j in 0..cols {
                    let (ch, off) = row.next_with_slot(whole)?;
                    let out = out_at + (i * cols + j) * stride;
                    sink.entry([
                        op::WRITE,
                        ch,
                        (i + j) % PORTS,
                        off + TILE_DATA as u32,
                        out,
                        data,
                        0,
                        0,
                    ])?;
                }
            }
        }
        READ_RUN | WRITE_RUN => {
            let [_, first, count, at, flags, grid_ct, grid_rt, _] = h;
            let count = extent(count)?;
            let x = tensor_slotted(rec, 1)?;
            let read = READS && (!WRITES || h[0] == READ_RUN);
            let (row, col) = (read && flags & 1 != 0, read && flags & 2 != 0);
            // The grid the run counts over: the output's for a broadcast, the
            // tensor's own otherwise (and for every older record, whose word
            // 5 is zero).
            let ct = if grid_ct != 0 { grid_ct } else { x.ct };
            if ct == 0 || x.ct == 0 || (row && col) {
                return Err(super::error::LENGTH);
            }
            let column_major = read && flags & 4 != 0;
            if column_major && grid_rt == 0 {
                return Err(super::error::LENGTH);
            }
            let transposed = read && flags & 8 != 0;
            if transposed && (row || col || column_major) {
                return Err(super::error::LENGTH);
            }
            // The moves that work on FP32 datums take FP32 tiles only.
            if x.slot != 0 && (transposed || (col && flags & 16 == 0)) {
                return Err(super::error::RANGE);
            }
            let (whole, data) = (x.slot_bytes() as u32, x.data_bytes());
            let (mut i, mut j) = if column_major {
                let (q, r) = (first / grid_rt, first % grid_rt);
                (r, q)
            } else {
                (first / ct, first % ct)
            };
            // A plain run over the tensor's own grid is consecutive tiles.
            let mut run = if !row && !col && !column_major && !transposed && ct == x.ct {
                Some(x.cursor(i, j)?)
            } else {
                None
            };
            for n in 0..count {
                if n > 0 && column_major {
                    i += 1;
                    if i == grid_rt {
                        (i, j) = (0, j + 1);
                    }
                } else if n > 0 {
                    j += 1;
                    if j == ct {
                        (i, j) = (i + 1, 0);
                    }
                }
                let slot = at + n * TILE_SLOT as u32;
                let (ch, off) = match run.as_mut() {
                    Some(r) => r.next_with_slot(whole as u64)?,
                    None if transposed => x.tile(j, i)?,
                    None => x.tile_in(
                        if row { 0 } else { i },
                        if col { 0 } else { j },
                        whole as u64,
                    )?,
                };
                let op = if col && flags & 16 == 0 {
                    op::READ_BROADCAST_COL
                } else if transposed {
                    op::READ_TRANSPOSED
                } else {
                    op::READ
                };
                sink.entry(if read {
                    [op, ch, n % PORTS, off, slot, whole, 0, 0]
                } else {
                    [
                        op::WRITE,
                        ch,
                        n % PORTS,
                        off + TILE_DATA as u32,
                        slot + TILE_DATA as u32,
                        data,
                        0,
                        0,
                    ]
                })?;
            }
        }
        SELECT_ROWS => {
            let [_, idx_at, count, bound, j0, cols, stage_at, flags] = h;
            // A BF16 table names its slots; an FP32 one none.
            let half = flags & SELECT_ROWS_BF16;
            let dense = select_rows_dense(flags);
            // An index names a block of `2^block` rows; `block` is then the flags' last field.
            let blocks = flags & SELECT_ROWS_BLOCK != 0;
            let block = if blocks {
                flags >> SELECT_ROWS_BLOCK_SHIFT
            } else {
                0
            };
            // Its low bits then, or a table's without a block, are none but the datums' size (an
            // F32 one has no aside region either).
            let low = match (blocks, half) {
                (true, _) => (1 << SELECT_ROWS_BLOCK_SHIFT) - 1,
                (_, 0) => u32::MAX,
                _ => (1 << SELECT_ROWS_ASIDE_SHIFT) - 1,
            };
            if block > 4 || (!dense && flags & low != half) {
                return Err(super::error::RANGE);
            }
            if count > 32 || bound > i32::MAX as u32 >> block {
                return Err(super::error::LENGTH);
            }
            // A dense table's row is a tile row of its own, and its columns lie in slot `j0`
            // from column `at`.
            let at = flags >> SELECT_ROWS_ASIDE_SHIFT;
            if dense && at + extent(cols)? > 32 {
                return Err(super::error::RANGE);
            }
            let (log, span) = if dense { (0, 1) } else { (5, cols) };
            let (rows, all) = (count << block, bound << block);
            let table = indexed_rows(rec, rows, [all, log], [j0, span], half != 0)?;
            // Every index is read, and checked, before any read is issued; each
            // is read again where it is used, which keeps the mover's image
            // free of a copy of them.
            // 32-bit arithmetic throughout: on this core a `u64` costs
            // instructions at every step.
            const DATA: u32 = TILE_DATA as u32;
            let word = |r: u32| idx_at + DATA + (r / 16 * 256 + r % 16) * 4;
            for r in 0..count {
                if index(word(r)) >= bound {
                    return Err(super::error::DOMAIN);
                }
            }
            if half != 0 && !dense && !blocks {
                return select_bf16_rows(
                    &table,
                    index,
                    [idx_at, count, j0, cols, stage_at, flags],
                    &mut |e| sink.entry(e),
                );
            }
            // Row `r`'s face-row of face column `h`: two reads a row a tile column (64 bytes, or a
            // BF16 table's 32), or two a block of rows, a piece of a face; each congruent to
            // `TILE_DATA` mod 64 in every slot, face column 1 a face past face column 0. A dense
            // table's row is one read, `cols` columns of 32 datums from its one slot to its block
            // row. One loop for all: the flags pick values, not code (the mover has little room).
            let (row_bytes, slot) = (64 >> half, table.slot_bytes());
            let face_row = |r: u32| DATA + (r / 16 * 32 + r % 16) * row_bytes;
            let (halves, len) = match dense {
                true => (1, cols * 2 * row_bytes),
                false => (2, row_bytes << block),
            };
            let mut port = 0;
            for r in 0..count {
                let v = index(word(r)) << block;
                let (i, from, to) = match dense {
                    true => (v, DATA + at * 2 * row_bytes, r * len),
                    false => (v / 32, face_row(v % 32), face_row(r << block)),
                };
                let mut row = table.cursor(i, j0)?;
                for j in 0..span {
                    let (ch, off) = row.next_with_slot(slot)?;
                    for half in 0..core::hint::black_box(halves) {
                        let at = half * 16 * row_bytes;
                        let to = stage_at + j * TILE_SLOT as u32 + to + at;
                        sink.entry([op::READ, ch, port, off + from + at, to, len, 0, 0])?;
                        port = if port + 1 == PORTS { 0 } else { port + 1 };
                    }
                }
            }
        }
        SCATTER_ROWS if WRITES => {
            let [_, idx_at, count, bound, j0, cols, stage_at, flags] = h;
            // Rows laid dense are `2^log` a slot, each one piece; in face order 32, in two halves.
            // One loop for both, as `SELECT_ROWS`.
            let dense = flags & SCATTER_ROWS_DENSE != 0;
            let mut known = SCATTER_ROWS_BF16 | SCATTER_ROWS_COLUMN | SCATTER_ROWS_RANGE;
            let mut log = 5;
            if dense {
                log = flags >> SCATTER_ROWS_DENSE_SHIFT;
                known |= SCATTER_ROWS_DENSE | 7 << SCATTER_ROWS_DENSE_SHIFT;
            }
            if flags & !known != 0 || (dense && log > 4) {
                return Err(super::error::RANGE);
            }
            let (first, mut end) = scattered_range(flags)?;
            // A BF16 tensor names its slots, and only a BF16 one does.
            let half = flags & SCATTER_ROWS_BF16;
            let x = indexed_rows(rec, count, [bound, log], [j0, cols], half != 0)?;
            // One write's bytes (a face-row's: 64 for FP32, 32 for BF16); a tile's slot in `X`.
            let mut halves = if dense { 1 } else { 2 };
            let (mut len, slot) = ((4096 >> half >> log) / halves, x.slot_bytes());
            // As `SELECT_ROWS`: every index checked before any write, each
            // read again where it is used, 32-bit arithmetic throughout.
            const DATA: u32 = TILE_DATA as u32;
            let word = |r: u32| idx_at + DATA + scattered_index(flags, r);
            for r in 0..count {
                if index(word(r)) >= bound {
                    return Err(super::error::DOMAIN);
                }
            }
            let mut port = 0;
            // A whole tile row: 32 consecutive indices from a multiple of 32, each written by
            // this record (a prefill chunk's keys or values into a position-major cache). The
            // staged tile is then the destination tile's data, row for row, so each tile column
            // is one write of it (row 0's, as long as a tile), decided here from the indices the card holds.
            if !dense && count == 32 && (first, end) == (0, 32) {
                let v0 = index(word(0));
                let mut r = 1;
                while r < 32 && index(word(r)) == v0 + r {
                    r += 1;
                }
                if r == 32 && v0 % 32 == 0 {
                    (end, halves, len) = (1, 1, x.data_bytes());
                }
            }
            let face_row = |r: u32| DATA + (r / 16 * 32 + r % 16) * len;
            for r in first..end.min(count) {
                let v = index(word(r));
                // A later index naming the same row is the one written.
                let mut later = r + 1;
                while later < count && index(word(later)) != v {
                    later += 1;
                }
                if later < count {
                    continue;
                }
                let (to, from, step) = match dense {
                    true => (DATA + v % (1 << log) * len, r * cols * len, len),
                    false => (face_row(v % 32), face_row(r), TILE_SLOT as u32),
                };
                let mut row = x.cursor(v >> log, j0)?;
                for j in 0..cols {
                    let (ch, off) = row.next_with_slot(slot)?;
                    for half in 0..core::hint::black_box(halves) {
                        let at = half * 16 * len;
                        let (to, from) = (off + to + at, stage_at + from + j * step + at);
                        sink.entry([op::WRITE, ch, port, to, from, len, 0, 0])?;
                        port = if port + 1 == PORTS { 0 } else { port + 1 };
                    }
                }
            }
        }
        POKE_RUN => {
            // RISCV B's, as `Mover::permits` has it: it is not a write, so NC does not
            // reach the mailbox words through a record either.
            if !READS {
                return Err(super::error::DIRECTION);
            }
            let count = h[2] as usize;
            if count == 0 || count > POKE_RUN_MAX {
                return Err(super::error::RANGE);
            }
            // The words past the run are zero, so a record cannot carry a value
            // the expansion never writes and the card's own loop would.
            for k in count..POKE_RUN_MAX {
                if poke_run_word(rec, k) != 0 {
                    return Err(super::error::OP);
                }
            }
            for k in 0..count {
                let at = h[1].checked_add(4 * k as u32).ok_or(super::error::RANGE)?;
                // Every word through `op::POKE`, which bounds it to one role's mailbox.
                sink.entry([op::POKE, at, poke_run_word(rec, k), 0, 0, 0, 0, 0])?;
            }
        }
        FILL_PAD => pad::<false>(rec, &mut |e| sink.entry(e))?,
        PAD_WRITE => pad::<true>(rec, &mut |e| sink.entry(e))?,
        _ => return Err(super::error::OP),
    }
    Ok(())
}
