//! A [`GATHER`]'s operands laid, or taken into L1, by column: the reads that are not a plain walk of rows.

use super::*;

#[cfg(test)]
mod tests;

/// A [`GATHER`]'s `B` laid by column ([`TensorRef::col_tiles`]) and taken into L1 by column
/// ([`REF_L1_BY_COLUMN`]; `docs/guide/storage-formats.md`): run `r` is column
/// `ch + r` (`ch` the first column), on that column's channel of `B`'s reference, from its base
/// there plus `(column / n) * stride` (`stride` a column's bytes) and `off` (the record's first
/// row), into `l1 + r * bytes`. Each run is read in pieces of
/// [`crate::noc::niu::MAX_REQUEST_BYTES`] ([`BSpan::piece`]; one request each, so the in-flight caps
/// count what they did), the port rotating as a tile's would: the same bytes into the same slots
/// as a read a tile, in a few large reads (X10). A read ahead ([`GATHER_PREFETCH`]) too, under its
/// own cap. It rides in every read ahead ([`PrefetchCursor`]), so it is kept small.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BSpan {
    ch: u32,
    /// GDDR offset and L1 address of the first run's first byte.
    off: u64,
    l1: u32,
    /// Runs, each `bytes` long; GDDR advances `stride` from one run to the next, L1 `bytes`.
    runs: u32,
    bytes: u32,
    stride: u64,
    /// Pieces a run, and each piece's bytes (the last of a run may be shorter).
    pieces: u32,
    piece: u32,
}

impl BSpan {
    /// The piece of a record with `flags`: one request, for a stream and a read ahead alike.
    /// (A read ahead a slot a piece was measured too: its small ops were faster, its products
    /// slower by more.)
    fn piece(_flags: u32, _slot: u32) -> u32 {
        crate::noc::niu::MAX_REQUEST_BYTES
    }

    /// The span of a `B` laid by column ([`TensorRef::col_tiles`]) that its reader takes into L1
    /// by column ([`REF_L1_BY_COLUMN`]): column `j0 + j`'s rows `kt` long, one run each, at
    /// `b_at + j * kt * slot`. Refuses a block that leaves its grid's row or its columns' length,
    /// or whose last byte on any channel is past what an offset names.
    #[cold]
    #[inline(never)]
    fn of_columns(
        b: &TensorRef,
        b_at: u32,
        kt: u32,
        j0: u32,
        cols: u32,
        slot: u32,
        piece: u32,
    ) -> Result<Self, u32> {
        if b.n == 0 || b.col_tiles == 0 || piece == 0 {
            return Err(super::error::LAYOUT);
        }
        let (r0, c0) = (b.first / b.ct, b.first % b.ct + j0);
        let ends = |a: u32, n: u32| a.checked_add(n).ok_or(super::error::RANGE);
        if ends(c0, cols)? > b.ct || ends(r0, kt)? > b.col_tiles {
            return Err(super::error::RANGE);
        }
        let bytes = kt.checked_mul(slot).ok_or(super::error::RANGE)?;
        let (n, slot64) = (b.n as u32, slot as u64);
        let col_bytes = b.col_tiles as u64 * slot64;
        // Each channel's furthest byte is in its last column of the block.
        for k in 0..cols.min(n) {
            let c = c0 + cols - 1 - k;
            let end = b.base[(c % n) as usize] as u64
                + (c / n) as u64 * col_bytes
                + r0 as u64 * slot64
                + bytes as u64;
            if end > u32::MAX as u64 + 1 {
                return Err(super::error::RANGE);
            }
        }
        Ok(BSpan {
            ch: c0,
            off: r0 as u64 * slot64,
            l1: b_at,
            runs: cols,
            bytes,
            stride: col_bytes,
            pieces: bytes.div_ceil(piece),
            piece,
        })
    }

    /// Reads in all.
    pub(super) fn count(&self) -> u32 {
        self.runs * self.pieces
    }

    /// Read `n` of [`BSpan::count`], of `B` (`b`, its reference), by column: the runs' pieces in turn (piece 0 of each column, then piece 1,
    /// ...). A unit's columns sit on consecutive channels, and units whose runs start on the same
    /// channel would otherwise all read it at once (a two-channel hotspot at four columns a run,
    /// `docs/guide/matmul.md`). The same bytes to the same slots, in
    /// another order. Out of line, as [`walk_by_column`] is.
    #[cold]
    #[inline(never)]
    pub(super) fn read_by_column(&self, b: &TensorRef, n: u32) -> [u32; 8] {
        let (run, piece) = (n % self.runs, n / self.runs);
        let at = piece * self.piece;
        let (c, nb) = (self.ch + run, b.n as u32);
        let k = (c % nb) as usize;
        let column = b.base[k] as u64 + (c / nb) as u64 * self.stride;
        [
            op::READ,
            b.channels[k] as u32,
            n % PORTS,
            (column + self.off + at as u64) as u32,
            self.l1 + run * self.bytes + at,
            (self.bytes - at).min(self.piece),
            0,
            0,
        ]
    }
}

/// A [`GATHER`]'s `B` span, by its reference's marks: by column ([`BSpan::of_columns`]) where its
/// reader asks for that order, else none (a tile at a time, or resident: a resident `B`'s mark names
/// the order its slots hold). Refuses an order its `B` cannot take, a mark beside a layout it does
/// not describe, and a read ahead ([`GATHER_PREFETCH`]) of a `B` laid by column but read a tile
/// at a time: [`PrefetchCursor`] walks only interleaved tiles, so that its per-read code is the
/// interleaved code alone (the host reads such a record in place, `tile_op::ahead::split`).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn gather_span(
    rec: &[[u32; 8]],
    b: &TensorRef,
    flags: u32,
    b_at: u32,
    kt: u32,
    j0: u32,
    cols: u32,
    slot: u32,
) -> Result<Option<BSpan>, u32> {
    let (b_t, b_resident) = (flags & 2 != 0, flags & GATHER_B_RESIDENT != 0);
    if l1_by_column(rec, 1) || (b.col_tiles != 0 && laid_for_reader(rec, 3)) {
        return Err(super::error::LAYOUT);
    }
    if l1_by_column(rec, 3) {
        if b.col_tiles == 0 || b_t {
            return Err(super::error::LAYOUT);
        }
        // Resident, the mark names the order its slots already hold: nothing is read.
        if b_resident {
            return Ok(None);
        }
        let piece = BSpan::piece(flags, slot);
        return BSpan::of_columns(b, b_at, kt, j0, cols, slot, piece).map(Some);
    }
    if b.col_tiles != 0 && flags & GATHER_PREFETCH != 0 {
        return Err(super::error::LAYOUT);
    }
    Ok(None)
}

/// One operand of a [`GATHER`] with an operand laid by column, read a tile at a time as the
/// interleaved walk reads it. Laid by column ([`TensorRef::col_tiles`]), tile `(r, col)`, by tile
/// number as [`TensorRef::tile`] counts, is on channel `col % n` at slot `(col / n) * col_tiles +
/// r`; interleaved, where [`TensorRef::tile`] puts it (the other operand's walk): `outer`
/// rows of `inner` tiles, tile `(o, k)` op(X)'s `(r0 + o, c0 + k)` (`A`: `r0` is `i0`; `B`: `c0`
/// is `j0`), into `at + (o * inner + k) * slot` on port `(r0 + c0 + o + k) % PORTS`. Transposed,
/// it is `(c0 + k, r0 + o)` as it lies, moved by `transposed`'s op, whole; untransposed, the last
/// row's first `thin` rows alone where asked (an FP32 or BF16 `A`). A walk stays in its row
/// (or, transposed, its column).
struct ColumnWalk {
    r0: u32,
    c0: u32,
    outer: u32,
    inner: u32,
    at: u32,
    slot: u32,
    transposed: Option<u32>,
    thin: u32,
}

/// [`ColumnWalk`]'s reads of `x`, in a record [`gather_by_column`] took out of line, as every
/// by-column path is: [`TensorRef::tile`], [`Cursor`] and the [`GATHER`] arm stay the interleaved
/// code alone. The mover's per-tile loops are hot for every op, and a by-column branch in them, or
/// by-column code between their blocks, made every model 2-3% slower with no tensor laid by
/// column (`docs/learnings/silicon-operating-notes.md`). `emit` is a trait object, so the
/// mover's issue code is not copied in (the B image's room is `dm::IMAGE_MAX`). Each walk's first
/// tile takes one division; each next one a step (an interleaved operand down a column, which no
/// layout's product reads, [`TensorRef::tile_in`] each).
#[cold]
#[inline(never)]
fn walk_by_column(
    x: &TensorRef,
    w: &ColumnWalk,
    emit: &mut dyn FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    let (n, by_column) = (x.n as u32, x.col_tiles != 0);
    if n == 0 {
        return Err(super::error::RANGE);
    }
    let down = w.transposed.is_some();
    // An operand's own slot, read whole: down a column too, where only an FP32 one or a BF16 `B`
    // the kernel transposes ([`GATHER_B_UNPACK_TRANSPOSE`]) goes.
    let slot = w.slot;
    // A tile's slot is `(g * per + r) * slot` on channel `c`: by column, `g` its column group,
    // `per` a column's tiles and `r` its row; interleaved, `g` its slot (`per` 1, `r` 0). Each
    // next tile is a step, the channel carrying into `g`: down a column by column, a row; along
    // a row, a channel; interleaved down a column, `ct` tiles. One loop body for every walk (the
    // B image's room).
    let (dr, dc, dg) = match (by_column, down) {
        (true, true) => (1, 0, 0),
        (false, true) => (0, x.ct % n, x.ct / n),
        (_, false) => (0, 1, 0),
    };
    let per = if by_column { x.col_tiles } else { 1 };
    for o in 0..w.outer {
        let (i, j) = if down {
            (w.c0, w.r0 + o)
        } else {
            (w.r0 + o, w.c0)
        };
        let t = x.first + i * x.ct + j;
        let (mut r, mut c, mut g) = if by_column {
            let (r, col) = (t / x.ct, t % x.ct);
            let (rows, cols) = if down { (w.inner, 1) } else { (1, w.inner) };
            let past = |a: u32, k: u32, end: u32| a.checked_add(k).is_none_or(|e| e > end);
            if past(r, rows, x.col_tiles) || past(col, cols, x.ct) {
                return Err(super::error::RANGE);
            }
            (r, col % n, col / n)
        } else {
            (0, t % n, t / n)
        };
        // Each read: whole tiles, or (the last row of an `A`, where asked) face 0 whole and face
        // 1's first `thin` rows, as the interleaved walk reads.
        let thin = if o + 1 == w.outer && !down { w.thin } else { 0 };
        let (op, data, bytes) = match (w.transposed, thin) {
            (Some(op), _) => (op, 0, w.slot),
            (None, 0) => (op::READ, 0, w.slot),
            (None, thin) => (op::READ, TILE_DATA as u32, thin_bytes(w.slot, thin)),
        };
        for k in 0..w.inner {
            // `c < n <= 8` (`TensorRef::decode`), so the mask only spares a bounds check.
            let at = c as usize & 7;
            let off = (g.checked_mul(per))
                .and_then(|s| s.checked_add(r)?.checked_mul(slot))
                .and_then(|o| o.checked_add(x.base[at]))
                .ok_or(super::error::RANGE)?;
            let port = (w.r0 + w.c0 + o + k) % PORTS;
            let to = w.at + (o * w.inner + k) * w.slot;
            emit([
                op,
                x.channels[at] as u32,
                port,
                off + data,
                to + data,
                bytes,
                0,
                0,
            ])?;
            (r, c, g) = (r + dr, c + dc, g + dg);
            if c >= n {
                (c, g) = (c - n, g + 1);
            }
        }
    }
    Ok(())
}

/// A [`GATHER`] with an operand laid by column, or a mark of the L1 order (refused unless `B` is
/// laid by column and read by column), out of line: `B`'s marks checked before anything is read
/// ([`gather_span`]), then `A`'s reads and `B`'s, each operand in its own layout
/// ([`walk_by_column`]), or `B`'s span. The same reads the arm gives an interleaved record, at
/// each tile's place.
#[cold]
#[inline(never)]
pub(super) fn gather_by_column(
    rec: &[[u32; 8]],
    a: &TensorRef,
    b: &TensorRef,
    [a_slot, b_slot]: [u32; 2],
    emit: &mut dyn FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    // The header and the slots as its arm checked them.
    let [_, f, a_at, b_at, i0, rows, j0, cols] = rec[0];
    let (a_t, b_t, kt) = (f & 1 != 0, f & 2 != 0, gather_kt(f));
    let span = gather_span(rec, b, f, b_at, kt, j0, cols, b_slot)?;
    if f & GATHER_A_RESIDENT == 0 {
        let walk = ColumnWalk {
            r0: i0,
            c0: 0,
            outer: rows,
            inner: kt,
            at: a_at,
            slot: a_slot,
            transposed: a_t.then_some(op::READ_TRANSPOSED),
            thin: (f >> GATHER_ROWS_SHIFT) & 0x1f,
        };
        walk_by_column(a, &walk, emit)?;
    }
    if let Some(span) = span {
        for n in 0..span.count() {
            emit(span.read_by_column(b, n))?;
        }
        return Ok(());
    }
    if f & GATHER_B_RESIDENT != 0 {
        return Ok(());
    }
    // Unpacked, the kernel transposes the tile as it lies.
    let op = match f & GATHER_B_UNPACK_TRANSPOSE != 0 {
        true => op::READ,
        false => op::READ_TRANSPOSED,
    };
    let walk = ColumnWalk {
        r0: 0,
        c0: j0,
        outer: kt,
        inner: cols,
        at: b_at,
        slot: b_slot,
        transposed: b_t.then_some(op),
        thin: 0,
    };
    walk_by_column(b, &walk, emit)
}

/// A [`GATHER`]'s `B` span ([`gather_span`]) read beside an `A` its arm read in line, each piece
/// one request, by column. Out of line, so the arm's own code is the interleaved code with one
/// test between its loops.
#[cold]
#[inline(never)]
pub(super) fn gather_span_reads(
    span: &BSpan,
    b: &TensorRef,
    emit: &mut dyn FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    (0..span.count()).try_for_each(|n| emit(span.read_by_column(b, n)))
}
