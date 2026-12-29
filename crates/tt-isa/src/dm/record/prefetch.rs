//! A gather's reads issued a few at a time, ahead of the op that uses them.

use super::by_column::{gather_span, BSpan};
use super::*;

/// A prefetch [`GATHER`]'s reads one at a time: a record with [`GATHER_PREFETCH`] and
/// [`GATHER_A_RESIDENT`] reads only `B`, tile by tile, and a mover can issue them while it would
/// otherwise wait (`docs/guide/matmul.md`, the prefetch pump). Its entries,
/// in order, are exactly what [`expand_reads`] gives the record, and it refuses what that
/// refuses, as soon as [`PrefetchCursor::new`] or the first [`PrefetchCursor::next`] would.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefetchCursor {
    b: TensorRef,
    b_at: u32,
    kt: u32,
    cols: u32,
    j0: u32,
    /// `B` read as it lies, transposed by the kernel ([`GATHER_B_UNPACK_TRANSPOSE`]).
    unpacked: bool,
    /// `B`'s slot in GDDR and L1, and each read's length ([`gather_b_format`]).
    slot: u32,
    /// A one-channel `B`, read in large pieces ([`BSpan`]), as [`expand_reads`] reads it.
    span: Option<BSpan>,
    next: u32,
}

impl PrefetchCursor {
    /// The cursor of `rec`, or `None` for a record that is not a resident-`A` prefetch
    /// [`GATHER`] (it expands as any record does). The checks are [`expand_reads`]'s, in its
    /// order, up to its first read of `B`.
    pub fn new(rec: &[[u32; 8]]) -> Result<Option<Self>, u32> {
        let h = rec[0];
        if h[0] != GATHER
            || h[1] & GATHER_PREFETCH == 0
            || h[1] & GATHER_A_RESIDENT == 0
            || rec.len() != len(GATHER)
        {
            return Ok(None);
        }
        let [_, flags, _, b_at, _, rows, j0, cols] = h;
        let (a_t, b_t, kt) = (flags & 1 != 0, flags & 2 != 0, extent(gather_kt(flags))?);
        if flags & GATHER_B_RESIDENT != 0 {
            return Err(super::error::RANGE);
        }
        let unpacked = flags & GATHER_B_UNPACK_TRANSPOSE != 0;
        if unpacked && !b_t {
            return Err(super::error::RANGE);
        }
        let slot = gather_b_slot(flags)? as u32;
        if gather_b_transpose_refused(flags) {
            return Err(super::error::RANGE);
        }
        gather_a_slot(flags)?;
        if (b_t && !unpacked) || flags & GATHER_STREAM != 0 {
            return Err(super::error::RANGE);
        }
        let (_, cols) = (extent(rows)?, extent(cols)?);
        let (_, b) = (tensor_any(rec, 1)?, tensor_any(rec, 3)?);
        if !slot_agrees(&b, slot as u64) {
            return Err(super::error::RANGE);
        }
        let span = gather_span(rec, &b, flags, b_at, kt, j0, cols, slot)?;
        let thin = (flags >> GATHER_ROWS_SHIFT) & 0x1f;
        if thin > 16 || (thin != 0 && a_t) {
            return Err(super::error::RANGE);
        }
        Ok(Some(PrefetchCursor {
            b,
            b_at,
            kt,
            cols,
            j0,
            unpacked,
            slot,
            span,
            next: 0,
        }))
    }

    /// Reads in all.
    fn reads(&self) -> u32 {
        match &self.span {
            Some(s) => s.count(),
            None => self.kt * self.cols,
        }
    }

    /// Reads not yet given.
    pub fn left(&self) -> u32 {
        self.reads() - self.next
    }
}

/// Each read in turn (a refusal where [`expand_reads`] would refuse), then `None`.
impl Iterator for PrefetchCursor {
    type Item = Result<[u32; 8], u32>;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.reads() {
            return None;
        }
        if let Some(span) = &self.span {
            let read = span.read_by_column(&self.b, self.next);
            self.next += 1;
            return Some(Ok(read));
        }
        let (kk, j) = (self.next / self.cols, self.next % self.cols);
        self.next += 1;
        let at = if self.unpacked {
            self.b.tile_in(self.j0 + j, kk, self.slot as u64)
        } else {
            self.b.tile_in(kk, self.j0 + j, self.slot as u64)
        };
        Some(at.map(|(ch, off)| {
            [
                super::op::READ,
                ch,
                (kk + self.j0 + j) % PORTS,
                off,
                self.b_at + (kk * self.cols + j) * self.slot,
                self.slot,
                0,
                0,
            ]
        }))
    }
}
