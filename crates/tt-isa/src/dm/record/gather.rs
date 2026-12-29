//! [`GATHER`], one matmul block's operands, and [`GATHER_INDEXED`], the same for a weight block an index chooses.

use super::*;

/// One matmul block's operands, GDDR -> L1: `[GATHER, flags, a_at, b_at, i0,
/// rows, j0, cols]` + `A` + `B`. Row `i` of the block's `A` tiles, `K` tile
/// `kk`, goes to `a_at + (i * kt + kk) * TILE_SLOT`; `K` tile `kk` of its
/// column `j` of `B` to `b_at + (kk * cols + j) * TILE_SLOT`. `flags`: bit 0
/// `A` is read transposed, bit 1 `B`, bits 8..=21 `kt` ([`gather_kt`]), bits 22-24 `A`'s format
/// ([`gather_a_format`]), bit 25 [`GATHER_A_RESIDENT`], bit 26 [`GATHER_B_UNPACK_TRANSPOSE`], bit
/// 27 [`GATHER_PREFETCH`], bit 28 [`GATHER_STREAM`], bits 29-31 `B`'s format ([`gather_b_format`]).
/// Bit 2 [`GATHER_B_RESIDENT`] (once packed BF16, retired). A packed operand's tiles
/// are slots of its format in GDDR and L1 alike: `B`'s ([`gather_b_format`]) at
/// `b_at + (kk * cols + j) * slot`, `A`'s ([`gather_a_format`]) at `a_at + (i * kt + kk) * slot`.
/// Bits 3-7 ([`gather_rows`], F32 or BF16, `A` untransposed): `r`, 1..=16, the rows of
/// `A`'s last tile row of the block that the product uses, which is then read
/// as its datums up to row `r` of face 1 (one read a tile, `1024 + 64 r` bytes of F32 and
/// half that of BF16: face 0 whole, face 1's first `r` rows) instead of whole tiles. Its other
/// rows in L1 keep whatever they held, and face 0's rows past `r` hold `A`'s
/// padding; either reaches only the same rows of the output -- its padding,
/// then undefined. 0: whole tiles.
pub const GATHER: u32 = 0x10;
/// [`GATHER`]'s flag for a block whose `B` is already in its slots, [`GATHER_A_RESIDENT`]'s
/// mirror: only `A` is read, and `B`'s slots keep what they hold (a strip copied there from
/// another unit's L1 first, `tt_kernels::tile_op::reuse`). With [`GATHER_A_RESIDENT`] the record
/// reads nothing. Not with [`GATHER_PREFETCH`] or [`GATHER_STREAM`], whose reads are `B`'s.
/// Bit 2 was packed BF16 with its ragged lanes filled on the card, retired when any pair of edge
/// formats became one product (`docs/guide/matmul.md`).
pub const GATHER_B_RESIDENT: u32 = 1 << 2;
/// [`GATHER`]'s flag for a block whose `A` is already in its slots: the same
/// unit's previous gather of the op read the same `A` block to the same `a_at`,
/// and nothing since wrote there (a product's later rounds on a unit, under one
/// staging). Only `B` is read; `A`'s slots keep what they hold.
pub const GATHER_A_RESIDENT: u32 = 1 << 25;
/// [`GATHER`]'s flag for a transposed `B` (bit 1) whose tiles the kernel's unpacker transposes:
/// tile `(kk, j)` of `op(B)` is `B`'s tile `(j, kk)` read as it lies (`op::READ`, not
/// `op::READ_TRANSPOSED`), so the mover moves whole tiles and transposes nothing. Refused
/// without bit 1. With a packed `B` only for BF16, each tile read whole from its own slot
/// (roadmap W1: a tied table's head `last @ table^T`, a BF16 cache's `q k^T`).
pub const GATHER_B_UNPACK_TRANSPOSE: u32 = 1 << 26;
/// [`GATHER`]'s flag for a prefetch: RISCV B issues the record's reads on
/// [`crate::dm::TXN_PREFETCH`], not its own ID, so nothing but an [`super::op::WAIT`] with
/// [`crate::dm::WAIT_PREFETCH`] waits for them, and they stay in flight under the ops queued after
/// them on the unit. The reads are the record's as without it.
pub const GATHER_PREFETCH: u32 = 1 << 27;
/// [`GATHER`]'s flag for a weight stream: one of the many units of a product that streams its
/// weights reads its share. RISCV B issues the record's reads at [`crate::dm::STREAM_CAP`] in flight,
/// not its own cap: a low cap evens out the NoC's service between the units reading together
/// (`docs/guide/matmul.md`). The reads are the
/// record's as without it. Not with [`GATHER_PREFETCH`], whose reads have a cap of their own.
pub const GATHER_STREAM: u32 = 1 << 28;
/// [`GATHER`]'s bits 29-31: the format of a packed `B` beside an FP32 `A`, by code
/// ([`GATHER_FORMATS`]). Code 0 is an FP32 `B` in [`TILE_SLOT`]s. Any other code names a
/// weight stored in fewer bytes: `B`'s tiles are images of that format in GDDR slots of
/// [`crate::format::TileFormat::slot_bytes`], each read whole into an L1 slot of the same size
/// (`b_at + (kk * cols + j) * slot`: more tiles in a ring than an FP32 `B`'s,
/// `docs/guide/storage-formats.md`), where the kernel unpacks it in its own format
/// (`tt_kernels::matmul::SrcRoute::Tf32WithB`). A packed `B` is untransposed only (not bit 1),
/// but for BF16 transposed by the kernel ([`GATHER_B_UNPACK_TRANSPOSE`]); with every other flag, and in a [`PrefetchCursor`], as an FP32 `B` is. Its tensor's padding is
/// the writer's (zero for a stored weight): nothing is filled.
pub const GATHER_B_FORMAT_SHIFT: u32 = 29;
/// [`GATHER`]'s bits that hold `B`'s format code.
pub const GATHER_B_FORMAT_MASK: u32 = 0b111 << GATHER_B_FORMAT_SHIFT;
/// [`GATHER`]'s bits 22-24: the format of a packed `A`, by code ([`GATHER_FORMATS`]), as bits
/// 29-31 name `B`'s. Code 0 is an FP32 `A` in [`TILE_SLOT`]s. Any other code names an operand
/// stored in fewer bytes: `A`'s tiles are images of that format in GDDR slots of
/// [`crate::format::TileFormat::slot_bytes`], each read whole into an L1 slot of the same size
/// (`a_at + (i * kt + kk) * slot`), where the kernel unpacks it in its own format
/// (`docs/learnings/dataflow-compiler.md` §4: one product for every edge format). A packed `A` is
/// untransposed only (not bit 0), read as whole tiles (but BF16: [`gather_rows`]), and not with
/// packed BF16 (bit 2). Its tensor's padding is the writer's: nothing is filled.
pub const GATHER_A_FORMAT_SHIFT: u32 = 22;
/// [`GATHER`]'s bits that hold `A`'s format code.
pub const GATHER_A_FORMAT_MASK: u32 = 0b111 << GATHER_A_FORMAT_SHIFT;
/// The operand formats a [`GATHER`] names, by code, for `A` and `B` alike
/// (`docs/learnings/dataflow-compiler.md` §4: a format is an edge's, and its slot is its
/// descriptor's).
pub const GATHER_FORMATS: [crate::tile::L1Format; 5] = {
    use crate::tile::L1Format as F;
    [F::Fp32, F::Bf16, F::Bfp8, F::Bfp4, F::Bfp2]
};
/// [`GATHER_FORMATS`]' code of `format`, or `None` for a format a gather cannot read.
const fn gather_format_code(format: crate::tile::L1Format) -> Option<u32> {
    let mut code = 0;
    while code < GATHER_FORMATS.len() {
        if GATHER_FORMATS[code] as u32 == format as u32 {
            return Some(code as u32);
        }
        code += 1;
    }
    None
}
/// The format [`GATHER_FORMATS`] gives the code in `flags` under `mask` at `shift`, or a refusal
/// for a code no format has.
const fn gather_tile_format(
    flags: u32,
    mask: u32,
    shift: u32,
) -> Result<crate::format::TileFormat, u32> {
    let code = ((flags & mask) >> shift) as usize;
    if code >= GATHER_FORMATS.len() {
        return Err(super::error::RANGE);
    }
    Ok(crate::format::TileFormat::new(GATHER_FORMATS[code]))
}
/// [`GATHER`]'s flags for a `B` of `format`, or `None` for a format a gather cannot read.
pub const fn gather_b_format(format: crate::tile::L1Format) -> Option<u32> {
    match gather_format_code(format) {
        Some(code) => Some(code << GATHER_B_FORMAT_SHIFT),
        None => None,
    }
}
/// [`GATHER`]'s flags for an `A` of `format`, or `None` for a format a gather cannot read.
pub const fn gather_a_format(format: crate::tile::L1Format) -> Option<u32> {
    match gather_format_code(format) {
        Some(code) => Some(code << GATHER_A_FORMAT_SHIFT),
        None => None,
    }
}
/// The format of [`GATHER`]'s `B` under `flags`, or a refusal for a code no format has.
pub const fn gather_b_tile_format(flags: u32) -> Result<crate::format::TileFormat, u32> {
    gather_tile_format(flags, GATHER_B_FORMAT_MASK, GATHER_B_FORMAT_SHIFT)
}
/// The format of [`GATHER`]'s `A` under `flags`, or a refusal for a code no format has.
pub const fn gather_a_tile_format(flags: u32) -> Result<crate::format::TileFormat, u32> {
    gather_tile_format(flags, GATHER_A_FORMAT_MASK, GATHER_A_FORMAT_SHIFT)
}
/// Whether [`GATHER`]'s `B` is packed (any format but FP32).
pub const fn gather_b_packed(flags: u32) -> bool {
    flags & GATHER_B_FORMAT_MASK != 0
}
/// Whether [`GATHER`]'s `A` is packed (any format but FP32).
pub const fn gather_a_packed(flags: u32) -> bool {
    flags & GATHER_A_FORMAT_MASK != 0
}
/// Whether `flags` name a transposed packed `B` that a [`GATHER`] refuses: one is read only as
/// BF16, as it lies, for the kernel's unpacker to transpose ([`GATHER_B_UNPACK_TRANSPOSE`]; a BF16
/// face is moved to `SrcA` as is and transposed there as an FP32 one is, roadmap W1).
pub(super) const fn gather_b_transpose_refused(flags: u32) -> bool {
    gather_b_packed(flags)
        && flags & 2 != 0
        && (flags & GATHER_B_UNPACK_TRANSPOSE == 0 || flags & GATHER_B_FORMAT_MASK != GATHER_B_BF16)
}
/// [`GATHER`]'s flags for a `B` stored BF16 (a weight in half the bytes) beside an FP32 `A`:
/// [`gather_b_format`] of BF16, code 1.
pub const GATHER_B_BF16: u32 = 1 << GATHER_B_FORMAT_SHIFT;
const _: () = assert!(matches!(
    gather_b_format(crate::tile::L1Format::Bf16),
    Some(GATHER_B_BF16)
));
/// [`GATHER`]'s flag bits that are not `kt`.
const GATHER_FLAG_BITS: u32 = GATHER_A_RESIDENT
    | GATHER_B_UNPACK_TRANSPOSE
    | GATHER_PREFETCH
    | GATHER_STREAM
    | GATHER_B_FORMAT_MASK
    | GATHER_A_FORMAT_MASK
    | 0xff;

/// `B`'s slot under `flags`, in GDDR and L1 alike, and each read's length: its format's
/// ([`gather_b_tile_format`]), [`TILE_SLOT`] for an FP32 `B`.
pub(super) const fn gather_b_slot(flags: u32) -> Result<u64, u32> {
    match gather_b_tile_format(flags) {
        Ok(format) => Ok(format.slot_bytes()),
        Err(e) => Err(e),
    }
}

/// `A`'s slot under `flags`, as [`gather_b_slot`] is `B`'s; and a refusal for a packed `A` with
/// what only an FP32 `A` takes, a transposed read (bit 0), or only an FP32 or a BF16 one, thin
/// rows ([`gather_rows`]).
pub(super) const fn gather_a_slot(flags: u32) -> Result<u64, u32> {
    let thin = (flags >> GATHER_ROWS_SHIFT) & 0x1f != 0;
    match gather_a_tile_format(flags) {
        Ok(format) => {
            let slot = format.slot_bytes();
            if gather_a_packed(flags) && (flags & 1 != 0 || (thin && slot != BF16_TILE_SLOT)) {
                return Err(super::error::RANGE);
            }
            Ok(slot)
        }
        Err(e) => Err(e),
    }
}

/// The bytes of a tile's datums through row `r - 1` of face 1, in slots of `slot` bytes (FP32's
/// or BF16's: [`gather_a_slot`]).
pub(super) const fn thin_bytes(slot: u32, r: u32) -> u32 {
    let bytes = 1024 + 64 * r;
    if slot == TILE_SLOT as u32 {
        bytes
    } else {
        bytes / 2
    }
}

/// [`GATHER`]'s `kt`, from its flags: bits 8..=21, at most 16,383 tiles.
pub const fn gather_kt(flags: u32) -> u32 {
    (flags & !GATHER_FLAG_BITS) >> 8
}
/// Where [`GATHER`]'s `r` sits in its flags.
pub const GATHER_ROWS_SHIFT: u32 = 3;

/// [`GATHER`]'s flag bits for `A`'s last tile row read as its first `r` rows
/// (`0`: whole tiles).
pub const fn gather_rows(r: u32) -> u32 {
    r << GATHER_ROWS_SHIFT
}
/// One matmul block's operands with `B` moved by an index already in L1, GDDR -> L1: a
/// [`GATHER`]'s header, `A` and `B`, then `[idx_at, r, block, bound, mode, skip, 0, 0]`. The mover
/// reads `v`, index `r` (`0..32`) of the I32 tile at `idx_at` (the datum at `(0, r)`, as
/// [`SELECT_ROWS`] reads its indices), refuses `v >= bound` ([`super::error::DOMAIN`]) before any
/// read, and expands the [`GATHER`] with `B` moved by `v` blocks of `block` tiles:
///
/// - [`GATHER_INDEXED_COLUMNS`]: `B`'s first column `j0` becomes `v block + j0`. The record's columns
///   lie in one block (`j0 + cols <= block`), and the moved ones in `B` (`<= B`'s `ct`).
/// - [`GATHER_INDEXED_ROWS`]: `B`'s first tile (its reference's `first`) moves down `v block`
///   tile rows. The record's `K` tiles lie in one block (`first / ct + kt <= block`); with `B`
///   transposed, its columns do (`first / ct + j0 + cols <= block`): op(B)'s tile `(kk, j)` is
///   `B`'s `(j0 + j, kk)`.
///
/// A mixture-of-experts layer's routed products (`docs/guide/mixture-of-experts.md`): `[1, hidden] @
/// [hidden, experts ff]`'s column blocks, or `[experts ff, hidden]`'s row blocks, at the experts a
/// top-k on the card chose; and attention's keys and values at a block of positions the card
/// chose (a sliding layer's window, `docs/guide/attention.md`),
/// the keys `B` transposed by the unpacker. Everything else is the [`GATHER`]'s: its flags, checks,
/// reads and L1 slots. `B` is read from GDDR, and not by a prefetch (its reads are issued here,
/// after the index is read): [`GATHER_B_RESIDENT`] and [`GATHER_PREFETCH`] are
/// [`super::error::RANGE`], and so is bit 1 (`B` transposed) but with
/// [`GATHER_B_UNPACK_TRANSPOSE`] (its tiles read as they lie) in [`GATHER_INDEXED_ROWS`]. As [`SELECT_ROWS`], the host's [`expand`] reads the index as `0`, and
/// [`expand_reads`] reads it with the caller's reader.
///
/// **Skipped blocks** (word 5 of the sixth row, `skip`; 0: none, every index below `bound` read;
/// `docs/guide/mixture-of-experts.md`): an index at or past `skip` (`1..=bound`) names a block
/// that holds no work -- a grouped product's page of no tokens -- and the record reads **nothing**,
/// neither `A` nor `B` (the [`GATHER`] with [`GATHER_A_RESIDENT`] and [`GATHER_B_RESIDENT`],
/// [`GATHER_STREAM`] cleared), refusing nothing: the slots keep whatever they hold, and the
/// kernels that read them compute rows nobody reads. Its geometry is still checked as block 0's.
/// A `skip` past `bound` is [`super::error::RANGE`].
pub const GATHER_INDEXED: u32 = 0x1B;
/// [`GATHER_INDEXED`]'s mode: the index moves `B`'s columns.
pub const GATHER_INDEXED_COLUMNS: u32 = 0;
/// [`GATHER_INDEXED`]'s mode: the index moves `B`'s tile rows.
pub const GATHER_INDEXED_ROWS: u32 = 1;

/// [`GATHER_INDEXED`] as the [`GATHER`] its index makes (`index` reads an L1 word), or its
/// refusal before any read. [`expand`] and [`expand_reads`] resolve one so; [`expand_reads_into`]'s
/// caller resolves it first (the B mover, in its own copy of the record), so the expansion's code,
/// every model's gathers among it, is the same with or without it.
pub fn indexed_gather(
    rec: &[[u32; 8]],
    index: &mut impl FnMut(u32) -> u32,
) -> Result<[[u32; 8]; 5], u32> {
    if rec.len() != len(GATHER_INDEXED) || rec[0][0] != GATHER_INDEXED {
        return Err(super::error::OP);
    }
    let [idx_at, r, block, bound, mode, skip, w6, w7] = rec[5];
    if w6 | w7 != 0 || mode > GATHER_INDEXED_ROWS || r >= 32 {
        return Err(super::error::RANGE);
    }
    if block == 0 || block > MAX_EXTENT || bound == 0 || bound > MAX_EXTENT {
        return Err(super::error::LENGTH);
    }
    if skip > bound {
        return Err(super::error::RANGE);
    }
    let flags = rec[0][1];
    // A transposed `B` only as the unpacker transposes it (its tiles read as they lie) and moved by
    // rows: its tile rows are op(B)'s columns, `j0..j0 + cols` (attention's keys, a block of
    // positions at the offset the index names).
    let b_t = flags & 2 != 0;
    if flags & (GATHER_B_RESIDENT | GATHER_PREFETCH) != 0
        || b_t && (flags & GATHER_B_UNPACK_TRANSPOSE == 0 || mode != GATHER_INDEXED_ROWS)
    {
        return Err(super::error::RANGE);
    }
    let v = index(idx_at + TILE_DATA as u32 + (r / 16 * 256 + r % 16) * 4);
    // A skipped block: block 0's geometry checked below, then nothing read.
    let skipped = skip != 0 && v >= skip;
    if v >= bound && !skipped {
        return Err(super::error::DOMAIN);
    }
    let v = if skipped { 0 } else { v };
    // Both at most 2^16: the product fits.
    let shift = v * block;
    let mut g = [rec[0], rec[1], rec[2], rec[3], rec[4]];
    g[0][0] = GATHER;
    // `B`'s reference: `[n, channels, first, ct, ..]`, its words moved in place so the marks
    // a reader sets on it stay.
    let (first, ct) = (g[3][2], g[3][3]);
    if mode == GATHER_INDEXED_COLUMNS {
        let (j0, cols) = (g[0][6], g[0][7]);
        let moved = j0.checked_add(cols).filter(|&end| end <= block);
        if moved
            .and_then(|end| end.checked_add(shift))
            .is_none_or(|end| end > ct)
        {
            return Err(super::error::RANGE);
        }
        g[0][6] = j0 + shift;
    } else {
        let rows = if b_t {
            g[0][6].checked_add(g[0][7]).ok_or(super::error::RANGE)?
        } else {
            gather_kt(flags)
        };
        if ct == 0 || (first / ct).checked_add(rows).is_none_or(|end| end > block) {
            return Err(super::error::RANGE);
        }
        g[3][2] = shift
            .checked_mul(ct)
            .and_then(|s| s.checked_add(first))
            .ok_or(super::error::RANGE)?;
    }
    if skipped {
        // Nothing read: `A` and `B` both stand as their slots hold them.
        g[0][1] = (flags | GATHER_A_RESIDENT | GATHER_B_RESIDENT) & !GATHER_STREAM;
    }
    Ok(g)
}
