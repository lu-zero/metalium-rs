//! Rows out of `Dst`: face order from a tileized block, and untilize.

use super::dst_tile::{pack_out_code, TILE_DATUMS, TILE_DST_ROWS};
use super::pack::{pack_config, set_adc_x_pack, DST_ROW_BYTES};
use super::{config_program, state_id};
use tt_isa::backend::{ConfigWords, ThreadConfigEntry};
use tt_isa::cfg::generated::{global, pack0, thcon, thread};
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::tile::L1Format;

// ---- rows out of `Dst`: face order from a tileized block, and untilize (row layout) ----
//
// `docs/guide/storage-formats.md`; the gate is `step369_pack_rows`. Both builders read `Dst`
// through `PACR.md`'s read interfaces -- interface `i` reads `Dst` row `(StartRow & ~3) | i`,
// the enabled ones appended to L1 in increasing order -- and both keep `StartRow` a multiple
// of four, so the page's mask-relative-to-`StartRow` wording and its `(StartRow & ~3) | i`
// formula select the same rows, and its `UndefinedBehavior` check
// (`ReadIntfMask << (StartRow & 3) > 0b1111`) never fires.
//
// `StartRow` is the input address generator's (`Packers/InputAddressGenerator.md`): ADC
// channel 0's `Y * PCK0_ADDR_CTRL_XY_REG_0_Ystride + Z * PCK0_ADDR_CTRL_ZW_REG_0_Zstride`
// bytes over four-byte datums, plus `DEST_TARGET_REG_CFG_PACK_SEC0_Offset` rows. The L1
// address is the output address generator's (`Packers/OutputAddressGenerator.md`, its
// Blackhole branch): `L1_Dest_addr + 1 + (Y * PCK0_ADDR_CTRL_XY_REG_1_Ystride + Z *
// PCK0_ADDR_CTRL_ZW_REG_1_Zstride) >> 4` from ADC channel 1, strides in bytes and 16 B
// aligned, taken only by the first `PACR` after a `Last` (or `Flush`); every other `PACR`
// appends. Each `PACR`'s `AddrMod` names one of four `ADDR_MOD_PACK_SEC*` entries, which
// step both channels' Y and Z for the next `PACR`: a four-bit Y increment, a one-bit Z
// increment, and clears (`ADCs.md`). Everything from the Wormhole `Packers/` tree is
// UNVERIFIED on Blackhole until step369's silicon arms have run.

/// Rows of 32-bit `Dst` (`Dst.md`: `Dst32b` is 512 rows of 16 datums): eight FP32 tiles.
pub const DST32_ROWS: u32 = 512;
/// Most tiles one [`pack_face_order_from_row_major`] or [`pack_rows_untilized`] call packs:
/// the FP32 tiles `Dst32b` holds, and what `SETADCZW`'s three-bit `Z1Val` can name
/// (tiles 0..=7).
pub const PACK_CHUNK_MAX_TILES: u32 = 8;
/// Bytes of one FP32 tile row laid out row-major: 32 datums.
pub const TILE_ROW_BYTES: u32 = 32 * 4;
/// Bytes of one FP32 tile packed in face order, no header.
pub const TILE_BYTES: u32 = TILE_DATUMS * 4;
/// The largest output stride the packer's channel-1 stride fields
/// (`PCK0_ADDR_CTRL_XY_REG_1_Ystride`, `PCK0_ADDR_CTRL_ZW_REG_1_Zstride`, 16 bits of bytes)
/// hold that is 16 B aligned, as the Blackhole output address generator requires: 65,520.
pub const MAX_PACK_OUT_STRIDE_BYTES: u32 = pack0::PCK0_ADDR_CTRL_XY_REG_1_Ystride.max_value() & !15;
const _: () = assert!(MAX_PACK_OUT_STRIDE_BYTES == 65_520);
const _: () =
    assert!(pack0::PCK0_ADDR_CTRL_ZW_REG_1_Zstride.max_value() & !15 == MAX_PACK_OUT_STRIDE_BYTES);

/// Why a row pack was refused, before any configuration word was written.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PackRowsError {
    /// The first output byte must be 16-byte aligned and at least 16 bytes into L1
    /// ([`pack_config`] names it one 16-byte unit low).
    NotAligned { l1: u64 },
    /// An output stride (row pitch or tile stride): a multiple of 16 bytes, non-zero, at
    /// most [`MAX_PACK_OUT_STRIDE_BYTES`].
    Stride { bytes: u32 },
    /// The stride is shorter than what it separates (a row of the chunk's tiles, or a
    /// face-order tile), so the output would overlap itself.
    Overlap { stride: u32, needs: u32 },
    /// The `Dst` rows: the first a multiple of four (so `StartRow` stays group-aligned),
    /// 1..=[`PACK_CHUNK_MAX_TILES`] tiles, all within [`DST32_ROWS`].
    Dst { row: u32, tiles: u32 },
    /// The output runs past the end of L1.
    BeyondL1 { end: u64 },
}

fn pack_out_stride(bytes: u32) -> Result<(), PackRowsError> {
    if bytes == 0 || bytes % 16 != 0 || bytes > MAX_PACK_OUT_STRIDE_BYTES {
        return Err(PackRowsError::Stride { bytes });
    }
    Ok(())
}

fn pack_dst_rows(row: u32, tiles: u32) -> Result<(), PackRowsError> {
    if tiles == 0
        || tiles > PACK_CHUNK_MAX_TILES
        || row % 4 != 0
        || row + TILE_DST_ROWS * tiles > DST32_ROWS
    {
        return Err(PackRowsError::Dst { row, tiles });
    }
    Ok(())
}

fn pack_out_span(l1: u64, bytes: u64) -> Result<(), PackRowsError> {
    if l1 < 16 || l1 % 16 != 0 {
        return Err(PackRowsError::NotAligned { l1 });
    }
    let end = l1 + bytes;
    if end > tt_isa::tensix::L1_SIZE {
        return Err(PackRowsError::BeyondL1 { end });
    }
    Ok(())
}

/// The four pack address modifiers' increments and clears; every other field of an
/// entry (the CR forms, `YdstClear`, `ZdstClear`) zero.
#[derive(Copy, Clone, Default)]
struct PackAddrMod {
    ysrc_incr: u16,
    ysrc_clear: bool,
    zsrc_incr: bool,
    zsrc_clear: bool,
    ydst_incr: u16,
    zdst_incr: bool,
}

/// `SETC16` of pack address modifier `entry` (0..4), the whole entry written.
fn pack_addr_mod(entry: usize, m: PackAddrMod) -> Instruction {
    use thread::*;
    let [ysrc_incr, ysrc_clear, zsrc_incr, zsrc_clear, ydst_incr, zdst_incr] = [
        [
            ADDR_MOD_PACK_SEC0_YsrcIncr,
            ADDR_MOD_PACK_SEC0_YsrcClear,
            ADDR_MOD_PACK_SEC0_ZsrcIncr,
            ADDR_MOD_PACK_SEC0_ZsrcClear,
            ADDR_MOD_PACK_SEC0_YdstIncr,
            ADDR_MOD_PACK_SEC0_ZdstIncr,
        ],
        [
            ADDR_MOD_PACK_SEC1_YsrcIncr,
            ADDR_MOD_PACK_SEC1_YsrcClear,
            ADDR_MOD_PACK_SEC1_ZsrcIncr,
            ADDR_MOD_PACK_SEC1_ZsrcClear,
            ADDR_MOD_PACK_SEC1_YdstIncr,
            ADDR_MOD_PACK_SEC1_ZdstIncr,
        ],
        [
            ADDR_MOD_PACK_SEC2_YsrcIncr,
            ADDR_MOD_PACK_SEC2_YsrcClear,
            ADDR_MOD_PACK_SEC2_ZsrcIncr,
            ADDR_MOD_PACK_SEC2_ZsrcClear,
            ADDR_MOD_PACK_SEC2_YdstIncr,
            ADDR_MOD_PACK_SEC2_ZdstIncr,
        ],
        [
            ADDR_MOD_PACK_SEC3_YsrcIncr,
            ADDR_MOD_PACK_SEC3_YsrcClear,
            ADDR_MOD_PACK_SEC3_ZsrcIncr,
            ADDR_MOD_PACK_SEC3_ZsrcClear,
            ADDR_MOD_PACK_SEC3_YdstIncr,
            ADDR_MOD_PACK_SEC3_ZdstIncr,
        ],
    ][entry];
    ThreadConfigEntry::zeroed(ysrc_incr.addr32())
        .set(ysrc_incr, m.ysrc_incr)
        .unwrap()
        .set(ysrc_clear, u16::from(m.ysrc_clear))
        .unwrap()
        .set(zsrc_incr, u16::from(m.zsrc_incr))
        .unwrap()
        .set(zsrc_clear, u16::from(m.zsrc_clear))
        .unwrap()
        .set(ydst_incr, m.ydst_incr)
        .unwrap()
        .set(zdst_incr, u16::from(m.zdst_incr))
        .unwrap()
        .encode()
        .unwrap()
}

/// Both packer ADC channels' X range for whole 16-datum rows, and Y, Z and W of both
/// channels back to zero (`SETADCXX`, `SETADCXY`, `SETADCZW`; each sets the `_Cr` copy too).
fn pack_adcs_from_zero() -> [Instruction; 3] {
    [
        set_adc_x_pack(0, 15),
        encode::Setadcxy::ZERO.pk(1).y0(1).y1(1).encode().unwrap(),
        encode::Setadczw::ZERO
            .pk(1)
            .z0(1)
            .w0(1)
            .z1(1)
            .w1(1)
            .encode()
            .unwrap(),
    ]
}

/// A packer program around `body`: the previous pack drained, `words` written, the write
/// landed before `body`'s first `PACR` ([`pack_tile_from_dst`]'s shape).
pub fn pack_with_config(words: &ConfigWords, body: &[Instruction]) -> Vec<Instruction> {
    use tt_isa::backend::{self, Before};
    let mut p = vec![backend::wait_for_packer(Before::CONFIG).unwrap()];
    p.extend(config_program(words));
    p.push(
        backend::stallwait(
            backend::block::PACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap(),
    );
    p.extend_from_slice(body);
    p
}

/// The packer configured for [`pack_face_order_body`]: `tiles` row-major FP32 blocks in
/// `Dst` from row `dst_row` (as `unpack_tileize_block_to_dst` lays them: block row `r` in
/// `Dst` rows `2r`, `2r + 1`), packed in face order to `l1_dest`, tile `k` at
/// `l1_dest + k * tile_stride_bytes` (header-free, 4,096 B each).
///
/// [`pack_config`] with: `PCK0_ADDR_CTRL_ZW_REG_0_Zstride` 32 `Dst` rows (2,048 B), so
/// input Z selects the block's top or bottom half and steps a tile every two;
/// `PCK0_ADDR_CTRL_XY_REG_1_Ystride` the tile stride, so output Y steps a tile (Y, not Z:
/// ttsim refuses a non-zero output Z, `tensix_pacr: ch1_z=1`); the `Dst`
/// offset; and `pack_reads_per_xy_plane` 2, the interfaces each `PACR` enables
/// (`PACR.md`'s `TilePosition`). Every check runs before `words` is touched.
pub fn pack_face_order_config(
    words: &mut ConfigWords,
    l1_dest: u64,
    dst_row: u32,
    tiles: u32,
    tile_stride_bytes: u32,
) -> Result<(), PackRowsError> {
    pack_face_order_config_as(
        words,
        l1_dest,
        dst_row,
        tiles,
        tile_stride_bytes,
        L1Format::Fp32,
    )
}

/// [`pack_face_order_config`] writing tiles of `out`: FP32, or BF16 (2,048 B each, the high half of
/// each `Dst` datum, which the caller has made exact: BF16 datums widened by `MOVA2D` are). ttsim
/// refuses the BF16 pack (`PACR` mode 0x105).
pub fn pack_face_order_config_as(
    words: &mut ConfigWords,
    l1_dest: u64,
    dst_row: u32,
    tiles: u32,
    tile_stride_bytes: u32,
    out: L1Format,
) -> Result<(), PackRowsError> {
    pack_dst_rows(dst_row, tiles)?;
    pack_out_stride(tile_stride_bytes)?;
    let bytes = match out {
        L1Format::Bf16 => TILE_BYTES / 2,
        _ => TILE_BYTES,
    };
    if tile_stride_bytes < bytes {
        return Err(PackRowsError::Overlap {
            stride: tile_stride_bytes,
            needs: bytes,
        });
    }
    pack_out_span(
        l1_dest,
        u64::from(tiles - 1) * u64::from(tile_stride_bytes) + u64::from(bytes),
    )?;
    pack_config(words, l1_dest);
    words
        .set(thcon::THCON_SEC0_REG1_Out_data_format, pack_out_code(out))
        .unwrap()
        .set(global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset, dst_row)
        .unwrap()
        .set(pack0::PCK0_ADDR_CTRL_ZW_REG_0_Zstride, 32 * DST_ROW_BYTES)
        .unwrap()
        .set(pack0::PCK0_ADDR_CTRL_XY_REG_1_Ystride, tile_stride_bytes)
        .unwrap()
        .set(pack0::PACK_COUNTERS_SEC0_pack_reads_per_xy_plane, 2)
        .unwrap();
    Ok(())
}

/// The `PACR`s of [`pack_face_order_from_row_major`], after [`pack_face_order_config`]:
/// 32 a tile, each reading two `Dst` rows of one aligned group of four.
///
/// In a row-major block (tileize), face 0 (tile rows 0-15, columns 0-15) is `Dst` rows
/// 0, 2, ..., 30; face 1 rows 1, 3, ..., 31; faces 2 and 3 the same from row 32. So face
/// `f` is eight `PACR`s at `StartRow` 0, 4, ..., 28 (plus 32 for faces 2 and 3) with
/// `ReadIntfSel` `0b0101` (even faces) or `0b1010` (odd), reading rows `StartRow + 0, + 2`
/// or `+ 1, + 3`, appended contiguously: a face-order tile. The address modifiers:
/// 0 steps input Y by four rows; 1 clears it (the next face of the same half); 2 clears
/// it and steps input Z (the bottom half, or the next tile's top); 3 also steps output Y
/// (the tile's last `PACR`, which carries `Last`, so the next tile starts at the next
/// tile stride).
pub fn pack_face_order_body(tiles: u32) -> Vec<Instruction> {
    assert!(
        (1..=PACK_CHUNK_MAX_TILES).contains(&tiles),
        "1..=8 tiles a chunk"
    );
    let step = PackAddrMod {
        ysrc_incr: 4,
        ..Default::default()
    };
    let next_face = PackAddrMod {
        ysrc_clear: true,
        ..Default::default()
    };
    let next_half = PackAddrMod {
        ysrc_clear: true,
        zsrc_incr: true,
        ..Default::default()
    };
    let next_tile = PackAddrMod {
        ydst_incr: 1,
        ..next_half
    };
    let mut p = vec![
        state_id(),
        pack_addr_mod(0, step),
        pack_addr_mod(1, next_face),
        pack_addr_mod(2, next_half),
        pack_addr_mod(3, next_tile),
    ];
    p.extend(pack_adcs_from_zero());
    for _ in 0..tiles {
        for face in 0..4u32 {
            let mask = if face % 2 == 0 { 0b0101 } else { 0b1010 };
            for group in 0..8u32 {
                let addr_mod = match (group, face) {
                    (0..=6, _) => 0,
                    (_, 0 | 2) => 1,
                    (_, 1) => 2,
                    _ => 3,
                };
                p.push(
                    encode::Pacr::ZERO
                        .read_intf_sel(mask)
                        .addr_mod(addr_mod)
                        .last(u32::from(face == 3 && group == 7))
                        .encode()
                        .unwrap(),
                );
            }
        }
    }
    p
}

/// Pack `tiles` row-major FP32 blocks from `Dst` row `dst_row` on (tileize's layout, 64
/// rows each) to `l1_dest` in **face order**, tile `k` at `l1_dest + k * tile_stride_bytes`:
/// the face-order tile a product or a tile writer wants, from the row-major block an
/// unpack tileize leaves (`step367`). [`pack_face_order_config`] and
/// [`pack_face_order_body`], after whatever pack came before.
pub fn pack_face_order_from_row_major(
    l1_dest: u64,
    dst_row: u32,
    tiles: u32,
    tile_stride_bytes: u32,
) -> Result<Vec<Instruction>, PackRowsError> {
    let mut words = ConfigWords::new();
    pack_face_order_config(&mut words, l1_dest, dst_row, tiles, tile_stride_bytes)?;
    Ok(pack_with_config(&words, &pack_face_order_body(tiles)))
}

/// The packer configured for [`pack_rows_untilized_body`]: `tiles` face-order FP32 tiles
/// in `Dst` from row `dst_row` (a plain tile unpack's layout: face `f` row `i` in `Dst` row
/// `16 f + i`), written to L1 as the rows of one row-major matrix whose row 0 begins at
/// `l1_first_row`, rows `row_pitch_bytes` apart, tile `k` in columns `32 k..32 k + 32`.
///
/// [`pack_config`] with: input `Ystride` four `Dst` rows (256 B) and `Zstride` sixteen
/// (1,024 B), so `StartRow = 4 Y + 16 Z`, Y walking groups of four and Z one face to the
/// right; output `PCK0_ADDR_CTRL_XY_REG_1_Ystride` the pitch, so output Y counts matrix
/// rows, and `PCK0_ADDR_CTRL_ZW_REG_1_Zstride` 128 B, so output Z counts tiles across; the
/// `Dst` offset; and `pack_reads_per_xy_plane` 1, the interfaces each `PACR` enables. The
/// pitch is checked (a multiple of 16 B, non-zero, at most 65,520, and at least a row of
/// the chunk, `128 * tiles`), as are the `Dst` rows and the output's extent, before `words`
/// is touched.
pub fn pack_rows_untilized_config(
    words: &mut ConfigWords,
    l1_first_row: u64,
    row_pitch_bytes: u32,
    dst_row: u32,
    tiles: u32,
) -> Result<(), PackRowsError> {
    pack_dst_rows(dst_row, tiles)?;
    pack_out_stride(row_pitch_bytes)?;
    if row_pitch_bytes < TILE_ROW_BYTES * tiles {
        return Err(PackRowsError::Overlap {
            stride: row_pitch_bytes,
            needs: TILE_ROW_BYTES * tiles,
        });
    }
    pack_out_span(
        l1_first_row,
        31 * u64::from(row_pitch_bytes) + u64::from(TILE_ROW_BYTES * tiles),
    )?;
    pack_config(words, l1_first_row);
    words
        .set(global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset, dst_row)
        .unwrap()
        .set(pack0::PCK0_ADDR_CTRL_XY_REG_0_Ystride, 4 * DST_ROW_BYTES)
        .unwrap()
        .set(pack0::PCK0_ADDR_CTRL_ZW_REG_0_Zstride, 16 * DST_ROW_BYTES)
        .unwrap()
        .set(pack0::PCK0_ADDR_CTRL_XY_REG_1_Ystride, row_pitch_bytes)
        .unwrap()
        .set(pack0::PCK0_ADDR_CTRL_ZW_REG_1_Zstride, TILE_ROW_BYTES)
        .unwrap()
        .set(pack0::PACK_COUNTERS_SEC0_pack_reads_per_xy_plane, 1)
        .unwrap();
    Ok(())
}

/// The `PACR`s of [`pack_rows_untilized`], after [`pack_rows_untilized_config`]: two a
/// tile row, 64 a tile.
///
/// Tile row `r` is face row `r % 16` of faces `2 (r / 16)` and `2 (r / 16) + 1`: `Dst` rows
/// `a = r + 16 (r / 16)` and `a + 16`. Each is one single-interface `PACR` at `StartRow =
/// a & ~3` with `ReadIntfSel` `1 << (r % 4)`, the second appended to the first (no `Last`
/// between) and carrying `Last`, so the next row takes a fresh output address. The
/// address modifiers: 0 (after the left half) steps input Z to the right face; 1 clears
/// input Z and steps output Y a row; 2 also steps input Y a group of four (rows 3, 7, 11,
/// 19, ...); 3 instead steps input Y by five groups (rows 15 and 31: from group 3 to group 8,
/// `Dst` row 32 -- the bottom faces, or the next tile).
///
/// Between tiles the output channel moves to the next tile's columns: the previous
/// tile's `PACR`s drain first (the Miscellaneous Unit is held behind the packer: counter
/// mutation follows retirement, not issue, as `adc_copy` does for the unpacker), then
/// `SETADCXY` sets output Y back to row 0 and `SETADCZW` output Z to the tile's index.
/// Input Y carries on (tile `k` starts at `Dst` row `64 k`).
pub fn pack_rows_untilized_body(tiles: u32) -> Vec<Instruction> {
    use tt_isa::backend::{self, Before};
    assert!(
        (1..=PACK_CHUNK_MAX_TILES).contains(&tiles),
        "1..=8 tiles a chunk"
    );
    let right_face = PackAddrMod {
        zsrc_incr: true,
        ..Default::default()
    };
    let next_row = PackAddrMod {
        zsrc_clear: true,
        ydst_incr: 1,
        ..Default::default()
    };
    let next_group = PackAddrMod {
        ysrc_incr: 1,
        ..next_row
    };
    let next_half = PackAddrMod {
        ysrc_incr: 5,
        ..next_row
    };
    let mut p = vec![
        state_id(),
        pack_addr_mod(0, right_face),
        pack_addr_mod(1, next_row),
        pack_addr_mod(2, next_group),
        pack_addr_mod(3, next_half),
    ];
    p.extend(pack_adcs_from_zero());
    for tile in 0..tiles {
        if tile > 0 {
            p.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
            p.push(
                encode::Setadcxy::ZERO
                    .pk(1)
                    .y1(1)
                    .y1_val(0)
                    .encode()
                    .unwrap(),
            );
            p.push(
                encode::Setadczw::ZERO
                    .pk(1)
                    .z1(1)
                    .z1_val(tile)
                    .encode()
                    .unwrap(),
            );
        }
        for r in 0..32u32 {
            let mask = 1 << (r % 4);
            let addr_mod = if r % 16 == 15 {
                3
            } else if r % 4 == 3 {
                2
            } else {
                1
            };
            p.push(
                encode::Pacr::ZERO
                    .read_intf_sel(mask)
                    .addr_mod(0)
                    .encode()
                    .unwrap(),
            );
            p.push(
                encode::Pacr::ZERO
                    .read_intf_sel(mask)
                    .addr_mod(addr_mod)
                    .last(1)
                    .encode()
                    .unwrap(),
            );
        }
    }
    p
}

/// **Packer untilize**: pack `tiles` face-order FP32 tiles from `Dst` row `dst_row` on to
/// L1 as the 32 rows of a row-major `[32, 32 * tiles]` block, row `r` at `l1_first_row + r *
/// row_pitch_bytes`, after whatever pack came before. The rows a product's writer wants
/// (`docs/guide/storage-formats.md`: rows out of a product). [`pack_rows_untilized_config`]
/// and [`pack_rows_untilized_body`].
pub fn pack_rows_untilized(
    l1_first_row: u64,
    row_pitch_bytes: u32,
    dst_row: u32,
    tiles: u32,
) -> Result<Vec<Instruction>, PackRowsError> {
    let mut words = ConfigWords::new();
    pack_rows_untilized_config(&mut words, l1_first_row, row_pitch_bytes, dst_row, tiles)?;
    Ok(pack_with_config(&words, &pack_rows_untilized_body(tiles)))
}
