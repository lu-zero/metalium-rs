//! BF16 and BFP8 tiles: chunks into `SrcA`, and BF16 through `Dst16b`.

use super::dst_tile::{gpr_settled, TILE_DATUMS, TILE_DST_ROWS};
use super::pack::{pack_config, pack_rows, DST_ROW_BYTES};
use super::unpack::{set_adc_x, tile_base_units, unpack_config, unpack_src_config, Unpacker};
use super::{config_program, flat_descriptor};
use tt_isa::backend::ConfigWords;
use tt_isa::cfg::generated::{alu, global, pack0, thcon};
use tt_isa::format::TileFormat;
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::tile::{L1Format, TileDescriptor, TileImage};

/// Datums of a BF16 tile each `SrcA` chunk of a widening carries: eight rows of sixteen, which
/// one `MOVA2D` moves (`bf16::expand`'s sequence, roadmap W1).
pub const BF16_CHUNK_DATUMS: u32 = 128;

/// Unpacker 0's configuration for the chunks of BF16 tiles into `SrcA` ([`unpack_src_chunk`]):
/// `bf16::expand`'s, the first chunk at `l1`, with the Matrix Unit's `Dst` FP32 and its zero
/// flags off (`MOVA2D` then writes every BF16 pattern widened, as the expand does). The thread
/// takes [`src_thread_config`].
pub fn bf16_chunk_config(words: &mut ConfigWords, l1: u64) {
    unpack_src_config(
        words,
        Unpacker::SrcA,
        flat_descriptor(BF16_CHUNK_DATUMS).with_in_data_format_raw(bf16_code()),
        l1,
        bf16_code(),
    );
    words.set(alu::ALU_ACC_CTRL_Fp32_enabled, 1).unwrap();
    words
        .set(alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 1)
        .unwrap();
}

/// [`bf16_chunk_config`] for whole BFP8 tiles, the first in the slot at `l1`: `SrcA` holds a tile's 64 rows, and
/// takes the datums in the format they have, as `bfp::expand` does.
pub fn bfp8_tile_config(words: &mut ConfigWords, l1: u64) {
    let code = L1Format::Bfp8.code().expect("BFP8's code is measured");
    unpack_src_config(
        words,
        Unpacker::SrcA,
        flat_descriptor(TILE_DATUMS).with_in_data_format_raw(code),
        TileFormat::BFP8.image_at(l1),
        code,
    );
    words.set(alu::ALU_ACC_CTRL_Fp32_enabled, 1).unwrap();
    words
        .set(alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 1)
        .unwrap();
}

/// Unpack `datums` of a packed tile image at `l1`: a chunk of a BF16 one ([`bf16_chunk_config`]) or a
/// whole BFP8 one ([`bfp8_tile_config`]); `l1` is the image's start ([`TileFormat::image_at`])
/// plus 256 bytes a chunk, the header stepped over as for a whole tile) into `SrcA`, handing the
/// bank to the Matrix Unit: `unpack` is the `UNPACR` [`tt_isa::matrix::Banks::unpack_a`] gave.
pub fn unpack_src_chunk(l1: u64, datums: u32, unpack: Instruction) -> Vec<Instruction> {
    use tt_isa::backend::{self, Before};
    let mut p = vec![backend::wait_for_unpacker0(Before::CONFIG).unwrap()];
    let mut words = ConfigWords::new();
    words
        .set(thcon::THCON_SEC0_REG3_Base_address, tile_base_units(l1))
        .unwrap();
    p.extend(config_program(&words));
    p.extend(src_chunk_tail(datums, unpack));
    p
}

/// [`unpack_src_chunk`] with the base from `cur_gpr` (in [`tile_base_units`]), after `adds` --
/// each `(result, right, left)`, `result = left + right` over GPRs, in order -- have set it: the
/// same words for every chunk and tile, as [`unpack_datums_to_dst_gpr`] steps a tile's base.
pub fn unpack_src_chunk_gpr(
    adds: &[(u32, u32, u32)],
    cur_gpr: u32,
    datums: u32,
    unpack: Instruction,
) -> Vec<Instruction> {
    use tt_isa::backend::{self, Before};
    let mut p = vec![backend::wait_for_unpacker0(Before::CONFIG).unwrap()];
    for &(result, right, left) in adds {
        p.push(encode::adddmareg(result, right, left).unwrap());
    }
    p.push(gpr_settled());
    p.push(backend::write_word(cur_gpr, thcon::THCON_SEC0_REG3_Base_address.addr32()).unwrap());
    p.extend(src_chunk_tail(datums, unpack));
    p
}

fn src_chunk_tail(datums: u32, unpack: Instruction) -> Vec<Instruction> {
    use tt_isa::backend;
    vec![
        backend::stallwait(
            backend::block::UNPACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap(),
        set_adc_x(Unpacker::SrcA, 0, datums - 1),
        unpack,
    ]
}

// ---- BF16 into `Dst` (`UnpackToDst`, D1) -----------------------------------
//
// `UNPACR_Regular.md`'s `FormatConversion`: with `UnpackToDst`, a BF16 input
// converted to BF16 is `DstEncodeBF16(DatumBits)` and goes to `Dst16b[Row][Col]`
// (`Dst32b` is only for FP32/TF32/INT32 outputs). ttsim refuses it (divergence
// row 31); silicon accepts it (`silicon_measure::m08_bf16_unpack_to_dst`), and
// `step114_bf16_unpack_to_dst` is the gate.

/// The `THCON_SEC*_REG*_*_data_format` code of BF16 (`L1Format::Bf16.code()`).
pub fn bf16_code() -> u32 {
    L1Format::Bf16.code().expect("BF16's code is measured")
}

/// A flat run of `datums` BF16 datums, as [`flat_descriptor`] is for FP32.
pub fn bf16_flat_descriptor(datums: u32) -> TileDescriptor {
    flat_descriptor(datums).with_in_data_format_raw(bf16_code())
}

/// A BF16 tile image of raw 16-bit patterns, header included, the way
/// [`staged_image`] stages FP32.
pub fn staged_bf16_image(descriptor: TileDescriptor, patterns: &[u16]) -> Vec<u8> {
    let image = TileImage::new(descriptor, L1Format::Bf16).unwrap();
    let mut staged = vec![0u8; image.total_bytes()];
    for (i, &p) in patterns.iter().enumerate() {
        let off = image.datum_bit_offset(i) / 8;
        staged[off..off + 2].copy_from_slice(&p.to_le_bytes());
    }
    staged
}

/// Unpacker 0 for BF16 in, BF16 out, to `Dst` ([`unpack_config`] with the output
/// format retargeted; `descriptor` must be a [`bf16_flat_descriptor`]).
///
/// The result is `Dst16b`: BF16 rows of sixteen, `Dst` row `OutAddr / 16 - 4`.
/// A [`unpack_datums_to_dst`] after it retargets base and row as for FP32. Only
/// the first eight of every sixteen `Dst16b` rows are visible through the
/// firmware's FP32 dump (the 32-bit view pairs row `r` with `r + 8`).
pub fn unpack_bf16_config(words: &mut ConfigWords, descriptor: TileDescriptor, l1_base: u64) {
    assert_eq!(
        descriptor.in_data_format_raw(),
        bf16_code(),
        "a BF16 descriptor"
    );
    unpack_config(words, descriptor, l1_base);
    words
        .set(thcon::THCON_SEC0_REG2_Out_data_format, bf16_code())
        .unwrap();
}

/// The packer reading `Dst16b` (BF16) and writing BF16 to `l1_dest`: [`pack_config`]
/// with the 16-bit read path -- `Read_32b_data` clear, a 32-byte `Dst` row stride,
/// BF16 both ways, and `Fp32_enabled` clear
/// (`Packers/InputAddressGenerator.md`; the gate is `step114_bf16_unpack_to_dst`).
pub fn pack_bf16_dst16_config(words: &mut ConfigWords, l1_dest: u64) {
    pack_config(words, l1_dest);
    words
        .set(thcon::THCON_SEC0_REG1_In_data_format, bf16_code())
        .unwrap()
        .set(thcon::THCON_SEC0_REG1_Out_data_format, bf16_code())
        .unwrap()
        .set(pack0::PCK_DEST_RD_CTRL_Read_32b_data, 0)
        .unwrap()
        .set(pack0::PCK0_ADDR_CTRL_XY_REG_0_Ystride, DST_ROW_BYTES / 2)
        .unwrap()
        .set(alu::ALU_ACC_CTRL_Fp32_enabled, 0)
        .unwrap();
}

/// [`pack_tile_from_dst`] for BF16 in `Dst16b`: `Dst` rows `row..row + 64` to
/// `l1_dest` as 1024 BF16 datums, no header.
pub fn pack_bf16_tile_from_dst16(l1_dest: u64, row: u32) -> Vec<Instruction> {
    use tt_isa::backend::{self, Before};
    let mut p = vec![backend::wait_for_packer(Before::CONFIG).unwrap()];
    let mut words = ConfigWords::new();
    pack_bf16_dst16_config(&mut words, l1_dest);
    words
        .set(global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset, row)
        .unwrap();
    p.extend(config_program(&words));
    p.push(
        backend::stallwait(
            backend::block::PACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap(),
    );
    p.extend(pack_rows(TILE_DST_ROWS));
    p
}
