//! The unpackers' configuration and `UNPACR`s: a flat FP32 run into `Dst`, `SrcA` or `SrcB`.

use super::DST_BASE;
use tt_isa::backend::{ConfigWords, ThreadConfigEntry};
use tt_isa::cfg::generated::{thcon, thread, unpack1};
use tt_isa::format::TileFormat;
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::tile::{L1Format, TileDescriptor, TileImage};

pub fn thread_config() -> Vec<Instruction> {
    vec![
        // `SETC16.md`: after coming out of reset this must be executed for some
        // value before anything else relies on the configuration bank.
        ThreadConfigEntry::zeroed(thread::CFG_STATE_ID_StateID.addr32())
            .set(thread::CFG_STATE_ID_StateID, 0)
            .unwrap()
            .encode()
            .unwrap(),
        // `UnpackToDst` with this set is `UndefinedBehavior` (`UNPACR_Regular.md`).
        ThreadConfigEntry::zeroed(thread::SRCA_SET_SetOvrdWithAddr.addr32())
            .set(thread::SRCA_SET_SetOvrdWithAddr, 0)
            .unwrap()
            .encode()
            .unwrap(),
        ThreadConfigEntry::zeroed(thread::UNPACK_MISC_CFG_CfgContextOffset_0.addr32())
            .set(thread::UNPACK_MISC_CFG_CfgContextOffset_0, 0)
            .unwrap()
            .encode()
            .unwrap(),
    ]
}

/// `REG3_Base_address` for a tile image staged at `l1_base`.
///
/// `InAddr = (Base_address + 1 + DigestSize) * 16` (`UNPACR_Regular.md:125-128`):
/// the `+ 1` is the unpacker stepping over the tile header, so `Base_address`
/// names the *start of the image, header included* -- which is where
/// [`TileImage`] puts the header. This was once `l1_base / 16 - 1`, subtracting
/// the header a second time: the unpacker then read the header's 16 zero bytes
/// as the first datums and dropped as many from the end. That is the whole of
/// what divergence rows 30 and 35 recorded as a "hidden output base" scaling
/// with the input width -- ttsim, silicon and the specification all agreed, and
/// the error was here.
pub fn tile_base_units(l1_base: u64) -> u32 {
    (l1_base / TileImage::ALIGNMENT as u64) as u32
}

/// [`tile_base_units`] of a tile of `format` in the slot at `slot` ([`TileFormat::image_at`]).
pub fn slot_base_units(format: L1Format, slot: u64) -> u32 {
    tile_base_units(TileFormat::new(format).image_at(slot))
}

/// Unpacker configuration, as established by `probe_unpack.rs`.
pub fn unpack_config(words: &mut ConfigWords, descriptor: TileDescriptor, l1_base: u64) {
    let base_units = tile_base_units(l1_base);
    words
        .set(thcon::THCON_SEC0_REG3_Base_address, base_units)
        .unwrap()
        .set(thcon::THCON_SEC0_REG7_Offset_address, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG5_Tile_x_dim_cntx0, descriptor.x_dim())
        .unwrap()
        .set(
            thcon::THCON_SEC0_REG2_Out_data_format,
            L1Format::Fp32.code().unwrap(),
        )
        .unwrap()
        .set(thcon::THCON_SEC0_REG2_Ovrd_data_format, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG2_Unpack_if_sel_cntx0, 1)
        .unwrap()
        .set(thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx0, 1)
        .unwrap()
        .set(thcon::THCON_SEC0_REG2_Haloize_mode, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG2_Tileize_mode, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG2_Throttle_mode, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG2_Upsample_rate, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG2_Upsample_and_interleave, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG2_Shift_amount_cntx0, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG2_Force_shared_exp, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG5_Dest_cntx0_address, DST_BASE)
        .unwrap()
        .set(unpack1::UNP0_ADDR_CTRL_XY_REG_1_Ystride, 0)
        .unwrap()
        .set(unpack1::UNP0_ADDR_CTRL_ZW_REG_1_Zstride, 0)
        .unwrap();

    // Words 0 and 1 always -- `Config` outlives the kernel that wrote it, and a
    // matmul's `ZDim` of 4 in word 1 left under a flat run's zero changes what
    // the unpacker reads -- and 2 and 3 only if they carry something: ttsim
    // models words 0 and 1 of the span and refuses 2 and 3 (divergence row 29).
    for (i, word) in descriptor.words().iter().enumerate() {
        if i < 2 || *word != 0 {
            words
                .seed(
                    thcon::THCON_SEC0_REG0_TileDescriptor.addr32() + i as u16,
                    *word,
                )
                .unwrap();
        }
    }
}

/// Which unpacker: 0 feeds `SrcA` (or `Dst`), 1 feeds `SrcB` only.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Unpacker {
    SrcA = 0,
    SrcB = 1,
}

/// The `ThreadConfig` the `Src` path needs, in place of [`thread_config`].
///
/// `SRCA_SET_SetOvrdWithAddr` is the reverse of the `Dst` path's setting: with it
/// clear, a `Src` unpack is `UnsupportedFunctionality` (`UNPACR_Regular.md`),
/// and ttsim says so by name (`!unpack_to_dst: SRCA_SET_SetOvrdWithAddr=0`). It
/// shares entry 5 with `SRCA_SET_Base`, which stays zero.
pub fn src_thread_config() -> Vec<Instruction> {
    vec![
        ThreadConfigEntry::zeroed(thread::CFG_STATE_ID_StateID.addr32())
            .set(thread::CFG_STATE_ID_StateID, 0)
            .unwrap()
            .encode()
            .unwrap(),
        ThreadConfigEntry::zeroed(thread::SRCA_SET_SetOvrdWithAddr.addr32())
            .set(thread::SRCA_SET_SetOvrdWithAddr, 1)
            .unwrap()
            .encode()
            .unwrap(),
        ThreadConfigEntry::zeroed(thread::UNPACK_MISC_CFG_CfgContextOffset_0.addr32())
            .set(thread::UNPACK_MISC_CFG_CfgContextOffset_0, 0)
            .unwrap()
            .encode()
            .unwrap(),
    ]
}

/// Configure `unpacker` to move FP32 datums from `l1_base` into `SrcA`/`SrcB`,
/// converting to `out` (`UNPACR_Regular.md`: FP32 in, TF32 or a 16-bit
/// type out; FP32 *into* `Src` is `UndefinedBehavior`).
///
/// Unpacker 1 is configured through far fewer fields than unpacker 0, because ttsim
/// refuses most of `THCON_SEC1_REG5`/`REG7` and `UNP1_ADDR_*` outright
/// (`probe_src::map_the_src_path_configuration_surface`). None of the refused ones
/// is read on this path: unpacker 1 takes `XDim` from the descriptor rather than
/// from `Tile_x_dim_cntx` (`UNPACR_Regular.md`), has no `Dest_cntx` term, and a
/// single flat row needs no `Ystride`. `REG7_Offset_address` *is* read and cannot
/// be written, so this relies on its reset value being zero.
pub fn unpack_src_config(
    words: &mut ConfigWords,
    unpacker: Unpacker,
    descriptor: TileDescriptor,
    l1_base: u64,
    out: u32,
) {
    let base_units = tile_base_units(l1_base);
    let descriptor_span = match unpacker {
        Unpacker::SrcA => {
            words
                .set(thcon::THCON_SEC0_REG3_Base_address, base_units)
                .unwrap()
                .set(thcon::THCON_SEC0_REG7_Offset_address, 0)
                .unwrap()
                .set(thcon::THCON_SEC0_REG5_Tile_x_dim_cntx0, descriptor.x_dim())
                .unwrap()
                .set(thcon::THCON_SEC0_REG2_Out_data_format, out)
                .unwrap()
                // `Src`, not `Dst`.
                .set(thcon::THCON_SEC0_REG2_Unpack_if_sel_cntx0, 0)
                .unwrap()
                .set(thcon::THCON_SEC0_REG2_Disable_zero_compress_cntx0, 1)
                .unwrap()
                // With `UnpackToDst` clear this *replaces* the output address rather
                // than adding to it (`UNPACR_Regular.md:333-338`); `SrcA` row 0 is
                // `OutAddr / 16 - 4`, so 64 is row 0.
                .set(thcon::THCON_SEC0_REG5_Dest_cntx0_address, DST_BASE)
                .unwrap()
                .set(unpack1::UNP0_ADDR_CTRL_XY_REG_1_Ystride, 0)
                .unwrap()
                .set(unpack1::UNP0_ADDR_CTRL_ZW_REG_1_Zstride, 0)
                .unwrap();
            thcon::THCON_SEC0_REG0_TileDescriptor
        }
        Unpacker::SrcB => {
            words
                .set(thcon::THCON_SEC1_REG3_Base_address, base_units)
                .unwrap()
                .set(thcon::THCON_SEC1_REG2_Out_data_format, out)
                .unwrap()
                .set(thcon::THCON_SEC1_REG2_Disable_zero_compress_cntx0, 1)
                .unwrap()
                .set(unpack1::UNP1_ADDR_CTRL_ZW_REG_1_Zstride, 0)
                .unwrap();
            thcon::THCON_SEC1_REG0_TileDescriptor
        }
    };
    // Every other field of the words touched above is zero by construction, which
    // is what `Ovrd_data_format`, `Haloize_mode`, `Tileize_mode`, `Throttle_mode`,
    // upsampling, `Shift_amount` and `Unpack_Src_Reg_Set_Upd` must be here.

    // Only the non-zero descriptor words: row 29.
    for (i, word) in descriptor.words().iter().enumerate() {
        if *word != 0 {
            words
                .seed(descriptor_span.addr32() + i as u16, *word)
                .unwrap();
        }
    }
}

/// `SETADCXX` for either unpacker's channels.
pub fn set_adc_x(unpacker: Unpacker, first: u32, last: u32) -> Instruction {
    let adc = encode::Setadcxx::ZERO.x0_val(first).x1_val(last);
    match unpacker {
        Unpacker::SrcA => adc.u0(1),
        Unpacker::SrcB => adc.u1(1),
    }
    .encode()
    .unwrap()
}

/// `UNPACR` into `SrcA`/`SrcB`, handing the bank to the Matrix Unit if `flip`.
pub fn unpack_src_instruction(unpacker: Unpacker, flip: bool) -> Instruction {
    encode::UnpacrRegular::ZERO
        .which_unpacker(unpacker as u32)
        .multi_context_mode(1)
        .flip_src(u32::from(flip))
        .encode()
        .unwrap()
}

pub fn set_adc_x_unpack(first: u32, last: u32) -> Instruction {
    encode::Setadcxx::ZERO
        .u0(1)
        .x0_val(first)
        .x1_val(last)
        .encode()
        .unwrap()
}

pub fn unpack_instruction() -> Instruction {
    encode::UnpacrRegular::ZERO
        .which_unpacker(0)
        .multi_context_mode(1)
        .encode()
        .unwrap()
}

/// Unpacker 0's address counters -- X, Y, Z and W of both channels -- back to
/// zero, for the issuing thread (`SETADCXY`, `SETADCZW`).
pub fn clear_unpacker0_adcs() -> [Instruction; 2] {
    [
        encode::Setadcxy::ZERO
            .u0(1)
            .x0(1)
            .y0(1)
            .x1(1)
            .y1(1)
            .encode()
            .unwrap(),
        encode::Setadczw::ZERO
            .u0(1)
            .z0(1)
            .w0(1)
            .z1(1)
            .w1(1)
            .encode()
            .unwrap(),
    ]
}

/// Unpacker 0 into `SrcA` ([`unpack_src_config`]) with transpose staged:
/// each 16x16 block of `SrcA` rows is written transposed.
pub fn unpack_src_transposed_config(
    words: &mut ConfigWords,
    descriptor: TileDescriptor,
    l1_base: u64,
    out: u32,
) -> Result<(), tt_isa::unpacker::UnpackModeError> {
    unpack_src_config(words, Unpacker::SrcA, descriptor, l1_base, out);
    tt_isa::unpacker::stage_transpose(words, false)
}
