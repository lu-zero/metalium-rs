//! Configuring the unpacker and the packer for a single flat run of FP32 datums.
//!
//! Shared by every datapath gate, because the configuration is long, fiddly and
//! entirely determined by the functional models -- so a second copy would be a
//! second thing to keep in step with `UNPACR_Regular.md` and the `Packers/` pages.
//!
//! # What this deliberately does not do
//!
//! It configures **one flat run**, not a tiled 32x32 image: `XDim` datums in one
//! row of one plane. That is enough to exercise the datapath and the numerics, and
//! it keeps the address arithmetic small enough to check against the specification
//! by hand. Driving a real `tt_layout::Layout` through it is Phase 6 work, and it
//! is where the `Z`-plane-to-face convention finally gets settled.

use tt_isa::backend::ConfigWords;
use tt_isa::backend::ThreadConfigEntry;
use tt_isa::cfg::generated::{alu, global, pack0, thcon, thread, unpack1};
use tt_isa::isa::generated::{defs, encode};
use tt_isa::isa::Instruction;
use tt_isa::tile::{L1Format, TileDescriptor, TileImage};

/// Where the input tile image is staged, and where the packer writes.
///
/// Both clear of the firmware at `0x6000` and the mailboxes past the data arena, and
/// 16-byte aligned: the packer writes L1 in 16-byte units (`PACR.md`), and a tile
/// base must be 16-byte aligned anyway (`UNPACR_Regular.md:126`).
pub const STAGE: u64 = 0x2_0000;
pub const OUT: u64 = 0x3_0000;

pub const SCRATCH_GPR: u32 = 8;
/// See `probe_unpack.rs`: the smallest `REG5_Dest_cntx0_address` the unpacker
/// accepts, which is `Dst` row 0.
pub const DST_BASE: u32 = 64;

pub fn flat_descriptor(datums: u32) -> TileDescriptor {
    TileDescriptor::zeroed()
        .with_x_dim(datums)
        .with_y_dim(1)
        // Zero means one (`UNPACR_Regular.md`), and it keeps words 2 and 3 of
        // the descriptor zero -- which ttsim will not let us write at all.
        .with_z_dim(0)
        .with_w_dim(0)
        .with_is_uncompressed(true)
        .with_in_data_format_raw(L1Format::Fp32.code().expect("FP32's code is measured"))
}

pub fn staged_image(descriptor: TileDescriptor, datums: u32) -> Vec<u8> {
    let image = TileImage::new(descriptor, L1Format::Fp32).unwrap();
    let mut staged = vec![0u8; image.total_bytes()];
    for i in 0..datums as usize {
        let v = 1.0f32 + i as f32;
        let off = image.datum_bit_offset(i) / 8;
        staged[off..off + 4].copy_from_slice(&v.to_bits().to_le_bytes());
    }
    staged
}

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

/// Packer configuration: read `Dst` as 32-bit data, write FP32 to `l1_dest`.
pub fn pack_config(words: &mut ConfigWords, l1_dest: u64) {
    // `Packers/OutputAddressGenerator.md`: `Addr = L1_Dest_addr +
    // !Sub_l1_tile_header_size`, and on Blackhole the `YZW_Addr` term is in bytes
    // and gets `>>= 4`, so the whole address is in 16-byte units.
    // The address is `L1_Dest_addr + !Sub_l1_tile_header_size`, so with that field
    // at zero the packer always skips one 16-byte unit. ttsim refuses to let it be
    // written -- `tensix_cfg_wr32: THCON_SEC0_REG1_Sub_l1_tile_header_size`, a
    // named field refusal rather than the `reg=N` the unpacker path gives -- so the
    // `+1` is unavoidable here and gets compensated in the base instead.
    let dest_units = l1_dest / 16 - 1;
    words
        .set(thcon::THCON_SEC0_REG1_L1_Dest_addr, dest_units as u32)
        .unwrap()
        .set(
            thcon::THCON_SEC0_REG1_In_data_format,
            L1Format::Fp32.code().unwrap(),
        )
        .unwrap()
        .set(
            thcon::THCON_SEC0_REG1_Out_data_format,
            L1Format::Fp32.code().unwrap(),
        )
        .unwrap()
        // Input comes from `Dst`, not from L1 (`Packers/InputAddressGenerator.md`:
        // `Source_interface_selection == 1` is the L1 path).
        .set(thcon::THCON_SEC0_REG1_Source_interface_selection, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG1_Disable_zero_compress, 1)
        .unwrap()
        .set(thcon::THCON_SEC0_REG1_Add_l1_dest_addr_offset, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG1_Enable_out_fifo, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG1_Exp_section_size, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG1_Row_start_section_size, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG1_Downsample_rate, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG1_Downsample_mask, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG1_Exp_threshold_en, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG1_Pack_L1_Acc, 0)
        .unwrap()
        .set(thcon::THCON_SEC0_REG1_pack_start_intf_pos, 0)
        .unwrap();

    // The output address generator's Y/Z/W term, all zero for one contiguous run.
    words
        .set(pack0::PCK0_ADDR_BASE_REG_1_Base, 0)
        .unwrap()
        .set(pack0::PCK0_ADDR_CTRL_XY_REG_1_Ystride, 0)
        .unwrap()
        .set(pack0::PCK0_ADDR_CTRL_ZW_REG_1_Zstride, 0)
        .unwrap()
        // The input (`Dst`) side's strides. `Ystride` is in bytes and divided
        // by the datum size (`Packers/InputAddressGenerator.md`), so one FP32
        // `Dst` row is 64: ADC Y then counts rows, which is how [`pack_rows`]
        // walks `Dst` a group of four at a time. With Y at zero -- every single
        // `PACR` here -- it contributes nothing. `PCK0_ADDR_BASE_REG_0_Base`
        // is left at its reset zero rather than written: it is register 16,
        // which ttsim does not model (`tensix_cfg_wr32: reg=16`, divergence
        // row 28), and the silicon per-thread reset zeroes all of `Config`.
        .set(pack0::PCK0_ADDR_CTRL_XY_REG_0_Xstride, 0)
        .unwrap()
        .set(pack0::PCK0_ADDR_CTRL_XY_REG_0_Ystride, DST_ROW_BYTES)
        .unwrap()
        .set(pack0::PCK0_ADDR_CTRL_ZW_REG_0_Zstride, 0)
        .unwrap()
        // 32-bit reads out of `Dst`, matching the FP32 format everywhere else.
        .set(pack0::PCK_DEST_RD_CTRL_Read_32b_data, 1)
        .unwrap()
        .set(pack0::PCK_DEST_RD_CTRL_Read_unsigned, 0)
        .unwrap()
        .set(pack0::PCK_DEST_RD_CTRL_Read_int8, 0)
        .unwrap()
        .set(pack0::PCK_DEST_RD_CTRL_Round_10b_mant, 0)
        .unwrap()
        // `PACR.md`: `TilePosition` returns to zero only when advancing it lands
        // exactly on `pack_reads_per_xy_plane`, so it must match the number of read
        // interfaces each `PACR` enables.
        //
        // Only this one of the three counters is set. ttsim refuses a non-zero
        // `pack_per_xy_plane` or `pack_xys_per_tile` at *configuration* time
        // (`tensix_cfg_wr32: PACK_COUNTERS_SEC0_pack_per_xy_plane` -- a
        // value-dependent refusal on a register whose zero write it accepts), and
        // refuses a *zero* `pack_reads_per_xy_plane` at *execution* time
        // (`tensix_pacr: pack_reads_per_xy_plane=0`). The intersection is exactly
        // this.
        .set(pack0::PACK_COUNTERS_SEC0_pack_reads_per_xy_plane, 4)
        .unwrap()
        // The `Dst` read offset, added by the input address generator.
        .set(global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset, 0)
        .unwrap()
        // The packer edge-masking path, off.
        .set(pack0::PCK_EDGE_MODE_mode, 0)
        .unwrap()
        .set(pack0::PCK_EDGE_OFFSET_SEC0_mask, 0xFFFF)
        .unwrap();

    // `Dst` is read as FP32 by the packer too; `ALU_ACC_CTRL_Fp32_enabled` is what
    // tells the rest of the backend that.
    words.set(alu::ALU_ACC_CTRL_Fp32_enabled, 1).unwrap();
}

pub fn set_adc_x_unpack(first: u32, last: u32) -> Instruction {
    encode::Setadcxx::ZERO
        .u0(1)
        .x0_val(first)
        .x1_val(last)
        .encode()
        .unwrap()
}

/// `SETADCXX` for the packer channels (`PK`), which set the `Dst` datum range.
pub fn set_adc_x_pack(first: u32, last: u32) -> Instruction {
    encode::Setadcxx::ZERO
        .pk(1)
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

/// Bytes in one row of FP32 `Dst`: the packer's input `Ystride` per row.
pub const DST_ROW_BYTES: u32 = 16 * 4;

/// The pack `AddrMod` entry [`pack_rows`] uses to step ADC Y by four rows.
pub const PACK_ADDR_MOD_NEXT_GROUP: u32 = 1;

/// Pack `rows` rows of FP32 `Dst`, from row 0, to the L1 run [`pack_config`]
/// set up, contiguously.
///
/// One `PACR` reads one aligned group of four rows (`PACR.md`), so this issues
/// one per group, with `AddrMod` stepping the input ADC's Y by four between
/// them (`Packers/InputAddressGenerator.md`) and `Last` only on the final one:
/// without `Last` the output address generator keeps appending to the same run
/// rather than starting at `L1_Dest_addr` again (`OutputAddressGenerator.md`).
/// A final partial group gets the mask `(1 << remaining) - 1`, as `PACR.md`
/// recommends. Runs on the pack thread, whose `ThreadConfig` it sets.
pub fn pack_rows(rows: u32) -> Vec<Instruction> {
    crate::loops::Item::unrolled(&pack_rows_items(rows))
}

/// [`pack_rows`] as loop items: every group's `PACR` but the last is the same
/// word, so the groups are one `Repeat` (`crate::loops`), which a `MOP` takes
/// in two words.
pub fn pack_rows_items(rows: u32) -> Vec<crate::loops::Item> {
    use crate::loops::Item;
    assert!(rows > 0, "nothing to pack");
    let groups = rows.div_ceil(4);
    let mut p: Vec<Item> = [
        state_id(),
        thread_entry(thread::ADDR_MOD_PACK_SEC0_YsrcIncr, 0),
        thread_entry(thread::ADDR_MOD_PACK_SEC1_YsrcIncr, 4),
        set_adc_x_pack(0, 15),
        // From row 0, whatever an earlier `pack_rows` on this thread left Y at.
        encode::Setadcxy::ZERO
            .pk(1)
            .y0(1)
            .y0_val(0)
            .encode()
            .unwrap(),
    ]
    .into_iter()
    .map(Item::I)
    .collect();
    let pacr = |mask: u32, last: bool| {
        encode::Pacr::ZERO
            .read_intf_sel(mask)
            .addr_mod(if last { 0 } else { PACK_ADDR_MOD_NEXT_GROUP })
            .last(u32::from(last))
            .encode()
            .unwrap()
    };
    // Every group but the last is whole (rows are packed from row 0).
    if groups > 1 {
        p.push(Item::Repeat {
            times: groups - 1,
            body: vec![Item::I(pacr(0b1111, false))],
        });
    }
    let remaining = rows - 4 * (groups - 1);
    let mask = if remaining >= 4 {
        0b1111
    } else {
        (1 << remaining) - 1
    };
    p.push(Item::I(pacr(mask, true)));
    p
}

/// One `PACR` enabling `read_intf_sel` read interfaces.
pub fn pack_instruction(read_intf_sel: u32, last: bool) -> Instruction {
    encode::Pacr::ZERO
        .read_intf_sel(read_intf_sel)
        .last(u32::from(last))
        .encode()
        .unwrap()
}

/// Release every Tensix semaphore: `SEMINIT` each to `Value` 1, `Max` 2.
///
/// A thread blocked in `SEMWAIT` survives the backend soft-reset pulse, and
/// every later program on that thread queues behind it -- `MEASURED` on silicon,
/// where a kernel whose math role waited on a semaphore nothing posted left the
/// tile wedged across processes (divergence row 65). One `SEMWAIT` waits while a
/// semaphore is zero, the other while it is at its max; 1 of 2 satisfies
/// neither, so whatever is blocked runs on. Pushed from thread 0, which the
/// reset runs first. Every kernel initialises the semaphores it uses in its own
/// setup, so nothing depends on these values.
pub fn release_semaphores() -> Vec<Instruction> {
    (0..8)
        .map(|i| {
            let sem = tt_isa::sync::Semaphore::new(i).expect("eight semaphores");
            tt_isa::sync::init(sem, 1, 2).expect("four-bit fields")
        })
        .collect()
}

/// Hand both banks of `SrcA` and of `SrcB` to the Matrix Unit, by four plain
/// `UNPACR`s (the matmul's own encoding, `unpack_src_instruction`) of whatever
/// is at [`STAGE`]: the wedged-tile recovery (`session::unwedge_tile`, X5b).
///
/// A Matrix Unit instruction that reads `Src` waits, by itself, until its bank's
/// `AllowedClient` is the Matrix Unit (`STALLWAIT.md`, C7/C8), and the backend
/// pulse hands every bank back to the unpackers (`SoftReset.md`, bits 15-16):
/// one caught waiting by the pulse waits for good, and its thread takes nothing
/// more. These unpacks give it its banks. Two per unpacker, one into each bank:
/// the pulse leaves both banks the unpackers' and each unpacker on bank 0, so
/// none of them waits, whatever the stuck thread does with what it is given.
/// What lands in `Src` is not data anyone reads. The pulse after it gives the
/// banks back.
pub fn src_feeder() -> Vec<Instruction> {
    const DATUMS: u32 = 16;
    let descriptor = flat_descriptor(DATUMS);
    let tf32 = L1Format::Tf32.code().expect("TF32 has a code");
    let mut p = src_thread_config();
    let mut words = ConfigWords::new();
    unpack_src_config(&mut words, Unpacker::SrcA, descriptor, STAGE, tf32);
    unpack_src_config(&mut words, Unpacker::SrcB, descriptor, STAGE, tf32);
    let mut buf = [Instruction::new(0, &defs::NOP); 96];
    let n = words
        .program(SCRATCH_GPR, &mut buf)
        .expect("two unpackers' configuration fits");
    p.extend_from_slice(&buf[..n]);
    for u in [Unpacker::SrcA, Unpacker::SrcB] {
        for _bank in 0..2 {
            p.push(set_adc_x(u, 0, DATUMS - 1));
            p.push(unpack_src_instruction(u, true));
        }
    }
    p.push(tt_isa::backend::wait_for_unpacker0(tt_isa::backend::Before::EVERYTHING).unwrap());
    p.push(tt_isa::backend::wait_for_unpacker1(tt_isa::backend::Before::EVERYTHING).unwrap());
    p
}

/// Put the tile's configuration and the issuing thread's own Tensix state back to
/// what ttsim starts with: `Config` below the global block zero, every
/// `ThreadConfig` entry zero, every RWC zero, every ADC counter zero.
///
/// None of it is touched by anything the host can do from outside -- the
/// backend soft-reset pulse resets the units, not the per-thread state -- so on
/// silicon one gate inherits the last one's. The first silicon run of the `Src`
/// probes after `step9_matmul` had configured thread 0's address modifiers and
/// RWCs moved nothing into the rows they dumped. ttsim starts every run from
/// zero, which is what every gate is written against.
///
/// **Silicon only.** ttsim refuses `SETC16` to some entries at any value
/// (`SRCB_SET_Base`, divergence row 36), and has nothing to reset.
pub fn thread_state_reset() -> Vec<Instruction> {
    let entries: std::collections::BTreeSet<u16> = tt_isa::cfg::generated::ALL_THREAD_CONFIG_FIELDS
        .iter()
        .map(|(_, f)| f.addr32())
        .collect();
    // `Config` first: it is shared, and tt-metal (or an earlier gate) may have
    // left any of it set (`backend::reset_config`).
    let mut p: Vec<Instruction> = tt_isa::backend::reset_config(SCRATCH_GPR).unwrap().to_vec();
    p.extend(
        entries
            .into_iter()
            .map(|addr32| ThreadConfigEntry::zeroed(addr32).encode().unwrap()),
    );
    // RWCs: set each counter (and its carry register) to zero, and the fidelity
    // phase; no bank flips (`SETRWC.md`).
    p.push(
        encode::Setrwc::ZERO
            .src_a(1)
            .src_b(1)
            .dst(1)
            .fidelity(1)
            .encode()
            .unwrap(),
    );
    // ADCs: X, Y, Z, W of both channels, for both unpackers and the packers.
    p.push(
        encode::Setadcxy::ZERO
            .u0(1)
            .u1(1)
            .pk(1)
            .x0(1)
            .y0(1)
            .x1(1)
            .y1(1)
            .encode()
            .unwrap(),
    );
    p.push(
        encode::Setadczw::ZERO
            .u0(1)
            .u1(1)
            .pk(1)
            .z0(1)
            .w0(1)
            .z1(1)
            .w1(1)
            .encode()
            .unwrap(),
    );
    p
}

/// Put what the Vector Unit keeps between programs at the values its soft reset gives it
/// (`SoftReset.md`, "Vector Unit (SFPU) soft reset"), which nothing may ask for on Blackhole
/// (`tt_isa::tensix::BACKEND_PULSE_MASK`): every lane enabled, `LaneConfig` zero, no macro that
/// schedules anything (`MacroConfig::teardown`), `LReg[11]` to `LReg[14]` their constants,
/// `LReg[0]` to `LReg[7]` zero, and the flag stack empty ([`empty_flag_stack`]).
///
/// Our programs set each of these they read but two, which what ran on the tile before, ours or
/// not, may have left: `LaneConfig`, whose bits redirect `SFPLOAD`, `SFPSTORE`, `SFPSWAP` and the
/// `MOV*2*` of any program, and the flag stack's depth.
///
/// Two things are not set here. The PRNG takes a store by the RISC-V core, not an instruction
/// (`prng::seed_program`, which `session::reset_thread_state` puts before this). `LReg[16]` is
/// written and read by instructions a macro schedules alone, and a macro that reads it wrote it.
pub fn vector_unit_reset() -> Vec<Instruction> {
    [vector_unit_registers(), empty_flag_stack()].concat()
}

/// [`vector_unit_reset`] but for the flag stack: what ttsim runs too.
pub fn vector_unit_registers() -> Vec<Instruction> {
    use tt_isa::sfpu::{self, load_macro};
    const VALUE: u32 = 1; // `MOD1_IMM16_IS_VALUE`
    const LANE_CONFIG: u32 = 15;
    // What an earlier program scheduled, then every lane enabled: `SFPCONFIG` heeds the flags.
    let mut p = load_macro::drain().to_vec();
    p.push(encode::sfpencc(2, 0, 2 | 8).unwrap());
    // `LaneConfig` first, from the instruction's own zero: its `ROW_MASK` could keep a value
    // loaded into `LReg[0]` out of the lanes `SFPCONFIG` reads.
    p.extend([
        encode::sfpconfig(0, LANE_CONFIG, VALUE).unwrap(),
        sfpu::nop(),
    ]);
    p.extend_from_slice(load_macro::MacroConfig::teardown().unwrap().as_slice());
    for (l, bits) in [
        (11, 0xbf80_0000), // -1.0
        (12, 0x3b00_0000), // 1 / 512
        (13, 0xbf2c_c4c7), // -0.67487759
        (14, 0xbeb0_8ff9), // -0.34484843
    ] {
        p.extend(sfpu::load_f32(0, bits).unwrap());
        p.extend([
            sfpu::nop(),
            encode::sfpconfig(0, l, 0).unwrap(),
            sfpu::nop(),
        ]);
    }
    for l in 0..8 {
        p.extend(sfpu::load_f32(l, 0).unwrap());
    }
    p.push(sfpu::nop());
    // From `LReg[0]`'s zero: the macros' instruction templates, which no immediate reaches, and
    // `LaneConfig` whole, whose top two bits an immediate leaves.
    for target in [0, 1, 2, 3, LANE_CONFIG] {
        p.extend([encode::sfpconfig(0, target, 0).unwrap(), sfpu::nop()]);
    }
    p
}

/// Empty the Vector Unit's flag stack from any depth, which no instruction sets or reads
/// (`VectorUnit.md`, `FlagStack`). Needs `LaneConfig` zero; leaves it so, and every lane enabled.
///
/// A program cut short leaves its open scopes on the stack, and the depth is a four-bit count: once
/// enough are left over, a scope's own push brings it to 16, which is 0, an empty stack, and its
/// pop then enables every lane instead of those saved. A remainder's inner scopes failed so, and
/// gave indices past their table (`1798246817`).
///
/// Eight pushes make every entry one that disables its lane, so that a peek leaves a lane enabled
/// only where the stack is empty. There `SFPCONFIG` then takes `DISABLE_BACKDOOR_LOAD` back, without
/// which an `SFPPOPC` to `VD` 12 is a write of a macro template, one no sequence names, and pops
/// nothing. An empty stack
/// never sees a push past its eight entries or a pop too many, which are not contractual; one of
/// `d` scopes left over sees `d` pushes past them, whose effect the page gives.
pub fn empty_flag_stack() -> Vec<Instruction> {
    use tt_isa::sfpu;
    const VALUE: u32 = 1; // `MOD1_IMM16_IS_VALUE`
    const DISABLE_BACKDOOR_LOAD: u32 = 1 << 1;
    let lane_config = |v| [encode::sfpconfig(v, 15, VALUE).unwrap(), sfpu::nop()];
    let every_lane = encode::sfpencc(2, 0, 2 | 8).unwrap();
    // Flags clear and heeded: every lane off.
    let mut p = vec![encode::sfpencc(1, 0, 2 | 8).unwrap()];
    p.extend([encode::sfppushc(0, 0).unwrap(); 8]);
    // At most 15 entries: the count's largest value.
    for _ in 0..15 {
        p.push(every_lane);
        p.extend(lane_config(DISABLE_BACKDOOR_LOAD));
        p.push(encode::sfppopc(0, 1).unwrap()); // the flags of the top entry, which stays
        p.extend(lane_config(0));
        p.push(encode::sfppopc(12, 0).unwrap());
    }
    p.push(every_lane);
    p.extend(lane_config(0));
    p
}

/// The first `ThreadConfig` write any thread must make (`SETC16.md`): its
/// configuration state ID. Every role program starts with it, because each
/// thread has its own.
pub fn state_id() -> Instruction {
    ThreadConfigEntry::zeroed(thread::CFG_STATE_ID_StateID.addr32())
        .set(thread::CFG_STATE_ID_StateID, 0)
        .unwrap()
        .encode()
        .unwrap()
}

/// The `ThreadConfig` increments of address modifier `entry` (0..8): what an
/// instruction's `AddrMod` selects. Blackhole has eight entries and a three-bit
/// `AddrMod` to reach them (divergence row 42).
pub struct AddrModEntry {
    pub src_a_incr: tt_isa::cfg::ThreadConfigField,
    pub src_b_incr: tt_isa::cfg::ThreadConfigField,
    pub dst_incr: tt_isa::cfg::ThreadConfigField,
}

pub fn addr_mod_entry(entry: usize) -> AddrModEntry {
    use thread::*;
    let src_a = [
        ADDR_MOD_AB_SEC0_SrcAIncr,
        ADDR_MOD_AB_SEC1_SrcAIncr,
        ADDR_MOD_AB_SEC2_SrcAIncr,
        ADDR_MOD_AB_SEC3_SrcAIncr,
        ADDR_MOD_AB_SEC4_SrcAIncr,
        ADDR_MOD_AB_SEC5_SrcAIncr,
        ADDR_MOD_AB_SEC6_SrcAIncr,
        ADDR_MOD_AB_SEC7_SrcAIncr,
    ];
    let src_b = [
        ADDR_MOD_AB_SEC0_SrcBIncr,
        ADDR_MOD_AB_SEC1_SrcBIncr,
        ADDR_MOD_AB_SEC2_SrcBIncr,
        ADDR_MOD_AB_SEC3_SrcBIncr,
        ADDR_MOD_AB_SEC4_SrcBIncr,
        ADDR_MOD_AB_SEC5_SrcBIncr,
        ADDR_MOD_AB_SEC6_SrcBIncr,
        ADDR_MOD_AB_SEC7_SrcBIncr,
    ];
    let dst = [
        ADDR_MOD_DST_SEC0_DestIncr,
        ADDR_MOD_DST_SEC1_DestIncr,
        ADDR_MOD_DST_SEC2_DestIncr,
        ADDR_MOD_DST_SEC3_DestIncr,
        ADDR_MOD_DST_SEC4_DestIncr,
        ADDR_MOD_DST_SEC5_DestIncr,
        ADDR_MOD_DST_SEC6_DestIncr,
        ADDR_MOD_DST_SEC7_DestIncr,
    ];
    AddrModEntry {
        src_a_incr: src_a[entry],
        src_b_incr: src_b[entry],
        dst_incr: dst[entry],
    }
}

/// A `SETC16` giving one `ThreadConfig` field `value`, every other field of its
/// word zero.
pub fn thread_entry(field: tt_isa::cfg::ThreadConfigField, value: u16) -> Instruction {
    ThreadConfigEntry::zeroed(field.addr32())
        .set(field, value)
        .unwrap()
        .encode()
        .unwrap()
}

/// The instructions that write `words` into `Config`, sized to fit.
pub fn config_program(words: &ConfigWords) -> Vec<Instruction> {
    let mut buf = vec![tt_isa::sfpu::nop(); words.program_len()];
    let n = words.program(SCRATCH_GPR, &mut buf).unwrap();
    buf.truncate(n);
    buf
}

/// The three role programs of an L1 -> `Dst` -> L1 round trip, with `kernel`
/// running on the math thread between the unpack and the pack.
///
/// Split the way LLK splits it (`harness::Roles`): thread 0 configures both
/// halves of the datapath and unpacks `datums` of `descriptor` from [`STAGE`]
/// into `Dst`; thread 1 runs `kernel`; thread 2 packs four `Dst` rows through
/// the read interfaces in `read_intf_sel` to [`OUT`]. Each role ends by waiting
/// for the unit it drove, so its work is complete when its firmware reports
/// `DONE` and the next role starts.
pub fn dst_round_trip_roles(
    descriptor: TileDescriptor,
    datums: u32,
    kernel: &[Instruction],
    read_intf_sel: u32,
) -> [Vec<Instruction>; 3] {
    use tt_isa::backend::{self, Before};

    let mut unpack = thread_config();
    let mut words = ConfigWords::new();
    unpack_config(&mut words, descriptor, STAGE);
    pack_config(&mut words, OUT);
    unpack.extend(config_program(&words));
    unpack.push(set_adc_x_unpack(0, datums - 1));
    unpack.push(unpack_instruction());
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let mut math = vec![state_id()];
    if !kernel.is_empty() {
        math.extend_from_slice(kernel);
        math.push(backend::wait_for_sfpu(Before::EVERYTHING).unwrap());
    }

    let pack = vec![
        state_id(),
        set_adc_x_pack(0, 15),
        pack_instruction(read_intf_sel, true),
        // Without this the host can read L1 before the packer has drained: the
        // thread unblocks once the packer has *accepted* the work, not finished
        // it (`Packers/README.md`).
        backend::wait_for_packer(Before::EVERYTHING).unwrap(),
    ];
    [unpack, math, pack]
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

/// Datums in a 32x32 FP32 tile.
pub const TILE_DATUMS: u32 = 1024;
/// `Dst` rows one FP32 tile fills, sixteen datums to a row: its four faces in
/// order, each sixteen rows of one face row apiece.
pub const TILE_DST_ROWS: u32 = TILE_DATUMS / 16;

/// The `REG5_Dest_cntx0_address` that lands an unpack's first datum in `Dst`
/// row `row`: `Dst` row is `OutAddr / 16 - 4` (`UNPACR_Regular.md`),
/// so [`DST_BASE`] is row 0.
pub const fn dst_address(row: u32) -> u32 {
    (row + 4) * 16
}

/// A tile image's descriptor for a whole-tile unpack into `Dst`: its 1024
/// datums as one flat run. The image is `tt_layout`'s face order, so the flat
/// run lays the four faces down `Dst` one after another -- `Dst` row `16f + r`
/// is face `f`'s row `r` -- which is the order the packer writes back and the
/// SFPU's row groups walk (`tt_isa::sfpu::program`).
pub fn tile_descriptor() -> TileDescriptor {
    flat_descriptor(TILE_DATUMS)
}

/// Unpacker 0's configuration for whole FP32 tiles into `Dst`, starting with
/// the tile at `l1` into row 0 (`ThreadConfig` from [`thread_config`]).
pub fn tile_unpack_config(words: &mut ConfigWords, l1: u64) {
    unpack_config(words, tile_descriptor(), l1);
}

/// Unpack the FP32 tile image at `l1` (header included, 16-byte aligned) into
/// `Dst` rows `row..row + 64`, after whatever unpack came before: the
/// previous one drains before the base and destination are rewritten, and
/// the rewrite lands before this one starts (`ConfigurationUnit.md`).
pub fn unpack_tile_to_dst(l1: u64, row: u32) -> Vec<Instruction> {
    unpack_datums_to_dst(l1, 0, TILE_DATUMS, row)
}

/// Unpack `count` datums of the FP32 tile image at `l1`, from datum `first`
/// (a multiple of four, so the run starts on a 16-byte unit), into `Dst` from
/// row `row`. An uncompressed unpack always starts at the image's first datum
/// (`UNPACR_Regular.md`: `XPos = 0`), so the run is reached by moving the base
/// instead: the unpacker reads from `(Base_address + 1) * 16`, one header on.
pub fn unpack_datums_to_dst(l1: u64, first: u32, count: u32, row: u32) -> Vec<Instruction> {
    use tt_isa::backend::{self, Before};
    assert!(first % 4 == 0 && count > 0 && first + count <= TILE_DATUMS);
    let mut p = vec![backend::wait_for_unpacker0(Before::CONFIG).unwrap()];
    let mut words = ConfigWords::new();
    words
        .set(
            thcon::THCON_SEC0_REG3_Base_address,
            tile_base_units(l1 + 4 * first as u64),
        )
        .unwrap()
        .set(thcon::THCON_SEC0_REG5_Dest_cntx0_address, dst_address(row))
        .unwrap();
    p.extend(config_program(&words));
    p.push(
        backend::stallwait(
            backend::block::UNPACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap(),
    );
    p.push(set_adc_x_unpack(0, count - 1));
    p.push(unpack_instruction());
    p
}

/// [`unpack_datums_to_dst`] with the base taken from `base_gpr` (in
/// [`tile_base_units`], as the header-skipping base of the first datum), not
/// an immediate: the same words for every tile, so a run of tiles is one block
/// the runner repeats (`crate::code::Loop`). With `step`, the GPR holding the
/// distance to the next tile is added to the base first, so the caller sets
/// the base one step back. The unpacker sees the same base and destination,
/// written in the same drained window, as [`unpack_datums_to_dst`] writes them.
pub fn unpack_datums_to_dst_gpr(
    base_gpr: u32,
    step: Option<u32>,
    count: u32,
    row: u32,
) -> Vec<Instruction> {
    use tt_isa::backend::{self, Before};
    assert!(count > 0 && count <= TILE_DATUMS);
    let mut p = vec![backend::wait_for_unpacker0(Before::CONFIG).unwrap()];
    if let Some(stride) = step {
        // `step38_gpr_add`, as the matmul's `gpr_step`.
        p.push(encode::adddmareg(base_gpr, stride, base_gpr).unwrap());
    }
    p.push(gpr_settled());
    p.push(backend::write_word(base_gpr, thcon::THCON_SEC0_REG3_Base_address.addr32()).unwrap());
    let mut words = ConfigWords::new();
    words
        .set(thcon::THCON_SEC0_REG5_Dest_cntx0_address, dst_address(row))
        .unwrap();
    p.extend(config_program(&words));
    p.push(
        backend::stallwait(
            backend::block::UNPACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap(),
    );
    p.push(set_adc_x_unpack(0, count - 1));
    p.push(unpack_instruction());
    p
}

/// Hold the Configuration Unit until this thread's Scalar Unit work is done
/// (C0): a `WRCFG` after it reads what the `ADDDMAREG`s before it wrote. Without
/// it silicon unpacked from a GPR's old value where ttsim did not (card 0,
/// `1792793167`); tt-metal's Blackhole LLK puts the same wait between its GPR
/// writes and the `WRCFG`s that read them (`STALLWAIT(STALL_CFG, THCON)`).
pub fn gpr_settled() -> Instruction {
    use tt_isa::backend::{self, block, cond};
    backend::stallwait(block::CONFIG, cond::SCALAR_OUTSTANDING).unwrap()
}

/// What `l1_dest` is in `THCON_SEC0_REG1_L1_Dest_addr` ([`pack_config`]): for
/// [`pack_tile_from_dst_gpr`]'s GPR.
pub fn pack_dest_units(l1_dest: u64) -> u32 {
    (l1_dest / 16 - 1) as u32
}

/// [`pack_tile_from_dst`] with the destination taken from `dest_gpr` (in
/// [`pack_dest_units`]), stepped first by `step`'s GPR as in
/// [`unpack_datums_to_dst_gpr`]: every word [`pack_tile_from_dst`] writes,
/// that one from the GPR.
pub fn pack_tile_from_dst_gpr(dest_gpr: u32, step: Option<u32>, row: u32) -> Vec<Instruction> {
    pack_tile_from_dst_gpr_as(dest_gpr, step, row, L1Format::Fp32)
}

/// [`pack_tile_from_dst_gpr`] writing `out` to L1: FP32, or BF16 (1,024 two-byte datums, the
/// high half of each `Dst` datum, which [`crate::bf16`]'s quantize has already rounded; as
/// `bf16::compress` packs). ttsim refuses the BF16 pack (`PACR` mode 0x105).
pub fn pack_tile_from_dst_gpr_as(
    dest_gpr: u32,
    step: Option<u32>,
    row: u32,
    out: L1Format,
) -> Vec<Instruction> {
    use tt_isa::backend::{self, Before};
    let mut p = vec![backend::wait_for_packer(Before::CONFIG).unwrap()];
    if let Some(stride) = step {
        p.push(encode::adddmareg(dest_gpr, stride, dest_gpr).unwrap());
    }
    p.push(gpr_settled());
    let dest = thcon::THCON_SEC0_REG1_L1_Dest_addr.addr32();
    p.push(backend::write_word(dest_gpr, dest).unwrap());
    let mut words = ConfigWords::new();
    // Any address: its word is left out below, the GPR's written instead.
    pack_config(&mut words, 16);
    words
        .set(global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset, row)
        .unwrap()
        .set(thcon::THCON_SEC0_REG1_Out_data_format, pack_out_code(out))
        .unwrap();
    for &(addr32, value) in words.words() {
        if addr32 != dest {
            p.extend(backend::set_gpr(SCRATCH_GPR, value).unwrap());
            p.push(backend::write_word(SCRATCH_GPR, addr32).unwrap());
        }
    }
    p.push(tt_isa::sfpu::nop());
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

/// Pack `Dst` rows `row..row + 64` -- one FP32 tile's datums, faces in order,
/// no header -- to `l1_dest`, after whatever pack came before. The packer's
/// configuration is rewritten whole (as the matmul's pack role does per
/// tile), with the `Dst` read offset at `row`: the input address generator
/// adds `DEST_TARGET_REG_CFG_PACK_SEC0_Offset << 4` datums, a row each
/// (`Packers/InputAddressGenerator.md`).
pub fn pack_tile_from_dst(l1_dest: u64, row: u32) -> Vec<Instruction> {
    pack_tile_from_dst_as(l1_dest, row, L1Format::Fp32)
}

/// [`pack_tile_from_dst`] writing `out` to L1 ([`pack_tile_from_dst_gpr_as`]).
pub fn pack_tile_from_dst_as(l1_dest: u64, row: u32, out: L1Format) -> Vec<Instruction> {
    use tt_isa::backend::{self, Before};
    let mut p = vec![backend::wait_for_packer(Before::CONFIG).unwrap()];
    let mut words = ConfigWords::new();
    pack_config(&mut words, l1_dest);
    words
        .set(global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset, row)
        .unwrap()
        .set(thcon::THCON_SEC0_REG1_Out_data_format, pack_out_code(out))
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

/// `THCON_SEC0_REG1_Out_data_format` for a pack of 32-bit `Dst` to `out`: FP32 or BF16 only.
fn pack_out_code(out: L1Format) -> u32 {
    assert!(
        matches!(out, L1Format::Fp32 | L1Format::Bf16),
        "a pack from 32-bit Dst writes FP32 or BF16, not {out:?}"
    );
    out.code().expect("FP32's and BF16's codes are measured")
}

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

/// Unpack the chunk of a BF16 tile image at `l1` ([`bf16_chunk_config`]; `l1` is the slot's start
/// plus 256 bytes a chunk, the header stepped over as for a whole tile) into `SrcA`, handing the
/// bank to the Matrix Unit: `unpack` is the `UNPACR` [`tt_isa::matrix::Banks::unpack_a`] gave.
pub fn unpack_src_chunk(l1: u64, unpack: Instruction) -> Vec<Instruction> {
    use tt_isa::backend::{self, Before};
    let mut p = vec![backend::wait_for_unpacker0(Before::CONFIG).unwrap()];
    let mut words = ConfigWords::new();
    words
        .set(thcon::THCON_SEC0_REG3_Base_address, tile_base_units(l1))
        .unwrap();
    p.extend(config_program(&words));
    p.extend(src_chunk_tail(unpack));
    p
}

/// [`unpack_src_chunk`] with the base from `cur_gpr` (in [`tile_base_units`]), after `adds` --
/// each `(result, right, left)`, `result = left + right` over GPRs, in order -- have set it: the
/// same words for every chunk and tile, as [`unpack_datums_to_dst_gpr`] steps a tile's base.
pub fn unpack_src_chunk_gpr(
    adds: &[(u32, u32, u32)],
    cur_gpr: u32,
    unpack: Instruction,
) -> Vec<Instruction> {
    use tt_isa::backend::{self, Before};
    let mut p = vec![backend::wait_for_unpacker0(Before::CONFIG).unwrap()];
    for &(result, right, left) in adds {
        p.push(encode::adddmareg(result, right, left).unwrap());
    }
    p.push(gpr_settled());
    p.push(backend::write_word(cur_gpr, thcon::THCON_SEC0_REG3_Base_address.addr32()).unwrap());
    p.extend(src_chunk_tail(unpack));
    p
}

fn src_chunk_tail(unpack: Instruction) -> Vec<Instruction> {
    use tt_isa::backend;
    vec![
        backend::stallwait(
            backend::block::UNPACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap(),
        set_adc_x(Unpacker::SrcA, 0, BF16_CHUNK_DATUMS - 1),
        unpack,
    ]
}

/// The optional packer stages of [`tt_isa::packer`], staged together with
/// the shared `Config` words they live in.
///
/// [`pack_config`] leaves the stages as `Config`'s reset state (ReLU off,
/// every datum kept); this is the explicit, checked way to turn one on.
/// The gate is `step112_packer_relu_edge`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PackStages {
    pub relu: tt_isa::packer::PackerRelu,
    pub edge: tt_isa::packer::EdgeMasking,
    /// `ALU_ACC_CTRL_Zero_Flag_disabled_src`, which shares `Config` word 2 with
    /// ReLU, so staging ReLU must say what it should be.
    pub zero_flag_disabled_src: bool,
    /// Write every word of the stages, including the ones ttsim refuses
    /// (`EdgeMasking::apply_all`): silicon, so nothing is left to the last program.
    pub exhaustive: bool,
}

impl PackStages {
    /// Both stages off: what a whole-word write must restore after a gate.
    pub const OFF: Self = Self {
        relu: tt_isa::packer::PackerRelu::OFF,
        edge: tt_isa::packer::EdgeMasking::OFF,
        zero_flag_disabled_src: false,
        exhaustive: false,
    };

    pub fn apply(&self, words: &mut ConfigWords) -> Result<(), tt_isa::packer::PackModeError> {
        self.relu.apply(words, self.zero_flag_disabled_src)?;
        if self.exhaustive {
            self.edge.apply_all(words)
        } else {
            self.edge.apply(words)
        }
    }
}

/// [`pack_tile_from_dst`] with `stages` on: the packer's configuration is
/// rewritten whole, so the stages ride in the same `WRCFG` run.
pub fn pack_tile_from_dst_staged(
    l1_dest: u64,
    row: u32,
    stages: &PackStages,
) -> Result<Vec<Instruction>, tt_isa::packer::PackModeError> {
    use tt_isa::backend::{self, Before};
    let mut p = vec![backend::wait_for_packer(Before::CONFIG).unwrap()];
    let mut words = ConfigWords::new();
    pack_config(&mut words, l1_dest);
    words
        .set(global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset, row)
        .unwrap();
    stages.apply(&mut words)?;
    p.extend(config_program(&words));
    p.push(
        backend::stallwait(
            backend::block::PACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap(),
    );
    p.extend(pack_rows(TILE_DST_ROWS));
    Ok(p)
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

// ---- unpacker input modes: tileize and transpose (M3, D5) --------------------
//
// `tt_isa::unpacker` has the checked field staging; these are the program
// builders `step113_unpacker_modes` gates. Both are UNVERIFIED on Blackhole
// silicon. ttsim models both (tileize with Blackhole's 32-datum input rows;
// transpose on unpacker 0 into `SrcA`) and refuses transpose with
// `UnpackToDst` by name.

/// Unpacker 0 for FP32 into `Dst` reading `datums` datums of a row-major
/// matrix: 32 datums from each input row, the rows `row_stride_bytes` apart
/// (`Tileize_mode`). [`unpack_config`] with the mode staged over it.
pub fn unpack_tileize_config(
    words: &mut ConfigWords,
    descriptor: TileDescriptor,
    l1_base: u64,
    row_stride_bytes: u32,
) -> Result<(), tt_isa::unpacker::UnpackModeError> {
    unpack_config(words, descriptor, l1_base);
    tt_isa::unpacker::stage_tileize(words, row_stride_bytes, 32)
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

// ---- tileize blocks: tiles from row-major rows on the core (row layout, Phase 0) ----
//
// `docs/guide/storage-formats.md`; the gate is `step367_unpack_tilize`. One
// `UNPACR` reads a 32x32 block of a row-major matrix staged in L1 -- 32 datums from
// each of 32 input rows, `row_stride_bytes` apart (`Tileize_mode`, the page's
// `DiscontiguousInputRows`) -- and writes its 1,024 datums contiguously: input row
// `r` becomes destination rows `2r` and `2r + 1`, a row-major block, **not** face
// order. FP32 into `Dst` is step113's path; BF16 into `Dst` (`Dst16b`) and both into
// `SrcA` (the Blackhole "fast tilize" row wrap, `Row &= 63`) are UNVERIFIED on
// silicon until step367's silicon arms have run.

/// Datums one tileize block unpacks: 32 input rows of
/// [`tt_isa::unpacker::BLACKHOLE_ROW_DATUMS`].
pub const TILEIZE_BLOCK_DATUMS: u32 = 1024;

/// Where a tileize block lands.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum TileizeInto {
    /// `UnpackToDst`: FP32 into `Dst32b`, BF16 into `Dst16b` (`DstEncodeBF16`;
    /// ttsim refuses it, divergence row 31). The thread takes [`thread_config`].
    Dst,
    /// `SrcA` rows 0..64 of the unpacker's bank: FP32 as TF32, BF16 as BF16. The
    /// thread takes [`src_thread_config`].
    SrcA,
}

/// Why a tileize block was refused, before any configuration word was written.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum TileizeError {
    /// Rows are FP32 or BF16 only: BFP8's shared exponents do not follow the
    /// stride, BFP2/4 are `UndefinedBehavior`, and the other codes are unmeasured.
    Format(L1Format),
    /// The block's first datum must be 16-byte aligned (the page requires it of
    /// tileize) and at least one header's 16 bytes into L1 (the unpacker reads
    /// from `(Base_address + 1) * 16`).
    NotAligned { first: u64 },
    /// The row stride: a multiple of 16 bytes, non-zero, at most
    /// [`tt_isa::unpacker::MAX_ROW_STRIDE_BYTES`].
    Mode(tt_isa::unpacker::UnpackModeError),
}

impl From<tt_isa::unpacker::UnpackModeError> for TileizeError {
    fn from(e: tt_isa::unpacker::UnpackModeError) -> Self {
        TileizeError::Mode(e)
    }
}

fn tileize_first(first: u64) -> Result<u64, TileizeError> {
    if first < 16 || first % 16 != 0 {
        return Err(TileizeError::NotAligned { first });
    }
    // The base names one header before the datum it reads first.
    Ok(first - 16)
}

/// Unpacker 0 configured for 32x32 blocks of a row-major `format` matrix whose
/// rows are `row_stride_bytes` apart, into `into`, the first block's datum (0, 0)
/// at L1 address `first` (header-free). Each block after is
/// [`unpack_tileize_block_to_dst`] or [`unpack_tileize_block_to_srca`].
///
/// Every check -- the format, `first`'s alignment, and the stride (a multiple of
/// 16 bytes, non-zero, at most 65,520) -- runs before `words` is touched, so a
/// refused block leaves no partial configuration behind. Does not touch the
/// Matrix Unit's `ALU_ACC_CTRL` (a `SrcA` block's reader sets it).
pub fn unpack_tileize_block_config(
    words: &mut ConfigWords,
    format: L1Format,
    into: TileizeInto,
    first: u64,
    row_stride_bytes: u32,
) -> Result<(), TileizeError> {
    let bits = match format {
        L1Format::Fp32 => 32,
        L1Format::Bf16 => 16,
        other => return Err(TileizeError::Format(other)),
    };
    let l1_base = tileize_first(first)?;
    // The stride's check, on scratch words: `words` is written only once it passes.
    tt_isa::unpacker::stage_tileize(&mut ConfigWords::new(), row_stride_bytes, bits)?;
    let code = format.code().expect("FP32's and BF16's codes are measured");
    let descriptor = flat_descriptor(TILEIZE_BLOCK_DATUMS).with_in_data_format_raw(code);
    match into {
        TileizeInto::Dst => {
            unpack_config(words, descriptor, l1_base);
            words
                .set(thcon::THCON_SEC0_REG2_Out_data_format, code)
                .unwrap();
        }
        TileizeInto::SrcA => {
            // FP32 into `Src` is `UndefinedBehavior`: TF32 is the 32-bit row's `Src` form.
            let out = match format {
                L1Format::Fp32 => L1Format::Tf32.code().expect("TF32's code is measured"),
                _ => code,
            };
            unpack_src_config(words, Unpacker::SrcA, descriptor, l1_base, out);
        }
    }
    tt_isa::unpacker::stage_tileize(words, row_stride_bytes, bits)?;
    Ok(())
}

/// One tileize block into `Dst` rows `row..row + 64` (FP32; `Dst16b` rows for
/// BF16), its datum (0, 0) at `first`, after whatever unpack came before
/// ([`unpack_datums_to_dst`]'s drained retarget of base and destination).
pub fn unpack_tileize_block_to_dst(first: u64, row: u32) -> Result<Vec<Instruction>, TileizeError> {
    let l1_base = tileize_first(first)?;
    Ok(unpack_datums_to_dst(l1_base, 0, TILEIZE_BLOCK_DATUMS, row))
}

/// One tileize block into `SrcA` rows 0..64 of the unpacker's bank, its datum
/// (0, 0) at `first`; `hand_over` flips the bank to the Matrix Unit
/// (`FlipSrc`). The retarget is [`unpack_datums_to_dst`]'s, with the `Src`
/// path's `SETADCXX` and `UNPACR`.
pub fn unpack_tileize_block_to_srca(
    first: u64,
    hand_over: bool,
) -> Result<Vec<Instruction>, TileizeError> {
    use tt_isa::backend::{self, Before};
    let l1_base = tileize_first(first)?;
    let mut p = vec![backend::wait_for_unpacker0(Before::CONFIG).unwrap()];
    let mut words = ConfigWords::new();
    words
        .set(
            thcon::THCON_SEC0_REG3_Base_address,
            tile_base_units(l1_base),
        )
        .unwrap()
        .set(thcon::THCON_SEC0_REG5_Dest_cntx0_address, DST_BASE)
        .unwrap();
    p.extend(config_program(&words));
    p.push(
        backend::stallwait(
            backend::block::UNPACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap(),
    );
    p.push(set_adc_x(Unpacker::SrcA, 0, TILEIZE_BLOCK_DATUMS - 1));
    p.push(unpack_src_instruction(Unpacker::SrcA, hand_over));
    Ok(p)
}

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
