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

mod dst_tile;
mod pack;
mod packed_formats;
mod reset;
mod row_pack;
mod tileize;
mod unpack;

use tt_isa::backend::{ConfigWords, ThreadConfigEntry};
use tt_isa::cfg::generated::thread;
use tt_isa::isa::Instruction;
use tt_isa::tile::{L1Format, TileDescriptor, TileImage};

pub use dst_tile::{
    dst_address, gpr_settled, pack_dest_units, pack_tile_from_dst, pack_tile_from_dst_as,
    pack_tile_from_dst_gpr, pack_tile_from_dst_gpr_as, pack_tile_from_dst_staged, tile_descriptor,
    tile_unpack_config, unpack_datums_to_dst, unpack_datums_to_dst_gpr, unpack_tile_to_dst,
    TILE_DATUMS, TILE_DST_ROWS,
};
pub use pack::{
    pack_config, pack_instruction, pack_rows, pack_rows_items, set_adc_x_pack, PackStages,
    DST_ROW_BYTES, PACK_ADDR_MOD_NEXT_GROUP,
};
pub use packed_formats::{
    bf16_chunk_config, bf16_code, bf16_flat_descriptor, bfp8_tile_config, pack_bf16_dst16_config,
    pack_bf16_tile_from_dst16, staged_bf16_image, unpack_bf16_config, unpack_src_chunk,
    unpack_src_chunk_gpr, BF16_CHUNK_DATUMS,
};
pub use reset::{
    empty_flag_stack, release_semaphores, src_feeder, thread_state_reset, vector_unit_registers,
    vector_unit_reset,
};
pub use row_pack::{
    pack_face_order_body, pack_face_order_config, pack_face_order_config_as,
    pack_face_order_from_row_major, pack_rows_untilized, pack_rows_untilized_body,
    pack_rows_untilized_config, pack_with_config, PackRowsError, DST32_ROWS,
    MAX_PACK_OUT_STRIDE_BYTES, PACK_CHUNK_MAX_TILES, TILE_BYTES, TILE_ROW_BYTES,
};
pub use tileize::{
    unpack_tileize_block_config, unpack_tileize_block_to_dst, unpack_tileize_block_to_srca,
    unpack_tileize_config, TileizeError, TileizeInto, TILEIZE_BLOCK_DATUMS,
};
pub use unpack::{
    clear_unpacker0_adcs, set_adc_x, set_adc_x_unpack, slot_base_units, src_thread_config,
    thread_config, tile_base_units, unpack_config, unpack_instruction, unpack_src_config,
    unpack_src_instruction, unpack_src_transposed_config, Unpacker,
};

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
