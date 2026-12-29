//! Whole tiles between L1 and `Dst`, at a fixed address or one stepped in a GPR.

use super::pack::{pack_config, pack_rows, PackStages};
use super::unpack::{set_adc_x_unpack, tile_base_units, unpack_config, unpack_instruction};
use super::{config_program, flat_descriptor, SCRATCH_GPR};
use tt_isa::backend::ConfigWords;
use tt_isa::cfg::generated::{global, thcon};
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::tile::{L1Format, TileDescriptor};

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
pub(super) fn pack_out_code(out: L1Format) -> u32 {
    assert!(
        matches!(out, L1Format::Fp32 | L1Format::Bf16),
        "a pack from 32-bit Dst writes FP32 or BF16, not {out:?}"
    );
    out.code().expect("FP32's and BF16's codes are measured")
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
