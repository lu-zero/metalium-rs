//! The packer's configuration and `PACR`s for flat rows of FP32 `Dst`, and its optional stages.

use super::{state_id, thread_entry};
use tt_isa::backend::ConfigWords;
use tt_isa::cfg::generated::{alu, global, pack0, thcon, thread};
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::tile::L1Format;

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

/// `SETADCXX` for the packer channels (`PK`), which set the `Dst` datum range.
pub fn set_adc_x_pack(first: u32, last: u32) -> Instruction {
    encode::Setadcxx::ZERO
        .pk(1)
        .x0_val(first)
        .x1_val(last)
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
