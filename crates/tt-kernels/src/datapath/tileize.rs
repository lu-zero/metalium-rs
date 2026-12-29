//! The unpacker's tileize mode: tiles from row-major rows on the core.

use super::dst_tile::unpack_datums_to_dst;
use super::unpack::{
    set_adc_x, tile_base_units, unpack_config, unpack_src_config, unpack_src_instruction, Unpacker,
};
use super::{config_program, flat_descriptor, DST_BASE};
use tt_isa::backend::ConfigWords;
use tt_isa::cfg::generated::thcon;
use tt_isa::isa::Instruction;
use tt_isa::tile::{L1Format, TileDescriptor};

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
