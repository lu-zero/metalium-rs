//! What a matmul kernel's unpack and math roles start from: operands staged in `Src`, the unpack
//! role's configuration, and the math role's RWCs and address modifiers.

use crate::datapath::{
    config_program, flat_descriptor, src_thread_config, state_id, thread_entry, unpack_src_config,
    Unpacker,
};
use tt_isa::backend::ConfigWords;
use tt_isa::cfg::generated::{alu, thread};
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::tile::{L1Format, TileImage};

/// Datums in one `Src` or `Dst` row.
pub const ROW: usize = 16;
/// Where `SrcA` operands sit: row 0, straight from the start of their L1 run.
///
/// It was row 16, with sixteen rows of zeros staged ahead of every operand,
/// from when a datum seemed to land four columns late (divergence rows 30 and
/// 35, both our tile-header off-by-one). With that fixed, row 0 passes on ttsim
/// and both cards, and a tile's faces can be unpacked as they sit in L1. Row 8
/// is still refused by ttsim (row 41).
pub const SRC_A_ROW: usize = 0;
/// Where `SrcB` operands sit; row 0, as `SrcA`.
pub const SRC_B_ROW: usize = 0;
/// `OutDataFormat` TF32: what FP32 in L1 becomes in `Src`.
pub const TF32_CODE: u32 = 4;

/// Stage `rows` as a flat FP32 run that lands at `Src` row `src_row`, column
/// 0: `src_row` rows of zeros, then the operand. Returns the image and its
/// datum count.
pub fn stage_operand(src_row: usize, rows: &[[f32; 16]]) -> (Vec<u8>, u32) {
    let mut datums = vec![0u32; src_row * ROW];
    datums.extend(rows.iter().flatten().map(|v| v.to_bits()));
    let n = datums.len() as u32;
    let image = TileImage::new(flat_descriptor(n), L1Format::Fp32).unwrap();
    let mut staged = vec![0u8; image.total_bytes()];
    for (i, d) in datums.iter().enumerate() {
        let off = image.datum_bit_offset(i) / 8;
        staged[off..off + 4].copy_from_slice(&d.to_le_bytes());
    }
    (staged, n)
}

/// Where the two operands of a block are staged, and how many datums each is.
#[derive(Copy, Clone, Debug)]
pub struct Operands {
    pub a_addr: u64,
    pub na: u32,
    pub b_addr: u64,
    pub nb: u32,
    /// `OutDataFormat` for both unpackers.
    pub out: u32,
}

/// The unpack role's configuration: its `ThreadConfig`, both unpackers'
/// `Config`, and FP32 `Dst` with `Zero_Flag_disabled_src` clear (the other
/// setting is the "keep SrcB denormals" mode `MVMUL.md` says must not be used).
pub fn unpack_prelude(op: Operands) -> Vec<Instruction> {
    let mut p = src_thread_config();
    let mut words = ConfigWords::new();
    unpack_src_config(
        &mut words,
        Unpacker::SrcA,
        flat_descriptor(op.na),
        op.a_addr,
        op.out,
    );
    unpack_src_config(
        &mut words,
        Unpacker::SrcB,
        flat_descriptor(op.nb),
        op.b_addr,
        op.out,
    );
    words.set(alu::ALU_ACC_CTRL_Fp32_enabled, 1).unwrap();
    words
        .set(alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 0)
        .unwrap();
    p.extend(config_program(&words));
    p
}

static PROBE_LATE_MATH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static PROBE_CLEAR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `nops` ahead of the math role of the one-tile conversions (`bfp`, `bf16`, `fp16`): a math thread
/// that starts late, as one does on the card now and then. With `clear`, those whose tile is
/// unpacked to `Dst` clear it as they start, as they once did: the gate's control. Gates only
/// (`step94_bfp_storage`).
#[doc(hidden)]
pub fn probe_late_math(nops: u32, clear: bool) {
    PROBE_LATE_MATH.store(nops, std::sync::atomic::Ordering::Relaxed);
    PROBE_CLEAR.store(clear, std::sync::atomic::Ordering::Relaxed);
}

/// The start of a one-tile conversion's math role: [`math_prelude`], or, where the unpacker writes
/// `Dst` itself (`to_dst`), [`math_setup`].
pub(crate) fn conversion_math(to_dst: bool) -> Vec<Instruction> {
    let nops = PROBE_LATE_MATH.load(std::sync::atomic::Ordering::Relaxed);
    let mut p = vec![tt_isa::sfpu::nop(); nops as usize];
    p.extend(
        match to_dst && !PROBE_CLEAR.load(std::sync::atomic::Ordering::Relaxed) {
            true => math_setup(),
            false => math_prelude(),
        },
    );
    p
}

/// [`math_setup`], and all of `Dst` cleared. For a kernel that unpacks to `Src`, or whose unpack
/// role waits for the clear before it loads `Dst`: nothing else keeps the two threads in order at
/// the start of a run, and a math role a few cycles late clears what was just unpacked.
pub fn math_prelude() -> Vec<Instruction> {
    let mut p = math_setup();
    // All of `Dst`: mode 3 is `CLR_ALL` in LLK's encoding too (row 40).
    // (mode, use_dst32b, addr_mod, imm10)
    p.push(encode::zeroacc(3, 0, 0, 0).unwrap());
    p
}

/// The math role's setup: address modifiers, fidelity phase 0 and the RWCs
/// pointed at the operands. `Dst` is left as it is, so this is what a kernel whose
/// unpack role writes `Dst` starts with (a whole tile's unpack needs no clear).
///
/// Address modifier 0 moves nothing; 1 advances the fidelity phase only (with
/// the measured Blackhole `AddrMod` position; divergence row 42). These are the
/// *math* thread's `ThreadConfig` and counters, so they are set there.
pub(crate) fn math_setup() -> Vec<Instruction> {
    let mut p = vec![state_id()];
    p.push(thread_entry(thread::ADDR_MOD_AB_SEC0_SrcAIncr, 0));
    p.push(thread_entry(thread::ADDR_MOD_DST_SEC0_DestIncr, 0));
    p.push(thread_entry(thread::ADDR_MOD_AB_SEC1_SrcAIncr, 0));
    p.push(thread_entry(thread::ADDR_MOD_DST_SEC1_FidelityIncr, 1));
    p.extend(math_addr_mods());
    p.push(thread_entry(thread::FIDELITY_BASE_Phase, 0));
    // `SrcAVal` is four bits; a row of 16 or more would take a second
    // `SETRWC` with `SrcACr` (`SETRWC.md`: `if (SrcACr) SrcAVal += RWC.SrcA_Cr`).
    const _: () = assert!(SRC_A_ROW < 16 && SRC_B_ROW < 16);
    p.push(
        encode::Setrwc::ZERO
            .src_a(1)
            .src_a_val(SRC_A_ROW as u32)
            .src_b(1)
            .src_b_val(SRC_B_ROW as u32)
            .dst(1)
            .dst_val(0)
            .fidelity(1)
            .encode()
            .unwrap(),
    );
    p
}

/// The math role's address modifiers for the matmul's `MVMUL`s (`RWCs.md`,
/// `ApplyAddrMod`; Blackhole's `MVMUL` takes a three-bit `AddrMod`,
/// divergence row 42). Each `MVMUL` names its `Dst` row within an `fi`, and
/// only plain increments move the counters:
///
/// * [`MATH_AM_PHASE`] (1): the next fidelity phase;
/// * [`MATH_AM_HALF`] (2): the end of a group's first `SrcB` half -- phase
///   back to 0, `SrcB` on eight rows;
/// * [`MATH_AM_GROUP`] (3): the end of a group, but an `fi`'s last -- phase
///   and `SrcB` back to 0;
/// * [`MATH_AM_FI`] (4): the end of an `fi` -- phase and `SrcB` back to 0,
///   `Dst` on 32 rows (two faces), the next `fi`'s base.
///
/// 0 moves nothing, as before.
pub const MATH_AM_PHASE: u32 = 1;
pub const MATH_AM_HALF: u32 = 2;
pub const MATH_AM_GROUP: u32 = 3;
pub const MATH_AM_FI: u32 = 4;

fn math_addr_mods() -> Vec<Instruction> {
    use tt_isa::backend::ThreadConfigEntry as E;
    let ab = |srcb_incr: u16,
              srcb_clear: u16,
              fields: (
        tt_isa::cfg::ThreadConfigField,
        tt_isa::cfg::ThreadConfigField,
    )| {
        E::zeroed(fields.0.addr32())
            .set(fields.0, srcb_incr)
            .unwrap()
            .set(fields.1, srcb_clear)
            .unwrap()
            .encode()
            .unwrap()
    };
    // (DestIncr, DestCR, FidelityClear)
    let dst = |incr: u16,
               cr: u16,
               fclear: u16,
               f: (
        tt_isa::cfg::ThreadConfigField,
        tt_isa::cfg::ThreadConfigField,
        tt_isa::cfg::ThreadConfigField,
    )| {
        E::zeroed(f.0.addr32())
            .set(f.0, incr)
            .unwrap()
            .set(f.1, cr)
            .unwrap()
            .set(f.2, fclear)
            .unwrap()
            .encode()
            .unwrap()
    };
    use thread::*;
    vec![
        // 2: end of a first half.
        ab(
            8,
            0,
            (ADDR_MOD_AB_SEC2_SrcBIncr, ADDR_MOD_AB_SEC2_SrcBClear),
        ),
        dst(
            0,
            0,
            1,
            (
                ADDR_MOD_DST_SEC2_DestIncr,
                ADDR_MOD_DST_SEC2_DestCR,
                ADDR_MOD_DST_SEC2_FidelityClear,
            ),
        ),
        // 3: end of a group.
        ab(
            0,
            1,
            (ADDR_MOD_AB_SEC3_SrcBIncr, ADDR_MOD_AB_SEC3_SrcBClear),
        ),
        dst(
            0,
            0,
            1,
            (
                ADDR_MOD_DST_SEC3_DestIncr,
                ADDR_MOD_DST_SEC3_DestCR,
                ADDR_MOD_DST_SEC3_FidelityClear,
            ),
        ),
        // 4: end of an `fi`, the base on two faces.
        ab(
            0,
            1,
            (ADDR_MOD_AB_SEC4_SrcBIncr, ADDR_MOD_AB_SEC4_SrcBClear),
        ),
        dst(
            32,
            0,
            1,
            (
                ADDR_MOD_DST_SEC4_DestIncr,
                ADDR_MOD_DST_SEC4_DestCR,
                ADDR_MOD_DST_SEC4_FidelityClear,
            ),
        ),
    ]
}
