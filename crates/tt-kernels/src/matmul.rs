//! The Matrix Unit datapath, shared by the matmul gates: `Src` staging, the
//! unpack role's configuration, and the math role's RWC and address-modifier
//! setup.
//!
//! Established one block at a time by `tests/step9_matmul.rs`; it lives here so
//! the tile and multi-tile gates build on the same configuration rather than on
//! a copy of it.

use tt_isa::backend::ConfigWords;
use tt_isa::cfg::generated::{alu, thread};
use tt_isa::format::{Src, SrcType, TileFormat};
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::tile::{L1Format, TileImage};

use crate::datapath::{
    config_program, flat_descriptor, src_thread_config, state_id, thread_entry, unpack_src_config,
    Unpacker,
};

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

// --- Whole tiles --------------------------------------------------------------

use crate::loops::Item;
use tt_isa::backend::{self, Before};
use tt_isa::cfg::generated::thcon;
use tt_isa::frontend::mop::MopConfig;
use tt_isa::matrix::{Banks, Loaded};
use tt_isa::sync::{self, Semaphore, Unit};
use tt_isa::tile::TileDescriptor;

pub mod weight_stream;

/// The matmul's names for the two semaphores its math and pack roles hand
/// `Dst` over with, as its plan assigned them. The semaphores themselves are
/// ordinary `crate::l1` declarations, as any kernel's are -- a starting value
/// and a live range -- and what a run initialises comes from the plan
/// ([`Layout::init`]), so nothing here is special to a matmul but which is
/// which.
///
/// `ready` is math -> pack, "`Dst` holds a finished output tile"; `free` is
/// pack -> math, "the packer has finished reading `Dst`; it may be cleared",
/// and starts at one, so the first output tile does not wait.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct MatmulSemaphores {
    pub ready: Semaphore,
    pub free: Semaphore,
}

impl MatmulSemaphores {
    /// Declare the pair in `req`, live in `live`: `ready` starting at zero
    /// and `free` at one. A run leaves both where they started -- each `ready`
    /// posted is taken, and `free` is taken and given back once per output
    /// tile -- which is what lets a resident tile skip the setup run between
    /// matmuls (`Kernel::restores_semaphores`).
    pub fn declare(
        req: &mut crate::l1::Requirements,
        live: std::ops::Range<u32>,
    ) -> (crate::l1::Sem, crate::l1::Sem) {
        (
            req.semaphore("matmul Dst ready", 0, live.clone()),
            req.semaphore("matmul Dst free", 1, live),
        )
    }

    /// The pair as `plan` placed it.
    pub fn planned(
        plan: &crate::l1::Plan,
        (ready, free): (crate::l1::Sem, crate::l1::Sem),
    ) -> Self {
        MatmulSemaphores {
            ready: plan.semaphore(ready),
            free: plan.semaphore(free),
        }
    }

    /// The pair where `l1` placed them ([`MatmulSemaphores::declare`]'s names).
    pub fn placed(l1: &crate::l1::Placed) -> Self {
        MatmulSemaphores {
            ready: l1.semaphore("matmul Dst ready"),
            free: l1.semaphore("matmul Dst free"),
        }
    }

    /// The pair, and their initialisation, for a matmul that is the whole of
    /// a tile's work: a plan of nothing else.
    pub fn alone() -> (Self, Vec<crate::runtime::SemaphoreInit>) {
        let mut req = crate::l1::Requirements::new(1);
        let sems = Self::declare(&mut req, 0..1);
        let plan = req
            .plan(crate::l1::arena())
            .expect("two semaphores always fit");
        (Self::planned(&plan, sems), plan.semaphore_init())
    }
}

/// One output tile: the `(A, B)` tile-image pairs it accumulates, in order, and
/// where its 1024 datums are packed.
#[derive(Clone, Debug)]
pub struct OutputTile {
    pub pairs: Vec<(u64, u64)>,
    pub out: u64,
}

/// The unpacker's view of a `tt_layout::Layout::tt_metal_32x32` tile in
/// `format`: four 16x16 faces, one per `Z` plane.
///
/// `ZDim` sits in descriptor word 1, which ttsim models; words 2 and 3 stay
/// zero (divergence row 29).
pub fn tile_descriptor(format: L1Format) -> TileDescriptor {
    TileDescriptor::zeroed()
        .with_x_dim(16)
        .with_y_dim(16)
        .with_z_dim(4)
        .with_is_uncompressed(true)
        .with_in_data_format_raw(format.code().expect("only measured format codes"))
}

/// `OutDataFormat` BF16 (divergence row H).
pub const BF16_CODE: u32 = 5;

/// Datums in one face.
pub const FACE_DATUMS: u32 = 256;
/// `Dst` rows one 32x32 FP32 output tile occupies: four faces of sixteen.
pub const TILE_DST_ROWS: u32 = 64;

/// GPRs the matmul's unpack role steps its tiles with: each operand's base
/// address (in `tile_base_units`) and its stride from one pair to the next.
/// Clear of `datapath::SCRATCH_GPR`, the only other GPR a kernel uses.
pub(crate) const A_BASE_GPR: u32 = 24;
pub(crate) const B_BASE_GPR: u32 = 25;
pub(crate) const A_STRIDE_GPR: u32 = 26;
pub(crate) const B_STRIDE_GPR: u32 = 27;

/// The constant step from each tile pair to the next, in bytes, if there is
/// one: `(da, db)`, both non-negative multiples of the tile alignment. One
/// pair has none to need.
fn even_strides(pairs: &[(u64, u64)]) -> Option<(u64, u64)> {
    if pairs.len() < 2 {
        return None;
    }
    let step = |i: usize| {
        let (a0, b0) = pairs[i];
        let (a1, b1) = pairs[i + 1];
        Some((a1.checked_sub(a0)?, b1.checked_sub(b0)?))
    };
    let first = step(0)?;
    let align = TileImage::ALIGNMENT as u64;
    if first.0 % align != 0 || first.1 % align != 0 {
        return None;
    }
    (1..pairs.len() - 1)
        .all(|i| step(i) == Some(first))
        .then_some(first)
}

/// Fewest pairs a run of [`even_runs`] may hold for a kernel to step by runs rather than
/// retarget every pair.
const MIN_EVEN_RUN: usize = 4;

/// `pairs` cut into maximal runs each evenly spaced as [`even_strides`] needs: `(first, length,
/// (da, db))`, a run of one taking a zero step.
fn even_runs(pairs: &[(u64, u64)]) -> Vec<(usize, usize, (u64, u64))> {
    let mut runs = Vec::new();
    let mut start = 0;
    while start < pairs.len() {
        let mut end = start + 1;
        let mut stride = (0, 0);
        if end < pairs.len() {
            if let Some(s) = even_strides(&pairs[start..=end]) {
                stride = s;
                while end + 1 < pairs.len() && even_strides(&pairs[end..=end + 1]) == Some(s) {
                    end += 1;
                }
                end += 1;
            }
        }
        runs.push((start, end - start, stride));
        start = end;
    }
    runs
}

/// [`retarget`] to the pair `(a_tile, b_tile)`, with each base and its stride
/// left in the GPRs [`gpr_step`] adds: `SETDMAREG`s, then the bases written
/// to the unpackers.
fn gpr_retarget(a_tile: u64, b_tile: u64, da: u64, db: u64) -> Vec<Instruction> {
    let units = |x: u64| crate::datapath::tile_base_units(x);
    let mut p = vec![
        backend::wait_for_unpacker0(Before::CONFIG).unwrap(),
        backend::wait_for_unpacker1(Before::CONFIG).unwrap(),
    ];
    for (gpr, v) in [
        (A_BASE_GPR, units(a_tile)),
        (B_BASE_GPR, units(b_tile)),
        (A_STRIDE_GPR, units(da)),
        (B_STRIDE_GPR, units(db)),
    ] {
        p.extend(backend::set_gpr(gpr, v).unwrap());
    }
    p.extend(write_bases());
    p
}

/// Both bases from their GPRs into the unpackers' configuration, and the
/// separation `WRCFG.md` asks for before an unpack reads it. `A` is in0 and
/// goes to `SrcB` (unpacker 1, `THCON_SEC1`); `B` to `SrcA` (`THCON_SEC0`).
pub(crate) fn write_bases() -> [Instruction; 4] {
    [
        backend::write_word(A_BASE_GPR, thcon::THCON_SEC1_REG3_Base_address.addr32()).unwrap(),
        backend::write_word(B_BASE_GPR, thcon::THCON_SEC0_REG3_Base_address.addr32()).unwrap(),
        tt_isa::sfpu::nop(),
        backend::stallwait(
            backend::block::UNPACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap(),
    ]
}

/// On to the next tile pair: once both unpackers have drained, each base
/// plus its stride (`ADDDMAREG`, `step38_gpr_add`), settled and written back. The same
/// nine words every pair.
pub(crate) fn gpr_step() -> Vec<Instruction> {
    let mut p = vec![
        backend::wait_for_unpacker0(Before::CONFIG).unwrap(),
        backend::wait_for_unpacker1(Before::CONFIG).unwrap(),
        encode::adddmareg(A_BASE_GPR, A_STRIDE_GPR, A_BASE_GPR).unwrap(),
        encode::adddmareg(B_BASE_GPR, B_STRIDE_GPR, B_BASE_GPR).unwrap(),
        // A `WRCFG` may read a GPR's old value while the sum is still being made (`ScalarUnit.md`).
        crate::datapath::gpr_settled(),
    ];
    p.extend(write_bases());
    p
}

/// A probe only (`silicon_probe_pair_cost`): each unpacker's `Throttle_mode` in a product's
/// `Src` configuration, unpacker 0 (`B`, into `SrcA`) in the low byte and unpacker 1 (`A`, into
/// `SrcB`) in the next; 0 (the default) is x1, 16 bytes a cycle from L1, and 1 and 2 ask for x2
/// and x4 (`UNPACR_Regular.md`, "Performance").
/// Process-wide, set before any product's programs are built.
static PROBE_THROTTLE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[doc(hidden)]
pub fn probe_throttle(unpacker0: u32, unpacker1: u32) {
    PROBE_THROTTLE.store(
        unpacker0 | unpacker1 << 8,
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// A probe only (`probe_pair_src_rows`): set unpacker 0's `REG1_ovrd_default_throttle_mode`, which
/// Wormhole's `UNPACR_Regular.md` says Blackhole's unpacker 0 needs for its `Throttle_mode` to count
/// (else x4, x8 for 8-bit data). The bit shares `Config` word 70 with packer 0's own
/// configuration (`THCON_SEC0_REG1`), so the pack role writes it with the rest of that word
/// ([`with_throttle_override`]): an unpack-side write would clear the packer's formats. Unpacker 1's
/// (word 118) ttsim refuses. Process-wide, set before any product's programs are built.
static PROBE_THROTTLE_OVERRIDE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[doc(hidden)]
pub fn probe_throttle_override(on: bool) {
    PROBE_THROTTLE_OVERRIDE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The packer's configuration `pw` with [`PROBE_THROTTLE_OVERRIDE`]'s bit when it is on.
fn with_throttle_override(pw: &mut ConfigWords) {
    if PROBE_THROTTLE_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        pw.set(thcon::THCON_SEC0_REG1_ovrd_default_throttle_mode, 1)
            .unwrap();
    }
}

/// A probe only (`silicon_probe_performance_contract`, roadmap W1): a continuing K chunk's unpack
/// role skips reloading its priors into `Dst` (the `UnpackToDst` and the `Config` switches either
/// side of it) but keeps the handshake with the math role (`cleared`, then `loaded`), so the
/// protocol is unchanged and only the reload's work leaves. The products are **wrong** (each chunk
/// adds to whatever `Dst` held); only their time means anything: the most packer L1 accumulation
/// (the packer adding each chunk's partial to L1, no reload) could save. Process-wide, set before
/// any product's programs are built (the program caches do not key on it).
static PROBE_SKIP_RELOAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[doc(hidden)]
pub fn probe_skip_reload(on: bool) {
    PROBE_SKIP_RELOAD.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn skip_reload() -> bool {
    PROBE_SKIP_RELOAD.load(std::sync::atomic::Ordering::Relaxed)
}

/// A probe only (`docs/guide/matmul.md`): in the subblocked block kernel
/// every `B` tile of a subblock's `K` step unpacks the subblock's first column, with no base
/// rewrite between them (the wait for the unpacker, the add, the settle, the `WRCFG`, the `NOP`
/// and the stall each further tile takes today). The products are **wrong**; every read stays in
/// the block's own `B` half. Only the time means anything: the most an address counter stepping
/// `B`'s tiles could save. Process-wide, set before any product's programs are built (the
/// program caches do not key on it).
static PROBE_ONE_B_COLUMN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[doc(hidden)]
pub fn probe_one_b_column(on: bool) {
    PROBE_ONE_B_COLUMN.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn one_b_column() -> bool {
    PROBE_ONE_B_COLUMN.load(std::sync::atomic::Ordering::Relaxed)
}

/// A negative control only (`step241::a_half_whole_srcb_unpack_is_another_product`, roadmap W1):
/// an order that holds `A` whole in `SrcB` unpacks only its first face row (512 datums) even where
/// both are live, so `SrcB` rows 32-63 keep whatever they held and the second face row's outputs
/// are **wrong**. It shows a gate's forced order takes the whole `SrcB` unpack. Process-wide, set
/// before any product's programs are built (the program caches do not key on it).
static PROBE_HALF_WHOLE_SRCB: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[doc(hidden)]
pub fn probe_half_whole_srcb(on: bool) {
    PROBE_HALF_WHOLE_SRCB.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn half_whole_srcb() -> bool {
    PROBE_HALF_WHOLE_SRCB.load(std::sync::atomic::Ordering::Relaxed)
}

/// A negative control only (`step204::a_bf16_row_relayed_at_fp32_strides_is_another_product`,
/// roadmap W1): a packed row's pairs ([`packed_a_pairs`]) step by FP32's 64-byte face rows whatever
/// `A`'s format, so a BF16 row's `K` tile `kk` is unpacked from the wrong place and the product is
/// **wrong**. It shows the gate reads a BF16 row at its own strides. Process-wide, set before any
/// product's programs are built (the program caches do not key on it).
static PROBE_FP32_ROW_STRIDES: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[doc(hidden)]
pub fn probe_fp32_row_strides(on: bool) {
    PROBE_FP32_ROW_STRIDES.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Point both unpackers at a new pair of tile images, between `UNPACR`s.
///
/// `REG3_Base_address` is sampled by the unpacker, so the previous unpack on
/// each must have drained first, and the next must not start before the write
/// has landed (`WRCFG` is not visible for two cycles, `ConfigurationUnit.md`).
fn retarget(a_tile: u64, b_tile: u64) -> Vec<Instruction> {
    let mut p = vec![
        backend::wait_for_unpacker0(Before::CONFIG).unwrap(),
        backend::wait_for_unpacker1(Before::CONFIG).unwrap(),
    ];
    let mut words = ConfigWords::new();
    // `A` is in0 and goes to `SrcB`; `B` is in1 and goes to `SrcA`, as in LLK.
    words
        .set(
            thcon::THCON_SEC1_REG3_Base_address,
            crate::datapath::tile_base_units(a_tile),
        )
        .unwrap()
        .set(
            thcon::THCON_SEC0_REG3_Base_address,
            crate::datapath::tile_base_units(b_tile),
        )
        .unwrap();
    p.extend(config_program(&words));
    p.push(
        backend::stallwait(
            backend::block::UNPACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap(),
    );
    p
}

/// The three role programs of one 32x32 output tile, `C = sum over k of
/// A_k @ B_k`, for the `in_fmt` tile images at `pairs[k] = (A_k, B_k)`,
/// converted to `out_fmt` in `Src`, packed as FP32 in
/// sixty-four contiguous `Dst` rows -- the output tile's four faces in order,
/// without a header -- to `out`.
///
/// Output face `(i, j)` lives in `Dst` rows `16 * (2i + j)..`; for each `k` it
/// takes `A_k` face `(i, k')` into `SrcB` and `B_k` face `(k', j)` into `SrcA`,
/// `k' = 0, 1`, and two `MVMUL`s, one per eight-row half of `SrcB`. That is
/// sixteen unpack pairs per `k` through two banks each, so the roles must run
/// concurrently (`harness::Run::concurrent` with the plan's `Layout::init`).
pub fn tile_roles(
    pairs: &[(u64, u64)],
    sems: MatmulSemaphores,
    in_fmt: L1Format,
    out_fmt: u32,
    fidelity: Fidelity,
    out: u64,
) -> [Vec<Instruction>; 3] {
    matmul_roles(
        &[OutputTile {
            pairs: pairs.to_vec(),
            out,
        }],
        sems,
        in_fmt,
        out_fmt,
        fidelity,
    )
}

/// How many of the Matrix Unit's four fidelity phases each `MVMUL` block runs
/// (`MatrixUnit.md`; LLK's `MathFidelity`).
///
/// Phase `p` multiplies one slice of `SrcA`'s mantissa by one slice of `SrcB`'s,
/// and the four together are the whole product: [`Fidelity::HiFi4`] is exact
/// wherever the `Src` values and their FP32 sums are, and [`Fidelity::Lo`] keeps
/// only the high slices -- exact for operands with at most seven significant bits
/// in `A` and five in `B`, and otherwise the least precise product on offer.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Fidelity {
    /// Phase 0 only.
    Lo,
    /// Phases 0 and 1.
    HiFi2,
    /// Phases 0, 1 and 2.
    HiFi3,
    /// All four phases.
    HiFi4,
}

impl Fidelity {
    /// The number of phases, 1 to 4.
    pub const fn phases(self) -> u32 {
        match self {
            Fidelity::Lo => 1,
            Fidelity::HiFi2 => 2,
            Fidelity::HiFi3 => 3,
            Fidelity::HiFi4 => 4,
        }
    }

    /// The fidelity that runs the first `phases` phases, 1 to 4.
    pub const fn from_phases(phases: u32) -> Option<Fidelity> {
        match phases {
            1 => Some(Fidelity::Lo),
            2 => Some(Fidelity::HiFi2),
            3 => Some(Fidelity::HiFi3),
            4 => Some(Fidelity::HiFi4),
            _ => None,
        }
    }

    /// The fewest phases that take every mantissa bit both operands bring into `Src`
    /// ([`tt_isa::format::full_precision_phases`]): `b` is the operand in `SrcA` (in1),
    /// `a` the one in `SrcB` (in0). `None` where no phase count takes every bit.
    pub const fn full_precision(
        a: (TileFormat, SrcType),
        b: (TileFormat, SrcType),
    ) -> Option<Fidelity> {
        match tt_isa::format::full_precision_phases(b, a) {
            Some(phases) => Fidelity::from_phases(phases),
            None => None,
        }
    }
}

/// [`tile_roles`] for several output tiles, one after another through `Dst`.
///
/// The math role clears `Dst` for each output tile only once the pack role has
/// finished reading the last one (`sems.free`), and the pack role packs each
/// only once the math role has finished writing it (`sems.ready`). One output
/// tile is in `Dst` at a time; double-buffering it is Phase 9.
///
/// With more than one fidelity phase, each `SrcB` half gets one `MVMUL` per
/// phase on the same banks, each with address modifier 1, whose only effect is
/// `FidelityIncr` ([`math_prelude`]; `RWCs.md`, `ApplyAddrMod`), and the
/// `SETRWC` that selects the next half also puts the phase back to zero -- so
/// nothing depends on whether the phase counter wraps.
pub fn matmul_roles(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    in_fmt: L1Format,
    out_fmt: u32,
    fidelity: Fidelity,
) -> [Vec<Instruction>; 3] {
    matmul_roles_with(outputs, sems, SrcFormats::same(in_fmt, out_fmt), fidelity)
}

/// [`matmul_roles`] with each operand in its own format ([`SrcFormats`]).
pub fn matmul_roles_with(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    fmts: SrcFormats,
    fidelity: Fidelity,
) -> [Vec<Instruction>; 3] {
    let [unpack, math, pack] = matmul_items_reloading(
        outputs,
        sems,
        fmts,
        fidelity,
        None,
        false,
        LiveRows::All,
        Out::Fp32,
    );
    // `REPLAY` alone for now: a kernel step does not carry a MOP
    // configuration to the roles' mailboxes yet (X2b).
    let lower = |items: &[Item]| crate::loops::lower_with(items, false).words;
    [lower(&unpack), lower(&math), lower(&pack)]
}

/// [`matmul_roles`], lowered with the MOP as well: each role's words and the
/// MOP configuration its loops took, for a kernel that carries it to the
/// roles' mailboxes (`runtime::Kernel::mop`, `tensor::Step::Kernel`).
///
/// `allow_mop` false lowers with `REPLAY` alone: on ttsim, whose frontend
/// FIFO takes a `MOP`'s whole expansion without backpressure and overflows
/// where silicon would stall the expander (divergence row 68).
#[allow(clippy::too_many_arguments)]
pub fn matmul_kernel(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    in_fmt: L1Format,
    out_fmt: u32,
    fidelity: Fidelity,
    allow_mop: bool,
    b_transposed: bool,
    live: LiveRows,
) -> ([Vec<Instruction>; 3], [Option<MopConfig>; 3]) {
    matmul_kernel_with(
        outputs,
        sems,
        SrcFormats::same(in_fmt, out_fmt),
        fidelity,
        allow_mop,
        b_transposed,
        live,
    )
}

/// [`matmul_kernel`] with each operand in its own format ([`SrcFormats`]).
pub fn matmul_kernel_with(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    fmts: SrcFormats,
    fidelity: Fidelity,
    allow_mop: bool,
    b_transposed: bool,
    live: LiveRows,
) -> ([Vec<Instruction>; 3], [Option<MopConfig>; 3]) {
    matmul_kernel_as(
        outputs,
        sems,
        fmts,
        fidelity,
        allow_mop,
        b_transposed,
        live,
        Out::Fp32,
        PackLayout::Tiles,
    )
}

/// [`matmul_kernel_with`], each output packed as `out` says: FP32, or rounded to BF16 by the
/// compress's quantize in the math role once its `K` chain is done, then packed as BF16
/// ([`Out`]; roadmap W1, native BF16 arithmetic); laid in L1 as `pack_layout` says
/// ([`PackLayout`]).
#[allow(clippy::too_many_arguments)]
pub fn matmul_kernel_as(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    fmts: SrcFormats,
    fidelity: Fidelity,
    allow_mop: bool,
    b_transposed: bool,
    live: LiveRows,
    out: Out,
    pack_layout: PackLayout,
) -> ([Vec<Instruction>; 3], [Option<MopConfig>; 3]) {
    let [unpack, math, pack] = matmul_items_laid(
        outputs,
        sems,
        fmts,
        fidelity,
        None,
        b_transposed,
        live,
        out,
        pack_layout,
    );
    // With `allow_mop`, a `MOP` on the math role only: on silicon (row AE) one
    // on the unpack or pack role made MNIST inference slower (0.487 -> 0.500,
    // 0.528 ms a batch), and the math role's is no faster end to end on the
    // fixed mover firmware, so the session passes `false`.
    let (u, m, p) = (
        crate::loops::lower_with(&unpack, false),
        crate::loops::lower_with(&math, allow_mop),
        crate::loops::lower_with(&pack, false),
    );
    ([u.words, m.words, p.words], [u.mop, m.mop, p.mop])
}

/// What a product's pack writes ([`crate::sfpu::kernel::Out`]): FP32, or its result rounded to
/// BF16 and packed as BF16 (roadmap W1, native BF16 arithmetic).
pub use crate::sfpu::kernel::Out;

/// The math role's end of a group of output tiles whose `K` chains are done, at `Dst` rows `rows`
/// (`DEST_TARGET_REG_CFG_MATH_Offset` zero): a BF16 result's tiles each rounded once in `Dst` by the
/// compress's quantize (`bf16::quantize_items`), over the rows computed, once the Matrix Unit is
/// done (the caller waits for it); then `ready` for the packer, once the unit last used is.
fn finish_output(out: Out, rows: &[u32], live: LiveRows, ready: Semaphore) -> Vec<Item> {
    let mut p = Vec::new();
    let unit = if out.quantized() {
        for &row in rows {
            p.extend(crate::bf16::quantize_items(row, live.rows()));
        }
        Unit::Sfpu
    } else {
        Unit::Matrix
    };
    p.extend(sync::post_after(unit, ready).into_iter().map(Item::I));
    p
}

/// `THCON_SEC0_REG1_Out_data_format` for `out`'s pack from 32-bit `Dst`.
fn out_format(out: Out) -> u32 {
    let f = match out {
        Out::Bf16 | Out::Bf16Unrounded => L1Format::Bf16,
        Out::Fp32 | Out::Bf16AsFp32 => L1Format::Fp32,
    };
    f.code().expect("FP32's and BF16's codes are measured")
}

/// Key of the matmul's shared block (`crate::loops::Item::Shared`): one tile
/// pair's face block on the unpack role, where the pairs are not evenly
/// spaced.
const UNPACK_FACES: u32 = 1;

/// Whether a product's last tile row computes only its own rows ([`LiveRows::for_job`]): on by
/// default.
static TRIM_ROWS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Turn [`LiveRows::for_job`]'s trim on or off (a gate's control, a benchmark's comparison).
/// Process-wide; the program caches key on the rows computed.
pub fn set_trim_rows(on: bool) {
    TRIM_ROWS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The rows of each output tile a kernel computes: the rest are left as `ZEROACC` (or a K
/// block's reload) left them. A product whose output rows past `m` are padding (a decode
/// product's one row) needs only the `MVMUL`s that write its rows: `A`'s faces `(0, k)` and the
/// first eight rows of `SrcB`. Each computed row takes the same products in the same order as
/// [`LiveRows::All`]'s, so its bits are the same; the rows left out are zero, which every padding
/// claim ([`crate::tensor::Pad`]) allows.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum LiveRows {
    /// All 32.
    All,
    /// Rows 0-15: `A`'s faces `(0, k)` only.
    Sixteen,
    /// Rows 0-7: `A`'s faces `(0, k)` and the first half of `SrcB`.
    Eight,
}

impl LiveRows {
    /// The fewest rows that compute the first `rows` of a tile (`1..=32`).
    pub fn for_rows(rows: usize) -> Self {
        match rows {
            1..=8 => LiveRows::Eight,
            9..=16 => LiveRows::Sixteen,
            _ => LiveRows::All,
        }
    }

    /// What a job of `rows` output tile rows from tile row `i0` computes, of a product of `m`
    /// rows: its rows' worth when it is the product's last tile row alone, else every row.
    /// Every row while [`set_trim_rows`] has it off.
    pub fn for_job(m: usize, i0: usize, rows: usize) -> Self {
        let mt = m.div_ceil(32);
        if i0 + rows == mt {
            Self::for_last(rows, (m - 32 * (mt - 1)) as u32)
        } else {
            LiveRows::All
        }
    }

    /// What a run of `rows` output tile rows computes whose last tile row holds `live` rows of
    /// data: its rows' worth when it is that one row alone, else every row. Every row while
    /// [`set_trim_rows`] has it off.
    pub fn for_last(rows: usize, live: u32) -> Self {
        if rows == 1 && TRIM_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
            Self::for_rows(live as usize)
        } else {
            LiveRows::All
        }
    }

    /// The rows of each output tile computed: 32, 16 or 8.
    pub fn rows(self) -> u32 {
        match self {
            LiveRows::All => 32,
            LiveRows::Sixteen => 16,
            LiveRows::Eight => 8,
        }
    }

    /// `A`'s face rows (`fi`) unpacked: 1 or 2.
    fn face_rows(self) -> u32 {
        match self {
            LiveRows::All => 2,
            LiveRows::Sixteen | LiveRows::Eight => 1,
        }
    }

    /// `SrcB`'s eight-row halves multiplied: 1 or 2.
    fn halves(self) -> u32 {
        match self {
            LiveRows::Eight => 1,
            LiveRows::All | LiveRows::Sixteen => 2,
        }
    }
}

/// `outputs` with each pair's `A` tile where a packed `A` ([`crate::tensor::pack_row`]) holds
/// it: its packed tiles read into the slots from `a_at` (a [`tt_isa::dm::TILE_SLOT`] apart in
/// any format, as `READ_RUN` lays them), the first holding `K` tile `k0 / 32 * 32`, and pair `q`
/// this block's `K` tile `k0 + q`. The unpacker reads a face as 16 rows of `row_bytes`
/// ([`SrcRoute::packed_row_bytes`]: 64 in FP32, 32 in BF16) from its base (past a 16-byte
/// header): `K` tile `kk`'s faces `(0, 0)` and `(0, 1)` start at row `kk % 16` of the packed faces
/// `((kk % 32) / 16, 0)` and `((kk % 32) / 16, 1)`, which are a face (`16 row_bytes`) apart as a
/// tile's faces `(0, 0)` and `(0, 1)` are -- under the faces order and the 512-datum whole
/// unpack alike. So `SrcB`'s row 0 is `K` tile `kk`'s row 0, and its other rows hold later packed
/// rows, which only reach output rows past the one a packed product has.
pub fn packed_a_pairs(
    outputs: &[OutputTile],
    a_at: u64,
    k0: usize,
    row_bytes: u64,
) -> Vec<OutputTile> {
    packed_a_pairs_from(outputs, a_at, k0 / 32, k0, row_bytes)
}

/// [`packed_a_pairs`] with the slots from `a_at` holding the packed tiles from `first` on (a
/// K-streamed product's whole packed `A`, `first` 0).
pub fn packed_a_pairs_from(
    outputs: &[OutputTile],
    a_at: u64,
    first: usize,
    k0: usize,
    row_bytes: u64,
) -> Vec<OutputTile> {
    let row_bytes = match PROBE_FP32_ROW_STRIDES.load(std::sync::atomic::Ordering::Relaxed) {
        true => 64,
        false => row_bytes,
    };
    outputs
        .iter()
        .map(|o| OutputTile {
            pairs: o
                .pairs
                .iter()
                .enumerate()
                .map(|(q, &(_, b))| {
                    let kk = k0 + q;
                    let tile = (kk / 32 - first) as u64;
                    let r = (kk % 32) as u64;
                    let a = a_at
                        + tile * tt_isa::dm::TILE_SLOT
                        + (r / 16) * 32 * row_bytes
                        + (r % 16) * row_bytes;
                    (a, b)
                })
                .collect(),
            out: o.out,
        })
        .collect()
}

/// Continuation state: the prior FP32 tile and the two-way reset/load handshake.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Reload {
    pub prior: u64,
    pub cleared: Semaphore,
    pub loaded: Semaphore,
}

/// One-output K block, with a separate prior tile and declared handshakes.
pub(crate) fn k_block_layout(kt: usize) -> Result<(Layout, Reload), crate::runtime::RunError> {
    k_block_layout_with(kt, kt, Slots::FP32)
}

/// [`k_block_layout`] with `a_slots` slots for `A`: a packed `A`'s, `ceil(kt / 32) + 1` (a block's
/// `K` range may start inside a packed tile), and each operand's tiles its slot apart
/// ([`SrcRoute::slots`]).
pub(crate) fn k_block_layout_with(
    kt: usize,
    a_slots: usize,
    slots: Slots,
) -> Result<(Layout, Reload), crate::runtime::RunError> {
    let req = std::sync::Arc::new(k_block_requirements(kt, a_slots, slots));
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|_| crate::runtime::RunError::DoesNotFit {
            what: "a K-block matmul",
            bytes: (2 * kt + 2) as u64 * tt_isa::dm::TILE_SLOT,
            limit: crate::l1::arena().len(),
        })?;
    Ok(k_block_placed(
        kt,
        slots,
        &crate::l1::Placed::new(req, plan, 0),
    ))
}

/// What a K block of `kt` tiles needs ([`k_block_layout_with`]): a product's rings, a prior tile
/// and the reload's two semaphores ([`k_block_placed`] reads them back).
pub(crate) fn k_block_requirements(
    kt: usize,
    a_slots: usize,
    slots: Slots,
) -> crate::l1::Requirements {
    let mut m = matmul_requirements_placed([1, kt, 1], a_slots, false, slots);
    m.req
        .scratch("matmul prior", tt_isa::dm::TILE_SLOT, 64, 0..1);
    m.req.semaphore("matmul cleared", 0, 0..1);
    m.req.semaphore("matmul loaded", 0, 0..1);
    m.req
}

/// A K block of `kt` tiles where its [`k_block_requirements`] were placed.
pub(crate) fn k_block_placed(kt: usize, slots: Slots, l1: &crate::l1::Placed) -> (Layout, Reload) {
    let (a_at, b_at) = (l1.addr("matmul A"), l1.addr("matmul B"));
    let layout = Layout {
        a_at,
        b_at,
        outputs: vec![OutputTile {
            pairs: (0..kt)
                .map(|k| (a_at + k as u64 * slots.a, b_at + k as u64 * slots.b))
                .collect(),
            out: l1.addr("matmul out") + tt_isa::dm::TILE_DATA,
        }],
        sems: MatmulSemaphores::placed(l1),
        init: l1.semaphore_init(),
    };
    (
        layout,
        Reload {
            prior: l1.addr("matmul prior"),
            cleared: l1.semaphore("matmul cleared"),
            loaded: l1.semaphore("matmul loaded"),
        },
    )
}

/// The L1 of a one-row product streamed over `K` in chunks of `kq` tiles ([`k_stream_layout`]):
/// a packed `A` read once, and two halves, each a chunk's `B` and an output slot. Chunk `c` runs
/// in half `c % 2`; it reloads the partial chunk `c - 1` packed in the other half's output slot
/// ([`Reload`], the K block's FP32 reload, from L1 rather than GDDR), and packs its own into its
/// half's. So the mover reads chunk `c + 1` while chunk `c` computes, and only a column's last
/// chunk is written out.
#[derive(Clone, Debug)]
pub(crate) struct StreamLayout {
    pub a_at: u64,
    pub b_at: [u64; 2],
    /// `B`'s tiles apart ([`SrcRoute::b_slot`]).
    pub b_slot: u64,
    /// Each half's output slot (its first byte: the packer writes past the header).
    pub out: [u64; 2],
    pub sems: MatmulSemaphores,
    pub cleared: Semaphore,
    pub loaded: Semaphore,
    pub init: Vec<crate::runtime::SemaphoreInit>,
}

impl StreamLayout {
    /// Chunk `c` (its `K` tiles from `k0`, `kq` of them) as a K block: its layout, `A`'s pairs
    /// in the packed `A`, and its reload of the partial before it.
    pub fn chunk(
        &self,
        c: usize,
        k0: usize,
        kq: usize,
        row_bytes: u64,
    ) -> (Layout, Option<Reload>) {
        let h = c % 2;
        let outputs = vec![OutputTile {
            pairs: (0..kq)
                .map(|q| (self.a_at, self.b_at[h] + q as u64 * self.b_slot))
                .collect(),
            out: self.out[h] + tt_isa::dm::TILE_DATA,
        }];
        let layout = Layout {
            a_at: self.a_at,
            b_at: self.b_at[h],
            outputs: packed_a_pairs_from(&outputs, self.a_at, 0, k0, row_bytes),
            sems: self.sems,
            init: self.init.clone(),
        };
        let reload = (c > 0).then_some(Reload {
            prior: self.out[1 - h],
            cleared: self.cleared,
            loaded: self.loaded,
        });
        (layout, reload)
    }
}

/// [`StreamLayout`] for chunks of `kq` `K` tiles, a packed `A` of `a_slots` tiles and `B`'s
/// tiles `b_slot` bytes apart ([`SrcRoute::b_slot`]).
pub(crate) fn k_stream_layout(
    kq: usize,
    a_slots: usize,
    b_slot: u64,
) -> Result<StreamLayout, crate::runtime::RunError> {
    use tt_isa::dm::TILE_SLOT;
    let req = std::sync::Arc::new(k_stream_requirements(kq, a_slots, b_slot));
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|_| crate::runtime::RunError::DoesNotFit {
            what: "a K-streamed matmul",
            bytes: (a_slots + 2) as u64 * TILE_SLOT + 2 * kq as u64 * b_slot,
            limit: crate::l1::arena().len(),
        })?;
    Ok(StreamLayout::placed(
        b_slot,
        &crate::l1::Placed::new(req, plan, 0),
    ))
}

/// What a [`StreamLayout`] needs: the packed `A`'s ring, two halves' `B` rings and output slots,
/// and four semaphores ([`StreamLayout::placed`] reads them back).
pub(crate) fn k_stream_requirements(
    kq: usize,
    a_slots: usize,
    b_slot: u64,
) -> crate::l1::Requirements {
    use crate::l1::{Endpoint, Requirements};
    use tt_isa::dm::TILE_SLOT;
    let mut req = Requirements::new(1);
    let mut ring = |name, page: u64, pages: usize, from, to| {
        req.cb(
            name,
            page,
            pages as u32,
            tt_isa::dram::ALIGN,
            from,
            to,
            0..1,
        )
    };
    let (input, output) = (
        (Endpoint::Mover, Endpoint::Unpack),
        (Endpoint::Pack, Endpoint::Mover),
    );
    ring("matmul A", TILE_SLOT, a_slots, input.0, input.1);
    for name in STREAM_B {
        ring(name, b_slot, kq, input.0, input.1);
    }
    for name in STREAM_OUT {
        ring(name, TILE_SLOT, 1, output.0, output.1);
    }
    MatmulSemaphores::declare(&mut req, 0..1);
    req.semaphore("matmul cleared", 0, 0..1);
    req.semaphore("matmul loaded", 0, 0..1);
    req
}

const STREAM_B: [&str; 2] = ["matmul B, half 0", "matmul B, half 1"];
const STREAM_OUT: [&str; 2] = ["matmul out, half 0", "matmul out, half 1"];

impl StreamLayout {
    /// The layout where its [`k_stream_requirements`] were placed, `B`'s tiles `b_slot` apart.
    pub fn placed(b_slot: u64, l1: &crate::l1::Placed) -> StreamLayout {
        StreamLayout {
            a_at: l1.addr("matmul A"),
            b_at: STREAM_B.map(|b| l1.addr(b)),
            b_slot,
            out: STREAM_OUT.map(|o| l1.addr(o)),
            sems: MatmulSemaphores::placed(l1),
            cleared: l1.semaphore("matmul cleared"),
            loaded: l1.semaphore("matmul loaded"),
            init: l1.semaphore_init(),
        }
    }
}

/// The L1 of a 2-D blocked product streamed over `K` ([`block_stream_layout`],
/// `docs/guide/matmul.md`): a job's `mb x nb` output tiles, its `K` in chunks of at
/// most `kq` tiles. Chunk `c` gathers `A`'s `mb x kq` tiles and `B`'s `kq x nb` into input half
/// `c % 2`, reloads each output's partial from output set `1 - c % 2` (none for the first chunk)
/// and packs it into set `c % 2`: [`StreamLayout`]'s halves, for a block. The sets alternate as
/// the inputs do because a unit's chunks are double-buffered and a chunk's gather is only ordered
/// after the scatter two chunks back, so a partial packed in place could land on slots the last
/// job's final scatter still reads.
#[derive(Clone, Debug)]
pub(crate) struct BlockStreamLayout {
    /// `[mb, kq, nb]`: the block's output tiles and the longest chunk.
    pub tiles: [usize; 3],
    pub a_at: [u64; 2],
    pub b_at: [u64; 2],
    /// `A`'s and `B`'s tiles apart ([`SrcRoute::slots`]).
    pub slots: Slots,
    /// Each set's first output slot (its first byte: the packer writes past the header).
    pub out: [u64; 2],
    pub sems: MatmulSemaphores,
    pub cleared: Semaphore,
    pub loaded: Semaphore,
    pub init: Vec<crate::runtime::SemaphoreInit>,
    /// `B`'s order in its half: by column (tile `(kk, j)` of a chunk of `count` `K` tiles at slot
    /// `j count + kk`), as the gather takes a `B` laid by column a column a request
    /// (`record::REF_L1_BY_COLUMN`, `record::BSpan`); else by row (`kk cols + j`, a tile a read).
    pub b_by_column: bool,
    /// `A`'s one tile row read from a stack of this many rows a tile (`tensor::stack_rows`), its
    /// tiles a [`tt_isa::dm::TILE_SLOT`] apart from the start of its half, and how many of `K` the
    /// first of them holds before the chunk's own.
    pub a_stacked: Option<[usize; 2]>,
}

impl BlockStreamLayout {
    /// Where `A` tile `q` of a half is, row-major over the chunk, from the half's start. A
    /// stacked one's rows are `rows` of a face's, so the unpacker, which reads two faces from here
    /// on, takes them as the tile's first and the next tiles' as its later ones: rows past those the
    /// product has.
    pub fn a_offset(&self, q: usize) -> u64 {
        let Some([rows, before]) = self.a_stacked else {
            return q as u64 * self.slots.a;
        };
        let q = before + q;
        let (tile, row) = ((q * rows / 32) as u64, (q * rows % 32) as u64);
        let line = crate::tensor::packed_row_bytes(TileFormat::BF16);
        tile * tt_isa::dm::TILE_SLOT + (row / 16) * 32 * line + (row % 16) * line
    }

    /// Where `B` tile `(kk, j)` of a chunk of `count` `K` tiles and `cols` columns sits in its half,
    /// in slots ([`BlockStreamLayout::b_by_column`]).
    pub fn b_index(&self, kk: usize, j: usize, count: usize, cols: usize) -> usize {
        match self.b_by_column {
            true => j * count + kk,
            false => kk * cols + j,
        }
    }

    /// Output tile `(i, j)` of a block `cols` wide: its slot in set `h`, header included, row-major
    /// as `record::SCATTER` writes a block out.
    pub fn out_slot(&self, h: usize, cols: usize, i: usize, j: usize) -> u64 {
        self.out[h] + (i * cols + j) as u64 * tt_isa::dm::TILE_SLOT
    }

    /// Chunk `c` of a block of `rows x cols` output tiles, its `count` `K` tiles, as the
    /// gather stages it (`record::GATHER`: `A` tile `(i, kk)` at `a_at + (i count + kk)`
    /// slots, `B` tile `(kk, j)` at `b_at` plus [`BlockStreamLayout::b_index`]): its layout, its
    /// outputs row-major, and their priors when it continues.
    pub fn chunk(&self, c: usize, [rows, count, cols]: [usize; 3]) -> (Layout, Option<Vec<u64>>) {
        use tt_isa::dm::TILE_DATA;
        let [mb, kq, nb] = self.tiles;
        assert!(
            (1..=mb).contains(&rows) && (1..=kq).contains(&count) && (1..=nb).contains(&cols),
            "a chunk of {rows} x {count} x {cols} tiles in a {mb} x {kq} x {nb} layout"
        );
        let h = c % 2;
        let (a_at, b_at) = (self.a_at[h], self.b_at[h]);
        let mut outputs = Vec::with_capacity(rows * cols);
        let mut priors = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for j in 0..cols {
                let pairs = (0..count)
                    .map(|kk| {
                        (
                            a_at + self.a_offset(i * count + kk),
                            b_at + self.b_index(kk, j, count, cols) as u64 * self.slots.b,
                        )
                    })
                    .collect();
                outputs.push(OutputTile {
                    pairs,
                    out: self.out_slot(h, cols, i, j) + TILE_DATA,
                });
                priors.push(self.out_slot(1 - h, cols, i, j));
            }
        }
        let layout = Layout {
            a_at,
            b_at,
            outputs,
            sems: self.sems,
            init: self.init.clone(),
        };
        (layout, (c > 0).then_some(priors))
    }
}

/// [`BlockStreamLayout`] for `[mb, kq, nb]` and each operand's tiles its slot apart
/// ([`SrcRoute::slots`]), planned in the current arena (`crate::l1::arena`).
pub(crate) fn block_stream_layout(
    tiles: [usize; 3],
    slots: Slots,
) -> Result<BlockStreamLayout, crate::runtime::RunError> {
    use crate::l1::PlanError;
    let req = std::sync::Arc::new(block_stream_requirements(tiles, slots, false));
    let bytes = block_stream_bytes(tiles, slots);
    let plan = req.plan(crate::l1::arena()).map_err(|e| match e {
        PlanError::DoesNotFit { .. } | PlanError::TooManyPages { .. } => {
            crate::runtime::RunError::DoesNotFit {
                what: "a K-streamed blocked matmul",
                bytes,
                limit: crate::l1::arena().len(),
            }
        }
        e => panic!("the blocked matmul's own requirements are invalid: {e}"),
    })?;
    Ok(BlockStreamLayout::placed(
        tiles,
        slots,
        false,
        &crate::l1::Placed::new(req, plan, 0),
    ))
}

/// What a [`BlockStreamLayout`] of `[mb, kq, nb]` needs: two halves of `A`'s and `B`'s rings, two
/// output sets and four semaphores ([`BlockStreamLayout::placed`] reads them back). With `b_top`, a
/// product of one tile row (a decode step's), both of `B`'s halves lie against the arena's end
/// ([`crate::l1::Requirements::against_end`]), above what the small ops between two products plan, so
/// that a unit can read them ahead under those ops (`tile_op::lower`).
pub(crate) fn block_stream_requirements(
    [mb, kq, nb]: [usize; 3],
    slots: Slots,
    b_top: bool,
) -> crate::l1::Requirements {
    use crate::l1::{Endpoint, Requirements};
    use tt_isa::dm::TILE_SLOT;
    let mut req = Requirements::new(1);
    let mut ring = |name, page: u64, pages: usize, from, to| {
        req.cb(
            name,
            page,
            pages as u32,
            tt_isa::dram::ALIGN,
            from,
            to,
            0..1,
        )
    };
    let (input, output) = (
        (Endpoint::Mover, Endpoint::Unpack),
        (Endpoint::Pack, Endpoint::Mover),
    );
    for name in BLOCK_A {
        ring(name, slots.a, mb * kq, input.0, input.1);
    }
    if !b_top {
        for name in BLOCK_B {
            ring(name, slots.b, kq * nb, input.0, input.1);
        }
    }
    for name in BLOCK_OUT {
        ring(name, TILE_SLOT, mb * nb, output.0, output.1);
    }
    if b_top {
        let b = ring(BLOCK_B_TOP, slots.b, 2 * kq * nb, input.0, input.1);
        req.against_end(b);
    }
    MatmulSemaphores::declare(&mut req, 0..1);
    req.semaphore("matmul cleared", 0, 0..1);
    req.semaphore("matmul loaded", 0, 0..1);
    req
}

/// Both of `B`'s halves, one after the other, of a product of one tile row.
const BLOCK_B_TOP: &str = "matmul B, both halves";

const BLOCK_A: [&str; 2] = ["matmul A, half 0", "matmul A, half 1"];
const BLOCK_B: [&str; 2] = ["matmul B, half 0", "matmul B, half 1"];
const BLOCK_OUT: [&str; 2] = ["matmul out, set 0", "matmul out, set 1"];

impl BlockStreamLayout {
    /// The layout of `tiles` where its [`block_stream_requirements`] were placed.
    pub fn placed(
        tiles: [usize; 3],
        slots: Slots,
        b_top: bool,
        l1: &crate::l1::Placed,
    ) -> BlockStreamLayout {
        let [_, kq, nb] = tiles;
        let b_at = match b_top {
            true => {
                let b = l1.addr(BLOCK_B_TOP);
                [b, b + (kq * nb) as u64 * slots.b]
            }
            false => BLOCK_B.map(|b| l1.addr(b)),
        };
        BlockStreamLayout {
            tiles,
            a_at: BLOCK_A.map(|a| l1.addr(a)),
            b_at,
            slots,
            out: BLOCK_OUT.map(|o| l1.addr(o)),
            sems: MatmulSemaphores::placed(l1),
            cleared: l1.semaphore("matmul cleared"),
            loaded: l1.semaphore("matmul loaded"),
            init: l1.semaphore_init(),
            b_by_column: false,
            a_stacked: None,
        }
    }
}

/// The bytes of a [`block_stream_layout`]'s slots: two halves of `A` and `B` and two output sets.
pub(crate) fn block_stream_bytes([mb, kq, nb]: [usize; 3], slots: Slots) -> u64 {
    2 * ((kq * mb) as u64 * slots.a
        + (mb * nb) as u64 * tt_isa::dm::TILE_SLOT
        + (kq * nb) as u64 * slots.b)
}

/// The three role programs of a [`BlockStreamLayout`] chunk: every output tile of the block over
/// the chunk's pairs, continuing from `priors` when given.
#[allow(clippy::too_many_arguments)]
pub(crate) fn block_stream_kernel(
    layout: &Layout,
    priors: Option<&[u64]>,
    reload: (Semaphore, Semaphore),
    route: SrcRoute,
    fidelity: Fidelity,
    b_transposed: bool,
    live: LiveRows,
    out: Out,
) -> [Vec<Instruction>; 3] {
    let items = matmul_items_continuing(
        &layout.outputs,
        layout.sems,
        route.src_formats(),
        fidelity,
        priors.map(|priors| Continuation {
            priors,
            cleared: reload.0,
            loaded: reload.1,
        }),
        b_transposed,
        live,
        out,
    );
    items.map(|items| crate::loops::lower_with(&items, false).words)
}

/// GPRs the looped block kernel ([`block_stream_kernel_looped`]) steps its addresses with, beside
/// [`A_BASE_GPR`]..[`B_STRIDE_GPR`]: a slot, `A`'s row of the block and its step, `B`'s column, the
/// prior partial, zero, and the packer's output.
const SLOT_GPR: u32 = 28;
const A_ROW_GPR: u32 = 29;
const A_ROW_STEP_GPR: u32 = 30;
const B_COL_GPR: u32 = 31;
const PRIOR_GPR: u32 = 40;
const ZERO_GPR: u32 = 41;
const OUT_GPR: u32 = 42;
/// `B`'s slot, which `B`'s column steps by ([`BlockStreamLayout::slots`]).
const B_SLOT_GPR: u32 = 43;

/// [`block_stream_kernel`] with each output tile's block of each role stored once and repeated
/// by the role runner (`crate::code::Loop`; `docs/guide/matmul.md`): its
/// addresses -- `A`'s row and `B`'s column, the prior partial, the output -- stepped in GPRs, so a
/// role's program does not grow with the block. The unpack role repeats an output a column inside
/// a row; the math and pack roles an output a tile. Every output takes its pairs in the same order
/// from the same slots, so the products are [`block_stream_kernel`]'s. `None` where the loops do not
/// fit the runner's header.
#[allow(clippy::too_many_arguments)]
pub(crate) fn block_stream_kernel_looped(
    layout: &BlockStreamLayout,
    c: usize,
    [rows, count, cols]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    b_transposed: bool,
    live: LiveRows,
    out: Out,
) -> Option<crate::code::LoopedRoles> {
    use crate::code::Loop;
    use crate::datapath::{pack_dest_units, tile_base_units as units};
    use tt_isa::dm::{TILE_DATA, TILE_SLOT};
    // A stacked `A`'s tiles are not one step apart.
    if layout.a_stacked.is_some() {
        return None;
    }
    let h = c % 2;
    let continuing = c > 0;
    let (a_at, b_at) = (layout.a_at[h], layout.b_at[h]);
    let slot = units(TILE_SLOT);
    let set =
        |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(backend::set_gpr(gpr, v).unwrap());
    let lowered = |items: Vec<Item>| crate::loops::lower_with(&items, false).words;
    let PairCode {
        prelude,
        words,
        ub,
        pair_math,
        math_mods,
        adc,
    } = pair_code(
        (a_at, b_at),
        route.src_formats(),
        fidelity,
        b_transposed,
        live,
    );

    // Unpack: the strides `gpr_step` adds, and each stepped GPR a step before its first use (the
    // blocks add first).
    let mut unpack = prelude;
    set(&mut unpack, A_STRIDE_GPR, units(layout.slots.a));
    // `B`'s step to the next `K` tile and to the next column ([`BlockStreamLayout::b_index`]).
    let (b_kstep, b_slot) = match layout.b_by_column {
        true => (1, count as u64),
        false => (cols as u64, 1),
    };
    let b_slot = units(b_slot * layout.slots.b);
    set(&mut unpack, B_STRIDE_GPR, units(b_kstep * layout.slots.b));
    set(&mut unpack, SLOT_GPR, slot);
    set(&mut unpack, B_SLOT_GPR, b_slot);
    set(&mut unpack, ZERO_GPR, 0);
    let a_row_step = units(count as u64 * layout.slots.a);
    set(&mut unpack, A_ROW_STEP_GPR, a_row_step);
    set(&mut unpack, A_ROW_GPR, units(a_at) - a_row_step);
    let prior0 = layout.out_slot(1 - h, cols, 0, 0);
    if continuing {
        set(&mut unpack, PRIOR_GPR, units(prior0) - slot);
    }
    let row_block = unpack.len() as u32;
    set(&mut unpack, B_COL_GPR, units(b_at) - b_slot);
    unpack.push(encode::adddmareg(A_ROW_GPR, A_ROW_STEP_GPR, A_ROW_GPR).unwrap());
    let col_block = unpack.len() as u32;
    if continuing && skip_reload() {
        unpack.extend(sync::take(layout.cleared, Before::UNPACKER));
        unpack.extend(sync::post_after(Unit::Unpacker0, layout.loaded));
    } else if continuing {
        unpack.extend(sync::take(layout.cleared, Before::UNPACKER));
        unpack.extend(crate::datapath::thread_config());
        unpack.extend(crate::datapath::clear_unpacker0_adcs());
        let mut prior_words = ConfigWords::new();
        // Any prior: the base is the GPR's, written below.
        crate::datapath::tile_unpack_config(&mut prior_words, prior0);
        unpack.extend(config_program(&prior_words));
        unpack.extend(crate::datapath::unpack_datums_to_dst_gpr(
            PRIOR_GPR,
            Some(SLOT_GPR),
            crate::datapath::TILE_DATUMS,
            0,
        ));
        unpack.extend(sync::post_after(Unit::Unpacker0, layout.loaded));
        // The whole Src configuration again: `UnpackToDst` leaves different state behind.
        unpack.extend(src_thread_config());
        unpack.extend(crate::datapath::clear_unpacker0_adcs());
        unpack.extend(config_program(&words));
        unpack.extend(adc.iter().copied());
    }
    // This output's first pair: `A`'s row and `B`'s column, as `gpr_retarget` sets them.
    unpack.push(encode::adddmareg(B_COL_GPR, B_SLOT_GPR, B_COL_GPR).unwrap());
    unpack.push(backend::wait_for_unpacker0(Before::CONFIG).unwrap());
    unpack.push(backend::wait_for_unpacker1(Before::CONFIG).unwrap());
    // `ADDDMAREG` names its result first.
    unpack.push(encode::adddmareg(A_BASE_GPR, ZERO_GPR, A_ROW_GPR).unwrap());
    unpack.push(encode::adddmareg(B_BASE_GPR, ZERO_GPR, B_COL_GPR).unwrap());
    unpack.push(crate::datapath::gpr_settled());
    unpack.extend(write_bases());
    let body: Vec<Item> = ub.iter().copied().chain(gpr_step()).map(Item::I).collect();
    unpack.extend(lowered(vec![Item::Repeat {
        times: count as u32,
        body,
    }]));
    let end = unpack.len() as u32;
    let mut unpack_loops = vec![Loop {
        start: col_block,
        len: end - col_block,
        count: cols as u32,
    }];
    if rows > 1 {
        unpack_loops.push(Loop {
            start: row_block,
            len: end - row_block,
            count: rows as u32,
        });
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    unpack.push(backend::wait_for_unpacker1(Before::EVERYTHING).unwrap());

    // Math: the same words every output.
    let mut math = math_prelude();
    math.extend(math_mods);
    let block = math.len() as u32;
    math.extend(sync::take(layout.sems.free, Before::MATRIX));
    math.push(encode::zeroacc(3, 0, 0, 0).unwrap());
    if continuing {
        math.extend(sync::post_after(Unit::Matrix, layout.cleared));
        math.extend(sync::take(layout.loaded, Before::MATRIX));
    }
    math.extend(lowered(vec![Item::Repeat {
        times: count as u32,
        body: pair_math,
    }]));
    if out.quantized() {
        math.push(backend::wait_for_matrix(Before::EVERYTHING).unwrap());
    }
    math.extend(lowered(finish_output(out, &[0], live, layout.sems.ready)));
    let outputs = (rows * cols) as u32;
    let math_loops = vec![Loop {
        start: block,
        len: math.len() as u32 - block,
        count: outputs,
    }];

    // Pack: the whole configuration once, then each output's destination from its GPR.
    let out0 = layout.out_slot(h, cols, 0, 0) + TILE_DATA;
    let mut pw = ConfigWords::new();
    crate::datapath::pack_config(&mut pw, out0);
    with_throttle_override(&mut pw);
    pw.set(thcon::THCON_SEC0_REG1_Out_data_format, out_format(out))
        .unwrap();
    let mut pack = config_program(&pw);
    set(&mut pack, SLOT_GPR, slot);
    set(&mut pack, OUT_GPR, pack_dest_units(out0) - slot);
    let block = pack.len() as u32;
    pack.push(backend::wait_for_packer(Before::CONFIG).unwrap());
    pack.push(encode::adddmareg(OUT_GPR, SLOT_GPR, OUT_GPR).unwrap());
    pack.push(crate::datapath::gpr_settled());
    pack.push(
        backend::write_word(
            OUT_GPR,
            tt_isa::cfg::generated::thcon::THCON_SEC0_REG1_L1_Dest_addr.addr32(),
        )
        .unwrap(),
    );
    pack.push(tt_isa::sfpu::nop());
    pack.push(
        backend::stallwait(
            backend::block::PACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap(),
    );
    pack.extend(sync::take(layout.sems.ready, Before::PACKER));
    pack.extend(lowered(crate::datapath::pack_rows_items(TILE_DST_ROWS)));
    pack.extend(sync::post_after(Unit::Packer, layout.sems.free));
    let pack_loops = vec![Loop {
        start: block,
        len: pack.len() as u32 - block,
        count: outputs,
    }];
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let code = [unpack, math, pack];
    let loops = [unpack_loops, math_loops, pack_loops];
    let fits = (0..3).all(|t| crate::code::check(&loops[t], code[t].len() as u32).is_ok());
    fits.then_some((code, loops))
}

/// GPRs the subblocked kernel ([`block_stream_kernel_subblocked`]) adds: column 0 of `B`'s rows,
/// and for each of a row plan's (at most two) subblock widths `w`, `w` slots of `B` (one subblock
/// to the next) and the step from a subblock's last `B` tile of one `K` step to its first of the
/// next. The pack role's `Dst` rows, one a tile of a section.
const B_COL0_GPR: u32 = 44;
const B_WIDTH_GPR: [u32; 2] = [45, 46];
const B_KSTEP_GPR: [u32; 2] = [47, 48];
/// A `B` by column ([`BlockStreamLayout::b_by_column`]): the subblock's first column at the
/// current `K` tile, which the next `K` tile's base is a slot past. Its other columns are a column
/// further each, so no step from the last back to the first is negative.
const B_KROW_GPR: u32 = 49;
const PACK_ROW_GPR: u32 = 50;
/// The unpack role's steps over a stacked `A` ([`BlockStreamLayout::a_offset`]) beside
/// [`A_STRIDE_GPR`], one tile to the next in a face: to the tile's other pair of faces, and to the
/// next tile of the stack.
const A_FACES_GPR: u32 = 51;
const A_TILE_GPR: u32 = 52;

/// A negative control of the subblocked kernel (`step246_dst_subblocks`), process-wide and set
/// before any product's programs are built: the program caches key on it. Each makes the products
/// wrong; the gates watch them fail.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DstMutation {
    /// The kernel as built.
    None,
    /// Each subblock clears all of `Dst` (`ZEROACC` mode 3), the half the packer drains too.
    ClearBoth,
    /// Section 1's tiles start one tile into section 0's, so consecutive subblocks overlap.
    Overlap,
}

static DST_MUTATION: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[doc(hidden)]
pub fn probe_dst_mutation(m: DstMutation) {
    let v = match m {
        DstMutation::None => 0,
        DstMutation::ClearBoth => 1,
        DstMutation::Overlap => 2,
    };
    DST_MUTATION.store(v, std::sync::atomic::Ordering::Relaxed);
}

fn dst_mutation() -> DstMutation {
    #[cfg(test)]
    if let Some(m) = MUTATION_HERE.get() {
        return m;
    }
    match DST_MUTATION.load(std::sync::atomic::Ordering::Relaxed) {
        1 => DstMutation::ClearBoth,
        2 => DstMutation::Overlap,
        _ => DstMutation::None,
    }
}

#[cfg(test)]
thread_local! {
    /// A host test's own [`probe_dst_mutation`], on its own thread.
    pub(crate) static MUTATION_HERE: std::cell::Cell<Option<DstMutation>> = const { std::cell::Cell::new(None) };
}

/// [`block_stream_kernel_looped`] with its outputs held in `Dst` subblocks under half-sync
/// (`docs/learnings/dataflow-compiler.md`, H2; [`crate::tile_op::dst`]): each block row is cut into
/// `plan`'s subblocks of `w` <= 4 output tiles; the math role accumulates a subblock in one half of
/// `Dst` while the pack role drains the one before from the other (`ready`/`free` start at `(0,
/// 2)`, the run's `init` says so: [`subblock_init`]); each `K` step unpacks `A`'s tile into `SrcB`
/// once and holds it across the subblock's `w` tiles of `B`, which pass through `SrcA`. Each
/// output takes its pairs in ascending `K`, each pair's `MVMUL`s the tiles order's, at its tile's
/// rows (`DEST_TARGET_REG_CFG_MATH_Offset`), so its bits are [`block_stream_kernel_looped`]'s.
///
/// A first chunk's half is cleared tile by tile in sixteen-row blocks (`ZEROACC` mode 1, as
/// `matrix_eltwise` clears an FP32 half; never one-row, divergence rows 51-52). A continuing chunk
/// reloads each tile's prior at its rows instead, every row of them, once the math role has handed
/// the half over (`cleared`; never under running `MVMUL`s, which silicon refuses:
/// `silicon-operating-notes.md`), switching only the `Config` words the reload changes
/// ([`reload_switch`]). The pack role packs each tile from its rows
/// (`DEST_TARGET_REG_CFG_PACK_SEC0_Offset`). The roles' programs repeat one period of block rows
/// ([`crate::tile_op::dst::RowPlan::rows_a_period`]). `None` for a pair order that is not the tiles
/// order, or where the loops do not fit the runner's header.
#[allow(clippy::too_many_arguments)]
pub(crate) fn block_stream_kernel_subblocked(
    layout: &BlockStreamLayout,
    c: usize,
    [rows, count, cols]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    b_transposed: bool,
    live: LiveRows,
    plan: &crate::tile_op::dst::RowPlan,
    out: Out,
) -> Option<crate::code::LoopedRoles> {
    use crate::code::Loop;
    use crate::datapath::{pack_dest_units, tile_base_units as units};
    use tt_isa::dm::{TILE_DATA, TILE_SLOT};
    assert_eq!(plan.cols(), cols, "a row plan of the block's columns");
    let fmts = route.src_formats();
    if pair_order().resolve(fmts) != PairOrder::Tiles {
        return None;
    }
    let mutation = dst_mutation();
    let dst = plan.plan;
    // A tile's first `Dst` row in a section.
    let row_of = |section: usize, t: usize| match (mutation, section) {
        (DstMutation::Overlap, 1) => dst.row(0, t) + crate::tile_op::dst::TILE_ROWS,
        _ => dst.row(section, t),
    };
    let h = c % 2;
    let continuing = c > 0;
    let (a_at, b_at) = (layout.a_at[h], layout.b_at[h]);
    let slot = units(TILE_SLOT);
    let set =
        |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(backend::set_gpr(gpr, v).unwrap());
    let lowered = |items: Vec<Item>| crate::loops::lower_with(&items, false).words;
    let PairCode {
        prelude,
        words,
        ub,
        pair_math,
        math_mods,
        adc,
    } = pair_code((a_at, b_at), fmts, fidelity, b_transposed, live);
    // The tiles order's two unpacks: `A` (in0) into `SrcB` by unpacker 1, `B` into `SrcA`.
    let by = |u: u32| {
        let found: Vec<Instruction> = ub
            .iter()
            .copied()
            .filter(|i| i.operand("WhichUnpacker") == Some(u))
            .collect();
        assert_eq!(
            found.len(),
            1,
            "the tiles order unpacks each operand once a pair"
        );
        found[0]
    };
    let (unpack_a_tile, unpack_b_tile) = (by(1), by(0));
    assert_eq!(ub.len(), 2, "the tiles order's pair is its two unpacks");
    // The pair on the math role: the reset, the unit for each `k'`, the release. A subblock's
    // tiles but its last hand back `SrcA` only: `A`'s tile stays for the next.
    let [Item::I(reset), unit @ Item::Repeat { .. }, Item::I(release_both)] = pair_math.as_slice()
    else {
        panic!("the tiles order's pair is a reset, its unit and a release")
    };
    let (release_a, _) = tt_isa::matrix::Banks::after_reset()
        .unpack_a(encode::UnpacrRegular::ZERO)
        .and_then(|(_, b)| b.release_a())
        .unwrap();
    let widths: Vec<usize> = {
        let mut w: Vec<usize> = plan.subblocks.iter().map(|s| s.w).collect();
        w.sort_unstable_by(|a, b| b.cmp(a));
        w.dedup();
        w
    };
    assert!(
        widths.len() <= 2,
        "a balanced row plan has at most two widths"
    );
    let width_index = |w: usize| widths.iter().position(|&x| x == w).unwrap();
    let period = plan.rows_a_period();
    let periods = rows / period;
    let tail = rows % period;

    // Unpack.
    let mut unpack = prelude;
    // `A`'s step past each of a chunk's tiles: its GPR.
    let a_step = |q: usize| match layout.a_stacked {
        Some([rows, before]) if (before + q + 1) * rows % 32 == 0 => A_TILE_GPR,
        Some([rows, before]) if (before + q + 1) * rows % 16 == 0 => A_FACES_GPR,
        _ => A_STRIDE_GPR,
    };
    let a_steps: std::collections::BTreeMap<u32, u64> = (0..count)
        .map(|q| (a_step(q), layout.a_offset(q + 1) - layout.a_offset(q)))
        .collect();
    for (&gpr, &bytes) in &a_steps {
        set(&mut unpack, gpr, units(bytes));
    }
    // `B`'s column step, in slots ([`BlockStreamLayout::b_index`]): a subblock's columns are
    // that far apart, a subblock `w` of them; its next `K` tile is a slot past the current one's
    // first column (by column, from [`B_KROW_GPR`]) or a row less its `w - 1` columns past its
    // last (by row).
    let by_column = layout.b_by_column;
    let col = if by_column { count as u64 } else { 1 };
    set(&mut unpack, SLOT_GPR, slot);
    set(&mut unpack, B_SLOT_GPR, units(col * layout.slots.b));
    set(&mut unpack, ZERO_GPR, 0);
    set(&mut unpack, B_COL0_GPR, units(b_at));
    for (x, &w) in widths.iter().enumerate() {
        set(
            &mut unpack,
            B_WIDTH_GPR[x],
            units(w as u64 * col * layout.slots.b),
        );
        let kstep = if by_column { 1 } else { (cols - w + 1) as u64 };
        set(&mut unpack, B_KSTEP_GPR[x], units(kstep * layout.slots.b));
    }
    let a_row_step = units(count as u64 * layout.slots.a);
    set(&mut unpack, A_ROW_STEP_GPR, a_row_step);
    let a_first = a_at + layout.a_offset(0);
    set(&mut unpack, A_ROW_GPR, units(a_first) - a_row_step);
    let prior0 = layout.out_slot(1 - h, cols, 0, 0);
    if continuing {
        set(&mut unpack, PRIOR_GPR, units(prior0) - slot);
    }
    let (to_dst, to_src) = reload_switch(&words, prior0);
    let unpack_row = |r: usize| -> Vec<Instruction> {
        let mut p = vec![
            encode::adddmareg(A_ROW_GPR, A_ROW_STEP_GPR, A_ROW_GPR).unwrap(),
            encode::adddmareg(B_COL_GPR, ZERO_GPR, B_COL0_GPR).unwrap(),
        ];
        for (_, sb, section) in plan.row(r) {
            let (w, x) = (sb.w, width_index(sb.w));
            if continuing && skip_reload() {
                p.extend(sync::take(layout.cleared, Before::UNPACKER));
                p.extend(sync::post_after(Unit::Unpacker0, layout.loaded));
            } else if continuing {
                p.extend(sync::take(layout.cleared, Before::UNPACKER));
                // Only what differs between the `Src` path and the `Dst` one is written, each way
                // ([`reload_switch`]).
                p.push(src_set_ovrd(false));
                p.extend(crate::datapath::clear_unpacker0_adcs());
                p.extend(config_program(&to_dst));
                for t in 0..w {
                    p.extend(crate::datapath::unpack_datums_to_dst_gpr(
                        PRIOR_GPR,
                        Some(SLOT_GPR),
                        crate::datapath::TILE_DATUMS,
                        row_of(section, t),
                    ));
                }
                p.extend(sync::post_after(Unit::Unpacker0, layout.loaded));
                p.push(src_set_ovrd(true));
                p.extend(crate::datapath::clear_unpacker0_adcs());
                p.extend(config_program(&to_src));
                p.extend(adc.iter().copied());
            }
            // The subblock's first pair: `A`'s row, `B`'s first column; then the next subblock's.
            p.push(backend::wait_for_unpacker0(Before::CONFIG).unwrap());
            p.push(backend::wait_for_unpacker1(Before::CONFIG).unwrap());
            p.push(encode::adddmareg(A_BASE_GPR, ZERO_GPR, A_ROW_GPR).unwrap());
            p.push(encode::adddmareg(B_BASE_GPR, ZERO_GPR, B_COL_GPR).unwrap());
            if by_column {
                p.push(encode::adddmareg(B_KROW_GPR, ZERO_GPR, B_COL_GPR).unwrap());
            }
            p.push(crate::datapath::gpr_settled());
            p.extend(write_bases());
            p.push(encode::adddmareg(B_COL_GPR, B_WIDTH_GPR[x], B_COL_GPR).unwrap());
            // One `K` step: `A`'s tile, then `B`'s `w`, `B`'s base a slot on between them; then
            // both bases on to the next step.
            let mut step = vec![Item::I(unpack_a_tile)];
            for t in 0..w {
                step.push(Item::I(unpack_b_tile));
                if t + 1 < w && !one_b_column() {
                    step.extend(
                        [
                            backend::wait_for_unpacker0(Before::CONFIG).unwrap(),
                            encode::adddmareg(B_BASE_GPR, B_SLOT_GPR, B_BASE_GPR).unwrap(),
                            // The `WRCFG` reads the sum, not the GPR's old value (card 0,
                            // `step246`, 1793338787: the next tile unpacked from this one's base).
                            crate::datapath::gpr_settled(),
                            backend::write_word(
                                B_BASE_GPR,
                                thcon::THCON_SEC0_REG3_Base_address.addr32(),
                            )
                            .unwrap(),
                            tt_isa::sfpu::nop(),
                            backend::stallwait(
                                backend::block::UNPACKER | backend::block::CONFIG,
                                backend::cond::CONFIG_BUSY,
                            )
                            .unwrap(),
                        ]
                        .map(Item::I),
                    );
                }
            }
            step.extend(
                [
                    backend::wait_for_unpacker0(Before::CONFIG).unwrap(),
                    backend::wait_for_unpacker1(Before::CONFIG).unwrap(),
                ]
                .map(Item::I),
            );
            // Where `A`'s step goes.
            let a_at = step.len();
            // By column, both read the `K` row's first column: neither waits on the other's sum.
            step.extend(
                match by_column {
                    true => vec![
                        encode::adddmareg(B_BASE_GPR, B_KSTEP_GPR[x], B_KROW_GPR).unwrap(),
                        encode::adddmareg(B_KROW_GPR, B_KSTEP_GPR[x], B_KROW_GPR).unwrap(),
                    ],
                    false => {
                        vec![encode::adddmareg(B_BASE_GPR, B_KSTEP_GPR[x], B_BASE_GPR).unwrap()]
                    }
                }
                .into_iter()
                .map(Item::I),
            );
            step.push(Item::I(crate::datapath::gpr_settled()));
            step.extend(write_bases().map(Item::I));
            let by = |q: usize| encode::adddmareg(A_BASE_GPR, a_step(q), A_BASE_GPR).unwrap();
            p.extend(lowered(match layout.a_stacked {
                // The step that differs right after `A`'s own unpack, which has waited for the
                // last write of its base: the rest is one body, recorded once.
                Some(_) => {
                    let rest = Item::unrolled(&step[1..]);
                    (0..count)
                        .flat_map(|q| {
                            let rest = Item::Shared {
                                key: 0,
                                body: rest.clone(),
                            };
                            [step[0].clone(), Item::I(by(q)), rest]
                        })
                        .collect()
                }
                None => {
                    step.insert(a_at, Item::I(by(0)));
                    vec![Item::Repeat {
                        times: count as u32,
                        body: step,
                    }]
                }
            }));
        }
        p
    };
    let mut unpack_loops = Vec::new();
    let start = unpack.len() as u32;
    for r in 0..period {
        unpack.extend(unpack_row(r));
    }
    if periods > 1 {
        unpack_loops.push(Loop {
            start,
            len: unpack.len() as u32 - start,
            count: periods as u32,
        });
    }
    if periods == 0 {
        unpack.truncate(start as usize);
    }
    for r in 0..tail {
        unpack.extend(unpack_row(r));
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    unpack.push(backend::wait_for_unpacker1(Before::EVERYTHING).unwrap());

    // Math.
    let offset = |row: u32| {
        crate::datapath::thread_entry(
            tt_isa::cfg::generated::thread::DEST_TARGET_REG_CFG_MATH_Offset,
            row as u16,
        )
    };
    let mut math = math_prelude();
    math.extend(math_mods);
    // A period's subblocks lowered together: the tiles order's unit is recorded once a period and
    // replayed for every pair after.
    let math_rows = |rows: std::ops::Range<usize>| -> Vec<Instruction> {
        let mut p: Vec<Item> = Vec::new();
        let i = |v: &mut Vec<Item>, ins: &[Instruction]| v.extend(ins.iter().copied().map(Item::I));
        for r in rows {
            for (_, sb, section) in plan.row(r) {
                let w = sb.w;
                i(&mut p, &sync::take(layout.sems.free, Before::MATRIX));
                if mutation == DstMutation::ClearBoth {
                    i(&mut p, &[encode::zeroacc(3, 0, 0, 0).unwrap()]);
                } else if !continuing {
                    // Each tile's 64 FP32 rows, eight at a time: sixteen 16-bit rows a `ZEROACC`.
                    // A continuing chunk's reload writes every row of its tiles instead.
                    for t in 0..w {
                        let first = row_of(section, t);
                        for q in 0..dst_tile_blocks() {
                            i(&mut p, &[encode::zeroacc(1, 0, 0, first / 8 + q).unwrap()]);
                        }
                    }
                }
                // A continuing chunk's priors: the unpack role reloads the cleared section, and
                // the math role waits for them.
                // A continuing chunk's priors: the unpack role reloads the section the math role
                // cleared, while no `MVMUL` runs: an `UnpackToDst` under another subblock's
                // `MVMUL`s gave wrong products on silicon (`silicon-operating-notes.md`).
                if continuing {
                    i(&mut p, &sync::post_after(Unit::Matrix, layout.cleared));
                    i(&mut p, &sync::take(layout.loaded, Before::MATRIX));
                }
                let mut step = Vec::new();
                for t in 0..w {
                    step.push(Item::I(offset(row_of(section, t))));
                    step.push(Item::I(*reset));
                    step.push(unit.clone());
                    step.push(Item::I(if t + 1 < w { release_a } else { *release_both }));
                }
                p.push(Item::Repeat {
                    times: count as u32,
                    body: step,
                });
                if out.quantized() {
                    // From row 0 of `Dst`: the tiles' rows are the quantize's own addresses.
                    i(
                        &mut p,
                        &[
                            backend::wait_for_matrix(Before::EVERYTHING).unwrap(),
                            offset(0),
                        ],
                    );
                }
                let rows: Vec<u32> = (0..w).map(|t| row_of(section, t)).collect();
                p.extend(finish_output(out, &rows, live, layout.sems.ready));
            }
        }
        lowered(p)
    };
    let mut math_loops = Vec::new();
    let start = math.len() as u32;
    if periods > 0 {
        math.extend(math_rows(0..period));
    }
    if periods > 1 {
        math_loops.push(Loop {
            start,
            len: math.len() as u32 - start,
            count: periods as u32,
        });
    }
    math.extend(math_rows(0..tail));
    // Later programs on this thread take `Dst` from row 0.
    math.push(backend::wait_for_matrix(Before::EVERYTHING).unwrap());
    math.push(offset(0));

    // Pack: the whole configuration once, then each output's destination and `Dst` rows.
    let out0 = layout.out_slot(h, cols, 0, 0) + TILE_DATA;
    let mut pw = ConfigWords::new();
    crate::datapath::pack_config(&mut pw, out0);
    with_throttle_override(&mut pw);
    pw.set(thcon::THCON_SEC0_REG1_Out_data_format, out_format(out))
        .unwrap();
    let mut pack = config_program(&pw);
    set(&mut pack, SLOT_GPR, slot);
    set(&mut pack, OUT_GPR, pack_dest_units(out0) - slot);
    let offset_word = tt_isa::cfg::generated::global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset;
    let row_word = |row: u32| {
        let mut w = pw;
        w.set(offset_word, row).unwrap();
        w.words()
            .iter()
            .find(|&&(a, _)| a == offset_word.addr32())
            .expect("pack_config writes the offset's word")
            .1
    };
    let mut pack_rows = Vec::new();
    for section in 0..dst.sections() as usize {
        for t in 0..dst.capacity() {
            pack_rows.push(row_of(section, t));
        }
    }
    pack_rows.sort_unstable();
    pack_rows.dedup();
    assert!(pack_rows.len() <= 8);
    for (k, &row) in pack_rows.iter().enumerate() {
        set(&mut pack, PACK_ROW_GPR + k as u32, row_word(row));
    }
    let row_gpr =
        |row: u32| PACK_ROW_GPR + pack_rows.iter().position(|&r| r == row).unwrap() as u32;
    let pack_row = |r: usize| -> Vec<Instruction> {
        let mut p = Vec::new();
        for (_, sb, section) in plan.row(r) {
            p.extend(sync::take(layout.sems.ready, Before::PACKER));
            for t in 0..sb.w {
                p.push(backend::wait_for_packer(Before::CONFIG).unwrap());
                p.push(encode::adddmareg(OUT_GPR, SLOT_GPR, OUT_GPR).unwrap());
                p.push(crate::datapath::gpr_settled());
                p.push(
                    backend::write_word(
                        OUT_GPR,
                        tt_isa::cfg::generated::thcon::THCON_SEC0_REG1_L1_Dest_addr.addr32(),
                    )
                    .unwrap(),
                );
                p.push(
                    backend::write_word(row_gpr(row_of(section, t)), offset_word.addr32()).unwrap(),
                );
                p.push(tt_isa::sfpu::nop());
                p.push(
                    backend::stallwait(
                        backend::block::PACKER | backend::block::CONFIG,
                        backend::cond::CONFIG_BUSY,
                    )
                    .unwrap(),
                );
                p.extend(lowered(crate::datapath::pack_rows_items(TILE_DST_ROWS)));
            }
            p.extend(sync::post_after(Unit::Packer, layout.sems.free));
        }
        p
    };
    let mut pack_loops = Vec::new();
    let start = pack.len() as u32;
    for r in 0..period {
        pack.extend(pack_row(r));
    }
    if periods > 1 {
        pack_loops.push(Loop {
            start,
            len: pack.len() as u32 - start,
            count: periods as u32,
        });
    }
    if periods == 0 {
        pack.truncate(start as usize);
    }
    for r in 0..tail {
        pack.extend(pack_row(r));
    }
    // Later packs read `Dst` from row 0 (as `pack_config` writes it).
    pack.push(backend::wait_for_packer(Before::CONFIG).unwrap());
    set(&mut pack, PACK_ROW_GPR, row_word(0));
    pack.push(crate::datapath::gpr_settled());
    pack.push(backend::write_word(PACK_ROW_GPR, offset_word.addr32()).unwrap());
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let code = [unpack, math, pack];
    let loops = [unpack_loops, math_loops, pack_loops];
    // Where a role's program does not fit its slot or the program cache, the looped kernel runs.
    let fits = (0..3).all(|t| {
        crate::code::Code {
            ins: code[t].clone(),
            loops: loops[t].clone(),
        }
        .stored()
        .is_ok_and(|(words, _)| {
            words.len() <= tt_isa::mailbox::PROGRAM_MAX as usize
                && crate::program_cache::admitted(words.len())
        })
    });
    fits.then_some((code, loops))
}

/// The `Config` words a reload changes and changes back, as two minimal programs' words: `to_dst`,
/// [`datapath::tile_unpack_config`]'s words for a prior at `prior` that the `Src` path's `words`
/// do not already hold; `to_src`, `words`' own values of every word the reload touched (those,
/// unpacker 0's base and its `Dst` context address) where they differ. Every other word keeps the
/// `Src` path's value throughout, so the unpacker sees what a whole rewrite each way gave it, at a
/// fraction of the words.
///
/// [`datapath::tile_unpack_config`]: crate::datapath::tile_unpack_config
pub(crate) fn reload_switch(words: &ConfigWords, prior: u64) -> (ConfigWords, ConfigWords) {
    let mut prior_words = ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut prior_words, prior);
    let value = |w: &ConfigWords, a: u16| w.words().iter().find(|&&(x, _)| x == a).map(|&(_, v)| v);
    let mut to_dst = ConfigWords::new();
    for &(a, v) in prior_words.words() {
        if value(words, a) != Some(v) {
            to_dst.seed(a, v).expect("as many words as the prior's");
        }
    }
    // Written past `to_dst` by each tile's reload (`datapath::unpack_datums_to_dst_gpr`).
    let rewritten = [
        thcon::THCON_SEC0_REG3_Base_address.addr32(),
        thcon::THCON_SEC0_REG5_Dest_cntx0_address.addr32(),
    ];
    let mut to_src = ConfigWords::new();
    for &(a, v) in words.words() {
        let prior_v = value(&prior_words, a);
        if rewritten.contains(&a) || prior_v.is_some_and(|p| p != v) {
            to_src.seed(a, v).expect("as many words as the Src path's");
        }
    }
    (to_dst, to_src)
}

/// The one `ThreadConfig` entry the `Src` path and the `Dst` path set differently
/// ([`datapath::src_thread_config`], [`datapath::thread_config`]): `SRCA_SET_SetOvrdWithAddr`, set
/// for `Src` and clear for `UnpackToDst`.
///
/// [`datapath::src_thread_config`]: crate::datapath::src_thread_config
/// [`datapath::thread_config`]: crate::datapath::thread_config
pub(crate) fn src_set_ovrd(on: bool) -> Instruction {
    crate::datapath::thread_entry(thread::SRCA_SET_SetOvrdWithAddr, u16::from(on))
}

/// `ZEROACC` sixteen-row blocks an FP32 tile's 64 rows take (eight FP32 rows each).
pub(crate) const fn dst_tile_blocks() -> u32 {
    TILE_DST_ROWS / 8
}

/// The semaphores' starting values for a run of the subblocked kernel: `init` with `free` at the
/// plan's sections (two, half-sync) instead of one.
pub(crate) fn subblock_init(
    init: &[crate::runtime::SemaphoreInit],
    sems: MatmulSemaphores,
    plan: crate::tile_op::dst::DstPlan,
) -> Vec<crate::runtime::SemaphoreInit> {
    let mut found = false;
    let out = init
        .iter()
        .map(|&(s, v, m)| {
            if s == sems.free {
                found = true;
                (s, plan.sections(), m)
            } else {
                (s, v, m)
            }
        })
        .collect();
    assert!(found, "the run initialises its free semaphore");
    out
}

/// Chunk programs handed out subblocked in this process ([`block_stream_programs`], built or
/// cached), so a gate can tell the subblocked kernel ran rather than the one-tile kernel it falls
/// back to.
static SUBBLOCKED_BUILT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[doc(hidden)]
pub fn subblocked_built() -> usize {
    SUBBLOCKED_BUILT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether blocked products hold their outputs in `Dst` subblocks under half-sync
/// ([`block_stream_kernel_subblocked`]): `TT_DST_SUBBLOCKS` (`0` off), else [`set_dst_subblocks`].
static DST_SUBBLOCKS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

/// Turn the subblocked kernel on or off, process-wide. The program caches key on it.
pub fn set_dst_subblocks(on: bool) {
    DST_SUBBLOCKS.store(u8::from(on), std::sync::atomic::Ordering::Relaxed);
}

/// Whether blocked products are built subblocked ([`set_dst_subblocks`], else `TT_DST_SUBBLOCKS`,
/// on when unset).
pub fn dst_subblocks() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    #[cfg(test)]
    if let Some(on) = SUBBLOCKS_HERE.get() {
        return on;
    }
    match DST_SUBBLOCKS.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = !matches!(std::env::var("TT_DST_SUBBLOCKS").as_deref(), Ok("0"));
            DST_SUBBLOCKS.store(u8::from(on), Relaxed);
            on
        }
    }
}

#[cfg(test)]
thread_local! {
    /// A host test's own [`set_dst_subblocks`], on its own thread.
    pub(crate) static SUBBLOCKS_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The row plan a blocked product of `cols` output tiles a block row runs, when
/// [`dst_subblocks`] has them on: half-sync, the fewest even subblocks.
pub(crate) fn dst_row_plan(cols: usize) -> Option<crate::tile_op::dst::RowPlan> {
    dst_subblocks()
        .then(|| crate::tile_op::dst::RowPlan::choose(cols, crate::tile_op::dst::DstPlan::HALF))
}

/// Whether a blocked product's roles repeat an output's block ([`block_stream_kernel_looped`]) rather
/// than write every output out ([`block_stream_kernel`]): on by default.
static BLOCK_LOOPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Turn [`block_stream_kernel_looped`] on or off, process-wide (a gate's comparison). The program
/// cache keys on it.
pub fn set_block_loops(on: bool) {
    BLOCK_LOOPS.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// A host test's own [`set_block_loops`], on its own thread: tests run side by side in one
    /// process.
    pub(crate) static LOOPS_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A blocked product's chunk's programs, their loops, and the `Dst` plan they were built with
/// where they hold subblocks (a run of them starts `free` at its sections: [`subblock_init`]).
pub(crate) type BlockPrograms = (
    std::sync::Arc<[Vec<Instruction>; 3]>,
    std::sync::Arc<[Vec<crate::code::Loop>; 3]>,
    Option<crate::tile_op::dst::DstPlan>,
);

/// A blocked product's chunk's programs and their loops: [`block_stream_kernel_subblocked`]'s for
/// `dst`'s row plan where given and built, else [`block_stream_kernel_looped`]'s where
/// [`set_block_loops`] has them on and they fit, else [`block_stream_kernel`]'s. Built once a
/// process for each chunk shape, half, layout and arena.
#[allow(clippy::too_many_arguments)]
pub(crate) fn block_stream_programs(
    layout: &BlockStreamLayout,
    c: usize,
    tiles: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    b_transposed: bool,
    live: LiveRows,
    dst: Option<&crate::tile_op::dst::RowPlan>,
    out: Out,
) -> BlockPrograms {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    type Key = (
        [usize; 3],
        [usize; 3],
        usize,
        bool,
        SrcRoute,
        Fidelity,
        bool,
        LiveRows,
        // Where its rings and output sets are: a shape is laid two ways ([`block_stream_requirements`]).
        [[u64; 2]; 3],
        MatmulSemaphores,
        bool,
        (
            PairOrder,
            Option<crate::tile_op::dst::RowPlan>,
            DstMutation,
            Out,
            bool,
            Option<[usize; 2]>,
        ),
    );
    static CACHE: OnceLock<Mutex<HashMap<Key, BlockPrograms>>> = OnceLock::new();
    assert!(
        !(layout.b_by_column && b_transposed),
        "a transposed `B` is read a tile at a time, by row"
    );
    let cache = CACHE.get_or_init(Default::default);
    #[cfg(test)]
    let looped = LOOPS_HERE
        .get()
        .unwrap_or_else(|| BLOCK_LOOPS.load(std::sync::atomic::Ordering::Relaxed));
    #[cfg(not(test))]
    let looped = BLOCK_LOOPS.load(std::sync::atomic::Ordering::Relaxed);
    let key = (
        tiles,
        layout.tiles,
        c % 2,
        c > 0,
        route,
        fidelity,
        b_transposed,
        live,
        [layout.a_at, layout.b_at, layout.out],
        layout.sems,
        looped,
        (
            pair_order(),
            dst.cloned(),
            dst_mutation(),
            out,
            layout.b_by_column,
            layout.a_stacked,
        ),
    );
    let count = |v: &BlockPrograms| {
        if v.2.is_some() {
            SUBBLOCKED_BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    };
    if let Some(v) = cache.lock().unwrap().get(&key) {
        count(v);
        return v.clone();
    }
    let subblocked = dst.and_then(|plan| {
        block_stream_kernel_subblocked(
            layout,
            c,
            tiles,
            route,
            fidelity,
            b_transposed,
            live,
            plan,
            out,
        )
        .map(|built| (built, plan.plan))
    });
    let held = subblocked.as_ref().map(|(_, plan)| *plan);
    let built = subblocked
        .map(|(built, _)| built)
        .or_else(|| {
            looped
                .then(|| {
                    block_stream_kernel_looped(
                        layout,
                        c,
                        tiles,
                        route,
                        fidelity,
                        b_transposed,
                        live,
                        out,
                    )
                })
                .flatten()
        })
        .unwrap_or_else(|| {
            let (l, priors) = layout.chunk(c, tiles);
            let roles = block_stream_kernel(
                &l,
                priors.as_deref(),
                (layout.cleared, layout.loaded),
                route,
                fidelity,
                b_transposed,
                live,
                out,
            );
            (roles, Default::default())
        });
    let value = (Arc::new(built.0), Arc::new(built.1), held);
    count(&value);
    cache.lock().unwrap().insert(key, value.clone());
    value
}

/// First/continuation programs share the Matrix Unit's original product order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn k_block_kernel(
    layout: &Layout,
    reload: Option<Reload>,
    route: SrcRoute,
    fidelity: Fidelity,
    b_transposed: bool,
    live: LiveRows,
    out: Out,
) -> [Vec<Instruction>; 3] {
    let items = matmul_items_reloading(
        &layout.outputs,
        layout.sems,
        route.src_formats(),
        fidelity,
        reload,
        b_transposed,
        live,
        out,
    );
    items.map(|items| crate::loops::lower_with(&items, false).words)
}

/// The three role programs of [`matmul_roles`] as loop items, before
/// lowering: each tile pair's face block -- the same words for every pair --
/// a shared block on the unpack and the math role, between the pairs' own
/// retargeting (`crate::loops`).
///
/// The face loop runs `fi`, `k`, `fj`: `Dst` face `(fi, fj)` still takes its
/// `k = 0` product before its `k = 1` one within each pair, and pairs in
/// order, so every output datum accumulates exactly as before -- but each `A`
/// face is unpacked once and read by the two `MVMUL` groups that need it,
/// released by the second. Each face is picked by `SETADCZW` alone --
/// `FirstDatum = ((W * ZDim + Z) * YDim + Y) * XDim + X`, `Z` from the issuing
/// thread's ADCs and `X`/`Y` from `ContextADC`'s, thread 0 for both on the
/// unpack role (`UNPACR_Regular.md`) -- and the `X` range is the whole
/// face throughout, so it is set once at the start rather than before every
/// unpack. A pair's block is 24 words on the
/// unpack role, which the replay buffer holds; on the math role it is 32 words
/// at LoFi, and longer, so written out, at higher fidelities.
pub fn matmul_items(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    in_fmt: L1Format,
    out_fmt: u32,
    fidelity: Fidelity,
) -> [Vec<Item>; 3] {
    matmul_items_reloading(
        outputs,
        sems,
        SrcFormats::same(in_fmt, out_fmt),
        fidelity,
        None,
        false,
        LiveRows::All,
        Out::Fp32,
    )
}

/// [`matmul_items`], continuing a K block's accumulator from `reload`'s prior tile when given,
/// and with each `B` tile the transpose of the tile in its slot when `b_transposed`: unpacker 0
/// transposes within each face (`Haloize_mode`, [`tt_isa::unpacker::stage_transpose`]) and `B`'s
/// face `(k, fj)` is unpacked from the slot's face `(fj, k)`, so the mover reads the stored tile
/// as it lies (`record::GATHER_B_UNPACK_TRANSPOSE`). The unpack converts each datum as it does
/// untransposed, so `SrcA` holds the same values the mover's own transpose would give it. Only
/// `live`'s rows of each output tile are computed ([`LiveRows`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_items_reloading(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    fmts: SrcFormats,
    fidelity: Fidelity,
    reload: Option<Reload>,
    b_transposed: bool,
    live: LiveRows,
    out: Out,
) -> [Vec<Item>; 3] {
    if reload.is_some() {
        assert_eq!(
            outputs.len(),
            1,
            "a K block's continuation is one output tile"
        );
    }
    let priors = reload.map(|r| [r.prior]);
    matmul_items_continuing(
        outputs,
        sems,
        fmts,
        fidelity,
        reload.zip(priors.as_ref()).map(|(r, p)| Continuation {
            priors: p,
            cleared: r.cleared,
            loaded: r.loaded,
        }),
        b_transposed,
        live,
        out,
    )
}

/// Each output tile's prior FP32 partial, in `outputs`' order, and the reset/load handshake a
/// continuation reloads them through ([`Reload`] for a block of outputs).
#[derive(Copy, Clone, Debug)]
pub(crate) struct Continuation<'a> {
    pub priors: &'a [u64],
    pub cleared: Semaphore,
    pub loaded: Semaphore,
}

/// What every tile pair of a product shares, built once: the unpack role's prelude and the `Src`
/// configuration it writes (`words`, which a reload writes again after unpacking a prior to
/// `Dst`), the pair's face block on the unpack role (`ub`, 24 words: the replay buffer holds it with
/// [`gpr_step`]), and the pair on the math role.
pub(crate) struct PairCode {
    pub(crate) prelude: Vec<Instruction>,
    pub(crate) words: ConfigWords,
    pub(crate) ub: Vec<Instruction>,
    pub(crate) pair_math: Vec<Item>,
    /// The math role's address modifiers the order needs beyond [`math_prelude`]'s, written
    /// after it.
    pub(crate) math_mods: Vec<Instruction>,
    /// The unpackers' `X` ranges (and `Z` where an operand is unpacked whole), in the prelude
    /// and again after a reload's `UnpackToDst`.
    pub(crate) adc: Vec<Instruction>,
}

/// The order a K-tile pair's `MVMUL`s take (`docs/guide/matmul.md`). Every
/// order gives each `Dst` 8x16 block the same terms in the same order -- `k'`, then the phases
/// -- so every order's products are the same bits ([`order`]'s checker holds each to
/// [`order::canonical`]); they differ in how close together the `MVMUL`s on one block come
/// (`Dst.md`: a block written is not read again for four cycles) and in the unpacks.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PairOrder {
    /// A block's phases back to back, a face at a time: twelve face unpacks a pair.
    Faces,
    /// The same unpacks, each `SrcB` half's phases interleaved with the other half's: two
    /// blocks between a block's `MVMUL`s rather than none.
    PhasesOuter,
    /// [`PairOrder::Tiles`] where both operands' unpacks are measured whole on silicon
    /// ([`TileFormat::whole_tile_unpack`]: FP32 through TF32, and BF16 or BFP as it is, in either
    /// `Src`), else [`PairOrder::Faces`]. The tiles kernel is ~1.4-1.9x the faces kernel alone, and
    /// the 1.7B's prefill 7-14% faster (card 1, `docs/guide/matmul.md`).
    Auto,
    /// `B`'s whole tile in `SrcA` rows 0-63 (one 1,024-datum unpack, each face once a pair),
    /// `A`'s faces one at a time in `SrcB`: five unpacks a pair, four `Dst` blocks between a
    /// block's `MVMUL`s, phases outer. A probe until silicon licenses `SrcA` past row 16
    /// (`docs/guide/matmul.md`).
    SrcAWhole,
    /// `A`'s whole tile in `SrcB` rows 0-63 (or its first face row in 0-31), `B`'s faces one at
    /// a time in `SrcA`: five unpacks a pair. A probe, as [`PairOrder::SrcAWhole`].
    SrcBWhole,
    /// Both tiles whole, `B`'s in `SrcA` and `A`'s in `SrcB`: two unpacks a pair, every `Dst`
    /// block of the output between a block's `MVMUL`s. A probe, as [`PairOrder::SrcAWhole`].
    Tiles,
}

impl PairOrder {
    /// Every order, the faces order first.
    pub const ALL: [PairOrder; 6] = [
        PairOrder::Faces,
        PairOrder::PhasesOuter,
        PairOrder::Auto,
        PairOrder::SrcAWhole,
        PairOrder::SrcBWhole,
        PairOrder::Tiles,
    ];

    /// Which operands an order holds whole: `(B in SrcA, A in SrcB)`.
    fn whole(self) -> Option<(bool, bool)> {
        match self {
            PairOrder::SrcAWhole => Some((true, false)),
            PairOrder::SrcBWhole => Some((false, true)),
            PairOrder::Tiles => Some((true, true)),
            _ => None,
        }
    }

    /// The order a product of `fmts` takes: [`PairOrder::Auto`] holds both tiles whole where each
    /// operand's format and `Src` type license it ([`TileFormat::whole_tile_unpack`], measured),
    /// else takes the faces order.
    fn resolve(self, fmts: SrcFormats) -> PairOrder {
        match self {
            PairOrder::Auto => {
                let whole = |format: L1Format, out: u32, src: Src| {
                    let format = TileFormat::new(format);
                    [SrcType::Tf32, SrcType::Bf16, SrcType::Fp16]
                        .into_iter()
                        .find(|&to| format.src_codes(to).is_some_and(|(_, o)| o == out))
                        .is_some_and(|to| format.whole_tile_unpack(to, src))
                };
                if whole(fmts.a, fmts.a_out, Src::B) && whole(fmts.b, fmts.b_out, Src::A) {
                    PairOrder::Tiles
                } else {
                    PairOrder::Faces
                }
            }
            o => o,
        }
    }
}

static PAIR_ORDER: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

/// The pair order products are built with: [`set_pair_order`]'s, else `TT_PAIR_ORDER`
/// (`faces`, `phases`, `auto`, and the probes `srca`, `srcb`, `tiles`), else [`PairOrder::Auto`].
pub fn pair_order() -> PairOrder {
    use std::sync::atomic::Ordering::Relaxed;
    #[cfg(test)]
    if let Some(o) = ORDER_HERE.get() {
        return o;
    }
    let decode = |v: u8| match v {
        0 => Some(PairOrder::Faces),
        1 => Some(PairOrder::PhasesOuter),
        2 => Some(PairOrder::Auto),
        3 => Some(PairOrder::SrcAWhole),
        4 => Some(PairOrder::SrcBWhole),
        5 => Some(PairOrder::Tiles),
        _ => None,
    };
    if let Some(o) = decode(PAIR_ORDER.load(Relaxed)) {
        return o;
    }
    let o = match std::env::var("TT_PAIR_ORDER").as_deref() {
        Ok("faces") => PairOrder::Faces,
        Ok("phases") => PairOrder::PhasesOuter,
        Ok("auto") | Err(_) => PairOrder::Auto,
        Ok("srca") => PairOrder::SrcAWhole,
        Ok("srcb") => PairOrder::SrcBWhole,
        Ok("tiles") => PairOrder::Tiles,
        Ok(other) => panic!("TT_PAIR_ORDER={other}: faces, phases, auto, srca, srcb or tiles"),
    };
    set_pair_order(o);
    o
}

#[cfg(test)]
thread_local! {
    /// A host test's own order, on its own thread: tests run side by side in one process.
    pub(crate) static ORDER_HERE: std::cell::Cell<Option<PairOrder>> = const { std::cell::Cell::new(None) };
}

/// Build every product's pairs in `order`, process-wide. The program caches key on it.
pub fn set_pair_order(order: PairOrder) {
    let v = match order {
        PairOrder::Faces => 0,
        PairOrder::PhasesOuter => 1,
        PairOrder::Auto => 2,
        PairOrder::SrcAWhole => 3,
        PairOrder::SrcBWhole => 4,
        PairOrder::Tiles => 5,
    };
    PAIR_ORDER.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Address modifiers of [`PairOrder::PhasesOuter`], beside [`math_prelude`]'s: the next `SrcB`
/// half at the same phase, and back to the first half at the next phase.
pub const MATH_AM_NEXT_HALF: u32 = 5;
pub const MATH_AM_NEXT_PHASE: u32 = 6;

fn phases_outer_mods() -> Vec<Instruction> {
    use thread::*;
    vec![
        crate::datapath::thread_entry(ADDR_MOD_AB_SEC5_SrcBIncr, 8),
        crate::datapath::thread_entry(ADDR_MOD_DST_SEC5_DestIncr, 0),
        crate::datapath::thread_entry(ADDR_MOD_AB_SEC6_SrcBClear, 1),
        crate::datapath::thread_entry(ADDR_MOD_DST_SEC6_FidelityIncr, 1),
    ]
}

/// [`PairCode`] for a product whose first pair is `(a0, b0)` (the bases its configuration names
/// until a retarget moves them).
pub(crate) fn pair_code(
    (a0, b0): (u64, u64),
    fmts: SrcFormats,
    fidelity: Fidelity,
    b_transposed: bool,
    live: LiveRows,
) -> PairCode {
    let mut prelude = src_thread_config();
    let mut words = ConfigWords::new();
    unpack_src_config(
        &mut words,
        Unpacker::SrcA,
        tile_descriptor(fmts.b),
        b0,
        fmts.b_out,
    );
    if b_transposed {
        tt_isa::unpacker::stage_transpose(&mut words, false).expect("a Src unpack");
    }
    unpack_src_config(
        &mut words,
        Unpacker::SrcB,
        tile_descriptor(fmts.a),
        a0,
        fmts.a_out,
    );
    words.set(alu::ALU_ACC_CTRL_Fp32_enabled, 1).unwrap();
    words
        .set(alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 0)
        .unwrap();
    let throttle = PROBE_THROTTLE.load(std::sync::atomic::Ordering::Relaxed);
    if throttle != 0 {
        words
            .set(thcon::THCON_SEC0_REG2_Throttle_mode, throttle & 0xff)
            .unwrap()
            .set(thcon::THCON_SEC1_REG2_Throttle_mode, throttle >> 8)
            .unwrap();
    }
    prelude.extend(config_program(&words));
    let order = pair_order().resolve(fmts);
    if let Some(whole) = order.whole() {
        return whole_pair_code(prelude, words, whole, fidelity, b_transposed, live);
    }
    let adc: Vec<Instruction> = [Unpacker::SrcA, Unpacker::SrcB]
        .map(|u| crate::datapath::set_adc_x(u, 0, FACE_DATUMS - 1))
        .to_vec();
    prelude.extend(adc.iter().copied());
    let base = encode::UnpacrRegular::ZERO.multi_context_mode(1);
    let phases = fidelity.phases();
    let (face_rows, halves) = (live.face_rows(), live.halves());
    // Each `MVMUL` names its `Dst` row within its `fi` -- the same for both --
    // and the RWCs' `Dst` holds the `fi`'s base, which only the last `MVMUL`
    // of an `fi` moves ([`math_prelude`], `MATH_AM_*`).
    let mv = |row: u32, am: u32| encode::Mvmul::ZERO.dst_row(row).addr_mod(am);
    // One `MVMUL` group into rows `dst..dst + 8 halves` of the `fi` -- each
    // `SrcB` half it computes, every phase -- all but its last `MVMUL`, which
    // the caller issues at `dst + 8 (halves - 1)` with the group's flips and
    // its end.
    // With the phases outer, a group's `MVMUL`s alternate between its two halves (with one
    // phase or one half there is nothing to interleave).
    let outer = order == PairOrder::PhasesOuter && halves == 2 && phases > 1;
    let group = |out: &mut Vec<Instruction>, dst: u32, mut loaded: Banks<Loaded, Loaded>| {
        if outer {
            for phase in 0..phases {
                let (i, next) = loaded.mvmul(mv(dst, MATH_AM_NEXT_HALF)).unwrap();
                out.push(i);
                loaded = next;
                if phase + 1 < phases {
                    let (i, next) = loaded.mvmul(mv(dst + 8, MATH_AM_NEXT_PHASE)).unwrap();
                    out.push(i);
                    loaded = next;
                }
            }
            return loaded;
        }
        for half in 0..halves {
            let last = if half + 1 < halves {
                phases
            } else {
                phases - 1
            };
            for phase in 0..last {
                let am = if half + 1 < halves && phase + 1 == phases {
                    MATH_AM_HALF
                } else {
                    MATH_AM_PHASE
                };
                let (i, next) = loaded.mvmul(mv(dst + 8 * half, am)).unwrap();
                out.push(i);
                loaded = next;
            }
        }
        loaded
    };
    let zw = |u: Unpacker, face: u32| {
        let z = encode::Setadczw::ZERO.z0(1).z0_val(face);
        match u {
            Unpacker::SrcA => z.u0(1),
            Unpacker::SrcB => z.u1(1),
        }
        .encode()
        .unwrap()
    };
    // One tile pair's face block on the unpack role, and on the math role one
    // `fi` unit -- its two `k` halves, the second ending by moving the `Dst`
    // base on two faces: the same words for every pair and, on the math role,
    // for both `fi` (the banks start and end empty), so built once.
    // `B`'s face `(k, fj)`: the slot's own, or its `(fj, k)` transposed by the unpacker.
    let b_face = |k: u32, fj: u32| if b_transposed { 2 * fj + k } else { 2 * k + fj };
    let mut ub = Vec::new();
    let mut unit: Option<Vec<Instruction>> = None;
    let mut banks = Banks::after_reset();
    let last_row = 8 * (halves - 1);
    for fi in 0..face_rows {
        let mut mb = Vec::new();
        for k in 0..2u32 {
            // `A` is in0 and goes to `SrcB`: its face `(fi, k)`.
            ub.push(zw(Unpacker::SrcB, 2 * fi + k));
            let (u, with_b) = banks.unpack_b(base).unwrap();
            ub.push(u);
            // `B` is in1 and goes to `SrcA`: its faces `(k, fj)`.
            ub.push(zw(Unpacker::SrcA, b_face(k, 0)));
            let (u, both) = with_b.unpack_a(base).unwrap();
            ub.push(u);
            let loaded = group(&mut mb, 0, both);
            let (m, only_b) = loaded.mvmul_release_a(mv(last_row, MATH_AM_GROUP)).unwrap();
            mb.push(m);
            ub.push(zw(Unpacker::SrcA, b_face(k, 1)));
            let (u, both) = only_b.unpack_a(base).unwrap();
            ub.push(u);
            let loaded = group(&mut mb, 16, both);
            let end = if k == 0 { MATH_AM_GROUP } else { MATH_AM_FI };
            let (m, empty) = loaded.mvmul_release_both(mv(16 + last_row, end)).unwrap();
            mb.push(m);
            banks = empty;
        }
        match &unit {
            None => unit = Some(mb),
            Some(u) => debug_assert_eq!(u, &mb, "both `fi` units are the same words"),
        }
    }
    let _ = banks;
    let unit = unit.expect("two units");
    // A pair on the math role: `Dst`, its base, `SrcB` and the phase back to
    // zero, then the unit for each `fi`.
    let pair_math: Vec<Item> = {
        let reset = encode::Setrwc::ZERO
            .src_b(1)
            .src_b_val(0)
            .dst(1)
            .dst_val(0)
            .fidelity(1)
            .encode()
            .unwrap();
        vec![
            Item::I(reset),
            Item::Repeat {
                times: face_rows,
                body: unit.iter().copied().map(Item::I).collect(),
            },
        ]
    };
    PairCode {
        prelude,
        words,
        ub,
        pair_math,
        math_mods: if outer {
            phases_outer_mods()
        } else {
            Vec::new()
        },
        adc,
    }
}

/// One address modifier entry, written whole (`RWCs.md`, `ApplyAddrMod`): each `Src` RWC
/// incremented, or its carry register incremented and copied to it (`cr`), or both cleared; `Dst`
/// likewise; the fidelity phase incremented or cleared.
#[derive(Clone, Copy, Default)]
struct AddrMod {
    a: (u16, bool, bool),
    b: (u16, bool, bool),
    d: (u16, bool),
    f: (u16, bool),
}

impl AddrMod {
    /// Entry `entry`'s two `ThreadConfig` words, every field named.
    fn words(self, entry: u32) -> [Instruction; 2] {
        use tt_isa::backend::ThreadConfigEntry as E;
        let field = |name: String| {
            tt_isa::cfg::generated::ALL_THREAD_CONFIG_FIELDS
                .iter()
                .find(|(n, _)| *n == name)
                .unwrap_or_else(|| panic!("no {name}"))
                .1
        };
        let ab = |f: &str| field(format!("ADDR_MOD_AB_SEC{entry}_{f}"));
        let ds = |f: &str| field(format!("ADDR_MOD_DST_SEC{entry}_{f}"));
        let set = |e: E, f, v: u16| e.set(f, v).expect("the field holds it");
        let mut w = E::zeroed(ab("SrcAIncr").addr32());
        for (f, v) in [
            ("SrcAIncr", self.a.0),
            ("SrcACR", u16::from(self.a.1)),
            ("SrcAClear", u16::from(self.a.2)),
            ("SrcBIncr", self.b.0),
            ("SrcBCR", u16::from(self.b.1)),
            ("SrcBClear", u16::from(self.b.2)),
        ] {
            w = set(w, ab(f), v);
        }
        let mut d = E::zeroed(ds("DestIncr").addr32());
        for (f, v) in [
            ("DestIncr", self.d.0),
            ("DestCR", u16::from(self.d.1)),
            ("FidelityIncr", self.f.0),
            ("FidelityClear", u16::from(self.f.1)),
        ] {
            d = set(d, ds(f), v);
        }
        [w.encode().unwrap(), d.encode().unwrap()]
    }
}

/// [`PairCode`] for an order that holds an operand's tile whole in its `Src` ([`PairOrder::whole`]:
/// `B` in `SrcA`, `A` in `SrcB`), its rows reached through the RWCs: one unpack of the whole tile
/// (1,024 datums; `A`'s first face row alone, 512, where only `fi` 0 is live), and each `MVMUL`'s
/// `Src` rows stepped by address modifiers 1-5 written whole (`math_mods`). Every block takes `k'`,
/// then the phases, as [`order::canonical`] says; the phases are outer to the blocks.
fn whole_pair_code(
    mut prelude: Vec<Instruction>,
    words: ConfigWords,
    (a_whole, b_whole): (bool, bool),
    fidelity: Fidelity,
    b_transposed: bool,
    live: LiveRows,
) -> PairCode {
    let base = encode::UnpacrRegular::ZERO.multi_context_mode(1);
    let phases = fidelity.phases();
    let (n_fi, n_h) = (live.face_rows(), live.halves());
    // `B`'s face `(k, fj)` sits at `SrcA` row 16 z, z its slot's face; `A`'s `(fi, k)` at `SrcB`
    // row 16 (2 fi + k).
    let b_face = |k: u32, fj: u32| if b_transposed { 2 * fj + k } else { 2 * k + fj };
    let (da_fj, da_k) = (16 * b_face(0, 1), 16 * b_face(1, 0));
    let zw = |u: Unpacker, face: u32| {
        let z = encode::Setadczw::ZERO.z0(1).z0_val(face);
        match u {
            Unpacker::SrcA => z.u0(1),
            Unpacker::SrcB => z.u1(1),
        }
        .encode()
        .unwrap()
    };
    let mut adc = Vec::new();
    let a_face_rows = if half_whole_srcb() { 1 } else { n_fi };
    for (u, whole, datums) in [
        (Unpacker::SrcA, a_whole, 4 * FACE_DATUMS),
        (Unpacker::SrcB, b_whole, 2 * a_face_rows * FACE_DATUMS),
    ] {
        if whole {
            adc.push(crate::datapath::set_adc_x(u, 0, datums - 1));
            adc.push(zw(u, 0));
        } else {
            adc.push(crate::datapath::set_adc_x(u, 0, FACE_DATUMS - 1));
        }
    }
    prelude.extend(adc.iter().copied());
    let mv = |row: u32, am: u32| encode::Mvmul::ZERO.dst_row(row).addr_mod(am);
    let none = AddrMod::default();
    // Address modifiers 1-5, by name.
    let (m_h, m_fi, m_fj, m_ph, m_k) = (1, 2, 3, 4, 5);
    let mut mods = [none; 6];
    let mut ub = Vec::new();
    let mut unit = Vec::new();
    let reset = encode::Setrwc::ZERO
        .src_a(1)
        .src_a_val(0)
        .src_b(1)
        .src_b_val(0)
        .dst(1)
        .dst_val(0)
        .fidelity(1)
        .encode()
        .unwrap();
    let (repeats, release) = match (a_whole, b_whole) {
        (true, true) => {
            // Per `k'` (the unit, twice): phase, `fj`, `fi`, half.
            mods[m_h as usize] = AddrMod {
                b: (8, false, false),
                ..none
            };
            mods[m_fi as usize] = AddrMod {
                b: (24, false, false),
                ..none
            };
            mods[m_fj as usize] = AddrMod {
                a: (da_fj as u16, false, false),
                b: (0, true, false),
                ..none
            };
            mods[m_ph as usize] = AddrMod {
                a: (0, true, false),
                b: (0, true, false),
                f: (1, false),
                ..none
            };
            mods[m_k as usize] = AddrMod {
                a: (da_k as u16, true, false),
                b: (16, true, false),
                f: (0, true),
                ..none
            };
            let (u, banks) = Banks::after_reset().unpack_b(base).unwrap();
            ub.push(u);
            let (u, mut loaded) = banks.unpack_a(base).unwrap();
            ub.push(u);
            for p in 0..phases {
                for fj in 0..2 {
                    for fi in 0..n_fi {
                        for h in 0..n_h {
                            let am = if h + 1 < n_h {
                                m_h
                            } else if fi + 1 < n_fi {
                                m_fi
                            } else if fj == 0 {
                                m_fj
                            } else if p + 1 < phases {
                                m_ph
                            } else {
                                m_k
                            };
                            let (i, next) =
                                loaded.mvmul(mv(16 * (2 * fi + fj) + 8 * h, am)).unwrap();
                            unit.push(i);
                            loaded = next;
                        }
                    }
                }
            }
            (2, loaded.release_both().unwrap().0)
        }
        (true, false) => {
            // Per `fi` (the unit): `k'` (a group, `A`'s face), phase, `fj`, half; `Dst` on 32
            // rows an `fi`.
            mods[m_h as usize] = AddrMod {
                b: (8, false, false),
                ..none
            };
            mods[m_fj as usize] = AddrMod {
                a: (da_fj as u16, false, false),
                b: (0, false, true),
                ..none
            };
            mods[m_ph as usize] = AddrMod {
                a: (0, true, false),
                b: (0, false, true),
                f: (1, false),
                ..none
            };
            mods[m_k as usize] = AddrMod {
                a: (da_k as u16, true, false),
                b: (0, false, true),
                f: (0, true),
                ..none
            };
            mods[m_fi as usize] = AddrMod {
                a: (0, false, true),
                b: (0, false, true),
                d: (32, false),
                f: (0, true),
            };
            let (u, mut held) = Banks::after_reset().unpack_a(base).unwrap();
            ub.push(u);
            for fi in 0..n_fi {
                for k in 0..2 {
                    ub.push(zw(Unpacker::SrcB, 2 * fi + k));
                    let (u, mut loaded) = held.unpack_b(base).unwrap();
                    ub.push(u);
                    let mut group = Vec::new();
                    let mut last = None;
                    for p in 0..phases {
                        for fj in 0..2 {
                            for h in 0..n_h {
                                let am = if h + 1 < n_h {
                                    m_h
                                } else if fj == 0 {
                                    m_fj
                                } else if p + 1 < phases {
                                    m_ph
                                } else if k == 0 {
                                    m_k
                                } else {
                                    m_fi
                                };
                                let row = 16 * fj + 8 * h;
                                if p + 1 == phases && fj == 1 && h + 1 == n_h {
                                    last = Some(mv(row, am));
                                } else {
                                    let (i, next) = loaded.mvmul(mv(row, am)).unwrap();
                                    group.push(i);
                                    loaded = next;
                                }
                            }
                        }
                    }
                    let (i, next) = loaded.mvmul_release_b(last.unwrap()).unwrap();
                    group.push(i);
                    held = next;
                    if fi == 0 {
                        unit.extend(group);
                    }
                }
            }
            (n_fi, held.release_a().unwrap().0)
        }
        (false, true) => {
            // Per `k'` (the unit, twice): `fj` (a group, `B`'s face), phase, `fi`, half; `Dst` on
            // 16 rows for `fj` 1.
            mods[m_h as usize] = AddrMod {
                b: (8, false, false),
                ..none
            };
            mods[m_fi as usize] = AddrMod {
                b: (24, false, false),
                ..none
            };
            mods[m_ph as usize] = AddrMod {
                b: (0, true, false),
                f: (1, false),
                ..none
            };
            mods[m_fj as usize] = AddrMod {
                b: (0, true, false),
                d: (16, false),
                f: (0, true),
                ..none
            };
            mods[m_k as usize] = AddrMod {
                b: (16, true, false),
                d: (0, true),
                f: (0, true),
                ..none
            };
            let (u, mut held) = Banks::after_reset().unpack_b(base).unwrap();
            ub.push(u);
            for k in 0..2 {
                for fj in 0..2 {
                    ub.push(zw(Unpacker::SrcA, b_face(k, fj)));
                    let (u, mut loaded) = held.unpack_a(base).unwrap();
                    ub.push(u);
                    let mut group = Vec::new();
                    let mut last = None;
                    for p in 0..phases {
                        for fi in 0..n_fi {
                            for h in 0..n_h {
                                let am = if h + 1 < n_h {
                                    m_h
                                } else if fi + 1 < n_fi {
                                    m_fi
                                } else if p + 1 < phases {
                                    m_ph
                                } else if fj == 0 {
                                    m_fj
                                } else {
                                    m_k
                                };
                                let row = 32 * fi + 8 * h;
                                if p + 1 == phases && fi + 1 == n_fi && h + 1 == n_h {
                                    last = Some(mv(row, am));
                                } else {
                                    let (i, next) = loaded.mvmul(mv(row, am)).unwrap();
                                    group.push(i);
                                    loaded = next;
                                }
                            }
                        }
                    }
                    let (i, next) = loaded.mvmul_release_a(last.unwrap()).unwrap();
                    group.push(i);
                    held = next;
                    if k == 0 {
                        unit.extend(group);
                    }
                }
            }
            (2, held.release_b().unwrap().0)
        }
        (false, false) => unreachable!("an order with nothing whole has its faces"),
    };
    let math_mods = (1..6u32).flat_map(|e| mods[e as usize].words(e)).collect();
    let pair_math = vec![
        Item::I(reset),
        Item::Repeat {
            times: repeats,
            body: unit.into_iter().map(Item::I).collect(),
        },
        Item::I(release),
    ];
    PairCode {
        prelude,
        words,
        ub,
        pair_math,
        math_mods,
        adc,
    }
}

/// [`matmul_items_reloading`] for any number of outputs, each continuing from its own prior when
/// `reload` is given: `Dst` is cleared before each output after the first (the first relies on
/// [`math_prelude`]'s clear, as a K block's one output does), then the output's prior is loaded
/// and its pairs accumulate onto it. One output in `Dst` at a time, as without a reload.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_items_continuing(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    fmts: SrcFormats,
    fidelity: Fidelity,
    reload: Option<Continuation<'_>>,
    b_transposed: bool,
    live: LiveRows,
    out: Out,
) -> [Vec<Item>; 3] {
    matmul_items_laid(
        outputs,
        sems,
        fmts,
        fidelity,
        reload,
        b_transposed,
        live,
        out,
        PackLayout::Tiles,
    )
}

/// How a product's pack role lays its output tiles in L1.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PackLayout {
    /// Each output tile in face order at its own `out` (the tiles a scatter writes).
    #[default]
    Tiles,
    /// **Rows** (`docs/guide/storage-formats.md`): the outputs, one tile row of `n` tiles
    /// laid one slot apart from the first's `out`, packed by the packer untilize
    /// ([`crate::datapath::pack_rows_untilized_body`]) as the 32 rows of one row-major
    /// `[32, 32 n]` FP32 block from the first's `out`: row `r` at `out + r 128 n`, tile `o`'s
    /// datums of it at `+ 128 o`. Each tile is unpacked and computed as for [`PackLayout::Tiles`];
    /// only where the packer writes its datums differs, so the bits are the same. Silicon only:
    /// ttsim refuses the untilize's single-interface `PACR`s (divergence rows 111, 112).
    Rows,
}

/// The pack role's configuration and `PACR`s of output `o` of `n` under [`PackLayout::Rows`]:
/// the untilize's whole configuration (at the pitch of `n` tiles) before the first, then only its
/// first row's address (`L1_Dest_addr`, the column `o` of the block from `first`).
fn untilized_output(first: u64, o: usize, n: usize, out: Out) -> (ConfigWords, Vec<Item>) {
    let at = first + o as u64 * u64::from(crate::datapath::TILE_ROW_BYTES);
    let mut pw = ConfigWords::new();
    if o == 0 {
        let pitch = crate::datapath::TILE_ROW_BYTES * n as u32;
        crate::datapath::pack_rows_untilized_config(&mut pw, at, pitch, 0, 1)
            .expect("a row block the builder checked ([`untilized_fits`])");
        with_throttle_override(&mut pw);
        pw.set(
            tt_isa::cfg::generated::thcon::THCON_SEC0_REG1_Out_data_format,
            out_format(out),
        )
        .unwrap();
    } else {
        pw.set(
            tt_isa::cfg::generated::thcon::THCON_SEC0_REG1_L1_Dest_addr,
            crate::datapath::pack_dest_units(at),
        )
        .unwrap();
    }
    let body = crate::datapath::pack_rows_untilized_body(1)
        .into_iter()
        .map(Item::I)
        .collect();
    (pw, body)
}

/// Whether `n` output tiles from `first` (one slot apart) can be packed as [`PackLayout::Rows`]:
/// the pitch of `n` tiles within the packer's output stride and the block in L1.
pub(crate) fn untilized_fits(first: u64, n: usize) -> bool {
    let mut words = ConfigWords::new();
    n > 0
        && n as u64 * u64::from(crate::datapath::TILE_ROW_BYTES)
            <= u64::from(crate::datapath::MAX_PACK_OUT_STRIDE_BYTES)
        && crate::datapath::pack_rows_untilized_config(
            &mut words,
            first,
            crate::datapath::TILE_ROW_BYTES * n as u32,
            0,
            1,
        )
        .is_ok()
}

/// [`matmul_items_continuing`] with its outputs packed as `pack` lays them ([`PackLayout`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_items_laid(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    fmts: SrcFormats,
    fidelity: Fidelity,
    reload: Option<Continuation<'_>>,
    b_transposed: bool,
    live: LiveRows,
    out: Out,
    pack_layout: PackLayout,
) -> [Vec<Item>; 3] {
    if pack_layout == PackLayout::Rows {
        assert!(
            reload.is_none() && out == Out::Fp32 && live == LiveRows::All,
            "an untilized pack is of whole FP32 outputs, K whole"
        );
        assert!(
            outputs
                .iter()
                .enumerate()
                .all(|(o, t)| t.out == outputs[0].out + o as u64 * tt_isa::dm::TILE_SLOT),
            "an untilized pack's outputs lie one slot apart"
        );
        assert!(
            untilized_fits(outputs[0].out, outputs.len()),
            "an untilized pack's block fits the packer's stride and L1"
        );
    }
    if let Some(r) = reload {
        assert_eq!(
            r.priors.len(),
            outputs.len(),
            "a prior for every output tile"
        );
    }
    assert!(
        outputs.iter().all(|o| !o.pairs.is_empty()),
        "every output tile needs at least one operand pair"
    );
    let (a0, b0) = outputs[0].pairs[0];
    let PairCode {
        prelude,
        words,
        ub,
        pair_math,
        math_mods,
        adc,
    } = pair_code((a0, b0), fmts, fidelity, b_transposed, live);
    fn i(v: impl IntoIterator<Item = Instruction>) -> impl Iterator<Item = Item> {
        v.into_iter().map(Item::I)
    }
    let mut unpack: Vec<Item> = i(prelude).collect();
    let mut math: Vec<Item> = i(math_prelude()).chain(i(math_mods)).collect();
    let mut pack: Vec<Item> = Vec::new();
    let mut current = (a0, b0);
    for (o, output) in outputs.iter().enumerate() {
        math.extend(i(sync::take(sems.free, Before::MATRIX)));
        // (mode, use_dst32b, addr_mod, imm10): all of `Dst`.
        if let Some(reload) = reload {
            // math_prelude clears Dst before allowing T0 to load the first prior; each later
            // output's clear comes once the packer has read the one before (`sems.free`), and
            // before T0 loads its prior, so no clear erases a loaded prior. Both handshakes
            // finish back at zero.
            let prior = reload.priors[o];
            if o > 0 {
                math.push(Item::I(encode::zeroacc(3, 0, 0, 0).unwrap()));
            }
            math.extend(i(sync::post_after(Unit::Matrix, reload.cleared)));
            math.extend(i(sync::take(reload.loaded, Before::MATRIX)));
            unpack.extend(i(sync::take(reload.cleared, Before::UNPACKER)));
            if skip_reload() {
                unpack.extend(i(sync::post_after(Unit::Unpacker0, reload.loaded)));
            } else {
                unpack.extend(i(crate::datapath::thread_config()));
                unpack.extend(i(crate::datapath::clear_unpacker0_adcs()));
                let mut prior_words = ConfigWords::new();
                crate::datapath::tile_unpack_config(&mut prior_words, prior);
                unpack.extend(i(config_program(&prior_words)));
                unpack.extend(i(crate::datapath::unpack_tile_to_dst(prior, 0)));
                unpack.extend(i(sync::post_after(Unit::Unpacker0, reload.loaded)));
                // Restore the complete Src configuration, including descriptor
                // words and ADCs; UnpackToDst leaves different state behind.
                unpack.extend(i(src_thread_config()));
                unpack.extend(i(crate::datapath::clear_unpacker0_adcs()));
                unpack.extend(i(config_program(&words)));
                unpack.extend(i(adc.iter().copied()));
                current = (u64::MAX, u64::MAX);
            }
        } else {
            math.push(Item::I(encode::zeroacc(3, 0, 0, 0).unwrap()));
        }
        let runs = even_runs(&output.pairs);
        match even_strides(&output.pairs) {
            // Pairs evenly spaced in L1 (how the gather stages them): the
            // tiles are stepped by GPR arithmetic, so every pair is the same
            // words -- one loop, which the replay buffer and the MOP take.
            Some((da, db)) => {
                let (a, b) = output.pairs[0];
                unpack.extend(i(gpr_retarget(a, b, da, db)));
                let body: Vec<Item> = i(ub.iter().copied()).chain(i(gpr_step())).collect();
                let n = output.pairs.len() as u32;
                unpack.push(Item::Repeat { times: n, body });
                math.push(Item::Repeat {
                    times: n,
                    body: pair_math.clone(),
                });
                // Where the last step left the bases: one stride past the last pair.
                current = (u64::MAX, u64::MAX);
            }
            // Runs of evenly spaced pairs (a packed `A`'s 16 rows a face, [`packed_a_pairs`]):
            // each run a loop of its own, from bases set once a run.
            None if runs.iter().all(|r| r.1 >= MIN_EVEN_RUN) => {
                for &(start, n, (da, db)) in &runs {
                    let (a, b) = output.pairs[start];
                    unpack.extend(i(gpr_retarget(a, b, da, db)));
                    let body: Vec<Item> = i(ub.iter().copied()).chain(i(gpr_step())).collect();
                    unpack.push(Item::Repeat {
                        times: n as u32,
                        body,
                    });
                }
                math.push(Item::Repeat {
                    times: output.pairs.len() as u32,
                    body: pair_math.clone(),
                });
                current = (u64::MAX, u64::MAX);
            }
            None => {
                for &(a, b) in &output.pairs {
                    if (a, b) != current {
                        unpack.extend(i(retarget(a, b)));
                        current = (a, b);
                    }
                    unpack.push(Item::Shared {
                        key: UNPACK_FACES,
                        body: ub.clone(),
                    });
                    math.extend(pair_math.iter().cloned());
                }
            }
        }
        if out.quantized() {
            math.push(Item::I(
                backend::wait_for_matrix(Before::EVERYTHING).unwrap(),
            ));
        }
        math.extend(finish_output(out, &[0], live, sems.ready));

        // The packer's whole configuration before the first output; then only where each output
        // goes, the one word that differs (`docs/guide/traced-execution.md`): every `PACR` sees what
        // a whole rewrite a tile gave it, at a few words an output instead of the configuration's
        // dozens, so a block's pack role no longer grows by those with its outputs.
        let (pw, pacrs) = match pack_layout {
            PackLayout::Tiles => {
                let mut pw = ConfigWords::new();
                if pack.is_empty() {
                    crate::datapath::pack_config(&mut pw, output.out);
                    with_throttle_override(&mut pw);
                    pw.set(
                        tt_isa::cfg::generated::thcon::THCON_SEC0_REG1_Out_data_format,
                        out_format(out),
                    )
                    .unwrap();
                } else {
                    pw.set(
                        tt_isa::cfg::generated::thcon::THCON_SEC0_REG1_L1_Dest_addr,
                        crate::datapath::pack_dest_units(output.out),
                    )
                    .unwrap();
                }
                (pw, crate::datapath::pack_rows_items(TILE_DST_ROWS))
            }
            // The previous output's `PACR`s drained before `sems.free` was posted, so its
            // configuration words land on an idle packer, as the tiles' do.
            PackLayout::Rows => untilized_output(outputs[0].out, o, outputs.len(), out),
        };
        pack.extend(i(config_program(&pw)));
        pack.extend(i(sync::take(sems.ready, Before::PACKER)));
        pack.extend(pacrs);
        pack.extend(i(sync::post_after(Unit::Packer, sems.free)));
    }
    unpack.push(Item::I(
        backend::wait_for_unpacker0(Before::EVERYTHING).unwrap(),
    ));
    unpack.push(Item::I(
        backend::wait_for_unpacker1(Before::EVERYTHING).unwrap(),
    ));
    pack.push(Item::I(
        backend::wait_for_packer(Before::EVERYTHING).unwrap(),
    ));
    [unpack, math, pack]
}

/// A row-major `[rows, cols]` matrix as `tt_metal_32x32` tile images in
/// `format`, and the layout that describes them.
pub fn tilize_f32(
    values: &[f32],
    rows: usize,
    cols: usize,
    format: L1Format,
) -> (Vec<u8>, tt_layout::Layout) {
    use tt_layout::{tilize, HostDtype, Layout, TensorView};
    assert_eq!(values.len(), rows * cols);
    let layout = Layout::tt_metal_32x32(format, HostDtype::F32, [1, rows, cols]).unwrap();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::contiguous(&bytes, HostDtype::F32, [1, rows, cols]);
    (tilize(&view, &layout).unwrap(), layout)
}

/// Bytes in one FP32 `tt_metal_32x32` tile image: the 16-byte header, then
/// 1024 datums.
pub const TILE_IMAGE_BYTES: usize = 16 + 1024 * 4;

/// [`tilize_f32`] for FP32 tiles, as one copy pattern: each 32x32 tile, in
/// row-major tile order, its 16-byte header then four 16x16 faces (top left,
/// top right, bottom left, bottom right), each row-major; zeros past `rows`
/// and `cols`. `tt_layout`'s tilizer handles every format element by element,
/// ~18 us a tile on the host -- more than the card's DMA takes to move it
/// (`silicon_bench_host_dma::session_transfers`). Checked against it
/// (`fast_tilize_is_tt_layouts`).
pub fn tilize_f32_fp32(values: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(values.len(), rows * cols);
    let tiles = rows.div_ceil(32).max(1) * cols.div_ceil(32).max(1);
    let mut out = vec![0u8; tiles * TILE_IMAGE_BYTES];
    tilize_into(
        |i| values[i].to_bits(),
        rows,
        cols,
        0..tiles,
        &mut out,
        TILE_IMAGE_BYTES,
    );
    out
}

/// Tiles `tiles` of a row-major `[rows, cols]` matrix of 32-bit datums
/// (`get(i)` is datum `i`'s bits), as [`tilize_f32_fp32`] lays each out, into
/// `out` one every `stride` bytes from its start: straight into the pinned
/// buffer a DMA upload sends from, with no copy of its own.
pub fn tilize_into(
    get: impl Fn(usize) -> u32 + Sync,
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    out: &mut [u8],
    stride: usize,
) {
    let n = tiles.len();
    let threads = host_threads(n);
    if threads <= 1 {
        return tilize_serial(&get, rows, cols, tiles, out, stride);
    }
    // Contiguous runs of tiles, each thread its own run of `out`.
    let per = n.div_ceil(threads);
    std::thread::scope(|scope| {
        let get = &get;
        for (k, chunk) in out[..n * stride].chunks_mut(per * stride).enumerate() {
            let first = tiles.start + k * per;
            let run = first..(first + per).min(tiles.end);
            scope.spawn(move || tilize_serial(get, rows, cols, run, chunk, stride));
        }
    });
}

/// Tiles `tiles` of a row-major `[rows, cols]` matrix of F32 values (`get(i)` is value `i`'s
/// bits) packed in `format` as the card's packer packs them (`tt_layout::bfp::pack_tiles`) into
/// `out`, one every `stride` bytes:
/// [`tilize_into`]'s threads, straight into the pinned buffer a packed upload sends from.
pub fn pack_bfp_into<'a>(
    row: &(impl Fn(usize) -> &'a [f32] + Sync),
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    format: tt_layout::bfp::BfpFormat,
    out: &mut [u8],
    stride: usize,
) {
    over_tiles(tiles, out, stride, &|run, out| {
        tt_layout::bfp::pack_tiles(row, rows, cols, run, format, out, stride)
    })
}

/// [`pack_bfp_into`] of a matrix given by the block, decoded by the threads that pack it.
pub fn pack_source_into(
    source: &dyn tt_layout::source::RowSource,
    tiles: std::ops::Range<usize>,
    format: tt_layout::bfp::BfpFormat,
    out: &mut [u8],
    stride: usize,
) {
    over_tiles(tiles, out, stride, &|run, out| {
        tt_layout::bfp::pack_source(source, run, format, out, stride)
    })
}

/// `pack` over `tiles`, each `stride` bytes of `out`, in runs over the host's threads.
fn over_tiles(
    tiles: std::ops::Range<usize>,
    out: &mut [u8],
    stride: usize,
    pack: &(impl Fn(std::ops::Range<usize>, &mut [u8]) + Sync),
) {
    let n = tiles.len();
    let threads = host_threads(n);
    if threads <= 1 {
        return pack(tiles, out);
    }
    let per = n.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut rest = out;
        let mut first = tiles.start;
        while first < tiles.end {
            let run = first..(first + per).min(tiles.end);
            // A run's last tile ends its data, not its slot: the next run starts a slot on.
            let take = (run.len() * stride).min(rest.len());
            let (chunk, tail) = std::mem::take(&mut rest).split_at_mut(take);
            rest = tail;
            scope.spawn(move || pack(run, chunk));
            first += per;
        }
    });
}

/// Threads to split `tiles` tiles of host tile conversion over: one per
/// [`HOST_TILES_PER_THREAD`], up to the host's cores. A tile is ~0.5 us of
/// conversion, a thread ~20 to spawn: on card 0's host, 64 tiles a thread
/// left a 1024-tile upload's tilize at 0.51 ms, 256 took it to 0.28.
fn host_threads(tiles: usize) -> usize {
    if tiles < 2 * HOST_TILES_PER_THREAD {
        return 1;
    }
    // Asked once: `available_parallelism` reads the cgroup's CPU quota
    // files on every call, ~40 us -- more than a small transfer's DMA.
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cores = *CORES.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    (tiles / HOST_TILES_PER_THREAD).clamp(1, cores.min(16))
}

/// Fewest tiles a thread of host tile conversion is given.
const HOST_TILES_PER_THREAD: usize = 256;

fn tilize_serial(
    get: &impl Fn(usize) -> u32,
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    out: &mut [u8],
    stride: usize,
) {
    let ct = cols.div_ceil(32).max(1);
    let header = fp32_tile_header();
    for (n, t) in tiles.enumerate() {
        let image = &mut out[n * stride..][..TILE_IMAGE_BYTES];
        let (i, j) = (t / ct, t % ct);
        image[..16].copy_from_slice(&header);
        for face in 0..4 {
            let (fr, fc) = (face / 2, face % 2);
            let col0 = 32 * j + 16 * fc;
            let n = cols.saturating_sub(col0).min(16);
            for r in 0..16 {
                let row = 32 * i + 16 * fr + r;
                let at = 16 + (face * 256 + r * 16) * 4;
                let dst = &mut image[at..at + 64];
                if row >= rows || n == 0 {
                    dst.fill(0);
                    continue;
                }
                let base = row * cols + col0;
                for k in 0..16 {
                    let v = if k < n { get(base + k) } else { 0 };
                    dst[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
}

/// The header `tt_layout` gives every FP32 tile.
fn fp32_tile_header() -> [u8; 16] {
    use std::sync::OnceLock;
    static HEADER: OnceLock<[u8; 16]> = OnceLock::new();
    *HEADER.get_or_init(|| {
        let (image, _) = tilize_f32(&[0.0; 1024], 32, 32, L1Format::Fp32);
        image[..16].try_into().unwrap()
    })
}

/// Row-major `[rows, cols]` FP32 values from packed output tiles: each tile's
/// 1024 datums as [`tile_roles`] packs them, with no header, one after another
/// in row-major tile order -- [`tilize_f32_fp32`]'s faces, read back.
pub fn detilize_packed(packed: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let tiles = rows.div_ceil(32).max(1) * cols.div_ceil(32).max(1);
    assert!(packed.len() >= tiles * 4096, "not enough packed tiles");
    let mut out = vec![0f32; rows * cols];
    detilize_from(packed, 4096, 0, rows, cols, 0..tiles, &mut out);
    out
}

/// Tiles `tiles` of a `[rows, cols]` matrix into row-major `out`, from
/// `src`: tile `first + n`'s 1024 datums at `n * stride + skip` -- straight
/// out of the pinned buffer a DMA download lands in.
pub fn detilize_from(
    src: &[u8],
    stride: usize,
    skip: usize,
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    out: &mut [f32],
) {
    let ct = cols.div_ceil(32).max(1);
    let threads = host_threads(tiles.len());
    // Split by whole tile rows, so each thread writes its own rows of `out`.
    let whole_rows = tiles.start % ct == 0 && tiles.end % ct == 0;
    if threads <= 1 || !whole_rows {
        return detilize_rows(src, stride, skip, rows, cols, tiles, out, 0);
    }
    let (r0, r1) = (tiles.start / ct, tiles.end / ct);
    let per = (r1 - r0).div_ceil(threads);
    let mine = &mut out[(32 * r0).min(rows) * cols..(32 * r1).min(rows) * cols];
    std::thread::scope(|scope| {
        for (k, chunk) in mine.chunks_mut(32 * per * cols).enumerate() {
            let (a, b) = (r0 + k * per, (r0 + (k + 1) * per).min(r1));
            let run = a * ct..b * ct;
            let src = &src[(run.start - tiles.start) * stride..];
            scope.spawn(move || detilize_rows(src, stride, skip, rows, cols, run, chunk, 32 * a));
        }
    });
}

/// [`detilize_from`] on one thread, into `out` holding rows from `row0`.
#[allow(clippy::too_many_arguments)]
fn detilize_rows(
    src: &[u8],
    stride: usize,
    skip: usize,
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    out: &mut [f32],
    row0: usize,
) {
    let ct = cols.div_ceil(32).max(1);
    for (n, t) in tiles.enumerate() {
        let (i, j) = (t / ct, t % ct);
        let tile = &src[n * stride + skip..][..4096];
        for face in 0..4 {
            let (fr, fc) = (face / 2, face % 2);
            let col0 = 32 * j + 16 * fc;
            if col0 >= cols {
                continue;
            }
            let m = (cols - col0).min(16);
            for r in 0..16 {
                let row = 32 * i + 16 * fr + r;
                if row >= rows {
                    break;
                }
                let at = (face * 256 + r * 16) * 4;
                for (k, v) in out[(row - row0) * cols + col0..][..m]
                    .iter_mut()
                    .enumerate()
                {
                    let b = &tile[at + 4 * k..at + 4 * k + 4];
                    *v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
        }
    }
}

/// [`detilize_packed`] through `tt_layout`'s detilizer: the oracle the fast
/// one is checked against.
#[cfg(test)]
fn detilize_packed_generic(packed: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    use tt_layout::{detilize, HostDtype, Layout, TensorViewMut};
    let layout = Layout::tt_metal_32x32(L1Format::Fp32, HostDtype::F32, [1, rows, cols]).unwrap();
    let mut images = Vec::with_capacity(layout.total_bytes());
    for tile in packed.chunks_exact(1024 * 4).take(layout.grid_tiles()) {
        images.extend_from_slice(&[0u8; 16]);
        images.extend_from_slice(tile);
    }
    assert_eq!(
        images.len(),
        layout.total_bytes(),
        "not enough packed tiles"
    );
    let mut out = vec![0u8; rows * cols * 4];
    let mut view = TensorViewMut::contiguous(&mut out, HostDtype::F32, [1, rows, cols]);
    detilize(&images, &layout, &mut view).unwrap();
    out.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Where [`stage_matmul`] puts things in L1 on the host-staged path: `A`'s
/// tiles from here, then `B`'s, then the packed output tiles from
/// [`MATMUL_OUT`]. The start of the data arena (`tt_isa::l1::DATA`); the
/// GDDR path's layout is planned there instead ([`plan_layout_in`] with
/// [`Staging::Slots`], through `crate::l1`).
pub const MATMUL_STAGE: u64 = tt_isa::l1::DATA.base;
/// Where the packed output tiles go on the host-staged path.
pub const MATMUL_OUT: u64 = 0x8_0000;
const _: () = assert!(MATMUL_OUT > MATMUL_STAGE && MATMUL_OUT < tt_isa::l1::DATA.end);

/// A matmul `C[m, n] = A[m, k] @ B[k, n]` laid out for the device: both
/// operands tiled and padded by `tt_layout`, and the output tiles planned.
pub struct StagedMatmul {
    pub m: usize,
    pub n: usize,
    pub a: Vec<u8>,
    pub b: Vec<u8>,
    pub b_at: u64,
    pub outputs: Vec<OutputTile>,
    pub sems: MatmulSemaphores,
    pub init: Vec<crate::runtime::SemaphoreInit>,
}

impl StagedMatmul {
    /// Bytes of packed output: one 1024-datum FP32 tile per output tile.
    pub fn out_bytes(&self) -> usize {
        self.outputs.len() * 1024 * 4
    }
}

/// Bytes of one `tt_metal_32x32` tile image in `format`, header included.
pub fn tile_image_bytes(format: L1Format) -> u64 {
    tt_layout::Layout::tt_metal_32x32(format, tt_layout::HostDtype::F32, [1, 32, 32])
        .expect("one 32x32 tile is a valid layout")
        .image()
        .total_bytes() as u64
}

/// Where a matmul run's operands and outputs go in L1, and which semaphores
/// it hands `Dst` over with.
#[derive(Clone, Debug)]
pub struct Layout {
    /// `A`'s first byte.
    pub a_at: u64,
    /// `B`'s first byte.
    pub b_at: u64,
    /// One per output tile, row-major.
    pub outputs: Vec<OutputTile>,
    pub sems: MatmulSemaphores,
    /// What a concurrent run of it initialises: every semaphore of its plan.
    pub init: Vec<crate::runtime::SemaphoreInit>,
}

impl Layout {
    /// The same run with its operands and outputs `by` bytes further on and
    /// its semaphores where they were: the other half of a double-buffered
    /// pair ([`Staging::SlotsHalf`], [`half`]). Two runs that share
    /// semaphores never overlap -- the second starts once the first has
    /// finished, and each leaves its semaphores as it found them.
    pub fn shifted(&self, by: u64) -> Layout {
        Layout {
            a_at: self.a_at + by,
            b_at: self.b_at + by,
            outputs: self
                .outputs
                .iter()
                .map(|o| OutputTile {
                    pairs: o.pairs.iter().map(|&(a, b)| (a + by, b + by)).collect(),
                    out: o.out + by,
                })
                .collect(),
            sems: self.sems,
            init: self.init.clone(),
        }
    }
}

/// Where a `[mt, kt] @ [kt, nt]`-tile matmul's operands and outputs go in L1,
/// without the data: `B`'s first byte, one [`OutputTile`] per output tile, and
/// its semaphores.
///
/// Refuses a shape whose operands would overrun [`MATMUL_OUT`] or whose output
/// would overrun the mailbox, as [`RunError::DoesNotFit`](crate::runtime::RunError).
pub fn plan_layout(
    tiles: [usize; 3],
    in_fmt: L1Format,
) -> Result<Layout, crate::runtime::RunError> {
    plan_layout_in(tiles, in_fmt, Staging::Host)
}

/// How a run's tiles sit in L1.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Staging {
    /// Tile images back to back, as the host tilizes them, and packed output
    /// tiles back to back: [`plan_layout`].
    Host,
    /// One `tt_isa::dm::TILE_SLOT` per tile, operands and outputs alike, with
    /// each output's datums at `TILE_DATA` into its slot -- so the data mover
    /// can copy any tile between GDDR and L1 under the C64 rule, and an output
    /// slot is an operand slot. FP32 in L1 only.
    Slots,
    /// [`Staging::Slots`] in the first half of the data arena, so that a
    /// second block can be staged in the other half ([`Layout::shifted`] by
    /// [`half`]) while this one computes (checklist 9.15).
    SlotsHalf,
}

pub use crate::l1::half;
/// The arena's halves, where [`Staging::SlotsHalf`] stages a run (`crate::l1::half`).
pub(crate) use crate::l1::half_arena;

/// [`plan_layout_in`] in slots ([`Staging::Slots`] or [`Staging::SlotsHalf`]) for a product
/// whose `A` is read packed (`crate::tensor`'s packed `A`): its ring holds the `a_slots` slots
/// the packed rows span, not `mt * kt` (at `K` = 2048, 3 slots against 64: 254 KB of a unit's
/// arena freed). Under [`Staging::Slots`], `B`'s ring sits at the arena's end, `A` and the
/// outputs at its start ([`matmul_requirements_top_b`]), so a prefetch of `B` lands above what the
/// ops before the product plan. The pairs name `A`'s unpacked slots as [`plan_layout_in`]'s do;
/// the caller relays them onto the packed rows.
pub fn plan_layout_packed_a(
    tiles: [usize; 3],
    in_fmt: L1Format,
    staging: Staging,
    a_slots: usize,
    b_slot: u64,
) -> Result<Layout, crate::runtime::RunError> {
    assert!(staging != Staging::Host, "a packed A is read into slots");
    planned_slots(
        tiles,
        in_fmt,
        staging,
        a_slots,
        staging == Staging::Slots,
        Slots {
            a: tt_isa::dm::TILE_SLOT,
            b: b_slot,
        },
    )
}

/// [`plan_layout`] for either [`Staging`].
pub fn plan_layout_in(
    tiles: [usize; 3],
    in_fmt: L1Format,
    staging: Staging,
) -> Result<Layout, crate::runtime::RunError> {
    plan_layout_route(tiles, in_fmt, staging, Slots::FP32)
}

/// [`plan_layout_in`] with a slot staging's operand tiles their slots apart ([`SrcRoute::slots`]).
/// [`Staging::Host`] lays both operands out at `in_fmt`'s image, whatever `slots`.
pub fn plan_layout_route(
    [mt, kt, nt]: [usize; 3],
    in_fmt: L1Format,
    staging: Staging,
    slots: Slots,
) -> Result<Layout, crate::runtime::RunError> {
    use crate::runtime::RunError;
    match staging {
        Staging::Slots | Staging::SlotsHalf => {
            return planned_slots([mt, kt, nt], in_fmt, staging, mt * kt, false, slots)
        }
        Staging::Host => {}
    }
    let (img, align, out_stride, out_skip) = match staging {
        Staging::Host => (tile_image_bytes(in_fmt), 16, 1024 * 4, 0),
        Staging::Slots | Staging::SlotsHalf => unreachable!("planned by plan_slots"),
    };
    let a_bytes = (mt * kt) as u64 * img;
    let b_at = (MATMUL_STAGE + a_bytes).next_multiple_of(align);
    let b_end = b_at + (kt * nt) as u64 * img;
    if b_end > MATMUL_OUT {
        return Err(RunError::DoesNotFit {
            what: "the operand tiles",
            bytes: b_end - MATMUL_STAGE,
            limit: MATMUL_OUT - MATMUL_STAGE,
        });
    }
    let out_bytes = (mt * nt) as u64 * out_stride;
    // The arena's end: the mailboxes, or a planned capture's persistent region (`crate::l1::arena`).
    let end = crate::l1::arena().end;
    if MATMUL_OUT + out_bytes > end {
        return Err(RunError::DoesNotFit {
            what: "the output tiles",
            bytes: out_bytes,
            limit: end.saturating_sub(MATMUL_OUT),
        });
    }
    crate::l1::note_planned_top(MATMUL_OUT + out_bytes);
    let mut outputs = Vec::with_capacity(mt * nt);
    for i in 0..mt {
        for j in 0..nt {
            let pairs = (0..kt)
                .map(|kk| {
                    (
                        MATMUL_STAGE + (i * kt + kk) as u64 * img,
                        b_at + (kk * nt + j) as u64 * img,
                    )
                })
                .collect();
            outputs.push(OutputTile {
                pairs,
                out: MATMUL_OUT + (i * nt + j) as u64 * out_stride + out_skip,
            });
        }
    }
    let (sems, init) = MatmulSemaphores::alone();
    Ok(Layout {
        a_at: MATMUL_STAGE,
        b_at,
        outputs,
        sems,
        init,
    })
}

/// The GDDR path's L1 layout ([`Staging::Slots`]): its kernel's needs as
/// `crate::l1` requirements -- `A`'s and `B`'s tiles, rings from the mover to
/// the unpacker, and the output tiles, a ring from the packer back to the
/// mover -- planned in the data arena. One stage, so all three live at once.
pub fn matmul_requirements([mt, kt, nt]: [usize; 3]) -> MatmulBuffers {
    matmul_requirements_with([mt, kt, nt], mt * kt)
}

/// [`matmul_requirements`] with `a_slots` slots for `A` (a packed `A`'s few,
/// [`packed_a_pairs`]).
pub fn matmul_requirements_with(tiles: [usize; 3], a_slots: usize) -> MatmulBuffers {
    matmul_requirements_placed(tiles, a_slots, false, Slots::FP32)
}

/// [`matmul_requirements_with`] with `B`'s ring against the arena's end
/// ([`crate::l1::Requirements::against_end`]): `A` and the outputs first, `B` above them at the
/// end (`docs/guide/matmul.md`: the ops between two products plan low, and a
/// prefetch of the next product's `B` lands above them).
pub fn matmul_requirements_top_b(tiles: [usize; 3], a_slots: usize, slots: Slots) -> MatmulBuffers {
    matmul_requirements_placed(tiles, a_slots, true, slots)
}

/// The bytes of a slot staging's rings: `a_slots` of `A`'s slots, the outputs' FP32 slots, and
/// `B`'s `kt * nt` tiles its slot apart.
fn slot_bytes([mt, kt, nt]: [usize; 3], a_slots: usize, slots: Slots) -> u64 {
    a_slots as u64 * slots.a + (mt * nt) as u64 * tt_isa::dm::TILE_SLOT + (kt * nt) as u64 * slots.b
}

pub(crate) fn matmul_requirements_placed(
    [mt, kt, nt]: [usize; 3],
    a_slots: usize,
    top_b: bool,
    slots: Slots,
) -> MatmulBuffers {
    use crate::l1::{Endpoint, Requirements};
    use tt_isa::dm::TILE_SLOT;
    let mut req = Requirements::new(1);
    let ring = |req: &mut Requirements, name, page: u64, pages: usize, from, to| {
        // C64: a slot is read from GDDR under the 64-byte congruence rule
        // (divergence row 64), and a slot is a whole number of 64-byte units.
        req.cb(
            name,
            page,
            pages as u32,
            tt_isa::dram::ALIGN,
            from,
            to,
            0..1,
        )
    };
    let a = ring(
        &mut req,
        "matmul A",
        slots.a,
        a_slots,
        Endpoint::Mover,
        Endpoint::Unpack,
    );
    let b_ring = |req: &mut Requirements| {
        ring(
            req,
            "matmul B",
            slots.b,
            kt * nt,
            Endpoint::Mover,
            Endpoint::Unpack,
        )
    };
    let out_ring = |req: &mut Requirements| {
        ring(
            req,
            "matmul out",
            TILE_SLOT,
            mt * nt,
            Endpoint::Pack,
            Endpoint::Mover,
        )
    };
    let (b, out) = match top_b {
        false => {
            let b = b_ring(&mut req);
            (b, out_ring(&mut req))
        }
        true => {
            let out = out_ring(&mut req);
            let b = b_ring(&mut req);
            req.against_end(b);
            (b, out)
        }
    };
    let sems = MatmulSemaphores::declare(&mut req, 0..1);
    MatmulBuffers {
        req,
        a,
        b,
        out,
        sems,
    }
}

/// A matmul's declared buffers ([`matmul_requirements`]).
pub struct MatmulBuffers {
    pub req: crate::l1::Requirements,
    pub a: crate::l1::Buf,
    pub b: crate::l1::Buf,
    pub out: crate::l1::Buf,
    /// `Dst` ready and free ([`MatmulSemaphores`]).
    pub sems: (crate::l1::Sem, crate::l1::Sem),
}

/// [`plan_slots`] for a slot staging, planned once per process for each
/// shape: an op of many same-shaped blocks plans each of them, and the L1
/// planner was most of the host's time for a pipelined 1024^3 matmul's 512
/// blocks.
fn planned_slots(
    tiles: [usize; 3],
    in_fmt: L1Format,
    staging: Staging,
    a_slots: usize,
    top_b: bool,
    slots: Slots,
) -> Result<Layout, crate::runtime::RunError> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = ([usize; 3], L1Format, Staging, usize, bool, u64, u64, Slots);
    // Each layout with what its plan reached and needed, noted again on every hit
    // (`crate::l1::note_planned`); by the arena's end too, and the end `B`'s ring sits against
    // (`crate::l1::ring_end`).
    static CACHE: OnceLock<Mutex<HashMap<Key, (Layout, crate::l1::Planned)>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let key = (
        tiles,
        in_fmt,
        staging,
        a_slots,
        top_b,
        crate::l1::arena().end,
        crate::l1::ring_end(),
        slots,
    );
    if let Some((l, p)) = cache.lock().unwrap().get(&key) {
        crate::l1::note_planned(*p);
        return Ok(l.clone());
    }
    let arena = match staging {
        Staging::SlotsHalf => half_arena(),
        // `B` against the ring's end, `A` and the outputs at the arena's start.
        _ if top_b => tt_isa::l1::Region {
            end: crate::l1::ring_end(),
            ..crate::l1::arena()
        },
        _ => crate::l1::arena(),
    };
    let before = crate::l1::take_planned();
    let planned = plan_slots(tiles, in_fmt, arena, a_slots, top_b, slots);
    let p = crate::l1::take_planned();
    crate::l1::note_planned(before);
    crate::l1::note_planned(p);
    let l = planned?;
    cache.lock().unwrap().insert(key, (l.clone(), p));
    Ok(l)
}

fn plan_slots(
    [mt, kt, nt]: [usize; 3],
    in_fmt: L1Format,
    arena: tt_isa::l1::Region,
    a_slots: usize,
    top_b: bool,
    slots: Slots,
) -> Result<Layout, crate::runtime::RunError> {
    use crate::l1::PlanError;
    use crate::runtime::RunError;
    use tt_isa::dm::TILE_SLOT;
    assert!(
        TileFormat::new(in_fmt).slot_bytes() <= TILE_SLOT,
        "slot staging must fit the operand image"
    );
    if top_b && slot_bytes([mt, kt, nt], a_slots, slots) > arena.len() {
        return Err(RunError::DoesNotFit {
            what: "the operand tiles",
            bytes: slot_bytes([mt, kt, nt], a_slots, slots),
            limit: arena.len(),
        });
    }
    let req =
        std::sync::Arc::new(matmul_requirements_placed([mt, kt, nt], a_slots, top_b, slots).req);
    let plan = req.plan(arena).map_err(|e| match e {
        PlanError::DoesNotFit { name, bytes, arena } => RunError::DoesNotFit {
            what: name,
            bytes,
            limit: arena,
        },
        // A K-block too long for one circular buffer's page counters is too large,
        // not malformed: report it as not fitting, so the chunk search
        // (`plan_uncached`) tries a shorter K-block as it does for L1.
        PlanError::TooManyPages { name, pages, max } => RunError::DoesNotFit {
            what: name,
            bytes: pages as u64 * TILE_SLOT,
            limit: max as u64 * TILE_SLOT,
        },
        e => panic!("the matmul's own requirements are invalid: {e}"),
    })?;
    Ok(slots_layout(
        [mt, kt, nt],
        slots,
        &crate::l1::Placed::new(req, plan, 0),
    ))
}

/// A slot staging's layout of `[mt, kt, nt]` tiles where its requirements
/// ([`matmul_requirements_placed`]) were placed.
pub(crate) fn slots_layout(
    [mt, kt, nt]: [usize; 3],
    slots: Slots,
    l1: &crate::l1::Placed,
) -> Layout {
    use tt_isa::dm::{TILE_DATA, TILE_SLOT};
    let (a_at, b_at, out_at) = (
        l1.addr("matmul A"),
        l1.addr("matmul B"),
        l1.addr("matmul out"),
    );
    let mut outputs = Vec::with_capacity(mt * nt);
    for i in 0..mt {
        for j in 0..nt {
            let pairs = (0..kt)
                .map(|kk| {
                    (
                        a_at + (i * kt + kk) as u64 * slots.a,
                        b_at + (kk * nt + j) as u64 * slots.b,
                    )
                })
                .collect();
            outputs.push(OutputTile {
                pairs,
                out: out_at + (i * nt + j) as u64 * TILE_SLOT + TILE_DATA,
            });
        }
    }
    Layout {
        a_at,
        b_at,
        outputs,
        sems: MatmulSemaphores::placed(l1),
        init: l1.semaphore_init(),
    }
}

/// Tile `a` and `b` (row-major) in `in_fmt` and plan one [`OutputTile`] per
/// output tile, row-major, each accumulating its `k / 32` tile pairs in order
/// ([`plan_layout`]).
///
/// Padding is `tt_layout`'s zero, which is the identity for the accumulation.
pub fn stage_matmul(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    in_fmt: L1Format,
) -> Result<StagedMatmul, crate::runtime::RunError> {
    stage_matmul_with(a, b, [m, k, n], (in_fmt, in_fmt))
}

/// [`stage_matmul`] with `A` tiled in `formats.0` and `B` in `formats.1`, each `B` tile at the
/// stride of an `A` one (`formats.1`'s image no larger), as [`plan_layout`] places them.
pub fn stage_matmul_with(
    a: &[f32],
    b: &[f32],
    [m, k, n]: [usize; 3],
    (a_fmt, b_fmt): (L1Format, L1Format),
) -> Result<StagedMatmul, crate::runtime::RunError> {
    let tiles = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    let Layout {
        b_at,
        outputs,
        a_at: _,
        sems,
        init,
    } = plan_layout(tiles, a_fmt)?;
    let (ta, la) = tilize_f32(a, m, k, a_fmt);
    let (mut tb, lb) = tilize_f32(b, k, n, b_fmt);
    assert_eq!(la.tiles_per_matrix(), tiles[0] * tiles[1]);
    assert_eq!(lb.tiles_per_matrix(), tiles[1] * tiles[2]);
    assert_eq!(la.image().total_bytes() as u64, tile_image_bytes(a_fmt));
    let (img_a, img_b) = (
        tile_image_bytes(a_fmt) as usize,
        tile_image_bytes(b_fmt) as usize,
    );
    assert!(img_b <= img_a, "B's tile image fits A's stride");
    if img_b < img_a {
        let mut spread = vec![0u8; tb.len() / img_b * img_a];
        for (t, image) in tb.chunks_exact(img_b).enumerate() {
            spread[t * img_a..t * img_a + img_b].copy_from_slice(image);
        }
        tb = spread;
    }
    debug_assert_eq!(b_at, (MATMUL_STAGE + ta.len() as u64).next_multiple_of(16));
    Ok(StagedMatmul {
        m,
        n,
        a: ta,
        b: tb,
        b_at,
        outputs,
        sems,
        init,
    })
}

/// How operands reach `Src`, and so the precision the Matrix Unit multiplies
/// at (`UNPACR_Regular.md`; codes measured, divergence rows G and H).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SrcRoute {
    /// FP32 in L1, truncated to TF32 by the unpacker.
    Tf32FromFp32,
    /// FP32 in L1, converted to BF16 by the unpacker.
    Bf16FromFp32,
    /// BF16 in L1, moved as is.
    Bf16FromBf16,
    /// Packed block-float operands moved directly to Src.
    Bfp(crate::bfp::BfpFormat),
    /// Each operand in its own edge format (`docs/learnings/dataflow-compiler.md` §4, ADR 0004),
    /// at least one of them packed ([`SrcRoute::edges`] gives [`SrcRoute::Tf32FromFp32`] for two
    /// FP32 edges): an FP32 edge as [`SrcRoute::Tf32FromFp32`] takes it, a packed one (BF16, half
    /// the bytes, or BFP8/4/2) moved as is in its own format ([`TileFormat::src_codes`]; a packed
    /// format in with TF32 out is undefined, which ttsim refuses). A BF16 value in `Src` is a TF32
    /// one whose low three mantissa bits are clear, and BFP converts to BF16 losslessly, so the
    /// product is [`SrcRoute::Tf32FromFp32`]'s over the values the operands decode to, bit for bit
    /// (gates `step232` for a BF16 `B`, `step239` for BFP, `step241` for every pair;
    /// `docs/guide/storage-formats.md`).
    Edges { a: TileFormat, b: TileFormat },
}

/// The L1 format and `OutDataFormat` of each operand of a product: `A` (in0, into `SrcB`) and
/// `B` (in1, into `SrcA`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct SrcFormats {
    pub a: L1Format,
    pub a_out: u32,
    pub b: L1Format,
    pub b_out: u32,
}

/// Whether an edge format is FP32 (through TF32 in [`SrcRoute::Edges`]).
const fn is_fp32(format: TileFormat) -> bool {
    matches!(format.l1(), L1Format::Fp32)
}

/// The `OutDataFormat` an edge of `format` is unpacked under in [`SrcRoute::Edges`]: TF32 for
/// FP32, the format itself for a packed one (moved as is into an e8 `Src` type).
const fn edge_code(format: TileFormat) -> u32 {
    if is_fp32(format) {
        return TF32_CODE;
    }
    match format.src_codes(SrcType::Bf16) {
        Some((_, out)) => out,
        None => panic!("a packed edge unpacks into BF16"),
    }
}

impl SrcFormats {
    /// Both operands in `in_fmt`, unpacked under `out`.
    pub const fn same(in_fmt: L1Format, out: u32) -> Self {
        SrcFormats {
            a: in_fmt,
            a_out: out,
            b: in_fmt,
            b_out: out,
        }
    }
}

impl SrcRoute {
    /// The L1 format the operands are staged in, and the `OutDataFormat` code.
    pub const fn formats(self) -> (L1Format, u32) {
        match self {
            SrcRoute::Tf32FromFp32 => (L1Format::Fp32, TF32_CODE),
            SrcRoute::Bf16FromFp32 => (L1Format::Fp32, BF16_CODE),
            SrcRoute::Bf16FromBf16 => (L1Format::Bf16, BF16_CODE),
            SrcRoute::Bfp(format) => (
                format.l1_format(),
                match TileFormat::new(format.l1_format()).src_codes(SrcType::Bf16) {
                    Some((_, out)) => out,
                    None => panic!("every BFP format's code is measured"),
                },
            ),
            SrcRoute::Edges { a, .. } => (a.l1(), edge_code(a)),
        }
    }

    /// Each operand's L1 format and `OutDataFormat`. [`SrcRoute::formats`] is `A`'s, and the
    /// slot size of every L1 plan's `A` and outputs; `B`'s is [`SrcRoute::b_slot`].
    pub const fn src_formats(self) -> SrcFormats {
        match self {
            SrcRoute::Edges { a, b } => SrcFormats {
                a: a.l1(),
                a_out: edge_code(a),
                b: b.l1(),
                b_out: edge_code(b),
            },
            _ => {
                let (in_fmt, out) = self.formats();
                SrcFormats::same(in_fmt, out)
            }
        }
    }

    /// The route of two operands of edge formats `a` and `b` under the default contract: an FP32
    /// edge through TF32, a packed one moved as is ([`SrcRoute::Edges`]), and two FP32 edges
    /// [`SrcRoute::Tf32FromFp32`]. `None` for a format no gather reads or that is not one family
    /// with TF32 (`tt_isa::dm::record::GATHER_FORMATS`: FP32, BF16, BFP8/4/2).
    pub const fn edges(a: TileFormat, b: TileFormat) -> Option<SrcRoute> {
        if tt_isa::dm::record::gather_a_format(a.l1()).is_none()
            || tt_isa::dm::record::gather_b_format(b.l1()).is_none()
        {
            return None;
        }
        if is_fp32(a) && is_fp32(b) {
            Some(SrcRoute::Tf32FromFp32)
        } else {
            Some(SrcRoute::Edges { a, b })
        }
    }

    /// `B`'s format where it is packed ([`SrcRoute::Edges`]).
    pub const fn packed_b(self) -> Option<TileFormat> {
        match self {
            SrcRoute::Edges { b, .. } if !is_fp32(b) => Some(b),
            _ => None,
        }
    }

    /// Whether the kernel's unpacker can transpose this route's `B` as it unpacks it
    /// (`record::GATHER_B_UNPACK_TRANSPOSE`, [`tt_isa::unpacker::stage_transpose`]): an FP32 `B` on
    /// the TF32 route, and a BF16 `B` moved to `SrcA` as is, whose faces `Haloize_mode` transposes
    /// as it does an FP32 one's (roadmap W1; gate `step272_transposed_bf16_b`). A BFP `B` is not.
    pub fn unpacks_transposed_b(self) -> bool {
        self == SrcRoute::Tf32FromFp32 || self.packed_b() == Some(TileFormat::BF16)
    }

    /// `A`'s format where it is packed ([`SrcRoute::Edges`]).
    pub const fn packed_a(self) -> Option<TileFormat> {
        match self {
            SrcRoute::Edges { a, .. } if !is_fp32(a) => Some(a),
            _ => None,
        }
    }

    /// Bytes of a face row of a one-row `A` packed `[K / 32, 32]` in `A`'s format
    /// ([`crate::tensor::pack_row`], [`packed_a_pairs`]): 64 for FP32, 32 for BF16.
    pub const fn packed_row_bytes(self) -> u64 {
        match self.packed_a() {
            Some(format) => crate::tensor::packed_row_bytes(format),
            None => crate::tensor::packed_row_bytes(TileFormat::FP32),
        }
    }

    /// The slots of a product whose `A` is a packed row: `A`'s a [`tt_isa::dm::TILE_SLOT`] apart
    /// whatever its format (`READ_RUN` steps by it), `B`'s its own ([`SrcRoute::b_slot`]).
    pub const fn packed_row_slots(self) -> Slots {
        Slots {
            a: tt_isa::dm::TILE_SLOT,
            b: self.b_slot(),
        }
    }

    /// The route of a weight stored BF16 beside an FP32 `A`.
    pub const TF32_WITH_BF16_B: SrcRoute = SrcRoute::Edges {
        a: TileFormat::FP32,
        b: TileFormat::BF16,
    };

    /// The route of a weight stored in `format` beside an FP32 `A`.
    pub const fn tf32_with_b(format: TileFormat) -> SrcRoute {
        match SrcRoute::edges(TileFormat::FP32, format) {
            Some(route) => route,
            None => panic!("a weight format no gather reads"),
        }
    }

    /// The bytes a `B` tile takes in a GDDR-staged plan's L1: a packed `B`'s own slot (its format's,
    /// [`tt_isa::dm::record::gather_b_format`] reads it there), so a ring holds more tiles
    /// (`docs/guide/storage-formats.md`); [`tt_isa::dm::TILE_SLOT`] otherwise.
    pub const fn b_slot(self) -> u64 {
        match self.packed_b() {
            Some(format) => format.slot_bytes(),
            None => tt_isa::dm::TILE_SLOT,
        }
    }

    /// The bytes an `A` tile takes in a GDDR-staged plan's L1: a packed `A`'s own slot (its
    /// format's, [`tt_isa::dm::record::gather_a_format`] reads it there), as [`SrcRoute::b_slot`] is
    /// `B`'s; [`tt_isa::dm::TILE_SLOT`] otherwise.
    pub const fn a_slot(self) -> u64 {
        match self.packed_a() {
            Some(format) => format.slot_bytes(),
            None => tt_isa::dm::TILE_SLOT,
        }
    }

    /// Each operand's L1 format and `Src` type: `(A, B)`, `A` into `SrcB`, `B` into `SrcA`.
    pub const fn src_types(self) -> ((TileFormat, SrcType), (TileFormat, SrcType)) {
        const fn edge(format: TileFormat) -> (TileFormat, SrcType) {
            if is_fp32(format) {
                (format, SrcType::Tf32)
            } else {
                (format, SrcType::Bf16)
            }
        }
        match self {
            SrcRoute::Tf32FromFp32 => (
                (TileFormat::FP32, SrcType::Tf32),
                (TileFormat::FP32, SrcType::Tf32),
            ),
            SrcRoute::Bf16FromFp32 => (
                (TileFormat::FP32, SrcType::Bf16),
                (TileFormat::FP32, SrcType::Bf16),
            ),
            SrcRoute::Bf16FromBf16 => (
                (TileFormat::BF16, SrcType::Bf16),
                (TileFormat::BF16, SrcType::Bf16),
            ),
            SrcRoute::Bfp(f) => {
                let f = TileFormat::new(f.l1_format());
                ((f, SrcType::Bf16), (f, SrcType::Bf16))
            }
            SrcRoute::Edges { a, b } => (edge(a), edge(b)),
        }
    }

    /// The fidelity that takes every mantissa bit this route's operands bring into `Src`
    /// ([`Fidelity::full_precision`]): fewer phases than [`Fidelity::HiFi4`] where an edge brings
    /// fewer bits (BF16, BFP), the same bits (hypothesis H3, gates `step238`, `step239`,
    /// `step241`). [`Fidelity::HiFi4`] where no count takes every bit (TF32 in `SrcA`).
    pub const fn full_precision(self) -> Fidelity {
        let (a, b) = self.src_types();
        match Fidelity::full_precision(a, b) {
            Some(f) => f,
            None => Fidelity::HiFi4,
        }
    }

    /// Both operands' slots in a GDDR-staged plan's L1.
    pub const fn slots(self) -> Slots {
        Slots {
            a: self.a_slot(),
            b: self.b_slot(),
        }
    }
}

/// The bytes each operand's tile takes in a GDDR-staged plan's L1 (`A`'s, `B`'s): its format's slot
/// ([`TileFormat::slot_bytes`]), as a gather reads it there, so a packed operand's ring holds more
/// tiles. The outputs are FP32 slots ([`tt_isa::dm::TILE_SLOT`]) whatever the operands.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct Slots {
    pub a: u64,
    pub b: u64,
}

impl Slots {
    /// Two FP32 operands.
    pub const FP32: Slots = Slots {
        a: tt_isa::dm::TILE_SLOT,
        b: tt_isa::dm::TILE_SLOT,
    };
}

/// `C[m, n] = A[m, k] @ B[k, n]` for row-major `f32` operands, on the Tensix
/// tile at `tile`, in one run: tiled and zero-padded by `tt_layout`, multiplied
/// through `route` at `fidelity`, accumulated in FP32 `Dst`, packed as FP32 and
/// de-tiled.
///
/// A shape too large for one run is refused ([`RunError::DoesNotFit`],
/// [`RunError::ProgramTooLong`]); [`plan`] and [`matmul_chunked`] split one.
///
/// [`RunError::DoesNotFit`]: crate::runtime::RunError::DoesNotFit
/// [`RunError::ProgramTooLong`]: crate::runtime::RunError::ProgramTooLong
#[allow(clippy::too_many_arguments)]
pub fn matmul<T: tt_device::Transport, N: tt_isa::noc::NocId>(
    dev: &mut tt_device::Device<T>,
    tile: tt_isa::noc::NocCoord<N>,
    images: &crate::runtime::RoleImages<'_>,
    a: &[f32],
    b: &[f32],
    mkn: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    budget: u64,
) -> Result<Vec<f32>, crate::runtime::RunError> {
    matmul_with(a, b, mkn, route, fidelity, |kernel| {
        crate::runtime::run(dev, tile, images, kernel, budget)
    })
}

/// [`matmul`], with the kernel handed to `run` -- [`crate::runtime::run`], or a
/// [`crate::runtime::Resident`]'s `run` -- instead of a fixed runner.
pub fn matmul_with(
    a: &[f32],
    b: &[f32],
    [m, k, n]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    run: impl FnOnce(
        &crate::runtime::Kernel<'_>,
    ) -> Result<crate::runtime::Outcome, crate::runtime::RunError>,
) -> Result<Vec<f32>, crate::runtime::RunError> {
    use crate::runtime::{Kernel, Schedule};
    let fmts = route.src_formats();
    let staged = stage_matmul_with(a, b, [m, k, n], (fmts.a, fmts.b))?;
    let tiles = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    let roles = programs(
        (tiles, Staging::Host),
        route,
        fidelity,
        staged.sems,
        LiveRows::All,
        || matmul_roles_with(&staged.outputs, staged.sems, fmts, fidelity),
    );
    let [unpack, math, pack] = &*roles;
    let stage = [
        (MATMUL_STAGE, staged.a.as_slice()),
        (staged.b_at, staged.b.as_slice()),
    ];
    let read_back = [(MATMUL_OUT, staged.out_bytes())];
    let kernel = Kernel {
        stage: &stage,
        read_back: &read_back,
        // Every run leaves its semaphores as it found them (`MatmulSemaphores`).
        restores_semaphores: true,
        ..Kernel::new([unpack, math, pack], Schedule::Concurrent(&staged.init))
    };
    let out = run(&kernel)?;
    Ok(detilize_packed(&out.l1[0], m, n))
}

// --- Chunking -----------------------------------------------------------------

/// The shape of every run a large matmul is split into, in 32x32 tiles:
/// `[mc, kc, nc]`. The last chunk along each axis may be smaller.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ChunkShape {
    pub tiles: [usize; 3],
}

/// Whether a `[mc, kc, nc]`-tile run fits: its L1 layout ([`plan_layout`]) and
/// every role program in its slot, measured by building the programs rather than
/// by a formula that could drift from them.
pub fn chunk_fits(tiles: [usize; 3], route: SrcRoute, fidelity: Fidelity) -> bool {
    chunk_fits_in(tiles, route, fidelity, Staging::Host)
}

/// How many columns a job of a product with a BF16 `B` (compact rings, [`SrcRoute::b_slot`]) is
/// planned to take (`docs/guide/storage-formats.md`). Its rings are compact whichever.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Bf16Plans {
    /// An FP32 `B`'s columns: the same jobs in about half the bytes.
    F32,
    /// As many columns as fit the bytes an FP32 `B`'s ring takes (3 against 2 at `K` = 2048): more
    /// of a product read ahead a unit, its ring no lower in `DATA`.
    Ring,
    /// As many as fit the arena (twice an FP32 `B`'s at `K` = 2048). Measured slower on the 1.7B:
    /// its rings reach below the ops between products, so busy units no longer read them ahead.
    Wide,
}

/// [`Bf16Plans`], process-wide: `TT_BF16_PLANS=f32|ring|wide` at first use, [`set_bf16_plans`].
static BF16_PLANS: std::sync::OnceLock<std::sync::atomic::AtomicU8> = std::sync::OnceLock::new();

fn bf16_plans_cell() -> &'static std::sync::atomic::AtomicU8 {
    BF16_PLANS.get_or_init(|| {
        let mode = match std::env::var("TT_BF16_PLANS").as_deref() {
            Ok("f32") | Err(_) => Bf16Plans::F32,
            Ok("ring") => Bf16Plans::Ring,
            Ok("wide") => Bf16Plans::Wide,
            Ok(other) => panic!("TT_BF16_PLANS={other}: f32, ring or wide"),
        };
        std::sync::atomic::AtomicU8::new(mode as u8)
    })
}

/// The current [`Bf16Plans`].
pub fn bf16_plans() -> Bf16Plans {
    match bf16_plans_cell().load(std::sync::atomic::Ordering::Relaxed) {
        0 => Bf16Plans::F32,
        1 => Bf16Plans::Ring,
        _ => Bf16Plans::Wide,
    }
}

/// Set [`Bf16Plans`], process-wide. The plan caches key on it.
pub fn set_bf16_plans(mode: Bf16Plans) {
    bf16_plans_cell().store(mode as u8, std::sync::atomic::Ordering::Relaxed);
}

/// The slots a product's width is first planned with ([`plan_uncached`]): [`SrcRoute::slots`]
/// under [`Bf16Plans::Wide`], else FP32 operands'. A packed operand then lays out in no more room
/// than the plan's.
fn planned_slots_of(route: SrcRoute) -> Slots {
    match bf16_plans() {
        Bf16Plans::Wide => route.slots(),
        _ => Slots::FP32,
    }
}

/// [`chunk_fits`] for either [`Staging`]. Its probe plans the operands at [`planned_slots_of`].
pub fn chunk_fits_in(
    tiles: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    staging: Staging,
) -> bool {
    chunk_fits_at(tiles, route, fidelity, staging, planned_slots_of(route))
}

/// [`chunk_fits_in`] with the operands' tiles `slots` apart.
fn chunk_fits_at(
    tiles: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    staging: Staging,
    slots: Slots,
) -> bool {
    let in_fmt = route.formats().0;
    // Slots hold FP32 and BF16, and any edge format a gather reads ([`SrcRoute::Edges`]).
    let slotted = matches!(in_fmt, L1Format::Fp32 | L1Format::Bf16)
        || matches!(route, SrcRoute::Edges { .. });
    if staging != Staging::Host && !slotted {
        return false;
    }
    let Ok(layout) = plan_layout_route(tiles, in_fmt, staging, slots) else {
        return false;
    };
    let roles = programs(
        (tiles, staging),
        route,
        fidelity,
        layout.sems,
        LiveRows::All,
        || matmul_roles_with(&layout.outputs, layout.sems, route.src_formats(), fidelity),
    );
    roles
        .iter()
        .all(|p| p.len() <= tt_isa::mailbox::PROGRAM_MAX as usize)
}

/// The three role programs of a `tiles`-shaped run, built once per process.
///
/// They depend on nothing but the shape, the route and the fidelity -- the L1
/// layout is a function of the shape ([`plan_layout`]) -- and building them was
/// most of a chunk's host time: [`plan`] builds every candidate it probes, on
/// every call. `build` must be `matmul_roles` over that shape's layout.
pub(crate) fn programs(
    tiles: ([usize; 3], Staging),
    route: SrcRoute,
    fidelity: Fidelity,
    sems: MatmulSemaphores,
    live: LiveRows,
    build: impl FnOnce() -> [Vec<Instruction>; 3],
) -> std::sync::Arc<[Vec<Instruction>; 3]> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    // The semaphores are part of the programs: the same shape planned beside
    // another kernel may be given different ones.
    // The programs name the layout's addresses, planned in the arena (`crate::l1::arena`).
    type Key = (
        ([usize; 3], Staging),
        SrcRoute,
        Fidelity,
        MatmulSemaphores,
        LiveRows,
        u64,
        PairOrder,
    );
    type Roles = Arc<[Vec<Instruction>; 3]>;
    static CACHE: OnceLock<Mutex<HashMap<Key, Roles>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let key = (
        tiles,
        route,
        fidelity,
        sems,
        live,
        crate::l1::arena().end,
        pair_order(),
    );
    if let Some(p) = cache.lock().unwrap().get(&key) {
        return p.clone();
    }
    let built = Arc::new(build());
    cache.lock().unwrap().insert(key, built.clone());
    built
}

/// [`programs`] for [`matmul_kernel`]: the programs and their MOP
/// configurations, built once per process.
#[allow(clippy::too_many_arguments)]
pub(crate) fn kernel_programs(
    tiles: [usize; 3],
    half: u32,
    route: SrcRoute,
    fidelity: Fidelity,
    sems: MatmulSemaphores,
    allow_mop: bool,
    b_transposed: bool,
    live: LiveRows,
    out: Out,
    build: impl FnOnce() -> ([Vec<Instruction>; 3], [Option<MopConfig>; 3]),
) -> (
    std::sync::Arc<[Vec<Instruction>; 3]>,
    [Option<MopConfig>; 3],
) {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    // `half`: the half of a double-buffered pair (`Staging::SlotsHalf`), whose
    // programs name addresses `half()` apart under the same semaphores -- or any
    // other layout a caller tells apart (a K-streamed chunk's).
    type Key = (
        [usize; 3],
        u32,
        SrcRoute,
        Fidelity,
        MatmulSemaphores,
        bool,
        bool,
        LiveRows,
        Out,
        u64,
        u64,
        PairOrder,
    );
    type Value = (Arc<[Vec<Instruction>; 3]>, [Option<MopConfig>; 3]);
    static CACHE: OnceLock<Mutex<HashMap<Key, Value>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let key = (
        tiles,
        half,
        route,
        fidelity,
        sems,
        allow_mop,
        b_transposed,
        live,
        out,
        // The layout was planned in the arena (`crate::l1::arena`), `B`'s ring against
        // `crate::l1::ring_end`.
        crate::l1::arena().end,
        crate::l1::ring_end(),
        pair_order(),
    );
    if let Some(p) = cache.lock().unwrap().get(&key) {
        return p.clone();
    }
    let (roles, mop) = build();
    let built = (Arc::new(roles), mop);
    cache.lock().unwrap().insert(key, built.clone());
    built
}

/// The chunk shape for `A[m, k] @ B[k, n]`: `K` whole if at all possible,
/// because splitting it moves part of the accumulation to the host; then the
/// largest `mc * nc` that fits.
///
/// `None` only if not even a single `[1, 1, 1]`-tile run fits, which would be a
/// bug in this crate.
pub fn plan(mkn: [usize; 3], route: SrcRoute, fidelity: Fidelity) -> Option<ChunkShape> {
    plan_in(mkn, route, fidelity, Staging::Host)
}

/// [`plan`] for either [`Staging`], cached per process. It notes, hit or miss, the arena end its
/// answer needs ([`plan_floor`]), not the probes it made to find it.
pub fn plan_in(
    mkn: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    staging: Staging,
) -> Option<ChunkShape> {
    let (p, floor) = plan_floor(mkn, route, fidelity, staging);
    crate::l1::note_planned(crate::l1::Planned {
        top: 0,
        need: floor,
    });
    p
}

/// [`plan_in`] without noting, and the lowest arena end ([`crate::l1::arena`]) at which its
/// answer is the same: the chunk it chose is the widest that fits, so it stands while that chunk's
/// own probe layout fits (`A` unpacked, as [`chunk_fits_in`] lays it out), and a smaller arena
/// narrows it (`docs/guide/l1-residency.md`: at `K` = 2048, `DATA.end` less 110,464
/// bytes). [`Staging::SlotsHalf`] holds it in [`half`] the arena, which keeps it while the arena
/// is twice the probe on [`half`]'s 4096-byte boundary. 0 for [`Staging::Host`], whose layout is
/// not planned in the arena.
pub fn plan_floor(
    mkn: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    staging: Staging,
) -> (Option<ChunkShape>, u64) {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    // By the arena's end too (`crate::l1::arena`): what fits it.
    type Key = ([usize; 3], SrcRoute, Fidelity, Staging, u64, Bf16Plans);
    type Value = (Option<ChunkShape>, u64);
    static CACHE: OnceLock<Mutex<HashMap<Key, Value>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let key = (
        mkn,
        route,
        fidelity,
        staging,
        crate::l1::arena().end,
        bf16_plans(),
    );
    if let Some(p) = cache.lock().unwrap().get(&key) {
        return *p;
    }
    let p = crate::l1::unnoted(|| {
        let mut p = plan_uncached(mkn, route, fidelity, staging);
        // A BF16 `B`'s ring in the bytes an FP32 one's takes: the most columns up to that which fit.
        let ring = route.packed_b().is_some()
            && bf16_plans() == Bf16Plans::Ring
            && staging != Staging::Host;
        if let (Some(s), true) = (p.as_mut(), ring) {
            let [mc, kc, nc] = s.tiles;
            let most = (nc as u64 * tt_isa::dm::TILE_SLOT / route.b_slot()) as usize;
            let nt = mkn[2].div_ceil(32).max(1);
            if let Some(wider) = (nc + 1..=most.min(nt))
                .rev()
                .find(|&w| chunk_fits_at([mc, kc, w], route, fidelity, staging, route.slots()))
            {
                s.tiles = [mc, kc, wider];
            }
        }
        // The floor of what is laid out: compact past `Bf16Plans::F32` (whose floor stays an FP32
        // `B`'s probe, as before compact rings).
        let floor_slot = match bf16_plans() {
            Bf16Plans::F32 => planned_slots_of(route),
            _ => route.slots(),
        };
        let floor = match (p, staging) {
            (None, _) | (_, Staging::Host) => 0,
            (Some(s), _) => {
                crate::l1::take_planned();
                let laid =
                    plan_layout_route(s.tiles, route.formats().0, staging, floor_slot).is_ok();
                let need = crate::l1::take_planned().need;
                let base = tt_isa::l1::DATA.base;
                match staging {
                    _ if !laid || need <= base => 0,
                    Staging::SlotsHalf => base + 2 * (need - base).next_multiple_of(4096),
                    _ => need,
                }
            }
        };
        (p, floor)
    });
    cache.lock().unwrap().insert(key, p);
    p
}

/// [`plan_floor`] in an arena ending at `arena_end`: what a capture keeping a region down to there
/// would plan. Dev-facing: a probe reporting the block width a region leaves a product.
#[doc(hidden)]
pub fn probe_plan_at(
    arena_end: u64,
    mkn: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    staging: Staging,
) -> (Option<ChunkShape>, u64) {
    let was = crate::l1::set_arena_end(arena_end);
    let p = plan_floor(mkn, route, fidelity, staging);
    crate::l1::set_arena_end(was);
    p
}

fn plan_uncached(
    [m, k, n]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    staging: Staging,
) -> Option<ChunkShape> {
    let [mt, kt, nt] = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)].map(|t| t.max(1));
    let mut kc = kt;
    loop {
        // For each nc, the largest mc that fits, by bisection: fitting is
        // monotone in each axis.
        let mut best: Option<[usize; 3]> = None;
        for nc in (1..=nt).rev() {
            if let Some(b) = best {
                if nc * mt <= b[0] * b[2] {
                    break;
                }
            }
            let fits = |mc: usize| chunk_fits_in([mc, kc, nc], route, fidelity, staging);
            if !fits(1) {
                continue;
            }
            let (mut lo, mut hi) = (1, mt);
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                if fits(mid) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            if best.is_none_or(|b| lo * nc > b[0] * b[2]) {
                best = Some([lo, kc, nc]);
            }
        }
        if let Some(tiles) = best {
            return Some(ChunkShape { tiles });
        }
        if kc == 1 {
            return None;
        }
        kc = kc.div_ceil(2);
    }
}

/// `A[m, k] @ B[k, n]`, row-major, in as many runs of `run` as [`plan`] says,
/// each on a row-major block `A[mi, ki] @ B[ki, nj]` given as `(a, b, [rows,
/// inner, cols])`.
///
/// When `K` is split, the partial products are summed on the host in FP32, in
/// `K` order, **which is not the accumulation order of one run** -- the device
/// sums the whole of `K` in `Dst` -- so a split matmul is not bit-identical to an
/// unsplit one unless every partial sum is exact. [`plan`] keeps `K` whole
/// whenever it can.
pub fn matmul_chunked<E>(
    a: &[f32],
    b: &[f32],
    [m, k, n]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    mut run: impl FnMut(&[f32], &[f32], [usize; 3]) -> Result<Vec<f32>, E>,
) -> Result<Vec<f32>, E>
where
    E: From<crate::runtime::RunError>,
{
    assert_eq!(a.len(), m * k, "A is not [m, k]");
    assert_eq!(b.len(), k * n, "B is not [k, n]");
    let mut c = vec![0f32; m * n];
    if m == 0 || n == 0 {
        return Ok(c);
    }
    if k == 0 {
        return Ok(c);
    }
    let ChunkShape {
        tiles: [mc, kc, nc],
    } = plan([m, k, n], route, fidelity).ok_or(crate::runtime::RunError::DoesNotFit {
        what: "a single-tile matmul",
        bytes: 0,
        limit: 0,
    })?;
    let [mr, kr, nr] = [mc * 32, kc * 32, nc * 32];
    for i0 in (0..m).step_by(mr) {
        let rows = mr.min(m - i0);
        for j0 in (0..n).step_by(nr) {
            let cols = nr.min(n - j0);
            for (step, k0) in (0..k).step_by(kr).enumerate() {
                let inner = kr.min(k - k0);
                let sub_a: Vec<f32> = (i0..i0 + rows)
                    .flat_map(|r| a[r * k + k0..r * k + k0 + inner].iter().copied())
                    .collect();
                let sub_b: Vec<f32> = (k0..k0 + inner)
                    .flat_map(|r| b[r * n + j0..r * n + j0 + cols].iter().copied())
                    .collect();
                let part = run(&sub_a, &sub_b, [rows, inner, cols])?;
                for r in 0..rows {
                    for q in 0..cols {
                        let dst = &mut c[(i0 + r) * n + j0 + q];
                        let v = part[r * cols + q];
                        *dst = if step == 0 { v } else { *dst + v };
                    }
                }
            }
        }
    }
    Ok(c)
}

#[cfg(test)]
#[path = "matmul_order.rs"]
pub(crate) mod order;

#[cfg(test)]
mod tests {
    /// The block kernels' instruction census (`docs/guide/matmul.md`): for
    /// the blocks the prefill probe chooses, each role's words the runner pushes a K-tile pair,
    /// by mnemonic, for a first chunk and a continuing one. K0 found the kernel bound by T0's and
    /// T2's pushing (~15 and ~11 words a pair at H1); this says which words they are. Prints with
    /// `--nocapture`.
    #[test]
    fn block_kernel_census() {
        use super::*;
        use std::collections::BTreeMap;
        let cases: [(&str, [usize; 3], TileFormat, Fidelity); 8] = [
            // Deep `K` chunks (review K1, H23): where T0 binds again.
            (
                "H1 deep HiFi2",
                [4, 16, 4],
                TileFormat::BF16,
                Fidelity::HiFi2,
            ),
            ("H1 deep LoFi", [4, 16, 4], TileFormat::BFP8, Fidelity::Lo),
            (
                "H1 deep wide",
                [2, 16, 8],
                TileFormat::BF16,
                Fidelity::HiFi2,
            ),
            ("H1 HiFi2", [8, 3, 9], TileFormat::BF16, Fidelity::HiFi2),
            ("H1 LoFi", [8, 4, 9], TileFormat::BFP8, Fidelity::Lo),
            (
                "[2048,8192] HiFi2",
                [8, 4, 6],
                TileFormat::BF16,
                Fidelity::HiFi2,
            ),
            (
                "512 down HiFi2",
                [4, 12, 8],
                TileFormat::BF16,
                Fidelity::HiFi2,
            ),
            ("512 down LoFi", [4, 8, 6], TileFormat::BFP8, Fidelity::Lo),
        ];
        for (what, tiles, b, fidelity) in cases {
            let route = SrcRoute::edges(TileFormat::BF16, b).unwrap();
            let mut layout = block_stream_layout(tiles, route.slots()).unwrap();
            layout.b_by_column = true;
            let pairs = (tiles[0] * tiles[1] * tiles[2]) as f64;
            let plan = dst_row_plan(tiles[2]).expect("subblocks by default");
            for c in [0, 1] {
                let (roles, loops) = block_stream_kernel_subblocked(
                    &layout,
                    c,
                    tiles,
                    route,
                    fidelity,
                    false,
                    LiveRows::All,
                    &plan,
                    Out::Fp32,
                )
                .expect("the subblocked kernel builds");
                let mut line = format!("{what} {tiles:?} chunk {c}:");
                for t in 0..3 {
                    let code = crate::code::Code {
                        ins: roles[t].clone(),
                        loops: loops[t].clone(),
                    };
                    let pushed = code.expand();
                    let mut by: BTreeMap<&str, usize> = BTreeMap::new();
                    for i in &pushed {
                        *by.entry(i.def().mnemonic()).or_default() += 1;
                    }
                    let mut top: Vec<_> = by.into_iter().collect();
                    top.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
                    let top: Vec<String> = top
                        .iter()
                        .take(10)
                        .map(|(m, n)| format!("{m} {:.2}", *n as f64 / pairs))
                        .collect();
                    line += &format!(
                        "\n  T{t}: {} words stored, {} pushed, {:.2} a pair: {}",
                        roles[t].len(),
                        pushed.len(),
                        pushed.len() as f64 / pairs,
                        top.join(", ")
                    );
                }
                println!("{line}");
            }
        }
    }

    /// [`PairOrder::Auto`] holds both tiles whole exactly where each operand's unpack is measured
    /// whole ([`TileFormat::whole_tile_unpack`]): the routes P4 licensed as before, a packed
    /// BFP weight beside TF32 since H7, and a BF16 or BFP `A` in `SrcB` since roadmap W1; FP32 cut
    /// to BF16 is not measured.
    /// The phases each pair of edge formats needs for every mantissa bit (H3): FP32 beside FP32
    /// keeps all four (TF32 in `SrcA` has a bit no phase takes); fewer bits in an edge, fewer phases.
    #[test]
    fn full_precision_by_edges() {
        use super::{Fidelity as F, SrcRoute};
        let all = [
            TileFormat::FP32,
            TileFormat::BF16,
            TileFormat::BFP8,
            TileFormat::BFP4,
            TileFormat::BFP2,
        ];
        for a in all {
            for b in all {
                let r = SrcRoute::edges(a, b).unwrap();
                // TF32 in `SrcA` (`B`): all four. Else `B`'s high slice with `A`'s low one needs
                // three where `A` brings seven or more bits, `B` four or fewer; both slices of
                // `B` need two; one where both bring few.
                let wide_a = matches!(a.l1(), L1Format::Fp32 | L1Format::Bf16);
                let narrow_b = matches!(b.l1(), L1Format::Bfp4 | L1Format::Bfp2);
                let want = match (b.l1(), wide_a, narrow_b) {
                    (L1Format::Fp32, _, _) => F::HiFi4,
                    (_, true, false) => F::HiFi4,
                    (_, true, true) => F::HiFi3,
                    (_, false, false) => F::HiFi2,
                    (_, false, true) => F::Lo,
                };
                assert_eq!(r.full_precision(), want, "{a:?} x {b:?}");
            }
        }
        assert_eq!(SrcRoute::Tf32FromFp32.full_precision(), F::HiFi4);
        assert_eq!(
            SrcRoute::Bfp(crate::bfp::BfpFormat::Bfp8).full_precision(),
            F::HiFi2
        );
        assert_eq!(
            SrcRoute::Bfp(crate::bfp::BfpFormat::Bfp4).full_precision(),
            F::Lo
        );
        assert_eq!(
            SrcRoute::tf32_with_b(TileFormat::BFP4).full_precision(),
            F::HiFi3
        );
    }

    #[test]
    fn auto_holds_tiles_whole_where_each_unpack_is_measured() {
        use super::{PairOrder, SrcRoute};
        let auto = |route: SrcRoute| PairOrder::Auto.resolve(route.src_formats());
        for (route, want) in [
            (SrcRoute::Tf32FromFp32, PairOrder::Tiles),
            (SrcRoute::TF32_WITH_BF16_B, PairOrder::Tiles),
            (SrcRoute::tf32_with_b(TileFormat::BFP8), PairOrder::Tiles),
            (SrcRoute::tf32_with_b(TileFormat::BFP4), PairOrder::Tiles),
            (SrcRoute::tf32_with_b(TileFormat::BFP2), PairOrder::Tiles),
            (SrcRoute::Bf16FromFp32, PairOrder::Faces),
            (SrcRoute::Bf16FromBf16, PairOrder::Tiles),
            (SrcRoute::Bfp(crate::bfp::BfpFormat::Bfp8), PairOrder::Tiles),
            (SrcRoute::Bfp(crate::bfp::BfpFormat::Bfp4), PairOrder::Tiles),
        ] {
            assert_eq!(auto(route), want, "{route:?}");
        }
        // Every pair of edge formats takes both tiles whole.
        let all = [
            TileFormat::FP32,
            TileFormat::BF16,
            TileFormat::BFP8,
            TileFormat::BFP4,
            TileFormat::BFP2,
        ];
        for a in all {
            for b in all {
                let route = SrcRoute::edges(a, b).unwrap();
                assert_eq!(auto(route), PairOrder::Tiles, "{a:?} x {b:?}");
            }
        }
    }

    use super::*;

    /// Every `PACR` of a kernel's pack role sees the packer configuration a whole rewrite for its
    /// output tile would give it, though only the first output's is written whole and each later
    /// one's destination alone; and the pack role grows by a few words an output, not dozens.
    #[test]
    fn the_pack_role_configures_each_output_as_a_whole_rewrite_would() {
        let pacrs = crate::code::transfers(&crate::datapath::pack_rows(TILE_DST_ROWS))
            .0
            .len();
        let mut per_output = Vec::new();
        for tiles in [[1, 2, 1], [2, 3, 5], [1, 2, 20]] {
            let layout = plan_layout(tiles, L1Format::Fp32).unwrap();
            let [_, _, pack] = matmul_items_reloading(
                &layout.outputs,
                layout.sems,
                SrcFormats::same(L1Format::Fp32, 0),
                Fidelity::HiFi4,
                None,
                false,
                LiveRows::All,
                Out::Fp32,
            );
            let stream = crate::loops::Item::unrolled(&pack);
            let (seen, _) = crate::code::transfers(&stream);
            assert_eq!(seen.len(), pacrs * layout.outputs.len(), "{tiles:?}");
            for (k, output) in layout.outputs.iter().enumerate() {
                let mut whole = ConfigWords::new();
                crate::datapath::pack_config(&mut whole, output.out);
                for config in &seen[k * pacrs..(k + 1) * pacrs] {
                    for &(addr, value) in whole.words() {
                        assert_eq!(
                            config.get(&(addr as u32)),
                            Some(&value),
                            "{tiles:?} output {k} word {addr}"
                        );
                    }
                }
            }
            let stored = crate::loops::lower_with(&pack, false).words.len();
            per_output.push((stored, layout.outputs.len()));
        }
        let (a, b) = (per_output[1], per_output[2]);
        let words_an_output = (b.0 - a.0) / (b.1 - a.1);
        // 74 words an output when each wrote the whole configuration (16 words of three
        // instructions and a separating `NOP`); its destination takes 4, the semaphores and
        // `pack_rows` the rest.
        assert!(
            words_an_output <= 32,
            "{words_an_output} pack words an output"
        );
    }

    #[test]
    fn lo_fidelity_is_the_established_encoding() {
        // Two MVMULs per face pair at LoFi, as the backend receives them.
        let l = plan_layout([1, 1, 1], L1Format::Fp32).unwrap();
        let [_, math, _] =
            matmul_roles(&l.outputs, l.sems, L1Format::Fp32, TF32_CODE, Fidelity::Lo);
        // As the backend receives them: the replays expanded.
        let math = crate::loops::frontend_stream(&math, None).unwrap();
        let mvmuls = math
            .iter()
            .filter(|i| i.word() >> 24 == encode::Mvmul::ZERO.encode().unwrap().word() >> 24)
            .count();
        assert_eq!(mvmuls, 16);
    }

    /// The semaphores are the plan's, not constants: a matmul planned alone
    /// gets two distinct ones, and the same layout with the pair swapped builds
    /// programs that differ exactly where they post and take them.
    #[test]
    fn the_roles_use_the_semaphores_they_are_given() {
        let l = plan_layout([1, 2, 1], L1Format::Fp32).unwrap();
        assert_ne!(l.sems.ready, l.sems.free);
        let swapped = MatmulSemaphores {
            ready: l.sems.free,
            free: l.sems.ready,
        };
        let a = matmul_roles(&l.outputs, l.sems, L1Format::Fp32, TF32_CODE, Fidelity::Lo);
        let b = matmul_roles(&l.outputs, swapped, L1Format::Fp32, TF32_CODE, Fidelity::Lo);
        assert_eq!(a[0], b[0], "the unpacker uses no semaphore");
        for role in [1, 2] {
            assert_eq!(a[role].len(), b[role].len());
            let differ = a[role]
                .iter()
                .zip(&b[role])
                .filter(|(x, y)| x.word() != y.word())
                .count();
            // One output tile: a take (`SEMWAIT`, `SEMGET`) and a post
            // (`SEMPOST`) per role, each naming its semaphore.
            assert_eq!(differ, 3, "role {role}");
        }
    }

    #[test]
    fn each_phase_is_one_more_mvmul_per_half() {
        let l = plan_layout([1, 1, 1], L1Format::Fp32).unwrap();
        let opcode = encode::Mvmul::ZERO.encode().unwrap().word() >> 24;
        for f in [
            Fidelity::Lo,
            Fidelity::HiFi2,
            Fidelity::HiFi3,
            Fidelity::HiFi4,
        ] {
            let [_, math, _] = matmul_roles(&l.outputs, l.sems, L1Format::Fp32, TF32_CODE, f);
            let math = crate::loops::frontend_stream(&math, None).unwrap();
            let n = math.iter().filter(|i| i.word() >> 24 == opcode).count();
            assert_eq!(n as u32, 16 * f.phases(), "{f:?}");
        }
    }

    #[test]
    fn layout_refuses_rather_than_overrunning() {
        use crate::runtime::RunError;
        // 64 FP32 A tiles alone are 263 KiB; with 64 B tiles they overrun.
        assert!(matches!(
            plan_layout([8, 8, 8], L1Format::Fp32),
            Err(RunError::DoesNotFit {
                what: "the operand tiles",
                ..
            })
        ));
        // 129 output tiles overrun the mailbox.
        assert!(matches!(
            plan_layout([129, 1, 1], L1Format::Fp32),
            Err(RunError::DoesNotFit { .. })
        ));
        assert!(plan_layout([2, 2, 2], L1Format::Fp32).is_ok());
    }

    /// A K too long for one circular buffer's page counters (found by Burn's own
    /// `transaction` test: `[408, 261120] @ [261120, 408]`) is planned in shorter K-blocks, as a K too
    /// long for L1 is. It used to panic the planner, and with it the device's server thread.
    #[test]
    fn a_k_longer_than_a_circular_buffer_holds_is_planned_in_blocks() {
        use crate::l1::MAX_CB_PAGES;
        // One block of this many K tiles needs more pages than the counters hold.
        let kt = MAX_CB_PAGES as usize + 1;
        assert!(
            !chunk_fits_in(
                [1, kt, 1],
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                Staging::Slots
            ),
            "an over-long block is refused, not a panic"
        );
        let shape = plan_in(
            [408, 261_120, 408],
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            Staging::Slots,
        )
        .expect("a long K is split into blocks that fit");
        let [_, kc, _] = shape.tiles;
        assert!(kc >= 1 && kc * 32 < 261_120, "{shape:?}");
        assert!(chunk_fits_in(
            shape.tiles,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            Staging::Slots
        ));
    }

    /// `docs/guide/l1-residency.md`: a product's plan stands in any arena ending at or
    /// above its floor, and narrows 64 bytes below it. For a one-row product with `K` whole, the
    /// floor is the widest block's probe with `A` unpacked, `(kt + 1)(nc + 1) - 1` slots: at `K` =
    /// 2048, 110,464 bytes of `DATA` left for a region. `plan_in` notes it, hit or miss.
    #[test]
    fn a_plan_stands_down_to_its_floor_and_narrows_below_it() {
        use tt_isa::{dm::TILE_SLOT, l1::DATA};
        let (route, fid) = (SrcRoute::Tf32FromFp32, Fidelity::HiFi4);
        let at = |end: u64, mkn: [usize; 3], st: Staging| {
            let was = crate::l1::set_arena_end(end);
            let p = plan_floor(mkn, route, fid, st).0;
            crate::l1::set_arena_end(was);
            p
        };
        // 1.7B `qkv`, `gate|up`, head; Qwen2.5-1.5B's `gate|up`.
        for (k, n, nc, left) in [
            (2048, 6144, 2, 110_464),
            (2048, 16_384, 2, 110_464),
            (2048, 49_152, 2, 110_464),
            (1536, 17_920, 3, 106_304),
        ] {
            let mkn = [1, k, n];
            let kt = k / 32;
            let (p, floor) = plan_floor(mkn, route, fid, Staging::Slots);
            assert_eq!(p.unwrap().tiles, [1, kt, nc], "{mkn:?}");
            assert_eq!(
                floor,
                DATA.base + TILE_SLOT * ((kt + 1) * (nc + 1) - 1) as u64,
                "{mkn:?}"
            );
            assert_eq!(DATA.end - floor, left, "{mkn:?}");
            assert_eq!(at(floor, mkn, Staging::Slots), p, "{mkn:?} at its floor");
            assert_ne!(at(floor - 64, mkn, Staging::Slots), p, "{mkn:?} below it");
            // Noted on every call, the cached ones too.
            for _ in 0..2 {
                crate::l1::take_planned();
                plan_in(mkn, route, fid, Staging::Slots);
                assert_eq!(crate::l1::take_planned().need, floor, "{mkn:?}");
            }
        }
        // Half the arena: the arena twice the probe, on `half`'s 4096-byte boundary.
        let mkn = [1024, 1024, 1024];
        let (p, floor) = plan_floor(mkn, route, fid, Staging::SlotsHalf);
        assert!(p.is_some() && floor > DATA.base);
        assert_eq!((floor - DATA.base) % (2 * 4096), 0);
        assert_eq!(at(floor, mkn, Staging::SlotsHalf), p);
        assert_ne!(at(floor - 64, mkn, Staging::SlotsHalf), p);
    }

    /// A BF16 `B` ([`SrcRoute::TF32_WITH_BF16_B`]) takes 2,112-byte slots in every slot layout
    /// (`docs/guide/storage-formats.md`): its pairs step by them, its rings take that many
    /// bytes a page, and a decode product's plan holds more columns than an FP32 `B`'s in the
    /// same arena. An FP32 `B`'s plans are unchanged.
    #[test]
    fn a_bf16_b_plans_compact_slots() {
        use tt_isa::dm::{BF16_TILE_SLOT, TILE_SLOT};
        let fid = Fidelity::HiFi4;
        let (f32_b, bf16_b) = (SrcRoute::Tf32FromFp32, SrcRoute::TF32_WITH_BF16_B);
        assert_eq!(
            (f32_b.b_slot(), bf16_b.b_slot()),
            (TILE_SLOT, BF16_TILE_SLOT)
        );
        // 1.7B `qkv`, `gate|up`, `o`; Qwen2.5-1.5B's `gate|up`: an FP32 `B`'s columns a job, as
        // many as its ring's bytes hold, or twice them.
        let plans = |mode, mkn| {
            set_bf16_plans(mode);
            let p = plan_floor(mkn, bf16_b, fid, Staging::Slots)
                .0
                .unwrap()
                .tiles;
            set_bf16_plans(Bf16Plans::F32);
            p
        };
        for (k, n, nc) in [
            (2048, 6144, 2),
            (2048, 16_384, 2),
            (2048, 2048, 2),
            (1536, 17_920, 3),
        ] {
            let f = plan_floor([1, k, n], f32_b, fid, Staging::Slots);
            let kt = k / 32;
            assert_eq!(f.0.unwrap().tiles, [1, kt, nc], "[1, {k}, {n}], FP32 B");
            assert_eq!(
                plans(Bf16Plans::F32, [1, k, n]),
                [1, kt, nc],
                "[1, {k}, {n}], BF16 B"
            );
            let ring = (nc as u64 * TILE_SLOT / BF16_TILE_SLOT) as usize;
            assert_eq!(
                plans(Bf16Plans::Ring, [1, k, n]),
                [1, kt, ring],
                "[1, {k}, {n}], ring"
            );
            assert_eq!(
                plans(Bf16Plans::Wide, [1, k, n]),
                [1, kt, 2 * nc],
                "[1, {k}, {n}], wide"
            );
        }
        let tiles = [2, 5, 3];
        for st in [Staging::Slots, Staging::SlotsHalf] {
            let l = plan_layout_route(
                tiles,
                L1Format::Fp32,
                st,
                Slots {
                    a: TILE_SLOT,
                    b: BF16_TILE_SLOT,
                },
            )
            .unwrap();
            for (o, out) in l.outputs.iter().enumerate() {
                let (i, j) = (o / 3, o % 3);
                for (kk, &(a, b)) in out.pairs.iter().enumerate() {
                    assert_eq!(a, l.a_at + ((i * 5 + kk) as u64) * TILE_SLOT);
                    assert_eq!(b, l.b_at + ((kk * 3 + j) as u64) * BF16_TILE_SLOT);
                }
            }
        }
        let (kb, _) = k_block_layout_with(
            7,
            2,
            Slots {
                a: TILE_SLOT,
                b: BF16_TILE_SLOT,
            },
        )
        .unwrap();
        assert!(kb.outputs[0]
            .pairs
            .windows(2)
            .all(|p| p[1].1 - p[0].1 == BF16_TILE_SLOT));
        let s = k_stream_layout(16, 2, BF16_TILE_SLOT).unwrap();
        let (c, _) = s.chunk(1, 16, 16, 64);
        assert!(c.outputs[0]
            .pairs
            .windows(2)
            .all(|p| p[1].1 - p[0].1 == BF16_TILE_SLOT));
        assert!(s.b_at[0].abs_diff(s.b_at[1]) >= 16 * BF16_TILE_SLOT);
        let bl = block_stream_layout(
            [2, 4, 3],
            Slots {
                a: TILE_SLOT,
                b: BF16_TILE_SLOT,
            },
        )
        .unwrap();
        let (c, _) = bl.chunk(0, [2, 4, 3]);
        assert_eq!(
            c.outputs[4].pairs[3].1,
            bl.b_at[0] + (3 * 3 + 1) * BF16_TILE_SLOT
        );
        assert_eq!(
            block_stream_bytes(
                [2, 4, 3],
                Slots {
                    a: TILE_SLOT,
                    b: BF16_TILE_SLOT
                }
            ),
            2 * ((8 + 6) * TILE_SLOT + 12 * BF16_TILE_SLOT)
        );
        // A packed `A` likewise: its tiles its own slot apart, the outputs FP32 slots.
        let packed_a = Slots {
            a: BF16_TILE_SLOT,
            b: TILE_SLOT,
        };
        let bl = block_stream_layout([2, 4, 3], packed_a).unwrap();
        let (c, _) = bl.chunk(1, [2, 4, 3]);
        assert_eq!(
            c.outputs[4].pairs[3].0,
            bl.a_at[1] + (4 + 3) * BF16_TILE_SLOT
        );
        assert_eq!(
            block_stream_bytes([2, 4, 3], packed_a),
            2 * (8 * BF16_TILE_SLOT + (6 + 12) * TILE_SLOT)
        );
        let l = plan_layout_route([2, 5, 3], L1Format::Fp32, Staging::Slots, packed_a).unwrap();
        assert_eq!(l.outputs[4].pairs[3].0, l.a_at + (5 + 3) * BF16_TILE_SLOT);
    }

    #[test]
    fn the_plan_fits_and_is_maximal_along_n() {
        for (shape, fid) in [
            ([64, 784, 128], Fidelity::HiFi4),
            ([64, 784, 128], Fidelity::Lo),
            ([64, 128, 10], Fidelity::HiFi4),
            ([1, 1, 1], Fidelity::HiFi4),
            ([2048, 32, 2048], Fidelity::Lo),
        ] {
            let ChunkShape { tiles } = plan(shape, SrcRoute::Tf32FromFp32, fid).unwrap();
            assert!(
                chunk_fits(tiles, SrcRoute::Tf32FromFp32, fid),
                "{shape:?} {tiles:?}"
            );
            let nt = shape[2].div_ceil(32);
            if tiles[2] < nt {
                let wider = [tiles[0], tiles[1], tiles[2] + 1];
                assert!(
                    !chunk_fits(wider, SrcRoute::Tf32FromFp32, fid),
                    "{shape:?} {tiles:?}"
                );
            }
        }
    }

    #[test]
    fn chunking_reassembles_the_whole_product() {
        // Small-integer operands, so every order of summation is exact and the
        // host reference is the answer. The "device" here is the host.
        let [m, k, n] = [70, 900, 150];
        let a: Vec<f32> = (0..m * k).map(|i| ((i * 7) % 5) as f32 - 2.0).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i * 3) % 7) as f32 - 3.0).collect();
        let host = |a: &[f32], b: &[f32], [m, k, n]: [usize; 3]| -> Vec<f32> {
            (0..m * n)
                .map(|x| (0..k).map(|q| a[x / n * k + q] * b[q * n + x % n]).sum())
                .collect()
        };
        let mut runs = 0;
        let c = matmul_chunked::<crate::runtime::RunError>(
            &a,
            &b,
            [m, k, n],
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            |a, b, mkn| {
                runs += 1;
                Ok(host(a, b, mkn))
            },
        )
        .unwrap();
        assert!(runs > 1, "the shape must need more than one run");
        assert_eq!(c, host(&a, &b, [m, k, n]));
    }
}

#[cfg(test)]
mod loop_tests {
    use super::*;

    /// The lowered roles are the unrolled ones, as the frontend expands them
    /// (`crate::loops::frontend_stream`), at every fidelity and over block
    /// shapes with several outputs and tile pairs; and the face blocks are
    /// shared: a pair costs one `REPLAY` on the math role at LoFi.
    #[test]
    fn the_lowered_roles_are_the_unrolled_ones() {
        for tiles in [[1usize, 1, 1], [2, 16, 3], [1, 25, 4]] {
            let layout = plan_layout_in(tiles, L1Format::Fp32, Staging::Slots).unwrap();
            for f in [Fidelity::Lo, Fidelity::HiFi2, Fidelity::HiFi4] {
                let items = matmul_items(&layout.outputs, layout.sems, L1Format::Fp32, 0, f);
                for (r, it) in items.iter().enumerate() {
                    for allow_mop in [false, true] {
                        let l = crate::loops::lower_with(it, allow_mop);
                        let got = crate::loops::frontend_stream(&l.words, l.mop.as_ref()).unwrap();
                        assert!(
                            got == Item::unrolled(it),
                            "{tiles:?} {f:?} role {r} mop {allow_mop}"
                        );
                    }
                }
                // What a GDDR kernel carries: the words with their MOP configurations.
                let (words, mop) = matmul_kernel(
                    &layout.outputs,
                    layout.sems,
                    L1Format::Fp32,
                    0,
                    f,
                    true,
                    false,
                    LiveRows::All,
                );
                for r in 0..3 {
                    let got = crate::loops::frontend_stream(&words[r], mop[r].as_ref()).unwrap();
                    assert!(
                        got == Item::unrolled(&items[r]),
                        "{tiles:?} {f:?} kernel role {r}"
                    );
                }
                if f == Fidelity::Lo && tiles[1] > 1 {
                    // A pair costs about one word on the math role at LoFi:
                    // the body recorded once, every other pair a REPLAY.
                    let math = crate::loops::lower_with(&items[1], false);
                    let pairs = tiles[0] * tiles[1] * tiles[2];
                    assert!(
                        math.words.len() < pairs + 80,
                        "{tiles:?}: {} words for {pairs} pairs",
                        math.words.len()
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod fast_layout {
    use super::*;

    fn values(n: usize) -> Vec<f32> {
        (0..n).map(|i| (i as f32) * 0.5 - 7.25).collect()
    }

    #[test]
    fn fast_tilize_is_tt_layouts() {
        for (rows, cols) in [
            (1usize, 1usize),
            (32, 32),
            (64, 784),
            (33, 17),
            (100, 70),
            (7, 129),
            // Enough tiles to split over threads, with ragged edges.
            (1000, 1000),
            (4096, 600),
        ] {
            let v = values(rows * cols);
            let (want, _) = tilize_f32(&v, rows, cols, L1Format::Fp32);
            assert!(tilize_f32_fp32(&v, rows, cols) == want, "[{rows}, {cols}]");
        }
    }

    /// `cargo test --release -p tt-kernels --lib tilize_speed -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark"]
    fn tilize_speed() {
        let (rows, cols) = (1024, 1024);
        let v = values(rows * cols);
        let t = std::time::Instant::now();
        let bits: Vec<u32> = v.iter().map(|x| x.to_bits()).collect();
        let back: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
        println!("to_bits and back {:?}", t.elapsed());
        let t = std::time::Instant::now();
        let img = tilize_f32_fp32(&back, rows, cols);
        println!("tilize {:?} ({} B)", t.elapsed(), img.len());
    }

    #[test]
    fn fast_detilize_is_tt_layouts() {
        for (rows, cols) in [
            (1usize, 1usize),
            (32, 32),
            (64, 784),
            (33, 17),
            (100, 70),
            (7, 129),
            // Enough tiles to split over threads, with ragged edges.
            (1000, 1000),
            (4096, 600),
        ] {
            let (rt, ct) = (rows.div_ceil(32), cols.div_ceil(32));
            let packed: Vec<u8> = (0..rt * ct * 4096).map(|i| (i * 31 % 251) as u8).collect();
            let a = detilize_packed(&packed, rows, cols);
            let b = detilize_packed_generic(&packed, rows, cols);
            assert!(
                a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "[{rows}, {cols}]"
            );
        }
    }
}
