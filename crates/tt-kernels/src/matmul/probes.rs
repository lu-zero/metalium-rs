//! Process-wide probes and negative controls of a product's programs. Each is set before any program
//! is built, and off by default.

use tt_isa::backend::ConfigWords;
use tt_isa::cfg::generated::thcon;

/// A probe only (`silicon_probe_pair_cost`): each unpacker's `Throttle_mode` in a product's
/// `Src` configuration, unpacker 0 (`B`, into `SrcA`) in the low byte and unpacker 1 (`A`, into
/// `SrcB`) in the next; 0 (the default) is x1, 16 bytes a cycle from L1, and 1 and 2 ask for x2
/// and x4 (`UNPACR_Regular.md`, "Performance").
/// Process-wide, set before any product's programs are built.
pub(super) static PROBE_THROTTLE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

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
pub(super) fn with_throttle_override(pw: &mut ConfigWords) {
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

pub(super) fn skip_reload() -> bool {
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

pub(super) fn one_b_column() -> bool {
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

pub(super) fn half_whole_srcb() -> bool {
    PROBE_HALF_WHOLE_SRCB.load(std::sync::atomic::Ordering::Relaxed)
}

/// A negative control only (`step204::a_bf16_row_relayed_at_fp32_strides_is_another_product`,
/// roadmap W1): a packed row's pairs ([`packed_a_pairs`]) step by FP32's 64-byte face rows whatever
/// `A`'s format, so a BF16 row's `K` tile `kk` is unpacked from the wrong place and the product is
/// **wrong**. It shows the gate reads a BF16 row at its own strides. Process-wide, set before any
/// product's programs are built (the program caches do not key on it).
pub(super) static PROBE_FP32_ROW_STRIDES: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[doc(hidden)]
pub fn probe_fp32_row_strides(on: bool) {
    PROBE_FP32_ROW_STRIDES.store(on, std::sync::atomic::Ordering::Relaxed);
}
