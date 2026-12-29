//! Pushing Tensix instructions from a baby RISC-V core.

use tt_isa::sfpu::Instruction;
use tt_isa::tensix::{self, PushesTo, TensixThread};

/// Push one Tensix instruction into this core's Tensix thread.
///
/// A push is a plain `sw` of the instruction word to `INSTRN_BUF_BASE`
/// (`PushTensixInstruction.md:5`). If the FIFO is full the core stalls
/// automatically, so there is nothing to check.
///
/// # Why `sw` rather than `.ttinsn`
///
/// `.ttinsn IMM32` is the same push expressed as an instruction in the stream —
/// the word is `IMM32` rotated left by two — which lets the T0/T1/T2
/// instruction caches fuse up to four adjacent pushes into a single cycle.
/// That is a throughput optimisation, and it costs something here: the fused
/// words live in the compressed-instruction encoding space, so they disassemble
/// as garbage, and the instruction-set gate in `tt-firmware-images/build.rs` would
/// have to stop rejecting undecodable instructions to let them through. The
/// encoding is implemented and tested in `tt_isa::sfpu`; using it belongs with
/// the rest of the performance work, when there is a measurement to justify it.
///
/// # Which core, and which thread
///
/// `C` is the core this image runs on and `Th` is the Tensix thread to reach.
/// Both are type parameters rather than arguments because the buffer address
/// depends on the *pair*, and two of the nine combinations hang the RISC-V
/// unrecoverably (`PushTensixInstruction.md:5-9`). `tt_isa::tensix::PushesTo`
/// is implemented for exactly the six that do not, so a hanging push is a
/// compile error rather than a lockup. `C` cannot be inferred -- core identity
/// is not discoverable at run time -- so every call site names it, which is the
/// point.
///
/// # Safety
///
/// The caller is responsible for the Tensix-side state the instruction assumes
/// — in particular that the backend is out of soft reset, since instructions
/// issued while it is held "might or might not be silently discarded" — and for
/// `C` actually being the core executing this code. Nothing can check the
/// latter: `mhartid` reads zero everywhere.
#[inline]
pub unsafe fn push<C, Th>(instruction: Instruction)
where
    Th: TensixThread,
    C: PushesTo<Th>,
{
    unsafe {
        core::ptr::write_volatile(
            <C as PushesTo<Th>>::INSTRN_BUF as *mut u32,
            instruction.word(),
        )
    }
}

/// Push a raw instruction word.
///
/// The corpus firmware needs this: its program arrives as words in L1, encoded
/// by the host, so there is no [`Instruction`] to push. Everything the word
/// means was decided on the host side, where the generated table is.
///
/// # Safety
///
/// As [`push`], and additionally the word must be a valid encoding — nothing
/// here checks it.
#[inline]
pub unsafe fn push_word<C, Th>(word: u32)
where
    Th: TensixThread,
    C: PushesTo<Th>,
{
    unsafe { core::ptr::write_volatile(<C as PushesTo<Th>>::INSTRN_BUF as *mut u32, word) }
}

/// Block until the Tensix coprocessor has retired every instruction this
/// thread pushed.
///
/// Required before reading `Dst`, and not optional: a push counts as processed
/// once it reaches a FIFO rather than once it executes
/// (`PushTensixInstruction.md:27`), and Auto TTSync does not cover `Dst`
/// (`AutoTTSync.md:56-65`). Without this, a read of `Dst` races the store that
/// was supposed to fill it.
///
/// # Why this is one assembly block
///
/// Two separate constraints, both from `ManualTTSync.md`, and neither
/// expressible in Rust:
///
/// * The store before the load is what orders the earlier instruction pushes
///   against the load. Its value is discarded; ordering is its only effect.
/// * The load blocks *inside the memory subsystem*, which does not by itself
///   stop the core. The `andi` consuming the result is what actually waits.
///   It is also what satisfies the load-adjacency hazard: after starting this
///   load, the core must not start another load anywhere in
///   `PC_BUF_BASE ..= +0xFFFF` — all eight Tensix semaphores included — until
///   it finishes, on pain of wrong values or a hung core. The alternative to a
///   consuming ALU instruction is seven intervening instructions.
///
/// Splitting these across statements would let the compiler schedule something
/// between them, so the sequence is emitted as one block.
#[inline]
pub fn wait_for_coprocessor() {
    // SAFETY: the address is fixed; the block has no side effects beyond the
    // documented synchronisation, and clobbers only the scratch registers it
    // declares.
    unsafe {
        core::arch::asm!(
            "sw   zero, 0({addr})",
            "lw   {tmp}, 0({addr})",
            "andi {tmp}, {tmp}, 0",
            addr = in(reg) tensix::COPROCESSOR_DONE_CHECK as u32,
            tmp = out(reg) _,
            options(nostack),
        )
    }
}

/// Block until this thread's MOP Expander has no `MOP` queued or in
/// expansion, so its configuration may change (`ManualTTSync.md:40-55`).
/// The same store, load and consuming `andi` as [`wait_for_coprocessor`],
/// for the same two reasons.
#[inline]
pub fn wait_for_mop_expander() {
    // SAFETY: as `wait_for_coprocessor`, on the expander's check word.
    unsafe {
        core::arch::asm!(
            "sw   zero, 0({addr})",
            "lw   {tmp}, 0({addr})",
            "andi {tmp}, {tmp}, 0",
            addr = in(reg) tensix::MOP_EXPANDER_DONE_CHECK as u32,
            tmp = out(reg) _,
            options(nostack),
        )
    }
}

/// Load this thread's `MopCfg` (`tt_isa::frontend::mop`): wait for the
/// expander to be idle, write the nine words, and fence so they land before
/// any later push reaches it.
pub fn load_mop_config(words: &[u32; 9]) {
    wait_for_mop_expander();
    for (k, &w) in words.iter().enumerate() {
        // SAFETY: the write-only `MopCfg` window of this core's thread;
        // the expander is idle (above).
        unsafe { core::ptr::write_volatile((tensix::MOP_CFG_BASE + 4 * k as u64) as *mut u32, w) };
    }
    crate::publish();
}

/// Read a 32-bit `Dst` element through the RISCV mapping.
///
/// Valid only when `RISC_DEST_ACCESS_CTRL_SEC[thread].fmt` selects one of the
/// 32-bit shapes (0 or 1), which is the reset default. For the 16-bit shapes a
/// word access misbehaves and `lhu` is required.
///
/// # Safety
///
/// `address` must come from [`tt_isa::sfpu::dst32_address`], and the
/// coprocessor must have retired the instruction that wrote it — see
/// [`wait_for_coprocessor`].
#[inline]
pub unsafe fn read_dst32(address: u64) -> u32 {
    unsafe { core::ptr::read_volatile(address as *const u32) }
}
