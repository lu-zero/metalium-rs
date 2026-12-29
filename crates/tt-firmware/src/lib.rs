//! Bare-metal runtime for the Blackhole baby RISC-V cores.
//!
//! # What this runtime does not have
//!
//! * **No `ebreak` on panic.** `ebreak` halts the core and requires an external
//!   agent to resume it, so it cannot back Rust's abort path — a panicking core
//!   would simply stop, indistinguishable from one that never started. Instead
//!   [`panic`] publishes [`status::PANICKED`] and a code to the L1 mailbox, then
//!   spins, so the host can report *why* rather than timing out.
//! * **No `fence.i`.** Zifencei is not implemented and `fence.i` executes as a
//!   `nop`. This runtime never needs it: code is written to L1 before reset is
//!   released, and leaving reset invalidates the instruction cache
//!   (`SoftReset.md:116`). Self-modifying code, or reloading a running core, would
//!   need `RISCV_IC_INVALIDATE_InvalidateAll` in Tensix backend config.
//! * **No core identity at run time.** `mhartid` reads zero on every core and
//!   `misa` lies, so which core this is comes from the link script.

#![no_std]

use core::panic::PanicInfo;
use core::ptr::{read_volatile, write_volatile};

use tt_isa::mailbox::{self, panic_code, status};

// Entry point.
//
// Sets up the stack, zeroes `.bss`, then calls `main`. Written in assembly
// because none of it is expressible in Rust: there is no stack yet.
core::arch::global_asm!(
    r#"
    .section .text.start, "ax"
    .global _start
    .type _start, @function
_start:
    // Stack lives in local data RAM. The core's own accesses stall automatically
    // while that RAM zeroes itself after reset, so no delay is needed here.
    la      sp, _stack_top

    // Zero .bss. The linker aligns both symbols to 4, so a word loop is exact.
    la      t0, __bss_start
    la      t1, __bss_end
1:
    bgeu    t0, t1, 2f
    sw      zero, 0(t0)
    addi    t0, t0, 4
    j       1b
2:
    call    {main}

    // `main` is diverging, so this is unreachable. Spin rather than fall into
    // whatever follows in L1.
3:
    j       3b
    .size _start, . - _start

    // RISCV B's reset vector, at L1 0 (`link_b.x`; no other image keeps it): on to `_start`,
    // past the word the ARC firmware counts in while the chip runs (`tt_isa::l1::ARC_COUNTER`).
    // `nop`s, never run, fill the region.
    .section .text.reset, "ax"
    .global _reset
    .type _reset, @function
_reset:
    j       _start
    .rept {reset_nops}
    nop
    .endr
    .size _reset, . - _reset
"#,
    main = sym crate::main_trampoline,
    reset_nops = const tt_isa::l1::ARC_COUNTER.end / 4 - 1,
);

extern "Rust" {
    /// Provided by the binary. Diverging: there is nothing to return to.
    fn firmware_main() -> !;
}

/// Bridges the assembly prologue to the binary's `firmware_main`.
///
/// # Safety
///
/// Called exactly once, from `_start`, with a valid stack.
#[no_mangle]
unsafe extern "C" fn main_trampoline() -> ! {
    noc::reset();
    set_status(status::RUNNING);
    unsafe { firmware_main() }
}

/// Write a word to this tile's L1.
///
/// # Safety
///
/// `offset` must be within L1 and 4-byte aligned.
#[inline]
pub unsafe fn l1_write32(offset: u64, value: u32) {
    unsafe { write_volatile(offset as *mut u32, value) }
}

/// Read a word from this tile's L1.
///
/// # Safety
///
/// As [`l1_write32`].
#[inline]
pub unsafe fn l1_read32(offset: u64) -> u32 {
    unsafe { read_volatile(offset as *const u32) }
}

extern "C" {
    /// Where this image's mailbox is, set per binary by `build.rs` from
    /// `tt_isa::mailbox::MAILBOX_BASE` (Tensix) or `tt_isa::eth::MAILBOX_BASE`
    /// (Ethernet) -- generated, so the host and the image cannot disagree. Only its
    /// address means anything.
    static __mailbox: u8;
}

/// The address of mailbox word `offset` (one of `tt_isa::mailbox::offset`).
#[inline]
pub fn mailbox_word(offset: u64) -> u64 {
    // Taking the address of a linker-defined symbol reads nothing.
    (core::ptr::addr_of!(__mailbox) as u64) + offset
}

/// Publish a status word, ensuring it is visible to the host.
pub fn set_status(value: u32) {
    // SAFETY: the mailbox is a fixed, aligned location inside L1.
    unsafe { l1_write32(mailbox_word(mailbox::offset::STATUS), value) };
    publish();
}

/// `cfg0` (CSR `0x7c0`, `TensixTile/BabyRISCV/CSRs.md`): the baby core's chicken bits.
const CFG0_DIS_BP: u32 = 1 << 1;
/// `cfg0.DisTriscCache`: when clear, adjacent `.ttinsn` instructions are
/// macro-fused into one push of up to four Tensix instructions.
const CFG0_DIS_TRISC_CACHE: u32 = 1 << 18;

/// Turn instruction gathering off on this core, as tt-metal's firmware does on
/// every RISC (`configure_gathering`, tt-metal#16439: a `REPLAY` record window
/// can be corrupted while its instructions are gathered).
///
/// Blackhole boots with gathering on. It buys nothing here: this repo's
/// firmware pushes Tensix instructions with stores, not `.ttinsn`, and
/// measuring a `.ttinsn` push with gathering on or off gave identical cycles
/// (`docs/learnings/silicon-operating-notes.md`). Off removes the hazard for free.
///
/// The sequence is tt-metal's: set `DisBp`, set `DisTriscCache`, clear `DisBp`,
/// with fences. `cfg0` is then read back, and a core where the bit did not
/// stick publishes [`panic_code::GATHERING_STILL_ON`]
/// instead of running with an unchecked assumption.
///
/// Tensix baby cores only (T0, T1, T2, B, NC): the CSR is documented for them,
/// not for the Ethernet tile's.
pub fn disable_gathering() {
    let cfg0: u32;
    // SAFETY: the custom CSR the vendored `CSRs.md` lists as `cfg0`; the same
    // sequence tt-metal runs at the start of every RISC's firmware.
    unsafe {
        core::arch::asm!(
            "csrrs zero, 0x7c0, {dis_bp}",
            "fence",
            "csrrs zero, 0x7c0, {dis_cache}",
            "csrrc zero, 0x7c0, {dis_bp}",
            "fence",
            "csrr  {cfg0}, 0x7c0",
            dis_bp = in(reg) CFG0_DIS_BP,
            dis_cache = in(reg) CFG0_DIS_TRISC_CACHE,
            cfg0 = out(reg) cfg0,
            options(nostack),
        );
    }
    if cfg0 & CFG0_DIS_TRISC_CACHE == 0 {
        fail(panic_code::GATHERING_STILL_ON);
    }
}

/// Make prior stores visible to observers outside this core.
///
/// The L0 data cache is not coherent — nothing written by the NoC, the unpackers,
/// the packers, or another baby invalidates it (`MemoryOrdering.md:59`) — and
/// store-then-load of non-overlapping ranges has no ordering guarantee in either
/// direction (`MemoryOrdering.md:54`). A `fence` is therefore not decoration: it is
/// what makes a heartbeat the host can see.
#[inline]
pub fn publish() {
    // SAFETY: `fence` has no operands and no memory-safety consequences.
    unsafe { core::arch::asm!("fence", options(nostack, preserves_flags)) };
}

/// Publish a result and mark the firmware finished.
pub fn finish(result: u32) {
    // SAFETY: fixed aligned mailbox locations.
    unsafe { l1_write32(mailbox_word(mailbox::offset::RESULT), result) };
    set_status(status::DONE);
}

/// Stop, having told the host why.
pub fn fail(code: u32) -> ! {
    // SAFETY: fixed aligned mailbox locations.
    unsafe {
        l1_write32(mailbox_word(mailbox::offset::PANIC_CODE), code);
        l1_write32(mailbox_word(mailbox::offset::STATUS), status::PANICKED);
    }
    publish();
    spin()
}

/// The low 32 bits of this core's own cycle counter (`mcycle`,
/// `TensixTile/BabyRISCV/CSRs.md:23`; every baby core has it, Ethernet's
/// included, `EthernetTile/BabyRISCV/README.md:18`).
/// For a core with no timestamper -- an Ethernet tile has none -- this is its
/// only clock. 32 bits wrap every ~3.2 s at 1.35 GHz, far longer than anything
/// it times: take differences with `wrapping_sub`. ttsim models none of the
/// counter CSRs and treats a read as fatal (divergence row 71), so only call
/// this where the host has said it is on silicon.
pub fn cycles() -> u32 {
    let lo: u32;
    // SAFETY: a CSR read, no side effects. By number, so the assembler needs
    // no Zicntr feature to accept it.
    unsafe { core::arch::asm!("csrr {lo}, 0xb00", lo = out(reg) lo, options(nomem, nostack)) };
    lo
}

/// Halt without halting the core.
///
/// A real halt would need `ebreak`, which cannot be resumed without an external
/// agent. Spinning keeps the core in a state the host can still inspect.
///
/// Deliberately *not* `core::hint::spin_loop()`. On RISC-V that emits `pause`,
/// which is Zihintpause — an extension `InstructionSet.md` does not list among
/// those Blackhole implements, putting it in `UndefinedBehavior` territory with no
/// illegal-instruction trap to catch it. ttsim rejects it outright
/// (`rv32_fence: fence_mode=0x10`), which is how this was found. An empty
/// assembly block keeps the loop from being optimised away without emitting
/// anything.
pub fn spin() -> ! {
    loop {
        // SAFETY: empty, with no operands and no memory effects.
        unsafe { core::arch::asm!("", options(nomem, nostack, preserves_flags)) };
    }
}

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    // The message is discarded: formatting it needs an allocator-free `Write`
    // implementation and several KiB of code, on a core with 4 KiB of stack. The
    // panic *location* is what debugging actually needs, and the code below stands
    // in for it until there is a reason to carry more.
    let code = if info.location().is_some() {
        panic_code::EXPLICIT
    } else {
        panic_code::ARITHMETIC
    };
    fail(code)
}

/// `memcpy`, in place of `compiler_builtins`' 484 bytes. The copies the compiler asks for are of whole
/// words between word-aligned structures (36 to 48 bytes, in the movers' records): a loop of the
/// built-in's five instructions a word, without the ~20 it runs first to find that out. Anything else
/// is copied a byte at a time.
///
/// # Safety
///
/// As C's `memcpy`: `n` readable bytes at `from`, `n` writable ones at `to`, not overlapping.
#[cfg(target_arch = "riscv32")]
#[no_mangle]
#[unsafe(naked)]
pub unsafe extern "C" fn memcpy(
    to: *mut core::ffi::c_void,
    from: *const core::ffi::c_void,
    n: usize,
) -> *mut core::ffi::c_void {
    core::arch::naked_asm!(
        "or a3, a0, a1",
        "or a3, a3, a2",
        "andi a3, a3, 3",
        "mv a4, a0",
        "add a2, a1, a2",
        "bgeu a1, a2, 3f",
        "bnez a3, 2f",
        "1:",
        "lw a5, 0(a1)",
        "addi a1, a1, 4",
        "addi a4, a4, 4",
        "sw a5, -4(a4)",
        "bltu a1, a2, 1b",
        "ret",
        "2:",
        "lbu a5, 0(a1)",
        "addi a1, a1, 1",
        "addi a4, a4, 1",
        "sb a5, -1(a4)",
        "bltu a1, a2, 2b",
        "3:",
        "ret",
    )
}

/// `memset`, as [`memcpy`] is: whole words where `to` and `n` are, else a byte at
/// a time.
///
/// # Safety
///
/// As C's `memset`: `n` writable bytes at `to`.
#[cfg(target_arch = "riscv32")]
#[no_mangle]
#[unsafe(naked)]
pub unsafe extern "C" fn memset(
    to: *mut core::ffi::c_void,
    value: core::ffi::c_int,
    n: usize,
) -> *mut core::ffi::c_void {
    core::arch::naked_asm!(
        "or a3, a0, a2",
        "andi a3, a3, 3",
        "mv a4, a0",
        "add a2, a0, a2",
        "bgeu a4, a2, 3f",
        "bnez a3, 2f",
        "andi a1, a1, 255",
        "slli a5, a1, 8",
        "or a1, a1, a5",
        "slli a5, a1, 16",
        "or a1, a1, a5",
        "1:",
        "sw a1, 0(a4)",
        "addi a4, a4, 4",
        "bltu a4, a2, 1b",
        "ret",
        "2:",
        "sb a1, 0(a4)",
        "addi a4, a4, 1",
        "bltu a4, a2, 2b",
        "3:",
        "ret",
    )
}

mod cell;
pub mod cfg;
pub mod corpus;
pub mod dataflow;
/// Calling fused `.ttinsn` code the host placed in the program cache.
pub mod fused;
pub mod noc;
pub mod tensix;
/// Run-time `.ttinsn` translation: the experiment's, behind its feature.
#[cfg(feature = "ttinsn-experiment")]
pub mod ttinsn;

pub use cell::LocalCell;
