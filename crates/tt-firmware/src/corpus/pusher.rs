//! The push loop: a program's words into the instruction buffer.

use crate::tensix::{push_word, wait_for_coprocessor};
use crate::{l1_read32, publish};
use tt_isa::cfg::ConfigBank;
use tt_isa::tensix::{PushesTo, TensixThread};

/// Pushes ranges of a staged program, its block repeats expanded.
pub(super) struct Pusher<'a, Riscv, Thread> {
    pub(super) program: u64,
    pub(super) push_window: u32,
    /// A countdown rather than `i % push_window`: T2 has no remainder
    /// instruction, and the instruction-set gate refuses one.
    pub(super) until_drain: u32,
    /// Words pushed, in a `profile` image (`Totals`); 0 otherwise.
    pub(super) pushed: u32,
    /// Read-only runtime word substitutions (`mailbox::params::PARAMED`).
    pub(super) patches: &'a [(u32, u32)],
    pub(super) _p: core::marker::PhantomData<(Riscv, Thread)>,
}

impl<Riscv, Thread> Pusher<'_, Riscv, Thread>
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    /// Honour a seed directive (`tt_isa::dataflow::seed_directive`)
    /// at the head of the program, and return the first word to push (past it).
    /// The coprocessor is drained, the seed goes to the PRNG seed register by a
    /// full-width RISC-V store, a fence publishes it, and the settling interval
    /// elapses before anything that reads the generator is pushed: the restart
    /// procedure `step91_seeded_prng` validates on both cards (a `WRCFG` seed
    /// write does not restart silicon's stream).
    pub(super) fn start(&self, code_len: u32) -> u32 {
        use tt_isa::dataflow::{SEED_DIRECTIVE, SEED_SETTLE_NOPS, SEED_WORDS};
        // SAFETY: the first words of the staged program, whose length the
        // caller checked.
        if code_len < SEED_WORDS || unsafe { l1_read32(self.program) } != SEED_DIRECTIVE {
            return 0;
        }
        // SAFETY: as above.
        let seed = unsafe { l1_read32(self.program + 4) };
        wait_for_coprocessor();
        // SAFETY: the coprocessor is drained; only the generated full-width
        // seed field is written, and the fence follows before anything
        // dependent on it is pushed.
        unsafe {
            core::ptr::write_volatile(
                tt_isa::cfg::generated::global::PRNG_SEED_Seed_Val.riscv_address(ConfigBank::Bank0)
                    as *mut u32,
                seed,
            );
        }
        publish();
        for _ in 0..SEED_SETTLE_NOPS {
            // SAFETY: an ordinary RISC-V NOP, which the instruction gate allows.
            unsafe { core::arch::asm!("nop", options(nomem, nostack)) };
        }
        SEED_WORDS
    }

    /// Words `[lo, hi)`, each block repeat inside them its `count` times --
    /// the next one being the first, not yet passed, that lies inside and is
    /// not the span itself; the ones inside it its own call's.
    pub(super) fn span(&mut self, lo: u32, hi: u32, loops: &[(u32, u32, u32)]) {
        let mut at = lo;
        loop {
            let mut next: Option<(u32, u32, u32)> = None;
            for &l in loops {
                let inside = l.0 >= at && l.0 + l.1 <= hi && (l.0, l.0 + l.1) != (lo, hi);
                if inside && next.is_none_or(|n| l.0 < n.0 || (l.0 == n.0 && l.1 > n.1)) {
                    next = Some(l);
                }
            }
            let Some((start, len, count)) = next else {
                self.linear(at, hi);
                return;
            };
            self.linear(at, start);
            for _ in 0..count {
                self.span(start, start + len, loops);
            }
            at = start + len;
        }
    }

    /// Words `[lo, hi)` as they are.
    fn linear(&mut self, lo: u32, hi: u32) {
        if cfg!(feature = "profile") {
            self.pushed = self.pushed.wrapping_add(hi.saturating_sub(lo));
        }
        let mut i = lo;
        // Silicon (no push window): sixteen words read, then sixteen pushed, so
        // the loads overlap rather than each push waiting on its own load. One
        // word at a time took ~7.6 cycles a word, eight at a time 3.5, sixteen
        // 2.8 (`silicon_perf::role_push_rate`, card 0) -- and a matmul's unpack
        // and math roles push as fast as their runner can. Sixteen is what fits
        // the registers.
        if self.push_window == 0 {
            let mut clean = true;
            for &(idx, _) in self.patches {
                if idx >= lo && idx < hi {
                    clean = false;
                    break;
                }
            }
            if clean {
                while i + 16 <= hi {
                    let at = self.program + (i as u64) * 4;
                    // SAFETY: sixteen words inside the staged program, whose length
                    // was checked by the caller.
                    let w: [u32; 16] =
                        core::array::from_fn(|k| unsafe { l1_read32(at + 4 * k as u64) });
                    for word in w {
                        // SAFETY: as the loop below.
                        unsafe { push_word::<Riscv, Thread>(word) }
                    }
                    i += 16;
                }
            }
        }
        while i < hi {
            // SAFETY: the word is inside the staged program, whose length was
            // checked; `Riscv` may push to `Thread`, which the type system
            // checked; the backend is out of reset.
            let mut word = unsafe { l1_read32(self.program + (i as u64) * 4) };
            for &(idx, val) in self.patches {
                if idx == i {
                    word = val;
                }
            }
            unsafe { push_word::<Riscv, Thread>(word) }
            i += 1;
            // Flow control for the simulator (`mailbox::PUSH_WINDOW`): silicon
            // stalls a push into a full FIFO, ttsim kills the process.
            if self.push_window != 0 {
                self.until_drain -= 1;
                if self.until_drain == 0 {
                    wait_for_coprocessor();
                    self.until_drain = self.push_window;
                }
            }
        }
    }
}
