//! What a profile image adds up of a run and of a streamed run's batches.

use crate::{l1_read32, l1_write32};
use tt_isa::mailbox;
use tt_isa::mailbox::role::Mailbox;

/// A run's pushing and its waits for the coprocessor after pushing, in wall-clock
/// cycles (`mailbox::trace_word::PUSH`), and a streamed run's waits on its stream and its
/// batches' retirement: compiled out without the `profile` feature, and nothing read when the
/// run does not ask for them.
pub(super) struct Totals {
    on: bool,
    push: u32,
    drain: u32,
    words: u32,
    wait: u32,
    retire: u32,
}

impl Totals {
    pub(super) fn new(on: bool) -> Self {
        Self {
            on: cfg!(feature = "profile") && on,
            push: 0,
            drain: 0,
            words: 0,
            wait: 0,
            retire: 0,
        }
    }

    /// Count `words` pushed, if measuring: unmeasured, the total stays zero.
    #[inline(always)]
    pub(super) fn counted(&mut self, words: u32) {
        if self.on {
            self.words = self.words.wrapping_add(words);
        }
    }

    /// Charge the time since `since` to waiting on the stream (T0's input wait, T2's reserve).
    #[inline(always)]
    pub(super) fn waited(&mut self, since: u32) {
        let now = self.now();
        self.wait = self.wait.wrapping_add(now.wrapping_sub(since));
    }

    /// Charge the time since `since` to retiring a batch with the other roles.
    #[inline(always)]
    pub(super) fn retired(&mut self, since: u32) {
        let now = self.now();
        self.retire = self.retire.wrapping_add(now.wrapping_sub(since));
    }

    #[inline(always)]
    pub(super) fn now(&self) -> u32 {
        if self.on {
            // SAFETY: the timestamper's counter, a documented aligned
            // register; ttsim models it (divergence row 54).
            unsafe { l1_read32(tt_isa::tensix::timestamper::WALL_CLOCK_L) }
        } else {
            0
        }
    }

    /// Charge the time since `since` to pushing; returns now.
    #[inline(always)]
    pub(super) fn pushed(&mut self, since: u32) -> u32 {
        let now = self.now();
        self.push = self.push.wrapping_add(now.wrapping_sub(since));
        now
    }

    /// Charge the time since `since` to waiting for the coprocessor.
    #[inline(always)]
    pub(super) fn drained(&mut self, since: u32) {
        let now = self.now();
        self.drain = self.drain.wrapping_add(now.wrapping_sub(since));
    }

    /// Leave the totals where the data mover reads them, before the run is
    /// acknowledged: zero when not measured, so a stale total is never read.
    pub(super) fn publish(&self, mb: Mailbox) {
        if cfg!(feature = "profile") {
            // SAFETY: fixed aligned mailbox words this runner owns.
            unsafe {
                l1_write32(mb.push_cycles(), self.push);
                l1_write32(mb.drain_cycles(), self.drain);
                l1_write32(mb.push_words(), self.words);
                l1_write32(mb.role_total(3), self.wait);
                l1_write32(mb.role_total(4), self.retire);
            }
        }
    }
}

/// A streamed run's batch table (`mailbox::BATCH_TIMES`), in a `profile` image whose T0 or T2
/// runner was asked for it (`mailbox::trace_word::BATCHES`); a no-op otherwise, and compiled out
/// without the feature. The count is cleared at the run's start, so a run that is not streamed
/// leaves none for the data mover to stamp.
pub(super) struct Batches {
    table: Option<Mailbox>,
}

impl Batches {
    pub(super) fn new(mb: Mailbox, asked: bool, thread: u32) -> Self {
        let table = (cfg!(feature = "profile") && asked && thread != 1).then_some(mb);
        if let Some(mb) = table {
            // SAFETY: this runner's own aligned mailbox word, which only it and the data mover
            // (after this run's acknowledgement) touch.
            unsafe { l1_write32(mb.batch_count(), 0) };
        }
        Self { table }
    }

    /// Batch `index`'s clock read `k`, if the table holds it.
    #[inline(always)]
    pub(super) fn record(&self, index: u32, k: u32) {
        if let Some(mb) = self.table {
            if index < mailbox::BATCH_TIMES_MAX {
                // SAFETY: the timestamper's counter, a documented aligned register (ttsim models
                // it, divergence row 54); a word of this runner's own table.
                unsafe {
                    let now = l1_read32(tt_isa::tensix::timestamper::WALL_CLOCK_L);
                    l1_write32(mb.batch_time(index, k), now);
                }
            }
        }
    }

    /// The run's batch count, written last, before the run is acknowledged.
    pub(super) fn publish(&self, count: u32) {
        if let Some(mb) = self.table {
            // SAFETY: as in `new`.
            unsafe { l1_write32(mb.batch_count(), count) };
        }
    }
}
