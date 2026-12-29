// A profile image's stamps of a barrier: its marks, its phases, and the wait it put off.

/// A `BARRIER` entry's `READ_BYTES` mark, at its arrival and at its release ([`read_mark`]),
/// stamped when the barrier meets the window. Here rather than in the list loop, which every entry
/// runs: a check there cost tile-sized plain reads ~4% (`gddr_readers_by_channel`).
#[cold]
#[inline(never)]
fn barrier_mark(head: &[u32; 8]) {
    if STAMPS && trace_mode() != 0 {
        read_mark(barrier_meets_window(head));
    }
}

/// Whether a `BARRIER` entry `head` (a wait-only one standing for several of the trace's
/// barriers, `dm::BARRIER_STANDS_FOR`) meets the stamped window: its `READ_BYTES` marks are
/// stamped then, so a unit that waits across the window's start still times what its prefetch
/// issued while it waited.
fn barrier_meets_window(head: &[u32; 8]) -> bool {
    let (lo, hi) = unsafe { TRACE_WINDOW };
    let b = unsafe { TRACE_BARRIERS };
    let n = if head[4] == 1 {
        head[dm::BARRIER_STANDS_FOR]
    } else {
        1
    };
    hi == 0 || (b < hi && b.wrapping_add(n) > lo)
}

/// Whether this barrier's phases are stamped (`dm::trace_mode::RELEASE`, the profile mode's
/// release detail): set by its entry, only in an image with stamps, on RISCV B. In local data RAM,
/// set before the first list.
#[link_section = ".local"]
static mut METER: bool = false;

/// Stamp barrier phase `phase` with `cycles` (`mailbox::trace::RELEASE`), when [`METER`] is set.
/// Nothing in an image without stamps, nor on NC.
#[inline(always)]
fn release_mark(phase: u32, cycles: u32) {
    // SAFETY: one core, no interrupts.
    if STAMPS && !IS_NC && unsafe { METER } {
        release_mark_now(phase, cycles);
    }
}

#[cold]
#[inline(never)]
fn release_mark_now(phase: u32, cycles: u32) {
    use tt_isa::mailbox::trace as ev;
    let detail = phase | cycles.min(ev::RELEASE_CYCLES_MAX) << ev::RELEASE_CYCLES_SHIFT;
    trace(true, ev::RELEASE, detail);
}

/// A barrier wait's checks under [`METER`]: when the last check that had not seen the target was
/// made, so the one that does can stamp how long it may have lagged. Nothing when not metered.
struct Turn(Option<u32>);

impl Turn {
    #[inline(always)]
    fn new() -> Self {
        Self(None)
    }

    #[inline(always)]
    fn metered() -> bool {
        // SAFETY: one core, no interrupts.
        STAMPS && !IS_NC && unsafe { METER }
    }

    /// A check that has not seen the target.
    #[inline(always)]
    fn missed(&mut self) {
        if Self::metered() {
            self.0 = Some(wall_clock());
        }
    }

    /// The check that has: stamp `phase` with the cycles since the last missed one (0 if none).
    #[inline(never)]
    fn mark(&self, phase: u32) {
        if Self::metered() {
            let lag = self.0.map_or(0, |t| wall_clock().wrapping_sub(t));
            release_mark_now(phase, lag);
        }
    }
}

/// Whether the wait [`settle`] makes for the pending barrier is stamped: as its barrier entry
/// was, in `OPS` mode inside the window. In local data RAM, set at each barrier.
#[link_section = ".local"]
static mut SPLIT_WAIT_STAMPED: bool = false;

/// B met the `BARRIER` entry `head`: its mark, its row, and whether its phases are stamped, under
/// the release detail when the entry itself is ([`METER`]).
#[inline(always)]
fn barrier_met(head: &[u32; 8]) {
    barrier_mark(head);
    if TOTALS_BUILT {
        totals_row(head);
    }
    let word = trace_word();
    // SAFETY: one core, no interrupts.
    unsafe {
        METER = word & dm::trace_mode::RELEASE != 0
            && word & dm::trace_mode::MODE != 0
            && in_window();
    }
}

/// B is through the `BARRIER` entry `head`, or under split barriers has arrived at it: its mark,
/// whether its deferred wait will be stamped, and the next row's sums begun.
#[inline(always)]
fn barrier_done(head: &[u32; 8]) {
    barrier_mark(head);
    if SPLIT_BUILT {
        // SAFETY: one core, no interrupts.
        unsafe { SPLIT_WAIT_STAMPED = stamps_barriers() };
    }
    if TOTALS_BUILT {
        totals_begin();
    }
}

/// [`settle`]'s wait begins (`begin`), or ended without a refusal or with one: its clock kept for the
/// row ([`dm::b_totals::WAITED`]) unless refused, and it stamped (`dm::SPLIT_WAIT`) if its barrier
/// was. The clock is read before the stamp at both, so the host finds each from its stamp
/// (`waits::Clocks`).
#[inline(never)]
fn split_wait_mark(begin: bool, refused: bool) {
    use tt_isa::mailbox::trace as ev;
    if TOTALS_BUILT && !refused {
        split_clocks()[usize::from(!begin)] = wall_clock();
    }
    // SAFETY: one core, no interrupts.
    if unsafe { SPLIT_WAIT_STAMPED } {
        let event = if begin { ev::ENTRY_BEGIN } else { ev::ENTRY_END };
        trace(true, event, dm::SPLIT_WAIT);
    }
}

/// [`settle`]'s wait done ([`split_wait_mark`]), its result passed on. The sums go on: what of the
/// next op B ran under the barrier stays in its row.
#[inline(always)]
fn split_wait_end(result: Result<(), u32>) -> Result<(), u32> {
    if STAMPS && SPLIT_BUILT {
        split_wait_mark(false, result.is_err());
    }
    result
}

/// [`settle`]'s wait begins ([`split_wait_mark`]).
#[inline(always)]
fn split_wait_begin() {
    if STAMPS && SPLIT_BUILT {
        split_wait_mark(true, false);
    }
}

/// The clocks of B's deferred wait in the row being summed ([`dm::b_totals::WAITED`]); 0 where it
/// made none. In local data RAM; only a `profile` image keeps them.
#[link_section = ".local"]
static mut SPLIT_CLOCKS: [u32; 2] = [0; 2];

fn split_clocks() -> &'static mut [u32; 2] {
    // SAFETY: one core, no interrupts; every reference is dropped before the next is made.
    unsafe { &mut *core::ptr::addr_of_mut!(SPLIT_CLOCKS) }
}

/// Whether stamps now fall inside the window, bare or not: a `BARRIER` entry is stamped then, so
/// an op whose entries are left out is still timed by its barriers ([`window_bare`]).
#[inline(always)]
fn barrier_window() -> bool {
    window_open(true)
}

/// Whether B's deferred wait for the barrier just arrived at is stamped: as the barrier's entry
/// is, in `OPS` mode within the window, bare or not ([`wait_begin`] for the others).
#[inline(always)]
fn stamps_barriers() -> bool {
    !IS_NC && trace_mode() == dm::trace_mode::OPS && barrier_window()
}
