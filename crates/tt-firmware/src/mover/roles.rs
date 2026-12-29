// The kernels of the tile's three roles: launched, awaited, and their batch tables logged.

/// The generation this mover last posted to the roles (`launch`), which a
/// `KERNEL_WAIT` must name. In local data RAM; zeroed at start (no
/// generation is 0).
#[link_section = ".local"]
static mut LAUNCHED: u32 = 0;

fn launched() -> &'static mut u32 {
    // SAFETY: one core, no interrupts, no reference outlives its use.
    unsafe { &mut *core::ptr::addr_of_mut!(LAUNCHED) }
}

/// Post `generation` to the three resident roles and wait for each to
/// acknowledge it (`dm::op::KERNEL`): [`launch`] then [`await_roles`].
#[inline(never)]
fn kernel(generation: u32, programs: [(u32, u32); 3]) -> Result<(), u32> {
    launch(generation, programs);
    await_roles(generation)
}

/// Point the roles at their programs, if named, and post `generation`
/// (`dm::op::LAUNCH`, and the first half of `KERNEL`). The roles' programs
/// and descriptors were staged by the host; everything this list moved
/// before is already in L1.
#[inline(never)]
fn launch(generation: u32, programs: [(u32, u32); 3]) {
    // Each role's resident program first, if named (checked by
    // `Entry::decode`), so the generation that starts the run finds it.
    for (t, (at, len)) in programs.into_iter().enumerate() {
        if at != 0 {
            let mb = Mailbox::of(t as u32);
            wr(mb.program_addr(), at);
            wr(mb.program_len(), len);
        }
    }
    publish();
    for t in 0..3 {
        wr(Mailbox::of(t).generation(), generation);
    }
    publish();
    *launched() = generation;
    let traced = trace_mode() != 0 && in_window();
    trace(traced, tt_isa::mailbox::trace::KICK, generation);
}

/// Wait for each role to acknowledge `generation`, the last one launched
/// (`dm::op::KERNEL_WAIT`, and the second half of `KERNEL`), or report
/// `ROLE` if one panics. Any other generation is `GENERATION`: the roles
/// would never acknowledge it.
///
/// The roles' acknowledgements are stores by other cores, which do not
/// invalidate this core's L0 data cache (`MemoryOrdering.md:59`): every poll
/// goes through a fence.
#[inline(never)]
fn await_roles(generation: u32) -> Result<(), u32> {
    if generation != *launched() {
        return Err(dm::error::GENERATION);
    }
    for t in 0..3 {
        let mb = Mailbox::of(t);
        loop {
            publish();
            if rd(mb.ack()) == generation {
                break;
            }
            if rd(mb.status()) == status::PANICKED {
                return Err(dm::error::ROLE);
            }
            pump(PUMP_TURN);
        }
    }
    if STAMPS && trace_mode() != 0 {
        roles_done(generation);
    }
    Ok(())
}

/// Stamp [`await_roles`]' end inside the window: `ROLES_DONE`, the math role's pushing and its
/// waits for the coprocessor if it measured them (`mailbox::trace_word::PUSH`), and the batch
/// tables ([`stamp_batches`]). The role wrote them before its acknowledgement, which
/// [`await_roles`] read through a fence.
#[cold]
#[inline(never)]
fn roles_done(generation: u32) {
    use tt_isa::mailbox::trace as ev;
    if !in_window() {
        return;
    }
    trace(true, ev::ROLES_DONE, generation);
    let math = Mailbox::of(1);
    let unit = |cycles: u32| (cycles >> ev::PUSH_UNIT_SHIFT).min(ev::DETAIL_MAX);
    let (push, drain) = (rd(math.push_cycles()), rd(math.drain_cycles()));
    if push != 0 || drain != 0 {
        trace(true, ev::ROLE_PUSH, unit(push));
        trace(true, ev::ROLE_DRAIN, unit(drain));
        trace(true, ev::ROLE_WORDS, unit(rd(math.push_words())));
    }
    stamp_batches();
}

/// After a stamped `ROLES_DONE`: T0's and T2's batch tables (`mailbox::BATCH_TIMES`), if the
/// kernel was a streamed run that kept them (`mailbox::trace_word::BATCHES`), copied into B's
/// batch log (`dm::BATCH_LOG`) as one record with the three roles' run totals after them
/// (`mailbox::ROLE_TOTAL_WORDS` each), and one `BATCH_BASE` stamp naming it; then the
/// tables' counts cleared, so a table is logged once. The roles wrote them before acknowledging,
/// which [`await_roles`] read through a fence. Only the base goes through the timestamper: a burst
/// of stamps there came out repeated and lost (`mailbox::trace::BATCH_BASE`). Cold: only the
/// profile mode's pipeline detail asks.
#[cold]
#[inline(never)]
fn stamp_batches() {
    use tt_isa::mailbox::{trace as ev, BATCH_TIMES_MAX, BATCH_TIME_WORDS, ROLE_TOTAL_WORDS};
    let (t0, t2) = (Mailbox::of(0), Mailbox::of(2));
    publish();
    let (n0, n2) = (rd(t0.batch_count()), rd(t2.batch_count()));
    if n0 == 0 && n2 == 0 {
        return;
    }
    let n = n0.min(n2).min(BATCH_TIMES_MAX);
    let header = n
        | if n0.max(n2) > BATCH_TIMES_MAX {
            ev::BATCH_TRUNCATED
        } else {
            0
        }
        | if n0 != n2 { ev::BATCH_MISMATCHED } else { 0 };
    // The host zeroes the used count when it reads the log; this core's reads of it go through a
    // fence (above), past whatever its L0 cache held.
    let used = rd(dm::BATCH_LOG);
    let words = 1 + 2 * BATCH_TIME_WORDS * n + 3 * ROLE_TOTAL_WORDS;
    if 1 + used + words > dm::BATCH_LOG_WORDS {
        trace(true, ev::BATCH_BASE, ev::BATCH_LOG_FULL);
    } else {
        let record = dm::BATCH_LOG + 4 * (1 + used as u64);
        wr(record, header);
        let mut at = record + 4;
        for batch in 0..n {
            for mb in [t0, t2] {
                at = log_words(at, mb.batch_time(batch, 0), BATCH_TIME_WORDS);
            }
        }
        for t in 0..3 {
            at = log_words(at, Mailbox::of(t).role_total(0), ROLE_TOTAL_WORDS);
        }
        wr(dm::BATCH_LOG, used + words);
        trace(true, ev::BATCH_BASE, used);
    }
    wr(t0.batch_count(), 0);
    wr(t2.batch_count(), 0);
    publish();
}

/// Copy the `n` words at `from` to `at`: where the next go.
#[inline]
fn log_words(at: u64, from: u64, n: u32) -> u64 {
    let (at, from) = (at as u32, from as u32);
    for k in 0..n {
        wr(u64::from(at + 4 * k), rd(u64::from(from + 4 * k)));
    }
    u64::from(at + 4 * n)
}
