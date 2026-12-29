// RISCV NC's entry log (`dm::nc_log`) and the performance counters sampled into it
// (`dm::nc_counters`), in a profile image.

/// Whether RISCV NC logs the list it is about to run ([`dm::nc_log`]): B armed the log for the pair
/// ([`arm_nc_log`]). Never on B, nor in an image that cannot stamp.
#[inline(always)]
fn nc_log_armed() -> bool {
    STAMPS && IS_NC && trace_word() & dm::trace_mode::NC_LOG != 0
}

/// On B, before handing NC a pair's writer section: arm NC's entry log for it if the host asked
/// ([`dm::trace_mode::NC_LOG`]) and the pair falls inside the window (with no mode, B keeps no
/// window: every pair), or disarm it. Cold: a store a pair, in an image that can stamp.
#[cold]
#[inline(never)]
fn arm_nc_log() {
    let word = trace_word();
    let on = word & dm::trace_mode::NC_LOG != 0
        && (word & dm::trace_mode::MODE == 0 || in_window());
    wr(
        dm::Mover::NC.at(dm::TRACE),
        if on { dm::trace_mode::NC_LOG } else { 0 },
    );
}

/// NC's entry log's state, in local data RAM: the words used and the records lost (each also in
/// the log's header), and the tag and clock of the last record.
#[link_section = ".local"]
static mut NC_LOG: [u32; 4] = [0; 4];

/// Begin a logged list on NC: the header's counts read through a fence (the host zeroes them when
/// it reads the log, past this core's L0 cache), and an anchor.
#[inline(always)]
fn nc_log_begin() {
    nc_log_load();
    nc_log(dm::nc_log::tag(dm::nc_log::ANCHOR, 0));
}

/// Take up the log's header, past this core's L0 cache.
#[inline(never)]
fn nc_log_load() {
    publish();
    // SAFETY: one core, no interrupts.
    unsafe {
        NC_LOG = [rd(dm::nc::LOG), rd(dm::nc::LOG + 4), u32::MAX, 0];
    }
}

/// Where the log's next `words` words go, counted as used, or 0 if they do not fit, a record counted
/// as lost.
#[inline(never)]
fn nc_log_take(words: u32) -> u32 {
    use dm::nc_log as l;
    // SAFETY: one core, no interrupts.
    let state = unsafe { &mut *core::ptr::addr_of_mut!(NC_LOG) };
    let used = state[0];
    if l::HEADER_WORDS + used + words > dm::nc::LOG_WORDS {
        state[1] += 1;
        // The next record is not of this one's run.
        state[2] = u32::MAX;
        wr(dm::nc::LOG + 4, state[1]);
        return 0;
    }
    state[0] = used + words;
    wr(dm::nc::LOG, used + words);
    dm::nc::LOG as u32 + 4 * (l::HEADER_WORDS + used)
}

/// Write a record of `tag` at `at` (`dm::nc_log::record`) and the counter's low word `now` after it:
/// an `ANCHOR`, or a sample's first two words.
#[inline(always)]
fn nc_log_clock(at: u32, tag: u32, now: u32) {
    wr(u64::from(at), dm::nc_log::record(tag, now));
    wr(u64::from(at + 4), now);
}

/// Before NC runs an entry (its words 0 to 3 and 6) of a list traced or logged (`word`,
/// [`trace_word`]): its begin stamped, with [`entry_stamp`]'s answer returned, then, in the log, the
/// multicast run it ends ([`nc_log_settled`]) and the entry itself (`dm::nc_log::tag_for`). One
/// call, so a list that is neither pays one test an entry.
#[cold]
#[inline(never)]
fn nc_entry_noted(word: u32, op: u32, w1: u32, w2: u32, w3: u32, w6: u32) -> Result<u32, u32> {
    use dm::nc_log as l;
    let detail = entry_detail(op, w1, w2, w3);
    let mut stamped = UNSTAMPED;
    if word & dm::trace_mode::MODE != 0 && stamps_entry(word, op) {
        stamped = entry_begun(detail);
    }
    if word & dm::trace_mode::NC_LOG != 0 {
        // `dm::nc_log::tag_for`: a credit's or a wait's argument is its detail's.
        let mut arg = dm::entry_arg(detail);
        let run = w6 == dm::MCAST_RUN_ACKS;
        if op == op::WRITE_L1_MCAST {
            arg = u32::from(!run);
        }
        if !(op == op::WRITE_L1_MCAST && run) {
            nc_log_settled()?;
        }
        nc_log(l::tag(u32::from(op_kind(op) & KIND_USE), arg));
    }
    Ok(stamped)
}

/// [`settle_multicasts`], logged if NC has a run's acknowledgements to count.
#[inline(never)]
fn nc_log_settled() -> Result<(), u32> {
    if mcast_run().acks != 0 {
        nc_log(dm::nc_log::tag(dm::nc_log::SETTLE, 0));
    }
    settle_multicasts()
}

/// End a logged list on NC: once its last multicast run is settled and its writes have landed.
#[cold]
#[inline(never)]
fn nc_log_end() -> Result<(), u32> {
    nc_log_settled()?;
    noc::wait(TXN);
    nc_log(dm::nc_log::tag(dm::nc_log::END, 0));
    Ok(())
}

/// Log `tag` at the counter's present value ([`dm::nc_log`]): an `ANCHOR` with argument 0 is a
/// list's begin, followed by the counter's low word; a record too long after the last is preceded
/// by a fresh anchor; a record of the tag before it that coalesces is left out; one that does not
/// fit is counted as lost.
#[cold]
#[inline(never)]
fn nc_log(tag: u32) {
    use dm::nc_log as l;
    let now = wall_clock();
    // SAFETY: one core, no interrupts.
    let [_, _, last_tag, last] = unsafe { NC_LOG };
    let begin = tag == l::tag(l::ANCHOR, 0);
    let late = !begin && now.wrapping_sub(last) >= l::REANCHOR_CYCLES;
    if !begin && !late && tag == last_tag && l::coalesces(tag) {
        return;
    }
    let mut at = nc_log_take(1 + begin as u32 + 2 * late as u32);
    if at == 0 {
        return;
    }
    if begin || late {
        nc_log_clock(at, l::tag(l::ANCHOR, late as u32), now);
        at += 8;
    }
    if !begin {
        wr(u64::from(at), l::record(tag, now));
    }
    // SAFETY: as above.
    unsafe {
        NC_LOG[2] = tag;
        NC_LOG[3] = now;
    }
}

/// The counter table NC took up ([`dm::nc_counters`]), in local data RAM: its generation, the
/// reads' count (0 under a refused table or none), the reads, and whether the pair being run was
/// sampled as it was taken.
#[link_section = ".local"]
static mut COUNTERS: (u32, u32, [u32; dm::nc_counters::MAX_READS as usize], bool) =
    (0, 0, [0; dm::nc_counters::MAX_READS as usize], false);

/// NC, as it takes a pair: the clock [`nc_clock`] gives, and first, in a profile image whose entry
/// log B armed for the pair, a `BEGIN` sample ([`dm::nc_counters`]). One line where `nc_clock()`
/// was, so no code of B's or of an ordinary image moves.
#[inline(always)]
fn nc_take_pair() -> u32 {
    if STAMPS && IS_NC {
        nc_begin_sample();
    }
    nc_clock()
}

/// [`nc_take_pair`]'s sample, out of line: one call at each of its two places.
#[cold]
#[inline(never)]
fn nc_begin_sample() {
    let n = if nc_log_armed() { nc_counters_ready() } else { 0 };
    // SAFETY: one core, no interrupts.
    unsafe { COUNTERS.3 = n != 0 };
    if n != 0 {
        nc_sample(dm::nc_counters::BEGIN, n);
    }
}

/// Is NC's section a list of entries ([`op::SHARED`])? If so, it is a pair taken, as a [`op::CALL`]
/// is ([`nc_take_pair`]): both arm NC's log through B's `begin_pair`, so both are sampled.
#[inline(always)]
fn nc_shared_taken() -> bool {
    let shared = rd(M.at(dm::OP)) == op::SHARED && M == dm::Mover::NC;
    if shared {
        nc_take_pair();
    }
    shared
}

/// Before DONE is published: [`publish`], and first, if the pair was sampled as it was taken, an
/// `END` sample, once its writes have landed (the caller's `settle_end` waited for them).
#[inline(always)]
fn nc_pair_done() {
    if STAMPS && IS_NC {
        nc_end_sample();
    }
    publish();
}

/// [`nc_pair_done`]'s sample, out of line, if the pair was sampled as it was taken.
#[cold]
#[inline(never)]
fn nc_end_sample() {
    // SAFETY: one core, no interrupts.
    if unsafe { COUNTERS.3 } {
        unsafe { COUNTERS.3 = false };
        nc_sample(dm::nc_counters::END_KIND, unsafe { COUNTERS.1 });
    }
}

/// The reads' count of the table at [`dm::nc_counters::TABLE`], taking up a new generation first:
/// every access checked before any is made, then the writes in order, each checked again as it is
/// made (the host may not change a table it has published, but its words are read twice). The
/// answers are [`dm::nc_counters::check`]'s, made on the words as they are read, so no copy of the
/// table is kept but its reads. 0 if there is none, or it was refused.
#[cold]
#[inline(never)]
fn nc_counters_ready() -> u32 {
    use dm::nc_counters as c;
    publish();
    let generation = rd(c::GENERATION);
    if generation == 0 {
        return 0;
    }
    // SAFETY: one core, no interrupts; nothing else holds the table while it is taken up.
    let t = unsafe { &mut *core::ptr::addr_of_mut!(COUNTERS) };
    if generation == t.0 {
        return t.1;
    }
    let counts = rd(c::COUNTS);
    let (n, m) = (counts & 0xff, counts >> 8);
    let refused = if n == 0 || n > c::MAX_READS || m > c::MAX_WRITES {
        c::BAD_COUNTS
    } else {
        nc_counters_take(&mut t.2, n, m)
    };
    let n = if refused == 0 { n } else { 0 };
    t.0 = generation;
    t.1 = n;
    t.3 = false;
    wr(c::REFUSED, refused);
    wr(c::LOADED, generation);
    n
}

/// Check a table's `n` reads, kept in `reads`, and `m` writes, and only then make the writes: 0, or
/// 1 + the index of the first access refused, the writes' after the reads'.
#[inline(always)]
fn nc_counters_take(
    reads: &mut [u32; dm::nc_counters::MAX_READS as usize],
    n: u32,
    m: u32,
) -> u32 {
    use dm::nc_counters as c;
    for (i, slot) in (0..n).zip(reads.iter_mut()) {
        *slot = nc_address(c::READS as u32 + 4 * i, false);
        if *slot == 0 {
            return 1 + i;
        }
    }
    for made in [false, true] {
        for j in 0..m {
            let at = c::WRITES as u32 + 8 * j;
            let a = nc_address(at, true);
            if a == 0 {
                return 1 + n + j;
            }
            if made {
                wr(u64::from(a), rd(u64::from(at + 4)));
            }
        }
    }
    0
}

/// The address the table's word at `at` names, or 0 (which no table may name) if it is not one its
/// writes (`write`) or its reads may ([`dm::nc_counters::allowed`]).
#[inline(never)]
fn nc_address(at: u32, write: bool) -> u32 {
    let a = rd(u64::from(at));
    if dm::nc_counters::allowed(a, write) {
        a
    } else {
        0
    }
}

/// Log a sample of kind `kind`: the clock, then the table's `n` reads ([`dm::nc_counters`]), or
/// count it lost if the log is full.
#[cold]
#[inline(never)]
fn nc_sample(kind: u32, n: u32) {
    use dm::nc_log as l;
    let now = wall_clock();
    nc_log_load();
    let at = nc_log_take(2 + n);
    if at == 0 {
        return;
    }
    nc_log_clock(at, l::tag(kind, n), now);
    // SAFETY: as `nc_counters_ready`.
    let reads = unsafe { &*core::ptr::addr_of!(COUNTERS.2) };
    let mut at = at + 8;
    for &r in reads.iter().take(n as usize) {
        wr(u64::from(at), rd(u64::from(r)));
        at += 4;
    }
}
