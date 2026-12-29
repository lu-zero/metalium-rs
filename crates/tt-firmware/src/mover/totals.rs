// A profile image's sums of cycles: the movers' waits, those for room under the in-flight cap, and
// RISCV B's between two barriers (`dm::b_totals`).

/// The clock NC's waits are timed from, in a profile image (`tt_isa::dataflow::NC_WAITS`); 0
/// otherwise, and on B.
#[inline(always)]
fn nc_clock() -> u32 {
    if STAMPS && IS_NC {
        wall_clock()
    } else {
        0
    }
}

/// Add the cycles since `since` ([`nc_clock`]) to NC's total for `what`, in a profile image.
#[inline(always)]
fn nc_waited(what: tt_isa::dataflow::NcWait, since: u32) {
    if STAMPS && IS_NC {
        add_wait(what, since);
    }
}

/// Add the cycles since `since` to the total for `what` at `tt_isa::dataflow::NC_WAITS`.
#[inline(always)]
fn add_wait(what: tt_isa::dataflow::NcWait, since: u32) {
    add_cycles(what, wall_clock().wrapping_sub(since));
}

/// Add `cycles` to the total for `what` at `tt_isa::dataflow::NC_WAITS`: once in the image, called
/// with the wait's clocks already read.
#[inline(never)]
fn add_cycles(what: tt_isa::dataflow::NcWait, cycles: u32) {
    let at = tt_isa::dataflow::NC_WAITS + what as u64 * 4;
    wr(at, rd(at).wrapping_add(cycles));
}

/// After a list: if any of its requests waited for room under the in-flight
/// cap, add them where the host reads them (`M.at(dm::THROTTLE_STALLS)`,
/// `THROTTLE_CYCLES`) and, in a traced list, record one `THROTTLE` event with
/// the cycles. `seen` is what was published last. One compare per list when
/// nothing waited.
fn publish_stalls(seen: &mut noc::Stalls, traced: bool) {
    let now = noc::stalls();
    if now.count != seen.count {
        stalled(*seen, now, traced);
        *seen = now;
    }
}

#[cold]
#[inline(never)]
fn stalled(seen: noc::Stalls, now: noc::Stalls, traced: bool) {
    use tt_isa::mailbox::trace as ev;
    let cycles = now.cycles.wrapping_sub(seen.cycles);
    wr(
        M.at(dm::THROTTLE_STALLS),
        rd(M.at(dm::THROTTLE_STALLS)).wrapping_add(now.count.wrapping_sub(seen.count)),
    );
    wr(
        M.at(dm::THROTTLE_CYCLES),
        rd(M.at(dm::THROTTLE_CYCLES)).wrapping_add(cycles),
    );
    trace(traced, ev::THROTTLE, cycles.min(ev::DETAIL_MAX));
}

/// RISCV B's sums since its last barrier (`dm::b_totals`), in a `profile` image: kept whether or not
/// the window is open, so a row never holds another op's. In local data RAM, set by [`totals_begin`]
/// before a row is written.
struct Totals {
    sums: [u32; dm::b_totals::COUNT],
    /// `noc::room(TXN)` at the last barrier.
    room: u32,
    released: u32,
    /// The cycles of `sums` added since the last barrier, by [`spent`], [`spent_at`] and
    /// [`entry_spent`]: with the room and register waits, what an entry's own time leaves out
    /// ([`inside`]).
    counted: u32,
}
#[link_section = ".local"]
static mut TOTALS: Totals = Totals {
    sums: [0; dm::b_totals::COUNT],
    room: 0,
    released: 0,
    counted: 0,
};

const TOTALS_BUILT: bool = STAMPS && !IS_NC && !GATHER_PROBE;

fn totals() -> &'static mut Totals {
    // SAFETY: one core, no interrupts; every reference is dropped before the next is made.
    unsafe { &mut *core::ptr::addr_of_mut!(TOTALS) }
}

/// The clock a sum is taken from ([`spent`]); 0 where none is kept.
#[inline(always)]
fn since_now() -> u32 {
    if TOTALS_BUILT {
        wall_clock()
    } else {
        0
    }
}

/// Add the cycles since `since` ([`since_now`]) to `what`.
#[inline(always)]
fn spent(what: dm::b_totals::What, since: u32) {
    if TOTALS_BUILT {
        let t = totals();
        let cycles = wall_clock().wrapping_sub(since);
        t.sums[what as usize] = t.sums[what as usize].wrapping_add(cycles);
        t.counted = t.counted.wrapping_add(cycles);
    }
}

/// [`spent`] where a call does not matter, or the sum is chosen as the mover runs: one copy of the
/// addition, not one a place (the image has few bytes left).
#[inline(never)]
fn spent_at(what: usize, since: u32) {
    if TOTALS_BUILT {
        let t = totals();
        let cycles = wall_clock().wrapping_sub(since);
        t.sums[what] = t.sums[what].wrapping_add(cycles);
        t.counted = t.counted.wrapping_add(cycles);
    }
}

/// Wait for this mover's moves, as `noc::wait` does, the wait counted as B's. Not for an entry the
/// `OPS` mode stamps, whose stamps hold its wait.
#[inline(always)]
fn land() {
    if TOTALS_BUILT {
        land_counted();
    } else {
        noc::wait(TXN);
    }
}

#[cold]
#[inline(never)]
fn land_counted() {
    let since = wall_clock();
    if noc::outstanding(Niu::Noc0, TXN) != 0 {
        noc::wait(TXN);
        spent(dm::b_totals::What::Land, since);
    }
}

/// B's waits for room for its own reads, since `reset`.
fn room() -> u32 {
    #[cfg(feature = "profile")]
    return noc::room(TXN);
    #[cfg(not(feature = "profile"))]
    0
}

/// B's waits for a busy command register with its own reads, since the last barrier. The few in a
/// fetch of the trace are here and in the fetch's stamps both.
#[inline(always)]
fn register() -> u32 {
    #[cfg(feature = "profile")]
    return noc::register(TXN);
    #[cfg(not(feature = "profile"))]
    0
}

/// Every cycle the sums hold since the last barrier, the waits for room and for the command register
/// included: what an entry's own time leaves out ([`entry_spent`]).
#[inline(always)]
fn inside() -> u32 {
    totals()
        .counted
        .wrapping_add(room())
        .wrapping_add(register())
}

/// An entry's clock and [`inside`] as it begins, for [`entry_spent`]. Out of line, as that is: the
/// list loop carries a call, not the meter.
#[cold]
#[inline(never)]
fn entry_begin() -> (u32, u32) {
    (wall_clock(), inside())
}

/// The entry headed by `op` that began at `begun` ([`entry_begin`]) is done: its own time, less
/// what the sums count inside it, added to its sum (`dm::b_totals::of_entry`), or to none.
#[cold]
#[inline(never)]
fn entry_spent(op: u32, begun: (u32, u32)) {
    let now = wall_clock();
    let own = now
        .wrapping_sub(begun.0)
        .wrapping_sub(inside().wrapping_sub(begun.1));
    let sum = usize::from(op_kind(op) & KIND_USE).wrapping_sub(1);
    let t = totals();
    if let Some(sum) = t.sums.get_mut(sum) {
        *sum = sum.wrapping_add(own);
        t.counted = t.counted.wrapping_add(own);
    }
}

/// The sums start again: a replay begins, or a barrier released B.
#[cold]
#[inline(never)]
fn totals_begin() {
    *totals() = Totals {
        sums: [0; dm::b_totals::COUNT],
        room: room(),
        released: wall_clock(),
        counted: 0,
    };
    #[cfg(feature = "profile")]
    {
        totals_restart();
    }
}

/// B reached the `BARRIER` entry `head`: its row, if the host asked for rows and the barrier meets the
/// window ([`barrier_meets_window`]).
#[cold]
#[inline(never)]
fn totals_row(head: &[u32; 8]) {
    use dm::b_totals as bt;
    if trace_word() & dm::trace_mode::TOTALS == 0 || !barrier_meets_window(head) {
        return;
    }
    let arrived = wall_clock();
    // The host zeroes the header when it reads the rows.
    publish();
    let used = rd(dm::BATCH_LOG);
    if used >= bt::ROWS {
        wr(dm::BATCH_LOG + 4, rd(dm::BATCH_LOG + 4) + 1);
    } else {
        let t = totals();
        t.sums[bt::What::Room as usize] = room().wrapping_sub(t.room);
        t.sums[bt::What::Register as usize] = register();
        let sat_out = if head[4] == 1 { bt::SAT_OUT } else { 0 };
        let at = bt::row(used);
        wr(at, unsafe { TRACE_BARRIERS } | sat_out);
        wr(at + 4, t.released);
        row_arrived(at, arrived);
        for (k, &v) in t.sums.iter().enumerate() {
            wr(at + 12 + 4 * k as u64, v);
        }
        wr(dm::BATCH_LOG, used + 1);
    }
    publish();
}

/// [`totals_begin`]'s restart of what the sums do not hold: the command register's waits, and the
/// deferred wait's clocks.
#[cfg(feature = "profile")]
#[inline(always)]
fn totals_restart() {
    noc::clear_register(TXN);
    *split_clocks() = [0; 2];
}

/// [`totals_row`]'s arrival clock, and the deferred wait's clocks after the sums
/// ([`dm::b_totals::WAITED`]).
#[inline(always)]
fn row_arrived(at: u64, arrived: u32) {
    use dm::b_totals as bt;
    wr(at + 8, arrived);
    let [from, to] = *split_clocks();
    wr(at + 4 * u64::from(bt::WAITED), from);
    wr(at + 4 * u64::from(bt::WAITED) + 4, to);
}
