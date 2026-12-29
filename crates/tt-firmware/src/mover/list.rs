// A list of entries, run in order: the host's and a trace's chunks, their loops and what a dead batch
// skips.

/// Read list entry `i` of the ring.
fn entry_at(at: u64) -> [u32; 8] {
    let mut w = [0u32; 8];
    for (k, word) in w.iter_mut().enumerate() {
        *word = rd(at + k as u64 * 4);
    }
    w
}

/// Run the list at `M.list`, entry by entry ([`exec`]). An op record
/// (`dm::record`) is expanded here, on the tile, into the entries the host
/// would otherwise have sent, and each runs exactly as a sent one would --
/// through `Entry::decode` and every refusal in it.
///
/// With `M.at(dm::TRACE)` set, the list, and each entry or record in it, is
/// bracketed by timestamper events (`tt_isa::mailbox::trace`); a record's
/// expanded moves are not, so the events per list stay bounded by its length.
fn run_list(me: (u8, u8), usable: u32, count: u32) -> Result<(), u32> {
    run_list_at(me, usable, 0, count)
}

/// [`run_list`] of the `count` entries from ring entry `first`.
fn run_list_at(me: (u8, u8), usable: u32, first: u32, count: u32) -> Result<(), u32> {
    if count > dm::LIST_MAX || first + count > dm::LIST_MAX {
        return Err(dm::error::LENGTH);
    }
    // SAFETY: one core, no interrupts.
    unsafe { DEAD = false };
    let base = M.list + first as u64 * dm::ENTRY_BYTES;
    // A `CALL` is a list of its own (a replay's), run here rather than from
    // the list loop: there it makes the loop recursive. `exec` checks it, as
    // it does every entry -- `Entry::decode` with a second caller is no longer
    // inlined into `exec`, which costs every entry ~0.04 us
    // (`silicon_perf::mover_read_shapes`).
    let head = entry_at(base);
    let result = if head[0] == op::PAIR {
        if M != dm::Mover::B || tt_isa::dataflow::packet_length(head)? != count as usize {
            return Err(dm::error::LENGTH);
        }
        pair_shared(me, usable, base + dm::ENTRY_BYTES, head[1], head[2])?;
        if head[4] != 0 {
            let trailer = base + (1 + head[1] as u64 + head[2] as u64) * dm::ENTRY_BYTES;
            if rd(trailer) != op::BARRIER {
                return Err(dm::error::OP);
            }
            run_entries(me, usable, trailer, head[4])
        } else {
            Ok(())
        }
    } else if count == 1 && head[0] == op::CALL {
        match exec(me, usable, head) {
            Err(IS_CALL) => call(me, usable, head[1], head[2], head[3], head[4], head[5]),
            r => r,
        }
    } else {
        run_entries(me, usable, base, count)
    };
    // One anywhere else.
    match result {
        Err(IS_CALL) => Err(dm::error::OP),
        r => r,
    }
}
/// B: an `op::SKIP_IF` read dead, and the batch's data entries are stepped over until its `CB`
/// ([`run_entries_based`]). Cleared at a pair's and a list's start.
#[link_section = ".local"]
static mut DEAD: bool = false;

/// The `count` entries at `base` in L1, in order: a list's, or a trace chunk's
/// ([`call`]).
#[inline(always)]
fn run_entries(me: (u8, u8), usable: u32, base: u64, count: u32) -> Result<(), u32> {
    run_entries_based(me, usable, base, count, [0, 0])
}

/// [`run_entries`] for a trace chunk ([`call`]): `bases`, the call's `[generation_base,
/// barrier_base]`, added to each top-level `KERNEL`, `LAUNCH` and `KERNEL_WAIT`'s generation and
/// each top-level `BARRIER`'s target as it runs (the chunk in L1 keeps its relative words). A
/// record's own entries, such as a `PAIR` trailer's `BARRIER`, take no base.
#[link_section = ".text.hot"]
#[inline(never)]
fn run_entries_based(
    me: (u8, u8),
    usable: u32,
    base: u64,
    count: u32,
    bases: [u32; 2],
) -> Result<(), u32> {
    use tt_isa::mailbox::trace as ev;
    let word = trace_word();
    let mode = word & dm::trace_mode::MODE;
    let traced = mode != 0;
    // Records' own time in B's sums (`dm::b_totals::of_entry`), with the sums asked for; every
    // entry's with `ENTRIES` too, from before it is read out of the list.
    let metered = TOTALS_BUILT && word & dm::trace_mode::TOTALS != 0;
    let every = metered && word & dm::trace_mode::ENTRIES != 0;
    let logged = STAMPS && IS_NC && word & dm::trace_mode::NC_LOG != 0;
    if logged {
        nc_log_begin();
    }
    // A replay's chunks are not outermost: the replay is ([`call`]).
    let outer = traced && list_begin(count);
    let result = (|| {
        let base32 = base as u32;
        let at = |i: u32| entry_at((base32 + i * dm::ENTRY_BYTES as u32) as u64);
        let mut dead = !IS_NC && unsafe { DEAD };
        let mut i = 0u32;
        while i < count {
            let mut begun = if every { entry_begin() } else { (0, 0) };
            let mut head = at(i);
            match head[0] {
                op::KERNEL | op::LAUNCH | op::KERNEL_WAIT => {
                    head[1] = head[1].wrapping_add(bases[0])
                }
                op::BARRIER => head[1] = head[1].wrapping_add(bases[1]),
                _ => {}
            }
            let n = record_len(head[0]);
            // Under an `op::SKIP_IF` read dead (B's only): data entries stepped over (a record
            // whole, undecoded), the `CB` that ends the batch runs and ends the skip, anything
            // else refused. Cached in a register and refreshed only on `SKIP_IF` or `CB`.
            if !IS_NC && dead {
                if under_skip(head[0], i + n > count)? {
                    i += n;
                    continue;
                }
                dead = false;
            }
            if head[0] == op::LOOP {
                if IS_NC {
                    wr(M.mailbox + offset::RESULT, head[0]);
                    return Err(dm::error::DIRECTION);
                }
                match run_loop(
                    me, usable, base32, i, count, bases, word, metered, every,
                ) {
                    Ok(consumed) => {
                        i += consumed;
                        continue;
                    }
                    Err(code) => {
                        wr(M.mailbox + offset::RESULT, head[0]);
                        return Err(code);
                    }
                }
            }
            // A barrier pending (`dm::SPLIT_BARRIERS`): this entry runs under it, or waits for it
            // first (its wait stamped as the barrier's).
            if is_pending() {
                if let Err(code) = before_entry(me, &head) {
                    wr(M.mailbox + offset::RESULT, head[0]);
                    return Err(code);
                }
                // Its wait for the barrier is the barrier's, stamped as such: not the entry's.
                if every {
                    begun = entry_begin();
                }
            }
            let stamped = if !IS_NC {
                entry_stamp(word, &head)
            } else if STAMPS && word != 0 {
                // By value, as [`entry_stamp`]'s.
                nc_entry_noted(word, head[0], head[1], head[2], head[3], head[6])?
            } else {
                UNSTAMPED
            };
            if IS_NC && !(head[0] == op::WRITE_L1_MCAST && head[6] == dm::MCAST_RUN_ACKS) {
                settle_multicasts()?;
            }
            if n == 1 {
                let ran = if !IS_NC && head[0] == op::READ {
                    read_one(me, usable, &head)
                } else {
                    exec(me, usable, head)
                };
                if let Err(code) = ran {
                    wr(M.mailbox + offset::RESULT, head[0]);
                    return Err(code);
                }
                if !IS_NC && head[0] == op::SKIP_IF {
                    dead = unsafe { DEAD };
                }
            } else {
                if i + n > count {
                    return Err(dm::error::LENGTH);
                }
                if metered && !every {
                    begun = entry_begin();
                }
                if let Err(code) = run_record(
                    me,
                    usable,
                    (base32 + i * dm::ENTRY_BYTES as u32) as u64,
                    n as usize,
                ) {
                    wr(M.mailbox + offset::RESULT, head[0]);
                    return Err(code);
                }
            }
            trace(stamped != UNSTAMPED, ev::ENTRY_END, stamped);
            if metered && stamped == UNSTAMPED && (every || n > 1) {
                entry_spent(head[0], begun);
            }
            // NC runs no `BARRIER` (`exec` refuses it).
            if !IS_NC && traced && head[0] == op::BARRIER {
                count_barrier(head[4], head[dm::BARRIER_STANDS_FOR]);
            }
            i += n;
        }
        if logged {
            nc_log_end()?;
        }
        settle_multicasts()?;
        noc::wait(TXN);
        Ok(())
    })();
    if traced {
        list_end(me, outer, count, result)
    } else {
        result
    }
}

/// An entry under an `op::SKIP_IF` read dead ([`run_entries_based`], B's only): `Ok(true)` steps
/// over a data entry or record (`dm::skippable`; one past the list is `LENGTH`), `Ok(false)` runs
/// the `CB` that ends the batch and ends the skip, anything else is refused (`OP`). Out of the
/// loop: the hot path pays one load and a branch for it.
#[cold]
#[inline(never)]
fn under_skip(op: u32, past_end: bool) -> Result<bool, u32> {
    if op == op::CB {
        // SAFETY: one core, no interrupts.
        unsafe { DEAD = false };
        return Ok(false);
    }
    if !skippable(op) {
        wr(M.mailbox + offset::RESULT, op);
        return Err(dm::error::OP);
    }
    if past_end {
        return Err(dm::error::LENGTH);
    }
    Ok(true)
}

/// [`dm::op::LOOP`] (B's only, out of `.text.hot`): validate header, delta table, and body
/// bounds/ops once, precompute active `(addr, step)` pairs into an uninitialized stack buffer (no
/// `memset`), then execute the body `reps` times directly in place inside the current chunk (no
/// per-iteration `publish()` fence, no repeated `trace_word()` or `LIST_BEGIN`, no `run_slice`
/// call).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_loop(
    me: (u8, u8),
    usable: u32,
    base: u32,
    i: u32,
    count: u32,
    bases: [u32; 2],
    word: u32,
    metered: bool,
    every: bool,
) -> Result<u32, u32> {
    use tt_isa::mailbox::trace as ev;
    const E: u32 = dm::ENTRY_BYTES as u32;
    let header = entry_at((base + i * E) as u64);
    if header[5..].iter().any(|&v| v != 0) {
        return Err(dm::error::OP);
    }
    let reps = header[1];
    let body_len = header[2];
    let delta_entries = header[3];
    let gen_step = header[4];
    if !(2..=record::MAX_EXTENT).contains(&reps) {
        return Err(dm::error::RANGE);
    }
    if delta_entries > dm::LOOP_DELTA_ENTRIES_MAX || body_len == 0 {
        return Err(dm::error::LENGTH);
    }
    let total = 1 + delta_entries + body_len;
    if total > dm::TRACE_CHUNK_ENTRIES || i + total > count {
        return Err(dm::error::LENGTH);
    }
    let delta_base = base + (i + 1) * E;
    let body_base = delta_base + delta_entries * E;
    // Validate delta slots once and precompute active `(l1_addr, step)` pairs on the stack.
    let mut active = [core::mem::MaybeUninit::<(u32, u32)>::uninit();
        dm::LOOP_DELTA_ENTRIES_MAX as usize * dm::LOOP_DELTAS_PER_ENTRY];
    let mut n_active = 0usize;
    for d in 0..delta_entries {
        let de = entry_at((delta_base + d * E) as u64);
        for p in 0..dm::LOOP_DELTAS_PER_ENTRY {
            let (pos, step) = (de[2 * p], de[2 * p + 1]);
            if pos == 0 && step == 0 {
                continue;
            }
            let (entry_idx, word_idx) = dm::loop_delta_unpack(pos);
            let (entry_idx, word_idx) = (entry_idx as u32, word_idx as u32);
            if word_idx == 0 || entry_idx >= body_len {
                return Err(dm::error::RANGE);
            }
            if step != 0 {
                active[n_active].write((body_base + entry_idx * E + word_idx * 4, step));
                n_active += 1;
            }
        }
    }
    // Validate body opcodes and record alignment.
    let mut k = 0u32;
    while k < body_len {
        let op = rd((body_base + k * E) as u64);
        if loop_forbidden_in_body(op) {
            return Err(dm::error::OP);
        }
        if !permits(op) {
            return Err(dm::error::DIRECTION);
        }
        let n = record_len(op).max(1);
        if k + n > body_len {
            return Err(dm::error::LENGTH);
        }
        k += n;
    }
    // Execute validated body entries directly; only B writes/reads `body_base`, so no fence is
    // needed between iterations on the same RISC-V hart.
    let mut gen_base = bases[0];
    for iter in 0..reps {
        if iter > 0 {
            for slot in &active[..n_active] {
                // SAFETY: `active[..n_active]` was initialized during delta validation above.
                let (addr, step) = unsafe { slot.assume_init() };
                wr(addr as u64, rd(addr as u64).wrapping_add(step));
            }
            gen_base = gen_base.wrapping_add(gen_step);
        }
        let mut k = 0u32;
        while k < body_len {
            let mut begun = if every { entry_begin() } else { (0, 0) };
            let entry_addr = (body_base + k * E) as u64;
            let mut head = entry_at(entry_addr);
            if matches!(head[0], op::KERNEL | op::LAUNCH | op::KERNEL_WAIT) {
                head[1] = head[1].wrapping_add(gen_base);
            }
            let n = record_len(head[0]);
            if is_pending() {
                if let Err(code) = before_entry(me, &head) {
                    wr(M.mailbox + offset::RESULT, head[0]);
                    return Err(code);
                }
                if every {
                    begun = entry_begin();
                }
            }
            let stamped = entry_stamp(word, &head);
            if n == 1 {
                let ran = if head[0] == op::READ {
                    read_one(me, usable, &head)
                } else {
                    exec(me, usable, head)
                };
                if let Err(code) = ran {
                    wr(M.mailbox + offset::RESULT, head[0]);
                    return Err(code);
                }
            } else {
                if metered && !every {
                    begun = entry_begin();
                }
                if let Err(code) = run_record(me, usable, entry_addr, n as usize) {
                    wr(M.mailbox + offset::RESULT, head[0]);
                    return Err(code);
                }
            }
            trace(stamped != UNSTAMPED, ev::ENTRY_END, stamped);
            if metered && stamped == UNSTAMPED && (every || n > 1) {
                entry_spent(head[0], begun);
            }
            k += n;
        }
    }
    Ok(total)
}
