// RISCV B's reads made ahead of their use: the prefetches queued behind its waits (the pump), and the
// first reader chunk of a replay's next pair.

/// The chunk [`fetch_ahead`] is reading into `dataflow::AHEAD_CHUNK`: the next `PAIR_CALL`'s
/// first reader chunk, as `[channel, offset, entries]`. RISCV B only. In local data RAM, set
/// before the first list.
#[link_section = ".local"]
static mut AHEAD: Option<[u32; 3]> = None;
/// The outer chunk of the replay B is running, `(at, entries)`, which [`fetch_ahead`] looks
/// through for the next `PAIR_CALL`. In local data RAM, set before the first list.
#[link_section = ".local"]
static mut OUTER: Option<(u64, u32)> = None;
/// The entry of [`OUTER`] that [`fetch_ahead`]'s last look stopped past: each look starts there,
/// so a chunk is read through once, not once a pair. Zeroed with each outer chunk.
#[link_section = ".local"]
static mut SCANNED: u32 = 0;

/// The ID RISCV B's reads go out on: `TXN`, or `PREFETCH_TXN` while a prefetch record expands
/// ([`run_record`]). In local data RAM, set before the first list.
#[link_section = ".local"]
static mut READ_TXN: TxnId = TXN;

fn read_txn() -> TxnId {
    // SAFETY: one core runs this firmware, with no interrupts.
    unsafe { READ_TXN }
}

/// The prefetch being issued from the mover's waits (`record::PrefetchCursor`), RISCV B only: a
/// resident-`A` prefetch `GATHER` queues here instead of issuing all its reads before the next
/// entry, and [`pump`] issues them while the mover would otherwise wait -- for a barrier, the
/// roles, the writer -- under `PREFETCH_TXN`'s cap. In local data RAM, set before the first list.
#[link_section = ".local"]
static mut PUMP: Option<record::PrefetchCursor> = None;
/// The prefetch after [`PUMP`]'s, taken up when that one's last read is issued. A decode product
/// reads two chunks ahead, a record each, in a list that lies before the unit's arrival at a
/// barrier: with room for one record alone, the second held the arrival until the first's reads
/// were out, two in flight. In local data RAM, set before the first list.
#[link_section = ".local"]
static mut PUMP_NEXT: Option<record::PrefetchCursor> = None;
/// The first refusal a queued prefetch met, reported when it is drained ([`pump_finish`]).
#[link_section = ".local"]
static mut PUMP_ERROR: u32 = 0;
/// The tile's coordinate and usable channels, for the pump's reads.
#[link_section = ".local"]
static mut PUMP_AT: ((u8, u8), u32) = ((0, 0), 0);

fn pump_slot() -> &'static mut Option<record::PrefetchCursor> {
    // SAFETY: one core runs this firmware, with no interrupts; no reference outlives its use.
    unsafe { &mut *core::ptr::addr_of_mut!(PUMP) }
}

fn pump_next() -> &'static mut Option<record::PrefetchCursor> {
    // SAFETY: as `pump_slot`.
    unsafe { &mut *core::ptr::addr_of_mut!(PUMP_NEXT) }
}

/// Stop the queued prefetches at the first refusal, `code`.
fn pump_fail(code: u32) {
    // SAFETY: as `pump_slot`.
    unsafe {
        if PUMP_ERROR == 0 {
            PUMP_ERROR = code;
        }
    }
    *pump_slot() = None;
    *pump_next() = None;
}

/// The most reads one wait-loop turn issues: one, so a wait that ends goes on at once; a long wait
/// turns many times.
const PUMP_TURN: u32 = 1;

/// Issue up to `most` of the queued prefetch's reads while `PREFETCH_TXN` has room, or, with
/// `most` `u32::MAX`, every one left (waiting for room). Bounded because a read completes faster
/// than the mover issues the next (divergence row 72 on ttsim, and ~0.27 us an issue on silicon):
/// room alone would issue them all before the next entry. Each is a plain read checked as any
/// (`Descriptor::decode`).
#[inline(never)]
fn pump(most: u32) {
    let all = most == u32::MAX;
    if IS_NC {
        return;
    }
    let Some(c) = pump_slot().as_mut() else {
        return;
    };
    // In a profile image, the time a wait's turn spends here (`tt_isa::dataflow::NcWait::Pump`);
    // not a drain's, which is the prefetch's own owner waiting for it.
    let since = if STAMPS { wall_clock() } else { 0 };
    let issued = pump_reads(c, most, all);
    if STAMPS && !all && issued != 0 {
        pumped(wall_clock().wrapping_sub(since));
    }
}

/// Count a wait's turn that took `took` cycles issuing a prefetch's reads
/// (`tt_isa::dataflow::NcWait::Pump` and the two after it).
#[inline(never)]
fn pumped(took: u32) {
    use tt_isa::dataflow::{NcWait, NC_WAITS};
    add_cycles(NcWait::Pump, took);
    add_cycles(NcWait::PumpTurns, 1);
    let longest = NC_WAITS + NcWait::PumpLongest as u64 * 4;
    if took > rd(longest) {
        wr(longest, took);
    }
}

/// [`pump`]'s reads from `c`: up to `most`, or with `all` every one left. How many it took: a count,
/// not a flag, since the compiler gave the turn that sets a flag its own copy of the loop's body (708
/// bytes of a profile image).
#[inline(always)]
fn pump_reads(c: &mut record::PrefetchCursor, most: u32, all: bool) -> u32 {
    // SAFETY: as `pump_slot`.
    let (me, usable) = unsafe { PUMP_AT };
    let mut reads = 0;
    for _ in 0..most {
        if !all && !noc::has_room(PREFETCH_TXN) {
            return reads;
        }
        let e = match c.next() {
            None => {
                read_mark(in_window());
                let Some(next) = pump_next().take() else {
                    *pump_slot() = None;
                    return reads;
                };
                *c = next;
                continue;
            }
            Some(Ok(e)) => e,
            Some(Err(code)) => {
                pump_fail(code);
                return reads;
            }
        };
        reads += 1;
        let issued = read_general(me, usable, &e, PREFETCH_TXN);
        if let Err(code) = issued {
            pump_fail(code);
            return reads;
        }
    }
    reads
}

/// At a list's or a descriptor's end on B: issue what is left of the queued prefetch, wait for
/// every prefetch read to land, and report its first refusal. Nothing on NC, which issues no
/// prefetch: a transaction ID's outstanding count is the NIU's, shared by the tile's cores, so NC
/// waiting on `PREFETCH_TXN` waited for B's reads. B, pumping more of them while it waited for NC
/// to finish a pair, kept the count above zero, and NC's `DONE` came only when the count
/// happened to reach it: ~46 us a residual add under busy-unit prefetch
/// (`docs/guide/l1-residency.md`).
fn finish_prefetch() -> Result<(), u32> {
    if IS_NC {
        return Ok(());
    }
    let pumped = pump_finish();
    noc::wait(PREFETCH_TXN);
    // A chunk read ahead and never run (the replay stopped first) lands before the list is done.
    noc::wait(FETCH_TXN);
    // SAFETY: as `pump_slot`.
    unsafe {
        AHEAD = None;
        OUTER = None;
    }
    pumped
}

/// On B inside a replay: read the first chunk of the first `PAIR_CALL` of the outer chunk whose
/// reader section starts past `after` (sections are stored in the stream's order), on
/// `FETCH_TXN` into `dataflow::AHEAD_CHUNK`, while B runs the entries before it. Nothing if a
/// chunk is already read ahead, outside a replay, or with no such pair in this outer chunk.
/// The stream does not change while it replays, so what lands is what a fetch at the pair would
/// read; the pair checks that the chunk is its own ([`take_ahead`]).
#[inline(never)]
fn fetch_ahead(me: (u8, u8), usable: u32, after: Option<u32>) {
    // SAFETY: as `pump_slot`.
    let (Some((at, n)), None) = (unsafe { OUTER }, unsafe { AHEAD }) else {
        return;
    };
    let mut i = unsafe { SCANNED };
    while i < n {
        let a = at + i as u64 * dm::ENTRY_BYTES;
        let head = rd(a);
        let step = if head == op::LOOP {
            let body = rd(a + 8);
            let deltas = rd(a + 12);
            if body > dm::TRACE_CHUNK_ENTRIES || deltas > dm::LOOP_DELTA_ENTRIES_MAX {
                break;
            }
            1u32 + body + deltas
        } else {
            record_len(head)
        };
        i = i.wrapping_add(step);
        if head == op::PAIR_CALL {
            let (channel, offset, count) = (rd(a + 4), rd(a + 8), rd(a + 12));
            if after.is_none_or(|after| offset > after) {
                // The next look starts past this pair: the pairs before it have run, and its own
                // reader section starts at `offset`, which no later look's `after` lies below.
                unsafe { SCANNED = i };
                let entries = count.min(dm::TRACE_CHUNK_ENTRIES);
                let e = [
                    op::READ,
                    channel,
                    0,
                    offset,
                    tt_isa::dataflow::AHEAD_CHUNK as u32,
                    entries * dm::ENTRY_BYTES as u32,
                    0,
                    0,
                ];
                let issued = read_general(me, usable, &e, FETCH_TXN);
                // A read the descriptor refuses is left for the pair's own fetch to refuse.
                if issued.is_ok() {
                    unsafe { AHEAD = Some([channel, offset, entries]) };
                }
                return;
            }
        }
    }
    // No pair left in this chunk to read ahead.
    unsafe { SCANNED = n };
}

/// Whether the chunk read ahead is `[channel, offset, entries]`, waiting for it to land; any other
/// chunk read ahead is drained and dropped, since its buffer is reused.
fn take_ahead(want: [u32; 3]) -> bool {
    // SAFETY: as `pump_slot`.
    let Some(got) = (unsafe { (*core::ptr::addr_of_mut!(AHEAD)).take() })
    else {
        return false;
    };
    noc::wait(FETCH_TXN);
    got == want
}

/// Issue what is left of the queued prefetch and report its first refusal: before a prefetch
/// `WAIT`, a new prefetch, and a list's end.
fn pump_finish() -> Result<(), u32> {
    pump(u32::MAX);
    // SAFETY: as `pump_slot`.
    let code = unsafe { core::mem::replace(&mut *core::ptr::addr_of_mut!(PUMP_ERROR), 0) };
    if code == 0 {
        Ok(())
    } else {
        Err(code)
    }
}

/// Send B's reads out on `txn` from now on.
fn set_read_txn(txn: TxnId) {
    // SAFETY: as `read_txn`.
    unsafe { READ_TXN = txn };
}

/// The prefetch ID's cap the host set (`dm::PREFETCH_CAP`, 0 for `dm::TILE_IN_FLIGHT_CAP`).
fn prefetch_cap() -> u32 {
    match rd(M.at(dm::PREFETCH_CAP)) {
        0 => dm::TILE_IN_FLIGHT_CAP,
        cap => cap,
    }
}

/// [`fetch_ahead`], stamped as a wait of B's (`dm::trace_mode::READ_AHEAD`).
#[inline(always)]
fn read_ahead(me: (u8, u8), usable: u32, from: Option<u32>) {
    let stamped = wait_begin(dm::trace_mode::READ_AHEAD);
    fetch_ahead(me, usable, from);
    wait_end(stamped);
}

/// At start: no prefetch pending, and in NC's profile image no counter table taken up (local data
/// RAM is not zeroed on the simulator). One line where the slot was emptied, so nothing moves.
#[inline(always)]
fn empty_pump_slot() {
    *pump_slot() = None;
    *pump_next() = None;
    if STAMPS && IS_NC {
        unsafe { COUNTERS = (0, 0, [0; dm::nc_counters::MAX_READS as usize], false) };
    }
}
