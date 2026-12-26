// The data mover, shared by RISCV B's image (`bin/dm_b.rs`) and RISCV NC's
// (`bin/dm_nc.rs`): each binary defines `M`, its `tt_isa::dm::Mover` -- the
// mailbox, list ring, scratch and trace chunk it uses -- and includes this.
// Protocol and layout are `tt_isa::dm`, which the host shares.

use tt_firmware::{l1_read32, l1_write32, mailbox_word, noc, publish};
use tt_isa::dm::{self, op, record, Descriptor, Entry, Transform};
use tt_isa::mailbox::role::Mailbox;
use tt_isa::mailbox::{offset, status};
use tt_isa::noc::niu::{Command, DramMove, Niu, TxnId};

const TXN: TxnId = match TxnId::new(if IS_NC { dm::TXN_NC } else { dm::TXN_B }) {
    Some(t) => t,
    None => panic!(),
};
/// The barrier's own requests, apart from the moves'.
const BARRIER_TXN: TxnId = match TxnId::new(3) {
    Some(t) => t,
    None => panic!(),
};
/// A barrier release's multicasts: never waited on by ID (`noc::issue_multicast`).
const RELEASE_TXN: TxnId = match TxnId::new(5) {
    Some(t) => t,
    None => panic!(),
};
/// RISCV B's prefetch reads (`record::GATHER_PREFETCH`): drained only by a `WAIT` with
/// `dm::WAIT_PREFETCH`, and before a list is reported done.
const PREFETCH_TXN: TxnId = match TxnId::new(dm::TXN_PREFETCH) {
    Some(t) => t,
    None => panic!(),
};

/// RISCV B's trace fetches read ahead ([`fetch_ahead`]): drained only by B, before it runs the
/// chunk they bring and at a list's end.
const FETCH_TXN: TxnId = match TxnId::new(dm::TXN_FETCH) {
    Some(t) => t,
    None => panic!(),
};

/// This mover's credits ([`credit`]): apart from its moves', so the wait for a credit's response
/// is for the credit alone, and from the other mover's, since an ID's count is the tile's NIU's.
const CREDIT_TXN: TxnId = match TxnId::new(if IS_NC {
    dm::TXN_CREDIT_NC
} else {
    dm::TXN_CREDIT_B
}) {
    Some(t) => t,
    None => panic!(),
};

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

fn pump_fail(code: u32) {
    // SAFETY: as `pump_slot`.
    unsafe {
        if PUMP_ERROR == 0 {
            PUMP_ERROR = code;
        }
    }
    *pump_slot() = None;
}

/// The most reads one wait-loop turn issues: one, so a wait that ends goes on at once; a long wait
/// turns many times.
const PUMP_TURN: u32 = 1;

/// Issue up to `most` of the queued prefetch's reads while `PREFETCH_TXN` has room, or, with
/// `most` `u32::MAX`, every one left (waiting for room). Bounded because a read completes faster
/// than the mover issues the next (divergence row 72 on ttsim, and ~0.27 us an issue on silicon):
/// room alone would issue them all before the next entry. Each is a plain read checked as any
/// (`Descriptor::decode`), issued through initiator 0 (`noc::issue_dram_on`), so the fast path's
/// initiator keeps what it holds.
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
    if STAMPS && !all && issued {
        use tt_isa::dataflow::{NcWait, NC_WAITS};
        let took = wall_clock().wrapping_sub(since);
        let word = |w: NcWait| NC_WAITS + w as u64 * 4;
        wr(word(NcWait::Pump), rd(word(NcWait::Pump)).wrapping_add(took));
        wr(word(NcWait::PumpTurns), rd(word(NcWait::PumpTurns)).wrapping_add(1));
        if took > rd(word(NcWait::PumpLongest)) {
            wr(word(NcWait::PumpLongest), took);
        }
    }
}

/// [`pump`]'s reads from `c`: up to `most`, or with `all` every one left. Whether it issued any.
#[inline(always)]
fn pump_reads(c: &mut record::PrefetchCursor, most: u32, all: bool) -> bool {
    // SAFETY: as `pump_slot`.
    let (me, usable) = unsafe { PUMP_AT };
    let mut issued_any = false;
    for _ in 0..most {
        if !all && !noc::has_room(PREFETCH_TXN) {
            return issued_any;
        }
        let e = match c.next() {
            None => {
                *pump_slot() = None;
                read_mark(in_window());
                return issued_any;
            }
            Some(Ok(e)) => e,
            Some(Err(code)) => {
                pump_fail(code);
                return issued_any;
            }
        };
        issued_any = true;
        let issued = read_general(me, usable, &e, PREFETCH_TXN, false);
        if let Err(code) = issued {
            pump_fail(code);
            return issued_any;
        }
    }
    issued_any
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
            record::len(head) as u32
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
                let issued = read_general(me, usable, &e, FETCH_TXN, false);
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

/// Send B's reads out on `txn` from now on. The fast read path keeps the request tag, which holds
/// the ID, from one read to the next: it is told to write every register again.
fn set_read_txn(txn: TxnId) {
    // SAFETY: as `read_txn`.
    unsafe { READ_TXN = txn };
    noc::set_read_path(noc::read_fast());
}

/// The coordinator's last release: `NIU_MST_WR_ACK_RECEIVED` before it, and the
/// acknowledgements it expects. The next release waits for them first, so at most one
/// release's multicasts are in flight. In local data RAM, which `firmware_main` zeroes since
/// ttsim does not.
#[link_section = ".local"]
static mut LAST_RELEASE: (u32, u32) = (0, 0);

fn last_release() -> &'static mut (u32, u32) {
    // SAFETY: one core runs this firmware, with no interrupts; no reference outlives its use.
    unsafe { &mut *core::ptr::addr_of_mut!(LAST_RELEASE) }
}

fn rd(addr: u64) -> u32 {
    // SAFETY: every address used is an aligned word of the mover's mailbox, its
    // list, its scratch slot, or a destination slot `Entry::decode` placed
    // inside L1.
    unsafe { l1_read32(addr) }
}

fn wr(addr: u64, v: u32) {
    // SAFETY: as `rd`, or the timestamper's `TIMESTAMP` register, where a
    // store only appends an event.
    unsafe { l1_write32(addr, v) }
}

/// Whether this image is RISCV NC's. B is a reader and NC the writer
/// (`dm::Mover::permits`): the write path, and with it every use of NoC #1
/// for writes, is compiled into NC's image alone.
const IS_NC: bool = matches!(M.core, tt_isa::tensix::Core::NC);

/// The entry the other direction would run, which this mover refuses
/// (`Mover::permits`, which the host checks lists against too): NC runs
/// writes, waits and credits only, B everything but GDDR writes. Const, so
/// each image drops the other's arms.
const fn reader_only() -> Result<(), u32> {
    if IS_NC {
        Err(dm::error::DIRECTION)
    } else {
        Ok(())
    }
}

/// Where writes go out, and this tile's coordinate as NoC #1 names it: set
/// per list by [`list_settings`], read per write. With `alternate`, `niu`
/// flips after each write entry (`dm::write_noc::ALTERNATE`). NC's only, as
/// its writes are. In local data RAM, as the `noc` module's state is.
#[derive(Copy, Clone)]
struct Writes {
    niu: Niu,
    alternate: bool,
    me1: (u8, u8),
}

#[link_section = ".local"]
static mut WRITES: Writes = Writes {
    niu: Niu::Noc0,
    alternate: false,
    me1: (0, 0),
};

fn writes() -> &'static mut Writes {
    // SAFETY: one core, no interrupts, and no reference outlives its use.
    unsafe { &mut *core::ptr::addr_of_mut!(WRITES) }
}

/// A run of [`dm::MCAST_RUN_ACKS`] multicasts under way, NC's: NoC #1's write-ack counter when
/// it began, and the acknowledgements its multicasts so far are owed (none: no run).
#[derive(Copy, Clone)]
struct McastRun {
    before: u32,
    acks: u32,
}

#[link_section = ".local"]
static mut MCAST_RUN: McastRun = McastRun { before: 0, acks: 0 };

fn mcast_run() -> &'static mut McastRun {
    // SAFETY: one core, no interrupts, and no reference outlives its use.
    unsafe { &mut *core::ptr::addr_of_mut!(MCAST_RUN) }
}

/// Count a run's acknowledgements, if one is under way: before any entry not of it, and at a
/// list's end, so its writes have landed where a lone multicast's would have ([`wait_acks`]).
#[inline(always)]
fn settle_multicasts() -> Result<(), u32> {
    let r = mcast_run();
    if IS_NC && r.acks != 0 {
        let (before, acks) = (r.before, r.acks);
        r.acks = 0;
        if noc::wr_acks_on(Niu::Noc1).wrapping_sub(before) < acks {
            wait_acks(Niu::Noc1, before, acks)?;
        }
    }
    Ok(())
}

/// Wait until `niu`'s write-acknowledgement counter has counted `expected` since `before`: NC's run
/// of multicasts ([`settle_multicasts`]), or B's last barrier release ([`release`]). An
/// acknowledgement that never comes must not leave the mover spinning where nothing names it, so
/// it polls the streams' abort word through a fence, as a credit wait does (the host's cancel,
/// `tt_kernels::channel`); a role's panic cannot hold an acknowledgement back, so unlike a credit
/// wait it does not look for one. The mover's wait reason is `dataflow::ACK_WAIT` and
/// `dm::ACK_WAIT` holds `[before, expected]` while it waits, and a cancelled wait is
/// `error::ACKS`. Called once the counter is found short, so a run whose acknowledgements are in
/// pays only the one read.
#[cold]
#[inline(never)]
fn wait_acks(niu: Niu, before: u32, expected: u32) -> Result<(), u32> {
    let reason = tt_isa::dataflow::WAIT_REASON + if IS_NC { 16 } else { 0 };
    wr(M.at(dm::ACK_WAIT), before);
    wr(M.at(dm::ACK_WAIT) + 4, expected);
    wr(reason, tt_isa::dataflow::ACK_WAIT);
    publish();
    while noc::wr_acks_on(niu).wrapping_sub(before) < expected {
        // The host's cancel lands in L1 over the NoC: fenced, as every L1 poll.
        publish();
        if rd(tt_isa::dataflow::ABORT) != 0 {
            return Err(dm::error::ACKS);
        }
    }
    wr(reason, 0);
    Ok(())
}

/// Issue one descriptor's bytes as NIU requests of at most 16 KiB, without
/// waiting for them. Every request's range is a sub-range of the checked
/// descriptor, so it is inside the channel and inside L1, with the congruence
/// preserved. Reads go out on NoC #0; writes on NoC #0 from B, and from NC on
/// the NIU the host chose (`M.at(dm::WRITE_NOC)`), each through the port of
/// its channel that NIU owns nearest the one asked for
/// (`DramChannel::port_for`).
#[link_section = ".text.hot"]
fn issue(me: (u8, u8), d: Descriptor) -> Result<(), u32> {
    if !IS_NC && d.op == op::READ {
        return read_move(me, d, read_txn(), noc::read_fast());
    }
    // B only reads and NC only writes (`Mover::permits`): the write path is
    // NC's alone, and NC has no read path.
    if IS_NC && d.op != op::READ {
        issue_write(me, d)
    } else {
        Err(dm::error::DIRECTION)
    }
}

/// [`issue`]'s writes, NC's: through the NIU the host chose, out of the read
/// path (`.text.warm`: after the hot code and both NIUs' issue, `sections.x`).
#[link_section = ".text.warm"]
#[inline(never)]
fn issue_write(me: (u8, u8), d: Descriptor) -> Result<(), u32> {
    let w = *writes();
    if w.alternate {
        writes().niu = if w.niu == Niu::Noc0 {
            Niu::Noc1
        } else {
            Niu::Noc0
        };
    }
    if w.niu == Niu::Noc1 {
        issue_via::<true>(w.me1, d, d.range.channel().port_for(Niu::Noc1, d.port))
    } else {
        issue_via::<false>(me, d, d.range.channel().port_for(Niu::Noc0, d.port))
    }
}

/// [`op::WRITE_L1`]'s one request, NC's: `len` bytes of this tile's L1 at `from` to `to` in the L1
/// of tile `at`, through the NIU NC's writes go out on (as [`issue_write`], without flipping an
/// alternating NIU), under NC's ID, so the drains that wait for its GDDR writes wait for it too.
#[link_section = ".text.warm"]
#[inline(never)]
fn issue_l1_write(me: (u8, u8), at: (u8, u8), to: u32, from: u32, len: u32) -> Result<(), u32> {
    use tt_isa::noc::niu::Endpoint;
    ethernet_on_noc1(at)?;
    let w = *writes();
    let (niu, me) = match w.niu {
        Niu::Noc1 => (Niu::Noc1, w.me1),
        Niu::Noc0 => (Niu::Noc0, me),
    };
    let cmd = Command::Write {
        from_local: from,
        to: Endpoint {
            x: at.0,
            y: at.1,
            addr: to,
        },
        len,
    };
    noc::issue(niu, &cmd, me, TXN).map_err(|_| dm::error::ALIGNMENT)
}

/// An Ethernet tile (its translated coordinate, which the decode admits only
/// into its ring) is written and credited by NC alone, on NoC #1 alone, with
/// its writes not alternating: E1 issues on NoC #1, and base firmware on E0
/// uses NoC #0 (`docs/guide/multi-card.md`). Anything else is
/// [`dm::error::DIRECTION`], before any request.
#[inline(always)]
fn ethernet_on_noc1(at: (u8, u8)) -> Result<(), u32> {
    if tt_isa::noc::grid::is_ethernet_translated(at.0, at.1) {
        let w = *writes();
        if !IS_NC || w.niu != Niu::Noc1 || w.alternate {
            return Err(dm::error::DIRECTION);
        }
    }
    Ok(())
}

/// [`op::CREDIT`]: once every request this mover has issued under its own ID has completed (a
/// multicast run is already counted: it ends before any other entry), one full-width atomic
/// increment of the word at `addr` in the L1 of `at`, then a wait for its response. A write
/// followed by an atomic is not ordered on the NoC, so the wait for the writes' acknowledgements is
/// what makes the credit follow its data. B's goes out on NoC #0; NC's through the NIU its writes
/// do, as [`issue_l1_write`]'s.
#[link_section = ".text.warm"]
#[inline(never)]
fn credit(me: (u8, u8), at: (u8, u8), addr: u32, value: u32) -> Result<(), u32> {
    use tt_isa::noc::niu::Endpoint;
    ethernet_on_noc1(at)?;
    land();
    publish();
    let since = since_now();
    let (niu, me) = match (IS_NC, writes().niu) {
        (true, Niu::Noc1) => (Niu::Noc1, writes().me1),
        _ => (Niu::Noc0, me),
    };
    let cmd = Command::AtomicIncrement {
        to: Endpoint {
            x: at.0,
            y: at.1,
            addr,
        },
        value,
        ret_local: M.at(dm::CREDIT_RET) as u32,
    };
    noc::issue(niu, &cmd, me, CREDIT_TXN).map_err(|_| dm::error::ALIGNMENT)?;
    noc::wait(CREDIT_TXN);
    spent_at(dm::b_totals::What::Credits as usize, since);
    Ok(())
}

/// [`op::WRITE_L1_MCAST`], NC's: once its earlier writes have landed, the multicast of `len` bytes
/// at `from` to `to` in every tile of `start..=end` through NoC #1, as requests of at most
/// `MAX_REQUEST_BYTES` issued back to back (`dm::MCAST_LEN_MAX` an entry: a strip's whole range is
/// decoded and checked once, not a request at a time) and linked, one reservation of the tree for
/// all of them, then their acknowledgements counted on that NIU's write-ack counter, which nothing
/// else then moves (B never writes through NoC #1). Refused through NoC #0, whose counter B's
/// barrier release moves, and for a rectangle of this tile alone (one holding it is every other
/// tile's). One of a run ([`dm::MCAST_RUN_ACKS`]) adds its acknowledgements to the run's and does
/// not wait for them; the run's first still waits for NC's earlier writes, and a later one waits
/// for the one before it ([`settle_multicasts`], as before any other entry): a reservation refused
/// by an earlier multicast's can jam the NoC (`noc::multicast`, `PATH_RESERVE`), so no tile has two
/// in flight that are not linked.
#[link_section = ".text.warm"]
#[inline(never)]
fn multicast_l1(
    me: (u8, u8),
    start: (u8, u8),
    end: (u8, u8),
    [to, from, len]: [u32; 3],
    run: bool,
) -> Result<(), u32> {
    use tt_isa::noc::multicast::{corners_hi, registers_to};
    const MCAST_TXN: TxnId = match TxnId::new(dm::TXN_NC_MCAST) {
        Some(t) => t,
        None => panic!(),
    };
    let w = *writes();
    if w.niu != Niu::Noc1 {
        return Err(dm::error::DIRECTION);
    }
    // The NIU leaves its own tile out of its broadcast (`NOC_CMD_BRCST_SRC_INCLUDE` clear), so a
    // rectangle holding it acknowledges once fewer; one of nothing else is refused.
    let inside = (start.0..=end.0).contains(&me.0) && (start.1..=end.1).contains(&me.1);
    let acks = (end.0 - start.0 + 1) as u32 * (end.1 - start.1 + 1) as u32 - inside as u32;
    if acks == 0 {
        return Err(dm::error::RANGE);
    }
    let hi = corners_hi(start, end, Niu::Noc1);
    let max = tt_isa::noc::niu::MAX_REQUEST_BYTES;
    // Every request's registers are checked before the first goes out, so a refusal leaves
    // nothing half sent.
    let mut off = 0;
    while off < len {
        let piece = (len - off).min(max);
        registers_to(from + off, to + off, piece, hi, w.me1, MCAST_TXN, false)
            .map_err(|_| dm::error::ALIGNMENT)?;
        off += piece;
    }
    settle_multicasts()?;
    noc::wait(TXN);
    let r = mcast_run();
    r.before = noc::wr_acks_on(Niu::Noc1);
    let mut off = 0;
    while off < len {
        let piece = (len - off).min(max);
        let more = off + piece < len;
        if let Ok(regs) = registers_to(from + off, to + off, piece, hi, w.me1, MCAST_TXN, more) {
            noc::issue_multicast_on(Niu::Noc1, &regs);
            r.acks += acks;
        }
        off += piece;
    }
    if !run {
        settle_multicasts()?;
    }
    Ok(())
}

/// One descriptor's requests through NoC #1 (`NOC1`) or NoC #0, on `port`.
#[inline(always)]
fn issue_via<const NOC1: bool>(me: (u8, u8), d: Descriptor, port: u8) -> Result<(), u32> {
    let niu = if NOC1 { Niu::Noc1 } else { Niu::Noc0 };
    // The whole descriptor checked once; each request then only encoded.
    let write = d.op != op::READ;
    let txn = if IS_NC || write { TXN } else { read_txn() };
    let mv = DramMove::new(d.range, port, d.l1, write, me, txn, niu)
        .map_err(|_| dm::error::ALIGNMENT)?;
    // B's reads on NoC #0 only, and only when the host chose the fast path
    // (`dm::READ_FAST`): each request then writes just the initiator words
    // that changed (`noc::issue_read`). One loop either way, so the image
    // holds one copy of the move's checks and encoding.
    let fast = !NOC1 && !IS_NC && noc::read_fast();
    for r in mv.words() {
        if fast {
            noc::room_for_read(txn);
            noc::issue_read(
                r.targ, r.targ_hi, r.ret, r.ret_hi, r.tag, r.ctrl, r.len, txn,
            );
        } else {
            noc::issue_dram_on::<NOC1>(
                r.targ, r.targ_hi, r.ret, r.ret_hi, r.tag, r.ctrl, r.len, txn,
            );
        }
    }
    Ok(())
}

/// RISCV B's record expansion ([`record::expand_reads_into`]): a plain read of one request (each of
/// a gather's tiles, which arrive as their words, [`record::Sink::read`]) goes straight to the NoC
/// ([`dm::ReadPlan`]: the general path's checks and request, made from values the record's reads
/// share); every other entry runs as an entry. On the fast read path a run of them is one
/// [`noc::ReadBatch`] (the in-flight room and the initiator's key held for the run, one fence at
/// its end), ended before any other entry runs and when the record ends ([`PlannedReads::end`]).
struct PlannedReads {
    me: (u8, u8),
    usable: u32,
    txn: TxnId,
    plan: dm::ReadPlan,
    /// The chip's endpoints, read in place in local data RAM ([`read_table`]).
    table: &'static dm::ReadTable,
    batch: Option<noc::ReadBatch>,
    /// What a `profile` image's gather probe skips (`dm::PROBE_GATHER`): only there.
    #[cfg(feature = "profile")]
    probe: u32,
}

impl PlannedReads {
    #[inline(always)]
    fn issue(&mut self, r: tt_isa::noc::niu::DramRequest) {
        if noc::read_fast() {
            let txn = self.txn;
            self.batch
                .get_or_insert_with(|| noc::ReadBatch::begin(txn))
                .issue(r.targ, r.targ_hi, r.ret, r.ret_hi, r.tag, r.ctrl, r.len);
        } else {
            issue_request(r, self.txn);
        }
    }

    /// End the batch, if one is open: before any other entry, and at the record's end.
    #[inline(always)]
    fn end(&mut self) {
        if let Some(b) = self.batch.take() {
            b.end();
        }
    }
}

#[cfg(feature = "profile")]
impl PlannedReads {
    /// A tile read under the gather probe (`dm::PROBE_GATHER`, a `profile` image's): its request
    /// made without the checks, or made and not issued, or neither. Out of line, so the probe
    /// moves nothing in the path it measures.
    #[cold]
    #[inline(never)]
    fn probed(&mut self, channel: u32, port: u32, offset: u32, to: u32, len: u32) -> Result<(), u32> {
        use dm::probe_gather::{SKIP_CHECKS, SKIP_ISSUE, SKIP_REQUEST};
        if self.probe & SKIP_REQUEST != 0 {
            return Ok(());
        }
        let r = if self.probe & SKIP_CHECKS != 0 {
            self.plan.read_unchecked(channel, port, offset, to, len)
        } else {
            self.plan.read(channel, port, offset, to, len)?
        };
        match r {
            Some(r) if self.probe & SKIP_ISSUE == 0 => self.issue(r),
            Some(_) => {}
            None => return Err(dm::error::RANGE),
        }
        Ok(())
    }
}

/// B's read endpoints ([`dm::ReadTable`], the chip's alone, whatever the tile or read ID): made
/// in [`firmware_main`] for the chip's usable channels and read in place by every record's tile
/// reads ([`read_table`]). In local data RAM: B has no data cache, and a table kept in L1 and
/// copied into each record's sink cost Inkling 2 Mini's decode step 0.4 ms (2026-11-28,
/// `docs/learnings/performance-log.md`).
#[link_section = ".local"]
static mut READ_TABLE: dm::ReadTable = dm::ReadTable::EMPTY;

/// The read table for `usable` ([`READ_TABLE`]): one word compared, and remade only for other
/// channels than it was made for (never, after [`firmware_main`]'s).
#[inline(always)]
fn read_table(usable: u32) -> &'static dm::ReadTable {
    // SAFETY: B's own single-threaded state; nothing else holds it across this call.
    let table = unsafe { &mut *core::ptr::addr_of_mut!(READ_TABLE) };
    if table.usable() != usable {
        remake_read_table(table, usable);
    }
    table
}

#[cold]
#[inline(never)]
fn remake_read_table(table: &mut dm::ReadTable, usable: u32) {
    *table = dm::ReadTable::new(usable);
}

/// A gather row's whole tiles ([`record::Sink::row`]) as RISCV B reads them: one small function,
/// its state in registers, each tile's request made from the read table and issued, the read
/// path chosen once. The same reads in the same order, refused where the per-tile path refuses.
#[inline(never)]
fn planned_row(
    sink: &mut PlannedReads,
    cursor: &mut record::Cursor<'_>,
    count: u32,
    port0: u32,
    to: u32,
    len: u32,
) -> Result<(), u32> {
    const PORTS: u32 = tt_isa::dram::PORTS as u32;
    let mut port = port0 % PORTS;
    for k in 0..count {
        let (ch, off) = cursor.next_with_slot(len as u64)?;
        let at = to + k * len;
        match sink.plan.read_from(sink.table, ch, port, off, at, len)? {
            Some(r) => sink.issue(r),
            None => record::Sink::entry(sink, [op::READ, ch, port, off, at, len, 0, 0])?,
        }
        port = if port + 1 == PORTS { 0 } else { port + 1 };
    }
    Ok(())
}

impl record::Sink for PlannedReads {
    /// Out of line: every one of a record's entries but a gather's tile reads comes here, from
    /// some thirty places in the expansion, which inlined copies of it grew by ~5 KiB -- moving
    /// the per-chunk code after it, which cost a product with no reads at all 14% (B's
    /// instruction cache is ~4 KiB, `sections.x`).
    #[inline(never)]
    fn entry(&mut self, e: [u32; 8]) -> Result<(), u32> {
        match self.plan.request(&e)? {
            Some(r) => {
                self.issue(r);
                Ok(())
            }
            None => {
                self.end();
                record_entry(self.me, self.usable, e)
            }
        }
    }

    #[inline(always)]
    fn read(&mut self, channel: u32, port: u32, offset: u32, to: u32, len: u32) -> Result<(), u32> {
        #[cfg(feature = "profile")]
        if GATHER_PROBE && self.probe != 0 {
            return self.probed(channel, port, offset, to, len);
        }
        match self.plan.read_from(self.table, channel, port, offset, to, len)? {
            Some(r) => {
                self.issue(r);
                Ok(())
            }
            None => self.entry([op::READ, channel, port, offset, to, len, 0, 0]),
        }
    }

    #[inline(always)]
    fn row(
        &mut self,
        cursor: &mut record::Cursor<'_>,
        count: u32,
        port0: u32,
        to: u32,
        len: u32,
    ) -> Result<(), u32> {
        // The gather probe takes the tiles one at a time, as before the row's own path.
        #[cfg(feature = "profile")]
        if GATHER_PROBE && self.probe != 0 {
            const PORTS: u32 = tt_isa::dram::PORTS as u32;
            let mut port = port0 % PORTS;
            for k in 0..count {
                let (ch, off) = cursor.next_with_slot(len as u64)?;
                record::Sink::read(self, ch, port, off, to + k * len, len)?;
                port = if port + 1 == PORTS { 0 } else { port + 1 };
            }
            return Ok(());
        }
        planned_row(self, cursor, count, port0, to, len)
    }
}

/// One GDDR read request on NoC #0 under `txn`, made and checked already ([`dm::ReadPlan`]):
/// through the fast read path when the host chose it, as [`issue_via`] issues each of a move's.
#[inline(always)]
fn issue_request(r: tt_isa::noc::niu::DramRequest, txn: TxnId) {
    if noc::read_fast() {
        noc::room_for_read(txn);
        noc::issue_read(r.targ, r.targ_hi, r.ret, r.ret_hi, r.tag, r.ctrl, r.len, txn);
    } else {
        noc::issue_dram_read(r, txn);
    }
}

/// A list's `READ_L1` entry `w` on RISCV B, first thing in [`exec`]: decoded by its own arm of
/// `Entry::decode` (`Entry::decode_l1`, so the two refuse alike), then [`read_l1_at`].
#[link_section = ".text.hot"]
#[inline(never)]
fn read_l1(me: (u8, u8), w: &[u32; 8]) -> Result<(), u32> {
    match Entry::decode_l1(*w)? {
        Entry::L1Read {
            x,
            y,
            from,
            to,
            len,
        } => read_l1_at(me, (x, y), from, to, len),
        _ => Err(dm::error::OP),
    }
}

/// A decoded `READ_L1`'s one request: `len` bytes of tile `at`'s L1 at `from` to this tile's at
/// `to`, encoded with `Command::Read`'s registers and checks (`DramRequest::l1_read`) and issued
/// from arguments as a GDDR read is ([`noc::issue_l1_read`]), not through a register array.
#[inline(always)]
fn read_l1_at(me: (u8, u8), at: (u8, u8), from: u32, to: u32, len: u32) -> Result<(), u32> {
    use tt_isa::noc::niu::{DramRequest, Endpoint};
    let txn = read_txn();
    let from = Endpoint {
        x: at.0,
        y: at.1,
        addr: from,
    };
    let r = DramRequest::l1_read(from, to, len, me, txn).map_err(|_| dm::error::ALIGNMENT)?;
    noc::issue_l1_read(r, txn);
    Ok(())
}

/// A list's plain READ entry `w` on RISCV B: checked and encoded once by
/// [`dm::ReadPlan::read_from`], the endpoint looked up, as a record's tile reads are. A read of no
/// bytes or of more than one request, and every read on the fast read path, go to
/// [`read_general`], which refuses, splits or issues them as before. Every refusal is
/// `Entry::decode`'s, code for code (`tt_isa::dm`'s tests hold the two equal).
#[inline(always)]
fn read_one(me: (u8, u8), usable: u32, w: &[u32; 8]) -> Result<(), u32> {
    let txn = read_txn();
    if noc::read_fast() {
        return read_general(me, usable, w, txn, true);
    }
    let plan = dm::ReadPlan::new(usable, me, txn);
    match plan.read_from(read_table(usable), w[1], w[2], w[3], w[4], w[5])? {
        Some(r) => noc::issue_dram_read(r, txn),
        None => return read_general(me, usable, w, txn, false),
    }
    Ok(())
}

/// A plain READ by the general path: decoded ([`Descriptor::decode`]), then a whole move: the
/// prefetch's reads, a record's that its plan leaves, and a list's on the fast read path.
#[cold]
#[inline(never)]
fn read_general(
    me: (u8, u8),
    usable: u32,
    w: &[u32; 8],
    txn: TxnId,
    fast: bool,
) -> Result<(), u32> {
    let d = Descriptor::decode(usable, op::READ, w[1], w[2], w[3], w[4], w[5])?;
    read_move(me, d, txn, fast)
}

/// A checked descriptor's read on RISCV B, of any length: through the port of its channel that
/// NoC #0 owns, in requests of at most 16 KiB.
#[inline(never)]
fn read_move(me: (u8, u8), d: Descriptor, txn: TxnId, fast: bool) -> Result<(), u32> {
    let port = d.range.channel().port_for(Niu::Noc0, d.port);
    let mv = DramMove::new(d.range, port, d.l1, false, me, txn, Niu::Noc0)
        .map_err(|_| dm::error::ALIGNMENT)?;
    for r in mv.words() {
        if fast {
            noc::room_for_read(txn);
            noc::issue_read(r.targ, r.targ_hi, r.ret, r.ret_hi, r.tag, r.ctrl, r.len, txn);
        } else {
            noc::issue_dram_read(r, txn);
        }
    }
    Ok(())
}

/// The prefetch ID's cap the host set (`dm::PREFETCH_CAP`, 0 for `dm::TILE_IN_FLIGHT_CAP`).
fn prefetch_cap() -> u32 {
    match rd(M.at(dm::PREFETCH_CAP)) {
        0 => dm::TILE_IN_FLIGHT_CAP,
        cap => cap,
    }
}

/// What the host may change between lists: the in-flight cap, on B the read
/// path (`dm::READ_FAST`) and split barriers (`dm::SPLIT_BARRIERS`) and, on NC, the NIU the
/// writes go out on.
fn list_settings() {
    noc::set_cap(TXN, rd(M.at(dm::IN_FLIGHT_CAP)));
    if !IS_NC {
        // Nothing is in flight on it: the last list's end drained it.
        noc::set_cap(PREFETCH_TXN, prefetch_cap());
        noc::set_read_path(rd(M.at(dm::READ_FAST)) != 0);
        // SAFETY: one core, no interrupts; no barrier is pending between lists.
        unsafe { SPLIT = SPLIT_BUILT && rd(M.at(dm::SPLIT_BARRIERS)) == 1 };
        return;
    }
    let mode = rd(M.at(dm::WRITE_NOC));
    let w = writes();
    w.niu = if mode == dm::write_noc::NOC1 {
        Niu::Noc1
    } else {
        Niu::Noc0
    };
    w.alternate = mode == dm::write_noc::ALTERNATE;
}

/// The tile counter's low word, which ttsim models (divergence row 54). The
/// clock `noc` times waits for room under the in-flight cap with: read only
/// when a request has to wait.
fn wall_clock() -> u32 {
    rd(tt_isa::tensix::timestamper::WALL_CLOCK_L)
}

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
    let at = tt_isa::dataflow::NC_WAITS + what as u64 * 4;
    wr(at, rd(at).wrapping_add(wall_clock().wrapping_sub(since)));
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

/// Transpose the tile in the scratch slot into the slot at `dst`: header
/// copied, datum `(r, c)` from `(c, r)`, both in face order -- face `(fr, fc)`
/// of the result is face `(fc, fr)` of the source, transposed.
#[inline(never)]
fn transpose_from_scratch(dst: u64) {
    for w in 0..(dm::TILE_DATA / 4) {
        wr(dst + w * 4, rd(M.scratch + w * 4));
    }
    let src = (M.scratch + dm::TILE_DATA) as *const u32;
    let out = (dst + dm::TILE_DATA) as *mut u32;
    for fr in 0..2usize {
        for fc in 0..2usize {
            let (from, to) = ((fc * 2 + fr) * 256, (fr * 2 + fc) * 256);
            for i in 0..16usize {
                for j in 0..16usize {
                    // SAFETY: both slots are inside L1 (`Entry::decode`), and
                    // indices stay inside their 1024 datums. Plain accesses: the
                    // NoC's writes to the scratch were fenced before this, and
                    // the caller fences these stores before anything reads them.
                    unsafe { *out.add(to + i * 16 + j) = *src.add(from + j * 16 + i) };
                }
            }
        }
    }
}

/// The tile in the scratch slot into the slot at `dst`, its column 0 copied
/// into every column (`dm::op::READ_BROADCAST_COL`): header copied, datum
/// `(r, c)` from `(r, 0)`.
#[inline(never)]
fn broadcast_col0_from_scratch(dst: u64) {
    for w in 0..(dm::TILE_DATA / 4) {
        wr(dst + w * 4, rd(M.scratch + w * 4));
    }
    let (src, out) = (M.scratch + dm::TILE_DATA, dst + dm::TILE_DATA);
    for r in 0..32usize {
        let v = rd(src + dm::face_index(r, 0) as u64 * 4);
        for c in 0..32usize {
            wr(out + dm::face_index(r, c) as u64 * 4, v);
        }
    }
}

/// `dm::op::FILL`: `v` at every datum of the tile slot `dst` outside its
/// first `param & 0xff` rows and `param >> 8` columns (`0` meaning 32).
/// Stores only: the mover moves data and does no arithmetic.
#[inline(never)]
fn fill(v: u32, param: u32, dst: u64, halfwords: bool) {
    let dst = dst + dm::TILE_DATA;
    let rows = dm::fill::extent(param & 0xff) as usize;
    let cols = dm::fill::extent(param >> 8) as usize;
    for r in 0..32usize {
        for c in 0..32usize {
            if r >= rows || c >= cols {
                if halfwords {
                    // SAFETY: Entry::decode checks the whole slot in L1.
                    unsafe { core::ptr::write_volatile((dst + dm::face_index(r, c) as u64 * 2) as *mut u16, v as u16); }
                } else {
                    wr(dst + dm::face_index(r, c) as u64 * 4, v);
                }
            }
        }
    }
    // The stores must reach L1 before the mover's next NoC write reads it.
    publish();
}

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
    let traced = trace_mode() != 0 && in_window();
    trace(traced, tt_isa::mailbox::trace::ROLES_DONE, generation);
    if STAMPS && traced {
        // The math role's pushing and its waits for the coprocessor, if it measured
        // them (`mailbox::trace_word::PUSH`): written before its acknowledgement,
        // which the polls above read through a fence.
        use tt_isa::mailbox::trace as ev;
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
    Ok(())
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
                for k in 0..BATCH_TIME_WORDS {
                    wr(at, rd(mb.batch_time(batch, k)));
                    at += 4;
                }
            }
        }
        for t in 0..3 {
            let mb = Mailbox::of(t);
            for k in 0..ROLE_TOTAL_WORDS {
                wr(at, rd(mb.role_total(k)));
                at += 4;
            }
        }
        wr(dm::BATCH_LOG, used + words);
        trace(true, ev::BATCH_BASE, used);
    }
    wr(t0.batch_count(), 0);
    wr(t2.batch_count(), 0);
    publish();
}

/// Record `event` through the tile's timestamper, if this list is traced
/// (`M.at(dm::TRACE)`). One 128-bit event per store, so the mover's events and the
/// role runners' share one stream without interleaving.
fn trace(on: bool, event: u32, detail: u32) {
    use tt_isa::mailbox::trace as ev;
    use tt_isa::tensix::timestamper as ts;
    if STAMPS && on {
        wr(
            ts::TIMESTAMP,
            ts::event_128(ev::token_with(ev::MOVER, event, detail)),
        );
    }
}

/// What [`noc::read_bytes`] had counted at RISCV B's last `READ_BYTES` mark ([`read_mark`]),
/// less what did not fit the mark's detail. In local data RAM, set before the first list.
#[link_section = ".local"]
static mut READ_MARKED: u32 = 0;

/// RISCV B's `READ_BYTES` mark (`tt_isa::mailbox::trace::READ_BYTES`): the GDDR bytes it issued
/// since its last mark, stamped when `stamp`. Taken whenever a list is traced, stamped or not, so a
/// stamped mark counts from the mark before it, which the host times by that mark's stamp or, if it
/// was not stamped, leaves out. Nothing on NC; compiled out in an image without stamps.
#[inline(always)]
fn read_mark(stamp: bool) {
    if STAMPS && !IS_NC {
        read_mark_now(stamp);
    }
}

/// [`read_mark`]'s work: cold, so the code it adds stays out of the paths a read runs (marks in
/// the list loop cost tile-sized plain reads ~4%, `gddr_readers_by_channel`).
#[cold]
#[inline(never)]
fn read_mark_now(stamp: bool) {
    use tt_isa::mailbox::trace as ev;
    if trace_mode() != 0 {
        // SAFETY: as `pump_slot`.
        let marked = unsafe { READ_MARKED };
        let units = (noc::read_bytes().wrapping_sub(marked) >> ev::READ_UNIT_SHIFT).min(ev::DETAIL_MAX);
        // SAFETY: as above.
        unsafe { READ_MARKED = marked.wrapping_add(units << ev::READ_UNIT_SHIFT) };
        trace(stamp, ev::READ_BYTES, units);
    }
}

/// A `BARRIER` entry's `READ_BYTES` mark, at its arrival and at its release ([`read_mark`]),
/// stamped when the barrier meets the window. Here rather than in the list loop, which every entry
/// runs: a check there cost tile-sized plain reads ~4% (`gddr_readers_by_channel`).
#[cold]
#[inline(never)]
fn barrier_mark(head: [u32; 8]) {
    if STAMPS && trace_mode() != 0 {
        read_mark(barrier_meets_window(head));
    }
}

/// Whether a `BARRIER` entry `head` (a wait-only one standing for several of the trace's
/// barriers, `dm::BARRIER_STANDS_FOR`) meets the stamped window: its `READ_BYTES` marks are
/// stamped then, so a unit that waits across the window's start still times what its prefetch
/// issued while it waited.
fn barrier_meets_window(head: [u32; 8]) -> bool {
    let (lo, hi) = unsafe { TRACE_WINDOW };
    let b = unsafe { TRACE_BARRIERS };
    let n = if head[4] == 1 {
        head[dm::BARRIER_STANDS_FOR]
    } else {
        1
    };
    hi == 0 || (b < hi && b.wrapping_add(n) > lo)
}

/// `dm::op::BARRIER`: one NoC atomic increment of the coordinator's counter
/// (unless `arrive` is false, the wait-only form), then a wait until it reaches
/// `target`. Polling (`release` false): NoC reads of the counter. Released: the
/// coordinator reads its own counter and then multicasts `target` to every other
/// tile's `dm::BARRIER_RELEASE` ([`release`]); the others read their own. The NoC
/// writes L1 without invalidating the L0 cache: every check goes through a fence
/// (`publish`). Signed modulo 2^32, so the counter may wrap.
///
/// Split barriers (`dm::SPLIT_BARRIERS`, RISCV B) run it in two phases: [`ARRIVE`] arrives and
/// leaves the wait pending, made before the first later entry that is not B's own control
/// ([`before_entry`]), and [`WAIT`] makes it ([`settle`]). The coordinator's own arrival lands
/// first, and if it was the last it releases at once, as [`WHOLE`] does.
#[inline(never)]
fn barrier(
    me: (u8, u8),
    target: u32,
    x: u8,
    y: u8,
    arrive: bool,
    release: bool,
    phase: u32,
) -> Result<(), u32> {
    use tt_isa::noc::niu::Endpoint;
    let counter = Endpoint {
        x,
        y,
        addr: dm::BARRIER_COUNTER as u32,
    };
    use tt_isa::mailbox::trace::release as at;
    let reached = |v: u32| (v.wrapping_sub(target) as i32) >= 0;
    let coordinator = release && me == (x, y);
    if arrive && phase != WAIT {
        release_mark(at::ISSUE, 0);
        noc::issue(
            Niu::Noc0,
            &Command::AtomicIncrement {
                to: counter,
                value: 1,
                ret_local: M.at(dm::BARRIER_RET) as u32,
            },
            me,
            BARRIER_TXN,
        )
        .map_err(|_| dm::error::ALIGNMENT)?;
    }
    // An arrival lands before its wait; another unit's split arrival before its pending wait.
    if arrive && (phase != ARRIVE || coordinator) {
        noc::wait(BARRIER_TXN);
        release_mark(at::LANDED, 0);
    }
    if phase == ARRIVE && !(coordinator && reached(publish_rd(dm::BARRIER_COUNTER))) {
        *pending_slot() = Some(Pending {
            target,
            at: (x, y),
            arrive,
            release,
        });
        return Ok(());
    }
    if coordinator {
        // The coordinator: its counter is in its own L1. It releases only what it arrives at,
        // which the host makes every barrier, so each release is a later target.
        let mut turn = Turn::new();
        loop {
            publish();
            if reached(rd(dm::BARRIER_COUNTER)) {
                turn.mark(at::DETECT);
                break;
            }
            turn.missed();
            pump(PUMP_TURN);
        }
        return if arrive { self::release(me, target) } else { Ok(()) };
    }
    let mut turn = Turn::new();
    if release {
        loop {
            publish();
            if reached(rd(M.at(dm::BARRIER_RELEASE))) {
                turn.mark(at::SEEN);
                return Ok(());
            }
            turn.missed();
            pump(PUMP_TURN);
        }
    }
    loop {
        pump(PUMP_TURN);
        noc::issue(
            Niu::Noc0,
            &Command::Read {
                from: counter,
                to_local: M.at(dm::BARRIER_POLL) as u32,
                len: 4,
            },
            me,
            BARRIER_TXN,
        )
        .map_err(|_| dm::error::ALIGNMENT)?;
        noc::wait(BARRIER_TXN);
        publish();
        if (rd(M.at(dm::BARRIER_POLL)).wrapping_sub(target) as i32) >= 0 {
            turn.mark(at::SEEN);
            return Ok(());
        }
        turn.missed();
    }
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

/// [`barrier`]'s phases: arrive and wait, as every barrier without split barriers.
const WHOLE: u32 = 0;
/// Arrive and leave the wait pending (unless the coordinator can release at once).
const ARRIVE: u32 = 1;
/// The pending wait, after a split arrival.
const WAIT: u32 = 2;

/// A word of this tile's L1 another agent writes, read through a fence.
fn publish_rd(addr: u64) -> u32 {
    publish();
    rd(addr)
}

/// Whether the barrier counter `v` has reached `target` (signed modulo 2^32).
fn reached(v: u32, target: u32) -> bool {
    (v.wrapping_sub(target) as i32) >= 0
}

/// The coordinator's release of `target`: once the last release's acknowledgements are in, one
/// multicast write of it a rectangle of `dm::BARRIER_RECTS`, response-marked (non-posted, as
/// Blackhole needs a multicast), path-reserved, on static virtual channel 4, each once the one
/// before it is acknowledged (their trees share routers: `noc::multicast`, `PATH_RESERVE`). It does
/// not wait for the last: a later release writes a later target, so a recipient that sees this one
/// late waits no longer than its target needs.
#[cold]
#[inline(never)]
fn release(me: (u8, u8), target: u32) -> Result<(), u32> {
    use tt_isa::mailbox::trace::release as at;
    let (before, expected) = *last_release();
    if noc::wr_acks().wrapping_sub(before) < expected {
        wait_acks(Niu::Noc0, before, expected)?;
    }
    release_mark(at::ACKS, 0);
    let n = rd(dm::BARRIER_RECTS).min(dm::BARRIER_RECTS_MAX);
    if n == 0 {
        return Ok(());
    }
    wr(dm::BARRIER_RELEASE_STAGE, target);
    // `publish`'s `fence`, a counter's read and the request's register writes come between the store
    // and the NIU's read of it. `Ordering.md` promises that order only after a consumed read-back.
    publish();
    let start = noc::wr_acks();
    let mut acks = 0u32;
    for i in 0..n as u64 {
        let hi = rd(dm::BARRIER_RECTS + 4 + 8 * i);
        if acks != 0 && noc::wr_acks().wrapping_sub(start) < acks {
            wait_acks(Niu::Noc0, start, acks)?;
        }
        acks = acks.wrapping_add(rd(dm::BARRIER_RECTS + 8 + 8 * i));
        let regs = tt_isa::noc::multicast::registers_to(
            dm::BARRIER_RELEASE_STAGE as u32,
            dm::BARRIER_RELEASE as u32,
            4,
            hi,
            me,
            RELEASE_TXN,
            false,
        )
        .map_err(|_| dm::error::ALIGNMENT)?;
        noc::issue_multicast(&regs);
    }
    release_mark(at::RELEASED, 0);
    *last_release() = (start, acks);
    Ok(())
}

/// Whether this image has split barriers (`dm::SPLIT_BARRIERS`): RISCV B's, but not the gather
/// probe's (`dm_b_probe`, whose slot has no room): there the word is ignored. A profiled B stamps
/// the wait it defers into the next op ([`split_wait_mark`], `dm::SPLIT_WAIT`).
const SPLIT_BUILT: bool = !IS_NC && !GATHER_PROBE;

/// Split barriers, this list's setting. In local data RAM, set before the first list.
#[link_section = ".local"]
static mut SPLIT: bool = false;

/// A barrier RISCV B has arrived at and not yet waited for ([`barrier`], [`settle`]).
#[derive(Clone, Copy)]
struct Pending {
    /// Its target (patched) and its coordinator's tile.
    target: u32,
    at: (u8, u8),
    /// Whether this unit arrived (not a wait-only entry), and whether it waits for a release.
    arrive: bool,
    release: bool,
}

/// The barrier pending on B, if any. In local data RAM, set before the first list.
#[link_section = ".local"]
static mut PENDING: Option<Pending> = None;

/// The `SEQ` of a pair B started while a barrier was pending: NC is told only once B has waited
/// ([`settle`]), 0 for none. In local data RAM, set before the first list.
#[link_section = ".local"]
static mut NC_SEQ: u32 = 0;

fn pending_slot() -> &'static mut Option<Pending> {
    // SAFETY: one core, no interrupts; no reference outlives its use.
    unsafe { &mut *core::ptr::addr_of_mut!(PENDING) }
}

/// Whether a barrier is pending on B. Never in an image without split barriers, where all of
/// this compiles out.
#[inline(always)]
fn is_pending() -> bool {
    SPLIT_BUILT && pending_slot().is_some()
}

/// The pending barrier's target, if this unit is the coordinator that releases it.
fn coordinating(me: (u8, u8)) -> Option<u32> {
    match *pending_slot() {
        Some(p) if SPLIT_BUILT && p.release && p.at == me => Some(p.target),
        _ => None,
    }
}

/// Wait for the pending barrier, if any (the coordinator releasing it), then tell NC of the pair
/// started under it.
#[inline(never)]
fn settle(me: (u8, u8)) -> Result<(), u32> {
    if !SPLIT_BUILT {
        return Ok(());
    }
    let Some(p) = pending_slot().take() else {
        return Ok(());
    };
    split_wait_begin();
    split_wait_end(barrier(me, p.target, p.at.0, p.at.1, p.arrive, p.release, WAIT))?;
    // The sums go on through the wait: its clocks are the row's (`dm::b_totals::WAITED`), each
    // read before its stamp, so the host finds them from the stamps (`waits::Clocks`) and what
    // ran before the wait is the row's op's, under the barrier.
    // SAFETY: one core, no interrupts.
    let seq = unsafe { core::mem::replace(&mut *core::ptr::addr_of_mut!(NC_SEQ), 0) };
    if seq != 0 {
        wr(dm::Mover::NC.at(dm::SEQ), seq);
        publish();
    }
    Ok(())
}

/// Before a trace chunk's fetch with a barrier pending: the coordinator releases it first unless
/// the chunk was read ahead, so its release waits for no GDDR round trip.
#[inline(never)]
fn before_fetch(me: (u8, u8), ahead: bool) -> Result<(), u32> {
    if !ahead && coordinating(me).is_some() {
        settle(me)
    } else {
        poll_release(me)
    }
}

/// The coordinator, with a barrier pending: release it now if every unit has arrived. Nothing
/// on another unit, which waits only in [`settle`].
#[inline(never)]
fn poll_release(me: (u8, u8)) -> Result<(), u32> {
    if let Some(target) = coordinating(me) {
        publish();
        if reached(rd(dm::BARRIER_COUNTER), target) {
            return settle(me);
        }
    }
    Ok(())
}

/// Before entry `head` with a barrier pending ([`dm::split_early`]): run it under the barrier,
/// counted in `dm::SPLIT_EARLY`, or wait first.
#[inline(never)]
fn before_entry(me: (u8, u8), head: &[u32; 8]) -> Result<(), u32> {
    if dm::split_early(head) {
        wr(M.at(dm::SPLIT_EARLY), rd(M.at(dm::SPLIT_EARLY)).wrapping_add(1));
        poll_release(me)
    } else {
        settle(me)
    }
}

/// At a list's end: a barrier still pending is waited for; after a refusal it is forgotten, with
/// the pair start it kept from NC (the host resets the tile after a failed region).
#[inline(always)]
fn settle_end(me: (u8, u8), result: Result<(), u32>) -> Result<(), u32> {
    if !SPLIT_BUILT {
        return result;
    }
    settle_end_split(me, result)
}

#[inline(never)]
fn settle_end_split(me: (u8, u8), result: Result<(), u32>) -> Result<(), u32> {
    if result.is_err() {
        *pending_slot() = None;
        // SAFETY: one core, no interrupts.
        unsafe { NC_SEQ = 0 };
        return result;
    }
    settle(me)
}

/// Run one descriptor to completion.
#[link_section = ".text.hot"]
fn run(me: (u8, u8), d: Descriptor) -> Result<(), u32> {
    issue(me, d)?;
    noc::wait(TXN);
    Ok(())
}

/// Whether this image can stamp its work at all (the `profile` feature): without it every stamp,
/// and every read of [`dm::TRACE`], is compiled out.
const STAMPS: bool = cfg!(feature = "profile");

/// [`dm::TRACE`], its flags included, or 0 in an image that cannot stamp (no read).
fn trace_word() -> u32 {
    if STAMPS {
        rd(M.at(dm::TRACE))
    } else {
        0
    }
}

/// [`dm::TRACE`]'s mode (`dm::trace_mode::MODE`), or 0 in an image that cannot stamp. NC's word
/// holds at most a flag ([`dm::trace_mode::NC_LOG`]), so its mode is always 0.
fn trace_mode() -> u32 {
    trace_word() & dm::trace_mode::MODE
}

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
#[cold]
#[inline(never)]
fn nc_log_begin() {
    publish();
    let used = rd(dm::nc::LOG);
    let lost = rd(dm::nc::LOG + 4);
    unsafe {
        NC_LOG = [used, lost, u32::MAX, 0];
    }
    nc_log(dm::nc_log::tag(dm::nc_log::ANCHOR, 0));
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
    let [used, lost, last_tag, last] = unsafe { NC_LOG };
    let begin = tag == l::tag(l::ANCHOR, 0);
    let late = !begin && now.wrapping_sub(last) >= l::REANCHOR_CYCLES;
    if !begin && !late && tag == last_tag && l::coalesces(tag) {
        return;
    }
    let words = 1 + begin as u32 + 2 * late as u32;
    if l::HEADER_WORDS + used + words > dm::nc::LOG_WORDS {
        unsafe {
            NC_LOG[1] = lost + 1;
            // The next record is not of this one's run.
            NC_LOG[2] = u32::MAX;
        }
        wr(dm::nc::LOG + 4, lost + 1);
        return;
    }
    let mut at = dm::nc::LOG + 4 * (l::HEADER_WORDS + used) as u64;
    if late {
        wr(at, l::record(l::tag(l::ANCHOR, 1), now));
        wr(at + 4, now);
        at += 8;
    }
    wr(at, l::record(tag, now));
    if begin {
        wr(at + 4, now);
    }
    wr(dm::nc::LOG, used + words);
    unsafe {
        NC_LOG = [used + words, lost, tag, now];
    }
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
    return *noc::register(TXN);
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
    if let Some(what) = dm::b_totals::of_entry(op) {
        let own = now
            .wrapping_sub(begun.0)
            .wrapping_sub(inside().wrapping_sub(begun.1));
        let t = totals();
        t.sums[what as usize] = t.sums[what as usize].wrapping_add(own);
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
fn totals_row(head: [u32; 8]) {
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

/// What this image tells the host it can do ([`dm::CAPS`]).
const CAPS: u32 = dm::caps::VALID | if STAMPS { dm::caps::STAMPS } else { 0 };

/// Run one list entry: plain entries are issued without waiting; a transposed
/// read waits for its own tile before rearranging it; a kernel or a wait entry
/// first waits for everything before it.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn copy_words(
    mut src: u32,
    mut dst: u32,
    count: u32,
    src_stride: u32,
    dst_stride: u32,
    reps: u32,
    src_rep: u32,
    dst_rep: u32,
    halfwords: bool,
) {
    // SAFETY: decode checks every datum of every repetition lies inside the listed arena.
    unsafe {
        if halfwords {
            for _ in 0..reps {
                let (mut s, mut d) = (src, dst);
                for _ in 0..count {
                    let v = core::ptr::read_volatile(s as *const u16);
                    core::ptr::write_volatile(d as *mut u16, v);
                    s = s.wrapping_add(src_stride);
                    d = d.wrapping_add(dst_stride);
                }
                src = src.wrapping_add(src_rep);
                dst = dst.wrapping_add(dst_rep);
            }
        } else if src_stride == 4 && dst_stride == 4 && (dst <= src || dst - src >= 16) {
            for _ in 0..reps {
                let (mut s, mut d) = (src, dst);
                let mut n = 0u32;
                while n + 4 <= count {
                    let v0 = core::ptr::read_volatile(s as *const u32);
                    let v1 = core::ptr::read_volatile(s.wrapping_add(4) as *const u32);
                    let v2 = core::ptr::read_volatile(s.wrapping_add(8) as *const u32);
                    let v3 = core::ptr::read_volatile(s.wrapping_add(12) as *const u32);
                    core::ptr::write_volatile(d as *mut u32, v0);
                    core::ptr::write_volatile(d.wrapping_add(4) as *mut u32, v1);
                    core::ptr::write_volatile(d.wrapping_add(8) as *mut u32, v2);
                    core::ptr::write_volatile(d.wrapping_add(12) as *mut u32, v3);
                    s = s.wrapping_add(16);
                    d = d.wrapping_add(16);
                    n += 4;
                }
                while n < count {
                    let v = core::ptr::read_volatile(s as *const u32);
                    core::ptr::write_volatile(d as *mut u32, v);
                    s = s.wrapping_add(4);
                    d = d.wrapping_add(4);
                    n += 1;
                }
                src = src.wrapping_add(src_rep);
                dst = dst.wrapping_add(dst_rep);
            }
        } else {
            for _ in 0..reps {
                let (mut s, mut d) = (src, dst);
                for _ in 0..count {
                    let v = core::ptr::read_volatile(s as *const u32);
                    core::ptr::write_volatile(d as *mut u32, v);
                    s = s.wrapping_add(src_stride);
                    d = d.wrapping_add(dst_stride);
                }
                src = src.wrapping_add(src_rep);
                dst = dst.wrapping_add(dst_rep);
            }
        }
    }
}

#[link_section = ".text.hot"]
fn exec(me: (u8, u8), usable: u32, w: [u32; 8]) -> Result<(), u32> {
    // Reject the other mover's ops with explicit `const IS_NC` opcode lists before `Entry::decode`
    // (which is inlined here) so LLVM dead-code-eliminates every decode branch this mover never
    // runs. Unknown/retired ops fall through to `Entry::decode` and report `error::OP`.
    if IS_NC
        && matches!(
            w[0],
            op::READ
                | op::READ_TRANSPOSED
                | op::READ_BROADCAST_COL
                | op::READ_L1
                | op::COPY_WORDS
                | op::COPY_HALFWORDS
                | op::INDEX_PICK
                | op::RELEASED
                | op::PAIR_CALL
                | op::LIST
                | op::KERNEL_WAIT
                | op::KERNEL
                | op::LAUNCH
                | op::BARRIER
                | op::CALL
                | op::POKE
                | op::SKIP_IF
                | op::HOST_READ
                | op::HOST_WRITE
                | op::TILIZE
                | op::UNTILIZE
                | op::FILL
                | op::FILL_HALFWORDS
                | op::LOOP
        )
    {
        return Err(dm::error::DIRECTION);
    }
    if !IS_NC
        && matches!(
            w[0],
            op::WRITE | op::WRITE_L1 | op::WRITE_L1_MCAST | op::CHECK_FLAGS | op::COMPACT
        )
    {
        return Err(dm::error::DIRECTION);
    }
    // B's peer read skips the general decode, as a GDDR read skips `exec` ([`read_l1`]).
    if !IS_NC && w[0] == op::READ_L1 {
        return read_l1(me, &w);
    }
    match Entry::decode(usable, w)? {
        Entry::IndexPick { indices, source, output, bound, first, rows, bytes, columns, tiles } => {
            reader_only()?;
            land();
            publish();
            let since = since_now();
            // Validate every logical index before copying any datum. Padding
            // indices are never read, and an index past the source performs no access.
            for c in 0..columns {
                for r in 0..rows {
                    let at = dm::face_index(r as usize, c as usize) as u64;
                    let index = rd(indices as u64 + dm::TILE_DATA + at * 4);
                    if index >= bound { return Err(dm::error::DOMAIN); }
                }
            }
            let slot = if bytes == 2 { dm::BF16_TILE_SLOT } else { dm::TILE_SLOT };
            for c in 0..columns {
                for r in 0..rows {
                    let dst = dm::face_index(r as usize, c as usize) as u64;
                    let index = rd(indices as u64 + dm::TILE_DATA + dst * 4);
                    if index < first || index - first >= 32 * tiles { continue; }
                    let (t, j) = ((index - first) / 32, (index - first) % 32);
                    let src = dm::face_index(r as usize, j as usize) as u64;
                    let from = source as u64 + t as u64 * slot + dm::TILE_DATA + src * bytes as u64;
                    let to = output as u64 + dm::TILE_DATA + dst * bytes as u64;
                    // SAFETY: decode bounds/alignment cover whole slots (the source's `tiles`
                    // of them); r, c < 32 and the checked tile-relative column < 32 bound both
                    // face indices.
                    unsafe {
                        if bytes == 2 {
                            core::ptr::write_volatile(to as *mut u16, core::ptr::read_volatile(from as *const u16));
                        } else {
                            core::ptr::write_volatile(to as *mut u32, core::ptr::read_volatile(from as *const u32));
                        }
                    }
                }
            }
            publish();
            spent_at(dm::b_totals::What::Loops as usize, since);
        }
        Entry::CopyWords {
            src,
            dst,
            count,
            src_stride,
            dst_stride,
            reps,
            src_rep,
            dst_rep,
            halfwords,
        } => {
            reader_only()?;
            land();
            publish();
            let since = since_now();
            copy_words(
                src, dst, count, src_stride, dst_stride, reps, src_rep, dst_rep, halfwords,
            );
            publish();
            spent(dm::b_totals::What::Copy, since);
            if TOTALS_BUILT {
                totals().sums[dm::b_totals::What::Words as usize] += reps * count;
            }
        }
        Entry::Buffer {
            stream,
            action,
            capacity,
        } => {
            use tt_isa::dataflow::{Action, Endpoint};
            let (endpoint, actor) = if M == dm::Mover::B {
                (Endpoint::Reader, 0)
            } else {
                (Endpoint::Writer, 4)
            };
            if matches!(action, Action::Push | Action::Pop) {
                let since = nc_clock();
                noc::wait(TXN);
                nc_waited(tt_isa::dataflow::NcWait::Drain, since);
                publish();
            }
            let since = nc_clock();
            tt_firmware::dataflow::buffer(stream, action, capacity, endpoint, actor)?;
            if action == Action::Wait {
                nc_waited(tt_isa::dataflow::NcWait::Credits, since);
            }
        }
        Entry::Released { target, which } => {
            reader_only()?;
            let since = since_now();
            tt_firmware::dataflow::released(target, which)?;
            // The slot's next user waits for the compute cores, or for NC.
            let packed = matches!(which, tt_isa::dataflow::Release::Packed);
            spent_at(dm::b_totals::What::Written as usize + packed as usize, since);
        }
        Entry::PairCall {
            reader,
            writer,
            capacity,
        } => {
            reader_only()?;
            let generation_base = unsafe { CALL_BASE };
            pair_call(me, usable, reader, writer, capacity, generation_base)?;
        }
        Entry::Move {
            descriptor,
            transform: transform @ (Transform::Transpose | Transform::BroadcastCol0),
        } => {
            reader_only()?;
            // Everything before it has landed, and the scratch is free.
            land();
            let since = since_now();
            run(
                me,
                Descriptor {
                    l1: M.scratch as u32,
                    ..descriptor
                },
            )?;
            publish();
            if transform == Transform::Transpose {
                transpose_from_scratch(descriptor.l1 as u64);
            } else {
                broadcast_col0_from_scratch(descriptor.l1 as u64);
            }
            // Visible in L1 before anything else reads the slot.
            publish();
            spent_at(dm::b_totals::What::Rearrange as usize, since);
        }
        Entry::Move { descriptor, .. } => issue(me, descriptor)?,
        Entry::L1Write {
            x,
            y,
            to,
            from,
            len,
        } => {
            if !IS_NC {
                return Err(dm::error::DIRECTION);
            }
            let since = nc_clock();
            issue_l1_write(me, (x, y), to, from, len)?;
            nc_waited(tt_isa::dataflow::NcWait::Issue, since);
        }
        Entry::Credit { x, y, addr, value } => credit(me, (x, y), addr, value)?,
        Entry::WaitCredit { addr, target } => {
            let since = nc_clock();
            let began = since_now();
            // B issues its queued prefetch while it waits, as at a barrier (`pump` is nothing on NC).
            tt_firmware::dataflow::credit_with(
                addr as u64,
                target,
                if IS_NC { 4 } else { 0 },
                || pump(PUMP_TURN),
            )?;
            nc_waited(tt_isa::dataflow::NcWait::Credits, since);
            spent_at(dm::b_totals::What::Credits as usize, began);
        }
        Entry::L1Read {
            x,
            y,
            from,
            to,
            len,
        } => {
            reader_only()?;
            read_l1_at(me, (x, y), from, to, len)?;
        }
        Entry::L1Multicast {
            start,
            end,
            to,
            from,
            len,
            run,
        } => {
            if !IS_NC {
                return Err(dm::error::DIRECTION);
            }
            let since = nc_clock();
            multicast_l1(me, start, end, [to, from, len], run)?;
            nc_waited(tt_isa::dataflow::NcWait::Issue, since);
        }
        Entry::Kernel {
            generation,
            programs,
        } => {
            reader_only()?;
            // The operands it computes on must have landed.
            noc::wait(TXN);
            publish();
            kernel(generation, programs)?;
        }
        Entry::Wait { prefetch } => {
            land();
            if prefetch {
                use tt_isa::mailbox::trace as ev;
                let stamped = stamps_waits();
                trace(stamped, ev::ENTRY_BEGIN, dm::trace_mode::PREFETCH_WAIT);
                // The job's kernel waits for these reads now, and no small op is left to make room
                // for: what is left goes out at B's own read cap where that is higher, then at the
                // prefetch's cap again.
                noc::set_cap_in_flight(PREFETCH_TXN, noc::cap(TXN).max(prefetch_cap()));
                let pumped = pump_finish();
                noc::wait(PREFETCH_TXN);
                noc::set_cap(PREFETCH_TXN, prefetch_cap());
                pumped?;
                trace(stamped, ev::ENTRY_END, dm::trace_mode::PREFETCH_WAIT);
            }
            publish();
        }
        Entry::Barrier {
            target,
            x,
            y,
            arrive,
            release,
        } => {
            reader_only()?;
            barrier_mark(w);
            if TOTALS_BUILT {
                totals_row(w);
            }
            // Everything this unit moved before it has landed.
            noc::wait(TXN);
            publish();
            if STAMPS && !IS_NC {
                // Its phases stamped under the release detail, when the entry itself is.
                let word = trace_word();
                // SAFETY: one core, no interrupts.
                unsafe {
                    METER = word & dm::trace_mode::RELEASE != 0
                        && word & dm::trace_mode::MODE != 0
                        && in_window();
                }
            }
            // SAFETY: one core, no interrupts.
            let phase = if SPLIT_BUILT && unsafe { SPLIT } {
                ARRIVE
            } else {
                WHOLE
            };
            barrier(me, target, x, y, arrive, release, phase)?;
            split_barrier_mark(w);
            if TOTALS_BUILT {
                totals_begin();
            }
        }
        Entry::Poke { address, value } => {
            reader_only()?;
            // The roles read the word only once a later `KERNEL` posts their
            // generation.
            wr(address as u64, value);
            publish();
        }
        Entry::SkipIf { at, bound } => {
            reader_only()?;
            // The word landed before its batch's `CB` push, an earlier batch's: nothing to wait for.
            let dead = tt_isa::dataflow::dead(rd(at as u64), bound);
            // SAFETY: one core, no interrupts.
            unsafe { DEAD = dead };
        }
        Entry::CheckFlags { slot, rows, cols } => {
            if !IS_NC { return Err(dm::error::DIRECTION); }
            // The packet's ready credit follows pack retirement. Fence the
            // SFPU-generated status tile before validating it; no tensor
            // arithmetic or host intermediate download is involved.
            publish();
            for r in 0..rows {
                for c in 0..cols {
                    let index = dm::face_index(r as usize, c as usize);
                    if rd(slot as u64 + dm::TILE_DATA + index as u64 * 4) != 1 {
                        return Err(dm::error::DOMAIN);
                    }
                }
            }
        }
        Entry::Compact(c) => {
            if !IS_NC { return Err(dm::error::DIRECTION); }
            // As `CHECK_FLAGS`: the packed flags are visible first, and the slid datums before
            // the writes that follow read them.
            publish();
            c.run(|at| rd(at as u64), |at, v| wr(at as u64, v))?;
            publish();
        }
        // Only as a list of its own, which `run_list_at` runs (B's).
        Entry::Call { .. } => {
            reader_only()?;
            return Err(IS_CALL);
        }
        Entry::Launch {
            generation,
            programs,
        } => {
            reader_only()?;
            // The operands it computes on must have landed, and anything
            // still being written out of the slots it computes into.
            noc::wait(TXN);
            publish();
            launch(generation, programs);
        }
        Entry::KernelWait { generation } => {
            reader_only()?;
            await_roles(generation)?
        }
        Entry::Host {
            write,
            host_lo,
            host_hi,
            l1,
            len,
        } => {
            reader_only()?;
            host_move(me, write, host_lo, host_hi, l1, len)
        }
        Entry::Tilize {
            tilize,
            block,
            stride,
            slot,
            valid,
        } => {
            reader_only()?;
            // The side it reads may still be arriving.
            land();
            publish();
            let since = since_now();
            tile_layout(tilize, block as u64, stride as usize, slot as u64, valid);
            // Visible in L1 before anything else reads it.
            publish();
            spent_at(dm::b_totals::What::Loops as usize, since);
        }
        Entry::Fill { value, param, dst, halfwords } => {
            reader_only()?;
            // The tile it fills may still be arriving.
            land();
            publish();
            let since = since_now();
            fill(value, param, dst as u64, halfwords);
            spent_at(dm::b_totals::What::Loops as usize, since);
        }
    }
    Ok(())
}

/// 16 words from `src` to `dst`: all the loads, then all the stores, so the
/// loads overlap (a call to `memcpy` cost more than the copy).
#[inline(always)]
unsafe fn copy16(src: *const u32, dst: *mut u32) {
    let w: [u32; 16] = [
        core::ptr::read_volatile(src),
        core::ptr::read_volatile(src.add(1)),
        core::ptr::read_volatile(src.add(2)),
        core::ptr::read_volatile(src.add(3)),
        core::ptr::read_volatile(src.add(4)),
        core::ptr::read_volatile(src.add(5)),
        core::ptr::read_volatile(src.add(6)),
        core::ptr::read_volatile(src.add(7)),
        core::ptr::read_volatile(src.add(8)),
        core::ptr::read_volatile(src.add(9)),
        core::ptr::read_volatile(src.add(10)),
        core::ptr::read_volatile(src.add(11)),
        core::ptr::read_volatile(src.add(12)),
        core::ptr::read_volatile(src.add(13)),
        core::ptr::read_volatile(src.add(14)),
        core::ptr::read_volatile(src.add(15)),
    ];
    for (i, v) in w.into_iter().enumerate() {
        core::ptr::write_volatile(dst.add(i), v);
    }
}

/// `dm::op::TILIZE` (`tilize`) or `UNTILIZE`: datum `(r, c)` of the
/// row-major block at `block` (rows `stride` bytes apart) and its place in the
/// tile's faces at `slot`, for the valid rows and columns; a tilize zeroes
/// the rest of the tile, an untilize leaves the rest of the block alone.
#[cold]
#[inline(never)]
fn tile_layout(tilize: bool, block: u64, stride: usize, slot: u64, valid: u32) {
    let rows = dm::fill::extent(valid & 0xff) as usize;
    let cols = dm::fill::extent(valid >> 8) as usize;
    let tile = slot as *mut u32;
    for face in 0..4usize {
        let (fr, fc) = (face / 2, face % 2);
        let n = cols.saturating_sub(16 * fc).min(16);
        for r in 0..16usize {
            let row = 16 * fr + r;
            let rm = (block as usize + row * stride + 64 * fc) as *mut u32;
            let at = face * 256 + r * 16;
            // SAFETY: the block and the slot are inside L1 (`Entry::decode`),
            // and every index stays inside one block row's 32 datums or the
            // tile's 1024. Plain accesses: the moves that filled the source
            // were fenced before this, and the caller fences these stores.
            unsafe {
                let live = if row < rows { n } else { 0 };
                let t = tile.add(at);
                match (tilize, live) {
                    // A whole face row, the common case: 16 words, unrolled.
                    (true, 16) => copy16(rm, t),
                    (false, 16) => copy16(t, rm),
                    (true, _) => {
                        for c in 0..live {
                            *t.add(c) = *rm.add(c);
                        }
                        for c in live..16 {
                            *t.add(c) = 0;
                        }
                    }
                    (false, _) => {
                        for c in 0..live {
                            *rm.add(c) = *t.add(c);
                        }
                    }
                }
            }
        }
    }
}

/// `dm::op::HOST_READ` / `HOST_WRITE`: the move's requests to the PCIe tile,
/// in flight like any other move's.
#[cold]
#[inline(never)]
fn host_move(me: (u8, u8), write: bool, host_lo: u32, host_hi: u32, l1: u32, len: u32) {
    let mv = tt_isa::noc::niu::HostMove {
        host_lo,
        host_hi,
        l1,
        len,
        write,
        me,
        txn: TXN,
    };
    for r in mv.words() {
        noc::issue_host(r, TXN);
    }
}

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

/// What [`exec`] returns for a valid `CALL`, which only [`run_list_at`] runs:
/// no `dm::error` code.
const IS_CALL: u32 = u32::MAX;

static mut CALL_BASE: u32 = 0;
static mut PAIR_ACTIVE: bool = false;
/// B: an `op::SKIP_IF` read dead, and the batch's data entries are stepped over until its `CB`
/// ([`run_entries_based`]). Cleared at a pair's and a list's start.
#[link_section = ".local"]
static mut DEAD: bool = false;
#[link_section = ".local"]
static mut TRACE_DEPTH: u32 = 0;
// These four are in local data RAM: not in L1, where the profile image has few bytes left, and
// written at start (`run`), as nothing initialises local data RAM.
/// `BARRIER` entries the outermost traced list has run (`dm::TRACE_WINDOW`), and that list's window.
#[link_section = ".local"]
static mut TRACE_BARRIERS: u32 = 0;
#[link_section = ".local"]
static mut TRACE_WINDOW: (u32, u32) = (0, 0);
/// A replay ([`call`]) is running: its chunks are lists of one stamped scope, not each its own.
#[link_section = ".local"]
static mut IN_CALL: bool = false;

/// Whether stamps now fall inside the scope's window (`dm::TRACE_WINDOW`): every stamp the mover
/// makes inside a scope (entries, a launch's `KICK`, a wait's `ROLES_DONE`, `THROTTLE`) obeys it, or a
/// long replay's launches alone would outrun the buffer.
/// Whether B stamps a trace's fetches, its waits for its writer and its prefetch waits
/// (`dm::trace_mode::FETCH`, `WRITER_WAIT`, `PREFETCH_WAIT`): in `OPS` mode only, within the
/// window. `FULL` stamps the `PAIR` entry a wait would sit inside, and its readers take no
/// entry inside another. NC never does: its stamps would interleave with B's in the tile's one
/// stream.
fn stamps_waits() -> bool {
    !IS_NC && trace_mode() == dm::trace_mode::OPS && in_window()
}

fn in_window() -> bool {
    let (lo, hi) = unsafe { TRACE_WINDOW };
    let b = unsafe { TRACE_BARRIERS };
    hi == 0 || (lo <= b && b < hi) && !window_bare(lo, b)
}

/// Start a stamped scope (an outermost list, or a whole replay): its window read, its barriers
/// counted from zero.
fn begin_trace_scope() {
    let w = rd(M.at(dm::TRACE_WINDOW));
    unsafe {
        TRACE_BARRIERS = 0;
        TRACE_WINDOW = take_window(w);
    }
    if TOTALS_BUILT {
        totals_begin();
    }
}

fn begin_pair() -> Result<u32, u32> {
    if unsafe { PAIR_ACTIVE }
        || rd(dm::Mover::NC.mailbox + offset::STATUS) != status::RUNNING
        || rd(dm::Mover::NC.at(dm::SEQ)) != rd(dm::Mover::NC.at(dm::DONE))
        || rd(dm::Mover::NC.at(dm::QUEUE_HEAD)) != rd(dm::Mover::NC.at(dm::QUEUE_DONE))
    {
        return Err(dm::error::PEER);
    }
    unsafe {
        PAIR_ACTIVE = true;
        DEAD = false;
    }
    if STAMPS {
        arm_nc_log();
    }
    tt_firmware::dataflow::initialize();
    Ok(rd(dm::Mover::NC.at(dm::DONE)).wrapping_add(1).max(1))
}

/// [`finish_pair`] of a pair that failed before NC was told of it ([`settle`]): its roles are
/// aborted, and nothing of NC's is waited for.
#[cold]
#[inline(never)]
fn never_told(result: Result<(), u32>) -> Result<(), u32> {
    if let Err(code) = result {
        tt_firmware::dataflow::abort_with(code);
    }
    *pending_slot() = None;
    // SAFETY: one core, no interrupts.
    unsafe {
        NC_SEQ = 0;
        PAIR_ACTIVE = false;
    }
    result
}

#[inline(never)]
fn finish_pair(me: (u8, u8), sequence: u32, result: Result<(), u32>) -> Result<(), u32> {
    use tt_isa::mailbox::trace as ev;
    // A pair started under a barrier still pending: B waits for it now, which tells NC. One that
    // failed before NC was told has nothing of NC's to wait for.
    let result = if SPLIT_BUILT {
        result.and_then(|()| settle(me))
    } else {
        result
    };
    // SAFETY: one core, no interrupts.
    if SPLIT_BUILT && unsafe { NC_SEQ } != 0 {
        return never_told(result);
    }
    let mut poll = tt_firmware::dataflow::Poll::new();
    let stamped = stamps_waits();
    trace(stamped, ev::ENTRY_BEGIN, dm::trace_mode::WRITER_WAIT);
    let result = result.and_then(|()| loop {
        poll.tick()?;
        pump(PUMP_TURN);
        if rd(dm::Mover::NC.at(dm::DONE)) == sequence {
            let error = rd(dm::Mover::NC.at(dm::ERROR));
            return if error == 0 { Ok(()) } else { Err(error) };
        }
    });
    if result.is_ok() {
        trace(stamped, ev::ENTRY_END, dm::trace_mode::WRITER_WAIT);
    }
    if let Err(code) = result {
        tt_firmware::dataflow::abort_with(code);
        // NC reads this packet's writer entries out of B's ring and may still
        // be writing GDDR: B's slot is not reported done under it. NC stops at
        // its next credit wait, which sees the abort. Bounded (about 60 ms),
        // since NC may be what hung; the host resets the tile after any
        // failed region either way.
        let mut spins = 0u32;
        while rd(dm::Mover::NC.at(dm::DONE)) != sequence && spins < 1 << 22 {
            publish();
            spins += 1;
        }
    }
    unsafe {
        PAIR_ACTIVE = false;
    }
    result
}

#[cold]
fn pair_shared(
    me: (u8, u8),
    usable: u32,
    reader: u64,
    reader_count: u32,
    writer_count: u32,
) -> Result<(), u32> {
    let sequence = begin_pair()?;
    let peer = dm::Mover::NC;
    wr(peer.at(dm::OP), op::SHARED);
    wr(
        peer.at(dm::L1_ADDR),
        (reader + reader_count as u64 * dm::ENTRY_BYTES) as u32,
    );
    wr(peer.at(dm::LEN), writer_count);
    publish();
    wr(peer.at(dm::SEQ), sequence);
    publish();
    let result = run_entries(me, usable, reader, reader_count);
    finish_pair(me, sequence, result)
}

#[cold]
fn pair_call(
    me: (u8, u8),
    usable: u32,
    reader: [u32; 3],
    writer: [u32; 3],
    _capacity: u16,
    generation_base: u32,
) -> Result<(), u32> {
    use tt_isa::mailbox::trace as ev;
    // The pair's start, stamped as `PAIR_START`; a start that fails leaves its stamp open, which
    // the host drops with the op. Without `STAMPS` nothing is read for it.
    let stamped = STAMPS && stamps_waits();
    trace(stamped, ev::ENTRY_BEGIN, dm::trace_mode::PAIR_START);
    let sequence = begin_pair()?;
    let peer = dm::Mover::NC;
    wr(peer.at(dm::OP), op::CALL);
    wr(peer.at(dm::CHANNEL), writer[0]);
    wr(peer.at(dm::DRAM_OFFSET), writer[1]);
    wr(peer.at(dm::LEN), writer[2]);
    publish();
    if is_pending() {
        // Under a pending barrier NC starts only once B has waited ([`settle`]): its writes
        // reach what other units may still use.
        // SAFETY: one core, no interrupts.
        unsafe { NC_SEQ = sequence };
    } else {
        wr(peer.at(dm::SEQ), sequence);
        publish();
    }
    trace(stamped, ev::ENTRY_END, dm::trace_mode::PAIR_START);
    let result = call(
        me,
        usable,
        reader[0],
        reader[1],
        reader[2],
        generation_base,
        0,
    );
    // The next pair's first reader chunk, read while B waits for this one's writer.
    if result.is_ok() {
        let stamped = STAMPS && stamps_waits();
        trace(stamped, ev::ENTRY_BEGIN, dm::trace_mode::READ_AHEAD);
        fetch_ahead(me, usable, Some(reader[1]));
        trace(stamped, ev::ENTRY_END, dm::trace_mode::READ_AHEAD);
    }
    finish_pair(me, sequence, result)
}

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
    let credits = word & dm::trace_mode::CREDITS != 0;
    let traced = mode != 0;
    // Records' own time in B's sums (`dm::b_totals::of_entry`), with the sums asked for; every
    // entry's with `ENTRIES` too, from before it is read out of the list.
    let metered = TOTALS_BUILT && word & dm::trace_mode::TOTALS != 0;
    let every = metered && word & dm::trace_mode::ENTRIES != 0;
    let logged = nc_log_armed();
    if logged {
        nc_log_begin();
    }
    // A replay's chunks are not outermost: the replay is ([`call`]).
    let outer = traced && unsafe { TRACE_DEPTH == 0 && !IN_CALL };
    if outer {
        begin_trace_scope();
    }
    if traced {
        unsafe {
            TRACE_DEPTH += 1;
        }
    }
    trace(outer, ev::LIST_BEGIN, count);
    if outer {
        read_mark(true);
    }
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
            let n = record::len(head[0]) as u32;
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
                    me, usable, base32, i, count, bases, mode, credits, traced, metered, every,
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
            // `trace_mode::LISTS` leaves the reads out, so they keep the untraced paths;
            // `trace_mode::OPS` stamps only what bounds an op's phases; a window
            // (`dm::TRACE_WINDOW`) only the ops within it.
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
            let entry_traced = traced
                && head[0] != op::PAIR_CALL
                && !(mode == dm::trace_mode::LISTS && head[0] == op::READ)
                && (mode != dm::trace_mode::OPS || dm::trace_mode::ops_stamped_with(head[0], credits))
                && (in_window() || head[0] == op::BARRIER && barrier_window());
            trace(entry_traced, ev::ENTRY_BEGIN, dm::entry_detail(&head));
            if IS_NC && !(head[0] == op::WRITE_L1_MCAST && head[6] == dm::MCAST_RUN_ACKS) {
                if logged && mcast_run().acks != 0 {
                    nc_log(dm::nc_log::tag(dm::nc_log::SETTLE, 0));
                }
                settle_multicasts()?;
            }
            if logged {
                nc_log(dm::nc_log::tag_for(&head));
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
            trace(entry_traced, ev::ENTRY_END, dm::entry_detail(&head));
            if metered && !entry_traced && (every || n > 1) {
                entry_spent(head[0], begun);
            }
            if traced && head[0] == op::BARRIER {
                // An arrival is one of the trace's barriers; a wait stands for those the unit
                // sat out (`dm::BARRIER_STANDS_FOR`), so the window counts ops on every unit.
                let n = if head[4] == 1 {
                    head[dm::BARRIER_STANDS_FOR]
                } else {
                    1
                };
                unsafe {
                    TRACE_BARRIERS += n;
                }
            }
            i += n;
        }
        if logged && mcast_run().acks != 0 {
            nc_log(dm::nc_log::tag(dm::nc_log::SETTLE, 0));
        }
        settle_multicasts()?;
        noc::wait(TXN);
        if logged {
            nc_log(dm::nc_log::tag(dm::nc_log::END, 0));
        }
        Ok(())
    })();
    if traced {
        unsafe {
            TRACE_DEPTH -= 1;
        }
    }
    // A stamped list's last barrier waited for inside its scope.
    let result = if outer {
        settle_end(me, result)
    } else {
        result
    };
    if result.is_ok() {
        trace(outer, ev::LIST_END, count);
    }
    result
}

/// One entry of an expanded record: a plain read or write straight to the
/// issue, decoded as a descriptor (`Descriptor::decode`, every refusal
/// `exec` would make), without the general entry path; anything else
/// through [`exec`]. Beside [`issue`] in `.text.hot`: a record's tiles run
/// through here, and the general path was a third of a gathered tile's cost
/// (checklist 9.14).
#[link_section = ".text.hot"]
#[inline(never)]
fn record_entry(me: (u8, u8), usable: u32, e: [u32; 8]) -> Result<(), u32> {
    if !IS_NC {
        return if e[0] == op::READ {
            read_general(me, usable, &e, read_txn(), noc::read_fast())
        } else {
            exec(me, usable, e)
        };
    }
    if e[0] == op::READ || e[0] == op::WRITE {
        issue(
            me,
            Descriptor::decode(usable, e[0], e[1], e[2], e[3], e[4], e[5])?,
        )
    } else {
        exec(me, usable, e)
    }
}

/// The `n`-entry op record at `at`, expanded ([`record::expand`]). Out of the
/// list loop, as the rest of the cold paths are, so the loop and [`exec`]'s
/// move path sit together in `.text.hot` (`sections.x`).
#[inline(never)]
fn run_record(me: (u8, u8), usable: u32, at: u64, n: usize) -> Result<(), u32> {
    let mut rec = [[0u32; 8]; 7];
    for (k, e) in rec[..n].iter_mut().enumerate() {
        *e = entry_at(at + k as u64 * dm::ENTRY_BYTES);
    }
    if rec[0][0] == record::POKE_RUN {
        return poke_run(&rec[..n]);
    }
    // Each mover expands its own direction's records, so the other's code is
    // not in its image.
    if IS_NC {
        if rec[0][0] == record::SCATTER_ROWS {
            // Its indices were read into L1 by B before the credit this list
            // waited on: make them visible to this core (as `CHECK_FLAGS`).
            publish();
        }
        record::expand_writes(&rec[..n], |at| rd(at.into()), |e| record_entry(me, usable, e))
    } else {
        let mut n = n;
        if matches!(rec[0][0], record::SELECT_ROWS | record::GATHER_INDEXED) {
            // Its indices were read into L1 by entries before it: they have
            // landed, and are visible to this core, before the first is read
            // (as `INDEX_PICK`'s).
            land();
            publish();
        }
        if rec[0][0] == record::GATHER_INDEXED {
            // The `GATHER` its index makes, in place: expanded as any other.
            let g = record::indexed_gather(&rec[..n], &mut |at| rd(at.into()))?;
            rec[..5].copy_from_slice(&g);
            n = 5;
        }
        let prefetch = rec[0][0] == record::GATHER && rec[0][1] & record::GATHER_PREFETCH != 0;
        if prefetch {
            // `B` alone: queued for the waits ahead, one prefetch at a time.
            if let Some(c) = record::PrefetchCursor::new(&rec[..n])? {
                pump_finish()?;
                read_mark(in_window());
                *pump_slot() = Some(c);
                // SAFETY: as `pump_slot`.
                unsafe { PUMP_AT = (me, usable) };
                pump(dm::TILE_IN_FLIGHT_CAP);
                return Ok(());
            }
            set_read_txn(PREFETCH_TXN);
        }
        // A weight stream's reads at the stream cap, B's own cap again after (requests may be in
        // flight either way: the room is counted again).
        let stream = rec[0][0] == record::GATHER && rec[0][1] & record::GATHER_STREAM != 0;
        let own = noc::cap(TXN);
        if stream {
            noc::set_cap_in_flight(
                TXN,
                dm::stream_cap(
                    rd(M.at(dm::STREAM_CAP)),
                    record::gather_b_packed(rec[0][1]),
                ),
            );
        }
        // A plain read of one request (each of a gather's tiles) goes from its entry straight to
        // the NoC (`dm::ReadPlan`, the general path's checks and request); the rest as entries.
        // On the fast read path a run of them is one `noc::ReadBatch` (the in-flight room and the
        // initiator's key held for the run, one fence at its end), ended before any other entry.
        let mut sink = PlannedReads {
            me,
            usable,
            txn: read_txn(),
            plan: dm::ReadPlan::new(usable, me, read_txn()),
            table: read_table(usable),
            batch: None,
            #[cfg(feature = "profile")]
            probe: if GATHER_PROBE { dm::probe_gather::modes(rd(M.at(dm::PROBE_GATHER))) } else { 0 },
        };
        let result = record::expand_reads_into(&rec[..n], |at| rd(at.into()), &mut sink);
        sink.end();
        if stream {
            noc::set_cap_in_flight(TXN, own);
        }
        if prefetch {
            set_read_txn(TXN);
        }
        result
    }
}

/// [`record::POKE_RUN`]: a run of consecutive role-mailbox words, written with one
/// fence for the run instead of [`dm::op::POKE`]'s one for each. What the record
/// expands to (`record::expand_reads`, which the host checks the list with) is exactly
/// these stores in this order; the loop is here so a descriptor costs a record rather
/// than seventeen entries.
///
/// The roles read these words only once a later `KERNEL` or `LAUNCH` posts their
/// generation, so one fence after the run is what orders them, as `op::POKE`'s is.
#[inline(never)]
fn poke_run(rec: &[[u32; 8]]) -> Result<(), u32> {
    reader_only()?;
    let count = rec[0][2];
    if count == 0 || count as usize > record::POKE_RUN_MAX {
        return Err(dm::error::RANGE);
    }
    // A value past the run would be a word the host's expansion never writes.
    let mut k = count as usize;
    while k < record::POKE_RUN_MAX {
        if record::poke_run_word(rec, k) != 0 {
            return Err(dm::error::OP);
        }
        k += 1;
    }
    let first = rec[0][1];
    // The run is at most 48 bytes and the mailboxes are 0x4000 apart, so first and
    // last inside a mailbox puts every word of it in that one.
    let last = match first.checked_add(4 * (count - 1)) {
        Some(last) => last,
        None => return Err(dm::error::RANGE),
    };
    if !dm::is_role_mailbox_word(first) || !dm::is_role_mailbox_word(last) {
        return Err(dm::error::OP);
    }
    for k in 0..count {
        wr((first + 4 * k) as u64, record::poke_run_word(rec, k as usize));
    }
    publish();
    Ok(())
}

/// [`dm::op::CALL`]: a trace's entries from GDDR, a chunk at a time into
/// `M.trace_chunk`, each chunk run by the list's own loop ([`run_entries`])
/// once it has landed. What a replay supplies is patched into the chunk first:
/// a top-level `KERNEL`'s generation plus `generation_base`, a `BARRIER`'s
/// target plus `barrier_base`. A `CALL` in a trace is refused, as is a record
/// the capture let cross a chunk.
#[cold]
#[inline(never)]
fn call(
    me: (u8, u8),
    usable: u32,
    channel: u32,
    offset: u32,
    count: u32,
    generation_base: u32,
    barrier_base: u32,
) -> Result<(), u32> {
    use tt_isa::mailbox::trace as ev;
    // The outermost call is one stamped scope, its own list begin and end around all its chunks
    // (a `PAIR_CALL`'s reader section runs as a call inside it).
    let scope = trace_mode() != 0 && unsafe { !IN_CALL && TRACE_DEPTH == 0 };
    if scope {
        begin_trace_scope();
        trace(true, ev::LIST_BEGIN, count);
        unsafe {
            IN_CALL = true;
        }
    }
    let result = call_chunks(me, usable, channel, offset, count, generation_base, barrier_base);
    // The replay's last barrier waited for inside its stamped scope.
    let result = if scope {
        settle_end(me, result)
    } else {
        result
    };
    if scope {
        unsafe {
            IN_CALL = false;
        }
        if result.is_ok() {
            trace(true, ev::LIST_END, count);
        }
    }
    result
}

/// [`call`]'s chunks, in order.
fn call_chunks(
    me: (u8, u8),
    usable: u32,
    channel: u32,
    offset: u32,
    count: u32,
    generation_base: u32,
    barrier_base: u32,
) -> Result<(), u32> {
    let mut done = 0u32;
    let chunk = if M == dm::Mover::B && !unsafe { PAIR_ACTIVE } {
        tt_isa::dataflow::OUTER_CHUNK
    } else {
        M.trace_chunk
    };
    while done < count {
        use tt_isa::mailbox::trace as ev;
        let n = (count - done).min(dm::TRACE_CHUNK_ENTRIES);
        let stamped = stamps_waits();
        trace(stamped, ev::ENTRY_BEGIN, dm::trace_mode::FETCH);
        let since = nc_clock();
        // A pair's first reader chunk may have been read ahead ([`fetch_ahead`]): then only its
        // wait is left, and the `FETCH` stamp is that wait.
        let ahead = !IS_NC
            && done == 0
            && unsafe { PAIR_ACTIVE }
            && take_ahead([channel, offset, n]);
        let chunk = if ahead {
            tt_isa::dataflow::AHEAD_CHUNK
        } else {
            chunk
        };
        // Under a pending barrier: the coordinator releases it before a fetch from GDDR, so its
        // release waits for no round trip.
        if is_pending() {
            before_fetch(me, ahead)?;
        }
        if !ahead {
            let read = [
                op::READ,
                channel,
                0,
                offset + done * dm::ENTRY_BYTES as u32,
                chunk as u32,
                n * dm::ENTRY_BYTES as u32,
                0,
                0,
            ];
            if IS_NC {
                let descriptor = Descriptor::decode(
                    usable, read[0], read[1], read[2], read[3], read[4], read[5],
                )?;
                issue_via::<true>(
                    noc::me(Niu::Noc1),
                    descriptor,
                    descriptor.range.channel().port_for(Niu::Noc1, 0),
                )?;
            } else {
                exec(me, usable, read)?;
            }
            noc::wait(TXN);
        }
        nc_waited(tt_isa::dataflow::NcWait::Fetch, since);
        trace(stamped, ev::ENTRY_END, dm::trace_mode::FETCH);
        // The chunk is in L1, written by the NoC past the L0 cache. Its relative generations and
        // barrier targets are not rewritten here: [`run_entries_based`] adds the bases to each
        // top-level entry as it runs it.
        publish();
        if is_pending() {
            poll_release(me)?;
        }
        // An outer chunk: its first pair's first reader chunk read ahead now.
        let outer = !IS_NC && !unsafe { PAIR_ACTIVE };
        if outer {
            unsafe {
                OUTER = Some((chunk, n));
                SCANNED = 0;
            }
            trace(stamped, ev::ENTRY_BEGIN, dm::trace_mode::READ_AHEAD);
            fetch_ahead(me, usable, None);
            trace(stamped, ev::ENTRY_END, dm::trace_mode::READ_AHEAD);
        }
        let previous = unsafe { CALL_BASE };
        unsafe {
            CALL_BASE = generation_base;
        }
        let result = run_entries_based(me, usable, chunk, n, [generation_base, barrier_base]);
        if outer {
            unsafe { OUTER = None };
        }
        unsafe {
            CALL_BASE = previous;
        }
        result?;
        done += n;
        wr(M.at(dm::TRACE_PROGRESS), rd(M.at(dm::TRACE_PROGRESS)).wrapping_add(1));
    }
    Ok(())
}

#[no_mangle]
pub extern "Rust" fn firmware_main() -> ! {
    // Gathering off, as on every role (`tt_firmware::disable_gathering`).
    tt_firmware::disable_gathering();
    // What this image was built to do, before the host's first list.
    wr(M.at(dm::CAPS), CAPS);
    let me = (rd(M.at(dm::MY_X)) as u8, rd(M.at(dm::MY_Y)) as u8);
    // Local data RAM is not zeroed on the simulator (divergence row 25).
    *launched() = 0;
    *last_release() = (0, 0);
    if IS_NC {
        *writes() = Writes {
            niu: Niu::Noc0,
            alternate: false,
            me1: noc::me(Niu::Noc1),
        };
    }
    let usable = rd(M.at(dm::USABLE));
    let mut beat: u32 = 0;
    noc::set_clock(wall_clock);
    // Nothing is in flight yet: the prefetch ID's cap, once (`set_cap` resets its room).
    noc::set_cap(PREFETCH_TXN, dm::TILE_IN_FLIGHT_CAP);
    noc::set_cap(FETCH_TXN, dm::TILE_IN_FLIGHT_CAP);
    // SAFETY: as `pump_slot`.
    unsafe {
        AHEAD = None;
        OUTER = None;
        METER = false;
    }
    if SPLIT_BUILT {
        // SAFETY: as above.
        unsafe {
            SPLIT = false;
            PENDING = None;
            NC_SEQ = 0;
        }
    }
    set_read_txn(TXN);
    // SAFETY: as `pump_slot`; before the first list.
    unsafe { READ_TABLE = dm::ReadTable::new(usable) };
    empty_pump_slot();
    // SAFETY: as `pump_slot`.
    unsafe {
        PUMP_ERROR = 0;
        READ_MARKED = noc::read_bytes();
    }
    if STAMPS {
        // SAFETY: as `pump_slot`; before the first list.
        unsafe {
            TRACE_DEPTH = 0;
            TRACE_BARRIERS = 0;
            TRACE_WINDOW = (0, 0);
            IN_CALL = false;
        }
    }
    let mut stalls = noc::stalls();
    loop {
        beat = beat.wrapping_add(1);
        wr(mailbox_word(offset::HEARTBEAT), beat);
        // The host's descriptor arrives over the NoC, which does not invalidate
        // the L0 data cache (MemoryOrdering.md:59): every poll through a fence.
        publish();
        // Compared against DONE in L1 rather than a local copy, so the whole
        // of the mover's state is the mailbox, which the host can read and reset.
        // The queue first: lists the host enqueued, in order, until one
        // fails (which stops the queue until the host restarts the mover).
        let done = rd(M.at(dm::QUEUE_DONE));
        if done != rd(M.at(dm::QUEUE_HEAD)) && rd(M.at(dm::QUEUE_ERROR)) == dm::error::NONE {
            list_settings();
            let slot = rd(M.at(dm::QUEUE_SLOTS) + (done % dm::QUEUE_LEN) as u64 * 4);
            let result = settle_end(me, run_list_at(me, usable, slot & 0xffff, slot >> 16));
            // A list is done when everything it read has landed, prefetches too.
            let pumped = finish_prefetch();
            let result = result.and(pumped);
            publish_stalls(&mut stalls, trace_mode() != 0 && in_window());
            // Everything the list moved has landed before it is reported.
            publish();
            match result {
                Ok(()) => wr(M.at(dm::QUEUE_DONE), done.wrapping_add(1)),
                Err(code) => {
                    wr(M.at(dm::QUEUE_ERROR_AT), done.wrapping_add(1));
                    wr(M.at(dm::QUEUE_ERROR), code);
                }
            }
            publish();
            continue;
        }
        let seq = rd(M.at(dm::SEQ));
        if seq == 0 || seq == rd(M.at(dm::DONE)) {
            continue;
        }
        list_settings();
        let result = if nc_shared_taken() {
            let address = rd(M.at(dm::L1_ADDR)) as u64;
            let count = rd(M.at(dm::LEN));
            if count == 0
                || count > dm::LIST_MAX
                || address % dm::ENTRY_BYTES != 0
                || address < dm::LIST
                || address + count as u64 * dm::ENTRY_BYTES
                    > dm::LIST + dm::LIST_MAX as u64 * dm::ENTRY_BYTES
            {
                Err(dm::error::RANGE)
            } else {
                run_entries(me, usable, address, count)
            }
        } else if rd(M.at(dm::OP)) == op::CALL && M == dm::Mover::NC {
            let since = nc_take_pair();
            let r = call(
                me,
                usable,
                rd(M.at(dm::CHANNEL)),
                rd(M.at(dm::DRAM_OFFSET)),
                rd(M.at(dm::LEN)),
                0,
                0,
            );
            nc_waited(tt_isa::dataflow::NcWait::Call, since);
            r
        } else if rd(M.at(dm::OP)) == op::LIST {
            run_list(me, usable, rd(M.at(dm::LEN)))
        } else {
            Descriptor::decode(
                usable,
                rd(M.at(dm::OP)),
                rd(M.at(dm::CHANNEL)),
                rd(M.at(dm::PORT)),
                rd(M.at(dm::DRAM_OFFSET)),
                rd(M.at(dm::L1_ADDR)),
                rd(M.at(dm::LEN)),
            )
            .and_then(|d| run(me, d))
        };
        let result = settle_end(me, result);
        let pumped = finish_prefetch();
        let result = result.and(pumped);
        publish_stalls(&mut stalls, trace_mode() != 0 && in_window());
        if let Err(code) = result {
            if matches!(rd(M.at(dm::OP)), op::SHARED | op::CALL) {
                tt_firmware::dataflow::abort_with(code);
            }
        }
        wr(M.at(dm::ERROR), result.err().unwrap_or(dm::error::NONE));
        // The data is in L1 (a read) or acknowledged by the DRAM tile (a write,
        // response-marked) before DONE is published.
        nc_pair_done();
        wr(M.at(dm::DONE), seq);
        publish();
    }
}

/// Whether the wait [`settle`] makes for the pending barrier is stamped: as its barrier entry
/// was, in `OPS` mode inside the window. In local data RAM, set at each barrier.
#[link_section = ".local"]
static mut SPLIT_WAIT_STAMPED: bool = false;

/// After a barrier's arrival: [`barrier_mark`], and whether its deferred wait will be stamped.
#[inline(always)]
fn split_barrier_mark(head: [u32; 8]) {
    barrier_mark(head);
    if STAMPS && SPLIT_BUILT {
        // SAFETY: one core, no interrupts.
        unsafe { SPLIT_WAIT_STAMPED = stamps_barriers() };
    }
}

/// Stamp the start (`begin`) or end of [`settle`]'s wait (`dm::SPLIT_WAIT`), if its barrier was
/// stamped. Nothing in an image without stamps.
#[inline(always)]
fn split_wait_mark(begin: bool) {
    use tt_isa::mailbox::trace as ev;
    // SAFETY: one core, no interrupts.
    if STAMPS && SPLIT_BUILT && unsafe { SPLIT_WAIT_STAMPED } {
        let event = if begin { ev::ENTRY_BEGIN } else { ev::ENTRY_END };
        trace(true, event, dm::SPLIT_WAIT);
    }
}

/// [`settle`]'s wait done: its end's clock kept for the row ([`dm::b_totals::WAITED`]), then its
/// end stamped, and its result passed on. The sums go on: what of the next op B ran under the
/// barrier stays in its row. The clock is read before the stamp, as the wait's begin is
/// ([`split_wait_begin`]), so the host finds each from its stamp (`waits::Clocks`).
#[inline(always)]
fn split_wait_end(result: Result<(), u32>) -> Result<(), u32> {
    if TOTALS_BUILT && result.is_ok() {
        split_clocks()[1] = wall_clock();
    }
    split_wait_mark(false);
    result
}

/// [`settle`]'s wait begins: its clock kept for the row ([`dm::b_totals::WAITED`]), then stamped.
#[inline(always)]
fn split_wait_begin() {
    if TOTALS_BUILT {
        split_clocks()[0] = wall_clock();
    }
    split_wait_mark(true);
}

/// The clocks of B's deferred wait in the row being summed ([`dm::b_totals::WAITED`]); 0 where it
/// made none. In local data RAM; only a `profile` image keeps them.
#[link_section = ".local"]
static mut SPLIT_CLOCKS: [u32; 2] = [0; 2];

fn split_clocks() -> &'static mut [u32; 2] {
    // SAFETY: one core, no interrupts; every reference is dropped before the next is made.
    unsafe { &mut *core::ptr::addr_of_mut!(SPLIT_CLOCKS) }
}

/// [`totals_begin`]'s restart of what the sums do not hold: the command register's waits, and the
/// deferred wait's clocks.
#[cfg(feature = "profile")]
#[inline(always)]
fn totals_restart() {
    *noc::register(TXN) = 0;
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

/// The window's flags (`dm::TRACE_WINDOW_LEAD_BARE`, `dm::TRACE_WINDOW_BARE`), read with it. In
/// local data RAM; only a `profile` image keeps them.
#[link_section = ".local"]
static mut TRACE_BARE: u32 = 0;

/// A window word's `(lo, hi)`, its flags kept for [`window_bare`] (a `profile` image's). Without
/// stamps the word is read as it always was.
#[inline(always)]
fn take_window(w: u32) -> (u32, u32) {
    if !STAMPS {
        return (w & 0xFFFF, w >> 16);
    }
    let (lo, hi, flags) = dm::trace_window(w);
    if IS_NC {
        // NC stamps nothing of an op B times whole, as `in_window` with [`window_bare`] says on B:
        // the window narrowed once here, not tested at each of NC's stamps (its slot has no room
        // for that). A flagged window is a replay's, so `hi > lo` and never 0.
        return match flags {
            0 => (lo, hi),
            f if f & dm::TRACE_WINDOW_BARE != 0 => (hi, hi),
            _ => (lo + 1, hi),
        };
    }
    // SAFETY: one core, no interrupts.
    unsafe { TRACE_BARE = flags };
    (lo, hi)
}

/// Whether op `b` of the window starting at `lo` stamps its barriers alone: every op of a bare
/// window, or the first op of one whose lead is bare. Never without stamps; never on NC, whose
/// window [`take_window`] narrows instead.
#[inline(always)]
fn window_bare(lo: u32, b: u32) -> bool {
    if !STAMPS || IS_NC {
        return false;
    }
    // SAFETY: one core, no interrupts.
    let flags = unsafe { TRACE_BARE };
    flags & dm::TRACE_WINDOW_BARE != 0 || flags & dm::TRACE_WINDOW_LEAD_BARE != 0 && b == lo
}

/// Whether stamps now fall inside the window, bare or not: a `BARRIER` entry is stamped then, so
/// an op whose entries are left out is still timed by its barriers ([`window_bare`]).
#[inline(always)]
fn barrier_window() -> bool {
    let (lo, hi) = unsafe { TRACE_WINDOW };
    let b = unsafe { TRACE_BARRIERS };
    hi == 0 || (lo <= b && b < hi)
}

/// Whether B's deferred wait for the barrier just arrived at is stamped: as the barrier's entry
/// is, in `OPS` mode within the window, bare or not ([`stamps_waits`] for the others).
#[inline(always)]
fn stamps_barriers() -> bool {
    !IS_NC && trace_mode() == dm::trace_mode::OPS && barrier_window()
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
    let write_at = |j: u32| c::WRITES + 8 * j as u64;
    let mut refused = if n == 0 || n > c::MAX_READS || m > c::MAX_WRITES {
        c::BAD_COUNTS
    } else {
        0
    };
    let mut i = 0;
    while refused == 0 && i < n {
        let r = rd(c::READS + 4 * i as u64);
        if let Some(slot) = t.2.get_mut(i as usize) {
            *slot = r;
        }
        if !c::readable(r) {
            refused = 1 + i;
        }
        i += 1;
    }
    let mut j = 0;
    while refused == 0 && j < m {
        if !nc_writable(rd(write_at(j))) {
            refused = 1 + n + j;
        }
        j += 1;
    }
    let mut j = 0;
    while refused == 0 && j < m {
        let a = rd(write_at(j));
        if !nc_writable(a) {
            refused = 1 + n + j;
            break;
        }
        wr(u64::from(a), rd(write_at(j) + 4));
        j += 1;
    }
    let n = if refused == 0 { n } else { 0 };
    *t = (generation, n, t.2, false);
    wr(c::REFUSED, refused);
    wr(c::LOADED, generation);
    n
}

/// [`dm::nc_counters::writable`], once in the image for [`nc_counters_ready`]'s two loops.
#[inline(never)]
fn nc_writable(a: u32) -> bool {
    dm::nc_counters::writable(a)
}

/// Log a sample of kind `kind`: the clock, then the table's `n` reads ([`dm::nc_counters`]), or
/// count it lost if the log is full.
#[cold]
#[inline(never)]
fn nc_sample(kind: u32, n: u32) {
    use dm::nc_log as l;
    let now = wall_clock();
    publish();
    let used = rd(dm::nc::LOG);
    let lost = rd(dm::nc::LOG + 4);
    let words = 2 + n;
    if l::HEADER_WORDS + used + words > dm::nc::LOG_WORDS {
        wr(dm::nc::LOG + 4, lost + 1);
        return;
    }
    let at = dm::nc::LOG + 4 * (l::HEADER_WORDS + used) as u64;
    wr(at, l::record(l::tag(kind, n), now));
    wr(at + 4, now);
    // SAFETY: as `nc_counters_ready`.
    let reads = unsafe { &*core::ptr::addr_of!(COUNTERS.2) };
    for (i, &r) in reads[..n as usize].iter().enumerate() {
        wr(at + 8 + 4 * i as u64, rd(u64::from(r)));
    }
    wr(dm::nc::LOG, used + words);
}

/// At start: no prefetch pending, and in NC's profile image no counter table taken up (local data
/// RAM is not zeroed on the simulator). One line where the slot was emptied, so nothing moves.
#[inline(always)]
fn empty_pump_slot() {
    *pump_slot() = None;
    if STAMPS && IS_NC {
        unsafe { COUNTERS = (0, 0, [0; dm::nc_counters::MAX_READS as usize], false) };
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
    if !dm::skippable(op) {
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
    mode: u32,
    credits: bool,
    traced: bool,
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
        if dm::loop_forbidden_in_body(op) {
            return Err(dm::error::OP);
        }
        if !dm::Mover::B.permits(op) {
            return Err(dm::error::DIRECTION);
        }
        let n = record::len(op).max(1) as u32;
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
            let n = record::len(head[0]) as u32;
            if is_pending() {
                if let Err(code) = before_entry(me, &head) {
                    wr(M.mailbox + offset::RESULT, head[0]);
                    return Err(code);
                }
                if every {
                    begun = entry_begin();
                }
            }
            let entry_traced = traced
                && !(mode == dm::trace_mode::LISTS && head[0] == op::READ)
                && (mode != dm::trace_mode::OPS
                    || dm::trace_mode::ops_stamped_with(head[0], credits))
                && in_window();
            trace(entry_traced, ev::ENTRY_BEGIN, dm::entry_detail(&head));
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
            trace(entry_traced, ev::ENTRY_END, dm::entry_detail(&head));
            if metered && !entry_traced && (every || n > 1) {
                entry_spent(head[0], begun);
            }
            k += n;
        }
    }
    Ok(total)
}
