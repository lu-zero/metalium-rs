// A descriptor's requests, whichever way it moves ([`issue`]), and RISCV NC's others: writes and
// multicasts to other tiles' L1, and credits.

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
        return read_move(me, d, read_txn());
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
    for r in mv.words() {
        noc::issue_dram_on::<NOC1>(
            r.targ, r.targ_hi, r.ret, r.ret_hi, r.tag, r.ctrl, r.len, txn,
        );
    }
    Ok(())
}

/// Run one descriptor to completion.
#[link_section = ".text.hot"]
fn run(me: (u8, u8), d: Descriptor) -> Result<(), u32> {
    issue(me, d)?;
    noc::wait(TXN);
    Ok(())
}
