// Barriers between the units: arrival, release, and the wait that split barriers put off.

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
