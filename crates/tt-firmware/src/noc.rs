//! Issuing NoC requests from this core, through request initiator 0 of either
//! NIU: NoC #0's or NoC #1's, named per request.

use crate::LocalCell;
use core::ptr::{read_volatile, write_volatile};
use tt_isa::noc::niu::{self, initiator, Command, InFlight, Niu, RequestError, TxnId};

const _: () = assert!(niu::NOC1_BASE <= u32::MAX as u64 && niu::NOC0_BASE < niu::NOC1_BASE);

fn reg(niu: Niu, off: u64) -> *mut u32 {
    (niu.base() + off) as *mut u32
}

/// Each NIU's and transaction ID's requests in flight, kept under its cap
/// so the 8-bit counter `wait` reads cannot wrap
/// (`tt_isa::noc::niu::InFlight`), and what the cap has cost. Each NIU
/// counts its own requests. In local data RAM (`sections.x`, `.local`):
/// touched on every issue and every wait, and a load there is 2 cycles
/// (`BabyRISCV/README.md:147`). Written by `reset` before `firmware_main`,
/// since ttsim does not zero the RAM on reset release (divergence row 25).
#[link_section = ".local"]
static mut IN_FLIGHT: [[InFlight; 16]; 2] = [[InFlight::new(); 16]; 2];
#[link_section = ".local"]
static STALL_COUNT: LocalCell<u32> = LocalCell::new(0);
#[link_section = ".local"]
static STALL_CYCLES: LocalCell<u32> = LocalCell::new(0);
/// What [`set_clock`] was given. A cell of its own, so that an image that never sets it has the
/// timing compiled out of [`make_room`].
#[link_section = ".local"]
static CLOCK: LocalCell<Option<fn() -> u32>> = LocalCell::new(None);
/// Whether anything has been issued through NoC #1, so `wait` reads its
/// counters too.
#[link_section = ".local"]
static mut NOC1_USED: bool = false;
/// Bytes of the GDDR requests issued through NoC #0 since `reset` (wrapping), in a `profile`
/// image; never counted otherwise. On RISCV B, which writes no GDDR, its reads: what its
/// `READ_BYTES` marks count (`tt_isa::mailbox::trace::READ_BYTES`). Counted here rather than
/// read from the NIU's read-data counter, which also counts reads of other tiles' L1.
#[link_section = ".local"]
static mut READ_BYTES: u32 = 0;

/// Requests that waited for room under their ID's cap, and the cycles
/// they waited by the image's clock (`set_clock`; 0 without one).
#[derive(Copy, Clone, Debug)]
pub struct Stalls {
    pub count: u32,
    pub cycles: u32,
}

fn in_flight(niu: Niu, txn: TxnId) -> &'static mut InFlight {
    // SAFETY: one core runs this firmware, with no interrupts, and every
    // reference made here is dropped before the next is made; the indices
    // are `< 2` by `Niu` and `< 16` by `TxnId`'s construction.
    unsafe { &mut *core::ptr::addr_of_mut!(IN_FLIGHT[niu.index()][txn.index()]) }
}

fn noc1_used() -> &'static mut bool {
    // SAFETY: as `in_flight`.
    unsafe { &mut *core::ptr::addr_of_mut!(NOC1_USED) }
}

/// Count `len` bytes issued through NoC #0's GDDR paths ([`read_bytes`]), in a `profile` image.
#[inline(always)]
fn count_read(len: u32) {
    if cfg!(feature = "profile") {
        // SAFETY: as `in_flight`.
        unsafe { READ_BYTES = READ_BYTES.wrapping_add(len) };
    }
}

/// The GDDR bytes issued through NoC #0 since `reset`, wrapping: 0 without the `profile`
/// feature.
pub fn read_bytes() -> u32 {
    // SAFETY: as `in_flight`.
    unsafe { READ_BYTES }
}

/// Every ID at no requests in flight and the default cap; nothing issued
/// on NoC #1; no stalls, no clock. Called once, before `firmware_main`.
pub(crate) fn reset() {
    // SAFETY: as `in_flight`; nothing else runs yet.
    unsafe { core::ptr::addr_of_mut!(IN_FLIGHT).write([[InFlight::new(); 16]; 2]) };
    STALL_COUNT.set(0);
    STALL_CYCLES.set(0);
    CLOCK.set(None);
    *noc1_used() = false;
    // SAFETY: as `in_flight`; nothing else runs yet.
    unsafe { READ_BYTES = 0 };
    #[cfg(feature = "profile")]
    // SAFETY: as above.
    unsafe {
        ROOM = [0; 16]
    };
}

/// This tile's own coordinate as `niu` names it (`NOC_ID_LOGICAL`,
/// `x | y << 6`): the return address of a read through it, as tt-metal
/// reads it per NoC.
pub fn me(niu: Niu) -> (u8, u8) {
    // SAFETY: a read-only NIU register.
    let v = unsafe { read_volatile(reg(niu, niu::NOC_ID_LOGICAL)) };
    ((v & 0x3F) as u8, ((v >> 6) & 0x3F) as u8)
}

/// Time waits for room with `clock` from now on: a core with a usable
/// counter (RISCV B: the tile's `WALL_CLOCK_L`). Without one, waits are
/// counted but not timed.
pub fn set_clock(clock: fn() -> u32) {
    CLOCK.set(Some(clock));
}

/// What the in-flight caps have cost since `reset`, over every ID.
pub fn stalls() -> Stalls {
    Stalls {
        count: STALL_COUNT.get(),
        cycles: STALL_CYCLES.get(),
    }
}

/// The part of [`Stalls::cycles`] under each ID, in a `profile` image ([`room`]).
#[cfg(feature = "profile")]
#[link_section = ".local"]
static mut ROOM: [u32; 16] = [0; 16];

/// Add `cycles` of waiting for room under `txn`'s cap ([`room`]).
#[cfg(feature = "profile")]
fn count_room(txn: TxnId, cycles: u32) {
    // SAFETY: as `in_flight`.
    unsafe { ROOM[txn.index()] = ROOM[txn.index()].wrapping_add(cycles) };
}

/// The cycles `txn`'s requests have waited for room since `reset`, wrapping.
#[cfg(feature = "profile")]
pub fn room(txn: TxnId) -> u32 {
    // SAFETY: as `in_flight`.
    unsafe { ROOM[txn.index()] }
}

/// `txn`'s requests in flight on `niu` (the low 8 bits of its counter).
pub fn outstanding(niu: Niu, txn: TxnId) -> u8 {
    // SAFETY: a read-only NIU counter.
    unsafe { read_volatile(reg(niu, niu::reqs_outstanding(txn))) as u8 }
}

/// Use in-flight cap `cap` for `txn` on both NIUs from now on, with requests possibly in
/// flight ([`InFlight::set_cap_in_flight`]).
pub fn set_cap_in_flight(txn: TxnId, cap: u32) {
    in_flight(Niu::Noc0, txn).set_cap_in_flight(cap);
    in_flight(Niu::Noc1, txn).set_cap_in_flight(cap);
}

/// `txn`'s in-flight cap on NoC #0.
pub fn cap(txn: TxnId) -> u32 {
    in_flight(Niu::Noc0, txn).cap() as u32
}

/// Whether `txn` has room under its cap on NoC #0 for one more request now: what a caller
/// that would rather do something else than wait asks before [`issue_dram_on`].
#[inline(always)]
pub fn has_room(txn: TxnId) -> bool {
    in_flight(Niu::Noc0, txn).try_room(|| outstanding(Niu::Noc0, txn))
}

/// Use in-flight cap `cap` for `txn` on both NIUs from now on: 0 for
/// `niu::MAX_IN_FLIGHT`, otherwise clamped to `1..=MAX_IN_FLIGHT`.
pub fn set_cap(txn: TxnId, cap: u32) {
    in_flight(Niu::Noc0, txn).set_cap(cap);
    in_flight(Niu::Noc1, txn).set_cap(cap);
}

/// `issue` at `txn`'s cap on `niu`: poll its counter until there is
/// room, and count the wait if there was one. Out of line, so the issue
/// path RISCV B's instruction cache (~4 KiB, `probe_icache`) holds is only the compare that decides
/// to come here.
#[cold]
#[inline(never)]
fn make_room(niu: Niu, txn: TxnId) {
    let clock = CLOCK.get();
    let t0 = clock.map_or(0, |c| c());
    if in_flight(niu, txn).before_issue(|| outstanding(niu, txn)) != 0 {
        STALL_COUNT.set(STALL_COUNT.get().wrapping_add(1));
        if let Some(c) = clock {
            let waited = c().wrapping_sub(t0);
            STALL_CYCLES.set(STALL_CYCLES.get().wrapping_add(waited));
            #[cfg(feature = "profile")]
            count_room(txn, waited);
        }
    }
}

/// Issue `cmd` from this tile, at coordinate `me`, under `txn`, through
/// `niu`. A GDDR request on a port `niu` does not own is refused
/// (`Command::registers`: both NoCs on one endpoint is the SYS-1419 hang).
///
/// First makes room under `txn`'s in-flight cap on `niu`: below it,
/// nothing is read; at it, the counter is polled until a request completes
/// (counted in `stalls`). Then waits for the initiator to be free
/// (`MemoryMap.md`, `NOC_CMD_CTRL`: software must not touch it while the
/// low bit reads 1), and reads `CMD_CTRL` back afterwards so a later
/// counter read cannot overtake the issue (`Counters.md:42-43`).
#[inline(always)]
pub fn issue(niu: Niu, cmd: &Command, me: (u8, u8), txn: TxnId) -> Result<(), RequestError> {
    let regs = cmd.registers(me, txn, niu)?;
    match niu {
        Niu::Noc0 => issue_on::<false>(&regs, txn),
        Niu::Noc1 => issue_on::<true>(&regs, txn),
    }
    Ok(())
}

/// [`issue_on`] for one request of a `tt_isa::noc::niu::DramMove`, its
/// values as arguments -- registers, on RISC-V -- written straight to the
/// initiator: no register array built and read back per request. The two
/// address-middle words and `AT_DATA` are written zero, as
/// `Command::registers` lays them out.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn issue_dram_on<const NOC1: bool>(
    targ: u32,
    targ_hi: u32,
    ret: u32,
    ret_hi: u32,
    tag: u32,
    ctrl: u32,
    len: u32,
    txn: TxnId,
) {
    let niu = if NOC1 { Niu::Noc1 } else { Niu::Noc0 };
    if NOC1 {
        *noc1_used() = true;
    } else {
        count_read(len);
    }
    if in_flight(niu, txn).at_cap() {
        make_room(niu, txn);
    }
    write_request(niu, targ, targ_hi, ret, ret_hi, tag, ctrl, len, txn);
}

/// One request's registers, its command and its count in flight: the one body of
/// [`issue_dram_on`] and [`issue_dram_read`], so that the two cannot send different requests.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_request(
    niu: Niu,
    targ: u32,
    targ_hi: u32,
    ret: u32,
    ret_hi: u32,
    tag: u32,
    ctrl: u32,
    len: u32,
    txn: TxnId,
) {
    use initiator::*;
    // SAFETY: as `issue_on`.
    unsafe {
        until_free(reg(niu, CMD_CTRL), txn);
        write_volatile(reg(niu, TARG_ADDR_LO), targ);
        write_volatile(reg(niu, TARG_ADDR_MID), 0);
        write_volatile(reg(niu, TARG_ADDR_HI), targ_hi);
        write_volatile(reg(niu, RET_ADDR_LO), ret);
        write_volatile(reg(niu, RET_ADDR_MID), 0);
        write_volatile(reg(niu, RET_ADDR_HI), ret_hi);
        write_volatile(reg(niu, PACKET_TAG), tag);
        write_volatile(reg(niu, CTRL), ctrl);
        write_volatile(reg(niu, AT_LEN_BE), len);
        write_volatile(reg(niu, AT_DATA), 0);
        write_volatile(reg(niu, CMD_CTRL), 1);
        let _ = read_volatile(reg(niu, CMD_CTRL));
    }
    in_flight(niu, txn).after_issue();
}

/// RISCV B's [`issue_dram_on`] for a GDDR read on NoC #0: the same request, with room under
/// `txn`'s cap made here, in the caller, so that [`write_read`] calls nothing and saves no
/// registers. NC and the probe images keep [`issue_dram_on`].
#[inline(always)]
pub fn issue_dram_read(r: tt_isa::noc::niu::DramRequest, txn: TxnId) {
    room_for_read(txn);
    write_read(
        r.targ, r.targ_hi, r.ret, r.ret_hi, r.tag, r.ctrl, r.len, txn,
    );
}

/// RISCV B's read of another tile's L1 on NoC #0 (`DramRequest::l1_read`, the mover's
/// `READ_L1`), issued as [`issue_dram_read`] issues a GDDR read: room made under `txn`'s cap,
/// then the initiator written from arguments, no register array. Not counted as GDDR bytes.
#[inline(always)]
pub fn issue_l1_read(r: tt_isa::noc::niu::DramRequest, txn: TxnId) {
    room_for_read(txn);
    write_l1_read(
        r.targ, r.targ_hi, r.ret, r.ret_hi, r.tag, r.ctrl, r.len, txn,
    );
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn write_l1_read(
    targ: u32,
    targ_hi: u32,
    ret: u32,
    ret_hi: u32,
    tag: u32,
    ctrl: u32,
    len: u32,
    txn: TxnId,
) {
    write_request(Niu::Noc0, targ, targ_hi, ret, ret_hi, tag, ctrl, len, txn);
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn write_read(
    targ: u32,
    targ_hi: u32,
    ret: u32,
    ret_hi: u32,
    tag: u32,
    ctrl: u32,
    len: u32,
    txn: TxnId,
) {
    count_read(len);
    write_request(Niu::Noc0, targ, targ_hi, ret, ret_hi, tag, ctrl, len, txn);
}

/// The two registers of request initiator 1 of NoC #0 that change from request to request but
/// usually not -- the target coordinate and the length -- as one key, `targ_hi | len << 12`, as
/// [`issue_read`] last wrote them, or [`UNKNOWN`]. In local data RAM, as the rest of this
/// module's state is; [`forget_read_initiator`] writes it before any request reads it, since
/// ttsim does not zero the RAM (divergence row 25).
#[link_section = ".local"]
static mut READ_KEY: u32 = UNKNOWN;

/// An impossible key (`targ_hi` is 12 bits, `len` at most 16 KiB): "not
/// known", so the next request writes every register of the initiator.
const UNKNOWN: u32 = u32::MAX;

fn read_key() -> &'static mut u32 {
    // SAFETY: as `in_flight`.
    unsafe { &mut *core::ptr::addr_of_mut!(READ_KEY) }
}

/// The next [`issue_read`] finds the initiator's contents unknown and writes all of it, so
/// nothing an earlier process or program left there is relied on: silicon keeps NIU state
/// between programs. Called before the first one, and where the tag changes.
#[inline(always)]
pub fn forget_read_initiator() {
    *read_key() = UNKNOWN;
}

/// Wait for room under `txn`'s in-flight cap on NoC #0, as
/// [`issue_dram_on`] does before it writes anything: the check the caller
/// of [`issue_read`] makes before each request.
#[inline(always)]
pub fn room_for_read(txn: TxnId) {
    if in_flight(Niu::Noc0, txn).at_cap() {
        make_room(Niu::Noc0, txn);
    }
}

/// Request initiator 1's offset from initiator 0.
const INITIATOR_1: u64 = initiator::STRIDE;

/// One request of a GDDR read that writes only the registers that change -- the arguments of
/// [`issue_dram_on`] -- the read-loop probe's alone (`bin/read_loop_b.rs`, `mode::FAST`; in the
/// mover it saved 3-4% an entry: `docs/learnings/failed-approaches.md`):
/// tt-metal's `noc_async_read_set_state` and
/// `_with_state` on one initiator. Initiator 1 (`NIU_BASE + 0x800`) is this
/// path's alone, so nothing else changes what it holds, and the page keeps
/// every one of its words as software wrote it (`MemoryMap.md`,
/// `NOC_CMD_CTRL`: Blackhole does not even write translated coordinates
/// back) except `NOC_CTRL`'s reserved bits, which hardware may change.
/// So: the first request after [`forget_read_initiator`] writes every register (the
/// set-state); a later one writes the target and return addresses, the
/// target coordinate and length only when either differs from the last
/// request's, `NOC_CTRL`, and the command. The return coordinate and tag
/// are the same in every read of a move and of a list (`DramMove`), which
/// `tt_isa::noc::niu` gates. The accounting is [`issue_dram_on`]'s, except
/// that the caller makes room under `txn`'s cap first ([`room_for_read`]),
/// so that this stays a leaf with no frame to save the request in: the
/// issue is counted after, and `CMD_CTRL` read back.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn issue_read(
    targ: u32,
    targ_hi: u32,
    ret: u32,
    ret_hi: u32,
    tag: u32,
    ctrl: u32,
    len: u32,
    txn: TxnId,
) {
    use initiator::*;
    let niu = Niu::Noc0;
    count_read(len);
    let held = read_key();
    let key = targ_hi | len << 12;
    // SAFETY: initiator 1's registers, MMIO in every Tensix and Ethernet tile,
    // written once it reads free.
    unsafe {
        until_free(reg(niu, INITIATOR_1 + CMD_CTRL), txn);
        if *held != key {
            if *held == UNKNOWN {
                write_volatile(reg(niu, INITIATOR_1 + TARG_ADDR_MID), 0);
                write_volatile(reg(niu, INITIATOR_1 + RET_ADDR_MID), 0);
                write_volatile(reg(niu, INITIATOR_1 + RET_ADDR_HI), ret_hi);
                write_volatile(reg(niu, INITIATOR_1 + PACKET_TAG), tag);
                write_volatile(reg(niu, INITIATOR_1 + AT_DATA), 0);
            }
            write_volatile(reg(niu, INITIATOR_1 + TARG_ADDR_HI), targ_hi);
            write_volatile(reg(niu, INITIATOR_1 + AT_LEN_BE), len);
            *held = key;
        }
        write_volatile(reg(niu, INITIATOR_1 + TARG_ADDR_LO), targ);
        write_volatile(reg(niu, INITIATOR_1 + RET_ADDR_LO), ret);
        write_volatile(reg(niu, INITIATOR_1 + CTRL), ctrl);
        write_volatile(reg(niu, INITIATOR_1 + CMD_CTRL), 1);
        let _ = read_volatile(reg(niu, INITIATOR_1 + CMD_CTRL));
    }
    in_flight(niu, txn).after_issue();
}

/// One request of a `tt_isa::noc::niu::HostMove` through NoC #0, under
/// `txn`: [`issue_dram_on`] with the high address words a host address
/// needs. Cold: host moves are not the per-tile path.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn issue_host(r: tt_isa::noc::niu::HostRequest, txn: TxnId) {
    use initiator::*;
    let niu = Niu::Noc0;
    if in_flight(niu, txn).at_cap() {
        make_room(niu, txn);
    }
    // SAFETY: as `issue_on`.
    unsafe {
        while read_volatile(reg(niu, CMD_CTRL)) & 1 != 0 {}
        write_volatile(reg(niu, TARG_ADDR_LO), r.targ);
        write_volatile(reg(niu, TARG_ADDR_MID), r.targ_mid);
        write_volatile(reg(niu, TARG_ADDR_HI), r.targ_hi);
        write_volatile(reg(niu, RET_ADDR_LO), r.ret);
        write_volatile(reg(niu, RET_ADDR_MID), r.ret_mid);
        write_volatile(reg(niu, RET_ADDR_HI), r.ret_hi);
        write_volatile(reg(niu, PACKET_TAG), r.tag);
        write_volatile(reg(niu, CTRL), r.ctrl);
        write_volatile(reg(niu, AT_LEN_BE), r.len);
        write_volatile(reg(niu, AT_DATA), 0);
        write_volatile(reg(niu, CMD_CTRL), 1);
        let _ = read_volatile(reg(niu, CMD_CTRL));
    }
    in_flight(niu, txn).after_issue();
}

/// Issue one request already encoded -- by `Command::registers`, or by a
/// `tt_isa::noc::niu::DramMove`, which checks a whole move once (the
/// mover's per-entry path) -- under `txn`, through NoC #1 (`NOC1`) or
/// NoC #0, fixed at compile time: the move path's copy for NoC #0 has a
/// constant base and in-flight slot and none of NoC #1's bookkeeping.
/// `sections.x` places both copies after `.text.hot`.
///
/// First makes room under `txn`'s in-flight cap on the NIU: below it,
/// nothing is read; at it, the counter is polled until a request completes
/// (counted in `stalls`). Then waits for the initiator to be free
/// (`MemoryMap.md`, `NOC_CMD_CTRL`: software must not touch it while the
/// low bit reads 1), and reads `CMD_CTRL` back afterwards so a later
/// counter read cannot overtake the issue (`Counters.md:42-43`).
#[inline(never)]
pub fn issue_on<const NOC1: bool>(regs: &[(u64, u32); 10], txn: TxnId) {
    let niu = if NOC1 { Niu::Noc1 } else { Niu::Noc0 };
    if NOC1 {
        *noc1_used() = true;
    }
    if in_flight(niu, txn).at_cap() {
        make_room(niu, txn);
    }
    // SAFETY: both NIUs' initiator registers are MMIO in every Tensix and
    // Ethernet tile, and these offsets are inside initiator 0.
    unsafe {
        while read_volatile(reg(niu, initiator::CMD_CTRL)) & 1 != 0 {}
        for &(off, value) in regs {
            write_volatile(reg(niu, off), value);
        }
        write_volatile(reg(niu, initiator::CMD_CTRL), 1);
        let _ = read_volatile(reg(niu, initiator::CMD_CTRL));
    }
    in_flight(niu, txn).after_issue();
}

/// Issue a multicast write already encoded (`tt_isa::noc::multicast::registers_to`) through
/// NoC #0, outside the in-flight caps: a response-marked broadcast leaves its ID's
/// outstanding counter meaningless (one up, one down per recipient), so its completion is
/// counted on [`wr_acks`] instead, and nothing waits on its ID. Waits for the initiator to be
/// free first and reads `CMD_CTRL` back after, as [`issue_on`].
#[inline(never)]
pub fn issue_multicast(regs: &[(u64, u32); 11]) {
    issue_multicast_on(Niu::Noc0, regs);
}

/// [`issue_multicast`] through `niu`.
#[inline(never)]
pub fn issue_multicast_on(niu: Niu, regs: &[(u64, u32); 11]) {
    // SAFETY: as `issue_on`.
    unsafe {
        while read_volatile(reg(niu, initiator::CMD_CTRL)) & 1 != 0 {}
        for &(off, value) in regs {
            write_volatile(reg(niu, off), value);
        }
        write_volatile(reg(niu, initiator::CMD_CTRL), 1);
        let _ = read_volatile(reg(niu, initiator::CMD_CTRL));
    }
}

/// NoC #0's `NIU_MST_WR_ACK_RECEIVED`: write acknowledgements this tile's NIU has received.
pub fn wr_acks() -> u32 {
    wr_acks_on(Niu::Noc0)
}

/// `niu`'s `NIU_MST_WR_ACK_RECEIVED`.
pub fn wr_acks_on(niu: Niu) -> u32 {
    // SAFETY: a read-only NIU counter.
    unsafe { read_volatile(reg(niu, niu::WR_ACK_RECEIVED)) }
}

/// Wait until every response-marked request issued under `txn` has
/// completed, on NoC #0 and, once anything has gone out on it, NoC #1.
/// Exact, because `issue` never lets more than the cap be in flight on
/// either. It leaves each ID's room as it was: too small now, which costs
/// the next issue at the cap one counter read, and keeps this loop the
/// same as before there was a cap.
///
/// One copy, in `.text.hot` beside the move path that calls it from every
/// waiting entry kind, rather than inlined at each.
#[inline(never)]
#[link_section = ".text.hot"]
pub fn wait(txn: TxnId) {
    drain(Niu::Noc0, txn);
    if *noc1_used() {
        drain_noc1(txn);
    }
}

/// NoC #1's half of [`wait`], out of line: the inlined wait stays one
/// load and one branch longer than NoC #0's loop alone.
#[inline(never)]
fn drain_noc1(txn: TxnId) {
    drain(Niu::Noc1, txn);
}

#[inline(always)]
fn drain(niu: Niu, txn: TxnId) {
    // SAFETY: a read-only NIU counter.
    unsafe { while read_volatile(reg(niu, niu::reqs_outstanding(txn))) & 0xFF != 0 {} }
}

/// Wait for the initiator whose command register is `command` to be free for a read of `txn`'s.
/// In a `profile` image a wait is clocked ([`register`]), but only where the first look finds the
/// register busy: a free one costs what it does without.
///
/// # Safety
///
/// `command` is an initiator's `CMD_CTRL` on this tile.
#[inline(always)]
unsafe fn until_free(command: *mut u32, txn: TxnId) {
    #[cfg(not(feature = "profile"))]
    {
        let _ = txn;
        while read_volatile(command) & 1 != 0 {}
    }
    #[cfg(feature = "profile")]
    if read_volatile(command) & 1 != 0 {
        // Not a Rust call: though rarely made, one would have every path that reads inlined
        // save its registers around it, in an image that has no room for that.
        core::arch::asm!(
            "jal t0, {wait}",
            wait = sym wait_free,
            inout("t1") command => _,
            inout("t2") txn.index() => _,
            out("t0") _,
            out("t3") _,
            out("t4") _,
            options(nostack),
        );
    }
}

/// [`until_free`] where the first look found the register busy: adds the wait to [`REGISTER`].
/// Returns through `t0`, takes the register's address in `t1` and the transaction ID in `t2`,
/// and changes nothing but these, `t3` and `t4`.
#[cfg(feature = "profile")]
#[unsafe(naked)]
unsafe extern "C" fn wait_free() {
    core::arch::naked_asm!(
        "lui t3, %hi({clock})",
        "lw t3, %lo({clock})(t3)",
        "1:",
        "lw t4, 0(t1)",
        "andi t4, t4, 1",
        "bnez t4, 1b",
        "lui t4, %hi({clock})",
        "lw t4, %lo({clock})(t4)",
        "sub t3, t4, t3",
        "slli t2, t2, 2",
        "lui t4, %hi({waited})",
        "add t4, t4, t2",
        "lw t2, %lo({waited})(t4)",
        "add t2, t2, t3",
        "sw t2, %lo({waited})(t4)",
        "jr t0",
        clock = const tt_isa::tensix::timestamper::WALL_CLOCK_L as u32,
        waited = sym REGISTER,
    )
}

/// The cycles reads of each transaction ID waited for a busy command register.
#[cfg(feature = "profile")]
#[link_section = ".local"]
static REGISTER: [LocalCell<u32>; 16] = [const { LocalCell::new(0) }; 16];

/// The cycles `txn`'s reads have waited for a busy command register since [`clear_register`].
#[cfg(feature = "profile")]
#[inline(always)]
pub fn register(txn: TxnId) -> u32 {
    REGISTER[txn.index()].get()
}

/// [`register`] counts `txn`'s waits from 0 again.
#[cfg(feature = "profile")]
#[inline(always)]
pub fn clear_register(txn: TxnId) {
    REGISTER[txn.index()].set(0);
}
