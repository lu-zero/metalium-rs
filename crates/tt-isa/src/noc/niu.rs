//! NIU register addresses, as seen from a tile's own address space.
//!
//! Spec: `BlackholeA0/NoC/MemoryMap.md:5-38`. These are reachable from the host
//! through a TLB window like any other tile address.

/// NIU base for NoC #0 in a Tensix or Ethernet tile (`MemoryMap.md`).
pub const NOC0_BASE: u64 = 0xFFB2_0000;
/// NIU base for NoC #1.
pub const NOC1_BASE: u64 = 0xFFB3_0000;
/// The one address bit that tells the two NIUs apart: a core switches NoC by
/// flipping it in the base.
pub const NOC_SELECT: u64 = NOC0_BASE ^ NOC1_BASE;
const _: () = assert!(NOC_SELECT.count_ones() == 1 && NOC0_BASE & NOC_SELECT == 0);

/// Which of a tile's two NIUs a request leaves through: the run-time
/// counterpart of [`super::NocId`]. Requests to GDDR are bound to it
/// ([`crate::dram::DramChannel::owns`]).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Niu {
    Noc0,
    Noc1,
}

impl Niu {
    /// The NIU's register base in the tile's own address space.
    pub const fn base(self) -> u64 {
        match self {
            Niu::Noc0 => NOC0_BASE,
            Niu::Noc1 => NOC1_BASE,
        }
    }

    /// 0 or 1.
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Identifies the tile: index in bits 0..=7, type in bits 8..=23, NoC index in
/// bits 24..=31 (`MemoryMap.md`).
pub const NOC_ENDPOINT_ID: u64 = 0x0048;

/// This NIU's raw (untranslated) coordinate, `x | y << 6`, with the grid's
/// size and routing flags above (`MemoryMap.md`, `NOC_NODE_ID`): where the
/// tile physically sits, whatever translation renumbers it to.
pub const NOC_NODE_ID: u64 = 0x0044;

/// `MemoryMap.md`. Bit 12 marks a tile fused off by harvesting; bit 14
/// enables coordinate translation.
pub const NIU_CFG_0: u64 = 0x0100;

/// Bit 12 of `NIU_CFG_0`: this tile is harvested and must not be used.
pub const NIU_CFG_0_HARVESTED: u32 = 1 << 12;
/// Bit 14 of `NIU_CFG_0`: coordinate translation is enabled.
pub const NIU_CFG_0_TRANSLATION_ENABLED: u32 = 1 << 14;

/// Translated X/Y of this tile, packed `x | (y << 6)` (`MemoryMap.md`).
pub const NOC_ID_LOGICAL: u64 = 0x0148;

/// One of the NIU's four request initiators (`MemoryMap.md`, "NIU Request
/// Initiators"), as offsets from its base, `NIU_BASE + i * STRIDE`.
pub mod initiator {
    pub const STRIDE: u64 = 0x800;
    pub const TARG_ADDR_LO: u64 = 0x00;
    pub const TARG_ADDR_MID: u64 = 0x04;
    pub const TARG_ADDR_HI: u64 = 0x08;
    pub const RET_ADDR_LO: u64 = 0x0C;
    pub const RET_ADDR_MID: u64 = 0x10;
    pub const RET_ADDR_HI: u64 = 0x14;
    pub const PACKET_TAG: u64 = 0x18;
    pub const CTRL: u64 = 0x1C;
    pub const AT_LEN_BE: u64 = 0x20;
    pub const AT_DATA: u64 = 0x28;
    /// Write 1 to issue; hardware clears it once the request has a VC.
    /// Software must not touch the initiator while it reads 1.
    pub const CMD_CTRL: u64 = 0x40;
    /// `NOC_BRCST_EXCLUDE` (`MemoryMap.md`): "for broadcast requests,
    /// additional configuration allowing for non-rectangular broadcasts".
    /// The page gives it no bit layout, so a broadcast writes it zero.
    pub const BRCST_EXCLUDE: u64 = 0x2C;
}

/// `NIU_MST_REQS_OUTSTANDING_ID(id)` (`Counters.md`): back to zero once every
/// response-marked request with this transaction ID has completed. Read
/// `CMD_CTRL` back first (`Counters.md`).
pub const fn reqs_outstanding(id: TxnId) -> u64 {
    0x0200 + (16 + id.0 as u64) * 4
}

/// `NIU_MST_ATOMIC_RESP_RECEIVED` (`Counters.md`, index 0): 32 bits, wraps.
pub const ATOMIC_RESP_RECEIVED: u64 = 0x0200;
/// `NIU_MST_WR_ACK_RECEIVED` (`Counters.md`, index 1): one per write
/// acknowledgement that reaches this NIU, 32 bits, wraps. A broadcast write
/// with `NOC_CMD_RESP_MARKED` is acknowledged by *every* recipient, so this
/// is the counter that sees a multicast complete ([`super::multicast::AckCount`]).
pub const WR_ACK_RECEIVED: u64 = 0x0204;
/// Write `1 << id` to zero `NIU_MST_REQS_OUTSTANDING_ID(id)`
/// (`Counters.md`, "Clear NIU transaction ID counters"). A broadcast with
/// `RESP_MARKED` leaves its ID's counter non-zero (one increment, one
/// decrement per recipient), so the ID is cleared after the acks are counted.
pub const CLEAR_OUTSTANDING: u64 = 0x0060;
/// `NIU_TRANS_COUNT_RTZ_CFG` (`MemoryMap.md`): bit `i` (0..16) lets a
/// positive-to-zero transition of ID `i`'s counter raise the NIU IRQ.
pub const TRANS_COUNT_RTZ_CFG: u64 = 0x0178;
/// `NIU_TRANS_COUNT_RTZ_CLR`: writing `X` does `SOURCE &= !X`; reads 0.
pub const TRANS_COUNT_RTZ_CLR: u64 = 0x017C;
/// `NIU_TRANS_COUNT_RTZ_NUM`: the index of one set bit of
/// `SOURCE & CFG[15:0]`, else 0. **Reading it clears that bit of `SOURCE`**
/// unless `CFG` bit 28 (`RC_DISABLE`) is set.
pub const TRANS_COUNT_RTZ_NUM: u64 = 0x0378;
/// `NIU_TRANS_COUNT_RTZ_SOURCE`: bit `i` is set (and stays set until cleared)
/// whenever ID `i`'s `NIU_MST_REQS_OUTSTANDING_ID` goes from positive to zero.
pub const TRANS_COUNT_RTZ_SOURCE: u64 = 0x037C;

/// `NOC_PACKET_TRANSACTION_ID`, `0..16` (`MemoryMap.md`, `NOC_PACKET_TAG`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TxnId(u8);

impl TxnId {
    pub const fn new(id: u8) -> Option<Self> {
        if id < 16 {
            Some(TxnId(id))
        } else {
            None
        }
    }

    /// The ID itself, `0..16`.
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Most response-marked requests one transaction ID may have in flight.
///
/// [`reqs_outstanding`] is 8 bits and wraps silently (`Counters.md`): with
/// 256 in flight it reads 0, and a wait on it would end while data is still
/// arriving. 128 leaves the counter half its range, and is still far past
/// what fills a link: ~11 requests of 16 KiB cover the NoC's bandwidth-delay
/// product, 128 of them are 2 MiB.
pub const MAX_IN_FLIGHT: u16 = 128;
const _: () = assert!(MAX_IN_FLIGHT >= 1 && MAX_IN_FLIGHT < 256);

/// Keeps one transaction ID's requests in flight at or under a cap, so its
/// 8-bit [`reqs_outstanding`] counter cannot wrap.
///
/// `room` is how many more requests may be issued before the counter must
/// be read: the counter is at most `cap - room`, since completions only
/// take it down. While there is room an issue costs one compare and one
/// decrement; without, the counter is read -- and spun on until it is
/// under the cap -- and `room` refilled from it. Nothing needs telling of
/// completions: a stale `room` is only ever too small, and costs one read.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct InFlight {
    room: u16,
    cap: u16,
}

impl Default for InFlight {
    fn default() -> Self {
        Self::new()
    }
}

impl InFlight {
    pub const fn new() -> Self {
        InFlight {
            room: MAX_IN_FLIGHT,
            cap: MAX_IN_FLIGHT,
        }
    }

    /// Use `cap` from now on: 0 for [`MAX_IN_FLIGHT`], otherwise clamped
    /// to `1..=MAX_IN_FLIGHT`. Only with nothing in flight -- it refills
    /// the room -- which is why the mover sets it as a list starts, after
    /// the last one's wait. Lower caps are for gates that force the
    /// throttle.
    pub fn set_cap(&mut self, cap: u32) {
        self.cap = if cap == 0 {
            MAX_IN_FLIGHT
        } else {
            cap.min(MAX_IN_FLIGHT as u32) as u16
        };
        self.room = self.cap;
    }

    /// Use `cap` from now on, as [`InFlight::set_cap`], with requests possibly in flight:
    /// the room is left empty, so the next issue reads the counter and finds what the new cap
    /// leaves (waiting, if lowered below what is in flight).
    pub fn set_cap_in_flight(&mut self, cap: u32) {
        self.set_cap(cap);
        self.room = 0;
    }

    pub const fn cap(&self) -> u16 {
        self.cap
    }

    /// Will the next [`InFlight::before_issue`] read the counter -- and so
    /// possibly wait?
    pub const fn at_cap(&self) -> bool {
        self.room == 0
    }

    /// Make room for one more request. `outstanding` reads the ID's
    /// counter (its low 8 bits); it is called only when there is no room
    /// left. Returns how many reads found the ID still at its cap: 0 when
    /// there was room without waiting.
    pub fn before_issue(&mut self, mut outstanding: impl FnMut() -> u8) -> u32 {
        if self.room != 0 {
            return 0;
        }
        let mut full = 0u32;
        loop {
            let n = outstanding() as u16;
            if n < self.cap {
                self.room = self.cap - n;
                return full;
            }
            full = full.saturating_add(1);
        }
    }

    /// Is there room for one more request now, without waiting? Reads the counter (once)
    /// only when `room` is 0, as [`InFlight::before_issue`] would, and refills `room` from it.
    pub fn try_room(&mut self, outstanding: impl FnOnce() -> u8) -> bool {
        if self.room != 0 {
            return true;
        }
        let n = outstanding() as u16;
        if n < self.cap {
            self.room = self.cap - n;
            true
        } else {
            false
        }
    }

    /// One request was issued.
    pub fn after_issue(&mut self) {
        self.room -= 1;
    }

    /// Requests that may be issued before the counter must be read.
    pub const fn room(&self) -> u16 {
        self.room
    }

    /// The counter was seen at zero: every request has completed.
    pub fn drained(&mut self) {
        self.room = self.cap;
    }
}

/// Largest length one request may carry between L1 addresses. Larger ones
/// are split by hardware, but then one request moves the 8-bit outstanding
/// counter by more than one -- which [`InFlight`], counting one per request,
/// would not see -- so this refuses them instead.
pub const MAX_REQUEST_BYTES: u32 = 16384;
/// In Tensix and Ethernet tiles, L1 is below this and MMIO at or above it
/// (WH `NoC/Alignment.md`).
pub const MMIO_START: u32 = 0xFF00_0000;

/// An address in a tile, with that tile's NoC #0 coordinate as the initiating
/// NIU would name it.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Endpoint {
    pub x: u8,
    pub y: u8,
    pub addr: u32,
}

impl Endpoint {
    pub(crate) const fn hi(self) -> u32 {
        (self.x as u32 & 0x3F) | ((self.y as u32 & 0x3F) << 6)
    }
}

/// A request, in the only shapes this workspace issues.
///
/// There is no field for `NOC_CMD_L1_ACC_AT_EN` (`MemoryMap.md`: unusable,
/// must be `false`), for broadcast, or for linked VCs, so none of them can be
/// set by accident. Writes are always response-marked, so completion is
/// observable on [`reqs_outstanding`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Command {
    /// Read `len` bytes of `from` into this tile's L1 at `to_local`.
    Read {
        from: Endpoint,
        to_local: u32,
        len: u32,
    },
    /// Write `len` bytes of this tile's L1 at `from_local` to `to`.
    Write {
        from_local: u32,
        to: Endpoint,
        len: u32,
    },
    /// Store `data` to an MMIO register. `NOC_CMD_WR_INLINE` to an L1 address
    /// is unsafe on Blackhole (`MemoryMap.md`, `NOC_CTRL` bit 3), so the
    /// destination must be MMIO.
    MmioInline { to: Endpoint, data: u32 },
    /// Read all of `from`, a range of a usable GDDR channel, into this
    /// tile's L1 at `to_local`, through the channel's endpoint `port`.
    ///
    /// DRAM is an "other" address, so a read into L1 needs the two addresses
    /// congruent mod [`crate::dram::ALIGN`] (64), not 16. The offset fits
    /// the low address word: [`crate::dram::CHANNEL_BYTES`] is below 4 GiB.
    ReadDram {
        from: crate::dram::DramRange,
        port: u8,
        to_local: u32,
    },
    /// Write `len` bytes of this tile's L1 at `from_local` over all of `to`
    /// (C16, WH `NoC/Alignment.md:34`).
    WriteDram {
        from_local: u32,
        to: crate::dram::DramRange,
        port: u8,
    },
    /// Add `value` to the 32-bit word at `to` -- the L1 of a Tensix or
    /// Ethernet tile, never MMIO or DRAM -- atomically, and write the word's
    /// old value to this tile's L1 at `ret_local` (`NoC/Atomics.md`,
    /// "Atomic increment": `IntWidth` 31 for a full-width add, `Ofs` the
    /// word's place in its 16-byte unit, so the old value is the result).
    AtomicIncrement {
        to: Endpoint,
        value: u32,
        ret_local: u32,
    },
}

/// Why a [`Command`] was refused.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RequestError {
    /// An L1 copy whose two addresses are not congruent mod 16, or not both L1
    /// (WH `NoC/Alignment.md`: `UndefinedBehavior`).
    Alignment,
    /// Zero, or more than [`MAX_REQUEST_BYTES`].
    Length,
    /// An inline write aimed at L1, or at an unaligned MMIO address.
    InlineToL1,
    /// A DRAM endpoint port beyond the channel's three.
    Port,
    /// A DRAM endpoint port the issuing NIU does not own
    /// (`crate::dram::DramChannel::owns`): both NoCs on one endpoint is
    /// the SYS-1419 hang.
    PortNoc,
}

pub(crate) const CMD_WR: u32 = 2;
pub(crate) const CMD_RD: u32 = 0;
pub(crate) const CMD_AT: u32 = 1;
/// `NOC_AT_LEN_BE`'s opcode for an increment (`Bits32.py`,
/// `NOC_AT_LEN_BE_Increment`: bits 12..16 = 1).
const AT_INCREMENT: u32 = 1 << 12;
const WR_INLINE: u32 = 1 << 3;
pub(crate) const RESP_MARKED: u32 = 1 << 4;
/// `NOC_CMD_VC_STATIC` with `NOC_CMD_STATIC_VC` = class `0b00`, buddy 1.
pub(crate) const STATIC_VC_1: u32 = (1 << 7) | (1 << 13);

impl Command {
    /// The initiator registers to write, in order, before `CMD_CTRL`, for
    /// a request through `niu`. `me` is the initiating tile's coordinate,
    /// which reads name as their return address and writes as the source
    /// of their data. A GDDR request through an NIU that does not own its
    /// port is refused ([`RequestError::PortNoc`]).
    ///
    /// Every request is on static virtual channel 1 -- class `0b00`, buddy
    /// bit 1 (`MemoryMap.md`, `NOC_CTRL` bits 7, 13-15) -- as tt-metal
    /// issues its DRAM reads and writes (`blackhole/noc_nonblocking_api.h`,
    /// `NOC_CMD_STATIC_VC(1)`), rather than leaving the choice to the NIU.
    // Inlined into the firmware's issue path, which RISCV B's instruction
    // cache must hold whole: out of line it lands among the cold code.
    #[inline(always)]
    pub fn registers(
        &self,
        me: (u8, u8),
        txn: TxnId,
        niu: Niu,
    ) -> Result<[(u64, u32); 10], RequestError> {
        use initiator::*;
        let local = |addr: u32| Endpoint {
            x: me.0,
            y: me.1,
            addr,
        };
        let (targ, ret, ctrl, len_be, data) = match *self {
            Command::Read {
                from,
                to_local,
                len,
            } => {
                check_copy(from.addr, to_local, len)?;
                // `MemoryMap.md` says `RESP_MARKED` is ignored for reads
                // (they always respond); ttsim refuses a read without it
                // (divergence row 61), so it is set.
                (from, local(to_local), CMD_RD | RESP_MARKED, len, 0)
            }
            Command::Write {
                from_local,
                to,
                len,
            } => {
                check_copy(from_local, to.addr, len)?;
                (local(from_local), to, CMD_WR | RESP_MARKED, len, 0)
            }
            Command::MmioInline { to, data } => {
                if to.addr < MMIO_START || to.addr % 4 != 0 {
                    return Err(RequestError::InlineToL1);
                }
                (to, local(0), CMD_WR | WR_INLINE | RESP_MARKED, 0, data)
            }
            // One request's worth of a `DramMove`, which owns the GDDR
            // encoding and its checks.
            Command::ReadDram {
                from,
                port,
                to_local,
            } => return DramMove::single(from, port, to_local, false, me, txn, niu),
            Command::WriteDram {
                from_local,
                to,
                port,
            } => return DramMove::single(to, port, from_local, true, me, txn, niu),
            Command::AtomicIncrement {
                to,
                value,
                ret_local,
            } => {
                if to.addr % 4 != 0
                    || ret_local % 4 != 0
                    || to.addr >= MMIO_START
                    || ret_local >= MMIO_START
                {
                    return Err(RequestError::Alignment);
                }
                // `IntWidth` 31: all 32 bits; `Ofs`: the word within its
                // 16-byte unit, so `L1Address` is `to.addr` itself.
                let len_be = AT_INCREMENT | (31 << 2) | ((to.addr >> 2) & 3);
                (to, local(ret_local), CMD_AT | RESP_MARKED, len_be, value)
            }
        };
        Ok([
            (TARG_ADDR_LO, targ.addr),
            (TARG_ADDR_MID, 0),
            (TARG_ADDR_HI, targ.hi()),
            (RET_ADDR_LO, ret.addr),
            (RET_ADDR_MID, 0),
            (RET_ADDR_HI, ret.hi()),
            (PACKET_TAG, (txn.0 as u32) << 10),
            (CTRL, ctrl | STATIC_VC_1),
            (AT_LEN_BE, len_be),
            (AT_DATA, data),
        ])
    }
}

/// A move between one GDDR range and this tile's L1, checked whole once,
/// whose NIU requests ([`DramMove::requests`]) are then encoded with no
/// further checks: each is a sub-range of the checked move, at most
/// [`MAX_REQUEST_BYTES`], with the congruence preserved (every split is a
/// multiple of [`MAX_REQUEST_BYTES`] from the start).
///
/// The mover's per-entry path builds one per descriptor rather than
/// checking each request through [`Command::registers`]: on card 0 the
/// per-request checks were ~110 of a 4 KiB read entry's ~350 cycles
/// (`docs/learnings/performance-log.md`, checklist 9.14).
#[derive(Copy, Clone, Debug)]
pub struct DramMove {
    /// The DRAM endpoint, as `TARG`/`RET_ADDR_HI` take it.
    dram_hi: u32,
    dram_at: u32,
    /// This tile, as `TARG`/`RET_ADDR_HI` take it.
    me_hi: u32,
    l1: u32,
    len: u32,
    write: bool,
    tag: u32,
}

/// One request of a [`DramMove`]: the initiator registers that are not
/// zero, by name ([`DramRequest::registers`] lays them out).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DramRequest {
    pub targ: u32,
    pub targ_hi: u32,
    pub ret: u32,
    pub ret_hi: u32,
    pub tag: u32,
    pub ctrl: u32,
    pub len: u32,
}

impl DramRequest {
    /// As [`Command::registers`] lays a request out.
    pub fn registers(self) -> [(u64, u32); 10] {
        use initiator::*;
        [
            (TARG_ADDR_LO, self.targ),
            (TARG_ADDR_MID, 0),
            (TARG_ADDR_HI, self.targ_hi),
            (RET_ADDR_LO, self.ret),
            (RET_ADDR_MID, 0),
            (RET_ADDR_HI, self.ret_hi),
            (PACKET_TAG, self.tag),
            (CTRL, self.ctrl),
            (AT_LEN_BE, self.len),
            (AT_DATA, 0),
        ]
    }
}

impl DramRequest {
    /// One read of `len` bytes from another tile's L1 at `from` to this tile's at `to_local`: the
    /// registers [`Command::Read`]'s [`Command::registers`] lays out, refused as it refuses, as
    /// values the issuing core writes from its registers (the mover's `READ_L1`), with no
    /// register array built and read back.
    #[inline(always)]
    pub fn l1_read(
        from: Endpoint,
        to_local: u32,
        len: u32,
        me: (u8, u8),
        txn: TxnId,
    ) -> Result<Self, RequestError> {
        check_copy(from.addr, to_local, len)?;
        Ok(DramRequest {
            targ: from.addr,
            targ_hi: from.hi(),
            ret: to_local,
            ret_hi: Endpoint {
                x: me.0,
                y: me.1,
                addr: 0,
            }
            .hi(),
            tag: (txn.0 as u32) << 10,
            ctrl: CMD_RD | RESP_MARKED | STATIC_VC_1,
            len,
        })
    }
}

impl DramMove {
    /// All of `range` to (`write == false`) or from this tile's L1 at
    /// `l1`, through endpoint `port`, issued by the tile at `me` through
    /// `niu` under `txn`. Refused as [`Command::registers`] would refuse
    /// any of its requests: a port beyond the channel's three, one `niu`
    /// does not own (the SYS-1419 hang), zero bytes, L1 not congruent to
    /// the GDDR address (mod [`crate::dram::ALIGN`] for a read, 16 for a
    /// write), or either side reaching [`MMIO_START`].
    pub fn new(
        range: crate::dram::DramRange,
        port: u8,
        l1: u32,
        write: bool,
        me: (u8, u8),
        txn: TxnId,
        niu: Niu,
    ) -> Result<Self, RequestError> {
        if port >= crate::dram::PORTS {
            return Err(RequestError::Port);
        }
        let at = range
            .channel()
            .endpoint(niu, port)
            .ok_or(RequestError::PortNoc)?;
        let len = u32::try_from(range.len()).map_err(|_| RequestError::Length)?;
        // `CHANNEL_BYTES` is below 4 GiB, so the offset fits the low word.
        let dram_at = range.offset() as u32;
        let modulus = if write { 16 } else { crate::dram::ALIGN as u32 };
        if len == 0 {
            return Err(RequestError::Length);
        }
        let end = |a: u32| a.checked_add(len).filter(|&e| e <= MMIO_START);
        if dram_at % modulus != l1 % modulus || end(dram_at).is_none() || end(l1).is_none() {
            return Err(RequestError::Alignment);
        }
        Ok(DramMove {
            dram_hi: Endpoint {
                x: at.x(),
                y: at.y(),
                addr: 0,
            }
            .hi(),
            dram_at,
            me_hi: Endpoint {
                x: me.0,
                y: me.1,
                addr: 0,
            }
            .hi(),
            l1,
            len,
            write,
            tag: (txn.0 as u32) << 10,
        })
    }

    /// [`Command::registers`] for a move of at most one request.
    #[allow(clippy::too_many_arguments)]
    fn single(
        range: crate::dram::DramRange,
        port: u8,
        l1: u32,
        write: bool,
        me: (u8, u8),
        txn: TxnId,
        niu: Niu,
    ) -> Result<[(u64, u32); 10], RequestError> {
        let m = Self::new(range, port, l1, write, me, txn, niu)?;
        if m.len > MAX_REQUEST_BYTES {
            return Err(RequestError::Length);
        }
        Ok(m.request(0, m.len))
    }

    /// The move's NIU requests, in order: `MAX_REQUEST_BYTES` each, the
    /// last short.
    #[inline(always)]
    pub fn requests(self) -> impl Iterator<Item = [(u64, u32); 10]> {
        (0..self.len)
            .step_by(MAX_REQUEST_BYTES as usize)
            .map(move |done| self.request(done, (self.len - done).min(MAX_REQUEST_BYTES)))
    }

    /// The move's NIU requests as [`DramRequest`]s, in order:
    /// `MAX_REQUEST_BYTES` each, the last short. The values the issuing
    /// core writes, without the register array -- which the mover would
    /// otherwise build on its stack and read back for every request.
    #[inline(always)]
    pub fn words(self) -> impl Iterator<Item = DramRequest> {
        (0..self.len)
            .step_by(MAX_REQUEST_BYTES as usize)
            .map(move |done| self.word(done, (self.len - done).min(MAX_REQUEST_BYTES)))
    }

    #[inline(always)]
    fn word(&self, done: u32, n: u32) -> DramRequest {
        let (targ_hi, targ, ret_hi, ret, ctrl) = if self.write {
            (
                self.me_hi,
                self.l1 + done,
                self.dram_hi,
                self.dram_at + done,
                CMD_WR,
            )
        } else {
            (
                self.dram_hi,
                self.dram_at + done,
                self.me_hi,
                self.l1 + done,
                CMD_RD,
            )
        };
        DramRequest {
            targ,
            targ_hi,
            ret,
            ret_hi,
            tag: self.tag,
            ctrl: ctrl | RESP_MARKED | STATIC_VC_1,
            len: n,
        }
    }

    /// The registers for `n` bytes from `done` into the move.
    #[inline(always)]
    fn request(&self, done: u32, n: u32) -> [(u64, u32); 10] {
        self.word(done, n).registers()
    }
}

/// The host-connected PCIe tile on a p150 board (PCIe 0), translated, as
/// `ethdump.c:440`'s `BH_PCIE_XY` names it: where a tile's NoC reaches host
/// memory (`PCIExpressTile/README.md`, "NoC to Host").
pub const PCIE_HOST: (u8, u8) = (19, 24);

/// One request of a [`HostMove`]: [`DramRequest`]'s registers with the
/// target's and the return's high address words, which a host address
/// fills.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct HostRequest {
    pub targ: u32,
    pub targ_mid: u32,
    pub targ_hi: u32,
    pub ret: u32,
    pub ret_mid: u32,
    pub ret_hi: u32,
    pub tag: u32,
    pub ctrl: u32,
    pub len: u32,
}

/// A move between this tile's L1 and host memory at the PCIe tile
/// ([`crate::dm::op::HOST_READ`]): its requests, `MAX_REQUEST_BYTES` each,
/// on static VC 1 as every other request. The caller checked it
/// (`crate::dm::Entry::decode`): the host address in a host window, not
/// crossing a 4 GiB boundary, congruent with `l1`.
#[derive(Copy, Clone, Debug)]
pub struct HostMove {
    pub host_lo: u32,
    pub host_hi: u32,
    pub l1: u32,
    pub len: u32,
    pub write: bool,
    pub me: (u8, u8),
    pub txn: TxnId,
}

impl HostMove {
    pub fn words(self) -> impl Iterator<Item = HostRequest> {
        let pcie = Endpoint {
            x: PCIE_HOST.0,
            y: PCIE_HOST.1,
            addr: 0,
        }
        .hi();
        let me = Endpoint {
            x: self.me.0,
            y: self.me.1,
            addr: 0,
        }
        .hi();
        (0..self.len)
            .step_by(MAX_REQUEST_BYTES as usize)
            .map(move |done| {
                let n = (self.len - done).min(MAX_REQUEST_BYTES);
                let (host, l1) = (self.host_lo + done, self.l1 + done);
                let (targ, targ_mid, targ_hi, ret, ret_mid, ret_hi, ctrl) = if self.write {
                    (l1, 0, me, host, self.host_hi, pcie, CMD_WR)
                } else {
                    (host, self.host_hi, pcie, l1, 0, me, CMD_RD)
                };
                HostRequest {
                    targ,
                    targ_mid,
                    targ_hi,
                    ret,
                    ret_mid,
                    ret_hi,
                    tag: (self.txn.0 as u32) << 10,
                    ctrl: ctrl | RESP_MARKED | STATIC_VC_1,
                    len: n,
                }
            })
    }
}

pub(crate) fn check_copy(src: u32, dst: u32, len: u32) -> Result<(), RequestError> {
    if len == 0 || len > MAX_REQUEST_BYTES {
        return Err(RequestError::Length);
    }
    if src >= MMIO_START || dst >= MMIO_START || src % 16 != dst % 16 {
        return Err(RequestError::Alignment);
    }
    Ok(())
}

#[cfg(test)]
mod in_flight_tests {
    use super::*;

    /// A transaction ID's counter: up on each issue, down as requests
    /// complete, here in a pseudo-random order and pace.
    struct Niu {
        outstanding: u32,
        peak: u32,
        reads: u32,
        seed: u32,
    }

    impl Niu {
        fn complete_some(&mut self) {
            self.seed ^= self.seed << 13;
            self.seed ^= self.seed >> 17;
            self.seed ^= self.seed << 5;
            let done = self.seed % 4;
            self.outstanding = self.outstanding.saturating_sub(done);
        }
    }

    #[test]
    fn the_counter_never_passes_the_cap_and_is_never_read_under_it() {
        for cap in [1u32, 2, 7, 128, 0] {
            let mut f = InFlight::new();
            f.set_cap(cap);
            let mut niu = Niu {
                outstanding: 0,
                peak: 0,
                reads: 0,
                seed: 0x1234_5678 | cap,
            };
            let mut stalls = 0;
            for i in 0..100_000u32 {
                let reads_before = niu.reads;
                let full = f.before_issue(|| {
                    niu.reads += 1;
                    niu.complete_some();
                    niu.outstanding as u8
                });
                stalls += u32::from(full > 0);
                if niu.reads == reads_before {
                    assert!(niu.outstanding < f.cap() as u32, "issued at the cap unread");
                }
                niu.outstanding += 1;
                f.after_issue();
                niu.peak = niu.peak.max(niu.outstanding);
                if i % 1000 == 999 {
                    while niu.outstanding > 0 {
                        niu.complete_some();
                    }
                    f.drained();
                }
            }
            assert!(
                niu.peak <= f.cap() as u32,
                "cap {}: peak {}",
                f.cap(),
                niu.peak
            );
            assert!(niu.peak < 256);
            assert!(stalls > 0, "cap {}: the throttle never engaged", f.cap());
        }
    }

    #[test]
    fn under_the_cap_there_is_no_read() {
        let mut f = InFlight::new();
        for _ in 0..MAX_IN_FLIGHT {
            assert_eq!(f.before_issue(|| panic!("read under the cap")), 0);
            f.after_issue();
        }
        assert!(f.at_cap());
        // At the cap the counter is read; room already there is no stall.
        assert_eq!(f.before_issue(|| 3), 0);
        assert!(!f.at_cap());
        f.drained();
        assert!(!f.at_cap());
    }

    #[test]
    fn try_room_reads_only_at_the_cap_and_never_waits() {
        let mut f = InFlight::new();
        f.set_cap(2);
        assert!(f.try_room(|| panic!("read with room")));
        f.after_issue();
        f.after_issue();
        // At the cap: one read; still full is no room, and no wait.
        assert!(!f.try_room(|| 2));
        assert!(f.at_cap());
        // One completed: room for one.
        assert!(f.try_room(|| 1));
        assert_eq!(f.room(), 1);
    }

    #[test]
    fn a_cap_changed_in_flight_counts_what_is_in_flight() {
        let mut f = InFlight::new();
        f.set_cap(2);
        f.after_issue();
        f.after_issue();
        // Raised with two in flight: the next issue reads the counter, and the new cap leaves
        // six of eight -- not a refilled eight on top of the two.
        f.set_cap_in_flight(8);
        assert!(f.at_cap());
        assert_eq!(f.before_issue(|| 2), 0);
        assert_eq!(f.room(), 6);
        // Lowered below what is in flight: the next issue waits until it is under the cap.
        f.set_cap_in_flight(2);
        let mut seen = [3u8, 2, 1].into_iter();
        assert_eq!(f.before_issue(|| seen.next().unwrap()), 2);
        assert_eq!(f.room(), 1);
    }

    #[test]
    fn caps_clamp() {
        let mut f = InFlight::new();
        assert_eq!(f.cap(), MAX_IN_FLIGHT, "new() is the default cap");
        f.set_cap(0);
        assert_eq!(f.cap(), MAX_IN_FLIGHT);
        f.set_cap(1000);
        assert_eq!(f.cap(), MAX_IN_FLIGHT);
        f.set_cap(1);
        assert_eq!(f.cap(), 1);
    }
}

#[cfg(test)]
mod tests;
