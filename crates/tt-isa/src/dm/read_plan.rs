//! RISCV B's fast path for a plain read: an entry made into its one NoC request.

use super::*;
use crate::dram::Dram;

/// RISCV B's plain GDDR reads of one request each, made into that request in one step from
/// what a list's reads share: the chip's channels, this tile, and the transaction ID. The checks
/// are [`Descriptor::decode`]'s and [`crate::noc::niu::DramMove::new`]'s for a read on NoC #0,
/// with the port B's NoC owns ([`crate::dram::DramChannel::port_for`]); the request is that
/// move's only one, word for word, and a refusal is the code the mover gives the same entry
/// (`DramMove`'s refusals are [`error::ALIGNMENT`] there). What it does not make (not a `READ`,
/// no bytes, or more than one request) it leaves to that path.
///
/// A matmul block's gather issues one such read a tile; through the path that decodes each into
/// a [`Descriptor`] and a `DramMove` first it cost ~386 cycles a 2,112-byte tile on card 0,
/// against ~99 for a host-encoded read in a tight loop (`silicon_bench_memory::mover_gather_rate`,
/// roadmap W2: a multicast sender's strip).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ReadPlan {
    usable: u8,
    me_hi: u32,
    tag: u32,
}

impl ReadPlan {
    /// The plan for reads issued by the tile at `me` under `txn`, on a chip whose usable channels
    /// are `usable`'s bits.
    pub const fn new(usable: u32, me: (u8, u8), txn: crate::noc::niu::TxnId) -> Self {
        ReadPlan {
            usable: usable as u8,
            me_hi: crate::noc::niu::Endpoint {
                x: me.0,
                y: me.1,
                addr: 0,
            }
            .hi(),
            tag: (txn.index() as u32) << 10,
        }
    }

    /// `e`'s request, or `None` for an entry this does not make (the general path makes it, or
    /// refuses it), or the code the mover refuses `e` with.
    #[inline(always)]
    pub fn request(&self, e: &[u32; 8]) -> Result<Option<crate::noc::niu::DramRequest>, u32> {
        let [what, channel, port, offset, l1, len, ..] = *e;
        if what != op::READ {
            return Ok(None);
        }
        self.read(channel, port, offset, l1, len)
    }

    /// [`ReadPlan::request`] of `[op::READ, channel, port, offset, l1, len, 0, 0]`, from its words
    /// (`record::Sink::read`).
    #[inline(always)]
    pub fn read(
        &self,
        channel: u32,
        port: u32,
        offset: u32,
        l1: u32,
        len: u32,
    ) -> Result<Option<crate::noc::niu::DramRequest>, u32> {
        use crate::noc::niu::{self, Niu};
        if len == 0 || len > niu::MAX_REQUEST_BYTES {
            return Ok(None);
        }
        // `Descriptor::decode`'s checks, in its order.
        if port >= crate::dram::PORTS as u32 {
            return Err(error::PORT);
        }
        let channel = match u8::try_from(channel)
            .ok()
            .and_then(|c| Dram::from_usable_mask(self.usable).channel(c))
        {
            Some(c) if offset as u64 + len as u64 <= crate::dram::CHANNEL_BYTES => c,
            _ => return Err(error::RANGE),
        };
        if (offset ^ l1) as u64 % crate::dram::ALIGN != 0
            || l1 as u64 + len as u64 > crate::tensix::L1_SIZE
        {
            return Err(error::ALIGNMENT);
        }
        // `DramMove::new`'s, on the port B's NoC owns: the endpoint always exists, and both
        // ends lie below `MMIO_START` (a channel's bytes and L1 both do).
        let at = match channel.endpoint(Niu::Noc0, channel.port_for(Niu::Noc0, port as u8)) {
            Some(at) => at,
            None => return Err(error::ALIGNMENT),
        };
        Ok(Some(niu::DramRequest {
            targ: offset,
            targ_hi: niu::Endpoint {
                x: at.x(),
                y: at.y(),
                addr: 0,
            }
            .hi(),
            ret: l1,
            ret_hi: self.me_hi,
            tag: self.tag,
            ctrl: niu::CMD_RD | niu::RESP_MARKED | niu::STATIC_VC_1,
            len,
        }))
    }

    /// The endpoint words of every channel and port this plan reads through ([`ReadTable`],
    /// its chip's alone): made once, then each read is [`ReadPlan::read_from`].
    pub fn table(&self) -> ReadTable {
        ReadTable::new(self.usable as u32)
    }

    /// [`ReadPlan::read`], word for word and refusal for refusal, its endpoint looked up in
    /// `table`, which is this plan's chip's ([`ReadPlan::table`]; any tile's, any ID's: a table
    /// holds only the chip's endpoints).
    #[inline(always)]
    pub fn read_from(
        &self,
        table: &ReadTable,
        channel: u32,
        port: u32,
        offset: u32,
        l1: u32,
        len: u32,
    ) -> Result<Option<crate::noc::niu::DramRequest>, u32> {
        use crate::noc::niu;
        if len == 0 || len > niu::MAX_REQUEST_BYTES {
            return Ok(None);
        }
        if port >= crate::dram::PORTS as u32 {
            return Err(error::PORT);
        }
        let hi = match table.hi.get(channel as usize) {
            Some(ports) if offset as u64 + len as u64 <= crate::dram::CHANNEL_BYTES => {
                ports[port as usize]
            }
            _ => return Err(error::RANGE),
        };
        if hi == 0 {
            return Err(error::RANGE);
        }
        if (offset ^ l1) as u64 % crate::dram::ALIGN != 0
            || l1 as u64 + len as u64 > crate::tensix::L1_SIZE
        {
            return Err(error::ALIGNMENT);
        }
        Ok(Some(niu::DramRequest {
            targ: offset,
            targ_hi: hi,
            ret: l1,
            ret_hi: self.me_hi,
            tag: self.tag,
            ctrl: niu::CMD_RD | niu::RESP_MARKED | niu::STATIC_VC_1,
            len,
        }))
    }

    /// [`ReadPlan::read`]'s request without its range and alignment checks: a timing probe's
    /// ([`PROBE_GATHER`]), for a record the host made. The endpoint is still the one B's NoC
    /// owns (`DramChannel::port_for`, SYS-1419: a read through the other NoC's endpoint can
    /// hang); a channel the chip lacks gives `None`.
    #[inline(always)]
    pub fn read_unchecked(
        &self,
        channel: u32,
        port: u32,
        offset: u32,
        l1: u32,
        len: u32,
    ) -> Option<crate::noc::niu::DramRequest> {
        use crate::noc::niu::{self, Niu};
        let c = Dram::from_usable_mask(self.usable).channel(channel as u8)?;
        let at = c.endpoint(Niu::Noc0, c.port_for(Niu::Noc0, port as u8))?;
        Some(niu::DramRequest {
            targ: offset,
            targ_hi: niu::Endpoint {
                x: at.x(),
                y: at.y(),
                addr: 0,
            }
            .hi(),
            ret: l1,
            ret_hi: self.me_hi,
            tag: self.tag,
            ctrl: niu::CMD_RD | niu::RESP_MARKED | niu::STATIC_VC_1,
            len,
        })
    }
}

/// A chip's read endpoints, looked up once ([`ReadTable::new`], [`ReadPlan::table`]):
/// `hi[channel][port]` the request's target word through the port B's NoC owns, 0 for a channel
/// the chip lacks. It depends on the chip's usable channels alone, so RISCV B makes one at start
/// and keeps it in local data RAM, and every record's reads look their endpoints up in it in
/// place ([`ReadPlan::read_from`]). All zeros is the table of a chip with no channels, which
/// refuses every read.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ReadTable {
    hi: [[u32; crate::dram::PORTS as usize]; crate::dram::CHANNELS as usize],
    usable: u32,
}

impl ReadTable {
    /// The table of a chip with no usable channels: every read refused.
    pub const EMPTY: ReadTable = ReadTable {
        hi: [[0; crate::dram::PORTS as usize]; crate::dram::CHANNELS as usize],
        usable: 0,
    };

    /// The endpoints of a chip whose usable channels are `usable`'s bits.
    pub fn new(usable: u32) -> ReadTable {
        use crate::noc::niu::{self, Niu};
        let mut hi = [[0u32; crate::dram::PORTS as usize]; crate::dram::CHANNELS as usize];
        let dram = Dram::from_usable_mask(usable as u8);
        for (c, ports) in hi.iter_mut().enumerate() {
            let Some(channel) = dram.channel(c as u8) else {
                continue;
            };
            for (port, word) in ports.iter_mut().enumerate() {
                if let Some(at) =
                    channel.endpoint(Niu::Noc0, channel.port_for(Niu::Noc0, port as u8))
                {
                    // Never zero: an endpoint's coordinates are not both zero.
                    *word = niu::Endpoint {
                        x: at.x(),
                        y: at.y(),
                        addr: 0,
                    }
                    .hi();
                }
            }
        }
        ReadTable { hi, usable }
    }

    /// The usable channels this table was made for.
    #[inline(always)]
    pub fn usable(&self) -> u32 {
        self.usable
    }
}
