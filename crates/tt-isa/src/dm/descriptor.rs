//! A GDDR move's descriptor, decoded and checked: a [`op::READ`] or an [`op::WRITE`].

use super::*;
use crate::dram::{Dram, DramRange};

/// A descriptor, as both sides see it.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Descriptor {
    pub op: u32,
    pub range: DramRange,
    pub port: u8,
    pub l1: u32,
}

impl Descriptor {
    /// Decode the raw words the mover reads, against the chip's `usable` mask.
    /// Everything the mover does starts here, so every refusal is here too.
    pub fn decode(
        usable: u32,
        op: u32,
        channel: u32,
        port: u32,
        offset: u32,
        l1: u32,
        len: u32,
    ) -> Result<Self, u32> {
        if op != op::READ && op != op::WRITE {
            return Err(error::OP);
        }
        // (`op::LIST` is dispatched before a descriptor is decoded.)
        if len == 0 {
            return Err(error::LENGTH);
        }
        if port >= crate::dram::PORTS as u32 {
            return Err(error::PORT);
        }
        let dram = Dram::from_usable_mask(usable as u8);
        let range = u8::try_from(channel)
            .ok()
            .and_then(|c| dram.channel(c))
            .and_then(|c| c.range(offset as u64, len as u64))
            .ok_or(error::RANGE)?;
        let modulus = if op == op::READ {
            crate::dram::ALIGN
        } else {
            16
        };
        let l1_end = l1 as u64 + len as u64;
        if (offset as u64) % modulus != (l1 as u64) % modulus || l1_end > crate::tensix::L1_SIZE {
            return Err(error::ALIGNMENT);
        }
        Ok(Descriptor {
            op,
            range,
            port: port as u8,
            l1,
        })
    }
}
