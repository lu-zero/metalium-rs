//! Why a mover refused a descriptor, an entry or a record: the code in [`super::ERROR`] or [`super::QUEUE_ERROR`].

pub const NONE: u32 = 0;
/// An op that is neither read nor write.
pub const OP: u32 = 1;
/// A channel the chip does not report usable, or a range past its extent.
pub const RANGE: u32 = 2;
/// A port beyond the channel's three.
pub const PORT: u32 = 3;
/// DRAM and L1 addresses not congruent mod 64 (read, `dram::ALIGN`) or 16
/// (write), or an L1 range outside L1.
pub const ALIGNMENT: u32 = 4;
/// Zero bytes.
pub const LENGTH: u32 = 5;
/// A role panicked while running an [`super::op::KERNEL`] entry.
pub const ROLE: u32 = 6;
/// A [`super::op::KERNEL`] entry with generation zero.
pub const GENERATION: u32 = 7;
/// A [`super::op::KERNEL`] entry naming a program outside the program
/// cache, misaligned, or longer than a program may be.
pub const PROGRAM: u32 = 8;
/// The tile's other mover has stopped on an error or panicked, or is not
/// idle when a packet needs it.
pub const PEER: u32 = 9;
/// An entry or record the mover's direction does not run: a GDDR write on
/// RISCV B, which only reads (`Mover::permits`).
pub const DIRECTION: u32 = 10;
/// A native operation rejected a logical input: a division by zero, or an index outside
/// its table (an indexed copy's or a row lookup's).
pub const DOMAIN: u32 = 11;
// 12 is retired, never to be reused: a host-encoded read that failed the card's checksum
// (`ENCODED`), deleted on 2026-11-28 with the fast read mode.
/// A tensor reference in a layout its record does not read: a weight laid by column
/// ([`super::record::REF_BY_COLUMN`]) anywhere but a [`super::record::GATHER`], or a reader's
/// L1 order by column ([`super::record::REF_L1_BY_COLUMN`]) on what cannot take it.
pub const LAYOUT: u32 = 13;
/// A wait for the mover's own multicasts' write acknowledgements (NC's run of
/// [`super::op::WRITE_L1_MCAST`]s, B's last barrier release) cancelled through the streams'
/// abort word before they all arrived: `super::ACK_WAIT` names what it waited for.
pub const ACKS: u32 = 14;

/// A code's name, for reports.
pub const fn name(code: u32) -> &'static str {
    match code {
        NONE => "none",
        OP => "OP",
        RANGE => "RANGE",
        PORT => "PORT",
        ALIGNMENT => "ALIGNMENT",
        LENGTH => "LENGTH",
        ROLE => "ROLE",
        GENERATION => "GENERATION",
        PROGRAM => "PROGRAM",
        PEER => "PEER",
        DIRECTION => "DIRECTION",
        DOMAIN => "DOMAIN",
        LAYOUT => "LAYOUT",
        ACKS => "ACKS",
        // A credit wait cancelled by an E1 that took a record or acknowledgement out of
        // sequence (`crate::eth::mover::ABORT_TILE`): the abort word's code is the error.
        crate::eth::mover::ANOMALY_ABORT => "E1 ANOMALY_ABORT",
        _ => "unknown",
    }
}
