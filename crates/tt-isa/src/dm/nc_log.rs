//! RISCV NC's entry log, in a `profile` image ([`super::nc::LOG`]): when B has armed it for a pair
//! ([`super::trace_mode::NC_LOG`]), NC records when it began each entry of the pair's writer section, so
//! the host can tell what a writer waited for, entry by entry, without the timestamper (whose
//! stream is B's). Word 0 is the record words used after the header, word 1 the records that did
//! not fit; the host zeroes both when it reads the log (`tt_kernels::session`).
//!
//! A record is one word, a tag ([`tag`]: a kind in bits 4..8 and an argument in bits 0..4) in bits
//! 24..32 and bits [`CLOCK_SHIFT`].. of the tile's counter in bits 0..24, so 2^26 cycles (~50 ms)
//! pass before the field wraps. An [`ANCHOR`] is followed by one more word, the counter's low
//! word, from which the host places the records after it: one starts each list NC runs with the
//! log armed, and another comes before any record more than [`REANCHOR_CYCLES`] after the last.
//! A record's entry ends where the next record begins. Consecutive records of one tag that
//! [`coalesces`] keep only the first.

/// The first word of the records.
pub const HEADER_WORDS: u32 = 2;
/// The counter's bits a record drops.
pub const CLOCK_SHIFT: u32 = 2;
/// The bits of a record's time.
pub const CLOCK_MASK: u32 = (1 << 24) - 1;
/// Cycles after the last record past which NC anchors again: half the field's span.
pub const REANCHOR_CYCLES: u32 = 1 << (24 + CLOCK_SHIFT - 1);

/// A list began (argument 0), or a record would have come too long after the last (1): the
/// next word is the counter's low word.
pub const ANCHOR: u32 = 0;
/// A `CB` entry; the argument is `stream << 2 | action` (`crate::dataflow::Stream`, `Action`).
pub const CB: u32 = 1;
/// A `WAIT_CREDIT`; the argument its word ([`super::credit_index`]).
pub const WAIT_CREDIT: u32 = 2;
/// A `CREDIT`; the argument its word on the target ([`super::credit_index`]).
pub const CREDIT: u32 = 3;
/// `WRITE_L1_MCAST` requests: one of a run (`MCAST_RUN_ACKS`), argument 0; a lone one (a
/// credit word's copy), 1.
pub const MCAST: u32 = 4;
/// Counting a multicast run's acknowledgements, before an entry not of it or at a list's end.
pub const SETTLE: u32 = 5;
/// A write: `WRITE`, `WRITE_L1` or a write record (a scatter).
pub const WRITE: u32 = 6;
/// Any other entry.
pub const OTHER: u32 = 7;
/// The list's end: its writes landed.
pub const END: u32 = 15;

/// A record's tag.
pub const fn tag(kind: u32, arg: u32) -> u32 {
    (kind & 0xf) << 4 | (arg & 0xf)
}

/// A record: `tag` at the counter's low word `clock`.
pub const fn record(tag: u32, clock: u32) -> u32 {
    tag << 24 | ((clock >> CLOCK_SHIFT) & CLOCK_MASK)
}

/// A record's tag.
pub const fn tag_of(record: u32) -> u32 {
    record >> 24
}

/// A tag's kind.
pub const fn kind(tag: u32) -> u32 {
    tag >> 4
}

/// A tag's argument.
pub const fn arg(tag: u32) -> u32 {
    tag & 0xf
}

/// Whether a record of `tag` straight after one of the same tag is left out: the requests of
/// one multicast or one scatter, and other entries; never a credit or a wait.
pub const fn coalesces(tag: u32) -> bool {
    matches!(kind(tag), MCAST | WRITE | OTHER)
}

/// The tag NC logs for an entry whose first words are `w`.
pub const fn tag_for(w: &[u32; 8]) -> u32 {
    use super::{op, record};
    match w[0] {
        op::CB => tag(CB, (w[1] & 3) << 2 | (w[2] & 3)),
        op::WAIT_CREDIT => tag(WAIT_CREDIT, super::credit_index(w[1])),
        op::CREDIT => tag(CREDIT, super::credit_index(w[3])),
        op::WRITE_L1_MCAST => tag(MCAST, (w[6] != super::MCAST_RUN_ACKS) as u32),
        op::WRITE | op::WRITE_L1 => tag(WRITE, 0),
        o if matches!(record::direction(o), Some(record::Direction::Write)) => tag(WRITE, 0),
        _ => tag(OTHER, 0),
    }
}
