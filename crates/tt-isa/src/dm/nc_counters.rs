//! RISCV NC's counter samples, in a `profile` image: for each pair whose writer section B armed
//! NC's entry log for ([`super::trace_mode::NC_LOG`], within B's stamping window), NC reads the tile's
//! wall clock and the counters a table names ([`crate::perf`]) as it takes the pair (`BEGIN`) and
//! once the section's writes have landed, before it reports the pair done (`END`), and logs both
//! in its entry log ([`super::nc_log`]): a record of kind `BEGIN` or `END` whose argument is the reads'
//! count `n`, then the clock's low word, then the `n` values in the table's order.
//!
//! The host writes the table at [`TABLE`] and then a new [`GENERATION`] (0 is off). NC takes up a
//! new generation at the next pair it samples: it checks every access with [`check`] (the
//! [`crate::perf`] allow-lists) before touching any, makes the table's writes once, in order (what
//! arms or stops the banks), and writes [`LOADED`] and [`REFUSED`]. Nothing is sampled under a
//! refused table. The banks then count on: a sample only reads (they can be read while they
//! count), so an op's counts are the differences of its two samples.

/// The table, above what NC's mover uses.
pub const TABLE: u64 = super::nc::END;
/// The most reads a sample makes.
pub const MAX_READS: u32 = 8;
/// The most writes a table makes when it is taken up.
pub const MAX_WRITES: u32 = 16;
/// The host's: the table's generation, 0 for none.
pub const GENERATION: u64 = TABLE;
/// The host's: the reads' count, and the writes' in bits 8 and up ([`counts`]).
pub const COUNTS: u64 = TABLE + 4;
/// The host's: [`MAX_READS`] addresses.
pub const READS: u64 = TABLE + 8;
/// The host's: [`MAX_WRITES`] pairs of an address and a value.
pub const WRITES: u64 = READS + 4 * MAX_READS as u64;
/// NC's: the generation it took up last.
pub const LOADED: u64 = WRITES + 8 * MAX_WRITES as u64;
/// NC's: what [`check`] said of [`LOADED`]'s table, 0 if nothing was refused.
pub const REFUSED: u64 = LOADED + 4;
/// The table's end.
pub const END: u64 = REFUSED + 4;
const _: () = assert!(END <= crate::mailbox::MAILBOX_REGION_END);

/// The kind of the record NC logs as it takes a pair ([`super::nc_log::tag`]).
pub const BEGIN: u32 = 8;
/// The kind of the record NC logs once a pair's writes have landed.
pub const END_KIND: u32 = 9;
/// The host's stamp event (`crate::mailbox::trace`, from `MOVER`) for half of a sample's
/// value: bit 16 of its detail says which half, its low 16 bits hold it.
pub const VALUE_EVENT: u32 = 35;
/// [`REFUSED`] for counts out of range.
pub const BAD_COUNTS: u32 = u32::MAX;

/// The [`COUNTS`] word.
#[inline]
pub const fn counts(reads: u32, writes: u32) -> u32 {
    reads | writes << 8
}

/// Whether a log record of `tag` is a sample ([`BEGIN`] or [`END_KIND`]), and how many values
/// follow its clock word.
#[inline]
pub const fn sample(tag: u32) -> Option<u32> {
    match super::nc_log::kind(tag) {
        BEGIN | END_KIND => Some(super::nc_log::arg(tag)),
        _ => None,
    }
}

/// Registers of a block as a core looks them up, a bit a word: the spans `from..=to` of byte
/// offsets from the block's base.
const fn bits<const N: usize>(spans: &[(u32, u32)]) -> [u32; N] {
    let mut table = [0; N];
    let mut i = 0;
    while i < spans.len() {
        let mut d = spans[i].0;
        while d <= spans[i].1 {
            table[d as usize / 128] |= 1 << (d / 4 % 32);
            d += 4;
        }
        i += 1;
    }
    table
}

/// Whether `table` ([`bits`]) lists the byte offset `d`. Once in a mover's image, which has no
/// room for each list's compares.
#[inline(never)]
const fn listed(table: &[u32], d: u32) -> bool {
    d % 4 == 0
        && (d / 128) < table.len() as u32
        && table[(d / 128) as usize] >> (d / 4 % 32) & 1 == 1
}

/// What [`writable`] lists of the debug registers: each bank's period, mode and control
/// (Threads', Unpack's and Math's lie together, then L1's, then Pack's) and
/// [`crate::perf::L1_MUX`].
const WRITABLE: [u32; 5] = bits(&[(0, 0x20), (0x30, 0x38), (0xF0, 0xF8), (0x218, 0x218)]);

/// What [`readable`] lists of the debug registers: what is [`WRITABLE`], each bank's cycles and
/// count (all five together), [`crate::perf::FEATURE_DISABLE`] and the wall clock.
const READABLE: [u32; 5] = bits(&[
    (0, 0x20),
    (0x30, 0x38),
    (0x68, 0x68),
    (0xF0, 0xF8),
    (0x100, 0x124),
    (0x1F0, 0x1F0),
    (0x1F8, 0x1F8),
    (0x218, 0x218),
]);

/// The NoC counters [`crate::perf::niu::named`] names, a word an index.
const NAMED: [u32; 2] = bits(&[
    (4, 3 * 4),
    (5 * 4, 5 * 4),
    (8 * 4, 8 * 4),
    (16 * 4, 31 * 4),
    (50 * 4, 51 * 4),
]);

/// Whether a table may name `a` among its writes (`write`) or its reads.
#[inline]
pub const fn allowed(a: u32, write: bool) -> bool {
    // The second interface's registers are 0x1_0000 above the first's.
    let n = a.wrapping_sub(crate::perf::niu::counter(0, 0) as u32) & !0x1_0000;
    let table = if write { &WRITABLE } else { &READABLE };
    listed(table, a.wrapping_sub(crate::tensix::DEBUG_REGS_BASE as u32))
        || (!write && listed(&NAMED, n))
}

/// [`crate::perf::may_write`] as a core checks it.
#[inline]
pub const fn writable(a: u32) -> bool {
    allowed(a, true)
}

/// [`crate::perf::may_read`] as a core checks it: the debug registers of [`READABLE`] and the NoC
/// counters named on both interfaces.
#[inline]
pub const fn readable(a: u32) -> bool {
    allowed(a, false)
}

/// A table's check, the same in NC and on the host: 0 if every read is [`readable`] and every
/// write [`writable`], else [`BAD_COUNTS`] or 1 + the index of the first refused (the reads
/// first, then the writes).
#[inline]
pub fn check(counts: u32, reads: &[u32], writes: &[[u32; 2]]) -> u32 {
    let (n, m) = (counts & 0xff, counts >> 8);
    if n == 0 || n > MAX_READS || m > MAX_WRITES {
        return BAD_COUNTS;
    }
    for (i, &r) in reads[..n as usize].iter().enumerate() {
        if !readable(r) {
            return 1 + i as u32;
        }
    }
    for (j, w) in writes[..m as usize].iter().enumerate() {
        if !writable(w[0]) {
            return 1 + n + j as u32;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a core checks is exactly what the allow-lists allow, over the whole debug block and
    /// both NoC interfaces' registers, word by word.
    #[test]
    fn the_lists_are_the_allow_lists() {
        use crate::perf::{may_read, may_write};
        let spans = [
            0xFFB1_2000..0xFFB1_3000u64,
            0xFFB2_0000..0xFFB2_1000,
            0xFFB3_0000..0xFFB3_1000,
        ];
        for span in spans {
            for a in span.step_by(4) {
                let w = a as u32;
                assert_eq!(readable(w), may_read(a), "{a:#x}");
                assert_eq!(writable(w), may_write(a), "{a:#x}");
            }
        }
        // Nowhere else either: every word of the four gigabytes the core could name.
        let mut allowed = 0u32;
        for w in (0..=u32::MAX).step_by(4) {
            if readable(w) {
                allowed += 1;
                assert!(may_read(w.into()), "{w:#x}");
            }
            assert!(!writable(w) || may_write(w.into()), "{w:#x}");
        }
        assert_eq!(allowed, 75);
    }

    #[test]
    fn a_table_is_checked_access_by_access() {
        use crate::perf::{niu, Bank};
        let clock = crate::tensix::timestamper::WALL_CLOCK_L as u32;
        let acks = niu::counter(1, niu::WRITE_ACKS) as u32;
        let r = Bank::Math.regs();
        let arm = [[r.period as u32, 0], [r.control as u32, 1]];
        let reads = [clock, acks];
        assert_eq!(check(counts(2, 2), &reads, &arm), 0);
        // Any address off the lists, read or written, is named by its place.
        let reset = crate::tensix::SOFT_RESET_0 as u32;
        assert_eq!(check(counts(2, 0), &[clock, reset], &[]), 2);
        assert_eq!(check(counts(2, 2), &reads, &[arm[0], [reset, 0]]), 4);
        // A count register may be read, never written.
        assert_eq!(check(counts(1, 1), &[clock], &[[r.count as u32, 0]]), 2);
        for bad in [counts(0, 0), counts(9, 0), counts(1, 17)] {
            assert_eq!(check(bad, &[clock; 9], &[[0; 2]; 17]), BAD_COUNTS);
        }
        assert_eq!(sample(super::super::nc_log::tag(BEGIN, 3)), Some(3));
        assert_eq!(sample(super::super::nc_log::tag(END_KIND, 8)), Some(8));
        assert_eq!(
            sample(super::super::nc_log::tag(super::super::nc_log::WRITE, 0)),
            None
        );
    }
}
