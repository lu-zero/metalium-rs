//! Entries that move bytes between tiles' L1: single writes, reads and multicasts.

/// `WRITE_L1`: a Tensix coordinate, both ranges in `DATA` and congruent mod 16, at most one
/// request, the reserved words zero; and only NC runs it.
#[test]
fn an_l1_write_decodes_only_whole_and_only_on_nc() {
    use super::*;
    let to = crate::l1::LISTED.end as u32 - 4096;
    let good = [op::WRITE_L1, 4, 4, to, 0x4_0010, 4096, 0, 0];
    assert_eq!(
        Entry::decode(0xFF, [op::WRITE_L1, 4, 4, to + 16, 0x4_0010, 64, 0, 0]),
        Ok(Entry::L1Write {
            x: 4,
            y: 4,
            to: to + 16,
            from: 0x4_0010,
            len: 64
        })
    );
    let with = |k: usize, v: u32| {
        let mut e = good;
        e[k] = v;
        Entry::decode(0xFF, e)
    };
    assert!(matches!(
        Entry::decode(0xFF, good),
        Ok(Entry::L1Write { .. })
    ));
    assert_eq!(with(1, 8), Err(error::RANGE), "the non-memory column");
    assert_eq!(with(1, 9), Err(error::RANGE), "a DRAM column");
    assert_eq!(with(2, 1), Err(error::RANGE), "above the Tensix rows");
    assert_eq!(with(1, 64), Err(error::RANGE), "past six bits");
    assert_eq!(with(5, 0), Err(error::LENGTH));
    assert_eq!(with(5, 16384 + 16), Err(error::LENGTH));
    assert_eq!(with(6, 1), Err(error::LENGTH), "a reserved word");
    assert_eq!(
        with(3, to + 8),
        Err(error::ALIGNMENT),
        "not congruent mod 16"
    );
    assert_eq!(with(3, 0x1_0000), Err(error::ALIGNMENT), "below DATA");
    assert_eq!(
        with(3, crate::l1::LISTED.end as u32 - 64),
        Err(error::ALIGNMENT),
        "past what a list may name"
    );
    assert!(Mover::NC.permits(op::WRITE_L1));
    assert!(!Mover::B.permits(op::WRITE_L1));
}

/// `READ_L1`: the remote address third and the local fourth, otherwise `WRITE_L1`'s checks;
/// any Tensix tile, not only the reader's own; and only B runs it.
#[test]
fn an_l1_read_decodes_only_whole_and_only_on_b() {
    use super::*;
    let from = crate::l1::LISTED.end as u32 - 4096;
    let good = [op::READ_L1, 5, 4, from, 0x4_0010, 4096, 0, 0];
    assert_eq!(
        Entry::decode(0xFF, [op::READ_L1, 5, 4, from + 16, 0x4_0010, 64, 0, 0]),
        Ok(Entry::L1Read {
            x: 5,
            y: 4,
            from: from + 16,
            to: 0x4_0010,
            len: 64
        })
    );
    let with = |k: usize, v: u32| {
        let mut e = good;
        e[k] = v;
        Entry::decode(0xFF, e)
    };
    assert!(matches!(
        Entry::decode(0xFF, good),
        Ok(Entry::L1Read { .. })
    ));
    assert_eq!(with(1, 8), Err(error::RANGE), "the non-memory column");
    assert_eq!(with(1, 9), Err(error::RANGE), "a DRAM column");
    assert_eq!(with(2, 1), Err(error::RANGE), "above the Tensix rows");
    assert_eq!(with(1, 64), Err(error::RANGE), "past six bits");
    assert_eq!(with(5, 0), Err(error::LENGTH));
    assert_eq!(with(5, 16384 + 16), Err(error::LENGTH));
    assert_eq!(with(7, 1), Err(error::LENGTH), "a reserved word");
    assert_eq!(
        with(3, from + 8),
        Err(error::ALIGNMENT),
        "not congruent mod 16"
    );
    assert_eq!(
        with(3, 0x1_0000),
        Err(error::ALIGNMENT),
        "the remote side below DATA"
    );
    assert_eq!(
        with(4, 0x1_0010),
        Err(error::ALIGNMENT),
        "the local side below DATA"
    );
    assert_eq!(
        with(4, crate::l1::LISTED.end as u32 - 48),
        Err(error::ALIGNMENT),
        "the local side past what a list may name"
    );
    assert!(Mover::B.permits(op::READ_L1));
    assert!(!Mover::NC.permits(op::READ_L1));
}

/// `WRITE_L1_MCAST`: a rectangle of Tensix geometry, `start <= end`, no non-memory or DRAM
/// column inside it; the ranges as `WRITE_L1`'s; and only NC runs it.
#[test]
fn a_multicast_sets_a_credit_word_only_whole_and_only_from_one() {
    use super::*;
    let mc = |to: u32, from: u32, len: u32| {
        Entry::decode(
            0xFF,
            [
                op::WRITE_L1_MCAST,
                mcast_corners((1, 2), (3, 2)),
                0,
                to,
                from,
                len,
                0,
                0,
            ],
        )
    };
    let (w0, w3) = (credit_word(0), credit_word(3));
    assert_eq!(
        mc(w0, w0, 16),
        Ok(Entry::L1Multicast {
            start: (1, 2),
            end: (3, 2),
            to: w0,
            from: w0,
            len: 16,
            run: false,
        })
    );
    assert_eq!(mc(w3, w0, 16).map(|_| ()), Ok(()));
    // Not a whole word, not word-aligned, from the arena, or past the words: refused.
    assert_eq!(mc(w0, w0, 32), Err(error::ALIGNMENT));
    assert_eq!(mc(w0, w0, 4), Err(error::ALIGNMENT));
    assert_eq!(mc(w0 + 4, w0 + 4, 16), Err(error::ALIGNMENT));
    assert_eq!(mc(w0, 0x4_0000, 16), Err(error::ALIGNMENT));
    assert_eq!(mc(0x4_0000, w0, 16), Err(error::ALIGNMENT));
    let past = credit_word(CREDIT_WORDS - 1) + 16;
    assert_eq!(mc(past, past, 16), Err(error::ALIGNMENT));
}

/// A multicast entry may move a strip of up to [`MCAST_LEN_MAX`] bytes (NC issues it as
/// requests of at most 16 KiB), its whole range inside the listed window; past either, refused.
#[test]
fn a_multicast_moves_a_strip_of_requests_in_one_entry() {
    use super::*;
    let base = crate::l1::LISTED.base as u32;
    let mc = |to: u32, from: u32, len: u32| {
        Entry::decode(
            0xFF,
            [
                op::WRITE_L1_MCAST,
                mcast_corners((1, 2), (7, 2)),
                0,
                to,
                from,
                len,
                MCAST_RUN_ACKS,
                0,
            ],
        )
    };
    let half = MCAST_LEN_MAX;
    assert!(matches!(
        mc(base + half, base, half),
        Ok(Entry::L1Multicast { len, run: true, .. }) if len == MCAST_LEN_MAX
    ));
    assert_eq!(mc(base + 135_168, base, 135_168).map(|_| ()), Ok(()));
    assert_eq!(
        mc(base + 2 * half, base, half + 16),
        Err(error::LENGTH),
        "past the most an entry moves"
    );
    let end = crate::l1::LISTED.end as u32;
    assert_eq!(
        mc(end - half + 16, base, half),
        Err(error::ALIGNMENT),
        "its range past the listed window"
    );
}

#[test]
fn a_multicast_decodes_only_over_tensix_columns() {
    use super::*;
    let to = crate::l1::LISTED.end as u32 - 4096;
    let mc = |s: (u8, u8), e: (u8, u8), len: u32| {
        Entry::decode(
            0xFF,
            [
                op::WRITE_L1_MCAST,
                mcast_corners(s, e),
                0,
                to,
                0x4_0000,
                len,
                0,
                0,
            ],
        )
    };
    assert_eq!(
        mc((1, 2), (7, 11), 64),
        Ok(Entry::L1Multicast {
            start: (1, 2),
            end: (7, 11),
            to,
            from: 0x4_0000,
            len: 64,
            run: false,
        })
    );
    assert_eq!(mc((10, 2), (14, 11), 4096).map(|_| ()), Ok(()));
    let flagged = |w6: u32| {
        Entry::decode(
            0xFF,
            [
                op::WRITE_L1_MCAST,
                mcast_corners((1, 2), (2, 2)),
                0,
                to,
                0x4_0000,
                64,
                w6,
                0,
            ],
        )
    };
    assert!(matches!(
        flagged(MCAST_RUN_ACKS),
        Ok(Entry::L1Multicast { run: true, .. })
    ));
    assert_eq!(
        flagged(2),
        Err(error::LENGTH),
        "a bit word 6 does not define"
    );
    assert_eq!(flagged(MCAST_RUN_ACKS | 1 << 31), Err(error::LENGTH));
    assert_eq!(
        mc((7, 2), (10, 2), 64),
        Err(error::RANGE),
        "across columns 8 and 9"
    );
    assert_eq!(
        mc((0, 2), (3, 2), 64),
        Err(error::RANGE),
        "from the DRAM column"
    );
    assert_eq!(
        mc((3, 1), (3, 4), 64),
        Err(error::RANGE),
        "above the Tensix rows"
    );
    assert_eq!(mc((4, 4), (3, 4), 64), Err(error::RANGE), "reversed");
    assert_eq!(mc((3, 4), (4, 4), 0), Err(error::LENGTH));
    assert!(Mover::NC.permits(op::WRITE_L1_MCAST));
    assert!(!Mover::B.permits(op::WRITE_L1_MCAST));
}
