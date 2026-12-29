//! The contiguous-weight probe's rewrite (`docs/guide/matmul.md`).

/// [`super::contiguous_b_reads`]: a weight stream's span moved to plain reads covers its slots
/// exactly, front to back, in one channel, each read congruent mod 64, the last shorter; and
/// what would leave the listed L1, break the congruence or misname an entry is refused.
#[test]
fn a_contiguous_weight_stream_tiles_its_slots_exactly() {
    use super::contiguous_b_reads;
    use tt_isa::dm::op;
    let (b_at, slot) = (0x2_0000u32, 2112u64);
    for (kt, cols, entry) in [
        (64u64, 2u64, 16_384u32),
        (64, 1, 2112),
        (13, 3, 65_536),
        (1, 1, 64),
    ] {
        let bytes = kt * cols * slot;
        let (ch, off) = (5u32, 0x40_0000u64);
        let reads = contiguous_b_reads(b_at, bytes, (ch, off), entry).unwrap();
        let what = format!("{kt} x {cols} slots in {entry}-byte reads");
        assert_eq!(reads.len() as u64, bytes.div_ceil(entry as u64), "{what}");
        let mut at = 0u64;
        for (i, r) in reads.iter().enumerate() {
            assert_eq!(
                [r[0], r[1], r[2]],
                [op::READ, ch, (i % 3) as u32],
                "{what}: read {i}"
            );
            assert_eq!(r[3] as u64, off + at, "{what}: read {i}'s GDDR offset");
            assert_eq!(r[4] as u64, b_at as u64 + at, "{what}: read {i}'s slot");
            assert_eq!(
                r[3] as u64 % 64,
                r[4] as u64 % 64,
                "{what}: read {i} congruent"
            );
            assert!(r[5] > 0 && r[5] <= entry, "{what}: read {i}'s length");
            assert_eq!([r[6], r[7]], [0, 0]);
            at += r[5] as u64;
        }
        assert_eq!(at, bytes, "{what}: the span covered exactly");
    }
    let ok = |b_at, bytes, off, entry| contiguous_b_reads(b_at, bytes, (0, off), entry).is_ok();
    assert!(ok(b_at, 4224, 0, 2112), "the control");
    assert!(!ok(b_at, 4224, 32, 2112), "GDDR and L1 differ mod 64");
    assert!(
        !ok(b_at, 4224, 0, 100),
        "an entry not of whole 64-byte units"
    );
    assert!(!ok(b_at, 4224, 0, 0), "an empty entry");
    let listed = tt_isa::l1::LISTED;
    assert!(
        !ok(listed.base as u32 - 64, 4224, 0, 2112),
        "below the listed L1"
    );
    assert!(
        !ok((listed.end - 4160) as u32, 4224, 0, 2112),
        "past the listed L1"
    );
}

/// [`super::contiguous_b_bytes`] moves a weight stream (`B` only) and nothing else: a read
/// ahead and a plain gather stay, and a stream that would also read `A` is refused.
#[test]
fn only_a_weight_stream_is_moved_to_contiguous_reads() {
    use super::contiguous_b_bytes;
    use tt_isa::dm::record;
    let bf16 = record::gather_b_format(tt_isa::tile::L1Format::Bf16).unwrap();
    let header = |flags: u32| {
        [
            record::GATHER,
            flags | 64 << 8,
            0x3_0000,
            0x2_0000,
            0,
            1,
            4,
            3,
        ]
    };
    let stream = record::GATHER_STREAM | record::GATHER_A_RESIDENT;
    assert_eq!(
        contiguous_b_bytes(&header(stream | bf16)).unwrap(),
        Some((64 * 3 * 2112, 0x2_0000)),
        "BF16: 64 terms of 3 columns"
    );
    assert_eq!(
        contiguous_b_bytes(&header(stream)).unwrap(),
        Some((64 * 3 * super::TILE_SLOT, 0x2_0000)),
        "FP32"
    );
    let ahead = record::GATHER_PREFETCH | record::GATHER_A_RESIDENT | bf16;
    assert_eq!(
        contiguous_b_bytes(&header(ahead)).unwrap(),
        None,
        "a read ahead"
    );
    assert_eq!(
        contiguous_b_bytes(&header(bf16)).unwrap(),
        None,
        "a plain gather"
    );
    assert!(
        contiguous_b_bytes(&header(record::GATHER_STREAM | bf16)).is_err(),
        "a stream that reads `A` too"
    );
    assert!(
        contiguous_b_bytes(&header(stream | 2)).is_err(),
        "a transposed `B`"
    );
}
