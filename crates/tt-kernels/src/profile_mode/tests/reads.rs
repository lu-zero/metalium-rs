//! The card's reads on unit 0's clock.

use super::*;

use tt_isa::dm::op;
use tt_isa::mailbox::trace as ev;

#[test]
fn every_units_reads_land_in_the_ops_spans_on_unit_0s_clock() {
    let arrive = |k| UnitBarrier {
        arrival_of: Some(k),
        counts: 1,
    };
    let marks = |t, bytes: u32| e(ev::READ_BYTES, bytes >> ev::READ_UNIT_SHIFT, t);
    // Unit 0 runs ops 0 and 1, spans 100..150 and 150..250, and reads 4,000 B before its
    // first arrival.
    let seq0 = vec![arrive(0), arrive(1)];
    let mut u0 = vec![e(ev::LIST_BEGIN, 1, 100), marks(100, 64 * 3)];
    u0.extend([marks(140, 4000), e(ev::ENTRY_BEGIN, op::BARRIER, 140)]);
    u0.extend([marks(150, 0), e(ev::ENTRY_END, op::BARRIER, 150)]);
    u0.extend([marks(240, 0), e(ev::ENTRY_BEGIN, op::BARRIER, 240)]);
    u0.extend([marks(250, 0), e(ev::ENTRY_END, op::BARRIER, 250)]);
    // Unit 1, its clock 1,000 ahead, waits out both ops and meanwhile issues an 8,000 B
    // prefetch from 150 to 200 on unit 0's clock.
    let seq1 = vec![UnitBarrier {
        arrival_of: None,
        counts: 2,
    }];
    let mut u1 = vec![e(ev::LIST_BEGIN, 1, 1100), marks(1100, 0)];
    u1.extend([marks(1100, 0), e(ev::ENTRY_BEGIN, op::BARRIER, 1100)]);
    u1.extend([marks(1150, 0), marks(1200, 8000)]);
    u1.extend([marks(1250, 0), e(ev::ENTRY_END, op::BARRIER, 1250)]);

    let r0 = unit_reads(&u0, &seq0, 0, 0).unwrap();
    // The first mark counts from before the replay: left out.
    assert_eq!(r0.spans[0], (100, 140, 4000 / 64 * 64));
    assert_eq!(r0.releases, vec![(0, 150), (1, 250)]);
    let r1 = unit_reads(&u1, &seq1, 0, 0).unwrap();
    assert_eq!(
        r1.releases,
        vec![(1, 1250)],
        "a wait releases at its last barrier"
    );

    assert_eq!(r0.arrivals, vec![(0, 140), (1, 240)]);
    assert!(r1.arrivals.is_empty(), "a wait is no arrival");

    let got = card_reads(&[Some(r0), Some(r1)], &seq0, 0, 0);
    let b = 4000 / 64 * 64;
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].0, 0);
    // 6.25 cycles an eighth of op 0: six whole eighths at 100 B a cycle, then 2.5 cycles.
    let part = b as f64 * 6.25 / 40.0;
    assert_eq!(
        got[0].1.own, got[0].1.all,
        "op 0's reads are its own unit's"
    );
    // Unit 0 arrives at 140, in op 0's seventh eighth (137.5..143.75).
    assert_eq!(got[0].1.working, [1, 1, 1, 1, 1, 1, 1, 0]);
    for (i, &v) in got[0].1.all.iter().enumerate() {
        let want = match i {
            0..=5 => part,
            6 => b as f64 * 2.5 / 40.0,
            _ => 0.0,
        };
        assert!(
            (v as f64 - want).abs() <= 1.0,
            "op 0 eighth {i}: {v} vs {want}"
        );
    }
    // Unit 1's prefetch, moved onto unit 0's clock, is the first half of op 1.
    assert_eq!(got[1].0, 1);
    assert_eq!(got[1].1.all, [2000, 2000, 2000, 2000, 0, 0, 0, 0]);
    assert_eq!(got[1].1.own, [0; READ_BINS], "a prefetch is not op 1's own");
    // Unit 0 arrives at 240, in op 1's last eighth (237.5..250).
    assert_eq!(got[1].1.working, [1; READ_BINS]);

    // Stamps that do not line up with the stream are refused.
    assert_eq!(unit_reads(&u0, &seq0[..1], 0, 0), None);
}

#[test]
fn a_tails_slack_is_the_capacity_unused_after_the_first_unit_arrives() {
    // Four units: all at work for four eighths, then two, then one. An eighth of 10 us.
    let mut r = ReadBins {
        working: [4, 4, 4, 4, 2, 2, 1, 1],
        ..Default::default()
    };
    let full = (CARD_READ_GBPS * 10.0 * 1e3) as u64;
    r.all = [full, full, 0, 0, full / 2, full, 0, full * 2];
    let slack: Vec<f64> = (0..READ_BINS)
        .map(|i| ProfileReport::tail_slack(&r, i, 10.0))
        .collect();
    // Nothing before a unit has arrived, however little is read; half an eighth at half the
    // rate; none at or above it.
    assert_eq!(slack, [0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 10.0, 0.0]);
}
