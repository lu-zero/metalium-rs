//! Arrivals and releases, unit by unit.

use super::*;
use tt_device::trace::TraceEvent;
use tt_isa::dm::op;
use tt_isa::mailbox::trace as ev;

/// On each unit, a split barrier's deferred wait is the barrier's wait, and its release phases
/// stamped there are still its; the next op's work starts where the wait ended.
#[test]
fn a_units_deferred_wait_and_its_phases_stay_with_its_barrier() {
    use ev::release as p;
    let mut u = vec![e(ev::LIST_BEGIN, 1, 0)];
    u.push(e(ev::ENTRY_BEGIN, op::BARRIER, 50));
    u.extend([phase(p::ISSUE, 0, 51), phase(p::LANDED, 0, 55)]);
    u.push(e(ev::ENTRY_END, op::BARRIER, 56));
    u.extend(entry(op::LAUNCH, 58, 60));
    u.push(e(ev::ENTRY_BEGIN, tt_isa::dm::SPLIT_WAIT, 61));
    u.push(phase(p::SEEN, 3, 90));
    u.push(e(ev::ENTRY_END, tt_isa::dm::SPLIT_WAIT, 91));
    u.extend(entry(op::BARRIER, 150, 152));
    let seq = [
        UnitBarrier {
            arrival_of: Some(0),
            counts: 1,
        },
        UnitBarrier {
            arrival_of: Some(1),
            counts: 1,
        },
    ];
    let times = unit_times(&u, &seq, 0, 0, 0).unwrap();
    let (a, b) = (times[0].1, times[1].1);
    assert_eq!(
        (a.work, a.wait),
        (50, 6 + 30),
        "the arrival and the deferred wait"
    );
    assert_eq!(
        b.work,
        150 - 56 - 30,
        "from the barrier's end, less the wait"
    );
    assert_eq!(
        a.release,
        ReleasePhases {
            issue: Some(1),
            landed: Some(5),
            seen: Some((40, 3)),
            entry: Some(6),
            deferred: Some((11, 41)),
            ..ReleasePhases::default()
        }
    );
}

/// Under split barriers a release's parts are what B waited of each phase, so they add up to
/// the wait; what B ran of the next op meanwhile is `overlapped`, and the flight is still the
/// phases' as stamped.
#[test]
fn a_split_releases_parts_are_what_b_waited() {
    // The last unit: at the barrier 0..6, the next op's entries 6..11, waiting 11..41; its
    // sight of the release at 40.
    let last = UnitTime {
        unit: 1,
        wait: 6 + 30,
        release: ReleasePhases {
            issue: Some(1),
            landed: Some(5),
            seen: Some((40, 3)),
            entry: Some(6),
            deferred: Some((11, 41)),
            ..ReleasePhases::default()
        },
        ..UnitTime::default()
    };
    let coord = UnitTime {
        unit: 0,
        wait: 100,
        release: ReleasePhases {
            detect: Some((20, 2)),
            acks: Some(22),
            released: Some(25),
            ..ReleasePhases::default()
        },
        ..UnitTime::default()
    };
    let r = ReleaseSample::of(&[coord, last]).unwrap();
    assert!(!r.coordinator_last);
    assert_eq!((r.drain, r.arrival, r.sight, r.tail), (1, 4, 6 - 5 + 29, 1));
    assert_eq!(r.drain + r.arrival + r.sight + r.tail, r.wait, "{r:?}");
    assert_eq!(
        r.overlapped,
        11 - 6,
        "the next op's entries before the sight"
    );
    assert_eq!(
        r.drain + r.arrival + r.sight + r.overlapped,
        40,
        "waited and hidden are the phases as stamped"
    );
    assert_eq!(r.flight(), 35 + 4 / 2 - 2 - 3 - 2 / 2 - 3 / 2);
    // Negative control: the entry alone (no deferred wait), as without split barriers.
    let whole = ReleasePhases {
        entry: None,
        deferred: None,
        ..last.release
    };
    let r = ReleaseSample::of(&[
        coord,
        UnitTime {
            wait: 41,
            release: whole,
            ..last
        },
    ])
    .unwrap();
    assert_eq!((r.sight, r.tail, r.overlapped), (35, 1, 0));
}

#[test]
fn a_units_stamps_are_told_apart_by_its_barriers() {
    // Whole: every barrier stamped, from the replay's list start at 100.
    let mut v = vec![e(ev::LIST_BEGIN, 1, 0)];
    v.extend(entry(op::BARRIER, 1, 3));
    v.push(e(ev::LIST_END, 1, 4));
    v.push(e(ev::LIST_BEGIN, 1, 100));
    v.extend(entry(op::BARRIER, 130, 150)); // arrives at 0
    v.extend(entry(op::BARRIER, 200, 201)); // waits for 1 and 2
    v.extend(entry(op::KERNEL_WAIT, 210, 240));
    v.extend(entry(op::BARRIER, 260, 300)); // arrives at 3
    v.extend(entry(op::BARRIER, 400, 401)); // waits for 4
    v.push(e(ev::LIST_END, 1, 402));
    let t = |work, wait| UnitTime {
        unit: 5,
        work,
        wait,
        push: 0,
        drain: 0,
        words: 0,
        writer: 0,
        // The barrier's entry is the whole wait: no split here.
        release: ReleasePhases {
            entry: Some(wait),
            ..ReleasePhases::default()
        },
    };
    assert_eq!(
        unit_times(&v, &sat_out(), 5, 0, 0),
        Some(vec![(0, t(30, 20)), (3, t(59, 40))])
    );
    // A window of ops 2..4: the wait (counted 1 and 2) starts outside it, so op 3's work has
    // no start; the trace's last wait (count 4) is stamped.
    let mut w = vec![e(ev::LIST_BEGIN, 1, 100)];
    w.extend(entry(op::BARRIER, 260, 300));
    w.extend(entry(op::BARRIER, 400, 401));
    assert_eq!(unit_times(&w, &sat_out(), 5, 2, 5), Some(Vec::new()));
    // A window of ops 1..4: the wait is stamped, so op 3 is.
    let mut x = vec![e(ev::LIST_BEGIN, 1, 100)];
    x.extend(entry(op::BARRIER, 200, 201));
    x.extend(entry(op::BARRIER, 260, 300));
    x.extend(entry(op::BARRIER, 400, 401));
    assert_eq!(
        unit_times(&x, &sat_out(), 5, 1, 5),
        Some(vec![(3, t(59, 40))])
    );
    // Stamps that do not line up with the stream are refused, not misattributed.
    assert_eq!(unit_times(&w, &sat_out(), 5, 1, 5), None, "one stamp short");
    // B's waits for its writer go to the op whose arrival they precede (F3), and a begin
    // repeated by the timestamper counts from the later one.
    use tt_isa::dm::trace_mode::WRITER_WAIT;
    let mut y = vec![e(ev::LIST_BEGIN, 1, 100)];
    y.extend(entry(WRITER_WAIT, 120, 127));
    y.extend(entry(op::BARRIER, 130, 150)); // arrives at 0
    y.extend(entry(op::BARRIER, 200, 201)); // waits for 1 and 2
    y.push(e(ev::ENTRY_BEGIN, WRITER_WAIT, 240));
    y.extend(entry(WRITER_WAIT, 250, 255));
    y.extend(entry(op::BARRIER, 260, 300)); // arrives at 3
    y.extend(entry(op::BARRIER, 400, 401)); // waits for 4
    let writer = |w, (k, t): (usize, UnitTime)| (k, UnitTime { writer: w, ..t });
    assert_eq!(
        unit_times(&y, &sat_out(), 5, 0, 0),
        Some(vec![writer(7, (0, t(30, 20))), writer(5, (3, t(59, 40)))])
    );
    assert_eq!(unit_times(&x, &sat_out(), 5, 2, 5), None, "one stamp over");
}

/// A barrier's phase stamp (`ev::RELEASE`) at `t` with `cycles` in its detail.
fn phase(phase: u32, cycles: u32, t: u64) -> TraceEvent {
    e(ev::RELEASE, phase | cycles << ev::RELEASE_CYCLES_SHIFT, t)
}

#[test]
fn a_release_is_taken_apart_on_the_last_unit_and_unit_0() {
    use ev::release as p;
    // Unit 0 arrives at 50 (its moves land by 54, its atomic round trip 4), sees its count
    // at 130 with its check before 6 cycles old, has its acks at 132 and its multicast out at
    // 140, and ends the entry at 142: a wait of 92.
    let mut u0 = vec![e(ev::LIST_BEGIN, 1, 0)];
    u0.push(e(ev::ENTRY_BEGIN, op::BARRIER, 50));
    u0.extend([
        phase(p::ISSUE, 0, 54),
        phase(p::LANDED, 0, 58),
        phase(p::DETECT, 6, 130),
        phase(p::ACKS, 0, 132),
        phase(p::RELEASED, 0, 140),
    ]);
    u0.push(e(ev::ENTRY_END, op::BARRIER, 142));
    // Unit 1, last, on its own clock: arrives at 1000, issues at 1010, its atomic back at
    // 1030 (a round trip of 20), sees the release at 1060 with its check before 8 old, ends at
    // 1063.
    let mut u1 = vec![e(ev::LIST_BEGIN, 1, 900)];
    u1.push(e(ev::ENTRY_BEGIN, op::BARRIER, 1000));
    u1.extend([
        phase(p::ISSUE, 0, 1010),
        phase(p::LANDED, 0, 1030),
        phase(p::SEEN, 8, 1060),
    ]);
    u1.push(e(ev::ENTRY_END, op::BARRIER, 1063));
    let seq = [UnitBarrier {
        arrival_of: Some(0),
        counts: 1,
    }];
    let since = |u: &[TraceEvent], unit| unit_times(u, &seq, unit, 0, 0).unwrap()[0].1;
    let (t0, t1) = (since(&u0, 0), since(&u1, 1));
    assert_eq!(
        t1.release,
        ReleasePhases {
            issue: Some(10),
            landed: Some(30),
            seen: Some((60, 8)),
            entry: Some(63),
            ..ReleasePhases::default()
        }
    );
    assert_eq!(t0.release.detect, Some((80, 6)));
    let r = ReleaseSample::of(&[t0, t1]).unwrap();
    assert_eq!(
        r,
        ReleaseSample {
            units: 2,
            last: 1,
            coordinator_last: false,
            wait: 63,
            drain: 10,
            arrival: 20,
            sight: 30,
            sight_lag: 8,
            tail: 3,
            detect_lag: 6,
            acks: 2,
            multicast: 8,
            overlapped: 0,
            flight: 30 + 10 - 2 - 8 - 3 - 4,
        }
    );
    // Flight: its sight 30 and half its round trip 10, less unit 0's acks 2 and multicast 8,
    // and half each lag (3 and 4).
    assert_eq!(r.flight(), 30 + 10 - 2 - 8 - 3 - 4);
    // Unit 0 last (unit 1's wait the longer): its own parts, no flight.
    let slow = UnitTime { wait: 200, ..t1 };
    let r = ReleaseSample::of(&[t0, slow]).unwrap();
    assert!(r.coordinator_last);
    assert_eq!(
        (
            r.wait,
            r.drain,
            r.arrival,
            r.sight,
            r.sight_lag,
            r.tail,
            r.flight()
        ),
        (92, 4, 4, 72, 6, 2, 0)
    );
    // Without unit 0's phases (the ops detail), nothing.
    let plain = |t: UnitTime| UnitTime {
        release: ReleasePhases::default(),
        ..t
    };
    assert_eq!(ReleaseSample::of(&[plain(t0), plain(t1)]), None);
    // The detail asks for the stamps, and counts them in a barrier's budget.
    let release = ProfileOptions {
        detail: Detail::Release,
        ..ProfileOptions::default()
    };
    assert_ne!(release.trace_mode() & tt_isa::dm::trace_mode::RELEASE, 0);
    assert_eq!(
        release.trace_mode() & tt_isa::dm::trace_mode::MODE,
        tt_isa::dm::trace_mode::OPS
    );
    assert_eq!(
        release.stamps(op::BARRIER),
        ProfileOptions::default().stamps(op::BARRIER) + 5
    );
    assert_eq!(release.stamps(op::READ), 0);
}

#[test]
fn a_units_work_over_replays_gives_its_median_and_its_10th_and_90th_percentiles() {
    // Eleven replays of one unit, in no order: 10..=110 us of work.
    let replays = [70, 10, 110, 40, 20, 100, 30, 60, 90, 50, 80].map(|work| UnitTime {
        unit: 3,
        work,
        wait: 0,
        push: 0,
        drain: 0,
        words: 0,
        writer: 0,
        release: ReleasePhases::default(),
    });
    let mut t = TraceSamples {
        units: vec![replays.to_vec()],
        ..TraceSamples::default()
    };
    let m = t.unit_medians()[0][0];
    assert_eq!(
        (m.unit, m.samples, m.work_p10, m.work, m.work_p90),
        (3, 11, 20, 60, 100)
    );
    // One replay: every quantile is that replay.
    t.units[0].truncate(1);
    let m = t.unit_medians()[0][0];
    assert_eq!((m.work_p10, m.work, m.work_p90), (70, 70, 70));
}
