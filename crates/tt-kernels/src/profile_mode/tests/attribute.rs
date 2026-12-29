//! Stamps attributed to ops and entries.

use super::*;
use tt_isa::dm::record;

use tt_device::trace::TraceEvent;
use tt_isa::dm::op;
use tt_isa::mailbox::trace as ev;

use crate::profile_mode::breakdown;

#[test]
fn a_replay_splits_at_its_barriers_after_the_catch_up() {
    let ops = attribute_replay(&replay(), 0, Detail::Ops);
    assert_eq!(ops.len(), 3);
    for o in &ops {
        assert_eq!(o.span, 50);
        assert_eq!((o.control, o.kernels, o.barrier), (2, 30, 9));
        assert_eq!(o.data, 50 - 2 - 30 - 9, "the rest is data in Ops detail");
    }
}

/// Three ops under split barriers: each barrier entry is the arrival alone, and B makes the
/// wait in the next op, after what of it ran under the barrier (a launch), stamped as
/// `SPLIT_WAIT` when `stamped`. The last op's wait comes at the list's end.
fn split_replay(stamped: bool) -> Vec<TraceEvent> {
    let wait = tt_isa::dm::SPLIT_WAIT;
    let mut v = vec![e(ev::LIST_BEGIN, 1, 100)];
    v.extend(entry(op::LAUNCH, 102, 104));
    v.extend(entry(op::KERNEL_WAIT, 110, 140));
    v.extend(entry(op::BARRIER, 141, 145));
    v.extend(entry(op::LAUNCH, 147, 149));
    if stamped {
        v.extend(entry(wait, 150, 170));
    }
    v.extend(entry(op::KERNEL_WAIT, 172, 200));
    v.extend(entry(op::BARRIER, 201, 205));
    if stamped {
        v.extend(entry(wait, 207, 215));
    }
    v.extend(entry(op::LAUNCH, 216, 218));
    v.extend(entry(op::KERNEL_WAIT, 220, 240));
    v.extend(entry(op::BARRIER, 241, 245));
    if stamped {
        v.extend(entry(wait, 246, 250));
    }
    v.push(e(ev::LIST_END, 1, 251));
    v
}

/// A split barrier's wait, made in the next op, is charged to the barrier it waits for: the
/// op that arrived gets it, span and all, and the next op keeps only its own work, including
/// what ran under the barrier. Nothing is left over as a remainder.
#[test]
fn a_split_barriers_deferred_wait_is_the_barriers() {
    use breakdown::{Breakdown, Part};
    let ops = attribute_replay(&split_replay(true), 0, Detail::Ops);
    let got: Vec<_> = ops
        .iter()
        .map(|o| (o.span, o.barrier, o.deferred))
        .collect();
    assert_eq!(
        got,
        [
            (45 + 20, 4 + 20, 0),
            (60 - 20 + 8, 4 + 8, 20),
            (40 - 8 + 4, 4 + 4, 8)
        ]
    );
    let data: Vec<_> = ops.iter().map(|o| o.data).collect();
    assert_eq!(data, [65 - 2 - 30 - 24, 48 - 2 - 28 - 12, 36 - 2 - 20 - 8]);
    assert_eq!(
        ops.iter().map(|o| o.span).sum::<u64>(),
        145 + 4,
        "the spans still add up"
    );
    let left: Vec<_> = ops
        .iter()
        .map(|o| Breakdown::of(o).part(Part::Unexplained))
        .collect();
    assert_eq!(left, [65 - 2 - 30 - 24, 48 - 2 - 28 - 12, 36 - 2 - 20 - 8]);
    // What ran under the barrier before the wait (op 1's launch), hidden behind it, and each
    // op's own work, which a unit's sums row holds: from the barrier before to its own, less
    // the wait for the barrier before (100..141, 145..201 less 150..170, 205..241 less
    // 207..215).
    let under: Vec<_> = ops.iter().map(|o| o.under).collect();
    assert_eq!(under, [0, 150 - 145, 207 - 205]);
    let rows: Vec<_> = ops.iter().map(|o| o.span - o.barrier).collect();
    assert_eq!(rows, [141 - 100, 201 - 145 - 20, 241 - 205 - 8]);
    // Negative control: unstamped, the wait is the next op's remainder, and every barrier
    // looks like an arrival alone; nothing is known to have run under a barrier.
    let ops = attribute_replay(&split_replay(false), 0, Detail::Ops);
    let got: Vec<_> = ops.iter().map(|o| (o.span, o.barrier, o.under)).collect();
    assert_eq!(got, [(45, 4, 0), (60, 4, 0), (40, 4, 0)]);
    assert_eq!(
        Breakdown::of(&ops[1]).part(Part::Unexplained),
        60 - 2 - 28 - 4
    );
}

/// A trace chunk's fetch releases a pending barrier before it reads: B's deferred wait is made
/// inside the fetch. The wait is the barrier's, so the fetch keeps only its own time, and the
/// part of it before the wait ran under the barrier.
#[test]
fn a_deferred_wait_made_inside_a_fetch_is_not_the_fetchs() {
    let fetch = tt_isa::dm::trace_mode::FETCH;
    let wait = tt_isa::dm::SPLIT_WAIT;
    let mut v = vec![e(ev::LIST_BEGIN, 1, 100)];
    v.extend(entry(op::KERNEL_WAIT, 110, 140));
    v.extend(entry(op::BARRIER, 141, 145));
    v.push(e(ev::ENTRY_BEGIN, fetch, 146));
    v.extend(entry(wait, 150, 170));
    v.push(e(ev::ENTRY_END, fetch, 180));
    v.extend(entry(op::KERNEL_WAIT, 182, 200));
    v.extend(entry(op::BARRIER, 201, 205));
    v.push(e(ev::LIST_END, 1, 206));
    let ops = attribute_replay(&v, 0, Detail::Ops);
    let op1 = ops[1];
    // The fetch, 146..180, less the wait inside it, 150..170.
    assert_eq!(op1.fetch, 34 - 20, "the wait is not counted twice");
    assert_eq!((op1.deferred, op1.under), (20, 5));
    // Its own work: 145..201 less the wait.
    assert_eq!(op1.span - op1.barrier, 201 - 145 - 20);
    // Its parts fit its span: no remainder below zero was clamped away.
    assert_eq!(op1.data, (205 - 145 - 20) - 4 - 14 - 18);
    // Negative control: the wait made after the fetch, as before a plain entry: the fetch is
    // all its own and nothing of it ran under the barrier.
    let mut w = vec![e(ev::LIST_BEGIN, 1, 100)];
    w.extend(entry(op::KERNEL_WAIT, 110, 140));
    w.extend(entry(op::BARRIER, 141, 145));
    w.extend(entry(wait, 150, 170));
    w.extend(entry(fetch, 171, 185));
    w.extend(entry(op::KERNEL_WAIT, 186, 200));
    w.extend(entry(op::BARRIER, 201, 205));
    w.push(e(ev::LIST_END, 1, 206));
    let op1 = attribute_replay(&w, 0, Detail::Ops)[1];
    assert_eq!((op1.fetch, op1.under), (14, 5));
}

/// The per-op floor: each control phase B stamps lands in its own class, a pseudo-entry told
/// from another of the same op by its argument (`FETCH`, `PATCH` and `READ_AHEAD` are all
/// `CALL`; `PAIR_START` and `WRITER_WAIT` both `PAIR_CALL`), and the rest is data.
#[test]
fn each_control_phase_of_a_pair_lands_in_its_own_class() {
    use tt_isa::dm::{entry_detail, record, trace_mode as m};
    let cb = entry_detail(&[op::CB, 0, 1, 0, 0, 0, 0, 0]);
    let wait_credit = entry_detail(&[op::WAIT_CREDIT, 0, 0, 0, 0, 0, 0, 0]);
    let mut v = vec![e(ev::LIST_BEGIN, 1, 0)];
    let phases: [(u32, u64); 13] = [
        (m::FETCH, 3),
        (m::PATCH, 5),
        (m::READ_AHEAD, 7),
        (m::PAIR_START, 11),
        (record::POKE_RUN, 13),
        (op::POKE, 1),
        (op::LAUNCH, 17),
        (cb, 19),
        (wait_credit, 23),
        (op::KERNEL_WAIT, 29),
        (m::READ_AHEAD, 2),
        (m::WRITER_WAIT, 31),
        (op::BARRIER, 37),
    ];
    let mut t = 0;
    for (detail, d) in phases {
        t += 1;
        v.extend(entry(detail, t, t + d));
        t += d;
    }
    v.push(e(ev::LIST_END, 1, t + 1));
    let ops = attribute_replay(&v, 0, Detail::Pipeline);
    assert_eq!(ops.len(), 1);
    let o = ops[0];
    assert_eq!(
        (o.fetch, o.patch, o.read_ahead, o.pair_start, o.writer),
        (3, 5, 7 + 2, 11, 31)
    );
    assert_eq!((o.poke, o.launch, o.cb, o.credit), (13 + 1, 17, 19, 23));
    assert_eq!(o.control, o.poke + o.launch + o.cb);
    assert_eq!((o.kernels, o.barrier), (29, 37));
    let stamped: u64 = phases.iter().map(|&(_, d)| d).sum();
    assert_eq!(o.span, t);
    assert_eq!(
        o.data,
        t - stamped,
        "data is the gaps between stamped phases"
    );
}

#[test]
fn a_repeated_or_lost_stamp_never_stretches_a_phase() {
    // The timestamper repeats a begin written back to back, and later loses one: the
    // repeat must not stay open for the next chunk's end to close (a patch longer than its
    // op, Qwen3.5-4B's profile `1795800039`).
    use tt_isa::dm::trace_mode as m;
    let v = vec![
        e(ev::LIST_BEGIN, 1, 0),
        e(ev::ENTRY_BEGIN, m::PATCH, 10),
        e(ev::ENTRY_BEGIN, m::PATCH, 12),
        e(ev::ENTRY_END, m::PATCH, 15),
        // The next chunk's patch: its begin lost.
        e(ev::ENTRY_END, m::PATCH, 25),
        e(ev::ENTRY_BEGIN, op::BARRIER, 30),
        e(ev::ENTRY_END, op::BARRIER, 31),
        e(ev::LIST_END, 1, 32),
    ];
    let ops = attribute_replay(&v, 0, Detail::Ops);
    assert_eq!(ops.len(), 1);
    assert_eq!(ops[0].patch, 3, "the repeat's end only");
    assert_eq!(
        ops[0].unmatched, 2,
        "the repeat and the end without a begin"
    );
    assert_eq!(
        ops[0].dropped,
        (12 - 10) + (25 - 15),
        "the repeat's first begin on, and the lost begin's stretch since the stamp before"
    );
    assert!(ops[0].patch <= ops[0].span);
}

#[test]
fn a_window_past_the_start_drops_its_partial_first_op() {
    // Stamping began inside op 1 (lo = 1): its barrier opens op 2's span.
    let v: Vec<TraceEvent> = replay().into_iter().skip(5 + 6).collect();
    let ops = attribute_replay(&v, 1, Detail::Ops);
    assert_eq!(ops.len(), 1, "{ops:?}");
    assert_eq!(ops[0].span, 50);
}

#[test]
fn entries_are_split_by_kind_with_the_gaps_before_them() {
    let ops = attribute_entries(&replay(), 0);
    assert_eq!(ops.len(), 3, "the ops attribute_replay returns");
    for (k, o) in ops.iter().enumerate() {
        let launch = o[&op::LAUNCH];
        // The first op's launch follows the list's start by 2, a later one its barrier by 2.
        assert_eq!(
            (launch.count, launch.cycles, launch.gap),
            (1, 2, 2),
            "op {k}"
        );
        assert_eq!(
            o[&op::KERNEL_WAIT],
            EntryCost {
                count: 1,
                cycles: 30,
                gap: 6
            }
        );
        assert_eq!(
            o[&op::BARRIER],
            EntryCost {
                count: 1,
                cycles: 9,
                gap: 1
            }
        );
        let all: u64 = o.values().map(|c| c.cycles + c.gap).sum();
        assert_eq!(all, 50, "the op's span, entries and gaps");
    }
    let v: Vec<TraceEvent> = replay().into_iter().skip(5 + 6).collect();
    assert_eq!(
        attribute_entries(&v, 1).len(),
        1,
        "a partial first op is dropped"
    );
}

#[test]
fn full_detail_times_data_entries_and_keeps_the_gaps_apart() {
    let mut v = vec![e(ev::LIST_BEGIN, 3, 0)];
    v.extend(entry(record::GATHER, 1, 21));
    v.extend(entry(op::KERNEL_WAIT, 22, 52));
    v.push(e(ev::LIST_END, 3, 60));
    let t = attribute_eager(&v, Detail::Full).unwrap();
    assert_eq!((t.span, t.data, t.kernels, t.other), (60, 20, 30, 10));
    let t = attribute_eager(&v, Detail::Ops).unwrap();
    assert_eq!(t.data, 30, "Ops detail charges the unstamped rest to data");
}
