//! Windows over a trace, and replays recorded, dropped and covered.

use super::*;

use tt_device::trace::TraceEvent;
use tt_isa::dm::op;
use tt_isa::mailbox::trace as ev;

use crate::profile_mode::replays;
use crate::profile_mode::windows::{
    bare_strays, window_at, windows, Window, BARE_STAMPS, WINDOW_EVENTS,
};

#[test]
fn windows_cover_a_trace_and_fit_the_buffer() {
    let mut p = Profiler::new(ProfileOptions::default(), 0);
    let n = 500;
    p.know_trace(7, || {
        (
            (0..n)
                .map(|_| OpInfo {
                    section: "",
                    sections_crossed: 0,
                    entries: 0,
                    label: "x",
                    what: "y",
                    units: 1,
                    bytes: OpBytes::default(),
                    unit_bytes: Vec::new(),
                    writes_unread: Vec::new(),
                    ..OpInfo::default()
                })
                .collect(),
            vec![9; n],
            true,
            Vec::new(),
        )
    });
    let mut seen = vec![false; n];
    let mut replays = 0;
    loop {
        let w = p.next_window(7);
        let (lo, hi) = ((w & 0xFFFF) as usize, (w >> 16) as usize);
        let first = if lo == 0 && seen.iter().all(|s| !s) {
            0
        } else {
            lo + 1
        };
        assert!(
            9 * (hi - lo) as u32 <= WINDOW_EVENTS,
            "window {lo}..{hi} overflows"
        );
        // Each op's barrier and the one before the first each write B a row.
        assert!(
            hi - lo <= tt_isa::dm::b_totals::ROWS as usize,
            "window {lo}..{hi} outruns B's rows"
        );
        for s in &mut seen[first..hi] {
            *s = true;
        }
        replays += 1;
        p.mailbox.pending = None;
        if hi == n {
            break;
        }
    }
    assert!(seen.iter().all(|&s| s), "every op covered");
    assert!(replays >= n * 9 / WINDOW_EVENTS as usize);
}

/// A profiler that knows trace 7: three ops of nine stamps, ending in barriers on unit 0.
fn three_ops() -> Profiler {
    let mut p = Profiler::new(ProfileOptions::default(), 0);
    p.know_trace(7, || {
        (
            (0..3)
                .map(|_| OpInfo {
                    section: "",
                    sections_crossed: 0,
                    entries: 0,
                    label: "x",
                    what: "y",
                    units: 2,
                    bytes: OpBytes::default(),
                    unit_bytes: Vec::new(),
                    writes_unread: Vec::new(),
                    ..OpInfo::default()
                })
                .collect(),
            vec![9; 3],
            true,
            Vec::new(),
        )
    });
    p
}

/// `replay()` on another unit, its replay list `extra` cycles longer.
fn longer(extra: u64) -> Vec<TraceEvent> {
    let mut v = replay();
    v.last_mut().unwrap().cycles += extra;
    v
}

#[test]
fn a_replays_wall_is_its_list_after_the_lists_before_it() {
    assert_eq!(replay_wall(&replay()), Some((100, 151)));
    assert_eq!(replay_wall(&[]), None);
    // A replay list that never ended (its unit stopped) has no wall.
    let mut open = replay();
    open.pop();
    assert_eq!(replay_wall(&open), None);
}

#[test]
fn every_replay_is_recorded_with_its_wall_beside_its_spans() {
    let mut p = three_ops();
    assert_eq!(p.next_window(7), 3 << 16, "one window holds the trace");
    p.drained(&[replay(), longer(30)]);
    p.note_replay_host(replays::ReplayHost {
        host: std::time::Duration::from_micros(500),
        drain: std::time::Duration::from_micros(200),
        mover_bytes: 64,
        unit_records: [1, 2, 3],
        ..Default::default()
    });
    let t = &p.traces[&7];
    assert_eq!(t.replay_records[0].unit_records, [1, 2, 3]);
    assert_eq!(t.covered(), 3);
    let r = &t.replay_records[0];
    assert_eq!((r.lo, r.hi, r.estimated), (0, 3, 27));
    assert!(r.overflowed.is_empty());
    assert_eq!(
        (r.wall, r.lead, r.wall_max),
        (Some(151), Some(100), Some((1, 181)))
    );
    assert_eq!((r.ops, r.spans), (3, 150));
    assert!(r.spans <= r.wall.unwrap(), "spans lie within the wall");
    assert_eq!(
        (r.host_us, r.drain_us, r.restore_mover_bytes),
        (500.0, 200.0, 64)
    );
    let report = ProfileReport {
        ticks_per_us: 1.0,
        traces: p.traces.clone(),
        ..Default::default()
    };
    assert_eq!(report.replay_wall_us(7), Some(151.0));
    let s = report.summary(&|_| "T".into());
    assert!(s.contains("**151.0 us** on unit 0"), "{s}");
    assert!(s.contains("**1.0 us** is in no covered span"), "{s}");
    assert!(!s.contains("Ops no replay stamped"), "{s}");
    assert!(report.thin_coverage().is_empty(), "150 of 151 us");
    assert!(!s.contains("Warning"), "{s}");
    // The host's reading of the stamps back, said before anything else: 0.2 of 0.5 ms.
    let said = "## A profiled run's walls are not timings";
    assert!(s.find(said) < s.find("## Trace"), "{s}");
    assert!(
        s.contains("**0.2 ms** of its 0.5 ms from queueing to attribution (40%)"),
        "{s}"
    );
    assert!(s.contains("| T | 1 | 0.5 | 0.2 | 0.2 to 0.2 |"), "{s}");
    // Control: a run that read nothing back says nothing of it.
    let mut none = report.clone();
    for t in none.traces.values_mut() {
        t.replay_records.iter_mut().for_each(|r| r.drain_us = 0.0);
    }
    assert!(!none.summary(&|_| "T".into()).contains(said));
    let tsv = report.replays_tsv(&|_| "T".into());
    assert_eq!(tsv.lines().count(), 2, "{tsv}");
    let mut lines = tsv.lines();
    assert!(lines
        .next()
        .unwrap()
        .ends_with("\tunits_kept\tunits_moved\tunits_walked"));
    assert!(lines.next().unwrap().ends_with("\t1\t2\t3"), "{tsv}");
    assert!(
        tsv.lines().nth(1).unwrap().starts_with(
            "T\t0\t0\t3\t27\t\t151.000\t181.000\t1\t100.000\t3\t150.000\t64\t0\t500.0\t200.0"
        ),
        "{tsv}"
    );
}

/// An op whose stamps outrun a window by themselves is timed whole, by its barriers, in a bare
/// window of its own; the op before a too-big one, or after it, is a bare lead. The summary
/// names it and puts coverage first; ops.tsv marks its row `whole`.
/// **Control:** ops that fit are windowed as before, flags clear.
#[test]
fn an_op_too_big_for_a_window_is_timed_whole_by_its_barriers() {
    use tt_isa::dm::{trace_window, TRACE_WINDOW_BARE as BARE, TRACE_WINDOW_LEAD_BARE as LEAD};
    let w = WINDOW_EVENTS;
    // Op 1 alone outruns a window; op 2 fits only with op 1 a bare lead.
    let stamps = [9, w, 9, 9];
    assert_eq!(
        window_at(&stamps, 0),
        Window {
            end: 1,
            lead_bare: false,
            bare: false
        }
    );
    assert_eq!(
        window_at(&stamps, 1),
        Window {
            end: 2,
            lead_bare: false,
            bare: true
        }
    );
    assert_eq!(
        window_at(&stamps, 2),
        Window {
            end: 4,
            lead_bare: true,
            bare: false
        }
    );
    assert_eq!(windows(&stamps, 0), 3);
    // Two ops that fit alone but not together: the second's lead is bare, not lost.
    assert_eq!(
        window_at(&[w - 20, w - 20], 1),
        Window {
            end: 2,
            lead_bare: true,
            bare: false
        }
    );
    assert!(outruns_a_window(w) && !outruns_a_window(w - BARE_STAMPS));
    // Control: small ops, one window, no flags.
    assert_eq!(
        window_at(&[9, 9, 9], 0),
        Window {
            end: 3,
            lead_bare: false,
            bare: false
        }
    );

    let mut p = three_ops();
    let t = p.traces.get_mut(&7).unwrap();
    t.stamps = vec![9, w, 9];
    t.ops[1].units_over = 2;
    let words: Vec<u32> = (0..3)
        .map(|_| {
            let word = p.next_window(7);
            p.mailbox.pending = None;
            word
        })
        .collect();
    assert_eq!(
        words.iter().map(|&x| trace_window(x)).collect::<Vec<_>>(),
        [(0, 1, 0), (0, 2, BARE), (1, 3, LEAD)]
    );
    // The bare window's replay, `lo` 0: op 0's barrier, then op 1's, and nothing of their
    // entries. Op 1's span alone is kept, apart from the stamped ops'.
    let bare = || {
        let mut v = vec![e(ev::LIST_BEGIN, 1, 0)];
        v.extend(entry(op::BARRIER, 1, 3));
        v.push(e(ev::LIST_END, 1, 4));
        v.push(e(ev::LIST_BEGIN, 1, 100));
        v.extend(entry(op::BARRIER, 141, 145));
        v.extend(entry(op::BARRIER, 201, 230));
        v.push(e(ev::LIST_END, 1, 251));
        v
    };
    p.next_window(7);
    p.mailbox.pending = None;
    p.next_window(7);
    p.drained(&[bare(), bare()]);
    let t = &p.traces[&7];
    assert_eq!(
        t.whole[1],
        [230 - 145],
        "op 1, from op 0's barrier to its own"
    );
    assert_eq!(t.bare_strays, 0, "barriers alone stamped");
    // The replay holds both spans it attributed, op 0's from its start and op 1's, within its
    // wall; one cycle more is told.
    let r = t.replay_records.last().unwrap();
    assert_eq!((r.ops, r.spans), (2, 145 - 100 + 230 - 145));
    assert!(spans_past_walls(&t.replay_records).is_empty());
    let mut forged = t.replay_records.clone();
    let last = forged.len() - 1;
    forged[last].spans = forged[last].wall.unwrap() + 1;
    assert_eq!(spans_past_walls(&forged), [last]);
    // Control: a replay that stamped every entry, read as a bare window and as a bare lead.
    assert_eq!(
        bare_strays(&replay(), true),
        3 * 2,
        "each op's launch and kernel wait"
    );
    assert_eq!(
        bare_strays(&replay(), false),
        2,
        "op 0's, up to its barrier"
    );
    assert!(t.samples.iter().all(Vec::is_empty), "nothing of its parts");
    assert_eq!(t.whole_medians(), [None, Some(85), None]);
    assert_eq!(t.covered_spans(), 85);
    let report = ProfileReport {
        ticks_per_us: 1.0,
        traces: p.traces.clone(),
        ..Default::default()
    };
    let s = report.summary(&|_| "T".into());
    let trace = &s[s.find("## Trace T").expect("the trace's section")..];
    assert!(
        trace.starts_with(
            "## Trace T\n\n**Covered: 1 of 3 ops (1 of them whole, by their barriers), 0.09 of \
                 0.15 ms a replay on the card.**"
        ),
        "{trace}"
    );
    assert!(
        s.contains("op 1 `x` (2 units, 928 stamps on the busiest): 85.0 us"),
        "{s}"
    );
    // Named beside the tables its stamps would have filled, not left as a blank there.
    assert!(
        s.contains(
            "**Not in the table above and the parts and kernel tables below: the ops whose \
                 stamps outran a window by themselves (1, 85.0 us a replay)"
        ) && s.contains("op 1 `x`, 85.0 us (928 stamps on its busiest unit,"),
        "{s}"
    );
    let tsv = report.tsv(&|_| "T".into());
    let rows: Vec<&str> = tsv.lines().skip(1).collect();
    assert_eq!(rows.len(), 1, "{tsv}");
    assert!(
        rows[0].starts_with("T\t1\tx\t") && rows[0].ends_with("\twhole"),
        "{tsv}"
    );
    assert!(tsv.lines().next().unwrap().ends_with("\ttimed"));
    // A window that starts timing at op 1 (`lo` 0, its lead bare) gives op 1 its own span,
    // not op 0's, timed from the replay's start. Control: the window from op 0.
    let mut p = three_ops();
    p.traces.get_mut(&7).unwrap().stamps = vec![w - 20, w - 20, 9];
    p.next_window(7);
    p.mailbox.pending = None;
    assert_eq!(trace_window(p.next_window(7)), (0, 3, LEAD));
    p.drained(&[bare(), bare()]);
    let t = &p.traces[&7];
    assert!(t.samples[0].is_empty());
    assert_eq!(
        t.samples[1].iter().map(|o| o.span).collect::<Vec<_>>(),
        [85]
    );
    let mut p = three_ops();
    p.traces.get_mut(&7).unwrap().stamps = vec![w - 20, w - 20, 9];
    assert_eq!(trace_window(p.next_window(7)), (0, 1, 0));
    p.drained(&[bare(), bare()]);
    assert_eq!(
        p.traces[&7].samples[0]
            .iter()
            .map(|o| o.span)
            .collect::<Vec<_>>(),
        [45]
    );
}

/// A window start (`TT_PROFILE_FROM`): the windows start at that op and wrap back to it, never
/// to those before it, which the summary names as never stamped. By label or section, the
/// first op that has it; a name no op has, or an index past the end, starts at the first.
/// **Control:** without it, the windows wrap to op 0.
#[test]
fn windows_start_at_the_op_asked_for() {
    let ops: Vec<OpInfo> = ["embed", "attn", "mlp", "attn"]
        .iter()
        .map(|&label| OpInfo {
            label,
            section: if label == "mlp" { "layer.1" } else { "" },
            ..OpInfo::default()
        })
        .collect();
    assert_eq!(WindowFrom::Op(2).index(&ops), 2);
    assert_eq!(WindowFrom::Op(9).index(&ops), 0);
    assert_eq!(WindowFrom::Named("attn").index(&ops), 1);
    assert_eq!(WindowFrom::Named("layer.1").index(&ops), 2);
    assert_eq!(WindowFrom::Named("none").index(&ops), 0);
    let firsts = |from| {
        let options = ProfileOptions {
            from,
            ..ProfileOptions::default()
        };
        let mut p = Profiler::new(options, 0);
        let ops = ops.clone();
        // One op a window: each op's stamps fill one.
        p.know_trace(7, || (ops, vec![WINDOW_EVENTS - 4; 4], true, Vec::new()));
        let firsts: Vec<u32> = (0..4)
            .map(|_| {
                let w = p.next_window(7);
                p.mailbox.pending = None;
                tt_isa::dm::trace_window(w).1
            })
            .collect();
        (firsts, p.traces[&7].windows())
    };
    assert_eq!(
        firsts(Some(WindowFrom::Named("attn"))),
        (vec![2, 3, 4, 2], 3)
    );
    assert_eq!(firsts(None), (vec![1, 2, 3, 4], 4), "the control");
    let mut out = String::new();
    let mut p = three_ops();
    p.traces.get_mut(&7).unwrap().from = 1;
    let r = p.report(0);
    r.left_out_line(&mut out, &r.traces[&7], "this table");
    assert!(
        out.contains("ops 0 to 0") && out.contains("op 1 `x`"),
        "{out}"
    );
    out.clear();
    let r = three_ops().report(0);
    r.left_out_line(&mut out, &r.traces[&7], "this table");
    assert!(out.is_empty(), "the control: {out}");
}

/// A profile that stopped after one window of three says so, with the replays it would take.
/// **Control:** once every op is stamped, it says nothing.
#[test]
fn a_partial_profile_says_what_it_covers() {
    let mut p = three_ops();
    p.traces.get_mut(&7).unwrap().stamps = vec![WINDOW_EVENTS - 4, WINDOW_EVENTS, 9];
    assert_eq!(windows(&p.traces[&7].stamps, 0), 3);
    let seen: Vec<u32> = (0..3)
        .map(|_| {
            let w = p.next_window(7);
            p.mailbox.pending = None;
            tt_isa::dm::trace_window(w).1
        })
        .collect();
    assert_eq!(seen, [1, 2, 3], "the windows counted are the windows taken");
    p.next_window(7);
    p.drained(&[replay(), replay()]);
    // `replay` stamps all three ops, the window only the first.
    for ops in &mut p.traces.get_mut(&7).unwrap().samples[1..] {
        ops.clear();
    }
    let report = |p: &Profiler| ProfileReport {
        ticks_per_us: 1.0,
        traces: p.traces.clone(),
        ..Default::default()
    };
    let thin = report(&p).thin_coverage();
    assert_eq!(thin.len(), 1);
    assert_eq!(
        (thin[0].trace, thin[0].covered, thin[0].ops),
        (7, p.traces[&7].covered(), 3)
    );
    assert_eq!((thin[0].replays, thin[0].needed), (1, 3));
    assert!(thin[0].share < COVERED_SHARE, "{thin:?}");
    let s = report(&p).summary(&|_| "T".into());
    assert!(s.contains("**Warning: this profile covers"), "{s}");
    assert!(
        s.contains("1 replays were stamped and one pass takes 3"),
        "{s}"
    );
    let mut whole = three_ops();
    whole.next_window(7);
    whole.drained(&[replay(), replay()]);
    assert!(report(&whole).thin_coverage().is_empty());
}

/// The negative control: a replay whose stamps outran unit 0's buffer attributes nothing (its
/// spans are timed there; its wall too, so only the longest other unit's is kept), and its ops
/// are named with the unit that overflowed.
#[test]
fn an_overflowed_replays_time_shows_as_uncovered_and_its_ops_are_named() {
    let mut p = three_ops();
    p.next_window(7);
    p.overflowed(0);
    p.drained(&[Vec::new(), replay()]);
    let t = &p.traces[&7];
    assert_eq!((t.replays, t.overflowed, t.covered()), (1, 1, 0));
    let r = &t.replay_records[0];
    assert_eq!(r.overflowed, vec![0]);
    assert_eq!((r.wall, r.wall_max, r.ops), (None, Some((1, 151)), 0));
    let report = ProfileReport {
        ticks_per_us: 1.0,
        traces: p.traces.clone(),
        ..Default::default()
    };
    let s = report.summary(&|_| "T".into());
    assert!(s.contains("Ops no replay stamped (3)"), "{s}");
    assert!(
        s.contains("0 `x` (y, 9 stamps est., overflowed on unit 0)"),
        "{s}"
    );
    // The next replay starts clean: no overflow carried over.
    p.next_window(7);
    p.drained(&[replay(), replay()]);
    let t = &p.traces[&7];
    assert!(t.replay_records[1].overflowed.is_empty());
    assert_eq!(t.covered(), 3);
}

/// A replay whose stamps outran another unit's buffer (an op of more stamps there than a
/// window holds, as a top-k's sort on two units) still gives its ops' spans from unit 0, where
/// spans are timed, and nothing of the overflowed unit.
#[test]
fn a_replay_that_overflowed_on_another_unit_is_timed_on_unit_0() {
    let mut p = three_ops();
    p.next_window(7);
    p.overflowed(1);
    p.drained(&[replay(), Vec::new()]);
    let t = &p.traces[&7];
    assert_eq!((t.replays, t.overflowed, t.spans_only), (1, 1, 1));
    assert_eq!(t.covered(), 3);
    let r = &t.replay_records[0];
    assert_eq!(r.overflowed, vec![1]);
    assert_eq!((r.wall, r.ops), (Some(151), 3));
    assert!(
        t.units.iter().all(Vec::is_empty),
        "no unit's work from a partial replay"
    );
    let report = ProfileReport {
        ticks_per_us: 1.0,
        traces: p.traces.clone(),
        ..Default::default()
    };
    let s = report.summary(&|_| "T".into());
    assert!(
        s.contains("(1 overflowed, 1 of them timed on unit 0 alone)"),
        "{s}"
    );
    assert!(!s.contains("Ops no replay stamped"), "{s}");
}
