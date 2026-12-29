//! The detail's stamps and the counter sets.

use super::*;

/// Each named set takes one counter a bank, names every read, and refuses an unknown name.
#[test]
fn named_counter_sets_name_their_reads() {
    for (set, reads) in [("compute", 4), ("pack", 4), ("unpack", 4), ("noc", 6)] {
        let t = CounterTable::named(set).unwrap();
        assert_eq!(t.reads().len(), reads, "{set}");
        assert_eq!(t.names().len(), reads, "{set}");
        assert_eq!(t.names()[0], "cycles");
        assert!(t.names().iter().all(|n| !n.is_empty()), "{set}");
    }
    assert_eq!(
        CounterTable::named("compute").unwrap().names()[1..],
        ["FPU busy", "math had operands", "T1 held back"]
    );
    assert!(CounterTable::named("l1").unwrap_err().contains("compute"));
    // A table made from addresses has no names but the count of its reads.
    let raw = CounterTable::new(&[tt_isa::tensix::timestamper::WALL_CLOCK_L], &[]).unwrap();
    assert_eq!(raw.names(), [""]);
}

/// The two batches' role times: T0's wait, ready and pop, then T2's wait, reserved and push.
/// Tile counters at the default detail arm NC's log and nothing else of the pipeline detail's,
/// and size a replay's window by their own column; without counters the detail is as it was.
#[test]
fn counters_at_the_default_detail_add_nc_log_alone() {
    use tt_isa::dm::trace_mode as m;
    let counted = |detail, counters| ProfileOptions {
        detail,
        counters,
        ..ProfileOptions::default()
    };
    let table = CounterTable::named("compute").ok();
    let ops = counted(Detail::Ops, table);
    assert_eq!(ops.trace_mode() & !m::TOTALS, m::OPS | m::NC_LOG);
    assert!(ops.logs_nc());
    assert_eq!(ops.stamp_column(), OPS_WITH_COUNTERS);
    let plain = counted(Detail::Ops, None);
    assert_eq!(plain.trace_mode() & !m::TOTALS, m::OPS);
    assert!(!plain.logs_nc());
    assert_eq!(plain.stamp_column(), Detail::Ops as usize);
    let pipe = counted(Detail::Pipeline, table);
    assert_eq!(
        pipe.trace_mode() & !m::TOTALS,
        m::OPS | m::CREDITS | m::NC_LOG
    );
    assert!(pipe.logs_nc() && counted(Detail::Pipeline, None).logs_nc());
    assert_eq!(pipe.stamp_column(), Detail::Pipeline as usize);
    for d in [Detail::Full, Detail::Release] {
        assert!(!counted(d, None).logs_nc());
        assert_eq!(counted(d, None).stamp_column(), d as usize);
    }
}
