//! The summary's tables of ops.

use super::*;

use crate::profile_mode::op_tables::section_tables;

/// The sections' table: sums by section, costliest span first, untimed ops counted but not
/// timed, crossings summed, no section named `(no section)`; nothing when no op names one.
#[test]
fn section_tables_sum_by_section_and_rank_call_sites() {
    let op = |section, label, entries, crossed| OpInfo {
        section,
        sections_crossed: crossed,
        entries,
        label,
        what: "",
        units: 1,
        bytes: OpBytes {
            read: 2_000_000,
            ..OpBytes::default()
        },
        unit_bytes: Vec::new(),
        writes_unread: Vec::new(),
        ..OpInfo::default()
    };
    let ops = [
        op("attn.qkv", "float_matmul", 10, 0),
        op("router", "row_products", 1, 0),
        op("attn.qkv", "float_mul", 5, 2),
        op("", "float_add", 100, 0),
    ];
    let spans = [Some(300), Some(500), None, Some(100)];
    let mut out = String::new();
    section_tables(&mut out, &ops, &spans, |c| c as f64 / 10.0);
    let row = |name: &str| {
        out.lines()
            .find(|l| l.starts_with(&format!("| {name} |")))
            .unwrap_or_else(|| panic!("{name}: {out}"))
            .to_string()
    };
    assert_eq!(
        row("attn.qkv"),
        "| attn.qkv | 2 | 1 | 30.0 | 33.3 | 15 | 12.9 | 4.0 | 0.0 | 2 |"
    );
    assert!(row("(no section)").starts_with("| (no section) | 1 | 1 | 10.0 |"));
    let order: Vec<usize> = ["router", "attn.qkv", "(no section)"]
        .iter()
        .map(|n| out.find(&format!("| {n} | ")).unwrap())
        .collect();
    assert!(order.windows(2).all(|w| w[0] < w[1]), "by time: {out}");
    assert!(
        out.contains("2 ops merged across a section boundary"),
        "{out}"
    );
    let by_entries = out.split("Call sites by entries").nth(1).unwrap();
    assert!(
        by_entries
            .lines()
            .nth(4)
            .unwrap()
            .starts_with("| (no section) | float_add |"),
        "{by_entries}"
    );
    let mut none = String::new();
    let plain: Vec<OpInfo> = ops
        .iter()
        .map(|o| OpInfo {
            section: "",
            ..o.clone()
        })
        .collect();
    section_tables(&mut none, &plain, &spans, |c| c as f64);
    assert!(none.is_empty(), "no section, no table: {none}");
}

/// F3's ceiling: the writer waits whose writes the next op leaves alone, whole where any
/// merged op does (the upper bound) and by the share that do (pro rata), on unit 0 and on the
/// unit that arrives last (the least wait at the barrier).
#[test]
fn f3s_ceiling_counts_the_writer_waits_the_next_op_need_not_wait_for() {
    let info = |unread: Vec<(u16, [u16; 2])>| OpInfo {
        section: "",
        sections_crossed: 0,
        entries: 0,
        label: "x",
        what: "y",
        units: 2,
        bytes: OpBytes::default(),
        unit_bytes: Vec::new(),
        writes_unread: unread,
        ..OpInfo::default()
    };
    let unit = |unit, wait, writer| UnitTime {
        unit,
        work: 0,
        wait,
        push: 0,
        drain: 0,
        words: 0,
        writer,
        release: ReleasePhases::default(),
    };
    let t = TraceSamples {
        ops: vec![
            // Unit 0: one of two merged ops leaves its writes alone; unit 1 arrives last.
            info(vec![(0, [1, 2]), (1, [0, 1])]),
            // Unit 0 arrives last; both leave theirs alone.
            info(vec![(0, [1, 1]), (1, [1, 1])]),
        ],
        units: vec![
            vec![unit(0, 50, 40), unit(1, 0, 30)],
            vec![unit(0, 0, 20), unit(1, 9, 10)],
        ],
        ..TraceSamples::default()
    };
    let time = |writer| OpTime {
        span: 500,
        writer,
        ..OpTime::default()
    };
    let report = ProfileReport {
        ticks_per_us: 1.0,
        ..Default::default()
    };
    let mut out = String::new();
    report.f3_lines(&mut out, &t, &[Some(time(40)), Some(time(20))]);
    // Unit 0: 60 us in all, 40 + 20 an upper bound, 20 + 20 pro rata, of 1,000.
    assert!(
        out.contains("| 0 | 0.060 | 2 | 0.060 (6.0%) | 0.040 (4.0%) |"),
        "{out}"
    );
    // The last unit: op 0's is unit 1 (30, none left alone), op 1's unit 0 (20, all).
    assert!(
        out.contains("| last to arrive | 0.050 | 1 | 0.020 (2.0%) | 0.020 (2.0%) |"),
        "{out}"
    );
    assert!(
        out.contains("2 of 2 covered ops' footprints known"),
        "{out}"
    );
    // Unknown footprints: no lines.
    let mut none = String::new();
    let blind = TraceSamples {
        ops: vec![info(Vec::new())],
        ..TraceSamples::default()
    };
    report.f3_lines(&mut none, &blind, &[Some(time(40))]);
    assert!(none.is_empty());
}

/// A product whose `B` was read ahead shows none of it in its slowest unit's span,
/// one that reads in its span shows its unit's rate over its own work, and an op that reads no
/// `B` is no product.
#[test]
fn the_products_table_sets_a_units_reads_against_its_span() {
    let bytes = |read: u64, b: u64, ahead: u64| OpBytes {
        read,
        b,
        ahead,
        ..OpBytes::default()
    };
    let op = |what, b: u64, ahead: u64, per_unit: Vec<(u16, OpBytes)>| OpInfo {
        section: "",
        sections_crossed: 0,
        entries: 0,
        label: "float_matmul",
        what,
        units: 2,
        bytes: bytes(b, b, ahead),
        unit_bytes: per_unit,
        writes_unread: Vec::new(),
        ..OpInfo::default()
    };
    let unit = |unit, work, push| UnitTime {
        unit,
        work,
        wait: 0,
        push,
        drain: 1,
        words: 0,
        writer: 0,
        release: ReleasePhases::default(),
    };
    let t = TraceSamples {
        ops: vec![
            // `o`: 2 MB of `B`, all read ahead; unit 1 the slowest.
            op(
                "ahead",
                2_000_000,
                2_000_000,
                vec![
                    (0, bytes(1_000_000, 1_000_000, 1_000_000)),
                    (1, bytes(1_000_000, 1_000_000, 1_000_000)),
                ],
            ),
            // `down`: 2 MB read in the span; unit 0 the slowest, 1 MB in 200 us.
            op(
                "in span",
                2_000_000,
                0,
                vec![
                    (0, bytes(1_000_000, 1_000_000, 0)),
                    (1, bytes(1_000_000, 1_000_000, 0)),
                ],
            ),
            // A product whose reads were skipped: still a product, nothing read ahead.
            OpInfo {
                section: "",
                sections_crossed: 0,
                entries: 0,
                label: "float_matmul",
                what: "matmul gather",
                units: 2,
                bytes: bytes(0, 0, 0),
                unit_bytes: Vec::new(),
                writes_unread: Vec::new(),
                ..OpInfo::default()
            },
            // No `B`: not a product.
            OpInfo {
                section: "",
                sections_crossed: 0,
                entries: 0,
                label: "float_add",
                what: "eltwise",
                units: 2,
                bytes: bytes(4096, 0, 0),
                unit_bytes: Vec::new(),
                writes_unread: Vec::new(),
                ..OpInfo::default()
            },
        ],
        units: vec![
            vec![unit(0, 10, 4), unit(1, 12, 5)],
            vec![unit(0, 200, 150), unit(1, 100, 80)],
            vec![unit(0, 8, 6), unit(1, 7, 5)],
            vec![unit(0, 5, 0), unit(1, 5, 0)],
        ],
        ..TraceSamples::default()
    };
    let time = |span, barrier| OpTime {
        span,
        barrier,
        kernels: 3,
        control: 1,
        data: span - barrier - 4,
        ..OpTime::default()
    };
    let report = ProfileReport {
        ticks_per_us: 1.0,
        ..Default::default()
    };
    let mut out = String::new();
    report.products_table(
        &mut out,
        &t,
        &[
            Some(time(100, 20)),
            Some(time(250, 40)),
            Some(time(10, 1)),
            Some(time(9, 2)),
        ],
    );
    // 1 MB a unit over a 100 us span reads as 10 GB/s; the slowest unit read none of it there.
    assert!(
        out.contains(
            "| float_matmul | ahead | 1 | 2 | 1000.0 | 100% | 100.0 | 20.0 / 3.0 / 1.0 / 76.0 | \
                 10.0 | 12.0 | 5.0 | 1.0 | 0.0 | 0.0 | 12.0 |"
        ),
        "{out}"
    );
    // Read in the span: the slowest unit's 1 MB over its 200 us is 5 GB/s.
    assert!(
        out.contains(
            "| float_matmul | in span | 1 | 2 | 1000.0 | 0% | 250.0 | 40.0 / 3.0 / 1.0 / 206.0 | \
                 4.0 | 200.0 | 150.0 | 1.0 | 1000.0 | 5.0 | 200.0 |"
        ),
        "{out}"
    );
    assert!(
        out.contains(
            "| float_matmul | matmul gather | 1 | 2 | 0.0 | - | 10.0 | 1.0 / 3.0 / 1.0 / 5.0 | \
                 0.0 | 8.0 | 6.0 | 1.0 | 0.0 | 0.0 | 8.0 |"
        ),
        "{out}"
    );
    assert!(!out.contains("float_add"), "{out}");
    // The longest span first.
    assert!(out.find("in span").unwrap() < out.find("| ahead |").unwrap());
    // Nothing that reads a `B`: no table.
    let mut none = String::new();
    let small = TraceSamples {
        ops: vec![t.ops[3].clone()],
        units: vec![t.units[3].clone()],
        ..TraceSamples::default()
    };
    report.products_table(&mut none, &small, &[Some(time(9, 2))]);
    assert!(none.is_empty());
}
