//! The report's parts on small profiles written here.

use super::fit::{fit, granule, spearman};
use super::read::{batch_counts, classes, Op, Unit};
use super::*;

const HEADER: &str = "source\tindex\tlabel\twhat\tunit\tsamples\twork_us\twait_us\tspan_mb\t\
                          ahead_mb\tspan_gbps\tpush_us\tdrain_us\tpush_words\twork_p10_us\twork_p90_us";

fn line(index: u32, label: &str, what: &str, unit: u16, work: f64, mb: f64) -> String {
    format!(
        "Step(64)\t{index}\t{label}\t{what}\t{unit}\t5\t{work}\t0\t{mb}\t0\t0\t0\t0\t0\t{}\t{}",
        work - 1.0,
        work + 1.0
    )
}

/// Two layers of `o` (2 units), `gate|up` (4 units), between a first and a last product, and
/// an op that is no product.
fn skew() -> String {
    let mut s = vec![HEADER.to_string()];
    s.push(line(0, "float_matmul + rope", "first", 0, 10.0, 1.0));
    s.push(line(1, "rms_norm", "norm", 0, 99.0, 0.0));
    for (base, slow) in [(2, 0u16), (4, 1)] {
        s.push(line(base, "float_matmul", "o", 0, 20.0, 1.0));
        s.push(line(base, "float_matmul", "o", 1, 20.0, 1.0));
        // gate|up: units 0-2 read 2 MB, unit 3 reads none; one reader is slower.
        for u in 0..4u16 {
            let (work, mb) = match u {
                3 => (5.0, 0.0),
                _ if u == slow => (45.0, 2.0),
                _ => (25.0, 2.0),
            };
            s.push(line(base + 1, "float_matmul", "gu", u, work, mb));
        }
    }
    s.push(line(9, "float_matmul", "head", 0, 50.0, 3.0));
    s.push(line(0, "float_matmul", "first", 0, 1.0, 1.0).replace("Step(64)", "Step(128)"));
    s.join("\n")
}

/// `ops.tsv` with `(index, label, span_us)` rows of `Step(64)`, and one of another source.
fn ops_tsv(rows: &[(u32, &str, f64)]) -> String {
    let mut s = vec!["source\tindex\tlabel\twhat\tunits\tsamples\tspan_us".to_string()];
    for (i, l, us) in rows {
        s.push(format!("Step(64)\t{i}\t{l}\tw\t1\t3\t{us}"));
    }
    s.push("Step(128)\t0\tx\tw\t1\t3\t1000".into());
    s.join("\n")
}

#[test]
fn a_comparison_takes_the_ops_both_stamped_and_puts_the_largest_difference_first() {
    let a = ops_tsv(&[
        (0, "rms_norm", 10.0),
        (1, "float_add", 5.0),
        (2, "rms_norm", 10.0),
        (3, "x", 7.0),
    ]);
    // Op 3 only in the first: left out, not a difference. rms_norm 200 us slower.
    let b = ops_tsv(&[
        (0, "rms_norm", 110.0),
        (1, "float_add", 6.0),
        (2, "rms_norm", 110.0),
    ]);
    let slower = skew().replace("\t45\t", "\t245\t");
    let r = compare([&a, &b], [&skew(), &slower], "Step(64)", &[]).unwrap();
    assert!(
        r.contains("0.025 -> 0.226 ms a step (+0.201); 1 stamped by one only"),
        "{r}"
    );
    let rows: Vec<&str> = r.lines().filter(|l| l.starts_with("| ")).collect();
    assert!(
        rows[1].starts_with("| rms_norm | 2 | 0.020 | 0.220 | +0.200 |"),
        "{r}"
    );
    // The slow gate|up unit (45 -> 245 us in both layers) is its class's 0.4 ms.
    assert!(
        r.contains("| slot 1 (gu, 4 units) | 2 | 0.090 | 0.490 | +0.400 |"),
        "{r}"
    );
    // Not the same trace: refused.
    let c = ops_tsv(&[(0, "float_add", 1.0)]);
    assert!(compare([&a, &c], [&skew(), &skew()], "Step(64)", &[]).is_err());
}

#[test]
fn products_are_read_from_their_source_and_classed_by_the_layers_period() {
    let ops = parse(&skew(), None, "Step(64)").unwrap();
    assert_eq!(
        ops.iter().map(|o| o.index).collect::<Vec<_>>(),
        [0, 2, 3, 4, 5, 9],
        "products only, from Step(64) only"
    );
    assert_eq!(
        ops[2].units[0].spread,
        Some((44.0, 46.0)),
        "the slow unit, work 45"
    );
    let names = ["o".to_string(), "gate|up".to_string()];
    assert_eq!(
        classes(&ops, &names),
        ["first", "o", "gate|up", "o", "gate|up", "last"]
    );
    assert_eq!(classes(&ops, &[])[1], "slot 0 (o, 2 units)");
    // Ten layers, one of whose `o` ran on one unit: still `o`.
    let op = |index, what: &str, units: u16| Op {
        index,
        what: what.into(),
        units: (0..units)
            .map(|unit| Unit {
                unit,
                work: 1.0,
                span_mb: 0.0,
                spread: None,
                batches: None,
            })
            .collect(),
    };
    let mut many = vec![op(0, "first", 1)];
    for l in 0..10u32 {
        many.push(op(2 * l + 1, "o", if l == 6 { 1 } else { 2 }));
        many.push(op(2 * l + 2, "gu", 3));
    }
    many.push(op(99, "head", 3));
    let c = classes(&many, &names);
    assert_eq!(c.iter().filter(|c| *c == "o").count(), 10, "{c:?}");
    assert_eq!(c.iter().filter(|c| *c == "gate|up").count(), 10);
}

#[test]
fn the_even_and_rate_weighted_deals_follow_from_the_units_line() {
    let unit = |unit, work, span_mb| Unit {
        unit,
        work,
        span_mb,
        spread: None,
        batches: None,
    };
    let op = Op {
        index: 3,
        what: "gu".into(),
        units: vec![unit(0, 45.0, 2.0), unit(1, 25.0, 2.0), unit(2, 5.0, 0.0)],
    };
    let f = fit(&op, PEAK_GBPS, None); // works 45, 25, 5 at 2, 2, 0 MB
    assert_eq!((f.slowest, f.slowest_unit), (45.0, 0));
    assert!((f.mean - 25.0).abs() < 1e-9);
    // The line: x = 2, 2, 0 and y = 45, 25, 5: b = 15 us a MB, a = 5 us.
    assert!(
        (f.b - 15.0).abs() < 1e-9 && (f.a - 5.0).abs() < 1e-9,
        "{f:?}"
    );
    // Even: 4 MB over three units at the line.
    assert!((f.even - (5.0 + 15.0 * 4.0 / 3.0)).abs() < 1e-9);
    // Ideal: readers cost 20 and 10 us a MB above 5 us; unit 2 takes their median (the
    // upper of the two, 20). 4 MB / (1/20 + 1/10 + 1/20) + 5 = 25 us.
    assert!((f.ideal - 25.0).abs() < 1e-9, "{}", f.ideal);
    // Whole 2 MB columns: the first to unit 1 (5 + 2 x 10 = 25 us); the second costs 45 us
    // anywhere (unit 1 again, or 20 us a MB on unit 0 or on unit 2 at the median): whole
    // columns cannot beat today's 45 here, though the fluid ideal says 25.
    assert_eq!(f.granule, Some(2.0));
    assert!((f.whole.unwrap() - 45.0).abs() < 1e-9, "{f:?}");
    // A card that reads 0.1 GB/s takes 4 MB in 40 ms, not 25 us.
    assert!((fit(&op, 0.1, None).ideal - 40_000.0).abs() < 1e-6);
    // A column of 4 MB named: one column, on unit 1 (5 + 4 x 10 = 45 us).
    let named = fit(&op, PEAK_GBPS, Some(4.0));
    assert_eq!(named.granule, Some(4.0));
    assert!((named.whole.unwrap() - 45.0).abs() < 1e-9, "{named:?}");
    assert_eq!(f.modal, [0, 1]);
    assert!((f.residuals[&0] - 10.0).abs() < 1e-9);
}

#[test]
fn the_report_names_the_slow_unit_and_its_saving_and_lists_a_class() {
    let ops = parse(&skew(), None, "Step(64)").unwrap();
    let names = ["o".to_string(), "gate|up".to_string()];
    let model = Model {
        peak_gbps: PEAK_GBPS,
        columns: BTreeMap::new(),
    };
    let r = report(&ops, &names, Some("gate|up"), &model);
    // gate|up: works 45, 25, 25, 5 at 2, 2, 2, 0 MB: the line is 5 + 40/3 us a MB, the
    // readers cost 20, 10 and 10 us a MB above 5, unit 3 takes their median (10), so the
    // fluid ideal is 5 + 6 / (1/20 + 3/10) = 22.1 us; in whole 2 MB columns, one each to the
    // three 10 us a MB units, 25 us, and the saving 2 x 20 us = 0.040 ms.
    let row = r.lines().find(|l| l.starts_with("| gate|up |")).unwrap();
    assert!(row.contains("| 22.1 | 2.000 | 25.0 | 0.040 |"), "{row}");
    // Unit 0 is slow in layer 0 and unit 1 in layer 1: residual ranks (2, 0.5, 0.5) against
    // (0.5, 2, 0.5) correlate at -0.5, no stable position.
    assert!(row.contains("| -0.50 |"), "{row}");
    assert!(row.contains("0 x1, 1 x1"), "{row}");
    // `o` reads alike on every unit: no line, no saving.
    let o = r.lines().find(|l| l.starts_with("| o |")).unwrap();
    assert!(o.contains("| 0.000 |") && o.contains("| - |"), "{o}");
    assert!(r.contains("| 3 | 0.000 | 5.0 |"), "unit 3 listed:\n{r}");
}

#[test]
fn batch_counts_are_lines_per_unit_and_op() {
    let p = "source\tindex\tlabel\twhat\tunit\tbatch\n\
                 Step(64)\t3\tfloat_matmul\tgu\t1\t0\n\
                 Step(64)\t3\tfloat_matmul\tgu\t1\t1\n\
                 Step(128)\t3\tfloat_matmul\tgu\t1\t0\n";
    let b = batch_counts(p, "Step(64)").unwrap();
    assert_eq!(b.get(&(3, 1)), Some(&2));
    let ops = parse(&skew(), Some(p), "Step(64)").unwrap();
    assert_eq!(ops[2].units[1].batches, Some(2));
    assert_eq!(ops[2].units[0].batches, None);
    assert_eq!(classes(&ops, &[]).len(), ops.len());
}

#[test]
fn a_column_is_the_least_share_or_gap_that_divides_every_share() {
    let g = granule([0.406, 0.270, 0.0, 0.406].into_iter(), 0.406).unwrap();
    assert!((g - 0.136).abs() < 1e-9, "{g}");
    assert_eq!(granule([2.0, 3.0].into_iter(), 3.0), Some(1.0));
    // 1.0 and 1.5 leave a gap of 0.5, which divides both; 1.0 and 1.3 leave none that does.
    assert_eq!(granule([1.0, 1.5].into_iter(), 1.5), Some(0.5));
    assert_eq!(granule([1.0, 1.3].into_iter(), 1.3), None);
    assert_eq!(granule([0.0, 0.0].into_iter(), 0.0), None);
}

#[test]
fn spearman_is_one_for_the_same_order_and_minus_one_reversed() {
    assert_eq!(spearman(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]), Some(1.0));
    assert_eq!(spearman(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]), Some(-1.0));
    assert_eq!(spearman(&[1.0, 2.0], &[1.0, 2.0]), None);
}
