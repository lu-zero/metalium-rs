//! Two profiles of one trace against each other, by label and by product class.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::read::{classes, op_spans, parse, Op};

/// Profile `b` against profile `a` of the same trace: each label's spans summed over the ops both
/// stamped, and each product class's slowest unit summed over its ops, `b - a` in ms a step,
/// largest first. Ops only one profile stamped are counted and left out, so a difference is never
/// a coverage's.
pub(super) fn compare(
    ops: [&str; 2],
    skews: [&str; 2],
    source: &str,
    names: &[String],
) -> Result<String, String> {
    let mut out = String::new();
    let [a, b] = [op_spans(ops[0], source)?, op_spans(ops[1], source)?];
    let b_at: BTreeMap<u32, (&str, f64)> =
        b.iter().map(|(i, l, s)| (*i, (l.as_str(), *s))).collect();
    let mut labels: BTreeMap<&str, (u32, f64, f64)> = BTreeMap::new();
    let (mut only, mut differ) = (a.len() + b.len(), 0);
    for (i, label, span) in &a {
        let Some(&(bl, bs)) = b_at.get(i) else {
            continue;
        };
        only -= 2;
        if bl != label {
            differ += 1;
            continue;
        }
        let e = labels.entry(label).or_default();
        e.0 += 1;
        e.1 += span;
        e.2 += bs;
    }
    if differ > 0 {
        return Err(format!(
            "{differ} ops of {source} differ in label: not the same trace"
        ));
    }
    let (ta, tb): (f64, f64) = labels
        .values()
        .fold((0.0, 0.0), |s, v| (s.0 + v.1, s.1 + v.2));
    let _ = writeln!(
        out,
        "{source}: the ops both stamped, {:.3} -> {:.3} ms a step ({:+.3}); {only} stamped by one \
         only, left out.\n\n| label | ops | first ms | second ms | difference ms |\n|---|--:|--:|--:|--:|",
        ta / 1e3,
        tb / 1e3,
        (tb - ta) / 1e3
    );
    let mut rows: Vec<(&str, (u32, f64, f64))> = labels.into_iter().collect();
    rows.sort_by(|x, y| (y.1 .2 - y.1 .1).abs().total_cmp(&(x.1 .2 - x.1 .1).abs()));
    for (label, (n, sa, sb)) in rows.iter().take(15) {
        let _ = writeln!(
            out,
            "| {label} | {n} | {:.3} | {:.3} | {:+.3} |",
            sa / 1e3,
            sb / 1e3,
            (sb - sa) / 1e3
        );
    }
    let [pa, pb] = [
        parse(skews[0], None, source)?,
        parse(skews[1], None, source)?,
    ];
    let slowest = |ops: &[Op]| -> BTreeMap<String, (u32, f64)> {
        let mut by: BTreeMap<String, (u32, f64)> = BTreeMap::new();
        for (op, c) in ops.iter().zip(classes(ops, names)) {
            let e = by.entry(c).or_default();
            e.0 += 1;
            e.1 += op.units.iter().map(|u| u.work).fold(0.0, f64::max);
        }
        by
    };
    let (ca, cb) = (slowest(&pa), slowest(&pb));
    let _ = writeln!(
        out,
        "\nProducts by class, the slowest unit summed over the class's ops, ms a step.\n\n| class | \
         ops | first ms | second ms | difference ms |\n|---|--:|--:|--:|--:|"
    );
    // (class, (ops, ms) first, the same second where it has the class)
    type Row<'a> = (&'a String, (u32, f64), Option<(u32, f64)>);
    let mut rows: Vec<Row> = ca
        .iter()
        .map(|(c, &v)| (c, v, cb.get(c).copied()))
        .collect();
    rows.sort_by(|x, y| {
        let d = |r: &Row| r.2.map_or(0.0, |b| (b.1 - r.1 .1).abs());
        d(y).total_cmp(&d(x))
    });
    for (c, (n, sa), b) in rows {
        match b {
            Some((nb, sb)) if nb == n => {
                let _ = writeln!(
                    out,
                    "| {c} | {n} | {:.3} | {:.3} | {:+.3} |",
                    sa / 1e3,
                    sb / 1e3,
                    (sb - sa) / 1e3
                );
            }
            _ => {
                let _ = writeln!(
                    out,
                    "| {c} | {n} | {:.3} | - | not in both alike |",
                    sa / 1e3
                );
            }
        }
    }
    out.push('\n');
    Ok(out)
}
