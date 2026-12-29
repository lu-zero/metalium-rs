//! `profile show`: a run's traces, and where each one's time goes.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use super::super::load::{Profile, Trace};
use super::super::tsv::median;
use super::{by_label, cut, part_columns, parts, share, strings, table, Answer, Shape, LABEL};

/// How many labels `show` names a trace.
const LABELS: usize = 5;

pub(in crate::profile) fn show(
    root: &Path,
    p: &Profile,
    want: Option<&str>,
    shape: Shape,
) -> Result<Answer, String> {
    let traces: Vec<&Trace> = match want {
        Some(_) => vec![p.trace(want)?],
        None => p.traces.iter().collect(),
    };
    let columns = part_columns(&p.ops);
    if shape.tsv {
        let mut head = strings(&[
            "trace", "ops", "timed", "whole", "spans_us", "wall_us", "lead_us",
        ]);
        head.extend(columns.iter().map(|(c, _)| c.clone()));
        let rows: Vec<Vec<String>> = traces
            .iter()
            .map(|t| {
                let us = |v: Option<f64>| v.map_or(String::new(), |v| format!("{v:.3}"));
                let mut r = vec![
                    t.name.clone(),
                    t.ops.map_or(String::new(), |n| n.to_string()),
                    t.rows.len().to_string(),
                    t.whole.to_string(),
                    us(Some(t.spans_us)),
                    us(t.wall_us()),
                    us((!t.leads.is_empty()).then(|| median(t.leads.clone()))),
                ];
                let by: BTreeMap<String, f64> = parts(&p.ops, &t.rows).into_iter().collect();
                r.extend(
                    columns
                        .iter()
                        .map(|(_, n)| us(Some(by.get(n).copied().unwrap_or(0.0)))),
                );
                r
            })
            .collect();
        return Ok(Answer {
            head: traces.iter().map(|t| t.coverage()).collect(),
            body: table(
                &head,
                &rows,
                Shape {
                    rows: None,
                    tsv: true,
                },
                "traces",
            ),
        });
    }
    let mut out = String::new();
    for t in &traces {
        out.push('\n');
        out += &t.coverage();
        if !t.walls.is_empty() {
            let _ = writeln!(
                out,
                "  replays: {} timed; the median waits {:.2} ms before it starts (programs put back, lists queued)",
                t.walls.len(),
                median(t.leads.clone()) / 1e3
            );
        }
        if t.rows.is_empty() {
            continue;
        }
        let split = parts(&p.ops, &t.rows);
        if columns.is_empty() {
            out += "  where the time went: not recorded in this profile (ops.tsv has no part_*_us columns)\n";
        } else if !split.is_empty() {
            let v: Vec<String> = split
                .iter()
                .filter(|(_, us)| *us >= 0.005 * t.spans_us)
                .map(|(n, us)| format!("{n} {}", share(*us, t.spans_us)))
                .collect();
            let _ = writeln!(out, "  where the time went: {}", v.join(", "));
        }
        if t.whole > 0 {
            let us: f64 = t
                .rows
                .iter()
                .map(|&n| &p.ops.rows[n])
                .filter(|r| p.ops.text(r, "timed") == "whole")
                .filter_map(|r| p.ops.num(r, "span_us"))
                .sum();
            let _ = writeln!(
                out,
                "  timed whole, so not split: {} ops, {}",
                t.whole,
                share(us, t.spans_us)
            );
        }
        let groups = by_label(&p.ops, &t.rows);
        for (label, rows, us) in groups.iter().take(LABELS) {
            let _ = writeln!(
                out,
                "  {:>9.2} ms {:>6}  {:>4} ops  {}",
                us / 1e3,
                share(*us, t.spans_us),
                rows.len(),
                cut(label, LABEL)
            );
        }
        if groups.len() > LABELS {
            let _ = writeln!(
                out,
                "  ... {} more labels: profile top --trace '{}'",
                groups.len() - LABELS,
                t.name
            );
        }
    }
    Ok(Answer {
        head: format!("{}\n", p.dir.strip_prefix(root).unwrap_or(&p.dir).display()),
        body: out,
    })
}
