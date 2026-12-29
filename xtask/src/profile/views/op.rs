//! `profile op`: everything recorded of one op.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::super::load::{trace_of_rows, Profile, Trace};
use super::super::tsv::Tsv;
use super::{by_label, cut, number, parts, share, Answer, LABEL};

/// The rows of `file` for one op, or why there are none.
fn op_rows(p: &Profile, file: &str, trace: &str, index: &str) -> Result<(Tsv, Vec<usize>), String> {
    if !p.dir.join(file).is_file() {
        return Err(format!("not recorded (no {file})"));
    }
    let t = p.file(file)?;
    let rows: Vec<usize> = trace_of_rows(&t)
        .iter()
        .enumerate()
        .filter(|(n, name)| *name == trace && t.text(&t.rows[*n], "index") == index)
        .map(|(n, _)| n)
        .collect();
    if rows.is_empty() {
        return Err(format!("no line for this op in {file}"));
    }
    Ok((t, rows))
}

/// The op `want` names: an index, a label, or a part of one label.
fn pick(p: &Profile, t: &Trace, want: &str) -> Result<(usize, String), String> {
    let ops = &p.ops;
    let text = |n: usize, c: &str| ops.text(&ops.rows[n], c);
    if want.parse::<u64>().is_ok() {
        return match t.rows.iter().find(|&&n| text(n, "index") == want) {
            Some(&n) => Ok((n, String::new())),
            None if t
                .ops
                .is_some_and(|ops| want.parse::<usize>().is_ok_and(|w| w < ops)) =>
            {
                Err(format!(
                    "{} has an op {want}, but no replay of this profile timed it",
                    t.name
                ))
            }
            None => Err(format!("no op {want} in this profile of {}", t.name)),
        };
    }
    let mut groups = by_label(ops, &t.rows);
    if groups.iter().any(|g| g.0 == want) {
        groups.retain(|g| g.0 == want);
    } else {
        groups.retain(|g| g.0.contains(want));
    }
    match &groups[..] {
        [] => Err(format!(
            "no label of {} contains `{want}`: see `profile top`",
            t.name
        )),
        [(label, rows, _)] => {
            let span = |n: usize| ops.num(&ops.rows[n], "span_us").unwrap_or(0.0);
            let mut rows = rows.clone();
            rows.sort_by(|&a, &b| span(b).total_cmp(&span(a)));
            let note = if rows.len() == 1 {
                String::new()
            } else {
                let list: Vec<String> = rows
                    .iter()
                    .take(12)
                    .map(|&n| format!("{} ({:.0} us)", text(n, "index"), span(n)))
                    .collect();
                let more = if rows.len() > 12 { ", ..." } else { "" };
                format!(
                    "{} ops have the label `{}`; this is the longest: {}{more}\n",
                    rows.len(),
                    cut(label, LABEL),
                    list.join(", ")
                )
            };
            Ok((rows[0], note))
        }
        many => {
            let list: Vec<String> = many
                .iter()
                .take(12)
                .map(|(l, r, us)| {
                    format!(
                        "  op {} of {}, {us:.0} us: {}",
                        text(r[0], "index"),
                        r.len(),
                        cut(l, LABEL)
                    )
                })
                .collect();
            Err(format!(
                "`{want}` is in {} labels; name one, or an op by its index:\n{}",
                many.len(),
                list.join("\n")
            ))
        }
    }
}

pub(in crate::profile) fn op(
    p: &Profile,
    want: Option<&str>,
    which: &str,
    tsv: bool,
) -> Result<Answer, String> {
    let t = p.trace(want)?;
    let (n, note) = pick(p, t, which)?;
    let ops = &p.ops;
    let row = &ops.rows[n];
    let index = ops.text(row, "index");
    let num = |c: &str| ops.num(row, c);
    let mb = |c: &str| num(c).map(|v| v / 1e6);
    let mut out: Vec<(&str, String)> = Vec::new();
    let span = num("span_us").unwrap_or(0.0);
    out.push(("op", format!("{index} {}", ops.text(row, "label"))));
    out.push(("kernels", ops.text(row, "what").into()));
    out.push((
        "time",
        format!(
            "{span:.1} us, {} of the timed ops, on {} units (replays that timed it: {})",
            share(span, t.spans_us),
            ops.text(row, "units"),
            ops.text(row, "samples")
        ),
    ));
    let split = parts(ops, &[n]);
    out.push((
        "parts",
        if ops.text(row, "timed") == "whole" {
            "timed whole, by its barriers: what it spent the time on was not seen".into()
        } else if split.is_empty() {
            "not recorded (ops.tsv has no part_*_us columns)".into()
        } else {
            let v = split.iter().filter(|(_, us)| *us >= 0.005 * span);
            v.map(|(name, us)| format!("{name} {us:.1} us ({})", share(*us, span)))
                .collect::<Vec<_>>()
                .join(", ")
        },
    ));
    out.push((
        "best",
        match num("best_us") {
            Some(best) => format!(
                "{best:.1} us possible, held by {}; {:.1} us lost",
                ops.text(row, "best_limit"),
                span - best
            ),
            None => "not recorded".into(),
        },
    ));
    let mut traffic = format!(
        "{:.2} MB read in {} reads, {:.2} MB written",
        mb("read_bytes").unwrap_or(0.0),
        ops.text(row, "reads"),
        mb("write_bytes").unwrap_or(0.0)
    );
    if let Some(d) = num("distinct_read_bytes").filter(|d| *d > 0.0) {
        // Only reads whose place is known are counted in the distinct bytes.
        let placed = num("read_bytes").unwrap_or(0.0)
            - num("program_bytes").unwrap_or(0.0)
            - num("hidden_read_bytes").unwrap_or(0.0);
        let _ = write!(
            traffic,
            "; {:.2} MB of it different, read {:.1} times over",
            d / 1e6,
            placed / d
        );
    }
    out.push(("traffic", traffic));
    let sizes: Vec<String> = ops
        .header
        .iter()
        .filter_map(|c| Some((c.strip_prefix("reads_to_")?, num(c)?)))
        .filter(|(_, v)| *v > 0.0)
        .map(|(size, v)| format!("{} to {size} B", number(v)))
        .collect();
    if !sizes.is_empty() {
        out.push(("read sizes", sizes.join(", ")));
    }
    if let Some(idle) = num("idle_pct") {
        let pct = |c: &str| num(c).unwrap_or(0.0);
        out.push((
            "idle units",
            format!(
                "{idle:.0}% of the units' time: {:.0}% given nothing, {:.0}% done before the slowest, {:.0}% waiting for the other card{}",
                pct("unused_pct"),
                pct("uneven_pct"),
                pct("other_card_pct"),
                match ops.text(row, "slowest_had") {
                    "" => String::new(),
                    "neither" => "; the slowest had neither more entries nor more bytes".into(),
                    had => format!("; the slowest had {had}"),
                }
            ),
        ));
    }
    out.push((
        "units",
        op_rows(p, "skew.tsv", &t.name, index)
            .and_then(units)
            .unwrap_or_else(|e| e),
    ));
    out.push((
        "channels",
        op_rows(p, "channels.tsv", &t.name, index)
            .and_then(channels)
            .unwrap_or_else(|e| e),
    ));
    out.push((
        "mover",
        op_rows(p, "waits.tsv", &t.name, index)
            .and_then(mover)
            .unwrap_or_else(|e| e),
    ));
    let body = if tsv {
        out.iter().fold("field\tvalue\n".to_string(), |s, (k, v)| {
            s + k + "\t" + v + "\n"
        })
    } else {
        out.iter()
            .fold(String::new(), |s, (k, v)| s + &format!("{k:<10}  {v}\n"))
    };
    Ok(Answer {
        head: t.coverage() + &note,
        body,
    })
}

/// How the op's units compare: `skew.tsv`.
fn units((t, rows): (Tsv, Vec<usize>)) -> Result<String, String> {
    t.need(&["unit", "work_us"])?;
    let mut v: Vec<(f64, &str)> = rows
        .iter()
        .filter_map(|&n| Some((t.num(&t.rows[n], "work_us")?, t.text(&t.rows[n], "unit"))))
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (Some(least), Some(most)) = (v.first(), v.last()) else {
        return Err("no unit's work is recorded".into());
    };
    Ok(format!(
        "the slowest (unit {}) worked {:.1} us, the middle one {:.1}, the fastest (unit {}) {:.1}",
        most.1,
        most.0,
        v[v.len() / 2].0,
        least.1,
        least.0
    ))
}

/// Which memory channel served the most: `channels.tsv`.
fn channels((t, rows): (Tsv, Vec<usize>)) -> Result<String, String> {
    t.need(&["channel", "span_mb", "ahead_mb"])?;
    let mut by: BTreeMap<&str, f64> = BTreeMap::new();
    for &n in &rows {
        let r = &t.rows[n];
        let mb = t.num(r, "span_mb").unwrap_or(0.0) + t.num(r, "ahead_mb").unwrap_or(0.0);
        *by.entry(t.text(r, "channel")).or_default() += mb;
    }
    let total: f64 = by.values().sum();
    match by.iter().max_by(|a, b| a.1.total_cmp(b.1)) {
        Some((c, mb)) if total > 0.0 => Ok(format!(
            "the busiest ({c}) served {mb:.2} of {total:.2} MB, {} (an eighth is even)",
            share(*mb, total)
        )),
        _ => Ok("no reads from memory at a known place".into()),
    }
}

/// What the slowest unit's data mover did: `waits.tsv`.
fn mover((t, rows): (Tsv, Vec<usize>)) -> Result<String, String> {
    t.need(&["unit", "busy_us", "hidden_us", "mean_busy_us"])?;
    let r = &t.rows[rows[0]];
    let num = |c: &str| t.num(r, c).unwrap_or(0.0);
    let busy = num("busy_us");
    let mut v: Vec<(&str, f64)> = t
        .header
        .iter()
        .filter(|c| {
            !c.starts_with("mean_") && !["busy_us", "span_us", "hidden_us"].contains(&c.as_str())
        })
        .filter_map(|c| Some((c.strip_suffix("_us")?, num(c))))
        .filter(|(_, us)| *us > 0.0)
        .collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    let v: Vec<String> = v
        .iter()
        .take(5)
        .map(|(n, us)| format!("{n} {us:.1}"))
        .collect();
    Ok(format!(
        "busy {busy:.1} us on unit {} (mean {:.1}), {:.1} of it hidden behind the barrier before; mostly {}",
        t.text(r, "unit"),
        num("mean_busy_us"),
        num("hidden_us"),
        v.join(", ")
    ))
}
