//! `profile top`: a trace's ops by any column, taken together by label or section, or one by one.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::super::load::{trace_of_rows, Profile, Trace};
use super::super::tsv::Tsv;
use super::{by_label, group, mostly, number, share, strings, table, Answer, Group, Shape};

#[derive(Clone, Copy, PartialEq)]
pub(in crate::profile) enum By {
    Label,
    Op,
    Section,
}

/// The column `top` works out itself: an op's time over the best possible for its bytes, reads and
/// products.
const LOST: &str = "lost_us";

/// Whether a column's values add up over ops to something. A share, a rate or one unit's count does
/// not.
pub(super) fn adds_up(col: &str) -> bool {
    const WHOLE: [&str; 13] = [
        "reads",
        "writes",
        "entries",
        "launches",
        "batches",
        "tile_products",
        "flops",
        "flop_phases",
        "push_words",
        "dropped_stamps",
        "copied_words",
        "plain_reads",
        "copies",
    ];
    let one_place =
        col.starts_with("hottest_") || col.starts_with("mean_") || col.starts_with("work_p");
    !one_place
        && (WHOLE.contains(&col)
            || col.starts_with("reads_to_")
            || ["_us", "_bytes", "_reads", "_writes", "_mb", "_moves"]
                .iter()
                .any(|s| col.ends_with(s)))
}

fn value(ops: &Tsv, row: &[String], col: &str) -> Option<f64> {
    if col == LOST {
        Some(ops.num(row, "span_us")? - ops.num(row, "best_us")?)
    } else {
        ops.num(row, col)
    }
}

pub(in crate::profile) fn top(
    p: &Profile,
    want: Option<&str>,
    by: By,
    sort: &str,
    shape: Shape,
) -> Result<Answer, String> {
    let t = p.trace(want)?;
    let ops = &p.ops;
    ops.need(&[if sort == LOST { "best_us" } else { sort }])?;
    if by != By::Op && sort != LOST && !adds_up(sort) {
        return Err(format!(
            "`{sort}` does not add up over several ops: use --by op"
        ));
    }
    let groups = match by {
        By::Label => by_label(ops, &t.rows),
        By::Op => group(ops, &t.rows, |n| {
            ops.text(&ops.rows[n], "index").to_string()
        }),
        By::Section => {
            let of = sections(p, t)?;
            let index = |n: usize| ops.text(&ops.rows[n], "index").to_string();
            group(ops, &t.rows, |n| {
                of.get(&index(n))
                    .cloned()
                    .unwrap_or_else(|| "(no section)".into())
            })
        }
    };
    let mut blank = 0;
    let mut ranked: Vec<(Option<f64>, Group)> = groups
        .into_iter()
        .map(|g| {
            let v: Vec<f64> =
                g.1.iter()
                    .filter_map(|&n| value(ops, &ops.rows[n], sort))
                    .collect();
            blank += g.1.len() - v.len();
            ((!v.is_empty()).then(|| v.iter().sum()), g)
        })
        .collect();
    if ranked.iter().all(|(v, _)| v.is_none()) {
        return Err(format!("no op of {} has a number in `{sort}`", t.name));
    }
    // Stable, so equals stay by time; no value comes last.
    ranked.sort_by(|a, b| b.0.unwrap_or(f64::MIN).total_cmp(&a.0.unwrap_or(f64::MIN)));
    let extra = sort != "span_us";
    let mut head = match by {
        By::Op => strings(&["op", "us", "share", "units"]),
        _ => strings(&["ops", "us", "share", "us_each", "longest_op"]),
    };
    if extra {
        head.push(sort.into());
    }
    head.push("mostly".into());
    head.push(
        if by == By::Section {
            "section"
        } else {
            "label"
        }
        .into(),
    );
    let rows: Vec<Vec<String>> = ranked
        .iter()
        .map(|(v, (key, rows, us))| {
            let mut r = if by == By::Op {
                let units = ops.text(&ops.rows[rows[0]], "units");
                vec![
                    key.clone(),
                    format!("{us:.1}"),
                    share(*us, t.spans_us),
                    units.into(),
                ]
            } else {
                let span = |n: usize| ops.num(&ops.rows[n], "span_us").unwrap_or(0.0);
                let longest = rows
                    .iter()
                    .copied()
                    .max_by(|&a, &b| span(a).total_cmp(&span(b)));
                vec![
                    rows.len().to_string(),
                    format!("{us:.1}"),
                    share(*us, t.spans_us),
                    format!("{:.1}", us / rows.len() as f64),
                    longest
                        .map_or("", |n| ops.text(&ops.rows[n], "index"))
                        .into(),
                ]
            };
            if extra {
                r.push(v.map_or("-".into(), number));
            }
            r.push(mostly(ops, rows, *us));
            r.push(match by {
                By::Op => ops.text(&ops.rows[rows[0]], "label").into(),
                _ => key.clone(),
            });
            r
        })
        .collect();
    let mut body = table(
        &head,
        &rows,
        shape,
        if by == By::Op { "ops" } else { "groups" },
    );
    if blank > 0 && !shape.tsv {
        let _ = writeln!(
            body,
            "{blank} ops have no value in `{sort}`: left out of it, not counted as 0"
        );
    }
    Ok(Answer {
        head: t.coverage(),
        body,
    })
}

/// Each op's section by index (`waits.tsv` has them, where the run named its sections).
fn sections(p: &Profile, t: &Trace) -> Result<BTreeMap<String, String>, String> {
    let w = p.file("waits.tsv")?;
    w.need(&["source", "index", "section"])?;
    let of: BTreeMap<String, String> = trace_of_rows(&w)
        .into_iter()
        .zip(&w.rows)
        .filter(|(name, r)| *name == t.name && !w.text(r, "section").is_empty())
        .map(|(_, r)| {
            (
                w.text(r, "index").to_string(),
                w.text(r, "section").to_string(),
            )
        })
        .collect();
    if of.is_empty() {
        return Err(format!(
            "no op of {} is in a named section: profile with TT_SECTIONS=1",
            t.name
        ));
    }
    Ok(of)
}
