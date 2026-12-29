//! What `cargo xtask profile`'s commands print.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::tsv::Tsv;

mod ls;
mod op;
mod rows;
mod show;
mod top;

pub(super) use ls::ls;
pub(super) use op::op;
pub(super) use rows::{columns, rows, Filter, Query};
pub(super) use show::show;
pub(super) use top::{top, By};

/// An answer: how much of the trace it rests on, then the answer itself. Kept apart so that
/// `--tsv` can leave nothing but rows on stdout.
#[derive(Debug)]
pub(super) struct Answer {
    pub(super) head: String,
    pub(super) body: String,
}

/// How many rows to print, and how.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    /// `None` for all of them.
    pub(super) rows: Option<usize>,
    pub(super) tsv: bool,
}

/// The longest label printed in a table; `profile op` and `--tsv` print it whole.
const LABEL: usize = 110;

fn cut(s: &str, n: usize) -> String {
    match s.char_indices().nth(n) {
        Some((i, _)) => format!("{}...", &s[..i]),
        None => s.to_string(),
    }
}

/// `rows` under `head`: aligned with the last column to the left, or tab-separated.
fn table(head: &[String], rows: &[Vec<String>], shape: Shape, what: &str) -> String {
    let shown = &rows[..shape.rows.unwrap_or(rows.len()).min(rows.len())];
    let mut out = String::new();
    if shape.tsv {
        for r in std::iter::once(head).chain(shown.iter().map(Vec::as_slice)) {
            let _ = writeln!(out, "{}", r.join("\t"));
        }
    } else {
        let all = || std::iter::once(head).chain(shown.iter().map(Vec::as_slice));
        let width = |c: usize| {
            all()
                .map(|r| cut(&r[c], LABEL).chars().count())
                .max()
                .unwrap_or(0)
        };
        let widths: Vec<usize> = (0..head.len()).map(width).collect();
        for r in all() {
            let (last, first) = r.split_last().expect("a column");
            for (c, w) in first.iter().zip(&widths) {
                let _ = write!(out, "{:>w$}  ", cut(c, LABEL));
            }
            let _ = writeln!(out, "{}", cut(last, LABEL));
        }
        if shown.len() < rows.len() {
            let _ = writeln!(
                out,
                "... {} more {what} not shown (-n <count> or --all)",
                rows.len() - shown.len()
            );
        }
    }
    out
}

fn strings(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

fn share(part: f64, of: f64) -> String {
    if of > 0.0 {
        format!("{:.1}%", 100.0 * part / of)
    } else {
        "-".into()
    }
}

/// A number as short as it can be read: whole where it is whole.
fn number(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{v:.0}")
    } else {
        format!("{v:.3}")
    }
}

/// `ops.tsv`'s columns that split an op's span: `(column, name)`.
fn part_columns(ops: &Tsv) -> Vec<(String, String)> {
    let name = |c: &str| Some(c.strip_prefix("part_")?.strip_suffix("_us")?.to_string());
    ops.header
        .iter()
        .filter_map(|c| Some((c.clone(), name(c)?)))
        .collect()
}

/// The parts of `rows`' spans, largest first, us.
fn parts(ops: &Tsv, rows: &[usize]) -> Vec<(String, f64)> {
    let sum = |c: &str| {
        rows.iter()
            .filter_map(|&n| ops.num(&ops.rows[n], c))
            .sum::<f64>()
    };
    let mut v: Vec<(String, f64)> = part_columns(ops)
        .into_iter()
        .map(|(c, name)| (name, sum(&c)))
        .filter(|(_, us)| *us > 0.0)
        .collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v
}

/// The two largest parts in brief: `issue 43%, land 23%`.
fn mostly(ops: &Tsv, rows: &[usize], span: f64) -> String {
    let v: Vec<String> = parts(ops, rows)
        .into_iter()
        .take(2)
        .map(|(name, us)| format!("{name} {:.0}%", 100.0 * us / span.max(1e-9)))
        .collect();
    if v.is_empty() {
        "not split".into()
    } else {
        v.join(", ")
    }
}

/// Ops taken together: their name, their rows in `ops.tsv` and their time, us.
type Group = (String, Vec<usize>, f64);

/// Each label's ops and time, the costliest first.
fn by_label(ops: &Tsv, rows: &[usize]) -> Vec<Group> {
    group(ops, rows, |n| ops.text(&ops.rows[n], "label").to_string())
}

fn group(ops: &Tsv, rows: &[usize], key: impl Fn(usize) -> String) -> Vec<Group> {
    let mut by: BTreeMap<String, (Vec<usize>, f64)> = BTreeMap::new();
    for &n in rows {
        let e = by.entry(key(n)).or_default();
        e.0.push(n);
        e.1 += ops.num(&ops.rows[n], "span_us").unwrap_or(0.0);
    }
    let mut v: Vec<_> = by.into_iter().map(|(k, (r, us))| (k, r, us)).collect();
    v.sort_by(|a, b| b.2.total_cmp(&a.2));
    v
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
