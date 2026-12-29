//! `profile rows`: any file's rows, filtered, sorted and cut.

use std::fmt::Write as _;

use super::super::load::{trace_of_rows, Profile};
use super::super::tsv::{median, Tsv};
use super::top::adds_up;
use super::{cut, number, table, Answer, Shape};

/// One `--where`: a column, a comparison and what it is compared with.
#[derive(Debug, PartialEq)]
pub(in crate::profile) struct Filter {
    pub(super) col: String,
    pub(super) cmp: &'static str,
    pub(super) with: String,
}

impl Filter {
    pub(in crate::profile) fn parse(s: &str) -> Result<Filter, String> {
        let bad = || {
            format!(
                "--where '{s}': write <column><comparison><value>, with one of = != ~ !~ > >= < <="
            )
        };
        let at = s.find(['=', '!', '~', '>', '<']).ok_or_else(bad)?;
        let cmp = ["!=", "!~", ">=", "<=", "=", "~", ">", "<"]
            .into_iter()
            .find(|c| s[at..].starts_with(c))
            .ok_or_else(bad)?;
        let f = Filter {
            col: s[..at].trim().into(),
            cmp,
            with: s[at + cmp.len()..].trim().into(),
        };
        if f.col.is_empty() {
            return Err(bad());
        }
        if [">", ">=", "<", "<="].contains(&cmp) && f.with.parse::<f64>().is_err() {
            return Err(format!("--where '{s}': `{}` is not a number", f.with));
        }
        Ok(f)
    }

    /// A blank cell is no number, so it is never greater, less or equal to one.
    fn keeps(&self, t: &Tsv, row: &[String]) -> bool {
        let text = t.text(row, &self.col);
        let both = t.num(row, &self.col).zip(self.with.parse::<f64>().ok());
        let same = both.map_or(text == self.with, |(a, b)| a == b);
        match self.cmp {
            "=" => same,
            "!=" => !same,
            "~" => text.contains(&self.with),
            "!~" => !text.contains(&self.with),
            cmp => both.is_some_and(|(a, b)| match cmp {
                ">" => a > b,
                ">=" => a >= b,
                "<" => a < b,
                _ => a <= b,
            }),
        }
    }
}

/// What `rows` is asked for.
#[derive(Default)]
pub(in crate::profile) struct Query {
    pub(in crate::profile) trace: Option<String>,
    pub(in crate::profile) filters: Vec<Filter>,
    pub(in crate::profile) cols: Vec<String>,
    pub(in crate::profile) sort: Option<String>,
    pub(in crate::profile) ascending: bool,
}

/// `file` as the profile's own: `ops`, `ops.tsv`; or an error that lists what there is.
fn open(p: &Profile, file: &str) -> Result<Tsv, String> {
    let name = format!("{}.tsv", file.trim_end_matches(".tsv"));
    if !file.contains('/') && p.dir.join(&name).is_file() {
        return p.file(&name);
    }
    let mut have: Vec<String> = std::fs::read_dir(&p.dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            Some(
                e.file_name()
                    .to_string_lossy()
                    .strip_suffix(".tsv")?
                    .to_string(),
            )
        })
        .collect();
    have.sort();
    Err(format!(
        "no `{file}` in this profile; it has: {}",
        have.join(", ")
    ))
}

pub(in crate::profile) fn columns(p: &Profile, file: &str) -> Result<Answer, String> {
    let t = open(p, file)?;
    let mut body = String::new();
    for c in &t.header {
        let example = t.rows.iter().map(|r| t.text(r, c)).find(|v| !v.is_empty());
        let _ = writeln!(
            body,
            "{c}\t{}",
            cut(example.unwrap_or("(always blank)"), 60)
        );
    }
    Ok(Answer {
        head: format!(
            "{} rows, {} columns, each with its first value:\n",
            t.rows.len(),
            t.header.len()
        ),
        body,
    })
}

pub(in crate::profile) fn rows(
    p: &Profile,
    file: &str,
    q: &Query,
    shape: Shape,
) -> Result<Answer, String> {
    let t = open(p, file)?;
    let named: Vec<&str> = q
        .filters
        .iter()
        .map(|f| f.col.as_str())
        .chain(q.cols.iter().map(String::as_str))
        .chain(q.sort.as_deref())
        .collect();
    t.need(&named)?;
    let (trace, head) = match &q.trace {
        Some(want) => {
            let trace = p.trace(Some(want))?;
            (Some(trace.name.as_str()), trace.coverage())
        }
        None => (None, format!("{}\n", p.list())),
    };
    let of = trace_of_rows(&t);
    let mut kept: Vec<&Vec<String>> = t
        .rows
        .iter()
        .zip(&of)
        .filter(|(r, name)| {
            trace.is_none_or(|t| t == *name) && q.filters.iter().all(|f| f.keeps(&t, r))
        })
        .map(|(r, _)| r)
        .collect();
    if let Some(sort) = &q.sort {
        let numbers = kept.iter().any(|r| t.num(r, sort).is_some());
        kept.sort_by(|a, b| {
            let order = if numbers {
                // Blank cells last, either way round.
                match (t.num(a, sort), t.num(b, sort)) {
                    (Some(x), Some(y)) => x.total_cmp(&y),
                    (x, y) => return y.is_some().cmp(&x.is_some()),
                }
            } else {
                t.text(a, sort).cmp(t.text(b, sort))
            };
            if q.ascending {
                order
            } else {
                order.reverse()
            }
        });
    }
    // Without --cols: what tells rows apart, and what was asked about; all of a narrow file.
    let mut cols = q.cols.clone();
    if cols.is_empty() {
        const TELLS: [&str; 10] = [
            "source", "index", "replay", "unit", "channel", "port", "eighth", "batch", "entry",
            "name",
        ];
        cols = if t.header.len() <= 12 {
            t.header.clone()
        } else {
            let mut v: Vec<String> = Vec::new();
            for c in TELLS
                .into_iter()
                .chain(["span_us", "wall_us", "work_us"])
                .chain(named.iter().copied())
                .chain(["label"])
            {
                let known = trace.is_some() && c == "source";
                if t.has(c) && !known && !v.iter().any(|x| x == c) {
                    v.push(c.into());
                }
            }
            // The label last, where it can be long.
            v.retain(|c| c != "label");
            v.extend(t.has("label").then(|| "label".into()));
            v
        };
    }
    let cells: Vec<Vec<String>> = kept
        .iter()
        .map(|r| cols.iter().map(|c| t.text(r, c).to_string()).collect())
        .collect();
    let mut body = table(&cols, &cells, shape, "rows");
    if !shape.tsv {
        let _ = write!(body, "{} of {} rows match", kept.len(), t.rows.len());
        // Replays repeat one another, so their middle says more than their sum.
        let repeats = t.has("replay");
        let sums: Vec<String> = cols
            .iter()
            .filter(|c| adds_up(c))
            .map(|c| {
                let v: Vec<f64> = kept.iter().filter_map(|r| t.num(r, c)).collect();
                let v = if repeats { median(v) } else { v.iter().sum() };
                format!("{c} {}", number(v))
            })
            .collect();
        if !sums.is_empty() && kept.len() > 1 {
            let how = if repeats { "the median" } else { "the sum" };
            let _ = write!(body, "; {how} of all of them: {}", sums.join(", "));
        }
        body.push('\n');
        if q.cols.is_empty() && cols.len() < t.header.len() {
            let _ = writeln!(
                body,
                "{} other columns: --columns lists them, --cols a,b picks",
                t.header.len() - cols.len()
            );
        }
    }
    Ok(Answer { head, body })
}
