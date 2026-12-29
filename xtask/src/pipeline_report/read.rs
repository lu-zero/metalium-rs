//! The profile's files as product ops and their units, and each op's class.

use std::collections::BTreeMap;

use crate::profile::tsv::Tsv;

/// One unit's line on one op.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Unit {
    pub(super) unit: u16,
    pub(super) work: f64,
    pub(super) span_mb: f64,
    /// `(p10, p90)` of `work` over the replays, where the profile has them.
    pub(super) spread: Option<(f64, f64)>,
    /// Its streamed batches in the replay `pipeline.tsv` holds, where it has them.
    pub(super) batches: Option<u32>,
}

/// One product op of the source.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Op {
    pub(super) index: u32,
    pub(super) what: String,
    pub(super) units: Vec<Unit>,
}

/// A cell's value, or an error naming its file, line (rows are counted from 0) and column.
fn cell<T: std::str::FromStr<Err: std::fmt::Display>>(
    t: &Tsv,
    file: &str,
    n: usize,
    col: &str,
) -> Result<T, String> {
    t.text(&t.rows[n], col)
        .parse()
        .map_err(|e| format!("{file} line {}: {col}: {e}", n + 2))
}

/// The lines of `t` (by number) that belong to `source` and are whole.
fn lines_of<'a>(t: &'a Tsv, source: &'a str) -> impl Iterator<Item = usize> + 'a {
    let whole = move |r: &[String]| r.len() >= t.header.len() && t.text(r, "source") == source;
    (0..t.rows.len()).filter(move |&n| whole(&t.rows[n]))
}

/// The source's product ops, in index order, each with its units.
pub(super) fn parse(skew: &str, pipeline: Option<&str>, source: &str) -> Result<Vec<Op>, String> {
    const FILE: &str = "skew.tsv";
    let t = Tsv::parse(FILE, skew);
    t.need(&[
        "source", "index", "label", "what", "unit", "work_us", "span_mb",
    ])?;
    let spreads = t.has("work_p10_us") && t.has("work_p90_us");
    let batches = pipeline.map(|p| batch_counts(p, source)).transpose()?;
    let mut ops: BTreeMap<u32, Op> = BTreeMap::new();
    for n in lines_of(&t, source) {
        if !t.text(&t.rows[n], "label").starts_with("float_matmul") {
            continue;
        }
        let num = |c: &str| cell::<f64>(&t, FILE, n, c);
        let index: u32 = cell(&t, FILE, n, "index")?;
        let unit: u16 = cell(&t, FILE, n, "unit")?;
        let spread = if spreads {
            Some((num("work_p10_us")?, num("work_p90_us")?))
        } else {
            None
        };
        let op = ops.entry(index).or_insert_with(|| Op {
            index,
            what: t.text(&t.rows[n], "what").to_string(),
            units: Vec::new(),
        });
        op.units.push(Unit {
            unit,
            work: num("work_us")?,
            span_mb: num("span_mb")?,
            spread,
            batches: batches
                .as_ref()
                .and_then(|b| b.get(&(index, unit)).copied()),
        });
    }
    Ok(ops.into_values().filter(|o| !o.units.is_empty()).collect())
}

/// `(op index, unit)` -> its batches in `pipeline.tsv` (one line a batch).
pub(super) fn batch_counts(
    pipeline: &str,
    source: &str,
) -> Result<BTreeMap<(u32, u16), u32>, String> {
    const FILE: &str = "pipeline.tsv";
    let t = Tsv::parse(FILE, pipeline);
    t.need(&["source", "index", "unit"])?;
    let mut out = BTreeMap::new();
    for n in lines_of(&t, source) {
        let at = (cell(&t, FILE, n, "index")?, cell(&t, FILE, n, "unit")?);
        *out.entry(at).or_default() += 1;
    }
    Ok(out)
}

/// Each product op's class: `first`, `last`, or its position in the layers' period, named.
pub(super) fn classes(ops: &[Op], names: &[String]) -> Vec<String> {
    let n = ops.len();
    if n <= 2 {
        return (0..n).map(|i| format!("op {}", ops[i].index)).collect();
    }
    let middle = &ops[1..n - 1];
    let key = |o: &Op| (o.what.clone(), o.units.len());
    // The shortest period under which at most a tenth of the ops differ from the op a period
    // before (a layer whose product the session put on fewer units is still that product).
    let differ = |p: usize| {
        (p..middle.len())
            .filter(|&i| key(&middle[i]) != key(&middle[i - p]))
            .count()
    };
    let period = (1..=middle.len() / 2)
        .find(|&p| differ(p) * 10 <= middle.len())
        .unwrap_or(middle.len());
    let slot = |k: usize| {
        names.get(k).cloned().unwrap_or_else(|| {
            let (what, units) = key(&middle[k]);
            format!("slot {k} ({what}, {units} units)")
        })
    };
    let mut out = vec!["first".to_string()];
    out.extend((0..middle.len()).map(|i| slot(i % period)));
    out.push("last".to_string());
    out
}

/// `ops.tsv`'s ops of `source`: `(index, label, span_us)`.
pub(super) fn op_spans(ops: &str, source: &str) -> Result<Vec<(u32, String, f64)>, String> {
    const FILE: &str = "ops.tsv";
    let t = Tsv::parse(FILE, ops);
    t.need(&["source", "index", "label", "span_us"])?;
    lines_of(&t, source)
        .map(|n| {
            Ok((
                cell(&t, FILE, n, "index")?,
                t.text(&t.rows[n], "label").to_string(),
                cell(&t, FILE, n, "span_us")?,
            ))
        })
        .collect()
}
