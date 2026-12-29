//! `cargo xtask plan-estimate`: plans' traces costed with a `plan-fit` file.

use std::collections::BTreeMap;
use std::path::Path;

use super::{arg, class_features, op_class, traces, FEATURES};

pub const ESTIMATE_USAGE: &str = "\
usage: cargo xtask plan-estimate --cost <file> <plan dir>...

  Each plan's traces estimated with a plan-fit file's classes (each op its class's
  cost, the pooled `*` where the fit saw no op of its class), side by side: what
  the plans would cost on the profiled card, without building them again. The
  ops of classes the fit did not see are counted per plan.";

/// A `plan-fit` file's classes (`tt_tests::plan::CostModel::parse`'s `class` lines).
pub(crate) fn cost_classes(text: &str) -> Result<BTreeMap<String, [f64; FEATURES]>, String> {
    let mut out = BTreeMap::new();
    for line in text.lines().map(str::trim) {
        let Some(rest) = line.strip_prefix("class ") else {
            continue;
        };
        let mut f = rest.splitn(FEATURES + 1, ' ');
        let mut c = [0.0; FEATURES];
        for v in &mut c {
            *v = f
                .next()
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| format!("`{line}`: {FEATURES} coefficients first"))?;
        }
        let name = f.next().filter(|n| !n.is_empty());
        out.insert(
            name.ok_or_else(|| format!("`{line}` names no class"))?
                .to_string(),
            c,
        );
    }
    if !out.contains_key("*") {
        return Err("no pooled class `*`: not a plan-fit file".into());
    }
    Ok(out)
}

/// `cargo xtask plan-estimate`.
pub fn estimate(args: impl Iterator<Item = String>) -> Result<(), String> {
    let args: Vec<String> = args.collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return Err(ESTIMATE_USAGE.into());
    }
    let cost = arg(&args, "--cost").ok_or_else(|| ESTIMATE_USAGE.to_string())?;
    let classes =
        cost_classes(&std::fs::read_to_string(&cost).map_err(|e| format!("{cost}: {e}"))?)
            .map_err(|e| format!("{cost}: {e}"))?;
    let dirs: Vec<&String> = args
        .iter()
        .enumerate()
        .filter(|(i, a)| *a != "--cost" && (*i == 0 || args[i - 1] != "--cost"))
        .map(|(_, a)| a)
        .collect();
    if dirs.is_empty() {
        return Err(ESTIMATE_USAGE.into());
    }
    // Each trace's cell a plan: (us, ops, ops of classes the fit did not see).
    type Cell = Option<(f64, usize, usize)>;
    let mut table: BTreeMap<String, Vec<Cell>> = BTreeMap::new();
    for (k, d) in dirs.iter().enumerate() {
        for (name, t) in traces(Path::new(d))? {
            let (mut us, mut unseen) = (0.0, 0);
            let ops = t.get("op_rows").arr();
            for op in ops {
                let c = match classes.get(op_class(op.get("what").str())) {
                    Some(c) => c,
                    None => {
                        unseen += 1;
                        &classes["*"]
                    }
                };
                us += class_features(op)
                    .iter()
                    .zip(c)
                    .map(|(f, c)| f * c)
                    .sum::<f64>();
            }
            table.entry(name).or_insert_with(|| vec![None; dirs.len()])[k] =
                Some((us, ops.len(), unseen));
        }
    }
    let mut out = format!("cost: {cost}\n\n| trace |");
    for d in &dirs {
        out += &format!(" {d} |");
    }
    out += "\n|---|";
    out += &"--:|".repeat(dirs.len());
    out += "\n";
    for (name, cells) in &table {
        out += &format!("| {name} |");
        for (k, c) in cells.iter().enumerate() {
            out += &match (c, cells[0]) {
                (Some((us, n, unseen)), Some((base, ..))) if k > 0 => format!(
                    " {:.3} ms ({:+.1}%), {n} ops, {unseen} unseen |",
                    us / 1e3,
                    (us - base) / base * 100.0
                ),
                (Some((us, n, unseen)), _) => {
                    format!(" {:.3} ms, {n} ops, {unseen} unseen |", us / 1e3)
                }
                (None, _) => " - |".into(),
            };
        }
        out += "\n";
    }
    print!("{out}");
    Ok(())
}
