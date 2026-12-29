//! `cargo xtask plan-budget`: traces' sizes held to the limits of `xtask/trace-budgets.tsv`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::{arg, read_plan, run_with};
use crate::json::Json;
use crate::util::workspace_root;

pub const BUDGET_USAGE: &str = "\
usage: cargo xtask plan-budget [--config <name>]... [--plan <dir> --config <name>]
                               [--budgets <file>]

  Holds traces' size in check without cards. For each
  configuration in the budget file (default xtask/trace-budgets.tsv; --config picks
  some), plans it on the dummy device (`cargo xtask plan`, into target/plan/budget-
  <name>), then checks each trace's totals against the file's limits: entries,
  entries_max (the busiest unit's), cache_held_bytes_max (program-cache bytes on the
  fullest unit), gddr_bytes, programs_max, ops, barriers, and refusals (its notes
  that refuse a capture, spread or not). Growth rules compare a metric across two
  configurations (a model at two layer counts): a trace's size must not grow with
  layers. --plan checks an existing plan against one configuration instead of planning.
  Exits non-zero if any limit is exceeded, naming each.

  The file is tab-separated, `#` comments:
    config  <name>  <test>  <blocks file|none>  <env: K=V K=V ...>
    max     <config>  <trace>  <metric>  <limit>
    growth  <config a>  <config b>  <trace>  <metric>  <largest b / a>";

/// One line of the budget file.
#[derive(Debug, Clone, PartialEq)]
enum BudgetLine {
    Config {
        name: String,
        test: String,
        blocks: String,
        env: Vec<(String, String)>,
    },
    Max {
        config: String,
        trace: String,
        metric: String,
        limit: f64,
    },
    Growth {
        a: String,
        b: String,
        trace: String,
        metric: String,
        ratio: f64,
    },
}

fn parse_budgets(text: &str) -> Result<Vec<BudgetLine>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim_end();
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let bad = || format!("line {}: {line:?}", n + 1);
        let num = |s: &str| s.trim().parse::<f64>().map_err(|_| bad());
        out.push(match f.as_slice() {
            ["config", name, test, blocks, env] => BudgetLine::Config {
                name: name.to_string(),
                test: test.to_string(),
                blocks: blocks.to_string(),
                env: env
                    .split_whitespace()
                    .map(|kv| {
                        kv.split_once('=')
                            .map(|(k, v)| (k.to_string(), v.to_string()))
                            .ok_or_else(bad)
                    })
                    .collect::<Result<_, _>>()?,
            },
            ["max", config, trace, metric, limit] => BudgetLine::Max {
                config: config.to_string(),
                trace: trace.to_string(),
                metric: metric.to_string(),
                limit: num(limit)?,
            },
            ["growth", a, b, trace, metric, ratio] => BudgetLine::Growth {
                a: a.to_string(),
                b: b.to_string(),
                trace: trace.to_string(),
                metric: metric.to_string(),
                ratio: num(ratio)?,
            },
            _ => return Err(bad()),
        });
    }
    Ok(out)
}

/// Trace `trace`'s `metric` in `plan`: a field of its totals, or `refusals`, the notes that
/// refuse a capture.
fn trace_metric(plan: &Json, trace: &str, metric: &str) -> Option<f64> {
    let t = plan
        .get("traces")
        .arr()
        .iter()
        .find(|t| t.get("trace").str() == trace)?;
    Some(match metric {
        "refusals" => t
            .get("notes")
            .arr()
            .iter()
            .filter(|n| n.get("kind").str().contains("refused"))
            .count() as f64,
        field => match t.get(field) {
            Json::Null => return None,
            v => v.num(),
        },
    })
}

/// Every limit of `lines` against the plans in `plans` (by configuration): one line each, and
/// whether all hold. A metric a plan doesn't have fails.
fn check_budgets(lines: &[BudgetLine], plans: &BTreeMap<String, Json>) -> (String, bool) {
    let mut out =
        String::from("| config | trace | metric | value | limit | |\n|---|---|---|--:|--:|---|\n");
    let mut ok = true;
    for line in lines {
        match line {
            BudgetLine::Max {
                config,
                trace,
                metric,
                limit,
            } => {
                let Some(plan) = plans.get(config) else {
                    continue;
                };
                let v = trace_metric(plan, trace, metric);
                let pass = v.is_some_and(|v| v <= *limit);
                ok &= pass;
                out += &format!(
                    "| {config} | {trace} | {metric} | {} | {limit} | {} |\n",
                    v.map_or("missing".into(), |v| format!("{v}")),
                    match (pass, v) {
                        (false, _) => "**over**".to_string(),
                        (true, Some(v)) if v < 0.8 * limit => "under by 20%+: tighten".into(),
                        _ => "ok".into(),
                    }
                );
            }
            BudgetLine::Growth {
                a,
                b,
                trace,
                metric,
                ratio,
            } => {
                let (Some(pa), Some(pb)) = (plans.get(a), plans.get(b)) else {
                    continue;
                };
                let r = match (
                    trace_metric(pa, trace, metric),
                    trace_metric(pb, trace, metric),
                ) {
                    (Some(x), Some(y)) if x > 0.0 => Some(y / x),
                    _ => None,
                };
                let pass = r.is_some_and(|r| r <= *ratio);
                ok &= pass;
                out += &format!(
                    "| {b} / {a} | {trace} | {metric} | {} | {ratio} | {} |\n",
                    r.map_or("missing".into(), |r| format!("{r:.3}x")),
                    if pass { "ok" } else { "**grows**" }
                );
            }
            BudgetLine::Config { .. } => {}
        }
    }
    (out, ok)
}

/// `cargo xtask plan-budget`.
pub fn budget(args: impl Iterator<Item = String>) -> Result<(), String> {
    let args: Vec<String> = args.collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return Err(BUDGET_USAGE.into());
    }
    let root = workspace_root();
    let file =
        arg(&args, "--budgets").map_or_else(|| root.join("xtask/trace-budgets.tsv"), PathBuf::from);
    let text = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let lines = parse_budgets(&text).map_err(|e| format!("{}: {e}", file.display()))?;
    let picked: Vec<String> = args
        .windows(2)
        .filter(|w| w[0] == "--config")
        .map(|w| w[1].clone())
        .collect();
    let mut plans = BTreeMap::new();
    if let Some(dir) = arg(&args, "--plan") {
        let [config] = picked.as_slice() else {
            return Err("--plan checks one configuration: name it with --config".into());
        };
        plans.insert(config.clone(), read_plan(Path::new(&dir))?);
    } else {
        for line in &lines {
            let BudgetLine::Config {
                name,
                test,
                blocks,
                env,
            } = line
            else {
                continue;
            };
            if !picked.is_empty() && !picked.contains(name) {
                continue;
            }
            let run = format!("budget-{name}");
            let blocks = match blocks.as_str() {
                "none" => "none".to_string(),
                f => root.join(f).display().to_string(),
            };
            let args = ["--filter", test, "--run", &run, "--blocks", &blocks]
                .map(String::from)
                .to_vec();
            run_with(args, env)?;
            plans.insert(
                name.clone(),
                read_plan(&root.join("target/plan").join(&run))?,
            );
        }
    }
    if plans.is_empty() {
        return Err(format!("no configuration of {} picked", file.display()));
    }
    let (table, ok) = check_budgets(&lines, &plans);
    print!("{table}");
    if ok {
        println!("\nplan-budget: every limit holds");
        Ok(())
    } else {
        Err("plan-budget: a trace is over its budget (above)".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;

    #[test]
    fn budgets_hold_or_name_what_is_over() {
        let text = "# a comment\n\
            config\tl4\tqwen4_traced_generation\tnone\tTT_QWEN4_LAYERS=4 TT_GEN_PREFIXES=\n\
            config\tl8\tqwen4_traced_generation\tnone\tTT_QWEN4_LAYERS=8\n\
            max\tl4\tStep(64)\tentries\t1000\n\
            max\tl4\tStep(64)\trefusals\t0\n\
            max\tl4\tStep(64)\tnot_a_field\t1\n\
            growth\tl4\tl8\tStep(64)\tentries\t1.2\n";
        let lines = super::parse_budgets(text).unwrap();
        assert_eq!(lines.len(), 6);
        assert_eq!(
            lines[0],
            super::BudgetLine::Config {
                name: "l4".into(),
                test: "qwen4_traced_generation".into(),
                blocks: "none".into(),
                env: vec![
                    ("TT_QWEN4_LAYERS".into(), "4".into()),
                    ("TT_GEN_PREFIXES".into(), String::new())
                ],
            }
        );
        let plan = |entries: u64, refused: bool| {
            let notes = if refused {
                r#"[{"kind": "capture refused: crowded, spread", "detail": "x"}]"#
            } else {
                "[]"
            };
            json::parse(&format!(
                r#"{{"traces": [{{"trace": "Step(64)", "entries": {entries}, "notes": {notes}}}]}}"#
            ))
            .unwrap()
        };
        let only = |lines: &[super::BudgetLine], keep: &[usize]| -> Vec<super::BudgetLine> {
            keep.iter().map(|&i| lines[i].clone()).collect()
        };
        let plans =
            |a: Json, b: Json| BTreeMap::from([("l4".to_string(), a), ("l8".to_string(), b)]);
        // Within the limit, no refusal, growth 1.1x: holds.
        let (_, ok) = super::check_budgets(
            &only(&lines, &[2, 3, 5]),
            &plans(plan(1000, false), plan(1100, false)),
        );
        assert!(ok);
        // One entry over: fails, and says so.
        let (table, ok) = super::check_budgets(
            &only(&lines, &[2]),
            &plans(plan(1001, false), plan(1, false)),
        );
        assert!(!ok && table.contains("**over**"), "{table}");
        // A refused capture counts.
        let (_, ok) =
            super::check_budgets(&only(&lines, &[3]), &plans(plan(10, true), plan(1, false)));
        assert!(!ok);
        // A metric the plan doesn't have fails rather than passing silently.
        let (table, ok) =
            super::check_budgets(&only(&lines, &[4]), &plans(plan(10, false), plan(1, false)));
        assert!(!ok && table.contains("missing"), "{table}");
        // Doubling with the layers breaks the growth rule.
        let (table, ok) = super::check_budgets(
            &only(&lines, &[5]),
            &plans(plan(1000, false), plan(2000, false)),
        );
        assert!(!ok && table.contains("**grows**"), "{table}");
        // A malformed line is refused with its number.
        assert!(super::parse_budgets("max\tl4\tStep(64)\tentries\tlots")
            .unwrap_err()
            .contains("line 1"));
    }
}
