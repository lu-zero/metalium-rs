//! `cargo xtask plan-diff`: two plans op by op.

use std::collections::BTreeMap;
use std::path::Path;

use super::traces;
use crate::json::Json;

pub const DIFF_USAGE: &str = "\
usage: cargo xtask plan-diff <before-dir> <after-dir>

  Compares two plans (target/plan/<run>) op by op: each trace's ops joined by
  (index, label, what), the rows whose entries, programs or bytes changed, then
  each trace's totals before and after (ops, entries, programs, bytes, est_us,
  digest). Ops in only one plan are counted after each trace.";

type OpKey = (u64, String, String);

fn op_key(op: &Json) -> OpKey {
    (
        op.get("index").num() as u64,
        op.get("label").str().to_string(),
        op.get("what").str().to_string(),
    )
}

/// The fields `plan-diff` compares op by op.
const OP_FIELDS: [&str; 7] = [
    "entries",
    "entries_busiest",
    "programs",
    "program_bytes",
    "gddr_read",
    "gddr_write",
    "l1_bytes",
];

/// The fields `plan-diff` compares trace by trace.
const TRACE_FIELDS: [&str; 10] = [
    "ops",
    "entries",
    "entries_max",
    "top_level",
    "programs_max",
    "cache_held_bytes_max",
    "gddr_read",
    "gddr_write",
    "barriers",
    "est_us",
];

/// `cargo xtask plan-diff`.
pub fn diff(args: impl Iterator<Item = String>) -> Result<(), String> {
    let args: Vec<String> = args.collect();
    if args.len() != 2 || args.iter().any(|a| a == "--help" || a == "-h") {
        return Err(DIFF_USAGE.into());
    }
    let (a, b) = (traces(Path::new(&args[0]))?, traces(Path::new(&args[1]))?);
    print!("{}", diff_text(&a, &b));
    Ok(())
}

fn diff_text(a: &BTreeMap<String, Json>, b: &BTreeMap<String, Json>) -> String {
    let mut out = String::new();
    let names: std::collections::BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    for name in &names {
        let (Some(ta), Some(tb)) = (a.get(*name), b.get(*name)) else {
            out += &format!(
                "## {name}\n\nonly in the {} plan\n\n",
                if a.contains_key(*name) {
                    "before"
                } else {
                    "after"
                }
            );
            continue;
        };
        out += &format!("## {name}\n\n");
        let ops_a: BTreeMap<OpKey, &Json> = ta
            .get("op_rows")
            .arr()
            .iter()
            .map(|o| (op_key(o), o))
            .collect();
        let ops_b: BTreeMap<OpKey, &Json> = tb
            .get("op_rows")
            .arr()
            .iter()
            .map(|o| (op_key(o), o))
            .collect();
        let mut rows = String::new();
        for (k, oa) in &ops_a {
            let Some(ob) = ops_b.get(k) else { continue };
            let changed: Vec<String> = OP_FIELDS
                .iter()
                .filter(|f| oa.get(f).num() != ob.get(f).num())
                .map(|f| format!("{f} {} -> {}", oa.get(f).num(), ob.get(f).num()))
                .collect();
            if !changed.is_empty() {
                rows += &format!("| {} | {} | {} | {} |\n", k.0, k.1, k.2, changed.join("; "));
            }
        }
        if rows.is_empty() {
            out += "every op joined is unchanged\n";
        } else {
            out += &format!("| index | label | what | changed |\n|--:|---|---|---|\n{rows}");
        }
        let only_a: Vec<&OpKey> = ops_a.keys().filter(|k| !ops_b.contains_key(*k)).collect();
        let only_b: Vec<&OpKey> = ops_b.keys().filter(|k| !ops_a.contains_key(*k)).collect();
        if !only_a.is_empty() || !only_b.is_empty() {
            out += &format!(
                "\nops only before: {}; only after: {}\n",
                only_a.len(),
                only_b.len()
            );
            for (side, keys) in [("before", &only_a), ("after", &only_b)] {
                for k in keys.iter().take(12) {
                    let o = if side == "before" {
                        ops_a[*k]
                    } else {
                        ops_b[*k]
                    };
                    out += &format!(
                        "- {side}: {} {} `{}`: entries {}, programs {}\n",
                        k.0,
                        k.1,
                        k.2,
                        o.get("entries").num(),
                        o.get("programs").num()
                    );
                }
            }
        }
        out += "\n| total | before | after | change |\n|---|--:|--:|--:|\n";
        for f in TRACE_FIELDS {
            let (x, y) = (ta.get(f).num(), tb.get(f).num());
            let pct = if x != 0.0 {
                format!("{:+.2}%", (y - x) / x * 100.0)
            } else {
                "-".into()
            };
            out += &format!("| {f} | {x} | {y} | {pct} |\n");
        }
        out += &format!(
            "| digest | {} | {} | {} |\n\n",
            ta.get("digest").str(),
            tb.get("digest").str(),
            if ta.get("digest") == tb.get("digest") {
                "same"
            } else {
                "differs"
            }
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;

    #[test]
    fn a_diff_names_the_changed_op_and_the_totals() {
        let t = |entries: u32| {
            json::parse(&format!(
                r#"{{"trace":"Step(64)","digest":"{entries:x}","ops":1,"entries":{entries},
                "op_rows":[{{"index":0,"label":"matmul","what":"gather","entries":{entries}}}]}}"#
            ))
            .unwrap()
        };
        let a = BTreeMap::from([("Step(64)".to_string(), t(10))]);
        let b = BTreeMap::from([("Step(64)".to_string(), t(12))]);
        let d = diff_text(&a, &b);
        assert!(d.contains("entries 10 -> 12"), "{d}");
        assert!(d.contains("| entries | 10 | 12 | +20.00% |"), "{d}");
        assert!(d.contains("differs"), "{d}");
    }
}
