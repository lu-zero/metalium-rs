//! `cargo xtask plan-fit`: the plan's cost estimate fitted to a card profile.

use std::collections::BTreeMap;
use std::path::PathBuf;

use super::nnls::{nnls, nnls_at_most};
use super::profiled::{align, class_features, op_class, profile_ops, profile_walls, FEATURES};
use super::{arg, traces};
use crate::json::Json;

pub const FIT_USAGE: &str = "\
usage: cargo xtask plan-fit --plan <dir> --profile <dir> [--out <file>]

  Fits the plan's cost estimate to a card profile. Each trace's ops in the plan
  (target/plan/<run>/<trace>.json) are joined with the profile's (target/silicon/
  profile/<run>/<test>/chip*/ops.tsv) by sequence: the longest common subsequence
  of their (label, what), since a profiled build merges barriers a little
  differently and a profile samples windows of a trace. Each op class (its first
  list's name) is fitted by itself, its median span against 1, its entries on the
  busiest unit's stream, its KB through GDDR and L1 to L1 on the busiest unit,
  its MFLOPs, and its mover entries (PAIR reads and writes), entry slots and
  in-L1 copy entries on the busiest unit,
  by non-negative least squares; every op pooled is the fallback (class
  `*`). Writes the classes as TT_PLAN_COST reads them (default <plan>/cost.txt)
  and prints the joins, each trace's sums (card, fit, the plan's estimate) and the
  classes the fit misses most. The plan must be of the profiled build (commit,
  knobs, topology). Reads the profile only.";

/// One plan op joined with its profiled span.
struct Joined<'a> {
    trace: &'a str,
    class: &'a str,
    op: &'a Json,
    span_us: f64,
}

/// `cargo xtask plan-fit`.
pub fn fit(args: impl Iterator<Item = String>) -> Result<(), String> {
    let args: Vec<String> = args.collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return Err(FIT_USAGE.into());
    }
    let plan = PathBuf::from(arg(&args, "--plan").ok_or_else(|| FIT_USAGE.to_string())?);
    let profile = PathBuf::from(arg(&args, "--profile").ok_or_else(|| FIT_USAGE.to_string())?);
    let out = arg(&args, "--out").map_or_else(|| plan.join("cost.txt"), PathBuf::from);
    let terms: usize = match arg(&args, "--terms") {
        Some(t) => t.parse().map_err(|_| format!("--terms {t}: a count"))?,
        None => FEATURES,
    };
    let profiled = profile_ops(&profile)?;
    let plan_traces = traces(&plan)?;
    let walls = profile_walls(&profile)?;
    let mut joined: Vec<Joined> = Vec::new();
    // Each trace's ops no replay measured (an op of more stamps than a window holds overflows
    // every window it is in: a QSA top-k's sort).
    let mut unmeasured: BTreeMap<&str, Vec<&Json>> = BTreeMap::new();
    let mut report =
        String::from("| trace | plan ops | profiled ops | joined |\n|---|--:|--:|--:|\n");
    for (name, t) in &plan_traces {
        let mut ops: Vec<&Json> = t.get("op_rows").arr().iter().collect();
        ops.sort_by_key(|o| o.get("index").num() as u64);
        let prof = profiled.get(name).map_or(&[][..], Vec::as_slice);
        let a: Vec<(&str, &str)> = ops
            .iter()
            .map(|o| (o.get("label").str(), o.get("what").str()))
            .collect();
        let b: Vec<(&str, &str)> = prof
            .iter()
            .map(|p| (p.label.as_str(), p.what.as_str()))
            .collect();
        let pairs = align(&a, &b);
        report += &format!(
            "| {name} | {} | {} | {} |\n",
            ops.len(),
            prof.len(),
            pairs.len()
        );
        let mut hit = vec![false; ops.len()];
        for &(i, _) in &pairs {
            hit[i] = true;
        }
        unmeasured.insert(
            name,
            ops.iter()
                .zip(&hit)
                .filter(|(_, h)| !**h)
                .map(|(o, _)| *o)
                .collect(),
        );
        for (i, j) in pairs {
            joined.push(Joined {
                trace: name,
                class: op_class(ops[i].get("what").str()),
                op: ops[i],
                span_us: prof[j].span_us,
            });
        }
    }
    if joined.len() < 5 {
        return Err(format!(
            "{} ops of the plan joined the profile: the plan must be of the profiled build \
             (its traces named alike, its ops in the same order)\n{report}",
            joined.len()
        ));
    }
    // Each class by itself, and every op pooled (`*`, for the classes the profile did not see).
    let mut classes: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, j) in joined.iter().enumerate() {
        classes.entry(j.class).or_default().push(i);
    }
    let fit_of = |ix: &[usize]| -> Vec<f64> {
        let a: Vec<Vec<f64>> = ix
            .iter()
            .map(|&i| class_features(joined[i].op).to_vec())
            .collect();
        let b: Vec<f64> = ix.iter().map(|&i| joined[i].span_us).collect();
        nnls_at_most(&a, &b, FEATURES, terms)
    };
    let predict = |x: &[f64], op: &Json| {
        class_features(op)
            .iter()
            .zip(x)
            .map(|(f, c)| f * c)
            .sum::<f64>()
    };
    let pooled = fit_of(&(0..joined.len()).collect::<Vec<_>>());
    let mut pred = vec![0.0; joined.len()];
    let mut lines = Vec::new();
    for (c, ix) in &classes {
        let x = fit_of(ix);
        for &i in ix {
            pred[i] = predict(&x, joined[i].op);
        }
        lines.push((*c, x, ix.len()));
    }
    let y: Vec<f64> = joined.iter().map(|j| j.span_us).collect();
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let rss: f64 = y.iter().zip(&pred).map(|(a, b)| (a - b) * (a - b)).sum();
    let tss: f64 = y.iter().map(|a| (a - mean) * (a - mean)).sum();
    let pooled_rss: f64 = joined
        .iter()
        .map(|j| (j.span_us - predict(&pooled, j.op)).powi(2))
        .sum();
    let mut text = format!(
        "# cargo xtask plan-fit --plan {} --profile {}\n\
         # {} ops joined by sequence; {} classes: rms {:.2} us of a mean span {mean:.2} us, \
         R^2 {:.3} (pooled alone: R^2 {:.3})\n\
         # class <intercept_us> <entry_us> <unit_kb_us> <l1_kb_us> <mflop_us> <move_us> <slot_us> <copy_us> <name>\n",
        plan.display(),
        profile.display(),
        joined.len(),
        classes.len(),
        (rss / y.len() as f64).sqrt(),
        1.0 - rss / tss,
        1.0 - pooled_rss / tss,
    );
    let class_line = |name: &str, x: &[f64]| {
        format!(
            "class {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {name}\n",
            x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]
        )
    };
    text += &class_line("*", &pooled);
    for (c, x, n) in &lines {
        text += &format!("# {n} ops\n");
        text += &class_line(c, x);
    }
    // The classes no replay measured an op of: each a cost an op, from what each trace's median
    // replay took beyond its measured ops' spans and the fit's estimate of its other unmeasured
    // ops (non-negative least squares over the traces).
    let fitted: BTreeMap<&str, &Vec<f64>> = lines.iter().map(|(c, x, _)| (*c, x)).collect();
    let mut unseen: Vec<&str> = unmeasured
        .values()
        .flatten()
        .map(|o| op_class(o.get("what").str()))
        .filter(|c| !fitted.contains_key(c))
        .collect();
    unseen.sort_unstable();
    unseen.dedup();
    let mut beyond = String::new();
    if !unseen.is_empty() {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for (t, ops) in &unmeasured {
            let Some(&wall) = walls.get(*t) else {
                continue;
            };
            let spans: f64 = joined
                .iter()
                .filter(|j| j.trace == *t)
                .map(|j| j.span_us)
                .sum();
            let mut rest = wall - spans;
            let mut row = vec![0.0; unseen.len()];
            for o in ops {
                let c = op_class(o.get("what").str());
                match fitted.get(c) {
                    Some(x) => rest -= predict(x, o),
                    None => row[unseen.binary_search(&c).unwrap()] += 1.0,
                }
            }
            beyond += &format!(
                "| {t} | {wall:.0} | {spans:.0} | {} | {rest:.0} |\n",
                ops.len()
            );
            a.push(row);
            b.push(rest);
        }
        let x = nnls(&a, &b, unseen.len());
        text += "# classes no replay measured: a cost an op from the replays' walls\n";
        for (c, us) in unseen.iter().zip(&x) {
            text += &class_line(c, &[*us, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
    }
    std::fs::write(&out, &text).map_err(|e| format!("{}: {e}", out.display()))?;
    // Each trace's joined ops: the card's sum, the fit's and the plan's own estimate.
    let mut by_trace: BTreeMap<&str, [f64; 3]> = BTreeMap::new();
    for (j, p) in joined.iter().zip(&pred) {
        let t = by_trace.entry(j.trace).or_default();
        t[0] += j.span_us;
        t[1] += p;
        t[2] += j.op.get("est_us").num();
    }
    report += "\n| trace (joined ops) | card us | fit us | plan est_us |\n|---|--:|--:|--:|\n";
    for (t, [c, f, e]) in &by_trace {
        report += &format!(
            "| {t} | {c:.0} | {f:.0} ({:+.1}%) | {e:.0} |\n",
            (f - c) / c * 100.0
        );
    }
    // The classes whose sums the fit misses most, trace by trace.
    let mut cells: BTreeMap<(&str, &str), [f64; 3]> = BTreeMap::new();
    for (j, p) in joined.iter().zip(&pred) {
        let c = cells.entry((j.trace, j.class)).or_default();
        c[0] += j.span_us;
        c[1] += p;
        c[2] += 1.0;
    }
    let mut worst: Vec<_> = cells.into_iter().collect();
    worst.sort_by(|a, b| (b.1[1] - b.1[0]).abs().total_cmp(&(a.1[1] - a.1[0]).abs()));
    report += "\n| trace | class | ops | card us | fit us |\n|---|---|--:|--:|--:|\n";
    for ((t, c), [card, f, n]) in worst.iter().take(12) {
        report += &format!("| {t} | {c} | {n} | {card:.0} | {f:.0} |\n");
    }
    if !beyond.is_empty() {
        report += "\n| trace | median replay us | measured spans us | unmeasured ops | left for unmeasured classes us |\n|---|--:|--:|--:|--:|\n";
        report += &beyond;
    }
    print!("{text}\n{report}");
    println!("\nwritten to {} (TT_PLAN_COST={0})", out.display());
    Ok(())
}
