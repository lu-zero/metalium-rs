//! A card profile's ops, and how a plan's are joined to them and classed.

use std::collections::BTreeMap;
use std::path::Path;

use crate::json::Json;
use crate::profile::tsv::{holding, median, Tsv};

/// A profiled op: its index in its trace, label, first list's name and median span.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ProfiledOp {
    pub index: u64,
    pub label: String,
    pub what: String,
    pub span_us: f64,
}

/// Every `ops.tsv` under `dir`: each trace's (`source`) ops, by index, with the median of their
/// spans over the replays that sampled them. Eager ops are not a trace's.
pub(crate) fn profile_ops(dir: &Path) -> Result<BTreeMap<String, Vec<ProfiledOp>>, String> {
    type Key = (u64, String, String);
    let found = holding(dir, "ops.tsv", u32::MAX);
    if found.is_empty() {
        return Err(format!("no ops.tsv under {}", dir.display()));
    }
    let mut spans: BTreeMap<String, BTreeMap<Key, Vec<f64>>> = BTreeMap::new();
    for d in found {
        let ops = Tsv::read(&d.join("ops.tsv"))?;
        ops.need(&["source", "index", "label", "what", "span_us"])
            .map_err(|e| format!("{}: {e}", d.display()))?;
        for r in &ops.rows {
            let (Ok(index), Some(span)) =
                (ops.text(r, "index").parse::<u64>(), ops.num(r, "span_us"))
            else {
                continue;
            };
            let text = |c: &str| ops.text(r, c).to_string();
            if text("source") == "eager" {
                continue;
            }
            spans
                .entry(text("source"))
                .or_default()
                .entry((index, text("label"), text("what")))
                .or_default()
                .push(span);
        }
    }
    Ok(spans
        .into_iter()
        .map(|(trace, ops)| {
            let ops = ops
                .into_iter()
                .map(|((index, label, what), s)| ProfiledOp {
                    index,
                    label,
                    what,
                    span_us: median(s),
                })
                .collect();
            (trace, ops)
        })
        .collect())
}

/// Every `replays.tsv` under `dir`: each trace's median replay wall time, us, over the replays
/// that recorded one.
pub(super) fn profile_walls(dir: &Path) -> Result<BTreeMap<String, f64>, String> {
    let mut walls: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for d in holding(dir, "replays.tsv", u32::MAX) {
        let replays = Tsv::read(&d.join("replays.tsv"))?;
        replays
            .need(&["source", "wall_us"])
            .map_err(|e| format!("{}: {e}", d.display()))?;
        for r in &replays.rows {
            if let Some(wall) = replays.num(r, "wall_us") {
                let source = replays.text(r, "source").to_string();
                walls.entry(source).or_default().push(wall);
            }
        }
    }
    Ok(walls.into_iter().map(|(t, w)| (t, median(w))).collect())
}

/// The longest common subsequence of `a` and `b` (pairs of indices, in order): how a plan's ops
/// and a profile's are joined. A profiled build is not the plan's op for op (its stamps change
/// how barriers merge, so a merge one op earlier moves every later index), and a profile samples
/// windows of a trace's ops; the ops still run in the same order.
pub(crate) fn align<T: PartialEq>(a: &[T], b: &[T]) -> Vec<(usize, usize)> {
    let (n, m) = (a.len(), b.len());
    let w = m + 1;
    let mut len = vec![0u32; (n + 1) * w];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            len[i * w + j] = if a[i] == b[j] {
                len[(i + 1) * w + j + 1] + 1
            } else {
                len[(i + 1) * w + j].max(len[i * w + j + 1])
            };
        }
    }
    let (mut i, mut j, mut out) = (0, 0, Vec::new());
    while i < n && j < m {
        if a[i] == b[j] {
            out.push((i, j));
            i += 1;
            j += 1;
        } else if len[(i + 1) * w + j] >= len[i * w + j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// An op's class (`tt_tests::plan::op_class`): its first list's name.
pub(crate) fn op_class(what: &str) -> &str {
    what.split(" + ").next().unwrap_or(what)
}

/// How many features a class is fitted on.
pub(crate) const FEATURES: usize = 8;

/// The features a class is fitted on (`tt_tests::plan::ClassCost::features`): 1, entries on the
/// busiest unit's stream, KB through GDDR on it, KB L1 to L1 on it, MFLOPs, and on it mover
/// entries, entry slots of every kind and in-L1 copy entries.
pub(crate) fn class_features(op: &Json) -> [f64; FEATURES] {
    [
        1.0,
        op.get("entries_busiest").num(),
        op.get("unit_bytes_busiest").num() / 1e3,
        op.get("l1_bytes_busiest").num() / 1e3,
        op.get("flops").num() / 1e6,
        op.get("moves_busiest").num(),
        op.get("listed_busiest").num(),
        op.get("copies_busiest").num(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ops_join_by_sequence_across_a_merge_and_a_sampled_window() {
        // The profiled build merged `b` into `a` (one op fewer, every later index one less) and
        // sampled only from `c` on: the common ops still pair in order.
        let plan = ["a", "b", "c", "d", "c", "e"];
        let profile = ["a + b", "c", "d", "c", "e"];
        assert_eq!(align(&plan, &profile), vec![(2, 1), (3, 2), (4, 3), (5, 4)]);
        assert_eq!(align::<&str>(&[], &profile), vec![]);
    }
}
