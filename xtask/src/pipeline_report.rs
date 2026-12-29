//! `cargo xtask pipeline-report`: a decode step's products, unit against unit, from a profile.
//!
//! Reads `skew.tsv` (and `pipeline.tsv`, when present, for batch counts) from a profile directory
//! written with `TT_PROFILE_DETAIL=pipeline` (`burn_tt::profile`) and prints, per product class,
//! the median over its layers of: the slowest unit's work, the mean unit's, and what two re-deals
//! of the same in-span bytes would take. This is how
//! `docs/guide/matmul.md` bounds a better deal of a product's columns,
//! as code.
//!
//! **Classes.** A product is an op whose label starts with `float_matmul`, in index order within
//! one source (`Step(64)` by default). The first and the last (a decoder's layer 0 `qkv`, fused
//! with its rope, and the head) are classes of their own. The rest repeat with the layers: their
//! period is the shortest one under which at most a tenth of the ops differ in `what` or unit
//! count from the op one period before, and each position in the period is a class. `--names` names the positions
//! (the SmolLM2 / Llama order is `o,gate|up,down,qkv`); nothing here knows a model.
//!
//! **The model of a unit's work** (per op, every unit with a line): `work = a + b * span_mb`, a
//! least-squares line through the units, where `span_mb` is what the unit read in the op's own
//! span (not ahead of it). Then:
//! - *even*: every unit given the same in-span bytes, `a + b * mean(span_mb)`;
//! - *ideal*: in-span bytes dealt in proportion to each unit's own rate (a unit that read at least
//!   half the largest share is a reader, its cost a MB `(work - a) / span_mb`; others take the
//!   readers' median), every unit finishing together: `a + total / sum(1 / cost)`, and never
//!   faster than the card reads (`--peak-gbps`, 512 by default): `total / peak`.
//! - *ideal, whole columns*: the same, but the bytes dealt in whole columns (the granule every
//!   unit's share is a multiple of, inferred), each to the unit it would finish soonest on;
//! - *saving*: the slowest unit less the ideal (in whole columns where a column shows), summed
//!   over the class's ops: what a perfect X10 deal could take off a step at today's rates, before
//!   anything it changes elsewhere. Rates measured under one deal's contention need not hold under
//!   another: this bounds, the probe measures.
//!
//! **What explains the spread** (X10's bound, rule 3's attribution):
//! - *share*: the line's R² (how much of the units' spread their bytes explain);
//! - *position*: among readers with the same share, the rank correlation of each unit's residual
//!   between consecutive ops of the class (each layer's weight is dealt alike, so a unit that is
//!   slow in every layer is slow by where it is or which channels it reads, not by chance);
//! - *chance*: the readers' median p10..p90 work over replays (`skew.tsv`'s last columns) beside
//!   the spread of residuals between readers.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::profile::tsv::holding;

mod compare;
mod fit;
mod read;
mod report;

use compare::compare;
use read::parse;
use report::report;

pub const USAGE: &str = "\
usage: cargo xtask pipeline-report <profile dir> [options]

  A decode step's products, unit against unit, from a TT_PROFILE_DETAIL=pipeline
  profile (the directory holding skew.tsv, or one above it: every skew.tsv below
  is reported). Prints each product class's median over its layers of the slowest
  and mean unit's work, an even and a rate-weighted re-deal of the same bytes, and
  what explains the spread (share, position, chance).

options:
  --source <name>       the trace to read (default Step(64))
  --names <a,b,..>      names for the repeating classes in order, e.g.
                        o,gate|up,down,qkv for a SmolLM2 / Llama decoder
  --units <class>       also list that class's units: each one's median over the
                        class's ops
  --peak-gbps <rate>    the card's read rate the ideal may not beat (default 512)
  --column <class>=<MB> that class's column, in place of the one inferred from its
                        shares (repeatable): a share read partly ahead looks like
                        a smaller column than any deal can move
  --against <dir>       compare with a second profile of the same trace (one
                        skew.tsv in or below each): every op's span by label
                        (ops.tsv), and each product class's slowest unit, as
                        <dir> less the first, summed a step, ms";

/// What the re-deals assume beyond the profile.
#[derive(Clone, Debug)]
struct Model {
    peak_gbps: f64,
    /// A class's column, MB, where its shares do not show it.
    columns: BTreeMap<String, f64>,
}

/// The card's GDDR read rate the ideal may not beat, GB/s: `tt_kernels::profile_mode`'s
/// `CARD_READ_GBPS` (8 channels of GDDR6 at 16 Gb/s a pin on a p150).
const PEAK_GBPS: f64 = 512.0;

pub fn run(args: impl Iterator<Item = String>) -> Result<(), String> {
    let args: Vec<String> = args.collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        return Err(USAGE.into());
    }
    let mut dir = None;
    let mut source = "Step(64)".to_string();
    let mut names = Vec::new();
    let mut units = None;
    let mut against = None;
    let mut model = Model {
        peak_gbps: PEAK_GBPS,
        columns: BTreeMap::new(),
    };
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        let mut value = |flag: &str| it.next().ok_or_else(|| format!("{flag} needs a value"));
        match a.as_str() {
            "--source" => source = value("--source")?,
            "--names" => {
                names = value("--names")?
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .collect()
            }
            "--units" => units = Some(value("--units")?),
            "--against" => against = Some(PathBuf::from(value("--against")?)),
            "--column" => {
                let v = value("--column")?;
                let (class, mb) = v
                    .rsplit_once('=')
                    .ok_or_else(|| format!("--column {v}: not <class>=<MB>"))?;
                let mb: f64 = mb.parse().map_err(|e| format!("--column {v}: {e}"))?;
                model.columns.insert(class.to_string(), mb);
            }
            "--peak-gbps" => {
                model.peak_gbps = value("--peak-gbps")?
                    .parse()
                    .map_err(|e| format!("--peak-gbps: {e}"))?
            }
            s if s.starts_with("--") => return Err(format!("unknown option {s}\n\n{USAGE}")),
            _ if dir.is_none() => dir = Some(PathBuf::from(a)),
            _ => return Err(format!("one directory only\n\n{USAGE}")),
        }
    }
    let dir = dir.ok_or(USAGE)?;
    if let Some(other) = against {
        let one = |d: &Path| -> Result<PathBuf, String> {
            let mut found = holding(d, "skew.tsv", 4);
            match found.len() {
                1 => Ok(found.remove(0)),
                n => Err(format!(
                    "{}: {n} skew.tsv, --against needs one",
                    d.display()
                )),
            }
        };
        let (a, b) = (one(&dir)?, one(&other)?);
        let read = |d: &Path, f: &str| {
            std::fs::read_to_string(d.join(f)).map_err(|e| format!("{}: {e}", d.join(f).display()))
        };
        println!("## {} against {}\n", b.display(), a.display());
        print!(
            "{}",
            compare(
                [&read(&a, "ops.tsv")?, &read(&b, "ops.tsv")?],
                [&read(&a, "skew.tsv")?, &read(&b, "skew.tsv")?],
                &source,
                &names,
            )?
        );
        return Ok(());
    }
    let found = holding(&dir, "skew.tsv", 4);
    if found.is_empty() {
        return Err(format!("no skew.tsv in or below {}", dir.display()));
    }
    for d in found {
        let read = |f: &str| std::fs::read_to_string(d.join(f));
        let skew = read("skew.tsv").map_err(|e| format!("{}: {e}", d.display()))?;
        let pipeline = read("pipeline.tsv").ok();
        let ops = parse(&skew, pipeline.as_deref(), &source)?;
        println!("## {}\n", d.display());
        print!("{}", report(&ops, &names, units.as_deref(), &model));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
