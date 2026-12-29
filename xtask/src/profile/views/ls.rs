//! `profile ls`: the runs there are.

use std::fmt::Write as _;
use std::path::Path;

use super::super::load::{runs, Profile};
use super::{Answer, Shape};

/// Unix seconds as a UTC date and time.
pub(super) fn date(secs: u64) -> String {
    // Days since 0000-03-01, in the 400-year cycle's terms (civil-from-days).
    let z = secs / 86_400 + 719_468;
    let doe = z % 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (
        doy - (153 * mp + 2) / 5 + 1,
        if mp < 10 { mp + 3 } else { mp - 9 },
    );
    let y = yoe + z / 146_097 * 400 + u64::from(m <= 2);
    let s = secs % 86_400;
    format!("{y}-{m:02}-{d:02} {:02}:{:02} UTC", s / 3600, s / 60 % 60)
}

pub(in crate::profile) fn ls(root: &Path, shape: Shape) -> Result<Answer, String> {
    let runs = runs(root);
    if runs.is_empty() {
        return Err(format!(
            "no profile under {}: `cargo xtask bench|silicon --profile` writes one, and the other \
             commands also take a path",
            root.display()
        ));
    }
    let shown = shape.rows.unwrap_or(runs.len()).min(runs.len());
    let mut out = String::new();
    if shape.tsv {
        out += "run\tprofile\ttrace\ttimed\tops\tspans_us\twall_us\n";
    }
    for run in &runs[..shown] {
        if !shape.tsv {
            let when = run
                .id
                .parse()
                .map_or(String::new(), |s| format!("  {}", date(s)));
            let _ = writeln!(out, "{}{when}", run.id);
            if run.chips.is_empty() {
                out += "  no ops.tsv: the run wrote no profile\n";
            }
        }
        for chip in &run.chips {
            let below = chip
                .strip_prefix(&run.dir)
                .unwrap_or(chip)
                .display()
                .to_string();
            // One unreadable profile does not hide the others.
            let p = match Profile::load(chip) {
                Ok(p) => p,
                Err(e) => {
                    if !shape.tsv {
                        let _ = writeln!(out, "  {below}: {e}");
                    }
                    continue;
                }
            };
            if !shape.tsv {
                let _ = writeln!(out, "  {below}");
            }
            for t in &p.traces {
                if shape.tsv {
                    let opt = |v: Option<String>| v.unwrap_or_default();
                    let _ = writeln!(
                        out,
                        "{}\t{below}\t{}\t{}\t{}\t{:.3}\t{}",
                        run.id,
                        t.name,
                        t.rows.len(),
                        opt(t.ops.map(|n| n.to_string())),
                        t.spans_us,
                        opt(t.wall_us().map(|w| format!("{w:.3}")))
                    );
                } else {
                    let flag = if t.partial() { "  (partial)" } else { "" };
                    let _ = writeln!(
                        out,
                        "    {}{flag}",
                        t.coverage().lines().next().unwrap_or("")
                    );
                }
            }
        }
    }
    if shown < runs.len() && !shape.tsv {
        let _ = writeln!(
            out,
            "... {} older runs not shown (-n <count> or --all)",
            runs.len() - shown
        );
    }
    Ok(Answer {
        head: String::new(),
        body: out,
    })
}
