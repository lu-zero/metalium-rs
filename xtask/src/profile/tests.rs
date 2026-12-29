//! The commands on two small profiles (`fixtures/README.md`), and the help's own examples.

use std::path::{Path, PathBuf};

use super::super::{answer, Args, COMMANDS};
use super::ls::date;
use super::top::adds_up;
use super::*;

fn here(what: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src/profile")
        .join(what)
}

/// `words` as a shell splits them, with single quotes only.
fn split(line: &str) -> Vec<String> {
    let (mut out, mut word, mut quoted) = (Vec::new(), String::new(), false);
    for c in line.chars() {
        match c {
            '\'' => quoted = !quoted,
            ' ' if !quoted => out.push(std::mem::take(&mut word)),
            c => word.push(c),
        }
    }
    out.push(word);
    out.retain(|w| !w.is_empty());
    out
}

/// `cargo xtask profile <line>` on the fixtures.
fn ask(line: &str) -> Result<Answer, String> {
    let mut words = split(line);
    let name = words.remove(0);
    let c = COMMANDS.iter().find(|c| c.name == name).expect("a command");
    answer(&here("fixtures"), c.name, &Args::parse(c, words)?)
}

fn text(line: &str) -> String {
    let a = ask(line).unwrap_or_else(|e| panic!("{line}: {e}"));
    a.head + &a.body
}

fn refusal(line: &str) -> String {
    ask(line).expect_err(line)
}

/// Every example in the help prints what the help says it prints. After a deliberate change:
/// `TT_BLESS=1 cargo test -p xtask the_helps_examples`.
#[test]
fn the_helps_examples_are_what_the_commands_print() {
    const PROMPT: &str = "  $ cargo xtask profile ";
    for file in ["profile", "ls", "show", "top", "op", "rows"] {
        let path = here("help").join(format!("{file}.txt"));
        let was = std::fs::read_to_string(&path).unwrap();
        let (start, examples) = was.split_once(PROMPT).expect("an example");
        let mut now = start.to_string();
        for (n, example) in examples.split(PROMPT).enumerate() {
            let line = example.lines().next().unwrap();
            now += if n == 0 { "" } else { "\n" };
            now += &format!("{PROMPT}{line}\n");
            for l in text(line).lines() {
                now += format!("  {l}").trim_end();
                now.push('\n');
            }
        }
        if std::env::var_os("TT_BLESS").is_some() {
            std::fs::write(&path, &now).unwrap();
        } else {
            assert!(
                now == was,
                "{file}.txt is out of date; it should be:\n{now}"
            );
        }
    }
}

#[test]
fn a_partly_timed_trace_says_so_first() {
    let whole = text("top latest --trace Step");
    assert!(
        whole.starts_with("Step(9216): 12 of 12 ops timed"),
        "{whole}"
    );
    assert!(!whole.contains("WARNING"), "{whole}");
    for line in [
        "top latest --trace Chunk",
        "op latest 1 --trace Chunk",
        "rows latest ops --trace Chunk",
    ] {
        let out = text(line);
        assert!(
            out.starts_with("Chunk { c: 1024, len: 9216 }: 7 of 18 ops timed"),
            "{out}"
        );
        assert!(
            out.lines()
                .nth(1)
                .unwrap()
                .starts_with("WARNING: partial, 47% of its time"),
            "{out}"
        );
    }
    // For a script the rows stay alone, and the warning goes beside them.
    let a = ask("top latest --trace Chunk --tsv").unwrap();
    assert!(a.head.contains("WARNING: partial"), "{}", a.head);
    assert!(a.body.starts_with("ops\tus\t"), "{}", a.body);
}

/// 35 columns, no `waits.tsv`, and a trace's length in the summary only.
#[test]
fn an_old_profile_is_read_and_what_it_lacks_is_named() {
    let old = "1797747470 --trace Step";
    let out = text(&format!("show {old}"));
    assert!(out.contains("Step(2048): 6 of 8 ops timed"), "{out}");
    assert!(out.contains("WARNING: partial, 93% of its time"), "{out}");
    assert!(
        out.contains("where the time went: not recorded in this profile"),
        "{out}"
    );
    let out = text(&format!("op {old} 5"));
    assert!(out.contains("not recorded (no waits.tsv)"), "{out}");
    let e = refusal(&format!("top {old} --sort lost_us"));
    assert!(e.contains("ops.tsv has no `best_us` column"), "{e}");
    let e = refusal(&format!("rows {old} ops --where 'part_issue_us>1'"));
    assert!(e.contains("no `part_issue_us` column"), "{e}");
}

/// Blank is not zero: it passes no comparison, sorts last either way, and is counted.
#[test]
fn a_blank_cell_is_no_number() {
    let rows = |line: &str| -> Vec<String> {
        let a = ask(&format!(
            "rows latest ops --trace Chunk --cols index,idle_pct --tsv {line}"
        ));
        a.unwrap()
            .body
            .lines()
            .skip(1)
            .map(str::to_string)
            .collect()
    };
    let all = rows("--sort idle_pct");
    assert_eq!(all.len(), 7);
    assert!(all[6].ends_with('\t'), "{all:?}");
    assert!(rows("--sort idle_pct --asc")[6].ends_with('\t'));
    assert_eq!(rows("--where 'idle_pct>=0'").len(), 6);
    assert_eq!(rows("--where 'idle_pct<1000'").len(), 6);
    assert_eq!(rows("--where idle_pct=").len(), 1);
    let out = text("top latest --trace Chunk --by op --sort idle_pct");
    assert!(out.contains("1 ops have no value in `idle_pct`"), "{out}");
}

#[test]
fn a_share_is_not_added_up_over_ops() {
    let e = refusal("top latest --trace Step --sort idle_pct");
    assert!(e.contains("use --by op"), "{e}");
    for c in [
        "span_us",
        "read_bytes",
        "reads_to_64",
        "ch0_reads",
        "span_mb",
        "entries",
    ] {
        assert!(adds_up(c), "{c}");
    }
    for c in [
        "gbps",
        "effective_units",
        "hottest_bytes",
        "mean_busy_us",
        "entries_mean",
        "units",
    ] {
        assert!(!adds_up(c), "{c}");
    }
}

#[test]
fn labels_and_sections_add_up_to_the_trace() {
    for by in ["label", "op", "section"] {
        let a = ask(&format!("top latest --trace Step --by {by} --all --tsv")).unwrap();
        let us: f64 = a
            .body
            .lines()
            .skip(1)
            .map(|l| l.split('\t').nth(1).unwrap().parse::<f64>().unwrap())
            .sum();
        // Each row is rounded to 0.1 us.
        assert!((us - 2345.847).abs() < 0.7, "{by}: {us}");
    }
    let e = refusal("top latest --trace Chunk --by section");
    assert!(e.contains("TT_SECTIONS=1"), "{e}");
}

#[test]
fn an_op_is_found_by_index_label_or_part_of_one() {
    let out = text("op latest attention/pv --trace Step");
    assert!(out.contains(" attention/pv\n"), "{out}");
    // An exact label wins over the longer ones that contain it.
    let out = text("op latest float_matmul --trace Step");
    assert!(
        out.contains("3 ops have the label `float_matmul`; this is the longest"),
        "{out}"
    );
    let e = refusal("op latest float --trace Step");
    assert!(e.contains("labels; name one"), "{e}");
    // An op the trace has and the profile did not time is not an op that does not exist.
    let e = refusal("op latest 0 --trace Chunk");
    assert!(e.contains("no replay of this profile timed it"), "{e}");
    let e = refusal("op latest 99 --trace Chunk");
    assert!(e.contains("no op 99"), "{e}");
    // Timed whole: its parts are unknown, not nil.
    let index =
        ask("rows latest ops --trace Chunk --where timed=whole --cols index --tsv").unwrap();
    let index = index.body.lines().nth(1).unwrap().to_string();
    let out = text(&format!("op latest {index} --trace Chunk"));
    assert!(out.contains("timed whole, by its barriers"), "{out}");
}

#[test]
fn what_is_cut_is_counted_and_what_is_wrong_is_explained() {
    let out = text("rows latest skew --trace Step -n 2");
    assert!(out.contains("more rows not shown"), "{out}");
    assert!(out.contains("other columns: --columns lists them"), "{out}");
    let e = refusal("rows latest nope");
    assert!(
        e.contains("it has: channels, ops, replays, skew, waits"),
        "{e}"
    );
    let e = refusal("rows latest ../../x");
    assert!(e.contains("it has:"), "{e}");
    let e = refusal("top latest");
    assert!(
        e.contains("pick a trace") && e.contains("Step(9216): 12 of 12"),
        "{e}"
    );
    let e = refusal("show 5");
    assert!(e.contains("no profile `5`"), "{e}");
    let e = refusal("show latest --chip chip7");
    assert!(e.contains("no profile here has `chip7`"), "{e}");
    let e = refusal("top latest --nope");
    assert!(e.contains("no option --nope"), "{e}");
}

#[test]
fn filters_are_read_with_the_longest_comparison() {
    let f = |s: &str| Filter::parse(s).map(|f| (f.col, f.cmp, f.with));
    let is = |c: &str, cmp, w: &str| Ok((c.to_string(), cmp, w.to_string()));
    assert_eq!(f("span_us>=5"), is("span_us", ">=", "5"));
    assert_eq!(f("label!~a=b"), is("label", "!~", "a=b"));
    assert_eq!(f("label = x"), is("label", "=", "x"));
    assert!(f("label").is_err());
    assert!(f("=5").is_err());
    assert!(f("span_us>long").is_err());
}

#[test]
fn runs_are_dated_from_their_number() {
    assert_eq!(date(0), "1970-01-01 00:00 UTC");
    assert_eq!(date(951_782_400), "2000-02-29 00:00 UTC");
    assert_eq!(date(1_797_969_114), "2026-12-22 19:51 UTC");
}
