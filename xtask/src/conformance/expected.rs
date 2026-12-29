//! The expected-failures file: its groups and categories, read, written and held against outcomes.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use super::{Lane, Matmul, Opts};
use crate::testrun::Verdict;
use crate::util::workspace_root;

/// Why a test is expected to fail. Every entry needs one, and `todo` is only a
/// place to put a new failure until it has been looked at.
pub(super) const CATEGORIES: &[&str] = &[
    "unsupported-dtype",
    "unsupported-op",
    "precision",
    "bug",
    "sim-divergence",
    "timeout",
    "slow",
    "todo",
];

/// A test that passes on the simulator, but in more than the run's limit on a loaded host
/// (`slow`): its group names its own limit (`timeout_secs`), and within it the test must pass. It
/// is not an expected failure: a timeout (a hang) or a failure fails the run.
pub(super) const SLOW: &str = "slow";

/// A test's outcome from its verdict and its entry's category, if it is listed.
pub(super) fn outcome(verdict: Verdict, listed: Option<&str>) -> Outcome {
    match (verdict, listed) {
        (Verdict::Pass, None) | (Verdict::Pass, Some(SLOW)) => Outcome::Pass,
        (_, Some(SLOW)) | (_, None) => Outcome::UnexpectedFailure,
        (Verdict::Pass, Some(_)) => Outcome::UnexpectedPass,
        (_, Some(_)) => Outcome::ExpectedFailure,
    }
}

/// One reason and the tests it explains.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Group {
    pub(super) category: String,
    pub(super) reason: String,
    /// A `slow` group's limit for its tests, in seconds (the run's own if that is longer).
    pub(super) timeout_secs: Option<u64>,
    pub(super) tests: BTreeSet<String>,
}

pub(super) fn expected_path(o: &Opts) -> PathBuf {
    let name = format!(
        "expected-failures{}{}{}{}.toml",
        if o.lane == Lane::Silicon {
            "-silicon"
        } else {
            ""
        },
        if o.fusion { "-fusion" } else { "" },
        if o.matmul == Matmul::Exact {
            "-exact"
        } else {
            ""
        },
        if o.matmul == Matmul::Accurate {
            "-accurate"
        } else {
            ""
        }
    );
    workspace_root()
        .join("crates/burn-tt-conformance")
        .join(name)
}

/// Read the expected-failures file.
///
/// A hand parser for the one shape the file has (`[[group]]` tables of a
/// `category`, a `reason` and a `tests` array of strings), for the reason the rest
/// of xtask is dependency-free. Anything else is an error, so a typo cannot
/// quietly drop an entry.
/// Where a line of the hand-parsed file is read: outside a group's `tests`
/// array, or inside it, where every line is a quoted name until `]`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LineState {
    Table,
    Tests,
}

pub(super) fn read_expected(path: &Path) -> Result<Vec<Group>, String> {
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let bad = |n: usize, what: &str| format!("{}:{}: {what}", path.display(), n + 1);
    let mut groups: Vec<Group> = Vec::new();
    let mut state = LineState::Table;
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if state == LineState::Tests {
            if line == "]" {
                state = LineState::Table;
                continue;
            }
            let name = unquote(line.trim_end_matches(','))
                .ok_or_else(|| bad(n, "expected a quoted test name"))?;
            let group = groups.last_mut().ok_or_else(|| bad(n, "no group"))?;
            if !group.tests.insert(name.clone()) {
                return Err(bad(n, &format!("`{name}` is listed twice in the group")));
            }
            continue;
        }
        if line == "[[group]]" {
            groups.push(Group {
                category: String::new(),
                reason: String::new(),
                timeout_secs: None,
                tests: BTreeSet::new(),
            });
            continue;
        }
        let (key, value) = line
            .split_once('=')
            .ok_or_else(|| bad(n, "expected `key = value`"))?;
        let (key, value) = (key.trim(), value.trim());
        let group = groups
            .last_mut()
            .ok_or_else(|| bad(n, "a key before the first [[group]]"))?;
        match key {
            "category" => {
                let c = unquote(value).ok_or_else(|| bad(n, "expected a quoted string"))?;
                if !CATEGORIES.contains(&c.as_str()) {
                    return Err(bad(
                        n,
                        &format!("unknown category `{c}`; one of {CATEGORIES:?}"),
                    ));
                }
                group.category = c;
            }
            "reason" => {
                group.reason = unquote(value).ok_or_else(|| bad(n, "expected a quoted string"))?
            }
            "timeout_secs" => {
                let secs = value
                    .parse::<u64>()
                    .ok()
                    .filter(|&s| s > 0)
                    .ok_or_else(|| bad(n, "expected a whole number of seconds"))?;
                group.timeout_secs = Some(secs);
            }
            "tests" if value == "[" => state = LineState::Tests,
            _ => return Err(bad(n, &format!("unexpected `{key}`"))),
        }
    }
    if state == LineState::Tests {
        return Err(format!("{}: unterminated `tests` array", path.display()));
    }
    for g in &groups {
        if g.category.is_empty() || g.reason.trim().is_empty() {
            return Err(format!(
                "{}: a group needs a category and a reason (tests: {:?})",
                path.display(),
                g.tests.iter().next()
            ));
        }
    }
    // A limit belongs to a `slow` group, and a `slow` group has one.
    for g in &groups {
        if (g.category == SLOW) != g.timeout_secs.is_some() {
            return Err(format!(
                "{}: `timeout_secs` is a `slow` group's, and a `slow` group needs it (tests: {:?})",
                path.display(),
                g.tests.iter().next()
            ));
        }
    }
    // A test explained twice has two reasons, and one of them is wrong.
    let mut seen = BTreeMap::new();
    for g in &groups {
        for t in &g.tests {
            if let Some(other) = seen.insert(t.clone(), &g.reason) {
                return Err(format!(
                    "{}: `{t}` is in two groups ({other:?} and {:?})",
                    path.display(),
                    g.reason
                ));
            }
        }
    }
    Ok(groups)
}

fn unquote(s: &str) -> Option<String> {
    let inner = s.trim().strip_prefix('"')?.strip_suffix('"')?;
    let mut out = String::new();
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                _ => return None,
            }
        } else {
            out.push(c);
        }
    }
    Some(out)
}

fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

const HEADER: &str = "\
# Tests of Burn's own backend suite (vendor/burn-backend-tests, pinned in PINS.toml)
# that burn-tt is expected to fail, and why. `cargo xtask conformance` compares
# every run with this file: an unlisted failure is a regression or a new finding,
# and a listed test that passes is stale, so the list only shrinks. The goal is an
# empty file.
#
# Never loosen a vendored tolerance to make a test pass; a `precision` entry
# names the mechanism, and says whether a bound has been derived.
#
# Test names are `<binary>::<test path>`, as `cargo xtask conformance --list`
# prints them.
";

pub(super) fn write_expected(path: &Path, groups: &[Group]) -> Result<(), String> {
    let mut out = String::from(HEADER);
    for g in groups.iter().filter(|g| !g.tests.is_empty()) {
        out.push_str(&format!(
            "\n[[group]]\ncategory = {}\nreason = {}\n",
            quote(&g.category),
            quote(&g.reason)
        ));
        if let Some(secs) = g.timeout_secs {
            out.push_str(&format!("timeout_secs = {secs}\n"));
        }
        out.push_str("tests = [\n");
        for t in &g.tests {
            out.push_str(&format!("    {},\n", quote(t)));
        }
        out.push_str("]\n");
    }
    fs::write(path, out).map_err(|e| format!("{}: {e}", path.display()))
}

/// What happened to one test, against what the file says.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Outcome {
    Pass,
    ExpectedFailure,
    UnexpectedFailure,
    UnexpectedPass,
}
