//! `cargo xtask check-quality`: counts of what the code should have less of, each held to a ceiling that only goes down,
//! and dead references in the documentation.
//!
//! The counts come from tokens, never from text, so a comment or a string neither adds to one nor hides code from it.
//! `USAGE` says what is counted. What a token count cannot know:
//!
//! - It has no types. `x.unwrap()` counts whatever `x` is; `x.expect(a, b)` does not, because a method with two arguments
//!   is not the standard one.
//! - Code behind any `cfg` other than `test` counts, compiled or not, and a macro's body counts once, not per use.
//! - `clippy::undocumented_unsafe_blocks` is the model for `undocumented_unsafe`, and differs a little. Clippy sees only
//!   what one build compiles. It accepts a comment above the statement for a block one expression deep, this for any
//!   depth of parentheses. This asks for words after `SAFETY:`.
//!
//! Inline `#[cfg(test)]` modules count toward a file's length: the remedy for a long file is to move them out.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::util::workspace_root;

mod docs;
mod lexer;
mod modules;
mod ratchet;
mod source;
mod toml;

#[cfg(test)]
mod tests;

use docs::External;
use ratchet::{Problem, Ratchet};
use source::Source;

const USAGE: &str = "\
usage: cargo xtask check-quality [--tighten | --list [<crate>]...]

  Holds each crate to its ceilings in xtask/quality-ratchet.toml:

  clippy_allows        lints named by `allow` or `expect` attributes (through cfg_attr too)
                       and by the crate's [lints] table: clippy::* but too_many_arguments, and
                       `warnings`
  env_reads            std::env::var, var_os, vars and vars_os outside config.rs and config/, not in
                       test code
  expects              .expect() and .expect_err(), not in test code, where a request, a file or the
                       hardware can be at fault: tt-serve, tt-device, tt-kmd, and the loaders of any
                       crate (load.rs, loader.rs, checkpoint.rs and folders of those names).
                       Elsewhere one that states what holds is good code, and is not counted
  many_arguments       functions let off clippy::too_many_arguments, not in test code
  panics               panic!, unreachable!, todo!, unimplemented! and panic_any, in the same places
  undocumented_unsafe  unsafe blocks and impls without a `// SAFETY:` comment right above them
                       or above their statement
  unwraps              .unwrap() and .unwrap_err(), not in test code
  lines                a hand-written file outside tests/, benches/ and examples/ over 2,500 lines,
                       test-only items not counted, is listed with its ceiling and the reason in a
                       comment. From 1,000 lines a file is only noted: ask whether it does one job

  Also: tt-isa and tt-firmware have no external dependency, no Clippy lint is allowed for the
  whole workspace, and every relative link, anchor and file name in backticks in the tracked
  Markdown leads somewhere. A document in docs/plans/ may name a file that is yet to come where
  it says so: `a.rs` → `a/b.rs`, NEW `a.rs`, or `a.rs` (new). Names of files outside this
  repository are listed under [external].

  --tighten   lower each ceiling to the present count and delete stale entries; never raises one
  --list      print each counted hit, of all crates or of those named";

const RATCHET: &str = "xtask/quality-ratchet.toml";

/// From here a hand-written file is worth a look. Length alone is no defect, so nothing fails.
const NOTED_FILE: usize = 1000;

/// A hand-written file over this many lines is listed in the ratchet, with a reason, or fails.
const LONG_FILE: usize = 2500;

/// Files a generator writes: exempt from [`LONG_FILE`], and from nothing else.
const GENERATED: &[&str] = &[
    "crates/burn-tt/src/generated/ops.rs",
    "crates/tt-firmware/src/ttinsn_programs.in",
    "crates/tt-isa/src/cfg/generated.rs",
    "crates/tt-isa/src/isa/generated.rs",
];

/// The manifests without external dependencies, and the crates of this repository each may use.
const DEPENDENCY_FREE: &[(&str, &[&str])] = &[
    ("crates/tt-isa/Cargo.toml", &[]),
    ("crates/tt-firmware/Cargo.toml", &["tt-isa"]),
];

/// The crates whose input comes from outside: requests, the driver and the card.
const OUTSIDE_INPUT_CRATES: &[&str] = &["crates/tt-device/", "crates/tt-kmd/", "crates/tt-serve/"];

/// The files and folders that read a model's files, in any crate.
const LOADERS: &[&str] = &["load", "loader", "checkpoint"];

/// Documents whose file names are history and stay as they were. Their links are checked.
const HISTORY: &[&str] = &["docs/learnings/performance-log.md"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Metric {
    ClippyAllows,
    EnvReads,
    Expects,
    ManyArguments,
    Panics,
    UndocumentedUnsafe,
    Unwraps,
}

const METRICS: &[Metric] = &[
    Metric::ClippyAllows,
    Metric::EnvReads,
    Metric::Expects,
    Metric::ManyArguments,
    Metric::Panics,
    Metric::UndocumentedUnsafe,
    Metric::Unwraps,
];

impl Metric {
    fn key(self) -> &'static str {
        match self {
            Self::ClippyAllows => "clippy_allows",
            Self::EnvReads => "env_reads",
            Self::Expects => "expects",
            Self::ManyArguments => "many_arguments",
            Self::Panics => "panics",
            Self::UndocumentedUnsafe => "undocumented_unsafe",
            Self::Unwraps => "unwraps",
        }
    }

    /// Whether test code may do it freely.
    fn is_for_shipped_code(self) -> bool {
        matches!(
            self,
            Self::EnvReads | Self::Expects | Self::ManyArguments | Self::Panics | Self::Unwraps
        )
    }

    /// Whether it counts in the file at `path`: a stated invariant is a defect only where something outside the program
    /// can break it.
    fn counts_in(self, path: &str) -> bool {
        !matches!(self, Self::Expects | Self::Panics) || takes_outside_input(path)
    }
}

fn takes_outside_input(path: &str) -> bool {
    OUTSIDE_INPUT_CRATES.iter().any(|c| path.starts_with(c))
        || path
            .split('/')
            .any(|part| LOADERS.contains(&part.trim_end_matches(".rs")))
}

/// One counted hit, by its path from the root.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Found {
    metric: Metric,
    path: String,
    line: usize,
}

/// What one crate holds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Counts {
    found: Vec<Found>,
    /// The hand-written files over [`LONG_FILE`], from the crate's folder, with their lengths.
    long_files: BTreeMap<String, usize>,
    /// Those over [`NOTED_FILE`] and no longer than that.
    noted_files: BTreeMap<String, usize>,
}

impl Counts {
    fn of(&self, metric: Metric) -> usize {
        self.found.iter().filter(|f| f.metric == metric).count()
    }
}

/// The text of the files a check reads, by path from the root.
type Texts = BTreeMap<String, String>;

/// Every crate's counts, and what is wrong whatever the ceilings.
#[derive(Default)]
struct Survey {
    crates: BTreeMap<String, Counts>,
    problems: Vec<String>,
}

pub fn run(args: impl Iterator<Item = String>) -> Result<(), String> {
    let args: Vec<String> = args.collect();
    let (tighten, list) = match args.first().map(String::as_str) {
        None => (false, None),
        Some("--tighten") if args.len() == 1 => (true, None),
        Some("--list") => (false, Some(&args[1..])),
        Some("--help" | "-h") => {
            println!("{USAGE}");
            return Ok(());
        }
        Some(_) => return Err(USAGE.to_string()),
    };
    let root = workspace_root();
    let files = repository_files(&root)?;
    let texts = read(&root, files.iter().filter(|p| is_read(p)))?;
    let survey = survey(&texts, |path| root.join(path).is_file())?;
    if let Some(crates) = list {
        return print_hits(&survey, &texts, crates);
    }

    let ratchet_text = texts
        .get(RATCHET)
        .ok_or_else(|| format!("{RATCHET} is missing"))?;
    let ratchet = Ratchet::parse(ratchet_text).map_err(|e| format!("{RATCHET}: {e}"))?;
    warn_of_raises(&root, &ratchet);
    let mut comparison = ratchet.compare(&survey.crates);
    let docs = check_docs(&texts, &files, &ratchet, &mut comparison);
    for d in &docs.done {
        println!(
            "{}:{}: gives {} as new, and it exists: is that item done?",
            d.doc, d.line, d.what
        );
    }

    if tighten && !(comparison.lower.is_empty() && comparison.delete.is_empty()) {
        let text = ratchet.tighten(ratchet_text, &comparison);
        std::fs::write(root.join(RATCHET), &text).map_err(|e| format!("writing {RATCHET}: {e}"))?;
        println!(
            "{RATCHET}: {} ceilings lowered, {} stale lines deleted",
            comparison.lower.len(),
            comparison.delete.len()
        );
        // What is left is over its ceiling, or needs an entry only a person should add.
        let again = Ratchet::parse(&text).map_err(|e| format!("{RATCHET}: {e}"))?;
        comparison = again.compare(&survey.crates);
        check_docs(&texts, &files, &again, &mut comparison);
    } else if !comparison.lower.is_empty() {
        for l in &comparison.lower {
            println!("can drop: {} {} -> {}", l.what, l.from, l.to);
        }
        println!("run `cargo xtask check-quality --tighten` to lower the above");
    }

    let problems = problems(&root, &texts, &survey, &docs, &comparison);
    if problems.is_empty() {
        print_totals(&survey, &docs, &texts);
        return Ok(());
    }
    let hint = if comparison.delete.is_empty() {
        ""
    } else {
        "\n`cargo xtask check-quality --tighten` deletes stale entries"
    };
    Err(format!(
        "quality problems: {}\n  {}{hint}",
        problems.len(),
        problems.join("\n  ")
    ))
}

/// Say which ceilings this branch raised. That is not an error: a person may have a reason. Without the branch's history
/// there is nothing to compare with.
fn warn_of_raises(root: &Path, ratchet: &Ratchet) {
    let old = merge_base(root).and_then(|base| git(root, &["show", &format!("{base}:{RATCHET}")]));
    if let Some(old) = old.ok().and_then(|text| Ratchet::parse(&text).ok()) {
        for raised in ratchet.raised_since(&old) {
            println!("RAISED by hand in this branch: {raised}");
        }
    }
}

/// Everything that fails the check, one text each.
fn problems(
    root: &Path,
    texts: &Texts,
    survey: &Survey,
    docs: &docs::Report,
    comparison: &ratchet::Comparison,
) -> Vec<String> {
    let mut out = survey.problems.clone();
    let dead = docs.dead.iter();
    out.extend(dead.map(|d| format!("{}:{}: {}", d.doc, d.line, d.what)));
    let mut before = None;
    for problem in &comparison.problems {
        match problem {
            Problem::Other(text) => out.push(text.clone()),
            Problem::Count {
                krate,
                metric,
                count,
                ceiling,
            } => {
                let before = before.get_or_insert_with(|| Before::read(root, texts));
                let new = before.new_hits(krate, *metric, survey, texts);
                out.push(format!(
                    "{krate}: {} {count}, its ceiling is {ceiling}\n{new}",
                    metric.key()
                ));
            }
        }
    }
    out
}

fn print_totals(survey: &Survey, docs: &docs::Report, texts: &Texts) {
    let crates = survey.crates.values();
    let totals: Vec<String> = METRICS
        .iter()
        .map(|m| {
            format!(
                "{} {}",
                m.key(),
                crates.clone().map(|c| c.of(*m)).sum::<usize>()
            )
        })
        .collect();
    println!(
        "ok: {} crates within their ceilings: {}; {} files over {LONG_FILE} lines within their own; \
         {} links and {} file names in {} documents lead somewhere",
        survey.crates.len(),
        totals.join(", "),
        crates.map(|c| c.long_files.len()).sum::<usize>(),
        docs.links,
        docs.paths,
        texts.keys().filter(|p| p.ends_with(".md")).count(),
    );
    let noted: usize = survey.crates.values().map(|c| c.noted_files.len()).sum();
    if noted > 0 {
        println!(
            "note: {noted} files of {NOTED_FILE} to {LONG_FILE} lines: does each do one job? `--list` names them"
        );
    }
}

/// Whether the check reads this file's text.
fn is_read(path: &str) -> bool {
    [".rs", ".in", ".md"].iter().any(|e| path.ends_with(e))
        || path == RATCHET
        || path.rsplit('/').next() == Some("Cargo.toml")
}

fn is_source(path: &str) -> bool {
    path.ends_with(".rs") || path.ends_with(".in")
}

fn git(root: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .map_err(|e| format!("could not run git: {e}"))?;
    if !out.status.success() {
        let why = String::from_utf8_lossy(&out.stderr);
        return Err(format!("git {}: {}", args.join(" "), why.trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The commit this branch started from.
fn merge_base(root: &Path) -> Result<String, String> {
    let base = git(root, &["merge-base", "HEAD", "origin/main"])
        .or_else(|_| git(root, &["merge-base", "HEAD", "main"]))?;
    Ok(base.trim().to_string())
}

fn paths(list: &str) -> impl Iterator<Item = String> + '_ {
    list.split('\0')
        .filter(|p| !p.is_empty())
        .map(str::to_string)
}

/// The tracked files that are there, and the new ones outside build output and pinned inputs.
fn repository_files(root: &Path) -> Result<BTreeSet<String>, String> {
    let gone: BTreeSet<String> = paths(&git(root, &["ls-files", "-z", "--deleted"])?).collect();
    let tracked = git(root, &["ls-files", "-z"])?;
    let new = git(root, &["ls-files", "-z", "--others", "--exclude-standard"])?;
    let new = paths(&new).filter(|p| {
        !p.starts_with(".claude/")
            && !p
                .split('/')
                .any(|part| part == "target" || part == "vendor")
    });
    Ok(paths(&tracked)
        .filter(|p| !gone.contains(p))
        .chain(new)
        .collect())
}

/// Run `f` on each item, on every core, in order.
fn in_parallel<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
    let mut done: Vec<(usize, R)> = std::thread::scope(|scope| {
        let work = || {
            let mut done = Vec::new();
            while let Some((i, item)) = {
                let i = next.fetch_add(1, Ordering::Relaxed);
                items.get(i).map(|item| (i, item))
            } {
                done.push((i, f(item)));
            }
            done
        };
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        workers
            .into_iter()
            .flat_map(|w| match w.join() {
                Ok(done) => done,
                Err(panic) => std::panic::resume_unwind(panic),
            })
            .collect()
    });
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, r)| r).collect()
}

fn read<'a>(root: &Path, files: impl Iterator<Item = &'a String>) -> Result<Texts, String> {
    let files: Vec<&String> = files.collect();
    in_parallel(&files, |path| {
        std::fs::read_to_string(root.join(path))
            .map(|text| ((*path).clone(), text))
            .map_err(|e| format!("reading {path}: {e}"))
    })
    .into_iter()
    .collect()
}

/// Count everything in `texts`. `exists` says whether a path outside them is a file.
fn survey(texts: &Texts, exists: impl Fn(&str) -> bool) -> Result<Survey, String> {
    let mut out = Survey::default();
    let workspace = manifest(texts, "Cargo.toml")?;
    // The firmware is a workspace of its own, which the root excludes.
    let folders: Vec<String> = workspace
        .entries
        .iter()
        .filter(|e| matches!(e.path()[..], ["workspace", "members" | "exclude"]))
        .flat_map(|e| e.strings())
        .map(str::to_string)
        .collect();
    let name = |folder: &str| folder.rsplit('/').next().unwrap_or(folder).to_string();
    for folder in &folders {
        out.crates.insert(name(folder), Counts::default());
    }

    let sources: Vec<(&String, &String)> = texts.iter().filter(|(p, _)| is_source(p)).collect();
    let scanned = in_parallel(&sources, |(path, text)| {
        let is_config = path.ends_with("/config.rs") || path.contains("/config/");
        source::scan(text, is_config).map_err(|e| format!("{path}: {e}"))
    });
    let mut by_path: BTreeMap<String, Source> = BTreeMap::new();
    for ((path, _), source) in sources.iter().zip(scanned) {
        by_path.insert((*path).clone(), source?);
    }
    let mut unseen = Vec::new();
    let tests = modules::test_only(&by_path, &folders, &mut unseen);
    for (path, line, target) in unseen {
        if !target.starts_with("vendor/") && exists(&target) {
            out.problems.push(format!(
                "{path}:{line}: brings in {target}, which is not counted: name it `.rs` and add it to git"
            ));
        }
    }

    for (path, source) in &by_path {
        let krate = folders
            .iter()
            .find_map(|f| Some((f, path.strip_prefix(f.as_str())?.strip_prefix('/')?)));
        let Some((folder, inside)) = krate else {
            out.problems.push(format!(
                "{path}: not in a crate of the workspace, so nothing counts it"
            ));
            continue;
        };
        let counts = out.crates.entry(name(folder)).or_default();
        let is_test = tests.contains(path.as_str());
        for hit in &source.hits {
            if hit.metric.counts_in(path) && !(is_test && hit.metric.is_for_shipped_code()) {
                counts.found.push(Found {
                    metric: hit.metric,
                    path: path.clone(),
                    line: hit.line,
                });
            }
        }
        if !is_test && !GENERATED.contains(&path.as_str()) {
            let files = if source.lines > LONG_FILE {
                &mut counts.long_files
            } else if source.lines > NOTED_FILE {
                &mut counts.noted_files
            } else {
                continue;
            };
            files.insert(inside.to_string(), source.lines);
        }
    }

    for path in GENERATED {
        if !texts.contains_key(*path) {
            out.problems.push(format!(
                "{path}: GENERATED in xtask/src/quality/mod.rs exempts it, but there is no such file"
            ));
        }
    }
    for line in allowed_lints(&workspace) {
        out.problems.push(format!(
            "Cargo.toml:{line}: allows a Clippy lint for the whole workspace"
        ));
    }
    for folder in &folders {
        let path = format!("{folder}/Cargo.toml");
        let allowed = allowed_lints(&manifest(texts, &path)?);
        let counts = out.crates.entry(name(folder)).or_default();
        counts.found.extend(allowed.into_iter().map(|line| Found {
            metric: Metric::ClippyAllows,
            path: path.clone(),
            line,
        }));
    }
    for (path, own) in DEPENDENCY_FREE {
        for (line, dependency) in external_dependencies(&manifest(texts, path)?, own) {
            out.problems.push(format!(
                "{path}:{line}: depends on {dependency}, and this crate stays without dependencies"
            ));
        }
    }
    Ok(out)
}

fn manifest(texts: &Texts, path: &str) -> Result<toml::Document, String> {
    let text = texts
        .get(path)
        .ok_or_else(|| format!("{path} is missing"))?;
    toml::parse(text).map_err(|e| format!("{path}: {e}"))
}

/// The lines of a manifest's `[lints]` tables that allow a Clippy lint, `undocumented_unsafe_blocks` aside: Clippy has it
/// off by default, and [`Metric::UndocumentedUnsafe`] counts what it would find.
fn allowed_lints(manifest: &toml::Document) -> Vec<usize> {
    manifest
        .entries
        .iter()
        .filter(|e| {
            let path = e.path();
            let lint = path.strip_prefix(&["workspace"]).unwrap_or(&path);
            let is_clippy = match lint {
                ["lints", "clippy", name, ..] => *name != "undocumented_unsafe_blocks",
                ["lints", "rust", "warnings", ..] => true,
                _ => false,
            };
            is_clippy && e.value.contains("\"allow\"")
        })
        .map(|e| e.line)
        .collect()
}

/// The dependencies a manifest declares, of any kind and for any target, other than `own` by path.
fn external_dependencies(manifest: &toml::Document, own: &[&str]) -> Vec<(usize, String)> {
    let is_kind = |s: &str| {
        matches!(
            s.replace('_', "-").as_str(),
            "dependencies" | "dev-dependencies" | "build-dependencies"
        )
    };
    let tables = manifest.tables.iter().map(|t| (t.path(), t.line, None));
    let entries = manifest
        .entries
        .iter()
        .map(|e| (e.path(), e.line, Some(e.value.as_str())));
    let mut out = Vec::new();
    for (path, line, value) in tables.chain(entries) {
        let inside = match path[..] {
            ["target", _, ref rest @ ..] => rest,
            ref all => all,
        };
        match (inside, value) {
            ([kind], Some(table)) if is_kind(kind) && table != "{}" => {
                out.push((line, table.to_string()));
            }
            // `[dependencies.name]`, whose keys follow.
            ([kind, name], None) if is_kind(kind) && !own.contains(name) => {
                out.push((line, (*name).to_string()));
            }
            ([kind, name], Some(value))
                if is_kind(kind)
                    && !(own.contains(name)
                        && value.contains("path")
                        && !value.contains("version")) =>
            {
                out.push((line, (*name).to_string()));
            }
            _ => {}
        }
    }
    out
}

fn check_docs(
    texts: &Texts,
    files: &BTreeSet<String>,
    ratchet: &Ratchet,
    comparison: &mut ratchet::Comparison,
) -> docs::Report {
    let documents: Texts = texts
        .iter()
        .filter(|(path, _)| path.ends_with(".md"))
        .map(|(path, text)| (path.clone(), text.clone()))
        .collect();
    let external: Vec<External> = ratchet.external.iter().map(|(e, _)| e.clone()).collect();
    let files = docs::Files::new(files.iter().cloned());
    let report = docs::check(&documents, &files, &external, HISTORY);
    for (External { name, place }, line) in &ratchet.external {
        let why = if files.any_ends_in(name.trim_end_matches('/')) {
            "a file of this repository has that name"
        } else if !report.external.contains(name) {
            "no document names it"
        } else {
            continue;
        };
        comparison.stale(
            format!("[external] \"{name}\" = \"{place}\": {why}: delete the entry"),
            vec![*line],
        );
    }
    report
}

fn print_hits(survey: &Survey, texts: &Texts, crates: &[String]) -> Result<(), String> {
    for name in crates {
        if !survey.crates.contains_key(name) {
            return Err(format!("there is no crate `{name}`"));
        }
    }
    for (name, counts) in &survey.crates {
        if !crates.is_empty() && !crates.contains(name) {
            continue;
        }
        for metric in METRICS {
            for f in counts.found.iter().filter(|f| f.metric == *metric) {
                println!(
                    "{}: {}:{}: {}",
                    metric.key(),
                    f.path,
                    f.line,
                    line_of(texts, f)
                );
            }
        }
        for (file, lines) in counts.long_files.iter().chain(&counts.noted_files) {
            println!("lines: {name}: {file}: {lines}");
        }
    }
    Ok(())
}

fn line_of<'a>(texts: &'a Texts, found: &Found) -> &'a str {
    texts
        .get(&found.path)
        .and_then(|t| t.lines().nth(found.line.saturating_sub(1)))
        .map_or("", str::trim)
}

/// The tree this branch started from, to tell new hits from old ones.
struct Before(Result<(String, Survey, Texts), String>);

impl Before {
    fn read(root: &Path, now: &Texts) -> Self {
        let read = || -> Result<_, String> {
            let base = merge_base(root)?;
            let mut texts = now.clone();
            let tracked: BTreeSet<String> =
                paths(&git(root, &["ls-tree", "-r", "-z", "--name-only", &base])?).collect();
            texts.retain(|path, _| tracked.contains(path));
            let changed = git(root, &["diff", "-z", "--name-only", "--no-renames", &base])?;
            for path in paths(&changed).filter(|p| tracked.contains(p) && is_read(p)) {
                let text = git(root, &["show", &format!("{base}:{path}")])?;
                texts.insert(path, text);
            }
            let survey = survey(&texts, |_| false)?;
            Ok((base, survey, texts))
        };
        Self(read())
    }

    /// The hits whose line of code the crate did not hold as often before, one a line. A move alone adds none.
    fn new_hits(&self, krate: &str, metric: Metric, now: &Survey, texts: &Texts) -> String {
        let all = format!("      `cargo xtask check-quality --list {krate}` prints them all");
        let (base, before, old_texts) = match &self.0 {
            Ok(before) => before,
            Err(why) => return format!("      which are new is not known: {why}\n{all}"),
        };
        let hits = |survey: &Survey| -> Vec<Found> {
            let counts = survey.crates.get(krate).into_iter();
            counts
                .flat_map(|c| c.found.iter().filter(|f| f.metric == metric).cloned())
                .collect()
        };
        let mut old: BTreeMap<&str, usize> = BTreeMap::new();
        let old_hits = hits(before);
        for found in &old_hits {
            *old.entry(line_of(old_texts, found)).or_insert(0) += 1;
        }
        let mut new = Vec::new();
        for found in hits(now) {
            let line = line_of(texts, &found);
            match old.get_mut(line) {
                Some(n) if *n > 0 => *n -= 1,
                _ => new.push(format!("      {}:{}: {line}", found.path, found.line)),
            }
        }
        if new.is_empty() {
            return format!("      none is new since {base:.12}\n{all}");
        }
        format!("      new since {base:.12}:\n{}", new.join("\n"))
    }
}
