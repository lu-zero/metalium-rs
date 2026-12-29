//! Which files only a test build compiles.
//!
//! A file is test-only when it is under a crate's `tests/`, `benches/` or `examples/`, or when each declaration that
//! reaches it is behind `cfg(test)` or in a file that is itself test-only. One declaration from shipped code is enough to
//! make it shipped, wherever it is; so is no declaration at all.

use std::collections::{BTreeMap, BTreeSet};

use super::source::{Source, Target};

const TEST_FOLDERS: &[&str] = &["tests", "benches", "examples"];

/// The test-only files among `sources`, whose keys are paths from the repository root.
///
/// `crates` are the crates' folders. Files that a source pulls in by a literal path and that nobody scanned are put into
/// `unseen`, as (source, line, path).
pub fn test_only<'a>(
    sources: &'a BTreeMap<String, Source>,
    crates: &[String],
    unseen: &mut Vec<(String, usize, String)>,
) -> BTreeSet<&'a str> {
    let mut to: BTreeMap<&str, Vec<(&str, bool)>> = BTreeMap::new();
    let mut declared: BTreeSet<&str> = BTreeSet::new();
    for (path, source) in sources {
        for pull in &source.pulls {
            let candidates = candidates(path, &pull.target);
            let found = candidates
                .iter()
                .find_map(|c| sources.get_key_value(c.as_str()));
            match (found, &pull.target) {
                (Some((file, _)), _) => {
                    to.entry(path).or_default().push((file, pull.test));
                    declared.insert(file);
                }
                (None, Target::Module { .. }) => {}
                (None, Target::Path { .. } | Target::Include(_)) => {
                    if let Some(c) = candidates.into_iter().next() {
                        unseen.push((path.clone(), pull.line, c));
                    }
                }
            }
        }
    }

    let in_test_folder = |path: &str| {
        crates.iter().any(|krate| {
            path.strip_prefix(krate.as_str())
                .and_then(|p| p.strip_prefix('/'))
                .and_then(|p| p.split_once('/'))
                .is_some_and(|(folder, _)| TEST_FOLDERS.contains(&folder))
        })
    };
    let is_test_root =
        |path: &str| in_test_folder(path) || sources.get(path).is_some_and(|s| s.test_only);
    let reach = |roots: Vec<&'a str>, through_tests: bool| {
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        let mut pending = roots;
        while let Some(path) = pending.pop() {
            if sources.get(path).is_some_and(|s| s.test_only) && !through_tests {
                continue;
            }
            if seen.insert(path) {
                let next = to.get(path).into_iter().flatten();
                pending.extend(next.filter(|(_, t)| through_tests || !t).map(|(f, _)| *f));
            }
        }
        seen
    };
    let paths = || sources.keys().map(String::as_str);
    let shipped = reach(
        paths()
            .filter(|p| !declared.contains(p) && !is_test_root(p))
            .collect(),
        false,
    );
    let tested = {
        let mut roots: Vec<&str> = paths().filter(|p| is_test_root(p)).collect();
        for (from, files) in &to {
            // A cycle nothing else reaches is not a reason to call a file a test.
            if shipped.contains(from) {
                roots.extend(files.iter().filter(|(_, test)| *test).map(|(f, _)| *f));
            }
        }
        reach(roots, true)
    };
    paths()
        .filter(|p| tested.contains(p) && !shipped.contains(p))
        .collect()
}

/// Where the compiler would look for `target`, declared in `path`, most likely first.
fn candidates(path: &str, target: &Target) -> Vec<String> {
    let (folder, file) = path.rsplit_once('/').unwrap_or(("", path));
    let stem = file.strip_suffix(".rs").unwrap_or(file);
    let own = join(folder, stem);
    match target {
        Target::Include(p) => vec![join(folder, p)],
        Target::Path { within, path } if within.is_empty() => vec![join(folder, path)],
        Target::Path { within, path } => {
            let within = within.join("/");
            vec![
                join(&join(&own, &within), path),
                join(&join(folder, &within), path),
            ]
        }
        Target::Module { within, name } => {
            // A crate's root and `mod.rs` keep their modules beside them, any other file in a folder of its name. The
            // other place is tried as well: a root can have any name.
            let beside = matches!(stem, "mod" | "lib" | "main" | "build");
            let bases = if beside {
                [folder, &own]
            } else {
                [&own, folder]
            };
            bases
                .iter()
                .flat_map(|base| {
                    let at = join(base, &join(&within.join("/"), name));
                    [format!("{at}.rs"), format!("{at}/mod.rs")]
                })
                .collect()
        }
    }
}

/// `path` as seen from `folder`, with `.` and `..` resolved.
pub fn join(folder: &str, path: &str) -> String {
    let mut parts: Vec<&str> = folder.split('/').filter(|p| !p.is_empty()).collect();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." if parts.last().is_some_and(|p| *p != "..") => {
                parts.pop();
            }
            _ => parts.push(part),
        }
    }
    parts.join("/")
}
