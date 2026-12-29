//! `xtask/quality-ratchet.toml`: its ceilings, how a count compares with them, and lowering them.
//!
//! One table a crate and one key a line, in alphabetical order, so that branches which lower different crates' ceilings
//! merge without a conflict. An edit changes only the lines whose value changes.

use std::collections::BTreeMap;

use super::docs::External;
use super::toml::{self, Entry};
use super::{Counts, Metric, LONG_FILE, METRICS, RATCHET};

/// A number in the file, and the line it is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ceiling {
    pub value: usize,
    pub line: usize,
}

#[derive(Debug, Default)]
pub struct CrateCeilings {
    pub counts: BTreeMap<Metric, Ceiling>,
    /// Each file over [`LONG_FILE`], from the crate's folder.
    pub lines: BTreeMap<String, Ceiling>,
    /// Those of `lines` that do not say why.
    pub unexplained: Vec<String>,
}

#[derive(Debug, Default)]
pub struct Ratchet {
    pub crates: BTreeMap<String, CrateCeilings>,
    pub external: Vec<(External, usize)>,
    /// The lines of each table: its path, its header, and its entries.
    tables: Vec<(Vec<String>, usize, Vec<usize>)>,
}

impl Ratchet {
    pub fn parse(text: &str) -> Result<Self, String> {
        if text
            .lines()
            .any(|l| l.starts_with("<<<<<<<") || l.starts_with(">>>>>>>"))
        {
            return Err(
                "it holds a merge conflict. Keep either side of each, then lower the ceilings to \
                        the merged tree's counts with `cargo xtask check-quality --tighten`"
                    .into(),
            );
        }
        let doc = toml::parse(text)?;
        let mut out = Self::default();
        for table in &doc.tables {
            let known = matches!(
                table.path().as_slice(),
                ["crates", _] | ["crates", _, "lines"] | ["external"]
            );
            if !known {
                return Err(format!("line {}: unknown table", table.line));
            }
            if out.tables.iter().any(|(p, ..)| *p == table.path) {
                return Err(format!("line {}: this table is there twice", table.line));
            }
            if out.tables.last().is_some_and(|(p, ..)| *p > table.path) {
                return Err(format!(
                    "line {}: tables go in alphabetical order",
                    table.line
                ));
            }
            if let ["crates", name] = table.path().as_slice() {
                out.crates
                    .insert((*name).to_string(), CrateCeilings::default());
            }
            out.tables
                .push((table.path.clone(), table.line, Vec::new()));
        }
        let mut last: Option<&Entry> = None;
        for entry in &doc.entries {
            let line = entry.line;
            if last.is_some_and(|l| l.path.len() == entry.path.len() && l.path >= entry.path) {
                return Err(format!(
                    "line {line}: a table's keys go in alphabetical order, each once"
                ));
            }
            last = Some(entry);
            out.entry(entry).map_err(|e| format!("line {line}: {e}"))?;
            let table = &entry.path[..entry.path.len() - 1];
            match out.tables.iter_mut().find(|(p, ..)| p == table) {
                Some((_, _, lines)) => lines.push(line),
                None => return Err(format!("line {line}: write this under a `[table]` header")),
            }
        }
        for (name, ceilings) in &out.crates {
            for metric in METRICS {
                if !ceilings.counts.contains_key(metric) {
                    return Err(format!("[crates.{name}] has no `{}`", metric.key()));
                }
            }
        }
        Ok(out)
    }

    fn entry(&mut self, entry: &Entry) -> Result<(), String> {
        let line = entry.line;
        let number = || {
            let value = entry.value.replace('_', "");
            value
                .parse()
                .map(|value| Ceiling { value, line })
                .map_err(|_| format!("`{value}` is not a count"))
        };
        match entry.path().as_slice() {
            ["external", name] => {
                let place = entry.string().filter(|s| !s.is_empty());
                let place = place.ok_or("say where it is, in quotes")?.to_string();
                let name = (*name).to_string();
                self.external.push((External { name, place }, line));
            }
            ["crates", name, "lines", file] => {
                let ceilings = self
                    .crates
                    .get_mut(*name)
                    .ok_or("a crate without its table")?;
                ceilings.lines.insert((*file).to_string(), number()?);
                if entry.comment.is_empty() {
                    ceilings.unexplained.push((*file).to_string());
                }
            }
            ["crates", name, key] => {
                let metric = METRICS
                    .iter()
                    .find(|m| m.key() == *key)
                    .ok_or_else(|| format!("unknown count `{key}`"))?;
                let ceilings = self
                    .crates
                    .get_mut(*name)
                    .ok_or("a crate without its table")?;
                ceilings.counts.insert(*metric, number()?);
            }
            _ => return Err("unknown key".into()),
        }
        Ok(())
    }

    /// Hold `found`, the counts of every crate, against the ceilings.
    pub fn compare(&self, found: &BTreeMap<String, Counts>) -> Comparison {
        let mut out = Comparison::default();
        for (name, ceilings) in &self.crates {
            let Some(counts) = found.get(name) else {
                out.stale(
                    format!("[crates.{name}]: there is no such crate: delete its tables"),
                    self.lines_of(name),
                );
                continue;
            };
            for (&metric, &ceiling) in &ceilings.counts {
                let count = counts.of(metric);
                if count > ceiling.value {
                    out.problems.push(Problem::Count {
                        krate: name.clone(),
                        metric,
                        count,
                        ceiling: ceiling.value,
                    });
                } else {
                    out.lower(format!("{name}: {}", metric.key()), ceiling, count);
                }
            }
            for (file, &ceiling) in &ceilings.lines {
                match counts.long_files.get(file) {
                    Some(&lines) if lines > ceiling.value => out.problems.push(Problem::Other(
                        format!("{name}: {file}: {lines} lines, its ceiling is {}", ceiling.value),
                    )),
                    Some(&lines) => {
                        if ceilings.unexplained.contains(file) {
                            out.problems.push(Problem::Other(format!(
                                "{name}: {file}: say why it is over {LONG_FILE} lines: `\"{file}\" = {lines} # why`"
                            )));
                        }
                        out.lower(format!("{name}: {file}: lines"), ceiling, lines);
                    }
                    None => out.stale(
                        format!(
                            "[crates.{name}.lines] \"{file}\": the file is gone, or within {LONG_FILE} \
                             lines: delete the entry"
                        ),
                        vec![ceiling.line],
                    ),
                }
            }
        }
        for (name, counts) in found {
            let Some(ceilings) = self.crates.get(name) else {
                out.problems.push(Problem::Other(format!(
                    "crate {name} has no ceilings. Add, in its alphabetical place:\n{}",
                    render(name, counts)
                )));
                continue;
            };
            for (file, lines) in &counts.long_files {
                if !ceilings.lines.contains_key(file) {
                    out.problems.push(Problem::Other(format!(
                        "{name}: {file}: {lines} lines, over {LONG_FILE}: split it by responsibility, or list \
                         it in {RATCHET} under [crates.{name}.lines] with the reason in a comment"
                    )));
                }
            }
        }
        out
    }

    /// The ceilings that are higher here than in `old`, and the files newly let over [`LONG_FILE`].
    pub fn raised_since(&self, old: &Self) -> Vec<String> {
        let mut out = Vec::new();
        for (name, ceilings) in &self.crates {
            let Some(old) = old.crates.get(name) else {
                continue;
            };
            for (metric, now) in &ceilings.counts {
                match old.counts.get(metric) {
                    Some(was) if was.value < now.value => out.push(format!(
                        "{name}: {} {} -> {}",
                        metric.key(),
                        was.value,
                        now.value
                    )),
                    _ => {}
                }
            }
            for (file, now) in &ceilings.lines {
                let was = old.lines.get(file).map_or(LONG_FILE, |c| c.value);
                if was < now.value {
                    out.push(format!("{name}: {file}: lines {was} -> {}", now.value));
                }
            }
        }
        out
    }

    fn lines_of(&self, krate: &str) -> Vec<usize> {
        self.tables
            .iter()
            .filter(|(path, ..)| path.get(1).is_some_and(|name| name == krate))
            .flat_map(|(_, header, entries)| std::iter::once(header).chain(entries).copied())
            .collect()
    }

    /// `text`, the file this was read from, with `comparison`'s lower ceilings and without its stale entries.
    pub fn tighten(&self, text: &str, comparison: &Comparison) -> String {
        let mut gone = comparison.delete.clone();
        for (_, header, entries) in &self.tables {
            if !entries.is_empty() && entries.iter().all(|l| gone.contains(l)) {
                gone.push(*header);
            }
        }
        let mut out: Vec<String> = Vec::new();
        for (i, raw) in text.lines().enumerate() {
            let line = i + 1;
            if gone.contains(&line) {
                continue;
            }
            // The blank line before a table that is gone.
            if raw.is_empty() && out.last().is_none_or(|l| l.is_empty()) {
                continue;
            }
            match (
                comparison.lower.iter().find(|l| l.line == line),
                raw.split_once(" = ")
                    .map(|(key, value)| (format!("{key} "), value)),
            ) {
                (Some(lower), Some((key, value))) => {
                    let why = value.find('#').map_or("", |at| &value[at..]);
                    let gap = if why.is_empty() { "" } else { " " };
                    out.push(format!("{key}= {}{gap}{why}", lower.to));
                }
                _ => out.push(raw.to_string()),
            }
        }
        while out.last().is_some_and(String::is_empty) {
            out.pop();
        }
        out.join("\n") + "\n"
    }
}

/// A crate's tables at its present counts.
pub fn render(name: &str, counts: &Counts) -> String {
    let mut out = format!("[crates.{name}]\n");
    for metric in METRICS {
        out += &format!("{} = {}\n", metric.key(), counts.of(*metric));
    }
    if !counts.long_files.is_empty() {
        out += &format!("\n[crates.{name}.lines]\n");
        for (file, lines) in &counts.long_files {
            out += &format!("\"{file}\" = {lines}\n");
        }
    }
    out
}

#[derive(Debug, PartialEq, Eq)]
pub enum Problem {
    Count {
        krate: String,
        metric: Metric,
        count: usize,
        ceiling: usize,
    },
    Other(String),
}

/// A ceiling above its count.
#[derive(Debug, PartialEq, Eq)]
pub struct Lower {
    pub what: String,
    pub from: usize,
    pub to: usize,
    line: usize,
}

#[derive(Debug, Default)]
pub struct Comparison {
    pub problems: Vec<Problem>,
    pub lower: Vec<Lower>,
    /// The lines of stale entries.
    pub delete: Vec<usize>,
}

impl Comparison {
    fn lower(&mut self, what: String, ceiling: Ceiling, count: usize) {
        if count < ceiling.value {
            self.lower.push(Lower {
                what,
                from: ceiling.value,
                to: count,
                line: ceiling.line,
            });
        }
    }

    pub fn stale(&mut self, what: String, lines: Vec<usize>) {
        self.problems.push(Problem::Other(what));
        self.delete.extend(lines);
    }
}
