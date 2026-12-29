//! Dead references in the tracked Markdown: relative links, their anchors, and file names in backticks.
//!
//! Fenced code blocks are not read: they hold commands and output, not references.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::modules::join;

/// What a name in backticks ends in to be taken for a file of this repository.
const EXTENSIONS: &[&str] = &[".rs", ".toml", ".md", ".py", ".in"];

/// Trees that are not in the repository: pinned inputs and build output.
const OUTSIDE: &[&str] = &["vendor", "target"];

/// Plans may name a file before it exists, if they say that it is new.
const PLANS: &str = "docs/plans/";

/// The repository's files, by path and by name.
pub struct Files {
    paths: BTreeSet<String>,
    folders: BTreeSet<String>,
    by_name: HashMap<String, Vec<String>>,
}

impl Files {
    pub fn new(paths: impl IntoIterator<Item = String>) -> Self {
        let paths: BTreeSet<String> = paths.into_iter().collect();
        let mut folders = BTreeSet::from([String::new()]);
        let mut by_name: HashMap<String, Vec<String>> = HashMap::new();
        for path in &paths {
            let mut rest = path.as_str();
            by_name
                .entry(name_of(path).to_string())
                .or_default()
                .push(path.clone());
            while let Some((folder, _)) = rest.rsplit_once('/') {
                folders.insert(folder.to_string());
                rest = folder;
            }
        }
        Self {
            paths,
            folders,
            by_name,
        }
    }

    pub fn contains(&self, path: &str) -> bool {
        self.paths.contains(path)
    }

    /// Whether some file's path ends in `pattern`, whole components only. A `*` stands for any part of one.
    pub fn any_ends_in(&self, pattern: &str) -> bool {
        let name = name_of(pattern);
        if name.contains('*') {
            return self.paths.iter().any(|p| ends_in(p, pattern));
        }
        self.by_name
            .get(name)
            .is_some_and(|paths| paths.iter().any(|p| ends_in(p, pattern)))
    }

    /// The file most likely meant by `path`: one of the same name, or the folder a file was split into.
    fn nearest(&self, path: &str) -> Option<&str> {
        let shared = |p: &str| {
            let wanted: BTreeSet<&str> = path.split('/').collect();
            p.split('/').filter(|part| wanted.contains(part)).count()
        };
        let best = |paths: &[String]| -> Option<&str> {
            let most = paths.iter().map(|p| shared(p)).max()?;
            let found = paths.iter().find(|p| shared(p) == most)?;
            self.paths.get(found).map(String::as_str)
        };
        if let Some(paths) = self.by_name.get(name_of(path)) {
            // Every crate has files of these names: without a folder in common one says nothing.
            let common = [
                "mod.rs",
                "lib.rs",
                "main.rs",
                "tests.rs",
                "README.md",
                "Cargo.toml",
            ];
            return best(paths).filter(|p| !common.contains(&name_of(path)) || shared(p) > 1);
        }
        let split = format!("{}/mod.rs", name_of(path).strip_suffix(".rs")?);
        let modules: Vec<String> = self
            .by_name
            .get("mod.rs")?
            .iter()
            .filter(|p| ends_in(p, &split))
            .cloned()
            .collect();
        best(&modules)
    }
}

fn name_of(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

fn folder_of(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(folder, _)| folder)
}

fn ends_in(path: &str, pattern: &str) -> bool {
    let mut parts = path.rsplit('/');
    pattern
        .rsplit('/')
        .all(|want| parts.next().is_some_and(|part| fits(part, want)))
}

/// Whether `pattern`, in which `*` stands for any text, fits all of `text`.
fn fits(text: &str, pattern: &str) -> bool {
    let Some((head, tail)) = pattern.split_once('*') else {
        return text == pattern;
    };
    let Some(rest) = text.strip_prefix(head) else {
        return false;
    };
    (0..=rest.len())
        .filter(|&i| rest.is_char_boundary(i))
        .any(|i| fits(&rest[i..], tail))
}

/// One reference that leads nowhere.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dead {
    pub doc: String,
    pub line: usize,
    pub what: String,
}

/// A name in backticks that is no file of this repository: a page of the specification, a file of another project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct External {
    /// The end of the path as documents write it, or, with a `/` at its end, its start.
    pub name: String,
    /// Where the file is.
    pub place: String,
}

impl External {
    fn covers(&self, path: &str) -> bool {
        if self.name.ends_with('/') {
            path.starts_with(&self.name)
        } else {
            ends_in(path, &self.name)
        }
    }
}

/// What the documents refer to.
#[derive(Default)]
pub struct Report {
    pub dead: Vec<Dead>,
    /// The external names that some document uses.
    pub external: BTreeSet<String>,
    /// Where a plan gives files as new that all exist.
    pub done: Vec<Dead>,
    pub links: usize,
    pub paths: usize,
}

/// Check every document in `docs`, by its path from the root. `links_only` names those whose file names are history.
pub fn check(
    docs: &BTreeMap<String, String>,
    files: &Files,
    external: &[External],
    links_only: &[&str],
) -> Report {
    let parsed: BTreeMap<&str, Vec<Block>> = docs
        .iter()
        .map(|(path, text)| (path.as_str(), blocks(text)))
        .collect();
    let anchors: BTreeMap<&str, BTreeSet<String>> = parsed
        .iter()
        .map(|(path, blocks)| (*path, anchors(blocks)))
        .collect();
    let mut report = Report::default();
    for (&doc, blocks) in &parsed {
        let plan = doc.starts_with(PLANS);
        let mut names = Vec::new();
        for block in blocks {
            let spans = code_spans(&block.text);
            let links = links(&block.text, &spans);
            let at = |at: usize, what: String| Dead {
                doc: doc.to_string(),
                line: block.line_of(at),
                what,
            };
            for link in links.iter().filter(|l| !l.is_external()) {
                report.links += 1;
                if let Err(what) = check_link(doc, &link.target, files, &anchors) {
                    report.dead.push(at(link.at, what));
                }
            }
            for span in &spans {
                // The name of a file elsewhere, linked to where it is.
                let elsewhere = links
                    .iter()
                    .any(|l| l.is_external() && l.text.contains(&span.start));
                if elsewhere || links_only.contains(&doc) {
                    continue;
                }
                let new = plan && is_given_as_new(&block.text, span);
                let named = named_files(&block.text[span.inner.clone()]);
                let mut given = named.iter().filter(|n| new || (plan && n.new)).peekable();
                let any = given.peek().is_some();
                if any && given.all(|n| n.path.contains('/') && resolves(doc, &n.path, files)) {
                    let code = &block.text[span.start..span.end];
                    report.done.push(at(span.start, code.to_string()));
                }
                for name in named {
                    let is_new = new || (plan && name.new);
                    names.push((name.path, is_new, at(span.start, String::new())));
                }
            }
        }
        let new: BTreeSet<&str> = names
            .iter()
            .filter(|(_, new, _)| *new)
            .map(|(path, ..)| path.as_str())
            .collect();
        report.paths += names.len();
        for (path, _, at) in &names {
            if resolves(doc, path, files) {
                continue;
            }
            if let Some(e) = external.iter().find(|e| e.covers(path)) {
                report.external.insert(e.name.clone());
            } else if !new.iter().any(|n| ends_in(n, path) || ends_in(path, n)) {
                let hint = files
                    .nearest(path)
                    .map_or(String::new(), |p| format!("; nearest: {p}"));
                report.dead.push(Dead {
                    what: format!("`{path}` matches no file{hint}"),
                    ..at.clone()
                });
            }
        }
    }
    report
}

/// Whether a plan says that the file in `span` does not exist yet: `` `old.rs` → `new.rs` ``, `` NEW `new.rs` `` or
/// `` `new.rs` (new) ``.
fn is_given_as_new(text: &str, span: &Span) -> bool {
    let before = text[..span.start].trim_end();
    let after = text[span.end..].trim_start();
    before.ends_with('→')
        || before.ends_with("->")
        || before
            .rsplit(|c: char| !c.is_alphanumeric())
            .next()
            .is_some_and(|word| word == "NEW")
        || after.starts_with("(new")
}

fn check_link(
    doc: &str,
    target: &str,
    files: &Files,
    anchors: &BTreeMap<&str, BTreeSet<String>>,
) -> Result<(), String> {
    let (path, anchor) = match target.split_once('#') {
        Some((path, anchor)) => (path, Some(anchor)),
        None => (target, None),
    };
    let path = path.split('?').next().unwrap_or(path).replace("%20", " ");
    let file = match path.strip_prefix('/') {
        Some(from_root) => join("", from_root),
        None if path.is_empty() => doc.to_string(),
        None => join(folder_of(doc), &path),
    };
    if OUTSIDE.contains(&file.split('/').next().unwrap_or_default()) {
        return Ok(());
    }
    if !files.contains(&file) && !files.folders.contains(&file) {
        let hint = files
            .nearest(&file)
            .map_or(String::new(), |p| format!("; nearest: {p}"));
        return Err(format!("link to `{target}`: no file {file}{hint}"));
    }
    match (anchor, anchors.get(file.as_str())) {
        (Some(anchor), Some(known)) if !known.contains(anchor) => Err(format!(
            "link to `{target}`: no heading `#{anchor}` in {file}"
        )),
        _ => Ok(()),
    }
}

/// Whether `path`, as `doc` writes it, is a file: beside the document, from the root, from the document's crate, or the
/// end of any file's path.
fn resolves(doc: &str, path: &str, files: &Files) -> bool {
    let path = path.strip_prefix("./").unwrap_or(path);
    if path.split('/').any(|part| part == "..") {
        let path = join(folder_of(doc), path);
        return if path.contains('*') {
            files
                .paths
                .iter()
                .any(|p| p.split('/').count() == path.split('/').count() && ends_in(p, &path))
        } else {
            files.contains(&path)
        };
    }
    // The end of a path covers the other three: a file beside the document or in its crate is a tracked file too.
    files.any_ends_in(path)
}

struct Name {
    path: String,
    /// Written with `(new)` after it.
    new: bool,
}

/// The files a code span names, `{a,b}` written out.
fn named_files(code: &str) -> Vec<Name> {
    let mut words = vec![String::new()];
    let mut depth = 0usize;
    for c in code.chars() {
        match c {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        // A quoted path is an argument in a line of code, so its quotes stay and rule it out below.
        // A space after a comma in braces is still one word.
        if depth == 0 && (c.is_whitespace() || "=()|;".contains(c) || c == ',') {
            words.push(String::new());
        } else if !c.is_whitespace() {
            if let Some(word) = words.last_mut() {
                word.push(c);
            }
        }
    }
    let mut out = Vec::new();
    for word in words {
        for path in expand(&word) {
            // `lib.rs:12`, `lib.rs:12-20`, `lib.rs::name`, `lib.rs#L12`; a URL is cut down to its scheme.
            let (path, new) = match path.strip_suffix("(new)") {
                Some(path) => (path, true),
                None => (path.as_str(), false),
            };
            let path = path.split([':', '#']).next().unwrap_or_default();
            let path = placeholders(path.trim_end_matches('.'));
            let named = EXTENSIONS.iter().any(|e| {
                path.strip_suffix(e)
                    .is_some_and(|stem| stem.contains(|c: char| c.is_alphanumeric()))
            });
            let plain = path
                .chars()
                .all(|c| c.is_alphanumeric() || "_-./*".contains(c));
            let first = path.split('/').next().unwrap_or_default();
            if named && plain && !first.is_empty() && !OUTSIDE.contains(&first) {
                out.push(Name { path, new });
            }
        }
    }
    out
}

/// `a/{b,c}.rs` as `a/b.rs` and `a/c.rs`.
fn expand(word: &str) -> Vec<String> {
    let Some(open) = word.find('{') else {
        return vec![word.to_string()];
    };
    let mut depth = 0;
    let mut cuts = vec![open];
    for (i, b) in word.bytes().enumerate().skip(open) {
        match b {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            b',' if depth == 1 => cuts.push(i),
            _ => {}
        }
        if depth == 0 {
            cuts.push(i);
            break;
        }
    }
    if depth != 0 {
        return Vec::new();
    }
    let close = cuts[cuts.len() - 1];
    cuts.windows(2)
        .flat_map(|cut| {
            let part = &word[cut[0] + 1..cut[1]];
            expand(&format!("{}{part}{}", &word[..open], &word[close + 1..]))
        })
        .collect()
}

/// What stands for any text, as a `*`: `crates/<name>/README.md` is `crates/*/README.md`.
fn placeholders(path: &str) -> String {
    let mut out = String::new();
    let mut rest = path;
    while let Some((head, tail)) = rest.split_once('<') {
        let Some((_, tail)) = tail.split_once('>') else {
            break;
        };
        out.push_str(head);
        out.push('*');
        rest = tail;
    }
    out.push_str(rest);
    // `stepNNN_*.rs`
    out.replace("NNN", "*")
}

/// A run of lines that Markdown reads as one: a paragraph, a list item, a table row or a heading.
struct Block {
    text: String,
    line: usize,
    /// The heading's text, if it is one.
    heading: Option<String>,
}

impl Block {
    fn line_of(&self, at: usize) -> usize {
        self.line + self.text[..at].matches('\n').count()
    }
}

fn blocks(text: &str) -> Vec<Block> {
    let mut out: Vec<Block> = Vec::new();
    let mut fence: Option<(char, usize)> = None;
    let mut open = false;
    for (i, raw) in text.lines().enumerate() {
        let line = raw.trim_start_matches([' ', '\t', '>']);
        let mark = line.chars().next().unwrap_or(' ');
        let run = line.chars().take_while(|c| *c == mark).count();
        if let Some((c, n)) = fence {
            if mark == c && run >= n && line.trim_end().chars().all(|x| x == c) {
                fence = None;
            }
            continue;
        }
        if (mark == '`' || mark == '~') && run >= 3 && !line[run..].contains('`') {
            fence = Some((mark, run));
            open = false;
            continue;
        }
        if line.trim().is_empty() {
            open = false;
            continue;
        }
        let is_heading = mark == '#' && run <= 6 && line[run..].starts_with([' ', '\t']);
        if is_heading {
            out.push(Block {
                text: raw.to_string(),
                line: i + 1,
                heading: Some(line[run..].trim().trim_end_matches('#').trim().to_string()),
            });
            open = false;
            continue;
        }
        let underline = open
            && (mark == '=' || mark == '-')
            && line.trim_end().chars().all(|c| c == mark)
            && raw.trim_start().len() == line.len();
        if underline {
            if let Some(block) = out.last_mut() {
                block.heading = Some(block.text.trim().to_string());
            }
            open = false;
            continue;
        }
        let digits = line.chars().take_while(char::is_ascii_digit).count();
        let starts_own = mark == '|'
            || line.starts_with("- ")
            || line.starts_with("* ")
            || line.starts_with("+ ")
            || (digits > 0 && line[digits..].starts_with(". "));
        match out.last_mut() {
            Some(block) if open && !starts_own => {
                block.text.push('\n');
                block.text.push_str(raw);
            }
            _ => out.push(Block {
                text: raw.to_string(),
                line: i + 1,
                heading: None,
            }),
        }
        open = true;
    }
    out
}

struct Span {
    start: usize,
    end: usize,
    inner: std::ops::Range<usize>,
}

fn code_spans(text: &str) -> Vec<Span> {
    let bytes = text.as_bytes();
    let run = |at: usize| bytes[at..].iter().take_while(|&&b| b == b'`').count();
    let mut spans = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        match bytes[at] {
            b'\\' => at += 2,
            b'`' => {
                let n = run(at);
                let mut close = at + n;
                while close < bytes.len() && !(bytes[close] == b'`' && run(close) == n) {
                    close += run(close).max(1);
                }
                if close < bytes.len() {
                    spans.push(Span {
                        start: at,
                        end: close + n,
                        inner: at + n..close,
                    });
                    at = close + n;
                } else {
                    at += n;
                }
            }
            _ => at += 1,
        }
    }
    spans
}

struct Link {
    /// Where to report it.
    at: usize,
    /// The text between the brackets.
    text: std::ops::Range<usize>,
    target: String,
}

impl Link {
    /// Another site, or a mail address.
    fn is_external(&self) -> bool {
        self.target.starts_with("//")
            || self.target.split_once(':').is_some_and(|(scheme, _)| {
                scheme.len() > 1
                    && scheme
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'+')
            })
    }
}

/// The links of a block: `[text](target)`, `[id]: target` and `href="target"`, none of them in `code`.
fn links(text: &str, code: &[Span]) -> Vec<Link> {
    let mut masked = text.as_bytes().to_vec();
    for span in code {
        masked[span.start..span.end].fill(b'.');
    }
    let mut out = Vec::new();
    let mut open: Vec<usize> = Vec::new();
    let mut at = 0;
    while at < masked.len() {
        match masked[at] {
            b'\\' => at += 1,
            b'[' => open.push(at),
            b']' => {
                let from = open.pop();
                let next = masked.get(at + 1);
                let starts_line = from.is_some_and(|f| {
                    masked[..f]
                        .iter()
                        .rev()
                        .take_while(|&&b| b != b'\n')
                        .all(|&b| b == b' ')
                });
                let target = match (from, next) {
                    (Some(_), Some(b'(')) => inline_target(text, at + 2),
                    (Some(_), Some(b':')) if starts_line => text[at + 2..]
                        .split_whitespace()
                        .next()
                        .map(|t| t.trim_start_matches('<').trim_end_matches('>').to_string()),
                    _ => None,
                };
                if let (Some(from), Some(target)) = (from, target) {
                    let is_footnote = masked[from + 1] == b'^';
                    if !target.is_empty() && !is_footnote {
                        out.push(Link {
                            at: from,
                            text: from + 1..at,
                            target,
                        });
                    }
                }
            }
            b'h' if masked[at..].starts_with(b"href=\"") => {
                let from = at + "href=\"".len();
                if let Some(len) = text[from..].find('"') {
                    out.push(Link {
                        at,
                        text: at..at,
                        target: text[from..from + len].to_string(),
                    });
                }
            }
            _ => {}
        }
        at += 1;
    }
    out
}

/// The target of an inline link whose `(` is just before `at`.
fn inline_target(text: &str, at: usize) -> Option<String> {
    let rest = text.get(at..)?.trim_start();
    if let Some(angled) = rest.strip_prefix('<') {
        return angled.split_once('>').map(|(target, _)| target.to_string());
    }
    let mut depth = 0;
    let end = rest.char_indices().find(|&(_, c)| {
        depth += i32::from(c == '(') - i32::from(c == ')');
        depth < 0 || c.is_whitespace()
    });
    end.map(|(end, _)| rest[..end].to_string())
}

/// The anchors GitHub gives a document's headings, and those it sets itself with `id=` or `name=`.
fn anchors(blocks: &[Block]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut uses: HashMap<String, usize> = HashMap::new();
    for block in blocks {
        for mark in ["id=\"", "name=\""] {
            for (at, _) in block.text.match_indices(mark) {
                if let Some((id, _)) = block.text[at + mark.len()..].split_once('"') {
                    out.insert(id.to_lowercase());
                }
            }
        }
        if let Some(heading) = &block.heading {
            let slug = slug(heading);
            let n = uses.entry(slug.clone()).or_insert(0);
            out.insert(if *n == 0 { slug } else { format!("{slug}-{n}") });
            *n += 1;
        }
    }
    out
}

/// GitHub's anchor for a heading: its rendered text in lower case, spaces as hyphens, other punctuation left out.
fn slug(heading: &str) -> String {
    let code = code_spans(heading);
    let links = links(heading, &code);
    let in_code = |i: usize| code.iter().any(|s| s.inner.contains(&i));
    let mut out = String::new();
    let mut skip_to = 0;
    for (i, c) in heading.char_indices() {
        if i < skip_to {
            continue;
        }
        // From the `]` of a link to the end of its target.
        if links.iter().any(|l| l.text.end == i) {
            let close = heading[i..].find(')').map_or(i, |n| i + n + 1);
            skip_to = close;
            continue;
        }
        if c == '<' && !in_code(i) {
            if let Some(n) = heading[i..].find('>') {
                skip_to = i + n + 1;
                continue;
            }
        }
        if c == '_' && !in_code(i) {
            // An emphasis mark is at the edge of a word, an underscore in a name is not.
            let before = heading[..i].chars().next_back();
            let after = heading[i + 1..].chars().next();
            let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
            if !(word(before) && word(after)) {
                continue;
            }
        }
        if c == ' ' {
            out.push('-');
        } else if c.is_alphanumeric() || c == '-' || c == '_' {
            out.extend(c.to_lowercase());
        }
    }
    out
}
