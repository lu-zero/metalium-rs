//! What one Rust file holds: its hits for each metric, with test-only code told apart, and the files it pulls in.

use super::lexer::{lex, Kind, Lexed};
use super::Metric;

/// What is counted in one file.
#[derive(Debug, Default)]
pub struct Source {
    /// Its lines, without those of test-only items.
    pub lines: usize,
    pub hits: Vec<Hit>,
    pub pulls: Vec<Pull>,
    /// It starts with `#![cfg(test)]`.
    pub test_only: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    pub metric: Metric,
    pub line: usize,
}

/// A file this one brings into the build.
#[derive(Debug, PartialEq, Eq)]
pub struct Pull {
    pub target: Target,
    pub line: usize,
    /// Only a test build sees it.
    pub test: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Target {
    /// `mod name;`, inside the inline modules `within`.
    Module { within: Vec<String>, name: String },
    /// `#[path = "..."] mod name;`
    Path { within: Vec<String>, path: String },
    /// `include!("...")`
    Include(String),
}

/// Read one file. `is_config` files may read the environment.
pub fn scan(src: &str, is_config: bool) -> Result<Source, String> {
    let lexed = lex(src)?;
    let mut scan = Scan {
        test: vec![false; lexed.tokens.len()],
        lx: &lexed,
        out: Source::default(),
    };
    scan.items();
    scan.out.lines = src.lines().count() - scan.test_lines();
    scan.panics();
    scan.unsafes();
    if !is_config {
        scan.env_reads();
    }
    scan.out.hits.sort_by_key(|h| (h.metric, h.line));
    Ok(scan.out)
}

/// What a `cfg` predicate comes to in a build without tests, as far as that settles it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Truth {
    Yes,
    No,
    /// It depends on something other than `test`.
    Open,
}

struct Scan<'a> {
    lx: &'a Lexed<'a>,
    /// For each token, whether only a test build compiles it.
    test: Vec<bool>,
    out: Source,
}

const PANICS: &[&str] = &["panic", "unreachable", "todo", "unimplemented"];
const ENV_READS: &[&str] = &["var", "var_os", "vars", "vars_os"];

impl Scan<'_> {
    fn hit(&mut self, metric: Metric, at: usize) {
        let line = self.lx.tokens.get(at).map_or(0, |t| t.line);
        self.out.hits.push(Hit { metric, line });
    }

    /// The lines that hold test-only items, from each one's first token to its last.
    fn test_lines(&self) -> usize {
        let tokens = self.lx.tokens.iter().map(|t| t.line);
        let mut count = 0;
        // The line of the test-only token before this one, in the same run of them.
        let mut before: Option<usize> = None;
        let mut counted = 0;
        for (line, &test) in tokens.zip(&self.test) {
            if test {
                let from = before.map_or(line, |b| b + 1).max(counted + 1);
                count += (line + 1).saturating_sub(from);
                counted = counted.max(line);
            }
            before = test.then_some(line);
        }
        count
    }

    /// Attributes, test-only ranges, and the files pulled in.
    fn items(&mut self) {
        let lx = self.lx;
        // Each open brace around the current token, with the name of the inline module it opens.
        let mut around: Vec<Option<String>> = Vec::new();
        let mut i = 0;
        while i < lx.tokens.len() {
            if lx.is_punct(i, b'#') && lx.is_punct(i + 1, b'!') && lx.is_open(i + 2, b'[') {
                let close = lx.mates[i + 2];
                if self.is_test_attribute(i + 3, close) {
                    let end = self.enclosing_end(i);
                    self.test[i..end].fill(true);
                    self.out.test_only |= end == lx.tokens.len();
                }
                self.lints(i + 3, close);
                i = close + 1;
                continue;
            }
            if lx.is_punct(i, b'#') && lx.is_open(i + 1, b'[') {
                i = self.attributed(i, &around);
                continue;
            }
            match lx.tokens[i].kind {
                Kind::Open(b'{') => {
                    let module = i >= 2 && lx.ident(i - 2) == "mod";
                    around.push(module.then(|| lx.text(i - 1).to_string()));
                }
                Kind::Close(b'}') => {
                    around.pop();
                }
                _ => self.pull(i, None, &around),
            }
            i += 1;
        }
    }

    /// The attributes from `first` and what they say of the item after them. Returns the item's first token.
    fn attributed(&mut self, first: usize, around: &[Option<String>]) -> usize {
        let lx = self.lx;
        let mut test = false;
        let mut path = None;
        let mut i = first;
        while lx.is_punct(i, b'#') && lx.is_open(i + 1, b'[') {
            let close = lx.mates[i + 1];
            test |= self.is_test_attribute(i + 2, close);
            if lx.ident(i + 2) == "path" && lx.is_punct(i + 3, b'=') {
                path = lx.string(i + 4);
            }
            self.lints(i + 2, close);
            i = close + 1;
        }
        if test {
            let end = self.item_end(i);
            self.test[first..end].fill(true);
        }
        if path.is_some() {
            let mut at = i;
            if lx.ident(at) == "pub" {
                at += 1;
                if lx.is_open(at, b'(') {
                    at = lx.mates[at] + 1;
                }
            }
            if lx.ident(at) == "mod" {
                self.pull(at, path, around);
                return at + 1;
            }
        }
        i
    }

    fn pull(&mut self, i: usize, path: Option<&str>, around: &[Option<String>]) {
        let lx = self.lx;
        let target = match lx.ident(i) {
            "mod" if !lx.ident(i + 1).is_empty() && lx.is_punct(i + 2, b';') => {
                let within = around.iter().flatten().cloned().collect();
                match path {
                    Some(path) => Target::Path {
                        within,
                        path: path.to_string(),
                    },
                    None => Target::Module {
                        within,
                        name: lx.text(i + 1).to_string(),
                    },
                }
            }
            "include" if lx.is_punct(i + 1, b'!') => match lx.string(i + 3) {
                Some(path) => Target::Include(path.to_string()),
                None => return,
            },
            _ => return,
        };
        self.out.pulls.push(Pull {
            target,
            line: lx.tokens[i].line,
            test: self.test[i],
        });
    }

    /// The end of the block, or file, that token `i` is directly in.
    fn enclosing_end(&self, i: usize) -> usize {
        let mut at = i;
        while at < self.lx.tokens.len() {
            match self.lx.tokens[at].kind {
                Kind::Open(_) => at = self.lx.mates[at] + 1,
                Kind::Close(_) => return at,
                _ => at += 1,
            }
        }
        at
    }

    /// One past the last token of the item, statement, field or match arm that starts at `start`.
    ///
    /// Where this cannot know, it ends early: a range too short counts test code, which is seen and asked about; one too
    /// long would hide shipped code.
    fn item_end(&self, start: usize) -> usize {
        let lx = self.lx;
        let mut at = start;
        if lx.ident(at) == "pub" {
            at += 1;
            if lx.is_open(at, b'(') {
                at = lx.mates[at] + 1;
            }
        }
        let ends_at_semicolon = match lx.ident(at) {
            "use" | "static" | "type" | "let" => true,
            "const" => {
                !matches!(lx.ident(at + 1), "fn" | "unsafe" | "async" | "extern")
                    && !lx.is_open(at + 1, b'{')
            }
            "extern" => lx.ident(at + 1) == "crate",
            _ => false,
        };
        // Not a field that has a keyword's name: `union: u32`.
        let is_item = !lx.is_punct(at + 1, b':')
            && matches!(
                lx.ident(at),
                "fn" | "mod"
                    | "struct"
                    | "enum"
                    | "union"
                    | "trait"
                    | "impl"
                    | "const"
                    | "async"
                    | "unsafe"
                    | "extern"
                    | "macro_rules"
            );
        while at < lx.tokens.len() {
            match lx.tokens[at].kind {
                Kind::Punct(b';') => return at + 1,
                Kind::Punct(b',') if !ends_at_semicolon && !is_item => return at + 1,
                Kind::Close(_) => return at,
                Kind::Open(b'{') if !ends_at_semicolon => {
                    let close = lx.mates[at];
                    // `Foo<{ N }>`: a const argument, not the body.
                    let argument =
                        is_item && (lx.is_punct(close + 1, b'>') || lx.is_punct(close + 1, b','));
                    if !argument && lx.ident(close + 1) != "else" {
                        return close + 1;
                    }
                    at = close + 1;
                }
                Kind::Open(_) => at = lx.mates[at] + 1,
                _ => at += 1,
            }
        }
        at
    }

    /// Whether the attribute in `at..end` keeps its item out of every build without tests.
    fn is_test_attribute(&self, at: usize, end: usize) -> bool {
        if self.lx.ident(at) == "cfg" && self.lx.is_open(at + 1, b'(') {
            return self.truth(at + 2, self.lx.mates[at + 1]) == Truth::No;
        }
        // `#[test]`, `#[tokio::test]`, `#[tokio::test(flavor = "..")]`, `#[bench]`.
        let mut last = at;
        while last + 3 < end && self.lx.is_punct(last + 1, b':') && self.lx.is_punct(last + 2, b':')
        {
            last += 3;
        }
        matches!(self.lx.ident(last), "test" | "bench")
            && (last + 1 == end || self.lx.is_open(last + 1, b'('))
    }

    fn truth(&self, at: usize, end: usize) -> Truth {
        let lx = self.lx;
        let group = lx.is_open(at + 1, b'(');
        let parts = || {
            self.split(at + 2, lx.mates[at + 1])
                .into_iter()
                .map(|(a, b)| self.truth(a, b))
        };
        match lx.ident(at) {
            "test" | "false" if at + 1 == end => Truth::No,
            "true" if at + 1 == end => Truth::Yes,
            "not" if group => match self.truth(at + 2, lx.mates[at + 1]) {
                Truth::Yes => Truth::No,
                Truth::No => Truth::Yes,
                Truth::Open => Truth::Open,
            },
            "all" if group && parts().any(|t| t == Truth::No) => Truth::No,
            "all" if group && parts().all(|t| t == Truth::Yes) => Truth::Yes,
            "any" if group && parts().any(|t| t == Truth::Yes) => Truth::Yes,
            "any" if group && parts().all(|t| t == Truth::No) => Truth::No,
            _ => Truth::Open,
        }
    }

    /// The comma-separated parts of `at..end`, empty ones left out.
    fn split(&self, at: usize, end: usize) -> Vec<(usize, usize)> {
        let mut parts = Vec::new();
        let mut from = at;
        let mut i = at;
        while i < end {
            match self.lx.tokens[i].kind {
                Kind::Open(_) => i = self.lx.mates[i],
                Kind::Punct(b',') => {
                    parts.push((from, i));
                    from = i + 1;
                }
                _ => {}
            }
            i += 1;
        }
        parts.push((from, end));
        parts.retain(|(a, b)| a < b);
        parts
    }

    /// Each Clippy lint an attribute in `at..end` allows or expects, also through `cfg_attr`.
    fn lints(&mut self, at: usize, end: usize) {
        let lx = self.lx;
        if !lx.is_open(at + 1, b'(') || at + 1 >= end {
            return;
        }
        let parts = self.split(at + 2, lx.mates[at + 1]);
        match lx.ident(at) {
            "cfg_attr" => {
                for &(a, b) in parts.iter().skip(1) {
                    self.lints(a, b);
                }
            }
            "allow" | "expect" => {
                for (a, b) in parts {
                    // `warnings` is every lint that warns, Clippy's included.
                    if lx.ident(a) == "clippy" && lx.text(b - 1) == "too_many_arguments" {
                        // Test code may do it freely, unlike the other lints.
                        if !self.test[a] {
                            self.hit(Metric::ManyArguments, a);
                        }
                    } else if lx.ident(a) == "clippy" || (lx.ident(a) == "warnings" && a + 1 == b) {
                        self.hit(Metric::ClippyAllows, a);
                    }
                }
            }
            _ => {}
        }
    }

    fn panics(&mut self) {
        let lx = self.lx;
        for i in 0..lx.tokens.len() {
            if self.test[i] || lx.tokens[i].kind != Kind::Ident {
                continue;
            }
            let method = i > 0 && lx.is_punct(i - 1, b'.');
            // `.map(Option::unwrap)`, `Result::expect(x, "..")`
            let path = lx.after_path_separator(i);
            let arguments = lx.is_open(i + 1, b'(').then(|| self.arguments(i + 1));
            let metric = match lx.text(i) {
                "unwrap" | "unwrap_err" if path || (method && arguments == Some(0)) => {
                    Metric::Unwraps
                }
                // A method of the same name on another type takes another number of arguments.
                "expect" | "expect_err" if path || (method && arguments == Some(1)) => {
                    Metric::Expects
                }
                "panic_any" if arguments.is_some() => Metric::Panics,
                name if PANICS.contains(&name)
                    && lx.is_punct(i + 1, b'!')
                    && matches!(lx.kind(i + 2), Some(Kind::Open(_))) =>
                {
                    Metric::Panics
                }
                _ => continue,
            };
            self.hit(metric, i);
        }
    }

    /// How many arguments the call whose `(` is at `open` passes.
    fn arguments(&self, open: usize) -> usize {
        let lx = self.lx;
        let close = lx.mates[open];
        let mut count = 0;
        let mut pending = false;
        let mut generics = 0usize;
        let mut i = open + 1;
        while i < close {
            match lx.tokens[i].kind {
                // `f::<A, B>()`: the commas of a turbofish separate no arguments.
                Kind::Punct(b'<') if generics > 0 || lx.after_path_separator(i) => generics += 1,
                Kind::Punct(b'>') if generics > 0 && !lx.is_punct(i - 1, b'-') => generics -= 1,
                Kind::Punct(b',') if generics == 0 => {
                    count += 1;
                    pending = false;
                    i += 1;
                    continue;
                }
                Kind::Open(_) => i = lx.mates[i],
                _ => {}
            }
            pending = true;
            i += 1;
        }
        count + usize::from(pending)
    }

    /// Calls and mentions of `std::env::var` and its siblings, by path or through an import.
    fn env_reads(&mut self) {
        let lx = self.lx;
        let mut modules = vec!["env".to_string()];
        let mut functions: Vec<String> = Vec::new();
        let mut in_use = vec![false; lx.tokens.len()];
        let mut i = 0;
        while i < lx.tokens.len() {
            // Not `impl Trait + use<'a>`.
            if lx.ident(i) != "use" || lx.is_punct(i + 1, b'<') {
                i += 1;
                continue;
            }
            let mut end = i;
            while end < lx.tokens.len() && !lx.is_punct(end, b';') {
                end = lx.mates[end].max(end) + 1;
            }
            let public =
                i > 0 && (lx.ident(i - 1) == "pub" || lx.kind(i - 1) == Some(Kind::Close(b')')));
            for import in self.imports(i + 1, end) {
                let path: Vec<&str> = import.path.iter().map(String::as_str).collect();
                match path[..] {
                    ["std", "env"] => modules.push(import.name),
                    ["std", "env", "*"] => {
                        functions.extend(ENV_READS.iter().map(|s| (*s).to_string()));
                    }
                    ["std", "env", f] if ENV_READS.contains(&f) => {
                        // Exported again, its calls elsewhere no longer show where they read.
                        if public && !self.test[i] {
                            self.hit(Metric::EnvReads, i);
                        }
                        functions.push(import.name);
                    }
                    _ => {}
                }
            }
            let end = end.min(lx.tokens.len());
            in_use[i..end].fill(true);
            i = end;
        }
        for (i, in_use) in in_use.into_iter().enumerate() {
            let name = lx.ident(i);
            if name.is_empty() || in_use || self.test[i] {
                continue;
            }
            let by_path = ENV_READS.contains(&name)
                && lx.after_path_separator(i)
                && i >= 3
                && modules.iter().any(|m| m == lx.ident(i - 3));
            let by_import = lx.is_open(i + 1, b'(')
                && functions.iter().any(|f| f == name)
                && !lx.after_path_separator(i)
                && !(i > 0 && (lx.is_punct(i - 1, b'.') || lx.ident(i - 1) == "fn"));
            if by_path || by_import {
                self.hit(Metric::EnvReads, i);
            }
        }
    }

    /// The leaves of the `use` tree in `at..end`.
    fn imports(&self, at: usize, end: usize) -> Vec<Import> {
        let lx = self.lx;
        let mut leaves = Vec::new();
        let mut pending = vec![(Vec::<String>::new(), at, end)];
        while let Some((mut path, at, end)) = pending.pop() {
            let mut name = None;
            let mut i = at;
            while i < end {
                match lx.tokens[i].kind {
                    Kind::Open(b'{') => {
                        for (a, b) in self.split(i + 1, lx.mates[i]) {
                            pending.push((path.clone(), a, b));
                        }
                        path.clear();
                        break;
                    }
                    Kind::Ident if lx.text(i) == "as" => {
                        name = Some(lx.text(i + 1).to_string());
                        break;
                    }
                    Kind::Ident if lx.text(i) != "self" => path.push(lx.text(i).to_string()),
                    Kind::Punct(b'*') => path.push("*".to_string()),
                    _ => {}
                }
                i += 1;
            }
            if let Some(last) = path.last() {
                let name = name.unwrap_or_else(|| last.clone());
                leaves.push(Import { path, name });
            }
        }
        leaves
    }

    /// `unsafe` blocks and `unsafe impl`s without a `// SAFETY:` comment.
    fn unsafes(&mut self) {
        let lx = self.lx;
        let mut lines = None;
        for i in 0..lx.tokens.len() {
            if lx.ident(i) != "unsafe" || !(lx.is_open(i + 1, b'{') || lx.ident(i + 1) == "impl") {
                continue;
            }
            let lines = lines.get_or_insert_with(|| Lines::new(lx));
            let statement = self.statement_start(i);
            if !lines.safety_above(lx, lx.tokens[i].line)
                && !lines.safety_above(lx, lx.tokens[statement].line)
            {
                self.hit(Metric::UndocumentedUnsafe, i);
            }
        }
    }

    /// The first token of the statement, item, field or match arm body that token `i` is in.
    fn statement_start(&self, i: usize) -> usize {
        let lx = self.lx;
        let mut at = i;
        while at > 0 {
            match lx.tokens[at - 1].kind {
                Kind::Close(b'}') | Kind::Open(b'{') | Kind::Punct(b';') => break,
                Kind::Punct(b'>') if at >= 2 && lx.is_punct(at - 2, b'=') => break,
                Kind::Close(_) => at = lx.mates[at - 1],
                _ => at -= 1,
            }
        }
        at
    }
}

struct Import {
    path: Vec<String>,
    name: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Line {
    /// Blank, or one whole attribute: a comment above it still applies below it.
    Transparent,
    Code,
    /// Nothing but this comment, or the last line of it.
    Comment(usize),
}

/// What each line of a file holds, for finding the comment above one. Index 0 is unused.
struct Lines(Vec<Line>);

impl Lines {
    fn new(lx: &Lexed) -> Self {
        let mut lines = vec![Line::Transparent; lx.src.lines().count() + 2];
        for (i, c) in lx.comments.iter().enumerate() {
            lines[c.line..c.last_line].fill(Line::Code);
            lines[c.last_line] = Line::Comment(i);
        }
        for t in &lx.tokens {
            let last = t.line + lx.src[t.start..t.end].matches('\n').count();
            lines[t.line..=last].fill(Line::Code);
        }
        for (i, text) in lx.src.lines().enumerate() {
            let text = text.trim();
            if text.starts_with('#') && text.ends_with(']') {
                lines[i + 1] = Line::Transparent;
            }
        }
        Self(lines)
    }

    /// Whether the comment right above `line` says `SAFETY:` and then something.
    fn safety_above(&self, lx: &Lexed, line: usize) -> bool {
        let mut said = false;
        let mut in_comment = false;
        for &above in self.0[..line].iter().skip(1).rev() {
            let c = match above {
                Line::Transparent => continue,
                Line::Comment(i) => lx.comments[i],
                Line::Code => return false,
            };
            if c.block && in_comment {
                return false;
            }
            let text = &lx.src[c.start..c.end];
            let found = text.to_ascii_uppercase().find("SAFETY:");
            let after = found.map_or(text, |at| &text[at + "SAFETY:".len()..]);
            said |= after.contains(char::is_alphanumeric);
            if found.is_some() {
                return said;
            }
            if c.block {
                return false;
            }
            in_comment = true;
        }
        false
    }
}
