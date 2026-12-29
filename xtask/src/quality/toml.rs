//! The part of TOML the ratchet reads: tables and `key = value` pairs, each with its line. Values stay text.

/// One `key = value`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// The table's path followed by the key's own: `[a.b]` with `c.d = 1` is `a`, `b`, `c`, `d`.
    pub path: Vec<String>,
    /// The value without its comment. One over several lines is joined with spaces.
    pub value: String,
    /// The 1-based line of the key.
    pub line: usize,
    /// The comment after a value of one line, without its `#`.
    pub comment: String,
}

impl Entry {
    pub fn path(&self) -> Vec<&str> {
        self.path.iter().map(String::as_str).collect()
    }

    /// The value of a plain string.
    pub fn string(&self) -> Option<&str> {
        let inner = self.value.strip_prefix('"')?.strip_suffix('"')?;
        (!inner.contains(['"', '\\'])).then_some(inner)
    }

    /// The plain strings of an array.
    pub fn strings(&self) -> Vec<&str> {
        self.value.split('"').skip(1).step_by(2).collect()
    }
}

/// A `[table]` header: its path and line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    pub path: Vec<String>,
    pub line: usize,
}

impl Table {
    pub fn path(&self) -> Vec<&str> {
        self.path.iter().map(String::as_str).collect()
    }
}

#[derive(Debug, Default)]
pub struct Document {
    pub tables: Vec<Table>,
    pub entries: Vec<Entry>,
}

pub fn parse(text: &str) -> Result<Document, String> {
    let mut doc = Document::default();
    let mut table: Vec<String> = Vec::new();
    let mut lines = text.lines().enumerate();
    while let Some((i, raw)) = lines.next() {
        let line = i + 1;
        let content = uncommented(raw).trim();
        if content.is_empty() {
            continue;
        }
        if content.starts_with('[') {
            let inner = content.trim_start_matches('[').trim_end_matches(']');
            table = keys(inner).ok_or_else(|| format!("line {line}: not a table: {content}"))?;
            doc.tables.push(Table {
                path: table.clone(),
                line,
            });
            continue;
        }
        let (key, value) = assignment(content)
            .and_then(|(k, v)| Some((keys(k)?, v)))
            .ok_or_else(|| format!("line {line}: not `key = value`: {content}"))?;
        let comment = raw[uncommented(raw).len()..].trim_start_matches('#').trim();
        let mut value = value.trim().to_string();
        while depth(&value) > 0 {
            let Some((_, more)) = lines.next() else {
                return Err(format!("line {line}: this value is never closed"));
            };
            value.push(' ');
            value.push_str(uncommented(more).trim());
        }
        let path = table.iter().cloned().chain(key).collect();
        doc.entries.push(Entry {
            path,
            value,
            line,
            comment: comment.to_string(),
        });
    }
    Ok(doc)
}

/// Each byte with whether it is outside every string, quotes themselves being inside.
fn outside_strings(text: &str) -> impl Iterator<Item = (usize, u8)> + '_ {
    let mut quote = None;
    let mut escaped = false;
    text.bytes().enumerate().filter(move |&(_, b)| match quote {
        Some(q) => {
            if escaped {
                escaped = false;
            } else if b == b'\\' && q == b'"' {
                escaped = true;
            } else if b == q {
                quote = None;
            }
            false
        }
        None if b == b'"' || b == b'\'' => {
            quote = Some(b);
            false
        }
        None => true,
    })
}

fn uncommented(line: &str) -> &str {
    match outside_strings(line).find(|&(_, b)| b == b'#') {
        Some((at, _)) => &line[..at],
        None => line,
    }
}

fn assignment(line: &str) -> Option<(&str, &str)> {
    let (at, _) = outside_strings(line).find(|&(_, b)| b == b'=')?;
    Some((&line[..at], &line[at + 1..]))
}

fn depth(value: &str) -> i32 {
    outside_strings(value)
        .map(|(_, b)| match b {
            b'[' | b'{' => 1,
            b']' | b'}' => -1,
            _ => 0,
        })
        .sum()
}

/// A dotted key's parts, without their quotes.
fn keys(text: &str) -> Option<Vec<String>> {
    let mut cuts: Vec<usize> = outside_strings(text)
        .filter(|&(_, b)| b == b'.')
        .map(|(at, _)| at)
        .collect();
    cuts.push(text.len());
    let mut from = 0;
    let mut parts = Vec::new();
    for cut in cuts {
        let part = text[from..cut].trim().trim_matches(['"', '\'']);
        if part.is_empty() {
            return None;
        }
        parts.push(part.to_string());
        from = cut + 1;
    }
    Some(parts)
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn tables_dotted_and_quoted_keys_become_paths() {
        let doc = parse(
            "top = 1 # one\n[a.\"b.c\"]\nd.e = \"x # y\"\n\n[target.'cfg(unix)'.dependencies]\nlibc = { version = \"1\" }\n",
        )
        .unwrap();
        let paths: Vec<Vec<&str>> = doc.entries.iter().map(|e| e.path()).collect();
        assert_eq!(paths[0], ["top"]);
        assert_eq!(paths[1], ["a", "b.c", "d", "e"]);
        assert_eq!(paths[2], ["target", "cfg(unix)", "dependencies", "libc"]);
        assert_eq!(doc.entries[1].string(), Some("x # y"));
        assert_eq!(doc.entries[1].line, 3);
        assert_eq!(
            (&*doc.entries[0].comment, &*doc.entries[1].comment),
            ("one", "")
        );
        assert_eq!(doc.tables[0].line, 2);
    }

    #[test]
    fn an_array_may_span_lines_and_hold_comments() {
        let doc = parse("members = [\n  \"a\", # \"no\"\n  \"b]\",\n]\nx = 1\n").unwrap();
        assert_eq!(doc.entries[0].strings(), ["a", "b]"]);
        assert_eq!(doc.entries[1].line, 5);
        assert!(parse("a = [\n1,\n").is_err());
        assert!(parse("just words\n").is_err());
    }
}
