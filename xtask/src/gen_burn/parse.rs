//! Burn's op traits read from their source: each method's name, arguments and return type.

/// One method of an op trait.
#[derive(Debug, Clone)]
pub struct Method {
    pub name: String,
    /// The trait gives it a body.
    pub defaulted: bool,
    /// `(pattern, type)`, with the type as written.
    pub args: Vec<(String, String)>,
    /// `None` for `()`.
    pub ret: Option<String>,
}

/// Which comment/token a byte of the trait source is being read inside.
/// String contents are deliberately dropped — only the quotes are kept — so
/// braces in a default body cannot confuse `matching_body`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LexState {
    Normal,
    LineComment,
    BlockComment,
    String,
}

pub(super) fn strip_comments(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let b = s.as_bytes();
    let mut i = 0;
    let mut state = LexState::Normal;
    while i < b.len() {
        match state {
            LexState::Normal => {
                if b[i] == b'/' && b.get(i + 1) == Some(&b'/') {
                    state = LexState::LineComment;
                } else if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
                    i += 2;
                    state = LexState::BlockComment;
                } else if b[i] == b'"' {
                    out.push('"');
                    i += 1;
                    state = LexState::String;
                } else if b[i] == b'\'' && b.get(i + 2) == Some(&b'\'') {
                    // A char literal such as '{'.
                    out.push_str("' '");
                    i += 3;
                } else {
                    out.push(b[i] as char);
                    i += 1;
                }
            }
            LexState::LineComment => {
                if b[i] == b'\n' {
                    state = LexState::Normal;
                } else {
                    i += 1;
                }
            }
            LexState::BlockComment => {
                if i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                    i += 1;
                } else {
                    i += 2;
                    state = LexState::Normal;
                }
            }
            LexState::String => {
                if b[i] == b'"' {
                    out.push('"');
                    i += 1;
                    state = LexState::Normal;
                } else {
                    // An escaped quote is part of the dropped contents.
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
            }
        }
    }
    // The original scanner closes a string it opened, even at EOF.
    if state == LexState::String {
        out.push('"');
    }
    out
}

/// Every method of `pub trait {name}` in `source`, in order.
pub fn parse_trait(source: &str, name: &str) -> Result<Vec<Method>, String> {
    let s = strip_comments(source);
    let head = format!("pub trait {name}<B: Backend>");
    let start = s.find(&head).ok_or_else(|| format!("`{head}` not found"))?;
    let open = start + s[start..].find('{').ok_or("trait has no body")?;
    let body = matching_body(&s, open)?;
    let b = body.as_bytes();
    let mut methods = Vec::new();
    let mut depth = 0i32;
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            b'f' if depth == 0
                && body[i..].starts_with("fn ")
                && (i == 0 || !b[i - 1].is_ascii_alphanumeric()) =>
            {
                let (sig, end) = signature(body, i)?;
                let mut m = parse_signature(&sig).map_err(|e| format!("{name}: {e}"))?;
                m.defaulted = b[end] == b'{';
                methods.push(m);
                i = end;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    if methods.is_empty() {
        return Err(format!(
            "{name} has no methods; the parser is not reading it"
        ));
    }
    Ok(methods)
}

/// The text between the brace at `open` and its match.
fn matching_body(s: &str, open: usize) -> Result<&str, String> {
    let mut depth = 0;
    for (i, c) in s[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(&s[open + 1..open + i]);
                }
            }
            _ => {}
        }
    }
    Err("unbalanced braces".into())
}

/// The signature starting at `at` (`fn ...`), up to its `;` or `{` outside
/// parentheses, whitespace-normalised; and where it ends.
fn signature(body: &str, at: usize) -> Result<(String, usize), String> {
    let mut paren = 0;
    for (off, c) in body[at..].char_indices() {
        match c {
            '(' => paren += 1,
            ')' => paren -= 1,
            ';' | '{' if paren == 0 => {
                let sig = body[at..at + off].split_whitespace().collect::<Vec<_>>();
                return Ok((sig.join(" "), at + off));
            }
            _ => {}
        }
    }
    Err(format!(
        "unterminated signature at `{}`",
        &body[at..at + 40]
    ))
}

fn parse_signature(sig: &str) -> Result<Method, String> {
    let rest = sig.strip_prefix("fn ").ok_or("not a fn")?;
    let paren = rest
        .find('(')
        .ok_or_else(|| format!("no argument list: `{sig}`"))?;
    let name = rest[..paren].trim().to_string();
    if name.contains('<') {
        return Err(format!("`{name}` has generic parameters; look at it"));
    }
    let close = close_paren(rest, paren)?;
    let args_text = &rest[paren + 1..close];
    let tail = rest[close + 1..].trim();
    if tail.contains(" where ") || tail.starts_with("where") {
        return Err(format!("`{name}` has a where clause; look at it"));
    }
    let ret = match tail.strip_prefix("->") {
        Some(r) => Some(r.trim().to_string()),
        None if tail.is_empty() => None,
        None => return Err(format!("`{name}`: unexpected `{tail}` after the arguments")),
    };
    let mut args = Vec::new();
    for part in split_top(args_text) {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if part.contains("self") {
            return Err(format!("`{name}` takes self; op traits are static"));
        }
        let colon = part
            .find(':')
            .ok_or_else(|| format!("`{name}`: argument `{part}` has no type"))?;
        args.push((
            part[..colon].trim().to_string(),
            part[colon + 1..].trim().to_string(),
        ));
    }
    Ok(Method {
        name,
        defaulted: false,
        args,
        ret,
    })
}

fn close_paren(s: &str, open: usize) -> Result<usize, String> {
    let mut depth = 0;
    for (i, c) in s[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(open + i);
                }
            }
            _ => {}
        }
    }
    Err(format!("unbalanced parentheses in `{s}`"))
}

/// `s` split at commas outside `<>`, `()` and `[]`.
fn split_top(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut start = 0;
    let b = s.as_bytes();
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'<' | b'(' | b'[' => depth += 1,
            b'>' if i > 0 && b[i - 1] == b'-' => {}
            b'>' | b')' | b']' => depth -= 1,
            b',' if depth == 0 => {
                parts.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(&s[start..]);
    parts
}
