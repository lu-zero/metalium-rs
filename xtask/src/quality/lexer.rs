//! A Rust lexer small enough to trust: just what the ratchet needs to tell code from comments, strings and characters.
//!
//! Tokens carry byte offsets into the source and the 1-based line they start on. Delimiters are matched here, so a file
//! this lexer misreads fails loudly as unbalanced instead of being counted wrong.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// An identifier or keyword. A raw identifier's span leaves out its `r#`.
    Ident,
    /// One character of punctuation; `::` is two tokens.
    Punct(u8),
    Open(u8),
    Close(u8),
    /// Any string literal, its prefix and quotes included.
    Str,
    /// A number, a character or a byte.
    Literal,
    Lifetime,
}

#[derive(Clone, Copy, Debug)]
pub struct Token {
    pub kind: Kind,
    pub start: usize,
    pub end: usize,
    pub line: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Comment {
    pub start: usize,
    pub end: usize,
    pub line: usize,
    pub last_line: usize,
    /// `/* */`, not `//`.
    pub block: bool,
}

#[derive(Debug)]
pub struct Lexed<'a> {
    pub src: &'a str,
    pub tokens: Vec<Token>,
    /// For each delimiter, the index of its partner; for every other token, its own index.
    pub mates: Vec<usize>,
    pub comments: Vec<Comment>,
}

impl<'a> Lexed<'a> {
    pub fn kind(&self, i: usize) -> Option<Kind> {
        self.tokens.get(i).map(|t| t.kind)
    }

    pub fn text(&self, i: usize) -> &'a str {
        self.tokens.get(i).map_or("", |t| &self.src[t.start..t.end])
    }

    /// The identifier at `i`, or an empty string.
    pub fn ident(&self, i: usize) -> &'a str {
        match self.kind(i) {
            Some(Kind::Ident) => self.text(i),
            _ => "",
        }
    }

    pub fn is_punct(&self, i: usize, c: u8) -> bool {
        self.kind(i) == Some(Kind::Punct(c))
    }

    pub fn is_open(&self, i: usize, c: u8) -> bool {
        self.kind(i) == Some(Kind::Open(c))
    }

    /// Whether the tokens just before `i` are `::`.
    pub fn after_path_separator(&self, i: usize) -> bool {
        i >= 2 && self.is_punct(i - 1, b':') && self.is_punct(i - 2, b':')
    }

    /// The contents of a string literal without escapes: what a path attribute or an `include!` holds.
    pub fn string(&self, i: usize) -> Option<&'a str> {
        if self.kind(i)? != Kind::Str {
            return None;
        }
        let text = self.text(i);
        let open = text.find('"')?;
        let close = text.rfind('"')?;
        text.get(open + 1..close)
    }
}

struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    at: usize,
    line: usize,
    out: Lexed<'a>,
    open: Vec<usize>,
}

/// Split `src` into tokens and comments. An error names its line.
pub fn lex(src: &str) -> Result<Lexed<'_>, String> {
    let mut lexer = Lexer {
        src,
        bytes: src.as_bytes(),
        at: 0,
        line: 1,
        out: Lexed {
            src,
            tokens: Vec::with_capacity(src.len() / 5),
            mates: Vec::with_capacity(src.len() / 5),
            comments: Vec::new(),
        },
        open: Vec::new(),
    };
    lexer.run()?;
    Ok(lexer.out)
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b >= 0x80
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

impl Lexer<'_> {
    fn peek(&self, ahead: usize) -> u8 {
        self.bytes.get(self.at + ahead).copied().unwrap_or(0)
    }

    fn error(&self, line: usize, what: &str) -> String {
        format!("line {line}: {what}")
    }

    fn push(&mut self, kind: Kind, start: usize, line: usize) {
        self.out.mates.push(self.out.tokens.len());
        self.out.tokens.push(Token {
            kind,
            start,
            end: self.at,
            line,
        });
    }

    fn run(&mut self) -> Result<(), String> {
        while self.at < self.bytes.len() {
            let start = self.at;
            let line = self.line;
            match self.bytes[self.at] {
                b'\n' => {
                    self.line += 1;
                    self.at += 1;
                }
                b' ' | b'\t' | b'\r' => self.at += 1,
                b'/' if self.peek(1) == b'/' => {
                    while self.at < self.bytes.len() && self.bytes[self.at] != b'\n' {
                        self.at += 1;
                    }
                    self.comment(start, line, false);
                }
                b'/' if self.peek(1) == b'*' => {
                    self.block_comment(line)?;
                    self.comment(start, line, true);
                }
                b'"' => self.string(start, line)?,
                b'\'' => self.quote(start, line)?,
                b if b.is_ascii_digit() => {
                    self.number();
                    self.push(Kind::Literal, start, line);
                }
                b if is_ident_start(b) => self.word(start, line)?,
                b @ (b'(' | b'[' | b'{') => {
                    self.at += 1;
                    self.open.push(self.out.tokens.len());
                    self.push(Kind::Open(b), start, line);
                }
                b @ (b')' | b']' | b'}') => {
                    self.at += 1;
                    self.close(b, start, line)?;
                }
                b => {
                    self.at += 1;
                    self.push(Kind::Punct(b), start, line);
                }
            }
        }
        match self.open.last() {
            Some(&i) => Err(self.error(self.out.tokens[i].line, "this delimiter is never closed")),
            None => Ok(()),
        }
    }

    fn comment(&mut self, start: usize, line: usize, block: bool) {
        self.out.comments.push(Comment {
            start,
            end: self.at,
            line,
            last_line: self.line,
            block,
        });
    }

    fn close(&mut self, b: u8, start: usize, line: usize) -> Result<(), String> {
        let want = match b {
            b')' => b'(',
            b']' => b'[',
            _ => b'{',
        };
        let i = self.out.tokens.len();
        match self.open.pop() {
            Some(open) if self.out.tokens[open].kind == Kind::Open(want) => {
                self.push(Kind::Close(b), start, line);
                self.out.mates[open] = i;
                self.out.mates[i] = open;
                Ok(())
            }
            _ => Err(self.error(line, "this closing delimiter matches nothing")),
        }
    }

    fn block_comment(&mut self, line: usize) -> Result<(), String> {
        let mut depth = 0;
        while self.at < self.bytes.len() {
            match (self.bytes[self.at], self.peek(1)) {
                (b'/', b'*') => {
                    depth += 1;
                    self.at += 2;
                }
                (b'*', b'/') => {
                    depth -= 1;
                    self.at += 2;
                    if depth == 0 {
                        return Ok(());
                    }
                }
                (b, _) => {
                    self.line += usize::from(b == b'\n');
                    self.at += 1;
                }
            }
        }
        Err(self.error(line, "this block comment is never closed"))
    }

    /// A string with escapes, `self.at` on its opening quote.
    fn string(&mut self, start: usize, line: usize) -> Result<(), String> {
        self.at += 1;
        while self.at < self.bytes.len() {
            match self.bytes[self.at] {
                b'"' => {
                    self.at += 1;
                    self.push(Kind::Str, start, line);
                    return Ok(());
                }
                // The escaped character may be a newline, which the next turn counts.
                b'\\' if self.peek(1) != b'\n' => self.at += 2,
                b => {
                    self.line += usize::from(b == b'\n');
                    self.at += 1;
                }
            }
        }
        Err(self.error(line, "this string is never closed"))
    }

    /// A raw string, `self.at` on its first `#` or its quote.
    fn raw_string(&mut self, start: usize, line: usize) -> Result<(), String> {
        let mut hashes = 0;
        while self.peek(0) == b'#' {
            hashes += 1;
            self.at += 1;
        }
        self.at += 1;
        while self.at < self.bytes.len() {
            let b = self.bytes[self.at];
            self.line += usize::from(b == b'\n');
            self.at += 1;
            if b == b'"' && (0..hashes).all(|i| self.peek(i) == b'#') {
                self.at += hashes;
                self.push(Kind::Str, start, line);
                return Ok(());
            }
        }
        Err(self.error(line, "this raw string is never closed"))
    }

    /// A character literal or a lifetime, `self.at` on the quote.
    fn quote(&mut self, start: usize, line: usize) -> Result<(), String> {
        self.at += 1;
        if self.peek(0) == b'\\' {
            self.at += 2;
            while self.at < self.bytes.len() && self.bytes[self.at] != b'\'' {
                self.at += 1;
            }
            self.at += 1;
            self.push(Kind::Literal, start, line);
            return Ok(());
        }
        let Some(c) = self.src[self.at..].chars().next() else {
            return Err(self.error(line, "a quote ends the file"));
        };
        if self.peek(c.len_utf8()) == b'\'' {
            self.line += usize::from(c == '\n');
            self.at += c.len_utf8() + 1;
            self.push(Kind::Literal, start, line);
        } else {
            while is_ident(self.peek(0)) {
                self.at += 1;
            }
            self.push(Kind::Lifetime, start, line);
        }
        Ok(())
    }

    fn number(&mut self) {
        while is_ident(self.peek(0)) || (self.peek(0) == b'.' && self.peek(1).is_ascii_digit()) {
            self.at += 1;
        }
    }

    /// An identifier, or the literal whose prefix looks like one.
    fn word(&mut self, start: usize, line: usize) -> Result<(), String> {
        while is_ident(self.peek(0)) {
            self.at += 1;
        }
        let prefix = &self.bytes[start..self.at];
        match self.peek(0) {
            b'"' if matches!(prefix, b"r" | b"br" | b"cr") => self.raw_string(start, line),
            b'"' if matches!(prefix, b"b" | b"c") => self.string(start, line),
            b'\'' if prefix == b"b" => self.quote(start, line),
            b'#' if matches!(prefix, b"r" | b"br" | b"cr") => {
                let hashes = self.bytes[self.at..]
                    .iter()
                    .take_while(|&&b| b == b'#')
                    .count();
                if self.peek(hashes) == b'"' {
                    return self.raw_string(start, line);
                }
                if prefix == b"r" && hashes == 1 && is_ident_start(self.peek(1)) {
                    self.at += 1;
                    let start = self.at;
                    while is_ident(self.peek(0)) {
                        self.at += 1;
                    }
                    self.push(Kind::Ident, start, line);
                    return Ok(());
                }
                self.push(Kind::Ident, start, line);
                Ok(())
            }
            _ => {
                self.push(Kind::Ident, start, line);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{lex, Kind};

    fn idents(src: &str) -> Vec<&str> {
        let lexed = lex(src).unwrap();
        (0..lexed.tokens.len())
            .map(|i| lexed.ident(i))
            .filter(|s| !s.is_empty())
            .collect()
    }

    #[test]
    fn comments_nest_and_end_where_rust_ends_them() {
        assert_eq!(idents("a /* x /* y */ z */ b // c\n d"), ["a", "b", "d"]);
        // The `/*` inside a line comment and the `//` inside a block comment open nothing.
        assert_eq!(idents("// /*\na /* // */ b"), ["a", "b"]);
        assert!(lex("/* /* */").is_err());
    }

    #[test]
    fn strings_hide_their_contents_and_nothing_after_them() {
        assert_eq!(idents(r#"a "x // y \" z" b"#), ["a", "b"]);
        assert_eq!(idents(r###"a r##"x "# y"## b"###), ["a", "b"]);
        assert_eq!(idents(r#"a br"\" b cr"x" c c"y" d b"z" e"#).len(), 5);
        // A backslash is not an escape in a raw string, and `"\\"` ends at its second quote.
        assert_eq!(idents(r#"r"\" a "\\" b"#), ["a", "b"]);
        assert!(lex("\"open").is_err());
    }

    #[test]
    fn a_quote_is_a_character_or_a_lifetime() {
        // Each literal here would swallow the code after it if its quote were read as a string's or a comment's.
        assert_eq!(
            idents(r#"'"' a '\'' b '\\' c b'"' d '/' e 'é' f"#),
            ["a", "b", "c", "d", "e", "f"]
        );
        let lexed = lex("fn f<'a>(x: &'a str, y: &'static u8) { 'l: loop { break 'l } }").unwrap();
        let lifetimes = lexed
            .tokens
            .iter()
            .filter(|t| t.kind == Kind::Lifetime)
            .count();
        assert_eq!(lifetimes, 5);
        assert!(lex("'\\u{1F600}' '{' '}'").unwrap().tokens.len() == 3);
    }

    #[test]
    fn numbers_leave_method_calls_and_ranges_alone() {
        assert_eq!(
            idents("x.0.unwrap() 1.max(2) 0..n 1.5e3 0xff_u8"),
            ["x", "unwrap", "max", "n"]
        );
    }

    #[test]
    fn raw_identifiers_lose_their_prefix_and_lines_are_counted() {
        assert_eq!(idents("r#match r"), ["match", "r"]);
        let lexed = lex("\"a\nb\\\nc\"\n/*\n*/ x r\"\n\" y").unwrap();
        assert_eq!(lexed.tokens[1].line, 5);
        assert_eq!(lexed.tokens[3].line, 6);
    }

    #[test]
    fn unbalanced_delimiters_are_an_error() {
        assert!(lex("fn f() { (]").is_err());
        assert!(lex("fn f() {").unwrap_err().contains("line 1"));
        assert!(lex("}").is_err());
    }
}
