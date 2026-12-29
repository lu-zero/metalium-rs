//! Whether an answer is right: its calls compared, its code run against its tests.

use std::path::Path;
use std::process::{Command, Stdio};

use serde_json::{Map, Value};

use crate::tasks::{Error, Right, Wanted};

/// A string as the set compares them: without case, spaces and the marks that do not matter.
fn plain(s: &str) -> String {
    let marks = [' ', ',', '.', '/', '-', '_', '*', '^', '\'', '"'];
    s.chars()
        .filter(|c| !marks.contains(c))
        .flat_map(char::to_lowercase)
        .collect()
}

/// Whether `given` is `wanted`, one of the values an answer lists. An object's fields list theirs.
fn same(given: &Value, wanted: &Value) -> bool {
    match (given, wanted) {
        (Value::String(g), Value::String(w)) => plain(g) == plain(w),
        (Value::Number(g), Value::Number(w)) => g.as_f64() == w.as_f64(),
        (Value::Array(g), Value::Array(w)) => {
            g.len() == w.len() && g.iter().zip(w).all(|(g, w)| same(g, w))
        }
        (Value::Object(g), Value::Object(w)) => fits(g, w),
        (g, w) => g == w,
    }
}

/// Whether every argument of `given` is one that `wanted` allows, and none is missing that it needs: one
/// that may be left out lists an empty string.
fn fits(given: &Map<String, Value>, wanted: &Map<String, Value>) -> bool {
    let allowed = |w: &Value| w.as_array().cloned().unwrap_or_else(|| vec![w.clone()]);
    given.iter().all(|(k, g)| {
        wanted
            .get(k)
            .is_some_and(|w| allowed(w).iter().any(|w| same(g, w)))
    }) && wanted
        .iter()
        .all(|(k, w)| given.contains_key(k) || allowed(w).iter().any(|w| w == ""))
}

/// Whether `calls` are the `wanted` ones, each once, in any order.
pub fn called(calls: &[(String, Value)], wanted: &[Wanted]) -> bool {
    let Some((name, args)) = calls.first() else {
        return wanted.is_empty();
    };
    let Some(args) = args.as_object() else {
        return false;
    };
    (0..wanted.len()).any(|i| {
        let mut rest = wanted.to_vec();
        let (n, w) = rest.remove(i);
        n == *name && fits(args, &w) && called(&calls[1..], &rest)
    })
}

/// The code of `reply`: its last fenced block that has `head`, else its last one, else all of it.
fn code(reply: &str, head: &str) -> String {
    let mut blocks = Vec::new();
    let mut open: Option<Vec<&str>> = None;
    for line in reply.lines() {
        let fence = line.trim_start().starts_with("```");
        open = match (open, fence) {
            (None, true) => Some(Vec::new()),
            (Some(b), true) => {
                blocks.push(b.join("\n"));
                None
            }
            (Some(mut b), false) => {
                b.push(line);
                Some(b)
            }
            (None, false) => None,
        };
    }
    // A reply cut off in its code.
    blocks.extend(open.map(|b| b.join("\n")));
    let with = blocks.iter().rev().find(|b| b.contains(head));
    with.or(blocks.last())
        .cloned()
        .unwrap_or_else(|| reply.to_owned())
}

/// Rust's toolchain, which the sandbox has to be shown.
fn toolchain() -> Result<String, Error> {
    let said = Command::new("rustc").args(["--print", "sysroot"]).output();
    let said = said.map_err(|e| Error::Program("rustc", e))?;
    Ok(String::from_utf8_lossy(&said.stdout).trim().to_owned())
}

/// Whether `script` ends well in the sandbox, with `dir` its only files: no network, 20 seconds.
fn runs(dir: &Path, script: &str) -> Result<bool, Error> {
    let mut c = Command::new("bwrap");
    c.args([
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
    ]);
    c.args(["--ro-bind", "/usr", "/usr"]);
    for d in ["bin", "lib", "lib64"] {
        c.args(["--symlink", &format!("usr/{d}"), &format!("/{d}")]);
    }
    c.args(["--ro-bind", &toolchain()?, "/rust"]);
    c.args(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]);
    c.arg("--bind").arg(dir).args(["/work", "--chdir", "/work"]);
    c.args(["--setenv", "PATH", "/rust/bin:/usr/bin"]);
    c.args(["timeout", "20", "prlimit", "--as=8589934592", "sh", "-c"]);
    c.arg(script);
    c.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let status = c.status().map_err(|e| Error::Program("bwrap", e))?;
    Ok(status.success())
}

/// Whether `reply` is right, or `calls` where calls are wanted. Its code is run in `dir`, made for it and
/// removed after.
pub fn is_right(
    right: &Right,
    reply: &str,
    calls: &[(String, Value)],
    dir: &Path,
) -> Result<bool, Error> {
    let (file, program, script) = match right {
        Right::Calls(wanted) => return Ok(called(calls, wanted)),
        Right::Python {
            before,
            name,
            tests,
        } => {
            let code = code(reply, &format!("def {name}"));
            let program = format!("{before}\n{code}\n{tests}\ncheck({name})\n");
            ("a.py", program, "python3 -I a.py")
        }
        Right::Rust { name, tests } => {
            let code = code(reply, &format!("fn {name}"));
            let code = code.replace("fn main(", "fn main_of_the_reply(");
            let program = format!("#![allow(warnings)]\n{code}\n{tests}");
            // `cc` is a link by way of /etc, which the sandbox has not.
            (
                "a.rs",
                program,
                "rustc --edition 2021 -C linker=gcc -o a a.rs && ./a",
            )
        }
    };
    let at = |e| Error::File(dir.into(), e);
    std::fs::create_dir_all(dir).map_err(at)?;
    std::fs::write(dir.join(file), program).map_err(at)?;
    let good = runs(dir, script)?;
    std::fs::remove_dir_all(dir).map_err(at)?;
    Ok(good)
}

/// The chance that of `a + b` tasks only one of two equal models got right, one got `a` or fewer, or `b` or
/// more, either way round (McNemar's exact test).
pub fn chance(a: usize, b: usize) -> f64 {
    let n = a + b;
    let mut ways = 1.0;
    let mut tail = 0.0;
    for i in 0..=a.min(b) {
        tail += ways;
        ways *= (n - i) as f64 / (i + 1) as f64;
    }
    (2.0 * tail / 2f64.powi(n as i32)).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn wanted() -> Vec<Wanted> {
        let of = |v: Value| v.as_object().unwrap().clone();
        vec![
            (
                "play".into(),
                of(json!({"artist": ["Maroon 5"], "minutes": [15, 15.5], "loud": ["", true]})),
            ),
            (
                "play".into(),
                of(
                    json!({"artist": ["Swift"], "minutes": [20], "at": [{"room": ["hall", "Hall 1"]}, ""]}),
                ),
            ),
        ]
    }

    fn call(args: Value) -> (String, Value) {
        ("play".into(), args)
    }

    /// Any order, an argument that may be left out, a string that differs in nothing that matters.
    #[test]
    fn calls_are_right_in_any_order_with_any_allowed_value() {
        let one = call(json!({"artist": "maroon 5", "minutes": 15.0}));
        let two = call(json!({"artist": "Swift", "minutes": 20, "at": {"room": "Hall 1"}}));
        assert!(called(&[one.clone(), two.clone()], &wanted()));
        assert!(called(&[two.clone(), one.clone()], &wanted()));
        assert!(called(&[], &[]));
        for wrong in [
            vec![one.clone()],
            vec![one.clone(), one.clone()],
            vec![one.clone(), two.clone(), one.clone()],
            vec![one.clone(), call(json!({"artist": "Swift", "minutes": 21}))],
            vec![one.clone(), call(json!({"artist": "Swift"}))],
            vec![
                one.clone(),
                call(json!({"artist": "Swift", "minutes": 20, "more": 1})),
            ],
            vec![one, call(json!("not JSON"))],
        ] {
            assert!(!called(&wrong, &wanted()), "{wrong:?}");
        }
        assert!(!called(&[two], &[]), "a call where none is wanted");
    }

    #[test]
    fn code_is_the_block_with_the_function() {
        let said = "Here:\n```python\ndef f(x):\n    return x\n```\nUse:\n```\nf(1)\n```\n";
        assert_eq!(code(said, "def f"), "def f(x):\n    return x");
        assert_eq!(code(said, "def g"), "f(1)");
        assert_eq!(code("def f(): pass", "def f"), "def f(): pass");
        assert_eq!(code("```rust\nfn f() {", "fn f"), "fn f() {");
    }

    /// Right code passes, wrong code, an endless loop and a look at the host's files do not.
    #[test]
    #[ignore = "needs bwrap, python3 and rustc"]
    fn code_is_run_against_its_tests_in_a_sandbox() {
        let dir =
            std::env::temp_dir().join(format!("tt-serve-answers-test-{}", std::process::id()));
        let python = Right::Python {
            before: "def f(x):\n    \"\"\"Twice.\"\"\"\n    pass\n".into(),
            name: "f".into(),
            tests: "def check(c):\n    assert c(2) == 4\n".into(),
        };
        let rust = Right::Rust {
            name: "f".into(),
            tests: "\nfn main() { assert_eq!(f(2), 4); }\n".into(),
        };
        let home = std::env::var("HOME").unwrap();
        for (right, said, good) in [
            (&python, "```python\ndef f(x):\n    return 2 * x\n```".to_owned(), true),
            (&python, "```python\ndef f(x):\n    return x\n```".to_owned(), false),
            (&python, "```python\ndef f(x):\n    while True: pass\n```".to_owned(), false),
            (
                &python,
                format!("```python\nimport os\ndef f(x):\n    return 4 if os.listdir('{home}') else 4\n```"),
                false,
            ),
            (&rust, "```rust\nfn f(x: i64) -> i64 { 2 * x }\nfn main() {}\n```".to_owned(), true),
            (&rust, "```rust\nfn f(x: i64) -> i64 { x }\n```".to_owned(), false),
        ] {
            assert_eq!(is_right(right, &said, &[], &dir).unwrap(), good, "{said}");
        }
    }

    #[test]
    fn one_sided_differences_are_told_from_chance() {
        assert_eq!(chance(0, 0), 1.0);
        assert_eq!(chance(5, 5), 1.0);
        assert!((chance(0, 5) - 0.0625).abs() < 1e-12);
        assert!((chance(2, 10) - 158.0 / 4096.0).abs() < 1e-12);
        assert_eq!(chance(2, 10), chance(10, 2));
    }
}
