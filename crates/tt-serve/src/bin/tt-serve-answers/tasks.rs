//! The task sets: what is asked, and what an answer is held to.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

/// Why a task set, an answer file or a server did not serve.
#[derive(Debug)]
pub enum Error {
    /// What was asked of the tool on its command line.
    Usage(String),
    File(PathBuf, std::io::Error),
    Json(PathBuf, serde_json::Error),
    /// The program that runs an answer's code.
    Program(&'static str, std::io::Error),
    /// A task whose set lacks its answer.
    NoAnswer(String),
    /// The server's reply to a task, by its status.
    Server(String, String),
    /// A thread of the tool's panicked.
    Worker,
}

impl std::error::Error for Error {}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Usage(why) => write!(f, "{why}"),
            Self::File(path, e) => write!(f, "{}: {e}", path.display()),
            Self::Json(path, e) => write!(f, "{}: {e}", path.display()),
            Self::Program(name, e) => write!(f, "{name}: {e}"),
            Self::NoAnswer(id) => write!(f, "{id} has no answer in its set"),
            Self::Server(id, why) => write!(f, "{id}: {why}"),
            Self::Worker => write!(f, "a worker panicked"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Set {
    Python,
    Rust,
    Simple,
    Multiple,
    Parallel,
    ParallelMultiple,
    Irrelevance,
}

impl Set {
    pub const ALL: [Self; 7] = [
        Self::Python,
        Self::Rust,
        Self::Simple,
        Self::Multiple,
        Self::Parallel,
        Self::ParallelMultiple,
        Self::Irrelevance,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Rust => "rust",
            Self::Simple => "simple",
            Self::Multiple => "multiple",
            Self::Parallel => "parallel",
            Self::ParallelMultiple => "parallel_multiple",
            Self::Irrelevance => "irrelevance",
        }
    }

    pub fn is_code(self) -> bool {
        matches!(self, Self::Python | Self::Rust)
    }

    /// Its tasks, from the files in `dir`.
    pub fn tasks(self, dir: &Path) -> Result<Vec<Task>, Error> {
        match self {
            Self::Python => python(dir),
            Self::Rust => rust(dir),
            _ => calls(self, dir),
        }
    }
}

/// One task: what is asked, and what the answer is held to.
pub struct Task {
    pub id: String,
    pub set: Set,
    pub messages: Value,
    pub tools: Vec<Value>,
    pub right: Right,
}

/// A call that is wanted: a function's name and, for each argument, the values it may have.
pub type Wanted = (String, Map<String, Value>);

pub enum Right {
    /// Python: what stands before the answer, its function, and the tests after it.
    Python {
        before: String,
        name: String,
        tests: String,
    },
    /// Rust: the function's name and a `main` that tests it.
    Rust { name: String, tests: String },
    /// These calls and no other, in any order.
    Calls(Vec<Wanted>),
}

/// The JSON values of `path`, one a line.
pub fn lines(path: &Path) -> Result<Vec<Value>, Error> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::File(path.into(), e))?;
    let read = |l: &str| serde_json::from_str(l).map_err(|e| Error::Json(path.into(), e));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(read)
        .collect()
}

pub fn text(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}

fn list(v: &Value) -> impl Iterator<Item = &Value> {
    v.as_array().into_iter().flatten()
}

fn said_by_user(content: String) -> Value {
    json!([{"role": "user", "content": content}])
}

fn python(dir: &Path) -> Result<Vec<Task>, Error> {
    let task = |t: Value| {
        let prompt = text(&t["prompt"]);
        Task {
            id: text(&t["task_id"]).into(),
            set: Set::Python,
            messages: said_by_user(format!(
                "Complete this Python function. Reply with the whole function, and the imports it needs, in one code \
                 block. No tests and no example calls.\n\n```python\n{prompt}```"
            )),
            tools: Vec::new(),
            right: Right::Python {
                before: format!("{prompt}\n    pass\n"),
                name: text(&t["entry_point"]).into(),
                tests: text(&t["test"]).into(),
            },
        }
    };
    let all = lines(&dir.join("humaneval/HumanEval.jsonl"))?;
    Ok(all.into_iter().map(task).collect())
}

fn rust(dir: &Path) -> Result<Vec<Task>, Error> {
    let task = |row: &Value| {
        let t = &row["row"];
        let prompt = text(&t["prompt"]);
        let name = prompt.rsplit("fn ").next().unwrap_or_default();
        let name = name.split(['(', '<']).next().unwrap_or_default();
        Task {
            id: text(&t["name"]).into(),
            set: Set::Rust,
            messages: said_by_user(format!(
                "Complete this Rust function with the standard library alone. Reply with the whole function, and the \
                 `use` lines it needs, in one code block. No `main` and no tests.\n\n```rust\n{prompt}}}\n```"
            )),
            tools: Vec::new(),
            right: Right::Rust {
                name: name.into(),
                // It goes on from the prompt's open function.
                tests: text(&t["tests"]).trim_start().trim_start_matches('}').into(),
            },
        }
    };
    let mut out = Vec::new();
    for part in ["rs-0.json", "rs-100.json"] {
        let path = dir.join("multipl-e").join(part);
        let read = std::fs::read(&path).map_err(|e| Error::File(path.clone(), e))?;
        let read: Value = serde_json::from_slice(&read).map_err(|e| Error::Json(path, e))?;
        out.extend(list(&read["rows"]).map(task));
    }
    Ok(out)
}

fn calls(set: Set, dir: &Path) -> Result<Vec<Task>, Error> {
    let file = |what: &str| dir.join(format!("bfcl/{}{what}.json", set.name()));
    let mut answers: HashMap<String, Value> = HashMap::new();
    if set != Set::Irrelevance {
        for mut a in lines(&file(".answers"))? {
            answers.insert(text(&a["id"]).into(), a["ground_truth"].take());
        }
    }
    let task = |t: Value| {
        let id = text(&t["id"]);
        let wanted = match (set, answers.get(id)) {
            (Set::Irrelevance, _) => Vec::new(),
            (_, None) => return Err(Error::NoAnswer(id.into())),
            (_, Some(calls)) => {
                let each = list(calls).filter_map(Value::as_object).flatten();
                each.map(|(name, args)| {
                    (
                        callable(name),
                        args.as_object().cloned().unwrap_or_default(),
                    )
                })
                .collect()
            }
        };
        let tool = |f: &Value| {
            json!({"type": "function", "function": {
                "name": callable(text(&f["name"])),
                "description": f["description"],
                "parameters": schema(&f["parameters"]),
            }})
        };
        Ok(Task {
            id: id.into(),
            set,
            messages: t["question"][0].clone(),
            tools: list(&t["function"]).map(tool).collect(),
            right: Right::Calls(wanted),
        })
    };
    lines(&file(""))?.into_iter().map(task).collect()
}

/// The set's schemas say `dict`, `float`, `tuple` and `any` where JSON Schema has other names.
fn schema(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut out = Map::new();
            for (k, v) in m {
                match (k.as_str(), v.as_str()) {
                    ("type", Some("any")) => continue,
                    ("type", Some(t)) => {
                        let t = match t {
                            "dict" => "object",
                            "float" => "number",
                            "tuple" => "array",
                            t => t,
                        };
                        out.insert(k.clone(), t.into());
                    }
                    _ => {
                        out.insert(k.clone(), schema(v));
                    }
                }
            }
            Value::Object(out)
        }
        Value::Array(a) => a.iter().map(schema).collect(),
        v => v.clone(),
    }
}

/// A tool's name as the APIs allow it.
fn callable(name: &str) -> String {
    name.replace('.', "_")
}

/// `n` of `all`, evenly spaced.
pub fn spaced<T>(all: Vec<T>, n: usize) -> Vec<T> {
    let len = all.len();
    let n = n.min(len);
    let keep: HashSet<usize> = (0..n).map(|i| i * len / n).collect();
    let each = all.into_iter().enumerate();
    each.filter(|(i, _)| keep.contains(i))
        .map(|t| t.1)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tasks_are_spaced_evenly_and_schemas_named_as_json_schema_does() {
        assert_eq!(spaced((0..10).collect(), 5), [0, 2, 4, 6, 8]);
        assert_eq!(spaced(vec![1, 2], 9), [1, 2]);
        let s = json!({"type": "dict", "properties": {"type": {"type": "float"}, "x": {"type": "any"}}});
        let want = json!({"type": "object", "properties": {"type": {"type": "number"}, "x": {}}});
        assert_eq!(schema(&s), want);
    }
}
