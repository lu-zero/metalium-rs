//! `tt-serve-answers`: whether a served model's answers are *right*, by public tasks with known answers:
//! Python and Rust functions that are run against their tests, and tool calls compared with the ones wanted.
//! For two servers of one model that differ in something small (its weights' formats), what they answer
//! differently is told apart from chance.
//!
//! Asking and scoring are two commands, so that the cards are held only while a model answers.

mod judge;
mod tasks;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use serde_json::{json, Value};
use tasks::{lines, text, Error, Set, Task};
use tt_serve::score::{ask, Turn};

const USAGE: &str = "\
tt-serve-answers: ask a running tt-serve tasks with known answers, and score what it said

USAGE:
  tt-serve-answers ask --at <host:port> --model <name> --tasks <dir> --to <file> [options]
  tt-serve-answers score --tasks <dir> --from <file> [--against <file>]

OPTIONS (ask):
  --tasks <dir>        the task sets (crates/tt-serve/README.md says which files)
  --to <file>          the answers, a line each; a task it already has is not asked again
  --only <a,b,..>      of python, rust, simple, multiple, parallel, parallel_multiple, irrelevance
  --each <n>           at most n tasks a set, evenly spaced
  --jobs <n>           requests at once (4)
  --reply <n>          the longest reply (4096)
  --effort <level>     the reasoning effort, if not the server's default

OPTIONS (score):
  --against <file>     another model's answers to the same tasks: which each got that the other did not

The answers are asked for greedily. `score` compiles and runs the code in them, in a sandbox (`bwrap`):
no network, no files of the host's but the compilers.
";

const PATH: &str = "/v1/chat/completions";
/// Answers judged at once.
const JUDGES: usize = 8;

/// What a command was given, by name.
struct Options(BTreeMap<String, String>);

impl Options {
    const KNOWN: [&str; 11] = [
        "at", "model", "tasks", "to", "only", "each", "jobs", "reply", "effort", "from", "against",
    ];

    fn read(mut args: impl Iterator<Item = String>) -> Result<Self, Error> {
        let mut out = BTreeMap::new();
        while let Some(a) = args.next() {
            let name = a.strip_prefix("--").filter(|n| Self::KNOWN.contains(n));
            let name = name.ok_or_else(|| Error::Usage(format!("unknown argument `{a}`")))?;
            let value = args
                .next()
                .ok_or_else(|| Error::Usage(format!("{a} <value>")))?;
            out.insert(name.to_owned(), value);
        }
        Ok(Self(out))
    }

    fn need(&self, name: &str) -> Result<&str, Error> {
        let value = self.0.get(name).map(String::as_str);
        value.ok_or_else(|| Error::Usage(format!("--{name} is required")))
    }

    fn count(&self, name: &str, default: usize) -> Result<usize, Error> {
        match self.0.get(name) {
            Some(v) => v
                .parse()
                .map_err(|_| Error::Usage(format!("--{name} {v}: a count"))),
            None => Ok(default),
        }
    }

    fn sets(&self) -> Result<Vec<Set>, Error> {
        let Some(only) = self.0.get("only") else {
            return Ok(Set::ALL.to_vec());
        };
        let find = |o: &str| {
            let set = Set::ALL.into_iter().find(|s| s.name() == o);
            set.ok_or_else(|| Error::Usage(format!("--only {o}: no such set")))
        };
        only.split(',').map(find).collect()
    }
}

/// How a server is asked.
struct Asking<'a> {
    at: &'a str,
    model: &'a str,
    reply: usize,
    effort: Option<&'a String>,
}

impl Asking<'_> {
    /// The server's answer to `t`, as a line of the answers' file.
    fn answer(&self, t: &Task) -> Result<Value, Error> {
        let mut body = json!({
            "model": self.model, "messages": t.messages, "temperature": 0, "max_tokens": self.reply,
        });
        if !t.tools.is_empty() {
            body["tools"] = t.tools.clone().into();
        }
        if let Some(e) = self.effort {
            body["reasoning_effort"] = e.clone().into();
        }
        let began = std::time::Instant::now();
        let failed = |why: String| Error::Server(t.id.clone(), why);
        let (status, said) = ask(self.at, PATH, &body, None).map_err(|e| failed(e.to_string()))?;
        match (status, Turn::read(PATH, &said)) {
            (200, Some(turn)) => Ok(json!({
                "id": t.id, "set": t.set.name(), "text": turn.text, "calls": turn.calls, "ended": turn.ended,
                "tokens": turn.tokens, "secs": began.elapsed().as_secs_f64(),
            })),
            // Refused as it was asked, which it would be again.
            (400, _) => Ok(json!({"id": t.id, "set": t.set.name(), "refused": said})),
            _ => Err(failed(format!("{status}: {said}"))),
        }
    }
}

/// `work` on every one of `all` by `threads` threads, each taking the next one left; the first error, after
/// which none takes another.
fn spread<T: Sync, R: Send>(
    all: &[T],
    threads: usize,
    work: impl Fn(usize, &T) -> Result<R, Error> + Sync,
) -> Result<Vec<R>, Error> {
    let (next, failed) = (AtomicUsize::new(0), AtomicBool::new(false));
    let worker = || {
        let mut done = Vec::new();
        while !failed.load(Ordering::Relaxed) {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(t) = all.get(i) else { break };
            done.push(work(i, t).inspect_err(|_| failed.store(true, Ordering::Relaxed))?);
        }
        Ok(done)
    };
    std::thread::scope(|s| {
        let threads: Vec<_> = (0..threads).map(|_| s.spawn(worker)).collect();
        let mut out = Vec::with_capacity(all.len());
        for t in threads {
            out.extend(t.join().map_err(|_| Error::Worker)??);
        }
        Ok(out)
    })
}

fn ask_all(o: &Options) -> Result<(), Error> {
    let (dir, to) = (Path::new(o.need("tasks")?), PathBuf::from(o.need("to")?));
    let asking = Asking {
        at: o.need("at")?,
        model: o.need("model")?,
        reply: o.count("reply", 4096)?,
        effort: o.0.get("effort"),
    };
    let (jobs, each) = (o.count("jobs", 4)?, o.count("each", usize::MAX)?);
    let held: HashSet<String> = match to.exists() {
        true => lines(&to)?.iter().map(|a| text(&a["id"]).into()).collect(),
        false => HashSet::new(),
    };
    let mut all = Vec::new();
    for set in o.sets()? {
        all.extend(tasks::spaced(set.tasks(dir)?, each));
    }
    all.retain(|t| !held.contains(&t.id));
    println!("{} tasks to ask, {} held", all.len(), held.len());
    let at = |e| Error::File(to.clone(), e);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&to);
    let file = file.map_err(at)?;
    spread(&all, jobs, |_, t| {
        // One write a line, to a file only appended to: the lines of several threads do not mix.
        let line = format!("{}\n", asking.answer(t)?);
        (&file).write_all(line.as_bytes()).map_err(at)
    })?;
    Ok(())
}

/// Which of `answers` are right, by task.
fn right(
    answers: &[Value],
    tasks: &HashMap<String, Task>,
) -> Result<BTreeMap<String, bool>, Error> {
    let scratch = std::env::temp_dir().join(format!("tt-serve-answers-{}", std::process::id()));
    let judged = spread(answers, JUDGES, |i, a| {
        let id = text(&a["id"]);
        let Some(task) = tasks.get(id) else {
            return Err(Error::NoAnswer(id.into()));
        };
        let calls: Vec<(String, Value)> =
            serde_json::from_value(a["calls"].clone()).unwrap_or_default();
        let good = a.get("refused").is_none()
            && judge::is_right(
                &task.right,
                text(&a["text"]),
                &calls,
                &scratch.join(i.to_string()),
            )?;
        Ok((id.to_owned(), good))
    });
    // Nothing is left there but what a failure left.
    let _ = std::fs::remove_dir_all(&scratch);
    Ok(judged?.into_iter().collect())
}

/// The line of the tasks named `name`: `ours`, whether each was right, and `theirs` of the same tasks.
fn row(name: &str, ours: &[(&String, bool)], theirs: Option<&BTreeMap<String, bool>>) -> String {
    let share = |n: usize, of: usize| 100.0 * n as f64 / of.max(1) as f64;
    let good = ours.iter().filter(|o| o.1).count();
    let line = format!(
        "{name:18} {good:4} of {:4} right ({:.1}%)",
        ours.len(),
        share(good, ours.len())
    );
    let Some(theirs) = theirs else { return line };
    let both = ours
        .iter()
        .filter_map(|(id, g)| Some((*g, *theirs.get(*id)?)));
    let both: Vec<(bool, bool)> = both.collect();
    let their = both.iter().filter(|b| b.1).count();
    let only_ours = both.iter().filter(|b| b.0 && !b.1).count();
    let only_theirs = both.iter().filter(|b| !b.0 && b.1).count();
    format!(
        "{line}; the other {their} of {} ({:.1}%); only this {only_ours}, only the other {only_theirs}, p {:.2}",
        both.len(),
        share(their, both.len()),
        judge::chance(only_ours, only_theirs)
    )
}

fn score_all(o: &Options) -> Result<(), Error> {
    let dir = Path::new(o.need("tasks")?);
    let mut all = HashMap::new();
    for set in Set::ALL {
        all.extend(set.tasks(dir)?.into_iter().map(|t| (t.id.clone(), t)));
    }
    let judged = |file: &str| -> Result<BTreeMap<String, bool>, Error> {
        let answers = lines(Path::new(file))?;
        let tokens: u64 = answers.iter().filter_map(|a| a["tokens"].as_u64()).sum();
        let cut = answers.iter().filter(|a| a["ended"] == false).count();
        let refused = answers
            .iter()
            .filter(|a| a.get("refused").is_some())
            .count();
        println!(
            "{file}: {} answers, {tokens} tokens, {cut} cut off, {refused} refused",
            answers.len()
        );
        right(&answers, &all)
    };
    let ours = judged(o.need("from")?)?;
    let theirs = o.0.get("against").map(|f| judged(f)).transpose()?;
    let show = |name: &str, of: &dyn Fn(Set) -> bool| {
        let mine = ours
            .iter()
            .filter(|(id, _)| all.get(*id).is_some_and(|t| of(t.set)));
        let mine: Vec<(&String, bool)> = mine.map(|(id, &good)| (id, good)).collect();
        if !mine.is_empty() {
            println!("{}", row(name, &mine, theirs.as_ref()));
        }
    };
    for set in Set::ALL {
        show(set.name(), &|s| s == set);
    }
    show("code", &Set::is_code);
    show("tool calls", &|s| !s.is_code());
    show("all", &|_| true);
    Ok(())
}

fn main() {
    let mut args = std::env::args().skip(1);
    let done = match args.next().as_deref() {
        Some("ask") => Options::read(args).and_then(|o| ask_all(&o)),
        Some("score") => Options::read(args).and_then(|o| score_all(&o)),
        None | Some("--help" | "-h") => {
            print!("{USAGE}");
            return;
        }
        Some(other) => Err(Error::Usage(format!("`{other}`: ask or score\n\n{USAGE}"))),
    };
    if let Err(e) = done {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_task_is_worked_on_once_and_an_error_ends_it() {
        let all: Vec<usize> = (0..50).collect();
        let mut done = spread(&all, 4, |i, &t| Ok(i + t)).unwrap();
        done.sort_unstable();
        assert_eq!(done, (0..50).map(|i| 2 * i).collect::<Vec<_>>());
        let failed = spread(&all, 4, |_, &t| match t {
            7 => Err(Error::Worker),
            _ => Ok(()),
        });
        assert!(failed.is_err());
    }

    #[test]
    fn a_row_counts_what_only_one_of_two_got_right() {
        let ids = ["a", "b", "c", "d"].map(String::from);
        let ours: Vec<(&String, bool)> = ids.iter().zip([true, true, false, false]).collect();
        let theirs = ids[1..].iter().cloned().zip([false, true, true]).collect();
        let line = row("x", &ours, Some(&theirs));
        assert!(line.contains("2 of    4 right (50.0%)"), "{line}");
        assert!(
            line.contains("2 of 3 (66.7%); only this 1, only the other 2, p 1.00"),
            "{line}"
        );
    }
}
