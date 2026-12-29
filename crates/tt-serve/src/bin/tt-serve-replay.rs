//! `tt-serve-replay`: what `tt-serve --record` kept, scored, and asked again of a running server
//! (`tt_serve::score`): how well a model does as an agent, before a change and after.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use tt_serve::record::Exchange;
use tt_serve::score::{again, ask, score, Turn};

const USAGE: &str = "\
tt-serve-replay: score recorded agent sessions, and ask them again of a running server

USAGE:
  tt-serve-replay --record <dir> [--at <host:port>] [options]

OPTIONS:
  --record <dir>       what `tt-serve --record <dir>` wrote; scored
  --at <host:port>     ask each request again of the tt-serve there, one after another, and score that too
  --model <name>       ask for this model, not the recorded one
  --greedy             ask for the most likely tokens, so that two runs can be compared
  --key-file <file>    the server's API key
";

/// Replies told up.
#[derive(Default)]
struct Sum {
    replies: usize,
    good: usize,
    calls: usize,
    tokens: u64,
    secs: f64,
    /// By the kind of fault, which is what stands before a colon.
    faults: BTreeMap<String, usize>,
}

impl Sum {
    fn add(&mut self, turn: Option<&Turn>, faults: &[String], secs: f64) {
        self.replies += 1;
        self.good += usize::from(faults.is_empty());
        self.calls += turn.map_or(0, |t| t.calls.len());
        self.tokens += turn.map_or(0, |t| t.tokens);
        self.secs += secs;
        for f in faults {
            let kind = f.split(':').next().unwrap_or(f);
            *self.faults.entry(kind.to_owned()).or_default() += 1;
        }
    }

    fn print(&self, what: &str) {
        println!(
            "{what}: {} of {} replies good, {} calls, {} tokens, {:.1} s",
            self.good, self.replies, self.calls, self.tokens, self.secs
        );
        for (f, n) in &self.faults {
            println!("  {n} x {f}");
        }
    }
}

fn run() -> Result<(), String> {
    let (mut record, mut at, mut model, mut key, mut greedy) = (None, None, None, None, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a} needs a value\n\n{USAGE}"));
        match a.as_str() {
            "--record" => record = Some(PathBuf::from(value()?)),
            "--at" => at = Some(value()?),
            "--model" => model = Some(value()?),
            "--key-file" => key = Some(tt_serve::service::key(value()?.as_ref())?),
            "--greedy" => greedy = true,
            "--help" => {
                print!("{USAGE}");
                return Ok(());
            }
            _ => return Err(format!("unknown argument {a}\n\n{USAGE}")),
        }
    }
    let record = record.ok_or(format!("--record is required\n\n{USAGE}"))?;
    let (mut before, mut after, mut same) = (Sum::default(), Sum::default(), 0);
    let mut all = Exchange::read(&record)?;
    // Counting tokens is no reply.
    all.retain(|e| Turn::served(&e.path));
    for (i, e) in all.iter().enumerate() {
        let was = Turn::read(&e.path, &e.reply).filter(|_| e.status == 200);
        let faults = score(&e.request, was.as_ref());
        println!("{i} {}: {}", e.path, said(was.as_ref(), &faults));
        before.add(was.as_ref(), &faults, e.secs);
        let Some(at) = &at else { continue };
        let request = again(&e.request, model.as_deref(), greedy);
        let t0 = Instant::now();
        let asked = ask(at, &e.path, &request, key.as_deref());
        let (status, body) = asked.map_err(|e| format!("{at}: {e}"))?;
        let secs = t0.elapsed().as_secs_f64();
        let is = Turn::read(&e.path, &body).filter(|_| status == 200);
        let mut faults = score(&e.request, is.as_ref());
        if status != 200 {
            let said: String = body.chars().take(200).collect();
            faults = vec![format!("status {status}: {said}")];
        }
        println!("  again: {}", said(is.as_ref(), &faults));
        after.add(is.as_ref(), &faults, secs);
        let calls = |t: &Option<Turn>| t.as_ref().map(|t| t.calls.clone());
        same += usize::from(calls(&was) == calls(&is));
    }
    before.print("recorded");
    if at.is_some() {
        after.print("again");
        println!(
            "the same calls, or none, as recorded: {same} of {}",
            all.len()
        );
    }
    Ok(())
}

/// A reply in a line: its calls' names, and its faults.
fn said(t: Option<&Turn>, faults: &[String]) -> String {
    let names = t.iter().flat_map(|t| &t.calls).map(|(n, _)| n.as_str());
    let names: Vec<_> = names.collect();
    let did = if names.is_empty() {
        "text".into()
    } else {
        names.join(", ")
    };
    match faults.is_empty() {
        true => did,
        false => format!("{did} -- {}", faults.join("; ")),
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
