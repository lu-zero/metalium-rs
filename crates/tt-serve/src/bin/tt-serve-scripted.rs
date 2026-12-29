//! `tt-serve` with written replies in place of a model, and no card: to try a client against the server,
//! or the server's protocols against a client (`tt_serve::scripted`).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use tt_serve::api::{router, serve, AppState};
use tt_serve::engine;
use tt_serve::log;
use tt_serve::models::Model;
use tt_serve::record::recorded;
use tt_serve::scripted::{Pace, Player, Rule};
use tt_serve::service::with_file;
use tt_serve::stop::{Phase, Stop};
use tt_serve::text::Text;
use tt_serve::watch::{Limits, Watch};

const USAGE: &str = "\
tt-serve-scripted: tt-serve with written replies in place of a model, and no card

USAGE:
  tt-serve-scripted --model <name> --script <file.json> [options]

OPTIONS:
  --model <name>    whose name, chat template, tokenizer and markup to use; its text files are read,
                    its weights are not
  --script <file>   the replies, a list; the first whose `when` texts are all in the prompt is played:
                    [{\"when\": [\"weather\"], \"reasoning\": \"..\", \"content\": \"..\",
                      \"calls\": [{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}]}]
  --context <n>     the context in tokens (default 131072)
  --config <file>   as tt-serve's
  --load <s>        seconds before it listens, as a model that loads (default none)
  --read <n>        prompt tokens read a second (default 100000)
  --write <n>       reply tokens written a second (default 1000)
  --record <dir>    as tt-serve's
  --same-calls <n>  as tt-serve's
  --log <what>      as tt-serve's
  --bind <addr>     the address to listen on (default 127.0.0.1:8000)
";

fn run() -> Result<(), String> {
    let (mut model, mut script, mut record) = (None, None, None);
    let (mut max_len, mut pace) = (
        131_072,
        Pace {
            read: 100_000.0,
            write: 1_000.0,
        },
    );
    let mut bind: SocketAddr = ([127, 0, 0, 1], 8000).into();
    let mut limits = Limits::default();
    let mut load = 0.0;
    let mut log = log::Filter::default();
    let mut args = with_file(std::env::args().skip(1).collect())?.into_iter();
    while let Some(a) = args.next() {
        if a == "--help" {
            print!("{USAGE}");
            return Ok(());
        }
        let v = args.next().ok_or(format!("{a} needs a value\n\n{USAGE}"))?;
        let bad = || format!("{a} {v}: not a value it takes\n\n{USAGE}");
        let speed = || v.parse().ok().filter(|&n: &f64| n > 0.0).ok_or_else(bad);
        match a.as_str() {
            "--model" => model = Some(Model::from_name(&v).ok_or_else(bad)?),
            "--script" => script = Some(v),
            "--same-calls" => limits.same_calls = Some(v.parse().map_err(|_| bad())?),
            "--record" => record = Some(PathBuf::from(v)),
            "--context" => max_len = v.parse().ok().filter(|&n| n > 0).ok_or_else(bad)?,
            "--load" => {
                load = v
                    .parse()
                    .ok()
                    .filter(|&n: &f64| (0.0..1e6).contains(&n))
                    .ok_or_else(bad)?
            }
            "--read" => pace.read = speed()?,
            "--write" => pace.write = speed()?,
            "--log" => log = v.parse().map_err(|e| format!("--log {e}"))?,
            "--bind" => bind = v.parse().map_err(|_| bad())?,
            _ => return Err(format!("unknown argument {a}\n\n{USAGE}")),
        }
    }
    let (Some(model), Some(script)) = (model, script) else {
        return Err(format!("--model and --script are required\n\n{USAGE}"));
    };
    log::start(log);
    let written = std::fs::read(&script).map_err(|e| format!("{script}: {e}"))?;
    let rules: Vec<Rule> =
        serde_json::from_slice(&written).map_err(|e| format!("{script}: {e}"))?;
    let open = || Text::open(&model.dir(), model.family()).map_err(|e| e.to_string());
    let player = Player::new(open()?, &rules, max_len, pace).map_err(|e| e.to_string())?;
    let stop = Stop::on_signals(Duration::from_secs(5))?;
    let loaded = Instant::now() + Duration::from_secs_f64(load);
    while Instant::now() < loaded && stop.phase() < Phase::Stopping {
        std::thread::sleep(Duration::from_millis(20));
    }
    let (jobs, rx) = mpsc::channel();
    let engine = std::thread::spawn(move || engine::run(&player, rx, &|_| None));
    let state = AppState {
        model: model.name().to_owned(),
        text: open()?,
        jobs,
        max_len,
        chooses_again: true,
        created: 0,
        watch: Watch::new(limits),
        stop: stop.clone(),
    };
    let mut routes = router(Arc::new(state));
    if let Some(dir) = &record {
        routes = recorded(routes, dir)?;
    }
    serve(bind, routes, engine, stop)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
