//! `tt-serve-switch`: several models behind one address, one of them on the cards at a time
//! (`tt_serve::switch`).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use tt_serve::api::serve;
use tt_serve::stop::Stop;
use tt_serve::switch::{switch, Config};
use tt_serve::{log, service};

const USAGE: &str = "\
tt-serve-switch: several models behind one address, one of them on the cards at a time

USAGE:
  tt-serve-switch --models <dir> [options]

A request's `model` says which it is for. If that one is not on the cards, the one that is there is
stopped and it is loaded, which takes minutes; the request waits.

OPTIONS:
  --models <dir>       a file for each model, *.toml, as tt-serve takes with --config
  --hold <seconds>     a model stays until it has been idle this long, or a request for another has
                       waited this long (default 300)
  --grace <seconds>    how long the replies under way may go on after a stop (default 30)
  --bind <addr>        the address to listen on (default 127.0.0.1:8000)
  --inner <addr>       where the model's own server listens (default 127.0.0.1:8010)
  --api-key-file <f>   a file with the key that clients have to give
  --server <program>   the server (default: the tt-serve beside this program)
  --reset <command>    the shell's command that resets the cards, run after a model's server that failed
                       with them open and before the next one starts, such as `tt-smi -r` (default:
                       only say that they may need it)
  --log <what>         what is said on standard error, as tt-serve's; a model's server goes by its own
                       file's `log`
  --config <file>      these options from a TOML file
  --help               this text
";

fn run() -> Result<(), String> {
    let (mut models, mut server, mut key, mut reset) = (None, None, None, None);
    let mut bind: SocketAddr = ([127, 0, 0, 1], 8000).into();
    let mut inner: SocketAddr = ([127, 0, 0, 1], 8010).into();
    let (mut hold, mut grace) = (300, 30);
    let mut log = log::Filter::default();
    let mut args = service::with_file(std::env::args().skip(1).collect())?.into_iter();
    while let Some(a) = args.next() {
        if a == "--help" {
            print!("{USAGE}");
            return Ok(());
        }
        let v = args.next().ok_or(format!("{a} needs a value\n\n{USAGE}"))?;
        let bad = || format!("{a} {v}: not a value it takes\n\n{USAGE}");
        match a.as_str() {
            "--models" => models = Some(Config::models(v.as_ref())?),
            "--hold" => hold = v.parse().map_err(|_| bad())?,
            "--grace" => grace = v.parse().map_err(|_| bad())?,
            "--bind" => bind = v.parse().map_err(|_| bad())?,
            "--inner" => inner = v.parse().map_err(|_| bad())?,
            "--api-key-file" => key = Some(service::key(v.as_ref())?),
            "--reset" => reset = Some(v),
            "--log" => log = v.parse().map_err(|e| format!("--log {e}"))?,
            "--server" => server = Some(PathBuf::from(v)),
            _ => return Err(format!("unknown argument {a}\n\n{USAGE}")),
        }
    }
    let models = models.ok_or(format!("--models is required\n\n{USAGE}"))?;
    let beside = || std::env::current_exe().map(|p| p.with_file_name("tt-serve"));
    let server = match server {
        Some(s) => s,
        None => beside().map_err(|e| format!("finding tt-serve: {e}"))?,
    };
    if !server.is_file() {
        return Err(format!("{}: no such program", server.display()));
    }
    log::start(log);
    if key.is_none() && !bind.ip().is_loopback() {
        tracing::warn!("anyone who can reach {bind} is served: give an --api-key-file");
    }
    let stop = Stop::on_signals(Duration::from_secs(grace))?;
    let config = Config {
        models,
        server,
        inner,
        hold: Duration::from_secs(hold),
        silence: Duration::from_secs(15),
        reset,
    };
    let (mut routes, keeper) = switch(config, stop.clone())?;
    if let Some(key) = key {
        routes = service::guarded(routes, key);
    }
    serve(bind, routes, keeper, stop)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
