//! `tt-serve`: serve one model on one card, or on two, behind OpenAI's API.
//!
//! ```text
//! cargo run -p tt-serve --release -- --model smollm2-1.7b-instruct
//! cargo run -p tt-serve --release -- --model inkling-2-mini --layout tp:0,1
//! cargo run -p tt-serve --release -- --model qwen4-35b-a3b
//! cargo run -p tt-serve --release -- --model muse-glimmer-1.5 --slots 4 --context 256k
//! ```

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use burn_tt::LayoutSpec;
use tracing::{error, info, warn};
use tt_models::quant::Format;
use tt_serve::api::{open, router, AppState, Open};
use tt_serve::models::{self, EngineConfig, Model};
use tt_serve::slots::Policy;
use tt_serve::stop::{Phase, Stop};
use tt_serve::text::Text;
use tt_serve::watch::{Limits, Watch};
use tt_serve::{log, record, service};

const USAGE: &str = "\
tt-serve: an OpenAI-compatible server for a model on Blackhole cards

USAGE:
  tt-serve --model <name> [options]

OPTIONS:
  --model <name>       smollm2-1.7b-instruct, qwen3.5-4b, inkling-2-mini, qwen4-35b-a3b or
                       muse-glimmer-1.5 (its checkpoint and tokenizer from `cargo xtask
                       fetch-weights --model <name>`)
  --layout <cards>     a card (`0`, the default), two computing as one (`tp:0,1`), or some of the
                       layers on each of two or more (`pipeline:0,1`: qwen4's default, and only
                       qwen4's). Also `--topology`
  --context <n>        the context in tokens, which a prompt and its reply share: `9216`, `32k`,
                       `1m` (k is 1024); rounded to whole prompt chunks. The default is
                       smollm2/qwen3.5 4096, inkling 2048, qwen4 9216, glimmer 256k. A
                       longer one takes more card memory and makes every token slower. Also
                       `--max-len`
  --chunks <a,b,..>    prompt chunk sizes (default: the cache's, Shapes::for_cache; 32 on two
                       cards; inkling 8; qwen4 64,256,1024, and 1024 alone past a
                       context of 24k, where the others may not fit; glimmer 128,960)
  --experts <format>   inkling's experts: bfp8 (the default, two cards) or bfp4
  --quantized <dir>    muse-glimmer's matrices in fewer bits, as `tt-quant export` wrote them there: less
                       memory and a faster token for some accuracy, which is said at the start
                       (default: BFP8 throughout)
  --slots <n>          requests decoded at once, each with the whole context (muse-glimmer: 4;
                       qwen4: 1, or more where the cards' memory holds a context each and one
                       more; the other models serve one at a time)
  --decode-share <x>   the share of the cards' time replies keep while a prompt is read, 0 to 0.9
                       (0.5; with several slots)
  --keep <GB>          each card's memory for earlier conversations, so that several taking turns
                       each go on from their own (default: what is free, less 2 GB; 0: only the last
                       one; one request at a time and not `tp:`)
  --keep-host <GB>     the host's memory for them as well, taken as they come: what the cards have no more
                       room for comes back from there instead of being read again (default: a quarter
                       of what is available at the start; 0: none; not `tp:`, but for muse-glimmer)
  --guess <on|off|n>   guess a request's next tokens and have the model check them, n tokens a pass: the
                       model's own choices in fewer passes (on for qwen4, by its own layer for it, 2 GB
                       on one card; and for muse-glimmer, by its draft model: 8 a pass, or 4 or 16;
                       `fetch-weights --model muse-glimmer-1.5-assistant`)
  --bind <addr>        the address to listen on (default 127.0.0.1:8000)
  --grace <seconds>    how long replies under way may go on once the server is stopped (Ctrl-C or
                       SIGTERM; default 30); a second signal ends them at once
  --queue <n>          requests that may wait for their first token at once (32); one more is told to
                       try again later (429)
  --reply <n>          the longest reply, in tokens, of a request that does not say (32768)
  --same-calls <n>     refuse a request whose agent has made the same calls n times in a row with the
                       same results (default: only say so in the log)
  --api-key-file <f>   a file with the key that clients have to give, as OpenAI's or Anthropic's do;
                       without it anyone who can reach the address is served
  --record <dir>       keep every request and its reply there, all that they say, for
                       `tt-serve-replay`; files only you can read (default: nothing is kept)
  --log <what>         what is said on standard error: error, warn (requests refused, and why), info (the
                       default: how each reply ended as well), debug (each request as it comes, without
                       its text) or trace (its text too); or levels by module, tt_serve::log=trace
  --weights <dir>      where the checkpoints are, a directory each (default: this repository's
                       vendor/weights)
  --config <file>      these options from a TOML file, `context = \"128k\"` for `--context 128k`; one
                       given here as well counts
  --check              say what is missing to start with these options, and end: the checkpoint's
                       files, the cards' devices, the address
  --help               this text
";

/// `--guess`.
enum Guess {
    Default,
    On,
    Off,
    By(usize),
}

struct Args {
    config: EngineConfig,
    bind: SocketAddr,
    grace: Duration,
    limits: Limits,
    /// The key its clients have to give.
    key: Option<String>,
    /// Where requests and replies are kept.
    record: Option<PathBuf>,
    log: log::Filter,
    /// Only say whether it could start.
    check: bool,
}

/// A count of tokens: `9216`, `32k` or `1m`, in units of 1,024 and 1,048,576.
fn tokens(s: &str) -> Option<usize> {
    let s = s.trim().to_ascii_lowercase();
    let (n, unit) = if let Some(n) = s.strip_suffix('k') {
        (n, 1 << 10)
    } else if let Some(n) = s.strip_suffix('m') {
        (n, 1 << 20)
    } else {
        (s.as_str(), 1)
    };
    n.parse::<usize>().ok()?.checked_mul(unit)
}

fn parse(args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut args = service::with_file(args.collect())?.into_iter();
    let mut model = None;
    let mut layout = None;
    let mut max_len = None;
    let mut chunks = None;
    let mut experts = Format::Bfp8;
    let mut quantized = None;
    let mut slots = None;
    let (mut keep, mut keep_host) = (None, None);
    let mut guess = Guess::Default;
    let mut policy = Policy::default();
    let mut bind: SocketAddr = "127.0.0.1:8000".parse().expect("a literal address");
    let mut grace = Duration::from_secs(30);
    let mut limits = Limits::default();
    let mut key = None;
    let mut record = None;
    let mut log = log::Filter::default();
    let mut check = false;
    let mut weights = None;
    let list = |v: &str| -> Result<Vec<usize>, String> {
        v.split(',')
            .map(|s| {
                s.trim()
                    .parse()
                    .map_err(|_| format!("`{v}`: a list of sizes"))
            })
            .collect()
    };
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "--model" => {
                let v = value()?;
                model = Some(Model::from_name(&v).ok_or_else(|| {
                    let known: Vec<_> = Model::ALL.iter().map(|m| m.name()).collect();
                    format!("no model `{v}`; served: {}", known.join(", "))
                })?);
            }
            "--layout" | "--topology" => {
                layout = Some(LayoutSpec::parse(&value()?).map_err(|e| e.to_string())?);
            }
            "--context" | "--max-len" => {
                let v = value()?;
                max_len = Some(tokens(&v).ok_or_else(|| format!("{a} {v}: e.g. 9216 or 32k"))?);
            }
            "--chunks" => chunks = Some(list(&value()?)?),
            "--experts" => {
                experts = match value()?.as_str() {
                    "bfp8" => Format::Bfp8,
                    "bfp4" => Format::Bfp4,
                    v => return Err(format!("--experts {v}: bfp8 or bfp4")),
                }
            }
            "--quantized" => quantized = Some(PathBuf::from(value()?)),
            "--slots" => {
                let v = value()?;
                slots = Some(v.parse().map_err(|_| format!("--slots {v}: a count"))?);
            }
            "--decode-share" => {
                let v = value()?;
                let share = v
                    .parse()
                    .map_err(|_| format!("--decode-share {v}: 0 to 0.9"))?;
                policy = Policy::new(share)?;
            }
            "--keep" | "--keep-host" => {
                let v = value()?;
                let gb = v
                    .parse::<f64>()
                    .ok()
                    .filter(|gb| (0.0..=1024.0).contains(gb));
                let gb = gb.ok_or_else(|| format!("{a} {v}: gigabytes"))?;
                let bytes = Some((gb * 1e9) as u64);
                match a.as_str() {
                    "--keep" => keep = bytes,
                    _ => keep_host = bytes,
                }
            }
            "--guess" => {
                let v = value()?;
                guess = match v.as_str() {
                    "on" => Guess::On,
                    "off" => Guess::Off,
                    n => Guess::By(
                        n.parse()
                            .map_err(|_| format!("--guess {v}: on, off or a count"))?,
                    ),
                }
            }
            "--bind" => {
                let v = value()?;
                bind = v
                    .parse()
                    .map_err(|_| format!("--bind {v}: an address and port"))?;
            }
            "--grace" => {
                let v = value()?;
                let secs = v
                    .parse()
                    .map_err(|_| format!("--grace {v}: whole seconds"))?;
                grace = Duration::from_secs(secs);
            }
            "--queue" | "--reply" | "--same-calls" => {
                let v = value()?;
                let n = v.parse().ok().filter(|&n: &usize| n > 0);
                let n = n.ok_or_else(|| format!("{a} {v}: a count, at least 1"))?;
                match a.as_str() {
                    "--queue" => limits.waiting = n,
                    "--reply" => limits.reply = n,
                    _ => limits.same_calls = Some(n),
                }
            }
            "--api-key-file" => key = Some(service::key(Path::new(&value()?))?),
            "--record" => record = Some(PathBuf::from(value()?)),
            "--log" => log = value()?.parse().map_err(|e| format!("--log {e}"))?,
            "--weights" => {
                let dir = PathBuf::from(value()?);
                if !dir.is_dir() {
                    return Err(format!("--weights {}: no such directory", dir.display()));
                }
                weights = Some(dir);
            }
            "--check" => check = true,
            "--help" | "-h" => return Err(String::new()),
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    let model = model.ok_or("--model is required")?;
    if let Some(dir) = weights {
        tt_models::load::set_weights_dir(dir);
    }
    let layout = layout.unwrap_or_else(|| model.default_layout());
    let asked = max_len.unwrap_or(model.default_max_len());
    let chunks = chunks.or_else(|| model.default_chunks(&layout, asked));
    let block = match guess {
        Guess::Default => model.blocks().first().copied(),
        Guess::On => Some(model.blocks().first().copied().unwrap_or(0)),
        Guess::Off => None,
        Guess::By(n) => Some(n),
    };
    let config = EngineConfig {
        model,
        layout,
        max_len: asked,
        chunks,
        experts,
        quantized,
        slots: slots.unwrap_or(model.default_slots()),
        policy,
        keep,
        keep_host,
        guess: block,
    }
    .with_whole_chunks();
    config.check()?;
    if config.max_len != asked {
        eprintln!(
            "tt-serve: a context of {asked} rounded up to {} tokens, whole prompt chunks",
            config.max_len
        );
    }
    Ok(Args {
        config,
        bind,
        grace,
        limits,
        key,
        record,
        log,
        check,
    })
}

fn main() {
    let args = match parse(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("error: {e}\n");
            }
            eprint!("{USAGE}");
            std::process::exit(match e.is_empty() {
                true => 0,
                false => tt_serve::service::NOT_STARTED,
            });
        }
    };
    log::start(args.log.clone());
    if let Err(e) = run(args) {
        let (Failed::Before(why) | Failed::Cards(why)) = &e;
        error!("{why}");
        std::process::exit(match e {
            Failed::Before(_) => tt_serve::service::NOT_STARTED,
            Failed::Cards(_) => 1,
        });
    }
}

/// Why it ended: before it opened a card, or after, when they may need a reset.
enum Failed {
    Before(String),
    Cards(String),
}

impl From<String> for Failed {
    fn from(e: String) -> Self {
        Self::Before(e)
    }
}

fn run(args: Args) -> Result<(), Failed> {
    let model = args.config.model;
    // The text first: a missing tokenizer is found before minutes of loading.
    let text = Text::open(&model.dir(), model.family()).map_err(|e| {
        format!(
            "{e} (fetch it with `cargo xtask fetch-weights --model {}`)",
            model.name()
        )
    })?;
    if args.check {
        let missing = service::missing(&model.dir(), &args.config.layout.cards, args.bind);
        return match missing.is_empty() {
            true => {
                info!("nothing is missing to serve {}", model.name());
                Ok(())
            }
            false => Err(missing.join("\nerror: ").into()),
        };
    }
    if args.key.is_none() && !args.bind.ip().is_loopback() {
        warn!(
            "anyone who can reach {} is served: give an --api-key-file",
            args.bind
        );
    }
    info!(
        "loading {} on {:?}, {} positions",
        model.name(),
        args.config.layout,
        args.config.max_len
    );
    if let Some(q) = args.config.quantized()? {
        let goal = q.goal.unwrap_or_else(|| "no goal recorded".into());
        let kept = q.kept.map_or_else(String::new, |k| {
            format!(
                "; on text it was not made with, its likeliest token is the original's {:.1}% of the time, PCC {:.4}",
                100.0 * k.top1,
                k.pcc
            )
        });
        info!("with matrices in fewer bits ({goal}{kept})");
    }
    let stop = Stop::on_signals(args.grace)?;
    // Before the minutes of loading: an address in use is found now, and clients are told to wait.
    let open = open(args.bind, stop.clone(), model.name())?;
    // Beside the checkpoints: as much is read of both at a start, so what is fast enough for one is for
    // the other. Not inside the model's own directory, whose files are the checkpoint's.
    if let Some(weights) = model.dir().parent() {
        burn_tt::snapshot::on_by_default(&weights.join(".trace-snapshots"));
    }
    let held = service::in_use(&args.config.layout.cards);
    if !held.is_empty() {
        return Err(held.join("\nerror: ").into());
    }
    serve(args, text, open, stop).map_err(Failed::Cards)
}

/// Load the model, and serve it until the stop.
fn serve(args: Args, text: Text, open: Open, stop: Stop) -> Result<(), String> {
    let (model, slots) = (args.config.model, args.config.slots);
    let engine = match models::start(args.config, &stop) {
        Err(e) if stop.phase() >= Phase::Stopping => {
            info!("stopped before it served: {e}");
            return Ok(());
        }
        started => started?,
    };
    if stop.phase() >= Phase::Stopping {
        drop(engine.jobs);
        let ended = engine.thread.join();
        return ended
            .map_err(|_| "the engine thread panicked: the cards may need a reset".to_string())?;
    }
    info!(
        "loaded in {:.1} s, traces built in {:.1} s, {} positions",
        engine.ready.load_secs, engine.ready.build_secs, engine.ready.max_len
    );
    // Where that went, stage by stage and trace by trace.
    info!("{}", burn_tt::startup::report());
    if engine.ready.kept + engine.ready.kept_host > 0 {
        info!(
            "room for {} tokens of earlier conversations on the cards, {} in the host's memory",
            engine.ready.kept, engine.ready.kept_host
        );
    }
    // Now that this setup's own are in use.
    burn_tt::snapshot::prune();
    // Several slots are sampled by the host, from logits read back.
    if model != Model::MuseGlimmer1_5 && slots == 1 {
        info!(
            "the first sampled token after each decode length captures its choice \
             once (~0.6 s on inkling-2-mini over two cards); after that a sampled token costs \
             ~1-5 ms more than a greedy one (crates/tt-serve/README.md)"
        );
    }
    if engine.ready.chooses_again {
        // Made now, not while the first request waits.
        text.grammars().transpose().map_err(|e| e.to_string())?;
    }
    let state = Arc::new(AppState {
        model: model.name().to_owned(),
        text,
        jobs: engine.jobs,
        max_len: engine.ready.max_len,
        chooses_again: engine.ready.chooses_again,
        created: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
        stop,
        watch: Watch::new(args.limits),
    });
    let mut routes = router(state);
    if let Some(dir) = &args.record {
        info!("every request and reply is kept in {}", dir.display());
        routes = record::recorded(routes, dir)?;
    }
    if let Some(key) = args.key {
        routes = service::guarded(routes, key);
    }
    open.serve(routes, engine.thread)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_context_is_read_in_tokens_k_or_m() {
        assert_eq!(tokens("9216"), Some(9216));
        assert_eq!(tokens("32k"), Some(32_768));
        assert_eq!(tokens("1M"), Some(1_048_576));
        for bad in ["", "k", "1.5k", "-1", "32kb", "18446744073709551615k"] {
            assert_eq!(tokens(bad), None, "{bad}");
        }
    }

    #[test]
    fn the_command_line_counts_over_the_file() {
        let path = std::env::temp_dir().join(format!("tt-serve-{}.toml", std::process::id()));
        std::fs::write(
            &path,
            "model = \"qwen4-35b-a3b\"\ncontext = \"128k\"\ngrace = 7\n",
        )
        .unwrap();
        let file = path.display();
        let read = |a: String| parse(a.split_whitespace().map(String::from));
        let a = read(format!("--config {file}")).ok().unwrap();
        assert_eq!((a.config.max_len, a.grace.as_secs()), (131_072, 7));
        let a = read(format!("--context 32k --config {file} --check"))
            .ok()
            .unwrap();
        assert_eq!((a.config.max_len, a.check), (32_768, true));
        std::fs::write(&path, "contxt = 5\n").unwrap();
        let e = read(format!("--config {file}")).err().unwrap();
        assert!(e.contains("contxt"), "{e}");
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_context_becomes_whole_chunks_and_is_refused_past_the_model_s() {
        let read = |a: &str| parse(a.split(' ').map(String::from));
        let of = |a: &str| read(a).ok().map(|a| a.config.max_len);
        assert_eq!(of("--model qwen4-35b-a3b"), Some(9216));
        assert_eq!(of("--model qwen4-35b-a3b --context 10000"), Some(10_240));
        assert_eq!(of("--model qwen4-35b-a3b --max-len 32k"), Some(32_768));
        let chunks = |a: &str| read(a).ok().and_then(|a| a.config.chunks);
        let all = Some(vec![64, 256, 1024]);
        assert_eq!(chunks("--model qwen4-35b-a3b"), all);
        assert_eq!(chunks("--model qwen4-35b-a3b --context 24k"), all);
        // The order of the arguments does not matter, and a given `--chunks` is kept.
        assert_eq!(
            chunks("--context 128k --model qwen4-35b-a3b"),
            Some(vec![1024])
        );
        assert_eq!(
            chunks("--model qwen4-35b-a3b --chunks 64 --context 128k"),
            Some(vec![64])
        );
        assert!(read("--model qwen4-35b-a3b --context 2m").is_err());
        assert!(read("--model smollm2-1.7b-instruct --context 16k").is_err());
    }
}
