//! `cargo xtask silicon`: run the silicon suite one test per process, with a log
//! that survives the host dying.
//!
//! Every rule in here was paid for during Phase 1's bring-up
//! (`docs/learnings/silicon-operating-notes.md`):
//!
//! * **One test per process, one thread.** All gates share one physical card, and
//!   window allocation is global card state. Running them one at a time is also
//!   what identified the failing access when the host went down — the output of a
//!   whole-suite run died with the session.
//! * **A log `fsync`'d after every line, carrying `boot_id`.** A hard kill loses
//!   the journal's last minutes and unflushed file data, so the last `START` line
//!   without a matching `END` names the test that took the machine down, and a
//!   changed `boot_id` on the next run makes a reboot evidence rather than
//!   inference.
//! * **Stop at the first failure** unless told otherwise. A failing silicon gate
//!   may have left the card in a state the next gate should not inherit.
//!
//! The test binaries are built once and run directly, not through `cargo test`,
//! so a run does not rebuild between tests and the per-test timeout measures the
//! test rather than cargo.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::testrun::{build, list_all, run_one, Built, Verdict};
use crate::util::workspace_root;

mod bench;
mod lock;
mod log;
mod long;
mod reset;
mod smoke;

pub use bench::bench;
pub(crate) use bench::json_field;
use lock::{lock_guard, lock_guard_tests};
use log::claim_stamp;
pub(crate) use log::{boot_id, unix_secs, Log};
use long::LONG;
pub use reset::card_reset;
pub use smoke::SMOKE;

struct Opts {
    devices: Vec<u16>,
    filters: Vec<String>,
    include_ignored: bool,
    keep_going: bool,
    list_only: bool,
    release: bool,
    /// Extra `tt-tests` features for the build, beyond `silicon`.
    features: Vec<String>,
    timeout: Duration,
    /// `--timeout-secs` was given: it holds for every test, [`LONG`] included.
    timeout_given: bool,
    /// Run each test in burn-tt's profile mode (`TT_PROFILE`), each into a directory of its own.
    profile: bool,
    /// `--device all` was given.
    device_all: bool,
    /// `--dry-run`: select and check against the card lock, then stop before any card is touched.
    dry_run: bool,
}

fn parse(args: impl Iterator<Item = String>) -> Result<Opts, String> {
    let mut o = Opts {
        devices: vec![0],
        filters: Vec::new(),
        include_ignored: false,
        keep_going: false,
        list_only: false,
        release: false,
        features: Vec::new(),
        timeout: Duration::from_secs(120),
        timeout_given: false,
        profile: false,
        device_all: false,
        dry_run: false,
    };
    let mut smoke = false;
    let mut args = args.peekable();
    while let Some(a) = args.next() {
        let mut value = |name: &str| {
            args.next()
                .ok_or_else(|| format!("`{name}` needs a value\n\n{USAGE}"))
        };
        match a.as_str() {
            "--device" => {
                let v = value("--device")?;
                o.device_all = v == "all";
                o.devices = if v == "all" {
                    all_devices()?
                } else {
                    vec![v
                        .parse()
                        .map_err(|_| format!("`--device {v}`: expected a number or `all`"))?]
                };
            }
            "--filter" => o.filters.push(value("--filter")?),
            "--feature" => o.features.push(value("--feature")?),
            "--timeout-secs" => {
                let v = value("--timeout-secs")?;
                o.timeout = Duration::from_secs(
                    v.parse()
                        .map_err(|_| format!("`--timeout-secs {v}`: expected a number"))?,
                );
                o.timeout_given = true;
            }
            "--smoke" => smoke = true,
            "--include-ignored" => o.include_ignored = true,
            "--keep-going" => o.keep_going = true,
            "--list" => o.list_only = true,
            "--dry-run" => o.dry_run = true,
            "--release" => o.release = true,
            "--profile" => {
                // The profile mode needs firmware that can stamp (`tt-tests`'s `profile`).
                o.profile = true;
                o.features.push("profile".to_string());
            }
            "--help" | "-h" => return Err(USAGE.to_string()),
            other => return Err(format!("unknown option `{other}`\n\n{USAGE}")),
        }
    }
    if smoke {
        o.filters.extend(SMOKE.iter().map(|s| s.to_string()));
    }
    Ok(o)
}

pub const USAGE: &str = "\
usage: cargo xtask silicon [options]

  Runs only under the shared hosts' card lock (tt-lock.sh 0|1|all, which sets
  TT_LOCK_CARD); a listing (--list) needs none. Under a single card's lock it
  refuses another --device, --device all, a TT_TOPOLOGY naming another card, and
  any selected test that opens both cards (by its binary or name: mesh, two
  cards, Ethernet, tensor- and data-parallel); `cargo xtask card-reset` resets
  only the lock's cards.

  --device N|all        which /dev/tenstorrent/N to run against (default 0);
                        `all` runs the whole selection on each card in turn
  --filter S            run only tests whose `binary::test` name contains S;
                        repeatable, and the selection runs in filter order. S
                        selects from the binaries whose name contains its part
                        before `::` (only those are built); S whose part names
                        no binary selects from all of them
  --smoke               the everyday smoke test: burn-tt against burn-flex,
                        from single ops up to the reduced training runs
                        (adds the filters in `SMOKE`, after any given)
  --include-ignored     also run #[ignore] tests (the exploratory probes)
  --keep-going          do not stop at the first failure
  --timeout-secs N      per-test wall-clock limit (default 120; the few gates listed
                        in `LONG` get at least theirs unless this is given)
  --feature NAME        also build `tt-tests` with this feature (repeatable): the opt-in
                        experiment `ttinsn-experiment`
  --release             build the suite optimised; every timing worth quoting
                        comes from this, since the dev build is not a baseline
  --profile             run each test in burn-tt's profile mode (`TT_PROFILE`): where the
                        device's and the host's time goes, by Burn op, eager and traced,
                        written to target/silicon/profile/<stamp>/<test>/chip<N>/
  --dry-run             build and select, check the card lock covers the job,
                        and stop before any card is touched
  --list                print the selection and exit without touching a card";

/// Every card the driver has enumerated.
fn all_devices() -> Result<Vec<u16>, String> {
    let mut v: Vec<u16> = std::fs::read_dir("/dev/tenstorrent")
        .map_err(|e| format!("/dev/tenstorrent: {e}"))?
        .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
        .collect();
    v.sort();
    if v.is_empty() {
        return Err("no cards under /dev/tenstorrent".into());
    }
    Ok(v)
}

pub fn run(args: impl Iterator<Item = String>) -> Result<(), String> {
    let o = parse(args)?;
    let (_, results) = run_opts(&o)?;
    if results.iter().all(|r| r.2 == Verdict::Pass) {
        Ok(())
    } else {
        Err("silicon suite failed".into())
    }
}

/// What `cargo xtask bench` runs by default, in order: device-timed memory,
/// the core path, the Ethernet counter's own gate, then Ethernet -- which
/// needs that gate to have passed -- and the host link last.
pub const BENCH: &[&str] = &[
    "silicon_bench_memory::",
    "silicon_bench_path::",
    "silicon_eth_clock::",
    "silicon_bench_eth::",
    // F2: a hop and a two-card exchange driven by the E1s (`docs/guide/multi-card.md`).
    "silicon_bench_eth_hop::",
    "silicon_bench_mesh_exchange::",
    "silicon_perf::pcie_l1",
    "silicon_perf::pcie_dram",
    // `tt-mnist`'s training as the binary runs it (MNIST at both sizes, the transformer), beside
    // burn-flex: the scoreboard's rows went stale for three weeks without it.
    "bench_training::",
];

type Results = Vec<(u16, String, Verdict, PathBuf)>;

fn run_opts(o: &Opts) -> Result<(u64, Results), String> {
    let root = workspace_root();
    // Refuse a job its card lock does not cover before building anything (a listing needs no lock).
    let lock = std::env::var("TT_LOCK_CARD").ok();
    let topology = std::env::var("TT_TOPOLOGY").ok();
    if !o.list_only {
        lock_guard(
            lock.as_deref(),
            &o.devices,
            o.device_all,
            topology.as_deref(),
        )?;
    }
    let binaries = build(
        &root,
        o.release,
        &select(&o.features, &targets(&root, &o.filters)),
    )?;

    let mut selection = Vec::new();
    for (b, tests) in binaries.iter().zip(list_all(&binaries, o.include_ignored)?) {
        for test in tests {
            let full = format!("{}::{test}", b.name);
            selection.push((full, b.clone(), test));
        }
    }
    if !o.filters.is_empty() {
        // Filter order is run order, so a caller can say "Phase 2, then Phase 3"
        // and have the riskier group gate the next one.
        // A filter that matches nothing is a typo or a renamed test, and with
        // `--smoke` a stale preset entry; either way, say so rather than run less.
        let unmatched: Vec<&String> = o
            .filters
            .iter()
            .filter(|f| !selection.iter().any(|s| s.0.contains(f.as_str())))
            .collect();
        if !unmatched.is_empty() {
            return Err(format!("no test matches the filter(s) {unmatched:?}"));
        }
        let mut ordered = Vec::new();
        for f in &o.filters {
            for s in &selection {
                if s.0.contains(f.as_str()) && !ordered.iter().any(|o: &(String, _, _)| o.0 == s.0)
                {
                    ordered.push(s.clone());
                }
            }
        }
        selection = ordered;
    }
    if selection.is_empty() {
        return Err("no tests selected".into());
    }
    if o.list_only {
        for (full, _, _) in &selection {
            println!("{full}");
        }
        return Ok((0, Vec::new()));
    }

    let names: Vec<String> = selection.iter().map(|s| s.0.clone()).collect();
    lock_guard_tests(lock.as_deref(), &names)?;
    if o.dry_run {
        for full in &names {
            println!("would run on {:?}: {full}", o.devices);
        }
        println!(
            "dry run: the card lock (TT_LOCK_CARD={}) covers the job",
            lock.as_deref().unwrap_or("-")
        );
        return Ok((0, Vec::new()));
    }
    preflight(&o.devices)?;

    let dir = root.join("target/silicon");
    std::fs::create_dir_all(dir.join("out")).map_err(|e| format!("{}: {e}", dir.display()))?;
    let stamp = claim_stamp(&dir)?;
    let log_path = dir.join(format!("{stamp}.log"));
    let mut log = Log::open(&log_path)?;
    let boot = boot_id();
    println!("logging to {}", log_path.display());
    // A timing in the log is only comparable with one from the same profile.
    let profile = if o.release { "release" } else { "dev" };
    log.line(&format!("{} boot={boot} PROFILE {profile}", unix_secs()))?;

    let mut results = Vec::new();
    'cards: for &dev in &o.devices {
        for (full, bin, test) in &selection {
            if dev != 0 && card0_only(bin) {
                println!("dev{dev} SKIP    {full}: runs on card 0 only");
                continue;
            }
            log.line(&format!(
                "{} boot={boot} dev={dev} START {full}",
                unix_secs()
            ))?;
            let out_path = dir
                .join("out")
                .join(format!("{stamp}-dev{dev}-{}.txt", full.replace("::", "__")));
            let started = Instant::now();
            // `cargo test` runs a package's tests from its own directory.
            let mut env = vec![("TT_SILICON_DEVICE", dev.to_string())];
            if o.profile {
                let at = dir
                    .join("profile")
                    .join(stamp.to_string())
                    .join(full.replace("::", "__"));
                println!("dev{dev} profile {}", at.display());
                env.push(("TT_PROFILE", at.display().to_string()));
            }
            let timeout = match LONG.iter().find(|(name, _)| *name == full) {
                Some(&(_, secs)) if !o.timeout_given => o.timeout.max(Duration::from_secs(secs)),
                _ => o.timeout,
            };
            let verdict = run_one(&bin.exe, test, &bin.dir, &env, timeout, &out_path)?;
            let secs = started.elapsed().as_secs_f64();
            log.line(&format!(
                "{} boot={boot} dev={dev} END {full} {verdict} {secs:.2}s",
                unix_secs()
            ))?;
            println!("dev{dev} {verdict:<7} {secs:>7.2}s  {full}");
            let failed = verdict != Verdict::Pass;
            results.push((dev, full.clone(), verdict, out_path));
            if failed && !o.keep_going {
                break 'cards;
            }
        }
    }

    let failures: Vec<_> = results.iter().filter(|r| r.2 != Verdict::Pass).collect();
    println!(
        "\n{} run, {} passed, {} failed",
        results.len(),
        results.len() - failures.len(),
        failures.len()
    );
    for (dev, full, verdict, out) in &failures {
        println!("  dev{dev} {verdict} {full}\n    output: {}", out.display());
    }
    Ok((stamp, results))
}

/// The cargo selection for the silicon test binaries: `tt-tests` with its `silicon`
/// feature (and any experiment features the caller asked for), the Burn
/// conformance suite built for silicon too, whose smoke subset `SMOKE` lists, and
/// `tt-mnist`'s benchmarks; only the test binaries `targets` names, if it names any.
fn select(features: &[String], targets: &Option<Vec<String>>) -> Vec<String> {
    let features: Vec<String> = std::iter::once("silicon".to_string())
        .chain(features.iter().cloned())
        .map(|f| format!("tt-tests/{f}"))
        .chain(std::iter::once("burn-tt-conformance/silicon".to_string()))
        .collect();
    let mut select: Vec<String> = vec![
        "-p".into(),
        "tt-tests".into(),
        "-p".into(),
        "burn-tt-conformance".into(),
        // Its training benchmarks (`crates/tt-mnist/tests/bench_training.rs`, ignored: run by
        // `cargo xtask bench`), which run the `tt-mnist` binary cargo builds beside them.
        "-p".into(),
        "tt-mnist".into(),
        "--features".into(),
        features.join(","),
    ];
    for t in targets.iter().flatten() {
        select.extend(["--test".into(), t.clone()]);
    }
    select
}

/// The test binaries the filters can select from, so a filtered run builds only
/// those (linking all of them takes minutes). A filter selects from the binaries
/// whose name contains its first `::`-separated part. `None`, build everything,
/// when there are no filters or a filter's first part is in no binary's name: it
/// may be a test path, matched in any binary.
fn targets(root: &Path, filters: &[String]) -> Option<Vec<String>> {
    if filters.is_empty() {
        return None;
    }
    let names: Vec<String> = ["tt-tests", "burn-tt-conformance", "tt-mnist"]
        .iter()
        .flat_map(|c| std::fs::read_dir(root.join("crates").join(c).join("tests")).into_iter())
        .flatten()
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension()? == "rs").then_some(())?;
            Some(p.file_stem()?.to_str()?.to_string())
        })
        .collect();
    let mut want = std::collections::BTreeSet::new();
    for f in filters {
        let bin = f.split("::").next().unwrap_or_default();
        let hits: Vec<&String> = names.iter().filter(|n| n.contains(bin)).collect();
        if bin.is_empty() || hits.is_empty() {
            return None;
        }
        want.extend(hits.into_iter().cloned());
    }
    Some(want.into_iter().collect())
}

/// Binaries whose tests always run on card 0 (`TtDevice::default()`), whatever
/// `--device` says: running them on another card would test card 0 again.
fn card0_only(bin: &Built) -> bool {
    bin.dir.ends_with("burn-tt-conformance")
}

/// Refuse to start against a card that is not there, and say out loud whether the
/// ARC watchdog is armed.
pub(crate) fn preflight(devices: &[u16]) -> Result<(), String> {
    for d in devices {
        let p = format!("/dev/tenstorrent/{d}");
        if !Path::new(&p).exists() {
            return Err(format!("{p} does not exist"));
        }
    }
    let param = "/sys/module/tenstorrent/parameters/auto_reset_timeout";
    match std::fs::read_to_string(param).map(|v| v.trim().to_string()) {
        Ok(v) if v == "0" => {
            println!("auto_reset_timeout=0: a hung NoC wedges the card, not the host")
        }
        Ok(v) => println!(
            "note: auto_reset_timeout={v} -- the ARC watchdog is armed, so a hung NoC \
             resets the chip and drops the PCIe link"
        ),
        Err(e) => println!("note: cannot read {param} ({e})"),
    }
    Ok(())
}

#[cfg(test)]
mod lock_tests;
