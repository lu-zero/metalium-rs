//! `cargo xtask conformance`: Burn's own backend tests, run against `burn-tt`.
//!
//! The tests are upstream's (`vendor/burn-backend-tests`, `cargo xtask
//! fetch-burn-tests`), compiled by `crates/burn-tt-conformance`. This runs every
//! test in its own process, because the simulator is a once-per-process singleton
//! and one failed test must not poison the next, and compares the outcome with
//! `crates/burn-tt-conformance/expected-failures.toml`:
//!
//! * a test that fails and is not listed is a regression or a new finding;
//! * a test that passes and is listed is stale, so the list only shrinks;
//! * an entry whose test no longer exists is stale too;
//! * an entry in the `todo` category is untriaged.
//!
//! Every one of those fails the run. Passing is not the claim: matching the list
//! is, so the list is the record of what burn-tt does not do yet, with a reason.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::burn_tests;
use crate::pin;
use crate::silicon::{boot_id, preflight, unix_secs, Log};
use crate::testrun::{build, list, Built, Verdict};
use crate::util::workspace_root;

mod expected;
mod runner;

use expected::{expected_path, outcome, read_expected, write_expected, Group, Outcome};
use runner::{read_times, run_all, slowest_first, write_times, Ran};

pub const USAGE: &str = "\
usage: cargo xtask conformance [options]

  Builds crates/burn-tt-conformance and runs Burn's own backend tests against
  burn-tt on the simulator, one test per process, then compares the outcome with
  crates/burn-tt-conformance/expected-failures.toml. Needs `cargo xtask
  fetch-burn-tests` and `cargo xtask fetch-ttsim`.

  --suite NAME          run only this test binary (`tensor`, `autodiff`,
                        `autodiff_checkpointing`, `tensor_f16`, `autodiff_f16`,
                        `tensor_bf16`, `autodiff_bf16`); repeatable. The two
                        bf16 binaries run only with --silicon or --reference-flex
                        (ttsim refuses the BF16 narrowing)
  --filter S            run only tests whose `binary::test` name contains S;
                        repeatable. A filtered run does not check for stale entries
  --fusion              run on Fusion<TtBackend> (expected-failures-fusion.toml)
  --exact               matmuls accumulate in exact F32, in k order, on the SFPU
                        (TT_EXACT_MATMUL=1, `burn_tt::MatmulMode::Exact`) rather
                        than on the Matrix Unit: expected-failures-exact.toml,
                        and `-fusion-exact` with --fusion
  --accurate            matmuls run as integer slices with shared exponents on the
                        Matrix Unit at LoFi (TT_ACCURATE_MATMUL=1,
                        `burn_tt::MatmulMode::Accurate`): expected-failures-accurate.toml,
                        and `-fusion-accurate` with --fusion. Not with --exact
  --silicon             run on card 0 instead of ttsim: one test at a time (the card
                        lock refuses a second process), with the fsync'd log
                        target/silicon/<stamp>.log, against
                        expected-failures-silicon{-fusion}{-exact}{-accurate}.toml.
                        Does not need ttsim. Includes the bf16 suites
  --reference-flex      run the suite on burn-flex, on the host, instead of burn-tt:
                        the second implementation that tells a test a dtype cannot
                        pass from a burn-tt defect. Compares with no list; prints
                        the failures and exits 0
  --jobs N              processes at a time (default: the CPU count; 1 with --silicon)
  --timeout-secs N      per-test wall-clock limit (default 120; 600 with --silicon,
                        where the 300 to 500 LU tests take up to 355 s)
  --strict              TT_STRICT=1: a download or a staged matmul panics the test
  --release             build optimised; the simulator runs the same program
                        faster
  --update              rewrite the expected-failures file: drop entries that now
                        pass, and add new failures under a `todo` category to be
                        triaged by hand
  --list                print the selection and exit";

/// Which backend a conformance run drives. One lane, so the combinations the
/// flags used to allow (silicon and reference-flex together) are unrepresentable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    /// burn-tt on ttsim, the default.
    Sim,
    /// burn-tt on a card.
    Silicon,
    /// burn-flex on the host, as the reference oracle.
    ReferenceFlex,
}

/// The matmul accumulation contract a conformance run uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Matmul {
    Default,
    Exact,
    Accurate,
}

struct Opts {
    suites: Vec<String>,
    filters: Vec<String>,
    fusion: bool,
    matmul: Matmul,
    jobs: usize,
    timeout: Duration,
    strict: bool,
    release: bool,
    update: bool,
    list_only: bool,
    lane: Lane,
}

/// Test binaries that need the BF16 narrowing (PACR mode `0x105`), which ttsim refuses
/// (`docs/learnings/ttsim-divergence.md`, "BF16 late narrowing"). burn-tt runs them on
/// silicon only; burn-flex runs them anywhere.
const SILICON_ONLY_SUITES: &[&str] = &["tensor_bf16", "autodiff_bf16"];

fn parse(args: impl Iterator<Item = String>) -> Result<Opts, String> {
    let mut o = Opts {
        suites: Vec::new(),
        filters: Vec::new(),
        fusion: false,
        matmul: Matmul::Default,
        jobs: std::thread::available_parallelism().map_or(4, |n| n.get()),
        timeout: Duration::from_secs(120),
        strict: false,
        release: false,
        update: false,
        list_only: false,
        lane: Lane::Sim,
    };
    let (mut jobs_given, mut timeout_given) = (false, false);
    // Kept as raw flags until the checks below, so an invalid pair is refused
    // with the same message and in the same order as before.
    let (mut silicon, mut reference_flex) = (false, false);
    let (mut exact, mut accurate) = (false, false);
    let mut args = args;
    while let Some(a) = args.next() {
        let mut value = |name: &str| {
            args.next()
                .ok_or_else(|| format!("`{name}` needs a value\n\n{USAGE}"))
        };
        let number = |name: &str, v: String| {
            v.parse::<usize>()
                .ok()
                .filter(|n| *n > 0)
                .ok_or_else(|| format!("`{name} {v}`: expected a positive number"))
        };
        match a.as_str() {
            "--suite" => o.suites.push(value("--suite")?),
            "--filter" => o.filters.push(value("--filter")?),
            "--jobs" => {
                o.jobs = number("--jobs", value("--jobs")?)?;
                jobs_given = true;
            }
            "--timeout-secs" => {
                o.timeout =
                    Duration::from_secs(number("--timeout-secs", value("--timeout-secs")?)? as u64);
                timeout_given = true;
            }
            "--silicon" => silicon = true,
            "--reference-flex" => reference_flex = true,
            "--fusion" => o.fusion = true,
            "--exact" => exact = true,
            "--accurate" => accurate = true,
            "--strict" => o.strict = true,
            "--release" => o.release = true,
            "--update" => o.update = true,
            "--list" => o.list_only = true,
            "--help" | "-h" => return Err(USAGE.to_string()),
            other => return Err(format!("unknown option `{other}`\n\n{USAGE}")),
        }
    }
    if exact && accurate {
        return Err(format!(
            "`--exact` and `--accurate` are two matmul modes: choose one\n\n{USAGE}"
        ));
    }
    if silicon && reference_flex {
        return Err(format!(
            "`--silicon` runs burn-tt on the card and `--reference-flex` runs burn-flex on the host: choose one\n\n{USAGE}"
        ));
    }
    if reference_flex && (o.fusion || exact || accurate || o.update) {
        return Err(format!(
            "`--reference-flex` takes no burn-tt profile and keeps no list: not with `--fusion`, `--exact`, `--accurate` or `--update`\n\n{USAGE}"
        ));
    }
    if silicon {
        if jobs_given && o.jobs != 1 {
            return Err(format!(
                "`--silicon` runs one test at a time: the card lock refuses a second process\n\n{USAGE}"
            ));
        }
        o.jobs = 1;
        if !timeout_given {
            o.timeout = Duration::from_secs(600);
        }
    }
    o.matmul = if exact {
        Matmul::Exact
    } else if accurate {
        Matmul::Accurate
    } else {
        Matmul::Default
    };
    o.lane = if silicon {
        Lane::Silicon
    } else if reference_flex {
        Lane::ReferenceFlex
    } else {
        Lane::Sim
    };
    Ok(o)
}

pub fn run(args: impl Iterator<Item = String>) -> Result<(), String> {
    let o = parse(args)?;
    let root = workspace_root();

    let vendored = burn_tests::vendored_root();
    let got = burn_tests::digest(&vendored.join("tests")).map_err(|e| {
        format!("{e}\nThe Burn test suite is not in vendor/: run `cargo xtask fetch-burn-tests`.")
    })?;
    if got != pin::BURN_TESTS_CONTENT_SHA256 {
        return Err(format!(
            "{} hashes {got}, not the pinned {}. Run `cargo xtask fetch-burn-tests --force`.",
            vendored.display(),
            pin::BURN_TESTS_CONTENT_SHA256
        ));
    }
    let sim = format!("vendor/{}", pin::ttsim_single_chip_filename());
    if o.lane == Lane::Sim && !root.join(&sim).exists() {
        return Err(format!("{sim} is missing: run `cargo xtask fetch-ttsim`."));
    }
    if o.lane == Lane::Sim {
        if let Some(s) = o
            .suites
            .iter()
            .find(|s| SILICON_ONLY_SUITES.contains(&s.as_str()))
        {
            return Err(format!(
                "`{s}` needs the BF16 narrowing (PACR mode 0x105), which ttsim refuses \
                 (docs/learnings/ttsim-divergence.md, \"BF16 late narrowing\"): \
                 run it with `--silicon`, or on burn-flex with `--reference-flex`"
            ));
        }
    }

    let mut features = vec![match o.lane {
        Lane::Silicon => "burn-tt-conformance/silicon",
        Lane::ReferenceFlex => "burn-tt-conformance/reference-flex",
        Lane::Sim => "burn-tt-conformance/run",
    }];
    if o.fusion {
        features.push("burn-tt-conformance/fusion");
    }
    let select = vec![
        "-p".to_string(),
        "burn-tt-conformance".to_string(),
        "--features".to_string(),
        features.join(","),
    ];
    let binaries: Vec<Built> = build(&root, o.release, &select)?
        .into_iter()
        .filter(|b| o.suites.is_empty() || o.suites.contains(&b.name))
        // The default selection is the ttsim lane: the BF16 binaries wait for silicon.
        .filter(|b| {
            o.lane != Lane::Sim
                || !o.suites.is_empty()
                || !SILICON_ONLY_SUITES.contains(&b.name.as_str())
        })
        .collect();
    if let Some(unknown) = o
        .suites
        .iter()
        .find(|s| !binaries.iter().any(|b| &b.name == *s))
    {
        return Err(format!("no test binary named `{unknown}`"));
    }

    let mut selection: Vec<(String, Built, String)> = Vec::new();
    // Every test of the binaries built, selected or not, to tell an entry whose
    // test is gone from one a filter left out.
    let mut every: BTreeSet<String> = BTreeSet::new();
    for b in &binaries {
        for test in list(&b.exe, false)? {
            let full = format!("{}::{test}", b.name);
            every.insert(full.clone());
            if o.filters.is_empty() || o.filters.iter().any(|f| full.contains(f.as_str())) {
                selection.push((full, b.clone(), test));
            }
        }
    }
    if selection.is_empty() {
        return Err("no tests selected".into());
    }
    if o.list_only {
        for (full, _, _) in &selection {
            println!("{full}");
        }
        return Ok(());
    }

    // Preflight only now: `--list` above never touches a card.
    if o.lane == Lane::Silicon {
        preflight(&[0])?;
    }
    let expected_file = expected_path(&o);
    let mut groups = read_expected(&expected_file)?;
    let reasons: BTreeMap<String, (String, String)> = groups
        .iter()
        .flat_map(|g| {
            g.tests
                .iter()
                .map(|t| (t.clone(), (g.category.clone(), g.reason.clone())))
        })
        .collect();

    let stamp = unix_secs();
    let dir = root.join("target/conformance").join(stamp.to_string());
    fs::create_dir_all(dir.join("out")).map_err(|e| format!("{}: {e}", dir.display()))?;
    println!(
        "{} tests, {} at a time; outputs in {}",
        selection.len(),
        o.jobs,
        dir.display()
    );

    // The silicon lane keeps the runner's log, fsync'd per line: a line not on disk when
    // the host dies was never written. Its stamp is the run ID the docs cite.
    let log = if o.lane == Lane::Silicon {
        let silicon_dir = root.join("target/silicon");
        fs::create_dir_all(&silicon_dir).map_err(|e| format!("{}: {e}", silicon_dir.display()))?;
        let path = silicon_dir.join(format!("{stamp}.log"));
        let mut log = Log::open(&path)?;
        println!("silicon run {stamp}, logging to {}", path.display());
        let profile = if o.release { "release" } else { "dev" };
        log.line(&format!(
            "{stamp} boot={} PROFILE {profile} conformance",
            boot_id()
        ))?;
        Some(Mutex::new(log))
    } else {
        None
    };

    // The previous run of this lane's times put its slowest tests (the timeouts above
    // all) first, so they overlap the rest rather than leaving a tail.
    let lane = format!(
        "{}{}{}",
        features.join("+").replace('/', "_"),
        if o.matmul == Matmul::Exact {
            "+exact"
        } else {
            ""
        },
        if o.matmul == Matmul::Accurate {
            "+accurate"
        } else {
            ""
        }
    );
    let times_path = root
        .join("target/conformance")
        .join(format!("times-{lane}.tsv"));
    let order = slowest_first(&selection, &read_times(&times_path));

    let started = Instant::now();
    // A `slow` test's own limit, where it is longer than the run's.
    let limits: BTreeMap<String, Duration> = groups
        .iter()
        .filter_map(|g| g.timeout_secs.map(|s| (g, Duration::from_secs(s))))
        .flat_map(|(g, d)| g.tests.iter().map(move |t| (t.clone(), d.max(o.timeout))))
        .collect();
    let ran = run_all(
        &o,
        &selection,
        &order,
        &limits,
        &dir.join("out"),
        log.as_ref(),
    );
    let elapsed = started.elapsed();
    write_times(&times_path, &ran);

    if o.lane == Lane::ReferenceFlex {
        let failed: Vec<&Ran> = ran.iter().filter(|r| r.verdict != Verdict::Pass).collect();
        let mut summary = format!(
            "burn-flex reference: {} run, {} passed, {} failed\n",
            ran.len(),
            ran.len() - failed.len(),
            failed.len()
        );
        for r in &failed {
            summary.push_str(&format!("FAIL {} {}\n", r.verdict, r.full));
        }
        print!("{summary}");
        let _ = fs::write(dir.join("summary.txt"), &summary);
        println!("summary: {}", dir.join("summary.txt").display());
        return Ok(());
    }
    if o.lane == Lane::Silicon {
        println!("silicon run {stamp}");
    }

    let mut outcomes = Vec::new();
    for r in &ran {
        let listed = reasons.get(&r.full).map(|(category, _)| category.as_str());
        outcomes.push(outcome(r.verdict, listed));
    }
    let count = |want: Outcome| outcomes.iter().filter(|o| **o == want).count();

    // An entry whose test is gone: its binary was built and does not list it.
    let stale: Vec<&String> = reasons
        .keys()
        .filter(|t| {
            binaries
                .iter()
                .any(|b| t.strip_prefix(&format!("{}::", b.name)).is_some())
                && !every.contains(*t)
        })
        .collect();
    let todo: Vec<&String> = reasons
        .iter()
        .filter(|(_, (c, _))| c == "todo")
        .map(|(t, _)| t)
        .collect();

    let mut summary = String::new();
    let mut say = |s: String| {
        println!("{s}");
        summary.push_str(&s);
        summary.push('\n');
    };
    say(format!(
        "\n{} run in {:.0}s: {} passed, {} failed as expected, {} unexpected failures, {} unexpected passes",
        ran.len(),
        elapsed.as_secs_f64(),
        count(Outcome::Pass),
        count(Outcome::ExpectedFailure),
        count(Outcome::UnexpectedFailure),
        count(Outcome::UnexpectedPass),
    ));
    let mut by_category: BTreeMap<&str, usize> = BTreeMap::new();
    for (r, oc) in ran.iter().zip(&outcomes) {
        if *oc == Outcome::ExpectedFailure {
            *by_category.entry(reasons[&r.full].0.as_str()).or_default() += 1;
        }
    }
    for (c, n) in &by_category {
        say(format!("  expected failures, {c}: {n}"));
    }
    for (r, oc) in ran.iter().zip(&outcomes) {
        match oc {
            Outcome::UnexpectedFailure => say(format!(
                "UNEXPECTED {} {}\n    output: {}",
                r.verdict,
                r.full,
                r.out.display()
            )),
            Outcome::UnexpectedPass => say(format!(
                "UNEXPECTED PASS {} (listed as: {}); remove it from the expected-failures file",
                r.full, reasons[&r.full].1
            )),
            _ => {}
        }
    }
    for t in &stale {
        say(format!("STALE ENTRY {t}: no such test any more"));
    }
    if !todo.is_empty() {
        say(format!(
            "{} untriaged entries (category `todo`): give each a category and a reason",
            todo.len()
        ));
    }
    let _ = fs::write(dir.join("summary.txt"), &summary);

    if o.update {
        let now_passing: BTreeSet<&String> = ran
            .iter()
            .zip(&outcomes)
            .filter(|(_, oc)| **oc == Outcome::UnexpectedPass)
            .map(|(r, _)| &r.full)
            .collect();
        for g in &mut groups {
            g.tests
                .retain(|t| !now_passing.contains(t) && !stale.contains(&t));
        }
        let new: BTreeSet<String> = ran
            .iter()
            .zip(&outcomes)
            // A `slow` test that failed stays in its group, for a person to look at.
            .filter(|(r, oc)| **oc == Outcome::UnexpectedFailure && !reasons.contains_key(&r.full))
            .map(|(r, _)| r.full.clone())
            .collect();
        if !new.is_empty() {
            match groups.iter_mut().find(|g| g.category == "todo") {
                Some(g) => g.tests.extend(new),
                None => groups.push(Group {
                    category: "todo".into(),
                    reason: "TODO: not triaged yet".into(),
                    timeout_secs: None,
                    tests: new,
                }),
            }
        }
        write_expected(&expected_file, &groups)?;
        println!("rewrote {}", expected_file.display());
        return Ok(());
    }

    if count(Outcome::UnexpectedFailure) + count(Outcome::UnexpectedPass) + stale.len() > 0
        || !todo.is_empty()
    {
        return Err("the run does not match the expected-failures file".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
