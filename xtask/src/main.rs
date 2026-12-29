//! Build orchestration: fetching pinned specification inputs, generating the
//! tables `tt-isa` is built from, and the checks that keep those pins honest.
//!
//! Deliberately dependency-free — it shells out to `curl`, `sha256sum` and
//! `rustfmt` rather than pulling an HTTP stack, a hash crate and a formatter into
//! the workspace for a handful of calls.

use std::process::ExitCode;

mod bench_diff;
mod burn_coverage;
mod burn_tests;
mod card_links;
mod conformance;
mod fetch;
mod fw_size;
mod gen_burn;
mod gen_cfg;
mod gen_isa;
mod json;
mod pin;
mod pipeline_report;
mod plan;
mod plan_score;
mod profile;
mod profile_diff;
mod quality;
mod ship;
mod silicon;
mod spec;
mod testrun;
mod util;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let cmd = args.next();
    let result = match cmd.as_deref() {
        Some("fetch-ttsim") => fetch::fetch_ttsim(args.any(|a| a == "--force")),
        Some("check-no-sim-in-ship") => ship::check_no_sim_in_ship(),
        Some("check-no-flex-in-backend") => ship::check_no_flex_in_backend(),
        Some("check-quality") => quality::run(args),
        Some("gen-cfg") => gen_cfg::gen_cfg(args.any(|a| a == "--check")),
        Some("fetch-spec") => fetch::fetch_spec(args.any(|a| a == "--force")),
        Some("fetch-kmd") => fetch::fetch_kmd(args.any(|a| a == "--force")),
        Some("fetch-mnist") => fetch::fetch_mnist(args.any(|a| a == "--force")),
        Some("fetch-weights") => {
            let rest: Vec<String> = args.collect();
            let force = rest.iter().any(|a| a == "--force");
            let model = rest
                .iter()
                .position(|a| a == "--model")
                .and_then(|i| rest.get(i + 1))
                .map(String::as_str);
            fetch::fetch_weights(model, force)
        }
        Some("fetch-burn-tests") => fetch::fetch_burn_tests(args.any(|a| a == "--force")),
        Some("check-isa-sources") => gen_isa::check_sources(),
        Some("gen-isa") => gen_isa::generate(args.any(|a| a == "--check")),
        Some("gen-burn-ops") => gen_burn::generate(args.any(|a| a == "--check")),
        Some("burn-coverage") => burn_coverage::run(args.any(|a| a == "--check")),
        Some("silicon") => silicon::run(args),
        Some("conformance") => conformance::run(args),
        Some("bench") => silicon::bench(args),
        Some("card-reset" | "reset-cards") => silicon::card_reset(args),
        Some("bench-diff") => bench_diff::run(args),
        Some("plan") => plan::run(args),
        Some("plan-diff") => plan::diff(args),
        Some("plan-budget") => plan::budget(args),
        Some("plan-fit") => plan::fit(args),
        Some("plan-score") => plan_score::run(args),
        Some("plan-estimate") => plan::estimate(args),
        Some("profile") => profile::run(args),
        Some("profile-diff") => profile_diff::run(args),
        Some("fw-size") => fw_size::run(args),
        Some("pipeline-report") => pipeline_report::run(args),
        Some(other) => Err(format!("unknown task `{other}`\n\n{USAGE}")),
        None => Err(USAGE.to_string()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("xtask: {msg}");
            ExitCode::FAILURE
        }
    }
}

const USAGE: &str = "\
usage: cargo xtask <task>

tasks:
  fetch-ttsim [--force]   download the pinned libttsim builds into vendor/
  fetch-spec [--force]    download the pinned ISA specification tree into vendor/
                          and verify it against the pinned content digest
  fetch-kmd [--force]     download the pinned tt-kmd ioctl.h into vendor/; this is
                          the driver ABI tt-kmd binds, not a specification
  fetch-mnist [--force]   download MNIST into vendor/mnist/, decompressed and
                          verified against the pinned hashes; the Phase 7
                          training gate reads it
  fetch-weights [--model <name>] [--force]
                          download the pinned pretrained weights (resnet18,
                          vit-tiny, smollm2-135m, smollm2-1.7b-instruct) and test
                          images (images) into vendor/weights/<name>/ and verify
                          each against its pinned length and SHA-256; tt-models
                          reads them. The larger checkpoints (qwen3.5-4b,
                          nemotron-3.5-bolt-e4b, moss-image-base,
                          inkling-2-mini, qwen4-35b-a3b, muse-glimmer-1.5) are
                          fetched only when named with --model
  fetch-burn-tests [--force]
                          download Burn's backend test suite (the pinned tag's
                          crates/burn-backend-tests/tests) into
                          vendor/burn-backend-tests/ and verify it against the
                          pinned content digest; burn-tt-conformance runs it
  gen-cfg [--check]      regenerate tt-isa's backend-configuration field table
                          from the pinned cfg_defines.h; --check fails if the
                          committed file is out of date rather than rewriting it
  gen-isa [--check]       regenerate tt-isa's instruction table from the pinned
                          Bits32.py, cross-checked against the specification's
                          syntax blocks; --check fails if the committed file is
                          out of date rather than rewriting it
  gen-burn-ops [--check]
                          regenerate burn-tt's native dispatch and unsupported
                          operations from the pinned burn-backend source;
                          --check fails if the committed file is out of date
  burn-coverage [--check]
                          regenerate docs/guide/burn-op-coverage.md: each Burn
                          trait method native, composed or unsupported, with a
                          disposition for every unsupported one; --check also
                          fails on a missing or stale disposition
  check-isa-sources       parse the pinned Bits32.py and report what it holds,
                          without generating anything
  check-no-flex-in-backend assert burn-tt has no Flex dependency, including tests
  check-no-sim-in-ship    assert tt-ttsim is absent from shippable dependency graphs
  check-quality [--tighten | --list [<crate>]...]
                          each crate's lint allowances, environment reads, panics,
                          undocumented unsafe and file lengths against the ceilings in
                          xtask/quality-ratchet.toml, and dead references in the
                          documentation; `cargo xtask check-quality --help`
  silicon [options]       run the silicon suite one test per process, with an
                          fsync'd log; `cargo xtask silicon --help` for options
  conformance [options]   Burn's own backend tests against burn-tt on the simulator,
                          one test per process, compared with the expected-failures
                          list; `cargo xtask conformance --help` for options
  bench [options]         the firmware benchmarks on silicon (release, ignored
                          tests included), collected into target/silicon/bench/;
                          `cargo xtask bench --help`
  card-reset [--dry-run]  reset the cards the job's card lock holds (TT_LOCK_PCI,
                          set by tt-lock.sh 0|1|all) and no other, in one tt-smi call;
                          under the lock of both, then check that their links' four
                          ends expect TT-link sequence 0 (resets again, at most twice)
  bench-diff <before.jsonl> <after.jsonl>
                          two bench collections side by side, each result's
                          ratio and whether it moved past its own spread
  plan --filter <test> [options]
                          build a model's traces on dummy cards (tt-dummy), no
                          card touched, and write each trace's ops, footprint and
                          digest to target/plan/<run>/; `cargo xtask plan --help`
  plan-diff <before> <after>
                          two plans op by op, then each trace's totals
  plan-budget [--config <name>]...
                          plan each configuration of xtask/trace-budgets.tsv and
                          check its traces' size against the limits there
  plan-fit --plan <dir> --profile <dir>
                          fit a plan's cost estimate to a card profile's ops.tsv
  plan-score --plan <dir> --profile <dir>
                          how far a plan's estimates are from a card's profile,
                          by class of op; --misses: the changes past estimates
                          got wrong, and whether a model does better
  plan-estimate --cost <file> <plan>...
                          plans' traces estimated with a plan-fit file, side by side
  profile-diff <A dir> <B dir>
                          two TT_PROFILE profiles, trace by trace: the time a
                          replay takes with the time before it, where the
                          difference sits, and the ops replaced or changed
  fw-size [options]       each firmware image's bytes against its slot in every
                          shipped feature set, and the B mover's hot path;
                          `cargo xtask fw-size --help`
  pipeline-report <profile dir> [options]
                          a decode step's products unit against unit from a
                          TT_PROFILE_DETAIL=pipeline profile: slowest and mean
                          unit, an even and a rate-weighted re-deal, and what
                          explains the spread; `cargo xtask pipeline-report --help`";
