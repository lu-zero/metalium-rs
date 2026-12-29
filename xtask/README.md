# xtask

Build and test tooling, run as `cargo xtask <task>` (an alias in `.cargo/config.toml`). Development only and without
dependencies: it shells out to `curl`, `sha256sum`, `rustfmt` and `cargo`. `cargo xtask` with no task lists them, and
`--help` after a task that takes options describes them.

## Pinned inputs

Every input is pinned in `PINS.toml` by revision and hash, checked on arrival and kept in `vendor/`. `--force` fetches
again.

| Task | Fetches |
|---|---|
| `fetch-ttsim` | This host's `libttsim_bh*.so`, for one, two and four chips. |
| `fetch-spec` | The tt-isa-documentation tree: the generators and the specification oracles read it. |
| `fetch-kmd` | tt-kmd's `ioctl.h`, the driver ABI that `tt-kmd` binds. |
| `fetch-mnist` | MNIST, for `tt-mnist` and the training gates. |
| `fetch-burn-tests` | Burn's backend tests, for `conformance`. |
| `fetch-weights [--model NAME]` | Model weights and tokenizers into `vendor/weights/<name>/`. Without a name: `resnet18`, `vit-tiny`, `smollm2-135m`, `smollm2-1.7b-instruct` and the test `images`. Only by name: `qwen3.5-4b`, `nemotron-3.5-bolt-e4b`, `moss-image-base`, `inkling-2-mini`, `qwen4-35b-a3b`, `muse-glimmer-1.5`. |

## Generators and checks

With `--check` a generator fails if the committed file is stale, and writes nothing. CI runs the checks. Never edit an
output.

| Task | Output, or what it checks |
|---|---|
| `gen-cfg` | `crates/tt-isa/src/cfg/generated.rs`, from the pinned `cfg_defines.h`. |
| `gen-isa` | `crates/tt-isa/src/isa/generated.rs`, from the specification's `Bits32.py`, cross-checked against its syntax blocks, plus the measured Blackhole layouts in `src/gen_isa/Bits32_BH.py`. |
| `gen-burn-ops` | `crates/burn-tt/src/generated/ops.rs`: native dispatch for `OVERRIDDEN` in `src/gen_burn.rs`, a refusal for the rest, Burn's composing defaults left alone. |
| `burn-coverage` | [`docs/guide/burn-op-coverage.md`](../docs/guide/burn-op-coverage.md). `--check` also fails on an unsupported method without a reason in `src/burn_coverage.rs`, or a stale one. |
| `check-isa-sources` | Parses `Bits32.py` and reports what it holds. |
| `check-no-sim-in-ship` | No `SHIPPABLE` crate (`src/ship.rs`) reaches the simulator, burn-flex (`tt-mnist` is exempt) or a dev-only feature (`dev-lock`, `ttinsn-experiment`), and every workspace crate is classified. |
| `check-quality` | Each crate's Clippy allowances, functions with too many arguments, environment reads and `unwrap` outside tests, `expect` and panics where a request, a file or the hardware can be at fault, undocumented `unsafe` and files over 2,500 lines against the ceilings in `quality-ratchet.toml`; that `tt-isa` and `tt-firmware` have no external dependency; and that every relative link, anchor and file name in backticks in the tracked Markdown leads somewhere. `--list [CRATE]` prints every hit, `--tighten` lowers the ceilings to the present counts and never raises one. `--help` defines each count. |
| `check-no-flex-in-backend` | `burn-tt` has no Flex dependency, its tests included. |

## Running on cards

| Task | What it does |
|---|---|
| `silicon` | The tests of `tt-tests`, `tt-mnist` and `burn-tt-conformance` on a card, one per process. |
| `bench` | The benchmarks: `silicon` with `--release --include-ignored`, a 900 s limit and the `BENCH` selection in `src/silicon.rs` unless `--filter` is given. Each `BENCH {json}` line is collected into `target/silicon/bench/<stamp>.jsonl` and `.md`. |
| `bench-diff <before.jsonl> <after.jsonl>` | Two collections side by side: the ratio, and whether it moved past its own spread. |
| `conformance` | Burn's own backend tests, on ttsim or a card: [its README](../crates/burn-tt-conformance/README.md). |
| `card-reset [--dry-run]` | Resets the cards the lock holds, in one `tt-smi` call. With both cards it then checks the Ethernet links and resets again, at most twice, if they are out of step. |

```bash
cargo xtask silicon --release --device 0 --filter step28_division
cargo xtask silicon --smoke --release --device 0
```

| Option of `silicon` | Meaning |
|---|---|
| `--device N\|all` | The card (default 0). `all` runs the selection on each card in turn, which only multi-card work needs. |
| `--filter S` | Tests whose `binary::test` name contains `S`; repeatable, run in that order. A filter that matches nothing fails the run. |
| `--smoke` | Adds the `SMOKE` filters of `src/silicon/smoke.rs`: the everyday check of burn-tt against burn-flex, and the only routine run of the model workloads. |
| `--include-ignored` | Also runs `#[ignore]` probes. |
| `--keep-going` | Continues after a failure. The default is to stop, because a failed gate may leave the card in a bad state. |
| `--timeout-secs N` | The limit of a test (120 s). Without it, the gates in `LONG` have their own. |
| `--feature NAME` | Also builds `tt-tests` with this feature; repeatable. |
| `--profile` | Runs each test in profile mode, into `target/silicon/profile/<stamp>/<test>/chip<N>/`. |
| `--release` | Quote timings only from this. |
| `--list` | Prints the selection and touches no card. |
| `--dry-run` | Builds, selects and checks the card lock, then stops. |

**The log**, `target/silicon/<stamp>.log`, is fsync'd after every line and carries the host's `boot_id`; each test's
output is in `target/silicon/out/`. After a crash, the last `START` without an `END` names the test that caused it,
and a changed `boot_id` proves a reboot. The stamp is the run id that documents quote. More on handling cards:
[silicon-operating-notes.md](../docs/learnings/silicon-operating-notes.md).

**The card lock.** `silicon` and `bench` refuse to run without a lock on the cards they use, except to `--list`. A
wrapper that takes the lock runs the command with `TT_LOCK_CARD` (`0`, `1` or `all`) and `TT_LOCK_PCI` (the PCI
addresses, for `card-reset`) set. The wrapper is the host's own (`tt-lock.sh 0|1|all cmd...`), not part of this
repository. Under `0` or `1` the other card may be busy, so xtask refuses another `--device`, `--device all`, a
`TT_TOPOLOGY` that names the other card, and tests known to open both (`TWO_CARD_BINARIES` and `TWO_CARD_WORDS` in
`src/silicon/lock.rs`). A test those names miss is refused when it opens the other card, by `tt-kmd`'s development feature
`dev-lock`.

## Performance tools

None of these touches a card. How to use them is in [profiling.md](../docs/learnings/profiling.md).

| Task | What it answers |
|---|---|
| `profile ls\|show\|top\|op\|rows` | What a profile holds, where the time went, ops ranked, one op in full, filtered rows of its files. |
| `profile-diff <A> <B>` | What changed between two profiles of the same trace, op by op. |
| `pipeline-report <dir>` | A decode step's products unit against unit, from a `TT_PROFILE_DETAIL=pipeline` profile. |
| `plan --filter <test>` | A model's traces built on dummy cards ([tt-dummy](../crates/tt-dummy/README.md)): each trace's ops, size and digest, into `target/plan/<run>/`. |
| `plan-diff <before> <after>` | Two plans op by op, then in total. |
| `plan-budget [--config NAME]` | Whether the traces of the configurations in `trace-budgets.tsv` stay within the limits there. |
| `plan-fit --plan <dir> --profile <dir>` | A cost model fitted to a card's profile. |
| `plan-estimate --cost <file> <plan>...` | Plans estimated with such a model, side by side. |
| `plan-score --plan <dir> --profile <dir>` | How far a plan's estimates are from the card, by kind of op. `--misses` scores the changes in `plan-misses.tsv`, whose estimates were wrong. |
| `fw-size` | Each firmware image's bytes, slot and room in every shipped feature set, and the B mover's hot-path functions. Quote it for a firmware change. |
