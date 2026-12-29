# burn-tt-conformance

Burn's own backend test suite, run against `burn-tt`. Development only: nothing ships from this crate.

The suite is `crates/burn-backend-tests/tests/` of Burn at the release the workspace compiles against (`PINS.toml`).
It is not on crates.io, so `cargo xtask fetch-burn-tests` downloads it into `vendor/burn-backend-tests/` and checks
its content digest. The tests compare with literals, so a pass needs no second backend.

From a red test to a fixed, gated and documented feature:
[docs/guide/burn-conformance.md](../../docs/guide/burn-conformance.md).

## Run

```bash
cargo xtask fetch-ttsim && cargo xtask fetch-burn-tests
cargo xtask conformance --release                              # everything ttsim can run
cargo xtask conformance --filter float::ops::matmul --list     # what a filter selects
cargo xtask conformance --silicon --release                    # everything, on card 0
```

Every test runs in its own process: the simulator exists once per process, and one failure must not poison the next
test. `cargo test --workspace` builds none of this, because every test target needs the `run` feature, which the
runner enables. Tests that Burn marks `#[ignore]` are not run.

| Option | Meaning |
|---|---|
| `--suite NAME` | One test binary (table below); repeatable. |
| `--filter S` | Tests whose `binary::test` name contains `S`; repeatable. A filtered run does not look for stale entries. |
| `--accurate`, `--exact` | The matmul mode ([matmul contracts](../../docs/guide/burn-op-notes.md#matmul)). One or the other. |
| `--fusion` | The base backend is `Fusion<TtBackend>` instead of `TtBackend`. |
| `--silicon` | On card 0, one test at a time, 600 s a test by default. Where cards are shared, run it under the card lock: this task does not check for it. Logs to `target/silicon/<stamp>.log`. |
| `--reference-flex` | The same tests on burn-flex, on the host ([below](#a-test-or-a-defect)). |
| `--strict` | `TT_STRICT=1`: a download or a staged matmul fails the test. |
| `--jobs N`, `--timeout-secs N` | Processes at a time (the CPU count); limit a test (120 s). |
| `--update` | Rewrites the list: drops entries that pass, adds new failures under `todo`. |

The output of every test, with burn-tt's `TT_REPORT=1` table, is in `target/conformance/<stamp>/out/`.

## Suites

| Entry in `tests/` | Backend under test |
|---|---|
| `tensor` | `TtBackend` |
| `autodiff` | `Autodiff<TtBackend>` |
| `autodiff_checkpointing` | `Autodiff<TtBackend, BalancedCheckpointing>` |
| `tensor_f16`, `autodiff_f16` | the same with `f16` floats |
| `tensor_bf16`, `autodiff_bf16` | the same with `bf16`, which Burn itself has no entry for. Silicon only: ttsim refuses the narrowing to BF16 |

## Expected failures

A run is compared with the list of its lane: `expected-failures[-silicon][-fusion][-exact|-accurate].toml`. It
**fails** on a failing test that is not listed, a listed test that passes, a listed test that no longer exists, and an
entry still in `todo`. The lists only shrink, and a vendored tolerance is never loosened.

Each group has a category and one reason for all its tests:

| Category | Meaning |
|---|---|
| `unsupported-op` | burn-tt refuses the operation or shape by name |
| `unsupported-dtype` | a dtype Tensix does not have (F64) |
| `precision` | outside the vendored tolerance; the reason gives the mechanism |
| `bug` | an unintended failure |
| `sim-divergence` | ttsim differs from silicon ([ttsim-divergence.md](../../docs/learnings/ttsim-divergence.md)) |
| `timeout` | too slow for the limit |
| `slow` | passes, but near the limit: the group's `timeout_secs` is its limit, and it must pass within it |
| `todo` | not triaged; the run fails until it is |

What each lane lists. Only `--exact` lists an unsupported operation.

| Lane | Tests | Listed |
|---|---:|---|
| ttsim | 3,025 | 52: 24 `precision`, 21 `timeout`, 5 F64, 2 `slow` |
| ttsim `--accurate` | 3,025 | 36: 31 `timeout`, 5 F64 |
| ttsim `--exact` | 3,025 | 38: 31 `timeout`, 5 F64, 2 `unsupported-op` (products past the mode's size limit) |
| ttsim `--fusion` | 3,025 | 55: 24 `precision`, 23 `timeout`, 5 F64, 3 `bug` |
| silicon, F32 and F16 | 3,025 | 24: 19 `precision`, 5 F64 |
| silicon, BF16 | 1,187 | 72: 70 `precision`, 2 F64 |

`--fusion` also has lists with `--accurate` and `--exact`. On silicon only the default profile has a list.

- **The Matrix Unit's matmul** explains every `precision` entry outside BF16. `Fast` truncates operands to TF32 and
  rounds in groups of eight, which a few compositions (LU, determinants, a gelu gradient, convolutions) do not
  tolerate. They pass under `--accurate` and `--exact`.
- **BF16's own resolution** explains 63 of BF16's 70: the tolerance is about one BF16 step, and burn-flex misses it
  too. Five are the matmul; two are rounded inputs of the CTC loss.
- **`timeout` is the simulator's speed.** The silicon list has none.
- **`slow`** is one CTC loss over 400 time steps, thousands of simulated launches, in F32 and F16.
- **F64** is refused by name. Some of these end as timeouts, because Burn's `#[might_panic]` macro deadlocks when the
  panic text is not the one it expects.
- **The three `bug` entries** are a `todo!()` in burn-fusion 0.21 for Bool scalars. The tests pass on `TtBackend`.

`cargo xtask silicon --smoke` also runs some of the modules that have no listed test (`SMOKE` in
`xtask/src/silicon/smoke.rs`).

## A test or a defect

`--reference-flex` compares with no list and exits 0; its failures are in `target/conformance/<stamp>/summary.txt`. A
test that burn-flex fails too misses its tolerance for the type's own reasons: list it as `precision` with that
evidence. One that only burn-tt fails is a finding. Only this crate depends on burn-flex for it, never `burn-tt`.

## Layout

- `src/lib.rs` re-exports `might_panic`, which the vendored tests import as `burn_backend_tests::might_panic`.
- `tests/common/setup.rs`: the base backend, engine registration (ttsim, or burn-tt's silicon engine) and default
  dtypes.
- `tests/common/backend.rs`, `autodiff_backend.rs` replace Burn's own, which name `burn_dispatch::Dispatch`, a closed
  enum that cannot hold `TtBackend`.
- Vendored modules are `#[rustfmt::skip]`: `cargo fmt` follows `#[path]`, and the pin is a digest of the files as
  fetched.
