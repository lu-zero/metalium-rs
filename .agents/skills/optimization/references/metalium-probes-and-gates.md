# metalium-rs Optimization Reference: Probes, Benchmarks, and Gates

Consult this reference when executing Phases 0–4 of the `optimization` skill in `metalium-rs`.

---

## 1. Hardware Ceilings & Roofline Calibration

Run the built-in roofline estimator (stdlib-only) to compute theoretical floors or extend it for a new architecture shape:

```bash
python3 crates/tt-models/reference/roofline.py
```

Key Blackhole p150a reference ceilings (current measured numbers are in `docs/learnings/performance-scoreboard.md`):
- **GDDR6 card bandwidth:** 512 GB/s peak (8 × 64 GB/s channels); ~488 GB/s measured streaming read ceiling.
- **NoC link:** 86.4 GB/s per NIU per direction (64 B/cycle @ 1350 MHz).
- **Matrix Unit (120 Tensix tiles @ 1350 MHz):** 166 TFLOPS (HiFi4), 332 TFLOPS (HiFi2), 664 TFLOPS (LoFi).
- **Ethernet:** 50 GB/s per 400GbE link (100 GB/s bidirectional per QSFP-DD port).
- **Storage bytes/element:** F32 = 4.0, BF16 = 2.0, BFP8 = 1 + 1/16, BFP4 = 0.5 + 1/16.

---

## 2. Profiling Mode (ADR 0002)

Always use the unified profile mode—never write per-benchmark timers. Stamping is compiled in **only** with `--profile` (which enables the `profile` feature and sets `TT_PROFILE` to `target/silicon/profile/<stamp>/<test>/chip<N>/`); default images pay zero overhead and refuse profiling by name.

```bash
# Profile a silicon test or gate (writes to target/silicon/profile/<stamp>/<test>/chip<N>/)
cargo xtask silicon --release --profile --device 0 --filter <gate>

# Or via bench preset (pass TT_PROFILE_DETAIL if needed)
TT_PROFILE_DETAIL=pipeline \
  cargo xtask bench --profile --device 0 --filter <bench>
```

### Reading a Profile
```bash
cargo xtask profile ls                                       # runs here, and what each covers
cargo xtask profile show latest                              # each trace: time, parts, costliest labels
cargo xtask profile top latest --trace Step --by op --sort lost_us   # ops furthest from their best time
cargo xtask profile op latest <index|label> --trace Step     # one op in full
cargo xtask profile rows latest skew --trace Step --where index=9 --sort work_us   # any file, filtered
```
Use these before `awk` or Python: they name the columns, say when a trace was timed only in part, and never read a missing
column as 0. `--tsv` gives plain rows for a script. More: `docs/learnings/profiling.md`.

### Detail Levels (`TT_PROFILE_DETAIL`)
- **Default (`ops`):** Produces `summary.md`, `ops.tsv`, and `trace.json`. Splits each op span into barrier, kernels, control, stream/section fetches, waits, and inferred data movement, plus card-wide GDDR read rates in `READ_BINS` bins. Uses rotating stamp windows (`dm::TRACE_WINDOW`) for long traces.
- **`TT_PROFILE_DETAIL=full`:** Also writes `entries.tsv` (stamps every data entry on unit 0; fewer ops per replay window).
- **`TT_PROFILE_DETAIL=pipeline`:** Also writes `pipeline.tsv` (per-unit streamed batch timing: B reserve/gather/wait, T0 wait/see/pop, T2 wait/get/push on each unit's own clock) and `nc.tsv` (writer-core wait diagnostics).

> **Timing note:** Concurrent NC timestamp exports can be invalid. Use host `Instant`, `dataflow_stats`, or `TT_PROFILE` (which keeps per-unit batch timings on each unit's own clock).

---

## 3. Existing Synthetic Ablation Probes (Regime 2)

Use these probes to bound headroom before implementing complex changes:

| Probe Env Var | What It Isolates | Typical Use |
| :--- | :--- | :--- |
| `TT_PROBE_STREAM=skip` (or `skip-bg:<units>`) | Skips streamed weight reads on model benchmarks | Measures the non-weight floor (small ops + barriers + control) to see if bandwidth is truly the limiter. |
| `TT_PROBE_FREE_OPS=<label1,label2,...>` | Omits named Burn op labels (from `ops.tsv`, e.g., `float_add,tt_silu_mul`) from traced execution | Measures the exact end-to-end upper bound of fusing or eliminating a class of small ops before implementing fusion. |
| `TT_CONTRACT_PIPELINE_SKIP=a\|a-senders\|senders\|all` | Skips specified gathers in the performance-contract pipeline probe (`silicon_probe_performance_contract`) | Separates compute ceiling from A/B gather and multicast-sender bottlenecks in GEMM kernels. |
| `TT_PROBE_BARRIERS=<dir>` | Dumps barrier analysis at the end of trace capture | Identifies redundant or expensive cross-unit barriers and pruning opportunities. |
| `TT_PROBE_REPLAY_WALK=1` | Walks a segmented trace's program records at every replay, as before they were kept | The other arm of an A/B on what the host does before a replay's `CALL`. Same traces, same block cache. |
| `TT_CHECK_REPLAY_RECORDS=1` | Checks every kept record against its walk and refuses the replay where they differ (on in debug builds) | An untimed run before timing a change to the program cache or to replays. |
| `TT_SPACE_REPORT=1` | Prints `Session::space_report` per captured op | Diagnoses L1/GDDR residency pressure, arena caps, and spill causes. |

---

## 4. Benchmarking & Statistical Comparison

Never execute silicon tests with plain `cargo test`. Always use `cargo xtask` (isolated per-process execution, fsync'd logs under `target/silicon/`):

```bash
# Run benchmarks (always --release --include-ignored; writes target/silicon/bench/<stamp>.{jsonl,md})
cargo xtask bench --device 0 --filter <bench>

# Compare two collections rigorously (flags moved vs. noise via p10..p90 overlap)
cargo xtask bench-diff target/silicon/bench/<before>.jsonl target/silicon/bench/<after>.jsonl
```

- **Device selection:** Validate on `--device 0` for single-card work. Use `--device all` **only** for mesh/Ethernet/multi-card work or models spanning two cards.
- **Small deltas:** For sub-3% changes or cross-commit checks, run **ABBA** interleaved pairs to eliminate thermal or clock-drift bias.
- **Firmware footprint:** Quote `cargo xtask fw-size` for **every** firmware change (sizes shift by tens of bytes on unrelated edits and can blow icache/slot limits).

---

### Screening on a few layers (`TT_GEN_LAYERS=n`)

`inkling_traced_generation` and `qwen4_traced_generation` take `TT_GEN_LAYERS=n`: the model's first `n` layers at the
real cache and chunk (`TT_GEN_MAX_LEN`, `TT_GEN_CHUNKS`), where a whole-model run takes half an hour or more.

- It runs the fewest prefixes that tell the kinds of layer apart (Inkling `6`: 1, 5 and 6 layers, the sixth a
  full-attention one; Qwen4 `4`: 1, 2, 3 and 4) and solves for ms a layer by kind and the ms outside the layers
  (`tt_tests::layer_screen`). Inkling runs 1 to 6 layers so: a model stops before its loop or contains it.
- **It screens a change and never replaces the whole model's number.** A few layers' programs fit a unit's program cache
  where the whole model's are paged or refused, and they leave L1 and GDDR the whole model does not. Inkling's looped
  layers also take messages that its first six do not.
- **How good it is:** checked against whole-model 8,192-token prefills, a screen was 8-10% low for Inkling and 11% high for
  Qwen4, and its *saving* for one Inkling change was within 5% in seconds. So use it to rank changes worth 5% or more of a
  prefill, compare **seconds saved** rather than percentages, and take no absolute time from it.
- **Do not use its decode split:** the differences between prefixes are a few ms, the size of the steps' noise.

## 5. Verification Gates Before Landing

The formatting, clippy, workspace-test and ship checks every change needs are in `AGENTS.md`, "Build and check".

Layer-specific required gates:
- **Any firmware change (`crates/tt-firmware`):**
  - Lint **both** without and with `--features profile`:

    ```bash
    cargo clippy --manifest-path crates/tt-firmware/Cargo.toml \
      --target riscv32im-unknown-none-elf --bins --lib -- -D warnings
    cargo clippy --manifest-path crates/tt-firmware/Cargo.toml \
      --target riscv32im-unknown-none-elf --bins --lib --features profile -- -D warnings
    ```

  - Run `cargo xtask fw-size`.
  - If `mover.rs` or `mover/` changed: `cargo test -p tt-tests --test step172_encoded_reads --test step173_mover_differential`.
  - Silicon profile parity: `cargo xtask silicon --release --profile --device 0 --filter silicon_profile_mode`.
- **Arithmetic, routing, or execution-order changes:**
  - Training regression on card 0: `cargo xtask silicon --release --device 0 --filter step12_mnist`
  - Smoke suite: `cargo xtask silicon --smoke --release --device 0`
- **`tt-kernels` changes:**
  - `cargo test -p tt-kernels --lib`.
  - Every ttsim gate in `crates/tt-tests/tests` that exercises what changed, found with Scryer's `find_references` on
    each changed function (or its name grepped there): `cargo test -p tt-tests --test <gate>`.
  - New behaviour gets a ttsim gate before it reaches silicon: bit for bit against an independent oracle (the host's
    layout, or the path it replaces), with a negative control (a `#[doc(hidden)]` probe) the gate is shown to catch.
  - If `mover.rs` or `mover/` changed: step172/step173 (above). Barrier, graph-join or scheduler changes: the workload's own
    silicon gate on card 0 as well, before any timing.
- **Burn op/routing changes (`crates/burn-tt`):**
  - `cargo xtask conformance --release` (must match `crates/burn-tt-conformance/expected-failures.toml`).
- **Generated files:** never hand-edit; regenerate via `cargo xtask gen-cfg|gen-isa|gen-burn-ops|burn-coverage` and verify with `--check`.
- **No host fallbacks:** Verify zero unexpected intermediate downloads or host compute (only ADR 0007's declared host n-gram lookup upload is permitted).

---

## 6. Layer-to-ADR Quick Check (Generality Guardrail)

Before finalizing a Regime 3 generalization, verify:
- **ADR 0001:** No model-specific shapes or names in generic runtime/compiler paths; covered by synthetic shapes or a second architecture.
- **ADR 0002:** Diagnostics extend `profile_mode` behind the `profile` feature with zero off-cost.
- **ADR 0003:** Cross-op optimizations live as L1/L2 dataflow transforms, not op-specific hacks.
- **ADR 0004:** Formats stay edge attributes (`TileFormat`), converted only at unpack/pack; no format names inside generic transforms or cost-model passes.
- **ADR 0005 / 0006 / 0008:** Deterministic; numeric contract explicitly named and gated.

---

## Structural & Stall-Dossier Probe Bundle

Run this bundle whenever Regime 1 candidates drop below the kill line while `Roofline Gap Ratio > 1.8×` or `Bucket C ≥ 25%` (required before emitting `STALLED_NEEDS_CODESIGN`):

1. **Roofline baseline:** Run `crates/tt-models/reference/roofline.py` with the exact active precision/quantization config and context length to lock Bucket A.
2. **Attributed baseline profile:** Capture `TT_PROFILE=<dir>` with `TT_PROFILE_DETAIL=pipeline` (`pipeline.tsv`, `nc.tsv`) to extract op count, barrier share, and stall breakdown.
3. **Synthetic ablation 1 (Reads free):** Re-run with `TT_PROBE_STREAM=skip` (or `TT_CONTRACT_PIPELINE_SKIP=...`) to isolate the non-DRAM floor.
4. **Synthetic ablation 2 (Small ops free):** Re-run with `TT_PROBE_FREE_OPS=<labels>` targeting norms, gates, routers, casts, and residual adds to bound fusion headroom.
5. **Barrier & L1 pressure audit:** Capture `TT_PROBE_BARRIERS=<dir>` and `TT_SPACE_REPORT=1` to confirm whether L1 caps are forcing spills or small blocks.
6. **Firmware budget check (mandatory for any L3 co-design slice):** Run `cargo xtask fw-size` before and after any change touching `tt-firmware` or fused `.ttinsn` generation.

`scripts/perfloop.py dossier` runs this bundle; see `perfloop.md`.
