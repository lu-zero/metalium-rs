# Working in this repository

Native Rust stack for Tenstorrent Blackhole: host device access, bare-metal firmware, Tensix kernels and a Burn
backend. Develop against ttsim, verify on silicon. Shipped crates must not depend on TT-Metalium FFI or the simulator;
C/C++ specification models and simulator FFI are development-only test oracles.

New here? Read [architecture.md](docs/guide/architecture.md), then the README of the crate you will change.

## Find the right layer

- `tt-isa`: dependency-free `no_std` encodings, registers, numerics and protocols, shared by host and firmware.
- `tt-device` / `tt-kmd`: `Transport`, device discovery and access, and the silicon driver binding.
- `tt-layout`: host tilize/detilize and format conversion.
- `tt-kernels`: program builders, `Session`, GDDR tensors, L1 planning, caches, streaming, traces, mesh execution.
- `tt-firmware`: RISC-V firmware, a separate workspace. `tt-firmware-images/build.rs` builds, validates and embeds it.
- `burn-tt`: native Burn storage, operation routing, fusers and device server threads.
- Dev-only: `tt-tests` (cross-crate gates and benches), `burn-tt-conformance` (Burn's own tests against `burn-tt`),
  `tt-models` (pretrained models), `tt-serve` (OpenAI-compatible server), `tt-dummy` (plans traces without a card),
  `tt-quant` (offline quantization to BFP8, BFP4 and BFP2),
  `tt-ttsim`, `tt-ttsim-sys`, `xtask`. `tt-mnist` (training) ships.

Crates live under `crates/`; each has a README. Classify a new host crate in `xtask/src/ship.rs` as `SHIPPABLE` or
`DEV_ONLY`, and give it `[lints] workspace = true`. Versions two crates share are in `[workspace.dependencies]`.

## Read on demand

[docs/README.md](docs/README.md) indexes everything. What to read before a task:

| Task | Read |
|---|---|
| What to work on next | [roadmap.md](docs/plans/roadmap.md) |
| New kernel or op | [adding-an-op.md](docs/guide/adding-an-op.md) (the completion contract), [burn-op-notes.md](docs/guide/burn-op-notes.md) |
| A failing Burn conformance test | [burn-conformance.md](docs/guide/burn-conformance.md) |
| Burn backend | [crates/burn-tt](crates/burn-tt/README.md) |
| Scheduler, credits, NoC ownership | [streaming architecture](docs/learnings/streaming-dataflow-architecture.md) |
| Traces, replay, startup | [traced-execution.md](docs/guide/traced-execution.md) |
| Matmul, attention, experts | [matmul.md](docs/guide/matmul.md), [attention.md](docs/guide/attention.md), [mixture-of-experts.md](docs/guide/mixture-of-experts.md) |
| L1 planning, tensor formats, fusion | [l1-residency.md](docs/guide/l1-residency.md), [storage-formats.md](docs/guide/storage-formats.md), [kernel-fusion.md](docs/guide/kernel-fusion.md) |
| Two cards, Ethernet | [multi-card.md](docs/guide/multi-card.md) |
| Hardware access, any low-level change | [silicon operating notes](docs/learnings/silicon-operating-notes.md), [isa-coverage.md](docs/learnings/isa-coverage.md) |
| A simulator refusal or mismatch | [ttsim-divergence.md](docs/learnings/ttsim-divergence.md) |
| Performance work | The `optimization` skill, then [failed-approaches.md](docs/learnings/failed-approaches.md) and [dataflow-compiler.md](docs/learnings/dataflow-compiler.md) (design reference below Burn) |
| Writing, refactoring, or reviewing Rust | The `rust-code-quality` skill; the open cleanup in [code-quality.md](docs/plans/code-quality.md) |
| Where the time goes | [profiling.md](docs/learnings/profiling.md), `cargo xtask profile` |
| Current numbers, history | [performance-scoreboard.md](docs/learnings/performance-scoreboard.md), [performance-log.md](docs/learnings/performance-log.md) |
| A model | `crates/tt-models/src/<model>/README.md`; serving: [crates/tt-serve](crates/tt-serve/README.md) |
| Environment variables | [configuration.md](docs/guide/configuration.md) |

For Blackhole itself use `vendor/tt-isa-documentation/`, `vendor/cfg_defines.h` and `vendor/ioctl.h`.

## Keep the documentation true

- A change updates the documents it makes wrong, in the same PR: the guide, the crate or model README.
- **Guides and READMEs describe what is.** No dates, phase names or history. **Learnings** hold measured facts: hardware in
  `silicon-operating-notes.md`, simulator differences in `ttsim-divergence.md` (rows are cited by number: never
  renumber), current performance in `performance-scoreboard.md` (rows replaced in place), every measurement with its
  conditions and run IDs in `performance-log.md` (append only).
- **`docs/plans/` holds open work only.** When a plan is done, its lasting content moves into a guide or README and the
  plan is deleted, not archived. No PR for a spec alone: a short design ships with its code.
- A decision that binds future work is an ADR in `docs/adr/`.
- A killed hypothesis or a losing knob gets a row in `failed-approaches.md`, and its code is deleted in the same change.
- `cargo xtask check-quality` fails on a link, an anchor or a file name in backticks that leads nowhere. A plan names a
  file that is yet to come as `` `a.rs` → `a/b.rs` ``, `` NEW `a.rs` `` or `` `a.rs` (new) ``; a file of another project goes under
  `[external]` in `xtask/quality-ratchet.toml`.
- Cite documents from code by path and section name, never by a plan's step number.

## Build and check

Run from the repository root. `rust-toolchain.toml` pins toolchain and targets. Pinned inputs live in `vendor/`; fetch
missing ones with `cargo xtask fetch-ttsim`, `fetch-spec`, `fetch-mnist`, `fetch-burn-tests`, `fetch-weights`,
`fetch-kmd` ([xtask/README.md](xtask/README.md)). `PINS.toml` owns revisions and hashes; do not bypass digest checks.

Choose checks for the changed layer; CI and `prek.toml` define the full set. Lints are `[workspace.lints]` in `Cargo.toml`
(`crates/tt-firmware/Cargo.toml` keeps a copy: change both), their thresholds `clippy.toml`:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --features tt-tests/silicon --no-run
cargo clippy --workspace --all-targets --features tt-tests/silicon -- -D warnings
cargo xtask check-no-sim-in-ship
cargo xtask check-no-flex-in-backend
cargo xtask check-quality
```

`check-quality` holds each crate to its ceilings in `xtask/quality-ratchet.toml` (`--help` defines the counts) and finds
dead references in the Markdown. A change that lowers a count lowers its ceiling too, with `--tighten`; never raise one.

| Change | Also run |
|---|---|
| Firmware | `cargo clippy --manifest-path crates/tt-firmware/Cargo.toml --target riscv32im-unknown-none-elf --bins --lib -- -D warnings`, with and without `--features profile`; `cargo xtask fw-size` |
| `mover.rs`, `mover/` | `cargo test -p tt-tests --test step172_encoded_reads --test step173_mover_differential` |
| Arithmetic, routing, execution order | `cargo xtask silicon --release --device 0 --filter step12_mnist` |
| `burn-tt` operations or routing | `cargo xtask conformance --release`; the result must match `crates/burn-tt-conformance/expected-failures.toml` (a fixed test leaves the list); `cargo clippy -p burn-tt-conformance --all-targets --features run -- -D warnings` |

**Test tiers** ([test-tiers.md](docs/learnings/test-tiers.md)). ttsim validates encodings, single kernels and ops, firmware
records, and risky instructions before silicon. Model workloads (MNIST, decoders, training loops, multi-layer stacks) never
run on ttsim: such a gate is `#[cfg_attr(not(feature = "silicon"), ignore = "model workload, ...")]` and needs a `SMOKE`
entry in `xtask/src/silicon/smoke.rs`, its only routine run. burn-flex is the CPU oracle at model scale.

**Never execute silicon tests with plain `cargo test`.** Use the isolated runner:

```bash
cargo xtask silicon --release --device 0 --filter <gate>
cargo xtask silicon --smoke --release --device 0
```

Validate on **one card** (card 0). Use `--device all` only for work that needs both: mesh and multi-card ops, Ethernet,
models that span the two. `--list` inspects a selection without touching cards; logs are under `target/silicon/`. If
hardware is unavailable, report the unrun gate: compilation and simulator results do not establish silicon correctness.

**Profiling is a mode and a build feature.** `--profile` on `cargo xtask bench|silicon` records every op's device and host
time. Do not write per-benchmark profiling; extend the mode, and read it with `cargo xtask profile`, not with `awk` or
Python on its files. Without the `profile` feature a run pays nothing for it.

## Generated code

Never hand-edit outputs. Change the generator or input, regenerate, then run its `--check` mode:

| `cargo xtask` task | Output |
|---|---|
| `gen-cfg` | `crates/tt-isa/src/cfg/generated.rs` |
| `gen-isa` | `crates/tt-isa/src/isa/generated.rs` |
| `gen-burn-ops` | `crates/burn-tt/src/generated/ops.rs` |
| `burn-coverage` | `docs/guide/burn-op-coverage.md` |
| `TT_BLESS=1 cargo test -p tt-tests --test probe_ttinsn_push ttinsn_programs_are_current` | `crates/tt-firmware/src/ttinsn_programs.in` |

Burn routing is `OVERRIDDEN` in `xtask/src/gen_burn.rs`; an unsupported method needs a `[-]` disposition in
`xtask/src/burn_coverage.rs`. Measured Blackhole encodings belong in `xtask/src/gen_isa/Bits32_BH.py`, with evidence in
`measured.rs` and a gate. Wormhole-only documentation does not establish Blackhole behavior or encoding.

## Preserve these contracts

- **`burn-tt` has no Flex dependency and no host arithmetic fallback.** Unsupported ops, shapes and dtypes fail explicitly.
  Preserve Burn defaults that compose native primitives. Model gates reject intermediate downloads and staged host
  compute; verify device computation as well as traffic, since cached host data can hide a fallback. The one exception
  ([ADR 0007](docs/adr/0007-ngram-embedding-tables-stay-host-resident.md)) is a hashed n-gram embedding table, which stays
  on the host SSD and uploads its rows into one declared per-step buffer.
- **GDDR execution uses `Session::enable_dram(b, nc)`:** B reads on NoC0, T0/T1/T2 unpack/compute/pack, NC writes on NoC1.
  Fresh and traced work share this scheduler. `TT_PIPELINE=0` and `TT_BATCH=0` retain ownership.
- **Declare buffers and semaphores through `tt_kernels::l1::Requirements`;** fixed regions are in `tt_isa::l1`. Preserve
  concurrent lifetimes, cache pins, trace holds and deferred frees. Establish program state explicitly and write whole
  mailbox descriptors: silicon retains state between programs and processes.
- **A tensor's handles own its GDDR** ([ADR 0010](docs/adr/0010-a-tensor-holds-its-gddr-until-its-last-handle-drops.md)).
  Only `Session::reclaim`'s path gives slots back. Session tables keep `Slots` or `WeakTensor`, never a handle that
  would keep another tensor alive.
- **Declare padding through `Pad`/`OpPadding`;** test ragged producers followed by reductions and matmul. Repairing a view
  must not alter its parent's padding claims.
- **Two numeric contracts.** The bit-exact *reference* contract ([ADR 0006](docs/adr/0006-two-numeric-contracts-reference-and-performance.md))
  is the default for conformance and training gates; there a schedule chooses only among bit-equivalent options (ADR 0005).
  The *performance* contract is the inference default. It is deterministic run to run but not bit for bit
  ([ADR 0008](docs/adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)): each model stays within its
  recorded agreement thresholds against the base model (teacher-forced top-1/top-5, logit PCC), each op within a derived
  error bound of its oracle. State the contract with every performance number.
- **Never guess numerical tolerances.** Use specification models or the SFPU interpreter for exact results and derive
  approximation bounds beside the gate. Cover signed zeros, subnormals, NaNs, infinities and extremes. Preserve stated
  accumulation order; `SFPMAD` is not an IEEE fused multiply-add.
- **LLM machinery is generic** (ADR 0001): no model's names, shapes or formats in generic paths.
- **Defaults scale:** no default holds a weight's bytes twice or takes GDDR that grows with the model.
- **New ops** need an independent oracle, a simulator gate with a meaningful negative control, silicon validation, native
  Burn routing, residency and padding checks and a smoke entry ([adding-an-op.md](docs/guide/adding-an-op.md)).
  Re-bless `crates/tt-tests/tests/golden/mnist_reduced.txt` (`TT_BLESS=1`, card 0,
  `--filter step12_mnist::the_mlp_trains_on_a_reduced_dataset`) only for an explained, deliberate arithmetic change.
- **SFPI** (Tenstorrent's GCC toolchain) is a development-only cross-check of SFPU encodings: never a dependency of a
  shipped crate, never the only oracle; a gate that runs it must first pin it in `PINS.toml`.

## Avoid hardware failures

A bad access can hang the NoC and reboot the host. Read the
[operating notes](docs/learnings/silicon-operating-notes.md) before low-level changes.

- **Use checked APIs and `Session` bring-up.** Discover each chip's grids from ARC before tile access; never probe surviving
  coordinates or copy ttsim's full grid onto silicon: an access to a harvested tile hangs.
- **The B mover decodes and checks every read on the card.** Never send silicon a hand-made entry whose refusal you have not
  checked on ttsim. Only `#[doc(hidden)] enqueue_raw` sends an unchecked list, for gates that forge an entry.
- **Unverified or Wormhole-only encodings** go through ttsim and an isolated silicon gate first.
- **Keep one `Device` per chip:** power policy is chip-wide. Local data RAM cannot answer NoC accesses while its owning core
  is in reset.
- **Reset both cards in one call** (`cargo xtask card-reset`): cards reset apart leave their link's ends out of step.
- **Preserve** posted-write readback fences, NoC endpoint ownership, checked alignment and in-flight limits. Firmware L1
  polls need fences.
- **Preserve the build-time instruction gate:** no compressed instructions, `fence.i`, `pause` via `spin_loop()`, `ebreak`,
  `ecall` or `unimp`, and no data directives in code. The opt-in `ttinsn_t1` image (feature `ttinsn-experiment`, never
  shippable) is the one exception.
- **Fused `.ttinsn` code** (T1 only, on by default, `TT_TTINSN=0` off) is written to the program cache by the host, out of the
  build-time gate's sight; `tt_isa::ttinsn::validate` is its gate. Only `code::Code::fused` makes it. Never write code to
  the program cache any other way, never flag `FUSED` for T0 or T2, and change the skeleton only with `validate`'s mutation
  tests ([kernel-fusion.md](docs/guide/kernel-fusion.md)).
- **Ethernet:** customer code runs on E1; leave E0 and firmware-owned L1 intact.
- **ttsim is a non-reentrant process-wide singleton;** violations call `_Exit`. Simulator gates use `tt_ttsim::fork_scope`;
  parent work that could hold locks across a fork uses `outside_fork`. Unsupported simulator features need silicon-only
  gates and a divergence row.
- **Measure on release silicon** with output validation, warmups and medians (`cargo xtask bench`). Concurrent NC timestamp
  exports can be invalid; use host timing and `dataflow_stats` for streaming evidence.

# Code Intelligence (Scryer)

This repository is indexed by **Scryer** (Rust, Python, TypeScript). When exploring or about to edit code, use it instead of grep and whole-file reads, and **load the `scryer` skill (`.agents/skills/scryer/SKILL.md`) for the full playbook**.

- Don't know the name → `search_symbols`. Know it, or a crate path like `tokio::sync::Mutex` → `inspect_symbol`. Know a file and line → `get_enclosing_scope` / `resolve_definition`. Want a file's shape → `get_file_outline`. About to change something → `calculate_blast_radius` + `query_adrs`.
- Grep is still right for string literals, log and error messages, comments, environment variables, non-code files (Markdown, JSON, YAML, TOML, Dockerfiles), or when the index doesn't resolve a symbol.
- A list marked `complete` is exhaustive over the indexed files: don't re-grep it unless a `CAVEAT` applies. A cut list says `complete: false` and the next call. An empty result with a `notes` entry means the name or path didn't match, not that nothing uses it; `INDEXING` or `STALE` means partial, so retry shortly. The index follows your edits. Lines are 1-based, columns 0-based.
- Not seen: code behind `cfg` is indexed whether or not it compiles; trait-object and closure calls resolve by name; build-script output; languages other than Rust, Python and TypeScript. "Who calls X?" is `find_references(X)` (default `view: callers`: each caller once, with its line), not grep plus a lookup per hit. Batch where you can: `get_enclosing_scope(at: ["src/a.rs:12", ..])` takes grep hits across files (or `lines: [..]` in one file), `inspect_symbol(symbols: [..])`.
- Antigravity / Gemini CLI: call tools through the gateway, `call_mcp_tool(ServerName: "Scryer", ToolName: "inspect_symbol", Arguments: { "symbol": "MySymbol" })`. No MCP tools at all? Use the CLI: `scryer --help`, `scryer inspect-symbol MySymbol`, `scryer get-file-outline src/main.rs`.
<!-- scryer:end -->
