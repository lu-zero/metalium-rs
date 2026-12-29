# metalium-rs

A native-Rust stack for Tenstorrent Blackhole (p150a cards): bare-metal firmware for the baby RISC-V cores, host device
access, Tensix kernels, and a [Burn](https://burn.dev) backend. No Python, no C++, no TT-Metalium. Developed against the
[ttsim](https://github.com/tenstorrent/ttsim) simulator and run on two p150a cards.

What it does:

- **Burn models run and train on the card.** `burn-tt` implements Burn's float, int and bool operations natively; what the
  hardware cannot do fails by name, never by a silent host fallback.
- **Repeated work is traced:** a decode step, prompt chunk or training step is captured once and replayed from the card's
  own memory.
- **Language models decode and serve** on one or two cards: [`tt-models`](crates/tt-models/README.md) holds the models,
  [`tt-serve`](crates/tt-serve/README.md) an OpenAI-compatible server.
- **Two numeric contracts:** bit-exact *reference* for conformance and training, a faster deterministic *performance*
  contract for inference ([ADR 0006](docs/adr/0006-two-numeric-contracts-reference-and-performance.md),
  [ADR 0008](docs/adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)).

Current numbers are in the [performance scoreboard](docs/learnings/performance-scoreboard.md), open work in the
[roadmap](docs/plans/roadmap.md).

## Getting started

```bash
cargo xtask fetch-ttsim   # pinned simulator builds (1, 2 and 4 chips) into vendor/
cargo xtask fetch-spec    # pinned ISA specification tree
cargo xtask fetch-mnist   # MNIST; tt-mnist's build script needs it
cargo test                # builds the riscv32im firmware and runs the simulator tier
```

Optional: `fetch-kmd` (the driver's `ioctl.h`, for its ABI test), `fetch-weights` (3.8 GB of pretrained weights;
`--model <name>` for one, and for the large checkpoints) and `fetch-burn-tests` (for `cargo xtask conformance`).
`rust-toolchain.toml` pins Rust, the firmware's target and `llvm-tools`; any build that needs the firmware builds it. On
aarch64 add `RUSTFLAGS="-C target-feature=+fp16"`, which a Burn dependency needs.

With a card (and the `tt-kmd` driver loaded):

```bash
cargo run --release -p tt-mnist -- --help                         # train on the card
cargo xtask silicon --smoke --release --device 0                  # the hardware smoke suite
cargo run --release -p tt-serve -- --help                         # serve a language model
```

### Test tiers

| Tier | Command | What it is |
|---|---|---|
| Validation | `cargo test` | Host tests and every simulator gate. No model workloads. |
| Smoke | `cargo xtask silicon --smoke --release` | `burn-tt` against `burn-flex` on a card, from single ops to models. |
| Silicon | `cargo xtask silicon --release` | Every gate on hardware, one process per test. |
| Conformance | `cargo xtask conformance --release` | Burn's own backend tests against `burn-tt`. |
| Benchmarks | `cargo xtask bench` | Device-timed benchmarks, collected in `target/silicon/bench/`. |

Never run silicon tests with plain `cargo test`. Details: [test tiers](docs/learnings/test-tiers.md),
[xtask](xtask/README.md).

## Layout

| Crate | Ships | What it is |
|---|---|---|
| [`tt-isa`](crates/tt-isa/README.md) | yes | `no_std`, no dependencies: encodings, registers, coordinates, L1 map, mover protocol |
| [`tt-device`](crates/tt-device/README.md) | yes | `Transport`, `Device`, TLB windows, ARC telemetry, GDDR, Ethernet tiles |
| [`tt-kmd`](crates/tt-kmd/README.md) | yes | The silicon `Transport`: `/dev/tenstorrent/N` through the tt-kmd driver |
| [`tt-layout`](crates/tt-layout/README.md) | yes | Host tilize, detilize and format conversion |
| [`tt-kernels`](crates/tt-kernels/README.md) | yes | Tensix kernels, `Session`, GDDR tensors, L1 planning, traces, mesh |
| [`tt-firmware`](crates/tt-firmware/README.md) | embedded | Bare-metal `riscv32im` firmware, a separate workspace |
| [`tt-firmware-images`](crates/tt-firmware-images/README.md) | yes | Builds, checks and embeds the firmware |
| [`burn-tt`](crates/burn-tt/README.md) | yes | The Burn backend |
| [`tt-mnist`](crates/tt-mnist/README.md) | yes | Self-contained training binary |
| [`tt-models`](crates/tt-models/README.md) | no | Pretrained models, one README each |
| [`tt-serve`](crates/tt-serve/README.md) | no | HTTP server for the language models |
| [`tt-dummy`](crates/tt-dummy/README.md) | no | Builds a model's traces without a card (`cargo xtask plan`) |
| [`tt-quant`](crates/tt-quant/README.md) | no | Quantizes a model's weights to BFP8, BFP4 and BFP2 offline |
| [`tt-tests`](crates/tt-tests/README.md) | no | Cross-crate gates and benchmarks |
| [`burn-tt-conformance`](crates/burn-tt-conformance/README.md) | no | Burn's backend tests, with the expected failures |
| [`tt-ttsim`](crates/tt-ttsim/README.md), [`tt-ttsim-sys`](crates/tt-ttsim-sys/README.md) | no | The simulator's `Transport` and binding |
| [`xtask`](xtask/README.md) | no | Fetchers, generators, silicon and bench runners |

`cargo xtask check-no-sim-in-ship` fails if a shipped crate depends on the simulator or, `tt-mnist` apart, on burn-flex.

## Documentation

- [Architecture](docs/guide/architecture.md): how the layers fit together. Read this first.
- [docs/README.md](docs/README.md): the index of guides, measured facts, decisions and plans.
- [AGENTS.md](AGENTS.md): the working rules for contributors, human or not.

Before touching a card, read the [silicon operating notes](docs/learnings/silicon-operating-notes.md): an access to a
fused-off tile hangs the NoC and can take the host down with it.
