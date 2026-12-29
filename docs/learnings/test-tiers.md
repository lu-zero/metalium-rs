# Test tiers

Which harness a gate runs on, and why.

| Tier | How it runs | For | Not for |
|---|---|---|---|
| Validation | ttsim: `cargo test -p tt-tests` | Encodings, single kernels and ops, mover and firmware records, residency, simulator refusals. Any risky instruction, before it reaches a card. | Model workloads: MNIST, pretrained or synthetic decoders, training loops, multi-step generation, multi-layer stacks |
| Oracle | burn-flex on the CPU, inside the gates | The reference for model-scale checks | Being the thing under test |
| Silicon | `cargo xtask silicon --release --device 0` | Every validation gate again, every model workload, all Burn ops through `--smoke` | Repeating a single-card gate on card 1 |
| Plan | dummy cards: `cargo xtask plan` ([tt-dummy](../../crates/tt-dummy/README.md)) | A trace's structure without a card: ops, entries, programs, program-cache refusals | Any value or time: nothing computes |

Neither compilation nor a simulator pass establishes silicon correctness; [ttsim-divergence.md](ttsim-divergence.md)
lists the silent differences.

## Placing a gate

- **A model workload** is marked `#[cfg_attr(not(feature = "silicon"), ignore = "model workload, silicon tier:
  ...")]`. It compiles on ttsim and shows as ignored. The `silicon` feature removes the attribute.
- **It must match a `SMOKE` filter** in `xtask/src/silicon/smoke.rs`: that is its only routine run. One that needs more than
  the default 120 s needs a `LONG` entry (`xtask/src/silicon/long.rs`) too.
- **Pretrained models** need `cargo xtask fetch-weights`.
- **An exploratory probe** is a plain `#[ignore]`. The silicon runner selects it only with `--include-ignored`.
- **A single layer or op that tests a mechanism may stay on ttsim**, whatever its shape: `step17_resident`,
  `step39_traces`, one residual block in `step179_nhwc_conv_pool`, one attention or convolution, the sharded products
  of `step14_shard`.
- **What only ttsim can do stays there:** four-chip rings (`step14_shard`, `step65_burn_mesh_and_argmax`), since there
  are two cards.
- `tt-models/tests/*_host.rs` use burn-flex only. `burn-tt-conformance` runs Burn's op-level tests on ttsim and on
  silicon (`cargo xtask conformance`).

The MNIST golden (`crates/tt-tests/tests/golden/mnist_reduced.txt`) is blessed on silicon, and equals ttsim's bits:

```bash
TT_BLESS=1 cargo xtask silicon --release --device 0 \
  --filter step12_mnist::the_mlp_trains_on_a_reduced_dataset
```

## What runs automatically

| Where | What |
|---|---|
| `prek` on commit | By the files changed: formatting, clippy (workspace, silicon feature, firmware in both builds, conformance suite), firmware image sizes, generators' `--check`, the ship and no-Flex checks |
| CI, every pull request | All of that whatever changed, the firmware's instruction gate, unit and doc tests without `tt-tests`, and five simulator binaries: `step1_harness`, `step4_tensix`, `step8_eltwise`, `step172_encoded_reads`, `step173_mover_differential` |
| CI on `main`, nightly and on request | All of `cargo test -p tt-tests` |

CI has no card. Silicon gates are run by hand, for the layers a change touches.

## The silicon runner

`cargo xtask silicon` runs one test a process, one at a time, and needs the card's lock
([handling runs](silicon-operating-notes.md#handling-the-cards-and-runs)).

- It builds only the binaries a filter can select from: the part of `--filter` before `::` must be in a binary's name.
  If it is in none, everything is built.
- Its time limit does not count time the runner itself was stopped.
- **Where its time goes:** the median smoke test takes 0.8 s, of which about 0.7 s is opening and closing the card
  ([host side](silicon-operating-notes.md#host-side)). Many small tests cost far more than their work.

## burn-flex on every core

- **`rayon` is on** (root `Cargo.toml`). Every parallel path splits outputs, not accumulations, so an element is
  summed in the same order on any number of threads. The one exception is a whole-tensor F32 `sum` or `mean` of 4 Mi
  elements or more; do not pin those bits.
- **`simd` stays off.** It changes the bits of sums and of `layer_norm`, by the host's vector width.
- **`fp16` changes bits too.** On aarch64 the workspace needs `RUSTFLAGS="-C target-feature=+fp16"` to build
  `gemm-f16`, and bit-exact host tests are ignored there through `#[cfg_attr(target_feature = "fp16", ignore = ...)]`.
  Use the name `fp16`, not LLVM's `fullfp16`, which sets no `cfg`.
- `cargo xtask conformance` runs one test a CPU and so sets `RAYON_NUM_THREADS=1`.

## Forked children

ttsim ends the process on any contract violation, and is a singleton. Simulator and silicon gates therefore do their
device work in `tt_ttsim::fork_scope`. A child gets one thread but every lock and pool as they stood.

- **rayon:** the child runs in a fresh pool with the forking thread as worker 0. The inherited pool has no threads.
- **Locks held by other parent threads stay held for ever in the child.** Wrap library work in the parent that may
  overlap another test's fork, such as a burn-flex reference, in `outside_fork`. Do not hold `stdout`'s or `stderr`'s
  lock while calling it; `fork_scope` takes both for the fork.
- **The standard library's thread-start lock** cannot be held off, so each child first starts a probe thread. If that
  does not run in 5 s the child exits with 102 and the parent forks again, 20 times at most (`ForkError::Inherited`).
- **A child that hangs** is sent `SIGABRT` after `TT_FORK_TIMEOUT_SECS` (default 3,600; 0 waits for ever) and reported
  as `ForkError::TimedOut`.
- **To find what it waited for:** run under `ulimit -c unlimited`, let it abort (or send the child `SIGABRT`), and
  open the core with `gdb -batch -ex "thread apply all bt" <binary> <core>`. `ptrace_scope` keeps gdb from attaching
  to a live test.
