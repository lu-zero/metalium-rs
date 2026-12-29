# burn-tt

A [Burn](https://burn.dev) backend for Tenstorrent Blackhole, against `burn-backend` 0.21.0 (pinned exactly).
Operations run as native kernels on the card, on tensors that stay in its GDDR. What the card cannot do fails with the
operation's name and its operands: there is no host fallback, and no dependency on `burn-flex` or the simulator.

```rust,no_run
use burn::tensor::Tensor;
use burn_tt::{Tt, TtDevice};

let device = TtDevice::new(0);                 // /dev/tenstorrent/0, opened by the first op
let x = Tensor::<Tt, 2>::ones([4, 8], &device);
let y = x.clone().matmul(x.transpose());
println!("{}", y.into_data());
```

`TtBackend` runs each operation as it is called. **`Tt` is `Fusion<TtBackend>`** and joins operations into fewer
kernels ([kernel-fusion.md](../../docs/guide/kernel-fusion.md)); use it for models. For training, wrap either in
`Autodiff`.

| Feature | Default | Effect |
|---|---|---|
| `std`, `fusion` | on | Without `fusion`, `Tt` is `TtBackend`. |
| `profile` | off | Firmware that can stamp its work, which profile mode needs ([profiling.md](../../docs/learnings/profiling.md)). |
| `distributed` | off | Burn's `DistributedBackend`. Burn then requires it of every autodiff backend in the build, and burn-flex lacks it. |

## Devices

A `TtDevice` names a card. The first operation that needs it opens it on every working Tensix tile, configured by the
environment ([configuration.md](../../docs/guide/configuration.md)). A card has one owner: a second session, in this
process or another, is `TtError::CardBusy`.

| To | Use |
|---|---|
| get the error of opening a card as a value | `init(device, TtConfig)`; repeating it with an equal config is fine, with another is `AlreadyAttached` |
| choose cards, tiles, precision or contract in code | `TtConfig::default()` or `from_env()`, then `.topology`, `.tiles`, `.route`, `.fidelity`, `.elementwise`, `.matmul`, `.numerics` |
| give the card back | `detach(device)`; tensors made before are `StaleTensor` |
| attach for a scope | `attach_with(device, config)`: the guard detaches on drop |
| run on another engine, as the simulator does | `attach(device, factory)`, or `set_default_engine` for devices nobody attaches |
| list cards without opening them | `TtDevice::enumerate()` |

One device can also be two cards: `Topology::Cards` (a mesh that shares each matmul) or `Topology::TensorParallel`.
Two devices joined by Ethernet, a layer pipeline and data-parallel training are in
[multi-card.md](../../docs/guide/multi-card.md). `Cards` computes on one tile a card and is for validation, not speed.

## Errors arrive at the next wait

Operations return before they run. A failure is reported where a result is next waited for, as a `TtError` that names
the operation: `try_into_data` and `Backend::sync` return it, `into_data` panics with it, and every later wait on that
attachment repeats the first one. An engine that panics is reported the same way (`ServerPanicked`). An operation on a
device that cannot be opened, and an unsupported operation, shape or dtype, panic at the call. To find the operation
at fault, set `TT_BATCH=0`, which waits after each.

## Dtypes

| Dtype | Support |
|---|---|
| F32 | every native operation |
| BF16, F16 | the same, computed in F32 and rounded once at the operation's output, ties to even |
| I32 | wrapping arithmetic, bit operations, comparisons, reductions, scans, sorting, indexing |
| Bool | logic, reductions, masks, indexing |
| F64, other integers, quantized tensors | refused |

How a tensor is *stored* is separate from its dtype: `tensor.with_storage(StorageFormat::Bfp8)` packs a logical F32
tensor into a block format, with an identity gradient. Formats, promotion rules and policies for a model are in
[storage-formats.md](../../docs/guide/storage-formats.md).

What each family of operations promises, and its limits, is in [burn-op-notes.md](../../docs/guide/burn-op-notes.md);
the status of every Burn method is in [burn-op-coverage.md](../../docs/guide/burn-op-coverage.md).

## Precision

**The matmul mode** (`TtConfig::matmul`, or `with_matmul_mode`, `accurate_matmul` and `exact_matmul` for the
operations a closure builds) applies to everything that is a product: `linear`, `conv`, `attention` and their
gradients.

- `Fast`, the default, uses the Matrix Unit. It is not an F32 accumulation: operands are truncated to 10 explicit
  mantissa bits, and each group of eight products is rounded to a shared quantum. The error has a derived bound.
- `Accurate` gives a much tighter bound, for tens of times the cost. `Exact` sums F32 products in `k` order, for
  thousands of times. Both are for validation, and refuse a mesh.

A scope holds on the calling thread. It does not reach `Tt`, whose operations run later on another thread: set the
mode in `TtConfig` there. A trace keeps the mode it was captured under.

**The numeric contract** (`TtConfig::numerics`, `with_numerics`) is `Reference` by default and `Performance` for
inference with packed weights and faster orders of addition
([ADR 0006](../../docs/adr/0006-two-numeric-contracts-reference-and-performance.md),
[ADR 0008](../../docs/adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)). The same scoping
applies.

**Element-wise arithmetic** runs on the SFPU. `ElementwiseMode::Matrix` runs `add`, `sub` and `mul` on the Matrix Unit
instead: opt-in, at reduced precision and without IEEE special values
([silicon-operating-notes.md](../../docs/learnings/silicon-operating-notes.md)), and refused on a mesh.

## Traces

Building a model's operations costs the host far more than running them costs the card, so a repeated computation is
captured once and replayed: `Trace` (one input, one output), `TracedInference` (several inputs, state such as a KV
cache), `SharedStateTraces` (several traces over one state), `TracedTrainingStep`. What a capture refuses, and how
replays are fed, is in [traced-execution.md](../../docs/guide/traced-execution.md).

## Functions beyond Burn's traits

For what Burn has no operation for, or where a composition is too slow, the crate has functions over `Tensor<B, D>`
for `TtBackend` and `Tt`. Most return `None` for another backend or a case they do not take, so a model composes
instead; the doc comment is the contract.

| Area | Functions |
|---|---|
| Norms, rotary embedding | `rms_norm`, `rms_norm_heads`, `rms_norm_grouped`, `sum_norm_add`, `rope` |
| Dynamic filters | `grouped_filter`: two causal taps over blocks of rows, a coefficient a group of 16 columns |
| Products with a named result dtype | `matmul_as`, `matmul_wide`, `attention_wide`, `silu_mul_as`, `rms_norm_as` |
| A product's result in a block format | `matmul_stored`, `packs_bfp8` |
| Attention over long caches ([guide](../../docs/guide/attention.md)) | `attention_online`, `attention_bounded`, `attention_sinks`, `attention_partials`, `attention_chosen`, `select_blocks`, `write_block_cache` |
| Mixture of experts ([guide](../../docs/guide/mixture-of-experts.md)) | `matmul_routed`, `matmul_grouped`, `route_pages`, `top_k_pick_normalize`, `moe_grouped_fused` |
| Linear attention, short convolutions | `delta_rule`, `delta_wy`, `causal_conv` |
| Selection, sampling | `top_k_ids`, `wide_top_k_ids`, `top_k_candidates`, `fold_row` |

## Seeing what ran

`TT_REPORT=1` prints, at exit, each operation's calls, where its results were made and the bytes it moved over PCIe:
the worklist for a new model. `with_report` returns the same for a closure, and `strictly` makes a download inside one
panic. `tensor_traffic()` counts bytes for a gate. `TT_PROFILE=<dir>` records where the time goes.

A few things that surprise:

- Random draws are made on the card and seeded with `Backend::seed`. They repeat on the same target only, and are
  refused in a trace.
- An index outside its axis, and an integer division by zero, are found on the card and reported at the next wait.
- Some gradients come from Burn's autodiff rather than from here: `prod`'s goes through `log` and `exp`, so it is not
  defined for negative input, though the forward `prod` is.

## Source

| Where | What |
|---|---|
| `lib.rs` | `TtBackend`, `TtDevice`, the public names |
| `ops.rs`, `ops/` | native operations; `generated/ops.rs` routes to them. Never edit it: change `OVERRIDDEN` in `xtask/src/gen_burn.rs` and run `cargo xtask gen-burn-ops` |
| `fusion/` | the fusers, how a match runs (`execute.rs`), and the custom operations in `Tt`'s stream |
| `server.rs`, `server/`, `registry.rs`, `opener.rs`, `topology.rs` | the thread that owns a device, its `Engine`s, and how a device is opened. In `server/`: `engine.rs` the trait, `card/engine.rs` and `mesh/engine.rs` its two engines here, `buffers/` the ops over an engine's tensors, `client/` the same ops as the backend queues them |
| `tensor.rs`, `tensor/`, `views.rs`, `storage.rs`, `traffic.rs` | tensors on the host and the card, strided views, physical formats, transfer accounting |
| `matmul_mode.rs`, `numerics.rs` | the precision scopes |
| `trace.rs`, `trace/`, `resident.rs` | traces; a data set kept on the card |
| `tp.rs`, `tp/`, `mesh_group.rs`, `mesh_group/`, `mesh_pair.rs`, `distributed.rs` | tensor parallelism, joined devices, the same for two, the all-reduce |
| `report.rs`, `profile.rs` | what ran where, and for how long |

To add an operation, read [adding-an-op.md](../../docs/guide/adding-an-op.md).

## Test

```bash
cargo test -p burn-tt                                      # no card, no simulator
cargo test -p tt-tests --test step11_burn                  # operations against burn-flex, on ttsim
cargo xtask conformance --release                          # Burn's own backend tests, on ttsim
```

The gates that compute are in [`tt-tests`](../tt-tests/README.md), because they need the simulator and burn-flex,
which this crate must not depend on (`cargo xtask check-no-flex-in-backend`, `check-no-sim-in-ship`).
