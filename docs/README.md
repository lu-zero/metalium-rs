# Documentation

| Folder | Holds | Rule |
|---|---|---|
| [`guide/`](guide/) | How the system works and how to use or extend it | Describes what is. Updated by the change that makes it wrong. |
| [`learnings/`](learnings/) | Measured facts: hardware, simulator, performance, what failed | Facts with evidence. The performance log is append only. |
| [`adr/`](adr/) | Decisions that bind future work | One numbered file each, with the code paths they govern. |
| [`plans/`](plans/) | Open work only | A finished plan becomes a guide or README section and is deleted. |
| [`proposals/`](proposals/) | Unscheduled ideas | Deleted once built or rejected. |

Each crate has its own README, listed in the [root README](../README.md#layout). Each model has one beside its source,
listed in [tt-models](../crates/tt-models/README.md).

## Guides

| Guide | Read it to |
|---|---|
| [architecture.md](guide/architecture.md) | see the layers, who owns what, and the terms the rest uses |
| [configuration.md](guide/configuration.md) | set up a backend, and look up any `TT_*` variable |
| [adding-an-op.md](guide/adding-an-op.md) | add a kernel or Burn operation: the steps and what "done" means |
| [burn-op-notes.md](guide/burn-op-notes.md) | know what each Burn operation promises, refuses and costs |
| [burn-op-coverage.md](guide/burn-op-coverage.md) | look up one backend method (generated) |
| [burn-conformance.md](guide/burn-conformance.md) | run Burn's own tests and fix a failing one |
| [traced-execution.md](guide/traced-execution.md) | trace inference or training, and debug a replay |
| [matmul.md](guide/matmul.md) | understand how a product is cut and run, and why one is slow |
| [attention.md](guide/attention.md) | choose among the attention kernels, and reach long contexts |
| [mixture-of-experts.md](guide/mixture-of-experts.md) | route and run experts |
| [kernel-fusion.md](guide/kernel-fusion.md) | add a fuser, a fused kernel, or understand the `.ttinsn` push |
| [l1-residency.md](guide/l1-residency.md) | keep a trace's tensors in L1 |
| [storage-formats.md](guide/storage-formats.md) | choose BF16 or block-float storage, and a numeric contract |
| [multi-card.md](guide/multi-card.md) | use two cards: links, pipeline, tensor and data parallel |

## Learnings

| Document | Holds |
|---|---|
| [silicon-operating-notes.md](learnings/silicon-operating-notes.md) | **read before low-level work**: what hangs a card, and how the hardware behaves |
| [ttsim-divergence.md](learnings/ttsim-divergence.md) | where the simulator and silicon differ, by numbered row |
| [isa-coverage.md](learnings/isa-coverage.md) | which instructions and hardware features are used, tested or avoided |
| [test-tiers.md](learnings/test-tiers.md) | what runs on the simulator, on the CPU and on a card |
| [performance-scoreboard.md](learnings/performance-scoreboard.md) | current numbers, their conditions, and how to measure |
| [performance-log.md](learnings/performance-log.md) | every measurement, with run ids; append only |
| [profiling.md](learnings/profiling.md) | how to find where time goes |
| [failed-approaches.md](learnings/failed-approaches.md) | **read before optimizing**: what lost, why, and when to retry |
| [dataflow-compiler.md](learnings/dataflow-compiler.md) | the design below Burn: principles, hypotheses, outside research |
| [streaming-dataflow-architecture.md](learnings/streaming-dataflow-architecture.md) | the execution model: movers, roles, credits, pairs |
| [tt-metal-comparison.md](learnings/tt-metal-comparison.md) | this stack against tt-metal: numbers and design |
| [tt-metal-ethernet-review.md](learnings/tt-metal-ethernet-review.md) | tt-metal's Ethernet transport against ours |
| [prefill-prior-art.md](learnings/prefill-prior-art.md) | how other systems read long prompts |

## Decisions

| ADR | Decides |
|---|---|
| [0001](adr/0001-llm-support-is-generic-across-architectures-not-model-specific.md) | language-model support is generic, not per model |
| [0002](adr/0002-profiling-is-one-switchable-mode-and-costs-nothing-unless-built-in.md) | profiling is one mode, and free unless built in |
| [0003](adr/0003-a-tile-level-dataflow-compiler-below-burn.md) | a tile-level dataflow compiler below Burn |
| [0004](adr/0004-formats-are-edge-data-converted-only-at-unpack-and-pack.md) | formats are converted only at unpack and pack |
| [0005](adr/0005-every-op-has-a-numeric-contract-schedules-choose-only-among-bit-equivalent-options.md) | a schedule never changes the reference contract's bits |
| [0006](adr/0006-two-numeric-contracts-reference-and-performance.md) | two contracts: reference and performance |
| [0007](adr/0007-ngram-embedding-tables-stay-host-resident.md) | n-gram tables stay on the host's SSD |
| [0008](adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md) | the performance contract is held to the base model, not to bits |
| [0009](adr/0009-sparse-attention-gathers-its-chosen-keys.md) | sparse attention gathers its chosen keys |

## Plans and proposals

- [roadmap.md](plans/roadmap.md): all open work, by area.
- [stabilize-and-startup.md](plans/stabilize-and-startup.md): Phase 0-1 — PR triage, the `#266` multicast hang, `profile` firmware headroom, and on-disk trace snapshots.
- [configurable-multi-card.md](plans/configurable-multi-card.md): Phase 2 — ring-based N-card extension point, configurable 1- and 2-card layouts, and cross-model generalization.
- [blackhole-native-ptq.md](plans/blackhole-native-ptq.md): Phase 3 — offline Blackhole-native BFP PTQ (SmoothQuant/AWQ absorption, BFP-block GPTQ, mixed-precision solver, pre-packed `.ttq`).
- [serving-and-models.md](plans/serving-and-models.md): Phase 4 — paged KV cache, card-pool `tt-serve-switch`, active model polish, and `session.rs` cleanup.
- [prefill.md](plans/prefill.md): the active prefill target, an 8,192-token prompt in 3 s.
- [training.md](plans/training.md): training parity with traced/fused inference, stateful optimizers, LLM `Autodiff` ops, and LoRA fine-tuning.
- [inkling-attention-tp.md](proposals/inkling-attention-tp.md): Inkling's attention split by head over two cards.
- [x280-on-card-dispatch.md](proposals/x280-on-card-dispatch.md): dispatch from the card's own Linux-capable cores.
- [nvme-kv-staging.md](proposals/nvme-kv-staging.md): cold KV pages on NVMe, staged through pinned host memory into GDDR while Tensix computes. The cache side (`mflashkv-rs`: 4 KiB blocks, LRU, io_uring + `O_DIRECT`) is built and tested; Blackhole cannot drive the NVMe queue itself, so the path is host-staged, and the open pieces are a GDDR KV ring and one measurement of the two hops.
