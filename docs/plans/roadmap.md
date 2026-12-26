# Roadmap: open work

What is left to do, by area, most valuable first within each. When an item is done, delete it here and write what it
taught into the guide, README or learnings document that covers it. What was tried and dropped is in
[failed-approaches.md](../learnings/failed-approaches.md); current numbers are in the
[scoreboard](../learnings/performance-scoreboard.md).

## Goals, in order

1. **Fast language models on two cards:** an 8,192-token prompt in 3 s or less, decode at 90-95% of what GDDR bandwidth
   allows. Qwen4-35B-A3B first; Inkling 2 Mini's work is on hold.
2. **Parity with tt-metal on one card,** for an 8B-class model at batch 1 and 32
   ([comparison](../learnings/tt-metal-comparison.md)).
3. **Usable by default:** a Burn user gets the whole grid, the right contract and traced speed without a setting.
4. **Fine-tuning on one card,** then data parallel over two.

A published crate comes after these.

**Rules for performance work.** State the contract and a predicted end-to-end gain first. Keep a change that gains at
least 1% end to end; drop it, code and knob included, if it does not. A default never slows a model by more than 0.5%,
never holds a weight twice, and takes no GDDR that grows with the model.

### Active plans

In execution order:

1. [stabilize-and-startup.md](stabilize-and-startup.md) — PR triage (`#264`, `#280`, `#281`, `#142`, `#262`, `#194`),
   the `#266` multicast hang (unblocking `#268` and Glimmer drafting), `profile` firmware headroom, and on-disk trace
   snapshots.
2. [configurable-multi-card.md](configurable-multi-card.md) — ring-only N-card extension point, `mesh_group` and
   `LayoutSpec` (1- and 2-card configurable now; 4-card gated on `ttsim-x4`), and cross-model runtime generalization.
3. [blackhole-native-ptq.md](blackhole-native-ptq.md) — offline Blackhole-native BFP PTQ (SmoothQuant/AWQ absorption,
   BFP-block GPTQ, mixed-precision solver, pre-packed `.ttq` checkpoints).
4. [serving-and-models.md](serving-and-models.md) — paged KV cache, card-pool `tt-serve-switch`, Qwen4/Glimmer polish,
   and `session.rs` cleanup (Inkling 2 Mini stays on hold).
5. [prefill.md](prefill.md) — the 8,192-token prompt in 3 s or less.
6. [training.md](training.md) — `Autodiff<Tt>` fusion fix, `TracedTrainingStep` parity, stateful optimizers, LLM
   `Autodiff` ops, and LoRA fine-tuning.

## Prefill

The plan, with its own list, is [prefill.md](prefill.md): Qwen4's route table, its hyper-connection reads and the experts'
wait for room, dense `A` multicast from spare units, and smaller items. Also open:

- [ ] A limit an op, not one for the whole trace, for tensors kept in L1 that one unit writes and reads
  ([l1-residency.md](../guide/l1-residency.md)). Needs a gate that no peer's write can land there after a pruned
  barrier.
- [ ] Sparse attention: a chunk's time still grows a little with the context (100 ms at 32,768 positions, 118 at
  131,072, four layers), because each row scores every group ([attention.md](../guide/attention.md)).
- [ ] Tiles built from a few repeated rows by the mover, for broadcast operands.

## Decode

- [ ] **The fixed cost of a run** ([numbers](../learnings/performance-log.md)). Meter each lever before building it:
  - NC arriving at the barrier itself instead of handing DONE to B (~0.2-0.35 us a run);
  - B starting the next pair of a run while NC drains this one (~0.4-0.5 us a boundary);
  - the release multicast's registers computed once a list, with one of the above.
- [ ] **A step longer than one unit's L1** (1,344 positions at `head_dim` 64) under the reference contract composes
  through GDDR. Stream keys and values in blocks with a compact score row, bit for bit. Profile the composition at 2,048
  and 8,192 positions first ([attention.md](../guide/attention.md)).
- [ ] The attention mask is read as whole tiles though one row of each is used; and a step's mask takes 8 integer ops
  where one would do.
- [ ] `matmul::plan_in` charges `A` unpacked when it probes a block's fit, though the kernel runs it packed. At `K` =
  4096 no whole-`K` block fits, so an 8B's products get no weight read-ahead. Choose the width by measurement
  ([matmul.md](../guide/matmul.md)).
- [ ] Packer L1 accumulation judged again at 32 rows or on an 8B model; bounded at 2.5% of a product today.
- [ ] A BFP8 key/value cache as a named option.
- [ ] About 0.8 ms of a pipeline decode step is unexplained ([multi-card.md](../guide/multi-card.md#layer-pipeline)).
- [ ] **Short traces stall at random:** replays of 1.5-3.5 ms traces take 2-3 ms more, often every other one. Cause
  unknown. Time short traces by their fastest replay until it is found.

## Several users

- [ ] **Sequences that come and go in a batch**
  ([tt-models](../../crates/tt-models/README.md#several-sequences-at-once)): a position for each sequence, slots that
  join and leave, a paged pool instead of a whole cache each. `TracedBatch` shares one position. Its gate needs
  prompts of mixed lengths.
- [ ] 256-token prompts at batch 32 read together: 8,192 rows overflow the program cache, so they run one at a time.
- [ ] Batched attention's deal measured in the capture (it moves attention ~5%), and more attended lengths.
- [ ] At 131,072 positions Qwen4's round and guess do not fit the program cache together: about 10.5 MB of programs go
  back a call on the second card, for one user or two. What that costs is not measured.
- [ ] Several conversations' rows in one pipeline pass, instead of one conversation a pass.

## Models

**Qwen4-35B-A3B** ([README](../../crates/tt-models/src/qwen4/README.md))

- [ ] Agreement with the base model on longer prompts, and past the range where attention is dense. Today: 128 positions
  after prompts of 19-27 tokens.
- [ ] `assert_native_model` counts the n-gram rows' upload by size and token, not only as one allowed upload.

**Muse Glimmer 1.5** ([README](../../crates/tt-models/src/glimmer/README.md))

- [ ] Global attention over 263,040 keys: 20.3 ms an op alone (`1798212639`), about 3x its arithmetic's floor; 15.5 of it
  are unpacks and products.
- [ ] Attention's merge as one op (three now); masks and indices made once a step (~0.5 ms).
- [ ] Exchanges in BFP8: half the bytes, ~4 ms a step. Needs the agreement run again.
- [ ] A long prompt's copy to the host's memory is made at its end: over 2 s at 262,144 positions, in which nobody gets a token.
  Make it a chunk at a time as the prompt is read.
- [ ] The first request after a build without saved traces waits 7 s for its slots' rings to be put on the cards: put them there in the build.
- [ ] Agreement with the base model past 8,192 positions.

**Inkling 2 Mini, on hold** ([README](../../crates/tt-models/src/inkling/README.md))

- [ ] The served context and chunks: `tt-serve` defaults to 2,048 positions and 8-token chunks, the bench builds 8,448
  and
  128. Measure with `silicon_tp_inkling::probe_context_capacity_on_two_cards`, then raise the defaults. Default to two
  cards too: its default experts do not fit one.
- [ ] Attention by head over two cards ([proposal](../proposals/inkling-attention-tp.md)), or a layer pipeline.
- [ ] DSpark on the card: a verify trace that returns every row's choice and features, a rollback of the convolution
  states, the draft traced, an 8-row pass near a step's cost.
- [ ] Decode bounds not reached: free norms -13.2%, the message gates' `cat` -2.8%, the router's column copy -1.5%.
- [ ] Its planned capture was refused once a run in 2026-11 ("transfer side grows past a batch's room"). Check whether
  it still is, and find the op.

**NemoChonk (Mistral 5 Nano)** ([plan](nemochonk.md), [README](../../crates/tt-models/src/nemochonk/README.md)) — first user of the NVMe-backed KV staging ([proposal](../proposals/nvme-kv-staging.md), PR #67)

- [x] L0 checkpoint gate: plan, pattern, DSA sharing, every index tensor consumed once (`nemochonk` module).
- [ ] L1 CPU forward and determinism gates (burn-vllm ledger's L1).
- [ ] Sharded safetensors loader with FP8-block/MXFP4 repack; NVMe-staged weights (63 GB vs 32 GiB GDDR).
- [ ] Device model: DSA + indexer, GDP mamba2, wide residual, latent MoE, MTP, vision.

**Others** ([tt-models](../../crates/tt-models/README.md))

- [ ] An 8B-class model on the ladder at batch 1 and 32: Qwen3.5-9B (ungated), or Llama-3.1-8B-Instruct (needs access).
- [ ] An agreement gate of Qwen3.5-4B's performance contract against HuggingFace.
- [ ] Traced generation for Gemma 4 and MOSS-Image; MOSS-Image's text encoder on the card in a gate, and a derived
  bound.
- [ ] ResNet-18's eager forward was ~11% slower on 2026-10-27 than recorded: bisect, or accept the new number.

## Serving

[tt-serve](../../crates/tt-serve/README.md)

- [ ] Muse Glimmer's weights cannot be stopped midway while they load.
- [ ] Kept conversations on two cards that compute as one; the pipeline's two copies made at the same time.
- [ ] Slots for the other models (needs positions a sequence, above).
- [ ] `presence_penalty` for Qwen4 (its model card recommends 1.5 without thinking), and log probabilities.
- [ ] A silicon gate for Qwen3.5-4B served; `tt-serve-switch` timed with real models.

## Startup and traces

[traced-execution.md](../guide/traced-execution.md)

- [ ] Whether two cards building at once disturb each other's measured blocks: in the one cold start timed, two one-row
  products (`[1, 64, 64]`, 4 and 12 rows) kept the unshared product by 1% and 2.5%, where 33 of 34 earlier choices are
  the block. One more cold start each way, on a quiet host.
- [ ] **Trace snapshots** ([guide](../guide/traced-execution.md#trace-snapshots)): on by default, once served
  models have started from them for a while.
- [ ] Programs that do not have to be put back when traces alternate (~1.25 ms a MB).
- [ ] Traces evicted from GDDR and stored again on demand, only if GDDR binds.
- [ ] Traces captured automatically for a repeated graph under `Tt`.
- [ ] Trace size: 1.5 GB for the 1.7B, against tt-metal's 56-70 MB for an 8B. Programs that do not grow with length, and
  entries shared across units.
- [ ] The timing of block choices from the card's stamps: a loaded host can change a choice made by its clock.
- [ ] Old files removed from the cache root.

## Two cards

[multi-card.md](../guide/multi-card.md). Tensor parallelism is the long-term direction and its code stays; no work on
it is scheduled.

- [ ] Column- and row-split products over more than 32 rows of `A`, so that dense models prefill in long chunks.
- [ ] More readers of a cache placed by heads: the long-context repack, block writes (batches), a bias and sinks.
- [ ] Split forms for Qwen3.5's hybrid layers and Gemma 4.
- [ ] The pipeline's hop striped over both links (1.66x at 128 KiB, one way).
- [ ] Mesh training traces; packed BF16 on a mesh (widened to F32 today).
- [ ] The Ethernet mover: TX queue 2's accept-ahead, a landing check of RX queue 2, a pause while the link retrains, a
  doorbell pushed into E1's L1 instead of polled.
- [ ] More than two cards; a physical p300.

## Training

The plan, with ordered phases and acceptance gates, is [training.md](training.md). Open items:

- [ ] **`tt-mnist --fusion` panics** in burn-fusion (`Should have handle for tensor`), as last run in 2026-11, and no
  gate runs it. Reproduce, fix, add a smoke entry.
- [ ] `TracedTrainingStep` with an optimizer that has moments: no gate covers one. Then a fused AdamW with F32 master
  weights.
- [ ] LoRA on the generic Llama loader, timed beside tt-train; then data parallel over the adapters only.
- [ ] Fused forward and backward kernels: LayerNorm, cross-entropy, attention, SwiGLU.
- [ ] Paths that still run in small pieces: convolution's backward, `max_pool2d_with_indices`, average pooling,
  grouped and 3-D convolutions, pooling where `C % 32 != 0`.
- [ ] A BF16 training contract with a loss-curve bound against F32; BF16 gradients in data-parallel training.
- [ ] Parameters updated in place in a traced step (estimated 2-5%; measure the copies first, drop it under 3%).
- [ ] The tiny transformer's eager step is ~10% slower on every tile than on one.

## Burn backend and conformance

[burn-op-notes.md](../guide/burn-op-notes.md), [burn-conformance.md](../guide/burn-conformance.md)

- [ ] **`Tt`'s bits depend on the ops around a sigmoid.** burn-fusion hands over Burn's composition, which runs as the
  native op only where the fuser sees all of it in one block. Always replace it, with a gate whose stream straddles
  blocks.
- [ ] `with_numerics` and `with_matmul_mode` do not reach `Tt`'s ops, which run on another thread.
- [ ] Native `scatter_add` for a row of indices: Burn's composes one op an index.
- [ ] Gathers without host-named addresses: BFP and F16 tables, rank 3 and more, `select` on other dimensions,
  per-element `gather`, `deform_conv2d`'s corners.
- [ ] BF16 `slice_assign` of whole tile rows copies a value at a time; route it as `scatter_nd(Assign)`.
- [ ] Element-wise ops between a head-split view and a plain tensor of its shape are refused.
- [ ] `powf(inf, subnormal)` is NaN here and `inf` in Flex. `atan2` does not broadcast.
- [ ] Faster `MatmulMode::Accurate` (19-64x the fast one) and `Exact`; the `step68` and `step85` bounds re-derived with
  `step158`'s term; specification models a fidelity phase.
- [ ] Separable `interpolate`, once a real model needs it.
- [ ] Batched readback of many tensors.
- [ ] Bool scalars under `Fusion` hit a `todo!()` in burn-fusion 0.21: refuse by name.
- [ ] Conformance: silicon lists for `--fusion`, `--exact` and `--accurate`; one full silicon run to quote new counts;
  the BF16 CTC gradient; `--strict` in CI; `check-no-flex-in-backend` over other host backends; no host random
  numbers.
- [ ] `memory_cleanup` and persistent allocations do nothing; a gate behind Burn's `BackendIr` router; a run with Burn's
  `Learner`.

## Firmware and hardware

[silicon-operating-notes.md](../learnings/silicon-operating-notes.md), [isa-coverage.md](../learnings/isa-coverage.md)

- [ ] Room in B's image: run `cargo xtask fw-size` before a large change. The first candidate is the `profile` stamps
  inlined into `run_record`. Cold op families could load as validated L1 code.
- [ ] Barrier pruning checked against declared tensors: the L1 half. The GDDR half is in `step283_l2_graph`.
- [ ] Units of one op whose multicasts meet on NoC #1 (`sandwich::linked` over several tile rows; opt-in,
  `TT_OPERAND_REUSE=mcast` and `TT_RESIDENCY_ROWS=mcast`). For `linked`: groups as rectangles of units, one hub each at the
  highest row and column, then a build-time refusal of an op whose trees meet. One hub makes every inverse of its
  group: measure a Glimmer chunk.
- [ ] Recovery after a refusal inside a launched pair is unverified on silicon (`step413_combine_dense`).
- [ ] Reclaim B's mailbox bytes left by the deleted encoded reads (`dm::RESERVED_ENDPOINTS`).
- [ ] The `ttinsn_t1` experiment image overflows T1's slot: slim or retire it.
- [ ] Does a reader of ours leak NoC virtual-channel state? tt-metal saw ~20% loss after a DRAM-sharded reader.
- [ ] Unprobed RISC-V hazards 1, 4, 5, 6, 8 and 10; `Dst` exclusivity across threads as a type.
- [ ] FP16 packing of special values against silicon constants (`measured::SILICON` in `step143`).
- [ ] Negative controls for the `step79`, `step80` and `step81` gates.
- [ ] A check of the ARC firmware's version; upstream errata reconciled (tt-metal#16439).
- [ ] 8- and 16-bit integer dtypes (each of Burn's integer operations wrapped to its width): only with a consumer. FP8
  (E4M3) weight storage, if a five-bit-exponent product pays.
- [ ] Burn's portable quantization: only with a consumer.
- [ ] If a bit-exact gate fails once and passes on a rerun, suspect Blackhole's di/dt non-determinism before the code,
  and record it in the operating notes.

## Code

- [ ] **Losing knobs still in the code:** `TT_FOLLOW_RUNS`, `TT_BF16_PLANS`, `TT_IDLE_AHEAD_EARLY`, `dm::READ_FAST`
  ([failed-approaches.md](../learnings/failed-approaches.md)). `TT_ROW_PRODUCTS`' comment says it was deleted.
- [ ] `Session` (over 21,000 lines) split into program cache, residency, product planning, traces and transfers.
- [ ] One matmul entry through `TileOp`: retire `matmul_on`'s host-staged path. Port `rms_norm`, `rope`, `argmax` and
  `gather_rows` as they are touched.
- [ ] One typed configuration: every `TT_*` value validated the same way, process-wide switches moved into the session.
- [ ] `l1::Requirements::fuse` has no production caller. `tt-mnist` ships and depends on burn-flex: decide whether it
  may.
- [ ] Typed errors for `session.rs`' `unwrap`s.
- [ ] Doc comments attached to the wrong item in `inkling.rs`, `moe.rs` and `qwen4/model.rs`.

## Tooling and tests

- [ ] `cargo xtask parity`: both stacks on one card, one table.
- [ ] `cargo xtask conformance --silicon` does not check the card lock, as `silicon` and `bench` do.
- [ ] `with_devices` and `with_mesh_device` open cards `0..n` whatever `--device` says. The lock guard refuses what it
  knows.
- [ ] The profile mode: refused on a mesh; prefill chunks replay too few times to be covered whole; a profile does not
  say which commit, card and settings it was run with.
- [ ] Plans that predict time better: matrix products beyond `matmul_dram_inner`, and the changes in `plan-misses.tsv`.
- [ ] The profile mode's three stamps in a row checked for the timestamper's repeats and drops.
- [ ] BAR4 mapped lazily (`Kmd::open`): about 0.6 s of every process that opens a card.
- [ ] A target directory a feature set, so that `--profile` does not rebuild everything; weights loaded once a session.
- [ ] One command that picks and runs the gates a change affects.
- [ ] SFPI as a pinned oracle ([recipe](../guide/adding-an-op.md#cross-check-against-sfpi-development-only)).
- [ ] `silicon_link_bringup` run on the cards in its `fresh` and `stale` forms, if no run is on record.
- [ ] Silicon gates on a nightly runner: CI has only the simulator.
- [ ] For a published crate: a LICENSE file (and the documentation's CC BY-ND question), a pinned toolchain, firmware
  embedded for crates.io, an API review, Burn's dispatch upstream.

## Not planned

An x280 dispatcher ([proposal](../proposals/x280-on-card-dispatch.md)), a prefetcher on the DRAM cores, a persistent
decode chain (paused after its handoff was measured), Qwen3.8-27B, and `burn-onnx` models. Two kernel changes are parked
with their bounds in the [hypotheses register](../learnings/dataflow-compiler.md#13-hypotheses-register): T0's base
rewrite for each `B` tile (H23) and the reload's switch by configuration bank (H22).
