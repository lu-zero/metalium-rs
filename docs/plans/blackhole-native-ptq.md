# Plan: Blackhole-native post-training quantization (PTQ)

**Goal.** Hold weights in BFP4, and in BFP2 where a matrix allows it, within
[ADR 0008](../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)'s thresholds, with nothing added
at inference. BFP4 nearly halves BFP8's traffic (576 B a tile slot against 1,088 B; BFP2 320 B), and both multiply in one
fidelity phase against BFP8's two.

**Scope.** Only formats the unpacker reads natively: BF16, BFP8, BFP4, BFP2. No unmeasured `FP8`, `INT8` or `BFP*a` codes
and no dequantization in the SFPU ([dataflow-compiler.md](../learnings/dataflow-compiler.md) T2).

The tool, how it rounds and how to run it: [crates/tt-quant](../../crates/tt-quant/README.md). This document holds what is
left to do, for whoever takes it up next.

## What the hardware decided against

- **SmoothQuant / AWQ scales on a matrix's inputs.** An exponent is shared by 16 *outputs* of one input channel, so an
  input scale multiplies a group and its error alike. The scales and reorderings that help act on outputs (`--equalize`).
- **A Hessian-weighted exponent choice.** For the same reason the weight inside a group is one number: plain least squares.
- **A container of its own (`.ttq`) for accuracy.** BF16 holds every block-float value, so a quantized model is an
  ordinary safetensors checkpoint and a manifest. Packed tiles on disk are a question of startup time only: see below.

## Where it stands

| Model | State |
|---|---|
| SmolLM2-1.7B, the test vehicle | Settled: 24 of 96 matrices in BFP4 pass and take about 5% off a decode step; BFP2 never passes ([log](../learnings/performance-log.md#smollm2-17b-which-matrices-can-take-bfp4-or-bfp2-2026-12-26-host-and-card-0)) |
| Muse Glimmer 1.5 | Done, BFP8 stays the default. 26.2 GB of 28.3 is the smallest mix within the floors. One of 18.0 GB misses them, takes 18% off a decode step, answers tool calls and Python as well as BFP8 and Rust probably worse; it is served only on request ([log](../learnings/performance-log.md#muse-glimmer-15-in-fewer-bits-its-mixes-and-what-one-gains-2026-12-27-cards-0-and-1)) |
| Qwen4-35B-A3B | Not begun. The next model |
| Inkling 2 Mini | On hold with the model |

`tt-quant` has the calibration text, the rounding, the search for a mix within a goal and the export
([README](../../crates/tt-quant/README.md)); `tt-serve --quantized <dir>` serves a mix of Glimmer's; `tt-serve-answers` compares
two servers on tasks with known answers. BFP8 is the default everywhere.

## Open work

In the order to take it up. Each item stands alone.

### 1. Qwen4: a BF16 operand for its dense products

Not quantization, but the same traffic: every group of output columns reads the same F32 rows of `A` again, about 13 GB a chunk
of 256 rows. SmolLM2 and Glimmer read a BF16 `A` under the performance contract, Qwen4 does not.

- [ ] Port commit `f5035222` (branch `perf/qwen4-bf16-operand`, on the development host only: not pushed). It rounds `A` once where it is
  made, for the DeltaNet's projections, the gated attention's and the hyper-connection's, and leaves the experts alone. It
  is older than the pipeline and rounds, and conflicts with main in `qwen35/{attention,delta_net,layer}.rs`,
  `qwen4/hyper.rs`, `qwen4/model.rs` and `qwen4/model/{loader,eager,fixed}.rs`:
  write it again from the diff rather than merge it.
- [ ] Screen it with `qwen4_traced_generation` and `TT_QWEN4_LAYERS=4` on one card, then the whole model's agreement
  (`silicon_tp_qwen4::the_whole_model_as_two_stages_agrees_with_transformers`) and speed (`qwen4_pipeline_generation_on_cards`), both
  arms on one build. It changes the arithmetic, so the agreement decides first.

### 2. Qwen4: its matrices in fewer bits

About 37 GB in BFP8 over two cards, most of it experts: 40 layers of 256, eight read a token. The checkpoint is FP8, which
`qwen4/experts.rs` makes F32 exactly.

**What the cards allow today.** The experts of a layer are one matrix a projection (`DenseExperts`: `gate`, `up`, `down`), and a
matrix has one format. So a mix can choose by layer and projection with no kernel work; formats that differ between the experts
of a layer need several banks a layer and a routed product over them. Start without that.

- [ ] **The ceiling first.** Put every expert in BFP4 with the packer's own rounding (`experts_format` in `qwen4/model.rs`) and time a decode round
  and a chunk. A round is held up by requests as well as bytes
  ([log](../learnings/performance-log.md#where-a-qwen4-round-goes-3015-ops-held-by-requests-and-one-unit-2026-12-27-cards-0-and-1)). If the
  gain is small, stop here: the rest is days of work.
- [ ] **`Stages` for Qwen4** (`crates/tt-quant/src/stages.rs`; `src/glimmer.rs` is the model to follow for one that no host holds): its
  layers one at a time, and the activation each matrix reads. A DeltaNet layer, an attention layer and the hyper-connections
  each have their own sites.
- [ ] **A second moment an expert**, from the tokens routed to it. Eight of 256 experts take a token, so the 98k tokens of the other
  sets give an expert about 3,000 on average, for matrices of 2,048 inputs, and the rare ones far fewer. Plan on 500k tokens or
  more, and under some count of tokens round to the nearest value (`Values` from `grid`) instead of by GPTQ.
  `calibration_set.py` draws the text.
- [ ] **Leave alone what chooses:** the router, the shared expert's gate and the attention's indexer stay as `storage_plan` has them. A
  rounding there changes which experts or keys are read.
- [ ] **The disk.** BFP4 and BFP2 banks as BF16 are about 70 GB a format. Keep BFP4 alone at first, or write packed tiles (about
  0.8 B a weight for both).
- [ ] **Solve, export, load.** One trace can measure every mix, as Glimmer's does (`burn_tt::overwrite`: BFP8 holds every BFP4 and BFP2 value).
  Then a loader that reads the exported matrices over the checkpoint's (`Checkpoint::open_quantized` is Glimmer's), and Qwen4 in
  `EngineConfig::quantized`.
- [ ] **Judge it** by the floors below, `tt-serve-answers` against BFP8, and the speed of both on one build.

### 3. Muse Glimmer: what is left

Nothing here blocks the rest.

- [ ] **A mix between the two,** if the owner wants the speed without the loss in Rust: 21 to 25 GB, chosen with `solve --min-pcc` and
  judged by `tt-serve-answers ask --only rust` at two efforts before its speed is measured. How much of the 18% is left at that size
  is not known.
- [ ] **`--equalize` for Glimmer**, only if a smaller mix within the floors is worth days: the form for its layers is not written (an output
  gate on attention, extra norms, and groups of 16 outputs that must not straddle the two cards' halves). On SmolLM2 it was not
  worth its cost. It needs the second moments again (`moments --card 0`, about 80 s a layer).
- [ ] If plain GPTQ is still the choice after Qwen4, delete `refine`'s options (`--equalize`, `--align`, `--tune`) and record that they lost. If
  not, `tt-quant` needs a command that tries those that apply to a model and keeps the best on held-out text. `--tune` was never
  compared: its gradients run on the host. Rank options over a whole model: over a few layers `--align` wrongly wins.

### 4. Packed tiles on disk, and whether to publish a checkpoint

**Ask the owner before building or publishing anything.** The question is whether a file of packed tiles (dense, without headers:
1,088 / 576 / 320 B a tile for BFP8 / BFP4 / BFP2) would start a server sooner than the BF16 checkpoint, and be worth putting on
Hugging Face.

- [ ] Measure first. A start from saved traces already takes 43 to 45 s with weights packed by the strip
  ([log](../learnings/performance-log.md#two-servers-starts-from-saved-traces-weights-packed-by-the-strip-2026-12-26-cards-0-and-1)): find how
  much of that is reading and packing weights, which is all that packed tiles could save.
- [ ] Before any mix is published: its agreement, its answers (`tt-serve-answers`), and the base model's licence.

### 5. BFP8 key/value cache

- [ ] An opt-in for long contexts, half BF16's memory. BFP8 lost on `attention_bounded` at 263,040 keys without a native
  unpack path ([failed-approaches.md](../learnings/failed-approaches.md)): measure attention first, and keep it only if
  accuracy and either speed or capacity win.

## What is kept, and what it costs to make again

None of it is in the repository. On the development host it is under `target/quant/` of the worktree `metalium-rs-ptq`, 134 GB:

| What | Size | To make it again |
|---|--:|---|
| Glimmer's bank, BFP4 and BFP2 (`muse-glimmer-1.5/bank`), with the scores of every mix measured | 96 GB | its moments (52 layers, 80 s each on one card), then `quantize`, about 3 minutes a layer on the host |
| Its 18.0 GB mix (`gm-mix-0.99`) | 38 GB | `export --min-pcc 0.99` from the bank, minutes |
| Calibration and held-out texts (`*/calibration.jsonl`, `*/held-out.jsonl`) | 2 MB | `calibration_set.py` |
| Tasks (`tasks/raw`) and both servers' answers (`answers-*.jsonl`) | 5 MB | [tt-serve's README](../../crates/tt-serve/README.md#whether-its-answers-are-right) says where the tasks come from |

SmolLM2's bank and mixes and Glimmer's moments are deleted. The bank can go once no other mix of Glimmer's is wanted.

## What to know before starting

- **Rank mixes on held-out text and hold them to the gate's own prompts.** The two disagree in both directions: SmolLM2's prompts
  were the easier set, Glimmer's the harder.
- **Compare arms on one build,** with the same saved setup: a build that differs in anything times other block choices.
- **A two-card test ended by its time limit breaks the next job on the cards.** Raise its limit in `xtask/src/silicon/long.rs` first.
- **A narrower weight can fall off a fast path** that was only written for BFP8, as the weight stream was. Compare the chunk as well as the
  decode step, and look for a product whose route changed.
- **ttsim has no BFP2 product** ([ttsim-divergence.md](../learnings/ttsim-divergence.md) row 121): those run on a card only.

## Not scheduled

### A low-rank correction beside a BFP2 matrix

**When to take it up:** a model has to fit in less memory than its best BFP4 mix takes, and BFP2 alone fails on the
matrices that are left.

**The idea.** Store `W` as `Q + A B`: `Q` in BFP2, `A` `[K, r]` and `B` `[r, N]` in BF16. The correction restores the few
directions in which BFP2's error moves the product most.

| 2,048 x 8,192 matrix, tile slots | MB | Against BFP4 |
|---|--:|--:|
| BFP4 | 10.49 | |
| BFP2 | 6.29 | -40% |
| BFP2 and rank 32 in BF16 | 6.97 | -34% |
| BFP2 and rank 64 | 7.64 | -27% |
| BFP2 and rank 128 | 9.00 | -14% |

**Finding `A` and `B`.** Offline, in closed form with what `tt-quant` has: with the inputs' second moment `L L^T` and the
rounding error `E = W - Q`, the best rank-`r` correction for the calibration inputs is the truncated singular value
decomposition of `L^T E = U S V^T`, `A = L^-T U_r S_r` and `B = V_r^T`. Rounding `W - A B` again and repeating should help.

**What it costs.** Two more products and an addition for each corrected matrix. BFP2 and BFP4 both multiply in one
fidelity phase, so BFP2 saves traffic, not arithmetic: the correction can pay where a product waits for GDDR (decode) and
can only lose where it waits for the matrix unit (prefill). Screen the added ops on a card before building the fit
(`x A` is narrow, and a small product costs about as much to issue as a large one).

### Training with quantization on

Probably the strongest option for BFP2, whose values are only -1, 0 and 1 times a power of two, and the most expensive. It
waits for language-model training on the cards ([roadmap.md](roadmap.md)).

## Accuracy floors

| Model | Floor |
|---|---|
| SmolLM2-1.7B | top-1 and top-5 >= 98%, mean PCC >= 0.994998 (`step269_performance_contract`) |
| Muse Glimmer 1.5 | top-1 and top-5 >= 98%, mean PCC >= 0.995 (`step398_glimmer`) |
| Qwen4-35B-A3B | top-1 and top-5 within 2 points of the emulated reference, PCC >= 0.98734 |
