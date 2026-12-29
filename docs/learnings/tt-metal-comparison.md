# tt-metal beside this stack

How tt-metal (TT-Metalium, LLK, TTNN, `tt_transformers`) does what this stack does, which of its concepts we adopted
or rejected and why, its published numbers, and how to compare again. The measured same-card table is in the
[scoreboard](performance-scoreboard.md#parity-with-tt-metal-same-card).

tt-metal paths are at revision `a11d86c19d3` (`v0.81.0-dev`) unless a row names a commit; line numbers drift, so
search for the quoted name. *Derived* marks our arithmetic from published times. Shipped crates never depend on
tt-metal: it is a reference and a measuring stick.

## Verdict by layer

| Layer | Ours | tt-metal | Verdict |
|---|---|---|---|
| Kernel model | Resident interpreters: B reads, NC writes, T0-T2 push host-built Tensix streams; T1 also runs host-validated fused `.ttinsn` code | Per-op C++ compiled at run time, a compute kernel three times; a disk cache | **Keep ours.** No kernel compile latency, every check on the host. At 64+ readers the memory binds, not the interpreter. The cost is B's image size |
| Dispatch | The host builds lists; traces replay from GDDR | Prefetcher and dispatcher cores (a Tensix column); 1.29 us a traced program at the least | Behind on fixed cost an op, ahead on cores: 120 against 110 |
| Data between ops | Operands from GDDR; planned residency in L1 for captured graphs; pulls from holders; multicast opt-in for products | L1-sharded activations placed by hand per model; operand multicast gated by semaphores | Ours needs no per-model configuration; theirs wins on products of many rows |
| Matmul, one row | `K` streamed over 64-96 units | Computed on the 8-24 cores that read DRAM | **Ours is ahead** |
| Matmul, many rows, and prefill | Measured blocks | 2-D multicast or `minimal_matmul` | **Theirs is ahead**, 1.7-4.6x a product |
| Numerics | A bit-exact reference contract and a deterministic performance contract ([ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md)) | BFP8/BFP4 weights, HiFi2/LoFi, packer L1 accumulation; top-k and PCC thresholds | Different aims |
| Attention | Streams blocks of keys; a fast one-op form | Flash decode: 512-position chunks, up to 16 cores a head, a tree reduction | Same principle; the reduction order changes the bits, so it is the performance contract's |
| Serving | [`tt-serve`](../../crates/tt-serve/README.md) | vLLM plugin, paged attention, 32 users | Theirs is broader |
| Training | Burn's autodiff, traced steps, two-card data parallelism | tt-train: fused forward and backward kernels, AdamW with F32 master weights, LoRA, GRPO, DDP | Theirs is broader |
| Multi-card | Two cards: tensor parallel, layer pipeline, data parallel ([guide](../guide/multi-card.md)) | Fabric routing, collectives, Galaxy | Theirs is broader |

## tt-metal's published numbers, one Blackhole card

| Workload | tt-metal | Source |
|---|---|---|
| Llama-3.1-8B, p150, batch 1 | ~38.5 tokens/s with greedy argmax, ~22 through the full sampler (~19.5 ms a token) | commit `0a0510e7fc1` (#48886) |
| the same, batch 32 | 42.0 tokens/s a user (23.76 ms a step), first token 53 ms, top-1 91.2 / top-5 98.6 | `models/model_targets.yaml:694-701`, `cc9c295fdf0` |
| the same, two p150, data parallel | 18.6 tokens/s a user | `models/README.md:22` |
| Llama-3.1-8B, tensor parallel over four dies (QB2) | 131 tokens/s a user in CI | `models/demos/llama31_8b_qb2` |
| gpt-oss-20b, p150, batch 1 | 14.73 tokens/s, first token 541 ms | `model_targets.yaml:537-548` |
| Decode products of the 8B, 32 rows, p150b, BFP8 HiFi2, 2 readers a bank | W1/W3 129 us (454 GB/s), W2 127 (462), QKV 65 | `f2c0b2623fe` |
| GEMM, p150, 11x10, out of the box, operands in GDDR | 239.5 TFLOPS BF16 HiFi2, 472 BFP8 LoFi, 517 BFP4 LoFi | `tech_reports/GEMM_FLOPS/GEMM_FLOPS.md:339-430` |
| GEMM, 11x10, tuned, `A` and the result in L1 | 268.0 TFLOPS BF16 HiFi2, 142.4 BF16 HiFi4, 527.0 BFP8 LoFi | the same, "All Data" (read 2026-12-27) |
| GEMM, 13x10, tuned (130 tiles, more than any card here has) | 317.6 TFLOPS BF16 HiFi2, 168.55 BF16 HiFi4 | the same |
| ResNet-50, p150, batch 16 / 32 | 11,864 / 14,958 images/s (BFP8, LoFi) | `.../resnet50/blackhole/tests/test_perf_device_resnet50.py:16-21` |
| ViT-base, p150, batch 10 | ~3,700 images/s (BFP8, HiFi2) | `.../vit/blackhole/README.md:26` |
| A traced program's dispatch | 1.29 us minimal, 1.67 with circular buffers on every core, ~4.6 with 8 kernel groups | `pgm_dispatch_blackhole_golden.json` |
| The gap between two traced ops | 2.08 us; 4.60 from pack to unpack | `op_to_op_blackhole_golden.json` |
| DRAM reads, 8 readers each beside its bank | CI floor 490 GB/s of 512 | `tests/scripts/test_moreh_microbenchmark.py:815` |
| Fabric on p150 x4, a hop | 0.68 us at 16 B, 0.82 at 4 KiB | `golden_latency_summary_blackhole_p150_x4.csv` |
| Two-device collectives, 4-16 KiB (Galaxy-style runs, not cabled cards) | `all_gather` 4.6-5.0 us, `reduce_scatter` 4.7-5.1, `all_reduce` 9.5-10.8 | `results/FULL_blackhole_bfloat16_8192.md:573-585` |

**Reading them.** Published tokens/s assume greedy argmax. The 8B at batch 1 moves about 330 GB/s (*derived*: 8.5 GB
of BFP8 weights in ~26 ms). Wormhole figures (`llms.md`, `Saturating_DRAM_bandwidth.md`, the 1B and 3B rows of
`PERF.md`) do not carry over to a p150.

## The same-card baseline

- **tt-metal:** v0.77 (`d53c2a71fb0`), fenced to card 1, 1350 MHz, a 110-core grid, 2026-11-09.
- **Model:** the same SmolLM2-1.7B checkpoint through `tt_transformers`' `simple_text_demo`; Qwen3.5-4B through
  `models/demos/blackhole/qwen36`; product benches at the 1.7B's shapes.
- **Results:** batch 1 10.55 ms (BFP4/BFP8), 11.3 (all BF16), 12.24 (accuracy); batch 32 24.82 ms, 1,289 tokens/s;
  first token 18.3 ms after ~120 tokens; the products of a step at 32 rows 7.34 ms BF16 HiFi2, 11.61 HiFi4, 4.22 BFP8
  LoFi. All tables and conditions:
  [log](performance-log.md#tt-metal-on-the-same-card-smollm2-17b-and-its-products-2026-11-09-card-1).
- **What it showed.** At batch 1 tt-metal is bound by computing on 8 reader cores (BF16 HiFi4 at ~295 GB/s), so our
  wide spread wins. At 32 rows and in prefill its multicast and packed formats win.
- Neither all-BF16 with an FP32 `Dst` nor the head's largest split fits its L1 at this model's shapes.

## How tt-metal does it

Only what bears on a decision here.

**Decode matmul.** The DRAM-sharded factory computes on the cores that read DRAM: `per_core_N_compute = div_up(N,
num_workers)` (`matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp`). The 8x8 grid only holds the
L1-sharded activation, multicasts it and receives the result. A core absorbs 45-90 GB/s of BFP8 at 32 rows, so it
needs two readers a bank.

**Prefill matmul.** 2-D multicast from DRAM-interleaved operands (`MatmulMultiCoreReuseMultiCastProgramConfig`). On
Blackhole `M` is capped at 512 rows and longer sequences are reshaped into chunks; the grid is at most 8x8. The first
core of a row reads its `A` block and multicasts it, the first of a column does so for `B`; receivers raise a
semaphore when they have room.

**Attention.** `sdpa_decode` streams K and V from DRAM in chunks of up to 512 positions, so its L1 use depends on the
chunk and the head, not on the length. Up to 16 cores share a head and reduce in a tree. q/k chunks in prefill are 64
below 2,048 tokens, 256 from there.

**Traces.** A trace holds dispatch commands, not kernels: binaries sit in a DRAM buffer a program and reach each
core's 69 KiB kernel-config ring (`bh_hal_tensix.cpp`, `default_l1_kernel_config_size`). `SimpleTraceAllocator` evicts
from that ring what is used farthest in the future. Only one program must fit, because kernels take `num_tiles` as a
run-time argument. An 8B decode trace at batch 32 is 56-70 MB (`model_trace_region_sizes.yaml`). Ours are larger: a
stream of entries per unit where theirs is one multicast packet a program. tt-metal traces prefill only at short
lengths, since the gaps between long ops are already small.

**Sampling.** Temperature, top-k (at most 32) and top-p on the card, in a trace of its own; a multicore argmax for
greedy.

**Weight prefetch.** A worker-core prefetcher, and on Blackhole one that runs on the DRAM cores (DRISC; firmware
bundle 19.12.0 or later). On one p150 its published gains are modest. We have no loader for DRISC.

**SFPU.** Every `TTI_*` macro is a `.ttinsn` word. Push-bound code is answered with `REPLAY` and `SFPLOADMACRO`: an
accurate BF16 `exp` records a 15-17 instruction body and issues one replay a row. Instruction gathering is off on
every core (`configure_gathering`, tt-metal#16439), as here: a replay recorded with gathering on is a hazard. `REPLAY`
has 32 slots, split between FPU and SFPU users by convention.

**Matmul fidelity.** `ttnn.matmul` with a program config or a grid defaults to **LoFi**; without one, HiFi2, or LoFi
when both inputs are BFP, or HiFi4 when both are FP32. FP32 operands pass through TF32 source registers there too
(`accuracy_tips.md`). `tt_transformers` uses BFP8 weights at HiFi2, BFP4 `FF1`/`FF3` at LoFi in its performance mode,
and a BFP8 cache.

**Accuracy.** Held by thresholds: teacher-forced top-1 and top-5 against HuggingFace, PCC 0.99 a block and 0.86-0.94 a
model. **Blackhole can be non-deterministic run to run:** on marginal dies a matmul under di/dt load from about four
co-active cores is not bit-exact (`tests/didt/test_matmul_run_to_run_determinism.py`, a nightly gate). A bit-exact
gate of ours that fails once and passes again may be meeting it: check that before suspecting the code, and record the
occurrence in the [operating notes](silicon-operating-notes.md).

**NoC and DRAM.** One NoC an endpoint, as our `DramChannel` rules: the DRAM arbiter drops requests when both NoCs
drive one endpoint fast (SYS-1419, `test_dram.cpp`). `test_dram_sharded_then_1d_matmul.py` documents a virtual-channel
state leak after a DRAM-sharded reader that costs ~20% of DRAM reads; we have not checked our readers for it.

**Ethernet.** Kernels on ERISC1 use NoC #1 because base firmware on ERISC0 uses NoC #0, as our E1 image does. Their
two-ERISC mode also takes E0, after base firmware saves its state; we never touch E0.

**Versions.** The hard minimum firmware is 18.10.0; Blackhole installs ask for KMD 2.8.0 and bundle 19.8.1; two-ERISC
mode needs Ethernet firmware 1.7.0. We read these tags (`tt_isa::arc::tag`) but refuse no version.

## Concepts: adopted, different, missing (G1-G16)

Code and documents cite these ids.

| Id | tt-metal's concept | Here |
|---|---|---|
| <a id="g1"></a>G1 | Logical and padded shape, `fill_pad` | **Adopted, stricter.** The hardware computes whole tiles, so padding reaches anything that accumulates. A tensor says what its padding holds (`Pad`), an op what it needs and leaves (`OpPadding`), and the session refills edge tiles only when they differ |
| <a id="g2"></a>G2 | Rank-N tensors as stacks of padded matrices | **Adopted**, with strided views; each leading slice pads on its own, so every kernel stays a 2-D kernel |
| <a id="g3"></a>G3 | Blocking along `K`; packer L1 accumulation | **Adopted** by reloading the FP32 partial into `Dst`, which keeps the order of additions and so the bits. Packer accumulation sums blocks apart: other bits, and measured below its line ([failed-approaches.md](failed-approaches.md)) |
| <a id="g4"></a>G4 | `Dst` subblocks and half-sync | **Adopted** (`tile_op::dst::DstPlan`): one row of up to four FP32 tiles, `A` held in `SrcB` |
| <a id="g5"></a>G5 | Circular buffers: a FIFO of pages | **Different.** Rings are planned with every other buffer (`l1::Requirements`) and credited by batch. Tensix semaphores are 4-bit and saturate at 15, so a longer ring's counters must be L1 words |
| <a id="g6"></a>G6 | Reader, compute and writer on two movers and two NoCs | **Adopted:** B reads on NoC #0, NC writes on NoC #1 |
| <a id="g7"></a>G7 | Multicast, L1 semaphores, core ranges | **Adopted where it pays:** barrier releases and several fused ops multicast; products can (`Reuse::Multicast`, `TT_OPERAND_REUSE=mcast`), opt-in: the same block ran 1.3-1.55x faster, but on the whole grid the default's measured blocks reached 70.5-76.9 TFLOPS against 61.8-67.5 ([H1](dataflow-compiler.md#13-hypotheses-register)) |
| <a id="g8"></a>G8 | Command queues, events, traces, host memory | **Adopted in part:** asynchronous enqueue, traces in GDDR, host DMA. No dispatcher core: every Tensix tile computes |
| <a id="g9"></a>G9 | A data format a tensor | **Adopted** (`tt_isa::format`): a slot sized by format and rounded to 64 bytes, so any slot copies to any other |
| <a id="g10"></a>G10 | Compute-kernel configuration per op | **Different.** A numeric contract per device (`Numerics`) chooses fidelity and formats. Burn has no per-op setting |
| <a id="g11"></a>G11 | `*_init` between ops that share unpack, math and pack state | **Different and safer.** A program sets all the state it reads, since a kernel inherits whatever ran before; the SFPU interpreter refuses a program that reads what it did not set |
| <a id="g12"></a>G12 | L1-sharded activations, configured by hand | **Different:** a residency plan over each captured graph ([guide](../guide/l1-residency.md)) |
| <a id="g13"></a>G13 | Watcher, waypoints, device print, profiler | **Partly:** a profile mode ([profiling.md](profiling.md)), checks before the device, a stalled tile's state with `TT_STALL_DUMP=1`. No waypoints and no device print |
| <a id="g14"></a>G14 | Mesh, fabric, collectives | **Two cards only:** exchanges between their L1s, an all-reduce for training. A reduction's order is part of the result, so the op states it |
| <a id="g15"></a>G15 | Tiles smaller than 32x32 | **Missing.** A one-row operand takes whole tiles; the one-row kernels read and compute the live rows alone |
| <a id="g16"></a>G16 | A device-op protocol: validate, specs, program, hash | **Partly:** `tile_op` holds element-wise, reduction and matmul; other ops are their own builders |

## Deliberately different

Do not change these toward tt-metal.

- **Instruction streams as data, not compiled kernels.** An op is a builder and a gate with no firmware change, a
  program is cached by its words, and every hazard is checked on the host.
- **The program cache is keyed by the words themselves**, with GDDR addresses in records, so a key cannot drift from
  its program.
- **The L1 planner** shares buffers by lifetime, hands out handles that cannot be forged, and is checked
  independently. tt-metal indexes circular buffers by hand.
- **A 16-byte header on every tile slot**, so any slot is an operand slot and alignment cannot be got wrong, for ~1.6%
  of FP32's GDDR.
- **A base per channel** in a tensor's reference, not one offset for every bank: less fragmentation.
- **Bits, or a stated bound, as the test.** An accumulation order is part of an op's result, so a change of order
  needs its contract.
- **One execution path** on simulator and card. There is no slow dispatch.
- **A gate on ttsim before the card**, since a bad NoC access can take the host down.

## Findings and fixes (F1-F27)

The 2026-10-26 review's list, which documents and the log cite.

| Id | What | Outcome |
|---|---|---|
| F1 | A same-card baseline | Done: above |
| F2 | One Ethernet hop | Measured: 1.48 us at 4 KiB ([scoreboard](performance-scoreboard.md#memory-noc-and-ethernet)) |
| F3 | Program size independent of length | Done: loops in the kernels, paged programs |
| F4 | Trace size | Reduced; still a stream a unit |
| F5 | Streamed attention | Done ([guide](../guide/attention.md)) |
| F6 | `SFPLOADMACRO` and replay for transcendentals | Replaced in the main by fused `.ttinsn` code |
| F7 | On-card top-k and sampling | Done |
| F8 | Packed weights | Done: the performance contract |
| F9 | Fidelity apart from structure in products | Measured: structure binds, not fidelity ([scoreboard](performance-scoreboard.md#roofline-a-products-tflops-on-one-p150)) |
| F10 | A DRISC prefetcher | Open, in reserve |
| F11 | The DRAM read gate | Mirrored: 511 GB/s. tt-metal's own binary has not been run here |
| F12 | The virtual-channel leak | Open |
| F13 | Whether our links are `p150_x2`'s four channels | Open |
| F14 | Whether a long prefill's trace pays | Kept: chunk traces are used at every length |
| F15 | Model coverage | Done for the models in [`tt-models`](../../crates/tt-models/README.md) |
| F16 | The fixed cost of an op | Reduced by split-phase barriers; still above 1.29 us |
| F17 | Batching, paged cache, serving | Batching and serving done; no paged cache |
| F18 | A firmware version gate | Open |
| F19 | Upstream's errata as a checklist | Open |
| F20-F26 | Repository hygiene: CI on silicon, licence, toolchain pin, unwraps, ship checks, stale documents | The roadmap's |
| F27 | Weights read by the units beside their bank | Probed, no gain: at a decode product's 2,112-byte entries a unit reads the same rate from any channel, and the products already read every channel evenly |

## Comparing again

When a change moves a product, batched decode or prefill by a large factor, or tt-metal changes its LLM stack.

1. **Measure on one card, one day.** Scripts, environment and model setup:
   [`crates/tt-tests/bench/ttnn_parity/`](../../crates/tt-tests/bench/ttnn_parity/README.md). Fence tt-metal with
   `TT_VISIBLE_DEVICES`. Reset the card before the first tt-metal run (its first op hangs silently after our E1 image)
   and before our next gate.
2. **Pin the revision.** Read a newer tt-metal in a worktree of its own (`git worktree add`), never by moving a
   checkout other work uses. Record both revisions, the firmware bundle, clock and grid.
3. **Label every figure:** Wormhole or Blackhole, batch, prompt length, precision, card or host time, cabled cards or
   Galaxy. `model_targets.yaml` is newer than `models/README.md` and `PERF.md` where they disagree.
4. **Look up every number that carries a verdict** in the source yourself. Reading agents mix architectures and cite
   moved lines. Not finding something in the tree does not show it is absent.
5. Put the runs in the log, replace the scoreboard's parity table, and change the verdicts here that moved.
