# Performance scoreboard

The current speed of the stack: one number per workload and op, with its contract, cards, date and run id, how to
measure it, and what binds it. History, raw tables and superseded numbers are in the [performance
log](performance-log.md).

**Upkeep.** After a change that moves a row, run the benchmark, replace the row **in place**, and add the measurement
(conditions, run ids, before and after) as a dated section of the log. Never keep the old number here.

**Contracts** ([ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md)): *P* is the performance
contract, the inference default (BF16 activations, BFP8 weights, a BF16 key/value cache); *R* is the bit-exact
reference contract. A row without a letter does no model arithmetic.

## How to measure

- `cargo xtask bench` runs the benchmarks in release, one process each, and writes
  `target/silicon/bench/<stamp>.{jsonl,md}`. `--filter <gate>` picks one, `--device 0` the card, `--profile` adds the
  profile ([profiling.md](profiling.md)).
- Each benchmark checks that its result is right. A figure is the median after a warm-up. *Host* figures use the
  host's clock and include submission and sync; *card* figures come from the tile's timestamper, or E1's `mcycle` for
  Ethernet. The shipped firmware has no stamps, so a card figure needs the `profile` build.
- Conditions unless a row says otherwise: p150a, AICLK 1350 MHz, GDDR6 at 16000 MT/s x 8 channels, 120 Tensix tiles,
  traced replay. burn-flex columns use every host core.
- Compare two builds in the order A B B A with the same matmul block choices in every arm: a product's block is chosen
  by measurement, so two runs may choose differently. Host load moves host figures; quote the card clock where both
  exist.
- Benchmarks: `crates/tt-tests/tests/silicon_bench_*.rs`; shared helpers and peaks in `crates/tt-tests/src/bench.rs`.

| Ceiling | Value | Source |
|---|--:|---|
| NoC link, one NIU, one direction | 86.4 GB/s | a 64 B flit a cycle at 1350 MHz |
| GDDR6, one channel / the card | 64 / 512 GB/s | 16000 MT/s x 32 pins (reasoned), 8 channels |
| Ethernet, one link / both links of a QSFP-DD | 50 / 100 GB/s each way | 400 GbE an Ethernet tile |
| Matrix Unit, 120 tiles | 663.6 TFLOPS LoFi, 331.8 HiFi2, 165.9 HiFi4 | [derived](#roofline-a-products-tflops-on-one-p150) |

## Scoreboard

### Language models

| Workload | Now | What binds it |
|---|---|---|
| **Qwen4-35B-A3B**, 40 layers, two cards as a layer pipeline, *P*, two tokens guessed a round (the default); 4,096 positions | **38.08 ms** a greedy token, 40.14 sampled (`1798130655`, 2026-12-24, [log](performance-log.md#qwen4-35b-a3b-two-tokens-guessed-a-round-on-by-default-2026-12-24-cards-0-and-1)) | a round is 94.6 ms for 2.31 tokens: guesses 10.0, stages 42.4 + 42.3 ([where it goes](../../crates/tt-models/src/qwen4/benchmarks/README.md)) |
| the same at 131,072 positions | **48.76 ms** greedy, 48.59 sampled, with the live server's block choices (`1798221236`, 2026-12-25) | a round 104.6 ms |
| the same without guesses (`TT_GEN_GUESS=0`) | 53.08 ms at 9,216 positions (`1798084204`), 55.10 at 131,072 (2026-12-24, [log](performance-log.md#qwen4-35b-a3b-a-decode-steps-delta-rule-by-the-block-op-and-its-router-by-one-matmul-kept-2026-12-24-cards-0-and-1)) | |
| the same, two conversations at once (`--slots 2`), 4,096 positions | **26.9-28.5 ms** a greedy token for the two together, 53.7-57.0 each, 46.8-51.0 one alone (`1798165537`, 2026-12-25, [log](performance-log.md#qwen4-35b-a3b-two-conversations-at-once-on-the-pipeline-2026-12-25-cards-0-and-1)) | one card idles during the guesses |
| the same, served, two slots of 131,072 positions | **54.9 and 43.8 ms** a token for two users, 39.3-52.2 for one (2026-12-25, [log](performance-log.md#a-refused-capture-moves-no-programs-on-units-that-had-room-2026-12-25-cards-0-and-1)) | a reply waits up to 3.6 s while another's long prompt is read |
| the same, prefill of 8,192 tokens | **3,170.7 ms** in 2,048-row chunks (`1798066413`), 3,195.8 in 1,024 (`1798065436`), 2026-12-23, [log](performance-log.md#qwen4-35b-a3b-levers-3a-3b-and-3c-together-on-the-whole-model-kept-2026-12-23-cards-0-and-1); with the guessing layer, as served, **3,215.6** in 1,024 (`1798229050`, 2026-12-25, [log](performance-log.md#a-sequences-running-state-kept-by-one-copy-op-2026-12-25-cards-0-and-1)) | target 3,000 ms; the pipeline's ends (2,048) or the chunk's own time (1,024) |
| the same, served at 131,072 positions | first text **53.5 s** after 100,048 tokens (2026-12-23); 262,144 positions: 151.3 s after 240,048 | the chunks |
| the same, a server's start at 131,072 positions | ready in **45 s** from saved traces (`TT_TRACE_SNAPSHOTS=1`, 2026-12-26, [log](performance-log.md#two-servers-starts-from-saved-traces-weights-packed-by-the-strip-2026-12-26-cards-0-and-1)), 559 s with empty caches; warm without saved traces 219-241 s, with an older load of 72-83 s (2026-12-25, [log](performance-log.md#qwen4-35b-a3b-a-servers-start-with-a-thread-a-card-2026-12-25-cards-0-and-1)); with one server thread, 325 s, and on an older build 416 after a kernel change and 547 cold ([log](performance-log.md#qwen4-35b-a3b-a-servers-start-cold-after-a-kernel-change-and-warm-2026-12-25-cards-0-and-1)) | the load, 30 s: 15 s packing and 5 s sending a card, the rest not split; the traces are put back in 5.8 s |
| Qwen4, its first four layers, one card, *P*, cache 9,216, card clock | a 1,024-row chunk **77.05 ms**, a step 8.57 (`1798064019`, 2026-12-23); a step now **7.13**, host clock (`1798407863`-`1798408388`, 2026-12-27, [log](performance-log.md#a-cheaper-handoff-between-a-streams-batches-2026-12-27-card-1)), a pass of three rows 12.29 (`1798098030`), 2026-12-24 | programs copied back each chunk |
| Qwen4 as tensor parallel (`tp:0,1`) instead of the pipeline | 8,192-token prefill 41.88 s, decode 84.09 ms (`1797736069`, 2026-12-20, [log](performance-log.md#the-whole-model-on-two-cards-2026-12-20)) | replicated work; not re-measured since the pipeline |
| **Muse Glimmer 1.5** (30B), two cards, tensor parallel, *P*, four sequences, 8,192 positions | a step of four **54.05 ms** (74.0 tokens/s together), a chunk of 960 **277.6 ms** (`1798362647`, `1798363562`, 2026-12-27, [log](performance-log.md#a-chunks-parts-cross-between-the-cards-in-bfp8-2026-12-27-cards-0-and-1)), the step `1798122222`, 2026-12-24 | step at 53% of the weights' floor, chunk at 24% of the products' |
| the same, guessing eight tokens a pass (`tt-serve`'s default) | a round of four users **68.0 ms**, 3.78 tokens each over eight greedy replies, 2.3-2.4 in prose: **18 ms a token a user**, ~30 in prose (`1798462886`, 2026-12-28, [log](performance-log.md#block-float-tiles-without-header-or-padding-2026-12-28-cards-0-and-1)); at 262,144 positions, every slot full, **98.7 ms**, a prompt of 261,866 tokens **132.3 s** (`1798403523`, 2026-12-27, [log](performance-log.md#equal-lists-are-stored-once-and-muse-glimmer-attends-to-half-its-cache-2026-12-27-cards-0-and-1)) | a round at 46% of its reads' floor (15.3 GB a card at 487 GB/s, 31.4 ms); a round with every slot sampled (top-k 64, top-p 0.95) **69.3 ms**, 3.36 tokens each (`1798473536`, [log](performance-log.md#a-sampled-round-reads-short-lists-not-every-logit-2026-12-28-cards-0-and-1)); its reads and its other work run almost one after the other ([plan](../plans/glimmer-read-overlap.md)) |
| without guesses at 262,144 positions | a step, every slot full, 73.90 ms; a prompt of 262,377 tokens **164.0 s**, its chunks past 66,240 positions 627-668 ms (`1798234776`, 2026-12-25, [log](performance-log.md#muse-glimmer-15-at-256k-with-streamed-weights-and-the-faster-attention-and-30-minutes-of-its-server-2026-12-25-cards-0-and-1)) | global attention: 5.34 ms an op over 66,240 keys |
| the same, a server's start at 262,144 positions | ready in **43 s** from saved traces (`TT_TRACE_SNAPSHOTS=1`, 2026-12-26, [log](performance-log.md#two-servers-starts-from-saved-traces-weights-packed-by-the-strip-2026-12-26-cards-0-and-1)), 803 s with empty caches | packing the weights: about 28 s |
| **Inkling 2 Mini**, two cards, tensor parallel, *P*, BFP8 experts | prefill of 8,192 tokens **42.34 s** in 128-row chunks, decode **55.66 ms** (`1797714040`, 2026-12-19, [log](performance-log.md#inkling-2-mini-flash-attention-at-any-block-count-kept-2026-12-19-cards-0-and-1)); 1,016 tokens 6.59 s (`1797643352`) | a sliding layer 29.7 ms and a full one 63.3 a 512-row chunk; the position bias is the largest removable part |
| the same on one card, BFP4 experts | decode about **55.0 ms** (`1797293679`-`1797294220`, 2026-12-15, [log](performance-log.md#inkling-2-mini-slice-6-narrow-weights-laid-by-column-on-their-own-channels-kept-2026-12-15-cards-0-and-1)); 56-token prefill 1,989 ms | op count |
| **SmolLM2-1.7B** decode, batch 1, one card, *P* | **7.54-7.58 ms** after 32 tokens (`1795982513`, `1795982895`, 2026-11-29); 8.85 after 256; 18.89 after 2,000 and 38.67 after 7,992 (`1794506197`, `1794507634`, 2026-11-12) | small ops and barriers; at length, attention over the cache |
| the same, *R* | 9.90 / 10.95 ms after 32 / 256 tokens (2026-11-07, [log](performance-log.md#the-even-deal-the-default-a-17b-decode-step-1014---990-ms-2026-11-07-cards-0-and-1)) | each product's reads in flight |
| the same over two cards (`tp:0,1`), *P* | **~7.30 ms** against 7.61-7.63 on one (`1796074546`-`1796075104`, 2026-11-30) | the replicated small ops |
| the same, batch 32, *P* | **17.20 / 17.37 ms**, 1,842-1,861 tokens/s after 32-token prompts (`1795812723`, `1795816873`, 2026-11-28, [log](performance-log.md#d1-one-tile-row-products-in-streamed-blocks-2026-11-28-card-0)); batch 8 13.72 / 14.32. Before streamed blocks: 23.15 after 128 tokens, 28.47 after 256; batch 16 16.64 (2026-11-25) | attention's reads |
| the same, batch 32 end to end, 64 tokens a sequence | 1,498 / 1,096 / 627 tokens/s at 32 / 128 / 256-token prompts (`1795538581`, `1795541578`, 2026-11-25) | 256-token prompts prefill one at a time |
| the same, prefill, *P*, 32 / 128 / 256 tokens | 1,730 / **4,832** / 5,814 tokens/s (`1795042808`-`1795045230`, 2026-11-19, [log](performance-log.md#w2-a-captures-programs-in-the-program-cache-the-capture-clear-kept-packing-killed-2026-11-19-card-0)); 1,024 / 8,000 tokens in 0.193 / 5.01 s (`1795063242`) | the products' gathers; at length, attention over the prefix |
| **Qwen3.5-4B**, one card, *P* | decode **26.61 ms**, prefill 280 / 2,239 ms at 32 / 256 tokens (`1797313049`, 2026-12-15) | |
| **SmolLM2-135M** decode, one card, *R* | 6.92 / 7.47 / 8.14 ms after 32 / 128 / 256 tokens (`1793059270`, 2026-10-27) | |

Qwen4's quality against HuggingFace, 128 teacher-forced positions: top-1 95.31%, top-5 100%, PCC 0.9918 by rounds
(`1798129833`). Glimmer, 116 positions: top-1 100%, top-5 100%, PCC 0.99969 (`1798363889`). Inkling BFP8: top-1 99.22%, top-5 100%
(`1796083701`). SmolLM2-1.7B: top-1 98.28%, PCC 0.99976 (`1794506203`).

### Vision models and training

| Workload | Now | burn-flex | What binds it |
|---|--:|--:|---|
| ResNet-18 forward, 224x224, batch 1, *R*, traced | **12.90 ms** (card 1, `1793119618`, 2026-10-27) | 155.5 ms | |
| ViT-Tiny forward, 224x224, batch 1, *R*, traced | **7.89 ms** (the same run) | 106-107 ms | |
| the two run eagerly, `TT_SPREAD=work:64:4` | 145.9 and 116.2 ms (`1793119700`) | as above | host submission |
| MNIST training, 784-512-256-10, batch 64, traced (`tt-mnist`) | **1.14-1.15 ms** a step (card 0, `1795981069`, `1795981142`, 2026-11-29) | 2.28-2.62 ms | a replay's start |
| Transformer training (`tt-mnist --model transformer`), traced | **3.75 ms** a step (card 0, 2026-11-09, [log](performance-log.md#training-on-every-tile-traced-by-default-2026-11-09-card-0)) | 3.86-4.36 ms | |
| Data-parallel training over two cards' Ethernet, resident data | MNIST **1.62 ms** per 128 images (1.29x one card); transformer **4.25 ms** per 8 sequences (1.76x) (2026-11-29, [log](performance-log.md#data-parallel-training-over-the-cards-ethernet-2026-11-29-cards-0-and-1)) | | the replay start and the exchange |

### Memory, NoC and Ethernet

| Target | Now | Of ceiling |
|---|--:|--:|
| GDDR reads, 120 tiles, 64 KiB entries | 469 GB/s | 92% |
| GDDR reads, 120 tiles, a weight's tiles as `READ_RUN` records, traced | **487-489 GB/s**; a column a unit 446-458 (`1792261878`) | 95% |
| GDDR reads, tt-metal's adjacent-reader gate (`gddr_adjacent_banks`), 16 KiB / 128 KiB entries | 414 / **511 GB/s** (card 1, `1793028275`, 2026-10-26) | 81% / 99.8% |
| GDDR reads, one tile, 64 KiB / 4 KiB entries | 81.4 / 16.3 GB/s | 94% of a link |
| GDDR reads, 120 tiles, 2 KiB entries; 4 / 8 / 32 tiles, 4 KiB | 401; 59 / 119 / 411 GB/s | 78%; - |
| GDDR reads, one unit of a decode product, by entry size | about 0.33 us an entry: 3.0-3.5 GB/s at 1,152 B, 10-14 at 4,608 B, 25-45 at 16 KiB (`1796009645`, 2026-11-30) | |
| GDDR writes, 120 tiles, NoC #1 | **385-408 GB/s** from 16 tiles up (`1793149115`, 2026-10-28) | 75-80% |
| GDDR reads and writes together, 120 tiles | 403 GB/s | 79% |
| Ethernet wire, one link | 48-51 GB/s | ~97% |
| Both links streaming | 27.0 GB/s | 27% |
| A large exchange between two cards, traced, 12.8 MB each way | **33.5 GB/s** each way (`1798312972`, 2026-12-26, [log](performance-log.md#a-link-has-four-transfers-under-way-2026-12-26-cards-0-and-1)) | 67% of the wire |
| An Ethernet hop, Tensix L1 to Tensix L1, 4 / 16 / 64 KiB | **1.48 / 2.04 / 4.24 us** (`1795967565`, 2026-11-29, [log](performance-log.md#f2-an-ethernet-hop-and-a-two-card-exchange-device-driven-2026-11-29-cards-0-and-1)) | |
| Striped over both links, 8 / 32 / 128 KiB | 1.60 / 2.16 / 4.43 us (the same run) | |
| A two-card exchange, 4 / 8 / 16 / 64 KiB a half | 2.66 / 2.84 / 3.22 / 5.41 us (the same run) | |
| `Mesh::exchange` in a trace, `[1, 32]` / `[1, 512]` / `[1, 2048]` F32 tiles | 3.95 / 9.02 / 17.36 us (`1798312976`, 2026-12-26) | |
| E1 strided pieces of 32 or 64 B | ~430 ns a piece (`1795995944`, 2026-11-30) | |

### Movers, kernels and ops

| Target | Now |
|---|--:|
| Glimmer's global attention (`attention_bounded`), one card's 16 heads, *P*, over 4,800 / 17,280 / 66,240 / 263,040 keys | a chunk of 960 rows 0.665 / 1.632 / 5.343 / **20.32 ms** (`1798212639`); a drafted round, three slots by five tile rows, 0.120 / 0.245 / 0.427 / 1.192 (`1798212652`); a step of three slots 0.075 / 0.131 / 0.323 / 1.067 (`1798212677`), 2026-12-25 |
| A plain GDDR read in a list, B's cycles, alone on an idle card | **194** (`1797805396`, 2026-12-20, profile image) |
| An L1 move, alone | 268 cycles (`1797916503`, 2026-12-22, profile image) |
| Inside a Qwen4 1,024-row chunk on 120 units, cycles | GDDR read ~216, copy's check ~247, 64-byte row-select read ~226 (memory-bound), gathered tile ~320, other record moves ~385, waiting for room ~201 a read (`1797911835`, 2026-12-22) |
| A `GATHER` tile read, 2,112-byte tiles, one tile | 201 cycles, 191 with 64 reads in flight (`1798377199`, 2026-12-27, profile image) |
| An empty kernel, B to T0-T2 to B | 566 cycles (0.42 us) |
| A credit between two units, 64 B page | 1.81 us; a two-unit barrier 2.59 (`1793200301`, 2026-10-28) |
| A replay's start and sync, 120 units | issue 100.4 us, sync 121.6 (`1795980527`, 2026-11-29) |
| Precise `gelu`, a tile | 13,734 cycles with fused `.ttinsn` (2026-10-25) |
| Embedding lookup, one / 32 tokens of 49,152 x 576 | 260 / 344 us, host (`1791851940`, 2026-10-13) |
| Accurate matmul (`MatmulMode::Accurate`), F32 `[256, 256]` squared | 10.96 ms, host (`1791818553`, 2026-10-12); 19-64x the fast matmul over seven shapes |
| Exact matmul (`MatmulMode::Exact`), the same | 8.19 s, host (`1791761944`, 2026-10-11) |

### Products (GEMM)

Slope-timed on the card's session unless named; 120 tiles, card 0. TFLOPS:

| Shape, formats | Now |
|---|--:|
| `[2048,2048] @ [2048,16384]`, BF16 x BF16 HiFi2 | **70.5** (`1795725862`, 2026-11-26); 2-D multicast `[7,8,7]`, opt-in, 82.7 (`1795726139`) |
| the same, BF16 x BFP8 LoFi | **100.0** (`1795725862`); 2-D multicast 89.4, or 96.2 at `[8,4,9]` (`1794757949`) |
| `[2048,8192] @ [8192,2048]`, F32 x BF16 HiFi4 / BF16 HiFi2 / BF16 x BFP8 LoFi | 49.3 / 56.0 / 68.0 (`1794330574`, 2026-11-10) |
| Through Burn with an F32 `B`, *R* (`matmul_throughput`): the two shapes above | 30.4 / 14.5 (`1793388902`, 2026-10-30) |

## Parity with tt-metal, same card

tt-metal v0.77 (`d53c2a71fb0`) on card 1, 2026-11-09, beside our current rows. Conditions and full tables: the
[log](performance-log.md#tt-metal-on-the-same-card-smollm2-17b-and-its-products-2026-11-09-card-1). How the two stacks
differ, tt-metal's published numbers and how to run the comparison again:
[tt-metal-comparison.md](tt-metal-comparison.md).

| Workload | Ours | tt-metal | |
|---|---|---|---|
| SmolLM2-1.7B decode, batch 1 | **7.54-7.58 ms** *P*, 9.90 *R* | 10.55 ms performance (BFP4/BFP8), 11.3 all BF16, 12.24 accuracy (~128-token prompts) | 0.72x its time |
| decode, batch 32 | **17.2-17.4 ms**, 1,842-1,861 tokens/s | 24.82 ms, 1,289 tokens/s | 1.43x ahead after 32 tokens; 0.87x after 256, measured before streamed blocks |
| prefill, ~128 tokens | 4,832 tokens/s | ~6,600 tokens/s (first token after 18.3 ms) | 1.4x behind |
| GEMM `2048x8192x2048`, BF16 HiFi4 / BF16 HiFi2 / BF16 x BFP8 LoFi | 55.9 / 56.0 / 68.0 TFLOPS | 117 / 204 / 315 (BFP8 LoFi) | 2.1-4.6x behind |
| GEMM `2048x2048x16384`, BF16 HiFi2 / BF16 x BFP8 LoFi | 70.5 / 100.0 TFLOPS | 122 / 192 (BFP8 LoFi) | 1.7-1.9x behind |
| Decode products, 24 layers and head, 32 rows, derived sums | 10.67 ms BF16 x BFP8 HiFi2, 10.68 LoFi (`1794332034`, before streamed blocks) | 6.41 BFP8 HiFi2, 4.22 BFP8 LoFi | 1.7-2.5x behind |
| Decode products, one row | 6.99 ms BF16 x BFP8 HiFi2 (`1794348097`) | not measured | |
| Qwen3.5-4B decode, batch 1 | **26.61 ms**, host | 38.0 ms on the card, 44-46 host | 0.70x its card time |

Qwen4, Inkling and Glimmer have not been run on tt-metal.

## Roofline: SmolLM2-1.7B, F32, one card

What the card allows a 1.7B with every weight stored F32 (6.85 GB). Weights stored BF16 halve the decode floor and
BFP8 takes about 27% of it, so today's decode is below the F32 figure without contradiction.

- **Bandwidth:** 512 GB/s; 469-489 is what every tile reading reaches. **Compute:** 165.9 TFLOPS at HiFi4 on 120
  tiles.
- **"Realistic":** 65% of the bandwidth, 45% of the compute.

| Case | Theoretical | Realistic |
|---|--:|--:|
| Decode, batch 1, ~512 positions | 13.8 ms | 25.0 ms |
| Decode, batch 4-32 | 174-1,233 tokens/s | 132-863 tokens/s |
| Prefill, 64 / 256 tokens | 13.4 / 13.6 ms | 20.7 / 20.9 ms |
| Prefill, 512-8,192 tokens | 13.8-209 ms | 23.8-464 ms |

**Where today's batch-1 step goes** (*P*, 2026-11-26,
[log](performance-log.md#review-d0-batch-1-decode-at-bfp8-what-binds-now-2026-11-26-card-0)): the products read 402
GB/s inside their spans, bound by reads at their ideal deal; 152 other ops take 2.7 ms of a 7.66 ms step and barriers
1.67.

## Roofline: a product's TFLOPS on one p150

Derived, not measured:

- `MVMUL` multiplies 8x16 by 16x16 a cycle: 4,096 FLOP a cycle at one fidelity phase, one instruction a phase
  (`vendor/tt-isa-documentation/TensixTile/TensixCoprocessor/MatrixUnit.md`; Wormhole's figures, whose
  ratios broadly apply to Blackhole).
- **120 tiles is the most any card has.** Harvesting always fuses off at least two of the 14 columns. The vendor's 774
  TFLOPS counts 140 tiles.
- A pair of tiles along `K` (65,536 FLOP) takes 16 `MVMUL`s a phase: 11.9 ns at LoFi, 23.7 at HiFi2, a unit.

| Fidelity (phases) | A tile | 120 tiles | 110 (tt-metal's grid) |
|---|--:|--:|--:|
| LoFi (1) | 5.53 | **663.6** | 608.3 |
| HiFi2 (2) | 2.76 | **331.8** | 304.1 |
| HiFi3 (3) | 1.84 | 221.2 | 202.8 |
| HiFi4 (4) | 1.38 | 165.9 | 152.1 |

tt-metal's best measured products reach ~94% of these rows at HiFi4: 142.42 TFLOPS on 110 tiles, and 168.55 on a grid of 13x10
(130 tiles, 179.7 by this table). No probe here has timed `MVMUL` a phase on the card.

**What binds `[2048,2048] @ [2048,16384]`** (BF16 HiFi2 / BF16 x BFP8 LoFi, TFLOPS):

| | HiFi2 | LoFi |
|---|--:|--:|
| Matrix Unit, 120 tiles | 331.8 | 663.6 |
| GDDR, each operand read once and the result written once | ~335 | ~395 |
| GDDR at the default block's reads (683 / 432 MB) | 103 | 163 |
| Ours with every gather skipped, blocks `[8,4,9]` | 112-130 | 141-144 |
| Ours with every gather skipped, blocks `[4,16,4]` (`1795711885`) | 183.9 | 209.7 |
| **Ours, default** | **70.5** | **100.0** |

The default is bound by its reads. Past them the kernel binds: its reload of partial sums between blocks of `K`, then
its packs
([log](performance-log.md#review-k2-the-instruction-census-the-reload-and-the-packs-bind-not-the-feed-2026-11-26-card-0)).
A deeper block of `K` lifts that ceiling. The shape is compute-bound on paper, so the rest of the gap is dataflow and
kernel, not bandwidth.
