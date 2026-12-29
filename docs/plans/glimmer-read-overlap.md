# Plan: Muse Glimmer's weight reads under its other work

**Goal.** A round of Muse Glimmer 1.5 (drafting 8 tokens, four users, two cards tensor parallel) nearer its memory floor,
by starting each product's weight reads while the steps before it still compute. Performance contract throughout: BFP8
weights, HiFi2, BF16 keys and values. The mechanism stays generic ([ADR
0001](../adr/0001-llm-support-is-generic-across-architectures-not-model-specific.md)), and Qwen4 must not get slower.

The model: [README](../../crates/tt-models/src/glimmer/README.md). Products and their read-ahead:
[matmul.md](../guide/matmul.md). What was tried and lost: [failed-approaches.md](../learnings/failed-approaches.md).

## Where it stands

The whole model takes **68.0 ms** a round (`1798462886`); its reads, 15.3 GB a card at 487 GB/s, take 31.4. A round with sampled
tokens takes 69.3 (`1798473536`). The measurements: [tiles without padding](../learnings/performance-log.md#block-float-tiles-without-header-or-padding-2026-12-28-cards-0-and-1),
[what read-ahead can give](../learnings/performance-log.md#a-first-chunk-of-weights-read-under-attention-and-what-read-ahead-can-give-2026-12-28-cards-0-and-1),
[what holds the products' reads](../learnings/performance-log.md#a-second-read-ahead-queued-behind-the-first-and-what-holds-the-products-reads-2026-12-28-cards-0-and-1).

- **Not converged; it needs a structural change.** The ratio to the floor is 2.2, over 1.8.
- **The products' reads are not slow by themselves.** Alone they run at 467-500 GB/s, whatever the reads in flight or their order. `gate|up` gets ~400 in the
  model: nothing for its first ~28 us, then a little less than alone.
- **The rest is time in which nothing is read.** A layer reads at 306 GB/s on average. From `q|k|v`'s end to `o`'s start, ~210 us of ~1,035, at 100 GB/s.
- **Read-ahead is short of room in L1.** A product reads at most two chunks ahead, what its ring holds. Those two free would give at most ~7 ms more a round, every chunk free ~29.

| GDDR idle, a layer | us | What could use it |
|---|--:|---|
| `q\|k\|v`'s end to `o`'s start | ~165 | `gate\|up`'s chunks, behind `o`'s |
| in `gate\|up` | ~85 | its third chunk asked for sooner; a larger ring |
| in `down` | ~60 | the same |

## Work, in order

- [ ] **Decide on overlap.** `gate|up`'s read-ahead under attention, behind `o`'s, on more units than its own 90 or in a
  larger ring. An upper bound first, from the L1 that attention and the ops around it leave free. Go on only if it could gain at least 3 ms of the round; otherwise record the bound in `failed-approaches.md`.
- [ ] **A short design, signed off by the owner before code:** under which ops a product's later chunks may be read, where they
  land in L1, and what proves that nothing in use is overwritten.
- [ ] **Build it in `tt-kernels`** (`Session`'s `busy_start` and `early_start`, `PrefetchAnchor`), with a simulator gate
  whose control overwrites a live buffer. Screen on four layers, then the whole model, then a Qwen4 step.

## How to measure

- The whole model on real text: `TT_TRANSCRIPTS=<replies.json> cargo xtask bench --release --filter
  silicon_glimmer_transcripts::glimmer_drafts_its_transcripts`, both cards held; `TT_GEN_SAMPLED=1` draws as `tt-serve` does by default. The
  tokens a round are the check that a change kept the replies: 3.78 greedy, 3.36 sampled. `glimmer_writes_transcripts` makes the file.
- `TT_GEN_LAYERS=4 TT_GEN_MAX_LEN=8192 TT_GEN_CHUNKS=128 TT_GEN_ROUNDS=8 TT_GEN_SLOTS=4 cargo xtask bench --release
  --filter silicon_bench_glimmer::glimmer_on_cards`, both cards held. Runs of one build differ by up to 0.3 ms, so
  bracket the arms with the base.
- Pin the products' blocks with `TT_BLOCK_CHOICES`, and search each run's output for `no such blocked`: a block that
  does not fit runs another path, up to three times slower, and the run is not the arm it is named for.
- Reads free: `tt_kernels::tensor::probe_skip_block_gathers`. `probe_skip_weight_reads` does not reach a round's blocked
  products; it only turns their read-ahead off. The tokens are then garbage and the cards draft apart, so the check in
  `glimmer::traced` must let them.
- A product's reads alone: `BLOCKS=90:7:32:208 cargo xtask bench --feature profile --release --device 0 --filter
  silicon_bench_memory::gddr_block_reads`.
- Name the test file in a filter (`silicon_bench_glimmer::...`). A test's name alone builds every test program while the
  cards are held.

The probes and the arms' scripts are on the development host, `target/glimmer-long/` of the main checkout
(`probe-free-reads-and-heads.patch`, `probe-first-chunks-free.patch` for the first chunks alone, `arms/`), beside the replies
the numbers above were measured on (`replies.json`) and a host reference 7,776 tokens long (`reference-7776.safetensors`). They are not for merging.

## Smaller leads

Each is measured or bounded as stated, and none is started. Times are of a round of 68 ms; the line for keeping a change is 1%.

- **The draft's 16 candidates a row** (`topk/pairs`): 550 us, because its jobs read the logits eight times over. The form
  of `tt_kernels::sfpu::candidates`, all 32 rows of a tile row in one job, reads them once, in 98 us with no merge (`1798469863`).
- **Head preparation as one op:** its norm, rotation, casts and cache writes free give 0.24 ms over four layers
  (`1798426331`), about 3 ms of a whole round at most. A real op keeps part of that.
- **The BF16 casts before the cache's writes,** made where the values are packed: about 1 ms.
- **The draft's products read their `A` again** for each of them: about 0.5 ms.
- **The start of `gate|up`:** nothing is read for its first ~28 us, until `A` has reached a unit for the two chunks read ahead.
- **The head's units finish unevenly,** ~110 us apart.
- **Large downloads on the host.** Every logit of a pass (a sampler with no top-k, a grammar's `choose_again`, Qwen4's sampled
  rounds) is laid out on one thread, since `matmul::detilize_from` deals whole tile rows to its threads and logits are
  one, ~2.5 ms for 12.9 MB; and a process that loaded its traces takes a page fault every 4 KiB of the new buffer, ~5 ms. A buffer
  kept between rounds, and tiles dealt within a row, would help both models. Qwen4 could also read short lists, as Glimmer
  does (`generate::Choices`).
- **Not measured:** agreement with the base model past 8,192 positions, and hours of serving. The long run waits for the
  owner's word.
- The rest is in the [roadmap](roadmap.md#prefill), under Muse Glimmer 1.5.
