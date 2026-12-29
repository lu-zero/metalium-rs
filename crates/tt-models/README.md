# tt-models

Pretrained models written with Burn's own layers, generic over the backend. Each runs on Blackhole cards through
`burn-tt` and is checked against `burn-flex` on the CPU with the same weights and inputs, and `burn-flex` against the
model's own reference code. The crate also holds what the language models share: loading, weight formats, traced
generation, sampling, batching, pipelines.

Development-only (`DEV_ONLY` in `xtask/src/ship.rs`, because `burn-flex` is its oracle).
The library does not depend on `burn-flex`: its tests do, and so does `glimmer-acceptance`, through the feature `oracle`.
[`tt-serve`](../tt-serve/README.md) serves its language models.

## Models

| Model | Module | Cards | Runs as | Fetch with `--model` |
|---|---|---|---|---|
| [ResNet-18](src/resnet/README.md) | `resnet` | 1 | eager, traced | `resnet18` |
| [ViT-Tiny/16](src/vit/README.md) | `vit` | 1 | eager, traced | `vit-tiny` |
| [SmolLM2 135M, 1.7B](src/llama/README.md) (Llama) | `llama` | 1, or 2 as one | traced, batched, served (1.7B) | `smollm2-135m`, `smollm2-1.7b-instruct` |
| [Qwen3.5-4B](src/qwen35/README.md) | `qwen35` | 1 | traced, served | `qwen3.5-4b` |
| [Nemotron-3.5-Bolt-E4B](src/gemma4/README.md) (Gemma 4) | `gemma4` | 1 | eager | `nemotron-3.5-bolt-e4b` |
| [MOSS-Image-Base](src/moss_image/README.md) | `moss_image` | 1 | eager | `moss-image-base` |
| [Inkling 2 Mini](src/inkling/README.md) | `inkling`, `inkling_dspark` | 2 as one | traced, served | `inkling-2-mini` |
| [Qwen4-35B-A3B](src/qwen4/README.md) | `qwen4` | 2, half the layers each | traced, slots, guessed tokens, served | `qwen4-35b-a3b` |
| [Muse Glimmer 1.5](src/glimmer/README.md) | `glimmer` | 2 as one | traced, slots, served | `muse-glimmer-1.5` |

`cargo xtask fetch-weights` without `--model` fetches the small ones (ResNet-18, ViT-Tiny, SmolLM2) and the test
photographs, 3.8 GB. Every other checkpoint comes only by name. Files are pinned in `PINS.toml` by commit, length and
SHA-256 and land in `vendor/weights/<name>/`, which is not committed. `load::set_weights_dir` reads another directory.

**Benchmarks.** A model's `benchmarks/` folder, beside its README, holds its current speed, where the time goes, a cut of
the profile that `cargo xtask profile` reads, and how to measure it again. [Qwen4](src/qwen4/benchmarks/README.md) has
one; copy its layout. A new measurement replaces the old one, whose history is in the
[performance log](../../docs/learnings/performance-log.md).

## Shared machinery

| Module | What |
|---|---|
| `load` | Strict safetensors loading. `burn-store` alone keeps a random value for a missing tensor and skips a wrong shape; here every missing, misshapen or unused tensor is an error that names it, unless the caller lists it. The file's dtype is kept. `load_mapped_shards` takes files that also hold FP8 tensors |
| `quant`, `fp8` | `Plan`: a storage format for each matrix by a substring of its path, `Plan::for_numerics` for the two contracts ([ADR 0006](../../docs/adr/0006-two-numeric-contracts-reference-and-performance.md)). `Native` stores on the card, `Emulated` rounds on the host for any backend. FP8 decoding |
| `generate` | `FixedShapeDecoder`, `Shapes`, `TracedGenerator`, `Sampler`; `EagerDecoder` for the growing-cache reference; `generate_fixed`, the traced schedule run eagerly |
| `kv_cache`, `rope`, `short_conv` | A cache whose passes have the same shapes at every position; rotary tables; causal convolutions and their state |
| `chosen_keys`, `attention_sinks` | Attention over chosen keys ([sparse attention](../../docs/guide/attention.md#sparse-attention-over-chosen-keys)); attention with a bias and sinks |
| `moe` | Routing and experts ([guide](../../docs/guide/mixture-of-experts.md)) |
| `pipeline` | `StagedDecoder`, `TracedPipeline`: a model's layers in stages, one a card ([guide](../../docs/guide/multi-card.md)) |
| `batched` | `TracedBatch`: one step for up to 32 sequences |
| `parallel` | A model dealt over cards: `Link` between shards, `ShardSpec`, `StageSpec`, `partition_layers`, and `StateTraces` over one card or several |
| `speculative` | The rule every decoder of guessed tokens accepts by (`accept`), and greedy speculative decoding for any `Verifier` and `Drafter` |
| `prefix_store`, `saved` | Earlier prompts kept on the card and in the host's memory |
| `prompt_sets` | Prompts with the reference's continuations and top-5 logits, and `agreement` |

**Traced generation.** A decoder whose passes have shapes that depend only on their token count implements
`FixedShapeDecoder`: a chunk of `c` prompt tokens and a step of one, positions given as tensors, the cache's new state
returned. `TracedGenerator::new(&model, &shapes, &device)` captures a chunk of each size and a step for each length
attended to, all over one cache on the card, and then serves any prompt: ids in, a token or logits out. A prompt's
last chunk is padded, and padding must leave no trace in what a later step reads.

- `Shapes::for_cache(max_len)` picks chunk sizes from the cache's length; `Shapes::new(max_len, &chunks)` takes yours.
  Steps and chunks attend to 64, 128, 256, ... positions, then all; `with_steps(&[])` and `with_prefixes(&[])` attend
  to the whole cache with fewer traces.
- A chunk trace too large for the card is refused by name, dropped, and the others serve. How traces are built,
  planned and kept between processes: [traced execution](../../docs/guide/traced-execution.md).
- `TT_MODELS_TRACE` prints each eager forward's time. `TT_CHUNK_REUSE=0` turns off, and `=1` insists on, L1 reuse in a
  chunk's capture.

**Sampling.** `Sampler::Greedy`, or `Sampler::Sample { temperature, top_k, top_p, seed }`, chosen a call
(`prefill_token_with`, `decode_token_with`). The card draws with Gumbel noise the host sends, over what top-k and
top-p keep, without a sort. Ties at a cut-off are kept. The choice is captured as a small trace at the first sampled
pick after each step trace. `choose_again` picks from the last logits under a mask, which is how a reply is held to a
grammar. `choose_on_host` draws from logits read back: Muse Glimmer's slots and Qwen4 with guessing use it, and the
same seed gives other tokens there.

**Earlier prompts.** `keep_sequences(bytes)` sets aside card memory for prompts read before. A prompt is kept by whole
chunks: a *page* holds what a chunk's positions left in the keys and values, and prompts that begin alike share pages.
A model with state that every token replaces also needs a *mark*, a copy of that state at a boundary. The least
recently used go first, from a sequence's end. A later prompt goes on from the last boundary it shares, with the same
bits as if it had been read whole.

## Several sequences at once

A decode step reads every weight once, whatever it decodes, so a step for 32 sequences costs little more than twice a
step for one.

```rust
let batch = TracedBatch::new(&model, &shapes, 32, &device)?;   // 1 to 32 sequences
let replies = batch.generate(&prompts, steps)?;                // greedy; prompts all of one length
```

- **The sequences are the rows of one tile row**, so 32 is the limit. A product computes 1 to 8 rows for the same
  time, and more at 9 and at 17: 5 sequences cost what 8 do.
- **All share one position.** Prompts are of one length, none joins or leaves, and one that ends early still takes its
  row.
- **Each result is bit for bit that sequence's own**, under both contracts (`step277_batched_decode`). Each has its
  own block of the cache.
- **Prompts are read together** in chunks of `n` sequences by `c` tokens where `n c` is at most 4,096 rows
  (`BATCHED_CHUNK_ROWS`) and `n c` times the length attended to at most 512 x 8,192 (`BATCHED_CHUNK_SCORES`).
  Otherwise each is read alone, and its state copied to its block.
- **Only the Llama** implements `new_batched_cache`. Others are refused by name, and so is a model that takes rows
  from the host (Qwen4).
- Measure with `silicon_bench_models::traced_batched_generation` (`TT_GEN_BATCH`, `TT_GEN_MODEL`).

Users who come and go need positions of their own, which `TracedBatch` does not have. `tt-serve` uses slots instead:
`TracedPipeline::with_slots`, one conversation in each half of [Qwen4](src/qwen4/README.md)'s layers, and
[Muse Glimmer](src/glimmer/README.md)'s step of four positions.

## Tests

```bash
cargo test -p tt-models                                          # without weights: those tests are ignored
cargo test -p tt-models --release --features weights --test llama_host
cargo xtask silicon --release --device 0 --filter step167_smollm2
cargo xtask bench --release --device 0 --filter silicon_bench_models::smollm2_decode_traced
```

- `tests/<model>_host.rs` holds a model on burn-flex to its reference's numbers. The numbers are printed by
  `reference/<model>_reference.py`, a `uv` script that pins `transformers` and torch.
- `reference/roofline.py` computes a model's bandwidth and compute floors from its checkpoint.
- The gates on cards live in [`tt-tests`](../tt-tests/README.md). They run a model under `assert_native_model`: no
  staged compute, no host arithmetic, no downloaded operand. Model workloads never run on ttsim
  ([test tiers](../../docs/learnings/test-tiers.md)).

## Adding a model

1. **Pin it** in `PINS.toml` and `xtask/src/pin.rs`, `on_request` if it is large. A tokenizer and chat template come
   along if it is to be served.
2. **Write a reference script** that prints the configuration, token ids, top-10 logits and a greedy continuation.
3. **Write the module** from Burn's layers and the shared parts: a `Config` struct with the checkpoint as a constant,
   `pretrained(..)` through `load`, `EagerDecoder`. Do not special-case the model in the generation code
   ([ADR 0001](../../docs/adr/0001-llm-support-is-generic-across-architectures-not-model-specific.md)).
4. **Host test** against the reference: top-10 equal, logits close. The first layers alone are a cheap check of a
   large model.
5. **Eager gate on the card** against burn-flex, teacher-forced so that one near-tie does not end the comparison. What
   it finds missing goes into `burn-tt` as an operation ([guide](../../docs/guide/adding-an-op.md)), never as a
   fallback on the host.
6. **`FixedShapeDecoder`**, and a gate that traced generation is the eager one bit for bit, with a control that can
   fail.
7. **`for_inference`** under the performance contract, a prompt set, and agreement floors recorded in the gate
   ([ADR 0008](../../docs/adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)).
8. **Two cards** if it does not fit one ([guide](../../docs/guide/multi-card.md)), a bench, a README beside the
   module with its [benchmarks](#models), and [`tt-serve`](../tt-serve/README.md#adding-a-model).
