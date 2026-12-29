# SmolLM2 (Llama architecture)

A dense decoder: RMSNorm, rotary positions, grouped-query attention, a SwiGLU MLP, a tied output head. The code runs
any [`LlamaConfig`](config.rs); two checkpoints are presets.

| | `SMOLLM2_135M` | `SMOLLM2_1_7B_INSTRUCT` |
|---|---|---|
| Layers, width, MLP | 30, 576, 1,536 | 24, 2,048, 8,192 |
| Query / key-value heads | 9 / 3 of 64 | 32 / 32 of 64 |
| Vocabulary, RoPE theta | 49,152, 100,000 | 49,152, 130,000 |
| Checkpoint (BF16) | `HuggingFaceTB/SmolLM2-135M`, 269 MB | `HuggingFaceTB/SmolLM2-1.7B-Instruct`, 3.4 GB |
| `cargo xtask fetch-weights --model` | `smollm2-135m` | `smollm2-1.7b-instruct` |

The 1.7B is the small language model performance is measured on, and the one that `tt-serve` serves. It was trained
for 8,192 positions.

## Code

| File | What |
|---|---|
| [`../llama.rs`](../llama.rs) | The model, its projections fused and dealt over cards, its embedding and head |
| [`config.rs`](config.rs), [`load.rs`](load.rs) | `LlamaConfig` and its presets; loading, and the model as a numeric contract stores it |
| [`layer.rs`](layer.rs) | One layer: attention and the MLP |
| [`cache.rs`](cache.rs) | The growing cache (`KvCache`) and the fixed-shape one (`LlamaCache`) |
| [`eager.rs`](eager.rs), [`fixed.rs`](fixed.rs) | The passes over each: the reference, and what a trace captures |
| [`../generate.rs`](../generate.rs) | Traced generation of any decoder: chunks, steps, samplers ([overview](../../README.md)) |
| [`../batched.rs`](../batched.rs) | `TracedBatch`: up to 32 sequences a step |
| [`../quant.rs`](../quant.rs) | Weight formats by name (`Plan`), native and emulated |
| [`../prompt_sets/smollm2_1_7b.rs`](../prompt_sets/smollm2_1_7b.rs) | Eight chat prompts with HuggingFace's continuations and top-5 logits |

## Run it

```rust
let (model, _) = Llama::<Tt>::smollm2_1_7b_instruct(SMOLLM2_1_7B_INSTRUCT.layers, Precision::F32, &device)?;
let model = model.for_inference(Numerics::Performance, WeightOptions::default());
let generator = TracedGenerator::<_, Tt>::new(&model, &Shapes::for_cache(4096), &device)?;
let tokens = generator.generate_tokens(&prompt, 64)?;
```

Or served: `cargo run -p tt-serve --release -- --model smollm2-1.7b-instruct`
([tt-serve](../../../tt-serve/README.md)).

## Settings

**Loading.** `layers` loads the first layers only (a truncated model for cheap checks). `Precision::F32` widens the
BF16 checkpoint exactly; `Precision::Bf16` computes in BF16.

**`for_inference(numerics, options)`** makes the model inference runs. It fuses the projections, deals them over the
cards of a tensor-parallel device, then stores the weights by contract
([ADR 0006](../../../../docs/adr/0006-two-numeric-contracts-reference-and-performance.md)):

| | Reference | Performance (the default for inference) |
|---|---|---|
| Matrices | BF16 storage, F32 arithmetic, bit for bit the F32 model | BFP8 |
| Token table | BF16, read by the lookup and by the tied head | the same |
| Activations into the products | F32 | BF16 |
| Keys and values | F32 | BF16 |

`WeightOptions` changes the performance contract; every field is off by default:

| Field | Effect | Why it is not the default |
|---|---|---|
| `mlp_bfp4` | `gate` and `up` in BFP4 | misses the agreement floors on the 1.7B (top-1 86.6%) |
| `f32_activations` | products read F32 | slower, for the same top-1 and top-5 |
| `untied_head` | a BFP8 copy of the table for the head | holds the table twice |
| `f32_kv_cache` | F32 keys and values | slower and twice the cache |

**The steps by hand**, in the order they have to be called: `fused()` (`q|k|v` and `gate|up` as one product each, bit
for bit), `untied()`, `place_split()`, then `with_bf16_weights()`, `with_stored_weights(format)` or
`quant::apply(model, &plan, &Native)`. A plan names a format for each matrix by a substring of its path; the first
match wins and a matrix no rule matches is F32.

**Shapes.** `Shapes::for_cache(max_len)` picks the prompt chunks: powers of two from 64 to 256 below 2,048 positions,
to 1,024 from there on, less where a chunk's attention scores would not fit (512 at 8,192). Steps and chunks attend to
the shortest of 64, 128, 256, ... positions that holds the ones in use. `Shapes::new(max_len, &chunks)` takes your own
chunks; `max_len` is a multiple of the largest.

**Two cards.** On a device attached with `TT_TOPOLOGY=tp:0,1` (or `Topology::TensorParallel`), `place_split` deals
`q|k|v`, `gate|up`, `o` and `down`. A product split by rows reads at most 32 rows of activations, so give 32-token
chunks. `TT_ROW_PARALLEL=halves` runs the same arithmetic on one card, as the oracle
([multi-card](../../../../docs/guide/multi-card.md)).

**Batches.** `TracedBatch::new(&model, &shapes, batch, &device)` decodes 1 to 32 sequences a step, all at one shared
position: prompts of one length. Each sequence's tokens and logits are bit for bit those it gives alone. Prompts go in
together while `batch x chunk` is at most 4,096 rows and `batch x chunk x length` at most 512 x 8,192 scores, else one
after another. The caches bound how many fit: a position costs 196,608 bytes a sequence on the 1.7B in BF16.

**Several formats in one model.** `quant::Emulated` applies a plan on any backend by rounding on the host, so
burn-flex computes with the values the card holds. That is how the mixed-precision gate separates arithmetic from
rounding.

## Checks

| What | Where |
|---|---|
| The host model is HuggingFace's: top-10 tokens, logits, a greedy continuation | `tests/llama_host.rs`, `tests/llama_1_7b_host.rs` (values printed by `reference/llama_reference.py`) |
| A batch's chunks, and mixed formats, on the host | `tests/llama_batched_chunk_host.rs`, `tests/llama_mixed_host.rs` |
| The card agrees with burn-flex, teacher-forced | `step167_smollm2` (135M), `step188_smollm2_1_7b` |
| Agreement of each contract with HuggingFace | `step269_performance_contract` |
| Traced generation is the eager one, bit for bit | `step187_traced_generation`, `step188_smollm2_1_7b`, `step224_long_context` |
| Fused projections, stored weights | `step191_fused_projections`, `step240_bfp_weight_storage` |
| Six formats in one model | `step168_smollm2_mixed_precision` |
| A batch is its sequences alone | `step277_batched_decode` |
| Sampling is burn-flex's | `step212_device_sampling` |

`step269`'s floors come from the reference contract's own agreement in the same run: top-1 and top-5 at most 2 points
below it, mean logit PCC at most 0.005 below. Measured on the 1.7B: 98.28% / 100% / 0.9997.

```bash
cargo test -p tt-models --release --features weights --test llama_1_7b_host
cargo xtask silicon --release --device 0 --filter step269_performance_contract
TT_GEN_MODEL=smollm2-1.7b-instruct cargo xtask bench --release --device 0 --filter silicon_bench_models::traced_generation
```

`traced_batched_generation` is the batched bench (`TT_GEN_BATCH=8,32`). The whole-model gates of the 1.7B need most of
a 62 GB host: do not run them beside a workspace build or test.

**Performance:** 7.6 ms a decode step on one card at a 32-token prompt, performance contract
([scoreboard](../../../../docs/learnings/performance-scoreboard.md)).

## Limits

- The 135M is a base model without a chat template, and `tt-serve` does not serve it.
- `tt-serve` declares no tools to the 1.7B: it was not trained on a call format.
- A batch shares one position. Sequences of different lengths at once are served by the slots of
  [Qwen4](../qwen4/README.md) and [Muse Glimmer](../glimmer/README.md) only.
