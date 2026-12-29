# Qwen3.5-4B

A hybrid decoder (text only): three of every four layers are a **Gated DeltaNet**, a linear attention with a recurrent
state, and every fourth is full attention with an output gate. The same code is MOSS-Image's text encoder, and Qwen4
reuses the DeltaNet.

- **Shape** (`QWEN3_5_4B`): 32 layers of width 2,560; 16 query and 4 key/value heads of 256, of which 64 rotate (theta
  10^7); a DeltaNet of 16 key and 32 value heads of 128 with a causal convolution of 4; an MLP of 9,216; a vocabulary
  of 248,320, the head tied to it. Trained for 262,144 positions.
- **Checkpoint:** `Qwen/Qwen3.5-4B`, BF16, two shards, 9.3 GB: `cargo xtask fetch-weights --model qwen3.5-4b`. The
  vision tower and the multi-token-prediction layer are left in the files, by name.
- **Code:** [`../qwen35.rs`](../qwen35.rs) (`Qwen35` and its eager pass), [`config.rs`](config.rs),
  [`attention.rs`](attention.rs) and [`delta_net.rs`](delta_net.rs) (the two layer kinds),
  [`delta_rule.rs`](delta_rule.rs) (the delta rule composed, by the token and by blocks), [`layer.rs`](layer.rs),
  [`norm.rs`](norm.rs), [`projection.rs`](projection.rs), [`loader.rs`](loader.rs),
  [`hybrid_cache.rs`](hybrid_cache.rs) (`HybridCache`) and [`fixed.rs`](fixed.rs) (the passes traces capture);
  [`../short_conv.rs`](../short_conv.rs) (the causal convolution and its carried inputs), [`../rope.rs`](../rope.rs).

## Use

```rust
let (model, _) = Qwen35::<Tt>::qwen3_5_4b(QWEN3_5_4B.layers, Precision::F32, &device)?;
let model = model.for_inference(Numerics::Performance, WeightOptions::default());
let shapes = Shapes::new(512, &[16]).with_prefixes(&[]);
let generator = TracedGenerator::<_, Tt>::new(&model, &shapes, &device)?;
```

Served on one card: `cargo run -p tt-serve --release -- --model qwen3.5-4b` ([tt-serve](../../../tt-serve/README.md)).

## Settings

- **Contracts**, as for [SmolLM2](../llama/README.md): the reference contract stores the matrices in BF16 and computes
  in F32; the performance contract stores them in BFP8 with BF16 activations, keys and values. `with_bf16_weights()`
  is the reference storage alone.
- **The recurrent state is F32 under both contracts.** It is multiplied at every token, so its rounding would add up.
- **State a sequence:** keys and values of the 8 attention layers over the cache's positions, and for each of the 24
  DeltaNets the convolution's last inputs and one matrix a head. The state does not grow with the context, but it
  cannot be cut back to an earlier position either: a prompt resumes only where a copy of it was kept.
- **A chunk's padding must not touch the state.** The rows past a prompt's end decay by 1 and write with strength 0,
  and the convolution keeps the inputs that end at the prompt's last token. `UnmaskedPadding` is the same model
  without that mask, for the negative control.
- **Chunks:** `Shapes::for_cache`'s are meant for models whose chunk is all products. The gates and benches use 16 and
  less; the server uses the default ones, attending to the whole cache.
- `MOSS_TEXT_ENCODER` with `Qwen35::text_encoder` is the 4,096-wide encoder of [MOSS-Image](../moss_image/README.md):
  no head, the last hidden states out.

## Checks

| What | Where |
|---|---|
| The host model is HuggingFace's: top-10, logits, 24 greedy tokens | `tests/qwen35_host.rs` (values printed by `reference/qwen35_reference.py`) |
| The card agrees with burn-flex, F32 and BF16-stored | `step260_qwen35` |
| Traced generation is the eager one bit for bit, and unmasked padding is not | `step263_qwen35_traced` |
| The delta rule as one op | `step325_delta_rule` |

```bash
cargo test -p tt-models --release --features weights --test qwen35_host
cargo xtask silicon --release --device 0 --filter step263_qwen35_traced
cargo xtask bench --release --device 0 --filter silicon_bench_models::qwen35_traced_generation
```

These gates are not in the smoke run: run them when `qwen35.rs`, a file of this folder or an op they use changes.

**Performance:** 26.6 ms a decode step on one card, performance contract
([scoreboard](../../../../docs/learnings/performance-scoreboard.md)).

## Limits

- The performance contract has no agreement gate against HuggingFace for this model: SmolLM2's stands in for the
  contract.
- One sequence at a time, on one card. There is no `place_split`, so two cards gain nothing.
- No silicon gate serves it through `tt-serve`.
