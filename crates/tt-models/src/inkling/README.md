# Inkling 2 Mini and its DSpark draft

`tt_models::inkling` runs the text model of `thinkingmachines/Inkling-2-Mini` (Apache 2.0): a looped
mixture-of-experts decoder of 26.4B parameters, of which a token uses 3.4B a pass and 5.4B counting the loop.
`tt_models::inkling_dspark` is the checkpoint's own draft for speculative decoding, on the host only.
The vision tower shares the checkpoint file and is not read.

Work on this model is on hold by the owner's decision. What is open is listed at the end.

## Architecture

The module documentation of [`inkling.rs`](../inkling.rs) says how each part computes. In short:

- **A loop.** Layers 0-5 run once, layers 6-17 three times with the same weights, layers 18-23 once: 48 layer
  *visits* a token (`InklingConfig::visits`), each with its own keys, values and convolution states (48 slots).
  Passes 2 and 3 restart from layer 5's output and read messages from the previous pass through rank-64 gates.
- **Attention residuals** in place of a residual stream. Layers come in blocks of six; a sublayer's input is a
  softmax mix of the finished blocks' states and the running sum.
- **Attention.** 24 query heads on 8 key/value heads of width 128, and no rotary embedding. A learned relative position
  bias (zero at 1,024 positions and past), a sink logit a token, L2 clips on queries and keys, an output gate, and short
  convolutions of kernel 4. Layers 5, 11, 17 and 23 attend to every position, the others to the latest 1,024.
- **MoE.** 128 experts of width 1,152, the top 8 by `sigmoid(router) + bias`, no shared expert.
- **Head.** Untied, soft-capped at 30. 200,058 of its 201,024 rows are tokens.

## Code

| Where | What |
|---|---|
| `inkling::INKLING_2_MINI`, `InklingConfig::prelude(n)` ([`config.rs`](config.rs)) | The checkpoint's shape; its first `n` layers (at most 6, before the loop) |
| `inkling::TOY` ([`config.rs`](config.rs)) | Every mechanism at toy widths with random weights. It routes to every expert: a random router's near-ties would otherwise choose differently on two backends |
| `inkling::ExpertBank` ([`expert_bank.rs`](expert_bank.rs)) | The packed experts, memory-mapped, each dequantised when asked for |
| `inkling::Inkling` ([`inkling.rs`](../inkling.rs)) | The model: eager (`forward`, `State`: [`eager.rs`](eager.rs)) and fixed-shape (`FixedShapeDecoder`, `InklingCache`: [`fixed.rs`](fixed.rs)), which `generate::TracedGenerator` traces |
| [`forward.rs`](forward.rs) | The pass over the layer visits that both share |
| [`attention.rs`](attention.rs), [`conv.rs`](conv.rs), [`residual.rs`](residual.rs), [`moe.rs`](moe.rs), [`primitives.rs`](primitives.rs) | The parts of a layer: attention and its position bias; short convolutions; attention residuals and message gates; the MoE; norms and clips |
| [`load.rs`](load.rs), [`formats.rs`](formats.rs) | The checkpoint onto the module; the format each weight is stored in |
| [`moe.rs`](../moe.rs) | Routing and experts, shared with Qwen4 ([guide](../../../../docs/guide/mixture-of-experts.md)) |
| [`attention_sinks.rs`](../attention_sinks.rs) | Attention with a bias and sinks ([guide](../../../../docs/guide/attention.md)) |
| [`short_conv.rs`](../short_conv.rs) | The short convolutions and the state they carry |
| [`inkling_dspark.rs`](../inkling_dspark.rs), [`speculative.rs`](../speculative.rs) | The draft; greedy speculative decoding for any `Verifier` and `Drafter` |

## Checkpoint

```bash
cargo xtask fetch-weights --model inkling-2-mini   # on request only: 19.5 GB, and 0.6 GB for the draft
```

The experts are NVFP4 in layers 0-19 and MXFP8 in 20-23; the rest is BF16 and F32. As F32 the experts are 98 GB, so
nothing holds them all: the host dequantises an expert when a token is routed to it, and the card receives one
matrix at a time.

## Loading for the card

```rust
let config = InklingConfig { expert_halves: true, ..INKLING_2_MINI };  // two cards; false on one
let (model, _) = Inkling::<burn_tt::Tt>::pretrained_for_inference(
    &config, Numerics::Performance, Format::Bfp8, &device)?;
let model = model.place_experts_if_halves()?;
burn_tt::set_capture_reuse(device, true)?;
let generator = TracedGenerator::new(&model, &Shapes::new(max_len, &chunks).with_prefixes(&[]), &device)?;
```

- **`pretrained_for_inference` stores the experts first.** Each passes through GDDR as F32 (1.36 GB) before it is stored,
  and after the other weights no channel has a free run long enough for that.
- **`set_capture_reuse` is needed.** Without it a step's intermediates stay allocated for the whole capture, more than
  a card has.
- `pretrained_for_inference_in_parts` cuts the embedding and the head into pieces. It is how BFP8 experts fit on one
  card (64 parts), eagerly only.
- `Inkling::pretrained` is the host's F32 model. `emulating` rounds it to the card's formats: the reference the card is
  held to.

### Settings

| Setting | Values | Default and reason |
|---|---|---|
| `Numerics` ([ADR 0006](../../../../docs/adr/0006-two-numeric-contracts-reference-and-performance.md)) | `Performance`, `Reference` | Inference uses `Performance`. `Reference` needs F32 experts, so only a short prelude fits |
| Experts' `Format` | `Bfp8`, `Bfp4`, `Bfp2`; `F32` for `Reference` | `tt-serve`: BFP8 on two cards. The bench: BFP4 |
| `expert_halves` | `false`, `true` | `false`. Two cards need `true`; on one card it runs the two cards' arithmetic, as their oracle |
| Chunk sizes, cache length | `generate::Shapes` | See [Context and chunks](#context-and-chunks) |

What each contract stores:

| | Performance | Reference |
|---|---|---|
| Experts | BFP8 or BFP4 | F32 |
| Attention projections, output gate, message gates | BFP8 | BF16, exact |
| Embedding, head | BF16 | BF16 |
| Router, sinks, queries, scales, dynamic taps | F32 | F32 |
| KV cache | BF16 | F32 |

The model reads no environment variable. The bench and the probes do ([below](#run-and-measure)).

## Placement

- **One card** holds the model with BFP4 experts and its traces. BFP8 experts leave no room for traces, and
  `tt-serve` refuses that combination.
- **Two cards** (`TT_TOPOLOGY=tp:0,1`) hold BFP8 experts: 0-63 on card 0 and 64-127 on card 1. Each card computes its
  own experts and the halves are summed, card 0's first. Everything else, attention and the KV cache included, is whole
  on both cards ([multi-card guide](../../../../docs/guide/multi-card.md)).

## Context and chunks

- The model was trained for 1,048,576 positions. The cards hold far less: every length and chunk size is a trace, and
  the traces fill GDDR and the 240 KB program cache a unit has.
- **`tt-serve` defaults to 2,048 positions and 8-token chunks.** The bench builds 8,448 positions with 128-token chunks
  on two cards. The server's default has not been raised to match.
- **Chunks of 32 rows and more** group their rows by expert and make the position bias as one band. Both are much
  cheaper a token, so prefer them. The band needs a chunk that starts on a multiple of 32, which `generate::schedule`
  gives.
- **Past 512 positions** (`attention_sinks::FLASH_PAST`) attention runs in blocks of 256 keys, which is another
  arithmetic, chosen by the length alone. Below that one softmax is used, because combining blocks costs a short
  decode step about 27%. `length_block` rounds every longer cache up to whole blocks: 8,320 becomes 8,448.
- A sliding layer then reads only its window's blocks, at any cache length.

## Run and measure

Serve ([tt-serve](../../../tt-serve/README.md) has the options; `--experts bfp4` is for one card):

```bash
cargo run -p tt-serve --release -- --model inkling-2-mini --layout tp:0,1
```

Bench, on two cards (without the two variables: one card, BFP4):

```bash
TT_TOPOLOGY=tp:0,1 TT_INKLING_EXPERTS=bfp8 \
  cargo xtask bench --filter silicon_bench_models::inkling_traced_generation
```

| Variable | Meaning | Default |
|---|---|---|
| `TT_INKLING_EXPERTS` | `bfp8`; anything else is BFP4 | BFP4 |
| `TT_GEN_MAX_LEN`, `TT_GEN_CHUNKS` | Cache length; chunk sizes | 64; 8 |
| `TT_GEN_STEPS`, `TT_GEN_PREFIXES` | Lengths that steps and chunks attend to, besides the whole cache | `Shapes`' steps; none |
| `TT_GEN_PREFILLS`, `TT_GEN_PREFILL_LEN` | Timed prefills; their lengths | 0; 56 |
| `TT_GEN_DEEP` | Decode steps timed after each prefill | 0 |
| `TT_GEN_SAMPLES` | Decode runs of 32 tokens | 3 |
| `TT_GEN_LAYERS` | Screen the first 1-6 layers and report ms by layer kind | whole model |

**Performance** (two cards, BFP8, performance contract, 128-token chunks): an 8,192-token prefill in 42.3 s and 55.7 ms
a decode step. The [scoreboard](../../../../docs/learnings/performance-scoreboard.md) has the current rows and their
conditions.

## Checks

| Check | What it holds |
|---|---|
| `tests/inkling_host.rs` (`--features weights`, ~8 GB of memory) | burn-flex against `transformers`: the same top 10, close logits, the same greedy tokens |
| `step278_inkling` (one card) | The toy model eager, traced and on fusion; the prelude under the reference contract; the whole model with BFP4 (traced) and BFP8 (eager) against `transformers`; routed experts bit for bit the dense form |
| `silicon_tp_inkling` (two cards) | BFP4 experts bit for bit the one-card oracle; BFP8 experts against `transformers`. Its `probe_context_capacity_on_two_cards` finds which lengths build (`TT_INKLING_MAX_LEN`, `TT_INKLING_CHUNKS`, `TT_INKLING_PREFIXES`, `TT_INKLING_PROMPTS`) |
| `silicon_serve::inkling_serves_on_two_cards` | The server's replies |

These silicon gates take up to hours and are not in the smoke set. Run them by name:
`cargo xtask silicon --release --device 0 --filter step278_inkling`.

**Agreement.** The card is held to burn-flex running the same model rounded to the card's formats, on four chat prompts
of 32 teacher-forced tokens (`prompt_sets::inkling_2_mini`): top-1 and top-5 against `transformers` at most 2 points
below the rounded host model's, and a mean logit PCC against it of at least 0.995. Measured at a 64-position cache:

| Experts | Top-1 | Top-5 | PCC |
|---|--:|--:|--:|
| BFP8 | 99.22% | 100% | 0.9993 |
| BFP4 | 92.19% | 99.22% | 0.9997 |

BFP4's loss is the format's own: the rounded host model has 91.41% top-1.

**References.** `reference/inkling_reference.py` (a uv script pinning `transformers`) prints the values the host test
holds, and with `--prompt-set` writes the prompt set. `reference/inkling_dspark_reference.py` is the draft's.

## DSpark: speculative decoding (host only)

The draft is three dense layers (317.9M parameters) that share the target's embedding and head. It reads four features
a committed token (the stream entering visits 5, 23 and 41, and the final normed state) and proposes seven tokens: one
bidirectional pass over an eight-row block, then a rank-256 recurrent walk that picks them one at a time.

`speculative::speculate(target, drafter, prompt, steps, k)` runs greedy rounds: the target takes the anchor and the `k`
drafts in one pass, keeps the longest prefix it would have chosen itself, and adds its own next token. The output is
plain greedy decoding's. `InklingVerifier` rolls back by restoring the state from before the pass and running the kept
tokens again, because the convolution states move with every token and cannot be cut.

Measured on burn-flex in F32 (96 tokens a prompt, `k` = 7): **2.68 tokens a target pass**, with nothing accepted in
about a third of the rounds. From the same rounds, shorter drafts are estimated at 2.50 (`k` = 4), 2.32 (3), 2.06 (2)
and 1.64 (1). To repeat it, run the ignored test `dspark_acceptance_over_the_prompt_set` in
`tests/inkling_dspark_host.rs` (`TT_DSPARK_TOKENS`, 64 by default).

## Limits and open work

- No vision input, and one user at a time.
- Two cards make BFP8 fit, but a step takes about as long as one card's with BFP4: attention and all small ops run
  whole on both. [Attention by head](../../../../docs/proposals/inkling-attention-tp.md) is specified and not built.
- DSpark on the card needs a verify trace that returns every row's choice and the four features, a rollback of the
  convolution states, a traced draft, and an eight-row pass at close to one step's cost.
- The [roadmap](../../../../docs/plans/roadmap.md) has the rest.
