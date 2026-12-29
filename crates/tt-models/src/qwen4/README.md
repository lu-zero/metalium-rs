# Qwen4-35B-A3B

A mixture of experts of 35 billion parameters, about 3 billion used a token, with a table of 20.5 billion n-gram
embeddings beside it (text only). It runs as a layer pipeline over two cards, at contexts of up to 262,144 tokens as
measured, and guesses tokens with its own extra layer. Served with `cargo run -p tt-serve --release -- --model
qwen4-35b-a3b` ([tt-serve](../../../tt-serve/README.md)).

- **Checkpoint:** `Qwen/Qwen4-35B-A3B-FP8`, 33 shards, 60.2 GB: `cargo xtask fetch-weights --model qwen4-35b-a3b`.
  Quantized matrices are FP8 (E4M3) with a scale a block of 128 x 128, the rest BF16; `fp8.rs` decodes them. The
  vision tower is left unread.
- **Reference:** HuggingFace `transformers` at a pinned commit, through `reference/qwen4_reference.py` and
  `reference/qwen4_mtp_reference.py`.

## The model

40 layers of width 2,048, a vocabulary of 248,320, a head of its own, no final norm. `QWEN4_35B_A3B` holds every
number.

| Part | What it is |
|---|---|
| Layers | Three Gated DeltaNets, then one attention layer, repeated ([Qwen3.5](../qwen35/README.md)'s, the DeltaNet's norm gated by a sigmoid) |
| Attention (QSA) | 16 query and 2 key/value heads of 256, 64 of them rotated. An indexer scores groups of 4 positions and a query reads the best 512 groups. Up to 2,051 positions (`dense_limit`) that is all of them |
| Mixture of experts, every layer | 256 experts of 512, the best 8 by softmax and renormalised, plus a shared expert behind a sigmoid gate |
| Hyper-connections | Four residual streams. Each block reads a gated mix of them and writes back with a weight a stream; a last mix feeds the head |
| N-gram embedding (PLE), layer 1 | A token's previous three ids, hashed to 16 rows of 128 values, gated into the streams through a dilated causal convolution |
| Multi-token prediction (`mtp.*`) | One more attention layer that guesses the token after the next |

## Code

| File | What |
|---|---|
| [`mod.rs`](mod.rs) | `Qwen4Config`, `QWEN4_35B_A3B`, `QWEN4_TOY`, file names |
| [`model.rs`](model.rs) | `Qwen4`, its layers' parameters, `storage_plan`, `BLOCKS_FROM` |
| [`model/loader.rs`](model/loader.rs) | Loading, whole or a stage; the dense experts |
| [`model/eager.rs`](model/eager.rs) | The eager pass, the routed experts of either form |
| [`model/cache.rs`](model/cache.rs), [`model/fixed.rs`](model/fixed.rs) | `Qwen4Cache`; the fixed-shape pass over it |
| [`model/decoder.rs`](model/decoder.rs) | What the traced runners call: `FixedShapeDecoder` and, for stages, `StagedDecoder` |
| [`qsa.rs`](qsa.rs), [`../chosen_keys.rs`](../chosen_keys.rs) | The indexer's scores; reading chosen keys ([how it works](../../../../docs/guide/attention.md#sparse-attention-over-chosen-keys)) |
| [`hyper.rs`](hyper.rs) | Hyper-connections and the grouped norm |
| [`ple.rs`](ple.rs) | The embedding layer |
| [`ple/hash.rs`](ple/hash.rs), [`ple/table.rs`](ple/table.rs), [`ple/keep_awake.rs`](ple/keep_awake.rs) | The hash; the table on the host; what keeps its drive awake |
| [`mtp.rs`](mtp.rs) | The guessing layer |
| [`experts.rs`](experts.rs), [`../moe.rs`](../moe.rs) | Experts one by one on the host; dense matrices with routed products on the card ([mixture of experts](../../../../docs/guide/mixture-of-experts.md)) |
| [`../pipeline.rs`](../pipeline.rs) | `TracedPipeline`: two stages, slots, rounds |

## How it runs on the cards

**Placement.** Layers 0-19 and the embedding on the first card, 20-39, the head and the guessing layer on the second
(`Qwen4::stage_for_inference(config, span, ..)`, then `TracedPipeline`). A prompt's chunks overlap: the second card
works on one while the first reads the next. One request's decode steps gain nothing from the second card but its
memory. The tensor-parallel form (`qwen4_35b_a3b_for_inference` on a `tp:0,1` device, the experts dealt by id, all
else on both) is kept, is what the oldest agreement gates run, and is not served
([multi-card](../../../../docs/guide/multi-card.md)).

**Formats** (`storage_plan`):

| | Performance contract (inference) | Reference contract |
|---|---|---|
| Routed experts | BFP8 | F32 |
| Router, shared expert's gate | F32 | F32 |
| Indexer | the checkpoint's BF16 values | the same |
| Token table | BF16 | BF16 |
| Other matrices | BFP8 | the checkpoint's BF16 values |
| Keys and values | BF16 | F32 |
| DeltaNet state | F32 | F32 |

- Experts are stored before anything else, a layer at a time, so later tensors fill in around them and GDDR does not
  fragment.
- Under the performance contract a chunk's router logits are one Matrix Unit product and the delta rule runs a block
  of tokens at a time. Under the reference contract both are the composition, bit for bit. Loading an F32 model with
  the reference contract needs more than two cards hold; its gates use the first four layers.

**The n-gram table stays on the host**
([ADR 0007](../../../../docs/adr/0007-ngram-embedding-tables-stay-host-resident.md)), the one exception to device
residency. The host hashes the last three ids, reads 16 rows and uploads them as the pass's one declared input; the
gates allow exactly that. `TT_NGRAM_TABLE` says where the 20 GB lie:

| Value | Meaning |
|---|---|
| unset | mapped from storage; in memory if the disk is a rotating one and there is room |
| `storage` | mapped: a cold row costs an SSD read |
| `ram` | read into memory at the start |

While tokens are looked up a thread reads a page now and then, so the SSD does not fall into a sleep state that costs
each step milliseconds.

**Contexts.** The cache's length is fixed when the traces are built.

- Past 2,051 positions a step scores the groups and reads the chosen keys alone, so its time hardly grows with the
  context.
- From 16,384 positions (`BLOCKS_FROM`) the cache is laid by block and a chunk reads chosen blocks too. Below, a
  masked chunk over the whole cache is faster. `Qwen4::set_blocks_from` moves the line, for gates that compare the
  two.
- A cache that selects is a multiple of 4 positions long.
- The server's chunks are 64, 256 and 1,024 to 24,576 positions and 1,024 alone past that, where the traces of several
  sizes may not fit. 2,048-row chunks run too (bench).
- The longest it has been run at is 262,144. It was trained for 1,048,576.

**Guessed tokens** (`Mtp::guess_for`; on by default in the server, `--guess off`; 2 GB more on the second card).

- A round makes two guesses, runs the last token and both guesses through the model in one pass, and keeps the tokens
  up to the first wrong guess: 2.26 tokens a round greedy, 2.12 sampled, over real chats. Every token is the model's
  own choice.
- A refused token must leave nothing behind. Keys lie past the sequence's end and are overwritten. The DeltaNet's
  state and the convolutions' inputs cannot be rewound, so a round returns their updates and the next pass applies the
  kept ones (`Qwen4::settle_held`). A round's trace therefore never writes a state in place.
- A pass of three rows rounds unlike a pass of one, so a choice between two near-equal tokens can differ from a
  step's.
- With guessing, sampled tokens are drawn on the host from the logits, up to three a round. A `seed` therefore gives
  another reply than with `--guess off`, where the card draws.

**Slots.** `TracedPipeline::with_slots` holds a context a slot. Two sequences overlap, one on each card; more take
turns. Two slots of 131,072 positions fit, since a card's traces share their working memory.

**A conversation's next turn.** Keys can be cut back to any chunk boundary, the DeltaNet's state only to where a copy
of it was kept. The generator keeps such copies with the pages of earlier prompts (`keep_sequences`), and resumes at
the last one both prompts share.

## Checks

| What | Where |
|---|---|
| Hash, rows and layers are the reference's; four and forty layers' logits; the indexer; the guesses | `tests/qwen4_host.rs` |
| Toy model and first four layers on one card: eager, traced, selecting, a refused round | `step305_qwen4` |
| Forty layers against `transformers`: tensor parallel, as two stages, in rounds | `silicon_tp_qwen4::` `the_whole_model_on_two_cards_agrees_with_transformers`, `the_whole_model_as_two_stages_agrees_with_transformers`, `the_whole_models_rounds_agree_with_transformers` |
| The pipeline is one card's bits; rounds do not depend on their guesses; slots do not depend on each other | `silicon_pipeline_qwen4` |
| The server | `silicon_serve::{qwen4_serves_on_two_cards, qwen4_serves_two_users_on_two_cards, qwen4_makes_the_calls_it_is_asked_for}` |
| Its operations | `step324_route`, `step325_delta_rule`, `step341_chunkwise_delta_rule`, `step426_moe_fused`, `step427_hyper_fused`, `step428_delta_wy_raw`, `step434_wide_top_k`, `step435_select_blocks` |

**Agreement floors** (128 teacher-forced positions, `prompt_sets/qwen4_35b_a3b.rs`): top-1 and top-5 within 2 points
of burn-flex's emulation of the stored values (96.09% and 100%), and a mean logit PCC of at least 0.98734. The PCC
floor is lower than other models' because the top 8 of 256 experts are chosen forty times over: arithmetic that
differs in the last bits flips near-ties, and the reference contract's own arithmetic on the same values reaches
0.99234, less the usual 0.005.

```bash
cargo test -p tt-models --release --features weights --test qwen4_host
cargo xtask silicon --release --device 0 --filter step305_qwen4
cargo xtask silicon --release --device 0 --filter silicon_pipeline_qwen4::four_layers        # cards 0 and 1
cargo xtask silicon --release --device 0 --include-ignored \
  --filter silicon_tp_qwen4::the_whole_model_as_two_stages
TT_GEN_MAX_LEN=9216 TT_GEN_CHUNKS=1024 TT_GEN_PREFIXES= TT_GEN_STEPS= TT_GEN_PREFILL_LEN=8192 TT_GEN_PREFILLS=3 \
  TT_GEN_GUESS=1 cargo xtask bench --release --filter silicon_bench_models::qwen4_pipeline_generation_on_cards
```

Run whole-model gates alone: the host has to hold up to 20 GB for the oracle beside the page cache of the checkpoint.
`qwen4_traced_generation` with `TT_QWEN4_LAYERS=4` screens a change on one card in minutes; one of its four layers is
attention, as in the whole model.

**Performance:** 38.1 ms a greedy token with guessing, two cards, performance contract
([scoreboard](../../../../docs/learnings/performance-scoreboard.md)). [benchmarks/](benchmarks/README.md) has where a
round's time goes, by part of the model and by op, and the profile itself.

## Limits

- Two cards: the weights are about 37 GB in BFP8, more than one card holds.
- `TracedBatch` refuses it: a batch's traces do not upload n-gram rows.
- Agreement with the base model is measured on short prompts; at long context only that a masked and a chosen read
  predict a text alike (`silicon_pipeline_qwen4::a_prompt_read_by_chosen_blocks_predicts_a_text_as_one_read_under_a_mask_does`).
- Its model card's `presence_penalty` is not served.
- Open work: [roadmap](../../../../docs/plans/roadmap.md).
