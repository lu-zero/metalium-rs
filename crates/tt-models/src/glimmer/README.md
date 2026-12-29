# Muse Glimmer 1.5 (text decoder)

A dense decoder of 30 billion parameters, run on two cards that compute as one, for four users at once with 262,144
positions each. Served with `cargo run -p tt-serve --release -- --model muse-glimmer-1.5`
([tt-serve](../../../tt-serve/README.md)).

- **Checkpoint:** `meta-models/Muse-Glimmer-1.5-30B`, BF16, 12 shards, 59.6 GB: `cargo xtask fetch-weights --model
  muse-glimmer-1.5`, and what guesses its tokens, `--model muse-glimmer-1.5-assistant` (5.5 GB). The vision tower, its adapter and its projection share the last shard and are left unread, by
  name.
- **Reference:** `transformers` 5.24.1, through `reference/glimmer_reference.py`, which streams the layers from the
  shards.

## The model

`MUSE_GLIMMER_1_5`: 52 layers of width 6,656, 32 query and 2 key/value heads of 128, an MLP of 19,968, a vocabulary of
202,048 with a head of its own. The header of [`../glimmer.rs`](../glimmer.rs) lists what the configuration does not
state. What sets it apart:

- Three layers of every four see a sliding window of 2,048 positions, with a rotary embedding. The fourth sees all
  positions and has **no position encoding**.
- Queries and keys are normed to unit RMS a head, the queries times 3.87. That bounds every score, which the card's
  attention uses.
- The attention's output goes through a sigmoid gate of its own projection.
- Norms before and after both the attention and the MLP, scaled by `1 + weight`. The logits are scaled, then capped at
  20.

## Code

| File | What |
|---|---|
| [`../glimmer.rs`](../glimmer.rs), [`config.rs`](config.rs), [`layer.rs`](layer.rs) | The plain model (its configuration, its layer), whole or its first layers, or streamed a layer at a time (`streamed_logits`) on a host that cannot hold it |
| [`checkpoint.rs`](checkpoint.rs) | `Checkpoint`: the mapped shards, from which a card's part of a matrix is read; or with the matrices `tt-quant` wrote read over them |
| [`sharded.rs`](sharded.rs) | `ShardedGlimmer`: the model in shards that run in lockstep, its chunk and step |
| [`sharded/weights.rs`](sharded/weights.rs) | `Weights` and `Storage`: where a shard's matrices come from and how they are held |
| [`sharded/layer.rs`](sharded/layer.rs), [`sharded/norm.rs`](sharded/norm.rs), [`sharded/product.rs`](sharded/product.rs) | A shard's part of a layer: its attention and MLP, the norms, the products |
| [`sharded/cache.rs`](sharded/cache.rs), [`sharded/masks.rs`](sharded/masks.rs) | `ShardedCache`, and which of its positions a query sees |
| [`sharded/reading.rs`](sharded/reading.rs) | Whole texts read while matrices are changed under them (on the cards, `TracedTexts` in [`traced/texts.rs`](traced/texts.rs)), and how their logits are compared: how `tt-quant` finds what a matrix costs in fewer bits |
| [`dflash.rs`](dflash.rs), [`dflash/drafter.rs`](dflash/drafter.rs), [`sharded/draft.rs`](sharded/draft.rs) | The draft model on a host, it at work beside its target, and its halves on two cards with the round it takes part in |
| [`traced.rs`](traced.rs) | `Traced`: the traces, its chunks and what they choose; `card_storage` (formats) |
| [`traced/plan.rs`](traced/plan.rs), [`traced/build.rs`](traced/build.rs) | `Plan` (shapes); capturing its passes or putting them back from a snapshot |
| [`traced/slots.rs`](traced/slots.rs), [`traced/steps.rs`](traced/steps.rs) | Slots, resuming, prompts kept on the host; steps, checks and rounds |

The sharded form does not go through `TracedGenerator`: its steps take a token of each slot at the slot's own
position, and its caches are rings.

## How it runs on the cards

**Placement.** Each card has half of every layer: 16 query heads and the key/value head they read, half of the MLP's
width, half of the token table's columns and of the head's vocabulary. Norms are on both. After `o` and `down` the two
parts cross over Ethernet and are summed in F32 in shard order on both cards, so the streams stay equal bit for bit.
`tt_models::parallel::RingLink` is that exchange. `Echo`, beside it, stands in for the other card, to time one card's
work alone; its results are not the model's.

**Formats** (`card_storage`): BFP8 matrices (or each in the format a quantized checkpoint names, `tt-serve --quantized`), a BF16 table, BF16 activations
into the products, BF16 keys and values, the stream and all sums in F32. The parts that cross between the cards are BFP8 in a
chunk of 960 (`Storage::parts`; `None`
sends them as the activations are), whose products pack them so as they are made (`burn_tt::packs_bfp8`), and BF16 in a chunk of 128,
a step, a round and the draft. The products run at **HiFi2** (`traced::FIDELITY`), which takes all of a BFP8 weight
and all but the last bit of a BF16 activation. There is no reference-contract form on the cards: in F32 the model fits
nowhere.

**Shapes.** `Plan::for_context(positions, slots, chunks)`:

| | Served default | Rule |
|---|---|---|
| Slots | 4 | a step decodes a token of each |
| Chunks | 128 and 960 | 960 rows fill a card's 120 units evenly in a chunk's attention; 128 is for short prompts, at lengths up to 32,768 |
| Cache | 263,040 positions | rounded up to whole largest chunks |
| Lengths the global layers attend to | 263,040, 131,520, 66,240, 17,280, 4,800 | the cache halved while above 96 Ki, then quartered; a pass takes the shortest that holds its positions, each length is a trace |

**Caches.** A global layer keeps every position. A sliding layer keeps a ring of the window and a chunk: position `p`
at row `p mod R`, with `R >= window - 1 + chunk`, so that a chunk, padding included, never overwrites a position one
of its rows still sees. That invariant is why the largest chunk is fixed with the cache.

**Slots.** A prompt is read a chunk at a time into a staging cache and copied to its slot (`commit`). With one slot
the two are one cache.

- A prompt that goes on from the last one read, or from what a slot still holds (`reload`), starts at the last
  boundary of 960 tokens the two share, if the rings still hold the window before it (`Plan::resumes`). One that
  extends the last always does; one that was cut back by more than about a chunk starts over.
- Each slot's rings are kept as its prompt left them too, since a reply writes round them.
- A prompt part-way through is set aside in its slot (`park`) while a shorter one is read, and brought back with
  `reload`, bit for bit.
- A conversation whose slot went to another comes back from the host's memory (`keep_on_host`, `recall`), bit for bit:
  the global layers' keys and values, copied there a chunk at a time as the prompt is read, about 6.4 MB a card each, and
  the rings whole at its end, about 61 MB a card. It can be gone on from where rings were kept, and only there.

**Sampling.** A greedy token is the larger of the two halves' largest. Where a slot draws, the host draws from short
lists of each row's largest logits (`burn_tt::top_k_candidates`, 51 KB a row for 0.8 MB of logits), which say whether they
hold the `top_k` largest: the token is the one every logit gives. Where they may not, the pass's logits are read back too,
and at once where a slot has no `top_k` or one over 128. A reply held to a grammar has its token chosen again from the
last pass's logits (`choose_again`).

**Its own operations:** `burn_tt::attention_bounded` (scores that are bounded need no running maximum, so blocks of
keys are summed in any number of units), `burn_tt::sum_norm_add` (the parts' sum, the norm, the residual add and the
next norm as one op), and `burn_tt::grouped_filter` (a filter of the draft's, with the parts' sum before it and the
residual add after it, as one op).

## Guessed tokens

`meta-models/Muse-Glimmer-1.5-30B-assistant` ("DFlash-2", Apache 2.0, 2.77 billion parameters) proposes a block of tokens in
one pass, from hidden states of the model; the model checks them in its own next pass. `tt-serve` does so by default,
eight tokens a request a pass (`--guess`): in 8 it is faster than in 4 or 16.

| Part | What it does |
|---|---|
| Target features | The residual stream **leaving** layers 1, 13, 25, 37 and 49 (counted from 0; the input of the next layer), not normed, one row a committed token. `fc` (5 x 6,656 -> 6,656) and an RMSNorm make them one row of context. |
| Context keys and values | Each of the 5 layers projects that row with its own `k_proj` and `v_proj`, the ones its block uses; keys are head-normed and rotated at the token's position (theta 500,000). Only committed tokens enter. A query sees positions less than 2,048 before it. |
| Block | The anchor (the last token chosen) and 15 mask tokens (201,818) at the next 16 positions, as the target's table gives them, **without** the norm the target applies to its embeddings. Pre-norm layers of the target's width: 32 query and 8 key/value heads of 128, a SiLU MLP of 19,968. Attention is **bidirectional** in the block. |
| Convolution | Around the attention and around the MLP, a two-tap causal filter over the block's rows: a fixed coefficient a channel plus one a group of 16 channels, projected from the sublayer's normed input. One filter on the sublayer's input, one on its output. |
| Selector | The target's head on rows 1..15 gives 16 candidates a row. Token `b` after token `a` scores `logit(b) + sum_r before[a]_r (project(h))_r after[b]_r`, rank 256. The draft is the greedy walk from the anchor; under sampling each step is drawn from the softmax of its 16 scores. |
| Shared | The target's token table and head. The file holds neither. |

**A round is one trace** (`Key::DraftRound`, `Traced::round`): it drafts a block from each slot's last token, checks it as
a pass of so many tokens a slot, and commits the model's features to the draft's rings. The walk is on the card; what is
accepted is decided on the host by the rule every model shares (`speculative::accept`): the model's own choice a row, a
draw a token, as far as it is the row's guess. A plan with rounds has no steps.

- **Every token is the model's own choice**, greedy or sampled. A pass of eight rows rounds otherwise than one of one
  row, so a reply can part from a step's where two tokens are almost equally likely. Both agree with the base model alike.
- **Nothing is undone for a refused guess.** The next pass writes over its rows. In a ring the few refused rows have
  replaced positions out of every window; the draft's own ring has room for a block past its window (2,080 rows).
- **Memory:** 1.44 GB a card for the draft, and 21 MB a card a slot.
- **It gains by what a text repeats:** a round keeps 2.3 to 2.8 tokens of prose or code, 5 to 6 of a repair, a count or
  an extraction ([log](../../../../docs/learnings/performance-log.md#muse-glimmer-15-guesses-its-tokens-2026-12-26-cards-0-and-1)).
- **Do not judge a card's features by a repetitive text.** Over one sentence 200 times, one unit in the last place of the
  embeddings moves layer 49 by 3%.

**Sources of the draft.** The authors' `z-lab/dflash`, `dflash/model.py` at `07ebd93db9f472af339b644bb70221ad8428328a`, which Meta
carries as its own port's reference (`pytorch/executorch` at `02175539d5904e87c6958f599fbc4730eb5cf273`,
`examples/models/muse-glimmer/tests/dflash_reference.py`). Read against vLLM (`5e2296e447b9d076b231f87bc788b67ca693d271`),
SGLang (`d784795da8563605edc35fe720a6e970e5622593`) and llama.cpp (`d5a02350c7ed3bfba5195bab6359b3e9c118ba0f`).

**It is 1.5's draft.** Its repository names Muse-Glimmer-1.5-30B as the base model, and 1.0 has drafts of its own
(`meta-models/Muse-Glimmer-30B-assistant`, an earlier architecture; `incoai/Muse-Glimmer-30B-DFlash2`, the same shapes and
another digest).

**Two details that would lower acceptance without failing**, and how they were settled:

- *Which stream.* "Layer 1" could be the stream entering or leaving it. All five implementations above take
  `hidden_states[layer + 1]`, the one leaving, for this architecture; earlier Muse drafts differ. The choice rests on
  them: the control (`--taps 0,12,24,36,48`, the streams entering) is worse on every pooled figure but one, and only a
  little (block 16: 4.31 tokens a pass to the ends against 4.48, 4.69 a whole round against 5.08; block 8: 4.00 both,
  4.17 against 4.33), which 112 tokens cannot tell from chance. Repeat it on long transcripts.
- *Which logits.* The target scales its logits by 0.196 and caps them at 20. 1.0's DFlash-2 states the same two
  constants in its configuration, 1.5's states neither, so every implementation gives 1.5's selector the head's raw
  product. That is what the configuration says and what is built. The control agrees: scaled and capped, block 16
  falls from 4.48 to 3.29 tokens a pass over the prompt set.

## Checks

| What | Where |
|---|---|
| The preset; four layers past the window; the whole model streamed, against the reference | `tests/glimmer_host.rs` |
| What a matrix costs in BFP4 and BFP2, a layer on one card: burn-flex's | `step398_glimmer::a_matrix_in_fewer` |
| First layers on one card; four layers on two, and draws from short lists; a prompt past the window: burn-flex's | `step398_glimmer` (the first is in the smoke run) |
| The whole model against `transformers`, four sequences at once | `step398_glimmer::four_sequences_on_two_cards_agree_with_transformers` |
| The draft against the authors' code: its drafts, candidates and rounds | `tests/glimmer_dflash_host.rs` |
| Rounds against steps, and what they keep, over eight replies | `silicon_glimmer_transcripts` (a benchmark); `glimmer-acceptance` on a host (`--features oracle`) |
| Chunks and rounds in turn, for minutes | `stress_glimmer` |
| Four users through the server | `silicon_serve::glimmer_serves_four_users_on_two_cards` |
| A prompt that fills the caches, three facts in it recalled | `silicon_glimmer_long` (a benchmark, about 40 minutes) |

**Agreement floors:** top-1 and top-5 at least 98%, mean logit PCC at least 0.995, over the 116 teacher-forced
positions of `prompt_sets/muse_glimmer_1_5.rs`.

```bash
cargo test -p tt-models --release --features weights --test glimmer_host       # the whole model streamed takes ~12 minutes
cargo xtask silicon --release --device 0 --filter step398_glimmer              # opens cards 0 and 1
TT_GEN_SLOTS=4 cargo xtask bench --release --filter silicon_bench_glimmer::glimmer_on_cards
```

`glimmer_half_layers` times one card's half of the first `TT_GEN_LAYERS` (4) layers, on one card. Both read
`TT_GEN_MAX_LEN` (8,192), `TT_GEN_SLOTS` (1), `TT_GEN_CHUNKS` (960), `TT_GEN_LENS` and `TT_GEN_NEW` (64).
`TT_GEN_CHUNK_RUNS` replays the chunk that many more times, so that a profile times all its ops (45 does).

**Performance:** a round for four users takes 68.0 ms and gives each 3.5-3.8 tokens over eight replies (2.3 in prose);
a step without guesses takes 57.1. A chunk of 960 takes 278 ms at 8,192 positions; a prompt that fills 262,144 positions
is read in 132 s, and a round there takes 98.7 ms (`1798403523`). Two cards, performance contract
([scoreboard](../../../../docs/learnings/performance-scoreboard.md)).

## Limits

- Two cards only. The weights are 29.2 GB in BFP8.
- 0.76 GB of GDDR a card is left at 262,144 positions and four slots, 23 MB on the fullest channel. A longer context means
  fewer slots.
- Agreement with the base model is measured up to 32,736 tokens: over the last 96, a step each, top-1 97.9%, top-5 100%,
  PCC 0.9997, no worse than after the text's last 1,920 tokens alone (`silicon_glimmer_agreement`, `1798154124`, before
  the drafter and the later speed work), and to 7,776 tokens as the model now runs: 99.0%, 100%, 0.9995 (`1798374110`).
  Past the window, four layers are held to burn-flex; at 262,028 tokens only recalled facts are checked. The reference is the F32 model on the host, some 5 hours for those tokens.
- The weights are read to their end even when the server is stopped while loading them.
- Open work: [roadmap](../../../../docs/plans/roadmap.md), and [its round against the memory floor](../../../../docs/plans/glimmer-read-overlap.md).
