# tt-quant

Offline post-training quantization into the block-float formats Blackhole unpacks (BFP8, BFP4, BFP2), and what each
format costs a model. It runs on the host. **Development only** (`DEV_ONLY` in `xtask/src/ship.rs`).

The result is an ordinary BF16 safetensors checkpoint whose matrices already lie on their formats' grids, and a
`quant_manifest.json` that names each matrix's format (`tt_models::quant::QuantManifest`). BF16 holds every BFP8, BFP4
and BFP2 value, so the usual loader packs the file without loss. Nothing is added at inference: no op, no firmware.

## What the hardware fixes

- **Sixteen consecutive outputs of one input channel share an exponent.** Weights are stored `[inputs, outputs]` and a
  group is a face row. The calibration moment is over the inputs, so it weighs a whole group alike, and the best exponent
  is a plain least-squares choice. Scaling an *input* channel (SmoothQuant) scales a group and its error together: it
  changes nothing for a power of two and next to nothing otherwise. What helps is acting on the *outputs*.
- **The packer truncates.** It rounds a weight to 7 magnitude bits, then drops the low ones: 3 stay for BFP4, 1 for BFP2.
  Values already on the format's grid pack exactly, so the rounding is ours to choose.
- **A BFP2 value is -1, 0 or 1** times its group's power of two, a BFP4 value -7 to 7.

## Running it

```bash
cargo xtask fetch-weights --model smollm2-1.7b-instruct
uv run crates/tt-quant/reference/calibration_set.py \
    --tokenizer vendor/weights/smollm2-1.7b-instruct --out target/quant/smollm2-1.7b
D=target/quant/smollm2-1.7b
cargo run --release -p tt-quant -- quantize --data $D            # every matrix in every format: the bank
cargo run --release -p tt-quant -- bench --data $D               # each format and method, by kind of matrix
cargo run --release -p tt-quant -- solve --data $D --min-pcc 0.99                       # each matrix's cost, and the smallest mix within the goal
cargo run --release -p tt-quant -- export --data $D --min-pcc 0.99 --out <dir>          # that mix
cargo run --release -p tt-quant -- bench --data $D --held-out 128 --checkpoint <dir>   # the result, by source of text
TT_QUANT_CHECKPOINT=<absolute dir> cargo xtask silicon --release --device 0 \
    --filter step475_quantized_checkpoint --include-ignored                            # its agreement, on a card
TT_GEN_MODEL=smollm2-1.7b-instruct TT_GEN_CHECKPOINT=<absolute dir> cargo xtask bench --release --device 0 \
    --filter silicon_bench_models::traced_generation_stream_ceiling                    # its speed; BFP8 without the dir
```

`tt-quant` without arguments lists every option. The model is SmolLM2-1.7B-Instruct unless `--model` says otherwise.

**Muse Glimmer 1.5** (`--model muse-glimmer-1.5`, `src/glimmer.rs`) fits neither a host in F32 nor one card, so its commands
differ, and `bench` and `refine` do not take it:

```bash
D=target/quant/muse-glimmer-1.5; M="--model muse-glimmer-1.5 --data $D"
/mnt/nvme/tt-lock.sh 0 cargo run --release -p tt-quant -- moments $M --card 0   # a layer at a time, on one card
cargo run --release -p tt-quant -- quantize $M --formats bfp4,bfp2              # on the host, about 3 minutes a layer
cargo run --release -p tt-quant -- original $M                                  # the original's answers, on the host
/mnt/nvme/tt-lock.sh all cargo run --release -p tt-quant -- solve $M --min-pcc 0.99    # on both cards
cargo run --release -p tt-quant -- original $M --prompts                        # and to the prompt set
/mnt/nvme/tt-lock.sh all cargo run --release -p tt-quant -- solve $M --prompts --min-top1 0.98    # what passes there
cargo run --release -p tt-quant -- export $M --min-pcc 0.99 --out <dir>         # the BFP4 and BFP2 matrices alone
/mnt/nvme/tt-lock.sh all env TT_QUANT_CHECKPOINT=<absolute dir> cargo xtask silicon --release --device all \
    --filter step398_glimmer::four_sequences                                    # its agreement
tt-serve --model muse-glimmer-1.5 --quantized <dir>                             # served
```

- **`solve`** holds the model in BFP8 on both cards and reads the texts as one trace. A matrix in BFP4 or BFP2 is written over
  the BFP8 one the trace reads (`burn_tt::overwrite`): BFP8 has every value of both, so one trace measures every mix. Logits
  are compared on the cards. A matrix's own cost is taken from the BFP8 model; a whole mix is held to the original in F32,
  whose answers `original` works out once. `step398_glimmer::a_matrix_in_fewer` holds a layer's costs to the host's.
- **`--prompts`** scores the mixes on the prompt set of the model's own gate (`step398_glimmer::four_sequences`), at the
  positions the gate scores. A mix that fails there needs no export and no gate run. `export` still chooses by the held-out
  texts, which have many more positions.
- **`export`** writes only the matrices that change. `Checkpoint::muse_glimmer_1_5_quantized` reads them over the model's own
  files, and the manifest gives each matrix's format to the loader (`Weights::format`).
- **Which mix is served** is `tt-serve`'s `--quantized`; without it the server keeps BFP8. The goal is chosen here, when a mix
  is exported, and the server says at its start what the manifest holds of it. Whether the answers are still right is for
  [`tt-serve-answers`](../tt-serve/README.md#whether-its-answers-are-right): agreement does not say it.
- Its layers norm what they add to the stream, so an error in a matrix's overall size costs nothing.

Another model needs `Stages` (`src/stages.rs`): its layers one at a time, the activation each matrix reads, and which matrices
inference fuses. A model a host can hold whole also gets `bench`, `refine` and the host's `solve` and `export` from `Whole`.

| Command | What it does |
|---|---|
| `moments` | What each matrix reads over the calibration set, as second moments: a file a layer in `DIR/moments`, about 1 GB for Glimmer. Goes on from the first layer missing |
| `quantize` | Computes the moments that are missing, on the host. Rounds each matrix to all three formats (or `--formats`) against the original model's activations. Any mix can then be put together without quantizing again. A run that stopped goes on from its first missing layer |
| `bench` | Holds one kind of matrix in one format, the rest as the performance contract does (BFP8 from the packer), and scores it against the F32 model. Compares `packer` (what storing a weight does by itself), `nearest` and `gptq` |
| `solve` | Takes each stored matrix alone to BFP4 and BFP2, then steps down in order of KL divergence added per byte saved, to the smallest mix within the [goal](#setting-a-goal) |
| `export` | Writes one of those mixes as a checkpoint |
| `refine` | Quantizes one chosen mix again, with the options below, scores it and writes it |

## Setting a goal

`solve` and `export` take the accuracy a mix must keep, and give the smallest mix that keeps it. Every limit named must hold:

| Option | Limit |
|---|---|
| `--min-pcc X` | Mean correlation of a position's logits with the original model's. **0.995 unless given**, the performance contract's floor |
| `--min-top1 X` | Share of positions whose likeliest token is the original's |
| `--max-kl X` | Mean KL divergence from the original's next-token distribution, in nats |

- **It is measured, not predicted.** Each mix is run whole on held-out text. The costs of matrices alone only order the mixes.
- **The search** halves the stretch between the last mix that passes and the first that fails, and never takes one past a failure.
  Scores are kept in `BANK/scores.json`, so a second goal measures only what is missing.
- **Name more than one limit below 0.995.** The correlation is a mean over every logit and hides a moved first choice; the first
  choice says nothing about the rest of the distribution, which sampling draws on.
- **The checkpoint records it:** `quant_manifest.json` has the goal and what was measured (`goal`, `kept`).
- `--target-gb X` instead takes the best mix of a size, whatever it keeps.
- No limit here says whether an answer is right.

## How a matrix is rounded

1. **`grid`**: the nearest values a group can hold, over the exponents worth trying.
2. **`gptq`**: rows rounded one input at a time, the most active first, each one's target moved by the errors already
   made, weighted by the inputs' second moment `X^T X`. No inverse is formed: with `X^T X = L L^T` the update is
   `W_i - (1 / L_ii) sum_{j > i} L_ji E_j`.

`refine` has three independent options on top. Each keeps inference as it is.

| Option | What it does |
|---|---|
| (always) | Layers in order: a layer is calibrated on what the *quantized* layers before it give |
| `--equalize` | Puts outputs of a size side by side: MLP neurons and each head's values reordered, `up`'s and `v`'s outputs scaled (and unscaled by `down`'s and `o`'s inputs), the residual stream's channels reordered everywhere. The model computes the same function (`src/equalize.rs`) |
| `--align` | Fits each matrix to the *original* product from the quantized inputs, which undoes part of the error made before it (`src/refine.rs`) |
| `--tune STEPS` | Moves a layer's rounding, and its norms' gains by up to 2%, down the gradient of the whole layer's error (`src/tune.rs`). The result is chosen on sequences the steps do not see, so no layer ends worse on them |

**The mix decides, not these options.** SmolLM2-1.7B passes the performance contract's floors with 24 of its 96 matrices in
BFP4 (1.560 GB of matrices against 1.812), on the host and on card 0, where a decode step takes about 5% less. 36 fail,
and so does any mix with BFP2:
[performance-log.md](../../docs/learnings/performance-log.md#smollm2-17b-which-matrices-can-take-bfp4-or-bfp2-2026-12-26-host-and-card-0).

Muse Glimmer 1.5 passes them with 20 of its 208 matrices in BFP4 (26.2 GB against 28.3). A mix of 18.0 GB, chosen for a PCC of
0.99 on held-out text, misses them (top-1 94.8%, PCC 0.985). It takes 18% off a decode step, leaves 5 GB more free on each card,
and answers tool calls and Python as well as BFP8 does, but Rust probably worse (142 of 156 tasks against 149):
[performance-log.md](../../docs/learnings/performance-log.md#muse-glimmer-15-in-fewer-bits-its-mixes-and-what-one-gains-2026-12-27-cards-0-and-1).

None of the options is worth using on SmolLM2-1.7B. With every matrix in BFP4, plain GPTQ from the bank and in-order calibration
score alike (KL 0.074); `--equalize` agrees on slightly more top-1 tokens (91.1% against 90.4%) at a higher KL (0.080), and
unsettles each text's first position; `--align` is worse or level from one fold to the next; `--equalize --align` is far
worse (0.25 to 0.30). `--tune` has not been compared. Another model may differ. The figures:
[performance-log.md](../../docs/learnings/performance-log.md#smollm2-17b-quantized-offline-to-bfp4-what-refines-options-add-2026-12-26-cards-0-and-1).

The per-layer error `refine` prints does not rank options: `--align` has half the error of plain in-order calibration in
the first layers, and in the last, and a worse score.

## On a card

`moments --model muse-glimmer-1.5 --card 0`, run under `/mnt/nvme/tt-lock.sh 0`, runs a layer and sums its moments on a Blackhole:
about 80 s a layer against 290 on the host, after some 10 minutes the first time, while the card times block choices. What the
matrices read stays on the card, and a moment is summed in square blocks of its lower triangle, so its width is not bounded by the
card's memory (`Calibrator` in `src/card.rs`, for any model whose layers are alike). The moments are kept, so the rounding needs no
card and can be done again. `--layers N` in steps lets the card go between them.

`refine --card 0`, run under `/mnt/nvme/tt-lock.sh 0`, computes the large products on a Blackhole and leaves the rounding,
which is sequential and small, on the host. `src/card.rs` captures one trace a site and one for the step to the next
layer, and writes each layer's weights over the last one's. The products must be traced: planned afresh each time they
take over ten times as long. The moments use `MatmulMode::Accurate`, since a few
positions with activations hundreds of times the others' (SmolLM2's layer 7 has one a sequence, with 98% of the energy)
make a fast product's rounding larger than the damping. `step476_quantizer_products` holds them to the host's. A line
"damped by ..." in the log means a moment was not positive as it should be: do not trust that layer.

It writes the checkpoint (`--out`) and does not score it, so that the card is not held while the host does:
`bench --checkpoint` scores it afterwards.

## One run does not rank two options

A few positions in ten thousand come out wholly wrong, and which ones do turns on next to nothing: over layers 0 and 1 of
SmolLM2 (`--all bfp4 --align`, on the host) summing the calibration sequences in the reverse order moved the error by 8%,
and leaving one of 192 out by up to 15%. Compare options over several `--fold`s, and a card's run with a host's likewise.

## The text

`reference/calibration_set.py` draws both sets from pinned public datasets and records nothing else; each set's SHA-256
identifies it. Both hold prose, chat, short and longer Python, Rust files, Rust tasks, tool calls and worked mathematics.
The calibration set leans to code and problem solving. The held-out set has equal shares and comes from other splits, so
`bench --checkpoint` can show whether one kind of text suffers more. A set that shares 24 tokens in a row with the scored
prompts is refused.

Two scores are reported. The **prompt set** is the performance contract's gate
([ADR 0008](../../docs/adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)); it has 232 positions,
so one is worth 0.43 points and it cannot rank two good mixes. The **held-out set** ranks them, by the KL divergence of
the next-token distribution. A text's first position is left out of it and shown in a column of its own (`first KL`): it
predicts from one token, which no prompt asks for, and models keep very large activations there, which the last layer must
cancel. With `--equalize` those positions alone, one in 255, took the mean KL from 0.087 to 0.187. Neither
score says whether an answer is right.

Matrices only are quantized in these scores: activations and the cache stay F32 on the host. The card gate covers both.

## Sources

A checkpoint's matrices may be F32, F16, BF16 or FP8. An FP8 matrix's scales are dropped with its codes. Open work, and
the ideas not built (a low-rank correction beside a BFP2 matrix), are in the
[plan](../../docs/plans/blackhole-native-ptq.md).
