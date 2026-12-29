# Attention and the KV cache

Which attention forms exist, when each runs, how the key/value cache is laid out and written, and how a model attends
to a long or a sparse context.

Code: `burn_tt::ops::module::attention` (Burn's operation), `burn_tt::attention_*` (forms a model calls by name),
`tt-kernels/src/{attention,attention_bounded,chosen_attention,softmax,block_cache}.rs` (the card's ops; the first two
with a folder of parts each: `attention/{plan,kernels,rows,partials,online}.rs`,
`attention_bounded/{shape,exp,roles,share,merge}.rs`),
`tt_models::{kv_cache, attention_sinks, chosen_keys}` (what models use). The contracts are
[ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md) and
[ADR 0008](../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md).

## The forms

A model that calls Burn's `attention` gets one of the first three rows, whichever fits. The rest are called by name.

| Form | Runs when | Result |
|---|---|---|
| One op for a step's rows (`Session::attention_rows`) | a few query rows a key/value head (rows x value columns at most 1,024), one mask row for all, whole tiles, and it fits L1 | bit for bit the composition |
| Scores kept padded (`padded_attention`) | no mask, no bias; a causal mask of at most 2^20 elements | bit for bit |
| Composition | everything else | the definition of the reference contract |
| `burn_tt::attention_online` | a prompt chunk over many keys | performance contract only |
| `burn_tt::attention_bounded` | a chunk or step whose scores have a known bound | performance contract only |
| `burn_tt::attention_partials` | attention with a bias or sinks, in blocks of keys | bit for bit its own composition |
| `burn_tt::attention_sinks` | a step's rows with a bias and sink logits | bit for bit its composition |
| `burn_tt::attention_chosen` | a chunk whose rows each chose their own blocks | performance contract only |

`attention_partials`, `attention_online`, `attention_bounded` and `attention_sinks` return `None` where the card's op
does not apply, and the caller composes. On the fusion backend `Tt` the fallback happens inside the stream. A refusal
by a limit of the op is said once on standard error (`burn-tt: attention as one op refused: ...`) and its composition
is charged to `attention/partials composed` in a profile, since it is much slower. A matmul mode other than `Fast`
always composes, and under the reference contract so do the forms marked performance only.

**A step's rows.** One key/value head runs on one unit: scores, scale and mask, maximum, `SUB_EXP`, sum, `DIV`,
product with the values. Only the queries, keys, values and mask are read, and only the context is written. With more
heads than units (a batch) a job runs several heads. Grouped-query attention needs no `repeat_kv`: the query heads of
a key/value head are folded into its rows.

The head's working set must fit the data arena: at `head_dim` 64, about 1,344 positions with BF16 keys and values and
960 with F32. More than half of it is the scores and the mask. A longer step uses the composition, or a form that
takes keys in blocks. `attention::fits_as` answers for a shape.

**The composition.** `Q K^T`, the scale and mask in one pass, the softmax, `P V`. The softmax subtracts the row's
maximum, with the clamps Burn uses. Over a row too long for one reduction it is one op that streams the row in passes
(`Session::softmax_rows`); `TT_SOFTMAX_ROWS=1` uses it for every row and `0` for none.

**In blocks, combined as they come** (`attention_online`, "flash-style"). The keys are cut into blocks. Each block has
its own maximum, sum and output, and a running state rescales by `exp(old max - new max)`. L1 holds one block, so
there is no longest context. Up to four query heads share a block's keys. The sums run in another order than the
composition's, hence the performance contract.

**Bounded scores** (`attention_bounded`). Where `|q k scale|` is at most 60 (queries and keys normalised, say) no
maximum is needed: blocks add up in any order. There is no running maximum, so it splits freely over units. **The
caller answers for the bound**, and for every row seeing at least one key. A masked key is a bias of `BOUNDED_MASKED`
before the scale, which needs a scale of at least 1/4. Ask `attention_bounded_on` before making the biases.
Where every block of keys has a unit to itself, blocks are no longer than leaves the next product room to read its first
chunk of weights ([matmul.md](matmul.md), "Prefetch").

**Biases and sinks** (`tt_models::attention_sinks`). `attention_sinks_by_length` attends up to 512 positions as one
softmax and cuts longer keys in blocks of 256 (`FLASH_BLOCK`), or the largest power of two that divides the length. A
decoder should say `FLASH_BLOCK` in `FixedShapeDecoder::length_block`, so a generator rounds its lengths and the
blocks stay large. A block that is masked for every row adds exactly zero, so a sliding window reads only its own
blocks (`flash_window`). The block size follows from the shape, never from the grid.

## The cache

`tt_models::kv_cache::FixedCache` holds every layer's keys and values at a fixed length, so that a step has the same
shapes at every position and can be traced once.

| `CacheLayout` | Stored shape | Used when |
|---|---|---|
| `PositionMajor` | `[batch, 1, len, kv_heads x head_dim]` | `head_dim` is a multiple of 32: a step's write is its projection's row as it lies, and a head is a tile-aligned column block |
| `HeadMajor` | `[batch, kv_heads, len, head_dim]` | any other `head_dim` |
| `Blocks` | `[1, 1, 32 len / block, 32 kv_heads]` | attention that chooses its keys by block (below) |

`CacheLayout::for_heads` picks between the first two. A decoder need not know which: `FixedWrite::write` and
`FixedWrite::attended` take and give the head-major form.

```rust
// Once a step. `position` is a tensor, so a replay moves it. `len`: the prefix attended to.
let write = cache.step_write_within(position, len);          // or chunk_write_within(start, c, len)
// In each layer:
let (k_cache, v_cache) = cache.layer(i);
let k_cache = write.write(k_cache, new_k);
let v_cache = write.write(v_cache, new_v);
let y = attention(q, write.attended(k_cache.clone()), write.attended(v_cache.clone()), Some(write.later()), ..);
```

- **A write costs its own rows**, not the cache's length: it is a `burn_tt::write_rows` at the rows of its
  positions: a `scatter_nd` with `Assign` whose caller promises that no row is named twice, so that the units share it.
- **What attention reads follows `len`.** Positions after the query are masked; a masked position adds an exact zero,
  so the result is that of a cache cut at the query. Rows past what a step attends to are never read before a step
  overwrites them, so a chunk's padding needs no mask of its own. A position at or past `len` does not see itself:
  choose `len` above it.
- **A tensor-parallel device** deals a position-major cache by heads (`tp::place_heads`). `zeros_whole_in` keeps it
  whole on each card, for a model whose attention runs replicated.
- **The dtype** is the model's: F32 under the reference contract, BF16 under the performance contract
  ([storage-formats.md](storage-formats.md)). Attention reads BF16 keys and values where they lie, with an F32 query,
  bit for bit as if widened (`burn_tt::attention_wide` says whether a backend can).

### Written in place

The cache is functional: a step returns the new state. In a traced set the state is **donated** to the capture
(`SharedStateTraces`), and its writes go to the buffer it already has, with no copy and no write-back. An eager
scatter always copies.

This is safe only if nothing reads the old state after the write. Each donated buffer counts its writes, and a handle
remembers the count it was made at. A read through an older handle panics by name (`a read of buffer .. after this
capture wrote it in place`). Read the tensor that `write` returned, and take views after it, not before.
`burn_tt::set_state_in_place(false)` is the negative control (`step199_in_place_cache_write`).

### Lengths and chunks

`tt_models::generate::Shapes` names the shapes a generator captures:

- decode steps attend to 64, 128, 256, ... and the whole cache: a step takes the smallest length above its position;
- prompt chunks are powers of two from 64, each with every length that holds it;
- the cache must be a multiple of the largest chunk, and the last length must be the cache's: both are refused by
  name.

`Shapes::for_cache` chooses defaults. A chunk's composed attention holds its scores several times over, so `score_cap`
makes the largest chunk smaller as the cache grows. Each length is a trace, so it costs GDDR and build time.
`with_steps` and `with_prefixes` choose fewer. A decoder whose attention wants whole blocks says so in `length_block`,
and the lengths are rounded up.

## Long contexts

What bounds a context, in the order it is usually met:

1. **GDDR for the cache**: `2 x layers x len x kv_heads x head_dim` values, two bytes each in BF16.
2. **GDDR for the traces**, which grows with the number of lengths and chunk sizes. A chunk's capture reuses the GDDR
   of its own freed intermediates (`TT_CHUNK_REUSE=0` turns that off; [l1-residency.md](l1-residency.md)).
3. **L1 for the one-op step**, above. Past it a step costs the composition's round trips.
4. **The program cache**: each length has its own programs. Traces page them in from GDDR
   ([traced-execution.md](traced-execution.md)).

A dense step reads the whole prefix, so its time follows the length once the cache is larger than the weights read a
step. To stop that, the model must attend to fewer keys: a window, or chosen blocks.

## Sparse attention over chosen keys

For a model whose attention reads a chosen few of the cache's positions, as Qwen4's does. The decision and its reasons
are [ADR 0009](../adr/0009-sparse-attention-gathers-its-chosen-keys.md); the code is `tt_models::chosen_keys`.

**What a model supplies.** A score for each query and block of the cache, `[t, blocks]`, F32, higher is better. A
block is 2, 4, 8 or 16 positions, starting at a multiple of its size. How scores are made is the model's own. In Qwen4
a score is a product of the query with a cached key a group (`QsaIndexer::scores`).

**A decode step:**

```rust
// Once a step. `visible`: how many positions the query sees, `[1]`, on the card.
let step = ChosenKeys::new(visible, len, block, k);

// In each layer:
let write = cache.step_write_rows(position, len);         // a write with no mask as long as the cache
let keys = write.write(cache_k, new_k);                    // first, so the query's own block holds its key
let values = write.write(cache_v, new_v);
let ids = step.choose(scores);                             // [1, _]: the k best blocks, and the query's own
let k = step.gather(write.layout(), keys.clone(), &ids);   // [1, kv_heads, step.rows(), head_dim]
let v = step.gather(write.layout(), values.clone(), &ids);
attention(q, k, v, Some(step.skip()), ..)
```

Everything stays on the card, so it traces, and a replay chooses anew at every position. `step.skip()` and the ids of
the query's own block come from the position alone and are made once for all layers.

**A prompt chunk** makes the same choice for each row, and one op reads each row's blocks as it attends them:

```rust
// A cache laid by block, chosen when the cache is made.
let layout = CacheLayout::for_chosen_blocks(kv_heads, head_dim, block);
// Once a chunk, if `burn_tt::attention_chosen_runs(device, shape, dtype)`; else mask the cache as below.
let chunk = ChosenKeys::new(visible, len, block, k);       // `visible`: `[t]`
let (write, _) = cache.chunk_write_rows(start, t, len);    // no `t x len` mask
// In each layer, after the writes:
let ids = chunk.choose(scores);                            // [t, _]
let y = burn_tt::attention_chosen(q, [keys, values], &ids, chunk.skips(), scale);
```

For the Qwen family `GatedAttention::forward_fixed` does the last part of both: pass it `Reads::Chosen(&chosen, ids)`.
A few rows at once (a pass of guessed tokens) go one at a time as steps do.

- **Ask `attention_chosen_runs` first.** Off the card, under the reference contract, and for a shape that does not fit
  a unit, the op composes a gather of every row's keys: `t` times a step's memory. There, mask the cache instead
  (`burn_tt::leave_out`, `Reads::Prefix`), as `Qwen4::fixed` does.
- **Short caches keep the mask.** Reading each row's own keys costs about the same at any context, which is more than
  one dense pass over a short cache. Qwen4 lays a cache by block from 16,384 positions (`qwen4::model::BLOCKS_FROM`).
  Another model has its own crossing: measure it. Below about `k x block` positions every block is chosen: attend
  densely.
- **The block layout** puts `block` positions of one head in one tile, so a chosen block is one read. Nothing reads
  that tensor as it lies; `write` and `attended` translate, at one copy of the prefix a dense pass. It holds one
  sequence.

| What it needs | |
|---|---|
| `len` and the cache's length | multiples of `block`, `len / block` more than `k` |
| `k` | 1 to 2,047 |
| cache | a step: any layout, F32 or BF16; a chunk: laid by block, `block x head_dim` = 1,024 |
| scores | F32, `blocks` a multiple of 32 for the card's op; any other width composes from sorts |
| queries | a step's one, or a chunk's rows; query heads a key/value head 1, 2, 4, 8 or 16 |

**The two operations alone.** `burn_tt::wide_top_k_ids(scores, limits, k)` gives `[rows, k]` ids, ascending, each row
among its own first `limits` scores; up to 16 a row `burn_tt::top_k_ids` is cheaper. `burn_tt::select_blocks(table,
ids, block)` takes a table's rows by blocks. Both return `None` on another backend, and `chosen_keys` composes the
same result there, which is how burn-flex checks it.

**How the card chooses** (`tt_kernels::sfpu::choose_ids`, one job; `wide_top_k` runs a tree of them):
1. The reader brings up to 6,144 scores into `Dst`.
2. The SFPU finds the `k`-th largest by bisection over the key's 32 bits, then which of its equals are chosen, and
   leaves a flag a place. It cannot bring the chosen together, since where one goes depends on every flag before it.
3. The writing mover does that in L1 (`op::COMPACT`) and writes the short row out.

## Gates

| Topic | Gates |
|---|---|
| One op for a step | `step209_attention_rows`, `step273_bf16_kv_cache`, `step281_attention_sinks` |
| Composition, long softmax | `step83_attention`, `step183_attention_jobs`, `step230_softmax_rows` |
| Blocks of keys | `step332_attention_flash`, `step366_attention_online`, `step385_flash_any_length`, `step397_attention_bounded` |
| Named refusals | `step380_attention_fallback_named` |
| Cache | `step185_fixed_decode`, `step199_in_place_cache_write`, `step437_block_cache`, `step438_burn_block_cache` |
| Chosen keys | `step434_wide_top_k`, `step435_select_blocks`, `step436_chosen_attention`, and `chosen_keys`' own tests |
| Long contexts | `step224_long_context`, `step188_smollm2_1_7b` (silicon only) |

Measured times are in the [performance log](../learnings/performance-log.md) and the
[scoreboard](../learnings/performance-scoreboard.md).
