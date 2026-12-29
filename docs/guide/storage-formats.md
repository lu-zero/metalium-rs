# Storage formats

How a tensor's values are held on the card, where they are converted, and what a model author chooses. The rule behind
it is [ADR 0004](../adr/0004-formats-are-edge-data-converted-only-at-unpack-and-pack.md): a format belongs to a
tensor's storage, and conversion happens only where a kernel unpacks or packs.

Code: `burn-tt/src/storage.rs` (storage of a Burn tensor), `burn-tt/src/numerics.rs` (contracts),
`tt-models/src/{quant,fp8}.rs` (a model's formats), `tt-kernels/src/{bfp,tensor,matmul}.rs` (images, layouts, routes),
`tt-kernels/src/index/dense.rs` (dense rows).

## Dtype and storage

A tensor has a **dtype**, which is what Burn sees and computes in, and a **storage format**, which is how its bytes
lie. Most tensors are F32 stored as F32. A weight is usually F32 by dtype and packed in storage.

| Storage | Bytes a tile | Values it holds |
|---|---|---|
| F32 | 4,096 and a 16-byte header, in a slot of 4,160 | all |
| BF16 | 2,048 and a header, in a slot of 2,112 | 8 significant bits, F32's exponents |
| BFP8 | 1,088, its slot | 7 magnitude bits, one exponent a run of 16 columns |
| BFP4 | 576, its slot | 3 magnitude bits, the same exponents |
| BFP2 | 320, its slot | 1 magnitude bit, the same exponents |

BF16 and F16 are also dtypes: a tensor computed in that type. FP8 (E4M3) is a checkpoint format only. `tt_models::fp8`
decodes it on the host, with its scales, and the result is stored as one of the formats above.

A block-float tile is its exponents and datums alone, which fill whole 64-byte units, so tiles lie end to end with
nothing between them. F32 and BF16 tiles keep room for a 16-byte header. No unpacker reads a header, but each steps
over one, so a block-float tile's base address is 16 bytes before its slot. `TileFormat::data_offset` and
`TileFormat::image_at` (`tt-isa`) hold this rule. Take addresses from them, never from `TILE_DATA`, where a tile may be
block float.

```rust
use burn_tt::storage::{StorageFormat, TensorStorageExt};
let w = w.with_storage(StorageFormat::Bfp8);       // logical F32, 1,088 bytes a tile
assert_eq!(w.storage_format(), StorageFormat::Bfp8);
```

`with_storage` makes a new resident tensor and keeps no host copy of the source. Values still on the host are packed
there and go up packed, bit for bit what the card's packer makes. It works on `TtBackend`, `Autodiff` and the fusion
backend `Tt`. For code that must also run on another backend, `F32Policy` and `NativeStoragePolicy` name the boundary
and do nothing there.

A checkpoint's own types need no F32 matrix in between. `burn_tt::storage::from_source` takes a `RowSource`
(`tt_layout::source`): a shape and a `fill` that decodes any run of rows and columns. The packing threads ask for 32
tiles at a time, so what a reader holds in F32 is a strip a thread, not the matrix, and the card gets the bytes that
`with_storage` makes of the whole. A reader for a new source type is a `fill`; packing and upload stay the same. Only
the block floats go by the strip: F32 and BF16, and an engine of several cards that share a tensor, take the source's
whole matrix.

## Where conversions happen

- **In a product, at the unpacker.** `A` and `B` each move in their own format (`matmul::SrcRoute::Edges`). A packed
  weight is read where it lies. An FP32 operand enters `Src` as TF32, which keeps 10 mantissa bits below the leading
  one; BF16 and BFP values fit in that, so **a product over a packed weight is bit for bit the product over the F32
  values the weight decodes to**.
- **At the pack.** An op computes in FP32 `Dst` and rounds once, to its result's format. Narrow types are not replayed
  op by op: compute in F32 and round where a consumer needs the narrow type. `burn_tt::{rms_norm_as, silu_mul_as,
  matmul_as, matmul_wide}` are the ops whose result dtype is named. `matmul_stored` names the result's **storage**: a
  logical F32 tensor held in BFP8, for values that are moved more than they are read, such as a shard's part of a sum. A
  product streamed over its weight packs it as it is made (`packs_bfp8` says from how many rows); any other makes F32
  and converts it.
- **Everywhere else, widened first.** An op that is not a product reads a packed tensor through a widened copy. The
  exceptions are `sum_norm_add` and `grouped_filter`, which read two BFP8 parts where they lie.

A packed weight is read in place only where it is a plain matrix: not a transposed view, not a slice, no batch
dimension. Otherwise it is widened at every call, which is slow and says nothing. So store the transpose
(`with_storage` makes a transposed view plain first), and keep a stored weight out of views. The exception is a BF16
**dtype** table, which `matmul_wide` reads transposed: a tied output head reads the table its lookup reads.

What storage a result has:

| Operation | Result storage |
|---|---|
| explicit `with_storage` | the format asked for |
| unary, or with a scalar | the input's |
| binary, matmul of two packed operands | the higher precision: F32, BF16, BFP8, BFP4, BFP2 |
| an F32 `A` by a packed weight | F32 |
| `matmul_stored` | the format asked for |
| reductions, softmax, attention, pooling, selects and gathers | F32 |
| views that keep groups of 16 columns whole | the same storage, shared |
| rearrangements that make new groups | F32, exact; cast again to compress |

A cast's backward pass is the identity (straight-through). Gradients, optimizer state, master weights and sensitive
losses stay F32. A record holds decoded F32: apply the plan again after loading. BFP storage is refused on a
single-program mesh; a tensor-parallel device stores each card's part.

## What is exact

| Conversion | Exact? |
|---|---|
| F32 values that are BF16 values, stored BF16 (a BF16 checkpoint) | yes |
| any other F32 to BF16 | rounded once, ties to even; subnormals become signed zero, NaNs are quieted |
| any storage back to F32 | yes |
| F32 or BF16 to BFP | rounded to the block's quantum: `bfp_round_trip` in `quant.rs` is the oracle |

So an F32 checkpoint may not be stored BF16 under the reference contract: that changes its values.

## Which contract uses which

`burn_tt::Numerics` has two contracts ([ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md),
[ADR 0008](../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)). The device's default is
`Reference`; `TtConfig::numerics` or `TT_NUMERICS=performance` sets it for an attachment, `with_numerics` for a
closure on one thread. A trace keeps the contract it was captured under, and a capture that asks for another part way
panics.

| | Reference | Performance |
|---|---|---|
| Weights | BF16 storage where the values are BF16, else F32 | BFP8; BFP4 for the MLP's `gate` and `up` as an option |
| Embedding table | BF16 dtype, held once for the lookup and a tied head | the same |
| Activations into products | F32 | BF16, rounded once where a norm or the MLP makes them |
| Residual stream, op arithmetic | F32 | F32 |
| KV cache | F32 | BF16 |
| Sums | order fixed by the definition | an op may reorder them, by its shape and never by the grid |
| Held to | bits of the specification models | agreement with the base model, and the same bits every run |

Results under either contract do not depend on the run. Matmul fidelity (phases) is a third choice, made for an
attachment: [matmul.md](matmul.md).

## What a model author chooses

`tt_models::quant::Plan` maps parameter names to a `Format`. The first rule whose pattern is part of the name wins. A
name that no rule matches stays F32.

```rust
let plan = Plan::for_numerics(numerics, WeightOptions::default());   // the contract's formats
let plan = Plan::new().rule("embed_tokens", Format::Bf16).rule("mlp", Format::Bfp4).rule("", Format::Bfp8);
let model = quant::apply(model, &plan, &quant::Native);              // Native: the card's storage
let check = quant::apply(model_on_flex, &plan, &quant::Emulated);    // Emulated: the same values as F32, any backend
```

- `Format::Bf16Stored` is BF16 storage of an F32 matrix. `Format::Bf16` and `Format::F16` change the dtype.
- `Emulated` is the reference for a packed model: the card's result is held to a model that computes in F32 on the
  rounded values.
- Most models wrap this in `for_inference(numerics, ..)`, which also fuses projections, sets the activations' and the
  cache's dtype and records the contract. `WeightOptions` has the opt-outs: `mlp_bfp4`, `f32_activations`,
  `f32_kv_cache`, `untied_head`.
- A checkpoint made by [`tt-quant`](../../crates/tt-quant/README.md) names each matrix's format itself:
  `for_inference_as(numerics, options, &QuantManifest::read(dir)?.plan())`. Its values already lie on those formats' grids,
  so packing them loses nothing. Packing any other weight to BFP4 or BFP2 **truncates** its magnitudes to 3 bits or 1.
  BFP4 is a choice for each matrix, not for a model: on SmolLM2-1.7B a quarter of them pass the contract's floors and all
  of them do not. Its attention inputs (`q`, `k`, `v`) are the most sensitive, `o` and the MLP's `down` the least. BFP2 cost it
  about 20 times what BFP4 does and has not been usable.
- Small tensors that decide something (a router, norms' scales, sinks) stay F32.
- Compute in F32. `Precision::Bf16`, a whole model in the BF16 dtype, replays Burn's rounding at every op: slower than
  F32 with packed weights, and less accurate.
- Store large weights before anything else is on the card. An F32 copy goes up first where packing on the host does
  not apply, and a fragmented channel may have no run long enough for it.

## How a weight is laid out

An ordinary tensor is **interleaved**: tile `t` on channel `t % n`. A stored weight is laid **by column**
(`tensor::Layout::ByColumn`): a column's tiles follow each other in one channel. A decode step's product reads whole
columns, so it reads them in large pieces. Blocks of a prompt chunk read the same weight a tile at a time, as before.

- There is one copy. A layout that would take more than 1/256 extra GDDR stays interleaved (`Layout::for_weight`),
  except that a weight with fewer columns than channels puts one column a channel.
- `Session::store_bf16`, `store_bfp` and their uploads do this. `TT_WEIGHT_COLUMNS=0` turns it off for weights stored
  from then on.
- Only a product's gather reads this layout on the card. Activations stay interleaved.
- `TT_WEIGHT_LAYOUT` belonged to a removed layout that held weights twice. Setting it is an error.

## Dense rows

A tile stores a row in two pieces of 64 bytes, so picking single rows from a tiled table reads many small pieces. The
B mover reads those at a small part of the card's bandwidth. **Dense rows** hold a table row by row instead: a slot
has up to 1,024 consecutive 32-bit values of one row, so a pick is one read of up to 2 KB
(`record::SELECT_ROWS_DENSE`).

| Call | What it does |
|---|---|
| `Session::dense_rows(table)` | an F32 table copied to dense rows |
| `burn_tt::matmul_grouped_dense` | a grouped product that writes its result as `DenseRows`, with no copy |
| `burn_tt::select_dense` | rows of it chosen by an index, as tiles |
| `burn_tt::combine_dense` | the sum of each row's `k` picks, in pick order: a mixture of experts' combine |

`DenseRows` is a type of its own because it is not a matrix: nothing else can read it. A copy pays where each row is
picked four times or more on average (`index::dense_pays`), and the row select uses it by itself then. A product that
writes dense rows pays at any count. All of this moves data only and is bit for bit. An index outside the table stops
the mover with `DOMAIN`. A mixture of experts uses these for its dispatch and combine:
[mixture-of-experts.md](mixture-of-experts.md).

On the card the packer lays rows out (`DenseBuild::Packer`). ttsim refuses that mode, so there the mover does it
(`DenseBuild::Mover`), with the same bytes.

## Limits

- ttsim refuses the packer's BF16 output mode for some routes, so gates over whole BF16 models run on silicon only.
- A BF16 operand unpacked to TF32 is undefined in hardware and is refused by name: a packed format enters `Src` as
  itself.
- A trace's inputs and its donated state must be ordinary storage, not packed. Compress inside the step. A BF16 dtype
  cache is ordinary storage.

## Formats the card has and nothing stores

What the unpacker reads besides the formats above. The codes of FP8 and the integers are gated
by `step473_eight_bit_formats`, on ttsim and on a card.

| Format | Code | What it is | Standing |
|---|--:|---|---|
| FP8, four exponent bits | 10, `Unp_LF8_4b_exp` set | a checkpoint's FP8 (E4M3): three mantissa bits, every normal value exact, subnormals flushed to zero | no storage |
| FP8, five exponent bits | 10 | FP16 cut to two mantissa bits | no use |
| INT8, UINT8 | 14, UINT8 with `SrcAUnsigned` | sign and seven bits of magnitude; eight bits | no storage; Burn's integers are I32 |
| INT16 | 9 | sixteen bits as they are | no storage |
| BFP8a, BFP4a, BFP2a | 2, 3, 11, unmeasured | BFP8, BFP4 and BFP2 with a five-bit exponent, FP16's | not planned: the same bytes as BFP8, BFP4 and BFP2 for less range |

FP8 and the `a` variants arrive in `Src` as FP16, which a product takes only beside another operand of a five-bit
exponent: an FP16 `A`, not today's F32 or BF16. An FP8 matrix's scales are not in the tile and would be applied apart.

FP16 is a checkpoint's format and a dtype, not a weight storage: BF16 takes the same bytes with F32's range.

## Gates

| Topic | Gates |
|---|---|
| BFP images, storage, Burn rules | `step92_bfp_formats`, `step94_bfp_storage`, `step95_burn_bfp`, `step96_mixed_bfp_mnist` |
| FP8, INT8, UINT8, INT16 into `Src` | `step473_eight_bit_formats` |
| BFP8 results of a product, BFP8 parts of a sum | `step445_weight_stream`, `step399_sum_norm_add` |
| BF16 weights | `step232_mixed_src_formats`, `step233_bf16_weight_products`, `step234_bf16_weight_storage` |
| BFP weights | `step239_packed_weight_products`, `step240_bfp_weight_storage` |
| Every pair of formats | `step241_one_matmul_builder` |
| Named result dtypes, BF16 activations and cache | `step270_native_bf16`, `step273_bf16_kv_cache` |
| Weights by column | `step268_column_weights` |
| The performance contract on a model | `step269_performance_contract` |
| Dense rows | `step361_rows_combine`, `step368_dense_select`, `step369_pack_rows`, `step413_combine_dense` |

What each format costs and saves on the models is in the [scoreboard](../learnings/performance-scoreboard.md).
