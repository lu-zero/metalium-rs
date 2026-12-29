# Plan: faster prefill

**Goal.** An 8,192-token prompt in 3 s or less on Qwen4-35B-A3B and Inkling 2 Mini, two cards, performance contract.
That is the minimum; the direction is thousands of tokens a second for any model. Decode must not get slower and each
model stays within its agreement thresholds ([ADR
0008](../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)).

How products run: [matmul.md](../guide/matmul.md). Experts: [mixture-of-experts.md](../guide/mixture-of-experts.md).
What was tried and lost: [failed-approaches.md](../learnings/failed-approaches.md). What others do:
[prefill-prior-art.md](../learnings/prefill-prior-art.md).

## Where it stands

| Model | 8,192 tokens | Conditions |
|---|--:|---|
| Qwen4-35B-A3B | 3,170.7 ms (`1798066413`) | 40 layers, `LayerPipeline`, `Tt`, 2,048-row chunks, without the guessing layer |
| the same | 3,195.8 ms (`1798065436`) | 1,024-row chunks |
| the same, as served | 3,215.6 ms (`1798229050`) | 1,024-row chunks, with the guessing layer, its state kept for the next turn |
| Inkling 2 Mini | 42.34 s | tensor parallel, 128-row chunks; **its card work is on hold** |

Qwen4 needs 171 ms more at 2,048 rows, 196 ms at 1,024. Two cards take turns, so `n` equal chunks cost `n + 1` slots of
a card's 20 layers. **The target is therefore 34 ms a slot at 2,048 rows (5 slots of ~619 ms), 1.7 ms a layer; or 22 ms
at 1,024 (9 of ~349), 1.1 ms a layer.** Other orders or mixes of chunk sizes do not help
([failed-approaches](../learnings/failed-approaches.md#model-scale-ideas-rejected-on-arithmetic)).

With the guessing layer of multi-token prediction a prefill takes about 1% longer. The first prefill of a process takes
5.1-6.8 s, because it also puts programs and pages in place.

## How to work on it

- Screen on four layers, card 0, with `TT_BLOCK_CHOICES` pinned; then one whole-model run on two cards.
- Before building, bound the gain: leave the op out, or feed it from L1. An op's modelled time is not a bound.
- Look for a structure that removes traffic or waiting. Several of the items below are worth about 1% each.
- Report ms, GB moved, idle units and the distance to 3 s.

## Qwen4: open items

Times are from a 1,024-row chunk of four layers (77.55 ms), card clock, performance contract, card 1 (`1798097493`; it
timed 199 of 299 ops). "Floor" is the least time the op's bytes and reads allow. The time above it bounds the gain; it
is not a forecast.

| Op | Time | Floor | What stands out |
|---|--:|--:|---|
| Route table (`route_pages`), a layer | 0.80 ms | 0.12 | more than half of it on 32 units or fewer |
| Fused experts (`moe_grouped_fused`), a layer | 4.65 ms | 4.07 | 16% of unit time idle |
| Hyper-connection read and its gate, each | 0.81 ms | 0.36 | one channel serves 19.9% of the bytes, 12.5% if even |
| DeltaNet's convolution and gate inputs, a layer | 0.53 ms | 0.15 | 11 kernels in a row, through GDDR |
| `combine_dense` and two products, each | 0.48 ms | 0.32 | 47% of unit time idle |
| The opening `float_select`, once a chunk | 0.53 ms | 0.19 | 131,072 reads of 64 bytes, each row read 11 times |

- [ ] **The route table over more units, in fewer ops.** Each layer runs 16 timed groups of small ops. The two longest
  take 208 us on 9 units and 142 us on 32.
- [ ] **The hyper-connection read and its gate** (`hyper_read_mix`, product, `div`, `sigmoid`, `mul`). Spread the bytes
  over the channels, then fold the element-wise tail into the op.
- [ ] **The fused experts' wait for room in L1.** On the slowest unit the mover waits 1.72 of 4.69 ms for a free slot.
  Find out first whether reading further ahead, or freeing slots earlier between `gate`, `up` and `down`, would shorten
  the op: its bytes alone take 4.07 ms.
- [ ] **DeltaNet's gate inputs as one op** (`softplus(a + bias) * -exp(A_log)` and `sigmoid(b)`), or inside the delta
  rule's first stage (`delta_blocks`). The convolution already ends in its `silu`.
- [ ] **`combine_dense`'s deal.** The slowest unit takes 485 us, the median 192.
- [ ] **The dispatch without its select** of `x` by expert: the fused experts would gather rows by index and tilize
  them on the unit. The select is 3.81 ms of a 144.6 ms four-layer chunk.
- [ ] **Unused expert pages skipped earlier.** They read no weights, but still cost entries and launches. Probes bound
  the gain at 1.2-2.6%. `SKIP_IF` cannot do it as it is: it refuses a list with `PAIR_CALL`, and a `TILIZE` cannot be
  skipped.
- [ ] **The wait before a chunk's replay.** A trace of several program segments that follows itself waits for the host
  to queue its first segment again: 6.8 ms (median) in profile mode. Not measured without the profiler, or on two cards.
  Measure that first.

Not worth starting: computing masks and position grids once a chunk (0.35% on Qwen4), and runtime arguments for
programs (0.3%). Both have a row in failed-approaches.

## Inkling: open items, on hold

Do not use the cards for these until the hold is lifted.

- [ ] A whole-model run at 512-row chunks. Six layers project 26.9 s at 512 and at 1,024 rows, against 38.4 s at 128
  rows: past 512 rows the cost a row binds, not the cost a chunk.
- [ ] **The dense products' weights read once a chunk.** At 128 rows they run on 24-48 units and read a weight about
  four times.
- [ ] **The position bias inside the attention kernel**, with keys and values kept in L1 across a block's queries.
- [ ] **The experts' activation inside the fused page**, as Qwen4's `moe_grouped_fused` has it.
- [ ] The six-layer chunk at 512 rows, timed with tensors put back in L1 where room allows
  ([l1-residency.md](../guide/l1-residency.md)).
- [ ] A layer pipeline, or attention by head ([inkling-attention-tp.md](../proposals/inkling-attention-tp.md)): today both cards
  run attention and every small op whole.

## Any model

- [ ] **Dense `A` multicast from spare units.** Below.
- [ ] **Products of short chunks.** At 128-256 rows a layer's products use 32-74 of 120 units and read `A` again 23-59
  times. Spreading them over the grid lost. Skipping the repeated reads bounds the gain at 5.8-6.0 ms a chunk on
  SmolLM2-1.7B.
- [ ] **Blocks chosen for their place.** The measured choice minimises a product's own time in a row of copies. Behind
  a barrier, the time to the slowest unit's end counts.
- [ ] **Activations kept sharded in L1 between ops**, so that a chunk's products do not write and read them through
  GDDR.
- [ ] **Programs the host puts back between traces** (about 1.25 ms a MB). Fewer distinct programs, or a cheaper way
  back. Programs a replay copies itself, from GDDR, cost only ~5 us a MB.
- [ ] **`[2048,8192] @ [8192,2048]` through Burn** is 1.7x slower than the same product from a session.
- [ ] **A GEMM gate:** a floor in TFLOPS for a few shapes, so that a slower kernel fails a test.
- [ ] **Batched products' blocks measured**, as single ones are. They run Auto's block.

### Dense `A` multicast from spare units

**The problem.** A dense product of a chunk with fewer rows than units want has many column blocks and few row blocks.
Every unit of a row reads the same strip of `A` from GDDR.

**The design.** Units that compute nothing read the strips of `A` and multicast them to the units that compute. The
existing multicast (`TT_OPERAND_REUSE=mcast`) loses because its senders also gather `B` and multiply, so their reads
are the critical path. A sender here does nothing else.

- The number of senders is the rate the product consumes `A` at, over what one unit can read and send (take 6.5 GB/s
  until measured), rounded up.
- Receivers are a full rectangle, as `op::WRITE_L1_MCAST` needs. A sender lies outside it.
- Credits go both ways, and all linked programs are placed before any list is queued (`Session::place_linked`), as for
  pull.
- Bits do not change.

At one tile row (a decoding step) this was built and lost: a free hand-out of `A` is worth 3% there
([failed-approaches.md](../learnings/failed-approaches.md), "A one-row product's `A` read once by idle units"). A chunk
of 128-256 rows has not been tried.

**Bound first,** with a probe on DeltaNet's input projection at 256 rows: receivers with `A` already in L1, and
senders alone. Continue only if the product would get at least 25% faster. Then a ttsim gate against the unshared
product, with one strip swapped as the negative control; then silicon; then a candidate in the measured choice, not a
default of its own.

## Done when

- [ ] Qwen4 prefills 8,192 tokens in 3,000 ms or less, whole model, two cards, medians of a release run.
- [ ] Inkling does too, once its hold is lifted.
- [ ] The scoreboard has both rows, and what was tried and lost has its rows in failed-approaches.

Then this file goes, and what it taught moves to the guides.
