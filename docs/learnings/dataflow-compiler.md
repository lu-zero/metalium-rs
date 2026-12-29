# Dataflow compiler: design reference

The source of truth for every optimization below Burn: what the machine does, the semantics that never change, the
transforms and when each is legal, the cost model, the outcome of every hypothesis, and the external research the
decisions were checked against. When an experiment or a review finds evidence for or against a principle, record it
here.

The binding decisions are ADRs [0003](../adr/0003-a-tile-level-dataflow-compiler-below-burn.md) (a tile-level
compiler), [0004](../adr/0004-formats-are-edge-data-converted-only-at-unpack-and-pack.md) (formats belong to edges),
[0005](../adr/0005-every-op-has-a-numeric-contract-schedules-choose-only-among-bit-equivalent-options.md) (numeric
contracts) and [0006](../adr/0006-two-numeric-contracts-reference-and-performance.md) /
[0008](../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md) (the two contracts). How the
built machinery works is in the guides: [architecture](../guide/architecture.md), [matmul](../guide/matmul.md),
[storage formats](../guide/storage-formats.md), [kernel fusion](../guide/kernel-fusion.md), [L1
residency](../guide/l1-residency.md), [traced execution](../guide/traced-execution.md).

Hardware: Blackhole A0, 120 Tensix tiles a card on ours (12 of 14 columns). Code and other documents cite the numbers
here (T1-T10, S1-S5, F1-F6, X1-X10, D1-D9, H1-H23): keep a number resolvable when its text changes.

---

## 0. How to read and change this document

**Evidence decides.** A principle is here because evidence supports it, not because Tenstorrent did it, and not
because they did not. Where the two disagree, §10 records both and the experiment that decided.

| Tag | Meaning |
|---|---|
| **[HW]** | A hardware fact: `vendor/tt-isa-documentation`, `cfg_defines.h`, or the [operating notes](silicon-operating-notes.md) |
| **[MEAS]** | Measured in this repository; a run id (ten digits, found in the [performance log](performance-log.md)) or a gate |
| **[PUB]** | A published result, cited in §14 |
| **[HYP]** | A hypothesis, provisional until its experiment runs (§13) |

To change a principle, record the measurement or source that overturns it, edit the principle and its tag, and
supersede the ADR if one states it. A refuted hypothesis keeps its line in §13.

## 1. What "dataflow" means here, and why a compiler

**A dataflow program is a graph of sequential processes that exchange tiles over bounded channels, placed in space.**
Data moves explicitly from one core's SRAM to another's. A process runs when its inputs have arrived and its outputs
have room. Burn's backend API assumes the other model: an op is a kernel launch over global memory, and the next one
starts when it ends. Blackhole has no caches between L1 and GDDR, and five processors a tile that move, unpack,
compute and pack independently [HW]. It runs the launch model correctly, but only by making every op a round trip to
GDDR behind a barrier.

Where the stack is dataflow today:

- within a tile, reads, compute and writes overlap through credits and double-buffered halves of L1
  ([streaming](streaming-dataflow-architecture.md));
- traces remove host dispatch, and split-phase barriers let a unit do its control work and read ahead before a barrier
  releases;
- residency keeps a capture's tensors in L1 and writes a producer's output into its readers' L1;
- a product's units share `A` over L1 (§6, X4), and weights for the next product are read while earlier ops run (X8).

**Why a compiler and not more hand-written ops.** Decisions that span ops, cores or formats need somewhere to be made.
Made op by op, the work grows as ops x formats x transforms. Made once, they need four things: a description of an op
that transforms can read (§5), formats as data (§4), one channel abstraction (§7), and a numeric contract that bounds
what a transform may change (§3). It is not a multi-dialect stack: it is native Rust over the machine form (§5), an
eager op compiles in microseconds, and only a capture may take longer.

---

## 2. Fundamental truths of the machine

Each is a fact the compiler models. None is a preference.

**T1. The memory hierarchy** [HW] [MEAS]

| Level | Capacity | Rate |
|---|---|---|
| `SrcA`, `SrcB` | 2 banks each of 64 rows x 16 columns x 19 bits | read by every `MVMUL` |
| `Dst` | 8 FP32 tiles (512 x 16 x 32 bit) or 16 tiles of 16 bits, the same storage | accumulates at the Matrix Unit's rate |
| L1 | 1,536 KiB a tile. The data arena is 896 KiB; captures also plan into 88 KiB above it (`tt_isa::l1::REGIONS`) | a few cycles to its own cores |
| NoC, two of them | 64 bytes a flit at 1.35 GHz | unicast, and multicast to a rectangle |
| GDDR6 | 32 GiB in 8 channels | 512 GB/s peak; the movers reach about 500 |

**T2. Compute** [HW] [MEAS]

- **Matrix Unit.** One `MVMUL` multiplies an 8x16 `SrcB` block by a 16x16 `SrcA` block into `Dst`, once a cycle a
  fidelity phase: 4,096 FLOP a cycle a tile, about 166 TFLOPS at HiFi4 on 120 tiles.
- **SFPU.** A vector unit, far below the Matrix Unit (`SFPMAD` is 1/64 of `MVMUL`'s rate on Wormhole). Every op that
  is not a contraction is bound by the SFPU, by data movement, or by pushing instructions.

**T3. Formats are converted only by the unpackers and packers.** Compute happens in three families [HW]:

| Family | In `Src` | In `Dst` | L1 formats |
|---|---|---|---|
| e8 | TF32 or BF16 | FP32 or BF16 | FP32, BF16, BFP8/4/2 (BFP to BF16 is lossless) |
| e5 | FP16 | FP32 or FP16 | FP16, FP8, BFP8a/4a/2a, all lossless |
| int | Integer "8" | Integer "32" | INT8, UINT8; INT32 to `Dst` only |

`MVMUL` takes operands of one family. So a storage format changes a tile's bytes, the unpacker's and packer's
configuration, and the cost model. It never changes the schedule of compute. Narrowing at pack has fixed semantics,
which belong to the contract: nearest with ties away from zero (or stochastic), denormals flushed, -0 to +0, and an e8
NaN becomes infinity.

**T4. An exact product needs only the fidelity phases its operand formats fill** [HW]: BFP4, BFP2 and FP8 one phase,
BFP8 two, BF16 four, TF32 and FP16 four and still one `SrcA` mantissa bit short. `Dst` holds full precision whatever
the count.

**T5. The Matrix Unit's accumulation is a defined rounding that depends on order** [HW] [MEAS] (gate
`step158_matmul_accumulation`, [notes](silicon-operating-notes.md#matmul-accumulation-the-matrix-units-group-adder)).
An `MVMUL` is a dot product of 16 terms in two groups of 8. Each group is aligned to `2^(largest exponent sum - 10)`,
its products rounded half up, and summed exactly. Each group sum is added to FP32 `Dst` with ties toward +infinity,
phases in order, faces in order. **So an output's bits depend on how its `K` terms are grouped and in what order they
are added.** Keeping both keeps the bits. An FP32 partial packed and unpacked again is an identity, so cutting `K`
into chunks is exact.

**T6. Five processors share a tile's coprocessor** [HW] [MEAS]. B reads on NoC 0, NC writes on NoC 1, T0, T1 and T2
unpack, compute and pack. T0-T2 share the configuration unit and 8 semaphores, so all three retire a batch together.
Overlap across batches needs configuration that does not change between them, or a fence.

**T7. NoC order, atomics and multicast** [HW] [MEAS]

- Packets on one virtual channel and one route do not reorder. A write followed by an atomic has no order, and neither
  do requests on different NoCs. A *credit after data* therefore waits for the data's acknowledgements.
- An atomic increment reaches any Tensix L1, and a rectangle by multicast.
- **Multicasts that share a rectangle, or come from several senders at once, run one after another.** One sender a
  rectangle is the safe form.
- Each GDDR endpoint is owned by one NoC. A transaction ID's outstanding count is the tile's, not the core's.

**T8. GDDR is one queue, and it serves units unevenly** [MEAS]
([notes](silicon-operating-notes.md#units-reading-gddr-together-are-served-unevenly))

- Prefetch traffic is paid for by the small ops that wait behind it.
- Units that read together are served by position. Two reads in flight a unit evens it out (`dm::STREAM_CAP_DEFAULT`;
  3 for packed weights).
- **A unit's read rate is Little's law:** reads in flight x entry bytes / latency. A 2 KiB read takes about 1.3 us
  under a decode step's load, against 0.3 alone. Past about 32 requests in flight a channel the card's total falls. So
  **entry size is the free axis**: 16 KiB entries hold 500-506 GB/s at 1-3 in flight.
- At equal entry sizes, a reader placed beside its bank gains nothing (F27).
- Tenstorrent reports the same unfairness on Wormhole [PUB], and answers it with one reader a bank, one hop away.

**T9. Silicon keeps state, and harvested tiles hang the NoC** [HW] [MEAS]. L1 and configuration outlive programs and
processes, so a program establishes every piece of state it relies on. Grids come from ARC.

**T10. Fixed costs** [MEAS]

- An op enqueued from the host costs about 3.4 us a unit. Traces are the normal way to run anything repeated.
- A traced small op costs about 10 us. Its barrier is a few microseconds of that. After a product, a barrier's time is
  mostly the slowest unit's work, so removing the barrier saves little: a dropped barrier was priced at 31 us by a
  plan and was worth about 1 on the card.
- **Outside products, time follows list entries, not bytes.** Moving a tensor from GDDR to L1 with the same entries
  pays about 0.5 ms a GB.

---

## 3. Semantics that never change

**S1. Every process follows Kahn's discipline** [PUB]. A process is sequential and deterministic; a read blocks until
its data has arrived; no process chooses between inputs by which came first; atomics carry credit counts, never data.
Kahn's theorem then gives every channel the same history under any schedule, speed or placement. *This is what lets
the compiler schedule freely without touching bits.* Choosing *work* at run time is legal (a unit may claim its next
output column from a counter, since each output's whole reduction stays on one unit). Choosing *data* by arrival is
not.

**S2. Every op has a numeric contract**, part of the algorithm and not of the schedule. It states:

- the **reduction order**: for each reduction dimension, its chunk size and combine tree;
- the **accumulator**: FP32 `Dst`;
- the **fidelity**;
- the **rounding points**: every pack that narrows, and how (T3);
- any **approximation**: an SFPU program's own semantics, as the SFPU interpreter defines them.

There are two contracts (`burn_tt::Numerics`, ADR 0006). *Reference*, the default, is `K` ascending with the groups
the hardware forms, partials through FP32 `Dst`, HiFi4 and F32 activations, bit for bit against the specification
models. *Performance*, for inference, uses BFP8 weights, BF16 activations into products, lower fidelity, and ops that
add in another order. It is deterministic and held to the base model's agreement thresholds, not to bits (ADR 0008).
Under it a schedule may change results; the rules below that say "bit for bit" bind the reference contract.

**S3. Under the reference contract, a schedule chooses only among bit-equivalent options.** Tiling and dealing
*parallel* dimensions is always legal. A reduction dimension is split or reordered only as its contract states. A
transform that cannot prove equivalence is a different contract, opt-in and named, or it is not done. Tuning then
never changes results.

**S4. Split points belong to the contract, never to the core count** [PUB: Stream-K, Thinking Machines]. A result must
not change with the grid. ADR 0008 lets the performance contract's results change with chunk size and card count; runs
on the same setup stay equal.

**S5. Determinism in values, not in time.** Groq fixes time with a fully static machine [PUB]. Here credits set the
timing, and it is measured.

---

## 4. Formats are data

- **F1. One descriptor.** `tt_isa::format::TileFormat` holds what depends on a format: its L1 code, image and slot
  bytes, family, legal unpack and pack routes, mantissa bits a phase, and behaviour on narrowing.
- **F2. A format belongs to an edge, not to an op.** An op's body is written against families, and each operand and
  result edge names its format. BFP8 weights by BF16 activations is one op with two edge formats, not another builder.
  Buda did this and that part worked; its policy, set by environment-variable heuristics, did not [PUB].
- **F3. The compiler owns all format state.** A program writes every unpacker and packer setting it relies on (T9).
  Nothing trusts a claim about the previous format.
- **F4. Never split a BFP exponent block** (16 datums, one face row). A view, slice or pad that cuts one converts
  through a wider format, on purpose, and says so.
- **F5. Adding a format is adding a row.** New code is needed only for a new family or a host conversion. The test for
  an optimization: does it name a format? Then it is in the wrong layer.
- **F6. Fidelity comes from the edge formats** (T4, `full_precision_phases`), not from a knob a format. The derived
  count gives HiFi4's bits for every pair of FP32, BF16 and BFP edges *while no product overflows FP32* (gates
  `step238`, `step241`), so under the reference contract it is opt-in (`TT_DERIVED_FIDELITY=1`).

---

## 5. The IR stack

Lowering is progressive and each level keeps what the next needs. Nothing is raised back.

**L0, the Burn graph.** burn-fusion's stream, and a trace's capture. The compiler takes graphs from here and does not
ask Burn about placement.

**L1, the tile-generic op** (`tt_kernels::tile_op::TileOp`): a domain of iterators (parallel or reduction), operands
and results as a tile map and an edge each, a body behind the `Microkernel` trait, and a numeric contract. Index maps
and iterator kinds are what `linalg.generic` and tt-mlir's `d2m.generic` use [PUB]. The body is the only part that
knows the op, which is BLIS's split [PUB]. Products, the element-wise SFPU family and row reductions are built on it.
Attention, the delta rule, hyper-connections and other fused kernels are builders of their own.

**L2, the dataflow graph.** Within an op, `tt_kernels::channel`: processes on a unit's roles joined by channels that
are local, remote, broadcast, through GDDR, or between roles. A broadcast lowers to multicast. Across ops,
`tt_kernels::graph`: a capture's ops with their descriptions and producer-consumer edges, checked against the
residency graph. It is description and checking: no pass applies a decision over it yet. **The movement program is
readable data**; Buda's overlay was a black box [PUB].

**L3, the machine form.** Jobs and steps, mover records, `code::Code`, `l1::Requirements`, credits, semaphores, and
the program cache keyed by words. The compiler emits these.

**Pass order**, after D2M's pipeline [PUB]:

| # | Pass | Where |
|---|---|---|
| 1 | the generic op | `tile_op` |
| 2 | grid selection and the deal | `tile_op::distribute` |
| 3 | fusion | burn-tt's fusers, above |
| 4 | L1 blocking | `tensor` (`block_stream_plan` and the measured choice) |
| 5 | allocation | `tile_op::allocate`, `l1::Requirements`, `residency` |
| 6 | explicit channels | `tile_op::channels` |
| 7 | `Dst` tiling | `tile_op::dst` |
| 8 | role split, then credits, pull and multicast | `tile_op::{lower,reuse,multicast}` |
| 9 | the movers' schedule | `tile_op::ahead`, `session`, `barriers` |

**Every resource is counted before code is emitted:** L1, `Dst` rows, semaphores, the program slot, entries, requests
in flight. Passing a limit is a decision at plan time or a typed refusal, never a retry. Buda found its limits
afterwards, with up to 20 placer retries [PUB].

---

## 6. Transforms, written once

Each states its legality, its effect and its evidence.

**A default transform holds a weight's bytes once.** Extra GDDR is bounded by a constant, or by what already scales
with the workload (activations, the KV cache, traces), never by the weights. One that stores a weight twice stays
opt-in. Judge it on the largest model in scope, not on the test model.

| # | Transform | Bit for bit? | State and evidence |
|---|---|---|---|
| X1 | **L1 blocking**: blocks of `mb x nb` tiles, `K` in chunks, FP32 partials reloaded | Yes (T5) | Default. No model ranks blocks well, so a capture times them (H9) |
| X2 | **`Dst` subblocks and half-sync**: math fills one half while pack drains the other | Yes | Default (`tile_op::dst`, gate `step246`), 1.12x on average (H2). A continuing chunk's reload stays serial. Its programs are larger, so traces page more of them |
| X3 | **Grid distribution** of parallel dimensions | Yes; never a reduction split | Default, over any measure of work |
| X4 | **Operand reuse across cores**: a few units read, the others pull or are sent the strip | Yes | `A` pulled where a measurement gains; multicast is opt-in (H1, D5) |
| X5a | **Register fusion**: a prologue or epilogue in `Dst` | Yes, by the rounding rule below | Compound SFPU kinds and element-wise graphs, gated against their composition. H10 for epilogues |
| X5b | **L1 fusion** of a producer and consumer on one core | Same rule | `Requirements::fuse` exists; ops with chained jobs use the idea by hand |
| X5c | **Cross-core fusion**: a producer writes its consumer's L1 | Yes | Residency, in captures |
| X6 | **Barriers become channel edges**: a unit starts when its own inputs are ready | Yes (S1) | Edge credits lost and were deleted (H4). Pruned, sparse and split-phase barriers are the default |
| X7 | **Spatial pipelining**: ops on disjoint core sets, linked by channels | Yes (S1) | Killed for batch-1 decode (H5) |
| X8 | **Prefetch** of operands that depend on no data | Yes | Default (`tile_op::ahead`). It competes with small ops for the one queue (T8) |
| X9 | **Storage laid out for the reader** of a static operand | Yes | Default: weights by column (`Layout::ByColumn`, `TT_WEIGHT_COLUMNS=0` off), 1.7B decode -8.5% (H11). The relaid second copy is deleted |
| X10 | **A unit's read pipeline**: entry size, reads in flight, the deal's evenness | Yes | Large entries and the even deal are defaults (H11, H18). Deeper queues and rate-weighted deals lost |
| - | Split-K, flash-attention's rescaling, packer L1 accumulation, 16-bit `Dst`, fidelity below exact | **No** | Performance contract only. Attention's chunked ops rescale; accumulation and split-K are not built (H19, [failed approaches](failed-approaches.md#attention)) |

**X5's rounding rule makes fusion independent of formats.** A fused body equals the unfused graph exactly when every
pack of the unfused graph that narrows is replayed as a rounding to that edge's format. Under the performance
contract, compute in F32 and round once, where a consumer needs the narrow type.

**X6: what a barrier orders.** Data dependencies, reuse of L1 and programs, or nothing at all (captures drop those).
Credits express the first and planned lifetimes the second. What remains to win is overlap, and measurements say the
tail after a product is its slowest unit's work, which no synchronization removes.

**X9 and X10: what was learned.**

- The layout at tile-sized entries buys nothing. It pays by allowing 16 KiB entries.
- Large reads ahead need a read-ahead cap of 1, or the small ops above them lose more than the products gain.
- Units in lockstep that read column after column meet on the same channels. Reading the columns' pieces in turn fixes
  it.
- A weight whose columns do not fill the channels evenly stays interleaved (`Layout::for_weight`), except one with
  fewer columns than channels.
- Any test added to the movers' per-tile loops cost every model 1.5-3%, by code placement alone. Bracket such a change
  against the committed baseline, not against its own off setting.

---

## 7. Scheduling, buffers and deadlock

- **Rates.** Every channel declares its tokens a firing at both ends (synchronous or cyclo-static dataflow [PUB]). A
  graph whose balance equations have no solution is refused at plan time.
- **Credits are reverse edges.** A channel of depth `d` is a data edge and a reverse edge that starts with `d` credits
  [PUB: SDF3]. That is the reserve/push and wait/pop protocol of a circular buffer.
- **Deadlock is checked before emission** (`channel::Graph::check`). Every cycle, reverse edges included, holds enough
  initial tokens, or the graph is refused.
- **Depth 2 is the default.** More depth is chosen from L1 room and the throughput it buys.
- **Credit granularity is a cost decision (D6).** Within a tile a credit is a batch. Across tiles a credited hand-off
  costs about 1.8 us, so it covers many tiles.
- **Cross-core credits** are atomic increments into an L1 word, sent after the data's acknowledgements (T7).
  `op::CREDIT` drains the mover's requests, sends one atomic and waits for its response; `op::WAIT_CREDIT` is a fenced
  local poll that can be aborted and compares modulo 2^32. `channel::Ring` lowers to them and refuses a producer that
  writes after its page's credit or into a slot not yet freed (gate `step242`).
  - Credit words are declared like any buffer (`Requirements::channel`), alone in 16 bytes. The host writes their
    first value (`channel::prepare`); the card never resets them.
  - **An op's own credits are not in its L1**, because other ops overwrite that L1 and a peer may credit before the
    owner has zeroed. They live in fixed words (`tt_isa::dm::CREDITS`), zeroed when the movers start. Each owner takes
    its total back after its last wait, so an op, and a replay, end where they began.
- **The host must not deadlock on a linked op.** The session queues an op in rounds and may wait on one unit in the
  middle of one. With units that credit each other, that is safe only if every unit's segments are cut at the same
  chunks (`session::linked_groups`), and if the programs of a linked op stay resident until all its lists are queued.
- **Barriers remain** where no channel can express the dependency: through GDDR with readers unknown at plan time, at
  a host synchronization, and at reuse of a region the planner does not track.

---

## 8. The cost model

- **A roofline whose inputs come from the descriptors:** bytes an edge (tile bytes x reads a tile), `MVMUL`s x phases,
  instruction words x push rate, unpack and pack cycles a route, mover entries x cost an entry (about 216 cycles for a
  planned GDDR read), the ceilings of GDDR and the NoC, and fixed costs an op.
- **Calibrated, not trusted.** The modelled block was 1.47x slower than the best on average (H9), so a capture times
  the candidates on the card, once a shape and format pair. The same holds for whole plans: `cargo xtask plan` prices
  a host-only capture with a prior fitted to profiles, and ranks changes of the kinds it was fitted on
  ([profiling.md](profiling.md)). Price a change by entries as well as bytes, and a dropped barrier at about 1 us.
- **What is timed must be what a model pays.** Time a product as the difference between traces of `R` and `2R` copies,
  unprofiled; one replay alone counts the fixed cost and favours blocks that leave units idle.
- **Greedy choices an op first** (D4). A global solver comes when a measurement shows greedy losing.
- **A tuning cache is keyed by op, shape, edge formats and contract**, and holds only candidates the contract allows.
  Per-model, hand-picked configurations are an anti-pattern [PUB: TT-Metal's program configs].

---

## 9. How to extend

- **A new format:** add its `TileFormat` row (each field from `vendor/` or measured), a host conversion in `tt-layout`
  if the host produces it, and a row in the format-matrix gates. No op changes.
- **A new op:** write its `TileOp`, its specification model, and pass the [op checklist](../guide/adding-an-op.md).
  Tiling, dealing, reuse, channels and formats come from the passes.
- **A new microkernel:** write its semantics and implementation together, so that passes can match it [PUB: TensorIR];
  give its use of `Dst`, `Src`, semaphores and program words; calibrate its cost.
- **A new transform:** state its legality under S2 and S3; write a prediction and a kill line first; gate it against
  the unscheduled composition and against the previous schedule, with a negative control that breaks equivalence on
  purpose.

---

## 10. What other systems teach, and the decisions they leave us

**Adopt:**

| From | What | Why |
|---|---|---|
| Kahn, SDF, SDF3 | processes and channels, rates, credits as reverse edges, deadlock and buffer analysis | theorems: the same bits under any schedule |
| `linalg.generic`, `d2m.generic` | index maps, iterator kinds, staged lowering | transforms written once |
| BLIS, CUTLASS | only the microkernel and converters know the machine; convert at the operand's boundary | matches T3 |
| MLIR-AIE `objectFifo` | one producer, N consumers, depth, broadcast and join | lowers to locks and DMA as ours does to credits and movers |
| Buda | formats an edge; core-to-core pipes | the part that worked |
| TT-Metal | circular buffers with semaphore credits; reader, compute, writer; traces | the same design within a core |
| TT-Lang | depth 2 by default; a verifier for pipe roles | channel roles checked at compile time |
| SambaNova SN40L | cores in proportion to work; static lifetimes and bandwidth | a plan before a run |
| Graphcore Poplar | out of memory is a compile error | matches `PlanError` |
| Cerebras | keep a layer-at-a-time fallback | its pipelined mode fits models under about 1B parameters |
| tt-metal's DRAM-sharded decode matmul | weights stored for their readers, 16 KB pages, rotating transaction IDs | 88-90% of 512 GB/s on one product; ours is X9 and X10 |
| Megakernels (Hazy, MPK, Cohere) | static instruction lists a core, fine counters, next weights loaded under the current op | 62-80% of bandwidth at batch 1; traces already have most of it |
| Deterministic inference (Thinking Machines, SGLang) | a fixed split *size*, never a count set by the machine | S4; a batch-invariant matmul costs them about 20% |

**Avoid** [PUB]: finding limits by retrying (Buda); hand-picked configurations a model (TT-Metal); precision policy in
environment variables (Buda); implicit format state (`reconfig_data_format`); two defaults for one setting (TT-Metal's
LoFi against a helper's HiFi4); tests by correlation where a model can predict bits; compile times of minutes to hours
(Cerebras); cycle-level static scheduling (Groq).

**Decisions between Tenstorrent's design and an alternative:**

| # | Question | Decision and evidence |
|---|---|---|
| D1 | Lowering: staged, or a builder an op | **Staged.** The passes name no client (H6) |
| D2 | Partials across `K` chunks: packer L1 accumulation, or reload into FP32 `Dst` | **Reload.** Accumulation changes the rounding, and is bounded below its line (H19) |
| D3 | Decode weights: one reader beside each bank, or any unit reads any channel | **Any unit.** Bank-local readers gain nothing at 2 KiB entries (F27) and 1.04-1.06x at 16 KiB (H17) |
| D4 | Layout search: greedy or a solver | **Greedy**, provisionally. tt-mlir removed its solver after 50 models [PUB] |
| D5 | Sharing a product's operands: 2-D multicast, or pulled from a few holders | **`A` pulled, where a measurement gains** (`Reuse::Auto`): 1.33-1.44x with an FP32 `B`. `B` pulled loses: a holder's L1 fan-out binds. Multicast is bit for bit and opt-in (`TT_OPERAND_REUSE=mcast`), and has not beaten the measured blocks |
| D6 | Credit granularity: a page or a batch | **A batch or many tiles.** A hand-off costs 1.8 us against 0.14-0.23 us of math a tile pair (H8) |
| D7 | Rows read by many units: multicast or sharded | **Sharded.** Contended multicast took 43.9 ms a step against 20.9 |
| D8 | `Dst` width | **FP32.** Four tiles a half, against eight in BF16 |
| D9 | Fidelity: a knob an op, or derived | **Derived**, as a contract of its own (F6); HiFi4 is the reference default |

---

## 11. What stays

Decided elsewhere and assumed here: instruction streams as data; the program cache keyed by words; the L1 planner and
`PlanError`; a tile slot a format, 64-byte congruent; B reads on NoC 0 and NC writes on NoC 1, each GDDR endpoint
owned by one NoC; card-checked reads only; the build-time instruction gate and `tt_isa::ttinsn::validate`; traces and
planned residency; specification models as oracles; ADR 0001 (generic across LLMs) and ADR 0002 (one profile mode).

---

## 12. Verification doctrine

- **Equivalence first.** Under the reference contract every transform is gated bit for bit against the unscheduled
  composition (or the path it replaces) and against the specification model, over every edge format the op takes, with
  signed zeros, subnormals, NaN, infinities, extremes and ragged padding. Under the performance contract an op is held
  to a derived bound and a model to its thresholds.
- **Negative controls.** Each gate plants a fault it must catch: a wrong stride, a dropped credit, a channel one
  credit short (which must stall and be detected, never race), a reordered `K`.
- **ttsim, then silicon on one card.** What ttsim refuses gets a divergence entry and a silicon-only gate. Credits,
  multicast and atomics run an isolated silicon gate before an op uses them.
- **Performance claims are predictions first**: the effect and the kill line are written before the build, and the
  result is recorded either way.

---

## 13. Hypotheses register

One entry a hypothesis: the claim, the outcome, what it settled. Killed ones have their retry condition in
[failed-approaches.md](failed-approaches.md), and the runs are in the [performance log](performance-log.md). A new
hypothesis states its contract, its predicted gain on a named model and its kill line before it is built.

- **H1 Operand reuse.** *Products at prefill shapes are bound by operand reads, so reading each operand about once
  lifts them.* **Confirmed for `A`, refuted for `B` pulled.** On `[2048,2048]@[2048,16384]` with an FP32 `B`, 19.2 ->
  25.2-26.0 TFLOPS through Burn with `A` pulled. With `B` pulled too, GDDR reads fell to 272.6 MB and the rate to 15.2
  ([log](performance-log.md#f4b1-b-pulled-too-the-reads-clause-met-and-the-rate-lost-2026-10-29-cards-0-and-1)). At
  the performance contract the kernel alone reaches 118-186 TFLOPS on 104-120 units, against 41-77 with its gathers,
  so reads still bind. The 2-D multicast reads about 10x fewer bytes and ran the same block 1.3-1.55x faster, but
  61.8-67.5 TFLOPS against the default's 70.5-76.9
  ([log](performance-log.md#w2-the-2-d-operand-multicast-probe-2026-11-13-card-0)). Not worth it for attention's
  batched products.
- **H2 `Dst` subblocks and half-sync.** *Bit for bit, predicted at least 1.4x.* **Kept at 1.12x** on average over four
  shapes and five formats (0.96-1.35x), the kernel alone up to 1.46x
  ([log](performance-log.md#f5-dst-subblocks-and-half-sync-2026-10-30-card-0)). Silicon refuses an unpack to `Dst`
  beside running `MVMUL`s, so a chunk's reload stays serial.
- **H3 Exact fidelity.** *Only the phases the operand formats fill give HiFi4's bits.* **Confirmed** for every pair of
  FP32, BF16 and BFP edges, until a product overflows FP32 (`step238`, `step241`). Past that the bits differ, so it is
  a contract (F6).
- **H4 Channels instead of barriers.** *Predicted a 1.7B decode step at 400 GB/s and at most 9.5 ms.* **Killed.**
  Reading the next weights before a unit arrives at its barrier was kept (0.37 / 0.53 ms). Edge credits, idle units'
  lists pumped early, a second prefetched job and a balanced deal gained nothing or lost: a product's slowest unit
  bounds its tail. Measured with 2 KiB entries; H11 changed that structure.
- **H5 Spatial pipelining.** *Overlap `down` with the tail of `gate|up`.* **Killed:** 0.17-0.23 ms slower on the 1.7B,
  because reads added beside the slowest units slow them. Dedicated readers that feed compute units were not tested.
- **H6 Generic ops.** *One description covers products, SFPU kinds and reductions with no pass naming a client.*
  **Holds**, with the same jobs word for word as the builders it replaced and no eager slowdown. What it does not
  describe is a chain handed between units.
- **H7 Whole-tile unpacks work for every packed format.** **Confirmed** (`step239`): 1.51x and 2.3-2.5x at HiFi4 on
  two shapes, the same bits (`1793160473`, `1793167801`). The licence is `TileFormat::whole_tile_unpack`.
- **H8 Credits between units are cheap.** *Predicted at most 1.5 us.* **Missed, but the claim holds:** 1.81 us a
  credited hand-off against 2.66 us for a barrier of the same two units, 2.59 released (`1793200301`).
- **H9 A measured block choice.** *The model's few best contain the winner.* **Refuted as put, kept as measured
  blocks:** winners ranked 25th to over 1,000th, so the candidates come from a list of blocks that won sweeps and a
  climb. 1.02-2.25x the modelled block, 1.47x on average over 50 cases
  ([log](performance-log.md#f4b2-a-block-measured-on-the-card-a-pulled-where-it-gains-2026-10-29-card-1)). Eager
  products keep the modelled block, and nothing is pulled unmeasured. A question costs seconds of build time.
- **H10 Register fusion of a product's consumer.** **Killed on the 1.7B:** with the 48 residual adds and 24
  `silu_mul`s removed outright, the step gains 0.11-0.18 ms, line 0.3. Bound it again for each model family (ADR
  0001).
- **H11 Large-entry weight streams.** *A unit's rate is its bytes in flight, so large entries lift a product.*
  **Confirmed.** The meter inside a decode product showed T0 starving 52-86% of the time, waiting on reads in flight,
  and the ring 1-2%
  ([log](performance-log.md#a-decode-products-pipeline-metered-from-inside-read-bound-by-its-reads-in-flight-2026-11-02-cards-0-and-1)).
  Weights by column, read in 16 KiB pieces: the 1.7B's step 11.00 -> 10.06 ms, one copy, prefill unchanged. A first
  bound with reads alone had said the opposite: bound a product with its kernel.
- **H12 Speculative decode.** *A pass of `k` rows gives the bits of `k` single-row steps, if every op treats rows
  independently.* **Built** (`tt_models::speculative`; Qwen4 and Inkling have drafts,
  [models](../../crates/tt-models/README.md)). The premise is a model's, not general: one with a special path for one
  row, or state that moves with each token, needs an equal form for several rows and a way to roll the state back.
- **H13 A fast-prefill contract** (BF16 activations, HiFi2, packer accumulation). *Predicted 1.3x.* **Killed at 0.94x,
  then 1.27-1.34x** once a packed `A` sat whole in `SrcB`. The gain is the BF16 activations', now part of the
  performance contract.
- **H14 Short-chunk products.** *Predicted 1.5x on products of 2-8 tile rows.* **1.19x on the products, 1.11x on
  prefill** at 64 and 256 tokens, from blocks listed for short chunks (`tensor::SHORT_MEASURED_BLOCKS`). The original
  numbers were wrong: profiled captures timed their blocks with stamps on. Measurements now run unprofiled.
- **H15 Program restores on the card.** *Paged programs copied back by B from GDDR, not by the host.* **Held:** the
  host's restore time a generation 49.1 -> 5.5 ms at 256 tokens. Half of the cost was the cache's own bookkeeping, not
  PCIe: meter the host stage before moving the work.
- **H16 B's hot window.** *Laying B's per-tile path in one instruction cache speeds every model.* **Killed**, twice:
  within noise for the record code, and 1.5-2.1% of a decode step for the whole list loop, at 3 KiB of image.
- **H17 Bank-affine placement at large entries.** **Killed by its bound:** 1.04x (`down`) and 1.06x (`o`), line 1.15.
- **H18 A deal sized to each unit's rate.** **Killed:** a unit's rate follows the load the deal gives it, so rates
  measured under one deal do not hold under another. The plain even deal, prefetching units included, became the
  default: 10.14 -> 9.90 ms on the 1.7B (`TT_EVEN_DEAL=0` off).
- **H19 The L1 that packer accumulation frees.** **Below its line, not built:** deeper `K` chunks run beside both FP32
  output sets already, the reload costs about 7% there, and an accumulating pack over 1.35x a plain one loses.
- **H20 T0's and T2's instruction feed.** **Killed:** the words were the reload's and the packs'. Cutting T2's by 38%
  moved nothing.
- **H21 Retire a job, not a batch.** *The roles' lockstep costs a measurable share.* **At its line, not built:** 2-4%
  of a batch in the spin, about 1% in drains.
- **H22 The reload's switch by configuration bank.** *Removes most of the reload's instruction words under either
  contract.* **Never bounded or built.** Like H19, it would pay in a model only with cheaper reads.
- **H23 T0 rewrites its base address for each `B` tile.** **Clears its line, open:** without the rewrite the kernel's
  ceiling rises 20-24% at `[4,16,4]` and 11% at `[8,4,9]`. The build is a subblock's `B` tiles stepped by the
  unpacker's address counter. It pays in a model only once those blocks' gathers stop binding. Leaving out only the
  rewrite's wait for the unpacker is bit-exact and gains under 1% there ([failed-approaches.md](failed-approaches.md)).
  In a streamed product it gains nothing ([log](performance-log.md#what-bounds-a-streamed-product-its-sender-and-its-chunks-not-its-base-rewrites-2026-12-26-card-0)).

**F27** in code and documents is the probe of bank-local reads (D3). **F1's decode prediction**, that BFP4 weights
make a batch-1 product 1.5x faster in proportion to their bytes, was refuted (1.09x): the *entries* paced the unit,
not the bytes. By-column storage changed that (1.55x).

### Other labels in the code

Comments and gates also carry the labels of the work that added them:

| Label | Meaning |
|---|---|
| F1a-F1d, F2, F3 | the format descriptor and one product builder; channels; `TileOp` and its passes |
| F4a, F4b, F5, F6 (with a dot and a number) | overlap at barriers; operand reuse and measured blocks; `Dst` subblocks; fusion and pipelining bounds |
| C1 | weights stored by column |
| W1, W2, W3 | the performance contract; prefill products; batched decode |
| G0, G1, G2 | the capture's op graph; a product's reads as the bound; families of small ops and the element-wise fusers |
| K0-K3 | the kernel's ceiling and what binds it (H19-H23) |
| R1 | reads shared over the pages of a grouped product (`Session::matmul_grouped`) or a view read where it lies |

---

## 14. Bibliography

**Models of computation**
- G. Kahn, "The semantics of a simple language for parallel programming", IFIP 1974; summary and proofs (Faustini
  1982, Stark 1995): https://en.wikipedia.org/wiki/Kahn_process_networks,
  https://ptolemy.berkeley.edu/books/Systems/chapters/ProcessNetworksandRendezvous.pdf
- T. Parks, bounded scheduling of process networks: https://ptolemy.berkeley.edu/papers/parksThesis
- E. A. Lee, D. G. Messerschmitt, "Static scheduling of synchronous data flow programs", IEEE TC 1987:
  https://ptolemy.berkeley.edu/publications/papers/87/staticscheduling
- G. Bilsen et al., "Cyclo-static dataflow", IEEE TSP 1996
- S. Stuijk, M. Geilen, T. Basten, buffer sizing for SDF and CSDF:
  https://www.es.ele.tue.nl/sdf3/publications/tc_csdf_buffersizing.php

**Algorithm and schedule**
- Halide: https://people.csail.mit.edu/jrk/halide12/halide12.pdf
- MLIR Linalg: https://mlir.llvm.org/docs/Rationale/RationaleLinalgDialect/,
  https://mlir.llvm.org/docs/Dialects/Linalg/
- Ansor: https://arxiv.org/abs/2006.06762
- MetaSchedule: https://arxiv.org/abs/2205.13603
- TensorIR: https://arxiv.org/abs/2207.04296
- Exo (PLDI 2022)
- Triton: https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf

**Spatial compilers and machines**
- Spatial and Plasticine: https://dawn.cs.stanford.edu/publications/spatial
- SambaNova SN40L: https://arxiv.org/html/2405.07518v2
- Cerebras execution modes:
  https://training-api.cerebras.ai/en/1.8.0/wsc/cerebras-basics/cerebras-execution-modes.html
- Graphcore glossary: https://docs.graphcore.ai/projects/graphcore-glossary/
- Groq TSP (ISCA 2020, 2022)
- MLIR-AIE objectFIFO: https://github.com/Xilinx/mlir-aie/blob/main/programming_guide/section-2/section-2a/README.md

**Kernels**
- BLIS: https://www.cs.utexas.edu/~flame/pubs/sc13.pdf, https://www.cs.utexas.edu/~flame/pubs/TOMS-BLIS-Analytical.pdf
- Stream-K: https://arxiv.org/abs/2301.03598
- FlashAttention: https://arxiv.org/abs/2205.14135
- CUTLASS epilogue visitor tree: https://research.colfax-intl.com/epilogue_visitor_tree/
- ReproBLAS: https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-121.html
- A learned TPU cost model: https://arxiv.org/abs/2008.01040
- XLA's cost model: https://openxla.org/xla/lhs_cost_model

**Tenstorrent** (references only, never dependencies; how the stack compares:
[tt-metal-comparison.md](tt-metal-comparison.md))
- Buda netlist: https://github.com/tenstorrent/tt-budabackend/blob/main/docs/public/netlist.md
- Buda ops and buffering: https://github.com/tenstorrent/tt-buda/blob/main/docs/public/backend/op.rst
- PyBuda's compile loop: https://github.com/tenstorrent/tt-buda/blob/main/pybuda/pybuda/compile.py
- PyBuda data formats: https://docs.tenstorrent.com/docs-test/pybuda/latest/dataformats.html
- METALIUM_GUIDE: https://github.com/tenstorrent/tt-metal/blob/main/METALIUM_GUIDE.md
- Matrix engine: https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/matrix_engine/matrix_engine.md
- LLM report (matmul program configs): https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/LLMs/llms.md
- Saturating DRAM bandwidth:
  https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/Saturating_DRAM_bandwidth/Saturating_DRAM_bandwidth.md
- `reconfig_data_format`:
  https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/data_formats/reconfig_data_format.md
- Accuracy tips:
  https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/op_kernel_dev/accuracy_tips/accuracy_tips.md
- D2M ops, region ops and pipeline: https://github.com/tenstorrent/tt-mlir, `include/ttmlir/Dialect/D2M/IR/D2MOps.td`,
  `D2MGenericRegionOps.td`, `lib/Dialect/D2M/Pipelines/D2MPipelines.cpp`
- TTNN optimizer spec: https://github.com/tenstorrent/tt-mlir/blob/main/docs/src/specs/ttnn-optimizer.md
- TT-Lang specification: https://github.com/tenstorrent/tt-lang/blob/main/docs/sphinx/specs/TTLangSpecification.md
- In the tt-metal tree: weight prefetchers and global circular buffers
  (`tt_metal/impl/buffers/prefetcher_matmul_design.md`); the DRAM-sharded decode matmul
  (`ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp`,
  commit `f2c0b2623fe`); GEMM peaks on P150 (`tech_reports/GEMM_FLOPS/GEMM_FLOPS.md`); Qwen3.5 on Blackhole
  (`models/demos/blackhole/qwen36`)

**LLM inference systems**
- Hazy Research, low-latency megakernel: https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
- Hazy Research, throughput megakernel (dynamic work queue):
  https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main
- Mirage Persistent Kernel: https://arxiv.org/html/2512.22219v1
- Cohere, megakernels: https://cohere.com/blog/megakernels
- PyTorch gpt-fast (bandwidth use at batch 1): https://pytorch.org/blog/accelerating-generative-ai-2/
- Thinking Machines, "Defeating Nondeterminism in LLM Inference":
  https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- SGLang, deterministic inference: https://lmsys.org/blog/2025-09-22-sglang-deterministic/
- vLLM, Qwen3-Next: https://vllm.ai/blog/2025-09-11-qwen3-next
- FlashInfer's fused Gated DeltaNet step: https://docs.flashinfer.ai/generated/flashinfer.gdn_fused_decode_step.html
