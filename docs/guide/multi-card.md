# Two cards

How this stack computes on two Blackhole cards joined by Ethernet: which way to split the work, how a model opts in,
what the link layer guarantees, and the rules that keep both cards from hanging or reading wrong bits. Every model
here is served on one card or **two**. [Mesh groups](#mesh-groups-a-device-a-card), the [ring](#two-cards-or-a-ring)
below them, the [layer pipeline](#layer-pipeline), `Topology::Cards` and the all-reduce take more.

Tensor parallelism is the long-term direction for models past one card: do not delete its code, even where a pipeline
serves a model better.

## Which split

| Split | Burn sees | Each card holds | Use it when | Cost |
|---|---|---|---|---|
| **Tensor parallel** (`Topology::TensorParallel`) | one device | half of each weight the model deals, a copy of the rest | one request must be faster than one card's bandwidth, or the weights do not fit one card | exchanges inside every layer; undealt ops run twice |
| **Two shards** (a mesh group) | two devices in lockstep | half of every layer, written as such by the model | a dense model that writes its own shard (Muse Glimmer) | two exchanges a layer; the model owns the split |
| **Layer pipeline** (a mesh group) | a device a stage | a run of the layers, whole | long prompts, and two users at once | one request decodes at one card's bandwidth |
| **Data parallel** (a mesh group, or a device a card) | one device a replica | the whole model | training | one gradient exchange a step |
| **Mesh of cards** (`Topology::Cards`) | one device | everything on chip 0 | tests of a distributed matmul; not a way to go faster | one tile a card, the cards in turn |

- A pipeline overlaps a prompt's chunks: while card 1 runs a chunk's later layers, card 0 runs the next chunk's
  earlier ones. A prompt of one chunk gains nothing, and a decode step is the two halves in turn.
- Tensor parallelism halves the bytes of the dealt weights only. Small ops are replicated, so a small model gains
  little: SmolLM2-1.7B's traced batch-1 decode is about 4% faster on two cards than on one (performance contract).
- Current figures for each: [performance scoreboard](../learnings/performance-scoreboard.md).

`tt-serve` picks a model's split by default ([tt-serve](../../crates/tt-serve/README.md)):

| `--layout` | Meaning | Served so |
|---|---|---|
| `0` | one card | the default of SmolLM2 and Qwen3.5; Inkling with `--experts bfp4` |
| `tp:0,1` | two cards computing as one | Muse Glimmer (its only form, as two shards); Inkling with BFP8 experts (its default format, so give it this) |
| `pipeline:0,1` | a layer pipeline | Qwen4 (its only form, over two to four cards) |

`--layout` takes a `LayoutSpec` ([mesh groups](#mesh-groups-a-device-a-card)): any cards, in the order they are to
have. What a model is served in is one row of `Model::layouts` (`crates/tt-serve/src/models.rs`): its shards, its
stages and what its weights take. Any other layout, and one whose weights leave a card no room for a cache, is
refused before a card is opened, with the model's default named. More than two cards have run on the simulator only:
no such host has served a model.

## Tensor parallelism

`TT_TOPOLOGY=tp:0,1`, or `Topology::TensorParallel { cards: [0, 1] }` in `TtConfig`, attaches one Burn device whose
engine is `burn_tt::tp::TpEngine` over a `tt_kernels::mesh::Mesh`. It always uses every tile of both cards; a tile
count is refused.

### What a buffer is

A buffer is **replicated** (the same bits on both cards) unless the model places it or an op produced it split. Every
op runs on both cards: the same ops on the same bits make the same bits. Split forms:

- a weight dealt by columns (`N`), each segment of a fused matrix (`q|k|v`, `gate|up`) on its own;
- a weight dealt by rows (`K`), for the projections that end a block (`o`, `down`);
- expert matrices dealt by expert;
- a KV cache or recurrent state placed by heads;
- results not yet joined: columns a card, rows a card (attention by head), or a sum of two halves.

A split result is joined only when an op reads it whole. Element-wise ops on operands split alike stay split. An op with
no form for a split operand is **refused by name**.

### How a model opts in

All are in `burn_tt::tp`, do nothing on one card or another backend, and take plain matrices (no views).

| Call | Deals |
|---|---|
| `place_split(weight, dim, segments)` | columns (`dim` 1) or rows (`dim` 0), in whole tile columns |
| `place_split_units(weight, dim, &[(width, unit)])` | the same in units of `unit` (a multiple of 32), such as whole heads |
| `place_experts(weight, dim, experts)` | an even number of experts laid out `[E0..h, Z, Eh..2h, Z]`, each block whole tiles; `Z` is a zero block |
| `place_heads(tensor, unit)` | a cache or state by heads |
| `cards_of(tensor)` | 2 on a tensor-parallel device, else 1 |

Place weights after fusing the projections and **before** a precision plan stores them: a matrix already stored for the
products is laid by column, and dealing it is refused. The plan then stores each card's part.

Worked examples:

- **Dense, Llama family:** `Llama::place_split` (`crates/tt-models/src/llama.rs`), called by the loader. `q`, `k`, `v`
  are dealt by heads (`q` in whole groups of a key/value head's query heads), `gate|up` by columns, `o` and `down` by
  rows, an untied head by vocabulary. The embedding stays whole; the engine deals a tied head itself.
- **Mixture of experts:** `Inkling::place_experts` with `InklingConfig::expert_halves`. Card 0 holds experts 0-63 and
  card 1 64-127; a routed id the other card holds reads this card's zero block. Everything else is replicated and the
  cache is whole (`FixedCache::zeros_whole_in`), because attention with a bias and sinks has no form by head.

### The layout and its exchanges

The layout is Megatron's, and the only one:

- `q|k|v` and `gate|up` are column-parallel. Each card computes its columns of the product, one product a projection.
- Attention runs by head on each card's heads and cache, with no exchange. So do RoPE and the cache's writes.
- `o` and `down` are row-parallel. Each card's `A` is already the half it needs. The two F32 partials cross, and both
  cards add them (card 0's first) inside the residual add, rounding once.

That is **two exchanges a layer** plus one for the greedy pick, where each card offers its best token of its half of the
vocabulary. Sampling joins the logits first. Partials of up to 16 rows cross as dense rows, 17 to 32 as whole tiles.

Dealt experts work differently for large chunks: a grouped product runs each card's own experts, and one exchange sums
the results (`Engine::sum_cards`, whole F32 tiles). It has no 32-row limit.

### Knobs

| Variable | Default | Effect |
|---|---|---|
| `TT_TOPOLOGY` | unset | `0`, `0,1` (a mesh of cards) or `tp:0,1` |
| `TT_ROW_PARALLEL` | `chain` | `halves`: one card sums `o` and `down` in the two-card order. It is the oracle of the two-card run, slower on one card |
| `TT_TP_RESERVE_TILES` | 1,024 | tiles the exchange reserve grows by, per card and element type |
| `TT_TP_EXCHANGES` | `all` | `none` skips the data of every exchange but the pick's: a meter, with **wrong results** |

`TT_TP_LAYOUT`, `TT_TP_GATHER`, `TT_TP_PARTIALS`, `TT_TP_DENSE` and `TT_TP_SUM` are retired and refused by name.
`TT_PROFILE=<dir>` writes one profile a card (`<dir>/chip0`, `<dir>/chip1`); the raw `.json` form is refused.

## Mesh groups: a device a card

`burn_tt::mesh_group::attach_kmd(&devices, tiles, GroupConfig::default())` attaches two or more `TtDevice`s whose
sessions share a `Mesh`: a pair, or a closed ring with each device a neighbour of the one named before it. Ops run on
their own card as on a card alone. In addition:

- `all_gather`: every part to every card named, those being each a neighbour of the one before; the group may be some of
  the mesh's cards;
- `send_into`: from cards to their neighbours, one way, into existing F32 buffers, finished when it returns. Sends
  between different pairs of cards are one exchange;
- `GroupTrace`: the work of all the mesh's cards or of some, with their exchanges, one trace a card, replayed together;
  `GroupStateTraces` keeps several over one state (KV caches). While one is captured, only its own cards may exchange;
- `run_slot`: a trace of each card alone, or of some of the cards, replayed at the same time;
- `run_groups`: several `GroupTrace`s replayed at the same time, each of cards of its own: stages of several shards;
- `Ethernet`: the transport for `burn_tt::distributed`, over any such group.

`burn_tt::mesh_pair` is the same for two cards, its arguments and results as arrays (`exchange`, `exchange_many`,
`PairTrace`).

**Threads.** Each card has a server thread of its own, so stages load and build at once. What several cards take part in
(every method of `GroupOps`) runs on the first card's thread, which holds each other card between two of that card's
jobs: an exchange needs every part enqueued before any card waits. A new method there goes through `MeshCard::all`; what
another card's thread may ask of the mesh is recorded when the cards are given back (`TurnState`), since it cannot wait
for its own job. On ttsim, which is one process-wide simulator, one thread serves them all.

**Layouts.** `burn_tt::LayoutSpec` names the cards of a model and how it is dealt over them: `tp` shards by `pp` stages
by `replicas`. It parses `0`, `tp:0,1`, `pipeline:0,1` (or `pp:0,1`) and `cards=0,1,2,3;tp=2;pp=2`, and refuses by name
what its cards do not make. Every other stage numbers its shards backwards, so that on a ring each shard's next stage is
its neighbour: two shards by two stages are cards 0 and 1, then 3 and 2. More than two stages of several shards, or
three shards or more by several stages, have hops that are not between neighbours, and are refused.

### Shards and stages

`tt_models::parallel` has what a model dealt over cards needs, whichever model it is:

- **`Link`**: every shard gets every shard's part of a sum or a row, in shard order. `RingLink` is the cards' Ethernet,
  for any number of shards that are each a neighbour of the one before; `SameDevice` and `Echo` run the same code on one
  device, for tests and for timing one shard's work.
- **`ShardSpec`** gives a shard its equal share of a width; **`StageSpec`** a stage its layers and whether the
  embedding and the head are there. **`partition_layers`** cuts layers into stages so that the slowest is as fast as can
  be, from what each layer and each end takes.
- **`StateTraces`**: traces over one cache, on one card or on each shard's.

`ShardedGlimmer` (`crates/tt-models/src/glimmer/`) is a model written this way: one shard a device, a `Link` for each
sum of parts. It suits a model whose split the engine has no forms for.

## Layer pipeline

`tt_models::pipeline` runs a decoder as stages, each a run of layers with the cache of those layers alone.

- **A model** implements `StagedDecoder` (`chunk_from`, `step_from`, and the guessing methods if it drafts tokens).
  `Qwen4::stage_for_inference` loads one card's layers; no weight is held twice.
- **`Schedule`** turns stages and their cards, any number of each, into slots of at most one stage a card. It knows
  nothing of the model and allows a model that visits its layers several times. `Schedule::check` refuses a visit before
  its input, before the previous chunk's visit of the same stage (whose cache it reads), or whose input was overwritten.
- **`TracedPipeline`** captures the traces and runs the slots: a stage a card, each card a neighbour of the one before;
  one stage is the whole model on one card. Every stage's hop to the next is in one eager `send_into` between two slots,
  all cards idle, straight into the next stage's captured input; it is in no trace. A prompt of `n` chunks over `s`
  stages takes `n + s - 1` slots.
- **Stages of shards.** A model whose stages are each dealt over several cards implements `ShardedDecoder`: the same
  passes, with what they take and leave by shard, and a cache a shard. Every shard leaves the whole streams, equal bit
  for bit, and shard `r` hands them to shard `r` of the next stage; the first shard's logits are read. A
  `StagedDecoder` is a stage of one shard. The cards are given a stage's shards after another's, in the order
  `LayoutSpec::stage_cards` has them. No model is served so: `step479_many_stages` holds a small decoder in two and four
  shards, and in two stages of two, to one card's bits on four simulated chips.
- **What a slot loses** is the difference between its stages plus the hop: `slot_times` reports both. Balance the cut by
  time, not by layer count.
- **Host work for a chunk** (Qwen4's n-gram rows) is made on a second thread during the slot before it. Made between
  slots, it would idle every card.

**Several conversations.** One conversation leaves all cards but one idle through a decode step.
`TracedPipeline::with_slots` gives each slot its own cache and traces over shared weights, and `step_slots` runs as many
slots at once as there are stages, one in each. A slot's token therefore comes every `s`-th call. Prompts are read in
the slot's own cache (`prefill_slot`). Each step is captured for every slot in turn, and all steps before any slot's
chunks, so that going from one slot to another restores no programs. Each slot costs a whole cache and its traces'
working memory: two slots of 131,072 positions fit for Qwen4 on two cards, since a card's traces [share that
memory](traced-execution.md#working-gddr).

## Data-parallel training

`tt_mnist::dp` is the worked example ([tt-mnist](../../crates/tt-mnist/README.md)); the reusable parts are in `burn-tt`.

- `burn_tt::distributed::all_reduce_with(transport, parts, op)` leaves the same result on every card. `Sum` folds the
  parts left to right in rank order with this backend's own add, on each card. `Mean` is that sum times `fl(1/n)`.
- A `Transport` only moves bytes: `HostStaged` through the host or `mesh_group::Ethernet`, each for any number of
  cards. Both give the same bits.
- `all_reduce_many_with` moves a step's gradients in one exchange. Prefer it: each exchange has a fixed cost.
- `burn_tt::resident::ResidentSet` keeps a dataset on the card, so a traced step's input is row indices.

Rules for a training loop:

- Fork replicas with `tt_mnist::dp::replicate`. It first initialises Burn's lazy parameters; without that each replica
  draws its own weights.
- Read a parameter that a trace updates in place with `TtTensor::download_device`. `into_data` returns the initial host
  copy.
- F32 gradients only; other types are refused.
- Burn's `DistributedBackend` is behind the feature `distributed`. That feature makes every autodiff backend in the
  build implement it, which burn-flex does not, so this workspace calls `all_reduce_with` itself.

## Numerics: what is bit for bit

| Case | Holds to |
|---|---|
| An exchange, a hop, a column-split product, `Topology::Cards` | one card, bit for bit (copies; each output's `K` sum stays on one unit in one-card order) |
| Tensor parallel with `o` and `down` by rows, or dealt experts | one card run with `TT_ROW_PARALLEL=halves`, bit for bit on `TtBackend`; **not** one card's default order |
| The same under `burn_tt::Tt` | the model's agreement thresholds: burn-fusion may run a sigmoid natively or composed depending on the ops around it, which changes bits |
| Pipeline against one card | bit for bit where one card can hold the layers; overlapped chunks equal chunks one at a time |
| Data parallel | the same fold on the host for normal values, bit for bit; within a derived bound of one card's step on the whole batch |

- With two ranks the fold's order does not matter; from three it does, and it is part of the contract.
- The cards' add flushes subnormals to zero and gives `0x7fc00000` for `inf + -inf`.
- Every split is deterministic from run to run. State the numeric contract and the split with any number
  ([ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md),
  [ADR 0008](../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)).

## The Ethernet layer

### Pieces

| Layer | Where | Role |
|---|---|---|
| E1 firmware | `crates/tt-firmware/src/bin/eth_e1.rs` | moves data on RISC-V E1 of an Ethernet tile |
| Protocol | `tt_isa::eth::mover` | mailbox, queue mode, ring mode, error codes |
| Link | `tt_kernels::link` | discovers cabled tiles (`discover`), starts and parks movers, loads lists |
| Mesh | `tt_kernels::mesh::Mesh` | a session a card and a link each way between neighbours; exchanges, traces, failure handling |

E1 pulls data over the NoC into its L1, sends it by TT-link (at most 128 KiB a transfer), and the receiving E1 writes it
out and acknowledges. Our cards have two links. Card 0 sends on the first and card 1 on the second, so each E1 only
sends or only receives.

**A link has four transfers under way at once** (`queue::WINDOW`, `mesh::transfers::LINK_WINDOW`): E1's two buffers are four slots,
and a transfer is read while others are on the wire or being written.

- A sender's slot is free once its transfer has landed; a receiver's once it is written out. The acknowledgement carries
  both counts.
- E1 never waits for one transfer while another could go on. The NIU takes a request of 16 KiB only as fast as it moves
  the data, so E1 issues what it takes and returns to the queue.
- `mesh::transfers::deal` takes an exchange's transfers from the GDDR channels in turn. In address order, transfers under way
  together would all be one channel's. Card 1 begins half the channels on, because its reads share the memory with card
  0's writes.
- Four slots of 64 KiB. Smaller ones lengthen the list, and a list past the descriptor region is streamed by the host,
  which cost Muse Glimmer's drafting round 4.5 ms when it happened.
- The host sets the number the first transfer follows (`mover::SENT`, `mover::RECEIVED`, both counts acknowledged);
  slots follow from the number. The doorbell, `LIMIT` and `ISSUED` count transfers from 0.

**Every session numbers its transfers from a random start** (`Mover::start_seq`), and an end takes only what is next in
sequence. So a record or acknowledgement an earlier session left on the wire, or one from an end that lost step, is
stopped and never taken for data.

- A receiver takes the next transfer's record. Its place empty, half written, or still holding the record a lap before
  is idle.
- A sender takes counts that only rise, never pass what it sent, and never have more written out than landed.
- Anything else is an anomaly (`RECORD_SEQ`, `ACK_SEQ`): E1 writes `ANOMALY_ABORT` into the abort word of its card's
  unit that faces the neighbour (unit 0 on a pair), which ends that unit's exchange waits at once, and stops.
  `Mesh::sync` names it (`MeshError::Anomaly`).
- Host-posted sends and a queue without a window follow the same rules on `mover::INBOX` and `mover::ACK`, their numbers
  skipping 0. Ring mode checks a record's page only.

### Two cards, or a ring

`Mesh::new` joins two cards. `Mesh::new_ring` joins the cards of a `RingTopology`: a pair, or three or more in a closed
ring, each a neighbour of the one named after it.

- **Two links between neighbours**, one each way. `RingTopology::discover` reads them from the cards and refuses a ring
  that lacks one (`MeshError::Topology`), naming every such hop, and the order that would work if there is one.
- **A tile a neighbour.** The words an exchange counts on are fixed ones, so a card's second neighbour's are on its
  unit 1: a card between two others needs two tiles.
- `Mesh::move_into` copies tensors from any cards to their neighbours in one op a card. A card two hops away is
  refused: nothing routes past a neighbour.
- `Mesh::all_gather(group, parts)` gives every card of the group every part. Parts travel both ways at once, so a whole
  ring of `n` takes `n / 2` exchanges and a line of `n` (part of a ring, or a pair) `n - 1`.
- An all-reduce is that gather and a sum in the group's order on each card, as `burn_tt::distributed` does it.

This has run on ttsim's four chips and, with two cards, on cards. No larger ring of cards has been run.

### An exchange

`Mesh::exchange` and its forms (`_into`, `_many`, `_many_into`) enqueue one op on unit 0 of each card of a pair:

1. `CREDIT` the doorbell word `BELL`. The op follows the producer's barrier, so the data is in GDDR. E1 reads the word
   over the NoC and starts sending.
2. `WAIT_CREDIT` on the word `ARRIVED`, to which the other card's E1 adds one after each transfer's data has landed.
3. `CREDIT` that word back down, so that every exchange and every replay counts from its own start.

The host loads the transfer lists and moves no tensor data. In a trace the lists are loaded once. A list larger than
E1's 64 KiB descriptor region is streamed: the host refills a ring in that region while both cards run.

**Cost.** Traced, about 4 us for 4 KiB of tiles and 9 us for 64 KiB; a large exchange runs at 33 GB/s each way, where
the wire does 48-51. One exchange of many tensors beats many exchanges. A piece of a vectored transfer costs about 430
ns, so scattered rows are packed before they are sent.

**Ring mode** (`tt_isa::eth::mover::ring`, `Mover::load_ring`, `channel::Ring::eth`) pipelines pages through slots in
E1's L1. It is tested, but the NoC at either end holds it to about 20 GB/s, so `Mesh` uses queue mode and nothing else
uses the ring.

### Rules that must hold

- **E1 only, on NoC #1 only.** Base firmware runs on E0 and uses NoC #0 all the time. An E1 on NoC #0 had requests that
  never completed, lost atomic additions, and once took a link's base firmware down. `Mover::start_on` refuses NoC #0
  on silicon.
- **GDDR through each channel's NoC #1 port** for everything E1 reads or writes.
- **Never write, from the host, a word that an E1 or a mover may be adding to.** The write can land on top of an
  addition and the chain stops one short.
- **Park an E1 with `park_quiesced`**, never by a bare reset: a request in flight stays counted in the NIU, and the next
  image inherits it.
- **Read the TX queue's `CMD` before every `STATUS` read** (Blackhole erratum BH-55), and bound every wait.
- **Both cards make the same exchanges in the same order.** Each half waits for the other card.
- **A card's own barriers do not order what crosses the link.** A landing buffer is written by the other card, possibly
  while this card still runs the ops before its half; a sent buffer is read by E1 after this card's op has passed.
  So a landing buffer takes fresh slots or an earlier landing buffer's, never slots another tensor of this card used,
  and a landing or sent buffer freed after exchange `f` is reused from exchange `f + 2`. `Session::landing` and
  `TpEngine`'s reserve implement this. Breaking it gives wrong bits that depend on timing. A card with two neighbours
  counts each one's exchanges apart, and a part it passed on is the first neighbour's to write again only once the
  second has it.
- **The mesh holds what an eager exchange moves** until the lane's sender is idle (`Mesh::settle`, or the next exchange
  on the lane): a caller may drop it at once, but may not write to a sent tensor before that. In a capture the trace
  holds it.
- **The exchange op is a dependency on every unit.** The trace's barrier pruning keeps the barriers around it
  (`tt_kernels::barriers`, credit words `BELL` and `ARRIVED`): the bell must follow all writers, and readers must
  follow the arrival.
- **Do not sync one card before the other has issued**, or the first waits out its deadline. `Session::defer_sync` holds
  a sync back.
- **A trace starts and ends with both cards idle**, and keeps its landing buffers until it is released.

More detail and the measurements behind them: [silicon operating notes](../learnings/silicon-operating-notes.md). How
tt-metal does it: [tt-metal Ethernet review](../learnings/tt-metal-ethernet-review.md).

## Bring-up, resets and failures

**Reset both cards in one call:** `cargo xtask card-reset` under `tt-lock.sh all`. A card reset alone leaves the two
ends of a link disagreeing about TT-link sequence numbers, and one end then drops everything the other sends as a
duplicate. The command checks all four ends and resets again if one is out of step.

| Symptom | Meaning | Do |
|---|---|---|
| `no ring: cards A and B have N of the 2 links ...` | a cable is missing or down, or the cards are named out of order | name them in the order given, if one is; else check the cable, then `card-reset` |
| `N of 2 links ... up after 10 s` | base firmware reports a link down | `card-reset` |
| `MeshError::LinkProof` when a mesh opens | a payload or its acknowledgement did not cross within 250 ms; the message names the link and direction | `card-reset` |
| `the E1 mover gave up with code N (NAME)` | a bounded wait in E1 ended: `NOC`, `NOC_CMD` (a request not completed or not taken), `LINK` (TX queue busy), `NOC_INHERITED` (left by an earlier image) | `card-reset` before any other Ethernet use |
| `MeshError::Anomaly`, then `Stopped` | an E1 stopped on a record or acknowledgement out of sequence; the message has the end, the number expected and the one that came | open a new mesh; if it comes again, `card-reset` |
| a time-out whose wait names `credit 7` (`ARRIVED`) | the other card's data did not arrive | read the `Mesh::diagnose` text printed with it: each card's counts and the four ends |
| `MeshError::Stream`, then `Stopped` | the host stopped refilling a streamed list for 10 s; both cards' waits were cancelled | open a new mesh; every later use of this one is refused |
| `tensor parallelism: ... not by <op>` | the op has no form for that split | add one, or leave the buffer replicated |

`tt-serve` ends when its mesh has stopped, so that a supervisor can restart it. A run killed while it builds traces can
wedge both cards' uploads until a reset.

## Limits

- An `ACK_SEQ` stops a sender, and its E1 cannot abort the other card: that card's exchange waits out its deadline before
  it is named. An abort written while no exchange waits is cleared by the unit's next paired packet; the next exchange is
  then named from the stopped E1, after its deadline too.
- Column- and row-split weights take at most **32 rows** of `A`, so a dense tensor-parallel model prefills in chunks of
  32. Grouped products over dealt experts do not have this limit.
- A cache placed by heads can be read only by RoPE, its row writes and attention: no download, slice, block write
  (batched generation) or repack (long-context attention).
- Attention with a position bias or sinks has no form by head, so Inkling's cache is whole on each card. Of the other
  families only the Llama family deals its dense layers: Qwen3.5 on `tp:` runs replicated and gains nothing.
- Dense-row output and the fused grouped mixture-of-experts op are refused over dealt experts.
- `tt-serve` keeps no finished conversations on a tensor-parallel device.
- `Topology::Cards` computes on tile (3, 4) and relays through (4, 4) of each card, one card after the other.
- Weights stay in GDDR on any number of cards. SmolLM2-1.7B's weights would need about 63 cards' L1 in F32 (110 MB of
  data area a card), 32 in BF16 and 9 in BFP4, and a slice small enough to fit beside the kernels saves under 0.1 ms.

## Testing

**Simulator.** The dual- and four-chip builds of ttsim (`cargo xtask fetch-ttsim`; `TT_TTSIM_LIB_X2`,
`TT_TTSIM_LIB_X4` override their paths) run every mechanism gate. ttsim does not model base firmware, resets, sequence
numbers or the Ethernet tiles' NIU counters ([divergence log](../learnings/ttsim-divergence.md)), so bring-up faults
are forged there and proved on cards.

**Helpers** in `tt_tests::burn_device`: `with_mesh_group` (two cards or four), `with_mesh_pair`, `with_devices` (one
device a chip), `with_mesh_device` (`Topology::Cards`). On silicon a test of several cards opens the first ones, or
those `TT_SILICON_CARDS` names (`2,3`), whatever `--device` says; a test of one opens `--device`'s.

**Cards.** Take both cards' lock; under one card's lock the runner refuses a test that opens two.

```bash
cargo test -p tt-tests --test step291_mesh_gather --test step292_tp_engine
/mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter silicon_tp_decode
```

Use `--device 0`: `--device all` runs the same two-card test once a card.

| Subject | Gates in `crates/tt-tests/tests` |
|---|---|
| E1 queue, ring, pushes from a Tensix | `step290_eth_queue`, `step298_eth_ring`, `step297_eth_push`; `silicon_probe_eth_hang` (stress) |
| Bring-up proof | `step396_link_bringup`, `silicon_link_bringup` |
| Exchanges, traces, streamed lists | `step291_mesh_gather`, `silicon_tp_gather`, `silicon_mesh_stream` |
| A ring of four | `step477_ring_mesh`, `step478_mesh_group` (simulator); `tt-dummy`'s `group` (a thread a card) |
| Tensor-parallel engine | `step292_tp_engine`, `step299_column_views`, `silicon_tp_decode` |
| Dealt experts | `step302_tp_experts`, `silicon_tp_inkling`, `silicon_tp_qwen4` |
| Pipeline | `step388_layer_pipeline`, `step479_many_stages` (four chips, simulator), `silicon_pipeline_qwen4` |
| All-reduce and data-parallel training | `step293_dp_all_reduce`, `step294_dp_mnist`, `step295_dp_traced`, `step296_dp_ethernet`, `step300_resident_batch` |
| `Topology::Cards` | `step13_ethernet`, `step65_burn_mesh_and_argmax`, `step88_mesh_module_reference`, `step147_mesh_trace`, `step12_mnist` (sharded) |
| Costs | `silicon_bench_eth_hop`, `silicon_bench_eth_ring`, `silicon_bench_mesh_exchange` |

**Changing it.** A new split form needs: the form in `TpEngine`, a `step292` test that is bit for bit one card's op, a
negative control (the `burn_tt::tp::probe_*` switches shift a part, reuse a landing buffer at once, or park a receiver),
and a refusal by name for the shapes it does not take. A new user of exchanges also needs a replay with one card held
back, as `silicon_tp_gather::a_traced_chain_with_a_card_behind_replays` does: a broken ordering or reuse rule can pass
while the cards keep pace. `silicon_tp_gather::exchanges_are_read_as_they_land` checks that E1 waits for its reads; the
simulator's NoC answers at once and cannot show a missing wait.
