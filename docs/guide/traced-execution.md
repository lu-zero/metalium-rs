# Traced execution

A **trace** is a stretch of device work captured once and stored in the card's GDDR. Replaying it costs the host one
`CALL` list a unit (more for a trace stored in pieces): no Burn op is routed, no job is planned, no list is built. All
model inference and `tt-mnist` training run this way by default.

This guide covers capture and replay, the Burn-level types, what a trace holds, what refuses to be traced, what a
build costs and what it keeps on disk. Related:

- [streaming dataflow](../learnings/streaming-dataflow-architecture.md): the packets a trace is made of and their
  rules;
- [L1 residency](l1-residency.md): the plan pass, and tensors kept in L1 between a trace's ops;
- [multi-card](multi-card.md): traces across two cards;
- [profiling](../learnings/profiling.md): where a replay's time goes.

## Which type to use

| You have | Use | Where |
|---|---|---|
| One F32 input, one F32 output | `burn_tt::Trace` | `crates/burn-tt/src/trace.rs` |
| Any inputs and outputs, one function | `burn_tt::TracedInference` | `crates/burn-tt/src/trace/inference.rs` |
| Several functions over one state (a decoder's prefill chunks and steps over a cache) | `burn_tt::SharedStateTraces<K>` | `crates/burn-tt/src/trace/shared_state.rs` |
| A decoder with fixed shapes | `tt_models::generate::TracedGenerator` | `crates/tt-models/src/generate/traced.rs` |
| A training step | `burn_tt::TracedTrainingStep` | `crates/burn-tt/src/trace/training.rs` |
| Part of a training step (backward here, update after an all-reduce) | `TracedInference::capture_training` | `crates/burn-tt/src/trace/inference.rs` |
| Several cards, a layer pipeline | `burn_tt::mesh_group::{GroupTrace, GroupStateTraces}`, `tt_models::pipeline` | `crates/burn-tt/src/mesh_group/{trace,state_traces}.rs` |
| No Burn | `Session::begin_trace`, `end_trace`, `replay` | `crates/tt-kernels/src/{session/capture,session/replay,trace}.rs` |

### Inference

```rust
let (traced, first) = TracedInference::capture(&[&tokens, &positions], || vec![model.forward(..)])?;
let outputs = traced.run(vec![InputPayload::Bits(next_tokens), InputPayload::Bits(next_positions)])?;
```

- **The capture is the first run:** the closure's ops execute on the card while they are recorded, and `capture`
  returns their outputs.
- **Inputs** are storable tensors (F32, BF16, I32, Bool) in plain storage (not packed BF16 or BFP), on one device,
  each owning its buffer (not a transposed or row view). A replay overwrites those buffers.
- **Outputs** come back as host values (`OutputPayload`): BF16 widened exactly to F32, I32 and Bool as bits.
  `run_outputs(inputs, which)` downloads only some. `output_tensor(i)` is a view on the card of the last replay's
  output: read it before the next replay, and never write it.
- **State:** `capture_with_state` takes `(new, state)` pairs. A `copy_into` of each `new` over its `state` is recorded
  before the capture ends, so the next replay reads what this one wrote.
- **A weight** the closure reads is read where it lies. `burn_tt::overwrite(held, with)` puts another's bits in its buffer
  (same shape, dtype and storage): every later replay reads them.
- The numeric contract in force at capture is frozen into the trace (`numerics()`); the closure may not switch it.
- Dropping the value releases the trace.

### Several traces over one state

`SharedStateTraces<K>` owns the state tensors and a trace a key: `new(state)`, `capture(key, inputs, f)`,
`get(key)`, `remove`, `state`, `write_state`, `save_state` / `restore_state`, `footprint`. The three that copy states, and
`write_state_block` / `read_state_block`, which copy one sequence's part of them, move all their tensors in one op (`Session::copy_all_into`): an op a tensor costs the host a list a unit for each.

The step `f` must be functional: read the state it is given and return the new one.
- **It may run two or three times** a capture (the residency plan pass, the planned capture, and a plain capture if
  the planned one is refused), so it must write its state, not accumulate into it. A cache row write does; a running
  sum does not.
- **State is written in place.** A row scatter with `Assign` into a state tensor writes its own buffer. Reading the
  old tensor, or an earlier view of it, after that write is refused by name: use what the write returned.
- **Never read a tensor another capture made.** It is that trace's scratch, rewritten by its replays.
- A capture writes the state it runs on. Treat the state as undefined until something real is written.
- `set_plan_name(name)` lets later processes reuse the residency plan. The name is combined with the key, the contract
  and every shape and dtype.

`TracedGenerator` applies this to any `FixedShapeDecoder`: one trace a prefill chunk size and attended length, one a
step length, all over one cache. Implementing that trait is the way to trace a new decoder. It runs warm-ups before
the captures, because lazily made tables and caches must exist before a capture records them; skipping them changes
the traces.

### Training

```rust
let (step, first_loss) = TracedTrainingStep::capture(&[&x, &y], || (loss, vec![(new_param, old_param), ..]))?;
let timing = step.step(vec![InputPayload::F32(x), InputPayload::Bits(y)])?;
// timing.loss, .write_inputs, .replay, .read_loss
```

- Forward, backward, the optimizer and a `copy_into` of each new parameter over the old one are one trace, so a replay
  updates the parameters where they lie. `tt_mnist::trace::{ensure_resident, collect_parameter_updates}` produce the
  pairs for any Burn module; `crates/tt-mnist` is the worked example (`--eager` turns its tracing off).
- Parameters must be resident before the capture, and must not be transposed views.
- **Every tensor the step carries to the next needs its own pair.** The gates cover SGD without momentum. An optimizer
  with moments must return them as pairs too, or each replay starts from the captured ones.
- A training capture keeps nothing derived from a parameter (a kept transpose, relaid convolution weights): a later
  replay writes the parameter and would read the copy stale. A data-parallel step split over several traces uses
  `capture_training` for the same reason.
- The loss is read after the replay. Reading it inside the closure is a download, which a capture refuses.

## What a capture refuses

| Refusal | Cause | What to do |
|---|---|---|
| `TraceError::HostTransfer` | a download, a `Session::write`, or a kernel run from the host inside the capture | make the value an input or an output. Uploads are allowed: they become constants of the trace |
| a panic in the closure | an unsupported op, shape or dtype | route the op ([adding an op](adding-an-op.md)), or keep it outside |
| `NotBatching` | `TT_BATCH=0` | unset it |
| `NotResident` | one role program over half the program cache | smaller op or block |
| `ProgramsScattered` | the program cache is fragmented by other traces' programs | handled: burn-tt clears the refusing unit's cache alone and captures again, so the other units' programs stay where live traces hold them; after three such refusals it clears every unit's |
| `ProgramsCrowded` | the capture's own programs fill a unit | handled: burn-tt captures again with small ops spread over the units; if refused again, capture a smaller chunk or fewer layers, or pin the blocks with `TT_MATMUL_BLOCK=auto` |
| `Planned(why)`, `IntoRegion` | the ops are not the residency plan's | handled: planned again, then captured plainly |
| `Stale` (at replay) | a tile was reset since the capture | capture again |

A refused capture is ended cleanly and the attachment stays usable. The other `TraceError` variants (`Capturing`,
`NotCapturing`, `Unknown`, `Empty`, `UnorderedParts`) are misuse of the session API.

A trace is a fixed graph: shapes, scalars, the contract and anything the host decided during the capture are
constants. Work that depends on data has to be expressed as data (indices in tensors, masks, `*_routed` and
`*_grouped` ops), or as one trace a shape.

## What a trace holds

- **Streams.** For each unit, its reader and writer entries in GDDR. Kernel generations and barrier targets are stored
  relative; the `CALL` entry supplies the bases, so replays can be queued back to back and mixed with fresh work.
- **Every allocation alive when its capture ended.** Frees of those are deferred until the trace is released: a replay
  uses their addresses. This includes intermediates, unless capture reuse is on (below).
- **Its programs**, held in each unit's program cache (240 KiB, `tt_isa::l1::PROGRAM_CACHE`) or in a copy in GDDR.

### Records and chunks

B fetches a stream 64 entries at a time (`dm::TRACE_CHUNK_ENTRIES`); `trace::chunked` pads so that no record crosses a
chunk. Two things keep streams short: op records (`tt_isa::dm::record`: one entry for a whole gather or scatter), and
`op::LOOP`, which folds entries that repeat with a constant step into one body inside a chunk. The capture folds
only where that saves fetched chunks, only for B, and the card still checks every iteration as a plain entry.

A unit's stream and sections go into one region on one channel if it fits. Otherwise they are cut into pieces of at
most `session::TRACE_PIECE_BYTES` (8 MiB), each on whichever channel has room, with one `CALL` list a piece. Sections
start on 64-byte boundaries and are never cut.

**Equal long sections are stored once a unit** (`trace::lay_sections`). A section of more than half a chunk that equals
another of the same trace, or one a live trace of the unit reads, is not written again: the `PAIR_CALL` names the one that is
there. A decoder's traces of one step at several lengths have most of their long lists in common, since only what attends to the
length differs. Short ones are always the trace's own: they hold little, and are read sooner one behind another. Two
sections are equal only where their operands lie at the same addresses too, which shared working memory (below) makes likely. A region
goes back with the last trace that reads from it, so a released trace's may stay for another's sake
(`UnitFootprint::borrowed_regions`).

### Barriers

Every captured op ends in a barrier over the units it ran on. A unit that sat ops out gets one wait that stands for
the barriers it skipped, so the order holds without it arriving at each. When the capture ends, `barriers::prune`
drops the barriers no data dependency needs (`TT_BARRIER_PRUNE=0` keeps them). An op whose moves the analysis cannot
read is treated as touching everything, so a new record must be modelled there to be pruned, but is safe without.

The analysis reads what each op's movers touch. It is checked against what the op says it touches: every captured op
carries a description (`tt_kernels::graph::OpDesc`: its kind, the tensors it reads and writes, where they lie), and an
op without one does not compile. If an op declares a tensor that none of its moves reach, another agent moves it (the
Ethernet cores, say) and the barriers on both sides stay. `step283_l2_graph` holds the descriptions to the lowered
words.

### Programs

The programs of one trace, or of several, need not fit the cache together.
- **Between traces:** a replay first puts back the programs others evicted. Each unit's B mover copies them from the
  trace's program store in GDDR (`TT_MOVER_RESTORE=0`: the host writes them over PCIe, much slower). The first replay
  waits until the store itself has landed; without that fence the roles would run zeros.
- **Within one trace:** where a capture's own programs fill a unit, it begins a *program segment*: from there on the
  stream itself copies back each program before the kernels that run it.
  Such a trace ends with its last programs in the cache, so every replay begins by putting its first ones back. The list
  of those copies lies in GDDR beside the program store, and a replay calls it with one queued entry a unit; the host
  sends copies one by one only where few are missing (`trace::stored_restores_pay`).

Capture the same step for every slot before going on to the next step, so that the slots find their programs in the same
places. Captured a slot at a time, two Qwen4 slots put 11-13 MB back a call instead of 0.1.

Both cost replay time, so a model whose traces fit runs faster. `footprint()` reports held cache bytes and GDDR bytes.

### Working GDDR

By default a trace keeps every intermediate its capture allocated. With `burn_tt::set_capture_reuse(device, true)` (or
`TT_CAPTURE_REUSE=1`) a tensor made and freed inside the capture gives its slots to later allocations of the same
capture. It is safe because every op ends in a barrier that counts the earlier ones; on one unit it does nothing.
`TracedGenerator` turns it on for prefill chunks (`TT_CHUNK_REUSE=0` off), and `tt-serve` for whole models.

**A session's traces also share this memory with each other** (`Session::set_scratch_sharing`, on for `TracedInference`;
`TT_SCRATCH_SHARING=0` off). Together they hold the union of what each needs, not the sum, which is what lets two Qwen4
conversations of 131,072 positions fit.

- It is safe because two traces never run at once and each writes its working memory before reading it. So whatever
  outlives a trace must lie elsewhere: outputs, state, tensors a caller keeps, and whatever another card reads or
  writes.
- The residency plan says what outlives a capture. **A capture without a plan shares nothing.**
- A tensor the plan did not foresee is refused by name (`TraceError::Outlived`) and burn-tt captures again with it kept
  apart. A tensor that burn-tt derives and keeps must be made under `Session::keep_past_capture`.
- While a refused capture's tensor is still held in shared memory, replays are refused and no capture takes that memory.

## Replay

`run` writes the inputs, queues one `CALL` list a unit (or a piece), waits, and reads the outputs. The unit starts are
posted BAR writes, about 0.9 us each, so a 120-unit replay takes ~0.1 ms to issue; that is the floor for very short
traces. burn-tt syncs before writing inputs and after each replay.

**Failure.** A unit's error resets the movers and roles concerned. The session's epoch moves on, every trace captured
before it is `Stale`, and its GDDR is returned when it is released. `Session::broken` says why a session refuses all
work if the recovery itself did not take; only a card reset clears that. A server should then rebuild its traces or
exit.

**Two sessions on one thread** (a mesh pair): the L1 arena and the residency plan's position are the thread's, so the
thread claims itself for a session before each session's work (`Session::claim_thread`). Without that, one card's
capture widens the arena under the other's planned one.

## What a build costs

A capture runs the ops eagerly while recording, usually twice (plan pass, then planned capture). Around it: weight
loading and packing, warm-ups, timing candidate blocks for each new product, planning residency, analysing barriers,
and storing the streams. Streams are encoded in parallel into the pinned staging ring and written by the card's DMA.

`burn_tt::startup::report()` prints the time by stage, a table of the traces stored and the build events (captures
refused, taken again or spread). `tt-serve` and the model benches print it.

### Kept on disk

Root: `$TT_CACHE_DIR`, else `$XDG_CACHE_HOME/metalium-rs`, else `~/.cache/metalium-rs`. `TT_CACHE=0` reads and writes
nothing. A missing, unreadable or outdated file is a miss, never an error; deleting the directory is always safe.

| File | Holds | Named by |
|---|---|---|
| `blocks/<fp>.tsv` | the block chosen for each measured product, and one-row tile choices | this build's kernel sources, the firmware images, every `TT_*` knob |
| `shortlists/<fp>.tsv` | each product's fastest candidates and times | the same, but only the sources that make a product's programs |
| `plans/<fp>/<name>.plan`, `.none` | L1 residency plans; `.none` where planning found nothing | as `blocks`; the name is the caller's graph and session settings |
| `snapshots/<setup>.traces` | a whole build ([below](#trace-snapshots)); a server's are beside its weights | the program's name, the device, the model with its configuration, and the shapes |

- A stale entry can cost speed or a capture, never bits. Block candidates are bit-equivalent, and a plan is checked op
  by op and replaced if it is another graph's.
- After a kernel change, the short list's candidates are timed again. If each takes its old time within 10%, the best
  is chosen; otherwise the product is searched in full.
- Changing any `TT_*` variable, even a probe, starts a new `blocks` file. The exceptions are listed in `cache.rs`
  (`NOT_KNOBS`).
- **What is removed:** residency plans are kept in a folder a build. The first store a process opens removes the
  folders not used for 14 days, and then the least recently used until the rest take 2 GB; one used within the hour
  stays. Snapshots have [limits of their own](#trace-snapshots). `blocks` and `shortlists`, a few kilobytes a
  build, stay.
- `TT_BLOCK_CHOICES=<file>` pins one choice file. **Use it for A/B runs:** two measurements can pick different,
  equally fast blocks, which changes the traces under test. A bench's `BENCH` line names its file (`block_cache`), and
  `cargo xtask bench-diff` lists pairs whose files differ.

A warm start therefore still loads the weights, warms up and captures each trace once. Candidates are timed by the host's
clock, so a cold start on a busy host is slower and settles ties differently.

### Trace snapshots

A generator's build can be kept on disk, and the next process puts it back in place of warming up and capturing. It still
loads the weights.

**`tt-serve` does so by default;** `TT_TRACE_SNAPSHOTS=0` turns it off. Every other program builds, since a gate or a
benchmark is there to do that, unless it calls `burn_tt::snapshot::on_by_default` or runs with `TT_TRACE_SNAPSHOTS=1`.
Every traced generator can:

| Generator | Kept as |
|---|---|
| One card (`TracedGenerator`) | one file |
| Layer pipeline (`TracedPipeline`) | a file a stage: the stages' traces do not wait for each other |
| Tensor parallel by pair traces (Glimmer's `Traced`) | one file for its cards, with what each card's Ethernet tiles send; every card's part is put back or none is |

The tensor-parallel device (`burn_tt::tp`, one Burn device on two cards) keeps none and says so.

A model says what it is and what it was loaded from (`FixedShapeDecoder::snapshot_identity`, which has no default). All that
its traces follow from must be in there, except its code and its weights' places, which are compared anyway. A model of
random weights answers `None` and is built each time.

A stored trace names its operands, programs and stream by address, so a snapshot is of the build, not of a trace:

- **Before the build** the state is recorded (`Session::snapshot_state`, `burn_tt::snapshot::Point`): the free GDDR, the
  session's settings and own tensors, and every buffer's number, shape and place, with sums of three of its tiles.
- **After it** everything added is kept: the traces, the program caches, the allocator, the buffers' table, and the
  contents of all GDDR allocated since but the traces' shared working memory. Blocks of zeros take no room in the file.
- **The next process** compares its own state with the recorded one, byte for byte, and then becomes what the build left.
  Prompts, later captures (a sampler's) and kept conversations go on from there as after the build.

**A snapshot is used only where all of this is equal:** the program's own bytes, every knob, the model's files (path,
size, time), the state above. Otherwise one line says why, the build runs as usual, and its snapshot replaces the old
one. So the first start after any rebuild of the program is a full build. A damaged file is refused by its checksums.

What it does not check: weights whose files kept their size and time but not their contents, beyond the three tiles a
buffer.

What cannot be kept is said, and that build is only not kept: half of a pair whose traces exchange, traces that move host
memory, weights held as two halves, a buffer of before the build that was freed during it, and the profile mode.

**Where.** `<weights>/.trace-snapshots` for a server (`--weights`, else `vendor/weights`): a start reads both, so the drive
that is fast enough for the weights is fast enough for a snapshot, which the home directory's may not be. In
`snapshots/` under the cache root where `TT_CACHE_DIR` is set, where the weights' directory cannot be written, and for
other programs. Deleting the directory is always safe.

**How much.** One file a setup, checkpoint (its files' paths) and card or pair, so a rebuilt program replaces its own. When one is written, and once a
server is ready:

- a snapshot not used for 14 days is removed;
- all of them take at most 40 GB (`TT_TRACE_SNAPSHOTS_GB`), and leave 20 GB of the drive free, or a twentieth of a smaller
  one: the least recently used go first, never one this process uses;
- one that has no room even so is not kept, which is said, and nothing is removed for it;
- what a stopped process left half written is removed after an hour.

**Host memory.** A start that keeps its build holds the file's bytes in host memory until they are written, and one that
puts it back while it reads. Without that much available (up to three times a card's part when saving, and 4 GB beside
it) the start is one without a snapshot. The file is written in the background; a process that ends first leaves the
old one (`burn_tt::snapshot::wait`).

### Changing the build path

`TT_PROBE_TRACE_DIGEST=1` prints a digest of every stored trace. A change meant only to make builds faster must leave
the digests equal, with the choices pinned. `cargo xtask plan` builds a model's traces on dummy cards, without
hardware ([tt-dummy](../../crates/tt-dummy/README.md)).

## Knobs

All variables: [configuration](configuration.md). For traces:

| Variable | Effect |
|---|---|
| `TT_CACHE_DIR`, `TT_CACHE=0`, `TT_BLOCK_CHOICES=<file>` | the caches above |
| `TT_TRACE_SNAPSHOTS=0` or `1`, `TT_TRACE_SNAPSHOTS_GB=<n>` | builds kept on disk and put back, or not; how much they may take |
| `TT_CAPTURE_REUSE=1`, `TT_CHUNK_REUSE=0` | intermediates' GDDR reused inside captures; off for prefill chunks |
| `TT_SCRATCH_SHARING=0` | traces no longer share their working GDDR |
| `TT_RESIDENCY=0` | no plan pass and no L1 residency: one capture a trace |
| `TT_MATMUL_BLOCK=auto` | planned blocks instead of measured ones: much shorter builds, slower products |
| `TT_MOVER_RESTORE=0`, `TT_BARRIER_PRUNE=0`, `TT_TTINSN=0` | turn one mechanism off to isolate a fault |
| `TT_PROBE_TRACE_DIGEST=1`, `TT_PROBE_BARRIERS=<dir>` | trace digests; every barrier's class and why |
| `TT_STALL_DUMP=1` | dump the units' state when a queue stalls |

## Debugging

- **Traced and eager differ:** something is read that the trace does not write each replay. Usual causes: a host value
  baked in as a constant, state read before its write returned, a tensor of another capture. Compare with
  `generate_fixed` (the same schedule, eager), then switch off the mechanisms in the table one at a time.
- **The first replay is right, later ones are wrong:** state or a parameter without a pair, or a copy derived from it.
- **A replay hangs or refuses:** the error names the tile, the list and the op. Read
  [a stalled replay](../learnings/silicon-operating-notes.md#a-stalled-replay-what-to-read) before
  resetting the card.
- **A replay became slower after another trace was added:** programs are put back each turn. Check `footprint()` and
  `burn_tt::probe_restored_bytes`.

## Gates

| Gate (`crates/tt-tests/tests/`) | Covers |
|---|---|
| `step39_traces`, `step40_burn_trace` | session and Burn traces, training step, refusals, staleness |
| `step187_traced_generation`, `step193_fusion_decode_trace` | generation equals the eager schedule, on `TtBackend` and `Tt` |
| `step174_trace_footprint`, `step197_trace_bytes` | sizes, bytes moved |
| `step222_programs_for_traces`, `step226_paged_programs`, `step354_program_segments` | arena, programs put back, segments |
| `step391_segmented_streams`, `step430_loop_record`, `step307_trace_store_dma` | pieces, `LOOP`, the DMA store |
| `step176_barrier_participants`, `step235_barrier_pruning` | barriers |
| `step219_residency_decode`, `step245_measured_block` | plans and choices, kept ones included |
| `step471_trace_snapshot`, `step388_layer_pipeline`, `step474_pair_snapshot` | a build put back in another process, and refused where anything differs: a session's, one card's and a pipeline's, a pair's |
| `step448_shared_scratch` | working GDDR shared between traces |
| `step482_shared_sections` | equal long lists stored once, and kept while any trace reads them |
| `step471_copies_in_one_op` | states kept and put back in one op |
| `step421_traced_bf16_outputs` | BF16 outputs |
| `step147_mesh_trace`, `step295_dp_traced`, `step296_dp_ethernet` | more than one card |

Model-sized gates run on silicon only: `cargo xtask silicon --release --device 0 --filter <gate>`.
