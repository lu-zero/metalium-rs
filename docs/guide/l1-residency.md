# L1: planning and residency

Each Tensix tile has 1.5 MB of L1. This page says how that memory is divided, how a kernel asks for its share, and how
a trace keeps small tensors in L1 between ops instead of writing them to GDDR and reading them back.

Code: `tt-isa/src/l1.rs` (the map), `tt-kernels/src/l1.rs` (planning one op), `residency.rs` and `residency/` (planning a trace),
`plan_store.rs` (plans on disk), `session/{plan,capture}.rs` (planned captures). Traces are in [traced-execution.md](traced-execution.md); the
memory a product takes is in [matmul.md](matmul.md).

## The map

`tt_isa::l1::REGIONS` names every region, in address order. A compile-time check keeps them ordered and apart, so a
new fixed block that overlaps another does not build.

| Region | What holds it |
|---|---|
| `B_RESET` | RISCV B's hardwired reset address: a jump to its image |
| `ARC_COUNTER` | a word the ARC firmware writes at any time: nothing of ours |
| `IMAGES` | firmware images, a slot a RISC-V role |
| `MOVER` | the B mover's list, its scratch and the trace chunk it reads |
| `NC_IMAGE` | the NC writer's image |
| `DATA` | operands, results and staging of every kernel: 0x20000 to 0x100000, 896 KiB |
| `CAPTURE_ONLY` | 88 KiB above `DATA`, planned into by a trace's capture only |
| `PROGRAMS` | four program slots, used by eager work and idle in a trace |
| `MAILBOXES` | descriptors, semaphores, counters: one named block each in `l1::FIXED` |
| `TRACE` | the timestamper's buffer |
| `PROGRAM_CACHE` | programs by shape, to the end of L1 |

`TRACE_ARENA` is `DATA`, `CAPTURE_ONLY` and `PROGRAMS` together. It is what a mover list may name on the card. The
host holds an eager list to `DATA`. A traced kernel runs from the program cache, so the four program slots are free
for a trace's data; after a replay or a capture the runtime forgets what they held. The one read outside `TRACE_ARENA`
is a replay restoring its programs to the cache (`dm::check_program_restore`).

## Asking for L1 in a kernel

A kernel never names an address. It declares what it needs and for how long:

```rust
let mut r = Requirements::new(2);                          // the kernel's stages, in order
let rows = r.scratch("rows", bytes, align, 0..1);          // a buffer, and the stages it lives in
let ready = r.semaphore("ready", 0, 0..2);                 // a semaphore and its initial value
let plan = r.plan(l1::arena())?;                           // addresses, or a PlanError
```

- Placement is first fit in the order declared, so one shape always gets the same addresses. Programs are cached by
  shape and depend on this.
- `plan.check` verifies the result independently. `fuse` joins two sets of requirements.
- Two buffers share an address only if their stages do not overlap. Two semaphores share one only if their initial
  values are the same as well.
- `PlanError` names the cause: `DoesNotFit`, `TooManySemaphores`, `TooManyPages`, `Invalid`.
- `against_end` puts a buffer at the end of the arena. A product's `B` ring goes there. The ops between two products
  plan low, so they leave alone what the next product has already read ahead.

The arena normally ends where `DATA` does. During a planned capture it ends lower, or the products' rings end
elsewhere (below). **Anything that caches a layout, or a program that names an address, must include `l1::arena()`'s
end and `l1::ring_end()` in its key.** An op whose layout depends on the arena's size must also note the lowest end at
which that layout still stands (`OpRecord::l1_need`, `matmul::plan_floor`). An op that notes nothing makes its capture
unplanned.

## Residency: what it does

Without it, every op of a trace writes its result to GDDR and the next one reads it back. For a decode step's small
tensors that round trip is most of the op. With it, a **region** of each unit's L1 holds results between ops of one
replay. The producer's writer sends each tile to the L1 of the unit that will read it (`WRITE_L1`); the consumer's
kernel finds it there or copies it from a neighbour (`READ_L1`). The arithmetic does not change: a planned trace gives
the bits of an unplanned one.

It is on by default for a capture that can run its step twice (`SharedStateTraces::capture`, which every traced
generator uses). A capture that runs once (`Trace::capture`, `TracedInference::capture`, `TracedTrainingStep`) is not
planned.

1. **Plan pass.** The step is captured plainly. `residency::Graph::from_capture` reads the tensors, their producers
   and their readers off the captured lists. Nothing is annotated by the model.
2. **Plan.** `Plan::make_rows` gives each tensor a place: `Resident`, or `Gddr` with a `Reason`.
3. **Planned capture.** The step is captured again with the arena shortened to make room for the region. Each op's
   allocations and moves are checked against the plan before it is queued (`Applied::check_op`), then its lists are
   rewritten.
4. **Verify.** The whole capture is checked at its end. A refusal keeps the plain capture and prints `burn-tt: the
   residency-planned capture was refused; capturing plainly`.

## Which tensors stay

A tensor qualifies only if every use of it moves whole tiles as they lie: plain tile reads and writes, tile runs, and
a product's scattered result. It stays in GDDR if it is an input, an output or state, or if any use gathers rows,
selects, fills padding, transposes, broadcasts, or is a product's `A`/`B` gather. `Reason` says which:

| `Reason` | Meaning |
|---|---|
| `Agent` | written or read by something outside the trace |
| `Output` | read after the replay |
| `NeverRead` | written and not read; where all its writes are plain it is written nowhere |
| `ReadFirst` | read before it is written: state, or a constant |
| `ReadAndWritten` | one op both reads and writes it |
| `NoPath` | a use that L1 records cannot carry |
| `RepeatInGddr` | the same tensor of another layer could not stay, and layers share addresses |
| `OutlivesPeriod` | lives longer than a layer, where layers share addresses |
| `Room` | it qualified, and the region was full |

The planner tries placements with the layers' addresses repeated (so layers share programs) and without, leaving out
first the tensors that hold the most bytes for longest, or that spare the fewest. It keeps the plan that spares the
most GDDR bytes. Two passes follow. `repair` moves a tensor off bytes that another used a few ops earlier, since
reusing a slot at once needs a barrier. `put_back` then fits in what was left out for `Room`, where there is space at
that moment.

**Rows read by every unit.** A decode step's activation is one row that all units read. Two units hold it by default,
each reading its half once, and the others copy from them (`Rows::Held(2)`). Multicast was slower: many producers'
multicasts wait for each other.

## The region's size

`RESIDENCY_REGION` is 96 KiB a unit. The plan pass notes the highest need of any op, and the region takes what is left
at `DATA`'s top, up to 96 KiB. Where an op needs nearly all of `DATA`, the region goes above it instead, at the top of
`TRACE_ARENA`, where it narrows no op. Wide products (Inkling 2 Mini's) land there.

All traces of a session share one arena end. A second end would mean a second copy of every program. While a planned
trace is held, later captures keep its region.

## Plans are kept

A plan is cached by its graph's key and applied to the next capture of the same step, which then runs once. Plans are
also stored on disk, `plans/<fingerprint>/<name>.plan` under the cache root (`TT_CACHE_DIR`; `TT_CACHE` turns the
cache off). The fingerprint covers the build's sources, every setting and the firmware images. A stored `.none` says
the plan pass found nothing to keep. A plan names no GDDR address. A plan that no longer fits is refused at the first
op that differs and made again: a stale plan costs a capture, never a wrong result.

## Settings

| Variable | Effect |
|---|---|
| `TT_RESIDENCY=0` | no planning; `burn_tt::set_residency(device, bytes)` is the call (0 is off) |
| `TT_RESIDENCY_REGION=<bytes>` | a fixed region, not sized from the ops |
| `TT_RESIDENCY_ROWS=gddr\|mcast\|held:<h>` | how rows read by every unit are delivered |
| `TT_RESIDENCY_DROP=0` | write tensors that nothing reads |
| `TT_TRACE_ARENA=0` | captures plan inside `DATA` only |
| `TT_L1_REGION=<bytes>` | reserve a region without planning, to see what the smaller arena costs |
| `TT_CAPTURE_REUSE=1` | a capture's later ops reuse the GDDR of its freed intermediates |

The session's setters for these (`set_residency`, `set_residency_rows`, ...) drop the cached plans. Every variable is
in [configuration.md](configuration.md).

`TT_CAPTURE_REUSE` is about GDDR, not L1, but the two meet: a reused GDDR address means one address names several
tensors, which `Graph::from_capture` tells apart by their writes. Reuse is safe because every captured op ends in a
barrier. Tensors made before the capture, or uploaded during it, keep their slots.

## Debugging

- `TT_PROBE_RESIDENCY=1` with the model benches prints `RESIDENCY` lines: tensors kept, bytes spared, and what stayed
  in GDDR by reason.
- `TT_PROBE_RESIDENCY_GRAPHS=<dir>` writes each captured graph. `residency::tests::bench_recorded_graphs` replans them
  on the host with no card (`TT_RESIDENCY_GRAPHS=<dir>`).
- `TT_PROBE_PUT_BACK=0` skips `put_back`, to see what it adds.
- A wrong result that goes away with `TT_RESIDENCY=0` is a missed hazard. Add it to `Plan::check` first, so that the
  host finds it, then fix the planner.
- A capture that stops planning after a new op: that op noted no L1 need, or it leaves too little of `DATA`.
  `TT_PROBE_RESIDENCY_STATS` and `TraceError::IntoRegion` say which.

Run the gates `step217_residency_plan`, `step218_l1_write_records`, `step219_residency_decode`,
`step220_row_delivery`, `step221_l1_map` and `step222_programs_for_traces`. After a change to `residency.rs` or `residency/`, also run
the host gate `plan_models`, which replans recorded models and holds the put-back to costing no plan anything.

## Rules that must hold

Breaking one of these gives wrong bits or stops the card.

- A consumer reads a resident tile only after its producer's barrier.
- A slot is reused only after the last reader's op. Within one op no slot is both read and written.
- Nothing in the region lives from one replay to the next.
- A multicast rectangle covers only the session's own tiles. A rectangle over a harvested or foreign tile can hang the
  NoC and reboot the host. `L1Writes` admits a `WRITE_L1` or `READ_L1` only for session tiles and the region's window.
- `B` is read ahead only if this capture neither allocated nor wrote it. Otherwise the read could pass the write.
- A NoC transaction ID counts what the whole tile has outstanding. Only the B mover waits on the read-ahead ID; the NC
  writer must not drain it.
- A plan is applied to an op only after `check_op`. A plan applied to another graph once gave an op an operand that
  was never written, which stopped the mover with `DOMAIN`.

## Limits

- Every op keeps its whole-tile layout. A tensor that one op writes by rows and the next reads by columns goes through
  GDDR.
- Matmul operands `A` and `B` are gathered, so a product's activation stays in GDDR unless its form reads tiles in
  runs.
- The resident tensors' GDDR is allocated too, though not written.
- What residency gained on each model is in the [performance log](../learnings/performance-log.md); variants that lost
  are in [failed-approaches.md](../learnings/failed-approaches.md).
