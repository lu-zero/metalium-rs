# Streaming dataflow: the scheduler's contract

How one GDDR op runs on a Tensix tile, fresh or traced. This is the only GDDR compute scheduler:
`Session::enable_dram(b, nc)` takes both movers' images, and compute that cannot be laid out this way is refused by
name; there is no fallback.

Read this before changing `crates/tt-firmware/src/{mover,dataflow,corpus}.rs` (with `mover/` and `corpus/`), `crates/tt-isa/src/{dm,dataflow}.rs`, `crates/tt-isa/src/dm/`,
or how `crates/tt-kernels/src/{session/segments,session/linking,dm}.rs` build lists. What traces add for a user is in [traced
execution](../guide/traced-execution.md).

## Who does what

```
host --one PAIR packet--> B:  GDDR reads (NoC #0) -> input buffer
                          T0: unpack   T1: compute   T2: pack -> output buffer
                          NC: GDDR writes (NoC #1)
```

- **B (RISCV B) only reads GDDR; NC only writes it.** `dm::Mover::permits` is the one direction table: the host checks
  every list against it, and each firmware image contains only its own half. B also keeps barriers, launches and
  host-memory writes (`HOST_WRITE`, used by downloads). NC also writes other tiles' L1 and sends credits.
- **NC never issues on NoC #0 beside a running B.** Its NoC #0 requests share B's initiator registers, and the two
  corrupt each other. So everything NC does is on NoC #1, even its fetch of traced commands.
- **One host commit a packet.** The host writes only B's queue; B starts NC locally. B's slot is reported done when
  the roles have finished and NC's last write is acknowledged. That is what orders a later list after these writes.
- **Each kind of request has its own transaction ID** (`dm::TXN_*`: B's moves 2, NC's 4, barriers 3, then prefetches,
  multicasts, trace fetches and credits). An ID's outstanding count is the *tile's*, not the core's: a core that waits
  on an ID the other uses waits for the other's requests as well.

## Batches, credits and slot reuse

- A packet's batches share one role generation. Each role runs one resident streaming script over all batches.
- A **credit is one batch** (a contiguous, compute-sized block), not a page. Depth is one (the full arena) or two
  (alternating halves). T0 releases an input after its unpack has retired, T2 publishes an output after its pack has
  retired, NC releases an output after its writes are acknowledged. **Issuing an instruction is not completion.**
- **Reusing a staging slot,** B waits until the batch that last used it is *packed*. It also waits for NC's *release*
  of an older batch, but only if the gather's L1 footprint meets what that batch's scatter reads, or if either
  footprint is not modelled. Anything but plain or transformed GDDR moves and fills counts as not modelled, so a new
  record is safe but slower until `l1_footprint` knows it. `Session::dataflow_stats` counts both waits.
- **The three roles join between batches.** They share configuration and semaphore state in the coprocessor; removing
  the join needs a proof about who owns that state. A region's last batch skips it, since `KERNEL_WAIT` joins them.
- **Overlap** is a choice of speed, never of bits. An element-wise op or reduction takes depth two from 48 + 180
  (units - 1) tiles a unit when fresh, and from 32 when captured, because a replay pays no host time for the extra
  runs (`tile_op::distribute::pipeline_share`). Products use `tensor::pipelining_pays`. `TT_PIPELINE=0` serialises
  slots and keeps the ownership; `TT_BATCH=0` uses the same queue without batching.

## Transfers without compute

Uploads, copies, row gathers and writes, and padding fills are packets with no kernel. B reserves a credit on the
transfer channel (`dataflow::Stream::Transfer`), reads a batch and pushes it; NC writes it out and pops it.
Consecutive transfers of one depth share a packet. Downloads and barriers are lists of B alone.

## Packet rules

`tt_kernels::dm::check_pair` checks every packet, fresh or captured, and the firmware checks each entry again:
- each credit names the header's capacity;
- the reader holds only the producer's credits, the writer only the consumer's;
- the writer section holds only writes, credits and their waits, and no `LOOP`;
- a packet has at most `GROUP_MAX` (40) batches. Counters wrap modulo 2^16 and restart with every packet;
- the control words lie at a fixed address (`tt_isa::dataflow::INPUT..END`), outside the L1 planner's arena.

A compute region is refused, with the preceding list and the reason, if a role program is over half the effective
program cache, or a kernel does not lie between a gather and a scatter.

**A credit between tiles** is a NoC atomic, and a write is not ordered before an atomic that follows it. The sender
must wait for its writes' acknowledgements before it sends the credit, or the reader consumes data that has not landed
([operating
notes](silicon-operating-notes.md#order-and-completion)).

## Barriers

An op on several units ends in a barrier over the units it ran on. A fresh packet carries it as a trailer after NC has
completed; in a capture it is an entry after the `PAIR_CALL`. Either way a unit arrives only when its own GDDR writes
have been acknowledged. In a trace, B may arrive first and wait later, reading ahead in between, and barriers no data
needs are dropped ([traced execution](../guide/traced-execution.md#barriers)).

## Traces

A capture keeps each unit's reader and writer streams in GDDR. A replay is a `CALL` on B, which starts both directions
with `PAIR_CALL`.
- **Generations** in `LAUNCH`, `KERNEL` and `KERNEL_WAIT` are relative to the capture. Each replay, queued ones
  included, reserves fresh ones, and the firmware refuses a wait whose generation is not its launch's. Record payloads
  are skipped, never read as headers.
- **Chunks:** entries are fetched 64 at a time and no record crosses a chunk. The active generation, pair state and
  dataflow counters are saved and restored around each, so a `LAUNCH` and its `KERNEL_WAIT` may lie in different
  chunks. A nested `CALL`, or a `PAIR_CALL` inside a pair, is refused.
- **A replay never plans.** It runs the schedule its capture chose.
- **Program holds carry the program cache's generation,** so releasing a trace after a recovery cannot unhold a newer
  trace's program at the same address.

## Failure

- Every wait looks for its result first. A result that is there proves enough of the core that raised it. Without it,
  each poll fences and reads the abort word, and every 64th runs the full peer check (role panics, mover errors). A new
  software wait must do the same, or one failed core hangs the tile.
- **Starting a kernel is a wait that nothing cancels.** A role whose peers have refused stays in the coprocessor, and only a
  board reset frees the tile. So a role validates every batch of its run, runs the peer check once, and only then starts
  the first kernel. Before each later one it reads the abort word where it meets the other roles (`dataflow::Turns::meet`).
- A failing B aborts the region and waits, bounded (about 60 ms), for NC to stop before it reports: NC reads its
  entries out of B's ring. The host then resets the tile. Storage is reused only after execution has stopped.
- **A refusal on one unit of several** leaves the others waiting at the barrier. So a drain whose queue has stood
  still for `dm::PEER_WATCH` (20 ms) asks whether another unit has refused (`DataMover::drain_watching`). If so the
  session lets the rest settle (`settle_after_refusal`), so that the reset does not catch a role mid-kernel, and
  reports the refusing unit's error, not a time-out.
- After a reset every earlier trace is `Stale`.
- An NC that hangs is not covered by a gate: provoking it risks a host reboot on silicon, and ttsim cannot time it.

## Two cards on one thread, or a card on two

The arena's end (`l1::ARENA_END`) and the residency plan's position belong to the thread. A thread that serves several
sessions calls `Session::claim_thread` before each one's work. Without it, ending one card's capture widened the arena
under the other's, and an op ran over tensors resident in L1; the symptom was a `DOMAIN` refusal of a later row
select. A planned op that reaches into its region is also refused before it is queued. A mesh served as one device
(`MeshEngine`, `TpEngine`) still runs both cards' ops under the arena of the card begun last.

On silicon each card of a mesh pair has its own thread, and what both cards do runs on card 0's. Card 1's session is
then worked on by two threads, and what one opened is not in the other's layouts: the work of both cards ends with
`Session::unclaim`, and each thread claims the session again.

## Profiling

Role profiles bracket whole regions. Exports with NC running can be unbalanced ("an entry began outside a list or
inside one"). Use host timing and `dataflow_stats` as the primary evidence, and see [profiling](profiling.md).

Two lessons about reading `ops.tsv`:
- `label` is the Burn op that asked, `what` the kernels that ran. A `float_matmul` whose `what` is `row gather list`
  is that product's operands being laid out again. Group by both before calling an op slow arithmetic.
- Row gathers are bound by entries, not bytes: one 64-byte face row an entry gives about 30-35 GB/s over 120 units,
  whatever the op. Fewer, larger entries help; more bandwidth does not.

## Validation

The oracle is the host (burn-flex, or an SFPU kind's program model), never another device schedule.

| Gate (`crates/tt-tests/tests/`) | Covers |
|---|---|
| `step60_streaming`, `step56_scatter_on_nc` | every op family, fresh and traced, one and several tiles, chunk crossings, recovery |
| `step60_streaming::streaming_stress`, `streaming_performance_sweep` (ignored; silicon) | sustained mixed work; overlap thresholds |
| `step368_dense_select`, `step413_combine_dense` (`..._over_units_is_domain`) | a refusal on one unit of eight |
| `step219_residency_decode::a_capture_on_another_card_of_the_thread_leaves_a_planned_one_as_it_was` | two cards on one thread |
| `step219_residency_decode::a_planned_capture_another_thread_opened_goes_on_here` | one card on two threads |

Fresh small ops and the schedules this one replaced are compared in the
[performance log](performance-log.md#streaming-ownership-rollout).
