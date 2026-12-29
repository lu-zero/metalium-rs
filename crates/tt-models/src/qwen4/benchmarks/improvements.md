# Qwen4-35B-A3B: what could make a round faster

Candidates read from [the profile](README.md). **None is built or scheduled.** Times are ms of a round's 102 with the
profiler on, both cards' passes. "At stake" is what the part costs today, not what a change would save. The items
overlap (a fused op also needs fewer reads), so do not add them.

| # | Candidate | At stake | Where |
|--:|---|--:|---|
| 1 | Fused hyper-connections for a few rows | 35.2, best 7.7 | `tt-kernels`, `burn-tt`, `hyper.rs` |
| 2 | Work that one unit holds up | about 12: slowest less median unit | `tt-kernels` |
| 3 | Products on more than eight units | 18.5, in 505 ops on 1-8 units | `tt-kernels` |
| 4 | Fewer, larger reads | 32 issuing requests | layouts, `tt-kernels` |
| 5 | A cheaper reader | the same 32; about 5.5 by count, not tested | `tt-firmware` |
| 6 | Values kept in L1 | 1.08 of card 0's 4.50 GB is read back | `tt-kernels`, `burn-tt` |
| 7 | BFP4 experts | 15.1, best 6.9 | `tt-quant` |

1. **Fused hyper-connections.** `hyper_write_norm` and `hyper_read_mix` exist and run from 32 rows (`SLICED_ROWS` in
   [`hyper.rs`](../hyper.rs)); a round has three. *First step:* let them take three rows, four layers on one card
   against today's. They were built for many rows and may need a form for few.
2. **One unit holds the op up.** The hyper-connection norm's statistic, the router's top-k, the DeltaNet's masks and its
   convolution always wait for unit 0, the expert products mostly for unit 3. *First step:* read how each deals its rows
   to units. Item 1 would replace the norm's.
3. **Narrow products.** *First step:* time the hyper-connection products on more units. More units can also each read
   the same operand again, which lost on Muse Glimmer's few-row products
   ([failed approaches](../../../../../docs/learnings/failed-approaches.md#decode-products-of-a-few-rows)).
4. **Larger reads.** A request costs the mover about the same at 64 bytes and at 4 KiB, and one can carry 16 KiB. On each
   op's busiest unit about nine reads in ten are of one tile or less. *First step:* find which operands of the products
   are read a tile at a time although their tiles could lie together, as weights laid by column do.
5. **The reader**, below.
6. **L1.** *First step:* list the values that a pass writes and reads back by size
   ([l1-residency.md](../../../../../docs/guide/l1-residency.md)).
7. **BFP4 experts.** Fewer bytes, but the time is mostly not bytes, and the agreement floors are not shown to hold.

## The reader: compiled or interpreted

B's firmware is already a compiled, generic reader: Rust built for the RISC-V core, given a list of reads. What it
interprets is the list. A list holds either one entry a read or, for less to fetch, a record ("these rows of this tensor")
that B expands into reads. Cycles a read:

| | Cycles |
|---|--:|
| A bare loop, no list to decode and nothing checked | 90-105 |
| Reads the host had encoded to the last register, a list entry each | 99 |
| tt-metal's compiled reader, 4 KiB pages | about 125 |
| A read in a gather record, one unit on an idle card | 201 |
| The same in a round, with the profiler's meter on, at `010ca284` (alone: 214) | 299 |

- **Of a gathered read, about 76 cycles issue the request.** No reader avoids them. The rest was about 100 of loop,
  address and checks when it was last taken apart
  ([log](../../../../../docs/learnings/performance-log.md#a-gather-row-in-one-small-loop-2026-11-26-card-0)).
- **What a round adds is not explained.** Units competing for memory, B's instruction cache of about
  4 KiB and the meter are candidates. A leaner loop helps only against the second.
- **A flat list of finished reads was built and removed** (`fast-reads`). It gained at most 1.4% on SmolLM2-1.7B and
  Qwen3.5-4B, and a read the card has not checked can hang the NoC and the host
  ([log](../../../../../docs/learnings/performance-log.md#d2-the-shipped-read-mode-safe-against-fast-reads-against-the-guard-2026-11-27-card-0)).
  It never covered records or a trace's lists, which are what a round runs, so that result does not settle this case.
- **Estimate for a round:** all 72,684 gathered reads on the busiest units at 99 cycles in place of 201 would save 5.5 ms,
  5%, if every one is waited for. It needs the address checks kept, an entry a read in every trace, and the lists fetched
  from GDDR.
- **No test of free reads covers a round yet.** One skipped the reads of the products' first operand, `A`, in a one-row step
  of four layers: 7.40 ms against 7.43-7.64
  ([log](../../../../../docs/learnings/performance-log.md#room-in-the-profiling-images-and-the-movers-own-memcpy-2026-12-27-cards-0-and-1)).
  `A` is 14 of that step's 1,068 MB read, 1% (`1798391702`); in card 0's pass of a round it is 446 of 4,081 MB, 11%.
  *First step:* a round with the products' gathers skipped, weights too (`tensor::probe_skip_block_gathers`). Its time is
  what no reader can beat.
- **Cheaper to try:** small compiled loops for the hot shapes, as `planned_row` in `mover/reads.rs` is for a gather's row (266 to
  215 cycles). Next would be indexed gathers (4.5 ms, about 1,080 cycles a move) and L1 moves (3.6 ms, 360 a move). An
  indexed read costs 160 alone and 410 with 120 units reading, so find out first what it waits for. Code added to B
  can slow every other op through its instruction cache.
- **The compute cores need no such change.** The host already builds their Tensix instructions, and T0-T2 only push
  them.

**Order:** items 1-4 remove requests or spread them, which helps whatever a request costs. The reader comes after them.
