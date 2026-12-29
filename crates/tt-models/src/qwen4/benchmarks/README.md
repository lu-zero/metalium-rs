# Qwen4-35B-A3B: benchmarks

Where the time of a decode round goes, on two p150a cards, with the profile it was read from. A round is one guess of
two tokens (the MTP layer, on card 1) and one pass of three rows through all 40 layers (layers 0-19 on card 0, then
20-39 and the head on card 1). The cards work one after the other, so their times add up.

**Conditions:** commit `010ca284`, release, performance contract, BFP8 experts, 4,096 positions, a 64-token prompt,
chunks of 64, one sequence. Block choices were pinned to those of the first run.

## Speed, without the profiler

Medians over 157 greedy and 163 sampled rounds, ms, in two runs with the profiled runs between them.

| | `1798392827` | `1798396884` |
|---|--:|--:|
| **A greedy token** | **38.61** | **38.29** |
| A greedy round | 95.76 | 94.77 |
| - the guesses | 9.92 | 9.89 |
| - card 0's layers | 43.01 | 42.11 |
| - card 1's layers and head | 42.78 | 42.75 |
| A sampled token | 40.71 | 40.49 |
| A sampled round | 98.07 | 97.71 |
| A step without guessing | 53.40 | 53.45 |

## Where a round goes

With the profiler on. It makes a card's pass 5-8% longer (45.1 and 46.1 ms), so use these times for shares and not as
speeds.

| | Ops | Time, ms | Sum of each op's best | Read, GB | Written, GB |
|---|--:|--:|--:|--:|--:|
| Card 0, pass | 1,403 | 45.73 | 10.50 | 4.08 | 0.42 |
| Card 1, pass | 1,386 | 46.68 | 11.71 | 4.66 | 0.45 |
| Card 1, guesses | 226 | 9.81 | 3.58 | 1.62 | 0.13 |
| **Round** | **3,015** | **102.2** | **25.8** | **10.4** | **1.0** |

"Best" is the longest of an op's limits: its bytes at 512 GB/s, its busiest channel, its busiest unit, its arithmetic.
It takes the ops as they are. Fusing ops, or keeping values in L1, lowers it.

### By part of the model

Both cards' passes; the guesses are not in it.

| Part | Sections | Ops | Time, ms | Best, ms |
|---|---|--:|--:|--:|
| **Hyper-connections** | `attn.in`, `mlp.in` | 1,429 | **35.2** | 7.7 |
| **Routed experts** | `experts` | 280 | **15.1** | 6.9 |
| DeltaNet rule | `deltanet.rule`, and most of the ops without a section | 131 | 13.1 | 2.1 |
| Attention | `attn.core` | 260 | 7.4 | 1.0 |
| Attention's block index | `attn.index` | 210 | 4.5 | 0.7 |
| Shared expert | `experts.shared` | 200 | 4.1 | 0.8 |
| Router | `router` | 40 | 2.9 | 0.03 |
| DeltaNet's output, convolution, inputs | `deltanet.out`, `.conv`, `.prep` | 180 | 6.6 | 1.5 |
| Head | `head` | 1 | 1.5 | 1.2 |
| The rest | | 58 | 2.0 | 0.4 |

The guesses' largest part is their two heads: 2.87 of 9.81 ms, best 2.35.

### By an op's length

| Length | Ops | Time, ms | Best, ms |
|---|--:|--:|--:|
| Under 20 us | 1,677 | 20.6 | 3.0 |
| 20-40 us | 332 | 8.7 | 1.2 |
| 40-80 us | 550 | 32.2 | 5.1 |
| 80 us and over | 230 | 31.0 | 12.8 |

### What the time is spent on

Each op's busiest unit, by what its reader (B) was doing, ms a pass (`1798397069`, with the per-entry meter, which adds
about 1.1 ms a card):

| | Card 0 | Card 1 |
|---|--:|--:|
| **Issuing reads, moves and copies** | **15.6** | **16.7** |
| Waiting for the kernels (`compute_us`, `packed_us`) | 7.5 | 7.7 |
| Waiting for a free input slot: the kernels are behind (`slots_us`) | 4.4 | 4.4 |
| Waiting for the writer | 3.5 | 3.5 |
| Copying and rearranging in L1 | 3.2 | 3.1 |
| Launches, credits, trace fetch (`control_us`) | 3.1 | 3.1 |
| Waiting for memory (`land_us`, `room_us`) | 1.3 | 1.3 |
| In no stamp (`rest_us`) | 6.6 | 6.5 |

The barrier between ops costs 2.2 ms a card besides (`1798399037`), waiting for slower units not counted.

## What it says

1. **Many small ops.** The hyper-connections are half of all ops. Their fused kernels (`hyper_write_norm`,
   `hyper_read_mix`) run only from 32 rows (`SLICED_ROWS` in [`hyper.rs`](../hyper.rs)), so a pass of three rows is
   composed of small ops.
2. **Requests, not bandwidth.** Card 0 reads and writes 4.50 GB in 45.7 ms, 8.8 ms' worth at 512 GB/s. Memory is waited for
   1.3 ms a card, while issuing requests takes 16. A read inside a
   gather record costs about 300 cycles, an indexed one about 1,080, an L1 move 360. A bare loop issues a read in 90-105
   ([probe](../../../../../docs/learnings/performance-log.md#read-loop-probe-what-the-interpreter-costs-per-read-entry-2026-10-13-card-0)).
   At 100 cycles for every request a pass would be at most 11-12 ms shorter. That is a ceiling: part of the cost may be
   units competing for the same memory.
3. **Uneven deals.** Units are idle 62% of the time: 40% because the op gave them nothing, 21% because they finished
   before the slowest unit. The ops one unit holds up most, card 0, ms a pass:

   | Op | Ops | Slowest unit | Median unit | Slowest is |
   |---|--:|--:|--:|---|
   | The hyper-connection norm's statistic | 43 | 2.37 | 0.31 | always unit 0 |
   | Expert products (`matmul_routed` + two `float_matmul`) | 20 | 3.02 | 1.62 | mostly unit 3 |
   | The router's softmax and top-k | 20 | 1.41 | 0.11 | always unit 0 |
   | DeltaNet's masks and rule | 14 | 1.46 | 0.73 | always unit 0 |
   | DeltaNet's convolution and decay | 15 | 1.01 | 0.33 | always unit 0 |

4. **The arithmetic units hardly work.** The FPU is busy 2% of the time the units have a share of an op, all arithmetic
   7%, the packer 1% (`1798395019`, `1798397683`).
5. **Values go through memory.** A quarter of card 0's traffic is values the pass itself wrote and read back (1.08 of
   4.50 GB).

These costs overlap: a fused kernel also removes requests and barriers. Do not add their savings.
[improvements.md](improvements.md) lists what could be done about them.

## The profile

`round/card0` and `round/card1` hold the `Round` trace, and on card 1 the `Guess` trace, of run `1798394208`: every op,
450 replays, with the model's sections. Read it with the usual tool:

```bash
cargo xtask profile show crates/tt-models/src/qwen4/benchmarks/round --chip card0
cargo xtask profile top crates/tt-models/src/qwen4/benchmarks/round --chip card1 --trace Round --by section
```

It is a cut of the full profile: `ops.tsv`, `waits.tsv` and `replays.tsv`, without some columns, so that a file stays
under the commit hook's 500 KB. The other files (each unit, channel and counter) are not committed. Sections keep one
pair of ops on card 0 from fusing: 1,403 ops against 1,402, the time the same within 0.1 ms.

| Run | Adds |
|---|---|
| `1798393586` | the default profile |
| `1798394208` | `TT_SECTIONS=1` |
| `1798397069` | `TT_PROFILE_ENTRIES=1` |
| `1798396351`, `1798399037` | `TT_PROFILE_DETAIL=pipeline`, `release` |
| `1798395019`, `1798395674`, `1798397683`, `1798398336` | `TT_PROFILE_COUNTERS=compute`, `noc`, `pack`, `unpack` |

## Measuring again

A new measurement replaces this one, here and in `round/`. Its history goes to the
[performance log](../../../../../docs/learnings/performance-log.md). Both cards are needed; leave `--profile` and
`TT_SECTIONS` out for the speeds.

```bash
TT_SECTIONS=1 TT_GEN_GUESS=1 TT_GEN_MAX_LEN=4096 TT_GEN_CHUNKS=64 TT_GEN_PREFIXES= TT_GEN_STEPS= TT_GEN_PREFILLS=1 \
  TT_GEN_PREFILL_LEN=64 TT_GEN_SAMPLES=1 TT_GEN_NEW=128 \
  cargo xtask bench --release --profile --timeout-secs 5400 \
  --filter silicon_bench_models::qwen4_pipeline_generation_on_cards

# Cut a run to the committed files and columns.
run=<run id>; out=crates/tt-models/src/qwen4/benchmarks/round
for card in card0 card1; do for file in ops waits replays; do
  tsv=$out/$card/$file.tsv; cols=$(head -1 $tsv | tr '\t' ',')
  cut() { cargo xtask profile rows $run $file --chip $card --trace $1 --cols $cols --all --tsv; }
  cut Round > $tsv.new
  if [ $card = card1 ]; then cut Guess | tail -n +2 >> $tsv.new; fi
  mv $tsv.new $tsv
done; done
```
