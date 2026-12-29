# Architecture

How a Burn call becomes Tensix instructions on a Blackhole card, and why each layer has the shape it has. Read this
first; every section links to the document that has the details.

## The design in one page

A Blackhole card is a grid of small computers with a fast memory beside them. Each Tensix tile has 1,536 KiB of L1,
five small RISC-V cores and a coprocessor that computes on 32x32 tiles of numbers. Eight GDDR6 channels hold 32 GiB,
reached over two networks on chip. PCIe is slow beside either, so four decisions follow:

1. **Tensors live in GDDR.** A tensor is uploaded once. Ops read and write it on the card, and what crosses PCIe for an
   op is descriptions, not data.
2. **Three pipelines overlap on every tile.** One core reads GDDR, three cores run the coprocessor, one core writes GDDR.
   They hand batches to each other through credits in L1.
3. **The host plans; the card executes.** The host decides blocking, placement and order, and sends short records. The
   firmware expands and checks them, and knows nothing about tensors or models.
4. **Repeated work is captured.** A trace stores a whole step's commands in GDDR; replaying it costs the host one entry
   a tile.

The stack is native Rust from the kernel driver up: no TT-Metalium, no C++ runtime. The specification's C models and the
ttsim simulator are test oracles only. Rust earns its place in the hazards it encodes: a wrong access can hang the
network on chip and take the host down with it, so the APIs make such accesses inexpressible or refuse them by name.

## Crates

```text
tt-mnist   tt-models   tt-serve          applications
      \        |        /
           burn-tt                       Burn backend: routing, storage, server thread, fusion, traces
              |
          tt-kernels                     ops, planning, program cache, traces, meshes
         /    |     \
 tt-layout  tt-kmd   tt-firmware-images  tilize | the driver | the embedded firmware
         \    |     /
          tt-device                      one chip over a Transport
              |
           tt-isa                        encodings, registers, protocols (no_std, shared with the firmware)
```

| Crate | Owns | Must not |
|---|---|---|
| `tt-isa` | Everything host and firmware must agree on: instruction encodings, register maps, the L1 map, mailboxes, the movers' protocol | Depend on anything, or use `std` |
| `tt-device` | `Device<T: Transport>`: windows, checked reads and writes, core reset, telemetry | Know which transport it has |
| `tt-kmd` | The silicon `Transport`, through `/dev/tenstorrent/N` | |
| `tt-layout` | Row-major to tile layout on the host, and back | Compute |
| `tt-firmware` | The programs of the RISC-V cores, in a workspace of their own | Do arithmetic on tensors |
| `tt-firmware-images` | Builds, checks and embeds those programs | |
| `tt-kernels` | Every op's kernel, `Session`, planning, traces, meshes | Know about Burn |
| `burn-tt` | Burn's operations over `tt-kernels` | Fall back to the host for arithmetic |
| `tt-ttsim`, `tt-ttsim-sys` | The simulator's `Transport` | Reach a shipped crate |
| `tt-dummy` | A `Transport` that executes nothing, for planning without a card | Reach a shipped crate |
| `tt-quant` | Offline quantization of a model's matrices to BFP8, BFP4 and BFP2; a card can compute its large products | Reach a shipped crate |
| `tt-tests`, `burn-tt-conformance` | The gates; Burn's own backend tests | Reach a shipped crate |

`xtask/src/ship.rs` lists every workspace crate as `SHIPPABLE` or `DEV_ONLY`, and CI enforces two boundaries:
`cargo xtask check-no-sim-in-ship` (no shipped crate depends on the simulator, on a dev-only feature or, `tt-mnist` apart,
on burn-flex, the CPU backend the gates compare against) and `check-no-flex-in-backend` (`burn-tt` never depends on
burn-flex, its tests included).

## One tile, five cores

| Core | Role | Firmware image |
|---|---|---|
| B | **Reader.** Moves GDDR to L1 on NoC #0, expands records, starts the roles and the writer, runs barriers and traces | `dm_b` |
| T0 | **Unpack.** Pushes the instructions that move tiles from L1 into the coprocessor's `SrcA`, `SrcB` or `Dst` registers | `role_t0` |
| T1 | **Math.** Pushes Matrix Unit (FPU) and Vector Unit (SFPU) instructions | `role_t1` |
| T2 | **Pack.** Pushes the instructions that move `Dst` back to L1 | `role_t2` |
| NC | **Writer.** Moves L1 to GDDR on NoC #1, and to other tiles' L1 | `dm_nc` |

- **The coprocessor fetches nothing.** Every Tensix instruction is pushed by a T core, so a "kernel" is three streams of
  instruction words built on the host, one a role. The role firmware pushes words and does not interpret them.
- **Reader and writer are separate** because the two directions then never share a request initiator or a network.
  `tt_isa::dm::Mover::permits` is the one table of what each may run: the host checks lists against it and each image
  compiles in only its own half.
- **No arithmetic on the movers.** They copy, tilize and expand. The image build refuses floating-point instructions.
- **An endpoint of a GDDR channel belongs to one NoC** (`tt_isa::dram::DramChannel::owns`). Both NoCs issuing to one
  endpoint can drop requests and hang the chip.

Ethernet tiles have two cores. **E0** runs Tenstorrent's link firmware, and nothing here resets, loads or writes it.
**E1** runs our `eth_e1`, which moves data between cards ([multi-card.md](multi-card.md)).

## The life of an op

Take `a.matmul(b)` on two resident tensors:

1. **Burn.** `Tt` is `burn_fusion::Fusion<TtBackend>`: ops collect in a stream so that fusers can join them
   ([kernel-fusion.md](kernel-fusion.md)). `TtBackend`'s methods are generated from Burn's traits by
   `cargo xtask gen-burn-ops`. A method with a native implementation is listed in `OVERRIDDEN` in
   `xtask/src/gen_burn.rs`; the others keep Burn's default, which composes native ones, or fail by name.
2. **The device's thread.** The op is sent to the thread that owns the card and returns at once. That thread runs an
   `Engine`: `KmdEngine` for a card, `MeshEngine` or a tensor-parallel engine for several. Hardware is created and used
   on one thread, so a `!Send` simulator can serve `Send + Sync` tensors. A failure is reported where a result is next
   waited for.
3. **`Session`.** `tt_kernels::session::Session` holds the card's units (one a compute tile), the GDDR allocator and the
   program caches. It refills padding if the op needs that, chooses the blocking and deals jobs to units.
4. **Planning.** A kernel declares the buffers, circular buffers and semaphores it needs as `l1::Requirements`, and never
   names an L1 address. The planner places them; `check` verifies the plan independently. Fusing two kernels merges
   their requirements, so they cannot collide.
5. **Programs.** Role programs are built with `tt_isa` encoders and `sfpu::Program`. Each tile keeps many of them in its
   program cache, keyed by their words. A program in the cache costs nothing to run again.
6. **Records.** Each unit gets a list of 32-byte entries: "gather these tiles", "run these programs", "scatter those".
   One record stands for many moves, and `dm::record::expand` is the same code on the host and on the tile.
7. **The tile.** B reads a batch and grants an input credit; the roles unpack, compute, pack and grant an output credit;
   NC writes the batch and releases its slot. Batches overlap at a depth of up to two.
   ([Streaming architecture](../learnings/streaming-dataflow-architecture.md).)
8. **Ordering.** An op that reads another's output waits on a cross-tile barrier made of NoC atomics. Queued ops run
   without the host.

GDDR compute has one scheduler, `Session::enable_dram(b, nc)`. Nothing falls back to a second path: work that cannot
form such a region is refused by name.

**Traces.** Between `begin_trace` and `end_trace`, the session records what it queues. `replay` then sends one `CALL`
entry a tile, and the movers stream the rest from GDDR. A trace pins what it reads, writes and runs; a reset makes it
stale. See [traced-execution.md](traced-execution.md).

**Role programs as code.** T1's longer programs are emitted as `.ttinsn`: RISC-V words that *are* Tensix pushes, which
the core executes instead of copying. That code never passes the build's instruction gate, so
`tt_isa::ttinsn::validate` is its gate, and only `code::Code::fused` may make it. `TT_TTINSN=0` turns it off.

## Memory

**GDDR.** Eight channels of 4 GiB. A tensor is a grid of 32x32 tiles, interleaved over the channels so that many units
read in parallel. A tile's slot is 4,160 bytes in FP32 and 2,112 in BF16; block-float slots are smaller
([storage-formats.md](storage-formats.md)). A tensor knows what its padding holds (`tensor::Pad`) and each op declares
what it needs and leaves (`OpPadding`), because the hardware computes whole tiles and a sum would include whatever lies
past the edge.

**L1.** `tt_isa::l1::REGIONS` is the whole map, checked at compile time to be ordered and disjoint:

| Region | From | Size | Holds |
|---|--:|--:|---|
| B's reset vector | `0x0_0000` | 16 B | A jump to B's image (its reset address is hardwired) |
| The ARC's counter | `0x0_0010` | 16 B | Nothing of ours: the ARC firmware writes a word here at any time |
| Firmware images | `0x0_0020` | 80 KiB | B, the three roles, NC's jump stub |
| Mover | `0x1_3F00` | 24 KiB | B's list ring, transpose scratch, trace chunks |
| NC image | `0x1_A000` | 24 KiB | The writer |
| `DATA` | `0x2_0000` | 896 KiB | Every kernel's operands, results and circular buffers |
| Capture-only | `0x10_0000` | 88 KiB | Extra room that only a trace's plan may use |
| Program slots | `0x11_6000` | 128 KiB | Four slots for programs too large to cache |
| Mailboxes | `0x13_6000` | 40 KiB | Descriptors, status words, credits, NC's list ring |
| Trace buffer | `0x14_0000` | 16 KiB | Timestamps |
| Program cache | `0x14_4000` | 240 KiB | Resident role programs |

A mover list may name only `DATA`, the capture-only arena and the program slots (`l1::LISTED`), and the card checks that.
Tensors that a trace keeps in L1 between ops: [l1-residency.md](l1-residency.md).

**Mailboxes** are the contract between host and firmware (`tt_isa::mailbox`, `tt_isa::dm`). Silicon keeps L1 and the
coprocessor's configuration between programs *and between processes*, so the host writes whole descriptors, never single
fields: a field left out is the previous run's.

## Numbers

Two numeric contracts exist, both deterministic
([ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md)):

- **Reference** (`burn-tt`'s default): bit for bit what the specification's models compute. A schedule may choose only
  among bit-equivalent options ([ADR 0005](../adr/0005-every-op-has-a-numeric-contract-schedules-choose-only-among-bit-equivalent-options.md)).
- **Performance** (for inference; `TT_NUMERICS=performance`): lower precision and freer schedules, held to the base
  model's accuracy instead ([ADR 0008](../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)).

Tolerances are never guessed. An expected value comes from a port of the specification's arithmetic
(`tt_isa::numerics`, checked against the C original) or from the SFPU interpreter (`tt_kernels::sfpu::interp`), and an
approximation's bound is derived beside its gate. The hardware is not IEEE: it flushes subnormals, has its own NaNs, and
`SFPMAD` is not an IEEE fused multiply-add.

## Simulator and silicon

The same `Device<T>` code runs on both; only the `Transport` differs.

| | ttsim | A card |
|---|---|---|
| Good for | Correctness of encodings, kernels, records and firmware, before a card sees them | Everything, and all timing |
| Grid | 140 tiles | 120 at most: two columns are fused off, and *which* is read from the ARC |
| A bad access | Ends the process (`_Exit`), so gates run in `fork_scope` children | Can hang the NoC and reboot the host |
| State at start | Zeroed | Whatever the last program left |
| Runs under | `cargo test` | `cargo xtask silicon`, one process a test, never plain `cargo test` |

Three habits follow. Ask the chip for its grid before touching a tile (`Device::tensix_grid`). Run a risky instruction on
ttsim before silicon. Do not take a simulator pass as proof about the card:
[ttsim-divergence.md](../learnings/ttsim-divergence.md) lists the differences, and
[silicon-operating-notes.md](../learnings/silicon-operating-notes.md) what the cards taught. Which gate runs where is in
[test-tiers.md](../learnings/test-tiers.md).

Session bring-up has a fixed order, for the same reasons: read the grid, refuse tiles the chip lacks, register the
driver's crash-cleanup write, then reset the tiles.

## Hazards in the types

Examples of what the API rules out, to follow when adding to it:

- `Banks<A, B>`: reading a `Src` bank before it is loaded, or releasing it twice, does not compile.
- `PushesTo<Th>`: a T core pushing to another thread's buffer (which hangs the core) does not compile.
- `grid::Tensix`: a value only the chip's telemetry can produce, needed to ask whether a tile exists.
- `Device::read` and `write` refuse the local-RAM aperture; `local_ram_read` first checks that the core is out of reset.
- `backend::write_word` refuses the register that would clear the whole configuration.
- A `Window` returns itself to the pool when dropped, and is refused by another `Device`.

Instructions, features and what is deliberately left out: [isa-coverage.md](../learnings/isa-coverage.md).

## Where to go next

| To | Read |
|---|---|
| Add or change an op | [adding-an-op.md](adding-an-op.md), [burn-op-notes.md](burn-op-notes.md) |
| Understand a product's cost | [matmul.md](matmul.md), [attention.md](attention.md), [mixture-of-experts.md](mixture-of-experts.md) |
| Find a setting | [configuration.md](configuration.md) |
| Find where time goes | [profiling.md](../learnings/profiling.md) |
| Learn why the compiler below Burn is built as it is | [dataflow-compiler.md](../learnings/dataflow-compiler.md) |
| See what was tried and dropped | [failed-approaches.md](../learnings/failed-approaches.md) |
