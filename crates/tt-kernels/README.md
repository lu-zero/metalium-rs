# tt-kernels

Tensix kernels and everything on the host that runs them: the instruction streams for the three compute roles (unpack
on T0, math on T1, pack on T2), the L1 planner, the chip session, tensors in GDDR, traces, and moves between chips.

Shippable. Depends on `tt-isa`, `tt-device`, `tt-layout` and `tt-kmd`, never on the simulator or a firmware image: the
caller passes the images in. `burn-tt` is its main user.

```rust
let mut s = Session::open_card(0, ROLES, TileChoice::All)?;   // resets the tiles, starts the roles
s.enable_dram(DM_B.1, DM_NC.1)?;                              // the movers' images; GDDR ops need both
let a = s.upload(&x, m, k)?;
let c = s.matmul_dram(&a, &b, /* ... */)?;
let host = s.download(&c)?;
```

How it works, by subject: [streaming dataflow](../../docs/learnings/streaming-dataflow-architecture.md) (the packet a
GDDR op becomes), [matmul](../../docs/guide/matmul.md), [attention](../../docs/guide/attention.md), [storage
formats](../../docs/guide/storage-formats.md), [traced execution](../../docs/guide/traced-execution.md), [L1
residency](../../docs/guide/l1-residency.md), [kernel fusion](../../docs/guide/kernel-fusion.md),
[multi-card](../../docs/guide/multi-card.md). To add a kernel, follow [adding an
op](../../docs/guide/adding-an-op.md).

## Modules

**Running work**

| Module | Holds |
|---|---|
| `session` | `Session<T>` owns a chip: bring-up, reset, the queue, GDDR ops, captures and replays, recovery. `TileChoice::{Exactly, First, Count, All, ..}` picks its tiles; one *unit* (three roles, two movers) runs on each |
| `runtime` | `Kernel` (three role programs and a `Schedule`), `Resident` (roles left running between kernels) |
| `dm` | `DataMover`: lists for the B (reader) and NC (writer) movers, checked before they are written; `check_pair` |
| `program_cache` | the host's mirror of each tile's resident programs: exact-word keys, holds for traces, LRU |
| `l1` | `Requirements`: a kernel declares buffers, lifetimes and semaphores, and `plan` places them; `check` verifies a plan independently |
| `channel`, `code`, `loops`, `kind` | credits between tiles; a role program with its loops, and its fused form; element-wise op ids |

**Tensors and storage**

| Module | Holds |
|---|---|
| `tensor` | `DramTensor` (rows and columns of 32x32 tiles interleaved over the GDDR channels), `DramAlloc`, jobs, block planning and measuring |
| `bf16`, `fp16`, `bfp` | two-byte and block-float tensors, separate types so none enters an F32 transfer by accident |
| `index`, `block_cache`, `route` | row selects and scatters by an index on the card; a KV cache laid by block; a mixture of experts' route table |
| `adc_copy`, `local_movement` | bit-preserving copies by the unpacker's counters, and L1 to L1 by T0 (silicon only). Explicit APIs; Burn does not route to them |

**Operations**

| Module | Holds |
|---|---|
| `tile_op` | the tile-generic op: a domain, tile maps, a body and a deal, lowered to jobs by passes (`distribute`, `lower`, `allocate`, `channels`, `dst`, `ahead`, `reuse`, `multicast`). Matmul, reductions and the SFPU ops are built on it |
| `matmul`, `matmul_order`, `datapath` | the Matrix Unit: `Fidelity`, `SrcRoute`, `Src` staging; accumulation order read off the instruction stream; unpacker and packer setup |
| `sfpu` | SFPU programs and their host interpreter (`interp`): element-wise, reductions, scans, rounding, sort, top-k, chains |
| `attention`, `attention_bounded`, `chosen_attention`, `softmax` | attention as one op, for steps, chunks and chosen keys; long softmax rows |
| `delta_rule`, `delta_blocks`, `causal_conv` | Gated DeltaNet's recurrence and convolution |
| `moe_fused`, `hyper_fused`, `sandwich`, `wide_top_k` | fused stages of mixture-of-experts and residual blocks; wide top-k |
| `fpu`, `matrix_eltwise`, `prng` | opt-in reduced-precision pooling and element-wise ops; seeded random numbers |

**Traces and startup**

| Module | Holds |
|---|---|
| `trace`, `barriers`, `graph`, `residency` | the captured streams; which barriers the data needs; the graph of a capture; what stays in L1 |
| `cache`, `shortlist`, `plan_store`, `startup` | what is kept on disk between processes; where startup time goes |
| `profile`, `profile_mode` | device timestamps, and the profile mode ([profiling](../../docs/learnings/profiling.md)) |

**Several chips**

| Module | Holds |
|---|---|
| `link`, `mesh` | moves over Ethernet; two cards, or a ring of more, as one mesh |
| `shard`, `mesh_trace` | `Fabric`: a matmul split along its columns over cabled chips, and its traces |

`atomics` and `source_banks` are guarded runners for diagnostics. Most feature modules add their own `impl Session`
block.

## Rules

- **Open a chip through `Session`.** It asks the ARC for the grid before it touches a tile, refuses a tile the chip
  lacks, registers the driver's cleanup write, and resets cores, backend and per-thread state. Accessing a harvested
  tile hangs the NoC and can reboot the host; state left in `Config` or `Dst` leaks into the next run.
- **Kernels never name an address in `tt_isa::l1::DATA`.** Declare it through `l1::Requirements`. A kernel that does
  not fit is a planning error, never an overlap.
- **A job's result must not depend on its tile.** Ops are dealt over units, and every deal, depth and tile count must
  give the same bits under the reference contract.
- **Declare padding.** Tiles past a tensor's edge are undefined unless its `Pad` says otherwise. Repairing a view does
  not change its parent's claim.
- **State survives.** Silicon keeps `Dst`, `Config` and mailboxes between programs and processes, so set everything a
  program reads and write whole descriptors.
- Encoder `unwrap`s in the builders mark bugs in this crate. Failures on the device come back as `RunError` or
  `TensorError`; after one the session restarts the tile, and earlier traces are stale (`Session::broken` if the
  restart failed).
- Any change to this crate's or `tt-isa`'s sources misses the measured-block and plan caches once, so the next model
  build is slower.
- `TT_*` variables read here are listed in [configuration](../../docs/guide/configuration.md).

## Test

```bash
cargo test -p tt-kernels
```

These run on the host: the planner, record expansion, dealing, matmul planning, SFPU programs through the interpreter,
and golden job lists (`golden/`; re-bless with `TT_BLESS=1` only for an intended change). Gates that run kernels are
in [`tt-tests`](../tt-tests/README.md), on ttsim and on silicon.
