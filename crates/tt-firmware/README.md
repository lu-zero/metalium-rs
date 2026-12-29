# tt-firmware

Bare-metal Rust for Blackhole's baby RISC-V cores (`riscv32im-unknown-none-elf`): the programs that run on every compute
tile and on the Ethernet tiles. It is a **separate workspace**, excluded from the host's, so that `cargo build` at the root
does not try to build it for the host. You rarely build it by hand: `crates/tt-firmware-images/build.rs` builds, checks and
embeds the images.

What the cores do together is described in [architecture.md](../../docs/guide/architecture.md) and
[streaming-dataflow-architecture.md](../../docs/learnings/streaming-dataflow-architecture.md).

## The images a session runs

| Binary | Core | Link script | Purpose |
|---|---|---|---|
| `dm_b` | B | `link_b.x` | The reader. Runs lists and traces: GDDR to L1, op records expanded on the tile, padding fills, tilizes, moves to and from host memory, barriers, and the launches of the roles and of NC. It never writes GDDR |
| `dm_nc` | NC | `link_nc.x` | The writer. L1 to GDDR on NoC #1, writes and multicasts to other tiles' L1, and the credits that order them |
| `role_t0`, `role_t1`, `role_t2` | T0, T1, T2 | `link_role_t<n>.x` | Unpack, math and pack: push the Tensix words they are pointed at, with block repeats and run-time arguments |
| `eth_e1` | E1 of an Ethernet tile | `link_e1.x` | Moves data between cards (`tt_isa::eth::mover`) |

`dm_b` and `dm_nc` are one source, `src/mover.rs` and the files of `src/mover/` it includes, compiled twice.
`tt_isa::dm::Mover::permits` says which entries each may run; the other direction is compiled out, and an entry of it is
refused by the host and again by the tile.

The role images sit in slots of `tt_isa::l1::roles::SLOT` bytes and are reached through reset-PC overrides, which leaves
the rest of the image area to B, whose entry point is hardwired to L1 address 0. `build.rs` generates `link_b.x` and
`link_role_t<n>.x` from the constants in `tt-isa`, so an image that outgrows its room does not link.
`cargo xtask fw-size` prints each image's size and the room left.

## Test and probe images

`corpus` and `corpus_t0` run one instruction stream on T1 (for ttsim) or T0 (for silicon). `guarded_t0..2` are role
runners whose blocking instructions have a deadline. `heartbeat`, `sfpu_mul`, `prng_seed`, `nc_probe`, `noc_probe_b`,
`read_loop_b`, `tag_search_b` and `icache_*` each answer one question about the hardware; the top of each file says which
gate loads it. No session loads any of these.

## Library

| Module | Contents |
|---|---|
| `lib.rs` | Entry, stack, `.bss`; status, heartbeat and panic words |
| `noc`, `cfg`, `tensix` | NIU access, configuration, pushes |
| `cell` | `LocalCell`, a global of one core |
| `corpus` | The body shared by every program runner: guarded runs (`corpus/guarded.rs`), headers and arguments (`program.rs`), the push loop (`pusher.rs`), a profile image's sums (`totals.rs`) |
| `dataflow` | Streamed role programs: waiting for credits, granting them |
| `fused` | Calls the `.ttinsn` code the host wrote, after invalidating the core's instruction cache once a run |
| `ttinsn` | `.ttinsn` emission at run time, for the experiment image |

## Build and lint by hand

```bash
cargo build --release --manifest-path crates/tt-firmware/Cargo.toml
cargo clippy --manifest-path crates/tt-firmware/Cargo.toml \
  --target riscv32im-unknown-none-elf --bins --lib -- -D warnings
```

Lint a change with `--features profile` as well. A change to `mover.rs` or `mover/` also runs
`cargo test -p tt-tests --test step172_encoded_reads --test step173_mover_differential`.

| Feature | What it adds |
|---|---|
| `profile` | Code that stamps lists, entries and kernels with the tile's clock when the host asks, and the probes `counter_probe_b` and `dm_b_probe`. Without it that code is absent and a run pays nothing |
| `ttinsn-experiment` | The image `ttinsn_t1`. Never in a shipped build |

## Rules

- **No compressed instructions.** Their encoding space means `.ttinsn` here: a compressed instruction is a Tensix push.
- **A panic does not `ebreak`.** It publishes `status::PANICKED` and a code, then spins, so that the host can say why.
- **No `fence.i`.** It does nothing on these cores. Leaving reset invalidates the instruction cache.
- **Fence every poll of L1.** The data cache does not see writes by the NoC, the coprocessor or another core.
- **No arithmetic on tensors.** The image check refuses every floating-point instruction.
- **A core cannot ask which core it is** (`mhartid` reads 0). Its link script decides.
- The host writes a runner's whole descriptor before each run: L1 survives between processes, so a field left out is the
  last process's.
- `opt-level` stays 3: smaller settings make the movers and the push loop slower
  ([failed-approaches.md](../../docs/learnings/failed-approaches.md)).
