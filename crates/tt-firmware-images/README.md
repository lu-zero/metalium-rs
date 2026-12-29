# tt-firmware-images

The baby RISC-V firmware, built from `crates/tt-firmware`, checked, and embedded as byte arrays. Shippable, `no_std`,
depends only on `tt-isa`. A backend takes its images from here, never from the test harness.

## Exports

`Image` is `(Core, &[u8], load address)`. `entry(name)` gives an image's linked entry point, so that a test can hold it
to the address it is loaded at.

| Item | What it is |
|---|---|
| `ROLES` | The unpack, math and pack runners, each in its slot of `tt_isa::l1::roles` |
| `DM_B`, `DM_NC` | The reader and the writer. `Session::enable_dram` takes both |
| `ETH_E1` | The Ethernet tile's mover, loaded at `tt_isa::eth::E1_IMAGE` |
| `GUARDED_ROLES` | Role runners with a deadline on blocking instructions, for the gates in `tt_kernels::atomics` |
| `CORPUS`, `CORPUS_T0` | One-thread program runners for the simulator (T1) and for silicon (T0) |
| `HEARTBEAT`, `SFPU_MUL`, `PRNG_SEED`, `NC_PROBE`, `NOC_PROBE_B`, `READ_LOOP_B`, `TAG_SEARCH_B`, `ICACHE_*` | Probe images for single gates |

What each program does is in the [tt-firmware README](../tt-firmware/README.md).

## Build

`build.rs` runs a nested `cargo build --release` in `crates/tt-firmware`, with its own target directory and the parent's
Cargo settings removed, then extracts and disassembles each image with `llvm-objcopy` and `llvm-objdump`. It needs the
`riscv32im-unknown-none-elf` target and the `llvm-tools` component; `rust-toolchain.toml` lists both.

| Feature | What it does |
|---|---|
| `profile` | Images that can stamp their work, for the profile mode, and two probe images |
| `ttinsn-experiment` | The `.ttinsn` experiment image |

## Rules

- **The instruction check is a correctness gate.** These cores have no illegal-instruction trap, so `build.rs` fails on
  anything they lack or get wrong: compressed instructions, `lr` and `sc`, every floating-point instruction, `fence.i`,
  `pause` and unlisted `fence` orderings, `ebreak`, `ecall` and `unimp` (none of them ends a program here), data directives
  in code, and whatever the disassembler cannot decode. No image contains `ebreak`, `ecall` or `unimp` to show they are
  caught, so each build first runs the check on their encodings (`check_the_gate`).
- The check cannot see code written at run time. `tt_isa::ttinsn::validate` is the gate for that.
- Rebuilds follow each source file of `tt-firmware` and `tt-isa`. A firmware edit that does not rebuild is a bug here.
