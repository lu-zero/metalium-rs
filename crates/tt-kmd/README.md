# tt-kmd

The silicon `Transport`: one Blackhole card through `/dev/tenstorrent/N` and Tenstorrent's kernel driver (the
`tenstorrent` module, ioctl API version 2). Shippable; depends on `tt-isa`, `tt-device` and `libc`.

## What it provides

| Item | What it does |
|---|---|
| `Kmd::open(index)`, `Kmd::enumerate()` | Open a card, refusing a driver whose API version is not `PINNED_API_VERSION`; list the cards |
| `Kmd::lock_card` | The driver lock (`SESSION_LOCK`) that gives a card one owner across processes |
| `Kmd::allocate_tlb`, `free_tlb` | Windows, which the driver shares out between processes |
| `Kmd::pin_host` | Host memory the card's movers reach themselves (`host::HostBuffer`): DMA without the host's slow uncached copies. Its slices are `unsafe`: the card must have no DMA under way in them. Memory the driver will not unpin is reported and stays mapped |
| `Kmd::set_cleanup_write`, `CleanupWrite` | A NoC write the driver makes when the descriptor closes, however the process ends. It holds a tile's cores in reset after a crash. `CleanupWrite` has its own descriptor and maps no BAR, so one an extra tile is cheap |
| `Kmd::telemetry` | The driver's sysfs attributes |
| `auto_reset_timeout()` | The driver's ARC watchdog setting |
| `abi`, `ioctl`, `mapping` | The ioctl structures, the calls, the BAR mappings |

`examples/link_seq.rs` reads the Ethernet links' sequence numbers; `cargo xtask card-reset` runs it after a reset.

The `dev-lock` feature (enabled by `tt-tests`, never by a shipped crate) refuses to open a card other than the one a
shared host's lock script granted in `TT_LOCK_CARD`.

## Test

```bash
cargo xtask fetch-kmd     # vendor/ioctl.h at the pinned tag
cargo test -p tt-kmd
```

`tests/abi_layout.rs` compiles the real `ioctl.h` and compares every size and offset with `abi.rs`; without the header or
a C compiler it skips and says so. The bindings are written by hand because the ABI needs two guards that generated ones
do not give: a header pinned by hash, and a version check against the module that is loaded. Everything that talks to a
card runs through `cargo xtask silicon`.

## Rules

- **`Transport::tick` does nothing here.** Give polls a wall-clock budget, not simulated cycles.
- **The card keeps its state.** L1, `Dst` and running cores survive from the last process. `tt_kernels::session` resets
  its tiles; other code must do so itself.
- **Register a cleanup write only after reading the grid.** Aimed at a fused-off tile, it hangs the NoC on every close.
- **Do not open the node with `O_APPEND`.** The driver reads that flag as a power policy that leaves the Tensix array
  clock-gated until each feature is asked for.
- **The watchdog is not the fix for a hang.** With a nonzero `auto_reset_timeout`, a hung NoC becomes a chip reset that
  drops the PCIe link. Find the access that hangs.
- `GET_HARVESTING` is a stub in the pinned driver. The grid comes from `tt_device::Device::tensix_grid`.

More: [silicon-operating-notes.md](../../docs/learnings/silicon-operating-notes.md).
