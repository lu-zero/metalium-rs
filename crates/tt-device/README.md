# tt-device

Host access to one Blackhole chip, written against the `Transport` trait, so that the simulator (`tt-ttsim`), a card
(`tt-kmd`) and the planning dummy (`tt-dummy`) share one code path. `#![forbid(unsafe_code)]`; depends only on `tt-isa`.

## What it provides

| Item | What it does |
|---|---|
| `Transport` | Access to the BARs and config space, window programming, `tick`, `is_simulated` |
| `Device<T>` | Owns a transport. `open` checks that the chip is a Blackhole; `traffic()` counts PCIe bytes and calls |
| `Window`, `tlb` | The 210 PCIe windows. Dropping a `Window` returns it; window 201 is the driver's and is never handed out |
| `read`, `write`, `l1_read`, `l1_write` | Transfers of any length, split at window boundaries |
| `write_fenced`, `l1_write_fenced`, `eth_write_fenced`, `FencedWrite` | Writes that have landed when they return |
| `PowerPolicy` | `Busy` (default): opening raises the chip's clocks and dropping lowers them. `Manual`: call `set_busy` before compute |
| `telemetry` | The ARC's table: `chip_telemetry`, and `tensix_grid`, the tiles this chip really has |
| `core_control` | Loading, starting, stopping and parking the RISC-V cores; their status words and `pc` snapshots |
| `dram`, `ethernet` | GDDR channels by `DramRange`; Ethernet tiles, link state, RISCV E1 |
| `arc_msg`, `trace` | Messages to the ARC; a tile's timestamper buffer (whole 16-byte events inside L1, anything else is refused) and cycle counter |

## Test

```bash
cargo test -p tt-device
```

These are unit tests on a fake transport. Gates that need a device are in `tt-tests`, because this crate must not depend
on the simulator.

## Rules

- **Read the grid before touching a Tensix tile.** Nothing answers at a fused-off tile, so the NoC hangs, and the reset
  that recovers it drops the PCIe link. `probe_tile` and `discover_tiles` are not safe on coordinates you are unsure of.
- **A plain write is posted.** It can still be in flight when `write` returns, and any agent other than the host may see
  the old bytes. Use a fenced write when a core or a link will read them next.
- **One `Device` a chip.** The power state is chip-wide and not reference-counted.
- **At idle clocks the Matrix Unit reads `Src` unreliably**
  ([row 48](../../docs/learnings/ttsim-divergence.md)), so `Manual` callers must raise the chip themselves.
- **Local data RAM** (`0xFFB1_4000..0xFFB1_E000`) does not answer while its core is in reset, which hangs the NoC. Plain
  reads and writes refuse it; `local_ram_read` and `local_ram_write` check the core first.

More: [silicon-operating-notes.md](../../docs/learnings/silicon-operating-notes.md).
