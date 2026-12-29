# Silicon operating notes

What Blackhole hardware (p150a, two cards here) does that the specification does not say, says wrongly, or says for
Wormhole only, and what the host and the driver add. Read [the first
section](#rules-that-prevent-a-hang-a-reboot-or-wrong-bits) before any low-level change.

- Where silicon and the simulator differ: [ttsim-divergence.md](ttsim-divergence.md) ("row N" below).
- Throughput work and its history: [performance-scoreboard.md](performance-scoreboard.md) and
  [performance-log.md](performance-log.md). Rates here are the ones that shape a design.
- "Spec" is `vendor/tt-isa-documentation/`. Evidence is a gate name in `crates/tt-tests/tests`; a ten-digit number is
  a `target/silicon/` run.

Contents: [rules](#rules-that-prevent-a-hang-a-reboot-or-wrong-bits) · [cards and runs](#handling-the-cards-and-runs)
· [discovery](#discovery-and-harvesting) · [power](#power-and-clocks) · [reset and leftover
state](#reset-and-what-outlives-a-program) · [NoC](#noc) · [GDDR](#gddr) · [L1 and
images](#l1-and-the-firmware-images) · [baby RISC-V](#baby-risc-v-cores) · [synchronising
units](#synchronising-the-tensix-units) · [unpackers](#unpackers-and-src) · [Matrix Unit](#dst-and-the-matrix-unit) ·
[SFPU and PRNG](#sfpu-and-prng) · [packers and formats](#packers-and-formats) · [Ethernet](#ethernet) ·
[host](#host-side) · [capacity](#capacity-of-a-card-and-of-a-capture)

## Rules that prevent a hang, a reboot or wrong bits

A NoC access that nothing answers never completes. The ARC watchdog then resets the chip, the PCIe link drops, and
with the cards passed through to a VM the **host goes down**. There is no retry: the fix is always the access.

**NoC and discovery**

1. **Never address a Tensix tile before asking the ARC which exist**, and never probe for them: probing a fused-off
   tile is the hang ([discovery](#discovery-and-harvesting)).
2. **Each GDDR endpoint belongs to one NoC.** Both NoCs on one endpoint hang the chip ([NoC](#noc)).
3. **Never touch a baby core's local RAM over the NoC while the core is in reset** ([baby
   RISC-V](#baby-risc-v-cores)).
4. **E1 issues on NoC #1 only.** NoC #0 on an Ethernet tile is base firmware's ([Ethernet](#ethernet)).
5. A GDDR-to-L1 read needs source and destination congruent mod 64; every other copy mod 16.
6. No inline write to L1 (`RequestError::InlineToL1`): Blackhole can hang on it. Only MMIO takes one.
7. Never send a hand-made mover entry to a card before seeing ttsim refuse or accept it. The card's decode cannot tell
   a harvested tile from a present one; only the host's checks can.

**One multicast at a time from a tile**, or several linked under one reservation: back to back they can jam a NoC
until a reset ([a multicast that never ends](#a-multicast-that-never-ends)).

**Instructions and kernels**

8. An unverified or Wormhole-only encoding runs on ttsim first (or its refusal is recorded), then alone in an isolated
   gate. `0x43000007`, the Wormhole `UNPACR_NOP` handover, reboots the host ([unpackers](#unpackers-and-src)).
9. Do not arm the L1 tag search accelerator: the triggering load hangs the core and the block stays armed across
   resets (`step120_tag_search`, ignored; do not run it on silicon).
10. A polling loop on the Sync Unit's semaphore window must consume each load before the next. Back-to-back raw loads
    (`PollMode::Full`) hang; `PollMode::Light` is the default ([synchronising](#synchronising-the-tensix-units)).
11. A blocking atomic (`ATCAS`, `ATINCGETPTR`) must never wait for another Tensix thread: it occupies the Scalar Unit
    they all share.
12. A `WRCFG` that reads a GPR just stepped needs `datapath::gpr_settled` before it.
13. No `UnpackToDst` while the Matrix Unit runs, even on other `Dst` rows.
14. A kernel that unpacks to `Dst` must not clear `Dst` in its math prelude without a semaphore handing it over.

**Memory order and leftovers**

15. A host write is posted. Before another agent reads or overwrites the same place, read it back through the same
    path (`Device::l1_write_fenced`, `write_fenced`); for GDDR, through **every** port (`Device::dram_write` does).
16. Never write from the host a word that a mover or an E1 may be adding to.
17. A core that polls L1 must fence each poll: the L0 data cache is not coherent.
18. Never copy bytes no writer defined (a tile's header, its slot's pad, unread rows): silicon keeps old bytes where
    ttsim has zeros.

**Cards**

19. Reset both cards in one call ([below](#reset-both-cards-in-one-call)), and only under the lock of both.
20. One `Device` per chip: the operating point is chip-wide.

## Handling the cards and runs

- **Run gates through `cargo xtask silicon`** (options: [`xtask/README.md`](../../xtask/README.md); tiers:
  [test-tiers.md](test-tiers.md)). It runs one test a process, one at a time, and `fsync`s a log line carrying the
  `boot_id` before and after each. After a crash, the last `START` without an `END` names the test. A hard kill loses
  the journal's last minutes and unflushed file data (test binaries came back as zeros), so rebuild before trusting a
  binary that was being written.
- **Risk order for a new probe:** documented behaviour, then measured, then unverified encodings, then anything that
  can hang the NoC (one probe a session, nothing queued behind it). Put a known-good gate between risky ones. A probe
  that wedges a core becomes a checked refusal in the API, never a retry loop.
- **`auto_reset_timeout`** (driver module parameter) is the ARC watchdog. At 0 a hung NoC leaves the card wedged and
  the host alive, but nothing recovers the chip. The runner reports the value and never refuses on it.
- **Cards are shared.** On this host `/mnt/nvme/tt-lock.sh 0|1|all <cmd>` takes the lock and exports `TT_LOCK_CARD`;
  xtask runs nothing on a card without it, and under one card's lock `tt-kmd` refuses the other card. Mesh and
  two-card tests open cards 0..n whatever `--device` says, so they need `all`.
- **A session locks its card.** `Session::open_card` takes driver lock 63 (`tt_kmd::SESSION_LOCK`) before it writes
  anything. A second open fails with `CardBusy`, in the same process too: the lock belongs to the open file
  description and goes only when that closes. A raw `Kmd::open` takes no lock (`silicon_card_lock`).
- **After killing a run, reset the cards it opened.** A two-card run killed during a trace build left card 0 refusing
  every host DMA upload in later processes (`descriptor 1 did not finish (last finished: 0)`), and bring-up did not
  clear it. Prefer `--timeout-secs`; on a timeout xtask kills the test's whole process group and waits for it to go.
- **A hard-killed server's cards may serve the next one, or not.** Muse Glimmer on two cards, `kill -9` under load
  (2026-12-27): without a reset two restarts of three worked, and the third's first upload never finished
  (`descriptor 1 did not finish`, tile (1, 2)). With `tt-smi -r` of both cards after each kill nine of nine worked, one of
  them killed while it loaded: 43 s for the reset, 36 to 61 s to load, the same greedy replies. What the kill leaves
  behind was not found. The service unit and `tt-serve-switch --reset` do this ([tt-serve](../../crates/tt-serve/README.md)).
- **A process must stop its cards before it exits.** `tt-serve` once ended without waiting for the thread that owned
  them; the next seven jobs on card 0 timed out reading host memory until both cards were reset. The exit is the
  likely cause, not proven: a card may still have been reading its pinned memory. The server now joins that thread.
- **Do not wait with `pgrep -f <pattern>` or kill with `pkill -f`** from a shell whose own command line holds the
  pattern.
- **A sandbox without `/dev/tenstorrent` is not a host without cards.** Retry outside it before reporting them
  missing.
- **A new worktree needs `vendor/`** (git-ignored): copy it, or run the `cargo xtask fetch-*` tasks.

### Another process's window

All processes on a card program their TLB windows in one array in BAR0, and the driver arbitrates the indices
(`ALLOCATE_TLB`). `tt-smi -r` on one card opens the other too, takes a free index there and retargets it. A process
using an index it never claimed then reads another tile's words, usually zeros, through a window it believes it holds.
The symptom is `did not finish (last finished: 0)` on a unit whose own words say it finished.

`Device` therefore claims each window from the driver and keeps it (`Transport::arbitrates_windows`, `claim_window`).
Gate `step356_window_claims`, with a non-arbitrating control that does collide. Do not add a path that uses an
unclaimed index.

### Reset both cards in one call

Use `cargo xtask card-reset` under the lock of both cards.

- **Why.** The mesh sends on Ethernet queue 2 in TT-link mode. Every packet has an 8-bit sequence number, and a
  receiver drops an unexpected number as a duplicate *while acknowledging the number it does expect*. A card reset
  alone restarts only its own ends at 0. Everything one side then sends is dropped and taken as delivered, and the
  first exchange waits for ever.
- **Measured** after two-card traffic: card 0 then card 1 in two calls stalled 3 of 3, card 1 then card 0 3 of 3; one
  call for both was right 8 of 8, and two consecutive pairs of calls 2 of 2. Resetting a single card sets the same
  trap.
- **What the task does:** one `tt-smi -r <bdf> <bdf>`, then reads each link end's expected number
  (`crates/tt-kmd/examples/link_seq.rs`), repeating at most twice as a second pair of calls, then refuses by name.
  Under one card's lock it resets that card only and leaves the links unproven.
- **The backstop:** `Mesh::new` proves both directions of both links with a payload before any exchange
  (`LINK_PROOF_BOUND`, 250 ms) and refuses with `MeshError::LinkProof`. Gates `step396_link_bringup` and
  `silicon_link_bringup`.

### A stalled replay: what to read

`descriptor N did not finish` names only the tile the host waited on. `TT_STALL_DUMP=1` prints each timed-out tile's
mover, queue, stream, role and barrier words (`DataMover::dump_stall`), then every unit's movers and NoC interfaces
(`Session::dump_units`).

- Roles whose generation equals their acknowledgement are idle. NC with `SEQ == DONE` is not in a pair.
- If every unit's last release is below unit 0's counter, they wait at a barrier for one missing arrival: find the
  unit that stopped before it.
- B in `CREDIT_WAIT` (reason `0x28`) waits for a partner whose list may never have been queued.
- `last finished: 0` on a unit that did finish: see [another process's window](#another-processs-window).
- A long replay is one queued `CALL`. The mover advances `TRACE_PROGRESS` after each chunk, and the host's no-progress
  limit restarts only when that word moves.
- `transfer N was not acknowledged`: link state. Reset both cards before suspecting the code. It can happen without
  any tool touching the cards, after hours of single-card work.
- One unit with a request `STARTED` and not `SENT` while all others have settled: the NoC lost a flit there
  ([below](#a-multicast-that-never-ends)). Reset both cards, or every later process hangs too.
- `Mesh::diagnose` adds the exchange words and the four link ends' `expects` / `acked` / `dropped`.

### Running tt-metal after this repo's gates

- **Reset the card first.** Our E1 image stays on the Ethernet cores, and tt-metal waits for base firmware there
  (`Timed out while waiting for active ethernet core`), or opens the device and hangs silently on its first op.
- `TT_VISIBLE_DEVICES=<n>` keeps UMD off the other card. tt-metal's cluster start touches every card it can see.
- **Reset both cards afterwards**, before any mesh gate.
- Its fast dispatch leaves an 11x10 grid (110 cores) where this repository uses 12x10. The tree used here is
  `tt-metal-v077` with its own SFPI; the installed `ttnn` wheel needs an SFPI this host does not have.

## Discovery and harvesting

- **The ARC is the one tile that can be addressed knowing nothing.** It is at raw `(8, 0)`, and rows `Y < 2` are not
  translated in X, so its coordinate means the same with translation on or off. `tt_isa::arc` has a test pinning
  `ARC_Y == 0`.
- **The Tensix grid is ARC telemetry tag 34, `ENABLED_TENSIX_COL`** (`Device::tensix_grid`). Tag 4,
  `HARVESTING_STATE`, is published and always zero (row 36).
- **Read the mask by population count.** Translation remaps fused columns to the highest X, so the survivors are a
  prefix of `grid::TENSIX_COLUMNS`. Both cards read `0xfff`: 12 of 14 columns, X 15 and 16 absent.
  `from_enabled_column_mask` refuses a mask with holes.
- **At most 120 Tensix tiles are usable on any card.** Harvesting always takes at least two columns, so a ceiling
  computed for 140 tiles does not apply.
- **Bring-up order:** read the grid, check that the tile to be used exists, register the driver's crash-cleanup write
  (`SET_NOC_CLEANUP`), then scrub. The cleanup is itself a NoC write to a Tensix tile and fires on every close, so
  registering it against a fused-off tile hangs the card each time.
- Ethernet and GDDR are discovered the same way, from tags 35, 36 and 22
  ([measured facts J to L](ttsim-divergence.md#measured-not-quoted)).
- The simulator models all 140 tiles (row 35). `probe_niu.rs`, which finds each tile's highest address, is the sweep
  that hangs a card; it can only open the simulator.
- **This card's firmware:** bundle 19.14.0 (tag 28), Ethernet 1.12.2 (tag 24), DM app 0.30.0, CM 0.36.0.

## Power and clocks

- **At idle (800 MHz, about 0.72 V) the Matrix Unit misreads `Src`.** Datums are dropped or misplaced in chip-specific
  column pairs, the same way every time, while SFPU, `UnpackToDst` and packer are right (row 48).
- `Device::open` sends `AICLK_GO_BUSY` and waits for clock and voltage to settle (1,350 MHz, about 0.81 V, 30-66 ms);
  its drop returns the chip to idle. With `PowerPolicy::Manual` the caller must call `Device::set_busy` before any
  compute.
- Tensix, baby cores and NoC all run at 1.35 GHz. The tile timestamper counts the same clock.

- **The ARC firmware writes L1 `0x10` of every Tensix tile at any time** (bundle 19.3.0 on; `TensixTile/L1.md`): a
  counter of its throttle changes, odd while kernels should slow down. `l1::ARC_COUNTER` keeps `0x10..0x20` free: RISCV
  B's image starts with a jump over it, and its link fails if code lies there.

## Reset, and what outlives a program

Nothing is fresh on silicon. L1, GDDR, `Dst`, the `Config` banks and per-thread state all survive a program, and L1
and GDDR survive the process.

| State | Survives | Consequence |
|---|---|---|
| L1 | programs, processes | Zero every word you wait on before anything can write it. Credits and the abort word: `channel::prepare`. |
| `Dst` | programs, the backend pulse | A comparison of two runs in one process may compare the second with the first's leftovers. Poison the rows, and keep a control that can fail. |
| `Src` banks | programs | Initialise every row a probe reads. |
| `Config`, GPRs, RWCs, ADC counters | programs | Establish all of it. An ADC copy that left unpacker 0's `Y` counter on its last row made a later CNN learn differently; a widening that set only `X` read the wrong face after any product. |
| Unpack modes such as `Haloize_mode` | programs | Configurations write the whole word, with the mode clear. |
| `SFPLOADMACRO` configuration | programs | Restore it with `MacroConfig::teardown`. |
| `cfg0` (CSR `0x7c0`) | programs; not a core reset, which gives the CSRs their reset values (`SoftReset.md`) | Images set the bits they need unconditionally. |
| The Vector Unit's lane flags and flag stack, `LaneConfig`, constants, macros | programs, processes, the backend pulse | `datapath::vector_unit_reset`, run by every `session::reset_thread_state`. |

- **Bit 10 of `SOFT_RESET_0` is never set, only cleared.** `SoftReset.md` makes setting it undefined on
  Blackhole: asserted as a Matrix Unit instruction starts, it can leave that instruction's thread waiting for good, and a
  pulse can leave the Matrix Unit dropping its writes to some columns of `Dst` until the next chip reset. It was the
  only bit that reset the Matrix and Vector Units, so:
  - the pulse is `tensix::BACKEND_PULSE_MASK`, every other backend bit. It still takes the `Src` banks back and zeroes
    their data (bits 15, 16 and 19 to 22);
  - `session::reset_thread_state` sets what bit 10 gave (`step472_vector_unit_reset`): the Vector Unit's registers and
    flag stack (`datapath::vector_unit_reset`), and its PRNG and the Matrix Unit's from seed 0. The pulse left every
    lane's PRNG at 0; the seed gives each lane its own state. `LReg[16]`, which only macros read, keeps its value.
- **The Vector Unit's flag stack outlives a program cut short, and must be emptied.** Its depth is a four-bit count that
  no instruction reads. Scopes left open add up over sessions; once a push brings the count to 16 the stack reads as
  empty, and the pop then enables every lane, not those saved.
  - An integer remainder, four scopes deep, is right with up to 12 left. With 13 or 14 **every result is wrong and
    nothing says so**; with 15 its domain check refuses it. A float remainder is wrong, silently, with 15 (`1798253750`).
  - The fault shows elsewhere: 14 left on tile (3, 4) stopped a Glimmer chunk on tile (11, 10), whose mover read the
    ring rows (3, 4) had computed (`1798255437`).
  - `datapath::empty_flag_stack` pops until each lane finds the stack empty, in every `session::reset_thread_state`.

- **The backend soft-reset pulse does not free every thread.**
  - A thread blocked in `SEMWAIT` survives it. `session::reset_thread_state` releases every semaphore first (row 65).
  - So does a Matrix Unit instruction starved of `Src`: the pulse gives all banks to the unpackers.
    `session::unwedge_tile` feeds it four `UNPACR`s, then pulses again (`step41_unwedge`). If that fails the run ends
    in `RunError::Wedged`.
  - So a gate that aborts with a parked thread makes the *next* gate time out in its preamble.
- **A mover's start trusts nothing.** It holds its core, writes its words whole, and refuses with `DmError::Unsettled`
  if they are not zero once the image runs. A process that ended after a refused list leaves that queue's error words
  in L1. An error with no failed list number was not written by the mover in this queue.
- **After a change of the L1 map, the first process on a card must be a `Session`.** A core still running the old
  image polls addresses that now hold data and can issue arbitrary NoC requests. A `Session` holds every core before
  writing.
- **Release cores together** (`Device::load_and_start_together`). Released one at a time, the first role can finish
  before the third starts, which hides missing synchronisation (row 53).

## NoC

- **Topology.** Two tori, 9 cycles a hop, 64 bytes a cycle a link (spec). NoC #0 flows right and down, X then Y; NoC
  #1 flows left and up, Y then X. Either carries every request type. Reads on NoC #0 and GDDR writes on NoC #1 are
  this repository's convention, not a hardware rule.
- **Names.** With translation on, a Tensix tile has the same `(x, y)` on both NoCs (`step50_noc1`). Raw row-1 Ethernet
  coordinates are NoC #0's only.

### Ownership of GDDR endpoints

Each GDDR channel has three endpoints, all the same memory. The endpoint arbiter **drops requests when both NoCs issue
back to back to one endpoint**: a hang (tt-metal's SYS-1419, row 73). `DramChannel::owns` gives NoC #1 one port a
channel (port 1 on channels 0-3, port 0 on 4-7) and NoC #0 the other two, and `Command::registers` refuses the rest
(`RequestError::PortNoc`). `stress_noc_ownership` drives it.

### Order and completion

- **Requests to different ports are not ordered.** Two writes to one address through different ports land in either
  order. Records that rotate ports write a repeated index once and settle writes between batches.
- **A write followed by an atomic is not ordered.** `op::CREDIT` first waits for the mover's own requests, and for its
  multicasts' acknowledgements, then increments (`step242_channel_credits`).
- **A multicast completes by acknowledgement count** (`NIU_MST_WR_ACK_RECEIVED`), not by its transaction ID: a
  broadcast adds one to the outstanding count and takes one off per recipient. `wait_acks` bounds the wait, and the
  streams' abort word cancels it.
- The outstanding counters are 8 bits, so movers cap requests in flight (`tt_isa::noc::niu::InFlight`,
  `dm::TILE_IN_FLIGHT_CAP` 8). A request is at most 16 KiB (`MAX_REQUEST_BYTES`).

### A transaction ID's outstanding count is the tile's

The counter belongs to the NIU, not the core. B and NC waiting on one ID on one NoC wait for both cores' requests. NC
once drained the ID B prefetches under, and spent 66% of an op waiting for B's reads. Any wait that must be one core's
alone needs an ID only that core issues on: the `dm::TXN_*` constants.

### Peer L1, multicasts and atomics

- **Movers write and read other tiles' L1** (`op::WRITE_L1`, `WRITE_L1_MCAST` on NC, `READ_L1` on B, its own tile
  included), addresses congruent mod 16 (`step218_l1_write_records`). The reader needs only a barrier after the
  writer's list.
- **Multicast** needs path reservation and a rectangle wholly inside the surviving Tensix grid; on NoC #1 its corners
  are swapped (`multicast::corners_hi`). A rectangle may not cross the gap of non-Tensix columns between X 7 and 10,
  so a grid row is two rectangles.
- Many senders at once work: 22 overlapping row and column rectangles on NoC #1 (`step274_operand_multicast`). Senders
  into the *same* rectangle serialise.
- **A rectangle may hold its sender**: the NIU leaves its own tile out (`NOC_CMD_BRCST_SRC_INCLUDE` clear) and one
  acknowledgement fewer comes back (`step218`). Only a rectangle of the sender alone is refused.
- **Send a multicast from its rectangle's entry corner**, on NoC #1 the highest column and row: from there its tree stays
  inside. From any other tile of the rectangle it goes round the grid, across other rectangles' paths: eight rectangles
  of 15 tiles took ~14.4 us a 60 KB chunk with rotating senders, ~5.4 with a sender at the corner (`1798089045`,
  `1798091828`). A chunk costs its sender ~4 us and ~0.1 us a further 4.6 KB, so long chunks pay.
- **One count of all readers' frees does not guard a ring of slots.** A fast reader's surplus stood for a slow reader still
  using the slot: 12,288 wrong values on a product's third replay, none on its eager run (`1798094525`). Give each slot a
  credit word (`matmul::weight_stream`), and check a replay's output, not only the eager op's.
- **All 21 NoC atomic forms work on L1** (`step116_noc_atomics`): variable-width add, compare-and-swap, swaps, Zaamo
  operations and accumulates. The completion interrupt source bit is sticky until cleared (`step117_niu_completion`).
- `NIU_MST_RD_DATA_WORD_RECEIVED` counts every read arriving at the tile, other tiles' L1 included. It is not a GDDR
  meter.
- NoC #0's request initiator 1 keeps its registers between requests; reusing them is only 3-4% faster.

### A multicast that never ends

The ISA documentation (`BlackholeA0/NoC/MemoryMap.md`, `NOC_CMD_PATH_RESERVE`) describes a
hardware bug. A multicast whose reservation is refused at a router two or more hops past its own, because another
multicast from any initiator still holds the virtual channel there, can lose a flit, and nothing then moves on that NoC
until a reset. It asks to wait for each multicast's acknowledgements before one that is not linked to it.

Muse Glimmer's weight streaming hit it on card 0 (2026-12-25): a sender's chunk of 113 KB went out as seven 16 KiB
requests, each with a reservation of its own. Half of the model on that card, chunks of 960 and drafting rounds:

| Mover | Run | Result |
|---|---|---|
| old | `1798207239`, 12 chunks then 4 rounds | hung after 3,048 chunks |
| old | `1798218646`, a chunk and a round in turn | hung after 2,652 chunks |
| linked | `1798221792`, the same | no hang in 38,700 chunks, every token the same; the test's one-hour limit ended it |
| linked | `1798231629`, `stress_glimmer`, chunks and decode steps | no hang in 16,645 replays |

- Both times the weight sender on (6, 11) had one request `STARTED` and never `SENT`, the next waiting in its command
  registers. No other unit's multicast passes its rectangle in that op, and the second run already kept barriers between
  ops whose multicasts meet, so the holder was the sender's own previous request.
- **The mover** (`multicast_l1`) links an entry's requests (`NOC_CMD_VC_LINKED`: one reservation for all) and waits for their
  acknowledgements before the next entry. A barrier's release waits between its rectangles. **Between ops**, `barriers/access.rs`
  keeps a barrier where two units' trees share a router (`noc::multicast::Tree`).
- **Within one op nothing orders different units' multicasts.** The rule covers them too, but they did not hang here.
  The one default op whose units multicast at once is the stream's sum and norms (`sandwich::linked`, Muse Glimmer's),
  counted with `Tree` on 120 units: a chunk of 960 rows has eight groups of 15 units, a hub a row and norm, and 1,742 of
  its 1,770 pairs of hubs meet. A step of one tile row has one group whose two hubs follow each other through the op's
  own credits. Groups that are whole rectangles of units, each with one hub at its highest row and column, never meet
  (open in the [roadmap](../plans/roadmap.md#firmware-and-hardware)).
- **A storm of multicasts does not reproduce it.** The old mover passed all of these on card 0: the streamed products
  alone, 436,816 replays (`1798212794`); six senders of seven-request chunks, 189 M each quiet (`1798214654`), 52 M
  among other writes (`1798214050`); twelve senders whose trees cross, 41 M small (`1798212131`) and 19.5 M of 16 KiB
  (`1798212373`). The storms' senders stood outside their rectangles, a weight stream's inside. A fix is tested on the
  model.
- Cost, performance contract, four layers, card 0, one run an arm: a Glimmer chunk 34.03 -> 34.13 ms, its step 6.56 -> 6.62
  (`1798228371`, `1798225630`), a Qwen4 step 7.29 -> 7.40 (`1798228529`, `1798225780`).

## GDDR

- Eight channels, three endpoints each, 16 GT/s: 512 GB/s. `dram::CHANNEL_BYTES` stops 16 MiB short of 4 GiB because
  the NoC cannot reach the rest: an address there goes to the tile's own registers (hardware bug BH-35, NoC `README.md`;
  the simulator stops there too, row 63). Never write there.
- **Read alignment is mod 64, for any length.** Tile slots are multiples of 64, so a partial read at the same offset
  in a GDDR slot and an L1 slot is always legal (`step190_thin_matmul`). Writes from L1 need mod 16.
- **BF16 face rows need care.** Each is 32 bytes at 16 or 48 mod 64. A read can put it only in a row of its own
  parity; `SELECT_ROWS_BF16` lands the others aside and copies them. A write can go to either parity (`step171`,
  `step273`). A packed BF16 row is 32 bytes too: lay the pieces of a packed operand so that each begins on an even row
  (`1797044812`).
- **A trace section must start on 64 bytes.** A `PAIR_CALL` decode checks 32, but the first chunk read needs 64
  (`Session::store_stream` aligns).
- **A slot's undefined bytes are stale.** A 4,160-byte FP32 slot has a 16-byte header, 4,096 datum bytes and a 48-byte
  pad; writers define only the datums. Copied into a BFP block, stale bytes beside a zero exponent decode to about
  2^127, NaN or infinity, which took a model's top-1 to 8%.

### What GDDR delivers

Card-wide rates, by request size (`silicon_bench_memory`, `silicon_probe_decode_stream`):

| Pattern | GB/s |
|---|--:|
| Whole-tile slots in runs, 120 units | 485-490 |
| 16 KiB or larger entries, two or more readers a channel | 499-511 |
| One channel a column, as a one-row product deals its weights | 440-458 |
| 64-byte reads, 120 units (about 0.7 G reads a second, observed, not proven a limit) | about 45 |

- One unit streams about 7 GB/s in tile-sized reads, so 64 units already saturate the card; more help only where
  compute binds. BF16 or BFP weights halve the bytes or better and move that point (`THIN_STREAM_UNITS_BF16`, 96).
- Past about 32 requests in flight a channel the total *falls* (500 to 452 GB/s at 128), by count, not bytes. Reading
  across the chip costs about 15 GB/s against reading the near half's channels.
- **There is no free GDDR bandwidth under small ops.** Bytes in flight for a weight prefetch are what a latency-bound
  read queues behind: a residual add went from 14 to about 100 us beside 100 streaming units. Hence `PREFETCH_UNITS`
  (40) and `dm::PREFETCH_CAP_DEFAULT` (2).

### Units reading GDDR together are served unevenly

With the same bytes a unit, some units finish 30-50% later, the same ones every run on both cards. It depends on a
unit's place among the units reading together, not on its row or channel: opening the tiles in reverse order reverses
it.

- **Two requests in flight a unit even it out**, and a product is faster for it because it waits for its slowest unit.
  Weight streams use that cap (`record::GATHER_STREAM`, `dm::STREAM_CAP`); latency-bound reads lose about 3% and
  keep 8.
- Units that read whole columns laid one a channel stay in step, and at four columns a unit all of them ask channels 0
  and 4 at once. Reading the columns' pieces in turn spreads the same bytes (`1793763811`, `1793765738`).
- Large entries make it worse. At 16 KiB with 8-12 readers a channel the ends spread by tens of microseconds.
- It is not worth evening where units alternate reads and kernels, as batched attention does.

### A tensor of few columns lies on few channels

A tensor stored by column with fewer tile columns than channels takes one channel a column, from the channel after the
last allocation's (`Layout::for_weight`). Which channels it gets then depends on everything allocated before it, and 120
units reading the same tiles from GDDR feel it: bounded attention over 263,040 keys took 40.7 ms with its keys from
channel 0, 45.0 from 2 and 48.8 from 3 (`1798117335`, `1798117373`). With one unit in four reading for the rest, 27.5-28.3
wherever they lay. The cause is not measured. Time an op bound by such reads at more than one start
(`silicon_bench_attention_bounded` does), or two single runs of the same code can differ by 20%.

### The movers' per-entry costs

Small moves are bound by the mover's software for each request, not by bytes. Approximate, on silicon:

| Entry | Cost |
|---|--:|
| B: a planned GDDR tile read | 216 cycles |
| B: a read of a peer's L1 (`READ_L1`), 64 B or 4 KiB | 268 cycles |
| NC: a plain 64-byte `WRITE` in a list | 426 cycles |
| NC: a face-row write inside a `SCATTER_ROWS` record, plus about 2,200 a record | 325 cycles |
| NC: one L1-to-L1 request, any size to 16 KiB | about 0.47 us |
| B: `FILL` of 31 rows of a tile (word by word) | about 10 us |
| Credited 64-byte hand-off between neighbours | 1.8 us |
| Barrier (two units, polled or released; four units in another probe) | 2.6 us; 1.4 us |
| A role region (`PAIR_CALL`): start, credits, retirement | 3.5-4 us |

- **Choose a read's shape by entry count first.** For a one-row product, two 64-byte face rows a tile were slower on a
  small model than one longer read, with a fraction of the bytes.
- Consecutive blocks of a job share one region only if their semaphores start equal (`tensor::share_semaphore_init`).
- Spread ragged fills and one-row moves over units. Broadcast a column in the SFPU (`Program::broadcast_col0`), not in
  the mover (about 10 us a tile).
- When an entry kind costs far more than a GDDR read, look at the software path it takes first.
- One more check in B's list loop costs tile-sized reads about 4%. A branch in a mover's per-tile loop also slows ops
  with no part in it: the compute cores fetch from the same L1, and their push cycles a word rose 8-12% (`1793780198`,
  `1793780286`). Dispatch a rare case once, at the top of the record.

### Moving L1 between tiles

- **A holder's L1 serves about 43-44 GB/s whatever the number of readers.** One reader alone gets 35 GB/s in 16 KiB
  reads and 9 in 4 KiB reads: a read's size sets the reader's rate (`probe_l1_region`).
- **Traffic down a column is about 1.7x faster than along a row**, for peer reads and multicasts alike. A row's
  multicast is two rectangles, so two requests a chunk.
- NC streams out at most about 34 GB/s. Settling a run of multicasts once, not a request at a time
  (`dm::MCAST_RUN_ACKS`), took 40% less time, but is no longer done ([a multicast that never
  ends](#a-multicast-that-never-ends)): an entry's own requests are linked instead.
- Large multicasts from several senders serialise even into disjoint rectangles (512 KiB: 18.6 us from one sender,
  153.8 from eight). One 64-byte multicast a row from each of 64 units cost 250 us where GDDR took 14.
- **A few holders beat a multicast of many small pieces.** Producers unicast to 2-4 holders and readers pull the whole
  row: as cheap as GDDR when idle, 2-3x cheaper under a stream (`Tensor::grouped_rows` holds rows a group).

## L1 and the firmware images

### The Tensix L1 map

`tt_isa::l1::REGIONS` is the map, checked at compile time and shared by host and firmware, so a change rebuilds every
image and needs no address edited elsewhere. In order: the five images; B's list, scratch and trace chunk; NC's image;
`DATA` (896 KiB from `0x2_0000`); `CAPTURE_ONLY` and `PROGRAMS`, which only a trace's capture plans into; `MAILBOXES`;
the timestamper's buffer; the program cache (from `0x14_4000`).

- **Do not grow `DATA` because there is room.** Block widths, run lengths and residency regions are sized from it, so
  eager layouts, and which programs fit the cache, all change. That is why the capture-only arena is separate.
- `step221_l1_map` poisons every unowned mailbox word and requires it intact, and opens a second session on the
  first's L1.
- **A mover list held at a gate must fit the 512-entry ring** (`dm::LIST_MAX`) with everything queued behind it. A
  longer one deadlocks: the host's next chunk waits for the held list, which waits for a gate the host opens later.
- **An op that lays out L1 itself must record its whole reach** (`l1::note_planned_top`). Busy prefetch places the
  next weights above the highest recorded top, and an unrecorded slot is overwritten. The symptom is a traced run that
  changes tokens and is right with `TT_BUSY_PREFETCH=0`.
- **Several products queued as one op need declared parts** (`graph::OpDesc::join`). The residency plan and barrier
  pruning take an op's boundary as what orders it, so parts that depend on each other are refused
  (`OpDesc::part_conflict`, `barriers::check_parts`). Undeclared, they replay stale data (`step310_joined_ops`).
- **A prefetch may start before a barrier arrival only if no other unit touches the L1 it lands in** until the barrier
  releases (`barriers::others_touch_l1`). A list B runs in line there delays the barrier for everyone.

### RISCV B's image budget

`cargo xtask fw-size` prints every image's size and room for each feature set; read it before and after a firmware
change.

- B's entry is hardwired to L1 offset 0, so its image grows only up to the role images (`dm::IMAGE_MAX`). The role
  images are linked at `l1::roles::BASE` through the cores' reset-PC overrides, against NC's stub at `0x1_2000`. NC's
  image is at `dm::nc::IMAGE_BASE`. An image past its slot fails to link.
- The `profile` images are the tight ones: check them first. What they add goes in calls out of the list loop
  (`#[cold] #[inline(never)]`), behind one test of the list's trace word (`mover::entry_stamp`, `nc_entry_noted`):
  - A `match` over the op compiles to a jump table of 250-500 bytes, one for each function that has it. A profile image
    looks an op up in one table built at compile time from the `tt_isa` functions (`mover::OP_KINDS`).
  - Outlining does not always save: a helper of a few instructions costs more in its calls than it holds, and many such
    helpers once made B's image 220 bytes larger. Build each both ways.
  - Pass an entry's words by value to a cold helper called from the list loop. An entry whose address is taken is kept
    in memory for every list, traced or not. In `exec`, where the entry is in memory already, pass the reference: a
    `[u32; 8]` by value is copied at each call.
  - A flag that the first turn of a loop sets can make LLVM give that turn its own copy of the body (708 bytes in
    `pump_reads`). A count does not.
  - A global struct copied whole hides from LLVM that one of its fields is never set. With the in-flight caps' clock in
    one struct with their counts, the images that set no clock (`eth_e1`, `nc_probe`, `read_loop_b`) kept the code that
    times a wait, 140-172 bytes each. A `LocalCell` for each field drops it.
- The images have their own `memcpy` and `memset` (`tt-firmware/src/lib.rs`): 484 bytes smaller than the compiler's, and
  without the ~20 instructions those run before the first word of a small copy.
- Guarded runs (blocking atomics with a deadline) are only in the probe images `guarded_t0..2`; `atomics::start`
  refuses them on the production roles.
- On rv32im every `u64` add or multiply is several instructions. A record checks a product once and its cursor adds in
  `u32`. LLVM unrolls two-iteration loops; `core::hint::black_box` on the bound keeps them loops. A `bool` in a copied
  struct makes its copy byte by byte.
- Each mover compiles in only the entries it may run (`dm::Mover::permits`). Keep `Entry::decode`'s direction checks
  explicit: they let LLVM drop the other direction's arms.
- `op::LOOP`'s header, body and deltas lie inside one 64-entry trace chunk (`dataflow::TRACE_CHUNK_ENTRIES`), and
  `fetch_ahead` steps over all of them, so it never reads a delta as an entry.
- Sizes move by tens of bytes with unrelated edits. Measure each candidate; do not add estimates.
- `opt-level` 3 for speed. 2 is 4.3 KB smaller and 1-2% slower on models; `s` and `z` are unusable (role push loop 7x
  slower).

### RISCV B's code placement

- **Every baby core's instruction cache is 4 KiB: 128 sets, two 16-byte lines each**, LRU-like. A miss is about 6.9
  cycles a line (geometry measured on B and NC, capacity on all five: `probe_icache`). `InstructionCache.md` lists
  smaller caches: on our cards the measurement stands, with the prefetchers off too (`1798271932`).
  **The prefetchers are off** in every session: a thread reset zeroes their fields (`Config` words 203 to 208, read back
  as 0, `1798271933`). Turning them on works and gains nothing ([failed-approaches.md](failed-approaches.md)).
  Addresses share a set when `a / 16 % 128` is equal, and a third hot line in a set makes all three miss.
- So a change's cost is where it lands, not only its size. The per-entry path is placed first (`.text.hot`,
  `sections.x`). Keep `run_entries_based` one function (splitting it cost 3.5% of a decode step), keep cold paths
  (`run_loop`, the roles' `push_parsed`) `#[cold] #[inline(never)]`, and leave the `GATHER` arm once, at its top, for
  a rare case: a test inside its loops cost every model 1.5-3%.
- An image's functions lie in the order of their mangled names (module path, then name, a method by the number of its
  `impl` in the crate), not of the source: a function renamed or put in a module moves, and others with it.
- Compare a product across two images only at the same chosen block (`BlockStream::Measured` may pick another in
  another process). `TT_FIRMWARE_OVERRIDE` builds with another tree's images.
- Placing B's per-chunk code by hand gained 1.5-2.1% for 3.1 KiB and was reverted
  ([failed-approaches.md](failed-approaches.md)).

## Baby RISC-V cores

Much published material about these cores describes Wormhole. On Blackhole:

| | B | NC | T0, T1, T2 |
|---|---|---|---|
| Reset PC | `0x0`, hardwired | `0x1_2000` | `0x6000`, `0xA000`, `0xE000` (overridable) |
| Local RAM, own view at `0xFFB0_0000` | 8 KiB | 8 KiB | 4 KiB |
| Pushes Tensix instructions; GPRs, semaphores, `TENSIX_CFG` | yes | **no** | yes |
| Invalidates its own instruction cache | yes | **no** (needs a reset or another core) | yes |
| Both NoCs' registers | yes | yes | yes |
| Interrupts (`PIC.md`: 32 software, 4 hardware; unused here), `mret` | yes | yes | no |

- **No core has instruction RAM.** All five fetch from L1 only.
- The ISA is RV32IM with Zicsr, Zaamo, Zba, Zbb and partial F, Zfh and Zicntr; T2 has a partial V. There is no `fdiv`
  or `fsqrt`, and denormals flush. `misa` misreports and `mhartid` is 0 on every core, so a core's identity is fixed
  at build time. Do not emit compressed instructions, `fence.i`, `pause` (`spin_loop()`), `ebreak`, `ecall` or `unimp`: the build's
  instruction gate refuses them.
- **The L0 data cache is 64 bytes and not coherent** with NoC writes or other cores. `fence` and atomics flush it. It
  also drops about 0.8% of hits at random, so a missing fence shows up only sometimes.
- **Local RAM and reset.** The NoC-visible aperture (`0xFFB1_4000..0xFFB1_E000`) does not answer while its core is in
  soft reset, and that access took the host down. After release, NoC accesses during the 2,048 cycles of zeroing are
  lost. `Device::read`/`write` refuse the aperture; `local_ram_read`/`local_ram_write` check the reset bit, wait out
  the zeroing and stay inside a T-core's 4 KiB; `park_core` puts a core in a safe loop first.
- `SOFT_RESET_0` has no atomic update: every change is a read-modify-write that software must serialise.
- The `pc` snapshots (`0xFFB1_3138` on) are speculative. They show liveness, not a precise fault.

### Pushing instructions and `.ttinsn`

- The runner pushes a word in about 3.3 cycles; a fused `.ttinsn` word takes about 1.2. A push into a full instruction
  FIFO stalls the core, so cycles spent pushing do not by themselves mean a kernel is push-bound.
- **Gathering of adjacent `.ttinsn` words is on at boot, and every Tensix image turns it off**
  (`tt_firmware::disable_gathering`, tt-metal's sequence). It can corrupt a `REPLAY` record window and has no speed
  benefit. A core where the bit did not stick panics with `GATHERING_STILL_ON`. The Ethernet image is left alone.
- **Code written to L1 at run time runs stale until the cache is invalidated.** The sequence is: store, read the last
  word back and consume it, write the core's mask to `RISCV_IC_INVALIDATE_InvalidateAll`, then 24 more instructions
  (about 330 cycles). T1 does it once a run before calling fused code from the program cache, whose addresses are
  reused (`step231_ttinsn_push`). Only T1 invalidating itself has been exercised.
- The assembler marks `.word` as data, so a disassembly shows no mnemonic for it. The build gate therefore refuses all
  data in code sections and checks `.ttinsn` words from the section bytes.
- A role program in the cache is never patched in place. Run-time arguments (`ARG`, `PARAMED`) are patched while
  pushing (`step431_role_runtime_args`).

### The timestamper

- **It repeats and drops events in a burst.** Stamps back to back came out four times over with later ones missing;
  pacing and fences did not help. Even a lone stamp after a kernel is repeated in about 5% of cases.
- Send one event at a time between other work, put bulk data in L1 with plain stores and stamp one event naming it
  (`dm::BATCH_LOG`), and let consumers tolerate a repeat. The profile mode's three stamps after a kernel are exposed
  to this and unchecked.

### Hardware counters

Five banks a tile (`tt_isa::perf`). The unpack and pack banks share one readout: selects 0-10 show unpack's window,
11-18 pack's, *whichever bank the select is written to*. A bank read with the other's select returns a plausible wrong
number, so arm it with `Bank::own_mode`. Banks can be read while they count, about 55 cycles a read
(`probe_counters`).

## Synchronising the Tensix units

- **Units run concurrently, and `STALLWAIT`'s block mask names the *following* instructions it holds.** A wait that
  blocks the wrong class lets the consumer run past it (row 46). `backend::wait_for_*` take the consumer as a
  `Before`.
- **A stepped GPR and `WRCFG`.** After `ADDDMAREG`, the next `WRCFG` can read the old value and the unit works at the
  previous address. Put `datapath::gpr_settled` between them, between two tiles too: without it one output tile in a
  run was occasionally wrong (`step246_dst_subblocks`, row 104). `ScalarUnit.md` asks for that wait
  on C0 and says that `NOP`s do not replace it. `tt_isa::hazard` refuses a program without it (`GprNotSettled`).
- **`SETDMAREG` then `WRCFG` has no wait in our programs.** The page asks for the same one there. None has gone wrong on
  silicon: a measurement, not a guarantee. `SETDMAREG` takes one cycle, `ADDDMAREG` three or four.
- `REPLAY` can record a body without running it, SFPU instructions and `PACR`s in one body, on the pack role
  (2026-12-25, card 0, `1798225450`). The kernel that did is not in the tree, so no gate covers it.
- **Configuration published from a tight `REPLAY` body** needs `STALLWAIT(EVERYTHING, CONFIG_BUSY)` between the last
  scalar arithmetic and the `WRCFG`; without it the previous descriptor is published (`step100_scalar_config`).
- **Completion conditions:** C0 for Scalar Unit requests, C9 for the TDMA mover (`XMOV`), C12 for configuration.
- **An empty role still publishes.** An empty T2 body posts its output credit at once; it does not join T0. An op
  whose work is all on T0 needs semaphores both ways (`step102_xmov_tensor`).
- **The three roles start a few cycles apart**, and only the kernel's semaphores order them. A math role that begins
  with `matmul::math_prelude` clears all of `Dst`; coming late, it erased tiles the unpacker had just loaded. The
  damage is part of one tile in a run's first batch and depends on timing, so accuracy gates pass.
  - A kernel that unpacks to `Dst` starts with `matmul::math_setup`, which clears nothing.
  - A kernel that must clear posts a semaphore when it has, and the unpacker waits for it.
  - Gate with the math role delayed by hand (`matmul::probe_late_math`):
    `step94_bfp_storage::a_math_thread_that_starts_late_loses_no_datum`.
- **Mutexes** 0, 2, 3 and 4 exist and hand over round robin (`step105_mutex`). A thread must release what it takes.
- **Blocking atomics hold the shared Scalar Unit** for the whole retry loop; no other thread can issue even a
  `SETDMAREG`. Only the host or a RISC-V store can free one. Run them as a `GuardedProgram` (`tt_kernels::atomics`,
  `step106_l1_atomics`), which bounds its polls to 2^30.
- `ATSWAP`'s single-register form puts data in lanes that follow no consistent rule and is excluded; the group form is
  exact. `ATINCGET` wraps its field and keeps the upper bits.
- `LOADIND` sizes are 0=16, 1=4, 2=2, 3=1 bytes; **`STOREIND_L1`'s are 0=16, 1=2, 2=4, 3=1** (`step101_l1_movement`).
  The checked helpers take semantic widths.
- Scratch configuration words 209-211 are shared by both banks and all threads; GPRs are per thread.

## Unpackers and `Src`

### Addressing

- In multi-context mode, the only supported one, an unpacker counts with **thread 0's ADCs** whichever thread issues
  it (row 45).
- Counters: `ADDRCRXY`/`ADDRCRZW` advance the selected anchors and *replace* the live values. Input addressing sees
  the low 8 bits of `Z` and `W`, output addressing all 13 (`step99_adc_planes`). An empty mask is a no-op.
- `FirstDatum = Z * XDim + X` with a flat descriptor. **Each unpack latches its counters at issue**, so they may
  change straight after an `UNPACR` with no wait. Aiming a run of face rows costs four words, 2.6x less than a
  configuration write (`probe_conv_shift`, `step393_causal_conv`).
- **Counters can aim both unpackers' tiles**, for `SrcA` and `SrcB`: `FirstDatum = (Z * YDim + Y) * XDim + X`, with `XDim` a slot's
  datums (1,056 for a 2,112-byte BF16 slot, 1,040 for FP32) and `YDim` a row's tiles. The unpack's own channel 0 increments
  step to the next tile with nothing drained between. An input `Y` or `Z` takes eight bits, and later programs find the
  counters as they were left (`step397_attention_bounded`, `1798207222`).
- Unpack and pack only whole 16-datum rows into `Dst`. Clearing `Dst` drops validity, not data, so writing part of a
  row makes the other columns' old bits visible again.
- Splitting one operand's X range over two `UNPACR`s does not concatenate it: the second restarts the output address.
- **The tile base may be any 16-byte address.** A packed one-row operand is unpacked from the middle of a tile: rows
  of 64 bytes for FP32, 32 for BF16 (`matmul::packed_a_pairs`, `step204_packed_thin_a`).

### Whole tiles, transposes and formats

- **One `UNPACR` of 1,024 datums fills `SrcA` or `SrcB` rows 0-63**, in FP32 (as TF32), BF16, BFP8, BFP4 and BFP2, and
  the RWCs reach every row (`probe_pair_src_rows`, `TileFormat::whole_tile_unpack`). `PairOrder::Auto` uses it for
  every measured pair; FP32 cut to BF16 is unmeasured and goes face by face.
- **The two `Src` registers may hold different formats.** Any pair of FP32, BF16 and BFP operands multiplies to the
  bits of the decoded FP32 product (`step232_mixed_src_formats`, `step241_one_matmul_builder`). Input and output codes
  of one unpack must match, apart from FP32's conversions.
- **`Haloize_mode` transposes within each 16x16 face on the way into `SrcA`**: a transposed operand's face `(k, f)` is
  the slot's face `(f, k)`. Bit for bit the plain product for FP32 and BF16 (`step201`, `step272`); not claimed for
  BFP.
- **`Src` is not a raw path.** It flushes -0 and subnormals to +0 and cuts to 19 bits. Payload-preserving moves go
  through `UnpackToDst`, the movers or `XMOV`. `TRNSPSRCB` through a flat 512-datum unpack works on the same terms
  (`step87`).
- **Tileize mode** takes row-major rows, pitch a multiple of 16 bytes up to 65,520, to a *row-major* 32x32 block, not
  face order. FP32 costs the same as a plain tile, BF16 1.4x (`step367_unpack_tilize`). A face-order pack of that
  block costs *less* than a plain pack ([packers](#packers-and-formats)). Take the block from `Dst`: reordering a
  tileized `SrcA` with one-row `MOVA2D`s gave zeros from row 8 on (not diagnosed, row 37).
- BF16 `UnpackToDst` works, and reads through the FP32 view as the bits shifted left by 16. The 16-bit `Dst` read path
  keeps normal BF16 values but turns -0 and subnormals into +0 and every NaN into an infinity.
- Throttle overrides live in `REG1`, which unpacker 0 shares with packer 0's formats (`Config` word 70). Write it from
  the pack role.

### Handing `Src` banks over

- A regular `UNPACR` with `FlipSrc` publishes a bank. The measured explicit handover, which clears nothing, is
  **`0x4300_01e9` for `SrcA` and `0x4380_01e9` for `SrcB`**, after draining the unpacker (C1, C2) and waiting for the
  bank (C5, C6), both with `Before::EVERYTHING` (`step104_unpacker_handover`).
- **Never issue `0x4300_0007`.** On Blackhole the Wormhole word decodes as an overlay stream pop, and it rebooted the
  host. Neighbouring words hang the matrix read or publish a cleared bank.
- `UNPACR_NOP_ZEROSRC` differs from Wormhole too: `0x4300_0021` (A) and `0x4380_0021` (B) clear the current bank;
  Wormhole's `0x4300_0011` clears both (`step103_source_banks`).
- `MOVD2A`, `MOVD2B` and `MOVB2A` do not establish bank ownership; the destination bank must already be the Matrix
  Unit's. Four-row moves align the row they *read* but not the `Src` row they *write*
  (`step97_matrix_register_moves`).

## `Dst` and the Matrix Unit

- The software-visible encodings differ from the Wormhole diagrams in `AddrMod`, `Move4Rows` and `ZEROACC` (rows 38,
  40, 42). The gates that measured them are in `xtask/src/gen_isa/measured.rs`.
- **One-row `ZEROACC` addresses physical rows in a 32-bit `Dst`** and clears eight rows with an odd `AddrMod` (rows
  51, 52). Clear an aligned eight-row FP32 half with sixteen-row mode, block `dst_row / 8`.
- A one-row `MOVA2D` or `MOVDBGA2D` with an odd `AddrMod` entry writes a four-row block. Use an even entry
  (`probe_addr_mod_sweep`).
- **`Dst` in two halves works** (`step246_dst_subblocks`): math fills one half while the packer drains the other,
  handed over by semaphores starting at `(0, 2)`. A reload into the free half by `UnpackToDst` while `MVMUL`s run
  gives products wrong by whole terms: unpacks to `Dst` and the Matrix Unit share one write path, and two writes in one
  cycle merge, whichever halves they are for (`Dst.md`). So reloads take the half from the math role
  with no `MVMUL` running (C4 before its post), and it takes the half back after the unpack (C1).
- `Dst` rows from 256 (`kernel::SPILL_ROW`) survive the unpacker and packer within one kernel (`step324_route`). They
  are not kept across programs.
- **A tile pair is bound by its `MVMUL`s.** Compute only live rows (`matmul::LiveRows`): 16 `MVMUL`s a pair instead of
  64 for one row at HiFi4.
- A faster kernel can make a *slower* product while the product still gathers: it contends with the mover writing L1.
  Measure a kernel with and without its gathers.
- `GATESRCRST` has no observable effect. `MOVDBGA2D`, `DOTPV` and `SHIFTXB` behave as documented.

### Element-wise operations

`ELWADD` and `ELWSUB` are not FP32 adders. Both operands align to a quantum ten fraction bits below the larger
exponent, rounded half up on magnitude: `1 + 2^-11` gives `1 + 2^-10`. `ELWMUL` takes 5- and 7-bit mantissa slices a
phase and ignores `SrcA`'s last TF32 bit. Special values: -0 and subnormals give +0; `+inf + -inf` and `inf * 0` give
+0; a quiet NaN times 1 gives an infinity of its sign (`step90`).

### Matmul accumulation: the Matrix Unit's group adder

`MVMUL` does not add its products in F32. The measured rule, which equals the device bit for bit
(`step158_matmul_accumulation`; model in `crates/tt-tests/src/matrix_unit.rs`):

- An `MVMUL` is a 16-term dot product run once a fidelity phase. Its terms are **two groups of eight** (k 0-7 and
  8-15).
- A term's exponent is the sum of its *operands'* exponents, not the product's. A low slice counts from its position
  (`SrcB` 7 below, `SrcA` 5 below) and sets it even when the slice is zero.
- A group is aligned once to the quantum `2^(largest term exponent - 10)`. Each product is rounded half up on its
  magnitude to a multiple of it, and the products are summed exactly.
- The two group sums go into the F32 `Dst` as two adds, to nearest with **ties toward +infinity**. Phases run in
  order, faces in order. Nothing else is lost between groups, faces or tiles.

A term small beside its group's largest loses its low bits, mostly upwards. Similar-sized fractional data hardly shows
it; exact integers with a wide spread do: one 1024 and seven 0.5s give 1031, not 1027.5.

- **Error bound** for exact operands: the sum over phases, faces and groups of (nonzero terms) x quantum / 2, plus one
  ulp of `Dst` an add. It can exceed the TF32 truncation bound `2^-9 sum|ab|`, so do not use that one alone for
  arbitrary data.
- **It is a property of the reduction**, so more operand bits do not repair it. Two modes do (`burn_tt::MatmulMode`):
  `Exact` sums F32 SFPU products (1,000x and more the cost); `Accurate` cuts operands into 7- and 5-bit integers, for
  which a LoFi matmul is exact, and adds the partial products (19-64x, error about 1e-7 of the largest entry;
  `step163_accurate_matmul`).
- **Fewer phases than HiFi4 keep HiFi4's bits only while no product overflows FP32** (`full_precision_phases`,
  `TT_DERIVED_FIDELITY=1`).
- Subnormal products do not accumulate into a normal result. Subnormals, NaN and infinity are outside the model.

## SFPU and PRNG

- `SFPSTORE` at address `a` writes only the even columns of rows `a..a+4`; `a + 2` writes the odd ones. A program that
  defines one parity and reads both reads leftovers.
- **Cost a whole tile:** an exp-based kind about 8.5 us, `sin`/`cos` about 23, a plain `MUL` about 1.4. Build
  expensive kinds for the rows a tile holds (`sfpu::ops::code_for_rows`). Only rows *from 0* count as limited: move a
  live row to row 0 first.
- `SFPLOADMACRO` works as the page models it on silicon (`step110_sfploadmacro`); ttsim does not run it.
- **Seeding the PRNG.** A `WRCFG` of the seed register is stored but does not restart the stream. A full-width RISC-V
  store after draining the coprocessor, a fence and 512 NOPs does (a validated interval, not a minimum). The role
  firmware's seed directive does this (`step91_seeded_prng`, `step141_random_kernel`).
- After a restart lane `i` holds `advance^(98 - 2i)(seed)` on both cards (`step140_prng_model`), so neighbouring lanes
  share 30 bits, and the all-ones seed never advances. Draws are reproducible per target, not between ttsim and
  silicon (row 99).

## Packers and formats

- **A plain BF16 pack from 32-bit `Dst` keeps each datum's high half**: it truncates, subnormals and NaN payloads
  included. Ties-even rounding is the SFPU's work first (`bf16::quantize_code`, `step270_native_bf16`).
- **Row orders the packer can write** (`step369_pack_rows`): face order from a row-major block at 0.59x a plain pack
  (`pack_face_order_from_row_major`), and row-major rows at a pitch from a face-order tile at 1.18x
  (`pack_rows_untilized`). The second is silicon-only (rows 111, 112). In a kernel with no math role T0 sets the `Dst`
  format itself: an op before it may have left `Dst` 16-bit, and T0 runs ahead of T2.
- A `PACR` mask is relative to `StartRow`, not to its group of four as the page says (row 114). `DstAccessMode` with
  the swizzle and remap bits moves even mode 0's addressing; do not use it (row 113).
- ReLU (all seven modes) and edge masking, partial columns and -inf fill included, match raw-bit models
  (`step112_packer_relu_edge`).
- **FP16:** the raw packer truncates and saturates. The rounding packer is ties-even for normals, overflows to
  infinity from 65,520, reduces NaN payloads and flushes subnormals. The shipped casts are exact SFPU programs
  (`step143_fp16_storage`).
- **Pooling:** `GMPOOL` flushes -0 and subnormals and orders NaNs by magnitude, and its `ArgMax` bit returns no index
  in the packed output. Max pooling and max-with-index therefore go through the SFPU.
- **The exponent histogram** counts one per eight packed datums, not one per datum (`step93_exponent_history`).

### Block-float formats

Codes 6, 7 and 15 are BFP8, BFP4 and BFP2 (`step92_bfp_formats`; the host's packer `tt_layout::bfp` is bit for bit the
card's).

- A tile is 64 exponent bytes (one per 16 consecutive datums), then the datums, sub-byte ones low bits first: 1,088,
  576 and 320 bytes, each its whole slot. The unpacker steps over a 16-byte header before them and never reads it
  (`UNPACR_Regular.md`), so its base is 16 bytes before the slot and those bytes may be another tile's.
- Packing truncates to BF16, takes the group's largest raw exponent, rounds BFP8 magnitudes half away from zero and
  clamps, then truncates to BFP4 or BFP2. A zero magnitude loses its sign; input subnormals pack to zero; exponent-255
  significands are kept.
- A nonzero magnitude with leading zeros under a small shared exponent wraps when decoded, to about 2^127 or a NaN.
- Partial moves must keep the 64-byte read congruence, so packed chunks land in scratch and move byte for byte.

## Ethernet

An Ethernet tile has two cores: E0 runs Tenstorrent's base firmware (link training and retraining), E1 is ours. Leave
E0 and its L1 alone (`eth::FIRMWARE_L1`). Links here are X 3 and X 13. The transport's review against tt-metal is
[tt-metal-ethernet-review.md](tt-metal-ethernet-review.md).

- **E1 uses NoC #1 only.** Base firmware issues on NoC #0 all the time. E1 on NoC #0 lost atomic additions, froze with
  a request outstanding for ever (3 of 3 stress runs), and once took a link down until a reset; on NoC #1, 40 of 40
  runs were clean at the same speed (`silicon_probe_eth_hang`). `Mover::start_on(.., Niu::Noc0)` is refused; only a
  named negative control can do it, after which both cards need a reset.
- **An Ethernet tile's name on NoC #1 is `(20 + rank, 25)`**, `rank` its place among the enabled endpoints
  (`EthTile::translated`). Tensix movers write its L1 and ring its doorbell there (`step297_eth_push`).
- **E1 stores and forwards**: one transfer at a time runs at about 22 GB/s between Tensix tiles, against the wire's 48-51.
- **A NIU accepts a read or write only as fast as it moves the data**: ~0.25 us for a request of 16 KiB. A core that polls
  for room before each request is stopped for the whole transfer (1-2 us for 64-128 KiB), and can do nothing else
  meanwhile. Issue while `CMD_CTRL` is clear, then come back. Small requests never find it busy, so cap them by count.
- **TT-link accepts packets in order**: an RX queue drops one whose sequence number is not the next it expects
  (`EthernetTxRx.md`, `PACKET_DROP_CNT`). It documents no order for their writes to L1, so a receiver trusts a record's
  data only once `OUTSTANDING_WR_CNT` is 0 (`mover::LANDING_WAIT`).
- **A posted host write races the RX queue.** A zero-fill still in flight overwrote the tail of an incoming transfer 57
  times in 480, and 0 in 480 once it was read back first (`eth_write_fenced`).
- **A host write can erase a remote addition.** Set a credit or doorbell word before anything can add to it, fenced,
  then never again from the host (`step290_eth_queue`).
- **After an E1 hangs, reset both cards**: an uncompleted request may hold a counter that a restarted E1 inherits. E1
  has no `pc` snapshot; read its breadcrumb (`queue::PHASE`), its error code, and the NIU from outside (`Mover::niu`).
- **`link_flap_count` is not a fault signal.** It rises on an idle, healthy link. Look at `rx_link_up`, retrains,
  uncorrected codewords and drop counts. A link that is not up on both ends wants a reset, not a code change; tests
  wait 10 s for the links first.
- **A sender list longer than its 64 KiB region streams through it as a ring** (`tt_kernels::link::stream`,
  `silicon_mesh_stream`). A few slots run E1 dry for microseconds, not to failure. A stream that stops being refilled
  fails by name after 10 s and stops the mesh. `LIMIT` is never written 0 while work is pending: E1 reads 0 as
  "nothing loaded".

### A card's own barriers do not order what crosses the link

A landing tensor is written by the *other* card, possibly while this card still runs the ops before its half of the
exchange. A sent tensor is read by this card's E1 until the other card has it. So a capture that reuses GDDR may not
give those slots away on this card's barriers alone; the result is wrong only when the cards' timing shifts.

What does order the cards is the exchanges, made in one order on both (`tensor::Exchanges`, `Session::landing`):

- a landing tensor takes fresh slots, or another landing's freed before the previous exchange was queued;
- a sent tensor's slots are free once two exchanges have been queued since;
- the first exchange's landing slots go to no later landing, because the next replay's first exchange may arrive
  early.

## Host side

- **MMIO is slow here whatever the guest maps.** Under KVM passthrough the BARs stay uncached: about 226 MB/s into
  GDDR, 38 MB/s reading (row M). Tensors move by the card's own DMA through pinned host memory (`dm::op::HOST_READ`, a
  1 GiB hugepage), about 20 GB/s up and 27 down. Packed weights upload the same way (`step306_packed_upload`).
- **Opening a card costs about 0.7 s, most of it BAR4's page tables.** `Kmd::open` maps BAR4 twice, uncached and
  write-combining, 32 GiB each: 230 ms to map, 370 to unmap. The clock's settling adds about 110 ms and the
  hugepage 52. That is most of a short silicon gate's time.
- `LOCK_CTL`'s `output_size_bytes` is the size of the `out` half (4), not of the whole struct: the driver clears that
  many bytes at `out`, and a larger value overwrites the caller's stack.
- **The VM needs `viommu=virtio`.** The emulated Intel vIOMMU broke the passed-through NVMe drive (`I/O tag ...
  timeout`, `IO_PAGE_FAULT`).
- **An NVMe drive sleeps between decode steps.** 16 cold 4 KiB reads take 1.75 ms back to back and 5-8 ms after 10-120
  ms idle. A lookup from SSD therefore keeps the drive awake while it is in use (`KeepAwake`,
  `qwen4/ple/keep_awake.rs`). Time such an input with gaps between reads, and with rows not read before.

## Capacity of a card and of a capture

Limits of memory and of our layouts, met by the largest models.

- **The program cache is 245,760 bytes a unit**, and a trace's programs must all fit. Programs are shared by shape, so
  chunk wide products into equal shapes. Never compile a traced op's varying shape into its program, and make a kernel
  one body repeated (`code::Loop`), not one a tile. A device sort of a 256-wide row nearly fills the cache alone; 512
  does not capture.
- **Ops are dealt from unit 0, so it fills first.** A refusal is typed `ProgramsCrowded` and names the bytes by op.
  burn-tt then captures again with ops dealt from a hashed start unit (`Session::set_spread_capture`), only on
  refusal, since it costs decode about 0.6%.
- **A linked op's programs are reserved until every unit's lists are queued** (`ProgramCache::set_reserving`).
  Evicting one in between leaves its queued partners waiting for credits that never come
  (`step353_linked_reservation`).
- **A capture holds every intermediate until it ends** unless reuse is on (`burn_tt::set_capture_reuse`). A one-row
  tensor is whole 32-row tiles.
- **Load order matters near a full card.** A matrix that is converted on the card passes through GDDR as F32 and
  leaves holes. Store the largest first, in equal pieces, or pack on the host. Read a lazy `Param`'s shape with
  `lazy_shape()`: `val().dims()` materialises it.
- **A residency region at the top of `DATA` narrows whole-`K` products past an exact floor.** A block of `nc` columns
  stands while the arena ends at or above `DATA.base + 4160 * ((kt + 1)(nc + 1) - 1)`. That leaves 110,464 bytes at
  `K` = 2048 and 10,624 at 2304; a region that does not fit goes above `DATA`, into the capture-only arena
  (`silicon_probe_region_cliff`).
- **A profile entry is the ops between two barriers**, labelled with all their names. Barrier pruning regroups runs,
  so compare runs whose grouping held, or the step's total ([profiling.md](profiling.md)).
