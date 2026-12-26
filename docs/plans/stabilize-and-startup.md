# Plan: stabilize `main` and cut startup time

**Goal.** Land the ready PR backlog, eliminate the `#266` card-0 NoC #1 hang (unblocking `#268` and Glimmer drafting),
reclaim `profile` firmware headroom (`dm_nc` has **184 B** free), and cut 5-25 minute warm server startups down to
**60 s or less** via verified on-disk trace snapshots.

This covers Phases 0 and 1. It runs **before** [configurable-multi-card.md](configurable-multi-card.md) and
[blackhole-native-ptq.md](blackhole-native-ptq.md), so architectural work lands on a stable two-card baseline with
firmware room to spare.

## Where it stands

### Startup times and firmware headroom

| Workload | Startup now | Breakdown / ceiling |
|---|---|---|
| Qwen4-35B-A3B, two cards, 131,072 positions | 45 s from saved traces, 559 s with empty caches | the load, 30 s, half of it packing ([scoreboard](../learnings/performance-scoreboard.md)) |
| Muse Glimmer 1.5, two cards, 262,144 positions | 43 s from saved traces, 803 s with empty caches | packing the weights, about 28 s |
| `safe` firmware (`cargo xtask fw-size`) | `dm_b` 48,260 / 58,368 (10,108 B free), `dm_nc` 19,872 / 24,576 (4,704 B free), `role_t0..t2` ~1,200 B free | healthy |
| `profile` firmware (`cargo xtask fw-size`) | `dm_b` 57,476 / 58,368 (**892 B** free), `dm_nc` 24,392 / 24,576 (**184 B** free), `role_t0..t2` **284-296 B** free | near link overflow |

### Open and draft PR triage

PR `#279` (`serve/status`: `/health` while loading and cached prompt token counts in usage) is **already merged** on
`main`. The remaining queue, ordered by action:

| PR / branch | State | Action | Impact / notes |
|---|---|---|---|
| `#264` `serve/soak` | Open | Merge now | Adds `tt-serve-soak` mixed-traffic soak harness; zero runtime blast radius |
| `#280` `serve/glimmer-calls` | Open | Merge now | Valid/required tool calls and JSON replies for Muse Glimmer (silicon run `1798219439`) |
| `#281` `perf/keep-program-places` | Open | Merge now | Clears only the refusing core on `ProgramsScattered`; Qwen4 128k reloads 10.6 -> 0.28 MB, greedy decode 58.31 -> 48.76 ms (`1798221236`) |
| `#142` `profile/who-reads-whom` | Draft | Rebase and merge | Producer-to-consumer GDDR traffic attribution in `profile` and `cargo xtask plan` |
| `#89`-`#94` | 1 Open, 5 Draft | Batch-rebase and merge | Type-safety cleanups: `VcMode`, `CaptureFailure`, `CatchUp`, `Grown`, `PlainTranspose`, profiler `Mailbox` |
| `#262` `perf/startup-card-threads` | Draft | Silicon-validate, then merge | Per-card server threads in `mesh_pair.rs`; cuts dummy Qwen4 warm trace build 173 s -> 89-104 s |
| `#194` `fix/e1-receiver-hardening` | Draft | Silicon-validate, then merge | Random session starts, strict sequence checks, 10 ms anomaly abort on E1 (+380 B of 61,440 B) |
| `glimmer/drafting` (local branch) | Un-PR'd | Next | Assistant-model speculative drafting for Glimmer (3 users at 256k, rounds of 8) |
| `#104` `perrun/chain` | Draft | Park / close | Persistent 8-matmul decode chain experiment (124.9 vs 171.0 us); keep summary in learnings |
| `#67` `nvme-kv-staging` | Open | Defer | Wait for paged KV cache in [serving-and-models.md](serving-and-models.md); host RAM prefix cache covers immediate need |

## Implementation steps

### Step 1: Merge the ready PRs (`#264`, `#280`, `#281`, `#142`, `#89`-`#94`)

1. Merge `#264`, `#280`, and `#281` in order. Note that `#280` shares test code with Qwen4's `silicon_serve` gate;
   re-run `qwen4_serves_on_two_cards` once after merging if anything changed in shared helpers.
2. Rebase `#142` (`profile/who-reads-whom`) onto `main`, confirm `cargo test -p tt-kernels` and unit tests of `xtask`
   pass, and merge.
3. Rebase `#89`-`#94` onto `main` as a single maintenance pass (or merge individually), verifying:
   ```bash
   cargo fmt --all --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   cargo clippy --workspace --all-targets --features tt-tests/silicon -- -D warnings
   ```
   Close `#104` only after confirming its key result (design 2: 124.9 vs 171.0 us; design 1 killed) is recorded in
   [failed-approaches.md](../learnings/failed-approaches.md). Leave `#67` open with a note deferring it until paged KV
   lands.

### Step 2: Silicon-validate and merge `#262` and `#194`

#### `#262` (`perf/startup-card-threads`)
Per-card server threads in [mesh_pair.rs](../../crates/burn-tt/src/mesh_pair.rs) are the direct precursor to the N-card
thread pool in [configurable-multi-card.md](configurable-multi-card.md). It has only run on dummy cards so far.

1. Run the paired-card gates under the full-card lock:
   ```bash
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter step296_dp_ethernet
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter silicon_pipeline_qwen4
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter step398_glimmer::four_sequences
   ```
2. Time one real Qwen4 128k warm `tt-serve` start before and after `#262` (with pinned `TT_BLOCK_CHOICES`). Record the
   before/after startup times in [performance-log.md](../learnings/performance-log.md) and update
   [performance-scoreboard.md](../learnings/performance-scoreboard.md).
3. Merge once all gates and the server start pass with matching logits/tokens.

#### `#194` (`fix/e1-receiver-hardening`)
Hardens `eth_e1` before we add ring forwarding in [configurable-multi-card.md](configurable-multi-card.md).

1. Run the full Ethernet and mesh silicon gates under `/mnt/nvme/tt-lock.sh all`:
   ```bash
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter silicon_link_bringup
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter silicon_eth_link
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter step296_dp_ethernet
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter silicon_tp_gather
   /mnt/nvme/tt-lock.sh all cargo xtask silicon --release --device 0 --filter silicon_mesh_stream
   cargo xtask silicon --release --device 0 --filter step12_mnist
   ```
2. Run a 3-pair A/B/B/A benchmark of `silicon_bench_mesh_exchange` (`main` vs `#194`) to confirm exchange latency
   stays within noise (<= 0.5% regression on models).
3. Confirm `step402_e1_receiver_hardening` negative controls still pass on `ttsim` after any rebase, then merge.

### Step 3: Root-cause and fix the `#266` multicast hang

**Observed failure.** On 2026-12-25, a Muse Glimmer 1.5 server running `#266` (weight streaming) with `#268` and
drafting hung card 0 after 5.5 minutes of mixed traffic. The 14 stuck cores formed one of `#266`'s multicast rectangles
**without its sender**, and NoC #1 stayed jammed until both cards were reset.

**Cause and fix (2026-12-25).** A weight sender's chunk went out as seven multicast requests, each reserving its own path;
a documented Blackhole bug can lose a flit when such a reservation is refused by the one before it. The mover now links
an entry's requests and waits between entries: half the model ran 38,700 chunks and rounds on card 0, where it hung
after 2,652 without the fix ([operating
notes](../learnings/silicon-operating-notes.md#a-multicast-that-never-ends)). A sender inside its rectangle (what `#266`
added) and pruned barriers are in the run that passed too, so neither hangs by itself. Shared scratch was in neither run.

- [x] A reproducer on one card, the stuck tile named (`TT_STALL_DUMP=1`), the fix in
  [mover.rs](../../crates/tt-firmware/src/mover.rs), `step172`, `step173`, `step218`, `step274` and `step12_mnist`.
- [x] The reproducer kept as a stress test, `stress_glimmer` (chunks and decode steps): 16,645 replays on card 0, no hang
  (`1798231629`).
- [x] `step445_weight_stream` (`1798231548`) and `step398_glimmer::four_sequences` (`1798232852`) on `#266` with the fix.
- [x] A **30-minute** `tt-serve-soak` against Muse Glimmer 1.5 with `#266` and `#268`: 168 replies, no hang or failure
  ([log](../learnings/performance-log.md#muse-glimmer-15-at-256k-with-streamed-weights-and-the-faster-attention-and-30-minutes-of-its-server-2026-12-25-cards-0-and-1)).
- [ ] Merge `#266`, and `#268` after
  it. After merging, rebase `glimmer/drafting` onto `main` for Phase 4.

### Step 4: Reclaim `profile` firmware headroom

Files: [mover.rs](../../crates/tt-firmware/src/mover.rs), `crates/tt-isa/src/dm.rs`.

1. Inspect the largest `profile`-only symbols with `cargo xtask fw-size` and `nm`/objdump on the built ELF in
   `crates/tt-firmware/target/riscv32im-unknown-none-elf/release/`.
2. Outline cold `#[cfg(feature = "profile")]` timestamping blocks out of `dm_b::run_record` and `dm_nc`'s hot switch
   into `#[inline(never)]` helpers so duplicated inline stamp sequences compile once.
3. Reclaim mailbox bytes left behind by retired encoded reads (`dm::RESERVED_ENDPOINTS` in `crates/tt-isa/src/dm.rs`),
   verifying `tt_isa::l1::REGIONS` remains ordered and disjoint at compile time.
4. **Verification:**
   - `cargo xtask fw-size` reports **>= 4 KiB** free in `profile dm_b` and **>= 2 KiB** free in `profile dm_nc`.
   - Firmware clippy passes with and without `--features profile`.
   - `cargo test -p tt-tests --test step172_encoded_reads --test step173_mover_differential` passes.
   - A/B/B/A on `safe` firmware confirms <= 0.5% regression on `step12_mnist` or a Qwen4 4-layer bench.

### Step 5: Trace snapshots, what is left

A generator's build, on one card or two, is kept on disk and put back at the next start with `TT_TRACE_SNAPSHOTS=1`
([trace snapshots](../guide/traced-execution.md#trace-snapshots); gates `step471_trace_snapshot`,
`step388_layer_pipeline` and `step474_pair_snapshot`). Left:

1. **On by default**, once served models have started from them for a while.
2. **The tensor-parallel device** (`burn_tt::tp`), if a served model uses it: its engine's table of split and pending
   buffers would be kept beside both cards' halves.
3. **Cache eviction.** Nothing but a setup's last snapshot is ever removed from `$TT_CACHE_DIR`.

## Done when

- [ ] `#264`, `#280`, `#281`, `#142`, `#89`-`#94`, `#262`, and `#194` are merged on `main` (alongside already-merged
  `#279`).
- [ ] The `#266` card-0 NoC #1 hang is root-caused and fixed with a stress gate; `#266` and `#268` are merged after a
  30-minute `tt-serve-soak` pass on Muse Glimmer 1.5.
- [ ] `cargo xtask fw-size` shows >= 4 KiB free in `profile dm_b` and >= 2 KiB free in `profile dm_nc`.
- [x] Verified on-disk trace snapshots pass perturbed-placement negative controls on `ttsim` and silicon, and cut
  Qwen4 128k warm trace-build time from 148 s to 7.7 s.
- [ ] [performance-scoreboard.md](../learnings/performance-scoreboard.md) and
  [performance-log.md](../learnings/performance-log.md) record the new startup, `#262`, `#281`, `#266`, and `#268`
  numbers, and completed items leave [roadmap.md](roadmap.md).
