# Configuration: environment variables

Every environment variable a user or contributor can set, grouped by what it is for. The defaults are the measured
best; a normal run sets none. Command-line options are elsewhere: [xtask](../../xtask/README.md),
[tt-serve](../../crates/tt-serve/README.md), and `tt-mnist --help` for the example. What a *model* reads (lengths, storage
plans, chunk sizes) is in the README beside it, `crates/tt-models/src/<model>/README.md`.

How to read the tables: the default is the first value, "on" means on unless `0`, "off" means off unless `1`. Most
variables are read when a device is attached or a session opens, some at first use and then kept for the process, so
set them before the process starts.

**A typo in a name is silent:** nothing checks that a `TT_*` variable exists. A bad *value* is refused by name for the
variables marked †; the others may treat it as the default. A retired variable is refused by name
([below](#retired-variables)).

**Setting any `TT_*` variable separates the caches.** Every variable whose name starts with `TT_`, even one nobody
reads, is part of the key of the measured block choices and the residency plans, except the ones that cannot change a
product (`NOT_KNOBS` in `crates/tt-kernels/src/cache.rs`). A run with a knob set therefore measures and plans again the
first time, and never reuses what a run without it kept.

## Attaching a device

`TtConfig::from_env()` reads these; the attach a first op does uses it, and so does the `tt-tests` harness.
`crates/burn-tt/src/{registry,topology,numerics,server}.rs`.

| Variable | Values, default first | Effect |
|---|---|---|
| `TT_TOPOLOGY` † | the device's own card, `0`, `0,1`, `tp:0,1` | The card or cards behind one `TtDevice`. `0,1`: a mesh that shares each matmul. `tp:0,1`: two cards tensor parallel ([multi-card.md](multi-card.md)). |
| `TT_TILES` † | `all`, a count | Tensix tiles a card computes on. |
| `TT_NUMERICS` † | `reference`, `performance` | The numeric contract ([ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md)). Model drivers choose theirs in code. |
| `TT_EXACT_MATMUL` † | `0`, `1` | Matmuls accumulate in exact F32, `k` in order, on the SFPU (`MatmulMode::Exact`). Validation only: thousands of times slower. |
| `TT_ACCURATE_MATMUL` † | `0`, `1` | Matmuls as integer slices on the Matrix Unit (`MatmulMode::Accurate`), within a derived bound of exact. Not together with `TT_EXACT_MATMUL`. |
| `TT_MATH` † | `precise`, `approx` | `approx` runs faster, bounded twins of `exp`, `log`, `recip`, `sigmoid`, `tanh` and `gelu` (`crates/tt-kernels/src/sfpu/approx.rs`). |

## How a run executes

None of these changes the bits under the reference contract.

| Variable | Values, default first | Effect |
|---|---|---|
| `TT_SPREAD` † | `work:64:4` eager and `all` in a capture; `all`, a count, `work:<share>[:<min>]` | How many tiles an op runs on. Eager ops pay the host for each tile, replayed ones do not. Set, it rules both. |
| `TT_PIPELINE` † | `1`, `0` | Overlap a tile's data moves with its compute. `0` runs blocks one after another; ownership (B reads, NC writes) stays. |
| `TT_BATCH` | on | Ops queue on the movers and sync when the host needs a result. `0` waits after every op: the way to find which op failed. |
| `TT_HOST_DMA` † | `1`, `0` | Tensors cross PCIe by the card's DMA through a pinned 1 GiB hugepage. `0`, or no free hugepage: by host loads and stores through a BAR, far slower (the session says so once). |
| `TT_TILIZE` † | `host`, `card` | Where tensors take the tile layout. `card` was slower at every size measured. |
| `TT_NGRAM_TABLE` † | automatic, `storage`, `ram` | Where Qwen4's n-gram table is read from ([ADR 0007](../adr/0007-ngram-embedding-tables-stay-host-resident.md)). Automatic: storage, or RAM when the disk is rotational and the memory is there. |
| `TT_CHUNK_REUSE` | on where supported, `1`, `0` | Prefill chunk traces reuse the GDDR of their own intermediates. `1` makes an unsupported model an error; `0` turns it off. |
| `TT_CAPTURE_REUSE` | off | The same reuse for every capture ([traced-execution.md](traced-execution.md)). |
| `TT_SCRATCH_SHARING` | on | A session's planned traces share their working GDDR with each other ([traced-execution.md](traced-execution.md#working-gddr)). `0` turns it off. |

## Seeing what happened

| Variable | Values | Effect |
|---|---|---|
| `TT_REPORT` | `1` | Prints a table at exit: each op's calls, where its results were made, the bytes it moved over PCIe. The worklist for a new model. |
| `TT_STRICT` | `1` | A download a host op causes, or a host-staged matmul, panics with the op's name (`burn_tt::set_strict`, `strictly`, `host_ok`). |
| `TT_TRACE_FALLBACK` | any | A backtrace whenever a device tensor is downloaded for a host op. |
| `TT_HOST_TIMES` | `1` | The server thread's time by stage, printed on detach. |
| `TT_MODELS_TRACE` | any | `tt-models` prints each forward's time, and why a sampled capture was refused. |
| `TT_STALL_DUMP` | `1` | When a mover's list does not finish, prints what the tile was doing. |

## Caches

`crates/tt-kernels/src/cache.rs`. Deleting the directory is always safe; the next run measures and plans again.
What is removed by itself: [traced-execution.md](traced-execution.md#kept-on-disk).

| Variable | Default | Effect |
|---|---|---|
| `TT_CACHE` | on | `0`, `off` or `false`: neither read nor write the on-disk caches. |
| `TT_CACHE_DIR` | `$XDG_CACHE_HOME/metalium-rs`, else `~/.cache/metalium-rs` | Where they are. |
| `TT_BLOCK_CHOICES` | unset | A file of measured block choices to use and extend instead of the cache's, to pin two runs to the same products. |
| `TT_TRACE_SNAPSHOTS` | on in `tt-serve`, else off | `1`, `on` or `true`: a generator's traces are kept on disk and put back at the next start ([trace snapshots](traced-execution.md#trace-snapshots)). Anything else: not. |
| `TT_TRACE_SNAPSHOTS_GB` | 40 | The disk space, in GB, all of them may take. |

## Profiling

Needs firmware built with the `profile` cargo feature (`--profile` on `cargo xtask silicon` and `bench` adds it and
sets `TT_PROFILE` for each test); without it `TT_PROFILE` is refused. What each table means and which question it
answers is in [profiling.md](../learnings/profiling.md). Read in `crates/burn-tt/src/profile.rs`.

| Variable | Values, default first | Effect |
|---|---|---|
| `TT_PROFILE` | unset, a directory, a `.json` path | A directory: the profile mode, written on detach under `chip<N>/`. A `.json` path: every raw timestamp of one card, as a Chrome trace. `{chip}` becomes the card's number. |
| `TT_PROFILE_DETAIL` | ops, `full`, `pipeline`, `release` | What is stamped besides an op's phases. |
| `TT_PROFILE_FROM` | the first op; an index, a label, a section | Where each trace's stamped windows start. |
| `TT_PROFILE_PUSH` | on | The math role's pushing and its wait afterwards. |
| `TT_PROFILE_TOTALS` | on | What RISC-V B did in each op, summed. Not with `full` or `pipeline`. |
| `TT_PROFILE_ENTRIES` | off | Times each list entry by kind. It slows entry-bound ops: take op times from another run. |
| `TT_PROFILE_COUNTERS` | unset, `compute`, `pack`, `unpack`, `noc` | One set of hardware counters a run. Default or `pipeline` detail only. |
| `TT_SECTIONS` | off | Ops carry the name of the model section that queued them (`burn_tt::profile::section`). Fusion stops at section boundaries. |

## Tuning knobs

For A/B measurements in one build: each turns off a default that won, or tries a value beside it. They are not
settings to ship with, and one whose question is closed is deleted
([failed-approaches.md](../learnings/failed-approaches.md)).

**Matmul plans** ([matmul.md](matmul.md)); `crates/tt-kernels/src/{tensor,matmul}.rs`

| Variable | Default | Values |
|---|---|---|
| `TT_MATMUL_BLOCK` † | `measured` | `off`, `auto` (the model's choice), `measured` (candidates timed on the card), or a block `mb,kq,nb`. |
| `TT_OPERAND_REUSE` † | `auto` | `off`, `auto`, `pull[:h[,b]]`, `mcast[:a\|b\|ab]`: how units share reads of an operand. |
| `TT_DST_SUBBLOCKS` | on | Blocked products hold their outputs in `Dst` subblocks. |
| `TT_PAIR_ORDER` † | `auto` | `faces`, `phases`, `auto`; `srca`, `srcb` and `tiles` are probes. The order the Matrix Unit visits tile pairs in. |
| `TT_DERIVED_FIDELITY` | off | Only the fidelity phases the operands' formats need. The bits differ where a product overflows F32. |
| `TT_WEIGHT_COLUMNS` | on | Stored weights laid by column, one copy. |
| `TT_EVEN_DEAL` | on | A one-row product deals its columns evenly over the units that read ahead too. |
| `TT_COL_ONCE` | on | A column broadcast runs by tile rows. |

**Reading ahead** ([architecture.md](architecture.md)); `crates/tt-kernels/src/{session/bringup,session/tuning,dm}.rs`

| Variable | Default | Values |
|---|---|---|
| `TT_STREAM_PREFETCH`, `TT_BUSY_PREFETCH`, `TT_READ_AHEAD_EARLY` | on | The next product's weights read before its barrier. |
| `TT_PREFETCH_UNITS`, `TT_STREAM_PREFETCH_UNITS` | 40 | Units that read ahead. |
| `TT_THIN_STREAM_UNITS`, `TT_THIN_STREAM_UNITS_BF16` | 64, 96 | Units a one-row product runs on, by the weight's format. |
| `TT_PREFETCH_ANCHOR` | the unit's own last product | `last` (the last streaming product), `own-oldest`: what a unit's read-ahead waits for. |
| `TT_IN_FLIGHT_CAP` | 8 | B's reads in flight. |
| `TT_PREFETCH_CAP` | 2; 1 with column weights | Read-ahead reads in flight; `0` is the tile's cap. |
| `TT_STREAM_CAP`, `TT_STREAM_CAP_BF16` | 2, 3 | A weight stream's reads in flight; `0` is the tile's cap. |

**Captures** ([l1-residency.md](l1-residency.md), [traced-execution.md](traced-execution.md)); `session/{bringup,tuning}.rs`

| Variable | Default | Values |
|---|---|---|
| `TT_RESIDENCY` | on | Captures are planned to keep intermediates in L1. |
| `TT_RESIDENCY_REGION` | planned, at most 96 KiB | A fixed region, in bytes. |
| `TT_RESIDENCY_ROWS` | `held:2` | `gddr`, `mcast`, `held:<h>`: how a product's rows reach their readers. |
| `TT_RESIDENCY_DROP` | on | Skip the GDDR write of a tensor every reader takes from L1. |
| `TT_L1_REGION` | 0 | Bytes kept at the top of each unit's `DATA`. |
| `TT_TRACE_ARENA` | on | The region may go above `DATA` where `DATA` has too little room. |
| `TT_BARRIER_RELEASE`, `TT_BARRIER_PRUNE` | on | Unit 0 multicasts a barrier's release instead of every unit polling it; a capture drops barriers nothing depends on. |
| `TT_MOVER_RESTORE` | on | The movers restore a trace's evicted programs from GDDR. |
| `TT_TTINSN` | on | The math role runs fused `.ttinsn` code ([kernel-fusion.md](kernel-fusion.md)). |

**Fusion and composed ops**; `crates/burn-tt/src/`

| Variable | Default | Values |
|---|---|---|
| `TT_CHAIN_FUSION`, `TT_CHAIN_REACH` | on | Element-wise chains fuse; they may span more than one shape. |
| `TT_RMS_NORM_SCALED`, `TT_ROW_PRODUCTS` | on | `rms_norm` and `row_products` as native ops, not the module's composition. |
| `TT_SOFTMAX_ROWS` | long rows | `1` every row, `0` never: softmax of whole rows as one op. |

**Tensor parallel** ([multi-card.md](multi-card.md)); `crates/burn-tt/src/tp.rs`, `crates/burn-tt/src/tp/layout.rs`

| Variable | Default | Values |
|---|---|---|
| `TT_ROW_PARALLEL` † | `chain` | `chain`, or `halves` (two `K` halves added in F32). Changes the bits. |
| `TT_TP_RESERVE_TILES` † | 1024 | Tiles reserved for landing exchanges. |
| `TT_TP_EXCHANGES` † | `all` | `none` skips the exchanges to meter them. **The results are wrong.** |

## Guards and diagnostics

| Variable | Default | Effect |
|---|---|---|
| `TT_CONTAIN` | enforce | `report` or `off` let a mover list name L1 outside `DATA`. **Leave it on for silicon:** such a list can overwrite the mover's own key, ring or image. |
| `TT_CHECK_REPLAY_RECORDS` | on in debug builds | Checks a replay's records against the capture. |
| `TT_PROBE_*` | unset | Development probes. The names and what each prints: `git grep -n '"TT_PROBE_' crates`. |
| `TT_ROUTER_COMPARE` | off | Qwen4's router diagnostic, for its own probe. |

## Tests, the simulator and the silicon runner

| Variable | Default | Effect |
|---|---|---|
| `TT_SILICON_DEVICE` | `0` | The card a silicon test uses; `cargo xtask silicon --device` sets it. |
| `TT_SILICON_CARDS` | the cards from 0 on | The cards a silicon test of several opens, with commas between (`2,3`), in order. |
| `TT_LOCK_CARD`, `TT_LOCK_PCI` | set by the host's card lock | The cards this job holds (`0`, `1`, `all`) and their PCI addresses. The runner refuses a card job without the first ([xtask](../../xtask/README.md)). Do not set them by hand. |
| `TT_SMI` | `~/.tenstorrent-venv/bin/tt-smi`, else `PATH` | The `tt-smi` that `cargo xtask card-reset` runs. |
| `TT_TTSIM_LIB`, `TT_TTSIM_LIB_X2`, `TT_TTSIM_LIB_X4` | `vendor/libttsim_bh*.so` | The one-, two- and four-chip simulator libraries. |
| `TT_FORK_TIMEOUT_SECS` | 3600 | A forked gate's time limit; `0` waits for ever, for a debugger. |
| `TT_BLESS` | off | `1` rewrites the golden the selected test compares with. Only for an explained change. |
| `TT_GOLDEN_FULL` | unset | Any value: also writes the tile-op golden in full under `target/tile_op_golden/`, to see what differs. |
| `TT_DUMMY`, `TT_DUMMY_FIXTURE` | off | Traces built on dummy cards, and the chip fixture they imitate ([tt-dummy](../../crates/tt-dummy/README.md)). |
| `TT_PLAN_DIR`, `TT_PLAN_RUN`, `TT_PLAN_COST`, `TT_PLAN_CARD_RUNS`, `TT_PLAN_CARD_CACHE` | set by `cargo xtask plan` | Where a plan goes, its cost model, and the card runs and cache it is compared with. |
| `STEP26_CASE` | unset | Runs one case of `step26_sfpu_isa`. |
| `STRESS_SECS`, `STRESS_TILES` | per test | The soak tests' length and tile counts. |

**A bench's or probe's own variables** (`TT_GEN_*` for the model benches, `TT_INKLING_*`, `TT_QWEN4_LAYERS`, `AGG_*`,
`SWEEP_TILES`, ...) are described at the top of its file. To list them:

```bash
git grep -n 'env::var\|env(' crates/tt-tests/tests/<bench>.rs
```

## Building and fetching

| Variable | Default | Effect |
|---|---|---|
| `TT_ISA_DOCS` | `vendor/tt-isa-documentation` | Another checkout of the ISA documentation for the generators; the pinned digest is still checked. |
| `TT_FIRMWARE_OVERRIDE` | unset | A directory of firmware images to embed instead of the built ones, for an A/B of two firmwares. Never for a build that ships. |

## Retired variables

Refused by name, with what replaced them, so that an old script fails instead of quietly doing something else:
`TT_EXACT`, `TT_EXECUTION`, `TT_SCATTER`, `TT_ELTWISE`, `TT_WEIGHT_LAYOUT`, `TT_SUB_TRACES`, and in tensor parallel
`TT_TP_LAYOUT`, `TT_TP_GATHER`, `TT_TP_PARTIALS`, `TT_TP_DENSE`, `TT_TP_SUM`.

## Adding a variable

Add one only for a measured need. Refuse a bad value by name, state the default beside the read, and add it here. If it
cannot change a product's programs, lists or timing, add it to `NOT_KNOBS`, or every run that sets it plans and
measures from cold.
