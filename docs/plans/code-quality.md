# Plan: workspace-wide Rust code quality remediation

**Goal.** Eliminate concrete soundness and hardware-safety defects, install mechanical lint/CI/ratchet enforcement,
decompose every god file (starting with `session.rs`, `tensor.rs`, `server.rs`, `ops.rs`, `mover.rs`, and the largest
model files), converge duplicated abstractions onto clean traits, replace primitive obsession and scattered `env::var`
switches with typed enums/configs, and consolidate `tt-tests`' 459 standalone integration binaries — executed by parallel
agents with strictly disjoint file ownership.

Standards enforced by every workstream live in
[`.agents/skills/rust-code-quality/SKILL.md`](../../.agents/skills/rust-code-quality/SKILL.md).

## Policy decisions

- **Mechanical enforcement:** Add `[workspace.lints]`, `clippy.toml`, `rustfmt.toml`, CI/`prek.toml` parity, and an
  automated `cargo xtask check-quality` ratchet (`xtask/quality-ratchet.toml`) covering max file LOC,
  `#[allow(clippy::...)]`, non-test `unwrap`, `expect`/`panic!` where outside input is read, raw `env::var`, undocumented `unsafe`, and dep-free
  boundaries.
- **Judgement stays judgement.** The items below name many `too_many_arguments`, caches, panics and `String` errors. Each
  is a place to look, not a count to clear:
  - group arguments that belong together. Most of the functions over Clippy's 7 do repeat the same groups (below, `W1.D`):
    those go into shared types. One whose arguments have nothing in common keeps its `allow`, with the reason;
  - bound a cache only where its keys were seen to grow without end, with a measurement of what eviction costs;
  - remove an `expect` or `panic!` where a request, a file or the hardware can cause it; one that states an invariant stays;
  - a typed error where a caller acts on it, one a subject; text where it is only printed.
- **Full workspace scope:** Cover all runtime/library crates (`tt-isa`, `tt-firmware`, `tt-firmware-images`,
  `tt-device`, `tt-kmd`, `tt-layout`, `tt-kernels`, `burn-tt`, `tt-models`, `tt-serve`, `tt-quant`, `tt-mnist`,
  `tt-dummy`), plus `xtask` and `tt-tests` binary consolidation.
- **Dependency policy:** Keep `tt-isa` and `tt-firmware` strictly dependency-free (`no_std`). Lightweight standard
  helper crates (`thiserror`, `bitflags`) are permitted in host crates where they cleanly eliminate boilerplate. Keep
  shared versions centralized in `[workspace.dependencies]` and preserve `check-no-sim-in-ship` and
  `check-no-flex-in-backend`.
- **Plan integration:** This plan supersedes Step 5 of [serving-and-models.md](serving-and-models.md).

## Where it stands

Baseline measured across **591,276 LOC** (18 workspace crates + excluded `tt-firmware`):

| Category | Current state |
|---|---|
| **God files** | Files that do several jobs: `cargo xtask check-quality --list` names every file over 1,000 lines, and `xtask/quality-ratchet.toml` holds those over 2,500 with a reason each. |
| **Soundness & safety (P0)** | Two gaps: `HostMemory`'s safe methods hold only while no DMA is under way (`W1.C`), and a mesh group's `CardBuffers` points into engines that are also used through `&mut` (`W3.D`). 39 `static mut`s in the firmware (`W1.B`). Undocumented `unsafe`: 53 in the firmware, 25 on the host. |
| **Structural perf debt** | `Session::replay_inner` clones ~120 `Vec`s (~123 heap allocs/replay) to fight borrow-checker conflicts on the 145-field struct; `burn-tt/src/server/queue.rs::submit` allocates 2 `Box<dyn FnOnce>` closures, locks 5–6 global `Mutex`es, and calls `Instant::now()` 3× per op; `tt-device/src/device.rs::plan()` allocates `Vec<Chunk>` on every MMIO read/write (`write32_fenced` pays 3 allocs for 4 bytes). |
| **Trait deficit & duplication** | `tt-kernels` has **2 traits in 157.5k LOC** (`OpPadding`, `Microkernel`); `burn-tt` repeats 6× per-op `Engine` boilerplate and **35× `fn cast` (`Box<dyn Any>`)**; `tt-models` has 4 parallel traced runners (~8.6k LOC) with no shared trait, 6–7× duplicated `Mlp`/`RmsNorm`/`ToF32`/mmap-loader/KV-cache blocks, and two 400+ LOC copies of `ExpertBank`; `tt-serve` has 13+ `enum Model` switch tables. |
| **Lints & CI gaps** | Three lints of `[workspace.lints]` still at `allow`, by sites on the host and in the firmware: `elided_lifetimes_in_paths` (90 and 1), `undocumented_unsafe_blocks` (25 and 51), `unsafe_op_in_unsafe_fn` (24, all in `tt-kmd/src/mapping.rs`, and 39); **330 allowed Clippy lints** (252 `too_many_arguments` up to 18 params, which the ratchet counts by themselves outside tests; 37 `type_complexity`); 245 functions over the 120 lines of `clippy.toml` (`too_many_lines`, off). |
| **Panics, config & globals** | 1,208 non-test `.unwrap()`s, 25 non-test `.expect()`s and 5 `panic!()`s and their kin where outside input is read (`cargo xtask check-quality --list`); **151 non-test `env::var` reads** (56 `tt-kernels`, 36 `burn-tt`, 16 `xtask`, 43 in the other crates that have any); ~240+ non-test statics/thread-locals across `tt-kernels` (~185) and `burn-tt` (~57+); 132 unconditional `pub fn probe_*` hooks in `tt-kernels`. |
| **Tests & tooling drag** | `tt-tests` builds **459 standalone integration test binaries** (208k LOC; 41–107 GB `target/debug`, forcing CI to delete ~20 GB of runner SDKs) with **169 copy-pasted `with_session` helpers**; `xtask` (19.9k LOC) has 8 manual CLI parsers, 3 JSON parsers (one with a UTF-8 slice panic), 27 `Command::new` sites, and missing card lock in `conformance --silicon`. |

## Order of work

**Two passes.** A workstream first **splits** its files, then **improves** them. No workstream waits for another's
number: each declares **disjoint Owned Files**, so agents work at once in worktrees of their own.

1. **Split.** Every hand-written production file that does several jobs is cut into modules by responsibility, whether or
   not its workstream's scope below names it. `cargo xtask check-quality --list` names the files over 1,000 lines, which
   are the ones to look at; one that does a single job stays whole. Code moves and nothing else changes: no renames, no new types, no reworded comments. Public paths stay, through
   re-exports. A file stays as its module's root beside a folder of the same name (`dm.rs` beside `dm/`), so links to it
   and its history hold. Largest first.
2. **Improve.** The rest of each scope: types, traits, errors, borrow splits, configuration, `unsafe` proofs. A
   workstream starts this once its split is in and what it uses is there: `W1.D`'s primitives for `W2.*`, `W2.C`'s `SfpuOp`
   for `W3.B` and `W3.E`, `W3.A`'s engine traits for `W3.C`, `W4.A` and `W4.B` for `W5.A`-`W5.D`.

The numbers group the work by layer; the barrier at a layer's end lists the checks that all of it passes together.

### Agent rules (apply to every workstream)

1. Load [`.agents/skills/rust-code-quality/SKILL.md`](../../.agents/skills/rust-code-quality/SKILL.md) before editing.
2. Edit **only** your workstream's **Owned Files** (plus lowering your crate's ceiling in `xtask/quality-ratchet.toml`).
   If you need a cross-workstream signature change, add a minimal compatibility shim or defer it to the barrier —
   never edit a sibling workstream's files.
3. Preserve behavior on structural splits:
   - A split's pull request shows that only code moved: the same functions, token for token, before and after.
   - Byte-identical `TT_PROBE_TRACE_DIGEST=1` on `tt-kernels` and `burn-tt` moves.
   - Non-regression on `cargo xtask fw-size` (default and `--features profile`).
   - `<= 0.5%` regression on release silicon benches.
4. Respect all 10 accepted ADRs ([0001](../adr/0001-llm-support-is-generic-across-architectures-not-model-specific.md)–[0010](../adr/0010-a-tensor-holds-its-gddr-until-its-last-handle-drops.md)) and `AGENTS.md` contracts.
5. **Open pull requests:** `#90`–`#94` change files split here. The workstream that owns the file carries the change over,
   if it has not merged first.

---

## Wave 1 — Low-level foundations, `tt-kernels` primitives & `xtask` (5 parallel agents)

### `W1.A` — `tt-isa` typed protocols, enums, `core::error::Error` & module splits
- **Owned files:** `crates/tt-isa/src/**` (excluding generated `isa/generated.rs` and `cfg/generated.rs`; retain additive compatibility aliases for symbols consumed by `tt-firmware` until Barrier 1).
- **Scope:**
  - Implement `core::error::Error` (stable in `no_std` since 1.81; MSRV 1.85) on all 20 error enums; unify duplicate `EncodeError` (`isa`, `sfpu`, `backend`) and `RequestError` (`noc::niu`, `noc::atomic`).
  - Introduce zero-cost `#[repr(u32)] DmError` & `EthMoverError` (eliminating `Result<(), u32>` smuggling like `IS_CALL`), `#[repr(transparent)] L1Addr(u32)` with `From<L1Addr> for u64`, `MoverEntry([u32; 8])`, typed `dm::Op`/`mailbox::Status`/`eth::mover::Event`, and named flag newtypes for `dm/record/{gather,runs}.rs` (`GATHER`, `READ_RUN`, `WRITE_RUN`, `FILL_PAD` — naming missing bits `0..4`).
  - Wire existing `sfpu::LReg` and mode enums into `sfpu.rs` encoders (`loadi`, `mul`, `mad`, `store`, `load`, `add`, `sub`, `load_f32`).
  - `dm/entry.rs`: convert the 471-LOC `Entry::decode` `if`-chain to `match` and check `w[6] == 0 && w[7] == 0` on `READ | WRITE`.
  - `dm/record/expand.rs`: break up the 452-LOC `expand_for` (preserve hot/cold `#[inline]` placement for RV32 `fw-size`).
  - Remove 4 `too_many_arguments`, the doc comment written twice on `Entry::decode` (`dm/entry.rs`), and unused empty `profile` feature if dead.
- **Gate:** `cargo test -p tt-isa`, `cargo clippy -p tt-isa --all-targets -- -D warnings`, `cargo xtask gen-isa --check`, `cargo xtask gen-cfg --check`.

### `W1.B` — `tt-firmware` & `tt-firmware-images` modularization, `LocalCell` & `SAFETY:` hygiene
- **Owned files:** `crates/tt-firmware/src/**`, `crates/tt-firmware-images/src/**`, `crates/tt-firmware-images/build.rs`.
- **Scope:**
  - Turn `mover.rs` and the 15 files of `mover/` it takes in with `include!` into a proper generic/`const`-generic library module: each file becomes a `mod` with its own `use`s, and `M` and `GATHER_PROBE`, which the binaries define, become its parameters. A module path moves the code (silicon-operating-notes, "RISCV B's code placement"), so this needs timing on silicon. Call `Mover::permits` inside `exec` (removing duplicated 24/5-op `matches!` tables) and unify `run_loop` with `run_entries_based`.
  - `bin/eth_e1/`: unify the `txq_*` helpers (`link.rs`) and the duplicate quiesce loops (in `ring_main` and `firmware_main`); replace raw `(u8, u8, u32)` with `Endpoint` (removing the `type_complexity` allow in `transfer.rs`); eliminate both runtime `unreachable!()` calls (`link.rs`).
  - Unify the 5 NIU request writers (`noc.rs`) and the 5 `rd`/`wr` copies; a `stream.rs` for `run_stream` and `push_body` beside `corpus.rs`'s other parts moves the role images' code.
  - Migrate the remaining 39 `static mut` globals (31 in `mover/`, 5 in `noc.rs`, 3 in `corpus.rs`) to `LocalCell<T>` (`cell.rs`), one cell a field where fields are set apart (silicon-operating-notes, "RISCV B's image budget").
  - Add `// SAFETY:` comments to all ~65 undocumented `unsafe` blocks, fix `fused.rs:43` `asm!("nop")` options, and flip `undocumented_unsafe_blocks = "deny"` in firmware.
  - Add `TxnId::from_const<const N: u8>()` to remove all 9 `const` panics; remove stale `too_many_arguments` on `issue_host` (`noc.rs`) and the remaining 8.
  - Deduplicate `tt-firmware-images` `BINARIES`/`ENTRIES` lists and gate ~15 dev/probe images behind a feature so shipped builds do not embed them.
- **Gate:** Firmware clippy (default + `--features profile`), `cargo xtask fw-size` (**>= 4 KiB** free `profile dm_b`, **>= 2 KiB** free `profile dm_nc`), `step172_encoded_reads`, `step173_mover_differential`, `step12_mnist`.

### `W1.C` — `tt-device`, `tt-kmd` & `tt-layout` zero-alloc MMIO, error ergonomics & deduplication
- **Owned files:** `crates/tt-device/src/**`, `crates/tt-kmd/src/**`, `crates/tt-layout/src/**`.
- **Scope:**
  - `tt-device`: replace `Device::plan() -> Result<Vec<Chunk>>` with zero-alloc `ChunkIter`; replace `FencedWrite`'s `Vec<(u64, Vec<u8>)>` with stack/slice backing (cutting 3 allocs per `write32_fenced`); unify `read_memory`/`read_unchecked` into `transfer()`; fold `TransportError` into `WaitError::Transport` (eliminating 5 nested `Result<Result<_, _>, _>`); add typed `TransportError` variants replacing `io::Error::other(format!(...))`; adopt typed `TelemetryTag`/`ArcMsg`/`ts::CNTL`; yield in `arc_message` spin loop; (`device/window.rs` is split off); remove stale Phase/date comments.
  - `tt-kmd`: introduce typed enums for `mapping_id`, `lock`, `pin`, `Niu`, and `Ordering`; unify `bar_read`/`bar_write` onto `check_bounds()`; eliminate remaining `.unwrap()` via `chunks_exact`/`first_chunk`; add typed `TransportError` variants; remove 1 `too_many_arguments` and stale Phase 9 comment.
  - `tt-layout`: implement `core::error::Error` for `LayoutError`; factor `to_fp32`/`from_fp32` in `convert.rs` (unifying `host_to_l1`/`l1_to_host`); unify checked strided indexing in `view.rs` (returning `Result` instead of silently dropping OOB writes in `set_element`); unify the two BFP encoders in `bfp.rs` and return `Result<_, LayoutError>` instead of panicking; clean stale Phase comments.
  - `tt_device::HostMemory` (`transport.rs`): `read`, `write` and `with_bytes` are safe, though they are sound only while the card has no DMA under way in the buffer. Its implementation for `tt_kmd::host::HostBuffer` therefore still relies on callers in `tt-kernels` (`crates/tt-kernels/src/session/{host_dma,packed_io,program_store,stream_store,snapshot}.rs`): make the three `unsafe`, or tie the bytes to a token that the DMA's completion gives back.
- **Gate:** `cargo test -p tt-device -p tt-kmd -p tt-layout`, clippy clean, zero heap allocs on `read32`/`write32`/`write32_fenced`.

### `W1.D` — `tt-kernels` additive primitives (config, errors, `SfpuOp`, `MemoCache`, `IntervalFreeList`)
- **Owned files:** NEW `crates/tt-kernels/src/{config.rs,memo.rs,free_list.rs,error.rs,parallel.rs,sfpu/op_kind.rs}` plus standalone `crates/tt-kernels/src/{kind.rs,prng.rs,scratch.rs,l1.rs}` (`lib.rs` exports wired at Barrier 1).
- **Scope:**
  - `KernelConfig`: parse and validate all 49 `TT_*` env vars once at startup without panicking (replacing inconsistent `!= "0"` / `== "1"` / panicking parsers).
  - `MemoCache<K, V>`: one type for the 25+ `OnceLock<Mutex<HashMap<K, V>>>` caches, which counts its entries and is unbounded unless given a bound. Log the counts of a long serving run first: only a cache that keeps growing gets one.
  - `IntervalFreeList`: coalescing `BTreeMap<u64, u64>` allocator replacing 3 copies (`tensor/alloc.rs`, `program_cache/allocator.rs`, `scratch.rs`).
  - Errors: a common `KernelError` only for what several modules return alike. An enum of one subject stays with its module; of the 26+ `Result<_, String>`, type those a caller matches on.
  - `parallel::par_map`: shared scoped thread mapper replacing 4 ad-hoc `thread::scope` helpers.
  - `sfpu/op_kind.rs`: closed `enum SfpuOp` with temporary `TryFrom<u32>` bridge for incremental migration in Wave 2.
  - Shared argument types, used by every workstream that shortens a signature: how a product runs (`route`, `fidelity`,
    `budget` or `units`, `block`), an operand with its transpose flag (`a` with `a_transposed`), and attention's operands
    (`q`, `k`, `v`, `mask`). 34 functions take two or more `bool`s and 40 three or more numbers of one type, which a caller
    can swap unseen: do those first.
  - `prng.rs`: `PrngMode` enum replacing 7 raw `u32` constants.
  - `scratch.rs`: delegate to `IntervalFreeList`.
  - `l1.rs`: document/audit `thread_local!` state, retire or gate unused `Requirements::fuse`, and replace library `panic!` calls (`L411,423,811`) with `Result`.
- **Gate:** Unit tests for `KernelConfig`, `MemoCache` counting and its optional bound, `IntervalFreeList` coalescing, `SfpuOp` round-trip, and `l1`.

### `W1.E` — `xtask` structural refactoring & unified CLI/JSON/subprocess core
- **Owned files:** `xtask/src/**` (excluding `quality/` and `ship.rs`).
- **Scope:**
  - Promote `profile/mod.rs`'s declarative `Command`/`Args` parser to `xtask/src/cli.rs` (new) and migrate all 8 manual CLI parsers (making `--help` exit `0` consistently).
  - Add `cmd.rs` (new) unifying all 27 `Command::new` sites onto `env!("CARGO")`.
  - Consolidate 3 JSON parsers (fixing the UTF-8 slice panic at `json.rs:195`) onto `serde_json`.
  - Split, code only moved: `silicon.rs`, `plan.rs`, `conformance.rs`, `pipeline_report.rs`, `gen_burn.rs` and `profile/views.rs`, each beside a folder of
    its name; `gen_isa/measured.rs` keeps its tables and rules, its tests are in `measured/tests.rs`. Still whole: the functions over 120 lines among them.
  - Add card lock guard to `conformance --silicon` (`roadmap.md` item).
  - Deduplicate `PEAK_GBPS = 512.0` (3 copies); replace `Results`/`OpKey`/`Cell` raw tuples with named structs.
  - In `gen_isa/render.rs`, emit `pub const` instead of `pub static` for `InstructionDef` where compatible with `ALL` (avoids RV32 L1 static bloat).
- **Gate:** `cargo test -p xtask`, `cargo xtask gen-isa --check`, `cargo xtask gen-cfg --check`, `cargo xtask gen-burn-ops --check`, `cargo xtask burn-coverage --check`.

### Wave 1 Barrier
Merge `W1.A`–`W1.E`, wire `W1.D` module declarations in `tt-kernels/src/lib.rs`, remove `W1.A` compatibility shims
once `tt-firmware` adopts `DmError`/`L1Addr`, update `xtask/quality-ratchet.toml`, and run `fmt`, `clippy`
(host + silicon + firmware default & `--features profile`), `fw-size`, `gen-* --check`, `check-quality`,
`cargo test --workspace`, `step172`/`step173`, and `step12_mnist` on card 0.

---

## Wave 2 — `tt-kernels` god-file decomposition, borrow splitting & trait convergence (7 parallel agents)

### `W2.A` — `Session`'s fields by use + `replay_inner` borrow-split alloc fix
- **Owned files:** `crates/tt-kernels/src/session.rs` (the struct, its modules and re-exports) and `crates/tt-kernels/src/session/**`.
- **Scope:**
  - Split 145-field `Session<T>` into owned sub-structs: `SessionConfig`, `TraceStore`, `HostIo`, `ResidencyState`, `TwinCache`, `AutotuneState`, `ProfileState`, `Units`.
  - **Perf fix:** refactor `replay_inner` (`session/replay.rs`) to borrow `&self.traces` disjointly from `&mut self.units`/`&mut self.dev`, eliminating **~123 heap allocations per token replay** (`ut.calls.clone()` loop); direct-index `HostTimes::add` by `stage as usize`.
  - Introduce active-unit typestate replacing ~100+ `resident`/`mover`/`capture`/`staging` `.unwrap()`/`.expect()` calls; replace nested `Result<Result<f64, String>, TensorError>` with `MeasurementOutcome`; fix poison-panicking `PROGRAM_METER`/`OP_PROGRAMS` locks.
  - Migrate 24 `env::var` reads to `KernelConfig`; gate 52 `probe_*` fault injectors behind `#[cfg(any(test, feature = "test-probes"))]`.
  - Replace 43 `too_many_arguments` with `*Params` structs; break up `matmul_dram_inner` (530L), `store_trace` (357L), `end_trace_inner` (353L), `enqueue_work_inner` (344L), and `Session::open` (320L).
- **Gate:** Byte-identical `TT_PROBE_TRACE_DIGEST=1`, `cargo test -p tt-kernels`, silicon decode bench confirming reduced replay host time.

### `W2.B` — `tensor/`: `DramTensor` encapsulation & cache cleanup
- **Owned files:** `crates/tt-kernels/src/tensor.rs`, `crates/tt-kernels/src/tensor/**` (split; the products are in `tensor/matmul_dram/`).
- **Scope:**
  - Encapsulate `DramTensor` fields (`rows`, `cols`, `elem`, `placement`) behind accessors + validated constructors and add RAII `ScopedDramTensor` guard.
  - Adopt `free_list::IntervalFreeList`, `memo::MemoCache` (replacing 5 unbounded caches), and `KernelConfig` (removing panics on `TT_OPERAND_REUSE`/`TT_MATMUL_BLOCK`).
  - Introduce `MatmulPrefetchSpec`/`RowStatSpec` removing 22 `too_many_arguments` (including 18-param `matmul_dram_prefetching_into` and its 4-`bool` soup).
  - Split `softmax_short_rows` (`softmax_short.rs`, 369L), `row_statistic_apply_from` (`row_normalize.rs`, 364L), `gather_rows` (`gather.rs`, 336L), and `matmul_dram_prefetching_into` (`matmul_dram.rs`, 330L).
  - Gate 18 `PROBE_*` statics behind `test-probes`; wrap global `MEASURED`/`DISK` condvar state (`matmul_dram/{measured,thin,choices_file}.rs`) in `BlockChoiceStore`.
- **Gate:** `cargo test -p tt-kernels` + byte-identical `TT_PROBE_TRACE_DIGEST=1`.

### `W2.C` — `sfpu/` (`SfpuOp` exhaustiveness, builder context)
- **Owned files:** `crates/tt-kernels/src/sfpu/**` (consuming `sfpu/op_kind.rs` from `W1.D`).
- **Scope:**
  - Replace the 122 raw `u32` constants of `sfpu/ops/kind_sfpu.rs` and 16+ wildcard `match kind` blocks with exhaustive `SfpuOp`.
  - Break up the 499-line `code2` of `sfpu/ops/dispatch.rs`.
  - Replace boolean pair flags (`inverse`, `cosh`, `acosh`, `cos`, `acos`) with 2-variant enums.
  - Adopt `MemoCache` in `chain.rs` and `sort.rs`; remove `#[allow(unused_mut)]` from `sfpu/sort/network.rs`.
  - Replace `thread_local!` builder state in `sfpu/{mod,solve}.rs`, `sfpu/ops/exp_log.rs` and `sfpu/reduce/math.rs` with explicit builder context; replace library `panic!` in `sfpu/{softmax,kernel}.rs` and `sfpu/reduce/products.rs` with `KernelError`.
- **Gate:** `cargo test -p tt-kernels` + SFPU simulator gates.

### `W2.D` — `matmul/` + `tile_op/` convergence + encoder hygiene
- **Owned files:** `crates/tt-kernels/src/{matmul.rs,matmul_order.rs,matmul/**,tile_op/**,datapath.rs,datapath/**,fpu.rs,source_banks.rs}`.
- **Scope:**
  - Break up `block_stream_kernel_subblocked` (`matmul/subblocked.rs`), `jobs` (`matmul/weight_stream/jobs.rs`) and `whole_pair_code` (`matmul/pair_order.rs`); deduplicate host tilize/detilize (`matmul/host_tilize.rs`) onto `tt-layout`.
  - Adopt `MemoCache` (5 caches) and `KernelConfig` (removing `TT_PAIR_ORDER` panic and raw `u8` `PairOrder`/`DstMutation`/`DST_SUBBLOCKS`).
  - Remove 13 `too_many_arguments` + `type_complexity` allows; replace `tile_op/reuse.rs` raw `u32` credit indices with `CreditSlot` enum.
  - Replace ~330 repetitive encoder `.unwrap()` chains in `datapath/`, `fpu.rs` and `source_banks.rs` with a single infallible internal emit helper.
  - Converge matmul entry onto `TileOp`/`Microkernel` (retiring `matmul_on`'s host-staged path per `roadmap.md`).
- **Gate:** `cargo test -p tt-kernels` + matmul simulator/silicon gates.

### `W2.E` — Attention & fused-op family
- **Owned files:** `crates/tt-kernels/src/{attention.rs,attention_bounded.rs,chosen_attention.rs,moe_fused.rs,hyper_fused.rs,delta_rule.rs,delta_blocks.rs,causal_conv.rs,softmax.rs,index.rs,sandwich.rs,block_cache.rs,matrix_eltwise.rs}` and the folders of the same names.
- **Scope:**
  - Unify the duplicated `Slots`/`plan_slots`/`fits`/`deal`/`kv_route` of `attention/plan.rs`, `attention_bounded.rs`, `attention_bounded/shape.rs` and `chosen_attention.rs`, and the 8 `shape_error`/`error`, which differ in their prefix.
  - The split is in: `attention/{probe,plan,kernels,rows,partials,online}.rs`, `attention_bounded/{exp,shape,roles,share,merge,reference}.rs`, `delta_blocks/{raw,raw_kernels,split}.rs`, `hyper_fused/{norm_kernels,stream_norm,read_mix}.rs`, `index/{pick,select,dense,scatter}.rs`, `sandwich/{programs,boundary,reference}.rs`. The other owned files do one job each and stay whole.
  - Decompose `moe_grouped_fused` (704L, 18 params), `build_kernels` (613L), `block_roles` (461L), `attention_rows_into` (456L, 16 params), `attention_partials` (393L, 14 params), `stream_norm` (334L), `hyper_read_mix` (328L), `attention_bounded` (286L, 14 params), `attention_online` (284L), and `delta_blocks_split` (261L).
  - Replace all `too_many_arguments`/`type_complexity` allows and 3-`bool` `mix_accum_roles` with typed `*Spec` structs; replace raw `u8`/`u32` probe bitmasks and 6 global caches with typed probes and `MemoCache`.
- **Gate:** `cargo test -p tt-kernels` + attention/MoE/delta simulator gates.

### `W2.F` — Compiler, graph, residency, barriers & program cache
- **Owned files:** `crates/tt-kernels/src/{residency.rs,barriers.rs,program_cache.rs,graph.rs,plan_store.rs,trace.rs,trace_snapshot.rs,startup.rs}`.
- **Scope:**
  - `residency.rs` (split into `residency/{from_capture,index,repeats,planner,fit,check,applied,verify,delivery,report,text,reference}.rs`): replace `mod access` raw `u16` + `NAMES` with `bitflags!`.
  - `barriers.rs` (split into `barriers/{access,footprint,memory,analysis,checks,prune,reference}.rs`): replace `NONE = u32::MAX` sentinel (`barriers.rs`), 6 `BTreeMap::get_mut().unwrap()` (`barriers/memory.rs`), thread `join().expect()` (`barriers/analysis.rs`, `barriers/footprint.rs`), and `Box::leak` interner (`barriers/prune.rs`, also in `plan_store.rs`).
  - `program_cache.rs` (split into `program_cache/{allocator,restore,transitions,log}.rs`): adopt `IntervalFreeList` in `program_cache/allocator.rs`.
  - `trace.rs` is split into `trace/{capture,op_record,compress,encode,error,sections}.rs`.
  - Unify parallel mappers onto `parallel::par_map`; migrate 20 `env::var` reads to `KernelConfig`; replace `Result<_, String>` with `KernelError`.
- **Gate:** `cargo test -p tt-kernels` + residency/barrier/trace-snapshot simulator gates.

### `W2.G` — `profile_mode`, `mesh` & `dm`/`link`/`channel`/`shard`/`runtime`
- **Owned files:** `crates/tt-kernels/src/{profile_mode.rs,profile_mode/**,mesh.rs,mesh/**,mesh_trace.rs,dm.rs,dm/**,link.rs,link/**,shard.rs,channel.rs,channel/**,runtime.rs,runtime/**}`.
- **Scope:**
  - `profile_mode.rs` is split by subject into `profile_mode/` (`attribute`, `barriers`, `reads`, `pipes`, `samples`, `profiler`, `report`, ...): encapsulate ~90 raw `pub` fields on `ProfileReport`/`TraceSamples`/`OpInfo` (`profile_mode.rs`, `profile_mode/samples.rs`); replace stringly `CounterTable::named(&str)` (`profile_mode/counters.rs`) with an enum; cut `unit_pipes` (`profile_mode/pipes.rs`, 298L).
  - `mesh.rs` is split into `mesh/{diagnose,error,exchange,lane,proof,stream,trace,transfers,workers}.rs`: fix `len_without_is_empty` (`mesh.rs`) and `mesh/meter.rs` `#![allow(clippy::needless_range_loop)]`.
  - Box `Session<T>` inside `shard::Owner<T>` to eliminate `#[allow(clippy::large_enum_variant)]`.
  - Remove 14 `too_many_arguments` (`link/{start,ring,queue}.rs` 11, `shard.rs` 3); migrate the `env::var` reads of `dm/{start,check,stall}.rs` and `mesh/stream.rs` to `KernelConfig`; replace `channel.rs`/`shard.rs` library `panic!` with `KernelError`.
- **Gate:** `cargo test -p tt-kernels`, `cargo xtask profile` smoke test on existing profile capture.

### Wave 2 Barrier
Merge `W2.A`–`W2.G`; tighten `crates/tt-kernels/src/lib.rs` (cut 55/57 `pub mod` down to minimal public surface +
`pub(crate)`); update `xtask/quality-ratchet.toml`; verify byte-identical `TT_PROBE_TRACE_DIGEST=1`, `clippy`
(host + silicon), `check-quality`, `cargo test --workspace`, `cargo xtask silicon --smoke --release --device 0`, and
release silicon bench non-regression.

---

## Wave 3 — `burn-tt` architecture, dispatch perf & trait consolidation (5 parallel agents)

### `W3.A` — `Engine` sub-traits, `SessionBacked` trait, fast-path dispatch & `BurnTtConfig`
- **Owned files:** `crates/burn-tt/src/{config.rs (new),error.rs,numerics.rs,matmul_mode.rs,registry.rs,topology.rs,report.rs,traffic.rs,profile.rs,probe.rs}`, `crates/burn-tt/src/server.rs` and `crates/burn-tt/src/server/**`.
- **Scope:**
  - Introduce newtypes `BufferId(u64)`, `TraceId(u64)`, `AttachSerial(u64)`, `WriteGen(u64)`.
  - Create `BurnTtConfig` consolidating all 31 `env::var` reads (and unifying `TT_PROFILE` directory naming across `server`, `tp`, and `mesh_group`).
  - Fix `with_numerics` and `with_matmul_mode` so settings propagate across `Fusion<TtBackend>`'s worker thread (closes `roadmap.md` item).
  - Split ~160-method `Engine` into focused sub-traits + `trait SessionBacked` collapsing `CardEngine` (1,330L) and `MeshEngine` (1,018L, 78 of their 91 shared methods have the same body) forwarding boilerplate. The 61 methods only `CardEngine` has must keep falling to the trait's defaults on a mesh: a blanket implementation would run them on its first card.
    `server/engine.rs`, `server/card/engine.rs` and `server/mesh/engine.rs` hold one item each, and are cut with
    this split.
  - **Perf fix:** collapse double-boxed `Box<dyn FnOnce>` in `server/queue.rs`'s `submit` to a single allocation / compact `Command` enum and guard `report`/`traffic` global `Mutex` locks + 3× `Instant::now()` behind a relaxed `AtomicBool` fast path.
  - Replace 31 `too_many_arguments` and `bf16`/`store`/`mean` `bool` soup with `*Params`/enums; encapsulate `CardEngine`/`MeshEngine` fields; remove `Box::leak` interner in `profile.rs`, `u64::MAX` sentinel in `HOST_INPUTS_NS`, and `DramBuffers::matrix_eltwise` unwraps.
- **Gate:** `cargo test -p burn-tt` + `cargo xtask conformance --release` + host dispatch overhead micro-check.

### `W3.B` — `ops/` after its split: `TtBackendExt` (killing 35× `Box<dyn Any>` `cast`) & `ops/*` cleanup
- **Owned files:** `crates/burn-tt/src/ops.rs` (the root: device results, module list, re-exports) and `crates/burn-tt/src/ops/**`.
- **Scope:**
  - Introduce internal `trait TtBackendExt` (implemented for `TtBackend` & `Fusion<TtBackend>`) deleting all **35 copy-pasted `fn cast<F, T>` (`Box<dyn Any>`)** helpers (~1,000 LOC removed, zero heap allocs).
  - Deduplicate `ops/{float,int,bool}.rs`' view/slice/swap/reshape/cat/index and `int_*` ops via generics/macros.
  - Unify `ops/norm.rs` onto `fusion/custom.rs::register`; split `float_cross` and `int_matmul` out of `ops/index.rs`.
  - Replace 14 bare `.unwrap()` in `ops/conv.rs` and `ops/views.rs` (`unfold_native`) with `unsupported::fail`/`Result`; adopt `SfpuOp` instead of `kind: u32`; remove 3× `.shape().to_vec()` allocs in `matrix_float_op` (`ops/matmul.rs`).
  - Clear `ops/nhwc.rs::GEOMETRY` on `detach()`; remove `#![allow(clippy::manual_async_fn)]` and all `too_many_arguments`/`type_complexity` allows.
- **Gate:** `cargo test -p burn-tt` + `cargo xtask conformance --release`.

### `W3.C` — `tp.rs`: compact `Placed` enum & feature-gated probes
- **Owned files:** `crates/burn-tt/src/tp.rs`, `crates/burn-tt/src/tp/{engine,experts,gather,heads,layout,place,probes,product,reserve,run,split_ops}.rs`.
- **Scope:**
  - Break up 184-LOC `row_product` (`crates/burn-tt/src/tp/product.rs`).
  - `crates/burn-tt/src/tp/engine.rs` is one item, the 2,235-line `impl Engine for TpEngine<T>`, which no move can cut: it becomes one impl a sub-trait when `W3.A` cuts `Engine` into them.
  - Box cold variants of `tp::Placed` (shrinking 95%-case `Rep` from ~80B to 24B).
  - Gate 15+ fault-injection `probe_*` hooks/statics behind `#[cfg(any(test, feature = "test-probes"))]`.
  - Replace `ROW_PARALLEL: AtomicU8`, `dim: usize`, `PartDims` tuple, 4× `try_into().map_err(|_| unreachable!()).unwrap()`, `Box::leak` interner, `#![allow(clippy::needless_range_loop)]`, and 5 `too_many_arguments`.
- **Gate:** `cargo test -p burn-tt` + `step292_tp_engine` (sim).

### `W3.D` — `trace.rs` + `mesh_group.rs`: unified trace orchestration
- **Owned files:** `crates/burn-tt/src/trace.rs`, `crates/burn-tt/src/trace/{device,inference,shared_state,training}.rs`, `crates/burn-tt/src/mesh_group.rs`, `crates/burn-tt/src/mesh_group/{card,collectives,state_traces,trace}.rs`, `crates/burn-tt/src/snapshot.rs`.
- **Scope:**
  - Extract a shared capture/retry orchestrator unifying `TracedInference`/`SharedStateTraces` with `GroupTrace`/`GroupStateTraces`.
  - Replace raw `EngineSend` tuple, `out: bool`/`write: bool`, and 5 `type_complexity` allows; move `TT_SCRATCH_SHARING` to `BurnTtConfig`.
  - `CardBuffers` (`crates/burn-tt/src/mesh_group/card.rs`) points into `CardEngine::buffers` (`server/card.rs`) while the engines are also reached by `&mut`: let the group own the cards' buffers, or share them, so that no pointer into an engine is kept.
- **Gate:** `cargo test -p burn-tt` + trace/mesh-group sim tests.

### `W3.E` — `fusion/`, `tensor.rs`, `views.rs`, `storage.rs` & `generated/ops.rs` cleanup
- **Owned files:** `crates/burn-tt/src/{fusion/**,tensor.rs,tensor/**,views.rs,storage.rs,random.rs,unsupported.rs,lib.rs}`, `xtask/src/gen_burn.rs`, `crates/burn-tt/src/generated/ops.rs` (regenerated via `cargo xtask gen-burn-ops`).
- **Scope:**
  - Box `Dag(Box<DagMatch>)` and `Chain(Box<ChainMatch>)` in `TtOptimization`/`TtOptimizationState`; break up `execute_dag` (206L) and `execute_chain` (171L) (both in `crates/burn-tt/src/fusion/execute.rs`), and `ChainFuser::step` (201L); adopt `SfpuOp` in `DagLink`.
  - Deduplicate 2× `fn transposed<T>` in `crates/burn-tt/src/tensor/transfer.rs`; replace stringly `Cell::derived` `String` keys with `enum DerivedKey`; remove unused `_v` param and `#[allow(dead_code)]` on `Buffer::parent` (`crates/burn-tt/src/tensor/buffer.rs`); move `TT_TRACE_FALLBACK` to `BurnTtConfig`.
  - Replace `storage.rs` bare `assert!` with `unsupported::fail`.
  - Update `xtask/src/gen_burn.rs` to eliminate all 30 `#[allow(unused_imports)]` in `generated/ops.rs`.
- **Gate:** `cargo xtask gen-burn-ops --check`, `cargo xtask burn-coverage --check`, `cargo test -p burn-tt`.

### Wave 3 Barrier
Merge `W3.A`–`W3.E`; update `xtask/quality-ratchet.toml`; run `gen-burn-ops --check`, `burn-coverage --check`,
`check-no-flex-in-backend`, `cargo xtask conformance --release`, `check-quality`, and
`cargo xtask silicon --smoke --release --device 0`.

---

## Wave 4 — `tt-models` shared abstractions & independent upper crates (5 parallel agents)

### `W4.A` — `tt-models` shared `nn/` primitives, generic `ExpertBank<F>` & unified loader
- **Owned files:** NEW `crates/tt-models/src/{nn/{mod,mlp,norm,mapper,kv}.rs,expert_bank.rs,config.rs}` and `crates/tt-models/src/{load.rs,moe.rs,kv_cache.rs,attention_sinks.rs,delta_bound.rs,fp8.rs,parallel.rs}`.
- **Scope:**
  - Extract shared `ToF32` (replacing 7 copies), gated `Mlp<B>` + projection `fuse`/`split` (replacing 6 copies), `RmsNorm` variants (`Plain`/`Centered`/`Scaled`, replacing 6+ copies), `EagerKvCache<B>` (replacing 6 copies), and `copied_to`/`section`.
  - Extract generic `ExpertBank<F>` + `Projection<B>` with `enum ExpertProj { Gate, Up, Down }` (replacing two 400+ LOC copies and `which: 0|1|2`).
  - Extend `load.rs::load_mapped_shards` with cooperative cancellation (`burn_tt::may_build()`).
  - Fix 2 misattached doc comments in `moe.rs` (`L652–670`, `L830–835`); replace 5 global atomics in `moe.rs` with `MoeConfig`; eliminate 10 `too_many_arguments` (`attention_sinks.rs` 5, `delta_bound.rs` 4, `fp8.rs` 1) and `parallel.rs` `single_range_in_vec_init`.
- **Gate:** `cargo test -p tt-models --lib`.

### `W4.B` — `tt-models` unified `TracedDecoder` trait + `generate/` & `pipeline/` split
- **Owned files:** `crates/tt-models/src/{generate.rs,generate/**}`, `crates/tt-models/src/{pipeline.rs,pipeline/**}`, `crates/tt-models/src/batched.rs`.
- **Scope:**
  - Define `pub trait TracedDecoder` + shared snapshot `Point`/`SampledChoices`/`Shapes`/prefix-recall helpers unifying `TracedGenerator`, `TracedPipeline`, and (in `W5.C`) `glimmer::traced::Traced`.
  - Break up `Stage::build` (276L, `pipeline/stage.rs`) and `TracedGenerator::build_under` (220L, `generate/traced/build.rs`).
  - Replace `SamplerTraces` `(usize, bool, bool)` tuple key with `SamplerKey` struct; replace 56 prod `unwrap`/`expect`/`unreachable` with `GenerateError`; fix the misattached doc comment on `a_host_draw_follows_the_cut_distribution` (`generate/tests.rs`; it is `rows_made_ahead_are_the_rows_made_in_turn`'s); centralize `TT_MODELS_TRACE`/`TT_CHUNK_REUSE` in `ModelsConfig`.
- **Gate:** `cargo test -p tt-models --lib`.

### `W4.C` — `tt-quant` typed errors & generic model CLI
- **Owned files:** `crates/tt-quant/src/**`.
- **Scope:** Replace all 33 `Result<_, String>` functions with `QuantError` (`thiserror`); eliminate 22 prod `unwrap`/`expect`/`panic!`; replace hardcoded SmolLM2-1.7B constants in `main.rs` with model-spec selection; reuse shared mmap safetensors helpers from `tt-models::load`.
- **Gate:** `cargo test -p tt-quant` + `cargo clippy -p tt-quant --all-targets -- -D warnings`.

### `W4.D` — `tt-mnist` decomposition, typed CLI & doc fixes
- **Owned files:** `crates/tt-mnist/src/**`.
- **Scope:** Break up `main` (`main.rs`, 237L), `train_dp_traced` (`train_dp.rs`, 194L), `args` (`cli.rs`, 153L), `train_traced` (`train_traced.rs`, 143L); replace `Args`'s 10 booleans and `usize::MAX` sentinel with typed enums + `Option<usize>`; eliminate 4 `too_many_arguments` and prod panics; fix 2 misattached doc comments (on `open_cards` in `train_dp.rs`, `transformer.rs:98–101`).
- **Gate:** `cargo test -p tt-mnist` + `cargo clippy -p tt-mnist --all-targets -- -D warnings`.

### `W4.E` — `tt-dummy` typed errors & config hygiene
- **Owned files:** `crates/tt-dummy/src/**`.
- **Scope:** Replace 8 `Result<_, String>` with `DummyError` (`thiserror`), eliminate 4 prod `.unwrap()`, centralize `DUMMY_ENV`/`FIXTURE_ENV`.
- **Gate:** `cargo test -p tt-dummy` + `cargo clippy -p tt-dummy --all-targets -- -D warnings`.

### Wave 4 Barrier
Merge `W4.A`–`W4.E`; update `xtask/quality-ratchet.toml`; verify workspace build, clippy, `check-quality`, and
`cargo test -p tt-models -p tt-quant -p tt-mnist -p tt-dummy`.

---

## Wave 5 — Model implementations, `tt-serve` & `tt-tests` consolidation (7 parallel agents)

> **Prep commit before `W5.E1`–`W5.E3`:** Generalize `crates/tt-tests/src/backend.rs::with_session` (covering all 99
> duplicating files) and move shared `*_support` helpers cleanly so the three test-domain shards edit strictly disjoint
> files.

### `W5.A` — `tt-models` (`inkling`, `llama`, `gemma4`, `moss_image`, `vit`)
- **Owned files:** `crates/tt-models/src/{inkling.rs,inkling/**}`, `inkling_dspark.rs`, `llama.rs`, `llama/**`, `gemma4.rs`, `moss_image/**`, `vit.rs`.
- **Scope:** Adopt `nn::{Mlp, RmsNorm, ToF32, EagerKvCache}`, `ExpertBank`, and `load.rs`; replace `File::open().expect()`/`Mmap::map().expect()`/`Mutex::lock().unwrap()`/`Option`-field `.expect()` with `LoadError`/`GenerateError`; fix 3 misattached doc comments (`route`'s on `section` in `inkling/moe.rs`, `copied_to`'s on `moe` in `inkling.rs`, `the_rows_block_residual_is_within_its_bound`'s on `the_banded_bias_is_its_definition` in `inkling/tests.rs`); remove the `static ROUTED` global (`inkling/moe.rs`) and 6 `too_many_arguments`/`type_complexity`.
- **Gate:** `cargo test -p tt-models --lib` + model unit checks.

### `W5.B` — `tt-models` (`qwen35`, `qwen4`)
- **Owned files:** `crates/tt-models/src/qwen35.rs`, `crates/tt-models/src/qwen35/**`, `crates/tt-models/src/qwen4/**`.
- **Scope:** Break up `layers_pass` (359L, `qwen4/model/fixed.rs`) and `GatedDeltaNet::pass` (193L, `qwen35/delta_net.rs`); adopt `nn` primitives and `ExpertBank`; replace 35 `expect()`/`panic!()` on `Option`-field stage state with stage typestate enum (`FirstStage`/`MiddleStage`/`LastStage`); fix the misattached doc comments on `section` (`qwen4/model/loader.rs`: it begins with `dense_layer`'s) and on `GatedNorm::forward_heads` (`qwen35/norm.rs`: it begins with `forward_grouped`'s); remove `static SAID` and 4 `too_many_arguments`.
- **Gate:** `cargo test -p tt-models --lib` + Qwen3.5/Qwen4 unit checks.

### `W5.C` — `tt-models` (`glimmer`)
- **Owned files:** `crates/tt-models/src/glimmer.rs`, `crates/tt-models/src/glimmer/**`, `crates/tt-models/src/bin/glimmer_acceptance.rs`.
- **Scope:** Adopt `nn` primitives, `load.rs` (interruptible shard reads), and `W4.B` `TracedDecoder` (deduplicating snapshot/prefix/sampling logic in `glimmer/traced.rs` and `glimmer/traced/{build,slots,steps}.rs`); replace 17 prod `unwrap()`/`expect()` in `glimmer.rs` and 6 `too_many_arguments`/`type_complexity`.
- **Gate:** `cargo test -p tt-models --lib` + Glimmer unit checks.

### `W5.D` — `tt-serve` `ModelSpec` trait, typed errors & unified protocol envelopes
- **Owned files:** `crates/tt-serve/src/**`.
- **Scope:**
  - Replace 13+ `enum Model` switch sites and 4 `unreachable!()` in `models.rs` and `models/load.rs` with a cohesive `ModelSpec` descriptor/trait; consume `W4.B` `TracedDecoder`, collapsing `engine.rs`'s duplicate `Decoder` wrappers.
  - Replace 49 `Result<_, String>` functions with `ServeError` (`thiserror`, mapping cleanly to `ApiError` and removing `why.contains("contiguous bytes left on channel")` string matching).
  - Replace raw stringly error codes and finish reasons (`"invalid_request_error"`, `"stop"`, etc.) with typed enums and unify OpenAI/Anthropic/Responses JSON + SSE envelopes across `api/{error,completions,messages,responses}.rs`, `switch.rs`, and `service.rs`.
  - Replace untyped `serde_json::Value` indexing/cloning with typed serde structs; replace `Settings::given: [bool; 3]` with `Option<f32>`/`SamplingOverrides`.
  - Remove remaining `expect()`/`unreachable!()` in `slots/admission.rs`/`switch.rs` and `dead_code`/`type_complexity` allows.
- **Gate:** `cargo test -p tt-serve` + switch/API integration tests.

### `W5.E1` — `tt-tests` ISA, firmware, NoC & SFPU simulator gates
- **Owned files:** `crates/tt-tests/tests/{isa_fw,sfpu,noc_dm}/**` + migrated `step*`/`probe_*` files in that domain.
- **Which binaries merge (for `W5.E1`–`W5.E3`):** tests of one binary share a process, and `tt-kernels` and `burn-tt` keep
  some 115 process-wide switches, probes and caches. Merge only files whose tests run in `fork_scope` children or touch no
  such state. One that sets an environment variable, a switch or a probe keeps its own binary. There is no target number:
  prove each merge by the same tests passing in either order, and measure `target/debug` and link time after the first
  domain before doing the rest.
- **Scope:** Consolidate standalone binaries into `tests/{isa_fw,sfpu,noc_dm}/main.rs` (new) submodules and replace local `with_session` copies with `tt_tests::backend::with_session`.

### `W5.E2` — `tt-tests` kernels, Burn ops & TP/mesh simulator gates
- **Owned files:** `crates/tt-tests/src/**`, `crates/tt-tests/tests/{kernels,burn_ops,tp_mesh}/**` + migrated `step*` files in that domain.
- **Scope:** Consolidate standalone binaries into `tests/{kernels,burn_ops,tp_mesh}/main.rs` (new) submodules and replace local `with_session` copies with `tt_tests::backend::with_session`.

### `W5.E3` — `tt-tests` silicon ops/models/bench gates & runner provenance sync
- **Owned files:** `crates/tt-tests/tests/{silicon_ops,silicon_models,silicon_bench}/**`, `xtask/src/silicon/**`, `xtask/src/gen_isa/measured.rs`.
- **Scope:** Consolidate silicon binaries into `tests/{silicon_ops,silicon_models,silicon_bench}/main.rs` (new); update `SMOKE`, `LONG`, `TWO_CARD_BINARIES`, `targets()`, and **measured ISA gate provenance in `xtask/src/gen_isa/measured.rs`** (`cargo xtask gen-isa --check` enforces this); retire CI's ~20 GB runner-SDK deletion workaround if `target/debug` shrinks enough.

### Wave 5 Final Barrier
Merge `W5.A`–`W5.E3`; tighten `xtask/quality-ratchet.toml` to final steady-state caps; run full suite:
`cargo fmt --all --check`, `cargo clippy` (host + silicon + firmware default & `--features profile`),
`cargo xtask fw-size`, `gen-isa --check`, `gen-cfg --check`, `gen-burn-ops --check`, `burn-coverage --check`,
`check-no-sim-in-ship`, `check-no-flex-in-backend`, `check-quality`, `cargo test --workspace`,
`cargo xtask conformance --release`, `cargo xtask silicon --smoke --release --device 0`, and `cargo test -p tt-serve`.

---

## Wave summary

| Wave | Max parallel agents | Workstreams | Barrier verification |
|---|---:|---|---|
| **1** | 5 | `W1.A`–`W1.E` | Shim cleanup, `gen-isa/cfg --check`, `fw-size`, `check-quality`, workspace tests, `step172`/`173`, `step12_mnist` |
| **2** | 7 | `W2.A`–`W2.G` | Tighten `tt-kernels/src/lib.rs`, `TT_PROBE_TRACE_DIGEST=1`, `clippy`, `check-quality`, silicon smoke + bench |
| **3** | 5 | `W3.A`–`W3.E` | `gen-burn-ops/coverage --check`, `conformance --release`, `check-quality`, silicon smoke |
| **4** | 5 | `W4.A`–`W4.E` | Workspace build, `clippy`, `check-quality`, upper-crate tests |
| **5** | 7 | `W5.A`–`W5.E3` | Full CI + `gen-isa --check` + `conformance --release` + silicon smoke + ratchet lock |

## Done when

- [ ] **0** P0 soundness or hardware-safety defects; **0** undocumented `unsafe` blocks across the workspace.
- [ ] Every hand-written prod `.rs` file does one job. None is over **`2,500` LOC** without a reason in `xtask/quality-ratchet.toml`, and each over `1,000` LOC was looked at and is whole on purpose (no `session.rs`, `tensor.rs`, `server.rs`, `ops.rs`, `mover.rs`, or model god files).
- [ ] Every `#[allow(clippy::...)]` that is left says why; the functions that pass the shared groups of arguments one by one (`many_arguments`) are gone.
- [ ] No request, file or hardware error can panic: **0** counted `.expect()` and `panic!()`, and no bare `.unwrap()` in `tt-serve`, `tt-kmd` and `tt-device`; a typed `core::error::Error` wherever a caller acts on the error (`thiserror` in host crates, dep-free in `tt-isa`/`tt-firmware`/`tt-layout`).
- [ ] One validated `Config` struct per layer (`KernelConfig`, `BurnTtConfig`, `ModelsConfig`) with zero hot-loop `std::env::var` reads; `with_numerics`/`with_matmul_mode` reach `Fusion<TtBackend>` worker threads.
- [ ] `Session::replay_inner` eliminates ~123 per-replay `Vec` clones; `burn-tt/src/server/queue.rs::submit` avoids double-boxed closures and unconditional telemetry locks/syscalls; `tt-device` MMIO is zero-allocation.
- [ ] Shared abstractions in place: `SessionBacked`, `TtBackendExt` (0 `Box<dyn Any>` `cast` helpers), `TracedDecoder`, `ModelSpec`, `nn::{Mlp, RmsNorm, ToF32, EagerKvCache}`, generic `ExpertBank<F>`, unified `load.rs`, `SfpuOp`, `MemoCache`, `IntervalFreeList`, and `LocalCell`.
- [ ] `tt-tests` binaries merged where that is safe (see `W5.E1`), with every test still run and `gen-isa --check` provenance green.
- [ ] `cargo xtask check-quality`, `tt-firmware --features profile` clippy, and `cargo xtask fw-size` enforced in both `prek.toml` and `.github/workflows/ci.yml`.
- [ ] All conformance and silicon smoke gates pass with **`<= 0.5%`** regression on release silicon benchmarks.
