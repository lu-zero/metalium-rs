---
name: codesign-optimization
description: Multi-layer architectural optimization and vertical-slice co-design workflow for metalium-rs (Regime 3). Use whenever tactical single-change tuning stalls above the hardware roofline, Bucket C structural tax reaches >= 25%, or breaking a bottleneck requires coordinated changes across burn-tt, tt-kernels (tile_op/graph/residency/barriers/session), tt-isa, and tt-firmware.
---

# Architectural Co-Design Playbook (Regime 3)

Use this workflow when greedy hill-climbing in `optimization` has hit a **Coupled Valley**—where improving any single crate or kernel yields `~0%` end-to-end gain or regresses because adjacent layers still enforce the old execution contract.

Never build a model-specific fast path or hardcode shapes/formats when a general IR/runtime contract applies (ADRs 0001, 0003, 0004).

For templates (Stall Dossier, L0–L3 Contract Spec), structural gate thresholds, and the secondary-cliff checklist, read `references/codesign-templates-and-gates.md`.
For silicon profiling commands, env vars, and standard correctness/firmware gates, read `../optimization/references/metalium-probes-and-gates.md`.

---

## Core Principle

Multi-layer optimizations fail when teams either (a) enforce single-commit E2E speedup gates that kill necessary intermediate scaffolding, or (b) rewrite the entire compiler/runtime before proving the new contract wins on real silicon.

Break out of a local optimum in **five gated stages**:
1. **Verify the Stall Dossier** (prove `≥ 1.5×` total headroom or `≥ 20%` E2E gain on a mature workload).
2. **Freeze an L0–L3 Contract Spec** (explicit human review before touching multiple crates).
3. **Prove Structural Gates on a Narrow Vertical Slice** (one representative block/subgraph on silicon).
4. **Clear the Secondary-Cliff Audit** (`fw-size`, program cache, L1 fragmentation, numerics).
5. **Generalize Minimal Abstractions & Hand Back** to `optimization` for Regime 1 sweeping on the new plateau.

---

## Phase 0: Intake & Headroom Gate

Do **not** enter co-design on intuition. Require a **Stall Dossier** (produced by `optimization` Phase 4 or compiled now using `references/codesign-templates-and-gates.md`) containing:

1. **Roofline Gap:** Exact Bucket A floor from `crates/tt-models/reference/roofline.py` under the stated numeric contract (ADRs 0005, 0006, 0008) vs. current release-silicon wall time.
2. **Bucket Breakdown:** Bucket A (floor), Bucket B (unexplained non-barrier op time), and Bucket C (barriers, dispatch, small ops, boundary reshards, host syncs, collective syncs).
3. **Synthetic Ablation Bounds:** Measured deltas from `TT_PROBE_STREAM=skip`, `TT_PROBE_FREE_OPS`, `TT_PROBE_BARRIERS`, and `TT_SPACE_REPORT=1`.
4. **Structural Counters:** Dispatched ops/step, global barriers/step, host-device syncs/step, achieved vs. sustainable DRAM/Ethernet bandwidth on dominant op classes.
5. **Prior Art Check:** Confirm no killed row in `docs/learnings/failed-approaches.md` is being re-attempted without its **"retry only if"** condition met.

**Go / No-Go Bar:** Proceed **only** if the combined roofline gap and ablation upper bound prove **≥ 1.5× headroom** (or **≥ 15–20% E2E** on a workload already within `2×` of Bucket A). If the proven ceiling is smaller, kill the co-design proposal and record why.

---

## Phase 1: Select One Structural Ceiling & Write the L0–L3 Contract Spec

Pick the **single highest-leverage structural bottleneck** exposed by the Stall Dossier. Common ceilings in `metalium-rs` include:
- **Dynamic dispatch / host-sync walls:** Moving routing or indirect gather address calculation onto DM RISC-V (`mover.rs`, `mover/`) via static device-side descriptor/address tables.
- **Grid starvation across tiny/batched experts or heads:** Packing independent sub-problems into one grid-wide tile dispatch with fused SFPU epilogues.
- **Barrier & DRAM-bounce bloat:** Collapsing chains of small ops into L1-piped macro-ops with local producer-consumer semaphores instead of chip-wide barriers (`barriers.rs`, `residency.rs`).
- **Standalone small-payload collectives:** Overlapping inter-card `eth_e1` reduction/multicast directly inside producer epilogues instead of barriered collective ops.
- **Repeated-weight DRAM re-reads:** Pinning hot weights/state (e.g., norms, routers, gates, or looped-block projections) in persistent L1 SRAM across passes (`residency.rs`).
- **Storage/compute precision mismatch:** Native low-bit edge formats (`TileFormat`, ADR 0004) unpacked on the fly without standalone dequant passes.
- **Premature L0 fusion flushes:** `burn-tt/src/fusion/` (`dag.rs`, `chain.rs`, `eltwise.rs`, `custom.rs`) cutting clusters at views, norms, matmul epilogues/prologues, custom ops, or multi-card boundaries before L1/L2 ever see the subgraph.

### Mandatory Human Checkpoint — L0–L3 Contract Spec

Before editing code across crates, write an **L0–L3 Contract Spec** of about one page (using the template in `references/codesign-templates-and-gates.md`) covering:

- **L0 (`burn-tt`, `tt-models`):** Op fusion building and cluster/flush rules (`fusion/{mod,execute,dag,chain,eltwise,custom}.rs`), view/residency preservation across cluster boundaries (`views.rs`, `resident.rs`), graph capture/trace span (`trace/inference.rs`, `server/buffers/trace.rs`), op routing, multi-card topology (`tp.rs`, `tp/`), and elimination of host-device readbacks.
- **L1 (`tt-kernels::tile_op`):** Tile-generic op description, indexing maps, iterator kinds, numeric contract, and `TileFormat` edge attributes (never model- or shape-hardcoded).
- **L2 (`tt-kernels` graph/residency/barriers/channels):** Cross-op L1 lifetimes (`l1::Requirements`), sharding/multicast agreements, credit or local semaphore handoffs, fusion boundaries.
- **L3 (`tt-kernels::session`, `tt-isa`, `tt-firmware`):** Mover records (`mover/records.rs`), `code::Code`/fused `.ttinsn`, program-cache budget, `dm_b`/`dm_nc`/`role_t0..2`/`eth_e1` dispatch and code-size budget.
- **Target Structural Gates:** Exact numeric targets the narrow slice must hit *before* full-model cutover (e.g., ops/block, host syncs = 0, sustained DRAM GB/s ≥ 60% peak, collective latency ≤ X µs).
- **Explicit Rollback & Isolation Plan:** Dedicated branch; temporary suspension of per-commit E2E `bench-diff` gate until Phase 3 cutover.

**Pause for explicit user sign-off on the L0–L3 Contract Spec before implementing.** Give it in the conversation: numbers, risk, and the test that could rule it out. Do not open a PR for a spec alone; a short design ships with its code.

An approved slice may extend into `tt-kernels`, `tt-isa` or `tt-firmware` without a new sign-off, provided the change is
well tested: the `tt-kernels` and firmware gates in `../optimization/references/metalium-probes-and-gates.md`, a new ttsim
gate with a negative control for new behaviour, and the rationale in the PR. Name it in the spec's L1–L3 lines when it is
foreseen; record it in the slice's results when it is not.

---

## Phase 2: Build & Gate One Narrow Vertical Slice

Never refactor global allocators, IR passes, or every model op up front.

1. **Create an isolated vertical-slice micro-harness** (in `tt-tests` / `pipeline_meter.rs` or a single representative block of the target workload) running on **release silicon** with full numerical validation under the declared contract.
2. **Gate intermediate commits on Structural Invariants, not E2E latency:**
   - Commits on the vertical-slice branch may temporarily leave E2E flat or untouched while wiring L0→L3.
   - Measure the slice against the **Structural Gates** declared in the Contract Spec (op count, barrier count, host-sync count, isolated bandwidth/compute utilization, L1 residency reuse).
3. **Run the Secondary-Cliff Audit on the slice** (full checklist in `references/codesign-templates-and-gates.md`):
   - **Firmware code-size & icache:** `cargo xtask fw-size` passes with margin; no unexpected icache stall spike in `TT_PROFILE_DETAIL=pipeline`.
   - **Program-cache budget:** No combinatorial variant explosion (`program_cache.rs`).
   - **L1 fragmentation & spills:** `TT_SPACE_REPORT=1` confirms no unintended DRAM spills or allocator fragmentation.
   - **Multi-card determinism & sync:** If touching `eth_e1` or `tp.rs`, `tp/`, verify no hang/deadlock and measure collective tail latency in isolation (`mesh/meter.rs`).
4. **Slice Kill Line:** If the isolated slice fails to hit its Structural Gates or hits an unresolvable secondary cliff, **diagnose or kill the design now**—before paying the generalization cost. Log to `docs/learnings/failed-approaches.md` and delete the branch/knobs cleanly.

---

## Phase 3: Full-Workload Cutover & Generalization

Once the narrow slice passes its Structural Gates and Secondary-Cliff Audit:

1. **Cut over the full target workload on silicon** and measure E2E via `cargo xtask bench-diff` with output validation enabled.
2. **Re-decompose Buckets A/B/C.** Verify the predicted structural bucket actually shrank. If E2E speedup is materially smaller than the slice predicted, run `optimization` Phase 3B synthetic ablations immediately—a **newly unshadowed bottleneck** is usually now on the critical path.
3. **Lift only proven minimal abstractions (ADRs 0001, 0003, 0004):**
   - Promote only the ABI/IR primitives the slice actually needed into L1/L2/L3.
   - Validate on a **second/synthetic shape** (and an alternate `TileFormat` if applicable) to prove no model-specific overfitting.
   - Verify no regression `> 0.5%` on other active regimes (e.g., prefill, batched decode, conformance suites).

---

## Phase 4: Land, Record & Hand Back to `optimization`

A completed co-design cycle ends in one of two states:

### `SLICE_LANDED_HANDOFF_TO_OPT`
1. Remove any temporary slice probes (or promote general diagnostics into `profile_mode`, ADR 0002).
2. Run all required correctness, firmware (`cargo xtask fw-size`), conformance, and regression gates from `../optimization/references/metalium-probes-and-gates.md`.
3. Update `docs/learnings/performance-scoreboard.md` **in place** (hardware conditions, numeric contract, new Roofline Gap Ratio, run IDs).
4. Append the L0–L3 architecture change, structural-gate before/after metrics, and E2E delta to `docs/learnings/performance-log.md`.
5. **Hand back to `optimization` (Regime 1)**—new topologies almost always expose fresh, high-value single-variable tuning wins (tile blocking, K-depth, prefetch pacing, multicast fanout) that were previously shadowed.

### `SLICE_KILLED`
1. Record a full post-mortem row in `docs/learnings/failed-approaches.md` (contract attempted, slice metrics, limiting cliff, **"retry only if"** condition, run IDs).
2. Delete all experimental branch code and knobs cleanly. Return to the Stall Dossier to evaluate the next highest-leverage structural ceiling.
