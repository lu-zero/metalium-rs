# Co-Design Templates and Structural Gates

Shared reference for the handoff between `optimization` and `codesign-optimization`. Keep all silicon commands and env vars in `../../optimization/references/metalium-probes-and-gates.md`.

---

## 1. Stall Dossier Schema (Handoff: `optimization` → `codesign-optimization`)

Emit this artifact whenever `optimization` hits `STALLED_NEEDS_CODESIGN`:

```markdown
### Stall Dossier — <workload> @ <date> (<git_sha>)
- **Hardware & Topology:** <cards, clocks, link topology>
- **Numeric Contract:** <Reference | Performance>
- **Run IDs:** <baseline profile dir / bench run IDs>

#### Roofline & Bucket Decomposition
- **Measured Wall Time:** <X.XX ms/step>
- **Bucket A (Hardware Floor):** <Y.YY ms/step> (source: `roofline.py`, limiting resource: <GDDR6 | Compute | Ethernet>)
- **Roofline Gap Ratio:** <X / Y>×
- **Bucket B (Non-Barrier Op Execution above Floor):** <ms> (<%>)
- **Bucket C (Structural Tax — barriers, dispatch, small ops, syncs):** <ms> (<%>)

#### Structural Counters
- **Dispatched Ops / Step:** <N>
- **Global Barriers / Step:** <N> (avg <µs/barrier>)
- **Host-Device Syncs inside Step:** <N> (locations: <...>)
- **Dominant Op Class Achieved BW / Compute:** <GB/s or TFLOPS> (<% of sustainable card ceiling>)
- **Collective Time (if multi-card):** <ms total across N collectives> (<µs/collective>)

#### Mandatory Synthetic Ablation Upper Bounds (Phase 3B)
- `TT_PROBE_STREAM=skip` (reads free): <delta ms> → non-weight floor = <ms>
- `TT_PROBE_FREE_OPS=<classes>` (small ops free): <delta ms>
- `TT_PROBE_BARRIERS` / `pipeline.tsv` top stall reason: <B gather | DRAM wait | NC wait | T0/T2 backpressure>
- `TT_SPACE_REPORT=1` L1 headroom / spill summary: <...>

#### Escalation Trigger(s) Fired
- [ ] Structural Tax ≥ 25%
- [ ] Local win regressed E2E
- [ ] Small ops paying full barrier + DRAM round-trip
- [ ] Control flow / dynamic routing / precision format breaks op-by-op execution

#### Recommended Top Structural Ceiling
- **Target Ceiling:** <one sentence>
- **Upper-Bound Gain from Ablations:** <ms / %>
```

---

## 2. L0–L3 Contract Spec Template (Human Sign-Off Gate)

Fill out and obtain approval before implementing a Regime 3 vertical slice:

```markdown
### L0–L3 Contract Spec — <short_slug>
- **Dossier Reference:** <link/run ID>
- **General Mechanism (ADRs 0001/0003/0004):** <why this is not model- or format-hardcoded>
- **Numeric Contract Impact (ADRs 0005/0006/0008):** <bit-exact | performance contract: error bound, oracle gate, model thresholds>

#### Layer Changes
- **L0 (`burn-tt`, `tt-models`):**
  - <fusion builder / DAG clustering & flush boundaries (`fusion/`), view/residency propagation, trace span, host-sync removal, multi-card topology>
- **L1 (`tt-kernels::tile_op`):**
  - <tile-generic op / indexing map / `TileFormat` edge attribute>
- **L2 (`tt-kernels` graph, residency, barriers, channels):**
  - <L1 lifetimes (`l1::Requirements`), global barriers vs. local semaphores, fusion boundary contract>
- **L3 (`tt-kernels::session`, `tt-isa`, `tt-firmware`):**
  - <`mover/records.rs` record/indirection, `.ttinsn`, `eth_e1.rs`, `program_cache.rs` impact>

#### Vertical-Slice Scope & Structural Gates
- **Micro-Harness / Representative Block:** <exact test or single block>
- **Second/Synthetic Generalization Shape:** <shape + format proving generality>
- **Structural Gates (must pass before full cutover):**
  1. <e.g., Host-device syncs inside step == 0>
  2. <e.g., Ops per block ≤ N; global barriers per block ≤ M>
  3. <e.g., Isolated dominant-op sustained DRAM BW ≥ 60% of card ceiling>
  4. <e.g., Collective latency ≤ X µs/op>
- **Predicted E2E Impact after Cutover:** <ms / %> (kill line if E2E gain < <threshold>)
```

---

## 3. Structural Gate Catalog (Use Before E2E Cutover)

When E2E latency is temporarily masked by adjacent unmigrated layers, gate vertical-slice progress on these hardware-grounded invariants:

| Structural Gate | Healthy Target | How to Verify |
| :--- | :--- | :--- |
| **Host-Device Syncs in Hot Loop** | `0` between step start and output readback | `trace.rs` / `mesh_trace.rs` event timeline |
| **Dispatch & Barrier Density** | Op count reduced by `≥ 3×` in target block; Bucket C trending `< 15%` | `TT_PROFILE` op count + `TT_PROBE_BARRIERS` |
| **Isolated DRAM Utilization** (memory-bound ops) | `≥ 60–75%` of sustainable GDDR6 ceiling across all active channels | `pipeline_meter.rs` / `TT_PROFILE` bytes ÷ isolated kernel time |
| **Tensix Grid Occupancy** | Active cores `≥ 75%` of available grid during heavy GEMM/MoE phases | `tile_op/distribute.rs` plan + `TT_PROFILE` core span |
| **Small-Payload Collective Latency** | Within `2×` of raw Ethernet ping-pong floor (`mesh/meter.rs`) | Standalone collective microbenchmark across target payload size |
| **L1 Residency Hit Rate** (looped / hot weights) | Measured GDDR6 bytes/step drops by expected pinned weight size | `traffic.rs` / DRAM read counters before vs. after |

---

## 4. Secondary-Cliff Audit Checklist

Every vertical slice must clear all six checks before full-model cutover:

- [ ] **Firmware Size & Icache:** `cargo xtask fw-size` passes for `dm_b`, `dm_nc`, `role_t0..2`, and `eth_e1` with headroom; `TT_PROFILE_DETAIL=pipeline` shows no new icache-miss regression.
- [ ] **Program Cache Footprint:** `program_cache.rs` entry count does not explode across shapes/formats (parameterize via runtime args/tables instead of specialized kernel images).
- [ ] **L1 Space & Fragmentation:** `TT_SPACE_REPORT=1` confirms peak L1 allocation stays within budget without forcing smaller blocking factors or DRAM spills elsewhere in the graph.
- [ ] **Numerics & Determinism:** Passes conformance / oracle gate under the declared contract (ADRs 0005, 0006, 0008), including multi-step drift check if touching recurrent/KV/looped state.
- [ ] **Cross-Regime Non-Regression:** Prefill, batched decode, and single-op microbenchmarks stay within `≤ 0.5%` of baseline.
- [ ] **L0 Fusion Overhead & Conformance:** Host-side `burn-tt::fusion` DAG/key-hashing time stays negligible on steady-state trace replay; cluster shapes don't explode `program_cache.rs`; and `burn-tt-conformance` fusion suites (`expected-failures-fusion*.toml`) stay green with zero new regressions.
