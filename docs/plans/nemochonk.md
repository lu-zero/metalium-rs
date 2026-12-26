# NemoChonk (Mistral 5 Nano, 95B-A7B) on the card

Open work. NemoChonk is **the first user of the NVMe-backed KV staging**
([proposal](../proposals/nvme-kv-staging.md), PR #67): its KV cache is the staging's
first ring, and its 63 GB of weights are the reason the staging bridge must generalize
from KV pages to weight pages.

## References

- The checkpoint: `/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview/`
  — strict sharded safetensors (4 shards, 63.3 GB, consolidated index),
  `params.json`, `tekken.json`. FP8-block U8 weights with F32 `qscale_weight`
  scales, MXFP4-packed routed experts, megatron naming.
- Formula/layout reference: burn-vllm's `src/nemochonk/` +
  `crates/model-loader/src/models/nemochonk/` and its oracle ledger
  (`docs/nemochonk-oracle.md`, claim levels L0/L1/L2; `docs/kernel-specs.md` §7
  per-op tolerances).
- On-card layout/performance reference: rapidtt's `nets/mistral5.py` and
  `tools/convert/mistral5.py` (already runs this model on P150A: 147 t/s one user
  on one card, 532 t/s on four).

## Phases

- [x] **L0 gate** (`crates/tt-models/src/nemochonk/`): `params.json` ranges, the
  72-slot layer plan derived from the index, DSA sharing, and every index tensor
  consumed exactly once. Verified against the real checkpoint
  (`NEMOCHONK_CHECKPOINT=... cargo test -p tt-models --lib nemochonk -- --ignored`).
- [ ] **L1**: f32 CPU forward on burn-flex/tt-dummy from the validated plan;
  determinism, prefill == decode, MTP greedy == plain greedy (the burn-vllm
  ledger's L1).
- [x] **Loader** (`weights.rs`): mmap'd sharded safetensors read with the
  inventory gate as its precondition; `fp8_dequant` (BF16 E4M3 fake-quant times
  F32 UE8M0 qscale per 32-block) and `mxfp4_dequant` (U8 E2M1 nibbles low-first
  times E8M0 scale per 32) verified against the real checkpoint. Dequant stays at
  repack/stream time; nothing is held twice.
- [ ] **KV ring + NVMe staging**: the GDDR KV ring with stable slots in burn-tt
  and the host staging bridge (`mflashkv-rs` → `Kmd::pin_host` → `dram_write`),
  exactly the proposal's build list; NemoChonk's fp8 KV cache is the first
  resident set. Then the same bridge for weight pages (63 GB does not fit the
  card's 32 GiB GDDR).
- [ ] **Device model**: the layer plan drives a `tt-models` module — DSA sparse
  attention + fp8 indexer, GDP mamba2 mixer (conv1d on `short_conv`, delta
  rule on `delta_bound`, householder new), 3-stream wide residual, latent MoE on
  `moe.rs`, MTP draft on `speculative.rs`, vision on `image_input`.
- [ ] **Gates**: ttsim op gates per new op (adding-an-op.md contract), silicon
  smoke entry, agreement gate per the two numeric contracts (ADR 0006/0008).

## Constraints

- The two numeric contracts hold (ADR 0006): reference (bit-exact) for conformance
  gates, performance for serving; state which with every number.
- No GGUF dependency in shippable crates (issue #51); the safetensors release is
  the primary path.
- Weight residency is a design decision, not an afterthought: 63 GB vs 32 GiB
  GDDR means host-RAM/NVMe streaming (rapidtt's vault) or multi-card; the plan
  picks one with measurements before any device model lands.
