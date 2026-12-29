---
number: 7
title: "Hashed n-gram embedding tables stay host/SSD-resident"
status: "accepted"
affected_paths:
  - "crates/tt-models/src/qwen4/ple.rs"
  - "crates/tt-models/src/qwen4/ple/hash.rs"
  - "crates/tt-models/src/qwen4/ple/table.rs"
  - "crates/tt-models/src/generate/decoder.rs"
  - "crates/tt-models/src/generate/host_rows.rs"
  - "crates/tt-tests/tests/ladder_support/mod.rs"
  - "crates/tt-models/src/qwen4/README.md"
---

# 7. Hashed n-gram embedding tables stay host/SSD-resident

## Context
Qwen4-35B-A3B ([README](../../crates/tt-models/src/qwen4/README.md)) adds a per-layer n-gram embedding (PLE):
- **Size.** About 1.6e8 rows of 128 values, so 20.5B parameters: ~41 GB in BF16, ~20 GB in the FP8 checkpoint.
- **Reads.** One layer reads it. Each token reads 16 rows, whose ids come from a hash of the previous three token ids. That is about 4 KB a token.

The repository's rule is that a model's tensors live in GDDR and gates reject host compute and intermediate downloads. Under that rule the table would need ~20 GB of GDDR across two cards. That leaves no room for BFP8 experts (17 GB a card) and traces (~8 GB a card).

The owner decided on 2026-12-04: n-gram tables are designed to be SSD-resident on the host and are a specific exception to the device-resident rule.

## Decision
- **Host-resident.** A hashed n-gram embedding table stays in its checkpoint file on the host SSD, read through `mmap`. It is never uploaded whole.
- **What the host may do for it, and nothing else:**
  - hash token ids into row ids;
  - read those rows;
  - decode their storage format (for example FP8 E4M3 times its block scale) to the step's activation dtype;
  - upload them into one declared, fixed-shape per-step input buffer.
- **Everything after the lookup runs on the card:** projections, norms, gating, convolution.
- **The token ids the hash needs** are the ones the host already receives each step.
- **Model gates** allow exactly the declared upload: its byte count per token and one upload per step or chunk. Any other host traffic or host arithmetic still fails the gate.

## Consequences
- The step has a host lookup on its critical path: 16 random SSD reads, page-cache hot after warm-up, plus a 4 KB upload. Measure it in the profile mode and report it beside the step time.
- A fully on-card decode loop, with no host turn between steps, has to move the hash and the gather to the card. That would mean a mover record with the table in GDDR. It is out of scope until a model needs it.
- This ADR covers only hashed n-gram lookup tables. Ordinary token-embedding tables, experts and every other weight stay in GDDR, as before.
