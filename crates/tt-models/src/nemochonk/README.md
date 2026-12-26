# NemoChonk (Mistral 5 Nano, 95B-A7B)

Checkpoint handling for the NemoChonk release: the L0 gate that validates a
checkpoint directory (`params.json` + `consolidated.safetensors.index.json`)
before any device path exists — config ranges, the 72-slot layer plan derived
from tensor names, DSA sharing, and every index tensor consumed exactly once.

The plan for the full model, with NemoChonk as the first user of the NVMe-backed
KV staging, is [docs/plans/nemochonk.md](../../../../docs/plans/nemochonk.md).
Validation logic is ported from the burn-vllm reference
(`../burn-vllm` `crates/model-loader/src/models/nemochonk/`).

Run the gate against a local checkpoint:

```bash
NEMOCHONK_CHECKPOINT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview \
  cargo test -p tt-models --lib nemochonk -- --ignored
```
