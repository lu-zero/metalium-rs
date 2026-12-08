# NVMe-backed KV staging for decode (proposal, 2026-12-08)

Status: **proposal, not built.** Nothing here ran on a card. It rests on the host-side
engine in `mflashkv-rs` (local, MIT, committed and tested) and on APIs that already
exist in this tree; every claim that needs silicon is marked **[est]** or *inferred*.

Lanes it touches: KV capacity for batched decode, host staging in `tt-kmd`, GDDR
allocation in `tt-kernels`.

## Why

Decode's KV cache grows with context and concurrency, and GDDR is the ceiling that
[batching](../plans/batched-decode.md) and long context run into. The KV of old
tokens is cold: the attention of the current step reads it, but the tokens that
produced it are long gone. If cold KV pages can live on NVMe and be paged back
ahead of the attention that needs them, the working set stops being bounded by
GDDR.

On a CUDA box this is MiniMax's MFlashKV: the GPU warp drives the NVMe queue pair
(GPUDirect RDMA) and the SSD DMAs straight into device memory. **Blackhole
cannot do that half**: it is a PCIe endpoint, and nothing on the card posts NVMe
commands. What it can do is the host-staged pipeline below, and the *cache*
technique is unchanged by the transport.

## What already exists

| piece | where | state |
|---|---|---|
| 4 KiB NVMe block I/O, LRU block cache, batch prefetch | `mflashkv-rs` (`BlockCache`, `FileBackend`, `UringBackend`) | built and tested on this host (io_uring + `O_DIRECT`) |
| descriptor ABI of MFlashKV (`IoRequest`/`IoStatus`/`IoBatch`) | `mflashkv-rs::sys` | compile-time layout assertions |
| pinned host memory for the card's NoC | `Kmd::pin_host` (`crates/tt-kmd/src/lib.rs:252`), `HostBuffer` (`crates/tt-kmd/src/host.rs:15`) | exists |
| host <-> GDDR transfer | `Dram::dram_write` / `dram_read` (`crates/tt-device/src/dram.rs:70`) | exists, with the DRAM barrier semantics documented there |
| device KV storage and attention | `burn-tt` / `tt-kernels` | KV lives in GDDR today |

## Data path

```
NVMe --(io_uring, O_DIRECT)--> pinned host page --(PCIe DMA)--> GDDR KV slot
        prefetch block n+1            copy block n, overlapped with compute
```

1. The host cache owns the resident set and calls `prefetch(next_ids)` for the
   attention window after the current one; `UringBackend` already keeps the reads
   in flight.
2. While the Tensix kernel computes block `n`, the host drains block `n+1`'s 4 KiB
   pages into a `HostBuffer`.
3. Before the kernel needs block `n+1`, `dram_write` moves those pages into its
   GDDR slot.

Two buffers per slot (double buffering) are enough to overlap the NVMe read and
the PCIe copy with compute. The kernel-side contract is a KV ring whose slots are
stable GDDR addresses, so a page's destination never moves.

## Cost model

- Every byte crosses the host: SSD -> host page -> GDDR, so the pipeline needs
  `nvme_bw` and `pcie_bw` both above the KV consumption rate of a decode step.
- 4 KiB transfers are latency-dominated on both hops. **[est]** batching many
  pages per DMA and keeping several reads in flight is what makes this viable;
  single-page round trips will not keep up with a layer.
- The win is capacity, not throughput: a step whose KV misses is slower, but a
  step whose KV is prefetched in time is not.

## What would need building

1. A GDDR KV ring in `burn-tt` (fixed slots, host-visible handles) and an eviction
   policy shared with the host block cache.
2. A staging bridge: `BlockCache<UringBackend>` on the host, `HostBuffer` +
   `dram_write` on the card side. It needs `tt-kmd` and `tt-device` as
   dependencies - the first cross-dependency between a host I/O crate and this
   stack.
3. A measurement on the p150a: NVMe read bandwidth (4 KiB), PCIe DMA bandwidth
   for 4 KiB pages, and how much of a read hides behind a Tensix layer.

## Alternatives

- **Recompute instead of store** (re-materialize KV): cheaper GDDR, more FLOPs;
  they compose - staged KV only pays for what is too expensive to recompute.
- **Low-bit KV in GDDR**: orthogonal, multiplies the effective capacity.
- **Device-driven NVMe**: not available on Blackhole without new hardware.

## Risks

- PCIe latency per 4 KiB page may dominate; batching and MDL-style scatter-gather
  would be the mitigations.
- The DRAM barrier in `dram_write` costs a read-back per write; many small writes
  must be coalesced into one range.
- Cache coherence between the host copy and the kernel's view needs one owner per
  slot, which the ring gives.
