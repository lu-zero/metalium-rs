//! One tile row streamed over `K`: a packed `A`'s pairs, the L1 of a `K` block and of its two
//! alternating halves, and the block's kernel.

use super::items::matmul_items_reloading;
use super::layout::{matmul_requirements_placed, Layout, Slots};
use super::live_rows::LiveRows;
use super::probes::PROBE_FP32_ROW_STRIDES;
use super::src_route::SrcRoute;
use super::{Fidelity, MatmulSemaphores, Out, OutputTile};
use tt_isa::isa::Instruction;
use tt_isa::sync::Semaphore;

/// `outputs` with each pair's `A` tile where a packed `A` ([`crate::tensor::pack_row`]) holds
/// it: its packed tiles read into the slots from `a_at` (a [`tt_isa::dm::TILE_SLOT`] apart in
/// any format, as `READ_RUN` lays them), the first holding `K` tile `k0 / 32 * 32`, and pair `q`
/// this block's `K` tile `k0 + q`. The unpacker reads a face as 16 rows of `row_bytes`
/// ([`SrcRoute::packed_row_bytes`]: 64 in FP32, 32 in BF16) from its base (past a 16-byte
/// header): `K` tile `kk`'s faces `(0, 0)` and `(0, 1)` start at row `kk % 16` of the packed faces
/// `((kk % 32) / 16, 0)` and `((kk % 32) / 16, 1)`, which are a face (`16 row_bytes`) apart as a
/// tile's faces `(0, 0)` and `(0, 1)` are -- under the faces order and the 512-datum whole
/// unpack alike. So `SrcB`'s row 0 is `K` tile `kk`'s row 0, and its other rows hold later packed
/// rows, which only reach output rows past the one a packed product has.
pub fn packed_a_pairs(
    outputs: &[OutputTile],
    a_at: u64,
    k0: usize,
    row_bytes: u64,
) -> Vec<OutputTile> {
    packed_a_pairs_from(outputs, a_at, k0 / 32, k0, row_bytes)
}

/// [`packed_a_pairs`] with the slots from `a_at` holding the packed tiles from `first` on (a
/// K-streamed product's whole packed `A`, `first` 0).
pub fn packed_a_pairs_from(
    outputs: &[OutputTile],
    a_at: u64,
    first: usize,
    k0: usize,
    row_bytes: u64,
) -> Vec<OutputTile> {
    let row_bytes = match PROBE_FP32_ROW_STRIDES.load(std::sync::atomic::Ordering::Relaxed) {
        true => 64,
        false => row_bytes,
    };
    outputs
        .iter()
        .map(|o| OutputTile {
            pairs: o
                .pairs
                .iter()
                .enumerate()
                .map(|(q, &(_, b))| {
                    let kk = k0 + q;
                    let tile = (kk / 32 - first) as u64;
                    let r = (kk % 32) as u64;
                    let a = a_at
                        + tile * tt_isa::dm::TILE_SLOT
                        + (r / 16) * 32 * row_bytes
                        + (r % 16) * row_bytes;
                    (a, b)
                })
                .collect(),
            out: o.out,
        })
        .collect()
}

/// Continuation state: the prior FP32 tile and the two-way reset/load handshake.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Reload {
    pub prior: u64,
    pub cleared: Semaphore,
    pub loaded: Semaphore,
}

/// One-output K block, with a separate prior tile and declared handshakes.
pub(crate) fn k_block_layout(kt: usize) -> Result<(Layout, Reload), crate::runtime::RunError> {
    k_block_layout_with(kt, kt, Slots::FP32)
}

/// [`k_block_layout`] with `a_slots` slots for `A`: a packed `A`'s, `ceil(kt / 32) + 1` (a block's
/// `K` range may start inside a packed tile), and each operand's tiles its slot apart
/// ([`SrcRoute::slots`]).
pub(crate) fn k_block_layout_with(
    kt: usize,
    a_slots: usize,
    slots: Slots,
) -> Result<(Layout, Reload), crate::runtime::RunError> {
    let req = std::sync::Arc::new(k_block_requirements(kt, a_slots, slots));
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|_| crate::runtime::RunError::DoesNotFit {
            what: "a K-block matmul",
            bytes: (2 * kt + 2) as u64 * tt_isa::dm::TILE_SLOT,
            limit: crate::l1::arena().len(),
        })?;
    Ok(k_block_placed(
        kt,
        slots,
        &crate::l1::Placed::new(req, plan, 0),
    ))
}

/// What a K block of `kt` tiles needs ([`k_block_layout_with`]): a product's rings, a prior tile
/// and the reload's two semaphores ([`k_block_placed`] reads them back).
pub(crate) fn k_block_requirements(
    kt: usize,
    a_slots: usize,
    slots: Slots,
) -> crate::l1::Requirements {
    let mut m = matmul_requirements_placed([1, kt, 1], a_slots, false, slots);
    m.req
        .scratch("matmul prior", tt_isa::dm::TILE_SLOT, 64, 0..1);
    m.req.semaphore("matmul cleared", 0, 0..1);
    m.req.semaphore("matmul loaded", 0, 0..1);
    m.req
}

/// A K block of `kt` tiles where its [`k_block_requirements`] were placed.
pub(crate) fn k_block_placed(kt: usize, slots: Slots, l1: &crate::l1::Placed) -> (Layout, Reload) {
    let (a_at, b_at) = (l1.addr("matmul A"), l1.addr("matmul B"));
    let layout = Layout {
        a_at,
        b_at,
        outputs: vec![OutputTile {
            pairs: (0..kt)
                .map(|k| (a_at + k as u64 * slots.a, b_at + k as u64 * slots.b))
                .collect(),
            out: l1.addr("matmul out") + tt_isa::dm::TILE_DATA,
        }],
        sems: MatmulSemaphores::placed(l1),
        init: l1.semaphore_init(),
    };
    (
        layout,
        Reload {
            prior: l1.addr("matmul prior"),
            cleared: l1.semaphore("matmul cleared"),
            loaded: l1.semaphore("matmul loaded"),
        },
    )
}

/// The L1 of a one-row product streamed over `K` in chunks of `kq` tiles ([`k_stream_layout`]):
/// a packed `A` read once, and two halves, each a chunk's `B` and an output slot. Chunk `c` runs
/// in half `c % 2`; it reloads the partial chunk `c - 1` packed in the other half's output slot
/// ([`Reload`], the K block's FP32 reload, from L1 rather than GDDR), and packs its own into its
/// half's. So the mover reads chunk `c + 1` while chunk `c` computes, and only a column's last
/// chunk is written out.
#[derive(Clone, Debug)]
pub(crate) struct StreamLayout {
    pub a_at: u64,
    pub b_at: [u64; 2],
    /// `B`'s tiles apart ([`SrcRoute::b_slot`]).
    pub b_slot: u64,
    /// Each half's output slot (its first byte: the packer writes past the header).
    pub out: [u64; 2],
    pub sems: MatmulSemaphores,
    pub cleared: Semaphore,
    pub loaded: Semaphore,
    pub init: Vec<crate::runtime::SemaphoreInit>,
}

impl StreamLayout {
    /// Chunk `c` (its `K` tiles from `k0`, `kq` of them) as a K block: its layout, `A`'s pairs
    /// in the packed `A`, and its reload of the partial before it.
    pub fn chunk(
        &self,
        c: usize,
        k0: usize,
        kq: usize,
        row_bytes: u64,
    ) -> (Layout, Option<Reload>) {
        let h = c % 2;
        let outputs = vec![OutputTile {
            pairs: (0..kq)
                .map(|q| (self.a_at, self.b_at[h] + q as u64 * self.b_slot))
                .collect(),
            out: self.out[h] + tt_isa::dm::TILE_DATA,
        }];
        let layout = Layout {
            a_at: self.a_at,
            b_at: self.b_at[h],
            outputs: packed_a_pairs_from(&outputs, self.a_at, 0, k0, row_bytes),
            sems: self.sems,
            init: self.init.clone(),
        };
        let reload = (c > 0).then_some(Reload {
            prior: self.out[1 - h],
            cleared: self.cleared,
            loaded: self.loaded,
        });
        (layout, reload)
    }
}

/// [`StreamLayout`] for chunks of `kq` `K` tiles, a packed `A` of `a_slots` tiles and `B`'s
/// tiles `b_slot` bytes apart ([`SrcRoute::b_slot`]).
pub(crate) fn k_stream_layout(
    kq: usize,
    a_slots: usize,
    b_slot: u64,
) -> Result<StreamLayout, crate::runtime::RunError> {
    use tt_isa::dm::TILE_SLOT;
    let req = std::sync::Arc::new(k_stream_requirements(kq, a_slots, b_slot));
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|_| crate::runtime::RunError::DoesNotFit {
            what: "a K-streamed matmul",
            bytes: (a_slots + 2) as u64 * TILE_SLOT + 2 * kq as u64 * b_slot,
            limit: crate::l1::arena().len(),
        })?;
    Ok(StreamLayout::placed(
        b_slot,
        &crate::l1::Placed::new(req, plan, 0),
    ))
}

/// What a [`StreamLayout`] needs: the packed `A`'s ring, two halves' `B` rings and output slots,
/// and four semaphores ([`StreamLayout::placed`] reads them back).
pub(crate) fn k_stream_requirements(
    kq: usize,
    a_slots: usize,
    b_slot: u64,
) -> crate::l1::Requirements {
    use crate::l1::{Endpoint, Requirements};
    use tt_isa::dm::TILE_SLOT;
    let mut req = Requirements::new(1);
    let mut ring = |name, page: u64, pages: usize, from, to| {
        req.cb(
            name,
            page,
            pages as u32,
            tt_isa::dram::ALIGN,
            from,
            to,
            0..1,
        )
    };
    let (input, output) = (
        (Endpoint::Mover, Endpoint::Unpack),
        (Endpoint::Pack, Endpoint::Mover),
    );
    ring("matmul A", TILE_SLOT, a_slots, input.0, input.1);
    for name in STREAM_B {
        ring(name, b_slot, kq, input.0, input.1);
    }
    for name in STREAM_OUT {
        ring(name, TILE_SLOT, 1, output.0, output.1);
    }
    MatmulSemaphores::declare(&mut req, 0..1);
    req.semaphore("matmul cleared", 0, 0..1);
    req.semaphore("matmul loaded", 0, 0..1);
    req
}

const STREAM_B: [&str; 2] = ["matmul B, half 0", "matmul B, half 1"];
const STREAM_OUT: [&str; 2] = ["matmul out, half 0", "matmul out, half 1"];

impl StreamLayout {
    /// The layout where its [`k_stream_requirements`] were placed, `B`'s tiles `b_slot` apart.
    pub fn placed(b_slot: u64, l1: &crate::l1::Placed) -> StreamLayout {
        StreamLayout {
            a_at: l1.addr("matmul A"),
            b_at: STREAM_B.map(|b| l1.addr(b)),
            b_slot,
            out: STREAM_OUT.map(|o| l1.addr(o)),
            sems: MatmulSemaphores::placed(l1),
            cleared: l1.semaphore("matmul cleared"),
            loaded: l1.semaphore("matmul loaded"),
            init: l1.semaphore_init(),
        }
    }
}

/// First/continuation programs share the Matrix Unit's original product order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn k_block_kernel(
    layout: &Layout,
    reload: Option<Reload>,
    route: SrcRoute,
    fidelity: Fidelity,
    b_transposed: bool,
    live: LiveRows,
    out: Out,
) -> [Vec<Instruction>; 3] {
    let items = matmul_items_reloading(
        &layout.outputs,
        layout.sems,
        route.src_formats(),
        fidelity,
        reload,
        b_transposed,
        live,
        out,
    );
    items.map(|items| crate::loops::lower_with(&items, false).words)
}
