//! The Matrix Unit datapath, shared by the matmul gates: `Src` staging, the
//! unpack role's configuration, and the math role's RWC and address-modifier
//! setup.
//!
//! Established one block at a time by `tests/step9_matmul.rs`; it lives here so
//! the tile and multi-tile gates build on the same configuration rather than on
//! a copy of it.

mod block_stream;
mod chunk;
mod host_tilize;
mod items;
mod k_block;
mod layout;
mod live_rows;
mod pair_order;
mod prelude;
mod probes;
mod retarget;
mod src_route;
mod staging;
mod subblocked;
pub mod weight_stream;

use crate::loops::Item;
use items::{matmul_items_laid, matmul_items_reloading};
use tt_isa::format::{SrcType, TileFormat};
use tt_isa::frontend::mop::MopConfig;
use tt_isa::isa::Instruction;
use tt_isa::sync::Semaphore;
use tt_isa::tile::{L1Format, TileDescriptor};

pub use block_stream::set_block_loops;
pub(crate) use block_stream::{
    block_stream_bytes, block_stream_layout, block_stream_programs, block_stream_requirements,
    BlockStreamLayout,
};
#[cfg(test)]
pub(crate) use block_stream::{block_stream_kernel_looped, LOOPS_HERE};
pub use chunk::{
    chunk_fits, chunk_fits_in, matmul_chunked, plan, plan_floor, plan_in, probe_plan_at, ChunkShape,
};
pub use host_tilize::{
    detilize_from, detilize_packed, pack_bfp_into, pack_source_into, tilize_f32, tilize_f32_fp32,
    tilize_into, TILE_IMAGE_BYTES,
};
pub(crate) use items::untilized_fits;
pub use items::{matmul_items, PackLayout};
pub(crate) use k_block::{
    k_block_kernel, k_block_layout, k_block_layout_with, k_block_placed, k_block_requirements,
    k_stream_layout, k_stream_requirements, StreamLayout,
};
pub use k_block::{packed_a_pairs, packed_a_pairs_from};
pub use layout::{
    half, matmul_requirements, matmul_requirements_top_b, matmul_requirements_with, plan_layout,
    plan_layout_in, plan_layout_packed_a, plan_layout_route, tile_image_bytes, Layout,
    MatmulBuffers, Slots, Staging,
};
pub(crate) use layout::{matmul_requirements_placed, slots_layout};
pub use live_rows::{set_trim_rows, LiveRows};
pub(crate) use pair_order::pair_code;
#[cfg(test)]
pub(crate) use pair_order::ORDER_HERE;
pub use pair_order::{
    pair_order, set_pair_order, PairOrder, MATH_AM_NEXT_HALF, MATH_AM_NEXT_PHASE,
};
pub(crate) use prelude::conversion_math;
pub use prelude::{
    math_prelude, probe_late_math, stage_operand, unpack_prelude, Operands, MATH_AM_FI,
    MATH_AM_GROUP, MATH_AM_HALF, MATH_AM_PHASE, ROW, SRC_A_ROW, SRC_B_ROW, TF32_CODE,
};
pub use probes::{
    probe_fp32_row_strides, probe_half_whole_srcb, probe_one_b_column, probe_skip_reload,
    probe_throttle, probe_throttle_override,
};
pub use src_route::{SrcFormats, SrcRoute};
pub use staging::{
    matmul, matmul_with, stage_matmul, stage_matmul_with, StagedMatmul, MATMUL_OUT, MATMUL_STAGE,
};
pub(crate) use subblocked::{
    dst_row_plan, dst_tile_blocks, reload_switch, src_set_ovrd, subblock_init,
};
pub use subblocked::{
    dst_subblocks, probe_dst_mutation, set_dst_subblocks, subblocked_built, DstMutation,
};

/// The matmul's names for the two semaphores its math and pack roles hand
/// `Dst` over with, as its plan assigned them. The semaphores themselves are
/// ordinary `crate::l1` declarations, as any kernel's are -- a starting value
/// and a live range -- and what a run initialises comes from the plan
/// ([`Layout::init`]), so nothing here is special to a matmul but which is
/// which.
///
/// `ready` is math -> pack, "`Dst` holds a finished output tile"; `free` is
/// pack -> math, "the packer has finished reading `Dst`; it may be cleared",
/// and starts at one, so the first output tile does not wait.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct MatmulSemaphores {
    pub ready: Semaphore,
    pub free: Semaphore,
}

impl MatmulSemaphores {
    /// Declare the pair in `req`, live in `live`: `ready` starting at zero
    /// and `free` at one. A run leaves both where they started -- each `ready`
    /// posted is taken, and `free` is taken and given back once per output
    /// tile -- which is what lets a resident tile skip the setup run between
    /// matmuls (`Kernel::restores_semaphores`).
    pub fn declare(
        req: &mut crate::l1::Requirements,
        live: std::ops::Range<u32>,
    ) -> (crate::l1::Sem, crate::l1::Sem) {
        (
            req.semaphore("matmul Dst ready", 0, live.clone()),
            req.semaphore("matmul Dst free", 1, live),
        )
    }

    /// The pair as `plan` placed it.
    pub fn planned(
        plan: &crate::l1::Plan,
        (ready, free): (crate::l1::Sem, crate::l1::Sem),
    ) -> Self {
        MatmulSemaphores {
            ready: plan.semaphore(ready),
            free: plan.semaphore(free),
        }
    }

    /// The pair where `l1` placed them ([`MatmulSemaphores::declare`]'s names).
    pub fn placed(l1: &crate::l1::Placed) -> Self {
        MatmulSemaphores {
            ready: l1.semaphore("matmul Dst ready"),
            free: l1.semaphore("matmul Dst free"),
        }
    }

    /// The pair, and their initialisation, for a matmul that is the whole of
    /// a tile's work: a plan of nothing else.
    pub fn alone() -> (Self, Vec<crate::runtime::SemaphoreInit>) {
        let mut req = crate::l1::Requirements::new(1);
        let sems = Self::declare(&mut req, 0..1);
        let plan = req
            .plan(crate::l1::arena())
            .expect("two semaphores always fit");
        (Self::planned(&plan, sems), plan.semaphore_init())
    }
}

/// One output tile: the `(A, B)` tile-image pairs it accumulates, in order, and
/// where its 1024 datums are packed.
#[derive(Clone, Debug)]
pub struct OutputTile {
    pub pairs: Vec<(u64, u64)>,
    pub out: u64,
}

/// The unpacker's view of a `tt_layout::Layout::tt_metal_32x32` tile in
/// `format`: four 16x16 faces, one per `Z` plane.
///
/// `ZDim` sits in descriptor word 1, which ttsim models; words 2 and 3 stay
/// zero (divergence row 29).
pub fn tile_descriptor(format: L1Format) -> TileDescriptor {
    TileDescriptor::zeroed()
        .with_x_dim(16)
        .with_y_dim(16)
        .with_z_dim(4)
        .with_is_uncompressed(true)
        .with_in_data_format_raw(format.code().expect("only measured format codes"))
}

/// `OutDataFormat` BF16 (divergence row H).
pub const BF16_CODE: u32 = 5;

/// Datums in one face.
pub const FACE_DATUMS: u32 = 256;
/// `Dst` rows one 32x32 FP32 output tile occupies: four faces of sixteen.
pub const TILE_DST_ROWS: u32 = 64;

/// The three role programs of one 32x32 output tile, `C = sum over k of
/// A_k @ B_k`, for the `in_fmt` tile images at `pairs[k] = (A_k, B_k)`,
/// converted to `out_fmt` in `Src`, packed as FP32 in
/// sixty-four contiguous `Dst` rows -- the output tile's four faces in order,
/// without a header -- to `out`.
///
/// Output face `(i, j)` lives in `Dst` rows `16 * (2i + j)..`; for each `k` it
/// takes `A_k` face `(i, k')` into `SrcB` and `B_k` face `(k', j)` into `SrcA`,
/// `k' = 0, 1`, and two `MVMUL`s, one per eight-row half of `SrcB`. That is
/// sixteen unpack pairs per `k` through two banks each, so the roles must run
/// concurrently (`harness::Run::concurrent` with the plan's `Layout::init`).
pub fn tile_roles(
    pairs: &[(u64, u64)],
    sems: MatmulSemaphores,
    in_fmt: L1Format,
    out_fmt: u32,
    fidelity: Fidelity,
    out: u64,
) -> [Vec<Instruction>; 3] {
    matmul_roles(
        &[OutputTile {
            pairs: pairs.to_vec(),
            out,
        }],
        sems,
        in_fmt,
        out_fmt,
        fidelity,
    )
}

/// How many of the Matrix Unit's four fidelity phases each `MVMUL` block runs
/// (`MatrixUnit.md`; LLK's `MathFidelity`).
///
/// Phase `p` multiplies one slice of `SrcA`'s mantissa by one slice of `SrcB`'s,
/// and the four together are the whole product: [`Fidelity::HiFi4`] is exact
/// wherever the `Src` values and their FP32 sums are, and [`Fidelity::Lo`] keeps
/// only the high slices -- exact for operands with at most seven significant bits
/// in `A` and five in `B`, and otherwise the least precise product on offer.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Fidelity {
    /// Phase 0 only.
    Lo,
    /// Phases 0 and 1.
    HiFi2,
    /// Phases 0, 1 and 2.
    HiFi3,
    /// All four phases.
    HiFi4,
}

impl Fidelity {
    /// The number of phases, 1 to 4.
    pub const fn phases(self) -> u32 {
        match self {
            Fidelity::Lo => 1,
            Fidelity::HiFi2 => 2,
            Fidelity::HiFi3 => 3,
            Fidelity::HiFi4 => 4,
        }
    }

    /// The fidelity that runs the first `phases` phases, 1 to 4.
    pub const fn from_phases(phases: u32) -> Option<Fidelity> {
        match phases {
            1 => Some(Fidelity::Lo),
            2 => Some(Fidelity::HiFi2),
            3 => Some(Fidelity::HiFi3),
            4 => Some(Fidelity::HiFi4),
            _ => None,
        }
    }

    /// The fewest phases that take every mantissa bit both operands bring into `Src`
    /// ([`tt_isa::format::full_precision_phases`]): `b` is the operand in `SrcA` (in1),
    /// `a` the one in `SrcB` (in0). `None` where no phase count takes every bit.
    pub const fn full_precision(
        a: (TileFormat, SrcType),
        b: (TileFormat, SrcType),
    ) -> Option<Fidelity> {
        match tt_isa::format::full_precision_phases(b, a) {
            Some(phases) => Fidelity::from_phases(phases),
            None => None,
        }
    }
}

/// [`tile_roles`] for several output tiles, one after another through `Dst`.
///
/// The math role clears `Dst` for each output tile only once the pack role has
/// finished reading the last one (`sems.free`), and the pack role packs each
/// only once the math role has finished writing it (`sems.ready`). One output
/// tile is in `Dst` at a time; double-buffering it is Phase 9.
///
/// With more than one fidelity phase, each `SrcB` half gets one `MVMUL` per
/// phase on the same banks, each with address modifier 1, whose only effect is
/// `FidelityIncr` ([`math_prelude`]; `RWCs.md`, `ApplyAddrMod`), and the
/// `SETRWC` that selects the next half also puts the phase back to zero -- so
/// nothing depends on whether the phase counter wraps.
pub fn matmul_roles(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    in_fmt: L1Format,
    out_fmt: u32,
    fidelity: Fidelity,
) -> [Vec<Instruction>; 3] {
    matmul_roles_with(outputs, sems, SrcFormats::same(in_fmt, out_fmt), fidelity)
}

/// [`matmul_roles`] with each operand in its own format ([`SrcFormats`]).
pub fn matmul_roles_with(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    fmts: SrcFormats,
    fidelity: Fidelity,
) -> [Vec<Instruction>; 3] {
    let [unpack, math, pack] = matmul_items_reloading(
        outputs,
        sems,
        fmts,
        fidelity,
        None,
        false,
        LiveRows::All,
        Out::Fp32,
    );
    // `REPLAY` alone for now: a kernel step does not carry a MOP
    // configuration to the roles' mailboxes yet (X2b).
    let lower = |items: &[Item]| crate::loops::lower_with(items, false).words;
    [lower(&unpack), lower(&math), lower(&pack)]
}

/// [`matmul_roles`], lowered with the MOP as well: each role's words and the
/// MOP configuration its loops took, for a kernel that carries it to the
/// roles' mailboxes (`runtime::Kernel::mop`, `tensor::Step::Kernel`).
///
/// `allow_mop` false lowers with `REPLAY` alone: on ttsim, whose frontend
/// FIFO takes a `MOP`'s whole expansion without backpressure and overflows
/// where silicon would stall the expander (divergence row 68).
#[allow(clippy::too_many_arguments)]
pub fn matmul_kernel(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    in_fmt: L1Format,
    out_fmt: u32,
    fidelity: Fidelity,
    allow_mop: bool,
    b_transposed: bool,
    live: LiveRows,
) -> ([Vec<Instruction>; 3], [Option<MopConfig>; 3]) {
    matmul_kernel_with(
        outputs,
        sems,
        SrcFormats::same(in_fmt, out_fmt),
        fidelity,
        allow_mop,
        b_transposed,
        live,
    )
}

/// [`matmul_kernel`] with each operand in its own format ([`SrcFormats`]).
pub fn matmul_kernel_with(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    fmts: SrcFormats,
    fidelity: Fidelity,
    allow_mop: bool,
    b_transposed: bool,
    live: LiveRows,
) -> ([Vec<Instruction>; 3], [Option<MopConfig>; 3]) {
    matmul_kernel_as(
        outputs,
        sems,
        fmts,
        fidelity,
        allow_mop,
        b_transposed,
        live,
        Out::Fp32,
        PackLayout::Tiles,
    )
}

/// [`matmul_kernel_with`], each output packed as `out` says: FP32, or rounded to BF16 by the
/// compress's quantize in the math role once its `K` chain is done, then packed as BF16
/// ([`Out`]; roadmap W1, native BF16 arithmetic); laid in L1 as `pack_layout` says
/// ([`PackLayout`]).
#[allow(clippy::too_many_arguments)]
pub fn matmul_kernel_as(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    fmts: SrcFormats,
    fidelity: Fidelity,
    allow_mop: bool,
    b_transposed: bool,
    live: LiveRows,
    out: Out,
    pack_layout: PackLayout,
) -> ([Vec<Instruction>; 3], [Option<MopConfig>; 3]) {
    let [unpack, math, pack] = matmul_items_laid(
        outputs,
        sems,
        fmts,
        fidelity,
        None,
        b_transposed,
        live,
        out,
        pack_layout,
    );
    // With `allow_mop`, a `MOP` on the math role only: on silicon (row AE) one
    // on the unpack or pack role made MNIST inference slower (0.487 -> 0.500,
    // 0.528 ms a batch), and the math role's is no faster end to end on the
    // fixed mover firmware, so the session passes `false`.
    let (u, m, p) = (
        crate::loops::lower_with(&unpack, false),
        crate::loops::lower_with(&math, allow_mop),
        crate::loops::lower_with(&pack, false),
    );
    ([u.words, m.words, p.words], [u.mop, m.mop, p.mop])
}

/// What a product's pack writes ([`crate::sfpu::kernel::Out`]): FP32, or its result rounded to
/// BF16 and packed as BF16 (roadmap W1, native BF16 arithmetic).
pub use crate::sfpu::kernel::Out;

/// The three role programs of a `tiles`-shaped run, built once per process.
///
/// They depend on nothing but the shape, the route and the fidelity -- the L1
/// layout is a function of the shape ([`plan_layout`]) -- and building them was
/// most of a chunk's host time: [`plan`] builds every candidate it probes, on
/// every call. `build` must be `matmul_roles` over that shape's layout.
pub(crate) fn programs(
    tiles: ([usize; 3], Staging),
    route: SrcRoute,
    fidelity: Fidelity,
    sems: MatmulSemaphores,
    live: LiveRows,
    build: impl FnOnce() -> [Vec<Instruction>; 3],
) -> std::sync::Arc<[Vec<Instruction>; 3]> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    // The semaphores are part of the programs: the same shape planned beside
    // another kernel may be given different ones.
    // The programs name the layout's addresses, planned in the arena (`crate::l1::arena`).
    type Key = (
        ([usize; 3], Staging),
        SrcRoute,
        Fidelity,
        MatmulSemaphores,
        LiveRows,
        u64,
        PairOrder,
    );
    type Roles = Arc<[Vec<Instruction>; 3]>;
    static CACHE: OnceLock<Mutex<HashMap<Key, Roles>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let key = (
        tiles,
        route,
        fidelity,
        sems,
        live,
        crate::l1::arena().end,
        pair_order(),
    );
    if let Some(p) = cache.lock().unwrap().get(&key) {
        return p.clone();
    }
    let built = Arc::new(build());
    cache.lock().unwrap().insert(key, built.clone());
    built
}

/// [`programs`] for [`matmul_kernel`]: the programs and their MOP
/// configurations, built once per process.
#[allow(clippy::too_many_arguments)]
pub(crate) fn kernel_programs(
    tiles: [usize; 3],
    half: u32,
    route: SrcRoute,
    fidelity: Fidelity,
    sems: MatmulSemaphores,
    allow_mop: bool,
    b_transposed: bool,
    live: LiveRows,
    out: Out,
    build: impl FnOnce() -> ([Vec<Instruction>; 3], [Option<MopConfig>; 3]),
) -> (
    std::sync::Arc<[Vec<Instruction>; 3]>,
    [Option<MopConfig>; 3],
) {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    // `half`: the half of a double-buffered pair (`Staging::SlotsHalf`), whose
    // programs name addresses `half()` apart under the same semaphores -- or any
    // other layout a caller tells apart (a K-streamed chunk's).
    type Key = (
        [usize; 3],
        u32,
        SrcRoute,
        Fidelity,
        MatmulSemaphores,
        bool,
        bool,
        LiveRows,
        Out,
        u64,
        u64,
        PairOrder,
    );
    type Value = (Arc<[Vec<Instruction>; 3]>, [Option<MopConfig>; 3]);
    static CACHE: OnceLock<Mutex<HashMap<Key, Value>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let key = (
        tiles,
        half,
        route,
        fidelity,
        sems,
        allow_mop,
        b_transposed,
        live,
        out,
        // The layout was planned in the arena (`crate::l1::arena`), `B`'s ring against
        // `crate::l1::ring_end`.
        crate::l1::arena().end,
        crate::l1::ring_end(),
        pair_order(),
    );
    if let Some(p) = cache.lock().unwrap().get(&key) {
        return p.clone();
    }
    let (roles, mop) = build();
    let built = (Arc::new(roles), mop);
    cache.lock().unwrap().insert(key, built.clone());
    built
}

#[cfg(test)]
#[path = "matmul_order.rs"]
pub(crate) mod order;

#[cfg(test)]
mod tests;
