//! Batched products: many products of tensors' blocks as one op.

use tt_isa::dm::record::TensorRef;
use tt_isa::format::TileFormat;

use super::block_model::{blocked_paths_model, other_form, planned_product};
use super::block_stream::block_stream_plan;
use super::k_blocks::k_block_size;
use super::measured::BlockSource;
use super::probes::LOWERING_BATCHED;
use super::reads::BlockStream;
use crate::matmul::{self, Fidelity, SrcRoute, Staging};
use crate::tensor::alloc::DramAlloc;
use crate::tensor::error::{Result, TensorError};
use crate::tensor::work::{blocks, pipelining_pays, Work};
use crate::tensor::{DramTensor, Elem};
use crate::tile_op::distribute::Overlap;

/// One operand of a [`matmul_dram_batched`] product: the block of a tensor
/// whose top-left element is `at` (a multiple of 32 on both axes), read
/// transposed or not. Its extent is the product's `[m, k]` or `[k, n]`
/// (transposed: `[k, m]`, `[n, k]`) of the tensor's elements.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub at: [usize; 2],
    pub transposed: bool,
}

/// Whether a block of `extent` elements at `at` in `t` is one
/// [`matmul_dram_batched`] reads where it lies: inside `t`, starting on a
/// tile and, where it does not end on one, ending at `t`'s own edge.
pub fn block_fits(t: &DramTensor, [r0, c0]: [usize; 2], [r, c]: [usize; 2]) -> bool {
    r0 + r <= t.rows
        && c0 + c <= t.cols
        && r0 % 32 == 0
        && c0 % 32 == 0
        && (r % 32 == 0 || r0 + r == t.rows)
        && (c % 32 == 0 || c0 + c == t.cols)
}

/// [`block_ref`] for an operand laid out a block per whole tile rows, each
/// block's tail rows its own zero padding: the block must start on a tile and
/// its tile rows lie inside `t`, but may end inside it.
fn padded_block_ref(
    t: &DramTensor,
    at: [usize; 2],
    extent: [usize; 2],
    what: &str,
) -> Result<TensorRef> {
    let ([r0, c0], [r, c]) = (at, extent);
    let fits = r0 % 32 == 0
        && r0 + r.div_ceil(32) * 32 <= t.grid()[0] * 32
        && block_fits(t, [0, c0], [t.rows, c]);
    if !fits {
        return Err(TensorError::Shape(format!(
            "{what}: a padded [{r}, {c}] block at [{r0}, {c0}] of a [{}, {}] tensor is not \
             whole tile rows inside it",
            t.rows, t.cols
        )));
    }
    let mut x = t.tensor_ref();
    x.first += ((r0 / 32) * t.grid()[1] + c0 / 32) as u32;
    Ok(x)
}

/// A block of `extent` elements at `at` in `t`, as a record names it: the
/// tensor's ref with its first tile moved to the block's, the row stride
/// kept. Refused unless the block starts on a tile and, where it does not end
/// on one, ends at the tensor's own edge -- a ragged edge inside the tensor
/// would read its neighbour's elements as padding.
pub(crate) fn block_ref(
    t: &DramTensor,
    at: [usize; 2],
    extent: [usize; 2],
    what: &str,
) -> Result<TensorRef> {
    let ([r0, c0], [r, c]) = (at, extent);
    if !block_fits(t, at, extent) {
        return Err(TensorError::Shape(format!(
            "{what}: a [{r}, {c}] block at [{r0}, {c0}] of a [{}, {}] tensor is not whole tiles \
             inside it",
            t.rows, t.cols
        )));
    }
    let mut x = t.tensor_ref();
    x.first += ((r0 / 32) * t.grid()[1] + c0 / 32) as u32;
    Ok(x)
}

/// `op(A_i) @ op(B_i)` for every `i` of `items` -- blocks of `a` and `b`,
/// each `[m, k] @ [k, n]` after its transposes -- as one op: the products'
/// jobs together, each product's output written from tile row `i mt` (`mt`
/// the tile rows of `m`) of one `[items.len() mt 32, n]` tensor -- the stacked
/// `[items.len() m, n]` when `m` is whole tiles; otherwise each product's last
/// tile row ends in padding rows of its own ([`Session::matmul_dram_batched`]
/// compacts them). A batched matmul of resident operands, and of views into
/// them (a head's columns of a projection), with no copy: each block is
/// gathered where it lies. Every product is [`matmul_dram`]'s, bit for bit,
/// including accumulator reloads across K blocks.
///
/// [`Session::matmul_dram_batched`]: crate::session::Session::matmul_dram_batched
#[allow(clippy::too_many_arguments)]
pub fn matmul_dram_batched(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    b: &DramTensor,
    items: &[(Block, Block)],
    [m, k, n]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    allow_mop: bool,
    pipeline: bool,
) -> Result<Work> {
    matmul_dram_batched_limited(
        alloc,
        a,
        b,
        items,
        [m, k, n],
        route,
        fidelity,
        units,
        allow_mop,
        pipeline,
        None,
        [false; 2],
        false,
        BlockStream::Off,
    )
}

/// [`matmul_dram_batched`] with a K block limit, and `padded` saying which
/// operands are laid out a block per whole tile rows, each block's tail rows
/// zero ([`Session::matmul_dram_batched`] makes them): such a block may end
/// inside the tensor, since what follows it to the tile boundary is its own
/// zero padding, not a neighbour's elements.
///
/// [`Session::matmul_dram_batched`]: crate::session::Session::matmul_dram_batched
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_dram_batched_limited(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    b: &DramTensor,
    items: &[(Block, Block)],
    [m, k, n]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    allow_mop: bool,
    pipeline: bool,
    max_k_tiles: Option<std::num::NonZeroUsize>,
    padded: [bool; 2],
    unpack_b: bool,
    block_stream: BlockStream,
) -> Result<Work> {
    // [`PROBE_SKIP_BATCHED_A`] applies to what is lowered here, and only here.
    struct Lowering;
    impl Drop for Lowering {
        fn drop(&mut self) {
            LOWERING_BATCHED.with(|b| b.set(false));
        }
    }
    LOWERING_BATCHED.with(|b| b.set(true));
    let _lowering = Lowering;
    let edge = |packed: Option<TileFormat>| packed.map_or(Elem::F32, Elem::Packed);
    a.expect("a matmul", edge(route.packed_a()))?;
    b.expect("a matmul", edge(route.packed_b()))?;
    let batch = items.len();
    if batch == 0 || m == 0 || k == 0 || n == 0 {
        return Err(TensorError::Shape(format!(
            "{batch} x [{m}, {k}] @ [{k}, {n}]: nothing to compute"
        )));
    }
    // No measurement asks a batched product's question.
    let planner = match block_stream {
        BlockStream::Measured => BlockSource::Unmeasured,
        _ => BlockSource::Planner,
    };
    let [mt, kt, nt] = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    let per_item = units.div_ceil(batch).max(1);
    let staging = if pipeline && pipelining_pays([m, k, n], route, fidelity, per_item) {
        Staging::SlotsHalf
    } else {
        Staging::Slots
    };
    let shape = matmul::plan_in([m, k, n], route, fidelity, staging)
        .ok_or_else(|| TensorError::Shape(format!("[{m}, {k}] @ [{k}, {n}] fits no chunk")))?;
    let [mc, kc, nc] = shape.tiles;
    let kc = max_k_tiles.map_or(kc, |limit| kc.min(limit.get()));
    let kc = if kc < kt {
        k_block_size(kc, route, fidelity)?
    } else {
        kc
    };
    let mut refs = Vec::with_capacity(batch);
    for (ba, bb) in items {
        let ea = if ba.transposed { [k, m] } else { [m, k] };
        let eb = if bb.transposed { [n, k] } else { [k, n] };
        let operand = |t, padded, at, extent, what| {
            if padded {
                padded_block_ref(t, at, extent, what)
            } else {
                block_ref(t, at, extent, what)
            }
        };
        refs.push((
            operand(a, padded[0], ba.at, ea, "a batched matmul's left operand")?,
            operand(b, padded[1], bb.at, eb, "a batched matmul's right operand")?,
            [ba.transposed, bb.transposed],
        ));
    }
    // Each product as 2-D blocks with `K` streamed (`docs/guide/matmul.md`), where
    // the mode asks for them and the model beats this plan's on the units each product gets:
    // attention's `P V` over a long prefix otherwise reads `P` once an output column and `V` once
    // an output row, with every partial through GDDR (one output tile a job, `Schedule::KBlocks`).
    if max_k_tiles.is_none() {
        let [bmc, bnc] = blocks([mt, nt], [mc, nc], per_item);
        let other = blocked_paths_model([mt, kt, nt], [bmc, kc, bnc], per_item);
        if let Some((shape, layout)) =
            block_stream_plan(block_stream, [mt, kt, nt], per_item, other, route, fidelity)
        {
            let rows = if batch == 1 { m } else { batch * mt * 32 };
            let c = DramTensor::alloc(alloc, rows, n)?;
            let (mut jobs, mut tiles) = (Vec::new(), Vec::new());
            for (i, (ra, rb, [ta, tb])) in refs.into_iter().enumerate() {
                let mut rc = c.tensor_ref();
                rc.first += (i * mt * nt) as u32;
                let side = |at, transposed, elem| crate::tile_op::matmul::Side {
                    at,
                    transposed,
                    elem,
                    // Whole tiles: attention's products are not the decode weights' reads.
                    live_rows: false,
                };
                let built = crate::tile_op::matmul(
                    side(ra, ta, edge(route.packed_a())),
                    side(rb, tb, edge(route.packed_b())),
                    [m, k, n],
                    route,
                    fidelity,
                    unpack_b && route.unpacks_transposed_b(),
                    None,
                    crate::tile_op::matmul::Schedule::BlockStream {
                        tiles: layout.tiles,
                        stacked: None,
                    },
                    crate::matmul::Out::Fp32,
                    crate::matmul::PackLayout::Tiles,
                )
                .and_then(|mut op| {
                    op.results[0].layout = crate::tile_op::Layout::Tiles(rc);
                    op.jobs_described(per_item, Overlap::Off, 0)
                });
                let (j, tile) = built?;
                jobs.extend(j);
                tiles.push(tile);
            }
            let mut desc = tiles.into_iter().fold(
                crate::graph::OpDesc::new("batched matmul", [a, b], [&c]),
                crate::graph::OpDesc::with_tile,
            );
            let by = match block_stream {
                BlockStream::Fixed(_) => BlockSource::Forced,
                _ => planner,
            };
            desc.products = planned_product(
                [mt, kt, nt],
                [batch, per_item],
                ("block stream", shape.tiles),
                by,
                Some(shape.us),
                route,
            );
            return Ok(Work { out: c, jobs, desc });
        }
    }
    let plan = crate::tile_op::matmul::Plan {
        tiles: [mt, kt, nt],
        m,
        block: blocks([mt, nt], [mc, nc], per_item),
        k_block: kc,
        staging,
        units,
        route,
        fidelity,
        allow_mop,
        // Whole tiles: attention's products are not the decode weights' reads
        // (`docs/guide/matmul.md`), and their padding claims stay as they were.
        thin: 0,
        resident_a: false,
        b_by_column: false,
        col_runs: None,
        unpack_b: unpack_b && route.unpacks_transposed_b(),
        packed_a: None,
        stream_k: false,
        busy: Vec::new(),
        deal: None,
        out: crate::matmul::Out::Fp32,
        pack: crate::matmul::PackLayout::Tiles,
        share: None,
    };
    let rows = if batch == 1 { m } else { batch * mt * 32 };
    let c = DramTensor::alloc(alloc, rows, n)?;
    let mut jobs = Vec::new();
    let mut desc = crate::graph::OpDesc::new("batched matmul", [a, b], [&c]);
    let block = [plan.block[0], kc, plan.block[1]];
    desc.products = planned_product(
        [mt, kt, nt],
        [batch, per_item],
        other_form([mt, kt, nt], block),
        match max_k_tiles {
            Some(_) => BlockSource::Forced,
            None => planner,
        },
        Some(blocked_paths_model([mt, kt, nt], block, per_item)),
        route,
    );
    for (i, (ra, rb, t)) in refs.into_iter().enumerate() {
        let mut rc = c.tensor_ref();
        rc.first += (i * mt * nt) as u32;
        let tile = plan.push_jobs(&mut jobs, [ra, rb, rc], t)?;
        desc = desc.with_tile(tile)
    }
    Ok(Work { out: c, jobs, desc })
}
