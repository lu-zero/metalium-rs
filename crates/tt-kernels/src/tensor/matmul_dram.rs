//! Matrix products whose operands and result live in GDDR.

use tt_isa::format::TileFormat;

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::packed_rows::{stack_height, stacks, STACKS};
use super::work::{blocks, Work};
use super::{DramTensor, Elem};
use crate::matmul::{Fidelity, SrcRoute, Staging};
use crate::tile_op::distribute::Overlap;
use block_model::{blocked_paths_model, chunk_plan, other_form, planned_product};
use block_stream::{block_question, block_stream_plan, measured_fits};
use k_blocks::packed_k_block;
use measured::{block_source, measured_choice, thin_source, BlockSource};
use probes::probing_skip_weights;
use reads::{thin_rows, BlockStream, Reads, Reuse};
use thin::{thin_measured_choice, thin_runs, thin_share, ThinChoice, ThinQuestion};

pub(super) mod batched;
pub(super) mod block_model;
pub(super) mod block_stream;
pub(super) mod choices_file;
pub(super) mod grouped;
pub(super) mod k_blocks;
pub(super) mod measured;
pub(super) mod probes;
pub(super) mod reads;
pub(super) mod routed;
pub(super) mod thin;

/// `op(A) @ op(B)`, where `op` is a transpose when asked, all in GDDR: the
/// data mover gathers each block's tiles into L1 (transposing where needed),
/// the resident roles compute it, and the mover writes the output tiles back.
/// Nothing but descriptors, programs and semaphores crosses PCIe.
///
/// Chunked by [`matmul::plan_in`]. When `K` fits, the output blocks are made
/// small enough for `units` tiles to share ([`blocks`]). Otherwise each output
/// tile is one [`Job`], continuing its FP32 accumulator across resident K
/// blocks in the original Matrix Unit traversal order.
#[allow(clippy::too_many_arguments)]
pub fn matmul_dram(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    a_transposed: bool,
    b: &DramTensor,
    b_transposed: bool,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    allow_mop: bool,
    pipeline: bool,
) -> Result<Work> {
    matmul_dram_limited(
        alloc,
        a,
        a_transposed,
        b,
        b_transposed,
        route,
        fidelity,
        units,
        allow_mop,
        pipeline,
        None,
        Reads {
            thin: true,
            resident_a: false,
            unpack_b: false,
            packed_a: None,
            stacked_a: None,
            stream_k: false,
            stream_prefetch: false,
            prefetch_units: [usize::MAX; 2],
            block_stream: BlockStream::Off,
            reuse: Reuse::Off,
            out: crate::matmul::Out::Fp32,
        },
    )
}

/// [`matmul_dram`] with `K` blocked to at most `max_k_tiles`, reading `A` as `reads` says.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_dram_limited(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    a_transposed: bool,
    b: &DramTensor,
    b_transposed: bool,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    allow_mop: bool,
    pipeline: bool,
    max_k_tiles: Option<std::num::NonZeroUsize>,
    reads: Reads<'_>,
) -> Result<Work> {
    matmul_dram_prefetching(
        alloc,
        a,
        a_transposed,
        b,
        b_transposed,
        route,
        fidelity,
        units,
        allow_mop,
        pipeline,
        max_k_tiles,
        reads,
        &[],
        units,
        &[],
        &[],
        None,
    )
    .map(|(work, ..)| work)
}

/// What a list that reads a product's `B` ahead of it is called: the session puts it in a unit's
/// trace stream ahead of the wait that orders the unit after the ops before the product
/// (`tile_op::matmul::Plan::push_prefetched_jobs`).
pub const PREFETCH: &str = "weight prefetch";

/// What a list that reads a product's `B` ahead on a unit that runs the ops before the product
/// is called (`docs/guide/matmul.md`): its `GATHER` carries
/// [`record::GATHER_PREFETCH`], so the ops' own drains leave its reads in flight, and the job's
/// gather list ends with the `WAIT` that drains them. The capture moves it back in the unit's
/// stream to just after the last weight-streaming product, or towards the last one the unit took
/// part in (`Session::set_prefetch_anchor`); the capture's own run, and any run that is not
/// captured, read it where the job is.
pub const BUSY_PREFETCH: &str = "busy weight prefetch";

/// [`matmul_dram_limited`], with `prefetch` (units at or past `units`, below `spread`) each
/// taking one job of the product whose `B` its own list reads ahead ([`PREFETCH`],
/// `tile_op::matmul::Plan::push_prefetched_jobs`) -- where the product is one row with a packed `A` and
/// its `K` whole or streamed (a prefetching unit's one job is in the first half when pipelined). Returns the work, `Some(spread)` when its jobs are dealt over
/// `spread` units (job `j` to unit `j % spread`), else `None` (over `units`, `prefetch` unused).
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_dram_prefetching(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    a_transposed: bool,
    b: &DramTensor,
    b_transposed: bool,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    allow_mop: bool,
    pipeline: bool,
    max_k_tiles: Option<std::num::NonZeroUsize>,
    reads: Reads<'_>,
    prefetch: &[usize],
    spread: usize,
    busy: &[Option<u64>],
    tiles: &[(u8, u8)],
    deal: Option<&[u32]>,
) -> Result<(Work, Option<usize>)> {
    matmul_dram_prefetching_into(
        alloc,
        a,
        a_transposed,
        b,
        b_transposed,
        route,
        fidelity,
        units,
        allow_mop,
        pipeline,
        max_k_tiles,
        reads,
        prefetch,
        spread,
        busy,
        tiles,
        deal,
        None,
    )
}

/// [`matmul_dram_prefetching`] with its result written into `into` where given (a tensor the
/// caller holds, or a column view of one, [`DramTensor::cols_view`]): `[m, n]` of the result's
/// element. The work's `out` then names `into`'s slots and owns none of them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_dram_prefetching_into(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    a_transposed: bool,
    b: &DramTensor,
    b_transposed: bool,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    allow_mop: bool,
    pipeline: bool,
    max_k_tiles: Option<std::num::NonZeroUsize>,
    reads: Reads,
    prefetch: &[usize],
    spread: usize,
    busy: &[Option<u64>],
    tiles: &[(u8, u8)],
    deal: Option<&[u32]>,
    into: Option<&DramTensor>,
) -> Result<(Work, Option<usize>)> {
    let edge = |packed: Option<TileFormat>| packed.map_or(Elem::F32, Elem::Packed);
    a.expect("a matmul", edge(route.packed_a()))?;
    b.expect("a matmul", edge(route.packed_b()))?;
    // A transposed packed `B` only where the kernel's unpacker transposes it (BF16): the mover
    // transposes FP32 datums alone.
    if route.packed_b().is_some()
        && b_transposed
        && !(reads.unpack_b && route.unpacks_transposed_b())
    {
        return Err(TensorError::Shape(
            "a packed `B` is read untransposed, but a BF16 one the unpacker transposes: store \
             its transpose"
                .into(),
        ));
    }
    // A packed `A` is read untransposed and as whole tiles, or -- BF16 only -- as its last tile
    // row's live rows or as a packed row ([`pack_row`]).
    let packed_row_ok = route.packed_a() == Some(TileFormat::BF16);
    if route.packed_a().is_some()
        && (a_transposed || ((reads.thin || reads.packed_a.is_some()) && !packed_row_ok))
    {
        return Err(TensorError::Shape(format!(
            "a packed `A` ({:?}) is read untransposed and as whole tiles{}",
            route.packed_a(),
            if packed_row_ok {
                ""
            } else {
                ", or as its live rows or a packed row in BF16 only"
            }
        )));
    }
    let (m, ka) = if a_transposed {
        (a.cols, a.rows)
    } else {
        (a.rows, a.cols)
    };
    let (kb, n) = if b_transposed {
        (b.cols, b.rows)
    } else {
        (b.rows, b.cols)
    };
    if ka != kb {
        return Err(TensorError::Shape(format!(
            "[{m}, {ka}] @ [{kb}, {n}]: inner dimensions differ"
        )));
    }
    let k = ka;
    if let Some(t) = into {
        let elem = crate::tile_op::matmul::result_elem(reads.out);
        if [t.rows, t.cols] != [m, n] || t.elem != elem {
            return Err(TensorError::Shape(format!(
                "a [{m}, {n}] {elem:?} product into a [{}, {}] {:?} tensor",
                t.rows, t.cols, t.elem
            )));
        }
    }
    let [mt, kt, nt] = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    let (staging, floor, [mc, kc, nc]) =
        chunk_plan([m, k, n], route, fidelity, units, pipeline, max_k_tiles)?;
    // A packed `A` takes a few slots, not `K`'s: its K blocks are as few as fit.
    let kc = match reads.packed_a {
        Some(_) if kc < kt => packed_k_block(kt, max_k_tiles, route, fidelity)?,
        _ => kc,
    };
    // Several tile rows: 2-D blocks with `K` streamed, where the mode asks for them and the
    // modelled time beats this plan's.
    let mut by = match max_k_tiles {
        Some(_) => BlockSource::Forced,
        None => BlockSource::Planner,
    };
    if reads.packed_a.is_none() && max_k_tiles.is_none() {
        let question = block_question(
            [mt, kt, nt],
            [mc, kc, nc],
            [a_transposed, b_transposed],
            units,
            route,
            fidelity,
        );
        // A one-tile-row product measured to stream `K` in blocks (review D1), `A` unshared.
        let thin = match reads.block_stream {
            BlockStream::Measured => ThinQuestion::of(
                [m, k, n],
                [a_transposed, b_transposed],
                route,
                fidelity,
                units,
            ),
            _ => None,
        };
        let thin_choice = thin.and_then(|q| thin_measured_choice(&q));
        let thin_block = thin_choice.flatten().and_then(|c| match c {
            ThinChoice::Block(block) => Some((block, Reuse::Off)),
            ThinChoice::PulledBlock(block, holders) => Some((
                block,
                Reuse::Pull {
                    holders,
                    b_holders: None,
                },
            )),
            ThinChoice::Pull(_) => None,
        });
        // A measured product runs its winner where it fits; one not measured yet, `Auto`'s.
        let (mode, reuse) = match (thin_block, reads.block_stream, measured_choice(&question)) {
            (Some((block, reuse)), _, _) => (BlockStream::Fixed(block), reuse),
            (None, BlockStream::Measured, Some(Some(c))) if measured_fits(&question, c.block) => {
                (BlockStream::Fixed(c.block), c.reuse)
            }
            (None, BlockStream::Measured, Some(None)) => (BlockStream::Off, reads.reuse),
            (None, mode, _) => (mode, reads.reuse),
        };
        by = match (reads.block_stream, thin.filter(|_| thin_choice.is_some())) {
            (BlockStream::Fixed(_), _) => BlockSource::Forced,
            (BlockStream::Off | BlockStream::Auto, _) => BlockSource::Planner,
            (BlockStream::Measured, Some(q)) => thin_source(&q),
            // A measured block that does not fit here leaves the mode as asked.
            (BlockStream::Measured, None) if mode == BlockStream::Measured => {
                BlockSource::Unmeasured
            }
            (BlockStream::Measured, None) => block_source(&question),
        };
        if let Some((shape, layout)) = block_stream_plan(
            mode,
            [mt, kt, nt],
            units,
            question.other_us(),
            route,
            fidelity,
        ) {
            let side = |t: &DramTensor, transposed| crate::tile_op::matmul::Side {
                at: t.tensor_ref(),
                transposed,
                elem: t.elem,
                live_rows: reads.thin,
            };
            // `A`'s stack, where the blocks take whole tiles of it (`Session::stack_for`).
            let stack = reads
                .stacked_a
                .zip(stack_height(m))
                .filter(|_| matches!(reuse, Reuse::Off | Reuse::Auto) && stacks(layout.tiles[1]));
            let mut op = crate::tile_op::matmul(
                side(a, a_transposed),
                side(b, b_transposed),
                [m, k, n],
                route,
                fidelity,
                reads.unpack_b && route.unpacks_transposed_b(),
                None,
                crate::tile_op::matmul::Schedule::BlockStream {
                    tiles: layout.tiles,
                    stacked: stack.map(|(s, rows)| (s.tensor_ref(), rows)),
                },
                reads.out,
                crate::matmul::PackLayout::Tiles,
            )?;
            op.share = crate::tile_op::reuse::share(reuse, tiles);
            if let (1, Some(share)) = (mt, &mut op.share) {
                // As a whole-`K` one-row product's ([`thin_share`]).
                share.early = share.b_holders.is_none() && share.multicast.is_none();
            }
            // `B` read ahead under the ops since the last weights (`tile_op::lower`).
            if op.share.as_ref().is_none_or(|s| s.early) {
                op.ahead = busy.to_vec();
            }
            STACKS.fetch_add(
                u64::from(stack.is_some()),
                std::sync::atomic::Ordering::Relaxed,
            );
            op.reads = vec![
                crate::graph::Declared::of_tensor(stack.map_or(a, |(s, _)| s)),
                crate::graph::Declared::of_tensor(b),
            ];
            let mut work = op.build_into(alloc, units, Overlap::Off, into)?;
            work.desc.name = "matmul";
            work.desc.products = planned_product(
                [mt, kt, nt],
                [1, units],
                ("block stream", shape.tiles),
                by,
                Some(shape.us),
                route,
            );
            return Ok((work, None));
        }
    }
    // The plan's block is what runs, so the arena must keep it (`matmul::plan_floor`) -- except
    // where a packed `A`'s `K` is blocked: its blocks are `packed_k_block`'s, noted where they are
    // placed (`tile_op::allocate`), and its jobs a column each, whatever the plan's width; and a smaller arena keeps `K`
    // blocked (`docs/guide/l1-residency.md`: `down` at 8192, 8960 and 14,336 laid
    // out and timed alike past the plan's floor).
    if !(reads.packed_a.is_some() && kc < kt) {
        crate::l1::note_planned(crate::l1::Planned {
            top: 0,
            need: floor,
        });
    }
    let col_runs = thin_runs([mt, kt, nt], [kc, nc], staging, units);
    let share = match reads.packed_a {
        Some(_) => None,
        None => thin_share(
            ThinQuestion::of(
                [m, k, n],
                [a_transposed, b_transposed],
                route,
                fidelity,
                units,
            ),
            reads.reuse,
            tiles,
        ),
    };
    let [mc, nc] = blocks([mt, nt], [mc, nc], units);
    if reads.packed_a.is_some() && (m != 1 || a_transposed) {
        return Err(TensorError::Shape(format!(
            "a packed `A` is one row read as it is, not [{m}, {k}] transposed {a_transposed}"
        )));
    }
    let (ra, rb) = (a.tensor_ref(), b.tensor_ref());
    let c = match into {
        Some(t) => t.alias(),
        None => {
            DramTensor::alloc_elem(alloc, m, n, crate::tile_op::matmul::result_elem(reads.out))?
        }
    };
    let rc = c.tensor_ref();
    let mut jobs = Vec::new();
    let plan = crate::tile_op::matmul::Plan {
        tiles: [mt, kt, nt],
        m,
        block: [mc, nc],
        k_block: kc,
        staging,
        units,
        route,
        fidelity,
        allow_mop,
        thin: if reads.thin {
            thin_rows(m, a_transposed)
        } else {
            0
        },
        resident_a: reads.resident_a && staging == Staging::Slots,
        b_by_column: false,
        col_runs,
        unpack_b: reads.unpack_b && route.unpacks_transposed_b(),
        packed_a: reads.packed_a.map(DramTensor::tensor_ref),
        // Only where `K` would be blocked: a whole `K` is one batch a column, and each chunk
        // batch's own reload, pack and retire (~3 us a chunk, profile `1792358552`) cost a unit
        // of several columns more than the compute they hide.
        stream_k: reads.stream_k
            && reads.packed_a.is_some()
            && mt == 1
            && staging == Staging::Slots
            && kc < kt,
        busy: busy.to_vec(),
        deal: deal.map(<[u32]>::to_vec),
        out: reads.out,
        pack: crate::matmul::PackLayout::Tiles,
        share,
    };
    let prefetch = &prefetch[..prefetch
        .len()
        .min(reads.prefetch_units[usize::from(plan.stream_k)])];
    let prefetching = !prefetch.is_empty()
        && plan.packed_a.is_some()
        && mt == 1
        && if plan.stream_k {
            reads.stream_prefetch
        } else {
            kc >= kt
        }
        && prefetch.iter().all(|&u| (units..spread).contains(&u));
    let pushed = if prefetching {
        plan.push_prefetched_jobs(
            &mut jobs,
            [ra, rb, rc],
            [a_transposed, b_transposed],
            prefetch,
            spread,
        )
    } else {
        plan.push_jobs(&mut jobs, [ra, rb, rc], [a_transposed, b_transposed])
            .map(|tile| vec![tile])
    };
    let tiles = pushed?;
    // A packed `A` is read from its packed row, and `A` itself not at all
    // (`record::GATHER_A_RESIDENT`).
    let a_read = reads.packed_a.unwrap_or(a);
    // Under `PROBE_SKIP_WEIGHTS` a product with a packed `A` gathers nothing: it reads no `B`.
    let b_read = (reads.packed_a.is_none() || !probing_skip_weights()).then_some(b);
    let mut desc = tiles.into_iter().fold(
        crate::graph::OpDesc::new("matmul", std::iter::once(a_read).chain(b_read), [&c]),
        crate::graph::OpDesc::with_tile,
    );
    // The block that was forced fits no block stream: what runs is the planner's.
    if by == BlockSource::Forced && max_k_tiles.is_none() {
        by = BlockSource::Planner;
    }
    // A packed row's plan is its own, which no model was asked about.
    let model = reads.packed_a.is_none() && max_k_tiles.is_none();
    desc.products = planned_product(
        [mt, kt, nt],
        [1, units],
        other_form([mt, kt, nt], [mc, kc, nc]),
        by,
        model.then(|| blocked_paths_model([mt, kt, nt], [mc, kc, nc], units)),
        route,
    );
    Ok((Work { out: c, jobs, desc }, prefetching.then_some(spread)))
}
