//! The `K` tiles a product takes at a time: block sizes and stream chunks.

use crate::matmul::{self, Fidelity, SrcRoute};
use crate::tensor::error::{Result, TensorError};

/// `A` slots a K block of `count` tiles takes with `A` packed: the packed tiles its `K` range
/// may span.
pub(crate) fn packed_a_slots(count: usize) -> usize {
    count.div_ceil(32) + 1
}

/// The K block of a product with a packed `A` ([`Reads::packed_a`]): `kt` cut into the fewest
/// blocks of equal size (at most `limit`) whose layout ([`matmul::k_block_layout_with`]) and
/// programs fit. `down` (`K` = 8192) takes two of 128 where a thin `A`'s 64 slots a block left
/// four of 64: half the blocks' compute between reads, and half the partials through GDDR.
pub(in crate::tensor) fn packed_k_block(
    kt: usize,
    limit: Option<std::num::NonZeroUsize>,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Result<usize> {
    let limit = limit.map_or(kt, |l| l.get());
    for blocks in 2..=kt {
        let kc = kt.div_ceil(blocks);
        if kc > limit {
            continue;
        }
        // A measurement: the block chosen is noted where it is placed (`tile_op::allocate`).
        let Ok((layout, reload)) = crate::l1::unnoted(|| {
            matmul::k_block_layout_with(kc, packed_a_slots(kc), route.packed_row_slots())
        }) else {
            continue;
        };
        let layout = matmul::Layout {
            outputs: matmul::packed_a_pairs(
                &layout.outputs,
                layout.a_at,
                0,
                route.packed_row_bytes(),
            ),
            ..layout
        };
        let fits = [None, Some(reload)].into_iter().all(|r| {
            matmul::k_block_kernel(
                &layout,
                r,
                route,
                fidelity,
                false,
                matmul::LiveRows::All,
                matmul::Out::Fp32,
            )
            .iter()
            .all(|p| {
                p.len() <= tt_isa::mailbox::PROGRAM_MAX as usize
                    && p.len() * 4 <= tt_isa::l1::PROGRAM_CACHE.len() as usize / 2
            })
        });
        if fits {
            return Ok(kc);
        }
    }
    Err(TensorError::Shape(
        "no K-block matmul of a packed A fits".into(),
    ))
}

/// Fewest chunks a streamed column's `K` is cut into (`tile_op::matmul::Schedule::Stream`): the
/// mover reads one while the kernel computes the one before, so the last's compute is what is
/// left after the reads.
pub(in crate::tensor) const MIN_STREAM_CHUNKS: usize = 4;

/// The chunk size of a `kt`-tile `K` streamed with a packed `A` (`tile_op::matmul::Schedule::Stream`),
/// and its layout: an even number of chunks (a column's first in half 0, so a unit's columns
/// alternate halves throughout), at least [`MIN_STREAM_CHUNKS`], each at most `limit` tiles (the
/// K block the product would otherwise take), the fewest whose layout and programs fit.
pub(crate) fn stream_chunks(
    kt: usize,
    limit: usize,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Result<(usize, matmul::StreamLayout)> {
    for chunks in (MIN_STREAM_CHUNKS..=kt.max(MIN_STREAM_CHUNKS)).step_by(2) {
        let kq = kt.div_ceil(chunks);
        if kt.div_ceil(kq) % 2 != 0 || kq > limit {
            continue;
        }
        if let Some(layout) = stream_chunk_fits(kt, kq, route, fidelity) {
            return Ok((kq, layout));
        }
    }
    Err(TensorError::Shape(format!(
        "no K-streamed matmul of {kt} K tiles fits"
    )))
}

/// The layout of a `kt`-tile `K` streamed in chunks of `kq` with a packed `A`
/// ([`stream_chunks`]' test of one chunk size), if it and its programs fit.
pub(super) fn stream_chunk_fits(
    kt: usize,
    kq: usize,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Option<matmul::StreamLayout> {
    let a_slots = packed_a_slots(kt);
    // A measurement: the chunks chosen are noted where they are placed (`tile_op::allocate`).
    let layout =
        crate::l1::unnoted(|| matmul::k_stream_layout(kq, a_slots, route.b_slot())).ok()?;
    let fits = (0..2).all(|c| {
        let (l, r) = layout.chunk(c, c * kq, kq, route.packed_row_bytes());
        matmul::k_block_kernel(
            &l,
            r,
            route,
            fidelity,
            false,
            matmul::LiveRows::All,
            matmul::Out::Fp32,
        )
        .iter()
        .all(|p| {
            p.len() <= tt_isa::mailbox::PROGRAM_MAX as usize
                && p.len() * 4 <= tt_isa::l1::PROGRAM_CACHE.len() as usize / 2
        })
    });
    fits.then_some(layout)
}

/// Size both first and continuation programs against the resident-cache limit.
pub(crate) fn k_block_size(mut kc: usize, route: SrcRoute, fidelity: Fidelity) -> Result<usize> {
    loop {
        if let Ok((layout, reload)) = crate::l1::unnoted(|| matmul::k_block_layout(kc)) {
            let fits = [None, Some(reload)].into_iter().all(|r| {
                matmul::k_block_kernel(
                    &layout,
                    r,
                    route,
                    fidelity,
                    false,
                    matmul::LiveRows::All,
                    matmul::Out::Fp32,
                )
                .iter()
                .all(|p| {
                    p.len() <= tt_isa::mailbox::PROGRAM_MAX as usize
                        && p.len() * 4 <= tt_isa::l1::PROGRAM_CACHE.len() as usize / 2
                })
            });
            if fits {
                return Ok(kc);
            }
        }
        if kc == 1 {
            return Err(TensorError::Shape("no resident K-block matmul fits".into()));
        }
        kc = kc.div_ceil(2);
    }
}
