//! Copies of whole tensors and of blocks.

use tt_isa::dm::{record, TILE_SLOT};

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::matmul_dram::batched::block_ref;
use super::work::{arena_group, runs, staging, Job, Step, TransferBatch, Work, TRANSFER_SIDE_MAX};
use super::DramTensor;

/// `t`, bit for bit, into a tensor of its own: every tile read whole into L1
/// and its datums written out (`record::READ_RUN`, `record::WRITE_RUN`). Data
/// movement only, so any element type, denormals and NaN payloads included.
/// What a view needs before it can be refilled without touching its parent.
/// Its padding is the source tiles' -- the parent's data, for a view -- so
/// undefined unless `t`'s is zero.
pub fn copy(alloc: &mut DramAlloc, t: &DramTensor, units: usize) -> Result<Work> {
    let group = arena_group(128);
    let stage = staging("copy slots", group)?;
    let out = DramTensor::alloc_elem(alloc, t.rows, t.cols, t.elem)?;
    let [rt, ct] = t.grid();
    let (rs, ro) = (t.tensor_ref(), out.tensor_ref());
    let jobs = runs(rt * ct, units, group)
        .into_iter()
        .map(|run| {
            let (first, count) = (run.start as u32, run.len() as u32);
            // B reads the run into the slots; NC writes them out once the reads
            // have landed (the batch's credit).
            vec![Step::Transfer {
                what: "copy list",
                depth: 1,
                batches: vec![TransferBatch {
                    read: vec![
                        [
                            record::READ_RUN,
                            first,
                            count,
                            stage as u32,
                            0,
                            ct as u32,
                            0,
                            0,
                        ],
                        rs.encode()[0],
                        rs.encode()[1],
                    ],
                    write: vec![
                        [record::WRITE_RUN, first, count, stage as u32, 0, 0, 0, 0],
                        ro.encode()[0],
                        ro.encode()[1],
                    ],
                }],
            }]
        })
        .collect();
    let desc = crate::graph::OpDesc::new("copy", [t], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Copy `src`, bit for bit, into an existing allocated tensor `dst`.
/// Both tensors must have matching dimensions and element type.
pub fn copy_into(src: &DramTensor, dst: &DramTensor, units: usize) -> Result<Work> {
    let (jobs, desc) = copy_all_into(&[(src, dst)], units)?;
    Ok(Work {
        out: dst.clone(),
        jobs,
        desc,
    })
}

/// Most pieces of tensors one batch of [`copy_all_into`] moves: three entries each on either side.
const COPY_PIECES: usize = TRANSFER_SIDE_MAX / 3;

/// Copy each `src`, bit for bit, into the existing tensor `dst` beside it, as one op: the tiles of all
/// pairs, one after another, dealt evenly over the units. The host writes a list a unit, where a copy a
/// pair would write one a unit for each pair. Each pair matches in dimensions and element type, and no
/// `dst` is another tensor of the call.
pub fn copy_all_into(
    pairs: &[(&DramTensor, &DramTensor)],
    units: usize,
) -> Result<(Vec<Job>, crate::graph::OpDesc)> {
    for (i, (src, dst)) in pairs.iter().enumerate() {
        if (src.rows, src.cols, src.elem) != (dst.rows, dst.cols, dst.elem) {
            return Err(TensorError::Shape(format!(
                "copy_into mismatched shapes/elem: src [{}, {}] {:?}, dst [{}, {}] {:?}",
                src.rows, src.cols, src.elem, dst.rows, dst.cols, dst.elem
            )));
        }
        let taken = |t: &DramTensor| t.placement.same_allocation(&dst.placement);
        let others = pairs.iter().enumerate().filter(|&(j, _)| j != i);
        if others.into_iter().any(|(_, (s, d))| taken(s) || taken(d)) {
            return Err(TensorError::Shape(format!(
                "copy_into: destination {i} of {} is another tensor of the same op",
                pairs.len()
            )));
        }
    }
    let group = arena_group(128);
    let stage = staging("copy slots", group)?;
    let tiles = pairs.iter().map(|(src, _)| src.grid().iter().product());
    let total: usize = tiles.clone().sum();
    // Where each pair's tiles begin among all of them.
    let starts: Vec<usize> = tiles
        .scan(0, |at, n: usize| Some(std::mem::replace(at, *at + n)))
        .collect();
    let batch = |pieces: &[(usize, std::ops::Range<usize>)], first: usize| {
        let (mut read, mut write) = (Vec::new(), Vec::new());
        for (pair, at) in pieces {
            let (src, dst) = pairs[*pair];
            let (tile, count) = ((at.start - starts[*pair]) as u32, at.len() as u32);
            let slot = (stage + (at.start - first) as u64 * TILE_SLOT) as u32;
            let cols = src.grid()[1] as u32;
            let (rs, ro) = (src.tensor_ref().encode(), dst.tensor_ref().encode());
            read.extend([
                [record::READ_RUN, tile, count, slot, 0, cols, 0, 0],
                rs[0],
                rs[1],
            ]);
            write.extend([
                [record::WRITE_RUN, tile, count, slot, 0, 0, 0, 0],
                ro[0],
                ro[1],
            ]);
        }
        TransferBatch { read, write }
    };
    let jobs = runs(total, units, group)
        .into_iter()
        .map(|run| {
            // The run's piece of each tensor it reaches into.
            let from = starts.partition_point(|&s| s <= run.start) - 1;
            let pieces: Vec<_> = (from..pairs.len())
                .take_while(|&p| starts[p] < run.end)
                .map(|p| {
                    let end = starts.get(p + 1).copied().unwrap_or(total);
                    (p, run.start.max(starts[p])..run.end.min(end))
                })
                .filter(|(_, at)| !at.is_empty())
                .collect();
            let batches = pieces.chunks(COPY_PIECES);
            vec![Step::Transfer {
                what: "copy_into list",
                depth: 1,
                batches: batches.map(|b| batch(b, run.start)).collect(),
            }]
        })
        .collect();
    // Each `dst` is written, never read: every tile of it whole.
    let desc = crate::graph::OpDesc::new(
        "copy_into",
        pairs.iter().map(|p| p.0),
        pairs.iter().map(|p| p.1),
    );
    Ok((jobs, desc))
}

/// One block a [`copy_blocks`] moves: `extent` elements of the output at
/// `to`, from the source's block at `from` -- of the same extent, or with
/// `transposed`, of the transposed extent, read as its transpose. Both
/// tile-aligned.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BlockMove {
    pub from: [usize; 2],
    pub to: [usize; 2],
    pub extent: [usize; 2],
    pub transposed: bool,
}

/// A new `dims` tensor of `t`'s type, assembled from blocks of `t`, bit for
/// bit: a reshape or permute that moves whole tiles -- a head's columns into
/// its own rows, and back, or a transpose of whole tiles -- as one copy. Each
/// block is read where it lies ([`record::READ_RUN`] over the block's grid,
/// transposing each tile if asked) and written where it goes
/// ([`record::WRITE_RUN`] over the same grid, on the output's ref moved to
/// the block). Refused unless every block is whole tiles inside both tensors
/// (a ragged edge only at a tensor's own edge) and the blocks cover the
/// output exactly once.
pub fn copy_blocks(
    alloc: &mut DramAlloc,
    t: &DramTensor,
    moves: &[BlockMove],
    dims: [usize; 2],
    units: usize,
) -> Result<Work> {
    copy_blocks_with(alloc, t, moves, dims, units, None, false)
}

/// [`copy_blocks`] into `into` where given (a tensor the caller holds or a column view of one, of
/// `dims` and `t`'s type), and with `partial`, blocks that need not cover the output: the tiles
/// no block names are left as they are (unwritten in a new tensor). Tensor parallelism's copy of
/// each card's blocks of a tensor whose cards hold different parts of it
/// (`docs/guide/multi-card.md`). No tile is written twice either way.
pub fn copy_blocks_with(
    alloc: &mut DramAlloc,
    t: &DramTensor,
    moves: &[BlockMove],
    [rows, cols]: [usize; 2],
    units: usize,
    into: Option<&DramTensor>,
    partial: bool,
) -> Result<Work> {
    let group = arena_group(128);
    let out = match into {
        Some(x) => {
            if [x.rows, x.cols] != [rows, cols] || x.elem != t.elem {
                return Err(TensorError::Shape(format!(
                    "a block copy's [{rows}, {cols}] {:?} result into a [{}, {}] {:?} tensor",
                    t.elem, x.rows, x.cols, x.elem
                )));
            }
            x.alias()
        }
        None => DramTensor::alloc_elem(alloc, rows, cols, t.elem)?,
    };
    let refs = {
        let [ort, oct] = out.grid();
        let mut covered = vec![false; ort * oct];
        let mut refs = Vec::with_capacity(moves.len());
        for m in moves {
            let src_extent = if m.transposed {
                [m.extent[1], m.extent[0]]
            } else {
                m.extent
            };
            let rs = block_ref(t, m.from, src_extent, "a block copy's source")?;
            let ro = block_ref(&out, m.to, m.extent, "a block copy's destination")?;
            let [r0, c0] = [m.to[0] / 32, m.to[1] / 32];
            for i in r0..r0 + m.extent[0].div_ceil(32) {
                for j in c0..c0 + m.extent[1].div_ceil(32) {
                    if std::mem::replace(&mut covered[i * oct + j], true) {
                        return Err(TensorError::Shape(format!(
                            "a block copy writes output tile ({i}, {j}) twice"
                        )));
                    }
                }
            }
            refs.push((rs, ro, m.extent, m.transposed));
        }
        if let Some(n) = covered.iter().position(|c| !c).filter(|_| !partial) {
            return Err(TensorError::Shape(format!(
                "a block copy leaves output tile ({}, {}) unwritten",
                n / oct,
                n % oct
            )));
        }
        refs
    };
    let stage = staging("copy slots", group)?;
    let per = units.div_ceil(moves.len().max(1)).max(1);
    let mut jobs = Vec::new();
    for (rs, ro, [r, c], transposed) in refs {
        let ct = c.div_ceil(32);
        let flags = if transposed { 8 } else { 0 };
        for run in runs(r.div_ceil(32) * ct, per, group) {
            let (first, count) = (run.start as u32, run.len() as u32);
            jobs.push(vec![Step::Transfer {
                what: "block copy list",
                depth: 1,
                batches: vec![TransferBatch {
                    read: vec![
                        [
                            record::READ_RUN,
                            first,
                            count,
                            stage as u32,
                            flags,
                            ct as u32,
                            0,
                            0,
                        ],
                        rs.encode()[0],
                        rs.encode()[1],
                    ],
                    write: vec![
                        [
                            record::WRITE_RUN,
                            first,
                            count,
                            stage as u32,
                            0,
                            ct as u32,
                            0,
                            0,
                        ],
                        ro.encode()[0],
                        ro.encode()[1],
                    ],
                }],
            }]);
        }
    }
    let desc = crate::graph::OpDesc::new("copy_blocks", [t], [&out]);
    Ok(Work { out, jobs, desc })
}
