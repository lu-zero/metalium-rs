//! Tensors of constants written from descriptor immediates.

use tt_isa::dm::{TILE_DATA, TILE_SLOT};

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::padding::Pad;
use super::work::{Step, TransferBatch, Work, TRANSFER_SIDE_MAX};
use super::{DramTensor, Elem};

/// Materialize shape/index constants from descriptor immediates. This is
/// deliberately separate from tensor upload: traces replay the same metadata
/// without a host data write, and movers only fill/copy raw words.
pub(crate) fn metadata(
    alloc: &mut DramAlloc,
    bits: &[u32],
    dims: [usize; 2],
    elem: Elem,
) -> Result<Work> {
    use tt_isa::dm::{fill, op};
    let [rows, cols] = dims;
    if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(bits.len()) {
        return Err(TensorError::Shape("invalid metadata dimensions".into()));
    }
    let mut req = crate::l1::Requirements::new(1);
    let dst = req.scratch("metadata destination", TILE_SLOT, 64, 0..1);
    let constant = req.scratch("metadata immediate", TILE_SLOT, 64, 0..1);
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (dst, constant) = (plan.addr(dst), plan.addr(constant));
    let out = DramTensor::alloc_elem(alloc, rows, cols, elem)?;
    let mut jobs = Vec::new();
    let mut rereads = false;
    let ct = cols.div_ceil(32);
    for tile in 0..out.placement.tiles() {
        let mut positions = Vec::new();
        for r in 0..32.min(rows - tile / ct * 32) {
            for c in 0..32.min(cols - tile % ct * 32) {
                positions.push((
                    bits[(tile / ct * 32 + r) * cols + tile % ct * 32 + c],
                    tt_isa::dm::face_index(r, c),
                ));
            }
        }
        positions.sort_unstable();
        let mut batches = Vec::new();
        let range = out.tile(tile / ct, tile % ct);
        let mut next = 0;
        while next < positions.len() {
            let mut read = Vec::new();
            if batches.is_empty() {
                read.extend([
                    [op::FILL, 0, fill::param(1, 1), constant as u32, 0, 0, 0, 0],
                    [
                        op::COPY_WORDS,
                        (constant + TILE_DATA + 4) as u32,
                        (dst + TILE_DATA) as u32,
                        1024,
                        0,
                        4,
                        0,
                        0,
                    ],
                ]);
            } else {
                read.push([
                    op::READ,
                    range.channel().index() as u32,
                    0,
                    range.offset() as u32,
                    dst as u32,
                    TILE_SLOT as u32,
                    0,
                    0,
                ]);
            }
            let mut prior = None;
            let mut taken = 0;
            // Up to 200 words a batch, fewer when each needs its own fill: a word costs two
            // entries unless it repeats the one before, and a side must fit a packet
            // ([`TRANSFER_SIDE_MAX`]); the word count alone cannot bound it.
            while taken < 200 && next + taken < positions.len() {
                let (value, index) = positions[next + taken];
                let fresh = prior != Some(value);
                if read.len() + 1 + usize::from(fresh) > TRANSFER_SIDE_MAX {
                    break;
                }
                if fresh {
                    read.push([
                        op::FILL,
                        value,
                        fill::param(1, 1),
                        constant as u32,
                        0,
                        0,
                        0,
                        0,
                    ]);
                    prior = Some(value);
                }
                read.push([
                    op::COPY_WORDS,
                    (constant + TILE_DATA + 4) as u32,
                    (dst + TILE_DATA + index as u64 * 4) as u32,
                    1,
                    0,
                    4,
                    0,
                    0,
                ]);
                taken += 1;
            }
            next += taken;
            batches.push(TransferBatch {
                read,
                write: vec![[
                    op::WRITE,
                    range.channel().index() as u32,
                    0,
                    (range.offset() + TILE_DATA) as u32,
                    (dst + TILE_DATA) as u32,
                    4096,
                    0,
                    0,
                ]],
            });
        }
        rereads |= batches.len() > 1;
        jobs.push(vec![Step::Transfer {
            what: "resident metadata",
            depth: 1,
            batches,
        }]);
    }
    out.set_pad(Pad::Zero);
    let desc = match rereads {
        // A tile of more than one batch reads back what the batch before wrote.
        true => crate::graph::OpDesc::new("metadata", [&out], [&out]),
        false => crate::graph::OpDesc::new("metadata", [], [&out]),
    };
    Ok(Work { out, jobs, desc })
}
