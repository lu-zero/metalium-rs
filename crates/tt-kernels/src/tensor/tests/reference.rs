//! The list builders as they were before op records (9.7a), kept as the
//! specification `tt_isa::dm::record::expand` is held to: every record
//! must expand to exactly the entries these built, with an `op::WAIT`
//! wherever one of their lists ended inside a job.

use tt_isa::dm;
use tt_isa::dm::{TILE_DATA, TILE_SLOT};

use crate::matmul::{self, Fidelity, SrcRoute, Staging};
use crate::tensor::alloc::DramAlloc;
use crate::tensor::error::{Result, TensorError};
use crate::tensor::work::{blocks, Step, Work};
use crate::tensor::DramTensor;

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
) -> Result<Work> {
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
    let (in_fmt, out_fmt) = route.formats();
    let shape = matmul::plan_in([m, k, n], route, fidelity, Staging::Slots)
        .ok_or_else(|| TensorError::Shape(format!("[{m}, {k}] @ [{k}, {n}] fits no chunk")))?;
    let [mc, kc, nc] = shape.tiles;
    let [mt, kt, nt] = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    if kc < kt {
        return Err(TensorError::Shape(format!(
            "[{m}, {k}] @ [{k}, {n}] would split K; not on this path"
        )));
    }
    let [mc, nc] = blocks([mt, nt], [mc, nc], units);
    // Tile (i, j) of op(X), as a list entry into L1 slot `to`.
    let fetch = |x: &DramTensor, transposed: bool, i: usize, j: usize, to: u64| -> [u32; 8] {
        let (slot, op) = if transposed {
            (x.tile(j, i), dm::op::READ_TRANSPOSED)
        } else {
            (x.tile(i, j), dm::op::READ)
        };
        let ch = slot.channel();
        [
            op,
            ch.index() as u32,
            (i + j) as u32 % tt_isa::dram::PORTS as u32,
            slot.offset() as u32,
            to as u32,
            TILE_SLOT as u32,
            0,
            0,
        ]
    };
    let c = DramTensor::alloc(alloc, m, n)?;
    let mut jobs = Vec::new();
    for i0 in (0..mt).step_by(mc) {
        let rows = mc.min(mt - i0);
        for j0 in (0..nt).step_by(nc) {
            let cols = nc.min(nt - j0);
            let tiles = [rows, kt, cols];
            let matmul::Layout {
                a_at: _,
                b_at,
                outputs,
                sems,
                init,
            } = match matmul::plan_layout_in(tiles, in_fmt, Staging::Slots) {
                Ok(l) => l,
                Err(e) => {
                    drop(c);
                    alloc.reclaim();
                    return Err(e.into());
                }
            };
            let mut list = Vec::new();
            for i in 0..rows {
                for kk in 0..kt {
                    let to = matmul::MATMUL_STAGE + (i * kt + kk) as u64 * TILE_SLOT;
                    list.push(fetch(a, a_transposed, i0 + i, kk, to));
                }
            }
            for kk in 0..kt {
                for j in 0..cols {
                    let to = b_at + (kk * cols + j) as u64 * TILE_SLOT;
                    list.push(fetch(b, b_transposed, kk, j0 + j, to));
                }
            }
            // A job of the last tile row alone computes only its rows.
            let live = matmul::LiveRows::for_job(m, i0, rows);
            let roles =
                matmul::programs((tiles, Staging::Slots), route, fidelity, sems, live, || {
                    let (words, _) = matmul::matmul_kernel(
                        &outputs, sems, in_fmt, out_fmt, fidelity, false, false, live,
                    );
                    words
                });

            // Only the datums go back: the packer writes nothing else, and the
            // unpacker skips the header whatever it holds (`step18_dram_matmul`).
            let mut back = Vec::with_capacity(rows * cols);
            for i in 0..rows {
                for j in 0..cols {
                    let out = outputs[i * cols + j].out;
                    let slot = c.tile(i0 + i, j0 + j);
                    let data = slot
                        .channel()
                        .range(slot.offset() + TILE_DATA, 4096)
                        .expect("inside the slot");
                    back.push([
                        dm::op::WRITE,
                        data.channel().index() as u32,
                        (i + j) as u32 % tt_isa::dram::PORTS as u32,
                        data.offset() as u32,
                        out as u32,
                        4096,
                        0,
                        0,
                    ]);
                }
            }
            jobs.push(vec![
                Step::List {
                    what: "matmul gather",
                    entries: list,
                },
                Step::Kernel {
                    roles,
                    init,
                    mop: Box::new([None; 3]),
                    loops: Default::default(),
                    half: None,
                },
                Step::List {
                    what: "matmul scatter",
                    entries: back,
                },
            ]);
        }
    }
    let desc = crate::graph::OpDesc::new("matmul", [a, b], [&c]);
    Ok(Work { out: c, jobs, desc })
}
