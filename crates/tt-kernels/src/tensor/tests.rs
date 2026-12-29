//! Host tests of the builders: the helpers they share.

use tt_isa::dm::{op, record, TILE_SLOT};
use tt_isa::dram::Dram;

use super::alloc::DramAlloc;
use super::combine_dense::{combine_dense_jobs, combine_width};
use super::layout::Layout;
use super::matmul_dram::grouped::{
    grouped_bytes, grouped_runs, matmul_grouped, page_unit, RowsWrite, FACE_ROWS_RUN,
};
use super::matmul_dram::k_blocks::{packed_k_block, MIN_STREAM_CHUNKS};
use super::matmul_dram::probes::{contiguous_b_bytes, contiguous_b_reads};
use super::matmul_dram::reads::{BlockStream, Reads, Reuse};
use super::matmul_dram::routed::{holds_a, Routed};
use super::matmul_dram::thin::{dealt_runs, thin_blocks, thin_runs, weighted_counts, THIN_BLOCKS};
use super::matmul_dram::{
    matmul_dram, matmul_dram_limited, matmul_dram_prefetching, matmul_dram_prefetching_into,
    BUSY_PREFETCH, PREFETCH,
};
use super::work::{Job, Step};
use super::{DramTensor, SWITCHES};

mod batched;
mod block_stream;
mod contiguous_b;
mod dense_writes;
mod eltwise;
mod grouped;
mod matmul;
mod measured;
mod metadata;
mod overlap;
mod reference;
mod thin;
mod work;

/// `entries` with each record expanded, appended to `out`.
fn expanded(entries: &[[u32; 8]], out: &mut Vec<Result<[u32; 8], Vec<u32>>>) {
    let mut i = 0;
    while i < entries.len() {
        let n = record::len(entries[i][0]);
        if n == 1 {
            out.push(Ok(entries[i]));
        } else {
            record::expand(&entries[i..i + n], |e| {
                out.push(Ok(e));
                Ok(())
            })
            .unwrap_or_else(|c| panic!("record refused: code {c}"));
        }
        i += n;
    }
}

/// One job as the mover runs it: every entry in order, records expanded,
/// a `WAIT` between what were separate lists (and, in a transfer, between
/// a batch's reads and its writes, which the credit orders), and each
/// kernel as its programs' first words (`None` for a list entry).
pub(super) fn stream(job: &Job) -> Vec<Result<[u32; 8], Vec<u32>>> {
    let mut out = Vec::new();
    let mut after_list = false;
    for step in job {
        match step {
            Step::List { entries, .. } => {
                if after_list {
                    out.push(Ok([op::WAIT, 0, 0, 0, 0, 0, 0, 0]));
                }
                expanded(entries, &mut out);
                after_list = true;
            }
            Step::Transfer { batches, .. } => {
                if after_list {
                    out.push(Ok([op::WAIT, 0, 0, 0, 0, 0, 0, 0]));
                }
                for batch in batches {
                    expanded(&batch.read, &mut out);
                    out.push(Ok([op::WAIT, 0, 0, 0, 0, 0, 0, 0]));
                    expanded(&batch.write, &mut out);
                }
                after_list = true;
            }
            Step::Kernel { roles, init, .. } => {
                let mut k: Vec<u32> = roles.iter().map(|p| p.len() as u32).collect();
                k.extend(
                    init.iter()
                        .flat_map(|(s, v, m)| [s.index() as u32, *v as u32, *m as u32]),
                );
                out.push(Err(k));
                after_list = false;
            }
        }
    }
    out
}

/// Records expand to the entries the old builders made, job for job.
fn same_jobs(got: &[Job], want: &[Job], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: jobs");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        let (g, w) = (stream(g), stream(w));
        assert_eq!(g.len(), w.len(), "{what}: job {k} length");
        for (e, (a, b)) in g.iter().zip(&w).enumerate() {
            assert_eq!(a, b, "{what}: job {k}, entry {e}");
        }
    }
}

/// Two allocators in the same state, so both builders place their output
/// where the other does, and the same operands in each.
pub(super) fn pair(dram: &Dram, shapes: &[[usize; 2]]) -> [(DramAlloc, Vec<DramTensor>); 2] {
    [0, 1].map(|_| {
        let mut a = DramAlloc::new(dram);
        let t = shapes
            .iter()
            .map(|&[r, c]| DramTensor::alloc(&mut a, r, c).unwrap())
            .collect();
        (a, t)
    })
}

pub(super) const DRAMS: [u8; 3] = [0xFF, 0b0111_0110, 0b1];
