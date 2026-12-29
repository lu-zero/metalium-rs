//! What the device computes for a reduction, by the interpreter: the gates' expected values.

use super::super::kernel::{A_ROW, OUT_ROW};
use super::chunks::ROW_CHUNK;
use super::{math_programs, Axis, ReduceOp};

/// What the device computes for a reduction over the columns of `a` (`[rows, cols]`) split in
/// chunks (`tensor::reduce_split_partials`): each [`ROW_CHUNK`] tiles of a tile row accumulated
/// on their own and left unfolded, then those accumulators reduced as a row of tiles. The bits of
/// [`reference`] for an op of [`ReduceOp::any_order`]. A sum's are another order's: each term
/// passes through at most `ROW_CHUNK - 1` additions in its chunk, one less than the chunks after
/// it and 9 in the fold ([`split_depth`]), where [`reference`]'s pass through one less than the
/// row's tiles and 9.
pub fn reference_split(op: ReduceOp, a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    use super::interp::Vector;
    use tt_isa::dm::face_index;
    let ct = cols.div_ceil(32);
    let chunks = ct.div_ceil(ROW_CHUNK);
    let (seconds, fin) = math_programs(op, Axis::Cols, chunks, 32);
    let mut out = Vec::with_capacity(rows);
    for i in 0..rows.div_ceil(32) {
        let mut whole = Vector::new();
        for (c, second) in seconds.iter().enumerate() {
            let first = c * ROW_CHUNK;
            let tiles = ROW_CHUNK.min(ct - first);
            let valid = match cols % 32 {
                v if v != 0 && c + 1 == chunks => v as u32,
                _ => 32,
            };
            let (programs, _) = math_programs(op, Axis::Cols, tiles, valid);
            let mut v = Vector::new();
            for (n, program) in programs.iter().enumerate() {
                let mut t = vec![0u32; 1024];
                for r in 0..32 {
                    for k in 0..32 {
                        let (gr, gc) = (32 * i + r, 32 * (first + n) + k);
                        if gr < rows && gc < cols {
                            t[face_index(r, k)] = a[gr * cols + gc].to_bits();
                        }
                    }
                }
                v.put_tile(A_ROW as usize, &t);
                v.run(program).unwrap_or_else(|e| panic!("accumulate: {e}"));
            }
            whole.put_tile(A_ROW as usize, &v.tile(OUT_ROW as usize));
            whole
                .run(second)
                .unwrap_or_else(|e| panic!("accumulate the partials: {e}"));
        }
        whole.run(&fin).unwrap_or_else(|e| panic!("finish: {e}"));
        let t = whole.tile(OUT_ROW as usize);
        out.extend((0..32.min(rows - 32 * i)).map(|r| f32::from_bits(t[face_index(r, 0)])));
    }
    out
}

/// The most additions a term of a split sum over `cols` columns passes through
/// ([`reference_split`]): the sum is within `split_depth(cols) u sum |x|` of the exact one, to
/// first order in `u = 2^-24`. The fold's 9: a row's two faces, their two column halves, and the
/// seven rotations across eight lanes.
pub fn split_depth(cols: usize) -> usize {
    let ct = cols.div_ceil(32);
    (ROW_CHUNK.min(ct) - 1) + (ct.div_ceil(ROW_CHUNK) - 1) + 9
}

/// What the device computes for a reduction of `a` (`[rows, cols]`): the
/// same programs run by the interpreter over each line of input tiles. The
/// result is `[rows, 1]` for [`Axis::Cols`], `[1, cols]` for [`Axis::Rows`].
pub fn reference(op: ReduceOp, axis: Axis, a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    use super::interp::Vector;
    use tt_isa::dm::face_index;
    let (rt, ct) = (rows.div_ceil(32), cols.div_ceil(32));
    let (outs, per, valid) = match axis {
        Axis::Cols => (rt, ct, (cols % 32) as u32),
        Axis::Rows => (ct, rt, (rows % 32) as u32),
    };
    let valid = if valid == 0 { 32 } else { valid };
    let (inputs, fin) = math_programs(op, axis, per, valid);
    let tile = |i: usize, j: usize| -> Vec<u32> {
        let mut t = vec![0u32; 1024];
        for r in 0..32 {
            for c in 0..32 {
                let (gr, gc) = (32 * i + r, 32 * j + c);
                if gr < rows && gc < cols {
                    t[face_index(r, c)] = a[gr * cols + gc].to_bits();
                }
            }
        }
        t
    };
    let mut out = Vec::new();
    for k in 0..outs {
        let mut v = Vector::new();
        for (n, program) in inputs.iter().enumerate() {
            let (i, j) = match axis {
                Axis::Cols => (k, n),
                Axis::Rows => (n, k),
            };
            v.put_tile(A_ROW as usize, &tile(i, j));
            v.run(program).unwrap_or_else(|e| panic!("accumulate: {e}"));
        }
        v.run(&fin).unwrap_or_else(|e| panic!("finish: {e}"));
        let t = v.tile(OUT_ROW as usize);
        match axis {
            Axis::Cols => {
                for r in 0..32 {
                    if 32 * k + r < rows {
                        out.push(f32::from_bits(t[face_index(r, 0)]));
                    }
                }
            }
            Axis::Rows => {
                for c in 0..32 {
                    if 32 * k + c < cols {
                        out.push(f32::from_bits(t[face_index(0, c)]));
                    }
                }
            }
        }
    }
    out
}
