//! The two dense kernels the quantizer needs: a second moment `X^T X`, and its Cholesky factor.

use gemm::{gemm, Parallelism};

/// Side of the blocks the symmetric products and the factorization work in.
const BLOCK: usize = 256;

/// `H += X^T X` for `x` `[m, k]` and `h` `[k, k]`, row-major: only `H`'s lower triangle (and the
/// rest of its diagonal blocks) is written. [`damped`] reads no more.
pub fn add_second_moment(x: &[f32], k: usize, h: &mut [f32]) {
    assert!(x.len() % k == 0 && h.len() == k * k);
    const SIDE: usize = 1024;
    let m = x.len() / k;
    for i in (0..k).step_by(SIDE) {
        let rows = SIDE.min(k - i);
        let cols = i + rows;
        // SAFETY: H's rows `i..i + rows`, columns `0..i + rows`, and X's `m` rows are in bounds;
        // `h` is borrowed mutably and `x` is another slice.
        unsafe {
            gemm(
                rows,
                cols,
                m,
                h.as_mut_ptr().add(i * k),
                1,
                k as isize,
                true,
                x.as_ptr().add(i),
                k as isize,
                1,
                x.as_ptr(),
                1,
                k as isize,
                1.0,
                1.0,
                false,
                false,
                false,
                Parallelism::Rayon(0),
            );
        }
    }
}

/// `C += X^T D` for `x` `[m, k]`, `d` `[m, k]` and `c` `[k, k]`, row-major.
pub fn add_cross_moment(x: &[f32], d: &[f32], k: usize, c: &mut [f32]) {
    assert!(x.len() % k == 0 && x.len() == d.len() && c.len() == k * k);
    product(k, x.len() / k, k, (x, k, 1), (d, 1, k), c, 1.0);
}

/// `out = keep out + A B` for `out` `[m, n]` row-major and `[m, k]`, `[k, n]` operands, each given
/// with the distance between its columns and between its rows.
pub fn product(
    m: usize,
    k: usize,
    n: usize,
    (a, a_col, a_row): (&[f32], usize, usize),
    (b, b_col, b_row): (&[f32], usize, usize),
    out: &mut [f32],
    keep: f32,
) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    let holds = |len: usize, rows: usize, row: usize, cols: usize, col: usize| {
        (rows - 1) * row + (cols - 1) * col < len
    };
    assert!(holds(a.len(), m, a_row, k, a_col) && holds(b.len(), k, b_row, n, b_col));
    assert!(out.len() >= m * n);
    // SAFETY: every index the strides reach lies in its slice (just checked), and `out` is
    // borrowed mutably, so it overlaps neither operand.
    unsafe {
        gemm(
            m,
            n,
            k,
            out.as_mut_ptr(),
            1,
            n as isize,
            keep != 0.0,
            a.as_ptr(),
            a_col as isize,
            a_row as isize,
            b.as_ptr(),
            b_col as isize,
            b_row as isize,
            keep,
            1.0,
            false,
            false,
            false,
            Parallelism::Rayon(0),
        );
    }
}

/// `H`'s rows and columns taken in `order`, its lower triangle read, with `damp` times the mean of
/// its diagonal added to the diagonal.
pub fn damped(h: &[f32], order: &[usize], damp: f64) -> Vec<f64> {
    use rayon::prelude::*;
    let k = order.len();
    assert_eq!(h.len(), k * k);
    let mean = (0..k).map(|i| h[i * k + i] as f64).sum::<f64>() / k as f64;
    // An input never seen active (all zero) has no opinion: the identity.
    let add = if mean > 0.0 { damp * mean } else { 1.0 };
    let mut a = vec![0f64; k * k];
    a.par_chunks_mut(k).enumerate().for_each(|(i, row)| {
        for (j, v) in row.iter_mut().enumerate().take(i + 1) {
            let (p, q) = (order[i].max(order[j]), order[i].min(order[j]));
            *v = h[p * k + q] as f64;
        }
        row[i] += add;
    });
    a
}

/// The lower Cholesky factor of the `[k, k]` matrix whose lower triangle `a` holds, in place; the
/// strict upper triangle is left as it was. An error names the first pivot that is not positive.
pub fn cholesky(a: &mut [f64], k: usize) -> Result<(), usize> {
    use rayon::prelude::*;
    assert_eq!(a.len(), k * k);
    for b in (0..k).step_by(BLOCK) {
        let end = (b + BLOCK).min(k);
        // The diagonal block.
        for i in b..end {
            for j in b..=i {
                let dot: f64 = (b..j).map(|p| a[i * k + p] * a[j * k + p]).sum();
                let v = a[i * k + j] - dot;
                if i == j {
                    if v <= 0.0 || !v.is_finite() {
                        return Err(i);
                    }
                    a[i * k + i] = v.sqrt();
                } else {
                    a[i * k + j] = v / a[j * k + j];
                }
            }
        }
        // The panel under it, a row at a time against the block.
        let (top, below) = a.split_at_mut(end * k);
        below.par_chunks_mut(k).for_each(|row| {
            for j in b..end {
                let l = &top[j * k..][..k];
                let dot: f64 = (b..j).map(|p| row[p] * l[p]).sum();
                row[j] = (row[j] - dot) / l[j];
            }
        });
        // The rest, less the panel's square.
        let rest = k - end;
        let panel: Vec<f64> = below
            .chunks(k)
            .flat_map(|row| row[b..end].iter().copied())
            .collect();
        let width = end - b;
        for i in (0..rest).step_by(1024) {
            let rows = 1024.min(rest - i);
            // SAFETY: rows `end + i..`, columns `end..end + i + rows` of `a`; `panel` is a copy.
            unsafe {
                gemm(
                    rows,
                    i + rows,
                    width,
                    below.as_mut_ptr().add(i * k + end),
                    1,
                    k as isize,
                    true,
                    panel.as_ptr().add(i * width),
                    1,
                    width as isize,
                    panel.as_ptr(),
                    width as isize,
                    1,
                    1.0,
                    -1.0,
                    false,
                    false,
                    false,
                    Parallelism::Rayon(0),
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_factor_times_its_transpose_is_the_damped_second_moment() {
        // Past one factorization block, so the panel and the trailing update both run.
        let (m, k) = (700, 600);
        let mut s = 1u32;
        let x: Vec<f32> = (0..m * k)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1 << 24) as f32 - 0.5
            })
            .collect();
        let mut h = vec![0f32; k * k];
        // In two parts, as batches come.
        add_second_moment(&x[..300 * k], k, &mut h);
        add_second_moment(&x[300 * k..], k, &mut h);
        let order: Vec<usize> = (0..k).map(|i| (i * 7) % k).collect();
        let want = damped(&h, &order, 0.01);
        let direct = |i: usize, j: usize| -> f64 {
            (0..m)
                .map(|r| x[r * k + order[i]] as f64 * x[r * k + order[j]] as f64)
                .sum()
        };
        assert!((want[5 * k + 3] - direct(5, 3)).abs() < 1e-3);
        let mut l = want.clone();
        cholesky(&mut l, k).unwrap();
        for i in (0..k).step_by(13) {
            for j in 0..=i {
                let got: f64 = (0..=j).map(|p| l[i * k + p] * l[j * k + p]).sum();
                assert!((got - want[i * k + j]).abs() < 1e-8, "{i} {j}");
            }
        }
    }

    #[test]
    fn an_indefinite_matrix_is_refused() {
        let mut a = vec![1.0, 0.0, 2.0, 1.0];
        assert_eq!(cholesky(&mut a, 2), Err(1));
    }
}
