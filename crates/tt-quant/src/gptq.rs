//! Rounding a weight against its inputs' second moment (GPTQ), on Blackhole's block-float grid.
//!
//! A weight `W` `[k, n]` rounded to `W + E` moves the product `X W` by `X E`, whose squared size is
//! `tr(E^T H E)` with `H = X^T X`. With `H = L L^T` (Cholesky) that is `|L^T E|^2`, whose row `i`
//! is `L_ii E_i + sum_{j > i} L_ji E_j`. So the rows are rounded from the last to the first, each
//! one's target moved by what the rows already rounded have done:
//!
//! ```text
//! target_i = W_i - (1 / L_ii) sum_{j > i} L_ji E_j
//! ```
//!
//! This is GPTQ's update, reached without inverting `H`. Every output of row `i` has the same
//! weight, `L_ii^2`: a group of 16 outputs under one exponent is therefore rounded by plain least
//! squares ([`crate::grid::nearest`]), exponent and all. Outputs do not interact, so column panels
//! are independent (and rows may be taken in any order, since no group spans two of them).

use gemm::{gemm, Parallelism};
use rayon::prelude::*;
use tt_layout::bfp::BfpFormat;

use crate::grid::{nearest, GROUP};
use crate::linalg::{cholesky, damped, product};

/// The usual damping: this share of `H`'s mean diagonal added to its diagonal.
pub const DAMP: f64 = 0.01;

/// Rows rounded between two updates of the rest.
const ROWS: usize = 64;

/// Outputs a thread works on: whole groups.
const PANEL: usize = 16 * GROUP;

/// A weight on a format's grid.
pub struct Rounded {
    pub values: Vec<f32>,
    /// What each value was rounded from: the weight, moved by the feedback.
    pub targets: Vec<f32>,
    /// `|L^T E|^2`: the squared error left in the product over the calibration inputs (and the
    /// damping's share).
    pub loss: f64,
}

/// `H`'s factor, ready to round any number of weights that read the same inputs.
pub struct Factor {
    k: usize,
    /// What was added to the diagonal, as a share of its mean: more than [`DAMP`] if `H` was not
    /// positive under that, which an exact second moment always is.
    pub damp: f64,
    /// The input each factor row stands for: the least active first, so the most active, rounded
    /// first, is moved by no other's error.
    order: Vec<usize>,
    /// `L^T`, row-major: row `i` holds `L_ji` for `j >= i`.
    upper: Vec<f32>,
}

impl Factor {
    /// The factor of `h` `[k, k]` ([`crate::linalg::add_second_moment`]). The damping is raised
    /// tenfold at a time if rounding error leaves `h` indefinite.
    pub fn new(h: &[f32], k: usize) -> Self {
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|&a, &b| h[a * k + a].total_cmp(&h[b * k + b]).then(a.cmp(&b)));
        let mut damp = DAMP;
        let l = loop {
            let mut a = damped(h, &order, damp);
            match cholesky(&mut a, k) {
                Ok(()) => break a,
                Err(pivot) => {
                    assert!(
                        damp < 1.0,
                        "pivot {pivot} of a second moment is not positive"
                    );
                    damp *= 10.0;
                }
            }
        };
        let mut upper = vec![0f32; k * k];
        upper.par_chunks_mut(k).enumerate().for_each(|(i, row)| {
            for (j, v) in row.iter_mut().enumerate().skip(i) {
                *v = l[j * k + i] as f32;
            }
        });
        Self {
            k,
            damp,
            order,
            upper,
        }
    }

    /// `w` `[k, n]` on `format`'s grid.
    pub fn round(&self, w: &[f32], n: usize, format: BfpFormat) -> Rounded {
        let k = self.k;
        assert_eq!(w.len(), k * n);
        let panels: Vec<(usize, Rounded)> = (0..n.div_ceil(PANEL))
            .into_par_iter()
            .map(|p| {
                let first = p * PANEL;
                let cols = PANEL.min(n - first);
                (first, self.panel(w, n, first, cols, format))
            })
            .collect();
        let mut out = Rounded {
            values: vec![0f32; k * n],
            targets: vec![0f32; k * n],
            loss: 0.0,
        };
        for (first, p) in &panels {
            let cols = p.values.len() / k;
            for (i, &row) in self.order.iter().enumerate() {
                let (to, from) = (row * n + first, i * cols);
                out.values[to..][..cols].copy_from_slice(&p.values[from..][..cols]);
                out.targets[to..][..cols].copy_from_slice(&p.targets[from..][..cols]);
            }
            out.loss += p.loss;
        }
        out
    }

    /// `(H + damping)^-1 b` for `b` `[k, n]`.
    pub fn solve(&self, b: &[f32], n: usize) -> Vec<f32> {
        const SIDE: usize = 128;
        let (k, u) = (self.k, &self.upper);
        assert_eq!(b.len(), k * n);
        let mut x = vec![0f32; k * n];
        for (row, &i) in x.chunks_mut(n).zip(&self.order) {
            row.copy_from_slice(&b[i * n..][..n]);
        }
        // Row `i` of `x` less `scale` times row `j`.
        let less = |x: &mut [f32], i: usize, j: usize, scale: f32| {
            let (lo, hi) = x.split_at_mut(i.max(j) * n);
            let (to, from) = if i < j {
                (&mut lo[i * n..][..n], &hi[..n])
            } else {
                (&mut hi[..n], &lo[j * n..][..n])
            };
            to.iter_mut().zip(from).for_each(|(t, f)| *t -= scale * f);
        };
        // L y = b, its blocks from the first: L_ij is `u[j k + i]`.
        for s in (0..k).step_by(SIDE) {
            let end = (s + SIDE).min(k);
            for i in s..end {
                for j in s..i {
                    less(&mut x, i, j, u[j * k + i]);
                }
                x[i * n..][..n].iter_mut().for_each(|v| *v /= u[i * k + i]);
            }
            let (done, rest) = x.split_at_mut(end * n);
            let mut moved = vec![0f32; rest.len()];
            if end < k {
                let l = (&u[s * k + end..], k, 1);
                product(
                    k - end,
                    end - s,
                    n,
                    l,
                    (&done[s * n..], 1, n),
                    &mut moved,
                    0.0,
                );
            }
            rest.iter_mut().zip(&moved).for_each(|(r, m)| *r -= m);
        }
        // L^T x = y, from the last.
        for s in (0..k).step_by(SIDE).rev() {
            let end = (s + SIDE).min(k);
            for i in (s..end).rev() {
                for j in i + 1..end {
                    less(&mut x, i, j, u[i * k + j]);
                }
                x[i * n..][..n].iter_mut().for_each(|v| *v /= u[i * k + i]);
            }
            let (rest, done) = x.split_at_mut(s * n);
            let mut moved = vec![0f32; rest.len()];
            product(
                s,
                end - s,
                n,
                (&u[s..], 1, k),
                (done, 1, n),
                &mut moved,
                0.0,
            );
            rest.iter_mut().zip(&moved).for_each(|(r, m)| *r -= m);
        }
        let mut out = vec![0f32; k * n];
        for (row, &i) in x.chunks(n).zip(&self.order) {
            out[i * n..][..n].copy_from_slice(row);
        }
        out
    }

    /// `|L^T M|^2` for a matrix `m` `[k, n]`: the square of its product over the calibration
    /// inputs (and the damping's share).
    pub fn squared(&self, m: &[f32], n: usize) -> f64 {
        const SIDE: usize = 512;
        let k = self.k;
        assert_eq!(m.len(), k * n);
        let mut ordered = vec![0f32; k * n];
        ordered
            .par_chunks_mut(n)
            .zip(&self.order)
            .for_each(|(o, &i)| o.copy_from_slice(&m[i * n..][..n]));
        let mut y = vec![0f32; SIDE * n];
        let mut sum = 0f64;
        for i in (0..k).step_by(SIDE) {
            let rows = SIDE.min(k - i);
            // SAFETY: `y`'s first `rows` rows, `upper`'s rows `i..i + rows` at columns `i..k`
            // (its strict lower triangle is zero) and `ordered`'s rows `i..k`.
            unsafe {
                gemm(
                    rows,
                    n,
                    k - i,
                    y.as_mut_ptr(),
                    1,
                    n as isize,
                    false,
                    self.upper.as_ptr().add(i * k + i),
                    1,
                    k as isize,
                    ordered.as_ptr().add(i * n),
                    1,
                    n as isize,
                    0.0,
                    1.0,
                    false,
                    false,
                    false,
                    Parallelism::Rayon(0),
                );
            }
            sum += y[..rows * n]
                .par_chunks(n)
                .map(|r| r.iter().map(|v| (*v as f64).powi(2)).sum::<f64>())
                .collect::<Vec<_>>()
                .iter()
                .sum::<f64>();
        }
        sum
    }

    /// Columns `first..first + cols` of [`Self::round`], in factor order.
    fn panel(&self, w: &[f32], n: usize, first: usize, cols: usize, format: BfpFormat) -> Rounded {
        let k = self.k;
        let mut q = vec![0f32; k * cols];
        let mut targets = vec![0f32; k * cols];
        let mut e = vec![0f32; k * cols];
        // Row `i`: the sum of `L_ji E_j` over the rows `j` of the blocks already done.
        let mut moved = vec![0f32; k * cols];
        let mut loss = 0f64;
        let mut end = k;
        while end > 0 {
            let start = end.saturating_sub(ROWS);
            for i in (start..end).rev() {
                let l = &self.upper[i * k..][..k];
                let shift = &mut moved[i * cols..][..cols];
                for j in i + 1..end {
                    let a = l[j];
                    for (s, e) in shift.iter_mut().zip(&e[j * cols..][..cols]) {
                        *s += a * e;
                    }
                }
                let from = &w[self.order[i] * n + first..][..cols];
                let target = &mut targets[i * cols..][..cols];
                let inverse = 1.0 / l[i];
                for ((t, w), s) in target.iter_mut().zip(from).zip(shift.iter()) {
                    *t = w - s * inverse;
                }
                let row = &mut q[i * cols..][..cols];
                let mut error = 0f64;
                for (t, q) in target.chunks(GROUP).zip(row.chunks_mut(GROUP)) {
                    error += nearest(t, format, q) as f64;
                }
                loss += error * (l[i] as f64).powi(2);
                for ((e, q), w) in e[i * cols..][..cols].iter_mut().zip(&*row).zip(from) {
                    *e = q - w;
                }
            }
            if start > 0 {
                // SAFETY: `moved`'s rows `0..start`, `upper`'s rows `0..start` at columns
                // `start..end` and `e`'s rows `start..end`: all in bounds, of three slices.
                unsafe {
                    gemm(
                        start,
                        cols,
                        end - start,
                        moved.as_mut_ptr(),
                        1,
                        cols as isize,
                        true,
                        self.upper.as_ptr().add(start),
                        1,
                        k as isize,
                        e.as_ptr().add(start * cols),
                        1,
                        cols as isize,
                        1.0,
                        1.0,
                        false,
                        false,
                        false,
                        Parallelism::None,
                    );
                }
            }
            end = start;
        }
        Rounded {
            values: q,
            targets,
            loss,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::nearest_matrix;
    use crate::linalg::add_second_moment;
    use tt_models::quant::{bfp_round_trip, Format};

    fn noise(n: usize, mut s: u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1 << 24) as f32 - 0.5
            })
            .collect()
    }

    /// `|X (a - b)|^2`, from its definition.
    fn moved(x: &[f32], k: usize, a: &[f32], b: &[f32], n: usize) -> f64 {
        x.chunks(k)
            .map(|x| {
                (0..n)
                    .map(|c| {
                        (0..k)
                            .map(|i| x[i] as f64 * (a[i * n + c] - b[i * n + c]) as f64)
                            .sum::<f64>()
                            .powi(2)
                    })
                    .sum::<f64>()
            })
            .sum()
    }

    #[test]
    fn feedback_moves_the_product_less_than_rounding_alone() {
        // Inputs that move together (eight directions and a little noise), as activations do, and
        // more rows and columns than one block and one panel.
        let (m, k, n) = (400, 150, 280);
        let (z, mix, own) = (noise(m * 8, 1), noise(8 * k, 2), noise(m * k, 3));
        let mut x = vec![0f32; m * k];
        for r in 0..m {
            for i in 0..k {
                let shared: f32 = (0..8).map(|d| z[r * 8 + d] * mix[d * k + i]).sum();
                x[r * k + i] = shared + 0.1 * own[r * k + i];
            }
        }
        let w = noise(k * n, 4);
        let mut h = vec![0f32; k * k];
        add_second_moment(&x, k, &mut h);
        let f = Factor::new(&h, k);
        for (bfp, format) in [
            (BfpFormat::Bfp8, Format::Bfp8),
            (BfpFormat::Bfp4, Format::Bfp4),
            (BfpFormat::Bfp2, Format::Bfp2),
        ] {
            let Rounded {
                values: q, loss, ..
            } = f.round(&w, n, bfp);
            assert_eq!(bfp_round_trip(&q, n, format), q, "{bfp:?} packs exactly");
            let ours = moved(&x, k, &w, &q, n);
            let alone = moved(&x, k, &w, &nearest_matrix(&w, n, bfp), n);
            eprintln!("{bfp:?}: {ours:.3e} against {alone:.3e} rounded alone");
            assert!(ours < 0.5 * alone, "{bfp:?}: {ours} against {alone}");
            // The loss is the product's error and the damping's part of it, both positive.
            assert!(loss >= 0.99 * ours, "{bfp:?}: loss {loss}, error {ours}");
            let e: Vec<f32> = q.iter().zip(&w).map(|(q, w)| q - w).collect();
            let direct = f.squared(&e, n);
            assert!(
                (loss / direct - 1.0).abs() < 1e-2,
                "{loss} against {direct}"
            );
        }
    }

    #[test]
    fn unrelated_inputs_are_rounded_alone() {
        // A diagonal second moment feeds nothing back.
        let (k, n) = (70, 48);
        let mut h = vec![0f32; k * k];
        (0..k).for_each(|i| h[i * k + i] = 1.0 + i as f32);
        let w = noise(k * n, 9);
        let q = Factor::new(&h, k).round(&w, n, BfpFormat::Bfp4);
        assert_eq!(q.values, nearest_matrix(&w, n, BfpFormat::Bfp4));
    }

    #[test]
    fn a_solve_undoes_the_damped_second_moment() {
        // More rows than one block of the solve, and inputs the factor puts in another order.
        let (m, k, n) = (900, 300, 7);
        let mut x = noise(m * k, 5);
        for row in x.chunks_mut(k) {
            for (i, v) in row.iter_mut().enumerate() {
                *v *= 1.0 + (i * 7 % 5) as f32;
            }
        }
        let mut h = vec![0f32; k * k];
        add_second_moment(&x, k, &mut h);
        let want = noise(k * n, 6);
        let add = DAMP * (0..k).map(|i| h[i * k + i] as f64).sum::<f64>() / k as f64;
        let at = |i: usize, j: usize| h[i.max(j) * k + i.min(j)] as f64;
        let mut b = vec![0f32; k * n];
        for i in 0..k {
            for c in 0..n {
                let sum: f64 = (0..k).map(|j| at(i, j) * want[j * n + c] as f64).sum();
                b[i * n + c] = (sum + add * want[i * n + c] as f64) as f32;
            }
        }
        let got = Factor::new(&h, k).solve(&b, n);
        let size = |v: &mut dyn Iterator<Item = f32>| v.map(|v| (v as f64).powi(2)).sum::<f64>();
        let off =
            size(&mut got.iter().zip(&want).map(|(a, b)| a - b)) / size(&mut want.iter().copied());
        // F32's rounding over k terms a row, times the matrix's condition number: the damping
        // bounds it by (largest eigenvalue <= trace) / add = k / DAMP.
        let bound = (k as f64 * f32::EPSILON as f64 * k as f64 / DAMP).powi(2);
        assert!(off < bound.min(1e-6), "{off:e} against {bound:e}");
    }
}
