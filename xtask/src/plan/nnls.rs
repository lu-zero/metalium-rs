//! Non-negative least squares, for the cost fits.

/// Non-negative least squares, exactly, for small `n`: `x >= 0` minimising `|A x - b|`, `a`
/// row-major with `n` columns. Every subset of the columns is solved unconstrained and the best
/// solution with no negative coefficient kept (2^n solves of at most n unknowns): the optimum's
/// nonzero coefficients are some subset's unconstrained solution. An active-set method looped
/// forever here on collinear features (a class whose entries and mover entries rise together);
/// enumeration cannot, and a singular subset is skipped.
pub fn nnls(a: &[Vec<f64>], b: &[f64], n: usize) -> Vec<f64> {
    nnls_at_most(a, b, n, n)
}

/// [`nnls`] with at most `terms` nonzero coefficients: the best subset of that size or less.
pub fn nnls_at_most(a: &[Vec<f64>], b: &[f64], n: usize, terms: usize) -> Vec<f64> {
    assert!(n <= 12, "nnls enumerates 2^n subsets: n = {n}");
    // The normal equations once: `A^T A` and `A^T b`.
    let mut ata = vec![vec![0.0; n]; n];
    let mut atb = vec![0.0; n];
    for (row, &bi) in a.iter().zip(b) {
        for i in 0..n {
            atb[i] += row[i] * bi;
            for j in 0..n {
                ata[i][j] += row[i] * row[j];
            }
        }
    }
    // Each column scaled to unit norm, so features of any units (an intercept, mover entries in
    // the tens of thousands) meet one singularity test; the solution is scaled back.
    let norm: Vec<f64> = (0..n)
        .map(|j| {
            if ata[j][j] > 0.0 {
                ata[j][j].sqrt()
            } else {
                1.0
            }
        })
        .collect();
    for i in 0..n {
        atb[i] /= norm[i];
        for j in 0..n {
            ata[i][j] /= norm[i] * norm[j];
        }
    }
    let btb: f64 = b.iter().map(|v| v * v).sum();
    let mut best = (vec![0.0; n], btb);
    for mask in 1u32..(1 << n) {
        if mask.count_ones() as usize > terms {
            continue;
        }
        let idx: Vec<usize> = (0..n).filter(|&j| mask >> j & 1 == 1).collect();
        let k = idx.len();
        let mut m: Vec<Vec<f64>> = idx
            .iter()
            .map(|&i| {
                let mut r: Vec<f64> = idx.iter().map(|&j| ata[i][j]).collect();
                r.push(atb[i]);
                r
            })
            .collect();
        // Gaussian elimination with partial pivoting; a (near) singular subset is skipped.
        let mut singular = false;
        for c in 0..k {
            let p = (c..k)
                .max_by(|&u, &v| m[u][c].abs().total_cmp(&m[v][c].abs()))
                .unwrap();
            m.swap(c, p);
            let d = m[c][c];
            if d.abs() <= 1e-10 {
                singular = true;
                break;
            }
            for r in 0..k {
                if r != c {
                    let f = m[r][c] / d;
                    for q in c..=k {
                        m[r][q] -= f * m[c][q];
                    }
                }
            }
        }
        if singular {
            continue;
        }
        let z: Vec<f64> = (0..k).map(|p| m[p][k] / m[p][p]).collect();
        if z.iter().any(|&v| v < 0.0 || !v.is_finite()) {
            continue;
        }
        // |A x - b|^2 = x^T A^T A x - 2 x^T A^T b + b^T b.
        let mut rss = btb;
        for (p, &i) in idx.iter().enumerate() {
            rss -= 2.0 * z[p] * atb[i];
            for (q, &j) in idx.iter().enumerate() {
                rss += z[p] * z[q] * ata[i][j];
            }
        }
        if rss < best.1 {
            let mut x = vec![0.0; n];
            for (p, &i) in idx.iter().enumerate() {
                x[i] = z[p] / norm[i];
            }
            best = (x, rss);
        }
    }
    best.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nnls_recovers_non_negative_coefficients() {
        // y = 2 a + 0 b + 3 c, with b anti-correlated so plain least squares would go negative.
        let rows: Vec<Vec<f64>> = (0..40)
            .map(|i| {
                let i = i as f64;
                vec![i, 1.0 + (i * 0.7).sin(), (i * 0.3).cos() + 2.0]
            })
            .collect();
        let b: Vec<f64> = rows.iter().map(|r| 2.0 * r[0] + 3.0 * r[2]).collect();
        let x = nnls(&rows, &b, 3);
        assert!(
            (x[0] - 2.0).abs() < 1e-6 && x[1].abs() < 1e-6 && (x[2] - 3.0).abs() < 1e-6,
            "{x:?}"
        );
        // A negative truth is clamped to zero.
        let b: Vec<f64> = rows.iter().map(|r| r[0] - 5.0 * r[1]).collect();
        assert!(nnls(&rows, &b, 3).iter().all(|&v| v >= 0.0));
    }

    #[test]
    fn nnls_ends_on_collinear_columns() {
        // Two equal columns (a class whose entries and mover entries rise together) and an
        // intercept: the fit still ends, and fits.
        let rows: Vec<Vec<f64>> = (0..20).map(|i| vec![1.0, i as f64, i as f64]).collect();
        let b: Vec<f64> = (0..20).map(|i| 5.0 + 3.0 * i as f64).collect();
        let x = nnls(&rows, &b, 3);
        assert!(
            (x[0] - 5.0).abs() < 1e-6 && (x[1] + x[2] - 3.0).abs() < 1e-6,
            "{x:?}"
        );
    }
}
