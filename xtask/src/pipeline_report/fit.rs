//! One op's units against each other: the line through their work, and what better deals would take.

use std::collections::BTreeMap;

use super::read::{Op, Unit};

/// One op's units against each other ([the module](super)'s model).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Fit {
    pub(super) slowest: f64,
    pub(super) slowest_unit: u16,
    pub(super) mean: f64,
    pub(super) total_mb: f64,
    /// The line `work = a + b * span_mb`, and its R² (`None` where every unit read alike).
    pub(super) a: f64,
    pub(super) b: f64,
    pub(super) r2: Option<f64>,
    pub(super) even: f64,
    pub(super) ideal: f64,
    /// The ideal dealt in whole shares of `granule` MB (a column), `None` where no granule shows.
    pub(super) whole: Option<f64>,
    pub(super) granule: Option<f64>,
    /// Each unit's work less the line's.
    pub(super) residuals: BTreeMap<u16, f64>,
    /// The units whose share is the most common one (within 1%), for the rank correlation.
    pub(super) modal: Vec<u16>,
}

pub(super) fn fit(op: &Op, peak_gbps: f64, column: Option<f64>) -> Fit {
    let u = &op.units;
    let n = u.len() as f64;
    let mean_x = u.iter().map(|x| x.span_mb).sum::<f64>() / n;
    let mean = u.iter().map(|x| x.work).sum::<f64>() / n;
    let sxx: f64 = u.iter().map(|x| (x.span_mb - mean_x).powi(2)).sum();
    let sxy: f64 = u
        .iter()
        .map(|x| (x.span_mb - mean_x) * (x.work - mean))
        .sum();
    let syy: f64 = u.iter().map(|x| (x.work - mean).powi(2)).sum();
    // A spread of shares under a thousandth of a MB is no spread: the line is the mean.
    let (a, b, r2) = if sxx > 1e-6 * n {
        let b = sxy / sxx;
        let r2 = if syy > 0.0 {
            sxy * sxy / (sxx * syy)
        } else {
            1.0
        };
        (mean - b * mean_x, b, Some(r2))
    } else {
        (mean, 0.0, None)
    };
    let total_mb = mean_x * n;
    let (slowest, slowest_unit) = u
        .iter()
        .map(|x| (x.work, x.unit))
        .fold((f64::MIN, 0), |m, x| if x.0 > m.0 { x } else { m });
    let even = a + b * mean_x;
    // Rate-weighted: each reader's own cost a MB above the shared overhead.
    let base = a.max(0.0);
    let largest = u.iter().map(|x| x.span_mb).fold(0.0, f64::max);
    let mut costs: Vec<f64> = u
        .iter()
        .filter(|x| largest > 0.0 && x.span_mb >= 0.5 * largest)
        .map(|x| ((x.work - base) / x.span_mb).max(f64::MIN_POSITIVE))
        .collect();
    // No deal reads faster than the card: MB over GB/s is ms.
    let floor = total_mb / peak_gbps * 1e3;
    let reader = |x: &Unit| largest > 0.0 && x.span_mb >= 0.5 * largest;
    let (ideal, whole, granule) = if costs.is_empty() || total_mb <= 0.0 {
        (even, None, None)
    } else {
        costs.sort_by(f64::total_cmp);
        let median = costs[costs.len() / 2];
        let others = u.len() - costs.len();
        let speed: f64 = costs.iter().map(|c| 1.0 / c).sum::<f64>() + others as f64 / median;
        let ideal = (base + total_mb / speed).max(floor);
        // Whole shares: each in turn to the unit it would finish soonest on, at its own cost a
        // MB (a reader's, or the readers' median).
        let granule = column.or_else(|| granule(u.iter().map(|x| x.span_mb), largest));
        let whole = granule.map(|g| {
            let cost: Vec<f64> = u
                .iter()
                .map(|x| {
                    if reader(x) {
                        ((x.work - base) / x.span_mb).max(f64::MIN_POSITIVE)
                    } else {
                        median
                    }
                })
                .collect();
            let mut held = vec![0u32; u.len()];
            for _ in 0..(total_mb / g).round() as u64 {
                let next = |i: usize| base + f64::from(held[i] + 1) * g * cost[i];
                let i = (0..u.len())
                    .min_by(|&i, &j| next(i).total_cmp(&next(j)))
                    .expect("units");
                held[i] += 1;
            }
            (0..u.len())
                .map(|i| base + f64::from(held[i]) * g * cost[i])
                .fold(floor, f64::max)
        });
        (ideal, whole, granule)
    };
    let residuals = u
        .iter()
        .map(|x| (x.unit, x.work - (a + b * x.span_mb)))
        .collect();
    // The most common share, by count within 1% of the largest.
    let tol = 0.01 * largest.max(1e-9);
    let modal_x = u
        .iter()
        .map(|x| x.span_mb)
        .max_by_key(|&s| u.iter().filter(|y| (y.span_mb - s).abs() <= tol).count())
        .unwrap_or(0.0);
    let modal = u
        .iter()
        .filter(|y| (y.span_mb - modal_x).abs() <= tol)
        .map(|y| y.unit)
        .collect();
    Fit {
        slowest,
        slowest_unit,
        mean,
        total_mb,
        a,
        b,
        r2,
        even,
        ideal,
        whole,
        granule,
        residuals,
        modal,
    }
}

/// The share every unit's in-span MB is a whole number of (a column): the least of the positive
/// shares and of the gaps between distinct shares, each at least a hundredth of the largest, if
/// every share is within 2% of a whole number of it.
pub(super) fn granule(shares: impl Iterator<Item = f64>, largest: f64) -> Option<f64> {
    let tol = 0.01 * largest;
    let mut distinct: Vec<f64> = Vec::new();
    for s in shares {
        if !distinct.iter().any(|d| (d - s).abs() <= tol) {
            distinct.push(s);
        }
    }
    distinct.sort_by(f64::total_cmp);
    let g = distinct
        .iter()
        .filter(|&&s| s > tol)
        .copied()
        .chain(distinct.windows(2).map(|w| w[1] - w[0]))
        .filter(|&d| d > tol)
        .fold(f64::INFINITY, f64::min);
    (g.is_finite()
        && distinct
            .iter()
            .all(|s| ((s / g) - (s / g).round()).abs() <= 0.02 * (s / g).max(1.0)))
    .then_some(g)
}

/// Spearman's rank correlation of two equally long samples (ties take their mean rank).
pub(super) fn spearman(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.len() != y.len() || x.len() < 3 {
        return None;
    }
    let ranks = |v: &[f64]| {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&i, &j| v[i].total_cmp(&v[j]));
        let mut r = vec![0.0; v.len()];
        let mut i = 0;
        while i < idx.len() {
            let mut j = i;
            while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
                j += 1;
            }
            for &k in &idx[i..=j] {
                r[k] = (i + j) as f64 / 2.0;
            }
            i = j + 1;
        }
        r
    };
    let (rx, ry) = (ranks(x), ranks(y));
    let n = x.len() as f64;
    let m = (n - 1.0) / 2.0;
    let cov: f64 = rx.iter().zip(&ry).map(|(a, b)| (a - m) * (b - m)).sum();
    let var = |r: &[f64]| r.iter().map(|a| (a - m).powi(2)).sum::<f64>();
    let d = (var(&rx) * var(&ry)).sqrt();
    (d > 0.0).then_some(cov / d)
}

pub(super) fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}
