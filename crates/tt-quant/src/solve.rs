//! Which matrices to hold in fewer bits.
//!
//! Each stored matrix (a layer's fused `q|k|v`, `o`, `gate|up`, `down`) is taken alone from BFP8 to
//! BFP4 and to BFP2, everything else in BFP8, and the KL divergence it adds over calibration text is
//! its cost. The steps are then taken in order of cost a byte saved. That the costs add is an
//! assumption, so the mixes it proposes are scored whole ([`crate::bench::Judge`]).

use std::collections::BTreeMap;

use burn::tensor::Tensor;
use burn_flex::Flex;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tt_isa::format::TileFormat;
use tt_layout::bfp::BfpFormat;

use crate::bank::{Bank, Method};
use crate::bench::{divergence, hold};
use crate::calibrate::Sequence;
use crate::stages::{Matrix, Whole};

/// GDDR bytes of a `[k, n]` matrix in `format`.
pub fn bytes([k, n]: [usize; 2], format: BfpFormat) -> u64 {
    let slot = match format {
        BfpFormat::Bfp8 => TileFormat::BFP8.slot_bytes(),
        BfpFormat::Bfp4 => TileFormat::BFP4.slot_bytes(),
        BfpFormat::Bfp2 => TileFormat::BFP2.slot_bytes(),
    };
    (k.div_ceil(32) * n.div_ceil(32)) as u64 * slot
}

/// What one stored matrix costs in each format.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Unit {
    /// Its path in the model as inference holds it.
    pub name: String,
    /// BFP8, BFP4, BFP2.
    pub bytes: [u64; 3],
    /// The KL divergence each adds alone, over BFP8's.
    pub cost: [f64; 3],
}

pub(crate) const ORDER: [BfpFormat; 3] = [BfpFormat::Bfp8, BfpFormat::Bfp4, BfpFormat::Bfp2];

/// The matrices of `matrices` by the stored matrix they are part of, in model order.
pub fn stored(matrices: &[Matrix]) -> Vec<(String, Vec<&Matrix>)> {
    let mut out: Vec<(String, Vec<&Matrix>)> = Vec::new();
    for m in matrices {
        match out.iter_mut().find(|(name, _)| *name == m.stored) {
            Some((_, parts)) => parts.push(m),
            None => out.push((m.stored.clone(), vec![m])),
        }
    }
    out
}

/// Every stored matrix's cost over `text`.
pub fn sensitivity<M: Whole>(
    model: &M,
    bank: &Bank,
    text: &[Sequence],
) -> Result<Vec<Unit>, String> {
    let matrices = model.matrices();
    let values = |t: Tensor<Flex, 2>| t.into_data().to_vec::<f32>().expect("F32 logits");
    let want: Vec<Vec<f32>> = text
        .par_iter()
        .map(|s| values(model.run(&s.tokens)))
        .collect();
    let base = hold(model, &matrices, bank, |_| {
        Some((BfpFormat::Bfp8, Method::Gptq))
    })?;
    // What enters each layer of the BFP8 model: a change to layer `l` leaves it as it is.
    let mut entering: Vec<Vec<Tensor<Flex, 3>>> =
        vec![text.iter().map(|s| base.embed(&s.tokens)).collect()];
    for l in 0..base.depth() {
        let next = entering[l]
            .par_iter()
            .map(|x| base.layer(l, x.clone()).0)
            .collect();
        entering.push(next);
    }
    let kl = |m: &M, from: usize| -> f64 {
        let sums: Vec<f64> = entering[from]
            .par_iter()
            .zip(&want)
            .zip(text)
            .map(|((x, want), s)| {
                let x = (from..m.depth()).fold(x.clone(), |x, l| m.layer(l, x).0);
                let got = values(m.logits(x));
                let vocab = got.len() / s.tokens.len();
                // Without the first position, as `bench` ranks.
                got.chunks(vocab)
                    .zip(want.chunks(vocab))
                    .skip(1)
                    .map(|(q, p)| divergence(p, q, 0).0)
                    .sum()
            })
            .collect();
        let positions: usize = text.iter().map(|s| s.tokens.len() - 1).sum();
        sums.iter().sum::<f64>() / positions as f64
    };
    let least = kl(&base, base.depth());
    stored(&matrices)
        .into_iter()
        .map(|(name, parts)| {
            let mut unit = Unit {
                name,
                bytes: [0; 3],
                cost: [0.0; 3],
            };
            for (i, f) in ORDER.into_iter().enumerate() {
                let size = |m: &&Matrix| bytes(model.weight(&m.name).dims(), f);
                unit.bytes[i] = parts.iter().map(size).sum();
                if i > 0 {
                    let wanted: Vec<_> = parts.iter().map(|&m| (m, f)).collect();
                    let changed = base.clone().with_weights(bank.load(&wanted)?);
                    unit.cost[i] = kl(&changed, parts[0].layer) - least;
                }
            }
            eprintln!("{}: {:+.5} {:+.5}", unit.name, unit.cost[1], unit.cost[2]);
            Ok(unit)
        })
        .collect()
}

/// A mix of formats: each stored matrix's, with its bytes and the cost predicted for it.
#[derive(Clone, Debug)]
pub struct Mix {
    pub formats: BTreeMap<String, BfpFormat>,
    pub bytes: u64,
    pub predicted: f64,
}

/// The mixes from all BFP8 down, one step apart, the cheapest byte saved first.
pub fn frontier(units: &[Unit]) -> Vec<Mix> {
    struct Step {
        unit: usize,
        to: usize,
        cost: f64,
        saved: u64,
    }
    let mut steps = Vec::new();
    for (unit, u) in units.iter().enumerate() {
        // Noise can make a coarser format look better than BFP8, or than the one above it.
        let four = u.cost[1].max(0.0);
        let two = u.cost[2].max(four);
        let (to_four, to_two) = (u.bytes[0] - u.bytes[1], u.bytes[1] - u.bytes[2]);
        let whole = to_four + to_two;
        // BFP4 only where it lies under the line from BFP8 to BFP2, so a unit's steps are in order.
        if four * whole as f64 <= two * to_four as f64 {
            steps.push(Step {
                unit,
                to: 1,
                cost: four,
                saved: to_four,
            });
            steps.push(Step {
                unit,
                to: 2,
                cost: two - four,
                saved: to_two,
            });
        } else {
            steps.push(Step {
                unit,
                to: 2,
                cost: two,
                saved: whole,
            });
        }
    }
    steps.sort_by(|a, b| {
        (a.cost / a.saved as f64)
            .total_cmp(&(b.cost / b.saved as f64))
            .then((a.to, a.unit).cmp(&(b.to, b.unit)))
    });
    let mut mix = Mix {
        formats: units.iter().map(|u| (u.name.clone(), ORDER[0])).collect(),
        bytes: units.iter().map(|u| u.bytes[0]).sum(),
        predicted: 0.0,
    };
    let mut out = vec![mix.clone()];
    for s in steps {
        mix.formats.insert(units[s.unit].name.clone(), ORDER[s.to]);
        mix.bytes -= s.saved;
        mix.predicted += s.cost;
        out.push(mix.clone());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(name: &str, cost: [f64; 3]) -> Unit {
        Unit {
            name: name.into(),
            bytes: [1088, 576, 320],
            cost,
        }
    }

    #[test]
    fn the_cheapest_bytes_go_first_and_a_unit_never_goes_back_up() {
        let units = [
            unit("robust", [0.0, 0.001, 0.004]),
            unit("fragile", [0.0, 0.5, 9.0]),
            // BFP4 is no better than BFP2 here: straight there.
            unit("flat", [0.0, 0.01, 0.01]),
            unit("noisy", [0.0, -0.002, 0.3]),
        ];
        let mixes = frontier(&units);
        let first = &mixes[0];
        assert!(first.formats.values().all(|f| *f == BfpFormat::Bfp8));
        assert_eq!(first.bytes, 4 * 1088);
        assert_eq!(mixes[1].formats["noisy"], BfpFormat::Bfp4);
        assert_eq!(mixes[2].formats["robust"], BfpFormat::Bfp4);
        assert!(mixes.iter().all(|m| m.formats["flat"] != BfpFormat::Bfp4));
        let last = mixes.last().unwrap();
        assert_eq!(last.bytes, 4 * 320);
        assert!((last.predicted - (0.004 + 9.0 + 0.01 + 0.3)).abs() < 1e-12);
        for w in mixes.windows(2) {
            assert!(w[1].bytes < w[0].bytes && w[1].predicted >= w[0].predicted);
            for (name, f) in &w[1].formats {
                assert!(bytes([32, 32], *f) <= bytes([32, 32], w[0].formats[name]));
            }
        }
    }

    #[test]
    fn a_matrix_takes_whole_slots() {
        assert_eq!(bytes([33, 64], BfpFormat::Bfp4), 4 * 576);
        assert_eq!(bytes([32, 32], BfpFormat::Bfp2), 320);
    }
}
