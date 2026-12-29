//! Calibration: what the inputs of every matrix look like, a layer at a time.
//!
//! Every sequence goes through layer `l` before any goes through `l + 1`, so only one layer's
//! second moments and one hidden state a token are held, whatever the model's depth.

use std::collections::BTreeMap;
use std::path::Path;

use burn::tensor::Tensor;
use burn_flex::Flex;
use rayon::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::linalg::add_second_moment;
use crate::stages::Stages;

/// A tokenized sequence of a set `reference/calibration_set.py` wrote.
#[derive(Clone, Debug, Deserialize)]
pub struct Sequence {
    /// Where its text is from: `prose`, `chat` or `code`.
    pub source: String,
    pub tokens: Vec<i32>,
}

/// A JSONL file's sequences and the file's SHA-256.
pub fn read(path: &Path) -> Result<(Vec<Sequence>, String), String> {
    let at = |e: String| format!("{}: {e}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| at(e.to_string()))?;
    let sequences = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<Vec<Sequence>, _>>()
        .map_err(|e| at(e.to_string()))?;
    if sequences.iter().all(|s| s.tokens.is_empty()) {
        return Err(at("no tokens".into()));
    }
    Ok((sequences, digest(text.as_bytes())))
}

/// SHA-256 as lower-case hex.
pub fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A run of `window` tokens of `scored` that `sequences` also hold, if any: a set that shares text
/// with what it is judged on proves nothing.
pub fn leak(sequences: &[Sequence], scored: &[&[i32]], window: usize) -> Option<Vec<i32>> {
    let seen: std::collections::HashSet<&[i32]> = sequences
        .iter()
        .flat_map(|s| s.tokens.windows(window))
        .collect();
    scored
        .iter()
        .flat_map(|s| s.windows(window))
        .find(|w| seen.contains(w))
        .map(<[i32]>::to_vec)
}

/// `X^T X` over the inputs of one site, lower triangle, and their width.
pub struct Moment {
    pub width: usize,
    pub tokens: usize,
    pub sum: Vec<f32>,
}

/// Input rows added to a second moment at once: each addition passes over all of it.
const ROWS: usize = 4096;

/// Where a model's layers run while it is calibrated.
pub trait Activations {
    /// Runs layer `index` over every sequence of `hidden`, `[1, t, hidden]` each, leaving its outputs
    /// there, and gives its sites' [`Moment`]s.
    fn layer(
        &mut self,
        index: usize,
        hidden: &mut [Tensor<Flex, 3>],
    ) -> Result<BTreeMap<String, Moment>, String>;
}

/// [`Activations`] on the host.
pub struct Host<'a, M>(pub &'a M);

impl<M: Stages> Activations for Host<'_, M> {
    fn layer(
        &mut self,
        index: usize,
        hidden: &mut [Tensor<Flex, 3>],
    ) -> Result<BTreeMap<String, Moment>, String> {
        let mut moments: BTreeMap<String, Moment> = BTreeMap::new();
        let mut waiting: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        // Sequences side by side, their inputs added in order, so the sums do not depend on it.
        for some in hidden.chunks_mut(rayon::current_num_threads()) {
            let seen: Vec<_> = some
                .par_iter_mut()
                .map(|x| {
                    let (y, sites) = self.0.layer(index, x.clone());
                    *x = y;
                    sites
                })
                .collect();
            for (site, t) in seen.into_iter().flatten() {
                let [n, t_, width] = t.dims();
                let values = t.into_data().to_vec::<f32>().expect("F32 activations");
                let m = moments.entry(site.clone()).or_insert_with(|| Moment {
                    width,
                    tokens: 0,
                    sum: vec![0.0; width * width],
                });
                m.tokens += n * t_;
                let rows = waiting.entry(site).or_default();
                rows.extend_from_slice(&values);
                if rows.len() >= ROWS * width {
                    add_second_moment(rows, width, &mut m.sum);
                    rows.clear();
                }
            }
        }
        for (site, rows) in &waiting {
            if let Some(m) = moments.get_mut(site) {
                add_second_moment(rows, m.width, &mut m.sum);
            }
        }
        Ok(moments)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shared_run_of_tokens_is_a_leak() {
        let s = |tokens: &[i32]| Sequence {
            source: "chat".into(),
            tokens: tokens.to_vec(),
        };
        let set = [s(&[1, 2, 3, 4, 5]), s(&[9, 8])];
        assert_eq!(leak(&set, &[&[7, 3, 4, 5, 6]], 3), Some(vec![3, 4, 5]));
        assert_eq!(leak(&set, &[&[7, 4, 5, 6]], 3), None);
    }
}
