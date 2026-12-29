//! The accuracy a mix must keep, and the smallest mix that keeps it.
//!
//! A mix is judged whole, on text the calibration never saw, against the original model: the costs
//! its matrices have alone ([`crate::solve`]) only put the mixes in order.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tt_models::quant::Kept;

use crate::solve::Mix;

/// All of these at once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Goal {
    /// The least mean correlation of a position's logits with the original's.
    pub pcc: f64,
    /// The least share of positions whose likeliest token is the original's.
    pub top1: f64,
    /// The most divergence from the original's next-token distribution, in nats.
    pub kl: f64,
}

impl Default for Goal {
    /// The correlation the performance contract asks of a model (ADR 0008), which any lower one
    /// must be asked for by name.
    fn default() -> Self {
        Self {
            pcc: 0.995,
            top1: 0.0,
            kl: f64::INFINITY,
        }
    }
}

impl Goal {
    pub fn met(&self, kept: &Kept) -> bool {
        kept.pcc >= self.pcc && kept.top1 >= self.top1 && kept.kl <= self.kl
    }
}

impl fmt::Display for Goal {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "PCC >= {}", self.pcc)?;
        if self.top1 > 0.0 {
            write!(f, ", top-1 >= {}", self.top1)?;
        }
        if self.kl.is_finite() {
            write!(f, ", KL <= {}", self.kl)?;
        }
        Ok(())
    }
}

/// What the mixes measured so far kept, by their place in [`crate::solve::frontier`].
#[derive(Clone, Debug, Serialize, Deserialize)]
struct File {
    /// What they were measured of: another set of costs or of texts starts over.
    of: String,
    kept: BTreeMap<usize, Kept>,
}

pub struct Scores {
    path: PathBuf,
    file: File,
}

impl Scores {
    /// Those kept in `path`, if they are of `parts`: the costs the mixes come from, and the texts.
    pub fn open(path: &Path, parts: &[&[u8]]) -> Self {
        let mut hash = Sha256::new();
        for part in parts {
            hash.update((part.len() as u64).to_le_bytes());
            hash.update(part);
        }
        let of: String = (hash.finalize().iter())
            .map(|b| format!("{b:02x}"))
            .collect();
        let held = std::fs::read(path).ok();
        let held = held.and_then(|text| serde_json::from_slice::<File>(&text).ok());
        let file = held.filter(|f| f.of == of).unwrap_or(File {
            of,
            kept: BTreeMap::new(),
        });
        Self {
            path: path.to_path_buf(),
            file,
        }
    }

    pub fn kept(&self) -> &BTreeMap<usize, Kept> {
        &self.file.kept
    }

    /// Mix `at`'s score, by `measure` if it has none, which is then on disk.
    pub fn of(
        &mut self,
        at: usize,
        mixes: &[Mix],
        measure: &mut impl FnMut(&Mix) -> Result<Kept, String>,
    ) -> Result<Kept, String> {
        if let Some(kept) = self.file.kept.get(&at) {
            return Ok(*kept);
        }
        let kept = measure(&mixes[at])?;
        self.file.kept.insert(at, kept);
        let text = serde_json::to_vec_pretty(&self.file).map_err(|e| e.to_string())?;
        let written = std::fs::write(&self.path, text);
        written.map_err(|e| format!("{}: {e}", self.path.display()))?;
        Ok(kept)
    }

    /// The last mix known to meet `goal` before the first known to fail it, and that one (or one past
    /// the last mix). Mixes further on are not trusted, where a lucky one may pass again.
    fn between(&self, goal: &Goal, mixes: usize) -> (Option<usize>, usize) {
        let kept = &self.file.kept;
        let fails = kept.iter().find(|(_, k)| !goal.met(k));
        let fails = fails.map_or(mixes, |(at, _)| *at);
        (kept.range(..fails).next_back().map(|(at, _)| *at), fails)
    }

    /// The smallest mix that meets `goal`, halving what lies between one that does and one that does
    /// not. `None`: not even the first does.
    pub fn search(
        &mut self,
        goal: &Goal,
        mixes: &[Mix],
        mut measure: impl FnMut(&Mix) -> Result<Kept, String>,
    ) -> Result<Option<usize>, String> {
        for end in [0, mixes.len() - 1] {
            self.of(end, mixes, &mut measure)?;
        }
        loop {
            let (Some(meets), fails) = self.between(goal, mixes.len()) else {
                return Ok(None);
            };
            if fails - meets <= 1 {
                return Ok(Some(meets));
            }
            self.of((meets + fails) / 2, mixes, &mut measure)?;
        }
    }

    /// What [`Self::search`] would find without measuring anything: an error where it would.
    pub fn found(&self, goal: &Goal, mixes: usize) -> Result<usize, String> {
        match self.between(goal, mixes) {
            (Some(meets), fails) if fails - meets <= 1 => Ok(meets),
            (None, 0) => Err(format!("no mix meets {goal}, not even BFP8 alone")),
            _ => Err(format!("{goal} was not searched for: run solve with it")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kept(at: usize) -> Kept {
        let at = at as f64;
        Kept {
            positions: 100,
            pcc: 1.0 - 0.001 * at,
            top1: 1.0 - 0.002 * at,
            kl: 0.003 * at,
        }
    }

    fn mixes(n: usize) -> Vec<Mix> {
        (0..n)
            .map(|i| Mix {
                formats: BTreeMap::new(),
                bytes: (n - i) as u64,
                predicted: 0.0,
            })
            .collect()
    }

    /// Each limit alone and all of them at once, where the first to fail decides; few mixes are
    /// measured, none twice, and a process that starts anew measures none.
    #[test]
    fn the_smallest_mix_within_every_limit_is_found() {
        let mixes = mixes(200);
        let name = format!("tt-quant-goal-{}.json", std::process::id());
        let path = std::env::temp_dir().join(name);
        let of = |goal: Goal, path: &Path| {
            let mut scores = Scores::open(path, &[b"costs", b"texts"]);
            let mut measured = 0;
            let found = scores.search(&goal, &mixes, |m| {
                measured += 1;
                Ok(kept(200 - m.bytes as usize))
            });
            let found = found.unwrap();
            assert_eq!(scores.found(&goal, 200).ok(), found);
            (found, measured)
        };
        let any = Goal {
            pcc: -1.0,
            ..Goal::default()
        };
        let goals = [
            (Goal::default(), Some(5)),
            (Goal { pcc: 0.9795, ..any }, Some(20)),
            (Goal { top1: 0.899, ..any }, Some(50)),
            (Goal { kl: 0.1, ..any }, Some(33)),
            (
                Goal {
                    pcc: 0.9795,
                    top1: 0.979,
                    kl: 0.1,
                },
                Some(10),
            ),
            (
                Goal {
                    pcc: 0.9795,
                    top1: 0.899,
                    kl: 0.0125,
                },
                Some(4),
            ),
            (any, Some(199)),
            (Goal { pcc: 1.1, ..any }, None),
        ];
        for (goal, want) in goals {
            let _ = std::fs::remove_file(&path);
            let (found, measured) = of(goal, &path);
            assert_eq!(found, want, "{goal}");
            assert!(measured <= 11, "{measured} mixes measured for {goal}");
            assert_eq!(of(goal, &path), (want, 0));
        }
        // Not searched for, and measured of other costs.
        let scores = Scores::open(&path, &[b"costs", b"texts"]);
        assert!(scores.found(&Goal::default(), 200).is_err());
        assert!(Scores::open(&path, &[b"cost", b"stexts"]).kept().is_empty());
        std::fs::remove_file(&path).unwrap();
    }

    /// Where a mix past the first that fails passes again, the search does not go there.
    #[test]
    fn a_lucky_mix_past_a_failing_one_is_not_taken() {
        let mixes = mixes(9);
        let path = std::env::temp_dir().join(format!("tt-quant-luck-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut scores = Scores::open(&path, &[]);
        let passes = [true, true, true, false, false, true, true, false, false];
        let found = scores.search(&Goal::default(), &mixes, |m| {
            let ok = passes[9 - m.bytes as usize];
            Ok(Kept {
                pcc: if ok { 1.0 } else { 0.0 },
                ..kept(0)
            })
        });
        std::fs::remove_file(&path).unwrap();
        assert_eq!(found, Ok(Some(2)));
    }

    /// Costs read back from their file are those written, to the last bit: a run that has some of
    /// them in memory finds the scores of one that read them all, and the other way round.
    #[test]
    fn costs_read_back_are_the_costs_written() {
        let costs: Vec<f64> = (1..10_000)
            .map(|i| (i as f64).sqrt() * 1e-3 / 7.0)
            .collect();
        let text = serde_json::to_vec_pretty(&costs).unwrap();
        let read: Vec<f64> = serde_json::from_slice(&text).unwrap();
        let apart = costs.iter().zip(&read).filter(|(a, b)| a != b).count();
        assert_eq!(apart, 0, "of {}", costs.len());
    }
}
