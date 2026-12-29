//! What a mix of formats costs a model, against its own F32 self on the host.
//!
//! Two sets are scored. The **prompt set** is the performance contract's gate (ADR 0008,
//! `tt_models::prompt_sets`): top-1 and top-5 against HuggingFace, and the logits' correlation. It
//! is short, so one position is 0.4 points; the **held-out set** (text the calibration never saw)
//! ranks formats by the KL divergence of every next-token distribution, which moves long before a
//! top-1 does. A text's first position is scored apart: it predicts from one token, which no prompt
//! asks for, and it is where a model may hold activations a thousand times the others', so that one
//! position in hundreds can outweigh the rest.
//!
//! Matrices only: activations and the cache stay F32, which the contract rounds to BF16 at a cost
//! far below any BFP4 weight's (`step269_performance_contract`).

use std::collections::{BTreeMap, HashMap};

use burn::tensor::Tensor;
use burn_flex::Flex;
use rayon::prelude::*;
use serde::Serialize;
use tt_layout::bfp::BfpFormat;
use tt_models::prompt_sets::{agreement, pearson, Agreement, Case};
use tt_models::quant::Kept;

use crate::bank::{format_name, rounded, tensor, Bank, Method};
use crate::calibrate::Sequence;
use crate::stages::{Matrix, Whole};

/// How one matrix is held: `None` as the checkpoint has it (BF16).
pub type Held = Option<(BfpFormat, Method)>;

pub fn held_name(held: Held) -> String {
    match held {
        None => "bf16".into(),
        Some((f, m)) => format!("{}/{}", format_name(f), m.name()),
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Drift {
    pub positions: usize,
    /// Mean KL divergence from the F32 model's next-token distribution, in nats.
    pub kl: f64,
    /// The share of positions whose top-1 is the F32 model's.
    pub top1: f64,
    /// Mean correlation of a position's logits with the F32 model's.
    pub pcc: f64,
    /// The rise in the text's own cross entropy, in nats a token.
    pub loss: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Score {
    pub prompt_top1: f64,
    pub prompt_top5: f64,
    pub prompt_pcc: f64,
    pub prompt_pcc_least: f64,
    /// Without each text's first position.
    pub held_out: Drift,
    /// The first positions.
    pub first: Drift,
    /// `held_out` by the text's source.
    pub sources: BTreeMap<String, Drift>,
}

impl Score {
    /// What a goal is asked of.
    pub fn kept(&self) -> Kept {
        let d = &self.held_out;
        Kept {
            positions: d.positions,
            pcc: d.pcc,
            top1: d.top1,
            kl: d.kl,
        }
    }
}

type Logits = Vec<Vec<Vec<f32>>>;

/// The two sets and the F32 model's logits over them.
pub struct Judge<'a> {
    cases: &'a [Case],
    held_out: &'a [Sequence],
    prompts: Logits,
    texts: Vec<Vec<f32>>,
}

fn rows(t: Tensor<Flex, 2>) -> (Vec<f32>, usize) {
    let vocab = t.dims()[1];
    (t.into_data().to_vec::<f32>().expect("F32 logits"), vocab)
}

/// The logits that predict each continuation token, the continuation fed (one causal pass).
fn forced<M: Whole>(model: &M, case: &Case) -> Vec<Vec<f32>> {
    let fed = &case.continuation[..case.continuation.len() - 1];
    let tokens: Vec<i32> = case.prompt.iter().chain(fed).copied().collect();
    let (v, vocab) = rows(model.run(&tokens));
    v.chunks(vocab)
        .skip(case.prompt.len() - 1)
        .map(<[f32]>::to_vec)
        .collect()
}

/// The KL divergence of `q` from `p`, given as logits, and the loss of `next` under each.
pub fn divergence(p: &[f32], q: &[f32], next: usize) -> (f64, f64, f64) {
    let log_sum = |v: &[f32]| {
        let most = v.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x)) as f64;
        most + v.iter().map(|&x| (x as f64 - most).exp()).sum::<f64>().ln()
    };
    let (sp, sq) = (log_sum(p), log_sum(q));
    let kl = p
        .iter()
        .zip(q)
        .map(|(&a, &b)| {
            let (a, b) = (a as f64 - sp, b as f64 - sq);
            a.exp() * (a - b)
        })
        .sum();
    (kl, sp - p[next] as f64, sq - q[next] as f64)
}

impl<'a> Judge<'a> {
    pub fn new<M: Whole>(model: &M, cases: &'a [Case], held_out: &'a [Sequence]) -> Self {
        Self {
            cases,
            held_out,
            prompts: cases.par_iter().map(|c| forced(model, c)).collect(),
            texts: held_out
                .par_iter()
                .map(|s| rows(model.run(&s.tokens)).0)
                .collect(),
        }
    }

    pub fn score<M: Whole>(&self, model: &M) -> Score {
        let got: Logits = self.cases.par_iter().map(|c| forced(model, c)).collect();
        let Agreement {
            top1,
            top5,
            pcc_mean,
            pcc_min,
            ..
        } = agreement(self.cases, &got, &self.prompts);
        let mut sums: BTreeMap<String, Drift> = BTreeMap::new();
        let mut first = Drift::default();
        let texts: Vec<(Vec<f32>, usize)> = self
            .held_out
            .par_iter()
            .map(|s| rows(model.run(&s.tokens)))
            .collect();
        for ((s, want), (got, vocab)) in self.held_out.iter().zip(&self.texts).zip(texts) {
            // The last position predicts a token the text does not have.
            let each: Vec<([f64; 4], bool)> = s.tokens[1..]
                .par_iter()
                .enumerate()
                .map(|(i, &next)| {
                    let (p, q) = (&want[i * vocab..][..vocab], &got[i * vocab..][..vocab]);
                    let (kl, a, b) = divergence(p, q, next as usize);
                    let most =
                        |v: &[f32]| (0..vocab).fold(0, |m, i| if v[i] > v[m] { i } else { m });
                    ([kl, a, b, pearson(p, q)], most(p) == most(q))
                })
                .collect();
            let rest = sums.entry(s.source.clone()).or_default();
            for (at, ([kl, before, after, pcc], same)) in each.into_iter().enumerate() {
                let d = if at == 0 { &mut first } else { &mut *rest };
                d.positions += 1;
                d.kl += kl;
                d.pcc += pcc;
                d.top1 += f64::from(u8::from(same));
                d.loss += after - before;
            }
        }
        let mean = |d: Drift| {
            let n = d.positions.max(1) as f64;
            Drift {
                kl: d.kl / n,
                pcc: d.pcc / n,
                top1: d.top1 / n,
                loss: d.loss / n,
                ..d
            }
        };
        let all = sums.values().fold(Drift::default(), |a, d| Drift {
            positions: a.positions + d.positions,
            kl: a.kl + d.kl,
            pcc: a.pcc + d.pcc,
            top1: a.top1 + d.top1,
            loss: a.loss + d.loss,
        });
        Score {
            prompt_top1: top1,
            prompt_top5: top5,
            prompt_pcc: pcc_mean,
            prompt_pcc_least: pcc_min,
            held_out: mean(all),
            first: mean(first),
            sources: sums.into_iter().map(|(k, d)| (k, mean(d))).collect(),
        }
    }
}

/// `model` with every matrix held as `held` says.
pub fn hold<M: Whole>(
    model: &M,
    matrices: &[Matrix],
    bank: &Bank,
    held: impl Fn(&Matrix) -> Held,
) -> Result<M, String> {
    let mut stored = Vec::new();
    let mut weights = HashMap::new();
    for m in matrices {
        match held(m) {
            None => {}
            Some((f, Method::Gptq)) => stored.push((m, f)),
            Some((f, method)) => {
                let w = model.weight(&m.name);
                let dims = w.dims();
                let v = w.into_data().to_vec::<f32>().expect("an F32 matrix");
                weights.insert(
                    m.name.clone(),
                    tensor(rounded(&v, dims[1], f, method), dims),
                );
            }
        }
    }
    weights.extend(bank.load(&stored)?);
    Ok(model.clone().with_weights(weights))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_flex::FlexDevice;
    use tt_models::llama::{Llama, LlamaConfig};

    #[test]
    fn a_texts_first_position_is_scored_apart() {
        let cfg = LlamaConfig {
            hidden: 32,
            heads: 2,
            kv_heads: 2,
            head_dim: 16,
            ff: 48,
            vocab: 50,
            layers: 1,
            rope_theta: 10_000.0,
            eps: 1e-5,
            tied_head: true,
        };
        let model = Llama::<Flex>::new(&cfg, &FlexDevice);
        for name in model.parameters() {
            model.values(&name);
        }
        let text = |tokens: Vec<i32>| Sequence {
            source: "text".into(),
            tokens,
        };
        let set = [text((0..12).collect()), text((20..30).collect())];
        let mut judge = Judge::new(&model, &[], &set);
        // Another first prediction, and nothing else.
        for want in &mut judge.texts {
            want[..cfg.vocab].reverse();
        }
        let score = judge.score(&model);
        assert_eq!((score.first.positions, score.held_out.positions), (2, 18));
        assert!(score.first.kl > 0.1 && score.held_out.kl.abs() < 1e-9);
    }

    #[test]
    fn divergence_is_zero_only_between_equals_and_ignores_a_shift() {
        let p = [1.0f32, 2.0, -1.0, 0.5];
        let shifted = p.map(|x| x + 3.0);
        let (kl, a, b) = divergence(&p, &shifted, 1);
        assert!(kl.abs() < 1e-9 && (a - b).abs() < 1e-6);
        // By hand: two outcomes at 1/2 each against 1/4 and 3/4.
        let q = [0.0f32, 3f32.ln()];
        let (kl, _, b) = divergence(&[0.0, 0.0], &q, 1);
        let want = 0.5 * (0.5f64 / 0.25).ln() + 0.5 * (0.5f64 / 0.75).ln();
        assert!((kl - want).abs() < 1e-7);
        assert!((b + 0.75f64.ln()).abs() < 1e-7);
    }
}
