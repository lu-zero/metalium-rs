//! How much of a draft would have been accepted over tokens already known
//! (`crates/tt-models/src/glimmer/README.md`): the rounds of speculative decoding ([`crate::speculative`])
//! replayed over a transcript, without running the target again.
//!
//! **Greedy.** The transcript is the target's own greedy continuation, so a round's accepted drafts
//! are the longest prefix that equals it, and the next round starts after the accepted ones and the
//! bonus, as in a real run: [`replay`] with [`agreeing`] is exact.
//!
//! **Sampling.** Draft and target are distributions, `q` (over the draft's candidates) and `p`, and
//! drafted token `x` is accepted with probability `min(1, p(x) / q(x))`, the first refused place
//! being drawn from `max(p - q, 0)` normalised (`_rejection_sample` of `z-lab/dflash`'s
//! `dflash/model.py`). Two figures follow:
//!
//! * A place whose prefix was accepted accepts with probability `sum_x min(p(x), q(x))`
//!   ([`overlap`]). Taken along one given prefix, the products of these are the expected number of
//!   accepted drafts **if** every other prefix the draft could have drawn did as well: an estimate.
//! * Over a transcript itself sampled from `p`, exactly: whatever the draft, the place's output is
//!   distributed as `p`, and `x` came from an accepted draft with probability
//!   `min(p(x), q(x)) / p(x)` ([`kept`]). A walk that draws each place so has the law of a real run
//!   that wrote this transcript.

/// One round of a walk over a transcript.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Round {
    /// The anchor's index in the transcript (the tokens before it are committed).
    pub at: usize,
    /// Drafts accepted; the round commits one more.
    pub accepted: usize,
    /// The transcript holds every place the round drafted. A round the end cuts short can only
    /// count what is there, so a mean is taken over whole rounds.
    pub whole: bool,
}

/// `walks` walks over a transcript of `len` tokens, `prompt` of them given: a round at `at` drafts
/// the `k` tokens after the token there, `accept(walk, at, draft)` says how many of them (at most
/// the transcript's rest) it keeps, and the walk's next round starts after those and one more.
/// `propose(at)` is called once a distinct `at`, ascending, whatever walks start a round there.
pub fn replay<P>(
    prompt: usize,
    len: usize,
    k: usize,
    walks: usize,
    mut propose: impl FnMut(usize) -> P,
    mut accept: impl FnMut(usize, usize, &P) -> usize,
) -> Vec<Vec<Round>> {
    assert!(prompt >= 1 && prompt < len && k >= 1);
    let mut next = vec![prompt; walks];
    let mut rounds = vec![Vec::new(); walks];
    // A round needs an anchor and a token after it to judge.
    while let Some(at) = next.iter().copied().filter(|n| n + 1 < len).min() {
        let draft = propose(at);
        for walk in 0..walks {
            if next[walk] != at {
                continue;
            }
            let accepted = accept(walk, at, &draft);
            assert!(accepted <= k.min(len - at - 1), "{accepted} of {k} at {at}");
            rounds[walk].push(Round {
                at,
                accepted,
                whole: at + k < len,
            });
            next[walk] = at + accepted + 1;
        }
    }
    rounds
}

/// The longest prefix of `drafts` that `truth` starts with.
pub fn agreeing(drafts: &[i32], truth: &[i32]) -> usize {
    drafts.iter().zip(truth).take_while(|(d, t)| d == t).count()
}

/// The mean of `accepted + 1` over `rounds`' whole ones: tokens a target pass.
pub fn tokens_a_round(rounds: &[Round]) -> Option<f64> {
    let whole: Vec<usize> = whole(rounds).collect();
    (!whole.is_empty())
        .then(|| whole.iter().map(|a| a + 1).sum::<usize>() as f64 / whole.len() as f64)
}

/// How many of `rounds`' whole ones accepted each of `0..=k` drafts.
pub fn histogram(rounds: &[Round], k: usize) -> Vec<usize> {
    let mut of = vec![0; k + 1];
    for a in whole(rounds) {
        of[a] += 1;
    }
    of
}

fn whole(rounds: &[Round]) -> impl Iterator<Item = usize> + '_ {
    rounds.iter().filter(|r| r.whole).map(|r| r.accepted)
}

/// How the target's tokens are drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
}

fn softmax(scores: impl Iterator<Item = f64> + Clone) -> Vec<f64> {
    let max = scores.clone().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = scores.map(|s| (s - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.into_iter().map(|x| x / sum).collect()
}

impl Sampling {
    /// The target's distribution, given its likeliest tokens and their logits, likeliest first
    /// (`top_k` of them at least): the `top_k` first, their softmax at the temperature, then of those
    /// the shortest run whose probabilities before each token sum to less than `top_p`, normalised.
    pub fn target(&self, likeliest: &[(i32, f32)]) -> Law {
        assert!(self.top_k >= 1 && likeliest.len() >= self.top_k);
        assert!(likeliest.windows(2).all(|w| w[0].1 >= w[1].1), "in order");
        let top = &likeliest[..self.top_k];
        let p = softmax(top.iter().map(|&(_, l)| l as f64 / self.temperature));
        let mut before = 0.0;
        let kept: Law = top
            .iter()
            .zip(p)
            .take_while(|&(_, p)| {
                let keep = before < self.top_p;
                before += p;
                keep
            })
            .map(|(&(id, _), p)| (id, p))
            .collect();
        let sum: f64 = kept.iter().map(|&(_, p)| p).sum();
        kept.into_iter().map(|(id, p)| (id, p / sum)).collect()
    }

    /// The draft's: the softmax of its candidates' scores at the temperature, neither `top_k` nor
    /// `top_p` applied to it.
    pub fn draft(&self, candidates: &[i32], scores: &[f32]) -> Law {
        assert_eq!(candidates.len(), scores.len());
        let q = softmax(scores.iter().map(|&s| s as f64 / self.temperature));
        candidates.iter().copied().zip(q).collect()
    }
}

/// The next draw of a splitmix64 generator, uniform in `[0, 1)`: walks are repeatable by seed.
pub fn splitmix(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

fn mass(of: &[(i32, f64)], token: i32) -> f64 {
    of.iter()
        .find(|&&(id, _)| id == token)
        .map_or(0.0, |&(_, p)| p)
}

/// The probability that a place accepts its draft: `sum_x min(p(x), q(x))`.
pub fn overlap(p: &[(i32, f64)], q: &[(i32, f64)]) -> f64 {
    q.iter().map(|&(id, q)| q.min(mass(p, id))).sum()
}

/// The probability that `token`, written at a place, came from an accepted draft:
/// `min(1, q(token) / p(token))`; `None` when the target could not have written it.
pub fn kept(p: &[(i32, f64)], q: &[(i32, f64)], token: i32) -> Option<f64> {
    let p = mass(p, token);
    (p > 0.0).then(|| (mass(q, token) / p).min(1.0))
}

/// A distribution over tokens: those of positive probability, and theirs.
pub type Law = Vec<(i32, f64)>;

/// The expected number of accepted drafts of a round, estimated along the transcript: `truth` is what
/// follows the anchor, `p(i)` the target's law of place `i` after the places of `truth` before it, and
/// `q(i, before)` the draft's after the token `before` (none for the first place), `None` when the
/// draft cannot have drawn that token, which ends the sum. See the module's text for what it assumes.
pub fn expected(
    places: usize,
    truth: &[i32],
    p: impl Fn(usize) -> Law,
    q: impl Fn(usize, Option<i32>) -> Option<Law>,
) -> f64 {
    let (mut all_so_far, mut sum) = (1.0, 0.0);
    for i in 0..places.min(truth.len()) {
        let before = i.checked_sub(1).map(|b| truth[b]);
        let Some(q) = q(i, before) else { break };
        all_so_far *= overlap(&p(i), &q);
        sum += all_so_far;
    }
    sum
}

/// How many drafts the round that wrote `truth` accepted, drawn from its law given `truth`
/// ([`kept`] a place, until one is refused); `p`, `q` as for [`expected`], `uniform` draws from
/// `[0, 1)`. The second value is true when the walk ended at a token `p` cannot have written (a
/// transcript of another target, or of its rounding).
pub fn drawn(
    places: usize,
    truth: &[i32],
    p: impl Fn(usize) -> Law,
    q: impl Fn(usize, Option<i32>) -> Option<Law>,
    mut uniform: impl FnMut() -> f64,
) -> (usize, bool) {
    let places = places.min(truth.len());
    for i in 0..places {
        let before = i.checked_sub(1).map(|b| truth[b]);
        let q = q(i, before).expect("an accepted token was a candidate");
        match kept(&p(i), &q, truth[i]) {
            None => return (i, true),
            Some(share) if uniform() < share => {}
            Some(_) => return (i, false),
        }
    }
    (places, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speculative::{speculate, Drafter, Extended, Verifier};

    const F: fn(i32) -> i32 = |t| (t * 7 + 3) % 101;

    struct Rule(Vec<i32>);

    impl Verifier for Rule {
        type Features = ();
        fn len(&self) -> usize {
            self.0.len()
        }
        fn extend(&mut self, tokens: &[i32]) -> Extended<()> {
            self.0.extend_from_slice(tokens);
            Extended {
                next: tokens.iter().map(|&t| F(t)).collect(),
                features: (),
            }
        }
        fn rollback(&mut self, len: usize) {
            self.0.truncate(len);
        }
    }

    /// Right for a number of places that differs from round to round.
    struct Uneven;

    impl Uneven {
        fn draft(anchor: i32, position: usize, k: usize) -> Vec<i32> {
            let right = (splitmix(&mut (position as u64)) * (k + 1) as f64) as usize;
            let mut t = anchor;
            (0..k)
                .map(|i| {
                    t = F(t);
                    if i == right {
                        (t + 1) % 101
                    } else {
                        t
                    }
                })
                .collect()
        }
    }

    impl Drafter<()> for Uneven {
        fn commit(&mut self, _: &(), _: usize) {}
        fn propose(&mut self, anchor: i32, position: usize, k: usize) -> Vec<i32> {
            Self::draft(anchor, position, k)
        }
    }

    /// Replaying the drafts over the greedy tokens gives the rounds a real run had, though every
    /// token after a round's first wrong draft is right again (a count of agreeing places, instead of
    /// a prefix, would differ).
    #[test]
    fn a_replay_has_the_rounds_of_the_run() {
        let prompt = [5, 9, 2];
        for k in [1, 3, 7] {
            let run = speculate(&mut Rule(Vec::new()), &mut Uneven, &prompt, 200, k);
            let mut ids = prompt.to_vec();
            ids.extend(&run.tokens);
            let rounds = replay(
                prompt.len(),
                ids.len(),
                k,
                1,
                |at| Uneven::draft(ids[at], at, k),
                |_, at, d| agreeing(d, &ids[at + 1..]),
            )
            .remove(0);
            let whole: Vec<usize> = rounds
                .iter()
                .filter(|r| r.whole)
                .map(|r| r.accepted)
                .collect();
            assert!(whole.len() > 20);
            assert_eq!(whole, run.accepted[..whole.len()], "k {k}");
            assert!(whole.iter().any(|&a| a != whole[0]), "uneven");
            assert_eq!(histogram(&rounds, k).iter().sum::<usize>(), whole.len());
        }
    }

    const S: Sampling = Sampling {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 4,
    };

    #[test]
    fn the_target_keeps_the_token_that_crosses_top_p() {
        // Probabilities 0.5, 0.3, 0.16, 0.04 of the four likeliest; the fifth is past `top_k`.
        let l = |p: f64| p.ln() as f32;
        let likeliest = [
            (7, l(0.5)),
            (3, l(0.3)),
            (9, l(0.16)),
            (1, l(0.04)),
            (2, l(0.03)),
        ];
        let p = S.target(&likeliest);
        assert_eq!(p.iter().map(|x| x.0).collect::<Vec<_>>(), [7, 3, 9]);
        for (got, want) in p.iter().zip([0.5 / 0.96, 0.3 / 0.96, 0.16 / 0.96]) {
            // The logits are F32: relative 2^-24 of numbers below 4, exponentiated.
            assert!((got.1 - want).abs() < 1e-6, "{p:?}");
        }
    }

    /// Enumerated: a draft drawn from `q`, accepted with `min(1, p / q)`, else redrawn from
    /// `max(p - q, 0)`, writes `p`; it accepts with probability [`overlap`]; and of the times it
    /// writes `x`, it accepted [`kept`] of them.
    #[test]
    fn the_rejection_rule_writes_the_target() {
        let p = [(0, 0.5), (1, 0.3), (2, 0.2)];
        let q = [(0, 0.2), (1, 0.6), (3, 0.2)];
        let accepted = |x: i32| mass(&q, x) * (mass(&p, x) / mass(&q, x).max(1e-300)).min(1.0);
        let accepts: f64 = (0..4).map(accepted).sum();
        assert!((accepts - overlap(&p, &q)).abs() < 1e-15);
        assert!((accepts - 0.5).abs() < 1e-15);
        let residual = |x: i32| (mass(&p, x) - mass(&q, x)).max(0.0);
        let total: f64 = (0..4).map(residual).sum();
        for x in 0..4 {
            let written = accepted(x) + (1.0 - accepts) * residual(x) / total;
            assert!((written - mass(&p, x)).abs() < 1e-15, "{x}");
            match kept(&p, &q, x) {
                Some(share) => assert!((share - accepted(x) / written).abs() < 1e-15, "{x}"),
                None => assert_eq!(x, 3),
            }
        }
    }

    /// Over a target and a draft that do not depend on the tokens before, the estimate is the
    /// expectation, `sum_j overlap^j`, and the drawn walks average to it over transcripts the target
    /// writes. A draft that cannot follow the transcript ends both.
    #[test]
    fn the_drawn_walks_average_to_the_expectation() {
        let p = vec![(0, 0.5), (1, 0.3), (2, 0.2)];
        let q = vec![(0, 0.2), (1, 0.6), (3, 0.2)];
        let k = 4;
        // `overlap` is 0.5.
        let exact = 0.5 + 0.25 + 0.125 + 0.0625;
        let law = |i: usize, before: Option<i32>| {
            assert_eq!(i == 0, before.is_none());
            Some(q.clone())
        };
        let got = expected(k, &[0, 0, 0, 0], |_| p.clone(), law);
        assert!((got - exact).abs() < 1e-15);

        let mut state = 5u64;
        let mut uniform = move || splitmix(&mut state);
        let n = 40_000;
        let mut sum = 0;
        for _ in 0..n {
            let truth: Vec<i32> = (0..k)
                .map(|_| match uniform() {
                    u if u < 0.5 => 0,
                    u if u < 0.8 => 1,
                    _ => 2,
                })
                .collect();
            let (accepted, foreign) = drawn(k, &truth, |_| p.clone(), law, &mut uniform);
            assert!(!foreign);
            sum += accepted;
        }
        // The count's variance is below 4^2 / 4; five standard errors.
        let mean = sum as f64 / n as f64;
        assert!(
            (mean - exact).abs() < 5.0 * 2.0 / (n as f64).sqrt(),
            "{mean}"
        );

        let ends = |_: usize, before: Option<i32>| (before != Some(2)).then(|| q.clone());
        assert!((expected(k, &[0, 2, 0, 0], |_| p.clone(), ends) - 0.75).abs() < 1e-15);
        let (accepted, foreign) = drawn(k, &[1, 3, 0, 0], |_| p.clone(), law, || 0.0);
        assert_eq!((accepted, foreign), (1, true), "p never writes 3");
    }
}
