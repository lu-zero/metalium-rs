//! The period of a capture: the ops that repeat every layer.

use std::fmt::Write as _;

use crate::trace::Capture;

/// Each op's signature: its label, its first list's name and its entries on each unit, sections
/// included -- equal for the same op of two layers ([`period`]).
pub(crate) fn signatures(c: &Capture) -> Vec<String> {
    let calls: Vec<crate::trace::CallIndex> =
        c.units.iter().map(crate::trace::CallIndex::of).collect();
    signatures_with_calls(c, &calls)
}

pub(super) fn signatures_with_calls(c: &Capture, calls: &[crate::trace::CallIndex]) -> Vec<String> {
    crate::barriers::parallel_map(&c.ops, |op| {
        let mut s =
            String::with_capacity(op.label.len() + op.what.len() + op.entries.len() * 5 + 4);
        let _ = write!(s, "{}|{}|[", op.label, op.what);
        for (i, (r, calls)) in op.entries.iter().zip(calls).enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            let _ = write!(s, "{}", r.len() as u64 + calls.sections_in(r));
        }
        s.push(']');
        s
    })
}

/// Where a graph's ops repeat: every `p` ops, `repeats` times from op `start`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Period {
    pub p: usize,
    pub start: usize,
    pub repeats: usize,
    /// How many ops equal the op `p` later, in the whole graph.
    pub matches: usize,
}

impl Period {
    /// The ops it covers.
    pub fn span(&self) -> std::ops::Range<usize> {
        self.start..self.start + self.p * self.repeats
    }

    /// Op `k`'s place in a repeat, if `k` is in one.
    pub fn phase(&self, k: usize) -> Option<usize> {
        self.span().contains(&k).then(|| (k - self.start) % self.p)
    }
}

/// The period at which `signatures` repeat most (the shortest of equals), and the longest run of
/// whole repeats at it; `None` for fewer than two repeats.
pub fn period(signatures: &[impl PartialEq]) -> Option<Period> {
    let n = signatures.len();
    let matches = |p: usize| {
        signatures[..n - p]
            .iter()
            .zip(&signatures[p..])
            .filter(|(a, b)| a == b)
            .count()
    };
    let p = (1..n / 2).max_by_key(|&p| (matches(p), std::cmp::Reverse(p)))?;
    let m = matches(p);
    if m == 0 {
        return None;
    }
    // The longest run of ops each equal to the one `p` later: `a..b` repeat into `a + p..b + p`.
    let (mut best, mut run) = ((0, 0), None);
    for k in 0..=n - p {
        let equal = k < n - p && signatures[k] == signatures[k + p];
        match (equal, run) {
            (true, None) => run = Some(k),
            (false, Some(a)) => {
                if k - a > best.1 - best.0 {
                    best = (a, k);
                }
                run = None;
            }
            _ => {}
        }
    }
    let (a, b) = best;
    let repeats = (b + p - a) / p;
    (repeats >= 2).then_some(Period {
        p,
        start: a,
        repeats,
        matches: m,
    })
}

/// [`period`], interning each distinct signature to a `u32` ID first so the lag scan compares
/// `u32`s instead of long strings.
pub(super) fn period_hashed<T: Eq + std::hash::Hash>(signatures: &[T]) -> Option<Period> {
    let mut intern: std::collections::HashMap<&T, u32> =
        std::collections::HashMap::with_capacity(signatures.len());
    let ids: Vec<u32> = signatures
        .iter()
        .map(|s| {
            let next = u32::try_from(intern.len()).expect("signature count fits in u32");
            *intern.entry(s).or_insert(next)
        })
        .collect();
    period(&ids)
}
