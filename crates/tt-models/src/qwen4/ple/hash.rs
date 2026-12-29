//! The hash from token ids to table rows ([`NgramHash`]).

use super::super::Qwen4Config;

pub(super) const MASK63: u64 = (1 << 63) - 1;

pub(super) const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;

const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;

/// The seed's stride between PLE layers.
const LAYER_PRIME: u64 = 10007;

pub(super) fn splitmix64(value: u64) -> u64 {
    let v = value.wrapping_add(SPLITMIX_GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    let v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

pub(super) fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v % 2 == 0 {
        return v == 2;
    }
    let mut d = 3;
    while d * d <= v {
        if v % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

/// The hash from token ids to n-gram table rows, for one PLE layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramHash {
    /// One multiplier for each history position, `ngram` of them.
    multipliers: Vec<u64>,
    /// Each head's modulus and first row: `(ngram - 1) * heads_per_ngram` of each.
    moduli: Vec<u64>,
    offsets: Vec<u64>,
    /// The table's rows, padded.
    rows: u64,
    heads_per_ngram: usize,
    eos: u32,
    vocab: u32,
}

impl NgramHash {
    /// The hash of the `index`th PLE layer (`ple_layer_ids`' position, 0 for Qwen4-35B-A3B's only
    /// one).
    pub fn new(cfg: &Qwen4Config, index: usize) -> Self {
        let vocab = cfg.mixer.vocab as u64;
        let half = (MASK63 / vocab.max(1) / 2).max(1);
        let base = cfg.seed + LAYER_PRIME * index as u64;
        let multipliers = (0..cfg.ngram as u64)
            .map(|i| {
                2 * (splitmix64(base.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(i + 1))) % half) + 1
            })
            .collect();
        let heads = cfg.ngram_heads();
        let mut moduli = Vec::with_capacity(heads);
        let mut offsets = Vec::with_capacity(heads);
        // Global head `g` takes the `(g+1)`th prime at or after the base.
        let mut prime = cfg.ngram_vocab_base - 1;
        for _ in 0..index * heads {
            prime = next_prime(prime);
        }
        let mut total = 0;
        for _ in 0..heads {
            prime = next_prime(prime);
            moduli.push(prime);
            offsets.push(total);
            total += prime;
        }
        Self {
            multipliers,
            moduli,
            offsets,
            rows: total.div_ceil(cfg.ngram_pad) * cfg.ngram_pad,
            heads_per_ngram: cfg.heads_per_ngram,
            eos: cfg.eos,
            vocab: cfg.mixer.vocab as u32,
        }
    }

    /// The table's rows, padded.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    pub fn heads(&self) -> usize {
        self.moduli.len()
    }

    pub fn moduli(&self) -> &[u64] {
        &self.moduli
    }

    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }

    pub fn multipliers(&self) -> &[u64] {
        &self.multipliers
    }

    /// The history after `tokens` (a sequence's from its start): its last `ngram - 1`, behind
    /// EOS ids where it is shorter.
    pub fn context_after(&self, tokens: &[u32]) -> NgramContext {
        let n = self.multipliers.len() - 1;
        let mut previous = vec![self.eos; n];
        previous.extend_from_slice(tokens);
        NgramContext {
            previous: previous.split_off(previous.len() - n),
        }
    }

    /// A fresh sequence's history: `ngram - 1` EOS ids.
    pub fn context(&self) -> NgramContext {
        NgramContext {
            previous: vec![self.eos; self.multipliers.len() - 1],
        }
    }

    /// The table rows of `tokens` that follow `context` (`heads()` rows a token, token-major). The
    /// context then ends at the last of `tokens`. A token outside the vocabulary is refused by
    /// name; the hash's products are bounded only for ids below it.
    pub fn ids(&self, context: &mut NgramContext, tokens: &[u32]) -> Vec<u64> {
        let n = self.multipliers.len();
        let mut out = Vec::with_capacity(tokens.len() * self.heads());
        for &token in tokens {
            assert!(
                token < self.vocab,
                "token {token} is outside the {}-token vocabulary",
                self.vocab
            );
            // `shifted[p]`: the token `p` back, EOS once an EOS lies within `p` back.
            let mut shifted = vec![token as u64; n];
            let mut cut = false;
            for p in 1..n {
                let back = context.previous[n - 1 - p];
                cut |= back == self.eos;
                shifted[p] = if cut { self.eos } else { back } as u64;
            }
            let mut mixed = shifted[0] * self.multipliers[0];
            for order in 2..=n {
                mixed ^= shifted[order - 1] * self.multipliers[order - 1];
                let heads = (order - 2) * self.heads_per_ngram..(order - 1) * self.heads_per_ngram;
                out.extend(heads.map(|h| mixed % self.moduli[h] + self.offsets[h]));
            }
            context.previous.rotate_left(1);
            *context.previous.last_mut().unwrap() = token;
        }
        out
    }
}

fn next_prime(after: u64) -> u64 {
    let mut p = after + 1;
    while !is_prime(p) {
        p += 1;
    }
    p
}

/// One sequence's last `ngram - 1` tokens, the hash's history ([`NgramHash::ids`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramContext {
    pub(super) previous: Vec<u32>,
}
