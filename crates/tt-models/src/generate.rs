//! Generating text with any decoder whose steps have fixed shapes, eagerly or as traces.
//!
//! A decoder that implements [`FixedShapeDecoder`] gives two steps over a cache it owns, both
//! functional (the cache's state in, the new state out):
//! - a **chunk**: `c` prompt tokens from a start position, the logits of one of its rows;
//! - a **step**: one token at a position.
//!
//! The positions are tensors, so the shapes depend only on `c` and on the cache's length. The trait
//! assumes nothing about the architecture (rotary or learned positions, grouped-query or multi-head
//! attention, which norm) beyond a state of rank-4 tensors.
//!
//! [`TracedGenerator`] captures, once, as traces over one shared cache on the card
//! (`burn_tt::SharedStateTraces`), what [`Shapes`] names: a chunk of each size for each attended
//! length, and a step for each attended length. It then serves any prompt:
//! 1. a prompt is fed as chunks: the smallest size that covers it, or chunks of the largest
//!    then the smallest size that covers the rest, the last chunk padded; each chunk attends to
//!    the fewest positions that include its rows;
//! 2. each later token is a replay of the step attending to the fewest positions that include
//!    it, so a step costs the context so far, not the cache's length.
//!
//! Token ids go in and logits come out: the embedding lookup runs inside the trace, the cache
//! never leaves the card, and the host builds no op after the captures. [`generate_fixed`] runs
//! the same schedule eagerly, the reference a traced generation equals bit for bit.

use std::time::{Duration, Instant};

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor, TensorData, TensorMetadata, TensorPrimitive};
use burn_tt::{
    InputPayload, OutputPayload, SharedStateTraces, Tt, TtBackend, TtDevice, TtError, TtTensor,
};

use crate::saved::{self, PageShapes, Saved};

/// The logits a run of next-token predictions produced.
#[derive(Debug)]
pub struct Generation {
    /// Wall time of each forward pass, the prompt's first, including reading its logits back.
    pub times: Vec<Duration>,
    /// The tokens chosen (greedy), or fed (teacher-forced), after the prompt.
    pub tokens: Vec<i32>,
    /// `logits[i]` is the prediction for the position after `prompt + tokens[..i]`, `[vocab]`.
    pub logits: Vec<Vec<f32>>,
}

impl Generation {
    pub(crate) fn new(steps: usize) -> Self {
        Self {
            times: Vec::new(),
            tokens: Vec::with_capacity(steps),
            logits: Vec::with_capacity(steps),
        }
    }

    /// Run one forward pass, read its logits back and record the wall time of both.
    pub(crate) fn step<B: Backend>(&mut self, forward: impl FnOnce() -> Tensor<B, 2>) {
        let _ = self.step_with(|| Ok::<_, std::convert::Infallible>(read(forward())));
    }

    /// [`Self::step`] for a pass that reads its own logits.
    pub(crate) fn step_with<E>(
        &mut self,
        forward: impl FnOnce() -> Result<Vec<f32>, E>,
    ) -> Result<(), E> {
        let t0 = Instant::now();
        self.logits.push(forward()?);
        self.times.push(t0.elapsed());
        if std::env::var_os("TT_MODELS_TRACE").is_some() {
            eprintln!("forward {}: {:.2?}", self.times.len() - 1, t0.elapsed());
        }
        Ok(())
    }

    /// Greedy decoding: `steps` tokens, each chosen from the last logits, `forward(token)` run
    /// for each but the last (the last chosen token is not fed back).
    pub(crate) fn decode<E>(
        &mut self,
        steps: usize,
        mut forward: impl FnMut(i32, usize) -> Result<Vec<f32>, E>,
    ) -> Result<(), E> {
        for step in 0..steps {
            let next = argmax(self.logits.last().expect("one prediction per step")) as i32;
            self.tokens.push(next);
            if step + 1 < steps {
                self.step_with(|| forward(next, step))?;
            }
        }
        Ok(())
    }
}

/// The first largest logit, as `torch.argmax` chooses (and so the reference implementation's
/// greedy decoding): any NaN above every number (the first NaN), `-0` and `+0` equal. The card's
/// greedy choice is the same (`burn-tt`'s argmax, `tt_kernels::sfpu::select`).
pub(crate) fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate().skip(1) {
        let b = v[best];
        if if x.is_nan() {
            !b.is_nan()
        } else {
            !b.is_nan() && x > b
        } {
            best = i;
        }
    }
    best
}

/// How a step's next token is chosen, on the card ([`TracedGenerator::generate_tokens`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sampler {
    /// The first largest logit ([`argmax`]'s choice).
    Greedy,
    /// A draw from `softmax(logits / temperature)` over what top-k and then top-p keep, in that
    /// order (as `transformers`' warpers apply them):
    /// - `top_k`: the `k` largest logits and any equal to the `k`-th (`transformers` keeps ties
    ///   too); without it, every token;
    /// - `top_p`: of those, by probability, the fewest whose total reaches `p`, and any as
    ///   likely as the last of them;
    /// - the draw: Gumbel-max, the largest of `logits / temperature + g` over the kept tokens,
    ///   `g` a Gumbel draw a token from a generator seeded with `seed` on the host
    ///   ([`Draws::gumbel`]): exactly a draw from the kept tokens' softmax, with no sort and no
    ///   cumulative sum.
    ///
    /// The cut-offs are found to [`CUT_RESOLUTION`] of a logit ([`choose`]): a token that close
    /// to the edge of the kept set is kept with it, as a tie is.
    Sample {
        temperature: f32,
        top_k: Option<usize>,
        top_p: Option<f32>,
        seed: u64,
    },
}

impl Sampler {
    pub(crate) fn draws(&self) -> bool {
        matches!(self, Sampler::Sample { .. })
    }
}

/// The largest of `block`, NaNs passed over: lanes of their own, so it runs as vectors.
fn block_max(block: &[f32]) -> f32 {
    const LANES: usize = 16;
    let mut most = [f32::NEG_INFINITY; LANES];
    let whole = block.chunks_exact(LANES);
    let rest = whole.remainder();
    for lanes in whole {
        for (m, &x) in most.iter_mut().zip(lanes) {
            *m = if x > *m { x } else { *m };
        }
    }
    let larger = |m: f32, &x: &f32| if x > m { x } else { m };
    most.iter().chain(rest).fold(f32::NEG_INFINITY, larger)
}

/// The values of a [`block_max`] taken at once: a cut-off passes over most of a vocabulary's blocks.
const BLOCK: usize = 512;

/// [`argmax`] of `parts` side by side.
fn argmax_of(parts: &[&[f32]]) -> usize {
    let nan = |p: &&[f32]| p.iter().fold(false, |any, x| any | x.is_nan());
    if parts.iter().any(nan) {
        return argmax(&parts.concat());
    }
    let most = parts.iter().map(|p| block_max(p));
    let most = most.fold(f32::NEG_INFINITY, f32::max);
    let mut before = 0;
    for part in parts {
        for block in part.chunks(BLOCK) {
            if let Some(i) = block.iter().position(|&x| x == most) {
                return before + i;
            }
            before += block.len();
        }
    }
    0
}

/// The `k`-th largest number of `parts` (NaNs passed over), `-inf` where they hold fewer than `k`.
fn kth_of_parts(parts: &[&[f32]], k: usize) -> f32 {
    let (k, mut edge) = (k.max(1), f32::NEG_INFINITY);
    let mut held: Vec<f32> = Vec::new();
    let cut = |held: &mut Vec<f32>| {
        let edge = *held.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a)).1;
        held.truncate(k);
        edge
    };
    for block in parts.iter().flat_map(|p| p.chunks(BLOCK)) {
        if block_max(block) <= edge {
            continue;
        }
        held.extend(block.iter().filter(|&&x| x > edge));
        if held.len() >= 2 * k + BLOCK {
            edge = cut(&mut held);
        }
    }
    match held.len() >= k {
        true => cut(&mut held),
        false => f32::NEG_INFINITY,
    }
}

/// What a pass of several rows (several sequences', a round's) brought back to choose each row's token
/// from, on the host.
pub(crate) struct Choices {
    /// Every row's greedy token; empty where only the logits came.
    pub greedy: Vec<i32>,
    /// Every row's logits, end to end: a part of the vocabulary from each card. Empty where no row draws.
    pub logits: Vec<Vec<f32>>,
    /// How many rows.
    pub rows: usize,
}

impl Choices {
    /// `sampler`'s token after `row`: a draw where it draws ([`choose_on_host`]), none where it is
    /// greedy.
    pub fn choose(&self, row: usize, sampler: &Sampler, draws: &mut Draws) -> i32 {
        if !sampler.draws() {
            return self.greedy[row];
        }
        let of = |card: &'_ Vec<f32>| {
            let part = card.len() / self.rows;
            row * part..(row + 1) * part
        };
        let parts: Vec<&[f32]> = self.logits.iter().map(|card| &card[of(card)]).collect();
        choose_on_host(&parts, sampler, draws.uniform()) as i32
    }
}

/// The token `sampler` draws on the host from the logits `parts` hold side by side (each card's),
/// `u` its uniform in `[0, 1)` ([`Draws::uniform`]); [`argmax`]'s where it is greedy. The distribution
/// is [`Sampler::Sample`]'s, its cut-offs exact and what lies more than [`REACH`] below the largest left
/// out; the draw is by the kept tokens' cumulative probability, not the card's Gumbel, so a seed gives
/// another token here than there. For a decoder whose logits lie on several cards, or several
/// sequences' at once.
///
/// With `top_k`, only its logits are weighed: one pass finds the `k`-th largest.
pub fn choose_on_host(parts: &[&[f32]], sampler: &Sampler, u: f64) -> usize {
    use rayon::prelude::*;
    let best = argmax_of(parts);
    let Sampler::Sample {
        temperature,
        top_k,
        top_p,
        ..
    } = *sampler
    else {
        return best;
    };
    let score = |x: f32| f64::from(x) / f64::from(temperature);
    let from = |i: usize| parts[..i].iter().map(|p| p.len()).sum::<usize>();
    let parts_at: Vec<(usize, &[f32])> = (parts.iter().enumerate())
        .map(|(i, &p)| (from(i), p))
        .collect();
    let largest = parts_at.iter().rev().find(|(at, _)| *at <= best);
    let top = score(largest.map_or(f32::NAN, |(at, p)| p[best - at]));
    let weigh = |(i, x): (usize, f32)| {
        (score(x) >= top - f64::from(REACH)).then(|| (i, (score(x) - top).exp()))
    };
    // `(token, its weight)`, the largest's 1.
    let mut kept: Vec<(usize, f64)> = Vec::new();
    match top_k {
        Some(k) => {
            let edge = kth_of_parts(parts, k);
            for (at, part) in parts_at {
                for (b, block) in part.chunks(BLOCK).enumerate() {
                    if block_max(block) >= edge {
                        let of = block.iter().enumerate().filter(|(_, &x)| x >= edge);
                        kept.extend(of.filter_map(|(i, &x)| weigh((at + b * BLOCK + i, x))));
                    }
                }
            }
        }
        None => {
            for (at, part) in parts_at {
                let of = part.par_iter().enumerate().with_min_len(8192);
                kept.par_extend(of.filter_map(|(i, &x)| weigh((at + i, x))));
            }
        }
    }
    if let Some(k) = top_k.filter(|&k| k < kept.len()) {
        let mut weights: Vec<f64> = kept.iter().map(|w| w.1).collect();
        let (_, &mut edge, _) = weights.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
        kept.retain(|w| w.1 >= edge);
    }
    if let Some(p) = top_p.filter(|&p| p < 1.0) {
        let mut weights: Vec<f64> = kept.iter().map(|w| w.1).collect();
        let whole = f64::from(p) * weights.iter().sum::<f64>();
        // Only as many of the largest sorted as reach `p`: a few of a vocabulary, mostly.
        let mut head = 512;
        let edge = loop {
            let n = head.min(weights.len());
            if n < weights.len() {
                weights.select_nth_unstable_by(n - 1, |a, b| b.total_cmp(a));
            }
            weights[..n].sort_unstable_by(|a, b| b.total_cmp(a));
            let mut left = whole;
            let edge = weights[..n].iter().find(|w| {
                left -= *w;
                left <= 0.0
            });
            if edge.is_some() || n == weights.len() {
                break edge.copied().unwrap_or(0.0);
            }
            head *= 16;
        };
        kept.retain(|w| w.1 >= edge);
    }
    let mut left = u * kept.iter().map(|w| w.1).sum::<f64>();
    let drawn = kept.iter().find(|w| {
        left -= w.1;
        left < 0.0
    });
    drawn.or(kept.last()).map_or(best, |w| w.0)
}

/// How far below the largest logit (after temperature) a token can still be drawn: a Gumbel draw
/// from [`Draws::gumbel`] lies in about `[-2.86, 17.33]` (its uniforms in `[2^-25, 1 - 2^-25]`), so a
/// token more than ~20.2 below the largest never wins the draw. The cut-offs are searched in the
/// `REACH` below the largest; tokens past it are kept or not as the search ends, and are never
/// drawn either way.
pub const REACH: f32 = 32.0;

/// Halvings of [`REACH`] a cut-off's search takes.
pub const CUT_HALVINGS: usize = 20;

/// The resolution, in logits after temperature, to which [`choose`] finds its cut-offs
/// (`REACH / 2^CUT_HALVINGS`, ~3.1e-5: a probability within ~0.003% of the edge token's).
pub const CUT_RESOLUTION: f32 = REACH / (1u32 << CUT_HALVINGS) as f32;

/// Columns of the layout [`choose`] searches a wide row in: a `[1, vocab]` row past this many is
/// laid out `[ceil(vocab / DENSE), DENSE]` (row-major, the tail `-inf`), whose tiles hold 32 rows
/// each where the single row's hold one: an eager op's host work is by the tile (a 200,058-token
/// row is 6,252 tiles one way, 224 the other).
pub const DENSE: usize = 1024;

/// The `[rows, cols]` layout [`choose`] reads a `vocab`-token row in for `sampler`
/// ([`gumbel_tensor`]): the row as it is for a vocabulary of at most [`DENSE`]; else `DENSE`
/// columns, or the widest multiple of 32 up to it that divides `vocab` (where a backend has no
/// fold, a reshape with no padding), the tail of the last row padded. Dense for temperature alone
/// too: the noise's upload is the dense tiles' (~0.9 MB at 200,058) rather than the row's (~25 MB).
pub fn sample_layout(vocab: usize, sampler: &Sampler) -> [usize; 2] {
    if matches!(sampler, Sampler::Greedy) || vocab <= DENSE {
        return [1, vocab];
    }
    let w = (32..=DENSE)
        .rev()
        .step_by(32)
        .find(|w| vocab % w == 0)
        .unwrap_or(DENSE);
    [vocab.div_ceil(w), w]
}

/// A sampled token's noise for a `vocab`-token row as values, laid out `[rows, cols]` row-major in
/// [`sample_layout`] ([`gumbel_tensor`]'s data; a sampler trace's input).
pub fn gumbel_values(draws: &mut Draws, vocab: usize, sampler: &Sampler) -> (Vec<f32>, [usize; 2]) {
    let [r, w] = sample_layout(vocab, sampler);
    let mut g = draws.gumbel(vocab);
    g.resize(r * w, 0.0);
    (g, [r, w])
}

/// A sampled token's noise for a `vocab`-token row: `vocab` Gumbel draws ([`Draws::gumbel`]) in
/// [`sample_layout`], the padding past `vocab` zero (its logits are `-inf`).
pub fn gumbel_tensor<B: Backend>(
    draws: &mut Draws,
    vocab: usize,
    sampler: &Sampler,
    device: &B::Device,
) -> Tensor<B, 2> {
    let [r, w] = sample_layout(vocab, sampler);
    let mut g = draws.gumbel(vocab);
    g.resize(r * w, 0.0);
    Tensor::from_data(TensorData::new(g, [r, w]), device)
}

/// `x` (`[1, vocab]`) in [`sample_layout`]: on the card folded in one op (`burn_tt::fold_row`);
/// elsewhere a reshape where it divides, else the row written into a `-inf` one first.
fn laid_out<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    let vocab = x.dims()[1];
    let sampled = Sampler::Sample {
        temperature: 1.0,
        top_k: None,
        top_p: None,
        seed: 0,
    };
    let [r, w] = sample_layout(vocab, &sampled);
    if r == 1 {
        return x;
    }
    // On the card one op whose host work is a few entries a row (`burn_tt::fold_row`), where a
    // reshape builds a source an element and a padding `cat` or `slice_assign` more.
    if let Some(folded) = burn_tt::fold_row(&x, w, f32::NEG_INFINITY) {
        return folded;
    }
    if r * w == vocab {
        return x.reshape([r, w]);
    }
    Tensor::full([1, r * w], f32::NEG_INFINITY, &x.device())
        .slice_assign([0..1, 0..vocab], x)
        .reshape([r, w])
}

/// `t` (`[1, 1]`) as a column of `x`'s rows, which `x`'s ops broadcast along each row natively.
fn column<B: Backend>(t: Tensor<B, 2>, x: &Tensor<B, 2>) -> Tensor<B, 2> {
    let r = x.dims()[0];
    if r == 1 {
        t
    } else {
        t.expand([r, 1])
    }
}

/// `[1, 1]`: the sum of all of `x`.
fn total<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    x.sum_dim(1).sum_dim(0)
}

/// `[1, 1]`: the largest of all of `x`.
fn largest_of<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    x.max_dim(1).max_dim(0)
}

/// Which of `sampler`'s cut-offs apply to a `vocab`-token row: top-k (a `k` below `vocab`), top-p
/// (a `p` below 1). Each pair is one shape of [`choose_with`]'s ops, one capture.
pub fn cut_offs(sampler: &Sampler, vocab: usize) -> (bool, bool) {
    match *sampler {
        Sampler::Greedy => (false, false),
        Sampler::Sample { top_k, top_p, .. } => (
            top_k.is_some_and(|k| k < vocab),
            top_p.is_some_and(|p| p < 1.0),
        ),
    }
}

/// A sampled choice's parameters as `[1, 1]` tensors, so a captured choice takes them as inputs
/// ([`TracedGenerator`]'s sampler traces): `1 / temperature`, and `k` (as F32) and `p` where their
/// cut-offs apply ([`cut_offs`]).
pub struct SamplerInputs<B: Backend> {
    pub inv_temperature: Tensor<B, 2>,
    pub top_k: Option<Tensor<B, 2>>,
    pub top_p: Option<Tensor<B, 2>>,
}

impl<B: Backend> SamplerInputs<B> {
    /// The values, in the order [`SamplerInputs::of`] makes the tensors: `1 / temperature`, then
    /// `k` and `p` where they apply.
    pub fn values(sampler: &Sampler, vocab: usize) -> Vec<f32> {
        let Sampler::Sample {
            temperature,
            top_k,
            top_p,
            ..
        } = *sampler
        else {
            return Vec::new();
        };
        let (k, p) = cut_offs(sampler, vocab);
        let mut v = vec![1.0 / temperature];
        if k {
            v.push(top_k.unwrap_or(vocab) as f32);
        }
        if p {
            v.push(top_p.unwrap_or(1.0));
        }
        v
    }

    /// `sampler`'s parameters for a `vocab`-token row on `device`.
    pub fn of(sampler: &Sampler, vocab: usize, device: &B::Device) -> Self {
        let (k, p) = cut_offs(sampler, vocab);
        let mut v = Self::values(sampler, vocab).into_iter();
        let mut next = || {
            Tensor::from_data(
                TensorData::new(vec![v.next().expect("a value a tensor")], [1, 1]),
                device,
            )
        };
        let inv_temperature = next();
        let top_k = k.then(&mut next);
        let top_p = p.then(&mut next);
        SamplerInputs {
            inv_temperature,
            top_k,
            top_p,
        }
    }
}

/// `[1, 1]`: the token `sampler` chooses from `logits` (`[1, vocab]`), as Burn ops, so it runs on
/// whichever backend `logits` lives on: on the card, eagerly or captured ([`TracedGenerator`]), on
/// burn-flex as its oracle. `gumbel` ([`gumbel_tensor`]) is the draw's noise, needed only by
/// [`Sampler::Sample`]. [`choose_with`] with the parameters made tensors here.
pub fn choose<B: Backend>(
    logits: Tensor<B, 2>,
    sampler: &Sampler,
    gumbel: Option<Tensor<B, 2>>,
) -> Tensor<B, 2, Int> {
    if !sampler.draws() {
        return logits.argmax(1);
    }
    let vocab = logits.dims()[1];
    let inputs = SamplerInputs::of(sampler, vocab, &logits.device());
    choose_with(
        logits,
        &inputs,
        gumbel.expect("Gumbel noise for a sampled token"),
    )
}

/// [`choose`] with the parameters as `[1, 1]` tensors: the same ops whatever their values, so a
/// capture holds them and a replay takes new ones as inputs. No op sorts, gathers or sums
/// cumulatively: the cut-offs are thresholds found by halving ([`CUT_HALVINGS`] steps of a compare
/// and a sum over the row, in [`sample_layout`]), the draw one argmax (a row's, then the rows'
/// best).
pub fn choose_with<B: Backend>(
    logits: Tensor<B, 2>,
    inputs: &SamplerInputs<B>,
    gumbel: Tensor<B, 2>,
) -> Tensor<B, 2, Int> {
    // Laid out first, then times `1 / temperature`: every op after this one reads the dense
    // tiles, not the row's (a scalar product over a 200,058-token row cost ~46 ms of host work, over
    // its dense layout well under one). A product, not a division, which is not one native op (one
    // rounding more than `x / temperature`, which only two near-equal scores can tell).
    let x = laid_out(logits);
    let mut x = x.clone() * column(inputs.inv_temperature.clone(), &x);
    // Kept tokens keep their logit; the others are `-inf`, never drawn. Each threshold is a
    // column the rows' ops broadcast natively (`x - t`), never a row expanded from it.
    let cut = |x: Tensor<B, 2>, below: Tensor<B, 2>| {
        let out = (x.clone() - column(below, &x)).lower_elem(0.0);
        x.mask_fill(out, f32::NEG_INFINITY)
    };
    if let Some(k) = &inputs.top_k {
        let edge = kth_largest(&x, k);
        x = cut(x, edge);
    }
    if let Some(p) = &inputs.top_p {
        let top = largest_of(x.clone());
        let e = (x.clone() - column(top, &x)).exp();
        let probs = e.clone() / column(total(e), &x);
        let edge = halving_cut(&x, |t| {
            let out = (x.clone() - column(t, &x)).lower_elem(0.0);
            total(probs.clone().mask_fill(out, 0.0)).greater_equal(p.clone())
        });
        x = cut(x, edge);
    }
    let s = x + gumbel;
    let [r, w] = s.dims();
    if r == 1 {
        return s.argmax(1);
    }
    // The first of the rows' maxima, then that row's first: the first largest in row-major
    // order, the flat row's. Each a row's argmax (one native op on the card for any width; an
    // argmax along the rows of a matrix is not) over a row: the rows' maxima laid out as one, then
    // the best row selected.
    let best: Tensor<B, 2, Int> = s.clone().max_dim(1).reshape([1, r]).argmax(1);
    let at = s.select(0, best.clone().reshape([1])).argmax(1);
    best.mul_scalar(w as i32) + at
}

/// `[1, 1]`: the `k`-th largest of `x` (in [`sample_layout`], `k` below its count), to
/// [`CUT_RESOLUTION`] within the [`REACH`] below the largest, by halving on a count. (The card's
/// one-op top-k, `burn_tt::top_k_ids`, then a pick of its values from the row, cost ~100 ms of host
/// work at a 200,058-token row, against ~a fifth of that for the halving in the dense layout.)
fn kth_largest<B: Backend>(x: &Tensor<B, 2>, k: &Tensor<B, 2>) -> Tensor<B, 2> {
    halving_cut(x, |t| {
        total((x.clone() - column(t, x)).greater_equal_elem(0.0).float()).greater_equal(k.clone())
    })
}

/// `[1, 1]`: the largest threshold `t` in the [`REACH`] below `x`'s largest for which `enough(t)`
/// (`[1, 1]`, true at the bottom of the reach and false above some `t`, as a count or a mass of
/// what is at least `t` is), to [`CUT_RESOLUTION`]: [`CUT_HALVINGS`] halvings of
/// `[max - REACH, max]`, every one the same ops whatever the data, so a capture could hold them.
/// Where `enough` holds at the largest itself, the largest; where it fails at the bottom, the
/// bottom (every token that can be drawn is kept).
fn halving_cut<B: Backend>(
    x: &Tensor<B, 2>,
    enough: impl Fn(Tensor<B, 2>) -> Tensor<B, 2, burn::tensor::Bool>,
) -> Tensor<B, 2> {
    let top = largest_of(x.clone());
    let mut lo = top.clone().sub_scalar(REACH);
    // The interval above `lo` halves each step by a width known here, so `lo` alone is carried:
    // `lo + step` is the halving's midpoint, and the top of the interval is never needed.
    let mut step = REACH;
    for _ in 0..CUT_HALVINGS {
        step /= 2.0;
        let mid = lo.clone().add_scalar(step);
        let ok = enough(mid.clone());
        lo = lo.mask_where(ok, mid);
    }
    lo.mask_where(enough(top.clone()), top)
}

/// `[1, 1]`: the first largest of `logits` (`[1, vocab]`), `argmax(1)`'s choice, any NaN above
/// every number as `argmax` ranks it. On the card it is one op for any vocabulary
/// (`Session::argmax_row`): partials over the grid, folded in levels past 65,536 columns, then
/// one choice.
pub fn greedy<B: Backend>(logits: Tensor<B, 2>) -> Tensor<B, 2, Int> {
    logits.argmax(1)
}

/// The host's draws for [`Sampler::Sample`] (SplitMix64, 24 bits a draw): a stream a generation
/// seeds once and each sampled token reads on.
#[derive(Clone, Debug)]
pub struct Draws(u64);

impl Draws {
    pub fn new(seed: u64) -> Self {
        Draws(seed)
    }

    /// SplitMix64's step: the state advances by a constant, so the `i`-th draw after a state is a
    /// function of the state and `i` alone, and a run of draws can be made in any order.
    const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

    fn mix(state: u64) -> u32 {
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 40) as u32
    }

    fn next_bits(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(Self::GOLDEN);
        Self::mix(self.0)
    }

    /// A uniform draw in `[0, 1)`.
    pub fn draw(&mut self) -> f32 {
        self.next_bits() as f32 / (1u64 << 24) as f32
    }

    /// A uniform draw in `[0, 1)` of 48 bits: a token's whole noise where the host chooses it
    /// ([`choose_on_host`]).
    pub fn uniform(&mut self) -> f64 {
        let high = u64::from(self.next_bits());
        (high << 24 | u64::from(self.next_bits())) as f64 / (1u64 << 48) as f64
    }

    /// `n` Gumbel draws, `-ln(-ln u)` for uniforms `u = (bits + 0.5) / 2^24` in
    /// `[2^-25, 1 - 2^-25]` (never 0 or 1), computed in `f64` and rounded once: a sampled token's
    /// noise ([`choose`]), the same values whichever backend reads them. The `n` draws are made
    /// over the host's cores (each a function of the state and its place in the stream: the same
    /// values as one at a time; 3.1 ms for 200,058 on one core).
    pub fn gumbel(&mut self, n: usize) -> Vec<f32> {
        use rayon::prelude::*;
        let base = self.0;
        self.0 = base.wrapping_add(Self::GOLDEN.wrapping_mul(n as u64));
        (0..n)
            .into_par_iter()
            .with_min_len(4096)
            .map(|i| {
                let bits = Self::mix(base.wrapping_add(Self::GOLDEN.wrapping_mul(i as u64 + 1)));
                let u = (bits as f64 + 0.5) / (1u64 << 24) as f64;
                (-(-u.ln()).ln()) as f32
            })
            .collect()
    }
}

/// `sampler`'s parameters, refused by name where [`choose`] would not compute a distribution from
/// them: a temperature that is not finite and above zero, a `top_k` of zero, a `top_p` outside
/// `(0, 1]`.
pub fn check_sampler(sampler: &Sampler) -> Result<(), GenerateError> {
    let Sampler::Sample {
        temperature,
        top_k,
        top_p,
        ..
    } = *sampler
    else {
        return Ok(());
    };
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(GenerateError::Refused(format!(
            "a temperature of {temperature}: a sampler's is finite and above zero (greedy \
             decoding is `Sampler::Greedy`)"
        )));
    }
    if top_k == Some(0) {
        return Err(GenerateError::Refused(
            "a top_k of 0: at least 1".to_string(),
        ));
    }
    if let Some(p) = top_p {
        if !(p > 0.0 && p <= 1.0) {
            return Err(GenerateError::Refused(format!("a top_p of {p}: in (0, 1]")));
        }
    }
    Ok(())
}

/// The tokens a run of next-token choices on the card produced ([`TracedGenerator::generate_tokens`]).
#[derive(Debug)]
pub struct Tokens {
    /// Wall time of each forward pass, the prompt's first, including reading its token back.
    pub times: Vec<Duration>,
    /// Of each of [`Self::times`], the profile mode's reading its stamps back
    /// (`burn_tt::profile::readback_took`): zero unprofiled. A profiled pass's time is not its
    /// time without the profile.
    pub readback: Vec<Duration>,
    pub tokens: Vec<i32>,
}

pub(crate) fn read<B: Backend>(logits: Tensor<B, 2>) -> Vec<f32> {
    try_read(logits).unwrap_or_else(|e| panic!("{e}"))
}

/// [`read`], a device's failure (a gather that never came, say) returned by name.
pub(crate) fn try_read<B: Backend>(logits: Tensor<B, 2>) -> Result<Vec<f32>, GenerateError> {
    // BF16 logits widen exactly; F32 ones are unchanged.
    let data = logits
        .try_into_data()
        .map_err(|e| GenerateError::Refused(format!("reading the logits back: {e:?}")))?;
    data.convert::<f32>()
        .to_vec::<f32>()
        .map_err(|e| GenerateError::Refused(format!("the logits came back as {e:?}")))
}

/// `sampler`'s token of those `allowed` from the logits after row `row` of the `rows` that `trace`'s last
/// replay left on the card, read back: for a caller that refuses the one that was chosen from all of
/// them. So chosen, the token is as likely as if only those allowed had been there from the first.
pub(crate) fn choose_among(
    trace: &burn_tt::TracedInference,
    [row, rows]: [usize; 2],
    allowed: &dyn Fn(usize) -> bool,
    sampler: &Sampler,
    draws: &mut Draws,
) -> Result<i32, GenerateError> {
    let left =
        Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(trace.output_tensor(0)?));
    let mut all = try_read(left)?;
    if row >= rows || all.len() % rows != 0 {
        return Err(GenerateError::Refused(format!(
            "row {row} of {rows} rows, {} logits",
            all.len()
        )));
    }
    let vocab = all.len() / rows;
    choose_allowed(
        &mut all[row * vocab..(row + 1) * vocab],
        allowed,
        sampler,
        draws,
    )
}

/// `sampler`'s token of those `allowed`, from a row of `of` logits: those of the others are gone after.
pub(crate) fn choose_allowed(
    of: &mut [f32],
    allowed: &dyn Fn(usize) -> bool,
    sampler: &Sampler,
    draws: &mut Draws,
) -> Result<i32, GenerateError> {
    let mut any = false;
    for (i, x) in of.iter_mut().enumerate() {
        match allowed(i) {
            true => any = true,
            false => *x = f32::NEG_INFINITY,
        }
    }
    if !any {
        return Err(GenerateError::Refused("no token is allowed next".into()));
    }
    let chosen = choose_on_host(&[of], sampler, draws.uniform());
    // Where those allowed are all -inf the first of the vocabulary is as good as they, and may not be one.
    match allowed(chosen) {
        true => Ok(chosen as i32),
        false => Err(GenerateError::Refused(
            "no allowed token is at all likely".into(),
        )),
    }
}

/// A decoder's cache: state tensors that a step reads and returns anew.
pub trait FixedShapeCache<B: Backend> {
    /// Positions the cache holds.
    fn max_len(&self) -> usize;
    /// The tensors a step reads and whose new values it returns, in a fixed order.
    fn state(&self) -> Vec<Tensor<B, 4>>;
    /// Take a step's new state (an eager step's write-back).
    fn set_state(&mut self, state: Vec<Tensor<B, 4>>);
    /// Which of [`Self::state`]'s tensors every pass replaces, so that they say what the tokens so
    /// far left and nothing of any earlier position: a recurrence's state, a convolution's last
    /// inputs. The others hold a row a position (keys and values), and a pass writes only its own. To
    /// go on from an earlier position a sequence needs these as they were there ([`Kept`]).
    fn running(&self) -> Vec<usize>;
    /// Which of [`Self::state`]'s tensors are only of the last pass, for the next one, and no part of
    /// a sequence that is gone on from later.
    fn passing(&self) -> Vec<usize> {
        Vec::new()
    }
}

/// A language model run eagerly, a prompt then a token a step, with a cache it grows: what a gate
/// compares between two backends whatever the architecture (`tt-tests`'s `ladder_support`).
pub trait EagerDecoder<B: Backend> {
    /// Greedy decoding: `steps` tokens after `prompt`, each chosen from the previous step's logits.
    fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: crate::llama::Precision,
        device: &B::Device,
    ) -> Generation;

    /// The predictions after `prompt` and after each prefix of `continuation`, feeding the
    /// continuation's own tokens, so two backends are compared on the same inputs at every step.
    fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        precision: crate::llama::Precision,
        device: &B::Device,
    ) -> Generation;
}

/// The steps of [`EagerDecoder`] over one forward function: the prompt, then each next token,
/// chosen greedily (`continuation: None`) or fed.
pub(crate) fn eager<B: Backend>(
    prompt: &[i32],
    steps: usize,
    continuation: Option<&[i32]>,
    device: &B::Device,
    mut forward: impl FnMut(Tensor<B, 2, Int>) -> Tensor<B, 2>,
) -> Generation {
    eager_tokens(prompt, steps, continuation, |tokens| {
        forward(Tensor::<B, 2, Int>::from_data(
            TensorData::new(tokens.to_vec(), [1, tokens.len()]),
            device,
        ))
    })
}

/// [`eager`] for a forward function that takes the tokens as the host holds them (a model that
/// also needs them there, such as Qwen4's n-gram hash).
pub(crate) fn eager_tokens<B: Backend>(
    prompt: &[i32],
    steps: usize,
    continuation: Option<&[i32]>,
    mut forward: impl FnMut(&[i32]) -> Tensor<B, 2>,
) -> Generation {
    let mut out = Generation::new(steps);
    out.step(|| forward(prompt));
    match continuation {
        None => {
            assert!(steps >= 1);
            for step in 0..steps {
                let next = argmax(out.logits.last().expect("one prediction per step")) as i32;
                out.tokens.push(next);
                if step + 1 < steps {
                    out.step(|| forward(&[next]));
                }
            }
        }
        Some(fed) => {
            out.tokens = fed.to_vec();
            for &token in fed {
                out.step(|| forward(&[token]));
            }
        }
    }
    out
}

/// A decoder whose steps have shapes that depend only on how many tokens they take: see the
/// module documentation.
pub trait FixedShapeDecoder<B: Backend>: Sync {
    type Cache: FixedShapeCache<B>;

    /// The numeric contract the model was made for (ADR 0006), if it was made for one: a
    /// [`TracedGenerator`] captures its steps under it (`burn_tt::with_numerics`), and each trace
    /// records it. `None`: whatever the device's attachment is under.
    fn numerics(&self) -> Option<burn_tt::Numerics> {
        None
    }

    /// What the model's trace snapshots are of (`burn_tt::snapshot`): its name and setup, and the files it
    /// was loaded from. Everything about it that its traces follow from, but its code and its weights' places
    /// on the card, must be in one of the two. `None`: it keeps none, and is built each time.
    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity>;

    /// An empty cache of `max_len` positions, in the model's dtype.
    fn new_cache(&self, max_len: usize, device: &B::Device) -> Self::Cache;

    /// The positions a length `len` the decoder attends to is best a multiple of (1: any): a
    /// [`TracedGenerator`] rounds its cache and the lengths its steps and chunks attend to up to it
    /// ([`Shapes::rounded`]). The positions it adds are past every request's, masked as every
    /// position not yet written is. Inkling's flash-style attention cuts its keys in blocks of
    /// `attention_sinks::FLASH_BLOCK` only where the length is a multiple of it: 8,320 positions
    /// cut in 65 blocks of 128, 920 blocks a 128-row chunk where 8,448 cut in 504 (profile
    /// `1797668322`, card 0).
    fn length_block(&self, len: usize) -> usize {
        let _ = len;
        1
    }

    /// An empty cache of `max_len` positions for each of `batch` sequences, whose [`Self::step`]
    /// takes a token of each (`[batch, 1]`) at one shared position and gives each one's logits
    /// (`[batch, vocab]`), each row its own step's alone bit for bit (`crate::batched`,
    /// `crates/tt-models/README.md`). A decoder that steps one sequence at a time refuses a
    /// batch by name.
    fn new_batched_cache(
        &self,
        max_len: usize,
        batch: usize,
        device: &B::Device,
    ) -> Result<Self::Cache, GenerateError> {
        if batch == 1 {
            return Ok(self.new_cache(max_len, device));
        }
        Err(GenerateError::Refused(format!(
            "{} decodes one sequence at a time, not a batch of {batch}",
            std::any::type_name::<Self>()
        )))
    }

    /// `tokens` (`[1, c]` ids) from position `start` (`[1]`) on, attending only to the cache's
    /// first `len` positions (`start + c <= len`): the logits `[1, vocab]` of chunk row `last`
    /// (`[1]`), and the cache's new state with the chunk's positions written. Rows of a padded
    /// chunk past the prompt may write positions past it (a later step overwrites them before
    /// anything reads them), but none at or past `max_len`: [`Shapes`] keeps a schedule's chunks
    /// inside the cache. As for [`Self::step`], the cost should follow `len`
    /// (`FixedCache::chunk_write_within`), and for rows below `len` the logits must not depend
    /// on it. Over a batched cache ([`Self::new_batched_cache`]), a chunk of each sequence's
    /// prompt (`[batch, c]`), every one from `start` with its last token at row `last`, and each
    /// sequence's logits (`[batch, vocab]`), each row its own chunk's alone bit for bit
    /// (`crate::batched`).
    fn chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>);

    /// One token (`[1, 1]`) at `position` (`[1]`, below `len`), attending only to the cache's
    /// first `len` positions: its logits `[1, vocab]` and the new state. Over a batched cache
    /// ([`Self::new_batched_cache`]), a token of each sequence (`[batch, 1]`), each sequence's
    /// logits (`[batch, vocab]`). A step's cost should
    /// follow `len`, not the cache's length (`FixedCache::step_write_within`); for a position
    /// below `len`, the logits must not depend on `len`.
    fn step(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>);

    /// The width of the rows the host computes for each token besides its id, if the decoder
    /// takes any (ADR 0007: Qwen4's n-gram rows). Its steps and chunks then take them
    /// ([`Self::step_with`], [`Self::chunk_with`]), and a traced one has them as one more input,
    /// `[1, c, width]` F32, which each replay uploads.
    fn host_rows(&self) -> usize {
        0
    }

    /// Start fetching the host's rows of a prompt (`tokens`, from its sequence's start) in the
    /// background and return at once, for a decoder whose rows are read from storage (ADR 0007):
    /// each chunk's own [`Self::host_input`] then finds them in memory. Nothing by default.
    fn prefetch_host_rows(&self, tokens: &[i32]) {
        let _ = tokens;
    }

    /// The host's rows of `tokens`, which follow `history` in their sequence: `tokens.len()` rows
    /// of [`Self::host_rows`] values, row-major.
    fn host_input(&self, history: &[i32], tokens: &[i32]) -> Vec<f32> {
        let _ = (history, tokens);
        unreachable!("{} takes no host rows", std::any::type_name::<Self>())
    }

    /// [`Self::chunk`] with the host's rows of its tokens (`[1, c, width]`, padding rows
    /// anything), for a decoder that takes them ([`Self::host_rows`]).
    fn chunk_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        assert!(
            rows.is_none(),
            "{} takes no host rows",
            std::any::type_name::<Self>()
        );
        self.chunk(tokens, start, last, len, cache)
    }

    /// Whether a prompt's start is a separate pass ([`Self::fresh_state`]) rather than part of its
    /// first chunk: a decoder with recurrent state its chunks would otherwise reset at position 0
    /// in every chunk (a traced chunk cannot tell the first from the rest). A traced generator
    /// then captures that pass once and runs it before a prompt's first chunk, and its chunks
    /// are [`Self::chunk_continued_with`], which never reset.
    fn has_fresh_state(&self) -> bool {
        false
    }

    /// The state a prompt starts from ([`Self::has_fresh_state`]), one tensor for each of the
    /// cache's state tensors, in its order and of its shape and dtype: what a chunk from position
    /// 0 resets, reset; the rest as the cache holds it.
    fn fresh_state(&self, cache: &Self::Cache) -> Vec<Tensor<B, 4>> {
        let _ = cache;
        unreachable!(
            "{} starts a prompt in its first chunk",
            std::any::type_name::<Self>()
        )
    }

    /// The attended length past which a pass reads state that passes attending to no more leave
    /// unwritten (Qwen4's grouped indexer keys, 6.12: only a pass that selects writes them), or
    /// `None`. A generator runs [`Self::caught_up`] once before the first such pass after a
    /// shorter one.
    fn catch_up_past(&self, max_len: usize) -> Option<usize> {
        let _ = max_len;
        None
    }

    /// The cache's state with what the shorter passes left unwritten written
    /// ([`Self::catch_up_past`]), one tensor for each of the cache's state tensors, in its order
    /// and of its shape and dtype. Run where nothing is left unwritten, it changes nothing.
    fn caught_up(&self, cache: &Self::Cache) -> Vec<Tensor<B, 4>> {
        let _ = cache;
        unreachable!(
            "{} leaves nothing for a longer pass to catch up",
            std::any::type_name::<Self>()
        )
    }

    /// [`Self::chunk_with`] that continues the cache's state whatever `start` is: after
    /// [`Self::fresh_state`] at a prompt's start, the same as [`Self::chunk_with`] bit for bit.
    fn chunk_continued_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        self.chunk_with(tokens, start, last, rows, len, cache)
    }

    /// The tokens a pass takes that may yet be refused ([`Self::round_with`]): the last token
    /// chosen and the guesses after it. 0: the decoder has no such pass, or its caches no room for one.
    fn held_rows(&self) -> usize {
        0
    }

    /// The first `kept` (`[1]`) tokens of the last round settled ([`Self::settled`]), then
    /// [`Self::held_rows`]' tokens (`[1, t]`) from `start` (`[1]`, not 0) that may yet be refused,
    /// attending to the first `len` positions: the logits after each, `[t, vocab]`, and the new
    /// state. What later tokens overwrite (keys and values) is written; what they cannot (a
    /// recurrence's state) stays as the settling left it, the tokens' updates of it held beside it.
    fn round_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        kept: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let _ = (tokens, start, kept, rows, len, cache);
        unreachable!("{} has no pass of guesses", std::any::type_name::<Self>())
    }

    /// The cache's state past the first `kept` (`[1]`, 0 to all) tokens of its last
    /// [`Self::round_with`], as [`Self::caught_up`]'s tensors: their held updates applied, the
    /// others' dropped.
    fn settled(&self, kept: Tensor<B, 1, Int>, cache: &Self::Cache) -> Vec<Tensor<B, 4>> {
        let _ = (kept, cache);
        unreachable!("{} has no pass of guesses", std::any::type_name::<Self>())
    }

    /// [`Self::step`] with the host's row of its token (`[1, 1, width]`).
    fn step_with(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        assert!(
            rows.is_none(),
            "{} takes no host rows",
            std::any::type_name::<Self>()
        );
        self.step(token, position, len, cache)
    }
}

/// The host's rows of `tokens` after `history` for `model`, `c` rows (those past the tokens
/// zero), or nothing for a decoder that takes none.
pub(crate) fn host_rows<B: Backend, M: FixedShapeDecoder<B> + ?Sized>(
    model: &M,
    history: &[i32],
    tokens: &[i32],
    c: usize,
) -> Option<Vec<f32>> {
    let width = model.host_rows();
    (width > 0).then(|| {
        let mut rows = model.host_input(history, tokens);
        assert_eq!(rows.len(), tokens.len() * width, "a row of {width} a token");
        rows.resize(c * width, 0.0);
        rows
    })
}

/// A chunk's inputs: its tokens, first position and last row, and the host's `rows` of its tokens
/// where the model takes them.
fn chunk_payloads(prompt: &[i32], chunk: Chunk, rows: Option<Vec<f32>>) -> Vec<InputPayload> {
    let tokens = padded(prompt, chunk)
        .into_iter()
        .map(|t| t as u32)
        .collect();
    let mut inputs = chunk_inputs(tokens, chunk);
    inputs.extend(rows.map(InputPayload::F32));
    inputs
}

/// `each(chunk, its host rows)` for a prompt's `chunks` in order, a chunk's rows ([`host_rows`])
/// made while the chunk before it runs: made between two chunks, the cards wait for them (Qwen4's
/// 256 rows, 7.5 ms with a warm page cache, `qwen4_host`, 2026-12-20). What `each` still waits for is
/// the profile mode's `host inputs` column.
fn with_rows_ahead<B: Backend, M: FixedShapeDecoder<B> + ?Sized>(
    model: &M,
    prompt: &[i32],
    chunks: &[Chunk],
    mut each: impl FnMut(Chunk, Option<Vec<f32>>) -> Result<(), GenerateError>,
) -> Result<(), GenerateError> {
    if model.host_rows() == 0 {
        note_rows_waited(true, Duration::ZERO);
        return chunks.iter().try_for_each(|&chunk| each(chunk, None));
    }
    let rows = |chunk: Chunk| {
        let fed = &prompt[chunk.start..chunk.start + chunk.n];
        host_rows(model, &prompt[..chunk.start], fed, chunk.c)
    };
    std::thread::scope(|scope| {
        let make = |i: usize| {
            let chunk = *chunks.get(i)?;
            Some(scope.spawn(move || rows(chunk)))
        };
        let mut ahead = make(0);
        for (i, &chunk) in chunks.iter().enumerate() {
            let t0 = std::time::Instant::now();
            let made = ahead.take().expect("every chunk's rows are begun");
            let made = made.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
            let waited = t0.elapsed();
            burn_tt::profile::host_inputs_took(waited);
            note_rows_waited(i == 0, waited);
            ahead = make(i + 1);
            each(chunk, made)?;
        }
        Ok(())
    })
}

/// What the last prompt's chunks waited for their host rows in [`with_rows_ahead`], in ns: the
/// first chunk's wait, and every chunk's together.
static ROWS_WAITED_NS: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

fn note_rows_waited(first: bool, waited: Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    let ns = u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX);
    if first {
        ROWS_WAITED_NS[0].store(ns, Relaxed);
        ROWS_WAITED_NS[1].store(0, Relaxed);
    }
    ROWS_WAITED_NS[1].fetch_add(ns, Relaxed);
}

/// What the last prompt fed in chunks waited for its host rows (Qwen4's n-gram rows): its first
/// chunk's wait, which nothing before it hides, and its chunks' together. A cold page cache shows
/// here. Zero for a model without host rows.
pub fn rows_waited() -> (Duration, Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    let [first, all] = &ROWS_WAITED_NS;
    (
        Duration::from_nanos(first.load(Relaxed)),
        Duration::from_nanos(all.load(Relaxed)),
    )
}

/// [`host_rows`] as a tensor `[1, c, width]` on `device`.
pub(crate) fn host_tensor<B: Backend, M: FixedShapeDecoder<B> + ?Sized>(
    model: &M,
    history: &[i32],
    tokens: &[i32],
    c: usize,
    device: &B::Device,
) -> Option<Tensor<B, 3>> {
    host_rows(model, history, tokens, c)
        .map(|rows| Tensor::from_data(TensorData::new(rows, [1, c, model.host_rows()]), device))
}

/// Why a generation was refused or failed.
#[derive(Debug)]
pub enum GenerateError {
    /// The request does not fit the cache.
    Capacity { needed: usize, max_len: usize },
    /// A request this driver does not take, named.
    Refused(String),
    /// The device failed (an op's error is sticky, so reattach before retrying; a refused
    /// capture's is not: it goes with the capture).
    Device(TtError),
}

impl std::fmt::Display for GenerateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GenerateError::Capacity { needed, max_len } => write!(
                f,
                "the generation needs {needed} cache positions, the cache holds {max_len}"
            ),
            GenerateError::Refused(why) => write!(f, "refused: {why}"),
            GenerateError::Device(e) => write!(f, "device: {e}"),
        }
    }
}

impl std::error::Error for GenerateError {}

impl From<TtError> for GenerateError {
    fn from(e: TtError) -> Self {
        GenerateError::Device(e)
    }
}

/// One chunk of a prompt: `n` real tokens from `start`, fed as a chunk of `c >= n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub start: usize,
    pub n: usize,
    pub c: usize,
}

/// The smallest chunk whose capture [`TracedGenerator`]'s build refuses ([`probe_refuse_chunks_from`]).
static PROBE_REFUSE_CHUNKS_FROM: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// A probe: refuse the capture of every chunk of `rows` rows or more, as the device refuses one
/// that does not fit (`None`: none), for gates of a build that drops refused chunk sizes.
/// Process-wide.
#[doc(hidden)]
pub fn probe_refuse_chunks_from(rows: Option<usize>) {
    PROBE_REFUSE_CHUNKS_FROM.store(
        rows.unwrap_or(usize::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// How a prompt of `len` tokens is fed with chunks of the sizes `buckets` (ascending): the
/// smallest that covers it; past the largest, chunks of the largest, then the smallest that
/// covers the rest.
///
/// A chunk of whole tiles (32 rows or more, a multiple of 32) starts at a multiple of 32: a model
/// may rely on it (Inkling's position bias as a band, `inkling::band_bias`). Every chunk but the
/// last is the largest, so this holds wherever the largest is a multiple of 32 or one tile row
/// covers every chunk; other buckets are refused here.
pub fn schedule(len: usize, buckets: &[usize]) -> Vec<Chunk> {
    let largest = *buckets.last().expect("a bucket");
    assert!(
        largest % 32 == 0 || largest < 32 || buckets.iter().all(|&b| b < 32 || b % 32 != 0),
        "chunk sizes {buckets:?}: a chunk of whole tiles would start inside a tile"
    );
    let mut out = Vec::new();
    let mut start = 0;
    while start < len {
        let rest = len - start;
        let c = if rest >= largest {
            largest
        } else {
            *buckets
                .iter()
                .find(|&&b| b >= rest)
                .expect("the largest covers it")
        };
        let n = rest.min(c);
        out.push(Chunk { start, n, c });
        start += n;
    }
    out
}

/// The largest chunk [`Shapes::for_cache`] feeds a prompt in, where the cache and its scores
/// allow ([`score_cap`]), from [`LONG_CACHE`] positions. Measured on the 1.7B (2026-11-19, card
/// 0, the performance contract): buckets to 1,024 against `64,128,256` at 2,048 positions took
/// 9.0 / 11.5 / 14.1% off 512 / 1,024 / 2,000-token prompts and left 128 and 256 within noise
/// (ABBA); 2,048 rows were not measured.
pub const LARGEST_DEFAULT_CHUNK: usize = 1024;

/// The shortest cache whose default chunks go past 256 rows. Below it a longer chunk's trace cost
/// a 256-token prompt more than 0.5% (the 1.7B, ABBA by process: +0.9% with a 512 bucket at 512
/// positions, +1.1% at 1,024, from the programs the extra trace makes the others restore) for
/// 11-13% off 496-1,000-token prompts; a caller with long prompts passes its chunks.
pub const LONG_CACHE: usize = 2048;

/// The largest chunk a cache of `max_len` positions should take for its attention scores: a
/// chunk's attention holds its scores, `[rows, max_len]`, several times over (the composition's
/// softmax), so the largest chunk shrinks as the cache grows to keep that GDDR the same: 512 rows
/// at 8,192 positions, 128 at 32,768, never under 64. `step224` builds the 1.7B at 32,768
/// positions so.
pub fn score_cap(max_len: usize) -> usize {
    (512 * 8192 / max_len.max(1)).max(64)
}

/// The shapes a generation's steps come in: the cache's length, the chunk sizes a prompt is fed
/// in ([`schedule`]), the lengths a decode step attends to (a step at `position` attends to the
/// smallest length above it), and the lengths a chunk attends to (a chunk attends to the smallest
/// length that includes its rows: [`Shapes::chunk_len`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shapes {
    pub max_len: usize,
    pub chunks: Vec<usize>,
    pub steps: Vec<usize>,
    pub prefixes: Vec<usize>,
}

impl Shapes {
    /// The largest chunk: every chunk of a prompt but its last is one.
    pub fn largest_chunk(&self) -> usize {
        *self.chunks.last().expect("a chunk size")
    }

    /// Chunks of `chunks` over a cache of `max_len` positions, decode steps and chunks attending
    /// to 64, 128, 256, ... positions below `max_len`, then all of them.
    pub fn new(max_len: usize, chunks: &[usize]) -> Self {
        let steps: Vec<usize> = std::iter::successors(Some(64usize), |l| l.checked_mul(2))
            .take_while(|&l| l < max_len)
            .chain([max_len])
            .collect();
        Self {
            max_len,
            chunks: chunks.to_vec(),
            prefixes: steps.clone(),
            steps,
        }
    }

    /// [`Self::new`] with the default chunks for a cache of `max_len` positions: powers of two
    /// from 64 up to the largest that divides the cache (as [`schedule`] needs) and is no more
    /// than 256 rows (from [`LONG_CACHE`] positions, [`LARGEST_DEFAULT_CHUNK`]), [`score_cap`] and
    /// half the cache. A cache under 128 positions is one chunk; one that 64 does not divide is
    /// refused by name when a generator is built.
    ///
    /// Half the cache, measured on the 1.7B (2026-11-19, card 0, ABBA by process): a chunk the
    /// cache's length beside the others cost 128- and 1,000-token prompts 1.7% and 2.0% at 1,024
    /// positions, where half the cache did not. The defaults are for decoders whose chunk is a few
    /// products whatever its rows; a decoder with a recurrence stepped a row at a time (Qwen3.5's
    /// DeltaNets) traces ops in proportion to a chunk's rows, and chooses its own.
    pub fn for_cache(max_len: usize) -> Self {
        let largest = if max_len < LONG_CACHE {
            256
        } else {
            LARGEST_DEFAULT_CHUNK
        };
        let cap = largest.min(score_cap(max_len)).min((max_len / 2).max(64));
        let sizes: Vec<usize> = std::iter::successors(Some(64usize), |c| c.checked_mul(2))
            .take_while(|&c| c <= cap)
            .collect();
        let chunks = match sizes.iter().rev().find(|&&c| max_len % c == 0) {
            Some(&largest) => sizes.into_iter().take_while(|&c| c <= largest).collect(),
            None if max_len < 64 => vec![max_len],
            None => vec![64],
        };
        Self::new(max_len, &chunks)
    }

    /// The same, with decode steps attending to `steps` positions (the cache's length is added).
    pub fn with_steps(mut self, steps: &[usize]) -> Self {
        self.steps = steps.to_vec();
        self.steps.push(self.max_len);
        self
    }

    /// The same, with chunks attending to `prefixes` positions (the cache's length is added):
    /// `&[]` has every chunk attend to the whole cache. Each length below the cache's adds a
    /// trace for each chunk size it can hold.
    pub fn with_prefixes(mut self, prefixes: &[usize]) -> Self {
        self.prefixes = prefixes.to_vec();
        self.prefixes.push(self.max_len);
        self
    }

    /// The same with each length rounded up to a multiple of `block(length)` (a decoder's
    /// [`FixedShapeDecoder::length_block`]): the cache to one of that block and of the largest
    /// chunk alike ([`Self::checked`] needs the latter), each step's and chunk's length to one of
    /// its own block, at most the cache's. Unchanged where every block is 1.
    pub fn rounded(&self, block: impl Fn(usize) -> usize) -> Shapes {
        fn gcd(a: usize, b: usize) -> usize {
            if b == 0 {
                a
            } else {
                gcd(b, a % b)
            }
        }
        let b = block(self.max_len).max(1);
        let max_len = if b == 1 {
            self.max_len
        } else {
            let largest = self.chunks.iter().copied().max().unwrap_or(1).max(1);
            self.max_len.next_multiple_of(b / gcd(b, largest) * largest)
        };
        let up = |lens: &[usize]| -> Vec<usize> {
            lens.iter()
                .map(|&l| {
                    if l == self.max_len {
                        max_len
                    } else {
                        l.next_multiple_of(block(l).max(1)).min(max_len)
                    }
                })
                .collect()
        };
        Shapes {
            max_len,
            chunks: self.chunks.clone(),
            steps: up(&self.steps),
            prefixes: up(&self.prefixes),
        }
    }

    /// Sorted and checked: every chunk and step length a shape the cache can take.
    pub(crate) fn checked(&self) -> Result<Shapes, GenerateError> {
        let sorted = |v: &[usize]| {
            let mut v = v.to_vec();
            v.sort_unstable();
            v.dedup();
            v
        };
        let (chunks, steps, prefixes) = (
            sorted(&self.chunks),
            sorted(&self.steps),
            sorted(&self.prefixes),
        );
        let max_len = self.max_len;
        if chunks.is_empty() {
            return Err(GenerateError::Refused("no chunk sizes".into()));
        }
        let fits = |v: &[usize]| v[0] > 0 && *v.last().unwrap() <= max_len;
        if !fits(&chunks) {
            return Err(GenerateError::Refused(format!(
                "chunk sizes {chunks:?} for a cache of {max_len} positions"
            )));
        }
        // A chunk writes its rows only (`FixedCache::chunk_write`), so none may fall past the
        // cache: [`schedule`] starts every chunk but the last on a multiple of the largest, and
        // the last at most the largest long, so a cache a multiple of the largest holds them all.
        let largest = *chunks.last().unwrap();
        if max_len % largest != 0 {
            return Err(GenerateError::Refused(format!(
                "a cache of {max_len} positions for chunks of up to {largest}: it must be a \
                 multiple of the largest chunk"
            )));
        }
        if steps.last() != Some(&max_len) || !fits(&steps) {
            return Err(GenerateError::Refused(format!(
                "decode steps attending to {steps:?} positions of {max_len}: the last must be the \
                 cache's length"
            )));
        }
        if prefixes.last() != Some(&max_len) || !fits(&prefixes) {
            return Err(GenerateError::Refused(format!(
                "chunks attending to {prefixes:?} positions of {max_len}: the last must be the \
                 cache's length"
            )));
        }
        Ok(Shapes {
            max_len,
            chunks,
            steps,
            prefixes,
        })
    }

    /// The length `chunk` attends to: the smallest of [`Self::prefixes`] that includes every row
    /// it writes, `start + c` (a padded chunk's padding rows too, so each row sees itself).
    pub fn chunk_len(&self, chunk: Chunk) -> usize {
        self.prefixes
            .iter()
            .copied()
            .filter(|&l| l >= chunk.start + chunk.c)
            .min()
            .unwrap_or(self.max_len)
    }

    /// The `(c, len)` pairs a [`TracedGenerator`] captures: each chunk size with each length that
    /// holds it.
    pub(crate) fn chunk_keys(&self) -> Vec<(usize, usize)> {
        self.chunks
            .iter()
            .flat_map(|&c| {
                self.prefixes
                    .iter()
                    .filter(move |&&len| len >= c)
                    .map(move |&len| (c, len))
            })
            .collect()
    }

    /// The length a decode step at `position` attends to: the smallest above it.
    pub fn step_len(&self, position: usize) -> usize {
        *self
            .steps
            .iter()
            .find(|&&l| l > position)
            .unwrap_or(&self.max_len)
    }
}

/// Positions a generation of `steps` tokens after `prompt` writes: the prompt's, and one for each
/// fed-back token.
pub(crate) fn check_request(
    prompt: &[i32],
    steps: usize,
    max_len: usize,
) -> Result<(), GenerateError> {
    if prompt.is_empty() || steps == 0 {
        return Err(GenerateError::Refused(format!(
            "a prompt of {} tokens and {steps} steps",
            prompt.len()
        )));
    }
    let needed = prompt.len() + steps - 1;
    if needed > max_len {
        return Err(GenerateError::Capacity { needed, max_len });
    }
    Ok(())
}

pub(crate) fn ids<B: Backend>(tokens: &[i32], device: &B::Device) -> Tensor<B, 2, Int> {
    Tensor::from_data(TensorData::new(tokens.to_vec(), [1, tokens.len()]), device)
}

pub(crate) fn index<B: Backend>(i: usize, device: &B::Device) -> Tensor<B, 1, Int> {
    Tensor::from_data(TensorData::new(vec![i as i32], [1]), device)
}

/// A chunk's tokens, padded with id 0.
pub(crate) fn padded(prompt: &[i32], chunk: Chunk) -> Vec<i32> {
    let mut t = prompt[chunk.start..chunk.start + chunk.n].to_vec();
    t.resize(chunk.c, 0);
    t
}

/// Greedy decoding with `model`'s fixed-shape steps, eagerly: the prompt fed as
/// [`schedule`] says, then a step a token, in `shapes`. What a [`TracedGenerator`] with the same
/// shapes computes, op for op, and so under the contract its traces are captured under: the model's
/// ([`FixedShapeDecoder::numerics`]), else what is in force.
pub fn generate_fixed<B: Backend, M: FixedShapeDecoder<B>>(
    model: &M,
    prompt: &[i32],
    steps: usize,
    shapes: &Shapes,
    device: &B::Device,
) -> Result<Generation, GenerateError> {
    generate_fixed_cached(model, prompt, steps, shapes, device).map(|(out, _)| out)
}

/// [`generate_fixed`], and the cache it leaves.
pub(crate) fn generate_fixed_cached<B: Backend, M: FixedShapeDecoder<B>>(
    model: &M,
    prompt: &[i32],
    steps: usize,
    shapes: &Shapes,
    device: &B::Device,
) -> Result<(Generation, M::Cache), GenerateError> {
    let run = || run_fixed(model, prompt, steps, shapes, device);
    match model.numerics() {
        Some(numerics) => burn_tt::with_numerics(numerics, run),
        None => run(),
    }
}

fn run_fixed<B: Backend, M: FixedShapeDecoder<B>>(
    model: &M,
    prompt: &[i32],
    steps: usize,
    shapes: &Shapes,
    device: &B::Device,
) -> Result<(Generation, M::Cache), GenerateError> {
    // Rounded as a traced generation's ([`TracedGenerator::new`]), so it computes the same shapes.
    let shapes = shapes.rounded(|l| model.length_block(l)).checked()?;
    check_request(prompt, steps, shapes.max_len)?;
    let mut cache = model.new_cache(shapes.max_len, device);
    let mut out = Generation::new(steps);
    let mut history = prompt.to_vec();
    // As the traced generator catches up before a longer pass ([`CatchUp`]).
    let catch_up = std::cell::RefCell::new(CatchUp::new(model.catch_up_past(shapes.max_len)));
    let before = |cache: &mut M::Cache, len: usize| {
        if catch_up.borrow_mut().before(len) {
            let state = model.caught_up(cache);
            cache.set_state(state);
        }
    };
    out.step_with(|| {
        let mut logits = None;
        // As the traced generator starts a prompt ([`TracedGenerator::prefill`]).
        let chunk_fn = match model.has_fresh_state() {
            true => {
                let fresh = model.fresh_state(&cache);
                cache.set_state(fresh);
                M::chunk_continued_with
            }
            false => M::chunk_with,
        };
        for chunk in schedule(prompt.len(), &shapes.chunks) {
            let fed = &prompt[chunk.start..chunk.start + chunk.n];
            let rows = host_tensor(model, &prompt[..chunk.start], fed, chunk.c, device);
            let len = shapes.chunk_len(chunk);
            before(&mut cache, len);
            let (l, state) = chunk_fn(
                model,
                ids(&padded(prompt, chunk), device),
                index(chunk.start, device),
                index(chunk.n - 1, device),
                rows,
                len,
                &cache,
            );
            cache.set_state(state);
            logits = Some(l);
        }
        try_read(logits.expect("a chunk"))
    })?;
    out.decode(steps, |token, step| {
        let position = prompt.len() + step;
        let rows = host_tensor(model, &history, &[token], 1, device);
        history.push(token);
        let len = shapes.step_len(position);
        before(&mut cache, len);
        let (l, state) = model.step_with(
            ids(&[token], device),
            index(position, device),
            rows,
            len,
            &cache,
        );
        cache.set_state(state);
        try_read(l)
    })?;
    Ok((out, cache))
}

/// Whether a pass needs [`FixedShapeDecoder::caught_up`] first: the first pass attending past the
/// model's [`FixedShapeDecoder::catch_up_past`] after one attending to no more (or after the
/// start, or after the state was set from elsewhere: [`Self::forget`]).
#[derive(Clone, Copy, Debug)]
pub(crate) enum CatchUp {
    /// The model never catches up ([`FixedShapeDecoder::catch_up_past`] is none).
    Disabled,
    /// The last pass attended to at most `past` positions (or there was none yet, or the state
    /// was set from elsewhere: [`Self::forget`]).
    Short { past: usize },
    /// The last pass attended past `past` positions.
    Long { past: usize },
}

impl CatchUp {
    pub(crate) fn new(past: Option<usize>) -> Self {
        match past {
            None => Self::Disabled,
            Some(past) => Self::Short { past },
        }
    }

    /// Before a pass attending to `len` positions: whether to catch up first. Each call is taken
    /// to be followed by that pass.
    pub(crate) fn before(&mut self, len: usize) -> bool {
        let (past, was_long) = match *self {
            Self::Disabled => return false,
            Self::Short { past } => (past, false),
            Self::Long { past } => (past, true),
        };
        if len > past {
            *self = Self::Long { past };
            !was_long
        } else {
            *self = Self::Short { past };
            false
        }
    }

    /// The state changed other than by passes: the next longer pass catches up.
    pub(crate) fn forget(&mut self) {
        if let Self::Long { past } = *self {
            *self = Self::Short { past };
        }
    }
}

/// How many of a prompt's chunk boundaries a cache can be gone on from ([`Kept`]). Two: a
/// conversation's next prompt often parts from the one before a few tokens before its end (where the
/// reply was to begin), which can be just short of the last boundary.
const KEPT: usize = 2;

/// What lets a cache go on from the middle of the sequence it holds: copies, on the card, of its
/// running state ([`FixedShapeCache::running`]) at the last [`KEPT`] boundaries of the prompt read
/// into it. Every other state tensor holds a row a position, which later tokens leave in place. A
/// boundary is a multiple of the largest chunk, so a sequence read on from one is cut into the chunks
/// the whole of it would be, and gives the same bits.
pub(crate) struct Kept {
    which: Vec<usize>,
    copies: [Vec<TtTensor>; KEPT],
    /// The position each of `copies` is of.
    at: [Option<usize>; KEPT],
    /// The position the running state itself is at, if it is known.
    now: Option<usize>,
}

impl Kept {
    /// The copies' buffers for `cache`, made before its traces are captured.
    pub(crate) fn new<B: TracedBackend, C: FixedShapeCache<B>>(
        cache: &C,
        device: &TtDevice,
    ) -> Self {
        let (which, state) = (cache.running(), cache.state());
        let copies = [(); KEPT].map(|()| {
            let of = which.iter().map(|&i| &state[i]);
            of.map(|t| float_input(&Tensor::<B, 4>::zeros(t.dims(), (device, t.dtype()))))
                .collect()
        });
        Self {
            which,
            copies,
            at: [None; KEPT],
            now: None,
        }
    }

    /// Its copies' buffers, a boundary's after another's.
    pub(crate) fn tensors(&self) -> impl Iterator<Item = &TtTensor> {
        self.copies.iter().flatten()
    }

    /// [`Kept::new`] for `cache` over the buffers `of`, as [`Kept::tensors`] gave them, taken from its
    /// front. `None` where there are too few.
    pub(crate) fn over<B: Backend, C: FixedShapeCache<B>>(
        cache: &C,
        of: &mut impl Iterator<Item = TtTensor>,
    ) -> Option<Self> {
        let which = cache.running();
        let mut copies = [(); KEPT].map(|()| Vec::new());
        for c in &mut copies {
            c.extend(of.by_ref().take(which.len()));
        }
        let whole = copies.iter().all(|c| c.len() == which.len());
        whole.then_some(Self {
            which,
            copies,
            at: [None; KEPT],
            now: None,
        })
    }

    /// The furthest position, at most `common` and a multiple of `chunk`, that the sequence can be
    /// gone on from: the caller's rows below `common` are in the cache.
    pub(crate) fn resumes(&self, common: usize, chunk: usize) -> usize {
        match self.which.is_empty() {
            true => common / chunk * chunk,
            false => self
                .at
                .iter()
                .flatten()
                .copied()
                .filter(|&at| at <= common)
                .max()
                .unwrap_or(0),
        }
    }

    /// Put `set`'s running state where it was at `start`, before tokens are fed from there on. At 0
    /// the first chunk or [`FixedShapeDecoder::fresh_state`] resets it.
    pub(crate) fn go_to(
        &mut self,
        set: &SharedStateTraces<Key>,
        start: usize,
    ) -> Result<(), GenerateError> {
        // What was kept of tokens past `start` is another sequence's from here on.
        for at in &mut self.at {
            at.take_if(|at| *at > start);
        }
        if start == 0 || self.which.is_empty() || self.now == Some(start) {
            return Ok(());
        }
        let Some(i) = self.at.iter().position(|&at| at == Some(start)) else {
            return Err(GenerateError::Refused(format!(
                "tokens from position {start} on: the state there is not kept ({:?} are)",
                self.at
            )));
        };
        self.now = None;
        set.restore_state(&self.which, &self.copies[i])?;
        self.now = Some(start);
        Ok(())
    }

    /// The boundaries kept, but for a model with no running state, which needs none.
    pub(crate) fn boundaries(&self) -> Vec<usize> {
        self.at.iter().flatten().copied().collect()
    }

    /// Copy what is kept at `position` into `to`, tensors as these.
    pub(crate) fn give(&self, position: usize, to: &[TtTensor]) -> Result<(), GenerateError> {
        SharedStateTraces::<Key>::new(to.to_vec())?.write_state(self.kept_at(position)?)?;
        Ok(())
    }

    /// What is kept at `position`.
    pub(crate) fn kept_at(&self, position: usize) -> Result<&[TtTensor], GenerateError> {
        match self.at.iter().position(|&at| at == Some(position)) {
            Some(i) => Ok(&self.copies[i]),
            None => Err(GenerateError::Refused(format!(
                "the state at position {position}, where {:?} are kept",
                self.at
            ))),
        }
    }

    /// The sequence is to be another: what to write its running state into, and [`Self::given`] then says
    /// where that is.
    pub(crate) fn give_way(&mut self) -> &[TtTensor] {
        self.forget();
        &self.copies[0]
    }

    pub(crate) fn given(&mut self, position: usize) {
        self.at[0] = Some(position);
    }

    /// The sequence is another now, `from` its running state at `position`: the one place it can be
    /// gone on from.
    pub(crate) fn take(&mut self, position: usize, from: &[TtTensor]) -> Result<(), GenerateError> {
        SharedStateTraces::<Key>::new(self.give_way().to_vec())?.write_state(from)?;
        self.given(position);
        Ok(())
    }

    /// Nothing says what the cache holds.
    pub(crate) fn forget(&mut self) {
        (self.at, self.now) = ([None; KEPT], None);
    }

    /// The running state is on its way elsewhere: [`Self::arrived`] says where, if it gets there.
    pub(crate) fn leave(&mut self) {
        self.now = None;
    }

    /// The tokens before `position` have been fed; `keep` the state there, in place of the
    /// earliest kept.
    pub(crate) fn arrived(
        &mut self,
        set: &SharedStateTraces<Key>,
        position: usize,
        keep: bool,
    ) -> Result<(), GenerateError> {
        self.now = Some(position);
        if !keep || self.which.is_empty() || self.at.contains(&Some(position)) {
            return Ok(());
        }
        let i = (0..KEPT).min_by_key(|&i| self.at[i]).expect("two places");
        self.at[i] = None;
        set.save_state(&self.which, &self.copies[i])?;
        self.at[i] = Some(position);
        Ok(())
    }
}

/// `tokens` from position `start` on as `buckets` cut them ([`schedule`]).
pub(crate) fn schedule_from(start: usize, tokens: usize, buckets: &[usize]) -> Vec<Chunk> {
    let mut chunks = schedule(tokens, buckets);
    chunks.iter_mut().for_each(|c| c.start += start);
    chunks
}

/// Whether the state after chunk `i` of `chunks` is one to keep ([`Kept`]): at a boundary, with
/// fewer than [`KEPT`] boundaries after it.
pub(crate) fn keeps(chunks: &[Chunk], i: usize, largest: usize) -> bool {
    let end = |c: &Chunk| c.start + c.n;
    let boundary = |c: &&Chunk| end(c) % largest == 0;
    boundary(&&chunks[i]) && chunks[i + 1..].iter().filter(boundary).count() < KEPT
}

/// The sequence of `history`'s tokens before `start`, then `tokens`; refused where `history` is
/// shorter, or `start` is not a multiple of the largest chunk.
pub(crate) fn sequence(
    history: &[i32],
    tokens: &[i32],
    start: usize,
    shapes: &Shapes,
) -> Result<Vec<i32>, GenerateError> {
    let largest = shapes.largest_chunk();
    if start > history.len() || start % largest != 0 {
        return Err(GenerateError::Refused(format!(
            "a prompt gone on with from position {start}, after {} tokens in chunks of {largest}",
            history.len()
        )));
    }
    let whole = [&history[..start], tokens].concat();
    check_request(&whole, 1, shapes.max_len)?;
    if tokens.is_empty() {
        return Err(GenerateError::Refused("no tokens to read".into()));
    }
    Ok(whole)
}

/// Which trace of a [`TracedGenerator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Key {
    /// The one-token step attending to this many positions.
    Step(usize),
    /// A chunk of `c` tokens attending to `len` positions.
    Chunk { c: usize, len: usize },
    /// A prompt's start ([`FixedShapeDecoder::fresh_state`]), before its first chunk.
    Fresh,
    /// The state caught up for a longer pass ([`FixedShapeDecoder::caught_up`]).
    CatchUp,
    /// The kept tokens of the last round settled, then a pass of tokens that may yet be refused,
    /// attending to this many positions ([`FixedShapeDecoder::round_with`]).
    Round(usize),
    /// The guesses for the round after it, attending to this many positions.
    Guess(usize),
    /// The kept tokens of the last round settled ([`FixedShapeDecoder::settled`]).
    Settle,
}

/// A backend whose steps a [`TracedGenerator`] captures: `TtBackend`, and `burn_tt::Tt` (burn-fusion
/// over it), whose tensors resolve to the device's own. Resolving inside a capture runs what the
/// fusion stream holds, so the trace records it.
pub trait TracedBackend: Backend<Device = TtDevice> + burn_tt::storage::StorageBackend {
    /// The device tensor of a float primitive.
    fn float_native(t: Self::FloatTensorPrimitive) -> TtTensor;
    /// The device tensor of an int primitive.
    fn int_native(t: Self::IntTensorPrimitive) -> TtTensor;
    /// A float device tensor as this backend's: one made outside its ops (an exchange between cards).
    fn from_native(t: TtTensor) -> Self::FloatTensorPrimitive;
}

impl TracedBackend for TtBackend {
    fn float_native(t: TtTensor) -> TtTensor {
        t
    }
    fn int_native(t: TtTensor) -> TtTensor {
        t
    }
    fn from_native(t: TtTensor) -> TtTensor {
        t
    }
}

impl TracedBackend for Tt {
    fn float_native(t: Self::FloatTensorPrimitive) -> TtTensor {
        burn_tt::resolve_float_tensor(&t)
    }
    fn int_native(t: Self::IntTensorPrimitive) -> TtTensor {
        burn_tt::resolve_int_tensor(&t)
    }
    fn from_native(t: TtTensor) -> Self::FloatTensorPrimitive {
        burn_tt::register_float_tensor(t)
    }
}

pub(crate) fn float<B: TracedBackend, const D: usize>(t: Tensor<B, D>) -> TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(t) => B::float_native(t),
        TensorPrimitive::QFloat(_) => unreachable!("a quantised tensor is not a step's output"),
    }
}

/// A float trace input made on `B`, resident, as the device tensor the trace reads.
pub(crate) fn float_input<B: TracedBackend, const D: usize>(t: &Tensor<B, D>) -> TtTensor {
    let t = float(t.clone());
    t.ensure_resident();
    t
}

/// A trace input made on `B`, resident, as the device tensor the trace reads.
pub(crate) fn input<B: TracedBackend, const D: usize>(t: &Tensor<B, D, Int>) -> TtTensor {
    let t = B::int_native(t.clone().into_primitive());
    t.ensure_resident();
    t
}

/// Evict unprotected programs from `device`'s program caches before a chunk capture
/// (`burn_tt::clear_unprotected_programs`), so the chunk packs from base 0 and can begin a
/// program segment on its first attempt instead of hitting `TtError::ProgramsScattered` midway
/// through and re-capturing the whole chunk. Engines without a program cache
/// (`TtError::Unsupported`) are skipped.
pub(crate) fn clear_unprotected_programs(device: &TtDevice) -> Result<(), GenerateError> {
    match burn_tt::clear_unprotected_programs(*device) {
        Ok(()) | Err(TtError::Unsupported { .. }) => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// `capture` run with a chunk's traces reusing their own intermediates' GDDR
/// (`burn_tt::set_capture_reuse`, `docs/guide/l1-residency.md`; `TT_CHUNK_REUSE=0` turns it
/// off): a long chunk's scores are held a layer at a time, not every layer's, and their L1
/// residency plans are made over the reused slots (G2), as the steps' are. An engine without it
/// (a mesh) captures as before, unless `TT_CHUNK_REUSE=1` asked for it.
pub(crate) fn with_chunk_reuse<T>(
    device: &TtDevice,
    capture: impl FnOnce() -> Result<T, GenerateError>,
) -> Result<T, GenerateError> {
    let reuse = std::env::var("TT_CHUNK_REUSE").ok();
    let was = match reuse.as_deref() {
        Some("0") => None,
        asked => match burn_tt::set_capture_reuse(*device, true) {
            Ok(was) => Some(was),
            Err(TtError::Unsupported { .. }) if asked != Some("1") => None,
            Err(e) => return Err(e.into()),
        },
    };
    let captured = capture();
    if let Some(was) = was {
        burn_tt::set_capture_reuse(*device, was)?;
    }
    captured
}

/// A chunk's three inputs: its tokens, its first position and its last row.
pub(crate) fn chunk_inputs(tokens: Vec<u32>, chunk: Chunk) -> Vec<InputPayload> {
    vec![
        InputPayload::Bits(tokens),
        InputPayload::Bits(vec![chunk.start as u32]),
        InputPayload::Bits(vec![chunk.n as u32 - 1]),
    ]
}

pub(crate) fn token(out: Vec<OutputPayload>) -> Result<i32, GenerateError> {
    match out.into_iter().next() {
        Some(OutputPayload::Bits(v)) if !v.is_empty() => Ok(v[0] as i32),
        other => Err(GenerateError::Refused(format!(
            "a trace's token came back as {other:?}"
        ))),
    }
}

pub(crate) fn logits(out: Vec<OutputPayload>) -> Result<Vec<f32>, GenerateError> {
    match out.into_iter().next() {
        Some(OutputPayload::F32(v)) => Ok(v),
        other => Err(GenerateError::Refused(format!(
            "a trace's logits came back as {other:?}"
        ))),
    }
}

/// Where the build called `build` of `model` begins on `device`, every weight there: `None` where `model` keeps
/// no snapshot, or none are made ([`burn_tt::snapshot`]).
pub(crate) fn snapshot_point<B: TracedBackend, M: FixedShapeDecoder<B>>(
    model: &M,
    build: &str,
    device: &TtDevice,
) -> Result<Option<burn_tt::snapshot::Point>, GenerateError> {
    let Some(of) = (model.snapshot_identity()).filter(|_| burn_tt::snapshot::enabled()) else {
        return Ok(None);
    };
    B::sync(device).map_err(|e| GenerateError::Refused(format!("the weights: {e:?}")))?;
    Ok(burn_tt::snapshot::Point::here(&[*device], &of, build))
}

/// A cache of `model` over the state a snapshot gave back, that state, and the kept boundaries' copies: taken
/// from the front of `tensors`, the state then [`Kept::tensors`]. `None` where they are not a cache's.
#[allow(clippy::type_complexity)]
pub(crate) fn cache_over<B: TracedBackend, M: FixedShapeDecoder<B>>(
    model: &M,
    max_len: usize,
    tensors: &mut impl Iterator<Item = TtTensor>,
    device: &TtDevice,
) -> Option<(M::Cache, Vec<TtTensor>, Kept)> {
    // For what a cache is besides its state; the state it made is dropped.
    let mut cache = model.new_cache(max_len, device);
    let shape = |t: &Tensor<B, 4>| (t.dims().to_vec(), t.dtype());
    let made: Vec<_> = cache.state().iter().map(shape).collect();
    let state: Vec<TtTensor> = tensors.by_ref().take(made.len()).collect();
    let alike = |(t, made): (&TtTensor, &(Vec<usize>, DType))| {
        t.shape().to_vec() == made.0 && t.dtype() == made.1
    };
    if state.len() != made.len() || !state.iter().zip(&made).all(alike) {
        return None;
    }
    let of = |t: &TtTensor| Tensor::new(TensorPrimitive::Float(B::from_native(t.clone())));
    cache.set_state(state.iter().map(of).collect());
    let kept = Kept::over(&cache, tensors)?;
    Some((cache, state, kept))
}

/// A decoder's step and its prefill chunks, captured once as traces over one cache on the card,
/// then replayed for any prompt and any number of tokens: see the module documentation.
///
/// Building one captures a trace per chunk size and one per step length; they share the program
/// cache (`burn_tt::SharedStateTraces`), so the sizes a model can keep together are bounded by it
/// (`footprint`). A capture runs its step once and writes the cache, which a generation never
/// relies on: every position it reads was written by its own prompt or steps first.
///
/// `B` is the backend the model runs on while it is captured: `burn_tt::Tt` (the default, whose
/// fusion stream each capture runs to its end before the capture closes, and whose fusers make the
/// step `TtBackend`'s bit for bit or faster), or `TtBackend`.
pub struct TracedGenerator<'m, M: FixedShapeDecoder<B>, B: TracedBackend = Tt> {
    model: &'m M,
    shapes: Shapes,
    /// The caches the traces read and write: one, or two for
    /// [`TracedGenerator::with_private_prefill`].
    caches: Vec<M::Cache>,
    sets: Vec<SharedStateTraces<Key>>,
    /// Which of `sets` holds the chunks.
    prefill: usize,
    /// How each trace's second output, its next token, is chosen.
    sampler: Sampler,
    /// The numeric contract every trace was captured under ([`Self::numerics`]).
    numerics: burn_tt::Numerics,
    /// The sampled choices captured after the traces.
    choices: SampledChoices,
    /// The sequence's tokens fed so far, for a decoder that takes host rows
    /// ([`FixedShapeDecoder::host_rows`]): what each one's rows are computed after.
    history: std::sync::Mutex<Vec<i32>>,
    /// Whether each of `sets`' caches is caught up for a longer pass
    /// ([`FixedShapeDecoder::catch_up_past`]), whose trace is [`Key::CatchUp`].
    catch_up: Vec<std::cell::RefCell<CatchUp>>,
    /// Where the last round's tokens begin ([`Self::round`]), until they are settled.
    pending: std::cell::Cell<Option<usize>>,
    /// The trace that chose last, and the position of the token it was fed last.
    chose: std::cell::Cell<Option<(Key, usize)>>,
    /// Where the chunks' cache can be gone on from ([`Self::resumes`]).
    kept: std::cell::RefCell<Kept>,
    /// Earlier sequences ([`Self::keep_sequences`]).
    saved: std::cell::RefCell<Saved>,
}

/// Sampler traces, by the trace whose logits they read (its address, fixed for the generator's
/// life) and the cut-offs.
type SamplerTraces =
    std::collections::HashMap<(usize, bool, bool), Option<burn_tt::TracedInference>>;

/// The sampled choices ([`choose_with`]) made on the card from the logits a trace left in its first
/// output: [`TracedGenerator`]'s, and a [`crate::pipeline::TracedPipeline`]'s last stage's.
pub(crate) struct SampledChoices {
    /// The choice captured after each trace, by the trace and the cut-offs its sampler applies
    /// ([`cut_offs`]): reading the logits the trace leaves in its output, its inputs the noise and
    /// the parameters, its output the token. Captured at a trace's first sampled pick; `None` where
    /// the capture was refused, whose picks stay eager.
    traces: std::cell::RefCell<SamplerTraces>,
    /// Whether sampled picks replay their captured choices.
    capture: std::cell::Cell<bool>,
}

impl SampledChoices {
    pub(crate) fn new() -> Self {
        Self {
            traces: Default::default(),
            capture: std::cell::Cell::new(true),
        }
    }

    pub(crate) fn set_capture(&self, on: bool) {
        self.capture.set(on);
    }

    /// The choices captured so far, and those whose capture was refused.
    pub(crate) fn counts(&self) -> (usize, usize) {
        let s = self.traces.borrow();
        let captured = s.values().filter(|t| t.is_some()).count();
        (captured, s.len() - captured)
    }

    /// The token `sampler`, which draws, chooses from the logits `trace`'s last replay left on the
    /// card, its noise read from `draws`. Only the token is read back.
    pub(crate) fn choose(
        &self,
        trace: &burn_tt::TracedInference,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        // On two cards a column-parallel head leaves its logits split by columns: the captured
        // choice holds their join, each of its replays joining this replay's columns.
        let logits = trace.output_tensor(0)?;
        let x = Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(logits));
        let vocab = x.dims()[1];
        let (k, p) = cut_offs(sampler, vocab);
        let key = (trace as *const burn_tt::TracedInference as usize, k, p);
        let (noise, layout) = gumbel_values(draws, vocab, sampler);
        let values = SamplerInputs::<TtBackend>::values(sampler, vocab);
        // A replay of the choice captured after this trace: the noise and the parameters written,
        // the token read back, no host work an op.
        let capture = self.capture.get();
        if let Some(Some(chosen)) = self.traces.borrow().get(&key).filter(|_| capture) {
            let mut payloads = vec![InputPayload::F32(noise)];
            payloads.extend(values.iter().map(|&v| InputPayload::F32(vec![v])));
            return token(chosen.run_outputs(payloads, &[0])?.outputs);
        }
        let device = x.device();
        let g = Tensor::<TtBackend, 2>::from_data(TensorData::new(noise, layout), &device);
        let params = SamplerInputs::<TtBackend>::of(sampler, vocab, &device);
        let tried = self.traces.borrow().contains_key(&key);
        if capture && !tried {
            // The first sampled pick after this trace: the choice captured (its run is this
            // pick), its inputs the noise and the parameters; refused, it stays eager.
            let native = |t: &Tensor<TtBackend, 2>| match t.clone().into_primitive() {
                TensorPrimitive::Float(t) => t,
                TensorPrimitive::QFloat(_) => unreachable!("the sampler's inputs are F32"),
            };
            let mut held = vec![native(&g), native(&params.inv_temperature)];
            held.extend(params.top_k.iter().map(native));
            held.extend(params.top_p.iter().map(native));
            let refs: Vec<&burn_tt::TtTensor> = held.iter().collect();
            let captured = burn_tt::TracedInference::capture(&refs, || {
                vec![choose_with(x.clone(), &params, g.clone()).into_primitive()]
            });
            match captured {
                Ok((chosen, out)) => {
                    self.traces.borrow_mut().insert(key, Some(chosen));
                    return token(out);
                }
                Err(e) => {
                    if std::env::var_os("TT_MODELS_TRACE").is_some() {
                        eprintln!("the sampled choice stays eager: its capture was refused: {e}");
                    }
                    self.traces.borrow_mut().insert(key, None);
                }
            }
        }
        let next = choose_with(x, &params, g);
        Ok(next
            .into_data()
            .to_vec::<i32>()
            .map_err(|e| GenerateError::Refused(format!("a sampled token came back as {e:?}")))?[0])
    }
}

impl<'m, B: TracedBackend, M: FixedShapeDecoder<B>> TracedGenerator<'m, M, B> {
    /// Capture `model`'s step at each length and a chunk of each size `shapes` names, over one
    /// cache on `device`. The cache's state is F32 or BF16 (the performance contract's cache, in
    /// two-byte slots); a block-float one would be unpacked by each replay's write-back.
    pub fn new(model: &'m M, shapes: &Shapes, device: &TtDevice) -> Result<Self, GenerateError> {
        Self::build(model, shapes, device, false, Sampler::Greedy)
    }

    /// [`Self::new`] choosing each next token on the card by `sampler`
    /// ([`Self::generate_tokens`]); [`Self::new`] chooses greedily.
    pub fn with_sampler(
        model: &'m M,
        shapes: &Shapes,
        device: &TtDevice,
        sampler: Sampler,
    ) -> Result<Self, GenerateError> {
        Self::build(model, shapes, device, false, sampler)
    }

    /// [`Self::new`] with the chunks capturing over a second cache that the step never reads: a
    /// generation that is wrong by construction, the negative control of the shared cache.
    #[doc(hidden)]
    pub fn with_private_prefill(
        model: &'m M,
        shapes: &Shapes,
        device: &TtDevice,
    ) -> Result<Self, GenerateError> {
        Self::build(model, shapes, device, true, Sampler::Greedy)
    }

    /// Sampled picks replay their captured choices (`true`, the default), or run them eagerly:
    /// for gates that compare the two on one generator. Dev-facing.
    #[doc(hidden)]
    pub fn set_sampler_capture(&self, on: bool) {
        self.choices.set_capture(on);
    }

    /// The sampled choices captured after the traces so far, and those whose capture was refused
    /// (their picks eager): a gate's evidence that a sampled generation replayed its choices.
    pub fn sampler_traces(&self) -> (usize, usize) {
        self.choices.counts()
    }

    /// The numeric contract the traces were captured under (ADR 0006): the model's
    /// ([`FixedShapeDecoder::numerics`]), else the device attachment's.
    pub fn numerics(&self) -> burn_tt::Numerics {
        self.numerics
    }

    /// [`Self::build_under`] under the model's contract, if it was made for one.
    fn build(
        model: &'m M,
        shapes: &Shapes,
        device: &TtDevice,
        private: bool,
        sampler: Sampler,
    ) -> Result<Self, GenerateError> {
        let build = || {
            let (built, point) = Self::build_under(model, shapes, device, private, sampler)?;
            // Once what the build made in passing is gone from the card.
            if let Some(point) = point {
                B::sync(device)
                    .map_err(|e| GenerateError::Refused(format!("the traces' build: {e:?}")))?;
                built.keep(point);
            }
            Ok(built)
        };
        match model.numerics() {
            Some(numerics) => burn_tt::with_numerics(numerics, build),
            None => build(),
        }
    }

    /// The traces a build of `shapes` makes, over one cache.
    fn keys(model: &M, shapes: &Shapes) -> Vec<Key> {
        let steps = shapes.steps.iter();
        let held = model.held_rows() > 0;
        let rounds = steps.clone().filter(|_| held).map(|&l| Key::Round(l));
        let past = model.catch_up_past(shapes.max_len);
        (steps.map(|&l| Key::Step(l)))
            .chain(rounds)
            .chain(held.then_some(Key::Settle))
            .chain(model.has_fresh_state().then_some(Key::Fresh))
            .chain(
                shapes
                    .chunk_keys()
                    .into_iter()
                    .map(|(c, len)| Key::Chunk { c, len }),
            )
            .chain(past.is_some().then_some(Key::CatchUp))
            .collect()
    }

    /// Keep what was just built for the next process ([`Self::put_back`]).
    fn keep(&self, point: burn_tt::snapshot::Point) {
        let set = &self.sets[0];
        let mut tensors = set.state().to_vec();
        tensors.extend(self.kept.borrow().tensors().cloned());
        let traces = set.traces().map(|(key, t)| (format!("{key:?}"), t.into()));
        point.save(&tensors, &traces.collect::<Vec<_>>());
    }

    /// The build [`Self::keep`] kept where `point` is, if there is one of `shapes`: all its chunk sizes, or
    /// those the card took of them ([`Self::capture_chunks`]).
    fn put_back(
        model: &'m M,
        point: &burn_tt::snapshot::Point,
        shapes: &Shapes,
        device: &TtDevice,
        sampler: &Sampler,
        numerics: burn_tt::Numerics,
    ) -> Result<Option<Self>, GenerateError> {
        let fewer = |n: usize| Shapes {
            chunks: shapes.chunks[..n].to_vec(),
            ..shapes.clone()
        };
        let of: Vec<(Shapes, Vec<Key>)> = (1..=shapes.chunks.len())
            .rev()
            .map(fewer)
            .map(|s| (s.clone(), Self::keys(model, &s)))
            .collect();
        let named = |keys: &Vec<Key>| keys.iter().map(|key| format!("{key:?}")).collect();
        let sets: Vec<Vec<String>> = of.iter().map(|(_, keys)| named(keys)).collect();
        let Some(mut kept) = point.restore(&sets) else {
            return Ok(None);
        };
        let which = (sets.iter()).position(|s| {
            s.len() == kept.traces.len() && s.iter().all(|n| kept.traces.contains_key(n))
        });
        let (shapes, keys) = &of[which.expect("restored as one of them")];
        let mut tensors = kept.tensors.into_iter();
        let Some((cache, state, own)) =
            cache_over::<B, M>(model, shapes.max_len, &mut tensors, device)
        else {
            return Ok(None);
        };
        if tensors.next().is_some() {
            return Ok(None);
        }
        let traces = keys.iter().map(|&key| {
            let trace = kept.traces.remove(&format!("{key:?}"));
            (key, trace.expect("restored by these names"))
        });
        let set = SharedStateTraces::new(state)?.with_traces(traces.collect::<Vec<_>>())?;
        let past = model.catch_up_past(shapes.max_len);
        Ok(Some(Self {
            model,
            shapes: shapes.clone(),
            caches: vec![cache],
            sets: vec![set],
            prefill: 0,
            sampler: *sampler,
            numerics,
            choices: SampledChoices::new(),
            history: Default::default(),
            catch_up: vec![std::cell::RefCell::new(CatchUp::new(past))],
            pending: Default::default(),
            chose: Default::default(),
            kept: std::cell::RefCell::new(own),
            saved: Default::default(),
        }))
    }

    fn build_under(
        model: &'m M,
        shapes: &Shapes,
        device: &TtDevice,
        private: bool,
        sampler: Sampler,
    ) -> Result<(Self, Option<burn_tt::snapshot::Point>), GenerateError> {
        use burn_tt::startup::{span, Stage};
        let _build = span(Stage::Build);
        let numerics = burn_tt::numerics(*device)?;
        let mut shapes = shapes.rounded(|l| model.length_block(l)).checked()?;
        let max_len = shapes.max_len;
        let point = match private {
            true => None,
            false => snapshot_point::<B, M>(model, &format!("a card's, {shapes:?}"), device)?,
        };
        if let Some(point) = &point {
            let back = Self::put_back(model, point, &shapes, device, &sampler, numerics)?;
            if let Some(back) = back {
                return Ok((back, None));
            }
        }
        let mut caches = vec![model.new_cache(max_len, device)];
        if private {
            caches.push(model.new_cache(max_len, device));
        }
        for cache in &mut caches {
            if let Some(t) = cache
                .state()
                .iter()
                .find(|t| !matches!(t.dtype(), DType::F32 | DType::BF16))
            {
                return Err(GenerateError::Refused(format!(
                    "a cache in {:?}: traced generation keeps an F32 or BF16 cache",
                    t.dtype()
                )));
            }
            // An eager step of each length and chunk of each size first, so what the model keeps
            // between calls (a weight transposed once for its product, a zero row) is in place
            // before the captures, which then read it rather than make it. Each one is needed even
            // where nothing is kept beside a source (Qwen4's four layers,
            // 2026-12-08): with none, the first capture refused a model table's first upload
            // (run `1796692371`); with the first only, each chunk's plan pass made that chunk's
            // state, Chunk(8)'s planned capture was refused for it, and every trace's words moved
            // with the allocations (run `1796692421`). A shape the card refuses is returned by
            // name, so a caller can choose a shorter cache.
            for &len in &shapes.steps {
                burn_tt::may_build()?;
                let _warm = span(Stage::WarmUp);
                noted(format!("warm-up {:?}", Key::Step(len)), || {
                    let rows = host_tensor(model, &[], &[0], 1, device);
                    let (l, state) =
                        model.step_with(ids(&[0], device), index(0, device), rows, len, cache);
                    cache.set_state(state);
                    try_read(l).map_err(|e| {
                        GenerateError::Refused(format!(
                            "the step attending to {len} positions: {e}"
                        ))
                    })
                })?;
            }
            for &len in shapes.steps.iter().filter(|_| model.held_rows() > 0) {
                burn_tt::may_build()?;
                let _warm = span(Stage::WarmUp);
                noted(format!("warm-up {:?}", Key::Round(len)), || {
                    let t = model.held_rows();
                    let rows = host_tensor(model, &[], &vec![0; t], t, device);
                    let (tokens, at) = (ids(&vec![0; t], device), index(1, device));
                    let none = index(0, device);
                    let (l, state) = model.round_with(tokens, at, none, rows, len, cache);
                    cache.set_state(state);
                    cache.set_state(model.settled(index(1, device), cache));
                    try_read(l).map_err(|e| {
                        GenerateError::Refused(format!(
                            "the pass of {t} tokens attending to {len} positions: {e}"
                        ))
                    })
                })?;
            }
            if model.has_fresh_state() {
                burn_tt::may_build()?;
                let _warm = span(Stage::WarmUp);
                cache.set_state(model.fresh_state(cache));
            }
            for (c, len) in shapes.chunk_keys() {
                burn_tt::may_build()?;
                let _warm = span(Stage::WarmUp);
                noted(format!("warm-up {:?}", Key::Chunk { c, len }), || {
                    let rows = host_tensor(model, &[], &[0], c, device);
                    let chunk = match model.has_fresh_state() {
                        true => M::chunk_continued_with,
                        false => M::chunk_with,
                    };
                    let (l, state) = chunk(
                        model,
                        ids(&vec![0; c], device),
                        index(0, device),
                        index(0, device),
                        rows,
                        len,
                        cache,
                    );
                    cache.set_state(state);
                    try_read(l).map_err(|e| {
                        GenerateError::Refused(format!(
                            "the chunk of {c} tokens attending to {len} positions: {e}"
                        ))
                    })
                })?;
            }
            if model.catch_up_past(max_len).is_some() {
                burn_tt::may_build()?;
                let _warm = span(Stage::WarmUp);
                cache.set_state(model.caught_up(cache));
            }
        }
        let mut sets = Vec::with_capacity(caches.len());
        // Plans kept for this model's steps are this model's: another model's steps have the same
        // keys and shapes (`SharedStateTraces::set_plan_scope`).
        let scope = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (
                std::any::type_name::<M>(),
                model as *const M as usize,
                private,
            )
                .hash(&mut h);
            h.finish()
        };
        for cache in &caches {
            let mut set = SharedStateTraces::new(cache.state().into_iter().map(float).collect())?;
            set.set_plan_scope(scope);
            // Whether a prompt has a cache of its own is part of the name: the two builds' first
            // traces find the arena and the units' program caches as differently.
            set.set_plan_name(format!("{}, private {private}", std::any::type_name::<M>()));
            sets.push(set);
        }

        let kept = Kept::new::<B, _>(&caches[caches.len() - 1], device);

        // Each trace's outputs: its logits, then its greedy next token chosen on the card. A
        // sampler draws on the card from the logits where the trace left them
        // ([`Self::decode_token`]): its sort's programs, all held by a capture, would not fit the
        // program cache beside a model's traces.
        let cache = &caches[0];
        for &len in &shapes.steps {
            let token = ids::<B>(&[0], device);
            let position = index::<B>(0, device);
            let rows = host_tensor(model, &[], &[0], 1, device);
            let (tp, pp) = (input(&token), input(&position));
            let rp = rows.as_ref().map(float_input);
            let mut inputs = vec![&tp, &pp];
            inputs.extend(rp.as_ref());
            // The step may be captured twice (a residency plan, then the plan applied: `burn_tt::
            // set_residency`), each run over the same inputs.
            noted(format!("capture {:?}", Key::Step(len)), || {
                sets[0].capture(Key::Step(len), &inputs, || {
                    let (y, state) =
                        model.step_with(token.clone(), position.clone(), rows.clone(), len, cache);
                    let next = greedy(y.clone());
                    (
                        vec![float(y), B::int_native(next.into_primitive())],
                        state.into_iter().map(float).collect(),
                    )
                })
            })?;
        }

        if model.held_rows() > 0 {
            Self::capture_rounds(model, &shapes, &mut sets[0], cache, device)?;
        }

        let prefill = caches.len() - 1;
        let cache = &caches[prefill];
        shapes.chunks = with_chunk_reuse(device, || {
            Self::capture_chunks(model, &shapes, &mut sets[prefill], cache, device)
        })?;
        // The catch-up of each cache, last: its one input, a position (0), names the device.
        let past = model.catch_up_past(max_len);
        if past.is_some() {
            for (set, cache) in sets.iter_mut().zip(&caches) {
                let start = index::<B>(0, device);
                let sp = input(&start);
                noted(format!("capture {:?}", Key::CatchUp), || {
                    set.capture(Key::CatchUp, &[&sp], || {
                        let state = model.caught_up(cache);
                        (Vec::new(), state.into_iter().map(float).collect())
                    })
                })?;
            }
        }
        let catch_up = sets
            .iter()
            .map(|_| std::cell::RefCell::new(CatchUp::new(past)))
            .collect();
        let built = Self {
            model,
            shapes,
            caches,
            sets,
            prefill,
            sampler,
            numerics,
            choices: SampledChoices::new(),
            history: std::sync::Mutex::new(Vec::new()),
            catch_up,
            pending: Default::default(),
            chose: Default::default(),
            kept: std::cell::RefCell::new(kept),
            saved: Default::default(),
        };
        Ok((built, point))
    }

    /// Capture a round ([`Self::round`]) at each length the steps attend to, and [`Key::Settle`].
    fn capture_rounds(
        model: &M,
        shapes: &Shapes,
        set: &mut SharedStateTraces<Key>,
        cache: &M::Cache,
        device: &TtDevice,
    ) -> Result<(), GenerateError> {
        let t = model.held_rows();
        let kept = index::<B>(0, device);
        let kp = input(&kept);
        for &len in &shapes.steps {
            let tokens = ids::<B>(&vec![0; t], device);
            let start = index::<B>(1, device);
            let rows = host_tensor(model, &[], &vec![0; t], t, device);
            let (tp, sp) = (input(&tokens), input(&start));
            let rp = rows.as_ref().map(float_input);
            let mut inputs = vec![&tp, &sp, &kp];
            inputs.extend(rp.as_ref());
            noted(format!("capture {:?}", Key::Round(len)), || {
                set.capture(Key::Round(len), &inputs, || {
                    let (tokens, start) = (tokens.clone(), start.clone());
                    let (y, state) =
                        model.round_with(tokens, start, kept.clone(), rows.clone(), len, cache);
                    let next = greedy(y.clone());
                    (
                        vec![float(y), B::int_native(next.into_primitive())],
                        state.into_iter().map(float).collect(),
                    )
                })
            })?;
        }
        noted(format!("capture {:?}", Key::Settle), || {
            set.capture(Key::Settle, &[&kp], || {
                let state = model.settled(kept.clone(), cache);
                (Vec::new(), state.into_iter().map(float).collect())
            })
        })?;
        Ok(())
    }

    /// Capture a chunk trace for each size and length `shapes` names, over `cache`: the sizes
    /// captured, ascending. A size whose capture the device refuses (a chunk's exchanges past a
    /// sender's descriptors, its programs past the cache) is dropped with every larger one, named
    /// on stderr, its traces released: prompts take the largest that fit ([`schedule`]). The
    /// smallest refused is the build's error.
    fn capture_chunks(
        model: &M,
        shapes: &Shapes,
        set: &mut SharedStateTraces<Key>,
        cache: &M::Cache,
        device: &TtDevice,
    ) -> Result<Vec<usize>, GenerateError> {
        if model.has_fresh_state() {
            // The pass reads the cache alone; its one input, the prompt's start (0), names the
            // device (a trace takes at least one). Its first run, the capture's, starts the next
            // prompt as `prefill` would.
            let start = index::<B>(0, device);
            let sp = input(&start);
            noted(format!("capture {:?}", Key::Fresh), || {
                set.capture(Key::Fresh, &[&sp], || {
                    let state = model.fresh_state(cache);
                    (Vec::new(), state.into_iter().map(float).collect())
                })
            })?;
        }
        let mut kept = shapes.chunks.clone();
        for (c, len) in shapes.chunk_keys() {
            if !kept.contains(&c) {
                break;
            }
            let tokens = ids::<B>(&vec![0; c], device);
            let start = index::<B>(0, device);
            let last = index::<B>(0, device);
            let rows = host_tensor(model, &[], &[0], c, device);
            let (tp, sp, lp) = (input(&tokens), input(&start), input(&last));
            let rp = rows.as_ref().map(float_input);
            let mut inputs = vec![&tp, &sp, &lp];
            inputs.extend(rp.as_ref());
            let probe = PROBE_REFUSE_CHUNKS_FROM.load(std::sync::atomic::Ordering::Relaxed);
            if c < probe {
                clear_unprotected_programs(device)?;
            }
            let got = noted(format!("capture {:?}", Key::Chunk { c, len }), || {
                if c >= probe {
                    return Err(burn_tt::TtError::Device(format!(
                        "chunks of {c} rows (probe_refuse_chunks_from)"
                    )));
                }
                set.capture(Key::Chunk { c, len }, &inputs, || {
                    let chunk = match model.has_fresh_state() {
                        true => M::chunk_continued_with,
                        false => M::chunk_with,
                    };
                    let (y, state) = chunk(
                        model,
                        tokens.clone(),
                        start.clone(),
                        last.clone(),
                        rows.clone(),
                        len,
                        cache,
                    );
                    let next = greedy(y.clone());
                    (
                        vec![float(y), B::int_native(next.into_primitive())],
                        state.into_iter().map(float).collect(),
                    )
                })
            });
            if let Err(e) = got {
                let smaller: Vec<usize> = kept.iter().copied().filter(|&k| k < c).collect();
                // The cache must stay a multiple of the largest chunk (`Shapes::checked`).
                match smaller.last() {
                    Some(&largest) if shapes.max_len % largest == 0 => {
                        eprintln!(
                            "tt-models: chunks of {c} rows refused ({e}); prompts take chunks of \
                             up to {largest}"
                        );
                        for key in set.keys() {
                            if matches!(key, Key::Chunk { c: k, .. } if k >= c) {
                                set.remove(key);
                            }
                        }
                        kept = smaller;
                    }
                    _ => return Err(e.into()),
                }
            }
        }
        Ok(kept)
    }

    pub fn max_len(&self) -> usize {
        self.shapes.max_len
    }

    /// The chunk sizes and step lengths captured, ascending.
    pub fn shapes(&self) -> &Shapes {
        &self.shapes
    }

    pub fn model(&self) -> &M {
        self.model
    }

    /// The cache the traces share (the step's, for [`Self::with_private_prefill`]).
    pub fn cache(&self) -> &M::Cache {
        &self.caches[0]
    }

    /// The state the chunks write, on the card: after [`Self::prefill`], the prompt's cache
    /// (what `crate::batched::TracedBatch` copies into a sequence's slot).
    pub fn prefill_state(&self) -> &[TtTensor] {
        self.sets[self.prefill].state()
    }

    /// What the traces cost each unit: the program-cache bytes they hold together (the bound on
    /// which chunk sizes fit beside each other), and their streams' GDDR bytes.
    pub fn footprint(&self) -> Result<Vec<burn_tt::SetFootprint<String>>, GenerateError> {
        self.sets
            .iter()
            .map(|s| {
                let f = s.footprint()?;
                Ok(burn_tt::SetFootprint {
                    traces: f
                        .traces
                        .into_iter()
                        .map(|(k, u)| (format!("{k:?}"), u))
                        .collect(),
                })
            })
            .collect()
    }

    /// Each trace's name, as `footprint` and `trace_ops` name them, and its number in its
    /// session's startup records (`burn_tt::TracedInference::record_id`; `None` on a device of
    /// several sessions): what joins a trace to its `startup::TraceRecord`.
    pub fn trace_ids(&self) -> Vec<(String, Option<u64>)> {
        let mut out = Vec::new();
        for set in &self.sets {
            for key in set.keys() {
                if let Some(t) = set.get(key) {
                    out.push((format!("{key:?}"), t.record_id().ok()));
                }
            }
        }
        out
    }

    /// Each trace's ops as captured (`burn_tt::TracedInference::ops`), named as `footprint` names
    /// the traces (`Step(64)`, `Chunk { c: 32, len: 64 }`): with their GDDR bytes when the capture counted them
    /// (the profile mode, or `burn_tt::set_count_trace_bytes`).
    pub fn trace_ops(&self) -> Result<Vec<(String, Vec<burn_tt::OpRecord>)>, GenerateError> {
        let mut out = Vec::new();
        for set in &self.sets {
            for key in set.keys() {
                if let Some(t) = set.get(key) {
                    out.push((format!("{key:?}"), t.ops()?));
                }
            }
        }
        Ok(out)
    }

    /// Feed `prompt` from position 0 (as [`schedule`] says) and return the logits after its last
    /// token. Whatever the cache held is overwritten as it is reached.
    pub fn prefill(&self, prompt: &[i32]) -> Result<Vec<f32>, GenerateError> {
        let mut out = None;
        self.feed(prompt, 0, |trace, inputs, last| {
            out = match last {
                true => Some(trace.run_outputs(inputs, &[0])?.outputs),
                false => {
                    trace.run_outputs(inputs, &[])?;
                    None
                }
            };
            Ok(())
        })?;
        logits(out.expect("a chunk"))
    }

    /// The furthest position [`Self::prefill_on`] can go on from, for a prompt whose first `common`
    /// tokens are the last prompt's: a multiple of the largest chunk, at most `common`.
    pub fn resumes(&self, common: usize) -> usize {
        // Steps over a cache of their own leave the chunks' as it was.
        self.kept
            .borrow()
            .resumes(common, self.shapes.largest_chunk())
    }

    /// Keep the prompts read from here on beside the last one, as many as fit in `bytes` of GDDR, the
    /// least recently used given up first, so that sequences taking turns each go on from their own
    /// ([`Self::recalls`]). The positions there is room for: 0, and nothing is kept, where that is less
    /// than one whole cache, or a chunk is not whole tile rows of every state tensor. What was kept on the
    /// card is dropped.
    pub fn keep_sequences(&self, bytes: u64) -> Result<usize, GenerateError> {
        let chunk = self.shapes.largest_chunk();
        let device = self.sets[self.prefill].device();
        let shapes = [PageShapes::of::<B, _>(&self.caches[self.prefill], chunk)];
        self.saved.borrow_mut().leave_card();
        let Some(room) = saved::room(&shapes, bytes, self.shapes.max_len / chunk) else {
            return Ok(0);
        };
        let caches = shapes.into_iter().flatten();
        let caches = caches
            .map(|s| s.make::<B>(room, &device))
            .collect::<Result<_, _>>()?;
        self.saved.borrow_mut().keep_on_card(chunk, caches);
        Ok(room[0] * chunk)
    }

    /// [`Self::keep_sequences`] in `bytes` of the host's memory as well, or instead: what the card gives up
    /// is still there, and comes back by its DMA. The memory is taken as prompts come.
    pub fn keep_on_host(&self, bytes: u64) -> Result<usize, GenerateError> {
        let chunk = self.shapes.largest_chunk();
        let shapes = vec![PageShapes::of::<B, _>(&self.caches[self.prefill], chunk)];
        let of = [&self.sets[self.prefill]];
        let least = self.shapes.max_len / chunk;
        let mut saved = self.saved.borrow_mut();
        Ok(saved.keep_on_host(chunk, shapes, bytes, least, &of)? * chunk)
    }

    /// The furthest position, within its first `common` tokens, that `prompt` can go on from by what
    /// is kept of earlier sequences ([`Self::keep_sequences`]), once [`Self::recall`] has put it back.
    pub fn recalls(&self, prompt: &[i32], common: usize) -> usize {
        self.saved.borrow().furthest(prompt, common)
    }

    /// Put back what is kept of `prompt` within its first `common` tokens in place of the last
    /// prompt's: [`Self::prefill_on`] goes on from the position returned. After an error, only from 0.
    pub fn recall(&self, prompt: &[i32], common: usize) -> Result<usize, GenerateError> {
        let mut saved = self.saved.borrow_mut();
        if saved.is_empty() {
            return Ok(0);
        }
        let mut history = self.history.lock().unwrap();
        let live = std::mem::take(&mut *history);
        let live = live.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let mut kept = self.kept.borrow_mut();
        let loaded = saved.load(
            prompt,
            common,
            live,
            &mut [(&self.sets[self.prefill], &mut kept)],
        );
        match loaded {
            Ok(at) => *history = prompt[..at].to_vec(),
            Err(_) => kept.forget(),
        }
        loaded
    }

    /// Feed `tokens` from position `start` on, the tokens before it the last prompt's
    /// ([`Self::resumes`] says from where) or fed just before: with `pick`, the token its sampler
    /// chooses after them, as [`Self::prefill_token_with`] of the whole prompt chooses it.
    pub fn prefill_on(
        &self,
        tokens: &[i32],
        start: usize,
        pick: Option<(&Sampler, &mut Draws)>,
    ) -> Result<Option<i32>, GenerateError> {
        if let Some((sampler, _)) = &pick {
            check_sampler(sampler)?;
        }
        let (mut pick, mut picked) = (pick, None);
        self.feed(tokens, start, |trace, inputs, last| {
            match pick.take_if(|_| last) {
                Some((sampler, draws)) => picked = Some(self.pick(trace, inputs, sampler, draws)?),
                None => drop(trace.run_outputs(inputs, &[])?),
            }
            Ok(())
        })?;
        if picked.is_some() {
            let mut kept = self.kept.borrow_mut();
            let of = &mut [(&self.sets[self.prefill], &mut *kept)];
            self.saved
                .borrow_mut()
                .save(&self.history.lock().unwrap(), of);
        }
        Ok(picked)
    }

    /// Each chunk of `tokens`, from position `start` on, to `run`: its trace, its inputs, and
    /// whether it is the last. The state is left as [`Kept`] can go on from.
    fn feed(
        &self,
        tokens: &[i32],
        start: usize,
        mut run: impl FnMut(
            &burn_tt::TracedInference,
            Vec<InputPayload>,
            bool,
        ) -> Result<(), GenerateError>,
    ) -> Result<(), GenerateError> {
        // Until every token is fed, the sequence is the one before `start`.
        let whole = {
            let mut history = self.history.lock().unwrap();
            let whole = sequence(&history, tokens, start, &self.shapes)?;
            history.truncate(start);
            whole
        };
        let largest = self.shapes.largest_chunk();
        self.model.prefetch_host_rows(&whole);
        let mut kept = self.kept.borrow_mut();
        let set = &self.sets[self.prefill];
        kept.go_to(set, start)?;
        kept.leave();
        // The state is the one kept at `start`, before any round.
        if self.prefill == 0 {
            self.pending.set(None);
        }
        if start == 0 {
            self.start_prompt()?;
        }
        let chunks = schedule_from(start, tokens.len(), &self.shapes.chunks);
        let mut i = 0;
        with_rows_ahead(self.model, &whole, &chunks, |chunk, rows| {
            let trace = self.chunk_trace(chunk)?;
            let last = i + 1 == chunks.len();
            self.chose.set(None);
            run(trace, chunk_payloads(&whole, chunk, rows), last)?;
            let (c, len) = (chunk.c, self.shapes.chunk_len(chunk));
            self.chose
                .set(Some((Key::Chunk { c, len }, chunk.start + chunk.n - 1)));
            kept.arrived(set, chunk.start + chunk.n, keeps(&chunks, i, largest))?;
            i += 1;
            Ok(())
        })?;
        *self.history.lock().unwrap() = whole;
        Ok(())
    }

    /// A step's inputs: its token and position, and the host's row of the token where the model
    /// takes them, computed after the sequence's tokens before `position`, which it then joins.
    fn step_payloads(
        &self,
        token: i32,
        position: usize,
    ) -> Result<Vec<InputPayload>, GenerateError> {
        self.settle(position)?;
        self.payloads(&[token], position)
    }

    /// [`Self::step_payloads`] of several tokens from `position` on.
    fn payloads(
        &self,
        tokens: &[i32],
        position: usize,
    ) -> Result<Vec<InputPayload>, GenerateError> {
        if self.prefill == 0 {
            self.kept.borrow_mut().leave();
        }
        let mut inputs = vec![
            InputPayload::Bits(tokens.iter().map(|&t| t as u32).collect()),
            InputPayload::Bits(vec![position as u32]),
        ];
        if self.model.host_rows() > 0 {
            let mut history = self.history.lock().unwrap();
            if history.len() < position {
                return Err(GenerateError::Refused(format!(
                    "a step at position {position} after {} tokens: the host's rows need every \
                     earlier token",
                    history.len()
                )));
            }
            history.truncate(position);
            let t0 = std::time::Instant::now();
            let rows = host_rows(self.model, &history, tokens, tokens.len());
            inputs.extend(rows.map(InputPayload::F32));
            burn_tt::profile::host_inputs_took(t0.elapsed());
            history.extend(tokens);
        }
        Ok(inputs)
    }

    /// Start a prompt where the model does so apart from its first chunk
    /// ([`FixedShapeDecoder::has_fresh_state`]): replay [`Key::Fresh`].
    fn start_prompt(&self) -> Result<(), GenerateError> {
        if self.model.has_fresh_state() {
            self.sets[self.prefill]
                .get(Key::Fresh)
                .expect("a model that starts prompts apart has its trace")
                .run_outputs(vec![InputPayload::Bits(vec![0])], &[])?;
        }
        Ok(())
    }

    /// The trace of `chunk`'s size attending to the length [`Shapes::chunk_len`] chooses for it,
    /// its cache caught up for it ([`Self::catch_up`]).
    fn chunk_trace(&self, chunk: Chunk) -> Result<&burn_tt::TracedInference, GenerateError> {
        let len = self.shapes.chunk_len(chunk);
        self.catch_up(self.prefill, len)?;
        Ok(self.sets[self.prefill]
            .get(Key::Chunk { c: chunk.c, len })
            .expect("a trace for every chunk size and length"))
    }

    /// The step attending to `len` positions, its cache caught up for it ([`Self::catch_up`]).
    fn step_trace(&self, len: usize) -> Result<&burn_tt::TracedInference, GenerateError> {
        let trace = self.sets[0]
            .get(Key::Step(len))
            .ok_or_else(|| GenerateError::Refused(format!("no step attending to {len}")))?;
        self.catch_up(0, len)?;
        Ok(trace)
    }

    /// Before a pass of `set` attending to `len` positions: replay [`Key::CatchUp`] where the
    /// pass is the first longer one ([`FixedShapeDecoder::catch_up_past`]) since a shorter one.
    fn catch_up(&self, set: usize, len: usize) -> Result<(), GenerateError> {
        if self.catch_up[set].borrow_mut().before(len) {
            let run = self.sets[set]
                .get(Key::CatchUp)
                .expect("a model that catches up has its trace")
                .run_outputs(vec![InputPayload::Bits(vec![0])], &[]);
            if let Err(e) = run {
                self.catch_up[set].borrow_mut().forget();
                return Err(e.into());
            }
        }
        Ok(())
    }

    /// Replay `trace` with `inputs` and choose its next token on the card: greedy, its own
    /// token output; a sampler, [`choose`] run on the card over its logits where it left them,
    /// with the draw `u`. Only the token is read back. Every trace outputs both its logits and
    /// its greedy token, so any `sampler` chooses from any trace.
    fn pick(
        &self,
        trace: &burn_tt::TracedInference,
        inputs: Vec<InputPayload>,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        if !sampler.draws() {
            return token(trace.run_outputs(inputs, &[1])?.outputs);
        }
        trace.run_outputs(inputs, &[])?;
        self.choices.choose(trace, sampler, draws)
    }

    /// Feed `prompt` from position 0 and return the token the sampler chooses after its last,
    /// on the card (a sampler's noise read from `draws`): only the token is read back.
    pub fn prefill_token(&self, prompt: &[i32], draws: &mut Draws) -> Result<i32, GenerateError> {
        self.prefill_token_with(prompt, &self.sampler, draws)
    }

    /// [`Self::prefill_token`] choosing by `sampler` rather than the generator's own: a request's
    /// sampling (a server's per-request temperature, top-k, top-p), its choice captured after the
    /// trace at its first sampled pick ([`Self::set_sampler_capture`]).
    pub fn prefill_token_with(
        &self,
        prompt: &[i32],
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        let picked = self.prefill_on(prompt, 0, Some((sampler, draws)))?;
        Ok(picked.expect("a prompt has a chunk"))
    }

    /// One token at `position`: the next token the sampler chooses, on the card (`u` its draw),
    /// from the step attending to the fewest positions that include it. Only the token is read
    /// back.
    pub fn decode_token(
        &self,
        token_in: i32,
        position: usize,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        self.decode_token_with(token_in, position, &self.sampler, draws)
    }

    /// [`Self::decode_token`] choosing by `sampler` rather than the generator's own
    /// ([`Self::prefill_token_with`]).
    pub fn decode_token_with(
        &self,
        token_in: i32,
        position: usize,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        check_sampler(sampler)?;
        if position >= self.shapes.max_len {
            return Err(GenerateError::Capacity {
                needed: position + 1,
                max_len: self.shapes.max_len,
            });
        }
        let len = self.shapes.step_len(position);
        let trace = self.step_trace(len)?;
        let fixed = self.step_payloads(token_in, position)?;
        self.chose.set(None);
        let next = self.pick(trace, fixed, sampler, draws)?;
        self.chose.set(Some((Key::Step(len), position)));
        Ok(next)
    }

    /// Choose again after the token at `position`, the last that was fed, only from those `allowed`
    /// ([`choose_among`]).
    pub fn choose_again(
        &self,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        check_sampler(sampler)?;
        let chose = self.chose.get().filter(|&(_, at)| at == position);
        let trace = chose.and_then(|(key, _)| match key {
            Key::Chunk { .. } => self.sets[self.prefill].get(key),
            _ => self.sets[0].get(key),
        });
        let trace = trace.ok_or_else(|| {
            GenerateError::Refused(format!("another choice after position {position}"))
        })?;
        choose_among(trace, [0, 1], allowed, sampler, draws)
    }

    /// The tokens a [`Self::round`] takes, 0 where the model has none.
    pub fn round_tokens(&self) -> usize {
        self.model.held_rows()
    }

    /// Feed `tokens` ([`Self::round_tokens`] of them: the last token chosen, then guesses at those
    /// after it) from `position` on and return the greedy choice after each. Those from the first
    /// wrong guess on are the caller's to refuse, by feeding what follows from an earlier position:
    /// the next round's or step's `position` says how many of these were kept.
    pub fn round(&self, tokens: &[i32], position: usize) -> Result<Vec<i32>, GenerateError> {
        let out = self.run_round(tokens, position, 1)?;
        match out.into_iter().next() {
            Some(OutputPayload::Bits(v)) if v.len() == tokens.len() => {
                Ok(v.into_iter().map(|t| t as i32).collect())
            }
            other => Err(GenerateError::Refused(format!(
                "a round's {} choices came back as {other:?}",
                tokens.len()
            ))),
        }
    }

    /// [`Self::round`]'s logits, a row of the vocabulary a token.
    pub fn round_logits(
        &self,
        tokens: &[i32],
        position: usize,
    ) -> Result<Vec<Vec<f32>>, GenerateError> {
        let all = logits(self.run_round(tokens, position, 0)?)?;
        let row = all.len() / tokens.len();
        Ok(all.chunks(row).map(<[f32]>::to_vec).collect())
    }

    /// A round's output `which`: 0 its logits, 1 its choices.
    fn run_round(
        &self,
        tokens: &[i32],
        position: usize,
        which: usize,
    ) -> Result<Vec<OutputPayload>, GenerateError> {
        let t = self.model.held_rows();
        if t == 0 || tokens.len() != t || position == 0 {
            return Err(GenerateError::Refused(format!(
                "a round of {} tokens at position {position}: this model's take {t}, after a prompt",
                tokens.len()
            )));
        }
        if position + t > self.shapes.max_len {
            return Err(GenerateError::Capacity {
                needed: position + t,
                max_len: self.shapes.max_len,
            });
        }
        let len = self.shapes.step_len(position + t - 1);
        let trace = self.sets[0]
            .get(Key::Round(len))
            .ok_or_else(|| GenerateError::Refused(format!("no round attending to {len}")))?;
        let kept = self.kept_before(position)?;
        self.catch_up(0, len)?;
        let mut inputs = self.payloads(tokens, position)?;
        inputs.insert(2, InputPayload::Bits(vec![kept as u32]));
        // Until the round has run, what is pending is not known; an error leaves it so.
        self.pending.set(None);
        let out = trace.run_outputs(inputs, &[which])?.outputs;
        self.pending.set(Some(position));
        Ok(out)
    }

    /// How many of the last round's tokens lie before `position`: 0 with none pending.
    fn kept_before(&self, position: usize) -> Result<usize, GenerateError> {
        let Some(start) = self.pending.get() else {
            return Ok(0);
        };
        let kept = position.checked_sub(start);
        kept.filter(|&k| k <= self.model.held_rows())
            .ok_or_else(|| {
                GenerateError::Refused(format!(
                    "tokens at position {position} after a round of {} from {start}",
                    self.model.held_rows()
                ))
            })
    }

    /// Before a step at `position`: the last round's tokens before it settled.
    fn settle(&self, position: usize) -> Result<(), GenerateError> {
        let kept = self.kept_before(position)?;
        if self.pending.take().is_some() {
            let trace = self.sets[0].get(Key::Settle);
            let trace = trace.expect("a model with rounds has their settling's trace");
            trace.run_outputs(vec![InputPayload::Bits(vec![kept as u32])], &[])?;
        }
        Ok(())
    }

    /// `steps` tokens after `prompt`, each chosen on the card by the generator's sampler, only
    /// the tokens read back: the greedy ones are [`Self::generate`]'s.
    pub fn generate_tokens(&self, prompt: &[i32], steps: usize) -> Result<Tokens, GenerateError> {
        check_request(prompt, steps, self.shapes.max_len)?;
        let mut draws = match self.sampler {
            Sampler::Sample { seed, .. } => Draws::new(seed),
            Sampler::Greedy => Draws::new(0),
        };
        let mut out = Tokens {
            times: Vec::with_capacity(steps),
            readback: Vec::with_capacity(steps),
            tokens: Vec::with_capacity(steps),
        };
        let (t0, r0) = (Instant::now(), burn_tt::profile::readback_took());
        let mut next = self.prefill_token(prompt, &mut draws)?;
        out.times.push(t0.elapsed());
        out.readback.push(burn_tt::profile::readback_took() - r0);
        out.tokens.push(next);
        for step in 1..steps {
            let (t0, r0) = (Instant::now(), burn_tt::profile::readback_took());
            next = self.decode_token(next, prompt.len() + step - 1, &mut draws)?;
            out.times.push(t0.elapsed());
            out.readback.push(burn_tt::profile::readback_took() - r0);
            out.tokens.push(next);
        }
        Ok(out)
    }

    /// One token at `position` (every earlier position already fed): the logits after it, from
    /// the step attending to the fewest positions that include it ([`Shapes::step_len`]).
    pub fn decode(&self, token: i32, position: usize) -> Result<Vec<f32>, GenerateError> {
        if position >= self.shapes.max_len {
            return Err(GenerateError::Capacity {
                needed: position + 1,
                max_len: self.shapes.max_len,
            });
        }
        self.decode_within(token, position, self.shapes.step_len(position))
    }

    /// [`Self::decode`] by the step attending to `len` positions, whatever the position: for a
    /// position at or past `len` the token does not see itself, a wrong result by construction
    /// (the negative control of the step lengths).
    #[doc(hidden)]
    pub fn decode_within(
        &self,
        token: i32,
        position: usize,
        len: usize,
    ) -> Result<Vec<f32>, GenerateError> {
        let trace = self.step_trace(len)?;
        let fixed = self.step_payloads(token, position)?;
        logits(trace.run_outputs(fixed, &[0])?.outputs)
    }

    /// Greedy decoding: `steps` tokens after `prompt`, as [`generate_fixed`] with the same chunk
    /// sizes computes them (and as the model's growing-cache generation, for a model whose fixed
    /// steps equal it).
    pub fn generate(&self, prompt: &[i32], steps: usize) -> Result<Generation, GenerateError> {
        check_request(prompt, steps, self.shapes.max_len)?;
        let mut out = Generation::new(steps);
        out.step_with(|| self.prefill(prompt))?;
        out.decode(steps, |token, step| self.decode(token, prompt.len() + step))?;
        Ok(out)
    }
}

/// `f` timed as a build event named `label` (`burn_tt::startup::note`), with the tensors it made
/// and kept beside their sources (`burn_tt::kept_made`): what a warm-up is for, and what a capture
/// should no longer make.
pub(crate) fn noted<R>(label: String, f: impl FnOnce() -> R) -> R {
    let (transposes, derived) = burn_tt::kept_made();
    let at = std::time::Instant::now();
    let r = f();
    let (t, d) = burn_tt::kept_made();
    burn_tt::startup::note(
        label,
        at.elapsed(),
        format!(
            "kept {} transposes, {} derived",
            t - transposes,
            d - derived
        ),
    );
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A chunk's rows made while the chunk before it runs are the rows made just before it: every
    /// chunk once, in order, each after its own history. An error ends the prompt at its chunk.
    /// Every `u` of a fine grid drawn on the host: each token's share of them is its probability
    /// among what the cut-offs keep, and nothing else is ever drawn.
    #[test]
    fn a_host_draw_follows_the_cut_distribution() {
        let logits = [1.0f32, 3.0, -2.0, 2.5, 2.5, 0.0, -90.0];
        let shares = |top_k, top_p, temperature: f32| {
            let sampler = super::Sampler::Sample {
                temperature,
                top_k,
                top_p,
                seed: 0,
            };
            let mut n = [0usize; 7];
            for i in 0..100_000 {
                n[super::choose_on_host(&[&logits], &sampler, (i as f64 + 0.5) / 1e5)] += 1;
            }
            n.map(|n| n as f64 / 1e5)
        };
        let of = |kept: &[usize], temperature: f64| {
            let w = |i: usize| (f64::from(logits[i]) / temperature).exp();
            let total: f64 = kept.iter().map(|&i| w(i)).sum();
            std::array::from_fn::<_, 7, _>(|i| if kept.contains(&i) { w(i) / total } else { 0.0 })
        };
        let check = |got: [f64; 7], want: [f64; 7]| {
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 5e-5, "{got:?} for {want:?}");
            }
        };
        check(shares(None, None, 1.0), of(&[0, 1, 2, 3, 4, 5], 1.0));
        check(shares(None, None, 0.5), of(&[0, 1, 2, 3, 4, 5], 0.5));
        // A tie at the edge is kept whole.
        check(shares(Some(2), None, 1.0), of(&[1, 3, 4], 1.0));
        check(shares(Some(4), None, 2.0), of(&[0, 1, 3, 4], 2.0));
        // Token 1 holds about 0.42 of it, and with its two equal followers 0.93.
        check(shares(None, Some(0.3), 1.0), of(&[1], 1.0));
        check(shares(None, Some(0.6), 1.0), of(&[1, 3, 4], 1.0));
        check(shares(Some(1), Some(0.9), 1.0), of(&[1], 1.0));
        assert_eq!(
            super::choose_on_host(&[&logits], &super::Sampler::Greedy, 0.9),
            1
        );
    }

    /// The rule by itself: every token weighed, then sorted.
    fn chosen_plainly(logits: &[f32], sampler: &super::Sampler, u: f64) -> usize {
        let best = super::argmax(logits);
        let super::Sampler::Sample {
            temperature,
            top_k,
            top_p,
            ..
        } = *sampler
        else {
            return best;
        };
        let score = |x: f32| f64::from(x) / f64::from(temperature);
        let top = score(logits[best]);
        let mut kept: Vec<(usize, f64)> = (0..logits.len())
            .filter(|&i| score(logits[i]) >= top - f64::from(super::REACH))
            .map(|i| (i, (score(logits[i]) - top).exp()))
            .collect();
        let sorted = |kept: &[(usize, f64)]| {
            let mut w: Vec<f64> = kept.iter().map(|w| w.1).collect();
            w.sort_by(|a, b| b.total_cmp(a));
            w
        };
        if let Some(k) = top_k.filter(|&k| k < kept.len()) {
            let edge = sorted(&kept)[k - 1];
            kept.retain(|w| w.1 >= edge);
        }
        if let Some(p) = top_p.filter(|&p| p < 1.0) {
            let w = sorted(&kept);
            let mut left = f64::from(p) * w.iter().sum::<f64>();
            let edge = w.iter().find(|w| {
                left -= *w;
                left <= 0.0
            });
            let edge = edge.copied().unwrap_or(0.0);
            kept.retain(|w| w.1 >= edge);
        }
        let mut left = u * kept.iter().map(|w| w.1).sum::<f64>();
        let drawn = kept.iter().find(|w| {
            left -= w.1;
            left < 0.0
        });
        drawn.or(kept.last()).map_or(best, |w| w.0)
    }

    #[test]
    fn a_choice_on_the_host_is_the_rule_whatever_the_logits_and_their_parts() {
        use super::{Draws, Sampler};
        let mut d = Draws::new(11);
        let mut differ = 0;
        for case in 0..400 {
            let n = [1, 5, 511, 1024, 3000][case % 5];
            // Few values, so ties at a cut-off are common, over a spread past `REACH` at times.
            let (levels, spread) = ([4.0, 64.0, 1e6][case % 3], [1.0, 12.0, 80.0][case / 3 % 3]);
            let mut v: Vec<f32> = (0..n)
                .map(|_| (d.draw() * levels).floor() / levels * spread - spread / 2.0)
                .collect();
            match case % 7 {
                1 => v[n / 2] = f32::NAN,
                2 => v[n / 3] = f32::NEG_INFINITY,
                3 => v.fill(-0.0),
                4 => v[..n - 1].fill(f32::NEG_INFINITY),
                _ => {}
            }
            let at = (d.draw() * n as f32) as usize;
            let parts = [&v[..at], &v[at..], &[]];
            let u = f64::from(d.draw());
            for (top_k, top_p) in [
                (None, None),
                (Some(1), None),
                (Some(40), Some(0.9)),
                (Some(700), Some(0.5)),
                (None, Some(0.3)),
                (Some(9000), None),
            ] {
                let s = Sampler::Sample {
                    temperature: [1.0, 0.3, 2.0][case % 3],
                    top_k,
                    top_p,
                    seed: 0,
                };
                let got = super::choose_on_host(&parts, &s, u);
                assert_eq!(got, chosen_plainly(&v, &s, u), "case {case}, {s:?}");
                differ += usize::from(got != super::argmax(&v));
            }
            let greedy = super::choose_on_host(&parts, &Sampler::Greedy, u);
            assert_eq!(greedy, super::argmax(&v), "case {case}, greedy");
        }
        assert!(differ > 400, "{differ} draws off the largest");
    }

    #[test]
    fn rows_made_ahead_are_the_rows_made_in_turn() {
        use crate::qwen4::{model::Qwen4, QWEN4_TOY};
        use burn_flex::{Flex, FlexDevice};
        let model = Qwen4::<Flex>::random(&QWEN4_TOY, &FlexDevice);
        let vocab = QWEN4_TOY.mixer.vocab;
        let prompt: Vec<i32> = (0..21).map(|i| ((7 + 31 * i * i) % vocab) as i32).collect();
        let chunks = schedule(prompt.len(), &[4, 8]);
        assert_eq!(chunks.len(), 3);
        let fed = |c: Chunk| &prompt[c.start..c.start + c.n];
        let mut got = Vec::new();
        with_rows_ahead(&model, &prompt, &chunks, |chunk, rows| {
            got.push((chunk, rows));
            Ok(())
        })
        .unwrap();
        let in_turn = |c: Chunk| host_rows(&model, &prompt[..c.start], fed(c), c.c);
        let want: Vec<_> = chunks.iter().map(|&c| (c, in_turn(c))).collect();
        assert!(want.iter().all(|(_, rows)| rows.is_some()));
        assert_eq!(got, want);
        // The control: a chunk's rows do depend on the tokens before it.
        assert_ne!(
            host_rows(&model, &[], fed(chunks[1]), chunks[1].c),
            want[1].1
        );

        let mut calls = 0;
        let stopped = with_rows_ahead(&model, &prompt, &chunks, |_, _| {
            calls += 1;
            match calls {
                2 => Err(GenerateError::Refused("the second chunk".into())),
                _ => Ok(()),
            }
        });
        assert!(stopped.is_err());
        assert_eq!(calls, 2);
    }

    #[test]
    fn a_prompt_is_fed_by_the_smallest_chunk_that_covers_it() {
        let c = |start, n, c| Chunk { start, n, c };
        assert_eq!(schedule(1, &[4, 8]), [c(0, 1, 4)]);
        assert_eq!(schedule(4, &[4, 8]), [c(0, 4, 4)]);
        assert_eq!(schedule(5, &[4, 8]), [c(0, 5, 8)]);
        assert_eq!(schedule(8, &[4, 8]), [c(0, 8, 8)]);
        assert_eq!(schedule(9, &[4, 8]), [c(0, 8, 8), c(8, 1, 4)]);
        // Whole-tile chunks start on a tile.
        for len in [1, 31, 32, 33, 200, 1016] {
            for chunk in schedule(len, &[8, 32, 128]) {
                assert!(chunk.c % 32 != 0 || chunk.start % 32 == 0, "{chunk:?}");
            }
        }
        assert_eq!(schedule(13, &[4, 8]), [c(0, 8, 8), c(8, 5, 8)]);
        assert_eq!(schedule(16, &[4, 8]), [c(0, 8, 8), c(8, 8, 8)]);
        assert_eq!(schedule(300, &[64, 256]), [c(0, 256, 256), c(256, 44, 64)]);
    }

    /// Every cache a generator is built for gets default chunks it accepts, under the scores'
    /// cap; one 64 does not divide is refused by name.
    #[test]
    fn the_default_chunks_fit_every_cache() {
        let mut caches: Vec<usize> = std::iter::successors(Some(64usize), |l| Some(l * 2))
            .take_while(|&l| l <= 32_768)
            .collect();
        caches.extend([16, 48, 192, 320, 1_000 * 64, 4_032]);
        for max_len in caches {
            let shapes = Shapes::for_cache(max_len).checked().unwrap();
            let largest = *shapes.chunks.last().unwrap();
            assert!(
                largest
                    <= score_cap(max_len)
                        .min(if max_len < LONG_CACHE {
                            256
                        } else {
                            LARGEST_DEFAULT_CHUNK
                        })
                        .min(max_len / 2)
                        .max(max_len.min(64))
            );
            assert_eq!(max_len % largest, 0, "{max_len}");
            assert!(
                shapes.chunks[0] == 64 || shapes.chunks == [max_len],
                "{max_len}"
            );
        }
        let pow2 = |hi: usize| -> Vec<usize> {
            std::iter::successors(Some(64usize), |c| Some(c * 2))
                .take_while(|&c| c <= hi)
                .collect()
        };
        // The measured defaults (2026-11-19): 256 rows under 2,048 positions, then half the
        // cache, 1,024 rows, the scores' cap.
        assert_eq!(Shapes::for_cache(512).chunks, pow2(256));
        assert_eq!(Shapes::for_cache(1024).chunks, pow2(256));
        assert_eq!(Shapes::for_cache(2048).chunks, pow2(1024));
        assert_eq!(Shapes::for_cache(4096).chunks, pow2(1024));
        assert_eq!(Shapes::for_cache(8192).chunks, pow2(512));
        assert_eq!(Shapes::for_cache(16_384).chunks, pow2(256));
        assert_eq!(Shapes::for_cache(128).chunks, [64]);
        assert_eq!(Shapes::for_cache(64).chunks, [64]);
        assert_eq!(Shapes::for_cache(320).chunks, [64]);
        assert_eq!(Shapes::for_cache(32_768).chunks, [64, 128]);
        assert_eq!(Shapes::for_cache(16).chunks, [16]);
        assert!(matches!(
            Shapes::for_cache(100).checked(),
            Err(GenerateError::Refused(_))
        ));
        assert_eq!([8192, 32_768, 1 << 20].map(score_cap), [512, 128, 64]);
    }

    /// `choose` on burn-flex against the contract in f64 (`Sampler::Sample`): top-k with ties,
    /// the nucleus, then the largest of logit over temperature plus noise among what is kept;
    /// draws the contract leaves ambiguous (two scores within 1e-4, an edge within the cut-offs'
    /// resolution or within 1e-5 of `p`) left out. The card's side is `step212_device_sampling`.
    #[test]
    fn a_sampled_choice_is_the_contract_s_on_burn_flex() {
        use burn_flex::{Flex, FlexDevice};
        fn oracle(
            x: &[f32],
            k: Option<usize>,
            p: Option<f32>,
            t: f32,
            g: &[f32],
            w: f64,
            dp: f64,
        ) -> (usize, f64) {
            let y: Vec<f64> = x.iter().map(|&v| v as f64 / t as f64).collect();
            let mut kept: Vec<usize> = (0..y.len()).collect();
            if let Some(k) = k.filter(|&k| k < y.len()) {
                let mut s = y.clone();
                s.sort_by(|a, b| b.total_cmp(a));
                kept.retain(|&i| y[i] >= s[k - 1] - w);
            }
            if let Some(p) = p.filter(|&p| p < 1.0) {
                let top = kept.iter().map(|&i| y[i]).fold(f64::MIN, f64::max);
                let z: f64 = kept.iter().map(|&i| (y[i] - top).exp()).sum();
                let mut order = kept.clone();
                order.sort_by(|&a, &b| y[b].total_cmp(&y[a]));
                let (mut mass, mut edge) = (0.0, top);
                for &i in &order {
                    edge = y[i];
                    mass += (y[i] - top).exp() / z;
                    if mass >= p as f64 + dp {
                        break;
                    }
                }
                kept.retain(|&i| y[i] >= edge - w);
            }
            let mut best = (kept[0], f64::MIN, f64::MIN);
            for &i in &kept {
                let v = y[i] + g[i] as f64;
                if v > best.1 {
                    best = (i, v, best.1);
                } else if v > best.2 {
                    best.2 = v;
                }
            }
            (best.0, best.1 - best.2)
        }
        let (mut compared, mut chosen) = (0, std::collections::BTreeSet::new());
        for (n, seed) in [(50usize, 1u64), (3000, 2), (5_000, 4), (49_152, 3)] {
            let mut s = seed;
            let x: Vec<f32> = (0..n)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((s >> 40) as f32 / (1u64 << 24) as f32) * 12.0 - 6.0
                })
                .collect();
            let mut draws = Draws::new(seed);
            for _ in 0..8 {
                let g = draws.gumbel(n);
                for (t, k, p) in [
                    (1.0, None, None),
                    (0.7, Some(5), None),
                    (1.0, Some(40), Some(0.9)),
                    (1.3, None, Some(0.5)),
                ] {
                    let sampler = Sampler::Sample {
                        temperature: t,
                        top_k: k,
                        top_p: p,
                        seed: 0,
                    };
                    let res = CUT_RESOLUTION as f64 * 2.0;
                    let (want, gap) = oracle(&x, k, p, t, &g, 0.0, 0.0);
                    if gap < 1e-4
                        || [(res, 0.0), (0.0, -1e-5), (0.0, 1e-5)]
                            .iter()
                            .any(|&(w, dp)| oracle(&x, k, p, t, &g, w, dp).0 != want)
                    {
                        continue;
                    }
                    let lt = Tensor::<Flex, 2>::from_data(
                        TensorData::new(x.clone(), [1, n]),
                        &FlexDevice,
                    );
                    let [r, w] = sample_layout(n, &sampler);
                    let mut laid = g.clone();
                    laid.resize(r * w, 0.0);
                    let gt =
                        Tensor::<Flex, 2>::from_data(TensorData::new(laid, [r, w]), &FlexDevice);
                    let got = choose(lt, &sampler, Some(gt))
                        .into_data()
                        .convert::<i32>()
                        .to_vec::<i32>()
                        .unwrap()[0];
                    assert_eq!(got as usize, want, "[1, {n}] {sampler:?}");
                    compared += 1;
                    chosen.insert(got);
                }
            }
        }
        assert!(compared > 70, "{compared} compared");
        // The noise reaches the choice: different draws choose different tokens.
        assert!(chosen.len() > 20, "{} tokens chosen", chosen.len());
    }

    /// The draws made over the host's cores are the stream's, one at a time, and the stream goes
    /// on from where they end.
    #[test]
    fn gumbel_draws_in_parallel_are_the_stream_s() {
        for n in [1usize, 7, 5_000, 200_058] {
            let (mut a, mut b) = (Draws::new(42), Draws::new(42));
            let got = a.gumbel(n);
            let want: Vec<f32> = (0..n)
                .map(|_| {
                    let u = (b.next_bits() as f64 + 0.5) / (1u64 << 24) as f64;
                    (-(-u.ln()).ln()) as f32
                })
                .collect();
            assert_eq!(got, want, "{n}");
            assert_eq!(a.draw(), b.draw(), "{n}: the stream after");
        }
    }

    #[test]
    fn samplers_that_choose_nothing_are_refused_by_name() {
        let sample = |temperature: f32, top_k: Option<usize>, top_p: Option<f32>| Sampler::Sample {
            temperature,
            top_k,
            top_p,
            seed: 0,
        };
        assert!(check_sampler(&Sampler::Greedy).is_ok());
        assert!(check_sampler(&sample(0.7, Some(50), Some(0.9))).is_ok());
        assert!(check_sampler(&sample(1.0, Some(200_000), Some(1.0))).is_ok());
        for (bad, why) in [
            (sample(0.0, None, None), "temperature"),
            (sample(-1.0, None, None), "temperature"),
            (sample(f32::NAN, None, None), "temperature"),
            (sample(f32::INFINITY, None, None), "temperature"),
            (sample(1.0, Some(0), None), "top_k"),
            (sample(1.0, None, Some(0.0)), "top_p"),
            (sample(1.0, None, Some(1.5)), "top_p"),
            (sample(1.0, None, Some(f32::NAN)), "top_p"),
        ] {
            let e = check_sampler(&bad).unwrap_err().to_string();
            assert!(e.contains(why), "{bad:?}: {e}");
        }
    }

    /// A decoder's length block rounds the cache to it and to the largest chunk, and each length
    /// attended to its own block; a block of 1 changes nothing.
    #[test]
    fn shapes_round_up_to_a_decoders_length_block() {
        let flash = |l: usize| if l > 512 { 256 } else { 1 };
        let s = Shapes::new(8320, &[64, 128]).rounded(flash);
        assert_eq!(s.max_len, 8448);
        assert_eq!(s.steps, [64, 128, 256, 512, 1024, 2048, 4096, 8192, 8448]);
        assert_eq!(s.prefixes, s.steps);
        assert!(s.checked().is_ok());
        let s = Shapes::new(8320, &[64, 128])
            .with_steps(&[700, 3000])
            .with_prefixes(&[])
            .rounded(flash);
        assert_eq!(s.steps, [768, 3072, 8448]);
        assert_eq!(s.prefixes, [8448]);
        // A largest chunk past the block: the cache a multiple of both.
        assert_eq!(Shapes::new(8320, &[1024]).rounded(flash).max_len, 9216);
        let plain = Shapes::new(8320, &[64, 128]);
        assert_eq!(plain.rounded(|_| 1), plain);
        assert_eq!(
            Shapes::new(320, &[64]).rounded(flash),
            Shapes::new(320, &[64])
        );
    }

    #[test]
    fn requests_that_do_not_fit_are_refused_by_name() {
        assert!(matches!(
            check_request(&[1, 2, 3], 6, 7),
            Err(GenerateError::Capacity {
                needed: 8,
                max_len: 7
            })
        ));
        assert!(check_request(&[1, 2, 3], 5, 7).is_ok());
        assert!(matches!(
            check_request(&[], 1, 7),
            Err(GenerateError::Refused(_))
        ));
        assert!(matches!(
            Shapes::new(8, &[]).checked(),
            Err(GenerateError::Refused(_))
        ));
        assert!(matches!(
            Shapes::new(8, &[4, 16]).checked(),
            Err(GenerateError::Refused(_))
        ));
        assert_eq!(Shapes::new(8, &[8, 4, 8]).checked().unwrap().chunks, [4, 8]);
        let shapes = Shapes::new(512, &[64]);
        assert_eq!(shapes.steps, [64, 128, 256, 512]);
        assert_eq!(
            [0, 63, 64, 300, 511].map(|p| shapes.step_len(p)),
            [64, 64, 128, 512, 512]
        );
        assert_eq!(Shapes::new(16, &[4]).steps, [16]);
        assert_eq!(shapes.prefixes, shapes.steps);
        // A chunk attends to the smallest length that holds its rows, padding rows included.
        let chunk = |start, n, c| Chunk { start, n, c };
        assert_eq!(
            [
                chunk(0, 1, 64),
                chunk(0, 64, 64),
                chunk(64, 64, 64),
                chunk(128, 10, 64),
                chunk(192, 64, 64),
                chunk(448, 64, 64),
            ]
            .map(|c| shapes.chunk_len(c)),
            [64, 64, 128, 256, 256, 512]
        );
        assert_eq!(
            shapes.chunk_keys(),
            [(64, 64), (64, 128), (64, 256), (64, 512)]
        );
        let whole = Shapes::new(512, &[64, 256]).with_prefixes(&[]);
        assert_eq!(whole.chunk_len(chunk(0, 1, 64)), 512);
        assert_eq!(whole.chunk_keys(), [(64, 512), (256, 512)]);
        assert_eq!(
            Shapes::new(512, &[64, 256])
                .with_prefixes(&[128])
                .chunk_keys(),
            [(64, 128), (64, 512), (256, 512)]
        );
        assert!(matches!(
            Shapes {
                prefixes: vec![128],
                ..Shapes::new(512, &[64])
            }
            .checked(),
            Err(GenerateError::Refused(_))
        ));
        assert_eq!(Shapes::new(64, &[4]).with_steps(&[32]).steps, [32, 64]);
        assert!(matches!(
            Shapes {
                steps: vec![32],
                ..Shapes::new(64, &[4])
            }
            .checked(),
            Err(GenerateError::Refused(_))
        ));
    }

    /// A run of long passes catches up once, on its first pass; a pass attending to no more
    /// starts another, and `past` itself is short.
    #[test]
    fn catch_up_runs_once_per_long_run() {
        let mut c = CatchUp::new(Some(4));
        let got: Vec<bool> = [1, 8, 8, 4, 1, 8]
            .iter()
            .map(|&len| c.before(len))
            .collect();
        assert_eq!(got, [false, true, false, false, false, true]);
    }

    /// `forget` forces short: the next long pass catches up again, short passes do not.
    #[test]
    fn catch_up_forgets_to_short() {
        let mut c = CatchUp::new(Some(4));
        assert!(c.before(8));
        assert!(!c.before(8));
        c.forget();
        assert!(c.before(8));
        assert!(!c.before(1));
        c.forget();
        assert!(!c.before(1));
        assert!(c.before(8));
    }

    /// A model that does not catch up never fires, whatever the lengths.
    #[test]
    fn catch_up_disabled_never_fires() {
        let mut c = CatchUp::new(None);
        for len in [0, 1, 4, 8, 100] {
            assert!(!c.before(len));
            c.forget();
            assert!(!c.before(len));
        }
    }
}
