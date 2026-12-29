//! Choosing the next token from logits: the samplers, their choices on the host and
//! on the card, and their draws.

use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor, TensorData, TensorPrimitive};
use burn_tt::{TtBackend, TtTensor};

#[cfg(doc)]
use super::traced::TracedGenerator;
use super::{try_read, GenerateError};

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
#[derive(Default)]
pub(crate) struct Choices {
    /// Every row's greedy token; empty where only the logits came.
    pub greedy: Vec<i32>,
    /// Every row's short lists (`burn_tt::top_k_candidates`), end to end: of a part of the vocabulary from
    /// each card, with the part's first token. Empty where none came.
    pub lists: Vec<(usize, Vec<f32>)>,
    /// Every row's logits, end to end: a part of the vocabulary from each card. Empty where they were
    /// not read back.
    pub logits: Vec<Vec<f32>>,
    /// How many rows.
    pub rows: usize,
}

impl Choices {
    /// `sampler`'s token after `row`: a draw where it draws ([`choose_on_host`]), none where it is
    /// greedy. `None`, with nothing drawn, where the logits are needed and are not here: the short lists
    /// may not hold the row's `top_k` largest.
    pub fn choose(&self, row: usize, sampler: &Sampler, draws: &mut Draws) -> Option<i32> {
        let Sampler::Sample { top_k, .. } = *sampler else {
            return Some(self.greedy[row]);
        };
        let of = |card: &[f32]| {
            let part = card.len() / self.rows;
            row * part..(row + 1) * part
        };
        if !self.logits.is_empty() {
            let parts: Vec<&[f32]> = self.logits.iter().map(|c| &c[of(c)]).collect();
            return Some(choose_on_host(&parts, sampler, draws.uniform()) as i32);
        }
        let lists: Vec<(usize, &[f32])> =
            (self.lists.iter().map(|(at, c)| (*at, &c[of(c)]))).collect();
        let kept = burn_tt::largest_of_candidates(&lists, top_k?.max(1))?;
        Some(draw_of(kept, sampler, draws.uniform()) as i32)
    }
}

/// The `top_k` up to which a sampler's choice is looked for in the short lists first
/// (`burn_tt::top_k_candidates`): of 200 rows of a 202,048-token vocabulary they held the 100 largest of
/// every one and the 200 largest of 195.
const LISTED: usize = 128;

impl Sampler {
    /// Whether it draws from every logit, or from more of them than the short lists mostly hold.
    pub(crate) fn needs_logits(&self) -> bool {
        matches!(self, Sampler::Sample { top_k, .. } if top_k.is_none_or(|k| k > LISTED))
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
        temperature, top_k, ..
    } = *sampler
    else {
        return best;
    };
    let from = |i: usize| parts[..i].iter().map(|p| p.len()).sum::<usize>();
    let parts_at: Vec<(usize, &[f32])> = (parts.iter().enumerate())
        .map(|(i, &p)| (from(i), p))
        .collect();
    let largest = parts_at.iter().rev().find(|(at, _)| *at <= best);
    let largest = largest.map_or(f32::NAN, |(at, p)| p[best - at]);
    let mut kept: Vec<(usize, f64)> = Vec::new();
    match top_k {
        Some(k) => {
            let edge = kth_of_parts(parts, k);
            for (at, part) in parts_at {
                for (b, block) in part.chunks(BLOCK).enumerate() {
                    if block_max(block) >= edge {
                        let of = block.iter().enumerate().filter(|(_, &x)| x >= edge);
                        let at = at + b * BLOCK;
                        kept.extend(
                            of.filter_map(|(i, &x)| weigh(at + i, x, largest, temperature)),
                        );
                    }
                }
            }
        }
        None => {
            for (at, part) in parts_at {
                let of = part.par_iter().enumerate().with_min_len(8192);
                kept.par_extend(of.filter_map(|(i, &x)| weigh(at + i, x, largest, temperature)));
            }
        }
    }
    draw(kept, sampler, u).unwrap_or(best)
}

/// [`choose_on_host`]'s token where `kept` are the logits it would weigh, by token: a row's `top_k`
/// largest and those equal to the last, no NaN among them.
fn draw_of(kept: Vec<(usize, f32)>, sampler: &Sampler, u: f64) -> usize {
    let mut best = (0, f32::NEG_INFINITY);
    for &(token, x) in &kept {
        if x > best.1 {
            best = (token, x);
        }
    }
    let Sampler::Sample { temperature, .. } = *sampler else {
        return best.0;
    };
    let kept = kept.into_iter();
    let kept = kept.filter_map(|(token, x)| weigh(token, x, best.1, temperature));
    draw(kept.collect(), sampler, u).unwrap_or(best.0)
}

/// `(token, its weight)`, the `largest` logit's 1: none for one past [`REACH`] of it.
fn weigh(token: usize, x: f32, largest: f32, temperature: f32) -> Option<(usize, f64)> {
    let score = |x: f32| f64::from(x) / f64::from(temperature);
    let (of, top) = (score(x), score(largest));
    (of >= top - f64::from(REACH)).then(|| (token, (of - top).exp()))
}

/// `u`'s token among the weights `kept`, by token, after `sampler`'s cut-offs.
fn draw(mut kept: Vec<(usize, f64)>, sampler: &Sampler, u: f64) -> Option<usize> {
    let Sampler::Sample { top_k, top_p, .. } = *sampler else {
        return None;
    };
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
    drawn.or(kept.last()).map(|w| w.0)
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
pub(super) fn total<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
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

    pub(super) fn next_bits(&mut self) -> u32 {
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

/// `sampler`'s token of those `allowed` from the logits after row `row` of the `rows` that a trace's last
/// replay left on the card (`logits`), read back: for a caller that refuses the one that was chosen from all of
/// them. So chosen, the token is as likely as if only those allowed had been there from the first.
pub(crate) fn choose_among(
    logits: TtTensor,
    [row, rows]: [usize; 2],
    allowed: &dyn Fn(usize) -> bool,
    sampler: &Sampler,
    draws: &mut Draws,
) -> Result<i32, GenerateError> {
    let left = Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(logits));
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
