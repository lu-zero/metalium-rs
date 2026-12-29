//! Rounding chosen against what a whole layer puts out.
//!
//! [`crate::gptq`] rounds each matrix against its own product. A layer is seven of them, with norms
//! and an activation function between: here every value of a layer may move to a neighbour on its
//! grid, and the norms' gains may move a little, to bring the layer's output closer to the original
//! layer's. As in SignRound, each value keeps an unrounded companion that is moved by the sign of
//! the gradient at the rounded one, by steps that shrink to nothing.
//!
//! A group's exponent stays the one it was given. The result is the best seen on sequences the
//! steps did not use, the start among them, so a layer never ends worse there than it began.

use std::collections::HashMap;

use burn::tensor::Tensor;
use burn_flex::Flex;
use rayon::prelude::*;
use tt_layout::bfp::BfpFormat;

use crate::gptq::Rounded;
use crate::grid::{magnitude_bits, GROUP};
use crate::stages::{strayed, Values, Whole};

/// Sequences a step sees, and those the result is chosen on.
const BATCH: usize = 4;
const CHECKED: usize = 8;

/// Times the result is checked on the way.
const CHECKS: usize = 5;

/// How far a value can move over a whole run, in grid steps (each step a share of it, falling
/// linearly to nothing): enough for any to reach the next value, not the one after.
const REACH: f32 = 0.5;

/// How far a norm's gain can move over a whole run, as a share of itself.
const GAIN_REACH: f32 = 0.02;

/// A matrix being tuned.
struct Latent {
    name: String,
    dims: [usize; 2],
    most: f32,
    /// By group, row after row; 0 for a group of zeros, which stays so.
    steps: Vec<f32>,
    /// The unrounded values, in their group's steps.
    values: Vec<f32>,
}

impl Latent {
    fn new(name: &str, dims: [usize; 2], format: BfpFormat, from: &Rounded) -> Self {
        let bits = magnitude_bits(format);
        let n = dims[1];
        let mut steps = vec![0f32; dims[0] * n.div_ceil(GROUP)];
        let mut values = vec![0f32; from.values.len()];
        steps
            .par_chunks_mut(n.div_ceil(GROUP))
            .zip(values.par_chunks_mut(n))
            .zip(from.values.par_chunks(n).zip(from.targets.par_chunks(n)))
            .for_each(|((steps, v), (q, t))| {
                let groups = v.chunks_mut(GROUP).zip(q.chunks(GROUP));
                for ((step, (v, q)), t) in steps.iter_mut().zip(groups).zip(t.chunks(GROUP)) {
                    let largest = q.iter().fold(0f32, |m, x| m.max(x.abs()));
                    if largest == 0.0 {
                        continue;
                    }
                    // The finest step the group's largest value leaves room for.
                    let exponent = (largest.to_bits() >> 23) - (bits - 1);
                    *step = f32::from_bits(exponent << 23);
                    for ((v, q), t) in v.iter_mut().zip(q).zip(t) {
                        *v = q / *step + ((t - q) / *step).clamp(-0.49, 0.49);
                    }
                }
            });
        Self {
            name: name.to_string(),
            dims,
            most: ((1u32 << bits) - 1) as f32,
            steps,
            values,
        }
    }

    fn rounded(&self) -> Vec<f32> {
        let n = self.dims[1];
        let mut out = vec![0f32; self.values.len()];
        out.par_chunks_mut(n)
            .zip(self.values.par_chunks(n))
            .zip(self.steps.par_chunks(n.div_ceil(GROUP)))
            .for_each(|((o, v), steps)| {
                let groups = o.chunks_mut(GROUP).zip(v.chunks(GROUP));
                for ((o, v), step) in groups.zip(steps) {
                    for (o, v) in o.iter_mut().zip(v) {
                        let m = v.round().clamp(-self.most, self.most);
                        // A zero has no sign once packed.
                        *o = if m == 0.0 { 0.0 } else { m * step };
                    }
                }
            });
        out
    }

    fn move_against(&mut self, gradient: &[f32], by: f32) {
        let most = self.most + 0.49;
        self.values
            .par_chunks_mut(4096)
            .zip(gradient.par_chunks(4096))
            .for_each(|(v, g)| {
                for (v, g) in v.iter_mut().zip(g) {
                    if *g != 0.0 {
                        *v = (*v - by * g.signum()).clamp(-most, most);
                    }
                }
            });
    }
}

/// Layer `index` of `model` with its matrices' rounding and its norms' gains tuned over `steps`
/// steps to give `outputs` for `inputs`; and [`strayed`] over the checked sequences before and
/// after. `rounded` holds each matrix (its name, shape and format) as `model` has it.
pub fn tune<M: Whole>(
    model: M,
    index: usize,
    rounded: &[(String, [usize; 2], BfpFormat, Rounded)],
    inputs: &[Tensor<Flex, 3>],
    outputs: &[Tensor<Flex, 3>],
    steps: usize,
) -> (M, f64, f64) {
    let checked = CHECKED.min(inputs.len() / 2).max(1);
    let is_checked = |i: usize| (0..checked).any(|c| c * inputs.len() / checked == i);
    let (check, learn): (Vec<usize>, Vec<usize>) = (0..inputs.len()).partition(|&i| is_checked(i));
    let learn = if learn.is_empty() {
        check.clone()
    } else {
        learn
    };
    let off = |m: &M| {
        let each: Vec<f64> = check
            .par_iter()
            .map(|&i| {
                let y = m.layer(index, inputs[i].clone()).0;
                strayed(y, outputs[i].clone()).into_scalar() as f64
            })
            .collect();
        each.iter().sum::<f64>() / each.len() as f64
    };

    let mut latents: Vec<Latent> = rounded
        .iter()
        .map(|(name, dims, format, r)| Latent::new(name, *dims, *format, r))
        .collect();
    let mut gains: HashMap<String, Values> = model
        .gains(index)
        .into_iter()
        .map(|n| (n.clone(), model.values(&n)))
        .collect();
    let start = off(&model);
    let (mut best, mut least) = (model.clone(), start);
    let mut model = model;
    let mut random = 0x9e37_79b9_7f4a_7c15u64;
    let shortest = inputs.iter().map(|x| x.dims()[1]).min().unwrap_or(0);
    for step in 0..steps {
        let batch: Vec<usize> = (0..BATCH)
            .map(|_| {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                learn[(random >> 32) as usize % learn.len()]
            })
            .collect();
        let of = |set: &[Tensor<Flex, 3>]| {
            let some = batch.iter().map(|&i| set[i].clone().narrow(1, 0, shortest));
            Tensor::cat(some.collect(), 0)
        };
        let (_, gradients) = model.gradients(index, of(inputs), of(outputs));
        // The shares of all steps add up to one.
        let share = 2.0 * (steps - step) as f32 / (steps * (steps + 1)) as f32;
        let mut values = HashMap::new();
        for l in &mut latents {
            l.move_against(&gradients[&l.name], REACH * share);
            values.insert(l.name.clone(), (l.dims.to_vec(), l.rounded()));
        }
        for (name, (_, v)) in &mut gains {
            for (v, g) in v.iter_mut().zip(&gradients[name]) {
                if *g != 0.0 {
                    *v *= 1.0 - GAIN_REACH * share * g.signum() * v.signum();
                }
            }
        }
        values.extend(gains.iter().map(|(n, v)| (n.clone(), v.clone())));
        model = model.with_values(values);
        if (step + 1) * CHECKS / steps > step * CHECKS / steps {
            let now = off(&model);
            if now < least {
                (best, least) = (model.clone(), now);
            }
        }
    }
    (best, start, least)
}
