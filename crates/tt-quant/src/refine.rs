//! A mix of formats quantized as it will run: each layer against what the quantized layers before
//! it really give it.
//!
//! [`crate::bank`] rounds every matrix against the original model's activations, which lets any mix
//! be put together afterwards but leaves each layer unaware of the errors made before it. With the
//! formats chosen, the layers are taken in order and each product's inputs `X'` are the quantized
//! model's. [`Options::align`] also moves the target: not the original weight but the one that gives
//! the original product from those inputs, `min |X' W' - X W|^2 + damping |W' - W|^2`, so
//!
//! ```text
//! W' = W + (X'^T X' + damping)^-1 X'^T (X - X') W
//! ```
//!
//! [`Options::tune`] then adjusts each whole layer ([`crate::tune`]).

use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, Instant};

use burn::tensor::Tensor;
use burn_flex::Flex;
use rayon::prelude::*;
use tt_layout::bfp::BfpFormat;

use crate::bank::tensor;
use crate::calibrate::Sequence;
use crate::gptq::{Factor, DAMP};
use crate::linalg::{add_cross_moment, add_second_moment, product};
use crate::stages::{strayed, Matrix, Whole};
use crate::tune::tune;

#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// Fit each matrix to the original product from the quantized model's inputs.
    pub align: bool,
    /// Steps of [`crate::tune`] a layer.
    pub tune: usize,
}

type Hidden = Tensor<Flex, 3>;

/// A site's inputs summed over a set: `X'^T X'` (its lower triangle at least) and, for
/// [`Options::align`], `X'^T (X - X')`.
pub struct Moment {
    pub width: usize,
    pub own: Vec<f32>,
    pub cross: Option<Vec<f32>>,
}

/// The large products of a layer: nearly all of the work, on the host ([`Host`]) or on a card
/// ([`crate::card::Card`]).
pub trait Products<M> {
    /// Layer `index`: its original weights, where not loaded yet, and the quantized model's.
    fn load(&mut self, index: usize, original: Option<&M>, refined: &M) -> Result<(), String>;
    /// `site`'s moment over the loaded layer's inputs in the original and in the quantized model.
    fn moment(
        &mut self,
        site: &str,
        original: &[Hidden],
        entering: &[Hidden],
    ) -> Result<Moment, String>;
    /// The loaded layer's outputs in both.
    fn step(
        &mut self,
        original: &[Hidden],
        entering: &[Hidden],
    ) -> Result<(Vec<Hidden>, Vec<Hidden>), String>;
}

/// [`Products`] on the host.
pub struct Host<M> {
    align: bool,
    layer: usize,
    models: Option<(M, M)>,
}

impl<M> Host<M> {
    pub fn new(align: bool) -> Self {
        Self {
            align,
            layer: 0,
            models: None,
        }
    }
}

/// Input rows added to a moment at once.
const ROWS: usize = 4096;

fn values(t: Hidden) -> Vec<f32> {
    t.into_data().to_vec::<f32>().expect("F32 activations")
}

impl<M: Whole> Products<M> for Host<M> {
    fn load(&mut self, index: usize, original: Option<&M>, refined: &M) -> Result<(), String> {
        let original = match (original, self.models.take()) {
            (Some(m), _) => m.clone(),
            (None, Some((m, _))) => m,
            (None, None) => return Err("no original weights were loaded".into()),
        };
        self.layer = index;
        self.models = Some((original, refined.clone()));
        Ok(())
    }

    fn moment(
        &mut self,
        site: &str,
        original: &[Hidden],
        entering: &[Hidden],
    ) -> Result<Moment, String> {
        let (first, refined) = self.models.as_ref().ok_or("no layer is loaded")?;
        let at_once = rayon::current_num_threads();
        let mut sum: Option<Moment> = None;
        let (mut xs, mut ds) = (Vec::new(), Vec::new());
        let add = |m: &mut Moment, xs: &mut Vec<f32>, ds: &mut Vec<f32>| {
            add_second_moment(xs, m.width, &mut m.own);
            if let Some(c) = &mut m.cross {
                add_cross_moment(xs, ds, m.width, c);
            }
            xs.clear();
            ds.clear();
        };
        for (o, e) in original.chunks(at_once).zip(entering.chunks(at_once)) {
            let seen: Vec<(Vec<f32>, Option<Vec<f32>>)> = o
                .par_iter()
                .zip(e)
                .map(|(o, e)| {
                    let x = values(refined.site(self.layer, e.clone(), site));
                    let before = self
                        .align
                        .then(|| values(first.site(self.layer, o.clone(), site)));
                    let moved = before.map(|o| o.iter().zip(&x).map(|(o, x)| o - x).collect());
                    (x, moved)
                })
                .collect();
            for ((x, d), e) in seen.iter().zip(e) {
                let width = x.len() / e.dims()[1];
                let m = sum.get_or_insert_with(|| Moment {
                    width,
                    own: vec![0.0; width * width],
                    cross: self.align.then(|| vec![0.0; width * width]),
                });
                xs.extend_from_slice(x);
                ds.extend(d.iter().flatten());
                if xs.len() >= ROWS * width {
                    add(m, &mut xs, &mut ds);
                }
            }
        }
        let mut sum = sum.ok_or("no sequences")?;
        add(&mut sum, &mut xs, &mut ds);
        Ok(sum)
    }

    fn step(
        &mut self,
        original: &[Hidden],
        entering: &[Hidden],
    ) -> Result<(Vec<Hidden>, Vec<Hidden>), String> {
        let (first, refined) = self.models.as_ref().ok_or("no layer is loaded")?;
        let run = |m: &M, set: &[Hidden]| {
            let each = set.par_iter().map(|x| m.layer(self.layer, x.clone()).0);
            each.collect::<Vec<_>>()
        };
        Ok((run(first, original), run(refined, entering)))
    }
}

/// `model` with every matrix in the format `formats` gives its stored matrix, calibrated on
/// `sequences`, its large products computed by `products`.
pub fn refine<M: Whole>(
    model: &M,
    sequences: &[Sequence],
    formats: &BTreeMap<String, BfpFormat>,
    options: Options,
    products: &mut impl Products<M>,
) -> Result<M, String> {
    let matrices = model.matrices();
    // What enters the layer: in the original model, and in the quantized one.
    let mut original: Vec<Hidden> = sequences.iter().map(|s| model.embed(&s.tokens)).collect();
    let mut entering = original.clone();
    let mut refined = model.clone();
    for layer in 0..model.depth() {
        let started = Instant::now();
        let mut rounding = Duration::ZERO;
        let here: Vec<&Matrix> = matrices.iter().filter(|m| m.layer == layer).collect();
        // In the order they run, so each site is read after the matrices before it are rounded.
        let mut sites: Vec<&str> = here.iter().map(|m| m.site).collect();
        sites.dedup();
        let mut rounded = Vec::new();
        products.load(layer, Some(model), &refined)?;
        for site in sites {
            let moment = products.moment(site, &original, &entering)?;
            let on_host = Instant::now();
            let k = moment.width;
            let factor = Factor::new(&moment.own, k);
            if factor.damp > DAMP {
                eprintln!(
                    "layer {layer} {site}: damped by {} for {DAMP}: its second moment is inexact",
                    factor.damp
                );
            }
            let mut weights = HashMap::new();
            for m in here.iter().filter(|m| m.site == site) {
                let w = model.weight(&m.name);
                let [_, n] = w.dims();
                let mut w = w.into_data().to_vec::<f32>().expect("an F32 matrix");
                if let Some(cross) = &moment.cross {
                    let mut b = vec![0f32; k * n];
                    product(k, k, n, (cross, 1, k), (&w, 1, n), &mut b, 0.0);
                    let by = factor.solve(&b, n);
                    w.iter_mut().zip(&by).for_each(|(w, d)| *w += d);
                }
                let format = formats[&m.stored];
                let r = factor.round(&w, n, format);
                weights.insert(m.name.clone(), tensor(r.values.clone(), [k, n]));
                rounded.push((m.name.clone(), [k, n], format, r));
            }
            refined = refined.with_weights(weights);
            rounding += on_host.elapsed();
            products.load(layer, None, &refined)?;
        }
        let (outputs, mut leaving) = products.step(&original, &entering)?;
        let mut tuned = String::new();
        if options.tune > 0 {
            let (best, from, to) =
                tune(refined, layer, &rounded, &entering, &outputs, options.tune);
            refined = best;
            tuned = format!(", tuned from {from:.3e} to {to:.3e}");
            products.load(layer, None, &refined)?;
            leaving = products.step(&original, &entering)?.1;
        }
        (original, entering) = (outputs, leaving);
        let off: Vec<f64> = entering
            .par_iter()
            .zip(&original)
            .map(|(x, want)| strayed(x.clone(), want.clone()).into_scalar() as f64)
            .collect();
        eprintln!(
            "layer {layer}: off by {:.3e}{tuned} in {:.1?}, {rounding:.1?} of it rounding",
            off.iter().sum::<f64>() / off.len() as f64,
            started.elapsed()
        );
    }
    Ok(refined)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bank::plan_format;
    use crate::stages::Stages;
    use burn_flex::FlexDevice;
    use tt_models::llama::{Llama, LlamaConfig};
    use tt_models::quant::bfp_round_trip;

    /// How far the last layer's output is from `model`'s over `set`.
    fn off(model: &Llama<Flex>, other: &Llama<Flex>, set: &[Sequence]) -> f64 {
        let run = |m: &Llama<Flex>, s: &Sequence| {
            (0..m.depth()).fold(Stages::embed(m, &s.tokens), |x, l| m.layer(l, x).0)
        };
        let each = set.iter().map(|s| {
            let far = strayed(run(other, s), run(model, s)).into_scalar();
            far as f64
        });
        each.sum::<f64>() / set.len() as f64
    }

    /// `model` with every matrix drawn from `seed`, as wide as the layers' own draws, which are new
    /// in every process: a failure can then be run again.
    fn drawn(model: Llama<Flex>, seed: u64) -> Llama<Flex> {
        let mut state = seed;
        let mut unit = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        let values = model
            .parameters()
            .into_iter()
            .map(|name| (model.values(&name), name))
            .filter(|((dims, _), _)| dims.len() == 2)
            .map(|((dims, v), name)| {
                let bound = if name.contains("embed") {
                    3f32.sqrt()
                } else {
                    (dims[0] as f32).sqrt().recip()
                };
                let v = v.iter().map(|_| bound * unit()).collect();
                (name, (dims, v))
            })
            .collect();
        model.with_values(values)
    }

    #[test]
    fn each_option_brings_the_layers_closer_and_stays_on_the_grid() {
        let cfg = LlamaConfig {
            hidden: 64,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            ff: 96,
            vocab: 200,
            layers: 3,
            rope_theta: 10_000.0,
            eps: 1e-5,
            tied_head: true,
        };
        let model = drawn(Llama::<Flex>::new(&cfg, &FlexDevice), 7);
        let set: Vec<Sequence> = (0..48)
            .map(|s: usize| Sequence {
                source: "noise".into(),
                tokens: (0..64)
                    .map(|i| ((s * 131 + i * i * 17 + i * 5) % 200) as i32)
                    .collect(),
            })
            .collect();
        // A site alone is what the whole layer sees there.
        let x = Stages::embed(&model, &set[0].tokens);
        for (site, whole) in model.layer(0, x.clone()).1 {
            let alone = model.site(0, x.clone(), &site);
            assert_eq!(values(alone), values(whole), "{site}");
        }
        let formats: BTreeMap<String, BfpFormat> = model
            .matrices()
            .into_iter()
            .map(|m| (m.stored, BfpFormat::Bfp2))
            .collect();
        let far = |align, tune| {
            let options = Options { align, tune };
            let mut host = Host::new(align);
            let q = refine(&model, &set, &formats, options, &mut host).unwrap();
            for m in q.matrices() {
                let (dims, w) = q.values(&m.name);
                let packed = bfp_round_trip(&w, dims[1], plan_format(BfpFormat::Bfp2));
                assert_eq!(packed, w, "{} packs exactly", m.name);
            }
            off(&model, &q, &set)
        };
        let (plain, aligned, tuned) = (far(false, 0), far(true, 0), far(true, 40));
        eprintln!("in order {plain:.4}, aligned {aligned:.4}, tuned {tuned:.4}");
        assert!(aligned < plain, "{aligned} against {plain}");
        assert!(tuned < aligned, "{tuned} against {aligned}");
    }
}
