use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::Distribution;
use burn_flex::{Flex, FlexDevice};

use super::layer::parted_attention;
use super::*;
use crate::gemma4::mask;

/// Two sliding layers and a global one, twice; a window shorter than the prompts.
pub(crate) const TINY: GlimmerConfig = GlimmerConfig {
    hidden: 32,
    heads: 4,
    kv_heads: 2,
    head_dim: 8,
    global_every: 3,
    sliding_window: 3,
    rope_theta: 10_000.0,
    global_rope_theta: None,
    ff: 48,
    vocab: 64,
    layers: 6,
    eps: 1e-5,
    post_norm_eps: 1e-8,
    qk_scale: 3.87,
    output_multiplier: 0.5,
    logit_cap: 20.0,
};

/// Every parameter redrawn from N(0, 0.3^2): the initialiser leaves the centred norms' weights
/// at zero, and a model whose every norm is the identity would hide a wrong norm. The numbers are
/// its own: burn-flex's generator is one for the process, and tests beside this one draw from it.
pub(crate) struct Redraw(pub u64);

impl Redraw {
    /// The next number in (0, 1] (SplitMix64).
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64 + f64::EPSILON / 2.0
    }

    /// The next from N(0, 0.3^2) (Box and Muller).
    fn normal(&mut self) -> f32 {
        let (r, turn) = (self.uniform(), self.uniform());
        (0.3 * (-2.0 * r.ln()).sqrt() * (std::f64::consts::TAU * turn).cos()) as f32
    }
}

impl ModuleMapper<Flex> for Redraw {
    fn map_float<const D: usize>(
        &mut self,
        param: Param<Tensor<Flex, D>>,
    ) -> Param<Tensor<Flex, D>> {
        param.map(|t| {
            let shape = t.shape();
            let values = (0..shape.num_elements()).map(|_| self.normal()).collect();
            Tensor::from_data(TensorData::new::<f32, _>(values, shape), &FlexDevice)
        })
    }
}

pub(crate) fn model(cfg: &GlimmerConfig) -> Glimmer<Flex> {
    Glimmer::<Flex>::new(cfg, cfg.layers, &FlexDevice).map(&mut Redraw(7))
}

pub(crate) fn ids(tokens: &[i32]) -> Tensor<Flex, 2, Int> {
    Tensor::from_data(
        TensorData::new(tokens.to_vec(), [1, tokens.len()]),
        &FlexDevice,
    )
}

impl Glimmer<Flex> {
    /// A norm's weight by its checkpoint name without `.weight`.
    pub(crate) fn norm_weight(&self, name: &str) -> Tensor<Flex, 1> {
        if name == "norm" {
            return self.norm.weight().expect("the final norm is scaled");
        }
        let mut path = name.splitn(3, '.');
        let l = &self.layers[path.nth(1).unwrap().parse::<usize>().unwrap()];
        match path.next().unwrap() {
            "input_layernorm" => &l.input_layernorm,
            "post_attention_layernorm" => &l.post_attention_layernorm,
            "pre_feedforward_layernorm" => &l.pre_feedforward_layernorm,
            "post_feedforward_layernorm" => &l.post_feedforward_layernorm,
            other => panic!("{other}"),
        }
        .weight()
    }
}

fn last_logits(model: &Glimmer<Flex>, prompt: &[i32]) -> Vec<f32> {
    let mut cache = model.cache(prompt.len(), DType::F32, &FlexDevice);
    model
        .forward(ids(prompt), &mut cache, DType::F32)
        .into_data()
        .to_vec::<f32>()
        .unwrap()
}

fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

#[test]
fn every_fourth_layer_of_glimmer_1_5_is_global_and_unrotated() {
    let cfg = MUSE_GLIMMER_1_5;
    let global: Vec<usize> = (0..cfg.layers).filter(|&i| cfg.is_global(i)).collect();
    // The model card's 13 global layers, 3, 7, ..., 51 (GETTING_STARTED.md, "Hybrid KV cache").
    assert_eq!(global, (3..52).step_by(4).collect::<Vec<_>>());
    assert!(global.iter().all(|&i| cfg.rope_theta_of(i).is_none()));
    assert_eq!(cfg.rope_theta_of(0), Some(500_000.0));
    assert_eq!(
        cfg.heads * cfg.head_dim,
        4096,
        "q_proj's width is not hidden"
    );
    // `1 / sqrt(hidden / 256)`, as `configuration_muse_glimmer.py` documents it.
    let multiplier = (cfg.hidden as f64 / 256.0).sqrt().recip();
    assert!((cfg.output_multiplier - multiplier).abs() < 1e-15);
}

/// The cache a prompt leaves is what feeding its tokens one at a time leaves, with the window
/// shorter than the prompt: the last token's logits agree to the rounding of sums over other
/// shapes (measured 1.5e-7 to 2.2e-7 over runs), where a misplaced window, a rotated global
/// layer or a cache written at the wrong place moves them by tenths.
#[test]
fn a_prompt_at_once_leaves_the_cache_its_tokens_one_at_a_time_do() {
    let model = model(&TINY);
    let prompt = [3, 17, 42, 5, 9, 60, 1, 33];
    let at_once = last_logits(&model, &prompt);
    let mut cache = model.cache(prompt.len(), DType::F32, &FlexDevice);
    let mut stepped = Vec::new();
    for &token in &prompt {
        stepped = model
            .forward(ids(&[token]), &mut cache, DType::F32)
            .into_data()
            .to_vec::<f32>()
            .unwrap();
    }
    let worst = largest_difference(&at_once, &stepped);
    eprintln!("largest logit difference: {worst:e}");
    assert!(worst < 1e-4, "{worst}");

    // The control: a token the window has passed still reaches the logits through the global
    // layers, so changing it moves them.
    let mut changed = prompt;
    changed[0] = 4;
    let moved = largest_difference(&last_logits(&model, &changed), &at_once);
    eprintln!("the first token changed: {moved:e}");
    assert!(moved > 1e-2, "{moved}");
}

/// One unrotated global layer does not know a position: the last token attends to the set of
/// tokens before it, so its logits do not change when they are reordered (to summation order,
/// measured 1.8e-7). (Over several causal layers the order is no longer hidden: an earlier
/// position's output depends on its own prefix.) Rotating the layer is the control: then the
/// order moves the logits by tenths.
#[test]
fn an_unrotated_global_layer_does_not_see_the_order_of_earlier_tokens() {
    let nope = GlimmerConfig {
        global_every: 1,
        layers: 1,
        ..TINY
    };
    let prompt = [3, 17, 42, 5, 9, 60, 1, 33];
    let reordered = [60, 9, 3, 42, 1, 17, 5, 33];
    let model_nope = model(&nope);
    let worst = largest_difference(
        &last_logits(&model_nope, &prompt),
        &last_logits(&model_nope, &reordered),
    );
    eprintln!("reordered, unrotated: {worst:e}");
    assert!(worst < 1e-4, "{worst}");

    let rotated = model(&GlimmerConfig {
        global_rope_theta: Some(TINY.rope_theta),
        ..nope
    });
    let moved = largest_difference(
        &last_logits(&rotated, &prompt),
        &last_logits(&rotated, &reordered),
    );
    eprintln!("reordered, rotated: {moved:e}");
    assert!(moved > 1e-2, "{moved}");
}

/// `n u / (1 - n u)`, the relative error bound of `n` F32 roundings (`u = 2^-24`).
fn gamma(n: usize) -> f64 {
    let nu = n as f64 * f64::powi(2.0, -24);
    nu / (1.0 - nu)
}

/// How far two computations of one attention on burn-flex's naive path (`attention_naive`:
/// the scores and `P V` as two `block_gemm`s, the scale, the row's max, `exp`, the sum and the
/// division per element) can differ when only the two products' accumulation orders differ (a
/// fold's taller product against `repeat_kv`'s), for each output `[heads, t, d]`. Derived, in
/// f64, from the operands:
///
/// * a score `s_j = sum_c q_c k_jc` of `d` terms is within `gamma(d) S_j` of exact in any order,
///   `S_j = sum_c |q_c k_jc|`, so two orders within `2 gamma(d) S_j`; scaled (one rounding each),
///   within `D = scale max_j S_j (2 gamma(d) + 2u (1 + gamma(d)))`, `j` over the unmasked keys;
/// * `val_j - max` then differs by at most `E = 2 D + 2u R` (its subtraction rounded, `R` the
///   largest `|val_j - max|`, at most `2 scale max_j S_j (1 + gamma(d))(1 + u)`); a softmax
///   moves by a factor within `exp(2E)` for arguments within `E`;
/// * each `p_j` is its own exact softmax within `gamma(l + 4)` (an `exp` within 1 ulp, as
///   glibc's `expf`, two roundings' worth; `l` additions; the reciprocal; the product), so two
///   differ by `p_j ((exp(2E) - 1)(1 + gamma(l + 4)) + 2 gamma(l + 4))`;
/// * `sum_j p_j v_jc` of `l` terms in two orders adds `2 gamma(l) sum_j p_j |v_jc|`; with
///   `sum_j p_j <= 1 + gamma(l + 4)` and `A_c = max_j |v_jc|`, the output differs by at most
///   `A_c ((exp(2E) - 1)(1 + g) + 2g + 2 gamma(l)) (1 + gamma(l)) (1 + g)`, `g = gamma(l + 4)`.
#[allow(clippy::too_many_arguments)]
fn reordered_bound(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    hidden: &[bool],
    [heads, kv_heads, t, l, d]: [usize; 5],
    scale: f64,
) -> Vec<f64> {
    let u = f64::powi(2.0, -24);
    let groups = heads / kv_heads;
    let g = gamma(l + 4);
    let mut bound = vec![0f64; heads * t * d];
    for h in 0..heads {
        let kh = h / groups;
        for i in 0..t {
            let seen: Vec<usize> = (0..l).filter(|&j| !hidden[i * l + j]).collect();
            let s_abs = |j: usize| -> f64 {
                (0..d)
                    .map(|c| (q[(h * t + i) * d + c] as f64 * k[(kh * l + j) * d + c] as f64).abs())
                    .sum()
            };
            let s_max = seen.iter().map(|&j| s_abs(j)).fold(0f64, f64::max);
            let gd = gamma(d);
            let dd = scale * s_max * (2.0 * gd + 2.0 * u * (1.0 + gd));
            let r = 2.0 * scale * s_max * (1.0 + gd) * (1.0 + u);
            let e = 2.0 * dd + 2.0 * u * r;
            let spread = (2.0 * e).exp() - 1.0;
            for c in 0..d {
                let a = seen
                    .iter()
                    .map(|&j| (v[(kh * l + j) * d + c] as f64).abs())
                    .fold(0f64, f64::max);
                bound[(h * t + i) * d + c] = a
                    * (spread * (1.0 + g) + 2.0 * g + 2.0 * gamma(l))
                    * (1.0 + gamma(l))
                    * (1.0 + g);
            }
        }
    }
    bound
}

/// The fold computes what Burn's attention over `repeat_kv`'s copies computes, at 16, 4 and 1
/// query heads a key/value head, with a causal window mask: within [`reordered_bound`]
/// element by element (the products' accumulation orders differ with the fold's taller rows;
/// measured 2.4e-7 to 3.6e-7 at 16, 1.5% of the bound; bit for bit at 4 and 1). The control
/// folds the heads in the other order (query head `h` reading key/value head `h % kv_heads`, a
/// plausible wrong reshape): it moves the output by units, far past the bound.
#[test]
fn a_grouped_fold_is_the_repeated_attention() {
    use crate::llama::repeat_kv;
    let device = FlexDevice;
    <Flex as burn::tensor::backend::Backend>::seed(&device, 11);
    let (t, l, d) = (5, 9, 8);
    for (heads, kv_heads) in [(32, 2), (8, 2), (4, 4)] {
        let normal = Distribution::Normal(0.0, 1.0);
        let q = Tensor::<Flex, 4>::random([1, heads, t, d], normal, &device);
        let k = Tensor::<Flex, 4>::random([1, kv_heads, l, d], normal, &device);
        let v = Tensor::<Flex, 4>::random([1, kv_heads, l, d], normal, &device);
        let m = mask::<Flex>(l - t, t, Some(3), &device);
        let scale = (d as f64).powf(-0.5);
        let groups = heads / kv_heads;
        let repeated = attention(
            q.clone(),
            repeat_kv(k.clone(), groups),
            repeat_kv(v.clone(), groups),
            m.clone(),
            None,
            AttentionModuleOptions {
                scale: Some(scale),
                softcap: None,
                is_causal: false,
            },
        );
        let folded = grouped_attention(q.clone(), k.clone(), v.clone(), m.clone(), scale);
        let want = repeated.into_data().to_vec::<f32>().unwrap();
        let parted = parted_attention(q.clone(), k.clone(), v.clone(), m.clone(), scale, 3);
        let got = [folded, parted].map(|x| x.into_data().to_vec::<f32>().unwrap());
        let hidden = m.clone().map_or(vec![false; t * l], |m| {
            m.into_data().to_vec::<bool>().unwrap()
        });
        let bound = reordered_bound(
            &q.clone().into_data().to_vec::<f32>().unwrap(),
            &k.clone().into_data().to_vec::<f32>().unwrap(),
            &v.clone().into_data().to_vec::<f32>().unwrap(),
            &hidden,
            [heads, kv_heads, t, l, d],
            scale,
        );
        let mut worst = (0f64, 0f64);
        let of = |g: &[f32]| {
            g.iter()
                .copied()
                .zip(want.clone())
                .zip(bound.clone())
                .collect::<Vec<_>>()
        };
        for ((a, b), limit) in got.iter().flat_map(|g| of(g)) {
            let diff = (a as f64 - b as f64).abs();
            assert!(diff <= limit, "{heads} over {kv_heads}: {diff} > {limit}");
            worst = (worst.0.max(diff), worst.1.max(diff / limit));
        }
        eprintln!(
            "{heads} over {kv_heads}, folded against repeated: {:e} ({:.3} of the bound)",
            worst.0, worst.1
        );
        if groups > 1 {
            // Query head `h = g kv_heads + j` to key/value head `j`: the groups interleaved.
            let swapped = q
                .reshape([1, groups, kv_heads, t, d])
                .swap_dims(1, 2)
                .reshape([1, heads, t, d]);
            let wrong = grouped_attention(swapped, k, v, m, scale)
                .reshape([1, kv_heads, groups, t, d])
                .swap_dims(1, 2)
                .reshape([1, heads, t, d]);
            let moved = largest_difference(&wrong.into_data().to_vec::<f32>().unwrap(), &want);
            let largest = bound.iter().copied().fold(0f64, f64::max);
            eprintln!(
                "{heads} over {kv_heads}, groups interleaved: {moved:e} (bound at most {largest:e})"
            );
            assert!(moved as f64 > 100.0 * largest, "{moved}");
        }
    }
}

/// [`Glimmer::streamed_logits`], given the resident model's layers one at a time, computes the
/// resident model's logits: the same operations on the same values, so bit for bit at every
/// position, the last one checked against [`Glimmer::forward`].
#[test]
fn streaming_the_layers_computes_the_resident_model() {
    let model = model(&TINY);
    let prompt = [3, 17, 42, 5, 9, 60, 1, 33];
    let streamed = model
        .streamed_logits(&prompt, TINY.layers, DType::F32, &FlexDevice, |i| {
            Ok(model.layers[i].clone())
        })
        .unwrap();
    let [t, vocab] = streamed.dims();
    assert_eq!([t, vocab], [prompt.len(), TINY.vocab]);
    let last = streamed
        .slice([t - 1..t, 0..vocab])
        .into_data()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!(last, last_logits(&model, &prompt));
}
