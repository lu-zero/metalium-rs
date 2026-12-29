use burn_flex::{Flex, FlexDevice};

use super::*;
use crate::generate::{FixedShapeCache, FixedShapeDecoder};

/// Every part at a few dimensions: two DeltaNets with grouped key heads and two full-attention
/// layers with grouped key/value heads and half of each head rotated.
const TINY: Qwen35Config = Qwen35Config {
    hidden: 32,
    heads: 4,
    kv_heads: 2,
    head_dim: 8,
    rotary_dim: 4,
    rope_theta: 10_000.0,
    linear_k_heads: 2,
    linear_k_dim: 8,
    linear_v_heads: 4,
    linear_v_dim: 4,
    conv_kernel: 4,
    full_every: 2,
    ff: 48,
    vocab: 64,
    layers: 4,
    model_layers: 4,
    eps: 1e-6,
    tied_head: true,
    output_gate: GateActivation::Silu,
};

/// A pipeline's stage names its layers by the model's numbers and counts only its own, so each
/// card's profile scales to the whole model.
#[test]
fn a_stages_layers_are_the_models() {
    // Every fourth of 32 layers is attention; the stage holds layers 2 to 6, so only its
    // second (the model's layer 3) is.
    let kinds: Vec<_> = (2..7).map(|i| QWEN3_5_4B.layer_kind(i, 2..7)).collect();
    let linear = ("deltanet", 4, 24);
    assert_eq!(kinds, [linear, ("attention", 1, 8), linear, linear, linear]);
    // A run of the first four layers is scaled to all 32.
    let run = QWEN3_5_4B.with_layers(4);
    assert_eq!(run.layer_kind(3, 0..run.layers), ("attention", 1, 8));
    assert_eq!(run.layer_kind(0, 0..run.layers), ("deltanet", 3, 24));
}

fn logits(model: &Qwen35<Flex>, state: &mut State<Flex>, ids: &[i32]) -> Vec<f32> {
    model
        .forward(super::ids(ids, &FlexDevice), state, DType::F32)
        .into_data()
        .to_vec::<f32>()
        .unwrap()
}

/// The state a prompt leaves (every DeltaNet's convolution inputs and recurrence, every
/// attention layer's keys and values) is what feeding its tokens one at a time leaves: the
/// last token's logits agree. They are the same F32 operations on the same values, the
/// attention's and the projections' sums taken over other shapes, so they agree to a few
/// rounding errors of the logits' size (measured: below 1e-6 here); a state carried wrongly
/// (a convolution tap off by a token, a decay applied twice) moves them by tenths.
#[test]
fn a_prompt_at_once_leaves_the_state_its_tokens_one_at_a_time_do() {
    let model = Qwen35::<Flex>::new(&TINY, &FlexDevice);
    let prompt = [3, 17, 42, 5, 9, 60, 1];

    let mut whole = model.state(prompt.len(), DType::F32, &FlexDevice);
    let at_once = logits(&model, &mut whole, &prompt);

    let mut stepped = model.state(prompt.len(), DType::F32, &FlexDevice);
    let mut one_at_a_time = Vec::new();
    for &token in &prompt {
        one_at_a_time = logits(&model, &mut stepped, &[token]);
    }
    let worst = at_once
        .iter()
        .zip(&one_at_a_time)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    eprintln!("largest logit difference: {worst:e}");
    assert!(worst < 1e-4, "{worst}");

    // The control: a prompt with one token changed predicts something else, so the
    // comparison above can fail.
    let mut other = model.state(prompt.len(), DType::F32, &FlexDevice);
    let mut changed = prompt;
    changed[2] = 43;
    let moved = logits(&model, &mut other, &changed)
        .iter()
        .zip(&at_once)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(moved > 1e-3, "{moved}");
}

fn worst(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

/// The fixed-shape schedule over a [`HybridCache`] (chunks of 4 and 8, the last one padded,
/// then a step a token) predicts what the growing state does, at prompt lengths that pad a
/// chunk by 1, 3 and 3 rows and one that fills it. The same operations on the same values
/// a row, summed over other shapes: agreement to rounding (measured below 1e-6).
///
/// The control: without the padding mask, a padded chunk's padding rows run through the
/// recurrence and the convolution as tokens, and every decode step after it is wrong by tenths
/// (the prompt's own logits are not: no row reads a later one).
#[test]
fn the_hybrid_cache_steps_as_the_growing_state_does() {
    use crate::generate::{generate_fixed, Shapes};
    let model = Qwen35::<Flex>::new(&TINY, &FlexDevice);
    let prepared = model.clone().prepared();
    let shapes = Shapes::new(16, &[4, 8]);
    let steps = 4;
    let pairs: Vec<(&Qwen35<Flex>, i32)> = [&model, &prepared]
        .into_iter()
        .flat_map(|m| [3, 4, 5, 9].map(move |len| (m, len)))
        .collect();
    for (model, len) in pairs {
        let prompt: Vec<i32> = (0..len).map(|i| (7 + 13 * i * i) % 64).collect();
        let growing = model.generate(&prompt, steps, Precision::F32, &FlexDevice);
        let fixed = generate_fixed(model, &prompt, steps, &shapes, &FlexDevice).unwrap();
        let w = worst(&growing.logits, &fixed.logits);
        eprintln!("prompt {len}: largest logit difference {w:e}");
        assert!(w < 1e-4, "prompt {len}: {w}");
        assert_eq!(growing.tokens, fixed.tokens, "prompt {len}");
        if len != 4 {
            let unmasked = generate_fixed(
                &UnmaskedPadding(model),
                &prompt,
                steps,
                &shapes,
                &FlexDevice,
            )
            .unwrap();
            let prefill = worst(&growing.logits[..1], &unmasked.logits[..1]);
            let decode = worst(&growing.logits[1..], &unmasked.logits[1..]);
            eprintln!("prompt {len} unmasked: prefill {prefill:e}, decode {decode:e}");
            assert!(prefill < 1e-4 && decode > 1e-3, "{prefill} {decode}");
        }
    }
}

/// A chunk from position 0 starts from zeros whatever the cache held: a prompt fed after
/// another, on the same cache, predicts what it does on a fresh one, bit for bit.
#[test]
fn a_prompt_from_position_zero_forgets_the_last() {
    let model = Qwen35::<Flex>::new(&TINY, &FlexDevice);
    let int = |v: i32| Tensor::<Flex, 1, Int>::from_data([v], &FlexDevice);
    let run = |cache: &mut HybridCache<Flex>, prompt: &[i32]| -> Vec<f32> {
        let (logits, state) = model.chunk(
            super::ids(prompt, &FlexDevice),
            int(0),
            int(prompt.len() as i32 - 1),
            16,
            cache,
        );
        cache.set_state(state);
        let (logits2, state) = model.step(
            super::ids(&[5], &FlexDevice),
            int(prompt.len() as i32),
            16,
            cache,
        );
        cache.set_state(state);
        let mut v = logits.into_data().to_vec::<f32>().unwrap();
        v.extend(logits2.into_data().to_vec::<f32>().unwrap());
        v
    };
    let mut fresh = model.new_cache(16, &FlexDevice);
    let want = run(&mut fresh, &[9, 8, 7, 6]);
    let mut used = model.new_cache(16, &FlexDevice);
    let other = run(&mut used, &[1, 2, 3, 4]);
    let got = run(&mut used, &[9, 8, 7, 6]);
    assert_eq!(got, want);
    assert_ne!(other, want);
}

/// [`Qwen35::prepared`] (the constants made once, the products fused) predicts what the model
/// did: on burn-flex the same arithmetic (measured: identical), the products' columns computed
/// apart or side by side.
#[test]
fn a_prepared_model_predicts_what_it_did() {
    let model = Qwen35::<Flex>::new(&TINY, &FlexDevice);
    let prompt = [3, 17, 42, 5, 9];
    let want = model.generate(&prompt, 4, Precision::F32, &FlexDevice);
    let prepared = model.clone().prepared();
    assert!(prepared.layers.iter().all(|l| l.mlp.gate_up.is_some()
        && l.self_attn.as_ref().is_none_or(|a| a.qkv.is_some())
        && l.linear_attn.as_ref().is_none_or(|n| n.in_proj.is_some())));
    let got = prepared.generate(&prompt, 4, Precision::F32, &FlexDevice);
    let w = worst(&want.logits, &got.logits);
    eprintln!("prepared: largest logit difference {w:e}");
    assert!(w < 1e-5, "{w}");
    assert_eq!(want.tokens, got.tokens);
}

#[test]
fn the_layers_alternate_as_the_configuration_says() {
    let model = Qwen35::<Flex>::new(&QWEN3_5_4B.with_layers(8), &FlexDevice);
    let full: Vec<usize> = (0..8)
        .filter(|&i| model.layers[i].self_attn.is_some())
        .collect();
    assert_eq!(full, [3, 7]);
    assert!(model
        .layers
        .iter()
        .all(|l| l.self_attn.is_some() != l.linear_attn.is_some()));
}
