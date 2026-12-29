use burn::tensor::{DType, TensorData};
use burn_flex::{Flex, FlexDevice};

use super::super::Glimmer;
use super::drafter::floats;
use super::*;
use crate::acceptance::{agreeing, replay};
use crate::generate::{argmax, EagerDecoder};
use crate::glimmer::tests::{ids, model, Redraw, TINY};
use crate::llama::Precision;
use crate::speculative::{speculate, Drafter};

type B = Flex;
const DEV: FlexDevice = FlexDevice;

/// The draft for [`TINY`]: a window shorter than the prompt, a block shorter than the window.
pub(crate) const TOY: DFlashConfig = DFlashConfig {
    hidden: 32,
    layers: 2,
    heads: 4,
    kv_heads: 2,
    head_dim: 8,
    ff: 48,
    eps: 1e-5,
    rope_theta: 10_000.0,
    window: 7,
    block: 6,
    mask_token: 63,
    taps: &[0, 2, 5],
    conv_taps: 2,
    conv_group: 8,
    rank: 12,
    candidates: 5,
    vocab: 64,
    logit_scale: 1.0,
    logit_cap: None,
};

/// The draft as a source of weights, named as in its file.
impl crate::glimmer::sharded::Weights for DFlash<B> {
    fn joined(
        &self,
        parts: &[(&str, std::ops::Range<usize>)],
        inputs: std::ops::Range<usize>,
    ) -> std::sync::Arc<dyn burn_tt::storage::RowSource> {
        let s = &self.candidate_selector;
        let matrix = |name: &str| match name {
            "fc" => self.fc.weight.val(),
            "candidate_selector.hidden_projection" => s.hidden_projection.weight.val(),
            "candidate_selector.predecessor_codebook" => s.predecessor_codebook.val(),
            "candidate_selector.successor_codebook" => s.successor_codebook.val(),
            _ => {
                let (l, name) = self.layer_of(name);
                let a = &l.self_attn;
                match name {
                    "self_attn.q_proj" => &a.q_proj,
                    "self_attn.k_proj" => &a.k_proj,
                    "self_attn.v_proj" => &a.v_proj,
                    "self_attn.o_proj" => &a.o_proj,
                    "attention_conv.kernel_projection" => &l.attention_conv.kernel_projection,
                    "mlp_conv.kernel_projection" => &l.mlp_conv.kernel_projection,
                    "mlp.gate_proj" => &l.mlp.gate_proj,
                    "mlp.up_proj" => &l.mlp.up_proj,
                    "mlp.down_proj" => &l.mlp.down_proj,
                    other => panic!("{other}"),
                }
                .weight
                .val()
            }
        };
        let parts = parts.iter();
        let parts = parts.map(|(name, out)| matrix(name).slice([inputs.clone(), out.clone()]));
        let joined: Tensor<B, 2> = Tensor::cat(parts.collect(), 1);
        let shape = joined.dims();
        std::sync::Arc::new(burn_tt::storage::Rows::new(floats(joined), shape))
    }

    fn vector(&self, name: &str) -> Vec<f32> {
        let norm = |n: &Norm<B>| floats(n.weight().expect("a scaled norm"));
        match name {
            "norm" => return norm(&self.norm),
            "hidden_norm" => return norm(&self.hidden_norm),
            _ => {}
        }
        let (l, name) = self.layer_of(name);
        match name {
            "input_layernorm" => norm(&l.input_layernorm),
            "post_attention_layernorm" => norm(&l.post_attention_layernorm),
            "self_attn.q_norm" => norm(&l.self_attn.q_norm),
            "self_attn.k_norm" => norm(&l.self_attn.k_norm),
            "attention_conv.base_kernel" => floats(l.attention_conv.base_kernel.val()),
            "mlp_conv.base_kernel" => floats(l.mlp_conv.base_kernel.val()),
            other => panic!("{other}"),
        }
    }
}

impl DFlash<B> {
    fn layer_of<'a>(&self, name: &'a str) -> (&Layer<B>, &'a str) {
        let mut path = name.splitn(3, '.').skip(1);
        let l: usize = path.next().unwrap().parse().unwrap();
        (&self.layers[l], path.next().unwrap())
    }
}

pub(crate) fn toy() -> (Glimmer<B>, DFlash<B>) {
    let target = model(&TINY);
    (target, DFlash::<B>::new(&TOY, &DEV).map(&mut Redraw(11)))
}

fn prompt() -> Vec<i32> {
    vec![3, 17, 42, 8, 61, 5, 29, 7, 12, 40, 33]
}

pub(crate) fn taps_of(target: &Glimmer<B>, tokens: &[i32]) -> Tensor<B, 3> {
    let mut cache = target.cache(tokens.len(), DType::F32, &DEV);
    target
        .hidden_with_taps(ids(tokens), &mut cache, TOY.taps, DType::F32)
        .1
}

/// The drafter after `tokens`.
fn primed<'a>(
    target: &'a Glimmer<B>,
    draft: &'a DFlash<B>,
    tokens: &[i32],
) -> DFlashDrafter<'a, B> {
    let mut d = DFlashDrafter::new(draft, target, &DEV);
    d.inject(taps_of(target, tokens));
    d
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

/// Tap `l` is what a model of only the first `l + 1` layers leaves (before the final norm, which
/// is why that norm is applied here), bit for bit, and so not the next layer's nor the last's; a
/// streamed pass in pieces taps the same.
#[test]
fn a_tap_is_the_stream_leaving_its_layer() {
    let (target, _) = toy();
    let p = prompt();
    let taps = taps_of(&target, &p);
    assert_eq!(taps.dims(), [p.len(), 3, TINY.hidden]);
    let tap = |i| {
        floats(
            target
                .norm
                .forward(taps.clone().narrow(1, i, 1).swap_dims(0, 1)),
        )
    };
    let after = |depth: usize| {
        let short = Glimmer {
            layers: target.layers[..depth].to_vec(),
            ..target.clone()
        };
        let mut cache = short.cache(p.len(), DType::F32, &DEV);
        floats(short.hidden(ids(&p), &mut cache, DType::F32))
    };
    for (i, &layer) in TOY.taps.iter().enumerate() {
        assert_eq!(tap(i), after(layer + 1), "tap {i}");
        assert_ne!(tap(i), after(layer), "the stream entering layer {layer}");
    }

    let streamed = target
        .streamed_with_taps(&[&p], TINY.layers, TOY.taps, 4, DType::F32, &DEV, |i| {
            Ok(target.layers[i].clone())
        })
        .unwrap()
        .remove(0);
    let worst = worst(&floats(streamed.1), &floats(taps));
    eprintln!("streamed four rows at a time: {worst:e}");
    // Summation order only, as in `a_prompt_at_once_leaves_the_cache_its_tokens_one_at_a_time_do`.
    assert!(worst < 1e-4, "{worst}");
}

/// The filter against its definition, element by element; its first row reads no other, and no
/// row reads a later one.
#[test]
fn the_filter_is_causal_and_its_definition() {
    let (_, draft) = toy();
    let conv = &draft.layers[0].attention_conv;
    let (t, h, groups) = (5, TOY.hidden, TOY.hidden / TOY.conv_group);
    let x = Tensor::<B, 3>::random([1, t, h], Distribution::Normal(0.0, 1.0), &DEV);
    let c = conv.coefficients(x.clone());
    let (xs, cs) = (floats(x.clone()), floats(c.clone()));
    let base = floats(conv.base_kernel.val());
    for side in 0..2 {
        let got = floats(conv.filter(x.clone(), &c, side));
        for i in 0..t {
            for ch in 0..h {
                let mut want = 0f64;
                for tap in 0..2.min(i + 1) {
                    let fixed = base[(side * 2 + tap) * h + ch] as f64;
                    let at = (i * 4 + side * 2 + tap) * groups + ch / TOY.conv_group;
                    want += (fixed + cs[at] as f64) * xs[(i - tap) * h + ch] as f64;
                }
                // Five roundings of terms below ten.
                let diff = (got[i * h + ch] as f64 - want).abs();
                assert!(diff < 5.0 * 10.0 * f64::powi(2.0, -24), "{diff:e}");
            }
        }
        let last = x.clone().slice([0..1, t - 1..t, 0..h]).mul_scalar(3.0);
        let later = x.clone().slice_assign([0..1, t - 1..t, 0..h], last);
        let moved = floats(conv.filter(later, &c, side));
        assert_eq!(moved[..(t - 1) * h], got[..(t - 1) * h]);
        assert_ne!(moved, got);
    }
}

/// The block's rows see one another: another mask token changes the anchor's own row, which its
/// causal filters cannot carry back.
#[test]
fn the_block_attends_both_ways() {
    let (target, draft) = toy();
    let first = |d: &DFlash<B>| floats(primed(&target, d, &prompt()).block(4, 5).narrow(0, 0, 1));
    let mut other = draft.clone();
    other.config.mask_token = 11;
    assert_ne!(first(&draft), first(&other));
}

/// Committing the context in pieces is committing it at once, whatever ring rows they start at.
#[test]
fn context_in_pieces_is_context_at_once() {
    let (target, draft) = toy();
    let p = prompt();
    let taps = taps_of(&target, &p);
    let whole = primed(&target, &draft, &p);
    let mut pieces = DFlashDrafter::new(&draft, &target, &DEV);
    for (from, n) in [(0, 5), (5, 4), (9, 1), (10, 1)] {
        pieces.inject(taps.clone().narrow(0, from, n));
    }
    assert_eq!(whole.len(), pieces.len());
    let worst = worst(&floats(whole.block(4, 6)), &floats(pieces.block(4, 6)));
    eprintln!("in pieces: {worst:e}");
    assert!(worst < 1e-4, "{worst}");
}

/// The upstream implementation's attention, written out with no ring: every committed row, those
/// `window` or more before a query hidden. The ring gives the same block, before it is full, when
/// it is, and after it wraps. The control's window is one longer.
#[test]
fn the_ring_is_the_window_of_an_endless_cache() {
    let (target, draft) = toy();
    let p = prompt();
    let endless = |tokens: &[i32], window: usize, rows: usize| {
        let cfg = &draft.config;
        let len = tokens.len();
        let x = draft.features(taps_of(&target, tokens));
        let past = Rope::<B>::new(0, len, cfg.head_dim, cfg.rope_theta, DType::F32, &DEV);
        let rope = Rope::<B>::new(len, rows, cfg.head_dim, cfg.rope_theta, DType::F32, &DEV);
        let hidden: Vec<bool> = (0..rows)
            .flat_map(|j| (0..len + rows).map(move |k| len + j >= k + window))
            .collect();
        let hidden = Tensor::<B, 4, Bool>::from_data(
            TensorData::new(hidden, [1, 1, rows, len + rows]),
            &DEV,
        );
        let mut block = vec![cfg.mask_token; rows];
        block[0] = 4;
        let mut h = target.table_rows(ids(&block), DType::F32);
        for layer in &draft.layers {
            let context = layer.keys_values(cfg, x.clone(), &past);
            h = layer.forward(cfg, h, &rope, context, hidden.clone());
        }
        floats(draft.norm.forward(h))
    };
    let mut largest = 0f32;
    for len in [1, 6, 7, 8, 11] {
        let got = floats(primed(&target, &draft, &p[..len]).block(4, 6));
        largest = largest.max(worst(&got, &endless(&p[..len], TOY.window, 6)));
        if len >= 7 {
            let moved = worst(&got, &endless(&p[..len], TOY.window + 1, 6));
            assert!(moved > 1e-3, "{len}: a window of one more moves {moved:e}");
        }
    }
    eprintln!("ring against endless: {largest:e}");
    assert!(largest < 1e-4, "{largest}");
}

/// The lattice and the walk against the definition, one token at a time: the head's likeliest
/// tokens, then the best of `logit(b) + sum_r before[a] project(h) after[b]` from the anchor. The
/// pair term decides: without it the walk is another.
#[test]
fn the_walk_is_the_selectors_definition() {
    let (target, mut draft) = toy();
    // The toy's weights are drawn from a generator every test shares: a pair term large enough
    // to decide some choice whatever the draw.
    let s = &mut draft.candidate_selector;
    s.successor_codebook = s.successor_codebook.clone().map(|t| t * 16.);
    let d = primed(&target, &draft, &prompt());
    let s = &draft.candidate_selector;
    let (r, drafts) = (TOY.rank, 5);
    let before = floats(s.predecessor_codebook.val());
    let after = floats(s.successor_codebook.val());
    let (mut walked_apart, mut unary_apart) = (false, false);
    for anchor in 0..12 {
        let rows = d
            .block(anchor, drafts + 1)
            .slice([1..drafts + 1, 0..TOY.hidden]);
        let logits = floats(target.head(rows.clone()));
        let h = floats(project(
            rows.reshape([1, drafts, TOY.hidden]),
            &s.hidden_projection,
        ));
        let mut previous = anchor as usize;
        let mut want = Vec::new();
        let mut unary = Vec::new();
        for i in 0..drafts {
            let row = &logits[i * TOY.vocab..(i + 1) * TOY.vocab];
            let mut order: Vec<usize> = (0..TOY.vocab).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            let score = |b: usize| {
                let pair: f64 = (0..r)
                    .map(|c| {
                        before[previous * r + c] as f64
                            * h[i * r + c] as f64
                            * after[b * r + c] as f64
                    })
                    .sum();
                row[b] as f64 + pair
            };
            let best = order[..TOY.candidates]
                .iter()
                .copied()
                .max_by(|&a, &b| score(a).total_cmp(&score(b)))
                .unwrap();
            unary.push(order[0] as i32);
            want.push(best as i32);
            previous = best;
        }
        let lattice = d.lattice(anchor, drafts);
        assert_eq!(lattice.drafts(), want, "anchor {anchor}");
        unary_apart |= want != unary;
        // The scores read to the host walk the same way.
        let read = lattice.read();
        let mut at = 0;
        for (i, &token) in want.iter().enumerate() {
            at = argmax(read.after(i, at));
            assert_eq!(read.row(i)[at], token);
        }
        walked_apart |= want != d.lattice((anchor + 1) % 12, drafts).drafts();
    }
    assert!(unary_apart, "the pair term changes a walk");
    assert!(walked_apart, "the anchor changes a walk");
}

/// Speculative greedy decoding with the (random) draft gives the target's own greedy tokens,
/// whatever it accepts, for every block; and replaying it over them, from taps of one pass over
/// the whole transcript, gives the same rounds. A random draft is seldom right;
/// `a_right_draft_is_taken_whole` has the other end.
#[test]
fn speculation_is_greedy_decoding_and_its_replay() {
    let (target, draft) = toy();
    let p = prompt();
    let steps = 40;
    let plain = target.generate(&p, steps, Precision::F32, &DEV).tokens;
    for k in [1, 3, 5] {
        let mut v = GlimmerVerifier::new(&target, TOY.taps, p.len() + steps + k + 1, &DEV);
        let mut d = DFlashDrafter::new(&draft, &target, &DEV);
        let run = speculate(&mut v, &mut d, &p, steps, k);
        assert_eq!(run.tokens, plain, "k {k}");

        let mut all = p.clone();
        all.extend(&plain);
        let taps = taps_of(&target, &all);
        let mut d = DFlashDrafter::new(&draft, &target, &DEV);
        let rounds = replay(
            p.len(),
            all.len(),
            k,
            1,
            |at| {
                let held = d.len();
                d.inject(taps.clone().narrow(0, held, at - held));
                d.propose(all[at], at, k)
            },
            |_, at, drafts| agreeing(drafts, &all[at + 1..]),
        )
        .remove(0);
        let whole: Vec<usize> = rounds
            .iter()
            .filter(|r| r.whole)
            .map(|r| r.accepted)
            .collect();
        eprintln!("k {k}: accepted {:?}", run.accepted);
        assert!(whole.len() > 5);
        assert_eq!(whole, run.accepted[..whole.len()], "k {k}");
    }
}

/// The verifier's two extremes: the greedy tokens as drafts are all taken, wrong ones all rolled
/// back, and both write the greedy tokens.
#[test]
fn a_right_draft_is_taken_whole() {
    struct Fixed {
        all: Vec<i32>,
        wrong: bool,
    }
    impl Drafter<Tensor<B, 3>> for Fixed {
        fn commit(&mut self, _: &Tensor<B, 3>, _: usize) {}
        fn propose(&mut self, anchor: i32, position: usize, k: usize) -> Vec<i32> {
            assert_eq!(anchor, self.all[position]);
            (position + 1..=position + k)
                .map(|i| {
                    let right = *self.all.get(i).unwrap_or(&0);
                    (right + self.wrong as i32) % TINY.vocab as i32
                })
                .collect()
        }
    }
    let (target, _) = toy();
    let p = prompt();
    let steps = 21;
    let plain = target.generate(&p, steps, Precision::F32, &DEV).tokens;
    let mut all = p.clone();
    all.extend(&plain);
    for wrong in [false, true] {
        let mut v = GlimmerVerifier::new(&target, TOY.taps, p.len() + steps + 5, &DEV);
        let mut d = Fixed {
            all: all.clone(),
            wrong,
        };
        let s = speculate(&mut v, &mut d, &p, steps, 4);
        assert_eq!(s.tokens, plain, "wrong {wrong}");
        let want = if wrong { 0 } else { 4 };
        assert!(
            s.accepted[..s.accepted.len() - 1]
                .iter()
                .all(|&a| a == want),
            "{:?}",
            s.accepted
        );
    }
}
