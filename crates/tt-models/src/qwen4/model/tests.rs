use burn::module::Param;
use burn::tensor::TensorData;
use burn_flex::{Flex, FlexDevice};

use super::super::mtp::Mtp;
use super::super::QWEN4_TOY;
use super::*;
use crate::generate::{EagerDecoder, FixedShapeCache, FixedShapeDecoder};
use crate::kv_cache::CacheLayout;
use crate::llama::Precision;
use crate::moe::{bank_experts, dense_experts, softmax_routing, swiglu};
use crate::pipeline::{Enter, StagedDecoder};
use crate::qwen35::At;

fn logits(model: &Qwen4<Flex>, state: &mut State<Flex>, ids: &[u32]) -> Vec<f32> {
    model
        .forward(ids, state)
        .into_data()
        .to_vec::<f32>()
        .unwrap()
}

fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max)
}

/// The state a prompt leaves is what feeding its tokens one at a time leaves: every DeltaNet's
/// convolution inputs and recurrence, the attention's keys and values, the n-gram layer's
/// dilated convolution inputs and the hash's last tokens. The last token's logits agree to a
/// few rounding errors (the same F32 operations, sums over other shapes); a state carried
/// wrongly (a tap a token off, an n-gram context lost) moves them by tenths.
#[test]
fn a_prompt_at_once_leaves_the_state_its_tokens_one_at_a_time_do() {
    let model = Qwen4::<Flex>::random(&QWEN4_TOY, &FlexDevice);
    // Longer than the n-gram convolution's reach (three taps of dilation 3 behind a token).
    let prompt = [3, 17, 42, 5, 9, 60, 1, 33, 70, 12, 4];

    let mut whole = model.state(prompt.len(), DType::F32, &FlexDevice);
    let at_once = logits(&model, &mut whole, &prompt);
    let mut stepped = model.state(prompt.len(), DType::F32, &FlexDevice);
    let mut one_at_a_time = Vec::new();
    for &token in &prompt {
        one_at_a_time = logits(&model, &mut stepped, &[token]);
    }
    let worst = largest_difference(&at_once, &one_at_a_time);
    eprintln!("largest logit difference: {worst:e}");
    assert!(worst < 1e-4, "{worst}");

    // The controls: a token changed far back, behind every convolution, still moves the
    // prediction (through the recurrence and the keys), and so does one only the n-gram
    // hash of the last token reads.
    for at in [0, prompt.len() - 2] {
        let mut changed = prompt;
        changed[at] = 44;
        let mut other = model.state(prompt.len(), DType::F32, &FlexDevice);
        let moved = largest_difference(&logits(&model, &mut other, &changed), &at_once);
        assert!(moved > 1e-3, "token {at}: {moved}");
    }
}

/// The layers cut in two at any place, each part with its own cache as a pipeline's stage has
/// (the n-gram layer, 1, on either side of the cut), compute the whole model's fixed passes bit
/// for bit: chunks, then steps. The control: a stage fed the streams of the chunk before.
#[test]
fn two_stages_compute_what_the_whole_model_does() {
    use crate::generate::{schedule, FixedShapeCache as _};
    let whole = Qwen4::<Flex>::random(&QWEN4_TOY, &FlexDevice);
    let (layers, max_len) = (QWEN4_TOY.mixer.layers, 32);
    let prompt: Vec<i32> = (0..13).map(|i| (i * 7 + 3) % 90).collect();
    let next = [5, 61, 8];
    // Every pass's logits, through `stages`; `stale` feeds the later stages the streams of
    // the chunk before.
    let run = |stages: &[Qwen4<Flex>], stale: bool| -> Vec<Vec<f32>> {
        let mut caches: Vec<_> = stages
            .iter()
            .map(|s| s.fixed_cache(max_len, DType::F32, &FlexDevice))
            .collect();
        let int = |v: Vec<i32>| Tensor::<Flex, 1, Int>::from_ints(&v[..], &FlexDevice);
        let mut held: Option<Tensor<Flex, 2>> = None;
        let mut passes: Vec<(Vec<i32>, usize, usize, bool)> = schedule(prompt.len(), &[4, 8])
            .into_iter()
            .map(|c| {
                let mut t = prompt[c.start..c.start + c.n].to_vec();
                t.resize(c.c, 0);
                (t, c.start, c.n, true)
            })
            .collect();
        let steps = next.iter().enumerate();
        passes.extend(steps.map(|(i, &t)| (vec![t], prompt.len() + i, 1, false)));
        let mut out = Vec::new();
        for (tokens, start, n, chunk) in passes {
            let t = tokens.len();
            let mut fed = prompt.clone();
            fed.extend(next);
            let mut x: Option<Tensor<Flex, 2>> = None;
            for (s, (stage, cache)) in stages.iter().zip(&mut caches).enumerate() {
                let enter = match x.take() {
                    None => Enter::Tokens(int(tokens.clone()).reshape([1, t])),
                    Some(x) => Enter::Streams(match stale && chunk {
                        true => held
                            .replace(x.clone())
                            .filter(|h| h.dims() == x.dims())
                            .unwrap_or(x),
                        false => x,
                    }),
                };
                let width = stage.host_rows();
                let rows = (width > 0).then(|| {
                    let mut rows = stage.host_input(&fed[..start], &fed[start..start + n]);
                    rows.resize(t * width, 0.0);
                    Tensor::from_data(TensorData::new(rows, [1, t, width]), &FlexDevice)
                });
                let at = int(vec![start as i32]);
                let (y, state) = match chunk {
                    true => {
                        let last = int(vec![n as i32 - 1]);
                        stage.chunk_from(enter, at, last, rows, max_len, cache)
                    }
                    false => stage.step_from(enter, at, rows, max_len, cache),
                };
                cache.set_state(state);
                assert_eq!(stage.ends()[1], s + 1 == stages.len());
                x = Some(y);
            }
            out.push(x.expect("a stage").into_data().to_vec::<f32>().unwrap());
        }
        out
    };
    let bits = |v: Vec<Vec<f32>>| -> Vec<Vec<u32>> {
        v.iter()
            .map(|v| v.iter().map(|x| x.to_bits()).collect())
            .collect()
    };
    let want = bits(run(std::slice::from_ref(&whole), false));
    assert_eq!(
        want.len(),
        schedule(prompt.len(), &[4, 8]).len() + next.len()
    );
    for cut in 1..layers {
        let stages = [0..cut, cut..layers].map(|s| whole.copied_layers_to::<Flex>(s, &FlexDevice));
        assert_eq!(stages[0].ends(), [true, false]);
        assert_eq!(stages[1].ends(), [false, true]);
        assert!(bits(run(&stages, false)) == want, "cut at layer {cut}");
        assert!(
            bits(run(&stages, true)) != want,
            "cut at layer {cut}, stale streams"
        );
    }
}

/// The fixed-shape schedule (chunks of 4 and 8 attending to the whole cache, then one token a
/// step) computes what the eager model does, for prompts that pad a chunk (5: one chunk of 8
/// holding 3 padding rows), fill one (8), and span two (13: 8, then 5 in a chunk of 8). The
/// carried n-gram history and the dilated convolution's inputs cross a chunk's end, and the
/// padding rows must leave every recurrent state as the prompt's last token did. Same
/// arithmetic over other shapes: within a few rounding errors (as above); a state carried
/// wrongly moves logits by tenths.
#[test]
fn the_fixed_schedule_computes_what_the_eager_model_does() {
    use crate::generate::{generate_fixed, Shapes};
    let model = Qwen4::<Flex>::random(&QWEN4_TOY, &FlexDevice);
    let shapes = Shapes::new(32, &[4, 8]).with_prefixes(&[]);
    let vocab = QWEN4_TOY.mixer.vocab;
    for len in [5usize, 8, 13] {
        let prompt: Vec<i32> = (0..len)
            .map(|i| ((7 + 31 * i * i + 13 * i) % vocab) as i32)
            .collect();
        let eager = model.generate(&prompt, 4, Precision::F32, &FlexDevice);
        let fixed = generate_fixed(&model, &prompt, 4, &shapes, &FlexDevice).unwrap();
        assert_eq!(fixed.tokens, eager.tokens, "prompt {len}: tokens");
        for (i, (a, b)) in fixed.logits.iter().zip(&eager.logits).enumerate() {
            let worst = largest_difference(a, b);
            assert!(worst < 1e-4, "prompt {len}, prediction {i}: {worst}");
        }
    }
}

/// The card's form of the experts on the host: the dense matrices' every expert, weighted
/// zero where a token is not routed, against the bank's expert by expert, on the toy's
/// experts. They are the same sums, apart from where their roundings fall.
#[test]
fn the_dense_experts_are_the_banks() {
    let model = Qwen4::<Flex>::random(&QWEN4_TOY, &FlexDevice);
    let cfg = QWEN4_TOY;
    let (h, ff, e) = (cfg.mixer.hidden, cfg.expert_ff, cfg.experts);
    let x = Tensor::<Flex, 2>::random([3, h], Distribution::Normal(0.0, 1.0), &FlexDevice);
    let moe = &model.layers[0].mlp;
    let logits = x.clone().matmul(moe.gate.weight.val());
    let routing = softmax_routing(logits, cfg.top_k, true);
    let dense = dense_experts(model.layout(), &moe.dense, x.clone(), &routing, &swiglu);
    let values = |t: &Param<Tensor<Flex, 2>>| t.val().into_data().to_vec::<f32>().unwrap();
    let [g, u, d] = moe.dense[0].matrices().map(values);
    let fetch = |j: usize| {
        let cols = |m: &[f32]| -> Vec<f32> {
            (0..h)
                .flat_map(|r| m[r * e * ff + j * ff..][..ff].to_vec())
                .collect()
        };
        Arc::new(crate::moe::ExpertWeights {
            gate: cols(&g),
            up: cols(&u),
            down: d[j * ff * h..][..ff * h].to_vec(),
        })
    };
    let bank = bank_experts(x, &routing, ff, &fetch, &swiglu);
    let worst = largest_difference(
        &dense.into_data().to_vec::<f32>().unwrap(),
        &bank.into_data().to_vec::<f32>().unwrap(),
    );
    assert!(worst < 1e-5, "{worst}");
}

/// The toy with a QSA budget of two groups of four: past 11 tokens a query attends to two of
/// its complete groups and its tail, so short prompts exercise the selection.
const SPARSE_TOY: Qwen4Config = Qwen4Config {
    indexer_budget: 8,
    ..QWEN4_TOY
};

fn prompt(len: usize) -> Vec<u32> {
    let vocab = QWEN4_TOY.mixer.vocab;
    (0..len)
        .map(|i| ((7 + 31 * i * i + 13 * i) % vocab) as u32)
        .collect()
}

/// Past the dense range, a prompt at once and its tokens one at a time agree (the indexer's
/// keys cached and each query's selection its own); and the selection is real: the same
/// weights with a budget covering every key (dense attention) predict otherwise.
#[test]
fn past_the_dense_range_a_prompt_selects_as_its_tokens_one_at_a_time_do() {
    let model = Qwen4::<Flex>::random(&SPARSE_TOY, &FlexDevice);
    let prompt = prompt(40);
    assert!(prompt.len() > SPARSE_TOY.dense_limit());
    let mut whole = model.state(prompt.len(), DType::F32, &FlexDevice);
    let at_once = logits(&model, &mut whole, &prompt);
    let mut stepped = model.state(prompt.len(), DType::F32, &FlexDevice);
    let mut one_at_a_time = Vec::new();
    for &token in &prompt {
        one_at_a_time = logits(&model, &mut stepped, &[token]);
    }
    let worst = largest_difference(&at_once, &one_at_a_time);
    eprintln!("largest logit difference: {worst:e}");
    assert!(worst < 1e-4, "{worst}");

    let mut dense = model.clone();
    dense.config.indexer_budget = QWEN4_TOY.indexer_budget;
    let mut state = dense.state(prompt.len(), DType::F32, &FlexDevice);
    let moved = largest_difference(&logits(&dense, &mut state, &prompt), &at_once);
    eprintln!("dense against selected: {moved:e}");
    assert!(moved > 1e-3, "{moved}");
}

/// Past the dense range, the fixed-shape schedule computes what the eager model does: chunks of
/// 8 attending to 16, 32 or 64 positions (the selection only where more than 11), decode steps
/// past the range. Prompts end mid-group and mid-chunk.
#[test]
fn past_the_dense_range_the_fixed_schedule_selects_as_the_eager_model_does() {
    fixed_selects_as_eager(&SPARSE_TOY, false);
}

/// The same with Qwen4's heads of 256 columns, whose fixed cache is laid by the blocks the
/// attention chooses.
#[test]
fn past_the_dense_range_a_cache_laid_by_block_selects_as_the_eager_model_does() {
    let mixer = crate::qwen35::Qwen35Config {
        head_dim: 256,
        ..SPARSE_TOY.mixer
    };
    fixed_selects_as_eager(
        &Qwen4Config {
            mixer,
            ..SPARSE_TOY
        },
        true,
    );
}

fn fixed_selects_as_eager(cfg: &Qwen4Config, by_block: bool) {
    use crate::generate::{generate_fixed, Shapes};
    let mut model = Qwen4::<Flex>::random(cfg, &FlexDevice);
    model.set_blocks_from(64);
    let laid_by_block = |len| {
        let cache = model.fixed_cache(len, DType::F32, &FlexDevice);
        matches!(
            cache.hybrid.kv().unwrap().layout(),
            CacheLayout::Blocks { .. }
        )
    };
    assert_eq!(laid_by_block(64), by_block);
    assert!(!laid_by_block(60), "a cache shorter than the switch");
    let shapes = Shapes::new(64, &[8]);
    for len in [9usize, 21, 38] {
        let prompt: Vec<i32> = prompt(len).into_iter().map(|x| x as i32).collect();
        let eager = model.generate(&prompt, 6, Precision::F32, &FlexDevice);
        let fixed = generate_fixed(&model, &prompt, 6, &shapes, &FlexDevice).unwrap();
        assert_eq!(fixed.tokens, eager.tokens, "prompt {len}: tokens");
        for (i, (a, b)) in fixed.logits.iter().zip(&eager.logits).enumerate() {
            let worst = largest_difference(a, b);
            assert!(worst < 1e-4, "prompt {len}, prediction {i}: {worst}");
        }
    }
}

/// Passes of three tokens of which some are refused leave what the tokens kept leave one at a
/// time: a sequence fed as rounds of its next token and two guesses, right or wrong as each round
/// says, gives after every kept token the logits of plain steps, in the dense range and past it
/// (the selection's group keys written by refused tokens included). The control: one kept token
/// counted as refused moves the next logits.
#[test]
fn a_pass_of_guesses_leaves_what_its_kept_tokens_do() {
    const T: usize = 3;
    let dev = FlexDevice;
    let mut model = Qwen4::<Flex>::random(&SPARSE_TOY, &dev);
    model.set_held_rows(T);
    let (len, primed) = (64, 5usize);
    let fed: Vec<i32> = prompt(40).into_iter().map(|x| x as i32).collect();
    let at = |p: usize| Tensor::<Flex, 1, Int>::from_ints([p as i32], &dev);
    let rows = |history: &[i32], t: &[i32]| {
        let v = model.host_input(history, t);
        Tensor::<Flex, 1>::from_floats(&v[..], &dev).reshape([1, t.len(), SPARSE_TOY.ple_dim])
    };
    let ids = |t: &[i32]| Tensor::<Flex, 1, Int>::from_ints(t, &dev).reshape([1, t.len()]);
    let values = |t: Tensor<Flex, 2>| t.into_data().to_vec::<f32>().unwrap();
    let step = |cache: &mut Qwen4Cache<Flex>, p: usize| {
        let (token, rows) = (ids(&fed[p..p + 1]), rows(&fed[..p], &fed[p..p + 1]));
        let (logits, state) = model.step_with(token, at(p), Some(rows), len, cache);
        cache.set_state(state);
        values(logits)
    };
    let mut plain = model.fixed_cache(len, DType::F32, &dev);
    let steps: Vec<Vec<f32>> = (0..fed.len()).map(|p| step(&mut plain, p)).collect();

    // The worst difference over the kept tokens' logits, `wrong` rounds settled one short.
    let run = |kept_of: &[usize], short: Option<usize>| -> f32 {
        let mut cache = model.fixed_cache(len, DType::F32, &dev);
        for p in 0..primed {
            step(&mut cache, p);
        }
        let (mut p, mut worst) = (primed, 0.0f32);
        for (round, &kept) in kept_of.iter().enumerate() {
            let mut tokens = fed[p..p + T].to_vec();
            for t in &mut tokens[kept..] {
                *t = (*t + 1) % SPARSE_TOY.mixer.vocab as i32;
            }
            let host = rows(&fed[..p], &tokens);
            let enter = Enter::Tokens(ids(&tokens));
            let pass = model.held_pass(enter, at(p), Some(host), len, &cache);
            let (logits, state) = pass.outputs();
            cache.set_state(state);
            let logits = values(logits);
            let vocab = SPARSE_TOY.mixer.vocab;
            assert_eq!(logits.len(), T * vocab);
            for i in 0..kept {
                let got = &logits[i * vocab..][..vocab];
                worst = worst.max(largest_difference(got, &steps[p + i]));
            }
            let counted = kept - usize::from(short == Some(round));
            cache.set_state(model.settle_held(at(counted), &cache));
            p += kept;
        }
        // And a plain step after them.
        worst.max(largest_difference(&step(&mut cache, p), &steps[p]))
    };
    for kept in [
        vec![1, 1, 1, 1, 1, 1, 1, 1],
        vec![3, 3, 3, 3, 3, 3, 3],
        vec![2, 1, 3, 2, 2, 3, 1, 1, 2, 3],
        vec![1, 3, 1, 2, 3, 3, 2, 2, 1, 1, 3],
    ] {
        let worst = run(&kept, None);
        eprintln!("kept {kept:?}: largest logit difference {worst:e}");
        assert!(worst < 1e-4, "{kept:?}: {worst}");
    }
    let moved = run(&[2, 3, 1], Some(0));
    eprintln!("a kept token not settled: {moved:e}");
    assert!(moved > 1e-3, "{moved}");
}

/// A guesser kept up by prompt chunks, steps and rounds guesses what it does given the whole
/// sequence at once: its layer over every position's streams and the token after each, then once
/// more on its own. Past the dense range too (`SPARSE_TOY` selects there). The model's own logits
/// are bit for bit those of the model without it. The control: a guess from the row before.
#[test]
fn a_guesser_kept_up_by_passes_guesses_as_from_the_whole_sequence() {
    const T: usize = 3;
    let dev = FlexDevice;
    let cfg = &SPARSE_TOY;
    let mut plain = Qwen4::<Flex>::random(cfg, &dev);
    plain.set_held_rows(T);
    // A random parameter is made when it is first read: read here, the indexers' past the dense
    // range, so the clone has the same.
    logits(&plain, &mut plain.state(48, DType::F32, &dev), &prompt(48));
    let mut model = plain.clone();
    model.set_guesser(Mtp::random(cfg, &dev));
    let model_mtp = model.guesser().unwrap();
    let (len, c) = (64, 16);
    let fed: Vec<i32> = prompt(48).into_iter().map(|x| x as i32).collect();
    let at = |p: usize| Tensor::<Flex, 1, Int>::from_ints([p as i32], &dev);
    let ids = |t: &[i32]| Tensor::<Flex, 1, Int>::from_ints(t, &dev).reshape([1, t.len()]);
    let rows = |history: &[i32], t: &[i32], n: usize| {
        let v = crate::generate::host_rows(&model, history, t, n).unwrap();
        Tensor::<Flex, 1>::from_floats(&v[..], &dev).reshape([1, n, cfg.ple_dim])
    };
    let values = |t: Tensor<Flex, 2>| t.into_data().to_vec::<f32>().unwrap();
    let one = |t: &Tensor<Flex, 2, Int>| t.clone().into_scalar();

    // Every position's streams, from the plain model's rounds over the right tokens.
    let whole = |n: usize| -> Vec<i32> {
        let mut cache = model.fixed_cache(len, DType::F32, &dev);
        let mut streams = Vec::new();
        for p in 0..n {
            let host = rows(&fed[..p], &fed[p..p + 1], 1);
            let step = model.step_with(ids(&fed[p..p + 1]), at(p), Some(host), len, &cache);
            cache.set_state(step.1);
            let seen = cache.guessing.as_ref().unwrap().seen.clone();
            streams.push(seen.reshape([T, cfg.streams()]).narrow(0, 0, 1));
        }
        let layer = model_mtp.layer();
        let mut own = layer.fixed_cache(len, DType::F32, &dev);
        let mut x = model_mtp.fused(Tensor::cat(streams, 0), ids(&fed[1..n + 1]));
        let (mut p, mut out) = (0, Vec::new());
        for _ in 1..T {
            let t = x.dims()[0];
            let pass = layer.held_pass(Enter::Streams(x), at(p), None, len, &own);
            own.set_state(pass.state);
            let guess = crate::generate::greedy(pass.out.narrow(0, t - 1, 1));
            out.push(one(&guess));
            p += t;
            x = model_mtp.fused(pass.streams.unwrap().narrow(0, t - 1, 1), guess);
        }
        out
    };

    // A prompt of 21 in chunks of 16, a step, then rounds that keep 1 to 3 tokens. `fed[n]` is
    // the token chosen after `n`.
    let run = |off: usize| -> (usize, usize) {
        let mut caches = [&model, &plain].map(|m| m.fixed_cache(len, DType::F32, &dev));
        let (mut right, mut all) = (0, 0);
        // The guesses after `n` tokens are fed, the last pass's rows from `start`.
        let mut check = |cache: &mut Qwen4Cache<Flex>, start: usize, n: usize| {
            let last = n - 1 - start;
            let mut chosen = fed[start + 1..start + 1 + T].to_vec();
            chosen[last + 1..].fill(7);
            let last = at(last.saturating_sub(off));
            let (got, state) = model.guess(ids(&chosen), at(start), last, len, cache);
            cache.set_state(state);
            let got: Vec<i32> = got.iter().map(&one).collect();
            (right, all) = (right + usize::from(got == whole(n)), all + 1);
        };
        let same = |a: Tensor<Flex, 2>, b: Tensor<Flex, 2>, what: &str| {
            let bits = |t| values(t).into_iter().map(f32::to_bits).collect::<Vec<_>>();
            assert!(
                bits(a) == bits(b),
                "{what}: the guesser moved the model's logits"
            );
        };
        let mut n = 0;
        for k in [16usize, 5] {
            let mut chunk = fed[n..n + k].to_vec();
            chunk.resize(c, 0);
            let mut next = fed[n + 1..n + k].to_vec();
            next.resize(c, 0);
            if k == c {
                next[c - 1] = fed[n + c];
            }
            let host = || Some(rows(&fed[..n], &fed[n..n + k], c));
            let guessing = At::Chunk {
                start: at(n),
                last: at(k - 1),
                mask: true,
            };
            let enter = || Enter::Tokens(ids(&chunk));
            let pass = model.fixed(enter(), host(), guessing, Some(ids(&next)), len, &caches[0]);
            let (y, state) = pass.outputs();
            caches[0].set_state(state);
            let (z, state) = plain.chunk_from(enter(), at(n), at(k - 1), host(), len, &caches[1]);
            caches[1].set_state(state);
            same(y, z, "a chunk");
            n += k;
        }
        check(&mut caches[0], n - 1, n);
        let round =
            |n: usize, kept_before: usize, kept: usize, caches: &mut [Qwen4Cache<Flex>; 2]| {
                let mut tokens = fed[n..n + T].to_vec();
                tokens[kept..]
                    .iter_mut()
                    .for_each(|t| *t = (*t + 1) % cfg.mixer.vocab as i32);
                let host = || Some(rows(&fed[..n], &tokens, T));
                let mut out = Vec::new();
                for (m, cache) in [&model, &plain].into_iter().zip(caches) {
                    let (y, state) =
                        m.round_with(ids(&tokens), at(n), at(kept_before), host(), len, cache);
                    cache.set_state(state);
                    out.push(y);
                }
                let z = out.pop().unwrap();
                same(out.pop().unwrap(), z, "a round");
            };
        let mut before = 0;
        for kept in [1usize, 3, 2, 3, 1, 2] {
            round(n, before, kept, &mut caches);
            check(&mut caches[0], n, n + kept);
            (n, before) = (n + kept, kept);
        }
        (right, all)
    };
    let (right, all) = run(0);
    assert_eq!(right, all, "guesses as from the whole sequence");
    let (wrong, _) = run(1);
    assert!(wrong < all, "{wrong} of {all} right from the row before");
}

/// Q3: with the DeltaNets' rule chunkwise from 32 rows (`qwen35::delta_rule_blocks`: every
/// fixed chunk of 40 is two blocks of 32, the second padded, a prompt's last chunk's padding
/// rows log decay 0 and write strength 0; an eager prompt of 45 or 90 two or three blocks, of 5
/// the token-at-a-time rule), the fixed schedule's and the eager model's tokens are the
/// token-at-a-time model's. The rule itself is checked against its derived bound in `qwen35`;
/// here the model's greedy tokens agree, the logits' largest difference printed.
#[test]
fn the_chunkwise_delta_rule_generates_the_token_at_a_time_tokens() {
    use crate::generate::{generate_fixed, Shapes};
    // One model, its rule switched between runs (a clone of a random model not yet read is
    // another model: its parameters are made when first read).
    let mut model = Qwen4::<Flex>::random(&SPARSE_TOY, &FlexDevice);
    let shapes = Shapes::new(120, &[40]);
    for len in [5usize, 45, 90] {
        let prompt: Vec<i32> = prompt(len).into_iter().map(|x| x as i32).collect();
        model.delta_blocks = false;
        let want = model.generate(&prompt, 6, Precision::F32, &FlexDevice);
        model.delta_blocks = true;
        let eager = model.generate(&prompt, 6, Precision::F32, &FlexDevice);
        let fixed = generate_fixed(&model, &prompt, 6, &shapes, &FlexDevice).unwrap();
        assert_eq!(eager.tokens, want.tokens, "prompt {len}: eager tokens");
        assert_eq!(fixed.tokens, want.tokens, "prompt {len}: fixed tokens");
        let worst = fixed
            .logits
            .iter()
            .zip(&want.logits)
            .chain(eager.logits.iter().zip(&want.logits))
            .map(|(a, b)| largest_difference(a, b))
            .fold(0.0f32, f32::max);
        eprintln!("prompt {len}: logits within {worst:e} of the token-at-a-time model's");
    }
}

/// 6.12: chunks that start off a group's boundary (chunks of 7, at every offset in a group, a
/// padded last one) and steps select as the eager model does, and leave each attention
/// layer's cached group keys, every complete group's, the whole prefix's pool bit for bit.
/// The first chunk and the first steps attend to 7 and 8 positions, inside the dense range
/// (11), and write no group keys: the generator catches the cache up before the first pass
/// that selects, in the prompt (21, 38, 45) or in the decode (5).
#[test]
fn unaligned_chunks_leave_the_cached_group_keys_the_prefixs_pool_bit_for_bit() {
    use crate::generate::{generate_fixed_cached, Shapes};
    let model = Qwen4::<Flex>::random(&SPARSE_TOY, &FlexDevice);
    let shapes = Shapes::new(56, &[7])
        .with_steps(&[8, 28])
        .with_prefixes(&[7, 14, 28]);
    assert!(SPARSE_TOY.dense_limit() >= 8 && SPARSE_TOY.dense_limit() < 14);
    let (c, d) = (SPARSE_TOY.indexer_compress, SPARSE_TOY.indexer_dim);
    let steps = 8;
    for len in [5usize, 21, 38, 45] {
        let prompt: Vec<i32> = prompt(len).into_iter().map(|x| x as i32).collect();
        let eager = model.generate(&prompt, steps, Precision::F32, &FlexDevice);
        let (fixed, cache) =
            generate_fixed_cached(&model, &prompt, steps, &shapes, &FlexDevice).unwrap();
        assert_eq!(fixed.tokens, eager.tokens, "prompt {len}: tokens");
        for (i, (a, b)) in fixed.logits.iter().zip(&eager.logits).enumerate() {
            let worst = largest_difference(a, b);
            assert!(worst < 1e-4, "prompt {len}, prediction {i}: {worst}");
        }
        // Every position the generation fed is written; the last step's token is not fed.
        let total = len + steps - 1;
        let keys = cache.index_keys.as_ref().expect("a long cache's keys");
        let indexers = model.layers.iter().filter_map(|l| l.indexer.as_ref());
        for (a, indexer) in indexers.enumerate() {
            let (k, v) = keys.layer(a / 2);
            let raw = if a % 2 == 0 { k } else { v };
            let raw = raw
                .reshape([1, 1, 56, d])
                .slice([0..1, 0..1, 0..total, 0..d]);
            let want = indexer.pool_prefix(&SPARSE_TOY, raw, cache.hybrid.rope());
            let got = cache.pooled[a]
                .clone()
                .slice([0..1, 0..1, 0..total / c, 0..d]);
            let (want, got) = (want.into_data(), got.into_data());
            let (want, got) = (
                want.as_slice::<f32>().unwrap(),
                got.as_slice::<f32>().unwrap(),
            );
            for (e, (g, w)) in got.iter().zip(want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "prompt {len}, layer {a}, element {e}"
                );
            }
        }
    }
}
