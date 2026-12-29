use super::*;

use burn::tensor::TensorData;

use super::host_rows::with_rows_ahead;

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

/// Two rows of a vocabulary cut in two: from their short lists each draws the token it draws from
/// all its logits, with as many draws read, or says that it needs them and has read none.
#[test]
fn a_choice_from_short_lists_is_the_one_from_every_logit() {
    use super::{Choices, Draws, Sampler};
    let (n, rows) = (2 * 32 * 300, 2);
    let mut d = Draws::new(5);
    let (mut listed, mut short, mut differ) = (0, 0, 0);
    for case in 0..60 {
        // Few values at times, so that many are equal at a cut-off.
        let levels = [1e6, 3000.0, 40.0][case % 3];
        let mut v: Vec<f32> = (0..rows * n)
            .map(|_| (d.draw() * levels).floor() / levels * 30.0)
            .collect();
        if case % 10 == 9 {
            v[case] = f32::NAN;
        }
        let cards = [0, n / 2].map(|at| {
            let part = |r: usize| &v[r * n + at..][..n / 2];
            let lists = (0..rows).flat_map(|r| burn_tt::candidates_on_host(part(r)));
            let logits: Vec<f32> = (0..rows).flat_map(|r| part(r).to_vec()).collect();
            ((at, lists.collect::<Vec<f32>>()), logits)
        });
        let (lists, logits) = cards.into_iter().unzip();
        let all = Choices {
            logits,
            rows,
            ..Default::default()
        };
        let few = Choices {
            lists,
            rows,
            ..Default::default()
        };
        for (top_k, top_p) in [(1, None), (20, Some(0.8)), (64, Some(0.95)), (64, None)] {
            let sampler = Sampler::Sample {
                temperature: [1.0, 0.6][case % 2],
                top_k: Some(top_k),
                top_p,
                seed: 0,
            };
            assert!(!sampler.needs_logits());
            for row in 0..rows {
                let (mut a, mut b) = (d.clone(), d.clone());
                let want = all.choose(row, &sampler, &mut a);
                let Some(got) = few.choose(row, &sampler, &mut b) else {
                    assert_eq!(b.uniform(), d.clone().uniform(), "a draw was read");
                    short += 1;
                    continue;
                };
                assert_eq!(Some(got), want, "case {case}, row {row}, {sampler:?}");
                assert_eq!(a.uniform(), b.uniform(), "draws read");
                listed += 1;
                differ += usize::from(got as usize != super::argmax(&v[row * n..][..n]));
                d.uniform();
            }
        }
    }
    assert!(
        listed > 200 && short > 0 && differ > 50,
        "{listed} {short} {differ}"
    );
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
                let lt =
                    Tensor::<Flex, 2>::from_data(TensorData::new(x.clone(), [1, n]), &FlexDevice);
                let [r, w] = sample_layout(n, &sampler);
                let mut laid = g.clone();
                laid.resize(r * w, 0.0);
                let gt = Tensor::<Flex, 2>::from_data(TensorData::new(laid, [r, w]), &FlexDevice);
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
