use std::ops::Range;

use burn_flex::{Flex, FlexDevice};
use burn_tt::storage::{RowSource, Rows};

use super::super::tests::{ids, model, TINY};
use super::super::Glimmer;
use super::*;

/// A model in memory as a source of weights.
pub(crate) struct InMemory<'a>(pub &'a Glimmer<Flex>);

impl InMemory<'_> {
    fn matrix(&self, name: &str) -> Tensor<Flex, 2> {
        let m = self.0;
        if name == "embed_tokens" {
            return m.embed_tokens.weight.val();
        }
        if name == "lm_head" {
            return m.lm_head.weight.val();
        }
        let mut path = name.splitn(3, '.');
        let layer = path.nth(1).unwrap().parse::<usize>().unwrap();
        let l = &m.layers[layer];
        match path.next().unwrap() {
            "self_attn.q_proj" => &l.self_attn.q_proj,
            "self_attn.k_proj" => &l.self_attn.k_proj,
            "self_attn.v_proj" => &l.self_attn.v_proj,
            "self_attn.gate_proj" => &l.self_attn.gate_proj,
            "self_attn.o_proj" => &l.self_attn.o_proj,
            "mlp.gate_proj" => &l.mlp.gate_proj,
            "mlp.up_proj" => &l.mlp.up_proj,
            "mlp.down_proj" => &l.mlp.down_proj,
            other => panic!("{other}"),
        }
        .weight
        .val()
    }
}

impl Weights for InMemory<'_> {
    fn joined(&self, parts: &[(&str, Range<usize>)], inputs: Range<usize>) -> Arc<dyn RowSource> {
        let parts = parts
            .iter()
            .map(|(name, out)| self.matrix(name).slice([inputs.clone(), out.clone()]))
            .collect();
        let joined = Tensor::cat(parts, 1);
        let shape = joined.dims();
        let values: Vec<f32> = joined.into_data().to_vec().unwrap();
        Arc::new(Rows::new(values, shape))
    }

    fn vector(&self, name: &str) -> Vec<f32> {
        self.0.norm_weight(name).into_data().to_vec().unwrap()
    }
}

pub(crate) fn sharded(model: &Glimmer<Flex>, shards: usize) -> ShardedGlimmer<Flex> {
    let storage = Storage {
        matrix: &|s, _, d| f32s(&*s, d),
        table: &|s, d| f32s(&*s, d),
        operand: DType::F32,
        parts: None,
        kv: DType::F32,
    };
    // `TINY`'s heads are narrower than a tile, which only a card minds.
    ShardedGlimmer::new(
        model.config(),
        model.depth(),
        &InMemory(model),
        &storage,
        &vec![FlexDevice; shards],
        Arc::new(crate::parallel::SameDevice),
    )
}

pub(crate) fn at(x: &[i64]) -> Tensor<Flex, 1, Int> {
    Tensor::from_data(x, &FlexDevice)
}

/// The shards' logits side by side; a lone shard's are taken for every shard's.
pub(crate) fn joined(m: &ShardedGlimmer<Flex>, mut parts: Vec<Tensor<Flex, 2>>) -> Vec<f32> {
    while parts.len() < m.of {
        parts.push(parts[0].clone());
    }
    read(&Tensor::cat(parts, 1))
}

fn read(t: &Tensor<Flex, 2>) -> Vec<f32> {
    t.clone().into_data().to_vec().unwrap()
}

/// `prompt` in chunks of `c`, the last padded with a token of its own, then `forced` a token a
/// step: the logits after the prompt and after each forced token.
pub(crate) fn run(
    m: &ShardedGlimmer<Flex>,
    cache: &mut ShardedCache<Flex>,
    prompt: &[i32],
    forced: &[i32],
    c: usize,
) -> Vec<Vec<f32>> {
    let shards = m.devices().len();
    let len = cache.max_len();
    let mut out = Vec::new();
    for (i, part) in prompt.chunks(c).enumerate() {
        let mut padded = part.to_vec();
        padded.resize(c, 63);
        let (logits, state) = m.chunk(
            &vec![ids(&padded); shards],
            &vec![at(&[(i * c) as i64]); shards],
            &vec![at(&[part.len() as i64 - 1]); shards],
            len,
            cache,
        );
        cache.set_state(state);
        out = vec![joined(m, logits)];
    }
    for (i, &token) in forced.iter().enumerate() {
        let (logits, state) = m.step(
            &vec![ids(&[token]); shards],
            &vec![at(&[(prompt.len() + i) as i64]); shards],
            len,
            cache,
        );
        cache.set_state(state);
        out.push(joined(m, logits));
    }
    out
}

fn reference(model: &Glimmer<Flex>, prompt: &[i32], forced: &[i32]) -> Vec<Vec<f32>> {
    let mut cache = model.cache(prompt.len() + forced.len(), DType::F32, &FlexDevice);
    let mut out = vec![read(&model.forward(ids(prompt), &mut cache, DType::F32))];
    for &token in forced {
        out.push(read(&model.forward(ids(&[token]), &mut cache, DType::F32)));
    }
    out
}

fn worst(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    let pairs = a.iter().flatten().zip(b.iter().flatten());
    pairs.map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn tokens(n: usize, seed: usize) -> Vec<i32> {
    (0..n)
        .map(|i| ((i * i * 7 + 13 * i + seed) % 61) as i32)
        .collect()
}

/// Far above rounding (the runs differ by about 1e-6: products of other shapes sum in other
/// orders) and far below what a wrong position, window or part moves (tenths): the controls of
/// each test below assert the second half.
const SAME: f32 = 1e-4;
const OTHER: f32 = 1e-2;

/// Chunks and steps over a ring that wraps several times are the eager model with every position
/// kept, on one shard and on two, the last chunk padded. The ring is the shortest a chunk of 4
/// allows (window 3: 6 rows); the control, a ring one row shorter, loses a position a chunk's
/// first row still sees.
#[test]
fn chunks_and_steps_over_a_ring_are_the_eager_model() {
    let eager = model(&TINY);
    let (prompt, forced) = (tokens(18, 3), tokens(9, 5));
    let want = reference(&eager, &prompt, &forced);
    for (shards, bounded) in [(1, false), (2, false), (1, true), (2, true)] {
        let mut m = sharded(&eager, shards);
        m.bounded = Some(bounded);
        let mut cache = m.cache_of(32, 1, 6);
        let got = run(&m, &mut cache, &prompt, &forced, 4);
        let d = worst(&got, &want);
        eprintln!("{shards} shards, bounded {bounded}, ring 6: {d:e}");
        assert!(d < SAME, "{shards} shards, bounded {bounded}: {d}");
    }
    let m = sharded(&eager, 1);
    let mut short = m.cache_of(32, 1, 6);
    // The check that refuses such a chunk, passed by naming a narrower window for it alone.
    let mut lax = sharded(&eager, 1);
    lax.config.sliding_window = 2;
    short = ShardedCache {
        ring: 5,
        state: short
            .state
            .iter()
            .map(|s| {
                s.iter()
                    .enumerate()
                    .map(|(i, t)| match TINY.is_global(i / 2) {
                        true => t.clone(),
                        false => t.clone().narrow(2, 0, 5),
                    })
                    .collect()
            })
            .collect(),
        ..short
    };
    let d = worst(&run(&lax, &mut short, &prompt, &forced, 4), &want);
    eprintln!("a ring one row short: {d:e}");
    assert!(d > OTHER, "{d}");
}

/// Two shards' parts summed are the whole model; one part taken twice ([`Echo`]) is not.
#[test]
fn the_shards_parts_sum_to_the_whole() {
    let eager = model(&TINY);
    let (prompt, forced) = (tokens(8, 1), tokens(2, 9));
    let mut two = sharded(&eager, 2);
    let mut cache = two.cache(16, 1, 8);
    let want = run(
        &sharded(&eager, 1),
        &mut cache_one(&eager),
        &prompt,
        &forced,
        8,
    );
    let d = worst(&run(&two, &mut cache, &prompt, &forced, 8), &want);
    assert!(d < SAME, "{d}");
    two.shards.truncate(1);
    two.link = Arc::new(Echo(2));
    let mut cache = two.cache(16, 1, 8);
    let d = worst(&run(&two, &mut cache, &prompt, &forced, 8), &want);
    assert!(d > OTHER, "{d}");
}

fn cache_one(eager: &Glimmer<Flex>) -> ShardedCache<Flex> {
    sharded(eager, 1).cache(16, 1, 8)
}

/// A step of three sequences at three positions, one of them past a ring's wrap, gives each its
/// own step's logits; the control swaps two sequences' caches.
#[test]
fn a_step_of_sequences_at_their_own_positions_is_each_alone() {
    let eager = model(&TINY);
    for (shards, bounded) in [(1, false), (2, false), (1, true), (2, true)] {
        let mut m = sharded(&eager, shards);
        m.bounded = Some(bounded);
        let prompts = [tokens(3, 1), tokens(17, 2), tokens(9, 4)];
        let forced = tokens(4, 8);
        let (mut alone, mut caches) = (Vec::new(), Vec::new());
        for p in &prompts {
            let mut cache = m.cache_of(24, 1, 6);
            run(&m, &mut cache, p, &[], 4);
            caches.push(cache.clone());
            let all = run(&m, &mut cache.clone(), p, &forced, 4);
            alone.push(all[1..].to_vec());
        }
        let batched = |order: [usize; 3]| {
            let mut cache = m.cache_of(24, 3, 6);
            let state = (0..shards)
                .map(|s| {
                    (0..2 * TINY.layers)
                        .map(|i| {
                            let each = order.map(|b| caches[b].state[s][i].clone());
                            Tensor::cat(each.to_vec(), 0)
                        })
                        .collect()
                })
                .collect();
            cache.set_state(state);
            let mut worst = 0f32;
            for (i, &token) in forced.iter().enumerate() {
                let tokens = ids(&[token; 3]).reshape([3, 1]);
                let positions: Vec<i64> = prompts.iter().map(|p| (p.len() + i) as i64).collect();
                let (logits, state) = m.step(
                    &vec![tokens; shards],
                    &vec![at(&positions); shards],
                    24,
                    &cache,
                );
                cache.set_state(state);
                for (row, want) in joined(&m, logits).chunks(TINY.vocab).zip(&alone) {
                    let d = row.iter().zip(&want[i]).map(|(x, y)| (x - y).abs());
                    worst = d.fold(worst, f32::max);
                }
            }
            worst
        };
        let d = batched([0, 1, 2]);
        eprintln!("{shards} shards, three sequences: {d:e}");
        assert!(d < SAME, "{d}");
        let d = batched([1, 0, 2]);
        assert!(d > OTHER, "{d}");
    }
}

/// A step of four tokens a sequence gives after each the logits its own step gives, on one shard
/// and two, by both attentions, over rings that wrap; and tokens refused leave nothing behind: the
/// next step starts at the first of them, over their rows. The control keeps one refused token.
#[test]
fn a_step_of_drafted_tokens_is_a_step_each_and_refused_ones_leave_nothing() {
    let eager = model(&TINY);
    for (shards, bounded) in [(1, false), (2, false), (1, true), (2, true)] {
        let mut m = sharded(&eager, shards);
        m.bounded = Some(bounded);
        let prompts = [tokens(3, 1), tokens(17, 2), tokens(9, 4)];
        let forced = tokens(14, 8);
        let (mut alone, mut caches) = (Vec::new(), Vec::new());
        for p in &prompts {
            let mut cache = m.cache_of(36, 1, 6);
            run(&m, &mut cache, p, &[], 4);
            caches.push(cache.clone());
            let all = run(&m, &mut cache.clone(), p, &forced, 4);
            alone.push(all[1..].to_vec());
        }
        // Each pass's tokens right (its `kept` first) and then others, the next going on after `on`.
        let drafted = |passes: [(usize, usize); 4]| {
            let mut cache = m.cache_of(36, 3, 6);
            let side_by_side = |s: usize| {
                let each = |i: usize| caches.iter().map(move |c| c.state[s][i].clone());
                (0..2 * TINY.layers)
                    .map(|i| Tensor::cat(each(i).collect(), 0))
                    .collect()
            };
            cache.set_state((0..shards).map(side_by_side).collect());
            let (mut worst, mut at_token) = (0f32, 0);
            for (kept, on) in passes {
                let row: Vec<i32> = (0..4)
                    .map(|i| match i < kept {
                        true => forced[at_token + i],
                        false => (forced[at_token + i] + 7) % 61,
                    })
                    .collect();
                let tokens = ids(&row.repeat(3)).reshape([3, 4]);
                let first: Vec<i64> = prompts
                    .iter()
                    .map(|p| (p.len() + at_token) as i64)
                    .collect();
                let (logits, state) =
                    m.step(&vec![tokens; shards], &vec![at(&first); shards], 36, &cache);
                cache.set_state(state);
                let got = joined(&m, logits);
                assert_eq!(got.len(), 12 * TINY.vocab);
                for (rows, want) in got.chunks(4 * TINY.vocab).zip(&alone) {
                    for (i, row) in rows.chunks(TINY.vocab).take(kept).enumerate() {
                        let d = row.iter().zip(&want[at_token + i]);
                        let d = d.map(|(x, y)| (x - y).abs());
                        worst = d.fold(worst, f32::max);
                    }
                }
                at_token += on;
            }
            worst
        };
        let d = drafted([(2, 2), (1, 1), (4, 4), (3, 3)]);
        eprintln!("{shards} shards, bounded {bounded}, drafted: {d:e}");
        assert!(d < SAME, "{d}");
        let d = drafted([(2, 3), (1, 1), (4, 4), (3, 3)]);
        assert!(d > OTHER, "a refused token kept: {d}");
    }
}
