//! Stress: Muse Glimmer's prompt chunks and drafting rounds, one after another for `TT_STRESS_SECS`
//! (1200), every chunk's token and every round's the ones it gave the first time. It holds the mover to
//! one multicast at a time from a tile (`docs/learnings/silicon-operating-notes.md`, "A multicast that
//! never ends"): with each request of a weight stream's chunk reserving its own path, half the model
//! jammed card 0's NoC after 2,652 and 3,048 chunks, and multicasts alone did not.
//!
//! `half_the_model_on_one_card` is shard 0 of two on one card (`glimmer::sharded::Echo`): nothing but
//! the card's own work is under way. `both_halves_on_two_cards` has their exchanges beside it. A hang
//! needs both cards reset, so hold both:
//!
//! `tt-lock.sh all env TT_STALL_DUMP=1 cargo xtask silicon --release --include-ignored --device 0
//! --timeout-secs 3000 --filter stress_glimmer`

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use burn_tt::Tt;
use tt_models::generate::{Draws, Sampler};
use tt_models::glimmer::checkpoint::Checkpoint;
use tt_models::glimmer::dflash::{DFlashConfig, MUSE_GLIMMER_1_5_DFLASH};
use tt_models::glimmer::sharded::ShardedGlimmer;
use tt_models::glimmer::traced::{card_storage, Plan, Traced, FIDELITY};
use tt_models::glimmer::MUSE_GLIMMER_1_5;
use tt_models::parallel::RingLink;
use tt_tests::burn_device::{with_device, with_mesh_pair, Config};

const CHUNK: usize = 960;
const DRAFT: usize = 8;

fn env(key: &str, default: usize) -> usize {
    std::env::var(key).map_or(default, |v| v.trim().parse().expect(key))
}

fn config() -> Config {
    Config {
        tiles: Some(burn_tt::TileChoice::All),
        fidelity: FIDELITY,
        ..Config::default()
    }
}

/// `TT_STRESS_CHUNKS` (12) chunks a cycle and `TT_STRESS_ROUNDS` (4) rounds after them.
fn run(model: ShardedGlimmer<Tt>) {
    let (chunks, rounds) = (env("TT_STRESS_CHUNKS", 12), env("TT_STRESS_ROUNDS", 4));
    let model = if rounds == 0 {
        model
    } else {
        let last = model.depth() - 1;
        let taps = MUSE_GLIMMER_1_5_DFLASH.taps.iter().map(|&l| l.min(last));
        let config = DFlashConfig {
            taps: taps.collect::<Vec<_>>().leak(),
            ..MUSE_GLIMMER_1_5_DFLASH
        };
        let weights = Checkpoint::muse_glimmer_1_5_draft().unwrap();
        model.with_draft(&config, &weights, &card_storage())
    };
    let plan = Plan {
        max_len: 17_280,
        slots: 3,
        chunks: vec![CHUNK],
        lens: vec![17_280, 4_800],
        checks: Vec::new(),
        rounds: (rounds > 0).then_some(DRAFT).into_iter().collect(),
    };
    let g = Traced::new(&model, &plan).unwrap_or_else(|e| panic!("{e}"));
    let tokens: Vec<i32> = (0..CHUNK as i32).map(|i| 1000 + 7 * i).collect();
    let until = Instant::now() + Duration::from_secs(env("TT_STRESS_SECS", 1200) as u64);
    let mut first: HashMap<(usize, usize), Vec<i32>> = HashMap::new();
    let (mut cycles, mut done) = (0, [0usize; 2]);
    let mut same = |key: (usize, usize), got: Vec<i32>| {
        let kept = first.entry(key).or_insert_with(|| got.clone());
        assert_eq!(*kept, got, "(kind, index) {key:?} gave other tokens");
    };
    while Instant::now() < until {
        let mut draws = Draws::new(0);
        for c in 0..chunks {
            let next = g
                .chunk(&tokens, c * CHUNK, Some((&Sampler::Greedy, &mut draws)))
                .unwrap_or_else(|e| panic!("after {done:?} chunks and rounds: {e}"));
            same((0, c), next.into_iter().collect());
            done[0] += 1;
        }
        // Every slot holds the prompt from the first cycle on, so a round is the same each time.
        for slot in 0..if cycles == 0 { plan.slots } else { 1 } {
            g.commit(slot, chunks * CHUNK).unwrap();
        }
        for r in 0..rounds {
            let mut draws = vec![Draws::new(0); plan.slots];
            let mut picks: Vec<_> = draws
                .iter_mut()
                .map(|d| Some((&Sampler::Greedy, d)))
                .collect();
            let at = chunks * CHUNK;
            let got = g
                .round(
                    DRAFT,
                    &vec![1000; plan.slots],
                    &vec![at; plan.slots],
                    &mut picks,
                )
                .unwrap_or_else(|e| panic!("after {done:?} chunks and rounds: {e}"));
            // The first round of a cycle reads what the last left in the draft's caches.
            if cycles > 0 {
                same((1, r), got.concat());
            }
            done[1] += 1;
        }
        cycles += 1;
        if cycles % 50 == 0 {
            println!("STRESS {cycles} cycles, {done:?} chunks and rounds");
        }
    }
    println!("STRESS done: {cycles} cycles, {done:?} chunks and rounds");
}

#[test]
#[ignore = "a stress run of minutes: cargo xtask silicon --include-ignored"]
fn half_the_model_on_one_card() {
    with_device(config(), |d| {
        burn_tt::set_capture_reuse(d, true).unwrap();
        let depth = env("TT_STRESS_LAYERS", 4);
        let weights = Checkpoint::muse_glimmer_1_5(depth).unwrap();
        run(ShardedGlimmer::lone(
            &MUSE_GLIMMER_1_5,
            depth,
            &weights,
            &card_storage(),
            &d,
            2,
        ));
    });
}

#[test]
#[ignore = "a stress run of minutes on both cards: cargo xtask silicon --include-ignored"]
fn both_halves_on_two_cards() {
    with_mesh_pair(config(), |devices| {
        for d in devices {
            burn_tt::set_capture_reuse(d, true).unwrap();
        }
        let depth = env("TT_STRESS_LAYERS", 4);
        let weights = Checkpoint::muse_glimmer_1_5(depth).unwrap();
        run(ShardedGlimmer::new(
            &MUSE_GLIMMER_1_5,
            depth,
            &weights,
            &card_storage(),
            &devices,
            Arc::new(RingLink),
        ));
    });
}
