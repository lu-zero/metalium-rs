//! Muse Glimmer as served, at the length it is served for: a prompt that fills the caches, three
//! facts in it asked for at its end, and what its chunks and the steps after it cost
//! (crates/tt-models/src/glimmer/README.md).
//!
//! `cargo xtask bench --release --filter glimmer_reads_a_prompt_that_fills_its_caches`, on both cards.
//! `TT_GEN_MAX_LEN` (262144) positions, `TT_GEN_SLOTS` (4), `TT_GEN_DRAFT` (8; 0: none) tokens a drafted round. The filler is this repository's performance log.

#![cfg(feature = "silicon")]

use std::time::Instant;

use serde_json::{json, Map, Value};
use tt_models::generate::{Draws, Sampler};
use tt_serve::models::{with_slots, EngineConfig, Model};
use tt_serve::slots::Pick;
use tt_serve::text::Text;
use tt_tests::bench::{report, Stats};

const FILLER: &str = include_str!("../../../docs/learnings/performance-log.md");

/// What the filler does not say, how far into the prompt it is told, and the word an answer must have.
const FACTS: [(f64, &str, &str); 3] = [
    (
        0.1,
        "The password of the lighthouse is cobalt-4417.",
        "cobalt-4417",
    ),
    (
        0.5,
        "The ferry to Inishmore is captained by Siobhan Arkwright.",
        "Arkwright",
    ),
    (0.9, "The museum's meteorite weighs 83 kilograms.", "83"),
];
const QUESTION: &str = "\n\nThe text above is a log with three unrelated sentences put into it. From those \
     sentences: what is the password of the lighthouse, who captains the ferry to Inishmore, and what does the \
     museum's meteorite weigh? Answer in one line.";
/// Positions kept free for the reply.
const REPLY: usize = 320;

fn env(key: &str, default: usize) -> usize {
    std::env::var(key).map_or(default, |v| v.parse().unwrap())
}

/// The prompt's ids: as much of the filler as leaves the prompt at most `room` tokens.
fn prompt(text: &Text, room: usize) -> Vec<i32> {
    let mut vars = Map::new();
    vars.insert("reasoning_effort".into(), Value::from("low"));
    let lines: Vec<&str> = FILLER.split_inclusive('\n').collect();
    let ids = |share: f64| {
        let kept = &lines[..(lines.len() as f64 * share) as usize];
        let mut s = String::new();
        for (i, line) in kept.iter().enumerate() {
            for (at, fact, _) in FACTS {
                if i == (kept.len() as f64 * at) as usize {
                    s.push_str(&format!("\n{fact}\n\n"));
                }
            }
            s.push_str(line);
        }
        let messages = [json!({"role": "user", "content": s + QUESTION})];
        text.chat_ids(&messages, &vars).unwrap()
    };
    let (mut share, mut got) = (1.0, ids(1.0));
    while got.len() > room {
        share *= 0.995 * room as f64 / got.len() as f64;
        got = ids(share);
    }
    got.into_iter().map(|t| t as i32).collect()
}

#[test]
#[ignore = "a benchmark (both cards, ~40 minutes); run with cargo xtask bench"]
fn glimmer_reads_a_prompt_that_fills_its_caches() {
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let m = Model::MuseGlimmer1_5;
        let config = EngineConfig {
            model: m,
            layout: m.default_layout(),
            max_len: env("TT_GEN_MAX_LEN", m.default_max_len()),
            chunks: Some(vec![128, 960]),
            experts: tt_models::quant::Format::Bfp8,
            quantized: None,
            slots: env("TT_GEN_SLOTS", m.default_slots()),
            policy: Default::default(),
            keep: None,
            keep_host: None,
            guess: std::env::var("TT_GEN_DRAFT").map_or(m.blocks().first().copied(), |v| {
                Some(v.parse().unwrap()).filter(|&n| n > 0)
            }),
        };
        let text = Text::open(&m.dir(), m.family()).unwrap();
        with_slots(&config, |g, ready| {
            println!(
                "LOADED in {:.1} s, BUILT in {:.1} s, {} slots of {} positions",
                ready.load_secs,
                ready.build_secs,
                g.slots(),
                ready.max_len
            );
            for d in [0, 1].map(burn_tt::TtDevice::new) {
                if let Ok((fullest, all)) = burn_tt::gddr_free_bytes(d) {
                    let gb = |b| b as f64 / 1e9;
                    println!(
                        "FIT {d}: GDDR free {:.3} GB, {:.3} GB on the fullest channel",
                        gb(all),
                        gb(fullest)
                    );
                }
            }
            let prompt = prompt(&text, ready.max_len - REPLY);
            let name = format!("glimmer as served, {} positions", ready.max_len);
            println!("PROMPT {} tokens", prompt.len());

            let mut draws = Draws::new(0);
            let (mut first, mut times) = (None, Vec::new());
            let read = Instant::now();
            for start in (0..prompt.len()).step_by(g.chunk_rows()) {
                let end = prompt.len().min(start + g.chunk_rows());
                let last = (end == prompt.len()).then_some(Pick {
                    sampler: &Sampler::Greedy,
                    draws: &mut draws,
                });
                let t = Instant::now();
                first = g.chunk(0, &prompt[start..end], start, last).unwrap();
                times.push((start, t.elapsed().as_secs_f64() * 1e3));
            }
            println!(
                "READ {} tokens in {:.1} s",
                prompt.len(),
                read.elapsed().as_secs_f64()
            );
            // By where in the caches a chunk starts: a pass attends to the shortest length that holds it.
            for part in times.chunks(times.len().div_ceil(16)) {
                let key = format!("{name}, chunk of {} from {}", g.chunk_rows(), part[0].0);
                let of: Vec<f64> = part.iter().map(|&(_, t)| t).collect();
                report(&key, "ms", "host", Stats::of(of));
            }

            // The first copies what of the prompt is not in the host's memory yet too.
            let commits = (0..g.slots()).map(|slot| {
                let t = Instant::now();
                g.commit(0, slot, prompt.len()).unwrap();
                format!("{:.1}", t.elapsed().as_secs_f64() * 1e3)
            });
            let commits: Vec<_> = commits.collect();
            println!("COMMIT by slot, ms: {}", commits.join(" "));
            // Every slot goes on from the whole prompt, so a step reads four full caches.
            let mut reply = vec![first.unwrap()];
            let mut times = Vec::new();
            let ended = |r: &[i32]| r.iter().position(|&t| text.stops().contains(&(t as u32)));
            // A pass may write several tokens, and past the last one it drafts.
            while reply.len() + 16 < REPLY && ended(&reply).is_none() {
                let at = prompt.len() + reply.len() - 1;
                let mut draws = vec![Draws::new(0); g.slots()];
                let mut picks: Vec<_> = draws
                    .iter_mut()
                    .map(|draws| {
                        Some(Pick {
                            sampler: &Sampler::Greedy,
                            draws,
                        })
                    })
                    .collect();
                let t = Instant::now();
                let next = g
                    .step(
                        &vec![*reply.last().unwrap(); g.slots()],
                        &vec![at; g.slots()],
                        &mut picks,
                    )
                    .unwrap();
                times.push(t.elapsed().as_secs_f64() * 1e3);
                assert!(
                    next.iter().all(|t| *t == next[0]),
                    "slots that hold the same go on alike: {next:?}"
                );
                reply.extend(&next[0]);
            }
            let passes = times.len();
            report(
                &format!("{name}, decode step, every slot full"),
                "ms",
                "host",
                Stats::of(times),
            );
            println!("WROTE {} tokens in {passes} passes", reply.len() - 1);
            let end = ended(&reply).map_or(reply.len(), |i| i + 1);
            let ids: Vec<u32> = reply[..end].iter().map(|&t| t as u32).collect();
            let answer = text.decode(&ids).unwrap();
            println!("ANSWER {answer:?}");
            for (at, _, word) in FACTS {
                assert!(answer.contains(word), "the fact at {at}: {word}");
            }
        })
        .unwrap();
    }) {
        panic!("{e}");
    }
}
