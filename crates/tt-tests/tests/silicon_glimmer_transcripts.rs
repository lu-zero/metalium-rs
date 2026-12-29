//! Muse Glimmer's own replies, written on the cards as token ids, for measuring what its DFlash-2
//! draft gets accepted (`glimmer-acceptance`, crates/tt-models/src/glimmer/README.md).
//!
//! `cargo xtask bench --release --filter glimmer_writes_transcripts` writes `TT_TRANSCRIPTS` (a
//! path): `[{"name", "prompt": [ids], "continuation": [ids], "sampled"}]`. Each prompt is answered
//! twice, greedily and drawn at the served defaults, up to `TT_GEN_NEW` (256) tokens or its end.

#![cfg(feature = "silicon")]

use std::time::Instant;

use serde_json::{json, Map, Value};
use tt_models::generate::{Draws, Sampler};
use tt_models::glimmer::checkpoint::Checkpoint;
use tt_models::glimmer::dflash::MUSE_GLIMMER_1_5_DFLASH;
use tt_models::glimmer::sharded::ShardedGlimmer;
use tt_models::glimmer::traced::{card_storage, Plan, Traced, FIDELITY};
use tt_models::glimmer::MUSE_GLIMMER_1_5;
use tt_models::parallel::RingLink;
use tt_serve::models::{with_slots, EngineConfig, Model};
use tt_serve::slots::{Pick, SlotDecoder};
use tt_serve::text::Text;
use tt_tests::bench::{report, Stats};
use tt_tests::burn_device::{with_mesh_pair, Config};

/// What is asked, and the reasoning effort it is asked with: chat, prose, code, arithmetic,
/// extraction and translation.
const PROMPTS: [(&str, &str, &str); 8] = [
    (
        "tides",
        "low",
        "Explain to a curious twelve-year-old why there are two high tides a day, not one.",
    ),
    (
        "story",
        "low",
        "Write the opening of a short story about a lighthouse keeper who finds a letter addressed to her, dated tomorrow.",
    ),
    (
        "lru",
        "low",
        "Implement an LRU cache in Rust with O(1) get and put, using only the standard library. Include a few unit tests.",
    ),
    (
        "bug",
        "high",
        "This Python function should return the longest run of equal elements in a list, but it is wrong for some inputs. Find the bug, explain it, and fix it.\n\ndef longest_run(xs):\n    best = cur = 1\n    for i in range(1, len(xs)):\n        if xs[i] == xs[i - 1]:\n            cur += 1\n        else:\n            best = max(best, cur)\n            cur = 1\n    return best",
    ),
    (
        "trains",
        "high",
        "Two trains leave towns 390 km apart at the same time, heading towards each other at 70 km/h and 60 km/h. A bird flies back and forth between them at 110 km/h until they meet. How far does the bird fly, and how far from the first town do they meet?",
    ),
    (
        "count",
        "high",
        "How many positive integers below 1000 are divisible by 3 or 5 but not by 15? Reason step by step.",
    ),
    (
        "extract",
        "low",
        "Extract every person, their role and their city from this text as a JSON array.\n\nAmara Osei, who runs the Accra office, met the auditor Lars Lindqvist in Malmo last week. The contract was drawn up by Priya Raman, a lawyer from Chennai, and signed by the chief engineer, Tomas Novak, at his workshop in Brno. The driver, Jonas Keller of Basel, waited outside.",
    ),
    (
        "translate",
        "low",
        "Translate into French, then into German: 'The committee will publish its findings in March. Until then, members are asked not to speak to the press about the bridge, the delays, or the cost.'",
    ),
];

/// As the model's authors advise, and `tt-serve` draws by default.
const ADVISED: Sampler = Sampler::Sample {
    temperature: 1.0,
    top_k: Some(64),
    top_p: Some(0.95),
    seed: 0,
};

/// Replies to `prompts`, a slot each, until every one has ended or has `new` tokens.
fn replies(
    g: &dyn SlotDecoder,
    prompts: &[Vec<i32>],
    sampler: impl Fn(usize) -> Sampler,
    new: usize,
    stops: &[u32],
) -> Vec<Vec<i32>> {
    let samplers: Vec<Sampler> = (0..prompts.len()).map(&sampler).collect();
    let mut draws: Vec<Draws> = (0..prompts.len()).map(|i| Draws::new(i as u64)).collect();
    let mut out: Vec<Vec<i32>> = Vec::new();
    for (slot, p) in prompts.iter().enumerate() {
        let mut first = None;
        for start in (0..p.len()).step_by(g.chunk_rows()) {
            let end = p.len().min(start + g.chunk_rows());
            let last = (end == p.len()).then(|| Pick {
                sampler: &samplers[slot],
                draws: &mut draws[slot],
            });
            first = g.chunk(0, &p[start..end], start, last).unwrap();
        }
        g.commit(0, slot, p.len()).unwrap();
        out.push(vec![first.unwrap()]);
    }
    let live = |o: &Vec<i32>| o.len() < new && !stops.contains(&(*o.last().unwrap() as u32));
    while out.iter().any(live) {
        let (mut tokens, mut positions) = (vec![0; g.slots()], vec![0; g.slots()]);
        for (slot, o) in out.iter().enumerate() {
            // An ended reply's slot is fed its last token again where it was; nothing reads it.
            tokens[slot] = *o.last().unwrap();
            positions[slot] = prompts[slot].len() + o.len() - 1;
        }
        let mut picks: Vec<Option<Pick<'_>>> = (0..g.slots()).map(|_| None).collect();
        for ((pick, o), (s, d)) in picks
            .iter_mut()
            .zip(&out)
            .zip(samplers.iter().zip(&mut draws))
        {
            *pick = live(o).then_some(Pick {
                sampler: s,
                draws: d,
            });
        }
        let next = g.step(&tokens, &positions, &mut picks).unwrap();
        for (o, t) in out.iter_mut().zip(next) {
            if live(o) {
                o.extend(t);
            }
        }
    }
    out
}

#[test]
#[ignore = "writes a measurement's input; run with cargo xtask bench"]
fn glimmer_writes_transcripts() {
    let path = std::env::var("TT_TRANSCRIPTS").expect("TT_TRANSCRIPTS=<file>");
    let new = std::env::var("TT_GEN_NEW").map_or(256, |v| v.parse().unwrap());
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let m = Model::MuseGlimmer1_5;
        let config = EngineConfig {
            model: m,
            layout: m.default_layout(),
            max_len: 8640,
            chunks: Some(vec![128, 960]),
            experts: tt_models::quant::Format::Bfp8,
            quantized: None,
            slots: m.default_slots(),
            keep: None,
            keep_host: None,
            policy: Default::default(),
            guess: None,
        };
        let text = Text::open(&m.dir(), m.family()).unwrap();
        let ask = |effort: &str, content: &str| -> Vec<i32> {
            let mut vars = Map::new();
            vars.insert("reasoning_effort".into(), Value::from(effort));
            let ids = text.chat_ids(&[json!({"role": "user", "content": content})], &vars);
            ids.unwrap().into_iter().map(|t| t as i32).collect()
        };
        let prompts: Vec<Vec<i32>> = PROMPTS.iter().map(|(_, e, c)| ask(e, c)).collect();
        with_slots(&config, |g, _| {
            let mut all = Vec::new();
            for sampled in [false, true] {
                for (names, prompts) in PROMPTS.chunks(g.slots()).zip(prompts.chunks(g.slots())) {
                    let sampler = |_: usize| match sampled {
                        false => Sampler::Greedy,
                        true => ADVISED,
                    };
                    let out = replies(g, prompts, sampler, new, text.stops());
                    for (((name, ..), prompt), reply) in names.iter().zip(prompts).zip(out) {
                        let ids: Vec<u32> = reply.iter().map(|&t| t as u32).collect();
                        println!(
                            "TRANSCRIPT {name} sampled {sampled}: {} after {}: {:?}",
                            reply.len(),
                            prompt.len(),
                            text.decode(&ids).unwrap()
                        );
                        all.push(json!({
                            "name": format!("{name}{}", if sampled { ", sampled" } else { "" }),
                            "prompt": prompt,
                            "continuation": reply,
                            "sampled": sampled,
                        }));
                    }
                }
            }
            std::fs::write(&path, Value::from(all).to_string()).unwrap();
        })
        .unwrap();
    }) {
        panic!("{e}");
    }
}

/// The tokens of the two largest of `logits` with them, the first of equals first.
fn first_two(logits: &[f32]) -> [(i32, f32); 2] {
    let mut two = [(-1, f32::NEG_INFINITY); 2];
    for (i, &l) in logits.iter().enumerate() {
        if l > two[0].1 {
            two = [(i as i32, l), two[0]];
        } else if l > two[1].1 {
            two[1] = (i as i32, l);
        }
    }
    two
}

/// The greedy transcripts of `TT_TRANSCRIPTS` written again by rounds of `TT_GEN_ROUNDS` (8) tokens,
/// drafted and checked on the cards, `TT_GEN_SLOTS` (4) at a time: how many tokens a round keeps, what
/// it costs, and where a reply first differs from the one in the file. By rounds of 0 tokens a step
/// writes each token, and `TT_TRANSCRIPTS_OUT` gets the replies with each token's runner-up and how
/// far its logit is behind, which a later run prints where it differs. With `TT_GEN_SAMPLED` 1 the rounds
/// draw their tokens as `tt-serve` does by default, for what that costs: other replies, as long.
#[test]
#[ignore = "a benchmark; run with cargo xtask bench"]
fn glimmer_drafts_its_transcripts() {
    let env = |key: &str, default: usize| {
        std::env::var(key).map_or(default, |v| v.parse::<usize>().expect("a number"))
    };
    let path = std::env::var("TT_TRANSCRIPTS").expect("TT_TRANSCRIPTS=<file>");
    let all: Vec<Value> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let ids = |t: &Value, key: &str| -> Vec<i32> {
        let ids = t[key].as_array().unwrap().iter();
        ids.map(|i| i.as_i64().unwrap() as i32).collect()
    };
    let seconds: Vec<Value> = all
        .iter()
        .filter(|t| t["sampled"] == false)
        .map(|t| t["seconds"].clone())
        .collect();
    let all: Vec<(String, Vec<i32>, Vec<i32>)> = all
        .iter()
        .filter(|t| t["sampled"] == false)
        .map(|t| {
            let name = t["name"].as_str().unwrap().to_string();
            (name, ids(t, "prompt"), ids(t, "continuation"))
        })
        .collect();
    let (rows, slots) = (env("TT_GEN_ROUNDS", 8), env("TT_GEN_SLOTS", 4));
    let sampler = match env("TT_GEN_SAMPLED", 0) {
        0 => Sampler::Greedy,
        _ => ADVISED,
    };
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        fidelity: FIDELITY,
        ..Config::default()
    };
    with_mesh_pair(config, |devices| {
        for d in devices {
            burn_tt::set_capture_reuse(d, true).unwrap();
        }
        let depth = MUSE_GLIMMER_1_5.layers;
        let weights = Checkpoint::muse_glimmer_1_5(depth).unwrap();
        let storage = card_storage();
        let link = std::sync::Arc::new(RingLink);
        let model = ShardedGlimmer::<burn_tt::Tt>::new(
            &MUSE_GLIMMER_1_5,
            depth,
            &weights,
            &storage,
            &devices,
            link,
        );
        let draft = Checkpoint::muse_glimmer_1_5_draft().unwrap();
        let model = model.with_draft(&MUSE_GLIMMER_1_5_DFLASH, &draft, &storage);
        let plan = Plan {
            rounds: Vec::from_iter((rows > 0).then_some(rows)),
            ..Plan::for_context(4_800, slots, &[960])
        };
        let t = Instant::now();
        let g = Traced::new(&model, &plan).unwrap_or_else(|e| panic!("{e}"));
        println!("BUILT in {:.1} s", t.elapsed().as_secs_f64());
        println!("FALLBACKS {:?}", burn_tt::attention_fallbacks_named());
        for &d in g.devices() {
            let (fullest, all) = burn_tt::gddr_free_bytes(d).unwrap();
            let [all, fullest] = [all, fullest].map(|b| b as f64 / 1e9);
            println!("FIT {d}: GDDR free {all:.3} GB, {fullest:.3} GB on the fullest channel");
        }
        let (mut times, mut written, mut passes) = (Vec::new(), 0, 0);
        let mut fresh = Vec::new();
        for (group, seconds) in all.chunks(slots).zip(seconds.chunks(slots)) {
            let mut behind: Vec<Vec<(i32, f32)>> = vec![vec![(-1, 0.0)]; group.len()];
            let mut each: Vec<Draws> = (0..slots).map(|s| Draws::new(s as u64)).collect();
            let mut out: Vec<Vec<i32>> = Vec::new();
            for (slot, (_, prompt, _)) in group.iter().enumerate() {
                let mut first = None;
                for (i, part) in prompt.chunks(960).enumerate() {
                    let last = (i * 960 + part.len() == prompt.len())
                        .then_some((&sampler, &mut each[slot]));
                    first = g.chunk(part, i * 960, last).unwrap();
                }
                g.commit(slot, prompt.len()).unwrap();
                out.push(vec![first.unwrap()]);
            }
            let mut rounds = vec![0; group.len()];
            loop {
                let live: Vec<bool> = (0..slots)
                    .map(|s| group.get(s).is_some_and(|g| out[s].len() < g.2.len()))
                    .collect();
                if !live.contains(&true) {
                    break;
                }
                let (mut last, mut positions) = (vec![0; slots], vec![0; slots]);
                for (s, o) in out.iter().enumerate() {
                    last[s] = *o.last().unwrap();
                    positions[s] = group[s].1.len() + o.len() - 1;
                }
                let mut picks: Vec<_> = each
                    .iter_mut()
                    .zip(&live)
                    .map(|(d, live)| live.then_some((&sampler, d)))
                    .collect();
                let t = Instant::now();
                let kept = if rows > 0 {
                    g.round(rows, &last, &positions, &mut picks).unwrap()
                } else {
                    let logits = g.step_logits(&last, &positions).unwrap();
                    let ends = logits.iter().map(|l| first_two(l));
                    ends.enumerate()
                        .map(|(s, [best, second])| {
                            if live[s] {
                                behind[s].push((second.0, best.1 - second.1));
                            }
                            vec![best.0]
                        })
                        .collect()
                };
                times.push(t.elapsed().as_secs_f64() * 1e3);
                for (s, o) in out.iter_mut().enumerate().filter(|(s, _)| live[*s]) {
                    o.extend(&kept[s]);
                    rounds[s] += 1;
                }
            }
            for (s, (((name, prompt, want), got), rounds)) in
                group.iter().zip(&out).zip(rounds).enumerate()
            {
                let same = got.iter().zip(want).take_while(|(a, b)| a == b).count();
                println!(
                    "ROUNDS {name}: {:.2} tokens a round of {rows} ({} in {rounds}), \
                     {same} of {} as written a token at a time",
                    (got.len() - 1) as f64 / rounds as f64,
                    got.len() - 1,
                    want.len()
                );
                if let (Some(g), Some(w)) = (got.get(same), want.get(same)) {
                    println!(
                        "PARTS {name} at {same}: {g} for {w}, whose runner-up and its distance \
                         are {}; here {:?}",
                        seconds[s][same],
                        behind[s].get(same)
                    );
                }
                fresh.push(json!({
                    "name": name, "prompt": prompt, "continuation": got, "sampled": false,
                    "seconds": behind[s],
                }));
                written += got.len() - 1;
                passes += rounds;
            }
        }
        if let (0, Ok(path)) = (rows, std::env::var("TT_TRANSCRIPTS_OUT")) {
            std::fs::write(path, Value::from(fresh).to_string()).unwrap();
        }
        let kept = written as f64 / passes as f64;
        println!("ROUNDS all: {kept:.2} tokens a round of {rows}");
        let key = format!("glimmer on two cards, {slots} slots, round of {rows} tokens a slot");
        report(&key, "ms", "host", Stats::of(times));
    });
}
