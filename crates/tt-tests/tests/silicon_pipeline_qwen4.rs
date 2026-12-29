//! Qwen4-35B-A3B as a layer pipeline over the two cards (`tt_models::pipeline::TracedPipeline`,
//! `docs/guide/multi-card.md`): each card holds its own layers whole, a prompt's chunks overlap on
//! the two, and a decode step is the two stages in turn.
//!
//! The first four layers, two a card, give the logits one card holding all four gives, bit for bit:
//! the same products over the same values, the streams copied between the cards unchanged. The test
//! first prints what each slot took ([`SlotTime`]): the two replays, how much they overlapped, how
//! long the shorter one's card waited for the other's, and the hop, both cards idle.
//!
//! The whole model, over a real text ([`text`]):
//! - **Its overlapped chunks are the same chunks one at a time, bit for bit:** 2,048 and 8,192 tokens
//!   in chunks of 256 rows, the last logits and those of 32 teacher-forced steps after, which read the
//!   state every chunk left. Two chunks' second stages exchanged, so that each takes the other's
//!   streams, give other bits.
//! - **It is as good a model as the tensor-parallel one:** 2,048 positions after 2,048 tokens,
//!   teacher-forced, the two paths' negative log-likelihood of the text's own next token.
//!   Those positions are decode steps, so they judge the prefill by the state it leaves.

mod ladder_support;

use burn_tt::TtBackend;
use tt_models::generate::{Generation, Shapes, TracedGenerator};
use tt_models::pipeline::{Schedule, SlotTime, TracedPipeline};
use tt_models::qwen4::model::{Qwen4, BLOCKS_FROM};
use tt_models::qwen4::{QWEN4_35B_A3B, QWEN4_35B_A3B_FILES, QWEN4_35B_A3B_MODEL};
use tt_tests::burn_device::{with_device, with_mesh_pair, Config};

const LAYERS: usize = 4;
const STEPS: usize = 6;

/// Prompts of three chunks (16, 16, 8), of one padded chunk, then of three again, through one
/// generator: a prompt from position 0 forgets the last one's state on both cards.
fn prompts() -> [Vec<i32>; 3] {
    let vocab = QWEN4_35B_A3B.mixer.vocab;
    [40, 5, 37].map(|n| ladder_support::prompt(n, vocab))
}

fn shapes() -> Shapes {
    Shapes::new(64, &[8, 16]).with_prefixes(&[])
}

fn config() -> Config {
    Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    }
}

fn print_slots(what: &str, slots: &[SlotTime]) {
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    for (i, s) in slots.iter().enumerate() {
        let [a, b] = [0, 1].map(|c| s.replay[c].map_or(0.0, ms));
        eprintln!(
            "{what}, slot {i}: card 0 {a:.2} ms, card 1 {b:.2} ms, slot {:.2} ms, overlap at least \
             {:.2} ms, difference {:.2} ms, hop {:.2} ms",
            ms(s.wall),
            ms(s.overlap()),
            ms(s.difference()),
            ms(s.hop)
        );
    }
}

/// The first `layers` layers as two stages, half on each card.
fn stages(layers: usize, d: [burn_tt::TtDevice; 2]) -> [Qwen4<TtBackend>; 2] {
    let model = QWEN4_35B_A3B.with_layers(layers);
    let half = layers / 2;
    [(0..half, d[0]), (half..layers, d[1])].map(|(span, d)| {
        burn_tt::set_capture_reuse(d, true).unwrap();
        let stage = Qwen4::<TtBackend>::stage_for_inference(
            &model,
            span,
            QWEN4_35B_A3B_MODEL,
            &QWEN4_35B_A3B_FILES,
            burn_tt::Numerics::Performance,
            burn_tt::Zeros::Last,
            &d,
        );
        stage.unwrap().0
    })
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter silicon_pipeline_qwen4"
)]
fn four_layers_in_two_stages_are_one_cards_bit_for_bit() {
    // Each run is in its own child process (`fork_scope`): the first's bits go through a file.
    let saved = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("pipeline_qwen4_{}.bin", std::process::id()));
    with_mesh_pair(config(), |d| {
        let stages = stages(LAYERS, d);
        let g =
            TracedPipeline::<_, TtBackend>::new([&stages[0], &stages[1]], &shapes(), d).unwrap();
        let mut got = Vec::new();
        for (i, p) in prompts().iter().enumerate() {
            let run = g.generate(p, STEPS).unwrap();
            if i == 0 {
                print_slots("the last step", &g.slot_times());
                g.prefill(p).unwrap();
                print_slots("a prompt of 40 tokens", &g.slot_times());
            }
            eprintln!("two stages, prompt {}: tokens {:?}", p.len(), run.tokens);
            got.extend(bits(&run));
        }
        let bytes: Vec<u8> = got.iter().flat_map(|w: &u32| w.to_le_bytes()).collect();
        std::fs::write(&saved, bytes).unwrap();
    });
    let got: Vec<u32> = std::fs::read(&saved)
        .unwrap()
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let _ = std::fs::remove_file(&saved);
    with_device(config(), |d| {
        burn_tt::set_capture_reuse(d, true).unwrap();
        let (model, _) = Qwen4::<TtBackend>::qwen4_35b_a3b_for_inference(
            LAYERS,
            burn_tt::Numerics::Performance,
            false,
            &d,
        )
        .unwrap();
        let g = TracedGenerator::<_, TtBackend>::new(&model, &shapes(), &d).unwrap();
        let mut want = Vec::new();
        for p in &prompts() {
            let run = g.generate(p, STEPS).unwrap();
            eprintln!("one card, prompt {}: tokens {:?}", p.len(), run.tokens);
            want.extend(bits(&run));
        }
        assert!(want.len() == got.len() && want.iter().any(|&b| b != 0));
        let off = want.iter().zip(&got).filter(|(a, b)| a != b).count();
        assert_eq!(
            off,
            0,
            "of {} logits, two stages against one card",
            want.len()
        );
    });
}

/// `new` tokens after each prompt by rounds of guesses, greedy and sampled, each exactly the choice from
/// the logits of the same rounds with the tokens given and others in the refused places. How near those
/// logits are to the base model's is `silicon_tp_qwen4`'s
/// `the_whole_models_rounds_agree_with_transformers`; how often one-row steps choose the same is
/// reported. On the whole model, whose guesses are good, a round chooses more than one token. Caches of
/// `blocks_from` positions or more are laid by block, as a long context's are.
fn rounds_choose_as_when_given(
    layers: usize,
    shapes: &Shapes,
    prompts: &[Vec<i32>],
    new: usize,
    blocks_from: usize,
) {
    use tt_models::generate::{choose_on_host, Draws, Sampler};
    with_mesh_pair(config(), |d| {
        let mut stages = stages(layers, d);
        for stage in &mut stages {
            stage.set_blocks_from(blocks_from);
        }
        let (weights, files) = (QWEN4_35B_A3B_MODEL, &QWEN4_35B_A3B_FILES);
        let cfg = QWEN4_35B_A3B.with_layers(layers);
        tt_models::qwen4::mtp::Mtp::guess_for(&mut stages, &cfg, weights, files, &d[1]).unwrap();
        let g = TracedPipeline::<_, TtBackend>::new([&stages[0], &stages[1]], shapes, d).unwrap();
        for (d, card) in d.iter().zip(0..) {
            let (channel, all) = burn_tt::gddr_free_bytes(*d).unwrap();
            eprintln!("card {card}: {channel} bytes free on the fullest channel, {all} on all");
        }
        // The tokens after `p`, and each round's first position with how many of them it chose.
        let by_rounds = |p: &[i32], sampler: &Sampler| {
            let mut draws = Draws::new(11);
            let mut out = vec![g.prefill_token_with(p, sampler, &mut draws).unwrap()];
            let mut rounds = Vec::new();
            for i in 0..new - 1 {
                let (fed, at, before) = (out[i], p.len() + i, g.rounds());
                out.push(g.decode_token_with(fed, at, sampler, &mut draws).unwrap());
                if g.rounds().rounds > before.rounds {
                    let chosen = (g.rounds().tokens - before.tokens) as usize;
                    rounds.push((at, chosen.min(new - 1 - i)));
                }
            }
            (out, rounds)
        };
        // The same rounds with the tokens given, others in the refused places: the choices are these
        // logits', bit for bit, so neither a guess nor what a round before refused is in them.
        let given = |p: &[i32], got: &[i32], rounds: &[(usize, usize)], sampler: &Sampler| {
            let mut draws = Draws::new(11);
            let mut choose = |logits: &[f32]| match sampler {
                Sampler::Greedy => ladder_support::argmax(logits) as i32,
                _ => choose_on_host(&[logits], sampler, draws.uniform()) as i32,
            };
            let (all, vocab) = ([p, got].concat(), cfg.mixer.vocab as i32);
            let mut want = vec![choose(&g.prefill(p).unwrap())];
            for &(at, kept) in rounds {
                let other = |i: usize| (all[at] + 1234 + i as i32) % vocab;
                let tokens: Vec<i32> = (0..g.guesses() + 1)
                    .map(|i| if i < kept { all[at + i] } else { other(i) })
                    .collect();
                let rows = g.round_logits(&tokens, at).unwrap();
                want.extend(rows[..kept].iter().map(|r| choose(r)));
            }
            want
        };
        let (mut same, mut all) = (0, 0);
        for p in prompts {
            let (got, rounds) = by_rounds(p, &Sampler::Greedy);
            assert_eq!(given(p, &got, &rounds, &Sampler::Greedy), got, "greedy");
            let chosen: usize = rounds.iter().map(|r| r.1).sum();
            assert_eq!(chosen, new - 1, "every token past the first a round's");
            if layers == QWEN4_35B_A3B.mixer.layers {
                assert!(chosen > rounds.len(), "no guess was right");
            }
            // How often a step of one row chooses the same: rounding, reported and not held.
            let mut steps = vec![g.prefill(p).unwrap()];
            for (i, &token) in got[..got.len() - 1].iter().enumerate() {
                steps.push(g.decode(token, p.len() + i).unwrap());
            }
            for (i, (logits, &token)) in steps.iter().zip(&got).enumerate() {
                let top = ladder_support::argmax(logits);
                all += 1;
                same += usize::from(top == token as usize);
                if top != token as usize {
                    println!(
                        "MEASURE prompt {}, token {i}: rounds chose {token}, steps {top}, {} apart",
                        p.len(),
                        logits[top] - logits[token as usize]
                    );
                }
            }
            let drawn = Sampler::Sample {
                temperature: 0.8,
                top_k: Some(20),
                top_p: Some(0.95),
                seed: 11,
            };
            let (sampled, of) = by_rounds(p, &drawn);
            assert_eq!(given(p, &sampled, &of, &drawn), sampled, "sampled");
            println!(
                "MEASURE {layers} layers, a prompt of {}: {chosen} tokens in {} rounds, sampled in {}; \
                 {got:?}",
                p.len(),
                rounds.len(),
                of.len()
            );
        }
        println!("MEASURE {layers} layers: {same} of {all} tokens are the steps' own choice");
    });
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter silicon_pipeline_qwen4"
)]
fn four_layers_rounds_choose_as_when_given() {
    rounds_choose_as_when_given(LAYERS, &shapes(), &prompts(), 16, BLOCKS_FROM);
}

/// The whole model, whose guesses are good: chats of the prompt set, then a real text of 2,600 tokens,
/// past the range in which every query reads every key.
#[test]
#[ignore = "pretrained weights; silicon (cards 0 and 1): cargo xtask silicon --release --device 0 \
            --include-ignored --filter silicon_pipeline_qwen4::the_whole_models_rounds"]
fn the_whole_models_rounds_choose_as_when_given() {
    use tt_models::prompt_sets::qwen4_35b_a3b::CASES;
    let mut prompts: Vec<Vec<i32>> = CASES.iter().take(4).map(|c| c.prompt.to_vec()).collect();
    prompts.push(text()[..2600].to_vec());
    let shapes = Shapes::new(4096, &[64, 256])
        .with_prefixes(&[])
        .with_steps(&[]);
    let layers = QWEN4_35B_A3B.mixer.layers;
    rounds_choose_as_when_given(layers, &shapes, &prompts, 64, BLOCKS_FROM);
}

/// A text past the range in which every query reads every key, over caches laid by block: a round's
/// rows are written and read a row at a time (`ChosenKeys::attend_by_row`).
fn rounds_over_blocks(layers: usize, new: usize) {
    let shapes = Shapes::new(4096, &[64, 256])
        .with_prefixes(&[])
        .with_steps(&[]);
    // The second ends 3 positions into a block of 4: its first round completes one and begins another.
    let prompts = [text()[..2600].to_vec(), text()[..2219].to_vec()];
    rounds_choose_as_when_given(layers, &shapes, &prompts, new, 0);
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter silicon_pipeline_qwen4"
)]
fn four_layers_rounds_over_blocks_choose_as_when_given() {
    rounds_over_blocks(LAYERS, 16);
}

#[test]
#[ignore = "pretrained weights; silicon (cards 0 and 1): cargo xtask silicon --release --device 0 \
            --include-ignored --filter silicon_pipeline_qwen4::the_whole_models_rounds_over_blocks"]
fn the_whole_models_rounds_over_blocks_choose_as_when_given() {
    rounds_over_blocks(QWEN4_35B_A3B.mixer.layers, 64);
}

/// The medians of `slots`' times by what ran in them: which cards, and for the second alone whether it
/// followed the first alone (a pass's second stage) or not (its guesses).
fn print_kinds(slots: &[SlotTime]) {
    let mut kinds: std::collections::BTreeMap<_, Vec<[f64; 9]>> = Default::default();
    let mut before = [false; 2];
    for s in slots {
        let ran = [0, 1].map(|c| s.replay[c].is_some());
        let kind = match ran {
            [true, true] => "both cards",
            [true, false] => "the first stage alone",
            _ if before == [true, false] => "the second stage alone",
            _ => "guesses",
        };
        before = ran;
        let [a, b] = [0, 1].map(|c| s.replay[c].unwrap_or_default());
        let of = [
            s.host, s.write[0], a, s.read[0], s.write[1], b, s.read[1], s.wall, s.hop,
        ];
        let of = of.map(|t| t.as_secs_f64() * 1e3);
        kinds.entry(kind).or_default().push(of);
    }
    for (kind, of) in kinds {
        let mid = [0, 1, 2, 3, 4, 5, 6, 7, 8].map(|i| {
            let mut v: Vec<f64> = of.iter().map(|t| t[i]).collect();
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        });
        let [host, w0, r0, o0, w1, r1, o1, wall, hop] = mid;
        println!(
            "MEASURE   {kind}, {}: host {host:.2}, card 0 {w0:.2} + {r0:.2} + {o0:.2}, card 1 \
             {w1:.2} + {r1:.2} + {o1:.2} (write, replay, read), wall {wall:.2}, hop {hop:.2} ms",
            of.len()
        );
    }
}

/// `prompts` two at a time in the two slots of a pipeline that guesses, against each with the pipeline to
/// itself: the same tokens, greedy and sampled. Said beside it: what a token takes either way, and the
/// program bytes put back in going from one conversation to the other.
fn slots_decode_as_each_alone(layers: usize, shapes: &Shapes, prompts: &[Vec<i32>], new: usize) {
    use tt_models::generate::{Draws, Sampler};
    with_mesh_pair(config(), |d| {
        let mut stages = stages(layers, d);
        let (weights, files) = (QWEN4_35B_A3B_MODEL, &QWEN4_35B_A3B_FILES);
        let cfg = QWEN4_35B_A3B.with_layers(layers);
        tt_models::qwen4::mtp::Mtp::guess_for(&mut stages, &cfg, weights, files, &d[1]).unwrap();
        let drawn = Sampler::Sample {
            temperature: 0.8,
            top_k: Some(20),
            top_p: Some(0.95),
            seed: 11,
        };
        let samplers = [&Sampler::Greedy, &drawn];
        let t0 = std::time::Instant::now();
        let g = TracedPipeline::<_, TtBackend>::with_slots([&stages[0], &stages[1]], shapes, d, 2);
        let g = g.unwrap();
        println!(
            "MEASURE two slots built in {:.0} s",
            t0.elapsed().as_secs_f64()
        );
        print!("{}", g.fit_report().unwrap());
        for (d, card) in d.iter().zip(0..) {
            let (channel, all) = burn_tt::gddr_free_bytes(*d).unwrap();
            println!(
                "MEASURE card {card}: {channel} bytes free on the fullest channel, {all} on all"
            );
        }
        let put_back = || {
            let of = d.map(|d| burn_tt::probe_restored_bytes(d).unwrap());
            of.iter().map(|(host, movers)| host + movers).sum::<u64>()
        };
        // The conversations `of` (a prompt and a sampler each) in a slot each until every one has `new`
        // tokens, those with more to say alone at the end; the milliseconds of the calls while all were
        // decoding, the tokens those gave, and the program bytes put back in them.
        let run = |of: &[(usize, usize)]| {
            let mut held: Vec<(Vec<i32>, Draws)> = Vec::new();
            for (slot, &(p, _)) in of.iter().enumerate() {
                let first = (&Sampler::Greedy, &mut Draws::new(0));
                let first = g.prefill_slot(slot, &prompts[p], 0, Some(first));
                let first = first.unwrap().unwrap();
                held.push((vec![first], Draws::new(7 + p as u64)));
            }
            let begun = g.slot_times().len();
            let (mut ms, mut tokens, mut bytes, mut calls) = (0.0, 0, 0, 0);
            while held.iter().any(|(out, _)| out.len() < new) {
                let all = held.iter().all(|(out, _)| out.len() < new);
                let mut fed = [None; 2];
                let mut picks = [None, None];
                for (s, ((out, draws), &(p, by))) in held.iter_mut().zip(of).enumerate() {
                    if out.len() < new {
                        fed[s] = Some((out[out.len() - 1], prompts[p].len() + out.len() - 1));
                        picks[s] = Some((samplers[by], draws));
                    }
                }
                let before = put_back();
                let t0 = std::time::Instant::now();
                let next = g.step_slots(&fed, &mut picks).unwrap();
                let took = t0.elapsed().as_secs_f64() * 1e3;
                // The first calls fill the pipeline and put back what the prompt's chunks took.
                if all && calls >= 4 {
                    (ms, bytes) = (ms + took, bytes + put_back() - before);
                    tokens += next.iter().map(Vec::len).sum::<usize>();
                }
                calls += 1;
                for ((out, _), next) in held.iter_mut().zip(next) {
                    out.extend(next);
                }
            }
            print_kinds(&g.slot_times()[begun..]);
            held.iter_mut().for_each(|(out, _)| out.truncate(new));
            let out: Vec<Vec<i32>> = held.into_iter().map(|h| h.0).collect();
            let each = ms / (tokens as f64 / of.len() as f64);
            println!(
                "MEASURE {layers} layers, {of:?}: {each:.2} ms a token each, {tokens} tokens in \
                 {ms:.0} ms, {bytes} program bytes put back"
            );
            out
        };
        let mut wrong = 0;
        for by in 0..samplers.len() {
            let alone: Vec<_> = (0..prompts.len())
                .map(|p| run(&[(p, by)]).remove(0))
                .collect();
            for (a, b) in alone.iter().zip(alone.iter().skip(1)) {
                assert_ne!(a, b, "two prompts' replies would not tell the slots apart");
            }
            for p in 0..prompts.len() {
                let q = (p + 1) % prompts.len();
                let both = run(&[(p, by), (q, by)]);
                for (got, of) in both.iter().zip([p, q]) {
                    if *got != alone[of] {
                        wrong += 1;
                        println!("prompt {of} beside another: {got:?}, alone {:?}", alone[of]);
                    }
                }
            }
        }
        assert_eq!(wrong, 0, "replies that company changed");
    });
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon (cards 0 and 1): cargo xtask silicon --release --device 0 \
              --filter silicon_pipeline_qwen4::four_layers_in_two_slots"
)]
fn four_layers_in_two_slots_decode_as_each_alone() {
    let shapes = Shapes::new(128, &[32]).with_prefixes(&[]).with_steps(&[]);
    let vocab = QWEN4_35B_A3B.mixer.vocab;
    let prompts = [40, 5, 37].map(|n| ladder_support::prompt(n, vocab));
    slots_decode_as_each_alone(LAYERS, &shapes, &prompts, 16);
}

#[test]
#[ignore = "pretrained weights; silicon (cards 0 and 1): cargo xtask silicon --release --device 0 \
            --include-ignored --filter silicon_pipeline_qwen4::the_whole_model_in_two_slots"]
fn the_whole_model_in_two_slots_decodes_as_each_alone() {
    let shapes = Shapes::new(4096, &[1024])
        .with_prefixes(&[])
        .with_steps(&[]);
    let text = text();
    let prompts = [
        text[..2600].to_vec(),
        text[3000..3700].to_vec(),
        text[5000..5300].to_vec(),
    ];
    slots_decode_as_each_alone(QWEN4_35B_A3B.mixer.layers, &shapes, &prompts, 64);
}

fn bits(g: &Generation) -> Vec<u32> {
    g.logits.iter().flatten().map(|v| v.to_bits()).collect()
}

/// A real text's tokens, `golden/qwen4_text_tokens.txt` (its first line says of what).
fn text() -> Vec<i32> {
    let lines = include_str!("golden/qwen4_text_tokens.txt").lines().skip(1);
    let ids = lines.flat_map(|l| l.split(' ')).map(|t| t.parse().unwrap());
    ids.collect()
}

const CHUNK: usize = 256;
/// Teacher-forced steps after each prompt of the overlap's comparison.
const FORCED: usize = 32;
/// The quality comparison: positions scored, after as many tokens as `SCORED_AFTER`.
const SCORED: usize = 2048;
const SCORED_AFTER: usize = 2048;

/// The verdict's line, set before the first run: the pipeline's mean negative log-likelihood less the
/// tensor-parallel model's, `d`, over the same positions. `d + 2 SE` at most this passes, `d - 2 SE`
/// above it fails, anything else is open; SE from the means of blocks of `SCORE_BLOCK` neighbours.
/// Top-1 against the text: at most 2 positions in 128 behind.
const LINE_NATS: f64 = 0.01;
const SCORE_BLOCK: usize = 64;

fn long_shapes() -> Shapes {
    Shapes::new(8448, &[CHUNK])
        .with_prefixes(&[])
        .with_steps(&[])
}

/// Each scored position's negative log-likelihood of the text's next token, in nats, and whether
/// that token is the greedy one.
fn scores(
    after: usize,
    prefill: impl Fn(&[i32]) -> Vec<f32>,
    decode: impl Fn(i32, usize) -> Vec<f32>,
) -> Vec<(f64, bool)> {
    let text = text();
    let mut logits = prefill(&text[..after]);
    let mut out = Vec::with_capacity(SCORED);
    for (at, &fed) in text.iter().enumerate().skip(after).take(SCORED) {
        let next = fed as usize;
        let top = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
        assert!(top.is_finite(), "position {at}'s logits");
        let sum: f64 = logits.iter().map(|&v| (v as f64 - top).exp()).sum();
        let nll = sum.ln() + top - logits[next] as f64;
        out.push((nll, ladder_support::argmax(&logits) == next));
        logits = decode(fed, at);
    }
    out
}

/// Where the overlap's run leaves the pipeline's scores for the tensor-parallel model's.
fn scores_file() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("pipeline_qwen4_scores.txt")
}

#[test]
#[ignore = "pretrained weights; silicon (cards 0 and 1): cargo xtask silicon --release --device 0 \
            --include-ignored --filter silicon_pipeline_qwen4::the_whole_models_overlapped_chunks"]
fn the_whole_models_overlapped_chunks_are_the_chunks_one_at_a_time_bit_for_bit() {
    let _ = std::fs::remove_file(scores_file());
    with_mesh_pair(config(), |d| {
        let stages = stages(QWEN4_35B_A3B.mixer.layers, d);
        let shapes = long_shapes();
        let g = TracedPipeline::<_, TtBackend>::new([&stages[0], &stages[1]], &shapes, d).unwrap();
        let text = text();
        // The logits after `n` tokens and after each forced step, and the slots both cards worked in.
        let run = |n: usize, plan: Option<Schedule>| {
            let prompt = &text[..n];
            let mut logits = match plan {
                None => g.prefill(prompt).unwrap(),
                Some(plan) => g.probe_prefill_on(prompt, plan).unwrap(),
            };
            let both = |s: &&SlotTime| s.replay.iter().all(Option::is_some);
            let overlapped = g.slot_times().iter().filter(both).count();
            let rows = logits.len();
            for (at, &fed) in text.iter().enumerate().skip(n).take(FORCED) {
                logits.extend(g.decode(fed, at).unwrap());
            }
            assert!(logits.iter().any(|&v| v != 0.0));
            let bits: Vec<u32> = logits.iter().map(|v| v.to_bits()).collect();
            (bits, rows, overlapped)
        };
        let off = |a: &[u32], b: &[u32]| {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b).filter(|(a, b)| a != b).count()
        };
        for n in [2048, 8192] {
            let chunks = n / CHUNK;
            let (got, rows, overlapped) = run(n, None);
            assert_eq!(overlapped, chunks - 1, "slots both cards worked in");
            let in_turn = Schedule::one_at_a_time(&[0, 1], chunks);
            assert_eq!(in_turn.check(chunks), Ok(()));
            let (want, _, overlapped) = run(n, Some(in_turn));
            assert_eq!(overlapped, 0, "chunks one at a time overlap");
            let differ = off(&got, &want);
            println!(
                "MEASURE overlap, {n} tokens in {chunks} chunks and {FORCED} forced steps: {differ} of {} \
                 logits differ from the chunks' one at a time",
                got.len()
            );
            assert_eq!(differ, 0, "{n} tokens: the overlap changes the result");
            if n == 2048 {
                assert_eq!(off(&run(n, None).0, &got), 0, "a second run's bits");
                // The control: chunks 3 and 4 exchange their second stages, each over the other's
                // streams.
                let mut wrong = Schedule::new(&[0, 1], chunks);
                let (a, b) = (wrong.slots[4][1], wrong.slots[5][1]);
                (wrong.slots[4][1], wrong.slots[5][1]) = (b, a);
                assert!(wrong.check(chunks).is_err());
                let bad = run(n, Some(wrong)).0;
                let (after, steps) = (
                    off(&bad[..rows], &got[..rows]),
                    off(&bad[rows..], &got[rows..]),
                );
                println!(
                    "MEASURE the control, two chunks exchanged: {after} of {rows} logits after the \
                     prompt and {steps} of {} of the steps differ",
                    got.len() - rows
                );
                assert!(after > 0, "two chunks' streams exchanged change nothing");
            }
        }
        let scored = scores(
            SCORED_AFTER,
            |p| g.prefill(p).unwrap(),
            |token, at| g.decode(token, at).unwrap(),
        );
        let lines: Vec<String> = scored.iter().map(|(n, t)| format!("{n} {t}")).collect();
        std::fs::write(scores_file(), lines.join("\n")).unwrap();
        println!("MEASURE the pipeline's scores: {}", summary(&scored));
    });
}

fn summary(s: &[(f64, bool)]) -> String {
    let mean = s.iter().map(|s| s.0).sum::<f64>() / s.len() as f64;
    let top1 = s.iter().filter(|s| s.1).count();
    let n = s.len();
    format!("{n} positions, mean negative log-likelihood {mean:.5} nats, top-1 {top1}")
}

/// Hold `new`'s scores to `old`'s of the same positions: at most [`LINE_NATS`] worse a position, two
/// standard errors included.
fn within_the_line(what: &str, new: &[(f64, bool)], old: &[(f64, bool)]) {
    assert_eq!((new.len(), old.len()), (SCORED, SCORED));
    let more: Vec<f64> = new.iter().zip(old).map(|(a, b)| a.0 - b.0).collect();
    let error = |x: &[f64]| {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let spread = x.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (mean, (spread / n).sqrt())
    };
    // Neighbouring positions are not independent: the error the verdict takes is the blocks'.
    let blocks: Vec<f64> = more.chunks(SCORE_BLOCK).map(|b| error(b).0).collect();
    let ((mean, plain), (_, se)) = (error(&more), error(&blocks));
    let lost = new.iter().zip(old).filter(|(a, b)| !a.1 && b.1);
    let won = new.iter().zip(old).filter(|(a, b)| a.1 && !b.1);
    let (lost, won) = (lost.count(), won.count());
    let verdict = if mean + 2.0 * se <= LINE_NATS {
        "PASS"
    } else if mean - 2.0 * se > LINE_NATS {
        "FAIL"
    } else {
        "OPEN"
    };
    println!(
        "MEASURE {what}: {mean:+.5} nats a position, standard error \
         {se:.5} over {} blocks of {SCORE_BLOCK} ({plain:.5} were every position its own): \
         {verdict} at {LINE_NATS} nats; top-1 lost at {lost} positions, won at {won}",
        blocks.len()
    );
    assert!(lost <= won + SCORED / 64, "top-1: {lost} lost, {won} won");
    assert_eq!(
        verdict, "PASS",
        "OPEN asks for more positions, not for another try"
    );
}

/// A prompt read by its chosen blocks (`burn_tt::attention_chosen`: what a cache of
/// `qwen4::BLOCKS_FROM` positions or more does) leaves the model predicting a text as well as the
/// same prompt read under a mask of the whole cache: 6,144 tokens in chunks of 1,024, then the
/// scored positions, a step each. Both ways over the same weights and the same length of cache.
#[test]
#[ignore = "pretrained weights; silicon (cards 0 and 1): cargo xtask silicon --release --device 0 \
            --include-ignored --filter silicon_pipeline_qwen4::a_prompt_read_by_chosen_blocks"]
fn a_prompt_read_by_chosen_blocks_predicts_a_text_as_one_read_under_a_mask_does() {
    const PROMPT: usize = 6144;
    let shapes = Shapes::new(PROMPT + SCORED, &[1024]).with_prefixes(&[]);
    with_mesh_pair(config(), |d| {
        let mut models = stages(QWEN4_35B_A3B.mixer.layers, d);
        let [blocks, mask] = [("by block", 0), ("under a mask", usize::MAX)].map(|(way, from)| {
            for model in &mut models {
                model.set_blocks_from(from);
            }
            let g = TracedPipeline::<_, TtBackend>::new([&models[0], &models[1]], &shapes, d);
            let g = g.unwrap();
            let t0 = std::time::Instant::now();
            g.prefill(&text()[..PROMPT]).unwrap();
            let prompt = t0.elapsed().as_secs_f64();
            let scored = scores(
                PROMPT,
                |p| g.prefill(p).unwrap(),
                |token, at| g.decode(token, at).unwrap(),
            );
            println!(
                "MEASURE read {way}: {}; the prompt in {prompt:.2} s",
                summary(&scored)
            );
            scored
        });
        assert_ne!(blocks, mask, "the two ways are one");
        within_the_line("by block less under a mask", &blocks, &mask);
    });
}

/// Run after the overlap's gate, in the same build: it left the pipeline's scores.
#[test]
#[ignore = "pretrained weights; silicon (cards 0 and 1): cargo xtask silicon --release --device 0 \
            --include-ignored --filter silicon_pipeline_qwen4::the_pipeline_scores_a_text"]
fn the_pipeline_scores_a_text_as_the_tensor_parallel_model_does() {
    let saved = std::fs::read_to_string(scores_file())
        .expect("the pipeline's scores: run the overlapped chunks' gate first");
    let pipeline: Vec<(f64, bool)> = saved
        .lines()
        .map(|l| l.split_once(' ').unwrap())
        .map(|(n, t)| (n.parse().unwrap(), t.parse().unwrap()))
        .collect();
    assert_eq!(pipeline.len(), SCORED);
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let d = burn_tt::TtDevice::new(0);
        let cards = burn_tt::Topology::TensorParallel { cards: [0, 1] };
        let config = burn_tt::TtConfig::default().topology(cards);
        let _guard = burn_tt::attach_with(d, config).unwrap();
        let (model, _) = Qwen4::<TtBackend>::qwen4_35b_a3b_for_inference(
            QWEN4_35B_A3B.mixer.layers,
            burn_tt::Numerics::Performance,
            true,
            &d,
        )
        .unwrap();
        burn_tt::set_capture_reuse(d, true).unwrap();
        let g = TracedGenerator::<_, TtBackend>::new(&model, &long_shapes(), &d).unwrap();
        let split = scores(
            SCORED_AFTER,
            |p| g.prefill(p).unwrap(),
            |token, at| g.decode(token, at).unwrap(),
        );
        println!("MEASURE the pipeline's scores: {}", summary(&pipeline));
        println!("MEASURE the tensor-parallel model's: {}", summary(&split));
        within_the_line("pipeline less tensor-parallel", &pipeline, &split);
    }) {
        panic!("{e}");
    }
}
