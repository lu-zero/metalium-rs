//! `tt-serve` on silicon (`crates/tt-serve/README.md`): OpenAI's chat API served by the model's
//! traced generator on the card, end to end.
//!
//! The claims:
//! * **a served greedy reply is the generator's own** (`TracedGenerator::generate_tokens`, which the
//!   model gates hold to HuggingFace): each prompt set message sent as a streamed
//!   `/v1/chat/completions` request comes back as the text, by field, and the token count of the
//!   generator's greedy tokens after HuggingFace's prompt ids, up to the end id;
//! * a conversation's second turn, read on from the last chunk boundary of its first, gets the reply
//!   the whole prompt read from 0 gets;
//! * a sampled reply with a `seed` is the same reply twice;
//! * on two cards (tensor parallelism), the sampled choices are the one-card oracle's
//!   (`burn_tt::tp::set_row_parallel_halves`) for the same draws, bit for bit;
//! * the sampled choices captured after each trace (`TracedGenerator`'s sampler traces) are the
//!   same tokens run eagerly, on one card, on two, on Inkling 2 Mini over two, and on Qwen4-35B-A3B as a
//!   layer pipeline over two;
//! * Muse Glimmer 1.5 serves several requests at once over two cards: a greedy reply beside three
//!   others is the reply its prompt gets alone, a fact in the middle of a long prompt is found, a
//!   seeded sampled reply is the same twice and another seed's is not;
//! * a token chosen again after any fed token, from the logits its pass left on the card, is the one chosen
//!   there first, and with that one refused is another; so Qwen4 makes the calls it is asked for;
//! * Qwen4's one most likely token, sampled (`top_k` 1), is its greedy one, and other noise gives other
//!   tokens.
//!
//! How each agrees with HuggingFace's own continuation is printed (`MEASURE`), not asserted: a
//! free-running greedy reply under the performance contract may part from it.
//!
//! Model workloads never run on the simulator (`docs/learnings/test-tiers.md`). The server's
//! text and HTTP layers are checked without a card in `crates/tt-serve/tests`.

use std::sync::{mpsc, Arc};

use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use serde_json::{json, Map, Value};
use tower::ServiceExt;
use tt_models::generate::{Draws, Sampler};
use tt_models::pipeline::Prompted;
use tt_models::prompt_sets::{inkling_2_mini, muse_glimmer_1_5, qwen4_35b_a3b, smollm2_1_7b, Case};
use tt_models::quant::Format;
use tt_serve::api::{router, AppState};
use tt_serve::engine::{self, Decoder, Event, Job};
use tt_serve::models::{with_decoder, with_slots, EngineConfig, Model};
use tt_serve::slots::{self, Pick, SlotDecoder};
use tt_serve::stop::{Phase, Stop};
use tt_serve::text::{Delta, Text};
use tt_serve::watch::Watch;

const STEPS: usize = 32;

/// The card the runner chose (`--device`).
fn one_card() -> burn_tt::LayoutSpec {
    let card =
        std::env::var("TT_SILICON_DEVICE").map_or(0, |d| d.parse().expect("a card's number"));
    burn_tt::LayoutSpec::single(card)
}

fn two_cards() -> burn_tt::LayoutSpec {
    burn_tt::LayoutSpec::parse("tp:0,1").unwrap()
}

fn config(
    model: Model,
    layout: burn_tt::LayoutSpec,
    max_len: usize,
    chunks: &[usize],
) -> EngineConfig {
    // What the server's own code warns of is in the gate's log.
    tt_serve::log::start(Default::default());
    EngineConfig {
        model,
        layout,
        max_len,
        chunks: Some(chunks.to_vec()),
        experts: Format::Bfp8,
        quantized: None,
        slots: 1,
        policy: Default::default(),
        keep: None,
        keep_host: None,
        guess: model.blocks().first().copied(),
    }
}

fn text(model: Model) -> Text {
    Text::open(&model.dir(), model.family()).unwrap_or_else(|e| {
        panic!(
            "{e}: cargo xtask fetch-weights --model {} first",
            model.name()
        )
    })
}

/// A served reply: its text by field, finish reason and token count.
#[derive(Debug, PartialEq)]
struct Served {
    reply: Delta,
    finish: String,
    tokens: u64,
}

/// `body` (`/v1/chat/completions`, `"stream": true`) sent to `app`, the stream read to its end.
async fn chat(app: &axum::Router, body: Value) -> Served {
    let r = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(r.status().is_success(), "{}", r.status());
    let bytes = r.into_body().collect().await.unwrap().to_bytes();
    let s = String::from_utf8(bytes.to_vec()).unwrap();
    let mut served = Served {
        reply: Delta::default(),
        finish: String::new(),
        tokens: 0,
    };
    for data in s.lines().filter_map(|l| l.strip_prefix("data: ")) {
        if data == "[DONE]" {
            break;
        }
        let v: Value = serde_json::from_str(data).unwrap();
        assert!(v.get("error").is_none(), "{v}");
        if let Some(u) = v.get("usage") {
            served.tokens = u["completion_tokens"].as_u64().unwrap();
        }
        let Some(c) = v["choices"].get(0) else {
            continue;
        };
        if let Some(t) = c["delta"]["content"].as_str() {
            served.reply.content.push_str(t);
        }
        if let Some(t) = c["delta"]["reasoning_content"].as_str() {
            served.reply.reasoning.push_str(t);
        }
        if let Some(f) = c["finish_reason"].as_str() {
            served.finish = f.into();
        }
    }
    served
}

fn greedy(draws: &mut Draws) -> Pick<'_> {
    Pick {
        sampler: &Sampler::Greedy,
        draws,
    }
}

/// [`STEPS`] greedy tokens after `prompt` without the server: the generator's own loop, a step a token.
/// Where it `guesses`, the decoder's own calls, whose rounds of several rows round near ties otherwise
/// than its steps do (`silicon_tp_qwen4::the_whole_models_rounds_agree_with_transformers` holds them to
/// the base model); how many of them the steps choose too is reported.
fn alone(g: &dyn Decoder, guesses: bool, prompt: &[i32]) -> Vec<i32> {
    let steps = g.reference_greedy(prompt, STEPS).unwrap().unwrap();
    if !guesses {
        return steps;
    }
    let mut draws = Draws::new(0);
    let first = g.read(prompt, 0, Some(greedy(&mut draws))).unwrap();
    let mut ids = vec![first.expect("a prompt's first token")];
    for i in 0..STEPS - 1 {
        let at = prompt.len() + i;
        ids.push(g.next(ids[i], at, greedy(&mut draws)).unwrap());
    }
    println!(
        "MEASURE by rounds of guesses after {} tokens: the first {} of {STEPS} are the steps' too",
        prompt.len(),
        agreeing(&ids, &steps)
    );
    ids
}

/// What the server should answer for `prompt`: the generator's greedy tokens ([`alone`]), cut at the
/// first end id, parsed into fields as the server parses them.
fn expected(text: &Text, g: &dyn Decoder, guesses: bool, prompt: &[i32]) -> (Served, Vec<i32>) {
    let ids = alone(g, guesses, prompt);
    let ended = ids.iter().position(|&t| text.stops().contains(&(t as u32)));
    let kept = &ids[..ended.unwrap_or(ids.len())];
    let prompt_ids: Vec<u32> = prompt.iter().map(|&t| t as u32).collect();
    let mut r = text.reply(&prompt_ids);
    let mut reply = Delta::default();
    for &t in kept {
        let d = r.push(t as u32).unwrap();
        reply.content.push_str(&d.content);
        reply.reasoning.push_str(&d.reasoning);
    }
    let d = r.finish().unwrap();
    reply.content.push_str(&d.content);
    reply.reasoning.push_str(&d.reasoning);
    (
        Served {
            reply,
            finish: if ended.is_some() { "stop" } else { "length" }.into(),
            tokens: kept.len() as u64,
        },
        ids,
    )
}

/// The ids the server makes of `c`'s message: HuggingFace's of the prompt set, but for Qwen4, whose
/// prompt set was written with Qwen3.5's template (`text_against_huggingface` holds the server's to
/// Qwen4's own encoder).
fn prompt_ids(text: &Text, c: &Case, vars: &Map<String, Value>) -> Vec<i32> {
    let user = json!({"role": "user", "content": c.chat});
    let ids = text.chat_ids(&[user], vars).unwrap();
    ids.into_iter().map(|t| t as i32).collect()
}

/// How many of `got`'s first tokens are HuggingFace's greedy continuation's.
fn agreeing(got: &[i32], want: &[i32]) -> usize {
    got.iter().zip(want).take_while(|(a, b)| a == b).count()
}

/// Serve `cases` over HTTP on `g` (this thread is the engine), then check each reply against
/// the generator's own greedy tokens; a seeded sampled request twice.
fn serve_cases(
    model: Model,
    label: &str,
    g: &dyn Decoder,
    max_len: usize,
    cases: &[Case],
    vars: &Map<String, Value>,
) {
    let (jobs, rx) = mpsc::channel();
    let state = Arc::new(AppState {
        model: model.name().into(),
        text: text(model),
        jobs,
        max_len,
        chooses_again: true,
        created: 0,
        stop: Stop::never(),
        watch: Watch::default(),
    });
    let requests: Vec<Value> = cases
        .iter()
        .map(|c| {
            let mut body = json!({
                "model": model.name(),
                "messages": [{"role": "user", "content": c.chat}],
                "temperature": 0,
                "max_tokens": STEPS,
                "stream": true,
                "stream_options": {"include_usage": true},
            });
            for (k, v) in vars {
                body[k] = v.clone();
            }
            body
        })
        .collect();
    let sampled = {
        let mut b = requests[0].clone();
        b["temperature"] = json!(0.8);
        b["top_p"] = json!(0.95);
        b["seed"] = json!(1234);
        b
    };
    // The client on its own thread; this thread runs the engine until the client lets go.
    let client = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async move {
            let app = router(state);
            let mut served = Vec::new();
            for r in requests {
                let t0 = std::time::Instant::now();
                let s = chat(&app, r).await;
                served.push((s, t0.elapsed().as_secs_f64()));
            }
            let a = chat(&app, sampled.clone()).await;
            let t0 = std::time::Instant::now();
            let b = chat(&app, sampled).await;
            (served, a, (b, t0.elapsed().as_secs_f64()))
        })
    });
    engine::run(g, rx, &|_| None).unwrap();
    let (served, a, (b, sampled_secs)) = client.join().unwrap();

    let text = text(model);
    for (c, (got, secs)) in cases.iter().zip(&served) {
        let (want, ids) = expected(
            &text,
            g,
            !model.blocks().is_empty(),
            &prompt_ids(&text, c, vars),
        );
        println!(
            "MEASURE serve {label}: {:?}: {} tokens in {secs:.2} s; the generator's first {} of \
             {} tokens are HuggingFace's greedy continuation's",
            c.chat,
            got.tokens,
            agreeing(&ids, c.continuation),
            c.continuation.len().min(STEPS)
        );
        assert_eq!(*got, want, "{label}: {:?}", c.chat);
    }
    assert_eq!(a, b, "{label}: a seeded sampled reply twice");
    assert!(!a.reply.content.is_empty() || !a.reply.reasoning.is_empty());
    println!(
        "MEASURE serve {label}: a seeded sampled request (temperature 0.8, top_p 0.95): {} tokens \
         in {sampled_secs:.2} s; {:?}",
        b.tokens, a.reply
    );
}

/// [`STEPS`] tokens and more of a greedy reply to each of `prompts`, one a slot: the token chosen again after
/// each fed one, none refused, is the one chosen first, and with that one refused another. Of a round of
/// guesses that is said of each of its tokens, by the row of the logits that is its own.
fn chosen_again(label: &str, g: &dyn SlotDecoder, prompts: &[&[i32]]) {
    let n = g.slots();
    let mut draws: Vec<Draws> = (0..n).map(|_| Draws::new(0)).collect();
    let mut spare = Draws::new(0);
    let (mut held, mut most, mut secs) = (0, 0, 0.0);
    let mut hold = |slot: usize, position: usize, token: i32| {
        let t0 = std::time::Instant::now();
        let same = g.choose_again(slot, position, &|_| true, greedy(&mut spare));
        secs += t0.elapsed().as_secs_f64();
        assert_eq!(same.unwrap(), token, "{label}: slot {slot} at {position}");
        let but = |t: usize| t as i32 != token;
        let other = g.choose_again(slot, position, &but, greedy(&mut spare));
        assert_ne!(other.unwrap(), token, "{label}: slot {slot} at {position}");
        held += 1;
    };
    let mut fed: Vec<(i32, usize)> = Vec::new();
    for (s, prompt) in prompts.iter().enumerate() {
        let staging = if g.in_place() { s } else { 0 };
        let last = Some(greedy(&mut draws[s]));
        let first = g.chunk(staging, prompt, 0, last).unwrap().unwrap();
        hold(s, prompt.len() - 1, first);
        g.commit(staging, s, prompt.len()).unwrap();
        fed.push((first, prompt.len()));
    }
    while fed.iter().zip(prompts).any(|(f, p)| f.1 < p.len() + STEPS) {
        let (tokens, positions): (Vec<_>, Vec<_>) = fed.iter().copied().unzip();
        let mut picks: Vec<_> = draws.iter_mut().map(|d| Some(greedy(d))).collect();
        let next = g.step(&tokens, &positions, &mut picks).unwrap();
        for (s, next) in next.iter().enumerate() {
            most = most.max(next.len());
            for &token in next {
                hold(s, fed[s].1, token);
                fed[s] = (token, fed[s].1 + 1);
            }
        }
    }
    println!(
        "MEASURE serve {label}: {held} tokens chosen again as they were first, up to {most} of one pass, \
         {:.2} ms each",
        1e3 * secs / held as f64
    );
}

/// A conversation's second turn as the server reads it: its prompt is the first's, the reply and a new
/// message, and only what comes after the last chunk boundary of the first's is read. Its greedy reply
/// is the one the whole prompt, read from 0, gets, and so it is once another conversation has been read
/// over it. `prompt` is longer than the largest chunk.
fn second_turn(g: &dyn Decoder, guesses: bool, label: &str, prompt: &[i32], message: &[i32]) {
    let reply = |prompt: &[i32], start: usize| {
        let mut draws = Draws::new(0);
        let t0 = std::time::Instant::now();
        let first = g
            .read(&prompt[start..], start, Some(greedy(&mut draws)))
            .unwrap();
        let read = t0.elapsed().as_secs_f64();
        let mut ids = vec![first.expect("a prompt's first token")];
        for i in 0..STEPS - 1 {
            ids.push(
                g.next(ids[i], prompt.len() + i, greedy(&mut draws))
                    .unwrap(),
            );
        }
        (ids, read)
    };
    let needed = prompt.len() + STEPS + message.len() + STEPS;
    assert!(
        needed <= g.max_len(),
        "{label}: two turns of {needed} tokens in {} positions",
        g.max_len()
    );
    let (first, _) = reply(prompt, 0);
    let second = [prompt, &first, message].concat();
    let start = g.resumes(prompt.len());
    assert!(
        start > 0,
        "{label}: nothing kept of {} tokens",
        prompt.len()
    );
    let (got, on) = reply(&second, start);
    let (want, whole) = reply(&second, 0);
    println!(
        "MEASURE serve {label}: a second turn of {} tokens, its first token after {on:.2} s read \
         from position {start}, {whole:.2} s from 0",
        second.len()
    );
    assert_eq!(got, want, "{label}: the second turn");
    // A client that leaves after one chunk, where the decoder can be told between two: what was read is
    // gone on from.
    let asked = std::cell::Cell::new(0);
    let go_on = || asked.replace(asked.get() + 1) == 0;
    reply(message, 0);
    let mut draws = Draws::new(0);
    let left = g.read_while(&second, 0, Some(greedy(&mut draws)), &go_on);
    if let Prompted::Part(n) = left.unwrap() {
        assert!(n > 0 && n < second.len(), "{label}: {n} positions read");
        assert_eq!(g.resumes(n), n, "{label}: where a prompt was left");
        let (again, _) = reply(&second, n);
        assert_eq!(again, want, "{label}: gone on from where it was left");
        println!("MEASURE serve {label}: a prompt left at {n} was gone on from there");
    }
    // Another conversation is read in between, and this one put back from what was kept of it.
    let (other, _) = reply(message, 0);
    let common = second.len() - 1;
    let t0 = std::time::Instant::now();
    let at = g.recall(&second, common).unwrap();
    let put_back = t0.elapsed().as_secs_f64();
    assert!(
        at >= start,
        "{label}: {at} positions kept of {}",
        second.len()
    );
    let (again, on) = reply(&second, at);
    println!(
        "MEASURE serve {label}: after another conversation, {at} positions put back in \
         {put_back:.2} s and the first token {on:.2} s later"
    );
    assert_eq!(
        again, want,
        "{label}: the second turn after another conversation"
    );
    assert_ne!(
        other, want,
        "{label}: two conversations of one reply tell nothing"
    );
    // And once more where the cards keep nothing: from the host's memory.
    g.keep_sequences(0).unwrap();
    reply(message, 0);
    let t0 = std::time::Instant::now();
    let at = g.recall(&second, common).unwrap();
    let put_back = t0.elapsed().as_secs_f64();
    assert!(at >= start, "{label}: {at} positions kept by the host");
    let (again, on) = reply(&second, at);
    println!(
        "MEASURE serve {label}: {at} positions back from the host's memory in {put_back:.2} s and the \
         first token {on:.2} s later"
    );
    assert_eq!(
        again, want,
        "{label}: the second turn from the host's memory"
    );
    assert_eq!(
        want,
        alone(g, guesses, &second),
        "{label}: the generator's own"
    );
}

/// `steps` tokens of each case chosen by `sampler` through the engine on `g`, as ids.
fn sampled_ids(g: &dyn Decoder, cases: &[Case], sampler: Sampler) -> Vec<Vec<u32>> {
    cases
        .iter()
        .map(|c| {
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
            let (jobs, queue) = mpsc::channel();
            let job = Job {
                prompt: c.prompt.iter().map(|&t| t as u32).collect(),
                max_tokens: STEPS,
                sampler,
                stops: Vec::new(),
                rules: None,
                cached: Default::default(),
                events: tx,
            };
            jobs.send(job).unwrap();
            drop(jobs);
            engine::run(g, queue, &|_| None).unwrap();
            let mut ids = Vec::new();
            while let Ok(e) = rx.try_recv() {
                match e {
                    Event::Token(t) => ids.push(t),
                    Event::End(_) => {}
                    Event::Failed(e) => panic!("{e}"),
                }
            }
            ids
        })
        .collect()
}

/// [`sampled_ids`] with the choices captured after each trace, and again run eagerly on the same
/// generator: the same tokens.
fn captured_as_eager(
    g: &dyn Decoder,
    cases: &[Case],
    sampler: Sampler,
    label: &str,
) -> Vec<Vec<u32>> {
    let captured = sampled_ids(g, cases, sampler);
    g.set_sampler_capture(false);
    let eager = sampled_ids(g, cases, sampler);
    g.set_sampler_capture(true);
    assert_eq!(
        captured, eager,
        "{label}: captured sampled choices against eager ones"
    );
    captured
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (card 0): cargo xtask fetch-weights --model \
              smollm2-1.7b-instruct, then cargo xtask silicon --release --device 0 --filter \
              silicon_serve::smollm2_serves_its_own_greedy_reply_on_one_card"
)]
fn smollm2_serves_its_own_greedy_reply_on_one_card() {
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let m = Model::Smollm2_1_7bInstruct;
        with_decoder(&config(m, one_card(), 256, &[64]), |g, ready| {
            println!(
                "MEASURE serve smollm2 one card: loaded in {:.1} s, traces built in {:.1} s",
                ready.load_secs, ready.build_secs
            );
            serve_cases(
                m,
                "smollm2 one card",
                g,
                ready.max_len,
                &smollm2_1_7b::CASES[..4],
                &Map::new(),
            );
            let cases = &smollm2_1_7b::CASES;
            // Three of the prompts: past the 64-token chunk, both turns in the 256 positions.
            let prompt = cases[..3].iter().flat_map(|c| c.prompt).copied();
            second_turn(
                g,
                !m.blocks().is_empty(),
                "smollm2 one card",
                &prompt.collect::<Vec<_>>(),
                cases[1].prompt,
            );
            let prompt = cases[0].prompt;
            chosen_again("smollm2 one card", &engine::OneSlot(g), &[prompt]);
        })
        .unwrap();
    }) {
        panic!("{e}");
    }
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              smollm2-1.7b-instruct, then cargo xtask silicon --release --device 0 --filter \
              silicon_serve::smollm2_serves_on_two_cards"
)]
fn smollm2_serves_on_two_cards_its_sampled_choices_the_one_card_oracles() {
    let cases = &smollm2_1_7b::CASES[..4];
    let sampler = Sampler::Sample {
        temperature: 0.8,
        top_k: Some(40),
        top_p: Some(0.95),
        seed: 99,
    };
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let m = Model::Smollm2_1_7bInstruct;
        burn_tt::tp::set_row_parallel_halves(true);
        let oracle = with_decoder(&config(m, one_card(), 256, &[32]), |g, _| {
            captured_as_eager(g, cases, sampler, "one card, halves")
        })
        .unwrap();
        burn_tt::tp::set_row_parallel_halves(false);
        with_decoder(&config(m, two_cards(), 256, &[32]), |g, ready| {
            println!(
                "MEASURE serve smollm2 two cards: loaded in {:.1} s, traces built in {:.1} s",
                ready.load_secs, ready.build_secs
            );
            let two = captured_as_eager(g, cases, sampler, "two cards");
            assert_eq!(
                two, oracle,
                "two cards' sampled choices against one card's halves"
            );
            println!(
                "MEASURE serve smollm2 two cards: {} sampled tokens the one-card oracle's",
                two.iter().map(Vec::len).sum::<usize>()
            );
            serve_cases(m, "smollm2 two cards", g, ready.max_len, cases, &Map::new());
        })
        .unwrap();
    }) {
        panic!("{e}");
    }
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              inkling-2-mini, then cargo xtask silicon --release --device 0 --timeout-secs 7200 \
              --filter silicon_serve::inkling_serves_on_two_cards"
)]
fn inkling_serves_on_two_cards() {
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let m = Model::Inkling2Mini;
        let max_len = m.default_max_len();
        let chunks = m
            .default_chunks(&two_cards(), max_len)
            .expect("inkling's chunks are measured");
        with_decoder(&config(m, two_cards(), max_len, &chunks), |g, ready| {
            println!(
                "MEASURE serve inkling two cards: BFP8 experts loaded in {:.1} s, traces built in \
                 {:.1} s, {} positions",
                ready.load_secs, ready.build_secs, ready.max_len
            );
            // The prompt set's own effort.
            let mut vars = Map::new();
            vars.insert("reasoning_effort".into(), "none".into());
            serve_cases(
                m,
                "inkling two cards",
                g,
                ready.max_len,
                &inkling_2_mini::CASES,
                &vars,
            );
            // The sampled choices captured after the traces are the same tokens run eagerly.
            let sampler = Sampler::Sample {
                temperature: 0.8,
                top_k: Some(40),
                top_p: Some(0.95),
                seed: 5,
            };
            let ids =
                captured_as_eager(g, &inkling_2_mini::CASES[..2], sampler, "inkling two cards");
            println!(
                "MEASURE serve inkling two cards: {} sampled tokens captured as eager",
                ids.iter().map(Vec::len).sum::<usize>()
            );
        })
        .unwrap();
    }) {
        panic!("{e}");
    }
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --filter \
              silicon_serve::qwen4_serves_on_two_cards"
)]
fn qwen4_serves_on_two_cards() {
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let m = Model::Qwen4_35bA3b;
        let layout = m.default_layout();
        let chunks = m
            .default_chunks(&layout, m.default_max_len())
            .expect("qwen4's chunks are measured");
        let config = config(m, layout, m.default_max_len(), &chunks);
        with_decoder(&config, |g, ready| {
            println!(
                "MEASURE serve qwen4 pipeline: loaded in {:.1} s, traces built in {:.1} s, {} \
                 positions",
                ready.load_secs, ready.build_secs, ready.max_len
            );
            let mut vars = Map::new();
            vars.insert("reasoning_effort".into(), "off".into());
            // The prompt set's messages, and one whose prompt takes chunks of several sizes.
            let long = "The quick brown fox jumps over the lazy dog. ".repeat(130)
                + "How many animals does that sentence name?";
            let long = Case {
                chat: long.leak(),
                continuation: &[],
                ..qwen4_35b_a3b::CASES[0]
            };
            let text = text(m);
            let n = prompt_ids(&text, &long, &vars).len();
            let largest = *chunks.last().unwrap();
            assert!(n > largest && n < 2 * largest, "a prompt of {n} tokens");
            serve_cases(
                m,
                "qwen4 pipeline",
                g,
                ready.max_len,
                &[&qwen4_35b_a3b::CASES[..], &[long]].concat(),
                &vars,
            );
            let message = prompt_ids(&text, &qwen4_35b_a3b::CASES[1], &vars);
            second_turn(
                g,
                !m.blocks().is_empty(),
                "qwen4 pipeline",
                &prompt_ids(&text, &long, &vars),
                &message,
            );
            // Against HuggingFace's continuation, over the prompt set's own ids.
            let (mut same, mut of) = (0, 0);
            for c in &qwen4_35b_a3b::CASES {
                let steps = c.continuation.len().min(STEPS);
                let got = g.reference_greedy(c.prompt, steps).unwrap().unwrap();
                same += agreeing(&got, c.continuation);
                of += steps;
            }
            println!(
                "MEASURE serve qwen4 pipeline: {same} of {of} free-running greedy tokens \
                 HuggingFace's before the replies part"
            );
            let cases = &qwen4_35b_a3b::CASES[..2];
            let sampler = |temperature, top_k, top_p, seed| Sampler::Sample {
                temperature,
                top_k,
                top_p,
                seed,
            };
            // What the checkpoint recommends for a reply without thinking, but its presence penalty.
            let label = "qwen4 pipeline";
            captured_as_eager(g, cases, sampler(0.7, Some(20), Some(0.8), 5), label);
            let hot = |seed| sampled_ids(g, cases, sampler(1.5, Some(100), None, seed));
            assert_ne!(hot(5), hot(6), "other noise, the same tokens");
            let one = sampled_ids(g, cases, sampler(1.0, Some(1), None, 5));
            assert_eq!(one, sampled_ids(g, cases, Sampler::Greedy), "top-k of one");
        })
        .unwrap();
    }) {
        panic!("{e}");
    }
}

/// Filler with one fact in its middle, asked for at its end: about 15 tokens an entry.
fn needle(entries: usize) -> String {
    const PLACES: [&str; 5] = ["harbour", "orchard", "railway", "library", "mountain"];
    let entry = |i: usize| {
        let (place, day, count) = (PLACES[i % 5], i * 7 % 365, i * 13 % 97);
        format!("Entry {i}: the {place} was visited on day {day} and {count} items were counted. ")
    };
    let filler = |r: std::ops::Range<usize>| r.map(entry).collect::<String>();
    filler(0..entries / 2)
        + "The password of the lighthouse is cobalt-4417. "
        + &filler(entries / 2..entries)
        + "\n\nWhat is the password of the lighthouse?"
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              muse-glimmer-1.5, then cargo xtask silicon --release --device 0 --timeout-secs 7200 \
              --filter silicon_serve::glimmer_serves_four_users_on_two_cards"
)]
fn glimmer_serves_four_users_on_two_cards() {
    let m = Model::MuseGlimmer1_5;
    let config = EngineConfig {
        slots: m.default_slots(),
        ..config(m, m.default_layout(), 8640, &[128, 960])
    };
    assert_eq!(config.slots, 4, "the model's slots");
    serves_users("glimmer", config, &muse_glimmer_1_5::CASES, "low");
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --timeout-secs 7200 \
              --filter silicon_serve::qwen4_serves_two_users_on_two_cards"
)]
fn qwen4_serves_two_users_on_two_cards() {
    let m = Model::Qwen4_35bA3b;
    let layout = m.default_layout();
    let chunks = m.default_chunks(&layout, m.default_max_len());
    let config = EngineConfig {
        slots: 2,
        ..config(m, layout, m.default_max_len(), &chunks.unwrap())
    };
    serves_users("qwen4", config, &qwen4_35b_a3b::CASES, "off");
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              qwen4-35b-a3b, then cargo xtask silicon --release --device 0 --timeout-secs 3600 \
              --filter silicon_serve::qwen4_makes_the_calls_it_is_asked_for"
)]
fn qwen4_makes_the_calls_it_is_asked_for() {
    let m = Model::Qwen4_35bA3b;
    let layout = m.default_layout();
    let chunks = m.default_chunks(&layout, m.default_max_len());
    let config = EngineConfig {
        slots: 2,
        ..config(m, layout, m.default_max_len(), &chunks.unwrap())
    };
    makes_calls(
        "qwen4",
        config,
        &[0, 2].map(|i| qwen4_35b_a3b::CASES[i].chat),
    );
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model \
              muse-glimmer-1.5, then cargo xtask silicon --release --device 0 --timeout-secs 7200 \
              --filter silicon_serve::glimmer_makes_the_calls_it_is_asked_for"
)]
fn glimmer_makes_the_calls_it_is_asked_for() {
    let m = Model::MuseGlimmer1_5;
    let config = EngineConfig {
        slots: m.default_slots(),
        ..config(m, m.default_layout(), 8640, &[128, 960])
    };
    let cases = &muse_glimmer_1_5::CASES;
    makes_calls("glimmer", config, &[0, 1, 2, 3].map(|i| cases[i].chat));
}

/// The server in `config`'s slots: tokens [chosen again](chosen_again) after a prompt a slot, then
/// [`calls_asked_for`].
fn makes_calls(label: &'static str, config: EngineConfig, chats: &[&str]) {
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let m = config.model;
        with_slots(&config, |g, ready| {
            assert_eq!(chats.len(), g.slots(), "{label}: a prompt a slot");
            let of = |chat: &&str| {
                let user = json!({"role": "user", "content": *chat});
                let ids = text(m).chat_ids(&[user], &Map::new()).unwrap();
                ids.into_iter().map(|t| t as i32).collect::<Vec<_>>()
            };
            let prompts: Vec<_> = chats.iter().map(of).collect();
            let prompts: Vec<_> = prompts.iter().map(|p| &p[..]).collect();
            chosen_again(label, g, &prompts);
            let (jobs, rx) = mpsc::channel();
            let app = router(Arc::new(AppState {
                model: m.name().into(),
                text: text(m),
                jobs,
                max_len: ready.max_len,
                chooses_again: ready.chooses_again,
                created: 0,
                stop: Stop::never(),
                watch: Watch::default(),
            }));
            let client = std::thread::spawn(move || calls_asked_for(label, m, app));
            slots::run(g, rx, config.policy, &|_| None).unwrap();
            client.join().unwrap();
        })
        .unwrap();
    }) {
        panic!("{e}");
    }
}

/// Requests that a model left to itself would answer in words, each made to call or to write JSON, two at
/// a time; and one that need not.
#[tokio::main(flavor = "current_thread")]
async fn calls_asked_for(label: &'static str, m: Model, app: axum::Router) {
    let tool = |name: &str, parameters: Value| {
        json!({"type": "function", "function": {
            "name": name, "description": "", "parameters": parameters}})
    };
    let tools = json!([
        tool(
            "weather",
            json!({"type": "object", "properties": {
                "city": {"type": "string"}, "unit": {"enum": ["C", "F"]}},
                "required": ["city", "unit"], "additionalProperties": false}),
        ),
        tool(
            "remember",
            json!({"type": "object", "properties": {
                "note": {"type": "string"}, "weight": {"type": "integer"}},
                "required": ["note", "weight"], "additionalProperties": false}),
        ),
    ]);
    let by_name = |n: &str| json!({"type": "function", "function": {"name": n}});
    let ask = |say: &str, more: Value| {
        let app = app.clone();
        let mut body = json!({
            "model": m.name(),
            "messages": [{"role": "user", "content": say}],
            "tools": tools,
            "max_tokens": 1500,
        });
        for (k, v) in more.as_object().unwrap() {
            body[k] = v.clone();
        }
        async move {
            let r = Request::post("/v1/chat/completions");
            let r = r.header("content-type", "application/json");
            let r = r.body(Body::from(body.to_string())).unwrap();
            let t0 = std::time::Instant::now();
            let r = app.oneshot(r).await.unwrap();
            let bytes = r.into_body().collect().await.unwrap().to_bytes();
            let v: Value = serde_json::from_slice(&bytes).unwrap();
            let of = v["choices"][0].clone();
            println!(
                "MEASURE serve {label} held to its tools: {} tokens in {:.2} s: {}",
                v["usage"]["completion_tokens"],
                t0.elapsed().as_secs_f64(),
                of
            );
            assert!(of["message"].is_object(), "{v}");
            of
        }
    };
    let calls = |c: &Value| -> Vec<(String, Value)> {
        let of = c["message"]["tool_calls"].as_array().into_iter().flatten();
        of.map(|c| {
            let f = &c["function"];
            let a = serde_json::from_str(f["arguments"].as_str().unwrap()).unwrap();
            (f["name"].as_str().unwrap().to_owned(), a)
        })
        .collect()
    };
    let one = json!({"tool_choice": "required", "parallel_tool_calls": false, "temperature": 0});
    let quiet = json!({"tool_choice": "required", "parallel_tool_calls": false,
        "temperature": 0, "reasoning_effort": "none"});
    let (a, b) = tokio::join!(
        ask("What is 2 + 2? Answer in one word.", one),
        ask("Say hello, and nothing else.", quiet),
    );
    for c in [&a, &b] {
        let made = calls(c);
        assert_eq!(
            (made.len(), &c["finish_reason"]),
            (1, &json!("tool_calls")),
            "{c}"
        );
        let (name, arguments) = &made[0];
        match name.as_str() {
            "weather" => assert!(["C", "F"].contains(&arguments["unit"].as_str().unwrap())),
            _ => assert!(arguments["weight"].is_i64() && arguments["note"].is_string()),
        }
    }
    let answer = json!({"type": "json_schema", "json_schema": {"name": "a", "strict": true, "schema": {
        "type": "object", "properties": {"capital": {"type": "string"}, "letters": {"type": "integer"}},
        "required": ["capital", "letters"], "additionalProperties": false}}});
    let (named, json) = tokio::join!(
        ask(
            "How warm is it in Oslo, in Celsius? You may not use a tool.",
            json!({"tool_choice": by_name("weather"), "seed": 5}),
        ),
        ask(
            "What is the capital of France, and how many letters has it?",
            json!({"response_format": answer, "tools": [], "seed": 6}),
        ),
    );
    assert_eq!(
        calls(&named),
        [("weather".to_owned(), json!({"city": "Oslo", "unit": "C"}))]
    );
    let said: Value = serde_json::from_str(json["message"]["content"].as_str().unwrap()).unwrap();
    assert_eq!(said, json!({"capital": "Paris", "letters": 5}));
    // Left to choose, it talks where there is nothing to call.
    let free = ask("Say hello, and nothing else.", json!({"temperature": 0})).await;
    assert!(
        calls(&free).is_empty() && free["finish_reason"] == "stop",
        "{free}"
    );
}

/// The server in `config`'s slots: `cases` (the capital of France first, 17 times 24 third) answered
/// beside each other and beside a long prompt as they are alone; a long prompt and a conversation's next
/// turn gone on from; seeded draws.
fn serves_users(label: &str, config: EngineConfig, cases: &'static [Case], effort: &'static str) {
    if let Err(e) = tt_ttsim::fork_scope(|| {
        let m = config.model;
        let users = config.slots;
        with_slots(&config, |g, ready| {
            println!(
                "MEASURE serve {label}: loaded in {:.1} s, traces built in {:.1} s, {users} slots \
                 of {} positions",
                ready.load_secs, ready.build_secs, ready.max_len
            );
            let (jobs, rx) = mpsc::channel();
            let state = Arc::new(AppState {
                model: m.name().into(),
                text: text(m),
                jobs,
                max_len: ready.max_len,
                chooses_again: ready.chooses_again,
                created: 0,
                stop: Stop::never(),
                watch: Watch::default(),
            });
            let ask = move |content: &str, more: Value| {
                let mut body = json!({
                    "model": m.name(),
                    "messages": [{"role": "user", "content": content}],
                    "reasoning_effort": effort,
                    "temperature": 0,
                    "max_tokens": 400,
                    "stream": true,
                    "stream_options": {"include_usage": true},
                });
                for (k, v) in more.as_object().unwrap() {
                    body[k] = v.clone();
                }
                body
            };
            // The client on its own thread; this one runs the cards until the client lets go.
            let client = std::thread::spawn(move || {
                let rt = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(users)
                    .enable_all()
                    .build()
                    .unwrap();
                rt.block_on(async move {
                    let app = router(state);
                    let together = |bodies: Vec<Value>| {
                        let app = app.clone();
                        async move {
                            let t0 = std::time::Instant::now();
                            let running: Vec<_> = bodies
                                .into_iter()
                                .map(|b| {
                                    let app = app.clone();
                                    tokio::spawn(async move { chat(&app, b).await })
                                })
                                .collect();
                            let mut served = Vec::new();
                            for r in running {
                                served.push(r.await.unwrap());
                            }
                            (served, t0.elapsed().as_secs_f64())
                        }
                    };
                    let greedy = || {
                        let cases = cases.iter();
                        cases.map(|c| ask(c.chat, json!({}))).collect::<Vec<_>>()
                    };
                    let mut alone = Vec::new();
                    for body in greedy() {
                        alone.extend(together(vec![body]).await.0);
                    }
                    let beside = together(greedy()).await;
                    let mut mixed = greedy();
                    mixed[0] = ask(&needle(250), json!({}));
                    let long = together(mixed).await;
                    // Another prompt read last, so that the next goes on from the slot that answered it;
                    // and again, from the staging cache.
                    let _ = together(vec![ask(cases[0].chat, json!({}))]).await;
                    let from_slot = together(vec![ask(&needle(250), json!({}))]).await;
                    let resumed = together(vec![ask(&needle(250), json!({}))]).await;
                    // Two long conversations nobody has read, a turn each and then another: the second
                    // turns go on from their slots.
                    let talk = |who: &str, reply: Option<&str>| {
                        let first = format!("I am {who}. {}", needle(250));
                        let mut messages = vec![json!({"role": "user", "content": first})];
                        if let Some(reply) = reply {
                            messages.push(json!({"role": "assistant", "content": reply}));
                            let more = "Write that password backwards, then as it was.";
                            messages.push(json!({"role": "user", "content": more}));
                        }
                        ask("", json!({ "messages": messages }))
                    };
                    let mut turns = Vec::new();
                    for who in ["Ada", "Grace"] {
                        turns.push(together(vec![talk(who, None)]).await);
                    }
                    for (i, who) in ["Ada", "Grace"].into_iter().enumerate() {
                        let reply = turns[i].0[0].reply.content.clone();
                        turns.push(together(vec![talk(who, Some(&reply))]).await);
                    }
                    let sampled = |seed: u64| {
                        let more =
                            json!({"temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": seed});
                        ask(cases[3].chat, more)
                    };
                    let drawn = together(vec![sampled(7), sampled(7), sampled(8)]).await;
                    (alone, beside, long, from_slot, resumed, turns, drawn)
                })
            });
            slots::run(g, rx, config.policy, &|_| None).unwrap();
            let (alone, beside, long, from_slot, resumed, turns, drawn) = client.join().unwrap();
            for (what, (served, secs)) in [
                ("each greedy, all asked at once", &beside),
                ("a long prompt beside the others", &long),
                ("the long prompt from its slot", &from_slot),
                ("the long prompt again", &resumed),
                ("a long conversation's first turn", &turns[0]),
                ("another's", &turns[1]),
                ("the first's second turn", &turns[2]),
                ("the other's", &turns[3]),
                ("three sampled", &drawn),
            ] {
                let tokens: u64 = served.iter().map(|s| s.tokens).sum();
                println!(
                    "MEASURE serve {label}: {what}: {tokens} tokens in {secs:.2} s, {:.1} a second \
                     together",
                    tokens as f64 / secs
                );
            }
            println!("the first: {:?}", alone[0]);
            println!("the long prompt's: {:?}", long.0[0]);
            assert!(alone[0].reply.content.contains("Paris"), "{:?}", alone[0]);
            assert!(alone[2].reply.content.contains("408"), "{:?}", alone[2]);
            assert_eq!(beside.0, alone, "greedy replies beside each other");
            assert_eq!(
                long.0[1..],
                alone[1..],
                "greedy replies beside a long prompt"
            );
            let found = &long.0[0].reply.content;
            assert!(found.contains("cobalt-4417"), "{:?}", long.0[0]);
            assert_eq!(
                from_slot.0[0], long.0[0],
                "a long prompt gone on from its slot and read whole beside the others"
            );
            assert_eq!(resumed.0, from_slot.0, "gone on from the staging cache");
            for t in &turns {
                assert!(t.0[0].reply.content.contains("cobalt-4417"), "{t:?}");
            }
            // The time to a reply's first tokens is a prompt's, most of it: a turn that starts over
            // takes longer than its first did.
            for (first, second) in [(0, 2), (1, 3)] {
                let [first, second] = [first, second].map(|t| &turns[t]);
                let per_token = beside.1 / beside.0.iter().map(|s| s.tokens).max().unwrap() as f64;
                let reading = |t: &(Vec<Served>, f64)| t.1 - per_token * t.0[0].tokens as f64;
                assert!(
                    reading(second) < reading(first) / 2.0,
                    "a second turn read its prompt in {:.2} s, the first in {:.2}",
                    reading(second),
                    reading(first)
                );
            }
            assert_eq!(drawn.0[0], drawn.0[1], "a seeded reply twice");
            assert_ne!(drawn.0[0], drawn.0[2], "another seed, the same reply");
        })
        .unwrap();
    }) {
        panic!("{e}");
    }
}

/// A stop while a model is built ends the build within a trace or two, the cards closed: the same card is
/// attached again at once and computes. By the runner's `--filter`.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon only: loads SmolLM2-1.7B and stops while its traces are built"
)]
fn a_stop_ends_a_build_and_the_card_is_well_after() {
    let c = config(Model::Smollm2_1_7bInstruct, one_card(), 512, &[64]);
    let (signal, stop) = Stop::channel();
    let t0 = std::time::Instant::now();
    let building = std::thread::spawn(move || {
        let served = tt_serve::models::start(c, &stop);
        (served.map(|e| e.ready), std::time::Instant::now())
    });
    // Until the first trace is stored: the load is over, and more traces are to come.
    while burn_tt::startup::report().traces.is_empty() {
        assert!(!building.is_finished(), "built before it could be stopped");
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let asked = std::time::Instant::now();
    signal.send(Phase::Stopping).unwrap();
    let (served, ended) = building.join().unwrap();
    let e = served.expect_err("the build went on to its end");
    assert!(e.contains("was stopped"), "{e}");
    let took = (ended - asked).as_secs_f64();
    println!(
        "MEASURE serve stop: asked {:.1} s into the build, over {took:.1} s later",
        (asked - t0).as_secs_f64()
    );
    assert!(took < 60.0, "{took:.1} s");

    let d = burn_tt::TtDevice::new(0);
    let topology = burn_tt::Topology::single(one_card().cards[0]);
    let topology = burn_tt::TtConfig::default().topology(topology);
    let _attached = burn_tt::attach_with(d, topology).unwrap();
    let a = burn::tensor::Tensor::<burn_tt::Tt, 2>::ones([64, 64], &d);
    let sum: f32 = a.clone().matmul(a).sum().into_scalar();
    assert_eq!(sum, 64.0 * 64.0 * 64.0);
}
