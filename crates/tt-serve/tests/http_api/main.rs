//! The HTTP API over a canned decoder (no card): OpenAI's request and response shapes, streams,
//! stop strings, usage, and the refusals by name. The text is SmolLM2-1.7B-Instruct's, so a chat
//! prompt's ids are HuggingFace's (`text_against_huggingface`).
//!
//! `cargo xtask fetch-weights --model smollm2-1.7b-instruct`, then
//! `cargo test -p tt-serve --features weights`.

use std::cell::Cell;
use std::sync::{mpsc, Arc};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;
use tt_models::generate::{GenerateError, Sampler};
use tt_models::prompt_sets::smollm2_1_7b::CASES;
use tt_serve::api::{router, AppState};
use tt_serve::engine::{self, Decoder, Event, Finish, Job};
use tt_serve::models::Model;
use tt_serve::slots::{self, Pick, Policy, SlotDecoder};
use tt_serve::stop::{Phase, Stop};
use tt_serve::text::{Family, Text};
use tt_serve::watch::{Limits, Watch};

mod agents;
mod completions;
mod serving;
mod tools;

const REPLY: &str = "Hello there! How can I help?";

/// `<|im_end|>`: SmolLM2's end of a turn.
const END: i32 = 2;

/// A decoder that replies `reply` whatever it is asked, checking that each token it is fed back
/// is the one it chose, at the next position.
struct Canned {
    reply: Vec<i32>,
    max_len: usize,
    prompt: Cell<usize>,
}

impl Decoder for Canned {
    fn max_len(&self) -> usize {
        self.max_len
    }
    fn chunk_rows(&self) -> usize {
        self.max_len
    }
    fn read(
        &self,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError> {
        assert_eq!(start, 0);
        self.prompt.set(tokens.len());
        Ok(last.map(|_| self.reply[0]))
    }
    fn next(&self, token: i32, position: usize, _: Pick<'_>) -> Result<i32, GenerateError> {
        let i = position + 1 - self.prompt.get();
        assert_eq!(
            token,
            self.reply[i - 1],
            "fed back a token it did not choose"
        );
        assert!(position < self.max_len);
        Ok(self.reply[i])
    }
}

fn server(max_len: usize) -> (axum::Router, Vec<u32>) {
    let m = Model::Smollm2_1_7bInstruct;
    let text = Text::open(&m.dir(), m.family()).expect("cargo xtask fetch-weights first");
    let ids = text.encode(REPLY).unwrap();
    let mut reply: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
    reply.push(END);
    reply.extend([7; 64]);
    let (jobs, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let d = Canned {
            reply,
            max_len,
            prompt: Cell::new(0),
        };
        engine::run(&d, rx, &|_| None)
    });
    let state = Arc::new(AppState {
        model: m.name().into(),
        text,
        jobs,
        max_len,
        chooses_again: false,
        created: 0,
        watch: Watch::default(),
        stop: Stop::never(),
    });
    (router(state), ids)
}

async fn post(app: &axum::Router, path: &str, body: Value) -> (StatusCode, String) {
    let r = app
        .clone()
        .oneshot(
            Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = r.status();
    let bytes = r.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

fn chat(extra: Value) -> Value {
    let mut v = json!({
        "model": "smollm2-1.7b-instruct",
        "messages": [{"role": "user", "content": CASES[0].chat}],
        "temperature": 0,
    });
    for (k, x) in extra.as_object().unwrap() {
        v[k] = x.clone();
    }
    v
}

/// A stream's events' JSON, `[DONE]` last.
fn events(body: &str) -> Vec<Value> {
    let data: Vec<&str> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(data.last(), Some(&"[DONE]"), "{body}");
    data[..data.len() - 1]
        .iter()
        .map(|d| serde_json::from_str(d).unwrap())
        .collect()
}

/// An app whose engine is whatever reads the jobs returned.
fn app(name: &str, text: Text, max_len: usize) -> (axum::Router, mpsc::Receiver<Job>) {
    app_until(name, text, max_len, Stop::never())
}

fn app_until(
    name: &str,
    text: Text,
    max_len: usize,
    stop: Stop,
) -> (axum::Router, mpsc::Receiver<Job>) {
    let (jobs, rx) = mpsc::channel();
    let state = Arc::new(AppState {
        model: name.into(),
        text,
        jobs,
        max_len,
        chooses_again: false,
        created: 0,
        watch: Watch::default(),
        stop,
    });
    (router(state), rx)
}
