//! OpenAI's endpoints on their own: what a reply is, what ends it, what is refused.

use super::*;

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn the_model_is_listed() {
    let (app, _) = server(512);
    let r = app
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    let v: Value =
        serde_json::from_slice(&r.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(v["data"][0]["id"], "smollm2-1.7b-instruct");
    assert_eq!(v["data"][0]["max_model_len"], 512);
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn a_chat_completion_is_the_reply_up_to_its_end_of_turn() {
    let (app, ids) = server(512);
    let (status, body) = post(&app, "/v1/chat/completions", chat(json!({}))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["model"], "smollm2-1.7b-instruct");
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    assert_eq!(v["choices"][0]["message"]["content"], REPLY);
    assert!(v["choices"][0]["message"]
        .get("reasoning_content")
        .is_none());
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    // The prompt is HuggingFace's ids for the message; the end of turn is not counted.
    assert_eq!(v["usage"]["prompt_tokens"], CASES[0].prompt.len());
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert_eq!(v["usage"]["completion_tokens"], ids.len());
    assert_eq!(
        v["usage"]["total_tokens"],
        CASES[0].prompt.len() + ids.len()
    );
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn a_stream_is_the_same_reply_a_chunk_at_a_time() {
    let (app, ids) = server(512);
    let (status, body) = post(
        &app,
        "/v1/chat/completions",
        chat(json!({"stream": true, "stream_options": {"include_usage": true}})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let ev = events(&body);
    assert!(ev.iter().all(|e| e["object"] == "chat.completion.chunk"));
    assert!(ev.iter().all(|e| e["id"] == ev[0]["id"]));
    assert_eq!(ev[0]["choices"][0]["delta"]["role"], "assistant");
    let text: String = ev
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, REPLY);
    // More than one chunk of text: it streamed.
    assert!(ev.len() > 4, "{} events", ev.len());
    let last = &ev[ev.len() - 2];
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    let usage = &ev[ev.len() - 1];
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["completion_tokens"], ids.len());
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn a_stop_string_ends_the_reply_and_is_left_out() {
    let (app, _) = server(512);
    for stream in [false, true] {
        let (_, body) = post(
            &app,
            "/v1/chat/completions",
            chat(json!({"stop": ["! How", "zzz"], "stream": stream})),
        )
        .await;
        let (text, finish) = if stream {
            let ev = events(&body);
            (
                ev.iter()
                    .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
                    .collect::<String>(),
                ev.last().unwrap()["choices"][0]["finish_reason"].clone(),
            )
        } else {
            let v: Value = serde_json::from_str(&body).unwrap();
            (
                v["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
                v["choices"][0]["finish_reason"].clone(),
            )
        };
        assert_eq!(text, "Hello there", "stream {stream}");
        assert_eq!(finish, "stop");
    }
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn max_tokens_and_the_context_end_a_reply_with_length() {
    let (app, ids) = server(512);
    let (_, body) = post(&app, "/v1/chat/completions", chat(json!({"max_tokens": 3}))).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 3);
    let m = Model::Smollm2_1_7bInstruct;
    let text = Text::open(&m.dir(), m.family()).unwrap();
    assert_eq!(
        v["choices"][0]["message"]["content"],
        text.decode(&ids[..3]).unwrap()
    );

    // A context of the prompt and 3 more positions: 4 tokens.
    let (app, _) = server(CASES[0].prompt.len() + 3);
    let (_, body) = post(&app, "/v1/chat/completions", chat(json!({}))).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 4);
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn a_completion_continues_the_raw_prompt() {
    let (app, _) = server(512);
    let (status, body) = post(
        &app,
        "/v1/completions",
        json!({"model": "smollm2-1.7b-instruct", "prompt": "Say hello:", "temperature": 0}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "text_completion");
    assert_eq!(v["choices"][0]["text"], REPLY);
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn what_is_not_served_is_refused_by_name() {
    let (app, _) = server(64);
    let cases = [
        (
            chat(json!({"model": "gpt-4o"})),
            StatusCode::NOT_FOUND,
            "model_not_found",
        ),
        (
            chat(json!({"n": 2})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"presence_penalty": 1.5})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"frequency_penalty": 0, "min_p": 0.05})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"repetition_penalty": 1.1})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"logprobs": true})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"tools": [{"type": "function", "function": {"name": "f"}}]})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"response_format": {"type": "json_object"}})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "x"}}]}]})),
            StatusCode::BAD_REQUEST,
            "unsupported_parameter",
        ),
        (
            chat(json!({"messages": [{"role": "user", "content": "word ".repeat(80)}]})),
            StatusCode::BAD_REQUEST,
            "context_length_exceeded",
        ),
    ];
    for (req, status, code) in cases {
        let (got, body) = post(&app, "/v1/chat/completions", req.clone()).await;
        assert_eq!(got, status, "{req}: {body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["code"], code, "{body}");
        assert!(!v["error"]["message"].as_str().unwrap().is_empty());
    }
    for (req, why) in [
        (chat(json!({"temperature": -1})), "temperature"),
        (chat(json!({"top_p": 0})), "top_p"),
        (chat(json!({"top_k": 0, "temperature": 1})), "top_k"),
        (chat(json!({"max_tokens": 0})), "max_tokens"),
        (json!({"model": "smollm2-1.7b-instruct"}), "messages"),
    ] {
        let (got, body) = post(&app, "/v1/chat/completions", req.clone()).await;
        assert_eq!(got, StatusCode::BAD_REQUEST, "{req}: {body}");
        assert!(body.contains(why), "{req}: {body}");
    }
    // A text content part is served.
    let (got, body) = post(
        &app,
        "/v1/chat/completions",
        chat(json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]})),
    )
    .await;
    assert_eq!(got, StatusCode::OK, "{body}");
}

/// A request that does not say how to sample is sampled as the model's makers suggest; what it says
/// stands. An effort named as another model's is taken as the nearest.
#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/{qwen4-35b-a3b,inkling-2-mini,muse-glimmer-1.5}"
)]
async fn a_request_is_sampled_as_the_model_s_makers_suggest() {
    let (none, one) = (json!({}), json!({"top_p": 1, "temperature": 0.5}));
    let off = json!({"reasoning_effort": "none"});
    let medium = json!({"reasoning_effort": "medium", "top_k": 7});
    for (name, family, cases) in [
        (
            "qwen4-35b-a3b",
            Family::ThinkLiteral,
            vec![
                (&none, (1.0, Some(0.95), Some(20))),
                (&one, (0.5, None, Some(20))),
                (&off, (0.7, Some(0.8), Some(20))),
                (&medium, (1.0, Some(0.95), Some(7))),
            ],
        ),
        (
            "inkling-2-mini",
            Family::Channels,
            vec![(&none, (1.0, None, None)), (&medium, (1.0, None, Some(7)))],
        ),
        (
            "muse-glimmer-1.5",
            Family::Recipients,
            vec![
                (&none, (1.0, Some(0.95), Some(64))),
                (&one, (0.5, None, Some(64))),
                (&off, (1.0, Some(0.95), Some(64))),
            ],
        ),
    ] {
        let file = tt_models::load::weights_path(name);
        let text = Text::open(file.parent().unwrap(), family).unwrap();
        let (app, jobs) = app(name, text, 4096);
        let (samplers_tx, samplers) = mpsc::channel();
        let engine = std::thread::spawn(move || {
            for job in jobs {
                samplers_tx.send(job.sampler).unwrap();
                let _ = job.events.send(Event::End(Finish::Stop));
            }
        });
        let asked = |extra: &Value| {
            let mut body = json!({"model": name, "max_tokens": 9,
                "messages": [{"role": "user", "content": "Hi"}]});
            let extra = extra.as_object().unwrap().clone();
            body.as_object_mut().unwrap().extend(extra);
            body
        };
        let got = || match samplers.recv().unwrap() {
            Sampler::Sample {
                temperature,
                top_k,
                top_p,
                ..
            } => (temperature, top_p, top_k),
            Sampler::Greedy => panic!("greedy"),
        };
        for (extra, want) in cases {
            let (status, body) = post(&app, "/v1/chat/completions", asked(extra)).await;
            assert_eq!(status, StatusCode::OK, "{name}, {extra}: {body}");
            assert_eq!(got(), want, "{name}, {extra}");
        }
        // The agents' APIs, which send no sampler, get the same.
        let (status, body) = post(&app, "/v1/messages", asked(&none)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let ask = json!({"model": name, "input": "Hi"});
        let (status, body) = post(&app, "/v1/responses", ask).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(got(), got(), "{name}");
        let (_, body) = post(
            &app,
            "/v1/chat/completions",
            asked(&json!({"temperature": 0})),
        )
        .await;
        assert!(matches!(samplers.recv(), Ok(Sampler::Greedy)), "{body}");
        drop(app);
        engine.join().unwrap();
    }
}
