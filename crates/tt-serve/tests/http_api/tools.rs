//! Tools and formats: the prompts they make, the calls that are read, those asked for.

use super::*;

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/muse-glimmer-1.5"
)]
async fn glimmer_s_chat_is_its_ids_in_and_its_fields_out() {
    let file = tt_models::load::weights_path("muse-glimmer-1.5");
    let text = Text::open(file.parent().unwrap(), Family::Recipients).unwrap();
    let reply = text
        .encode(" to=self<|message|>Simple.<|eom|><|start|>assistant to=user<|message|>Paris.")
        .unwrap();
    let cases: Vec<Value> = serde_json::from_str(include_str!("../glimmer_chat_ids.json")).unwrap();
    let want: Vec<u32> = serde_json::from_value(cases[0]["ids"].clone()).unwrap();
    let (app, jobs) = app("muse-glimmer-1.5", text, 512);
    let engine = std::thread::spawn(move || {
        let job = jobs.recv().unwrap();
        for t in reply {
            job.events.send(Event::Token(t)).unwrap();
        }
        job.events.send(Event::End(Finish::Stop)).unwrap();
        (job.prompt, job.stops)
    });
    let body = json!({
        "model": "muse-glimmer-1.5",
        "messages": cases[0]["messages"],
        "reasoning_effort": "low",
        "chat_template_kwargs": {"current_date": "2026-12-19"},
    });
    let (status, body) = post(&app, "/v1/chat/completions", body).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let message = &v["choices"][0]["message"];
    assert_eq!(message["reasoning_content"], "Simple.");
    assert_eq!(message["content"], "Paris.");
    let (prompt, stops) = engine.join().unwrap();
    assert_eq!(prompt, want);
    assert_eq!(stops, [200_001, 200_008]);
}

/// Tool calls over HTTP, each model's own markup in OpenAI's shapes: whole, streamed, and one at a time.
#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/{qwen3.5-4b,inkling-2-mini,muse-glimmer-1.5}"
)]
async fn tool_calls_are_openai_s_whatever_the_model_writes() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("../tool_chat_ids.json")).unwrap();
    for (name, family) in [
        ("qwen3.5-4b", Family::Think),
        ("inkling-2-mini", Family::Channels),
        ("muse-glimmer-1.5", Family::Recipients),
    ] {
        let of = |case: &str| {
            let c = cases
                .iter()
                .find(|c| c["model"] == name && c["name"] == case);
            c.unwrap().clone()
        };
        let (asked, said) = (of("two calls"), of("a reply"));
        let reply: Vec<u32> = serde_json::from_value(said["ids"].clone()).unwrap();
        let want: Vec<u32> = serde_json::from_value(asked["ids"].clone()).unwrap();
        let file = tt_models::load::weights_path(name);
        let text = Text::open(file.parent().unwrap(), family).unwrap();
        let (app, jobs) = app(name, text, 2048);
        let engine = std::thread::spawn(move || {
            for job in jobs {
                assert_eq!(job.prompt, want);
                // A client that has its one call leaves.
                let sent = reply
                    .iter()
                    .all(|&t| job.events.send(Event::Token(t)).is_ok());
                if sent {
                    let _ = job.events.send(Event::End(Finish::Stop));
                }
            }
        });
        let ask = |extra: Value| {
            let mut body = json!({
                "model": name,
                "messages": asked["messages"],
                "tools": asked["tools"],
                "chat_template_kwargs": asked["vars"],
            });
            let more = extra.as_object().unwrap().clone();
            body.as_object_mut().unwrap().extend(more);
            body
        };
        // Each call's name and arguments; every call has an id of its own.
        let read = |calls: &Value| -> Vec<(String, Value)> {
            let calls = calls.as_array().unwrap();
            assert!(calls.iter().all(|c| c["type"] == "function"));
            let ids: Vec<&str> = calls.iter().map(|c| c["id"].as_str().unwrap()).collect();
            assert!(ids
                .iter()
                .all(|i| i.starts_with("call") && ids.iter().filter(|j| i == *j).count() == 1));
            let one = |c: &Value| {
                let f = &c["function"];
                let arguments = serde_json::from_str(f["arguments"].as_str().unwrap()).unwrap();
                (f["name"].as_str().unwrap().to_owned(), arguments)
            };
            calls.iter().map(one).collect()
        };
        let both = [
            (
                "read_file".to_owned(),
                json!({"path": "x.rs", "lines": [1, 2]}),
            ),
            ("bash".to_owned(), json!({"command": "ls \"$HOME\"\n | wc"})),
        ];
        for (extra, want) in [
            (json!({}), &both[..]),
            (
                json!({"tool_choice": "auto", "parallel_tool_calls": true}),
                &both[..],
            ),
            (json!({"parallel_tool_calls": false}), &both[..1]),
        ] {
            let (status, body) = post(&app, "/v1/chat/completions", ask(extra.clone())).await;
            assert_eq!(status, StatusCode::OK, "{name}: {body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            let choice = &v["choices"][0];
            assert_eq!(choice["finish_reason"], "tool_calls", "{name}");
            assert_eq!(read(&choice["message"]["tool_calls"]), want, "{name}");
            let content = choice["message"]["content"].as_str().unwrap();
            assert_eq!(content.trim_end(), "I'll look.", "{name}");

            let mut streamed = extra;
            streamed["stream"] = true.into();
            let (status, body) = post(&app, "/v1/chat/completions", ask(streamed)).await;
            assert_eq!(status, StatusCode::OK, "{name}: {body}");
            let events = events(&body);
            let deltas = events
                .iter()
                .map(|e| &e["choices"][0]["delta"]["tool_calls"]);
            let calls: Value = deltas
                .filter_map(Value::as_array)
                .flatten()
                .cloned()
                .collect();
            assert_eq!(read(&calls), want, "{name}, streamed");
            let indices: Vec<_> = calls
                .as_array()
                .unwrap()
                .iter()
                .map(|c| &c["index"])
                .collect();
            assert_eq!(indices, (0..want.len()).collect::<Vec<_>>());
            let ends: Vec<_> = events
                .iter()
                .map(|e| &e["choices"][0]["finish_reason"])
                .filter(|r| r.is_string())
                .collect();
            assert_eq!(ends, ["tool_calls"], "{name}, streamed");
        }
        // A call that must be made cannot be promised by an engine that does not choose again.
        for choice in [
            json!("required"),
            json!({"type": "function", "function": {"name": "bash"}}),
        ] {
            let body = ask(json!({"tool_choice": choice}));
            let (status, body) = post(&app, "/v1/chat/completions", body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert!(
                body.contains("tool_choice") && body.contains("unsupported_parameter"),
                "{body}"
            );
        }
        drop(app);
        engine.join().unwrap();
    }
}

/// The three APIs' requests for a call, for one call, for a call by name and for JSON, over a decoder that
/// would rather say something else first, on each model whose calls are read.
#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/{qwen3.5-4b,qwen4-35b-a3b,inkling-2-mini,muse-glimmer-1.5}"
)]
async fn a_call_that_is_asked_for_is_made_and_json_is_json() {
    use tt_serve::scripted::{Pace, Player, Rule};
    let parameters = json!({"type": "object", "properties": {"city": {"type": "string"},
        "days": {"type": "integer"}}, "required": ["city"], "additionalProperties": false});
    let answer = json!({"type": "object", "properties": {"title": {"type": "string"},
        "sure": {"type": "boolean"}}, "required": ["title", "sure"], "additionalProperties": false});
    let script: Vec<Rule> = serde_json::from_value(json!([
        {"when": ["the day, for a parser"], "reasoning": "Hm.", "content": "Sure!\n{\"title\": \"A day\", \"sure\": true}"},
        {"reasoning": "Let me see.", "content": "I would rather talk.", "calls": [
            {"name": "weather", "arguments": {"city": "Oslo", "days": 2}},
            {"name": "weather", "arguments": {"city": "Rome"}}]},
    ]))
    .unwrap();
    for m in [
        Model::Qwen3_5_4b,
        Model::Qwen4_35bA3b,
        Model::Inkling2Mini,
        Model::MuseGlimmer1_5,
    ] {
        let name = m.name();
        let open = || Text::open(&m.dir(), m.family()).unwrap();
        let (jobs, rx) = mpsc::channel();
        let pace = Pace {
            read: 1e9,
            write: 1e9,
        };
        let (text, script) = (open(), script.clone());
        std::thread::spawn(move || {
            let player = Player::new(text, &script, 100_000, pace).unwrap();
            engine::run(&player, rx, &|_| None)
        });
        let app = router(Arc::new(AppState {
            model: name.into(),
            text: open(),
            jobs,
            max_len: 100_000,
            chooses_again: true,
            created: 0,
            watch: Watch::default(),
            stop: Stop::never(),
        }));
        // Each API's request, and what its reply says and calls.
        let ask = |api: &str, say: &str, more: Value| {
            let mut body = json!({"model": name, "max_tokens": 4000, "temperature": 0});
            let of = json!({"name": "weather", "description": "d"});
            let (path, tool) = match api {
                "chat" => {
                    let mut f = of;
                    f["parameters"] = parameters.clone();
                    (
                        "/v1/chat/completions",
                        json!({"type": "function", "function": f}),
                    )
                }
                "messages" => {
                    let mut f = of;
                    f["input_schema"] = parameters.clone();
                    ("/v1/messages", f)
                }
                _ => {
                    let mut f = of;
                    (f["type"], f["parameters"]) = ("function".into(), parameters.clone());
                    ("/v1/responses", f)
                }
            };
            let said = json!([{"role": "user", "content": say}]);
            body[if api == "responses" {
                "input"
            } else {
                "messages"
            }] = said;
            if api == "responses" {
                body.as_object_mut().unwrap().remove("max_tokens");
            }
            body["tools"] = json!([tool]);
            body.as_object_mut()
                .unwrap()
                .extend(more.as_object().unwrap().clone());
            (path, body)
        };
        let read = |api: &str, body: &str| -> (String, Vec<Value>) {
            let v: Value = serde_json::from_str(body).unwrap();
            let args = |a: &Value| serde_json::from_str::<Value>(a.as_str().unwrap()).unwrap();
            let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
            let (mut said, mut calls) = (String::new(), Vec::new());
            match api {
                "chat" => {
                    let m = &v["choices"][0]["message"];
                    said += m["content"].as_str().unwrap_or_default();
                    let of = list(&m["tool_calls"]);
                    calls.extend(of.iter().map(|c| args(&c["function"]["arguments"])));
                }
                "messages" => {
                    for b in list(&v["content"]) {
                        said += b["text"].as_str().unwrap_or_default();
                        calls.extend(b.get("input").cloned());
                    }
                }
                _ => {
                    for i in list(&v["output"]) {
                        match i["type"].as_str() {
                            Some("message") => said += i["content"][0]["text"].as_str().unwrap(),
                            Some("function_call") => calls.push(args(&i["arguments"])),
                            _ => {}
                        }
                    }
                }
            }
            (said.trim().to_owned(), calls)
        };
        let both = [json!({"city": "Oslo", "days": 2}), json!({"city": "Rome"})];
        for (api, required, one, by_name, nameless) in [
            (
                "chat",
                json!({"tool_choice": "required"}),
                json!({"tool_choice": "required", "parallel_tool_calls": false}),
                json!({"tool_choice": {"type": "function", "function": {"name": "weather"}}}),
                json!({"tool_choice": {"type": "function", "function": {"name": "nothing"}}}),
            ),
            (
                "messages",
                json!({"tool_choice": {"type": "any"}}),
                json!({"tool_choice": {"type": "any", "disable_parallel_tool_use": true}}),
                json!({"tool_choice": {"type": "tool", "name": "weather"}}),
                json!({"tool_choice": {"type": "tool", "name": "nothing"}}),
            ),
            (
                "responses",
                json!({"tool_choice": "required"}),
                json!({"tool_choice": "required", "parallel_tool_calls": false}),
                json!({"tool_choice": {"type": "function", "name": "weather"}}),
                json!({"tool_choice": {"type": "function", "name": "nothing"}}),
            ),
        ] {
            let of = format!("{name}, {api}");
            for (more, text, want) in [
                // Left to itself it talks first.
                (json!({}), "I would rather talk.", &both[..]),
                (required, "", &both[..]),
                (one, "", &both[..1]),
                (by_name, "", &both[..1]),
            ] {
                let (path, body) = ask(api, "Oslo?", more.clone());
                let (status, body) = post(&app, path, body).await;
                assert_eq!(status, StatusCode::OK, "{of}, {more}: {body}");
                assert_eq!(
                    read(api, &body),
                    (text.to_owned(), want.to_vec()),
                    "{of}, {more}"
                );
            }
            let (path, body) = ask(api, "Oslo?", nameless);
            let (status, body) = post(&app, path, body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{of}: {body}");
            assert!(body.contains("nothing"), "{of}: {body}");
            // JSON, with tools beside it and without.
            let formats = match api {
                "chat" => vec![
                    json!({"response_format": {"type": "json_schema", "json_schema": {
                        "name": "a", "strict": true, "schema": answer}}}),
                    json!({"response_format": {"type": "json_object"}}),
                ],
                "messages" => {
                    vec![
                        json!({"output_config": {"format": {"type": "json_schema", "schema": answer}}}),
                    ]
                }
                _ => vec![
                    json!({"text": {"format": {"type": "json_schema", "name": "a", "schema": answer}}}),
                    json!({"text": {"format": {"type": "json_object"}}}),
                ],
            };
            for more in formats {
                for tools in [true, false] {
                    let (path, mut body) = ask(api, "Name the day, for a parser", more.clone());
                    if !tools {
                        body.as_object_mut().unwrap().remove("tools");
                    }
                    let (status, body) = post(&app, path, body).await;
                    assert_eq!(status, StatusCode::OK, "{of}, {more}: {body}");
                    let (said, calls) = read(api, &body);
                    let said: Value = serde_json::from_str(&said)
                        .unwrap_or_else(|e| panic!("{of}, {more}: {e}: {said:?}"));
                    assert_eq!(
                        said,
                        json!({"title": "A day", "sure": true}),
                        "{of}, {more}"
                    );
                    assert!(calls.is_empty());
                }
            }
            // The same again: all of the prompt but what comes after its last whole chunk was read before.
            for again in [false, true] {
                let (path, body) = ask(api, "Oslo?", json!({}));
                let (_, body) = post(&app, path, body).await;
                let v: Value = serde_json::from_str(&body).unwrap();
                let n = |at: &str| v["usage"].pointer(at).and_then(Value::as_u64).unwrap();
                let (prompt, cached) = match api {
                    "chat" => (
                        n("/prompt_tokens"),
                        n("/prompt_tokens_details/cached_tokens"),
                    ),
                    "messages" => {
                        let kept = n("/cache_read_input_tokens");
                        (n("/input_tokens") + kept, kept)
                    }
                    _ => (n("/input_tokens"), n("/input_tokens_details/cached_tokens")),
                };
                assert!(prompt > 64, "{of}: a prompt of {prompt} tokens");
                if again {
                    assert_eq!(cached, (prompt - 1) / 64 * 64, "{of}");
                }
            }
        }
    }
}
