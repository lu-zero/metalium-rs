//! The agents' APIs (Anthropic's Messages, OpenAI's Responses), and an agent that goes round in a circle.

use super::*;

/// A stream's events, each named as its data's `type` is.
fn named(body: &str) -> Vec<Value> {
    let (mut name, mut out) = ("", Vec::new());
    for l in body.lines() {
        if let Some(n) = l.strip_prefix("event: ") {
            name = n;
        } else if let Some(d) = l.strip_prefix("data: ") {
            let v: Value = serde_json::from_str(d).unwrap();
            assert_eq!(v["type"], name, "{body}");
            out.push(v);
        }
    }
    out
}

/// An agent's turn over Anthropic's Messages and OpenAI's Responses, on each model: the prompt is the
/// one Chat Completions gives for the same conversation, the calls are told whole and streamed, and
/// what a client is given comes back as the same conversation.
#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/{qwen3.5-4b,qwen4-35b-a3b,inkling-2-mini,muse-glimmer-1.5}"
)]
async fn agents_apis_ask_and_answer_as_chat_completions_does() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("../tool_chat_ids.json")).unwrap();
    for (name, family) in [
        ("qwen3.5-4b", Family::Think),
        ("qwen4-35b-a3b", Family::ThinkLiteral),
        ("inkling-2-mini", Family::Channels),
        ("muse-glimmer-1.5", Family::Recipients),
    ] {
        let file = tt_models::load::weights_path(name);
        let text = Text::open(file.parent().unwrap(), family).unwrap();
        // The reply recorded of the model, or as its template writes one.
        let a_reply = |c: &&Value| c["model"] == name && c["name"] == "a reply";
        let reply: Vec<u32> = match cases.iter().find(a_reply) {
            Some(said) => serde_json::from_value(said["ids"].clone()).unwrap(),
            None => {
                let call = |name: &str, arguments: &str| {
                    json!({"id": name, "type": "function",
                        "function": {"name": name, "arguments": arguments}})
                };
                let said = json!({"role": "assistant", "content": "I'll look.",
                "reasoning_content": "Two files.", "tool_calls": [
                    call("read_file", "{\"path\":\"x.rs\",\"lines\":[1,2]}"),
                    call("bash", "{\"command\":\"ls \\\"$HOME\\\"\\n | wc\"}"),
                ]});
                let user = [json!({"role": "user", "content": "Look."})];
                text.reply_ids(&user, &[], &serde_json::Map::new(), &said)
                    .unwrap()
            }
        };
        let (app, jobs) = app(name, text, 4096);
        let (prompts_tx, prompts) = mpsc::channel();
        let engine = std::thread::spawn(move || {
            for job in jobs {
                prompts_tx.send(job.prompt.clone()).unwrap();
                let sent = reply
                    .iter()
                    .all(|&t| job.events.send(Event::Token(t)).is_ok());
                if sent {
                    let _ = job.events.send(Event::End(Finish::Stop));
                }
            }
        });
        let schema = |keys: &[&str]| {
            let of = |k: &&str| {
                (
                    k.to_string(),
                    json!({"type": if *k == "lines" { "array" } else { "string" }}),
                )
            };
            json!({"type": "object", "properties": keys.iter().map(of).collect::<serde_json::Map<_, _>>()})
        };
        let tools = [
            ("read_file", schema(&["path", "lines"])),
            ("bash", schema(&["command"])),
        ];
        let chat_tools: Vec<Value> = tools
            .iter()
            .map(|(n, s)| json!({"type": "function", "function": {"name": n, "description": "D", "parameters": s}}))
            .collect();
        let both = [
            ("read_file", json!({"path": "x.rs", "lines": [1, 2]})),
            ("bash", json!({"command": "ls \"$HOME\"\n | wc"})),
        ];

        // Anthropic's.
        let ask = json!({
            "model": name, "max_tokens": 1024, "system": "Be brief.",
            "messages": [{"role": "user", "content": "Look."}],
            "tools": tools.iter().map(|(n, s)| json!({"name": n, "description": "D", "input_schema": s})).collect::<Vec<_>>(),
        });
        let (status, body) = post(&app, "/v1/messages?beta=true", ask.clone()).await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        let whole: Value = serde_json::from_str(&body).unwrap();
        let asked = prompts.recv().unwrap();
        assert_eq!(whole["stop_reason"], "tool_use", "{name}");
        assert_eq!(whole["usage"]["input_tokens"], asked.len());
        let (status, body) = post(&app, "/v1/messages/count_tokens", ask.clone()).await;
        assert_eq!(
            (status, serde_json::from_str::<Value>(&body).unwrap()),
            (StatusCode::OK, json!({"input_tokens": asked.len()}))
        );
        let content = whole["content"].as_array().unwrap();
        let uses: Vec<_> = content.iter().filter(|b| b["type"] == "tool_use").collect();
        assert_eq!(uses.len(), 2, "{name}: {body}");
        for (u, (n, input)) in uses.iter().zip(&both) {
            assert_eq!((&u["name"], &u["input"]), (&json!(n), input), "{name}");
        }
        let mut stream = ask.clone();
        stream["stream"] = true.into();
        let (_, body) = post(&app, "/v1/messages", stream).await;
        assert_eq!(prompts.recv().unwrap(), asked);
        let events = named(&body);
        assert_eq!(events[0]["type"], "message_start");
        assert_eq!(events.last().unwrap()["type"], "message_stop");
        assert_eq!(events[events.len() - 2]["delta"]["stop_reason"], "tool_use");
        // The blocks put together again are the whole reply's.
        let mut blocks: Vec<Value> = Vec::new();
        for e in &events {
            match e["type"].as_str().unwrap() {
                "content_block_start" => {
                    assert_eq!(e["index"], blocks.len());
                    blocks.push(e["content_block"].clone());
                }
                "content_block_delta" => {
                    assert_eq!(e["index"], blocks.len() - 1);
                    let (b, d) = (blocks.last_mut().unwrap(), &e["delta"]);
                    let (key, more) = match d["type"].as_str().unwrap() {
                        "text_delta" => ("text", &d["text"]),
                        "thinking_delta" => ("thinking", &d["thinking"]),
                        "signature_delta" => ("signature", &d["signature"]),
                        "input_json_delta" => {
                            b["input"] =
                                serde_json::from_str(d["partial_json"].as_str().unwrap()).unwrap();
                            continue;
                        }
                        other => panic!("{other}"),
                    };
                    b[key] =
                        format!("{}{}", b[key].as_str().unwrap(), more.as_str().unwrap()).into();
                }
                _ => {}
            }
        }
        let no_ids = |blocks: &[Value]| -> Vec<Value> {
            let mut blocks = blocks.to_vec();
            for b in &mut blocks {
                b.as_object_mut().unwrap().remove("id");
            }
            blocks
        };
        assert_eq!(no_ids(&blocks), no_ids(content), "{name}");

        // OpenAI's, its prompt the same.
        let ask = json!({
            "model": name, "instructions": "Be brief.", "input": "Look.",
            "include": ["reasoning.encrypted_content"],
            "tools": tools.iter().map(|(n, s)| json!({"type": "function", "name": n, "description": "D", "parameters": s, "strict": false})).collect::<Vec<_>>(),
        });
        let (status, body) = post(&app, "/v1/responses", ask.clone()).await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        assert_eq!(prompts.recv().unwrap(), asked, "{name}");
        let response: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(response["status"], "completed");
        let output = response["output"].as_array().unwrap();
        let calls: Vec<_> = output
            .iter()
            .filter(|i| i["type"] == "function_call")
            .collect();
        assert_eq!(calls.len(), 2, "{name}: {body}");
        for (c, (n, input)) in calls.iter().zip(&both) {
            let arguments: Value = serde_json::from_str(c["arguments"].as_str().unwrap()).unwrap();
            assert_eq!((&c["name"], &arguments), (&json!(n), input), "{name}");
        }
        let mut stream = ask.clone();
        stream["stream"] = true.into();
        let (_, body) = post(&app, "/v1/responses", stream).await;
        assert_eq!(prompts.recv().unwrap(), asked);
        let events = named(&body);
        let numbers: Vec<_> = events
            .iter()
            .map(|e| e["sequence_number"].as_u64().unwrap())
            .collect();
        assert_eq!(numbers, (0..events.len() as u64).collect::<Vec<_>>());
        let last = events.last().unwrap();
        assert_eq!(last["type"], "response.completed");
        let done: Vec<Value> = events
            .iter()
            .filter(|e| e["type"] == "response.output_item.done")
            .map(|e| e["item"].clone())
            .collect();
        assert_eq!(Value::from(done), last["response"]["output"], "{name}");

        // The next turn: each API hands back what it was given, and the three prompts are one.
        let results = ["one", "two"];
        let message = |b: &Value, key: &str| b[key].as_str().unwrap_or_default().to_owned();
        let of = |kind: &str, key: &str| -> String {
            content
                .iter()
                .filter(|b| b["type"] == kind)
                .map(|b| message(b, key))
                .collect()
        };
        let mut turn = json!({"role": "assistant", "content": of("text", "text"),
            "tool_calls": uses.iter().map(|u| json!({"id": u["id"], "type": "function",
                "function": {"name": u["name"], "arguments": u["input"].to_string()}})).collect::<Vec<_>>()});
        if !of("thinking", "thinking").is_empty() {
            turn["reasoning_content"] = of("thinking", "thinking").into();
        }
        let mut messages = vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "Look."}),
            turn,
        ];
        messages.extend(
            uses.iter()
                .zip(results)
                .map(|(u, r)| json!({"role": "tool", "tool_call_id": u["id"], "content": r})),
        );
        let body = json!({"model": name, "messages": messages, "tools": chat_tools});
        let (status, body) = post(&app, "/v1/chat/completions", body).await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        let want = prompts.recv().unwrap();
        assert!(want.len() > asked.len());

        let body = json!({
            "model": name, "max_tokens": 1024, "system": "Be brief.",
            "tools": tools.iter().map(|(n, s)| json!({"name": n, "description": "D", "input_schema": s})).collect::<Vec<_>>(),
            "messages": [
                {"role": "user", "content": "Look."},
                {"role": "assistant", "content": content},
                {"role": "user", "content": uses.iter().zip(results).map(|(u, r)|
                    json!({"type": "tool_result", "tool_use_id": u["id"], "content": r})).collect::<Vec<_>>()},
            ],
        });
        let (status, body) = post(&app, "/v1/messages", body).await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        assert_eq!(prompts.recv().unwrap(), want, "{name}: Messages' next turn");

        let mut input = vec![json!({"role": "user", "content": "Look."})];
        input.extend(output.iter().cloned().map(|mut i| {
            // Codex hands reasoning back without the text it was shown.
            if i["type"] == "reasoning" {
                i.as_object_mut().unwrap().remove("content");
            }
            i
        }));
        input.extend(calls.iter().zip(results).map(
            |(c, r)| json!({"type": "function_call_output", "call_id": c["call_id"], "output": r}),
        ));
        let mut body = ask.clone();
        body["input"] = input.into();
        let (status, body) = post(&app, "/v1/responses", body).await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        assert_eq!(
            prompts.recv().unwrap(),
            want,
            "{name}: Responses' next turn"
        );

        // Errors in each API's shape.
        let (status, body) = post(
            &app,
            "/v1/messages",
            json!({"model": "other", "messages": []}),
        )
        .await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            (status, &v["error"]["type"]),
            (StatusCode::NOT_FOUND, &json!("not_found_error"))
        );
        let long = "word ".repeat(5000);
        let (_, body) = post(
            &app,
            "/v1/messages",
            json!({"model": name, "messages": [{"role": "user", "content": long}]}),
        )
        .await;
        assert!(body.contains("prompt is too long"), "{body}");
        let (_, body) = post(&app, "/v1/responses", json!({"model": name, "input": long})).await;
        assert!(body.contains("context_length_exceeded"), "{body}");
        // Every name for an effort is taken, whatever the model has.
        for effort in ["none", "minimal", "low", "medium", "high", "xhigh", "max"] {
            let (status, body) = post(&app, "/v1/messages/count_tokens", json!({"model": name,
                "messages": [{"role": "user", "content": "Hi"}], "output_config": {"effort": effort}})).await;
            assert_eq!(status, StatusCode::OK, "{name}, {effort}: {body}");
        }
        drop(app);
        engine.join().unwrap();
    }
}

/// In each protocol, a conversation of the same call `n` times over, answered the same.
fn going_round(path: &str, n: usize) -> Value {
    let mut said = vec![json!({"role": "user", "content": "Look"})];
    for i in 0..n {
        let id = format!("c{i}");
        said.extend(match path {
            "/v1/messages" => vec![
                json!({"role": "assistant", "content": [
                    {"type": "tool_use", "id": id, "name": "read", "input": {"p": "a"}}]}),
                json!({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": id, "content": "none"}]}),
            ],
            "/v1/responses" => vec![
                json!({"type": "function_call", "call_id": id, "name": "read",
                    "arguments": "{\"p\":\"a\"}"}),
                json!({"type": "function_call_output", "call_id": id,
                    "output": format!("Chunk ID: {i}\nWall time: {i} seconds\nnone")}),
            ],
            _ => vec![
                json!({"role": "assistant", "content": null, "tool_calls": [{"id": id, "type":
                    "function", "function": {"name": "read", "arguments": "{\"p\":\"a\"}"}}]}),
                json!({"role": "tool", "tool_call_id": id, "content": "none"}),
            ],
        });
    }
    let list = match path {
        "/v1/responses" => "input",
        _ => "messages",
    };
    let model = Model::Qwen4_35bA3b.name();
    json!({"model": model, "max_tokens": 9, "max_output_tokens": 9, list: said})
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/qwen4-35b-a3b"
)]
async fn an_agent_that_goes_round_in_a_circle_is_refused_where_asked() {
    let m = Model::Qwen4_35bA3b;
    let app = |same_calls| {
        // No engine: a request that is let in fails after that.
        let (jobs, _) = mpsc::channel::<Job>();
        router(Arc::new(AppState {
            model: m.name().into(),
            text: Text::open(&m.dir(), m.family()).unwrap(),
            jobs,
            max_len: 100_000,
            chooses_again: false,
            created: 0,
            watch: Watch::new(Limits {
                same_calls,
                ..Limits::default()
            }),
            stop: Stop::never(),
        }))
    };
    let (strict, lax) = (app(Some(3)), app(None));
    for path in ["/v1/chat/completions", "/v1/messages", "/v1/responses"] {
        for (app, n, status) in [(&strict, 2, 500), (&strict, 3, 400), (&lax, 9, 500)] {
            let r = Request::post(path).header("content-type", "application/json");
            let r = r
                .body(Body::from(going_round(path, n).to_string()))
                .unwrap();
            let r = app.clone().oneshot(r).await.unwrap();
            let got = r.status();
            let body = r.into_body().collect().await.unwrap().to_bytes();
            let said = String::from_utf8_lossy(&body);
            assert_eq!(got, status, "{path}, {n} times: {said}");
            assert_eq!(said.contains("3 times in a row"), status == 400, "{said}");
        }
    }
}
