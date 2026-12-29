//! OpenAI's `/v1/chat/completions` and `/v1/completions`, whole or streamed.

use std::convert::Infallible;
use std::sync::Arc;

use axum::extract::State;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc::unbounded_channel;
use tokio_stream::wrappers::UnboundedReceiverStream;

use super::error::STOPPING;
use super::progress::{submit, Progress, Step};
use super::request::{json_format, normalized, parse, tool_choice, Body, Common, Settings};
use super::{response_id, unix_now, ApiError, AppState};
use crate::engine::Event;
use crate::stop::Phase;
use crate::stuck::circle;
use crate::text::Delta;
use crate::tools::ToolCall;

#[derive(Deserialize)]
struct ChatRequest {
    #[serde(flatten)]
    common: Common,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    response_format: Option<Value>,
    /// OpenAI's reasoning control; passed to the chat template (Inkling 2, Qwen4 and Muse Glimmer
    /// read it).
    reasoning_effort: Option<Value>,
    /// Not OpenAI's (vLLM's): variables for the chat template, e.g. Qwen3.5's `enable_thinking`.
    chat_template_kwargs: Option<Map<String, Value>>,
}

#[derive(Deserialize)]
struct CompletionRequest {
    #[serde(flatten)]
    common: Common,
    prompt: Value,
    echo: Option<bool>,
    suffix: Option<Value>,
    best_of: Option<usize>,
}

fn usage(prompt: usize, cached: usize, completion: usize) -> Value {
    json!({
        "prompt_tokens": prompt,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    })
}

/// A call as OpenAI gives it, under an id of its own.
fn tool_call(c: &ToolCall) -> Value {
    json!({
        "id": response_id("call"),
        "type": "function",
        "function": {"name": c.name, "arguments": c.arguments},
    })
}

/// Which endpoint a reply is shaped for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    Chat,
    Text,
}

impl Shape {
    fn object(self, chunk: bool) -> &'static str {
        match (self, chunk) {
            (Shape::Chat, false) => "chat.completion",
            (Shape::Chat, true) => "chat.completion.chunk",
            (Shape::Text, _) => "text_completion",
        }
    }

    fn prefix(self) -> &'static str {
        match self {
            Shape::Chat => "chatcmpl",
            Shape::Text => "cmpl",
        }
    }

    /// A streamed choice carrying `d` (and `role` on a chat's first chunk).
    fn delta(self, d: &Delta, role: bool, finish: Option<&str>) -> Value {
        match self {
            Shape::Chat => {
                let mut delta = Map::new();
                if role {
                    delta.insert("role".into(), "assistant".into());
                }
                if !d.reasoning.is_empty() {
                    delta.insert("reasoning_content".into(), d.reasoning.clone().into());
                }
                if !d.content.is_empty() || role {
                    delta.insert("content".into(), d.content.clone().into());
                }
                if !d.calls.is_empty() {
                    let indexed = |c: &ToolCall| {
                        let mut v = tool_call(c);
                        v["index"] = c.index.into();
                        v
                    };
                    delta.insert("tool_calls".into(), d.calls.iter().map(indexed).collect());
                }
                json!({"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish})
            }
            Shape::Text => {
                json!({"index": 0, "text": d.content, "logprobs": null, "finish_reason": finish})
            }
        }
    }

    /// The whole reply's choice.
    fn choice(self, d: &Delta, finish: &str) -> Value {
        match self {
            Shape::Chat => {
                let mut message = Map::new();
                message.insert("role".into(), "assistant".into());
                let silent = d.content.is_empty() && !d.calls.is_empty();
                let content = (!silent).then(|| d.content.clone());
                message.insert("content".into(), content.into());
                if !d.calls.is_empty() {
                    let calls = d.calls.iter().map(tool_call).collect();
                    message.insert("tool_calls".into(), calls);
                }
                if !d.reasoning.is_empty() {
                    message.insert("reasoning_content".into(), d.reasoning.clone().into());
                }
                json!({"index": 0, "message": message, "logprobs": null, "finish_reason": finish})
            }
            Shape::Text => {
                json!({"index": 0, "text": d.content, "logprobs": null, "finish_reason": finish})
            }
        }
    }
}

/// Run a request to its end and answer with the whole reply.
async fn whole(
    state: Arc<AppState>,
    shape: Shape,
    prompt: Vec<u32>,
    raw: bool,
    settings: Settings,
) -> Result<Response, ApiError> {
    let mut rx = submit(&state, &prompt, &settings)?;
    let mut p = Progress::new(&state, &prompt, raw, &settings);
    let mut all = Delta::default();
    let finish = loop {
        let event = tokio::select! {
            e = rx.recv() => e,
            // Returning drops `rx`, which ends the engine's run.
            () = state.stop.reached(Phase::Cut) => {
                rx.end("cut");
                return Err(ApiError::stopping());
            }
        };
        match p.on(event) {
            Step::More(d) => {
                all.content.push_str(&d.content);
                all.reasoning.push_str(&d.reasoning);
                all.calls.extend(d.calls);
            }
            Step::Done(d, finish) => {
                all.content.push_str(&d.content);
                all.reasoning.push_str(&d.reasoning);
                all.calls.extend(d.calls);
                rx.end(finish);
                break finish;
            }
            Step::Failed(e) => return Err(ApiError::server(e)),
        }
    };
    let cached = rx.cached();
    // Dropping the receiver ends the engine's run where a stop string ended the reply.
    drop(rx);
    Ok(Json(json!({
        "id": response_id(shape.prefix()),
        "object": shape.object(false),
        "created": unix_now(),
        "model": state.model,
        "choices": [shape.choice(&all, finish)],
        "usage": usage(prompt.len(), cached, p.completion_tokens),
    }))
    .into_response())
}

/// Run a request, answering with its reply as server-sent events: a chunk a token's text,
/// the finish reason, the usage if asked, then `[DONE]`.
fn streamed(
    state: Arc<AppState>,
    shape: Shape,
    prompt: Vec<u32>,
    raw: bool,
    settings: Settings,
) -> Result<Response, ApiError> {
    let mut rx = submit(&state, &prompt, &settings)?;
    let (tx, events) = unbounded_channel::<Result<SseEvent, Infallible>>();
    let id = response_id(shape.prefix());
    let created = unix_now();
    tokio::spawn(async move {
        let chunk = |choices: Value, usage: Option<Value>| {
            let mut v = json!({
                "id": id,
                "object": shape.object(true),
                "created": created,
                "model": state.model,
                "choices": choices,
            });
            if let Some(u) = usage {
                v["usage"] = u;
            }
            Ok(SseEvent::default().data(v.to_string()))
        };
        let mut p = Progress::new(&state, &prompt, raw, &settings);
        if shape == Shape::Chat
            && tx
                .send(chunk(
                    json!([shape.delta(&Delta::default(), true, None)]),
                    None,
                ))
                .is_err()
        {
            return;
        }
        loop {
            // The client may leave before a token comes (in the queue, during a long prefill).
            let event = tokio::select! {
                e = rx.recv() => e,
                () = tx.closed() => return,
                () = state.stop.reached(Phase::Cut) => {
                    rx.end("cut");
                    Some(Event::Failed(STOPPING.into()))
                }
            };
            match p.on(event) {
                Step::More(d) => {
                    // The client left (checked each token: a reply's markup sends nothing):
                    // dropping `rx` ends the engine's run.
                    let sent = d.is_empty()
                        || tx
                            .send(chunk(json!([shape.delta(&d, false, None)]), None))
                            .is_ok();
                    if !sent || tx.is_closed() {
                        return;
                    }
                }
                Step::Done(d, finish) => {
                    rx.end(finish);
                    let _ = tx.send(chunk(json!([shape.delta(&d, false, Some(finish))]), None));
                    break;
                }
                Step::Failed(e) => {
                    let body = json!({"error": {"message": e, "type": "server_error",
                        "param": null, "code": null}});
                    let _ = tx.send(Ok(SseEvent::default().data(body.to_string())));
                    break;
                }
            }
        }
        let cached = rx.cached();
        drop(rx);
        if settings.include_usage {
            let _ = tx.send(chunk(
                json!([]),
                Some(usage(prompt.len(), cached, p.completion_tokens)),
            ));
        }
        let _ = tx.send(Ok(SseEvent::default().data("[DONE]")));
    });
    Ok(Sse::new(UnboundedReceiverStream::new(events))
        .keep_alive(KeepAlive::default())
        .into_response())
}

pub(super) async fn chat_completions(State(state): State<Arc<AppState>>, body: Body) -> Response {
    async {
        let r: ChatRequest = parse(body)?;
        let mut settings = r.common.settings(&state, state.watch.limits().reply)?;
        if r.messages.is_empty() {
            return Err(ApiError::invalid("messages is empty"));
        }
        let tools = r.tools.unwrap_or_default();
        if !tools.is_empty() && !state.text.serves_tools() {
            return Err(ApiError::unsupported(
                "tools",
                "tool calls are not served for this model",
            ));
        }
        // A tool that is not declared is not called.
        let named = |c: &Value| c["function"]["name"].as_str().map(str::to_owned);
        if let Some(choice) = tool_choice(r.tool_choice.as_ref(), named)? {
            (settings.tools, settings.choice) = (tools, choice);
        }
        settings.one_call = r.parallel_tool_calls == Some(false);
        settings.format = json_format("response_format", r.response_format.as_ref(), |f| {
            &f["json_schema"]["schema"]
        })?;
        let mut vars = Map::new();
        if let Some(e) = r.reasoning_effort.filter(|e| !e.is_null()) {
            state.text.set_effort(&e, &mut vars);
        }
        vars.extend(r.chat_template_kwargs.unwrap_or_default());
        let messages = normalized(&r.messages)?;
        settings.circle = circle(&messages);
        let prompt = state
            .text
            .chat_ids_with(&messages, &settings.tools, &vars)
            .map_err(|e| ApiError::invalid(e.to_string()))?;
        settings.suggest(&state, &prompt);
        if settings.stream {
            streamed(state, Shape::Chat, prompt, false, settings)
        } else {
            whole(state, Shape::Chat, prompt, false, settings).await
        }
    }
    .await
    .unwrap_or_else(IntoResponse::into_response)
}

pub(super) async fn completions(State(state): State<Arc<AppState>>, body: Body) -> Response {
    async {
        let r: CompletionRequest = parse(body)?;
        // OpenAI's default for this endpoint.
        let settings = r.common.settings(&state, 16)?;
        if r.echo == Some(true) {
            return Err(ApiError::unsupported("echo", "echo is not served"));
        }
        if r.suffix.as_ref().is_some_and(|s| !s.is_null()) {
            return Err(ApiError::unsupported("suffix", "suffix is not served"));
        }
        if r.best_of.is_some_and(|b| b != 1) {
            return Err(ApiError::unsupported("best_of", "best_of is not served"));
        }
        let text = match &r.prompt {
            Value::String(s) => s.clone(),
            Value::Array(a) if a.len() == 1 && a[0].is_string() => {
                a[0].as_str().unwrap_or_default().to_owned()
            }
            _ => {
                return Err(ApiError::unsupported(
                    "prompt",
                    "one prompt a request, as a string",
                ))
            }
        };
        let prompt = state
            .text
            .raw_ids(&text)
            .map_err(|e| ApiError::server(e.to_string()))?;
        if settings.stream {
            streamed(state, Shape::Text, prompt, true, settings)
        } else {
            whole(state, Shape::Text, prompt, true, settings).await
        }
    }
    .await
    .unwrap_or_else(IntoResponse::into_response)
}
