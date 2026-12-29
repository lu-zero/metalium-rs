//! Anthropic's Messages API over the engine (`/v1/messages`, `/v1/messages/count_tokens`), as Claude Code
//! speaks it. A request becomes the conversation the chat template is given, in OpenAI's shape.
//!
//! Taken and of no effect, for they change nothing this server does: `metadata`, `cache_control` (every
//! prompt goes on from what is kept of it), `context_management` (it would only shorten the
//! conversation), `service_tier`, beta headers. What would change the reply is refused by name: tools the
//! provider runs.

use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::Event as SseEvent;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use super::error::later;
use super::reply::{lines, not_shown, prompt_ids, sealed, unsealed};
use super::reply::{Change, End, Part, Protocol, Used};
use super::request::{json_format, parse, Body, Common, Settings, StopField};
use super::{reply, response_id, ApiError, AppState};
use crate::engine::room;
use crate::grammar::Choice;
use crate::stuck::circle;

#[derive(Deserialize)]
pub(super) struct Request {
    model: String,
    messages: Vec<Value>,
    system: Option<Value>,
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    stop_sequences: Option<Vec<String>>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    thinking: Option<Value>,
    output_config: Option<Value>,
}

/// An error in Anthropic's shape.
struct Refused(ApiError);

impl IntoResponse for Refused {
    fn into_response(self) -> Response {
        let kind = match self.0.status {
            StatusCode::NOT_FOUND => "not_found_error",
            StatusCode::PAYLOAD_TOO_LARGE => "request_too_large",
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
            StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
            s if s.is_server_error() => "api_error",
            _ => "invalid_request_error",
        };
        let body = error(kind, &self.0.message);
        let answer = (self.0.status, Json(body)).into_response();
        self.0.why().of(later(self.0.status, answer))
    }
}

fn error(kind: &str, message: &str) -> Value {
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

/// The line Claude Code puts before its instructions for Anthropic's billing, and theirs strips.
const ATTRIBUTION: &str = "x-anthropic-billing-header:";

/// A content's blocks: a string is one of text.
fn blocks(content: &Value) -> Result<Vec<Value>, ApiError> {
    match content {
        Value::Null => Ok(Vec::new()),
        Value::String(s) => Ok(vec![json!({"type": "text", "text": s})]),
        Value::Array(b) => Ok(b.clone()),
        _ => Err(ApiError::invalid(
            "a content is a string or a list of blocks",
        )),
    }
}

fn str_of<'v>(v: &'v Value, key: &str) -> Result<&'v str, ApiError> {
    v[key].as_str().ok_or_else(|| {
        let kind = v["type"].as_str().unwrap_or("content");
        ApiError::invalid(format!("a {kind} block has a string `{key}`"))
    })
}

/// The text of a block that only says something. `tools` are those declared: a reference to one, which
/// loads it, gives its schema there, so that the prompt before it stays as it was.
fn said(block: &Value, tools: &[Value]) -> Result<String, ApiError> {
    Ok(match block["type"].as_str() {
        Some("text") => str_of(block, "text")?.to_owned(),
        Some("image") => not_shown("an image"),
        Some("document") => match block["source"]["type"].as_str() {
            Some("text") => str_of(&block["source"], "data")?.to_owned(),
            _ => not_shown("a document"),
        },
        Some("search_result") => {
            let texts = blocks(&block["content"])?;
            let texts: Result<Vec<_>, _> = texts.iter().map(|b| said(b, tools)).collect();
            lines(texts?)
        }
        Some("tool_reference") => {
            let name = str_of(block, "tool_name")?;
            let of = tools.iter().find(|t| t["function"]["name"] == name);
            match of {
                Some(t) => format!("This tool can now be called: {}", t["function"]),
                None => format!("There is no tool {name}"),
            }
        }
        kind => {
            return Err(ApiError::unsupported(
                "messages",
                format!("a content block of type {}", kind.unwrap_or("(none)")),
            ))
        }
    })
}

/// The conversation in OpenAI's shape.
fn conversation(r: &Request, tools: &[Value]) -> Result<Vec<Value>, ApiError> {
    let mut out = Vec::new();
    if let Some(system) = &r.system {
        let texts = blocks(system)?;
        let texts: Result<Vec<_>, _> = texts.iter().map(|b| said(b, tools)).collect();
        let text = lines(texts?.into_iter().filter(|t| !t.starts_with(ATTRIBUTION)));
        if !text.is_empty() {
            out.push(json!({"role": "system", "content": text}));
        }
    }
    for m in &r.messages {
        let content = blocks(&m["content"])?;
        match m["role"].as_str() {
            Some("assistant") => out.push(assistant(&content, tools)?),
            Some(role @ ("user" | "system")) => {
                let mut texts = Vec::new();
                for b in &content {
                    if b["type"] != "tool_result" {
                        texts.push(said(b, tools)?);
                        continue;
                    }
                    let result = blocks(&b["content"])?;
                    let result: Result<Vec<_>, _> = result.iter().map(|b| said(b, tools)).collect();
                    out.push(json!({
                        "role": "tool",
                        "tool_call_id": str_of(b, "tool_use_id")?,
                        "content": lines(result?),
                    }));
                }
                if !texts.is_empty() {
                    out.push(json!({"role": role, "content": lines(texts)}));
                }
            }
            role => {
                return Err(ApiError::invalid(format!(
                    "a message's role is user, assistant or system, not {}",
                    role.unwrap_or("(none)")
                )))
            }
        }
    }
    match out.last() {
        None => Err(ApiError::invalid("messages is empty")),
        Some(m) if m["role"] == "assistant" => Err(ApiError::unsupported(
            "messages",
            "a conversation ends with a user's message: a reply begun by the client is not gone on with",
        )),
        Some(_) => Ok(out),
    }
}

fn assistant(content: &[Value], tools: &[Value]) -> Result<Value, ApiError> {
    let (mut reasoning, mut texts, mut calls) = (Vec::new(), Vec::new(), Vec::new());
    for b in content {
        match b["type"].as_str() {
            Some("thinking") => {
                let shown = str_of(b, "thinking")?;
                let kept = b["signature"].as_str().and_then(unsealed);
                reasoning.push(match shown {
                    "" => kept.unwrap_or_default(),
                    _ => shown.to_owned(),
                });
            }
            // Another provider's, which nobody else can read.
            Some("redacted_thinking") => {}
            Some("tool_use") => calls.push(json!({
                "id": str_of(b, "id")?,
                "type": "function",
                "function": {
                    "name": str_of(b, "name")?,
                    "arguments": b["input"].to_string(),
                },
            })),
            _ => texts.push(said(b, tools)?),
        }
    }
    let mut m = json!({"role": "assistant", "content": lines(texts)});
    let reasoning = lines(reasoning);
    if !reasoning.is_empty() {
        m["reasoning_content"] = reasoning.into();
    }
    if !calls.is_empty() {
        m["tool_calls"] = calls.into();
    }
    Ok(m)
}

/// The request's tools in OpenAI's shape: those declared in the prompt, and all, those too that wait
/// to be loaded by a reference (`defer_loading`).
fn tools(r: &Request) -> Result<(Vec<Value>, Vec<Value>), ApiError> {
    let (mut declared, mut all) = (Vec::new(), Vec::new());
    for t in r.tools.iter().flatten() {
        let name = t["name"].as_str().unwrap_or("(none)");
        if let Some(kind) = t["type"].as_str().filter(|&k| k != "custom") {
            return Err(ApiError::unsupported(
                "tools",
                format!("the tool {name} of type {kind}: only tools the client runs are served"),
            ));
        }
        let mut f = json!({"name": name});
        if let Some(d) = t.get("description") {
            f["description"] = d.clone();
        }
        f["parameters"] = t["input_schema"].clone();
        if t["strict"] == true {
            f["strict"] = true.into();
        }
        let tool = json!({"type": "function", "function": f});
        if t["defer_loading"] != true {
            declared.push(tool.clone());
        }
        all.push(tool);
    }
    Ok((declared, all))
}

/// What a request is once read: its prompt, and how its reply is made.
fn read(state: &AppState, r: &Request) -> Result<(Vec<u32>, Settings), ApiError> {
    let common = Common {
        model: r.model.clone(),
        stream: r.stream,
        max_tokens: r.max_tokens,
        temperature: r.temperature,
        top_p: r.top_p,
        top_k: r.top_k,
        stop: r.stop_sequences.clone().map(StopField::Many),
        ..Common::default()
    };
    let mut settings = common.settings(state, state.watch.limits().reply)?;
    let config = r.output_config.as_ref().unwrap_or(&Value::Null);
    settings.format = json_format("output_config.format", config.get("format"), |f| {
        &f["schema"]
    })?;
    let (declared, all) = tools(r)?;
    let choice = r.tool_choice.as_ref().unwrap_or(&Value::Null);
    let declared = match choice["type"].as_str() {
        Some("none") => Vec::new(),
        kind => {
            settings.choice = match (kind, choice["name"].as_str()) {
                (None | Some("auto"), _) => Choice::Auto,
                (Some("any"), _) => Choice::Required,
                (Some("tool"), Some(name)) => Choice::Named(name.to_owned()),
                (Some("tool"), None) => {
                    return Err(ApiError::invalid("a tool_choice of a tool has its name"))
                }
                (Some(kind), _) => {
                    return Err(ApiError::unsupported(
                        "tool_choice",
                        format!("tool_choice {kind}: auto, any, tool or none"),
                    ))
                }
            };
            settings.tools = all.clone();
            declared
        }
    };
    settings.one_call = choice["disable_parallel_tool_use"] == true;
    let thinking = r.thinking.as_ref().and_then(|t| t["type"].as_str());
    let effort = match thinking {
        Some("disabled") => Some(Value::from("none")),
        _ => config.get("effort").filter(|e| !e.is_null()).cloned(),
    };
    let messages = conversation(r, &all)?;
    settings.circle = circle(&messages);
    let prompt = prompt_ids(state, &messages, &declared, effort.as_ref())?;
    settings.suggest(state, &prompt);
    Ok((prompt, settings))
}

pub(super) async fn create(State(state): State<Arc<AppState>>, body: Body) -> Response {
    async {
        let r: Request = parse(body)?;
        let (prompt, settings) = read(&state, &r)?;
        if room(prompt.len(), state.max_len) == 0 {
            // In the words by which Claude Code knows to shorten its conversation.
            return Err(ApiError::invalid(format!(
                "prompt is too long: {} tokens > {} maximum",
                prompt.len(),
                state.max_len
            )));
        }
        let hidden = r
            .thinking
            .as_ref()
            .is_some_and(|t| t["display"] == "omitted");
        let protocol = Messages {
            id: response_id("msg"),
            model: state.model.clone(),
            hidden,
        };
        match settings.stream {
            true => reply::streamed(state, protocol, prompt, settings),
            false => reply::whole(state, protocol, prompt, settings).await,
        }
    }
    .await
    .unwrap_or_else(|e| Refused(e).into_response())
}

pub(super) async fn count_tokens(State(state): State<Arc<AppState>>, body: Body) -> Response {
    let count = || {
        let r: Request = parse(body)?;
        let (prompt, _) = read(&state, &r)?;
        Ok(Json(json!({"input_tokens": prompt.len()})))
    };
    count().map_err(Refused).into_response()
}

struct Messages {
    id: String,
    model: String,
    /// The client asked not to be shown the reasoning: it is given it sealed alone.
    hidden: bool,
}

impl Messages {
    fn message(&self, content: Vec<Value>, end: Option<&End>, used: Used) -> Value {
        let (reason, sequence) = end.map_or((None, None), |e| (Some(reason(e)), e.stop.clone()));
        json!({
            "id": self.id,
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": content,
            "stop_reason": reason,
            "stop_sequence": sequence,
            "usage": usage(used),
        })
    }

    fn block(&self, p: &Part) -> Value {
        match p {
            Part::Reasoning(t) => {
                let shown = if self.hidden { "" } else { t };
                json!({"type": "thinking", "thinking": shown, "signature": self.signature(t)})
            }
            Part::Text(t) => json!({"type": "text", "text": t}),
            Part::Call(c) => {
                let input = serde_json::from_str(&c.arguments).unwrap_or_else(|_| json!({}));
                json!({"type": "tool_use", "id": response_id("toolu"), "name": c.name, "input": input})
            }
        }
    }

    /// What says that a thinking block is this server's; with the thinking itself where it is not shown.
    fn signature(&self, thinking: &str) -> String {
        sealed(if self.hidden { thinking } else { "" })
    }
}

fn reason(end: &End) -> &'static str {
    match (end.finish, &end.stop) {
        ("tool_calls", _) => "tool_use",
        ("length", _) => "max_tokens",
        (_, Some(_)) => "stop_sequence",
        _ => "end_turn",
    }
}

fn usage(used: Used) -> Value {
    // This API counts what was read apart from what an earlier prompt left.
    json!({
        "input_tokens": used.prompt - used.cached,
        "cache_read_input_tokens": used.cached,
        "cache_creation_input_tokens": 0,
        "output_tokens": used.completion,
    })
}

/// An event whose name is its data's `type`.
fn event(data: Value) -> SseEvent {
    SseEvent::default()
        .event(data["type"].as_str().unwrap_or_default())
        .data(data.to_string())
}

fn block_delta(i: usize, delta: Value) -> SseEvent {
    event(json!({"type": "content_block_delta", "index": i, "delta": delta}))
}

impl Protocol for Messages {
    fn begin(&mut self, used: Used) -> Vec<SseEvent> {
        let message = self.message(Vec::new(), None, used);
        vec![event(json!({"type": "message_start", "message": message}))]
    }

    fn change(&mut self, c: Change<'_>) -> Vec<SseEvent> {
        match c {
            Change::Open(i, p) => {
                let mut block = self.block(p);
                match p {
                    Part::Reasoning(_) => block["signature"] = "".into(),
                    Part::Text(_) => {}
                    Part::Call(_) => block["input"] = json!({}),
                }
                let start =
                    json!({"type": "content_block_start", "index": i, "content_block": block});
                let mut out = vec![event(start)];
                if let Part::Call(c) = p {
                    let json = json!({"type": "input_json_delta", "partial_json": c.arguments});
                    out.push(block_delta(i, json));
                }
                out
            }
            Change::More(_, Part::Reasoning(_), _) if self.hidden => Vec::new(),
            Change::More(i, Part::Reasoning(_), s) => {
                vec![block_delta(
                    i,
                    json!({"type": "thinking_delta", "thinking": s}),
                )]
            }
            Change::More(i, _, s) => vec![block_delta(i, json!({"type": "text_delta", "text": s}))],
            Change::Close(i, p) => {
                let mut out = Vec::new();
                if let Part::Reasoning(t) = p {
                    let signature = self.signature(t);
                    out.push(block_delta(
                        i,
                        json!({"type": "signature_delta", "signature": signature}),
                    ));
                }
                out.push(event(json!({"type": "content_block_stop", "index": i})));
                out
            }
        }
    }

    fn end(&mut self, _: &[Part], end: End) -> Vec<SseEvent> {
        let delta = json!({"stop_reason": reason(&end), "stop_sequence": end.stop});
        let usage = usage(end.used);
        vec![
            event(json!({"type": "message_delta", "delta": delta, "usage": usage})),
            event(json!({"type": "message_stop"})),
        ]
    }

    fn failed(&mut self, message: &str) -> Vec<SseEvent> {
        vec![event(error("api_error", message))]
    }

    fn idle() -> SseEvent {
        event(json!({"type": "ping"}))
    }

    fn whole(&mut self, parts: &[Part], end: End) -> Value {
        let content = parts.iter().map(|p| self.block(p)).collect();
        self.message(content, Some(&end), end.used)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(extra: Value) -> Request {
        let mut r = json!({"model": "m", "messages": []});
        r.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value(r).unwrap()
    }

    #[test]
    fn a_conversation_with_tools_is_openai_s() {
        let r = request(json!({
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2;"},
                {"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Use tools."},
            ],
            "tools": [
                {"name": "read", "description": "Reads.", "input_schema": {"type": "object"}},
                {"name": "late", "input_schema": {"type": "object"}, "defer_loading": true},
            ],
            "messages": [
                {"role": "user", "content": "Read a.txt"},
                {"role": "system", "content": [{"type": "text", "text": "A reminder."}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Hm.", "signature": "x"},
                    {"type": "text", "text": "I'll look."},
                    {"type": "tool_use", "id": "t1", "name": "read", "input": {"path": "a.txt"}},
                    {"type": "tool_use", "id": "t2", "name": "search", "input": {}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "hello"},
                    {"type": "tool_result", "tool_use_id": "t2", "is_error": true, "content": [
                        {"type": "tool_reference", "tool_name": "late"},
                        {"type": "image", "source": {"type": "base64", "data": ""}},
                    ]},
                    {"type": "text", "text": "Go on."},
                ]},
            ],
        }));
        let (declared, all) = tools(&r).unwrap();
        let read = json!({"type": "function", "function": {
            "name": "read", "description": "Reads.", "parameters": {"type": "object"}}});
        assert_eq!(declared, [read]);
        assert_eq!(all.len(), 2);
        let call = |id: &str, name: &str, arguments: &str| {
            json!({"id": id, "type": "function",
                "function": {"name": name, "arguments": arguments}})
        };
        let loaded = "This tool can now be called: \
            {\"name\":\"late\",\"parameters\":{\"type\":\"object\"}}\n\
            [an image not shown: this model is given text only]";
        assert_eq!(
            Value::from(conversation(&r, &all).unwrap()),
            json!([
                {"role": "system", "content": "Be brief.\nUse tools."},
                {"role": "user", "content": "Read a.txt"},
                {"role": "system", "content": "A reminder."},
                {"role": "assistant", "content": "I'll look.", "reasoning_content": "Hm.",
                 "tool_calls": [call("t1", "read", "{\"path\":\"a.txt\"}"),
                                call("t2", "search", "{}")]},
                {"role": "tool", "tool_call_id": "t1", "content": "hello"},
                {"role": "tool", "tool_call_id": "t2", "content": loaded},
                {"role": "user", "content": "Go on."},
            ])
        );
    }

    #[test]
    fn reasoning_that_was_not_shown_comes_back_from_its_signature() {
        let m = Messages {
            id: "msg".into(),
            model: "m".into(),
            hidden: true,
        };
        let block = m.block(&Part::Reasoning("Let me see.".into()));
        assert_eq!(block["thinking"], "");
        let back = assistant(&[block], &[]).unwrap();
        assert_eq!(back["reasoning_content"], "Let me see.");
        // Shown, it is not sent twice.
        let m = Messages { hidden: false, ..m };
        let block = m.block(&Part::Reasoning("Let me see.".into()));
        assert_eq!(block["signature"], sealed(""));
        let back = assistant(&[block], &[]).unwrap();
        assert_eq!(back["reasoning_content"], "Let me see.");
    }

    #[test]
    fn what_is_not_served_is_refused_by_name() {
        let hosted = json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]});
        assert!(tools(&request(hosted))
            .unwrap_err()
            .message
            .contains("web_search_20250305"));
        let user = json!({"role": "user", "content": "Hi"});
        for (messages, why) in [
            (json!([]), "empty"),
            (
                json!([user, {"role": "assistant", "content": "He"}]),
                "ends with",
            ),
            (json!([{"role": "critic", "content": "Hi"}]), "critic"),
            (
                json!([{"role": "user", "content": [{"type": "smell"}]}]),
                "smell",
            ),
            (
                json!([{"role": "user", "content": [{"type": "text"}]}]),
                "`text`",
            ),
        ] {
            let e = conversation(&request(json!({"messages": messages})), &[]).unwrap_err();
            assert!(e.message.contains(why), "{}", e.message);
        }
    }
}
