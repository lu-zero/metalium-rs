//! OpenAI's Responses API over the engine (`/v1/responses`), as Codex speaks it. A request's items
//! become the conversation the chat template is given, in the shape of Chat Completions.
//!
//! Nothing is stored: a request holds its whole conversation, and one that names an earlier response is
//! refused. Taken and of no effect: `metadata`, `client_metadata`, `prompt_cache_key`, `service_tier`,
//! `store`, `text.verbosity`, `reasoning.summary` (there is no summary, only the reasoning). Web search,
//! which OpenAI's servers run and Codex declares unasked, is not declared to the model. What else
//! would change the reply is refused by name.

use std::sync::Arc;

use axum::extract::State;
use axum::response::sse::Event as SseEvent;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{json, Value};

use super::reply::{lines, not_shown, prompt_ids, sealed, unsealed};
use super::reply::{Change, End, Part, Protocol, Used};
use super::request::{json_format, parse, tool_choice, Body, Common, Settings};
use super::{reply, response_id, unix_now, ApiError, AppState};
use crate::stuck::circle;

#[derive(Deserialize)]
pub(super) struct Request {
    model: String,
    input: Value,
    instructions: Option<String>,
    #[serde(default)]
    stream: bool,
    max_output_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_logprobs: Option<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    reasoning: Option<Value>,
    text: Option<Value>,
    include: Option<Vec<String>>,
    previous_response_id: Option<Value>,
    conversation: Option<Value>,
    background: Option<bool>,
}

/// Between a namespace and a tool's name in it, in the one name the model is given.
const IN: &str = "__";

fn joined(namespace: Option<&str>, name: &str) -> String {
    namespace.map_or_else(|| name.to_owned(), |n| format!("{n}{IN}{name}"))
}

/// The request's tools in Chat Completions' shape, and the namespaces they are of.
fn tools(r: &Request) -> Result<(Vec<Value>, Vec<String>), ApiError> {
    let (mut out, mut namespaces) = (Vec::new(), Vec::new());
    let function = |t: &Value, namespace: Option<&str>| {
        let name = t["name"].as_str().unwrap_or_default();
        if t["type"] != "function" || name.is_empty() {
            return Err(ApiError::unsupported(
                "tools",
                format!("a tool of type {}: only functions are served", t["type"]),
            ));
        }
        let mut f = json!({"name": joined(namespace, name)});
        if t["strict"] == true {
            f["strict"] = true.into();
        }
        for key in ["description", "parameters"] {
            if let Some(v) = t.get(key).filter(|v| !v.is_null()) {
                f[key] = v.clone();
            }
        }
        Ok(json!({"type": "function", "function": f}))
    };
    for t in r.tools.iter().flatten() {
        match t["type"].as_str() {
            Some(kind) if kind.starts_with("web_search") => {}
            Some("namespace") => {
                let n = t["name"].as_str().unwrap_or_default();
                for inner in t["tools"].as_array().into_iter().flatten() {
                    out.push(function(inner, Some(n))?);
                }
                namespaces.push(n.to_owned());
            }
            _ => out.push(function(t, None)?),
        }
    }
    Ok((out, namespaces))
}

/// The text of a content, or of a call's output: a string or a list of parts.
fn said(content: &Value) -> Result<String, ApiError> {
    let parts = match content {
        Value::Null => return Ok(String::new()),
        Value::String(s) => return Ok(s.clone()),
        Value::Array(parts) => parts,
        _ => {
            return Err(ApiError::invalid(
                "a content is a string or a list of parts",
            ))
        }
    };
    let texts: Result<Vec<String>, ApiError> = parts
        .iter()
        .map(|p| match (p["type"].as_str(), p["text"].as_str()) {
            (Some("input_text" | "output_text" | "text" | "reasoning_text"), Some(t)) => {
                Ok(t.to_owned())
            }
            (Some("refusal"), _) => Ok(p["refusal"].as_str().unwrap_or_default().to_owned()),
            (Some("input_image"), _) => Ok(not_shown("an image")),
            (Some("input_file"), _) => Ok(not_shown("a file")),
            (kind, _) => Err(ApiError::unsupported(
                "input",
                format!("a content part of type {}", kind.unwrap_or("(none)")),
            )),
        })
        .collect();
    Ok(lines(texts?))
}

/// The assistant's turn being put together: a response's items are one message to a template.
#[derive(Default)]
struct Turn {
    reasoning: Vec<String>,
    texts: Vec<String>,
    calls: Vec<Value>,
}

impl Turn {
    fn end(&mut self, out: &mut Vec<Value>) {
        let t = std::mem::take(self);
        let reasoning = lines(t.reasoning);
        if t.texts.is_empty() && t.calls.is_empty() && reasoning.is_empty() {
            return;
        }
        let mut m = json!({"role": "assistant", "content": lines(t.texts)});
        if !reasoning.is_empty() {
            m["reasoning_content"] = reasoning.into();
        }
        if !t.calls.is_empty() {
            m["tool_calls"] = t.calls.into();
        }
        out.push(m);
    }
}

fn required<'v>(item: &'v Value, key: &str) -> Result<&'v str, ApiError> {
    item[key].as_str().ok_or_else(|| {
        let kind = item["type"].as_str().unwrap_or("message");
        ApiError::invalid(format!("a {kind} item has a string `{key}`"))
    })
}

/// The conversation in Chat Completions' shape.
fn conversation(r: &Request) -> Result<Vec<Value>, ApiError> {
    let mut out = Vec::new();
    if let Some(i) = r.instructions.as_ref().filter(|i| !i.is_empty()) {
        out.push(json!({"role": "system", "content": i}));
    }
    let items = match &r.input {
        Value::String(s) => vec![json!({"role": "user", "content": s})],
        Value::Array(items) => items.clone(),
        _ => return Err(ApiError::invalid("input is a string or a list of items")),
    };
    let mut turn = Turn::default();
    for item in &items {
        match item["type"].as_str() {
            None | Some("message") => match item["role"].as_str() {
                Some("assistant") => {
                    // A text after calls is of the next message.
                    if !turn.calls.is_empty() {
                        turn.end(&mut out);
                    }
                    turn.texts.push(said(&item["content"])?);
                }
                Some(role @ ("user" | "system" | "developer")) => {
                    turn.end(&mut out);
                    // The developer's is the system's: not every template knows the name.
                    let role = if role == "user" { role } else { "system" };
                    out.push(json!({"role": role, "content": said(&item["content"])?}));
                }
                role => {
                    return Err(ApiError::invalid(format!(
                        "a message's role is user, assistant, system or developer, not {}",
                        role.unwrap_or("(none)")
                    )))
                }
            },
            Some("reasoning") => {
                if !(turn.calls.is_empty() && turn.texts.is_empty()) {
                    turn.end(&mut out);
                }
                let shown = said(&item["content"])?;
                let kept = item["encrypted_content"].as_str().and_then(unsealed);
                turn.reasoning.push(match shown.is_empty() {
                    true => kept.unwrap_or_default(),
                    false => shown,
                });
            }
            Some("function_call") => {
                let name = joined(item["namespace"].as_str(), required(item, "name")?);
                turn.calls.push(json!({
                    "id": required(item, "call_id")?,
                    "type": "function",
                    "function": {"name": name, "arguments": required(item, "arguments")?},
                }));
            }
            Some("function_call_output") => {
                turn.end(&mut out);
                out.push(json!({
                    "role": "tool",
                    "tool_call_id": required(item, "call_id")?,
                    "content": said(&item["output"])?,
                }));
            }
            Some(kind) => {
                return Err(ApiError::unsupported(
                    "input",
                    format!("an item of type {kind}"),
                ))
            }
        }
    }
    let open = !(turn.reasoning.is_empty() && turn.texts.is_empty() && turn.calls.is_empty());
    match out.is_empty() {
        _ if open => Err(ApiError::unsupported(
            "input",
            "a conversation ends with a message or a call's output: a reply begun by the client is not gone on with",
        )),
        true => Err(ApiError::invalid("input is empty")),
        false => Ok(out),
    }
}

/// What a request is once read: its prompt, how its reply is made and how it is told.
fn read(state: &AppState, r: &Request) -> Result<(Vec<u32>, Settings, Responses), ApiError> {
    let common = Common {
        model: r.model.clone(),
        stream: r.stream,
        max_tokens: r.max_output_tokens,
        temperature: r.temperature,
        top_p: r.top_p,
        top_logprobs: r.top_logprobs.clone().filter(|v| *v != 0),
        ..Common::default()
    };
    let mut settings = common.settings(state, state.watch.limits().reply)?;
    let given = |v: &Option<Value>| v.as_ref().is_some_and(|v| !v.is_null());
    for (name, asked) in [
        ("previous_response_id", given(&r.previous_response_id)),
        ("conversation", given(&r.conversation)),
        ("background", r.background == Some(true)),
    ] {
        if asked {
            return Err(ApiError::unsupported(
                name,
                format!(
                    "{name}: no response is stored here, a request holds its whole conversation"
                ),
            ));
        }
    }
    let format = r.text.as_ref().map(|t| &t["format"]);
    settings.format = json_format("text.format", format, |f| &f["schema"])?;
    let (declared, namespaces) = tools(r)?;
    let named = |c: &Value| Some(joined(c["namespace"].as_str(), c["name"].as_str()?));
    if let Some(choice) = tool_choice(r.tool_choice.as_ref(), named)? {
        (settings.tools, settings.choice) = (declared, choice);
    }
    settings.one_call = r.parallel_tool_calls == Some(false);
    let effort = r.reasoning.as_ref().and_then(|v| v.get("effort"));
    let effort = effort.filter(|e| !e.is_null());
    let messages = conversation(r)?;
    settings.circle = circle(&messages);
    let prompt = prompt_ids(state, &messages, &settings.tools, effort)?;
    settings.suggest(state, &prompt);
    let sealed = r.include.iter().flatten();
    let told = Responses {
        id: response_id("resp"),
        model: state.model.clone(),
        created: unix_now(),
        namespaces,
        sealed: sealed.clone().any(|i| i == "reasoning.encrypted_content"),
        ids: Vec::new(),
        sequence: 0,
    };
    Ok((prompt, settings, told))
}

pub(super) async fn create(State(state): State<Arc<AppState>>, body: Body) -> Response {
    async {
        let r: Request = parse(body)?;
        let (prompt, settings, told) = read(&state, &r)?;
        match settings.stream {
            true => reply::streamed(state, told, prompt, settings),
            false => reply::whole(state, told, prompt, settings).await,
        }
    }
    .await
    .unwrap_or_else(IntoResponse::into_response)
}

struct Responses {
    id: String,
    model: String,
    created: u64,
    namespaces: Vec<String>,
    /// The client asked for the reasoning in the form it hands back.
    sealed: bool,
    /// Each part's id, the same in every event of it.
    ids: Vec<String>,
    sequence: u64,
}

impl Responses {
    fn event(&mut self, kind: &str, fields: Value) -> SseEvent {
        let mut data = json!({"type": kind, "sequence_number": self.sequence});
        self.sequence += 1;
        if let (Some(d), Value::Object(f)) = (data.as_object_mut(), fields) {
            d.extend(f);
        }
        SseEvent::default().event(kind).data(data.to_string())
    }

    fn response(&self, status: &str, output: Vec<Value>, used: Option<Used>) -> Value {
        json!({
            "id": self.id,
            "object": "response",
            "created_at": self.created,
            "status": status,
            "model": self.model,
            "output": output,
            "error": null,
            "incomplete_details": null,
            "store": false,
            "usage": used.map(usage),
        })
    }

    /// The `i`th part as an item, `status` its own.
    fn item(&self, i: usize, p: &Part, status: &str) -> Value {
        let id = &self.ids[i];
        let begun = status == "in_progress";
        match p {
            Part::Reasoning(t) => {
                let content = match begun {
                    true => json!([]),
                    false => json!([{"type": "reasoning_text", "text": t}]),
                };
                let mut v =
                    json!({"type": "reasoning", "id": id, "summary": [], "content": content});
                if self.sealed && !begun {
                    v["encrypted_content"] = sealed(t).into();
                }
                v
            }
            Part::Text(t) => {
                let content = if begun {
                    json!([])
                } else {
                    json!([text_part(t)])
                };
                json!({"type": "message", "id": id, "status": status, "role": "assistant",
                    "content": content})
            }
            Part::Call(c) => {
                let of = |n: &&String| {
                    let rest = c.name.strip_prefix(n.as_str());
                    rest.is_some_and(|r| r.starts_with(IN))
                };
                // The longest, where one's name begins another's.
                let namespace = self.namespaces.iter().filter(of).max_by_key(|n| n.len());
                let name = namespace.map_or(&c.name[..], |n| &c.name[n.len() + IN.len()..]);
                let arguments = if begun { "" } else { &c.arguments };
                let mut v = json!({"type": "function_call", "id": id, "status": status,
                    "call_id": format!("call_{id}"), "name": name, "arguments": arguments});
                if let Some(n) = namespace {
                    v["namespace"] = n.clone().into();
                }
                v
            }
        }
    }

    fn name(&mut self, p: &Part) {
        self.ids.push(response_id(match p {
            Part::Reasoning(_) => "rs",
            Part::Text(_) => "msg",
            Part::Call(_) => "fc",
        }));
    }

    /// The response ended, its last item cut short where the reply was.
    fn ended(&self, parts: &[Part], end: &End) -> (&'static str, Value) {
        let cut = end.finish == "length";
        let status = if cut { "incomplete" } else { "completed" };
        let last = parts.len().saturating_sub(1);
        let items = parts.iter().enumerate().map(|(i, p)| {
            let whole = !cut || i < last || matches!(p, Part::Call(_));
            self.item(i, p, if whole { "completed" } else { "incomplete" })
        });
        let mut r = self.response(status, items.collect(), Some(end.used));
        if cut {
            r["incomplete_details"] = json!({"reason": "max_output_tokens"});
        }
        (status, r)
    }
}

fn text_part(text: &str) -> Value {
    json!({"type": "output_text", "text": text, "annotations": []})
}

fn usage(used: Used) -> Value {
    json!({
        "input_tokens": used.prompt,
        "input_tokens_details": {"cached_tokens": used.cached},
        "output_tokens": used.completion,
        "output_tokens_details": {"reasoning_tokens": used.reasoning},
        "total_tokens": used.prompt + used.completion,
    })
}

impl Protocol for Responses {
    fn begin(&mut self, _: Used) -> Vec<SseEvent> {
        ["response.created", "response.in_progress"]
            .map(|kind| {
                let r = self.response("in_progress", Vec::new(), None);
                self.event(kind, json!({"response": r}))
            })
            .into()
    }

    fn change(&mut self, c: Change<'_>) -> Vec<SseEvent> {
        match c {
            Change::Open(i, p) => {
                self.name(p);
                let item = self.item(i, p, "in_progress");
                let mut out = vec![self.event(
                    "response.output_item.added",
                    json!({"output_index": i, "item": item}),
                )];
                let part = match p {
                    Part::Reasoning(_) => json!({"type": "reasoning_text", "text": ""}),
                    Part::Text(_) => text_part(""),
                    Part::Call(c) => {
                        let at = json!({"item_id": self.ids[i], "output_index": i,
                            "delta": c.arguments});
                        out.push(self.event("response.function_call_arguments.delta", at));
                        return out;
                    }
                };
                let at = json!({"item_id": self.ids[i], "output_index": i, "content_index": 0,
                    "part": part});
                out.push(self.event("response.content_part.added", at));
                out
            }
            Change::More(i, p, s) => {
                let at = json!({"item_id": self.ids[i], "output_index": i, "content_index": 0,
                    "delta": s});
                let kind = match p {
                    Part::Reasoning(_) => "response.reasoning_text.delta",
                    _ => "response.output_text.delta",
                };
                vec![self.event(kind, at)]
            }
            Change::Close(i, p) => {
                let at = json!({"item_id": self.ids[i], "output_index": i});
                let with = |extra: Value| {
                    let mut at = at.clone();
                    if let (Some(a), Value::Object(e)) = (at.as_object_mut(), extra) {
                        a.extend(e);
                    }
                    at
                };
                let (kind, text, part) = match p {
                    Part::Reasoning(t) => (
                        "response.reasoning_text.done",
                        t,
                        json!({"type": "reasoning_text", "text": t}),
                    ),
                    Part::Text(t) => ("response.output_text.done", t, text_part(t)),
                    Part::Call(c) => (
                        "response.function_call_arguments.done",
                        &c.arguments,
                        Value::Null,
                    ),
                };
                let mut out = Vec::new();
                if part.is_null() {
                    out.push(self.event(kind, with(json!({"arguments": text}))));
                } else {
                    out.push(self.event(kind, with(json!({"content_index": 0, "text": text}))));
                    let part = with(json!({"content_index": 0, "part": part}));
                    out.push(self.event("response.content_part.done", part));
                }
                let item = self.item(i, p, "completed");
                out.push(self.event(
                    "response.output_item.done",
                    json!({"output_index": i, "item": item}),
                ));
                out
            }
        }
    }

    fn end(&mut self, parts: &[Part], end: End) -> Vec<SseEvent> {
        let (status, r) = self.ended(parts, &end);
        vec![self.event(&format!("response.{status}"), json!({"response": r}))]
    }

    fn failed(&mut self, message: &str) -> Vec<SseEvent> {
        let mut r = self.response("failed", Vec::new(), None);
        r["error"] = json!({"code": "server_error", "message": message});
        vec![self.event("response.failed", json!({"response": r}))]
    }

    /// An event of the stream and not a comment: Codex's time for a silent stream counts events.
    fn idle() -> SseEvent {
        let data = json!({"type": "keepalive"});
        SseEvent::default()
            .event("keepalive")
            .data(data.to_string())
    }

    fn whole(&mut self, parts: &[Part], end: End) -> Value {
        parts.iter().for_each(|p| self.name(p));
        self.ended(parts, &end).1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::ToolCall;

    fn request(extra: Value) -> Request {
        let mut r = json!({"model": "m", "input": []});
        r.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value(r).unwrap()
    }

    fn told(namespaces: &[&str]) -> Responses {
        Responses {
            id: "resp".into(),
            model: "m".into(),
            created: 0,
            namespaces: namespaces.iter().map(|n| n.to_string()).collect(),
            sealed: true,
            ids: Vec::new(),
            sequence: 0,
        }
    }

    #[test]
    fn a_response_s_items_are_one_message() {
        let user = |t: &str| {
            json!({"type": "message", "role": "user",
            "content": [{"type": "input_text", "text": t}]})
        };
        let r = request(json!({
            "instructions": "Be brief.",
            "input": [
                {"type": "message", "role": "developer", "content": "Use tools."},
                user("Read a.txt"),
                {"type": "reasoning", "summary": [], "encrypted_content": sealed("Hm.")},
                {"type": "message", "role": "assistant",
                 "content": [{"type": "output_text", "text": "I'll look."}]},
                {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"},
                {"type": "function_call", "call_id": "c2", "namespace": "agents", "name": "wait",
                 "arguments": "{\"s\":1}"},
                {"type": "function_call_output", "call_id": "c1", "output": "hello"},
                {"type": "function_call_output", "call_id": "c2", "output": [
                    {"type": "input_text", "text": "done"}, {"type": "input_image"}]},
                {"type": "reasoning", "summary": [], "encrypted_content": "another's"},
                {"type": "message", "role": "assistant",
                 "content": [{"type": "output_text", "text": "It says hello."}]},
                user("Thanks"),
            ],
        }));
        let call = |id: &str, name: &str, arguments: &str| {
            json!({"id": id, "type": "function",
                "function": {"name": name, "arguments": arguments}})
        };
        assert_eq!(
            Value::from(conversation(&r).unwrap()),
            json!([
                {"role": "system", "content": "Be brief."},
                {"role": "system", "content": "Use tools."},
                {"role": "user", "content": "Read a.txt"},
                {"role": "assistant", "content": "I'll look.", "reasoning_content": "Hm.",
                 "tool_calls": [call("c1", "read", "{}"),
                                call("c2", "agents__wait", "{\"s\":1}")]},
                {"role": "tool", "tool_call_id": "c1", "content": "hello"},
                {"role": "tool", "tool_call_id": "c2",
                 "content": "done\n[an image not shown: this model is given text only]"},
                {"role": "assistant", "content": "It says hello."},
                {"role": "user", "content": "Thanks"},
            ])
        );
    }

    #[test]
    fn a_call_goes_back_to_its_namespace() {
        let r = request(json!({"tools": [
            {"type": "function", "name": "read", "strict": false, "parameters": {"type": "object"}},
            {"type": "namespace", "name": "agents", "tools": [
                {"type": "function", "name": "wait", "description": "Waits."}]},
            {"type": "web_search", "external_web_access": false},
        ]}));
        let (declared, namespaces) = tools(&r).unwrap();
        let names: Vec<_> = declared.iter().map(|t| &t["function"]["name"]).collect();
        assert_eq!(names, ["read", "agents__wait"]);
        assert_eq!(namespaces, ["agents"]);

        let mut told = told(&["agents"]);
        for (i, (given, namespace, name)) in [
            ("agents__wait", json!("agents"), "wait"),
            ("read", Value::Null, "read"),
            ("agentsmith", Value::Null, "agentsmith"),
        ]
        .into_iter()
        .enumerate()
        {
            let p = Part::Call(ToolCall {
                index: i,
                name: given.into(),
                arguments: "{}".into(),
            });
            told.name(&p);
            let item = told.item(i, &p, "completed");
            assert_eq!(
                (&item["namespace"], &item["name"]),
                (&namespace, &json!(name))
            );
        }
    }

    #[test]
    fn a_reply_cut_short_is_incomplete() {
        let parts = [Part::Reasoning("Hm.".into()), Part::Text("It".into())];
        let end = |finish| End {
            finish,
            stop: None,
            used: Used::default(),
        };
        let cut = told(&[]).whole(&parts, end("length"));
        assert_eq!(cut["status"], "incomplete");
        assert_eq!(cut["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(cut["output"][1]["status"], "incomplete");
        assert_eq!(cut["output"][0]["encrypted_content"], sealed("Hm."));
        let done = told(&[]).whole(&parts, end("stop"));
        assert_eq!(done["status"], "completed");
        assert_eq!(done["output"][1]["status"], "completed");
        assert_eq!(done["incomplete_details"], Value::Null);
    }

    #[test]
    fn what_is_not_served_is_refused_by_name() {
        let custom = json!({"tools": [{"type": "custom", "name": "apply_patch"}]});
        let e = tools(&request(custom)).unwrap_err();
        assert!(e.message.contains("custom"), "{}", e.message);
        for (input, why) in [
            (json!([]), "empty"),
            (json!(7), "string or a list"),
            (json!([{"type": "computer_call"}]), "computer_call"),
            (json!([{"role": "critic", "content": "Hi"}]), "critic"),
            (json!([{"role": "assistant", "content": "He"}]), "ends with"),
            (
                json!([{"type": "function_call_output", "output": "x"}]),
                "call_id",
            ),
        ] {
            let e = conversation(&request(json!({"input": input}))).unwrap_err();
            assert!(e.message.contains(why), "{}", e.message);
        }
    }
}
