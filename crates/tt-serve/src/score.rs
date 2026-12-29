//! How well a model did as an agent, reply by reply, by what can be checked without a judge: did it end,
//! did it call tools that were declared with the arguments their schemas ask for, did it leave its own markup
//! in the text or make the call it had just made ([`score`]). Of a recorded reply or a new one, in any of
//! the three protocols.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpStream;

use serde_json::{json, Value};

/// The status and body of the server at `at` for `request` to `path`.
pub fn ask(
    at: &str,
    path: &str,
    request: &Value,
    key: Option<&str>,
) -> std::io::Result<(u16, String)> {
    let body = request.to_string();
    let key = key.map_or(String::new(), |k| format!("authorization: Bearer {k}\r\n"));
    let mut s = TcpStream::connect(at)?;
    let head = format!(
        "POST {path} HTTP/1.0\r\nhost: {at}\r\ncontent-type: application/json\r\n{key}\
         content-length: {}\r\n\r\n",
        body.len()
    );
    let mut reply = Vec::new();
    s.write_all(head.as_bytes())?;
    s.write_all(body.as_bytes())?;
    s.read_to_end(&mut reply)?;
    let reply = String::from_utf8_lossy(&reply);
    let no_http = || std::io::Error::new(std::io::ErrorKind::InvalidData, "no HTTP reply");
    let (head, body) = reply.split_once("\r\n\r\n").ok_or_else(no_http)?;
    let status = head.split(' ').nth(1).and_then(|s| s.parse().ok());
    Ok((status.ok_or_else(no_http)?, body.to_owned()))
}

/// A reply, whichever protocol it came in.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Turn {
    pub text: String,
    /// Names and arguments; those that are not JSON are a string.
    pub calls: Vec<(String, Value)>,
    /// It came to its own end, not to a limit.
    pub ended: bool,
    pub tokens: u64,
}

fn events(body: &str) -> impl Iterator<Item = Value> + '_ {
    let data = body.lines().filter_map(|l| l.strip_prefix("data: "));
    data.filter_map(|d| serde_json::from_str(d).ok())
}

fn arguments(s: &str) -> Value {
    serde_json::from_str(s).unwrap_or_else(|_| s.into())
}

fn text(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}

fn list(v: &Value) -> impl Iterator<Item = &Value> {
    v.as_array().into_iter().flatten()
}

impl Turn {
    /// Whether `path` is one of the protocols a [`Turn`] is read of.
    pub fn served(path: &str) -> bool {
        let of = ["/v1/chat/completions", "/v1/responses", "/v1/messages"];
        of.contains(&path)
    }

    /// The reply in `body`, of a request to `path`; `None` where there is none in it, or only a part.
    pub fn read(path: &str, body: &str) -> Option<Turn> {
        let whole: Option<Value> = serde_json::from_str(body).ok();
        match path {
            "/v1/chat/completions" => Turn::chat(whole, body),
            "/v1/responses" => {
                let last = |v: &Value| {
                    v["type"].as_str().is_some_and(|t| t != "response.created")
                        && matches!(text(&v["response"]["status"]), "completed" | "incomplete")
                };
                Turn::response(
                    &whole.or_else(|| events(body).find(last).map(|mut v| v["response"].take()))?,
                )
            }
            "/v1/messages" => Turn::message(whole, body),
            _ => None,
        }
    }

    fn chat(whole: Option<Value>, body: &str) -> Option<Turn> {
        let mut t = Turn::default();
        let mut calls: Vec<(String, String)> = Vec::new();
        let mut finish = None;
        let mut take = |choice: &Value, usage: &Value, part: &str| {
            t.text.push_str(text(&choice[part]["content"]));
            for c in list(&choice[part]["tool_calls"]) {
                let f = &c["function"];
                match f["name"].as_str() {
                    Some(name) => calls.push((name.into(), text(&f["arguments"]).into())),
                    None => calls.last_mut()?.1.push_str(text(&f["arguments"])),
                }
            }
            if let Some(f) = choice["finish_reason"].as_str() {
                finish = Some(f != "length");
            }
            t.tokens = usage["completion_tokens"].as_u64().unwrap_or(t.tokens);
            Some(())
        };
        match &whole {
            Some(v) => take(&v["choices"][0], &v["usage"], "message")?,
            None => events(body).try_for_each(|v| take(&v["choices"][0], &v["usage"], "delta"))?,
        }
        t.ended = finish?;
        t.calls = calls.into_iter().map(|(n, a)| (n, arguments(&a))).collect();
        Some(t)
    }

    fn response(r: &Value) -> Option<Turn> {
        let mut t = Turn {
            ended: r["status"].as_str()? == "completed",
            tokens: r["usage"]["output_tokens"].as_u64().unwrap_or(0),
            ..Turn::default()
        };
        for item in list(&r["output"]) {
            match text(&item["type"]) {
                "message" => list(&item["content"]).for_each(|p| t.text += text(&p["text"])),
                "function_call" => {
                    let name = text(&item["name"]);
                    let name = match item["namespace"].as_str() {
                        Some(n) => format!("{n}.{name}"),
                        None => name.into(),
                    };
                    t.calls.push((name, arguments(text(&item["arguments"]))));
                }
                _ => {}
            }
        }
        Some(t)
    }

    fn message(whole: Option<Value>, body: &str) -> Option<Turn> {
        let mut t = Turn::default();
        if let Some(v) = whole {
            for b in list(&v["content"]) {
                match text(&b["type"]) {
                    "text" => t.text += text(&b["text"]),
                    "tool_use" => t.calls.push((text(&b["name"]).into(), b["input"].clone())),
                    _ => {}
                }
            }
            t.ended = v["stop_reason"].as_str()? != "max_tokens";
            t.tokens = v["usage"]["output_tokens"].as_u64().unwrap_or(0);
            return Some(t);
        }
        let (mut calls, mut finish) = (Vec::<(String, String)>::new(), None);
        for v in events(body) {
            let (block, delta) = (&v["content_block"], &v["delta"]);
            if block["type"] == "tool_use" {
                calls.push((text(&block["name"]).into(), String::new()));
            }
            t.text += text(&delta["text"]);
            if let Some(more) = delta["partial_json"].as_str() {
                calls.last_mut()?.1.push_str(more);
            }
            if let Some(reason) = delta["stop_reason"].as_str() {
                finish = Some(reason != "max_tokens");
                t.tokens = v["usage"]["output_tokens"].as_u64().unwrap_or(0);
            }
        }
        t.ended = finish?;
        t.calls = calls.into_iter().map(|(n, a)| (n, arguments(&a))).collect();
        Some(t)
    }
}

/// The tools `request` declares, by the name a call gives them, with their schemas.
fn declared(request: &Value) -> BTreeMap<String, Value> {
    let mut out = BTreeMap::new();
    for t in list(&request["tools"]) {
        // Chat Completions' in `function`, Responses' as it is, Messages' schema by another name.
        let f = if t["function"].is_object() {
            &t["function"]
        } else {
            t
        };
        for inner in list(&t["tools"]) {
            let name = format!("{}.{}", text(&t["name"]), text(&inner["name"]));
            out.insert(name, inner["parameters"].clone());
        }
        let schema = f.get("parameters").or_else(|| f.get("input_schema"));
        if let (Some(n), Some(s)) = (f["name"].as_str(), schema) {
            out.insert(n.into(), s.clone());
        }
    }
    out
}

/// The calls the assistant made last in `request`'s conversation.
fn made(request: &Value) -> Vec<(String, Value)> {
    let mut last = Vec::new();
    for m in list(&request["messages"]).chain(list(&request["input"])) {
        let mut calls: Vec<(String, Value)> = Vec::new();
        for c in list(&m["tool_calls"]) {
            let f = &c["function"];
            calls.push((text(&f["name"]).into(), arguments(text(&f["arguments"]))));
        }
        for b in list(&m["content"]).filter(|b| b["type"] == "tool_use") {
            calls.push((text(&b["name"]).into(), b["input"].clone()));
        }
        if m["type"] == "function_call" {
            let name = text(&m["name"]);
            let name = m["namespace"]
                .as_str()
                .map_or(name.into(), |n| format!("{n}.{name}"));
            calls.push((name, arguments(text(&m["arguments"]))));
        }
        if !calls.is_empty() {
            last = calls;
        }
    }
    last
}

/// Why `v` is not what `schema` asks for; of JSON Schema, what tools use: `type`, `enum`, `required`,
/// `properties`, `items`, `additionalProperties: false`. What is not understood is let pass.
pub fn misfit(v: &Value, schema: &Value, at: &str) -> Option<String> {
    let is = |t: &str| match t {
        "object" => v.is_object(),
        "array" => v.is_array(),
        "string" => v.is_string(),
        "boolean" => v.is_boolean(),
        "null" => v.is_null(),
        "number" => v.is_number(),
        "integer" => v.as_f64().is_some_and(|x| x.fract() == 0.0),
        _ => true,
    };
    let types: Vec<&str> = match &schema["type"] {
        Value::String(t) => vec![t],
        t => list(t).filter_map(Value::as_str).collect(),
    };
    if !types.is_empty() && !types.iter().any(|t| is(t)) {
        return Some(format!("{at} is not of type {}", types.join(" or ")));
    }
    if schema["enum"].is_array() && !list(&schema["enum"]).any(|e| e == v) {
        return Some(format!("{at} is none of its values"));
    }
    if let Some(o) = v.as_object() {
        let mut required = list(&schema["required"]).filter_map(Value::as_str);
        if let Some(k) = required.find(|k| !o.contains_key(*k)) {
            return Some(format!("{at} lacks {k}"));
        }
        for (k, v) in o {
            match schema["properties"].get(k) {
                Some(s) => {
                    if let Some(why) = misfit(v, s, &format!("{at}.{k}")) {
                        return Some(why);
                    }
                }
                None if schema["additionalProperties"] == false => {
                    return Some(format!("{at} has no {k}"))
                }
                None => {}
            }
        }
    }
    let mut items = list(v).enumerate();
    items.find_map(|(i, v)| misfit(v, &schema["items"], &format!("{at}[{i}]")))
}

/// Markup of the served models that has no place in a text.
const MARKUP: [&str; 6] = [
    "<tool_call>",
    "</tool_call>",
    "<|im_start|>",
    "<|message|>",
    "<|content_",
    "</think>",
];

/// What is wrong with `turn`, a reply to `request`; nothing, of a good one. `None` is a reply that failed or
/// was cut off.
pub fn score(request: &Value, turn: Option<&Turn>) -> Vec<String> {
    let Some(t) = turn else {
        return vec!["no reply".into()];
    };
    let mut out = Vec::new();
    if !t.ended {
        out.push("cut at its limit".into());
    }
    if t.text.trim().is_empty() && t.calls.is_empty() {
        out.push("empty".into());
    }
    if let Some(m) = MARKUP.iter().find(|m| t.text.contains(**m)) {
        out.push(format!("markup in the text: {m}"));
    }
    let tools = declared(request);
    for (name, arguments) in &t.calls {
        match tools.get(name) {
            None => out.push(format!("unknown tool: {name}")),
            Some(schema) => out
                .extend(misfit(arguments, schema, name).map(|why| format!("bad arguments: {why}"))),
        }
    }
    if !t.calls.is_empty() && t.calls == made(request) {
        out.push("the same calls again".into());
    }
    out
}

/// `request` as it is sent again: whole, and by the most likely tokens if `greedy`.
pub fn again(request: &Value, model: Option<&str>, greedy: bool) -> Value {
    let mut r = request.clone();
    r["stream"] = false.into();
    if let Some(o) = r.as_object_mut() {
        o.remove("stream_options");
    }
    if let Some(m) = model {
        r["model"] = m.into();
    }
    if greedy {
        r["temperature"] = json!(0);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema() -> Value {
        json!({"type": "object", "required": ["path"], "additionalProperties": false, "properties": {
            "path": {"type": "string"}, "lines": {"type": "array", "items": {"type": "integer"}},
            "mode": {"type": ["string", "null"], "enum": ["r", "w", null]}}})
    }

    #[test]
    fn arguments_are_held_to_their_schema() {
        for (v, why) in [
            (json!({"path": "a", "lines": [1, 2.0], "mode": null}), None),
            (json!({"lines": []}), Some("lacks path")),
            (json!({"path": 1}), Some("path is not of type string")),
            (json!({"path": "a", "lines": [1, "2"]}), Some("lines[1]")),
            (json!({"path": "a", "mode": "x"}), Some("mode is none")),
            (json!({"path": "a", "file": "b"}), Some("has no file")),
            (json!("{\"path\":"), Some("not of type object")),
        ] {
            let got = misfit(&v, &schema(), "f");
            match why {
                None => assert_eq!(got, None),
                Some(why) => assert!(got.as_ref().is_some_and(|g| g.contains(why)), "{got:?}"),
            }
        }
    }

    #[test]
    fn what_is_wrong_with_a_reply_is_said() {
        let request = json!({
            "tools": [{"name": "read", "input_schema": schema()}],
            "messages": [
                {"role": "user", "content": "Look"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "1", "name": "read", "input": {"path": "a"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1"}]},
            ],
        });
        let turn = |text: &str, calls: &[(&str, Value)]| Turn {
            text: text.into(),
            calls: calls
                .iter()
                .map(|(n, a)| (n.to_string(), a.clone()))
                .collect(),
            ended: true,
            tokens: 1,
        };
        let of = |t: Turn| score(&request, Some(&t)).join("; ");
        assert_eq!(of(turn("Done.", &[])), "");
        assert_eq!(of(turn("", &[("read", json!({"path": "b"}))])), "");
        assert_eq!(of(turn(" ", &[])), "empty");
        assert_eq!(
            of(turn("", &[("read", json!({"path": "a"}))])),
            "the same calls again"
        );
        assert_eq!(of(turn("", &[("write", json!({}))])), "unknown tool: write");
        assert!(of(turn("", &[("read", json!({}))])).contains("bad arguments"));
        assert!(of(turn("<tool_call>{", &[])).contains("markup"));
        let cut = Turn {
            ended: false,
            ..turn("a", &[])
        };
        assert_eq!(of(cut), "cut at its limit");
        assert_eq!(score(&request, None), ["no reply"]);
    }

    #[test]
    fn a_stream_cut_off_is_no_reply() {
        let begun =
            "data: {\"choices\":[{\"delta\":{\"content\":\"He\"},\"finish_reason\":null}]}\n";
        assert_eq!(Turn::read("/v1/chat/completions", begun), None);
        let begun =
            "data: {\"type\":\"response.in_progress\",\"response\":{\"status\":\"in_progress\"}}\n";
        assert_eq!(Turn::read("/v1/responses", begun), None);
        assert_eq!(
            Turn::read("/v1/messages", "data: {\"type\":\"ping\"}\n"),
            None
        );
    }
}
