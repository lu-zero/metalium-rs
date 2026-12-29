//! What the endpoints take in common, read and checked: a request's generation settings, its tools
//! and format, its messages.

use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::http::StatusCode;
use serde::Deserialize;
use serde_json::{json, Value};
use tracing::warn;
use tt_models::generate::{check_sampler, Sampler};

use super::{ApiError, AppState};
use crate::grammar::{Choice, Rules};
use crate::stuck::Circle;

/// `stop`: a string or a list of them.
#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum StopField {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
pub(super) struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// What the endpoints take in common.
#[derive(Default, Deserialize)]
pub(super) struct Common {
    pub(super) model: String,
    #[serde(default)]
    pub(super) stream: bool,
    pub(super) stream_options: Option<StreamOptions>,
    pub(super) max_tokens: Option<usize>,
    pub(super) max_completion_tokens: Option<usize>,
    pub(super) temperature: Option<f32>,
    pub(super) top_p: Option<f32>,
    /// Not OpenAI's: how many of the most likely tokens a draw is among (at most 512).
    pub(super) top_k: Option<usize>,
    pub(super) seed: Option<u64>,
    pub(super) stop: Option<StopField>,
    pub(super) n: Option<usize>,
    pub(super) logprobs: Option<Value>,
    pub(super) top_logprobs: Option<Value>,
    pub(super) presence_penalty: Option<f32>,
    pub(super) frequency_penalty: Option<f32>,
    /// Not OpenAI's, as `min_p`.
    pub(super) repetition_penalty: Option<f32>,
    pub(super) min_p: Option<f32>,
}

/// A request's body, or why it could not be read.
pub(super) type Body = Result<Bytes, BytesRejection>;

pub(super) fn parse<T: for<'de> Deserialize<'de>>(body: Body) -> Result<T, ApiError> {
    let body = body.map_err(|e| ApiError {
        status: e.status(),
        ..ApiError::invalid(format!("the request body: {}", e.body_text()))
    })?;
    serde_json::from_slice(&body).map_err(|e| ApiError::invalid(format!("the request body: {e}")))
}

/// A request's generation settings, checked.
pub(super) struct Settings {
    /// As OpenAI's API has it: what is not given is 1.0, or keeps every token.
    pub(super) sampler: Sampler,
    /// Which of the sampler's settings the request gave: temperature, `top_p`, `top_k`.
    pub(super) given: [bool; 3],
    pub(super) max_tokens: usize,
    pub(super) stops: Vec<String>,
    pub(super) stream: bool,
    pub(super) include_usage: bool,
    /// The tools declared to the model, whose calls are read.
    pub(super) tools: Vec<Value>,
    /// Whether the reply has to call.
    pub(super) choice: Choice,
    /// The JSON schema of the reply's text.
    pub(super) format: Option<Value>,
    /// The reply ends at its first call.
    pub(super) one_call: bool,
    /// The calls the conversation ends in, made again and again.
    pub(super) circle: Option<Circle>,
}

impl Common {
    pub(super) fn settings(
        &self,
        state: &AppState,
        default_max_tokens: usize,
    ) -> Result<Settings, ApiError> {
        if self.model != state.model {
            return Err(ApiError {
                status: StatusCode::NOT_FOUND,
                kind: "invalid_request_error",
                code: Some("model_not_found"),
                param: Some("model"),
                message: format!(
                    "the model `{}` is not served here; this server serves `{}`",
                    self.model, state.model
                ),
            });
        }
        if self.n.is_some_and(|n| n != 1) {
            return Err(ApiError::unsupported("n", "one choice a request (n = 1)"));
        }
        if self
            .logprobs
            .as_ref()
            .is_some_and(|v| *v != Value::Bool(false) && !v.is_null())
            || self.top_logprobs.as_ref().is_some_and(|v| !v.is_null())
        {
            return Err(ApiError::unsupported(
                "logprobs",
                "log probabilities are not served yet",
            ));
        }
        // Clients send these at the value that changes nothing.
        for (name, value, neutral) in [
            ("presence_penalty", self.presence_penalty, 0.0),
            ("frequency_penalty", self.frequency_penalty, 0.0),
            ("repetition_penalty", self.repetition_penalty, 1.0),
            ("min_p", self.min_p, 0.0),
        ] {
            if let Some(v) = value.filter(|&v| v != neutral) {
                return Err(ApiError::unsupported(
                    name,
                    format!("{name} of {v} is not served: only {neutral}, which changes nothing"),
                ));
            }
        }
        let temperature = self.temperature.unwrap_or(1.0);
        let sampler = if temperature == 0.0 {
            Sampler::Greedy
        } else {
            Sampler::Sample {
                temperature,
                top_k: self.top_k,
                top_p: self.top_p.filter(|&p| p < 1.0),
                seed: self.seed.unwrap_or_else(|| {
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map_or(0, |d| d.as_nanos() as u64)
                }),
            }
        };
        // `top_p` of exactly 1 keeps everything, as does no `top_p`; others are checked.
        if let Some(p) = self.top_p {
            if !(p > 0.0 && p <= 1.0) {
                return Err(ApiError::invalid(format!("top_p of {p}: in (0, 1]")));
            }
        }
        check_sampler(&sampler).map_err(|e| ApiError::invalid(e.to_string()))?;
        let max_tokens = self
            .max_completion_tokens
            .or(self.max_tokens)
            .unwrap_or(default_max_tokens);
        if max_tokens == 0 {
            return Err(ApiError::invalid("max_tokens is at least 1"));
        }
        let stops = match &self.stop {
            None => Vec::new(),
            Some(StopField::One(s)) => vec![s.clone()],
            Some(StopField::Many(v)) => v.clone(),
        };
        Ok(Settings {
            sampler,
            given: [
                self.temperature.is_some(),
                self.top_p.is_some(),
                self.top_k.is_some(),
            ],
            max_tokens,
            stops,
            stream: self.stream,
            include_usage: self
                .stream_options
                .as_ref()
                .is_some_and(|o| o.include_usage),
            tools: Vec::new(),
            choice: Choice::Auto,
            format: None,
            one_call: false,
            circle: None,
        })
    }
}

/// OpenAI's `tool_choice`, `None` where no tool may be called; `named` reads a function's name in it.
pub(super) fn tool_choice(
    given: Option<&Value>,
    named: impl Fn(&Value) -> Option<String>,
) -> Result<Option<Choice>, ApiError> {
    let Some(c) = given.filter(|c| !c.is_null()) else {
        return Ok(Some(Choice::Auto));
    };
    match c.as_str() {
        Some("auto") => Ok(Some(Choice::Auto)),
        Some("none") => Ok(None),
        Some("required") => Ok(Some(Choice::Required)),
        _ if c["type"] == "function" => named(c)
            .map(|n| Some(Choice::Named(n)))
            .ok_or_else(|| ApiError::invalid("a tool_choice of a function has its name")),
        _ => Err(ApiError::unsupported(
            "tool_choice",
            format!("tool_choice {c}: \"auto\", \"none\", \"required\" or a function by name"),
        )),
    }
}

/// The JSON schema that an output's format asks for, `schema` being where it has one.
pub(super) fn json_format(
    param: &'static str,
    format: Option<&Value>,
    schema: impl Fn(&Value) -> &Value,
) -> Result<Option<Value>, ApiError> {
    let Some(f) = format.filter(|f| !f.is_null()) else {
        return Ok(None);
    };
    match f["type"].as_str() {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({"type": "object"}))),
        Some("json_schema") if schema(f).is_object() => Ok(Some(schema(f).clone())),
        Some("json_schema") => Err(ApiError::invalid(format!(
            "{param} of type json_schema has a schema"
        ))),
        _ => Err(ApiError::unsupported(
            param,
            format!(
                "a {param} of type {}: text, json_object or json_schema",
                f["type"]
            ),
        )),
    }
}

impl Settings {
    /// What the reply after `prompt` is held to: valid calls where it has tools, a call where it must make
    /// one, JSON where that was asked for. `None` where nothing was asked that the engine cannot promise.
    pub(super) fn rules(
        &self,
        state: &AppState,
        prompt: &[u32],
    ) -> Result<Option<Rules>, ApiError> {
        let must = self.choice != Choice::Auto;
        let param = match must {
            true => "tool_choice",
            false => "response_format",
        };
        let asked = must || self.format.is_some();
        if self.tools.is_empty() && !asked {
            return Ok(None);
        }
        let made = state.text.grammars().filter(|_| state.chooses_again);
        let made = match made {
            None if asked => {
                return Err(ApiError::unsupported(
                    param,
                    "a reply of this model cannot be held to a call or a format",
                ))
            }
            None => return Ok(None),
            Some(g) => g.map_err(|e| ApiError::server(e.to_string()))?,
        };
        // One function by name is one call of it.
        let one = self.one_call || matches!(self.choice, Choice::Named(_));
        let reasoning = state.text.reply(prompt).in_reasoning();
        let format = self.format.as_ref();
        match made.rules(&self.tools, &self.choice, one, reasoning, format) {
            Ok(rules) => Ok(Some(rules)),
            Err(e) if asked || self.strict() => Err(ApiError {
                param: Some(if asked { param } else { "tools" }),
                ..ApiError::invalid(e.to_string())
            }),
            Err(e) => {
                warn!("the reply's calls are not held to its tools: {e}");
                Ok(None)
            }
        }
    }

    fn strict(&self) -> bool {
        self.tools.iter().any(|t| t["function"]["strict"] == true)
    }

    /// What the request does not say of its sampler as the model's makers suggest it for `prompt`.
    pub(super) fn suggest(&mut self, state: &AppState, prompt: &[u32]) {
        let s = state.text.suggested(prompt);
        if let Sampler::Sample {
            temperature,
            top_k,
            top_p,
            ..
        } = &mut self.sampler
        {
            let [t, p, k] = self.given;
            if let Some(v) = s.temperature.filter(|&v| !t && v > 0.0) {
                *temperature = v;
            }
            if let Some(v) = s.top_p.filter(|&v| !p && v > 0.0 && v < 1.0) {
                *top_p = Some(v);
            }
            if let Some(v) = s.top_k.filter(|&v| !k && v > 0) {
                *top_k = Some(v);
            }
        }
    }
}

/// Message content as a template reads it: a list of text parts joined into one string (each
/// template here takes a string); images and audio refused.
pub(super) fn normalized(messages: &[Value]) -> Result<Vec<Value>, ApiError> {
    messages
        .iter()
        .map(|m| {
            let mut m = m.clone();
            let Some(obj) = m.as_object_mut() else {
                return Err(ApiError::invalid("a message is an object"));
            };
            if !obj.get("role").is_some_and(Value::is_string) {
                return Err(ApiError::invalid("a message has a `role`"));
            }
            if let Some(Value::Array(parts)) = obj.get("content") {
                let mut text = String::new();
                for p in parts {
                    match (p.get("type").and_then(Value::as_str), p.get("text")) {
                        (Some("text"), Some(Value::String(t))) => text.push_str(t),
                        (kind, _) => {
                            return Err(ApiError::unsupported(
                                "messages",
                                format!(
                                    "a content part of type {}: only text is served",
                                    kind.unwrap_or("(none)")
                                ),
                            ))
                        }
                    }
                }
                obj.insert("content".into(), Value::String(text));
            }
            Ok(m)
        })
        .collect()
}
