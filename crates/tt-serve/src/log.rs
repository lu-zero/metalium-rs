//! What the server says of itself as it runs: `tracing`'s events on standard error ([`start`]), and
//! each HTTP request on its way ([`logged`]).
//!
//! The layer is the outermost there is, so that no answer goes unsaid: not one to a client without the
//! key, to a path that is not served, or to a request that came while the model was loading. What is
//! said by level:
//!
//! - `warn`: a request that was refused or failed, by whom, and [why](Why);
//! - `info`: how each reply ended ([`crate::watch`]), and the server's own start and stop;
//! - `debug`: each request as it comes, its text left out ([`outline`]), what was made of it, and each
//!   answer;
//! - `trace`: each request's body whole.
//!
//! Every line of a request has its number. Headers, and so keys, are never said, but for the client's
//! name of itself.

use std::fmt::Write;
use std::io::IsTerminal;
use std::net::SocketAddr;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use axum::body::{to_bytes, Body};
use axum::extract::{ConnectInfo, Request};
use axum::http::header::USER_AGENT;
use axum::http::StatusCode;
use axum::middleware::{from_fn, Next};
use axum::response::{IntoResponse, Response};
use axum::Router;
use serde_json::Value;
use tracing::level_filters::LevelFilter;
use tracing::{debug, enabled, error_span, trace, warn, Instrument, Level};
use tracing_subscriber::filter::Targets;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// Which events are said: `--log`.
#[derive(Clone, Debug)]
pub struct Filter(Targets);

impl Default for Filter {
    fn default() -> Self {
        Filter::level(LevelFilter::INFO)
    }
}

impl Filter {
    /// This crate's events from `level` up, and of the libraries under it no more than their warnings.
    fn level(level: LevelFilter) -> Self {
        let others = level.min(LevelFilter::WARN);
        let all = Targets::new().with_default(others);
        Filter(all.with_target("tt_serve", level))
    }
}

/// A filter that is neither a level nor a list of them by module.
#[derive(Debug, PartialEq, Eq)]
pub struct BadFilter(String);

impl std::fmt::Display for BadFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: off, error, warn, info, debug or trace, or levels by module (tt_serve::log=trace,hyper=debug)",
            self.0
        )
    }
}

impl std::error::Error for BadFilter {}

impl FromStr for Filter {
    type Err = BadFilter;

    fn from_str(s: &str) -> Result<Self, BadFilter> {
        // An empty one would be read as `error`.
        let level = |s: &str| s.parse::<LevelFilter>().ok().filter(|_| !s.is_empty());
        if let Some(level) = level(s) {
            return Ok(Filter::level(level));
        }
        // A word alone would be taken as a module's name, and a level misspelt would say nothing.
        let known = |part: &str| part.contains('=') || level(part).is_some();
        let all = s.split(',').all(|part| known(part.trim()));
        let targets = s.parse().ok().filter(|_| all);
        targets.map(Filter).ok_or_else(|| BadFilter(s.to_owned()))
    }
}

/// Say what `filter` lets through on standard error from here on. A second start changes nothing.
pub fn start(filter: Filter) {
    let lines = tracing_subscriber::fmt::layer()
        .with_writer(std::io::stderr)
        .with_ansi(std::io::stderr().is_terminal());
    let log = tracing_subscriber::registry().with(filter.0).with(lines);
    // Only fails where there is a log already.
    let _ = log.try_init();
}

/// Why a request was refused or failed, left in the answer's extensions for the log.
#[derive(Clone, Debug)]
pub(crate) struct Why(pub String);

impl Why {
    /// `answer`, with this for the log.
    pub(crate) fn of(self, mut answer: Response) -> Response {
        answer.extensions_mut().insert(self);
        answer
    }
}

/// The longest reason said: one may quote what a client sent.
const LONGEST_WHY: usize = 1_000;

/// `s` as part of one line, no longer than `most` characters.
fn line(s: &str, most: usize) -> String {
    let plain = |c: char| if c.is_control() { ' ' } else { c };
    let mut out: String = s.chars().take(most).map(plain).collect();
    if s.chars().nth(most).is_some() {
        out.push('…');
    }
    out
}

/// `routes`, each request to them said as the module's head has it.
pub fn logged(routes: Router) -> Router {
    let count = Arc::new(AtomicU64::new(1));
    routes.layer(from_fn(move |r: Request, next: Next| {
        // Said whatever else is not: a warning without its number cannot be told from another's.
        let span = error_span!("request", n = count.fetch_add(1, Ordering::Relaxed));
        answered(r, next).instrument(span)
    }))
}

async fn answered(r: Request, next: Next) -> Response {
    let begun = Instant::now();
    let asked = asked(&r);
    // Asked again and again by whoever keeps the server; that it is still loading is no refusal.
    let health = r.uri().path() == "/health";
    let r = match enabled!(Level::DEBUG) {
        true => match said(r, &asked).await {
            Ok(r) => r,
            Err(answer) => return *answer,
        },
        false => r,
    };
    let answer = next.run(r).await;
    let status = answer.status();
    let secs = begun.elapsed().as_secs_f64();
    if health || !(status.is_client_error() || status.is_server_error()) {
        debug!("{asked}: {status} after {secs:.3} s");
        return answer;
    }
    let how = match status {
        StatusCode::INTERNAL_SERVER_ERROR | StatusCode::BAD_GATEWAY => "failed",
        _ => "refused",
    };
    match answer.extensions().get::<Why>() {
        Some(Why(why)) => warn!("{how}: {asked}: {status}: {}", line(why, LONGEST_WHY)),
        None => warn!("{how}: {asked}: {status}"),
    }
    answer
}

/// What was asked, and by whom: `POST /v1/messages from 10.0.0.2:51234 (Zed/1.33.0)`.
fn asked(r: &Request) -> String {
    let mut out = format!("{} {}", r.method(), r.uri().path());
    if let Some(ConnectInfo(from)) = r.extensions().get::<ConnectInfo<SocketAddr>>() {
        let _ = write!(out, " from {from}");
    }
    let agent = r.headers().get(USER_AGENT).and_then(|v| v.to_str().ok());
    if let Some(agent) = agent {
        let _ = write!(out, " ({})", line(agent, 100));
    }
    out
}

/// Say what `r` holds, and give it back with its body read; the answer where that cannot be.
async fn said(r: Request, asked: &str) -> Result<Request, Box<Response>> {
    let (head, body) = r.into_parts();
    // The routes have a limit of their own, and say so; this one is only so as to have one.
    let body = to_bytes(body, 1 << 30).await.map_err(|e| {
        warn!("refused: {asked}: its body could not be read: {e}");
        Box::new(StatusCode::BAD_REQUEST.into_response())
    })?;
    if body.is_empty() {
        debug!("{asked}");
    } else {
        debug!("{asked}: {} bytes: {}", body.len(), outline(&body));
        trace!("{}", line(&String::from_utf8_lossy(&body), usize::MAX));
    }
    Ok(Request::from_parts(head, Body::from(body)))
}

/// The fields whose texts say how a request is made, and nothing of what it is about.
const NAMES: [&str; 11] = [
    "model",
    "role",
    "type",
    "name",
    "tool_choice",
    "reasoning_effort",
    "effort",
    "service_tier",
    "status",
    "verbosity",
    "phase",
];

/// The fields whose own fields are a client's, and long.
const CLOSED: [&str; 6] = [
    "parameters",
    "input_schema",
    "schema",
    "arguments",
    "input",
    "metadata",
];

/// How a request's body is made up, with none of its text: each text by its length, a tool's schema
/// and a call's arguments not at all, and of a long list only the ends.
fn outline(body: &[u8]) -> String {
    match serde_json::from_slice::<Value>(body) {
        Ok(v) => {
            let mut out = String::new();
            write_outline(&mut out, "", &v);
            out
        }
        Err(e) => format!("not JSON: {e}"),
    }
}

/// How many of a long list's first and last are written.
const ENDS: [usize; 2] = [4, 12];

fn write_outline(out: &mut String, field: &str, v: &Value) {
    match v {
        Value::String(s) if NAMES.contains(&field) => {
            let _ = write!(out, "\"{}\"", line(s, 100));
        }
        Value::String(s) => {
            let _ = write!(out, "<{} chars>", s.chars().count());
        }
        // Responses' `input` is its conversation, a list; Messages' is a call's arguments.
        Value::Object(o) if CLOSED.contains(&field) => {
            let _ = write!(out, "{{{} fields}}", o.len());
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (name, v)) in o.iter().enumerate() {
                out.push_str(if i > 0 { ", " } else { "" });
                let _ = write!(out, "{}: ", line(name, 100));
                write_outline(out, name, v);
            }
            out.push('}');
        }
        Value::Array(a) => {
            let [first, last] = ENDS;
            let left_out = first..a.len().saturating_sub(last).max(first);
            out.push('[');
            for (i, v) in a.iter().enumerate() {
                if left_out.contains(&i) {
                    if i == left_out.start {
                        let _ = write!(out, ", .. {} more ..", left_out.len());
                    }
                    continue;
                }
                out.push_str(if i > 0 { ", " } else { "" });
                write_outline(out, "", v);
            }
            out.push(']');
        }
        plain => {
            let _ = write!(out, "{plain}");
        }
    }
}

#[cfg(test)]
mod tests;
