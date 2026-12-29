//! OpenAI's HTTP API over the engine: `/v1/models`, `/v1/chat/completions`, `/v1/completions`,
//! each streamed as server-sent events when asked.
//!
//! What is not served is refused by name (HTTP 400), never ignored: more than one choice (`n`),
//! log probabilities, penalties and `min_p` other than their neutral values, `echo`, `suffix`,
//! `best_of`, a prompt of several strings; and, for a model whose replies cannot be held to a
//! grammar, a `tool_choice` that forces a call and JSON modes.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};

use crate::engine::Job;
use crate::stop::Stop;
use crate::text::Text;
use crate::watch::Watch;

mod completions;
mod error;
mod listen;
mod messages;
mod progress;
mod reply;
mod request;
mod responses;

pub use error::ApiError;
pub use listen::{open, serve, Open};

use completions::{chat_completions, completions};

/// What the handlers share.
pub struct AppState {
    /// The served model's name (`model` in requests and responses).
    pub model: String,
    pub text: Text,
    /// The engine's queue.
    pub jobs: mpsc::Sender<Job>,
    /// The engine's cache positions: a prompt and its reply fit in them.
    pub max_len: usize,
    /// The engine can hold a reply to its tools' schemas, or to one of its own ([`Rules`](crate::grammar::Rules)).
    pub chooses_again: bool,
    pub created: u64,
    pub watch: Watch,
    /// The server's end: no request is taken from [`Phase::Stopping`](crate::stop::Phase::Stopping)
    /// on, and none goes on past [`Phase::Cut`](crate::stop::Phase::Cut).
    pub stop: Stop,
}

/// Bytes of a request's body a position of the context: a token's text is a few, six times as many
/// where a client escapes it (`\u0434`).
const BODY_BYTES_A_TOKEN: usize = 64;

/// The server's routes over `state`.
pub fn router(state: Arc<AppState>) -> Router {
    let body = DefaultBodyLimit::max((1 << 20) + state.max_len * BODY_BYTES_A_TOKEN);
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/responses", post(responses::create))
        .route("/v1/messages", post(messages::create))
        .route("/v1/messages/count_tokens", post(messages::count_tokens))
        .fallback(no_route)
        .method_not_allowed_fallback(no_method)
        .layer(body)
        .with_state(state)
}

/// A path that is not served, most often for want of the `/v1` in a client's base URL.
async fn no_route(uri: Uri) -> ApiError {
    ApiError {
        status: StatusCode::NOT_FOUND,
        code: Some("unknown_url"),
        ..ApiError::invalid(format!(
            "there is no {} here: OpenAI's clients take the base URL with its /v1, Anthropic's without",
            uri.path()
        ))
    }
}

async fn no_method(method: Method, uri: Uri) -> ApiError {
    ApiError {
        status: StatusCode::METHOD_NOT_ALLOWED,
        code: Some("method_not_allowed"),
        ..ApiError::invalid(format!("{} does not take a {method}", uri.path()))
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// A response id: unique within the process, and across restarts by its time.
fn response_id(prefix: &str) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    format!(
        "{prefix}-{nanos:x}{:04x}",
        NEXT.fetch_add(1, Ordering::Relaxed) & 0xffff
    )
}

async fn health() -> &'static str {
    "ok"
}

async fn metrics(State(s): State<Arc<AppState>>) -> Response {
    let kind = [(CONTENT_TYPE, "text/plain; version=0.0.4")];
    (kind, s.watch.metrics()).into_response()
}

async fn models(State(s): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": s.model,
            "object": "model",
            "created": s.created,
            "owned_by": "tt-serve",
            "max_model_len": s.max_len,
        }],
    }))
}
