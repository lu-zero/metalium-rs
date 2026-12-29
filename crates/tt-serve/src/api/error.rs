//! What a request that is refused or fails is answered with.

use axum::http::header::RETRY_AFTER;
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;

use crate::log::Why;

/// An OpenAI-shaped error.
#[derive(Debug)]
pub struct ApiError {
    pub(super) status: StatusCode,
    pub(super) kind: &'static str,
    pub(super) code: Option<&'static str>,
    pub(super) param: Option<&'static str>,
    pub(super) message: String,
}

impl ApiError {
    pub(super) fn invalid(message: impl Into<String>) -> Self {
        ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            code: None,
            param: None,
            message: message.into(),
        }
    }

    pub(super) fn unsupported(param: &'static str, message: impl Into<String>) -> Self {
        ApiError {
            param: Some(param),
            code: Some("unsupported_parameter"),
            ..ApiError::invalid(message)
        }
    }

    pub(super) fn server(message: impl Into<String>) -> Self {
        ApiError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            kind: "server_error",
            code: None,
            param: None,
            message: message.into(),
        }
    }

    /// The server is being stopped: another may be there soon.
    pub(super) fn stopping() -> Self {
        ApiError {
            status: StatusCode::SERVICE_UNAVAILABLE,
            ..ApiError::server(STOPPING)
        }
    }
}

impl ApiError {
    /// What the log says of it: its code and parameter, then the message its client gets.
    pub(super) fn why(&self) -> Why {
        let (code, param) = (self.code.unwrap_or(self.kind), self.param);
        let param = param.map_or_else(String::new, |p| format!(" ({p})"));
        Why(format!("{code}{param}: {}", self.message))
    }

    /// Too many requests wait.
    pub(super) fn busy(waiting: usize) -> Self {
        ApiError {
            status: StatusCode::TOO_MANY_REQUESTS,
            kind: "rate_limit_error",
            code: Some("rate_limit_exceeded"),
            ..ApiError::invalid(format!(
                "{waiting} requests are waiting for this model already: try again later"
            ))
        }
    }
}

/// When to come again, in seconds, for a client that is refused for the moment.
pub(super) const RETRY_AFTER_SECS: &str = "10";

pub(super) const STOPPING: &str = "the server is stopping";

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let why = self.why();
        let body = json!({"error": {
            "message": self.message,
            "type": self.kind,
            "param": self.param,
            "code": self.code,
        }});
        why.of(later(
            self.status,
            (self.status, Json(body)).into_response(),
        ))
    }
}

/// `r` with when to come again, where `status` says to.
pub(super) fn later(status: StatusCode, mut r: Response) -> Response {
    if status == StatusCode::TOO_MANY_REQUESTS {
        let secs = HeaderValue::from_static(RETRY_AFTER_SECS);
        r.headers_mut().insert(RETRY_AFTER, secs);
    }
    r
}
