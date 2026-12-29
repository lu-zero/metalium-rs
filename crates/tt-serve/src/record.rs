//! Requests and their replies as files, for `tt-serve-replay` ([`recorded`]). Only where it is asked for:
//! they hold everything a client sent, its files and instructions included, and are readable by their
//! owner alone. Headers, and so keys, are not in them.

use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::body::{to_bytes, Body, Bytes};
use axum::extract::Request;
use axum::http::{Method, StatusCode};
use axum::middleware::{from_fn, Next};
use axum::response::{IntoResponse, Response};
use axum::Router;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio_stream::StreamExt;

/// One request and what came of it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Exchange {
    pub path: String,
    pub request: Value,
    pub status: u16,
    /// The body as it was sent: JSON, or server-sent events.
    pub reply: String,
    /// The reply was sent to its end.
    pub whole: bool,
    pub secs: f64,
}

impl Exchange {
    /// The exchanges in `dir`, in the order they began.
    pub fn read(dir: &Path) -> Result<Vec<Exchange>, String> {
        let files = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut files: Vec<PathBuf> = files.flatten().map(|f| f.path()).collect();
        files.retain(|f| f.extension().is_some_and(|e| e == "json"));
        files.sort();
        let one = |f: &PathBuf| {
            let read = std::fs::read(f).map_err(|e| e.to_string());
            let read = read.and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()));
            read.map_err(|e| format!("{}: {e}", f.display()))
        };
        files.iter().map(one).collect()
    }
}

/// An exchange under way, written when it is let go of: at its end, or as its client leaves.
struct Writing {
    exchange: Exchange,
    reply: Vec<u8>,
    begun: Instant,
    file: PathBuf,
}

impl Drop for Writing {
    fn drop(&mut self) {
        self.exchange.reply = String::from_utf8_lossy(&self.reply).into_owned();
        self.exchange.secs = self.begun.elapsed().as_secs_f64();
        let written = serde_json::to_vec_pretty(&self.exchange).map_err(std::io::Error::other);
        let written = written.and_then(|json| {
            let mut open = std::fs::OpenOptions::new();
            let open = open.write(true).create_new(true).mode(0o600);
            open.open(&self.file)?.write_all(&json)
        });
        if let Err(e) = written {
            tracing::warn!("not recorded: {}: {e}", self.file.display());
        }
    }
}

/// `routes`, each request that posts to them and its reply written to a file of its own in `dir`.
pub fn recorded(routes: Router, dir: &Path) -> Result<Router, String> {
    let mut make = std::fs::DirBuilder::new();
    let made = make.recursive(true).mode(0o700).create(dir);
    made.map_err(|e| format!("{}: {e}", dir.display()))?;
    let (dir, count) = (Arc::new(dir.to_owned()), Arc::new(AtomicU64::new(0)));
    Ok(routes.layer(from_fn(move |r: Request, next: Next| {
        let n = count.fetch_add(1, Ordering::Relaxed);
        let dir = dir.clone();
        async move {
            match r.method() {
                &Method::POST => record(r, next, &dir, n).await,
                _ => next.run(r).await,
            }
        }
    })))
}

async fn record(r: Request, next: Next, dir: &Path, n: u64) -> Response {
    let (head, body) = r.into_parts();
    // The routes have a limit of their own, and say so; this one is only so as to have one.
    let Ok(body) = to_bytes(body, 1 << 30).await else {
        return StatusCode::PAYLOAD_TOO_LARGE.into_response();
    };
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    let millis = since.map_or(0, |d| d.as_millis());
    let mut writing = Writing {
        exchange: Exchange {
            path: head.uri.path().to_owned(),
            request: serde_json::from_slice(&body).unwrap_or(Value::Null),
            status: 0,
            reply: String::new(),
            whole: false,
            secs: 0.0,
        },
        reply: Vec::new(),
        begun: Instant::now(),
        file: dir.join(format!("{millis:013}-{n:06}.json")),
    };
    let (head, body) = next
        .run(Request::from_parts(head, Body::from(body)))
        .await
        .into_parts();
    writing.exchange.status = head.status.as_u16();
    // A last, empty piece after the body's own: whoever takes it has had the whole.
    let pieces = body
        .into_data_stream()
        .map(Some)
        .chain(tokio_stream::once(None));
    let seen = pieces.map(move |piece| match piece {
        Some(Ok(bytes)) => {
            writing.reply.extend_from_slice(&bytes);
            Ok(bytes)
        }
        Some(Err(e)) => Err(e),
        None => {
            writing.exchange.whole = true;
            Ok(Bytes::new())
        }
    });
    Response::from_parts(head, Body::from_stream(seen))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::post;
    use std::os::unix::fs::PermissionsExt;
    use tower::ServiceExt;

    #[tokio::test]
    async fn what_was_asked_and_sent_is_kept_for_its_owner_alone() {
        let dir = std::env::temp_dir().join(format!("tt-serve-record-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let echo = Router::new().route("/v1/echo", post(|b: String| async move { b }));
        let app = recorded(echo, &dir).unwrap();
        let ask = |body: &'static str| {
            let r = Request::post("/v1/echo").header("authorization", "Bearer s3cret");
            app.clone().oneshot(r.body(Body::from(body)).unwrap())
        };
        let r = ask("{\"a\":1}").await.unwrap();
        assert_eq!(to_bytes(r.into_body(), 99).await.unwrap(), "{\"a\":1}");
        // A client that leaves before it has read.
        drop(ask("{\"b\":2}").await.unwrap());
        let all = Exchange::read(&dir).unwrap();
        let seen: Vec<_> = all
            .iter()
            .map(|e| (e.request.to_string(), &e.reply[..], e.status, e.whole))
            .collect();
        let want = [
            ("{\"a\":1}".into(), "{\"a\":1}", 200, true),
            ("{\"b\":2}".into(), "", 200, false),
        ];
        assert_eq!(seen, want);
        for f in std::fs::read_dir(&dir).unwrap().flatten() {
            assert_eq!(f.metadata().unwrap().permissions().mode() & 0o777, 0o600);
            let said = std::fs::read_to_string(f.path()).unwrap();
            assert!(!said.contains("s3cret"));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
