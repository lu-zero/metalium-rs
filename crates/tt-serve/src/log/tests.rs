use super::*;
use axum::routing::{get, post};
use std::io;
use std::sync::Mutex;
use tower::ServiceExt;
use tracing::subscriber::DefaultGuard;

/// The lines said on this thread.
#[derive(Clone, Default)]
struct Lines(Arc<Mutex<Vec<u8>>>);

impl io::Write for Lines {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().write(b)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Lines {
    /// What was said since the last look.
    fn take(&self) -> String {
        String::from_utf8(std::mem::take(&mut *self.0.lock().unwrap())).unwrap()
    }
}

fn listen(filter: &str) -> (Lines, DefaultGuard) {
    let lines = Lines::default();
    let to = lines.clone();
    let layer = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_writer(move || to.clone());
    let filter: Filter = filter.parse().unwrap();
    let log = tracing_subscriber::registry().with(filter.0).with(layer);
    (lines, log.set_default())
}

fn app() -> Router {
    let no = || async {
        let answer = (StatusCode::BAD_REQUEST, "no").into_response();
        Why("n (n): one\nchoice a request".into()).of(answer)
    };
    let echo = |b: String| async move { b };
    logged(
        Router::new()
            .route("/no", post(no))
            .route("/echo", post(echo))
            .route(
                "/health",
                get(|| async { StatusCode::SERVICE_UNAVAILABLE.into_response() }),
            ),
    )
}

async fn ask(app: &Router, method: &str, path: &str, body: &str) -> String {
    let r = Request::builder().method(method).uri(path);
    let r = r.header("user-agent", "Zed/1.33.0");
    let r = r.header("authorization", "Bearer s3cret");
    let r = r.body(Body::from(body.to_owned())).unwrap();
    let r = app.clone().oneshot(r).await.unwrap();
    let b = to_bytes(r.into_body(), 1 << 20).await.unwrap();
    String::from_utf8(b.to_vec()).unwrap()
}

#[tokio::test]
async fn a_refusal_is_said_with_its_reason_and_an_answer_is_not() {
    let (lines, _on) = listen("info");
    let app = app();
    ask(&app, "POST", "/no", "{}").await;
    let said = lines.take();
    // A client's line ends do not make lines of the log.
    assert_eq!(said.lines().count(), 1, "{said}");
    for part in [
        "WARN request{n=1}",
        "refused: POST /no (Zed/1.33.0): 400 Bad Request: n (n): one choice a request",
    ] {
        assert!(said.contains(part), "{part} in {said}");
    }
    // One that no route takes.
    ask(&app, "POST", "/chat/completions", "{}").await;
    let said = lines.take();
    assert!(said.contains("n=2") && said.contains("404"), "{said}");
    ask(&app, "POST", "/echo", "hi").await;
    ask(&app, "GET", "/health", "").await;
    assert_eq!(lines.take(), "");
}

#[tokio::test]
async fn debug_says_how_a_request_is_made_and_only_trace_its_text() {
    let body = r#"{"model": "m", "messages": [{"role": "user", "content": "my secret"}]}"#;
    for (level, text) in [("debug", false), ("trace", true)] {
        let (lines, _on) = listen(level);
        // The handler has the body all the same.
        assert_eq!(ask(&app(), "POST", "/echo", body).await, body);
        let said = lines.take();
        let made = r#"{model: "m", messages: [{role: "user", content: <9 chars>}]}"#;
        assert!(said.contains(made), "{said}");
        assert!(said.contains("200 OK after"), "{said}");
        assert_eq!(said.contains("my secret"), text, "{said}");
        assert!(!said.contains("s3cret"), "{said}");
    }
}

#[test]
fn an_outline_leaves_out_what_a_client_wrote() {
    let of = |v: Value| outline(v.to_string().as_bytes());
    assert_eq!(
        of(serde_json::json!({
            "n": 2, "stop": null, "tool_choice": "auto", "prompt": "Привет",
            "tools": [{"type": "function", "function": {
                "name": "read", "description": "Reads.", "parameters": {"type": "object"}}}],
            "input": [{"type": "tool_use", "input": {"path": "a"}}],
        })),
        "{n: 2, stop: null, tool_choice: \"auto\", prompt: <6 chars>, \
         tools: [{type: \"function\", function: {name: \"read\", description: <6 chars>, \
         parameters: {1 fields}}}], input: [{type: \"tool_use\", input: {1 fields}}]}"
    );
    let all = |n: usize| of((0..n).collect());
    assert_eq!(all(16).matches(", ").count(), 15);
    assert_eq!(
        all(20),
        "[0, 1, 2, 3, .. 4 more .., 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]"
    );
    assert!(outline(b"{\"a\"").starts_with("not JSON: "));
}

#[test]
fn a_filter_is_a_level_or_levels_by_module() {
    for good in [
        "off",
        "warn",
        "debug",
        "tt_serve::log=trace",
        "info,hyper=debug",
    ] {
        assert!(good.parse::<Filter>().is_ok(), "{good}");
    }
    for bad in ["", "verbose", "info,verbose", "hyper=loud"] {
        assert!(bad.parse::<Filter>().is_err(), "{bad}");
    }
    // A level is this crate's: the libraries' own are thousands of lines.
    let Filter(debug) = "debug".parse().unwrap();
    assert!(debug.would_enable("tt_serve::api", &Level::DEBUG));
    assert!(!debug.would_enable("hyper::proto", &Level::DEBUG));
    assert!(debug.would_enable("hyper::proto", &Level::WARN));
}
