//! What running the server unattended needs: its options from a file ([`with_file`]), a key its clients
//! have to give ([`guarded`]), and a look at whether it can start before it takes minutes to
//! ([`missing`]).

use std::net::{SocketAddr, TcpListener};
use std::path::Path;

use axum::extract::Request;
use axum::http::header::AUTHORIZATION;
use axum::http::StatusCode;
use axum::middleware::{from_fn, Next};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use serde_json::json;

use crate::log::Why;

/// The exit status of a server that ended before it opened a card: an option, a file or the address was
/// wrong, and the cards are as they were. After any other failure they may need a reset.
pub const NOT_STARTED: i32 = 2;

/// The command line that a configuration file stands for: `name = value` is `--name value`, a list's
/// values with commas between them.
pub fn arguments(toml: &str) -> Result<Vec<String>, String> {
    let table: toml::Table = toml.parse().map_err(|e| format!("{e}"))?;
    let one = |name: &str, v: &toml::Value| match v {
        toml::Value::String(s) => Ok(s.clone()),
        toml::Value::Integer(n) => Ok(n.to_string()),
        toml::Value::Float(x) => Ok(x.to_string()),
        _ => Err(format!("{name}: a text, a number or a list of them")),
    };
    let mut out = Vec::new();
    for (name, v) in &table {
        let value = match v {
            toml::Value::Array(a) => {
                let all: Result<Vec<_>, _> = a.iter().map(|v| one(name, v)).collect();
                all?.join(",")
            }
            v => one(name, v)?,
        };
        out.extend([format!("--{name}"), value]);
    }
    Ok(out)
}

/// The options, those of a file given with `--config` first: one given on the command line as well is
/// the one that counts.
pub fn with_file(args: Vec<String>) -> Result<Vec<String>, String> {
    let Some(at) = args.iter().position(|a| a == "--config") else {
        return Ok(args);
    };
    let path = args.get(at + 1).ok_or("--config needs a value")?;
    let read = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut all = arguments(&read).map_err(|e| format!("{path}: {e}"))?;
    all.extend_from_slice(&args[..at]);
    all.extend_from_slice(&args[at + 2..]);
    Ok(all)
}

/// The key in a file that only its owner should read: its one line.
pub fn key(path: &Path) -> Result<String, String> {
    let key = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    match key.trim() {
        k if k.is_empty() || k.contains(char::is_whitespace) => {
            Err(format!("{}: one line, the key", path.display()))
        }
        k => Ok(k.to_owned()),
    }
}

/// Whether `a` is `b`, in a time that tells nothing of where they differ.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |d, (a, b)| d | (a ^ b)) == 0
}

/// `routes` for those who give `key`, as OpenAI's clients do (`Authorization: Bearer`) or Anthropic's
/// (`x-api-key`). `/health` is anyone's.
pub fn guarded(routes: Router, key: String) -> Router {
    routes.layer(from_fn(move |r: Request, next: Next| {
        let text = |name: &str| r.headers().get(name).and_then(|v| v.to_str().ok());
        let bearer = text(AUTHORIZATION.as_str()).and_then(|v| v.split_once(' '));
        let bearer = bearer.filter(|(kind, _)| kind.eq_ignore_ascii_case("bearer"));
        let given = [bearer.map(|(_, k)| k.trim()), text("x-api-key")];
        let any = given.iter().flatten().any(|k| !k.is_empty());
        let known = |k: &str| same(k.as_bytes(), key.as_bytes());
        let let_in = r.uri().path() == "/health" || given.into_iter().flatten().any(known);
        async move {
            match let_in {
                true => next.run(r).await,
                false => refused(any),
            }
        }
    }))
}

/// In a shape that is OpenAI's and Anthropic's both; the log says whether a key was `given`.
fn refused(given: bool) -> Response {
    let body = json!({"type": "error", "error": {
        "type": "authentication_error",
        "message": "this server asks for its API key",
        "param": null,
        "code": "invalid_api_key",
    }});
    let why = match given {
        true => "its key is not this server's (--api-key-file)",
        false => "it gave no key, as `Authorization: Bearer` or `x-api-key`",
    };
    Why(why.into()).of((StatusCode::UNAUTHORIZED, Json(body)).into_response())
}

/// What a server on `cards` with the checkpoint in `weights` lacks to start at `bind`, as far as it can be
/// seen without touching a card.
pub fn missing(weights: &Path, cards: &[u16], bind: SocketAddr) -> Vec<String> {
    let mut out = Vec::new();
    out.extend(incomplete(weights));
    for c in cards {
        let node = Path::new("/dev/tenstorrent").join(c.to_string());
        if !node.exists() {
            let node = node.display();
            out.push(format!(
                "{node} is not there: is the card in, and its driver loaded?"
            ));
        }
    }
    out.extend(in_use(cards));
    if let Err(e) = TcpListener::bind(bind) {
        out.push(format!("{bind} cannot be listened on: {e}"));
    }
    out
}

/// Those of `cards` that another process holds, each in a sentence. Asked before any is opened: a server
/// that opened one and failed has the cards reset after it ([`NOT_STARTED`]), and these are another's.
pub fn in_use(cards: &[u16]) -> Vec<String> {
    let held = |c: &&u16| {
        // What cannot be opened or asked is told by the load, by name.
        let lock = tt_kmd::Kmd::open(**c).and_then(|card| card.lock_card());
        matches!(lock, Ok(false))
    };
    let held = cards.iter().filter(held);
    held.map(|c| format!("card {c} is in use by another process"))
        .collect()
}

/// What of a checkpoint's weights is not in `dir`: files are named `..-00001-of-00012.safetensors`.
fn incomplete(dir: &Path) -> Option<String> {
    let files = std::fs::read_dir(dir).into_iter().flatten().flatten();
    let names = files.filter_map(|f| f.file_name().into_string().ok());
    let names: Vec<String> = names.filter(|n| n.contains(".safetensors")).collect();
    if names.is_empty() {
        return Some(format!("{}: no weights", dir.display()));
    }
    let numbered = |n: &String| -> Option<usize> {
        let (_, of) = n.rsplit_once("-of-")?;
        of.split('.').next()?.parse().ok()
    };
    let there: Vec<usize> = names.iter().filter_map(numbered).collect();
    let want = there.iter().max().copied().unwrap_or(0);
    let have = there.iter().filter(|&&n| n == want).count();
    (have < want).then(|| format!("{}: {have} of {want} files of weights", dir.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::routing::get;
    use tower::ServiceExt;

    #[test]
    fn a_file_is_a_command_line() {
        let got = arguments(
            "# a comment\nmodel = \"qwen4-35b-a3b\"\ncontext = \"128k\"\nchunks = [64, 1024]\nkeep = 1.5\n",
        );
        // By name: their order says nothing.
        let want = "--chunks 64,1024 --context 128k --keep 1.5 --model qwen4-35b-a3b";
        assert_eq!(got.unwrap().join(" "), want);
        assert!(arguments("model = {}").unwrap_err().contains("model"));
        assert!(arguments("model").is_err());
    }

    #[tokio::test]
    async fn only_those_with_the_key_are_let_in() {
        let routes = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/v1/models", get(|| async { "models" }));
        let app = guarded(routes, "s3cret".into());
        for (path, header, want) in [
            ("/health", None, 200),
            ("/v1/models", None, 401),
            ("/v1/models", Some(("authorization", "Bearer s3cret")), 200),
            ("/v1/models", Some(("authorization", "bearer s3cret")), 200),
            ("/v1/models", Some(("x-api-key", "s3cret")), 200),
            ("/v1/models", Some(("authorization", "Bearer s3cre")), 401),
            ("/v1/models", Some(("authorization", "Basic s3cret")), 401),
            ("/v1/models", Some(("x-api-key", "")), 401),
            ("/nothing", None, 401),
        ] {
            let mut r = Request::get(path);
            if let Some((k, v)) = header {
                r = r.header(k, v);
            }
            let r = app.clone().oneshot(r.body(Body::empty()).unwrap()).await;
            let r = r.unwrap();
            assert_eq!(r.status(), want, "{path} {header:?}");
            // The log tells a client with another key from one with none.
            let why = r
                .extensions()
                .get::<Why>()
                .map(|w| w.0.contains("not this server's"));
            let key = header.is_some_and(|(_, v)| v.ends_with("s3cre"));
            assert_eq!(why, (want == 401).then_some(key), "{path} {header:?}");
        }
    }

    #[test]
    fn what_is_missing_is_said() {
        let dir = std::env::temp_dir().join(format!("tt-serve-missing-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let taken = TcpListener::bind("127.0.0.1:0").unwrap();
        let all = missing(&dir, &[250], taken.local_addr().unwrap()).join("\n");
        for part in ["no weights", "/dev/tenstorrent/250", "listened on"] {
            assert!(all.contains(part), "{part} in {all}");
        }
        let put = |n: &str| std::fs::write(dir.join(n), "").unwrap();
        put("model-00001-of-00002.safetensors");
        put("mtp.safetensors");
        assert!(incomplete(&dir).unwrap().contains("1 of 2"));
        put("model-00002-of-00002.safetensors");
        assert_eq!(incomplete(&dir), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
