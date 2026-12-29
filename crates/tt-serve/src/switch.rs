//! Several models behind one address, one of them on the cards at a time: a server (`tt-serve`) in a
//! process of its own for each, started when a request names its model and stopped, its cards closed,
//! before the next is started.
//!
//! A load takes minutes, so a model is not taken off at the first request for another ([`due`]): it
//! stays while it answers, and until it has been idle for the `hold` or another has waited that long.
//! From then on its own new requests wait too, behind the other's.
//!
//! A server is only ever asked to stop and then waited for, however long: killed, it can leave its cards
//! in need of a reset. After one that failed, the cards are reset before the next is started, where the
//! switch was told how ([`Config::reset`]).

use std::collections::{BTreeMap, VecDeque};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use std::sync::Arc;
use std::time::Duration;

use axum::body::{to_bytes, Body, Bytes};
use axum::extract::{Request, State};
use axum::http::header::{
    CONNECTION, CONTENT_LENGTH, CONTENT_TYPE, EXPECT, HOST, TRANSFER_ENCODING,
};
use axum::http::{request, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tokio::net::TcpStream;
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::{sleep, timeout, Instant};
use tokio_stream::StreamExt;
use tracing::{info, warn, Instrument, Span};

use crate::log::Why;
use crate::service::NOT_STARTED;
use crate::stop::{Phase, Stop};

/// What is served, and how.
pub struct Config {
    /// Each model's name, and the file its server takes with `--config`.
    pub models: BTreeMap<String, PathBuf>,
    /// The server's program.
    pub server: PathBuf,
    /// Where the server of the moment listens.
    pub inner: SocketAddr,
    pub hold: Duration,
    /// How long a client that streams waits in silence for its model before it is told that it waits.
    pub silence: Duration,
    /// The shell's command that resets the cards, after a server that ended with them open.
    pub reset: Option<String>,
}

impl Config {
    /// The models of the `*.toml` files in `dir`, each its server's options.
    pub fn models(dir: &Path) -> Result<BTreeMap<String, PathBuf>, String> {
        let files = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut out = BTreeMap::new();
        for file in files.flatten().map(|f| f.path()) {
            if file.extension().is_none_or(|e| e != "toml") {
                continue;
            }
            let at = |e: String| format!("{}: {e}", file.display());
            let read = std::fs::read_to_string(&file).map_err(|e| at(e.to_string()))?;
            let table: toml::Table = read.parse().map_err(|e| at(format!("{e}")))?;
            let name = table.get("model").and_then(|m| m.as_str());
            let name = name.ok_or_else(|| at("no `model` in it".into()))?;
            if let Some(other) = out.insert(name.to_owned(), file.clone()) {
                return Err(at(format!("{name} is in {} too", other.display())));
            }
        }
        match out.is_empty() {
            true => Err(format!("{}: no *.toml file in it", dir.display())),
            false => Ok(out),
        }
    }
}

/// Leave to ask the server of the moment, which stays until this is dropped.
struct Lease(#[allow(dead_code)] mpsc::UnboundedSender<()>);

struct Ask {
    model: String,
    leave: oneshot::Sender<Result<Lease, String>>,
    at: Instant,
}

/// Whether a model that has answered everything makes room for another: it has been idle since `idle` for
/// the `hold`, or has been there since `ready` with the other waiting since `asked` for as long.
fn due(now: Instant, idle: Instant, ready: Instant, asked: Instant, hold: Duration) -> bool {
    now >= idle + hold || overdue(now, ready, asked, hold)
}

fn overdue(now: Instant, ready: Instant, asked: Instant, hold: Duration) -> bool {
    now >= ready.max(asked) + hold
}

struct Running {
    model: String,
    child: Child,
    ready: Instant,
    idle: Instant,
    /// Closed on the receiver's side when every lease is dropped.
    leases: Option<(mpsc::UnboundedSender<()>, mpsc::UnboundedReceiver<()>)>,
}

impl Running {
    fn lease(&mut self) -> Lease {
        let (tx, _) = self.leases.get_or_insert_with(mpsc::unbounded_channel);
        Lease(tx.clone())
    }

    /// Whether it answers nobody; notes since when.
    fn free(&mut self) -> bool {
        // Its own sender is the one that is always there.
        let busy = self
            .leases
            .as_ref()
            .is_some_and(|(tx, _)| tx.strong_count() > 1);
        if !busy && self.leases.take().is_some() {
            self.idle = Instant::now();
        }
        !busy
    }
}

/// The one that starts and stops the servers.
struct Keeper {
    config: Arc<Config>,
    stop: Stop,
    asks: mpsc::UnboundedReceiver<Ask>,
    waiting: VecDeque<Ask>,
    now: watch::Sender<Option<String>>,
}

/// How often what has changed is looked at.
const LOOK: Duration = Duration::from_millis(100);

/// How long the reset of the cards may take.
const RESET: Duration = Duration::from_secs(300);

impl Keeper {
    async fn run(mut self) -> Result<(), String> {
        let mut running: Option<Running> = None;
        while self.stop.phase() < Phase::Stopping {
            self.take();
            if let Some(r) = &mut running {
                if let Ok(Some(status)) = r.child.try_wait() {
                    warn!("{} ended by itself: {status}", r.model);
                    self.now.send_replace(None);
                    running = None;
                    self.reset_after(status).await;
                    continue;
                }
                let (free, now, hold) = (r.free(), Instant::now(), self.config.hold);
                let other = self
                    .waiting
                    .iter()
                    .find(|a| a.model != r.model)
                    .map(|a| a.at);
                // The model's own are let in, but for those behind another that has waited its time.
                let shut = other.is_some_and(|at| overdue(now, r.ready, at, hold));
                if !shut {
                    for a in std::mem::take(&mut self.waiting) {
                        match a.model == r.model {
                            true => drop(a.leave.send(Ok(r.lease()))),
                            false => self.waiting.push_back(a),
                        }
                    }
                }
                let leaves = other.is_some_and(|at| due(now, r.idle, r.ready, at, hold));
                if free && leaves && r.free() {
                    self.now.send_replace(None);
                    let r = running.take().expect("it runs");
                    let status = end(r.child, &r.model).await?;
                    self.reset_after(status).await;
                    continue;
                }
            } else if let Some(first) = self.next() {
                running = self.start(&first).await?;
                continue;
            }
            tokio::select! {
                () = sleep(LOOK) => {}
                () = self.stop.reached(Phase::Stopping) => {}
            }
        }
        self.waiting.clear();
        self.asks.close();
        if let Some(mut r) = running {
            // Its clients have the time this server was given; it is told once they are answered.
            while !r.free() && self.stop.phase() < Phase::Cut {
                sleep(LOOK).await;
            }
            let status = end(r.child, &r.model).await?;
            self.reset_after(status).await;
        }
        Ok(())
    }

    fn take(&mut self) {
        while let Ok(a) = self.asks.try_recv() {
            self.waiting.push_back(a);
        }
        // Those whose clients have left.
        self.waiting.retain(|a| !a.leave.is_closed());
    }

    /// The model to start: whose request has waited longest.
    fn next(&self) -> Option<String> {
        self.waiting.front().map(|a| a.model.clone())
    }

    /// `model`'s server, once it answers. `None` where it did not come to that; those who waited for it
    /// are told, and a stop is not waited out.
    async fn start(&mut self, model: &str) -> Result<Option<Running>, String> {
        let begun = Instant::now();
        info!("starting {model}");
        let mut child = match self.spawn(model) {
            Ok(c) => c,
            Err(e) => {
                self.refuse(model, &e);
                return Ok(None);
            }
        };
        loop {
            tokio::select! {
                () = sleep(LOOK) => {}
                () = self.stop.reached(Phase::Stopping) => {
                    let status = end(child, model).await?;
                    self.reset_after(status).await;
                    return Ok(None);
                }
            }
            self.take();
            if let Ok(Some(status)) = child.try_wait() {
                self.refuse(
                    model,
                    &format!("{model} did not start ({status}): see the server's log"),
                );
                self.reset_after(status).await;
                return Ok(None);
            }
            if healthy(self.config.inner).await {
                break;
            }
        }
        let ready = Instant::now();
        let took = (ready - begun).as_secs_f64();
        info!("{model} is there after {took:.0} s");
        self.now.send_replace(Some(model.to_owned()));
        Ok(Some(Running {
            model: model.to_owned(),
            child,
            ready,
            idle: ready,
            leases: None,
        }))
    }

    fn spawn(&self, model: &str) -> Result<Child, String> {
        let c = &self.config;
        // An address in use is told here by name, not by a server that ends at once.
        std::net::TcpListener::bind(c.inner).map_err(|e| format!("{}: {e}", c.inner))?;
        let file = c.models.get(model).ok_or("no such model")?;
        Command::new(&c.server)
            .arg("--config")
            .arg(file)
            .args(["--bind", &c.inner.to_string()])
            // A Ctrl-C is this process's, which stops it in its turn.
            .process_group(0)
            .spawn()
            .map_err(|e| format!("{}: {e}", c.server.display()))
    }

    /// Reset the cards after a server that ended with `status`, unless it closed them or never had them.
    async fn reset_after(&self, status: ExitStatus) {
        if status.success() || status.code() == Some(NOT_STARTED) {
            return;
        }
        let Some(command) = &self.config.reset else {
            warn!("the cards may need a reset, and there is no --reset");
            return;
        };
        info!("resetting the cards: {command}");
        let mut shell = Command::new("sh");
        let shell = shell.args(["-c", command]).kill_on_drop(true).status();
        match timeout(RESET, shell).await {
            Ok(Ok(s)) if s.success() => {}
            Ok(Ok(s)) => warn!("the reset ended with {s}"),
            Ok(Err(e)) => warn!("the reset: {e}"),
            Err(_) => warn!("the reset took over {} s", RESET.as_secs()),
        }
    }

    fn refuse(&mut self, model: &str, why: &str) {
        warn!("{why}");
        for a in std::mem::take(&mut self.waiting) {
            match a.model == model {
                true => drop(a.leave.send(Err(why.to_owned()))),
                false => self.waiting.push_back(a),
            }
        }
    }
}

/// Ask `child` to stop, and wait until it has: its cards are then closed.
async fn end(mut child: Child, model: &str) -> Result<ExitStatus, String> {
    let begun = Instant::now();
    info!("stopping {model}");
    // It is not waited for yet, so its number is still its own.
    if let Some(pid) = child.id() {
        let told = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status();
        if !told.await.is_ok_and(|s| s.success()) {
            warn!("{model} (process {pid}) could not be told to stop");
        }
    }
    loop {
        match timeout(Duration::from_secs(60), child.wait()).await {
            Ok(r) => {
                let status = r.map_err(|e| format!("waiting for {model} to stop: {e}"))?;
                let took = begun.elapsed().as_secs_f64();
                info!("{model} stopped after {took:.0} s ({status})");
                return Ok(status);
            }
            Err(_) => info!(
                "still waiting for {model} to stop, after {} s",
                begun.elapsed().as_secs()
            ),
        }
    }
}

/// Ask the server at `inner`.
async fn send(inner: SocketAddr, r: Request) -> Result<Response, String> {
    let s = TcpStream::connect(inner).await.map_err(|e| e.to_string())?;
    let shaken = hyper::client::conn::http1::handshake(TokioIo::new(s)).await;
    let (mut sender, connection) = shaken.map_err(|e| e.to_string())?;
    tokio::spawn(connection);
    let r = sender.send_request(r).await.map_err(|e| e.to_string())?;
    Ok(r.map(Body::new))
}

async fn healthy(inner: SocketAddr) -> bool {
    let r = Request::get("/health").header(HOST, inner.to_string());
    let r = send(inner, r.body(Body::empty()).expect("a request"));
    matches!(timeout(Duration::from_secs(5), r).await, Ok(Ok(r)) if r.status() == 200)
}

struct Front {
    config: Arc<Config>,
    asks: mpsc::UnboundedSender<Ask>,
    now: watch::Receiver<Option<String>>,
    stop: Stop,
}

/// The routes, and the thread that keeps the servers: it ends once `stop` has come and the server of the
/// moment is gone.
pub fn switch(
    config: Config,
    stop: Stop,
) -> Result<(Router, std::thread::JoinHandle<Result<(), String>>), String> {
    let config = Arc::new(config);
    let (tx, asks) = mpsc::unbounded_channel();
    let (now_tx, now) = watch::channel(None);
    let keeper = Keeper {
        config: config.clone(),
        stop: stop.clone(),
        asks,
        waiting: VecDeque::new(),
        now: now_tx,
    };
    let failed = |e: std::io::Error| format!("starting the servers' keeper: {e}");
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(failed)?;
    let keeps = std::thread::Builder::new()
        .name("servers".into())
        .spawn(move || rt.block_on(keeper.run()))
        .map_err(failed)?;
    let front = Arc::new(Front {
        config,
        asks: tx,
        now,
        stop,
    });
    let mut routes = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models));
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/messages/count_tokens",
    ] {
        routes = routes.route(path, post(pass));
    }
    Ok((routes.with_state(front), keeps))
}

async fn models(State(f): State<Arc<Front>>) -> Json<Value> {
    let now = f.now.borrow().clone();
    let one = |id: &String| {
        json!({"id": id, "object": "model", "created": 0, "owned_by": "tt-serve",
               "loaded": now.as_ref() == Some(id)})
    };
    let data: Vec<Value> = f.config.models.keys().map(one).collect();
    Json(json!({"object": "list", "data": data}))
}

/// The server's of the moment; none is started for it.
async fn metrics(State(f): State<Arc<Front>>) -> Response {
    if f.now.borrow().is_none() {
        return "".into_response();
    }
    let r = Request::get("/metrics").header(HOST, f.config.inner.to_string());
    match send(f.config.inner, r.body(Body::empty()).expect("a request")).await {
        Ok(r) => r,
        Err(e) => fault(StatusCode::BAD_GATEWAY, "server_error", &e),
    }
}

/// In a shape that is OpenAI's and Anthropic's both.
fn said(kind: &str, message: &str) -> Value {
    json!({"type": "error", "error": {
        "type": kind, "message": message, "param": null, "code": null}})
}

fn fault(status: StatusCode, kind: &str, message: &str) -> Response {
    Why(message.into()).of((status, Json(said(kind, message))).into_response())
}

/// The largest request taken; a server's own limit goes by its context.
const BODY: usize = 64 << 20;

async fn pass(State(f): State<Arc<Front>>, r: Request) -> Response {
    let (head, body) = r.into_parts();
    let Ok(body) = to_bytes(body, BODY).await else {
        let kind = "invalid_request_error";
        return fault(
            StatusCode::PAYLOAD_TOO_LARGE,
            kind,
            "the request is too long",
        );
    };
    let asked: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let model = asked["model"].as_str().unwrap_or_default().to_owned();
    if !f.config.models.contains_key(&model) {
        let all: Vec<&str> = f.config.models.keys().map(String::as_str).collect();
        let message = format!(
            "model {model:?} is not served here; there are {}",
            all.join(", ")
        );
        return fault(StatusCode::NOT_FOUND, "not_found_error", &message);
    }
    if f.stop.phase() >= Phase::Stopping {
        return fault(StatusCode::SERVICE_UNAVAILABLE, "server_error", STOPPING);
    }
    let (leave, answer) = oneshot::channel();
    let at = Instant::now();
    if f.asks.send(Ask { model, leave, at }).is_err() {
        return fault(StatusCode::SERVICE_UNAVAILABLE, "server_error", STOPPING);
    }
    let path = head.uri.path().to_owned();
    let mut reply = Box::pin(answered(f.config.inner, head, body, answer));
    if asked["stream"] != true {
        return reply.await;
    }
    // A client that hears nothing for some minutes gives up, and a load takes longer.
    if let Ok(r) = timeout(f.config.silence, &mut reply).await {
        return r;
    }
    let (tx, rx) = mpsc::channel::<Result<Bytes, axum::Error>>(16);
    let silence = f.config.silence;
    let told = async move {
        // At once: that there is a stream says the server is there.
        if tx.send(Ok(idle(&path).into())).await.is_err() {
            return;
        }
        let r = loop {
            tokio::select! {
                r = &mut reply => break r,
                () = sleep(silence) => {
                    // The client has left: so does its place in the line, with `reply`.
                    if tx.send(Ok(idle(&path).into())).await.is_err() {
                        return;
                    }
                }
                () = tx.closed() => return,
            }
        };
        if r.status() != StatusCode::OK {
            // The client has had its 200 with the stream's beginning: only here is it told.
            let status = r.status();
            match r.extensions().get::<Why>() {
                Some(Why(why)) => warn!("refused in its stream: {status}: {why}"),
                None => warn!("refused in its stream, by the model's server: {status}"),
            }
            let why = to_bytes(r.into_body(), 1 << 20).await.unwrap_or_default();
            let why = serde_json::from_slice(&why).unwrap_or(Value::Null);
            let _ = tx.send(Ok(failed(&path, &why).into())).await;
            return;
        }
        let mut pieces = r.into_body().into_data_stream();
        while let Some(piece) = pieces.next().await {
            if tx.send(piece).await.is_err() {
                return;
            }
        }
    };
    tokio::spawn(told.instrument(Span::current()));
    let body = Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx));
    ([(CONTENT_TYPE, "text/event-stream")], body).into_response()
}

const STOPPING: &str = "the server is stopping";

/// The reply of the model's server to a request, once there is leave to ask it.
async fn answered(
    inner: SocketAddr,
    mut head: request::Parts,
    body: Bytes,
    leave: oneshot::Receiver<Result<Lease, String>>,
) -> Response {
    let unavailable = |why: &str| fault(StatusCode::SERVICE_UNAVAILABLE, "server_error", why);
    let lease = match leave.await {
        Ok(Ok(lease)) => lease,
        Ok(Err(why)) => return unavailable(&why),
        Err(_) => return unavailable(STOPPING),
    };
    // Of the client's connection, not of this one; the body's length is known.
    for h in [CONTENT_LENGTH, TRANSFER_ENCODING, CONNECTION, EXPECT] {
        head.headers.remove(h);
    }
    let host = inner.to_string().parse().expect("an address is a host");
    head.headers.insert(HOST, host);
    match send(inner, Request::from_parts(head, Body::from(body))).await {
        Ok(r) => {
            let (mut head, body) = r.into_parts();
            head.headers.remove(TRANSFER_ENCODING);
            head.headers.remove(CONNECTION);
            // The model stays until its reply has been sent, or the client has left.
            let pieces = body.into_data_stream().map(move |piece| {
                let _until_the_end = &lease;
                piece
            });
            Response::from_parts(head, Body::from_stream(pieces))
        }
        Err(e) => {
            let why = format!("asking the model's server: {e}");
            fault(StatusCode::BAD_GATEWAY, "server_error", &why)
        }
    }
}

/// An event that says nothing, as the servers send while they read a prompt (`api::reply`).
fn idle(path: &str) -> &'static str {
    match path {
        "/v1/messages" => "event: ping\ndata: {\"type\":\"ping\"}\n\n",
        "/v1/responses" => "event: keepalive\ndata: {\"type\":\"keepalive\"}\n\n",
        _ => ": waiting for the model\n\n",
    }
}

/// The end of a stream whose request failed with the body `why`.
fn failed(path: &str, why: &Value) -> String {
    let message = why["error"]["message"].as_str().unwrap_or("no reply");
    match path {
        "/v1/messages" => {
            let e = json!({"type": "error", "error": {"type": "api_error", "message": message}});
            format!("event: error\ndata: {e}\n\n")
        }
        "/v1/responses" => {
            let e = json!({"type": "response.failed", "sequence_number": 0, "response": {
                "id": "resp_0", "object": "response", "status": "failed", "output": [],
                "error": {"code": "server_error", "message": message}}});
            format!("event: response.failed\ndata: {e}\n\n")
        }
        _ => format!("data: {}\n\n", said("server_error", message)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_makes_room_when_idle_or_when_another_has_waited() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let hold = Duration::from_secs(300);
        // Idle since 100, there since 0; the other asked at 390.
        assert!(!due(at(399), at(100), at(0), at(390), hold));
        assert!(due(at(400), at(100), at(0), at(390), hold));
        // Idle for a moment only, but the other has waited since 90.
        assert!(!due(at(389), at(380), at(0), at(90), hold));
        assert!(due(at(390), at(380), at(0), at(90), hold));
        // The time the other waited while this one was loaded does not count.
        assert!(!due(at(700), at(699), at(600), at(90), hold));
        assert!(due(at(900), at(899), at(600), at(90), hold));
    }

    #[test]
    fn a_directory_s_files_are_its_models() {
        let dir = std::env::temp_dir().join(format!("tt-serve-switch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let put = |n: &str, s: &str| std::fs::write(dir.join(n), s).unwrap();
        assert!(Config::models(&dir).unwrap_err().contains("no *.toml"));
        put("q.toml", "model = \"qwen4-35b-a3b\"\ncontext = \"128k\"\n");
        put("notes.txt", "nothing");
        let all = Config::models(&dir).unwrap();
        assert_eq!(all.keys().collect::<Vec<_>>(), ["qwen4-35b-a3b"]);
        put("r.toml", "model = \"qwen4-35b-a3b\"\n");
        assert!(Config::models(&dir).unwrap_err().contains("too"));
        put("r.toml", "context = 5\n");
        assert!(Config::models(&dir).unwrap_err().contains("model"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
