//! The address the server listens at, from before there is an engine until after its end.

use std::net::SocketAddr;
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use axum::extract::Request;
use axum::http::header::RETRY_AFTER;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use serde_json::json;
use tower::ServiceExt;
use tracing::{info, warn};

use super::error::RETRY_AFTER_SECS;
use crate::log::{logged, Why};
use crate::stop::{Phase, Stop};

/// How long clients have to read how their replies ended, once the engine has or they were cut.
const LAST_WORDS: Duration = Duration::from_secs(5);

/// Serve `routes` at `bind` until `stop` or the engine's own end, then return once the engine's thread
/// has ended.
///
/// A stopped server lets the replies under way finish until [`Phase::Cut`]; handlers end them there. A
/// client that does not read its own, or never sends the rest of its request, holds the server for
/// [`LAST_WORDS`] more at most.
///
/// An engine that ends by itself has lost its cards or panicked. That is an error: a server that went
/// on would refuse every request, and look alive to whoever should start it again. The replies under way
/// have failed by then; a client that does not read its own holds the server for [`LAST_WORDS`] at most.
///
/// The thread owns the cards, and closes them as it ends: a process that exits before that takes its
/// pinned memory from cards that may still be reading it. The thread ends when the last sender of
/// its queue is gone, so `routes` must hold the only ones.
pub fn serve(
    bind: SocketAddr,
    routes: Router,
    engine: JoinHandle<Result<(), String>>,
    stop: Stop,
) -> Result<(), String> {
    match open(bind, stop, "") {
        Ok(open) => open.serve(routes, engine),
        Err(e) => {
            // The engine ends with its queue.
            drop(routes);
            let _ = engine.join();
            Err(e)
        }
    }
}

/// An address that answers before there is an engine: every request is told that `model` is loading
/// ([`loading`]), until [`Open::serve`].
pub struct Open {
    rt: tokio::runtime::Runtime,
    bind: SocketAddr,
    routes: Arc<OnceLock<Router>>,
    ended: tokio::sync::watch::Sender<bool>,
    serving: tokio::task::JoinHandle<Result<(), String>>,
}

/// Listen at `bind` until `stop`, as [`serve`] does.
pub fn open(bind: SocketAddr, stop: Stop, model: &str) -> Result<Open, String> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("starting the runtime: {e}"))?;
    let (ended_tx, mut ended) = tokio::sync::watch::channel(false);
    let (mut over, cut) = (ended.clone(), stop.clone());
    let stop = async move {
        tokio::select! {
            () = stop.reached(Phase::Stopping) => {}
            _ = ended.wait_for(|&e| e) => {
                warn!("the engine ended by itself: stopping");
            }
        }
    };
    let late = async move {
        tokio::select! {
            _ = over.wait_for(|&e| e) => {}
            () = cut.reached(Phase::Cut) => {}
        }
        tokio::time::sleep(LAST_WORDS).await;
    };
    let listener = rt
        .block_on(tokio::net::TcpListener::bind(bind))
        .map_err(|e| format!("binding {bind}: {e}"))?;
    // The port the system chose, where `bind` left it to it.
    let bind = listener.local_addr().unwrap_or(bind);
    let routes = Arc::new(OnceLock::<Router>::new());
    let (inside, model, since) = (routes.clone(), model.to_owned(), Instant::now());
    let front = Router::new().fallback(move |r: Request| {
        let to = inside
            .get()
            .cloned()
            .ok_or_else(|| loading(&r, &model, since));
        async move {
            match to {
                Ok(routes) => routes.oneshot(r).await.unwrap_or_else(|e| match e {}),
                Err(answer) => answer,
            }
        }
    });
    // Outside of all else, so that what is refused before it comes to the routes is said too.
    let front = logged(front).into_make_service_with_connect_info::<SocketAddr>();
    let serving = rt.spawn(async move {
        let serving = axum::serve(listener, front).with_graceful_shutdown(stop);
        tokio::select! {
            r = serving => r.map_err(|e| format!("serving: {e}")),
            () = late => Ok(()),
        }
    });
    Ok(Open {
        rt,
        bind,
        routes,
        ended: ended_tx,
        serving,
    })
}

/// What a request gets while the model loads: 503, and when to come again. Clients that try again on such
/// an answer need not be started after the server.
fn loading(r: &Request, model: &str, since: Instant) -> Response {
    let secs = since.elapsed().as_secs();
    let body = match r.uri().path() {
        "/health" => json!({"status": "loading", "model": model, "seconds": secs}),
        // As both OpenAI's API and Anthropic's say an error.
        _ => json!({"type": "error", "error": {
            "message": format!("{model} is loading, for {secs} s now: try again later"),
            "type": "server_error",
            "param": null,
            "code": "model_loading",
        }}),
    };
    let after = [(RETRY_AFTER, RETRY_AFTER_SECS)];
    let answer = (StatusCode::SERVICE_UNAVAILABLE, after, Json(body)).into_response();
    Why(format!("{model} is still loading, for {secs} s now")).of(answer)
}

impl Open {
    /// Where it listens: the port the system chose, if it was asked to.
    #[cfg(test)]
    fn address(&self) -> SocketAddr {
        self.bind
    }

    /// `routes` from here on: [`serve`].
    pub fn serve(
        self,
        routes: Router,
        engine: JoinHandle<Result<(), String>>,
    ) -> Result<(), String> {
        let ended = self.ended;
        let engine = std::thread::spawn(move || {
            let r = engine.join();
            ended.send_replace(true);
            r
        });
        let _ = self.routes.set(routes);
        drop(self.routes);
        info!("listening on http://{}/v1", self.bind);
        let served = self.rt.block_on(self.serving);
        // What the runtime's tasks still hold of the queue goes with it.
        drop(self.rt);
        let ended = engine
            .join()
            .expect("joining a thread does not panic")
            .map_err(|_| "the engine thread panicked: the cards may need a reset".to_string());
        served
            .unwrap_or_else(|e| Err(format!("serving: {e}")))
            .and(ended?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::get;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;

    /// Routes holding the only sender of a queue, and a thread that takes a while to close its
    /// cards once the queue ends; the flag says it has.
    fn slow_to_close() -> (Router, JoinHandle<Result<(), String>>, Arc<AtomicBool>) {
        let (jobs, rx) = mpsc::channel::<()>();
        let closed = Arc::new(AtomicBool::new(false));
        let flag = closed.clone();
        let engine = std::thread::spawn(move || {
            for () in rx {}
            std::thread::sleep(Duration::from_millis(200));
            flag.store(true, Ordering::SeqCst);
            Ok(())
        });
        let routes = Router::new()
            .route("/health", get(|| async { "ok" }))
            .with_state(Arc::new(jobs));
        (routes, engine, closed)
    }

    fn stopped(at: Phase) -> Stop {
        let (end, stop) = Stop::channel();
        end.send_replace(at);
        stop
    }

    #[test]
    fn a_stopped_server_returns_once_the_cards_are_closed() {
        let (routes, engine, closed) = slow_to_close();
        serve(
            ([127, 0, 0, 1], 0).into(),
            routes,
            engine,
            stopped(Phase::Stopping),
        )
        .unwrap();
        assert!(closed.load(Ordering::SeqCst), "left before its cards");
    }

    /// The status and body of a `GET` of `path`, and when it says to come again.
    fn got(at: SocketAddr, path: &str) -> (u16, String, bool) {
        use std::io::{Read, Write};
        let mut s = std::net::TcpStream::connect(at).unwrap();
        write!(
            s,
            "GET {path} HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n"
        )
        .unwrap();
        let mut all = String::new();
        s.read_to_string(&mut all).unwrap();
        let (head, body) = all.split_once("\r\n\r\n").unwrap();
        let status = head.split(' ').nth(1).unwrap().parse().unwrap();
        (status, body.to_owned(), head.contains("retry-after"))
    }

    #[test]
    fn a_server_says_that_it_is_loading_until_it_serves() {
        let (end, stop) = Stop::channel();
        let open = open_anywhere(stop, "a-model");
        let at = open.address();
        let (status, body, again) = got(at, "/health");
        assert_eq!((status, again), (503, true));
        assert!(
            body.contains("loading") && body.contains("a-model"),
            "{body}"
        );
        let (status, body, again) = got(at, "/v1/models");
        assert_eq!((status, again), (503, true));
        assert!(body.contains("model_loading"), "{body}");
        let (routes, engine, closed) = slow_to_close();
        let routes = routes.route("/there", get(|| async { "served" }));
        let server = std::thread::spawn(move || open.serve(routes, engine));
        let t0 = Instant::now();
        while got(at, "/there").0 != 200 {
            assert!(t0.elapsed() < Duration::from_secs(10));
        }
        end.send_replace(Phase::Stopping);
        server.join().unwrap().unwrap();
        assert!(closed.load(Ordering::SeqCst), "left before its cards");
    }

    #[test]
    fn an_address_in_use_still_closes_the_cards() {
        let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let (routes, engine, closed) = slow_to_close();
        let stop = Stop::never();
        let e = serve(taken.local_addr().unwrap(), routes, engine, stop).unwrap_err();
        assert!(e.contains("binding"), "{e}");
        assert!(closed.load(Ordering::SeqCst), "left before its cards");
    }

    #[test]
    fn an_engine_that_panicked_is_an_error() {
        let engine = std::thread::spawn(|| panic!("the test's own panic"));
        let bind = ([127, 0, 0, 1], 0).into();
        // Nobody stops the server: the engine's end does.
        let stop = Stop::never();
        let e = serve(bind, Router::new(), engine, stop).unwrap_err();
        assert!(e.contains("engine thread panicked"), "{e}");
    }

    #[test]
    fn a_server_ends_with_the_error_its_engine_ended_with() {
        let engine = std::thread::spawn(|| Err("the cards are lost".to_string()));
        let bind = ([127, 0, 0, 1], 0).into();
        let stop = Stop::never();
        let e = serve(bind, Router::new(), engine, stop).unwrap_err();
        assert_eq!(e, "the cards are lost");
    }

    /// A server at a port of the system's choice. A port looked up first and bound after can be
    /// another program's by then.
    fn open_anywhere(stop: Stop, model: &str) -> Open {
        open(([127, 0, 0, 1], 0).into(), stop, model).unwrap()
    }

    /// A client that asks for `path` at `at`, whose handler never answers, and stays until it is let go.
    fn stays(at: SocketAddr, path: &'static str) -> JoinHandle<()> {
        use std::io::{Read, Write};
        std::thread::spawn(move || loop {
            let Ok(mut s) = std::net::TcpStream::connect(at) else {
                std::thread::sleep(Duration::from_millis(10));
                continue;
            };
            write!(s, "GET {path} HTTP/1.1\r\nhost: x\r\n\r\n").unwrap();
            // An answer is that the model is loading: the server listens before it has its routes.
            if !matches!(s.read(&mut [0]), Ok(1)) {
                return;
            }
        })
    }

    /// A reply that never ends, its client still there, does not keep a server whose engine is gone.
    #[test]
    fn a_client_that_stays_does_not_hold_a_server_whose_engine_ended() {
        let (asked_tx, asked) = mpsc::channel::<()>();
        let engine = std::thread::spawn(move || {
            asked.recv().unwrap();
            Err("the cards are lost".to_string())
        });
        let routes = Router::new().route(
            "/health",
            get(move || {
                asked_tx.send(()).unwrap();
                std::future::pending::<&'static str>()
            }),
        );
        let open = open_anywhere(Stop::never(), "");
        let client = stays(open.address(), "/health");
        let t0 = std::time::Instant::now();
        let e = open.serve(routes, engine).unwrap_err();
        assert_eq!(e, "the cards are lost");
        assert!(t0.elapsed() < LAST_WORDS + Duration::from_secs(5));
        client.join().unwrap();
    }

    /// A handler that does not see the server's end, its client still there, does not keep a server
    /// that was cut; until then it does.
    #[test]
    fn a_client_that_stays_holds_a_stopped_server_until_it_is_cut() {
        let (asked_tx, asked) = mpsc::channel::<()>();
        let (routes, engine, closed) = slow_to_close();
        // The engine lives as long as the server's routes do.
        let held = routes.route(
            "/held",
            get(move || {
                asked_tx.send(()).unwrap();
                std::future::pending::<&'static str>()
            }),
        );
        let (end, stop) = Stop::channel();
        let open = open_anywhere(stop, "");
        let client = stays(open.address(), "/held");
        let server = std::thread::spawn(move || open.serve(held, engine));
        asked.recv().unwrap();
        end.send_replace(Phase::Stopping);
        std::thread::sleep(Duration::from_millis(500));
        assert!(
            !server.is_finished(),
            "a reply under way was not let finish"
        );
        let t0 = std::time::Instant::now();
        end.send_replace(Phase::Cut);
        server.join().unwrap().unwrap();
        assert!(t0.elapsed() < LAST_WORDS + Duration::from_secs(5));
        assert!(closed.load(Ordering::SeqCst), "left before its cards");
        client.join().unwrap();
    }
}
