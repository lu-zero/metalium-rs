//! Several clients at once, one that leaves, a server that is stopped or full.

use super::*;

/// Three slots whose replies are `Canned`'s, each slot on its own: a slot is fed back the token it
/// was given, at the position after its last. Its requests' tokens come in the same steps.
struct CannedSlots {
    reply: Vec<i32>,
    staged: Cell<usize>,
    /// Each slot's prompt.
    prompts: [Cell<usize>; 3],
    most: Arc<std::sync::atomic::AtomicUsize>,
}

impl SlotDecoder for CannedSlots {
    fn slots(&self) -> usize {
        3
    }
    fn max_len(&self) -> usize {
        512
    }
    fn chunk_rows(&self) -> usize {
        16
    }
    fn chunk(
        &self,
        _: usize,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError> {
        // Long enough for the other requests to arrive.
        std::thread::sleep(std::time::Duration::from_millis(20));
        self.staged.set(start + tokens.len());
        Ok(last.map(|_| self.reply[0]))
    }
    fn commit(&self, _: usize, slot: usize, len: usize) -> Result<(), GenerateError> {
        assert_eq!(len, self.staged.get());
        self.prompts[slot].set(len);
        Ok(())
    }
    fn step(
        &self,
        tokens: &[i32],
        positions: &[usize],
        picks: &mut [Option<Pick<'_>>],
    ) -> Result<Vec<Vec<i32>>, GenerateError> {
        let live = picks.iter().flatten().count();
        self.most
            .fetch_max(live, std::sync::atomic::Ordering::Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(20));
        let next = |s: usize| {
            let i = positions[s] + 1 - self.prompts[s].get();
            assert_eq!(tokens[s], self.reply[i - 1], "slot {s}");
            self.reply[i]
        };
        Ok((0..3)
            .map(|s| vec![if picks[s].is_some() { next(s) } else { 0 }])
            .collect())
    }
}

#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn several_clients_are_answered_at_once() {
    let m = Model::Smollm2_1_7bInstruct;
    let text = Text::open(&m.dir(), m.family()).unwrap();
    let mut reply: Vec<i32> = text
        .encode(REPLY)
        .unwrap()
        .iter()
        .map(|&t| t as i32)
        .collect();
    reply.push(END);
    let (app, jobs) = app(m.name(), text, 512);
    let most = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let seen = most.clone();
    std::thread::spawn(move || {
        let d = CannedSlots {
            reply,
            staged: Cell::new(0),
            prompts: Default::default(),
            most: seen,
        };
        slots::run(&d, jobs, Policy::default(), &|_| None)
    });
    let ask = |i: usize| {
        let words = "word ".repeat(10 * i);
        let body = json!({"messages": [{"role": "user", "content": words}], "stream": i % 2 == 0});
        let app = app.clone();
        async move { post(&app, "/v1/chat/completions", chat(body)).await }
    };
    let (a, b, c, d) = tokio::join!(ask(1), ask(2), ask(3), ask(4));
    for (i, (status, body)) in [a, b, c, d].into_iter().enumerate() {
        assert_eq!(status, StatusCode::OK, "{body}");
        let text: String = if i % 2 == 0 {
            let v: Value = serde_json::from_str(&body).unwrap();
            v["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .into()
        } else {
            let of = |e: &Value| {
                e["choices"][0]["delta"]["content"]
                    .as_str()
                    .map(String::from)
            };
            events(&body).iter().filter_map(of).collect()
        };
        assert_eq!(text, REPLY, "request {i}");
    }
    let most = most.load(std::sync::atomic::Ordering::Relaxed);
    assert!(most >= 2, "{most} at once");
}

/// A client that leaves before its first token (in the queue, in a long prefill) is seen to leave.
#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn a_streaming_client_that_leaves_before_a_token_is_seen_to_leave() {
    let m = Model::Smollm2_1_7bInstruct;
    let text = Text::open(&m.dir(), m.family()).unwrap();
    let (app, jobs) = app(m.name(), text, 512);
    let r = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .body(Body::from(chat(json!({"stream": true})).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    // The first event (the role) read: the server now waits for a token.
    let mut body = r.into_body();
    let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
    assert!(first.starts_with(b"data: "), "{first:?}");
    let job = jobs.recv().unwrap();
    assert!(!job.events.is_closed());
    drop(body);
    tokio::time::timeout(std::time::Duration::from_secs(10), job.events.closed())
        .await
        .expect("the engine was not told");
}

/// A server being stopped lets the replies under way go on and takes no other; cut, it ends them with
/// an error their clients can read, and tells the engine.
#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn a_stopped_server_finishes_or_cuts_its_replies_and_takes_no_more() {
    let m = Model::Smollm2_1_7bInstruct;
    let text = Text::open(&m.dir(), m.family()).unwrap();
    let hello = text.encode("Hello").unwrap()[0];
    let (end, stop) = Stop::channel();
    let (app, jobs) = app_until(m.name(), text, 512, stop);
    let ask = |stream: bool| {
        let (app, body) = (app.clone(), chat(json!({"stream": stream})));
        tokio::spawn(async move { post(&app, "/v1/chat/completions", body).await })
    };
    let next = || async {
        loop {
            match jobs.try_recv() {
                Ok(job) => return job,
                Err(_) => tokio::time::sleep(std::time::Duration::from_millis(1)).await,
            }
        }
    };
    let finishes = ask(true);
    let job = next().await;
    let (streamed, whole) = (ask(true), ask(false));
    let cut = [next().await, next().await];

    end.send_replace(Phase::Stopping);
    let (status, body) = ask(false).await.unwrap();
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body.contains("the server is stopping"), "{body}");
    assert!(jobs.try_recv().is_err(), "a refused request was queued");
    for j in [&job, &cut[0], &cut[1]] {
        j.events.send(Event::Token(hello)).unwrap();
    }
    job.events.send(Event::End(Finish::Stop)).unwrap();
    let (_, body) = finishes.await.unwrap();
    assert!(body.contains("Hello") && !body.contains("error"), "{body}");
    assert!(!streamed.is_finished() && !whole.is_finished());

    end.send_replace(Phase::Cut);
    let (_, body) = streamed.await.unwrap();
    assert!(body.contains("the server is stopping"), "{body}");
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
    let (status, body) = whole.await.unwrap();
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert!(cut.iter().all(|j| j.events.is_closed()));
}

/// Past its limit a queue refuses, in each API's shape and with when to come again; the requests are
/// counted; and a reply whose length nobody gave has the server's.
#[tokio::test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "reads vendor/weights/smollm2-1.7b-instruct"
)]
async fn a_full_queue_refuses_and_the_requests_are_counted() {
    let m = Model::Smollm2_1_7bInstruct;
    let (jobs, held) = mpsc::channel::<Job>();
    let app = router(Arc::new(AppState {
        model: m.name().into(),
        text: Text::open(&m.dir(), m.family()).unwrap(),
        jobs,
        max_len: 100_000,
        chooses_again: false,
        created: 0,
        watch: Watch::new(Limits {
            waiting: 1,
            reply: 123,
            same_calls: None,
        }),
        stop: Stop::never(),
    }));
    let first = tokio::spawn({
        let app = app.clone();
        async move { post(&app, "/v1/chat/completions", chat(json!({}))).await }
    });
    let job = tokio::task::spawn_blocking(move || (held.recv().unwrap(), held));
    let (job, _held) = job.await.unwrap();
    assert_eq!(job.max_tokens, 123);
    for (path, kind) in [
        ("/v1/chat/completions", "rate_limit_exceeded"),
        ("/v1/messages", "rate_limit_error"),
    ] {
        let ask = Request::post(path)
            .header("content-type", "application/json")
            .body(Body::from(chat(json!({})).to_string()));
        let r = app.clone().oneshot(ask.unwrap()).await.unwrap();
        assert_eq!(r.status(), StatusCode::TOO_MANY_REQUESTS, "{path}");
        assert_eq!(r.headers()["retry-after"], "10");
        let body = r.into_body().collect().await.unwrap().to_bytes();
        assert!(String::from_utf8_lossy(&body).contains(kind), "{path}");
    }
    job.events.send(Event::Token(7)).unwrap();
    job.events.send(Event::End(Finish::Stop)).unwrap();
    assert_eq!(first.await.unwrap().0, StatusCode::OK);
    let r = Request::get("/metrics").body(Body::empty()).unwrap();
    let r = app.clone().oneshot(r).await.unwrap();
    let body = r.into_body().collect().await.unwrap().to_bytes();
    let said = String::from_utf8_lossy(&body);
    for line in [
        "tt_serve_refused_total 2",
        "tt_serve_requests_total{end=\"stop\"} 1",
        "tt_serve_reply_tokens_total 1",
        "tt_serve_waiting 0",
    ] {
        assert!(said.lines().any(|l| l == line), "{line} in\n{said}");
    }
}
