//! What is known of the requests as they run, and the limits they are held to: a line of log a request,
//! the counts `GET /metrics` gives, a queue that does not grow without end, and a reply that repeats
//! itself for ever ended. All of it on the way from the engine to a request's handler ([`Running`]);
//! no request's text is kept or logged.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use tokio::sync::mpsc::UnboundedReceiver;
use tracing::{info, warn, Span};

use crate::engine::{Event, Finish};
use crate::stuck::Circle;

/// What a server holds its requests to.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Requests that may wait for their first token at once; one more is told to come again.
    pub waiting: usize,
    /// The longest reply, in tokens, of a request that does not say.
    pub reply: usize,
    /// How often the same calls may be made in a row with the same results ([`crate::stuck`]) before a
    /// request is refused; `None` is without end.
    pub same_calls: Option<usize>,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            waiting: 32,
            reply: 32_768,
            same_calls: None,
        }
    }
}

/// The bounds of [`Counts::first`]'s buckets, in seconds.
const BOUNDS: [f64; 10] = [0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0];

#[derive(Debug, Default)]
struct Counts {
    /// By how they ended.
    ended: BTreeMap<&'static str, u64>,
    refused: u64,
    circles: u64,
    waiting: usize,
    replying: usize,
    prompt_tokens: u64,
    cached_tokens: u64,
    reply_tokens: u64,
    /// Replies whose first token came within each of [`BOUNDS`], and all of them.
    first: [u64; BOUNDS.len()],
    firsts: u64,
    first_secs: f64,
    /// Time spent on replies after their first token.
    reply_secs: f64,
    /// When the engine last sent anything, or was first given something to do.
    heard: Option<Instant>,
}

/// The state every request's handler shares.
#[derive(Debug, Default)]
pub struct Watch {
    limits: Limits,
    counts: Arc<Mutex<Counts>>,
}

fn lock(counts: &Mutex<Counts>) -> MutexGuard<'_, Counts> {
    // Counts are whole whatever a holder did.
    counts.lock().unwrap_or_else(|e| e.into_inner())
}

impl Watch {
    pub fn new(limits: Limits) -> Self {
        Watch {
            limits,
            counts: Arc::default(),
        }
    }

    pub fn limits(&self) -> Limits {
        self.limits
    }

    /// Note that a request's agent goes round in a circle; whether that is to end.
    pub fn circles(&self, c: &Circle) -> bool {
        let over = self.limits.same_calls.is_some_and(|n| c.times >= n);
        if over || c.told() {
            lock(&self.counts).circles += 1;
            let ends = if over { ": refused" } else { "" };
            warn!(
                "an agent has made the same call {} times with the same result: {}{ends}",
                c.times, c.calls
            );
        }
        over
    }

    /// Take a place for a request of `prompt` tokens, `rx` its events; `None` where too many wait.
    pub fn enter(&self, prompt: usize, rx: UnboundedReceiver<Event>) -> Option<Running> {
        let mut c = lock(&self.counts);
        if c.waiting >= self.limits.waiting {
            c.refused += 1;
            return None;
        }
        if c.waiting + c.replying == 0 {
            c.heard = Some(Instant::now());
        }
        c.waiting += 1;
        c.prompt_tokens += prompt as u64;
        Some(Running {
            rx,
            counts: self.counts.clone(),
            prompt,
            cached: Arc::default(),
            reply: 0,
            begun: Instant::now(),
            first: None,
            ended: None,
            echo: Echo::default(),
            span: Span::current(),
        })
    }

    /// The counts in Prometheus' text format.
    pub fn metrics(&self) -> String {
        let c = lock(&self.counts);
        let mut out = String::new();
        let mut say = |name: &str, kind: &str, help: &str, values: &[(String, f64)]| {
            let _ = writeln!(
                out,
                "# HELP tt_serve_{name} {help}\n# TYPE tt_serve_{name} {kind}"
            );
            for (labels, v) in values {
                let _ = writeln!(out, "tt_serve_{name}{labels} {v}");
            }
        };
        let one = |v: f64| vec![(String::new(), v)];
        let ended: Vec<_> = c
            .ended
            .iter()
            .map(|(how, n)| (format!("{{end=\"{how}\"}}"), *n as f64))
            .collect();
        say(
            "requests_total",
            "counter",
            "Requests ended, by how.",
            &ended,
        );
        let help = "Requests refused because too many were waiting.";
        say("refused_total", "counter", help, &one(c.refused as f64));
        let help = "Requests found to end in the same calls again and again, at 4 times, 8, 16 and so on, or refused for it.";
        say(
            "repeated_calls_total",
            "counter",
            help,
            &one(c.circles as f64),
        );
        let help = "Requests waiting for their first token.";
        say("waiting", "gauge", help, &one(c.waiting as f64));
        let help = "Requests whose reply is being written.";
        say("replying", "gauge", help, &one(c.replying as f64));
        let help = "Tokens of the prompts taken.";
        say(
            "prompt_tokens_total",
            "counter",
            help,
            &one(c.prompt_tokens as f64),
        );
        let help =
            "Tokens of the prompts that were not read again: an earlier one began with them.";
        say(
            "cached_tokens_total",
            "counter",
            help,
            &one(c.cached_tokens as f64),
        );
        let help = "Tokens of the replies.";
        say(
            "reply_tokens_total",
            "counter",
            help,
            &one(c.reply_tokens as f64),
        );
        let help = "Time spent on replies after their first token.";
        say("reply_seconds_total", "counter", help, &one(c.reply_secs));
        let busy = c.waiting + c.replying > 0;
        let silent = c
            .heard
            .filter(|_| busy)
            .map_or(0.0, |t| t.elapsed().as_secs_f64());
        let help = "How long the engine has sent nothing with requests to serve: a long prompt, or a hang.";
        say("silent_seconds", "gauge", help, &one(silent));
        let help = "From a request to its reply's first token.";
        let bounds = BOUNDS.iter().zip(c.first).map(|(b, n)| (b.to_string(), n));
        let buckets: Vec<_> = bounds
            .chain([("+Inf".to_owned(), c.firsts)])
            .map(|(b, n)| (format!("_bucket{{le=\"{b}\"}}"), n as f64))
            .chain([
                ("_sum".to_owned(), c.first_secs),
                ("_count".to_owned(), c.firsts as f64),
            ])
            .collect();
        say("first_token_seconds", "histogram", help, &buckets);
        out
    }
}

/// A request the engine has: its events, seen on their way. Dropped, it ends the engine's run.
pub struct Running {
    rx: UnboundedReceiver<Event>,
    counts: Arc<Mutex<Counts>>,
    prompt: usize,
    /// Those of the prompt that were not read again, once the engine has said.
    cached: Arc<AtomicUsize>,
    reply: usize,
    begun: Instant,
    first: Option<Instant>,
    /// How it ended, once it has.
    ended: Option<&'static str>,
    echo: Echo,
    /// The request's own, for the lines said of it later.
    span: Span,
}

impl Running {
    /// Where the engine says how much of the prompt it goes on from ([`crate::engine::Job::cached`]).
    pub fn told(&self) -> Arc<AtomicUsize> {
        self.cached.clone()
    }

    /// The prompt's tokens that were not read again.
    pub fn cached(&self) -> usize {
        self.cached.load(Ordering::Relaxed)
    }

    /// The request's next event. A reply that only repeats itself ends here, as one of full length.
    pub async fn recv(&mut self) -> Option<Event> {
        let event = self.rx.recv().await;
        let now = Instant::now();
        let mut c = lock(&self.counts);
        c.heard = Some(now);
        match event {
            Some(Event::Token(t)) => {
                self.reply += 1;
                c.reply_tokens += 1;
                if self.first.is_none() {
                    self.first = Some(now);
                    c.cached_tokens += self.cached.load(Ordering::Relaxed) as u64;
                    c.waiting -= 1;
                    c.replying += 1;
                    let took = (now - self.begun).as_secs_f64();
                    c.firsts += 1;
                    c.first_secs += took;
                    let within = c.first.iter_mut().zip(BOUNDS).filter(|(_, b)| took <= *b);
                    within.for_each(|(n, _)| *n += 1);
                }
                if self.echo.push(t) {
                    self.ended = Some("repeating");
                    return Some(Event::End(Finish::Length));
                }
            }
            Some(Event::Failed(ref why)) => {
                // The client is told too, but a server's log must say it by itself.
                warn!(parent: &self.span, "the reply failed: {why}");
                self.ended = Some("failed");
            }
            None => self.ended = Some("failed"),
            Some(Event::End(_)) => {}
        }
        event
    }

    /// The reply ended, `how` its finish reason, or `cut` with the server.
    pub fn end(&mut self, how: &'static str) {
        self.ended.get_or_insert(how);
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        let how = self.ended.unwrap_or("left");
        let mut c = lock(&self.counts);
        *c.ended.entry(how).or_default() += 1;
        let total = self.begun.elapsed().as_secs_f64();
        let Some(first) = self.first else {
            c.waiting -= 1;
            drop(c);
            info!(
                parent: &self.span,
                "{how}: {} tokens in, none out, {total:.1} s",
                self.prompt
            );
            return;
        };
        c.replying -= 1;
        let writing = first.elapsed().as_secs_f64();
        c.reply_secs += writing;
        drop(c);
        let ms = 1e3 * writing / self.reply.saturating_sub(1).max(1) as f64;
        info!(
            parent: &self.span,
            "{how}: {} tokens in ({} of them kept from before), {} out; the first after {:.1} s, then {ms:.1} ms each",
            self.prompt,
            self.cached(),
            self.reply,
            total - writing
        );
    }
}

/// Whether a reply's tokens have come to repeat themselves: at least [`Echo::LONG`] of them, and
/// [`Echo::TIMES`] times over, the same up to [`Echo::PERIOD`] tokens again and again. A model does not leave
/// that by itself, and its reply would go on to the end of the context. Written on purpose, that much of
/// one thing exactly is a file to be made by a program.
#[derive(Debug, Default)]
struct Echo {
    tokens: Vec<u32>,
    /// For the period being followed: its length, and how many tokens have kept to it.
    period: usize,
    kept: usize,
}

impl Echo {
    const LONG: usize = 2_048;
    const TIMES: usize = 8;
    const PERIOD: usize = 256;

    fn push(&mut self, t: u32) -> bool {
        let n = self.tokens.len();
        if self.period > 0 && self.tokens[n - self.period] == t {
            self.kept += 1;
        } else {
            (self.period, self.kept) = (0, 0);
        }
        self.tokens.push(t);
        // Looked for now and then: a loop goes on.
        if self.period == 0 && self.tokens.len() % 64 == 0 {
            let all = &self.tokens[..];
            let holds = |&p: &usize| {
                all.len() >= 3 * p && {
                    let (tail, before) = (&all[all.len() - 2 * p..], &all[all.len() - 3 * p..]);
                    tail == &before[..2 * p]
                }
            };
            if let Some(p) = (1..=Self::PERIOD).find(holds) {
                (self.period, self.kept) = (p, 2 * p);
            }
        }
        // What is further back is not looked at again.
        if self.tokens.len() > 8 * Self::PERIOD {
            self.tokens.drain(..4 * Self::PERIOD);
        }
        self.period > 0 && self.kept >= Self::LONG.max(Self::TIMES * self.period)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::mpsc::unbounded_channel;

    /// The token at which `tokens` are found to repeat.
    fn found(tokens: impl Iterator<Item = u32>) -> Option<usize> {
        let mut e = Echo::default();
        tokens.take(20_000).position(|t| e.push(t))
    }

    #[test]
    fn a_reply_that_repeats_itself_is_found_and_no_other() {
        for period in [1, 2, 7, 64, 100, 255, 256] {
            let at = found((0..500).chain((0..).map(|i| 1_000 + i % period))).unwrap();
            let least = 500 + Echo::LONG;
            assert!((least..least + 1_000).contains(&at), "{period}: {at}");
        }
        // A longer period; one that changes a little each time, as a list's numbers do; and a run that is long
        // and ends.
        assert_eq!(found((0..).map(|i| i % 257)), None);
        assert_eq!(
            found((0..).map(|i| if i % 20 == 0 { i } else { i % 20 })),
            None
        );
        assert_eq!(
            found((0..).map(|i| if i % 2_000 == 0 { i } else { 7 })),
            None
        );
    }

    #[tokio::test]
    async fn requests_are_counted_from_the_queue_to_their_end() {
        let watch = Watch::new(Limits {
            waiting: 2,
            ..Limits::default()
        });
        let has = |line: &str| {
            let m = watch.metrics();
            assert!(m.lines().any(|l| l == line), "{line} in\n{m}");
        };
        let enter = || {
            let (tx, rx) = unbounded_channel();
            watch.enter(10, rx).map(|r| (tx, r))
        };
        let (tx, mut one) = enter().unwrap();
        let (_tx2, two) = enter().unwrap();
        assert!(enter().is_none(), "a third waits");
        has("tt_serve_refused_total 1");
        has("tt_serve_waiting 2");
        tx.send(Event::Token(5)).unwrap();
        assert_eq!(one.recv().await, Some(Event::Token(5)));
        has("tt_serve_waiting 1");
        has("tt_serve_replying 1");
        has("tt_serve_first_token_seconds_bucket{le=\"0.25\"} 1");
        // One that is written to no longer waits: there is a place again.
        let (tx3, mut three) = enter().unwrap();
        one.end("stop");
        drop((one, two));
        drop(tx3);
        assert_eq!(three.recv().await, None);
        drop(three);
        has("tt_serve_requests_total{end=\"stop\"} 1");
        has("tt_serve_requests_total{end=\"left\"} 1");
        has("tt_serve_requests_total{end=\"failed\"} 1");
        has("tt_serve_waiting 0");
        has("tt_serve_replying 0");
        has("tt_serve_prompt_tokens_total 30");
        has("tt_serve_reply_tokens_total 1");
        has("tt_serve_silent_seconds 0");
    }

    #[tokio::test]
    async fn a_reply_that_repeats_itself_ends() {
        let watch = Watch::default();
        let (tx, rx) = unbounded_channel();
        let mut r = watch.enter(1, rx).unwrap();
        (0..5_000).for_each(|_| tx.send(Event::Token(7)).unwrap());
        let mut n = 0;
        while let Some(Event::Token(_)) = r.recv().await {
            n += 1;
        }
        assert!((2_000..3_000).contains(&n), "{n}");
        r.end("length");
        drop(r);
        assert!(tx.is_closed());
        assert!(watch.metrics().contains("{end=\"repeating\"} 1"));
    }
}
