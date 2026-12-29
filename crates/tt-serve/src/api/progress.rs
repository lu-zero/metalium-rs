//! A request on its way: queued on the engine, and its reply as that gives it.

use tokio::sync::mpsc::unbounded_channel;
use tracing::debug;

use super::request::Settings;
use super::{ApiError, AppState};
use crate::engine::{room, Event, Finish, Job};
use crate::stop::Phase;
use crate::text::{Delta, Reply, StopStrings};
use crate::watch::Running;

/// A request's reply as it arrives from the engine: text by field, OpenAI's finish reason, the
/// tokens counted.
pub(super) struct Progress<'t> {
    reply: Reply<'t>,
    pub(super) stops: StopStrings,
    pub(super) completion_tokens: usize,
    /// Those of them that were reasoning.
    pub(super) reasoning_tokens: usize,
    one_call: bool,
    /// The reply has called a tool.
    called: bool,
}

pub(super) enum Step {
    More(Delta),
    Done(Delta, &'static str),
    Failed(String),
}

impl<'t> Progress<'t> {
    pub(super) fn new(state: &'t AppState, prompt: &[u32], raw: bool, settings: &Settings) -> Self {
        Progress {
            reply: match raw {
                true => state.text.reply_raw(),
                false => state.text.reply_with(prompt, &settings.tools),
            },
            stops: StopStrings::new(settings.stops.clone()),
            completion_tokens: 0,
            reasoning_tokens: 0,
            one_call: settings.one_call,
            called: false,
        }
    }

    pub(super) fn on(&mut self, event: Option<Event>) -> Step {
        match event {
            Some(Event::Token(id)) => {
                self.completion_tokens += 1;
                self.reasoning_tokens += usize::from(self.reply.in_reasoning());
                let mut d = match self.reply.push(id) {
                    Ok(d) => d,
                    Err(e) => return Step::Failed(e.to_string()),
                };
                let (content, hit) = self.stops.push(&d.content);
                d.content = content;
                self.called |= !d.calls.is_empty();
                if hit {
                    Step::Done(d, "stop")
                } else if self.one_call && self.called {
                    d.calls.truncate(1);
                    d.content.push_str(&self.stops.finish());
                    Step::Done(d, "tool_calls")
                } else {
                    Step::More(d)
                }
            }
            Some(Event::End(finish)) => {
                let mut d = match self.reply.finish() {
                    Ok(d) => d,
                    Err(e) => return Step::Failed(e.to_string()),
                };
                let (mut content, hit) = self.stops.push(&d.content);
                if !hit {
                    content.push_str(&self.stops.finish());
                }
                d.content = content;
                if self.one_call {
                    d.calls.truncate(1);
                }
                self.called |= !d.calls.is_empty();
                let reason = match (hit, finish) {
                    (false, Finish::Stop) if self.called => "tool_calls",
                    (true, _) | (false, Finish::Stop) => "stop",
                    (false, Finish::Length) => "length",
                };
                Step::Done(d, reason)
            }
            Some(Event::Failed(e)) => Step::Failed(e),
            None => Step::Failed("the engine stopped".into()),
        }
    }
}

/// Queue a request on the engine.
pub(super) fn submit(
    state: &AppState,
    prompt: &[u32],
    settings: &Settings,
) -> Result<Running, ApiError> {
    if room(prompt.len(), state.max_len) == 0 {
        return Err(ApiError {
            code: Some("context_length_exceeded"),
            param: Some("messages"),
            ..ApiError::invalid(format!(
                "a prompt of {} tokens: this model's context holds {} positions",
                prompt.len(),
                state.max_len
            ))
        });
    }
    if state.stop.phase() >= Phase::Stopping {
        return Err(ApiError::stopping());
    }
    if let Some(c) = &settings.circle {
        if state.watch.circles(c) {
            return Err(ApiError {
                code: Some("repeated_tool_calls"),
                ..ApiError::invalid(format!(
                    "the same call ({}) was made {} times in a row with the same result: this server \
                     goes on for {} (--same-calls)",
                    c.calls,
                    c.times,
                    state.watch.limits().same_calls.unwrap_or_default()
                ))
            });
        }
    }
    debug!(
        "a prompt of {} tokens, {} at most in reply, {:?}, {} tools, streamed: {}",
        prompt.len(),
        settings.max_tokens,
        settings.sampler,
        settings.tools.len(),
        settings.stream
    );
    let rules = settings.rules(state, prompt)?;
    let (tx, rx) = unbounded_channel();
    let running = state.watch.enter(prompt.len(), rx);
    let running = running.ok_or_else(|| ApiError::busy(state.watch.limits().waiting))?;
    state
        .jobs
        .send(Job {
            prompt: prompt.to_vec(),
            max_tokens: settings.max_tokens,
            sampler: settings.sampler,
            stops: state.text.stops().to_vec(),
            rules,
            cached: running.told(),
            events: tx,
        })
        .map_err(|_| ApiError::server("the engine stopped"))?;
    Ok(running)
}
