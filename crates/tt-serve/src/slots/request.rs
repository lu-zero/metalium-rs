//! A request from its arrival to its end: waiting, being read ([`Prefill`]), decoding ([`Live`]).

use std::sync::atomic::AtomicUsize;
use std::sync::Arc;

use tokio::sync::mpsc::UnboundedSender;
use tt_models::generate::{Draws, GenerateError, Sampler};

use super::{Pick, SlotDecoder};
use crate::engine::{budget, Event, Finish, Job};
use crate::grammar::Rules;
use crate::text::TextError;

/// A request that was not refused.
pub(super) struct Request {
    pub(super) prompt: Vec<i32>,
    sampler: Sampler,
    draws: Draws,
    stops: Vec<u32>,
    /// Where the reply is in what it may say.
    rules: Option<Rules>,
    /// Tokens the reply may still take; at least 1.
    left: usize,
    pub(super) cached: Arc<AtomicUsize>,
    pub(super) events: UnboundedSender<Event>,
    /// Its place in the order of arrival.
    pub(super) order: u64,
    /// Prompt tokens it may still let others read ahead of it; `None` until one first does.
    pub(super) patience: Option<usize>,
}

impl Request {
    /// `job`, or `None` where it was refused (and told so).
    pub(super) fn new(job: Job, max_len: usize) -> Option<Request> {
        let left = match budget(&job, max_len) {
            Ok(b) => b,
            Err(why) => {
                let _ = job.events.send(Event::Failed(why));
                return None;
            }
        };
        let seed = match job.sampler {
            Sampler::Sample { seed, .. } => seed,
            Sampler::Greedy => 0,
        };
        Some(Request {
            prompt: job.prompt.iter().map(|&t| t as i32).collect(),
            sampler: job.sampler,
            draws: Draws::new(seed),
            stops: job.stops,
            rules: job.rules,
            left,
            cached: job.cached,
            events: job.events,
            order: 0,
            patience: None,
        })
    }

    pub(super) fn pick(&mut self) -> Pick<'_> {
        Pick {
            sampler: &self.sampler,
            draws: &mut self.draws,
        }
    }

    /// The `token` chosen after the one fed at `position` in `slot`, or where the reply may not go on with
    /// it, another that `decoder` chooses, and that it is another.
    pub(super) fn vet<D: SlotDecoder + ?Sized>(
        &mut self,
        decoder: &D,
        slot: usize,
        position: usize,
        token: i32,
    ) -> Result<(i32, bool), GenerateError> {
        let Some(rules) = &mut self.rules else {
            return Ok((token, false));
        };
        let failed = |e: TextError| GenerateError::Refused(e.to_string());
        if rules.take(token as u32).map_err(failed)? {
            return Ok((token, false));
        }
        let mask = rules.mask().map_err(failed)?;
        let pick = Pick {
            sampler: &self.sampler,
            draws: &mut self.draws,
        };
        let token = decoder.choose_again(slot, position, &|t| mask.allows(t as u32), pick)?;
        match rules.take(token as u32).map_err(failed)? {
            true => Ok((token, true)),
            false => Err(GenerateError::Refused(format!(
                "token {token} was chosen again and is not allowed"
            ))),
        }
    }

    /// Send the token chosen for it, or its end. Whether the reply goes on.
    pub(super) fn take(&mut self, token: i32) -> bool {
        let id = token as u32;
        if self.stops.contains(&id) {
            let _ = self.events.send(Event::End(Finish::Stop));
            return false;
        }
        if self.events.send(Event::Token(id)).is_err() {
            return false;
        }
        self.left -= 1;
        if self.left == 0 {
            let _ = self.events.send(Event::End(Finish::Length));
        }
        self.left > 0
    }

    pub(super) fn fail(self, what: &str, e: &GenerateError) {
        let _ = self.events.send(Event::Failed(format!("{what}: {e}")));
    }

    pub(super) fn gone(&self) -> bool {
        self.events.is_closed()
    }
}

/// A request whose prompt is part-way into a staging cache.
pub(super) struct Prefill {
    pub(super) request: Request,
    /// The slot kept for it.
    pub(super) slot: usize,
    /// Prompt tokens already in the staging cache: whole chunks.
    pub(super) at: usize,
}

impl Prefill {
    /// Prompt tokens left to read.
    pub(super) fn left(&self) -> usize {
        self.request.prompt.len() - self.at
    }
}

/// A request that is decoding.
pub(super) struct Live {
    pub(super) request: Request,
    /// Its latest token, not yet fed, and the position it goes to.
    pub(super) token: i32,
    pub(super) position: usize,
}
