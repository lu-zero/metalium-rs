//! The card's calls: whose turn it is, a prompt's next chunk, a step of every reply.

use tt_models::generate::GenerateError;
use tt_models::pipeline::Prompted;

use super::request::{Live, Prefill};
use super::{Pick, Scheduler, SlotDecoder, IDLE_POSITION, IDLE_TOKEN};

/// The next card call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Turn {
    Prefill { staging: usize },
    Step,
    Nothing,
}

impl<D: SlotDecoder + ?Sized> Scheduler<'_, D> {
    pub(super) fn decoding(&self) -> bool {
        self.live.iter().any(Option::is_some)
    }

    pub(super) fn turn(&self) -> Turn {
        let n = self.prefills.len();
        let staging = (0..n)
            .map(|i| (self.next_staging + i) % n)
            .find(|&s| self.prefills[s].is_some());
        match staging {
            None if self.decoding() => Turn::Step,
            None => Turn::Nothing,
            Some(_) if self.decoding() && (self.step_due || !self.owed.is_zero()) => Turn::Step,
            Some(staging) => Turn::Prefill { staging },
        }
    }

    /// The next chunk of the prompt in `staging`, and at its end its first token and its commit.
    pub(super) fn prefill(&mut self, staging: usize) {
        let waited = self.decoding();
        let t0 = (self.now)();
        self.next_staging = (staging + 1) % self.prefills.len();
        if let Some(p) = self.prefills[staging].take() {
            self.prefill_chunk(staging, p);
        }
        if waited {
            self.owed += self.policy.owed((self.now)().saturating_sub(t0));
        }
        self.step_due = true;
    }

    fn prefill_chunk(&mut self, staging: usize, mut p: Prefill) {
        let n = p.request.prompt.len();
        let end = n.min(p.at.saturating_add(self.decoder.turn_rows(self.decoding())));
        let tokens = p.request.prompt[p.at..end].to_vec();
        let client = p.request.events.clone();
        let last = (end == n).then(|| p.request.pick());
        let is_last = last.is_some();
        // What the cache holds past `p.at` is this prompt's from here on, once the chunk is written.
        self.held[staging].truncate(p.at);
        let go_on = || !client.is_closed();
        let read = self
            .decoder
            .chunk_while(staging, &tokens, p.at, last, &go_on);
        let first = match read {
            Ok(Prompted::All(t)) => t,
            // Nobody waits for the rest, but the next may go on from what was read.
            Ok(Prompted::Part(n)) => return self.held[staging].extend(&tokens[..n]),
            Err(e) => {
                // Nothing says what a failed chunk wrote.
                self.held[staging].clear();
                p.request.fail("prefilling the prompt", &e);
                return self.failed(&e);
            }
        };
        self.held[staging].extend(&tokens);
        if !is_last {
            p.at = end;
            self.prefills[staging] = Some(p);
            return;
        }
        let Some(token) = first else {
            let e = GenerateError::Refused("a prompt's last chunk chose no token".into());
            return p.request.fail("prefilling the prompt", &e);
        };
        let token = match p.request.vet(self.decoder, p.slot, n - 1, token) {
            Ok((token, _)) => token,
            Err(e) => {
                p.request.fail("choosing the reply's first token", &e);
                return self.failed(&e);
            }
        };
        // The first token goes out before the commit, which a reply of one token does not need.
        if !p.request.take(token) || p.request.gone() {
            return;
        }
        // Its prompt is the last read of those the slots hold.
        self.used[p.slot] = self.turns;
        self.kept[p.slot].clear();
        if let Err(e) = self.decoder.commit(staging, p.slot, n) {
            p.request.fail("moving the prompt into its slot", &e);
            return self.failed(&e);
        }
        if self.decoder.keeps_slots() && n < self.decoder.max_len() {
            self.kept[p.slot].clone_from(&p.request.prompt);
        }
        self.live[p.slot] = Some(Live {
            request: p.request,
            token,
            position: n,
        });
    }

    /// The reply of `l`, in `slot`, gone on with by the tokens `next` that a step chose. One that ends
    /// here leaves its slot, and what was chosen after its end.
    fn went(&mut self, slot: usize, mut l: Live, next: &[i32]) -> Option<Live> {
        for &token in next {
            let (token, another) = match l.request.vet(self.decoder, slot, l.position, token) {
                Ok(t) => t,
                Err(e) => {
                    l.request
                        .fail("choosing a token the reply may go on with", &e);
                    self.failed(&e);
                    return None;
                }
            };
            l.token = token;
            l.position += 1;
            if !l.request.take(token) {
                return None;
            }
            if another {
                // The rest was chosen after the token that this one is instead of.
                self.kept[slot].truncate(l.position);
                break;
            }
        }
        Some(l)
    }

    /// One step of every live request: a token, as many as the decoder drafted right, or none yet.
    pub(super) fn step(&mut self) {
        let t0 = (self.now)();
        let n = self.live.len();
        let (mut tokens, mut positions) = (vec![IDLE_TOKEN; n], vec![IDLE_POSITION; n]);
        for (s, l) in self.live.iter().enumerate() {
            match l {
                Some(l) => (tokens[s], positions[s]) = (l.token, l.position),
                None if !self.kept[s].is_empty() => positions[s] = self.kept[s].len(),
                None => {}
            }
        }
        let mut picks: Vec<Option<Pick<'_>>> = self
            .live
            .iter_mut()
            .map(|l| l.as_mut().map(|l| l.request.pick()))
            .collect();
        let next = self.decoder.step(&tokens, &positions, &mut picks);
        drop(picks);
        let next = next.and_then(|v| match v.len() {
            got if got == n => Ok(v),
            got => Err(GenerateError::Refused(format!(
                "a step of {n} slots gave {got} slots' tokens"
            ))),
        });
        self.turns += 1;
        for s in (0..n).filter(|&s| self.live[s].is_some()) {
            self.used[s] = self.turns;
            match &next {
                Ok(next) if next[s].is_empty() => {}
                Ok(next) if self.decoder.keeps_slots() => {
                    self.kept[s].push(tokens[s]);
                    // Those after the reply's end too: they were fed.
                    self.kept[s].extend(&next[s][..next[s].len() - 1]);
                }
                Ok(_) => self.kept[s].clear(),
                // Nothing says what a failed step wrote.
                Err(_) => {
                    self.kept[s].clear();
                    if self.decoder.in_place() {
                        self.held[s].clear();
                    }
                }
            }
            // A full slot has no position after its sequence for a dummy, nor room to go on in.
            if self.kept[s].len() >= self.decoder.max_len() {
                self.kept[s].clear();
            }
        }
        match next {
            Ok(next) => {
                for (s, next) in next.into_iter().enumerate() {
                    if let Some(l) = self.live[s].take() {
                        self.live[s] = self.went(s, l, &next);
                    }
                }
            }
            Err(e) => {
                // It writes to idle slots too, but where prompts are read into them.
                if !self.decoder.in_place() {
                    self.kept.iter_mut().for_each(Vec::clear);
                }
                for l in self.live.iter_mut().filter_map(Option::take) {
                    l.request
                        .fail("a decode step failed for every reply in it", &e);
                }
                self.failed(&e);
            }
        }
        self.step_due = false;
        self.owed = self.owed.saturating_sub((self.now)().saturating_sub(t0));
    }
}
