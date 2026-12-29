//! A generator that plays written replies and needs no card ([`Player`]): the server around it, from
//! the scheduler to the protocols, is the real one, so a client's whole session can be tried or tested
//! against it (`tt-serve-scripted`).
//!
//! A reply is written as a message of the assistant's, and played in the model's own markup, which the
//! server then has to read as it reads the model's.

use std::cell::{Cell, RefCell};
use std::time::Duration;

use serde::Deserialize;
use serde_json::{json, Map, Value};
use tt_models::generate::GenerateError;

use crate::engine::Decoder;
use crate::slots::Pick;
use crate::text::{Text, TextError};

/// What is said, and to which prompts.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    /// Texts that the prompt holds, all of them; none, any prompt. The first rule that fits is played.
    #[serde(default)]
    pub when: Vec<String>,
    #[serde(default)]
    pub reasoning: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub calls: Vec<Call>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Call {
    pub name: String,
    pub arguments: Map<String, Value>,
}

/// A rule's reply where the prompt has opened the reasoning, or has not.
struct Lines {
    when: Vec<String>,
    /// As the model replies by default, and as it does asked not to reason.
    ids: [Vec<u32>; 2],
}

/// How fast a [`Player`] reads and writes, in tokens a second.
#[derive(Clone, Copy, Debug)]
pub struct Pace {
    pub read: f64,
    pub write: f64,
}

pub struct Player {
    text: Text,
    lines: Vec<Lines>,
    /// Whether a prompt of the default effort ends in the model's reasoning.
    opens: bool,
    max_len: usize,
    pace: Pace,
    /// What the cache would hold, by position.
    held: RefCell<Vec<u32>>,
    /// A prompt is being read, and this many of its tokens were held already.
    kept: Cell<Option<usize>>,
    prompt: Cell<usize>,
    reply: RefCell<Vec<u32>>,
}

impl Player {
    pub fn new(text: Text, rules: &[Rule], max_len: usize, pace: Pace) -> Result<Self, TextError> {
        let user = [json!({"role": "user", "content": "Hi"})];
        let mut quiet = Map::new();
        text.set_effort(&"none".into(), &mut quiet);
        let lines: Result<Vec<Lines>, TextError> = rules
            .iter()
            .map(|r| {
                let calls: Vec<Value> = r.calls.iter().enumerate().map(written).collect();
                let mut m = json!({"role": "assistant", "content": r.content});
                if !calls.is_empty() {
                    m["tool_calls"] = calls.into();
                }
                let without = text.reply_ids(&user, &[], &quiet, &m)?;
                if !r.reasoning.is_empty() {
                    m["reasoning_content"] = r.reasoning.clone().into();
                }
                let with = text.reply_ids(&user, &[], &Map::new(), &m)?;
                Ok(Lines {
                    when: r.when.clone(),
                    ids: [with, without],
                })
            })
            .collect();
        let asked = text.chat_ids(&user, &Map::new())?;
        let opens = text.reply(&asked).in_reasoning();
        Ok(Player {
            lines: lines?,
            opens,
            text,
            max_len,
            pace,
            held: RefCell::default(),
            kept: Cell::new(None),
            prompt: Cell::new(0),
            reply: RefCell::default(),
        })
    }

    /// What is played after `prompt`; an empty reply where no rule fits.
    fn choose(&self, prompt: &[u32]) -> Result<Vec<u32>, TextError> {
        let asked = self.text.decode(prompt)?;
        let fits = |l: &&Lines| l.when.iter().all(|w| asked.contains(w));
        let quiet = self.text.reply(prompt).in_reasoning() != self.opens;
        let lines = self.lines.iter().find(fits);
        Ok(lines.map_or(Vec::new(), |l| l.ids[usize::from(quiet)].clone()))
    }

    fn played(&self, i: usize) -> i32 {
        let end = self.text.stops().first().copied().unwrap_or(0);
        self.reply.borrow().get(i).copied().unwrap_or(end) as i32
    }
}

fn written((i, c): (usize, &Call)) -> Value {
    let arguments = Value::from(c.arguments.clone()).to_string();
    json!({"id": format!("call_{i}"), "type": "function",
        "function": {"name": c.name, "arguments": arguments}})
}

fn wait(tokens: usize, a_second: f64) {
    std::thread::sleep(Duration::from_secs_f64(tokens as f64 / a_second));
}

impl Decoder for Player {
    fn max_len(&self) -> usize {
        self.max_len
    }

    fn chunk_rows(&self) -> usize {
        64
    }

    fn resumes(&self, common: usize) -> usize {
        common - common % self.chunk_rows()
    }

    fn read(
        &self,
        tokens: &[i32],
        start: usize,
        last: Option<Pick<'_>>,
    ) -> Result<Option<i32>, GenerateError> {
        wait(tokens.len(), self.pace.read);
        let mut held = self.held.borrow_mut();
        // A prompt whose client left is not read to its end: the next does not begin where it stopped.
        let going_on = self.kept.get().filter(|_| start == held.len());
        let kept = going_on.unwrap_or(start);
        held.truncate(start);
        held.extend(tokens.iter().map(|&t| t as u32));
        self.kept.set(last.is_none().then_some(kept));
        if last.is_none() {
            return Ok(None);
        }
        let reply = self.choose(&held);
        *self.reply.borrow_mut() = reply.map_err(|e| GenerateError::Refused(e.to_string()))?;
        self.prompt.set(held.len());
        let all = held.len();
        tracing::info!("a prompt of {all} tokens, {kept} of them held");
        Ok(Some(self.played(0)))
    }

    /// The written reply gone on with from its next token that is allowed: a text before a call that must
    /// come first is not said.
    fn choose_again(
        &self,
        position: usize,
        allowed: &dyn Fn(usize) -> bool,
        _: Pick<'_>,
    ) -> Result<i32, GenerateError> {
        let at = position + 1 - self.prompt.get();
        let mut reply = self.reply.borrow_mut();
        let left = reply.get(at..).unwrap_or_default();
        let end = self.text.stops().first().copied().unwrap_or(0);
        let next = left.iter().position(|&t| allowed(t as usize));
        match next {
            Some(n) => drop(reply.drain(at..at + n)),
            None if allowed(end as usize) => reply.truncate(at),
            None => {
                return Err(GenerateError::Refused(
                    "nothing left of the written reply is what the request asks for".into(),
                ))
            }
        }
        drop(reply);
        Ok(self.played(at))
    }

    fn next(&self, token: i32, position: usize, _: Pick<'_>) -> Result<i32, GenerateError> {
        wait(1, self.pace.write);
        let mut held = self.held.borrow_mut();
        held.truncate(position);
        held.push(token as u32);
        Ok(self.played(position + 1 - self.prompt.get()))
    }
}
