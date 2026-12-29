//! A reply's ids as OpenAI's fields, a token at a time: which of them each token's text goes to, by the
//! markup of the model's [`Family`].

use serde_json::Value as Json;

use super::{Family, Text, TextError};
use crate::tools::{self, Format, ToolCall};

/// Which field of OpenAI's reply a token's text goes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Channel {
    Content,
    Reasoning,
    /// A tool call, read once it ends ([`Format`]).
    Call,
    /// Markup: a message's header, a tool call where none was declared, between parts.
    Hidden,
}

impl Text {
    /// A parser of the reply that follows `prompt`: where a template opened the reasoning in the
    /// prompt (Qwen3.5's `<think>\n`), the reply starts in it.
    pub fn reply(&self, prompt: &[u32]) -> Reply<'_> {
        self.reply_with(prompt, &[])
    }

    /// [`Self::reply`] of a request that declared `tools`: its calls are read, their arguments by the
    /// tools' schemas. With none declared a call is what the model's own markup makes of it.
    pub fn reply_with(&self, prompt: &[u32], tools: &[Json]) -> Reply<'_> {
        let channel = match self.family {
            Family::Plain => Channel::Content,
            Family::Think | Family::ThinkLiteral => {
                let (open, close) = (self.controls.think_open, self.controls.think_close);
                match prompt
                    .iter()
                    .rev()
                    .find(|&&t| Some(t) == open || Some(t) == close)
                {
                    Some(&t) if Some(t) == open => Channel::Reasoning,
                    _ => Channel::Content,
                }
            }
            Family::Channels | Family::Recipients => Channel::Hidden,
        };
        Reply {
            text: self,
            channel,
            // The prompt ends inside a message's header: `<|start|>assistant`.
            header: (self.family == Family::Recipients).then(|| Header {
                ids: Vec::new(),
                role_given: true,
            }),
            written: [false; 2],
            joint: false,
            stream: Incremental::default(),
            after_reasoning: false,
            raw: false,
            format: tools::format(self.family).filter(|_| !tools.is_empty()),
            tools: tools::normalized(tools).unwrap_or_default(),
            call: String::new(),
            calls: 0,
        }
    }

    /// A parser of a raw continuation (`/v1/completions`): every token's text is content, the
    /// reasoning markers included, special tokens left out.
    pub fn reply_raw(&self) -> Reply<'_> {
        Reply {
            text: self,
            channel: Channel::Content,
            header: None,
            written: [false; 2],
            joint: false,
            stream: Incremental::default(),
            after_reasoning: false,
            raw: true,
            format: None,
            tools: Vec::new(),
            call: String::new(),
            calls: 0,
        }
    }
}

/// Text that has come of a reply's latest tokens, by field.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Delta {
    pub content: String,
    pub reasoning: String,
    /// Tool calls, each given out whole.
    pub calls: Vec<ToolCall>,
}

impl Delta {
    pub fn is_empty(&self) -> bool {
        self.content.is_empty() && self.reasoning.is_empty() && self.calls.is_empty()
    }
}

/// Text decoded as ids arrive, held back while the last ids end inside a character (a byte-level
/// tokenizer splits a multi-byte character over several ids): `transformers`' and TGI's window,
/// so each step decodes a few ids rather than the whole reply.
#[derive(Default)]
struct Incremental {
    ids: Vec<u32>,
    /// The first id of the window decoded again for context.
    prefix: usize,
    /// The ids whose text has been given out.
    read: usize,
}

impl Incremental {
    fn push(&mut self, text: &Text, id: u32) -> Result<String, TextError> {
        self.ids.push(id);
        let before = text.decode(&self.ids[self.prefix..self.read])?;
        let now = text.decode(&self.ids[self.prefix..])?;
        if now.len() > before.len()
            && !now.ends_with('\u{FFFD}')
            && now.is_char_boundary(before.len())
        {
            let out = now[before.len()..].to_owned();
            self.prefix = self.read;
            self.read = self.ids.len();
            Ok(out)
        } else {
            Ok(String::new())
        }
    }

    /// What is held back, given out at the reply's end (a character the reply never finished
    /// decodes as U+FFFD, as `transformers` decodes it).
    fn flush(&mut self, text: &Text) -> Result<String, TextError> {
        let before = text.decode(&self.ids[self.prefix..self.read])?;
        let now = text.decode(&self.ids[self.prefix..])?;
        self.ids.clear();
        (self.prefix, self.read) = (0, 0);
        Ok(match now.get(before.len()..) {
            Some(rest) if now.starts_with(&before) => rest.to_owned(),
            _ => String::new(),
        })
    }
}

/// A message's header being read (`Family::Recipients`): the ids after `<|start|>`.
struct Header {
    ids: Vec<u32>,
    /// The prompt wrote its role: the assistant.
    role_given: bool,
}

impl Header {
    /// Where the message goes: `assistant to=self` is reasoning, another recipient or none the
    /// reply, but a tool's a call where `calls` are read, and a role that is not the assistant's
    /// nothing the model has to say.
    fn channel(&self, text: &Text, calls: bool) -> Result<Channel, TextError> {
        let header = text.decode(&self.ids)?;
        let mut words = header.split_whitespace();
        if !self.role_given && words.next() != Some("assistant") {
            return Ok(Channel::Hidden);
        }
        Ok(match words.find_map(|w| w.strip_prefix("to=")) {
            Some("self") => Channel::Reasoning,
            Some(to) if calls && !matches!(to, "user" | "commentary") => Channel::Call,
            _ => Channel::Content,
        })
    }
}

/// A reply being parsed, a token at a time.
pub struct Reply<'t> {
    text: &'t Text,
    channel: Channel,
    /// The header the reply is in, if it is in one (`Family::Recipients`).
    header: Option<Header>,
    /// Whether the content and the reasoning have had text (`Family::Recipients`).
    written: [bool; 2],
    /// A message has begun and written nothing yet: where its field has text of an earlier message,
    /// a blank line goes between them (`Family::Recipients`).
    joint: bool,
    stream: Incremental,
    /// The reply moved from reasoning, or a tool call, to content: its first newlines are the
    /// template's separator, not the reply's (Qwen3.5's `</think>\n\n`).
    after_reasoning: bool,
    /// No channels: [`Text::reply_raw`].
    raw: bool,
    /// How the calls are written, where they are read: tools were declared.
    format: Option<&'static dyn Format>,
    tools: Vec<Json>,
    /// The text of the call being read.
    call: String,
    /// The calls read.
    calls: usize,
}

impl Reply<'_> {
    /// Whether the next token goes on with, or ends, the model's reasoning.
    pub fn in_reasoning(&self) -> bool {
        self.channel == Channel::Reasoning
    }

    fn emit(&mut self, mut s: String, d: &mut Delta) {
        if self.joint
            && !s.is_empty()
            && matches!(self.channel, Channel::Content | Channel::Reasoning)
        {
            self.joint = false;
            let field = usize::from(self.channel == Channel::Reasoning);
            if std::mem::replace(&mut self.written[field], true) {
                s.insert_str(0, "\n\n");
            }
        }
        match self.channel {
            Channel::Content => {
                let s = if self.after_reasoning {
                    let t = s.trim_start_matches('\n');
                    if !t.is_empty() {
                        self.after_reasoning = false;
                    }
                    t.to_owned()
                } else {
                    s
                };
                d.content.push_str(&s)
            }
            Channel::Reasoning => d.reasoning.push_str(&s),
            Channel::Call => self.call.push_str(&s),
            Channel::Hidden => {}
        }
    }

    /// The call that has ended, or what it says where it is none; `closed` where the model closed it.
    fn end_call(&mut self, d: &mut Delta, closed: bool) {
        let text = std::mem::take(&mut self.call);
        let Some(format) = self.format.filter(|_| self.channel == Channel::Call) else {
            return;
        };
        let calls = format.calls(&text, &self.tools);
        if calls.is_empty() {
            d.content.push_str(&format.content(&text, closed));
        }
        for (name, arguments) in calls {
            let index = self.calls;
            self.calls += 1;
            d.calls.push(ToolCall {
                index,
                name,
                arguments,
            });
        }
    }

    fn switch(&mut self, to: Channel, d: &mut Delta) -> Result<(), TextError> {
        let s = self.stream.flush(self.text)?;
        self.emit(s, d);
        self.end_call(d, true);
        if matches!(self.channel, Channel::Reasoning | Channel::Call) && to == Channel::Content {
            self.after_reasoning = true;
        }
        self.channel = to;
        Ok(())
    }

    /// [`Self::push`] for messages with recipients.
    fn push_message(
        &mut self,
        id: u32,
        [start, message, end]: [u32; 3],
    ) -> Result<Delta, TextError> {
        let mut d = Delta::default();
        if id == start || id == end {
            self.switch(Channel::Hidden, &mut d)?;
            self.header = (id == start).then(|| Header {
                ids: Vec::new(),
                role_given: false,
            });
        } else if let Some(mut h) = self.header.take() {
            if id == message {
                let to = h.channel(self.text, self.format.is_some())?;
                self.switch(to, &mut d)?;
                self.joint = true;
            } else {
                h.ids.push(id);
                self.header = Some(h);
            }
        } else {
            let s = self.stream.push(self.text, id)?;
            self.emit(s, &mut d);
        }
        Ok(d)
    }

    /// The text `id` adds, by field.
    pub fn push(&mut self, id: u32) -> Result<Delta, TextError> {
        let mut d = Delta::default();
        let c = &self.text.controls;
        if let Some(tokens) = c.header.filter(|_| !self.raw) {
            return self.push_message(id, tokens);
        }
        // Within the reasoning a call's markup is text.
        let calls = self.format.is_some() && self.channel != Channel::Reasoning;
        let to = if self.raw {
            None
        } else if calls && Some(id) == c.call_open {
            Some(Channel::Call)
        } else if self.channel == Channel::Call && Some(id) == c.call_close {
            Some(Channel::Content)
        } else if Some(id) == c.think_open {
            Some(Channel::Reasoning)
        } else if Some(id) == c.think_close || c.content.contains(&id) {
            Some(Channel::Content)
        } else if c.reasoning.contains(&id) {
            Some(Channel::Reasoning)
        } else if c.hidden.contains(&id) {
            Some(Channel::Hidden)
        } else {
            None
        };
        match to {
            Some(to) => self.switch(to, &mut d)?,
            None => {
                let s = self.stream.push(self.text, id)?;
                self.emit(s, &mut d);
            }
        }
        Ok(d)
    }

    /// What the reply held back, at its end.
    pub fn finish(&mut self) -> Result<Delta, TextError> {
        let mut d = Delta::default();
        let s = self.stream.flush(self.text)?;
        self.emit(s, &mut d);
        self.end_call(&mut d, false);
        Ok(d)
    }
}
