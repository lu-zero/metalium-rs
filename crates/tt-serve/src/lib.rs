//! An OpenAI-compatible HTTP server for the language models `tt-models` runs on Blackhole cards
//! (`crates/tt-serve/README.md`): each request prefilled and decoded by the model's traced generator on the
//! card, one at a time or several at once as the model allows, its tokens streamed as they are chosen.
//!
//! - [`text`]: the chat template, tokenizer and stop ids, and a reply's ids as OpenAI's fields;
//! - [`tools`]: tool calls, each model's own way of writing them a module;
//! - [`slots`]: the generation loop on the thread that owns the card, for a decoder of one slot or
//!   several (continuous batching);
//! - [`engine`]: what it is given and answers with, and a generator of one sequence as a decoder of
//!   one slot;
//! - [`grammar`]: what a reply may say next, by the schemas of its tools;
//! - [`log`]: what the server says as it runs, each request it refuses among it;
//! - [`models`]: the models served, how each is loaded and traced;
//! - [`api`]: the HTTP routes;
//! - [`record`]: requests and replies kept as files, where asked;
//! - [`score`]: how well a recorded or replayed reply does as an agent's;
//! - [`scripted`]: written replies in place of a model, with no card;
//! - [`service`]: its options from a file, a key its clients give, and what it lacks to start;
//! - [`stuck`]: an agent that makes the same calls again and again;
//! - [`switch`]: several models behind one address, one of them on the cards at a time;
//! - [`watch`]: a log line and counts of each request, and the limits it is held to;
//! - [`stop`]: how the server ends, by its process's signals.

pub mod api;
pub mod engine;
pub mod grammar;
pub mod log;
pub mod models;
pub mod record;
pub mod score;
pub mod scripted;
pub mod service;
pub mod slots;
pub mod stop;
pub mod stuck;
pub mod switch;
pub mod text;
pub mod tools;
pub mod watch;
