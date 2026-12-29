# tt-serve

An HTTP server for the language models `tt-models` runs on Blackhole cards. It speaks OpenAI's Chat Completions,
Completions and Responses APIs and Anthropic's Messages API. One process serves one model. Development-only
(`DEV_ONLY` in `xtask/src/ship.rs`: it depends on `tt-models`).

```bash
cargo xtask fetch-weights --model smollm2-1.7b-instruct                     # weights, tokenizer, chat template
cargo run -p tt-serve --release -- --model smollm2-1.7b-instruct            # card 0
cargo run -p tt-serve --release -- --model qwen4-35b-a3b --context 128k     # cards 0 and 1
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"smollm2-1.7b-instruct","stream":true,"messages":[{"role":"user","content":"Hi"}]}'
```

It serves once the model is loaded and its traces are built: about 2 minutes for SmolLM2-1.7B, 4 (its choices and plans
cached) to 9 for Qwen4 at 128k, 15 for Inkling, 13 for Muse Glimmer at 256k with nothing cached. **It keeps its traces**
beside the weights, in `vendor/weights/.trace-snapshots`, and every later start of the same build and settings takes under
a minute for Qwen4 and Muse Glimmer. They take 11 and 10 GB of disk, 40 GB at most for all setups, and old ones are
removed; `TT_TRACE_SNAPSHOTS=0` turns it off ([trace
snapshots](../../docs/guide/traced-execution.md#trace-snapshots)). Until it is ready it answers every request with 503 and `retry-after`, so an open port does not mean that it is ready: ask `/health`
for a 200. It holds its cards for as long as it runs, and knows nothing of other programs' locks on them.

## Models

| `--model` | Cards (`--layout`) | Default context | Longest | Prompt chunks | Slots | Tools |
|---|---|---|---|---|---|---|
| [`smollm2-1.7b-instruct`](../tt-models/src/llama/README.md) | `0`, or `tp:0,1` | 4,096 | 8,192 | by context, 64 to 1,024; 32 on two cards | 1 | no |
| [`qwen3.5-4b`](../tt-models/src/qwen35/README.md) | `0` | 4,096 | 262,144 | by context; 32 on two cards | 1 | yes |
| [`inkling-2-mini`](../tt-models/src/inkling/README.md) | `tp:0,1`; `0` only with `--experts bfp4` | 2,048 | 1,048,576 | 8 | 1 | yes |
| [`qwen4-35b-a3b`](../tt-models/src/qwen4/README.md) | `pipeline:0,1`, half the layers a card; three or four cards by the same rule | 9,216 | 1,048,576 | 64, 256, 1,024; past 24,576 positions 1,024 alone | 1, or more | yes |
| [`muse-glimmer-1.5`](../tt-models/src/glimmer/README.md) | `tp:0,1` | 262,144 | 1,048,576 | 128, 960 | 4 | yes |

- *Longest* is what the model was trained for; more is refused at once. What the cards hold is less and found by
  building: a context that does not fit is an error that says what would need less memory. Inkling needs `--layout
  tp:0,1` given: its default is one card, which its default experts do not fit.
- All run under the performance contract
  ([ADR 0006](../../docs/adr/0006-two-numeric-contracts-reference-and-performance.md)).
- **The context** is shared by a prompt and its reply, and rounded up to whole prompt chunks. A longer one takes more
  card memory and a longer build. Qwen4 reads only the keys it chooses, so its time a token hardly grows with it.

**Performance:** Qwen4 gives a token every 38 ms when greedy; every other figure is in the
[scoreboard](../../docs/learnings/performance-scoreboard.md).

## Options

| Option | Default | |
|---|---|---|
| `--model <name>` | required | |
| `--layout <cards>` (`--topology`) | the table above | `0`, `tp:0,1`, `pipeline:0,1`: any cards, in the order given ([layouts](../../docs/guide/multi-card.md#which-split)) |
| `--context <n>` (`--max-len`) | the table above | `9216`, `32k`, `1m` (`k` is 1,024) |
| `--chunks <a,b,..>` | the table above | prompt chunk sizes |
| `--experts <format>` | `bfp8` | Inkling's experts: `bfp8` or `bfp4` |
| `--quantized <dir>` | BFP8 throughout | Muse Glimmer's matrices in fewer bits, as [`tt-quant export`](../tt-quant/README.md) wrote them: less memory and a faster token for some accuracy, which is said at the start |
| `--slots <n>` | 4 for Muse Glimmer, else 1 | requests decoded at once, each with the whole context (Muse Glimmer, Qwen4) |
| `--decode-share <x>` | 0.5 | the share of the time replies keep while a prompt is read, 0 to 0.9 |
| `--keep <GB>` | what is free, less 2 GB | each card's memory for earlier conversations |
| `--keep-host <GB>` | a quarter of what is available | the host's memory for conversations the cards have dropped |
| `--guess on\|off\|n` | on for Qwen4 and Muse Glimmer | guess a request's next tokens and have the model check them, `n` a pass (Qwen4 3; Muse Glimmer 8, or 4 or 16, with `fetch-weights --model muse-glimmer-1.5-assistant`) |
| `--bind <addr>` | `127.0.0.1:8000` | |
| `--grace <seconds>` | 30 | how long replies may go on after a stop |
| `--queue <n>` | 32 | requests that may wait for their first token; one more is a 429 |
| `--reply <n>` | 32,768 | the longest reply of a request that does not say |
| `--same-calls <n>` | off | refuse an agent that made the same calls `n` times in a row with the same results |
| `--api-key-file <file>` | none | the key clients have to give |
| `--record <dir>` | off | keep every request and reply |
| `--log <what>` | `info` | what is said on standard error ([below](#when-a-client-is-refused)) |
| `--weights <dir>` | this repository's `vendor/weights` | a directory a model in it |
| `--config <file>` | | these options from a TOML file; the command line counts over it |
| `--check` | | say what is missing to start, open no card, end |

The server reads no environment variable of its own. Those of the layers below apply: `TT_NGRAM_TABLE` for Qwen4's
table, `TT_CACHE_DIR`, and the rest of [configuration](../../docs/guide/configuration.md).

## Agents

An agent's first message is long: 9,000 to 20,000 tokens of instructions and tools. Give the server `--context 128k`
and tell the client the same number. A second turn reads only what is new. Inkling's 2,048 positions hold none of
them.

**Codex** (`~/.codex/config.toml`), over `/v1/responses`:

```toml
model = "qwen4-35b-a3b"
model_provider = "tt"
model_context_window = 131072
[model_providers.tt]
name = "tt"
base_url = "http://127.0.0.1:8000/v1"
wire_api = "responses"
```

**Claude Code**, over `/v1/messages` (Anthropic does not support it with other models than Claude):

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_AUTH_TOKEN=none ANTHROPIC_MODEL=qwen4-35b-a3b \
  CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 claude
```

**opencode** (`opencode.json`), over `/v1/chat/completions`:

```json
{"model": "tt/qwen4-35b-a3b", "provider": {"tt": {"npm": "@ai-sdk/openai-compatible", "name": "tt",
  "options": {"baseURL": "http://127.0.0.1:8000/v1", "apiKey": "none"},
  "models": {"qwen4-35b-a3b": {"name": "Qwen4", "limit": {"context": 131072, "output": 16384}}}}}}
```

**Zed** (`settings.json`), over `/v1/chat/completions`:

```json
{"language_models": {"openai_compatible": {"tt": {"api_url": "http://127.0.0.1:8000/v1",
  "available_models": [{"name": "muse-glimmer-1.5", "max_tokens": 262144, "max_output_tokens": 32768,
    "capabilities": {"tools": true, "images": false, "parallel_tool_calls": true,
      "prompt_cache_key": false, "chat_completions": true, "interleaved_reasoning": true}}]}}}}
```

`name` is the served model's, as `/v1/models` has it. Zed sends nothing until it has a key, so give it any (its settings, or
`TT_API_KEY` for a provider called `tt`) where the server asks for none.

### When a client is refused

Every request that is refused or fails is a line on standard error: who asked for what, and why not.

```text
WARN request{n=11}: tt_serve::log: refused: POST /v1/chat/completions from 10.0.0.2:59964 (Zed/1.33.0): 404 Not Found: model_not_found (model): the model `Glimmer` is not served here; this server serves `muse-glimmer-1.5`
```

| `--log` | What it adds |
|---|---|
| `warn` | requests refused or failed; cards or memory that did not do as they should |
| `info` | how each reply ended, and the server's start and stop |
| `debug` | each request as it comes, with every text in it replaced by its length; its prompt's tokens and sampler; each answer's status and time |
| `trace` | each request's body whole, prompts and files included |

- All lines of a request have its number, `request{n=..}`. Keys are in none. A reason may quote the value it refuses.
- Levels by module are taken as well: `--log info,tt_serve::log=trace,hyper=debug`.
- **No line at all**, not even at `debug`, is a request that never came: another address or port, the client's own
  settings, or no key given to a client that wants one.
- `--record` keeps the replies too, but only of requests that came with the key and once the model was loaded.
- A server with its cards open takes minutes to start again: to try a client's settings, `tt-serve-scripted --log debug`
  answers as the same model would, [with no card](#with-no-card).

## As a service

```bash
cargo build --release -p tt-serve && install -Dm755 target/release/tt-serve ~/.local/bin/tt-serve
install -Dm644 crates/tt-serve/tt-serve.service ~/.config/systemd/user/tt-serve.service
mkdir -p ~/.config/tt-serve && (umask 077; openssl rand -hex 24 > ~/.config/tt-serve/key)
$EDITOR ~/.config/tt-serve/config.toml
systemctl --user daemon-reload && systemctl --user enable --now tt-serve
journalctl --user -fu tt-serve
```

```toml
# Any option of `tt-serve --help`, without its dashes.
model = "qwen4-35b-a3b"
context = "128k"
api-key-file = "/home/me/.config/tt-serve/key"
# weights = "/srv/models"     # a directory for each, as `cargo xtask fetch-weights` makes them
```

- The key goes where the client's settings have `apiKey`, `env_key` or `ANTHROPIC_AUTH_TOKEN` (`Authorization: Bearer`
  or `x-api-key`). Every route but `/health` asks for it. There is no TLS: listen on another address than this
  machine's own only with a key, on a network you trust.
- The unit runs `--check` first, starts the server again 30 s after an error, and gives a stop 15 minutes.
- After a server that failed with its cards open the unit runs `tt-smi -r`, which resets every card of the machine;
  name this server's in the unit where others are used by something else. `tt-smi` is taken from the path or from
  `~/.tenstorrent-venv/bin`.
- Without `--weights` the server reads the repository it was built in, which then has to stay.

**Stopping.** Ctrl-C or `SIGTERM`. It takes no new request (503), gives the replies under way `--grace` seconds, then
ends them with an error; a second signal ends them at once. It then closes the cards, which waits for the card call
under way: a long prompt on a model of one slot is one call, up to minutes. Stopped while it loads, it ends after the
step under way. **Do not `kill -9` it**, and give a supervisor a timeout that covers this: a process killed with its
cards open can leave them needing a reset.

**A lost card** ends the server with status 1, after every request it holds has failed. The cards then have to be reset,
all of them in one call, before another server can be sure to start: the unit above does it. Status 2 is a server that
ended before it opened a card, one that another process uses among the reasons.

## Several models behind one address

```bash
ls ~/.config/tt-serve/models          # inkling-2-mini.toml  muse-glimmer-1.5.toml  qwen4-35b-a3b.toml
tt-serve-switch --models ~/.config/tt-serve/models
```

- One model is on the cards at a time. A request for another waits while the first is stopped and the other loaded,
  which takes minutes. `GET /v1/models` lists all, the one that is there with `"loaded": true`. A client that streams
  gets an event every 15 s while it waits.
- Each file has the options of that model's `tt-serve`. The address and the key are the switch's own: `--bind`,
  `--api-key-file`, `--log`, `--grace`, `--inner` (where the model's server listens, `127.0.0.1:8010`), `--server` (the
  program), `--config`, `--reset` (the command that resets the cards after a model's server that failed:
  `--reset "tt-smi -r"`).
- A model gives way once it has been idle for `--hold` seconds (300), or once another has waited that long; never
  within a reply. Agents on two models at once therefore take turns, each losing a load's time at every change: give
  agents that work together one model.
- As a service: the unit above with `tt-serve-switch --config <file>` in `ExecStart`, no `ExecStartPre`, and
  `KillMode=control-group`, so that if the switch itself dies the model's server is asked to stop, and not killed with
  its cards open.

## How well a model does as an agent

```bash
tt-serve --record ~/tt-record ...                                    # work with your agents as usual
tt-serve-replay --record ~/tt-record                                 # score what was recorded
tt-serve-replay --record ~/tt-record --at 127.0.0.1:8000 --greedy    # ask it all again, and score that
```

- A record holds everything the clients sent, your files' contents included, in files only you can read. Keys are not
  in it. Nothing deletes it but you.
- A reply is good if it ended by itself, is not empty, has none of the model's markup in its text, calls only declared
  tools with arguments their schemas allow, and does not make the calls just made again. Whether it was *right* is not
  judged.
- Each request is replayed with the conversation as recorded, so one bad reply does not spoil the next. No tool is
  run.
- To compare two models or builds, replay one record against each with `--greedy` (`--model` asks for another model
  than the recorded one).

### Whether its answers are right

`tt-serve-answers` asks tasks with known answers: Python and Rust functions, which are run against their tests in a
sandbox (`bwrap`), and tool calls, compared with the ones wanted. Two servers of one model that differ in something small,
like the formats of its weights, are compared task by task, with the chance of so one-sided a difference between equals.

```bash
D=target/tasks    # humaneval/HumanEval.jsonl; multipl-e/rs-0.json, rs-100.json; bfcl/<set>.json, <set>.answers.json
tt-serve-answers ask --at 127.0.0.1:8000 --model muse-glimmer-1.5 --tasks $D --to a.jsonl    # goes on where it stopped
tt-serve-answers score --tasks $D --from a.jsonl --against b.jsonl                           # needs no server
```

The sets are OpenAI's HumanEval, its Rust translation in MultiPL-E (`humaneval-rs`, two pages of the Hugging Face datasets
server's `rows`), and version 3 of the Berkeley Function-Calling Leaderboard (`BFCL_v3_<set>.json` and its
`possible_answer`).

## With no card

`tt-serve-scripted` is this server with written replies in place of a model, to try a client or a protocol: `cargo run
-p tt-serve --bin tt-serve-scripted -- --model qwen4-35b-a3b --script replies.json` (`--help` has the format).

## A soak test

`tt-serve-soak` sends mixed traffic to a running server and checks every reply: repeated prompts, growing
conversations, seeded samples, prompts that are too long, clients that leave part-way, more of them than slots. Two
conversations never see each other's passwords. `--same-to 4800` is Muse Glimmer's: past it a reply asked for twice may differ. Times are
printed by window. It exits with 1 if anything failed.

```bash
cargo run -p tt-serve --release --bin tt-serve-soak -- --model muse-glimmer-1.5 --minutes 240 --long 100000 --same-to 4800
```

## What it serves

| Route | |
|---|---|
| `GET /health` | `ok` once it serves; until then 503 and `{"status": "loading", "model": .., "seconds": ..}`, where every other route has an error of code `model_loading` |
| `GET /metrics` | counts in Prometheus' format |
| `GET /v1/models` | the model and its context (`max_model_len`) |
| `POST /v1/chat/completions` | OpenAI's Chat Completions |
| `POST /v1/completions` | a raw prompt, no chat template; 16 tokens unless asked |
| `POST /v1/responses` | OpenAI's Responses; nothing is stored |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic's Messages |

- **Streaming:** `stream: true` sends server-sent events. A client that leaves cancels its request at the next token.
- **Sampling:** `temperature` (0 is greedy), `top_p`, `top_k` (an extension), `seed`. What a request does not say is
  what the model's makers suggest (`generation_config.json`, or Qwen4's model card: 1.0, 0.95, 20 when thinking, 0.7,
  0.8, 20 when not), on every route but `/v1/completions`. The card draws, for ~1-5 ms more than a greedy token. The
  host draws for Muse Glimmer and for Qwen4 with `--guess on`.
- **Reasoning** comes back in `reasoning_content`, `reasoning` items or `thinking` blocks. The agents' APIs return it
  in the opaque field those clients send again (base64, not encrypted). `reasoning_effort` takes OpenAI's and
  Anthropic's names, `none` to `max`, as the nearest the model has:

  | | |
  |---|---|
  | Qwen4 | `off`, `low`, `high` (its default), `xhigh` |
  | Muse Glimmer | `low`, `medium`, `high`, `xhigh` (its default); it cannot be asked not to reason |
  | Qwen3.5 | on, or off with `none` |
  | Inkling | passed to its template as given |

  `chat_template_kwargs` reach the template too.
- **Tools:** calls come back as `tool_calls`, a streamed call as one whole delta. An argument is given the type its
  schema names. `parallel_tool_calls: false` ends the reply at its first call.
- **A reply is held to its tools** (every model with tools): it can say what it likes, but call only a declared tool,
  whole, with the arguments its schema asks for ([`src/grammar.rs`](src/grammar.rs)). A schema that cannot be kept to
  asks for its arguments' types only, and is refused where the tool is `strict`. So a call can be asked for:
  `tool_choice` `required` or a function by name, Anthropic's `any` and `tool`.
- **JSON:** `response_format` (Responses: `text.format`; Messages: `output_config.format`) of `json_object` or
  `json_schema` holds the text to it. The schema is not told to the model: say in the prompt what is wanted.
- **Control tokens written in a message**, a tool's result or a tool are text: a file that holds `<|im_end|>` does not
  end a turn.
- **Refused by name** (400): `n` > 1, `logprobs`, `presence_penalty`, `frequency_penalty`, `repetition_penalty` and
  `min_p` other than their neutral values, `tools`, a forced call or a JSON format for SmolLM2, image or audio parts
  of a chat message, `echo`, `suffix`, `best_of`, several prompts, a prompt longer than the context, a sampler that
  chooses nothing, an unknown effort, `previous_response_id`, tools the provider runs. Web search that OpenAI would
  run is left out unasked. In Responses and Messages an image or a file becomes a line that says it was not shown, so
  that a conversation that has one can go on. An unknown `model` is a 404.

## Slots, conversations and limits

- **Slots.** A prompt is read a chunk at a time between the others' tokens. Two of those turns never run without a
  step between them while anyone decodes, and `--decode-share` sets how much time the steps get. More requests than
  slots wait their turn, first come, first served.
  - Muse Glimmer decodes its four slots in one step. A prompt with at most a quarter as much left to read goes ahead of
    a longer one, which is set aside in its slot and gone on with after. A long prompt lets others ahead for no more
    tokens than it has itself, so it is never starved. Where every slot is taken, a short prompt waits as well.
  - Qwen4 with `--slots 2` has one request on each card in turn; more than two take turns. Each slot holds a whole
    context and its own traces, so the second card's memory bounds the context: two slots of 131,072 positions run. A
    server whose slots do not fit says so as it starts.
- **A conversation's next turn reads only what is new:** a prompt that begins with the last one read is read from the
  last whole chunk they share (1,024 tokens for Qwen4), so it pays for the rest of that chunk, the last reply and the
  new message. The cards keep as many conversations as the memory left over holds, the least recently used dropped
  first (`--keep`; only the last one where two cards compute as one, and one a slot for Muse Glimmer 1.5). Send the
  earlier messages unchanged.
- **What the cards drop comes back from the host's memory** without being read again. Every prompt's new chunks are
  also copied there as they are read; `--keep-host` GB of room, by default a quarter of what is available.
- **How much was not read again** is in a reply's usage: `prompt_tokens_details.cached_tokens` (Chat Completions),
  `input_tokens_details.cached_tokens` (Responses), `cache_read_input_tokens` (Messages, whose `input_tokens` leaves
  them out).
- **A prompt whose client has left is read no further.** What was read is kept, so the same prompt asked again goes on
  from there.
- **A reply that repeats itself**, the same up to 256 tokens 8 times over and for at least 2,048 tokens, is ended as
  one of full length.
- **An agent that goes round in a circle** (the same calls in a row with the same results) is named in the log at 4
  times, 8, 16 and so on. With `--same-calls <n>` its request is refused from the n-th on, which ends the agent's run.
- **What it is doing:** a line on standard error as each reply ends (how, tokens in, cached and out, seconds to the first,
  milliseconds a token; never its text) and for each request [refused](#when-a-client-is-refused), and `/metrics`, each name after `tt_serve_`:

  | Metric | |
  |---|---|
  | `requests_total{end=..}`, `refused_total`, `repeated_calls_total` | requests by how they ended (`left`: its client went), those the queue refused, circles found |
  | `waiting`, `replying` | requests before and after their first token |
  | `prompt_tokens_total`, `cached_tokens_total`, `reply_tokens_total`, `reply_seconds_total` | |
  | `first_token_seconds` | a histogram |
  | `silent_seconds` | grows while the engine sends nothing with requests to serve: a long prompt, or a hang |

## Code

| Module | What it is |
|---|---|
| `text` | Tokenizer, chat template (`minijinja`, rendered as `transformers` renders it), end ids and stop strings, a reply routed into content and reasoning, a detokenizer that never splits a character. A model's `Family` says how its replies are marked |
| `tools` | Tool calls: what the APIs say of them, and each model's markup as a `Format` (`qwen`, `inkling`, `glimmer`) |
| `grammar` | What a reply may say next (`Rules`): checked a token at a time, and only a token that is refused is chosen again under a mask |
| `slots` | `SlotDecoder` and the loop: prompts a chunk at a time, one step for every slot, the policy between them, resuming. Its header has the rules |
| `engine` | `Job`, `Event`, `Decoder` (a generator of one sequence), and the adapters that give one, or a pipeline of several slots, to the loop |
| `models` | `Model`, `EngineConfig` (checked before loading), and each model loaded as its benches load it, on an engine thread that owns the cards |
| `api` | Router; under it `listen` (the address, from before the engine to after it), `request` (settings, tools and formats, checked), `progress` (a request on the engine), `completions` (Chat Completions and Completions), `reply` (a reply as parts opened and closed in turn), `responses`, `messages` |
| `log` | What is said on standard error; the outermost layer, which numbers each request and says why one was refused |
| `watch`, `stuck` | A reply's own log line, the counts, the queue's limit, a reply that repeats itself; an agent in a circle |
| `record`, `score` | Requests and replies as files; how good a reply is (`tt-serve-replay`, `tt-serve-answers`) |
| `service`, `stop`, `switch` | Options from a file, the key, what is missing to start; signals; several models behind one address |
| `scripted` | Written replies in place of a model, in its own markup |

A handler holds a sender of the engine's queue. The engine's thread, and with it the cards, ends when the last one is
gone, and the process waits for that: one that exits first takes its pinned memory from cards that may still be
reading it.

### Adding a model

Pin its `tokenizer.json` and chat template beside its weights. Then add its `Model` variant with every default in
`src/models.rs` (family, cards, context, chunks, trained length), its loading in `with_decoder` or `with_slots`
(`src/models/load.rs`), and its `Family` in `src/text.rs` if its replies are marked in a new way. For tools, a `Format`
in `src/tools/`, what opens a call in `Text::open`, and its `Markup` in `src/grammar.rs`. Hold its chat template
to the reference's ids (`reference/*.py`, `tests/text_against_huggingface.rs`) and give it a gate in `silicon_serve`.

## Tests

| Where | What |
|---|---|
| `tests/http_api/`, the modules' own tests | The APIs and the loop over canned decoders and a clock |
| `tests/text_against_huggingface.rs`, `tests/grammar.rs` | Prompts to the reference's ids, replies routed; whatever a grammar allows is read as a call (`--features weights`) |
| `tests/switch.rs`, `tests/signals.rs` | The switch over scripted servers; signals |
| `tests/clients.rs` | The Codex, Claude Code and opencode installed here, each reading a file through a tool call (`-- --ignored --nocapture`) |
| `silicon_serve` in `tt-tests` | Each model but Qwen3.5 loaded, traced and asked over the engine, with sampled choices checked against the same choices run eagerly |

```bash
cargo test -p tt-serve --features weights
cargo xtask silicon --release --device 0 --filter silicon_serve::smollm2_serves_its_own_greedy_reply_on_one_card
# these open cards 0 and 1 whatever --device says; run them alone on the host
cargo xtask silicon --release --device 0 --filter silicon_serve::smollm2_serves_on_two_cards
cargo xtask silicon --release --device 0 --filter silicon_serve::inkling_serves_on_two_cards
cargo xtask silicon --release --device 0 --filter silicon_serve::qwen4_serves_on_two_cards
cargo xtask silicon --release --device 0 --filter silicon_serve::glimmer_serves_four_users_on_two_cards
```
