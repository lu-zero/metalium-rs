# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub", "pyarrow", "transformers==5.19.0", "jinja2"]
# ///
"""A calibration set and a held-out set for `tt-quant`, tokenized for one model.

Dev-only. From the datasets and revisions pinned below, the calibration set from their train splits
and the held-out set from their test splits:

- `prose`: WikiText-2; `chat`: smol-smoltalk;
- `code`: MBPP's short problems; `program`: self-oss-instruct's longer ones;
- `rust`: whole files of public Rust repositories (The Stack); `rust-task`: Strandset's Rust tasks
  and their answers;
- `tools`: APIGen's function calls; `math`: NuminaMath's worked solutions.

    uv run crates/tt-quant/reference/calibration_set.py \
        --tokenizer vendor/weights/smollm2-1.7b-instruct --out target/quant/smollm2-1.7b

Writes `calibration.jsonl` and `held-out.jsonl`, a `{"source", "tokens"}` a line. `--calibration`
and `--held-out` say how many sequences of each source (`prose=48,chat=56`; empty: do not write that
file). The choice of texts is fixed (evenly spaced over a split), so the same tokenizer gives the
same files.
"""

import argparse
import ast
import json
import pathlib

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

WIKI = ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3")
CHAT = ("HuggingFaceTB/smol-smoltalk", "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc")
TALK = ("HuggingFaceTB/smoltalk", "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa")
RUST = ("ammarnasr/the-stack-rust-clean", "88a5406c7fd14b2a6fcce870b852c35c4e08ff34")
RUST_TASK = ("Fortytwo-Network/Strandset-Rust-v1", "0a8d223302712a2b34a6ad4ce1fd679031894b3d")
CODE = ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c")


def table(source, file):
    repo, revision = source
    path = hf_hub_download(repo, file, revision=revision, repo_type="dataset")
    return pq.read_table(path).to_pylist()


def spaced(items, count):
    step = len(items) / count
    return [items[int(i * step)] for i in range(count)]


def prose(tok, file, count, length):
    text = "".join(r["text"] for r in table(WIKI, file))
    ids = tok(text, add_special_tokens=False)["input_ids"]
    runs = [ids[i : i + length] for i in range(0, len(ids) - length, length)]
    return spaced(runs, count)


def templated(tok, messages):
    text = tok.apply_chat_template(messages, tokenize=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def chats(tok, source, file, count, length, end=False):
    # The chats that fill a sequence, from their start or up to their end.
    rows = spaced(table(source, file), 20 * count)
    ids = [templated(tok, r["messages"]) for r in rows]
    ids = [i[-length:] if end else i[:length] for i in ids if len(i) >= length]
    assert len(ids) >= count, f"{file}: {len(ids)} chats of {length} tokens"
    return spaced(ids, count)


def joined(tok, exchanges, count, length):
    """Short exchanges end to end, `length` tokens a sequence."""
    out, run = [], []
    for ask, answer in exchanges:
        messages = [{"role": "user", "content": ask}, {"role": "assistant", "content": answer}]
        run += templated(tok, messages)
        if len(run) >= length:
            out.append(run[:length])
            run = []
    assert len(out) >= count, f"{len(out)} sequences of {length} tokens"
    return spaced(out, count)


def code(tok, file, count, length):
    exchanges = [
        (
            r["text"] + "\nIt must pass:\n" + "\n".join(r["test_list"]),
            "```python\n" + r["code"].replace("\r\n", "\n") + "\n```",
        )
        for r in table(CODE, file)
    ]
    return joined(tok, exchanges, count, length)


def fields(text):
    """A task's fields, written as a Python or a JSON object."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return json.loads(text)


def rust_tasks(tok, file, count, length):
    exchanges = []
    for r in spaced(table(RUST_TASK, file), min(20 * count, 2000)):
        asked, answered = fields(r["input_data"]), fields(r["output_data"])
        ask = [f"Rust, crate `{r['crate_name']}`: {r['task_category'].replace('_', ' ')}."]
        for name, value in asked.items():
            fence = "code" in name or "signature" in name
            ask.append(f"```rust\n{value}\n```" if fence else str(value))
        answer = "\n\n".join(f"```rust\n{v}\n```" if "code" in k else str(v) for k, v in answered.items())
        exchanges.append(("\n\n".join(ask), answer))
    return joined(tok, exchanges, count, length)


def rust(tok, file, count, length):
    # A run from inside each file: its first lines are licences and imports.
    out = []
    for r in spaced(table(RUST, file), 20 * count):
        ids = tok(r["content"], add_special_tokens=False)["input_ids"]
        if len(ids) >= 2 * length:
            at = (len(ids) - length) // 2
            out.append(ids[at : at + length])
    assert len(out) >= count, f"{len(out)} files of {2 * length} tokens"
    return spaced(out, count)


def write(path, parts):
    with open(path, "w") as f:
        for source, runs in parts:
            for tokens in runs:
                f.write(json.dumps({"source": source, "tokens": tokens}) + "\n")
    print(path, {s: len(r) for s, r in parts}, sum(len(t) for _, r in parts for t in r), "tokens")


def texts(tok, source, split, count, length):
    if source == "prose":
        return prose(tok, f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet", count, length)
    if source == "code":
        return code(tok, f"full/{split}-00000-of-00001.parquet", count, length)
    if source == "rust":
        file = {
            "train": "data/train-00000-of-00024-12301fa50e8fb225.parquet",
            "test": "data/test-00000-of-00002-8830410829123b8e.parquet",
        }[split]
        return rust(tok, file, count, length)
    if source == "rust-task":
        return rust_tasks(tok, f"data/{split}-00000-of-00001.parquet", count, length)
    if source == "chat":
        parts = 4 if split == "train" else 1
        return chats(tok, CHAT, f"data/{split}-00000-of-{parts:05}.parquet", count, length)
    config = {"program": "self-oss-instruct", "tools": "apigen-80k", "math": "numina-cot-100k"}
    file = f"data/{config[source]}/{split}-00000-of-00001.parquet"
    # A tool chat opens with its tools' definitions and ends with the calls.
    return chats(tok, TALK, file, count, length, end=source == "tools")


def main():
    calibration = "prose=16,chat=24,code=16,program=24,tools=24,math=24,rust=32,rust-task=32"
    held_out = "prose=16,chat=16,code=16,program=16,tools=16,math=16,rust=16,rust-task=16"
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--calibration", default=calibration)
    p.add_argument("--held-out", default=held_out)
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    a.out.mkdir(parents=True, exist_ok=True)
    for file, split, length, spec in [
        ("calibration.jsonl", "train", 512, a.calibration),
        ("held-out.jsonl", "test", 256, a.held_out),
    ]:
        if spec:
            counts = [part.split("=") for part in spec.split(",")]
            write(a.out / file, [(s, texts(tok, s, split, int(n), length)) for s, n in counts])


main()
