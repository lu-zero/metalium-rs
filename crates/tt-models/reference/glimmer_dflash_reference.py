# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "transformers==5.24.1",
#     "torch==2.14.1",
#     "safetensors",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""What the DFlash-2 draft of Muse Glimmer 1.5 proposes: the reference
`crates/tt-models/tests/glimmer_dflash_host.rs` holds `tt_models::glimmer::dflash` to.

The draft is `z-lab/dflash`'s `dflash/model.py` at 07ebd93db9f472af339b644bb70221ad8428328a
(`DFlash2DraftModel`, Apache-2.0) written out in plain torch, without its cache: every committed token's
context is projected again for each block, and the mask hides what is `sliding_window` or more away.
The target is `glimmer_reference.py`'s: `transformers`' own layers, read one at a time. Its taps are
`hidden_states[layer + 1]`, the residual stream leaving each of `target_layer_ids`. CPU, float32.

Dev-only (nothing builds or ships it). Run with uv, which installs the pinned versions above (~20 min,
16 GB):

    uv run crates/tt-models/reference/glimmer_dflash_reference.py \
        --repo meta-models/Muse-Glimmer-1.5-30B \
        --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa \
        --weights vendor/weights/muse-glimmer-1.5 \
        --draft-repo meta-models/Muse-Glimmer-1.5-30B-assistant \
        --draft-revision f8417c127ef82fd30337acd210ea2a89c9f9f65c \
        --draft-weights vendor/weights/muse-glimmer-1.5-assistant/model.safetensors \
        --cases crates/tt-models/src/prompt_sets/muse_glimmer_1_5.rs --save DIR

`--save` keeps the taps and the target's logits' argmax, and a second run reads them instead of running
the target.
"""

import argparse
import json
import os
import re

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn.functional import embedding, linear, silu
from transformers import AutoConfig

from glimmer_reference import Shards, Streamed, rust_f32, rust_list


def rms(x, weight, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Draft:
    def __init__(self, path, config, table, head):
        with safe_open(path, "pt") as f:
            self.w = {name: f.get_tensor(name).float() for name in f.keys()}
        self.c, self.table, self.head = config, table, head
        self.used = set()

    def __getitem__(self, name):
        self.used.add(name)
        return self.w[name]

    def convolve(self, x, dynamic, base):
        """`_grouped_dynamic_convolve`: x [t, h], dynamic [t, taps, groups], base [taps, h]."""
        t, h = x.shape
        out = torch.zeros_like(x)
        for tap in range(self.c["conv_kernel_size"]):
            shifted = torch.zeros_like(x)
            shifted[tap:] = x[:t - tap]
            each = dynamic[:, tap].repeat_interleave(self.c["conv_group_size"], dim=-1)
            out = out + base[tap] * shifted + each * shifted
        return out

    def kernels(self, x, name):
        c = self.c
        groups = c["hidden_size"] // c["conv_group_size"]
        return linear(x, self[name + ".kernel_projection.weight"]).view(
            len(x), 2, c["conv_kernel_size"], groups)

    def block(self, taps, anchor, rows):
        """The final hidden rows [rows, h] of the block after the committed tokens of `taps`
        [len, n, h]."""
        c, eps = self.c, self.c["rms_norm_eps"]
        start, d = len(taps), c["head_dim"]
        context = rms(linear(taps.flatten(1), self["fc.weight"]), self["hidden_norm.weight"], eps)
        x = embedding(torch.tensor([anchor] + [c["mask_token_id"]] * (rows - 1)), self.table)
        positions = torch.arange(start + rows)
        inverse = 1.0 / c["rope_theta"] ** (torch.arange(0, d, 2, dtype=torch.int64).float() / d)
        angles = positions.float()[:, None] * inverse
        angles = torch.cat((angles, angles), -1)
        cos, sin = angles.cos(), angles.sin()
        apart = positions[start:, None] - positions[None, :]
        visible = apart.abs() < c["sliding_window"]
        for i in range(c["num_hidden_layers"]):
            p = f"layers.{i}."
            h = rms(x, self[p + "input_layernorm.weight"], eps)
            kernels = self.kernels(h, p + "attention_conv")
            base = self[p + "attention_conv.base_kernel"]
            h = self.convolve(h, kernels[:, 0], base[0])
            a = p + "self_attn."
            q = linear(h, self[a + "q_proj.weight"]).view(rows, -1, d)
            both = torch.cat((context, h))
            k = linear(both, self[a + "k_proj.weight"]).view(start + rows, -1, d)
            v = linear(both, self[a + "v_proj.weight"]).view(start + rows, -1, d)
            q = rms(q, self[a + "q_norm.weight"], eps).transpose(0, 1)
            k = rms(k, self[a + "k_norm.weight"], eps).transpose(0, 1)
            q, k = rotate(q, cos[start:], sin[start:]), rotate(k, cos, sin)
            groups = c["num_attention_heads"] // c["num_key_value_heads"]
            k, v = (t.repeat_interleave(groups, 0) for t in (k, v.transpose(0, 1)))
            scores = (q @ k.transpose(1, 2)) * d**-0.5
            scores = scores.masked_fill(~visible, float("-inf")).softmax(-1)
            h = linear((scores @ v).transpose(0, 1).reshape(rows, -1), self[a + "o_proj.weight"])
            x = x + self.convolve(h, kernels[:, 1], base[1])

            h = rms(x, self[p + "post_attention_layernorm.weight"], eps)
            kernels = self.kernels(h, p + "mlp_conv")
            base = self[p + "mlp_conv.base_kernel"]
            h = self.convolve(h, kernels[:, 0], base[0])
            m = p + "mlp."
            h = silu(linear(h, self[m + "gate_proj.weight"])) * linear(h, self[m + "up_proj.weight"])
            h = linear(h, self[m + "down_proj.weight"])
            x = x + self.convolve(h, kernels[:, 1], base[1])
        return rms(x, self["norm.weight"], eps)

    def propose(self, taps, anchor, rows):
        """Greedy drafts, and each drafted row's candidates and their logits, likeliest first, with
        the score each had after the token chosen before it."""
        hidden = self.block(taps, anchor, rows)[1:]
        logits = linear(hidden, self.head) * float(self.c.get("output_multiplier", 1.0))
        cap = self.c.get("final_logit_softcapping")
        if cap:
            logits = torch.tanh(logits / cap) * cap
        unary, candidates = logits.topk(self.c["selector_top_k"], dim=-1)
        s = "candidate_selector."
        projected = linear(hidden, self[s + "hidden_projection.weight"])
        before, drafts, scored = anchor, [], []
        for row in range(rows - 1):
            pair = self[s + "predecessor_codebook"][before] * projected[row]
            scores = unary[row] + self[s + "successor_codebook"][candidates[row]] @ pair
            before = int(candidates[row][scores.argmax()])
            drafts.append(before)
            scored.append(scores)
        return drafts, candidates, unary, torch.stack(scored)


def main():
    p = argparse.ArgumentParser()
    for name in ("repo", "revision", "weights", "draft-repo", "draft-revision", "draft-weights", "cases"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--save", help="a directory to keep the target's part in")
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)

    with open(hf_hub_download(a.draft_repo, "config.json", revision=a.draft_revision)) as f:
        config = json.load(f)
    # What `_draft_value` reads: the draft's own section, then the configuration.
    config = {**config, **config.get("dflash_config", {})}
    config["rope_theta"] = config.get("rope_theta") or config["rope_parameters"]["rope_theta"]
    keys = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
            "num_key_value_heads", "head_dim", "rms_norm_eps", "rope_theta", "sliding_window",
            "block_size", "mask_token_id", "target_layer_ids", "conv_kernel_size", "conv_group_size",
            "selector_rank", "selector_top_k", "vocab_size", "output_multiplier",
            "final_logit_softcapping", "layer_types", "is_causal", "hidden_act", "input_embedding_scale")
    print(f"// {a.draft_repo} at {a.draft_revision}")
    print("// " + ", ".join(f"{k} {config.get(k)}" for k in keys))
    assert set(config["layer_types"]) == {"sliding_attention"} and config["is_causal"] is False
    assert config["hidden_act"] == "silu" and config.get("input_embedding_scale", 1.0) == 1.0

    with open(a.cases) as f:
        source = f.read()
    ints = r"&\[([\d,\s]+)\]"
    cases = [tuple([int(x) for x in g.split(",") if x.strip()] for g in m.groups())
             for m in re.finditer(rf"prompt: {ints},\s*continuation: {ints}", source)]

    text = AutoConfig.from_pretrained(a.repo, revision=a.revision).text_config
    text._attn_implementation = "eager"
    shards = Shards(a.weights, hf_hub_download(a.repo, "model.safetensors.index.json",
                                               revision=a.revision))
    streamed = Streamed(shards, text)
    path = a.save and os.path.join(a.save, "torch_taps.safetensors")
    if path and os.path.exists(path):
        kept = load_file(path)
    else:
        runs = [streamed.begin(prompt + continuation) for prompt, continuation in cases]
        taps = [[] for _ in runs]
        for i in range(text.num_hidden_layers):
            layer = streamed.layer(i)
            for run, tapped in zip(runs, taps):
                streamed.apply(layer, i, run)
                if i in config["target_layer_ids"]:
                    tapped.append(run["hidden_states"][0].clone())
            del layer
        kept = {}
        for n, (run, tapped) in enumerate(zip(runs, taps)):
            kept[f"taps.{n}"] = torch.stack(tapped, 1).contiguous()
            rows = streamed.norm(run["hidden_states"])[0].split(256)
            kept[f"next.{n}"] = torch.cat([streamed.logits(r).argmax(-1) for r in rows])
        if path:
            save_file(kept, path)

    # Past the draft's window: the features of the four transcripts one after another, three times over,
    # cut to 2,200 rows, the next token the anchor. (Not one long text through the target: the only one
    # at hand is a sentence repeated, whose deep features a rounding of the input moves by percents.)
    n = len(cases)
    ids = (sum((prompt + continuation for prompt, continuation in cases), []) * 3)[:2201]
    cases.append((ids[:-1], ids[-1:]))
    kept[f"taps.{n}"] = torch.cat([kept[f"taps.{i}"] for i in range(n)] * 3)[:2201]
    kept[f"next.{n}"] = torch.tensor(ids[1:] + [0])

    draft = Draft(a.draft_weights, config, streamed.embed.weight, streamed.head)
    for n, (prompt, continuation) in enumerate(cases):
        ids, taps, chosen = prompt + continuation, kept[f"taps.{n}"], kept[f"next.{n}"].tolist()
        print(f"\n// case {n}: {len(prompt)} + {len(continuation)} tokens; the target's own choices "
              f"differ from the continuation at "
              f"{[i for i in range(len(prompt), len(ids)) if chosen[i - 1] != ids[i]]}")
        print("// taps, the last prompt row, first four values each: " + str([
            [rust_f32(v) for v in row[:4]] for row in taps[len(prompt) - 1].tolist()]))
        for rows in (16, 8):
            drafts, candidates, unary, scores = draft.propose(taps[:len(prompt)], ids[len(prompt)], rows)
            print(f"// block {rows} at {len(prompt)}, anchor {ids[len(prompt)]}: drafts")
            print(rust_list(drafts))
            if rows == 16:
                print("// candidates, likeliest first; their logits; their scores after the draft before")
                for row in range(rows - 1):
                    print("[" + rust_list(candidates[row].tolist()) + ", "
                          + "[" + ", ".join(rust_f32(v) for v in unary[row].tolist()) + "], "
                          + "[" + ", ".join(rust_f32(v) for v in scores[row].tolist()) + "]],")
        # The rounds of greedy speculative decoding over the continuation.
        at, rounds = len(prompt), []
        while at + 1 < len(ids):
            drafts = draft.propose(taps[:at], ids[at], config["block_size"])[0]
            truth = ids[at + 1:]
            accepted = 0
            while accepted < min(len(drafts), len(truth)) and drafts[accepted] == truth[accepted]:
                accepted += 1
            rounds.append((at, accepted))
            at += accepted + 1
        print(f"// rounds (anchor's place, accepted), block 16: {rounds}")
    unused = set(draft.w) - draft.used
    assert not unused, unused
    print(f"\n// {len(draft.used)} tensors, every one used")


if __name__ == "__main__":
    main()
