//! A decoder-only Llama-architecture language model, its shape a [`LlamaConfig`]: pre-norm layers
//! of grouped-query attention with rotary position embeddings and a SwiGLU MLP, the output head
//! either the embedding table (`tie_word_embeddings`) or an `lm_head`. SmolLM2-135M
//! ([`SMOLLM2_135M`]) is the checkpoint the gates load; the code is the architecture's, not that
//! model's.
//!
//! Written with Burn's own `Embedding`, `Linear` and `RmsNorm`, so it exercises what a real model
//! uses: RMSNorm, SiLU, RoPE (`sin` and `cos` computed on the device from the positions),
//! `cat`/`slice` for the rotation, and a key/value cache kept in preallocated tensors. Two caches:
//! a growing one filled with `slice_assign` at host positions ([`Llama::forward`], the eager
//! reference), and a [`FixedCache`] whose steps have the same shapes at every position
//! ([`Llama::step_fixed`], [`Llama::step_chunk`]), so they can be traced
//! ([`crate::generate::TracedGenerator`]).
//!
//! Field names follow the HuggingFace checkpoints, so only the `model.` prefix and the norms'
//! `weight` need remapping on load (`Layout::remaps`: Burn's `RmsNorm` calls its scale `gamma`, and
//! `burn-store`'s PyTorch adapter renames only batch, layer and group norms).
//!
//! A checkpoint in BF16 stays so under [`Precision::Bf16`], and every activation follows;
//! [`Precision::F32`] widens each parameter once after loading (lossless), which is what makes a
//! comparison with burn-flex a comparison of the same arithmetic on the same values.

#[cfg(doc)]
use crate::kv_cache::FixedCache;
use burn::module::{Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear, RmsNorm};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};

pub use crate::generate::Generation;

mod cache;
mod config;
mod eager;
mod fixed;
mod layer;
mod load;

pub use cache::{KvCache, LlamaCache};
pub use config::{LlamaConfig, Precision, SMOLLM2_135M, SMOLLM2_1_7B_INSTRUCT};
pub(crate) use layer::project;
use layer::{linear, normed, part, rms_norm};
pub use layer::{repeat_kv, ActFn, Layer, Mlp, SelfAttn};

#[derive(Module, Debug)]
pub struct Llama<B: Backend> {
    embed_tokens: Embedding<B>,
    layers: Vec<Layer<B>>,
    norm: RmsNorm<B>,
    /// The output projection, absent when it is the embedding table ([`LlamaConfig::tied_head`]).
    lm_head: Option<Linear<B>>,
    /// Not a parameter: the module derive skips it.
    config: LlamaConfig,
    /// The numeric contract the model was made for ([`Llama::for_inference`]), or `None` for one
    /// put together otherwise. Not a parameter.
    numerics: Option<burn_tt::Numerics>,
    /// The dtype the products of the norms' and the MLP's outputs read them in where it is not
    /// the stream's: BF16 under `WeightOptions::bf16_activations`, each such output rounded once
    /// where it is made, the residual stream and every op's arithmetic F32. Not a parameter.
    operand: Option<DType>,
    /// The residual stream's dtype where it is not the embedding table's ([`Llama::for_inference`]
    /// keeps the stream F32 and stores the table BF16): the looked-up rows are widened to it
    /// (exactly), and the cache is made in it. `None`: the table's. Not a parameter.
    stream: Option<DType>,
    /// The KV cache's dtype where it is not the stream's: BF16 under the performance contract
    /// ([`Llama::for_inference`]), each step's keys and values rounded once as they are written
    /// and attention reading them as they lie (`burn_tt::attention_wide`). Not a parameter.
    kv: Option<DType>,
    /// What it was loaded from ([`burn_tt::snapshot::files`]); empty where that is not known, and it keeps no
    /// trace snapshot then.
    #[module(skip)]
    files: String,
}

impl<B: Backend> Llama<B> {
    /// The architecture `config` describes, with its initialiser's weights.
    pub fn new(config: &LlamaConfig, device: &B::Device) -> Self {
        config.check();
        Self {
            embed_tokens: EmbeddingConfig::new(config.vocab, config.hidden).init(device),
            layers: (0..config.layers)
                .map(|_| Layer::new(config, device))
                .collect(),
            norm: rms_norm(config, device),
            lm_head: (!config.tied_head).then(|| linear(config.hidden, config.vocab, device)),
            config: *config,
            numerics: None,
            files: String::new(),
            operand: None,
            stream: None,
            kv: None,
        }
    }

    pub fn config(&self) -> &LlamaConfig {
        &self.config
    }

    /// The same model with each layer's `q|k|v` and `gate|up` projections one matrix each, their
    /// outputs split back by column views: three products and two become one each, so a decode
    /// step's narrow `m = 1` products spread over more of the card. Every output column keeps its
    /// own accumulation over the hidden dimension, so the logits are the unfused model's **bit for
    /// bit** (`step191_fused_projections`). The separate matrices are dropped: the fused ones are
    /// the only copy of their weights (`step240`'s footprint gate), and a save of a fused model
    /// holds `qkv` and `gate_up` in their place. A group whose matrices differ in dtype stays
    /// unfused. Fuse **before** a [`crate::quant`] plan is applied, whose rules then name the fused
    /// matrices (`qkv`, `gate_up`); not after, since block-float storage is invisible here (the
    /// dtype is F32) and the parts would be concatenated by widening.
    pub fn fused(mut self) -> Self {
        for layer in &mut self.layers {
            layer.fuse();
        }
        self
    }

    /// Each projection dealt over a tensor-parallel device's cards (`burn_tt::tp::place_split`,
    /// `docs/guide/multi-card.md`): a fused `q|k|v` and `gate|up` by their segments
    /// (each card its share of each), the unfused projections, `o` and `down` by their `K` (below),
    /// an untied head by vocabulary. On one card it does nothing. Call it after [`Llama::fused`] and before
    /// a [`crate::quant`] plan stores the weights, which then stores each card's parts. The
    /// embedding table stays on both cards (its lookup reads any row); a tied head reading it is
    /// dealt by the engine itself. Model-generic: it names `Linear`s and their fused widths.
    ///
    /// `q`, `k` and `v` are dealt by heads (attention by head): `k` and `v` in whole
    /// `head_dim`s and `q` in whole groups of a key/value head's query heads (`groups head_dim`),
    /// so each card holds whole key/value heads and their query heads, as the cache placed by
    /// heads ([`FixedCache`]) does: RoPE, the cache's writes and attention then run on each card's
    /// heads with no exchange. Where `head_dim` is not whole tiles, by tile columns.
    ///
    /// `o` and `down` are named **row-parallel** (`dim` 0), their `K` split exactly
    /// where their `A`'s producer deals its columns: `o`'s by `q`'s units (each card's heads'
    /// context is its `K` half), `down`'s by `gate|up`'s tile columns (each card's `silu * up`
    /// columns). The engine decides what that means: two cards deal their rows (the Megatron
    /// layout), each card its `K` half's partial and one cross-card sum; one card holds them whole,
    /// or as two `K` halves under `TT_ROW_PARALLEL=halves` (the Megatron layout's arithmetic on one
    /// card, its oracle).
    pub fn place_split(self) -> Result<Self, burn_tt::TtError> {
        let split =
            |l: &Linear<B>, widths: &[usize]| burn_tt::tp::place_split(&l.weight.val(), 1, widths);
        let by = |l: &Linear<B>, segments: &[(usize, usize)]| {
            burn_tt::tp::place_split_units(&l.weight.val(), 1, segments)
        };
        let rows = |l: &Linear<B>, segments: &[(usize, usize)]| {
            burn_tt::tp::place_split_units(&l.weight.val(), 0, segments)
        };
        let c = self.config;
        let (q, kv) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let (qu, ku) = match c.head_dim % 32 {
            0 => (c.groups() * c.head_dim, c.head_dim),
            _ => (32, 32),
        };
        for layer in &self.layers {
            let a = &layer.self_attn;
            match &a.qkv {
                Some(qkv) => by(qkv, &[(q, qu), (kv, ku), (kv, ku)])?,
                None => {
                    for (p, w, u) in [(&a.q_proj, q, qu), (&a.k_proj, kv, ku), (&a.v_proj, kv, ku)]
                    {
                        by(part(p), &[(w, u)])?;
                    }
                }
            }
            rows(&a.o_proj, &[(q, qu)])?;
            let m = &layer.mlp;
            match &m.gate_up {
                Some(gu) => split(gu, &[c.ff, c.ff])?,
                None => {
                    split(part(&m.gate_proj), &[c.ff])?;
                    split(part(&m.up_proj), &[c.ff])?;
                }
            }
            rows(&m.down_proj, &[(c.ff, 32)])?;
        }
        // A head of its own; a tied table's transpose (`Llama::untied`) is the table, dealt by the
        // engine as it is read.
        if let (Some(head), false) = (&self.lm_head, c.tied_head) {
            split(head, &[c.vocab])?;
        }
        Ok(self)
    }

    /// The same model with a tied output head made a projection of its own: the embedding table,
    /// transposed, as `lm_head`'s weight (the same values; a lookup still reads the table). A
    /// model whose head is its own already is returned as it is. What lets the head be stored in
    /// another format than the table ([`crate::quant::Plan::bf16_weights`]).
    pub fn untied(mut self) -> Self {
        if self.lm_head.is_none() {
            self.lm_head = Some(Linear {
                weight: Param::from_tensor(self.embed_tokens.weight.val().transpose()),
                bias: None,
            });
        }
        self
    }

    /// The embedding rows of `tokens` `[1, t]`, as `[1, t, hidden]`, in the stream's dtype: a BF16
    /// table's rows widened (exactly) to an F32 stream ([`Llama::for_inference`]).
    pub fn embed(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let rows = self.embed_tokens.forward(tokens);
        match self.stream {
            Some(stream) if rows.dtype() != stream => rows.cast(stream),
            _ => rows,
        }
    }

    /// The residual stream's dtype: the embedding table's, unless [`Llama::for_inference`] stored
    /// the table in another.
    fn stream_dtype(&self) -> DType {
        self.stream
            .unwrap_or_else(|| self.embed_tokens.weight.val().dtype())
    }

    /// The KV cache's dtype: [`Llama::for_inference`]'s choice, else the stream's.
    pub fn kv_dtype(&self) -> DType {
        self.kv.unwrap_or_else(|| self.stream_dtype())
    }

    /// The logits `[n, vocab]` of the last of `t` positions of each of `x`'s `n` sequences.
    fn head(&self, x: Tensor<B, 3>, t: usize) -> Tensor<B, 2> {
        let hidden = self.config.hidden;
        let n = x.dims()[0];
        let last = normed(&self.norm, x)
            .slice([0..n, t - 1..t, 0..hidden])
            .reshape([n, hidden]);
        self.project_out(last)
    }

    /// The logits `[n, vocab]` of normed hidden rows `[n, hidden]`.
    fn project_out(&self, last: Tensor<B, 2>) -> Tensor<B, 2> {
        if let Some(head) = &self.lm_head {
            let weight = head.weight.val().dtype();
            let x = if weight == last.dtype() {
                last
            } else {
                last.cast(weight)
            };
            return head.forward(x);
        }
        // The output projection is the embedding table, transposed. A BF16 table under an F32
        // stream ([`Llama::for_inference`]: the table stored once, for its lookup and this head)
        // is multiplied as its values are, with an F32 result (bit for bit the F32 table's head),
        // one product reading the table where it lies (`burn_tt::matmul_wide`); else the head is
        // computed in the table's dtype.
        let table = self.embed_tokens.weight.val();
        if last.dtype() == DType::F32 && table.dtype() == DType::BF16 {
            let t = table.transpose();
            return burn_tt::matmul_wide(&last, &t)
                .unwrap_or_else(|| last.matmul(t.cast(DType::F32)));
        }
        let last = if table.dtype() == last.dtype() {
            last
        } else {
            last.cast(table.dtype())
        };
        last.matmul(table.transpose())
    }
}
