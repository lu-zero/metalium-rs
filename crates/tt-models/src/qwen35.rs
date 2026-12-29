//! The Qwen3.5 text model: a decoder whose layers alternate two token mixers. Most layers are a
//! **Gated DeltaNet** (linear attention): a short causal convolution, then a recurrent state per
//! head, `[k_dim, v_dim]`, decayed and corrected by the delta rule at every token, so a layer
//! carries a fixed-size state rather than a cache that grows with the sequence. Every
//! [`Qwen35Config::full_every`]th layer is full softmax attention with q/k RMSNorm, rotary
//! embeddings on part of each head, and a sigmoid **output gate** that the query projection
//! computes beside the queries. The MLP is SwiGLU. `Qwen/Qwen3.5-4B` ([`QWEN3_5_4B`]) is the
//! checkpoint the gates load; the code is the architecture's, which the MOSS-Image text encoder
//! shares at another width.
//!
//! The reference is HuggingFace `transformers`' `modeling_qwen3_5.py` (5.19.0), and these are its
//! details the configuration does not state:
//!
//! * The layer norms are zero-centred: the scale is `1 + weight`, applied in F32
//!   ([`CenteredNorm`]). The DeltaNet's output norm is not: its scale is `weight`, and its result
//!   is gated by `silu(z)` ([`GatedNorm`]).
//! * `q_proj` emits `2 head_dim` per head, the query then the gate, interleaved by head.
//! * The rotary embedding is multimodal (mRoPE), but for text the three position streams are equal,
//!   so it is the ordinary rotate-half embedding over the first `rotary_dim` of each head's
//!   dimensions with frequencies `theta^(-2i / rotary_dim)`, the rest passing through.
//! * The DeltaNet's queries and keys are L2-normalised in F32 (`x rsqrt(sum x^2 + 1e-6)`), the
//!   queries then scaled by `k_dim^-0.5`. The decay is `g = -exp(A_log) softplus(a + dt_bias)`
//!   (log space) and the write strength `beta = sigmoid(b)`. Per token, per head:
//!   `S <- exp(g) S`, `S <- S + k (beta (v - k^T S))^T`, `o = q^T S`. The state is F32
//!   (`mamba_ssm_dtype`).
//! * The key heads are repeated (`repeat_interleave`) to the value heads' count.
//!
//! The recurrence is computed a token at a time, for a prompt as for a decode step. The reference
//! computes a prompt in chunks of 64 (the WY form, `torch_chunk_gated_delta_rule`), which is the
//! same function summed in another order.
//!
//! Text only: the checkpoint's vision tower (`model.visual.*`) and its multi-token-prediction head
//! (`mtp.*`) are left in the file, by name ([`Qwen35::pretrained`]).

mod attention;
mod config;
mod delta_net;
mod delta_rule;
mod fixed;
mod hybrid_cache;
mod layer;
mod loader;
mod norm;
mod projection;

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};

use crate::generate::{eager, EagerDecoder, Generation};
use crate::llama::Precision;
use crate::rope::Rope;

pub use attention::GatedAttention;
pub(crate) use attention::Reads;
pub use config::{GateActivation, Qwen35Config, MOSS_TEXT_ENCODER, QWEN3_5_4B};
pub use delta_net::GatedDeltaNet;
pub use delta_rule::{
    delta_blocks_composed, delta_blocks_wide, delta_rule_blocks, delta_rule_chunkwise,
    delta_rule_chunkwise_with, delta_rule_composed, delta_wy_wide, unit_lower_inverse, DeltaBlocks,
    DeltaWy, DELTA_BLOCK_ROWS, GROUPED_NORM_ROWS, POWER_BLOCK,
};
pub(crate) use fixed::At;
pub use fixed::UnmaskedPadding;
pub use hybrid_cache::HybridCache;
pub use layer::{Layer, Mlp};
pub(crate) use loader::ToF32;
pub(crate) use norm::rms;
pub use norm::{CenteredNorm, GatedNorm};
pub(crate) use projection::linear;

/// What one layer keeps between steps.
#[derive(Clone, Debug)]
pub enum LayerState<B: Backend> {
    /// Full attention: keys and values, `[1, kv_heads, max_len, head_dim]`, filled front to back.
    Attention { k: Tensor<B, 4>, v: Tensor<B, 4> },
    /// A DeltaNet: the convolution's last `conv_kernel - 1` inputs, `[1, conv_kernel - 1,
    /// conv_dim]` (zeros before the first token), and the recurrent state, `[1, v_heads, k_dim,
    /// v_dim]`, F32.
    Recurrent { conv: Tensor<B, 3>, s: Tensor<B, 4> },
}

/// The state of every layer after the positions a model has seen.
pub struct State<B: Backend> {
    layers: Vec<LayerState<B>>,
    len: usize,
    max_len: usize,
}

impl<B: Backend> State<B> {
    /// Positions already seen.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn layers(&self) -> &[LayerState<B>] {
        &self.layers
    }
}

/// The Qwen3.5 text model.
#[derive(Module, Debug)]
pub struct Qwen35<B: Backend> {
    embed_tokens: Embedding<B>,
    layers: Vec<Layer<B>>,
    norm: CenteredNorm<B>,
    /// The output projection, absent when it is the embedding table ([`Qwen35Config::tied_head`]).
    lm_head: Option<Linear<B>>,
    /// Not a parameter: the module derive skips it.
    config: Qwen35Config,
    /// The numeric contract the model was made for ([`Qwen35::for_inference`]), or `None`. Not a
    /// parameter.
    numerics: Option<burn_tt::Numerics>,
    /// The residual stream's dtype where it is not the embedding table's ([`Qwen35::for_inference`]
    /// keeps the stream F32 and stores the table BF16): the looked-up rows are widened to it
    /// (exactly), and the cache is made in it. `None`: the table's. Not a parameter.
    stream: Option<DType>,
    /// The full-attention layers' KV cache dtype where it is not the stream's: BF16 under the
    /// performance contract ([`Qwen35::for_inference`], as `Llama`'s). Not a parameter.
    kv: Option<DType>,
    /// What it was loaded from ([`burn_tt::snapshot::files`]); empty where that is not known, and it keeps no
    /// trace snapshot then.
    #[module(skip)]
    files: String,
}

impl<B: Backend> Qwen35<B> {
    /// The architecture `config` describes, with its initialiser's weights.
    pub fn new(config: &Qwen35Config, device: &B::Device) -> Self {
        config.check();
        Self {
            embed_tokens: EmbeddingConfig::new(config.vocab, config.hidden).init(device),
            layers: (0..config.layers)
                .map(|i| Layer::new(config, i, device))
                .collect(),
            norm: CenteredNorm::new(config.hidden, config.eps, device),
            lm_head: (!config.tied_head).then(|| linear(config.hidden, config.vocab, device)),
            config: *config,
            numerics: None,
            files: String::new(),
            stream: None,
            kv: None,
        }
    }

    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }

    /// The embedding table, `[vocab, hidden]` (also the output head when it is tied).
    pub fn embed_table(&self) -> Tensor<B, 2> {
        self.embed_tokens.weight.val()
    }

    /// The device the parameters are on.
    pub fn device(&self) -> B::Device {
        self.embed_tokens.weight.val().device()
    }

    /// The embedding rows of `tokens` `[1, t]`, as `[1, t, hidden]`, in the stream's dtype: a BF16
    /// table's rows widened (exactly) to an F32 stream ([`Qwen35::for_inference`]).
    pub fn embed(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let rows = self.embed_tokens.forward(tokens);
        match self.stream {
            Some(stream) if rows.dtype() != stream => rows.cast(stream),
            _ => rows,
        }
    }

    /// The residual stream's dtype: the embedding table's, unless [`Qwen35::for_inference`] stored
    /// the table in another.
    fn stream_dtype(&self) -> DType {
        self.stream
            .unwrap_or_else(|| self.embed_tokens.weight.val().dtype())
    }

    /// The full-attention layers' KV cache dtype: [`Qwen35::for_inference`]'s choice, else the
    /// stream's.
    pub fn kv_dtype(&self) -> DType {
        self.kv.unwrap_or_else(|| self.stream_dtype())
    }

    /// An empty state for `max_len` positions of one sequence: keys and values in `dtype`, the
    /// convolutions' inputs in their taps' dtype, the recurrent states in F32.
    pub fn state(&self, max_len: usize, dtype: DType, device: &B::Device) -> State<B> {
        let cfg = &self.config;
        let layers = self
            .layers
            .iter()
            .map(|layer| match &layer.linear_attn {
                Some(net) => LayerState::Recurrent {
                    conv: Tensor::zeros(
                        [1, cfg.conv_kernel - 1, cfg.conv_dim()],
                        (device, net.conv1d.val().dtype()),
                    ),
                    s: Tensor::zeros(
                        [1, cfg.linear_v_heads, cfg.linear_k_dim, cfg.linear_v_dim],
                        (device, DType::F32),
                    ),
                },
                None => {
                    let shape = [1, cfg.kv_heads, max_len, cfg.head_dim];
                    LayerState::Attention {
                        k: Tensor::zeros(shape, (device, dtype)),
                        v: Tensor::zeros(shape, (device, dtype)),
                    }
                }
            })
            .collect();
        State {
            layers,
            len: 0,
            max_len,
        }
    }

    /// The final hidden states `[1, t, hidden]` (after the last norm) of `x` (`[1, t, hidden]`,
    /// embedded), whose positions follow `state`'s, which they are appended to.
    pub fn hidden(&self, mut x: Tensor<B, 3>, state: &mut State<B>, dtype: DType) -> Tensor<B, 3> {
        let [n, t, _] = x.dims();
        assert_eq!(n, 1, "one sequence at a time");
        let start = state.len;
        assert!(start + t <= state.max_len, "the state is full");
        if x.dtype() != dtype {
            x = x.cast(dtype);
        }
        let cfg = &self.config;
        let rope = Rope::new(start, t, cfg.rotary_dim, cfg.rope_theta, dtype, &x.device());
        for (layer, s) in self.layers.iter().zip(state.layers.iter_mut()) {
            x = layer.forward(cfg, x, &rope, start, s);
        }
        state.len += t;
        self.norm.forward(x)
    }

    /// The logits `[1, vocab]` after the last of `tokens` (`[1, t]`), which are appended to
    /// `state`.
    pub fn forward(
        &self,
        tokens: Tensor<B, 2, Int>,
        state: &mut State<B>,
        dtype: DType,
    ) -> Tensor<B, 2> {
        let [_, t] = tokens.dims();
        let hidden = self.config.hidden;
        let x = self.hidden(self.embed(tokens), state, dtype);
        let last = x.slice([0..1, t - 1..t, 0..hidden]).reshape([1, hidden]);
        self.project_out(last)
    }

    /// The logits `[1, vocab]` of a normed hidden row `[1, hidden]`, in the head's dtype: a tied
    /// head is `last @ table^T`, the table read where it lies (transposed by the product's
    /// unpacker, F32 or BF16 alike), so its row is a plain one, which a trace can return. A BF16
    /// table was once computed as `table @ last^T`: burn-tt copied a transposed BF16 right operand
    /// plain first, and for this 248,320 x 2,560 table that copy's host bookkeeping passed 40 GB
    /// (roadmap W1's defect 1, read as it lies since 2026-11-12, `step272_transposed_bf16_b`).
    fn project_out(&self, last: Tensor<B, 2>) -> Tensor<B, 2> {
        let to = |x: Tensor<B, 2>, dtype: DType| if x.dtype() == dtype { x } else { x.cast(dtype) };
        match &self.lm_head {
            Some(head) => {
                let weight = head.weight.val();
                to(last, weight.dtype()).matmul(weight)
            }
            None => {
                // A BF16 table under an F32 stream ([`Qwen35::for_inference`]: the table stored
                // once, for its lookup and this head) is multiplied as its values are, with an F32
                // result, one product reading it where it lies (`burn_tt::matmul_wide`).
                let table = self.embed_tokens.weight.val();
                if last.dtype() == DType::F32 && table.dtype() == DType::BF16 {
                    let t = table.transpose();
                    return burn_tt::matmul_wide(&last, &t)
                        .unwrap_or_else(|| last.matmul(t.cast(DType::F32)));
                }
                to(last, table.dtype()).matmul(table.transpose())
            }
        }
    }
}

impl<B: Backend> EagerDecoder<B> for Qwen35<B> {
    fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let dtype = precision.dtype();
        let len = prompt.len() + steps;
        let mut state = self.state(len, dtype, device);
        eager(prompt, steps, None, device, |ids| {
            self.forward(ids, &mut state, dtype)
        })
    }

    fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let dtype = precision.dtype();
        let len = prompt.len() + continuation.len() + 1;
        let mut state = self.state(len, dtype, device);
        eager(prompt, 0, Some(continuation), device, |ids| {
            self.forward(ids, &mut state, dtype)
        })
    }
}

#[cfg(test)]
fn ids<B: Backend>(tokens: &[i32], device: &B::Device) -> Tensor<B, 2, Int> {
    Tensor::from_data(
        burn::tensor::TensorData::new(tokens.to_vec(), [1, tokens.len()]),
        device,
    )
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod chunkwise_tests;
