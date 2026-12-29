//! Inkling 2 Mini's text model (Thinking Machines, `thinkingmachines/Inkling-2-Mini`): a 24-layer
//! **looped mixture-of-experts** decoder. Layers 0-5 run once, layers 6-17 three times with the same
//! weights (each pass its own keys, values and convolution state), layers 18-23 once: 48 **layer
//! visits** a token ([`InklingConfig::visits`]). [`INKLING_2_MINI`] is the checkpoint the gates
//! load; `crates/tt-models/src/inkling/README.md` describes it.
//!
//! The reference is HuggingFace `transformers`' `modeling_inkling2_loop.py` (5.24.1). What it does,
//! which the configuration does not say:
//!
//! * **Attention residuals instead of a residual stream.** Layers come in blocks of six. A
//!   sublayer's input is a softmax mix, with one learned query, over the RMS-normalised **block
//!   states** (the embedding, each finished block's output) and the running sum of the current
//!   block ([`attention_residual`]). At a block's first layer the running sum restarts from the
//!   attention output (no residual add), and the layer's input becomes a block state. The final norm
//!   reads such a mix too (`output_query`).
//! * **Messages between passes.** Passes 2 and 3 restart from layer 5's output and read the previous
//!   pass's last two states (`[h11, h17]`) with four queries a layer (query, key, value and MLP
//!   inputs), mixed in by rank-64 gates: `(1 - tanh(F z)) x + tanh(G z) m`,
//!   `z = D [rms(x); rms(m)]` ([`Gate`]).
//! * **Attention** has no rotary embedding. A learned **relative position bias**: each head's
//!   L2-clipped `d_rel`-wide state of the query's input times a `[d_rel, extent]` bank of profiles,
//!   read at the query-key distance, zero at or past the extent ([`RelativeIndex`]). A per-token
//!   **sink** logit (an extra softmax term with no value), queries L2-clipped after a learned scale,
//!   keys L2-clipped, values RMS-normalised without a scale, and a sigmoid **output gate** of the
//!   query's input. Keys and values pass a **short causal convolution** (kernel 4) after their
//!   projection, `(conv(x) + x) / sqrt(5)`; in the full-attention layers the taps are **dynamic**
//!   (static plus a per-token, per-head projection of the input) and the scale `1 / 3`, and the
//!   queries and position states are log-scaled past position `log_floor - 1`. Sliding layers see
//!   the latest `window` positions, their own included.
//! * **After** the attention and after the MoE, a short convolution over the hidden width,
//!   `(conv(x) + x) / sqrt(5)`.
//! * **The MoE**: top `top_k` of `experts` by `sigmoid(router) + bias`; the weights are the unbiased
//!   scores of those, normalised and scaled by `route_scale`. An expert is
//!   `down(softcap(g, 4) sigmoid(g) softcap(u, 25))`, `softcap(x, c) = c tanh(x / c)`. No shared
//!   expert ([`moe_experts`]).
//! * **The head** is untied and padded: `unpadded_vocab` of its `vocab` rows are read; the logits are
//!   soft-capped at `logit_softcap`.
//!
//! **Experts are not module parameters.** The checkpoint stores them NVFP4 (layers 0-19) and MXFP8
//! (20-23), 98 GB as F32: an [`ExpertBank`] keeps them packed in the memory-mapped file and
//! dequantises an expert, exactly as `transformers` does, when it is needed. On the host the MoE
//! reads the routed experts from the bank (the oracle); on the card a layer's experts are three
//! whole matrices stored in a block floating-point format ([`Inkling::with_dense_experts`]), of
//! which each token's products read only its routed experts' blocks, chosen on the card
//! (`burn_tt::top_k_ids`, `burn_tt::matmul_routed`; `docs/guide/mixture-of-experts.md`): bit for bit the
//! dense form, every expert computed and the unrouted ones weighted zero, one arithmetic with the
//! bank's ([`moe_experts`]).
//!
//! Text only: the vision tower (`model.visual.*`) is left in the file.

use std::sync::Arc;

use burn::module::{Module, ModuleMapper, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear};
use burn::tensor::backend::Backend;
use burn::tensor::{Distribution, Tensor, TensorData};

pub use crate::moe::{top_k_ids, Routing};

mod attention;
mod config;
mod conv;
mod eager;
mod expert_bank;
mod fixed;
mod formats;
mod forward;
mod load;
mod moe;
mod primitives;
mod residual;
#[cfg(test)]
mod tests;

pub use attention::{band_tiles, Attention, KvSlot, RelProj, RelativeIndex};
pub use config::{InklingConfig, Visit, INKLING_2_MINI, TOY};
pub use conv::{Conv, Convs, KvConv};
pub use eager::State;
pub use expert_bank::{Expert, ExpertBank, Projection};
pub use fixed::InklingCache;
pub use moe::{moe_experts, route, set_routed_experts, DenseChunk, Moe};
use primitives::{linear, param};
pub use primitives::{Norm, Ones, Scale};
pub use residual::{attention_residual, Controllers, Gate};

#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    attn: Attention<B>,
    /// The sliding layers' input norm.
    attn_norm: Option<Norm<B>>,
    /// The full layers' query, key and value input norms.
    q_input_norm: Option<Norm<B>>,
    k_input_norm: Option<Norm<B>>,
    v_input_norm: Option<Norm<B>>,
    mlp_norm: Norm<B>,
    attn_sconv: Conv<B>,
    mlp_sconv: Conv<B>,
    mlp: Moe<B>,
    /// The looped layers' message gates.
    controllers: Option<Controllers<B>>,
    /// The attention input's query (a sliding layer past the first), or the q, k and v inputs'
    /// three (a full layer), `[3, hidden]`.
    attn_query: Option<Param<Tensor<B, 1>>>,
    attn_queries: Option<Param<Tensor<B, 2>>>,
    mlp_query: Param<Tensor<B, 1>>,
}

/// The Inkling 2 text model.
#[derive(Module, Debug)]
pub struct Inkling<B: Backend> {
    embed: Embedding<B>,
    embed_norm: Norm<B>,
    layers: Vec<Layer<B>>,
    norm: Norm<B>,
    unembed: Linear<B>,
    output_query: Param<Tensor<B, 1>>,
    /// Each looped layer's message queries, two rows a layer: `[query, mlp]` and `[key, value]`.
    message_queries: Option<Param<Tensor<B, 2>>>,
    message_kv_queries: Option<Param<Tensor<B, 2>>>,
    #[module(skip)]
    config: InklingConfig,
    /// The experts, where they are not dense matrices on the module.
    #[module(skip)]
    bank: Option<Arc<ExpertBank>>,
    /// The embedding table and the head as row and column pieces of one shape (bar the last), where
    /// [`Inkling::pretrained_for_inference_in_parts`] made them so (each a run a channel holds
    /// beside 27 GB of BFP8 experts, where the whole table's 232 MB a channel finds none); then
    /// `embed` and `unembed` are never made on the device.
    embed_parts: Vec<Param<Tensor<B, 2>>>,
    unembed_parts: Vec<Param<Tensor<B, 2>>>,
    /// The scales of ones the unit norms take on the card ([`unit`]): not the checkpoint's.
    ones_hidden: Param<Tensor<B, 1>>,
    ones_head: Param<Tensor<B, 1>>,
    /// The numeric contract the model was made for ([`Inkling::for_inference`]), or `None`.
    #[module(skip)]
    numerics: Option<burn_tt::Numerics>,
    /// What it was loaded from ([`burn_tt::snapshot::files`]); empty where that is not known, and it keeps no
    /// trace snapshot then.
    #[module(skip)]
    files: String,
}

impl<B: Backend> Layer<B> {
    fn new(cfg: &InklingConfig, index: usize, device: &B::Device) -> Self {
        let (h, hd) = (cfg.hidden, cfg.head_dim);
        let full = cfg.is_full(index);
        let kv = cfg.kv_heads * hd;
        let kv_conv = || {
            if full {
                KvConv {
                    weight: None,
                    static_w: Some(param([cfg.conv_kernel, kv], device)),
                    weight_proj: Some(linear(h, cfg.kv_heads * cfg.conv_kernel, device)),
                    taps: None,
                    heads: None,
                }
            } else {
                KvConv {
                    weight: Some(param([kv, 1, cfg.conv_kernel], device)),
                    static_w: None,
                    weight_proj: None,
                    taps: None,
                    heads: None,
                }
            }
        };
        let extent = if full { cfg.rel_extent } else { cfg.window };
        let gate = || Gate {
            down: linear(2 * h, cfg.gate_rank, device),
            forget: linear(cfg.gate_rank, h, device),
            gain: linear(cfg.gate_rank, h, device),
        };
        let norm = || Norm::new(h, cfg.eps, device);
        Self {
            attn: Attention {
                wq_du: linear(h, cfg.heads * hd, device),
                wk_dv: linear(h, kv, device),
                wv_dv: linear(h, kv, device),
                wo_ud: linear(cfg.heads * hd, h, device),
                gate_attn: linear(h, cfg.heads * hd, device),
                wr_du: linear(h, cfg.heads * cfg.d_rel, device),
                attn_sink_proj: linear(h, cfg.heads, device),
                q_l2_clip: Scale {
                    scale: param([cfg.heads, hd], device),
                },
                rel_l2_clip: Scale {
                    scale: param([cfg.heads, cfg.d_rel], device),
                },
                rel_logits_proj: RelProj {
                    proj: param([cfg.d_rel, extent], device),
                    rows: None,
                    band: None,
                    band_spread: None,
                    band_diagonal: None,
                },
                k_sconv: kv_conv(),
                v_sconv: kv_conv(),
            },
            attn_norm: (!full).then(norm),
            q_input_norm: full.then(norm),
            k_input_norm: full.then(norm),
            v_input_norm: full.then(norm),
            mlp_norm: norm(),
            attn_sconv: Conv {
                weight: param([h, 1, cfg.conv_kernel], device),
                taps: None,
            },
            mlp_sconv: Conv {
                weight: param([h, 1, cfg.conv_kernel], device),
                taps: None,
            },
            mlp: Moe {
                gate: linear(h, cfg.experts, device),
                gate_bias: param([cfg.experts], device),
                dense: Vec::new(),
            },
            controllers: cfg.is_loop(index).then(|| Controllers {
                attn: gate(),
                k: gate(),
                v: gate(),
                mlp: gate(),
            }),
            attn_query: (index > 0 && !full).then(|| param([h], device)),
            attn_queries: (index > 0 && full).then(|| param([3, h], device)),
            mlp_query: param([h], device),
        }
    }
}

impl<B: Backend> Inkling<B> {
    /// The architecture `config` describes, with random weights and random dense experts (a model to
    /// test the code on, not to run).
    pub fn new(config: &InklingConfig, device: &B::Device) -> Self {
        let mut model = Self::skeleton(config, device);
        let (h, e, ff) = (config.hidden, config.experts, config.expert_ff);
        // With the halves' layout ([`InklingConfig::expert_halves`]) the same random experts, then
        // the zero blocks put in on the host.
        let laid = |t: Tensor<B, 2>, dim: usize| -> Param<Tensor<B, 2>> {
            if !config.expert_halves {
                return Param::from_tensor(t);
            }
            let [rows, cols] = t.dims();
            let v = t.into_data().convert::<f32>().to_vec::<f32>().unwrap();
            let v = config.expert_layout(v, rows, cols, dim);
            let (r, c) = match dim {
                0 => (rows + 2 * ff, cols),
                _ => (rows, cols + 2 * ff),
            };
            Param::from_tensor(Tensor::from_data(TensorData::new(v, [r, c]), device))
        };
        for l in &mut model.layers {
            let n = config.expert_chunk();
            l.mlp.dense = (0..e / n)
                .map(|_| DenseChunk {
                    gate: laid(param([h, n * ff], device).val(), 1),
                    up: laid(param([h, n * ff], device).val(), 1),
                    down: laid(
                        Tensor::random([n * ff, h], Distribution::Normal(0.0, 0.05), device),
                        0,
                    ),
                })
                .collect();
        }
        model.prepared()
    }

    /// The architecture without its experts (a pretrained model's bank holds them).
    fn skeleton(config: &InklingConfig, device: &B::Device) -> Self {
        config.check();
        let looped = config.loop_len() > 0;
        Self {
            embed: EmbeddingConfig::new(config.vocab, config.hidden).init(device),
            embed_norm: Norm::new(config.hidden, config.eps, device),
            layers: (0..config.layers)
                .map(|i| Layer::new(config, i, device))
                .collect(),
            norm: Norm::new(config.hidden, config.eps, device),
            unembed: linear(config.hidden, config.vocab, device),
            output_query: param([config.hidden], device),
            message_queries: looped.then(|| param([2 * config.loop_len(), config.hidden], device)),
            message_kv_queries: looped
                .then(|| param([2 * config.loop_len(), config.hidden], device)),
            config: *config,
            bank: None,
            embed_parts: Vec::new(),
            unembed_parts: Vec::new(),
            ones_hidden: Param::from_tensor(Tensor::ones([config.hidden], device)),
            ones_head: Param::from_tensor(Tensor::ones([config.head_dim], device)),
            numerics: None,
            files: String::new(),
        }
    }

    fn ones(&self) -> Ones<B> {
        Ones {
            hidden: self.ones_hidden.val(),
            head: self.ones_head.val(),
        }
    }

    /// The same model with what each step would otherwise make again made once: every
    /// convolution's taps as rows. A model is made prepared ([`Self::new`], [`Self::pretrained`]).
    pub fn prepared(mut self) -> Self {
        for l in &mut self.layers {
            l.attn_sconv.prepare();
            l.mlp_sconv.prepare();
            l.attn.k_sconv.prepare(self.config.kv_heads);
            l.attn.v_sconv.prepare(self.config.kv_heads);
            l.attn.rel_logits_proj.prepare();
        }
        self
    }

    /// Deal every layer's experts by expert over a tensor-parallel device's two cards
    /// (`docs/guide/multi-card.md`, `burn_tt::tp::place_experts`): each card
    /// holds half the experts (its `gate`, `up` and `down` blocks and a zero block), and its
    /// routed products read only those; everything else stays replicated. Needs the halves'
    /// layout ([`InklingConfig::expert_halves`]); on one card it does nothing.
    pub fn place_experts(self) -> Result<Self, burn_tt::TtError> {
        if !self.config.expert_halves {
            return Err(burn_tt::TtError::unsupported(
                "Inkling's experts dealt by expert need the halves' layout \
                 (`InklingConfig::expert_halves`)",
            ));
        }
        let e = self.config.experts;
        for layer in &self.layers {
            for chunk in &layer.mlp.dense {
                burn_tt::tp::place_experts(&chunk.gate.val(), 1, e)?;
                burn_tt::tp::place_experts(&chunk.up.val(), 1, e)?;
                burn_tt::tp::place_experts(&chunk.down.val(), 0, e)?;
            }
        }
        Ok(self)
    }

    /// [`Inkling::place_experts`] where the experts are in two halves; else the model as it is.
    pub fn place_experts_if_halves(self) -> Result<Self, burn_tt::TtError> {
        match self.config.expert_halves {
            true => self.place_experts(),
            false => Ok(self),
        }
    }

    pub fn config(&self) -> &InklingConfig {
        &self.config
    }

    pub fn device(&self) -> B::Device {
        self.ones_hidden.val().device()
    }

    /// The same model on another backend's `device`: every parameter's values copied (in the
    /// module's visiting order), the bank shared. For a gate that runs one random model on two
    /// backends.
    /// Layer `layer`'s MoE: its router and experts, for [`route`] and [`moe_experts`].
    pub fn moe(&self, layer: usize) -> &Moe<B> {
        &self.layers[layer].mlp
    }

    pub fn copied_to<B2: Backend>(&self, device: &B2::Device) -> Inkling<B2> {
        use burn::module::ModuleVisitor;
        struct Collect(Vec<TensorData>);
        impl<B: Backend> ModuleVisitor<B> for Collect {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
                self.0.push(param.val().into_data());
            }
        }
        struct Fill(std::vec::IntoIter<TensorData>);
        impl<B: Backend> ModuleMapper<B> for Fill {
            fn map_float<const D: usize>(
                &mut self,
                param: Param<Tensor<B, D>>,
            ) -> Param<Tensor<B, D>> {
                let data = self.0.next().expect("as many parameters");
                param.map(|t| {
                    assert_eq!(t.dims().to_vec(), data.shape.to_vec(), "the same shapes");
                    Tensor::from_data(data, &t.device())
                })
            }
        }
        let mut collect = Collect(Vec::new());
        Module::visit(self, &mut collect);
        let dense = self.layers.iter().any(|l| !l.mlp.dense.is_empty());
        let target = if dense {
            Inkling::<B2>::new(&self.config, device)
        } else {
            Inkling::<B2>::skeleton(&self.config, device)
        };
        let mut fill = Fill(collect.0.into_iter());
        let mut out = target.map(&mut fill);
        assert!(fill.0.next().is_none(), "as many parameters");
        out.bank = self.bank.clone();
        out
    }

    /// The experts' bank, where the module does not hold them dense.
    pub fn bank(&self) -> Option<&Arc<ExpertBank>> {
        self.bank.as_ref()
    }

    /// The same model reading its experts from `bank` (a [`ExpertBank::rounded`] one, say).
    pub fn with_bank(mut self, bank: Arc<ExpertBank>) -> Self {
        self.bank = Some(bank);
        self
    }
}
