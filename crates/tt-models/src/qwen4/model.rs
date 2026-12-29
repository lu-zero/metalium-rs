//! The Qwen4 MoE text decoder, eager, one sequence: the host model (burn-flex) the reference and
//! the card are compared through.
//!
//! A token is embedded, and the embedding is tiled into [`Qwen4Config::hc_count`] streams. Each
//! layer then does three things:
//! - **The n-gram layer** ([`Qwen4Config::ple_layer`] only): its addition to the streams
//!   ([`PleLayer`]), from the rows the host looks up ([`NgramTable`]).
//! - **The token mixer:** it reads its input from the streams ([`HyperConnection::read`]), runs
//!   (a DeltaNet, or the gated attention every [`Qwen35Config::full_every`]th layer), and writes
//!   back ([`write`]).
//! - **The MoE:** the same read and write, around the routed experts (softmax, the top 8
//!   renormalised, from the [`ExpertBank`]) plus the shared expert gated by
//!   `sigmoid(shared_expert_gate(x))`.
//!
//! The model's last read (`hyper_connection_mixer`) goes to the untied head with no norm.
//!
//! The attention is QSA ([`super::qsa`]): past [`Qwen4Config::dense_limit`] tokens each query attends
//! to the keys its layer's indexer selects; up to it, to every key, so a pass attending to no more
//! positions computes no selection. The indexer's raw keys are cached only for states longer than
//! that.

mod cache;
mod decoder;
mod eager;
mod fixed;
mod loader;

use std::ops::Range;
use std::sync::Arc;

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Distribution, Int, Tensor};
use burn_tt::Zeros;

use super::experts::ExpertBank;
use super::hyper::HyperConnection;
use super::ple::{NgramContext, NgramHash, NgramRows, PleLayer, SyntheticTable};
use super::qsa::QsaIndexer;
use super::Qwen4Config;
use crate::moe::{DenseExperts, ExpertLayout};
use crate::quant::Format;
use crate::qwen35::{linear, GatedAttention, GatedDeltaNet, LayerState, Mlp};

pub use cache::{Passed, Qwen4Cache};
pub(in crate::qwen4) use loader::{dense_layer, VectorsToF32};

/// The MoE block's parameters on the module: the router, the shared expert and its gate, and on
/// the card the routed experts as dense matrices ([`Qwen4::with_dense_experts`]). Elsewhere the
/// routed experts are the [`ExpertBank`]'s.
#[derive(Module, Debug)]
pub struct SparseMoe<B: Backend> {
    /// The router, `[hidden, experts]`.
    pub(crate) gate: Linear<B>,
    pub(crate) shared_expert: Mlp<B>,
    /// `[hidden, 1]`.
    pub(crate) shared_expert_gate: Linear<B>,
    /// Every expert, one chunk ([`ExpertLayout`]), or none.
    pub(crate) dense: Vec<DenseExperts<B>>,
}

/// One decoder layer: exactly one of `linear_attn` and `self_attn` is present, `indexer` with
/// `self_attn` (the checkpoint's `self_attn.indexer`), and `ple` only on [`Qwen4Config::ple_layer`].
#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    pub(crate) linear_attn: Option<GatedDeltaNet<B>>,
    pub(crate) self_attn: Option<GatedAttention<B>>,
    pub(crate) indexer: Option<QsaIndexer<B>>,
    pub(crate) ple: Option<PleLayer<B>>,
    pub(crate) attn_hyper_connection: HyperConnection<B>,
    pub(crate) mlp_hyper_connection: HyperConnection<B>,
    pub(crate) mlp: SparseMoe<B>,
}

/// The Qwen4 MoE text model, or a run of its layers ([`Self::stage_for_inference`]): the embedding
/// is then on the stage with the first layer, the mixer and the head on the one with the last.
#[derive(Module, Debug)]
pub struct Qwen4<B: Backend> {
    pub(crate) embed_tokens: Option<Embedding<B>>,
    pub(crate) layers: Vec<Layer<B>>,
    pub(crate) hyper_connection_mixer: Option<HyperConnection<B>>,
    pub(crate) lm_head: Option<Linear<B>>,
    /// Which of the model's layers `layers` are: all of them but for a pipeline stage.
    #[module(skip)]
    span: Range<usize>,
    /// Not a parameter.
    pub(super) config: Qwen4Config,
    /// The routed experts, in the memory-mapped checkpoint, where they are not dense on the
    /// module. Not parameters.
    #[module(skip)]
    pub(super) bank: Option<Arc<ExpertBank>>,
    /// The n-gram rows: the checkpoint's table, or a synthetic one. Not parameters.
    #[module(skip)]
    table: Option<Arc<dyn NgramRows>>,
    /// The n-gram hash, made once: its moduli are 16 prime searches from `ngram_vocab_base`.
    #[module(skip)]
    hash: NgramHash,
    /// Where the dense experts' matrices keep zero blocks ([`ExpertLayout`]).
    #[module(skip)]
    pub(super) zeros: Zeros,
    /// The numeric contract the model was stored for ([`Qwen4::pretrained_for_inference`]).
    #[module(skip)]
    pub(super) numerics: Option<burn_tt::Numerics>,
    /// The DeltaNets' rule for a chunk of 32 rows or more chunkwise, in blocks of 32
    /// (`qwen35::delta_rule_blocks`: the performance contract's prefill;
    /// set with it, on the card's model and on flex's emulation of it), else a token at a time.
    #[module(skip)]
    pub(super) delta_blocks: bool,
    /// The shortest cache laid by the blocks its attention chooses ([`BLOCKS_FROM`]).
    #[module(skip)]
    blocks_from: usize,
    /// The tokens a pass of guesses takes ([`Qwen4::set_held_rows`]); 0: the caches hold none.
    #[module(skip)]
    held_rows: usize,
    /// What guesses the tokens after one, beside the last layers: an [`Mtp`] of this backend
    /// ([`Qwen4::set_guesser`]), its type erased because the derive skips no field that names `B`.
    #[module(skip)]
    guesser: Option<Arc<dyn std::any::Any + Send + Sync>>,
    /// What it was loaded from ([`burn_tt::snapshot::files`]), its guesser too; empty where that is not
    /// known, and it keeps no trace snapshot then.
    #[module(skip)]
    pub(super) files: String,
}

/// The shortest cache whose prompt chunks read each query's chosen blocks alone
/// (`burn_tt::attention_chosen`); a shorter one's read the whole cache under a mask. The first costs
/// a chunk nearly the same at any length, the second grows with the cache. Measured on four layers
/// (`docs/guide/attention.md`).
pub const BLOCKS_FROM: usize = 16_384;

/// The format the card stores the routed experts in under `numerics` (ADR 0006): F32 under the
/// reference contract (an FP8 expert times its block scale is not a BF16 value), BFP8 under the
/// performance contract. `None` for F32.
pub(super) fn experts_format(numerics: burn_tt::Numerics) -> Option<Format> {
    match numerics {
        burn_tt::Numerics::Reference => None,
        burn_tt::Numerics::Performance => Some(Format::Bfp8),
    }
}

/// The formats of every other matrix under `numerics` (ADR 0006): the checkpoint's BF16 values
/// stored BF16 under the reference contract (exact), BFP8 under the performance contract; under
/// both, the embedding table a BF16 tensor, and the router and the shared expert's gate F32 (the
/// reference's own routing). The dense experts are stored as they are made, not by this plan.
pub fn storage_plan(numerics: burn_tt::Numerics) -> crate::quant::Plan {
    let matrices = match numerics {
        burn_tt::Numerics::Reference => Format::Bf16Stored,
        burn_tt::Numerics::Performance => Format::Bfp8,
    };
    crate::quant::Plan::new()
        .rule(".mlp.dense.", Format::F32)
        .rule(".mlp.gate.", Format::F32)
        .rule("shared_expert_gate", Format::F32)
        // The indexer's scores only choose keys, but a rounding that moves one past another
        // changes the choice: stored BF16, as the checkpoint holds it.
        .rule(".indexer.", Format::Bf16Stored)
        .rule("embed_tokens", Format::Bf16)
        .rule("", matrices)
}

/// What the model keeps between steps of one sequence.
pub struct State<B: Backend> {
    layers: Vec<LayerState<B>>,
    /// The n-gram layer's convolution inputs, and the hash's last tokens.
    ple_conv: Option<Tensor<B, 3>>,
    ngram: NgramContext,
    /// Each attention layer's indexer keys, `[1, 1, max_len, indexer_dim]` F32: only for a state
    /// longer than [`Qwen4Config::dense_limit`], where the selection is not every key.
    index_keys: Vec<Tensor<B, 4>>,
    len: usize,
    max_len: usize,
}

impl<B: Backend> State<B> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<B: Backend> Layer<B> {
    /// Layer `index` with its initialiser's weights, and random dense experts when `experts`.
    fn new(cfg: &Qwen4Config, index: usize, experts: bool, device: &B::Device) -> Self {
        let m = &cfg.mixer;
        let full = m.is_full(index);
        let hc = |inject| {
            HyperConnection::new(
                cfg.hc_count,
                m.hidden,
                cfg.hc_lowrank,
                m.eps,
                inject,
                device,
            )
        };
        Self {
            linear_attn: (!full).then(|| GatedDeltaNet::new(m, device)),
            self_attn: full.then(|| GatedAttention::new(m, device)),
            indexer: full.then(|| QsaIndexer::new(cfg, device)),
            ple: (index == cfg.ple_layer).then(|| PleLayer::new(cfg, device)),
            attn_hyper_connection: hc(true),
            mlp_hyper_connection: hc(true),
            mlp: SparseMoe {
                gate: linear(m.hidden, cfg.experts, device),
                shared_expert: Mlp::new(m.hidden, cfg.shared_ff, device),
                shared_expert_gate: linear(m.hidden, 1, device),
                dense: match experts {
                    true => {
                        let (h, w) = (m.hidden, cfg.experts * cfg.expert_ff);
                        let scale = 1.0 / (h as f64).sqrt();
                        let random = |shape: [usize; 2], scale: f64| {
                            Tensor::random(shape, Distribution::Normal(0.0, scale), device)
                        };
                        vec![DenseExperts::new(
                            random([h, w], scale),
                            random([h, w], scale),
                            random([w, h], 1.0 / (cfg.expert_ff as f64).sqrt()),
                        )]
                    }
                    false => Vec::new(),
                },
            },
        }
    }
}

impl<B: Backend> Qwen4<B> {
    /// The architecture `config` describes, with its initialiser's weights and no experts or
    /// n-gram table ([`Self::pretrained`] opens them).
    pub fn new(config: &Qwen4Config, device: &B::Device) -> Self {
        Self::skeleton(config, 0..config.mixer.layers, false, device)
    }

    /// A whole model with random weights: its experts dense on the module, and a synthetic n-gram
    /// table ([`SyntheticTable`]). For gates at toy shapes ([`super::QWEN4_TOY`]).
    pub fn random(config: &Qwen4Config, device: &B::Device) -> Self {
        let mut model = Self::skeleton(config, 0..config.mixer.layers, true, device);
        let heads = model.hash.heads();
        model.table = Some(Arc::new(SyntheticTable {
            dim: config.ple_dim / heads,
            seed: config.seed,
        }));
        model
    }

    pub(super) fn skeleton(
        config: &Qwen4Config,
        span: Range<usize>,
        experts: bool,
        device: &B::Device,
    ) -> Self {
        let m = &config.mixer;
        m.check();
        assert!(
            span.start <= span.end && span.end <= m.layers,
            "layers {span:?} of {}",
            m.layers
        );
        let (first, last) = (span.start == 0, span.end == m.layers);
        assert!(!m.tied_head, "Qwen4's head is untied");
        Self {
            embed_tokens: first.then(|| EmbeddingConfig::new(m.vocab, m.hidden).init(device)),
            layers: span
                .clone()
                .map(|i| Layer::new(config, i, experts, device))
                .collect(),
            hyper_connection_mixer: last.then(|| {
                HyperConnection::new(
                    config.hc_count,
                    m.hidden,
                    config.hc_lowrank,
                    m.eps,
                    false,
                    device,
                )
            }),
            lm_head: last.then(|| linear(m.hidden, m.vocab, device)),
            span,
            config: *config,
            bank: None,
            table: None,
            hash: NgramHash::new(config, 0),
            zeros: Zeros::None,
            numerics: None,
            delta_blocks: false,
            blocks_from: BLOCKS_FROM,
            held_rows: 0,
            guesser: None,
            files: String::new(),
        }
    }

    /// The cold-lookup probe ([`NgramRows::probe_evict`]): the n-gram table's rows dropped from
    /// the host's page cache, with its resident pages before and after, of all of them.
    pub fn probe_evict_ngram_rows(&self) -> std::io::Result<Option<[usize; 3]>> {
        match &self.table {
            Some(table) => table.probe_evict(),
            None => Ok(None),
        }
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// How the dense experts lie in their matrices.
    pub fn layout(&self) -> ExpertLayout {
        ExpertLayout {
            experts: self.config.experts,
            ff: self.config.expert_ff,
            zeros: self.zeros,
        }
    }

    pub fn device(&self) -> B::Device {
        match &self.embed_tokens {
            Some(table) => table.weight.val().device(),
            None => self.layers[0].mlp.gate.weight.val().device(),
        }
    }

    /// Which of the model's layers are here.
    pub fn span(&self) -> Range<usize> {
        self.span.clone()
    }

    /// `tokens`' four streams `[n, t, hc_count * hidden]`, each the embedding.
    fn embedded(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let table = self
            .embed_tokens
            .as_ref()
            .expect("the first layers' embedding");
        let embedded = table.forward(tokens).cast(DType::F32);
        embedded.repeat_dim(2, self.config.hc_count)
    }

    fn head_weight(&self) -> Tensor<B, 2> {
        let head = self.lm_head.as_ref().expect("the last layers' head");
        head.weight.val().cast(DType::F32)
    }
}

#[cfg(test)]
mod tests;
