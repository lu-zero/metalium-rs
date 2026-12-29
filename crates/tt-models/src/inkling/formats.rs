//! The model under a numeric contract: which format each weight is stored in, and the experts
//! as dense matrices.

use std::sync::Arc;

use burn::module::Param;
use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};

use super::config::InklingConfig;
use super::expert_bank::{ExpertBank, Projection};
use super::load::INKLING_FILES;
use super::moe::DenseChunk;
#[cfg(doc)]
use super::moe::{route, Moe};
use super::Inkling;
#[cfg(doc)]
use crate::generate::FixedShapeDecoder;
use crate::load::{weights_files, LoadError, Loaded};
use crate::quant::Format;

impl<B: Backend> Inkling<B> {
    /// The host reference of [`Inkling::for_inference`]: the same values in F32, every matrix the
    /// card would store in a block format rounded as the card holds it (`quant::Emulated`), and
    /// the bank's experts rounded to `experts` ([`ExpertBank::rounded`]). What the card's model
    /// is checked against (the KV cache's BF16 rounding is the card's alone).
    pub fn emulating(self, numerics: burn_tt::Numerics, experts: Format) -> Self {
        let mut model =
            crate::quant::apply(self, &plan(numerics, experts), &crate::quant::Emulated);
        if experts != Format::F32 {
            let bank = model.bank.as_ref().expect("a bank");
            model.bank = Some(Arc::new(bank.rounded(experts)));
        }
        model
    }
}

impl<B: burn_tt::storage::StorageBackend> Inkling<B> {
    /// The model as inference runs it on the card under the numeric contract `numerics` (ADR 0006),
    /// its experts dense matrices ([`Self::with_dense_experts`]):
    ///
    /// - **Reference**: the experts F32 (an NVFP4 value is not a BF16 one), the checkpoint's BF16
    ///   matrices stored BF16 (exact), the embedding table BF16.
    /// - **Performance**: the experts in `experts` (BFP8, or BFP4 the option), the attention's
    ///   and the message gates' matrices BFP8, the embedding table BF16, the head as loaded, the KV
    ///   cache BF16 ([`FixedShapeDecoder::new_cache`]).
    ///
    /// Under both the router, the sinks, the dynamic taps' projections, the queries and every
    /// scale stay F32: small, and the routing is the reference's own F32 ([`route`]).
    pub fn for_inference(self, numerics: burn_tt::Numerics, experts: Format) -> Self {
        let model = self.with_dense_experts(experts);
        model.storing(numerics, experts)
    }

    /// The pretrained checkpoint on `device` as [`Self::for_inference`] makes it, the experts stored
    /// before anything else is on the card: each layer's F32 matrix (1.36 GB) goes up to be stored
    /// and the next one fits the hole it leaves. Loading the other weights first (their random
    /// initialisation then the checkpoint's values, then their formats) leaves holes of every size,
    /// and a later layer's F32 matrix found no run long enough in a channel (2026-11-25, card 1:
    /// 668 MB free in the channel, its longest run 125 MB).
    pub fn pretrained_for_inference(
        config: &InklingConfig,
        numerics: burn_tt::Numerics,
        experts: Format,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let _load = burn_tt::startup::span(burn_tt::startup::Stage::Load);
        let path = weights_files(INKLING_FILES.0, &[INKLING_FILES.1]);
        let bank = Arc::new(ExpertBank::open(&path[0], config)?);
        let dense: Vec<Vec<DenseChunk<B>>> = (0..config.layers)
            .map(|i| dense_layer::<B>(&bank, i, config, experts, device))
            .collect();
        let bank_for_load = ExpertBank::open(&path[0], config)?;
        let (mut model, loaded) = Self::load(config, device, path, bank_for_load, true)?;
        for (l, chunks) in model.layers.iter_mut().zip(dense) {
            l.mlp.dense = chunks;
        }
        model.bank = None;
        Ok((model.storing(numerics, experts), loaded))
    }

    /// [`Self::pretrained_for_inference`] with the embedding table and the head in `parts` pieces:
    /// what fits BFP8 experts on one card (run eagerly: its traces do not fit beside them). Stored
    /// first, the experts leave ~611 MB a channel in runs shorter than a whole table's 232 MB.
    pub fn pretrained_for_inference_in_parts(
        config: &InklingConfig,
        numerics: burn_tt::Numerics,
        experts: Format,
        device: &B::Device,
        parts: usize,
    ) -> Result<(Self, Loaded), LoadError> {
        let _load = burn_tt::startup::span(burn_tt::startup::Stage::Load);
        let path = weights_files(INKLING_FILES.0, &[INKLING_FILES.1]);
        let bank = Arc::new(ExpertBank::open(&path[0], config)?);
        let dense: Vec<Vec<DenseChunk<B>>> = (0..config.layers)
            .map(|i| dense_layer::<B>(&bank, i, config, experts, device))
            .collect();
        let bank_for_load = ExpertBank::open(&path[0], config)?;
        let (mut model, loaded) = Self::load_in(config, device, path, bank_for_load, true, parts)?;
        for (l, chunks) in model.layers.iter_mut().zip(dense) {
            l.mlp.dense = chunks;
        }
        model.bank = None;
        Ok((model.storing(numerics, experts), loaded))
    }

    /// A model whose experts are dense already ([`Self::new`]'s random ones) as
    /// [`Self::for_inference`] makes it: the experts stored in `experts`, the rest in `numerics`'
    /// formats. For probes of the card's model at other shapes.
    pub fn with_formats(mut self, numerics: burn_tt::Numerics, experts: Format) -> Self {
        use burn_tt::storage::TensorStorageExt;
        if experts != Format::F32 {
            for l in &mut self.layers {
                for c in &mut l.mlp.dense {
                    for p in [&mut c.gate, &mut c.up, &mut c.down] {
                        *p = p.clone().map(|t| t.with_storage(experts.storage()));
                    }
                }
            }
        }
        self.storing(numerics, experts)
    }

    /// The non-expert matrices put into `numerics`' formats (the experts are already dense).
    fn storing(self, numerics: burn_tt::Numerics, experts: Format) -> Self {
        // Tables in pieces: the whole ones are never made, so the plan must not touch them.
        let plan = if self.embed_parts.is_empty() {
            plan(numerics, experts)
        } else {
            let p = crate::quant::Plan::new().rule("embed.weight", Format::F32);
            plan_onto(p, numerics, experts)
        };
        let mut model = crate::quant::apply(self, &plan, &crate::quant::Native);
        model.numerics = Some(numerics);
        model
    }

    /// Every layer's experts made dense matrices on the module from the bank, stored in `format`
    /// (F32, or a block floating-point format the card's products read where it lies): what the
    /// card computes the MoE with. A layer's three F32 matrices pass through the host one at a time.
    pub fn with_dense_experts(mut self, format: Format) -> Self {
        let bank = self.bank.clone().expect("a bank to read the experts from");
        let device = self.device();
        let config = self.config;
        for (i, l) in self.layers.iter_mut().enumerate() {
            l.mlp.dense = dense_layer::<B>(&bank, i, &config, format, &device);
        }
        self.bank = None;
        self
    }
}

/// The formats `numerics` stores the non-expert matrices in ([`Inkling::for_inference`]), its
/// experts in `experts`.
fn plan(numerics: burn_tt::Numerics, experts: Format) -> crate::quant::Plan {
    plan_onto(crate::quant::Plan::new(), numerics, experts)
}

/// [`plan`]'s rules after `first`'s.
fn plan_onto(
    first: crate::quant::Plan,
    numerics: burn_tt::Numerics,
    experts: Format,
) -> crate::quant::Plan {
    let stored = match numerics {
        burn_tt::Numerics::Reference => {
            assert_eq!(
                experts,
                Format::F32,
                "the reference contract's experts are F32"
            );
            Format::Bf16Stored
        }
        burn_tt::Numerics::Performance => {
            assert!(
                matches!(experts, Format::Bfp8 | Format::Bfp4 | Format::Bfp2),
                "a block format for the experts"
            );
            Format::Bfp8
        }
    };
    // The head stays as loaded: the checkpoint's BF16 values as a BF16 table
    // (`pretrained_for_inference`, read with an F32 result) or F32.
    let mut plan = first.rule("unembed", Format::F32);
    for m in [
        ".wq_du",
        ".wk_dv",
        ".wv_dv",
        ".wo_ud",
        ".gate_attn",
        ".wr_du",
        "controllers",
    ] {
        plan = plan.rule(m, stored);
    }
    plan.rule("embed.weight", Format::Bf16)
}

/// Layer `layer`'s experts from `bank` as [`Moe`]'s dense chunks on `device`, stored in `format`:
/// each matrix passes through the card as F32 once, one at a time.
fn dense_layer<B: burn_tt::storage::StorageBackend>(
    bank: &Arc<ExpertBank>,
    layer: usize,
    cfg: &InklingConfig,
    format: Format,
    device: &B::Device,
) -> Vec<DenseChunk<B>> {
    use burn_tt::storage::TensorStorageExt;
    let (h, ff, n) = (cfg.hidden, cfg.expert_ff, cfg.expert_chunk());
    let blocks = cfg.expert_blocks();
    // With the halves' layout each matrix is dealt by expert as soon as it is on the card (on two
    // cards: a layer's matrices whole on both would not fit beside the others'; on one card
    // nothing), and dealt as F32, before its stored format lays it out for the products: each
    // card's half is then stored on its own, as a split weight's parts are.
    let store = |v: Vec<f32>, r: usize, c: usize, dim: usize| {
        let t = Tensor::<B, 2>::from_data(TensorData::new(v, [r, c]), device);
        if cfg.expert_halves {
            burn_tt::tp::place_experts(&t, dim, cfg.experts)
                .unwrap_or_else(|e| panic!("layer {layer}'s experts dealt by expert: {e}"));
        }
        let t = if format == Format::F32 {
            t
        } else {
            t.with_storage(format.storage())
        };
        Param::from_tensor(t)
    };
    // To a block format on one card each goes straight from the file, packed as it is read.
    let packed = matches!(format, Format::Bfp8 | Format::Bfp4 | Format::Bfp2);
    if packed && !cfg.expert_halves {
        return (0..cfg.experts / n)
            .map(|c| {
                let [gate, up, down] = [0, 1, 2].map(|which| {
                    let source = Projection {
                        bank: bank.clone(),
                        layer,
                        range: c * n..(c + 1) * n,
                        which,
                    };
                    let source = Arc::new(source);
                    burn_tt::storage::from_source::<B>(source, format.storage(), device)
                });
                let [gate, up, down] = [gate, up, down].map(Param::from_tensor);
                DenseChunk { gate, up, down }
            })
            .collect();
    }
    (0..cfg.experts / n)
        .map(|c| {
            use burn_tt::startup::{timed, Stage};
            let [gate, up, down] = timed(Stage::Decode, || bank.dense(layer, c * n..(c + 1) * n));
            let [gate, up, down] = timed(Stage::HostCopy, || {
                [
                    cfg.expert_layout(gate, h, n * ff, 1),
                    cfg.expert_layout(up, h, n * ff, 1),
                    cfg.expert_layout(down, n * ff, h, 0),
                ]
            });
            DenseChunk {
                gate: store(gate, h, blocks * ff, 1),
                up: store(up, h, blocks * ff, 1),
                down: store(down, blocks * ff, h, 0),
            }
        })
        .collect()
}
