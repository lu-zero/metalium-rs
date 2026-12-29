//! [`Qwen35`] from a checkpoint, and made ready to run: joined products, F32 or BF16 weights.

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor};

use super::config::{Qwen35Config, QWEN3_5_4B};
use super::Qwen35;
use crate::llama::Precision;
use crate::load::{load_safetensors_shards, weights_files, Layout, LoadError, Loaded};

/// Widens every float parameter to F32.
pub(crate) struct ToF32;

impl<B: Backend> ModuleMapper<B> for ToF32 {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.map(|t| t.cast(DType::F32))
    }
}

/// The shards of `Qwen/Qwen3.5-4B` (`cargo xtask fetch-weights --model qwen3.5-4b`).
const QWEN3_5_4B_FILES: [&str; 2] = [
    "model.safetensors-00001-of-00002.safetensors",
    "model.safetensors-00002-of-00002.safetensors",
];

impl<B: Backend> Qwen35<B> {
    /// A pretrained Qwen3.5 checkpoint in `files` of `vendor/weights/<weights>/` whose text shape
    /// `config` gives, keeping its first `config.layers` layers, computing in `precision`. The
    /// language model's tensors live under `model.language_model.` (or `language_model.`, a
    /// checkpoint of the base model alone); the vision tower (`model.visual.`, `visual.`), the
    /// multi-token-prediction head (`mtp.`) and the dropped layers are the only tensors the file may
    /// hold besides.
    pub fn pretrained(
        config: &Qwen35Config,
        weights: &str,
        files: &[&str],
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let _load = burn_tt::startup::span(burn_tt::startup::Stage::Load);
        Self::load(Self::new(config, device), weights, files, precision)
    }

    /// A pretrained Qwen3.5 base model without an output head, read for its last hidden states
    /// ([`Self::hidden`]): a text encoder, such as [`MOSS_TEXT_ENCODER`].
    pub fn text_encoder(
        config: &Qwen35Config,
        weights: &str,
        files: &[&str],
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let mut model = Self::new(config, device);
        model.lm_head = None;
        Self::load(model, weights, files, precision)
    }

    fn load(
        mut model: Self,
        weights: &str,
        files: &[&str],
        precision: Precision,
    ) -> Result<(Self, Loaded), LoadError> {
        let layers = model.config.layers;
        let ignore = move |name: &str| {
            name.starts_with("model.visual.")
                || name.starts_with("visual.")
                || name.starts_with("mtp.")
                || name
                    .strip_prefix("layers.")
                    .and_then(|rest| rest.split('.').next())
                    .and_then(|i| i.parse::<usize>().ok())
                    .is_some_and(|i| i >= layers)
        };
        let loaded = load_safetensors_shards(
            &mut model,
            &weights_files(weights, files),
            &Layout {
                remaps: &[
                    (r"^(model\.)?language_model\.", ""),
                    (r"\.linear_attn\.A_log$", ".linear_attn.a_log"),
                    (r"\.linear_attn\.conv1d\.weight$", ".linear_attn.conv1d"),
                ],
                pytorch: true,
                ignore: &ignore,
            },
        )?;
        let mut model = match precision {
            Precision::Bf16 => model,
            Precision::F32 => model.map(&mut ToF32),
        };
        let files = weights_files(weights, files);
        model.files = burn_tt::snapshot::files(&files).unwrap_or_default();
        Ok((model.prepared(), loaded))
    }

    /// The same model with what each step would otherwise make again made once, the same
    /// arithmetic: the zero-centred norms' `1 + weight`, each DeltaNet's four in-projections and
    /// each MLP's two as one product, the convolution's taps as rows, the decay's `-exp(A_log)`
    /// and the scales that make the queries' and keys' L2 norms one op on the card. A pretrained
    /// model is loaded prepared; apply before storing weights in another format
    /// ([`Self::with_bf16_weights`]), so the fused matrices are what is stored.
    pub fn prepared(mut self) -> Self {
        let cfg = self.config;
        for layer in &mut self.layers {
            layer.input_layernorm.shift();
            layer.post_attention_layernorm.shift();
            if let Some(attn) = &mut layer.self_attn {
                attn.prepare();
            }
            if let Some(net) = &mut layer.linear_attn {
                net.prepare(&cfg);
            }
            layer.mlp.fuse();
        }
        self.norm.shift();
        self
    }

    /// Qwen3.5-4B ([`QWEN3_5_4B`], `cargo xtask fetch-weights --model qwen3.5-4b`), its first
    /// `layers` layers of thirty-two.
    pub fn qwen3_5_4b(
        layers: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        Self::pretrained(
            &QWEN3_5_4B.with_layers(layers),
            "qwen3.5-4b",
            &QWEN3_5_4B_FILES,
            precision,
            device,
        )
    }
}

impl<B: burn_tt::storage::StorageBackend> Qwen35<B> {
    /// The model as inference runs it under the numeric contract `numerics` (ADR 0006): every
    /// matrix in the contract's format ([`crate::quant::Plan::for_numerics`]: BF16 under the
    /// reference contract, BFP8 under the performance one, BFP4 `gate|up` with
    /// [`WeightOptions::mlp_bfp4`]), each a product's weight read where it lies, and the embedding
    /// table a BF16 tensor, its rows widened to the F32 stream. A tied head reads that table,
    /// stored once (roadmap W1: half the F32 table's bytes a step, and no head of its own beside
    /// it). For a loaded (prepared) model of BF16 values.
    ///
    /// [`WeightOptions::mlp_bfp4`]: crate::quant::WeightOptions::mlp_bfp4
    pub fn for_inference(
        self,
        numerics: burn_tt::Numerics,
        options: crate::quant::WeightOptions,
    ) -> Self {
        let stream = self.stream_dtype();
        let mut model = crate::quant::apply(
            self,
            &crate::quant::Plan::for_numerics(numerics, options),
            &crate::quant::Native,
        );
        model.numerics = Some(numerics);
        model.stream = Some(stream);
        // The performance contract's KV cache is BF16, as `Llama`'s
        // ([`crate::quant::WeightOptions::f32_kv_cache`] opts out).
        if numerics == burn_tt::Numerics::Performance && !options.f32_kv_cache {
            model.kv = Some(DType::BF16);
        }
        model
    }

    /// Every matrix but the embedding table stored BF16 ([`crate::quant::Plan::bf16_weights`]),
    /// for an F32 model ([`Precision::F32`]): half the bytes a decode step reads, the arithmetic
    /// F32 on the checkpoint's own BF16 values. That this gives the F32 model's logits bit for bit
    /// is shown for the Llama (`step240`), not yet for this model; `step260_qwen35` checks it
    /// against burn-flex as it checks the F32 model.
    pub fn with_bf16_weights(self) -> Self {
        crate::quant::apply(
            self,
            &crate::quant::Plan::bf16_weights(),
            &crate::quant::Native,
        )
    }
}
