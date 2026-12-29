//! Loading the checkpoints, and the model as inference stores it under a numeric contract.

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor};

use super::config::{LlamaConfig, Precision, SMOLLM2_135M, SMOLLM2_1_7B_INSTRUCT};
use super::Llama;
#[cfg(doc)]
use crate::generate::FixedShapeDecoder;
use crate::load::{load_safetensors, weights_path, Layout, LoadError, Loaded};

/// Widens every float parameter to F32.
struct ToF32;

impl<B: Backend> ModuleMapper<B> for ToF32 {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.map(|t| t.cast(DType::F32))
    }
}

impl<B: Backend> Llama<B> {
    /// A pretrained Llama-architecture checkpoint (`cargo xtask fetch-weights --model <weights>`)
    /// whose shape `config` gives, keeping its first `config.layers` layers, computing in
    /// `precision`. Every tensor the kept layers need must be in the file, and the file must hold
    /// nothing else but the dropped layers.
    pub fn pretrained(
        config: &LlamaConfig,
        weights: &str,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let _load = burn_tt::startup::span(burn_tt::startup::Stage::Load);
        let mut model = Self::new(config, device);
        let layers = config.layers;
        let dropped = move |name: &str| {
            name.strip_prefix("layers.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|i| i.parse::<usize>().ok())
                .is_some_and(|i| i >= layers)
        };
        let loaded = load_safetensors(
            &mut model,
            &weights_path(weights),
            &Layout {
                remaps: &[
                    (
                        r"^model\.layers\.(\d+)\.(input_layernorm|post_attention_layernorm)\.weight$",
                        "layers.$1.$2.gamma",
                    ),
                    (r"^model\.norm\.weight$", "norm.gamma"),
                    (r"^model\.", ""),
                ],
                pytorch: true,
                ignore: &dropped,
            },
        )?;
        let model = match precision {
            Precision::Bf16 => model,
            Precision::F32 => model.map(&mut ToF32),
        };
        let files = burn_tt::snapshot::files(&[weights_path(weights)]).unwrap_or_default();
        Ok((Self { files, ..model }, loaded))
    }

    /// SmolLM2-1.7B-Instruct ([`SMOLLM2_1_7B_INSTRUCT`], `cargo xtask fetch-weights --model
    /// smollm2-1.7b-instruct`), its first `layers` layers of twenty-four.
    pub fn smollm2_1_7b_instruct(
        layers: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        Self::pretrained(
            &SMOLLM2_1_7B_INSTRUCT.with_layers(layers),
            "smollm2-1.7b-instruct",
            precision,
            device,
        )
    }

    /// SmolLM2-135M ([`SMOLLM2_135M`], `cargo xtask fetch-weights --model smollm2-135m`), its
    /// first `layers` layers of thirty.
    pub fn smollm2_135m(
        layers: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        Self::pretrained(
            &SMOLLM2_135M.with_layers(layers),
            "smollm2-135m",
            precision,
            device,
        )
    }
}

impl<B: burn_tt::storage::StorageBackend> Llama<B> {
    /// The model as inference runs it under the numeric contract `numerics` (ADR 0006): fused
    /// ([`Llama::fused`]), every matrix stored in the contract's format
    /// ([`crate::quant::Plan::for_numerics`]: BF16 under the reference contract, BFP8 under the
    /// performance one, and BFP4 for `gate|up` with [`WeightOptions::mlp_bfp4`]), and the
    /// embedding table a BF16 tensor, its rows widened to the F32 stream. A tied head reads that
    /// table, stored once (roadmap W1; [`WeightOptions::untied_head`] stores a head of its own
    /// beside it).
    /// For a checkpoint of BF16 values, as every one `tt-models` loads. A traced generator captures
    /// the model's steps under its contract ([`FixedShapeDecoder::numerics`]).
    ///
    /// [`WeightOptions::mlp_bfp4`]: crate::quant::WeightOptions::mlp_bfp4
    /// [`WeightOptions::untied_head`]: crate::quant::WeightOptions::untied_head
    pub fn for_inference(
        self,
        numerics: burn_tt::Numerics,
        options: crate::quant::WeightOptions,
    ) -> Self {
        let plan = crate::quant::Plan::for_numerics(numerics, options);
        self.for_inference_as(numerics, options, &plan)
    }

    /// [`Llama::for_inference`] with each matrix stored as `plan` says, which names the fused
    /// matrices: a quantized checkpoint's formats ([`crate::quant::QuantManifest::plan`]).
    pub fn for_inference_as(
        self,
        numerics: burn_tt::Numerics,
        options: crate::quant::WeightOptions,
        plan: &crate::quant::Plan,
    ) -> Self {
        let stream = self.stream_dtype();
        // On a tensor-parallel device each projection is dealt over the cards before it is
        // stored (nothing on one card).
        let model = self.fused();
        let model = if options.untied_head {
            model.untied()
        } else {
            model
        };
        let model = model
            .place_split()
            .unwrap_or_else(|e| panic!("dealing the projections over the cards: {e}"));
        let mut model = crate::quant::apply(model, plan, &crate::quant::Native);
        model.stream = Some(stream);
        // The performance contract's products read BF16 activations, each rounded once where it
        // is made ([`crate::quant::WeightOptions::f32_activations`] opts out); the reference
        // contract's read F32, bit for bit.
        if numerics == burn_tt::Numerics::Performance && !options.f32_activations {
            model.operand = Some(DType::BF16);
        }
        // The performance contract's KV cache is BF16 ([`crate::quant::WeightOptions::f32_kv_cache`]
        // opts out); the reference contract's is the stream's, F32.
        if numerics == burn_tt::Numerics::Performance && !options.f32_kv_cache {
            model.kv = Some(DType::BF16);
        }
        model.numerics = Some(numerics);
        model
    }

    /// Every weight but the embedding table stored BF16, the output head untied first
    /// ([`Llama::untied`], [`crate::quant::Plan::bf16_weights`]): half the bytes a decode step
    /// reads, and for a BF16 checkpoint widened to F32 ([`Precision::F32`]) the same logits **bit
    /// for bit**, since BF16 storage holds those values exactly and burn-tt multiplies them as it
    /// multiplies F32 (`docs/guide/storage-formats.md`). Apply after [`Llama::fused`], so the
    /// fused matrices are the ones stored.
    pub fn with_bf16_weights(self) -> Self {
        self.with_stored_weights(crate::quant::Format::Bf16Stored)
    }

    /// Every weight but the embedding table stored in `format` (BF16 or BFP8/4/2), the output
    /// head untied first ([`crate::quant::Plan::stored_weights`]). Each product reads its weight in
    /// that format where it lies and computes the values it decodes to in F32, so the logits equal
    /// the F32 model's whose weights hold those values, bit for bit
    /// (`docs/guide/storage-formats.md`). Apply after [`Llama::fused`].
    pub fn with_stored_weights(self, format: crate::quant::Format) -> Self {
        crate::quant::apply(
            self.untied(),
            &crate::quant::Plan::stored_weights(format),
            &crate::quant::Native,
        )
    }
}
