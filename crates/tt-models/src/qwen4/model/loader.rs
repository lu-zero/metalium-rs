//! [`Qwen4`] from a checkpoint, whole or a run of its layers, stored as each numeric contract asks.

use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor, TensorData};
use burn_tt::Zeros;

use super::super::experts::{ExpertBank, Projection};
use super::super::mtp::Mtp;
use super::super::ple::{NgramRows, NgramTable};
use super::super::{Qwen4Config, QWEN4_35B_A3B, QWEN4_35B_A3B_FILES, QWEN4_35B_A3B_MODEL};
use super::{experts_format, storage_plan, Qwen4};
use crate::llama::Precision;
use crate::load::{load_mapped_shards, weights_files, LoadError, Loaded};
use crate::moe::{DenseExperts, ExpertLayout, LaidOut};
use crate::quant::Format;
use crate::qwen35::ToF32;

/// The experts' layout of a whole model: two halves, each closed by a zero block, or plain.
fn halves_or_none(halves: bool) -> Zeros {
    match halves {
        true => Zeros::Halves,
        false => Zeros::None,
    }
}

/// Whether the DeltaNets' rule runs chunkwise under `numerics`: under the performance contract
/// only. The reference contract keeps the token-at-a-time op, bit for bit the composition.
pub(super) fn delta_blocks(numerics: burn_tt::Numerics) -> bool {
    numerics == burn_tt::Numerics::Performance
}

/// Every parameter but the matrices to F32: what a model whose matrices are stored in another
/// format takes before they are ([`Qwen4::pretrained_for_inference`]).
pub(in crate::qwen4) struct VectorsToF32;

impl<B: Backend> ModuleMapper<B> for VectorsToF32 {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        match D {
            2 => param,
            _ => param.map(|t| t.cast(DType::F32)),
        }
    }
}

impl<B: Backend> Qwen4<B> {
    /// The same model on another backend's `device`: every parameter's values, and the same bank
    /// and n-gram table.
    pub fn copied_to<B2: Backend>(&self, device: &B2::Device) -> Qwen4<B2> {
        self.copied_layers_to(self.span.clone(), device)
    }

    /// [`Self::copied_to`] of layers `span` alone, as a pipeline stage holds them.
    pub fn copied_layers_to<B2: Backend>(
        &self,
        span: Range<usize>,
        device: &B2::Device,
    ) -> Qwen4<B2> {
        assert!(
            self.span.start <= span.start && span.end <= self.span.end,
            "layers {span:?} of {:?}",
            self.span
        );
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
                    let dtype = data.dtype;
                    Tensor::from_data(data, (&t.device(), dtype))
                })
            }
        }
        let mut collect = Collect(Vec::new());
        // The module's own order: the embedding, the layers, the mixer, the head.
        if span.start == 0 {
            self.embed_tokens.visit(&mut collect);
        }
        let from = self.span.start;
        for layer in &self.layers[span.start - from..span.end - from] {
            layer.visit(&mut collect);
        }
        if span.end == self.config.mixer.layers {
            self.hyper_connection_mixer.visit(&mut collect);
            self.lm_head.visit(&mut collect);
        }
        let dense = self.layers.iter().any(|l| !l.mlp.dense.is_empty());
        let mut target = Qwen4::<B2>::skeleton(&self.config, span, dense, device);
        target.bank = self.bank.clone();
        target.table = self.table.clone();
        target.zeros = self.zeros;
        target.numerics = self.numerics;
        target.delta_blocks = self.delta_blocks;
        target.blocks_from = self.blocks_from;
        target.held_rows = self.held_rows;
        let mut fill = Fill(collect.0.into_iter());
        let target = target.map(&mut fill);
        assert!(fill.0.next().is_none(), "as many parameters");
        target
    }

    /// The pretrained checkpoint in `files` of `vendor/weights/<weights>/`, its first
    /// `config.mixer.layers` layers, computing in `precision`.
    ///
    /// The file's other tensors, left by name:
    /// - the routed experts, opened as an [`ExpertBank`];
    /// - the n-gram table, opened as an [`NgramTable`];
    /// - the vision tower and the multi-token-prediction head;
    /// - the dropped layers.
    pub fn pretrained(
        config: &Qwen4Config,
        weights: &str,
        files: &[&str],
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let paths: Vec<PathBuf> = weights_files(weights, files);
        let matrices_f32 = match precision {
            Precision::F32 => true,
            Precision::Bf16 => false,
        };
        let (mut model, loaded) =
            Self::load(config, 0..config.mixer.layers, &paths, matrices_f32, device)?;
        model.bank = Some(Arc::new(ExpertBank::open(&paths, config)?));
        Ok((model, loaded))
    }

    /// Layers `span` of the checkpoint in `paths` but the experts, prepared, with the n-gram table: every
    /// matrix in the file's BF16 unless `matrices_f32`, everything else F32.
    fn load(
        config: &Qwen4Config,
        span: Range<usize>,
        paths: &[PathBuf],
        matrices_f32: bool,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        const TEXT: &str = "model.language_model.";
        let (from, until) = (span.start, span.end);
        let (first, last) = (from == 0, until == config.mixer.layers);
        let ignore = move |name: &str| {
            let text = name.strip_prefix(TEXT);
            let layer = text
                .and_then(|rest| rest.strip_prefix("layers."))
                .and_then(|rest| rest.split('.').next())
                .and_then(|i| i.parse::<usize>().ok());
            name.starts_with("model.visual.")
                || name.starts_with("mtp.")
                || name.contains(".mlp.experts.")
                || name.contains(".ple.ple_embedding.")
                || layer.is_some_and(|i| !(from..until).contains(&i))
                || !first && text.is_some_and(|rest| rest.starts_with("embed_tokens."))
                || !last
                    && (name.starts_with("lm_head.")
                        || text.is_some_and(|rest| rest.starts_with("hyper_connection_mixer.")))
        };
        // The module's names are the file's but for the text model's prefix, the head's lack of
        // it, and three parameters the module holds as tensors rather than as layers.
        let name = |path: &str| {
            if path.starts_with("lm_head.") {
                return path.to_string();
            }
            // The indexer is the layer's on the module, its attention's in the file.
            let path = path.replacen(".indexer.", ".self_attn.indexer.", 1);
            // The module counts its layers from the stage's first.
            let in_layer = path
                .strip_prefix("layers.")
                .and_then(|rest| rest.split_once('.'));
            let path = match in_layer {
                Some((i, rest)) => {
                    let i: usize = i.parse().expect("a layer's index");
                    format!("layers.{}.{rest}", from + i)
                }
                None => path,
            };
            let path = path.as_str();
            let path = if let Some(stem) = path.strip_suffix(".linear_attn.a_log") {
                format!("{stem}.linear_attn.A_log")
            } else if path.ends_with(".conv1d") {
                format!("{path}.weight")
            } else {
                path.to_string()
            };
            format!("{TEXT}{path}")
        };
        let (model, loaded) = load_mapped_shards(
            Self::skeleton(config, span.clone(), false, device),
            paths,
            &name,
            &ignore,
        )?;
        let mut model = match matrices_f32 {
            true => model.map(&mut ToF32),
            false => model.map(&mut VectorsToF32),
        };
        model.files = burn_tt::snapshot::files(paths).unwrap_or_default();
        let m = config.mixer;
        for layer in &mut model.layers {
            if let Some(attn) = &mut layer.self_attn {
                attn.prepare();
            }
            if let Some(indexer) = &mut layer.indexer {
                indexer.prepare();
            }
            if let Some(net) = &mut layer.linear_attn {
                net.prepare(&m);
            }
        }
        if span.contains(&config.ple_layer) {
            let table: Arc<dyn NgramRows> = Arc::new(NgramTable::open(paths, config, &model.hash)?);
            model.table = Some(table);
        }
        Ok((model, loaded))
    }

    /// The model's stored values kept, its arithmetic run under `numerics` (ADR 0006): what a
    /// [`TracedGenerator`](crate::generate::TracedGenerator) captures under, and the KV cache's
    /// dtype (BF16 under the performance contract, else F32). A probe of what a contract's
    /// arithmetic costs on values another contract stored (`silicon_tp_qwen4`).
    pub fn computing_under(mut self, numerics: burn_tt::Numerics) -> Self {
        self.numerics = Some(numerics);
        self.delta_blocks = delta_blocks(numerics);
        self
    }

    /// Lay caches of `positions` or more by the blocks the attention chooses, in place of
    /// [`BLOCKS_FROM`]: for a gate, whose caches are short.
    pub fn set_blocks_from(&mut self, positions: usize) {
        self.blocks_from = positions;
    }

    /// Give this model's caches room for the updates of a pass of `t` tokens that may yet be
    /// refused ([`Self::held_pass`]): the last token chosen and `t - 1` guesses. At most the
    /// positions of an indexer group, of which a pass writes one.
    pub fn set_held_rows(&mut self, t: usize) {
        assert!(
            t <= self.config.indexer_compress,
            "a pass of {t} held tokens writes more than one group of {}",
            self.config.indexer_compress
        );
        self.held_rows = t;
    }

    /// Have `mtp` guess the tokens a pass of [`Self::set_held_rows`] takes after the last chosen one:
    /// for a model with its last layers. Its keys are kept in this model's caches, a row a position,
    /// and written by every prompt chunk.
    pub fn set_guesser(&mut self, mtp: Mtp<B>) {
        assert!(self.lm_head.is_some(), "a guesser beside the last layers");
        assert!(self.held_rows > 1, "a pass of guesses to guess for");
        self.guesser = Some(Arc::new(mtp));
    }

    pub(super) fn guesser(&self) -> Option<&Mtp<B>> {
        let guesser = self.guesser.as_ref()?;
        Some(guesser.downcast_ref().expect("a guesser of this backend"))
    }

    /// The host reference of [`Qwen4::pretrained_for_inference`]: the same values in F32, every
    /// matrix the card would store in another format rounded as the card holds it
    /// ([`crate::quant::Emulated`]), and the bank's experts rounded as the card stores them
    /// ([`ExpertBank::rounded`]). What the card's model is checked against (the KV cache's BF16
    /// rounding is the card's alone).
    pub fn emulating(self, numerics: burn_tt::Numerics) -> Result<Self, LoadError> {
        let mut model = crate::quant::apply(self, &storage_plan(numerics), &crate::quant::Emulated);
        model.delta_blocks = delta_blocks(numerics);
        if let Some(format) = experts_format(numerics) {
            let bank = model.bank.as_ref().expect("a bank");
            model.bank = Some(Arc::new(bank.rounded(format)?));
        }
        Ok(model)
    }

    /// Qwen4-35B-A3B ([`QWEN4_35B_A3B`], `cargo xtask fetch-weights --model qwen4-35b-a3b`), its
    /// first `layers` layers of forty.
    pub fn qwen4_35b_a3b(
        layers: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        Self::pretrained(
            &QWEN4_35B_A3B.with_layers(layers),
            QWEN4_35B_A3B_MODEL,
            &QWEN4_35B_A3B_FILES,
            precision,
            device,
        )
    }
}

impl<B: burn_tt::storage::StorageBackend> Qwen4<B> {
    /// Every layer's experts made dense matrices on the module from the bank (`[hidden, experts
    /// ff]` for `gate` and `up`, `[experts ff, hidden]` for `down`), stored in `format` (F32, or a
    /// block floating-point format the card's products read where it lies): what the card
    /// computes the MoE with. With `halves`, each half of the experts closed by a zero block, and
    /// on a tensor-parallel device each matrix dealt by expert as soon as it is on the card
    /// (`burn_tt::tp::place_experts`, before its stored format lays it out). A layer's three F32
    /// matrices pass through the host one at a time.
    pub fn with_dense_experts(mut self, format: Format, halves: bool) -> Self {
        let bank = self.bank.take().expect("a bank to read the experts from");
        let device = self.device();
        self.zeros = halves_or_none(halves);
        let layout = self.layout();
        let hidden = self.config.mixer.hidden;
        let first = self.span.start;
        for (i, l) in self.layers.iter_mut().enumerate() {
            l.mlp.dense = vec![dense_layer(
                &bank,
                first + i,
                layout,
                hidden,
                format,
                &device,
            )];
        }
        self
    }

    /// The pretrained checkpoint on `device` as inference runs it under the numeric contract
    /// `numerics` (ADR 0006), its first `config.mixer.layers` layers:
    ///
    /// - the routed experts dense matrices ([`Self::with_dense_experts`]): F32 under the reference
    ///   contract, BFP8 under the performance contract; with `halves`, in two halves, dealt by
    ///   expert over a tensor-parallel device's two cards;
    /// - every other matrix as [`storage_plan`] says, and the KV cache BF16 under the performance
    ///   contract.
    ///
    /// The experts are stored before anything else is on the card (each layer's F32 matrices go
    /// up to be stored one at a time, and the next fits the hole one leaves: Inkling's lesson,
    /// `inkling::Inkling::pretrained_for_inference`). The other matrices are loaded as the file's
    /// BF16 values and stored one at a time after `prepare` fuses them.
    pub fn pretrained_for_inference(
        config: &Qwen4Config,
        weights: &str,
        files: &[&str],
        numerics: burn_tt::Numerics,
        halves: bool,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let span = 0..config.mixer.layers;
        let zeros = halves_or_none(halves);
        Self::stage_for_inference(config, span, weights, files, numerics, zeros, device)
    }

    /// [`Self::pretrained_for_inference`] of layers `span` alone: a pipeline's stage
    /// ([`crate::pipeline::TracedPipeline`]), nothing of the other layers on `device`. A stage's
    /// experts are whole on its card, with [`Zeros::Last`] for its route tables' unused pages.
    pub fn stage_for_inference(
        config: &Qwen4Config,
        span: Range<usize>,
        weights: &str,
        files: &[&str],
        numerics: burn_tt::Numerics,
        zeros: Zeros,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let _load = burn_tt::startup::span(burn_tt::startup::Stage::Load);
        let paths: Vec<PathBuf> = weights_files(weights, files);
        let bank = Arc::new(ExpertBank::open(&paths, config)?);
        let layout = ExpertLayout {
            experts: config.experts,
            ff: config.expert_ff,
            zeros,
        };
        let format = experts_format(numerics).unwrap_or(Format::F32);
        let dense: Vec<DenseExperts<B>> = span
            .clone()
            .map(|i| dense_layer(&bank, i, layout, config.mixer.hidden, format, device))
            .collect();
        drop(bank);
        let (model, loaded) = Self::load(config, span, &paths, false, device)?;
        let mut model = crate::quant::apply(model, &storage_plan(numerics), &crate::quant::Native);
        for (l, d) in model.layers.iter_mut().zip(dense) {
            l.mlp.dense = vec![d];
        }
        model.zeros = zeros;
        model.numerics = Some(numerics);
        model.delta_blocks = delta_blocks(numerics);
        Ok((model, loaded))
    }

    /// [`Self::pretrained_for_inference`] of Qwen4-35B-A3B's first `layers` layers.
    pub fn qwen4_35b_a3b_for_inference(
        layers: usize,
        numerics: burn_tt::Numerics,
        halves: bool,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        Self::pretrained_for_inference(
            &QWEN4_35B_A3B.with_layers(layers),
            QWEN4_35B_A3B_MODEL,
            &QWEN4_35B_A3B_FILES,
            numerics,
            halves,
            device,
        )
    }
}

/// Layer `layer`'s experts from `bank` as one [`DenseExperts`] on `device` in `layout`, stored in
/// `format`: each matrix passes through the card as F32 once, one at a time. With the halves'
/// layout each is dealt by expert as soon as it is on the card (on two cards a layer's matrices
/// whole on both would not fit beside the others'; on one card nothing), before its stored format
/// lays it out for the products: each card's half is then stored on its own.
/// The model code's section on `device` for the ops queued until it is dropped
/// ([`burn_tt::profile::section`], `TT_SECTIONS=1`; nothing otherwise).
pub(super) fn section<B: Backend>(
    device: &B::Device,
    name: &'static str,
) -> burn_tt::profile::Section {
    burn_tt::profile::section::<B>(device, name)
}

pub(in crate::qwen4) fn dense_layer<B: burn_tt::storage::StorageBackend>(
    bank: &Arc<ExpertBank>,
    layer: usize,
    layout: ExpertLayout,
    hidden: usize,
    format: Format,
    device: &B::Device,
) -> DenseExperts<B> {
    use burn_tt::storage::TensorStorageExt;
    let (h, ff, e) = (hidden, layout.ff, layout.experts);
    let blocks = layout.blocks();
    // To a block format on one card each goes straight from the file, packed as it is read.
    if layout.zeros != Zeros::Halves && matches!(format, Format::Bfp8 | Format::Bfp4 | Format::Bfp2)
    {
        let [gate, up, down] = [(0, 1), (1, 1), (2, 0)].map(|(which, dim)| {
            let inner = Projection {
                bank: bank.clone(),
                layer,
                which,
            };
            let source = Arc::new(LaidOut { layout, inner, dim });
            burn_tt::storage::from_source::<B>(source, format.storage(), device)
        });
        return DenseExperts::new(gate, up, down);
    }
    let [gate, up, down] = bank.dense(layer);
    let store = |v: Vec<f32>, r: usize, c: usize, dim: usize| {
        let t = Tensor::<B, 2>::from_data(TensorData::new(v, [r, c]), device);
        if layout.zeros == Zeros::Halves {
            burn_tt::tp::place_experts(&t, dim, e)
                .unwrap_or_else(|err| panic!("layer {layer}'s experts dealt by expert: {err}"));
        }
        match format {
            Format::F32 => t,
            _ => t.with_storage(format.storage()),
        }
    };
    DenseExperts::new(
        store(layout.lay_out(gate, h, e * ff, 1), h, blocks * ff, 1),
        store(layout.lay_out(up, h, e * ff, 1), h, blocks * ff, 1),
        store(layout.lay_out(down, e * ff, h, 0), blocks * ff, h, 0),
    )
}
