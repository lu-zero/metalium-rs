//! Qwen4's multi-token-prediction layer (`mtp.*` in the checkpoint; `README.md` here): a
//! guess at the token after the next one, from what the model computed for the last.
//!
//! At position `p` it takes the model's four streams there (as they leave its last layer, before the
//! mixer) and the token at `p + 1`, both normed and projected, and runs **one more layer of the
//! model's own kind** over their sum: attention over its own keys of every earlier position (QSA's
//! selection past the dense range as in the model), the routed experts, and a mixer of its own. The
//! model's head then gives the token at `p + 2`. For the token after that, the layer runs again at
//! `p + 1` on its own streams and guess, whose keys the model's own streams later replace.
//!
//! So the layer is a [`Qwen4`] of one layer ([`Mtp::layer`]), whose passes are the model's
//! ([`Enter::Streams`]), and this file is the sum before it. Wiring: vLLM's
//! `models/qwen4_exp/nvidia/mtp.py`, held to `transformers`' decoder layer by
//! `reference/qwen4_mtp_reference.py`.

use std::path::PathBuf;
use std::sync::Arc;

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};

use super::experts::ExpertBank;
use super::hyper::GroupedNorm;
use super::model::{dense_layer, experts_format, storage_plan, Qwen4, VectorsToF32};
use super::Qwen4Config;
use crate::llama::{project, Precision};
use crate::load::{load_mapped_shards, weights_files, LoadError, Loaded};
use crate::moe::ExpertLayout;
use crate::quant::Format;
use crate::qwen35::ToF32;

/// The multi-token-prediction layer, with the model's token table and head.
#[derive(Module, Debug)]
pub struct Mtp<B: Backend> {
    pub(crate) pre_fc_norm_embedding: GroupedNorm<B>,
    pub(crate) pre_fc_norm_hidden: GroupedNorm<B>,
    pub(crate) fc_embedding: Linear<B>,
    pub(crate) fc_hidden: Linear<B>,
    /// The model's token table, which a pipeline's last stage does not hold otherwise.
    pub(crate) embed_tokens: Embedding<B>,
    /// The layer, its mixer, and the model's head.
    pub(crate) layer: Qwen4<B>,
}

/// The tokens guessed a round. Measured over real chats: two give 2.26 tokens
/// a round greedily and 2.12 sampled; a third guess, made from two guesses, costs more than it adds.
pub const GUESSES: usize = 2;

/// The rows from which a stream is a column slice, not a row of a reshape (`hyper::SLICED_ROWS`).
const SLICED_ROWS: usize = 32;

/// The configuration under which the layer is a [`Qwen4`]'s last and only one: a model that ends
/// with its first attention layer, of which only that layer is made.
pub(crate) fn layer_config(cfg: &Qwen4Config) -> (Qwen4Config, std::ops::Range<usize>) {
    let at = (0..)
        .find(|&i| cfg.mixer.is_full(i))
        .expect("an attention layer");
    assert_ne!(at, cfg.ple_layer, "the n-gram layer is a DeltaNet's");
    let mut one = *cfg;
    one.mixer.layers = at + 1;
    (one, at..at + 1)
}

impl<B: Backend> Mtp<B> {
    /// The layer's passes: its own cache, streams in ([`Self::fused`]), logits and streams out.
    pub fn layer(&self) -> &Qwen4<B> {
        &self.layer
    }

    /// The rows of the token table for `tokens` (`[1, t]`), `[t, hidden]` in F32.
    pub fn embedded(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let [_, t] = tokens.dims();
        let rows = self.embed_tokens.forward(tokens).cast(DType::F32);
        let hidden = rows.dims()[2];
        rows.reshape([t, hidden])
    }

    /// What the layer takes for each row of `streams` (`[t, streams * hidden]`, the model's or its
    /// own) and the token after it, `next` (`[1, t]`): `[t, streams * hidden]`.
    pub fn fused(&self, streams: Tensor<B, 2>, next: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let [t, width] = streams.dims();
        let hidden = self.fc_embedding.weight.dims()[0];
        let s = width / hidden;
        let token = self.embed_tokens.forward(next).cast(DType::F32);
        let token = project(
            self.pre_fc_norm_embedding.forward(token),
            &self.fc_embedding,
        );
        let x = self
            .pre_fc_norm_hidden
            .forward(streams.reshape([1, t, width]));
        let x = if t < SLICED_ROWS {
            project(x.reshape([1, t * s, hidden]), &self.fc_hidden).reshape([1, t, width])
        } else {
            let part = |i: usize| project(x.clone().narrow(2, i * hidden, hidden), &self.fc_hidden);
            Tensor::cat((0..s).map(part).collect(), 2)
        };
        (x + token.repeat_dim(2, s)).reshape([t, width])
    }
}

/// The checkpoint's names for the module's parameters.
fn name(path: &str) -> String {
    let layer = path.strip_prefix("layer.").unwrap_or(path);
    match layer {
        _ if layer.starts_with("lm_head.") => layer.to_string(),
        _ if layer.starts_with("embed_tokens.") => format!("model.language_model.{layer}"),
        // The indexer is the layer's on the module, its attention's in the file.
        _ => format!(
            "mtp.{}",
            layer.replacen(".indexer.", ".self_attn.indexer.", 1)
        ),
    }
}

impl<B: Backend> Mtp<B> {
    /// A layer with random weights, its experts dense, for gates at toy shapes
    /// ([`Qwen4::random`]).
    pub fn random(cfg: &Qwen4Config, device: &B::Device) -> Self {
        Self::new(cfg, (true, true), device)
    }

    fn new(cfg: &Qwen4Config, (head, experts): (bool, bool), device: &B::Device) -> Self {
        let m = &cfg.mixer;
        let (one, at) = layer_config(cfg);
        let mut layer = Qwen4::skeleton(&one, at, experts, device);
        if !head {
            layer.lm_head = None;
        }
        let square = || {
            LinearConfig::new(m.hidden, m.hidden)
                .with_bias(false)
                .init(device)
        };
        let streams = cfg.streams();
        Self {
            pre_fc_norm_embedding: GroupedNorm::new(m.hidden, m.hidden, m.eps, device),
            pre_fc_norm_hidden: GroupedNorm::new(streams, streams, m.eps, device),
            fc_embedding: square(),
            fc_hidden: square(),
            embed_tokens: EmbeddingConfig::new(m.vocab, m.hidden).init(device),
            layer,
        }
    }

    /// The layer of the checkpoint in `paths` but its experts, with the token table, and the head
    /// where `head`: matrices in the file's BF16 unless `matrices_f32`, everything else F32.
    fn load(
        cfg: &Qwen4Config,
        paths: &[PathBuf],
        (head, matrices_f32): (bool, bool),
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let ignore = |name: &str| {
            let mine = name.starts_with("mtp.")
                || name == "model.language_model.embed_tokens.weight"
                || head && name.starts_with("lm_head.");
            !mine || name.contains(".mlp.experts.")
        };
        let (mtp, loaded) =
            load_mapped_shards(Self::new(cfg, (head, false), device), paths, &name, &ignore)?;
        let mut mtp = match matrices_f32 {
            true => mtp.map(&mut ToF32),
            false => mtp.map(&mut VectorsToF32),
        };
        for layer in &mut mtp.layer.layers {
            layer.self_attn.as_mut().expect("attention").prepare();
            layer.indexer.as_mut().expect("an indexer").prepare();
        }
        Ok((mtp, loaded))
    }

    fn bank(cfg: &Qwen4Config, paths: &[PathBuf]) -> Result<ExpertBank, LoadError> {
        let (one, at) = layer_config(cfg);
        ExpertBank::open_layers(paths, &one, at, &|_| "mtp.layers.0.".into())
    }

    /// The pretrained layer of the checkpoint in `files` of `vendor/weights/<weights>/`, computing in
    /// `precision`, its experts read as they are routed: the host's.
    pub fn pretrained(
        cfg: &Qwen4Config,
        weights: &str,
        files: &[&str],
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let paths = weights_files(weights, files);
        let f32 = matches!(precision, Precision::F32);
        let (mut mtp, loaded) = Self::load(cfg, &paths, (true, f32), device)?;
        mtp.layer.bank = Some(Arc::new(Self::bank(cfg, &paths)?));
        Ok((mtp, loaded))
    }
}

impl<B: burn_tt::storage::StorageBackend> Mtp<B> {
    /// Have the `stages` of a pipeline of `cfg` run rounds of [`GUESSES`] guesses and the token
    /// before them: this layer loaded beside the last one, on its card.
    pub fn guess_for(
        stages: &mut [Qwen4<B>],
        cfg: &Qwen4Config,
        weights: &str,
        files: &[&str],
        device: &B::Device,
    ) -> Result<Loaded, LoadError> {
        let last = stages.last_mut().expect("a stage");
        let (mtp, loaded) = Self::for_inference(cfg, weights, files, last, device)?;
        // Nothing to add to where a stage's own files are not known.
        if !last.files.is_empty() {
            match burn_tt::snapshot::files(&weights_files(weights, files)) {
                Ok(own) => last.files += &own,
                Err(_) => last.files.clear(),
            }
        }
        stages.iter_mut().for_each(|s| s.set_held_rows(GUESSES + 1));
        let last = stages.last_mut().expect("a stage");
        last.set_guesser(mtp);
        Ok(loaded)
    }

    /// The pretrained layer for the card, beside `model`, the stage with the model's last layers:
    /// stored as `model`'s are, with `model`'s own head.
    pub fn for_inference(
        cfg: &Qwen4Config,
        weights: &str,
        files: &[&str],
        model: &Qwen4<B>,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let numerics = model.numerics.expect("a model stored for inference");
        let head = model.lm_head.clone();
        assert!(head.is_some(), "the stage with the model's last layers");
        let paths = weights_files(weights, files);
        let layout = ExpertLayout {
            experts: cfg.experts,
            ff: cfg.expert_ff,
            zeros: model.zeros,
        };
        let format = experts_format(numerics).unwrap_or(Format::F32);
        let (_, at) = layer_config(cfg);
        let bank = Arc::new(Self::bank(cfg, &paths)?);
        let dense = dense_layer(&bank, at.start, layout, cfg.mixer.hidden, format, device);
        drop(bank);
        let (mtp, loaded) = Self::load(cfg, &paths, (false, false), device)?;
        let mut mtp = crate::quant::apply(mtp, &storage_plan(numerics), &crate::quant::Native);
        mtp.layer.layers[0].mlp.dense = vec![dense];
        mtp.layer.lm_head = head;
        mtp.layer.zeros = model.zeros;
        mtp.layer.numerics = Some(numerics);
        mtp.layer.delta_blocks = model.delta_blocks;
        Ok((mtp, loaded))
    }
}
