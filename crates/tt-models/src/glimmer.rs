//! The Muse Glimmer text model: a dense decoder whose layers are sliding-window attention but every
//! [`GlimmerConfig::global_every`]th, which attends to every position **without a rotary
//! embedding** (NoPE); attention with grouped keys and values, unit-RMS queries and keys, and a
//! sigmoid **output gate** of its own projection; a SwiGLU MLP; zero-centred norms before and after
//! both; logits scaled, then soft-capped. `meta-models/Muse-Glimmer-1.5-30B`
//! ([`MUSE_GLIMMER_1_5`], 52 layers of width 6656) is the checkpoint the gates load; the code is
//! the architecture's. How it runs on the cards: `glimmer/README.md`.
//!
//! The reference is HuggingFace `transformers`' `modeling_muse_glimmer.py` (5.24.1), and these are
//! its details the configuration does not state:
//!
//! * The embedding is normed without a scale (`rms(table[token])`, eps `rms_norm_eps`), not scaled
//!   by `sqrt(hidden)`.
//! * The four norms of a layer are zero-centred, `rms(x) (1 + weight)` in F32
//!   ([`CenteredNorm`](crate::qwen35::CenteredNorm)): `input_layernorm` and
//!   `pre_feedforward_layernorm` with `rms_norm_eps`, the two that norm the attention's and the
//!   MLP's outputs before the residual add with `post_norm_eps` (1e-8). The final norm is not
//!   centred: its scale is `weight`.
//! * Each query and key head is normed to unit RMS without a scale (eps `rms_norm_eps`), the query
//!   then multiplied by `qk_scale_factor` (3.87); scores are scaled by `head_dim^-0.5` as usual.
//!   The values are not normed.
//! * Sliding layers attend to the `sliding_window` latest positions, their own included, with the
//!   ordinary rotate-half embedding over the whole head (`theta^(-2i / head_dim)`). A layer whose
//!   `layer_rope_theta` is 0 (the global ones) is not rotated at all; a non-zero entry only says
//!   the layer rotates, the frequencies being the global `rope_theta`'s.
//! * The attention's context is multiplied by `sigmoid(gate_proj(x))` (`x` the layer's normed
//!   input, one gate per element of `heads head_dim`) before `o_proj`.
//! * The head is not tied. The logits are `cap tanh(logits output_multiplier / cap)`.
//!
//! Text only: the checkpoint's vision tower, adapter and projection (`model.vision_*`) are left in
//! the last shard, by name ([`Glimmer::pretrained`]). A model may hold only its first `depth`
//! layers (a truncated model, the host gates' cheap check); [`Glimmer::streamed_logits`] runs the
//! rest of the depth reading each layer from the checkpoint in turn, so the whole model is computed
//! on a host that cannot hold it.
//!
//! Attention never copies the keys and values to the query heads (16 query heads share each of the
//! 2 key/value heads): each key/value head's query heads are folded into its rows
//! ([`grouped_attention`]), as Llama's fixed-shape step does.

pub mod checkpoint;
mod config;
pub mod dflash;
mod layer;
pub mod sharded;
pub mod traced;

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor, TensorData};

use crate::gemma4::{Norm, ToF32};
use crate::generate::{eager, EagerDecoder, Generation};
use crate::llama::{project, Precision};
use crate::load::{load_safetensors_shards, weights_files, Layout, LoadError, Loaded};
use crate::qwen35::linear;
use crate::rope::Rope;

pub use config::{GlimmerConfig, MUSE_GLIMMER_1_5, MUSE_GLIMMER_1_5_FILES};
pub use layer::{grouped_attention, Attention, Layer, LayerCache, Mlp, Seen};

/// The keys and values of every position a model has seen, for each layer it holds. A sliding
/// layer keeps every position here too (the host reference's simplicity, not the device's plan: a
/// sliding layer needs only the window's).
pub struct Cache<B: Backend> {
    layers: Vec<LayerCache<B>>,
    len: usize,
    max_len: usize,
}

impl<B: Backend> Cache<B> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// The Muse Glimmer text model, holding its first `layers.len()` layers.
#[derive(Module, Debug)]
pub struct Glimmer<B: Backend> {
    embed_tokens: Embedding<B>,
    layers: Vec<Layer<B>>,
    norm: Norm<B>,
    lm_head: Linear<B>,
    /// The whole architecture's shape, whatever depth is held. Not a parameter.
    config: GlimmerConfig,
}

/// The final hidden states `[1, t, hidden]`, and the streams the draft reads `[t, taps, hidden]`.
pub type Tapped<B> = (Tensor<B, 3>, Tensor<B, 3>);

/// [`Tapped`] with each tap apart, `[1, t, hidden]`.
type Streams<B> = (Tensor<B, 3>, Vec<Tensor<B, 3>>);

impl<B: Backend> Glimmer<B> {
    /// The architecture `config` describes, its first `depth` layers, with its initialiser's
    /// weights.
    pub fn new(config: &GlimmerConfig, depth: usize, device: &B::Device) -> Self {
        config.check();
        assert!(
            depth <= config.layers,
            "{depth} of {} layers",
            config.layers
        );
        Self {
            embed_tokens: EmbeddingConfig::new(config.vocab, config.hidden).init(device),
            layers: (0..depth).map(|_| Layer::new(config, device)).collect(),
            norm: Norm::new(config.hidden, config.eps, device),
            lm_head: linear(config.hidden, config.vocab, device),
            config: *config,
        }
    }

    pub fn config(&self) -> &GlimmerConfig {
        &self.config
    }

    /// The layers held (the whole model when it is `config().layers`).
    pub fn depth(&self) -> usize {
        self.layers.len()
    }

    /// A pretrained checkpoint (`vendor/weights/<weights>/<files>`) whose text shape `config`
    /// gives, its first `depth` layers, computing in `precision`. The language model's tensors live
    /// under `model.language_model.`, the head is `lm_head`; the vision tower, adapter and
    /// projection (`model.vision_*`) and the layers past `depth` are the only tensors the files may
    /// hold besides, and are not read.
    pub fn pretrained(
        config: &GlimmerConfig,
        weights: &str,
        files: &[&str],
        depth: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let mut model = Self::new(config, depth, device);
        let ignore = |name: &str| {
            if name.starts_with("model.vision_") {
                return true;
            }
            name.strip_prefix("layers.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|i| i.parse::<usize>().ok())
                .is_some_and(|i| i >= depth && i < config.layers)
        };
        let loaded = load_safetensors_shards(
            &mut model,
            &weights_files(weights, files),
            &Layout {
                remaps: &[(r"^model\.language_model\.", "")],
                pytorch: true,
                ignore: &ignore,
            },
        )?;
        let model = match precision {
            Precision::Bf16 => model,
            Precision::F32 => model.widened(),
        };
        Ok((model, loaded))
    }

    /// Every parameter widened to F32 but the token table, whose looked-up rows are widened
    /// instead (the same values, without holding the 1.3-billion-entry table twice).
    fn widened(self) -> Self {
        Self {
            layers: self.layers.into_iter().map(|l| l.map(&mut ToF32)).collect(),
            norm: self.norm.map(&mut ToF32),
            lm_head: self.lm_head.map(&mut ToF32),
            ..self
        }
    }

    /// Muse Glimmer 1.5 ([`MUSE_GLIMMER_1_5`], `cargo xtask fetch-weights --model
    /// muse-glimmer-1.5`), its first `depth` layers.
    pub fn muse_glimmer_1_5(
        depth: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        Self::pretrained(
            &MUSE_GLIMMER_1_5,
            "muse-glimmer-1.5",
            &MUSE_GLIMMER_1_5_FILES,
            depth,
            precision,
            device,
        )
    }

    /// Layer `index` of Muse Glimmer 1.5, alone ([`Layer::pretrained`]), for
    /// [`Glimmer::streamed_logits`].
    pub fn muse_glimmer_1_5_layer(
        index: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Result<(Layer<B>, Loaded), LoadError> {
        Layer::pretrained(
            &MUSE_GLIMMER_1_5,
            index,
            "muse-glimmer-1.5",
            &MUSE_GLIMMER_1_5_FILES,
            precision,
            device,
        )
    }

    /// An empty cache for `max_len` positions of one sequence, in `dtype`, for the layers held.
    pub fn cache(&self, max_len: usize, dtype: DType, device: &B::Device) -> Cache<B> {
        Cache {
            layers: (0..self.depth())
                .map(|_| LayerCache::new(&self.config, max_len, dtype, device))
                .collect(),
            len: 0,
            max_len,
        }
    }

    /// The normed embedding `[1, t, hidden]` of `tokens` (`[1, t]`), in `dtype`.
    pub fn embed(&self, tokens: Tensor<B, 2, Int>, dtype: DType) -> Tensor<B, 3> {
        Norm::unscaled(self.config.eps).forward(self.table_rows(tokens, dtype))
    }

    /// The table's own rows `[1, t, hidden]` of `tokens` (`[1, t]`), in `dtype`: [`Glimmer::embed`]
    /// before its norm, which is what the draft's block reads ([`dflash`]).
    pub fn table_rows(&self, tokens: Tensor<B, 2, Int>, dtype: DType) -> Tensor<B, 3> {
        self.embed_tokens.forward(tokens).cast(dtype)
    }

    /// The rotary tables of positions `start..start + t` (every rotated layer shares the base).
    fn rope(&self, start: usize, t: usize, dtype: DType, device: &B::Device) -> Rope<B> {
        let cfg = &self.config;
        if let Some(global) = cfg.global_rope_theta {
            assert_eq!(
                global, cfg.rope_theta,
                "one rotary base for every rotated layer"
            );
        }
        Rope::new(start, t, cfg.head_dim, cfg.rope_theta, dtype, device)
    }

    /// The logits `[n, vocab]` of final hidden states `[n, hidden]` (after the last norm): the
    /// head, scaled, then soft-capped.
    pub fn logits(&self, hidden: Tensor<B, 2>) -> Tensor<B, 2> {
        let cfg = &self.config;
        self.head(hidden)
            .mul_scalar(cfg.output_multiplier)
            .div_scalar(cfg.logit_cap)
            .tanh()
            .mul_scalar(cfg.logit_cap)
    }

    /// The head's product alone, `[n, vocab]`, of hidden states `[n, hidden]`: neither scaled nor
    /// capped.
    pub fn head(&self, hidden: Tensor<B, 2>) -> Tensor<B, 2> {
        let [n, h] = hidden.dims();
        project(hidden.reshape([1, n, h]), &self.lm_head).reshape([n, self.config.vocab])
    }

    /// The final hidden states `[1, t, hidden]` (after the last norm, which follows the last layer
    /// held) of `tokens` (`[1, t]`), whose positions follow `cache`'s, which they are appended to.
    pub fn hidden(
        &self,
        tokens: Tensor<B, 2, Int>,
        cache: &mut Cache<B>,
        dtype: DType,
    ) -> Tensor<B, 3> {
        self.run(tokens, cache, &[], dtype).0
    }

    /// [`Glimmer::hidden`], and the residual stream leaving each of the layers `taps` (ascending),
    /// `[t, taps, hidden]`, not normed: what the draft reads ([`dflash`]).
    pub fn hidden_with_taps(
        &self,
        tokens: Tensor<B, 2, Int>,
        cache: &mut Cache<B>,
        taps: &[usize],
        dtype: DType,
    ) -> Tapped<B> {
        self.check_taps(taps, self.depth());
        let (x, tapped) = self.run(tokens, cache, taps, dtype);
        (x, stack(tapped))
    }

    fn check_taps(&self, taps: &[usize], depth: usize) {
        assert!(
            taps.windows(2).all(|w| w[0] < w[1]) && taps.last().is_some_and(|&l| l < depth),
            "taps {taps:?} of {depth} layers"
        );
    }

    fn run(
        &self,
        tokens: Tensor<B, 2, Int>,
        cache: &mut Cache<B>,
        taps: &[usize],
        dtype: DType,
    ) -> Streams<B> {
        let cfg = &self.config;
        let [n, t] = tokens.dims();
        assert_eq!(n, 1, "one sequence at a time");
        let start = cache.len;
        assert!(start + t <= cache.max_len, "the cache is full");
        let device = tokens.device();
        let rope = self.rope(start, t, dtype, &device);
        let mut x = self.embed(tokens, dtype);
        let mut tapped = Vec::with_capacity(taps.len());
        for (i, (layer, kv)) in self.layers.iter().zip(&mut cache.layers).enumerate() {
            let rope = cfg.rope_theta_of(i).map(|_| &rope);
            x = layer.forward(cfg, i, x, rope, start, kv);
            if taps.contains(&i) {
                tapped.push(x.clone());
            }
        }
        cache.len += t;
        (self.norm.forward(x), tapped)
    }

    /// The logits `[1, vocab]` after the last of `tokens` (`[1, t]`), which are appended to
    /// `cache`.
    pub fn forward(
        &self,
        tokens: Tensor<B, 2, Int>,
        cache: &mut Cache<B>,
        dtype: DType,
    ) -> Tensor<B, 2> {
        let [_, t] = tokens.dims();
        let hidden = self.config.hidden;
        let x = self.hidden(tokens, cache, dtype);
        self.logits(x.slice([0..1, t - 1..t, 0..hidden]).reshape([1, hidden]))
    }

    /// The logits `[t, vocab]` at every position of `tokens` through the first `depth` layers,
    /// none of which `self` need hold: `layer(i)` gives layer `i` (read from the checkpoint,
    /// [`Glimmer::muse_glimmer_1_5_layer`]), which is run over every position and dropped before
    /// the next is read. So the whole model runs on a host that holds one layer of it, the
    /// embedding table and the head. Teacher-forced: position `p`'s logits predict token `p + 1`.
    pub fn streamed_logits(
        &self,
        tokens: &[i32],
        depth: usize,
        dtype: DType,
        device: &B::Device,
        layer: impl FnMut(usize) -> Result<Layer<B>, LoadError>,
    ) -> Result<Tensor<B, 2>, LoadError> {
        let mut one = self.streamed_logits_of(&[tokens], depth, dtype, device, layer)?;
        Ok(one.remove(0))
    }

    /// [`Glimmer::streamed_logits`] of each of `sequences`, each run by itself through a layer
    /// before the next layer is read: every layer is read once.
    pub fn streamed_logits_of(
        &self,
        sequences: &[&[i32]],
        depth: usize,
        dtype: DType,
        device: &B::Device,
        layer: impl FnMut(usize) -> Result<Layer<B>, LoadError>,
    ) -> Result<Vec<Tensor<B, 2>>, LoadError> {
        let rows = sequences.iter().map(|s| s.len()).max().unwrap_or(1);
        let runs = self.stream(sequences, depth, &[], rows, dtype, device, layer)?;
        let logits = |(x, _): (Tensor<B, 3>, _)| {
            let t = x.dims()[1];
            self.logits(x.reshape([t, self.config.hidden]))
        };
        Ok(runs.into_iter().map(logits).collect())
    }

    /// [`Glimmer::hidden_with_taps`] of each of `sequences` through the first `depth` layers, each
    /// read once, as [`Glimmer::streamed_logits_of`] reads them. A layer takes a sequence `rows`
    /// positions at a time over its cache, which bounds the attention scores of a long sequence
    /// (`rows x t` a head, not `t x t`); the head is left to the caller, since the logits of a long
    /// sequence are 0.8 MB a position.
    #[allow(clippy::too_many_arguments)]
    pub fn streamed_with_taps(
        &self,
        sequences: &[&[i32]],
        depth: usize,
        taps: &[usize],
        rows: usize,
        dtype: DType,
        device: &B::Device,
        layer: impl FnMut(usize) -> Result<Layer<B>, LoadError>,
    ) -> Result<Vec<Tapped<B>>, LoadError> {
        self.check_taps(taps, depth);
        let runs = self.stream(sequences, depth, taps, rows, dtype, device, layer)?;
        Ok(runs.into_iter().map(|(x, t)| (x, stack(t))).collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn stream(
        &self,
        sequences: &[&[i32]],
        depth: usize,
        taps: &[usize],
        rows: usize,
        dtype: DType,
        device: &B::Device,
        mut layer: impl FnMut(usize) -> Result<Layer<B>, LoadError>,
    ) -> Result<Vec<Streams<B>>, LoadError> {
        let cfg = &self.config;
        assert!(depth <= cfg.layers, "{depth} of {} layers", cfg.layers);
        assert!(rows >= 1);
        let mut runs: Vec<_> = sequences
            .iter()
            .map(|tokens| {
                let t = tokens.len();
                let ids = Tensor::from_data(TensorData::new(tokens.to_vec(), [1, t]), device);
                let rope = self.rope(0, t, dtype, device);
                (rope, self.embed(ids, dtype), Vec::new())
            })
            .collect();
        for i in 0..depth {
            let one = layer(i)?;
            for (rope, x, tapped) in &mut runs {
                let t = x.dims()[1];
                let mut kv = LayerCache::new(cfg, t, dtype, device);
                if rows < t {
                    kv.threads = std::thread::available_parallelism().map_or(1, usize::from);
                }
                let parts = (0..t)
                    .step_by(rows)
                    .map(|from| {
                        let to = (from + rows).min(t);
                        let rope = cfg.rope_theta_of(i).map(|_| rope.rows(from, to));
                        let part = x.clone().slice([0..1, from..to, 0..cfg.hidden]);
                        one.forward(cfg, i, part, rope.as_ref(), from, &mut kv)
                    })
                    .collect();
                *x = Tensor::cat(parts, 1);
                if taps.contains(&i) {
                    tapped.push(x.clone());
                }
            }
        }
        Ok(runs
            .into_iter()
            .map(|(_, x, tapped)| (self.norm.forward(x), tapped))
            .collect())
    }
}

/// Streams `[1, t, hidden]` as `[t, streams, hidden]`.
fn stack<B: Backend>(streams: Vec<Tensor<B, 3>>) -> Tensor<B, 3> {
    Tensor::cat(streams, 0).swap_dims(0, 1)
}

impl<B: Backend> EagerDecoder<B> for Glimmer<B> {
    fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let dtype = precision.dtype();
        let len = prompt.len() + steps;
        let mut cache = self.cache(len, dtype, device);
        eager(prompt, steps, None, device, |ids| {
            self.forward(ids, &mut cache, dtype)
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
        let mut cache = self.cache(len, dtype, device);
        eager(prompt, 0, Some(continuation), device, |ids| {
            self.forward(ids, &mut cache, dtype)
        })
    }
}

#[cfg(test)]
pub(crate) mod tests;
