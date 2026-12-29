//! The models served, how each is loaded and traced, and the thread that owns the card.

use std::path::PathBuf;

use burn_tt::{LayoutSpec, Topology, TtDevice};
use tt_models::generate::Shapes;
use tt_models::glimmer::dflash::MUSE_GLIMMER_1_5_DFLASH;
use tt_models::quant::{Format, QuantManifest};
use tt_models::qwen4::QWEN4_35B_A3B_MODEL;

use crate::slots::Policy;
use crate::text::Family;

mod glimmer;
mod load;
mod start;

pub use load::{with_decoder, with_slots, Ready};
pub use start::{start, Engine};

use load::Run;

/// A model this server can serve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Smollm2_1_7bInstruct,
    Qwen3_5_4b,
    Inkling2Mini,
    Qwen4_35bA3b,
    MuseGlimmer1_5,
}

/// The layouts a model is served in.
struct Layouts {
    /// How many shards every layer can be in, and how many stages the layers.
    tp: &'static [usize],
    pp: &'static [usize],
    /// What its weights take as they are stored, over all the cards, where that rules a layout out.
    weights: u64,
    /// The first choice, on the first cards.
    default: &'static str,
}

/// A card's GDDR, and what of it a model needs beside its weights at the least: its caches, its traces and
/// [`SPARE`].
const CARD: u64 = 8 * tt_isa::dram::CHANNEL_BYTES;
const WORKING: u64 = 4 << 30;

impl Model {
    pub const ALL: [Model; 5] = [
        Model::Smollm2_1_7bInstruct,
        Model::Qwen3_5_4b,
        Model::Inkling2Mini,
        Model::Qwen4_35bA3b,
        Model::MuseGlimmer1_5,
    ];

    /// The name a request gives in `model`, and the checkpoint's directory under
    /// `vendor/weights/` (`cargo xtask fetch-weights --model <name>`).
    pub fn name(self) -> &'static str {
        match self {
            Model::Smollm2_1_7bInstruct => "smollm2-1.7b-instruct",
            Model::Qwen3_5_4b => "qwen3.5-4b",
            Model::Inkling2Mini => "inkling-2-mini",
            Model::Qwen4_35bA3b => QWEN4_35B_A3B_MODEL,
            Model::MuseGlimmer1_5 => "muse-glimmer-1.5",
        }
    }

    pub fn from_name(name: &str) -> Option<Model> {
        Model::ALL.into_iter().find(|m| m.name() == name)
    }

    /// How its replies mark reasoning.
    pub fn family(self) -> Family {
        match self {
            Model::Smollm2_1_7bInstruct => Family::Plain,
            Model::Qwen3_5_4b => Family::Think,
            Model::Inkling2Mini => Family::Channels,
            Model::Qwen4_35bA3b => Family::ThinkLiteral,
            Model::MuseGlimmer1_5 => Family::Recipients,
        }
    }

    fn layouts(self) -> Layouts {
        match self {
            // Two shards are the tensor-parallel engine's, which joins two cards.
            Model::Smollm2_1_7bInstruct | Model::Qwen3_5_4b | Model::Inkling2Mini => Layouts {
                tp: &[1, 2],
                pp: &[1],
                weights: 0,
                default: "0",
            },
            Model::Qwen4_35bA3b => Layouts {
                tp: &[1],
                pp: &[1, 2, 3, 4],
                weights: 37_000_000_000,
                default: "pipeline:0,1",
            },
            // Two key/value heads: two shards at the most.
            Model::MuseGlimmer1_5 => Layouts {
                tp: &[1, 2],
                pp: &[1],
                weights: 30_900_000_000,
                default: "tp:0,1",
            },
        }
    }

    /// The layout when `--layout` is not given.
    pub fn default_layout(self) -> LayoutSpec {
        LayoutSpec::parse(self.layouts().default).expect("a layout")
    }

    /// Refuse a layout the model is not served in, before a card opens.
    fn check_layout(self, layout: &LayoutSpec) -> Result<(), String> {
        layout.check().map_err(|e| e.to_string())?;
        let (name, of) = (self.name(), self.layouts());
        let try_this = format!("its default is --layout {}", of.default);
        if layout.replicas != 1 {
            return Err(format!(
                "{} replicas: a server runs one; start one for each on its own cards",
                layout.replicas
            ));
        }
        if !of.tp.contains(&layout.tp) || !of.pp.contains(&layout.pp) {
            return Err(format!(
                "{name} in {} stages of {} shards: it is served in {:?} stages of {:?} shards; {try_this}",
                layout.pp, layout.tp, of.pp, of.tp
            ));
        }
        let a_card = of.weights / layout.cards.len() as u64;
        if a_card + WORKING > CARD {
            let gb = |bytes: u64| bytes as f64 / 1e9;
            return Err(format!(
                "{name} on {} card(s): {:.1} GB of weights a card, and at the least {:.1} GB for its cache and \
                 its traces, do not fit a card's {:.1} GB; {try_this}",
                layout.cards.len(),
                gb(a_card),
                gb(WORKING),
                gb(CARD)
            ));
        }
        Ok(())
    }

    /// What runs it in `layout`, which it is served in.
    fn run(self, layout: &LayoutSpec) -> Run {
        let of_stage = |s| layout.stage_cards(s).into_iter().map(TtDevice::new);
        let devices = || (0..layout.pp).flat_map(of_stage).collect();
        match (self, &layout.cards[..]) {
            (Model::Qwen4_35bA3b, _) => Run::Stages(devices()),
            (Model::MuseGlimmer1_5, _) => Run::Shards(devices()),
            (_, &[a, b]) => Run::Device(Topology::TensorParallel { cards: [a, b] }),
            (_, cards) => Run::Device(Topology::single(cards[0])),
        }
    }

    /// The cache's positions when `--max-len` is not given.
    pub fn default_max_len(self) -> usize {
        match self {
            Model::Smollm2_1_7bInstruct | Model::Qwen3_5_4b => 4096,
            // Measured on two cards with BFP8 experts
            // (`silicon_tp_inkling::probe_context_capacity_on_two_cards`):
            // 4,096 positions are refused by an eager warm-up's repack; 2,048 build, with
            // `default_chunks`.
            Model::Inkling2Mini => 2048,
            // The whole model's measured cache (docs/learnings/performance-scoreboard.md).
            Model::Qwen4_35bA3b => 9216,
            Model::MuseGlimmer1_5 => 262_144,
        }
    }

    /// The sizes of a pass whose tokens are guessed and checked together ([`EngineConfig::guess`]), the
    /// one to use first; none where the model has nothing to guess with.
    pub fn blocks(self) -> &'static [usize] {
        match self {
            Model::Qwen4_35bA3b => &[tt_models::qwen4::mtp::GUESSES + 1],
            Model::MuseGlimmer1_5 => &[8, 4, MUSE_GLIMMER_1_5_DFLASH.block],
            _ => &[],
        }
    }

    /// The positions the model was trained for (its pinned `config.json`'s
    /// `max_position_embeddings`; Inkling's `model_max_length`): no cache is longer. What the
    /// cards hold is less, and found by building (crates/tt-serve/README.md).
    pub fn trained_len(self) -> usize {
        match self {
            Model::Smollm2_1_7bInstruct => 8_192,
            Model::Qwen3_5_4b => 262_144,
            Model::Inkling2Mini | Model::Qwen4_35bA3b | Model::MuseGlimmer1_5 => 1_048_576,
        }
    }

    /// The prompt chunk sizes in `layout`, for a cache of `max_len`, when `--chunks` is not given:
    /// `None` for `Shapes::for_cache`'s.
    pub fn default_chunks(self, layout: &LayoutSpec, max_len: usize) -> Option<Vec<usize>> {
        let two_cards = layout.tp == 2;
        match self {
            // On two cards a row-parallel weight (`o`, `down`) is read by at most 32 rows of `A`
            // (`TT_ROW_PARALLEL=halves`, its one-card oracle, refuses more by name); the
            // tensor-parallel gates and benches use 32.
            Model::Smollm2_1_7bInstruct | Model::Qwen3_5_4b if two_cards => Some(vec![32]),
            Model::Smollm2_1_7bInstruct | Model::Qwen3_5_4b => None,
            // Measured as `default_max_len`: chunks of 16, 32 and 64 make a trace whose cross-card
            // exchanges outgrow one loaded list; 8 builds (the gates' size).
            Model::Inkling2Mini => Some(vec![8]),
            // Measured to 24,576 positions: a chat's short prompt in a
            // chunk near its size, a long one in the largest.
            Model::Qwen4_35bA3b if max_len <= QWEN4_SMALL_CHUNKS_LEN => Some(vec![64, 256, 1024]),
            // At 131,072 the traces of 1,024 fit alone, and beside those of 64 or 256 do not.
            // Between the two lengths nothing was measured, so what fits the longer is used.
            Model::Qwen4_35bA3b => Some(vec![1024]),
            // 960 rows fill a card's 120 units evenly in a chunk's attention
            // (`tt_models::glimmer`); a chat's short prompt goes in the small one.
            Model::MuseGlimmer1_5 => Some(vec![128, 960]),
        }
    }

    /// The requests served at once when `--slots` is not given.
    pub fn default_slots(self) -> usize {
        match self {
            Model::MuseGlimmer1_5 => 4,
            _ => 1,
        }
    }

    /// The checkpoint's directory: `vendor/weights/<name>/`.
    pub fn dir(self) -> PathBuf {
        let file = tt_models::load::weights_path(self.name());
        file.parent().map_or(file.clone(), |d| d.to_path_buf())
    }
}

/// The longest cache at which Qwen4's small prompt chunks were measured to fit beside its largest
/// (crates/tt-serve/README.md).
const QWEN4_SMALL_CHUNKS_LEN: usize = 24_576;

/// How the engine is built.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub model: Model,
    pub layout: LayoutSpec,
    pub max_len: usize,
    /// Prompt chunk sizes; `Shapes::for_cache`'s for the cache's length where `None`.
    pub chunks: Option<Vec<usize>>,
    /// Inkling's experts' format.
    pub experts: Format,
    /// What `tt-quant export` wrote for Muse Glimmer: its matrices in fewer bits, each in the format its
    /// manifest names. `None` for BFP8 throughout.
    pub quantized: Option<PathBuf>,
    /// Requests decoded at once, each with a cache of `max_len` positions.
    pub slots: usize,
    /// How prompts and replies share the cards where there are several slots.
    pub policy: Policy,
    /// Bytes of each card's GDDR to keep earlier conversations in; `None` for what is free once the
    /// model is ready, less [`SPARE`]. Not where two cards compute as one.
    pub keep: Option<u64>,
    /// Bytes of the host's memory to keep them in as well, taken as they come; `None` for a quarter of what
    /// is available once the model is ready.
    pub keep_host: Option<u64>,
    /// The tokens of a request that a decode pass takes, its last one and guesses at those after it, which
    /// the model checks: one of [`Model::blocks`], or `None` for a token a pass. The replies are as much
    /// the model's, in fewer passes, for the memory of what guesses.
    pub guess: Option<usize>,
}

/// GDDR left on each card beside the conversations kept: for the sampled choices captured at their
/// first use, and what an eager op holds.
const SPARE: u64 = 2 << 30;

impl EngineConfig {
    /// The manifest of the weights in fewer bits it is served with, if any; an error where they are not
    /// this model's.
    pub fn quantized(&self) -> Result<Option<QuantManifest>, String> {
        let Some(dir) = &self.quantized else {
            return Ok(None);
        };
        let name = self.model.name();
        if self.model != Model::MuseGlimmer1_5 {
            return Err(format!(
                "quantized weights: {} is served with them, not {name}",
                Model::MuseGlimmer1_5.name()
            ));
        }
        let manifest = QuantManifest::read(dir).map_err(|e| format!("quantized weights: {e}"))?;
        if manifest.base_model != name {
            return Err(format!(
                "quantized weights: {} has {}'s, not {name}'s",
                dir.display(),
                manifest.base_model
            ));
        }
        Ok(Some(manifest))
    }

    fn shapes(&self) -> Shapes {
        let shapes = match &self.chunks {
            Some(c) => Shapes::new(self.max_len, c),
            None => Shapes::for_cache(self.max_len),
        };
        match self.model {
            // As the 1.7B's benches trace it.
            Model::Smollm2_1_7bInstruct => shapes,
            // As the Qwen3.5 and Inkling benches and gates trace them: every chunk attending to
            // the whole cache.
            Model::Qwen3_5_4b | Model::Inkling2Mini => shapes.with_prefixes(&[]),
            // As its pipeline's bench traces it: every step attending to the whole cache too.
            Model::Qwen4_35bA3b => shapes.with_prefixes(&[]).with_steps(&[]),
            Model::MuseGlimmer1_5 => unreachable!("a `Plan` of its own"),
        }
    }

    /// Whether [`with_slots`] serves it, and not [`with_decoder`].
    fn by_slots(&self) -> bool {
        self.slots > 1 || self.model == Model::MuseGlimmer1_5
    }

    /// `max_len` rounded to what the chunks can fill: up to a multiple of the largest, where they are
    /// given ([`Shapes::for_cache`] chooses its own to divide the cache), or down to one where up
    /// passes what the model was trained on.
    pub fn with_whole_chunks(mut self) -> Self {
        if let Some(&largest) = self.chunks.iter().flatten().max().filter(|&&c| c > 0) {
            let trained = self.model.trained_len();
            let up = self.max_len.next_multiple_of(largest);
            self.max_len = match self.max_len <= trained && up > trained && largest <= trained {
                true => trained / largest * largest,
                false => up,
            };
        }
        self
    }

    /// The configurations that cannot work, refused by name before anything is loaded.
    pub fn check(&self) -> Result<(), String> {
        let trained = self.model.trained_len();
        if self.max_len == 0 || self.max_len > trained {
            return Err(format!(
                "a context of {} tokens: {} takes 1 to {trained}",
                self.max_len,
                self.model.name()
            ));
        }
        let several = matches!(self.model, Model::MuseGlimmer1_5 | Model::Qwen4_35bA3b);
        if self.slots == 0 || (self.slots > 1 && !several) {
            return Err(format!(
                "{} slots: {} serves {}",
                self.slots,
                self.model.name(),
                match several {
                    true => "one or more",
                    false => "one request at a time",
                }
            ));
        }
        self.model.check_layout(&self.layout)?;
        if let Some(rows) = self.guess {
            let (name, blocks) = (self.model.name(), self.model.blocks());
            if blocks.is_empty() {
                return Err(format!("guessed tokens: {name} is served without them"));
            }
            if !blocks.contains(&rows) {
                return Err(format!("{name} in passes of {rows} tokens: of {blocks:?}"));
            }
        }
        self.quantized()?;
        if self.model == Model::Inkling2Mini
            && self.layout.cards.len() == 1
            && self.experts == Format::Bfp8
        {
            return Err(
                "inkling-2-mini with BFP8 experts does not fit one card beside its traces: \
                 serve it on two cards (--layout tp:0,1), or with --experts bfp4"
                    .into(),
            );
        }
        if !matches!(self.experts, Format::Bfp8 | Format::Bfp4) {
            return Err(format!("experts in {:?}: bfp8 or bfp4", self.experts));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
