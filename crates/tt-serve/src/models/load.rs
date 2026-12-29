//! A model loaded onto its cards and traced: what runs it over them, and what it reports once it is ready.

use std::time::Instant;

use burn_tt::mesh_group::{self, GroupConfig};
use burn_tt::{Numerics, TileChoice, Topology, TtConfig, TtDevice, Zeros};
use tt_models::generate::{FixedShapeDecoder, GenerateError, TracedGenerator};
use tt_models::glimmer::checkpoint::Checkpoint;
use tt_models::glimmer::dflash::MUSE_GLIMMER_1_5_DFLASH;
use tt_models::glimmer::sharded::ShardedGlimmer;
use tt_models::glimmer::traced::{card_storage, Plan, Traced};
use tt_models::glimmer::MUSE_GLIMMER_1_5;
use tt_models::inkling::{Inkling, InklingConfig, INKLING_2_MINI};
use tt_models::llama::{Llama, Precision, SMOLLM2_1_7B_INSTRUCT};
use tt_models::parallel::{partition_layers, RingLink};
use tt_models::pipeline::TracedPipeline;
use tt_models::qwen35::{Qwen35, QWEN3_5_4B};
use tt_models::qwen4::model::Qwen4;
use tt_models::qwen4::mtp::Mtp;
use tt_models::qwen4::{QWEN4_35B_A3B, QWEN4_35B_A3B_FILES, QWEN4_35B_A3B_MODEL};

use super::glimmer::Glimmer;
use super::{EngineConfig, Model, SPARE};
use crate::engine::{Decoder, Overlapped};
use crate::slots::SlotDecoder;

/// What runs a model over the cards of a layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Run {
    /// One Burn device: a card, or two computing every layer together (`burn_tt::tp`).
    Device(Topology),
    /// The layers in as many stages as there are cards ([`TracedPipeline`]).
    Stages(Vec<TtDevice>),
    /// Every layer in a shard a card, as the model writes it ([`ShardedGlimmer`]).
    Shards(Vec<TtDevice>),
}

/// What a built engine reports.
#[derive(Clone, Debug)]
pub struct Ready {
    pub max_len: usize,
    pub load_secs: f64,
    pub build_secs: f64,
    /// Positions there is room for of earlier conversations, beside the caches: on the cards, and in the
    /// host's memory.
    pub kept: usize,
    pub kept_host: usize,
    /// [`SlotDecoder::choose_again`] is served.
    pub chooses_again: bool,
}

/// Have `keep` keep earlier conversations in the bytes `config` says of each of `devices`: the
/// positions there is room for.
fn keep_sequences(
    keep: impl FnOnce(u64) -> Result<usize, GenerateError>,
    config: &EngineConfig,
    devices: &[TtDevice],
) -> Result<usize, String> {
    let failed = |e: String| format!("making room for earlier conversations: {e}");
    let bytes = match config.keep {
        Some(bytes) => bytes,
        None => {
            let mut free = u64::MAX;
            for &d in devices {
                // Tiles go round the eight channels, so the fullest one says what fits.
                let (fullest, _) =
                    burn_tt::gddr_free_bytes(d).map_err(|e| failed(e.to_string()))?;
                free = free.min(8 * fullest);
            }
            free.saturating_sub(SPARE)
        }
    };
    keep(bytes).map_err(|e| failed(e.to_string()))
}

/// [`keep_sequences`] in the host's memory. A card without its DMA goes on without: said in the log.
fn keep_on_host(
    keep: impl FnOnce(u64) -> Result<usize, GenerateError>,
    config: &EngineConfig,
) -> usize {
    let quarter = || burn_tt::available_memory().unwrap_or(0) / 4;
    keep(config.keep_host.unwrap_or_else(quarter)).unwrap_or_else(|e| {
        tracing::warn!("no earlier conversations are kept in the host's memory: {e}");
        0
    })
}

/// Why the traces of `config` were not built, and what needs less memory where that ran out.
fn unbuilt(config: &EngineConfig, why: &str) -> String {
    let (slots, len) = (config.slots, config.max_len);
    let less = match (why.contains("contiguous bytes left on channel"), slots) {
        (false, _) => String::new(),
        (true, 1) => format!("a context of {len} positions does not fit the cards: give a shorter --context\n"),
        (true, _) => format!(
            "{slots} slots of {len} positions each do not fit the cards: give fewer --slots or a shorter --context\n"
        ),
    };
    format!("{less}building the traces: {why}")
}

/// Build `model`'s traced generator and run `f` on it.
fn traced<M: FixedShapeDecoder<burn_tt::Tt>, R>(
    model: &M,
    config: &EngineConfig,
    device: &TtDevice,
    load_secs: f64,
    f: impl FnOnce(&dyn Decoder, Ready) -> R,
) -> Result<R, String> {
    let t0 = Instant::now();
    let g = TracedGenerator::<_, burn_tt::Tt>::new(model, &config.shapes(), device)
        .map_err(|e| unbuilt(config, &e.to_string()))?;
    let build_secs = t0.elapsed().as_secs_f64();
    let (kept, kept_host) = match config.layout.tp {
        2.. => (0, 0),
        _ => (
            keep_sequences(|bytes| g.keep_sequences(bytes), config, &[*device])?,
            keep_on_host(|bytes| g.keep_on_host(bytes), config),
        ),
    };
    let ready = Ready {
        max_len: g.max_len(),
        load_secs,
        build_secs,
        kept,
        kept_host,
        chooses_again: true,
    };
    Ok(f(&g, ready))
}

/// Qwen4-35B-A3B as a layer pipeline, as many of its layers on each of `devices`, loaded as its bench loads it
/// (`silicon_bench_models::qwen4_pipeline_generation_on_cards`), and `f` on its traced pipeline.
fn qwen4_pipeline<R>(
    config: &EngineConfig,
    devices: &[TtDevice],
    f: impl FnOnce(&TracedPipeline<'_, Qwen4<burn_tt::Tt>, burn_tt::Tt>, Ready) -> R,
) -> Result<R, String> {
    let _attached = mesh_group::attach_kmd(devices, TileChoice::All, GroupConfig::default())
        .map_err(|e| format!("attaching {devices:?} as a pipeline: {e}"))?;
    let t0 = Instant::now();
    let layers = vec![1.0; QWEN4_35B_A3B.mixer.layers];
    let spans = partition_layers(&layers, [0.0; 2], devices.len());
    let load = |s: usize, d: TtDevice| {
        let span = spans[s].clone();
        burn_tt::set_capture_reuse(d, true).map_err(|e| e.to_string())?;
        Qwen4::<burn_tt::Tt>::stage_for_inference(
            &QWEN4_35B_A3B,
            span.clone(),
            QWEN4_35B_A3B_MODEL,
            &QWEN4_35B_A3B_FILES,
            Numerics::Performance,
            Zeros::Last,
            &d,
        )
        .map(|(stage, _)| stage)
        .map_err(|e| format!("loading {}'s layers {span:?}: {e}", config.model.name()))
    };
    let mut stages = tt_models::pipeline::load_stages(devices, load)?;
    let last = devices.last().expect("a stage");
    if config.guess.is_some() {
        let (weights, files) = (QWEN4_35B_A3B_MODEL, &QWEN4_35B_A3B_FILES);
        Mtp::guess_for(&mut stages, &QWEN4_35B_A3B, weights, files, last)
            .map_err(|e| format!("loading {}'s guessing layer: {e}", config.model.name()))?;
    }
    let load_secs = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let (stages, shapes) = (stages.iter().collect::<Vec<_>>(), config.shapes());
    let g = TracedPipeline::<_, burn_tt::Tt>::with_slots(&stages, &shapes, devices, config.slots)
        .map_err(|e| unbuilt(config, &e.to_string()))?;
    let build_secs = t0.elapsed().as_secs_f64();
    let kept = keep_sequences(|bytes| g.keep_sequences(bytes), config, devices)?;
    let kept_host = keep_on_host(|bytes| g.keep_on_host(bytes), config);
    let ready = Ready {
        max_len: g.max_len(),
        load_secs,
        build_secs,
        kept,
        kept_host,
        chooses_again: true,
    };
    Ok(f(&g, ready))
}

/// On this thread: attach `config`'s cards, load its model as the server does, build its traced
/// generator, and run `f` on it (the server's engine loop, or a gate). The cards are detached
/// when `f` returns.
pub fn with_decoder<R>(
    config: &EngineConfig,
    f: impl FnOnce(&dyn Decoder, Ready) -> R,
) -> Result<R, String> {
    config.check()?;
    if config.by_slots() {
        return Err(format!(
            "{} in {} slots is served by `with_slots`",
            config.model.name(),
            config.slots
        ));
    }
    let topology = match config.model.run(&config.layout) {
        Run::Device(topology) => topology,
        Run::Stages(on) => return qwen4_pipeline(config, &on, |g, ready| f(g, ready)),
        Run::Shards(_) => unreachable!("served by slots"),
    };
    let d = TtDevice::new(0);
    let _attached = burn_tt::attach_with(d, TtConfig::default().topology(topology.clone()))
        .map_err(|e| format!("attaching {topology:?}: {e}"))?;
    let t0 = Instant::now();
    let loaded = |e: tt_models::load::LoadError| format!("loading {}: {e}", config.model.name());
    match config.model {
        Model::Smollm2_1_7bInstruct => {
            let (m, _) = Llama::<burn_tt::Tt>::smollm2_1_7b_instruct(
                SMOLLM2_1_7B_INSTRUCT.layers,
                Precision::F32,
                &d,
            )
            .map_err(loaded)?;
            let m = m.for_inference(Numerics::Performance, Default::default());
            traced(&m, config, &d, t0.elapsed().as_secs_f64(), f)
        }
        Model::Qwen3_5_4b => {
            let (m, _) = Qwen35::<burn_tt::Tt>::qwen3_5_4b(QWEN3_5_4B.layers, Precision::F32, &d)
                .map_err(loaded)?;
            let m = m.for_inference(Numerics::Performance, Default::default());
            traced(&m, config, &d, t0.elapsed().as_secs_f64(), f)
        }
        Model::Inkling2Mini => {
            // Its experts in two halves, the layout two cards deal by expert and one card runs as
            // their oracle (`silicon_tp_inkling`).
            let cfg = InklingConfig {
                expert_halves: true,
                ..INKLING_2_MINI
            };
            let (m, _) = Inkling::<burn_tt::Tt>::pretrained_for_inference(
                &cfg,
                Numerics::Performance,
                config.experts,
                &d,
            )
            .map_err(loaded)?;
            let m = m
                .place_experts()
                .map_err(|e| format!("placing the experts: {e}"))?;
            burn_tt::set_capture_reuse(d, true).map_err(|e| e.to_string())?;
            traced(&m, config, &d, t0.elapsed().as_secs_f64(), f)
        }
        Model::Qwen4_35bA3b => unreachable!("EngineConfig::check: a pipeline"),
        Model::MuseGlimmer1_5 => unreachable!("refused above: `with_slots` serves it"),
    }
}

/// [`with_decoder`] for a model that serves several requests at once: `f` on its slots.
pub fn with_slots<R>(
    config: &EngineConfig,
    f: impl FnOnce(&dyn SlotDecoder, Ready) -> R,
) -> Result<R, String> {
    config.check()?;
    let devices = match config.model.run(&config.layout) {
        Run::Stages(on) if config.by_slots() => {
            return qwen4_pipeline(config, &on, |g, ready| f(&Overlapped(g), ready));
        }
        Run::Shards(on) => on,
        _ => {
            return Err(format!(
                "{} is served by `with_decoder`",
                config.model.name()
            ))
        }
    };
    let _attached = mesh_group::attach_kmd(
        &devices,
        TileChoice::All,
        GroupConfig {
            fidelity: tt_models::glimmer::traced::FIDELITY,
            ..GroupConfig::default()
        },
    )
    .map_err(|e| format!("attaching {devices:?} as shards: {e}"))?;
    for &d in &devices {
        burn_tt::set_capture_reuse(d, true).map_err(|e| e.to_string())?;
    }
    let t0 = Instant::now();
    let weights = match &config.quantized {
        Some(dir) => Checkpoint::muse_glimmer_1_5_quantized(dir, MUSE_GLIMMER_1_5.layers),
        None => Checkpoint::muse_glimmer_1_5(MUSE_GLIMMER_1_5.layers),
    };
    let weights = weights.map_err(|e| format!("loading {}: {e}", config.model.name()))?;
    let model = ShardedGlimmer::<burn_tt::Tt>::new(
        &MUSE_GLIMMER_1_5,
        MUSE_GLIMMER_1_5.layers,
        &weights,
        &card_storage(),
        &devices,
        std::sync::Arc::new(RingLink),
    );
    let model = match config.guess {
        None => model,
        Some(_) => {
            let weights = Checkpoint::muse_glimmer_1_5_draft().map_err(|e| {
                format!(
                    "loading what guesses {}'s tokens (or serve it with --guess off): {e}",
                    config.model.name()
                )
            })?;
            model.with_draft(&MUSE_GLIMMER_1_5_DFLASH, &weights, &card_storage())
        }
    };
    let load_secs = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let chunks = config.chunks.as_deref().unwrap_or(&[960]);
    let plan = Plan {
        rounds: config.guess.into_iter().collect(),
        ..Plan::for_context(config.max_len, config.slots, chunks)
    };
    let g = Traced::new(&model, &plan).map_err(|e| unbuilt(config, &e.to_string()))?;
    let g = Glimmer(g);
    let ready = Ready {
        max_len: g.max_len(),
        load_secs,
        build_secs: t0.elapsed().as_secs_f64(),
        // Its cards' memory goes to its slots.
        kept: 0,
        kept_host: keep_on_host(|bytes| g.0.keep_on_host(bytes), config),
        chooses_again: true,
    };
    Ok(f(&g, ready))
}

#[cfg(test)]
mod tests {
    use burn_tt::LayoutSpec;
    use tt_models::quant::Format;

    use super::*;
    use crate::slots::Policy;

    #[test]
    fn a_model_that_does_not_fit_says_what_would_need_less() {
        let mut config = EngineConfig {
            model: Model::Inkling2Mini,
            layout: LayoutSpec::single(0),
            max_len: 512,
            chunks: None,
            experts: Format::Bfp8,
            quantized: None,
            slots: 1,
            policy: Policy::default(),
            keep: None,
            keep_host: None,
            guess: None,
        };
        (config.slots, config.max_len) = (2, 131_072);
        let full = "device: the capture of Chunk: no 10362560 contiguous bytes left on channel 4: 1157952 free";
        let said = unbuilt(&config, full);
        assert!(said.starts_with("2 slots of 131072 positions each do not fit the cards"));
        assert!(said.contains("fewer --slots") && said.ends_with(full));
        config.slots = 1;
        assert!(!unbuilt(&config, full).contains("--slots"));
        assert_eq!(unbuilt(&config, "refused"), "building the traces: refused");
    }
}
