//! NemoChonk tensor inventory: the 72-slot layer plan derived from the
//! consolidated safetensors index, and its strict validation against `params.json`.
//!
//! Ported from the burn-vllm reference (`../burn-vllm
//! crates/model-loader/src/models/nemochonk/inventory.rs`), trimmed to the
//! text-decoder gate: every tensor the plan implies is present, and every
//! present tensor is consumed exactly once.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use serde::Deserialize;

use super::config::{range_err, NemoChonkConfig};
use super::CheckpointError;

/// Megatron-consolidated index of the sharded checkpoint.
pub const INDEX_FILE: &str = "consolidated.safetensors.index.json";

/// `metadata` block of the consolidated index.
#[derive(Debug, Clone, Deserialize)]
pub struct IndexMetadata {
    /// Sum of the stored tensor sizes, in bytes.
    pub total_size: u64,
}

/// Tensor name -> shard file mapping from `consolidated.safetensors.index.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct TensorIndex {
    pub metadata: IndexMetadata,
    pub weight_map: BTreeMap<String, String>,
}

impl TensorIndex {
    /// Parse an index from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, CheckpointError> {
        serde_json::from_str(json).map_err(|e| CheckpointError::Json(None, e.to_string()))
    }

    /// Read and parse an index file.
    pub fn from_path(path: &Path) -> Result<Self, CheckpointError> {
        let bytes = std::fs::read(path).map_err(|e| CheckpointError::Io(path.to_path_buf(), e))?;
        serde_json::from_slice(&bytes)
            .map_err(|e| CheckpointError::Json(Some(path.to_path_buf()), e.to_string()))
    }

    /// Open `<dir>/consolidated.safetensors.index.json`.
    pub fn open(dir: &Path) -> Result<Self, CheckpointError> {
        Self::from_path(&dir.join(INDEX_FILE))
    }

    /// All tensor names, in sorted order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.weight_map.keys().map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.weight_map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.weight_map.is_empty()
    }

    /// Whether the index lists `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    /// Shard file holding `name`.
    pub fn shard_of(&self, name: &str) -> Option<&str> {
        self.weight_map.get(name).map(String::as_str)
    }
}

/// One executed sub-block of a layer slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotKind {
    /// Attention mixer; `dsa` when it carries the sparse indexer.
    Attn { dsa: bool },
    /// Gated delta-product mixer (also named `attention.*` in the checkpoint).
    Gdp,
    /// Mixture-of-experts FFN.
    Moe,
    /// Dense squared-ReLU FFN.
    DenseFfn,
}

impl SlotKind {
    /// Whether this is a mixer (attention-family) rather than an FFN.
    pub fn is_mixer(self) -> bool {
        matches!(self, Self::Attn { .. } | Self::Gdp)
    }
}

impl fmt::Display for SlotKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Attn { dsa: true } => f.write_str("attn(dsa)"),
            Self::Attn { dsa: false } => f.write_str("attn"),
            Self::Gdp => f.write_str("gdp"),
            Self::Moe => f.write_str("moe"),
            Self::DenseFfn => f.write_str("dense_ffn"),
        }
    }
}

/// The sub-blocks stored under one Megatron tensor slot.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LayerSlot {
    kinds: Vec<SlotKind>,
}

impl LayerSlot {
    fn push(&mut self, kind: SlotKind) {
        if !self.kinds.contains(&kind) {
            self.kinds.push(kind);
        }
    }

    /// Sub-blocks of this slot, in discovery order (mixer first).
    pub fn kinds(&self) -> &[SlotKind] {
        &self.kinds
    }

    pub fn has(&self, kind: SlotKind) -> bool {
        self.kinds.contains(&kind)
    }

    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    /// The mixer of this slot, if any.
    pub fn mixer(&self) -> Option<SlotKind> {
        self.kinds.iter().copied().find(|kind| kind.is_mixer())
    }

    /// Whether the mixer is DSA (carries the sparse indexer).
    pub fn dsa(&self) -> bool {
        self.has(SlotKind::Attn { dsa: true })
    }
}

/// The slot schedule: which sub-blocks live at each Megatron tensor index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPlan {
    slots: Vec<LayerSlot>,
}

impl LayerPlan {
    /// Derive the plan from the tensor names of an index.
    ///
    /// A slot's mixer is attention when it has `attention.indexer.*`, GDP when it has
    /// the GDP-only projections (`attention.q_conv1d.*` and friends), and a plain
    /// attention otherwise. MoE and dense FFN are marked by their own tensor families.
    pub fn from_index(index: &TensorIndex, n_layers: usize) -> Result<Self, CheckpointError> {
        #[derive(Clone, Copy, Default)]
        struct Flags {
            attn: bool,
            dsa: bool,
            gdp: bool,
            moe: bool,
            dense_ffn: bool,
        }

        let mut flags = vec![Flags::default(); n_layers];
        for name in index.names() {
            let Some((layer, rest)) = split_layer(name) else {
                continue;
            };
            if layer >= n_layers {
                return Err(range_err(name, "a layer index below n_layers"));
            }
            let flags = &mut flags[layer];
            if rest.starts_with("attention.indexer.") {
                flags.attn = true;
                flags.dsa = true;
            } else if rest.starts_with("attention.") {
                flags.attn = true;
                if GDP_TENSOR_PREFIXES
                    .iter()
                    .any(|prefix| rest.starts_with(prefix))
                {
                    flags.gdp = true;
                }
            } else if rest.starts_with("attention_connection.")
                || rest.starts_with("attention_norm.")
            {
                flags.attn = true;
            } else if is_moe_tensor(rest) {
                flags.moe = true;
            } else if rest.starts_with("ffn.ffn.") {
                flags.dense_ffn = true;
            } else if !(rest.starts_with("ffn_connection.") || rest.starts_with("ffn_norm.")) {
                return Err(CheckpointError::UnexpectedTensor {
                    name: name.to_owned(),
                });
            }
        }

        let mut slots = Vec::with_capacity(n_layers);
        for (i, flags) in flags.iter().enumerate() {
            let mut slot = LayerSlot::default();
            if flags.gdp && flags.dsa {
                return Err(range_err(
                    format!("layers.{i}"),
                    "a slot with either GDP or DSA tensors, not both",
                ));
            }
            if flags.gdp {
                slot.push(SlotKind::Gdp);
            } else if flags.attn {
                slot.push(SlotKind::Attn { dsa: flags.dsa });
            }
            if flags.moe && flags.dense_ffn {
                return Err(range_err(
                    format!("layers.{i}"),
                    "a slot with either MoE or dense FFN tensors, not both",
                ));
            }
            if flags.moe {
                slot.push(SlotKind::Moe);
            }
            if flags.dense_ffn {
                slot.push(SlotKind::DenseFfn);
            }
            slots.push(slot);
        }
        Ok(Self { slots })
    }

    /// Number of slots.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// The slot at `index` (panics when out of bounds).
    pub fn slot(&self, index: usize) -> &LayerSlot {
        &self.slots[index]
    }

    pub fn slots(&self) -> &[LayerSlot] {
        &self.slots
    }

    /// Slots holding at least one sub-block.
    pub fn populated(&self) -> usize {
        self.slots.iter().filter(|slot| !slot.is_empty()).count()
    }

    fn count(&self, pred: impl Fn(SlotKind) -> bool) -> usize {
        self.slots
            .iter()
            .flat_map(LayerSlot::kinds)
            .copied()
            .filter(|kind| pred(*kind))
            .count()
    }

    /// Mixer slots (attention-family: plain/DSA attention and GDP).
    pub fn mixers(&self) -> usize {
        self.count(SlotKind::is_mixer)
    }

    /// GDP mixers.
    pub fn gdp(&self) -> usize {
        self.count(|kind| kind == SlotKind::Gdp)
    }

    /// DSA attention mixers (each carries an indexer).
    pub fn dsa(&self) -> usize {
        self.count(|kind| kind == SlotKind::Attn { dsa: true })
    }

    /// Mixture-of-experts FFNs.
    pub fn moe(&self) -> usize {
        self.count(|kind| kind == SlotKind::Moe)
    }

    /// Dense FFNs.
    pub fn dense_ffn(&self) -> usize {
        self.count(|kind| kind == SlotKind::DenseFfn)
    }

    /// Slot indices whose attention is DSA.
    pub fn dsa_layers(&self) -> Vec<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.dsa())
            .map(|(i, _)| i)
            .collect()
    }
}

impl fmt::Display for LayerPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, slot) in self.slots.iter().enumerate() {
            write!(f, "{i:2}:")?;
            if slot.is_empty() {
                writeln!(f, " -")?;
            } else {
                for kind in slot.kinds() {
                    write!(f, " {kind}")?;
                }
                writeln!(f)?;
            }
        }
        Ok(())
    }
}

/// Which tensor groups a validation run requires.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidationMode {
    /// Text decoder, MTP and the global tensors; vision tensors may be present but are
    /// an explicitly deferred group.
    TextOnly,
    /// Also require the complete vision tower and multimodal adapter.
    Full,
}

/// Validate the consolidated index against `params.json` and return the layer plan.
///
/// Checks, in order: config ranges, layer/expert indices, the plan against the
/// hybrid pattern, the DSA sharing string, then that every tensor the plan implies is
/// present and every present tensor is consumed exactly once (vision is deferred in
/// [`ValidationMode::TextOnly`]).
pub fn validate_nemochonk(
    index: &TensorIndex,
    params: &NemoChonkConfig,
    mode: ValidationMode,
) -> Result<LayerPlan, CheckpointError> {
    params.validate()?;
    let plan = LayerPlan::from_index(index, params.n_layers)?;
    check_indices(index, params)?;
    check_pattern(&plan, params)?;
    if params.dsa_shared_layers()? != plan.dsa_layers() {
        return Err(range_err(
            "dsa.sharing",
            "full exactly at the DSA layers of the plan",
        ));
    }

    let expected = expected_tensors(params, &plan, mode);
    let present: BTreeSet<String> = index
        .names()
        .filter(|name| mode == ValidationMode::Full || !is_vision_tensor(name))
        .map(str::to_owned)
        .collect();
    if let Some(missing) = expected.difference(&present).next() {
        return Err(CheckpointError::MissingTensor {
            name: missing.clone(),
        });
    }
    let unexpected: Vec<String> = present.difference(&expected).cloned().collect();
    if !unexpected.is_empty() {
        return Err(CheckpointError::UnconsumedTensors {
            tensors: unexpected,
        });
    }
    Ok(plan)
}

/// `layers.<N>.<rest>` -> `(N, rest)`.
fn split_layer(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("layers.")?;
    let (index, rest) = rest.split_once('.')?;
    Some((index.parse().ok()?, rest))
}

/// Tensor families that only a GDP mixer has (a GDP slot also has `attention.wq` etc.).
const GDP_TENSOR_PREFIXES: &[&str] = &[
    "attention.q_conv1d.",
    "attention.k_conv1d.",
    "attention.v_conv1d.",
    "attention.decay.",
    "attention.w_beta.",
    "attention.w_decay.",
    "attention.o_norm.",
    "attention.wo_gate.",
];

fn is_moe_tensor(rest: &str) -> bool {
    [
        "experts.",
        "gate.",
        "router_biases",
        "shared_experts.",
        "routed_expert_",
        "shortcut_moe_",
    ]
    .iter()
    .any(|prefix| rest.starts_with(prefix))
}

fn is_vision_tensor(name: &str) -> bool {
    [
        "vision_encoder.",
        "vision_language_adapter.",
        "patch_merger.",
        "pre_mm_projector_norm.",
    ]
    .iter()
    .any(|prefix| name.starts_with(prefix))
}

/// A dotted prefix's numeric segment, when `name` starts with `prefix`.
fn prefixed_index(name: &str, prefix: &str) -> Option<usize> {
    name.strip_prefix(prefix)?
        .split('.')
        .next()?
        .parse::<usize>()
        .ok()
}

/// Layer-index ranges that the plan alone cannot check (experts, MTP, vision).
fn check_indices(index: &TensorIndex, params: &NemoChonkConfig) -> Result<(), CheckpointError> {
    for name in index.names() {
        if let Some(layer) = prefixed_index(name, "mtp_layers.") {
            if layer >= params.mtp.n_layers {
                return Err(range_err(name, "an MTP layer index below mtp.n_layers"));
            }
        }
        if let Some(layer) = prefixed_index(name, "vision_encoder.transformer.layers.") {
            if layer >= params.vision_encoder.num_hidden_layers {
                return Err(range_err(
                    name,
                    "a vision layer index below vision_encoder.num_hidden_layers",
                ));
            }
        }
        if let Some((_, rest)) = split_layer(name) {
            if let Some(expert) = prefixed_index(rest, "experts.") {
                if expert >= params.moe.num_experts {
                    return Err(range_err(name, "an expert index below moe.num_experts"));
                }
            }
        }
    }
    Ok(())
}

/// Compare the plan with the hybrid pattern.
///
/// `M` is a GDP mixer, `*` a DSA attention mixer and `-` a dense FFN, each at its own
/// tensor index. Megatron numbers a MoE FFN with its mixer, so an `E` at position `p`
/// lands in slot `p - 1`.
fn check_pattern(plan: &LayerPlan, params: &NemoChonkConfig) -> Result<(), CheckpointError> {
    let mut expected = vec![LayerSlot::default(); params.n_layers];
    for (pos, ch) in params.hybrid_layer_pattern.chars().enumerate() {
        match ch {
            'M' => expected[pos].push(SlotKind::Gdp),
            '*' => expected[pos].push(SlotKind::Attn { dsa: true }),
            '-' => expected[pos].push(SlotKind::DenseFfn),
            'E' => {
                let target = pos.checked_sub(1).filter(|target| {
                    matches!(
                        params.hybrid_layer_pattern.chars().nth(*target),
                        Some('M' | '*')
                    )
                });
                let Some(target) = target else {
                    return Err(range_err(
                        format!("hybrid_layer_pattern[{pos}]"),
                        "an expert block after a mixer",
                    ));
                };
                expected[target].push(SlotKind::Moe);
            }
            _ => unreachable!("pattern characters are validated by NemoChonkConfig::validate"),
        }
    }
    if plan.slots != expected {
        return Err(range_err(
            "hybrid_layer_pattern",
            "the layer plan derived from tensor names",
        ));
    }
    Ok(())
}

fn push_all(out: &mut BTreeSet<String>, prefix: &str, names: &[&str]) {
    for name in names {
        out.insert(format!("{prefix}{name}"));
    }
}

fn push_attn(out: &mut BTreeSet<String>, prefix: &str) {
    push_all(
        out,
        prefix,
        &[
            "attention_norm.weight",
            "attention.wq.weight",
            "attention.wk.weight",
            "attention.wv.weight",
            "attention.wo.weight",
            "attention_connection.reader.read_logit",
            "attention_connection.writer.write_logit",
            "attention_connection.writer.discount.retention_logit",
        ],
    );
}

fn push_indexer(out: &mut BTreeSet<String>, prefix: &str) {
    push_all(
        out,
        prefix,
        &[
            "attention.wq.qscale_weight",
            "attention.wk.qscale_weight",
            "attention.wv.qscale_weight",
            "attention.wo.qscale_weight",
            "attention.indexer.wk.weight",
            "attention.indexer.wq_b.weight",
            "attention.indexer.wq_b.qscale_weight",
            "attention.indexer.weights_proj.weight",
            "attention.indexer.q_input_norm.weight",
            "attention.indexer.q_input_norm.bias",
            "attention.indexer.k_norm.weight",
            "attention.indexer.k_norm.bias",
        ],
    );
}

fn push_gdp(out: &mut BTreeSet<String>, prefix: &str) {
    push_all(
        out,
        prefix,
        &[
            "attention.q_conv1d.weight",
            "attention.k_conv1d.weight",
            "attention.v_conv1d.weight",
            "attention.decay.A_log",
            "attention.decay.dt_bias",
            "attention.w_beta.weight",
            "attention.w_decay.weight",
            "attention.o_norm.weight",
            "attention.wo_gate.weight",
        ],
    );
}

fn push_ffn_common(out: &mut BTreeSet<String>, prefix: &str, connections: bool) {
    out.insert(format!("{prefix}ffn_norm.weight"));
    if connections {
        push_all(
            out,
            prefix,
            &[
                "ffn_connection.reader.read_logit",
                "ffn_connection.writer.write_logit",
                "ffn_connection.writer.discount.retention_logit",
            ],
        );
    }
}

fn push_moe(
    out: &mut BTreeSet<String>,
    prefix: &str,
    params: &NemoChonkConfig,
    connections: bool,
    shortcut_reader: bool,
) {
    push_ffn_common(out, prefix, connections);
    push_all(
        out,
        prefix,
        &[
            "gate.weight",
            "router_biases",
            "routed_expert_up_proj.weight",
            "routed_expert_down_proj.weight",
            "routed_expert_norm.weight",
            "shortcut_moe_pre_norm.weight",
        ],
    );
    if params.moe.num_shared_experts > 0 {
        push_all(
            out,
            prefix,
            &[
                "shared_experts.w1.weight",
                "shared_experts.w1.qscale_weight",
                "shared_experts.w2.weight",
                "shared_experts.w2.qscale_weight",
            ],
        );
    }
    if shortcut_reader {
        out.insert(format!("{prefix}shortcut_moe_reader.read_logit"));
    }
    for expert in 0..params.moe.num_experts {
        push_all(
            out,
            &format!("{prefix}experts.{expert}."),
            &[
                "w1.weight",
                "w1.weight_scale",
                "w2.weight",
                "w2.weight_scale",
            ],
        );
    }
}

fn push_dense_ffn(out: &mut BTreeSet<String>, prefix: &str) {
    push_all(
        out,
        prefix,
        &[
            "ffn.ffn.w1.weight",
            "ffn.ffn.w1.qscale_weight",
            "ffn.ffn.w2.weight",
            "ffn.ffn.w2.qscale_weight",
        ],
    );
}

/// Test access to [`expected_tensors`].
#[cfg(test)]
pub(crate) fn expected_for_test(
    params: &NemoChonkConfig,
    plan: &LayerPlan,
    mode: ValidationMode,
) -> BTreeSet<String> {
    expected_tensors(params, plan, mode)
}

/// Every tensor name the plan and config imply, for the given mode.
fn expected_tensors(
    params: &NemoChonkConfig,
    plan: &LayerPlan,
    mode: ValidationMode,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    push_all(
        &mut out,
        "",
        &[
            "tok_embeddings.weight",
            "norm.weight",
            "wide_residual_readout.read_logit",
        ],
    );
    if !params.tied_embeddings {
        out.insert("output.weight".to_owned());
    }

    for (i, slot) in plan.slots.iter().enumerate() {
        let prefix = format!("layers.{i}.");
        if let Some(mixer) = slot.mixer() {
            push_attn(&mut out, &prefix);
            match mixer {
                SlotKind::Attn { dsa: true } => push_indexer(&mut out, &prefix),
                SlotKind::Attn { dsa: false } | SlotKind::Gdp => {}
                _ => unreachable!("mixer() only returns mixer kinds"),
            }
            if mixer == SlotKind::Gdp {
                push_gdp(&mut out, &prefix);
            }
        }
        if slot.has(SlotKind::Moe) {
            push_moe(&mut out, &prefix, params, true, true);
        } else if slot.has(SlotKind::DenseFfn) {
            push_ffn_common(&mut out, &prefix, true);
            push_dense_ffn(&mut out, &prefix);
        }
    }

    if params.mtp.n_layers > 0 {
        push_all(
            &mut out,
            "",
            &[
                "mtp_norm.weight",
                "mtp_norm_e.weight",
                "mtp_norm_h.weight",
                "mtp_linear.weight",
                "mtp_linear.qscale_weight",
            ],
        );
        for layer in 0..params.mtp.n_layers {
            let prefix = format!("mtp_layers.{layer}.");
            push_all(
                &mut out,
                &prefix,
                &[
                    "attention_norm.weight",
                    "attention.wq.weight",
                    "attention.wk.weight",
                    "attention.wv.weight",
                    "attention.wo.weight",
                ],
            );
            push_indexer(&mut out, &prefix);
            push_moe(&mut out, &prefix, params, false, false);
        }
    }

    if mode == ValidationMode::Full {
        push_all(
            &mut out,
            "",
            &[
                "vision_encoder.patch_conv.weight",
                "vision_encoder.ln_pre.weight",
                "patch_merger.merging_layer.weight",
                "vision_language_adapter.w_in.weight",
                "vision_language_adapter.w_out.weight",
            ],
        );
        if params.vision_encoder.add_pre_mm_projector_layer_norm {
            out.insert("pre_mm_projector_norm.weight".to_owned());
        }
        for layer in 0..params.vision_encoder.num_hidden_layers {
            push_all(
                &mut out,
                &format!("vision_encoder.transformer.layers.{layer}."),
                &[
                    "attention.wq.weight",
                    "attention.wk.weight",
                    "attention.wv.weight",
                    "attention.wo.weight",
                    "attention_norm.weight",
                    "feed_forward.w1.weight",
                    "feed_forward.w2.weight",
                    "feed_forward.w3.weight",
                    "ffn_norm.weight",
                ],
            );
        }
    }
    out
}
