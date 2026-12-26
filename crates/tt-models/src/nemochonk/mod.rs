//! NemoChonk (Mistral 5 Nano, 95B-A7B) checkpoint handling: the L0 gate.
//!
//! NemoChonk is the first model planned on top of the NVMe-backed KV staging
//! ([plan](../../../../docs/plans/nemochonk.md),
//! [proposal](../../../../docs/proposals/nvme-kv-staging.md)); the checkpoint at
//! `/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview/` is a strict
//! sharded safetensors release (megatron naming, FP8-block + MXFP4 weights).
//! This module validates that release before any device path exists: the
//! `params.json` ranges, the layer plan derived from the tensor names, and
//! that every index tensor is consumed exactly once.
//!
//! The validation logic is ported from the burn-vllm reference
//! (`../burn-vllm` `crates/model-loader/src/models/nemochonk/`).

pub mod config;
pub mod inventory;

use std::fmt;
use std::path::{Path, PathBuf};

pub use config::NemoChonkConfig;
pub use inventory::{validate_nemochonk, LayerPlan, SlotKind, TensorIndex, ValidationMode};

/// Why a checkpoint was refused.
#[derive(Debug)]
pub enum CheckpointError {
    /// A file could not be read.
    Io(PathBuf, std::io::Error),
    /// A JSON file did not parse.
    Json(Option<PathBuf>, serde_json::Error),
    /// A metadata field is out of its expected range; names the field and what was expected.
    Metadata {
        field: String,
        expected: &'static str,
    },
    /// A tensor the plan implies is not in the index.
    MissingTensor { name: String },
    /// Index tensors no plan consumes.
    UnconsumedTensors { tensors: Vec<String> },
    /// A tensor family no slot can hold.
    UnexpectedTensor { name: String },
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CheckpointError::Io(p, e) => write!(f, "{}: {e}", p.display()),
            CheckpointError::Json(p, e) => match p {
                Some(p) => write!(f, "{}: {e}", p.display()),
                None => write!(f, "invalid JSON: {e}"),
            },
            CheckpointError::Metadata { field, expected } => {
                write!(f, "{field}: expected {expected}")
            }
            CheckpointError::MissingTensor { name } => {
                write!(f, "the checkpoint is missing {name}")
            }
            CheckpointError::UnconsumedTensors { tensors } => {
                write!(
                    f,
                    "the checkpoint has {} tensors no layer consumes:",
                    tensors.len()
                )?;
                for name in tensors.iter().take(24) {
                    write!(f, "\n  {name}")?;
                }
                if tensors.len() > 24 {
                    write!(f, "\n  ... and {} more", tensors.len() - 24)?;
                }
                Ok(())
            }
            CheckpointError::UnexpectedTensor { name } => {
                write!(f, "{name}: no layer slot holds this tensor family")
            }
        }
    }
}

impl std::error::Error for CheckpointError {}

/// Validate a checkpoint directory (`params.json` + the consolidated index)
/// and return its layer plan.
pub fn validate_checkpoint(dir: &Path, mode: ValidationMode) -> Result<LayerPlan, CheckpointError> {
    let params = NemoChonkConfig::from_path(&dir.join("params.json"))?;
    let index = TensorIndex::open(dir)?;
    validate_nemochonk(&index, &params, mode)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 4-slot fixture: pattern `ME-*` -> slot 0 gdp+moe, slot 1 empty,
    /// slot 2 dense FFN, slot 3 DSA attention.
    fn params_json() -> &'static str {
        r#"{
            "dim": 3072, "n_layers": 4, "head_dim": 256, "hidden_dim": 12288,
            "n_heads": 16, "n_kv_heads": 1, "vocab_size": 262144,
            "tied_embeddings": false,
            "hybrid_layer_pattern": "ME-*",
            "dsa": { "sharing": "off,off,off,full" },
            "moe": { "num_experts": 2, "num_shared_experts": 1 },
            "vision_encoder": { "num_hidden_layers": 30, "add_pre_mm_projector_layer_norm": true },
            "mtp": { "n_layers": 0 }
        }"#
    }

    fn params() -> NemoChonkConfig {
        NemoChonkConfig::from_json_str(params_json()).unwrap()
    }

    /// An index holding exactly the tensors the fixture's plan implies, TextOnly mode.
    fn matching_index() -> TensorIndex {
        let p = params();
        // A seed index that drives the plan, then expand to the full expected set.
        let seed = r#"{"metadata":{"total_size":0},"weight_map":{
            "layers.0.attention.q_conv1d.weight":"s",
            "layers.0.experts.0.w1.weight":"s",
            "layers.2.ffn.ffn.w1.weight":"s",
            "layers.3.attention.indexer.wk.weight":"s"
        }}"#;
        let seed = TensorIndex::from_json_str(seed).unwrap();
        let plan = LayerPlan::from_index(&seed, p.n_layers).unwrap();
        assert_eq!(plan.gdp(), 1);
        assert_eq!(plan.moe(), 1);
        assert_eq!(plan.dense_ffn(), 1);
        assert_eq!(plan.dsa_layers(), vec![3]);
        let expected = inventory::expected_for_test(&p, &plan, ValidationMode::TextOnly);
        let map: String = expected
            .iter()
            .map(|n| format!("\"{n}\":\"s\""))
            .collect::<Vec<_>>()
            .join(",");
        let json = format!("{{\"metadata\":{{\"total_size\":0}},\"weight_map\":{{{map}}}}}");
        TensorIndex::from_json_str(&json).unwrap()
    }

    #[test]
    fn a_matching_index_validates_and_yields_the_plan() {
        let index = matching_index();
        let plan = validate_nemochonk(&index, &params(), ValidationMode::TextOnly).unwrap();
        assert_eq!(plan.len(), 4);
        assert_eq!(plan.slot(0).kinds(), &[SlotKind::Gdp, SlotKind::Moe]);
        assert_eq!(plan.slot(1).kinds(), &[]);
        assert_eq!(plan.slot(2).kinds(), &[SlotKind::DenseFfn]);
        assert_eq!(plan.slot(3).kinds(), &[SlotKind::Attn { dsa: true }]);
    }

    #[test]
    fn a_missing_tensor_is_named() {
        let mut index = matching_index();
        let name = index.names().next().unwrap().to_owned();
        index.weight_map.remove(&name);
        let err = validate_nemochonk(&index, &params(), ValidationMode::TextOnly).unwrap_err();
        assert!(
            matches!(err, CheckpointError::MissingTensor { .. }),
            "{err}"
        );
    }

    #[test]
    fn an_unconsumed_tensor_is_named() {
        let mut index = matching_index();
        // Slot 1 is empty, so its connection tensors are recognized but unconsumed.
        index.weight_map.insert(
            "layers.1.ffn_connection.reader.read_logit".to_owned(),
            "s".to_owned(),
        );
        let err = validate_nemochonk(&index, &params(), ValidationMode::TextOnly).unwrap_err();
        match err {
            CheckpointError::UnconsumedTensors { tensors } => {
                assert!(tensors.contains(&"layers.1.ffn_connection.reader.read_logit".to_owned()))
            }
            other => panic!("expected UnconsumedTensors, got {other}"),
        }
    }

    #[test]
    fn a_pattern_mismatch_is_refused() {
        let mut p = params();
        p.hybrid_layer_pattern = "M--*".to_owned();
        let index = matching_index();
        let err = validate_nemochonk(&index, &p, ValidationMode::TextOnly).unwrap_err();
        assert!(
            matches!(
                err,
                CheckpointError::Metadata { ref field, .. } if field == "hybrid_layer_pattern"
            ),
            "{err}"
        );
    }

    #[test]
    fn a_dsa_sharing_mismatch_is_refused() {
        let mut p = params();
        p.dsa.sharing = Some("off,off,full,off".to_owned());
        let index = matching_index();
        let err = validate_nemochonk(&index, &p, ValidationMode::TextOnly).unwrap_err();
        assert!(
            matches!(
                err,
                CheckpointError::Metadata { ref field, .. } if field == "dsa.sharing"
            ),
            "{err}"
        );
    }

    /// Against the real release, when `NEMOCHONK_CHECKPOINT` names its directory.
    /// Ignored by default: the 63 GB checkpoint is not fetched by `fetch-weights`.
    #[test]
    #[ignore = "needs the local checkpoint: NEMOCHONK_CHECKPOINT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview"]
    fn the_real_checkpoint_validates() {
        let Ok(dir) = std::env::var("NEMOCHONK_CHECKPOINT") else {
            return;
        };
        let dir = Path::new(&dir);
        let params = NemoChonkConfig::from_path(&dir.join("params.json")).unwrap();
        let plan = validate_checkpoint(dir, ValidationMode::TextOnly).unwrap();
        // The release's own pattern: M-M-M*EMEMEM*... (72 chars, 72 slots; `E`
        // lands in the mixer slot before it, so it populates no slot of its own).
        assert_eq!(plan.len(), params.n_layers);
        assert_eq!(
            plan.populated(),
            params
                .hybrid_layer_pattern
                .chars()
                .filter(|c| *c != 'E')
                .count()
        );
        assert_eq!(
            plan.dsa_layers().len(),
            params
                .hybrid_layer_pattern
                .chars()
                .filter(|c| *c == '*')
                .count()
        );
        eprintln!("{plan}");
    }

    #[test]
    fn an_expert_index_past_num_experts_is_refused() {
        let mut index = matching_index();
        index
            .weight_map
            .insert("layers.0.experts.99.w1.weight".to_owned(), "s".to_owned());
        let err = validate_nemochonk(&index, &params(), ValidationMode::TextOnly).unwrap_err();
        assert!(
            matches!(
                err,
                CheckpointError::Metadata { ref field, .. } if field.contains("experts.99")
            ),
            "{err}"
        );
    }
}
