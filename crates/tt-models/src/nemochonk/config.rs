//! `params.json` of the NemoChonk (Mistral 5 Nano) consolidated checkpoint: the
//! fields the inventory validation reads. Unknown fields are ignored, so the
//! file stays the model's own metadata, not ours.

use std::path::Path;

use serde::Deserialize;

use super::CheckpointError;

/// One field's value is outside the range the rest of the config assumes; the
/// field is named with what was expected.
pub(crate) fn range_err(field: impl Into<String>, expected: &'static str) -> CheckpointError {
    CheckpointError::Metadata {
        field: field.into(),
        expected: expected.to_owned(),
    }
}

/// The checkpoint's `params.json`, trimmed to what validation needs.
#[derive(Debug, Clone, Deserialize)]
pub struct NemoChonkConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub vocab_size: usize,
    #[serde(default)]
    pub tied_embeddings: bool,
    pub hybrid_layer_pattern: String,
    #[serde(default)]
    pub dsa: DsaConfig,
    pub moe: MoeConfig,
    #[serde(default)]
    pub vision_encoder: VisionEncoderConfig,
    #[serde(default)]
    pub mtp: MtpConfig,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct DsaConfig {
    #[serde(default)]
    pub sharing: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MoeConfig {
    pub num_experts: usize,
    #[serde(default)]
    pub num_shared_experts: usize,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct VisionEncoderConfig {
    #[serde(default)]
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub add_pre_mm_projector_layer_norm: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct MtpConfig {
    #[serde(default)]
    pub n_layers: usize,
}

impl NemoChonkConfig {
    /// Read and parse `<dir>/params.json`-style JSON from a string.
    pub fn from_json_str(json: &str) -> Result<Self, CheckpointError> {
        serde_json::from_str(json).map_err(|e| CheckpointError::Json(None, e.to_string()))
    }

    /// Read and parse a `params.json` file.
    pub fn from_path(path: &Path) -> Result<Self, CheckpointError> {
        let bytes = std::fs::read(path).map_err(|e| CheckpointError::Io(path.to_path_buf(), e))?;
        serde_json::from_slice(&bytes)
            .map_err(|e| CheckpointError::Json(Some(path.to_path_buf()), e.to_string()))
    }

    /// The layer slots whose DSA indexer shares its weights: `dsa.sharing` as a
    /// list of `off`/`full`, one per layer slot.
    pub fn dsa_shared_layers(&self) -> Result<Vec<usize>, CheckpointError> {
        let Some(sharing) = &self.dsa.sharing else {
            return Ok(Vec::new());
        };
        let entries: Vec<&str> = sharing.split(',').collect();
        if entries.len() != self.n_layers {
            return Err(range_err(
                "dsa.sharing",
                "one off/full entry per layer slot",
            ));
        }
        let mut shared = Vec::new();
        for (i, entry) in entries.iter().enumerate() {
            match *entry {
                "off" => {}
                "full" => shared.push(i),
                _ => return Err(range_err("dsa.sharing", "only off or full entries")),
            }
        }
        Ok(shared)
    }

    /// Structural range checks; tensor presence is checked by
    /// [`super::inventory::validate_nemochonk`].
    pub fn validate(&self) -> Result<(), CheckpointError> {
        let check = |cond: bool, field: &str, expected: &'static str| {
            if cond {
                Ok(())
            } else {
                Err(range_err(field, expected))
            }
        };
        check(self.n_layers > 0, "n_layers", "a positive slot count")?;
        check(self.dim > 0, "dim", "a positive hidden width")?;
        check(self.head_dim > 0, "head_dim", "a positive head width")?;
        check(self.n_heads > 0, "n_heads", "a positive head count")?;
        check(
            self.n_kv_heads > 0,
            "n_kv_heads",
            "a positive KV head count",
        )?;
        check(
            self.n_heads % self.n_kv_heads == 0,
            "n_heads",
            "a multiple of n_kv_heads",
        )?;
        check(self.hidden_dim > 0, "hidden_dim", "a positive FFN width")?;
        check(self.vocab_size > 0, "vocab_size", "a positive vocabulary")?;
        check(
            self.hybrid_layer_pattern.len() == self.n_layers,
            "hybrid_layer_pattern",
            "one character per layer slot",
        )?;
        check(
            self.hybrid_layer_pattern
                .chars()
                .all(|c| matches!(c, 'M' | '*' | 'E' | '-')),
            "hybrid_layer_pattern",
            "only M, *, E and -",
        )?;
        check(
            self.moe.num_experts > 0,
            "moe.num_experts",
            "a positive expert count",
        )?;
        Ok(())
    }
}
