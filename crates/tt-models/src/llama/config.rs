//! The model's shape ([`LlamaConfig`]), its presets and the precision it loads in.

use burn::tensor::DType;

/// The shape of a Llama-architecture model: what differs between SmolLM2, Llama 2 and 3,
/// Mistral (bar its sliding window) and their kin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LlamaConfig {
    /// The residual stream's width.
    pub hidden: usize,
    /// Query heads, key/value heads (grouped-query attention when fewer), and each head's width.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// The MLP's inner width.
    pub ff: usize,
    pub vocab: usize,
    pub layers: usize,
    pub rope_theta: f64,
    /// RMSNorm's epsilon.
    pub eps: f64,
    /// The output projection is the embedding table (`tie_word_embeddings`), not an `lm_head`.
    pub tied_head: bool,
}

/// SmolLM2-135M (`HuggingFaceTB/SmolLM2-135M`): 30 layers of 9 query and 3 key/value heads of 64,
/// a 49,152-token vocabulary, the head tied to the embedding.
pub const SMOLLM2_135M: LlamaConfig = LlamaConfig {
    hidden: 576,
    heads: 9,
    kv_heads: 3,
    head_dim: 64,
    ff: 1536,
    vocab: 49_152,
    layers: 30,
    rope_theta: 100_000.0,
    eps: 1e-5,
    tied_head: true,
};

/// SmolLM2-1.7B-Instruct (`HuggingFaceTB/SmolLM2-1.7B-Instruct`): 24 layers of 32 query and 32
/// key/value heads of 64 (multi-head attention), width 2048, an MLP of 8,192, SmolLM2's
/// 49,152-token vocabulary, the head tied to the embedding. Checked against the checkpoint's
/// `config.json` by `crates/tt-models/reference/llama_reference.py`
/// (`tests/llama_1_7b_host.rs`).
pub const SMOLLM2_1_7B_INSTRUCT: LlamaConfig = LlamaConfig {
    hidden: 2048,
    heads: 32,
    kv_heads: 32,
    head_dim: 64,
    ff: 8192,
    vocab: 49_152,
    layers: 24,
    rope_theta: 130_000.0,
    eps: 1e-5,
    tied_head: true,
};

impl LlamaConfig {
    /// The same architecture with its first `layers` layers.
    pub fn with_layers(self, layers: usize) -> Self {
        Self { layers, ..self }
    }

    /// Query heads that share a key/value head.
    pub fn groups(&self) -> usize {
        self.heads / self.kv_heads
    }

    pub(super) fn check(&self) {
        assert!(
            self.layers >= 1 && self.heads >= 1 && self.kv_heads >= 1,
            "{self:?}"
        );
        assert!(
            self.heads % self.kv_heads == 0,
            "{} query heads do not group over {} key/value heads",
            self.heads,
            self.kv_heads
        );
        assert!(
            self.head_dim % 2 == 0,
            "a rotary head of odd width {}",
            self.head_dim
        );
    }
}

/// The dtype the model computes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// The checkpoint's own BF16: parameters, activations and the cache.
    Bf16,
    /// Parameters widened to F32 after loading.
    F32,
}

impl Precision {
    pub fn dtype(self) -> DType {
        match self {
            Precision::Bf16 => DType::BF16,
            Precision::F32 => DType::F32,
        }
    }
}
