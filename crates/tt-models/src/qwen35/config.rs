//! The shape of a Qwen3.5 text model, and the checkpoints whose shape is known.

/// The shape of a Qwen3.5 text model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35Config {
    /// The residual stream's width.
    pub hidden: usize,
    /// Full attention: query heads, key/value heads, each head's width, and how many of its
    /// leading dimensions are rotated.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    /// Gated DeltaNet: key heads and their width, value heads and theirs, and the convolution's
    /// width in tokens.
    pub linear_k_heads: usize,
    pub linear_k_dim: usize,
    pub linear_v_heads: usize,
    pub linear_v_dim: usize,
    pub conv_kernel: usize,
    /// Layer `i` is full attention when `(i + 1) % full_every == 0`, else a DeltaNet.
    pub full_every: usize,
    /// The MLP's inner width.
    pub ff: usize,
    pub vocab: usize,
    pub layers: usize,
    /// The layers of the checkpoint, which [`Self::with_layers`] leaves as they are: what a run of
    /// a few layers is scaled to (`burn_tt::profile::layer`).
    pub model_layers: usize,
    /// Every RMSNorm's epsilon.
    pub eps: f64,
    /// The output projection is the embedding table (`tie_word_embeddings`).
    pub tied_head: bool,
    /// The DeltaNet output norm's gate: `silu(z)` in Qwen3.5, `sigmoid(z)` in Qwen4
    /// (`output_gate_type`).
    pub output_gate: GateActivation,
}

/// The activation of the DeltaNet output norm's gate ([`GatedNorm`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateActivation {
    Silu,
    Sigmoid,
}

/// Qwen3.5-4B (`Qwen/Qwen3.5-4B`, text): 32 layers of width 2560, every fourth full attention
/// (16 query and 4 key/value heads of 256, 64 of them rotated), the others DeltaNets (16 key heads
/// and 32 value heads of 128, a 4-token convolution), an MLP of 9,216, a 248,320-token vocabulary,
/// the head tied to the embedding. Checked against the checkpoint's `config.json` by
/// `crates/tt-models/reference/qwen35_reference.py` (`tests/qwen35_host.rs`).
pub const QWEN3_5_4B: Qwen35Config = Qwen35Config {
    hidden: 2560,
    heads: 16,
    kv_heads: 4,
    head_dim: 256,
    rotary_dim: 64,
    rope_theta: 10_000_000.0,
    linear_k_heads: 16,
    linear_k_dim: 128,
    linear_v_heads: 32,
    linear_v_dim: 128,
    conv_kernel: 4,
    full_every: 4,
    ff: 9216,
    vocab: 248_320,
    layers: 32,
    model_layers: 32,
    eps: 1e-6,
    tied_head: true,
    output_gate: GateActivation::Silu,
};

/// MOSS-Image-Base's text encoder (`text_encoder/` of `OpenMOSS-Team/MOSS-Image-Base`, Qwen3.5-9B's
/// shape): [`QWEN3_5_4B`]'s heads and layer pattern at width 4096 with an MLP of 12,288. It is read
/// for its last hidden states, so it has no output head ([`Qwen35::text_encoder`]); `tied_head` is
/// the checkpoint's `false`. Checked against its `config.json` by
/// `crates/tt-models/reference/moss_image_reference.py` (`tests/moss_image_host.rs`).
pub const MOSS_TEXT_ENCODER: Qwen35Config = Qwen35Config {
    hidden: 4096,
    ff: 12288,
    tied_head: false,
    ..QWEN3_5_4B
};

impl Qwen35Config {
    /// The same architecture with its first `layers` layers.
    pub fn with_layers(self, layers: usize) -> Self {
        Self { layers, ..self }
    }

    /// The model's layer `index`'s kind for the profile, and the layers of that kind among `here`
    /// (those this card runs: all of this configuration's, or a pipeline stage's) and in the whole
    /// model.
    pub fn layer_kind(
        &self,
        index: usize,
        here: std::ops::Range<usize>,
    ) -> (&'static str, usize, usize) {
        let full = self.is_full(index);
        let count =
            |layers: std::ops::Range<usize>| layers.filter(|&i| self.is_full(i) == full).count();
        let name = if full { "attention" } else { "deltanet" };
        (name, count(here), count(0..self.model_layers))
    }

    /// Whether layer `index` is full attention (else a Gated DeltaNet).
    pub fn is_full(&self, index: usize) -> bool {
        (index + 1) % self.full_every == 0
    }

    /// The DeltaNet's query and key width, and its value width (all heads).
    pub(super) fn key_dim(&self) -> usize {
        self.linear_k_heads * self.linear_k_dim
    }

    pub(super) fn value_dim(&self) -> usize {
        self.linear_v_heads * self.linear_v_dim
    }

    /// The convolution's channels: queries, keys and values.
    pub(crate) fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    pub(crate) fn check(&self) {
        assert!(self.layers >= 1 && self.full_every >= 1, "{self:?}");
        assert!(
            self.heads % self.kv_heads == 0,
            "{} query heads do not group over {} key/value heads",
            self.heads,
            self.kv_heads
        );
        assert!(
            self.linear_v_heads % self.linear_k_heads == 0,
            "{} value heads do not group over {} key heads",
            self.linear_v_heads,
            self.linear_k_heads
        );
        assert!(
            self.rotary_dim % 2 == 0 && self.rotary_dim <= self.head_dim,
            "rotating {} of {} dimensions",
            self.rotary_dim,
            self.head_dim
        );
        assert!(self.conv_kernel >= 1, "{self:?}");
    }
}
