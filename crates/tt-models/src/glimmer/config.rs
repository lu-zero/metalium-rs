//! The shape of a Muse Glimmer, and the 1.5 checkpoint's.

/// The shape of a Muse Glimmer text model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlimmerConfig {
    /// The residual stream's width.
    pub hidden: usize,
    /// Query heads, and key/value heads, in every layer.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Layer `i` is global (full attention) when `(i + 1) % global_every == 0`, else sliding.
    pub global_every: usize,
    /// How many latest positions a sliding layer sees, its own included.
    pub sliding_window: usize,
    /// The rotary base of the sliding layers.
    pub rope_theta: f64,
    /// The global layers' rotary base; `None` when they are not rotated (NoPE).
    pub global_rope_theta: Option<f64>,
    /// The MLP's inner width.
    pub ff: usize,
    pub vocab: usize,
    pub layers: usize,
    /// The input norms', the query/key norms' and the final norm's epsilon.
    pub eps: f64,
    /// The epsilon of the norms of the attention's and the MLP's outputs.
    pub post_norm_eps: f64,
    /// The queries' scale after their unit-RMS norm (`qk_scale_factor`).
    pub qk_scale: f64,
    /// The logits' scale before the soft cap.
    pub output_multiplier: f64,
    /// The logits' soft cap (`final_logit_softcapping`).
    pub logit_cap: f64,
}

/// Muse Glimmer 1.5 (30B, text): 52 layers of width 6656, three sliding-window layers (a window of
/// 2,048) to each global one, the global layers unrotated; 32 query heads and 2 key/value heads of
/// 128; an MLP of 19,968; a 202,048-token vocabulary with its own head; logits scaled by
/// `1 / sqrt(6656 / 256)` and capped at 20. Checked against the checkpoint's `config.json` by
/// `crates/tt-models/reference/glimmer_reference.py` (`tests/glimmer_host.rs`).
pub const MUSE_GLIMMER_1_5: GlimmerConfig = GlimmerConfig {
    hidden: 6656,
    heads: 32,
    kv_heads: 2,
    head_dim: 128,
    global_every: 4,
    sliding_window: 2048,
    rope_theta: 500_000.0,
    global_rope_theta: None,
    ff: 19968,
    vocab: 202_048,
    layers: 52,
    eps: 1e-5,
    post_norm_eps: 1e-8,
    qk_scale: 3.87,
    output_multiplier: 0.196_116_135_138_184_04,
    logit_cap: 20.0,
};

/// The shards of `meta-models/Muse-Glimmer-1.5-30B` (`cargo xtask fetch-weights --model
/// muse-glimmer-1.5`).
pub const MUSE_GLIMMER_1_5_FILES: [&str; 12] = [
    "model-00001-of-00012.safetensors",
    "model-00002-of-00012.safetensors",
    "model-00003-of-00012.safetensors",
    "model-00004-of-00012.safetensors",
    "model-00005-of-00012.safetensors",
    "model-00006-of-00012.safetensors",
    "model-00007-of-00012.safetensors",
    "model-00008-of-00012.safetensors",
    "model-00009-of-00012.safetensors",
    "model-00010-of-00012.safetensors",
    "model-00011-of-00012.safetensors",
    "model-00012-of-00012.safetensors",
];

impl GlimmerConfig {
    /// Whether layer `index` is global (full attention, else sliding-window).
    pub fn is_global(&self, index: usize) -> bool {
        (index + 1) % self.global_every == 0
    }

    /// Layer `index`'s rotary base, `None` when it is not rotated.
    pub fn rope_theta_of(&self, index: usize) -> Option<f64> {
        if self.is_global(index) {
            self.global_rope_theta
        } else {
            Some(self.rope_theta)
        }
    }

    pub(super) fn check(&self) {
        assert!(
            self.layers >= 1
                && self.global_every >= 1
                && self.kv_heads >= 1
                && self.heads % self.kv_heads == 0
                && self.head_dim % 2 == 0
                && self.sliding_window >= 1,
            "{self:?}"
        );
    }
}
