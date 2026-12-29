//! The model's shape ([`InklingConfig`]), its presets and its layer visits.

#[cfg(doc)]
use super::moe::DenseChunk;
#[cfg(doc)]
use super::Inkling;

/// The shape of an Inkling 2 text model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InklingConfig {
    pub hidden: usize,
    pub layers: usize,
    /// Query heads, key/value heads and their width; the sliding and full layers share them.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Positions a sliding layer sees, its own included; also its position bias's extent.
    pub window: usize,
    /// Every `full_every`th layer (`i + 1` a multiple) attends to every position.
    pub full_every: usize,
    /// Each head's position state's width, and the full layers' position bias's extent.
    pub d_rel: usize,
    pub rel_extent: usize,
    /// The full layers' queries and position states are scaled by
    /// `1 + log_alpha ln(max((position + 1) / log_floor, 1))`.
    pub log_floor: usize,
    pub log_alpha: f64,
    /// The largest L2 norm of a query or key head, and of a position state head.
    pub qk_clip: f64,
    pub rel_clip: f64,
    pub conv_kernel: usize,
    /// Layers a block of the attention residuals sums.
    pub block: usize,
    /// Layers `loop_start..loop_end` run `passes` times.
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes: usize,
    pub gate_rank: usize,
    pub experts: usize,
    pub top_k: usize,
    pub expert_ff: usize,
    /// The experts laid out as two halves, each closed by a zero block (`[E0..h, Z, Eh..2h, Z]`,
    /// `docs/guide/multi-card.md`): the layout two cards deal by expert
    /// ([`Inkling::place_experts`]), each card's routed products over its own experts and
    /// `down`'s two halves summed card 0's first. On one card the same layout runs the two cards'
    /// oracle: each half's experts in turn, then the halves' sum.
    pub expert_halves: bool,
    pub route_scale: f64,
    pub gate_softcap: f64,
    pub up_softcap: f64,
    pub logit_softcap: f64,
    /// The head's stored rows, and the rows that are tokens.
    pub vocab: usize,
    pub unpadded_vocab: usize,
    pub eps: f64,
}

/// `thinkingmachines/Inkling-2-Mini`'s `text_config`.
pub const INKLING_2_MINI: InklingConfig = InklingConfig {
    hidden: 2304,
    layers: 24,
    heads: 24,
    kv_heads: 8,
    head_dim: 128,
    window: 1024,
    full_every: 6,
    d_rel: 16,
    rel_extent: 1024,
    log_floor: 8192,
    log_alpha: 0.1,
    qk_clip: 22.627416997969522,
    rel_clip: 8.0,
    conv_kernel: 4,
    block: 6,
    loop_start: 6,
    loop_end: 18,
    passes: 3,
    gate_rank: 64,
    experts: 128,
    top_k: 8,
    expert_ff: 1152,
    expert_halves: false,
    route_scale: 8.0,
    gate_softcap: 4.0,
    up_softcap: 25.0,
    logit_softcap: 30.0,
    vocab: 201024,
    unpadded_vocab: 200058,
    eps: 1e-6,
};

/// The full structure (two blocks of prelude, the loop of two blocks thrice, a block after) at
/// toy widths, its window and log floor short enough for a short prompt to pass them: a model to test
/// the code with (random weights, [`Inkling::new`]). Every expert is routed to (`top_k` is
/// `experts`): a random model's sigmoid scores crowd together, and where two backends' hidden
/// states differ by a rounding a near-tie at the k-th expert would choose differently, so a gate
/// comparing them token for token could not hold. The selection is the pretrained model's to show.
pub const TOY: InklingConfig = InklingConfig {
    hidden: 64,
    layers: 24,
    heads: 4,
    kv_heads: 2,
    head_dim: 32,
    window: 8,
    full_every: 6,
    d_rel: 16,
    rel_extent: 8,
    log_floor: 12,
    log_alpha: 0.1,
    qk_clip: 4.0,
    rel_clip: 2.0,
    conv_kernel: 4,
    block: 6,
    loop_start: 6,
    loop_end: 18,
    passes: 3,
    gate_rank: 32,
    experts: 8,
    top_k: 8,
    expert_ff: 32,
    expert_halves: false,
    route_scale: 8.0,
    gate_softcap: 4.0,
    up_softcap: 25.0,
    logit_softcap: 30.0,
    vocab: 96,
    unpadded_vocab: 90,
    eps: 1e-6,
};

/// One run of a layer: its weights, which pass of the loop, and the slot of the keys, values and
/// convolution states it owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visit {
    pub layer: usize,
    pub pass: usize,
    pub slot: usize,
}

impl InklingConfig {
    /// The prelude only: the first `layers` layers (at most `loop_start`), then the final mix, norm
    /// and head. A model of the checkpoint's own computation up to there, for gates that cannot hold
    /// the whole model's F32 experts.
    pub fn prelude(self, layers: usize) -> Self {
        assert!(
            (1..=self.loop_start).contains(&layers),
            "a prelude of {layers} layers"
        );
        Self { layers, ..self }
    }

    /// Experts a [`DenseChunk`] holds: all of them, one matrix a projection a layer, so a routed
    /// product can read any expert's block of it (`burn_tt::matmul_routed`). (Chunks of 32 kept
    /// the dense form's programs in a trace's program cache; the trace now runs the routed form.)
    pub fn expert_chunk(&self) -> usize {
        self.experts
    }

    /// The expert blocks of one [`DenseChunk`]'s matrices: its experts, and with
    /// [`InklingConfig::expert_halves`] the two halves' zero blocks.
    pub fn expert_blocks(&self) -> usize {
        self.expert_chunk() + if self.expert_halves { 2 } else { 0 }
    }

    /// `v`, a `[rows, cols]` row-major matrix of the experts' blocks along `dim` (1: `gate`/`up`'s
    /// columns, 0: `down`'s rows), laid out as [`InklingConfig::expert_halves`] has it: a zero
    /// block after each half. Unchanged without it.
    pub fn expert_layout(&self, v: Vec<f32>, rows: usize, cols: usize, dim: usize) -> Vec<f32> {
        self.layout().lay_out(v, rows, cols, dim)
    }

    /// How a layer's experts lie in its dense matrices ([`crate::moe::ExpertLayout`]).
    pub fn layout(&self) -> crate::moe::ExpertLayout {
        crate::moe::ExpertLayout {
            experts: self.experts,
            ff: self.expert_ff,
            zeros: match self.expert_halves {
                true => burn_tt::Zeros::Halves,
                false => burn_tt::Zeros::None,
            },
        }
    }

    pub fn is_full(&self, layer: usize) -> bool {
        (layer + 1) % self.full_every == 0
    }

    pub fn is_loop(&self, layer: usize) -> bool {
        self.loop_end <= self.layers && (self.loop_start..self.loop_end).contains(&layer)
    }

    pub(super) fn loop_len(&self) -> usize {
        if self.loop_end <= self.layers {
            self.loop_end - self.loop_start
        } else {
            0
        }
    }

    /// The layer visits in order, each with the slot of its state: a layer's first (or only) pass
    /// uses slot `layer`, pass `p > 0` of a looped layer slot
    /// `layers + (p - 1) loop_len + (layer - loop_start)` (`transformers`' cache layer).
    pub fn visits(&self) -> Vec<Visit> {
        let mut out = Vec::new();
        let first = self.layers.min(self.loop_start);
        for layer in 0..first {
            out.push(Visit {
                layer,
                pass: 0,
                slot: layer,
            });
        }
        if self.loop_len() > 0 {
            for pass in 0..self.passes {
                for layer in self.loop_start..self.loop_end {
                    let slot = if pass == 0 {
                        layer
                    } else {
                        self.layers + (pass - 1) * self.loop_len() + layer - self.loop_start
                    };
                    out.push(Visit { layer, pass, slot });
                }
            }
            for layer in self.loop_end..self.layers {
                out.push(Visit {
                    layer,
                    pass: 0,
                    slot: layer,
                });
            }
        }
        out
    }

    /// Slots of state: one a visit.
    pub fn slots(&self) -> usize {
        self.layers + (self.passes - 1) * self.loop_len()
    }

    pub(super) fn check(&self) {
        assert!(self.heads % self.kv_heads == 0, "{self:?}");
        assert!(
            self.conv_kernel >= 1 && self.top_k <= self.experts,
            "{self:?}"
        );
        assert!(
            self.loop_start % self.block == 0 && self.loop_end % self.block == 0,
            "the loop is whole blocks: {self:?}"
        );
        assert!(
            self.layers <= self.loop_start || self.layers >= self.loop_end,
            "a model stops before the loop or contains it: {self:?}"
        );
        assert!(self.loop_start > 0 && self.passes >= 1, "{self:?}");
        assert!(self.unpadded_vocab <= self.vocab, "{self:?}");
    }
}
