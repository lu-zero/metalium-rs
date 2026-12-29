//! One decoder layer ([`Layer`]) with its [`Mlp`], and what a fixed-shape pass shares among the layers.

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::activation::silu;
use burn::tensor::backend::Backend;
use burn::tensor::{Bool, Tensor};

use super::attention::{GatedAttention, Reads};
use super::config::Qwen35Config;
use super::delta_net::GatedDeltaNet;
use super::norm::CenteredNorm;
use super::projection::{concat, linear, split_columns};
use super::LayerState;
use crate::kv_cache::FixedWrite;
use crate::llama::project;
use crate::rope::Rope;

#[derive(Module, Debug)]
pub struct Mlp<B: Backend> {
    gate_proj: Option<Linear<B>>,
    up_proj: Option<Linear<B>>,
    down_proj: Linear<B>,
    /// `gate|up` as one `[hidden, 2 ff]` matrix, the two then `None` ([`Qwen35::prepared`]).
    pub(super) gate_up: Option<Linear<B>>,
}

/// One decoder layer: exactly one of `linear_attn` and `self_attn` is present
/// ([`Qwen35Config::is_full`]).
#[derive(Module, Debug)]
pub struct Layer<B: Backend> {
    pub(super) input_layernorm: CenteredNorm<B>,
    pub(super) linear_attn: Option<GatedDeltaNet<B>>,
    pub(super) self_attn: Option<GatedAttention<B>>,
    pub(super) post_attention_layernorm: CenteredNorm<B>,
    pub(super) mlp: Mlp<B>,
}

impl<B: Backend> Mlp<B> {
    /// A SwiGLU MLP of inner width `ff`.
    pub(crate) fn new(hidden: usize, ff: usize, device: &B::Device) -> Self {
        Self {
            gate_proj: Some(linear(hidden, ff, device)),
            up_proj: Some(linear(hidden, ff, device)),
            down_proj: linear(ff, hidden, device),
            gate_up: None,
        }
    }

    pub(crate) fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let (gate, up) = match (&self.gate_up, &self.gate_proj, &self.up_proj) {
            (Some(gate_up), _, _) => {
                let y = project(x, gate_up);
                let ff = y.dims()[2] / 2;
                let [gate, up] = split_columns(y, [0, ff]);
                (gate, up)
            }
            (None, Some(gate), Some(up)) => (project(x.clone(), gate), project(x, up)),
            _ => unreachable!("the MLP's products, fused or apart"),
        };
        project(silu(gate) * up, &self.down_proj)
    }

    /// `gate|up` as one product.
    pub(crate) fn fuse(&mut self) {
        if let (Some(gate), Some(up)) = (self.gate_proj.take(), self.up_proj.take()) {
            self.gate_up = Some(concat(&[gate, up]));
        }
    }
}

impl<B: Backend> Layer<B> {
    pub(super) fn new(cfg: &Qwen35Config, index: usize, device: &B::Device) -> Self {
        let full = cfg.is_full(index);
        Self {
            input_layernorm: CenteredNorm::new(cfg.hidden, cfg.eps, device),
            linear_attn: (!full).then(|| GatedDeltaNet::new(cfg, device)),
            self_attn: full.then(|| GatedAttention::new(cfg, device)),
            post_attention_layernorm: CenteredNorm::new(cfg.hidden, cfg.eps, device),
            mlp: Mlp::new(cfg.hidden, cfg.ff, device),
        }
    }

    pub(super) fn forward(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        rope: &Rope<B>,
        start: usize,
        state: &mut LayerState<B>,
    ) -> Tensor<B, 3> {
        let h = self.input_layernorm.forward(x.clone());
        let mixed = match (state, &self.linear_attn, &self.self_attn) {
            (LayerState::Recurrent { conv, s }, Some(net), None) => {
                net.forward(cfg, h, conv, s, None, false)
            }
            (LayerState::Attention { k, v }, None, Some(attn)) => {
                attn.forward(cfg, h, rope, start, k, v, None)
            }
            _ => unreachable!("a layer's state is of its mixer's kind"),
        };
        let x = x + mixed;
        let h = self.post_attention_layernorm.forward(x.clone());
        x + self.mlp.forward(h)
    }

    /// [`Self::forward`] over a [`HybridCache`]: the layer's state tensors in (`state`, its two:
    /// keys and values, or convolution inputs `[1, 1, conv_kernel - 1, conv_dim]` and recurrent
    /// state), the output and the new state out.
    pub(super) fn forward_fixed(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        state: [Tensor<B, 4>; 2],
        at: &FixedAt<B>,
    ) -> (Tensor<B, 3>, [Tensor<B, 4>; 2]) {
        let h = self.input_layernorm.forward(x.clone());
        let [a, b] = state;
        let (mixed, state) = match (&self.linear_attn, &self.self_attn) {
            (Some(net), None) => {
                let [_, _, past, c] = a.dims();
                let mut conv = a.reshape([1, past, c]);
                let mut s = b;
                let y = net.forward(cfg, h, &mut conv, &mut s, at.padding.as_ref(), false);
                (y, [conv.reshape([1, 1, past, c]), s])
            }
            (None, Some(attn)) => {
                let write = at.attend.as_ref().expect("a write for an attention layer");
                let reads = Reads::Prefix(&write.later());
                let (y, k, v) = attn.forward_fixed(cfg, h, &at.rope, a, b, write, reads, false);
                (y, [k, v])
            }
            _ => unreachable!("a layer has one mixer"),
        };
        let x = x + mixed;
        let h = self.post_attention_layernorm.forward(x.clone());
        (x + self.mlp.forward(h), state)
    }
}

/// What a DeltaNet's pass leaves in its state ([`GatedDeltaNet::pass`]).
#[derive(Clone, Copy)]
pub(super) enum Rows<'a, B: Backend> {
    /// Every row a token.
    Tokens,
    /// Padding after the tokens.
    Padded(&'a Padding<B>),
    /// Tokens that may yet be refused: the state stays, the updates are returned.
    Held,
}

/// A padded chunk's rows past the prompt, for a DeltaNet ([`GatedDeltaNet::forward`]).
#[derive(Clone, Debug)]
pub(crate) struct Padding<B: Backend> {
    /// `[1, c, v_heads]`: set on the rows past the prompt's last.
    pub(super) rows: Tensor<B, 3, Bool>,
    /// The `conv_kernel - 1` rows of `[carried inputs, chunk]` that end at the prompt's last token,
    /// and their reads, made once a chunk for every DeltaNet layer.
    pub(super) conv_rows: crate::short_conv::Carry<B>,
}

/// What every layer of a fixed-shape step shares: where an attention layer writes and what it
/// attends to, the rotary rows of the step's positions, and a chunk's padding.
pub(crate) struct FixedAt<B: Backend> {
    /// Where the keys and values go, and that write's mask, a row a position (`[1, 1, t, len]`),
    /// but where the pass asked for none (`None` for a model without attention layers).
    pub(crate) attend: Option<FixedWrite<B>>,
    pub(crate) rope: Rope<B>,
    pub(crate) padding: Option<Padding<B>>,
}
