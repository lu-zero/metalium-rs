//! Where a shard's matrices come from ([`Weights`]), how they are held ([`Storage`]), and which of a layer's it
//! holds side by side ([`HELD`]).

use std::ops::Range;
use std::sync::Arc;

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor, TensorData};
use burn_tt::storage::{BfpFormat, RowSource};

use super::super::GlimmerConfig;
use crate::parallel::ShardSpec;
use crate::quant::Format;

/// Where a shard's weights come from: a checkpoint, or a model in memory. A matrix is named as in
/// the checkpoint without its prefix (`layers.3.self_attn.q_proj`) and read as Burn lays it out,
/// `[inputs, outputs]`.
pub trait Weights {
    /// Rows `inputs` of the matrices `parts` (each with the outputs wanted of it) side by side:
    /// `[inputs, sum of the outputs]`.
    fn joined(&self, parts: &[(&str, Range<usize>)], inputs: Range<usize>) -> Arc<dyn RowSource>;
    fn vector(&self, name: &str) -> Vec<f32>;
    /// The format the matrix a shard holds as `name` was rounded for, if it was for one: a projection
    /// of its own by its name, joined ones as `layers.3.self_attn.qkvg` and `layers.3.mlp.gate_up`.
    fn format(&self, _name: &str) -> Option<Format> {
        None
    }
    /// The files they are read from ([`burn_tt::snapshot::files`]), if they are.
    fn files(&self) -> String {
        String::new()
    }
}

/// Puts the matrix a source gives on a device, in the format it is held in.
pub type Stored<B, D> = dyn Fn(Arc<dyn RowSource>, &D) -> Tensor<B, 2>;

/// Likewise, given the format the matrix was rounded for ([`Weights::format`]).
pub type Projected<B, D> = dyn Fn(Arc<dyn RowSource>, Option<Format>, &D) -> Tensor<B, 2>;

/// How a shard holds its values.
pub struct Storage<'a, B: Backend> {
    /// A projection's matrix on a device.
    pub matrix: &'a Projected<B, B::Device>,
    /// The token table on one.
    pub table: &'a Stored<B, B::Device>,
    /// The dtype the products read their activations in; the stream is F32 either way.
    pub operand: DType,
    /// The block format in which the shards' parts of a sum cross, for a pass whose products pack
    /// them so as they are made (`burn_tt::packs_bfp8`: a chunk's). `None`, any other pass, and a
    /// backend without block storage: `operand`.
    pub parts: Option<BfpFormat>,
    /// The keys' and values' dtype.
    pub kv: DType,
}

/// The whole of `source` on `device`, in F32.
pub(in crate::glimmer) fn f32s<B: Backend>(
    source: &dyn RowSource,
    device: &B::Device,
) -> Tensor<B, 2> {
    let data = TensorData::new(crate::fp8::whole(source), source.shape());
    Tensor::from_data(data, (device, DType::F32))
}

/// The matrices a shard holds of a layer, and the checkpoint's side by side in each.
pub(super) const HELD: [(&str, &[&str]); 4] = [
    (
        "self_attn.qkvg",
        &[
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.gate_proj",
        ],
    ),
    ("self_attn.o_proj", &["self_attn.o_proj"]),
    ("mlp.gate_up", &["mlp.gate_proj", "mlp.up_proj"]),
    ("mlp.down_proj", &["mlp.down_proj"]),
];

/// `shard`'s part of layer `l`'s matrix `name` of [`HELD`], on its device. A shard has its
/// own heads and its own rows of the MLP: a projection to them is cut by its outputs, one from them by
/// its inputs.
pub(super) fn projection<B: Backend>(
    cfg: &GlimmerConfig,
    shard: ShardSpec,
    l: usize,
    name: &str,
    weights: &dyn Weights,
    storage: &Storage<'_, B>,
    device: &B::Device,
) -> Tensor<B, 2> {
    let d = cfg.head_dim;
    let q = shard.share(cfg.heads * d);
    let kv = shard.share(cfg.kv_heads * d);
    let ff = shard.share(cfg.ff);
    let (_, parts) = HELD.iter().find(|h| h.0 == name).expect("a layer's matrix");
    let parts = parts.iter().map(|part| {
        let outputs = match *part {
            "self_attn.q_proj" | "self_attn.gate_proj" => q.clone(),
            "self_attn.k_proj" | "self_attn.v_proj" => kv.clone(),
            "mlp.gate_proj" | "mlp.up_proj" => ff.clone(),
            _ => 0..cfg.hidden,
        };
        (format!("layers.{l}.{part}"), outputs)
    });
    let parts: Vec<_> = parts.collect();
    let parts: Vec<_> = parts.iter().map(|(p, o)| (p.as_str(), o.clone())).collect();
    let inputs = match name {
        "self_attn.o_proj" => q,
        "mlp.down_proj" => ff,
        _ => 0..cfg.hidden,
    };
    let format = weights.format(&format!("layers.{l}.{name}"));
    (storage.matrix)(weights.joined(&parts, inputs), format, device)
}
