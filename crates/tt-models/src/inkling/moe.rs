//! The mixture of experts: its modules, the router and the experts' products.

use burn::module::{Module, Param};
use burn::nn::Linear;
use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::Tensor;

use super::config::InklingConfig;
use super::expert_bank::ExpertBank;
use super::primitives::softcap;
#[cfg(doc)]
use super::Inkling;
use crate::moe::Routing;

/// The MoE's router and, on the card, its experts as dense matrices
/// ([`Inkling::with_dense_experts`]), in chunks of [`InklingConfig::expert_chunk`] experts.
#[derive(Module, Debug)]
pub struct Moe<B: Backend> {
    pub(super) gate: Linear<B>,
    /// The selection bias (`e_score_correction_bias`): it chooses experts, it does not weight them.
    pub(super) gate_bias: Param<Tensor<B, 1>>,
    pub(super) dense: Vec<DenseChunk<B>>,
}

/// A chunk of experts as three dense matrices ([`crate::moe::DenseExperts`]). One chunk holds every
/// expert ([`InklingConfig::expert_chunk`]): a routed product reads any expert's block of it. Its
/// dense products are the routed form's reference, eager: one over all 128 of Inkling 2 Mini's
/// experts in a trace filled a unit's program cache with two layers (card 1, 2026-11-25).
pub use crate::moe::DenseExperts as DenseChunk;

// ---------------------------------------------------------------------------------------------
// The MoE.

/// The routing of `x` (`[t, hidden]`): [`crate::moe::sigmoid_routing`] with this layer's router
/// (`mlp.gate`, F32), its selection bias, `top_k` and `route_scale`.
/// The model code's section on `device` for the ops queued until it is dropped
/// ([`burn_tt::profile::section`], `TT_SECTIONS=1`; nothing otherwise).
pub(super) fn section<B: Backend>(
    device: &B::Device,
    name: &'static str,
) -> burn_tt::profile::Section {
    burn_tt::profile::section::<B>(device, name)
}

pub fn route<B: Backend>(cfg: &InklingConfig, moe: &Moe<B>, x: Tensor<B, 2>) -> Routing<B> {
    crate::moe::sigmoid_routing(
        x,
        moe.gate.weight.val(),
        moe.gate_bias.val(),
        cfg.top_k,
        cfg.route_scale,
    )
}

/// Whether [`moe_experts`] takes the routed form on the card; on unless turned off.
static ROUTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Turn the routed form off (or back on), process-wide: off, the card computes every expert (the
/// dense form). For gates' comparisons. Dev-facing.
#[doc(hidden)]
pub fn set_routed_experts(on: bool) {
    ROUTED.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// The MoE's output `[t, hidden]` for `x` (`[t, hidden]`, normed) and its routing (each token's
/// experts and their weights, [`route`]'s). One arithmetic for both forms of the experts:
/// `sum_e (w_e act_e) @ down_e`, `act_e = softcap(x gate_e, 4) sigmoid(x gate_e) softcap(x up_e, 25)`,
/// the sum the product's over the chosen experts' rows in ascending expert order (a zero-weighted
/// expert adds exact zeros).
///
/// - **Dense** ([`Moe`]'s three matrices, the card): every expert computed, two products of width
///   `experts expert_ff` and one of depth `experts expert_ff`.
/// - **From the bank** (the host): expert by expert, each routed expert's tokens through its own
///   three products, the contributions added in ascending expert order: the same sum, apart from
///   where its roundings fall. Reads the weights back: for a backend whose tensors are on the host.
///
/// The dense form and the bank take the weights as `[t, experts]` ([`Routing::dense`]); the routed
/// form takes the ids and their weights as they are.
pub fn moe_experts<B: Backend>(
    cfg: &InklingConfig,
    moe: &Moe<B>,
    bank: Option<(&ExpertBank, usize)>,
    x: Tensor<B, 2>,
    routing: &Routing<B>,
) -> Tensor<B, 2> {
    let ff = cfg.expert_ff;
    let act = |g: Tensor<B, 2>, u: Tensor<B, 2>| {
        softcap(g.clone(), cfg.gate_softcap) * sigmoid(g) * softcap(u, cfg.up_softcap)
    };
    // The routed form: each token's products read only its experts' blocks of the whole matrices,
    // chosen on the card -- the dense form's arithmetic over the chosen blocks, bit for bit.
    if moe.dense.len() == 1 && ROUTED.load(std::sync::atomic::Ordering::Relaxed) {
        if let Some(y) =
            crate::moe::routed_experts(cfg.layout(), &moe.dense[0], x.clone(), routing, &act)
        {
            return y;
        }
    }
    if !moe.dense.is_empty() {
        return crate::moe::dense_experts(cfg.layout(), &moe.dense, x, routing, &act);
    }
    let (bank, layer) = bank.expect("the experts: dense on the module, or a bank");
    crate::moe::bank_experts(x, routing, ff, &|j| bank.expert(layer, j), &act)
}
