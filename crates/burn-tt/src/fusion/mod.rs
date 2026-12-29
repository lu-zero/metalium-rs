//! Fusion runtime and backend implementation for Tenstorrent Blackhole.

pub mod chain;
pub(crate) mod custom;
pub mod dag;
pub mod eltwise;

mod execute;

use execute::{chain_runs, execute_chain, execute_dag, global, run_unfused};

use crate::{TtBackend, TtDevice, TtHandle};
use burn_backend::tensor::FloatTensor;
use burn_backend::DType;
use burn_fusion::{FusionBackend, FusionRuntime, NumOperations, OperationFuser, Optimization};
use burn_ir::TensorIr;
use chain::{ChainFuser, ChainMatch};
use dag::{DagFuser, DagMatch};
use eltwise::ElementWiseFuser;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Mutex;

/// Fused executions by optimization name (`NumOperations::name`): counted only when the fused
/// path runs, not when a scalar check sends the operations through unfused. `tt_chain_ops`
/// counts the ops an element-wise graph (`tt_chain`) ran as.
static FUSED: Mutex<Option<HashMap<&'static str, usize>>> = Mutex::new(None);

fn count(name: &'static str) {
    *FUSED
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get_or_insert_with(HashMap::new)
        .entry(name)
        .or_default() += 1;
}

/// Number of times the optimization named `name` (`tt_add_relu`, `tt_relu`, `tt_sigmoid`,
/// `tt_silu`, `tt_silu_mul`) has run fused.
pub fn fused_count(name: &str) -> usize {
    FUSED
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .and_then(|m| m.get(name).copied())
        .unwrap_or(0)
}

/// Every optimization that has run fused, by name, with its count, sorted by name.
pub fn fused_counts() -> Vec<(&'static str, usize)> {
    let mut all: Vec<_> = FUSED
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .map(|m| m.iter().map(|(&n, &c)| (n, c)).collect())
        .unwrap_or_default();
    all.sort();
    all
}

/// Number of times compound `AddRelu` has been executed by the fusion runtime.
pub fn fused_add_relu_count() -> usize {
    fused_count("tt_add_relu")
}

/// Number of times `Relu` has been executed by the fusion runtime.
pub fn fused_relu_count() -> usize {
    fused_count("tt_relu")
}

/// Reset fusion execution counters.
pub fn reset_fusion_counters() {
    *FUSED.lock().unwrap_or_else(|p| p.into_inner()) = None;
}

/// Resolve a fused float tensor primitive to an underlying device `TtTensor`.
pub fn resolve_float_tensor(
    tensor: &burn_fusion::FusionTensor<TtFusionRuntime>,
) -> crate::TtTensor {
    let client = burn_fusion::get_client::<TtBackend>(tensor.client.device());
    client.resolve_tensor_float::<TtBackend>(tensor.clone())
}

/// [`resolve_float_tensor`] for an int tensor: a trace's token and position inputs, made under
/// `Tt`, as the device tensors the trace reads.
#[doc(hidden)]
pub fn resolve_int_tensor(tensor: &burn_fusion::FusionTensor<TtFusionRuntime>) -> crate::TtTensor {
    let client = burn_fusion::get_client::<TtBackend>(tensor.client.device());
    client.resolve_tensor_int::<TtBackend>(tensor.clone())
}

/// A device tensor as a `Tt` tensor of this thread's stream: what came from outside the stream (the
/// other card's part of a sum, `crate::mesh_group::all_gather`), for the ops after it to read. The
/// inverse of [`resolve_float_tensor`].
#[doc(hidden)]
pub fn register_float_tensor(
    native: crate::TtTensor,
) -> burn_fusion::FusionTensor<TtFusionRuntime> {
    use burn_backend::TensorMetadata;
    let client = burn_fusion::get_client::<TtBackend>(&native.device);
    let (shape, dtype) = (native.shape(), native.dtype());
    let id = client.register_tensor_handle(crate::TtHandle::Tensor(native));
    burn_fusion::Client::change_client_float::<TtBackend>(
        burn_ir::TensorIr {
            id,
            shape,
            dtype,
            status: burn_ir::TensorStatus::ReadWrite,
        },
        client.clone(),
        client,
        burn_fusion::stream::StreamId::current(),
    )
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum TtOptimizationState {
    AddRelu {
        lhs: TensorIr,
        rhs: TensorIr,
        out: TensorIr,
        zeros: Vec<u64>,
        num_ops: usize,
    },
    Relu {
        input: TensorIr,
        out: TensorIr,
        zeros: Vec<u64>,
        num_ops: usize,
    },
    Chain(ChainMatch),
    Dag(DagMatch),
}

/// A fused pattern. `zeros` are the runtime scalars (relative ids) the match took to be `+0.0`:
/// the fuser sees every scalar as an id whose value is bound only at execution, so
/// [`Optimization::execute`] checks them and runs the original operations when one differs.
#[derive(Debug)]
pub enum TtOptimization {
    AddRelu {
        lhs: TensorIr,
        rhs: TensorIr,
        out: TensorIr,
        zeros: Vec<u64>,
        num_ops: usize,
    },
    Relu {
        input: TensorIr,
        out: TensorIr,
        zeros: Vec<u64>,
        num_ops: usize,
    },
    /// A [`chain`] pattern.
    Chain(ChainMatch),
    /// A [`dag`] graph of element-wise ops.
    Dag(DagMatch),
}

impl NumOperations for TtOptimization {
    fn len(&self) -> usize {
        match self {
            TtOptimization::AddRelu { num_ops, .. } => *num_ops,
            TtOptimization::Relu { num_ops, .. } => *num_ops,
            TtOptimization::Chain(m) => m.num_ops,
            TtOptimization::Dag(m) => m.num_ops,
        }
    }
    fn name(&self) -> &'static str {
        match self {
            TtOptimization::AddRelu { .. } => "tt_add_relu",
            TtOptimization::Relu { .. } => "tt_relu",
            TtOptimization::Chain(m) => m.kind.name(),
            TtOptimization::Dag(_) => "tt_chain",
        }
    }
}

impl Optimization<TtFusionRuntime> for TtOptimization {
    fn execute(
        &mut self,
        context: &mut burn_fusion::stream::Context<TtHandle>,
        execution: &burn_fusion::stream::OrderedExecution<TtFusionRuntime>,
    ) {
        let zeros = match &*self {
            TtOptimization::AddRelu { zeros, .. } | TtOptimization::Relu { zeros, .. } => zeros,
            TtOptimization::Chain(m) => {
                let scalars = &context.scalars;
                let bound = m.bind(|id| {
                    scalars
                        .get(&burn_fusion::stream::ScalarId { value: id })
                        .copied()
                });
                match bound {
                    Some(bound) if chain_runs(m, &bound, context) => {
                        execute_chain(m, &bound, context, execution)
                    }
                    _ => run_unfused(m.num_ops, context, execution),
                }
                return;
            }
            TtOptimization::Dag(m) => return execute_dag(m, context, execution),
        };
        let all_zero = zeros.iter().all(|&id| {
            matches!(
                context.scalars.get(&burn_fusion::stream::ScalarId { value: id }),
                Some(burn_ir::ScalarIr::Float(v)) if v.to_bits() == 0
            )
        });
        if !all_zero {
            // `relu(x)` is `mask_fill(x, x <= 0, 0)`; `thresholded_relu(x, alpha)` and
            // `mask_fill(x, x <= t, v)` have the same shape with other scalars.
            run_unfused(self.len(), context, execution);
            return;
        }
        match self {
            TtOptimization::AddRelu { lhs, rhs, out, .. } => {
                count("tt_add_relu");
                let lhs_global = global(context, lhs);
                let rhs_global = global(context, rhs);
                let out_global = global(context, out);

                let lhs_tensor = context.handles.get_float_tensor::<TtBackend>(&lhs_global);
                let rhs_tensor = context.handles.get_float_tensor::<TtBackend>(&rhs_global);

                let result = if lhs_tensor.storage_format() != crate::storage::StorageFormat::F32
                    || rhs_tensor.storage_format() != crate::storage::StorageFormat::F32
                {
                    let sum =
                        <TtBackend as burn_backend::ops::FloatTensorOps<TtBackend>>::float_add(
                            lhs_tensor, rhs_tensor,
                        );
                    <TtBackend as burn_backend::ops::ActivationOps<TtBackend>>::relu(sum)
                } else {
                    let _op = crate::report::enter("add_relu", true);
                    crate::ops::float::float_add_relu(lhs_tensor, rhs_tensor)
                };

                context
                    .handles
                    .register_float_tensor::<TtBackend>(&out_global.id, result);
            }
            TtOptimization::Chain(_) | TtOptimization::Dag(_) => {
                unreachable!("chains and graphs return above")
            }
            TtOptimization::Relu { input, out, .. } => {
                count("tt_relu");
                let in_global = global(context, input);
                let out_global = global(context, out);

                let in_tensor = context.handles.get_float_tensor::<TtBackend>(&in_global);
                let result =
                    <TtBackend as burn_backend::ops::ActivationOps<TtBackend>>::relu(in_tensor);

                context
                    .handles
                    .register_float_tensor::<TtBackend>(&out_global.id, result);
            }
        }
    }

    fn to_state(&self) -> TtOptimizationState {
        match self {
            TtOptimization::AddRelu {
                lhs,
                rhs,
                out,
                zeros,
                num_ops,
            } => TtOptimizationState::AddRelu {
                lhs: lhs.clone(),
                rhs: rhs.clone(),
                out: out.clone(),
                zeros: zeros.clone(),
                num_ops: *num_ops,
            },
            TtOptimization::Relu {
                input,
                out,
                zeros,
                num_ops,
            } => TtOptimizationState::Relu {
                input: input.clone(),
                out: out.clone(),
                zeros: zeros.clone(),
                num_ops: *num_ops,
            },
            TtOptimization::Chain(m) => TtOptimizationState::Chain(m.clone()),
            TtOptimization::Dag(m) => TtOptimizationState::Dag(m.clone()),
        }
    }

    fn from_state(_device: &TtDevice, state: TtOptimizationState) -> Self {
        match state {
            TtOptimizationState::AddRelu {
                lhs,
                rhs,
                out,
                zeros,
                num_ops,
            } => TtOptimization::AddRelu {
                lhs,
                rhs,
                out,
                zeros,
                num_ops,
            },
            TtOptimizationState::Relu {
                input,
                out,
                zeros,
                num_ops,
            } => TtOptimization::Relu {
                input,
                out,
                zeros,
                num_ops,
            },
            TtOptimizationState::Chain(m) => TtOptimization::Chain(m),
            TtOptimizationState::Dag(m) => TtOptimization::Dag(m),
        }
    }
}

/// Whether element-wise graphs reach past one shape ([`dag`], G2.2): on,
/// `TT_CHAIN_REACH=0` off (G2.1's graphs; an A/B in one build).
pub(crate) fn chain_reach() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TT_CHAIN_REACH").map_or(true, |v| v != "0"))
}

/// Whether element-wise graphs fuse ([`dag`]): on, `TT_CHAIN_FUSION=0` off (an A/B in one build).
fn chain_fusion() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TT_CHAIN_FUSION").map_or(true, |v| v != "0"))
}

#[derive(Debug)]
pub struct TtFusionRuntime;

impl FusionRuntime for TtFusionRuntime {
    type OptimizationState = TtOptimizationState;
    type Optimization = TtOptimization;
    type FusionHandle = TtHandle;
    type FusionDevice = TtDevice;

    fn fusers(_device: TtDevice) -> Vec<Box<dyn OperationFuser<Self::Optimization>>> {
        let mut fusers: Vec<Box<dyn OperationFuser<Self::Optimization>>> = vec![
            Box::new(ElementWiseFuser::default()),
            Box::new(ChainFuser::new(&chain::SILU_MUL)),
            Box::new(ChainFuser::new(&chain::RMS_NORM)),
            Box::new(ChainFuser::new(&chain::MUL_ADD)),
            Box::new(ChainFuser::new(&chain::L2_CLIP)),
            Box::new(ChainFuser::new(&chain::SOFTMAX)),
            Box::new(ChainFuser::new(&chain::SCALED_SOFTMAX)),
            Box::new(ChainFuser::new(&chain::PICK_NORMALIZE)),
            Box::new(ChainFuser::new(&chain::PICK_RENORMALIZE)),
            Box::new(ChainFuser::new(&chain::SUM_PRODUCTS)),
        ];
        if chain_fusion() {
            fusers.push(Box::new(DagFuser::default()));
        }
        fusers
    }
}

impl FusionBackend for TtBackend {
    type FusionRuntime = TtFusionRuntime;
    type FullPrecisionBackend = TtBackend;

    fn cast_float(tensor: FloatTensor<Self>, dtype: DType) -> Self::Handle {
        TtHandle::Tensor(crate::ops::cast_native(tensor, dtype))
    }
}
