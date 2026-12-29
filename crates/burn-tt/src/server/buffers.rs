//! [`DramBuffers`]: the tensors an engine keeps on the device, by number.

mod attention;
mod eltwise;
mod halves;
mod matmul;
mod moe;
mod reduce;
mod rows;
mod snapshot;
mod trace;
mod transfer;

pub use snapshot::EngineSnapshot;

use std::collections::HashMap;

use crate::error::TtError;
use crate::server::BufferId;
#[cfg(doc)]
use crate::server::KmdEngine;
use tt_kernels::matrix_eltwise::ElementwiseMode;
use tt_kernels::session::Session;

/// The device-resident tensors of one engine: a [`Session`]'s `DramTensor`s by
/// id. The engines built on a `Session` -- [`KmdEngine`], and the simulator's in
/// `tt-tests` -- forward their DRAM methods here.
#[derive(Default)]
pub struct DramBuffers {
    elementwise: ElementwiseMode,
    next: BufferId,
    live: HashMap<BufferId, tt_kernels::tensor::DramTensor>,
    bf16: HashMap<BufferId, tt_kernels::bf16::Bf16Tensor>,
    next_trace: u64,
    traces: HashMap<u64, tt_kernels::trace::TraceId>,
    /// The profile mode's names for traces, by the session's trace number
    /// ([`DramBuffers::set_trace_name`]), kept after a trace is released.
    trace_names: std::collections::BTreeMap<u64, String>,
    /// While the profile mode is on: each replay's input write, replay and output read, by the
    /// session's trace number.
    replay_times: Option<std::collections::BTreeMap<u64, Vec<[std::time::Duration; 4]>>>,
    /// Row-parallel weights held as two `K` row blocks (`TT_ROW_PARALLEL=halves`, the Megatron
    /// layout's one-card oracle: [`DramBuffers::place_split`]): each weight's id and its halves'.
    halves: HashMap<BufferId, [BufferId; 2]>,
    /// Route tables' constants by shape (`Session::route_plan`): uploaded the first time
    /// a chunk of that shape routes, kept for the traces that read them.
    route_plans: HashMap<tt_kernels::route::RouteShape, tt_kernels::route::RoutePlan>,
}

impl DramBuffers {
    /// Configure before attachment. There is no setter on an attached engine.
    pub fn with_elementwise_mode(mut self, mode: ElementwiseMode) -> Self {
        self.elementwise = mode;
        self
    }

    pub fn elementwise_mode(&self) -> ElementwiseMode {
        self.elementwise
    }

    pub(crate) fn insert_bf16(
        &mut self,
        t: tt_kernels::bf16::Bf16Tensor,
    ) -> (BufferId, [usize; 2]) {
        let dims = [t.rows, t.cols];
        self.next += 1;
        self.bf16.insert(self.next, t);
        (self.next, dims)
    }

    pub fn free<T: tt_device::Transport>(&mut self, s: &mut Session<T>, id: BufferId) {
        if let Some(h) = self.halves.remove(&id) {
            self.free(s, h[0]);
            self.free(s, h[1]);
        }
        if let Some(t) = self.live.remove(&id) {
            let _ = s.free(t);
        }
        if let Some(t) = self.bf16.remove(&id) {
            let _ = s.free_bf16(t);
        }
    }

    /// The newest buffer's number: what is made from here on has a greater one
    /// ([`DramBuffers::free_since`]).
    pub(crate) fn newest(&self) -> BufferId {
        self.next
    }

    /// Free every buffer made after `newest` was the newest: what an op that failed had made.
    pub(crate) fn free_since<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        newest: BufferId,
    ) {
        for id in newest + 1..=self.next {
            self.free(s, id);
        }
    }

    /// `t` under a new id: a BF16 tensor among the BF16 buffers, every other in the live map.
    pub(crate) fn insert_any(
        &mut self,
        t: tt_kernels::tensor::DramTensor,
    ) -> (BufferId, [usize; 2]) {
        match t.as_bf16() {
            Some(bf16) => self.insert_bf16(bf16),
            None => self.insert(t),
        }
    }

    pub(crate) fn insert(&mut self, t: tt_kernels::tensor::DramTensor) -> (BufferId, [usize; 2]) {
        let dims = [t.rows, t.cols];
        self.next += 1;
        self.live.insert(self.next, t);
        (self.next, dims)
    }

    /// How many are live.
    pub fn len(&self) -> usize {
        self.live.len() + self.bf16.len()
    }

    pub fn is_empty(&self) -> bool {
        self.live.is_empty() && self.bf16.is_empty()
    }

    pub(crate) fn get(&self, id: BufferId) -> Result<&tt_kernels::tensor::DramTensor, TtError> {
        if self.halves.contains_key(&id) {
            return Err(self.halves_refused(id));
        }
        self.live
            .get(&id)
            .ok_or_else(|| TtError::Device(format!("no device buffer {id}")))
    }

    /// A product's operand: a buffer of the live map, or a BF16 one as a packed tensor (the same
    /// allocation; its padding unknown, which the product repairs where `K` reaches it).
    pub(crate) fn operand(&self, id: BufferId) -> Result<tt_kernels::tensor::DramTensor, TtError> {
        if let Some(t) = self.bf16.get(&id) {
            return Ok(tt_kernels::tensor::DramTensor::from_bf16(
                t.clone(),
                tt_kernels::tensor::Pad::Undefined,
            ));
        }
        Ok(self.get(id)?.clone())
    }

    /// Whether `id` is a BF16 buffer (`Elem`'s half dtype, not a stored weight).
    pub fn is_bf16(&self, id: BufferId) -> bool {
        self.bf16.contains_key(&id)
    }

    /// A buffer stored BFP, as the BFP ops take it (the same allocation).
    fn bfp(&self, id: BufferId) -> Result<tt_kernels::bfp::BfpTensor, TtError> {
        self.get(id)?
            .as_bfp()
            .ok_or_else(|| TtError::Device(format!("no BFP buffer {id}")))
    }

    fn is_bfp(&self, id: BufferId) -> bool {
        self.bfp(id).is_ok()
    }
}
