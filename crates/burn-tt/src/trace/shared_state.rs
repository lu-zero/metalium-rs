//! [`SharedStateTraces`]: traces of one step at several shapes that carry the same state.

use burn_backend::TensorMetadata;

use super::inference::{kept_plan_name, TracedInference};
use crate::error::TtError;
use crate::server::{self, BufferId};
use crate::tensor::TtTensor;
use crate::TtDevice;

/// Traces of one step at several shapes that carry the same state: a decoder's
/// prefill chunks of several sizes and its one-token step, all reading and writing
/// one key/value cache. Each trace has a key (a chunk length, say) of the caller's
/// type `K`.
///
/// Every capture is handed the same state tensors and returns the state it computed
/// from them, which its replays copy back over them on the card
/// ([`TracedInference::capture_with_state`]): so whichever trace runs, the next one
/// reads what it left, and the order in which they were captured does not matter. A
/// step must read the state it is given and nothing another capture made (a
/// tensor that held one capture's result is that trace's scratch, rewritten by its
/// replays and by no other trace's).
///
/// Two things to know:
/// - A capture runs its step once, so it writes the state. A model whose state is a
///   cache must not rely on what the cache held before a capture.
/// - Each trace's programs must fit a unit's program cache (240 KiB of L1) alone; the set need
///   not fit together, since a replay puts back what another trace's programs took the room of
///   (`tt_kernels::program_cache`, paged at a switch between traces). A capture that does not
///   fit alone fails the attachment for good (its error is sticky). Measure the set with
///   [`SharedStateTraces::footprint`].
#[derive(Debug)]
pub struct SharedStateTraces<K: Ord + Copy + std::fmt::Debug = usize> {
    device: TtDevice,
    state: Vec<TtTensor>,
    traces: std::collections::BTreeMap<K, TracedInference>,
    /// [`SharedStateTraces::set_plan_scope`].
    plan_scope: u64,
    /// [`SharedStateTraces::set_plan_name`].
    plan_name: Option<String>,
}

impl<K: Ord + Copy + std::fmt::Debug> SharedStateTraces<K> {
    /// A set over `state`: tensors on one device, each holding its own buffer (not a
    /// view), resident there.
    pub fn new(state: Vec<TtTensor>) -> Result<Self, TtError> {
        let Some(first) = state.first() else {
            return Err(TtError::Device(
                "shared-state traces need at least one state tensor".into(),
            ));
        };
        let device = first.device;
        for t in &state {
            if t.device != device {
                return Err(TtError::Device(
                    "shared state must belong to one device".into(),
                ));
            }
            if !t.is_storable() || t.storage_format() != crate::storage::StorageFormat::F32 {
                return Err(TtError::Device(
                    "shared state must be storable, unpacked tensors".into(),
                ));
            }
            t.ensure_resident();
            let d = t.to_dram();
            if d.transposed || d.buffer.parent.is_some() {
                return Err(TtError::Device(
                    "shared state must own its buffers: not a transposed or row view".into(),
                ));
            }
        }
        Ok(Self {
            device,
            state,
            traces: Default::default(),
            plan_scope: 0,
            plan_name: None,
        })
    }

    /// The steps `traces`, put back from a snapshot (`crate::snapshot`) with the state they were
    /// captured over.
    pub fn with_traces(
        mut self,
        traces: impl IntoIterator<Item = (K, TracedInference)>,
    ) -> Result<Self, TtError> {
        for (key, trace) in traces {
            if trace.device != self.device {
                return Err(TtError::Device(format!(
                    "the trace of {key:?} is on another device than its state"
                )));
            }
            self.traces.insert(key, trace);
        }
        Ok(self)
    }

    /// Every step captured and its trace, in the order of their keys.
    pub fn traces(&self) -> impl Iterator<Item = (&K, &TracedInference)> {
        self.traces.iter()
    }

    /// Name what the steps belong to (a model), for the residency plans the device keeps for them:
    /// a plan is reused only by a step of the same key, scope and input and state shapes
    /// (`docs/guide/l1-residency.md`). Two sets of steps that could share a key and
    /// shapes, two models on one device, keep apart by scope. A plan reused by another graph is
    /// refused by the device before any op the graph differs at, and planned again; giving the
    /// scope spares that.
    pub fn set_plan_scope(&mut self, scope: u64) {
        self.plan_scope = scope;
    }

    /// Keep these steps' residency plans for later processes, and capture under an earlier one's
    /// where there is one: a restart then runs each step's capture once, not twice
    /// (`tt_kernels::plan_store`). `name` says whose steps they are, the same in every process: the
    /// model's code and which part of it. With it go the step's key, the contract and every input's
    /// and state's shape and dtype. Two graphs of one name cost each other a refused capture, never
    /// a result.
    pub fn set_plan_name(&mut self, name: impl Into<String>) {
        self.plan_name = Some(name.into());
    }

    /// The state every trace reads and writes back, in the order given to [`Self::new`].
    pub fn state(&self) -> &[TtTensor] {
        &self.state
    }

    /// Overwrite the state with `values`, one for each state tensor in its order, of its shape and
    /// dtype, copied on the card into the state's own buffers (what every later replay reads): a
    /// batch of sequences' caches, each prefilled on its own, put in place before the batch's steps
    /// (`tt_models::batched`). Each value owns its buffer (not a view or a transposed one).
    pub fn write_state(&self, values: &[TtTensor]) -> Result<(), TtError> {
        if values.len() != self.state.len() {
            return Err(TtError::Device(format!(
                "{} values for {} state tensors",
                values.len(),
                self.state.len()
            )));
        }
        let pairs = values.iter().zip(&self.state).enumerate();
        let pairs = pairs.map(|(i, (value, state))| {
            let [from, to] = self.owned_alike(i, value, state)?;
            Ok((from, to))
        });
        server::copy_all_into(self.device, pairs.collect::<Result<_, TtError>>()?)
    }

    /// Copy the state tensors `which` (indices in the state's order) into `copies`, one of each one's
    /// shape and dtype, on the card: what [`Self::restore_state`] puts back.
    pub fn save_state(&self, which: &[usize], copies: &[TtTensor]) -> Result<(), TtError> {
        let pairs = self.chosen(which, copies)?.map(|(i, copy, state)| {
            let [copy, state] = self.owned_alike(i, copy, state)?;
            Ok((state, copy))
        });
        server::copy_all_into(self.device, pairs.collect::<Result<_, TtError>>()?)
    }

    /// Overwrite the state tensors `which` with the `copies` [`Self::save_state`] made of them, in
    /// place: every later replay reads them.
    pub fn restore_state(&self, which: &[usize], copies: &[TtTensor]) -> Result<(), TtError> {
        let pairs = self.chosen(which, copies)?.map(|(i, copy, state)| {
            let [copy, state] = self.owned_alike(i, copy, state)?;
            Ok((copy, state))
        });
        server::copy_all_into(self.device, pairs.collect::<Result<_, TtError>>()?)
    }

    /// Each of the state tensors `which`, with its index and its copy.
    fn chosen<'a>(
        &'a self,
        which: &'a [usize],
        copies: &'a [TtTensor],
    ) -> Result<impl Iterator<Item = (usize, &'a TtTensor, &'a TtTensor)>, TtError> {
        if which.len() != copies.len() || which.iter().any(|&i| i >= self.state.len()) {
            return Err(TtError::Device(format!(
                "{} copies for the state tensors {which:?} of {}",
                copies.len(),
                self.state.len()
            )));
        }
        let each = which.iter().zip(copies);
        Ok(each.map(|(&i, copy)| (i, copy, &self.state[i])))
    }

    /// The buffers of `value` and of `state`, state tensor `i`: alike, on this set's device, and
    /// `value` owning its own.
    fn owned_alike(
        &self,
        i: usize,
        value: &TtTensor,
        state: &TtTensor,
    ) -> Result<[server::BufferId; 2], TtError> {
        if value.device != self.device
            || value.shape() != state.shape()
            || value.dtype() != state.dtype()
            || !value.is_storable()
            || value.storage_format() != state.storage_format()
        {
            return Err(TtError::Device(format!(
                "state value {i}: {:?} {:?} on {:?} for a state of {:?} {:?}",
                value.shape(),
                value.dtype(),
                value.device,
                state.shape(),
                state.dtype()
            )));
        }
        value.ensure_resident();
        let d = value.to_dram();
        if d.transposed || d.buffer.parent.is_some() {
            return Err(TtError::Device(format!(
                "state value {i} must own its buffer: not a transposed or row view"
            )));
        }
        Ok([d.buffer.id, state.to_dram().buffer.id])
    }

    /// `rows` rows of state tensor `i`'s matrix (its dimensions but the last, in order), from row `at`
    /// on, copied on the card to or from `page` at row `page_at`: whole tile rows, of its columns,
    /// dtype and storage. `out`: from the state. Every other row of both is left as it is.
    pub fn copy_state_rows(
        &self,
        i: usize,
        at: usize,
        page: &TtTensor,
        page_at: usize,
        rows: usize,
        out: bool,
    ) -> Result<(), TtError> {
        let state = self
            .state
            .get(i)
            .ok_or_else(|| TtError::Device(format!("no state tensor {i}")))?;
        page.ensure_resident();
        let (p, s) = (page.to_dram(), state.to_dram());
        if page.device != self.device
            || page.dtype() != state.dtype()
            || !page.is_storable()
            || page.storage_format() != state.storage_format()
            || p.transposed
            || s.transposed
            || p.buffer.cols != s.buffer.cols
            || [at, page_at, rows].iter().any(|r| r % 32 != 0)
            || rows == 0
            || at + rows > s.buffer.rows
            || page_at + rows > p.buffer.rows
        {
            return Err(TtError::Device(format!(
                "{rows} rows of state {i} from {at} ({:?} {:?}) and of a page from {page_at} ({:?} {:?})",
                state.shape(),
                state.dtype(),
                page.shape(),
                page.dtype()
            )));
        }
        let (state_rows, _) = server::slice_rows(self.device, s.buffer.id, at, rows);
        let (page_rows, _) = server::slice_rows(self.device, p.buffer.id, page_at, rows);
        let copied = match out {
            true => server::copy_into(self.device, state_rows, page_rows),
            false => server::copy_into(self.device, page_rows, state_rows),
        };
        server::free(self.device, state_rows);
        server::free(self.device, page_rows);
        // What is kept on the host from what was written is stale.
        server::written_in_place(if out { p.buffer.id } else { s.buffer.id });
        copied
    }

    /// `rows` rows of state tensor `i`'s matrix from row `at` on, as [`Self::copy_state_rows`] names them,
    /// for [`crate::rows_to_host`] and back.
    pub fn state_rows(&self, i: usize, at: usize, rows: usize) -> Result<crate::TileRows, TtError> {
        let state = self
            .state
            .get(i)
            .ok_or_else(|| TtError::Device(format!("no state tensor {i}")))?;
        crate::TileRows::of(state, at, rows)
    }

    /// Overwrite block `index` of each state tensor along its first dimension with `values`, one
    /// for each state tensor in its order: of its shape with a first dimension of 1, its dtype and
    /// its storage. Each value is copied on the card into a row view of the state's own buffer,
    /// and every other block is left as it is.
    ///
    /// A batch's sequence put in its slot of the batch's cache after its prefill
    /// (`tt_models::batched`): the copy moves only the sequence's block. A block of whole tile
    /// rows of the state's matrix is a tile copy into a row view of it; any other (a cache of
    /// fewer positions than a tile row) is the in-place row scatter of a decode step's cache
    /// write (`Session::scatter_rows_into`), its rows' indices uploaded. Each value must own its
    /// buffer (not a view or a transposed one).
    pub fn write_state_block(&self, index: usize, values: &[TtTensor]) -> Result<(), TtError> {
        self.move_state_block(index, values, true)
    }

    /// [`Self::write_state_block`]'s reverse: `values` overwritten with block `index` of the state,
    /// which is left as it is. Only of a block of whole tile rows.
    pub fn read_state_block(&self, index: usize, values: &[TtTensor]) -> Result<(), TtError> {
        self.move_state_block(index, values, false)
    }

    fn move_state_block(
        &self,
        index: usize,
        values: &[TtTensor],
        write: bool,
    ) -> Result<(), TtError> {
        if values.len() != self.state.len() {
            return Err(TtError::Device(format!(
                "{} values for {} state tensors",
                values.len(),
                self.state.len()
            )));
        }
        // One op for all of them: by itself each costs the host a list a unit.
        let (mut pairs, mut views) = (Vec::new(), Vec::new());
        let asked = self.block_pairs(index, values, write, &mut pairs, &mut views);
        let copied = asked.and_then(|()| server::copy_all_into(self.device, pairs));
        for view in views {
            server::free(self.device, view);
        }
        copied
    }

    /// The copies of [`Self::move_state_block`] and the views of the state they name; a block that is not
    /// whole tile rows is written here.
    fn block_pairs(
        &self,
        index: usize,
        values: &[TtTensor],
        write: bool,
        pairs: &mut Vec<(BufferId, BufferId)>,
        views: &mut Vec<BufferId>,
    ) -> Result<(), TtError> {
        for (i, (value, state)) in values.iter().zip(&self.state).enumerate() {
            let (vs, ss) = (value.shape().to_vec(), state.shape().to_vec());
            let blocks = ss.first().copied().unwrap_or(0);
            if value.device != self.device
                || vs.len() != ss.len()
                || vs.first() != Some(&1)
                || vs[1..] != ss[1..]
                || index >= blocks
                || value.dtype() != state.dtype()
                || !value.is_storable()
                || value.storage_format() != state.storage_format()
            {
                return Err(TtError::Device(format!(
                    "state value {i}: {vs:?} {:?} on {:?} for block {index} of a state of {ss:?} {:?}",
                    value.dtype(),
                    value.device,
                    state.dtype()
                )));
            }
            value.ensure_resident();
            let (d, s) = (value.to_dram(), state.to_dram());
            if d.transposed || d.buffer.parent.is_some() {
                return Err(TtError::Device(format!(
                    "state value {i} must own its buffer: not a transposed or row view"
                )));
            }
            let (rows, cols) = (d.buffer.rows, d.buffer.cols);
            if s.transposed || s.buffer.rows != blocks * rows || s.buffer.cols != cols {
                return Err(TtError::Device(format!(
                    "state {i}: a block of {rows} x {cols} for a matrix of {} x {} in {blocks} blocks",
                    s.buffer.rows, s.buffer.cols
                )));
            }
            if rows % 32 == 0 {
                let (view, _) = server::slice_rows(self.device, s.buffer.id, index * rows, rows);
                views.push(view);
                pairs.push(match write {
                    true => (d.buffer.id, view),
                    false => (view, d.buffer.id),
                });
                if write {
                    // What is kept on the host from the state (a plain transpose, derived tensors)
                    // is stale: the view's write is its parent's.
                    server::written_in_place(s.buffer.id);
                }
            } else if !write {
                return Err(TtError::Device(format!(
                    "state {i}: a block of {rows} rows read back, not whole tile rows"
                )));
            } else {
                let at: Vec<i32> = (index * rows..(index + 1) * rows)
                    .map(|r| r as i32)
                    .collect();
                let indices = crate::ops::int::int_from_data(
                    burn_backend::TensorData::new(at, [rows, 1]),
                    &self.device,
                );
                let indices = crate::ops::plain_dram(&indices);
                let values = server::BlockArg {
                    id: d.buffer.id,
                    at: [0, 0],
                    dims: [rows, cols],
                };
                server::write_state_rows(self.device, s.buffer.id, indices.buffer.id, values)?;
            }
        }
        Ok(())
    }

    /// Capture the step keyed `key` over `inputs`: `f` reads [`Self::state`] and returns
    /// the outputs and the new state, one tensor for each state tensor in its order and of
    /// its shape and dtype. Returns the capture's own outputs (its first run).
    ///
    /// Where the device plans captures for L1 residency (`crate::set_residency`), `f` runs twice
    /// ([`TracedInference::capture_donating_planned`]): a step that writes its state, not one
    /// that accumulates into it. Once a capture of the same key over inputs and state of the same
    /// shapes has been planned on the device, `f` runs once, under that plan.
    pub fn capture(
        &mut self,
        key: K,
        inputs: &[&TtTensor],
        mut f: impl FnMut() -> (Vec<TtTensor>, Vec<TtTensor>),
    ) -> Result<Vec<server::OutputPayload>, TtError> {
        if self.traces.contains_key(&key) {
            return Err(TtError::Device(format!(
                "a trace keyed {key:?} is already in the set"
            )));
        }
        let state = self.state.clone();
        let mut mismatch = None;
        let donated: Vec<&TtTensor> = self.state.iter().collect();
        // The graph's name for its residency plan: the step's key and what it reads.
        let plan_key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            // The contract too: a plan made under one is never applied to a graph built under
            // the other, whose ops may differ.
            let numerics = crate::numerics(self.device)?;
            (self.plan_scope, format!("{key:?}"), numerics).hash(&mut h);
            for t in inputs.iter().copied().chain(&self.state) {
                (t.shape(), format!("{:?}", t.dtype())).hash(&mut h);
            }
            h.finish()
        };
        if let Some(name) = &self.plan_name {
            let tensors = inputs.iter().copied().chain(&self.state);
            let named = kept_plan_name(name, &key, crate::numerics(self.device)?, tensors);
            server::run(self.device, move |e, _| e.keep_plan_as(plan_key, &named))?;
        }
        let held: Vec<K> = self.traces.keys().copied().collect();
        let (trace, first) =
            TracedInference::capture_donating_planned(inputs, &donated, plan_key, || {
                let (outs, new) = f();
                if new.len() != state.len() {
                    mismatch = Some(format!(
                        "the step returned {} state tensors for {}",
                        new.len(),
                        state.len()
                    ));
                } else if let Some(i) = (0..new.len()).find(|&i| {
                    new[i].shape() != state[i].shape() || new[i].dtype() != state[i].dtype()
                }) {
                    mismatch = Some(format!(
                        "new state {i} is {:?} {:?}, the state {:?} {:?}",
                        new[i].shape(),
                        new[i].dtype(),
                        state[i].shape(),
                        state[i].dtype()
                    ));
                }
                if mismatch.is_some() {
                    // Nothing written back: the trace is dropped below.
                    return (outs, Vec::new());
                }
                (outs, new.into_iter().zip(state.iter().cloned()).collect())
            })
            // Which trace failed, and which hold the program cache beside it.
            .map_err(|cause| TtError::Op {
                what: format!("the capture of {key:?} beside the traces {held:?}"),
                device: self.device,
                cause: std::sync::Arc::new(cause),
            })?;
        if let Some(why) = mismatch {
            drop(trace);
            return Err(TtError::Device(why));
        }
        trace.set_name(format!("{key:?}"));
        self.traces.insert(key, trace);
        Ok(first)
    }

    /// Take the trace keyed `key` out of the set (dropped, it is released).
    pub fn remove(&mut self, key: K) -> Option<TracedInference> {
        self.traces.remove(&key)
    }

    /// The trace keyed `key`.
    pub fn get(&self, key: K) -> Option<&TracedInference> {
        self.traces.get(&key)
    }

    /// The keys captured, ascending.
    pub fn keys(&self) -> Vec<K> {
        self.traces.keys().copied().collect()
    }

    /// What the set costs each unit ([`TracedInference::footprint`], per trace).
    pub fn footprint(&self) -> Result<SetFootprint<K>, TtError> {
        let mut traces = Vec::with_capacity(self.traces.len());
        for (&key, t) in &self.traces {
            traces.push((key, t.footprint()?));
        }
        Ok(SetFootprint { traces })
    }

    /// The device the set runs on.
    pub fn device(&self) -> TtDevice {
        self.device
    }
}

/// What a [`SharedStateTraces`] costs: each trace's per-unit footprint, by key.
#[derive(Clone, Debug)]
pub struct SetFootprint<K = usize> {
    pub traces: Vec<(K, Vec<Option<tt_kernels::trace::UnitFootprint>>)>,
}

impl<K> SetFootprint<K> {
    /// The most program-cache bytes every live trace holds on any one unit, and that
    /// cache's size: the bound on how many traces fit together.
    pub fn cache_held_bytes(&self) -> (u64, u64) {
        self.units()
            .map(|u| (u.cache_held_bytes, u.cache_bytes))
            .max()
            .unwrap_or_default()
    }

    /// The GDDR bytes of every trace's streams and sections, on every unit.
    pub fn gddr_bytes(&self) -> u64 {
        self.units().map(|u| u.gddr_bytes).sum()
    }

    fn units(&self) -> impl Iterator<Item = &tt_kernels::trace::UnitFootprint> {
        self.traces.iter().flat_map(|(_, u)| u.iter().flatten())
    }
}
