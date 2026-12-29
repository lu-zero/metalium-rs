//! [`GroupStateTraces`]: a group's traces at several shapes over one state.

use std::sync::Arc;

use burn_backend::TensorMetadata;

use super::trace::GroupTrace;
use super::{Begin, Members};
use crate::error::TtError;
use crate::server::{self, OutputPayload};
use crate::{TtDevice, TtTensor};

/// Traces over a group's cards that share one state on each, written back in place by every replay:
/// [`crate::SharedStateTraces`] of a group. A step that exchanges between its cards is one trace of
/// them all ([`GroupTrace`]), and the state its replays read is each card's own.
pub struct GroupStateTraces<K: Ord + Copy + std::fmt::Debug> {
    on: Members,
    state: Vec<Vec<TtTensor>>,
    /// Each card's state as a set of its own, without traces.
    own: Vec<crate::SharedStateTraces<K>>,
    traces: std::collections::BTreeMap<K, GroupTrace>,
    /// [`GroupStateTraces::set_plan_name`].
    plan_name: Option<String>,
}

/// Each card's outputs, and each card's new state in the order of its state.
pub type GroupStep = (Vec<Vec<TtTensor>>, Vec<Vec<TtTensor>>);

impl<K: Ord + Copy + std::fmt::Debug> GroupStateTraces<K> {
    /// A set over `devices`, all the cards of a mesh or some, and each card's state, `state[c]` card
    /// `c`'s, each tensor resident and owning its buffer.
    pub fn new(
        devices: impl Into<Vec<TtDevice>>,
        state: impl Into<Vec<Vec<TtTensor>>>,
    ) -> Result<Self, TtError> {
        let (devices, state) = (devices.into(), state.into());
        if state.len() != devices.len() {
            return Err(TtError::Device(format!(
                "the state of {} cards for a set over {}",
                state.len(),
                devices.len()
            )));
        }
        let mut each = Vec::with_capacity(state.len());
        for (c, state) in state.iter().enumerate() {
            // The checks of a card's own set, which this one's state must pass as well.
            let own = crate::SharedStateTraces::<K>::new(state.clone())?;
            if own.device() != devices[c] {
                return Err(TtError::Device(format!(
                    "card {c}'s state on {}, not {}",
                    own.device(),
                    devices[c]
                )));
            }
            each.push(own);
        }
        Ok(Self {
            on: Members::of(&devices, "a group's traces")?,
            state,
            own: each,
            traces: Default::default(),
            plan_name: None,
        })
    }

    pub fn state(&self) -> &[Vec<TtTensor>] {
        &self.state
    }

    /// Card `c`'s state as a set of that card alone, which has none of the traces: to copy parts of it
    /// (`crate::SharedStateTraces::save_state`).
    pub fn card(&self, c: usize) -> &crate::SharedStateTraces<K> {
        &self.own[c]
    }

    /// The steps `traces`, put back from a snapshot (`crate::snapshot`) with the state they were
    /// captured over.
    pub fn with_traces(
        mut self,
        traces: impl IntoIterator<Item = (K, GroupTrace)>,
    ) -> Result<Self, TtError> {
        for (key, trace) in traces {
            if trace.on.devices != self.on.devices {
                return Err(TtError::Device(format!(
                    "the trace of {key:?} is on other devices than its state"
                )));
            }
            self.traces.insert(key, trace);
        }
        Ok(self)
    }

    /// Every step captured and its trace, in the order of their keys.
    pub fn traces(&self) -> impl Iterator<Item = (&K, &GroupTrace)> {
        self.traces.iter()
    }

    /// Keep these steps' residency plans for later processes, each card its own
    /// (`crate::SharedStateTraces::set_plan_name`).
    pub fn set_plan_name(&mut self, name: impl Into<String>) {
        self.plan_name = Some(name.into());
    }

    pub fn get(&self, key: K) -> Option<&GroupTrace> {
        self.traces.get(&key)
    }

    /// Block `index` of each card's state overwritten with that card's `values`
    /// (`crate::SharedStateTraces::write_state_block`).
    pub fn write_state_block(&self, index: usize, values: &[Vec<TtTensor>]) -> Result<(), TtError> {
        for (state, values) in self.state.iter().zip(values) {
            crate::SharedStateTraces::<K>::new(state.clone())?.write_state_block(index, values)?;
        }
        Ok(())
    }

    /// Each card's `values` overwritten with block `index` of its state
    /// (`crate::SharedStateTraces::read_state_block`).
    pub fn read_state_block(&self, index: usize, values: &[Vec<TtTensor>]) -> Result<(), TtError> {
        for (state, values) in self.state.iter().zip(values) {
            crate::SharedStateTraces::<K>::new(state.clone())?.read_state_block(index, values)?;
        }
        Ok(())
    }

    /// Capture the step keyed `key`: `f` reads the state and returns each card's outputs and new
    /// state. As a card's own set captures ([`crate::SharedStateTraces::capture`]): `f` runs once to
    /// plan which tensors live in L1 and again under the plan where residency is on, and a capture
    /// refused for room in a unit's program cache is taken again repacked, then spread.
    pub fn capture<I, O, S>(
        &mut self,
        key: K,
        inputs: impl IntoIterator<Item = I>,
        mut f: impl FnMut() -> (O, S),
    ) -> Result<Vec<Vec<OutputPayload>>, TtError>
    where
        I: AsRef<[TtTensor]>,
        O: Into<Vec<Vec<TtTensor>>>,
        S: Into<Vec<Vec<TtTensor>>>,
    {
        let inputs: Vec<I> = inputs.into_iter().collect();
        let inputs: Vec<&[TtTensor]> = inputs.iter().map(I::as_ref).collect();
        let inputs = &inputs[..];
        let mut f = || {
            let (outs, state) = f();
            (outs.into(), state.into())
        };
        if self.traces.contains_key(&key) {
            return Err(TtError::Device(format!(
                "a trace keyed {key:?} is already in the set"
            )));
        }
        let plan = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            let numerics = crate::numerics(self.on.devices[0])?;
            (format!("{key:?}"), numerics).hash(&mut h);
            let state = self.state.iter().map(Vec::as_slice);
            for t in inputs.iter().copied().chain(state) {
                for t in t {
                    (t.shape(), format!("{:?}", t.dtype())).hash(&mut h);
                }
            }
            h.finish()
        };
        if let Some(name) = &self.plan_name {
            let tensors = inputs
                .iter()
                .copied()
                .flatten()
                .chain(self.state.iter().flatten());
            let numerics = crate::numerics(self.on.devices[0])?;
            let named = crate::trace::kept_plan_name(name, &key, numerics, tensors);
            self.on.run(move |g, cards| {
                g.keep_plan_as(cards, plan, &named);
                Ok(())
            })?;
        }
        self.on.run(|g, cards| {
            g.set_scratch_sharing(cards, crate::trace::shares_scratch());
            Ok(())
        })?;
        let taken = self.capture_passes(plan, inputs, &mut f);
        let unspread = self.on.run(|g, cards| {
            g.set_scratch_sharing(cards, false);
            g.set_spread_capture(cards, false);
            Ok(())
        });
        let (trace, first) = taken.map_err(|cause| TtError::Op {
            what: format!("the capture of {key:?} on {} cards", self.on.devices.len()),
            device: self.on.devices[0],
            cause: Arc::new(cause),
        })?;
        unspread?;
        self.traces.insert(key, trace);
        Ok(first)
    }

    #[allow(clippy::type_complexity)]
    fn capture_passes(
        &self,
        plan: u64,
        inputs: &[&[TtTensor]],
        f: &mut impl FnMut() -> GroupStep,
    ) -> Result<(GroupTrace, Vec<Vec<OutputPayload>>), TtError> {
        match self.capture_packed(inputs, Begin::Cached(plan), f) {
            Ok(Some(taken)) => return Ok(taken),
            Ok(None) => {}
            Err(e) => eprintln!("burn-tt: the group's kept residency plan was refused: {e}"),
        }
        let planned = self.capture_packed(inputs, Begin::Planning, f)?;
        let planned = planned.expect("a plan pass always opens");
        if !self.on.run(|g, cards| Ok(g.has_pending_plan(cards)))? {
            return Ok(planned);
        }
        // Released first: its programs and the planned capture's would both hold the cache.
        drop(planned);
        match self.capture_packed(inputs, Begin::Planned(plan), f) {
            Ok(Some(taken)) => return Ok(taken),
            Ok(None) => {}
            Err(e) => eprintln!("burn-tt: the group's planned capture was refused: {e}"),
        }
        let plain = self.capture_packed(inputs, Begin::Plain, f)?;
        Ok(plain.expect("a plain capture always opens"))
    }

    #[allow(clippy::type_complexity)]
    fn capture_packed(
        &self,
        inputs: &[&[TtTensor]],
        mut begin: Begin,
        f: &mut impl FnMut() -> GroupStep,
    ) -> Result<Option<(GroupTrace, Vec<Vec<OutputPayload>>)>, TtError> {
        let donated: Vec<TtTensor> = self.state.iter().flatten().cloned().collect();
        let (mut packed, mut spread, mut outlived) = (false, false, 0);
        loop {
            let before = self.on.devices.iter();
            let before = before.map(|&d| server::try_run(d, |_, ids| ids.first_failure()));
            let before = before.collect::<Result<Vec<_>, _>>()?;
            let mut wrong = None;
            let got =
                GroupTrace::capture_as(&self.on.devices, inputs, &donated, begin, false, || {
                    let (outs, new) = f();
                    let mut updates = Vec::new();
                    if new.len() != self.state.len() {
                        wrong = Some("a step's new state is not of its cards");
                    }
                    for (new, state) in new.into_iter().zip(&self.state) {
                        let same = new.len() == state.len()
                            && new
                                .iter()
                                .zip(state)
                                .all(|(n, s)| n.shape() == s.shape() && n.dtype() == s.dtype());
                        if !same {
                            wrong = Some("a step's new state is not of its state's shapes");
                        }
                        updates.extend(new.into_iter().zip(state.iter().cloned()));
                    }
                    if wrong.is_some() {
                        updates.clear();
                    }
                    (outs, updates)
                });
            if let Some(why) = wrong {
                return Err(TtError::Device(why.into()));
            }
            let Err(e) = got else { return got };
            // A refused capture kept nothing: what failed in it is forgotten with it.
            for (d, before) in self.on.devices.iter().zip(before) {
                server::try_run(*d, move |_, ids| ids.forget_failures_since(before))?;
            }
            match e.root() {
                TtError::Outlived { .. } if outlived < 4 => {
                    outlived += 1;
                    // Its plan held, and is kept under its key.
                    if let Begin::Planned(key) = begin {
                        begin = Begin::Cached(key);
                    }
                    continue;
                }
                TtError::ProgramsScattered { .. } if !packed => packed = true,
                TtError::ProgramsCrowded { .. } if !spread => spread = true,
                _ => return Err(e),
            }
            eprintln!("burn-tt: {e}; the group's program caches cleared, capturing again");
            self.on
                .run(move |g, cards| g.repack_programs(cards, spread))?;
        }
    }
}
