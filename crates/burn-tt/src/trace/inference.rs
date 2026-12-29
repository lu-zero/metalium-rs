//! [`TracedInference`]: a step of many inputs and outputs, captured in one or more passes and replayed.

use burn_backend::TensorMetadata;

use super::{may_build, Capturing, Donation, STATE_IN_PLACE};
use crate::error::TtError;
use crate::server::{self, BufferId};
use crate::tensor::TtTensor;
use crate::TtDevice;

/// How often a capture refused as scattered is taken again with only the units that refused it
/// cleared (`Session::clear_scattered_programs`), one more a time, before every unit is.
const SCATTERED_ALONE: u32 = 3;

/// A generalized multi-tensor captured inference trace.
///
/// Supports arbitrary numbers of inputs and outputs of any storable dtype
/// (F32, BF16, I32, Bool). On replay, new inputs are written to the card and
/// the trace is executed via a single `CALL` per tile without any host op
/// building or graph evaluation.
#[derive(Debug)]
pub struct TracedInference {
    pub(super) device: TtDevice,
    id: u64,
    /// The numeric contract in force while it was captured ([`Self::numerics`]).
    numerics: crate::Numerics,
    inputs: Vec<BufferId>,
    outputs: Vec<(BufferId, server::OutputKind, [usize; 2])>,
    _held: Vec<TtTensor>,
    /// Of a trace put back from a snapshot: every buffer its build made (`crate::snapshot`).
    _made: Option<std::sync::Arc<Vec<std::sync::Arc<crate::tensor::Buffer>>>>,
}

/// The keys of graphs ([`TracedInference::capture_donating_planned`]) whose capture was refused
/// with [`TtError::ProgramsCrowded`]: captured spread since, from their first pass.
fn crowded_graphs() -> std::sync::MutexGuard<'static, std::collections::HashSet<u64>> {
    static CROWDED: std::sync::LazyLock<std::sync::Mutex<std::collections::HashSet<u64>>> =
        std::sync::LazyLock::new(Default::default);
    CROWDED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The name later processes find the residency plan of `name`'s step `key` under
/// ([`SharedStateTraces::set_plan_name`]): with it the contract, and the shape and dtype of each of
/// `tensors`, the step's inputs and state.
pub(crate) fn kept_plan_name<'a>(
    name: &str,
    key: &impl std::fmt::Debug,
    numerics: crate::Numerics,
    tensors: impl Iterator<Item = &'a TtTensor>,
) -> String {
    let named = tt_kernels::cache::Fingerprint::new("graph", 1)
        .with_str(name)
        .with_str(&format!("{key:?} {numerics:?}"));
    tensors
        .fold(named, |n, t| {
            n.with_str(&format!("{:?} {:?}", t.shape(), t.dtype()))
        })
        .hex()
}

/// Which capture [`TracedInference::capture_pass`] begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    /// A plain capture (`Session::begin_trace`).
    Plain,
    /// A plain capture of a training step's part ([`TracedInference::capture_training`]):
    /// nothing derived from a buffer is kept, since the replays write the parameters.
    Training,
    /// A plain capture that plans the next, kept only if it plans nothing
    /// (`Session::begin_trace_planning`).
    Planning,
    /// One that applies that plan, kept under the key if it holds
    /// (`Session::begin_trace_planned_as`).
    Planned(u64),
    /// One that applies the plan kept under the key, with no plan pass
    /// (`Session::begin_trace_cached`).
    Cached(u64),
}

/// Whether a device's traces share their scratch where they reuse it (`Session::set_scratch_sharing`):
/// yes, unless `TT_SCRATCH_SHARING=0`.
pub(crate) fn shares_scratch() -> bool {
    std::env::var("TT_SCRATCH_SHARING").map_or(true, |v| v != "0")
}

impl TracedInference {
    /// Capture inference over arbitrary inputs and outputs.
    pub fn capture(
        inputs: &[&TtTensor],
        f: impl FnOnce() -> Vec<TtTensor>,
    ) -> Result<(Self, Vec<server::OutputPayload>), TtError> {
        Self::capture_with_state(inputs, || (f(), Vec::new()))
    }

    /// [`TracedInference::capture`] of a step that carries state from one run
    /// to the next -- a decoder's key/value cache. `f` returns the outputs and
    /// `(new, state)` pairs: an on-device `copy_into` of each `new` over its
    /// `state` is recorded before the capture ends, so every replay leaves the
    /// state as the step computed it, read by the next replay, with no host
    /// copy. Each `state` must be a tensor the step reads (not one it makes):
    /// it is kept alive by the trace.
    pub fn capture_with_state(
        inputs: &[&TtTensor],
        f: impl FnOnce() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
    ) -> Result<(Self, Vec<server::OutputPayload>), TtError> {
        Self::capture_donating(inputs, &[], f)
    }

    /// [`TracedInference::capture_with_state`] of part of a training step whose replays write
    /// the parameters in place, here or in another trace (a data-parallel step's backward pass
    /// and, after the all-reduce, its update): captured as [`TracedTrainingStep`] captures, so no
    /// copy derived from a parameter (a kept transpose, a convolution's relaid weights) is kept
    /// and read stale by a later replay.
    pub fn capture_training(
        inputs: &[&TtTensor],
        f: impl FnOnce() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
    ) -> Result<(Self, Vec<server::OutputPayload>), TtError> {
        Self::capture_pass(inputs, &[], f, Pass::Training)
            .map(|c| c.expect("a training capture always begins"))
    }

    /// [`TracedInference::capture_with_state`] of a step whose state is named before it runs:
    /// `state`, each tensor owning its buffer, is the capture's to write in place
    /// (`docs/guide/attention.md`). A row scatter into one (`scatter_nd` with
    /// `Assign`, a cache write) then writes the state's own buffer instead of a copy of it,
    /// and a `(new, state)` pair over one buffer needs no write-back. A read of a state tensor
    /// after its write, or of a view of it taken before, is refused by name: the step must
    /// read what the write returned. The donation ends with the step, also on an error.
    pub(crate) fn capture_donating(
        inputs: &[&TtTensor],
        state: &[&TtTensor],
        f: impl FnOnce() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
    ) -> Result<(Self, Vec<server::OutputPayload>), TtError> {
        Self::capture_pass(inputs, state, f, Pass::Plain)
            .map(|c| c.expect("a plain capture always begins"))
    }

    /// [`TracedInference::capture_donating`], twice where the device plans captures for L1
    /// residency (`crate::set_residency`, `docs/guide/l1-residency.md`): the plain
    /// capture plans, and a second run of `f` is captured applying the plan, its trace kept in
    /// the plain one's place. The step runs twice, so it must be one whose second run leaves what
    /// its first did: it writes its state, as a decoder's cache row, and does not accumulate
    /// into it. A planned capture that is not its plan's is refused by the session, its reason
    /// printed, and `f` is captured plainly once more: its trace is kept, and the state is what a
    /// plain run leaves.
    ///
    /// `key` names the graph `f` captures (`docs/guide/l1-residency.md`): a plan kept
    /// under it from an earlier capture is applied in one capture, with no plan pass; if the
    /// session refuses it (the graph is not the plan's), it is forgotten and `f` captured twice as
    /// without one.
    pub(crate) fn capture_donating_planned(
        inputs: &[&TtTensor],
        state: &[&TtTensor],
        key: u64,
        mut f: impl FnMut() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
    ) -> Result<(Self, Vec<server::OutputPayload>), TtError> {
        let device = inputs
            .first()
            .ok_or_else(|| TtError::Device("a trace needs at least one input tensor".into()))?
            .device;
        // A graph once refused for crowded programs is captured spread from its first pass (its
        // cached plan was made so); the session is left unspread for whatever is captured next.
        if crowded_graphs().contains(&key) {
            server::run(device, |e, _| e.set_spread_capture(true))?;
            crate::startup::note(
                "capture spread",
                std::time::Duration::ZERO,
                "a graph once refused as crowded, captured spread from its first pass",
            );
        }
        let taken = Self::capture_planned_passes(inputs, state, key, &mut f);
        let unspread = server::run(device, |e, _| match e.set_spread_capture(false) {
            Err(TtError::Unsupported { .. }) => Ok(()),
            other => other,
        });
        let taken = taken?;
        unspread?;
        Ok(taken)
    }

    /// The passes of [`TracedInference::capture_donating_planned`].
    fn capture_planned_passes(
        inputs: &[&TtTensor],
        state: &[&TtTensor],
        key: u64,
        mut f: impl FnMut() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
    ) -> Result<(Self, Vec<server::OutputPayload>), TtError> {
        match Self::capture_pass_packed(inputs, state, &mut f, Pass::Cached(key), key) {
            Ok(Some(cached)) => return Ok(cached),
            Ok(None) => {}
            Err(e) => {
                eprintln!("burn-tt: the cached residency plan was refused; planning again: {e}");
                crate::startup::note(
                    "capture refused: cached plan",
                    std::time::Duration::ZERO,
                    e.to_string(),
                );
            }
        }
        let (plain, first) = Self::capture_pass_packed(inputs, state, &mut f, Pass::Planning, key)?
            .expect("a plan pass always begins");
        if !server::run(plain.device, |e, _| e.has_pending_plan())? {
            return Ok((plain, first));
        }
        // The plain trace is released before the planned capture: its programs name addresses
        // planned in the whole arena, the planned capture's in a smaller one, and both held at
        // once filled the program cache of a model on 12 tiles. A refused planned capture is
        // captured plainly again (`f` runs a third time, as it may run twice).
        drop(plain);
        match Self::capture_pass_packed(inputs, state, &mut f, Pass::Planned(key), key) {
            Ok(Some(planned)) => Ok(planned),
            refused => {
                if let Err(e) = refused {
                    eprintln!(
                        "burn-tt: the residency-planned capture was refused; capturing plainly: {e}"
                    );
                    crate::startup::note(
                        "capture refused: planned",
                        std::time::Duration::ZERO,
                        e.to_string(),
                    );
                }
                Ok(
                    Self::capture_pass_packed(inputs, state, &mut f, Pass::Plain, key)?
                        .expect("a plain capture always begins"),
                )
            }
        }
    }

    /// [`Self::capture_pass`], taken again if refused for room in a unit's program cache:
    /// - its programs lay scattered there ([`TtError::ProgramsScattered`]): the refusing unit's cache
    ///   cleared first, so its programs pack from the base; the traces kept put theirs back when
    ///   replayed. That unit alone, so that the others' programs stay where those traces hold them;
    ///   every unit's once [`SCATTERED_ALONE`] such captures were refused too. Seen building the 1.7B's batch-32 traces: a chunk's capture beside four steps'
    ///   refused a 13 KB list with 95 KB free in runs of at most 11 KB (runs `1795456764`,
    ///   `1795474286`).
    /// - its own programs fill the unit ([`TtError::ProgramsCrowded`]): with the session's spread
    ///   capture on (`Session::set_spread_capture`), the ops between products dealt from other
    ///   units than the first, which held a part of every op; kept on for the graph's later passes
    ///   and captures ([`crowded_graphs`]). Seen on Qwen4's traced selection past 2,051 tokens:
    ///   refused at 245,504 of unit 0's 245,760 bytes, it fits spread (`docs/guide/traced-execution.md`,
    ///   Programs). Captures that fit stay unspread: spread, Qwen4's decode step is 0.58% slower.
    /// - tensors that outlive it lay in the scratch it shared with the device's other traces
    ///   ([`TtError::Outlived`]): the next capture keeps them out of it.
    fn capture_pass_packed(
        inputs: &[&TtTensor],
        state: &[&TtTensor],
        f: &mut impl FnMut() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
        pass: Pass,
        key: u64,
    ) -> Result<Option<(Self, Vec<server::OutputPayload>)>, TtError> {
        let device = inputs
            .first()
            .ok_or_else(|| TtError::Device("a trace needs at least one input tensor".into()))?
            .device;
        server::run(device, |e, _| e.set_scratch_sharing(shares_scratch()));
        let taken = Self::capture_pass_again(device, inputs, state, f, pass, key);
        server::run_if_attached(device, |e, _| e.set_scratch_sharing(false));
        taken
    }

    fn capture_pass_again(
        device: TtDevice,
        inputs: &[&TtTensor],
        state: &[&TtTensor],
        f: &mut impl FnMut() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
        mut pass: Pass,
        key: u64,
    ) -> Result<Option<(Self, Vec<server::OutputPayload>)>, TtError> {
        // The refused capture's own failures (the op refused, and any after it) are forgotten
        // with it (`capture_pass`): the retry takes the whole graph again.
        let (mut cleared, mut spread, mut outlived) = (0, false, 0);
        loop {
            let before = server::run(device, |_, ids| ids.first_failure());
            match Self::capture_pass(inputs, state, &mut *f, pass) {
                // Typed at the capture's end, or under a later op that read the failure.
                Err(e)
                    if cleared <= SCATTERED_ALONE
                        && matches!(e.root(), TtError::ProgramsScattered { .. }) =>
                {
                    cleared += 1;
                    let alone = cleared <= SCATTERED_ALONE;
                    let detail = e.to_string();
                    eprintln!("burn-tt: {detail}; its program cache cleared, capturing again");
                    crate::startup::note(
                        "capture refused: scattered",
                        std::time::Duration::ZERO,
                        detail.clone(),
                    );
                    let alone = server::run(device, move |e, ids| {
                        ids.forget_failures_since(before);
                        if alone && e.clear_scattered_programs()? {
                            return Ok(true);
                        }
                        e.clear_unprotected_programs().map(|()| false)
                    })?;
                    if !alone {
                        cleared = SCATTERED_ALONE + 1;
                    }
                }
                Err(e) if !spread && matches!(e.root(), TtError::ProgramsCrowded { .. }) => {
                    spread = true;
                    let detail = e.to_string();
                    match server::run(device, move |e, ids| {
                        e.set_spread_capture(true)?;
                        ids.forget_failures_since(before);
                        e.clear_unprotected_programs()
                    }) {
                        Ok(()) => {}
                        Err(TtError::Unsupported { .. }) => return Err(e),
                        Err(other) => return Err(other),
                    }
                    eprintln!("burn-tt: {detail}; capturing again with small ops spread");
                    crate::startup::note(
                        "capture refused: crowded, spread",
                        std::time::Duration::ZERO,
                        detail,
                    );
                    crowded_graphs().insert(key);
                }
                Err(e) if outlived < 4 && matches!(e.root(), TtError::Outlived { .. }) => {
                    outlived += 1;
                    crate::startup::note(
                        "capture refused: outlived",
                        std::time::Duration::ZERO,
                        e.to_string(),
                    );
                    // Its plan held, and is kept under its key.
                    if let Pass::Planned(key) = pass {
                        pass = Pass::Cached(key);
                    }
                    server::run(device, move |_, ids| ids.forget_failures_since(before));
                }
                // Refused for good: by name, with what can be done, whoever unwraps it.
                Err(cause)
                    if matches!(
                        cause.root(),
                        TtError::ProgramsScattered { .. } | TtError::ProgramsCrowded { .. }
                    ) =>
                {
                    return Err(TtError::Op {
                        what: "a trace capture refused again for room in a unit's program cache \
                               (the op named below; capture a smaller chunk or fewer layers, or \
                               pin its products' blocks: TT_MATMUL_BLOCK=auto)"
                            .into(),
                        device,
                        cause: std::sync::Arc::new(cause),
                    });
                }
                other => return other,
            }
        }
    }

    /// One capture of `f`, as `pass` says. `None` if planned and there is no plan to apply.
    ///
    /// A refused capture kept nothing, so the failures recorded while it ran (the op refused, and
    /// any after it) go with it: the caller has the error and the attachment stays usable (a
    /// retry, or a generator's smaller chunks, after an exchange past its sender's descriptors).
    fn capture_pass(
        inputs: &[&TtTensor],
        state: &[&TtTensor],
        f: impl FnOnce() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
        pass: Pass,
    ) -> Result<Option<(Self, Vec<server::OutputPayload>)>, TtError> {
        may_build()?;
        let Some(device) = inputs.first().map(|t| t.device) else {
            return Err(TtError::Device(
                "a trace needs at least one input tensor".into(),
            ));
        };
        let before = server::run(device, |_, ids| ids.first_failure());
        let got = Self::capture_pass_once(inputs, state, f, pass);
        if got.is_err() {
            server::run(device, move |_, ids| ids.forget_failures_since(before));
        }
        got
    }

    fn capture_pass_once(
        inputs: &[&TtTensor],
        state: &[&TtTensor],
        f: impl FnOnce() -> (Vec<TtTensor>, Vec<(TtTensor, TtTensor)>),
        pass: Pass,
    ) -> Result<Option<(Self, Vec<server::OutputPayload>)>, TtError> {
        let _span = crate::startup::span(crate::startup::Stage::Capture);
        let Some(first_in) = inputs.first() else {
            return Err(TtError::Device(
                "a trace needs at least one input tensor".into(),
            ));
        };
        let device = first_in.device;
        // The contract the graph is built under, frozen into the trace: one for the whole graph.
        let numerics = crate::numerics(device)?;
        let mut in_ids = Vec::with_capacity(inputs.len());
        for &inp in inputs {
            if inp.device != device {
                return Err(TtError::Device(
                    "all trace inputs must belong to the same device".into(),
                ));
            }
            if !inp.is_storable() || inp.storage_format() != crate::storage::StorageFormat::F32 {
                return Err(TtError::Device(
                    "a trace input must be a storable tensor".into(),
                ));
            }
            let d = inp.to_dram();
            if d.transposed || d.buffer.parent.is_some() {
                return Err(TtError::Device(
                    "a trace input must own its buffer: not a transposed or row view".into(),
                ));
            }
            in_ids.push(d.buffer.id);
            // Each replay writes it.
            server::written_in_place(d.buffer.id);
        }

        let mut donation = Donation::default();
        for t in state {
            if t.device != device {
                return Err(TtError::Device(
                    "state tensors must belong to the trace device".into(),
                ));
            }
            if !t.is_storable() || t.storage_format() != crate::storage::StorageFormat::F32 {
                return Err(TtError::Device(
                    "state written in place must be storable, unpacked tensors".into(),
                ));
            }
            let d = t.to_dram();
            if d.transposed || d.buffer.parent.is_some() {
                return Err(TtError::Device(
                    "state written in place must own its buffer: not a transposed or row view"
                        .into(),
                ));
            }
            if STATE_IN_PLACE.load(std::sync::atomic::Ordering::SeqCst) {
                donation.give(d.buffer.id);
            }
        }

        match pass {
            Pass::Planned(key) => {
                if !server::run(device, move |e, _| e.begin_trace_planned(key))? {
                    return Ok(None);
                }
            }
            Pass::Cached(key) => {
                if !server::run(device, move |e, _| e.begin_trace_cached(key))? {
                    return Ok(None);
                }
            }
            Pass::Planning => server::run(device, |e, _| e.begin_trace_planning())?,
            Pass::Plain | Pass::Training => server::run(device, |e, _| e.begin_trace())?,
        }
        let mut guard = Capturing::new(device, pass == Pass::Training);
        // A graph is captured under one contract (ADR 0006): `f` may not switch to another.
        let contract = crate::numerics::Capture::open(device, numerics);
        let (outs, updates) = f();
        drop(contract);
        // From here nothing reads the state as the step's: the write-back below reads it as
        // the buffer the next replay finds.
        drop(donation);

        let mut out_info = Vec::with_capacity(outs.len());
        for out in &outs {
            if out.device != device {
                return Err(TtError::Device(
                    "all trace outputs must belong to the trace device".into(),
                ));
            }
            let d = out.dram().ok_or_else(|| {
                TtError::Device("a trace output must be computed on the device".into())
            })?;
            if d.transposed {
                return Err(TtError::Device(
                    "a trace output cannot be a transposed view".into(),
                ));
            }
            let kind = server::OutputKind::of(out);
            out_info.push((d.buffer.id, kind, [d.buffer.rows, d.buffer.cols]));
        }
        // The state written back in place, last, as `TracedTrainingStep` writes its parameters.
        let mut held_state = Vec::with_capacity(updates.len() * 2);
        for (new, state) in updates {
            if new.device != device || state.device != device {
                return Err(TtError::Device(
                    "state tensors must belong to the trace device".into(),
                ));
            }
            let (new_d, state_d) = (new.to_dram(), state.to_dram());
            if new_d.transposed || state_d.transposed || state_d.buffer.parent.is_some() {
                return Err(TtError::Device(
                    "state must own its buffer, and neither side be a transposed view".into(),
                ));
            }
            if new_d.buffer.id == state_d.buffer.id {
                // The step wrote the state's own buffer in place: nothing to write back. The
                // buffer is still one whose contents change after it is made.
                server::written_in_place(state_d.buffer.id);
            } else {
                server::copy_into(device, new_d.buffer.id, state_d.buffer.id)?;
            }
            held_state.push(new);
            held_state.push(state);
        }
        guard.open = false;
        let id = server::run(device, |e, _| e.end_trace())?;

        // Download first run's outputs
        let mut first_outputs = Vec::with_capacity(out_info.len());
        for &(out_buf, kind, _) in &out_info {
            let p = server::run(device, move |e, ids| {
                let e_buf = ids.get(out_buf)?;
                match kind {
                    server::OutputKind::F32 => e.download(e_buf).map(server::OutputPayload::F32),
                    server::OutputKind::Bits => {
                        e.download_bits(e_buf).map(server::OutputPayload::Bits)
                    }
                }
            })?;
            first_outputs.push(p);
        }

        let mut held = Vec::with_capacity(inputs.len() + outs.len());
        for inp in inputs {
            held.push((*inp).clone());
        }
        held.extend(outs);
        held.extend(held_state);

        Ok(Some((
            TracedInference {
                device,
                id,
                numerics,
                inputs: in_ids,
                outputs: out_info,
                _held: held,
                _made: None,
            },
            first_outputs,
        )))
    }

    /// Its parts, for a snapshot (`crate::snapshot`): its inputs' tensors, and its outputs' with
    /// how each is read.
    pub(crate) fn parts(&self) -> (&[TtTensor], Vec<(server::OutputKind, &TtTensor)>) {
        let (inputs, rest) = self._held.split_at(self.inputs.len());
        let kinds = self.outputs.iter().map(|o| o.1);
        (inputs, kinds.zip(rest).collect())
    }

    /// The trace [`Self::parts`] was of, put back on `device` as number `id`. `None` where a tensor has
    /// no buffer.
    pub(crate) fn from_parts(
        device: TtDevice,
        id: u64,
        numerics: crate::Numerics,
        inputs: Vec<TtTensor>,
        outputs: Vec<(server::OutputKind, TtTensor)>,
        made: std::sync::Arc<Vec<std::sync::Arc<crate::tensor::Buffer>>>,
    ) -> Option<Self> {
        let of = |t: &TtTensor| {
            t.dram()
                .map(|d| (d.buffer.id, [d.buffer.rows, d.buffer.cols]))
        };
        let ids = inputs.iter().map(|t| Some(of(t)?.0));
        let ids = ids.collect::<Option<Vec<_>>>()?;
        let outs = outputs.iter().map(|(kind, t)| {
            let (id, dims) = of(t)?;
            Some((id, *kind, dims))
        });
        let outs = outs.collect::<Option<Vec<_>>>()?;
        let outputs = outputs.into_iter().map(|o| o.1);
        Some(TracedInference {
            device,
            id,
            numerics,
            inputs: ids,
            outputs: outs,
            _held: inputs.into_iter().chain(outputs).collect(),
            _made: Some(made),
        })
    }

    /// The trace's number on its device (`burn-tt`'s, not its session's).
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The trace's number in its session's startup records: the `trace` of its
    /// `tt_kernels::startup::TraceRecord`s. On a device of one session (one card); an error on
    /// others.
    pub fn record_id(&self) -> Result<u64, TtError> {
        let id = self.id;
        server::run(self.device, move |e, _| e.trace_record_id(id))
    }

    /// The numeric contract the trace was captured under ([`crate::Numerics`]): every replay
    /// computes what a run under it computes, whatever is in force when it replays.
    pub fn numerics(&self) -> crate::Numerics {
        self.numerics
    }

    /// Name the trace in the profile mode's report (`crate::profile`); it is otherwise reported by
    /// number.
    pub fn set_name(&self, name: impl Into<String>) {
        let (id, name) = (self.id, name.into());
        let _ = server::run(self.device, move |e, _| {
            e.set_trace_name(id, name);
            Ok::<_, TtError>(())
        });
    }

    /// The number and shapes of output tensors, `[rows, cols]`.
    pub fn output_shapes(&self) -> Vec<[usize; 2]> {
        self.outputs.iter().map(|&(_, _, dims)| dims).collect()
    }

    /// The ops the capture recorded, in order: each one's Burn op (or part) as
    /// `label`, and its range of every unit's stream. What a replay runs, op by
    /// op; for profiling a replay (`docs/guide/traced-execution.md`).
    pub fn ops(&self) -> Result<Vec<tt_kernels::trace::OpRecord>, TtError> {
        let id = self.id;
        server::run(self.device, move |e, _| e.trace_ops(id))
    }

    /// What the trace costs each unit (`None` for a unit it does not use): its stream's GDDR
    /// bytes and the program-cache bytes it holds, beside what every trace on the unit holds
    /// and the cache's size (`Session::trace_footprint`). The program cache is what bounds how
    /// many traces live together.
    pub fn footprint(&self) -> Result<Vec<Option<tt_kernels::trace::UnitFootprint>>, TtError> {
        let id = self.id;
        server::run(self.device, move |e, _| e.trace_footprint(id))
    }

    /// Replay the trace with new input values.
    pub fn run(
        &self,
        inputs: Vec<server::InputPayload>,
    ) -> Result<Vec<server::OutputPayload>, TtError> {
        self.run_timed(inputs).map(|r| r.outputs)
    }

    /// Replay the trace with timing breakdown across PCIe write, card replay, and output readback.
    pub fn run_timed(
        &self,
        inputs: Vec<server::InputPayload>,
    ) -> Result<server::GenericTraceRun, TtError> {
        if inputs.len() != self.inputs.len() {
            return Err(TtError::Device(format!(
                "expected {} inputs, got {}",
                self.inputs.len(),
                inputs.len()
            )));
        }
        let in_pairs: Vec<(BufferId, server::InputPayload)> =
            self.inputs.iter().copied().zip(inputs).collect();
        let out_pairs: Vec<(BufferId, server::OutputKind)> = self
            .outputs
            .iter()
            .map(|&(id, kind, _)| (id, kind))
            .collect();
        server::run_generic_trace(self.device, self.id, in_pairs, out_pairs)
    }

    /// Output `i` as a device tensor of the buffer the trace writes, holding what the last replay
    /// wrote there: a new tensor each call (with no host copy), so an op run on it reads the
    /// card's current data. Kept alive by the trace; an op that writes it in place would change
    /// what the next reader sees, so treat it as read-only. A decode step's logits sampled from on
    /// the card, where the trace left them.
    pub fn output_tensor(&self, i: usize) -> Result<TtTensor, TtError> {
        let held = self
            ._held
            .get(self.inputs.len() + i)
            .filter(|_| i < self.outputs.len())
            .ok_or_else(|| TtError::Device(format!("output {i} of {}", self.outputs.len())))?;
        let dram = held
            .dram()
            .ok_or_else(|| TtError::Device("a trace output must be on the device".into()))?
            .clone();
        Ok(TtTensor::on_device(
            dram,
            held.shape().clone(),
            held.dtype(),
            self.device,
        ))
    }

    /// [`TracedInference::run_timed`] reading back only the outputs `which` names (indices into
    /// the capture's outputs, in the order wanted): a decode step's chosen token without its
    /// logits.
    pub fn run_outputs(
        &self,
        inputs: Vec<server::InputPayload>,
        which: &[usize],
    ) -> Result<server::GenericTraceRun, TtError> {
        if inputs.len() != self.inputs.len() {
            return Err(TtError::Device(format!(
                "expected {} inputs, got {}",
                self.inputs.len(),
                inputs.len()
            )));
        }
        let in_pairs: Vec<(BufferId, server::InputPayload)> =
            self.inputs.iter().copied().zip(inputs).collect();
        let out_pairs = which
            .iter()
            .map(|&i| {
                self.outputs
                    .get(i)
                    .map(|&(id, kind, _)| (id, kind))
                    .ok_or_else(|| TtError::Device(format!("output {i} of {}", self.outputs.len())))
            })
            .collect::<Result<Vec<_>, _>>()?;
        server::run_generic_trace(self.device, self.id, in_pairs, out_pairs)
    }

    /// What a replay on `device` is asked for (`crate::mesh_group::run_slot`): the trace's number, the
    /// inputs given, by buffer, and the outputs `which` names.
    #[allow(clippy::type_complexity)]
    pub(crate) fn on(
        &self,
        device: TtDevice,
        inputs: Vec<Option<server::InputPayload>>,
        which: &[usize],
    ) -> Result<
        (
            u64,
            Vec<(BufferId, server::InputPayload)>,
            Vec<(BufferId, server::OutputKind)>,
        ),
        TtError,
    > {
        if self.device != device || inputs.len() != self.inputs.len() {
            return Err(TtError::Device(format!(
                "{} inputs on {device} for a trace of {} on {}",
                inputs.len(),
                self.inputs.len(),
                self.device
            )));
        }
        let inputs = self.inputs.iter().zip(inputs);
        let inputs = inputs.filter_map(|(&b, p)| p.map(|p| (b, p))).collect();
        let outputs = which
            .iter()
            .map(|&i| {
                self.outputs
                    .get(i)
                    .map(|&(id, kind, _)| (id, kind))
                    .ok_or_else(|| TtError::Device(format!("output {i} of {}", self.outputs.len())))
            })
            .collect::<Result<_, _>>()?;
        Ok((self.id, inputs, outputs))
    }

    /// [`TracedInference::run_timed`] with every unit's data mover stamping the replay's
    /// entries (`tt_kernels::profile`): where a replay's device time goes, op by op when
    /// read beside [`TracedInference::ops`]. Each unit's buffer holds 1,024 events, so
    /// only a small trace fits (a model of one layer). Silicon only; dev-facing.
    #[doc(hidden)]
    pub fn run_profiled(
        &self,
        inputs: Vec<server::InputPayload>,
    ) -> Result<(server::GenericTraceRun, tt_kernels::profile::DeviceProfile), TtError> {
        if inputs.len() != self.inputs.len() {
            return Err(TtError::Device(format!(
                "expected {} inputs, got {}",
                self.inputs.len(),
                inputs.len()
            )));
        }
        let in_pairs = self.inputs.iter().copied().zip(inputs).collect();
        let out_pairs = self
            .outputs
            .iter()
            .map(|&(id, kind, _)| (id, kind))
            .collect();
        server::profile_generic_trace(self.device, self.id, in_pairs, out_pairs)
    }
}

impl Drop for TracedInference {
    fn drop(&mut self) {
        let id = self.id;
        // A drop never opens a card, and never panics: a detached device has
        // nothing left to release.
        server::run_if_attached(self.device, move |e, _| e.release_trace(id));
    }
}
