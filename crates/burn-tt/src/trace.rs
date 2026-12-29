//! Traces through Burn (`tt_kernels::trace`, X4d): a forward pass captured
//! once, then run again on new inputs without the host building any of its
//! ops.
//!
//! ```ignore
//! let (trace, first_logits) = burn_tt::Trace::capture(&x, || model_forward(&x))?;
//! for batch in batches {
//!     let logits: Vec<f32> = trace.run(batch)?;
//! }
//! ```
//!
//! What `capture` and `run` give back is the output's values on the host, not
//! a tensor: the output's buffer is rewritten by every run, so a tensor of it
//! would change under whoever held one -- the aliasing a trace must not let
//! in.
//! The input and output are the capture's, kept alive by the trace; dropping
//! the trace releases it on the device.

mod device;
mod inference;
mod shared_state;
mod training;

pub use device::{
    clear_unprotected_programs, gddr_free_bytes, host_stage_times, probe_captures, probe_nc_waits,
    probe_program_log, probe_restored_bytes, set_capture_reuse, set_count_trace_bytes,
    set_l1_region, set_profile_buffer, set_residency,
};
pub use inference::TracedInference;
pub(crate) use inference::{kept_plan_name, shares_scratch};
pub use shared_state::{SetFootprint, SharedStateTraces};
pub use training::{StepTiming, TracedTrainingStep};

use burn_backend::TensorMetadata;

use crate::error::TtError;
use crate::server::{self, BufferId};
use crate::tensor::TtTensor;
use crate::TtDevice;

/// A captured trace: see the module documentation.
#[derive(Debug)]
pub struct Trace {
    device: TtDevice,
    id: u64,
    input: BufferId,
    output: BufferId,
    /// The output as stored, `[rows, cols]`.
    output_dims: [usize; 2],
    /// The capture's input and output, holding their buffers.
    _held: [TtTensor; 2],
}

/// Ends a capture that did not end normally (an op's panic in `f`), so the
/// session is not left capturing.
pub(crate) struct Capturing {
    device: TtDevice,
    pub(crate) open: bool,
    /// A training step's capture ([`TracedTrainingStep`]), counted in
    /// [`TRAINING`].
    training: bool,
}

/// The devices capturing a training step now, in this process (a device once
/// for each open training [`Capturing`]).
static TRAINING: std::sync::Mutex<Vec<TtDevice>> = std::sync::Mutex::new(Vec::new());

/// Is `device` capturing a training step? Its replays write the parameters in
/// place (`copy_into`), so a tensor derived from one and kept (a convolution's
/// relaid weights, `TtTensor::derived`) is neither read nor filled then: the
/// capture recomputes it, and so does each replay. An inference trace's
/// capture uses what is kept: its replays read the parameters as they were,
/// and a later in-place write drops what was derived from them.
pub(crate) fn capturing_training(device: TtDevice) -> bool {
    TRAINING
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .contains(&device)
}

impl Capturing {
    pub(crate) fn new(device: TtDevice, training: bool) -> Self {
        if training {
            TRAINING
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(device);
        }
        Capturing {
            device,
            open: true,
            training,
        }
    }
}

impl Drop for Capturing {
    fn drop(&mut self) {
        if self.training {
            let mut c = TRAINING.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(i) = c.iter().position(|&d| d == self.device) {
                c.swap_remove(i);
            }
        }
        if self.open {
            // Whatever it captured, it is no trace: ended, and released.
            if let Some(Ok(id)) = server::run_if_attached(self.device, |e, _| e.end_trace()) {
                server::run_if_attached(self.device, move |e, _| e.release_trace(id));
            }
        }
    }
}

impl Trace {
    /// Capture what `f` computes from `input`, whose device copy the replays
    /// write: `f`'s ops run as usual (the capture is the first run) and its
    /// result, which must be computed on the device, is the trace's output:
    /// its values from the capture's run are returned alongside it, row-major
    /// as stored ([`Trace::output_dims`]).
    ///
    /// Only an F32 tensor the device holds as its own buffer is an input (not
    /// a transposed or row view: a view's slots are another tensor's). An op
    /// in `f` that falls back to the host would need a download, which a
    /// capture refuses: it panics, as a device error in an op does.
    pub fn capture(
        input: &TtTensor,
        f: impl FnOnce() -> TtTensor,
    ) -> Result<(Trace, Vec<f32>), TtError> {
        let device = input.device;
        if !input.is_stored_f32() || input.storage_format() != crate::storage::StorageFormat::F32 {
            return Err(TtError::Device("a trace's input is an F32 tensor".into()));
        }
        let d = input.to_dram();
        if d.transposed || d.buffer.parent.is_some() {
            return Err(TtError::Device(
                "a trace's input must own its buffer: not a transposed or row view".into(),
            ));
        }
        let input_id = d.buffer.id;
        // Each replay writes it.
        server::written_in_place(input_id);
        server::run(device, |e, _| e.begin_trace())?;
        let mut guard = Capturing::new(device, false);
        let out = f();
        let output = match out.dram() {
            Some(d) if !d.transposed && out.device == device && out.is_stored_f32() => {
                Ok((d.buffer.id, [d.buffer.rows, d.buffer.cols]))
            }
            _ => Err(TtError::Device(
                "a trace's output must be F32, computed on its device, untransposed".into(),
            )),
        };
        guard.open = false;
        let ended = server::run(device, |e, _| e.end_trace());
        let ((output, output_dims), id) = (output?, ended?);
        let trace = Trace {
            device,
            id,
            input: input_id,
            output,
            output_dims,
            _held: [input.clone(), out],
        };
        let [r, c] = output_dims;
        let first = server::run(device, move |e, ids| {
            ids.get(output).and_then(|o| e.download(o))
        });
        debug_assert!(first.as_ref().is_ok_and(|v| v.len() == r * c));
        Ok((trace, first?))
    }

    /// The output as stored on the device, `[rows, cols]`: what [`Trace::run`]
    /// returns, row-major.
    pub fn output_dims(&self) -> [usize; 2] {
        self.output_dims
    }

    /// Write `values` (the input's, row-major as stored) into the input,
    /// replay, and read the output back, row-major as stored: one round trip
    /// to the device.
    pub fn run(&self, values: Vec<f32>) -> Result<Vec<f32>, TtError> {
        self.run_timed(values).map(|r| r.output)
    }

    /// [`Trace::run`], with the time the input's write, the replay and the
    /// output's read each took on the device's side.
    pub fn run_timed(&self, values: Vec<f32>) -> Result<server::TraceRun, TtError> {
        let (id, input, output) = (self.id, self.input, self.output);
        server::run(self.device, move |e, ids| {
            ids.healthy()?;
            e.run_trace(id, ids.get(input)?, &values, ids.get(output)?)
        })
    }
}

/// Whether models are to stop being built ([`stop_builds`]).
static BUILDS_STOPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Stop building models in this process, or, with `false`, build them again. A model takes minutes to
/// load and trace, and a process that is told to end meanwhile has to close its cards first: from
/// here every capture is refused by name before it touches its device, so a build ends with an error
/// once the one under way is done. What is built already runs as before.
pub fn stop_builds(stop: bool) {
    BUILDS_STOPPED.store(stop, std::sync::atomic::Ordering::SeqCst);
}

/// An error once [`stop_builds`] was asked for: for a build to call between its slow steps.
pub fn may_build() -> Result<(), TtError> {
    match BUILDS_STOPPED.load(std::sync::atomic::Ordering::SeqCst) {
        true => Err(TtError::Device("building models was stopped".into())),
        false => Ok(()),
    }
}

/// Whether a capture with state named up front writes it in place
/// ([`set_state_in_place`]); on unless a gate turns it off.
static STATE_IN_PLACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Turn off (or back on) writing a capture's state in place, process-wide: off, a
/// [`SharedStateTraces`] capture copies its cache and writes it back after the step, as
/// [`TracedInference::capture_with_state`] does. For gates' negative controls. Dev-facing.
#[doc(hidden)]
pub fn set_state_in_place(on: bool) {
    STATE_IN_PLACE.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// The buffers a capture owns as its state while its step runs ([`server::donate`]), given
/// back when it is dropped, so an error or a panic inside the step cannot leave one donated.
#[derive(Default)]
pub(crate) struct Donation(Vec<server::BufferId>);

impl Donation {
    /// `state`'s own buffers, where a capture writes its state in place ([`set_state_in_place`]).
    pub(crate) fn of(state: &[TtTensor]) -> Self {
        let mut donation = Donation::default();
        if STATE_IN_PLACE.load(std::sync::atomic::Ordering::SeqCst) {
            for t in state {
                donation.give(t.to_dram().buffer.id);
            }
        }
        donation
    }

    fn give(&mut self, id: server::BufferId) {
        server::donate(id);
        self.0.push(id);
    }
}

impl Drop for Donation {
    fn drop(&mut self) {
        for &id in &self.0 {
            server::undonate(id);
        }
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        let id = self.id;
        // A drop never opens a card, and never panics: a detached device has
        // nothing left to release.
        server::run_if_attached(self.device, move |e, _| e.release_trace(id));
    }
}

/// Overwrite `held`'s buffer with `with`'s, bit for bit, on the card: every trace that reads `held`, a
/// weight say, reads the new values from its next replay on. Both on one card, of one shape, dtype and
/// storage, each its own buffer.
pub fn overwrite(held: &TtTensor, with: &TtTensor) -> Result<(), TtError> {
    let alike = with.device == held.device
        && with.shape() == held.shape()
        && with.dtype() == held.dtype()
        && with.storage_format() == held.storage_format();
    if !alike {
        return Err(TtError::Device(format!(
            "{:?} {:?} {:?} on {} over {:?} {:?} {:?} on {}",
            with.shape(),
            with.dtype(),
            with.storage_format(),
            with.device,
            held.shape(),
            held.dtype(),
            held.storage_format(),
            held.device
        )));
    }
    with.ensure_resident();
    let (to, from) = (held.to_dram(), with.to_dram());
    if [to, from]
        .iter()
        .any(|d| d.transposed || d.buffer.parent.is_some())
    {
        return Err(TtError::Device(
            "an overwritten tensor and its new values own their buffers: no view of another".into(),
        ));
    }
    server::copy_into(held.device, from.buffer.id, to.buffer.id)
}
