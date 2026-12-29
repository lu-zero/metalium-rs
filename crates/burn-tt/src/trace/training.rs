//! [`TracedTrainingStep`]: a training step whose replays write the parameters in place.

use super::Capturing;
use crate::error::TtError;
use crate::server::{self, BufferId};
use crate::tensor::TtTensor;
use crate::TtDevice;

/// Detailed timing breakdown of a traced training step.
#[derive(Clone, Debug, Default)]
pub struct StepTiming {
    pub loss: f32,
    pub write_inputs: std::time::Duration,
    pub replay: std::time::Duration,
    pub read_loss: std::time::Duration,
}

/// A captured training step trace with automated in-place parameter writeback.
///
/// Packages forward pass, loss calculation, backward pass, optimizer parameter
/// updates, and parameter buffer writebacks into a single hardware command
/// stream. On replay, the host only streams new batch inputs and calls `Session::replay`.
#[derive(Debug)]
pub struct TracedTrainingStep {
    device: TtDevice,
    id: u64,
    inputs: Vec<BufferId>,
    loss: BufferId,
    _held: Vec<TtTensor>,
}

impl TracedTrainingStep {
    /// Capture a training step.
    ///
    /// `inputs`: batch input tensors resident on the device.
    /// `f`: training step closure returning `(loss, updates)`, where `updates`
    /// contains `(new_param, orig_param)` pairs. An on-device `copy_into`
    /// is recorded for every pair before ending capture, ensuring hardware
    /// replays update the original parameter buffers in-place.
    pub fn capture(
        inputs: &[&TtTensor],
        f: impl FnOnce() -> (TtTensor, Vec<(TtTensor, TtTensor)>),
    ) -> Result<(Self, f32), TtError> {
        let Some(first_in) = inputs.first() else {
            return Err(TtError::Device(
                "a training trace needs at least one input tensor".into(),
            ));
        };
        let device = first_in.device;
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

        server::run(device, |e, _| e.begin_trace())?;
        let mut guard = Capturing::new(device, true);

        let (loss, updates) = f();

        if loss.device != device {
            return Err(TtError::Device(
                "the loss tensor must belong to the trace device".into(),
            ));
        }
        let loss_dram = loss.dram().ok_or_else(|| {
            TtError::Device("the loss tensor must be computed on the device".into())
        })?;
        if loss_dram.transposed {
            return Err(TtError::Device(
                "the loss tensor cannot be transposed".into(),
            ));
        }
        let loss_id = loss_dram.buffer.id;

        // Perform in-place copy_into for every parameter update before ending trace!
        let mut held_params = Vec::with_capacity(updates.len() * 2);
        for (new_param, orig_param) in updates {
            if new_param.device != device || orig_param.device != device {
                return Err(TtError::Device(
                    "parameter update tensors must belong to the trace device".into(),
                ));
            }
            let new_d = new_param.to_dram();
            let orig_d = orig_param.to_dram();
            if new_d.transposed || orig_d.transposed {
                return Err(TtError::Device(
                    "parameter tensors cannot be transposed views for copy_into".into(),
                ));
            }
            let (new_id, orig_id) = (new_d.buffer.id, orig_d.buffer.id);
            server::copy_into(device, new_id, orig_id)?;
            held_params.push(new_param);
            held_params.push(orig_param);
        }

        guard.open = false;
        let id = server::run(device, |e, _| e.end_trace())?;

        // Download step 0 loss scalar
        let first_loss_data = server::run(device, move |e, ids| e.download(ids.get(loss_id)?))?;
        let first_loss = *first_loss_data.first().unwrap_or(&f32::NAN);

        let mut held = Vec::with_capacity(inputs.len() + 1 + held_params.len());
        for inp in inputs {
            held.push((*inp).clone());
        }
        held.push(loss);
        held.extend(held_params);

        Ok((
            TracedTrainingStep {
                device,
                id,
                inputs: in_ids,
                loss: loss_id,
                _held: held,
            },
            first_loss,
        ))
    }

    /// Replay the entire training step with new batch inputs.
    pub fn step(&self, inputs: Vec<server::InputPayload>) -> Result<StepTiming, TtError> {
        if inputs.len() != self.inputs.len() {
            return Err(TtError::Device(format!(
                "expected {} inputs, got {}",
                self.inputs.len(),
                inputs.len()
            )));
        }
        let in_pairs: Vec<(BufferId, server::InputPayload)> =
            self.inputs.iter().copied().zip(inputs).collect();
        let out_pairs = vec![(self.loss, server::OutputKind::F32)];
        let run = server::run_generic_trace(self.device, self.id, in_pairs, out_pairs)?;
        let loss = run
            .outputs
            .first()
            .and_then(|p| p.as_f32())
            .and_then(|v| v.first().copied())
            .unwrap_or(f32::NAN);
        Ok(StepTiming {
            loss,
            write_inputs: run.write,
            replay: run.replay,
            read_loss: run.read,
        })
    }
}

impl Drop for TracedTrainingStep {
    fn drop(&mut self) {
        let id = self.id;
        // A drop never opens a card, and never panics: a detached device has
        // nothing left to release.
        server::run_if_attached(self.device, move |e, _| e.release_trace(id));
    }
}
