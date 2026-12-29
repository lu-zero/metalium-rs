//! Traces replayed with their inputs written and outputs read.

use crate::error::TtError;
use crate::server::queue::run;
#[cfg(doc)]
use crate::server::Engine;
use crate::server::{BufferId, GenericTraceRun, InputPayload, OutputKind};
use crate::TtDevice;

/// [`run_generic_trace`] with the replay stamped ([`Engine::profile_generic_trace`]).
pub(crate) fn profile_generic_trace(
    device: TtDevice,
    trace: u64,
    inputs: Vec<(BufferId, InputPayload)>,
    outputs: Vec<(BufferId, OutputKind)>,
) -> Result<(GenericTraceRun, tt_kernels::profile::DeviceProfile), TtError> {
    run(device, move |engine, ids| {
        ids.healthy()?;
        let inputs = inputs
            .into_iter()
            .map(|(buf, p)| ids.get(buf).map(|b| (b, p)))
            .collect::<Result<Vec<_>, TtError>>()?;
        let outputs = outputs
            .into_iter()
            .map(|(buf, k)| ids.get(buf).map(|b| (b, k)))
            .collect::<Result<Vec<_>, TtError>>()?;
        engine.profile_generic_trace(trace, &inputs, &outputs)
    })
}

pub fn run_generic_trace(
    device: TtDevice,
    trace: u64,
    inputs: Vec<(BufferId, InputPayload)>,
    outputs: Vec<(BufferId, OutputKind)>,
) -> Result<GenericTraceRun, TtError> {
    run(device, move |engine, ids| {
        ids.healthy()?;
        let mapped_inputs: Result<Vec<(BufferId, InputPayload)>, TtError> = inputs
            .into_iter()
            .map(|(buf, p)| ids.get(buf).map(|b| (b, p)))
            .collect();
        let mapped_outputs: Result<Vec<(BufferId, OutputKind)>, TtError> = outputs
            .into_iter()
            .map(|(buf, k)| ids.get(buf).map(|b| (b, k)))
            .collect();
        engine.run_generic_trace(trace, &mapped_inputs?, &mapped_outputs?)
    })
}
