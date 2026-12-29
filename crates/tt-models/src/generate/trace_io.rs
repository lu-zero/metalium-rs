//! The backends a trace is captured on ([`TracedBackend`]), and a trace's inputs and outputs.

use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor, TensorData, TensorPrimitive};
use burn_tt::{InputPayload, OutputPayload, Tt, TtBackend, TtDevice, TtError, TtTensor};

use super::shapes::Chunk;
use super::GenerateError;

pub(crate) fn ids<B: Backend>(tokens: &[i32], device: &B::Device) -> Tensor<B, 2, Int> {
    Tensor::from_data(TensorData::new(tokens.to_vec(), [1, tokens.len()]), device)
}

pub(crate) fn index<B: Backend>(i: usize, device: &B::Device) -> Tensor<B, 1, Int> {
    Tensor::from_data(TensorData::new(vec![i as i32], [1]), device)
}
#[cfg(doc)]
use super::decoder::FixedShapeDecoder;
#[cfg(doc)]
use super::traced::TracedGenerator;

/// A backend whose steps a [`TracedGenerator`] captures: `TtBackend`, and `burn_tt::Tt` (burn-fusion
/// over it), whose tensors resolve to the device's own. Resolving inside a capture runs what the
/// fusion stream holds, so the trace records it.
pub trait TracedBackend: Backend<Device = TtDevice> + burn_tt::storage::StorageBackend {
    /// The device tensor of a float primitive.
    fn float_native(t: Self::FloatTensorPrimitive) -> TtTensor;
    /// The device tensor of an int primitive.
    fn int_native(t: Self::IntTensorPrimitive) -> TtTensor;
    /// A float device tensor as this backend's: one made outside its ops (an exchange between cards).
    fn from_native(t: TtTensor) -> Self::FloatTensorPrimitive;
}

impl TracedBackend for TtBackend {
    fn float_native(t: TtTensor) -> TtTensor {
        t
    }
    fn int_native(t: TtTensor) -> TtTensor {
        t
    }
    fn from_native(t: TtTensor) -> TtTensor {
        t
    }
}

impl TracedBackend for Tt {
    fn float_native(t: Self::FloatTensorPrimitive) -> TtTensor {
        burn_tt::resolve_float_tensor(&t)
    }
    fn int_native(t: Self::IntTensorPrimitive) -> TtTensor {
        burn_tt::resolve_int_tensor(&t)
    }
    fn from_native(t: TtTensor) -> Self::FloatTensorPrimitive {
        burn_tt::register_float_tensor(t)
    }
}

pub(crate) fn float<B: TracedBackend, const D: usize>(t: Tensor<B, D>) -> TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(t) => B::float_native(t),
        TensorPrimitive::QFloat(_) => unreachable!("a quantised tensor is not a step's output"),
    }
}

/// A float trace input made on `B`, resident, as the device tensor the trace reads.
pub(crate) fn float_input<B: TracedBackend, const D: usize>(t: &Tensor<B, D>) -> TtTensor {
    let t = float(t.clone());
    t.ensure_resident();
    t
}

/// A trace input made on `B`, resident, as the device tensor the trace reads.
pub(crate) fn input<B: TracedBackend, const D: usize>(t: &Tensor<B, D, Int>) -> TtTensor {
    let t = B::int_native(t.clone().into_primitive());
    t.ensure_resident();
    t
}

/// Evict unprotected programs from `device`'s program caches before a chunk capture
/// (`burn_tt::clear_unprotected_programs`), so the chunk packs from base 0 and can begin a
/// program segment on its first attempt instead of hitting `TtError::ProgramsScattered` midway
/// through and re-capturing the whole chunk. Engines without a program cache
/// (`TtError::Unsupported`) are skipped.
pub(crate) fn clear_unprotected_programs(device: &TtDevice) -> Result<(), GenerateError> {
    match burn_tt::clear_unprotected_programs(*device) {
        Ok(()) | Err(TtError::Unsupported { .. }) => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// `capture` run with a chunk's traces reusing their own intermediates' GDDR
/// (`burn_tt::set_capture_reuse`, `docs/guide/l1-residency.md`; `TT_CHUNK_REUSE=0` turns it
/// off): a long chunk's scores are held a layer at a time, not every layer's, and their L1
/// residency plans are made over the reused slots (G2), as the steps' are. An engine without it
/// (a mesh) captures as before, unless `TT_CHUNK_REUSE=1` asked for it.
pub(crate) fn with_chunk_reuse<T>(
    device: &TtDevice,
    capture: impl FnOnce() -> Result<T, GenerateError>,
) -> Result<T, GenerateError> {
    let reuse = std::env::var("TT_CHUNK_REUSE").ok();
    let was = match reuse.as_deref() {
        Some("0") => None,
        asked => match burn_tt::set_capture_reuse(*device, true) {
            Ok(was) => Some(was),
            Err(TtError::Unsupported { .. }) if asked != Some("1") => None,
            Err(e) => return Err(e.into()),
        },
    };
    let captured = capture();
    if let Some(was) = was {
        burn_tt::set_capture_reuse(*device, was)?;
    }
    captured
}

/// A chunk's three inputs: its tokens, its first position and its last row.
pub(crate) fn chunk_inputs(tokens: Vec<u32>, chunk: Chunk) -> Vec<InputPayload> {
    vec![
        InputPayload::Bits(tokens),
        InputPayload::Bits(vec![chunk.start as u32]),
        InputPayload::Bits(vec![chunk.n as u32 - 1]),
    ]
}

pub(crate) fn token(out: Vec<OutputPayload>) -> Result<i32, GenerateError> {
    match out.into_iter().next() {
        Some(OutputPayload::Bits(v)) if !v.is_empty() => Ok(v[0] as i32),
        other => Err(GenerateError::Refused(format!(
            "a trace's token came back as {other:?}"
        ))),
    }
}

pub(crate) fn logits(out: Vec<OutputPayload>) -> Result<Vec<f32>, GenerateError> {
    match out.into_iter().next() {
        Some(OutputPayload::F32(v)) => Ok(v),
        other => Err(GenerateError::Refused(format!(
            "a trace's logits came back as {other:?}"
        ))),
    }
}

/// Where the build called `build` of the model `of` ([`FixedShapeDecoder::snapshot_identity`]) begins on
/// `devices`, every weight there: `None` where the model keeps no snapshot, or none are made
/// ([`burn_tt::snapshot`]).
pub(crate) fn snapshot_point<B: TracedBackend>(
    of: Option<burn_tt::snapshot::Identity>,
    build: &str,
    devices: &[TtDevice],
) -> Result<Option<burn_tt::snapshot::Point>, GenerateError> {
    let Some(of) = of.filter(|_| burn_tt::snapshot::enabled()) else {
        return Ok(None);
    };
    for device in devices {
        B::sync(device).map_err(|e| GenerateError::Refused(format!("the weights: {e:?}")))?;
    }
    Ok(burn_tt::snapshot::Point::here(devices, &of, build))
}
