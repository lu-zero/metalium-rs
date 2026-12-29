//! The tensor primitives: data on the host, on the device, or both, and the
//! device it belongs to.
//!
//! A tensor is a shared, immutable cell with two lazily filled copies. The host
//! copy holds owned tensor bytes for input staging and explicit readback. The device copy is a buffer in the chip's GDDR (Phase 9), which the
//! device ops read and write. An op on the device leaves its result there only;
//! the first host op to need it downloads it once, and the first device op to
//! need a host tensor uploads it once. Clones share both copies -- autodiff
//! clones what it keeps for the backward pass, so what the forward pass
//! uploaded, the backward pass finds on the device.
//!
//! A 2-D transpose of a device tensor is a view: the same buffer, read
//! transposed by the device matmul, and by a host op only once downloaded.

mod buffer;
#[cfg(feature = "fusion")]
mod handle;
mod transfer;

pub use buffer::kept_made;
use buffer::KEPT_DERIVED;
pub(crate) use buffer::{Buffer, DramRef};
#[cfg(feature = "fusion")]
pub use handle::TtHandle;

use std::sync::{Arc, OnceLock};

#[cfg(feature = "distributed")]
use crate::error::TtError;
use crate::host::HostBuffer;
use burn_backend::quantization::QuantScheme;
use burn_backend::{DType, QTensorPrimitive, Shape, TensorMetadata};

use crate::server::{self, Elem};
use crate::views::Strided;

/// The device element type a Burn dtype is stored as (`isa-coverage.md`
/// D3): `F32`; `I32` -- Burn's `IntElem` here -- as its bits; a bool of any
/// store as `0`/`1`. BF16 has a separate two-byte physical storage path.
pub(crate) fn device_elem(dtype: DType) -> Option<Elem> {
    match dtype {
        DType::F32 => Some(Elem::F32),
        DType::I32 => Some(Elem::I32),
        DType::Bool(_) => Some(Elem::Bool),
        _ => None,
    }
}

/// Dtypes stored as raw two-byte physical slots (`Bf16Tensor`'s layout): BF16
/// and IEEE binary16. Movement and views treat them alike; only conversions
/// and arithmetic care which one it is.
pub(crate) fn is_half(dtype: DType) -> bool {
    matches!(dtype, DType::BF16 | DType::F16)
}
use crate::TtDevice;

/// Float, int and bool tensors share owned bytes and device buffer references.
#[derive(Clone, Debug)]
pub struct TtTensor {
    pub(crate) cell: Arc<Cell>,
    pub(crate) device: TtDevice,
}

#[derive(Debug)]
pub(crate) struct Cell {
    host: OnceLock<HostBuffer>,
    /// The device copy, uploaded at most once -- shared by the cells of a
    /// reshape that keeps the stored matrix ([`TtTensor::reshaped_host`]),
    /// so a parameter reshaped on every forward pass (a bias) is uploaded
    /// once, by whichever of them meets the device first.
    dram: Arc<OnceLock<DramRef>>,
    /// For a view of another tensor's device buffer that is not a plain
    /// copy of it (`views`): where each element lies. The device copy is
    /// then made from it, on the card where it can be, when an op needs the
    /// tensor as a matrix ([`TtTensor::dram`]).
    strided: Option<Strided>,
    shape: Shape,
    dtype: DType,
    /// Tensors made from this one and kept ([`TtTensor::derived`]): a
    /// convolution's weights relaid for its product, made once per parameter
    /// rather than once per forward pass.
    derived: std::sync::Mutex<Vec<(String, TtTensor)>>,
    /// A host-only mixture-of-experts matrix to be dealt by expert when it is uploaded
    /// (`crate::tp::place_experts`): `(dim, experts)`. Its first upload then sends each card its
    /// own half ([`server::store_experts`]), packed if it is stored in a block format.
    deal: OnceLock<(usize, usize)>,
}

impl TtTensor {
    /// A host tensor.
    pub(crate) fn new(inner: HostBuffer, device: TtDevice) -> Self {
        crate::report::made(false);
        let (shape, dtype) = (inner.shape(), inner.dtype());
        let host = OnceLock::new();
        let _ = host.set(inner);
        TtTensor {
            cell: Arc::new(Cell {
                host,
                dram: Arc::new(OnceLock::new()),
                strided: None,
                shape,
                dtype,
                derived: Default::default(),
                deal: OnceLock::new(),
            }),
            device,
        }
    }

    /// A device tensor, of `shape` (the buffer's, or its transpose's) and
    /// `dtype` -- one [`device_elem`] stores.
    pub(crate) fn on_device(dram: DramRef, shape: Shape, dtype: DType, device: TtDevice) -> Self {
        debug_assert!(
            is_half(dtype) || device_elem(dtype).is_some(),
            "{dtype:?} is not stored on the device"
        );
        crate::report::made(true);
        let cell = OnceLock::new();
        let _ = cell.set(dram);
        TtTensor {
            cell: Arc::new(Cell {
                host: OnceLock::new(),
                dram: Arc::new(cell),
                strided: None,
                shape,
                dtype,
                derived: Default::default(),
                deal: OnceLock::new(),
            }),
            device,
        }
    }

    /// An F32 tensor of `shape` that is the view `v` of a device buffer: a
    /// plain device tensor if the view is one, else a strided view
    /// materialised when an op needs it as a matrix.
    pub(crate) fn view(v: Strided, shape: Shape, dtype: DType, device: TtDevice) -> Self {
        if let Some(d) = v.as_plain(&shape.to_vec()) {
            return Self::on_device(d, shape, dtype, device);
        }
        crate::report::made(true);
        TtTensor {
            cell: Arc::new(Cell {
                host: OnceLock::new(),
                dram: Arc::new(OnceLock::new()),
                strided: Some(v),
                shape,
                dtype,
                derived: Default::default(),
                deal: OnceLock::new(),
            }),
            device,
        }
    }

    /// A tensor of `shape` and `dtype` on `device` whose data is not there yet: a collective's
    /// result handed out before the collective completes ([`crate::distributed`]). It has
    /// neither a host nor a device copy until [`TtTensor::fulfil`] gives it one; reading it
    /// before then panics.
    #[cfg(feature = "distributed")]
    pub(crate) fn pending(shape: Shape, dtype: DType, device: TtDevice) -> Self {
        crate::report::made(true);
        TtTensor {
            cell: Arc::new(Cell {
                host: OnceLock::new(),
                dram: Arc::new(OnceLock::new()),
                strided: None,
                shape,
                dtype,
                derived: Default::default(),
                deal: OnceLock::new(),
            }),
            device,
        }
    }

    /// Give a [`TtTensor::pending`] tensor `from`'s device copy: every clone of it, wherever
    /// it was stored, now reads `from`'s data. `from` must have its shape, dtype and device.
    #[cfg(feature = "distributed")]
    pub(crate) fn fulfil(&self, from: &TtTensor) -> Result<(), TtError> {
        if from.device != self.device
            || from.cell.shape != self.cell.shape
            || from.cell.dtype != self.cell.dtype
        {
            return Err(TtError::Device(format!(
                "a collective's result ({:?} {:?} on {}) does not fit its pending tensor \
                 ({:?} {:?} on {})",
                from.cell.shape.to_vec(),
                from.cell.dtype,
                from.device,
                self.cell.shape.to_vec(),
                self.cell.dtype,
                self.device
            )));
        }
        let dram = from.to_dram().clone();
        self.cell
            .dram
            .set(dram)
            .map_err(|_| TtError::Device("a pending tensor was fulfilled twice".into()))
    }

    /// The tensor `make` derives from this one, made once and kept beside it
    /// under `key` (which names what `make` does): a parameter's relayout,
    /// reused by every forward pass. Not kept -- made each time -- while the
    /// device is capturing a training step (its replays write the parameters
    /// in place, so they must recompute it) or once
    /// this tensor's buffer has been written in place (`copy_into`, a trace's
    /// replays: what was derived could be stale), and not for a host tensor.
    pub(crate) fn derived(
        &self,
        key: String,
        make: impl FnOnce(&TtTensor) -> TtTensor,
    ) -> TtTensor {
        let id = match (self.cell.dram.get(), &self.cell.strided) {
            (Some(d), _) => Some(d.buffer.id),
            (None, Some(v)) => Some(v.src.buffer.id),
            (None, None) => None,
        };
        // A host tensor's device copy is made here, so what is derived from it
        // can be kept from the first use.
        let id = id.or_else(|| {
            (self.is_stored_f32() && server::supports_dram(self.device))
                .then(|| self.to_dram().buffer.id)
        });
        let keep = id.is_some_and(|id| !server::is_written_in_place(id))
            && !crate::trace::capturing_training(self.device);
        if !keep {
            self.cell
                .derived
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clear();
            return make(self);
        }
        {
            let kept = self.cell.derived.lock().unwrap_or_else(|p| p.into_inner());
            if let Some((_, t)) = kept.iter().find(|(k, _)| *k == key) {
                return t.clone();
            }
        }
        // Kept, it outlives a capture open now.
        struct Keep(TtDevice);
        impl Drop for Keep {
            fn drop(&mut self) {
                server::keep_past_capture(self.0, false);
            }
        }
        server::keep_past_capture(self.device, true);
        let t = {
            let _keep = Keep(self.device);
            make(self)
        };
        self.cell
            .derived
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((key, t.clone()));
        KEPT_DERIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        t
    }

    /// Is this a 2-D transposed view of a device buffer?
    pub(crate) fn is_transposed(&self) -> bool {
        self.cell.dram.get().is_some_and(|d| d.transposed)
    }

    /// Is this a strided view not yet made a matrix?
    pub(crate) fn is_view(&self) -> bool {
        self.cell.strided.is_some() && self.cell.dram.get().is_none()
    }

    /// This tensor's device copy as a view, without materialising anything:
    /// its own view, or a plain view of its device copy. `None` if it has
    /// neither.
    ///
    /// A broadcast view ([`Strided::broadcast`]) is made a matrix first: a consumer that reads
    /// one where it lies asks for it by [`TtTensor::as_broadcast`], and every other one sees the
    /// copy it always saw.
    #[track_caller]
    pub(crate) fn as_strided(&self) -> Option<Strided> {
        if let Some(d) = self.cell.dram.get() {
            return Some(Strided::of(d.current(), &self.cell.shape.to_vec()));
        }
        let v = self.cell.strided.clone();
        if let Some(v) = &v {
            v.src.current();
            if v.unbroadcast(&self.cell.shape.to_vec()).is_some() {
                let d = self.to_dram();
                return Some(Strided::of(d.current(), &self.cell.shape.to_vec()));
            }
        }
        v
    }

    /// This tensor's view as it is, a broadcast view included, without making anything a
    /// matrix: its own view, or a plain view of its device copy. `None` if it has neither.
    pub(crate) fn as_view_unmade(&self) -> Option<Strided> {
        if let Some(d) = self.cell.dram.get() {
            return Some(Strided::of(d.current(), &self.cell.shape.to_vec()));
        }
        let v = self.cell.strided.clone()?;
        v.src.current();
        Some(v)
    }

    /// If this tensor is a broadcast view not yet made a matrix: the tensor it repeats (a view,
    /// nothing copied), whose broadcast to this tensor's shape this tensor is.
    pub(crate) fn as_broadcast(&self) -> Option<TtTensor> {
        if self.cell.dram.get().is_some() {
            return None;
        }
        let v = self.cell.strided.as_ref()?;
        let (u, from) = v.unbroadcast(&self.cell.shape.to_vec())?;
        v.src.current();
        Some(TtTensor::view(
            u,
            Shape::from(from),
            self.cell.dtype,
            self.device,
        ))
    }

    /// Does this tensor have device storage and, so far, no host copy?
    /// Residency gates check this alongside traffic to distinguish device
    /// results from host input construction and layout packing.
    pub fn computed_on_device(&self) -> bool {
        (self.cell.dram.get().is_some() || self.cell.strided.is_some())
            && self.cell.host.get().is_none()
    }

    pub(crate) fn physical_storage(&self) -> crate::storage::StorageFormat {
        self.cell
            .dram
            .get()
            .map(|d| d.buffer.storage)
            .or_else(|| self.cell.strided.as_ref().map(|v| v.src.buffer.storage))
            .unwrap_or_default()
    }

    /// `self` reshaped on the host to `shape`, which is stored as the same
    /// matrix ([`stored_dims`]): the new tensor holds `host` (the host copy
    /// reshaped) and shares `self`'s device-copy slot, so one upload serves
    /// both. Only for a tensor with no device copy yet, or an untransposed
    /// one -- a transposed view's buffer is not the reshape's.
    pub(crate) fn reshaped_host(&self, host: HostBuffer, shape: Shape) -> TtTensor {
        debug_assert_eq!(stored_dims(&shape.to_vec()), self.stored());
        debug_assert!(self.dram().is_none_or(|d| !d.transposed));
        crate::report::made(false);
        let h = OnceLock::new();
        let _ = h.set(host);
        TtTensor {
            cell: Arc::new(Cell {
                host: h,
                dram: self.cell.dram.clone(),
                strided: None,
                shape,
                dtype: self.cell.dtype,
                derived: Default::default(),
                deal: OnceLock::new(),
            }),
            device: self.device,
        }
    }

    /// An F32 tensor the device can hold: any rank but zero, not empty, as the
    /// matrix [`stored_dims`] gives. What the element-wise path takes.
    pub(crate) fn is_stored_f32(&self) -> bool {
        self.cell.dtype == DType::F32
            && stored_dims(&self.cell.shape.to_vec()).is_some_and(|[r, c]| r > 0 && c > 0)
    }

    /// A tensor of any dtype the device stores ([`device_elem`]), of any rank
    /// but zero and not empty: what views and residency take.
    pub(crate) fn is_storable(&self) -> bool {
        (is_half(self.cell.dtype) || device_elem(self.cell.dtype).is_some())
            && stored_dims(&self.cell.shape.to_vec()).is_some_and(|[r, c]| r > 0 && c > 0)
    }

    /// A rank-2 tensor of a stored dtype.
    pub(crate) fn is_storable_matrix(&self) -> bool {
        (is_half(self.cell.dtype) || device_elem(self.cell.dtype).is_some())
            && self.cell.shape.num_dims() == 2
    }

    /// The device element type this tensor is (or would be) stored as.
    pub(crate) fn elem(&self) -> Option<Elem> {
        device_elem(self.cell.dtype)
    }

    /// The matrix this tensor is (or would be) stored as on the device.
    pub(crate) fn stored(&self) -> Option<[usize; 2]> {
        stored_dims(&self.cell.shape.to_vec())
    }

    /// A rank-2 F32 tensor: what the device path takes.
    pub(crate) fn is_matrix_f32(&self) -> bool {
        self.cell.dtype == DType::F32 && self.cell.shape.num_dims() == 2
    }
}

impl TensorMetadata for TtTensor {
    fn dtype(&self) -> DType {
        self.cell.dtype
    }
    fn shape(&self) -> Shape {
        self.cell.shape.clone()
    }
    fn rank(&self) -> usize {
        self.cell.shape.num_dims()
    }
}

/// Metadata required by Burn's quantized primitive interface.
/// Quantized construction and computation are explicitly unsupported.
#[derive(Clone, Debug)]
pub struct TtQTensor {
    pub(crate) shape: Shape,
    pub(crate) scheme: QuantScheme,
    pub(crate) device: TtDevice,
}

impl TensorMetadata for TtQTensor {
    fn dtype(&self) -> DType {
        DType::QFloat(self.scheme)
    }
    fn shape(&self) -> Shape {
        self.shape.clone()
    }
    fn rank(&self) -> usize {
        self.shape.num_dims()
    }
}

impl QTensorPrimitive for TtQTensor {
    fn scheme(&self) -> &QuantScheme {
        &self.scheme
    }
    fn default_scheme() -> QuantScheme {
        QuantScheme::default()
    }
}

impl TtTensor {
    pub(crate) fn reshaped(self, shape: Shape) -> Self {
        if self.shape() == shape {
            self
        } else {
            crate::ops::reshaped(self, shape)
        }
    }
}

impl TtQTensor {
    pub(crate) fn reshaped(mut self, shape: Shape) -> Self {
        self.shape = shape;
        self
    }
}

/// How a tensor of `shape` is laid out on the device: the matrix
/// `[product of the leading dimensions, last dimension]`, rank 1 as one row.
/// Row-major order is the same either way, so a reshape that keeps this
/// matrix is a view, and an element-wise op between two tensors of one
/// shape is the op on their matrices. `None` for a scalar (rank 0).
pub(crate) fn stored_dims(shape: &[usize]) -> Option<[usize; 2]> {
    let (&last, leading) = shape.split_last()?;
    Some([leading.iter().product(), last])
}

#[cfg(test)]
mod tests {
    use super::buffer::PlainTranspose;
    use super::{stored_dims, Buffer, DramRef};
    use std::sync::Arc;

    /// A transposed handle over a `[8, 8]` F32 buffer `id` on a test-only device `device`.
    fn transposed(id: u64, device: u16) -> DramRef {
        let buffer = Arc::new(Buffer {
            id,
            device: crate::TtDevice::new(device),
            rows: 8,
            cols: 8,
            parent: None,
            storage: crate::storage::StorageFormat::F32,
            plain: Default::default(),
        });
        let d = DramRef::of(buffer.clone(), true, 0);
        // Never dropped: dropping would free the buffer on a device no one attached.
        std::mem::forget(buffer);
        d
    }

    #[test]
    fn a_tensor_is_stored_as_its_leading_dimensions_by_its_last() {
        assert_eq!(stored_dims(&[]), None);
        assert_eq!(stored_dims(&[128]), Some([1, 128]));
        assert_eq!(stored_dims(&[64, 10]), Some([64, 10]));
        assert_eq!(stored_dims(&[2, 3, 4]), Some([6, 4]));
        assert_eq!(stored_dims(&[2, 0, 4]), Some([0, 4]));
    }

    #[test]
    fn a_plain_transpose_is_made_on_the_second_read_and_kept() {
        let b = transposed(u64::MAX, u16::MAX);
        let copy = transposed(u64::MAX - 1, u16::MAX - 1);
        let made = std::cell::Cell::new(0);
        let transpose = || {
            made.set(made.get() + 1);
            copy.clone()
        };
        // Read once, transposed as it lies: a copy first would read it twice.
        let first = b.plain_for_matmul(transpose);
        assert_eq!(first.buffer.id, b.buffer.id);
        assert!(first.transposed);
        assert_eq!(made.get(), 0);
        // The second read makes the copy and keeps it.
        let second = b.plain_for_matmul(transpose);
        assert_eq!(second.buffer.id, copy.buffer.id);
        assert_eq!(made.get(), 1);
        // Later reads return the kept copy, without another transpose.
        let third = b.plain_for_matmul(transpose);
        assert_eq!(third.buffer.id, copy.buffer.id);
        assert_eq!(made.get(), 1);
        assert!(matches!(
            *b.buffer.plain.lock().unwrap(),
            PlainTranspose::Kept(_)
        ));
    }

    #[test]
    fn a_training_capture_forgets_a_kept_plain_transpose() {
        let b = transposed(u64::MAX - 2, u16::MAX - 2);
        let copy = transposed(u64::MAX - 3, u16::MAX - 3);
        let made = std::cell::Cell::new(0);
        let transpose = || {
            made.set(made.get() + 1);
            copy.clone()
        };
        let _ = b.plain_for_matmul(transpose);
        assert_eq!(b.plain_for_matmul(transpose).buffer.id, copy.buffer.id);
        assert_eq!(made.get(), 1);
        {
            let capture = crate::trace::Capturing::new(crate::TtDevice::new(u16::MAX - 2), true);
            // A training capture's replays write its parameters: nothing is kept.
            let during = b.plain_for_matmul(transpose);
            assert_eq!(during.buffer.id, b.buffer.id);
            assert!(during.transposed);
            assert_eq!(made.get(), 1);
            drop(capture);
        }
        // Restarted: read once as it lies, then the copy again.
        assert_eq!(b.plain_for_matmul(transpose).buffer.id, b.buffer.id);
        assert_eq!(made.get(), 1);
        assert_eq!(b.plain_for_matmul(transpose).buffer.id, copy.buffer.id);
        assert_eq!(made.get(), 2);
    }
}
