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

use std::sync::{Arc, OnceLock};

use crate::error::TtError;
use crate::host::HostBuffer;
use burn_backend::quantization::QuantScheme;
use burn_backend::{DType, QTensorPrimitive, Shape, TensorData, TensorMetadata};

use crate::server::{self, BufferId, Elem};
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

/// A device buffer, read transposed or not.
#[derive(Clone, Debug)]
pub(crate) struct DramRef {
    pub(crate) buffer: Arc<Buffer>,
    pub(crate) transposed: bool,
    /// The generation of the buffer's contents this handle names: how many times a capture
    /// had written the buffer (its [`Buffer::root`]) in place when the handle was made
    /// ([`server::write_generation`]). A handle made from another carries its generation, so
    /// a view taken before a write stays behind it; a new buffer's handles are 0.
    pub(crate) generation: u64,
}

/// A row-major `[rows, cols]` matrix of stored device elements, freed when the last
/// tensor using it goes.
#[derive(Debug)]
pub(crate) struct Buffer {
    pub(crate) id: BufferId,
    pub(crate) device: TtDevice,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    /// For a view: the buffer whose slots it reads. Held, never read: the
    /// parent's slots are freed only once every view of them has gone.
    #[allow(dead_code)]
    pub(crate) parent: Option<Arc<Buffer>>,
    pub(crate) storage: crate::storage::StorageFormat,
    /// This buffer as a plain matrix of its transpose, for a matmul that reads it
    /// transposed as `B` ([`DramRef::plain_for_matmul`]).
    pub(crate) plain: std::sync::Mutex<PlainTranspose>,
}

/// A buffer's transpose, kept once it has been read transposed as a matmul's `B`
/// twice: the mover transposes a tile it reads transposed one datum at a time
/// (`READ_TRANSPOSED`, about 10 us a tile on silicon), so a weight used as `x @ W^T`
/// every step -- a tied output head -- is transposed once instead of every step.
#[derive(Debug, Default)]
pub(crate) enum PlainTranspose {
    /// Never read transposed as a matmul's `B`.
    #[default]
    Unread,
    /// Read once, transposed as it lies: a copy now would read it twice.
    ReadOnce,
    /// Read twice or more: the kept plain transpose.
    Kept(DramRef),
}

impl Buffer {
    /// The buffer whose slots this one reads: itself, or its parent's root for a view.
    pub(crate) fn root(&self) -> &Buffer {
        let mut b = self;
        while let Some(p) = &b.parent {
            b = p;
        }
        b
    }
}

impl DramRef {
    /// A handle over `buffer` (`transposed` as it is read) that names `generation` of its
    /// contents: the handle it was made from's ([`DramRef::generation`]).
    pub(crate) fn of(buffer: Arc<Buffer>, transposed: bool, generation: u64) -> Self {
        DramRef {
            buffer,
            transposed,
            generation,
        }
    }

    /// This handle, refused by name if a capture has written its buffer in place since the
    /// handle was made (`docs/guide/attention.md`): a read of a cache the step
    /// already overwrote, or of a view of it taken before the write, which would read rows
    /// from the step's future. Only a buffer the open capture owns as its state
    /// ([`server::donated_since`]) is written in place, so for every other buffer this is one
    /// atomic load.
    #[track_caller]
    pub(crate) fn current(&self) -> &Self {
        let root = self.buffer.root();
        if let Some(base) = server::donated_since(root.id) {
            let now = server::write_generation(root.id);
            if self.generation.max(base) < now {
                panic!(
                    "burn-tt: a read of buffer {} ([{}, {}]) after this capture wrote it in place: \
                     a state tensor (a cache) read after its own write, or a view of it taken \
                     before the write. Read the tensor the write returned.",
                    root.id, root.rows, root.cols
                );
            }
        }
        self
    }
    /// What a matmul reads as `B`: this, or for a transposed view of a buffer that
    /// another use has already read this way, that buffer's transpose as a plain
    /// matrix, made by `transpose` (a block copy) and kept beside the buffer while
    /// it lives. Never kept for a buffer written after it was made (a trace's input,
    /// a `copy_into` target) or while a training step is captured (whose replays
    /// write the parameters), as `TtTensor::derived` decides.
    pub(crate) fn plain_for_matmul(&self, transpose: impl FnOnce() -> DramRef) -> DramRef {
        let b = &self.buffer;
        if !self.transposed || b.parent.is_some() || b.storage != crate::storage::StorageFormat::F32
        {
            return self.clone();
        }
        let mut plain = b.plain.lock().unwrap_or_else(|p| p.into_inner());
        if server::is_written_in_place(b.id) || crate::trace::capturing_training(b.device) {
            *plain = PlainTranspose::Unread;
            return self.clone();
        }
        match *plain {
            PlainTranspose::Kept(ref copy) => copy.clone(),
            PlainTranspose::Unread => {
                *plain = PlainTranspose::ReadOnce;
                self.clone()
            }
            PlainTranspose::ReadOnce => {
                let copy = transpose();
                *plain = PlainTranspose::Kept(copy.clone());
                KEPT_TRANSPOSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                copy
            }
        }
    }
}

static KEPT_TRANSPOSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static KEPT_DERIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What this process has made and kept beside its sources so far: `(transposes, derived)`, a
/// weight's plain transpose for a product ([`DramRef::plain_for_matmul`]) and a tensor made from
/// another and kept ([`TtTensor::derived`]). A trace build's warm-ups exist to make these before
/// its captures (`tt_models::generate`); a capture that makes one read what a warm-up missed.
pub fn kept_made() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (KEPT_TRANSPOSES.load(Relaxed), KEPT_DERIVED.load(Relaxed))
}

impl Drop for Buffer {
    fn drop(&mut self) {
        server::free(self.device, self.id);
    }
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
    /// Ensure the tensor is uploaded and resident in the device's GDDR memory.
    pub fn ensure_resident(&self) {
        let _ = self.to_dram();
    }

    /// Read the tensor's current data directly from the device's GDDR buffer,
    /// bypassing any cached initial host copy.
    pub fn download_device(&self) -> TensorData {
        if self.storage_format() != crate::storage::StorageFormat::F32 {
            return self
                .clone()
                .with_storage(crate::storage::StorageFormat::F32)
                .download_device();
        }
        let d = self
            .dram()
            .expect("a tensor to download from device must have a device copy");
        let (r, c) = (d.buffer.rows, d.buffer.cols);
        fn transposed<T: Copy + Default>(v: Vec<T>, t: bool, r: usize, c: usize) -> Vec<T> {
            if !t {
                return v;
            }
            let mut out = vec![T::default(); v.len()];
            for i in 0..r {
                for j in 0..c {
                    out[j * r + i] = v[i * c + j];
                }
            }
            out
        }
        let shape = self.cell.shape.clone();
        if is_half(self.cell.dtype) {
            let bits = server::download_bf16(self.device, d.buffer.id, r, c);
            let bits = transposed(bits, d.transposed, r, c);
            let mut data = TensorData::new(bits, shape);
            data.dtype = self.cell.dtype;
            data
        } else {
            match device_elem(self.cell.dtype) {
                Some(Elem::F32) => {
                    let v = server::download(self.device, d.buffer.id, r, c);
                    TensorData::new(transposed(v, d.transposed, r, c), shape)
                }
                Some(elem) => {
                    let v = server::download_bits(self.device, d.buffer.id, r, c);
                    let v = transposed(v, d.transposed, r, c);
                    if elem == Elem::I32 {
                        TensorData::new(v.into_iter().map(|b| b as i32).collect::<Vec<_>>(), shape)
                    } else {
                        TensorData::new(v.into_iter().map(|b| b != 0).collect::<Vec<_>>(), shape)
                    }
                }
                None => unreachable!("device_elem supported for storable tensors"),
            }
        }
    }

    /// The host copy, downloaded the first time it is needed.
    ///
    /// # Panics
    ///
    /// If the download fails: host-side ops cannot return an error. A
    /// readback that can ([`TtTensor::try_host`]) reports it instead.
    pub(crate) fn host(&self) -> &HostBuffer {
        self.try_host().unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`TtTensor::host`], returning the failure of the download.
    pub(crate) fn try_host(&self) -> Result<&HostBuffer, TtError> {
        if let Some(h) = self.cell.host.get() {
            return Ok(h);
        }
        // `OnceLock::get_or_try_init` is unstable: load outside the lock. A
        // concurrent loader's copy is the same data; the first one stays.
        let loaded = self.load_host()?;
        Ok(self.cell.host.get_or_init(|| loaded))
    }

    fn load_host(&self) -> Result<HostBuffer, TtError> {
        if self.storage_format() != crate::storage::StorageFormat::F32 {
            return Ok(self
                .clone()
                .with_storage(crate::storage::StorageFormat::F32)
                .try_host()?
                .clone());
        }
        if let (None, Some(v)) = (self.cell.dram.get(), &self.cell.strided) {
            if !self.materialises_on_device(v) {
                return self.gathered(v);
            }
        }
        let d = self
            .dram()
            .expect("a tensor with no host copy has a device copy");
        if std::env::var_os("TT_TRACE_FALLBACK").is_some() {
            eprintln!(
                "burn-tt: downloading {:?}{} for a host op\n{}",
                self.cell.shape.to_vec(),
                if d.transposed { " (transposed)" } else { "" },
                std::backtrace::Backtrace::force_capture()
            );
        }
        let (r, c) = (d.buffer.rows, d.buffer.cols);
        fn transposed<T: Copy + Default>(v: Vec<T>, t: bool, r: usize, c: usize) -> Vec<T> {
            if !t {
                return v;
            }
            let mut out = vec![T::default(); v.len()];
            for i in 0..r {
                for j in 0..c {
                    out[j * r + i] = v[i * c + j];
                }
            }
            out
        }
        let shape = self.cell.shape.clone();
        let data = if is_half(self.cell.dtype) {
            let bits = server::try_download_bf16(self.device, d.buffer.id, r, c)?;
            let bits = transposed(bits, d.transposed, r, c);
            // Construct typed bytes; explicit readback performs no arithmetic.
            let mut data = TensorData::new(bits, shape);
            data.dtype = self.cell.dtype;
            data
        } else {
            match device_elem(self.cell.dtype) {
                Some(Elem::F32) => {
                    let v = server::try_download(self.device, d.buffer.id, r, c)?;
                    TensorData::new(transposed(v, d.transposed, r, c), shape)
                }
                Some(elem) => {
                    let v = server::try_download_bits(self.device, d.buffer.id, r, c)?;
                    let v = transposed(v, d.transposed, r, c);
                    if elem == Elem::I32 {
                        TensorData::new(v.into_iter().map(|b| b as i32).collect::<Vec<_>>(), shape)
                    } else {
                        TensorData::new(v.into_iter().map(|b| b != 0).collect::<Vec<_>>(), shape)
                            .convert_dtype(self.cell.dtype)
                    }
                }
                None => unreachable!("only a stored dtype has a device copy"),
            }
        };
        Ok(HostBuffer::from_data(data))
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

    /// The host copy, owned: taken if this is the only reference to it.
    ///
    /// # Panics
    ///
    /// If the download fails; see [`TtTensor::try_into_host`].
    pub(crate) fn into_host(self) -> HostBuffer {
        self.try_into_host().unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`TtTensor::into_host`], returning the failure of the download.
    pub(crate) fn try_into_host(self) -> Result<HostBuffer, TtError> {
        match Arc::try_unwrap(self.cell) {
            Ok(cell) if cell.host.get().is_some() => Ok(cell.host.into_inner().expect("checked")),
            Ok(cell) => Ok(TtTensor {
                cell: Arc::new(cell),
                device: self.device,
            }
            .try_host()?
            .clone()),
            Err(cell) => Ok(TtTensor {
                cell,
                device: self.device,
            }
            .try_host()?
            .clone()),
        }
    }

    /// The device copy, if there is one already -- or, for a strided view,
    /// made now ([`TtTensor::to_dram`]).
    #[track_caller]
    pub(crate) fn dram(&self) -> Option<&DramRef> {
        match (self.cell.dram.get(), &self.cell.strided) {
            (Some(d), _) => Some(d.current()),
            (None, Some(_)) => Some(self.to_dram()),
            (None, None) => None,
        }
    }

    /// A BF16 tensor still only on the host, widened to F32 there (exact: a
    /// BF16 value is an F32 value with the low 16 bits zero) and uploaded
    /// once, as F32. `None` once it has a device copy, or for a view.
    ///
    /// Casting such a tensor on the card would upload the BF16 original
    /// first, write the F32 copy beside it and free the original, leaving a
    /// hole beside every widened table: a large one could then find no
    /// contiguous run (Gemma 4's 11.3 GB table).
    pub(crate) fn widened_on_host(&self) -> Option<TtTensor> {
        if self.cell.dtype != DType::BF16
            || self.cell.dram.get().is_some()
            || self.cell.strided.is_some()
            || !self.is_storable()
            || !server::supports_dram(self.device)
        {
            return None;
        }
        // Through the bits, not `TensorData::convert`: `half` quiets a
        // signalling NaN as it widens, and the card keeps every payload.
        let mut data = self.cell.host.get()?.clone().into_data();
        data.dtype = DType::U16;
        let values: Vec<f32> = data
            .to_vec::<u16>()
            .expect("two-byte storage bits")
            .into_iter()
            .map(|b| f32::from_bits(u32::from(b) << 16))
            .collect();
        let data = TensorData::new(values, self.cell.shape.clone());
        let widened = TtTensor::new(HostBuffer::from_data(data), self.device);
        let dram = widened.to_dram().clone();
        Some(TtTensor::on_device(
            dram,
            self.cell.shape.clone(),
            DType::F32,
            self.device,
        ))
    }

    /// Deal this host-only matrix by expert when it is uploaded (`crate::tp::place_experts`):
    /// `false` if it is on the device already (then dealt there) or is not a plain host matrix.
    pub(crate) fn deal_on_upload(&self, dim: usize, experts: usize) -> bool {
        if self.host_only_f32().is_none() || self.cell.shape.num_dims() != 2 {
            return false;
        }
        let _ = self.cell.deal.set((dim, experts));
        self.cell.deal.get() == Some(&(dim, experts))
    }

    /// How this host-only matrix is dealt when it is uploaded, if it is.
    pub(crate) fn deal(&self) -> Option<(usize, usize)> {
        self.cell.deal.get().copied()
    }

    /// A host-only F32 tensor's row-major data, shared, and its stored `[rows, cols]`: no device
    /// copy yet, not a view. What [`TtTensor::with_storage`] packs on the host and uploads packed.
    pub(crate) fn host_only_f32(&self) -> Option<(Arc<TensorData>, [usize; 2])> {
        if self.cell.dtype != DType::F32
            || self.cell.dram.get().is_some()
            || self.cell.strided.is_some()
            || !self.is_storable()
            || !server::supports_dram(self.device)
        {
            return None;
        }
        let host = self.cell.host.get()?;
        let dims = stored_dims(&self.cell.shape.to_vec())?;
        (host.dtype() == DType::F32 && host.shape().num_elements() == dims[0] * dims[1])
            .then(|| (host.shared(), dims))
    }

    /// Can this view be materialized by native copies or word repacking?
    fn materialises_on_device(&self, _v: &Strided) -> bool {
        self.is_storable() && server::supports_dram(self.device)
    }

    /// A strided view's elements, on the host: its source downloaded and
    /// read through the strides.
    fn gathered(&self, v: &Strided) -> Result<HostBuffer, TtError> {
        let b = &v.src.buffer;
        if std::env::var_os("TT_TRACE_FALLBACK").is_some() {
            eprintln!(
                "burn-tt: downloading [{}, {}] to read a {:?} view of it on the host\n{}",
                b.rows,
                b.cols,
                self.cell.shape.to_vec(),
                std::backtrace::Backtrace::force_capture()
            );
        }
        let src = server::try_download(self.device, b.id, b.rows, b.cols)?;
        let shape = self.cell.shape.to_vec();
        let n: usize = shape.iter().product();
        let values: Vec<f32> = (0..n)
            .map(|f| {
                let [r, c] = v.at(&shape, f);
                src[r * b.cols + c]
            })
            .collect();
        Ok(HostBuffer::from_data(TensorData::new(values, shape)))
    }

    /// The device copy, uploaded the first time it is needed, as the matrix
    /// [`stored_dims`] gives. Only for an F32 tensor of rank one or more:
    /// callers check [`TtTensor::is_stored_f32`] (or the stricter
    /// [`TtTensor::is_matrix_f32`]).
    #[track_caller]
    pub(crate) fn to_dram(&self) -> &DramRef {
        self.cell
            .dram
            .get_or_init(|| {
                let [rows, cols] =
                    stored_dims(&self.cell.shape.to_vec()).expect("callers check the rank");
                if let Some(v) = &self.cell.strided {
                    v.src.current();
                    let shape = self.cell.shape.to_vec();
                    let device = self.device;
                    // A broadcast view: the tensor it repeats copied out as `expand` always did.
                    if let Some(source) = self.as_broadcast() {
                        let full = crate::ops::expanded(&source, self.cell.shape.clone(), "expand");
                        return crate::ops::plain_dram(&full);
                    }
                    let owned = |(id, dims): (BufferId, [usize; 2])| DramRef {
                        buffer: Arc::new(Buffer {
                            id,
                            device,
                            rows: dims[0],
                            cols: dims[1],
                            parent: None,
                            storage: crate::storage::StorageFormat::F32,
                            plain: Default::default(),
                        }),
                        transposed: false,
                        generation: 0,
                    };
                    // (`views::split_row_on`) A moved row or a read view where the view is one.
                    let moves_rows = crate::views::split_row_on()
                        && v.src.buffer.storage == crate::storage::StorageFormat::F32;
                    if let Some((first, r, c)) = v.row_prefix(&shape).filter(|_| moves_rows) {
                        // The same slots, nothing copied; the source kept alive by the view.
                        let (id, dims) = server::read_view(device, v.src.buffer.id, first, r, c);
                        return DramRef {
                            buffer: Arc::new(Buffer {
                                id,
                                device,
                                rows: dims[0],
                                cols: dims[1],
                                parent: Some(v.src.buffer.clone()),
                                storage: crate::storage::StorageFormat::F32,
                                plain: Default::default(),
                            }),
                            transposed: false,
                            generation: v.src.generation,
                        };
                    }
                    if let Some(moves) = v.tile_moves(&shape, &shape) {
                        return owned(server::copy_blocks(
                            device,
                            v.src.buffer.id,
                            moves,
                            [rows, cols],
                        ));
                    }
                    if let Some(s) = v.row_split(&shape, &shape).filter(|_| moves_rows) {
                        return owned(server::split_row(device, v.src.buffer.id, s));
                    }
                    let sources = (0..self.cell.shape.num_elements())
                        .map(|f| v.at(&shape, f))
                        .collect();
                    return owned(server::repack(
                        device,
                        v.src.buffer.id,
                        sources,
                        [rows, cols],
                    ));
                }
                // Values are shared with the upload, which runs on the device's server thread, not
                // copied; ints and bools become words here.
                let span = crate::startup::span(crate::startup::Stage::HostCopy);
                span.bytes((self.cell.shape.num_elements() * self.cell.dtype.size()) as u64);
                let data = self.host().shared();
                let id = if is_half(self.cell.dtype) {
                    server::upload_bf16(self.device, data, rows, cols)
                } else {
                    match device_elem(self.cell.dtype) {
                        Some(Elem::F32) => match self.deal() {
                            // Dealt by expert as it goes up: each card its half, as F32.
                            Some((dim, experts)) => server::store_experts(
                                self.device,
                                data,
                                [rows, cols],
                                dim,
                                experts,
                                None,
                            ),
                            None => server::upload(self.device, data, rows, cols),
                        },
                        Some(Elem::I32) => {
                            let v = data
                                .to_vec::<i32>()
                                .expect("an I32 tensor reads back as i32");
                            let bits = v.into_iter().map(|x| x as u32).collect();
                            server::upload_bits(self.device, bits, rows, cols, Elem::I32)
                        }
                        Some(Elem::Bool) => {
                            let v = burn_backend::TensorData::clone(&data)
                                .convert_dtype(DType::Bool(burn_backend::BoolStore::Native))
                                .to_vec::<bool>()
                                .expect("a bool tensor reads back as bool");
                            let bits = v.into_iter().map(u32::from).collect();
                            server::upload_bits(self.device, bits, rows, cols, Elem::Bool)
                        }
                        Some(Elem::Packed(_)) | None => panic!(
                            "callers check the dtype: {:?} is not stored",
                            self.cell.dtype
                        ),
                    }
                };
                DramRef {
                    buffer: Arc::new(Buffer {
                        id,
                        device: self.device,
                        rows,
                        cols,
                        parent: None,
                        storage: crate::storage::StorageFormat::F32,
                        plain: Default::default(),
                    }),
                    transposed: false,
                    generation: 0,
                }
            })
            .current()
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

#[cfg(feature = "fusion")]
#[derive(Clone, Debug)]
pub enum TtHandle {
    Tensor(TtTensor),
    Quantized(TtQTensor),
}

#[cfg(feature = "fusion")]
impl From<TtTensor> for TtHandle {
    fn from(t: TtTensor) -> Self {
        TtHandle::Tensor(t)
    }
}

#[cfg(feature = "fusion")]
impl From<TtQTensor> for TtHandle {
    fn from(q: TtQTensor) -> Self {
        TtHandle::Quantized(q)
    }
}

#[cfg(feature = "fusion")]
impl burn_ir::BackendIr for crate::TtBackend {
    type Handle = TtHandle;

    fn float_tensor(
        handle: burn_ir::TensorHandle<Self::Handle>,
    ) -> burn_backend::tensor::FloatTensor<Self> {
        match handle.handle {
            TtHandle::Tensor(t) => t.reshaped(handle.shape),
            _ => panic!("expected float tensor handle"),
        }
    }

    fn int_tensor(
        handle: burn_ir::TensorHandle<Self::Handle>,
    ) -> burn_backend::tensor::IntTensor<Self> {
        match handle.handle {
            TtHandle::Tensor(t) => t.reshaped(handle.shape),
            _ => panic!("expected int tensor handle"),
        }
    }

    fn bool_tensor(
        handle: burn_ir::TensorHandle<Self::Handle>,
    ) -> burn_backend::tensor::BoolTensor<Self> {
        match handle.handle {
            TtHandle::Tensor(t) => t.reshaped(handle.shape),
            _ => panic!("expected bool tensor handle"),
        }
    }

    fn quantized_tensor(
        handle: burn_ir::TensorHandle<Self::Handle>,
    ) -> burn_backend::tensor::QuantizedTensor<Self> {
        match handle.handle {
            TtHandle::Quantized(q) => q.reshaped(handle.shape),
            _ => panic!("expected quantized tensor handle"),
        }
    }

    fn float_tensor_handle(tensor: burn_backend::tensor::FloatTensor<Self>) -> Self::Handle {
        TtHandle::Tensor(tensor)
    }

    fn int_tensor_handle(tensor: burn_backend::tensor::IntTensor<Self>) -> Self::Handle {
        TtHandle::Tensor(tensor)
    }

    fn bool_tensor_handle(tensor: burn_backend::tensor::BoolTensor<Self>) -> Self::Handle {
        TtHandle::Tensor(tensor)
    }

    fn quantized_tensor_handle(
        tensor: burn_backend::tensor::QuantizedTensor<Self>,
    ) -> Self::Handle {
        TtHandle::Quantized(tensor)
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
    use super::{stored_dims, Buffer, DramRef, PlainTranspose};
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
