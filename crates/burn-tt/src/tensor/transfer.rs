//! Moving a tensor's data between the host and the device, once each way.

use std::sync::Arc;

use burn_backend::{DType, TensorData};

use super::buffer::{Buffer, DramRef};
use super::{device_elem, is_half, stored_dims, TtTensor};
use crate::error::TtError;
use crate::host::HostBuffer;
use crate::server::{self, BufferId, Elem};
use crate::views::Strided;

impl TtTensor {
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
}
