//! Per-tensor physical storage, separate from the logical F32 dtype.
//!
//! [`StorageFormat::Bf16`] is a weight in half the bytes: a product reads it as its `B` directly
//! (bit for bit the product of its values in F32, `tt_kernels::matmul::SrcRoute::TF32_WITH_BF16_B`),
//! and every other op widens it first. Storing rounds ties-even, so it is exact for BF16-valued
//! data (a BF16 checkpoint widened to F32).
//!
//! Casts return a fresh resident allocation and use identity backward (a
//! straight-through approximation). Arithmetic widens on device. Unary/scalar
//! results keep storage; binary results use the higher input precision;
//! reductions and rearrangements with new exponent groups return F32.
//! Gradients, master parameters, optimizer state and sensitive losses use F32.
//! Serialization returns decoded F32; reapply a storage policy after loading.
use crate::{
    tensor::{Buffer, DramRef},
    TtBackend, TtTensor,
};
use burn_backend::{DType, TensorMetadata};
use burn_tensor::{Tensor, TensorPrimitive};
use std::sync::Arc;
pub use tt_kernels::bfp::BfpFormat;
pub use tt_kernels::source::{RowSource, Rows};

/// Physical precision, independent of logical dtype. Higher values have higher
/// precision; mixed arithmetic promotes using this ordering.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum StorageFormat {
    Bfp2,
    Bfp4,
    Bfp8,
    Bf16,
    #[default]
    F32,
}
impl StorageFormat {
    fn packed(self) -> Option<BfpFormat> {
        match self {
            Self::F32 | Self::Bf16 => None,
            Self::Bfp8 => Some(BfpFormat::Bfp8),
            Self::Bfp4 => Some(BfpFormat::Bfp4),
            Self::Bfp2 => Some(BfpFormat::Bfp2),
        }
    }
}
impl TtTensor {
    /// The whole of the card's buffer `id`, `[rows, cols]` in `format`.
    fn stored_ref(
        id: crate::BufferId,
        [rows, cols]: [usize; 2],
        storage: StorageFormat,
        device: crate::TtDevice,
    ) -> DramRef {
        DramRef {
            buffer: Arc::new(Buffer {
                id,
                device,
                rows,
                cols,
                parent: None,
                storage,
                plain: Default::default(),
            }),
            transposed: false,
            generation: 0,
        }
    }

    /// The logical F32 tensor of `shape` the card's buffer `id`, `dims` in `format`, holds.
    pub(crate) fn held_as(
        id: crate::BufferId,
        dims: [usize; 2],
        format: StorageFormat,
        shape: burn_backend::Shape,
        device: crate::TtDevice,
    ) -> Self {
        let dram = Self::stored_ref(id, dims, format, device);
        Self::on_device(dram, shape, DType::F32, device)
    }

    pub fn storage_format(&self) -> StorageFormat {
        self.physical_storage()
    }
    /// Convert logical F32 to explicit single-card physical storage, or a logical BF16 tensor to
    /// BFP and back ([`TtTensor::bf16_with_storage`]). No source host cache is retained.
    pub fn with_storage(self, format: StorageFormat) -> Self {
        let _op = crate::report::enter("with_storage", true);
        if self.dtype() == DType::BF16 {
            return self.bf16_with_storage(format);
        }
        assert_eq!(self.dtype(), DType::F32, "BFP storage requires logical F32");

        assert!(
            crate::server::mesh_execution(self.device).is_none(),
            "BFP mesh storage is not supported"
        );
        // Values still only on the host are packed there and uploaded packed (`Session::upload_bfp`,
        // the card's packer bit for bit): no F32 copy crosses PCIe or lands in GDDR.
        if let Some(packed) = format.packed() {
            if let Some((data, [rows, cols])) = self.host_only_f32() {
                let id = match self.deal() {
                    // Dealt by expert as it goes up (`crate::tp::place_experts`).
                    Some((dim, experts)) => crate::server::store_experts(
                        self.device,
                        data,
                        [rows, cols],
                        dim,
                        experts,
                        Some(packed),
                    ),
                    None => crate::server::upload_bfp(self.device, data, rows, cols, packed),
                };
                let shape = self.shape();
                return Self::on_device(
                    Self::stored_ref(id, [rows, cols], format, self.device),
                    shape,
                    DType::F32,
                    self.device,
                );
            }
        }
        let input = if self.storage_format() != StorageFormat::F32 && format != StorageFormat::F32 {
            self.with_storage(StorageFormat::F32)
        } else {
            self
        };
        let src = input.to_dram();
        let dims = [src.buffer.rows, src.buffer.cols];
        let from = input.storage_format();
        // A transposed view stored in a packed format is its transpose made plain first: a product
        // reads a stored weight as it lies (the tied output head, `x @ table^T`), and a transposed
        // packed weight would be widened at every call.
        let plain = (format != StorageFormat::F32 && src.transposed)
            .then(|| crate::ops::plain_dram(&input));
        let (src, dims) = match &plain {
            Some(p) => (p, [p.buffer.rows, p.buffer.cols]),
            None => (src, dims),
        };
        let (id, [rows, cols]) = if from == StorageFormat::F32 && format == StorageFormat::F32 {
            let sources = (0..dims[0] * dims[1])
                .map(|i| [i / dims[1], i % dims[1]])
                .collect();
            crate::server::repack(input.device, src.buffer.id, sources, dims)
        } else if format == StorageFormat::Bf16 || from == StorageFormat::Bf16 {
            crate::server::cast_bf16_storage(
                input.device,
                src.buffer.id,
                dims,
                format == StorageFormat::Bf16,
            )
        } else {
            crate::server::cast_bfp(input.device, src.buffer.id, dims, format.packed())
        };
        let dram = DramRef {
            buffer: Arc::new(Buffer {
                id,
                device: input.device,
                rows,
                cols,
                parent: None,
                storage: format,
                plain: Default::default(),
            }),
            transposed: src.transposed && plain.is_none(),
            generation: 0,
        };
        Self::on_device(dram, input.shape(), DType::F32, input.device)
    }
}

impl TtTensor {
    /// A logical BF16 tensor stored as `format` (roadmap W1, native BF16 arithmetic): BFP8/4/2 --
    /// a BF16 stream's weights, which a product reads as its `B` against a BF16 activation, with a
    /// BF16 result -- or [`StorageFormat::F32`], which for a BF16 tensor is its own BF16 slots. The
    /// BFP block is `Session::store_bfp`'s of the widened values; every value a BFP block decodes
    /// to is a BF16 value (at most 7 significant bits under an 8-bit exponent), so decoding it back
    /// to the tensor's own slots is exact. [`StorageFormat::Bf16`] is refused: a BF16 tensor
    /// already is.
    fn bf16_with_storage(self, format: StorageFormat) -> Self {
        let (from, shape, device) = (self.storage_format(), self.shape(), self.device);
        assert!(
            format != StorageFormat::Bf16 && from != StorageFormat::Bf16,
            "a BF16 tensor's storage is BFP or its own"
        );
        if from == format {
            return self;
        }
        // The same buffer, read as the logical F32 tensor it stores.
        let as_f32 =
            |t: &TtTensor| Self::on_device(t.to_dram().clone(), t.shape(), DType::F32, t.device);
        if from == StorageFormat::F32 {
            let stored = crate::ops::float_compute_input(self).with_storage(format);
            return Self::on_device(stored.to_dram().clone(), shape, DType::BF16, device);
        }
        let decoded = as_f32(&self).with_storage(StorageFormat::F32);
        let own = crate::ops::cast_native(decoded, DType::BF16);
        if format == StorageFormat::F32 {
            own
        } else {
            own.bf16_with_storage(format)
        }
    }
}

/// Backend extension; BFP is not portable Burn quantization.
pub trait StorageBackend: burn_backend::Backend {
    fn with_storage(
        tensor: Self::FloatTensorPrimitive,
        format: StorageFormat,
    ) -> Self::FloatTensorPrimitive;
    fn storage_format(tensor: &Self::FloatTensorPrimitive) -> StorageFormat;
    /// The F32 matrix `source` gives, stored as `format`: what its values uploaded and then
    /// [`StorageBackend::with_storage`] make, bit for bit. To a block format on one card it goes with no copy of the
    /// matrix on the host, decoded on the card's own thread.
    fn from_source(
        source: Arc<dyn RowSource>,
        format: StorageFormat,
        device: &Self::Device,
    ) -> Self::FloatTensorPrimitive {
        let data = burn_backend::TensorData::new(source.values(), source.shape());
        Self::with_storage(Self::float_from_data(data, device), format)
    }
}
impl StorageBackend for TtBackend {
    fn from_source(
        source: Arc<dyn RowSource>,
        format: StorageFormat,
        device: &crate::TtDevice,
    ) -> TtTensor {
        let shape = source.shape();
        let [rows, cols] = shape;
        match format.packed() {
            Some(packed) if rows * cols > 0 && crate::server::supports_dram(*device) => {
                assert!(
                    !crate::server::on_a_mesh(*device),
                    "BFP mesh storage is not supported"
                );
                let id = crate::server::upload_bfp_source(*device, source, packed);
                let dram = TtTensor::stored_ref(id, shape, format, *device);
                TtTensor::on_device(dram, shape.into(), DType::F32, *device)
            }
            _ => {
                let data = burn_backend::TensorData::new(source.values(), shape);
                <Self as burn_backend::ops::FloatTensorOps<Self>>::float_from_data(data, device)
                    .with_storage(format)
            }
        }
    }
    fn with_storage(t: TtTensor, f: StorageFormat) -> TtTensor {
        t.with_storage(f)
    }
    fn storage_format(t: &TtTensor) -> StorageFormat {
        t.storage_format()
    }
}
impl<B: StorageBackend, C: burn_autodiff::checkpoint::strategy::CheckpointStrategy> StorageBackend
    for burn_autodiff::Autodiff<B, C>
{
    fn with_storage(t: Self::FloatTensorPrimitive, f: StorageFormat) -> Self::FloatTensorPrimitive {
        use burn_autodiff::ops::{unary, Backward, Ops};
        #[derive(Debug)]
        struct Cast;
        impl<B: StorageBackend> Backward<B, 1> for Cast {
            type State = ();
            fn backward(
                self,
                ops: Ops<(), 1>,
                grads: &mut burn_autodiff::grads::Gradients,
                _checkpointer: &mut burn_autodiff::checkpoint::base::Checkpointer,
            ) {
                unary::<B, _>(ops.parents, ops.node, grads, |grad| {
                    B::with_storage(grad, StorageFormat::F32)
                });
            }
        }
        Cast.prepare::<C>([t.node.clone()])
            .compute_bound()
            .stateless(B::with_storage(t.primitive, f))
    }
    fn storage_format(t: &Self::FloatTensorPrimitive) -> StorageFormat {
        B::storage_format(&t.primitive)
    }
}
#[cfg(feature = "fusion")]
impl StorageBackend for burn_fusion::Fusion<TtBackend> {
    fn with_storage(t: Self::FloatTensorPrimitive, f: StorageFormat) -> Self::FloatTensorPrimitive {
        // Resolving executes pending work before the cast. Register a new
        // handle afterward, so fusers cannot remove the compression boundary.
        let client = t.client.clone();
        let stream = t.stream;
        let native = crate::fusion::resolve_float_tensor(&t).with_storage(f);
        let shape = native.shape();
        let dtype = native.dtype();
        let id = client.register_tensor_handle(crate::TtHandle::Tensor(native));
        burn_fusion::Client::change_client_float::<TtBackend>(
            burn_ir::TensorIr {
                id,
                shape,
                dtype,
                status: burn_ir::TensorStatus::ReadWrite,
            },
            client.clone(),
            client,
            stream,
        )
    }
    fn storage_format(t: &Self::FloatTensorPrimitive) -> StorageFormat {
        crate::fusion::resolve_float_tensor(t).storage_format()
    }
    fn from_source(
        source: Arc<dyn RowSource>,
        format: StorageFormat,
        device: &Self::Device,
    ) -> Self::FloatTensorPrimitive {
        let native = <TtBackend as StorageBackend>::from_source(source, format, device);
        crate::fusion::register_float_tensor(native)
    }
}

/// The F32 matrix `source` gives, on `device` in `format` ([`StorageBackend::from_source`]).
pub fn from_source<B: StorageBackend>(
    source: Arc<dyn RowSource>,
    format: StorageFormat,
    device: &B::Device,
) -> Tensor<B, 2> {
    Tensor::from_primitive(TensorPrimitive::Float(B::from_source(
        source, format, device,
    )))
}

/// Import this trait for `Tensor::with_storage` and `storage_format`.
pub trait TensorStorageExt: Sized {
    fn with_storage(self, format: StorageFormat) -> Self;
    fn storage_format(&self) -> StorageFormat;
}
impl<B: StorageBackend, const D: usize> TensorStorageExt for Tensor<B, D> {
    fn with_storage(self, f: StorageFormat) -> Self {
        let TensorPrimitive::Float(t) = self.into_primitive() else {
            panic!("BFP requires a logical float tensor")
        };
        Tensor::from_primitive(TensorPrimitive::Float(B::with_storage(t, f)))
    }
    fn storage_format(&self) -> StorageFormat {
        let TensorPrimitive::Float(t) = self.clone().into_primitive() else {
            panic!("BFP requires a logical float tensor")
        };
        B::storage_format(&t)
    }
}

/// A shared model can name storage boundaries without requiring every backend
/// to implement BFP. Select `F32Policy` explicitly on ordinary backends.
pub trait PrecisionPolicy<B: burn_backend::Backend> {
    fn apply<const D: usize>(&self, name: &str, tensor: Tensor<B, D>) -> Tensor<B, D>;
}
#[derive(Clone, Copy, Debug, Default)]
pub struct F32Policy;
impl<B: burn_backend::Backend> PrecisionPolicy<B> for F32Policy {
    fn apply<const D: usize>(&self, _name: &str, tensor: Tensor<B, D>) -> Tensor<B, D> {
        assert_eq!(
            tensor.dtype(),
            DType::F32,
            "ordinary F32 policy requires logical F32"
        );
        tensor
    }
}
/// Choose a physical format for each named weight or activation boundary.
#[derive(Clone, Copy)]
pub struct NativeStoragePolicy(pub fn(&str) -> StorageFormat);
impl<B: StorageBackend> PrecisionPolicy<B> for NativeStoragePolicy {
    fn apply<const D: usize>(&self, name: &str, tensor: Tensor<B, D>) -> Tensor<B, D> {
        tensor.with_storage((self.0)(name))
    }
}
