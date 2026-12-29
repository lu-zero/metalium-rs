//! Uploads, downloads, casts, and where a stored weight is placed.

use std::sync::Arc;

use crate::error::TtError;
use crate::server::attachments::with_attached;
#[cfg(doc)]
use crate::server::donation::donate;
use crate::server::ids::forget;
use crate::server::queue::{submit, try_run};
use crate::server::serve::timed_job;
#[cfg(doc)]
use crate::server::Engine;
use crate::server::{BlockArg, BufferId};
use crate::TtDevice;
use tt_kernels::tensor::Elem;

pub(crate) fn random(
    device: TtDevice,
    dims: [usize; 2],
    draw: crate::random::Draw,
    base: u64,
) -> (BufferId, [usize; 2]) {
    submit(
        "random",
        device,
        dims,
        move || format!("native random {draw:?}"),
        move |engine, _| engine.random_dram(dims, draw, base),
    )
}

pub(crate) fn cast_f16(
    device: TtDevice,
    id: BufferId,
    dims: [usize; 2],
    to_f16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "cast_f16",
        device,
        dims,
        || "native FP16 storage conversion".into(),
        move |engine, ids| engine.cast_f16(ids.get(id)?, to_f16),
    )
}

/// The values of an F32 host tensor: its own bytes, copied only where they are not aligned.
fn f32s(data: &burn_backend::TensorData) -> Result<std::borrow::Cow<'_, [f32]>, TtError> {
    match data.as_slice::<f32>() {
        Ok(v) => Ok(v.into()),
        Err(_) => data
            .to_vec::<f32>()
            .map(Into::into)
            .map_err(|e| TtError::Device(format!("an upload's F32 values: {e:?}"))),
    }
}

/// The bits of a host tensor of two-byte values, as [`f32s`].
fn u16s(data: &burn_backend::TensorData) -> std::borrow::Cow<'_, [u16]> {
    let bytes: &[u8] = &data.bytes;
    match bytemuck::try_cast_slice(bytes) {
        Ok(bits) => bits.into(),
        Err(_) => bytes
            .chunks_exact(2)
            .map(|b| u16::from_ne_bytes([b[0], b[1]]))
            .collect(),
    }
}

/// Upload, panicking on a device error.
pub(crate) fn upload(
    device: TtDevice,
    values: Arc<burn_backend::TensorData>,
    rows: usize,
    cols: usize,
) -> BufferId {
    crate::traffic::uploaded(rows, cols);
    crate::report::uploaded(rows, cols);
    submit(
        "upload",
        device,
        [rows, cols],
        move || format!("upload [{rows}, {cols}]"),
        move |engine, _| {
            engine
                .upload(&f32s(&values)?, rows, cols)
                .map(|e| (e, [rows, cols]))
        },
    )
    .0
}

/// A host matrix uploaded dealt by expert ([`Engine::store_experts`]), stored as `format` or F32,
/// without waiting: `values` is a host tensor's row-major F32 data, shared, not copied.
pub(crate) fn store_experts(
    device: TtDevice,
    values: Arc<burn_backend::TensorData>,
    [rows, cols]: [usize; 2],
    dim: usize,
    experts: usize,
    format: Option<tt_kernels::bfp::BfpFormat>,
) -> BufferId {
    let tiles = rows.div_ceil(32) * cols.div_ceil(32);
    let bytes = match format {
        Some(f) => tiles * tt_isa::format::TileFormat::new(f.l1_format()).data_bytes(),
        None => rows * cols * 4,
    };
    crate::traffic::uploaded_bytes(rows, cols, bytes as u64);
    crate::report::uploaded_bytes(bytes as u64);
    submit(
        "upload",
        device,
        [rows, cols],
        move || format!("experts dealt by expert, {format:?} [{rows}, {cols}] along {dim}"),
        move |engine, _| {
            engine
                .store_experts(&f32s(&values)?, [rows, cols], dim, experts, format)
                .map(|e| (e, [rows, cols]))
        },
    )
    .0
}

/// [`upload`] stored as `format`, packed on the host ([`Engine::upload_bfp`]), without waiting:
/// `values` is a host tensor's row-major F32 data, shared, not copied.
pub(crate) fn upload_bfp(
    device: TtDevice,
    values: Arc<burn_backend::TensorData>,
    rows: usize,
    cols: usize,
    format: tt_kernels::bfp::BfpFormat,
) -> BufferId {
    let packed = tt_isa::format::TileFormat::new(format.l1_format());
    let tiles = rows.div_ceil(32) * cols.div_ceil(32);
    let bytes = tiles * packed.data_bytes();
    crate::traffic::uploaded_bytes(rows, cols, bytes as u64);
    crate::report::uploaded_bytes(bytes as u64);
    submit(
        "upload",
        device,
        [rows, cols],
        move || format!("upload {format:?} [{rows}, {cols}]"),
        move |engine, _| {
            engine
                .upload_bfp(&f32s(&values)?, rows, cols, format)
                .map(|e| (e, [rows, cols]))
        },
    )
    .0
}

/// [`upload_bfp`] of a matrix given by the block, decoded on the device's thread as it is packed.
pub(crate) fn upload_bfp_source(
    device: TtDevice,
    source: Arc<dyn tt_kernels::source::RowSource>,
    format: tt_kernels::bfp::BfpFormat,
) -> BufferId {
    let dims = source.shape();
    let [rows, cols] = dims;
    let packed = tt_isa::format::TileFormat::new(format.l1_format());
    let tiles = rows.div_ceil(32) * cols.div_ceil(32);
    let bytes = tiles * packed.data_bytes();
    crate::traffic::uploaded_bytes(rows, cols, bytes as u64);
    crate::report::uploaded_bytes(bytes as u64);
    submit(
        "upload",
        device,
        dims,
        move || format!("upload {format:?} [{rows}, {cols}], read as it is packed"),
        move |engine, _| {
            engine
                .upload_bfp_source(&*source, format)
                .map(|e| (e, dims))
        },
    )
    .0
}

pub(crate) fn metadata(device: TtDevice, bits: Vec<u32>, dims: [usize; 2], elem: Elem) -> BufferId {
    submit(
        "metadata",
        device,
        dims,
        move || format!("pool geometry {dims:?}"),
        move |engine, _| engine.metadata(&bits, dims, elem).map(|id| (id, dims)),
    )
    .0
}

pub(crate) fn upload_bf16(
    device: TtDevice,
    values: Arc<burn_backend::TensorData>,
    rows: usize,
    cols: usize,
) -> BufferId {
    crate::traffic::uploaded_width(rows, cols, 2);
    crate::report::uploaded_width(rows, cols, 2);
    submit(
        "upload_bf16",
        device,
        [rows, cols],
        move || format!("BF16 [{rows}, {cols}]"),
        move |engine, _| {
            engine
                .upload_bf16(&u16s(&values), rows, cols)
                .map(|id| (id, [rows, cols]))
        },
    )
    .0
}

/// What a failed download of buffer `id` says: the op, the device and why.
fn download_failed(device: TtDevice, what: String, cause: TtError) -> TtError {
    TtError::Op {
        what,
        device,
        cause: Arc::new(cause),
    }
}

/// Download a BF16 or FP16 buffer's datums as bits.
pub(crate) fn try_download_bf16(
    device: TtDevice,
    id: BufferId,
    rows: usize,
    cols: usize,
) -> Result<Vec<u16>, TtError> {
    crate::traffic::downloaded_width(rows, cols, 2);
    crate::report::downloaded_width(rows, cols, 2);
    crate::traffic::timed("download_bf16", || {
        try_run(device, move |engine, ids| {
            ids.healthy()?;
            ids.get(id).and_then(|e| engine.download_bf16(e))
        })
    })
    .and_then(|r| r)
    .map_err(|e| download_failed(device, format!("BF16 download {id} [{rows}, {cols}]"), e))
}

pub(crate) fn cast_float(
    device: TtDevice,
    id: BufferId,
    dims: [usize; 2],
    bf16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "cast_float",
        device,
        dims,
        || "native floating-point storage conversion".into(),
        move |engine, ids| engine.cast_float(ids.get(id)?, bf16),
    )
}

/// [`cast_float`] of a block of a resident buffer, without waiting: the block's dims.
pub(crate) fn cast_block(device: TtDevice, a: BlockArg, bf16: bool) -> (BufferId, [usize; 2]) {
    submit(
        "cast_float",
        device,
        a.dims,
        || "native floating-point conversion of a block".into(),
        move |engine, ids| {
            let a = BlockArg {
                id: ids.get(a.id)?,
                ..a
            };
            engine.cast_block(a, bf16)
        },
    )
}

pub(crate) fn cast_bfp(
    device: TtDevice,
    id: BufferId,
    dims: [usize; 2],
    format: Option<tt_kernels::bfp::BfpFormat>,
) -> (BufferId, [usize; 2]) {
    submit(
        "cast_bfp",
        device,
        dims,
        move || format!("BFP storage {format:?}"),
        move |engine, ids| engine.cast_bfp(ids.get(id)?, format),
    )
}

/// [`Engine::cast_bf16_storage`]: `id` stored as BF16, or widened back to F32.
pub(crate) fn cast_bf16_storage(
    device: TtDevice,
    id: BufferId,
    dims: [usize; 2],
    store: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "cast_bf16_storage",
        device,
        dims,
        move || format!("BF16 storage, store {store}"),
        move |engine, ids| engine.cast_bf16_storage(ids.get(id)?, store),
    )
}

/// Upload datums as bits, panicking on a device error.
pub(crate) fn upload_bits(
    device: TtDevice,
    bits: Vec<u32>,
    rows: usize,
    cols: usize,
    elem: Elem,
) -> BufferId {
    crate::traffic::uploaded(rows, cols);
    crate::report::uploaded(rows, cols);
    submit(
        "upload",
        device,
        [rows, cols],
        move || format!("upload {elem:?} [{rows}, {cols}]"),
        move |engine, _| {
            engine
                .upload_bits(&bits, rows, cols, elem)
                .map(|e| (e, [rows, cols]))
        },
    )
    .0
}

pub(crate) fn download_bf16(device: TtDevice, id: BufferId, rows: usize, cols: usize) -> Vec<u16> {
    try_download_bf16(device, id, rows, cols).unwrap_or_else(|e| panic!("{e}"))
}

/// Download any buffer's datums as bits.
pub(crate) fn try_download_bits(
    device: TtDevice,
    id: BufferId,
    rows: usize,
    cols: usize,
) -> Result<Vec<u32>, TtError> {
    let v = crate::traffic::timed("download", || {
        try_run(device, move |engine, ids| {
            ids.healthy()?;
            ids.get(id).and_then(|e| engine.download_bits(e))
        })
    })
    .and_then(|r| r)
    .map_err(|e| download_failed(device, format!("download {id}"), e))?;
    debug_assert_eq!(v.len(), rows * cols);
    crate::traffic::downloaded(rows, cols);
    crate::report::downloaded(rows, cols);
    Ok(v)
}

/// [`try_download_bits`], panicking on a device error.
pub(crate) fn download_bits(device: TtDevice, id: BufferId, rows: usize, cols: usize) -> Vec<u32> {
    try_download_bits(device, id, rows, cols).unwrap_or_else(|e| panic!("{e}"))
}

/// Download. `rows` and `cols` are the buffer's, for the traffic count.
pub(crate) fn try_download(
    device: TtDevice,
    id: BufferId,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, TtError> {
    let v = crate::traffic::timed("download", || {
        try_run(device, move |engine, ids| {
            ids.healthy()?;
            ids.get(id).and_then(|e| engine.download(e))
        })
    })
    .and_then(|r| r)
    .map_err(|e| download_failed(device, format!("download {id}"), e))?;
    debug_assert_eq!(v.len(), rows * cols);
    crate::traffic::downloaded(rows, cols);
    crate::report::downloaded(rows, cols);
    Ok(v)
}

/// [`try_download`], panicking on a device error.
pub(crate) fn download(device: TtDevice, id: BufferId, rows: usize, cols: usize) -> Vec<f32> {
    try_download(device, id, rows, cols).unwrap_or_else(|e| panic!("{e}"))
}

/// Free, without waiting; nothing to do if the device has gone.
pub(crate) fn free(device: TtDevice, id: BufferId) {
    forget(id);
    if let Some(sender) =
        with_attached(|a| a.get(&device).filter(|d| d.live()).map(|d| d.jobs.clone()))
    {
        let _ = sender.send(timed_job(
            crate::report::FREE,
            crate::profile::current_section(),
            Box::new(move |engine, ids| {
                // A buffer this attachment never made (a stale tensor's) is not
                // anyone's here: nothing to free.
                if let Some(Ok(e)) = ids.map.remove(&id) {
                    engine.free(e);
                }
            }),
        ));
    }
}

pub(crate) fn zeros(
    device: TtDevice,
    dims: [usize; 2],
    elem: Elem,
    bf16: bool,
) -> (BufferId, [usize; 2]) {
    submit(
        "zeros",
        device,
        dims,
        || "native initialization".into(),
        move |engine, _| engine.zeros_dram(dims, elem, bf16),
    )
}

/// `table` with `values`' row `i` written at its row `indices[i]`, in place
/// (`Session::scatter_rows_into`), for a buffer the open capture owns as its state
/// ([`donate`]). Returns the generation of `table`'s contents after the write: handles made
/// before it are refused from then on ([`crate::tensor::DramRef::current`]).
/// [`Engine::place_split`] for buffer `id`, waited for.
pub(crate) fn place_split(
    device: TtDevice,
    id: BufferId,
    dim: usize,
    segments: Vec<(usize, usize)>,
) -> Result<(), TtError> {
    try_run(device, move |engine, ids| {
        ids.healthy()?;
        engine.place_split(ids.get(id)?, dim, &segments)
    })?
}

/// [`Engine::place_experts`] for buffer `id`, waited for.
pub(crate) fn place_experts(
    device: TtDevice,
    id: BufferId,
    dim: usize,
    experts: usize,
) -> Result<(), TtError> {
    try_run(device, move |engine, ids| {
        ids.healthy()?;
        engine.place_experts(ids.get(id)?, dim, experts)
    })?
}

/// [`Engine::place_heads`] for buffer `id`, waited for.
pub(crate) fn place_heads(device: TtDevice, id: BufferId, unit: usize) -> Result<(), TtError> {
    try_run(device, move |engine, ids| {
        ids.healthy()?;
        engine.place_heads(ids.get(id)?, unit)
    })?
}

#[cfg(test)]
mod tests {
    use crate::server::{attach, unsupported, Engine};

    /// A BF16 download, like the others, reports the attachment's first failure
    /// even though it reads a buffer that was never touched by it.
    #[test]
    fn a_bf16_download_reports_the_sticky_failure() {
        use super::*;
        struct Idle;
        impl Engine for Idle {
            fn matmul(&mut self, _: &[f32], _: &[f32], _: [usize; 3]) -> Result<Vec<f32>, TtError> {
                Err(unsupported())
            }
        }
        let device = TtDevice::new(u16::MAX - 1);
        let guard = attach(device, |serve| {
            serve.serve(&mut Idle);
            Ok(())
        })
        .unwrap();
        // An op on a buffer this attachment never made fails, asynchronously.
        let (broken, _) = cast_float(device, 999_999_999, [1, 1], true);
        let read = try_download_bf16(device, broken, 1, 1).unwrap_err();
        assert!(read.to_string().contains("outlived"), "{read}");
        // Another buffer's read is refused by the failure, not by itself.
        let (other, _) = cast_float(device, 999_999_998, [1, 1], true);
        let err = try_download_bf16(device, other, 1, 1).unwrap_err();
        assert!(matches!(err.root(), TtError::StaleTensor { .. }), "{err:?}");
        drop(guard);
    }
}
