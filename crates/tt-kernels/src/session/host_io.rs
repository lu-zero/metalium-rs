//! Tensors to and from the host in 32-bit formats, and where they take and lose the tile layout ([`Tilize`]).

use tt_device::Transport;

use super::host_dma::HOST_DMA_MIN_UPLOAD;
use super::{Session, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

/// Where a tensor takes the tile layout ([`Session::set_tilize`]).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Tilize {
    /// On the host, before the card's DMA: the host's cores convert, and
    /// tiles cross PCIe (`tensor::host_dma_jobs`).
    Host,
    /// On the card: rows cross PCIe and each unit's mover tilizes them in L1
    /// (`tt_isa::dm::op::TILIZE`, `tensor::row_major_dma_jobs`). The tile
    /// layout never leaves the card.
    Card,
}

/// `rows` rows of `row` bytes from `src` (rows `src.len() / rows` apart) to
/// `dst` (rows `dst_stride` apart) -- or the other way, as strides say: the
/// host's whole share of a row-major transfer, split over threads when large.
pub(super) fn copy_rows(
    src: &[u8],
    rows: usize,
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    let row = src_stride.min(dst_stride);
    if rows == 0 {
        return;
    }
    let one = |src: &[u8], dst: &mut [u8], n: usize| {
        if src_stride == dst_stride {
            dst[..n * row].copy_from_slice(&src[..n * row]);
        } else {
            for r in 0..n {
                dst[r * dst_stride..][..row].copy_from_slice(&src[r * src_stride..][..row]);
            }
        }
    };
    let bytes = rows * row;
    let threads = if bytes >= 4 << 20 { 8 } else { 1 };
    if threads == 1 {
        return one(src, dst, rows);
    }
    let per = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (k, d) in dst[..rows * dst_stride]
            .chunks_mut(per * dst_stride)
            .enumerate()
        {
            let n = per.min(rows - k * per);
            let sr = &src[k * per * src_stride..];
            scope.spawn(move || one(sr, d, n));
        }
    });
}

/// Writes the given tiles packed, one every so many bytes, from the end of the first one's header on.
pub(super) type PackTiles<'a> = &'a dyn Fn(std::ops::Range<usize>, &mut [u8], usize);

/// What an upload or write takes: FP32 values, or any element's datums as
/// their bits -- tilized from either without converting the other.
#[derive(Copy, Clone)]
pub(super) enum Src<'a> {
    F32(&'a [f32]),
    Bits(&'a [u32]),
}

impl Src<'_> {
    fn len(&self) -> usize {
        match self {
            Src::F32(v) => v.len(),
            Src::Bits(v) => v.len(),
        }
    }

    /// Its datums' bytes, little-endian as the card takes them.
    pub(super) fn bytes(&self) -> &[u8] {
        // SAFETY: plain 4-byte values; x86's and RISC-V's byte order alike.
        unsafe {
            match *self {
                Src::F32(v) => std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4),
                Src::Bits(v) => std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4),
            }
        }
    }

    fn bits(&self) -> Option<&[u32]> {
        match self {
            Src::F32(_) => None,
            Src::Bits(v) => Some(v),
        }
    }

    /// `t`'s tiles `tiles` into `out`, one every `stride` bytes.
    pub(super) fn tilize(
        &self,
        t: &DramTensor,
        tiles: std::ops::Range<usize>,
        out: &mut [u8],
        stride: usize,
    ) {
        use crate::matmul::tilize_into;
        match *self {
            Src::F32(v) => tilize_into(|i| v[i].to_bits(), t.rows, t.cols, tiles, out, stride),
            Src::Bits(v) => tilize_into(|i| v[i], t.rows, t.cols, tiles, out, stride),
        }
    }
}

impl<T: Transport> Session<T> {
    /// Traceable shape/index constants encoded as mover immediates. Callers
    /// must use upload for tensor data; this API is for operation metadata.
    pub fn metadata(
        &mut self,
        bits: &[u32],
        dims: [usize; 2],
        elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let work = tensor::metadata(&mut self.dram_state()?.alloc, bits, dims, elem)?;
        self.execute(work, RESET_BUDGET)
    }

    /// Upload a row-major `[rows, cols]` matrix to GDDR.
    pub fn upload(
        &mut self,
        values: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<DramTensor, TensorError> {
        self.upload_src(Src::F32(values), rows, cols, crate::tensor::Elem::F32)
    }

    /// Upload a row-major `[rows, cols]` matrix of `elem` datums, as their
    /// bits (`DramTensor::upload_bits`).
    pub fn upload_bits(
        &mut self,
        values: &[u32],
        rows: usize,
        cols: usize,
        elem: crate::tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        self.upload_src(Src::Bits(values), rows, cols, elem)
    }

    fn upload_src(
        &mut self,
        values: Src<'_>,
        rows: usize,
        cols: usize,
        elem: crate::tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        if values.len() != rows * cols {
            return Err(TensorError::Shape(format!(
                "{} values for a [{rows}, {cols}] tensor",
                values.len()
            )));
        }
        let span = crate::startup::span(crate::startup::Stage::Upload);
        span.bytes((rows * cols * 4) as u64);
        // Written by the host now and not by a replay: never a capture's reused slots.
        let t = self
            .dram_state()?
            .alloc
            .uploading(|a| DramTensor::alloc_elem(a, rows, cols, elem))?;
        if let Err(e) = self.write_src(&t, values, true) {
            let _ = self.free(t);
            return Err(e);
        }
        Ok(t)
    }

    /// `values` into `t`'s slots: by the card from pinned host memory where
    /// it can ([`Session::set_host_dma`]), queued behind what is queued, else
    /// through the BAR -- which, for slots that are not `fresh`, waits for
    /// queued work first, since it may still read them.
    fn write_src(
        &mut self,
        t: &DramTensor,
        values: Src<'_>,
        fresh: bool,
    ) -> Result<(), TensorError> {
        t.check_write(values.len(), values.bits())?;
        // What the host writes in a capture a replay does not write again: its slots are not the
        // capture's to reuse.
        if let Some(d) = self.dram.as_mut() {
            d.alloc.note_host_written(&t.placement);
        }
        let [rt, ct] = t.grid();
        let tiles = rt * ct;
        if tiles >= HOST_DMA_MIN_UPLOAD && self.capture.is_none() {
            if let Some(()) = self.dma_upload(t, values, tiles)? {
                t.set_pad(tensor::Pad::Zero);
                return Ok(());
            }
        }
        if !fresh {
            self.sync()?;
        }
        let mut images = vec![0u8; tiles * crate::matmul::TILE_IMAGE_BYTES];
        values.tilize(t, 0..tiles, &mut images, crate::matmul::TILE_IMAGE_BYTES);
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        t.write_images(dev, &d.w4, &images)
    }

    /// Download a tensor of any element type to row-major datums' bits.
    pub fn download_bits(&mut self, t: &DramTensor) -> Result<Vec<u32>, TensorError> {
        self.refuse_while_capturing("download")?;
        self.sync()?;
        if let Some(v) = self.dma_download(t)? {
            return Ok(v.iter().map(|v| v.to_bits()).collect());
        }
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        t.download_bits(dev, &d.w4)
    }

    /// Download a tensor to row-major values.
    pub fn download(&mut self, t: &DramTensor) -> Result<Vec<f32>, TensorError> {
        t.expect("a download as FP32 values", tensor::Elem::F32)?;
        self.refuse_while_capturing("download")?;
        self.sync()?;
        if let Some(v) = self.dma_download(t)? {
            return Ok(v);
        }
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        t.download(dev, &d.w4)
    }

    /// Where tensors take the tile layout on their way to the card, and lose
    /// it on the way back: [`Tilize::Host`] (the default) or
    /// [`Tilize::Card`]. Either way the session's callers -- Burn among them
    /// -- see row-major data only, and the bits are the same. The host is
    /// the default because it is faster everywhere card 0 measured
    /// (`silicon_bench_host_dma::session_transfers`): the host copies the
    /// rows into pinned memory either way, at about the cost of tilizing
    /// them, and a mover tilizes at ~2.6 us a tile (1024² up, 32 tiles: card
    /// 0.98 ms, host 0.55). Applies to the card's DMA
    /// ([`Session::set_host_dma`]); the BAR path always tilizes on the host.
    pub fn set_tilize(&mut self, at: Tilize) {
        self.tilize = at;
    }

    /// Every datum of every tile of `t`, padding included, row-major
    /// `[32 * rt, 32 * ct]` (`DramTensor::download_padded`).
    pub fn download_padded(&mut self, t: &DramTensor) -> Result<Vec<f32>, TensorError> {
        self.refuse_while_capturing("download")?;
        self.sync()?;
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        t.download_padded(dev, &d.w4)
    }

    /// Overwrite `t`'s values in place (`DramTensor::write`): a trace's input
    /// between replays. Queued behind what is queued, which may read it
    /// (`Session::dma_upload`); through the BAR, it waits for that instead.
    pub fn write(&mut self, t: &DramTensor, values: &[f32]) -> Result<(), TensorError> {
        self.refuse_while_capturing("write")?;
        self.drop_twin(t)?;
        t.expect("a write of FP32 values", tensor::Elem::F32)?;
        self.write_src(t, Src::F32(values), false)
    }

    /// Overwrite `t`'s values in place as raw bits: a trace's integer, bool,
    /// or bit-encoded input between replays.
    pub fn write_bits(&mut self, t: &DramTensor, values: &[u32]) -> Result<(), TensorError> {
        self.refuse_while_capturing("write")?;
        self.drop_twin(t)?;
        self.write_src(t, Src::Bits(values), false)
    }
}
