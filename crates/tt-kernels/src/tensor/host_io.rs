//! A tensor's datums written and read by the host through a device window.

use tt_device::{Device, Transport, Window};
use tt_isa::dm::{TILE_DATA, TILE_SLOT};

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::padding::Pad;
use super::{DramTensor, Elem};
use crate::matmul;

impl DramTensor {
    /// Upload row-major `values`: tilized on the host once, then one bulk
    /// write per channel.
    pub fn upload<T: Transport>(
        dev: &mut Device<T>,
        w: &Window,
        alloc: &mut DramAlloc,
        values: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let bits: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
        Self::upload_bits(dev, w, alloc, &bits, rows, cols, Elem::F32)
    }

    /// Upload row-major datums of `elem`, as their bits: an `I32`'s two's
    /// complement, a `Bool`'s `0` or `1` (anything else refused).
    #[allow(clippy::too_many_arguments)]
    pub fn upload_bits<T: Transport>(
        dev: &mut Device<T>,
        w: &Window,
        alloc: &mut DramAlloc,
        values: &[u32],
        rows: usize,
        cols: usize,
        elem: Elem,
    ) -> Result<Self> {
        if values.len() != rows * cols {
            return Err(TensorError::Shape(format!(
                "{} values for a [{rows}, {cols}] tensor",
                values.len()
            )));
        }
        let t = Self::alloc_elem(alloc, rows, cols, elem)?;
        t.write_bits(dev, w, values)?;
        Ok(t)
    }

    /// Overwrite every datum of this tensor, in its own slots: a trace's input
    /// between replays (`crate::trace`). The padding becomes zero, as an
    /// upload's. A view (rows of another tensor) is refused: its slots are
    /// someone else's.
    pub fn write<T: Transport>(
        &self,
        dev: &mut Device<T>,
        w: &Window,
        values: &[f32],
    ) -> Result<()> {
        self.expect("a write of FP32 values", Elem::F32)?;
        let bits: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
        self.write_bits(dev, w, &bits)
    }

    /// [`DramTensor::write`] of datums as their bits, whatever the element
    /// type; a `Bool` tensor takes only `0` and `1`.
    pub fn write_bits<T: Transport>(
        &self,
        dev: &mut Device<T>,
        w: &Window,
        values: &[u32],
    ) -> Result<()> {
        let images = self.tile_images(values)?;
        self.write_images(dev, w, &images)
    }

    /// What [`DramTensor::write_bits`] writes: each tile's image
    /// ([`matmul::TILE_IMAGE_BYTES`], header and datums), in tile order,
    /// after every check a write makes.
    pub fn tile_images(&self, values: &[u32]) -> Result<Vec<u8>> {
        self.check_write(values.len(), Some(values))?;
        let tiles = self.placement.tiles;
        let mut out = vec![0u8; tiles * matmul::TILE_IMAGE_BYTES];
        // The tilizer moves bits: every pattern is kept, NaN payloads included.
        matmul::tilize_into(
            |i| values[i],
            self.rows,
            self.cols,
            0..tiles,
            &mut out,
            matmul::TILE_IMAGE_BYTES,
        );
        Ok(out)
    }

    /// The checks every write makes: `len` datums for this tensor, its own
    /// slots (not a view's), and a `Bool` tensor's `bits` only `0` and `1`.
    pub fn check_write(&self, len: usize, bits: Option<&[u32]>) -> Result<()> {
        self.expect_fp32_slots("written as 32-bit datums")?;
        if let (Elem::Bool, Some(values)) = (self.elem, bits) {
            if let Some(i) = values.iter().position(|&v| v > 1) {
                return Err(TensorError::Shape(format!(
                    "a Bool tensor's datum {i} is {:#x}, not 0 or 1",
                    values[i]
                )));
            }
        }
        let (rows, cols) = (self.rows, self.cols);
        if len != rows * cols {
            return Err(TensorError::Shape(format!(
                "{len} values for a [{rows}, {cols}] tensor"
            )));
        }
        if !self.placement.owned {
            return Err(TensorError::Shape(
                "a view's slots are another tensor's: write that one".into(),
            ));
        }
        Ok(())
    }

    /// Write [`DramTensor::tile_images`]'s images to their slots from the
    /// host, through the BAR.
    pub fn write_images<T: Transport>(
        &self,
        dev: &mut Device<T>,
        w: &Window,
        images: &[u8],
    ) -> Result<()> {
        let t = self;
        let img = matmul::TILE_IMAGE_BYTES;
        // Laid by column: each tile to its own slot (a weight's, written once).
        if t.placement.by_column.is_some() {
            for (tile, image) in images.chunks_exact(img).enumerate() {
                let s = t.placement.slot(tile);
                let r = s
                    .channel()
                    .range(s.offset(), img as u64)
                    .expect("inside its slot");
                dev.dram_write(w, r, image)?;
            }
            t.set_pad(Pad::Zero);
            return Ok(());
        }
        let per = t.placement.channels.len();
        let mut regions = vec![vec![0u8; (t.placement.slots * TILE_SLOT) as usize]; per];
        for (tile, image) in images.chunks_exact(img).enumerate() {
            let (c, i) = (tile % per, tile / per);
            let at = i * TILE_SLOT as usize;
            regions[c][at..at + img].copy_from_slice(image);
        }
        // Only the slots tiles occupy: a one-tile tensor has one slot's worth
        // on one channel, not a slot on every channel.
        let tiles = images.len() / img;
        for (c, bytes) in regions.iter().enumerate() {
            let used = tiles / per + usize::from(c < tiles % per);
            if used == 0 {
                continue;
            }
            let bytes = &bytes[..used * TILE_SLOT as usize];
            let r = t.placement.channels[c]
                .range(t.placement.base[c], bytes.len() as u64)
                .expect("allocated");
            dev.dram_write(w, r, bytes)?;
        }
        // `tilize_f32` pads with zeros.
        t.set_pad(Pad::Zero);
        Ok(())
    }

    /// Row-major values from tiles' datums packed in tile order, 4 KiB each
    /// (what [`host_dma_jobs`]'s downloads leave in host memory).
    pub fn from_packed(&self, packed: &[u8]) -> Vec<f32> {
        matmul::detilize_packed(packed, self.rows, self.cols)
    }

    /// Download to row-major values: one bulk read per channel, or, for a
    /// view or a small tensor, only what its data occupies.
    pub fn download<T: Transport>(&self, dev: &mut Device<T>, w: &Window) -> Result<Vec<f32>> {
        self.expect("a download as FP32 values", Elem::F32)?;
        self.download_any(dev, w)
    }

    /// Download to row-major datums as their bits, whatever the element type.
    pub fn download_bits<T: Transport>(&self, dev: &mut Device<T>, w: &Window) -> Result<Vec<u32>> {
        Ok(self
            .download_any(dev, w)?
            .iter()
            .map(|v| v.to_bits())
            .collect())
    }

    fn download_any<T: Transport>(&self, dev: &mut Device<T>, w: &Window) -> Result<Vec<f32>> {
        self.expect_fp32_slots("read as 32-bit datums")?;
        // A small tensor, or a view: tile by tile, and of each tile only the
        // faces and face rows its data reaches -- a `[1, n]` row is 64 bytes
        // from each of two faces, not 4 KiB per tile.
        if self.placement.first != 0
            || self.placement.tiles < 2 * self.placement.channels.len()
            || self.placement.by_column.is_some()
        {
            let [rt, ct] = self.grid();
            let mut packed = vec![0u8; self.placement.tiles * 4096];
            for i in 0..rt {
                let rows = (self.rows - 32 * i).min(32);
                for j in 0..ct {
                    let cols = (self.cols - 32 * j).min(32);
                    let s = self.tile(i, j);
                    let tile = &mut packed[(i * ct + j) * 4096..][..4096];
                    for (fr, fc) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        if 16 * fr >= rows || 16 * fc >= cols {
                            continue;
                        }
                        let face_rows = (rows - 16 * fr).min(16);
                        let at = ((fr * 2 + fc) * 256 * 4) as u64;
                        let len = face_rows * 16 * 4;
                        let r = s
                            .channel()
                            .range(s.offset() + TILE_DATA + at, len as u64)
                            .expect("in the slot");
                        dev.dram_read(w, r, &mut tile[at as usize..at as usize + len])?;
                    }
                }
            }
            return Ok(matmul::detilize_packed(&packed, self.rows, self.cols));
        }
        let per = self.placement.channels.len();
        let mut regions = Vec::with_capacity(per);
        for c in 0..per {
            let r = self.placement.channels[c]
                .range(self.placement.base[c], self.placement.slots * TILE_SLOT)
                .expect("allocated");
            let mut bytes = vec![0u8; r.len() as usize];
            dev.dram_read(w, r, &mut bytes)?;
            regions.push(bytes);
        }
        let mut packed = Vec::with_capacity(self.placement.tiles * 4096);
        for tile in 0..self.placement.tiles {
            let (c, i) = (tile % per, tile / per);
            let at = i * TILE_SLOT as usize + TILE_DATA as usize;
            packed.extend_from_slice(&regions[c][at..at + 4096]);
        }
        Ok(matmul::detilize_packed(&packed, self.rows, self.cols))
    }

    /// Download every datum of every tile, padding included, as a row-major
    /// `[32 * rt, 32 * ct]` matrix: what the hardware sees, for checking what
    /// [`DramTensor::pad`] claims.
    pub fn download_padded<T: Transport>(
        &self,
        dev: &mut Device<T>,
        w: &Window,
    ) -> Result<Vec<f32>> {
        let [rt, ct] = self.grid();
        let mut packed = vec![0u8; rt * ct * 4096];
        for i in 0..rt {
            for j in 0..ct {
                let s = self.tile(i, j);
                let r = s
                    .channel()
                    .range(s.offset() + TILE_DATA, 4096)
                    .expect("in the slot");
                dev.dram_read(w, r, &mut packed[(i * ct + j) * 4096..][..4096])?;
            }
        }
        Ok(matmul::detilize_packed(&packed, 32 * rt, 32 * ct))
    }
}
