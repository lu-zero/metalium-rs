//! Tensors to and from the host in BF16 and the block formats (BFP8, BFP4, BFP2), stored weights included.

use tt_device::Transport;

use super::host_dma::HOST_DMA_STAGING;
use super::host_io::PackTiles;
use super::{Session, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// Convert resident F32 data to physically packed BF16 using ties-even.
    /// NaNs are quieted; BF16 subnormals become signed zero.
    pub fn bf16_from_f32(
        &mut self,
        input: &DramTensor,
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        self.bf16_from_f32_laid(input, tensor::Layout::Interleaved)
    }

    /// [`Session::bf16_from_f32`] into a tensor laid as `layout` says.
    fn bf16_from_f32_laid(
        &mut self,
        input: &DramTensor,
        layout: tensor::Layout,
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        // Interleaved: the SFPU kernel's runs of tiles (`tile_op::cast`), bit for bit the
        // compress's job a tile.
        if layout == tensor::Layout::Interleaved && !tensor::probing_tile_casts() {
            input.expect("BF16 conversion", tensor::Elem::F32)?;
            let out = self.cast_runs(input, tensor::Elem::BF16)?;
            return Ok(out.as_bf16().expect("a BF16 result"));
        }
        let (out, jobs) = crate::bf16::compress(&mut self.dram_state()?.alloc, input, layout)?;
        let desc =
            crate::graph::OpDesc::placed("bf16 compress", [&input.placement], [&out.placement]);
        self.submit_jobs(jobs, desc, RESET_BUDGET)?;
        Ok(out)
    }

    /// Widen physically packed BF16 through SrcA and MOVA2D on Tensix.
    pub fn bf16_to_f32(
        &mut self,
        input: &crate::bf16::Bf16Tensor,
    ) -> Result<DramTensor, TensorError> {
        // The SFPU kernel's runs of tiles (`tile_op::cast`), bit for bit the expand's job a tile,
        // for an interleaved tensor: a stored weight laid by column names no slots, which only a
        // `GATHER` reads (the expand's job a tile does).
        if input.placement.layout() == tensor::Layout::Interleaved && !tensor::probing_tile_casts()
        {
            let t = DramTensor::from_bf16(input.clone(), tensor::Pad::Undefined);
            let out = self.cast_runs(&t, tensor::Elem::F32)?;
            out.set_pad(tensor::Pad::Undefined);
            return Ok(out);
        }
        let work = crate::bf16::expand(&mut self.dram_state()?.alloc, input)?;
        self.execute(work, RESET_BUDGET)
    }

    /// `input` stored as a BF16 weight ([`tensor::Elem::BF16`], half the bytes): what a product
    /// reads as its `B` through [`SrcRoute::Tf32WithB`], equal bit for bit to the product of
    /// `input` wherever `input` holds BF16 values (a BF16 checkpoint widened to F32). The
    /// conversion is [`Session::bf16_from_f32`]'s (ties-even, NaNs quieted, BF16 subnormals to
    /// signed zero, as `Src` flushes them anyway); its padding is zero.
    pub fn store_bf16(&mut self, input: &DramTensor) -> Result<DramTensor, TensorError> {
        let _span = crate::startup::span(crate::startup::Stage::Pack);
        input.expect("BF16 storage", tensor::Elem::F32)?;
        let repaired = self.meet(input, tensor::PadNeed::Zero)?;
        let layout = self.stored_layout(input.grid())?;
        let stored = self.bf16_from_f32_laid(repaired.as_ref().unwrap_or(input), layout);
        if let Some(r) = repaired {
            self.free(r)?;
        }
        Ok(DramTensor::from_bf16(stored?, tensor::Pad::Zero))
    }

    /// A weight's BF16 bits (row-major), uploaded as a stored BF16 weight
    /// ([`Session::store_bf16`]'s result, exactly these bits, padding zero): a BF16 checkpoint's
    /// own values, with no conversion on the card (which ttsim cannot run: divergence "BF16 late
    /// narrowing").
    pub fn upload_bf16_weight(
        &mut self,
        bits: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<DramTensor, TensorError> {
        let span = crate::startup::span(crate::startup::Stage::Upload);
        span.bytes((rows * cols * 2) as u64);
        let layout = self.stored_layout([rows.div_ceil(32), cols.div_ceil(32)])?;
        let t = self.upload_bf16_laid(bits, rows, cols, layout)?;
        Ok(DramTensor::from_bf16(t, tensor::Pad::Zero))
    }

    /// `input` stored as a BFP weight ([`tensor::Elem::Packed`]), laid as stored weights are
    /// ([`Session::set_column_weights`]): [`Session::bfp_from_f32`]'s conversion.
    pub fn store_bfp(
        &mut self,
        input: &DramTensor,
        format: crate::bfp::BfpFormat,
    ) -> Result<DramTensor, TensorError> {
        let _span = crate::startup::span(crate::startup::Stage::Pack);
        let layout = self.stored_layout(input.grid())?;
        let t = self.bfp_from_f32_laid(input, format, layout)?;
        Ok(DramTensor::from_bfp(t))
    }

    /// A row-major `[rows, cols]` matrix of F32 `values` stored as a BFP weight
    /// ([`tensor::Elem::Packed`]), laid as stored weights are ([`Session::set_column_weights`]),
    /// packed on the host (`tt_layout::bfp`, the card's packer bit for bit) and uploaded packed:
    /// [`Session::store_bfp`]'s result over an upload of `values`, the same bytes in every slot,
    /// with no F32 copy in GDDR and a quarter (BFP8) of the bytes over PCIe.
    pub fn upload_bfp(
        &mut self,
        values: &[f32],
        rows: usize,
        cols: usize,
        format: crate::bfp::BfpFormat,
    ) -> Result<DramTensor, TensorError> {
        if values.len() != rows * cols {
            return Err(TensorError::Shape(format!(
                "{} values for a [{rows}, {cols}] tensor",
                values.len()
            )));
        }
        let grid = [rows.div_ceil(32), cols.div_ceil(32)];
        let layout = self.stored_layout(grid)?;
        let t = self.upload_bfp_laid(values, rows, cols, format, layout)?;
        Ok(DramTensor::from_bfp(t))
    }

    /// [`Session::upload_bfp`] into a tensor laid as `layout` says.
    pub fn upload_bfp_laid(
        &mut self,
        values: &[f32],
        rows: usize,
        cols: usize,
        format: crate::bfp::BfpFormat,
        layout: tensor::Layout,
    ) -> Result<crate::bfp::BfpTensor, TensorError> {
        self.upload_bfp_strided(values, [cols, 0], rows, cols, format, layout)
    }

    /// [`Session::upload_bfp`] of the `[rows, cols]` block at column `col0` of a wider row-major
    /// matrix whose rows are `stride` values apart (`values` holding its rows), laid as stored
    /// weights are: a part of a matrix packed where it lies, with no copy of the part.
    pub fn upload_bfp_part(
        &mut self,
        values: &[f32],
        [stride, col0]: [usize; 2],
        rows: usize,
        cols: usize,
        format: crate::bfp::BfpFormat,
    ) -> Result<DramTensor, TensorError> {
        let grid = [rows.div_ceil(32), cols.div_ceil(32)];
        let layout = self.stored_layout(grid)?;
        let t = self.upload_bfp_strided(values, [stride, col0], rows, cols, format, layout)?;
        Ok(DramTensor::from_bfp(t))
    }

    fn upload_bfp_strided(
        &mut self,
        values: &[f32],
        [stride, col0]: [usize; 2],
        rows: usize,
        cols: usize,
        format: crate::bfp::BfpFormat,
        layout: tensor::Layout,
    ) -> Result<crate::bfp::BfpTensor, TensorError> {
        if col0 + cols > stride || (rows > 0 && values.len() < (rows - 1) * stride + col0 + cols) {
            return Err(TensorError::Shape(format!(
                "a [{rows}, {cols}] part at column {col0} of rows {stride} apart in {} values",
                values.len()
            )));
        }
        let host = format.host();
        let row = |r: usize| &values[r * stride + col0..][..cols];
        self.upload_packed(rows, cols, format, layout, &|tiles, out, slot| {
            crate::matmul::pack_bfp_into(&row, rows, cols, tiles, host, out, slot)
        })
    }

    /// [`Session::upload_bfp`] of a matrix given by the block: the same bytes on the card, decoded as they are
    /// packed, with no F32 matrix in host memory.
    pub fn upload_bfp_source(
        &mut self,
        source: &dyn tt_layout::source::RowSource,
        format: crate::bfp::BfpFormat,
    ) -> Result<DramTensor, TensorError> {
        let [rows, cols] = source.shape();
        let layout = self.stored_layout([rows.div_ceil(32), cols.div_ceil(32)])?;
        let host = format.host();
        let t = self.upload_packed(rows, cols, format, layout, &|tiles, out, slot| {
            crate::matmul::pack_source_into(source, tiles, host, out, slot)
        })?;
        Ok(DramTensor::from_bfp(t))
    }

    /// A new `[rows, cols]` tensor in `format`, its tiles as `pack` writes them.
    fn upload_packed(
        &mut self,
        rows: usize,
        cols: usize,
        format: crate::bfp::BfpFormat,
        layout: tensor::Layout,
        pack: PackTiles<'_>,
    ) -> Result<crate::bfp::BfpTensor, TensorError> {
        let span = crate::startup::span(crate::startup::Stage::Upload);
        let stored = tt_isa::format::TileFormat::new(format.l1_format());
        let data = stored.data_bytes() as u64;
        let grid = [rows.div_ceil(32), cols.div_ceil(32)];
        let tiles = grid[0] * grid[1];
        let slot = format.slot_bytes();
        span.bytes(tiles as u64 * data);
        let placement = self
            .dram_state()?
            .alloc
            .uploading(|a| a.alloc_laid(grid, slot, layout))?;
        let t = crate::bfp::BfpTensor::from_parts(rows, cols, format, placement);
        if let Some(d) = self.dram.as_mut() {
            d.alloc.note_host_written(&t.placement);
        }
        let written = self.write_packed(&t, pack, slot as usize, data);
        if let Err(e) = written {
            let _ = self.free_bfp(t);
            return Err(e);
        }
        Ok(t)
    }

    /// What `pack` gives written into `t`'s slots: by the card from pinned host memory where there is
    /// some and nothing is being captured, else through the BAR a tile at a time.
    fn write_packed(
        &mut self,
        t: &crate::bfp::BfpTensor,
        pack: PackTiles<'_>,
        slot: usize,
        data: u64,
    ) -> Result<(), TensorError> {
        let tiles = t.tile_count();
        let values = tt_isa::format::TileFormat::new(t.format().l1_format()).data_offset();
        if self.staging().is_some() && self.capture.is_none() {
            let per = HOST_DMA_STAGING / slot;
            for first in (0..tiles).step_by(per) {
                let n = (tiles - first).min(per);
                let at = self.staging_region(n * slot)?;
                let host = self.staging().expect("checked above");
                {
                    let span = crate::startup::span(crate::startup::Stage::Tilize);
                    span.bytes(n as u64 * data);
                    host.with_bytes(&mut |buf| {
                        pack(first..first + n, &mut buf[at + values as usize..], slot)
                    });
                }
                let base = host.noc_address() + at as u64;
                let units = self.spread_for(n);
                let jobs = tensor::host_packed_upload_jobs(
                    &t.placement,
                    slot as u64,
                    [values, data],
                    first..first + n,
                    base,
                    units,
                );
                self.staging_busy = true;
                let desc = crate::graph::OpDesc::placed("upload packed", [], [&t.placement]);
                self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
            }
            return Ok(());
        }
        let mut images = vec![0u8; tiles * slot];
        pack(0..tiles, &mut images[values as usize..], slot);
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        for tile in 0..tiles {
            let to = t.slot(tile);
            let range = to
                .channel()
                .range(to.offset() + values, data)
                .ok_or_else(|| TensorError::Shape("packed upload range overflow".into()))?;
            let from = tile * slot + values as usize;
            dev.dram_write(&d.w4, range, &images[from..from + data as usize])?;
        }
        Ok(())
    }

    /// Lay stored weights by column from now on (`tensor::Layout::ByColumn`;
    /// `docs/guide/storage-formats.md`): [`Session::store_bf16`],
    /// [`Session::store_bfp`] and [`Session::upload_bf16_weight`] put each column's tiles
    /// consecutive in one channel, the weight's only copy, so a one-row product reads each column
    /// in large pieces and a block reads it a tile at a time as before. Weights stored before
    /// keep their layout. On by default (`TT_WEIGHT_COLUMNS=0` at open turns it off).
    ///
    /// Its reads ahead come in 16 KiB pieces too, so the layout lowers a read ahead's cap to
    /// [`WEIGHT_LAYOUT_PREFETCH_CAP`] (`TT_PREFETCH_CAP` still rules).
    ///
    /// [`WEIGHT_LAYOUT_PREFETCH_CAP`]: super::WEIGHT_LAYOUT_PREFETCH_CAP
    pub fn set_column_weights(&mut self, on: bool) -> Result<(), TensorError> {
        self.column_weights = on;
        self.push_prefetch_cap()
    }

    /// Deal a one-row product's in-span columns over its prefetching units too
    /// (`docs/guide/matmul.md`). Where a one-row product with `K`
    /// whole has units reading their first columns ahead (`Session::set_weight_prefetch`), each of
    /// them then also takes an even share of the columns its own units would read in the
    /// product's span ([`tensor::dealt_runs`]), instead of waiting for the product's barrier. Only
    /// which unit holds a column moves: bit for bit either way. On by default (`TT_EVEN_DEAL=0`
    /// at open turns it off); a development probe's weights ([`tensor::probe_deal`]) take
    /// precedence.
    pub fn set_even_deal(&mut self, on: bool) {
        self.even_deal = on;
    }

    /// How a weight of `grid` tiles stored now is laid ([`Session::set_column_weights`];
    /// interleaved wherever by column would take more GDDR, [`tensor::Layout::for_weight`]).
    pub fn stored_layout(&mut self, grid: [usize; 2]) -> Result<tensor::Layout, TensorError> {
        let wanted = match self.column_weights {
            true => tensor::Layout::ByColumn,
            false => tensor::Layout::Interleaved,
        };
        let n = self.dram_state()?.alloc.channel_count();
        Ok(tensor::Layout::for_weight(wanted, grid, n))
    }

    /// Cast logical F32 to deterministic resident BFP storage. Zero padding
    /// cannot influence an exponent group. A dirty view is repaired via a copy.
    pub fn bfp_from_f32(
        &mut self,
        input: &DramTensor,
        format: crate::bfp::BfpFormat,
    ) -> Result<crate::bfp::BfpTensor, TensorError> {
        self.bfp_from_f32_laid(input, format, tensor::Layout::Interleaved)
    }

    /// [`Session::bfp_from_f32`] into a tensor laid as `layout` says.
    pub fn bfp_from_f32_laid(
        &mut self,
        input: &DramTensor,
        format: crate::bfp::BfpFormat,
        layout: tensor::Layout,
    ) -> Result<crate::bfp::BfpTensor, TensorError> {
        input.expect("BFP conversion", tensor::Elem::F32)?;
        let repaired = self.meet(input, tensor::PadNeed::Zero)?;
        let result = (|| {
            let source = repaired.as_ref().unwrap_or(input);
            let (out, jobs) =
                crate::bfp::compress(&mut self.dram_state()?.alloc, source, format, layout)?;
            let desc =
                crate::graph::OpDesc::placed("bfp compress", [&source.placement], [&out.placement]);
            self.submit_jobs(jobs, desc, RESET_BUDGET)?;
            Ok(out)
        })();
        if let Some(repaired) = repaired {
            let _ = self.free(repaired);
        }
        result
    }

    /// Decode BFP storage to resident F32 through SrcA/MOVA2D on Tensix.
    /// Decoded subnormals normalize to zero, matching the measured Src path.
    pub fn bfp_to_f32(&mut self, input: &crate::bfp::BfpTensor) -> Result<DramTensor, TensorError> {
        let work = crate::bfp::expand(&mut self.dram_state()?.alloc, input)?;
        self.execute(work, RESET_BUDGET)
    }

    pub fn free_bfp(&mut self, tensor: crate::bfp::BfpTensor) -> Result<(), TensorError> {
        drop(tensor);
        self.reclaim()
    }

    /// Ordinary readback returns decoded logical F32, never packed numerics.
    pub fn download_bfp(&mut self, input: &crate::bfp::BfpTensor) -> Result<Vec<f32>, TensorError> {
        self.refuse_while_capturing("download")?;
        let decoded = self.bfp_to_f32(input)?;
        let result = self.download(&decoded);
        let free = self.free(decoded);
        result.and_then(|values| free.map(|()| values))
    }

    /// Diagnostic physical TileImage bytes per tile, a zero header before the stored values.
    pub fn download_bfp_raw(
        &mut self,
        input: &crate::bfp::BfpTensor,
    ) -> Result<Vec<Vec<u8>>, TensorError> {
        self.refuse_while_capturing("download")?;
        self.sync()?;
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        (0..input.tile_count())
            .map(|tile| {
                let slot = input.slot(tile);
                let image = input.format().tile_image();
                let stored = tt_isa::format::TileFormat::new(input.format().l1_format());
                let mut bytes = vec![0; image.total_bytes()];
                let range = slot
                    .channel()
                    .range(
                        slot.offset() + stored.data_offset(),
                        stored.data_bytes() as u64,
                    )
                    .ok_or_else(|| TensorError::Shape("BFP diagnostic range overflow".into()))?;
                dev.dram_read(&d.w4, range, &mut bytes[image.header_bytes()..])?;
                Ok(bytes)
            })
            .collect()
    }

    /// Upload BF16 storage bits without converting their values.
    pub fn upload_bf16(
        &mut self,
        values: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        self.upload_bf16_laid(values, rows, cols, tensor::Layout::Interleaved)
    }

    /// [`Session::upload_bf16`] into a tensor laid as `layout` says.
    fn upload_bf16_laid(
        &mut self,
        values: &[u16],
        rows: usize,
        cols: usize,
        layout: tensor::Layout,
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(values.len()) {
            return Err(TensorError::Shape("invalid BF16 upload shape".into()));
        }
        self.refuse_while_capturing("upload BF16")?;
        let tiles = rows
            .div_ceil(32)
            .checked_mul(cols.div_ceil(32))
            .ok_or_else(|| TensorError::Shape("BF16 tile count overflow".into()))?;
        let output = crate::bf16::Bf16Tensor {
            rows,
            cols,
            placement: self.dram_state()?.alloc.alloc_laid(
                [rows.div_ceil(32), cols.div_ceil(32)],
                crate::bf16::TILE_SLOT,
                layout,
            )?,
        };
        {
            let d = self.dram.as_ref().expect("enabled above");
            for t in 0..tiles {
                let mut image = vec![0u8; crate::bf16::TILE_SLOT as usize];
                for r in 0..32 {
                    for c in 0..32 {
                        let row = t / cols.div_ceil(32) * 32 + r;
                        let col = t % cols.div_ceil(32) * 32 + c;
                        if row < rows && col < cols {
                            let offset =
                                tt_isa::dm::TILE_DATA as usize + tt_isa::dm::face_index(r, c) * 2;
                            image[offset..offset + 2]
                                .copy_from_slice(&values[row * cols + col].to_le_bytes());
                        }
                    }
                }
                self.dev.dram_write(&d.w4, output.slot(t), &image)?;
            }
        }
        Ok(output)
    }

    /// Explicit raw BF16 readback. Never used for native arithmetic.
    pub fn download_bf16(
        &mut self,
        tensor: &crate::bf16::Bf16Tensor,
    ) -> Result<Vec<u16>, TensorError> {
        self.refuse_while_capturing("download BF16")?;
        self.sync()?;
        let mut values = vec![0; tensor.rows * tensor.cols];
        let ct = tensor.cols.div_ceil(32);
        let d = self.dram.as_ref().expect("BF16 requires enabled GDDR");
        for t in 0..tensor.tile_count() {
            // The slot as it was allocated: a BF16 slot, or an FP32-sized one (a packed row,
            // `tensor::pack_row`); the datums sit at the same offsets in either.
            let slot = tensor.slot(t);
            let mut image = vec![0u8; slot.len() as usize];
            self.dev.dram_read(&d.w4, slot, &mut image)?;
            for r in 0..32 {
                for c in 0..32 {
                    let row = t / ct * 32 + r;
                    let col = t % ct * 32 + c;
                    if row < tensor.rows && col < tensor.cols {
                        let at = tt_isa::dm::TILE_DATA as usize + tt_isa::dm::face_index(r, c) * 2;
                        values[row * tensor.cols + col] =
                            u16::from_le_bytes([image[at], image[at + 1]]);
                    }
                }
            }
        }
        Ok(values)
    }
}
