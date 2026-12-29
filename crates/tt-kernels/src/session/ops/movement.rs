//! Copies, fills, and whole tensors repacked, split and folded.

use tt_device::Transport;

use crate::session::submit::tiles_of;
use crate::session::{Session, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

/// What [`tensor::fill_pad`] of `t` touches: its edge tiles read, filled and written back in
/// place; nothing when it has no ragged edge (no jobs).
pub(super) fn fill_pad_desc(t: &DramTensor) -> crate::graph::OpDesc {
    match t.rows % 32 != 0 || t.cols % 32 != 0 {
        true => crate::graph::OpDesc::new("fill_pad", [t], [t]),
        false => crate::graph::OpDesc::new("fill_pad", [], []),
    }
}

impl<T: Transport> Session<T> {
    pub fn copy(&mut self, t: &DramTensor) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(tiles_of(t));
        let work = tensor::copy(&mut self.dram_state()?.alloc, t, units)?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(if t.pad() == tensor::Pad::Zero {
            tensor::Pad::Zero
        } else {
            tensor::Pad::Undefined
        });
        Ok(out)
    }

    /// Copy logical datums bit for bit through the Tensix L1 mover. Output
    /// padding is physically zero. Explicit, single-card operation; row views
    /// are supported. B reads on NoC0 and NC writes on NoC1.
    pub fn copy_xmov(&mut self, source: &DramTensor) -> Result<DramTensor, TensorError> {
        self.movement_xmov(Some(source), [source.rows, source.cols], source.elem)
    }

    /// Create physically zeroed 32-bit storage through the Tensix L1 mover.
    pub fn zeros_xmov(
        &mut self,
        dims: [usize; 2],
        elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        self.movement_xmov(None, dims, elem)
    }

    fn movement_xmov(
        &mut self,
        source: Option<&DramTensor>,
        dims: [usize; 2],
        elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        crate::local_movement::geometry(dims, 4)?;
        let out = DramTensor::alloc_elem(&mut self.dram_state()?.alloc, dims[0], dims[1], elem)?;
        let jobs =
            crate::local_movement::jobs(source.map(|s| &s.placement), &out.placement, dims, 4)?;
        out.set_pad(tensor::Pad::Zero);
        let desc =
            crate::graph::OpDesc::placed("xmov", source.map(|s| &s.placement), [&out.placement]);
        self.execute(tensor::Work { out, jobs, desc }, RESET_BUDGET)
    }

    /// Copy raw BF16 storage bits through Tensix, with physically zero padding.
    pub fn copy_bf16_xmov(
        &mut self,
        source: &crate::bf16::Bf16Tensor,
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        self.movement_bf16_xmov(Some(source), [source.rows, source.cols])
    }

    /// Create raw BF16 positive zero storage through the Tensix L1 mover.
    pub fn zeros_bf16_xmov(
        &mut self,
        dims: [usize; 2],
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        self.movement_bf16_xmov(None, dims)
    }

    fn movement_bf16_xmov(
        &mut self,
        source: Option<&crate::bf16::Bf16Tensor>,
        dims: [usize; 2],
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        let tiles = crate::local_movement::geometry(dims, 2)?;
        let out = crate::bf16::Bf16Tensor {
            rows: dims[0],
            cols: dims[1],
            placement: self
                .dram_state()?
                .alloc
                .alloc_slots(tiles, tt_isa::dm::BF16_TILE_SLOT)?,
        };
        let desc = crate::graph::OpDesc::placed(
            "bf16 xmov",
            source.map(|s| &s.placement),
            [&out.placement],
        );
        let result =
            crate::local_movement::jobs(source.map(|s| &s.placement), &out.placement, dims, 2)
                .and_then(|jobs| self.submit_jobs(jobs, desc, RESET_BUDGET));
        result?;
        Ok(out)
    }

    /// Copy an F32 rectangle through unpacker XY counters and Dst, bit for bit.
    /// Column origin and width must be multiples of sixteen; row boundaries
    /// may be ragged. Only logical datums are read; output padding is zero.
    pub fn copy_rect_adc(
        &mut self,
        source: &DramTensor,
        origin: [usize; 2],
        dims: [usize; 2],
    ) -> Result<DramTensor, TensorError> {
        let work = crate::adc_copy::build(&mut self.dram_state()?.alloc, source, origin, dims)?;
        self.execute(work, RESET_BUDGET)
    }

    /// Copy complete F32 Y/X planes from a W/Z rectangle, preserving raw bits.
    /// Source storage is `[W * Z * Y, X]`; output is `[dims[0] * dims[1] * Y, X]`.
    /// Reads only logical datums and produces zero padding, including ragged planes.
    pub fn copy_planes_adc(
        &mut self,
        source: &DramTensor,
        shape: [usize; 4],
        origin: [usize; 2],
        dims: [usize; 2],
    ) -> Result<DramTensor, TensorError> {
        let work = crate::adc_copy::build_planes(
            &mut self.dram_state()?.alloc,
            source,
            shape,
            origin,
            dims,
        )?;
        self.execute(work, RESET_BUDGET)
    }

    /// Copy `src`, bit for bit, into an existing allocated tensor `dst`.
    pub fn copy_into(&mut self, src: &DramTensor, dst: &DramTensor) -> Result<(), TensorError> {
        self.copy_all_into(&[(src, dst)])
    }

    /// [`Session::copy_into`] of each pair, as one op ([`tensor::copy_all_into`]): many small tensors
    /// cost the host the lists of one.
    pub fn copy_all_into(
        &mut self,
        pairs: &[(&DramTensor, &DramTensor)],
    ) -> Result<(), TensorError> {
        if pairs.is_empty() {
            return Ok(());
        }
        let units = self.spread_for(pairs.iter().map(|(src, _)| tiles_of(src)).sum());
        let (jobs, desc) = tensor::copy_all_into(pairs, units)?;
        for (_, dst) in pairs {
            self.drop_twin(dst)?;
        }
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        for (src, dst) in pairs {
            dst.set_pad(match src.pad() {
                tensor::Pad::Zero => tensor::Pad::Zero,
                _ => tensor::Pad::Undefined,
            });
        }
        Ok(())
    }

    /// Preserve BFP exponent groups and packed bits in an existing allocation.
    pub fn copy_into_bfp(
        &mut self,
        src: &crate::bfp::BfpTensor,
        dst: &crate::bfp::BfpTensor,
    ) -> Result<(), TensorError> {
        let jobs = crate::bfp::copy_into(src, dst)?;
        let desc =
            crate::graph::OpDesc::placed("bfp copy_into", [&src.placement], [&dst.placement]);
        self.submit_jobs(jobs, desc, RESET_BUDGET)
    }

    /// Copy logical BF16 payloads into an existing allocation, without conversion: whole tiles
    /// as tiles, a ragged edge's padding zero ([`crate::bf16::copy_into`]). Parameter-update
    /// traces and a batched decode's cache use this to retain the original buffer identity.
    ///
    /// A tensor of whole tiles is runs of them (`READ_RUN` / `WRITE_RUN`, which step by its BF16
    /// slots), a job a run, as [`Session::copy_into`] moves an F32 one: a job a tile moved a 1.7B
    /// sequence's 2 MiB cache tensor at ~1.7 GB/s (W3, profile `1795293020`).
    pub fn copy_into_bf16(
        &mut self,
        src: &crate::bf16::Bf16Tensor,
        dst: &crate::bf16::Bf16Tensor,
    ) -> Result<(), TensorError> {
        if [src.rows, src.cols] == [dst.rows, dst.cols]
            && dst.rows % 32 == 0
            && dst.cols % 32 == 0
            && dst.rows > 0
            && dst.cols > 0
        {
            let wide = |t: &crate::bf16::Bf16Tensor| {
                DramTensor::from_bf16(t.clone(), tensor::Pad::Undefined)
            };
            let (s, d) = (wide(src), wide(dst));
            let units = self.spread_for(tiles_of(&s));
            let work = tensor::copy_into(&s, &d, units)?;
            return self.submit_jobs_on(work.jobs, work.desc, units, RESET_BUDGET);
        }
        let (jobs, desc) = crate::bf16::copy_into(src, dst)?;
        self.submit_jobs(jobs, desc, RESET_BUDGET)
    }

    /// Repack logical source coordinates into a new matrix on the card.
    /// Preserves bits and leaves ragged output padding undefined.
    ///
    /// A one-row F32 result over a long row writes its packed twin as it is assembled
    /// (`tensor::row_twins`, [`Session::set_packed_twins`]): a product or a norm after it reads
    /// the row with no packing op.
    pub fn repack(
        &mut self,
        t: &DramTensor,
        sources: &[[usize; 2]],
        dims: [usize; 2],
    ) -> Result<DramTensor, TensorError> {
        self.repack_many(
            &[t],
            &sources.iter().map(|&at| (0, at)).collect::<Vec<_>>(),
            dims,
        )
    }

    /// One row's runs of `t` laid out as the rows of a new tensor ([`tensor::split_row`],
    /// [`tensor::RowSplit`]): a head split of a one-row projection, spread over as many units as it
    /// has source tiles. Bit for bit; padding undefined. One F32 output row of whole tiles writes
    /// its packed twin as it moves, as [`Session::repack`]'s does (one row of a multi-row result,
    /// read by a norm or a product).
    pub fn split_row(
        &mut self,
        t: &DramTensor,
        s: tensor::RowSplit,
    ) -> Result<DramTensor, TensorError> {
        let twin = match t.elem {
            tensor::Elem::F32 if s.rows == 1 && s.w % 32 == 0 && tensor::row_twins() => {
                self.new_twin(1, s.w, tensor::Elem::F32)?
            }
            _ => None,
        };
        // A job a run of source tiles: as many units as tiles, up to every unit.
        let units = self.units.len().max(1);
        let work =
            match tensor::split_row(&mut self.dram_state()?.alloc, t, s, units, twin.as_ref()) {
                Ok(work) => work,
                Err(e) => {
                    if let Some(twin) = twin {
                        self.free(twin)?;
                    }
                    return Err(e);
                }
            };
        let units = work.jobs.len().clamp(1, self.units.len().max(1));
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        self.keep_twin(&out, twin);
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// A `[1, n]` row of 32-bit datums folded into `dims` (`[ceil(n / cols), cols]`), the
    /// positions past `n` set to `fill`'s bits ([`tensor::fold_row`]): a wide row's tiles, one row
    /// of 32 each, as tiles of 32. Bit for bit; host work a few entries a row.
    pub fn fold_row(
        &mut self,
        t: &DramTensor,
        dims: [usize; 2],
        fill: u32,
    ) -> Result<DramTensor, TensorError> {
        let work = tensor::fold_row(&mut self.dram_state()?.alloc, t, dims, fill)?;
        // A job an output tile, each its 32 source rows' reads: as many units as jobs (the eager
        // spread by output size gave a 200,058-token row's 224 jobs a few units, ~5 ms).
        let units = work.jobs.len().clamp(1, self.units.len().max(1));
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// `t` (`[rows, k]`) laid out as a column-block operand ([`tensor::spread_cols`]): a job an
    /// output tile, on as many units as jobs. Its rows past `t`'s are undefined.
    pub fn spread_cols(&mut self, t: &DramTensor) -> Result<DramTensor, TensorError> {
        let work = tensor::spread_cols(&mut self.dram_state()?.alloc, t)?;
        let units = work.jobs.len().clamp(1, self.units.len().max(1));
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Copy raw datums from multiple resident inputs using logical geometry.
    /// A one-row result writes its packed twin as [`Session::repack`]'s does.
    pub fn repack_many(
        &mut self,
        inputs: &[&DramTensor],
        sources: &[(usize, [usize; 2])],
        dims: [usize; 2],
    ) -> Result<DramTensor, TensorError> {
        let twin = match inputs.first() {
            Some(t) if t.elem == tensor::Elem::F32 && tensor::row_twins() => {
                self.new_twin(dims[0], dims[1], tensor::Elem::F32)?
            }
            _ => None,
        };
        let work = match tensor::repack_many(
            &mut self.dram_state()?.alloc,
            inputs,
            sources,
            dims,
            twin.as_ref(),
        ) {
            Ok(work) => work,
            Err(e) => {
                if let Some(twin) = twin {
                    self.free(twin)?;
                }
                return Err(e);
            }
        };
        let out = self.execute(work, RESET_BUDGET)?;
        self.keep_twin(&out, twin);
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Initialize physically packed BF16 zeros using replayable native fills.
    pub fn zeros_bf16(&mut self, dims: [usize; 2]) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        let (out, jobs, desc) = crate::bf16::zeros(&mut self.dram_state()?.alloc, dims)?;
        self.submit_jobs(jobs, desc, RESET_BUDGET)?;
        Ok(out)
    }

    pub fn repack_many_bf16(
        &mut self,
        inputs: &[&crate::bf16::Bf16Tensor],
        sources: &[(usize, [usize; 2])],
        dims: [usize; 2],
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        let (out, jobs, desc) =
            crate::bf16::repack_many(&mut self.dram_state()?.alloc, inputs, sources, dims)?;
        self.submit_jobs(jobs, desc, RESET_BUDGET)?;
        Ok(out)
    }

    /// A new `dims` tensor assembled from blocks of `t`
    /// ([`tensor::copy_blocks`]): a tile-moving reshape or permute, on the
    /// card. Its padding is `t`'s: a block ragged at all is ragged at both
    /// tensors' edges.
    pub fn copy_blocks(
        &mut self,
        t: &DramTensor,
        moves: &[tensor::BlockMove],
        dims: [usize; 2],
    ) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(dims[0].div_ceil(32) * dims[1].div_ceil(32));
        let work = tensor::copy_blocks(&mut self.dram_state()?.alloc, t, moves, dims, units)?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(if t.pad() == tensor::Pad::Zero {
            tensor::Pad::Zero
        } else {
            tensor::Pad::Undefined
        });
        Ok(out)
    }

    /// [`Session::copy_blocks`] of blocks that need not cover the output
    /// ([`tensor::copy_blocks_with`]), into `into` where given (a tensor the caller holds or a
    /// column view of one; nothing of it is freed on an error), else into a new `dims` tensor
    /// whose tiles no block names are unwritten. The same moves as [`Session::copy_blocks`]'s,
    /// so the same bits where they write. Tensor parallelism's copy of the blocks a card holds
    /// (`docs/guide/multi-card.md`). The result's padding is undefined.
    pub fn copy_blocks_partial(
        &mut self,
        t: &DramTensor,
        moves: &[tensor::BlockMove],
        dims: [usize; 2],
        into: Option<&DramTensor>,
    ) -> Result<Option<DramTensor>, TensorError> {
        if let Some(x) = into {
            self.drop_twin(x)?;
        }
        let units = self.spread_for(dims[0].div_ceil(32) * dims[1].div_ceil(32));
        let work = tensor::copy_blocks_with(
            &mut self.dram_state()?.alloc,
            t,
            moves,
            dims,
            units,
            into,
            true,
        )?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(match into {
            Some(x) => {
                x.set_pad(tensor::Pad::Undefined);
                None
            }
            None => Some(out),
        })
    }
}
