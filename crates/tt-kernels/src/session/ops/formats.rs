//! Conversions between the stored formats on the card.

use tt_device::Transport;

use crate::session::submit::tiles_of;
use crate::session::{Session, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// `t` converted to `to` (F32 <-> BF16) over runs of tiles on the product's units
    /// (`tile_op::cast`).
    /// A block of a tensor converted between F32 and BF16 ([`crate::tile_op::cast`]): a new
    /// tensor of the block's dims, bit for bit [`Session::bf16_from_f32`]'s conversion of those
    /// elements. Its tiles are dealt as any block op's over the block's own tiles, so a reader
    /// of the block dealt the same way (a row scatter of a value head's columns into a cache)
    /// reads each tile on the unit that wrote it, with no barrier between them.
    pub fn cast_block(
        &mut self,
        block: tensor::BlockOperand<'_>,
        to: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(block.dims[0].div_ceil(32) * block.dims[1].div_ceil(32));
        let overlap = self.overlap();
        let mut op = crate::tile_op::cast(block, to)?;
        let work = op.build(&mut self.dram_state()?.alloc, units, overlap)?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    pub(in crate::session) fn cast_runs(
        &mut self,
        t: &DramTensor,
        to: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(tiles_of(t));
        let overlap = self.overlap();
        let mut op = crate::tile_op::cast(tensor::BlockOperand::whole(t), to)?;
        let work = op.build(&mut self.dram_state()?.alloc, units, overlap)?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// A stored BF16 weight ([`Session::store_bf16`]) widened to a new FP32 tensor, for any op
    /// but a product's `B`.
    pub fn widen_bf16(&mut self, stored: &DramTensor) -> Result<DramTensor, TensorError> {
        stored.expect("widening a stored BF16 weight", tensor::Elem::BF16)?;
        let t = stored.as_bf16().expect("a stored BF16 weight");
        let out = self.bf16_to_f32(&t)?;
        out.set_pad(stored.pad());
        Ok(out)
    }

    pub fn free_bf16(&mut self, tensor: crate::bf16::Bf16Tensor) -> Result<(), TensorError> {
        drop(tensor);
        self.reclaim()
    }

    pub fn repack_bf16(
        &mut self,
        input: &crate::bf16::Bf16Tensor,
        sources: &[[usize; 2]],
        dims: [usize; 2],
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        let (out, jobs, desc) =
            crate::bf16::repack(&mut self.dram_state()?.alloc, input, sources, dims)?;
        self.submit_jobs(jobs, desc, RESET_BUDGET)?;
        Ok(out)
    }

    pub(crate) fn repack_bf16_padded(
        &mut self,
        input: &crate::bf16::Bf16Tensor,
        sources: &[Option<[usize; 2]>],
        dims: [usize; 2],
        padding: u16,
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        let (out, jobs, desc) = crate::bf16::repack_padded(
            &mut self.dram_state()?.alloc,
            input,
            sources,
            dims,
            padding,
        )?;
        self.submit_jobs(jobs, desc, RESET_BUDGET)?;
        Ok(out)
    }

    pub(crate) fn repack_bf16_padded_into(
        &mut self,
        input: &crate::bf16::Bf16Tensor,
        sources: &[Option<[usize; 2]>],
        output: &crate::bf16::Bf16Tensor,
        padding: u16,
    ) -> Result<(), TensorError> {
        let (jobs, desc) = crate::bf16::repack_padded_into(input, sources, output, padding)?;
        self.submit_jobs(jobs, desc, RESET_BUDGET)
    }

    /// [`Session::cast_block`] written into `into` (a column view of a tensor the caller holds),
    /// of the block's dims, its element `into`'s: tensor parallelism's cast of each card's
    /// columns (a value head's, to a BF16 cache's type) into its columns of a whole-width tensor.
    /// The same jobs, so the same bits; nothing of `into` is freed on an error.
    pub fn cast_block_into(
        &mut self,
        block: tensor::BlockOperand<'_>,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        self.drop_twin(into)?;
        let units = self.spread_for(block.dims[0].div_ceil(32) * block.dims[1].div_ceil(32));
        let overlap = self.overlap();
        let mut op = crate::tile_op::cast(block, into.elem)?;
        let work = op.build_into(&mut self.dram_state()?.alloc, units, overlap, Some(into))?;
        self.execute_on(work, units, RESET_BUDGET)?;
        Ok(())
    }
}
