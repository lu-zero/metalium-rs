//! Causal convolution and its carry, and BF16 pooling.

use tt_device::Transport;

use crate::matmul::SrcRoute;
use crate::session::{Session, RESET_BUDGET};
use crate::tensor::{DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// General BF16 FPU windows, grouped into sixteen columns and continued
    /// over sixteen-datum blocks. Results remain F32 until the caller casts.
    pub fn bf16_pool_windows(
        &mut self,
        input: &crate::bf16::Bf16Tensor,
        windows: &[Vec<[usize; 2]>],
        divisors: &[usize],
        dims: [usize; 2],
    ) -> Result<DramTensor, TensorError> {
        crate::fpu::windows(self, input, windows, divisors, dims)
    }

    /// Opt-in BF16 Src pooling of a resident 16x16 block. General F32
    /// reductions retain their SFPU numerical contracts.
    pub fn fpu_pool_block(
        &mut self,
        tensor: &DramTensor,
        op: crate::fpu::PoolOp,
    ) -> Result<DramTensor, TensorError> {
        let work = crate::fpu::block(&mut self.dram_state()?.alloc, tensor, op)?;
        self.execute(work, RESET_BUDGET)
    }

    /// Transpose a resident 16x16 F32-storage face through an explicit Src
    /// conversion. This operation truncates operands according to `route`;
    /// raw tensor copies and payload-preserving transpose use repack instead.
    pub fn transpose_src_block(
        &mut self,
        tensor: &DramTensor,
        route: SrcRoute,
    ) -> Result<DramTensor, TensorError> {
        let work = crate::fpu::transpose_block(&mut self.dram_state()?.alloc, tensor, route)?;
        self.execute(work, RESET_BUDGET)
    }

    /// Pool a physically packed BF16 16x16 block directly through SrcA.
    /// The result is F32; BF16 inputs do not undergo another rounding step.
    pub fn bf16_pool_block(
        &mut self,
        tensor: &crate::bf16::Bf16Tensor,
        op: crate::fpu::PoolOp,
    ) -> Result<DramTensor, TensorError> {
        let work = crate::fpu::bf16_block(&mut self.dram_state()?.alloc, tensor, op)?;
        self.execute(work, RESET_BUDGET)
    }

    /// The causal depthwise convolution of `x` (`[t, c]`, F32) after `state`'s `past = (k - 1)
    /// dilation` rows (`[past, c]`), with `taps` (`[k, c]`, row `j` the window's `j`th input, the
    /// oldest first) at `dilation`, then `epilogue`, as one op (`crate::causal_conv`): bit for bit
    /// the window's `cat`, a slice, product and sum a tap in tap order, and the epilogue's own
    /// ops. `[t, c]`, its padding undefined. The state is read, not advanced.
    pub fn causal_conv(
        &mut self,
        x: &DramTensor,
        state: &DramTensor,
        taps: &DramTensor,
        dilation: usize,
        epilogue: crate::causal_conv::Epilogue,
    ) -> Result<DramTensor, TensorError> {
        self.causal_conv_cols(x, None, state, taps, dilation, epilogue)
    }

    /// [`Session::causal_conv`] of the column window `x_cols` of `x` (`None`: all of it), read
    /// where it lies: a column slice of a joined projection needs no copy
    /// (`crate::causal_conv::Cols`). The same bits as the op on a copy of the window.
    pub fn causal_conv_cols(
        &mut self,
        x: &DramTensor,
        x_cols: Option<crate::causal_conv::Cols>,
        state: &DramTensor,
        taps: &DramTensor,
        dilation: usize,
        epilogue: crate::causal_conv::Epilogue,
    ) -> Result<DramTensor, TensorError> {
        let cols = x_cols.map_or(x.cols, |w| w.cols);
        let units = self.spread_for(x.rows.div_ceil(32) * cols.div_ceil(32));
        let work = crate::causal_conv::build(
            &mut self.dram_state()?.alloc,
            x,
            x_cols,
            state,
            taps,
            dilation,
            epilogue,
            units,
        )?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// A padded chunk's next convolution state, `[past, c]`: the rows of the window `[state, x]`
    /// (`x` `[t, c]`, or the column window `x_cols` of a wider `x`) that `index`
    /// (`crate::causal_conv::carry_index`, I32 `[past + 2, 32]`) names, as one op of moves
    /// (`crate::causal_conv::build_carry`): bit for bit the window's row select. Its padding is
    /// undefined.
    pub fn conv_carry(
        &mut self,
        x: &DramTensor,
        x_cols: Option<crate::causal_conv::Cols>,
        state: &DramTensor,
        index: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(state.grid()[1]);
        let work = crate::causal_conv::build_carry(
            &mut self.dram_state()?.alloc,
            x,
            x_cols,
            state,
            index,
            units,
        )?;
        self.execute_on(work, units, RESET_BUDGET)
    }
}
