//! Element-wise ops: matrix chains on the FPU, SFPU ops of one to three operands, and powers.

use tt_device::Transport;

use crate::matmul::Fidelity;
use crate::session::submit::tiles_of;
use crate::session::{Session, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

/// What [`Session::pow`] raises to.
#[derive(Copy, Clone, Debug)]
pub enum PowExponent<'a> {
    /// An `F32` tensor of the base's shape.
    Tensor(&'a DramTensor),
    /// One value.
    Scalar(f32),
    /// An `I32` tensor of the base's shape, `as f32` first.
    Int(&'a DramTensor),
}

impl<T: Transport> Session<T> {
    /// Explicit reduced-Src matrix arithmetic; outputs accumulate/store F32.
    /// Only RHS row, column and scalar broadcasts are accepted.
    pub fn matrix_eltwise(
        &mut self,
        op: crate::matrix_eltwise::MatrixEltwiseOp,
        a: &DramTensor,
        b: &DramTensor,
        precision: crate::matrix_eltwise::SrcPrecision,
        fidelity: Fidelity,
    ) -> Result<DramTensor, TensorError> {
        use crate::matrix_eltwise as m;
        a.expect("matrix elementwise", tensor::Elem::F32)?;
        b.expect("matrix elementwise", tensor::Elem::F32)?;
        let dims = [a.rows, a.cols];
        let broadcast = m::broadcast(dims, [b.rows, b.cols])?;
        let units = self.spread_for(dims[0].div_ceil(32) * dims[1].div_ceil(32));
        let simulated = self.dev.transport().is_simulated();
        let work = m::build(
            &mut self.dram_state()?.alloc,
            &a.placement,
            &b.placement,
            dims,
            m::Config {
                packed: false,
                simulated,
                precision,
                fidelity,
                op,
                broadcast,
                tail: None,
            },
            units,
        )?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// Two matrix stages with an explicit truncated Src precision boundary.
    /// Accepts equal-shape resident F32 operands; allocates only the final F32
    /// output. Padding is undefined, as for matrix elementwise arithmetic.
    pub fn matrix_eltwise_chain(
        &mut self,
        first: crate::matrix_eltwise::MatrixEltwiseOp,
        tail: crate::matrix_eltwise::MatrixChainTail,
        a: &DramTensor,
        b: &DramTensor,
        precision: crate::matrix_eltwise::SrcPrecision,
        fidelity: Fidelity,
    ) -> Result<DramTensor, TensorError> {
        use crate::matrix_eltwise as m;
        a.expect("matrix chain", tensor::Elem::F32)?;
        b.expect("matrix chain", tensor::Elem::F32)?;
        let dims = [a.rows, a.cols];
        if dims != [b.rows, b.cols] {
            return Err(TensorError::Shape(
                "matrix chain requires equal shapes".into(),
            ));
        }
        let units = self.spread_for(dims[0].div_ceil(32) * dims[1].div_ceil(32));
        let simulated = self.dev.transport().is_simulated();
        let work = m::build(
            &mut self.dram_state()?.alloc,
            &a.placement,
            &b.placement,
            dims,
            m::Config {
                packed: false,
                simulated,
                precision,
                fidelity,
                op: first,
                broadcast: m::SrcBroadcast::None,
                tail: Some(tail),
            },
            units,
        )?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// Packed BF16 operands stay packed through unpack; the result is F32.
    pub fn matrix_eltwise_bf16(
        &mut self,
        op: crate::matrix_eltwise::MatrixEltwiseOp,
        a: &crate::bf16::Bf16Tensor,
        b: &crate::bf16::Bf16Tensor,
        fidelity: Fidelity,
    ) -> Result<DramTensor, TensorError> {
        use crate::matrix_eltwise as m;
        let dims = [a.rows, a.cols];
        let broadcast = m::broadcast(dims, [b.rows, b.cols])?;
        let units = self.spread_for(dims[0].div_ceil(32) * dims[1].div_ceil(32));
        let simulated = self.dev.transport().is_simulated();
        let work = m::build(
            &mut self.dram_state()?.alloc,
            &a.placement,
            &b.placement,
            dims,
            m::Config {
                packed: true,
                simulated,
                precision: m::SrcPrecision::Bf16,
                fidelity,
                op,
                broadcast,
                tail: None,
            },
            units,
        )?;
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// Element-wise `a (op) b` in GDDR, on the SFPU ([`tensor::sfpu_eltwise`]).
    /// An op with no SFPU program is refused: the data mover does no
    /// arithmetic.
    pub fn eltwise(
        &mut self,
        op: tensor::Eltwise,
        a: &DramTensor,
        b: Option<&DramTensor>,
    ) -> Result<DramTensor, TensorError> {
        self.eltwise3(op, a, b, None)
    }

    /// [`Session::eltwise`] with a ternary op's third operand
    /// (`sfpu::ops::kind_sfpu::MASK_WHERE`): the SFPU's alone.
    pub fn eltwise3(
        &mut self,
        op: tensor::Eltwise,
        a: &DramTensor,
        b: Option<&DramTensor>,
        c: Option<&DramTensor>,
    ) -> Result<DramTensor, TensorError> {
        self.eltwise3_as(op, a, b, c, None)
    }

    /// [`Session::eltwise3`] with the result's element type asked for
    /// (`tensor::eltwise_formats_as`): `Elem::BF16` for an op whose result is F32 on F32 operands
    /// rounds that result once, ties-even, before its BF16 pack -- bit for bit the op then
    /// [`Session::bf16_from_f32`]'s narrowing, as one op.
    pub fn eltwise3_as(
        &mut self,
        op: tensor::Eltwise,
        a: &DramTensor,
        b: Option<&DramTensor>,
        c: Option<&DramTensor>,
        out: Option<tensor::Elem>,
    ) -> Result<DramTensor, TensorError> {
        use tensor::OpPadding;
        // The session's math mode picks the program: an Approx twin has a kind
        // of its own, so every memo and cache key below carries the mode.
        let op = op.in_mode(self.math);
        let units = self.spread_for(tiles_of(a).max(b.map_or(0, tiles_of)));
        let overlap = self.overlap();
        let (kind, bcast) = tensor::broadcast_of(op, a, b)?;
        let operands: Vec<&DramTensor> = [Some(a), b, c].into_iter().flatten().collect();
        let out_elem = tensor::result_elem(kind, tensor::eltwise_formats_as(kind, &operands, out)?);
        let reduces = crate::sfpu::chain::get(kind).is_some_and(|ch| ch.reduces().is_some());
        // A reducing chain's result is one row whatever its operands' (its tile row's row 0): its
        // twin is that row's (`tensor::row_twins`).
        let rows = match reduces && a.rows <= 32 && tensor::row_twins() {
            true => 1,
            false => a.rows,
        };
        let twin = self.new_twin(rows, a.cols, out_elem)?;
        let alloc = &mut self.dram_state()?.alloc;
        // The SFPU's, or refused: the mover only moves data.
        let work =
            match tensor::sfpu_eltwise_as(alloc, op, a, b, c, units, overlap, twin.as_ref(), out) {
                Ok(Some(work)) => work,
                other => {
                    if let Some(twin) = twin {
                        self.free(twin)?;
                    }
                    other?;
                    return Err(TensorError::Shape(format!(
                        "element-wise {kind:#x} with {bcast:?}: no SFPU program computes it"
                    )));
                }
            };
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        self.keep_twin(&out, twin);
        out.set_pad(match tensor::eltwise_rows(kind, a.rows) {
            // A row sum's result is its row 0; the links after it compute the others too.
            _ if reduces => tensor::Pad::Undefined,
            // Rows past `a`'s are left as `Dst` held them.
            32 => op.produces(&[Some(a), b, c].into_iter().flatten().collect::<Vec<_>>()),
            _ => tensor::Pad::Undefined,
        });
        Ok(out)
    }

    /// [`Session::eltwise3`] over blocks of resident tensors
    /// ([`tensor::sfpu_eltwise_blocks`]): each operand read where it lies, at
    /// its parent's row stride, the result a new tensor of `a`'s block's dims.
    pub fn eltwise_blocks(
        &mut self,
        op: tensor::Eltwise,
        a: tensor::BlockOperand<'_>,
        b: Option<tensor::BlockOperand<'_>>,
        c: Option<tensor::BlockOperand<'_>>,
    ) -> Result<DramTensor, TensorError> {
        self.eltwise_blocks_as(op, a, b, c, None)
    }

    /// [`Session::eltwise_blocks`] with the result's element type asked for, as
    /// [`Session::eltwise3_as`] takes it.
    pub fn eltwise_blocks_as(
        &mut self,
        op: tensor::Eltwise,
        a: tensor::BlockOperand<'_>,
        b: Option<tensor::BlockOperand<'_>>,
        c: Option<tensor::BlockOperand<'_>>,
        out: Option<tensor::Elem>,
    ) -> Result<DramTensor, TensorError> {
        use tensor::OpPadding;
        let op = op.in_mode(self.math);
        let tiles = |x: &tensor::BlockOperand<'_>| x.dims[0].div_ceil(32) * x.dims[1].div_ceil(32);
        let units = self.spread_for(tiles(&a).max(b.as_ref().map_or(0, tiles)));
        let overlap = self.overlap();
        let shapes: Vec<DramTensor> = [Some(a), b, c]
            .into_iter()
            .flatten()
            .map(|x| x.shape_only())
            .collect();
        let (kind, _) = tensor::broadcast_of(op, &shapes[0], b.is_some().then(|| &shapes[1]))?;
        let out_elem = tensor::result_elem(
            kind,
            tensor::eltwise_formats_as(kind, &shapes.iter().collect::<Vec<_>>(), out)?,
        );
        let twin = self.new_twin(a.dims[0], a.dims[1], out_elem)?;
        let alloc = &mut self.dram_state()?.alloc;
        let work = match crate::tile_op::eltwise_as(op, a, b, c, twin.as_ref(), out)
            .and_then(|o| o.map(|mut o| o.build(alloc, units, overlap)).transpose())
        {
            Ok(Some(work)) => work,
            other => {
                if let Some(twin) = twin {
                    self.free(twin)?;
                }
                other?;
                return Err(TensorError::Shape(format!(
                    "element-wise {:#x} on blocks: no SFPU program computes it",
                    op.kind
                )));
            }
        };
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        self.keep_twin(&out, twin);
        let shapes: Vec<DramTensor> = [Some(a), b, c]
            .into_iter()
            .flatten()
            .map(|x| x.shape_only())
            .collect();
        let (kind, _) = tensor::broadcast_of(op, &shapes[0], b.is_some().then(|| &shapes[1]))?;
        out.set_pad(match tensor::eltwise_rows(kind, a.dims[0]) {
            // Rows past `a`'s are left as `Dst` held them.
            32 => op.produces(&shapes.iter().collect::<Vec<_>>()),
            _ => tensor::Pad::Undefined,
        });
        Ok(out)
    }

    /// [`Session::eltwise_blocks_as`] writing into `into` (a view of a tensor the caller holds,
    /// `DramTensor::cols_view`), of `a`'s block's dims and the result's element type: tensor
    /// parallelism's element-wise op on each card's columns of a whole-width tensor, which an
    /// exchange then completes with no join (`docs/guide/multi-card.md`). Any twin
    /// of `into`'s allocation is dropped.
    pub fn eltwise_blocks_into(
        &mut self,
        op: tensor::Eltwise,
        a: tensor::BlockOperand<'_>,
        b: Option<tensor::BlockOperand<'_>>,
        c: Option<tensor::BlockOperand<'_>>,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        use tensor::OpPadding;
        self.drop_twin(into)?;
        let op = op.in_mode(self.math);
        let tiles = |x: &tensor::BlockOperand<'_>| x.dims[0].div_ceil(32) * x.dims[1].div_ceil(32);
        let units = self.spread_for(tiles(&a).max(b.as_ref().map_or(0, tiles)));
        let overlap = self.overlap();
        let shapes: Vec<DramTensor> = [Some(a), b, c]
            .into_iter()
            .flatten()
            .map(|x| x.shape_only())
            .collect();
        let (kind, _) = tensor::broadcast_of(op, &shapes[0], b.is_some().then(|| &shapes[1]))?;
        let out = (into.elem == tensor::Elem::BF16).then_some(tensor::Elem::BF16);
        let alloc = &mut self.dram_state()?.alloc;
        let work = match crate::tile_op::eltwise_as(op, a, b, c, None, out).and_then(|o| {
            o.map(|mut o| o.build_into(alloc, units, overlap, Some(into)))
                .transpose()
        }) {
            Ok(Some(work)) => work,
            other => {
                other?;
                return Err(TensorError::Shape(format!(
                    "element-wise {:#x} on blocks: no SFPU program computes it",
                    op.kind
                )));
            }
        };
        self.execute_on(work, units, RESET_BUDGET)?;
        into.set_pad(match tensor::eltwise_rows(kind, a.dims[0]) {
            32 => op.produces(&shapes.iter().collect::<Vec<_>>()),
            _ => tensor::Pad::Undefined,
        });
        Ok(())
    }

    /// `x^y` as `powf` (S4, 10.2d): `e^(y ln|x|)` and the special values, one
    /// SFPU op (`POW`, `POW_S`, `POW_I`); within `sfpu::ops::pow_bound`. `y`
    /// the same shape as `x`, a scalar, or an `I32` tensor (`as f32` in the
    /// program).
    pub fn pow(&mut self, x: &DramTensor, y: PowExponent<'_>) -> Result<DramTensor, TensorError> {
        use crate::sfpu::ops::kind_sfpu::*;
        let op = |kind, scalar| tensor::Eltwise {
            kind,
            scalar,
            scalar2: 0.0,
        };
        let (op, t) = match y {
            PowExponent::Tensor(t) => (op(POW, 0.0), Some(t)),
            PowExponent::Int(t) => (op(POW_I, 0.0), Some(t)),
            PowExponent::Scalar(s) => (op(POW_S, s), None),
        };
        if let Some(t) = t {
            if (t.rows, t.cols) != (x.rows, x.cols) {
                return Err(TensorError::Shape(format!(
                    "pow: an exponent [{}, {}] for [{}, {}]",
                    t.rows, t.cols, x.rows, x.cols
                )));
            }
        }
        self.eltwise(op, x, t)
    }

    /// [`Session::eltwise3`] where `b` or `c` is a column-block operand (`spread`: its blocks'
    /// tiles, `0` for an operand of `a`'s shape; [`crate::tile_op::eltwise_spread`]), made by
    /// [`Session::spread_cols`]: bit for bit the op over that operand spread to `a`'s shape. A
    /// one-row result writes its packed twin as [`Session::eltwise3`]'s does. Its padding is
    /// undefined.
    pub fn eltwise3_spread(
        &mut self,
        op: tensor::Eltwise,
        a: &DramTensor,
        b: Option<&DramTensor>,
        c: Option<&DramTensor>,
        spread: [usize; 2],
    ) -> Result<DramTensor, TensorError> {
        let op = op.in_mode(self.math);
        let units = self.spread_for(tiles_of(a));
        let overlap = self.overlap();
        let twin = self.new_twin(a.rows, a.cols, tensor::output_elem(op.kind))?;
        let alloc = &mut self.dram_state()?.alloc;
        let whole = tensor::BlockOperand::whole;
        let work = match crate::tile_op::eltwise_spread(
            op,
            whole(a),
            b.map(whole),
            c.map(whole),
            spread,
            twin.as_ref(),
            None,
        )
        .and_then(|o| o.map(|mut o| o.build(alloc, units, overlap)).transpose())
        {
            Ok(Some(work)) => work,
            other => {
                if let Some(twin) = twin {
                    self.free(twin)?;
                }
                other?;
                return Err(TensorError::Shape(format!(
                    "element-wise {:#x} with a column-block operand: no SFPU program computes it",
                    op.kind
                )));
            }
        };
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        self.keep_twin(&out, twin);
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Opt-in hardware precision reduction. Stochastic state is inherited
    /// from each executing core, so replay advances it. See the functional
    /// model for documented non-IEEE zero/NaN and rounding behavior.
    pub fn hardware_round(
        &mut self,
        a: &DramTensor,
        precision: tt_isa::numerics::stochastic::Precision,
        rounding: tt_isa::numerics::stochastic::Rounding,
    ) -> Result<DramTensor, TensorError> {
        use tt_isa::numerics::stochastic::Precision;
        let offset = if precision == Precision::Bf16 { 0 } else { 3 };
        self.eltwise(
            tensor::Eltwise {
                kind: crate::sfpu::ops::kind_sfpu::HARDWARE_ROUND + offset + rounding as u32,
                scalar: 0.0,
                scalar2: 0.0,
            },
            a,
            None,
        )
    }
}
