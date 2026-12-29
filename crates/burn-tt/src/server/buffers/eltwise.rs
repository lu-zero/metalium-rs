//! Element-wise ops, over whole buffers and over blocks.

use crate::error::TtError;
use crate::server::{unsupported, BlockArg, BufferId, DramBuffers, PowArg};
use tt_kernels::matmul::Fidelity;
use tt_kernels::matrix_eltwise::{ElementwiseMode, MatrixEltwiseOp, SrcPrecision};
use tt_kernels::session::Session;
use tt_kernels::tensor::Elem;

impl DramBuffers {
    fn matrix_eltwise<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        precision: SrcPrecision,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        use tt_kernels::kind;
        let operation = match op.kind {
            kind::ADD | kind::ADD_SCALAR => MatrixEltwiseOp::Add,
            kind::SUB => MatrixEltwiseOp::Sub,
            kind::MUL | kind::MUL_SCALAR => MatrixEltwiseOp::Mul,
            _ => return Err(unsupported()),
        };
        let error = |e: tt_kernels::tensor::TensorError| TtError::from(e);
        let packed = self.bf16.contains_key(&a);
        let scalar = if b.is_none() {
            Some(
                s.metadata(&[op.scalar.to_bits()], [1, 1], Elem::F32)
                    .map_err(error)?,
            )
        } else {
            None
        };
        let packed_scalar = if packed {
            scalar
                .as_ref()
                .map(|t| s.bf16_from_f32(t).map_err(error))
                .transpose()
        } else {
            Ok(None)
        };
        let result = (|| {
            let packed_scalar = packed_scalar.as_ref().map_err(Clone::clone)?;
            if packed {
                let ta = self.bf16.get(&a).unwrap();
                let tb = if let Some(b) = b {
                    self.bf16.get(&b).ok_or_else(unsupported)?
                } else {
                    packed_scalar.as_ref().unwrap()
                };
                s.matrix_eltwise_bf16(operation, ta, tb, fidelity)
                    .map_err(error)
            } else {
                let ta = self.get(a)?;
                let tb = if let Some(b) = b {
                    self.get(b)?
                } else {
                    scalar.as_ref().unwrap()
                };
                s.matrix_eltwise(operation, ta, tb, precision, fidelity)
                    .map_err(error)
            }
        })();
        if let Ok(Some(t)) = packed_scalar {
            let _ = s.free_bf16(t);
        }
        if let Some(t) = scalar {
            let _ = s.free(t);
        }
        Ok(self.insert(result?))
    }

    pub fn pow<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BufferId,
        y: PowArg,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        use tt_kernels::session::PowExponent;
        let tx = self.get(x)?.clone();
        let ty = match y {
            PowArg::Tensor(b) | PowArg::Int(b) => Some(self.get(b)?.clone()),
            PowArg::Scalar(_) => None,
        };
        let exp = match (y, &ty) {
            (PowArg::Tensor(_), Some(t)) => PowExponent::Tensor(t),
            (PowArg::Int(_), Some(t)) => PowExponent::Int(t),
            (PowArg::Scalar(v), _) => PowExponent::Scalar(v),
            _ => unreachable!(),
        };
        let c = s.pow(&tx, exp).map_err(TtError::from)?;
        let dims = [c.rows, c.cols];
        self.next += 1;
        self.live.insert(self.next, c);
        Ok((self.next, dims))
    }

    pub fn eltwise_spread<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        spread: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let tb = b.map(|b| self.get(b).cloned()).transpose()?;
        let tc = c.map(|c| self.get(c).cloned()).transpose()?;
        let out = s
            .eltwise3_spread(op, &ta, tb.as_ref(), tc.as_ref(), spread)
            .map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub fn eltwise<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        kind: u32,
        scalar: f32,
        a: BufferId,
        b: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let op = tt_kernels::tensor::Eltwise {
            scalar2: 0.0,
            kind,
            scalar,
        };
        self.eltwise_op(s, op, a, b, None)
    }

    pub fn eltwise_op<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.eltwise_op_as(s, op, a, b, c, None)
    }

    /// [`DramBuffers::eltwise_op`] with its result's element type asked for
    /// (`Session::eltwise3_as`): BF16 rounds an F32 result once before its pack.
    pub fn eltwise_op_as<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        out: Option<Elem>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if c.is_none()
            && out.is_none()
            && matches!(
                op.kind,
                tt_kernels::kind::ADD
                    | tt_kernels::kind::SUB
                    | tt_kernels::kind::MUL
                    | tt_kernels::kind::ADD_SCALAR
                    | tt_kernels::kind::MUL_SCALAR
            )
        {
            if let ElementwiseMode::Matrix {
                precision,
                fidelity,
            } = self.elementwise
            {
                return self.matrix_eltwise(s, op, a, b, precision, fidelity);
            }
        }
        // BF16 buffers as they lie: an element-wise op on BF16 operands is its widened op
        // rounded once (`Session::eltwise3`, roadmap W1), its result BF16.
        let ta = self.operand(a)?;
        let tb = b.map(|b| self.operand(b)).transpose()?;
        let tc = c.map(|c| self.operand(c)).transpose()?;
        let c = s
            .eltwise3_as(op, &ta, tb.as_ref(), tc.as_ref(), out)
            .map_err(TtError::from)?;
        Ok(self.insert_any(c))
    }

    pub fn eltwise_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.eltwise_blocks_as(s, op, a, b, c, None)
    }

    /// [`DramBuffers::eltwise_blocks`] with its result's element type asked for, as
    /// [`DramBuffers::eltwise_op_as`] takes it.
    pub fn eltwise_blocks_as<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
        out: Option<Elem>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // BF16 buffers as they lie, as `eltwise_op` reads them (roadmap W1).
        let (ta, tb, tc) = (
            self.operand(a.id)?,
            b.map(|b| self.operand(b.id)).transpose()?,
            c.map(|c| self.operand(c.id)).transpose()?,
        );
        fn block(
            t: &tt_kernels::tensor::DramTensor,
            x: BlockArg,
        ) -> tt_kernels::tensor::BlockOperand<'_> {
            tt_kernels::tensor::BlockOperand {
                tensor: t,
                at: x.at,
                dims: x.dims,
            }
        }
        let made = s
            .eltwise_blocks_as(
                op,
                block(&ta, a),
                tb.as_ref().zip(b).map(|(t, x)| block(t, x)),
                tc.as_ref().zip(c).map(|(t, x)| block(t, x)),
                out,
            )
            .map_err(TtError::from)?;
        Ok(self.insert_any(made))
    }

    pub fn rope_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BlockArg,
        cos: BlockArg,
        sin: BlockArg,
        head: usize,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let block = |b: BlockArg| -> Result<tt_kernels::tensor::BlockOperand<'_>, TtError> {
            Ok(tt_kernels::tensor::BlockOperand {
                tensor: self.get(b.id)?,
                at: b.at,
                dims: b.dims,
            })
        };
        let elem = match bf16 {
            true => tt_kernels::tensor::Elem::BF16,
            false => tt_kernels::tensor::Elem::F32,
        };
        let out = s
            .rope_as(block(x)?, block(cos)?, block(sin)?, head, elem)
            .map_err(TtError::from)?;
        Ok(self.insert_any(out))
    }
}
