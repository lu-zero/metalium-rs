//! What a tensor's padding holds, what each op needs of it and leaves in it, and the fill that
//! repairs it.

use tt_isa::dm::{record, TILE_SLOT};

use super::eltwise::Eltwise;
use super::error::Result;
use super::work::{arena_group, runs, staging, Job, Step, TransferBatch};
use super::DramTensor;

#[cfg(test)]
mod tests;

/// What a tensor's padding holds: the datums of its edge tiles past its last
/// row or column. A tensor with no ragged edge has none, and is always
/// [`Pad::Zero`] (`DramTensor::set_pad`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Pad {
    /// Zeros, of either sign: the identity of a sum, so a matmul's `K` and a
    /// column sum may run over it.
    Zero,
    /// Whatever an op left there.
    Undefined,
}

/// What an op needs of an input's padding.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PadNeed {
    /// Nothing: the op never lets padding reach a real datum.
    Any,
    /// [`Pad::Zero`].
    Zero,
}

/// An op's padding rules, as data: what it needs of each input's padding and
/// what it leaves in its output's, from the op's algebra (`f(0) == 0` is a
/// fact about `f`). Part of every device op's definition
/// (`docs/guide/adding-an-op.md`, "Padding declared").
pub trait OpPadding {
    fn requires(&self, input: usize) -> PadNeed;
    /// The output's padding, given the inputs' tensors (their pads and shapes).
    fn produces(&self, inputs: &[&DramTensor]) -> Pad;
}

/// [`sum_rows`]'s padding rules. It reads only a ragged tensor's valid rows
/// (`record::SUM`), so it needs nothing of the input's padding; its output's
/// padding rows are zeroed, and its padding columns are sums of the input's.
pub struct SumRows;

impl OpPadding for SumRows {
    fn requires(&self, _: usize) -> PadNeed {
        PadNeed::Any
    }
    fn produces(&self, inputs: &[&DramTensor]) -> Pad {
        let a = inputs[0];
        if a.pad() == Pad::Zero || a.cols % 32 == 0 {
            Pad::Zero
        } else {
            Pad::Undefined
        }
    }
}

/// [`matmul_dram`]'s padding rules. The Matrix Unit runs over whole tiles, so
/// both operands' padding along `K` enters every product; zero there, and
/// along `M` and `N`, gives zero in the output's padding too.
pub struct MatmulPadding;

impl OpPadding for MatmulPadding {
    fn requires(&self, _: usize) -> PadNeed {
        PadNeed::Zero
    }
    fn produces(&self, _: &[&DramTensor]) -> Pad {
        Pad::Zero
    }
}

/// For `op(A) @ op(B)`, per operand: is its `K` whole tiles while it has padding
/// elsewhere? Then its padding is all off `K` -- `op(A)`'s past `M`, `op(B)`'s past
/// `N` -- where it reaches only the output's padding rows (columns), never a real
/// datum, so the operand needs no refill whatever it holds there; the output's
/// padding is then undefined unless the operand's was zero. `false` for an
/// operand with no padding at all, or with padding along `K`, which the matmul
/// needs zero ([`MatmulPadding`]).
pub fn matmul_padding_off_k(
    a: &DramTensor,
    a_transposed: bool,
    b: &DramTensor,
    b_transposed: bool,
) -> [bool; 2] {
    // `(K, the other)` of each operand as stored.
    let (ak, am) = if a_transposed {
        (a.rows, a.cols)
    } else {
        (a.cols, a.rows)
    };
    let (bk, bn) = if b_transposed {
        (b.cols, b.rows)
    } else {
        (b.rows, b.cols)
    };
    [ak % 32 == 0 && am % 32 != 0, bk % 32 == 0 && bn % 32 != 0]
}

impl Eltwise {
    /// For the S2 kinds (10.2c): does a zero `a` -- with `b`, `c` zero where
    /// `b_zero`, `c_zero` say -- give a zero (of either sign)? From each op's
    /// algebra, its scalars known.
    fn zero_at_zero(&self, kind: u32, b_zero: bool, c_zero: bool) -> bool {
        use crate::sfpu::ops::{ieee_compare, kind_sfpu::*};
        let (s, s2) = (self.scalar, self.scalar2);
        let is_zero = |x: f32| x.to_bits() & 0x7fff_ffff == 0;
        match kind {
            NEG | ABS | SIGN | LEAKY_RELU | PRELU | IS_NAN | IS_INF => true,
            // `f32::clamp`: `0` stays where `min <= 0 <= max`.
            CLAMP => s <= 0.0 && 0.0 <= s2,
            // The scalar where it is not below (above) zero, `x` for a NaN one.
            CLAMP_MIN => s.is_nan() || s <= 0.0,
            CLAMP_MAX => s.is_nan() || s >= 0.0,
            // `alpha * 0 + beta`, clamped: `beta` (or zero) where `beta <= 0`.
            HARD_SIGMOID => s.is_finite() && s2 <= 0.0,
            EQ..=LE => b_zero && !ieee_compare(kind, 0.0, 0.0),
            EQ_S..=LE_S => !ieee_compare(kind, 0.0, s),
            MASK_FILL => b_zero || is_zero(s),
            MASK_WHERE => b_zero || c_zero,
            // Raw words, so zero is the all-zero word alone (the
            // float kinds' `-0.0` is `i32::MIN` here) and `|0| = 0`.
            INT_MASK_FILL | BOOL_MASK_FILL => b_zero || s.to_bits() == 0,
            INT_MASK_WHERE | BOOL_MASK_WHERE => b_zero || c_zero,
            INT_ABS => true,
            // 10.2d-f: `f(±0) = ±0`.
            SQRT | EXPM1 | TANH | ERF | GELU | SINH | ASINH | ATANH | SIN | TAN | ATAN | ASIN => {
                true
            }
            // The Approx twins of `tanh` and `gelu`.
            crate::sfpu::approx::kind::TANH | crate::sfpu::approx::kind::GELU => true,
            // `0^s = 0` for `s > 0`.
            POW_S => s > 0.0,
            // `g (1/2)` and `g 0 1`: zero with the gradient's padding.
            GELU_BACKWARD | SIGMOID_BACKWARD | LOG_SIGMOID_BACKWARD => b_zero,
            // `0 * 0.5`, then times `y`.
            SILU => true,
            SILU_MUL | crate::sfpu::approx::kind::SILU_MUL => b_zero,
            // `atan2(+0, +0) = +0`.
            ATAN2 => b_zero,
            // `((0 % s) + s) % s` is a zero (the sign of `s`) for a
            // finite nonzero `s`; a zero, infinite or NaN `s` gives NaN.
            REM_S => s.is_finite() && !is_zero(s),
            _ => false,
        }
    }
}

impl OpPadding for Eltwise {
    /// The data mover computes a tile's datums independently, so padding
    /// never reaches a real datum.
    fn requires(&self, _: usize) -> PadNeed {
        PadNeed::Any
    }
    fn produces(&self, inputs: &[&DramTensor]) -> Pad {
        use crate::kind;
        let zero = |i: usize| inputs.get(i).is_some_and(|t| t.pad() == Pad::Zero);
        // A broadcast operand goes into the padding of the dimension it is
        // broadcast along: `0 + b` there is `b`. With no padding along it, the
        // other dimension's padding is `0 (op) 0`, zero for `ADD` and `SUB`.
        if let (Some(a), Some(b)) = (inputs.first(), inputs.get(1)) {
            if (b.rows, b.cols) != (a.rows, a.cols) || self.kind == kind::ADD_ROW {
                let along_clear = if b.rows == 1 {
                    a.rows % 32 == 0
                } else {
                    a.cols % 32 == 0
                };
                use crate::sfpu::ops::kind_sfpu;
                // `0 && b` is false wherever `a`'s padding is, and so is
                // `mask ? 0 : 0`.
                let z = (self.kind == kind_sfpu::BOOL_AND && zero(0))
                    || (self.kind == kind_sfpu::MASK_FILL
                        && zero(0)
                        && self.scalar.to_bits() & 0x7fff_ffff == 0)
                    || (matches!(
                        self.kind,
                        kind_sfpu::INT_MASK_FILL | kind_sfpu::BOOL_MASK_FILL
                    ) && zero(0)
                        && self.scalar.to_bits() == 0)
                    || (matches!(
                        self.kind,
                        kind::ADD
                            | kind::SUB
                            | kind::ADD_ROW
                            | kind_sfpu::BOOL_OR
                            | kind_sfpu::BOOL_XOR
                    ) && zero(0)
                        && zero(1)
                        && along_clear);
                return if z { Pad::Zero } else { Pad::Undefined };
            }
        }
        let z = match self.kind {
            // `0 (op) 0` is a zero.
            kind::ADD | kind::SUB | kind::MUL => zero(0) && zero(1),
            // `0 * s` is a zero unless `s` is infinite or NaN.
            kind::MUL_SCALAR => zero(0) && self.scalar.is_finite(),
            // `0 + s` is a zero only if `s` is.
            kind::ADD_SCALAR => zero(0) && self.scalar == 0.0,
            kind::RELU => zero(0),
            // `a > 0 ? g : 0`: zero where either is.
            kind::RELU_BACKWARD => zero(0) || zero(1),
            // The row goes into every row, padding rows included; a tensor
            // with none keeps only padding columns, `0 + 0`.
            kind::ADD_ROW => zero(0) && zero(1) && inputs[0].rows % 32 == 0,
            // `false && b`, and `false || false`, `false != false`; `!false`
            // is true.
            crate::sfpu::ops::kind_sfpu::BOOL_AND => zero(0) || zero(1),
            crate::sfpu::ops::kind_sfpu::BOOL_OR | crate::sfpu::ops::kind_sfpu::BOOL_XOR => {
                zero(0) && zero(1)
            }
            k => zero(0) && self.zero_at_zero(k, zero(1), zero(2)),
        };
        if z {
            Pad::Zero
        } else {
            Pad::Undefined
        }
    }
}

/// Set `t`'s padding to `value` in place: a [`record::FILL_PAD`] over its edge
/// tiles only, dealt out in runs to `units` tiles. Nothing at all when `t`
/// has no ragged edge.
pub fn fill_pad(t: &DramTensor, value: f32, units: usize) -> Result<Vec<Job>> {
    let group = arena_group(192);
    let [rt, ct] = t.grid();
    let (rows, cols) = (t.rows % 32, t.cols % 32);
    let edges = if rows != 0 { ct } else { 0 }
        + if cols != 0 {
            rt - usize::from(rows != 0)
        } else {
            0
        };
    if edges == 0 {
        return Ok(Vec::new());
    }
    let stage = staging("fill-pad slots", group)?;
    let r = t.tensor_ref();
    // B reads each edge tile and fills its padding; NC writes it back. Batches
    // of half the staging alternate, so NC writes one while B fills the next.
    let per_batch = group / 2;
    let head = |op: u32, first: usize, count: usize, stage: u64| {
        [
            op,
            value.to_bits(),
            first as u32,
            count as u32,
            rows as u32,
            cols as u32,
            stage as u32,
            rt as u32,
        ]
    };
    Ok(runs(edges, units, group)
        .into_iter()
        .map(|run| {
            let batches = (run.start..run.end)
                .step_by(per_batch)
                .enumerate()
                .map(|(b, first)| {
                    let count = per_batch.min(run.end - first);
                    let at = stage + (b % 2 * per_batch) as u64 * TILE_SLOT;
                    let side =
                        |op: u32| vec![head(op, first, count, at), r.encode()[0], r.encode()[1]];
                    TransferBatch {
                        read: side(record::FILL_PAD),
                        write: side(record::PAD_WRITE),
                    }
                })
                .collect();
            vec![Step::Transfer {
                what: "fill-pad list",
                depth: 2,
                batches,
            }]
        })
        .collect())
}
