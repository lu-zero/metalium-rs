//! Element-wise ops as SFPU programs (`isa-coverage.md` S1): the
//! `crate::kind` ops, bit for bit `burn-flex`'s, and `kind_sfpu`'s beyond them.
//!
//! Each program reads its operands from the kernel's rows
//! (`super::kernel::A_ROW`, `B_ROW`) and writes `OUT_ROW`. `SFPMAD` rounds to
//! nearest even and flushes denormals, as Flex's `f32` does but for those
//! (`fma_bh`, which `fma_oracle` holds to `VectorUnitMAD.md`); the
//! integer tests of `RELU` are the same predicate in `SFPGT`'s total order.
//! `step19_eltwise` holds every kind to `burn-flex`.

mod binary;
mod dispatch;
mod erf;
mod exact;
mod exp_log;
mod hyperbolic;
pub mod kind_sfpu;
mod power;
mod reference;
pub mod rem;
mod trig;

use crate::kind;
use crate::tensor::Elem;

use super::kernel::Operands;
use super::{
    approx, chain, col0, integer, interp, kernel, round, row_limit, with_rows, ConfigLReg,
    LoopPolicy,
};

pub use binary::is_staged;
pub(crate) use binary::{binary_constants, chain_link, divide, scale_large_divisor, staged_at};
pub(crate) use dispatch::add_code_at;
pub use dispatch::{
    code2, code_for, code_for_rows, code_for_rows_as, program, program2, program_for,
};
pub use erf::{
    erf_program, erfc_mid, erfcx64, erfcx_cheb, erfcx_clenshaw_f32, gelu_backward_bound,
    gelu_exp_program, gelu_program, piece_cheb, piece_clenshaw_f32, Fit, Piece, ASIN_FIT, ATAN_FIT,
    ERFC_BOUND, ERFC_DEG, ERFC_HI, ERFC_LO, ERFC_MID, ERFC_TAIL, ERF_BOUND, GELU_BOUND, PIECES,
};
pub use exact::exact_in_place;
pub(crate) use exact::greater_fill_in_place;
pub use exp_log::{
    exp_program, expm1_program, log1p_program, log_program, with_nonpositive_exp, EXPM1_BOUND,
    EXP_BOUND, LOG1P_BOUND, LOG_BOUND,
};
pub use hyperbolic::{
    asinh_acosh_program, atanh_program, log_sigmoid_program, sigmoid_program, sinh_cosh_program,
    tanh_program, ACOSH_BOUND, ASINH_BOUND, ATANH_BOUND, COSH_BOUND, LOG_SIGMOID_BOUND,
    SIGMOID_BOUND, SINH_BOUND, TANH_BOUND,
};
pub use power::{pow_bound, pow_fix, sqrt_program, RSQRT_BOUND};
pub use reference::{gelu_reference, pow_reference, reference, reference_for, reference_op};
pub use trig::{
    asin_acos_program, atan2_program, atan_program, sin_cos_program, tan_program, trig_reduce,
    ACOS_BOUND, ASIN_BOUND, ASIN_FIT_BOUND, ATAN2_BOUND, ATAN_BOUND, ATAN_FIT_BOUND, COS_BOUND,
    SIN_BOUND, TAN_BOUND,
};

/// `+inf`'s bits plus one: the first positive NaN.
const FIRST_NAN: u32 = 0x7f80_0001;

/// The IEEE comparisons, tensor with tensor, with their scalar forms.
const COMPARES: [(u32, u32); 6] = [
    (kind_sfpu::EQ, kind_sfpu::EQ_S),
    (kind_sfpu::NE, kind_sfpu::NE_S),
    (kind_sfpu::GT, kind_sfpu::GT_S),
    (kind_sfpu::GE, kind_sfpu::GE_S),
    (kind_sfpu::LT, kind_sfpu::LT_S),
    (kind_sfpu::LE, kind_sfpu::LE_S),
];

/// `kind`'s tensor-with-tensor comparison, if it is one of either form.
fn compare_of(kind: u32) -> Option<u32> {
    COMPARES
        .iter()
        .find(|(t, s)| *t == kind || *s == kind)
        .map(|(t, _)| *t)
}

/// What `x (cmp) y` is for two FP32 values by IEEE, as Flex compares.
pub fn ieee_compare(cmp: u32, x: f32, y: f32) -> bool {
    match compare_of(cmp).expect("a comparison") {
        kind_sfpu::EQ => x == y,
        kind_sfpu::NE => x != y,
        kind_sfpu::GT => x > y,
        kind_sfpu::GE => x >= y,
        kind_sfpu::LT => x < y,
        _ => x <= y,
    }
}

/// An op's element types: one per operand, and its output's.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Sig {
    pub inputs: &'static [Elem],
    pub out: Elem,
}

/// What `kind` computes on and what it produces (`crate::tensor::Elem`). The
/// session refuses any other operand (`TensorError::Elem`).
pub fn elems(kind: u32) -> Sig {
    use Elem::{Bool, F32};
    let sig = |inputs, out| Sig { inputs, out };
    if let Some(s) = super::chain::sig(kind) {
        return s;
    }
    // The Approx programs (`approx.rs`) are `F32` to `F32`, unary but for one.
    if super::approx::is_approx(kind) {
        return match kind {
            super::approx::kind::SILU_MUL => sig(&[F32, F32], F32),
            _ => sig(&[F32], F32),
        };
    }
    if (kind_sfpu::HARDWARE_ROUND..kind_sfpu::HARDWARE_ROUND + 6).contains(&kind) {
        return sig(&[F32], F32);
    }
    if let Some((op, scalar)) = super::integer::operation(kind) {
        return sig(
            if scalar || op == 14 {
                &[Elem::I32]
            } else {
                &[Elem::I32, Elem::I32]
            },
            if (8..=13).contains(&op) {
                Bool
            } else {
                Elem::I32
            },
        );
    }
    match kind {
        kind_sfpu::BOOL_NOT => sig(&[Bool], Bool),
        kind_sfpu::BOOL_AND | kind_sfpu::BOOL_OR | kind_sfpu::BOOL_XOR => sig(&[Bool, Bool], Bool),
        kind_sfpu::EQ..=kind_sfpu::LE => sig(&[F32, F32], Bool),
        kind_sfpu::EQ_S..=kind_sfpu::IS_INF => sig(&[F32], Bool),
        kind_sfpu::MASK_FILL | kind_sfpu::SCALE_MASK_FILL => sig(&[F32, Bool], F32),
        kind_sfpu::MASK_WHERE => sig(&[F32, Bool, F32], F32),
        kind_sfpu::MUL_ADD | kind_sfpu::ADD_ADD => sig(&[F32, F32, F32], F32),
        kind_sfpu::INT_MASK_FILL => sig(&[Elem::I32, Bool], Elem::I32),
        kind_sfpu::INT_MASK_WHERE => sig(&[Elem::I32, Bool, Elem::I32], Elem::I32),
        kind_sfpu::BOOL_MASK_FILL => sig(&[Bool, Bool], Bool),
        kind_sfpu::BOOL_MASK_WHERE => sig(&[Bool, Bool, Bool], Bool),
        kind_sfpu::INT_ABS => sig(&[Elem::I32], Elem::I32),
        kind_sfpu::POW_I => sig(&[F32, Elem::I32], F32),
        kind_sfpu::I32_TO_F32 => sig(&[Elem::I32], F32),
        kind_sfpu::BOOL_TO_F32 => sig(&[Bool], F32),
        kind_sfpu::BOOL_TO_I32 => sig(&[Bool], Elem::I32),
        kind_sfpu::INDEX_TO_I32 | kind_sfpu::F32_TO_I32 => sig(&[F32], Elem::I32),
        kind_sfpu::ROUND..=kind_sfpu::TRUNC => sig(&[F32], F32),
        kind_sfpu::POW2_FLOOR | kind_sfpu::POW2_FLOOR_INV => sig(&[F32], F32),
        _ => sig(&[F32, F32], F32),
    }
}

/// Whether `kind` gives the host's bits exactly or an approximation held to a
/// derived bound -- which decides whether burn-tt's exact mode may run it on
/// the device.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Accuracy {
    /// Flex's bits, every input.
    Exact,
    /// Within a derived bound: `Program::recip`'s ulp, `EXP_BOUND`, ...
    Approximate,
}

/// [`Accuracy`] of `kind`.
pub fn accuracy(kind: u32) -> Accuracy {
    if let Some(a) = super::chain::accuracy(kind) {
        return a;
    }
    // The Approx programs are approximations, held to their bounds.
    if super::approx::is_approx(kind) {
        return Accuracy::Approximate;
    }
    match kind {
        kind_sfpu::RECIP
        | kind_sfpu::DIV
        | kind_sfpu::DIV_SCALAR
        | kind_sfpu::EXP
        | kind_sfpu::LOG
        | kind_sfpu::SQRT..=kind_sfpu::POW_I
        | kind_sfpu::EXPM1
        | kind_sfpu::SIGMOID
        | kind_sfpu::SILU
        | kind_sfpu::SILU_MUL
        | kind_sfpu::SUB_EXP
        | kind_sfpu::TANH
        | kind_sfpu::ERF
        | kind_sfpu::GELU
        | kind_sfpu::GELU_BACKWARD
        | kind_sfpu::SINH..=kind_sfpu::LOG_SIGMOID_BACKWARD
        | kind_sfpu::SIN..=kind_sfpu::ACOS => Accuracy::Approximate,
        _ => Accuracy::Exact,
    }
}

/// What operands `kind` takes, if the SFPU has it.
pub fn operands(kind: u32) -> Option<Operands> {
    if super::chain::is_chain(kind) {
        return super::chain::operands(kind);
    }
    if super::approx::is_approx(kind) {
        return Some(match kind {
            super::approx::kind::SILU_MUL => Operands::Binary,
            _ => Operands::Unary,
        });
    }
    if (kind_sfpu::HARDWARE_ROUND..kind_sfpu::HARDWARE_ROUND + 6).contains(&kind) {
        return Some(Operands::Unary);
    }
    if let Some((op, scalar)) = super::integer::operation(kind) {
        return Some(if scalar || op == 14 {
            Operands::Unary
        } else {
            Operands::Binary
        });
    }
    if matches!(kind, kind_sfpu::ROUND..=kind_sfpu::POW2_FLOOR_INV) {
        return Some(Operands::Unary);
    }
    Some(match kind {
        kind::ADD
        | kind_sfpu::ADD_RELU
        | kind_sfpu::SUB_EXP
        | kind::SUB
        | kind::MUL
        | kind::RELU_BACKWARD
        | kind_sfpu::DIV
        | kind_sfpu::BOOL_AND
        | kind_sfpu::BOOL_OR
        | kind_sfpu::BOOL_XOR
        | kind_sfpu::EQ..=kind_sfpu::LE
        | kind_sfpu::MASK_FILL
        | kind_sfpu::SCALE_MASK_FILL
        | kind_sfpu::INT_MASK_FILL
        | kind_sfpu::BOOL_MASK_FILL
        | kind_sfpu::PRELU
        | kind_sfpu::POW
        | kind_sfpu::POW_I
        | kind_sfpu::SIGMOID_BACKWARD
        | kind_sfpu::GELU_BACKWARD
        | kind_sfpu::LOG_SIGMOID_BACKWARD
        | kind_sfpu::SILU_MUL
        | kind_sfpu::ATAN2 => Operands::Binary,
        kind_sfpu::MASK_WHERE
        | kind_sfpu::INT_MASK_WHERE
        | kind_sfpu::BOOL_MASK_WHERE
        | kind_sfpu::MUL_ADD
        | kind_sfpu::ADD_ADD => Operands::Ternary,
        kind_sfpu::REM => Operands::Binary,
        kind_sfpu::REM_S => Operands::Unary,
        kind::MUL_SCALAR
        | kind::ADD_SCALAR
        | kind::RELU
        | kind_sfpu::RECIP
        | kind_sfpu::DIV_SCALAR
        | kind_sfpu::EXP
        | kind_sfpu::LOG
        | kind_sfpu::BOOL_NOT
        | kind_sfpu::NEG..=kind_sfpu::HARD_SIGMOID
        | kind_sfpu::EQ_S..=kind_sfpu::IS_INF
        | kind_sfpu::FILL..=kind_sfpu::LOG1P
        | kind_sfpu::POW_S
        | kind_sfpu::I32_TO_F32
        | kind_sfpu::INDEX_TO_I32
        | kind_sfpu::BOOL_TO_F32
        | kind_sfpu::BOOL_TO_I32
        | kind_sfpu::INT_ABS
        | kind_sfpu::EXPM1
        | kind_sfpu::SIGMOID
        | kind_sfpu::SILU
        | kind_sfpu::TANH
        | kind_sfpu::ERF
        | kind_sfpu::GELU
        | kind_sfpu::SINH..=kind_sfpu::LOG_SIGMOID
        | kind_sfpu::SIN..=kind_sfpu::ATAN
        | kind_sfpu::ASIN
        | kind_sfpu::ACOS => Operands::Unary,
        kind::ADD_ROW => Operands::RowBroadcast,
        _ => return None,
    })
}

/// How a binary op's second operand meets the first.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Broadcast {
    /// The same shape.
    None,
    /// `[1, cols]`: its one row added (or subtracted, ...) to every row.
    Row,
    /// `[rows, 1]`: its one column to every column.
    Col,
    /// `[R, cols]`, `R` a multiple of 32 that divides `A`'s rows: its rows repeated down `A`'s (a
    /// grouped-query mask over each key/value head's scores). The program is the same-shape one:
    /// only which of `B`'s tiles is read beside each of `A`'s changes
    /// (`tensor::sfpu_eltwise_blocks`).
    Block,
}

/// The kinds that take a broadcast second operand.
pub fn broadcasts(kind: u32) -> bool {
    if let Some(b) = super::chain::broadcasts(kind) {
        return b;
    }
    if matches!(kind, 0x170..=0x17d | 0x18e..=0x18f) {
        return true;
    }
    matches!(
        kind,
        kind::ADD
            | kind_sfpu::ADD_RELU
            | kind_sfpu::SUB_EXP
            | kind::SUB
            | kind::MUL
            | kind_sfpu::DIV
            | kind_sfpu::BOOL_AND
            | kind_sfpu::BOOL_OR
            | kind_sfpu::BOOL_XOR
            | kind_sfpu::EQ
            ..=kind_sfpu::LE
                | kind_sfpu::MASK_FILL
                | kind_sfpu::SCALE_MASK_FILL
                | kind_sfpu::INT_MASK_FILL
                | kind_sfpu::BOOL_MASK_FILL
                | kind_sfpu::PRELU
    )
}

/// Whether `kind`'s program computes each `Dst` row group from the same group of its operands
/// alone, so it may be built for tiles of fewer rows ([`code_for_rows`]): the element-wise
/// kinds a decode step's `[1, W]` activations run, each checked against its whole-tile program
/// (`row_limited_programs_keep_the_computed_rows`).
pub fn row_limited(kind: u32) -> bool {
    matches!(
        kind,
        kind::ADD
            | kind::SUB
            | kind::MUL
            | kind::MUL_SCALAR
            | kind::ADD_SCALAR
            | kind_sfpu::DIV
            | kind_sfpu::SIGMOID
            | kind_sfpu::SILU
            | kind_sfpu::SILU_MUL
            | super::approx::kind::SILU_MUL
            | kind_sfpu::MUL_ADD
            | kind_sfpu::ADD_ADD
            | kind_sfpu::SCALE_MASK_FILL
            | kind_sfpu::SUB_EXP
    )
}

/// The lanewise kinds whose whole-tile row loop is too long to replay (each row group's words
/// pushed again, `crate::code::Loop`), so that built for fewer rows they push a subset of the same
/// words: a decode step's `[1, W]` `tanh` 579 words a tile, not 4,615. Built for fewer rows, a row
/// loop is unrolled, so only up to [`LONG_ROWS`] rows (four row groups), where the longest
/// (`GELU`, ~720 words a group) still fits a program slot
/// (`long_kinds_limited_fit_a_slot_and_push_less`). `SILU` is [`row_limited`] at any row count,
/// as `SILU_MUL` is, its program one product shorter.
const LONG_LANEWISE: [u32; 16] = [
    kind_sfpu::RECIP,
    kind_sfpu::DIV_SCALAR,
    kind_sfpu::EXP,
    kind_sfpu::LOG,
    kind_sfpu::SQRT,
    kind_sfpu::RSQRT,
    kind_sfpu::LOG1P,
    kind_sfpu::EXPM1,
    kind_sfpu::TANH,
    kind_sfpu::ERF,
    kind_sfpu::GELU,
    kind_sfpu::SINH,
    kind_sfpu::COSH,
    kind_sfpu::ATANH,
    kind_sfpu::SIN,
    kind_sfpu::COS,
];

/// The most rows a [`LONG_LANEWISE`] kind is built for below a whole tile.
pub const LONG_ROWS: u32 = 8;

/// Whether `kind`'s program is built for tiles of `rows` rows ([`code_for_rows`]): fewer than 32,
/// and a [`row_limited`] kind, or a long lanewise one at up to [`LONG_ROWS`] rows.
pub fn row_limited_at(kind: u32, rows: u32) -> bool {
    if let Some(limited) = super::chain::row_limited_at(kind, rows) {
        return rows < 32 && limited;
    }
    rows < 32 && (row_limited(kind) || (rows <= LONG_ROWS && LONG_LANEWISE.contains(&kind)))
}

#[cfg(test)]
mod tests;
