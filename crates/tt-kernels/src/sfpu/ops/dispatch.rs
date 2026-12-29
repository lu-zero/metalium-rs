//! From a kind to its whole-tile program: what the kernels, the sessions and the fusers ask for.

use tt_isa::isa::Instruction;

use crate::kind;

use super::super::kernel::{bias_row, Operands, A_ROW, B_ROW, OUT_ROW};
use super::super::{Cond, Format, LReg, Program};
use super::binary::{binary_body, binary_constants, divide, staged};
use super::erf::{erf_program, gelu_exp_program, gelu_program};
use super::exact::exact_program;
use super::exp_log::{exp_program, expm1_program, log1p_program, log_program};
use super::hyperbolic::{
    asinh_acosh_program, atanh_program, log_sigmoid_program, sigmoid_program, sinh_cosh_program,
    tanh_program,
};
use super::power::{i32_to_float, pow_program, sqrt_program, PowY};
use super::trig::{asin_acos_program, atan2_program, atan_program, sin_cos_program, tan_program};
use super::{broadcasts, kind_sfpu, operands, rem, row_limited_at, Broadcast, FIRST_NAN};

/// [`code_for`] for tiles of which only the first `rows` tensor rows are computed
/// (`super::with_rows`): the other rows of the output tile are left as `Dst` held them. Where
/// not [`row_limited_at`] (32 rows, other kinds), [`code_for`].
pub fn code_for_rows(
    kind: u32,
    scalars: [f32; 2],
    bcast: Broadcast,
    rows: u32,
) -> Option<(Operands, crate::code::Code)> {
    if !row_limited_at(kind, rows) {
        return code_for(kind, scalars, bcast);
    }
    super::with_rows(rows, || code_for(kind, scalars, bcast))
}

/// [`code_for_rows`], its result then rounded to BF16 in place where `quantized`
/// (`bf16::quantize_code` over `OUT_ROW`'s tile, for the same rows): a BF16 run's math
/// (`sfpu::kernel::Formats`; roadmap W1, native BF16 arithmetic).
pub fn code_for_rows_as(
    kind: u32,
    scalars: [f32; 2],
    bcast: Broadcast,
    rows: u32,
    quantized: bool,
) -> Option<(Operands, crate::code::Code)> {
    let build = || {
        code_for(kind, scalars, bcast).map(|(o, c)| {
            if quantized {
                (o, c.then(crate::bf16::quantize_code(OUT_ROW)))
            } else {
                (o, c)
            }
        })
    };
    if !row_limited_at(kind, rows) {
        build()
    } else {
        super::with_rows(rows, build)
    }
}

/// `kind::ADD`'s program with its operands at `Dst` rows `a_at` and `b_at` and its sum stored at
/// `out_at` (each a tile's 64 rows): the instructions [`code_for`] gives `kind::ADD` with no
/// broadcast, the same loads, add and store, only their rows moved (`out_at` may be `a_at`: each
/// row group is loaded before it is stored). The add of the fused MoE combine
/// (`tensor::combine_dense_jobs`), which must be today's `float_add` bit for bit
/// (`add_at_is_code_for_add`).
pub(crate) fn add_code_at(a_at: u32, b_at: u32, out_at: u32) -> crate::code::Code {
    let mut p = Program::new();
    binary_constants(&mut p, kind::ADD, [0.0, 0.0]);
    p.for_each_row_group(64, |p, o| {
        binary_body(p, kind::ADD, a_at + o, b_at + o, out_at + o)
    });
    p.finish_code()
}

/// The program for `kind` with its second operand broadcast as `bcast`, and
/// what operands it takes; `None` where there is none. A row broadcast reads
/// the row's two faces from where the kernel lays them, which depends on the
/// row group, so its loop is unrolled; a column broadcast first copies column 0
/// of `B`'s tile, as it was read, into every column ([`Program::broadcast_col0`],
/// the tile `READ_BROADCAST_COL` would have made), then runs the plain binary
/// program.
pub fn program_for(
    kind: u32,
    scalars: [f32; 2],
    bcast: Broadcast,
) -> Option<(Operands, Vec<Instruction>)> {
    code_for(kind, scalars, bcast).map(|(o, c)| (o, c.expand()))
}

/// [`program_for`] as a role's slot holds it: its long row loops stored
/// once, the runner's block repeats beside them (`crate::code`).
pub fn code_for(
    kind: u32,
    scalars: [f32; 2],
    bcast: Broadcast,
) -> Option<(Operands, crate::code::Code)> {
    if !fill_kept(kind, scalars) {
        return None;
    }
    match bcast {
        Broadcast::None => code2(kind, scalars),
        _ if !broadcasts(kind) => None,
        // A chain's links are same-shape programs: a column is copied out first, a row is not.
        Broadcast::Row if super::chain::is_chain(kind) => None,
        Broadcast::Block => code2(kind, scalars),
        Broadcast::Col => {
            let (_, math) = code2(kind, scalars)?;
            let mut p = Program::with_policy(super::LoopPolicy::Unrolled);
            p.broadcast_col0(B_ROW);
            Some((Operands::ColBroadcast, p.finish_code().then(math)))
        }
        Broadcast::Row => {
            let mut p = Program::with_policy(super::LoopPolicy::Unrolled);
            binary_constants(&mut p, kind, scalars);
            p.for_each_row_group(64, |p, o| {
                binary_body(p, kind, A_ROW + o, bias_row(o / 4) + (o & 2), OUT_ROW + o)
            });
            Some((Operands::RowBroadcast, p.finish_code()))
        }
    }
}

/// Whether `kind`'s fill is one its program stores as `MASK_FILL` does: `SCALE_MASK_FILL` stores
/// its result in FP32, which would change a denormal or a NaN's payload that `MASK_FILL` moves as
/// raw bits.
fn fill_kept(kind: u32, [_, fill]: [f32; 2]) -> bool {
    kind != kind_sfpu::SCALE_MASK_FILL || fill == 0.0 || fill.is_normal() || fill.is_infinite()
}

/// The program for `kind` (with its scalar), and what operands it takes, or
/// `None` for a kind with no SFPU program. `ADD_ROW` is `ADD` with a row
/// broadcast ([`program_for`]).
pub fn program(kind: u32, scalar: f32) -> Option<(Operands, Vec<Instruction>)> {
    program2(kind, [scalar, 0.0])
}

/// [`program`] for a kind with two scalars ([`kind_sfpu::CLAMP`],
/// [`kind_sfpu::HARD_SIGMOID`]).
pub fn program2(kind: u32, scalars: [f32; 2]) -> Option<(Operands, Vec<Instruction>)> {
    code2(kind, scalars).map(|(o, c)| (o, c.expand()))
}

/// [`program2`] as a role's slot holds it ([`code_for`]).
pub fn code2(kind: u32, scalars: [f32; 2]) -> Option<(Operands, crate::code::Code)> {
    if super::chain::is_chain(kind) {
        return super::chain::code(kind);
    }
    if !fill_kept(kind, scalars) {
        return None;
    }
    // The approximate programs (`approx.rs`).
    if let Some(code) = super::approx::code(kind) {
        return Some((operands(kind)?, code));
    }
    if (kind_sfpu::HARDWARE_ROUND..kind_sfpu::HARDWARE_ROUND + 6).contains(&kind) {
        use tt_isa::numerics::stochastic::{Precision, Rounding};
        let offset = kind - kind_sfpu::HARDWARE_ROUND;
        let precision = if offset < 3 {
            Precision::Bf16
        } else {
            Precision::Tf32
        };
        let rounding = match offset % 3 {
            0 => Rounding::Nearest,
            1 => Rounding::Stochastic,
            _ => Rounding::TowardZero,
        };
        let mut p = Program::new();
        p.for_each_row_group(64, |p, o| {
            p.load(LReg::L0, Format::Int32, A_ROW + o);
            p.hardware_round(LReg::L0, LReg::L2, precision, rounding);
            p.store(LReg::L2, Format::Int32, OUT_ROW + o);
        });
        return Some((Operands::Unary, p.finish_code()));
    }
    if matches!(kind, kind_sfpu::ROUND..=kind_sfpu::POW2_FLOOR_INV) {
        use super::round::{self, RoundOp};
        let mut p = Program::new();
        p.for_each_row_group(64, |p, o| {
            p.load(LReg::L0, Format::Int32, A_ROW + o);
            match kind {
                kind_sfpu::ROUND => round::body(p, RoundOp::Even),
                kind_sfpu::FLOOR => round::body(p, RoundOp::Floor),
                kind_sfpu::CEIL => round::body(p, RoundOp::Ceil),
                kind_sfpu::TRUNC => round::body(p, RoundOp::Trunc),
                kind_sfpu::POW2_FLOOR => {
                    p.loadi_bits(LReg::L3, 0x7f80_0000);
                    p.and(LReg::L0, LReg::L3, LReg::L2);
                }
                kind_sfpu::POW2_FLOOR_INV => {
                    p.loadi_bits(LReg::L3, 0x7f80_0000);
                    p.and(LReg::L0, LReg::L3, LReg::L1);
                    p.loadi_bits(LReg::L4, 0x7f00_0000);
                    p.mov(LReg::L1, LReg::L2);
                    p.isub_from(LReg::L4, LReg::L2); // 254 - e, in the exponent field
                                                     // `e >= 254` would make the field 0 or negative: 2^-126 instead.
                    p.if_(Cond::LessEq(LReg::L4, LReg::L1), |p| {
                        p.loadi_bits(LReg::L2, 0x0080_0000)
                    });
                }
                _ => round::to_i32(p),
            }
            p.store(LReg::L2, Format::Int32, OUT_ROW + o);
        });
        return Some((Operands::Unary, p.finish_code()));
    }
    // The exact remainder (`rem.rs`).
    match kind {
        kind_sfpu::REM => {
            let code = rem::code(rem::Variant::Exact, rem::Divisor::Tile);
            return Some((Operands::Binary, code));
        }
        kind_sfpu::REM_S => {
            let code = rem::code(rem::Variant::Exact, rem::Divisor::Scalar(scalars[0]));
            return Some((Operands::Unary, code));
        }
        _ => {}
    }
    if let Some((op, scalar)) = super::integer::operation(kind) {
        let mut p = Program::new();
        p.for_each_row_group(64, |p, o| {
            p.load(LReg::L0, Format::Int32, A_ROW + o);
            if scalar {
                p.loadi_bits(LReg::L1, scalars[0].to_bits());
            } else if op != 14 {
                p.load(LReg::L1, Format::Int32, B_ROW + o);
            }
            if op == 15 || op == 16 {
                p.loadi_bits(LReg::L3, 1);
                p.if_(Cond::Eq0(LReg::L1), |p| p.mov(LReg::ZERO, LReg::L3));
                p.store(LReg::L3, Format::Int32, super::kernel::C_ROW + o);
            }
            super::integer::body(p, op);
            p.store(LReg::L2, Format::Int32, OUT_ROW + o);
        });
        return Some((
            if scalar || op == 14 {
                Operands::Unary
            } else {
                Operands::Binary
            },
            p.finish_code(),
        ));
    }
    if let Some(code) = staged(kind) {
        return Some((Operands::Binary, code));
    }
    let scalar = scalars[0];
    let mut p = Program::new();
    if let Some(o) = exact_program(&mut p, kind, scalars) {
        return Some((o, p.finish_code()));
    }
    let mut p = Program::new();
    let operands = match kind {
        kind::ADD
        | kind_sfpu::ADD_RELU
        | kind_sfpu::SUB_EXP
        | kind::SUB
        | kind::MUL
        | kind_sfpu::DIV
        | kind_sfpu::BOOL_AND
        | kind_sfpu::BOOL_OR
        | kind_sfpu::BOOL_XOR
        | kind_sfpu::EQ..=kind_sfpu::LE
        | kind_sfpu::MASK_FILL
        | kind_sfpu::SCALE_MASK_FILL
        | kind_sfpu::INT_MASK_FILL
        | kind_sfpu::BOOL_MASK_FILL
        | kind_sfpu::PRELU => {
            binary_constants(&mut p, kind, scalars);
            p.for_each_row_group(64, |p, o| {
                binary_body(p, kind, A_ROW + o, B_ROW + o, OUT_ROW + o)
            });
            Operands::Binary
        }
        kind::MUL_SCALAR | kind::ADD_SCALAR => {
            p.loadi(LReg::L3, scalar);
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Fp32, A_ROW + o);
                if kind == kind::MUL_SCALAR {
                    p.mul(LReg::L0, LReg::L3, LReg::L2);
                } else {
                    p.add(LReg::L0, LReg::L3, LReg::L2);
                }
                p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
            });
            Operands::Unary
        }
        // `max(x, 0)` as the mover has it: `x` where it is positive and not
        // NaN (`+0 < x <= +inf` in the total order), `+0` everywhere else --
        // and `RELU_BACKWARD`'s gradient on the same lanes.
        kind::RELU | kind::RELU_BACKWARD => {
            let backward = kind == kind::RELU_BACKWARD;
            p.loadi_bits(LReg::L5, FIRST_NAN);
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Fp32, A_ROW + o);
                if backward {
                    p.load(LReg::L1, Format::Fp32, B_ROW + o);
                }
                p.mov(LReg::ZERO, LReg::L2);
                p.if_(Cond::Less(LReg::ZERO, LReg::L0), |p| {
                    p.if_(Cond::Less(LReg::L0, LReg::L5), |p| {
                        p.mov(if backward { LReg::L1 } else { LReg::L0 }, LReg::L2)
                    })
                });
                p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
            });
            if backward {
                Operands::Binary
            } else {
                Operands::Unary
            }
        }
        // Each row group reads its column half of the broadcast row from the
        // rows the kernel laid it in, which depend on the group: unrolled.
        kind_sfpu::RECIP => {
            p.loadi_bits(LReg::L6, f32::MAX.to_bits());
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Fp32, A_ROW + o);
                p.recip(LReg::L0, LReg::L2, LReg::L3, LReg::L4, LReg::L6);
                p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::DIV_SCALAR => {
            p.loadi_bits(LReg::L6, f32::MAX.to_bits());
            p.loadi_bits(LReg::L7, 0x7f80_0000);
            // A divisor above `2^100`: both sides times `2^-64`, as
            // `scale_large_divisor` does, the scalar's here.
            let large = scalar.abs() > f32::from_bits(0x7180_0000);
            p.loadi(
                LReg::L1,
                if large {
                    scalar * f32::from_bits(0x1f80_0000)
                } else {
                    scalar
                },
            );
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Fp32, A_ROW + o);
                if large {
                    p.loadi_bits(LReg::L3, 0x1f80_0000);
                    p.mul(LReg::L0, LReg::L3, LReg::L0);
                }
                p.recip(LReg::L1, LReg::L2, LReg::L3, LReg::L4, LReg::L6);
                divide(
                    p,
                    LReg::L0,
                    LReg::L1,
                    LReg::L2,
                    LReg::L5,
                    LReg::L3,
                    LReg::L4,
                    LReg::L7,
                );
                p.store(LReg::L5, Format::Fp32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::EXP | kind_sfpu::LOG => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Fp32, A_ROW + o);
                if kind == kind_sfpu::EXP {
                    exp_program(p, LReg::L0, LReg::L7);
                } else {
                    log_program(p, LReg::L0, LReg::L7);
                }
                p.store(LReg::L7, Format::Fp32, OUT_ROW + o);
            });
            Operands::Unary
        }
        // `0`/`1` either way: `x ^ 1`, on raw bits.
        kind_sfpu::BOOL_NOT => {
            p.loadi_bits(LReg::L3, 1);
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L2, Format::Int32, A_ROW + o);
                p.xor(LReg::L3, LReg::L2);
                p.store(LReg::L2, Format::Int32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::FILL => {
            p.loadi_bits(LReg::L2, scalar.to_bits());
            p.for_each_row_group(64, |p, o| p.store(LReg::L2, Format::Int32, OUT_ROW + o));
            Operands::Unary
        }
        kind_sfpu::SQRT | kind_sfpu::RSQRT => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Fp32, A_ROW + o);
                sqrt_program(p, LReg::L0, LReg::L7, kind == kind_sfpu::RSQRT);
                p.store(LReg::L7, Format::Fp32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::LOG1P => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Int32, A_ROW + o);
                log1p_program(p, LReg::L0, LReg::L7, super::kernel::SPILL_ROW + o);
                p.store(LReg::L7, Format::Int32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::POW | kind_sfpu::POW_S | kind_sfpu::POW_I => {
            let y = match kind {
                kind_sfpu::POW => PowY::Row(B_ROW),
                kind_sfpu::POW_I => PowY::IntRow(B_ROW),
                _ => PowY::Scalar(scalar),
            };
            p.for_each_row_group(64, |p, o| {
                pow_program(p, A_ROW + o, y.at(o));
                p.store(LReg::L7, Format::Int32, OUT_ROW + o);
            });
            if kind == kind_sfpu::POW_S {
                Operands::Unary
            } else {
                Operands::Binary
            }
        }
        kind_sfpu::EXPM1 => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Fp32, A_ROW + o);
                expm1_program(p, LReg::L0, LReg::L7);
                p.store(LReg::L7, Format::Fp32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::SIGMOID => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Fp32, A_ROW + o);
                sigmoid_program(p, super::kernel::SPILL_ROW + o);
                p.store(LReg::L7, Format::Fp32, OUT_ROW + o);
            });
            Operands::Unary
        }
        // `SIGMOID`'s program, then `MUL`'s `x * s` (`SFPMAD(x, s, -0)`, the
        // operands in `MUL`'s order), and for `SILU_MUL` `MUL`'s `t * y`. The
        // sigmoid and the product stay in registers where the separate ops
        // store and reload them as FP32: neither is ever a denormal (every
        // `SFPMAD` result is flushed, and sigmoid's other results are 0.5 or a
        // NaN), so the store would change no bit.
        // `MUL`'s product, then `ADD`'s sum with `c` as its left operand, as the separate ops
        // compute `c + a * b`.
        kind_sfpu::MUL_ADD => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Fp32, A_ROW + o);
                p.load(LReg::L1, Format::Fp32, B_ROW + o);
                p.mul(LReg::L0, LReg::L1, LReg::L2);
                p.load(LReg::L0, Format::Fp32, super::kernel::C_ROW + o);
                p.add(LReg::L0, LReg::L2, LReg::L2);
                p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
            });
            Operands::Ternary
        }
        // `ADD`'s sum, then `ADD`'s sum with `c` as its left operand, as the separate ops compute
        // `c + (a + b)`.
        kind_sfpu::ADD_ADD => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Fp32, A_ROW + o);
                p.load(LReg::L1, Format::Fp32, B_ROW + o);
                p.add(LReg::L0, LReg::L1, LReg::L2);
                p.load(LReg::L0, Format::Fp32, super::kernel::C_ROW + o);
                p.add(LReg::L0, LReg::L2, LReg::L2);
                p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
            });
            Operands::Ternary
        }
        kind_sfpu::SILU | kind_sfpu::SILU_MUL => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Fp32, A_ROW + o);
                sigmoid_program(p, super::kernel::SPILL_ROW + o);
                p.load(LReg::L0, Format::Fp32, A_ROW + o);
                p.mul(LReg::L0, LReg::L7, LReg::L2);
                if kind == kind_sfpu::SILU_MUL {
                    p.load(LReg::L1, Format::Fp32, B_ROW + o);
                    p.mul(LReg::L2, LReg::L1, LReg::L2);
                }
                p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
            });
            if kind == kind_sfpu::SILU {
                Operands::Unary
            } else {
                Operands::Binary
            }
        }
        // Flex's `g * s * (1 - s)`, left to right: three roundings, as here.
        kind_sfpu::SIGMOID_BACKWARD => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Fp32, A_ROW + o);
                p.load(LReg::L1, Format::Fp32, B_ROW + o);
                p.sub(LReg::ONE, LReg::L0, LReg::L2);
                p.mul(LReg::L1, LReg::L0, LReg::L3);
                p.mul(LReg::L3, LReg::L2, LReg::L2);
                p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
            });
            Operands::Binary
        }
        kind_sfpu::TANH => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Int32, A_ROW + o);
                tanh_program(p, super::kernel::SPILL_ROW + o);
                p.store(LReg::L7, Format::Int32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::ERF => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Int32, A_ROW + o);
                erf_program(p, super::kernel::SPILL_ROW + o);
                p.store(LReg::L7, Format::Int32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::GELU | kind_sfpu::GELU_BACKWARD => {
            let backward = kind == kind_sfpu::GELU_BACKWARD;
            p.for_each_row_group(64, |p, o| {
                let spill = super::kernel::SPILL_ROW + o;
                p.load(LReg::L0, Format::Int32, A_ROW + o);
                gelu_exp_program(p, spill);
                gelu_program(p, spill, backward.then_some(B_ROW + o));
                p.store(LReg::L7, Format::Int32, OUT_ROW + o);
            });
            if backward {
                Operands::Binary
            } else {
                Operands::Unary
            }
        }
        kind_sfpu::SINH | kind_sfpu::COSH => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Int32, A_ROW + o);
                sinh_cosh_program(p, super::kernel::SPILL_ROW + o, kind == kind_sfpu::COSH);
                p.store(LReg::L7, Format::Int32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::ASINH | kind_sfpu::ACOSH | kind_sfpu::ATANH => {
            p.for_each_row_group(64, |p, o| {
                let spill = super::kernel::SPILL_ROW + o;
                p.load(LReg::L0, Format::Int32, A_ROW + o);
                if kind == kind_sfpu::ATANH {
                    atanh_program(p, spill);
                } else {
                    asinh_acosh_program(p, spill, kind == kind_sfpu::ACOSH);
                }
                p.store(LReg::L7, Format::Int32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::ASIN | kind_sfpu::ACOS => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Int32, A_ROW + o);
                asin_acos_program(p, super::kernel::SPILL_ROW + o, kind == kind_sfpu::ACOS);
                p.store(LReg::L7, Format::Int32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::ATAN => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Int32, A_ROW + o);
                atan_program(p, super::kernel::SPILL_ROW + o);
                p.store(LReg::L7, Format::Int32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::ATAN2 => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Int32, A_ROW + o);
                p.load(LReg::L1, Format::Int32, B_ROW + o);
                atan2_program(p, super::kernel::SPILL_ROW + o);
                p.store(LReg::L7, Format::Int32, OUT_ROW + o);
            });
            Operands::Binary
        }
        kind_sfpu::TAN => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Int32, A_ROW + o);
                tan_program(p, super::kernel::SPILL_ROW + o);
                p.store(LReg::L7, Format::Int32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::SIN | kind_sfpu::COS => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Int32, A_ROW + o);
                sin_cos_program(p, super::kernel::SPILL_ROW + o, kind == kind_sfpu::COS);
                p.store(LReg::L7, Format::Int32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::LOG_SIGMOID => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Int32, A_ROW + o);
                log_sigmoid_program(p, super::kernel::SPILL_ROW + o);
                p.store(LReg::L7, Format::Int32, OUT_ROW + o);
            });
            Operands::Unary
        }
        // Flex's `g * sigmoid(-x)`: the sigmoid of the negated input (exact),
        // then one product.
        kind_sfpu::LOG_SIGMOID_BACKWARD => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L1, Format::Fp32, A_ROW + o);
                p.neg(LReg::L1, LReg::L0);
                sigmoid_program(p, super::kernel::SPILL_ROW + o);
                p.load(LReg::L1, Format::Fp32, B_ROW + o);
                p.mul(LReg::L1, LReg::L7, LReg::L2);
                p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
            });
            Operands::Binary
        }
        kind_sfpu::I32_TO_F32 | kind_sfpu::BOOL_TO_F32 => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L1, Format::Int32, A_ROW + o);
                i32_to_float(p, LReg::L1, LReg::L2, LReg::L3);
                p.store(LReg::L1, Format::Int32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::BOOL_TO_I32 => {
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Int32, A_ROW + o);
                p.store(LReg::L0, Format::Int32, OUT_ROW + o);
            });
            Operands::Unary
        }
        kind_sfpu::INDEX_TO_I32 => {
            p.loadi(LReg::L3, 8_388_608.0);
            p.loadi_bits(LReg::L4, 0x4b00_0000);
            p.for_each_row_group(64, |p, o| {
                p.load(LReg::L0, Format::Fp32, A_ROW + o);
                p.add(LReg::L0, LReg::L3, LReg::L2);
                p.isub_from(LReg::L2, LReg::L4);
                p.store(LReg::L4, Format::Int32, OUT_ROW + o);
                p.loadi_bits(LReg::L4, 0x4b00_0000);
            });
            Operands::Unary
        }
        kind::ADD_ROW => return code_for(kind::ADD, scalars, Broadcast::Row),
        _ => return None,
    };
    Some((operands, p.finish_code()))
}
