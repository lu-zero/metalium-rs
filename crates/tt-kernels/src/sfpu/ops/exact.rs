//! The kinds that give the host's bits exactly: comparisons, fills, clamps and the other raw-bit programs.

use tt_isa::isa::Instruction;

use super::super::kernel::{Operands, A_ROW, OUT_ROW};
use super::super::{Cond, Format, LReg, Program};
use super::{compare_of, kind_sfpu};

/// `L4 = 0x7fff_ffff` (the magnitude mask), `L5 = +inf`, `L6 = 1` (a `Bool`'s
/// true): what the IEEE comparisons use.
pub(super) fn compare_constants(p: &mut Program) {
    p.loadi_bits(LReg::L4, 0x7fff_ffff);
    p.loadi_bits(LReg::L5, 0x7f80_0000);
    p.loadi_bits(LReg::L6, 1);
}

/// `L2 = x (cmp) y` as a `Bool`, by IEEE, `x` in `L0` and `y` in `L1` as raw
/// bits (clobbered), with [`compare_constants`] loaded. `SFPGT`/`SFPLE` order
/// sign-magnitude (`-0 < +0`, NaNs ranked), so both are first made canonical
/// -- a zero of either sign `+0` -- and a lane where either is a NaN takes the
/// unordered answer (false; true for `NE`). `y_may_be_nan` is false where the
/// caller has settled `y` (a scalar, on the host). Bit and flag operations
/// only: no arithmetic, so a denormal compares as itself, as on the host.
pub(super) fn compare_body(p: &mut Program, kind: u32, y_may_be_nan: bool) {
    let cmp = compare_of(kind).expect("a comparison");
    let (x, y, out, ax, ay, one) = (LReg::L0, LReg::L1, LReg::L2, LReg::L3, LReg::L7, LReg::L6);
    let (mask, inf) = (LReg::L4, LReg::L5);
    p.and(x, mask, ax);
    p.if_(Cond::Eq0(ax), |p| p.mov(LReg::ZERO, x));
    p.and(y, mask, ay);
    p.if_(Cond::Eq0(ay), |p| p.mov(LReg::ZERO, y));
    let (unordered, holds) = if cmp == kind_sfpu::NE {
        (one, LReg::ZERO)
    } else {
        (LReg::ZERO, one)
    };
    p.mov(unordered, out);
    let ordered = move |p: &mut Program| match cmp {
        kind_sfpu::EQ | kind_sfpu::NE => p.if_(Cond::LessEq(x, y), |p| {
            p.if_(Cond::LessEq(y, x), |p| p.mov(holds, out))
        }),
        kind_sfpu::GT => p.if_(Cond::Less(y, x), |p| p.mov(holds, out)),
        kind_sfpu::GE => p.if_(Cond::LessEq(y, x), |p| p.mov(holds, out)),
        kind_sfpu::LT => p.if_(Cond::Less(x, y), |p| p.mov(holds, out)),
        _ => p.if_(Cond::LessEq(x, y), |p| p.mov(holds, out)),
    };
    p.if_(Cond::LessEq(ax, inf), |p| {
        if y_may_be_nan {
            p.if_(Cond::LessEq(ay, inf), ordered);
        } else {
            ordered(p);
        }
    });
}

/// `x > cap ? cap : x` in place on the lanes at `Dst` row `at` (one row group): Burn's
/// `clamp_max(cap)` as burn-fusion lowers it, `GT_S(cap)` then `MASK_FILL(mask, cap)`, each its
/// op's own instructions on raw bits (`Int32` loads and stores, as both ops move them), so a
/// NaN stays itself (it is not greater) where `CLAMP_MAX` gives `cap`. Uses every register;
/// `cap` must not be a NaN (a NaN `GT_S` is settled on the host, every lane false).
pub(crate) fn greater_fill_in_place(p: &mut Program, cap: f32, at: u32) {
    assert!(!cap.is_nan(), "a NaN bound compares false everywhere");
    compare_constants(p);
    p.loadi_bits(LReg::L1, canonical(cap.to_bits()));
    p.load(LReg::L0, Format::Int32, at);
    compare_body(p, kind_sfpu::GT_S, false);
    // `MASK_FILL`: `x` reloaded raw, the bound where the mask holds.
    p.load(LReg::L0, Format::Int32, at);
    p.loadi_bits(LReg::L3, cap.to_bits());
    p.mov(LReg::L0, LReg::L1);
    p.if_(Cond::Ne0(LReg::L2), |p| p.mov(LReg::L3, LReg::L1));
    p.store(LReg::L1, Format::Int32, at);
}

/// `bits` with a zero of either sign made `+0`: how a scalar meets the
/// canonical lanes of [`compare_body`].
fn canonical(bits: u32) -> u32 {
    if bits & 0x7fff_ffff == 0 {
        0
    } else {
        bits
    }
}

/// The program for an exact S2 op (10.2c) over a tile, or `None` for a kind
/// that is not one -- or a `CLAMP` whose bounds `f32::clamp` would refuse.
pub(super) fn exact_program(p: &mut Program, kind: u32, scalars: [f32; 2]) -> Option<Operands> {
    exact_program_at(p, kind, scalars, A_ROW, OUT_ROW)
}

/// The exact (raw-bit) program of an exact unary kind (a clamp, `NEG`, `ABS`, ...), in place on
/// the tile at `Dst` row `row`: what a reduction appends to its finish to apply the kind to its
/// result before the pack, bit for bit the kind run on the stored result (it moves raw bits, so
/// no store or load between them changes one). `None` for a kind with no exact unary program.
pub fn exact_in_place(kind: u32, scalars: [f32; 2], row: u32) -> Option<Vec<Instruction>> {
    let mut p = Program::new();
    match exact_program_at(&mut p, kind, scalars, row, row)? {
        Operands::Unary => Some(p.finish()),
        _ => None,
    }
}

fn exact_program_at(
    p: &mut Program,
    kind: u32,
    [s, s2]: [f32; 2],
    in_row: u32,
    out_row: u32,
) -> Option<Operands> {
    use kind_sfpu::*;
    let (x, out, ax) = (LReg::L0, LReg::L2, LReg::L3);
    let (mask, inf) = (LReg::L4, LReg::L5);
    let (load, store) = (
        move |p: &mut Program, o: u32| p.load(x, Format::Int32, in_row + o),
        move |p: &mut Program, o: u32| p.store(out, Format::Int32, out_row + o),
    );
    match kind {
        // Two's complement `|x|`: negate the negative lanes, wrapping, so
        // `i32::MIN` stays itself (`i32::wrapping_abs`).
        INT_ABS => {
            p.for_each_row_group(64, |p, o| {
                load(p, o);
                p.mov(x, out);
                p.if_(Cond::Lt0(x), |p| p.isub_from(LReg::ZERO, out));
                store(p, o);
            });
        }
        NEG | ABS => {
            p.loadi_bits(mask, 0x7fff_ffff);
            p.for_each_row_group(64, |p, o| {
                load(p, o);
                if kind == NEG {
                    p.neg(x, out);
                } else {
                    p.and(x, mask, out);
                }
                store(p, o);
            });
        }
        SIGN => {
            p.loadi_bits(mask, 0x7fff_ffff);
            p.loadi_bits(inf, 0x7f80_0000);
            p.loadi(LReg::L6, 1.0);
            p.loadi(LReg::L7, -1.0);
            p.for_each_row_group(64, |p, o| {
                load(p, o);
                // A NaN is itself.
                p.mov(x, out);
                p.and(x, mask, ax);
                p.if_(Cond::LessEq(ax, inf), |p| {
                    p.if_else(
                        Cond::Eq0(ax),
                        |p| p.mov(LReg::ZERO, out),
                        |p| {
                            p.if_else(
                                Cond::Lt0(x),
                                |p| p.mov(LReg::L7, out),
                                |p| p.mov(LReg::L6, out),
                            )
                        },
                    )
                });
                store(p, o);
            });
        }
        CLAMP_MIN | CLAMP_MAX => {
            // A NaN scalar: the other side, `x`, everywhere.
            if s.is_nan() {
                p.for_each_row_group(64, |p, o| {
                    load(p, o);
                    p.mov(x, out);
                    store(p, o);
                });
                return Some(Operands::Unary);
            }
            p.loadi_bits(mask, 0x7fff_ffff);
            p.loadi_bits(inf, 0x7f80_0000);
            p.loadi_bits(LReg::L1, s.to_bits());
            p.loadi_bits(LReg::L7, canonical(s.to_bits()));
            p.for_each_row_group(64, |p, o| {
                load(p, o);
                // The scalar, unless `x` is not NaN and beyond it.
                p.mov(LReg::L1, out);
                p.and(x, mask, ax);
                p.mov(x, LReg::L6);
                p.if_(Cond::Eq0(ax), |p| p.mov(LReg::ZERO, LReg::L6));
                p.if_(Cond::LessEq(ax, inf), |p| {
                    let beyond = if kind == CLAMP_MIN {
                        Cond::Less(LReg::L7, LReg::L6)
                    } else {
                        Cond::Less(LReg::L6, LReg::L7)
                    };
                    p.if_(beyond, |p| p.mov(x, out));
                });
                store(p, o);
            });
        }
        CLAMP => {
            if s.is_nan() || s2.is_nan() || s > s2 {
                return None;
            }
            use super::ConfigLReg;
            // `f32::clamp`: below the low bound it, above the high one it,
            // else `x` -- a NaN, and a zero equal to a bound, included.
            p.constant(ConfigLReg::L11, s2.to_bits());
            p.constant(ConfigLReg::L12, canonical(s2.to_bits()));
            p.loadi_bits(mask, 0x7fff_ffff);
            p.loadi_bits(inf, 0x7f80_0000);
            p.loadi_bits(LReg::L1, s.to_bits());
            p.loadi_bits(LReg::L7, canonical(s.to_bits()));
            p.for_each_row_group(64, |p, o| {
                load(p, o);
                p.mov(x, out);
                p.and(x, mask, ax);
                p.mov(x, LReg::L6);
                p.if_(Cond::Eq0(ax), |p| p.mov(LReg::ZERO, LReg::L6));
                p.if_(Cond::LessEq(ax, inf), |p| {
                    p.if_(Cond::Less(LReg::L6, LReg::L7), |p| p.mov(LReg::L1, out));
                    p.if_(Cond::Less(ConfigLReg::L12.lreg(), LReg::L6), |p| {
                        p.mov(ConfigLReg::L11.lreg(), out)
                    });
                });
                store(p, o);
            });
        }
        LEAKY_RELU => {
            // `x >= 0` holds for `-0` and for every non-negative non-NaN; the
            // rest -- negatives and NaNs -- take the product.
            p.loadi_bits(mask, 0x7fff_ffff);
            p.loadi_bits(inf, 0x7f80_0000);
            p.loadi_bits(LReg::L6, s.to_bits());
            p.for_each_row_group(64, |p, o| {
                load(p, o);
                p.mul(x, LReg::L6, out);
                p.and(x, mask, ax);
                p.if_(Cond::Gte0(x), |p| {
                    p.if_(Cond::LessEq(ax, inf), |p| p.mov(x, out))
                });
                p.if_(Cond::Eq0(ax), |p| p.mov(x, out));
                store(p, o);
            });
        }
        HARD_SIGMOID => {
            // Flex's `alpha * x + beta`: two roundings, as two instructions.
            p.loadi_bits(mask, 0x7fff_ffff);
            p.loadi_bits(inf, 0x7f80_0000);
            p.loadi_bits(LReg::L6, s.to_bits());
            p.loadi_bits(LReg::L7, s2.to_bits());
            p.loadi(LReg::L1, 1.0);
            p.for_each_row_group(64, |p, o| {
                p.load(x, Format::Fp32, in_row + o);
                p.mul(LReg::L6, x, out);
                p.add(out, LReg::L7, out);
                // `.clamp(0, 1)`: a NaN stays, `-0` stays.
                p.and(out, mask, ax);
                p.if_(Cond::LessEq(ax, inf), |p| {
                    p.if_(Cond::Lt0(out), |p| {
                        p.if_(Cond::Ne0(ax), |p| p.mov(LReg::ZERO, out))
                    });
                    p.if_(Cond::Less(LReg::L1, out), |p| p.mov(LReg::L1, out));
                });
                store(p, o);
            });
        }
        k if (EQ_S..=LE_S).contains(&k) => {
            // Against a scalar: its zero made `+0` and its NaN settled here,
            // where every lane gets the unordered answer.
            compare_constants(p);
            if s.is_nan() {
                let v = if compare_of(k) == Some(NE) {
                    LReg::L6
                } else {
                    LReg::ZERO
                };
                p.for_each_row_group(64, |p, o| {
                    p.mov(v, out);
                    store(p, o);
                });
                return Some(Operands::Unary);
            }
            p.loadi_bits(LReg::L1, canonical(s.to_bits()));
            p.for_each_row_group(64, |p, o| {
                load(p, o);
                compare_body(p, k, false);
                store(p, o);
            });
        }
        IS_NAN | IS_INF => {
            compare_constants(p);
            p.for_each_row_group(64, |p, o| {
                load(p, o);
                p.mov(LReg::ZERO, out);
                p.and(x, mask, ax);
                if kind == IS_NAN {
                    p.if_(Cond::Less(inf, ax), |p| p.mov(LReg::L6, out));
                } else {
                    p.if_(Cond::LessEq(inf, ax), |p| {
                        p.if_(Cond::LessEq(ax, inf), |p| p.mov(LReg::L6, out))
                    });
                }
                store(p, o);
            });
        }
        // A predicated move of raw words, whatever the element type: the
        // `Bool` and `I32` selects are this program under another signature.
        MASK_WHERE | INT_MASK_WHERE | BOOL_MASK_WHERE => {
            p.for_each_row_group(64, |p, o| {
                load(p, o);
                p.load(LReg::L1, Format::Int32, super::kernel::B_ROW + o);
                p.load(LReg::L3, Format::Int32, super::kernel::C_ROW + o);
                p.mov(x, out);
                p.if_(Cond::Ne0(LReg::L1), |p| p.mov(LReg::L3, out));
                store(p, o);
            });
            return Some(Operands::Ternary);
        }
        _ => return None,
    }
    Some(Operands::Unary)
}
