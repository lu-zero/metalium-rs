//! The programs of the binary kinds: a row group's body and constants, division, and the staged forms short enough to
//! replay.

use crate::kind;

use super::super::kernel::{A_ROW, B_ROW, OUT_ROW};
use super::super::{Cond, Format, LReg, Program};
use super::exact::{compare_body, compare_constants};
use super::exp_log::{exp_poly, exp_program, exp_range, exp_reduce, exp_registers, EXP_MAGIC};
use super::{compare_of, kind_sfpu, FIRST_NAN};

/// `q = a / b` into `q`, from `a`, `b` and `y = 1/b` (`Program::recip`): the
/// product, then one correction `q += (a - b*q) * y` in the lanes where the
/// product is finite and not zero. The product is within `e_y + 2^-24`
/// (`< 1.8e-7`) of `a/b`; the remainder `a - b*q` is computed with one
/// rounding (`SFPMAD`) and is that error times `a`; adding `remainder * y`
/// leaves `a/b * (1 + O(e_y^2))` before the last rounding -- so within half an
/// ulp plus `~1e-13` relative, at most one ulp from the correct rounding.
/// `r`, `t` are scratch; `inf` holds `+inf`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn divide(
    p: &mut Program,
    a: LReg,
    b: LReg,
    y: LReg,
    q: LReg,
    r: LReg,
    t: LReg,
    inf: LReg,
) {
    p.mul(a, y, q);
    p.abs(q, t);
    p.if_(Cond::Less(LReg::ZERO, t), |p| {
        p.if_(Cond::Less(t, inf), |p| {
            p.nmad(b, q, a, r);
            p.mad(r, y, q, q);
        })
    });
}

/// Where `|b| > 2^100`, `a` and `b` both times `2^-64` (exact; the quotient
/// unchanged): the reciprocal and the correction then stay in range. An `a`
/// that flushes doing so had a quotient under `2^-162`, which flushes anyway.
/// `t`, `c` scratch.
pub(crate) fn scale_large_divisor(p: &mut Program, a: LReg, b: LReg, t: LReg, c: LReg) {
    p.abs(b, t);
    p.loadi_bits(c, 0x7180_0000); // 2^100
    p.if_(Cond::Less(c, t), |p| {
        p.loadi_bits(c, 0x1f80_0000); // 2^-64
        p.mul(a, c, a);
        p.mul(b, c, b);
    });
}

/// `out = a (kind) b` for one row group, `a` in `L0`, `b` from `Dst` at `b_at`,
/// the result stored at `out_at`. `DIV` needs `f32::MAX` in `L6` and `+inf`
/// in `L7` ([`binary_constants`]).
pub(super) fn binary_body(p: &mut Program, kind: u32, a_at: u32, b_at: u32, out_at: u32) {
    // A `Bool` is `0`/`1` as an integer -- a denormal to FP32's load and
    // store, which would flush it -- so the logic ops move raw bits.
    // The exact ops of S2 move raw bits too: an FP32 store would flush a
    // denormal Flex keeps.
    let fmt = match kind {
        kind::ADD
        | kind_sfpu::ADD_RELU
        | kind_sfpu::SUB_EXP
        | kind::SUB
        | kind::MUL
        | kind_sfpu::DIV => Format::Fp32,
        _ => Format::Int32,
    };
    if kind == kind_sfpu::SCALE_MASK_FILL {
        // `MUL_SCALAR`'s load and product, then `MASK_FILL`'s select on the raw mask.
        p.load(LReg::L0, Format::Fp32, a_at);
        p.load(LReg::L1, Format::Int32, b_at);
        p.mul(LReg::L0, LReg::L4, LReg::L2);
        p.if_(Cond::Ne0(LReg::L1), |p| p.mov(LReg::L3, LReg::L2));
        p.store(LReg::L2, Format::Fp32, out_at);
        return;
    }
    p.load(LReg::L0, fmt, a_at);
    p.load(LReg::L1, fmt, b_at);
    if let Some((op, _)) = super::integer::operation(kind) {
        super::integer::body(p, op);
        p.store(LReg::L2, Format::Int32, out_at);
        return;
    }
    let out = match kind {
        kind_sfpu::BOOL_AND => {
            p.and(LReg::L0, LReg::L1, LReg::L2);
            LReg::L2
        }
        kind_sfpu::BOOL_OR => {
            p.or(LReg::L0, LReg::L1, LReg::L2);
            LReg::L2
        }
        kind_sfpu::BOOL_XOR => {
            p.mov(LReg::L0, LReg::L2);
            p.xor(LReg::L1, LReg::L2);
            LReg::L2
        }
        k if compare_of(k).is_some() => {
            compare_body(p, k, true);
            LReg::L2
        }
        // As `LEAKY_RELU`, the slope `b`'s lane.
        kind_sfpu::PRELU => {
            p.mul(LReg::L0, LReg::L1, LReg::L2);
            p.and(LReg::L0, LReg::L4, LReg::L3);
            p.if_(Cond::Gte0(LReg::L0), |p| {
                p.if_(Cond::LessEq(LReg::L3, LReg::L5), |p| {
                    p.mov(LReg::L0, LReg::L2)
                })
            });
            p.if_(Cond::Eq0(LReg::L3), |p| p.mov(LReg::L0, LReg::L2));
            LReg::L2
        }
        // `mask ? value : a`, the value in `L3` (`binary_constants`).
        kind_sfpu::MASK_FILL | kind_sfpu::INT_MASK_FILL | kind_sfpu::BOOL_MASK_FILL => {
            p.mov(LReg::L0, LReg::L2);
            p.if_(Cond::Ne0(LReg::L1), |p| p.mov(LReg::L3, LReg::L2));
            LReg::L2
        }
        kind::ADD => {
            p.add(LReg::L0, LReg::L1, LReg::L2);
            LReg::L2
        }
        kind_sfpu::ADD_RELU => {
            p.add(LReg::L0, LReg::L1, LReg::L2);
            p.mov(LReg::ZERO, LReg::L3);
            p.if_(Cond::Less(LReg::ZERO, LReg::L2), |p| {
                p.if_(Cond::Less(LReg::L2, LReg::L5), |p| {
                    p.mov(LReg::L2, LReg::L3)
                })
            });
            LReg::L3
        }
        kind::SUB => {
            p.sub(LReg::L0, LReg::L1, LReg::L2);
            LReg::L2
        }
        // `SUB`'s difference, then `EXP`'s program on it where `EXP` would load it.
        kind_sfpu::SUB_EXP => {
            p.sub(LReg::L0, LReg::L1, LReg::L2);
            exp_program(p, LReg::L2, LReg::L7);
            LReg::L7
        }
        kind::MUL => {
            p.mul(LReg::L0, LReg::L1, LReg::L2);
            LReg::L2
        }
        kind_sfpu::DIV => {
            scale_large_divisor(p, LReg::L0, LReg::L1, LReg::L3, LReg::L4);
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
            LReg::L5
        }
        _ => unreachable!("kind {kind:#x} is not a broadcastable binary op"),
    };
    p.store(out, fmt, out_at);
}

/// `kind`'s constants and then its body for one row group, `a` at `a_at` and `b` at `b_at` in
/// `Dst`, the result stored at `out_at`: one link of a chain of kinds in one program
/// (`super::softmax`), each link the instructions the kind's own program runs on that row group.
pub(crate) fn chain_link(
    p: &mut Program,
    kind: u32,
    scalars: [f32; 2],
    a_at: u32,
    b_at: u32,
    out_at: u32,
) {
    binary_constants(p, kind, scalars);
    binary_body(p, kind, a_at, b_at, out_at);
}

/// The `Dst` rows a [`staged`] program hands its registers on through, a row group's at each
/// offset: free in a binary kernel, whose operands are at `A_ROW` and `B_ROW` and its result at
/// `OUT_ROW` (`super::kernel`).
const STAGE_ROWS: [u32; 3] = [
    super::kernel::C_ROW,
    super::kernel::SPILL_ROW,
    super::kernel::SPILL_ROW + 64,
];

/// `kind`'s whole-tile program as row loops short enough to replay, where its body is not
/// (`SUB_EXP`'s is 57 words, `DIV`'s 62, past the 32-entry replay buffer, so the role runner
/// pushed every word of every row group: ~2,000 words and ~10 us a tile on silicon). Each stage
/// is a row loop over the whole tile running a part of [`binary_body`]'s instructions, in their
/// order, on the registers it uses; what a later stage reads it stores raw (`Format::Int32`) at
/// [`STAGE_ROWS`] and loads raw, so every register holds the bits it held in one loop and the
/// result is [`binary_body`]'s bit for bit (`staged_programs_are_the_body_bit_for_bit`). A
/// constant a stage needs that an earlier one loaded is loaded again, the same value. `None` for
/// a kind with no staged form, and under a row limit ([`super::with_rows`]), where every row loop is
/// unrolled anyway and stages would only add their loads and stores.
/// Whether `kind`'s whole-tile program is [`staged`] into replayed row loops.
pub fn is_staged(kind: u32) -> bool {
    staged(kind).is_some()
}

pub(super) fn staged(kind: u32) -> Option<crate::code::Code> {
    staged_at(kind, [A_ROW, B_ROW, OUT_ROW], STAGE_ROWS)
}

/// [`staged`] with its operands at `a_at` and `b_at`, its result stored at `out_at`, and its
/// registers handed on through `stages` (each a row group's 64 rows, clear of the other three):
/// a link of a streamed chain (`super::softmax`), where the default rows hold its statistics.
pub(crate) fn staged_at(
    kind: u32,
    [a_at, b_at, out_at]: [u32; 3],
    stages: [u32; 3],
) -> Option<crate::code::Code> {
    if super::row_limit() < 32 || super::col0() {
        return None;
    }
    let (rx, ry, rz) = (stages[0], stages[1], stages[2]);
    let (i32_, f32_) = (Format::Int32, Format::Fp32);
    use LReg as R;
    let mut p = Program::new();
    match kind {
        // `SUB`, then `exp_program(L2 -> L7)`: `k, magic, t, nf, r, c` are `L0, L1, L3, L4, L5, L6`.
        kind_sfpu::SUB_EXP => {
            let [k, magic, t, nf, r, c] = exp_registers(R::L2, R::L7);
            p.for_each_row_group(64, |p, o| {
                p.load(R::L0, f32_, a_at + o);
                p.load(R::L1, f32_, b_at + o);
                p.sub(R::L0, R::L1, R::L2);
                exp_reduce(p, R::L2, [k, magic, t, nf, r]);
                p.store(R::L2, i32_, rx + o);
                p.store(t, i32_, ry + o);
                p.store(r, i32_, rz + o);
            });
            p.for_each_row_group(64, |p, o| {
                p.load(t, i32_, ry + o);
                p.load(r, i32_, rz + o);
                p.loadi_bits(magic, EXP_MAGIC);
                exp_poly(p, R::L7, [magic, t, r, c]);
                p.store(R::L7, i32_, rz + o);
            });
            p.for_each_row_group(64, |p, o| {
                p.load(R::L2, i32_, rx + o);
                p.load(R::L7, i32_, rz + o);
                exp_range(p, R::L2, R::L7, [k, t]);
                p.store(R::L7, f32_, out_at + o);
            });
        }
        // `scale_large_divisor`, `recip`'s steps, its specials, then `divide`, as
        // [`binary_body`]'s registers: `a, b, y, t, c, q` in `L0..L5`, `f32::MAX` in `L6` and
        // `+inf` in `L7` throughout ([`binary_constants`]).
        kind_sfpu::DIV => {
            binary_constants(&mut p, kind, [0.0; 2]);
            p.for_each_row_group(64, |p, o| {
                p.load(R::L0, f32_, a_at + o);
                p.load(R::L1, f32_, b_at + o);
                scale_large_divisor(p, R::L0, R::L1, R::L3, R::L4);
                p.store(R::L0, i32_, rx + o);
                p.store(R::L1, i32_, ry + o);
            });
            p.for_each_row_group(64, |p, o| {
                p.load(R::L1, i32_, ry + o);
                p.recip_steps(R::L1, R::L2, R::L3, R::L4, R::L6);
                p.store(R::L2, i32_, rz + o);
            });
            p.for_each_row_group(64, |p, o| {
                p.load(R::L1, i32_, ry + o);
                p.load(R::L2, i32_, rz + o);
                p.recip_specials(R::L1, R::L2, R::L3, R::L4, R::L6);
                p.store(R::L2, i32_, rz + o);
            });
            p.for_each_row_group(64, |p, o| {
                p.load(R::L0, i32_, rx + o);
                p.load(R::L1, i32_, ry + o);
                p.load(R::L2, i32_, rz + o);
                divide(p, R::L0, R::L1, R::L2, R::L5, R::L3, R::L4, R::L7);
                p.store(R::L5, f32_, out_at + o);
            });
        }
        _ => return None,
    }
    Some(p.finish_code())
}

/// The constants [`binary_body`] needs for `kind`, loaded once.
pub(crate) fn binary_constants(p: &mut Program, kind: u32, scalars: [f32; 2]) {
    if kind == kind_sfpu::ADD_RELU {
        p.loadi_bits(LReg::L5, FIRST_NAN);
    }
    if kind == kind_sfpu::DIV {
        p.loadi_bits(LReg::L6, f32::MAX.to_bits());
        p.loadi_bits(LReg::L7, 0x7f80_0000);
    }
    if compare_of(kind).is_some() || kind == kind_sfpu::PRELU {
        compare_constants(p);
    }
    if matches!(
        kind,
        kind_sfpu::MASK_FILL | kind_sfpu::INT_MASK_FILL | kind_sfpu::BOOL_MASK_FILL
    ) {
        p.loadi_bits(LReg::L3, scalars[0].to_bits());
    }
    // The scale as `MUL_SCALAR` loads its scalar.
    if kind == kind_sfpu::SCALE_MASK_FILL {
        p.loadi(LReg::L4, scalars[0]);
        p.loadi_bits(LReg::L3, scalars[1].to_bits());
    }
}
