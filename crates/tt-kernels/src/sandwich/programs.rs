//! The SFPU programs of the sums, the scaled adds and the norm's inverse.

use tt_isa::isa::Instruction;

use super::{HELD, SQUARES};
use crate::code::Code;
use crate::sfpu::kernel::{A_ROW, B_ROW, C_ROW, OUT_ROW};
use crate::sfpu::norm::{self, Statistic};
use crate::sfpu::reduce::row_offsets;
use crate::sfpu::{self, Format, LReg, LoopPolicy, Program};

/// `body` over the row groups of a tile that hold its first `rows` rows.
fn program(rows: u32, body: impl Fn(&mut Program, u32)) -> Code {
    sfpu::with_rows(rows, || {
        let mut p = Program::new();
        p.for_each_row_group(64, body);
        p.finish_code()
    })
}

/// `L` squared and added to the run's sum.
fn square(p: &mut Program, x: LReg, first: bool, o: u32) {
    if first {
        p.mul(x, x, LReg::L7);
    } else {
        p.load(LReg::L6, Format::Fp32, SQUARES + o);
        p.mad(x, x, LReg::L6, LReg::L7);
    }
    p.store(LReg::L7, Format::Fp32, SQUARES + o);
}

/// `OUT = A + B`, squared into the run's sum.
pub(super) fn sum_code(rows: u32, first: bool) -> Code {
    program(rows, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, B_ROW + o);
        p.add(LReg::L0, LReg::L1, LReg::L2);
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
        square(p, LReg::L2, first, o);
    })
}

/// The first tile of a run, kept.
pub(super) fn hold_code(rows: u32) -> Code {
    program(rows, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.store(LReg::L0, Format::Fp32, HELD + o);
    })
}

/// The run's sum of squares as its last result.
pub(super) fn squares_code(rows: u32) -> Code {
    program(rows, |p, o| {
        p.load(LReg::L0, Format::Fp32, SQUARES + o);
        p.store(LReg::L0, Format::Fp32, OUT_ROW + o);
    })
}

/// `OUT = A held B + C`, squared into the run's sum where it has one (`Some(first)`).
pub(super) fn add_code(rows: u32, squares: Option<bool>) -> Code {
    program(rows, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, HELD + o);
        p.load(LReg::L2, Format::Fp32, B_ROW + o);
        p.load(LReg::L3, Format::Fp32, C_ROW + o);
        p.mul(LReg::L0, LReg::L1, LReg::L4);
        p.mad(LReg::L4, LReg::L2, LReg::L3, LReg::L5);
        p.store(LReg::L5, Format::Fp32, OUT_ROW + o);
        if let Some(first) = squares {
            square(p, LReg::L5, first, o);
        }
    })
}

/// `OUT = A held B`, rounded to BF16 where `bf16`: half a unit of its last place added to the
/// magnitude, the rest cut.
pub(super) fn scale_code(rows: u32, bf16: bool) -> Code {
    let mut constants = Program::new();
    constants.loadi_bits(LReg::L6, 0x8000);
    constants.loadi_bits(LReg::L7, 0xffff_0000);
    let body = program(rows, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, HELD + o);
        p.load(LReg::L2, Format::Fp32, B_ROW + o);
        p.mul(LReg::L0, LReg::L1, LReg::L3);
        p.mul(LReg::L3, LReg::L2, LReg::L4);
        if bf16 {
            p.iadd(LReg::L6, LReg::L4);
            p.and(LReg::L4, LReg::L7, LReg::L4);
        }
        p.store(LReg::L4, Format::Int32, OUT_ROW + o);
    });
    match bf16 {
        true => constants.finish_code().then(body),
        false => body,
    }
}

/// A row's `1 / sqrt(mean + eps)` from its `parts` parts' sums of squares, in every column.
pub(super) fn inverse_code(
    parts: usize,
    cols: usize,
    eps: f32,
    rows: u32,
) -> (Vec<Vec<Instruction>>, Vec<Instruction>) {
    let (sums, fin) = norm::math_of_parts(parts, cols, Statistic::Rms { eps }, rows);
    (sums, with_reciprocal(fin, rows))
}

/// `fin`, a statistic's last program, then the statistic's reciprocal in its place.
fn with_reciprocal(mut fin: Vec<Instruction>, rows: u32) -> Vec<Instruction> {
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.loadi_bits(LReg::L6, f32::MAX.to_bits());
    // A group's four stores of a statistic hold the same lanes: one is read.
    for left in row_offsets(rows).into_iter().filter(|o| o & 18 == 0) {
        p.load(LReg::L0, Format::Fp32, OUT_ROW + left);
        p.recip(LReg::L0, LReg::L2, LReg::L3, LReg::L4, LReg::L6);
        for a in [left, left | 2, left | 16, left | 18] {
            p.store(LReg::L2, Format::Fp32, OUT_ROW + a);
        }
    }
    fin.extend(p.finish());
    fin
}

/// Tensor rows of half a tile, its two faces side by side, and their bytes.
pub(super) const HALF_ROWS: u32 = 16;
pub(super) const HALF_BYTES: u64 = 2048;

/// [`inverse_code`] of `rows` rows, [`HALF_ROWS`] at most, whose parts' sums lie two a tile, the
/// second part's in the tile's lower half: the same additions in the same order, so its bits.
pub(super) fn inverse_code_halves(
    parts: usize,
    cols: usize,
    eps: f32,
    rows: u32,
) -> (Vec<Vec<Instruction>>, Vec<Instruction>) {
    assert!(rows <= HALF_ROWS, "{rows} rows of half a tile");
    let add = |tile: usize| {
        let both = 2 * tile + 1 < parts;
        let code = program(rows, |p, o| {
            p.load(LReg::L1, Format::Fp32, A_ROW + o);
            if tile > 0 {
                p.load(LReg::L0, Format::Fp32, OUT_ROW + o);
                p.add(LReg::L1, LReg::L0, LReg::L1);
            }
            if both {
                p.load(LReg::L0, Format::Fp32, A_ROW + 32 + o);
                p.add(LReg::L0, LReg::L1, LReg::L1);
            }
            p.store(LReg::L1, Format::Fp32, OUT_ROW + o);
        });
        code.expand()
    };
    let sums = (0..parts.div_ceil(2)).map(add).collect();
    let (_, fin) = norm::math_of_parts(0, cols, Statistic::Rms { eps }, rows);
    (sums, with_reciprocal(fin, rows))
}
