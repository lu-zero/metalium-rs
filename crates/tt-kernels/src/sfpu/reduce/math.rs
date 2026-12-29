//! The math thread's programs: an input tile into the accumulator, and the finishing fold.

use tt_isa::isa::Instruction;

use super::super::kernel::{A_ROW, OUT_ROW};
use super::super::{Cond, Format, LReg, LoopPolicy, Program};
use super::{Axis, ReduceOp};

/// `into = op(other, into)`, lanewise.
pub(crate) fn combine(p: &mut Program, op: ReduceOp, other: LReg, into: LReg) {
    match op {
        ReduceOp::Sum => p.add(other, into, into),
        ReduceOp::Max => p.if_(Cond::Less(into, other), |p| p.mov(other, into)),
        ReduceOp::Prod => p.mul(other, into, into),
        ReduceOp::All => p.and(other, into, into),
        ReduceOp::Any | ReduceOp::BitOr => p.or(other, into, into),
        ReduceOp::SumI32 => p.iadd(other, into),
        ReduceOp::ProdI32 => {
            // Preserve L0..L3: finishing a row fold still needs the other
            // three transposed row registers. Reconstruct a full low-32-bit
            // product from 16-bit limbs and the low/upper MUL24 modes.
            p.loadi_bits(LReg::L6, 0xffff);
            p.and(other, LReg::L6, LReg::L4);
            p.and(into, LReg::L6, LReg::L5);
            p.mov(into, LReg::L7);
            p.loadi_bits(LReg::L6, (-16i32) as u32);
            p.shr_by(LReg::L6, LReg::L7);
            p.mul24(LReg::L4, LReg::L7, false, LReg::L7);
            p.shl(LReg::L7, 16, LReg::L7);
            p.mul24(LReg::L4, LReg::L5, false, into);
            p.mul24(LReg::L4, LReg::L5, true, LReg::L6);
            p.shl(LReg::L6, 23, LReg::L6);
            p.or(LReg::L6, into, into);
            p.iadd(LReg::L7, into);
            p.mov(other, LReg::L4);
            p.loadi_bits(LReg::L6, (-16i32) as u32);
            p.shr_by(LReg::L6, LReg::L4);
            p.mul24(LReg::L4, LReg::L5, false, LReg::L7);
            p.shl(LReg::L7, 16, LReg::L7);
            p.iadd(LReg::L7, into);
        }
        ReduceOp::MinI32 | ReduceOp::MaxI32 => {
            p.loadi_bits(LReg::L4, 0x7fffffff);
            p.mov(other, LReg::L5);
            p.mov(into, LReg::L7);
            p.if_(Cond::Lt0(LReg::L5), |p| p.xor(LReg::L4, LReg::L5));
            p.if_(Cond::Lt0(LReg::L7), |p| p.xor(LReg::L4, LReg::L7));
            let cond = if op == ReduceOp::MinI32 {
                Cond::Less(LReg::L5, LReg::L7)
            } else {
                Cond::Less(LReg::L7, LReg::L5)
            };
            p.if_(cond, |p| p.mov(other, into));
        }
    }
}

/// The accumulate program for one input tile: `first` copies it to the
/// accumulator, otherwise it is combined in. `valid`: the input is the last
/// along the reduced dimension and only its first `valid` columns (or rows,
/// for [`Axis::Rows`]) are data -- the rest are replaced by the identity.
/// A sum over rows is [`accumulate_in_order`] instead.
pub fn accumulate(op: ReduceOp, axis: Axis, first: bool, valid: Option<u32>) -> Vec<Instruction> {
    if (op, axis) == (ReduceOp::Sum, Axis::Rows) {
        return accumulate_in_order(first, valid.unwrap_or(32));
    }
    accumulate_with(op, axis, first, valid, false, 32)
}

/// [`accumulate`] of each datum's square (`x * x` as `MUL`'s program forms it, `SFPMAD(x, x,
/// -0)`) for a sum over columns: what accumulating `MUL(x, x)`'s output tile does, bit for bit,
/// since a product is never a denormal and so its FP32 store and reload change nothing. The sum
/// of squares of `sfpu::norm`, over the tile's first `rows` rows only ([`row_offsets`]).
pub fn accumulate_squares(first: bool, valid: Option<u32>, rows: u32) -> Vec<Instruction> {
    accumulate_with(ReduceOp::Sum, Axis::Cols, first, valid, true, rows)
}

/// [`accumulate`] for a sum over columns of whole tiles, over the tile's first `rows` rows only:
/// what [`accumulate_squares`] does to a tile without squaring it.
pub fn accumulate_rows(first: bool, rows: u32) -> Vec<Instruction> {
    accumulate_with(ReduceOp::Sum, Axis::Cols, first, None, false, rows)
}

/// The `Dst` offsets, from a tile's first row and as `for_each_row_group(64, ..)` hands them,
/// of the row groups that hold the tile's first `rows` (1..=32) tensor rows. Tensor rows 0..16
/// are faces 0 (offsets 0..16) and 1 (16..32), rows 16..32 faces 2 and 3; each face is four
/// groups of four rows, a group's even columns at `4g` and its odd at `4g | 2`. A load holds
/// four rows of eight columns, and a reduction over columns never moves a value between rows
/// (its fold rotates within a lane row), so the groups past `rows` -- padding -- need not run:
/// a decode row (`rows == 1`) is 4 of the 32.
pub fn row_offsets(rows: u32) -> Vec<u32> {
    assert!((1..=32).contains(&rows), "{rows} rows of a tile");
    (0..64)
        .step_by(2)
        .filter(|o| o / 32 * 16 + o % 16 / 4 * 4 < rows)
        .collect()
}

pub(super) fn accumulate_with(
    op: ReduceOp,
    axis: Axis,
    first: bool,
    valid: Option<u32>,
    square: bool,
    rows: u32,
) -> Vec<Instruction> {
    assert!(
        rows == 32 || axis == Axis::Cols,
        "rows limit a sum over columns"
    );
    let fmt = op.format();
    let masked = valid.is_some_and(|v| v < 32);
    let mut p = Program::with_policy(if masked || rows < 32 {
        LoopPolicy::Unrolled
    } else {
        LoopPolicy::Replay
    });
    let mask_setup = |p: &mut Program| {
        // `L6` = this lane's column within its half (`2 * (lane & 7)`), or
        // its row within its group (`lane >> 3`), from `LReg[15] = 2 * lane`.
        match axis {
            Axis::Cols => {
                p.loadi_bits(LReg::L7, 14);
                p.and(LReg::LANE_X2, LReg::L7, LReg::L6);
            }
            Axis::Rows => {
                p.loadi_bits(LReg::L7, (-4i32) as u32);
                p.mov(LReg::LANE_X2, LReg::L6);
                p.shr_by(LReg::L7, LReg::L6);
            }
        }
        p.loadi_bits(LReg::L4, op.identity());
    };
    if masked {
        mask_setup(&mut p);
    }
    let v = valid.unwrap_or(32) as i32;
    let body = |p: &mut Program, o: u32| {
        if masked && matches!(op, ReduceOp::ProdI32 | ReduceOp::MinI32 | ReduceOp::MaxI32) {
            mask_setup(p);
        }
        p.load(LReg::L0, fmt, A_ROW + o);
        if square {
            p.mul(LReg::L0, LReg::L0, LReg::L0);
        }
        if masked {
            let g = o / 4;
            // What the lane index in `L6` must stay below for the lane to
            // hold data in this row group and half.
            let t = match axis {
                Axis::Cols => v - (o & 2 != 0) as i32 - 16 * ((g / 4) % 2) as i32,
                Axis::Rows => v - 4 * (g % 4) as i32 - 16 * (g / 8) as i32,
            };
            if t <= 0 {
                p.mov(LReg::L4, LReg::L0);
            } else if t < 16 {
                p.loadi_bits(LReg::L5, t as u32);
                p.if_else(
                    Cond::Less(LReg::L6, LReg::L5),
                    |_| {},
                    |p| p.mov(LReg::L4, LReg::L0),
                );
            }
        }
        if first {
            p.store(LReg::L0, fmt, OUT_ROW + o);
        } else {
            p.load(LReg::L1, fmt, OUT_ROW + o);
            combine(p, op, LReg::L0, LReg::L1);
            p.store(LReg::L1, fmt, OUT_ROW + o);
        }
    };
    if rows == 32 {
        p.for_each_row_group(64, body);
    } else {
        for o in row_offsets(rows) {
            body(&mut p, o);
        }
    }
    p.finish()
}

/// The column sums of one input tile's first `valid` rows, added in order into
/// the running sums in row 0 of the accumulator tile -- from `+0.0` for the
/// `first` tile, which also zeroes the accumulator's other rows (as the
/// result's padding). Flex's `sum` over `dim = 0`, bit for bit.
pub fn accumulate_in_order(first: bool, valid: u32) -> Vec<Instruction> {
    in_order(first, valid, false)
}

/// The column sums of squares of one input tile's first `valid` rows, in order, into row 0 of
/// the accumulator tile: what [`accumulate_squares`] adds a lane at a time over a row's tiles,
/// for that row laid out one of its tiles' data rows per row (`tensor::pack_row`: row `kk` is
/// the row's tile `kk`). Column `c` then takes the same squares in the same order as lane `c`
/// of the row's sum -- the first as it is (not added to `+0.0`), each later one added as
/// `square + sum` -- and [`finish_rows`]`(.., 1)` folds row 0 as it folds the row's.
pub fn accumulate_squares_in_order(first: bool, valid: u32) -> Vec<Instruction> {
    in_order(first, valid, true)
}

std::thread_local! {
    static PRODUCTS_REVERSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Gate-only negative control of [`accumulate_products_in_order`]: each four-row group's rows
/// added last to first on this thread, a reordering the bits must catch (`step324_route`).
#[doc(hidden)]
pub fn probe_products_reversed(on: bool) {
    PRODUCTS_REVERSED.with(|r| r.set(on));
}

std::thread_local! {
    static PRODUCTS_LANE_ZERO: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Gate-only negative control of [`accumulate_products_of_column`]: lane 0 of the column's load
/// held whatever the column (the lane's selection lost), on this thread; every column but those at
/// lane 0 then broadcasts another column's bits, which `step324_route` must catch.
#[doc(hidden)]
pub fn probe_products_lane_zero(on: bool) {
    PRODUCTS_LANE_ZERO.with(|r| r.set(on));
}

/// Where [`accumulate_products_in_order`] keeps its running sums between inputs: one register's
/// four lane rows (the tile's four eight-column blocks) at rows 4..8 of the accumulator tile, which
/// the last input zeroes again (the output's padding).
const PRODUCTS_ACC: u32 = 4;

/// The column sums of one tile pair's products, in order: `w` at `A_ROW`, `x` a column at `B_ROW`
/// (its column 0; the other columns are not read), for the tile's first `valid` rows. Bit for bit what `MUL` with `x`
/// broadcast by column ([`crate::sfpu::ops::Broadcast::Col`]) stores, read back by
/// [`accumulate_in_order`]: column 0 copied across as `broadcast_col0` copies it (raw bits), each
/// product `w x` by the same `SFPMUL`, stored to `Dst` as FP32 and loaded back as FP32 (the store's
/// rounding of a subnormal is the composition's), then added to its column's running sum in the
/// same order, rows top to bottom.
///
/// A four-row group's blocks (each face column's even and odd columns) are multiplied, then
/// transposed together (`SFPTRANSP`), so one register's lane row `k` holds block `k`'s row `i`
/// in `L[i]`, and one add a row extends all of the tile's column sums at once: a quarter of
/// [`accumulate_in_order`]'s transposes and adds, whose sums use one lane row of four. The sums run
/// at [`PRODUCTS_ACC`] from the `first` input (which zeroes the accumulator tile) to the `last`,
/// which moves them to row 0 of their blocks, where [`finish`] and the packer read them, and zeroes
/// rows 4..8 again. `docs/guide/mixture-of-experts.md`.
pub fn accumulate_products_in_order(first: bool, last: bool, valid: u32) -> Vec<Instruction> {
    accumulate_products_of_column(first, last, valid, 0)
}

/// [`accumulate_products_in_order`] with `x`'s column `col` (0..32) broadcast instead of column 0:
/// a matrix's sums of products with each column of a `[rows, n]` `x` (a router's `t` hidden rows,
/// transposed), one column a job ([`crate::tensor::sum_products_columns`]). Column `col` is lane
/// `col % 16 / 2` of each lane row of face `col / 16`'s even (`col` even) or odd columns' loads;
/// seven rotations with that lane held carry its raw bits to the lane row's other seven, as
/// `broadcast_col0` carries lane 0's, and they are stored where column 0's broadcast is. Each
/// product reads only the broadcast bits, so a column's sums are bit for bit column 0's with
/// that column moved to 0. Column 0 is [`accumulate_products_in_order`]'s program, word for word.
pub fn accumulate_products_of_column(
    first: bool,
    last: bool,
    valid: u32,
    col: u32,
) -> Vec<Instruction> {
    assert!(col < 32, "column {col} of a tile");
    products_of(first, last, valid, ColumnOf::Fixed(col))
}

/// Which column of `x` a sum of products broadcasts.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ColumnOf {
    /// Column `0..32`, its lane an immediate.
    Fixed(u32),
    /// The column of face `face`'s even (`odd` false) or odd columns whose lane
    /// [`LANE_COUNTER`] holds, twice over: one program for every column of a run
    /// ([`roles_products_lanes`](super::roles_products_lanes)).
    Counted { face: u32, odd: bool },
}

/// The `Dst` row a run of columns keeps twice its current column's lane in, as an integer in
/// every lane ([`roles_products_lanes`](super::roles_products_lanes)): `SPILL_ROW`, which no unpacker writes and no packer
/// reads.
const LANE_COUNTER: u32 = super::kernel::SPILL_ROW;

/// [`accumulate_products_of_column`] for the column whose lane [`LANE_COUNTER`] holds, of face
/// `face`'s even or odd columns: the same products and adds in the same order as that column's
/// program, which differs only in where its lane comes from.
pub(super) fn accumulate_products_counted(
    first: bool,
    last: bool,
    valid: u32,
    face: u32,
    odd: bool,
) -> Vec<Instruction> {
    products_of(first, last, valid, ColumnOf::Counted { face, odd })
}

/// A run's lane counter set to twice `lane`, before its first column.
pub(super) fn lane_counter_set(lane: u32) -> Vec<Instruction> {
    assert!(lane < 8);
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.loadi_bits(LReg::L7, 2 * lane);
    p.store(LReg::L7, Format::Int32, LANE_COUNTER);
    p.finish()
}

/// A run's lane counter moved to its next column's lane, after a column. Unmoved with
/// [`probe_products_lane_zero`] on: every column then broadcasts its run's first.
pub(super) fn lane_counter_step() -> Vec<Instruction> {
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    if !PRODUCTS_LANE_ZERO.with(|r| r.get()) {
        p.load(LReg::L7, Format::Int32, LANE_COUNTER);
        p.iadd_imm(LReg::L7, 2, LReg::L7);
        p.store(LReg::L7, Format::Int32, LANE_COUNTER);
    }
    p.finish()
}

fn products_of(first: bool, last: bool, valid: u32, column: ColumnOf) -> Vec<Instruction> {
    use super::kernel::B_ROW;
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    let acc = |r: u32| OUT_ROW + r;
    // The tile's eight-column blocks, by their offset in a four-row group: register `k` of a
    // group's loads holds block `k`.
    let blocks = [0, 2, 16, 18];
    let regs = [LReg::L0, LReg::L1, LReg::L2, LReg::L3];
    // Column `col` of `x` across its rows' lanes: `broadcast_col0`'s loads and rotations, its
    // lane held, stored once a group at column 0's block (every block's rows meet the same `x`).
    {
        let bases: Vec<u32> = row_offsets(32)
            .into_iter()
            .filter(|o| o % 4 == 0 && o % 32 < 16)
            .collect();
        // The load holding the column, and its lane in each lane row.
        let (face, odd) = match column {
            ColumnOf::Fixed(col) => (col / 16, col % 2 == 1),
            ColumnOf::Counted { face, odd } => (face, odd),
        };
        let block = 16 * face + if odd { 2 } else { 0 };
        // `held` = `2 (lane & 7) - 2 lane` (or its negation): zero only in the held lane.
        let held = match column {
            ColumnOf::Fixed(col) => {
                let lane = match PRODUCTS_LANE_ZERO.with(|r| r.get()) {
                    true => 0,
                    false => (col % 16 / 2) as i32,
                };
                p.loadi_bits(LReg::L7, 14);
                p.and(LReg::LANE_X2, LReg::L7, LReg::L7);
                if lane > 0 {
                    p.iadd_imm(LReg::L7, -2 * lane, LReg::L7);
                }
                LReg::L7
            }
            ColumnOf::Counted { .. } => {
                p.loadi_bits(LReg::L6, 14);
                p.and(LReg::LANE_X2, LReg::L6, LReg::L6);
                p.load(LReg::L7, Format::Int32, LANE_COUNTER);
                // `L6` = `2 lane - 2 (lane & 7)`.
                p.isub_from(LReg::L7, LReg::L6);
                LReg::L6
            }
        };
        for batch in bases.chunks(regs.len()) {
            let regs = &regs[..batch.len()];
            for (&o, &r) in batch.iter().zip(regs) {
                p.load(r, Format::Int32, B_ROW + o + block);
            }
            p.if_(Cond::Ne0(held), |p| {
                for _ in 0..7 {
                    for &r in regs {
                        p.rotate_row(r, r);
                    }
                }
            });
            for (&o, &r) in batch.iter().zip(regs) {
                p.store(r, Format::Int32, B_ROW + o);
            }
        }
    }
    if first {
        p.for_each_row_group(64, |p, o| p.store(LReg::ZERO, Format::Fp32, acc(o)));
    }
    let reversed = PRODUCTS_REVERSED.with(|r| r.get());
    for g in 0..8u32 {
        let rows = valid.saturating_sub(4 * g).min(4);
        if rows == 0 {
            break;
        }
        // The group's rows: tile rows 4g.. in faces 0 and 1 (g < 4), else in faces 2 and 3.
        let r0 = if g < 4 { 4 * g } else { 32 + 4 * (g - 4) };
        // `MUL`'s body (`ops::binary_body`), a block at a time: `w` then `x`, FP32 loads, the
        // product stored; then `accumulate_in_order`'s load of it.
        p.load(LReg::L4, Format::Fp32, B_ROW + r0);
        for (&b, &r) in blocks.iter().zip(&regs) {
            p.load(r, Format::Fp32, A_ROW + r0 + b);
            p.mul(r, LReg::L4, r);
            p.store(r, Format::Fp32, A_ROW + r0 + b);
            p.load(r, Format::Fp32, A_ROW + r0 + b);
        }
        p.transpose4();
        p.load(LReg::L4, Format::Fp32, acc(PRODUCTS_ACC));
        for i in 0..rows {
            let i = if reversed { rows - 1 - i } else { i };
            p.add(LReg::L4, regs[i as usize], LReg::L4);
        }
        p.store(LReg::L4, Format::Fp32, acc(PRODUCTS_ACC));
    }
    if last {
        // Block `k`'s sums from lane row `k` to lane row 0 of `L[k]`, the other lane rows zero:
        // the layout `accumulate_in_order` leaves, which the output's padding rows show.
        p.load(LReg::L0, Format::Fp32, acc(PRODUCTS_ACC));
        for &r in &regs[1..] {
            p.mov(LReg::ZERO, r);
        }
        p.transpose4();
        for (&b, &r) in blocks.iter().zip(&regs) {
            p.store(r, Format::Fp32, acc(b));
        }
        p.store(LReg::ZERO, Format::Fp32, acc(PRODUCTS_ACC));
    }
    p.finish()
}

fn in_order(first: bool, valid: u32, square: bool) -> Vec<Instruction> {
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    let acc = |r: u32| OUT_ROW + r;
    if first {
        p.for_each_row_group(64, |p, o| p.store(LReg::ZERO, Format::Fp32, acc(o)));
    }
    // Columns 0..16 are faces 0 (rows 0..16) and 2 (16..32), columns 16..32
    // faces 1 and 3; each column half of a face is eight lanes, a load four
    // rows of them.
    for (top, bottom) in [(0, 32), (16, 48)] {
        for half in [0, 2] {
            if first {
                p.mov(LReg::ZERO, LReg::L4);
            } else {
                p.load(LReg::L4, Format::Fp32, acc(top + half));
            }
            // The first square is the sum, as `accumulate_squares` stores the first tile's.
            let mut fresh = first && square;
            for g in 0..8u32 {
                let rows = valid.saturating_sub(4 * g).min(4);
                if rows == 0 {
                    break;
                }
                let r = if g < 4 {
                    top + 4 * g
                } else {
                    bottom + 4 * (g - 4)
                };
                p.load(LReg::L0, Format::Fp32, A_ROW + r + half);
                if square {
                    p.mul(LReg::L0, LReg::L0, LReg::L0);
                }
                // Row `i` of the four into row 0 of `L[i]`; row 0 of `L4`
                // stays where it is.
                p.transpose4();
                for i in 0..rows {
                    let row = [LReg::L0, LReg::L1, LReg::L2, LReg::L3][i as usize];
                    if fresh {
                        p.mov(row, LReg::L4);
                        fresh = false;
                    } else if square {
                        // `combine`'s order: the new value, then the sum.
                        p.add(row, LReg::L4, LReg::L4);
                    } else {
                        p.add(LReg::L4, row, LReg::L4);
                    }
                }
            }
            // Row 0 the sums, rows 1..4 zero: `L5..L8` cleared and transposed
            // into them.
            for l in [LReg::L5, LReg::L6, LReg::L7] {
                p.mov(LReg::ZERO, l);
            }
            p.transpose4();
            p.store(LReg::L4, Format::Fp32, acc(top + half));
        }
    }
    p.finish()
}

/// The finishing program: the accumulator folded within the tile (see the
/// module documentation). Nothing for a sum over rows, already in row 0.
pub fn finish(op: ReduceOp, axis: Axis) -> Vec<Instruction> {
    finish_rows(op, axis, 32)
}

/// [`finish`] of a sum over columns folding only the row groups of the tile's first `rows`
/// rows ([`row_offsets`]); the others are left as they were, padding.
pub fn finish_rows(op: ReduceOp, axis: Axis, rows: u32) -> Vec<Instruction> {
    assert!(
        rows == 32 || axis == Axis::Cols,
        "rows limit a sum over columns"
    );
    let fmt = op.format();
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    if (op, axis) == (ReduceOp::Sum, Axis::Rows) {
        return p.finish();
    }
    let acc = |r: u32| OUT_ROW + r;
    match axis {
        Axis::Cols => {
            // Tensor rows 0..16 are in faces 0 (left) and 1 (right), 16..32 in
            // faces 2 and 3; a group of four rows in each.
            for lower in [0, 32] {
                for g in 0..4 {
                    if lower / 2 + 4 * g >= rows {
                        continue;
                    }
                    let (left, right) = (lower + 4 * g, lower + 16 + 4 * g);
                    let at = [left, left | 2, right, right | 2];
                    p.load(LReg::L0, fmt, acc(at[0]));
                    for &a in &at[1..] {
                        p.load(LReg::L1, fmt, acc(a));
                        combine(&mut p, op, LReg::L1, LReg::L0);
                    }
                    // Across the eight lanes of each lane row.
                    p.mov(LReg::L0, LReg::L2);
                    for _ in 0..7 {
                        p.rotate_row(LReg::L2, LReg::L2);
                        combine(&mut p, op, LReg::L2, LReg::L0);
                    }
                    for &a in &at {
                        p.store(LReg::L0, fmt, acc(a));
                    }
                }
            }
        }
        Axis::Rows => {
            for (top, bottom) in [(0, 32), (16, 48)] {
                for half in [0, 2] {
                    p.load(LReg::L0, fmt, acc(top + half));
                    for g in 0..8 {
                        let r = if g < 4 {
                            top + 4 * g
                        } else {
                            bottom + 4 * (g - 4)
                        };
                        if r != top {
                            p.load(LReg::L1, fmt, acc(r + half));
                            combine(&mut p, op, LReg::L1, LReg::L0);
                        }
                    }
                    // Lane row `i` of `L0` into lane row 0 of `L[i]`.
                    p.transpose4();
                    combine(&mut p, op, LReg::L1, LReg::L0);
                    combine(&mut p, op, LReg::L3, LReg::L2);
                    combine(&mut p, op, LReg::L2, LReg::L0);
                    p.store(LReg::L0, fmt, acc(top + half));
                }
            }
        }
    }
    p.finish()
}
