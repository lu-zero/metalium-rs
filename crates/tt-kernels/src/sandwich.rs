//! What lies between two products of a decoder with sandwich norms, or any stream of wide rows: the
//! parts of a row-parallel product summed, the sum normed, scaled and added to the stream, and the
//! new stream normed and scaled for the next product
//! ([`crate::session::Session::sum_norm_add`]).
//!
//! `s = a + b`, `y = x + (s / rms(s)) g`, and, for the next product, `n = (y / rms(y)) h`. Rows
//! wider than one job takes hold their statistic apart (`sfpu::norm::splits`); composed, that is
//! seven ops whose every intermediate crosses GDDR, some of them twice. Here each pass over a row
//! computes everything it can of the tiles it holds:
//!
//! 1. [`sum()`]: `s`, and the sums of its squares, a part of a row a job.
//! 2. [`inverse()`]: `1 / rms(s)`, a row's in every column of one tile.
//! 3. [`scaled_add()`]: `y`, and the sums of its squares.
//! 4. [`inverse()`] of those.
//! 5. `n`, by [`scaled()`].
//!
//! **A run** of a pass is one kernel over a part's tiles (`sfpu::kernel::roles_staged`): the
//! statistic, unpacked first, stays in `Dst` ([`HELD`]) for all of them, and so does the running
//! sum of squares ([`SQUARES`]), packed last. The scales are tiles, every row the same, so nothing
//! is broadcast.
//!
//! **Contract.** The performance contract (ADR 0008): deterministic, and not bit for bit the ops
//! composed. The norm multiplies by the statistic's reciprocal where the composition divides by it,
//! the parts of a row are this module's ([`part_tiles`], a function of the shape alone), and a BF16
//! result is rounded to nearest with ties away from zero. [`reference`] predicts every bit.

use std::sync::Arc;

use tt_isa::dm::{op, record, TILE_SLOT};
use tt_isa::isa::Instruction;

use crate::code::Code;
use crate::sfpu::kernel::{self as sk, Formats, Input, Operands, Out};
use crate::sfpu::norm;
use crate::tensor::{self, DramAlloc, DramTensor, Elem, Job, Result, Step, TensorError, Work};

mod boundary;
mod programs;
pub mod reference;
#[cfg(test)]
mod tests;

use boundary::deal;
pub(crate) use boundary::{linked, Linked, Stream};
pub use boundary::{linked_ops, probe_misroute};
use programs::{add_code, hold_code, inverse_code, scale_code, squares_code, sum_code};

/// `Dst` rows of a run's sum of squares and of the tile it keeps: no operand is unpacked there.
const SQUARES: u32 = 320;
const HELD: u32 = 384;

/// The units [`part_tiles`] shares a stream between: a whole card's. A constant, as the parts are
/// part of the result.
const UNITS: usize = 120;

/// The tiles of a row one job squares and sums, for `rows` rows of `cols` columns: of the parts one
/// op of [`UNITS`] units can take ([`linked`]), those that leave a unit least to do, a tile costing
/// some 2.5 us in its three passes and a part 0.4 in the hub's two sums of them. Where none can, the
/// parts that leave the busiest unit least to do in a pass, a run costing two tiles more than it
/// has, and a part half a tile in the sum over parts.
pub fn part_tiles(rows: usize, cols: usize) -> usize {
    let (rt, ct) = (rows.div_ceil(32), cols.div_ceil(32));
    let cost = |n: usize| {
        let parts = ct.div_ceil(n);
        if let Some(groups) = deal(rt, parts, UNITS) {
            return (0, 25 * n * rt.div_ceil(groups.len()) + 4 * parts);
        }
        let passes = 2 * (rt * parts).div_ceil(UNITS) * (n + 2) + rt.div_ceil(UNITS) * parts;
        (1, passes)
    };
    (1..=norm::PART_TILES)
        .filter(|n| ct.div_ceil(*n) <= norm::MAX_TILES)
        .min_by_key(|&n| (cost(n), std::cmp::Reverse(n)))
        .unwrap_or(norm::PART_TILES)
}

/// Whether rows of `cols` columns can go this way: whole tiles, in no more parts than one job sums.
pub fn takes(cols: usize) -> bool {
    cols > 0 && cols % 32 == 0 && (cols / 32).div_ceil(norm::PART_TILES) <= norm::MAX_TILES
}

fn error(what: impl std::fmt::Display) -> TensorError {
    TensorError::Shape(format!("a stream's sum and norm: {what}"))
}

/// How a sum's two parts, both of `elem`, are read ([`Formats`]).
fn parts_input(elem: Elem) -> Result<Input> {
    match elem {
        Elem::F32 => Ok(Input::Fp32),
        Elem::BF16 => Ok(Input::Bf16),
        Elem::BFP8 => Ok(Input::Bfp8),
        _ => Err(error(format!("parts of {elem:?}"))),
    }
}

/// The reads of a part's tiles `at..at + n` into slots from `to` on. A BFP tensor's slots are none
/// a record names (`TensorRef::slot`): its tiles are read an entry each.
pub(crate) fn part_reads(t: &DramTensor, at: usize, n: usize, to: u64) -> Entries {
    if t.elem != Elem::BFP8 {
        let r = t.tensor_ref().encode();
        let ct = t.grid()[1] as u32;
        let head = [
            record::READ_RUN,
            at as u32,
            n as u32,
            to as u32,
            0,
            ct,
            0,
            0,
        ];
        return vec![head, r[0], r[1]];
    }
    let read = |k: usize| {
        let tile = t.placement.slot(at + k);
        [
            op::READ,
            tile.channel().index() as u32,
            k as u32 % tt_isa::dram::PORTS as u32,
            tile.offset() as u32,
            (to + k as u64 * TILE_SLOT) as u32,
            tile.len() as u32,
            0,
            0,
        ]
    };
    (0..n).map(read).collect()
}

/// What a pass makes of a run's tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Pass {
    Sum,
    Add { squares: bool },
    Scale { bf16: bool },
}

impl Pass {
    /// Whether a run's first tile is the statistic, kept, and its last the sum of squares.
    fn ends(self) -> [bool; 2] {
        match self {
            Pass::Sum => [false, true],
            Pass::Add { squares } => [true, squares],
            Pass::Scale { .. } => [true, false],
        }
    }

    fn operands(self) -> Operands {
        match self {
            Pass::Add { .. } => Operands::Ternary,
            Pass::Sum | Pass::Scale { .. } => Operands::Binary,
        }
    }

    /// The programs of a run of `tiles` tiles of `rows` rows.
    fn math(self, tiles: usize, rows: u32) -> Vec<(Code, usize)> {
        match self {
            Pass::Sum => vec![
                (sum_code(rows, true), 1),
                (sum_code(rows, false), tiles - 1),
                (squares_code(rows), 1),
            ],
            Pass::Add { squares: true } => vec![
                (hold_code(rows), 1),
                (add_code(rows, Some(true)), 1),
                (add_code(rows, Some(false)), tiles - 1),
                (squares_code(rows), 1),
            ],
            Pass::Add { squares: false } => {
                vec![(hold_code(rows), 1), (add_code(rows, None), tiles)]
            }
            Pass::Scale { bf16 } => {
                vec![(hold_code(rows), 1), (scale_code(rows, bf16), tiles)]
            }
        }
    }
}

/// The parts of a stream's rows: `[tile row, first column tile, tiles]` each, a row's together.
fn runs(rows: usize, cols: usize) -> (Vec<[usize; 3]>, usize) {
    let (rt, ct, n) = (rows.div_ceil(32), cols / 32, part_tiles(rows, cols));
    let parts = ct.div_ceil(n);
    let runs = (0..rt * parts)
        .map(|j| [j / parts, j % parts * n, n.min(ct - j % parts * n)])
        .collect();
    (runs, parts)
}

/// Columns of the sums of squares of `rows` rows of `cols` columns.
pub fn squares_cols(rows: usize, cols: usize) -> usize {
    32 * (cols / 32).div_ceil(part_tiles(rows, cols))
}

/// A pass's role programs and their repeats, as a kernel step holds them.
type Made = (Arc<[Vec<Instruction>; 3]>, Arc<[Vec<crate::code::Loop>; 3]>);

/// A list's entries.
type Entries = Vec<[u32; 8]>;

/// `pass` over the stream's parts, a job each: `a`, `b` and `c` its operands (`b` a scale's one tile
/// row where it is a `scale`), `held` the statistic, `out` and `squares` its results.
struct Over<'a> {
    pass: Pass,
    what: &'static str,
    a: &'a DramTensor,
    b: &'a DramTensor,
    c: Option<&'a DramTensor>,
    held: Option<&'a DramTensor>,
    squares: Option<&'a DramTensor>,
    out: Elem,
    /// Where a BF16 result of a few rows is written again stacked, for the product that reads it
    /// (`tensor::stack_rows`).
    stack: Option<&'a DramTensor>,
}

fn over(alloc: &mut DramAlloc, x: &Over<'_>) -> Result<Work> {
    let (rows, cols) = (x.a.rows, x.a.cols);
    let scaled = x.pass != Pass::Sum;
    let shape = |t: &DramTensor| [t.rows, t.cols];
    let stream = |t: &DramTensor| shape(t) == [rows, cols];
    let sound = takes(cols)
        && rows > 0
        && match scaled {
            true => shape(x.b) == [32, cols],
            false => stream(x.b),
        }
        && x.c.is_none_or(stream)
        && x.held.is_none_or(|h| shape(h) == [rows, 32])
        && x.squares
            .is_none_or(|s| shape(s) == [rows, squares_cols(rows, cols)]);
    if !sound {
        let others = [Some(x.b), x.c, x.held, x.squares].map(|t| t.map(shape));
        return Err(error(format!(
            "{} of [{rows}, {cols}] with {others:?}",
            x.what
        )));
    }
    let input = parts_input(x.a.elem)?;
    for t in [Some(x.a), Some(x.b), x.c, x.held].into_iter().flatten() {
        t.expect(x.what, x.a.elem)?;
    }
    let formats = Formats {
        input,
        out: match (x.out, tensor::bf16_result()) {
            (Elem::F32, _) => Out::Fp32,
            // Already rounded by the program.
            (Elem::BF16, Out::Bf16 | Out::Bf16Unrounded) => Out::Bf16Unrounded,
            (Elem::BF16, as_fp32) => as_fp32,
            _ => return Err(error("a result neither F32 nor BF16")),
        },
    };
    let elem = match formats.out {
        Out::Bf16Unrounded => Elem::BF16,
        _ => Elem::F32,
    };
    let operands = x.pass.operands();
    let [head, tail] = x.pass.ends().map(usize::from);
    let (runs, parts) = runs(rows, cols);
    let rt = rows.div_ceil(32);
    // A program a length of run and rows held: four at most.
    let mut made: std::collections::BTreeMap<(usize, u32), (Made, sk::Layout)> = Default::default();
    let out = DramTensor::alloc_elem(alloc, rows, cols, elem)?;
    let result: Result<Vec<Job>> = (|| {
        let mut jobs: Vec<Job> = Vec::with_capacity(runs.len());
        for (j, &[row, first, tiles]) in runs.iter().enumerate() {
            let live = (rows - 32 * row).min(32) as u32;
            if let std::collections::btree_map::Entry::Vacant(e) = made.entry((tiles, live)) {
                let layout = sk::plan_layout(head + tiles + tail, operands)
                    .map_err(|e| error(e.to_string()))?;
                // A few rows' groups are written out, and can outgrow a program's slot: then the
                // whole tile's, which compute each row the same way.
                let (roles, loops) = [live, 32]
                    .into_iter()
                    .find_map(|r| {
                        sk::roles_staged(&layout, operands, &x.pass.math(tiles, r), formats)
                    })
                    .ok_or_else(|| error(format!("{} of {tiles} tiles has no program", x.what)))?;
                e.insert(((Arc::new(roles), Arc::new(loops)), layout));
            }
            let ((roles, loops), layout) = &made[&(tiles, live)];
            let run = |t: &DramTensor, op: u32, at: usize, n: usize, slot: u64| {
                let r = t.tensor_ref().encode();
                let ct = match op {
                    record::READ_RUN => t.grid()[1] as u32,
                    _ => 0,
                };
                [
                    [op, at as u32, n as u32, slot as u32, 0, ct, 0, 0],
                    r[0],
                    r[1],
                ]
            };
            let slot = |base: u64, n: usize| base + n as u64 * TILE_SLOT;
            let ct = cols / 32;
            let at = row * ct + first;
            let b_at = layout.b_at.expect("two operands at least");
            let mut reads = Vec::new();
            if let Some(h) = x.held {
                reads.extend(run(h, record::READ_RUN, row, 1, layout.a_at));
            }
            reads.extend(part_reads(x.a, at, tiles, slot(layout.a_at, head)));
            let b = if scaled { first } else { at };
            reads.extend(part_reads(x.b, b, tiles, slot(b_at, head)));
            if let (Some(c), Some(c_at)) = (x.c, layout.c_at) {
                reads.extend(run(c, record::READ_RUN, at, tiles, slot(c_at, head)));
            }
            let mut writes = Vec::new();
            writes.extend(run(
                &out,
                record::WRITE_RUN,
                at,
                tiles,
                slot(layout.out_at, head),
            ));
            if let (Some(stack), Some(height)) = (x.stack, tensor::stack_height(rows)) {
                let at = slot(layout.out_at, head) + tt_isa::dm::TILE_DATA;
                let tiles = first..first + tiles;
                writes.extend(tensor::stack_writes(stack, height, tiles, at, TILE_SLOT));
            }
            if let Some(s) = x.squares {
                let from = slot(layout.out_at, head + tiles);
                writes.extend(run(s, record::WRITE_RUN, j, 1, from));
            }
            debug_assert!(j < rt * parts);
            jobs.push(vec![
                Step::List {
                    what: "stream gather",
                    entries: reads,
                },
                Step::Kernel {
                    roles: roles.clone(),
                    init: layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops: loops.clone(),
                    half: None,
                },
                Step::List {
                    what: "stream scatter",
                    entries: writes,
                },
            ]);
        }
        Ok(jobs)
    })();
    let jobs = result?;
    let reads = [Some(x.a), Some(x.b), x.c, x.held].into_iter().flatten();
    let writes = [Some(&out), x.squares, x.stack].into_iter().flatten();
    let desc = crate::graph::OpDesc::new(x.what, reads, writes);
    Ok(Work { out, jobs, desc })
}

/// `a + b`, and `squares`, the sums of its squares a part of a row.
pub fn sum(alloc: &mut DramAlloc, [a, b]: [&DramTensor; 2], squares: &DramTensor) -> Result<Work> {
    over(
        alloc,
        &Over {
            pass: Pass::Sum,
            what: "stream sum",
            a,
            b,
            c: None,
            held: None,
            squares: Some(squares),
            out: Elem::F32,
            stack: None,
        },
    )
}

/// `x + (s inverse) scale`, and `squares` of it where given.
pub fn scaled_add(
    alloc: &mut DramAlloc,
    s: &DramTensor,
    inverse: &DramTensor,
    scale: &DramTensor,
    x: &DramTensor,
    squares: Option<&DramTensor>,
) -> Result<Work> {
    over(
        alloc,
        &Over {
            pass: Pass::Add {
                squares: squares.is_some(),
            },
            what: "stream norm add",
            a: s,
            b: scale,
            c: Some(x),
            held: Some(inverse),
            squares,
            out: Elem::F32,
            stack: None,
        },
    )
}

/// `(y inverse) scale` in `out`, and in `stack` where given.
pub fn scaled(
    alloc: &mut DramAlloc,
    y: &DramTensor,
    inverse: &DramTensor,
    scale: &DramTensor,
    out: Elem,
    stack: Option<&DramTensor>,
) -> Result<Work> {
    over(
        alloc,
        &Over {
            pass: Pass::Scale {
                bf16: out == Elem::BF16,
            },
            what: "stream norm",
            a: y,
            b: scale,
            c: None,
            held: Some(inverse),
            squares: None,
            out,
            stack,
        },
    )
}

/// `1 / sqrt(mean + eps)` of each row of `cols` columns, from the sums of its squares: `[rows, 32]`,
/// a row's in every column.
pub fn inverse(alloc: &mut DramAlloc, squares: &DramTensor, cols: usize, eps: f32) -> Result<Work> {
    squares.expect("a stream's sums of squares", Elem::F32)?;
    if !takes(cols) || squares.cols != squares_cols(squares.rows, cols) {
        return Err(error(format!(
            "sums [{}, {}] of the squares of {cols} columns",
            squares.rows, squares.cols
        )));
    }
    let [rt, parts] = squares.grid();
    let out = DramTensor::alloc_elem(alloc, squares.rows, 32, Elem::F32)?;
    let runs: Vec<[usize; 3]> = (0..rt).map(|row| [row, row * parts, parts]).collect();
    let jobs = tensor::statistic_jobs(squares, &out, &runs, |tiles, rows| {
        inverse_code(tiles, cols, eps, rows)
    })?;
    let desc = crate::graph::OpDesc::new("stream inverse rms", [squares], [&out]);
    Ok(Work { out, jobs, desc })
}
