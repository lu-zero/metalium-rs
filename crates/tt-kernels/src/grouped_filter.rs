//! A dynamic causal filter of two taps over blocks of rows, its coefficients one a group of columns,
//! as one op ([`crate::session::Session::grouped_filter`]).
//!
//! `y[i, c] = z[i, c] + (f0[c] + k0[i, g]) x[i, c] + (f1[c] + k1[i, g]) x[i - 1, c]`, `g = c / 16`:
//! `x` the sum of one or two parts, `f` fixed coefficients a column, `k` projected ones a row and a
//! group, and a block's first row taking no row before it. Composed, that is a product to repeat each
//! `k` over its group, a selection of rows, and three element-wise ops, each through GDDR.
//!
//! A job takes a few tiles of one tile row, whose groups' coefficients lie in one tile a tap, through
//! two kernels, a third before them where `x` has two parts:
//!
//! 1. `x = a + b`, in place.
//! 2. `y = z + (f0 + k0) x`. The run's first tile is `k0`'s, kept in `Dst` ([`HELD`]); each tile's
//!    program lays its two groups' columns of it over their sixteen columns ([`spread`]).
//! 3. `y += (f1 + k1) x'`, `x'` being `x` a row down: a row of a tile's face is [`ROW_BYTES`] of L1,
//!    so the same slots, unpacked from that many bytes before. The first row of a face then holds
//!    what lies before the face: nothing of this tile, or the other face's last row. So a block's rows
//!    must start where a face's do ([`takes`]), and its first row's are put to zero.
//!
//! **Contract.** The performance contract (ADR 0008): deterministic, and not bit for bit the ops
//! composed, which add the stream last. [`reference`] predicts every bit. A BF16 result is rounded to
//! nearest with ties away from zero.

use std::collections::BTreeMap;
use std::sync::Arc;

use tt_isa::dm::{record, TILE_SLOT};
use tt_isa::isa::Instruction;

use crate::code::Code;
use crate::l1::{Placed, Requirements};
use crate::sfpu::kernel::{
    self as sk, Formats, Input, Operands, Out, A_ROW, B_ROW, C_ROW, OUT_ROW,
};
use crate::sfpu::{self, reduce, Cond, Format, LReg, Program};
use crate::tensor::{self, DramAlloc, DramTensor, Elem, Job, Result, Step, TensorError, Work};

/// The columns of a group: a face's.
pub const GROUP: usize = 16;
/// Tiles of a stream whose groups one tile of coefficients holds.
const TILES_A_COEFFICIENT_TILE: usize = GROUP;
/// A row of an F32 tile's face in L1.
const ROW_BYTES: u64 = 64;
/// The fewest tiles a job takes, which a looped program needs (`sfpu::kernel::roles_staged`), and the
/// most.
const JOB_TILES: [usize; 2] = [2, 8];

/// `Dst` rows no operand is unpacked to: a tile's coefficients laid over their groups' columns, and the
/// tile of them kept for the run.
const SPREAD: u32 = 320;
const HELD: u32 = 384;

/// What [`work`] computes.
pub struct Filter<'a> {
    /// `x`, or the two parts of it.
    pub parts: &'a [&'a DramTensor],
    /// `k`: a row a row of `x`, and the first column of each tap's groups, whole tiles.
    pub projected: &'a DramTensor,
    pub taps: [usize; 2],
    /// `f`, a tile row of equal rows each.
    pub fixed: [&'a DramTensor; 2],
    /// `z`.
    pub add: Option<&'a DramTensor>,
    /// Rows of a block.
    pub block: usize,
    /// F32, or BF16 rounded once.
    pub out: Elem,
    /// Where a BF16 result of a few rows is written again stacked (`tensor::stack_rows`).
    pub stack: Option<&'a DramTensor>,
}

/// Whether rows of `cols` columns in blocks of `block` can go this way: whole tiles of coefficients,
/// and blocks that start where a tile's face does.
pub fn takes(cols: usize, block: usize) -> bool {
    cols > 0
        && cols % (32 * TILES_A_COEFFICIENT_TILE) == 0
        && block > 1
        && block <= 16
        && block.is_power_of_two()
}

fn error(what: impl std::fmt::Display) -> TensorError {
    TensorError::Shape(format!("a grouped filter: {what}"))
}

/// `body` over the row groups of a tile that hold its first `rows` rows, after `head`.
fn program(rows: u32, head: impl Fn(&mut Program), body: impl Fn(&mut Program, u32)) -> Code {
    sfpu::with_rows(rows, || {
        let mut p = Program::new();
        head(&mut p);
        p.for_each_row_group(64, body);
        p.finish_code()
    })
}

/// `OUT = A + B`.
fn sum_code(rows: u32) -> Code {
    program(
        rows,
        |_| {},
        |p, o| {
            p.load(LReg::L0, Format::Fp32, A_ROW + o);
            p.load(LReg::L1, Format::Fp32, B_ROW + o);
            p.add(LReg::L0, LReg::L1, LReg::L2);
            p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
        },
    )
}

/// The first tile of a run, `B`'s, kept.
fn hold_code(rows: u32) -> Code {
    program(
        rows,
        |_| {},
        |p, o| {
            p.load(LReg::L0, Format::Fp32, B_ROW + o);
            p.store(LReg::L0, Format::Fp32, HELD + o);
        },
    )
}

/// Column `col` of the tile kept over the sixteen columns of `SPREAD`'s left faces or its right ones,
/// in the tile's first `rows` rows. Uses `L0..L4` and `L7`.
fn spread(p: &mut Program, rows: u32, col: u32, right: bool) {
    let from = HELD + col / 16 * 16 + col % 2 * 2;
    let to = SPREAD + if right { 16 } else { 0 };
    let lane = (col % 16 / 2) as i32;
    // Zero in the lane that holds the column alone.
    p.loadi_bits(LReg::L7, 14);
    p.and(LReg::LANE_X2, LReg::L7, LReg::L7);
    if lane > 0 {
        p.iadd_imm(LReg::L7, -2 * lane, LReg::L7);
    }
    let groups = reduce::row_offsets(rows).into_iter();
    let groups: Vec<u32> = groups.filter(|o| o % 4 == 0 && o % 32 < 16).collect();
    let regs = [LReg::L0, LReg::L1, LReg::L2, LReg::L3];
    for batch in groups.chunks(regs.len()) {
        let held = || batch.iter().zip(regs);
        for (&o, r) in held() {
            p.load(r, Format::Int32, from + o);
        }
        p.if_(Cond::Ne0(LReg::L7), |p| {
            for _ in 0..7 {
                for (_, r) in held() {
                    p.rotate_row(r, r);
                }
            }
        });
        for (&o, r) in held() {
            p.store(r, Format::Int32, to + o);
            p.store(r, Format::Int32, to + o + 2);
        }
    }
}

/// A kernel's pass over a tile: `OUT = (B + spread) A`, and `C` added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pass {
    /// The columns of the kept tile that are the tile's two groups' coefficients.
    first: u32,
    /// `A` is a row down, and each block of so many rows begins with none.
    block: Option<u32>,
    add: bool,
    /// Rounded to BF16.
    bf16: bool,
}

fn pass_code(rows: u32, pass: Pass) -> Code {
    let head = |p: &mut Program| {
        spread(p, rows, pass.first, false);
        spread(p, rows, pass.first + 1, true);
        if let Some(block) = pass.block {
            assert!(block.is_power_of_two() && (2..=16).contains(&block));
            // `2 lane` holds the lane's row within its group of four from bit 4 on.
            let within = block.min(4) - 1;
            p.loadi_bits(LReg::L7, within << 4);
            p.and(LReg::LANE_X2, LReg::L7, LReg::L7);
            p.loadi_bits(LReg::L5, 0);
            let starts = reduce::row_offsets(rows).into_iter();
            let starts = starts.filter(|o| (o % 16 / 4 * 4) % block == 0);
            p.if_(Cond::Eq0(LReg::L7), |p| {
                for o in starts {
                    p.store(LReg::L5, Format::Fp32, A_ROW + o);
                }
            });
        }
        if pass.bf16 {
            p.loadi_bits(LReg::L6, 0x8000);
            p.loadi_bits(LReg::L7, 0xffff_0000);
        }
    };
    program(rows, head, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, B_ROW + o);
        p.load(LReg::L2, Format::Fp32, SPREAD + o);
        p.add(LReg::L1, LReg::L2, LReg::L3);
        if pass.add {
            p.load(LReg::L1, Format::Fp32, C_ROW + o);
            p.mad(LReg::L3, LReg::L0, LReg::L1, LReg::L4);
        } else {
            p.mul(LReg::L3, LReg::L0, LReg::L4);
        }
        if pass.bf16 {
            p.iadd(LReg::L6, LReg::L4);
            p.and(LReg::L4, LReg::L7, LReg::L4);
        }
        p.store(LReg::L4, Format::Int32, OUT_ROW + o);
    })
}

/// Tap `tap`'s pass over the stream's column tile `col`.
fn pass(x: Shape, tap: usize, col: usize) -> Pass {
    Pass {
        first: (2 * (col % TILES_A_COEFFICIENT_TILE)) as u32,
        block: (tap == 1).then_some(x.block),
        add: tap == 1 || x.add,
        bf16: tap == 1 && x.bf16,
    }
}

/// What of a filter its programs depend on.
#[derive(Clone, Copy, Debug)]
struct Shape {
    block: u32,
    add: bool,
    bf16: bool,
}

/// A pass's role programs and their repeats, as a kernel step holds them.
type Made = (Arc<[Vec<Instruction>; 3]>, Arc<[Vec<crate::code::Loop>; 3]>);

/// The L1 of a job of `n` tiles, and its programs over tiles from `first` on of `rows` rows.
struct Plan {
    l1: Placed,
    n: usize,
}

impl Plan {
    fn new(n: usize) -> Result<Self> {
        let mut req = Requirements::new(1);
        // A slot before each run's tiles, for the one the run keeps, and before `x` a row besides.
        for name in [
            "filter rows",
            "filter fixed",
            "filter next fixed",
            "filter result",
        ] {
            let slots = n as u64 + 1 + u64::from(name == "filter rows");
            req.scratch(name, slots * TILE_SLOT, tt_isa::dram::ALIGN, 0..1);
        }
        req.scratch(
            "filter part",
            n as u64 * TILE_SLOT,
            tt_isa::dram::ALIGN,
            0..1,
        );
        req.semaphore("filter unpacked", 0, 0..1);
        req.semaphore("filter free", 1, 0..1);
        req.semaphore("filter computed", 0, 0..1);
        let req = Arc::new(req);
        let plan = req
            .plan(crate::l1::arena())
            .map_err(|e| error(e.to_string()))?;
        Ok(Self {
            l1: Placed::new(req, plan, 0),
            n,
        })
    }

    /// Slot `n` of `x`'s run, of the fixed coefficients' of `tap` and of the result's: the first the
    /// one before the tiles.
    fn rows(&self, n: usize) -> u64 {
        self.l1.addr("filter rows") + ROW_BYTES + n as u64 * TILE_SLOT
    }
    fn fixed(&self, tap: usize, n: usize) -> u64 {
        self.l1.addr(["filter fixed", "filter next fixed"][tap]) + n as u64 * TILE_SLOT
    }
    fn result(&self, n: usize) -> u64 {
        self.l1.addr("filter result") + n as u64 * TILE_SLOT
    }

    fn layout(
        &self,
        tiles: usize,
        a_at: u64,
        b_at: u64,
        c_at: Option<u64>,
        out_at: u64,
    ) -> sk::Layout {
        sk::Layout {
            tiles,
            a_at,
            b_at: Some(b_at),
            b_once: false,
            b_per: None,
            c_at,
            out_at,
            sems: sk::SfpuSemaphores {
                unpacked: self.l1.semaphore("filter unpacked"),
                computed: self.l1.semaphore("filter computed"),
                free: self.l1.semaphore("filter free"),
            },
            init: self.l1.semaphore_init(),
        }
    }

    /// `x = a + b`, in `a`'s place.
    fn sum(&self, input: Input, rows: u32) -> Option<Made> {
        let part = self.l1.addr("filter part");
        let layout = self.layout(self.n, self.rows(1), part, None, self.rows(1));
        let formats = Formats {
            input,
            out: Out::Fp32,
        };
        let math = [(sum_code(rows), self.n)];
        made(sk::roles_staged(&layout, Operands::Binary, &math, formats))
    }

    fn tap(&self, x: Shape, tap: usize, first: usize, rows: u32) -> Option<Made> {
        let passes: Vec<Pass> = (first..first + self.n)
            .map(|col| pass(x, tap, col))
            .collect();
        let add = passes[0].add;
        let operands = match add {
            true => Operands::Ternary,
            false => Operands::Binary,
        };
        let a_at = self.rows(0) - if tap == 1 { ROW_BYTES } else { 0 };
        let c_at = add.then(|| self.result(0));
        let layout = self.layout(1 + self.n, a_at, self.fixed(tap, 0), c_at, self.result(0));
        let formats = Formats {
            input: Input::Fp32,
            out: match passes[0].bf16 {
                true => Out::Bf16Unrounded,
                false => Out::Fp32,
            },
        };
        let math: Vec<(Code, usize)> = std::iter::once(hold_code(rows))
            .chain(passes.into_iter().map(|p| pass_code(rows, p)))
            .map(|code| (code, 1))
            .collect();
        made(sk::roles_staged(&layout, operands, &math, formats))
    }
}

fn made(roles: Option<crate::code::LoopedRoles>) -> Option<Made> {
    roles.map(|(roles, loops)| (Arc::new(roles), Arc::new(loops)))
}

/// The filter's jobs for `units` units: each a tile row's few tiles.
pub fn work(alloc: &mut DramAlloc, x: &Filter<'_>, units: usize) -> Result<Work> {
    let Some((&a, rest)) = x.parts.split_first() else {
        return Err(error("no rows"));
    };
    let (rows, cols) = (a.rows, a.cols);
    let shape = |t: &DramTensor| [t.rows, t.cols];
    let stream = |t: &DramTensor| shape(t) == [rows, cols];
    let sound = rows > 0
        && takes(cols, x.block)
        && rows % x.block == 0
        && rest.len() < 2
        && rest.iter().all(|t| stream(t))
        && x.add.is_none_or(stream)
        && x.fixed.iter().all(|f| shape(f) == [32, cols])
        && x.projected.rows == rows
        && x.taps
            .iter()
            .all(|t| t % 32 == 0 && t + cols / GROUP <= x.projected.cols);
    if !sound {
        return Err(error(format!(
            "[{rows}, {cols}] in blocks of {} by coefficients {:?} from {:?} and {:?}",
            x.block,
            shape(x.projected),
            x.taps,
            x.fixed.map(shape)
        )));
    }
    let input = match a.elem {
        Elem::BF16 if !rest.is_empty() => Input::Bf16,
        Elem::BFP8 if !rest.is_empty() => Input::Bfp8,
        Elem::F32 => Input::Fp32,
        other => return Err(error(format!("{} parts of {other:?}", x.parts.len()))),
    };
    for t in rest {
        t.expect("a filter's part", a.elem)?;
    }
    for t in x.fixed.into_iter().chain(x.add).chain([x.projected]) {
        t.expect("a filter's operand", Elem::F32)?;
    }
    let elem = match (x.out, tensor::bf16_result()) {
        (Elem::BF16, Out::Bf16 | Out::Bf16Unrounded) => Elem::BF16,
        (Elem::F32 | Elem::BF16, _) => Elem::F32,
        (other, _) => return Err(error(format!("a result of {other:?}"))),
    };
    let shape = Shape {
        block: x.block as u32,
        add: x.add.is_some(),
        bf16: elem == Elem::BF16,
    };
    let (rt, ct) = (rows.div_ceil(32), cols / 32);
    let mut n = (rt * ct)
        .div_ceil(units.max(1))
        .next_power_of_two()
        .clamp(JOB_TILES[0], JOB_TILES[1]);
    // A job's programs hold one for every tile: fewer tiles where they outgrow their slots.
    let (plan, programs) = loop {
        let plan = Plan::new(n)?;
        let mut programs: BTreeMap<(u32, usize), Vec<Made>> = BTreeMap::new();
        let mut fits = true;
        for row in 0..rt {
            let live = (rows - 32 * row).min(32) as u32;
            for first in (0..TILES_A_COEFFICIENT_TILE).step_by(n) {
                if programs.contains_key(&(live, first)) {
                    continue;
                }
                let all: Option<Vec<Made>> = [
                    (!rest.is_empty()).then(|| plan.sum(input, live)),
                    Some(plan.tap(shape, 0, first, live)),
                    Some(plan.tap(shape, 1, first, live)),
                ]
                .into_iter()
                .flatten()
                .collect();
                match all {
                    Some(all) => programs.insert((live, first), all),
                    None => {
                        fits = false;
                        None
                    }
                };
            }
        }
        if fits {
            break (plan, programs);
        }
        if n == JOB_TILES[0] {
            return Err(error("a tile's pass has no program"));
        }
        n /= 2;
    };

    let out = DramTensor::alloc_elem(alloc, rows, cols, elem)?;
    let run = |t: &DramTensor, op: u32, at: usize, n: usize, slot: u64| {
        let r = t.tensor_ref().encode();
        let ct = if op == record::READ_RUN {
            t.grid()[1] as u32
        } else {
            0
        };
        let head = [op, at as u32, n as u32, slot as u32, 0, ct, 0, 0];
        [head, r[0], r[1]]
    };
    let init = plan.l1.semaphore_init();
    let mut jobs: Vec<Job> = Vec::with_capacity(rt * ct / n);
    for row in 0..rt {
        let live = (rows - 32 * row).min(32) as u32;
        for col in (0..ct).step_by(n) {
            let at = row * ct + col;
            let mut reads: Vec<Vec<[u32; 8]>> = Vec::new();
            let mut first = crate::sandwich::part_reads(a, at, n, plan.rows(1));
            if let [b] = rest {
                let part = plan.l1.addr("filter part");
                first.extend(crate::sandwich::part_reads(b, at, n, part));
                reads.push(std::mem::take(&mut first));
            }
            for tap in 0..2 {
                let mut list = std::mem::take(&mut first);
                let tile = x.taps[tap] / 32 + col / TILES_A_COEFFICIENT_TILE;
                let tile = row * x.projected.grid()[1] + tile;
                list.extend(run(
                    x.projected,
                    record::READ_RUN,
                    tile,
                    1,
                    plan.fixed(tap, 0),
                ));
                list.extend(run(
                    x.fixed[tap],
                    record::READ_RUN,
                    col,
                    n,
                    plan.fixed(tap, 1),
                ));
                if let Some(z) = x.add.filter(|_| tap == 0) {
                    list.extend(run(z, record::READ_RUN, at, n, plan.result(1)));
                }
                reads.push(list);
            }
            let mut writes = run(&out, record::WRITE_RUN, at, n, plan.result(1)).to_vec();
            if let (Some(stack), Some(height)) = (x.stack, tensor::stack_height(rows)) {
                let from = plan.result(1) + tt_isa::dm::TILE_DATA;
                writes.extend(tensor::stack_writes(
                    stack,
                    height,
                    col..col + n,
                    from,
                    TILE_SLOT,
                ));
            }
            let kernels = &programs[&(live, col % TILES_A_COEFFICIENT_TILE)];
            let last = kernels.len() - 1;
            let mut job: Job = Vec::new();
            for (k, ((roles, loops), entries)) in kernels.iter().zip(reads).enumerate() {
                job.extend([
                    Step::List {
                        what: "filter gather",
                        entries,
                    },
                    Step::Kernel {
                        roles: roles.clone(),
                        init: init.clone(),
                        mop: Box::new([None; 3]),
                        loops: loops.clone(),
                        half: Some((k % 2) as u8),
                    },
                    Step::List {
                        what: "filter scatter",
                        entries: match k == last {
                            true => std::mem::take(&mut writes),
                            false => Vec::new(),
                        },
                    },
                ]);
            }
            jobs.push(job);
        }
    }
    let reads = x.parts.iter().copied().chain(x.fixed).chain([x.projected]);
    let writes = std::iter::once(&out).chain(x.stack);
    let desc = crate::graph::OpDesc::new("grouped filter", reads.chain(x.add), writes);
    Ok(Work { out, jobs, desc })
}

/// What the device computes, by the interpreter over the same programs.
pub mod reference {
    use super::*;
    use crate::sfpu::interp::Vector;
    use tt_isa::dm::face_index;

    /// Tile `(row, col)` of rows of `cols`, NaN past the last row.
    fn tile(v: &[f32], cols: usize, row: usize, col: usize) -> Vec<u32> {
        let mut t = vec![0x7fc0_dead_u32; 1024];
        for (r, line) in v.chunks(cols).skip(32 * row).take(32).enumerate() {
            for c in 0..32 {
                t[face_index(r, c)] = line[32 * col + c].to_bits();
            }
        }
        t
    }

    /// The filter of `parts` (`[rows, cols]` each) by the coefficients `projected` (rows of the width
    /// given), whose taps' groups start at `taps`, and `fixed` (a row each), `add` added; rounded to
    /// BF16 where `bf16`.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_filter(
        parts: &[&[f32]],
        cols: usize,
        (projected, width): (&[f32], usize),
        taps: [usize; 2],
        fixed: [&[f32]; 2],
        add: Option<&[f32]>,
        block: usize,
        bf16: bool,
    ) -> Vec<f32> {
        let rows = parts[0].len() / cols;
        let shape = Shape {
            block: block as u32,
            add: add.is_some(),
            bf16,
        };
        let fixed = fixed.map(|f| f.repeat(32));
        let mut out = vec![0f32; rows * cols];
        for at in 0..rows.div_ceil(32) * (cols / 32) {
            let (row, col) = (at / (cols / 32), at % (cols / 32));
            let live = (rows - 32 * row).min(32) as u32;
            let mut v = Vector::new();
            let run = |v: &mut Vector, code: Code| {
                v.run(&code.expand())
                    .unwrap_or_else(|e| panic!("a filter's pass: {e}"));
            };
            let mut x = tile(parts[0], cols, row, col);
            if let [_, b] = parts {
                v.put_tile(A_ROW as usize, &x);
                v.put_tile(B_ROW as usize, &tile(b, cols, row, col));
                run(&mut v, sum_code(live));
                x = v.tile(OUT_ROW as usize);
            }
            let mut acc = add.map(|z| tile(z, cols, row, col));
            for tap in 0..2 {
                let k = taps[tap] / 32 + col / TILES_A_COEFFICIENT_TILE;
                v.put_tile(B_ROW as usize, &tile(projected, width, row, k));
                run(&mut v, hold_code(live));
                if tap == 1 {
                    // A row down: a face's row of data on, the first what lies before the tile.
                    x = [&[0x7fc0_beef_u32; GROUP], &x[..1024 - GROUP]].concat();
                }
                v.put_tile(A_ROW as usize, &x);
                v.put_tile(B_ROW as usize, &tile(&fixed[tap], cols, 0, col));
                if let Some(acc) = &acc {
                    v.put_tile(C_ROW as usize, acc);
                }
                run(&mut v, pass_code(live, pass(shape, tap, col)));
                acc = Some(v.tile(OUT_ROW as usize));
            }
            let acc = acc.expect("two taps");
            for r in 0..live as usize {
                for c in 0..32 {
                    let to = (32 * row + r) * cols + 32 * col + c;
                    out[to] = f32::from_bits(acc[face_index(r, c)]);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every size of job has all its programs, for every kind of part and result.
    #[test]
    fn a_job_of_any_size_has_its_programs() {
        for n in [2, 4, 8] {
            let plan = Plan::new(n).unwrap();
            for (live, block) in [(2, 2), (8, 8), (16, 2), (32, 2), (32, 8), (32, 16)] {
                for input in [Input::Fp32, Input::Bf16, Input::Bfp8] {
                    assert!(plan.sum(input, live).is_some(), "{n} tiles of {live} rows");
                }
                for (add, bf16) in [(false, true), (true, false), (true, true)] {
                    let shape = Shape { block, add, bf16 };
                    for first in (0..TILES_A_COEFFICIENT_TILE).step_by(n) {
                        let of = |tap| plan.tap(shape, tap, first, live).is_some();
                        assert!(
                            of(0) && of(1),
                            "{n} tiles from {first} on, {live} rows by {block}"
                        );
                    }
                }
            }
        }
    }
}
