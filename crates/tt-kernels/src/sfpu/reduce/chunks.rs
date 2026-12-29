//! A reduction too long for one run, in chunks that carry the accumulator.

use tt_isa::dm::TILE_SLOT;
use tt_isa::isa::Instruction;

use crate::l1::{PlanError, Requirements};

use super::super::kernel::{A_ROW, OUT_ROW};
use super::super::{Format, LReg, Program};
use super::math::{accumulate, accumulate_in_order, finish};
use super::{declare_semaphores, roles_at, roles_code_at, Axis, Layout, ReduceOp};

/// A sum over rows too long for one run, in chunks of [`ROW_CHUNK`] row
/// tiles: each chunk after the first starts from the last chunk's sums, read
/// back as an input of one valid row ahead of its own tiles. Exactly Flex's
/// order still -- from `+0.0`, rows in order -- because a running sum from
/// `+0.0` is never `-0.0`, so `+0.0` plus it is it.
pub const ROW_CHUNK: usize = 16;

/// Where a chunk of a long sum over rows lives: the last chunk's sums, one
/// tile per output at `prior_at`, then [`ROW_CHUNK`] input tiles per output at
/// `in_at`, and the outputs at `out_at`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkLayout {
    pub layout: Layout,
    pub prior_at: u64,
}

pub fn plan_chunk_layout(outputs: usize) -> Result<ChunkLayout, PlanError> {
    let req = std::sync::Arc::new(chunk_requirements(outputs));
    let plan = req.plan(crate::l1::arena())?;
    Ok(ChunkLayout::placed(
        outputs,
        &crate::l1::Placed::new(req, plan, 0),
    ))
}

/// What a chunk of `outputs` output tiles needs: their priors, a chunk's inputs, the outputs and
/// the four semaphores ([`ChunkLayout::placed`] reads them back).
pub fn chunk_requirements(outputs: usize) -> Requirements {
    let mut req = Requirements::new(1);
    let align = tt_isa::dram::ALIGN;
    req.scratch("sum prior", outputs as u64 * TILE_SLOT, align, 0..1);
    req.scratch(
        "reduce inputs",
        (outputs * ROW_CHUNK) as u64 * TILE_SLOT,
        align,
        0..1,
    );
    req.scratch("reduce outputs", outputs as u64 * TILE_SLOT, align, 0..1);
    declare_semaphores(&mut req);
    req
}

impl ChunkLayout {
    /// A chunk of `outputs` output tiles where its [`chunk_requirements`] were placed.
    pub fn placed(outputs: usize, l1: &crate::l1::Placed) -> ChunkLayout {
        ChunkLayout {
            layout: Layout::placed(outputs, ROW_CHUNK, l1),
            prior_at: l1.addr("sum prior"),
        }
    }
}

/// The role programs of one chunk of a long sum over rows: `tiles` input
/// tiles per output (at most [`ROW_CHUNK`]), the last with `last_valid` rows,
/// after the prior chunk's sums when `prior`.
pub fn chunk_roles(
    c: &ChunkLayout,
    prior: bool,
    tiles: usize,
    last_valid: u32,
) -> [Vec<Instruction>; 3] {
    assert!((1..=ROW_CHUNK).contains(&tiles));
    let mut inputs = Vec::new();
    if prior {
        inputs.push(accumulate_in_order(true, 1));
    }
    for n in 0..tiles {
        let valid = if n + 1 == tiles { last_valid } else { 32 };
        inputs.push(accumulate_in_order(!prior && n == 0, valid));
    }
    let fin = finish(ReduceOp::Sum, Axis::Rows);
    let l = &c.layout;
    roles_at(l, &inputs, &fin, |k, n| match (prior, n) {
        (true, 0) => c.prior_at + k as u64 * TILE_SLOT,
        (true, n) => l.in_at + (k * ROW_CHUNK + n - 1) as u64 * TILE_SLOT,
        (false, n) => l.in_at + (k * ROW_CHUNK + n) as u64 * TILE_SLOT,
    })
}

/// Continuation of a bounded reduction, preserving the unfolded accumulator.
#[allow(clippy::too_many_arguments)]
pub fn continuation_roles(
    c: &ChunkLayout,
    op: ReduceOp,
    axis: Axis,
    prior: bool,
    tiles: usize,
    valid: u32,
    last: bool,
) -> ([Vec<Instruction>; 3], [Vec<crate::code::Loop>; 3]) {
    let mut inputs = Vec::new();
    if prior {
        let mut p = Program::new();
        p.for_each_row_group(64, |p, o| {
            p.load(LReg::L0, Format::Int32, A_ROW + o);
            p.store(LReg::L0, Format::Int32, OUT_ROW + o);
        });
        inputs.push(p.finish());
    }
    for n in 0..tiles {
        inputs.push(accumulate(
            op,
            axis,
            !prior && n == 0,
            (n + 1 == tiles && valid < 32).then_some(valid),
        ));
    }
    let fin = if last { finish(op, axis) } else { Vec::new() };
    roles_code_at(&c.layout, &inputs, &fin, |k, n| match (prior, n) {
        (true, 0) => c.prior_at + k as u64 * TILE_SLOT,
        (true, n) => c.layout.in_at + (k * ROW_CHUNK + n - 1) as u64 * TILE_SLOT,
        (false, n) => c.layout.in_at + (k * ROW_CHUNK + n) as u64 * TILE_SLOT,
    })
}
