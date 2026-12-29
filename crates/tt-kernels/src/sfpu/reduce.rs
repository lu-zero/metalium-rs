//! Reductions over one dimension on the SFPU (`isa-coverage.md` R1).
//!
//! A `[rows, cols]` tensor reduced over its columns (`Axis::Cols`, Burn's
//! `dim = 1`) gives `[rows, 1]`; over its rows (`Axis::Rows`, `dim = 0`),
//! `[1, cols]`. Each output tile is made from a line of input tiles -- a tile
//! row, or a tile column -- in three steps on the math thread:
//!
//! 1. **accumulate**: each input tile, unpacked to `Dst` rows 0..64, is
//!    combined lanewise into an accumulator tile at rows 128..192 (the first
//!    copied there). The last tile along the reduced dimension of a ragged
//!    tensor has its padding lanes replaced by the operation's identity first
//!    (`-inf` for a maximum, `0` for a sum), by the lane's column (or row)
//!    index from `LReg[15]` -- so padding never needs filling.
//! 2. **finish**: the accumulator folded within the tile. Over columns: each
//!    tile row's 32 values -- two faces, two column halves, eight lanes each --
//!    combined lanewise, then across the eight lanes by seven rotations
//!    (`SFPSHFT2`), and the row's result stored into every one of its
//!    columns: an output tile whose every column is the answer, ready to be
//!    broadcast. Over rows: each column's 32 values -- eight row groups --
//!    combined lanewise, then across the four lane rows by `SFPTRANSP`, the
//!    result in row 0.
//! 3. the packer writes the accumulator out.
//!
//! A maximum is exact whatever the order: the total order of `SFPGT`, in which
//! a positive NaN is above everything (so it propagates, and every NaN the
//! SFPU's arithmetic makes is one) and a negative NaN below everything. A sum
//! over columns is computed in the tree order above, not Flex's left to right:
//! its error is the standard `(n - 1) u sum |x|` bound, stated against Flex in
//! the gate.
//!
//! A **sum over rows** is Flex's exactly, so it is not a tree: each column
//! from `+0.0`, adding its rows one at a time, top to bottom, tile after tile
//! ([`accumulate_in_order`]). A load holds four rows of eight columns; one
//! `SFPTRANSP` puts each of the four rows into row 0 of its own register, and
//! they are added into the running sum in order. The sum lives in row 0 of
//! `L4`, which is on the transpose's diagonal and so survives it. Rows past
//! the data are not added at all -- adding `+0.0` would turn a `-0.0` sum
//! positive -- and there is no finishing fold.

mod chunks;
mod math;
mod products;
mod reference;

use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::dm::TILE_SLOT;
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Semaphore, Unit};

use crate::datapath::{
    clear_unpacker0_adcs, config_program, pack_tile_from_dst, state_id, thread_config,
    tile_unpack_config, unpack_tile_to_dst,
};
use crate::l1::{PlanError, Requirements};
use crate::runtime::SemaphoreInit;

use super::kernel::{A_ROW, OUT_ROW};
use super::{interp, kernel, Format};

use math::accumulate_with;
use products::middle_counts;

pub use chunks::{
    chunk_requirements, chunk_roles, continuation_roles, plan_chunk_layout, ChunkLayout, ROW_CHUNK,
};
pub(crate) use math::combine;
pub use math::{
    accumulate, accumulate_in_order, accumulate_products_in_order, accumulate_products_of_column,
    accumulate_rows, accumulate_squares, accumulate_squares_in_order, finish, finish_rows,
    probe_products_lane_zero, probe_products_reversed, row_offsets,
};
pub use products::{
    lane_runs, products_lanes_requirements, products_prior, products_requirements, roles_products,
    roles_products_lanes, LaneRun, ProductsLayout,
};
pub use reference::{reference, reference_split, split_depth};

/// What a reduction computes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Max,
    /// Direct multiplication, with one final fold after all input chunks.
    Prod,
    /// Conjunction of canonical Boolean words.
    All,
    /// Disjunction of canonical Boolean words.
    Any,
    /// OR the raw bits of F32 storage, with zero-bit padding. Used after
    /// masking to one selected datum per row, preserving zeros/NaN payloads.
    /// This is a bit fold, not a floating-point arithmetic reduction.
    BitOr,
    SumI32,
    ProdI32,
    MinI32,
    MaxI32,
}

impl ReduceOp {
    /// The identity a padding lane is replaced by.
    fn identity(self) -> u32 {
        match self {
            ReduceOp::Sum => 0,
            ReduceOp::Max => 0xff80_0000,
            ReduceOp::Prod => 0x3f80_0000,
            ReduceOp::All => 1,
            ReduceOp::Any | ReduceOp::BitOr => 0,
            ReduceOp::SumI32 => 0,
            ReduceOp::ProdI32 => 1,
            ReduceOp::MinI32 => i32::MAX as u32,
            ReduceOp::MaxI32 => i32::MIN as u32,
        }
    }

    /// Physical element type consumed and produced by this reduction.
    pub fn elem(self) -> crate::tensor::Elem {
        match self {
            Self::All | Self::Any => crate::tensor::Elem::Bool,
            Self::SumI32 | Self::ProdI32 | Self::MinI32 | Self::MaxI32 => crate::tensor::Elem::I32,
            _ => crate::tensor::Elem::F32,
        }
    }

    /// Whether any order of combining gives the same bits: a choice by a total order
    /// ([`ReduceOp::Max`]'s `SFPGT`), a bit fold or integer arithmetic modulo 2^32.
    pub fn any_order(self) -> bool {
        !matches!(self, Self::Sum | Self::Prod)
    }

    pub(crate) fn format(self) -> Format {
        match self {
            Self::Max
            | Self::All
            | Self::Any
            | Self::BitOr
            | Self::SumI32
            | Self::ProdI32
            | Self::MinI32
            | Self::MaxI32 => Format::Int32,
            _ => Format::Fp32,
        }
    }
}

/// Which dimension is reduced.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    /// Over rows (Burn's `dim = 0`): `[rows, cols] -> [1, cols]`.
    Rows,
    /// Over columns (`dim = 1`): `[rows, cols] -> [rows, 1]`.
    Cols,
}

/// The reduce kernel's semaphores, numbered as a matmul's and an element-wise
/// kernel's are on the ones they share (zero, one, zero), so all three
/// alternate with no setup run.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReduceSemaphores {
    /// T0 -> T1: an input tile is in `Dst`.
    pub unpacked: Semaphore,
    /// T1 -> T0: the math has read it; the next may be unpacked over it.
    pub consumed: Semaphore,
    /// T1 -> T2: an output tile is finished.
    pub computed: Semaphore,
    /// T2 -> T1: the packer has read the accumulator.
    pub packed: Semaphore,
}

/// Where a run of `outputs` output tiles, each from `per` input tiles, lives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub outputs: usize,
    pub per: usize,
    pub in_at: u64,
    pub out_at: u64,
    pub sems: ReduceSemaphores,
    pub init: Vec<SemaphoreInit>,
}

impl Layout {
    /// This layout with its slots `by` bytes on, its semaphores where they
    /// were: the second half of a double-buffered pair.
    pub fn shifted(&self, by: u64) -> Layout {
        Layout {
            in_at: self.in_at + by,
            out_at: self.out_at + by,
            ..self.clone()
        }
    }
}

pub fn plan_layout(outputs: usize, per: usize) -> Result<Layout, PlanError> {
    plan_layout_in(outputs, per, crate::l1::arena())
}

/// [`plan_layout`] in `arena`: half the data arena, for a run double-buffered
/// with the next (`crate::matmul::half_arena`, then [`Layout::shifted`]).
pub fn plan_layout_in(
    outputs: usize,
    per: usize,
    arena: tt_isa::l1::Region,
) -> Result<Layout, PlanError> {
    let req = std::sync::Arc::new(requirements(outputs, per));
    let plan = req.plan(arena)?;
    Ok(Layout::placed(
        outputs,
        per,
        &crate::l1::Placed::new(req, plan, 0),
    ))
}

/// What a run of `outputs` output tiles, each from `per` input tiles, needs: the inputs' and the
/// outputs' slots, and the four semaphores ([`Layout::placed`] reads them back).
pub fn requirements(outputs: usize, per: usize) -> Requirements {
    let mut req = Requirements::new(1);
    let align = tt_isa::dram::ALIGN;
    req.scratch(
        "reduce inputs",
        (outputs * per) as u64 * TILE_SLOT,
        align,
        0..1,
    );
    req.scratch("reduce outputs", outputs as u64 * TILE_SLOT, align, 0..1);
    declare_semaphores(&mut req);
    req
}

fn declare_semaphores(req: &mut Requirements) {
    req.semaphore("reduce unpacked", 0, 0..1);
    req.semaphore("reduce consumed", 1, 0..1);
    req.semaphore("reduce computed", 0, 0..1);
    req.semaphore("reduce packed", 1, 0..1);
}

impl Layout {
    /// A run of `outputs` output tiles, each from `per` input tiles, where its [`requirements`]
    /// (or a chunk's, [`chunk_requirements`]) were placed.
    pub fn placed(outputs: usize, per: usize, l1: &crate::l1::Placed) -> Layout {
        Layout {
            outputs,
            per,
            in_at: l1.addr("reduce inputs"),
            out_at: l1.addr("reduce outputs"),
            sems: ReduceSemaphores {
                unpacked: l1.semaphore("reduce unpacked"),
                consumed: l1.semaphore("reduce consumed"),
                computed: l1.semaphore("reduce computed"),
                packed: l1.semaphore("reduce packed"),
            },
            init: l1.semaphore_init(),
        }
    }
}

/// The math programs of one output tile: per input, in order, then the
/// finishing one.
pub fn math_programs(
    op: ReduceOp,
    axis: Axis,
    per: usize,
    last_valid: u32,
) -> (Vec<Vec<Instruction>>, Vec<Instruction>) {
    let inputs = (0..per)
        .map(|n| {
            let valid = (n + 1 == per && last_valid < 32).then_some(last_valid);
            accumulate(op, axis, n == 0, valid)
        })
        .collect();
    (inputs, finish(op, axis))
}

/// [`math_programs`] of a reduction over columns computing only the row groups of each tile's
/// first `rows` rows ([`row_offsets`]): a decode head's score row is 4 of the 32. A reduction
/// over columns never moves a value between rows, so those rows keep their bits; the others
/// are left as they were, padding.
pub fn math_programs_rows(
    op: ReduceOp,
    per: usize,
    last_valid: u32,
    rows: u32,
) -> (Vec<Vec<Instruction>>, Vec<Instruction>) {
    let inputs = (0..per)
        .map(|n| {
            let valid = (n + 1 == per && last_valid < 32).then_some(last_valid);
            accumulate_with(op, Axis::Cols, n == 0, valid, false, rows)
        })
        .collect();
    (inputs, finish_rows(op, Axis::Cols, rows))
}

/// The three role programs of a run over `layout`.
pub fn roles(
    layout: &Layout,
    inputs: &[Vec<Instruction>],
    finish: &[Instruction],
) -> [Vec<Instruction>; 3] {
    assert_eq!(inputs.len(), layout.per);
    roles_at(layout, inputs, finish, |k, n| {
        layout.in_at + (k * layout.per + n) as u64 * TILE_SLOT
    })
}

/// [`roles`], with output `k`'s input `n` unpacked from `input(k, n)`.
pub fn roles_at(
    layout: &Layout,
    inputs: &[Vec<Instruction>],
    finish: &[Instruction],
    input: impl Fn(usize, usize) -> u64,
) -> [Vec<Instruction>; 3] {
    let s = layout.sems;
    let slot = |base: u64, n: usize| base + n as u64 * TILE_SLOT;
    let mut unpack = thread_config();
    unpack.extend(clear_unpacker0_adcs());
    let mut words = ConfigWords::new();
    tile_unpack_config(&mut words, layout.in_at);
    unpack.extend(config_program(&words));
    let mut math = vec![state_id()];
    let mut pack = vec![state_id()];
    for k in 0..layout.outputs {
        for (n, program) in inputs.iter().enumerate() {
            unpack.extend(sync::take(s.consumed, Before::UNPACKER));
            unpack.extend(unpack_tile_to_dst(input(k, n), A_ROW));
            unpack.extend(sync::post_after(Unit::Unpacker0, s.unpacked));

            math.extend(sync::take(s.unpacked, Before::SFPU));
            if n == 0 {
                math.extend(sync::take(s.packed, Before::SFPU));
            }
            math.extend_from_slice(program);
            math.extend(sync::post_after(Unit::Sfpu, s.consumed));
        }
        math.extend_from_slice(finish);
        math.extend(sync::post_after(Unit::Sfpu, s.computed));

        pack.extend(sync::take(s.computed, Before::PACKER));
        pack.extend(pack_tile_from_dst(
            slot(layout.out_at, k) + tt_isa::dm::TILE_DATA,
            OUT_ROW,
        ));
        pack.extend(sync::post_after(Unit::Packer, s.packed));
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    [unpack, math, pack]
}

/// [`roles`] as the role slots hold them, with each role's block repeats
/// ([`roles_code_at`]).
pub fn roles_code(
    layout: &Layout,
    inputs: &[Vec<Instruction>],
    finish: &[Instruction],
) -> ([Vec<Instruction>; 3], [Vec<crate::code::Loop>; 3]) {
    assert_eq!(inputs.len(), layout.per);
    roles_code_at(layout, inputs, finish, |k, n| {
        layout.in_at + (k * layout.per + n) as u64 * TILE_SLOT
    })
}

/// [`roles_at`], with an output's middle inputs -- the same math program,
/// read from consecutive slots -- one block repeated, and the outputs one
/// block repeated around it, their addresses stepped in GPRs
/// (`docs/guide/traced-execution.md`): a program's size does not grow with
/// the inputs an output reduces, or the outputs. The unpacker and packer see
/// the same addresses, in the same order, as [`roles_at`] gives them, and the
/// math runs the same programs. [`roles_at`]'s programs where the inputs do not
/// have that shape.
pub fn roles_code_at(
    layout: &Layout,
    inputs: &[Vec<Instruction>],
    finish: &[Instruction],
    input: impl Fn(usize, usize) -> u64,
) -> ([Vec<Instruction>; 3], [Vec<crate::code::Loop>; 3]) {
    roles_looped(layout, inputs, finish, &input)
        .unwrap_or_else(|| (roles_at(layout, inputs, finish, input), Default::default()))
}

/// GPRs [`roles_looped`] keeps its addresses in: clear of the ones
/// `sfpu::kernel`'s notes name, as its own are.
const FIRST_GPR: u32 = 32;
const FIRST_STRIDE_GPR: u32 = 33;
const MID_GPR: u32 = 34;
const GAP_GPR: u32 = 35;
const SLOT_GPR: u32 = 36;
const OUT_GPR: u32 = 37;
const PACK_SLOT_GPR: u32 = 39;

fn roles_looped(
    layout: &Layout,
    inputs: &[Vec<Instruction>],
    finish: &[Instruction],
    input: &impl Fn(usize, usize) -> u64,
) -> Option<crate::code::LoopedRoles> {
    use crate::code::Loop;
    use crate::datapath::{
        pack_dest_units, pack_tile_from_dst_gpr, tile_base_units, unpack_datums_to_dst_gpr,
        TILE_DATUMS,
    };
    use tt_isa::backend::set_gpr;
    use tt_isa::isa::generated::encode;
    let (outputs, per) = (layout.outputs, inputs.len());
    // A first input, then a middle (any number, one program) and a last when there are more:
    // with one or two inputs, only the outputs repeat (a reduction one or two tiles wide, a
    // flash combine's blocks: its program would otherwise grow with its rows).
    if per == 0 || per > 2 && inputs[1..per - 1].iter().any(|p| *p != inputs[1]) {
        return None;
    }
    // Each output's inputs after its first are consecutive slots; its first, and its
    // middle's start, a fixed distance on from the last output's.
    let aligned = |a: u64| a % 16 == 0;
    let consecutive = (0..outputs).all(|k| {
        (1..per - 1).all(|n| input(k, n + 1) == input(k, n) + TILE_SLOT)
            && (0..per).all(|n| aligned(input(k, n)))
    });
    let distance = |f: &dyn Fn(usize) -> u64| -> Option<u64> {
        let d = f(1).checked_sub(f(0))?;
        (1..outputs.saturating_sub(1))
            .all(|k| f(k + 1).checked_sub(f(k)) == Some(d))
            .then_some(d)
    };
    let (first_stride, gap) = if outputs > 1 {
        (
            distance(&|k| input(k, 0))?,
            // From the last input read to the next output's first middle one, a slot back.
            if per > 1 {
                distance(&|k| input(k, 1))?.checked_sub(per as u64 * TILE_SLOT - TILE_SLOT)?
            } else {
                0
            },
        )
    } else {
        (0, 0)
    };
    if !consecutive {
        return None;
    }
    let units = |a: u64| tile_base_units(a);
    let slot = units(TILE_SLOT);
    let set = |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(set_gpr(gpr, v).unwrap());
    let add = |gpr: u32, by: u32| encode::adddmareg(gpr, by, gpr).unwrap();
    let s = layout.sems;

    let mut unpack = thread_config();
    unpack.extend(clear_unpacker0_adcs());
    let mut words = ConfigWords::new();
    tile_unpack_config(&mut words, layout.in_at);
    unpack.extend(config_program(&words));
    set(&mut unpack, SLOT_GPR, slot);
    set(&mut unpack, FIRST_GPR, units(input(0, 0)));
    set(&mut unpack, FIRST_STRIDE_GPR, units(first_stride));
    if per > 1 {
        // The middle steps before it reads: a slot back.
        set(&mut unpack, MID_GPR, units(input(0, 1)) - slot);
        set(&mut unpack, GAP_GPR, units(gap));
    }
    let mut unpack_loops = Vec::new();
    let output_block = unpack.len() as u32;
    let read = |p: &mut Vec<Instruction>, gpr: u32, step: Option<u32>| {
        p.extend(sync::take(s.consumed, Before::UNPACKER));
        p.extend(unpack_datums_to_dst_gpr(gpr, step, TILE_DATUMS, A_ROW));
        p.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
    };
    read(&mut unpack, FIRST_GPR, None);
    for count in middle_counts(per) {
        let middle = unpack.len() as u32;
        read(&mut unpack, MID_GPR, Some(SLOT_GPR));
        unpack_loops.push(Loop {
            start: middle,
            len: unpack.len() as u32 - middle,
            count,
        });
    }
    if per > 1 {
        read(&mut unpack, MID_GPR, Some(SLOT_GPR));
    }
    // On to the next output: written, so stepped after.
    unpack.push(add(FIRST_GPR, FIRST_STRIDE_GPR));
    if per > 1 {
        unpack.push(add(MID_GPR, GAP_GPR));
    }
    if outputs > 1 {
        unpack_loops.insert(
            0,
            Loop {
                start: output_block,
                len: unpack.len() as u32 - output_block,
                count: outputs as u32,
            },
        );
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let mut math = vec![state_id()];
    let mut math_loops = Vec::new();
    let output_block = math.len() as u32;
    let compute = |m: &mut Vec<Instruction>, n: usize| {
        m.extend(sync::take(s.unpacked, Before::SFPU));
        if n == 0 {
            m.extend(sync::take(s.packed, Before::SFPU));
        }
        m.extend_from_slice(&inputs[n]);
        m.extend(sync::post_after(Unit::Sfpu, s.consumed));
    };
    compute(&mut math, 0);
    for count in middle_counts(per) {
        let middle = math.len() as u32;
        compute(&mut math, 1);
        math_loops.push(Loop {
            start: middle,
            len: math.len() as u32 - middle,
            count,
        });
    }
    if per > 1 {
        compute(&mut math, per - 1);
    }
    math.extend_from_slice(finish);
    math.extend(sync::post_after(Unit::Sfpu, s.computed));
    if outputs > 1 {
        math_loops.insert(
            0,
            Loop {
                start: output_block,
                len: math.len() as u32 - output_block,
                count: outputs as u32,
            },
        );
    }

    let mut pack = vec![state_id()];
    set(&mut pack, PACK_SLOT_GPR, slot);
    set(
        &mut pack,
        OUT_GPR,
        pack_dest_units(layout.out_at + tt_isa::dm::TILE_DATA) - slot,
    );
    let output_block = pack.len() as u32;
    pack.extend(sync::take(s.computed, Before::PACKER));
    pack.extend(pack_tile_from_dst_gpr(
        OUT_GPR,
        Some(PACK_SLOT_GPR),
        OUT_ROW,
    ));
    pack.extend(sync::post_after(Unit::Packer, s.packed));
    let pack_loops = if outputs > 1 {
        vec![Loop {
            start: output_block,
            len: pack.len() as u32 - output_block,
            count: outputs as u32,
        }]
    } else {
        Vec::new()
    };
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let code = [unpack, math, pack];
    let loops = [unpack_loops, math_loops, pack_loops];
    let fits = (0..3).all(|t| crate::code::check(&loops[t], code[t].len() as u32).is_ok());
    fits.then_some((code, loops))
}

#[cfg(test)]
mod tests;
