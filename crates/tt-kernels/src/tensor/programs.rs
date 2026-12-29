//! How many tiles one run of an SFPU op or a reduction takes, and its role programs.

use std::sync::Arc;

use tt_isa::dm::TILE_SLOT;
use tt_isa::isa::Instruction;

use super::eltwise::Eltwise;
use super::error::{Result, TensorError};
use super::reduce::{finishing, ReduceThen};

pub(crate) type SfpuPrograms = (
    crate::sfpu::kernel::Layout,
    Arc<[Vec<Instruction>; 3]>,
    Arc<[Vec<crate::code::Loop>; 3]>,
);

#[cfg(test)]
pub(crate) fn sfpu_group_for_tests(
    kind: u32,
    scalar: f32,
    operands: crate::sfpu::kernel::Operands,
) -> usize {
    let bcast = if kind == crate::kind::ADD_ROW {
        crate::sfpu::ops::Broadcast::Row
    } else {
        crate::sfpu::ops::Broadcast::None
    };
    let kind = if kind == crate::kind::ADD_ROW {
        crate::kind::ADD
    } else {
        kind
    };
    sfpu_group(
        Eltwise {
            scalar2: 0.0,
            kind,
            scalar,
        },
        bcast,
        operands,
        false,
        crate::sfpu::kernel::Formats::FP32,
    )
}

/// `half`: in half the arena, for a pipelined run.
pub(crate) fn sfpu_group(
    op: Eltwise,
    bcast: crate::sfpu::ops::Broadcast,
    operands: crate::sfpu::kernel::Operands,
    half: bool,
    formats: crate::sfpu::kernel::Formats,
) -> usize {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    // Measuring builds the op's role programs twice over: once per op kind,
    // scalar, broadcast and formats, not once per op.
    // By the arena's end too (`crate::l1::arena`): a group is sized from it.
    type Key = (
        u32,
        u32,
        u32,
        crate::sfpu::ops::Broadcast,
        bool,
        crate::sfpu::kernel::Formats,
        u64,
    );
    type Memo = Mutex<HashMap<Key, usize>>;
    static MEMO: OnceLock<Memo> = OnceLock::new();
    let key = (
        op.kind,
        op.scalar.to_bits(),
        op.scalar2.to_bits(),
        bcast,
        half,
        formats,
        crate::l1::arena().end,
    );
    let memo = MEMO.get_or_init(Default::default);
    if let Some(&g) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        return g;
    }
    let g = measure_sfpu_group(op, bcast, operands, half, formats);
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, g);
    g
}

fn measure_sfpu_group(
    op: Eltwise,
    bcast: crate::sfpu::ops::Broadcast,
    operands: crate::sfpu::kernel::Operands,
    half: bool,
    formats: crate::sfpu::kernel::Formats,
) -> usize {
    const GROUP: usize = 64;
    // The programs' lengths, which do not depend on where the layout sits: measured in the whole of
    // `DATA`, whatever the arena, and not noted as the op's.
    let lens = |n: usize| -> [usize; 3] {
        let layout = crate::l1::unnoted(|| {
            crate::sfpu::kernel::plan_layout_in(n, operands, tt_isa::l1::DATA)
        })
        .expect("two tiles always fit DATA");
        let (_, math) = crate::sfpu::ops::code_for_rows_as(
            op.kind,
            [op.scalar, op.scalar2],
            bcast,
            32,
            formats.out.quantized(),
        )
        .expect("checked by the caller");
        crate::sfpu::kernel::roles_code_as(&layout, operands, &math, formats)
            .0
            .map(|p| p.len())
    };
    // Two tiles and three: a run of two or more repeats one tile's block
    // (`sfpu::kernel::roles_looped`), so nothing grows a tile, and the bound is
    // only the arena's; a role that did grow is bounded by its slot.
    let (two, three) = (lens(2), lens(3));
    let max = tt_isa::mailbox::PROGRAM_MAX as usize;
    let by_program = (0..3)
        .map(|r| {
            let per = three[r].saturating_sub(two[r]);
            let fixed = two[r].saturating_sub(2 * per);
            assert!(fixed < max, "a run's fixed program exceeds its slot");
            (max - fixed).checked_div(per).unwrap_or(usize::MAX)
        })
        .min()
        .unwrap();
    let arena = if half {
        crate::matmul::half()
    } else {
        crate::l1::arena().len()
    };
    GROUP
        .min(crate::sfpu::kernel::max_tiles_in(operands, arena))
        .min(by_program)
        .max(1)
}

/// One run's layout and role programs over the L1 it was given (`l1`, `tile_op::allocate`),
/// memoised by op, scalar, length and `half` (the half of the arena a pipelined run is staged in;
/// `None` for the whole arena), which with the arena's end fix where it was placed; `b_once`: a
/// column's one tile of `B` held for the whole run ([`row_runs`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sfpu_programs(
    op: Eltwise,
    bcast: crate::sfpu::ops::Broadcast,
    operands: crate::sfpu::kernel::Operands,
    len: usize,
    half: Option<u8>,
    rows: u32,
    b_once: bool,
    formats: crate::sfpu::kernel::Formats,
    l1: &crate::l1::Placed,
) -> Result<SfpuPrograms> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (
        u32,
        u32,
        u32,
        crate::sfpu::ops::Broadcast,
        usize,
        Option<u8>,
        u32,
        bool,
        crate::sfpu::kernel::Formats,
        u64,
    );
    type Memo = Mutex<HashMap<Key, SfpuPrograms>>;
    static MEMO: OnceLock<Memo> = OnceLock::new();
    // The programs name the layout's addresses, planned in the arena (`crate::l1::arena`).
    let key = (
        op.kind,
        op.scalar.to_bits(),
        op.scalar2.to_bits(),
        bcast,
        len,
        half,
        rows,
        b_once,
        formats,
        crate::l1::arena().end,
    );
    let memo = MEMO.get_or_init(Default::default);
    if let Some(p) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        return Ok(p.clone());
    }
    // `B` held once uses the first of its slots.
    let layout = crate::sfpu::kernel::Layout {
        b_once,
        b_per: None,
        ..crate::sfpu::kernel::Layout::placed(len, operands, l1)
    };
    let (_, math) = crate::sfpu::ops::code_for_rows_as(
        op.kind,
        [op.scalar, op.scalar2],
        bcast,
        rows,
        formats.out.quantized(),
    )
    .expect("checked by the caller");
    let (roles, loops) = crate::sfpu::kernel::roles_code_as(&layout, operands, &math, formats);
    let p = (layout, Arc::new(roles), Arc::new(loops));
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, p.clone());
    Ok(p)
}

pub(crate) type ReducePrograms = (
    crate::sfpu::reduce::Layout,
    Arc<[Vec<Instruction>; 3]>,
    Arc<[Vec<crate::code::Loop>; 3]>,
);

pub(crate) fn reduce_group(
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    per: usize,
    valid: u32,
    half: bool,
    then: ReduceThen,
) -> Option<usize> {
    use crate::sfpu::reduce::{Axis, ReduceOp};
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    // By the arena's end too (`crate::l1::arena`): a group is sized from it.
    type Key = (ReduceOp, Axis, usize, u32, bool, ReduceThen, u64);
    type Memo = Mutex<HashMap<Key, Option<usize>>>;
    static MEMO: OnceLock<Memo> = OnceLock::new();
    let key = (op, axis, per, valid, half, then, crate::l1::arena().end);
    let memo = MEMO.get_or_init(Default::default);
    if let Some(&g) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        return g;
    }
    let g = measure_reduce_group(op, axis, per, valid, half, then);
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, g);
    g
}

fn measure_reduce_group(
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    per: usize,
    valid: u32,
    half: bool,
    then: ReduceThen,
) -> Option<usize> {
    use crate::sfpu::reduce::{math_programs, plan_layout, roles_code};
    const GROUP: usize = 64;
    let arena = if half {
        crate::matmul::half()
    } else {
        crate::l1::arena().len()
    };
    let slots = (arena / TILE_SLOT) as usize;
    let by_slots = slots / (per + 1);
    if by_slots == 0 {
        return None;
    }
    let (inputs, _) = math_programs(op, axis, per, valid);
    let fin = finishing(op, axis, then)?;
    // Measured, not the op's: not noted (`crate::l1::unnoted`), as an SFPU group's are.
    let lens = |n: usize| -> Option<[usize; 3]> {
        let layout = crate::l1::unnoted(|| plan_layout(n, per)).ok()?;
        // As stored: a repeated block once, with its loop table
        // (`sfpu::reduce::roles_code`).
        let (code, loops) = roles_code(&layout, &inputs, &fin);
        Some(std::array::from_fn(|t| code[t].len() + loops[t].len() + 1))
    };
    let max = tt_isa::mailbox::PROGRAM_MAX as usize;
    let one = lens(1)?;
    if one.iter().any(|&l| l > max) {
        return None;
    }
    if by_slots == 1 {
        return Some(1);
    }
    // Two outputs and three: looped, a further output costs nothing.
    let two = lens(2)?;
    if two.iter().any(|&l| l > max) {
        return Some(1);
    }
    if by_slots == 2 {
        return Some(2);
    }
    let three = lens(3)?;
    let by_program = (0..3)
        .map(|r| {
            let per_out = three[r].saturating_sub(two[r]);
            let fixed = two[r].saturating_sub(2 * per_out);
            (max - fixed).checked_div(per_out).unwrap_or(usize::MAX)
        })
        .min()
        .unwrap();
    Some(GROUP.min(by_slots).min(by_program).max(1))
}

/// One run's layout and role programs over the L1 it was given; `half` and `l1` as for
/// [`sfpu_programs`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn reduce_programs(
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    len: usize,
    per: usize,
    valid: u32,
    half: Option<u8>,
    then: ReduceThen,
    l1: &crate::l1::Placed,
) -> Result<ReducePrograms> {
    use crate::sfpu::reduce::{math_programs, roles_code, Axis, Layout, ReduceOp};
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (
        ReduceOp,
        Axis,
        usize,
        usize,
        u32,
        Option<u8>,
        ReduceThen,
        u64,
    );
    // By the arena's end too, which with `half` fixes where the layout was placed.
    type Memo = Mutex<HashMap<Key, ReducePrograms>>;
    static MEMO: OnceLock<Memo> = OnceLock::new();
    let key = (
        op,
        axis,
        len,
        per,
        valid,
        half,
        then,
        crate::l1::arena().end,
    );
    let memo = MEMO.get_or_init(Default::default);
    if let Some(p) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        return Ok(p.clone());
    }
    let layout = Layout::placed(len, per, l1);
    let (inputs, _) = math_programs(op, axis, per, valid);
    let fin = finishing(op, axis, then)
        .ok_or_else(|| TensorError::Shape("a reduction's finishing kind is no exact one".into()))?;
    let (roles, loops) = roles_code(&layout, &inputs, &fin);
    let p = (layout.clone(), Arc::new(roles), Arc::new(loops));
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, p.clone());
    Ok(p)
}
