//! Programs built for fewer rows of a tile.

use super::super::*;
use crate::sfpu::interp::Vector;
use crate::sfpu::kernel::{A_ROW, B_ROW, OUT_ROW};
use tt_isa::dm::face_index;
use tt_isa::isa::Instruction;

/// Ordinary values of several magnitudes with every special value among them.
fn tile(seed: u32) -> Vec<u32> {
    const SPECIAL: [u32; 10] = [
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x807f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc1_2345,
        0x7f7f_ffff,
        0x1f80_0000,
        0x6080_0000,
    ];
    let mut s = seed | 1;
    (0..1024)
        .map(|i| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if i % 13 == 5 {
                return SPECIAL[(s >> 8) as usize % SPECIAL.len()];
            }
            let scale = [1.0e-3f32, 1.0, 37.0, 1.0e4][i % 4];
            (((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale).to_bits()
        })
        .collect()
}

/// `math` run over `Dst` holding the operands `operands` takes (a broadcast's as its
/// kernel lays them) and NaN wherever the output goes: the output tile.
fn run(math: &[Instruction], operands: Operands) -> Vec<u32> {
    let mut v = Vector::new();
    v.put_tile(OUT_ROW as usize, &vec![0x7fc0_dead; 1024]);
    v.put_tile(A_ROW as usize, &tile(1));
    match operands {
        Operands::Unary => {}
        Operands::Binary | Operands::ColBroadcast => v.put_tile(B_ROW as usize, &tile(2)),
        Operands::RowBroadcast => {
            let t = tile(3);
            for r in 0..4 {
                v.dst[(B_ROW + r) as usize] = std::array::from_fn(|c| t[c]);
                v.dst[(B_ROW + 4 + r) as usize] = std::array::from_fn(|c| t[256 + c]);
            }
        }
        Operands::Ternary => {
            v.put_tile(B_ROW as usize, &tile(2));
            v.put_tile(super::super::kernel::C_ROW as usize, &tile(4));
        }
    }
    v.run(math).unwrap();
    v.tile(OUT_ROW as usize)
}

/// Each row-limited kind's program, built for tiles of `rows` rows, computes those rows (and
/// the rest of their row groups of four) bit for bit as its whole-tile program does and
/// leaves the others as `Dst` held them, at
/// every row count across the faces' and row groups' boundaries, with every broadcast
/// the kind takes. Control: the row after the last is not computed.
#[test]
fn row_limited_programs_keep_the_computed_rows() {
    let kinds = [
        kind::ADD,
        kind::SUB,
        kind::MUL,
        kind::MUL_SCALAR,
        kind::ADD_SCALAR,
        kind_sfpu::DIV,
        kind_sfpu::SIGMOID,
        kind_sfpu::SILU,
        kind_sfpu::SILU_MUL,
        super::super::approx::kind::SILU_MUL,
        kind_sfpu::MUL_ADD,
        kind_sfpu::ADD_ADD,
        kind_sfpu::SCALE_MASK_FILL,
        kind_sfpu::SUB_EXP,
    ];
    for kind in kinds.into_iter().chain(LONG_LANEWISE) {
        assert!(row_limited_at(kind, 1), "{kind:#x}");
        let mut checked = 0;
        for bcast in [Broadcast::None, Broadcast::Row, Broadcast::Col] {
            let scalars = [0.75, 0.0];
            let Some((operands, full)) = code_for(kind, scalars, bcast) else {
                continue;
            };
            let full = run(&full.expand(), operands);
            checked += 1;
            for rows in [1u32, 2, 3, 4, 5, 8, 15, 16, 17, 20, 31] {
                if !row_limited_at(kind, rows) {
                    // A long kind past `LONG_ROWS`: the whole-tile program.
                    let (_, whole) = code_for_rows(kind, scalars, bcast, rows).unwrap();
                    assert_eq!(run(&whole.expand(), operands), full, "{kind:#x} {rows}");
                    continue;
                }
                let (o, limited) = code_for_rows(kind, scalars, bcast, rows).unwrap();
                assert_eq!(o, operands);
                let limited = limited.expand();
                let got = run(&limited, operands);
                for r in 0..32 {
                    for c in 0..32 {
                        let i = face_index(r, c);
                        // A row group (four rows) is computed whole.
                        let computed = ((r - r % 4) as u32) < rows;
                        let want = if computed { full[i] } else { 0x7fc0_dead };
                        assert_eq!(
                            got[i], want,
                            "{kind:#x} {bcast:?}, {rows} rows: datum ({r}, {c})"
                        );
                    }
                }
                // The first row of the next group is not computed.
                let next = rows.div_ceil(4) as usize * 4;
                if next < 32 {
                    let i = face_index(next, 0);
                    assert_ne!(got[i], full[i], "{kind:#x} {bcast:?}: row {next} computed");
                }
            }
        }
        assert!(checked > 0, "{kind:#x}: no program checked");
    }
}

/// Each long lanewise kind built for 1 to `LONG_ROWS` rows pushes fewer words than its
/// whole-tile program and fits a program slot as a kernel's math role; at 9 rows it is the
/// whole-tile program.
#[test]
fn long_kinds_limited_fit_a_slot_and_push_less() {
    let layout = super::super::kernel::plan_layout(4, Operands::Unary).unwrap();
    for kind in LONG_LANEWISE {
        let (o, full) = code_for(kind, [0.75, 0.0], Broadcast::None).unwrap();
        assert_eq!(o, Operands::Unary, "{kind:#x}");
        assert!(!full.loops.is_empty(), "{kind:#x}: its row loop replays");
        for rows in 1..=LONG_ROWS {
            let (_, limited) = code_for_rows(kind, [0.75, 0.0], Broadcast::None, rows).unwrap();
            assert!(
                limited.expand().len() < full.expand().len(),
                "{kind:#x} at {rows} rows pushes more"
            );
            let (roles, _) = super::super::kernel::roles_code(&layout, o, &limited);
            assert!(
                roles[1].len() <= tt_isa::mailbox::PROGRAM_MAX as usize,
                "{kind:#x} at {rows} rows: {} words",
                roles[1].len()
            );
        }
        assert!(!row_limited_at(kind, LONG_ROWS + 1), "{kind:#x}");
    }
}

/// A kind not on the list, and 32 rows, are the whole-tile program.
#[test]
fn other_kinds_and_whole_tiles_are_unchanged() {
    let whole = code_for(kind::ADD, [0.0; 2], Broadcast::None)
        .unwrap()
        .1
        .expand();
    let at32 = code_for_rows(kind::ADD, [0.0; 2], Broadcast::None, 32)
        .unwrap()
        .1
        .expand();
    assert_eq!(whole.len(), at32.len());
    // A lanewise kind on neither list (`ASINH`), and a long one past `LONG_ROWS`.
    for (kind, rows) in [(kind_sfpu::ASINH, 1), (kind_sfpu::EXP, LONG_ROWS + 1)] {
        let whole = code_for(kind, [0.0; 2], Broadcast::None)
            .unwrap()
            .1
            .expand();
        let limited = code_for_rows(kind, [0.0; 2], Broadcast::None, rows)
            .unwrap()
            .1
            .expand();
        assert_eq!(whole.len(), limited.len(), "{kind:#x} at {rows} rows");
    }
    let add1 = code_for_rows(kind::ADD, [0.0; 2], Broadcast::None, 1)
        .unwrap()
        .1
        .expand();
    assert!(
        add1.len() < whole.len(),
        "{} against {}",
        add1.len(),
        whole.len()
    );
}
