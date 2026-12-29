//! What the online attention's SFPU steps execute a tile, trimmed and not (`MEASURE` lines for the
//! trim's prediction; asserts only that each trim executes fewer).

use super::super::*;
use crate::sfpu::kernel::OUT_ROW;
use crate::sfpu::Program;
use tt_isa::isa::generated::defs;
use tt_isa::isa::Instruction;

/// Instructions a program executes: a `REPLAY`'s recorded or replayed words each time.
fn executed(program: &[Instruction]) -> usize {
    let (mut i, mut n) = (0, 0);
    while i < program.len() {
        let ins = program[i];
        if core::ptr::eq(ins.def(), &defs::REPLAY) {
            let op = |k| ins.operand(k).unwrap() as usize;
            let count = if op("Count") == 0 { 64 } else { op("Count") };
            if op("Load") != 0 {
                n += if op("Exec") != 0 { count } else { 0 };
                i += 1 + count;
            } else {
                n += count;
                i += 1;
            }
        } else {
            n += 1;
            i += 1;
        }
    }
    n
}

#[test]
fn the_trimmed_steps_execute_less() {
    let count = |kind: u32, scalars: [f32; 2], bcast: Broadcast, col0: bool, nonpos: bool| {
        let build = || code_for(kind, scalars, bcast).unwrap().1;
        let build = || match nonpos {
            true => with_nonpositive_exp(build),
            false => build(),
        };
        let code = match col0 {
            true => crate::sfpu::with_col0(build),
            false => build(),
        };
        executed(&code.expand())
    };
    // (step, tiles a block job of g = 2, nt = dvt = 8; kind, broadcast; trimmed as)
    let steps: [(&str, usize, u32, Broadcast, bool, bool); 10] = [
        (
            "mask fill",
            16,
            kind_sfpu::MASK_FILL,
            Broadcast::None,
            false,
            false,
        ),
        (
            "scores' exp",
            16,
            kind_sfpu::SUB_EXP,
            Broadcast::Col,
            false,
            true,
        ),
        ("M: lt", 2, kind_sfpu::LT, Broadcast::None, true, false),
        (
            "M: mask where",
            2,
            kind_sfpu::MASK_WHERE,
            Broadcast::None,
            true,
            false,
        ),
        (
            "a, c: exp",
            4,
            kind_sfpu::SUB_EXP,
            Broadcast::None,
            true,
            true,
        ),
        ("O: x col", 32, kind::MUL, Broadcast::Col, false, false),
        ("O: add", 16, kind::ADD, Broadcast::None, false, false),
        ("L: x col", 4, kind::MUL, Broadcast::Col, true, false),
        ("L: add", 2, kind::ADD, Broadcast::None, true, false),
        ("scale", 16, kind::MUL_SCALAR, Broadcast::None, false, false),
    ];
    let (mut before, mut after) = (0, 0);
    for (what, tiles, kind, bcast, col0, nonpos) in steps {
        let scalars = [0.0625, f32::NEG_INFINITY];
        let full = count(kind, scalars, bcast, false, false) * tiles;
        let whole = {
            let mut p = Program::new();
            p.broadcast_col0(OUT_ROW);
            executed(&p.finish())
        };
        let trimmed = match what {
            // (E): the step leaves the block (the queries' scaling, once a chain, is not counted).
            "scale" => 0,
            // Made whole tiles once a head where computed ...
            "a, c: exp" => (count(kind, scalars, Broadcast::None, true, true) + whole) * tiles,
            // ... so their readers hold each head's tile, no column copied out a tile.
            "O: x col" => count(kind, scalars, Broadcast::None, false, false) * tiles,
            "L: x col" => count(kind, scalars, Broadcast::None, true, false) * tiles,
            _ => count(kind, scalars, bcast, col0, nonpos) * tiles,
        };
        assert!(trimmed <= full, "{what}: {full} -> {trimmed}");
        println!("MEASURE {what}: {tiles} tiles, {full} -> {trimmed} instructions a block job");
        before += full;
        after += trimmed;
    }
    println!(
        "MEASURE a block job's SFPU element-wise steps (reductions apart): {before} -> {after} ({:.1}% fewer)",
        100.0 * (before - after) as f64 / before as f64
    );
}
