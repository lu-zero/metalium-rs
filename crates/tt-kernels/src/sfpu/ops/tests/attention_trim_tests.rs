//! The online attention's SFPU trim (`attention::OnlineTrim`): its programs against the ones they
//! replace, on the host's SFPU interpreter.

use super::super::*;
use crate::sfpu::interp::Vector;
use crate::sfpu::kernel::{A_ROW, B_ROW, OUT_ROW};
use tt_isa::dm::face_index;

/// Ordinary values over a wide range, with every special value: signed zeros, denormals, the
/// largest finite values, infinities, NaNs of both signs, `exp_range`'s bounds.
fn tile(seed: u32, specials: &[f32]) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9) | 1;
    (0..1024)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            if i % 5 == 0 {
                specials[(i / 5 + seed as usize) % specials.len()].to_bits()
            } else {
                let v = (x >> 8) as f32 / (1u32 << 24) as f32 * 8.0 - 4.0;
                (v * [1.0, 30.0, 1.0e-20, 1.0e25][(i / 7) % 4]).to_bits()
            }
        })
        .collect()
}

fn run(program: &[tt_isa::isa::Instruction], tiles: &[(u32, &[u32])]) -> Vec<u32> {
    let mut v = Vector::new();
    // `Dst` as a previous tile left it: what a column-0 program must not touch.
    v.put_tile(OUT_ROW as usize, &tile(99, &[1.0]));
    for &(row, t) in tiles {
        v.put_tile(row as usize, t);
    }
    v.run(program).unwrap();
    v.tile(OUT_ROW as usize)
}

const SPECIALS: [f32; 16] = [
    0.0,
    -0.0,
    1.0e-40,
    -3.0e-39,
    f32::MIN_POSITIVE,
    -f32::MIN_POSITIVE,
    f32::MAX,
    -f32::MAX,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
    -f32::NAN,
    f32::from_bits(0x42b1_7218), // `exp_range`'s bounds
    f32::from_bits(0xc2ae_ac50),
    -300.0,
    1.5,
];

/// (B1) `SUB_EXP` built for non-positive arguments is `SUB_EXP`, bit for bit, wherever
/// `a - b` is `<= 0` or `-inf` -- `-0`, denormals, `-f32::MAX`, `-inf` among them -- plain and
/// with a column broadcast (staged, as the attention builds it); where the difference is a NaN,
/// `+inf` or past `exp_range`'s upper bound, the dropped checks would have fired, and the
/// results differ there (the negative control).
#[test]
fn nonpositive_exp_is_exp_bit_for_bit() {
    for bcast in [Broadcast::None, Broadcast::Col] {
        let (_, full) = code_for(kind_sfpu::SUB_EXP, [0.0; 2], bcast).unwrap();
        let (_, trimmed) =
            with_nonpositive_exp(|| code_for(kind_sfpu::SUB_EXP, [0.0; 2], bcast)).unwrap();
        assert!(
            trimmed.loops.is_empty(),
            "{bcast:?}: a stage did not replay"
        );
        let (full, trimmed) = (full.expand(), trimmed.expand());
        let mut outside = 0;
        for seed in 0..32u32 {
            let a = tile(2 * seed + 1, &SPECIALS);
            let b = tile(2 * seed + 2, &SPECIALS);
            let tiles = [(A_ROW, &a[..]), (B_ROW, &b[..])];
            let (want, got) = (run(&full, &tiles), run(&trimmed, &tiles));
            for i in 0..1024 {
                // The difference each datum's exponential takes (column 0's `b` under a
                // column broadcast).
                let bi = match bcast {
                    Broadcast::Col => face_index(i_row(i), 0),
                    _ => i,
                };
                let d = f32::from_bits(a[i]) - f32::from_bits(b[bi]);
                if d <= 0.0 || d == f32::NEG_INFINITY {
                    assert_eq!(got[i], want[i], "{bcast:?} seed {seed} datum {i}: e^{d}");
                } else if got[i] != want[i] {
                    outside += 1;
                }
            }
        }
        assert!(
            outside > 0,
            "{bcast:?}: no argument outside the domain changed"
        );
        println!(
            "MEASURE SUB_EXP {bcast:?}: {} -> {} words; {outside} results outside the domain changed",
            full.len(),
            trimmed.len()
        );
    }
}

/// The row of datum `i` of a tile in face order.
fn i_row(i: usize) -> usize {
    (i / 512) * 16 + (i % 256) / 16
}

/// (A) The combine's column steps built for column 0 alone compute column 0 bit for bit, leave
/// every other datum as `Dst` held it, and run a quarter of the row groups.
#[test]
fn column_zero_programs_are_column_zero_bit_for_bit() {
    let cases: [(u32, Broadcast, &[u32]); 6] = [
        (kind_sfpu::LT, Broadcast::None, &[A_ROW, B_ROW]),
        (
            kind_sfpu::MASK_WHERE,
            Broadcast::None,
            &[A_ROW, B_ROW, super::super::kernel::C_ROW],
        ),
        (kind_sfpu::SUB_EXP, Broadcast::None, &[A_ROW, B_ROW]),
        (kind::MUL, Broadcast::Col, &[A_ROW, B_ROW]),
        (kind::ADD, Broadcast::None, &[A_ROW, B_ROW]),
        (kind::MUL, Broadcast::None, &[A_ROW, B_ROW]),
    ];
    for (kind, bcast, rows) in cases {
        for nonpos in [false, true] {
            let build = || code_for(kind, [0.0; 2], bcast).unwrap().1;
            let build = || match nonpos {
                true => with_nonpositive_exp(build),
                false => build(),
            };
            let full = build().expand();
            let col0 = crate::sfpu::with_col0(build).expand();
            for seed in 0..8u32 {
                let ts: Vec<Vec<u32>> = (0..rows.len() as u32)
                    .map(|k| tile(seed * 7 + k, &SPECIALS))
                    .collect();
                let tiles: Vec<(u32, &[u32])> =
                    rows.iter().zip(&ts).map(|(&r, t)| (r, &t[..])).collect();
                let (want, got) = (run(&full, &tiles), run(&col0, &tiles));
                let before = tile(99, &[1.0]);
                for r in 0..32 {
                    let i = face_index(r, 0);
                    assert_eq!(got[i], want[i], "{kind:#x} {bcast:?} seed {seed} row {r}");
                    for c in 16..32 {
                        // Odd faces (columns 16..32) are never in a column-0 group.
                        let j = face_index(r, c);
                        assert_eq!(got[j], before[j], "{kind:#x}: ({r}, {c}) was written");
                    }
                }
            }
            println!(
                "MEASURE {kind:#x} {bcast:?}{}: {} -> {} words",
                if nonpos { " (non-positive exp)" } else { "" },
                full.len(),
                col0.len()
            );
        }
    }
}
