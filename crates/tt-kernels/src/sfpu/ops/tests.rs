//! The programs against host oracles, through the interpreter.

use super::super::interp::Vector;
use super::super::kernel::{A_ROW, B_ROW, OUT_ROW};
use super::*;

mod arity;
mod attention_trim_counts;
mod attention_trim_tests;
mod col_broadcast_tests;
mod division;
mod fit;
mod intbool;
mod row_limited_tests;
mod s2;
mod silu;
mod sub_exp_tests;
mod transcendental;

/// [`add_code_at`] at `kind::ADD`'s own rows is [`code_for`]'s `kind::ADD` (the element-wise
/// `float_add` on F32, `Session::eltwise`) instruction for instruction, loops included; at
/// other rows only the `Dst` rows of its loads and stores differ, which the interpreter
/// shows: the in-place sum at rows 0/64 is the plain program's sum at `OUT_ROW`, bit for bit.
#[test]
fn add_at_is_code_for_add() {
    let (_, plain) = code_for(kind::ADD, [0.0, 0.0], Broadcast::None).unwrap();
    let at = add_code_at(A_ROW, B_ROW, OUT_ROW);
    assert_eq!(at, plain, "the same words at ADD's own rows");
    let (a, b) = (tile(5), tile(9));
    let mut v = Vector::new();
    v.put_tile(A_ROW as usize, &a);
    v.put_tile(B_ROW as usize, &b);
    v.run(&plain.expand()).unwrap();
    let want = v.tile(OUT_ROW as usize);
    let (s, t) = (256u32, 320u32);
    let mut v = Vector::new();
    v.put_tile(s as usize, &a);
    v.put_tile(t as usize, &b);
    v.run(&add_code_at(s, t, s).expand()).unwrap();
    assert_eq!(v.tile(s as usize), want, "in place at other rows");
    assert_eq!(v.tile(t as usize), b, "the pick's rows untouched");
}

#[test]
fn native_index_cast_is_exact_at_its_range_edges() {
    let values = [0.0, 1.0, 65_535.0, 8_388_607.0];
    let got = reference(kind_sfpu::INDEX_TO_I32, 0.0, &values, None, 1, values.len());
    assert_eq!(
        got.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        [0, 1, 65_535, 8_388_607]
    );
}

fn tile(seed: u32) -> Vec<u32> {
    let mut s = seed | 1;
    (0..1024)
        .map(|i| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            match i % 13 {
                0 => 0x7fc0_0000,
                1 => 0x8000_0000,
                2 => 0x7f80_0000,
                3 => 0xff80_0000,
                4 => 0xffc0_0001,
                _ => (s & 0x8000_0000) | (((s >> 8) % 40 + 107) << 23) | (s & 0x7f_ffff),
            }
        })
        .collect()
}

/// The mover's per-datum arithmetic (`dm_b.rs`), in IEEE terms with its
/// denormal flush -- the reference the programs must equal.
fn mover(kind: u32, s: f32, a: u32, b: u32, bias: u32) -> u32 {
    let f = f32::from_bits;
    let positive = (a as i32) > 0 && a <= 0x7f80_0000;
    let r = match kind {
        kind::ADD => (f(a) + f(b)).to_bits(),
        kind_sfpu::ADD_RELU => {
            let sum = (f(a) + f(b)).to_bits();
            let sum_positive = (sum as i32) > 0 && sum <= 0x7f80_0000;
            if sum_positive {
                sum
            } else {
                0
            }
        }
        kind::SUB => (f(a) - f(b)).to_bits(),
        kind::MUL => (f(a) * f(b)).to_bits(),
        kind::MUL_SCALAR => (f(a) * s).to_bits(),
        kind::ADD_SCALAR => (f(a) + s).to_bits(),
        kind::RELU => {
            if positive {
                a
            } else {
                0
            }
        }
        kind::RELU_BACKWARD => {
            if positive {
                b
            } else {
                0
            }
        }
        kind::ADD_ROW => (f(a) + f(bias)).to_bits(),
        _ => unreachable!(),
    };
    if f(r).is_nan() && !matches!(kind, kind::RELU | kind::RELU_BACKWARD | kind_sfpu::ADD_RELU) {
        0x7fc0_0000
    } else {
        r
    }
}

#[test]
fn every_program_computes_what_the_mover_does() {
    let (a, b) = (tile(3), tile(5));
    for (k, s) in [
        (kind::ADD, 0.0),
        (kind_sfpu::ADD_RELU, 0.0),
        (kind::SUB, 0.0),
        (kind::MUL, 0.0),
        (kind::MUL_SCALAR, -1.75),
        (kind::MUL_SCALAR, 3.0e-3),
        (kind::ADD_SCALAR, -0.0),
        (kind::ADD_SCALAR, 2.7),
        (kind::RELU, 0.0),
        (kind::RELU_BACKWARD, 0.0),
        (kind::ADD_ROW, 0.0),
    ] {
        let (operands, math) = program(k, s).unwrap();
        let mut v = Vector::new();
        v.put_tile(A_ROW as usize, &a);
        if operands == Operands::RowBroadcast {
            // As the kernel lays it: row 0's two faces, four times each.
            for r in 0..4 {
                v.dst[(B_ROW + r) as usize] = std::array::from_fn(|c| b[c]);
                v.dst[(B_ROW + 4 + r) as usize] = std::array::from_fn(|c| b[256 + c]);
            }
        } else {
            v.put_tile(B_ROW as usize, &b);
        }
        v.run(&math).unwrap_or_else(|e| panic!("kind {k}: {e}"));
        let got = v.tile(OUT_ROW as usize);
        for i in 0..1024 {
            // Datum i's column, for the broadcast row.
            let col = (i / 256 % 2) * 16 + i % 16;
            let bias = if col < 16 { b[col] } else { b[256 + col - 16] };
            assert_eq!(
                got[i],
                mover(k, s, a[i], b[i], bias),
                "kind {k}: datum {i}: a {:#010x} b {:#010x}",
                a[i],
                b[i]
            );
        }
    }
}
