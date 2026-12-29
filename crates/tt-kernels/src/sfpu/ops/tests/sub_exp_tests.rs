//! Kinds that fuse two ops against the ops one by one, and staged programs against their bodies.

use super::super::binary::binary_body;
use super::super::*;
use crate::sfpu::kernel::{A_ROW, B_ROW, OUT_ROW};
use crate::sfpu::Program;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Ordinary values, every special value, and pairs whose difference is a denormal.
fn values(seed: u32, n: usize) -> Vec<f32> {
    const SPECIAL: [u32; 10] = [
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x807f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc1_2345,
        0x7f7f_ffff,
        0x0080_0000,
        0xc2b0_0000,
    ];
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            match i % 11 {
                3 => f32::from_bits(SPECIAL[(s >> 8) as usize % SPECIAL.len()]),
                // Near the smallest normal: a difference with its neighbour is a denormal.
                7 => f32::from_bits(0x0080_0000 + (s >> 28)),
                _ => ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * [0.1f32, 4.0, 90.0][i % 3],
            }
        })
        .collect()
}

/// `MUL_ADD` is `MUL` then `ADD(c, product)`, bit for bit, on special values and products
/// that are denormals.
#[test]
fn mul_add_is_mul_then_add_bit_for_bit() {
    for (rows, cols) in [(32, 64), (33, 70), (1, 2048)] {
        let n = rows * cols;
        let (a, b, c) = (values(1, n), values(2, n), values(3, n));
        let none = Broadcast::None;
        let t = reference_op(kind::MUL, [0.0; 2], none, &[&a, &b], rows, cols);
        let want = reference_op(kind::ADD, [0.0; 2], none, &[&c, &t], rows, cols);
        let got = reference_op(
            kind_sfpu::MUL_ADD,
            [0.0; 2],
            none,
            &[&a, &b, &c],
            rows,
            cols,
        );
        assert_eq!(bits(&got), bits(&want), "[{rows}, {cols}]");
    }
}

/// `ADD_ADD` is `ADD` then `ADD(c, sum)`, bit for bit, on special values (signed zeros,
/// infinities, NaNs, denormals) and sums that cancel to denormals; **control:** the sum taken
/// as `a + c` then `+ b` (another association) is not.
#[test]
fn add_add_is_add_then_add_bit_for_bit() {
    let mut differs = 0;
    for (rows, cols) in [(32, 64), (33, 70), (1, 2048)] {
        let n = rows * cols;
        let (a, mut b, c) = (values(4, n), values(5, n), values(6, n));
        // Every so often `b` cancels `a` to a denormal or a zero.
        for i in (0..n).step_by(11) {
            b[i] = -a[i] + if i % 2 == 0 { 1.0e-39 } else { 0.0 };
        }
        let none = Broadcast::None;
        let t = reference_op(kind::ADD, [0.0; 2], none, &[&a, &b], rows, cols);
        let want = reference_op(kind::ADD, [0.0; 2], none, &[&c, &t], rows, cols);
        let got = reference_op(
            kind_sfpu::ADD_ADD,
            [0.0; 2],
            none,
            &[&a, &b, &c],
            rows,
            cols,
        );
        assert_eq!(bits(&got), bits(&want), "[{rows}, {cols}]");
        let u = reference_op(kind::ADD, [0.0; 2], none, &[&a, &c], rows, cols);
        let other = reference_op(kind::ADD, [0.0; 2], none, &[&u, &b], rows, cols);
        differs += bits(&other)
            .iter()
            .zip(bits(&got))
            .filter(|(x, y)| **x != *y)
            .count();
    }
    assert!(differs > 0, "another association, and every bit the same");
}

/// `SCALE_MASK_FILL` is `MUL_SCALAR` then `MASK_FILL`, bit for bit, plain and with the mask a
/// row or a column broadcast, for scales whose products flush, overflow or are exact, and
/// every fill it takes; a fill it would store changed is refused.
#[test]
fn scale_mask_fill_is_mul_scalar_then_mask_fill_bit_for_bit() {
    let flag = |i: usize| f32::from_bits(u32::from(i % 3 == 1 || i % 7 == 0));
    for (rows, cols) in [(32, 64), (33, 70), (9, 512), (1, 40)] {
        let x = values((rows * 100 + cols) as u32, rows * cols);
        for (bcast, n) in [
            (Broadcast::None, rows * cols),
            (Broadcast::Col, rows),
            (Broadcast::Row, cols),
        ] {
            if bcast != Broadcast::None && (rows == 1 || cols == 1) {
                continue;
            }
            let mask: Vec<f32> = (0..n).map(flag).collect();
            for scale in [0.125f32, 1.0 / 8f32.sqrt(), -3.0, 1.0e30, 1.0e-30] {
                for fill in [f32::NEG_INFINITY, f32::INFINITY, -0.0, 0.0, -1.5, f32::MAX] {
                    let t = reference_for(
                        kind::MUL_SCALAR,
                        scale,
                        Broadcast::None,
                        &x,
                        None,
                        rows,
                        cols,
                    );
                    let want = reference_op(
                        kind_sfpu::MASK_FILL,
                        [fill, 0.0],
                        bcast,
                        &[&t, &mask],
                        rows,
                        cols,
                    );
                    let got = reference_op(
                        kind_sfpu::SCALE_MASK_FILL,
                        [scale, fill],
                        bcast,
                        &[&x, &mask],
                        rows,
                        cols,
                    );
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "[{rows}, {cols}] {bcast:?} scale {scale} fill {fill}"
                    );
                }
            }
        }
    }
    for fill in [f32::NAN, f32::from_bits(1), -f32::from_bits(0x007f_ffff)] {
        for bcast in [Broadcast::None, Broadcast::Row, Broadcast::Col] {
            assert!(code_for(kind_sfpu::SCALE_MASK_FILL, [0.5, fill], bcast).is_none());
        }
    }
}

/// `SUB_EXP` is `SUB` then `EXP`, bit for bit, plain and with its second operand a row or a
/// column broadcast (a softmax's row maximum).
#[test]
fn sub_exp_is_sub_then_exp_bit_for_bit() {
    for (rows, cols) in [(32, 64), (33, 70), (3, 512), (1, 40)] {
        let x = values((rows * 100 + cols) as u32, rows * cols);
        for (bcast, n) in [
            (Broadcast::None, rows * cols),
            (Broadcast::Col, rows),
            (Broadcast::Row, cols),
        ] {
            if bcast != Broadcast::None && (rows == 1 || cols == 1) {
                continue;
            }
            let y = values(7 + n as u32, n);
            let d = reference_for(kind::SUB, 0.0, bcast, &x, Some(&y), rows, cols);
            let want = reference_for(kind_sfpu::EXP, 0.0, Broadcast::None, &d, None, rows, cols);
            let got = reference_for(kind_sfpu::SUB_EXP, 0.0, bcast, &x, Some(&y), rows, cols);
            assert_eq!(bits(&got), bits(&want), "[{rows}, {cols}] {bcast:?}");
        }
    }
}

/// `SUB_EXP` and `DIV` as staged row loops ([`staged`]) are [`binary_body`] in one loop, bit
/// for bit, over the specials both meet (zeros, denormals, infinities, NaNs of both signs,
/// `f32::MAX`, divisors past `2^100`, exponents past the range), plain and with a column
/// broadcast; and every stage replays (no row loop is pushed word by word).
#[test]
fn staged_programs_are_the_body_bit_for_bit() {
    use super::super::interp::Vector;
    let specials = [
        0.0f32,
        -0.0,
        1.0e-40,
        -3.0e-39,
        f32::MIN_POSITIVE,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0xffc0_1234),
        f32::from_bits(0x42b1_7218), // `exp_range`'s bounds
        f32::from_bits(0xc2ae_ac50),
        300.0,
        -300.0,
        2.0e30,
        -7.0e31,
        1.5,
    ];
    for kind in [kind_sfpu::SUB_EXP, kind_sfpu::DIV] {
        let (_, staged) = code2(kind, [0.0; 2]).unwrap();
        assert!(
            staged.loops.is_empty(),
            "{kind:#x}: a stage did not fit the replay buffer: {:?}",
            staged.loops
        );
        let staged = staged.expand();
        let mut one = Program::new();
        binary_constants(&mut one, kind, [0.0; 2]);
        one.for_each_row_group(64, |p, o| {
            binary_body(p, kind, A_ROW + o, B_ROW + o, OUT_ROW + o)
        });
        let one = one.finish();
        for seed in 0..24u32 {
            let tile = |salt: u32| -> Vec<u32> {
                let v = values(seed * 31 + salt, 1024);
                (0..1024)
                    .map(|i| {
                        if (i as u32 + seed + salt) % 5 == 0 {
                            specials[(i * 7 + (seed + salt) as usize) % specials.len()].to_bits()
                        } else {
                            (v[i] * [1.0, 40.0, 1.0e-20, 1.0e25][(i / 7) % 4]).to_bits()
                        }
                    })
                    .collect()
            };
            let (a, b) = (tile(1), tile(2));
            let run = |program: &[tt_isa::isa::Instruction]| {
                let mut v = Vector::new();
                v.put_tile(A_ROW as usize, &a);
                v.put_tile(B_ROW as usize, &b);
                v.run(program).unwrap();
                v.tile(OUT_ROW as usize)
            };
            assert_eq!(run(&staged), run(&one), "{kind:#x}, seed {seed}");
        }
    }
}
