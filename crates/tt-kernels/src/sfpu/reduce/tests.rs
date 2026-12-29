//! Reductions through the interpreter, against host oracles, and what their programs cost.

use super::super::{LReg, Program};
use super::*;

/// A split reduction's bits against one run's: the same for a maximum, whatever rides along
/// and wherever the largest lies; for a sum another order's, nearer the exact sum.
#[test]
fn a_split_maximum_is_the_row_s_and_a_split_sum_keeps_its_bound() {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 40) as f32 / (1u64 << 24) as f32
    };
    for (rows, cols) in [(1usize, 32 * 40 + 5), (33, 32 * 33), (16, 32 * 16)] {
        let plain: Vec<f32> = (0..rows * cols).map(|_| next()).collect();
        let mut special = plain.clone();
        for (i, v) in special.iter_mut().enumerate() {
            match i % 1021 {
                3 => *v = f32::NEG_INFINITY,
                5 => *v = -0.0,
                7 => *v = f32::from_bits(1),
                9 if i % 4 == 0 => *v = f32::from_bits(0xffc0_0000),
                11 if i / cols % 3 == 0 => *v = f32::NAN,
                _ => {}
            }
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for a in [&plain, &special] {
            assert_eq!(
                bits(&reference_split(ReduceOp::Max, a, rows, cols)),
                bits(&reference(ReduceOp::Max, Axis::Cols, a, rows, cols)),
                "[{rows}, {cols}]"
            );
        }
        // The row's largest in each chunk in turn, its last column too.
        for at in (0..cols).step_by(32 * ROW_CHUNK).chain([cols - 1]) {
            let mut a = plain.clone();
            a[at] = 7.0;
            assert_eq!(
                reference_split(ReduceOp::Max, &a, rows, cols)[0],
                7.0,
                "{at}"
            );
        }
        let split = reference_split(ReduceOp::Sum, &plain, rows, cols);
        for (r, s) in split.iter().enumerate() {
            let row = &plain[r * cols..(r + 1) * cols];
            let exact: f64 = row.iter().map(|&v| v as f64).sum();
            let bound = split_depth(cols) as f64 * f64::powi(2.0, -24) * exact;
            assert!(
                (*s as f64 - exact).abs() <= bound,
                "row {r}: {s:e} vs {exact:e}"
            );
        }
        // Of many rows: one row's two orders may round to the same bits.
        if cols > 32 * ROW_CHUNK && rows > 1 {
            let one = reference(ReduceOp::Sum, Axis::Cols, &plain, rows, cols);
            assert_ne!(bits(&split), bits(&one), "a split sum is another order's");
        }
    }
    assert_eq!(split_depth(32 * 272), 15 + 16 + 9);
}

/// The looped reduce roles present every unpack and pack the configuration
/// [`roles_at`]'s do, and are otherwise the same stream: whole runs, and a
/// continuation's chunks after a prior; and their size does not grow with
/// the inputs an output reduces.
#[test]
fn looped_reduce_roles_unpack_and_pack_what_the_unrolled_ones_do() {
    let expand = |code: &[Instruction], loops: &[crate::code::Loop]| {
        crate::code::Code {
            ins: code.to_vec(),
            loops: loops.to_vec(),
        }
        .expand()
    };
    let compare = |what: &str,
                   layout: &Layout,
                   inputs: &[Vec<Instruction>],
                   fin: &[Instruction],
                   input: &dyn Fn(usize, usize) -> u64|
     -> [usize; 3] {
        let (looped, loops) =
            roles_looped(layout, inputs, fin, &input).unwrap_or_else(|| panic!("{what}: looped"));
        let unrolled = roles_at(layout, inputs, fin, input);
        for t in 0..3 {
            let a = crate::code::transfers(&expand(&looped[t], &loops[t]));
            let b = crate::code::transfers(&unrolled[t]);
            assert_eq!(a.0.len(), b.0.len(), "{what}, role {t}: transfers");
            for (n, (x, y)) in a.0.iter().zip(&b.0).enumerate() {
                for (addr, v) in y {
                    assert_eq!(
                        x.get(addr),
                        Some(v),
                        "{what}, role {t}: transfer {n}, word {addr}"
                    );
                }
            }
            assert_eq!(
                a.1, b.1,
                "{what}, role {t}: the stream outside the addresses"
            );
        }
        std::array::from_fn(|t| {
            crate::code::Code {
                ins: looped[t].clone(),
                loops: loops[t].clone(),
            }
            .stored()
            .unwrap()
            .0
            .len()
        })
    };
    for (op, axis) in [
        (ReduceOp::Sum, Axis::Cols),
        (ReduceOp::Max, Axis::Cols),
        (ReduceOp::Sum, Axis::Rows),
    ] {
        for outputs in [1, 2, 5] {
            let mut sizes = Vec::new();
            for per in [3, 4, 17, 130, 131, 200] {
                let Ok(layout) = plan_layout(outputs, per) else {
                    continue;
                };
                let (inputs, fin) = math_programs(op, axis, per, 7);
                let what = format!("{op:?} {axis:?}, {outputs} outputs of {per}");
                let input = |k: usize, n: usize| layout.in_at + (k * per + n) as u64 * TILE_SLOT;
                sizes.push(compare(&what, &layout, &inputs, &fin, &input));
            }
            // One loop counts 128; past it the middle is two sibling loops.
            let (short, long): (Vec<_>, Vec<_>) =
                sizes.iter().enumerate().partition(|&(i, _)| i < 4);
            for set in [short, long] {
                assert!(
                    set.windows(2).all(|w| w[0].1 == w[1].1),
                    "{op:?} {axis:?} {outputs}: stored words {sizes:?}"
                );
            }
        }
    }
    // One or two inputs an output (a reduction one or two tiles wide, a flash combine's
    // blocks): only the outputs repeat, and past two outputs the stored words do not grow
    // with them (unrolled, watched growing: 6,880 bytes on a unit at 768 rows of 4 columns,
    // 73,424 at 24,576).
    for (op, axis) in [
        (ReduceOp::Sum, Axis::Cols),
        (ReduceOp::Max, Axis::Cols),
        (ReduceOp::Sum, Axis::Rows),
    ] {
        for per in [1, 2] {
            let mut sizes = Vec::new();
            for outputs in [2, 5, 24, 40] {
                let layout = plan_layout(outputs, per).unwrap();
                let (inputs, fin) = math_programs(op, axis, per, 7);
                let what = format!("{op:?} {axis:?}, {outputs} outputs of {per}");
                let input = |k: usize, n: usize| layout.in_at + (k * per + n) as u64 * TILE_SLOT;
                sizes.push(compare(&what, &layout, &inputs, &fin, &input));
            }
            assert!(
                sizes.windows(2).all(|w| w[0] == w[1]),
                "{op:?} {axis:?}, {per} an output: stored words {sizes:?}"
            );
        }
    }
    // A continuation's chunk: the prior's copy first, then its tiles, outputs
    // `ROW_CHUNK` slots apart.
    let c = plan_chunk_layout(3).unwrap();
    for tiles in [2, 5, ROW_CHUNK] {
        let mut copy = Program::new();
        copy.for_each_row_group(64, |p, o| {
            p.load(LReg::L0, Format::Int32, A_ROW + o);
            p.store(LReg::L0, Format::Int32, OUT_ROW + o);
        });
        let mut inputs = vec![copy.finish()];
        for n in 0..tiles {
            inputs.push(accumulate(
                ReduceOp::Max,
                Axis::Cols,
                false,
                (n + 1 == tiles).then_some(9),
            ));
        }
        let fin = finish(ReduceOp::Max, Axis::Cols);
        let input = |k: usize, n: usize| match n {
            0 => c.prior_at + k as u64 * TILE_SLOT,
            n => c.layout.in_at + (k * ROW_CHUNK + n - 1) as u64 * TILE_SLOT,
        };
        compare(
            &format!("continuation of {tiles}"),
            &c.layout,
            &inputs,
            &fin,
            &input,
        );
    }
}

/// Where the middle inputs' programs differ, or their slots are not
/// consecutive, there is nothing to repeat.
#[test]
fn roles_that_do_not_repeat_are_not_looped() {
    let layout = plan_layout(1, 4).unwrap();
    let (mut inputs, fin) = math_programs(ReduceOp::Sum, Axis::Cols, 4, 32);
    let input = |_: usize, n: usize| layout.in_at + n as u64 * TILE_SLOT;
    assert!(roles_looped(&layout, &inputs, &fin, &input).is_some());
    let backwards = |_: usize, n: usize| layout.in_at + (3 - n) as u64 * TILE_SLOT;
    assert!(roles_looped(&layout, &inputs, &fin, &backwards).is_none());
    inputs[2].push(tt_isa::sfpu::nop());
    assert!(roles_looped(&layout, &inputs, &fin, &input).is_none());
}

fn data(rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| ((i * 37 + 11) % 101) as f32 - 50.0)
        .collect()
}

/// A sum over rows is Flex's to the bit, on values whose sums round at
/// every step and whose order matters: `+0.0` then each row in turn,
/// ragged rows left out (a `-0.0` column stays `-0.0`).
#[test]
fn a_sum_over_rows_is_flex_order_bit_for_bit() {
    for (rows, cols) in [
        (37, 70),
        (32, 32),
        (5, 3),
        (64, 100),
        (100, 33),
        (1, 40),
        (97, 1),
    ] {
        let mut a: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let x = ((i as u32).wrapping_mul(2654435761) >> 8) as f32 / (1u32 << 24) as f32;
                (x - 0.5) * 10f32.powi((i % 7) as i32 - 3)
            })
            .collect();
        // A column of negative zeros.
        for r in 0..rows {
            a[r * cols] = -0.0;
        }
        let flex: Vec<f32> = (0..cols)
            .map(|c| (0..rows).fold(0.0f32, |s, r| s + a[r * cols + c]))
            .collect();
        let got = reference(ReduceOp::Sum, Axis::Rows, &a, rows, cols);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&flex), "[{rows}, {cols}]");
    }
}

/// Small integers: every sum exact whatever the order, so the model must
/// equal the plain reduction, ragged edges and all.
#[test]
fn the_programs_reduce_every_shape() {
    for (rows, cols) in [(37, 70), (32, 32), (5, 3), (64, 100), (100, 33)] {
        let a = data(rows, cols);
        for op in [ReduceOp::Sum, ReduceOp::Max] {
            let f = |x: f32, y: f32| if op == ReduceOp::Sum { x + y } else { x.max(y) };
            let init = if op == ReduceOp::Sum {
                0.0
            } else {
                f32::NEG_INFINITY
            };
            let by_row: Vec<f32> = (0..rows)
                .map(|r| {
                    a[r * cols..(r + 1) * cols]
                        .iter()
                        .fold(init, |s, &x| f(s, x))
                })
                .collect();
            let by_col: Vec<f32> = (0..cols)
                .map(|c| (0..rows).fold(init, |s, r| f(s, a[r * cols + c])))
                .collect();
            assert_eq!(
                reference(op, Axis::Cols, &a, rows, cols),
                by_row,
                "{op:?} over columns [{rows}, {cols}]"
            );
            assert_eq!(
                reference(op, Axis::Rows, &a, rows, cols),
                by_col,
                "{op:?} over rows [{rows}, {cols}]"
            );
        }
    }
}

mod row_limited_lengths {
    use super::*;

    /// A row-limited reduction over up to 32 tiles (what `attention::fits` lets a decode head's
    /// scores reach) fits a program slot at every row count: unrolled over row groups, its
    /// programs outgrow one past that (64 tiles at 17 to 31 rows, which `tensor::sfpu_rms` runs
    /// as whole tile rows instead).
    #[test]
    fn row_limited_reductions_over_32_tiles_fit_a_program_slot() {
        let over = |nt: usize, rows: u32| {
            let layout = plan_layout(1, nt).unwrap();
            let (inputs, fin) = math_programs_rows(ReduceOp::Max, nt, 32, rows);
            roles(&layout, &inputs, &fin)
                .iter()
                .any(|p| p.len() > tt_isa::mailbox::PROGRAM_MAX as usize)
        };
        for rows in 1..=32 {
            assert!(!over(32, rows), "32 tiles at {rows} rows");
        }
        assert!(over(64, 24), "the control: 64 tiles at 24 rows");
    }
}
