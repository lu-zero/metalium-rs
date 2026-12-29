//! What the device computes, by the interpreter over the same programs.

use super::programs::inverse_code;
use super::*;
use crate::sfpu::interp::Vector;
use crate::sfpu::kernel::{A_ROW, B_ROW, C_ROW, OUT_ROW};
use tt_isa::dm::face_index;

/// Rows of a stream, `[rows, cols]`.
pub struct Rows<'a>(pub &'a [f32], pub usize);

impl Rows<'_> {
    /// Tile `(row, col)`, NaN past the last row.
    fn tile(&self, row: usize, col: usize) -> Vec<u32> {
        let mut t = vec![0x7fc0_dead_u32; 1024];
        for (r, line) in self.0.chunks(self.1).skip(32 * row).take(32).enumerate() {
            for c in 0..32 {
                t[face_index(r, c)] = line[32 * col + c].to_bits();
            }
        }
        t
    }
}

fn run(v: &mut Vector, ins: &[Instruction]) {
    v.run(ins)
        .unwrap_or_else(|e| panic!("a stream's pass: {e}"));
}

/// `pass` over every part: its result, and the parts' sums of squares.
fn pass(
    pass: Pass,
    [a, b, c]: [&Rows<'_>; 3],
    inverse: &[Vec<u32>],
    rows: usize,
    cols: usize,
) -> (Vec<f32>, Vec<Vec<u32>>) {
    let mut out = vec![0f32; rows * cols];
    let mut squares = Vec::new();
    for [row, first, tiles] in runs(rows, cols).0 {
        let live = (rows - 32 * row).min(32);
        let [head, tail] = pass.ends();
        let mut v = Vector::new();
        let programs: Vec<Vec<Instruction>> = pass
            .math(tiles, live as u32)
            .into_iter()
            .flat_map(|(code, n)| vec![code.expand(); n])
            .collect();
        let last = programs.len() - 1;
        for (n, program) in programs.iter().enumerate() {
            if head && n == 0 {
                v.put_tile(A_ROW as usize, &inverse[row]);
            } else if !(tail && n == last) {
                let col = first + n - usize::from(head);
                v.put_tile(A_ROW as usize, &a.tile(row, col));
                let scale = if pass == Pass::Sum { row } else { 0 };
                v.put_tile(B_ROW as usize, &b.tile(scale, col));
                v.put_tile(C_ROW as usize, &c.tile(row, col));
            }
            run(&mut v, program);
            if tail && n == last {
                squares.push(v.tile(OUT_ROW as usize));
            } else if !(head && n == 0) {
                let col = first + n - usize::from(head);
                let t = v.tile(OUT_ROW as usize);
                for r in 0..live {
                    for c in 0..32 {
                        out[(32 * row + r) * cols + 32 * col + c] =
                            f32::from_bits(t[face_index(r, c)]);
                    }
                }
            }
        }
    }
    (out, squares)
}

fn inverses(squares: &[Vec<u32>], rows: usize, cols: usize, eps: f32) -> Vec<Vec<u32>> {
    let parts = squares.len() / rows.div_ceil(32);
    let each = squares.chunks(parts).enumerate();
    each.map(|(row, sums)| {
        let live = (rows - 32 * row).min(32) as u32;
        let (programs, fin) = inverse_code(parts, cols, eps, live);
        let mut v = Vector::new();
        for (t, program) in sums.iter().zip(&programs) {
            v.put_tile(A_ROW as usize, t);
            run(&mut v, program);
        }
        run(&mut v, &fin);
        v.tile(OUT_ROW as usize)
    })
    .collect()
}

/// `x + norm(a + b) scale` over rows of `cols`, and with `then` (its scale, its epsilon and
/// whether it is rounded to BF16) the norm of that. The scales are `[32, cols]`.
pub fn sum_norm_add(
    [a, b]: [&[f32]; 2],
    cols: usize,
    (scale, eps): (&[f32], f32),
    x: &[f32],
    then: Option<(&[f32], f32, bool)>,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let rows = a.len() / cols;
    let none = Rows(&[], cols);
    let of = |v| Rows(v, cols);
    let (s, squares) = pass(Pass::Sum, [&of(a), &of(b), &none], &[], rows, cols);
    let inverse = inverses(&squares, rows, cols, eps);
    let add = Pass::Add {
        squares: then.is_some(),
    };
    let (y, squares) = pass(add, [&of(&s), &of(scale), &of(x)], &inverse, rows, cols);
    let normed = then.map(|(scale, eps, bf16)| {
        let inverse = inverses(&squares, rows, cols, eps);
        let scaled = Pass::Scale { bf16 };
        pass(scaled, [&of(&y), &of(scale), &none], &inverse, rows, cols).0
    });
    (y, normed)
}
