//! What the device computes for a kind over a whole tensor, by the interpreter: the gates' expected values.

use crate::kind;

use super::super::kernel::{Operands, A_ROW, B_ROW, OUT_ROW};
use super::dispatch::program_for;
use super::{broadcasts, kind_sfpu, Broadcast};

/// What the device computes for `kind` over a whole `[rows, cols]` tensor:
/// the op's own program run by the interpreter (`super::interp`) over each
/// tile, laid in `Dst` as the kernel lays it -- so a gate can hold the device
/// to it bit for bit, and hold it to `burn-flex` within the op's derived
/// bound. `b` is `[rows, cols]`, or `[1, cols]` for a row broadcast. Padding
/// is zero, as an upload leaves it.
pub fn reference(
    kind: u32,
    scalar: f32,
    a: &[f32],
    b: Option<&[f32]>,
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let bcast = match (kind, b.map(<[f32]>::len)) {
        (kind::ADD_ROW, _) => Broadcast::Row,
        (_, Some(n)) if n == cols && rows > 1 && broadcasts(kind) => Broadcast::Row,
        (_, Some(n)) if n == rows && cols > 1 && broadcasts(kind) => Broadcast::Col,
        _ => Broadcast::None,
    };
    let kind = if kind == kind::ADD_ROW {
        kind::ADD
    } else {
        kind
    };
    reference_for(kind, scalar, bcast, a, b, rows, cols)
}

/// [`reference`] with the broadcast said rather than read from `b`'s length.
pub fn reference_for(
    kind: u32,
    scalar: f32,
    bcast: Broadcast,
    a: &[f32],
    b: Option<&[f32]>,
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let inputs: Vec<&[f32]> = std::iter::once(a).chain(b).collect();
    reference_op(kind, [scalar, 0.0], bcast, &inputs, rows, cols)
}

/// What [`crate::session::Session::pow`] computes: `POW` with `y` an `F32`
/// tensor of `x`'s shape, or (`y` `None`) `POW_S` with the scalar `s`.
pub fn pow_reference(x: &[f32], y: Option<&[f32]>, s: f32, rows: usize, cols: usize) -> Vec<f32> {
    let n = Broadcast::None;
    match y {
        Some(y) => reference_op(kind_sfpu::POW, [0.0; 2], n, &[x, y], rows, cols),
        None => reference_op(kind_sfpu::POW_S, [s, 0.0], n, &[x], rows, cols),
    }
}

/// What the device's `gelu` (`g` `None`) or `gelu_backward` computes.
pub fn gelu_reference(x: &[f32], g: Option<&[f32]>, rows: usize, cols: usize) -> Vec<f32> {
    let n = Broadcast::None;
    match g {
        None => reference_op(kind_sfpu::GELU, [0.0; 2], n, &[x], rows, cols),
        Some(g) => reference_op(kind_sfpu::GELU_BACKWARD, [0.0; 2], n, &[x, g], rows, cols),
    }
}

/// [`reference_for`] with both scalars and any number of operands: `B` as
/// `bcast` says, a third (`Operands::Ternary`) the same shape as `A`.
pub fn reference_op(
    kind: u32,
    scalars: [f32; 2],
    bcast: Broadcast,
    inputs: &[&[f32]],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    use super::interp::Vector;
    use tt_isa::dm::face_index;
    let (a, b, c) = (inputs[0], inputs.get(1).copied(), inputs.get(2).copied());
    let (operands, math) = program_for(kind, scalars, bcast).expect("an SFPU op");
    let (rt, ct) = (rows.div_ceil(32), cols.div_ceil(32));
    let mut out = vec![0.0f32; rows * cols];
    let tile = |x: &[f32], xr: usize, i: usize, j: usize| -> Vec<u32> {
        let mut t = vec![0u32; 1024];
        for r in 0..32 {
            for c in 0..32 {
                let (gr, gc) = (32 * i + r, 32 * j + c);
                if gr < xr && gc < cols {
                    t[face_index(r, c)] = x[gr * cols + gc].to_bits();
                }
            }
        }
        t
    };
    for i in 0..rt {
        for j in 0..ct {
            let mut v = Vector::new();
            v.put_tile(A_ROW as usize, &tile(a, rows, i, j));
            match (operands, b) {
                (Operands::Binary, Some(b)) => v.put_tile(B_ROW as usize, &tile(b, rows, i, j)),
                (Operands::Ternary, Some(b)) => {
                    v.put_tile(B_ROW as usize, &tile(b, rows, i, j));
                    let c = c.expect("a ternary op's third operand");
                    v.put_tile(super::kernel::C_ROW as usize, &tile(c, rows, i, j));
                }
                (Operands::RowBroadcast, Some(b)) => {
                    let t = tile(b, 1, 0, j);
                    for r in 0..4 {
                        v.dst[(B_ROW + r) as usize] = std::array::from_fn(|c| t[c]);
                        v.dst[(B_ROW + 4 + r) as usize] = std::array::from_fn(|c| t[256 + c]);
                    }
                }
                (Operands::ColBroadcast, Some(b)) => {
                    // As the mover reads it: row `r`'s value in column 0, the
                    // other columns whatever the slot held (NaN here).
                    let mut t = vec![0x7fc0_beefu32; 1024];
                    for r in 0..32 {
                        let gr = 32 * i + r;
                        t[face_index(r, 0)] = if gr < rows { b[gr].to_bits() } else { 0 };
                    }
                    v.put_tile(B_ROW as usize, &t);
                }
                (Operands::Unary, _) => {}
                _ => panic!("kind {kind:#x} takes a second operand"),
            }
            v.run(&math)
                .unwrap_or_else(|e| panic!("kind {kind:#x}: {e}"));
            let t = v.tile(OUT_ROW as usize);
            for r in 0..32 {
                for c in 0..32 {
                    let (gr, gc) = (32 * i + r, 32 * j + c);
                    if gr < rows && gc < cols {
                        out[gr * cols + gc] = f32::from_bits(t[face_index(r, c)]);
                    }
                }
            }
        }
    }
    out
}
