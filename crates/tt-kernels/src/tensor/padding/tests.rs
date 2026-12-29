//! What ops declare of their padding, and its fill.

use tt_isa::dm::{fill, op, TILE_DATA};
use tt_isa::dram::Dram;

use super::{MatmulPadding, OpPadding, Pad, PadNeed, SumRows};
use crate::kind;
use crate::tensor::alloc::DramAlloc;
use crate::tensor::eltwise::Eltwise;
use crate::tensor::tests::{stream, DRAMS};
use crate::tensor::DramTensor;

/// Every padding claim of an SFPU kind (`Eltwise::zero_at_zero`) holds
/// for its program: zero `A` (either sign), and the other operands zero
/// where the claim takes them zero and anything (a value, `±inf`, NaN)
/// where not, by the interpreter.
#[test]
fn every_zero_at_zero_claim_holds_for_the_program() {
    use crate::sfpu::kernel::Operands;
    use crate::sfpu::ops::{elems, operands, reference_op, Broadcast};
    use crate::tensor::Elem;
    let scalars = [0.0, 1.0, -1.0, 2.0, 0.5, -0.0, f32::NAN];
    let floats = [1.0, -2.0, f32::INFINITY, f32::NAN];
    let mut checked = 0;
    for kind in 0x100..0x140 {
        let Some(ops) = operands(kind) else { continue };
        let n = match ops {
            Operands::Unary => 1,
            Operands::Ternary => 3,
            _ => 2,
        };
        let sig = elems(kind);
        let others = |i: usize| -> Vec<f32> {
            match sig.inputs.get(i) {
                Some(Elem::F32) | None => floats.to_vec(),
                Some(Elem::Bool) => vec![f32::from_bits(1)],
                Some(Elem::I32) => [1, u32::MAX, 0x8000_0000].map(f32::from_bits).to_vec(),
                Some(Elem::Packed(_)) => {
                    unreachable!("no element-wise kind takes a packed weight")
                }
            }
        };
        for s in scalars {
            for s2 in scalars {
                let e = Eltwise {
                    kind,
                    scalar: s,
                    scalar2: s2,
                };
                for (bz, cz) in [(true, true), (false, true), (true, false), (false, false)] {
                    if (n < 2 && !bz) || (n < 3 && !cz) || !e.zero_at_zero(kind, bz, cz) {
                        continue;
                    }
                    let bs = if bz { vec![0.0] } else { others(1) };
                    let cs = if cz { vec![0.0] } else { others(2) };
                    for a in [0.0f32, -0.0] {
                        for &b in &bs {
                            for &c in &cs {
                                let t = [vec![a; 1024], vec![b; 1024], vec![c; 1024]];
                                let ins: Vec<&[f32]> = t[..n].iter().map(|v| &v[..]).collect();
                                let out =
                                    reference_op(kind, [s, s2], Broadcast::None, &ins, 32, 32);
                                assert!(
                                    out[0].to_bits() & 0x7fff_ffff == 0,
                                    "{kind:#x} ({s}, {s2}) of {a}, {b}, {c}: {}",
                                    out[0]
                                );
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 100, "{checked}");
}

/// A fill touches exactly the edge tiles, each once, with the valid region
/// of the tile it is: the corner both edges', the rest one edge's.
#[test]
fn fill_pad_touches_each_edge_tile_once() {
    use std::collections::BTreeMap;
    for mask in DRAMS {
        let dram = Dram::from_usable_mask(mask);
        for [r, c] in [[37, 70], [64, 70], [37, 64], [64, 64], [1, 1], [500, 33]] {
            for units in [1, 3, 8] {
                let mut a = DramAlloc::new(&dram);
                let t = DramTensor::alloc(&mut a, r, c).unwrap();
                let [rt, ct] = t.grid();
                let mut want = BTreeMap::new();
                for i in 0..rt {
                    for j in 0..ct {
                        let vr = if i == rt - 1 { r % 32 } else { 0 };
                        let vc = if j == ct - 1 { c % 32 } else { 0 };
                        if vr != 0 || vc != 0 {
                            let s = t.tile(i, j);
                            let key = (s.channel().index() as u32, s.offset() as u32);
                            want.insert(
                                key,
                                fill::param(
                                    if vr == 0 { 32 } else { vr as u32 },
                                    if vc == 0 { 32 } else { vc as u32 },
                                ),
                            );
                        }
                    }
                }
                let jobs = super::fill_pad(&t, f32::NEG_INFINITY, units).unwrap();
                let mut got = BTreeMap::new();
                for job in &jobs {
                    // B reads and fills a batch's tiles; NC writes each back
                    // from its slot, after the batch's credit.
                    let e: Vec<_> = stream(job).into_iter().map(Result::unwrap).collect();
                    let mut filled = BTreeMap::new();
                    for w in e.split(|x| x[0] == op::WAIT) {
                        let reads: Vec<_> = w
                            .iter()
                            .filter(|x| x[0] == op::READ || x[0] == op::FILL)
                            .collect();
                        for pair in reads.chunks(2) {
                            let (rd, cp) = (pair[0], pair[1]);
                            assert_eq!((rd[0], cp[0]), (op::READ, op::FILL));
                            assert_eq!(cp[1], f32::NEG_INFINITY.to_bits());
                            assert_eq!(cp[3], rd[4], "in its slot");
                            assert!(got.insert((rd[1], rd[3]), cp[2]).is_none(), "twice");
                            filled.insert(rd[4] + TILE_DATA as u32, (rd[1], rd[3]));
                        }
                        for wr in w.iter().filter(|x| x[0] == op::WRITE) {
                            let (ch, off) = filled[&wr[4]];
                            assert_eq!((wr[1], wr[3]), (ch, off + TILE_DATA as u32));
                        }
                    }
                }
                assert_eq!(got, want, "[{r}, {c}] {mask:#x} {units}");
                assert!(jobs.len() <= units.max(1) || want.len() > 192 * units);
            }
        }
    }
}

/// The pad an op leaves, from its algebra.
#[test]
fn ops_declare_the_padding_they_leave() {
    let dram = Dram::from_usable_mask(0xFF);
    let mut a = DramAlloc::new(&dram);
    let zero = DramTensor::alloc(&mut a, 37, 70).unwrap();
    zero.set_pad(Pad::Zero);
    let undef = DramTensor::alloc(&mut a, 37, 70).unwrap();
    let row = DramTensor::alloc(&mut a, 1, 70).unwrap();
    row.set_pad(Pad::Zero);
    let whole = DramTensor::alloc(&mut a, 64, 64).unwrap();
    assert_eq!(
        whole.pad(),
        Pad::Zero,
        "no ragged edge, nothing to be wrong"
    );
    assert_eq!(undef.pad(), Pad::Undefined);
    let e = |kind, scalar| Eltwise {
        scalar2: 0.0,
        kind,
        scalar,
    };
    let p = |op: Eltwise, ins: &[&DramTensor]| op.produces(ins);
    assert_eq!(p(e(kind::ADD, 0.0), &[&zero, &zero]), Pad::Zero);
    assert_eq!(p(e(kind::ADD, 0.0), &[&zero, &undef]), Pad::Undefined);
    assert_eq!(p(e(kind::MUL_SCALAR, 3.0), &[&zero]), Pad::Zero);
    assert_eq!(
        p(e(kind::MUL_SCALAR, f32::INFINITY), &[&zero]),
        Pad::Undefined
    );
    assert_eq!(p(e(kind::MUL_SCALAR, f32::NAN), &[&zero]), Pad::Undefined);
    assert_eq!(p(e(kind::RELU_BACKWARD, 0.0), &[&undef, &zero]), Pad::Zero);
    assert_eq!(p(e(kind::ADD_ROW, 0.0), &[&zero, &row]), Pad::Undefined);
    assert_eq!(SumRows.produces(&[&undef]), Pad::Undefined);
    assert_eq!(SumRows.produces(&[&zero]), Pad::Zero);
    assert_eq!(SumRows.requires(0), PadNeed::Any);
    assert_eq!(MatmulPadding.requires(1), PadNeed::Zero);
    assert_eq!(super::fill_pad(&whole, 0.0, 4).unwrap().len(), 0);
}
