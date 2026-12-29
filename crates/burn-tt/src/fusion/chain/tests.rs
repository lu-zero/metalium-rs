//! Which operation lists each chain matches, and which near misses it leaves alone.

use super::*;
use burn_backend::Shape;

fn t(id: u64, status: TensorStatus, dtype: DType) -> TensorIr {
    TensorIr {
        id: TensorId::new(id),
        shape: Shape::from(vec![2, 3]),
        status,
        dtype,
    }
}
const RW: TensorStatus = TensorStatus::ReadWrite;
const RO: TensorStatus = TensorStatus::ReadOnly;
const NEW: TensorStatus = TensorStatus::NotInit;
const F32: DType = DType::F32;

fn cast(input: TensorIr, out: TensorIr) -> OperationIr {
    OperationIr::BaseFloat(BaseOperationIr::Cast(CastOpIr { input, out }))
}
fn scalar(add: bool, lhs: TensorIr, id: u64, out: TensorIr) -> OperationIr {
    let op = ScalarOpIr {
        lhs,
        rhs: ScalarIr::UInt(id),
        out,
    };
    OperationIr::NumericFloat(
        F32,
        if add {
            NumericOperationIr::AddScalar(op)
        } else {
            NumericOperationIr::MulScalar(op)
        },
    )
}
fn unary(log: bool, input: TensorIr, out: TensorIr) -> OperationIr {
    let op = UnaryOpIr { input, out };
    OperationIr::Float(
        F32,
        if log {
            FloatOperationIr::Log(op)
        } else {
            FloatOperationIr::Exp(op)
        },
    )
}
fn mul(lhs: TensorIr, rhs: TensorIr, out: TensorIr) -> OperationIr {
    OperationIr::NumericFloat(F32, NumericOperationIr::Mul(BinaryOpIr { lhs, rhs, out }))
}

/// Burn's default sigmoid of tensor 1 (read `x_status`) as burn-fusion records it, ending
/// in tensor 18; `keep` leaves one intermediate (`exp(-x)`, tensor 12) read-only.
fn sigmoid(x_status: TensorStatus, dtype: DType, keep: bool) -> Vec<OperationIr> {
    let mid = |id| t(id, if keep && id == 12 { RO } else { RW }, F32);
    vec![
        cast(t(1, x_status, dtype), t(10, NEW, F32)),
        scalar(false, mid(10), 0, t(11, NEW, F32)),
        unary(false, mid(11), t(12, NEW, F32)),
        scalar(true, mid(12), 1, t(13, NEW, F32)),
        unary(true, mid(13), t(14, NEW, F32)),
        scalar(false, mid(14), 2, t(15, NEW, F32)),
        unary(false, mid(15), t(16, NEW, F32)),
        cast(mid(16), t(18, NEW, dtype)),
    ]
}

fn run(ops: &[OperationIr]) -> ChainFuser {
    let mut f = ChainFuser::new(&SILU_MUL);
    for op in ops {
        f.fuse(op);
    }
    f
}

#[test]
fn burns_sigmoid_matches_with_its_scalars() {
    let f = run(&sigmoid(RW, F32, false));
    assert!(f.properties().ready);
    assert_eq!(f.len(), 8);
    let m = f.best.clone().unwrap();
    assert_eq!(m.kind, ChainKind::Sigmoid);
    assert_eq!(m.inputs[0].id, TensorId::new(1));
    assert_eq!(m.out.id, TensorId::new(18));
    assert_eq!(
        m.scalars,
        vec![
            (ScalarRef::Id(0), Expect::Exact(-1.0)),
            (ScalarRef::Id(1), Expect::Exact(1.0)),
            (ScalarRef::Id(2), Expect::Exact(-1.0)),
        ]
    );
    // A BF16 input: the casts are to F32 and back.
    assert!(run(&sigmoid(RW, DType::BF16, false)).properties().ready);
}

#[test]
fn silu_mul_is_the_longest_end_and_a_later_op_is_ignored() {
    let mut ops = sigmoid(RO, F32, false);
    ops.push(mul(t(1, RW, F32), t(18, RW, F32), t(19, NEW, F32)));
    let f = run(&ops);
    assert_eq!(f.best.as_ref().unwrap().kind, ChainKind::Silu);
    assert!(f.status() == FuserStatus::Open);
    ops.push(mul(t(19, RW, F32), t(2, RO, F32), t(20, NEW, F32)));
    ops.push(unary(false, t(20, RW, F32), t(21, NEW, F32)));
    let f = run(&ops);
    let m = f.best.clone().unwrap();
    assert_eq!((m.kind, m.num_ops), (ChainKind::SiluMul, 10));
    assert_eq!(
        m.inputs.iter().map(|t| t.id.value()).collect::<Vec<_>>(),
        [1, 2]
    );
    // `x` as last read: the match consumes it.
    assert_eq!(m.inputs[0].status, RW);
    assert!(f.status() == FuserStatus::Closed);
}

/// RoPE's `x cos + rotate(x) sin` after its `cat`: `Mul(x, cos)`, `Mul(rotated, sin)`,
/// `Add(first, second)` is `MulAdd` over the four inputs in that order. A product read
/// again later, or the sum's operands the other way round, is not.
#[test]
fn a_sum_of_two_products_is_mul_add() {
    let add = |lhs, rhs, out| {
        OperationIr::NumericFloat(F32, NumericOperationIr::Add(BinaryOpIr { lhs, rhs, out }))
    };
    let fuse = |ops: &[OperationIr]| {
        let mut f = ChainFuser::new(&MUL_ADD);
        for op in ops {
            f.fuse(op);
        }
        f
    };
    let rope = |first: TensorStatus, swap: bool| {
        let (l, r) = (t(10, first, F32), t(11, RW, F32));
        vec![
            mul(t(1, RW, F32), t(2, RO, F32), t(10, NEW, F32)),
            mul(t(3, RW, F32), t(4, RO, F32), t(11, NEW, F32)),
            if swap {
                add(r, l, t(12, NEW, F32))
            } else {
                add(l, r, t(12, NEW, F32))
            },
        ]
    };
    let f = fuse(&rope(RW, false));
    let m = f.best.clone().unwrap();
    assert_eq!((m.kind, m.num_ops), (ChainKind::MulAdd, 3));
    assert_eq!(
        m.inputs.iter().map(|t| t.id.value()).collect::<Vec<_>>(),
        [1, 2, 3, 4]
    );
    assert_eq!(m.out.id, TensorId::new(12));
    assert!(
        fuse(&rope(RO, false)).best.is_none(),
        "the first product read again"
    );
    assert!(
        fuse(&rope(RW, true)).best.is_none(),
        "the sum the other way round"
    );
}

#[test]
fn an_intermediate_read_after_the_chain_is_not_fused() {
    let f = run(&sigmoid(RW, F32, true));
    assert!(!f.properties().ready);
    // Unless it is dropped inside the chain.
    let mut ops = sigmoid(RW, F32, true);
    ops.insert(4, OperationIr::Drop(t(12, RW, F32)));
    let f = run(&ops);
    let m = f.best.clone().unwrap();
    assert_eq!((m.num_ops, m.drops.clone()), (9, vec![4]));
}

#[test]
fn a_silu_whose_sigmoid_is_kept_fuses_only_the_sigmoid() {
    let mut ops = sigmoid(RO, F32, false);
    ops.push(mul(t(1, RW, F32), t(18, RO, F32), t(19, NEW, F32)));
    let f = run(&ops);
    assert_eq!(f.best.as_ref().unwrap().kind, ChainKind::Sigmoid);
    assert_eq!(f.len(), 8);
}

#[test]
fn near_misses_are_not_matched() {
    // No casts: a chain written through the tensor API.
    assert!(!run(&sigmoid(RW, F32, false)[1..7]).properties().ready);
    // A step reading something other than the chain.
    let mut ops = sigmoid(RW, F32, false);
    ops[4] = unary(true, t(12, RW, F32), t(14, NEW, F32));
    assert!(!run(&ops).properties().ready);
    // The swapped `silu(x)` operand order and a `Mul` by another tensor.
    for wrong in [
        mul(t(18, RW, F32), t(1, RW, F32), t(19, NEW, F32)),
        mul(t(3, RW, F32), t(18, RW, F32), t(19, NEW, F32)),
    ] {
        let mut ops = sigmoid(RO, F32, false);
        ops.push(wrong);
        assert_eq!(run(&ops).best.unwrap().kind, ChainKind::Sigmoid);
    }
    // `up * silu(x)`.
    let mut ops = sigmoid(RO, F32, false);
    ops.push(mul(t(1, RW, F32), t(18, RW, F32), t(19, NEW, F32)));
    ops.push(mul(t(2, RO, F32), t(19, RW, F32), t(20, NEW, F32)));
    assert_eq!(run(&ops).best.unwrap().kind, ChainKind::Silu);
    // A drop of an unrelated tensor ends the match where it is.
    let mut ops = sigmoid(RW, F32, false);
    ops.insert(3, OperationIr::Drop(t(7, RW, F32)));
    assert!(!run(&ops).properties().ready);
}

/// Attention's scaled softmax of tensor 1 as burn-fusion records it, ending in tensor 7:
/// `mul_scalar`, `max_dim`, the subtraction (of `sub_lhs`, the product unless a near miss),
/// `exp`, `sum_dim` and the division; `product_last` is the product's status at the
/// subtraction (read again later, it is not `ReadWrite`).
fn scaled_softmax_ops(sub_lhs: u64, product_last: TensorStatus) -> Vec<OperationIr> {
    let numeric = |op| OperationIr::NumericFloat(F32, op);
    let reduce = |input, out| ReduceDimOpIr {
        input,
        out,
        axis: 1,
        accumulator_len: 1,
    };
    let binary = |lhs, rhs, out| BinaryOpIr { lhs, rhs, out };
    let lhs_status = if sub_lhs == 2 { product_last } else { RO };
    vec![
        scalar(false, t(1, RW, F32), 0, t(2, NEW, F32)),
        numeric(NumericOperationIr::MaxDim(reduce(
            t(2, RO, F32),
            t(3, NEW, F32),
        ))),
        numeric(NumericOperationIr::Sub(binary(
            t(sub_lhs, lhs_status, F32),
            t(3, RW, F32),
            t(4, NEW, F32),
        ))),
        unary(false, t(4, RW, F32), t(5, NEW, F32)),
        numeric(NumericOperationIr::SumDim(reduce(
            t(5, RO, F32),
            t(6, NEW, F32),
        ))),
        numeric(NumericOperationIr::Div(binary(
            t(5, RW, F32),
            t(6, RW, F32),
            t(7, NEW, F32),
        ))),
    ]
}

fn run_pattern(pattern: &'static Pattern, ops: &[OperationIr]) -> ChainFuser {
    let mut f = ChainFuser::new(pattern);
    for op in ops {
        f.fuse(op);
    }
    f
}

/// The scaled softmax is one match with its scale bound, and outscores
/// [`SOFTMAX`], which passes over the product as its lead; a subtraction of the unscaled
/// input, or a product read after the chain, is not the pattern.
#[test]
fn a_scaled_softmax_takes_its_product() {
    let ops = scaled_softmax_ops(2, RW);
    let f = run_pattern(&SCALED_SOFTMAX, &ops);
    let m = f.best.clone().expect("a match");
    assert_eq!((m.kind, m.lead, m.num_ops), (ChainKind::Softmax, 0, 6));
    assert_eq!(m.scalars, vec![(ScalarRef::Id(0), Expect::Bind)]);
    assert_eq!(
        m.inputs.iter().map(|t| t.id).collect::<Vec<_>>(),
        vec![TensorId::new(1)]
    );
    assert_eq!(m.out.id, TensorId::new(7));
    let plain = run_pattern(&SOFTMAX, &ops);
    let p = plain
        .best
        .clone()
        .expect("the plain softmax after its lead");
    assert_eq!((p.lead, p.num_ops), (1, 6));
    assert!(f.properties().score > plain.properties().score);
    assert_eq!((f.properties().score, plain.properties().score), (60, 50));
    // Near misses.
    assert!(
        !run_pattern(&SCALED_SOFTMAX, &scaled_softmax_ops(1, RW))
            .properties()
            .ready
    );
    assert!(
        !run_pattern(&SCALED_SOFTMAX, &scaled_softmax_ops(2, RO))
            .properties()
            .ready
    );
}

/// A chain one operation into its block (a residual `Add` whose sum it reads): the `Add`
/// runs first, as itself, and only the chain scores. Past [`MAX_LEAD`], or after any other
/// operation, nothing matches.
#[test]
fn a_chain_may_begin_a_few_operations_in() {
    let add = |out: u64| {
        OperationIr::NumericFloat(
            F32,
            NumericOperationIr::Add(BinaryOpIr {
                lhs: t(30, RW, F32),
                rhs: t(31, RW, F32),
                out: t(out, NEW, F32),
            }),
        )
    };
    let mut ops = vec![add(1)];
    ops.extend(sigmoid(RW, F32, false));
    let f = run(&ops);
    let m = f.best.clone().unwrap();
    assert_eq!((m.kind, m.lead, m.num_ops), (ChainKind::Sigmoid, 1, 9));
    assert_eq!(f.properties().score, 80);
    let mut ops: Vec<_> = (40..41 + MAX_LEAD as u64).map(add).collect();
    ops.extend(sigmoid(RW, F32, false));
    assert!(!run(&ops).properties().ready);
    // Nor after an operation no other fuser stays open on: the block ends there today, and
    // must, so that the next operation begins one (a matmul's bias `Add` for `add_relu`).
    let mut ops = vec![unary(false, t(30, RW, F32), t(1, NEW, F32))];
    ops.extend(sigmoid(RW, F32, false));
    let f = run(&ops);
    assert!(!f.properties().ready && f.status() == FuserStatus::Closed);
}

/// Inkling's L2 clip of tensor 1 as burn-fusion records it (`clamp_max` as `GreaterElem` and
/// `MaskFill`), ending in tensor 29; `x_last` is `x`'s status at the product.
fn l2_clip(x_last: TensorStatus) -> Vec<OperationIr> {
    let numeric = |op| OperationIr::NumericFloat(F32, op);
    let float = |op| OperationIr::Float(F32, op);
    let bool8 = DType::Bool(burn_backend::BoolStore::Native);
    vec![
        mul(t(1, RO, F32), t(1, RO, F32), t(20, NEW, F32)),
        numeric(NumericOperationIr::SumDim(ReduceDimOpIr {
            input: t(20, RW, F32),
            out: t(21, NEW, F32),
            axis: 1,
            accumulator_len: 1,
        })),
        float(FloatOperationIr::Sqrt(UnaryOpIr {
            input: t(21, RW, F32),
            out: t(22, NEW, F32),
        })),
        scalar(true, t(22, RW, F32), 0, t(23, NEW, F32)),
        float(FloatOperationIr::Recip(UnaryOpIr {
            input: t(23, RW, F32),
            out: t(24, NEW, F32),
        })),
        scalar(false, t(24, RW, F32), 1, t(25, NEW, F32)),
        numeric(NumericOperationIr::GreaterElem(ScalarOpIr {
            lhs: t(25, RO, F32),
            rhs: ScalarIr::UInt(2),
            out: t(26, NEW, bool8),
        })),
        OperationIr::BaseFloat(BaseOperationIr::MaskFill(MaskFillOpIr {
            tensor: t(25, RW, F32),
            mask: t(26, RW, bool8),
            value: ScalarIr::UInt(3),
            out: t(27, NEW, F32),
        })),
        mul(t(1, x_last, F32), t(27, RW, F32), t(29, NEW, F32)),
    ]
}

/// An L2 clip is one match over `x`, its four scalars bound in order (`eps`, the threshold,
/// the comparison's bound and the fill's); a sum over another axis, a factor read again, or
/// the fill on another tensor is not.
#[test]
fn an_l2_clip_is_one_match() {
    let fuse = |ops: &[OperationIr]| {
        let mut f = ChainFuser::new(&L2_CLIP);
        for op in ops {
            f.fuse(op);
        }
        f
    };
    let f = fuse(&l2_clip(RW));
    let m = f.best.clone().unwrap();
    assert_eq!((m.kind, m.num_ops), (ChainKind::L2Clip, 9));
    assert_eq!(
        m.inputs.iter().map(|t| t.id.value()).collect::<Vec<_>>(),
        [1]
    );
    assert_eq!(m.inputs[0].status, RW, "`x` as last read");
    assert_eq!(m.out.id, TensorId::new(29));
    assert_eq!(
        m.scalars.iter().map(|(_, e)| *e).collect::<Vec<_>>(),
        [Expect::Bind; 4]
    );
    let bind = |v: [f64; 4]| m.bind(|id| v.get(id as usize).map(|v| ScalarIr::Float(*v)));
    assert_eq!(bind([1e-6, 8.0, 1.0, 1.0]), Some(vec![1e-6, 8.0, 1.0, 1.0]));
    // Kept: `x` read again after the clip.
    assert!(fuse(&l2_clip(RO)).properties().ready);

    let mut ops = l2_clip(RW);
    if let OperationIr::NumericFloat(_, NumericOperationIr::SumDim(r)) = &mut ops[1] {
        r.axis = 0;
    }
    assert!(fuse(&ops).best.is_none(), "a sum over the first axis");
    let mut ops = l2_clip(RW);
    if let OperationIr::BaseFloat(BaseOperationIr::MaskFill(m)) = &mut ops[7] {
        m.tensor.status = RO;
    }
    assert!(fuse(&ops).best.is_none(), "the factor read again");
    let mut ops = l2_clip(RW);
    if let OperationIr::BaseFloat(BaseOperationIr::MaskFill(m)) = &mut ops[7] {
        m.tensor = t(24, RW, F32);
    }
    assert!(fuse(&ops).best.is_none(), "the fill on the reciprocal");
    assert!(fuse(&l2_clip(RW)[..8]).best.is_none(), "no product");
}

#[test]
fn exact_scalars_are_checked_at_binding() {
    let m = run(&sigmoid(RW, F32, false)).best.unwrap();
    let bind = |v: [f64; 3]| m.bind(|id| v.get(id as usize).map(|v| ScalarIr::Float(*v)));
    assert_eq!(bind([-1.0, 1.0, -1.0]), Some(vec![]));
    assert_eq!(bind([-1.0, 2.0, -1.0]), None);
    assert_eq!(bind([-1.0, 1.0, -1.0 - f64::EPSILON]), None);
    assert_eq!(m.bind(|_| None), None);
    assert_eq!(m.bind(|_| Some(ScalarIr::Int(-1))), None);
}
