//! Products whose rows are routed one by one to an expert's matrix.

use super::*;

/// The most rows one [`matmul_routed`] takes at once with `b` as its weight:
/// `tt_kernels::tensor::ROUTED_ROWS_MAX` (one tile row), or on two cards 16
/// (`tt_kernels::tensor::DENSE_ROWS_MAX`: `down`'s halves of the rows cross in their dense form).
pub fn routed_rows_max<B: burn_backend::Backend, const D: usize>(
    b: &burn_tensor::Tensor<B, D>,
) -> usize {
    match crate::tp::cards_of(b) {
        0 | 1 => tt_kernels::tensor::ROUTED_ROWS_MAX,
        _ => tt_kernels::tensor::DENSE_ROWS_MAX,
    }
}

/// A routed product on the card as one op (`Session::matmul_routed`; `docs/guide/mixture-of-experts.md`):
/// `a` (one row, F32) against the blocks of the whole matrix `b` (`block` tiles each, columns or
/// rows, `mode`) that row `row` of `ids` (I32) names, its first `k` -- a mixture-of-experts
/// layer's `gate`/`up` (`[1, k block 32]`) or `down` (`[1, N]`), reading only the chosen experts'
/// weights, inside a trace. Bit for bit the dense product over the chosen blocks (the unchosen
/// ones adding exact zeros). `None` on another backend or a shape it does not take, for the caller
/// to compose.
///
/// `a` of `t` rows (at most `tt_kernels::tensor::ROUTED_ROWS_MAX`, a prompt chunk's or a batch's
/// tokens): row `i` of the `[t, n]` result is row `i` of `a` against the blocks of `ids`' row
/// `row + i`, bit for bit the one-row product of that row, in one op
/// (`docs/guide/mixture-of-experts.md`). On two cards with the experts dealt by expert,
/// `down`'s halves of the `t` rows cross as one exchange.
pub fn matmul_routed<B: burn_backend::Backend>(
    a: &burn_tensor::Tensor<B, 2>,
    b: &burn_tensor::Tensor<B, 2>,
    ids: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    [row, k]: [usize; 2],
    block: usize,
    mode: tt_kernels::tensor::Routed,
) -> Option<burn_tensor::Tensor<B, 2>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([ar, ac], [br, bc], [ir, ic]) = (a.dims(), b.dims(), ids.dims());
    let fits = (1..=tt_kernels::tensor::ROUTED_ROWS_MAX).contains(&ar)
        && row + ar <= ir
        && (1..=ic.min(32)).contains(&k)
        && block > 0
        && match mode {
            tt_kernels::tensor::Routed::Columns => br == ac && bc % (32 * block) == 0,
            tt_kernels::tensor::Routed::Rows => ac == k * block * 32 && br % (32 * block) == 0,
        };
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() && a.dtype() == DType::F32 && fits {
        let n = match mode {
            tt_kernels::tensor::Routed::Columns => k * block * 32,
            tt_kernels::tensor::Routed::Rows => bc,
        };
        let a: Tensor<crate::Tt, 2> = cast(a.clone())?;
        let b: Tensor<crate::Tt, 2> = cast(b.clone())?;
        let ids: Tensor<crate::Tt, 2, Int> = cast(ids.clone())?;
        let (TensorPrimitive::Float(fa), TensorPrimitive::Float(fb)) =
            (a.into_primitive(), b.into_primitive())
        else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:matmul_routed",
            vec![fa, fb, ids.into_primitive()],
            &[(burn_backend::Shape::new([ar, n]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([a, b, ids], [out]) = desc.as_fixed::<3, 1>();
                let f =
                    |t| Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(t));
                let (a, b) = (
                    f(h.get_float_tensor::<crate::TtBackend>(a)),
                    f(h.get_float_tensor::<crate::TtBackend>(b)),
                );
                let ids = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(ids),
                );
                let y = matmul_routed(&a, &b, &ids, [row, k], block, mode)
                    .expect("a routed product the stream took");
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float product")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        return cast(Tensor::<crate::Tt, 2>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() || a.dtype() != DType::F32 {
        return None;
    }
    if !fits {
        return None;
    }
    let a: Tensor<crate::TtBackend, 2> = cast(a.clone())?;
    let b: Tensor<crate::TtBackend, 2> = cast(b.clone())?;
    let ids: Tensor<crate::TtBackend, 2, Int> = cast(ids.clone())?;
    let (TensorPrimitive::Float(ta), TensorPrimitive::Float(tb)) =
        (a.into_primitive(), b.into_primitive())
    else {
        return None;
    };
    let ti = ids.into_primitive();
    if !crate::server::supports_dram(ta.device) {
        return None;
    }
    let device = ta.device;
    let _op = crate::report::enter("matmul_routed", true);
    let (da, db, di) = (plain_dram(&ta), tb.to_dram(), plain_dram(&ti));
    if db.transposed {
        return None;
    }
    let (id, dims) = crate::server::matmul_routed(
        device,
        da.buffer.id,
        db.buffer.id,
        di.buffer.id,
        [row, k],
        block,
        mode,
    );
    crate::report::made(true);
    let out = device_result(device, id, dims);
    cast(Tensor::<crate::TtBackend, 2>::from_primitive(
        TensorPrimitive::Float(out),
    ))
}

/// [`matmul_routed`] of one `a` against two matrices of one shape (a mixture-of-experts layer's
/// `gate` and `up`) as **one joined op** (`Session::matmul_routed_many`;
/// `docs/guide/mixture-of-experts.md`): `a` packed once, each product's jobs its own, so each
/// result is bit for bit [`matmul_routed`]'s alone; the two share one launch and one barrier. On
/// two cards with the experts dealt by expert, each card runs its half of both as one op, its ids
/// remapped once. `None` where [`matmul_routed`] would be, or the matrices differ in shape.
pub fn matmul_routed_pair<B: burn_backend::Backend>(
    a: &burn_tensor::Tensor<B, 2>,
    b0: &burn_tensor::Tensor<B, 2>,
    b1: &burn_tensor::Tensor<B, 2>,
    ids: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    [row, k]: [usize; 2],
    block: usize,
    mode: tt_kernels::tensor::Routed,
) -> Option<[burn_tensor::Tensor<B, 2>; 2]> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([ar, ac], [br, bc], [ir, ic]) = (a.dims(), b0.dims(), ids.dims());
    let fits = b1.dims() == [br, bc]
        && b0.dtype() == b1.dtype()
        && (1..=tt_kernels::tensor::ROUTED_ROWS_MAX).contains(&ar)
        && row + ar <= ir
        && (1..=ic.min(32)).contains(&k)
        && block > 0
        && match mode {
            tt_kernels::tensor::Routed::Columns => br == ac && bc % (32 * block) == 0,
            tt_kernels::tensor::Routed::Rows => ac == k * block * 32 && br % (32 * block) == 0,
        };
    // In `Tt`'s fusion stream: one custom op of two outputs, run on `TtBackend` where the stream
    // reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() && a.dtype() == DType::F32 && fits {
        let n = match mode {
            tt_kernels::tensor::Routed::Columns => k * block * 32,
            tt_kernels::tensor::Routed::Rows => bc,
        };
        let a: Tensor<crate::Tt, 2> = cast(a.clone())?;
        let b0: Tensor<crate::Tt, 2> = cast(b0.clone())?;
        let b1: Tensor<crate::Tt, 2> = cast(b1.clone())?;
        let ids: Tensor<crate::Tt, 2, Int> = cast(ids.clone())?;
        let (TensorPrimitive::Float(fa), TensorPrimitive::Float(f0), TensorPrimitive::Float(f1)) =
            (a.into_primitive(), b0.into_primitive(), b1.into_primitive())
        else {
            return None;
        };
        let shape = (burn_backend::Shape::new([ar, n]), DType::F32);
        let outs = crate::fusion::custom::register(
            "burn-tt:matmul_routed_pair",
            vec![fa, f0, f1, ids.into_primitive()],
            &[shape.clone(), shape],
            std::sync::Arc::new(move |desc, h| {
                let ([a, b0, b1, ids], [o0, o1]) = desc.as_fixed::<4, 2>();
                let f =
                    |t| Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(t));
                let (a, b0, b1) = (
                    f(h.get_float_tensor::<crate::TtBackend>(a)),
                    f(h.get_float_tensor::<crate::TtBackend>(b0)),
                    f(h.get_float_tensor::<crate::TtBackend>(b1)),
                );
                let ids = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(ids),
                );
                let [y0, y1] = matmul_routed_pair(&a, &b0, &b1, &ids, [row, k], block, mode)
                    .expect("a joined routed product the stream took");
                for (y, o) in [(y0, o0), (y1, o1)] {
                    let TensorPrimitive::Float(y) = y.into_primitive() else {
                        unreachable!("a float product")
                    };
                    h.register_float_tensor::<crate::TtBackend>(&o.id, y);
                }
            }),
        );
        let mut outs = outs.into_iter();
        let (o0, o1) = (outs.next()?, outs.next()?);
        let g = |o| Tensor::<crate::Tt, 2>::from_primitive(TensorPrimitive::Float(o));
        return cast([g(o0), g(o1)]);
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() || a.dtype() != DType::F32 {
        return None;
    }
    if !fits {
        return None;
    }
    let a: Tensor<crate::TtBackend, 2> = cast(a.clone())?;
    let b0: Tensor<crate::TtBackend, 2> = cast(b0.clone())?;
    let b1: Tensor<crate::TtBackend, 2> = cast(b1.clone())?;
    let ids: Tensor<crate::TtBackend, 2, Int> = cast(ids.clone())?;
    let (TensorPrimitive::Float(ta), TensorPrimitive::Float(t0), TensorPrimitive::Float(t1)) =
        (a.into_primitive(), b0.into_primitive(), b1.into_primitive())
    else {
        return None;
    };
    let ti = ids.into_primitive();
    if !crate::server::supports_dram(ta.device) {
        return None;
    }
    let device = ta.device;
    let _op = crate::report::enter("matmul_routed", true);
    let (da, d0, d1, di) = (plain_dram(&ta), t0.to_dram(), t1.to_dram(), plain_dram(&ti));
    if d0.transposed || d1.transposed {
        return None;
    }
    let made = crate::server::matmul_routed_many(
        device,
        da.buffer.id,
        vec![d0.buffer.id, d1.buffer.id],
        di.buffer.id,
        [row, k],
        block,
        mode,
    );
    crate::report::made(true);
    let mut outs = made.into_iter().map(|(id, dims)| {
        Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(device_result(
            device, id, dims,
        )))
    });
    let (y0, y1) = (outs.next()?, outs.next()?);
    cast([y0, y1])
}
