//! Top-k picks of a row, and a long row folded for them.

use super::*;

/// The indices of each row's `k` largest elements of `x` (`[rows, n]`, F32), **ascending**, as
/// `[rows, k]` I32, chosen on the card as one op (`Session::top_k_ids`): argmax's order (any NaN
/// above every number, `-0` and `+0` equal, of equal values the first), so they are a stable
/// descending sort's first `k`, sorted. A mixture-of-experts router's choice, which the routed
/// products read where it is (`docs/guide/mixture-of-experts.md`), and sampling's top-k over a vocabulary
/// (partials over units, then levels, then a choice). `None` on another backend or for `k` past
/// `tt_kernels::sfpu::topk::MAX_K`: the caller composes it (a descending sort's first `k`, sorted).
///
/// Burn's own `topk` gives values in descending order (`float_topk`), and `topk_with_indices` is a
/// sort's composition in Burn's tensor API, not a backend method; neither is this contract.
pub fn top_k_ids<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 2>,
    k: usize,
) -> Option<burn_tensor::Tensor<B, 2, burn_tensor::Int>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let [rows, n] = x.dims();
    let fits = (1..=tt_kernels::sfpu::topk::MAX_K).contains(&k) && k <= n;
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() && x.dtype() == DType::F32 && fits {
        let x: Tensor<crate::Tt, 2> = cast(x.clone())?;
        let TensorPrimitive::Float(fx) = x.into_primitive() else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:top_k_ids",
            vec![fx],
            &[(burn_backend::Shape::new([rows, k]), DType::I32)],
            std::sync::Arc::new(move |desc, h| {
                let ([x], [out]) = desc.as_fixed::<1, 1>();
                let x = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(x),
                ));
                let ids = top_k_ids(&x, k).expect("a top-k the stream took");
                h.register_int_tensor::<crate::TtBackend>(&out.id, ids.into_primitive());
            }),
        );
        return cast(Tensor::<crate::Tt, 2, Int>::from_primitive(
            out.into_iter().next()?,
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() || x.dtype() != DType::F32 {
        return None;
    }
    let x: Tensor<crate::TtBackend, 2> = cast(x.clone())?;
    let TensorPrimitive::Float(t) = x.into_primitive() else {
        return None;
    };
    if !fits || !t.is_stored_f32() || !crate::server::supports_dram(t.device) {
        return None;
    }
    let device = t.device;
    let _op = crate::report::enter("topk/ids", true);
    let d = plain_dram(&t);
    let (id, dims) = crate::server::top_k_ids(device, d.buffer.id, rows, k);
    crate::report::made(true);
    let ids = device_result_shaped(
        device,
        id,
        dims,
        burn_backend::Shape::new([rows, k]),
        DType::I32,
    );
    cast(Tensor::<crate::TtBackend, 2, Int>::from_primitive(ids))
}

/// The columns each row of `scores` (`[rows, cols]`, F32, each at least 0) leaves out when it keeps
/// its `k` best among its first `limits[r]` (`[rows, 1]`), of equals the earliest: `true` where a
/// column before the limit is left out (`Session::leave_out`, `tt_kernels::sfpu::choose`). Qwen4's
/// key groups (`tt_models::qwen4::qsa`), bit for bit the choice by a sort's `k`-th value, its
/// comparisons and a running count. `None` on another backend, for rows that are not whole tiles or
/// are wider than the op takes, or for `k` past 2,047: the caller composes it.
pub fn leave_out<B: burn_backend::Backend>(
    scores: &burn_tensor::Tensor<B, 2>,
    limits: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    k: usize,
) -> Option<burn_tensor::Tensor<B, 2, burn_tensor::Bool>> {
    use burn_tensor::{Bool, Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let [rows, cols] = scores.dims();
    let fits = cols % 32 == 0
        && cols > 0
        && tt_kernels::sfpu::choose::tiles(cols) <= tt_kernels::sfpu::choose::MAX_TILES
        && (1..2048).contains(&k)
        && limits.dims() == [rows, 1]
        && scores.dtype() == DType::F32
        && limits.dtype() == DType::I32;
    if !fits {
        return None;
    }
    let dtype = DType::Bool(burn_backend::BoolStore::Native);
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let x: Tensor<crate::Tt, 2> = cast(scores.clone())?;
        let l: Tensor<crate::Tt, 2, Int> = cast(limits.clone())?;
        let TensorPrimitive::Float(fx) = x.into_primitive() else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:leave_out",
            vec![fx, l.into_primitive()],
            &[(burn_backend::Shape::new([rows, cols]), dtype)],
            std::sync::Arc::new(move |desc, h| {
                let ([x, l], [out]) = desc.as_fixed::<2, 1>();
                let x = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(x),
                ));
                let l = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(l),
                );
                let y = leave_out(&x, &l, k).expect("a choice the stream took");
                h.register_bool_tensor::<crate::TtBackend>(&out.id, y.into_primitive());
            }),
        );
        return cast(Tensor::<crate::Tt, 2, Bool>::from_primitive(
            out.into_iter().next()?,
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let x: Tensor<crate::TtBackend, 2> = cast(scores.clone())?;
    let l: Tensor<crate::TtBackend, 2, Int> = cast(limits.clone())?;
    let TensorPrimitive::Float(tx) = x.into_primitive() else {
        return None;
    };
    let tl = l.into_primitive();
    if !tx.is_stored_f32() || tx.device != tl.device || !crate::server::supports_dram(tx.device) {
        return None;
    }
    let device = tx.device;
    let _op = crate::report::enter("leave_out", true);
    let (dx, dl) = (plain_dram(&tx), plain_dram(&tl));
    let (id, dims) = crate::server::leave_out(device, dx.buffer.id, dl.buffer.id, [rows, cols], k);
    drop((dx, dl));
    crate::report::made(true);
    let shape = burn_backend::Shape::new([rows, cols]);
    let out = device_result_shaped(device, id, dims, shape, dtype);
    cast(Tensor::<crate::TtBackend, 2, Bool>::from_primitive(out))
}

/// `x` (`[1, n]`, F32) laid out `[ceil(n / cols), cols]` row-major (`cols` a multiple of 32), the
/// positions past `n` `fill`, on the card as one op (`Session::fold_row`): a wide row's tiles, which
/// hold one row of 32 each, folded into tiles that hold 32, with host work a few entries a row
/// where a reshape (a repack) builds one an element and a `cat`'s padding more. A sampled token's
/// logits laid out for its cut-offs (`tt_models::generate::choose`: a 200,058-token row is 6,252
/// tiles, folded 224). Bit for bit `cat([x, fill...]).reshape(..)`. `None` on another backend or
/// for a row it does not take (not a stored F32 row), for the caller to compose.
pub fn fold_row<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 2>,
    cols: usize,
    fill: f32,
) -> Option<burn_tensor::Tensor<B, 2>> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let [one, n] = x.dims();
    if one != 1 || n == 0 || cols == 0 || cols % 32 != 0 || x.dtype() != DType::F32 {
        return None;
    }
    let rows = n.div_ceil(cols);
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let x: Tensor<crate::Tt, 2> = cast(x.clone())?;
        let TensorPrimitive::Float(fx) = x.into_primitive() else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:fold_row",
            vec![fx],
            &[(burn_backend::Shape::new([rows, cols]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([x], [out]) = desc.as_fixed::<1, 1>();
                let x = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(x),
                ));
                let folded = fold_row(&x, cols, fill).expect("a fold the stream took");
                h.register_float_tensor::<crate::TtBackend>(
                    &out.id,
                    folded.into_primitive().tensor(),
                );
            }),
        );
        return cast(Tensor::<crate::Tt, 2>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let x: Tensor<crate::TtBackend, 2> = cast(x.clone())?;
    let TensorPrimitive::Float(t) = x.into_primitive() else {
        return None;
    };
    if !t.is_stored_f32() || !crate::server::supports_dram(t.device) {
        return None;
    }
    let d = plain_dram(&t);
    if [d.buffer.rows, d.buffer.cols] != [1, n] {
        return None;
    }
    let device = t.device;
    let _op = crate::report::enter("fold_row", true);
    let (id, dims) = crate::server::fold_row(device, d.buffer.id, [rows, cols], fill.to_bits());
    crate::report::made(true);
    let out = device_result_shaped(
        device,
        id,
        dims,
        burn_backend::Shape::new([rows, cols]),
        DType::F32,
    );
    cast(Tensor::<crate::TtBackend, 2>::from_primitive(
        TensorPrimitive::Float(out),
    ))
}
