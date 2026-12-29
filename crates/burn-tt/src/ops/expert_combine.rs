//! The experts' combine: rows picked from a grouped product's dense rows, summed a
//! token at a time, and summed over the cards.

use super::*;

/// Each card's own partial `t` (a tensor local to each card: the grouped experts' combine on
/// experts dealt by expert) summed over the cards, card 0's first, replicated after. On one card,
/// `t` itself. `None` where the backend is not the card's.
pub fn sum_cards<B: burn_backend::Backend>(
    t: &burn_tensor::Tensor<B, 2>,
) -> Option<burn_tensor::Tensor<B, 2>> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    if crate::tp::cards_of(t) < 2 {
        return Some(t.clone());
    }
    let dims = t.dims();
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() && t.dtype() == DType::F32 {
        let a: Tensor<crate::Tt, 2> = cast(t.clone())?;
        let TensorPrimitive::Float(fa) = a.into_primitive() else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:sum_cards",
            vec![fa],
            &[(burn_backend::Shape::new(dims), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([a], [out]) = desc.as_fixed::<1, 1>();
                let a = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(a),
                ));
                let y = sum_cards(&a).expect("the cards' sum the stream took");
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float sum")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        return cast(Tensor::<crate::Tt, 2>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() || t.dtype() != DType::F32 {
        return None;
    }
    let a: Tensor<crate::TtBackend, 2> = cast(t.clone())?;
    let TensorPrimitive::Float(ta) = a.into_primitive() else {
        return None;
    };
    let device = ta.device;
    let _op = crate::report::enter("sum_cards", true);
    let da = plain_dram(&ta);
    let (id, dims) = crate::server::sum_cards(device, da.buffer.id);
    crate::report::made(true);
    let out = device_result(device, id, dims);
    cast(Tensor::<crate::TtBackend, 2>::from_primitive(
        TensorPrimitive::Float(out),
    ))
}

/// the card): `out[i] = table[indices[i]]`, `[n, cols]`, bit for bit the row a select from the
/// product's tiles gives (`Session::select_dense`; each pick one read of up to 2 KB). An index
/// outside the table's rows stops the mover (`DOMAIN`). `None` where the backend is not the card's
/// or the indices are not a resident I32 row.
pub fn select_dense<B: burn_backend::Backend>(
    table: &DenseRows<B>,
    indices: &burn_tensor::Tensor<B, 1, burn_tensor::Int>,
) -> Option<burn_tensor::Tensor<B, 2>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([n], [rows, cols]) = (indices.dims(), table.dims());
    if n == 0 || indices.dtype() != DType::I32 {
        return None;
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let slots: Tensor<crate::Tt, 2> = cast(table.slots.clone())?;
        let idx: Tensor<crate::Tt, 1, Int> = cast(indices.clone())?;
        let TensorPrimitive::Float(fs) = slots.into_primitive() else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:select_dense",
            vec![fs, idx.into_primitive()],
            &[(burn_backend::Shape::new([n, cols]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([slots, idx], [out]) = desc.as_fixed::<2, 1>();
                let table = DenseRows {
                    slots: Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                        h.get_float_tensor::<crate::TtBackend>(slots),
                    )),
                    rows,
                    cols,
                };
                let idx = Tensor::<crate::TtBackend, 1, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(idx),
                );
                let y = select_dense(&table, &idx).expect("a dense select the stream took");
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float select")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        return cast(Tensor::<crate::Tt, 2>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let slots: Tensor<crate::TtBackend, 2> = cast(table.slots.clone())?;
    let idx: Tensor<crate::TtBackend, 1, Int> = cast(indices.clone())?;
    let TensorPrimitive::Float(ts) = slots.into_primitive() else {
        return None;
    };
    let ti = idx.into_primitive();
    if !crate::server::supports_dram(ts.device) || ts.device != ti.device {
        return None;
    }
    let device = ts.device;
    let (ds, di) = (plain_dram(&ts), plain_dram(&ti));
    let f32_storage =
        |d: &crate::tensor::DramRef| d.buffer.storage == crate::storage::StorageFormat::F32;
    if !f32_storage(&ds) || !f32_storage(&di) || [di.buffer.rows, di.buffer.cols] != [1, n] {
        return None;
    }
    let _op = crate::report::enter("select_dense", true);
    let (id, dims) =
        crate::server::select_dense(device, ds.buffer.id, [rows, cols], di.buffer.id, n);
    crate::report::made(true);
    cast(Tensor::<crate::TtBackend, 2>::from_primitive(
        TensorPrimitive::Float(device_result(device, id, dims)),
    ))
}

/// The MoE combine as **one op** (`Session::combine_dense`;
/// `docs/guide/mixture-of-experts.md`): `out[i]` the sum, in pick order from the first, of the rows
/// `picks[i][0..k]` (I32 `[t, k]`, on the card) of a product laid dense
/// ([`matmul_grouped_dense`]), `[t, cols]`. Bit for bit [`select_dense`] of each pick column
/// added in order from the first (`float_add(sum, pick)`, F32), with no pick written out. An
/// index outside the table's rows stops the mover (`DOMAIN`). `None` where the backend is not the
/// card's or the picks are not a resident I32 `[t, k]` tensor of at most
/// `tt_kernels::tensor::COMBINE_PICKS_MAX` picks a row.
pub fn combine_dense<B: burn_backend::Backend>(
    table: &DenseRows<B>,
    picks: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
) -> Option<burn_tensor::Tensor<B, 2>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([t, k], [rows, cols]) = (picks.dims(), table.dims());
    if t == 0 || k == 0 || k > tt_kernels::tensor::COMBINE_PICKS_MAX || picks.dtype() != DType::I32
    {
        return None;
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let slots: Tensor<crate::Tt, 2> = cast(table.slots.clone())?;
        let picks: Tensor<crate::Tt, 2, Int> = cast(picks.clone())?;
        let TensorPrimitive::Float(fs) = slots.into_primitive() else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:combine_dense",
            vec![fs, picks.into_primitive()],
            &[(burn_backend::Shape::new([t, cols]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([slots, picks], [out]) = desc.as_fixed::<2, 1>();
                let table = DenseRows {
                    slots: Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                        h.get_float_tensor::<crate::TtBackend>(slots),
                    )),
                    rows,
                    cols,
                };
                let picks = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(picks),
                );
                let y = combine_dense(&table, &picks).expect("a dense combine the stream took");
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float combine")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        return cast(Tensor::<crate::Tt, 2>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let slots: Tensor<crate::TtBackend, 2> = cast(table.slots.clone())?;
    let picks: Tensor<crate::TtBackend, 2, Int> = cast(picks.clone())?;
    let TensorPrimitive::Float(ts) = slots.into_primitive() else {
        return None;
    };
    let tp = picks.into_primitive();
    if !crate::server::supports_dram(ts.device) || ts.device != tp.device {
        return None;
    }
    let device = ts.device;
    let (ds, dp) = (plain_dram(&ts), plain_dram(&tp));
    let f32_storage =
        |d: &crate::tensor::DramRef| d.buffer.storage == crate::storage::StorageFormat::F32;
    if !f32_storage(&ds) || !f32_storage(&dp) || [dp.buffer.rows, dp.buffer.cols] != [t, k] {
        return None;
    }
    let _op = crate::report::enter("combine_dense", true);
    let (id, dims) =
        crate::server::combine_dense(device, ds.buffer.id, [rows, cols], dp.buffer.id, t);
    crate::report::made(true);
    cast(Tensor::<crate::TtBackend, 2>::from_primitive(
        TensorPrimitive::Float(device_result(device, id, dims)),
    ))
}
