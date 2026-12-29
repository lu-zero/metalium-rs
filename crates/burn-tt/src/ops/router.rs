//! A mixture-of-experts router: its scores, and its picks normalised to weights.

use super::*;

/// A router's choice and its weights as one op, `(ids, weights)`: the ascending indices of each
/// row's `k` largest elements of `select` ([`top_k_ids`]), and `source`'s elements at them divided
/// by their sum plus `eps` (if given) and times `scale` (if given) -- bit for bit [`top_k_ids`] then
/// Burn's `source.gather(1, ids)`, `sum_dim(1)`, `add_scalar(eps)`, the division and
/// `mul_scalar(scale)` on `Tt` (`fusion::chain::PICK_NORMALIZE`), on one unit, the pick reading the
/// top-k's indices and `source` from its L1 (`Session::top_k_pick_normalize`,
/// `docs/guide/mixture-of-experts.md`). `select` a sigmoid router's scores
/// plus its selection bias, `source` its scores; or both a softmax router's probabilities. `None`
/// on another backend or where the one op does not take the shape (more than four rows, wider
/// than the top-k or the pick takes, not F32), for the caller to compose; on `Tt` the stream's
/// op composes them itself where the card refuses (not stored F32, the matrix mode).
pub fn top_k_pick_normalize<B: burn_backend::Backend>(
    select: &burn_tensor::Tensor<B, 2>,
    source: &burn_tensor::Tensor<B, 2>,
    k: usize,
    eps: Option<f64>,
    scale: Option<f64>,
) -> Option<(
    burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    burn_tensor::Tensor<B, 2>,
)> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let [rows, n] = select.dims();
    if !route_joined()
        || source.dims() != [rows, n]
        || select.dtype() != DType::F32
        || source.dtype() != DType::F32
        || !tt_kernels::tensor::top_k_pick_normalize_fits(rows, n, k)
    {
        return None;
    }
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let float = |t: &Tensor<B, 2>| -> Option<_> {
            let t: Tensor<crate::Tt, 2> = cast(t.clone())?;
            match t.into_primitive() {
                TensorPrimitive::Float(f) => Some(f),
                _ => None,
            }
        };
        let (fs, fx) = (float(select)?, float(source)?);
        let out = crate::fusion::custom::register(
            "burn-tt:top_k_pick_normalize",
            vec![fs, fx],
            &[
                (burn_backend::Shape::new([rows, k]), DType::I32),
                (burn_backend::Shape::new([rows, k]), DType::F32),
            ],
            std::sync::Arc::new(move |desc, h| {
                let ([s, x], [ids_out, w_out]) = desc.as_fixed::<2, 2>();
                let s = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(s),
                ));
                let x = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(x),
                ));
                let (ids, w) = top_k_pick_normalize(&s, &x, k, eps, scale).unwrap_or_else(|| {
                    // The composition, as the stream would run it.
                    let ids = top_k_ids(&s, k).expect("a top-k the stream took");
                    let picked = x.gather(1, ids.clone());
                    let mut sum = picked.clone().sum_dim(1);
                    if let Some(e) = eps {
                        sum = sum.add_scalar(e);
                    }
                    let mut w = picked / sum;
                    if let Some(c) = scale {
                        w = w.mul_scalar(c);
                    }
                    (ids, w)
                });
                h.register_int_tensor::<crate::TtBackend>(&ids_out.id, ids.into_primitive());
                let TensorPrimitive::Float(w) = w.into_primitive() else {
                    unreachable!("a float tensor");
                };
                h.register_float_tensor::<crate::TtBackend>(&w_out.id, w);
            }),
        );
        let mut out = out.into_iter();
        let ids = Tensor::<crate::Tt, 2, Int>::from_primitive(out.next()?);
        let w = Tensor::<crate::Tt, 2>::from_primitive(TensorPrimitive::Float(out.next()?));
        return Some((cast(ids)?, cast(w)?));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let prim = |t: &Tensor<B, 2>| -> Option<TtTensor> {
        let t: Tensor<crate::TtBackend, 2> = cast(t.clone())?;
        match t.into_primitive() {
            TensorPrimitive::Float(f) => Some(f),
            _ => None,
        }
    };
    let (ts, tx) = (prim(select)?, prim(source)?);
    if !ts.is_stored_f32()
        || !tx.is_stored_f32()
        || ts.device != tx.device
        || !crate::server::supports_dram(ts.device)
        || !matches!(
            crate::server::elementwise_mode(ts.device),
            crate::ElementwiseMode::Sfpu
        )
    {
        return None;
    }
    let device = ts.device;
    let _op = crate::report::enter("topk/pick_normalize", true);
    let (ds, dx) = (plain_dram(&ts), plain_dram(&tx));
    // Converted as `float_add_scalar` and `float_mul_scalar` convert them.
    let [(ids, idims), (w, wdims)] = crate::server::top_k_pick_normalize(
        device,
        ds.buffer.id,
        dx.buffer.id,
        k,
        eps.map(|v| v as f32),
        scale.map(|v| v as f32),
    );
    drop((ds, dx));
    crate::report::made(true);
    let shape = burn_backend::Shape::new([rows, k]);
    let ids = device_result_shaped(device, ids, idims, shape.clone(), DType::I32);
    let w = device_result_shaped(device, w, wdims, shape, DType::F32);
    Some((
        cast(Tensor::<crate::TtBackend, 2, Int>::from_primitive(ids))?,
        cast(Tensor::<crate::TtBackend, 2>::from_primitive(
            TensorPrimitive::Float(w),
        ))?,
    ))
}

/// `x.gather(last, ids)` normalised as a router does, as one op (`Session::pick_normalize`):
/// `p / (sum_last(p) + eps) * scale`, `eps` and `scale` each applied only if given, bit for bit
/// the pick ([`pick_columns_native`]), the reduction, `ADD_SCALAR`, `DIV` by the column and
/// `MUL_SCALAR` as the separate ops run them. `None` where those would not run so: not plain F32
/// rows and I32 indices on a device that keeps tensors in GDDR, the element-wise ops in the
/// matrix mode, or a shape `tt_kernels::tensor::pick_normalize_fits` or the pick refuses. The
/// knob is not read here.
pub(crate) fn pick_normalize_native(
    x: &TtTensor,
    ids: &TtTensor,
    eps: Option<f32>,
    scale: Option<f32>,
) -> Option<TtTensor> {
    let shape = x.shape().to_vec();
    let (&cols, lead) = shape.split_last()?;
    let rows: usize = lead.iter().product();
    let picked = ids.shape().to_vec();
    let k = *picked.last()?;
    if picked.len() != shape.len()
        || picked[..picked.len() - 1] != *lead
        || rows == 0
        || cols == 0
        || x.dtype() != DType::F32
        || ids.dtype() != DType::I32
        || x.device != ids.device
        || !x.is_storable()
        || !crate::server::supports_dram(x.device)
        || matches!(
            crate::server::elementwise_mode(x.device),
            crate::ElementwiseMode::Matrix { .. }
        )
        || !tt_kernels::index::picks_fit(rows, cols, k)
        || !tt_kernels::tensor::pick_normalize_fits(rows, cols, k)
    {
        return None;
    }
    let (table, index) = (plain_dram(x), plain_dram(ids));
    let words = |d: &crate::tensor::DramRef| d.buffer.storage == crate::storage::StorageFormat::F32;
    if !words(&table)
        || !words(&index)
        || [table.buffer.rows, table.buffer.cols] != [rows, cols]
        || [index.buffer.rows, index.buffer.cols] != [rows, k]
    {
        return None;
    }
    let (id, dims) =
        crate::server::pick_normalize(x.device, table.buffer.id, index.buffer.id, eps, scale);
    Some(device_result_shaped(
        x.device,
        id,
        dims,
        picked.into(),
        DType::F32,
    ))
}

/// `(x * w).sum_dim(0)`, `x` a `[rows, 1]` column broadcast across `w` `[rows, cols]`, as one op
/// (`Session::sum_products_rows`): bit for bit `float_mul` then `float_sum_dim(0)` as the
/// separate ops run them on plain F32 in the SFPU mode, the product never written. `None` where
/// those would not run so (not plain F32 on a device that keeps tensors in GDDR, the matrix
/// mode), or where `tt_kernels::tensor::sum_products_fits` refuses the shape.
pub(crate) fn sum_products_native(x: &TtTensor, w: &TtTensor) -> Option<TtTensor> {
    let (xs, ws) = (x.shape().to_vec(), w.shape().to_vec());
    let plain = |t: &TtTensor| {
        t.dtype() == DType::F32
            && t.storage_format() == crate::storage::StorageFormat::F32
            && t.is_storable()
    };
    if xs.len() != 2
        || ws.len() != 2
        || xs != [ws[0], 1]
        || ws[1] < 2
        || x.device != w.device
        || !plain(x)
        || !plain(w)
        || !crate::server::supports_dram(x.device)
        || !matches!(
            crate::server::elementwise_mode(x.device),
            crate::ElementwiseMode::Sfpu
        )
        || !tt_kernels::tensor::sum_products_fits(ws[0], ws[1])
    {
        return None;
    }
    // Held until the op is queued: a transposed view's copy is freed when dropped.
    let (dx, dw) = (plain_dram(x), plain_dram(w));
    if [dx.buffer.rows, dx.buffer.cols] != [ws[0], 1]
        || [dw.buffer.rows, dw.buffer.cols] != [ws[0], ws[1]]
    {
        return None;
    }
    let (id, dims) = crate::server::sum_products(x.device, dw.buffer.id, dx.buffer.id);
    drop((dx, dw));
    Some(device_result_shaped(
        x.device,
        id,
        dims,
        [1, ws[1]].into(),
        DType::F32,
    ))
}

/// Each row of `x` (`[t, h]`, F32) times `w` (`[h, e]`, F32), summed over `h`, `[t, e]` F32: a
/// router's logits, `(x.narrow(0, i, 1).reshape([h, 1]) * w).sum_dim(0)` for every row `i` as
/// one op on the card (`Session::sum_products_columns`, `docs/guide/mixture-of-experts.md`) where that
/// composition runs as `float_mul` then `float_sum_dim(0)` on plain F32: each sum bit for bit the
/// composition's (each product rounded once, the rows added in order from `+0.0`), the products
/// never written. `x` is transposed once (its rows the op's columns), the `t` rows' sums are rows
/// `32 i` of the op's result, selected back to `[t, e]`. `None` on another backend, with the
/// router's joined ops off ([`set_route_joined`]), or where the one op does not take the shape
/// (not F32, the matrix mode, `tt_kernels::tensor::sum_products_fits`): the caller composes.
pub fn row_products<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 2>,
    w: &burn_tensor::Tensor<B, 2>,
) -> Option<burn_tensor::Tensor<B, 2>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    // `TT_ROW_PRODUCTS=0`: off, the caller's composition (`docs/guide/matmul.md`).
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("TT_ROW_PRODUCTS").as_deref() == Ok("0")) {
        return None;
    }
    let ([t, h], [h2, e]) = (x.dims(), w.dims());
    if h != h2
        || t == 0
        || x.dtype() != DType::F32
        || w.dtype() != DType::F32
        || !route_joined()
        || !tt_kernels::tensor::sum_products_fits(h, e)
    {
        return None;
    }
    let rows = if t == 1 { 1 } else { 32 * t };
    let out: Tensor<B, 2> = 'out: {
        // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
        #[cfg(feature = "fusion")]
        if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
            type F = burn_fusion::FusionTensor<crate::fusion::TtFusionRuntime>;
            let prim = |t: &Tensor<B, 2>| -> Option<F> {
                let t: Tensor<crate::Tt, 2> = cast(t.clone())?;
                match t.into_primitive() {
                    TensorPrimitive::Float(x) => Some(x),
                    _ => None,
                }
            };
            let out = crate::fusion::custom::register(
                "burn-tt:row_products",
                vec![prim(x)?, prim(w)?],
                &[(burn_backend::Shape::new([rows, e]), DType::F32)],
                std::sync::Arc::new(move |desc, h| {
                    let ([x, w], [out]) = desc.as_fixed::<2, 1>();
                    let x = h.get_float_tensor::<crate::TtBackend>(x);
                    let w = h.get_float_tensor::<crate::TtBackend>(w);
                    let y = row_products_tt(&x, &w).unwrap_or_else(|| {
                        crate::unsupported::fail(
                            "row_products",
                            format_args!("{} by {}", context(&x), context(&w)),
                        )
                    });
                    h.register_float_tensor::<crate::TtBackend>(&out.id, y);
                }),
            );
            let y = Tensor::<crate::Tt, 2>::from_primitive(TensorPrimitive::Float(
                out.into_iter().next()?,
            ));
            break 'out cast(y)?;
        }
        if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
            return None;
        }
        let prim = |t: &Tensor<B, 2>| -> Option<TtTensor> {
            let t: Tensor<crate::TtBackend, 2> = cast(t.clone())?;
            match t.into_primitive() {
                TensorPrimitive::Float(x) => Some(x),
                _ => None,
            }
        };
        let y = row_products_tt(&prim(x)?, &prim(w)?)?;
        cast(Tensor::<crate::TtBackend, 2>::from_primitive(
            TensorPrimitive::Float(y),
        ))?
    };
    Some(match t {
        1 => out,
        _ => out.select(
            0,
            Tensor::<B, 1, Int>::arange_step(0..rows as i64, 32, &x.device()),
        ),
    })
}

/// [`row_products`] on `TtBackend`'s tensors: the op's result, `[1, e]` for one row, else
/// `[32 t, e]` (row `i`'s sums in row `32 i`). `None` where it does not apply (nothing queued).
pub(crate) fn row_products_tt(x: &TtTensor, w: &TtTensor) -> Option<TtTensor> {
    let (xs, ws) = (x.shape().to_vec(), w.shape().to_vec());
    let plain = |t: &TtTensor| {
        t.dtype() == DType::F32
            && t.storage_format() == crate::storage::StorageFormat::F32
            && t.is_storable()
    };
    if xs.len() != 2
        || ws.len() != 2
        || xs[1] != ws[0]
        || x.device != w.device
        || !plain(x)
        || !plain(w)
        || !crate::server::supports_dram(x.device)
        || !matches!(
            crate::server::elementwise_mode(x.device),
            crate::ElementwiseMode::Sfpu
        )
        || !tt_kernels::tensor::sum_products_fits(ws[0], ws[1])
    {
        return None;
    }
    let (t, h, e) = (xs[0], ws[0], ws[1]);
    // Charged from here on: `x`'s transpose is this op's copy.
    let _op = crate::report::enter("row_products", true);
    let xt = float::float_transpose(x.clone());
    // Held until the op is queued: a transposed view's copy is freed when dropped.
    let (dx, dw) = (plain_dram(&xt), plain_dram(w));
    if [dx.buffer.rows, dx.buffer.cols] != [h, t] || [dw.buffer.rows, dw.buffer.cols] != [h, e] {
        return None;
    }
    let (id, dims) = crate::server::sum_products(x.device, dw.buffer.id, dx.buffer.id);
    drop((dx, dw));
    crate::report::made(true);
    Some(device_result_shaped(
        x.device,
        id,
        dims,
        dims.into(),
        DType::F32,
    ))
}
