//! Attention with an additive bias and sink logits, whole or in parts over blocks of keys,
//! each as one op beside its composition.

use super::*;

/// Attention with an additive bias and sink logits, a decode step's rows, as one op on the card
/// (`module::attention_sinks_rows`, `tt_kernels::attention::Softmax::BiasSink`), bit for bit the
/// composition a model writes in Burn:
///
/// ```text
/// s = q.matmul(k^T).mul_scalar(scale) + bias;  s = s.mask_fill(mask, -inf)
/// top = s.max_dim(3).max_pair(sink);  e = (s - top).exp()
/// (e / (e.sum_dim(3) + (sink - top).exp())).matmul(v)
/// ```
///
/// `q` `[b, h, m, d]` (a key/value head's query rows folded into `m`), `k`/`v` `[b, h, l, d]` /
/// `[b, h, l, dv]` (F32, or BF16 read as they lie), `mask` `[1, 1, 1, l]` (one row for every query
/// row), `bias` `[b, h, m, l]`, `sink` `[b, h, m, 1]`. `None` on another backend, with attention as
/// one op turned off, or where the op does not take the shapes or layouts: the caller composes.
#[allow(clippy::too_many_arguments)]
pub fn attention_sinks<B: burn_backend::Backend>(
    q: &burn_tensor::Tensor<B, 4>,
    k: &burn_tensor::Tensor<B, 4>,
    v: &burn_tensor::Tensor<B, 4>,
    mask: &burn_tensor::Tensor<B, 4, burn_tensor::Bool>,
    bias: &burn_tensor::Tensor<B, 4>,
    sink: &burn_tensor::Tensor<B, 4>,
    scale: f64,
) -> Option<burn_tensor::Tensor<B, 4>> {
    use burn_tensor::{Bool, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    if !ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it: the
    // op where it takes the layouts it finds, else the same composition over the folded rows.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let f = |t: &Tensor<B, 4>| -> Option<burn_fusion::FusionTensor<crate::fusion::TtFusionRuntime>> {
            let t: Tensor<crate::Tt, 4> = cast(t.clone())?;
            match t.into_primitive() {
                TensorPrimitive::Float(x) => Some(x),
                _ => None,
            }
        };
        let (fq, fk, fv, fb, fs) = (f(q)?, f(k)?, f(v)?, f(bias)?, f(sink)?);
        let fm: Tensor<crate::Tt, 4, Bool> = cast(mask.clone())?;
        let out = crate::fusion::custom::register(
            "burn-tt:attention_sinks",
            vec![fq, fk, fv, fm.into_primitive(), fb, fs],
            &[(
                burn_backend::Shape::new([q.dims()[0], q.dims()[1], q.dims()[2], v.dims()[3]]),
                DType::F32,
            )],
            std::sync::Arc::new(move |desc, h| {
                let ([q, k, v, mask, bias, sink], [out]) = desc.as_fixed::<6, 1>();
                type T4 = Tensor<crate::TtBackend, 4>;
                let mut g = |t| {
                    T4::from_primitive(TensorPrimitive::Float(
                        h.get_float_tensor::<crate::TtBackend>(t),
                    ))
                };
                let (q, k, v, bias, sink) = (g(q), g(k), g(v), g(bias), g(sink));
                let mask = Tensor::<crate::TtBackend, 4, Bool>::from_primitive(
                    h.get_bool_tensor::<crate::TtBackend>(mask),
                );
                let y = attention_sinks(&q, &k, &v, &mask, &bias, &sink, scale)
                    .unwrap_or_else(|| attention_sinks_folded(q, k, v, mask, bias, sink, scale));
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float attention")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        return cast(Tensor::<crate::Tt, 4>::from_primitive(
            TensorPrimitive::Float(out.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let f = |t: &Tensor<B, 4>| -> Option<TtTensor> {
        let t: Tensor<crate::TtBackend, 4> = cast(t.clone())?;
        match t.into_primitive() {
            TensorPrimitive::Float(x) => Some(x),
            _ => None,
        }
    };
    let (tq, tk, tv, tb, ts) = (f(q)?, f(k)?, f(v)?, f(bias)?, f(sink)?);
    let tm: Tensor<crate::TtBackend, 4, Bool> = cast(mask.clone())?;
    let tm = tm.into_primitive();
    if !crate::server::supports_dram(tq.device) {
        return None;
    }
    let _op = crate::report::enter("attention/sinks", true);
    let out = module::attention_sinks_rows(&tq, &tk, &tv, &tm, &tb, &ts, scale)?;
    crate::report::made(true);
    cast(Tensor::<crate::TtBackend, 4>::from_primitive(
        TensorPrimitive::Float(out),
    ))
}

/// [`attention_sinks`]' composition over its folded rows (`q` `[b, h, m, d]` against `k`/`v`
/// `[b, h, l, _]`, each key/value head's query rows its own): the same ops a model writes over
/// its query heads, each row's arithmetic the same (a product's output row is its query row's
/// alone; the reductions are a row's), the keys and values widened to F32.
pub fn attention_sinks_folded<B: burn_backend::Backend>(
    q: burn_tensor::Tensor<B, 4>,
    k: burn_tensor::Tensor<B, 4>,
    v: burn_tensor::Tensor<B, 4>,
    mask: burn_tensor::Tensor<B, 4, burn_tensor::Bool>,
    bias: burn_tensor::Tensor<B, 4>,
    sink: burn_tensor::Tensor<B, 4>,
    scale: f64,
) -> burn_tensor::Tensor<B, 4> {
    let [b, h, m, _] = q.dims();
    let l = k.dims()[2];
    let (k, v) = (k.cast(DType::F32), v.cast(DType::F32));
    let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale) + bias;
    let scores = scores.mask_fill(mask.expand([b, h, m, l]), f32::NEG_INFINITY);
    let top = scores.clone().max_dim(3).max_pair(sink.clone());
    let e = (scores - top.clone().expand([b, h, m, l])).exp();
    let denom = e.clone().sum_dim(3) + (sink - top).exp();
    (e / denom.expand([b, h, m, l])).matmul(v)
}

/// The most blocks [`attention_partials`]' one op reads where the card chooses them (`blocks`: an
/// index's registers, `0..32`): more are composed ([`ATTENTION_COMPOSED`]), and said so
/// ([`fallback_named`]). Every block in order (no `blocks`) has no such limit.
pub const ATTENTION_MAX_BLOCKS: usize = 32;

/// The report's, a capture's and the profile's name for the jobs of [`attention_partials`]'
/// composition run in its place on `Tt` (`docs/guide/attention.md`): every op of the
/// composed path is charged to it, not to its own Burn op.
pub const ATTENTION_COMPOSED: &str = "attention/partials composed";

/// How many distinct refusals [`fallback_named`] has reported.
static FALLBACKS_NAMED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// Say once (on standard error, `burn-tt:`) why [`attention_partials`]' one op refused a shape it
/// otherwise takes: a limit of the op, not a choice, so the composed path that runs instead is
/// slower without anything else saying so. Each distinct reason and shape is said once.
pub(super) fn fallback_named(why: String) {
    let mut named = FALLBACKS_NAMED.lock().unwrap_or_else(|e| e.into_inner());
    if !named.contains(&why) {
        eprintln!(
            "burn-tt: attention as one op refused: {why}; composing it ({ATTENTION_COMPOSED})"
        );
        named.push(why);
    }
}

/// Every refusal [`fallback_named`] has reported, in order. Dev-facing, for gates.
#[doc(hidden)]
pub fn attention_fallbacks_named() -> Vec<String> {
    FALLBACKS_NAMED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// A flash-style attention's block part (`tt_models::attention_sinks::attention_sinks_flash`) as
/// one op on the card (`module::attention_partials_rows`), bit for bit its composition
/// ([`attention_partials_folded`]): `q` `[b, kv, m, d]` (a key/value head's `m = groups t` query rows
/// folded), `k`/`v` `[b, kv, l, d]`/`[b, kv, l, dv]` (F32, or BF16 read as they lie), `mask`
/// `[1, 1, 1, l]` (one row for every row), `[1, 1, t, l]` (each head's row `r` its row `r`, a
/// chunk's causal ends) or `[1, 1, m, l]` (every folded row its own, the same for every key/value
/// head), `bias` `[b, kv, m, l]`, blocks of `lb` keys. With `blocks` (`[1, nb]`, I32), the blocks
/// the card chooses: block `j` is `k`'s and `v`'s block `blocks[j]` (`0..l / lb`), and `mask` and
/// `bias` are `nb lb` columns wide, block `j`'s at `j lb` (a sliding layer's window). The result
/// `[o_b, m_b, l_b]`, each `[b kv groups, nb, t, _]` (`nb = l / lb` without `blocks`). `None` on
/// another backend or with attention as one op turned off:
/// the caller composes. In `Tt`'s fusion stream one custom op, its composition where the card's op
/// does not take the layouts it finds.
#[allow(clippy::too_many_arguments)]
pub fn attention_partials<B: burn_backend::Backend>(
    q: &burn_tensor::Tensor<B, 4>,
    k: &burn_tensor::Tensor<B, 4>,
    v: &burn_tensor::Tensor<B, 4>,
    mask: &burn_tensor::Tensor<B, 4, burn_tensor::Bool>,
    bias: &burn_tensor::Tensor<B, 4>,
    blocks: Option<&burn_tensor::Tensor<B, 2, burn_tensor::Int>>,
    scale: f64,
    lb: usize,
    t: usize,
) -> Option<[burn_tensor::Tensor<B, 4>; 3]> {
    use burn_tensor::{Bool, Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    if !ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let [b, kv, m, _] = q.dims();
    let [l, dv] = [k.dims()[2], v.dims()[3]];
    if t == 0 || m % t != 0 || lb == 0 || l % lb != 0 {
        return None;
    }
    let nb = blocks.map_or(l / lb, |x| x.dims()[1]);
    if blocks.is_some_and(|x| x.dims()[0] != 1 || nb == 0) {
        return None;
    }
    let shapes = |cols: usize| burn_backend::Shape::new([b * kv * (m / t), nb, t, cols]);
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let f = |x: &Tensor<B, 4>| -> Option<burn_fusion::FusionTensor<crate::fusion::TtFusionRuntime>> {
            let x: Tensor<crate::Tt, 4> = cast(x.clone())?;
            match x.into_primitive() {
                TensorPrimitive::Float(x) => Some(x),
                _ => None,
            }
        };
        let (fq, fk, fv, fb) = (f(q)?, f(k)?, f(v)?, f(bias)?);
        let fm: Tensor<crate::Tt, 4, Bool> = cast(mask.clone())?;
        let mut inputs = vec![fq, fk, fv, fm.into_primitive(), fb];
        if let Some(x) = blocks {
            let x: Tensor<crate::Tt, 2, Int> = cast(x.clone())?;
            inputs.push(x.into_primitive());
        }
        let indexed = blocks.is_some();
        let outs = crate::fusion::custom::register(
            "burn-tt:attention_partials",
            inputs,
            &[
                (shapes(dv), DType::F32),
                (shapes(1), DType::F32),
                (shapes(1), DType::F32),
            ],
            std::sync::Arc::new(move |desc, h| {
                let (ins, outs) = (&desc.inputs, &desc.outputs);
                let [q, k, v, mask, bias] = [&ins[0], &ins[1], &ins[2], &ins[3], &ins[4]];
                let ix = indexed.then(|| {
                    Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                        h.get_int_tensor::<crate::TtBackend>(&ins[5]),
                    )
                });
                type T4 = Tensor<crate::TtBackend, 4>;
                let mut g = |x| {
                    T4::from_primitive(TensorPrimitive::Float(
                        h.get_float_tensor::<crate::TtBackend>(x),
                    ))
                };
                let (q, k, v, bias) = (g(q), g(k), g(v), g(bias));
                let mask = Tensor::<crate::TtBackend, 4, Bool>::from_primitive(
                    h.get_bool_tensor::<crate::TtBackend>(mask),
                );
                let ys = attention_partials(&q, &k, &v, &mask, &bias, ix.as_ref(), scale, lb, t)
                    .unwrap_or_else(|| {
                        let _charged = crate::report::charge(ATTENTION_COMPOSED);
                        attention_partials_folded(q, k, v, mask, bias, ix, scale, lb, t)
                    });
                for (y, out) in ys.into_iter().zip(outs) {
                    let TensorPrimitive::Float(y) = y.into_primitive() else {
                        unreachable!("a float partial")
                    };
                    h.register_float_tensor::<crate::TtBackend>(&out.id, y);
                }
            }),
        );
        let mut outs = outs.into_iter().map(|x| {
            cast::<_, Tensor<B, 4>>(Tensor::<crate::Tt, 4>::from_primitive(
                TensorPrimitive::Float(x),
            ))
        });
        return Some([outs.next()??, outs.next()??, outs.next()??]);
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let f = |x: &Tensor<B, 4>| -> Option<TtTensor> {
        let x: Tensor<crate::TtBackend, 4> = cast(x.clone())?;
        match x.into_primitive() {
            TensorPrimitive::Float(x) => Some(x),
            _ => None,
        }
    };
    let (tq, tk, tv, tb) = (f(q)?, f(k)?, f(v)?, f(bias)?);
    let tm: Tensor<crate::TtBackend, 4, Bool> = cast(mask.clone())?;
    let ti = match blocks {
        Some(x) => Some(cast::<_, Tensor<crate::TtBackend, 2, Int>>(x.clone())?.into_primitive()),
        None => None,
    };
    if !crate::server::supports_dram(tq.device) {
        return None;
    }
    let _op = crate::report::enter("attention/partials", true);
    let ys = module::attention_partials_rows(
        &tq,
        &tk,
        &tv,
        &tm.into_primitive(),
        &tb,
        ti.as_ref(),
        scale,
        lb,
        t,
    )?;
    crate::report::made(true);
    let [o, mm, ll] = ys.map(|y| {
        cast::<_, Tensor<B, 4>>(Tensor::<crate::TtBackend, 4>::from_primitive(
            TensorPrimitive::Float(y),
        ))
    });
    Some([o?, mm?, ll?])
}

/// A flash-style attention's whole rows as one op on the card (`module::attention_online_rows`,
/// `tt_kernels::attention::attention_online`): `q` `[b, kv, m, d]` (a key/value head's
/// `m = groups t` query rows folded, `t` whole tile rows), `k`/`v` `[b, kv, l, d]`/`[b, kv, l, dv]`
/// (F32, or BF16 read as they lie), `mask` `[1, 1, 1, l]` (one row for every row) or `[1, 1, t, l]`
/// (each head's row `r` its row `r`, a chunk's causal ends), blocks of `lb` keys:
/// `softmax(q k^T scale, masked) v`, `[b, kv, m, dv]`, its blocks combined as they come (a running
/// maximum and sum, `tt_kernels::attention::Softmax::Online`). The performance contract's: not
/// bit for bit [`attention_online_folded`], within the bound its gate derives. `None` on another
/// backend, with attention as one op turned off, or where the card's op does not take the shapes:
/// the caller composes. In `Tt`'s fusion stream one custom op, its composition where the card's op
/// does not take the layouts it finds.
pub fn attention_online<B: burn_backend::Backend>(
    q: &burn_tensor::Tensor<B, 4>,
    k: &burn_tensor::Tensor<B, 4>,
    v: &burn_tensor::Tensor<B, 4>,
    mask: &burn_tensor::Tensor<B, 4, burn_tensor::Bool>,
    scale: f64,
    lb: usize,
    t: usize,
) -> Option<burn_tensor::Tensor<B, 4>> {
    use burn_tensor::{Bool, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    if !ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let [b, kv, m, _] = q.dims();
    let [l, dv] = [k.dims()[2], v.dims()[3]];
    let rows = mask.dims()[2];
    if t == 0 || t % 32 != 0 || m % t != 0 || lb == 0 || l % lb != 0 || ![1, t].contains(&rows) {
        fallback_named(format!(
            "online attention: {t} rows a head, blocks of {lb}, a mask of {rows} rows, queries {:?}, keys {:?}",
            q.dims(),
            k.dims()
        ));
        return None;
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let dev: &dyn Any = &q.device();
        let caller_numerics = dev
            .downcast_ref::<crate::TtDevice>()
            .and_then(|&d| crate::numerics::numerics(d).ok())
            .unwrap_or(crate::Numerics::Reference);
        let f = |x: &Tensor<B, 4>| -> Option<burn_fusion::FusionTensor<crate::fusion::TtFusionRuntime>> {
            let x: Tensor<crate::Tt, 4> = cast(x.clone())?;
            match x.into_primitive() {
                TensorPrimitive::Float(x) => Some(x),
                _ => None,
            }
        };
        let (fq, fk, fv) = (f(q)?, f(k)?, f(v)?);
        let fm: Tensor<crate::Tt, 4, Bool> = cast(mask.clone())?;
        let outs = crate::fusion::custom::register(
            "burn-tt:attention_online",
            vec![fq, fk, fv, fm.into_primitive()],
            &[(burn_backend::Shape::new([b, kv, m, dv]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let (ins, outs) = (&desc.inputs, &desc.outputs);
                type T4 = Tensor<crate::TtBackend, 4>;
                let mut g = |x| {
                    T4::from_primitive(TensorPrimitive::Float(
                        h.get_float_tensor::<crate::TtBackend>(x),
                    ))
                };
                let (q, k, v) = (g(&ins[0]), g(&ins[1]), g(&ins[2]));
                let mask = Tensor::<crate::TtBackend, 4, Bool>::from_primitive(
                    h.get_bool_tensor::<crate::TtBackend>(&ins[3]),
                );
                let y = crate::numerics::with_numerics(caller_numerics, || {
                    attention_online(&q, &k, &v, &mask, scale, lb, t).unwrap_or_else(|| {
                        let _charged = crate::report::charge(ATTENTION_COMPOSED);
                        attention_online_folded(q, k, v, mask, scale, t)
                    })
                });
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float attention")
                };
                h.register_float_tensor::<crate::TtBackend>(&outs[0].id, y);
            }),
        );
        return cast::<_, Tensor<B, 4>>(Tensor::<crate::Tt, 4>::from_primitive(
            TensorPrimitive::Float(outs.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let f = |x: &Tensor<B, 4>| -> Option<TtTensor> {
        let x: Tensor<crate::TtBackend, 4> = cast(x.clone())?;
        match x.into_primitive() {
            TensorPrimitive::Float(x) => Some(x),
            _ => None,
        }
    };
    let (tq, tk, tv) = (f(q)?, f(k)?, f(v)?);
    let tm: Tensor<crate::TtBackend, 4, Bool> = cast(mask.clone())?;
    if !crate::server::supports_dram(tq.device) {
        return None;
    }
    let _op = crate::report::enter("attention/online", true);
    let y = module::attention_online_rows(&tq, &tk, &tv, &tm.into_primitive(), scale, lb, t)?;
    crate::report::made(true);
    cast::<_, Tensor<B, 4>>(Tensor::<crate::TtBackend, 4>::from_primitive(
        TensorPrimitive::Float(y),
    ))
}

/// [`attention_online`]'s composition: each query head's `t` rows against the mask's (one row, or
/// row `r` its row `r`), the row's maximum clamped below at `-f32::MAX`, `exp(s - m)`, its sum
/// clamped below at `f32::MIN_POSITIVE`, the product with the values over the sum (the keys and
/// values widened to F32). Its rounding is not the op's: the op sums its blocks as they come.
pub fn attention_online_folded<B: burn_backend::Backend>(
    q: burn_tensor::Tensor<B, 4>,
    k: burn_tensor::Tensor<B, 4>,
    v: burn_tensor::Tensor<B, 4>,
    mask: burn_tensor::Tensor<B, 4, burn_tensor::Bool>,
    scale: f64,
    t: usize,
) -> burn_tensor::Tensor<B, 4> {
    let [b, kv, m, _] = q.dims();
    let [l, dv] = [k.dims()[2], v.dims()[3]];
    let groups = m / t;
    let s = q
        .matmul(k.cast(DType::F32).swap_dims(2, 3))
        .mul_scalar(scale)
        .reshape([b, kv * groups, t, l]);
    let s = s
        .mask_fill(mask.expand([b, kv * groups, t, l]), f32::NEG_INFINITY)
        .reshape([b, kv, m, l]);
    let mx = s.clone().max_dim(3).clamp_min(-f32::MAX);
    let p = (s - mx.expand([b, kv, m, l])).exp();
    let sum = p.clone().sum_dim(3).clamp_min(f32::MIN_POSITIVE);
    p.matmul(v.cast(DType::F32)) / sum.expand([b, kv, m, dv])
}

/// [`attention_partials`]' composition over its folded rows, the block part of
/// `tt_models::attention_sinks::attention_sinks_flash` row for row: each row's scores over each
/// block, its maximum clamped below at `-f32::MAX`, `exp(s - m_b)`, their sum and their product
/// with the block's values (the keys and values widened to F32). With `blocks`, the keys and
/// values are first those blocks' rows, in order.
#[allow(clippy::too_many_arguments)]
pub fn attention_partials_folded<B: burn_backend::Backend>(
    q: burn_tensor::Tensor<B, 4>,
    k: burn_tensor::Tensor<B, 4>,
    v: burn_tensor::Tensor<B, 4>,
    mask: burn_tensor::Tensor<B, 4, burn_tensor::Bool>,
    bias: burn_tensor::Tensor<B, 4>,
    blocks: Option<burn_tensor::Tensor<B, 2, burn_tensor::Int>>,
    scale: f64,
    lb: usize,
    t: usize,
) -> [burn_tensor::Tensor<B, 4>; 3] {
    let (k, v) = match blocks {
        Some(ix) => {
            let nb = ix.dims()[1];
            let device = ix.device();
            let at = ix.reshape([nb, 1]).mul_scalar(lb as i64).expand([nb, lb])
                + burn_tensor::Tensor::<B, 1, burn_tensor::Int>::arange(0..lb as i64, &device)
                    .reshape([1, lb])
                    .expand([nb, lb]);
            let at = at.reshape([nb * lb]);
            (k.select(2, at.clone()), v.select(2, at))
        }
        None => (k, v),
    };
    let [b, kv, m, _] = q.dims();
    let [l, dv] = [k.dims()[2], v.dims()[3]];
    let (nb, n, groups) = (l / lb, b * kv, m / t);
    // The scores masked as they lie (each query head's `t` rows against the mask's), then in
    // blocks, `[b kv, nb, groups t, lb]`.
    let s = q
        .matmul(k.cast(DType::F32).swap_dims(2, 3))
        .mul_scalar(scale)
        + bias;
    let s = if mask.dims()[2] == m && m > t {
        // Every folded row its own mask row.
        s.mask_fill(mask.expand([b, kv, m, l]), f32::NEG_INFINITY)
    } else {
        s.reshape([b, kv * groups, t, l])
            .mask_fill(mask.expand([b, kv * groups, t, l]), f32::NEG_INFINITY)
    };
    let s = s.reshape([n, m, nb, lb]).swap_dims(1, 2);
    let vb = v.cast(DType::F32).reshape([n, nb, lb, dv]);
    let mm = s.clone().max_dim(3).clamp_min(-f32::MAX);
    let p = (s - mm.clone().expand([n, nb, m, lb])).exp();
    let ll = p.clone().sum_dim(3);
    let o = p.matmul(vb);
    // `[b kv, nb, groups t, _]` -> `[b kv groups, nb, t, _]`.
    let unfold = |x: burn_tensor::Tensor<B, 4>, c: usize| {
        x.reshape([n, nb, groups, t * c])
            .swap_dims(1, 2)
            .reshape([n * groups, nb, t, c])
    };
    [unfold(o, dv), unfold(mm, 1), unfold(ll, 1)]
}
