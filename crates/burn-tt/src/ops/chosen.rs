//! A long row's best places and the rows they name: what a sparse attention does with a long cache
//! (`docs/adr/0009-sparse-attention-gathers-its-chosen-keys.md`; `tt_models::chosen_keys` puts the
//! two together). Each is one op on the card and `None` where it is not taken, for the caller to
//! compose.

use std::any::{Any, TypeId};

use burn_backend::{Backend, DType, Shape};
use burn_tensor::{Int, Tensor, TensorPrimitive};

use crate::TtBackend;

fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
    (Box::new(x) as Box<dyn Any>)
        .downcast::<T>()
        .ok()
        .map(|b| *b)
}

fn float<B: Backend, const D: usize>(x: Tensor<B, D>) -> Option<B::FloatTensorPrimitive> {
    match x.into_primitive() {
        TensorPrimitive::Float(x) => Some(x),
        _ => None,
    }
}

/// The ids of each row's `k` largest scores, ascending, as `[rows, k]`: `scores` is `[rows, cols]`,
/// of whose row `r` the first `limits[r]` (`[rows, 1]`, at most `cols`) count. The order is
/// [`super::top_k_ids`]': any NaN above every number, `-0` equal to `+0`, of equals the earliest. A
/// row with fewer than `k` that count has them first and 0 after them, so its first
/// `min(limits[r], k)` places are ids (`Session::wide_top_k_ids`).
///
/// Rows of any length: the work is split into a tree of short choices, not held whole. `k` is 1 to
/// 2,047; up to 16 of a whole row, [`super::top_k_ids`] is the cheaper op. `None` on another
/// backend, for scores that are not F32, limits that are not I32, or rows that are not whole tiles.
pub fn wide_top_k_ids<B: Backend>(
    scores: &Tensor<B, 2>,
    limits: &Tensor<B, 2, Int>,
    k: usize,
) -> Option<Tensor<B, 2, Int>> {
    let [rows, cols] = scores.dims();
    let fits = cols % 32 == 0
        && cols > 0
        && rows > 0
        && (1..=tt_kernels::sfpu::choose_ids::MAX_K).contains(&k)
        && limits.dims() == [rows, 1]
        && scores.dtype() == DType::F32
        && limits.dtype() == DType::I32;
    if !fits {
        return None;
    }
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let x: Tensor<crate::Tt, 2> = cast(scores.clone())?;
        let l: Tensor<crate::Tt, 2, Int> = cast(limits.clone())?;
        let out = crate::fusion::custom::register(
            "burn-tt:wide_top_k_ids",
            vec![float(x)?, l.into_primitive()],
            &[(Shape::new([rows, k]), DType::I32)],
            std::sync::Arc::new(move |desc, h| {
                let ([x, l], [out]) = desc.as_fixed::<2, 1>();
                let x = h.get_float_tensor::<TtBackend>(x);
                let x = Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(x));
                let l = h.get_int_tensor::<TtBackend>(l);
                let l = Tensor::<TtBackend, 2, Int>::from_primitive(l);
                let ids = wide_top_k_ids(&x, &l, k).expect("a choice the stream took");
                h.register_int_tensor::<TtBackend>(&out.id, ids.into_primitive());
            }),
        );
        let out = out.into_iter().next()?;
        return cast(Tensor::<crate::Tt, 2, Int>::from_primitive(out));
    }
    if TypeId::of::<B>() != TypeId::of::<TtBackend>() {
        return None;
    }
    let x: Tensor<TtBackend, 2> = cast(scores.clone())?;
    let l: Tensor<TtBackend, 2, Int> = cast(limits.clone())?;
    let (x, l) = (float(x)?, l.into_primitive());
    if !x.is_stored_f32() || x.device != l.device || !crate::server::supports_dram(x.device) {
        return None;
    }
    let device = x.device;
    let _op = crate::report::enter("topk/wide_ids", true);
    let (dx, dl) = (super::plain_dram(&x), super::plain_dram(&l));
    let (id, dims) = crate::server::wide_top_k_ids(device, dx.buffer.id, dl.buffer.id, rows, k);
    drop((dx, dl));
    crate::report::made(true);
    let ids = super::device_result_shaped(device, id, dims, Shape::new([rows, k]), DType::I32);
    cast(Tensor::<TtBackend, 2, Int>::from_primitive(ids))
}

/// How many of a row's elements [`top_k_pairs`] gives.
pub const TOP_PAIRS: usize = tt_kernels::sfpu::topk::MAX_K;

/// Each row's [`TOP_PAIRS`] largest elements of `x` (`[rows, cols]`, F32) **with** their places, as
/// `[rows, 2 TOP_PAIRS]` F32: the values best first, then their places, whole numbers, in that order
/// (`Session::top_k_pairs`). The order is [`super::top_k_ids`]'. A value is the element but for `-0`
/// (`+0`) and a NaN (the positive quiet one). For a caller that wants the values: a gather by
/// `top_k_ids` lays a wide row's every element out again. `None` on another backend, for a narrower
/// or longer row (places are exact to `2^24`), or not F32: the caller composes it.
pub fn top_k_pairs<B: Backend>(x: &Tensor<B, 2>) -> Option<Tensor<B, 2>> {
    let [_, cols] = x.dims();
    let fits = (TOP_PAIRS..=1 << 24).contains(&cols);
    fits.then(|| pairs(x, false)).flatten()
}

/// The best [`TOP_PAIRS`] of every row's results of [`top_k_pairs`] side by side, in its form: `x` is
/// `[rows, n 2 TOP_PAIRS]`, `n` 2 or more, no place named twice in a row. A row split over cards,
/// each part's places counted from the whole row's start. `None` where [`top_k_pairs`] is.
pub fn top_k_of_pairs<B: Backend>(x: &Tensor<B, 2>) -> Option<Tensor<B, 2>> {
    let [_, cols] = x.dims();
    let fits = cols >= 4 * TOP_PAIRS && cols % (2 * TOP_PAIRS) == 0;
    fits.then(|| pairs(x, true)).flatten()
}

fn pairs<B: Backend>(x: &Tensor<B, 2>, of_pairs: bool) -> Option<Tensor<B, 2>> {
    let [rows, _] = x.dims();
    if rows == 0 || x.dtype() != DType::F32 {
        return None;
    }
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let x: Tensor<crate::Tt, 2> = cast(x.clone())?;
        let out = crate::fusion::custom::register(
            "burn-tt:top_k_pairs",
            vec![float(x)?],
            &[(Shape::new([rows, 2 * TOP_PAIRS]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([x], [out]) = desc.as_fixed::<1, 1>();
                let x = h.get_float_tensor::<TtBackend>(x);
                let x = Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(x));
                let y = pairs(&x, of_pairs).expect("pairs the stream took");
                h.register_float_tensor::<TtBackend>(&out.id, float(y).expect("F32 pairs"));
            }),
        );
        let out = TensorPrimitive::Float(out.into_iter().next()?);
        return cast(Tensor::<crate::Tt, 2>::from_primitive(out));
    }
    if TypeId::of::<B>() != TypeId::of::<TtBackend>() {
        return None;
    }
    let x = float(cast::<_, Tensor<TtBackend, 2>>(x.clone())?)?;
    if !x.is_stored_f32() || !crate::server::supports_dram(x.device) {
        return None;
    }
    let device = x.device;
    let _op = crate::report::enter("topk/pairs", true);
    let d = super::plain_dram(&x);
    let (id, dims) = crate::server::top_k_pairs(device, d.buffer.id, rows, of_pairs);
    drop(d);
    crate::report::made(true);
    let shape = Shape::new([rows, 2 * TOP_PAIRS]);
    let y = super::device_result_shaped(device, id, dims, shape, DType::F32);
    cast(Tensor::<TtBackend, 2>::from_primitive(
        TensorPrimitive::Float(y),
    ))
}

/// Each row of `x` (`[rows, cols]`, F32) as short lists that mostly hold its largest elements and tell
/// when they do: `[rows, n]` F32, `n` by `cols` alone. For a sampler on the host, which reads them back
/// instead of a vocabulary's logits: [`largest_of_candidates`] gives a row's top-k from them, or says
/// that it needs the row, and [`first_of_candidates`] its argmax. Each tile of `x` is read once, by one
/// op (`Session::top_k_candidates`). `None` on another backend, for no rows or columns, or not F32.
pub fn top_k_candidates<B: Backend>(x: &Tensor<B, 2>) -> Option<Tensor<B, 2>> {
    use tt_kernels::{sfpu::candidates, tensor::TOP_K_RUN_MAX};
    let [rows, cols] = x.dims();
    if rows == 0 || cols == 0 || x.dtype() != DType::F32 {
        return None;
    }
    let runs = candidates::runs(cols.div_ceil(32), TOP_K_RUN_MAX);
    let dims = [rows, candidates::WIDTH * runs];
    // In `Tt`'s fusion stream: one custom op, run on `TtBackend` where the stream reaches it.
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let x: Tensor<crate::Tt, 2> = cast(x.clone())?;
        let out = crate::fusion::custom::register(
            "burn-tt:top_k_candidates",
            vec![float(x)?],
            &[(Shape::new(dims), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([x], [out]) = desc.as_fixed::<1, 1>();
                let x = h.get_float_tensor::<TtBackend>(x);
                let x = Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(x));
                let y = top_k_candidates(&x).expect("candidates the stream took");
                h.register_float_tensor::<TtBackend>(&out.id, float(y).expect("F32 lists"));
            }),
        );
        let out = TensorPrimitive::Float(out.into_iter().next()?);
        return cast(Tensor::<crate::Tt, 2>::from_primitive(out));
    }
    if TypeId::of::<B>() != TypeId::of::<TtBackend>() {
        return None;
    }
    let x = float(cast::<_, Tensor<TtBackend, 2>>(x.clone())?)?;
    if !x.is_stored_f32() || !crate::server::supports_dram(x.device) {
        return None;
    }
    let device = x.device;
    let _op = crate::report::enter("topk/candidates", true);
    let d = super::plain_dram(&x);
    let (id, dims) = crate::server::top_k_candidates(device, d.buffer.id, dims);
    drop(d);
    crate::report::made(true);
    let y = super::device_result_shaped(device, id, dims, Shape::new(dims), DType::F32);
    cast(Tensor::<TtBackend, 2>::from_primitive(
        TensorPrimitive::Float(y),
    ))
}

/// [`top_k_candidates`]' lists for one `row`, made on the host: what a gate holds the card's to.
#[doc(hidden)]
pub fn candidates_on_host(row: &[f32]) -> Vec<f32> {
    use tt_kernels::{sfpu::candidates, tensor::TOP_K_RUN_MAX};
    candidates::host(row, candidates::runs(row.len().div_ceil(32), TOP_K_RUN_MAX))
}

/// Blocks of `block` rows (1, 2, 4, 8 or 16) of `table` (`[rows, cols]`): rows `i block ..` of the
/// `[n block, cols]` result are `table`'s from `ids[i] block` on, in `table`'s dtype, F32 or BF16
/// (`Session::select_row_blocks`). Only those rows are read, each block in one piece a face, however
/// many `table` has. The card refuses an id outside its whole blocks. `None` on another backend, for
/// another block or dtype, or for a table that does not lie as a matrix of its own.
pub fn select_blocks<B: Backend>(
    table: &Tensor<B, 2>,
    ids: &Tensor<B, 1, Int>,
    block: usize,
) -> Option<Tensor<B, 2>> {
    let ([rows, cols], [n]) = (table.dims(), ids.dims());
    let fits = block.is_power_of_two()
        && block <= 16
        && rows >= block
        && cols > 0
        && n > 0
        && matches!(table.dtype(), DType::F32 | DType::BF16)
        && ids.dtype() == DType::I32;
    if !fits {
        return None;
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let dtype = table.dtype();
        let x: Tensor<crate::Tt, 2> = cast(table.clone())?;
        let i: Tensor<crate::Tt, 1, Int> = cast(ids.clone())?;
        let out = crate::fusion::custom::register(
            "burn-tt:select_blocks",
            vec![float(x)?, i.into_primitive()],
            &[(Shape::new([n * block, cols]), dtype)],
            std::sync::Arc::new(move |desc, h| {
                let ([x, i], [out]) = desc.as_fixed::<2, 1>();
                let x = h.get_float_tensor::<TtBackend>(x);
                let x = Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(x));
                let i = h.get_int_tensor::<TtBackend>(i);
                let i = Tensor::<TtBackend, 1, Int>::from_primitive(i);
                // A table that lies otherwise: its rows one by one, the select's own forms.
                let y = select_blocks(&x, &i, block)
                    .unwrap_or_else(|| x.select(0, block_rows(i, block)));
                let y = float(y).expect("rows of a float table");
                h.register_float_tensor::<TtBackend>(&out.id, y);
            }),
        );
        let out = TensorPrimitive::Float(out.into_iter().next()?);
        return cast(Tensor::<crate::Tt, 2>::from_primitive(out));
    }
    if TypeId::of::<B>() != TypeId::of::<TtBackend>() {
        return None;
    }
    let x: Tensor<TtBackend, 2> = cast(table.clone())?;
    let i: Tensor<TtBackend, 1, Int> = cast(ids.clone())?;
    let (x, i) = (float(x)?, i.into_primitive());
    if !crate::server::supports_dram(x.device) {
        return None;
    }
    let _op = crate::report::enter("select/blocks", true);
    let rows = super::select_blocks_native(&x, &i, block)?;
    crate::report::made(true);
    cast(Tensor::<TtBackend, 2>::from_primitive(
        TensorPrimitive::Float(rows),
    ))
}

/// The rows blocks of `block` hold, in order: `ids[i] block ..`, `[n block]`.
pub fn block_rows<B: Backend>(ids: Tensor<B, 1, Int>, block: usize) -> Tensor<B, 1, Int> {
    let ([n], device) = (ids.dims(), ids.device());
    let within = Tensor::<B, 1, Int>::arange(0..block as i64, &device);
    let first = ids.mul_scalar(block as i64).reshape([n, 1]);
    (first.expand([n, block]) + within.reshape([1, block]).expand([n, block])).reshape([n * block])
}
