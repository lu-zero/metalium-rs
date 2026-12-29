//! A key/value cache laid by block of positions, for a sparse attention that chooses its keys by
//! block (`tt_kernels::block_cache`, `docs/adr/0009-sparse-attention-gathers-its-chosen-keys.md`):
//! positions written into it, chosen blocks taken from it as rows, and a chunk of queries each over
//! the blocks it chose.
//!
//! A cache of `blocks` blocks of `block` positions, of `kv` heads of `d` columns with
//! `block d = 1,024`, is a tensor `[1, 1, 32 blocks, 32 kv]` ([`block_cache_shape`]): head `h`'s
//! block `b` is its tile `(b, h)`, the `block x d` values in the tile's own order. No caller reads it
//! as that tensor. Each function here is one op on the card and, elsewhere and where the card's op
//! does not take the layouts it finds, Burn operations that give the same values.

use std::any::{Any, TypeId};

use burn_backend::{Backend, DType, Shape, TensorMetadata};
use burn_tensor::{Bool, IndexingUpdateOp, Int, Tensor, TensorPrimitive};

use crate::tensor::DramRef;
use crate::{TtBackend, TtTensor};

pub use tt_kernels::block_cache::blocks_fit;

pub(super) fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
    (Box::new(x) as Box<dyn Any>)
        .downcast::<T>()
        .ok()
        .map(|b| *b)
}

pub(super) fn float<B: Backend, const D: usize>(
    x: Tensor<B, D>,
) -> Option<B::FloatTensorPrimitive> {
    match x.into_primitive() {
        TensorPrimitive::Float(x) => Some(x),
        _ => None,
    }
}

pub(super) fn is<B: Backend, C: Backend>() -> bool {
    TypeId::of::<B>() == TypeId::of::<C>()
}

/// The shape of a cache of `max_len` positions, whole blocks of `block`, of `kv` heads.
pub fn block_cache_shape(max_len: usize, block: usize, kv: usize) -> [usize; 4] {
    assert_eq!(
        max_len % block,
        0,
        "{max_len} positions in blocks of {block}"
    );
    [1, 1, max_len / block * 32, kv * 32]
}

/// `[blocks, block, d]` of a cache of heads of `d` columns.
fn sizes<B: Backend>(cache: &Tensor<B, 4>, d: usize) -> [usize; 3] {
    let [one, also, rows, cols] = cache.dims();
    let block = tt_kernels::block_cache::TILE_VALUES / d.max(1);
    assert!(
        one * also == 1 && rows % 32 == 0 && cols % 32 == 0 && blocks_fit(block, d),
        "a cache laid by block of heads of {d} columns, not {:?}",
        cache.dims()
    );
    [rows / 32, block, cols / 32]
}

/// `n` blocks as they are stored (`[n, 1024 kv]`), as `[n, block, kv, d]`.
fn unlaid<B: Backend>(stored: Tensor<B, 2>, [block, kv, d]: [usize; 3]) -> Tensor<B, 4> {
    let n = stored.dims()[0];
    stored
        .reshape([n, 2, 16, kv, 2, 16])
        .permute([0, 3, 1, 4, 2, 5])
        .reshape([n, kv, block, d])
        .swap_dims(1, 2)
}

/// [`unlaid`]'s inverse.
fn laid<B: Backend>(x: Tensor<B, 4>) -> Tensor<B, 2> {
    let [n, block, kv, d] = x.dims();
    x.swap_dims(1, 2)
        .reshape([n, kv, 2, 2, 16, 16])
        .permute([0, 2, 4, 1, 3, 5])
        .reshape([n, kv * block * d])
}

/// `cache` with `new` (`[1, kv, t, d]`, the cache's dtype) at `positions` (`[t, 1]`, each once),
/// every other position's as it was.
pub fn write_block_cache<B: Backend>(
    cache: Tensor<B, 4>,
    positions: &Tensor<B, 2, Int>,
    new: Tensor<B, 4>,
) -> Tensor<B, 4> {
    let [one, kv, t, d] = new.dims();
    let [_, _, heads] = sizes(&cache, d);
    assert!(
        one == 1 && kv == heads && positions.dims() == [t, 1] && new.dtype() == cache.dtype(),
        "{:?} at {:?} into a cache of {heads} heads",
        new.dims(),
        positions.dims()
    );
    #[cfg(feature = "fusion")]
    if is::<B, crate::Tt>() {
        let (shape, dtype) = (cache.shape(), cache.dtype());
        let c = float(cast::<_, Tensor<crate::Tt, 4>>(cache).expect("Tt")).expect("a float cache");
        let n = float(cast::<_, Tensor<crate::Tt, 4>>(new).expect("Tt")).expect("float values");
        let p: Tensor<crate::Tt, 2, Int> = cast(positions.clone()).expect("Tt");
        let out = crate::fusion::custom::register(
            "burn-tt:write_block_cache",
            vec![c, n, p.into_primitive()],
            &[(shape, dtype)],
            std::sync::Arc::new(move |desc, h| {
                let ([c, n, p], [out]) = desc.as_fixed::<3, 1>();
                let c = h.get_float_tensor::<TtBackend>(c);
                let n = h.get_float_tensor::<TtBackend>(n);
                let p = h.get_int_tensor::<TtBackend>(p);
                let y = write_block_cache(
                    Tensor::<TtBackend, 4>::from_primitive(TensorPrimitive::Float(c)),
                    &Tensor::from_primitive(p),
                    Tensor::from_primitive(TensorPrimitive::Float(n)),
                );
                h.register_float_tensor::<TtBackend>(&out.id, float(y).expect("a float cache"));
            }),
        );
        let out = TensorPrimitive::Float(out.into_iter().next().expect("one output"));
        return cast(Tensor::<crate::Tt, 4>::from_primitive(out)).expect("Tt");
    }
    if is::<B, TtBackend>() {
        let _op = crate::report::enter("cache/write_blocks", true);
        let parts = || {
            let c = float(cast::<_, Tensor<TtBackend, 4>>(cache.clone())?)?;
            let n = float(cast::<_, Tensor<TtBackend, 4>>(new.clone())?)?;
            let p = cast::<_, Tensor<TtBackend, 2, Int>>(positions.clone())?.into_primitive();
            let y = write_native(c, &p, &n)?;
            crate::report::made(true);
            cast(Tensor::<TtBackend, 4>::from_primitive(
                TensorPrimitive::Float(y),
            ))
        };
        if let Some(y) = parts() {
            return y;
        }
    }
    let shape = cache.dims();
    let [blocks, block, kv] = sizes(&cache, d);
    let rows = unlaid(cache.reshape([blocks, 1024 * kv]), [block, kv, d]);
    let rows = rows.reshape([blocks * block, kv * d]).scatter_nd(
        positions.clone(),
        new.swap_dims(1, 2).reshape([t, kv * d]),
        IndexingUpdateOp::Assign,
    );
    laid(rows.reshape([blocks, block, kv, d])).reshape(shape)
}

/// A tensor of whole numbers as the mover reads it, along a row or down a column: its buffer and
/// whether down one.
fn indices(x: &TtTensor) -> Option<(DramRef, bool)> {
    let n = x.shape().num_elements();
    let d = match x.dram() {
        Some(d) if d.transposed && d.buffer.rows.min(d.buffer.cols) == 1 => {
            DramRef::of(d.buffer.clone(), false, d.generation)
        }
        _ => super::plain_dram(x),
    };
    let dims = [d.buffer.rows, d.buffer.cols];
    (dims == [1, n] || dims == [n, 1]).then_some((d, dims != [1, n]))
}

fn write_native(cache: TtTensor, positions: &TtTensor, new: &TtTensor) -> Option<TtTensor> {
    let device = cache.device;
    if !crate::server::supports_dram(device) || [positions.device, new.device] != [device; 2] {
        return None;
    }
    let s = new.shape().to_vec();
    let (kv, t, d) = (s[1], s[2], s[3]);
    let (shape, dtype) = (cache.shape(), cache.dtype());
    let c = super::plain_dram(&cache);
    let (at, _) = indices(positions)?;
    // Each head's rows where they lie, else made plain once.
    let lies = |x: &TtTensor| {
        let v = x.as_strided()?;
        let blocks = v.matrix_blocks(&s, &[1, kv])?;
        let ok = blocks.iter().all(|b| {
            let [r, c] = b.at;
            !b.transposed && c % 32 == 0 && (r % 32 == 0 || r % 32 + t <= 32)
        });
        ok.then(|| (v.src, blocks.iter().map(|b| b.at).collect::<Vec<_>>()))
    };
    let (values, heads) = lies(new).or_else(|| {
        new.to_dram();
        lies(new)
    })?;
    let half = |d: &DramRef| d.buffer.storage;
    if values.transposed || half(&values) != half(&c) {
        return None;
    }
    let ids = [c.buffer.id, at.buffer.id, values.buffer.id];
    // A state the open capture owns is written in place, its generation the write's.
    if c.buffer.parent.is_none() && crate::server::donated_since(c.buffer.id).is_some() {
        let generation = crate::server::write_blocks_into(device, ids, heads, d)
            .unwrap_or_else(|e| crate::unsupported::fail("write_block_cache", e));
        let own = DramRef::of(c.buffer.clone(), false, generation);
        return Some(TtTensor::on_device(own, shape, dtype, device));
    }
    let stored = [c.buffer.rows, c.buffer.cols];
    let (id, dims) = crate::server::write_blocks(device, ids, heads, d, stored);
    Some(super::device_result_shaped(device, id, dims, shape, dtype))
}

/// The blocks `ids` (`[n]`) of every head of `cache`, as an attention reads keys or values:
/// `[1, kv, n block, d]`, `ids`' in order. An id past the cache is the card's error.
pub fn take_blocks<B: Backend>(
    cache: Tensor<B, 4>,
    ids: &Tensor<B, 1, Int>,
    d: usize,
) -> Tensor<B, 4> {
    let ([blocks, block, kv], [n]) = (sizes(&cache, d), ids.dims());
    #[cfg(feature = "fusion")]
    if is::<B, crate::Tt>() {
        let dtype = cache.dtype();
        let c = float(cast::<_, Tensor<crate::Tt, 4>>(cache).expect("Tt")).expect("a float cache");
        let i: Tensor<crate::Tt, 1, Int> = cast(ids.clone()).expect("Tt");
        let out = crate::fusion::custom::register(
            "burn-tt:take_blocks",
            vec![c, i.into_primitive()],
            &[(Shape::new([1, kv, n * block, d]), dtype)],
            std::sync::Arc::new(move |desc, h| {
                let ([c, i], [out]) = desc.as_fixed::<2, 1>();
                let c = h.get_float_tensor::<TtBackend>(c);
                let i = h.get_int_tensor::<TtBackend>(i);
                let y = take_blocks(
                    Tensor::<TtBackend, 4>::from_primitive(TensorPrimitive::Float(c)),
                    &Tensor::from_primitive(i),
                    d,
                );
                h.register_float_tensor::<TtBackend>(&out.id, float(y).expect("float rows"));
            }),
        );
        let out = TensorPrimitive::Float(out.into_iter().next().expect("one output"));
        return cast(Tensor::<crate::Tt, 4>::from_primitive(out)).expect("Tt");
    }
    if is::<B, TtBackend>() {
        let _op = crate::report::enter("cache/take_blocks", true);
        let parts = || {
            let c = float(cast::<_, Tensor<TtBackend, 4>>(cache.clone())?)?;
            let i = cast::<_, Tensor<TtBackend, 1, Int>>(ids.clone())?.into_primitive();
            if !crate::server::supports_dram(c.device) || n * block % 32 != 0 {
                return None;
            }
            let (dc, di) = (super::plain_dram(&c), super::plain_dram(&i));
            let dims = [kv * n * block, d];
            let (id, dims) =
                crate::server::take_blocks(c.device, dc.buffer.id, di.buffer.id, d, dims);
            crate::report::made(true);
            let shape = Shape::new([1, kv, n * block, d]);
            let y = super::device_result_shaped(c.device, id, dims, shape, c.dtype());
            cast(Tensor::<TtBackend, 4>::from_primitive(
                TensorPrimitive::Float(y),
            ))
        };
        if let Some(y) = parts() {
            return y;
        }
    }
    let stored = cache.reshape([blocks, 1024 * kv]).select(0, ids.clone());
    unlaid(stored, [block, kv, d])
        .reshape([1, n * block, kv, d])
        .swap_dims(1, 2)
}

/// The shape of a chunk's attention over chosen blocks: `kv` heads of `d` columns, `per` query heads
/// each, over `ids` blocks a row.
#[derive(Clone, Copy, Debug)]
pub struct ChosenShape {
    pub kv: usize,
    pub per: usize,
    pub d: usize,
    pub ids: usize,
}

/// Whether [`attention_chosen`] is one op on `device` in this shape, for keys and values of `cache`'s
/// dtype: on the card, under the performance contract (its sums are another association than a
/// composition's). A caller that would mask a whole cache instead asks before it chooses.
pub fn attention_chosen_runs<B: Backend>(device: &B::Device, x: ChosenShape, cache: DType) -> bool {
    let tt = is::<B, TtBackend>();
    #[cfg(feature = "fusion")]
    let tt = tt || is::<B, crate::Tt>();
    let Some(&device) = (device as &dyn Any).downcast_ref::<crate::TtDevice>() else {
        return false;
    };
    tt && runs(device, x, cache)
}

fn runs(device: crate::TtDevice, x: ChosenShape, cache: DType) -> bool {
    use tt_kernels::tensor::Elem;
    let elem = match cache {
        DType::F32 => Elem::F32,
        DType::BF16 => Elem::BF16,
        _ => return false,
    };
    let shape = tt_kernels::chosen_attention::Shape {
        kv: x.kv,
        per: x.per,
        block: tt_kernels::block_cache::TILE_VALUES / x.d.max(1),
        d: x.d,
        scale: 1.0,
    };
    super::ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed)
        && crate::numerics::reorders(device)
        && crate::matmul_mode::effective(device) == crate::MatmulMode::Fast
        && crate::matmul_mode::fidelity_override().is_none()
        && crate::server::supports_batched_layout(device)
        && tt_kernels::chosen_attention::fits(&shape, x.ids, elem)
}

/// `softmax(q K^T scale, masked) V` where each of `t` positions has its own keys: `q` is
/// `[1, kv, per t, d]` F32 (a key/value head's query heads one after another), `k` and `v` the caches,
/// row `p` of `ids` (`[t, n]`) the blocks position `p` attends and of `skip` (`[t, n block]`) their
/// positions it does not. The result is `q`'s shape. What it costs does not follow the cache's
/// length.
///
/// One op on the card where [`attention_chosen_runs`]; else a gather of every row's keys, `t` times a
/// step's.
pub fn attention_chosen<B: Backend>(
    q: Tensor<B, 4>,
    [k, v]: [Tensor<B, 4>; 2],
    ids: &Tensor<B, 2, Int>,
    skip: &Tensor<B, 2, Bool>,
    scale: f64,
) -> Tensor<B, 4> {
    let ([one, kv, m, d], [t, n]) = (q.dims(), ids.dims());
    let [_, block, heads] = sizes(&k, d);
    assert!(
        one == 1 && kv == heads && m % t == 0 && skip.dims() == [t, n * block],
        "queries {:?}, ids {:?}, a mask {:?}, {heads} heads",
        q.dims(),
        ids.dims(),
        skip.dims()
    );
    #[cfg(feature = "fusion")]
    if is::<B, crate::Tt>() {
        let device: crate::TtDevice = cast(q.device()).expect("a Tt device");
        let numerics = crate::numerics::numerics(device).unwrap_or(crate::Numerics::Reference);
        let f = |x: Tensor<B, 4>| {
            float(cast::<_, Tensor<crate::Tt, 4>>(x).expect("Tt")).expect("a float operand")
        };
        let i: Tensor<crate::Tt, 2, Int> = cast(ids.clone()).expect("Tt");
        let s: Tensor<crate::Tt, 2, Bool> = cast(skip.clone()).expect("Tt");
        let out = crate::fusion::custom::register(
            "burn-tt:attention_chosen",
            vec![f(q), f(k), f(v), i.into_primitive(), s.into_primitive()],
            &[(Shape::new([1, kv, m, d]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([q, k, v, i, s], [out]) = desc.as_fixed::<5, 1>();
                let mut g = |x| {
                    Tensor::<TtBackend, 4>::from_primitive(TensorPrimitive::Float(
                        h.get_float_tensor::<TtBackend>(x),
                    ))
                };
                let (q, k, v) = (g(q), g(k), g(v));
                let i = Tensor::from_primitive(h.get_int_tensor::<TtBackend>(i));
                let s = Tensor::from_primitive(h.get_bool_tensor::<TtBackend>(s));
                let y = crate::numerics::with_numerics(numerics, || {
                    attention_chosen(q, [k, v], &i, &s, scale)
                });
                h.register_float_tensor::<TtBackend>(&out.id, float(y).expect("float rows"));
            }),
        );
        let out = TensorPrimitive::Float(out.into_iter().next().expect("one output"));
        return cast(Tensor::<crate::Tt, 4>::from_primitive(out)).expect("Tt");
    }
    if is::<B, TtBackend>() {
        let _op = crate::report::enter("attention/chosen", true);
        let parts = || {
            let f = |x: &Tensor<B, 4>| float(cast::<_, Tensor<TtBackend, 4>>(x.clone())?);
            let (tq, tk, tv) = (f(&q)?, f(&k)?, f(&v)?);
            let i = cast::<_, Tensor<TtBackend, 2, Int>>(ids.clone())?.into_primitive();
            let s = cast::<_, Tensor<TtBackend, 2, Bool>>(skip.clone())?.into_primitive();
            let device = tq.device;
            let x = ChosenShape {
                kv,
                per: m / t,
                d,
                ids: n,
            };
            if tq.dtype() != DType::F32 || tk.dtype() != tv.dtype() || !runs(device, x, tk.dtype())
            {
                return None;
            }
            let held = [&tq, &tk, &tv, &i, &s].map(super::plain_dram);
            let y = crate::server::attention_chosen(
                device,
                std::array::from_fn(|j| held[j].buffer.id),
                tt_kernels::chosen_attention::Shape {
                    kv,
                    per: m / t,
                    block,
                    d,
                    scale: scale as f32,
                },
                t,
            );
            crate::report::made(true);
            let y = super::device_result_shaped(device, y.0, y.1, q.shape(), DType::F32);
            cast(Tensor::<TtBackend, 4>::from_primitive(
                TensorPrimitive::Float(y),
            ))
        };
        if let Some(y) = parts() {
            return y;
        }
        let _charged = crate::report::charge(super::ATTENTION_COMPOSED);
        return gathered(q, [k, v], ids, skip, scale);
    }
    gathered(q, [k, v], ids, skip, scale)
}

/// [`attention_chosen`] in Burn's operations.
fn gathered<B: Backend>(
    q: Tensor<B, 4>,
    [k, v]: [Tensor<B, 4>; 2],
    ids: &Tensor<B, 2, Int>,
    skip: &Tensor<B, 2, Bool>,
    scale: f64,
) -> Tensor<B, 4> {
    let ([_, kv, m, d], [t, n]) = (q.dims(), ids.dims());
    let (per, keys) = (m / t, skip.dims()[1]);
    let ids = ids.clone().reshape([t * n]);
    let own = |x: Tensor<B, 4>| {
        take_blocks(x, &ids, d)
            .reshape([kv, t, keys, d])
            .cast(DType::F32)
    };
    let (k, v) = (own(k), own(v));
    let q = q.reshape([kv, per, t, d]).swap_dims(1, 2);
    let mask = skip
        .clone()
        .reshape([1, t, 1, keys])
        .expand([kv, t, per, keys]);
    let scores = q
        .matmul(k.swap_dims(2, 3))
        .mul_scalar(scale)
        .mask_fill(mask, f32::NEG_INFINITY);
    burn_tensor::activation::softmax(scores, 3)
        .matmul(v)
        .swap_dims(1, 2)
        .reshape([1, kv, m, d])
}
