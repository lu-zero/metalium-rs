//! Attention over many positions for a head whose scores are bounded, one kernel a block of keys.

use super::*;

/// Keys and values an [`attention_bounded`] reads: a cache's, or a chunk's own.
#[derive(Clone, Debug)]
pub struct BoundedKeys<B: burn_backend::Backend> {
    /// `[b, kv, l, d]` and `[b, kv, l, dv]`, F32 or BF16.
    pub k: burn_tensor::Tensor<B, 4>,
    pub v: burn_tensor::Tensor<B, 4>,
    /// Added to the scores before the scale, of the keys' dtype: zero for a key seen and
    /// [`BOUNDED_MASKED`] for one that is not. `None`: every key is seen.
    pub bias: Option<BoundedBias<B>>,
}

/// The bias of an [`attention_bounded`]'s keys, a row a key.
#[derive(Clone, Debug)]
pub enum BoundedBias<B: burn_backend::Backend> {
    /// `[l, 1]`: every query alike.
    Shared(burn_tensor::Tensor<B, 2>),
    /// `[l, t]`: column `r` each head's row `r`.
    Position(burn_tensor::Tensor<B, 2>),
    /// `[l, b]`: column `s` every query of sequence `s`.
    Sequence(burn_tensor::Tensor<B, 2>),
    /// `[l, 32 b]`: column `32 s + r` row `r` of every tile of sequence `s`'s queries.
    Tile(burn_tensor::Tensor<B, 2>),
}

impl<B: burn_backend::Backend> BoundedBias<B> {
    fn tensor(&self) -> &burn_tensor::Tensor<B, 2> {
        match self {
            Self::Shared(x) | Self::Position(x) | Self::Sequence(x) | Self::Tile(x) => x,
        }
    }
}

/// Which [`BoundedBias`] a tensor is.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum BiasKind {
    Shared,
    Position,
    Sequence,
    Tile,
}

impl BiasKind {
    fn of<B: burn_backend::Backend>(bias: &BoundedBias<B>) -> Self {
        match bias {
            BoundedBias::Shared(_) => Self::Shared,
            BoundedBias::Position(_) => Self::Position,
            BoundedBias::Sequence(_) => Self::Sequence,
            BoundedBias::Tile(_) => Self::Tile,
        }
    }

    #[cfg(feature = "fusion")]
    fn over<B: burn_backend::Backend>(self, x: burn_tensor::Tensor<B, 2>) -> BoundedBias<B> {
        match self {
            Self::Shared => BoundedBias::Shared(x),
            Self::Position => BoundedBias::Position(x),
            Self::Sequence => BoundedBias::Sequence(x),
            Self::Tile => BoundedBias::Tile(x),
        }
    }

    /// Its columns for `b` sequences of `t` positions.
    pub(super) fn cols(self, [b, t]: [usize; 2]) -> usize {
        match self {
            Self::Shared => 1,
            Self::Position => t,
            Self::Sequence => b,
            Self::Tile => 32 * b,
        }
    }
}

/// The bias of a key a query does not see.
pub const BOUNDED_MASKED: f32 = tt_kernels::attention_bounded::MASKED;

/// Attention over many positions for a head whose scores are bounded, one kernel a block of keys
/// (`tt_kernels::attention_bounded`): `q` `[b, h, t, d]`, `t` whole tile rows, each key/value
/// head's `h / kv` query heads together, against the keys of every segment: `softmax((q k^T + bias)
/// scale) v`, `[b, h, t, dv]`. On the card the queries are read where they lie if each head's are
/// whole tiles of a buffer (a projection's columns), and the result lies as a projection reads it,
/// a position's heads along one row.
///
/// **The caller answers for the bound**: `|q k^T scale| <=` [`tt_kernels::attention_bounded::MAX_SCORE`]
/// for every query and key (normed ones, say), and every query sees a key. The performance
/// contract's. `None` on another backend, under the reference contract, or where the card's op
/// does not take the shapes (named, `attention_fallbacks_named`): the caller composes. In `Tt`'s
/// fusion stream one custom op.
pub fn attention_bounded<B: burn_backend::Backend>(
    q: &burn_tensor::Tensor<B, 4>,
    segments: &[BoundedKeys<B>],
    scale: f64,
) -> Option<burn_tensor::Tensor<B, 4>> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    if !ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed) || segments.is_empty() {
        return None;
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        type Fused = burn_fusion::FusionTensor<crate::fusion::TtFusionRuntime>;
        fn fused<B: burn_backend::Backend, const D: usize>(x: &Tensor<B, D>) -> Option<Fused> {
            let x: Tensor<crate::Tt, D> = cast(x.clone())?;
            match x.into_primitive() {
                TensorPrimitive::Float(x) => Some(x),
                _ => None,
            }
        }
        let dev: &dyn Any = &q.device();
        let numerics = dev
            .downcast_ref::<crate::TtDevice>()
            .and_then(|&d| crate::numerics::numerics(d).ok())
            .unwrap_or(crate::Numerics::Reference);
        if numerics != crate::Numerics::Performance {
            return None;
        }
        let [b, h, t, _] = q.dims();
        let dv = segments[0].v.dims()[3];
        let mut inputs = vec![fused(q)?];
        for s in segments {
            inputs.extend([fused(&s.k)?, fused(&s.v)?]);
            if let Some(bias) = &s.bias {
                inputs.push(fused(bias.tensor())?);
            }
        }
        let kinds: Vec<Option<BiasKind>> = segments
            .iter()
            .map(|s| s.bias.as_ref().map(BiasKind::of))
            .collect();
        let outs = crate::fusion::custom::register(
            "burn-tt:attention_bounded",
            inputs,
            &[(burn_backend::Shape::new([b, h, t, dv]), DType::F32)],
            std::sync::Arc::new(move |desc, handles| {
                let mut ins = desc.inputs.iter();
                let mut next = || {
                    let x = ins.next().expect("an operand a declared input");
                    TensorPrimitive::Float(handles.get_float_tensor::<crate::TtBackend>(x))
                };
                let q = Tensor::from_primitive(next());
                let segments: Vec<BoundedKeys<crate::TtBackend>> = kinds
                    .iter()
                    .map(|kind| BoundedKeys {
                        k: Tensor::from_primitive(next()),
                        v: Tensor::from_primitive(next()),
                        bias: kind.map(|kind| kind.over(Tensor::from_primitive(next()))),
                    })
                    .collect();
                let y = crate::numerics::with_numerics(numerics, || {
                    attention_bounded(&q, &segments, scale).unwrap_or_else(|| {
                        let _charged = crate::report::charge(ATTENTION_COMPOSED);
                        attention_bounded_folded(q, &segments, scale)
                    })
                });
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("a float attention")
                };
                handles.register_float_tensor::<crate::TtBackend>(&desc.outputs[0].id, y);
            }),
        );
        return cast::<_, Tensor<B, 4>>(Tensor::<crate::Tt, 4>::from_primitive(
            TensorPrimitive::Float(outs.into_iter().next()?),
        ));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    fn native<B: burn_backend::Backend, const D: usize>(x: &Tensor<B, D>) -> Option<TtTensor> {
        let x: Tensor<crate::TtBackend, D> = cast(x.clone())?;
        match x.into_primitive() {
            TensorPrimitive::Float(x) => Some(x),
            _ => None,
        }
    }
    let tq = native(q)?;
    if !crate::server::supports_dram(tq.device) {
        return None;
    }
    let segments = segments
        .iter()
        .map(|s| {
            let bias = match &s.bias {
                Some(b) => Some((native(b.tensor())?, BiasKind::of(b))),
                None => None,
            };
            Some((native(&s.k)?, native(&s.v)?, bias))
        })
        .collect::<Option<Vec<_>>>()?;
    let _op = crate::report::enter("attention/bounded", true);
    let y = module::attention_bounded_rows(&tq, &segments, scale)?;
    crate::report::made(true);
    cast::<_, Tensor<B, 4>>(Tensor::<crate::TtBackend, 4>::from_primitive(
        TensorPrimitive::Float(y),
    ))
}

/// Whether [`attention_bounded`] is an op of `device`'s: a `burn-tt` device with GDDR execution
/// under the performance contract (a trace's capture included). What a caller asks before it makes
/// the biases.
pub fn attention_bounded_on<B: burn_backend::Backend>(device: &B::Device) -> bool {
    let device: &dyn std::any::Any = device;
    ATTENTION_ROWS.load(std::sync::atomic::Ordering::Relaxed)
        && device
            .downcast_ref::<crate::TtDevice>()
            .is_some_and(|&d| crate::server::supports_dram(d) && crate::numerics::reorders(d))
}

/// [`attention_bounded`]'s composition, whose rounding is not the op's: the segments' keys end to
/// end, a softmax over the biased scores, the product with the values (all widened to F32).
pub fn attention_bounded_folded<B: burn_backend::Backend>(
    q: burn_tensor::Tensor<B, 4>,
    segments: &[BoundedKeys<B>],
    scale: f64,
) -> burn_tensor::Tensor<B, 4> {
    use burn_tensor::Tensor;
    let [b, h, t, d] = q.dims();
    let kv = segments[0].k.dims()[1];
    let m = h / kv * t;
    let q = q.reshape([b, kv, m, d]);
    let scores = segments.iter().map(|s| {
        let l = s.k.dims()[2];
        let y = q
            .clone()
            .matmul(s.k.clone().cast(DType::F32).swap_dims(2, 3));
        match &s.bias {
            None => y,
            Some(bias) => {
                let columns = bias.tensor().clone().cast(DType::F32).swap_dims(0, 1);
                let bias = match bias {
                    BoundedBias::Shared(_) => columns.reshape([1, 1, 1, l]),
                    BoundedBias::Position(_) => columns.reshape([1, 1, t, l]),
                    BoundedBias::Sequence(_) => columns.reshape([b, 1, 1, l]),
                    BoundedBias::Tile(_) => {
                        columns.reshape([b, 1, 32, l]).repeat_dim(2, t.div_ceil(32))
                    }
                };
                let y = y.reshape([b, h, t, l]) + bias;
                y.reshape([b, kv, m, l])
            }
        }
    });
    let s = Tensor::cat(scores.collect(), 3).mul_scalar(scale);
    let v = segments.iter().map(|s| s.v.clone().cast(DType::F32));
    let v = Tensor::cat(v.collect(), 2);
    burn_tensor::activation::softmax(s, 3)
        .matmul(v)
        .reshape([b as i32, h as i32, t as i32, -1])
}
