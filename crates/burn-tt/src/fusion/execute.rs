//! Running a fused graph: each chain or graph as its one op, or its operations as themselves.

use burn_backend::ops::{ActivationOps, FloatTensorOps};
use burn_backend::DType;
use burn_ir::TensorIr;

use super::chain::{ChainKind, ChainMatch};
use super::dag::{DagMatch, DagSrc};
use super::{count, TtFusionRuntime};
use crate::{TtBackend, TtHandle};

/// The global tensor for `relative`, read with `relative`'s status. The context's global
/// description carries the status of the id's last use in the whole converted stream, which
/// may be a read after this optimization: taking it would consume a handle still needed.
pub(super) fn global(
    context: &burn_fusion::stream::Context<TtHandle>,
    relative: &TensorIr,
) -> TensorIr {
    let mut global = context
        .tensors
        .get(&relative.id)
        .cloned()
        .unwrap_or_else(|| relative.clone());
    global.status = relative.status;
    global
}

/// Runs an optimization's operations one by one: its pattern did not hold at execution.
pub(super) fn run_unfused(
    len: usize,
    context: &mut burn_fusion::stream::Context<TtHandle>,
    execution: &burn_fusion::stream::OrderedExecution<TtFusionRuntime>,
) {
    for index in 0..len {
        execution
            .operation_within_optimization(index)
            .execute(&mut context.handles);
    }
}

/// Whether a chain whose scalars held runs as its op: an L2 clip only where its comparison's and
/// its fill's bounds are one value and the fused factor applies to its input (else its
/// operations run as themselves, as the stream would have run them). The input is looked at, not
/// taken.
pub(super) fn chain_runs(
    m: &ChainMatch,
    bound: &[f64],
    context: &mut burn_fusion::stream::Context<TtHandle>,
) -> bool {
    match m.kind {
        ChainKind::L2Clip => {
            let (cap, fill) = (bound[2], bound[3]);
            let mut x = global(context, &m.inputs[0]);
            x.status = burn_ir::TensorStatus::ReadOnly;
            let x = context.handles.get_float_tensor::<TtBackend>(&x);
            cap.to_bits() == fill.to_bits() && crate::ops::float::l2_clip_applies(&x, cap as f32)
        }
        // Where its knob is on (a plan explored with it on may run after it is turned off); its
        // input, which an operation before the chain may make, is looked at in `execute_chain`.
        ChainKind::Softmax => crate::ops::softmax_short(),
        ChainKind::PickNormalize => crate::ops::pick_normalize(),
        ChainKind::SumProducts => crate::ops::route_joined(),
        _ => true,
    }
}

/// Runs a chain whose scalars held: the operation it composes, on `TtBackend`.
/// `bound`: the values of its bound scalars ([`ChainMatch::bind`]).
pub(super) fn execute_chain(
    m: &ChainMatch,
    bound: &[f64],
    context: &mut burn_fusion::stream::Context<TtHandle>,
    execution: &burn_fusion::stream::OrderedExecution<TtFusionRuntime>,
) {
    for index in 0..m.lead {
        execution
            .operation_within_optimization(index)
            .execute(&mut context.handles);
    }
    if matches!(m.kind, ChainKind::Softmax) {
        // The row must take the one op; else the chain's operations as the stream recorded them.
        let mut x = global(context, &m.inputs[0]);
        x.status = burn_ir::TensorStatus::ReadOnly;
        let x = context.handles.get_float_tensor::<TtBackend>(&x);
        if !crate::ops::activation::softmax_short_applies(&x) {
            for index in m.lead..m.num_ops {
                execution
                    .operation_within_optimization(index)
                    .execute(&mut context.handles);
            }
            return;
        }
    }
    if matches!(m.kind, ChainKind::PickNormalize) {
        // Its indices are integers: looked at first, taken only if the one op runs; else the
        // chain's operations as the stream recorded them.
        let peek = |context: &mut burn_fusion::stream::Context<TtHandle>, k: usize| {
            let mut t = global(context, &m.inputs[k]);
            t.status = burn_ir::TensorStatus::ReadOnly;
            t
        };
        let (x, ids) = (peek(context, 0), peek(context, 1));
        let x = context.handles.get_float_tensor::<TtBackend>(&x);
        let ids = context.handles.get_int_tensor::<TtBackend>(&ids);
        // Converted as `float_add_scalar` and `float_mul_scalar` convert them.
        let (eps, scale) = (
            bound.first().map(|&v| v as f32),
            bound.get(1).map(|&v| v as f32),
        );
        let fused = {
            let _op = crate::report::enter(m.kind.name(), true);
            crate::ops::pick_normalize_native(&x, &ids, eps, scale)
        };
        let Some(result) = fused else {
            for index in m.lead..m.num_ops {
                execution
                    .operation_within_optimization(index)
                    .execute(&mut context.handles);
            }
            return;
        };
        count(m.kind.name());
        // Taken as the stream would take them (a last read frees its handle).
        let x = global(context, &m.inputs[0]);
        let _ = context.handles.get_float_tensor::<TtBackend>(&x);
        let ids = global(context, &m.inputs[1]);
        let _ = context.handles.get_int_tensor::<TtBackend>(&ids);
        let out = global(context, &m.out);
        context
            .handles
            .register_float_tensor::<TtBackend>(&out.id, result);
        for &index in &m.drops {
            execution
                .operation_within_optimization(index)
                .execute(&mut context.handles);
        }
        return;
    }
    count(m.kind.name());
    let inputs: Vec<_> = m
        .inputs
        .iter()
        .map(|t| {
            let t = global(context, t);
            context.handles.get_float_tensor::<TtBackend>(&t)
        })
        .collect();
    let result = match m.kind {
        // The generated dispatch: BF16 and block-float inputs widen and round exactly as
        // Burn's composition's casts do.
        ChainKind::Sigmoid => TtBackend::sigmoid(inputs[0].clone()),
        // One SFPU pass where the separate ops would be SFPU ops on plain F32 (the same
        // instructions, so the same bits), else those ops.
        ChainKind::Silu | ChainKind::SiluMul => {
            let x = &inputs[0];
            let y = inputs.get(1);
            let fused = {
                let _op = crate::report::enter(m.kind.name(), true);
                crate::ops::float::float_silu_mul(x, y)
            };
            fused.unwrap_or_else(|| {
                let s = TtBackend::sigmoid(x.clone());
                let t = TtBackend::float_mul(x.clone(), s);
                match y {
                    Some(y) => TtBackend::float_mul(t, y.clone()),
                    None => t,
                }
            })
        }
        // One kernel where the separate ops would be SFPU ops on plain F32 and the row fits a
        // job, else those ops: `eps` converted as `float_add_scalar` converts it.
        // One SFPU pass where the separate ops would be SFPU ops on plain F32, else those ops.
        ChainKind::MulAdd => {
            let first = TtBackend::float_mul(inputs[0].clone(), inputs[1].clone());
            let (c, d) = (&inputs[2], &inputs[3]);
            let fused = {
                let _op = crate::report::enter(m.kind.name(), true);
                crate::ops::float::float_mul_add(c, d, &first)
            };
            fused.unwrap_or_else(|| {
                TtBackend::float_add(first, TtBackend::float_mul(c.clone(), d.clone()))
            })
        }
        // The factor in one op, then the product ([`chain_runs`] has checked it applies).
        ChainKind::L2Clip => {
            let [eps, scale, cap] = [bound[0], bound[1], bound[2]].map(|v| v as f32);
            let _op = crate::report::enter(m.kind.name(), true);
            crate::ops::float::float_l2_clip(&inputs[0], eps, scale, cap)
                .expect("checked by `chain_runs`")
        }
        // One op, bit for bit the five, or the six with the scale (a bound scalar, converted as
        // `float_mul_scalar` converts it); [`chain_runs`] has checked it applies.
        ChainKind::Softmax => {
            let scale = bound.first().map(|&v| v as f32);
            let _op = crate::report::enter(m.kind.name(), true);
            crate::ops::activation::softmax_short_last(&inputs[0], scale)
                .expect("checked by `chain_runs`")
        }
        ChainKind::PickNormalize => unreachable!("run above"),
        // One op where the separate ones would be SFPU ops on plain F32 and the column fits,
        // else those ops.
        ChainKind::SumProducts => {
            let (x, w) = (&inputs[0], &inputs[1]);
            let fused = {
                let _op = crate::report::enter(m.kind.name(), true);
                crate::ops::sum_products_native(x, w)
            };
            fused.unwrap_or_else(|| {
                TtBackend::float_sum_dim(TtBackend::float_mul(x.clone(), w.clone()), 0)
            })
        }
        ChainKind::RmsNorm => {
            let x = &inputs[0];
            let eps = bound[0];
            let fused = {
                let _op = crate::report::enter(m.kind.name(), true);
                crate::ops::float::float_rms_norm(x, eps as f32)
            };
            fused.unwrap_or_else(|| {
                use burn_backend::TensorMetadata;
                let last = x.shape().num_dims() - 1;
                let squares = TtBackend::float_mul(x.clone(), x.clone());
                let mean = TtBackend::float_mean_dim(squares, last);
                let shifted = TtBackend::float_add_scalar(mean, eps.into());
                let rms = TtBackend::float_sqrt(shifted);
                TtBackend::float_div(x.clone(), rms)
            })
        }
    };
    let out = global(context, &m.out);
    context
        .handles
        .register_float_tensor::<TtBackend>(&out.id, result);
    for &index in &m.drops {
        execution
            .operation_within_optimization(index)
            .execute(&mut context.handles);
    }
}

/// Runs an element-wise graph ([`dag`]) as the ops [`tt_kernels::sfpu::chain::plan`] cuts it
/// into, where its scalars hold and every operand is plain F32 in `ElementwiseMode::Sfpu` (where
/// each op is bit for bit the ops it stands for); else its operations as themselves.
pub(super) fn execute_dag(
    m: &DagMatch,
    context: &mut burn_fusion::stream::Context<TtHandle>,
    execution: &burn_fusion::stream::OrderedExecution<TtFusionRuntime>,
) {
    use burn_backend::TensorMetadata;
    use tt_kernels::sfpu::chain::{self as sfpu_chain, Src};
    // The ops passed over before the graph run first, as themselves: the graph reads their
    // results.
    for index in 0..m.lead {
        execution
            .operation_within_optimization(index)
            .execute(&mut context.handles);
    }
    let unfused = |context: &mut burn_fusion::stream::Context<TtHandle>| {
        for index in m.lead..m.num_ops {
            execution
                .operation_within_optimization(index)
                .execute(&mut context.handles);
        }
    };
    // Each operand's and link's real shape: a link of the split view (`[.., k, w]`) computes the
    // graph's matrix (`[.., k w]`) as it lies.
    let real = |t: &burn_ir::TensorIr| global(context, t).shape.to_vec();
    let input_shapes: Vec<Vec<usize>> = m.inputs.iter().map(real).collect();
    let split = m.split.as_ref().map(|(f, v)| (real(f), real(v)));
    let link_shapes: Vec<Vec<usize>> = m
        .links
        .iter()
        .map(|l| match &split {
            Some((f, v)) if real(&l.out) == *v => f.clone(),
            _ => real(&l.out),
        })
        .collect();
    // Column blocks: the split view `[.., k, w]` of `[.., k w]`, `w` whole tiles, each such
    // operand `[.., k]`. Their tiles a block, else the ops run as themselves.
    let by = match &split {
        Some((f, v)) if !m.blocks.is_empty() => {
            let r = f.len();
            let ok = r >= 1
                && v.len() == r + 1
                && v[..r - 1] == f[..r - 1]
                && v[r - 1] * v[r] == f[r - 1]
                && v[r] % 32 == 0
                && m.blocks.iter().all(|&k| input_shapes[k] == v[..r]);
            if !ok {
                return unfused(context);
            }
            v[r] / 32
        }
        _ => 0,
    };
    let shape_of = |a: DagSrc| match a {
        DagSrc::Input(k) => &input_shapes[k],
        DagSrc::Link(k) => &link_shapes[k],
    };
    let scalars = &context.scalars;
    let graph = m.graph(
        |id| {
            scalars
                .get(&burn_fusion::stream::ScalarId { value: id })
                .copied()
        },
        |j| {
            let s = shape_of(m.links[j].args[0]);
            Some(s[s.len().checked_sub(2)?] as f32)
        },
    );
    let Some(graph) = graph else {
        return unfused(context);
    };
    // Looked at, not taken, until the graph is known to run.
    let peek: Vec<crate::TtTensor> = m
        .inputs
        .iter()
        .map(|t| {
            let mut g = global(context, t);
            g.status = burn_ir::TensorStatus::ReadOnly;
            context.handles.get_float_tensor::<TtBackend>(&g)
        })
        .collect();
    let device = peek[0].device;
    let plain = |t: &crate::TtTensor| {
        t.dtype() == DType::F32
            && t.storage_format() == crate::storage::StorageFormat::F32
            && t.device == device
            && crate::tensor::stored_dims(&t.shape().to_vec()).is_some()
    };
    if !(peek.iter().all(plain)
        && crate::server::supports_dram(device)
        && matches!(
            crate::server::elementwise_mode(device),
            crate::ElementwiseMode::Sfpu
        ))
    {
        return unfused(context);
    }
    drop(peek);
    // Every row count a run may be built for: each tensor's rows of a tile.
    let mut rows: Vec<u32> = input_shapes
        .iter()
        .chain(&link_shapes)
        .filter_map(|s| crate::tensor::stored_dims(s))
        .map(|[r, _]| r.min(32) as u32)
        .collect();
    rows.sort_unstable();
    rows.dedup();
    let fits = |kind: u32| {
        let col = sfpu_chain::get(kind).is_some_and(|c| c.inputs() == 2 && c.reduces().is_none());
        rows.iter().all(|&r| {
            let at = tt_kernels::tensor::eltwise_rows(kind, r as usize);
            sfpu_chain::fits(kind, at)
                && (!col || sfpu_chain::fits_as(kind, at, tt_kernels::sfpu::ops::Broadcast::Col))
        })
    };
    let segments = sfpu_chain::plan(&graph, fits);
    let inputs: Vec<crate::TtTensor> = m
        .inputs
        .iter()
        .map(|t| {
            let g = global(context, t);
            context.handles.get_float_tensor::<TtBackend>(&g)
        })
        .collect();
    count("tt_chain");
    let mut values: Vec<Option<crate::TtTensor>> = vec![None; graph.links.len()];
    {
        let _op = crate::report::enter("tt_chain", true);
        for seg in &segments {
            let value = |values: &[Option<crate::TtTensor>], a: Src| match a {
                Src::Input(k) => inputs[k].clone(),
                Src::Link(k) => values[k].clone().expect("an earlier run's result"),
            };
            let out_shape = burn_backend::Shape::from(link_shapes[seg.links.end - 1].clone());
            let args: Vec<crate::TtTensor> = seg.args.iter().map(|&a| value(&values, a)).collect();
            let refs: Vec<&crate::TtTensor> = args.iter().collect();
            let block_at: Vec<usize> = seg
                .args
                .iter()
                .enumerate()
                .filter(|(_, a)| matches!(a, Src::Input(k) if m.blocks.contains(k)))
                .map(|(p, _)| p)
                .collect();
            // The graph's end, rounded to BF16 as it is packed.
            let ends = m.rounded.is_some() && seg.links.end == graph.links.len();
            let to = ends.then_some(DType::BF16);
            let fused = match (seg.links.len(), block_at.as_slice()) {
                (1, _) => None,
                (_, []) => chain_op(seg.kind, &refs, out_shape, to, &fits),
                (_, &[p]) => chain_spread_op(seg.kind, &refs, p, by, out_shape, &fits),
                _ => None,
            };
            match fused {
                Some(out) => {
                    count("tt_chain_ops");
                    values[seg.links.end - 1] = Some(out);
                }
                // The run's links one by one, as the separate ops would run.
                None => {
                    for k in seg.links.clone() {
                        let l = &graph.links[k];
                        let args: Vec<crate::TtTensor> =
                            l.args.iter().map(|&a| value(&values, a)).collect();
                        let refs: Vec<&crate::TtTensor> = args.iter().collect();
                        let block = l
                            .args
                            .iter()
                            .position(|a| matches!(a, Src::Input(i) if m.blocks.contains(i)));
                        values[k] = Some(match (block, &split) {
                            (Some(p), Some((f, v))) => block_link_op(l, &refs, p, f, v),
                            _ => link_op(l, &refs),
                        });
                        count("tt_chain_ops");
                    }
                }
            }
            if ends {
                // Already BF16 where the run rounded it: no cast then.
                let end = values[seg.links.end - 1].take().expect("made above");
                values[seg.links.end - 1] = Some(crate::ops::cast_native(end, DType::BF16));
            }
        }
    }
    for (t, src) in &m.outputs {
        let tensor = match *src {
            DagSrc::Input(k) => inputs[k].clone(),
            DagSrc::Link(k) => values[k].clone().expect("an output ends a run"),
        };
        let g = global(context, t);
        // An alias of another shape (the split view's, a column block's) is the value reshaped.
        let tensor = match burn_backend::TensorMetadata::shape(&tensor) == g.shape {
            true => tensor,
            false => {
                <TtBackend as FloatTensorOps<TtBackend>>::float_reshape(tensor, g.shape.clone())
            }
        };
        context
            .handles
            .register_float_tensor::<TtBackend>(&g.id, tensor);
    }
    for &index in &m.drops {
        execution
            .operation_within_optimization(index)
            .execute(&mut context.handles);
    }
}

/// A run of several links as one op on `args` (its result `out`): the same shape, a column as its
/// second operand (its first, the chain's operands swapped), or a row sum's rows
/// ([`crate::ops::float::float_chain_f32`]); `None` where none holds. `to`: the element type asked
/// for, which a run of one shape makes itself; another's result is F32.
fn chain_op(
    kind: u32,
    args: &[&crate::TtTensor],
    out: burn_backend::Shape,
    to: Option<DType>,
    fits: &dyn Fn(u32) -> bool,
) -> Option<crate::TtTensor> {
    use burn_backend::TensorMetadata;
    use tt_kernels::sfpu::chain::{self as sfpu_chain, Chain, Link, Src};
    let same = args.iter().all(|t| t.shape() == args[0].shape());
    if same && out == args[0].shape() {
        let chain = sfpu_chain::get(kind)?;
        if chain.reduces().is_none() {
            return crate::ops::float::float_eltwise_f32_as(kind, [0.0; 2], args, to);
        }
    }
    if let Some(t) = crate::ops::float::float_chain_f32(kind, args, out.clone()) {
        return Some(t);
    }
    // A column first: the chain with its two operands swapped, the column second.
    let chain = sfpu_chain::get(kind)?;
    if args.len() != 2 || chain.reduces().is_some() {
        return None;
    }
    let swap = |a: Src| match a {
        Src::Input(k) => Src::Input(1 - k),
        a => a,
    };
    let links = chain
        .links()
        .iter()
        .map(|l| {
            Link::new(
                l.kind,
                l.scalars(),
                l.args.iter().map(|&a| swap(a)).collect(),
            )
        })
        .collect();
    let swapped = sfpu_chain::intern(Chain::new(2, links).ok()?)?;
    if !fits(swapped) {
        return None;
    }
    crate::ops::float::float_chain_f32(swapped, &[args[1], args[0]], out)
}

/// A run of several links as one op on `args` (its result `out`, the graph's matrix) where
/// `args[p]` is a column-block operand (`[.., k]`, each of its columns a block of `by` tiles of
/// the others' last dimension): `args[p]` spread on the card
/// ([`crate::server::spread_cols`]), then the run's chain with it last
/// ([`crate::server::eltwise_spread`]), bit for bit the run's links over `args[p]` broadcast.
/// `None` where that does not hold: the caller runs the links.
fn chain_spread_op(
    kind: u32,
    args: &[&crate::TtTensor],
    p: usize,
    by: usize,
    out: burn_backend::Shape,
    fits: &dyn Fn(u32) -> bool,
) -> Option<crate::TtTensor> {
    use burn_backend::TensorMetadata;
    use tt_kernels::sfpu::chain::{self as sfpu_chain, Chain, Link, Src};
    let chain = sfpu_chain::get(kind)?;
    let n = args.len();
    if !(2..=3).contains(&n) || chain.inputs() != n || chain.reduces().is_some() || by == 0 {
        return None;
    }
    // The column blocks last: the chain with its operands renumbered.
    let order: Vec<usize> = (0..n).filter(|&k| k != p).chain([p]).collect();
    let kind = match p == n - 1 {
        true => kind,
        false => {
            let to = |k: usize| order.iter().position(|&o| o == k).expect("an operand");
            let links = chain
                .links()
                .iter()
                .map(|l| {
                    let args = l
                        .args
                        .iter()
                        .map(|&a| match a {
                            Src::Input(k) => Src::Input(to(k)),
                            a => a,
                        })
                        .collect();
                    Link::new(l.kind, l.scalars(), args)
                })
                .collect();
            sfpu_chain::intern(Chain::new(n, links).ok()?)?
        }
    };
    if !fits(kind) {
        return None;
    }
    let args: Vec<&crate::TtTensor> = order.iter().map(|&k| args[k]).collect();
    let (whole, blocks) = args.split_at(n - 1);
    let device = whole[0].device;
    let plain = |t: &&crate::TtTensor| {
        t.dtype() == DType::F32
            && t.storage_format() == crate::storage::StorageFormat::F32
            && t.device == device
            && t.is_storable()
    };
    let stored = |t: &crate::TtTensor| crate::tensor::stored_dims(&t.shape().to_vec());
    let dims = stored(whole[0])?;
    let w = stored(blocks[0])?;
    let tiles = dims[1] / 32;
    if !args.iter().all(plain)
        || !whole.iter().all(|t| t.shape() == out)
        || dims[1] % 32 != 0
        || tiles != w[1] * by
        || w[0] != dims[0]
        || !crate::server::supports_dram(device)
        || !matches!(
            crate::server::elementwise_mode(device),
            crate::ElementwiseMode::Sfpu
        )
    {
        return None;
    }
    let spread_dims = [dims[0].div_ceil(32) * w[1] * 32, 32];
    let source = crate::ops::plain_dram(blocks[0]);
    let (spread, _) = crate::server::spread_cols(device, source.buffer.id, spread_dims);
    drop(source);
    let drams: Vec<_> = whole.iter().map(|t| crate::ops::plain_dram(t)).collect();
    let ids: Vec<_> = drams.iter().map(|d| d.buffer.id).collect();
    let op = tt_kernels::tensor::Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    };
    let (id, got) = match n {
        2 => crate::server::eltwise_spread(device, op, ids[0], Some(spread), None, [by, 0], dims),
        _ => crate::server::eltwise_spread(
            device,
            op,
            ids[0],
            Some(ids[1]),
            Some(spread),
            [0, by],
            dims,
        ),
    };
    drop(drams);
    crate::server::free(device, spread);
    count("tt_chain_blocks");
    Some(crate::ops::device_result_shaped(
        device,
        id,
        got,
        out,
        DType::F32,
    ))
}

/// A column-block link (`args[p]` an operand `[.., k]`) as the ops it stands for: the other
/// operand (the graph's matrix `f`) reshaped to the split view `v`, `args[p]` to `[.., k, 1]`,
/// the backend's broadcast op in the link's operand order, and its result reshaped back.
fn block_link_op(
    l: &tt_kernels::sfpu::chain::Link,
    args: &[&crate::TtTensor],
    p: usize,
    f: &[usize],
    v: &[usize],
) -> crate::TtTensor {
    let ops = |t: crate::TtTensor, s: &[usize]| {
        <TtBackend as FloatTensorOps<TtBackend>>::float_reshape(
            t,
            burn_backend::Shape::from(s.to_vec()),
        )
    };
    let column: Vec<usize> = v[..v.len() - 1].iter().copied().chain([1]).collect();
    let shaped: Vec<crate::TtTensor> = args
        .iter()
        .enumerate()
        .map(|(k, &t)| match k == p {
            true => ops(t.clone(), &column),
            false => ops(t.clone(), v),
        })
        .collect();
    let (a, b) = (shaped[0].clone(), shaped[1].clone());
    let y = match l.kind {
        tt_kernels::kind::ADD => <TtBackend as FloatTensorOps<TtBackend>>::float_add(a, b),
        tt_kernels::kind::SUB => <TtBackend as FloatTensorOps<TtBackend>>::float_sub(a, b),
        tt_kernels::kind::MUL => <TtBackend as FloatTensorOps<TtBackend>>::float_mul(a, b),
        k => panic!("element-wise kind {k:#x} given a column-block operand"),
    };
    ops(y, f)
}

/// One link as the separate op it stands for: a row sum as `sum_dim` over its rows, a broadcast
/// addition, subtraction or product as the backend's op, any other on operands of one shape.
fn link_op(l: &tt_kernels::sfpu::chain::Link, args: &[&crate::TtTensor]) -> crate::TtTensor {
    use burn_backend::TensorMetadata;
    let same = args.iter().all(|t| t.shape() == args[0].shape());
    if l.kind == tt_kernels::sfpu::chain::SUM_ROWS {
        let rank = args[0].shape().num_dims();
        return crate::ops::float::float_sum_dim(args[0].clone(), rank - 2);
    }
    if !same {
        let (a, b) = (args[0].clone(), args[1].clone());
        return match l.kind {
            tt_kernels::kind::ADD => <TtBackend as FloatTensorOps<TtBackend>>::float_add(a, b),
            tt_kernels::kind::SUB => <TtBackend as FloatTensorOps<TtBackend>>::float_sub(a, b),
            tt_kernels::kind::MUL => <TtBackend as FloatTensorOps<TtBackend>>::float_mul(a, b),
            k => panic!("element-wise kind {k:#x} given a broadcast operand"),
        };
    }
    crate::ops::float::float_eltwise_f32(l.kind, l.scalars(), args)
        .unwrap_or_else(|| panic!("element-wise kind {:#x} refused on F32 operands", l.kind))
}
