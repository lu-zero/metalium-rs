//! Experts' products grouped by page: a chunk's route table, the products over its pages, and
//! the dense rows a product can leave.

use super::*;

/// A chunk's route table on the card (`Session::route_pages`): the pages of up to 32
/// picks each, every page one expert's, that [`matmul_grouped`] reads.
#[derive(Clone, Debug)]
pub struct Pages<B: burn_backend::Backend> {
    /// `[P, 1]`: each page's expert block, a grouped product's `pid`.
    pub ids: burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    /// `[32 P]`: each slot's token row (an unused slot's, any token's).
    pub rows: burn_tensor::Tensor<B, 1, burn_tensor::Int>,
    /// `[32 P]`: each slot's flat pick `token k + j` (an unused slot's, `t k`: the caller's zero
    /// weight past the picks).
    pub picks: burn_tensor::Tensor<B, 1, burn_tensor::Int>,
    /// `[t, k]`: each pick's slot; a pick not on this card the last slot, which no pick takes.
    pub slots: burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    /// The block an unused page names, for [`matmul_grouped`]'s `skip`: the zero block of a halves
    /// layout, or on one card's experts with no zero block their count, past the weight's blocks
    /// (`tt_kernels::route::Unused::Skipped`), which only a product skipping it may be given.
    pub unused: Option<usize>,
}

/// The route table of a chunk's picks `ids` (`[t, k]` I32 on the card, each row's experts
/// distinct) over `experts` experts laid out as `halves` says ([`Pages`]): counting-sorted by
/// expert on the card, exact. On experts dealt by expert over `cards` cards (2, the expert
/// matrices' `tp::cards_of`), each card's table of its own. `None` where the backend is not the
/// card's.
pub fn route_pages<B: burn_backend::Backend>(
    ids: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    experts: usize,
    zeros: crate::Zeros,
    cards: usize,
) -> Option<Pages<B>> {
    use burn_tensor::{Int, Tensor};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let [t, k] = ids.dims();
    let halves = zeros == crate::Zeros::Halves;
    let held = if halves && cards >= 2 {
        experts / 2
    } else {
        experts
    };
    let p = (t * k).div_ceil(32) + held;
    let n = 32 * p;
    let shapes = [[p, 1], [1, n], [1, n], [t, k]];
    // The zero block past the experts, past a card's own half, or on one card past the second half;
    // on one card with no zero block the experts' count, past the weight's blocks
    // (`one_card_unused`), every product skipping it.
    let unused = match zeros {
        crate::Zeros::None => (cards < 2).then_some(experts),
        crate::Zeros::Last => Some(experts),
        crate::Zeros::Halves => Some(if cards >= 2 { held } else { experts + 1 }),
    };
    let wrap = |v: Vec<Tensor<B, 2, Int>>| -> Option<Pages<B>> {
        let mut it = v.into_iter();
        let ids = it.next()?;
        let rows = it.next()?.reshape([n]);
        let picks = it.next()?.reshape([n]);
        let slots = it.next()?;
        Some(Pages {
            ids,
            rows,
            picks,
            slots,
            unused,
        })
    };
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let ids: Tensor<crate::Tt, 2, Int> = cast(ids.clone())?;
        let outs = crate::fusion::custom::register(
            "burn-tt:route_pages",
            vec![ids.into_primitive()],
            &shapes.map(|d| (burn_backend::Shape::new(d), DType::I32)),
            std::sync::Arc::new(move |desc, h| {
                let ([ids], outs) = desc.as_fixed::<1, 4>();
                let ids = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(ids),
                );
                let pages = route_pages(&ids, experts, zeros, cards)
                    .expect("a route table the stream took");
                let made = [
                    pages.ids,
                    pages.rows.reshape([1, n]),
                    pages.picks.reshape([1, n]),
                    pages.slots,
                ];
                for (o, y) in outs.iter().zip(made) {
                    h.register_int_tensor::<crate::TtBackend>(&o.id, y.into_primitive());
                }
            }),
        );
        let v: Vec<Tensor<B, 2, Int>> = outs
            .into_iter()
            .map(|o| cast(Tensor::<crate::Tt, 2, Int>::from_primitive(o)))
            .collect::<Option<_>>()?;
        return wrap(v);
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let ids: Tensor<crate::TtBackend, 2, Int> = cast(ids.clone())?;
    let ti = ids.into_primitive();
    if !crate::server::supports_dram(ti.device) {
        return None;
    }
    let device = ti.device;
    let _op = crate::report::enter("route_pages", true);
    let di = plain_dram(&ti);
    let made = crate::server::route_pages(device, di.buffer.id, experts, zeros);
    crate::report::made(true);
    let v: Vec<Tensor<B, 2, Int>> = made
        .into_iter()
        .map(|(id, dims)| {
            cast(Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                device_result_shaped(device, id, dims, burn_backend::Shape::new(dims), DType::I32),
            ))
        })
        .collect::<Option<_>>()?;
    debug_assert!(v.iter().zip(&shapes).all(|(t, d)| t.dims() == *d));
    wrap(v)
}

/// A grouped product on the card as one op (`Session::matmul_grouped`;
/// `docs/guide/mixture-of-experts.md`): `a`'s tile rows are pages of up
/// to 32 tokens routed to one expert, and page `p` is multiplied by the block of
/// `b` that row `p` of `pid` (I32 `[pages, 1]`) names on the card: `Columns`, `[pages 32, K] @
/// [K, block 32]` (a mixture-of-experts layer's `gate`/`up`); `Rows`, `[pages 32, block 32] @
/// [block 32, N]` (its `down`). Each page streams its expert's block once. Pages naming `skip`
/// ([`Pages::unused`]) hold no tokens: they read nothing and their rows are undefined, but the last
/// page's, which are computed (`docs/guide/mixture-of-experts.md`). Under the performance contract
/// (ADR 0008).
/// `None` where the card does not take it (another backend, `a` not F32, shapes not whole pages
/// and blocks).
pub fn matmul_grouped<B: burn_backend::Backend>(
    a: &burn_tensor::Tensor<B, 2>,
    b: &burn_tensor::Tensor<B, 2>,
    pid: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    block: usize,
    mode: tt_kernels::tensor::Routed,
    skip: Option<usize>,
) -> Option<burn_tensor::Tensor<B, 2>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([ar, ac], [br, bc], [pr, _]) = (a.dims(), b.dims(), pid.dims());
    let fits = ar % 32 == 0
        && ar > 0
        && pr * 32 >= ar
        && block > 0
        && match mode {
            tt_kernels::tensor::Routed::Columns => br == ac && bc % (32 * block) == 0,
            tt_kernels::tensor::Routed::Rows => ac == block * 32 && br % (32 * block) == 0,
        };
    let n = match mode {
        tt_kernels::tensor::Routed::Columns => block * 32,
        tt_kernels::tensor::Routed::Rows => bc,
    };
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() && a.dtype() == DType::F32 && fits {
        let a: Tensor<crate::Tt, 2> = cast(a.clone())?;
        let b: Tensor<crate::Tt, 2> = cast(b.clone())?;
        let pid: Tensor<crate::Tt, 2, Int> = cast(pid.clone())?;
        let (TensorPrimitive::Float(fa), TensorPrimitive::Float(fb)) =
            (a.into_primitive(), b.into_primitive())
        else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:matmul_grouped",
            vec![fa, fb, pid.into_primitive()],
            &[(burn_backend::Shape::new([ar, n]), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([a, b, pid], [out]) = desc.as_fixed::<3, 1>();
                let f =
                    |t| Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(t));
                let (a, b) = (
                    f(h.get_float_tensor::<crate::TtBackend>(a)),
                    f(h.get_float_tensor::<crate::TtBackend>(b)),
                );
                let pid = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(pid),
                );
                let y = matmul_grouped(&a, &b, &pid, block, mode, skip)
                    .expect("a grouped product the stream took");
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
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() || a.dtype() != DType::F32 || !fits {
        return None;
    }
    let a: Tensor<crate::TtBackend, 2> = cast(a.clone())?;
    let b: Tensor<crate::TtBackend, 2> = cast(b.clone())?;
    let pid: Tensor<crate::TtBackend, 2, Int> = cast(pid.clone())?;
    let (TensorPrimitive::Float(ta), TensorPrimitive::Float(tb)) =
        (a.into_primitive(), b.into_primitive())
    else {
        return None;
    };
    let tp = pid.into_primitive();
    if !crate::server::supports_dram(ta.device) {
        return None;
    }
    let device = ta.device;
    let _op = crate::report::enter("matmul_grouped", true);
    let (da, db, dp) = (plain_dram(&ta), tb.to_dram(), plain_dram(&tp));
    if db.transposed {
        return None;
    }
    let (id, dims) = crate::server::matmul_grouped(
        device,
        da.buffer.id,
        db.buffer.id,
        dp.buffer.id,
        block,
        mode,
        skip,
    );
    crate::report::made(true);
    let out = device_result(device, id, dims);
    cast(Tensor::<crate::TtBackend, 2>::from_primitive(
        TensorPrimitive::Float(out),
    ))
}

/// A grouped product's result with its **rows laid dense** ([`matmul_grouped_dense`]; the
/// "Dense rows" of `docs/guide/storage-formats.md`): storage that [`select_dense`] picks rows
/// from, one read of up to 2 KB a pick, not a matrix. Its rows and columns are the product's.
#[derive(Clone, Debug)]
pub struct DenseRows<B: burn_backend::Backend> {
    /// The slots (`tt_kernels::index::DenseRows`), held as a tensor of their own shape.
    pub(super) slots: burn_tensor::Tensor<B, 2>,
    pub(super) rows: usize,
    pub(super) cols: usize,
}

impl<B: burn_backend::Backend> DenseRows<B> {
    /// The product's `[rows, cols]`.
    pub fn dims(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }
}

/// [`matmul_grouped`] written as dense rows (`Session::matmul_grouped_dense`): the same reads
/// and the same datums, its result's rows laid for [`select_dense`] to pick with no copy. An FP32
/// result with `K` whole in `Dst` (the card refuses the product otherwise). `None` where
/// [`matmul_grouped`] would be.
pub fn matmul_grouped_dense<B: burn_backend::Backend>(
    a: &burn_tensor::Tensor<B, 2>,
    b: &burn_tensor::Tensor<B, 2>,
    pid: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    block: usize,
    mode: tt_kernels::tensor::Routed,
    skip: Option<usize>,
) -> Option<DenseRows<B>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([ar, ac], [br, bc], [pr, _]) = (a.dims(), b.dims(), pid.dims());
    let fits = ar % 32 == 0
        && ar > 0
        && pr * 32 >= ar
        && block > 0
        && match mode {
            tt_kernels::tensor::Routed::Columns => br == ac && bc % (32 * block) == 0,
            tt_kernels::tensor::Routed::Rows => ac == block * 32 && br % (32 * block) == 0,
        };
    let n = match mode {
        tt_kernels::tensor::Routed::Columns => block * 32,
        tt_kernels::tensor::Routed::Rows => bc,
    };
    // The slots' own shape: a tile row a product row, a tile for every 32 tile columns.
    let dims = [ar * 32, n.div_ceil(32).div_ceil(32) * 32];
    let wrap = |slots| DenseRows {
        slots,
        rows: ar,
        cols: n,
    };
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() && a.dtype() == DType::F32 && fits {
        let a: Tensor<crate::Tt, 2> = cast(a.clone())?;
        let b: Tensor<crate::Tt, 2> = cast(b.clone())?;
        let pid: Tensor<crate::Tt, 2, Int> = cast(pid.clone())?;
        let (TensorPrimitive::Float(fa), TensorPrimitive::Float(fb)) =
            (a.into_primitive(), b.into_primitive())
        else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:matmul_grouped_dense",
            vec![fa, fb, pid.into_primitive()],
            &[(burn_backend::Shape::new(dims), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([a, b, pid], [out]) = desc.as_fixed::<3, 1>();
                let f =
                    |t| Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(t));
                let (a, b) = (
                    f(h.get_float_tensor::<crate::TtBackend>(a)),
                    f(h.get_float_tensor::<crate::TtBackend>(b)),
                );
                let pid = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(pid),
                );
                let y = matmul_grouped_dense(&a, &b, &pid, block, mode, skip)
                    .expect("a grouped product the stream took");
                let TensorPrimitive::Float(y) = y.slots.into_primitive() else {
                    unreachable!("float slots")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        let slots: Tensor<crate::Tt, 2> =
            Tensor::from_primitive(TensorPrimitive::Float(out.into_iter().next()?));
        return Some(wrap(cast(slots)?));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() || a.dtype() != DType::F32 || !fits {
        return None;
    }
    let a: Tensor<crate::TtBackend, 2> = cast(a.clone())?;
    let b: Tensor<crate::TtBackend, 2> = cast(b.clone())?;
    let pid: Tensor<crate::TtBackend, 2, Int> = cast(pid.clone())?;
    let (TensorPrimitive::Float(ta), TensorPrimitive::Float(tb)) =
        (a.into_primitive(), b.into_primitive())
    else {
        return None;
    };
    let tp = pid.into_primitive();
    if !crate::server::supports_dram(ta.device) {
        return None;
    }
    let device = ta.device;
    let _op = crate::report::enter("matmul_grouped_dense", true);
    let (da, db, dp) = (plain_dram(&ta), tb.to_dram(), plain_dram(&tp));
    if db.transposed {
        return None;
    }
    let (id, made) = crate::server::matmul_grouped_dense(
        device,
        da.buffer.id,
        db.buffer.id,
        dp.buffer.id,
        block,
        mode,
        skip,
    );
    debug_assert_eq!(made, dims);
    crate::report::made(true);
    let slots = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
        device_result(device, id, made),
    ));
    Some(wrap(cast(slots)?))
}

/// Fused L1-resident grouped MoE expert-page stage (`Session::moe_grouped_fused`): gathers each
/// page's 32 token rows from `x` directly into L1, runs `gate`, `up`, `silu(g) * u * wp`, and
/// `down` wholly in L1, writing dense output rows consumed unchanged by [`combine_dense`].
/// `None` where the backend is not the card's or the shape does not fit the L1 arena.
#[allow(clippy::too_many_arguments)]
pub fn moe_grouped_fused<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 2>,
    page_rows: &burn_tensor::Tensor<B, 1, burn_tensor::Int>,
    wp: &burn_tensor::Tensor<B, 2>,
    gate: &burn_tensor::Tensor<B, 2>,
    up: &burn_tensor::Tensor<B, 2>,
    down: &burn_tensor::Tensor<B, 2>,
    pid: &burn_tensor::Tensor<B, 2, burn_tensor::Int>,
    block: usize,
    skip: Option<usize>,
) -> Option<DenseRows<B>> {
    use burn_tensor::{Int, Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([xr, xc], [p32], [wpr, wpc]) = (x.dims(), page_rows.dims(), wp.dims());
    let ([gr, gc], [ur, uc], [dr, dc], [pr, _]) = (gate.dims(), up.dims(), down.dims(), pid.dims());
    let ff = block.checked_mul(32)?;
    let fits_shape = xr > 0
        && xc > 0
        && xc % 32 == 0
        && block > 0
        && pr > 0
        && p32 == pr * 32
        && wpr == p32
        && wpc == 1
        && gr == xc
        && ur == xc
        && dc == xc
        && gc == uc
        && gc % ff == 0
        && dr == gc
        && page_rows.dtype() == DType::I32
        && pid.dtype() == DType::I32
        && wp.dtype() == DType::F32
        && tt_kernels::moe_fused::fits(
            xc,
            ff,
            tt_isa::format::TileFormat::FP32,
            tt_isa::format::TileFormat::FP32,
            tt_kernels::tensor::Elem::F32,
            tt_kernels::tensor::RowsWrite::FaceRows,
        );
    let dims = [p32 * 32, xc.div_ceil(32).div_ceil(32) * 32];
    let wrap = |slots| DenseRows {
        slots,
        rows: p32,
        cols: xc,
    };
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() && x.dtype() == DType::F32 && fits_shape {
        let dev: &dyn std::any::Any = &x.device();
        let caller_numerics = dev
            .downcast_ref::<crate::TtDevice>()
            .and_then(|&d| crate::numerics::numerics(d).ok())
            .unwrap_or(crate::Numerics::Reference);
        let x: Tensor<crate::Tt, 2> = cast(x.clone())?;
        let page_rows: Tensor<crate::Tt, 1, Int> = cast(page_rows.clone())?;
        let wp: Tensor<crate::Tt, 2> = cast(wp.clone())?;
        let gate: Tensor<crate::Tt, 2> = cast(gate.clone())?;
        let up: Tensor<crate::Tt, 2> = cast(up.clone())?;
        let down: Tensor<crate::Tt, 2> = cast(down.clone())?;
        let pid: Tensor<crate::Tt, 2, Int> = cast(pid.clone())?;
        let (
            TensorPrimitive::Float(fx),
            TensorPrimitive::Float(fwp),
            TensorPrimitive::Float(fg),
            TensorPrimitive::Float(fu),
            TensorPrimitive::Float(fd),
        ) = (
            x.into_primitive(),
            wp.into_primitive(),
            gate.into_primitive(),
            up.into_primitive(),
            down.into_primitive(),
        )
        else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:moe_grouped_fused",
            vec![
                fx,
                page_rows.into_primitive(),
                fwp,
                fg,
                fu,
                fd,
                pid.into_primitive(),
            ],
            &[(burn_backend::Shape::new(dims), DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([x, page_rows, wp, gate, up, down, pid], [out]) = desc.as_fixed::<7, 1>();
                let f =
                    |t| Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(t));
                let (x, wp, gate, up, down) = (
                    f(h.get_float_tensor::<crate::TtBackend>(x)),
                    f(h.get_float_tensor::<crate::TtBackend>(wp)),
                    f(h.get_float_tensor::<crate::TtBackend>(gate)),
                    f(h.get_float_tensor::<crate::TtBackend>(up)),
                    f(h.get_float_tensor::<crate::TtBackend>(down)),
                );
                let page_rows = Tensor::<crate::TtBackend, 1, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(page_rows),
                );
                let pid = Tensor::<crate::TtBackend, 2, Int>::from_primitive(
                    h.get_int_tensor::<crate::TtBackend>(pid),
                );
                let y = crate::numerics::with_numerics(caller_numerics, || {
                    moe_grouped_fused(&x, &page_rows, &wp, &gate, &up, &down, &pid, block, skip)
                })
                .expect("a fused grouped MoE stage the stream took");
                let TensorPrimitive::Float(y) = y.slots.into_primitive() else {
                    unreachable!("float slots")
                };
                h.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        let slots: Tensor<crate::Tt, 2> =
            Tensor::from_primitive(TensorPrimitive::Float(out.into_iter().next()?));
        return Some(wrap(cast(slots)?));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>()
        || x.dtype() != DType::F32
        || !fits_shape
    {
        return None;
    }
    let x: Tensor<crate::TtBackend, 2> = cast(x.clone())?;
    let page_rows: Tensor<crate::TtBackend, 1, Int> = cast(page_rows.clone())?;
    let wp: Tensor<crate::TtBackend, 2> = cast(wp.clone())?;
    let gate: Tensor<crate::TtBackend, 2> = cast(gate.clone())?;
    let up: Tensor<crate::TtBackend, 2> = cast(up.clone())?;
    let down: Tensor<crate::TtBackend, 2> = cast(down.clone())?;
    let pid: Tensor<crate::TtBackend, 2, Int> = cast(pid.clone())?;
    let (
        TensorPrimitive::Float(tx),
        TensorPrimitive::Float(twp),
        TensorPrimitive::Float(tg),
        TensorPrimitive::Float(tu),
        TensorPrimitive::Float(td),
    ) = (
        x.into_primitive(),
        wp.into_primitive(),
        gate.into_primitive(),
        up.into_primitive(),
        down.into_primitive(),
    )
    else {
        return None;
    };
    let (tpr, tp) = (page_rows.into_primitive(), pid.into_primitive());
    if !crate::server::supports_dram(tx.device) {
        return None;
    }
    let device = tx.device;
    let _op = crate::report::enter("moe_grouped_fused", true);
    let (dx, dpr, dwp, dg, du, dd, dp) = (
        plain_dram(&tx),
        plain_dram(&tpr),
        plain_dram(&twp),
        tg.to_dram(),
        tu.to_dram(),
        td.to_dram(),
        plain_dram(&tp),
    );
    if dg.transposed || du.transposed || dd.transposed {
        return None;
    }
    let (id, made) = crate::server::moe_grouped_fused(
        device,
        dx.buffer.id,
        dpr.buffer.id,
        dwp.buffer.id,
        dg.buffer.id,
        du.buffer.id,
        dd.buffer.id,
        dp.buffer.id,
        block,
        skip,
    );
    debug_assert_eq!(made, dims);
    crate::report::made(true);
    let slots = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
        device_result(device, id, made),
    ));
    Some(wrap(cast(slots)?))
}
