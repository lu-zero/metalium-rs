//! Hyper-connection reads and writes as fused ops.

use super::*;

/// Fused L1-resident hyper-connection write + grouped RMSNorm (`Session::hyper_write_norm`):
/// computes `x_next = x + w_s * y` and `xn = rms_norm_grouped(x_next, scale, H, eps)` keeping
/// `x_next` wholly in L1 between the two phases. Returns `None` on non-`burn-tt` backends or
/// shapes that do not fit the L1 arena.
pub fn hyper_write_norm<B: burn_backend::Backend>(
    x: &burn_tensor::Tensor<B, 3>,
    y: &burn_tensor::Tensor<B, 3>,
    w: &burn_tensor::Tensor<B, 3>,
    scale: &burn_tensor::Tensor<B, 1>,
    streams: usize,
    eps: f64,
) -> Option<(burn_tensor::Tensor<B, 3>, burn_tensor::Tensor<B, 3>)> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([n, t, width], [yn, yt, h], [wn, wt, ws], [sc]) =
        (x.dims(), y.dims(), w.dims(), scale.dims());
    let rows = n * t;
    let fits = rows > 0
        && streams > 0
        && streams <= 32
        && width > 0
        && width % streams == 0
        && h == width / streams
        && h % 32 == 0
        && yn == n
        && yt == t
        && wn == n
        && wt == t
        && ws == streams
        && sc == width
        && x.dtype() == DType::F32
        && y.dtype() == DType::F32
        && w.dtype() == DType::F32
        && scale.dtype() == DType::F32
        && tt_kernels::hyper_fused::write_norm_fits(h, streams);
    if !fits {
        return None;
    }
    let eps = eps as f32;
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let x: Tensor<crate::Tt, 3> = cast(x.clone())?;
        let y: Tensor<crate::Tt, 3> = cast(y.clone())?;
        let w: Tensor<crate::Tt, 3> = cast(w.clone())?;
        let scale: Tensor<crate::Tt, 1> = cast(scale.clone())?;
        let (
            TensorPrimitive::Float(fx),
            TensorPrimitive::Float(fy),
            TensorPrimitive::Float(fw),
            TensorPrimitive::Float(fs),
        ) = (
            x.into_primitive(),
            y.into_primitive(),
            w.into_primitive(),
            scale.into_primitive(),
        )
        else {
            return None;
        };
        let shape = burn_backend::Shape::new([n, t, width]);
        let outs = crate::fusion::custom::register(
            "burn-tt:hyper_write_norm",
            vec![fx, fy, fw, fs],
            &[(shape.clone(), DType::F32), (shape, DType::F32)],
            std::sync::Arc::new(move |desc, h| {
                let ([x, y, w, scale], [o0, o1]) = desc.as_fixed::<4, 2>();
                let x = Tensor::<crate::TtBackend, 3>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(x),
                ));
                let y = Tensor::<crate::TtBackend, 3>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(y),
                ));
                let w = Tensor::<crate::TtBackend, 3>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(w),
                ));
                let scale = Tensor::<crate::TtBackend, 1>::from_primitive(TensorPrimitive::Float(
                    h.get_float_tensor::<crate::TtBackend>(scale),
                ));
                let (x_next, xn) = hyper_write_norm(&x, &y, &w, &scale, streams, eps as f64)
                    .expect("hyper_write_norm the stream took");
                let (TensorPrimitive::Float(x_next), TensorPrimitive::Float(xn)) =
                    (x_next.into_primitive(), xn.into_primitive())
                else {
                    unreachable!("float outputs")
                };
                h.register_float_tensor::<crate::TtBackend>(&o0.id, x_next);
                h.register_float_tensor::<crate::TtBackend>(&o1.id, xn);
            }),
        );
        let mut it = outs.into_iter();
        let o0: Tensor<crate::Tt, 3> = Tensor::from_primitive(TensorPrimitive::Float(it.next()?));
        let o1: Tensor<crate::Tt, 3> = Tensor::from_primitive(TensorPrimitive::Float(it.next()?));
        return Some((cast(o0)?, cast(o1)?));
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let x: Tensor<crate::TtBackend, 3> = cast(x.clone())?;
    let y: Tensor<crate::TtBackend, 3> = cast(y.clone())?;
    let w: Tensor<crate::TtBackend, 3> = cast(w.clone())?;
    let scale: Tensor<crate::TtBackend, 1> = cast(scale.clone())?;
    let (
        TensorPrimitive::Float(tx),
        TensorPrimitive::Float(ty),
        TensorPrimitive::Float(tw),
        TensorPrimitive::Float(ts),
    ) = (
        x.reshape([rows, width]).into_primitive(),
        y.reshape([rows, h]).into_primitive(),
        w.reshape([rows, streams]).into_primitive(),
        scale.reshape([1, width]).into_primitive(),
    )
    else {
        return None;
    };
    if !crate::server::supports_dram(tx.device) {
        return None;
    }
    let device = tx.device;
    let _op = crate::report::enter("hyper_write_norm", true);
    let (dx, dy, dw, ds) = (
        plain_dram(&tx),
        plain_dram(&ty),
        plain_dram(&tw),
        plain_dram(&ts),
    );
    let outs = crate::server::hyper_write_norm(
        device,
        dx.buffer.id,
        dy.buffer.id,
        dw.buffer.id,
        ds.buffer.id,
        streams,
        eps,
    );
    crate::report::made(true);
    let mut it = outs.into_iter();
    let (id0, d0) = it.next()?;
    let (id1, d1) = it.next()?;
    let x_next = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
        device_result(device, id0, d0),
    ))
    .reshape([n, t, width]);
    let xn = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(device_result(
        device, id1, d1,
    )))
    .reshape([n, t, width]);
    Some((cast(x_next)?, cast(xn)?))
}

/// Fused L1-resident hyper-connection read mix (`Session::hyper_read_mix`): computes
/// `mean_s(sigmoid(m_low @ w_up_s) * xn_s)` keeping `W_up` for all streams, `m_low`, `logits`,
/// and the running sum wholly in L1. Returns `None` on non-`burn-tt` backends or shapes that do
/// not fit the L1 arena.
pub fn hyper_read_mix<B: burn_backend::Backend>(
    m_low: &burn_tensor::Tensor<B, 3>,
    w_up: &burn_tensor::Tensor<B, 2>,
    xn: &burn_tensor::Tensor<B, 3>,
    streams: usize,
) -> Option<burn_tensor::Tensor<B, 3>> {
    use burn_tensor::{Tensor, TensorPrimitive};
    use std::any::{Any, TypeId};
    fn cast<F: 'static, T: 'static>(x: F) -> Option<T> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<T>()
            .ok()
            .map(|b| *b)
    }
    let ([n, t, r], [wr, wc], [xn_n, xn_t, width]) = (m_low.dims(), w_up.dims(), xn.dims());
    let rows = n * t;
    let h = width.checked_div(streams)?;
    let fits = rows > 0
        && streams > 0
        && width > 0
        && width % streams == 0
        && h % 32 == 0
        && r > 0
        && r % 32 == 0
        && xn_n == n
        && xn_t == t
        && wr == r
        && wc == width
        && m_low.dtype() == DType::F32
        && xn.dtype() == DType::F32
        && tt_kernels::hyper_fused::read_mix_fits(h, r, streams, tt_isa::format::TileFormat::FP32);
    if !fits {
        return None;
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let m_low: Tensor<crate::Tt, 3> = cast(m_low.clone())?;
        let w_up: Tensor<crate::Tt, 2> = cast(w_up.clone())?;
        let xn: Tensor<crate::Tt, 3> = cast(xn.clone())?;
        let (TensorPrimitive::Float(fm), TensorPrimitive::Float(fw), TensorPrimitive::Float(fx)) = (
            m_low.into_primitive(),
            w_up.into_primitive(),
            xn.into_primitive(),
        ) else {
            return None;
        };
        let out = crate::fusion::custom::register(
            "burn-tt:hyper_read_mix",
            vec![fm, fw, fx],
            &[(burn_backend::Shape::new([n, t, h]), DType::F32)],
            std::sync::Arc::new(move |desc, hd| {
                let ([m_low, w_up, xn], [out]) = desc.as_fixed::<3, 1>();
                let m_low = Tensor::<crate::TtBackend, 3>::from_primitive(TensorPrimitive::Float(
                    hd.get_float_tensor::<crate::TtBackend>(m_low),
                ));
                let w_up = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(
                    hd.get_float_tensor::<crate::TtBackend>(w_up),
                ));
                let xn = Tensor::<crate::TtBackend, 3>::from_primitive(TensorPrimitive::Float(
                    hd.get_float_tensor::<crate::TtBackend>(xn),
                ));
                let y = hyper_read_mix(&m_low, &w_up, &xn, streams)
                    .expect("hyper_read_mix the stream took");
                let TensorPrimitive::Float(y) = y.into_primitive() else {
                    unreachable!("float output")
                };
                hd.register_float_tensor::<crate::TtBackend>(&out.id, y);
            }),
        );
        let y: Tensor<crate::Tt, 3> =
            Tensor::from_primitive(TensorPrimitive::Float(out.into_iter().next()?));
        return cast(y);
    }
    if TypeId::of::<B>() != TypeId::of::<crate::TtBackend>() {
        return None;
    }
    let m_low: Tensor<crate::TtBackend, 3> = cast(m_low.clone())?;
    let w_up: Tensor<crate::TtBackend, 2> = cast(w_up.clone())?;
    let xn: Tensor<crate::TtBackend, 3> = cast(xn.clone())?;
    let (TensorPrimitive::Float(tm), TensorPrimitive::Float(tw), TensorPrimitive::Float(tx)) = (
        m_low.reshape([rows, r]).into_primitive(),
        w_up.into_primitive(),
        xn.reshape([rows, width]).into_primitive(),
    ) else {
        return None;
    };
    if !crate::server::supports_dram(tm.device) {
        return None;
    }
    let device = tm.device;
    let _op = crate::report::enter("hyper_read_mix", true);
    let (dm, dw, dx) = (plain_dram(&tm), tw.to_dram(), plain_dram(&tx));
    if dw.transposed {
        return None;
    }
    let (id, made) =
        crate::server::hyper_read_mix(device, dm.buffer.id, dw.buffer.id, dx.buffer.id, streams);
    crate::report::made(true);
    let y = Tensor::<crate::TtBackend, 2>::from_primitive(TensorPrimitive::Float(device_result(
        device, id, made,
    )))
    .reshape([n, t, h]);
    cast(y)
}
