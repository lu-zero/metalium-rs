//! Matrix products.

use crate::server::ids::dims_of;
#[cfg(doc)]
use crate::server::query::supports_batched_layout;
use crate::server::queue::{submit, timed_run};
use crate::server::BufferId;
use crate::TtDevice;
use tt_kernels::session::BatchedLayout;
use tt_kernels::tensor::{Block, Elem};

/// `A[m, k] @ B[k, n]` on `device`, panicking on a device error.
pub(crate) fn matmul(device: TtDevice, a: &[f32], b: &[f32], mkn: [usize; 3]) -> Vec<f32> {
    crate::report::staged(mkn);
    let (a, b) = (a.to_vec(), b.to_vec());
    timed_run("matmul_host", device, move |engine, _| {
        engine.matmul(&a, &b, mkn)
    })
    .unwrap_or_else(|e| panic!("matmul {mkn:?} on {device}: {e}"))
}

/// `op(A) @ op(B)` on the device, without waiting.
pub(crate) fn matmul_dram(
    device: TtDevice,
    a: BufferId,
    a_transposed: bool,
    b: BufferId,
    b_transposed: bool,
) -> (BufferId, [usize; 2]) {
    let ([ar, ac], [br, bc]) = (dims_of(a), dims_of(b));
    let m = if a_transposed { ac } else { ar };
    let n = if b_transposed { br } else { bc };
    submit("matmul_dram", device, [m, n], move || "matmul".into(), {
        // Frozen at submit time, as the matmul mode is: the closure runs on the server thread.
        let fidelity = crate::matmul_mode::fidelity_override();
        move |engine, ids| match fidelity {
            None => engine.matmul_dram(ids.get(a)?, a_transposed, ids.get(b)?, b_transposed),
            Some(f) => {
                engine.matmul_dram_at(ids.get(a)?, a_transposed, ids.get(b)?, b_transposed, f)
            }
        }
    })
}

/// [`matmul_dram`] with a BF16 result (roadmap W1) or a BFP8 one (`Engine::matmul_dram_as`), without
/// waiting. At a fidelity override, the product at it narrowed once, which the native one is.
pub(crate) fn matmul_dram_as(
    device: TtDevice,
    a: BufferId,
    a_transposed: bool,
    b: BufferId,
    b_transposed: bool,
    out: Elem,
) -> (BufferId, [usize; 2]) {
    let ([ar, ac], [br, bc]) = (dims_of(a), dims_of(b));
    let m = if a_transposed { ac } else { ar };
    let n = if b_transposed { br } else { bc };
    submit(
        "matmul_dram",
        device,
        [m, n],
        move || format!("matmul, a {out:?} result"),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, ids| {
                let (a, b) = (ids.get(a)?, ids.get(b)?);
                match fidelity {
                    None => engine.matmul_dram_as(a, a_transposed, b, b_transposed, out),
                    Some(f) => {
                        let (c, _) = engine.matmul_dram_at(a, a_transposed, b, b_transposed, f)?;
                        let out = match out {
                            Elem::BFP8 => {
                                engine.cast_bfp(c, Some(tt_kernels::bfp::BfpFormat::Bfp8))
                            }
                            _ => engine.cast_float(c, true),
                        };
                        engine.free(c);
                        out
                    }
                }
            }
        },
    )
}

/// A batched matmul over blocks on the device with `layout`
/// (`Session::matmul_dram_batched_with`), without waiting. Only where
/// [`supports_batched_layout`], at the attachment's own fidelity.
pub(crate) fn matmul_dram_batched_layout(
    device: TtDevice,
    a: BufferId,
    b: BufferId,
    items: Vec<(Block, Block)>,
    mkn: [usize; 3],
    layout: BatchedLayout,
) -> (BufferId, [usize; 2]) {
    let [m, _, n] = mkn;
    let rows = if layout.stacked || items.len() == 1 {
        items.len() * m
    } else {
        items.len() * m.div_ceil(32) * 32
    };
    submit(
        "matmul_dram",
        device,
        [rows, n],
        || "batched matmul".into(),
        move |engine, ids| {
            engine.matmul_dram_batched_layout(ids.get(a)?, ids.get(b)?, &items, mkn, layout)
        },
    )
}

/// A batched matmul over blocks on the device, without waiting.
pub(crate) fn matmul_dram_batched(
    device: TtDevice,
    a: BufferId,
    b: BufferId,
    items: Vec<(Block, Block)>,
    mkn: [usize; 3],
) -> (BufferId, [usize; 2]) {
    let [m, _, n] = mkn;
    submit(
        "matmul_dram",
        device,
        [items.len() * m, n],
        || "batched matmul".into(),
        {
            let fidelity = crate::matmul_mode::fidelity_override();
            move |engine, ids| match fidelity {
                None => engine.matmul_dram_batched(ids.get(a)?, ids.get(b)?, &items, mkn),
                Some(f) => engine.matmul_dram_batched_at(ids.get(a)?, ids.get(b)?, &items, mkn, f),
            }
        },
    )
}
