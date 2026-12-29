//! What a device's engine is and can do, most of it asked once an attachment.

use crate::error::TtError;
use crate::server::attachments::{ensure_attached, with_attached};
use crate::server::queue::{run, run_if_attached};
#[cfg(doc)]
use crate::server::{matmul_dram_batched_layout, Engine};
use crate::{MatmulMode, TtDevice};
use tt_kernels::matrix_eltwise::ElementwiseMode;

pub(crate) fn elementwise_mode(device: TtDevice) -> ElementwiseMode {
    ensure_attached(device).unwrap_or_else(|e| panic!("{e}"));
    with_attached(|a| a.get(&device).filter(|d| d.live()).map(|d| d.elementwise))
        .unwrap_or_else(|| panic!("{}", TtError::NotAttached { device }))
}

/// How matmuls on `device` accumulate: the attachment's snapshot, with no
/// server round trip.
pub(crate) fn matmul_mode(device: TtDevice) -> MatmulMode {
    ensure_attached(device).unwrap_or_else(|e| panic!("{e}"));
    with_attached(|a| a.get(&device).filter(|d| d.live()).map(|d| d.matmul))
        .unwrap_or_else(|| panic!("{}", TtError::NotAttached { device }))
}

/// `device`'s attachment's numeric contract, attaching it if nothing has.
pub(crate) fn numerics(device: TtDevice) -> Result<crate::Numerics, TtError> {
    ensure_attached(device)?;
    with_attached(|a| a.get(&device).filter(|d| d.live()).map(|d| d.numerics))
        .ok_or(TtError::NotAttached { device })
}

/// Can `device`'s engine run [`MatmulMode::Exact`]? The attachment's snapshot.
pub(crate) fn supports_exact_matmul(device: TtDevice) -> bool {
    ensure_attached(device).unwrap_or_else(|e| panic!("{e}"));
    with_attached(|a| {
        a.get(&device)
            .filter(|d| d.live())
            .map(|d| d.exact_matmul_ok)
    })
    .unwrap_or_else(|| panic!("{}", TtError::NotAttached { device }))
}

/// Does `device`'s engine keep tensors on the device? Asked once per
/// attachment, so a device attached again with another engine is asked again.
///
/// # Panics
///
/// If the device has no engine and the registry cannot attach one
/// ([`ensure_attached`]): the op that asks needs a device.
pub(crate) fn supports_dram(device: TtDevice) -> bool {
    ensure_attached(device).unwrap_or_else(|e| panic!("{e}"));
    let known = with_attached(|a| {
        a.get(&device)
            .filter(|d| d.live())
            .map(|d| d.supports_dram.clone())
    })
    .unwrap_or_else(|| panic!("{}", TtError::NotAttached { device }));
    *known.get_or_init(|| run(device, |engine, _| engine.supports_dram()))
}

/// How many cards `device`'s engine computes on ([`Engine::cards`]).
pub(crate) fn cards(device: TtDevice) -> usize {
    run(device, |engine, _| engine.cards())
}

/// Does `device`'s engine take a batched matmul's layout
/// ([`matmul_dram_batched_layout`])? Asked once an attachment; `false` for a
/// mesh, whose batched products are its own.
pub(crate) fn supports_batched_layout(device: TtDevice) -> bool {
    if !supports_dram(device) {
        return false;
    }
    let known = with_attached(|a| {
        a.get(&device)
            .filter(|d| d.live())
            .map(|d| d.supports_layout.clone())
    })
    .unwrap_or_else(|| panic!("{}", TtError::NotAttached { device }));
    *known.get_or_init(|| run(device, |engine, _| engine.supports_batched_layout()))
}

/// Whether `device` is several cards that compute as one ([`mesh_execution`]), which waits for nothing but the first
/// time it is asked an attachment.
pub(crate) fn on_a_mesh(device: TtDevice) -> bool {
    let known = with_attached(|a| {
        a.get(&device)
            .filter(|d| d.live())
            .map(|d| d.on_a_mesh.clone())
    })
    .unwrap_or_else(|| panic!("{}", TtError::NotAttached { device }));
    *known.get_or_init(|| mesh_execution(device).is_some())
}

/// Can `device` be used for device ops: it has an engine, or the registry
/// attaches one now? `false` for a device nothing can serve (no such card),
/// whose tensors then stay on the host. The reason is remembered and the next
/// op that needs the device ([`supports_dram`]) reports it.
pub(crate) fn attachable(device: TtDevice) -> bool {
    ensure_attached(device).is_ok()
}

/// Everything `device`'s engine has moved across its transport so far, if it
/// can say ([`Engine::device_traffic`]). Queued behind every job already sent,
/// frees included, so it counts all of them.
///
/// `None` for a device with no engine, which this does not attach.
pub fn device_traffic(device: TtDevice) -> Option<tt_device::Traffic> {
    run_if_attached(device, |engine, _| engine.device_traffic()).flatten()
}

/// Wait for queued work, then report completed per-chip products and mover ACKs.
pub fn mesh_execution(device: TtDevice) -> Option<tt_kernels::shard::FabricExecution> {
    run(device, |engine, _| engine.mesh_execution())
}

#[cfg(test)]
mod tests {
    use crate::server::{attach, unsupported, Engine};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use tt_kernels::matmul::Fidelity;
    use tt_kernels::matrix_eltwise::SrcPrecision;

    #[test]
    fn arithmetic_mode_is_an_attachment_snapshot_without_per_op_server_queries() {
        use super::*;
        struct Mock {
            mode: ElementwiseMode,
            queries: Arc<AtomicU64>,
        }
        impl Engine for Mock {
            fn elementwise_mode(&self) -> ElementwiseMode {
                self.queries.fetch_add(1, Ordering::Relaxed);
                self.mode
            }
            fn matmul(
                &mut self,
                _a: &[f32],
                _b: &[f32],
                _dims: [usize; 3],
            ) -> Result<Vec<f32>, TtError> {
                Err(unsupported())
            }
        }
        let device = TtDevice::new(u16::MAX);
        let mode = ElementwiseMode::Matrix {
            precision: SrcPrecision::Tf32,
            fidelity: Fidelity::HiFi4,
        };
        for mode in [mode, ElementwiseMode::Sfpu] {
            let queries = Arc::new(AtomicU64::new(0));
            let q = queries.clone();
            let guard = attach(device, move |serve| {
                serve.serve(&mut Mock { mode, queries: q });
                Ok(())
            })
            .unwrap();
            for _ in 0..3 {
                assert_eq!(elementwise_mode(device), mode);
            }
            assert_eq!(
                queries.load(Ordering::Relaxed),
                1,
                "configuration queries must not serialize queued arithmetic"
            );
            drop(guard);
        }
    }
}
