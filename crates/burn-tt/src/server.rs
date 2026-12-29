//! One server thread per attached device, owning its hardware.
//!
//! Burn requires tensors and devices to be `Send + Sync + 'static` and calls
//! ops from whatever thread it likes. The hardware is neither: a
//! `tt_device::Device` takes `&mut self` for everything, `Device<Kmd>` is not
//! `Sync`, and the simulator is a `!Send` process-wide singleton. So each
//! device's hardware lives on a thread of its own, created by [`attach`], and
//! ops send it jobs and block on the answer. The thread is also where the
//! hardware is *created*: [`attach`] runs the caller's factory there, which is
//! what lets a `!Send` simulator serve at all.
//!
//! Dropping the [`AttachGuard`] closes the job queue, waits for the thread, and
//! so drops the hardware -- which for silicon returns the chip to idle
//! (`tt_device::Device`'s `Drop`). One `Device` per chip applies here as
//! everywhere: attaching a chip twice is refused.

mod args;
mod attachments;
mod buffers;
mod card;
mod client;
mod donation;
mod engine;
mod ids;
mod mesh;
mod query;
mod queue;
mod serve;
mod settings;

pub use args::{
    one_card_unused, BlockArg, BoundedSegment, GenericTraceRun, GroupedFilter, InputPayload,
    OutputKind, OutputPayload, PowArg, RowGroup, SortedBuffers, TraceRun, Zeros,
};
pub use attachments::{attach, attach_together, AttachGuard};
pub use buffers::{DramBuffers, EngineSnapshot};
pub use card::{CardEngine, KmdEngine, SessionBox, SessionSlot};
pub use donation::copy_into;
pub use engine::Engine;
pub use mesh::MeshEngine;
pub use query::{device_traffic, mesh_execution};
pub use serve::Serve;
pub use tt_kernels::tensor::Elem;

pub(crate) use attachments::{
    attach_under, attached_devices, attachment, detach, forget_failures, init,
};
pub(crate) use card::card_engine_with_elementwise;
pub(crate) use client::*;
pub(crate) use donation::{
    copy_all_into, donate, donated_since, is_written_in_place, scatter_row_segments_into,
    scatter_rows_into, undonate, write_blocks_into, write_generation, write_row_runs_into,
    write_state_rows, written_in_place,
};
pub(crate) use ids::{name_buffer, resolved};
pub(crate) use mesh::kmd_mesh_engine;
pub(crate) use query::{
    attachable, cards, elementwise_mode, matmul_mode, numerics, on_a_mesh, supports_batched_layout,
    supports_dram, supports_exact_matmul,
};
pub(crate) use queue::{keep_past_capture, run, run_if_attached, try_run, try_sync};
pub(crate) use settings::{configure_session, EAGER_SPREAD};

use crate::error::TtError;

/// A tensor kept on the device: by the engine's own numbering inside an
/// [`Engine`]; by a process-wide number, never reused, on the caller's side
/// of the server (`server::Ids` translates).
pub type BufferId = u64;

fn no_traces() -> TtError {
    TtError::unsupported("this engine does not capture traces")
}

fn unsupported() -> TtError {
    TtError::unsupported("this engine keeps no tensors on the device")
}
