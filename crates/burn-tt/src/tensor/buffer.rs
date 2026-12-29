//! A tensor's GDDR: the buffer its handles own, and a tensor's reference to it.

use std::sync::Arc;

use crate::server::{self, BufferId};
use crate::TtDevice;

/// A device buffer, read transposed or not.
#[derive(Clone, Debug)]
pub(crate) struct DramRef {
    pub(crate) buffer: Arc<Buffer>,
    pub(crate) transposed: bool,
    /// The generation of the buffer's contents this handle names: how many times a capture
    /// had written the buffer (its [`Buffer::root`]) in place when the handle was made
    /// ([`server::write_generation`]). A handle made from another carries its generation, so
    /// a view taken before a write stays behind it; a new buffer's handles are 0.
    pub(crate) generation: u64,
}

/// A row-major `[rows, cols]` matrix of stored device elements, freed when the last
/// tensor using it goes.
#[derive(Debug)]
pub(crate) struct Buffer {
    pub(crate) id: BufferId,
    pub(crate) device: TtDevice,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    /// For a view: the buffer whose slots it reads. Held, never read: the
    /// parent's slots are freed only once every view of them has gone.
    #[allow(dead_code)]
    pub(crate) parent: Option<Arc<Buffer>>,
    pub(crate) storage: crate::storage::StorageFormat,
    /// This buffer as a plain matrix of its transpose, for a matmul that reads it
    /// transposed as `B` ([`DramRef::plain_for_matmul`]).
    pub(crate) plain: std::sync::Mutex<PlainTranspose>,
}

/// A buffer's transpose, kept once it has been read transposed as a matmul's `B`
/// twice: the mover transposes a tile it reads transposed one datum at a time
/// (`READ_TRANSPOSED`, about 10 us a tile on silicon), so a weight used as `x @ W^T`
/// every step -- a tied output head -- is transposed once instead of every step.
#[derive(Debug, Default)]
pub(crate) enum PlainTranspose {
    /// Never read transposed as a matmul's `B`.
    #[default]
    Unread,
    /// Read once, transposed as it lies: a copy now would read it twice.
    ReadOnce,
    /// Read twice or more: the kept plain transpose.
    Kept(DramRef),
}

impl Buffer {
    /// The buffer whose slots this one reads: itself, or its parent's root for a view.
    pub(crate) fn root(&self) -> &Buffer {
        let mut b = self;
        while let Some(p) = &b.parent {
            b = p;
        }
        b
    }
}

impl DramRef {
    /// A handle over `buffer` (`transposed` as it is read) that names `generation` of its
    /// contents: the handle it was made from's ([`DramRef::generation`]).
    pub(crate) fn of(buffer: Arc<Buffer>, transposed: bool, generation: u64) -> Self {
        DramRef {
            buffer,
            transposed,
            generation,
        }
    }

    /// This handle, refused by name if a capture has written its buffer in place since the
    /// handle was made (`docs/guide/attention.md`): a read of a cache the step
    /// already overwrote, or of a view of it taken before the write, which would read rows
    /// from the step's future. Only a buffer the open capture owns as its state
    /// ([`server::donated_since`]) is written in place, so for every other buffer this is one
    /// atomic load.
    #[track_caller]
    pub(crate) fn current(&self) -> &Self {
        let root = self.buffer.root();
        if let Some(base) = server::donated_since(root.id) {
            let now = server::write_generation(root.id);
            if self.generation.max(base) < now {
                panic!(
                    "burn-tt: a read of buffer {} ([{}, {}]) after this capture wrote it in place: \
                     a state tensor (a cache) read after its own write, or a view of it taken \
                     before the write. Read the tensor the write returned.",
                    root.id, root.rows, root.cols
                );
            }
        }
        self
    }
    /// What a matmul reads as `B`: this, or for a transposed view of a buffer that
    /// another use has already read this way, that buffer's transpose as a plain
    /// matrix, made by `transpose` (a block copy) and kept beside the buffer while
    /// it lives. Never kept for a buffer written after it was made (a trace's input,
    /// a `copy_into` target) or while a training step is captured (whose replays
    /// write the parameters), as `TtTensor::derived` decides.
    pub(crate) fn plain_for_matmul(&self, transpose: impl FnOnce() -> DramRef) -> DramRef {
        let b = &self.buffer;
        if !self.transposed || b.parent.is_some() || b.storage != crate::storage::StorageFormat::F32
        {
            return self.clone();
        }
        let mut plain = b.plain.lock().unwrap_or_else(|p| p.into_inner());
        if server::is_written_in_place(b.id) || crate::trace::capturing_training(b.device) {
            *plain = PlainTranspose::Unread;
            return self.clone();
        }
        match *plain {
            PlainTranspose::Kept(ref copy) => copy.clone(),
            PlainTranspose::Unread => {
                *plain = PlainTranspose::ReadOnce;
                self.clone()
            }
            PlainTranspose::ReadOnce => {
                let copy = transpose();
                *plain = PlainTranspose::Kept(copy.clone());
                KEPT_TRANSPOSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                copy
            }
        }
    }
}

static KEPT_TRANSPOSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static KEPT_DERIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What this process has made and kept beside its sources so far: `(transposes, derived)`, a
/// weight's plain transpose for a product ([`DramRef::plain_for_matmul`]) and a tensor made from
/// another and kept ([`TtTensor::derived`]). A trace build's warm-ups exist to make these before
/// its captures (`tt_models::generate`); a capture that makes one read what a warm-up missed.
pub fn kept_made() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (KEPT_TRANSPOSES.load(Relaxed), KEPT_DERIVED.load(Relaxed))
}

impl Drop for Buffer {
    fn drop(&mut self) {
        server::free(self.device, self.id);
    }
}
