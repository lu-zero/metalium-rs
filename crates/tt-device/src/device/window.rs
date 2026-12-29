//! TLB windows as a [`Device`] hands them out: the handle, the pool it returns to, and what each
//! window points at.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use tt_isa::noc::{NocCoord, NocId};

use super::Device;
use crate::tlb::{self, TlbConfig, WindowKind, KERNEL_RESERVED_WINDOW, NUM_2MIB_WINDOWS};
use crate::{Result, Transport, TransportError};

/// A TLB window reserved for this `Device`'s use.
///
/// Returned by [`Device::alloc_window`]. Dropping it returns the index to the
/// `Device`'s pool; [`Device::free_window`] does the same, explicitly. Not
/// `Copy`: two callers holding the same index would retarget the window under
/// each other.
///
/// The pool is shared rather than borrowed because `Drop` cannot take
/// `&mut Device`, and a window that borrowed its device would make holding
/// several at once -- what every multi-window transfer does -- a borrow
/// conflict. Before this, a dropped window was lost to the pool for the rest of
/// the process, silently; that cost the Phase 1 silicon gate a run.
pub struct Window {
    pub(super) index: u16,
    pub(super) kind: WindowKind,
    pool: Arc<Mutex<Pool>>,
}

impl std::fmt::Debug for Window {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Window")
            .field("index", &self.index)
            .field("kind", &self.kind)
            .finish()
    }
}

impl PartialEq for Window {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && Arc::ptr_eq(&self.pool, &other.pool)
    }
}

impl Eq for Window {}

impl Drop for Window {
    fn drop(&mut self) {
        // A poisoned pool means a panic while it was held; the index is lost,
        // which is the old behaviour and no worse than the panic itself.
        if let Ok(mut pool) = self.pool.lock() {
            pool.release(self.index);
        }
    }
}

impl Window {
    pub fn index(&self) -> u16 {
        self.index
    }

    pub fn kind(&self) -> WindowKind {
        self.kind
    }
}

/// What a window is currently pointing at, so that redundant reconfiguration can be
/// skipped.
///
/// Shadowing is not an optimisation, it is a necessity: the configuration registers
/// are write-only. It happens to also be an optimisation, since each configuration
/// write is a slow uncached MMIO round trip — the same reason `ethdump.c:264` caches
/// them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Shadow {
    words: [u32; 3],
    readable: bool,
}

/// The windows a `Device` has not handed out, and what each configured one
/// points at. Shared with every [`Window`] so that dropping one can return it.
#[derive(Debug)]
pub(super) struct Pool {
    /// Windows not currently handed out, lowest first.
    pub(super) free: Vec<u16>,
    pub(super) shadow: BTreeMap<u16, Shadow>,
}

impl Pool {
    /// Return `index` to the free list, dropping its shadow entry so the next
    /// holder cannot inherit a stale belief about where it points. The hardware
    /// configuration is left as it was: there is no "unconfigured" state to
    /// restore it to, and the next holder reconfigures before use.
    fn release(&mut self, index: u16) {
        self.shadow.remove(&index);
        let insert_at = self.free.partition_point(|&i| i < index);
        debug_assert!(self.free.get(insert_at) != Some(&index), "double release");
        self.free.insert(insert_at, index);
    }
}

impl<T: Transport> Device<T> {
    fn pool(&self) -> MutexGuard<'_, Pool> {
        // Poisoning needs a panic inside `Pool::release` or the few lines below
        // that hold the lock, none of which can panic; recover rather than
        // propagate a panic from an unrelated thread.
        self.pool.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Refuse a window handed out by a different `Device`: its index means a
    /// different window of a different chip's BAR here.
    pub(super) fn check_owned(&self, window: &Window) -> Result<()> {
        if Arc::ptr_eq(&window.pool, &self.pool) {
            Ok(())
        } else {
            Err(TransportError::Hazard {
                address: 0,
                reason: "this window was allocated by a different Device",
            })
        }
    }

    /// Reserve a window of the requested geometry.
    pub fn alloc_window(&mut self, kind: WindowKind) -> Result<Window> {
        if self.transport.arbitrates_windows() {
            let claimed = {
                let pool = self.pool();
                pool.free.iter().any(|&i| tlb::window_kind(i) == Some(kind))
            };
            if !claimed {
                let index = self.transport.claim_window(kind)?;
                if tlb::window_kind(index) != Some(kind) || index == KERNEL_RESERVED_WINDOW {
                    return Err(TransportError::OutOfBounds {
                        bar: kind.bar(),
                        offset: index as u64,
                        len: kind.size(),
                    });
                }
                let mut pool = self.pool();
                // A claimed window has no shadow yet: nothing this process wrote says where it points.
                pool.shadow.remove(&index);
                let at = pool.free.partition_point(|&i| i < index);
                pool.free.insert(at, index);
            }
        }
        let mut pool = self.pool();
        let position = pool
            .free
            .iter()
            .position(|&i| tlb::window_kind(i) == Some(kind));
        match position {
            Some(p) => {
                let index = pool.free.remove(p);
                drop(pool);
                Ok(Window {
                    index,
                    kind,
                    pool: Arc::clone(&self.pool),
                })
            }
            None => Err(TransportError::OutOfBounds {
                bar: kind.bar(),
                offset: 0,
                len: 0,
            }),
        }
    }

    /// Return a window to the pool now. Dropping it does the same; this is the
    /// spelling for a caller that wants the release to be visible.
    pub fn free_window(&mut self, window: Window) {
        debug_assert!(
            Arc::ptr_eq(&window.pool, &self.pool),
            "freed a window allocated by a different Device"
        );
        drop(window);
    }

    /// Point a window at a device address in a tile, if it is not already there.
    pub(super) fn retarget<N: NocId>(
        &mut self,
        window: &Window,
        coord: NocCoord<N>,
        base_address: u64,
    ) -> Result<()> {
        self.check_owned(window)?;
        let config = TlbConfig::unicast(base_address, coord);
        let words = config
            .encode(window.kind)
            .map_err(|_| TransportError::Misaligned {
                bar: window.kind.bar(),
                offset: base_address,
                len: window.kind.size(),
                reason: "device address is not window-aligned",
            })?;
        let shadow = Shadow {
            words,
            readable: config.is_readable(),
        };

        if self.pool().shadow.get(&window.index) == Some(&shadow) {
            return Ok(());
        }
        tlb::write_config(&mut self.transport, window.index, &config)?;
        self.traffic.retargets += 1;
        self.traffic.write_calls += 3;
        self.traffic.bytes_written += 12;
        self.pool().shadow.insert(window.index, shadow);
        Ok(())
    }
}

/// Number of 2 MiB windows available to callers, after the kernel reservation.
pub const USABLE_2MIB_WINDOWS: u16 = NUM_2MIB_WINDOWS - 1;
