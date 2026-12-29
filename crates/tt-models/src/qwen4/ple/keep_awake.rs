//! [`KeepAwake`]: small reads that keep a drive out of its sleep state while the table is in use.

use std::path::{Path, PathBuf};

/// Keeps the SSD holding the table awake while the table is in use, so a step's cold rows don't
/// wait for the drive to leave a power-saving state.
///
/// An idle NVMe drive drops into its autonomous power states (APST). Linux allows states up to
/// `nvme_core.default_ps_max_latency_us` (100 ms by default) to leave. Decode steps come tens to
/// hundreds of milliseconds apart, so each step's 16 cold rows paid the wake. On this host's drive,
/// 16 cold 4 KiB reads take 1.75 ms back to back but 7.9 ms after 120 ms idle, and the profiled
/// "host inputs" at an 8,192-token context were 6.4 ms against 0.09 ms with warm rows (profiles
/// 1797559068, 1797559458; `docs/learnings/silicon-operating-notes.md`).
///
/// Each [`touch`](Self::touch) (each lookup) marks the table in use. While the last touch is within
/// `window`, a thread reads one 4 KiB page of the table from the drive every `period`, with
/// `O_DIRECT` so the page cache can't answer it. That keeps the drive in its active state. Once the
/// window passes with no lookup, the thread waits, and the drive returns to power saving on its
/// own. Lowering the drive's latency tolerance instead (`/sys/class/nvme/*/power/
/// pm_qos_latency_tolerance_us`) needs root, and this works for any user.
///
/// It is best effort. If the file can't be opened with `O_DIRECT` (a filesystem without it, such
/// as tmpfs) or a read fails, the thread ends and lookups run as before.
pub(crate) struct KeepAwake {
    shared: std::sync::Arc<Awake>,
    thread: Option<std::thread::JoinHandle<()>>,
}

struct Awake {
    state: std::sync::Mutex<AwakeState>,
    wake: std::sync::Condvar,
    /// Pages read from the drive, for tests.
    reads: std::sync::atomic::AtomicU64,
}

struct AwakeState {
    last: Option<std::time::Instant>,
    stop: bool,
}

impl KeepAwake {
    /// The read interval while in use: well under the shortest gap after which the drive was
    /// measured slower (10 ms).
    pub(crate) const PERIOD: std::time::Duration = std::time::Duration::from_millis(5);
    /// How long after the last lookup the drive is kept awake: covers the host's pauses between
    /// a sequence's steps and between a prompt's chunks, and lets the drive sleep between requests.
    pub(crate) const WINDOW: std::time::Duration = std::time::Duration::from_secs(2);

    /// A keep-awake over `len` bytes of `path` from `offset`.
    pub(crate) fn new(
        path: PathBuf,
        offset: u64,
        len: u64,
        period: std::time::Duration,
        window: std::time::Duration,
    ) -> Self {
        let shared = std::sync::Arc::new(Awake {
            state: std::sync::Mutex::new(AwakeState {
                last: None,
                stop: false,
            }),
            wake: std::sync::Condvar::new(),
            reads: std::sync::atomic::AtomicU64::new(0),
        });
        let inner = shared.clone();
        let thread = std::thread::Builder::new()
            .name("ngram-keep-awake".into())
            .spawn(move || inner.run(&path, offset, len, period, window))
            .ok();
        Self { shared, thread }
    }

    /// Mark the table in use now.
    pub(crate) fn touch(&self) {
        self.shared
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last = Some(std::time::Instant::now());
        // Wakes the thread if it waits; nothing if it is already reading.
        self.shared.wake.notify_one();
    }

    /// Pages read from the drive so far.
    #[cfg(test)]
    pub(super) fn reads(&self) -> u64 {
        self.shared.reads.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Awake {
    fn run(
        &self,
        path: &Path,
        offset: u64,
        len: u64,
        period: std::time::Duration,
        window: std::time::Duration,
    ) {
        use std::os::unix::fs::{FileExt, OpenOptionsExt};
        const PAGE: u64 = 4096;
        let Ok(file) = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        else {
            return;
        };
        // `O_DIRECT` needs a buffer, offset and length aligned to the block size.
        let layout = std::alloc::Layout::from_size_align(PAGE as usize, PAGE as usize)
            .expect("a page layout");
        // SAFETY: a non-zero size; freed below with the same layout.
        let buf = unsafe { std::alloc::alloc_zeroed(layout) };
        if buf.is_null() {
            return;
        }
        // SAFETY: `buf` is `PAGE` bytes, live until the dealloc below, and only this thread uses it.
        let page = unsafe { std::slice::from_raw_parts_mut(buf, PAGE as usize) };
        let first = offset.div_ceil(PAGE) * PAGE;
        let pages = ((offset + len).saturating_sub(first) / PAGE).max(1);
        let mut i = 0u64;
        loop {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.stop {
                    break;
                }
                match state.last {
                    Some(t) if t.elapsed() < window => break,
                    _ => state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner()),
                }
            }
            if state.stop {
                break;
            }
            drop(state);
            // A different page each time (a stride prime to most counts), so the drive's own
            // cache doesn't hold it either.
            if file
                .read_exact_at(page, first + (i * 7919 % pages) * PAGE)
                .is_err()
            {
                break;
            }
            self.reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            i += 1;
            std::thread::sleep(period);
        }
        // SAFETY: allocated above with `layout` and not used after this.
        unsafe { std::alloc::dealloc(buf, layout) };
    }
}

impl Drop for KeepAwake {
    fn drop(&mut self) {
        self.shared
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stop = true;
        self.shared.wake.notify_one();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
