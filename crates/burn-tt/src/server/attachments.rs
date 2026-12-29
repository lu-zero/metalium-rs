//! Attaching and detaching devices: who serves which, and the guards that keep them attached.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

use crate::error::TtError;
use crate::server::serve::{Job, Poison};
use crate::server::Serve;
use crate::{MatmulMode, TtDevice};
use tt_kernels::matrix_eltwise::ElementwiseMode;

pub(super) struct Attached {
    pub(super) jobs: Sender<Job>,
    pub(super) elementwise: ElementwiseMode,
    pub(super) matmul: MatmulMode,
    pub(super) exact_matmul_ok: bool,
    /// The attachment's numeric contract ([`crate::Numerics`]).
    pub(super) numerics: crate::Numerics,
    pub(super) poison: Poison,
    /// Set once the factory has served the first job's worth of state: until
    /// then `elementwise` is a placeholder.
    ready: bool,
    /// Attached by the registry on first use (or [`init`](crate::init)) rather
    /// than by [`attach`]; the configuration it was attached with.
    config: Option<crate::TtConfig>,
    /// The process's fork count when this was attached: an attachment from
    /// before a `fork` has no server thread in the child.
    epoch: u32,
    /// Whether the engine keeps tensors on the device, asked once.
    pub(super) supports_dram: Arc<OnceLock<bool>>,
    /// Whether the engine takes `Engine::matmul_dram_batched_layout`, asked once.
    pub(super) supports_layout: Arc<OnceLock<bool>>,
    pub(super) on_a_mesh: Arc<OnceLock<bool>>,
    /// This attachment's number, unique in the process: what a cache of
    /// device buffers made for it ([`attachment`]) is keyed by, so a later
    /// attachment of the same device never reads them.
    serial: u64,
}

impl Attached {
    fn auto(&self) -> bool {
        self.config.is_some()
    }

    /// Is the server thread of this attachment running in *this* process?
    pub(super) fn live(&self) -> bool {
        self.epoch == FORKS.load(Ordering::Relaxed)
    }
}

/// How many times this process has been forked from (counted in the child).
///
/// A forked child has only the forking thread: the server threads of the
/// parent's attachments are gone, though their queues are still there, so a
/// job sent to one would wait forever. Attachments from an earlier epoch are
/// treated as absent. (`fork_scope` runs every simulator gate in such a child.)
static FORKS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

extern "C" fn count_fork() {
    FORKS.fetch_add(1, Ordering::SeqCst);
}

fn note_forks() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: `count_fork` is async-signal-safe (one atomic add) and
        // `pthread_atfork` only registers it.
        unsafe {
            libc::pthread_atfork(None, None, Some(count_fork));
        }
    });
}

static ATTACHED: Mutex<Option<HashMap<TtDevice, Attached>>> = Mutex::new(None);

pub(super) fn locked<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

pub(super) fn with_attached<R>(f: impl FnOnce(&mut HashMap<TtDevice, Attached>) -> R) -> R {
    let mut guard = locked(&ATTACHED);
    f(guard.get_or_insert_with(HashMap::new))
}

/// Numbers each attachment ([`Attached::serial`]).
static SERIAL: AtomicU64 = AtomicU64::new(1);

/// The number of `device`'s running attachment in this process, if any: a
/// cache of buffers made on the device keeps it beside them and drops them
/// once it changes (the buffers were another attachment's).
pub(crate) fn attachment(device: TtDevice) -> Option<u64> {
    with_attached(|a| a.get(&device).filter(|d| d.live()).map(|d| d.serial))
}

/// The devices with a running attachment, in this process.
pub(crate) fn attached_devices() -> Vec<TtDevice> {
    with_attached(|a| {
        a.iter()
            .filter(|(_, d)| d.live())
            .map(|(k, _)| *k)
            .collect()
    })
}

pub(crate) fn is_attached(device: TtDevice) -> bool {
    with_attached(|a| a.get(&device).is_some_and(Attached::live))
}

/// Serializes first-use attachment, so one factory call opens one card.
static OPENING: Mutex<()> = Mutex::new(());

/// Devices the registry attached, for the life of the process: the guards are
/// never dropped, since statics are not, and the driver's cleanup write covers
/// process exit (`tt-kmd/src/lib.rs`). [`detach`](crate::detach) removes one.
static AUTO: Mutex<Option<HashMap<TtDevice, AttachGuard>>> = Mutex::new(None);

/// Devices the registry could not attach, and why: the next op says the same
/// thing at once instead of opening the card again.
static FAILED: Mutex<Option<HashMap<TtDevice, TtError>>> = Mutex::new(None);

fn failures<R>(f: impl FnOnce(&mut HashMap<TtDevice, TtError>) -> R) -> R {
    f(locked(&FAILED).get_or_insert_with(HashMap::new))
}

/// Forget every remembered attach failure: the registry changed.
pub(crate) fn forget_failures() {
    failures(|f| f.clear());
}

/// Make sure `device` has an engine, attaching it through the registry
/// ([`crate::set_default_engine`]; silicon unless set) the first time it is
/// needed. An attach that failed fails again with the same error, without
/// calling the factory, until [`crate::init`] or [`crate::detach`].
pub(crate) fn ensure_attached(device: TtDevice) -> Result<(), TtError> {
    match with_attached(|a| a.get(&device).filter(|d| d.live()).map(|d| d.ready)) {
        Some(true) => return Ok(()),
        // Another thread is attaching it: wait for that to finish.
        Some(false) => {
            drop(locked(&OPENING));
            return Ok(());
        }
        None => {}
    }
    let _opening = locked(&OPENING);
    if is_attached(device) {
        return Ok(());
    }
    if let Some(e) = failures(|f| f.get(&device).cloned()) {
        return Err(e);
    }
    let result = crate::TtConfig::from_env().and_then(|cfg| attach_auto(device, cfg));
    if let Err(e) = &result {
        failures(|f| f.insert(device, e.clone()));
    }
    result
}

/// Attach `device` through the registry with `cfg` and keep it. The caller
/// holds [`OPENING`].
pub(crate) fn attach_auto(device: TtDevice, cfg: crate::TtConfig) -> Result<(), TtError> {
    let factory = crate::registry::default_factory(device, &cfg)?;
    let numerics = cfg.contract();
    let guard = attach_inner(device, factory, Some(cfg), numerics)?;
    let old = locked(&AUTO)
        .get_or_insert_with(HashMap::new)
        .insert(device, guard);
    drop(old);
    Ok(())
}

/// [`crate::init`]: attach `device` with `cfg` now, or confirm it already is.
pub(crate) fn init(device: TtDevice, cfg: crate::TtConfig) -> Result<(), TtError> {
    let _opening = locked(&OPENING);
    let existing = with_attached(|a| {
        a.get(&device)
            .filter(|d| d.live())
            .map(|d| (d.auto(), d.config.clone()))
    });
    match existing {
        Some((true, Some(have))) if have == cfg => Ok(()),
        Some((auto, _)) => Err(TtError::AlreadyAttached { device, auto }),
        None => {
            failures(|f| f.remove(&device));
            let result = attach_auto(device, cfg);
            if let Err(e) = &result {
                failures(|f| f.insert(device, e.clone()));
            }
            result
        }
    }
}

/// [`crate::detach`]: detach a device the registry attached, dropping its
/// hardware, and forget a failed attach so the next op tries again.
pub(crate) fn detach(device: TtDevice) -> Result<(), TtError> {
    let _opening = locked(&OPENING);
    failures(|f| f.remove(&device));
    let guard = locked(&AUTO).as_mut().and_then(|m| m.remove(&device));
    match guard {
        Some(guard) => {
            drop(guard);
            Ok(())
        }
        None if is_attached(device) => Err(TtError::Device(format!(
            "{device} was attached with burn_tt::attach: drop its AttachGuard to detach it"
        ))),
        None => Ok(()),
    }
}

/// Keeps `device` attached; dropping it detaches the device and drops its
/// hardware.
#[must_use = "dropping the guard detaches the device at once"]
pub struct AttachGuard {
    device: TtDevice,
    thread: Option<JoinHandle<()>>,
    /// The server thread of devices attached together ([`attach_together`]): joined by the
    /// last of their guards to go.
    shared: Option<Arc<Mutex<Option<JoinHandle<()>>>>>,
    epoch: u32,
}

impl Drop for AttachGuard {
    fn drop(&mut self) {
        if self.epoch != FORKS.load(Ordering::Relaxed) {
            // Made before a fork: the thread is the parent's, and there is
            // nothing here to join or detach.
            std::mem::forget(self.thread.take());
            std::mem::forget(self.shared.take());
            return;
        }
        // Removing the sender closes the queue; the server's `recv` fails and
        // `serve` returns, and so does the factory, dropping the hardware.
        with_attached(|a| a.remove(&self.device));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        // `Arc::into_inner` is `Some` for exactly one guard: the last.
        if let Some(t) = self
            .shared
            .take()
            .and_then(Arc::into_inner)
            .and_then(|m| m.into_inner().unwrap_or_else(|p| p.into_inner()))
        {
            let _ = t.join();
        }
    }
}

/// Attach several devices served by **one** server thread, which runs `factory` with a
/// [`Serve`] a device, in `devices`' order (it calls [`Serve::serve_together`], or serves them
/// some other way). For hardware that cannot leave the thread that opened it and presents
/// several chips: the simulator's multi-chip builds, so a gate can hold a `TtDevice` a chip.
/// Each device is detached by its own guard; the thread is joined when the last one goes.
///
/// Refused, attaching none, if any device is already attached.
pub fn attach_together<F>(devices: &[TtDevice], factory: F) -> Result<Vec<AttachGuard>, TtError>
where
    F: FnOnce(Vec<Serve>) -> Result<(), TtError> + Send + 'static,
{
    note_forks();
    let epoch = FORKS.load(Ordering::SeqCst);
    let mut serves = Vec::with_capacity(devices.len());
    let mut readies = Vec::with_capacity(devices.len());
    let refused = with_attached(|a| {
        if let Some(d) = devices.iter().find(|d| a.get(d).is_some_and(|x| x.live())) {
            return Some(TtError::AlreadyAttached {
                device: *d,
                auto: a[d].auto(),
            });
        }
        if let Some((_, d)) = devices
            .iter()
            .enumerate()
            .find(|(i, d)| devices[..*i].contains(d))
        {
            return Some(TtError::Device(format!("{d} is named twice")));
        }
        for &device in devices {
            let (jobs_tx, jobs_rx) = mpsc::channel::<Job>();
            let (ready_tx, ready_rx) = mpsc::channel();
            let poison = Poison::default();
            a.insert(
                device,
                Attached {
                    jobs: jobs_tx,
                    elementwise: ElementwiseMode::Sfpu,
                    matmul: MatmulMode::Fast,
                    exact_matmul_ok: true,
                    numerics: crate::Numerics::Reference,
                    poison: poison.clone(),
                    ready: false,
                    config: None,
                    epoch,
                    supports_dram: Arc::default(),
                    supports_layout: Arc::default(),
                    on_a_mesh: Arc::default(),
                    serial: SERIAL.fetch_add(1, Ordering::Relaxed),
                },
            );
            serves.push(Serve {
                ready: ready_tx,
                jobs: jobs_rx,
                device,
                poison,
            });
            readies.push(ready_rx);
        }
        None
    });
    if let Some(e) = refused {
        return Err(e);
    }
    let failed: Vec<_> = serves.iter().map(|s| s.ready.clone()).collect();
    let spawned = std::thread::Builder::new()
        // The first's: a pair of cards serves its second on a thread of its own
        // (`crate::mesh_group::serve`).
        .name(
            devices
                .first()
                .map_or("burn-tt".into(), |d| format!("burn-tt {d}")),
        )
        .spawn(move || {
            let e = match factory(serves) {
                Ok(()) => TtError::Device("the engine factory returned without serving".into()),
                Err(e) => e,
            };
            for f in failed {
                let _ = f.send(Err(e.clone()));
            }
        });
    let thread = match spawned {
        Ok(t) => t,
        Err(e) => {
            with_attached(|a| devices.iter().for_each(|d| drop(a.remove(d))));
            return Err(TtError::Device(format!(
                "could not start the server thread: {e}"
            )));
        }
    };
    let shared = Arc::new(Mutex::new(Some(thread)));
    let guards: Vec<AttachGuard> = devices
        .iter()
        .map(|&device| AttachGuard {
            device,
            thread: None,
            shared: Some(shared.clone()),
            epoch,
        })
        .collect();
    drop(shared);
    for (&device, ready) in devices.iter().zip(readies) {
        match ready.recv() {
            Ok(Ok((mode, matmul, exact_ok))) => with_attached(|a| {
                let d = a.get_mut(&device).expect("reserved attachment");
                d.elementwise = mode;
                d.matmul = matmul;
                d.exact_matmul_ok = exact_ok;
                d.ready = true;
            }),
            // The guards detach every device and join the thread.
            Ok(Err(e)) => return Err(e),
            Err(_) => {
                return Err(TtError::Device(
                    "the server thread died before serving".into(),
                ))
            }
        }
    }
    Ok(guards)
}

/// Attach `device`: start its server thread and run `factory` on it.
///
/// `factory` builds the engine -- opening the hardware -- and calls
/// [`Serve::serve`] with it. It returns an error, rather than serving, if the
/// hardware cannot be opened; `attach` returns that error. Attaching a device
/// that is already attached is refused ([`TtError::AlreadyAttached`]).
///
/// This is the scoped, explicit way: nothing needs to call it, since a device
/// is attached through the registry the first time an op needs it
/// ([`crate::init`], [`crate::set_default_engine`]).
pub fn attach<F>(device: TtDevice, factory: F) -> Result<AttachGuard, TtError>
where
    F: FnOnce(Serve) -> Result<(), TtError> + Send + 'static,
{
    attach_inner(device, factory, None, crate::Numerics::Reference)
}

/// [`attach`] under the numeric contract `numerics` ([`crate::attach_with`]).
pub(crate) fn attach_under<F>(
    device: TtDevice,
    factory: F,
    numerics: crate::Numerics,
) -> Result<AttachGuard, TtError>
where
    F: FnOnce(Serve) -> Result<(), TtError> + Send + 'static,
{
    attach_inner(device, factory, None, numerics)
}

/// [`attach`]; `config` is `Some` for the registry's attachments.
fn attach_inner<F>(
    device: TtDevice,
    factory: F,
    config: Option<crate::TtConfig>,
    numerics: crate::Numerics,
) -> Result<AttachGuard, TtError>
where
    F: FnOnce(Serve) -> Result<(), TtError> + Send + 'static,
{
    note_forks();
    let epoch = FORKS.load(Ordering::SeqCst);
    let (jobs_tx, jobs_rx) = mpsc::channel::<Job>();
    let (ready_tx, ready_rx) = mpsc::channel();
    let poison = Poison::default();
    let served_poison = poison.clone();
    let existing = with_attached(|a| match a.get(&device) {
        Some(d) if d.live() => Some(d.auto()),
        _ => {
            // Absent, or from before a fork: replaced.
            a.insert(
                device,
                Attached {
                    jobs: jobs_tx,
                    elementwise: ElementwiseMode::Sfpu,
                    matmul: MatmulMode::Fast,
                    exact_matmul_ok: true,
                    numerics,
                    poison,
                    ready: false,
                    config,
                    epoch,
                    supports_dram: Arc::default(),
                    supports_layout: Arc::default(),
                    on_a_mesh: Arc::default(),
                    serial: SERIAL.fetch_add(1, Ordering::Relaxed),
                },
            );
            None
        }
    });
    if let Some(auto) = existing {
        return Err(TtError::AlreadyAttached { device, auto });
    }
    let failed = ready_tx.clone();
    let thread = std::thread::Builder::new()
        .name(format!("burn-tt {device}"))
        .spawn(move || {
            let serve = Serve {
                ready: ready_tx,
                jobs: jobs_rx,
                device,
                poison: served_poison,
            };
            match factory(serve) {
                Ok(()) => {
                    let _ = failed.send(Err(TtError::Device(
                        "the engine factory returned without serving".into(),
                    )));
                }
                Err(e) => {
                    let _ = failed.send(Err(e));
                }
            }
        })
        .map_err(|e| TtError::Device(format!("could not start the server thread: {e}")))?;
    let guard = AttachGuard {
        device,
        thread: Some(thread),
        shared: None,
        epoch,
    };
    match ready_rx.recv() {
        Ok(Ok((mode, matmul, exact_ok))) => {
            with_attached(|a| {
                let d = a.get_mut(&device).expect("reserved attachment");
                d.elementwise = mode;
                d.matmul = matmul;
                d.exact_matmul_ok = exact_ok;
                d.ready = true;
            });
            Ok(guard)
        }
        Ok(Err(e)) => Err(e),
        Err(_) => Err(TtError::Device(
            "the server thread died before serving".into(),
        )),
    }
}
