//! The callers' side of the queue: jobs sent to a device's server thread, waited for or not.

use std::sync::mpsc::{self, Sender};
use std::sync::Arc;

use crate::error::TtError;
use crate::server::attachments::{ensure_attached, is_attached, with_attached};
use crate::server::ids::{name, Ids};
use crate::server::serve::{guarded, tagged, Job, Poison};
use crate::server::{BufferId, Engine};
use crate::TtDevice;

/// Run `job` on `device`'s engine and wait for it.
///
/// # Panics
///
/// If `device` has no engine and the registry cannot attach one, or its
/// server thread has gone: Burn's ops cannot return an error, and quietly
/// computing on the host instead would make the device path unobservable.
/// [`try_run`] returns the error.
pub(crate) fn run<R: Send + 'static>(
    device: TtDevice,
    job: impl FnOnce(&mut dyn Engine, &mut Ids) -> R + Send + 'static,
) -> R {
    try_run(device, job).unwrap_or_else(|e| panic!("{e}"))
}

/// The queue to `device`'s server and the cell its panic is recorded in,
/// attaching the device through the registry if nothing serves it yet.
fn handle(device: TtDevice) -> Result<(Sender<Job>, Poison), TtError> {
    let get = || {
        with_attached(|a| {
            a.get(&device)
                .filter(|d| d.live())
                .map(|d| (d.jobs.clone(), d.poison.clone()))
        })
    };
    if let Some(h) = get() {
        return Ok(h);
    }
    ensure_attached(device)?;
    get().ok_or(TtError::NotAttached { device })
}

/// Why `device`'s server cannot answer: its job panicked, or it is gone.
fn stopped(device: TtDevice, poison: &Poison) -> TtError {
    poison.get().cloned().unwrap_or_else(|| {
        TtError::Device(format!("{device}'s server thread stopped during a job"))
    })
}

/// [`run`], returning the error: the device is not attached, or its server
/// panicked (this job's or an earlier one's).
pub(crate) fn try_run<R: Send + 'static>(
    device: TtDevice,
    job: impl FnOnce(&mut dyn Engine, &mut Ids) -> R + Send + 'static,
) -> Result<R, TtError> {
    let (sender, poison) = handle(device)?;
    let (tx, rx) = mpsc::channel();
    let caught = poison.clone();
    sender
        .send(tagged(Box::new(move |engine, ids| {
            // Caught here, not only by the server loop, so the caller is
            // answered with the panic after it is recorded.
            let _ = tx.send(guarded(&caught, device, || job(engine, ids)));
        })))
        .map_err(|_| stopped(device, &poison))?;
    let _wait = crate::startup::span(crate::startup::Stage::Wait);
    match rx.recv() {
        Ok(reply) => reply,
        Err(_) => Err(stopped(device, &poison)),
    }
}

/// Queue `job` on `device`'s server, without waiting.
pub(super) fn send(device: TtDevice, job: Job) {
    let (sender, poison) = handle(device).unwrap_or_else(|e| panic!("{e}"));
    sender
        .send(tagged(job))
        .unwrap_or_else(|_| panic!("{}", stopped(device, &poison)));
}

/// [`run`] only if `device` already has an engine: `None` otherwise, and the
/// registry is not asked. For cleanup that must never open a card.
pub(crate) fn run_if_attached<R: Send + 'static>(
    device: TtDevice,
    job: impl FnOnce(&mut dyn Engine, &mut Ids) -> R + Send + 'static,
) -> Option<R> {
    if !is_attached(device) {
        return None;
    }
    try_run(device, job).ok()
}

/// [`Engine::keep_past_capture`] in the queue's order, without waiting: `on` holds for what is queued after
/// it. Nothing for a device that is not attached or has stopped, whose next op says so.
pub(crate) fn keep_past_capture(device: TtDevice, on: bool) {
    if !is_attached(device) {
        return;
    }
    if let Ok((sender, _)) = handle(device) {
        let _ = sender.send(tagged(Box::new(move |e, _| e.keep_past_capture(on))));
    }
}

/// Wait for everything queued on `device`, and report the first failure, if
/// there was one. Nothing to do, and no error, for a device that is not
/// attached.
pub(crate) fn try_sync(device: TtDevice) -> Result<(), TtError> {
    if !is_attached(device) {
        return Ok(());
    }
    try_run(device, |e, ids| ids.healthy().and_then(|()| e.usable()))?
}

/// [`run`], timed by `kind` (`crate::traffic::device_time`).
pub(super) fn timed_run<R: Send + 'static>(
    kind: &'static str,
    device: TtDevice,
    job: impl FnOnce(&mut dyn Engine, &mut Ids) -> R + Send + 'static,
) -> R {
    crate::traffic::timed(kind, || run(device, job))
}

/// An op that makes a buffer, without waiting for it (B8): the result is
/// named now, `dims` its shape as the caller computes it; the server runs
/// `op` in order, translating the buffers it reads, and records what it made
/// -- or, if `op` fails, why, which the first wait on the result reports
/// (`what` says which op). An op on a buffer that was never made fails the
/// same way, naming the first failure.
pub(super) fn submit(
    kind: &'static str,
    device: TtDevice,
    dims: [usize; 2],
    what: impl FnOnce() -> String + Send + 'static,
    op: impl FnOnce(&mut dyn Engine, &Ids) -> Result<(BufferId, [usize; 2]), TtError> + Send + 'static,
) -> (BufferId, [usize; 2]) {
    let id = name(dims);
    crate::traffic::timed(kind, || {
        send(
            device,
            Box::new(move |engine, ids| {
                let made = op(engine, ids).and_then(|(e, got)| {
                    if got == dims {
                        Ok(e)
                    } else {
                        engine.free(e);
                        Err(TtError::Device(format!(
                            "made [{}, {}] where [{}, {}] was expected",
                            got[0], got[1], dims[0], dims[1]
                        )))
                    }
                });
                let made = made.map_err(|e| {
                    Arc::new(TtError::Op {
                        what: what(),
                        device,
                        cause: Arc::new(e),
                    })
                });
                if let Err(why) = &made {
                    if ids.failed.is_none() {
                        if let Some(context) = engine.failure_context() {
                            eprintln!("burn-tt: the first failure ({why}), the devices: {context}");
                        }
                    }
                    ids.failed.get_or_insert_with(|| why.clone());
                }
                ids.map.insert(id, made);
            }),
        )
    });
    (id, dims)
}

/// [`submit`] for an op that makes several buffers (`dims` theirs, in order): each named now; if
/// the op fails, or makes another count or shape, every one of them reports it.
pub(super) fn submit_many(
    kind: &'static str,
    device: TtDevice,
    dims: Vec<[usize; 2]>,
    what: impl FnOnce() -> String + Send + 'static,
    op: impl FnOnce(&mut dyn Engine, &Ids) -> Result<Vec<(BufferId, [usize; 2])>, TtError>
        + Send
        + 'static,
) -> Vec<(BufferId, [usize; 2])> {
    let named: Vec<(BufferId, [usize; 2])> = dims.iter().map(|&d| (name(d), d)).collect();
    let ids: Vec<BufferId> = named.iter().map(|n| n.0).collect();
    crate::traffic::timed(kind, || {
        send(
            device,
            Box::new(move |engine, map| {
                let made = op(engine, map).and_then(|got| {
                    let shapes: Vec<[usize; 2]> = got.iter().map(|g| g.1).collect();
                    if shapes == dims {
                        Ok(got)
                    } else {
                        for (e, _) in got {
                            engine.free(e);
                        }
                        Err(TtError::Device(format!(
                            "made {shapes:?} where {dims:?} was expected"
                        )))
                    }
                });
                match made {
                    Ok(got) => {
                        for (&id, (e, _)) in ids.iter().zip(got) {
                            map.map.insert(id, Ok(e));
                        }
                    }
                    Err(e) => {
                        let why = Arc::new(TtError::Op {
                            what: what(),
                            device,
                            cause: Arc::new(e),
                        });
                        if map.failed.is_none() {
                            if let Some(context) = engine.failure_context() {
                                eprintln!(
                                    "burn-tt: the first failure ({why}), the devices: {context}"
                                );
                            }
                        }
                        map.failed.get_or_insert_with(|| why.clone());
                        for &id in &ids {
                            map.map.insert(id, Err(why.clone()));
                        }
                    }
                }
            }),
        )
    });
    named
}
