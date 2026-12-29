//! The server thread's side: a device's queue of jobs, run on its engine ([`Serve`]).

use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, OnceLock};

use crate::error::TtError;
use crate::server::ids::Ids;
use crate::server::Engine;
#[cfg(doc)]
use crate::server::{attach, AttachGuard};
use crate::{MatmulMode, TtDevice};
use tt_kernels::matrix_eltwise::ElementwiseMode;

pub(super) type Job = Box<dyn FnOnce(&mut dyn Engine, &mut Ids) + Send>;

/// `job`, charged to `op` on the server thread for the time it takes
/// (`report::server_report`), and to the model code's `section` in a capture's records.
pub(super) fn timed_job(op: &'static str, section: &'static str, job: Job) -> Job {
    Box::new(move |engine, ids| {
        engine.set_op_label(op);
        engine.set_op_section(section);
        let t0 = std::time::Instant::now();
        job(engine, ids);
        crate::report::served(op, t0.elapsed());
    })
}

/// `job`, counted against the innermost op on this thread (`OpStat::jobs`)
/// and timed on the server thread under that op.
pub(super) fn tagged(job: Job) -> Job {
    timed_job(
        crate::report::queued(),
        crate::profile::current_section(),
        job,
    )
}

/// Handed to an [`attach`] factory: call [`Serve::serve`] with the engine once
/// it exists, and it runs the device's jobs until the device is detached.
pub struct Serve {
    pub(super) ready: Sender<Result<(ElementwiseMode, MatmulMode, bool), TtError>>,
    pub(super) jobs: Receiver<Job>,
    pub(super) device: TtDevice,
    pub(super) poison: Poison,
}

/// Why a server thread stopped running jobs: the panic of the job that
/// killed it. Shared with the callers, who report it instead of "the thread
/// has stopped".
pub(super) type Poison = Arc<OnceLock<TtError>>;

/// Run `f`, turning a panic into [`TtError::ServerPanicked`] and recording it
/// in `poison`: the engine's state after a panic is not to be trusted, so no
/// later job runs on it.
pub(super) fn guarded<R>(
    poison: &Poison,
    device: TtDevice,
    f: impl FnOnce() -> R,
) -> Result<R, TtError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|payload| {
        let message = payload
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "a panic with no message".into());
        let e = TtError::ServerPanicked { device, message };
        let _ = poison.set(e.clone());
        poison.get().cloned().unwrap_or(e)
    })
}

impl Serve {
    /// Serve jobs on `engine` until the [`AttachGuard`] is dropped.
    ///
    /// A job that panics ends the engine's service, not the thread's: the
    /// queue is drained without running anything, so callers waiting on a
    /// reply get the panic's message ([`TtError::ServerPanicked`]) rather
    /// than a closed channel.
    pub fn serve(self, engine: &mut dyn Engine) {
        self.serve_in_turns(engine, |_| ());
    }

    /// The device whose jobs these are.
    pub(crate) fn device(&self) -> TtDevice {
        self.device
    }

    /// [`Serve::serve`], each job run while what `turn` returned for it is held: how a card whose
    /// sessions another thread also reaches ([`crate::mesh_group`]) keeps it out during a job.
    pub(crate) fn serve_in_turns<G>(
        self,
        engine: &mut dyn Engine,
        mut turn: impl FnMut(&mut dyn Engine) -> G,
    ) {
        let _ = self.ready.send(Ok((
            engine.elementwise_mode(),
            engine.matmul_mode(),
            engine.supports_exact_matmul(),
        )));
        let mut ids = Ids::default();
        while let Ok(job) = self.jobs.recv() {
            if self.poison.get().is_some() {
                continue;
            }
            let _turn = turn(engine);
            let _ = guarded(&self.poison, self.device, || job(engine, &mut ids));
        }
    }

    /// Serve several devices on this one thread, each `Serve` on its own engine, until every
    /// one is detached: how one hardware owner that cannot leave its thread -- the simulator, a
    /// process-wide singleton presenting several chips -- serves a [`TtDevice`] a chip, so a
    /// gate can hold two Burn devices at once (data-parallel collectives, `step293`).
    ///
    /// Each device's jobs run in the order they were sent; different devices' jobs interleave
    /// in the order they arrive. A job that panics ends its own device's service, as in
    /// [`Serve::serve`], not the others'.
    pub fn serve_together<'a>(served: Vec<(Serve, &'a mut (dyn Engine + 'a))>) {
        let (tx, rx) = mpsc::channel::<(usize, Job)>();
        let mut forwarders = Vec::with_capacity(served.len());
        let mut engines = Vec::with_capacity(served.len());
        for (i, (serve, engine)) in served.into_iter().enumerate() {
            let _ = serve.ready.send(Ok((
                engine.elementwise_mode(),
                engine.matmul_mode(),
                engine.supports_exact_matmul(),
            )));
            let (jobs, tx) = (serve.jobs, tx.clone());
            forwarders.push(std::thread::spawn(move || {
                while let Ok(job) = jobs.recv() {
                    if tx.send((i, job)).is_err() {
                        break;
                    }
                }
            }));
            engines.push((engine, Ids::default(), serve.poison, serve.device));
        }
        drop(tx);
        while let Ok((i, job)) = rx.recv() {
            let (engine, ids, poison, device) = &mut engines[i];
            if poison.get().is_some() {
                continue;
            }
            let _ = guarded(poison, *device, || {
                engine.claim_thread();
                job(&mut **engine, ids)
            });
        }
        for f in forwarders {
            let _ = f.join();
        }
    }
}
