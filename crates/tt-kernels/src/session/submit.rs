//! Running jobs: how many units an op takes, dealing its jobs to them, and running a single tile's kernels.

use tt_device::{Device, Transport};
use tt_isa::noc::{Noc0, NocCoord};

use super::{reset_thread_state, reset_tile, Deferred, Session, RESET_BUDGET};
use crate::dm::Throttle;
use crate::matmul::{self, Fidelity, SrcRoute};
use crate::runtime::{self, Kernel, RoleImages, RunError};
use crate::tensor::{self, DramTensor, Step, TensorError};

/// Tiles of `t`, the unit [`Spread::Work`] counts in.
///
/// [`Spread::Work`]: super::Spread::Work
pub(super) fn tiles_of(t: &DramTensor) -> usize {
    let [r, c] = t.grid();
    r * c
}

/// `A[m,k] @ B[k,n]`, row-major, on `tile`, in as many runs as it takes
/// ([`matmul::matmul_chunked`]), each preceded by the tile reset
/// ([`reset_tile`], [`reset_thread_state`]) so no run inherits another's state.
#[allow(clippy::too_many_arguments)]
pub fn matmul_on<T: Transport>(
    dev: &mut Device<T>,
    tile: NocCoord<Noc0>,
    images: &RoleImages<'_>,
    a: &[f32],
    b: &[f32],
    mkn: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    budget: u64,
) -> Result<Vec<f32>, RunError> {
    matmul::matmul_chunked(a, b, mkn, route, fidelity, |a, b, mkn| {
        reset_tile(dev, tile)?;
        reset_thread_state(dev, tile, images)?;
        matmul::matmul(dev, tile, images, a, b, mkn, route, fidelity, budget)
    })
}

/// [`trace::OpRecord::shape`] of an op laid out as `queues`: each unit's steps, their kinds and
/// entry counts. Not their contents, which name the capture's own GDDR addresses.
///
/// Kept on disk with a residency plan, so made by a hasher without a random state; `std` does not
/// promise it across releases ([`std_hash`]).
///
/// [`trace::OpRecord::shape`]: crate::trace::OpRecord::shape
pub(super) fn shape_of(queues: &[Vec<Step>]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for (u, steps) in queues.iter().enumerate() {
        (u, steps.len()).hash(&mut h);
        for step in steps {
            match step {
                Step::List { what, entries } => (0u8, *what, entries.len()).hash(&mut h),
                Step::Kernel { .. } => 1u8.hash(&mut h),
                Step::Transfer {
                    what,
                    depth,
                    batches,
                } => {
                    (2u8, *what, *depth, batches.len()).hash(&mut h);
                    for b in batches {
                        (b.read.len(), b.write.len()).hash(&mut h);
                    }
                }
            }
        }
    }
    h.finish()
}

/// What `std`'s hasher makes of a constant, folded into the plan store's fingerprint: a toolchain
/// whose [`shape_of`] would differ reads no plan of this one's.
pub(super) fn std_hash() -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (0u8, "shape", usize::MAX).hash(&mut h);
    h.finish()
}

impl<T: Transport> Session<T> {
    /// Run an op's jobs over the units (see the module documentation) and
    /// return its output, or free the output and return the first error.
    ///
    /// Enqueue the operation through the ownership scheduler and optionally wait.
    pub(super) fn execute(
        &mut self,
        work: tensor::Work,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        // Work built without a unit count: its jobs go round-robin over the units the
        // spread gives an op its output's size.
        let units = self.spread_for(tiles_of(&work.out));
        self.execute_on(work, units, budget)
    }

    /// [`Session::execute`] for work built for `units` units (`Session::spread`): its
    /// jobs go to units `0..units`, as the builder that made them for that many expects.
    pub(super) fn execute_on(
        &mut self,
        work: tensor::Work,
        units: usize,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        let tensor::Work { out, jobs, desc } = work;
        self.submit_jobs_on(jobs, desc, units, budget)?;
        Ok(out)
    }

    /// Queue an op's `jobs`, which `desc` says what they are (the L2 graph's node,
    /// [`crate::graph`]).
    pub(crate) fn submit_jobs(
        &mut self,
        jobs: Vec<tensor::Job>,
        desc: crate::graph::OpDesc,
        budget: u64,
    ) -> Result<(), TensorError> {
        // Jobs built without a unit count, and with no output to size them by: as many
        // units as the spread gives that many jobs' work.
        let units = self.spread_for(jobs.len());
        self.submit_jobs_on(jobs, desc, units, budget)
    }

    /// Jobs for the first units, job `i` on unit `i`: `crate::mesh`'s ring-and-wait op, which
    /// `desc` says what it exchanges.
    pub(crate) fn submit_jobs_on_first(
        &mut self,
        jobs: Vec<tensor::Job>,
        desc: crate::graph::OpDesc,
    ) -> Result<(), TensorError> {
        self.pin_first = true;
        let units = jobs.len();
        let queued = self.submit_jobs_on(jobs, desc, units, RESET_BUDGET);
        self.pin_first = false;
        queued
    }

    /// [`Session::submit_jobs`] for jobs built for `units` units.
    pub(super) fn submit_jobs_on(
        &mut self,
        jobs: Vec<tensor::Job>,
        desc: crate::graph::OpDesc,
        units: usize,
        budget: u64,
    ) -> Result<(), TensorError> {
        // A joined op's parts must not depend on each other across units: no barrier is inside
        // an op (`graph::OpDesc::parts`).
        if let Some(c) = crate::graph::submitted_conflict(&desc) {
            return Err(TensorError::Shape(format!(
                "a joined op ({}) of {} parts: {c}",
                desc.name,
                desc.parts.len()
            )));
        }
        if self.profiler.is_some() {
            // The profile mode times this submission alone, under its label.
            self.profile_collect();
            let what = jobs
                .iter()
                .flatten()
                .find_map(|step| match step {
                    Step::List { what, .. } | Step::Transfer { what, .. } => Some(*what),
                    Step::Kernel { .. } => None,
                })
                .unwrap_or("control kernel");
            let label = self.op_label;
            if let Some(p) = self.profiler.as_mut() {
                p.expect_eager(label, what);
            }
            let result = self.submit_jobs_inner(jobs, desc, units, budget);
            if self.defer_sync && result.is_ok() {
                // Collected once the deferred sync has run.
                self.deferred = Some(Deferred::Op);
                return result;
            }
            self.profile_collect();
            return result;
        }
        if self.batching {
            return self.submit_jobs_inner(jobs, desc, units, budget);
        }
        let what = jobs
            .iter()
            .flatten()
            .find_map(|step| match step {
                Step::List { what, .. } | Step::Transfer { what, .. } => Some(*what),
                Step::Kernel { .. } => None,
            })
            .unwrap_or("control kernel");
        tensor::stats::timed(what, || self.submit_jobs_inner(jobs, desc, units, budget))
    }

    fn submit_jobs_inner(
        &mut self,
        jobs: Vec<tensor::Job>,
        desc: crate::graph::OpDesc,
        units: usize,
        budget: u64,
    ) -> Result<(), TensorError> {
        let queued = self.enqueue_work(jobs, desc, units, budget);
        let synced = match &queued {
            Ok(()) if self.defer_sync && (self.profiling.is_some() || !self.batching) => {
                self.deferred.get_or_insert(Deferred::Sync);
                Ok(())
            }
            Ok(()) if self.profiling.is_some() || !self.batching => self.sync(),
            Ok(()) => Ok(()),
            Err(_) => {
                let _ = self.sync();
                self.restart_barriers();
                let _ = self.reset_barrier_words();
                Ok(())
            }
        };
        queued.and(synced)
    }

    /// Run `kernel` on the first unit's resident roles. A failure resets the
    /// tile and restarts them before it is returned, so the session stays
    /// usable.
    pub fn run(&mut self, kernel: &Kernel<'_>, budget: u64) -> Result<runtime::Outcome, RunError> {
        self.sync_run()?;
        if self.units[0].resident.is_none() {
            self.prepare_unit(0)?;
        }
        let r = self.units[0].resident.as_mut().expect("prepared above");
        let mut out = r.run(&mut self.dev, &self.images, kernel, budget);
        if let Ok(o) = &out {
            self.profile.phases.extend_from_slice(&o.profile.phases);
            if let Err(e) = self.drain(0) {
                out = Err(e.into());
            }
        }
        if out.is_err() {
            self.units[0].resident = None;
            // The kernel's error is the one to report; a recovery that fails
            // too leaves `resident` empty, and the next run tries again.
            if let Err(e) = self.prepare_unit(0) {
                eprintln!("session: recovery after a failed kernel failed as well: {e}");
            }
        }
        out
    }

    /// `A[m,k] @ B[k,n]`, row-major, on the first unit's tile, chunked as
    /// [`matmul_on`] chunks it but on the resident roles: no reset or image load
    /// between chunks. Bit-identical to `matmul_on` (`step17_resident`).
    pub fn matmul(
        &mut self,
        a: &[f32],
        b: &[f32],
        mkn: [usize; 3],
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<Vec<f32>, RunError> {
        matmul::matmul_chunked(a, b, mkn, route, fidelity, |a, b, mkn| {
            matmul::matmul_with(a, b, mkn, route, fidelity, |k| self.run(k, budget))
        })
    }

    /// The units an op with `work` runs on, by [`Session::set_spread`]. In a capture whose
    /// one-row products prefetch their weights ([`Session::set_weight_prefetch`]), once one has,
    /// at most the units it ran on ([`Session::set_prefetch_keeps_units`]): the units past them are
    /// where the next one's weights stream while the ops between run, and an op on them takes
    /// them from it (a decode step's attention at long context did,
    /// `docs/guide/traced-execution.md`). Products take
    /// [`Session::spread_for_product`].
    pub(super) fn spread_for(&self, work: usize) -> usize {
        let units = self.spread_for_product(work);
        match &self.capture {
            Some(c)
                if self.weight_prefetch
                    && self.prefetch_keeps_units
                    && c.weight_anchor.is_some() =>
            {
                units.min(c.weight_units.max(1))
            }
            _ => units,
        }
    }

    /// [`Session::spread_for`] for a product, which chooses its own units.
    pub(super) fn spread_for_product(&self, work: usize) -> usize {
        let spread = match (&self.capture, self.capture_spread) {
            (Some(_), Some(spread)) => spread,
            _ => self.spread,
        };
        spread.units_for(work, self.units.len())
    }

    /// The device, with every unit's role cores held again.
    /// [`Session::sync`] for the paths that report a `RunError`.
    /// Wait for what is queued before a host-run kernel -- which no trace can
    /// capture, so one during a capture is refused.
    pub(super) fn sync_run(&mut self) -> Result<(), RunError> {
        self.refuse_while_capturing("host-run kernel")
            .map_err(|e| RunError::Queued(e.to_string()))?;
        self.sync().map_err(|e| RunError::Queued(e.to_string()))
    }

    /// What the in-flight cap has cost every unit's mover since it started
    /// (`DataMover::throttle`), summed: requests that waited for room, and
    /// the cycles they waited. A PCIe read pair per unit. Not reported
    /// otherwise: the tile cap (`dm::TILE_IN_FLIGHT_CAP`) is chosen for
    /// fairness between tiles, so any large move waits under it by design --
    /// a host DMA's 266 KB batches always do -- and a warning for it was noise.
    pub fn throttle(&mut self) -> Result<Throttle, TensorError> {
        let mut sum = Throttle::default();
        for u in 0..self.units.len() {
            let Session { dev, units, .. } = self;
            let unit = &units[u];
            if let (Some(r), Some(m)) = (unit.resident.as_ref(), unit.mover.as_ref()) {
                sum = sum + m.throttle(dev, r.window())?;
            }
        }
        Ok(sum)
    }
}
