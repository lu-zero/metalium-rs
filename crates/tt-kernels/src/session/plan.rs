//! Captures that keep tensors in L1 by a residency plan (`docs/guide/l1-residency.md`): the plan's life, and the
//! region it is applied to.

use std::sync::atomic::Ordering;

use tt_device::Transport;

use super::probes::PROBE_SHARE_OUTPUTS;
use super::submit::shape_of;
use super::tuning::region_top_of;
use super::{Session, OUTLIVED_CAPTURES};
use crate::tensor::{self, Step, TensorError};
use crate::trace;

impl<T: Transport> Session<T> {
    /// Plan captures for L1 residency from now on, in a region of at most `bytes` a unit (0 turns
    /// it off; on at open with [`RESIDENCY_REGION`] unless `TT_RESIDENCY=0`;
    /// `docs/guide/l1-residency.md`). A plan pass
    /// ([`Session::begin_trace_plan_pass`]) then ends by planning which of its tensors could live
    /// in a region at the top of each unit's arena (`crate::residency`), for
    /// [`Session::begin_trace_planned`] to apply to a capture of the same graph. The planned
    /// capture keeps what its plan uses, no more than leaves every op laid out as in the plan
    /// pass (`crate::residency::cap`), nor than `bytes`.
    ///
    /// [`RESIDENCY_REGION`]: super::RESIDENCY_REGION
    pub fn set_residency(&mut self, bytes: u64) {
        self.residency_region = bytes;
        self.plans.clear();
        self.planned_base = None;
        if bytes == 0 {
            self.last_plan = None;
        }
    }

    /// Make the next planned captures keep `bytes` a unit (at least what their plan uses) instead
    /// of what their plan uses: a gate's negative control, a region past
    /// `crate::residency::cap` laying the planned capture's ops out unlike its plan pass's. `None`
    /// restores the plan's own. Dev-facing.
    #[doc(hidden)]
    pub fn probe_planned_region(&mut self, bytes: Option<u64>) {
        self.probe_planned_region = bytes;
        self.plans.clear();
        self.planned_base = None;
    }

    /// Begin a capture that applies the plan the last capture made (`Session::set_residency`):
    /// the same ops, run again, each list rewritten so the plan's resident tensors move between
    /// units' L1 and never through GDDR (`crate::residency::Applied`). `false`, beginning nothing,
    /// if there is no plan, or nothing in it is resident. Its [`Session::end_trace`] refuses a
    /// capture whose ops are not its plan's ([`TraceError::Planned`]).
    ///
    /// [`TraceError::Planned`]: crate::trace::TraceError::Planned
    pub fn begin_trace_planned(&mut self) -> Result<bool, TensorError> {
        let Some(applied) = self.last_plan.take() else {
            return Ok(false);
        };
        self.begin_applied(applied, None)
    }

    /// [`Session::begin_trace_planned`], and if the capture is its plan's, the plan kept under
    /// `key` for [`Session::begin_trace_cached`]. `key` names the graph: the caller's, with
    /// whatever shapes it depends on (`docs/guide/l1-residency.md`).
    pub fn begin_trace_planned_as(&mut self, key: u64) -> Result<bool, TensorError> {
        let Some(applied) = self.last_plan.take() else {
            if let Some((store, name)) = self.stored_plan(key) {
                store.write_none(&name);
            }
            return Ok(false);
        };
        self.begin_applied(applied, Some(key))
    }

    /// Begin a capture that applies the plan kept under `key` ([`Session::begin_trace_planned_as`]),
    /// with no plan pass: one capture, not two. `false`, beginning nothing, if none is kept, as
    /// none is after the residency settings change. Its [`Session::end_trace`] refuses a capture
    /// whose ops are not the plan's ([`TraceError::Planned`]) and forgets the plan; the caller
    /// then captures a plan pass and a planned capture as without one.
    ///
    /// [`TraceError::Planned`]: crate::trace::TraceError::Planned
    pub fn begin_trace_cached(&mut self, key: u64) -> Result<bool, TensorError> {
        if self.residency_region == 0 {
            return Ok(false);
        }
        if !self.has_plan(key) {
            return Ok(false);
        }
        let applied = self.plans[&key].clone();
        self.begin_applied(applied, Some(key))
    }

    /// Keep the plan captured under `key` ([`Session::begin_trace_planned_as`]) for later processes
    /// too, as `name`, and look for one there where this process has none
    /// ([`Session::begin_trace_cached`]; `crate::plan_store`). `name` is the graph's: the same in
    /// every process, and another for another graph, whose capture would only refuse this one's
    /// plan. Nothing is read or kept without a store ([`Session::set_plan_store`]).
    pub fn keep_plan_as(&mut self, key: u64, name: &str) {
        self.plan_names.insert(key, name.into());
    }

    /// Keep named plans in `store`, or nowhere. On silicon a session opens with the cache root's
    /// (`crate::cache`), named by its build, knobs and firmware; on the simulator with none.
    pub fn set_plan_store(&mut self, store: Option<crate::plan_store::PlanStore>) {
        self.plan_store = store;
    }

    /// The store and the file's name of the plan captured under `key`, if it is kept
    /// ([`Session::keep_plan_as`]): the caller's name, and the settings that plan one graph
    /// differently, each a setter's, not a knob in the store's fingerprint.
    pub(super) fn stored_plan(&self, key: u64) -> Option<(crate::plan_store::PlanStore, String)> {
        let store = self.plan_store.clone()?;
        let name = self.plan_names.get(&key)?;
        if self.probe_planned_region.is_some() {
            return None;
        }
        let settings = format!(
            "{} {} {:?} {} {} {:?} {:?}",
            self.residency_region,
            self.residency_fixed,
            self.residency_rows,
            self.residency_drop,
            self.trace_arena,
            self.l1_region_base(),
            self.units
                .iter()
                .map(|u| (u.tile.x(), u.tile.y()))
                .collect::<Vec<_>>(),
        );
        let name = crate::cache::Fingerprint::new("plan", crate::plan_store::PLANS_VERSION)
            .with_str(name)
            .with_str(&settings);
        Some((store, name.hex()))
    }

    /// Why the planned capture open stopped applying its plan, if it did: it queues no op more,
    /// and its [`Session::end_trace`] refuses it ([`TraceError::Planned`]).
    ///
    /// [`TraceError::Planned`]: crate::trace::TraceError::Planned
    pub fn plan_stopped(&self) -> Option<&str> {
        self.capture
            .as_ref()
            .filter(|c| c.planned)
            .and_then(|c| c.plan_mismatch.as_deref())
    }

    /// In a planned capture, whether an op of `jobs` on the first units that moves no tensor (a
    /// mesh exchange's signals) is its plan's next op. Where it is not, the plan stops here, as it
    /// would were the op queued ([`Session::plan_stopped`]): for a caller that must know before it
    /// does what cannot be taken back (the mesh, before loading its senders). `true` outside one.
    pub(crate) fn plan_takes_signal(&mut self, jobs: &[tensor::Job]) -> bool {
        let Some(c) = self.capture.as_mut().filter(|c| c.planned) else {
            return true;
        };
        let Some(applied) = c.applied.as_ref() else {
            return c.plan_mismatch.is_none();
        };
        let k = c.ops.len();
        let takes = applied.shapes.get(k) == Some(&shape_of(jobs))
            && applied
                .graph
                .ops
                .get(k)
                .is_some_and(|o| o.tensors.is_empty());
        if !takes {
            c.plan_mismatch = Some(format!("op {k} is laid out unlike the plan pass's"));
            c.applied = None;
        }
        takes
    }

    /// Whether [`Session::begin_trace_cached`] would apply a plan kept under `key`, by this process
    /// or, where it is named ([`Session::keep_plan_as`]), by an earlier one, read here. An earlier
    /// one's whose captures dealt their small ops spread turns that on, as the refusal that made
    /// them so did there ([`Session::set_spread_capture`]).
    pub fn has_plan(&mut self, key: u64) -> bool {
        if self.residency_region == 0 {
            return false;
        }
        if self.plans.contains_key(&key) {
            return true;
        }
        let kept = self
            .stored_plan(key)
            .and_then(|(store, name)| store.read(&name));
        let Some(kept) = kept else {
            return false;
        };
        if kept.spread && !self.spread_capture {
            self.spread_capture = true;
            self.spread_by_plan = true;
        }
        self.plans.insert(key, kept.applied);
        true
    }

    /// Whether `key` has no plan and that is no loss: its plan pass found none, or its plans are
    /// kept in this process alone, whose own plan pass would have left one.
    pub(crate) fn plans_nothing(&self, key: u64) -> bool {
        self.stored_plan(key)
            .is_none_or(|(store, name)| store.is_none(&name))
    }

    /// Give up the plan [`Session::has_plan`] found for `key`, in this process.
    pub(crate) fn drop_plan(&mut self, key: u64) {
        self.plans.remove(&key);
        if std::mem::take(&mut self.spread_by_plan) {
            self.spread_capture = false;
        }
    }

    /// Begin a capture applying `applied`, cached under `key` if it holds.
    fn begin_applied(
        &mut self,
        applied: std::sync::Arc<crate::residency::Applied>,
        key: Option<u64>,
    ) -> Result<bool, TensorError> {
        // The region its plan sized (`plan_of`), whatever this session would keep now: an op the
        // region changed is laid out unlike the plan pass's, and refused by its shape.
        let base = applied.region_base;
        self.lend = None;
        if self.scratch_sharing && self.outlived.1 < OUTLIVED_CAPTURES {
            let tensors = applied.graph.tensors.iter().enumerate();
            let told = PROBE_SHARE_OUTPUTS.load(Ordering::Relaxed) == 0;
            // What the other card reads or writes as well: it may still when the capture ends.
            let outlive = tensors.filter(|(_, t)| told && (!t.internal || t.agent));
            let outlive = outlive.map(|(i, _)| i);
            self.lend = Some(outlive.chain(self.outlived.0.iter().copied()).collect());
        }
        self.begin_capture(Some(base), false)?;
        let writes = crate::dm::L1Writes {
            tiles: self
                .units
                .iter()
                .map(|u| (u.tile.x(), u.tile.y()))
                .collect(),
            window: base..region_top_of(base),
            reads: self.l1_writes.reads.clone(),
        };
        self.set_l1_writes(writes)?;
        crate::graph::enter_planned(applied.decisions.clone());
        let c = self.capture.as_mut().expect("begun above");
        c.applied = Some(applied);
        c.planned = true;
        c.plan_key = key;
        Ok(true)
    }

    /// The L2 graph of the last plan pass ([`crate::graph`], G0), if one ran.
    pub fn last_graph(&self) -> Option<std::sync::Arc<crate::graph::Graph>> {
        self.last_graph.clone()
    }

    /// The residency plan of capture `c`, ending, with `allocs` its tensors: every whole-move use
    /// given an L1 path, in the region the capture kept. `None` if nothing would be resident.
    pub(super) fn plan_of(
        &self,
        c: &trace::Capture,
        allocs: &[tensor::Slots],
    ) -> Option<std::sync::Arc<crate::residency::Applied>> {
        use crate::residency::{Applied, Graph, Plan};
        let end = tt_isa::l1::DATA.end;
        // An op that did not plan its layout while captured cannot be shown to stay below a
        // region (`TraceError::IntoRegion`).
        if c.ops.iter().any(|o| o.l1_top == 0) {
            return None;
        }
        let g = crate::startup::timed(crate::startup::Stage::ResidencyGraph, || {
            Graph::from_capture(c, allocs)
        });
        // The region takes at most what leaves every op laid out as here (`cap`), nor more than
        // `residency_region` (`docs/guide/l1-residency.md`). A pass that kept one (an
        // earlier plan's, a fixed one, `TT_L1_REGION`) plans in what it kept, every op already
        // below it. Where the room at `DATA`'s top is less than `residency_region`, the region goes
        // above `DATA` instead (the trace arena, `Session::set_trace_arena`), where it narrows
        // nothing: a model whose products' blocks reach `DATA`'s top keeps one there. A model with
        // the room keeps its region at `DATA`'s top, its layouts and programs as before (above
        // `DATA` the 1.7B measured the same, within its prefill's spread from process to process;
        // `docs/guide/l1-residency.md`).
        let (end, budget) = match c.region_base {
            Some(kept) => (region_top_of(kept), region_top_of(kept) - kept),
            None => {
                let in_data = crate::residency::cap(&g, end).min(self.residency_region);
                let above = self
                    .residency_region
                    .min(tt_isa::l1::TRACE_ARENA.end - tt_isa::l1::DATA.end);
                if self.trace_arena && in_data < self.residency_region && above > in_data {
                    (tt_isa::l1::TRACE_ARENA.end, above)
                } else {
                    (end, in_data)
                }
            }
        };
        let kept = c.region_base.unwrap_or(end);
        // A row its readers take whole on many units goes as `residency_rows` says: held by a few
        // of them by default, since every producer multicasting it to all of them serializes
        // (`docs/guide/l1-residency.md`).
        let mut plan = crate::startup::timed(crate::startup::Stage::Rows, || {
            Plan::make_rows(&g, budget, self.residency_rows, |_, u| u.plain)
        });
        if !self.residency_drop {
            plan.dropped.clear();
        }
        if crate::residency::probing() {
            crate::residency::keep(g.clone(), plan.clone());
        }
        plan.check(&g).ok()?;
        // The planned capture keeps the whole budget, not only what the plan uses: every op is
        // laid out as here either way, and a model's traces then share one arena end, so their
        // programs, which name addresses planned in it, are one set in the program cache. Kept to
        // what each plan used, each trace's were its own, and a model on 12 tiles filled the
        // cache (`docs/guide/l1-residency.md`).
        let region = self
            .probe_planned_region
            .map_or(budget, |r| r.max(plan.region))
            .next_multiple_of(crate::residency::ALIGN);
        // Above `DATA`, the region never reaches into it.
        let floor = if end > tt_isa::l1::DATA.end {
            tt_isa::l1::DATA.end
        } else {
            tt_isa::l1::DATA.base
        };
        let base = kept.min(end - region.min(end - floor));
        let shapes = c.ops.iter().map(|o| o.shape).collect();
        let coords = self
            .units
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        Applied::new(g, plan, shapes, base, coords).map(std::sync::Arc::new)
    }

    /// Change the plan the next [`Session::begin_trace_planned`] applies, unchecked: a gate's
    /// negative control (a slot reused while what it held is still to be read). `false` without
    /// one. Dev-facing.
    #[doc(hidden)]
    pub fn probe_mutate_plan(
        &mut self,
        f: impl FnOnce(&crate::residency::Graph, &mut crate::residency::Plan),
    ) -> bool {
        // What a gate changes is not what this graph plans: never a later process's.
        self.plan_store = None;
        let Some(applied) = self.last_plan.as_mut() else {
            return false;
        };
        let a = std::sync::Arc::make_mut(applied);
        f(&a.graph, &mut a.plan);
        a.forget_touches();
        true
    }

    /// Whether the last plan pass made a plan for [`Session::begin_trace_planned`] to apply.
    pub fn has_pending_plan(&self) -> bool {
        self.last_plan.is_some()
    }

    /// The plan the next [`Session::begin_trace_planned`] applies, if any: its graph, its plan and
    /// where its region begins. Dev-facing.
    #[doc(hidden)]
    pub fn probe_last_plan(&self) -> Option<std::sync::Arc<crate::residency::Applied>> {
        self.last_plan.clone()
    }

    /// Let every unit's movers' lists name `arena` in L1 (`DataMover::set_arena`), and each
    /// started later.
    pub(super) fn set_mover_arena(&mut self, arena: tt_isa::l1::Region) -> Result<(), TensorError> {
        for unit in self.units.iter_mut() {
            for m in [unit.mover.as_mut(), unit.nc.as_mut()]
                .into_iter()
                .flatten()
            {
                m.set_arena(arena)?;
            }
        }
        self.mover_arena = arena;
        Ok(())
    }

    /// Let every unit's movers write `writes` ([`crate::dm::L1Writes`]), and each started later.
    pub(super) fn set_l1_writes(&mut self, writes: crate::dm::L1Writes) -> Result<(), TensorError> {
        for unit in self.units.iter_mut() {
            for m in [unit.mover.as_mut(), unit.nc.as_mut()]
                .into_iter()
                .flatten()
            {
                m.set_l1_writes(writes.clone())?;
            }
        }
        self.l1_writes = writes;
        Ok(())
    }

    /// `f`, which queues one op whose units write each other's L1 where the op's arena placed what
    /// they write: the movers admit that while it is queued, and after it what they did before (a
    /// planned capture's region, or nothing).
    pub(super) fn writing_arena<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R, TensorError>,
    ) -> Result<R, TensorError> {
        let listed = tt_isa::l1::LISTED;
        let before = self.l1_writes.clone();
        self.set_l1_writes(crate::dm::L1Writes {
            window: listed.base..listed.end,
            ..before.clone()
        })?;
        let made = f(self);
        self.set_l1_writes(before)?;
        made
    }

    /// In a planned capture, rewrite the op being queued as its plan says (`Applied::rewrite`),
    /// each unit's lists. A list that is not its plan's stops the plan for the rest of the
    /// capture, which [`Session::end_trace`] then refuses: nothing it ran is kept.
    pub(super) fn apply_plan(&mut self, queues: &mut [Vec<Step>]) {
        let Some(c) = self.capture.as_mut() else {
            return;
        };
        let Some(applied) = c.applied.clone() else {
            return;
        };
        let k = c.ops.len();
        // The capture's tensors so far: the index grows with the log, not rebuilt an op.
        let mut index = std::mem::take(&mut c.index);
        if let Some(d) = self.dram.as_ref() {
            index.extend(d.alloc.logged());
        }
        let mut rewritten = Vec::with_capacity(queues.len());
        let result = (|| -> Result<(), String> {
            if applied.shapes.get(k) != Some(&self.pending_shape) {
                return Err(format!("op {k} is laid out unlike the plan pass's"));
            }
            // Before it is queued: run, it would write over what the plan keeps there, and a later
            // op would read that (a row select's indices, on the card: `DOMAIN`, 1798119300).
            // `end_trace` refuses a trace with such an op too (`TraceError::IntoRegion`).
            let (top, base) = (crate::l1::planned().top, applied.region_base);
            if top > base {
                return Err(format!(
                    "op {k} plans L1 up to {top:#x}, into the persistent region at {base:#x}"
                ));
            }
            let allocs = self.dram.as_ref().map_or(&[][..], |d| d.alloc.logged());
            applied.check_op(&index, allocs, k, queues)?;
            for (u, steps) in queues.iter().enumerate() {
                if !applied.touches(k, u) {
                    rewritten.push(None);
                    continue;
                }
                let mut out = Vec::with_capacity(steps.len());
                for step in steps {
                    out.push(match step {
                        Step::List { what, entries } => {
                            let mut rewritten = applied.rewrite(&index, k, u, entries)?;
                            // A list whose every move was a dropped write keeps its place: a
                            // `WAIT`, which waits for nothing still in flight.
                            if rewritten.is_empty() && !entries.is_empty() {
                                rewritten.push([tt_isa::dm::op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
                            }
                            Step::List {
                                what,
                                entries: rewritten,
                            }
                        }
                        Step::Transfer {
                            what,
                            depth,
                            batches,
                        } => {
                            let mut b = Vec::with_capacity(batches.len());
                            for batch in batches {
                                let read = applied.rewrite(&index, k, u, &batch.read)?;
                                let write = applied.rewrite(&index, k, u, &batch.write)?;
                                if read.len().max(write.len()) > tensor::TRANSFER_SIDE_MAX {
                                    return Err(format!(
                                        "op {k}'s transfer side grows past a batch's room"
                                    ));
                                }
                                b.push(tensor::TransferBatch { read, write });
                            }
                            Step::Transfer {
                                what,
                                depth: *depth,
                                batches: b,
                            }
                        }
                        other => other.clone(),
                    });
                }
                rewritten.push(Some(out));
            }
            Ok(())
        })();
        let c = self.capture.as_mut().expect("checked above");
        c.index = index;
        match result {
            Ok(()) => {
                for (q, r) in queues.iter_mut().zip(rewritten) {
                    if let Some(r) = r {
                        *q = r;
                    }
                }
            }
            Err(why) => {
                c.plan_mismatch = Some(why);
                c.applied = None;
            }
        }
    }

    /// Where a capture's persistent region begins ([`Session::set_l1_region`], or a fixed
    /// residency region: `TT_RESIDENCY_REGION`), if it keeps one.
    pub(super) fn l1_region_base(&self) -> Option<u64> {
        let data = tt_isa::l1::DATA;
        let fixed = if self.residency_fixed {
            self.residency_region
        } else {
            0
        };
        let bytes = self.l1_region.max(fixed);
        let bytes = bytes.div_ceil(tt_isa::dram::ALIGN) * tt_isa::dram::ALIGN;
        (bytes > 0).then(|| data.end.saturating_sub(bytes).max(data.base))
    }
}
