//! Barriers between ops: the sync that ends a batch, the arrivals each barrier counts, and the leader's release.

use tt_device::{Device, Transport};
use tt_isa::noc::grid::Tensix;
use tt_isa::noc::{Noc0, NocCoord};

use super::{QueuedList, Session};
use crate::tensor::TensorError;
use crate::trace::{self, TraceError};

/// Put `entry`, a B entry, ahead of everything else `seg` runs: first in a packet's
/// reader section (NC's writes wait on credits only the reader and the roles release, so
/// they follow it too), or first in a plain list. `false`, and `seg` unchanged, if the
/// list is already as long as a list may be.
/// Unit 0's barrier counter and every unit's release word zeroed, through window `w`, and unit
/// 0's release rectangles written (`dm::BARRIER_RECTS`; none where `rects` is `None`).
pub(super) fn write_barrier_words<T: Transport>(
    dev: &mut Device<T>,
    w: &tt_device::Window,
    tiles: &[NocCoord<Noc0>],
    rects: Option<&[(u32, u32)]>,
) -> Result<(), TensorError> {
    let Some(&leader) = tiles.first() else {
        return Ok(());
    };
    dev.write32(w, leader, tt_isa::dm::BARRIER_COUNTER, 0)?;
    let rects = rects.unwrap_or(&[]);
    dev.write32(w, leader, tt_isa::dm::BARRIER_RECTS, rects.len() as u32)?;
    for (i, &(hi, acks)) in rects.iter().enumerate() {
        let at = tt_isa::dm::BARRIER_RECTS + 4 + 8 * i as u64;
        dev.write32(w, leader, at, hi)?;
        dev.write32(w, leader, at + 4, acks)?;
    }
    for &tile in tiles {
        dev.write32(w, tile, tt_isa::dm::BARRIER_RELEASE, 0)?;
    }
    Ok(())
}

/// The rectangles a barrier release reaches (`dm::BARRIER_RECTS`): every tile of `tiles` but the
/// first (the leader's), each once, and no other tile -- a row's contiguous runs, merged down
/// rows where they match -- as `(NOC_RET_ADDR_HI on NoC #0, tile count)`, each checked against
/// the grid ([`multicast::Rect::new`]). `None` past `dm::BARRIER_RECTS_MAX`.
pub(super) fn release_rects(grid: &Tensix, tiles: &[(u8, u8)]) -> Option<Vec<(u32, u32)>> {
    use tt_isa::noc::multicast::Rect;
    let mut rest: Vec<(u8, u8)> = tiles.iter().skip(1).copied().collect();
    rest.sort_unstable_by_key(|&(x, y)| (y, x));
    rest.dedup();
    // Each row's runs of adjacent columns, `(y, x0, x1)`.
    let mut runs: Vec<(u8, u8, u8)> = Vec::new();
    for &(x, y) in &rest {
        match runs.last_mut() {
            Some(r) if r.0 == y && r.2 + 1 == x => r.2 = x,
            _ => runs.push((y, x, x)),
        }
    }
    // Merged down the rows: `(x0, x1, y0, y1)`.
    let mut rects: Vec<(u8, u8, u8, u8)> = Vec::new();
    for (y, x0, x1) in runs {
        match rects
            .iter_mut()
            .find(|r| (r.0, r.1) == (x0, x1) && r.3 + 1 == y)
        {
            Some(r) => r.3 = y,
            None => rects.push((x0, x1, y, y)),
        }
    }
    if rects.len() > tt_isa::dm::BARRIER_RECTS_MAX as usize {
        return None;
    }
    rects
        .into_iter()
        .map(|(x0, x1, y0, y1)| {
            Rect::new(grid, x0, y0, x1, y1)
                .ok()
                .map(|r| (r.hi(tt_isa::noc::niu::Niu::Noc0), r.tile_count()))
        })
        .collect()
}

/// A captured stream's top-level `BARRIER` entries: `[arrivals, wait-only, the barriers both
/// stand for]` (`dm::op::BARRIER` words 4 and 5).
pub(super) fn barrier_entries(stream: &[[u32; 8]]) -> [u32; 3] {
    let mut out = [0u32; 3];
    let mut i = 0;
    while i < stream.len() {
        let e = stream[i];
        if e[0] == tt_isa::dm::op::BARRIER {
            let wait = e[4] == 1;
            out[wait as usize] += 1;
            out[2] += if wait {
                e[tt_isa::dm::BARRIER_STANDS_FOR]
            } else {
                1
            };
        }
        i += tt_isa::dm::record::len(e[0]).max(1);
    }
    out
}

/// Unit `u`'s `BARRIER` entries in its stream `uc`, in order: an arrival at the op whose entries
/// hold it, or a wait standing for the barriers the unit sat out (`dm::BARRIER_STANDS_FOR`).
pub(super) fn unit_barriers(
    uc: &trace::UnitCapture,
    u: usize,
    ops: &[trace::OpRecord],
) -> Vec<crate::profile_mode::UnitBarrier> {
    let mut owners: Vec<(core::ops::Range<usize>, u32)> = ops
        .iter()
        .enumerate()
        .map(|(k, o)| (o.entries[u].clone(), k as u32))
        .filter(|(r, _)| r.start < r.end)
        .collect();
    owners.sort_by_key(|(r, _)| r.start);
    let mut out = Vec::new();
    let mut i = 0;
    while i < uc.stream.len() {
        let e = uc.stream[i];
        if e[0] == tt_isa::dm::op::BARRIER {
            out.push(if e[4] == 1 {
                crate::profile_mode::UnitBarrier {
                    arrival_of: None,
                    counts: e[tt_isa::dm::BARRIER_STANDS_FOR],
                }
            } else {
                let at = owners.partition_point(|(r, _)| r.start <= i);
                crate::profile_mode::UnitBarrier {
                    arrival_of: at
                        .checked_sub(1)
                        .map(|j| &owners[j])
                        .filter(|(r, _)| r.contains(&i))
                        .map(|(_, k)| *k),
                    counts: 1,
                }
            });
        }
        i += (tt_isa::dm::record::len(e[0]) as usize).max(1);
    }
    out
}

impl<T: Transport> Session<T> {
    /// Queue ops on the movers and wait only at a sync point (the default),
    /// or run each op to completion. Syncs first.
    pub fn set_batching(&mut self, on: bool) -> Result<(), TensorError> {
        if self.capture.is_some() && !on {
            return Err(TraceError::Capturing.into());
        }
        self.sync()?;
        self.batching = on;
        Ok(())
    }

    /// Wait for everything queued on every unit, close its kernels, give back
    /// what was freed meanwhile, and report the first failure -- naming the op
    /// whose list failed -- after recovering every unit (a unit waiting at a
    /// barrier for the one that failed is stopped too).
    pub fn sync(&mut self) -> Result<(), TensorError> {
        self.refuse_if_broken()?;
        let mut first: Option<TensorError> = None;
        for u in 0..self.units.len() {
            if let Err(e) = self.drain_unit(u) {
                // The others wait behind it, or are reset below all the same: waiting out each
                // one's deadline in turn reported a withheld mesh gather after 84 s on 120 units
                // (run `1795983709`).
                if self.units[u].recovered {
                    let t = self.units[u].tile;
                    self.broken = Some(format!(
                        "tile ({}, {}) did not recover from an earlier failed op: its first work \
                         since failed too ({e}). The session refuses further work; reset the card \
                         (`cargo xtask card-reset`) and open a new one",
                        t.x(),
                        t.y()
                    ));
                }
                first.get_or_insert(e);
                break;
            }
        }
        if let Some(e) = first {
            if std::env::var("TT_STALL_DUMP").is_ok_and(|v| v == "1") {
                self.dump_units();
            }
            for u in 0..self.units.len() {
                let had_kernels = self.units[u].queued.iter().any(|q| q.roles);
                // A unit with work queued was stopped mid-op: it must show it recovered.
                if !self.units[u].queued.is_empty() {
                    self.units[u].recovered = true;
                }
                self.units[u].queued.clear();
                self.recover(&[(u, had_kernels)]);
            }
            self.lost = Some((self.epoch, e.to_string()));
            self.restart_barriers();
            let _ = self.reset_barrier_words();
            self.apply_pending_frees();
            self.staging_at = 0;
            self.staging_busy = false;
            if let Some(why) = &self.broken {
                return Err(TensorError::Shape(why.clone()));
            }
            return Err(e);
        }
        self.apply_pending_frees();
        // Nothing queued reads host memory any more.
        self.staging_at = 0;
        self.staging_busy = false;
        // Every list has run, so every barrier's units have arrived: no tile
        // has anything to catch up on.
        let target = self.barriers;
        for unit in &mut self.units {
            unit.barrier_seen = target;
        }
        Ok(())
    }

    /// A wait-only `BARRIER` for `target` (`dm::op::BARRIER` word 4 = 1).
    pub(super) fn barrier_wait(&self, target: u32) -> [u32; 8] {
        let c = self.units[0].tile;
        [
            tt_isa::dm::op::BARRIER,
            target,
            c.x() as u32,
            c.y() as u32,
            1,
            0,
            self.releasing() as u32,
            0,
        ]
    }

    /// Each unit's `dm::BARRIER_RELEASE` (the last target unit 0 released to it) and the
    /// arrivals counted so far, after a sync: for gates ([`Session::set_barrier_release`]).
    #[doc(hidden)]
    pub fn barrier_release_words(&mut self) -> Result<(Vec<u32>, u32), TensorError> {
        self.sync()?;
        let Session { dev, units, .. } = self;
        let Some(w) = units
            .first()
            .and_then(|u| u.resident.as_ref())
            .map(|r| r.window())
        else {
            return Ok((Vec::new(), self.barriers));
        };
        let words = units
            .iter()
            .map(|u| dev.read32(w, u.tile, tt_isa::dm::BARRIER_RELEASE))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((words, self.barriers))
    }

    /// A gate's negative control: unit 0 releases nothing from here on (no rectangles) and
    /// every other unit's release word is far past any target, so released barriers no longer
    /// order anything. After a sync; the session is not fit for anything else after.
    #[doc(hidden)]
    pub fn break_barrier_release(&mut self) -> Result<(), TensorError> {
        self.sync()?;
        let Session { dev, units, .. } = self;
        let Some(w) = units
            .first()
            .and_then(|u| u.resident.as_ref())
            .map(|r| r.window())
        else {
            return Ok(());
        };
        dev.write32(w, units[0].tile, tt_isa::dm::BARRIER_RECTS, 0)?;
        for u in &units[1..] {
            dev.write32(w, u.tile, tt_isa::dm::BARRIER_RELEASE, 0x4000_0000)?;
        }
        Ok(())
    }

    /// Whether barriers wait for unit 0's release ([`Session::set_barrier_release`]).
    pub(super) fn releasing(&self) -> bool {
        self.barrier_release && self.release_rects.is_some()
    }

    /// Drop the barriers a capture's data does not need from its streams as it ends (on by
    /// default; `TT_BARRIER_PRUNE=0` turns it off; `docs/guide/traced-execution.md`): a
    /// barrier after which no unit of the next op depends on another unit's op since the last
    /// barrier kept ([`crate::barriers`]). The ops between two kept barriers become one op of the
    /// trace, labelled with all their labels, and every unit that ran any of them arrives once, at
    /// the run's end. The capture's own run keeps every barrier.
    pub fn set_barrier_prune(&mut self, on: bool) {
        self.barrier_prune = on;
    }

    /// What the last capture's barrier pruning did: `None` where it pruned nothing (off, nothing
    /// unneeded, one unit), `Err` where a check refused it (the trace then keeps every barrier).
    #[doc(hidden)]
    pub fn last_barrier_prune(&self) -> Option<Result<crate::barriers::Pruned, String>> {
        self.last_prune.clone()
    }

    /// Wait at a barrier for unit 0's release rather than by polling its counter (on by
    /// default; `dm::op::BARRIER` word 6): unit 0 waits on the counter in its own L1, then
    /// multicasts each target it arrives at to every other unit's `dm::BARRIER_RELEASE`, and each
    /// waits on its own, with no NoC traffic while it waits. Unit 0 then arrives at every barrier.
    /// Off, every unit polls unit 0's counter over the NoC, as tt-metal never does (it was 2.4 us
    /// a barrier idle, 6-10 under the weight stream). Syncs first; traces captured before are
    /// stale, as after a mover restart. Turned on, every unit's release word starts at the count
    /// every unit has passed.
    pub fn set_barrier_release(&mut self, on: bool) -> Result<(), TensorError> {
        if on == self.barrier_release {
            return Ok(());
        }
        if self.capture.is_some() {
            return Err(TraceError::Capturing.into());
        }
        self.sync()?;
        self.barrier_release = on;
        self.epoch += 1;
        if self.releasing() {
            let count = self.barriers;
            let Session { dev, units, .. } = self;
            if let Some(w) = units
                .first()
                .and_then(|u| u.resident.as_ref())
                .map(|r| r.window())
            {
                for unit in units.iter() {
                    dev.write32(w, unit.tile, tt_isa::dm::BARRIER_RELEASE, count)?;
                }
            }
        }
        Ok(())
    }

    /// Split each barrier on every unit's B mover (`tt_isa::dm::SPLIT_BARRIERS`; on by default,
    /// `docs/learnings/streaming-dataflow-architecture.md`; off only for gates): B arrives at
    /// once and waits only before the first later entry that is not its own control
    /// (`tt_isa::dm::split_early`), so the next op's start runs under the release, and unit 0 checks
    /// its counter between those entries. The same lists and traces, run bit for bit as without it
    /// (`step315_split_barrier`). Syncs first; traces captured before stay valid.
    #[doc(hidden)]
    pub fn set_split_barriers(&mut self, on: bool) -> Result<(), TensorError> {
        if self.capture.is_some() {
            return Err(TraceError::Capturing.into());
        }
        self.sync()?;
        self.split_barriers = on;
        let Session { dev, units, .. } = self;
        for unit in units.iter() {
            if let (Some(b), Some(r)) = (unit.mover.as_ref(), unit.resident.as_ref()) {
                b.set_split_barriers(dev, r.window(), on)?;
            }
        }
        Ok(())
    }

    /// Every running unit's count of entries its B mover ran under a split barrier
    /// (`tt_isa::dm::SPLIT_EARLY`, wrapping, since the mover started), `None` for a unit not
    /// running; syncs first. For gates.
    #[doc(hidden)]
    pub fn split_early_counts(&mut self) -> Result<Vec<Option<u32>>, TensorError> {
        self.sync()?;
        let Session { dev, units, .. } = self;
        units
            .iter()
            .map(|unit| match (unit.mover.as_ref(), unit.resident.as_ref()) {
                (Some(b), Some(r)) => Ok(Some(b.split_early(dev, r.window())?)),
                _ => Ok(None),
            })
            .collect()
    }

    /// The barrier counter and the session's count start again at zero, and no
    /// tile has a target to wait for: on a recovery, with nothing queued.
    /// Unit 0's barrier counter and every unit's release word to zero, and unit 0's release
    /// rectangles written (`dm::BARRIER_RECTS`): with nothing queued anywhere.
    pub(super) fn reset_barrier_words(&mut self) -> Result<(), TensorError> {
        let Session {
            dev,
            units,
            release_rects,
            ..
        } = self;
        let tiles: Vec<_> = units.iter().map(|u| u.tile).collect();
        let Some(w) = units
            .first()
            .and_then(|u| u.resident.as_ref())
            .map(|r| r.window())
        else {
            return Ok(());
        };
        write_barrier_words(dev, w, &tiles, release_rects.as_deref())
    }

    pub(super) fn restart_barriers(&mut self) {
        self.barriers = 0;
        for unit in &mut self.units {
            unit.barrier_seen = 0;
        }
    }

    /// Order unit `u` after every barrier it sat out, before its next list: one
    /// wait-only `BARRIER` for the latest target (`dm::op::BARRIER`), which the
    /// units that ran those ops reach only once their writes have landed. A unit
    /// that has passed the latest barrier, or a session of one unit, needs none.
    ///
    /// This is what lets an op's barrier involve only the units it ran on: a tile
    /// an op does not use enqueues nothing for it, where it used to enqueue a
    /// barrier list of its own (one PCIe enqueue a tile an op: a 2-tile op on 120
    /// tiles was 118 of them, and the all-tiles transformer 355,000 a step).
    pub(super) fn catch_up(&mut self, u: usize) -> Result<(), TensorError> {
        let target = self.barriers;
        self.catch_up_to(u, target)
    }

    /// [`Session::catch_up`] to `target`: the latest barrier before the op being
    /// queued, which its own barrier may already have moved past.
    pub(super) fn catch_up_to(&mut self, u: usize, target: u32) -> Result<(), TensorError> {
        if self.units.len() < 2 || self.units[u].barrier_seen == target {
            return Ok(());
        }
        // Inside a capture this is the capture's own run catching up: the trace's
        // stream holds its own wait (`enqueue_work_inner`).
        self.ensure_unit(u)?;
        let entry = self.barrier_wait(target);
        let Session { dev, units, .. } = self;
        let unit = &mut units[u];
        let (r, m) = (
            unit.resident.as_ref().unwrap(),
            unit.mover.as_mut().unwrap(),
        );
        let number = m.enqueue(dev, r.window(), &[entry])?;
        unit.queued.push_back(QueuedList {
            roles: false,
            number,
            kernels: false,
            what: "barrier catch-up",
        });
        unit.lists += 1;
        unit.barrier_seen = target;
        Ok(())
    }
}

#[cfg(test)]
mod release_rect_tests {
    use super::release_rects;
    use tt_isa::noc::grid::Tensix;
    use tt_isa::noc::Noc0;

    /// The tiles of a NoC #0 `RET_ADDR_HI` broadcast word, `start <= end`.
    fn tiles_of(hi: u32) -> Vec<(u8, u8)> {
        let f = |s: u32| (hi >> s & 0x3f) as u8;
        let (ex, ey, sx, sy) = (f(0), f(6), f(12), f(18));
        (sy..=ey)
            .flat_map(|y| (sx..=ex).map(move |x| (x, y)))
            .collect()
    }

    /// A release reaches every unit but the leader exactly once and no other tile, within
    /// `BARRIER_RECTS_MAX`, for every unit count from 2 to the whole of a full and of a harvested
    /// grid, and with tiles missing (skipped as wedged). Too scattered a set gives `None`.
    #[test]
    fn a_release_reaches_every_unit_but_the_leader_once_and_nothing_else() {
        for grid in [Tensix::FULL, Tensix::from_enabled_column_count(12).unwrap()] {
            let all: Vec<(u8, u8)> = grid.tiles::<Noc0>().map(|t| (t.x(), t.y())).collect();
            let mut sets: Vec<Vec<(u8, u8)>> = (2..=all.len()).map(|n| all[..n].to_vec()).collect();
            // A few wedged tiles skipped from the whole grid.
            sets.push(
                all.iter()
                    .copied()
                    .enumerate()
                    .filter(|(i, _)| i % 37 != 5)
                    .map(|(_, t)| t)
                    .collect(),
            );
            for tiles in sets {
                let Some(rects) = release_rects(&grid, &tiles) else {
                    continue;
                };
                assert!(rects.len() <= tt_isa::dm::BARRIER_RECTS_MAX as usize);
                let mut got: Vec<(u8, u8)> = Vec::new();
                for &(hi, acks) in &rects {
                    let t = tiles_of(hi);
                    assert_eq!(t.len() as u32, acks, "{} tiles", tiles.len());
                    got.extend(t);
                }
                got.sort_unstable();
                let mut want = tiles[1..].to_vec();
                want.sort_unstable();
                assert_eq!(got, want, "{} tiles", tiles.len());
            }
        }
        let grid = Tensix::FULL;
        let all: Vec<(u8, u8)> = grid.tiles::<Noc0>().map(|t| (t.x(), t.y())).collect();
        let checker: Vec<(u8, u8)> = all
            .iter()
            .copied()
            .filter(|&(x, y)| (x + y) % 2 == 0)
            .collect();
        assert_eq!(
            release_rects(&grid, &checker),
            None,
            "a checkerboard needs many rectangles"
        );
    }
}
