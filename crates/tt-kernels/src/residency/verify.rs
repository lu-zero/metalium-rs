//! Whether a capture is the graph an applied plan was made for.

use std::collections::{BTreeMap, BTreeSet};

use tt_isa::dm::{op, record};

use crate::tensor::Slots;
use crate::trace::Capture;

use super::applied::Applied;
use super::from_capture::{freed_inside, op_alloc_prefixes, walk, worker_threads, UnitUses};
use super::index::{Index, TimedIndex};
use super::{access, Use};

/// A plan applied to a capture of the same graph (`docs/guide/l1-residency.md`):
/// what the planned capture's ops' lists become, op by op, so its resident tensors move between
/// units' L1 and never through GDDR.
///
/// The planned capture allocates the same tensors in the same order as the plan pass, so a
/// tensor is known by its place in the capture's allocations. Each resident tensor `t` holds, on
/// every unit that reads it, the tiles that unit reads (over all its readers), in tile order,
/// from `region_base + offset(t)`, a slot each. So:
/// - a whole move that **reads** a resident tensor on unit `u` (a plain `READ`, or one a
///   `READ_RUN` without flags expands to) becomes a read of `u`'s own region over the NoC
///   (`op::READ_L1` of its own tile);
/// - a whole move that **writes** one (a plain `WRITE`, or one a `WRITE_RUN` expands to) becomes,
///   for each address the tile has on the units that read it, an `op::WRITE_L1` to the writing
///   unit itself and one `op::WRITE_L1_MCAST` a rectangle of the others (a single tile, a
///   `WRITE_L1`).
///
/// A dropped tensor's writes ([`Plan::dropped`]) go nowhere: removed from the list.
///
/// A held tensor ([`Plan::held`], [`Rows::Held`]) is held by its holders alone, each holding the
/// tiles its readers read: a read becomes an `op::READ_L1` of the reader's holder's region, and a
/// write one `op::WRITE_L1` to each holder of the tile, no multicast. Reads of consecutive slots from
/// one tile into consecutive slots are one `READ_L1`, up to a request.
///
/// A record that touches a resident tensor is rewritten whole, so all its moves must; anything
/// else is a planned capture that is not its plan's, refused by name.
/// The prefix of `allocs` already verified by [`Applied::check_op`] for an ongoing capture, keyed
/// by its boundary serials and op index so reusing an `Applied` across captures re-checks from 0.
///
/// [`Plan::dropped`]: super::Plan::dropped
/// [`Plan::held`]: super::Plan::held
/// [`Rows::Held`]: super::Rows::Held
#[derive(Default, Debug)]
pub(super) struct CheckedAllocs {
    first_serial: u64,
    last_serial: u64,
    len: usize,
    last_k: usize,
}

impl Applied {
    /// Whether op `k`, about to be queued as `queues` (each unit's steps, before
    /// [`Applied::rewrite`]) with `allocs` the capture's tensors so far, is the plan pass's op `k`:
    /// the same tensors allocated so far, and every move of every list on the same tensor's same
    /// tiles, read or written alike, as [`Graph::from_capture`] attributes them. Checked before
    /// the op runs, so a capture of another graph is stopped before any of its ops reads what the
    /// plan put in L1 for this one (an op given other data can stop the queue: a division by
    /// zero, `dm::error::DOMAIN`).
    ///
    /// [`Graph::from_capture`]: super::Graph::from_capture
    pub(crate) fn check_op(
        &self,
        index: &Index,
        allocs: &[Slots],
        k: usize,
        queues: &[Vec<crate::tensor::Step>],
    ) -> Result<(), String> {
        use crate::tensor::Step;
        if allocs.len() > self.graph.tensors.len() {
            return Err(format!(
                "op {k}: {} tensors allocated against the plan's {}",
                allocs.len(),
                self.graph.tensors.len()
            ));
        }
        let start = if k == 0 || allocs.is_empty() {
            0
        } else {
            let guard = self
                .checked_allocs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if guard.len > 0
                && guard.len <= allocs.len()
                && k > guard.last_k
                && allocs[0].serial() == guard.first_serial
                && allocs[guard.len - 1].serial() == guard.last_serial
            {
                guard.len
            } else {
                0
            }
        };
        if let Some(t) = (start..allocs.len()).find(|&t| {
            let want = &self.graph.tensors[t];
            allocs[t].tiles() != want.tiles || allocs[t].slot_bytes() != want.slot_bytes
        }) {
            return Err(format!("op {k}: tensor {t} is not the plan's"));
        }
        {
            let mut guard = self
                .checked_allocs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let (Some(first), Some(last)) = (allocs.first(), allocs.last()) {
                *guard = CheckedAllocs {
                    first_serial: first.serial(),
                    last_serial: last.serial(),
                    len: allocs.len(),
                    last_k: k,
                };
            } else {
                guard.len = 0;
                guard.last_k = k;
            }
        }
        let mut uses: BTreeMap<usize, Use> = BTreeMap::new();
        let mut unit_uses = UnitUses::default();
        let mut cache = [None; 16];
        let mut unread = 0;
        for (u, steps) in queues.iter().enumerate() {
            let mut access = |w: [u32; 8], whole: bool, kind: u16| {
                let write = match w[0] {
                    op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL => false,
                    op::WRITE => true,
                    _ => return,
                };
                if let Some((t, tile)) = index.find_cached(w[1], w[3], &mut cache) {
                    unit_uses.record(t, tile, write, u64::from(w[5]), whole, kind);
                }
            };
            for step in steps {
                match step {
                    Step::List { entries, .. } => unread += walk(entries, &mut access),
                    Step::Transfer { batches, .. } => {
                        for b in batches {
                            unread += walk(&b.read, &mut access);
                            unread += walk(&b.write, &mut access);
                        }
                    }
                    Step::Kernel { .. } => {}
                }
            }
            unit_uses.merge_into(k, u, &mut uses, None);
        }
        let want = self.graph.ops.get(k).map_or(&[][..], |o| &o.tensors[..]);
        let same = unread == 0
            && uses.len() == want.len()
            && want.iter().all(|&t| {
                let tensor_uses = &self.graph.tensors[t].uses;
                let planned = tensor_uses
                    .binary_search_by_key(&k, |w| w.op)
                    .ok()
                    .map(|i| &tensor_uses[i]);
                planned.is_some_and(|w| uses.get(&t).is_some_and(|got| got == w))
            });
        if same {
            Ok(())
        } else {
            Err(format!(
                "op {k} moves other tensors than the plan pass's: {}",
                self.difference(k, want, &uses, unread)
            ))
        }
    }

    /// How op `k`'s `uses` differ from the plan pass's, of its tensors `want`, for a person.
    fn difference(
        &self,
        k: usize,
        want: &[usize],
        uses: &BTreeMap<usize, Use>,
        unread: u64,
    ) -> String {
        let name = self.graph.ops.get(k).map_or("past the plan's", |o| {
            if o.what.is_empty() {
                o.label
            } else {
                o.what
            }
        });
        let mut said = vec![format!("the plan's is `{name}`")];
        if unread > 0 {
            said.push(format!("{unread} moves of a kind it does not read"));
        }
        let count = |m: &BTreeMap<usize, BTreeSet<u32>>| {
            let tiles: BTreeSet<u32> = m.values().flatten().copied().collect();
            format!("{} tiles on {} units", tiles.len(), m.len())
        };
        let of = |u: Option<&Use>| {
            u.map_or("not at all".into(), |u| {
                format!(
                    "reads {}, writes {}, {:?} bytes, kinds {:#b}",
                    count(&u.reads),
                    count(&u.writes),
                    u.bytes,
                    u.kinds
                )
            })
        };
        let all: BTreeSet<usize> = want.iter().copied().chain(uses.keys().copied()).collect();
        for t in all {
            let planned = self.graph.tensors[t].uses.iter().find(|u| u.op == k);
            let got = uses.get(&t);
            if planned != got {
                let tiles = self.graph.tensors[t].tiles;
                let (planned, got) = (of(planned), of(got));
                said.push(format!(
                    "tensor {t} of {tiles} tiles: {got}; planned {planned}"
                ));
            }
        }
        said.join("; ")
    }

    /// Whether capture `c`, ending, with `allocs` its tensors, is the plan applied: the plan pass's
    /// ops laid out alike, the same tensors allocated in order, nothing stopped the rewrite, no
    /// resident tensor moved through GDDR (its graph, read off the streams as the plan pass's was),
    /// and none, resident or dropped, wanted there by what the streams do not show: whoever reads it
    /// after the capture, or the other card's E1. A graph alike in every move can differ in those (a
    /// later build's step that also returns a tensor its plan keeps in L1).
    pub(crate) fn verify(&self, c: &Capture, allocs: &[Slots]) -> Result<(), String> {
        self.verify_threads(c, allocs, worker_threads(c.ops.len()))
    }

    pub(super) fn verify_threads(
        &self,
        c: &Capture,
        allocs: &[Slots],
        threads: usize,
    ) -> Result<(), String> {
        if let Some(why) = &c.plan_mismatch {
            return Err(why.clone());
        }
        if c.ops.len() != self.shapes.len() {
            return Err(format!(
                "{} ops against the plan's {}",
                c.ops.len(),
                self.shapes.len()
            ));
        }
        if let Some(k) = (0..c.ops.len()).find(|&k| c.ops[k].shape != self.shapes[k]) {
            return Err(format!("op {k} is laid out unlike the plan pass's"));
        }
        if allocs.len() != self.graph.tensors.len() {
            return Err(format!(
                "{} tensors allocated against the plan's {}",
                allocs.len(),
                self.graph.tensors.len()
            ));
        }
        if let Some(t) = (0..allocs.len()).find(|&t| {
            let want = &self.graph.tensors[t];
            allocs[t].tiles() != want.tiles || allocs[t].slot_bytes() != want.slot_bytes
        }) {
            return Err(format!("tensor {t} is not the plan's"));
        }
        if c.ops.is_empty() {
            return Ok(());
        }
        let tracked: Vec<bool> = (0..allocs.len())
            .map(|t| self.resident(t) || self.dropped(t))
            .collect();
        if !tracked.iter().any(|&b| b) {
            return Ok(());
        }
        let internal = freed_inside(c);
        if let Some(t) =
            (0..allocs.len()).find(|&t| tracked[t] && !internal.contains(&allocs[t].serial()))
        {
            return Err(format!(
                "tensor {t}, never in GDDR by the plan, outlives the capture"
            ));
        }
        let op_allocs = op_alloc_prefixes(c, allocs.len());
        let max_allocs = op_allocs.last().copied().unwrap_or(0);
        let timed = TimedIndex::build(&allocs[..max_allocs]);
        for (k, rec) in c.ops.iter().enumerate() {
            let Some(agent) = rec.desc.agent else {
                continue;
            };
            let index = timed.snapshot_at(op_allocs[k]);
            let mut cache = [None; 16];
            let moved = rec.desc.reads.iter().chain(&rec.desc.writes);
            for &(channel, base, _) in moved.flat_map(|d| &d.gddr) {
                let at = u32::try_from(base).ok();
                if let Some((t, _)) =
                    at.and_then(|o| index.find_cached(channel.into(), o, &mut cache))
                {
                    if tracked[t] {
                        return Err(format!(
                            "tensor {t}, never in GDDR by the plan, is moved by {agent} at op {k}"
                        ));
                    }
                }
            }
        }
        // Birth/death events for resident and dropped extents only; their `died` steps were
        // computed against every allocation so reuse by non-resident tensors kills them at the
        // exact allocation index where `Index::extend` would drop them.
        struct LiveEvent {
            step: usize,
            birth: bool,
            channel: u8,
            base: u64,
            end: u64,
            tensor: usize,
        }
        let mut events: Vec<LiveEvent> = Vec::new();
        for (ci, list) in timed.channels.iter().enumerate() {
            let channel = ci as u8;
            for e in list {
                if !tracked[e.extent.tensor] || e.born >= e.died {
                    continue;
                }
                events.push(LiveEvent {
                    step: e.born,
                    birth: true,
                    channel,
                    base: e.base,
                    end: e.extent.end,
                    tensor: e.extent.tensor,
                });
                if e.died <= max_allocs {
                    events.push(LiveEvent {
                        step: e.died,
                        birth: false,
                        channel,
                        base: e.base,
                        end: e.extent.end,
                        tensor: e.extent.tensor,
                    });
                }
            }
        }
        events.sort_unstable_by_key(|ev| (ev.step, ev.birth));
        let calls: Vec<crate::trace::CallIndex> =
            c.units.iter().map(crate::trace::CallIndex::of).collect();
        let n_channels = timed.channels.len();
        let threads = threads.min(c.ops.len()).max(1);
        let scan_chunk = |lo: usize, hi: usize| -> BTreeMap<usize, usize> {
            let init_step = op_allocs[lo];
            let mut live_channels: Vec<BTreeMap<u64, (u64, usize)>> =
                vec![BTreeMap::new(); n_channels];
            let mut bounds: Vec<(u64, u64)> = vec![(u64::MAX, 0); n_channels];
            let mut dirty: Vec<bool> = vec![false; n_channels];
            let mut live_count = 0usize;
            for (ci, list) in timed.channels.iter().enumerate() {
                for e in list {
                    if tracked[e.extent.tensor] && e.born <= init_step && init_step < e.died {
                        live_channels[ci].insert(e.base, (e.extent.end, e.extent.tensor));
                        live_count += 1;
                    }
                }
                if let (Some((&min_b, _)), Some((_, &(max_e, _)))) = (
                    live_channels[ci].first_key_value(),
                    live_channels[ci].last_key_value(),
                ) {
                    bounds[ci] = (min_b, max_e);
                }
            }
            let mut ev_idx = events.partition_point(|ev| ev.step <= init_step);
            let mut first_hit: BTreeMap<usize, usize> = BTreeMap::new();
            for k in lo..hi {
                let cur_step = op_allocs[k];
                let mut any_dirty = false;
                while ev_idx < events.len() && events[ev_idx].step <= cur_step {
                    let ev = &events[ev_idx];
                    ev_idx += 1;
                    let ci = usize::from(ev.channel);
                    if ev.birth {
                        if live_channels[ci]
                            .insert(ev.base, (ev.end, ev.tensor))
                            .is_none()
                        {
                            live_count += 1;
                        }
                    } else if live_channels[ci].remove(&ev.base).is_some() {
                        live_count -= 1;
                    }
                    dirty[ci] = true;
                    any_dirty = true;
                }
                if any_dirty {
                    for ci in 0..n_channels {
                        if dirty[ci] {
                            dirty[ci] = false;
                            bounds[ci] = match (
                                live_channels[ci].first_key_value(),
                                live_channels[ci].last_key_value(),
                            ) {
                                (Some((&min_b, _)), Some((_, &(max_e, _)))) => (min_b, max_e),
                                _ => (u64::MAX, 0),
                            };
                        }
                    }
                }
                if live_count == 0 {
                    continue;
                }
                let rec = &c.ops[k];
                let mut check_move = |w: [u32; 8], _whole: bool, _kind: u16| {
                    if !matches!(
                        w[0],
                        op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL | op::WRITE
                    ) {
                        return;
                    }
                    let ci = w[1] as usize;
                    if let Some(&(min_b, max_e)) = bounds.get(ci) {
                        let at = u64::from(w[3]);
                        if at >= min_b && at < max_e {
                            if let Some((_, &(end, t))) = live_channels[ci].range(..=at).next_back()
                            {
                                if at < end {
                                    first_hit.entry(t).or_insert(k);
                                }
                            }
                        }
                    }
                };
                for (u, (uc, own)) in c.units.iter().zip(&rec.entries).enumerate() {
                    let stream = &uc.stream[own.clone()];
                    let mut i = 0;
                    while i < stream.len() {
                        let head = stream[i][0];
                        if head == op::PAIR_CALL {
                            if let Some(p) = calls[u].get(own.start + i) {
                                for section in uc.pending_sections.iter().skip(2 * p).take(2) {
                                    walk(section, &mut check_move);
                                }
                            }
                            i += 1;
                            continue;
                        }
                        let n = record::len(head);
                        if n > 1 {
                            walk(&stream[i..(i + n).min(stream.len())], &mut check_move);
                            i += n;
                        } else {
                            if matches!(
                                head,
                                op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL | op::WRITE
                            ) {
                                check_move(stream[i], true, access::PLAIN);
                            }
                            i += 1;
                        }
                    }
                }
            }
            first_hit
        };
        let chunk_hits: Vec<BTreeMap<usize, usize>> = if threads == 1 {
            vec![scan_chunk(0, c.ops.len())]
        } else {
            let n = c.ops.len();
            let scan = &scan_chunk;
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..threads)
                    .map(|t| {
                        let lo = t * n / threads;
                        let hi = (t + 1) * n / threads;
                        scope.spawn(move || scan(lo, hi))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a residency verify thread"))
                    .collect()
            })
        };
        let mut first_hit: BTreeMap<usize, usize> = BTreeMap::new();
        for hits in chunk_hits {
            for (t, k) in hits {
                first_hit.entry(t).or_insert(k);
            }
        }
        if let Some(t) = self
            .plan
            .resident()
            .chain(self.plan.dropped.iter().copied())
            .find(|t| first_hit.contains_key(t))
        {
            return Err(format!(
                "resident tensor {t} still moves through GDDR, at op {}",
                first_hit[&t]
            ));
        }
        Ok(())
    }
}
