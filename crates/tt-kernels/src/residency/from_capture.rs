//! A capture's graph, read off its unit streams.

use std::collections::BTreeMap;

use tt_isa::dm::{op, record};

use crate::tensor::Slots;
use crate::trace::{Capture, UnitCapture};

use super::index::TimedIndex;
use super::repeats::signatures_with_calls;
use super::{access, Graph, Op, Tensor, Use};

/// The serials of the tensors `c` made and freed before it ended ([`Tensor::internal`]).
pub(super) fn freed_inside(c: &Capture) -> std::collections::HashSet<u64> {
    c.freed
        .iter()
        .chain(&c.pooled)
        .filter(|f| f.owned())
        .map(Slots::serial)
        .collect()
}

/// Unit stream `uc`'s entries `r`, with the sections of the `PAIR_CALL`s among them.
pub(crate) fn entries_with_sections(uc: &UnitCapture, r: &std::ops::Range<usize>) -> u64 {
    let sections: u64 = uc
        .pair_calls
        .iter()
        .enumerate()
        .filter(|&(_, at)| r.contains(at))
        .map(|(i, _)| u64::from(uc.sections[2 * i] + uc.sections[2 * i + 1]))
        .sum();
    r.len() as u64 + sections
}

struct UnitTensorUse {
    tensor: usize,
    plain: bool,
    kinds: u16,
    bytes: [u64; 2],
    reads: Vec<u32>,
    writes: Vec<u32>,
}

/// Per-unit accumulator for one op: records each tensor touched on a unit in first-touch order
/// without hitting `BTreeMap`/`BTreeSet` inside the hot per-move expansion loop.
#[derive(Default)]
pub(super) struct UnitUses {
    items: Vec<UnitTensorUse>,
    by_tensor: Option<std::collections::HashMap<usize, usize>>,
    last: usize,
}

impl UnitUses {
    #[inline]
    pub(super) fn record(
        &mut self,
        tensor: usize,
        tile: u32,
        write: bool,
        len: u64,
        whole: bool,
        kind: u16,
    ) {
        let idx = if let Some(it) = self.items.get(self.last) {
            if it.tensor == tensor {
                self.last
            } else {
                self.find_or_insert(tensor)
            }
        } else {
            self.find_or_insert(tensor)
        };
        self.last = idx;
        let it = &mut self.items[idx];
        it.plain &= whole;
        it.kinds |= kind;
        it.bytes[usize::from(write)] += len;
        let tiles = if write { &mut it.writes } else { &mut it.reads };
        if tiles.last() != Some(&tile) {
            tiles.push(tile);
        }
    }

    #[cold]
    fn find_or_insert(&mut self, tensor: usize) -> usize {
        if let Some(map) = &mut self.by_tensor {
            if let Some(&idx) = map.get(&tensor) {
                return idx;
            }
            let idx = self.items.len();
            self.items.push(UnitTensorUse {
                tensor,
                plain: true,
                kinds: 0,
                bytes: [0, 0],
                reads: Vec::new(),
                writes: Vec::new(),
            });
            map.insert(tensor, idx);
            return idx;
        }
        if let Some(idx) = self.items.iter().position(|it| it.tensor == tensor) {
            return idx;
        }
        let idx = self.items.len();
        self.items.push(UnitTensorUse {
            tensor,
            plain: true,
            kinds: 0,
            bytes: [0, 0],
            reads: Vec::new(),
            writes: Vec::new(),
        });
        if self.items.len() >= 16 {
            let map: std::collections::HashMap<usize, usize> = self
                .items
                .iter()
                .enumerate()
                .map(|(i, it)| (it.tensor, i))
                .collect();
            self.by_tensor = Some(map);
        }
        idx
    }

    pub(super) fn merge_into(
        &mut self,
        op: usize,
        unit: usize,
        uses: &mut BTreeMap<usize, Use>,
        mut order: Option<&mut Vec<usize>>,
    ) {
        for it in self.items.drain(..) {
            let use_ = match uses.entry(it.tensor) {
                std::collections::btree_map::Entry::Vacant(e) => {
                    if let Some(ord) = order.as_deref_mut() {
                        ord.push(it.tensor);
                    }
                    e.insert(Use {
                        op,
                        plain: true,
                        ..Use::default()
                    })
                }
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            };
            use_.plain &= it.plain;
            use_.kinds |= it.kinds;
            use_.bytes[0] += it.bytes[0];
            use_.bytes[1] += it.bytes[1];
            if !it.reads.is_empty() {
                use_.reads.entry(unit).or_default().extend(it.reads);
            }
            if !it.writes.is_empty() {
                use_.writes.entry(unit).or_default().extend(it.writes);
            }
        }
        if let Some(m) = &mut self.by_tensor {
            m.clear();
        }
        self.last = 0;
    }
}

/// Hand each move list `entries` holds to `f`, records expanded as the host expands them, with
/// the plainness of what holds it ([`plain`]); the count of what could not be read is returned.
pub(super) fn walk(entries: &[[u32; 8]], f: &mut impl FnMut([u32; 8], bool, u16)) -> u64 {
    let mut unread = 0;
    let mut i = 0;
    while i < entries.len() {
        let head = entries[i][0];
        let n = record::len(head);
        if n > 1 {
            let whole = plain(Some(entries[i]), entries[i]);
            let head = entries[i];
            let ok = i + n <= entries.len()
                && crate::profile_mode::expand_every_row(&entries[i..i + n], |w| {
                    f(w, whole, access::of(Some(head), w));
                    Ok(())
                })
                .is_ok();
            unread += u64::from(!ok);
            i += n;
        } else {
            f(
                entries[i],
                matches!(head, op::READ | op::WRITE),
                access::of(None, entries[i]),
            );
            i += 1;
        }
    }
    unread
}

pub(super) fn worker_threads(ops: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(ops / 64)
        .max(1)
}

/// Non-decreasing allocation prefix length at each op (matching sequential `Index::extend`).
pub(super) fn op_alloc_prefixes(c: &Capture, allocs_len: usize) -> Vec<usize> {
    let mut prefix = 0usize;
    c.ops
        .iter()
        .map(|rec| {
            prefix = prefix.max(rec.allocs.min(allocs_len));
            prefix
        })
        .collect()
}

/// Whether move `w`, plain or expanded from the record `head`, is one [`Applied::rewrite`]
/// redirects: a plain `READ` or `WRITE`, or a `READ_RUN` without flags, a `WRITE_RUN` or a
/// `SCATTER`. A product's `SCATTER` expands to whole-tile writes as a `WRITE_RUN` does, so its
/// output can go straight into its consumers' L1 (`docs/guide/l1-residency.md`).
///
/// [`Applied::rewrite`]: super::Applied::rewrite
pub(super) fn plain(head: Option<[u32; 8]>, w: [u32; 8]) -> bool {
    match head {
        None => matches!(w[0], op::READ | op::WRITE),
        Some(h) => {
            (h[0] == record::READ_RUN && h[4] == 0)
                || matches!(h[0], record::WRITE_RUN | record::SCATTER)
        }
    }
}

impl Graph {
    /// The graph of capture `c`, ending: `allocs` are the tensors allocated during it, in order
    /// ([`crate::tensor::DramAlloc::take_log`]).
    pub(crate) fn from_capture(c: &Capture, allocs: &[Slots]) -> Graph {
        Self::from_capture_as(c, allocs, false)
    }

    /// [`Graph::from_capture`] with each list read ahead charged to the op it reads for
    /// ([`crate::trace::OpRecord::ahead`]), not to the op whose entries it was moved among
    /// (a busy unit's list moved back, `Session::set_busy_prefetch`): an
    /// op's own tensors, as the L2 graph names them ([`crate::graph::check_against`]) and the profile
    /// mode counts their bytes. The residency plan keeps the stream's order ([`Graph::from_capture`]).
    pub(crate) fn from_capture_by_owner(c: &Capture, allocs: &[Slots]) -> Graph {
        Self::from_capture_as(c, allocs, true)
    }

    fn from_capture_as(c: &Capture, allocs: &[Slots], by_owner: bool) -> Graph {
        Self::from_capture_as_threads(c, allocs, by_owner, worker_threads(c.ops.len()))
    }

    pub(super) fn from_capture_as_threads(
        c: &Capture,
        allocs: &[Slots],
        by_owner: bool,
        threads: usize,
    ) -> Graph {
        // Lists read ahead that lie outside their op's entries, pre-indexed by unit and sorted by
        // `r.start` so each op finds holes in O(log M_u + holes) instead of scanning all moved.
        let moved_by_unit: Vec<Vec<(usize, std::ops::Range<usize>)>> = if by_owner {
            let mut per_unit: Vec<Vec<(usize, std::ops::Range<usize>)>> =
                vec![Vec::new(); c.units.len()];
            for (k, op) in c.ops.iter().enumerate() {
                for (u, r) in &op.ahead {
                    let own = &op.entries[*u];
                    if !(own.start <= r.start && r.end <= own.end) {
                        per_unit[*u].push((k, r.clone()));
                    }
                }
            }
            for list in &mut per_unit {
                list.sort_by_key(|(_, r)| r.start);
            }
            per_unit
        } else {
            Vec::new()
        };
        let internal_serials = freed_inside(c);
        let mut tensors: Vec<Tensor> = allocs
            .iter()
            .map(|p| Tensor {
                tiles: p.tiles(),
                slot_bytes: p.slot_bytes(),
                internal: internal_serials.contains(&p.serial()),
                agent: false,
                uses: Vec::new(),
            })
            .collect();
        if c.ops.is_empty() {
            return Graph {
                ops: Vec::new(),
                tensors,
                unattributed: 0,
            };
        }
        let calls: Vec<crate::trace::CallIndex> =
            c.units.iter().map(crate::trace::CallIndex::of).collect();
        let signatures = signatures_with_calls(c, &calls);
        let op_allocs = op_alloc_prefixes(c, allocs.len());
        let max_allocs = op_allocs.last().copied().unwrap_or(0);
        let timed = TimedIndex::build(&allocs[..max_allocs]);
        let threads = threads.min(c.ops.len()).max(1);
        type OpExpansion = (BTreeMap<usize, Use>, Vec<usize>, [u64; 2], u64, Vec<usize>);
        let expand_chunk = |lo: usize, hi: usize| -> Vec<OpExpansion> {
            let mut index = timed.snapshot_at(op_allocs[lo]);
            let mut unit_uses = UnitUses::default();
            let mut out = Vec::with_capacity(hi - lo);
            for k in lo..hi {
                let rec = &c.ops[k];
                index.extend(&allocs[..op_allocs[k]]);
                let mut cache = [None; 16];
                let mut uses: BTreeMap<usize, Use> = BTreeMap::new();
                let mut order: Vec<usize> = Vec::new();
                let mut external = [0u64; 2];
                let mut op_unattributed = 0u64;
                for (u, (uc, own)) in c.units.iter().zip(&rec.entries).enumerate() {
                    // What unit `u` ran for op `k`: its entries, less what other ops' lists moved
                    // among them, and its own lists moved elsewhere (by owner); or its entries.
                    let mut access = |w: [u32; 8], whole: bool, kind: u16| {
                        let write = match w[0] {
                            op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL => false,
                            op::WRITE => true,
                            _ => return,
                        };
                        let (channel, offset, len) = (w[1], w[3], u64::from(w[5]));
                        match index.find_cached(channel, offset, &mut cache) {
                            Some((t, tile)) => unit_uses.record(t, tile, write, len, whole, kind),
                            None => external[usize::from(write)] += len,
                        }
                    };
                    let mut scan_range = |range: std::ops::Range<usize>| {
                        let stream = &uc.stream[range.clone()];
                        let mut i = 0;
                        while i < stream.len() {
                            let head = stream[i][0];
                            if head == op::PAIR_CALL {
                                if let Some(p) = calls[u].get(range.start + i) {
                                    for section in uc.pending_sections.iter().skip(2 * p).take(2) {
                                        op_unattributed += walk(section, &mut access);
                                    }
                                }
                                i += 1;
                                continue;
                            }
                            let n = record::len(head);
                            if n > 1 {
                                op_unattributed +=
                                    walk(&stream[i..(i + n).min(stream.len())], &mut access);
                                i += n;
                            } else {
                                if matches!(
                                    head,
                                    op::READ
                                        | op::READ_TRANSPOSED
                                        | op::READ_BROADCAST_COL
                                        | op::WRITE
                                ) {
                                    access(
                                        stream[i],
                                        matches!(head, op::READ | op::WRITE),
                                        access::of(None, stream[i]),
                                    );
                                }
                                i += 1;
                            }
                        }
                    };
                    if by_owner {
                        let list = &moved_by_unit[u];
                        let start = list.partition_point(|(_, r)| r.start < own.start);
                        let mut from = own.start;
                        for (j, r) in &list[start..] {
                            if r.start > own.end {
                                break;
                            }
                            if *j != k && own.start <= r.start && r.end <= own.end {
                                scan_range(from..r.start);
                                from = r.end;
                            }
                        }
                        scan_range(from..own.end);
                        for (v, r) in &rec.ahead {
                            if *v == u && !(own.start <= r.start && r.end <= own.end) {
                                scan_range(r.clone());
                            }
                        }
                    } else {
                        scan_range(own.clone());
                    }
                    unit_uses.merge_into(k, u, &mut uses, Some(&mut order));
                }
                // An op whose tensors an agent outside the session's movers moves (the mesh's E1s,
                // `OpDesc::moved_by`) reads and writes them in GDDR, unseen by the streams walked
                // above: each stays there, never resident and never dropped.
                let mut agent_tensors = Vec::new();
                if rec.desc.agent.is_some() {
                    for d in rec.desc.reads.iter().chain(&rec.desc.writes) {
                        for &(channel, base, _) in &d.gddr {
                            let at = u32::try_from(base).ok();
                            if let Some((t, _)) =
                                at.and_then(|o| index.find_cached(channel.into(), o, &mut cache))
                            {
                                agent_tensors.push(t);
                            }
                        }
                    }
                }
                out.push((uses, order, external, op_unattributed, agent_tensors));
            }
            out
        };
        let chunks: Vec<Vec<OpExpansion>> = if threads == 1 {
            vec![expand_chunk(0, c.ops.len())]
        } else {
            let n = c.ops.len();
            let expand = &expand_chunk;
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..threads)
                    .map(|t| {
                        let lo = t * n / threads;
                        let hi = (t + 1) * n / threads;
                        scope.spawn(move || expand(lo, hi))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a residency graph thread"))
                    .collect()
            })
        };
        let mut unattributed = 0u64;
        let mut ops = Vec::with_capacity(c.ops.len());
        let mut sig_iter = signatures.into_iter();
        for (k, (uses, order, external, op_unattributed, agent_tensors)) in
            chunks.into_iter().flatten().enumerate()
        {
            unattributed += op_unattributed;
            for (t, use_) in uses {
                tensors[t].uses.push(use_);
            }
            for t in agent_tensors {
                tensors[t].agent = true;
            }
            let rec = &c.ops[k];
            ops.push(Op {
                label: rec.label,
                what: rec.what,
                signature: sig_iter.next().expect("one signature per op"),
                l1_top: rec.l1_top,
                l1_need: rec.l1_need,
                tensors: order,
                external,
            });
        }
        Graph {
            ops,
            tensors,
            unattributed,
        }
    }

    /// Ops the plan has no `DATA` top for ([`crate::trace::OpRecord::l1_top`] zero): what they
    /// need of a unit's arena is unknown.
    pub fn unplanned(&self) -> impl Iterator<Item = usize> + '_ {
        self.ops
            .iter()
            .enumerate()
            .filter(|(_, o)| o.l1_top == 0)
            .map(|(k, _)| k)
    }
}
