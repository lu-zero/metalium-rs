//! The session's GDDR: allocation, deferred frees, scratch shared between traces, and what is left.

use tt_device::Transport;

use super::{DramState, Session};
use crate::tensor::{self, DramAlloc, DramTensor, TensorError};
use crate::trace::{self, TraceError, TraceId};

impl<T: Transport> Session<T> {
    /// The GDDR allocator and what goes with it, after what was dropped since is given back.
    pub(super) fn dram_state(&mut self) -> Result<&mut DramState, TensorError> {
        self.reclaim()?;
        self.dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled on this session".into()))
    }

    /// The GDDR allocator, for ops built outside this file (`sfpu::sort`).
    pub(crate) fn dram_alloc(&mut self) -> Result<&mut DramAlloc, TensorError> {
        Ok(&mut self.dram_state()?.alloc)
    }

    /// Allocate device storage without uploading tensor data.
    pub fn empty(
        &mut self,
        rows: usize,
        cols: usize,
        elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        DramTensor::alloc_elem(&mut self.dram_state()?.alloc, rows, cols, elem)
    }

    /// [`Session::empty`] from the allocator's free space, never a capture's pool of slots its
    /// earlier ops freed (whose readers a replay runs unsynced): a tensor-parallel engine's
    /// gather reserve, written by the other card's E1 (`burn_tt::tp`). Allocated in a capture,
    /// it stays allocated past the trace's release until freed, and is not the capture's own
    /// tensor (its log leaves it out): a later capture of the same graph, which finds it
    /// allocated, sees the same tensors (a residency plan pass and the capture applying its plan).
    pub fn empty_outside_pool(
        &mut self,
        rows: usize,
        cols: usize,
        elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        self.dram_state()?
            .alloc
            .uploading(|a| a.unlogged(|a| DramTensor::alloc_elem(a, rows, cols, elem)))
    }

    /// [`Session::empty`] for what neighbour `side` of this card in a mesh sends (its first or its
    /// second): in a capture that reuses its
    /// GDDR, slots no op here can still be using when the other card writes them.
    pub(crate) fn landing(
        &mut self,
        side: usize,
        rows: usize,
        cols: usize,
        elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        self.dram_state()?
            .alloc
            .landing(side, |a| DramTensor::alloc_elem(a, rows, cols, elem))
    }

    /// An exchange in a mesh, queued after every op so far ([`Session::landing`]): `sends` each
    /// neighbour this card sends to, what, and whether that one sends something back.
    pub(crate) fn note_exchange(
        &mut self,
        sends: &[(usize, &[&DramTensor], bool)],
    ) -> Result<(), TensorError> {
        let sends: Vec<_> = sends
            .iter()
            .map(|(side, sent, both)| (*side, sent.iter().map(|t| &*t.placement).collect(), *both))
            .collect();
        self.dram_state()?.alloc.note_exchange(&sends);
        Ok(())
    }

    /// `range`'s bytes through the BAR, once everything queued is done.
    #[doc(hidden)]
    pub fn probe_dram(&mut self, range: tt_isa::dram::DramRange) -> Result<Vec<u8>, TensorError> {
        self.sync()?;
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        let mut bytes = vec![0; range.len() as usize];
        dev.dram_read(&d.w4, range, &mut bytes)?;
        Ok(bytes)
    }

    pub(super) fn may_move_slots(&mut self) -> Result<(), TensorError> {
        self.refuse_while_capturing("tiles moved to or from the host")?;
        match self.staging() {
            Some(_) => Ok(()),
            None => Err(TensorError::Shape(
                "tiles moved to or from the host: no memory of its own for the card's DMA".into(),
            )),
        }
    }

    /// Give a tensor's slots back now, not at the session's next allocation: a drop, and
    /// [`Session::reclaim`]. Another handle of the allocation (a view, a copy) still keeps it.
    pub fn free(&mut self, t: DramTensor) -> Result<(), TensorError> {
        drop(t);
        self.reclaim()
    }

    /// Give back the slots of every tensor whose last handle was dropped ([`crate::lease`]), each
    /// once nothing may name them: the one way a tensor's slots become free. Before the session
    /// allocates, and where a capture begins, pauses, goes on or ends, so that what was dropped on
    /// one side of that is given back on the same side.
    pub(crate) fn reclaim(&mut self) -> Result<(), TensorError> {
        // What the session derived from a tensor goes with it, which may be the last of others.
        loop {
            let returned = match self.dram.as_ref() {
                Some(d) => d.alloc.take_returned(),
                None => return Ok(()),
            };
            if returned.is_empty() {
                return Ok(());
            }
            let mut failed = None;
            for p in returned {
                // One that failed (the wait for the queue) was put aside all the same.
                if let Err(e) = self.free_slots(p) {
                    failed.get_or_insert(e);
                }
            }
            if let Some(e) = failed {
                return Err(e);
            }
        }
    }

    /// Panics, in a debug build, where an op about to be queued names GDDR it may not: a move in no
    /// tensor it declares, or a tensor whose last handle was dropped while the op was being built.
    pub(super) fn check_tensors(&self, jobs: &[tensor::Job], desc: &crate::graph::OpDesc) {
        if tensor::probing_unnamed_slot() {
            return;
        }
        let name = desc.name;
        let units: Vec<_> = (self.units.iter().map(|u| (u.tile.x(), u.tile.y()))).collect();
        if let Some((write, ch, lo, hi)) = crate::barriers::undeclared_move(jobs, desc, &units) {
            let does = if write { "writes" } else { "reads" };
            panic!("{name} {does} channel {ch} {lo:#x}..{hi:#x}, in no tensor it declares");
        }
        let serials = (desc.reads.iter().chain(&desc.writes)).map(|d| d.id.serial());
        if let Some(s) = (self.dram.as_ref()).and_then(|d| d.alloc.first_gone(serials)) {
            panic!("{name} names tensor {s}, whose GDDR was given back: hold it until the op is queued");
        }
    }

    /// `p`, which no handle names, given back: now, or put aside for what may still name it, an
    /// open capture, a trace or the queue.
    pub(super) fn free_slots(&mut self, p: tensor::Slots) -> Result<(), TensorError> {
        // A paused capture's ops may name whatever was there when it paused: its to give back.
        if let Some((_, meanwhile)) = self
            .paused_at
            .last_mut()
            .filter(|(made, _)| p.serial() < *made)
        {
            meanwhile.push(p);
            return Ok(());
        }
        let gone = |q: &tensor::Slots| q.same_serial(&p);
        while let Some(i) = self.twins.iter().position(|(q, _)| gone(q)) {
            let (_, twin) = self.twins.swap_remove(i);
            self.constant_twins
                .retain(|(_, c)| c.placement != twin.placement);
        }
        self.stale_twins.retain(|(q, _)| !gone(&q.placement.slots));
        self.volatile_twins
            .retain(|(q, _)| !gone(&q.placement.slots));
        if self.left_in_scratch.remove(&p.serial()) {
            // The last of them: what waited for it. An open capture that shares waits for its own end.
            if !self.lent {
                self.free_scratch_due();
            }
            return Ok(());
        }
        // A trace's: its replays read or write it (`crate::trace`). One the capture made itself
        // (not an upload) it may take again, where the capture reuses: every op after its last
        // reader runs after that reader's barrier (`Session::set_capture_reuse`).
        if let Some(c) = self.capture.as_mut() {
            if c.reuse && self.dram.as_mut().is_some_and(|d| d.alloc.give_to_pool(&p)) {
                c.pooled.push(p);
            } else {
                c.freed.push(p);
            }
            return Ok(());
        }
        if let Some(t) = self.traces.values_mut().find(|t| t.holds(&p)) {
            t.freed.push(p);
            return Ok(());
        }
        // A queued list may still read it, and the next allocation must not
        // hand its slots to an upload that would land first.
        if self.units.iter().any(|u| !u.queued.is_empty()) {
            self.pending_bytes += p.channel_bytes();
            self.pending_frees.push(p);
            // More waiting to be freed than is free: wait for the queue and take it back, rather
            // than let a long chain of queued ops run GDDR out (an eager 32K prefill's 255
            // chunks, each a new copy of the cache, filled 31 GB; `docs/learnings/performance-log.md`).
            let free = self.dram.as_ref().map_or(0, |d| d.alloc.free_bytes());
            if self.pending_bytes > free {
                self.sync()?;
            }
            return Ok(());
        }
        if let Some(d) = self.dram.as_mut() {
            d.alloc.free(&p);
        }
        Ok(())
    }

    pub(super) fn apply_pending_frees(&mut self) {
        let frees = std::mem::take(&mut self.pending_frees);
        self.pending_bytes = 0;
        if let Some(d) = self.dram.as_mut() {
            for p in &frees {
                d.alloc.free(p);
            }
        }
    }

    /// [`probe_space_report`]'s lines for `c`, as it ends: per op kind (its label and first
    /// list's name), how many ops, the highest `DATA` address their plans reached
    /// ([`trace::OpRecord::l1_top`]) and the lowest arena end they need
    /// ([`trace::OpRecord::l1_need`]) ("unplanned" counts ops whose layout was not planned while
    /// captured), their stream entries on all units (sections included), and the program-cache
    /// bytes they hold on the unit where they hold most (each program charged to the op that took
    /// it first); then how many ops are alike, by kind and entries a unit, which bounds what one
    /// repeated sub-trace (a layer) could share.
    ///
    /// [`probe_space_report`]: super::probe_space_report
    pub(super) fn space_report(&self, c: &trace::Capture) {
        use std::collections::{BTreeMap, BTreeSet};
        #[derive(Default)]
        struct Kind {
            ops: usize,
            unplanned: usize,
            top: u64,
            need: u64,
            entries: u64,
            program_bytes: u64,
        }
        let data = tt_isa::l1::DATA;
        let mut kinds: BTreeMap<(&str, &str), Kind> = BTreeMap::new();
        let signatures = crate::residency::signatures(c);
        let alike: BTreeSet<&String> = signatures.iter().collect();
        for op in &c.ops {
            let k = kinds.entry((op.label, op.what)).or_default();
            k.ops += 1;
            if op.l1_top == 0 {
                k.unplanned += 1;
            }
            k.top = k.top.max(op.l1_top);
            k.need = k.need.max(op.l1_need);
            k.entries += c
                .units
                .iter()
                .zip(&op.entries)
                .map(|(uc, r)| crate::residency::entries_with_sections(uc, r))
                .sum::<u64>();
        }
        // Each unit's programs, charged to the op that held each first.
        let mut fullest = (0u64, 0usize, 0usize);
        for (u, uc) in c.units.iter().enumerate() {
            let mut first: BTreeMap<u64, (&str, &str)> = BTreeMap::new();
            for &(at, label, what) in &uc.program_owners {
                first.entry(at).or_insert((label, what));
            }
            let mut by_kind: BTreeMap<(&str, &str), u64> = BTreeMap::new();
            let mut total = 0;
            for (&at, &kind) in &first {
                let bytes = self.units[u].programs.program_bytes(at).unwrap_or(0);
                *by_kind.entry(kind).or_default() += bytes;
                total += bytes;
            }
            if total > fullest.0 {
                fullest = (total, u, first.len());
            }
            for (kind, bytes) in by_kind {
                let k = kinds.entry(kind).or_default();
                k.program_bytes = k.program_bytes.max(bytes);
            }
        }
        let region = self.units[0].programs.region();
        eprintln!(
            "SPACE trace: {} ops, {} alike-distinct; programs {} of {} bytes on unit {} ({} programs)",
            c.ops.len(),
            alike.len(),
            fullest.0,
            region.end - region.base,
            fullest.1,
            fullest.2,
        );
        Self::space_report_layers(c, &signatures);
        let mut rows: Vec<_> = kinds.into_iter().collect();
        rows.sort_by_key(|(_, k)| std::cmp::Reverse((k.program_bytes, k.entries)));
        for ((label, what), k) in rows {
            eprintln!(
                "SPACE   {label:>18} {what:<28} ops {:>4}  DATA top {:>7} B need {:>7} B ({} unplanned)  entries {:>8}  programs {:>6} B",
                k.ops,
                k.top.saturating_sub(data.base),
                k.need.saturating_sub(data.base),
                k.unplanned,
                k.entries,
                k.program_bytes,
            );
        }
    }

    /// [`probe_space_report`]'s comparison of repeated layers: the period `p` at which the ops'
    /// signatures repeat most, then, for every op whose signature equals the one `p` later, its
    /// stream and sections word by word against that one's, the differing words counted by what
    /// holds them (an entry whose first word is an op is counted by that op and word; the rest,
    /// the tensor references a record carries, as "ref"). What differs is what a sub-trace called
    /// once a layer would take as its arguments.
    ///
    /// [`probe_space_report`]: super::probe_space_report
    fn space_report_layers(c: &trace::Capture, signatures: &[String]) {
        use std::collections::BTreeMap;
        let n = signatures.len();
        let matches = |p: usize| {
            (0..n - p)
                .filter(|&k| signatures[k] == signatures[k + p])
                .count()
        };
        let Some(p) = (1..n / 2).max_by_key(|&p| (matches(p), std::cmp::Reverse(p))) else {
            return;
        };
        let words = |u: usize, r: &std::ops::Range<usize>| -> Vec<[u32; 8]> {
            let uc = &c.units[u];
            let mut out = Vec::new();
            for (k, e) in uc.stream[r.clone()].iter().enumerate() {
                out.push(*e);
                if e[0] == tt_isa::dm::op::PAIR_CALL {
                    if let Some(i) = uc.pair_calls.iter().position(|&at| at == r.start + k) {
                        for part in &uc.pending_sections[2 * i..2 * i + 2] {
                            out.extend_from_slice(part);
                        }
                    }
                }
            }
            out
        };
        let (mut compared, mut total, mut differing) = (0usize, 0u64, 0u64);
        let mut by_kind: BTreeMap<String, u64> = BTreeMap::new();
        for k in 0..n - p {
            if signatures[k] != signatures[k + p] {
                continue;
            }
            compared += 1;
            for u in 0..c.units.len() {
                let (a, b) = (
                    words(u, &c.ops[k].entries[u]),
                    words(u, &c.ops[k + p].entries[u]),
                );
                if a.len() != b.len() {
                    *by_kind.entry("(lengths differ)".into()).or_default() += 1;
                    continue;
                }
                let mut head = 0u32;
                let mut left = 0usize;
                for (x, y) in a.iter().zip(&b) {
                    // An op word opens a record or entry; the record's other entries are its
                    // tensor references.
                    let kind = if left == 0 {
                        head = x[0];
                        left = tt_isa::dm::record::len(x[0]).max(1);
                        None
                    } else {
                        Some("ref")
                    };
                    left -= 1;
                    total += 8;
                    for w in 0..8 {
                        if x[w] != y[w] {
                            differing += 1;
                            let key = match kind {
                                Some(r) => format!("{r} of op {head:#x}, word {w}"),
                                None => format!("op {head:#x}, word {w}"),
                            };
                            *by_kind.entry(key).or_default() += 1;
                            let op_key = match kind {
                                Some(r) => format!("~ {r} of op {head:#x}"),
                                None => format!("~ op {head:#x}"),
                            };
                            *by_kind.entry(op_key).or_default() += 1;
                        }
                    }
                }
            }
        }
        eprintln!(
            "SPACE layers: period {p} ops ({} of {} ops repeat at it); {compared} op pairs compared: \
             {differing} of {total} words differ",
            matches(p),
            n - p,
        );
        let mut rows: Vec<_> = by_kind.into_iter().collect();
        rows.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        for (key, count) in rows.iter().filter(|(k, _)| k.starts_with('~')) {
            eprintln!("SPACE   differs by op {key}: {count}");
        }
        for (key, count) in rows
            .into_iter()
            .filter(|(k, _)| !k.starts_with('~'))
            .take(24)
        {
            eprintln!("SPACE   differs: {key}: {count}");
        }
    }

    /// The live traces' scratch: what a capture may take beside its own.
    pub(super) fn shared_scratch(&self) -> crate::scratch::Ranges {
        let of = |t: &trace::Trace| t.scratch.clone();
        let traces = self
            .traces
            .values()
            .filter(|t| t.epoch == self.epoch && !t.within);
        crate::scratch::Ranges::of(traces.map(of).flat_map(|r| r.iter().collect::<Vec<_>>()))
    }

    /// Give back the released traces' scratch, but for what another's covers: that one's to give back.
    /// None while a refused capture's tensor lies there.
    pub(super) fn free_scratch_due(&mut self) {
        if !self.left_in_scratch.is_empty() {
            return;
        }
        let due = std::mem::take(&mut self.scratch_due);
        let held = self.traces.values().flat_map(|t| t.scratch.iter());
        let free = due.minus(&crate::scratch::Ranges::of(held));
        if let Some(d) = self.dram.as_mut() {
            d.alloc.free_ranges(free.iter());
        }
    }

    /// The capture that may have shared other traces' scratch is over: give back what waited for its end.
    pub(super) fn end_sharing(&mut self) {
        self.lent = false;
        self.free_scratch_due();
    }

    /// Let captures from here on that reuse their own GDDR ([`Session::set_capture_reuse`]) and apply a plan
    /// take the live traces' scratch as well, so that a session's traces hold their largest's scratch between
    /// them, not each its own. Traces run one after another, and each writes its scratch before reading it.
    ///
    /// What outlives a capture (its outputs, whatever its caller keeps, what another card reads or writes) may
    /// not lie there. The plan says which tensors do ([`crate::residency::Tensor::internal`],
    /// [`crate::residency::Tensor::agent`]), so a capture with none shares nothing. One that
    /// keeps a tensor its plan does not name is refused ([`TraceError::Outlived`]) with its plan kept; the next
    /// under that plan keeps the tensor apart too, or after [`OUTLIVED_CAPTURES`] refusals in turn shares
    /// nothing. Off by default: the caller must capture again then.
    ///
    /// [`OUTLIVED_CAPTURES`]: super::OUTLIVED_CAPTURES
    pub fn set_scratch_sharing(&mut self, on: bool) {
        self.scratch_sharing = on;
    }

    /// While `on`, a capture's tensors are kept past it, whatever its plan says: none lies in other traces'
    /// scratch. Counted, so nested uses hold.
    pub fn keep_past_capture(&mut self, on: bool) {
        if let Some(d) = self.dram.as_mut() {
            d.alloc.keep_past_capture(on);
        }
    }

    /// [`Session::set_scratch_sharing`].
    pub fn scratch_sharing(&self) -> bool {
        self.scratch_sharing
    }

    /// The GDDR bytes of trace `id`'s scratch, and of all the live traces' together: what they would hold
    /// apart is the sum of the first over them.
    pub fn trace_scratch_bytes(&self, id: TraceId) -> Result<(u64, u64), TensorError> {
        let t = self.traces.get(&id.0).ok_or(TraceError::Unknown(id.0))?;
        Ok((t.scratch.bytes(), self.shared_scratch().bytes()))
    }

    /// Free GDDR bytes on the fullest channel.
    pub fn dram_free_bytes(&mut self) -> u64 {
        // An error is the queue's, which the next op reports.
        let _ = self.reclaim();
        self.dram.as_ref().map_or(0, |d| d.alloc.free_bytes())
    }

    /// GDDR bytes free on the fullest channel, and in all, if the session has GDDR: what a
    /// long-context run leaves (`docs/guide/attention.md`). Dev-facing.
    #[doc(hidden)]
    pub fn dram_free_bytes_by_channel(&mut self) -> Option<(u64, u64)> {
        // An error is the queue's, which the next op reports.
        let _ = self.reclaim();
        self.dram
            .as_ref()
            .map(|d| (d.alloc.free_bytes(), d.alloc.free_bytes_total()))
    }
}
