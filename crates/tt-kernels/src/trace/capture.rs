//! A capture in progress: each unit's stream, and the calls in it.

use tt_isa::dm::{op, record};
use tt_isa::mailbox;
use tt_isa::mailbox::role::Mailbox;
use tt_isa::mailbox::DESCRIPTOR_WORDS;

use crate::tensor::Slots;

use super::op_record::{Composition, OpRecord};

/// One unit's share of a capture in progress.
#[derive(Default)]
pub(crate) struct UnitCapture {
    /// The captured barriers this unit's stream accounts for so far: those it arrived at, and
    /// those a wait in it stands for (`tt_isa::dm::BARRIER_STANDS_FOR`).
    pub(crate) barriers_accounted: u32,
    /// What the sections so far are made of.
    pub(crate) sections_composition: Composition,
    /// Each packet's reader and writer sections, laid out for streaming
    /// ([`chunked`]), kept on the host until the capture ends: they are stored
    /// with the unit's stream, in one region (`Session::store_stream`).
    ///
    /// [`chunked`]: super::chunked
    pub(crate) pending_sections: Vec<Vec<[u32; 8]>>,
    /// Where each `PAIR_CALL` sits in `stream`, in order: the `i`th names
    /// `pending_sections[2 i]` and `[2 i + 1]`, its offsets filled in when they
    /// are stored.
    pub(crate) pair_calls: Vec<usize>,
    /// The unit's entries, in order, generations and barrier targets relative.
    pub(crate) stream: Vec<[u32; 8]>,
    /// The resident's last generation when the capture began: the stream's
    /// generations are counted from it.
    pub(crate) generation_base: u32,
    /// What the stream has set each role's descriptor to so far.
    pub(crate) descriptors: [Option<[u32; DESCRIPTOR_WORDS]>; 3],
    /// Program-cache holds for the trace, one per hold: the cache's
    /// generation when taken ([`crate::program_cache::ProgramCache::generation`])
    /// and the address.
    pub(crate) held_programs: Vec<(u64, u64)>,
    /// Entries after the last op's: the wait of a unit that sat the last ops out.
    pub(crate) closing: u32,
    /// Entries in each reader and writer section stored for the stream's
    /// `PAIR_CALL`s, chunk padding included: reader, then writer, per packet.
    pub(crate) sections: Vec<u32>,
    /// The entries a development probe put at the front of `stream`
    /// (`Session`'s `ProbeBackground`); 0 without one.
    pub(crate) probe_entries: usize,
    /// Each program-cache hold's address and the op that took it (`OpRecord::label` and
    /// `what`), for the space report (`Session`'s `probe_space_report`).
    pub(crate) program_owners: Vec<(u64, &'static str, &'static str)>,
    /// Program segments begun on the unit: 0 while every program the capture names fits its
    /// cache together (each protected from when it is taken until the capture ends, all restored
    /// before a replay). Where the capture's own programs fill the cache, the capture begins a
    /// segment instead of refusing (`Session`'s `segment_break`): the programs it holds become
    /// evictable, and from there on a program the stream runs that a replay will not have left
    /// in the cache at that point is copied back by a `READ` in the stream itself
    /// ([`PROGRAM_STORE`]), between the kernels that ran what it replaces and the first that
    /// runs it.
    pub(crate) program_segments: u32,
    /// From the first segment on: what a replay will have put in the unit's cache by this point
    /// of the stream (the restore before it, then each copy in it), by address: the program's
    /// end and hash. Only a replay's own writes change it.
    pub(crate) live_programs: std::collections::BTreeMap<u64, (u64, u64)>,
    /// The programs of the first segment, address, words and hash: what a replay restores before
    /// it begins (`UnitTrace::programs`).
    pub(crate) start_programs: Vec<(u64, std::sync::Arc<[u32]>, u64)>,
    /// Every program a copy in the stream puts back, once each: address, words and hash. A copy's
    /// `READ` names its index here until the program store is laid out.
    pub(crate) stream_programs: Vec<(u64, std::sync::Arc<[u32]>, u64)>,
    /// [`UnitCapture::stream_programs`]'s index of each `(address, hash)`.
    pub(crate) stream_index: std::collections::HashMap<(u64, u64), u32>,
}

/// The channel word of a program copy's `READ` in a segmented trace's stream until the trace
/// is stored ([`UnitCapture::program_segments`]): its offset word is then the index of the
/// program in [`UnitCapture::stream_programs`], and storing fills in the program store's channel
/// and offset. No channel is this one, so nothing that reads the captured stream (the barrier
/// analysis, the residency plan, the profile's byte counts) takes it for a tensor's.
pub(crate) const PROGRAM_STORE: u32 = u32::MAX;

/// Does a record of `op` move rows or a block that an index on the card chooses? The host's
/// expansion reads every index as 0: how much such a record moves is known (a scatter's as if no
/// index repeats), and where is not.
pub(crate) fn placed_by_index(op: u32) -> bool {
    matches!(
        op,
        record::SELECT_ROWS | record::SCATTER_ROWS | record::GATHER_INDEXED
    )
}

/// Is `e` a program copy's `READ` a segmented capture put in its stream, not yet stored?
pub(crate) fn is_program_copy(e: &[u32; 8]) -> bool {
    e[0] == op::READ && e[1] == PROGRAM_STORE
}

impl UnitCapture {
    /// Entries setting role `thread`'s descriptor to `d`, where the stream has not
    /// already: all but the program's address and length, which each `KERNEL` entry
    /// writes itself.
    ///
    /// A descriptor's words are written in runs of consecutive addresses
    /// (`record::POKE_RUN`), not one `op::POKE` each: a run costs the mover one record
    /// and one fence instead of one entry and one fence a word, and the prologue of a
    /// trace was 51 `POKE`s, 7.2 us of every replay
    /// (`docs/learnings/performance-log.md`, "Trace replay"). The words the program's
    /// address and length divide the runs, as the live handshake words
    /// (`generation`, `ack`) do; a run of one word stays a `POKE`, which is the
    /// smaller of the two.
    pub(crate) fn poke_descriptor(&mut self, thread: usize, d: &mailbox::Descriptor) {
        let mb = Mailbox::of(thread as u32);
        // Address order, which `Descriptor::writes` is not in, so a run is consecutive
        // entries of this array.
        let mut words = d.writes(mb);
        words.sort_unstable_by_key(|&(at, _)| at);
        let ours = |at: u64| at != mb.program_len() && at != mb.program_addr();
        let have = self.descriptors[thread];
        let values = words.map(|(_, v)| v);
        let mut k = 0;
        while k < words.len() {
            if !ours(words[k].0) {
                k += 1;
                continue;
            }
            // The longest run of consecutive words this record can carry.
            let mut end = k + 1;
            while end < words.len()
                && ours(words[end].0)
                && words[end].0 == words[end - 1].0 + 4
                && end - k < record::POKE_RUN_MAX
            {
                end += 1;
            }
            if have.is_none_or(|h| h[k..end] != values[k..end]) {
                let at = words[k].0 as u32;
                if end - k == 1 {
                    self.stream.push([op::POKE, at, values[k], 0, 0, 0, 0, 0]);
                } else {
                    self.stream
                        .extend_from_slice(&record::poke_run(at, &values[k..end]));
                }
            }
            k = end;
        }
        self.descriptors[thread] = Some(values);
    }
}

/// An op failed part-way through being captured: the first failure's message, tagged with
/// what a retry could change ([`TraceError::ProgramsScattered`],
/// [`TraceError::ProgramsCrowded`], or neither).
///
/// [`TraceError::ProgramsScattered`]: super::TraceError::ProgramsScattered
/// [`TraceError::ProgramsCrowded`]: super::TraceError::ProgramsCrowded
#[derive(Clone, Debug)]
pub(crate) enum CaptureFailure {
    /// Any other failure, with the op and error that made it.
    Other(String),
    /// The op's programs were refused for scattered room.
    Scattered(String),
    /// The op's programs were refused because the capture's own fill a unit.
    Crowded(String),
}

/// A capture in progress.
pub(crate) struct Capture {
    /// The session's epoch ([`TraceError::Stale`]) when it began.
    ///
    /// [`TraceError::Stale`]: super::TraceError::Stale
    pub(crate) epoch: u64,
    /// Which of the session's captures it is (each begun one a new number): what its own
    /// constants are kept under (`Session::zero_row`).
    pub(crate) serial: u64,
    /// The session's barrier count when it began.
    pub(crate) barriers_base: u32,
    /// Arrivals at the barriers captured: each barrier's units, the ones its op ran on.
    pub(crate) barriers: u32,
    /// The barriers captured, one an op that ended in one.
    pub(crate) barrier_ops: u32,
    pub(crate) units: Vec<UnitCapture>,
    /// Frees during the capture, deferred to the trace's release.
    pub(crate) freed: Vec<Slots>,
    pub(crate) ops: Vec<OpRecord>,
    /// An op failed part-way through being captured: the first, named, with its error.
    pub(crate) failed: Option<CaptureFailure>,
    /// What measuring inside it did ([`crate::startup::Measured`]).
    pub(crate) measured: crate::startup::Measured,
    /// The last weight-streaming product's barrier target (relative, as every captured target
    /// is) and each unit's stream length after it: a unit whose stream has not grown since ran
    /// nothing after it, so a list appended to it runs as soon as the product is done
    /// (`Session::matmul_dram`'s weight prefetch).
    pub(crate) weight_anchor: Option<(u32, Vec<usize>)>,
    /// The units that product ran on: the rest are where the next one's weights stream.
    pub(crate) weight_units: usize,
    /// Each unit's own anchor (`Session::set_prefetch_anchor`): the barrier target (relative)
    /// of the last weight-streaming product the unit took part in -- its stream grew in it --
    /// and its stream length after it, or after the first such product for a unit that has
    /// taken part in none. Indexed by unit; empty before the first.
    pub(crate) unit_anchors: Vec<Option<(u32, usize)>>,
    /// Tensors the capture wrote in place (`Session::drop_twin`'s writers): a product whose `B`
    /// is one of them, or was allocated in the capture, reads no `B` ahead of its own op.
    pub(crate) written: Vec<crate::tensor::Slots>,
    /// Where the persistent region begins, if the capture keeps one (`Session::set_l1_region`):
    /// every op it holds planned below it ([`crate::l1::arena`]).
    pub(crate) region_base: Option<u64>,
    /// The residency plan it applies (`Session::begin_trace_planned`), while it does.
    pub(crate) applied: Option<std::sync::Arc<crate::residency::Applied>>,
    /// Why the plan stopped applying, if it did: the capture is then refused.
    pub(crate) plan_mismatch: Option<String>,
    /// Whether it began planned: it ends verified against its plan, or refused.
    pub(crate) planned: bool,
    /// Whether it is a residency plan pass (`Session::begin_trace_plan_pass`): it ends by planning
    /// the next planned capture.
    pub(crate) plan_pass: bool,
    /// The key its plan is cached under (`Session::begin_trace_planned_as`,
    /// `Session::begin_trace_cached`): kept there if the capture is its plan's, forgotten if not.
    pub(crate) plan_key: Option<u64>,
    /// A plan pass whose trace is wanted only if it plans nothing (`Session::begin_trace_planning`):
    /// where it makes a plan, its capture is neither analysed nor stored.
    pub(crate) discard_if_planned: bool,
    /// While it applies a plan: its tensors' GDDR slots so far, grown as it allocates.
    pub(crate) index: crate::residency::Index,
    /// Whether its own tensors' freed slots go to later allocations of it
    /// (`Session::set_capture_reuse`, `docs/guide/l1-residency.md`).
    pub(crate) reuse: bool,
    /// The tensors it freed into its pool, in order: its own, never given back by the trace (their
    /// slots are in `pool`, or another of its tensors').
    pub(crate) pooled: Vec<Slots>,
    /// What its pool held when it ended (`DramAlloc::take_pool`): the trace's to give back.
    pub(crate) pool: crate::tensor::Pooled,
    /// Whether it began while another was paused (`Session::paused`): it shares nothing.
    pub(crate) within: bool,
}

impl Capture {
    /// Move unit `u`'s entries `block` of its stream to start at `to`, earlier (`to <=
    /// block.start`: the entries from `to` move up behind it) or later (`to >= block.end`, `to`
    /// counted before the move: the block ends where `to` was, the entries between move down).
    /// Every op's range on `u` and every `PAIR_CALL`'s position follow their entries; a range
    /// that held the block keeps the rest of its entries, which are contiguous again. The block
    /// is no op's own afterwards: a prefetch moved to before the ops it runs under, or the
    /// probe's background moved after them. The one place inside an op a block may move to is
    /// just before the op's last entry, `u`'s arrival at its barrier
    /// (`Session::set_read_ahead_early`): that op's range then holds the block.
    pub(crate) fn move_block(&mut self, u: usize, block: std::ops::Range<usize>, to: usize) {
        let len = block.len();
        assert!(
            to <= block.start || to >= block.end,
            "a block moves out of its own place"
        );
        if len == 0 || to == block.start || to == block.end {
            return;
        }
        let stream = &self.units[u].stream;
        debug_assert!(
            self.ops.iter().all(|rec| {
                let r = &rec.entries[u];
                !(r.start < to && to < r.end)
                    || (to < block.start && to + 1 == r.end && stream[to][0] == op::BARRIER)
            }),
            "a block moves to the middle of an op"
        );
        let earlier = to < block.start;
        // Where the entry at `i` goes.
        let at = |i: usize| -> usize {
            if block.contains(&i) {
                i - block.start + if earlier { to } else { to - len }
            } else if earlier && (to..block.start).contains(&i) {
                i + len
            } else if !earlier && (block.end..to).contains(&i) {
                i - len
            } else {
                i
            }
        };
        let uc = &mut self.units[u];
        for p in uc.pair_calls.iter_mut() {
            *p = at(*p);
        }
        if earlier {
            uc.stream[to..block.end].rotate_right(len);
        } else {
            uc.stream[block.start..to].rotate_left(len);
        }
        for op in &mut self.ops {
            let r = &mut op.entries[u];
            if r.start >= r.end {
                continue;
            }
            // Moved to before the op's arrival: it holds the block now.
            if earlier && r.start < to && to < r.end {
                *r = r.start..r.end + len;
                continue;
            }
            let holds = r.start <= block.start && r.end >= block.end;
            debug_assert!(
                holds || r.end <= block.start || r.start >= block.end,
                "an op's range cuts the block"
            );
            // The range's own entries, the block's left out where it held them.
            let (first, last) = match holds {
                true if r.start == block.start && r.end == block.end => {
                    *r = 0..0;
                    continue;
                }
                true if r.start == block.start => (block.end, r.end - 1),
                true if r.end == block.end => (r.start, block.start - 1),
                _ => (r.start, r.end - 1),
            };
            let (a, b) = (at(first), at(last));
            debug_assert!(b >= a && b - a + 1 == (r.len() - if holds { len } else { 0 }));
            *r = a..b + 1;
        }
        // Lists read ahead follow their entries; none holds a block that moves.
        for (v, r) in self.ops.iter_mut().flat_map(|op| op.ahead.iter_mut()) {
            if *v != u || r.start >= r.end {
                continue;
            }
            let (a, b) = (at(r.start), at(r.end - 1));
            debug_assert!(
                b >= a && b - a + 1 == r.len(),
                "a block moves out of a list read ahead"
            );
            *r = a..b + 1;
        }
    }
}

/// A unit's `PAIR_CALL`s by stream position, searched by halves: each call's index among the
/// unit's (the first at a position, as a scan finds it), and the entries of the sections of the
/// calls up to each. A scan of every call for each one looked up grew with the square of a unit's
/// calls.
pub(crate) struct CallIndex {
    /// `(position, index)`, by position.
    calls: Vec<(usize, usize)>,
    /// `before[i]`: the entries of the first `i` calls' sections.
    before: Vec<u64>,
}

impl CallIndex {
    pub(crate) fn of(uc: &UnitCapture) -> Self {
        let mut calls: Vec<(usize, usize)> = uc
            .pair_calls
            .iter()
            .enumerate()
            .map(|(p, &at)| (at, p))
            .collect();
        calls.sort_unstable();
        calls.dedup_by_key(|&mut (at, _)| at);
        let mut before = Vec::with_capacity(calls.len() + 1);
        let mut sum = 0u64;
        before.push(0);
        for &(_, p) in &calls {
            let entries = |i: usize| uc.sections.get(i).copied().map_or(0, u64::from);
            sum += entries(2 * p) + entries(2 * p + 1);
            before.push(sum);
        }
        CallIndex { calls, before }
    }

    /// The index of the call at stream position `at`, if one is there.
    pub(crate) fn get(&self, at: usize) -> Option<usize> {
        self.calls
            .binary_search_by_key(&at, |&(a, _)| a)
            .ok()
            .map(|i| self.calls[i].1)
    }

    /// The entries of the sections of the calls in `r`.
    pub(crate) fn sections_in(&self, r: &std::ops::Range<usize>) -> u64 {
        let first = self.calls.partition_point(|&(at, _)| at < r.start);
        let end = self.calls.partition_point(|&(at, _)| at < r.end);
        self.before[end.max(first)] - self.before[first]
    }
}
