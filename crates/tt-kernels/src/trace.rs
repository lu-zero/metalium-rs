//! Traces: a stretch of device ops captured once and replayed without the host
//! (`isa-coverage.md` X4d; tt-metal's `BeginTraceCapture`/`ReplayTrace`
//! the model).
//!
//! `Session::begin_trace` ... `Session::end_trace` around any ops captures what
//! the session enqueued on every unit -- and runs it, so the capture is also
//! the first run. `Session::replay` runs it again: one list per unit, a single
//! `CALL` entry (`tt_isa::dm::op::CALL`), and each data mover streams the
//! captured entries from GDDR. Between replays, `Session::write` puts new
//! values into the tensors the trace reads (an inference's input), and the
//! tensors it wrote hold the results.
//!
//! What a replay cannot change, the capture makes position-independent: each
//! kernel's generation and each barrier's target are offsets the `CALL`
//! supplies; the roles' descriptors are `POKE` entries in the stream, since
//! the host writes none during a replay; and the semaphore setups the host ran
//! between kernels are kernels of their own in it.
//!
//! And what tt-metal leaves to its users is enforced here (each a
//! [`TraceError`], never a silent corruption):
//!
//! * a trace holds every allocation that existed when its capture ended: a
//!   free of one is deferred until the trace is released, so nothing else
//!   lands in slots it reads or writes. (Precise without tracking each op's
//!   tensors: frees during the capture are deferred too, so anything
//!   allocated after it lies in what was free then -- [`FreeSnapshot`].)
//! * the programs its kernels name stay in the program cache while it lives, or, where they
//!   do not fit a unit's cache together, are copied back into it by the unit's B mover inside
//!   the stream, after the kernels that ran what they replace (a program segment,
//!   [`UnitCapture::program_segments`]);
//! * a tile reset or a mover restart since the capture makes it
//!   [`TraceError::Stale`];
//! * a download, a [`Session::write`] or a host-run kernel during a capture is
//!   [`TraceError::HostTransfer`]: a replay cannot repeat host work between
//!   device ops. (An upload is allowed: a constant, which the replay reads
//!   where the capture left it.)
//! * the tile state the host keeps track of -- descriptors, semaphores -- is
//!   forgotten at a capture's start, so the capture records everything its
//!   kernels need, and after a replay, so nothing queued later trusts it.
//!
//! The capture keeps each op's record ([`OpRecord`]) beside the words: the
//! seam for optimizing a captured graph later (X4e).
//!
//! [`Session::write`]: crate::session::Session::write
//! [`FreeSnapshot`]: crate::tensor::FreeSnapshot

use tt_isa::dm::{self, op, record};

use tt_isa::mailbox::{self, role::Mailbox, DESCRIPTOR_WORDS};

use crate::tensor::{FreeSnapshot, Placement};

/// Why a trace operation was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TraceError {
    /// A capture is already open.
    Capturing,
    /// No capture is open.
    NotCapturing,
    /// No trace by this id (never made, or released).
    Unknown(u64),
    /// The tiles have been reset or a mover restarted since the capture: the
    /// programs, descriptors and counters it was made against are gone.
    Stale,
    /// [`TraceError::Stale`] at the end of a capture, because an op failed on the card meanwhile and
    /// its recovery reset tiles (why it failed): nothing was kept, and every trace captured before
    /// the failure is stale too.
    Lost(String),
    /// A host transfer during the capture -- `what` -- which a replay could
    /// not repeat.
    HostTransfer(&'static str),
    /// Traces queue on the movers: the session must be batching
    /// (`Session::set_batching`).
    NotBatching,
    /// A kernel whose programs the program cache does not admit: the host
    /// stages those itself, which a replay cannot.
    NotResident,
    /// A capture with nothing in it.
    Empty,
    /// A planned capture that is not its plan's (`Session::begin_trace_planned`): why. Nothing
    /// was kept; what its run wrote to the state is the plain trace's to restore.
    Planned(String),
    /// A list's programs did not fit a unit's program cache, though its bytes did: the capture's
    /// own programs lay scattered where other traces' had been (`why`). Nothing was kept; taken
    /// again after `Session::clear_unprotected_programs`, its programs pack from
    /// the cache's base.
    ProgramsScattered(String),
    /// A list's programs did not fit a unit's program cache because the capture's own programs
    /// there fill it (`why`). Nothing was kept; taken again with `Session::set_spread_capture`
    /// on, the ops between products put their programs on other units.
    ProgramsCrowded(String),
    /// Tensors that outlive the capture lie in other traces' scratch, which those traces' replays write
    /// (`Session::set_scratch_sharing`; how many). Nothing was kept; the next capture keeps them out of it.
    Outlived(usize),
    /// A joined op whose parts race (`crate::barriers::check_parts`): a part reads or writes, on
    /// one unit, what another part wrote on another, with no barrier between them (why). Nothing
    /// was kept.
    UnorderedParts(String),
    /// Captured op `op` (`label`, `what`) planned L1 up to `top` (0: its layout was not planned
    /// while captured, so its need is unknown), past the persistent region's base `base`
    /// (`Session::set_l1_region`).
    IntoRegion {
        op: usize,
        label: &'static str,
        what: &'static str,
        top: u64,
        base: u64,
    },
}

/// Why a capture that ends keeps nothing, if it does: an op that `failed` in it, and whether the
/// session's epoch moved since it began (`stale`) with, where a failure on the card moved it, that
/// failure (`lost`). The failure is told before what it led to: a stale capture that named neither
/// sent its reader after the resets instead (`1798240502`).
pub(crate) fn refusal(
    stale: bool,
    lost: Option<String>,
    failed: Option<String>,
    [scattered, crowded]: [bool; 2],
) -> Option<crate::tensor::TensorError> {
    let why = match (failed, lost) {
        (Some(failed), Some(lost)) if stale && !failed.contains(&lost) => {
            Some(format!("{failed}; on the card: {lost}"))
        }
        (failed, lost) => failed.or(lost.filter(|_| stale)),
    };
    let error = match why {
        None if !stale => return None,
        None => TraceError::Stale,
        Some(why) if stale => TraceError::Lost(why),
        Some(why) if scattered => TraceError::ProgramsScattered(format!(
            "an op failed during the trace capture ({why}): nothing was kept; taken again once \
             other traces' programs are evicted (`Session::clear_unprotected_programs`), its \
             programs pack"
        )),
        Some(why) if crowded => TraceError::ProgramsCrowded(format!(
            "an op failed during the trace capture ({why}): nothing was kept; taken again with its \
             small ops dealt from other units (`Session::set_spread_capture`), its programs may fit"
        )),
        Some(why) => {
            return Some(crate::tensor::TensorError::Shape(format!(
                "an op failed during the trace capture ({why}): nothing was kept"
            )))
        }
    };
    Some(error.into())
}

impl core::fmt::Display for TraceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            TraceError::Capturing => write!(f, "a trace capture is already open"),
            TraceError::NotCapturing => write!(f, "no trace capture is open"),
            TraceError::Unknown(id) => write!(f, "no trace {id}: never made, or released"),
            TraceError::Stale => write!(
                f,
                "the trace is stale: a tile was reset or a data mover restarted since it was \
                 captured, so the programs and counters it names are gone; capture it again"
            ),
            TraceError::Lost(why) => write!(
                f,
                "an op failed on the card during the trace capture ({why}): nothing was kept, and \
                 its recovery made every trace captured before it stale; capture them again"
            ),
            TraceError::HostTransfer(what) => write!(
                f,
                "a {what} during a trace capture: a replay runs device work only and could \
                 not repeat it; end the capture before reading results"
            ),
            TraceError::NotBatching => write!(
                f,
                "traces run from the data movers' queues: turn batching on (Session::set_batching)"
            ),
            TraceError::NotResident => write!(
                f,
                "a kernel too large for the program cache: the host stages it itself, which \
                 a replay cannot do"
            ),
            TraceError::Empty => write!(f, "the capture ran no device work"),
            TraceError::Planned(why) => write!(f, "the planned capture is not its plan's: {why}"),
            TraceError::ProgramsScattered(why) | TraceError::ProgramsCrowded(why) => {
                f.write_str(why)
            }
            TraceError::Outlived(n) => write!(
                f,
                "{n} tensors that outlive the capture lie in other traces' scratch: nothing was kept; \
                 taken again, they are kept out of it"
            ),
            TraceError::UnorderedParts(why) => {
                write!(f, "a joined op's parts are not ordered: {why}")
            }
            TraceError::IntoRegion {
                op,
                label,
                what,
                top,
                base,
            } => match top {
                0 => write!(
                    f,
                    "captured op {op} ({label}, {what}) did not plan its L1 layout while captured, \
                     so whether it stays below the persistent region at {base:#x} is unknown"
                ),
                _ => write!(
                    f,
                    "captured op {op} ({label}, {what}) plans L1 up to {top:#x}, into the \
                     persistent region at {base:#x}"
                ),
            },
        }
    }
}

/// A trace, by number.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct TraceId(pub(crate) u64);

impl TraceId {
    /// The number, as the profile mode reports traces by it (`crate::profile_mode`).
    pub fn raw(self) -> u64 {
        self.0
    }

    /// The trace of number `raw`, as a snapshot names it (`Session::put_snapshot`).
    #[doc(hidden)]
    pub fn from_raw(raw: u64) -> Self {
        TraceId(raw)
    }
}

/// What one captured op was: the graph a later pass can optimize over.
#[derive(Clone, Debug)]
pub struct OpRecord {
    /// Its first list's name (`tensor::stats`).
    pub what: &'static str,
    /// The caller's name for it when it was queued ([`Session::set_op_label`]);
    /// empty if none was set.
    ///
    /// [`Session::set_op_label`]: crate::session::Session::set_op_label
    pub label: &'static str,
    /// The model code's section it was queued in ([`Session::set_op_section`]: a
    /// `burn_tt::profile::section` scope, `"attn.qkv"`), its first op's where `prune` merged ops
    /// from several; empty where none was open.
    ///
    /// [`Session::set_op_section`]: crate::session::Session::set_op_section
    pub section: &'static str,
    /// Of the ops merged into it (`crate::barriers::prune`), how many came from a section other
    /// than the one before them: how often one op crosses a section boundary.
    pub sections_crossed: u32,
    /// Per unit, the range of that unit's stream its lists took.
    pub entries: Vec<core::ops::Range<usize>>,
    /// Whether a barrier followed it, on the units it ran on.
    pub barrier: bool,
    /// The events it could stamp in the profile mode on its busiest unit, at most:
    /// `[Detail::Ops, Detail::Full, Detail::Pipeline, Detail::Release]` (`crate::profile_mode`),
    /// indexed by the detail. Set when the trace is stored.
    pub stamps: [u32; crate::profile_mode::DETAILS],
    /// The units whose own stamps for it would outrun a window by themselves, by detail as
    /// [`TraceOp::stamps`]: where a profiled replay times it whole, by its barriers.
    pub stamps_over: [u32; crate::profile_mode::DETAILS],
    /// What it moves through GDDR on all its units. Counted when the trace is stored, in the
    /// profile mode only; zero otherwise.
    pub bytes: crate::profile_mode::OpBytes,
    /// Lists that read its operands ahead of it, (unit, range of that unit's stream): an idle
    /// unit's `PREFETCH` list, inside `entries`, and a busy unit's `BUSY_PREFETCH` list, moved
    /// out of them to before the ops it runs under. Their bytes are counted as the op's
    /// (`OpBytes::ahead`).
    pub ahead: Vec<(usize, core::ops::Range<usize>)>,
    /// What `bytes` is made of, unit by unit: (unit, what its entries and its lists read ahead
    /// move), for each unit that moves anything; they sum to `bytes`. Counted with `bytes`.
    pub unit_bytes: Vec<(u16, crate::profile_mode::OpBytes)>,
    /// For each idle unit's `PREFETCH` list in `ahead`, (unit, the barrier target it waits for,
    /// relative to the capture's first): the product it is anchored at
    /// (`Session::set_prefetch_anchor`).
    pub ahead_waits: Vec<(usize, u32)>,
    /// The highest `DATA` address its L1 plans reached ([`crate::l1::take_planned_top`]): what it
    /// needs of a unit's arena. Zero where its layout was not planned while it was captured.
    pub l1_top: u64,
    /// The lowest arena end at which it is laid out as it is ([`crate::l1::Planned::need`]): what
    /// a smaller arena must still hold. Below `l1_top` where a plan left room on purpose (a
    /// product's `B` ring against the arena's end); above it where a choice sized from the arena
    /// tested more than it runs (a product's block width, probed with `A` unpacked). Zero where
    /// nothing was planned.
    pub l1_need: u64,
    /// A hash of how its lists were laid out before a planned capture rewrote them: each unit's
    /// steps, their kinds and entry counts. A planned capture's ops must have their plan pass's
    /// (`crate::residency::Applied`).
    pub shape: u64,
    /// How many of the capture's tensors were allocated when it was queued
    /// (`DramAlloc::logged`): the ones its lists can name. Where a capture reuses its tensors'
    /// GDDR (`Session::set_capture_reuse`), an address is the latest of these that holds it
    /// (`crate::residency::Index`).
    pub allocs: usize,
    /// Per unit that ran a share of it: `[ops whose writes on that unit the next op does not
    /// touch, ops]`, over the ops merged into it (`crate::barriers::prune`). What a writer's drain
    /// could leave the critical path (F3, `crate::barriers::Analysis::unread`). Set as the capture
    /// ends, in the profile mode only; empty otherwise.
    pub writes_unread: Vec<(u16, [u16; 2])>,
    /// What it is: a tile op's description or an opaque op's tensors (the L2 graph's node,
    /// [`crate::graph`]). Every captured op has one: its submission takes it.
    pub desc: std::sync::Arc<crate::graph::OpDesc>,
    /// What it adds to the trace's programs, and the arithmetic its products do ([`OpCost`]).
    pub cost: OpCost,
    /// The programs it was the first to place on some unit, by hash, in the profile mode only.
    pub programs: Vec<u64>,
    /// The GDDR bytes it reads, and those it writes, each byte once however often it is moved:
    /// `bytes` over these is how many times over it goes. Counted with `bytes`.
    pub distinct: [u64; 2],
    /// How its reads go back to the same memory. Counted with `bytes`.
    pub reuse: crate::profile_mode::Reuse,
    /// Its GDDR bytes by who wrote them and who reads them after. Counted with `bytes`.
    pub traffic: crate::profile_mode::traffic::Traffic,
    /// The ops whose values it reads. Counted with `bytes`.
    pub made_by: Vec<crate::profile_mode::pairs::MadeBy>,
    /// How its products were cut into work. Recorded while `bytes` is counted.
    pub products: Vec<crate::tensor::ProductPlan>,
}

/// What one captured op adds to its trace's program caches, and the arithmetic of the products it
/// builds: for a plan of a model's traces (`tt-dummy`), counted as the op is queued.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpCost {
    /// Programs it placed that the capture had not met on that unit before, summed over units,
    /// and on the unit where it placed the most; with their bytes (as cached, whole 16 bytes).
    pub programs: u32,
    pub programs_busiest: u32,
    pub program_bytes: u64,
    pub program_bytes_busiest: u64,
    /// Floating-point operations of the products it builds, `2 m k n` each (a product's padding
    /// to whole tiles not counted). Zero for an op that builds none, and for the product paths
    /// that do not report theirs (`Session::note_flops`).
    pub flops: u64,
    /// `flops`, each product's times the fidelity phases it runs: what the matrix unit's time is
    /// held against (a phase is one pass over the same operands). An SFPU op's are not in it.
    pub flop_phases: u64,
    /// Of `flops`, those on the SFPU (`Session::note_flops` without a fidelity): F32 products
    /// summed on the vector unit, at a small fraction of the matrix unit's rate.
    pub sfpu_flops: u64,
}

impl OpCost {
    /// Add `o`, an op merged into this one: sums, the busiest of the two.
    pub fn add(&mut self, o: &OpCost) {
        self.programs += o.programs;
        self.programs_busiest = self.programs_busiest.max(o.programs_busiest);
        self.program_bytes += o.program_bytes;
        self.program_bytes_busiest = self.program_bytes_busiest.max(o.program_bytes_busiest);
        self.flops += o.flops;
        self.flop_phases += o.flop_phases;
        self.sfpu_flops += o.sfpu_flops;
    }
}

/// What a stored stream is made of: how many entries it holds, how many of those
/// are chunk padding, and how many records or entries there are of each op word.
/// Counted as the stream is laid out for GDDR (nothing keeps the words on the
/// host), so a size change can be seen entry by entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Composition {
    /// Entries stored, padding included.
    pub entries: u32,
    /// `WAIT`s [`chunked`] added so no record crosses a chunk.
    pub padding: u32,
    /// Records (or single entries) by op word, padding not counted.
    pub heads: std::collections::BTreeMap<u32, u32>,
}

impl Composition {
    /// The stream `entries` as [`chunked`] lays it out into `laid` entries.
    pub(crate) fn of(entries: &[[u32; 8]], laid: usize) -> Self {
        let mut heads = std::collections::BTreeMap::new();
        // Small heads counted in place, the map filled once (a map entry a record was a
        // noticeable part of storing a whole model's traces).
        let mut small = [0u32; 256];
        let mut i = 0;
        while i < entries.len() {
            let head = entries[i][0];
            match small.get_mut(head as usize) {
                Some(n) => *n += 1,
                None => *heads.entry(head).or_insert(0) += 1,
            }
            i += dm::entry_span(entries[i]);
        }
        for (head, &n) in small.iter().enumerate().filter(|(_, &n)| n > 0) {
            heads.insert(head as u32, n);
        }
        Composition {
            entries: laid as u32,
            padding: (laid - entries.len()) as u32,
            heads,
        }
    }

    pub(crate) fn add(&mut self, other: &Composition) {
        self.entries += other.entries;
        self.padding += other.padding;
        for (&op, &n) in &other.heads {
            *self.heads.entry(op).or_insert(0) += n;
        }
    }
}

/// What a finished trace costs one unit: the two things that bound a trace
/// (the program cache, 240 KiB of L1, and the stream in GDDR) and what the
/// stream is made of. See [`crate::session::Session::trace_footprint`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UnitFootprint {
    /// The unit's stream and every section its `PAIR_CALL`s name, together.
    pub stream: Composition,
    /// Entries in the unit's own stream, padding included.
    pub top_level_entries: u32,
    /// Those of them after the last op's, no op's either: a unit that sat the last ops out waits for
    /// the trace's last barrier.
    pub closing_entries: u32,
    /// Those of them that are padding. A `PAIR_CALL`'s sections are padded as they are captured, so
    /// an op's counts hold theirs; these are no op's.
    pub top_level_padding: u32,
    /// GDDR bytes of the stream and the sections, as allocated (whole slots).
    pub gddr_bytes: u64,
    /// GDDR bytes of the copy of its programs a replay's B mover restores from, as allocated (whole
    /// slots; 0 with mover restores off, `Session::set_mover_restore`).
    pub program_store_bytes: u64,
    /// Distinct programs this trace holds in the unit's program cache, and their bytes.
    pub programs: u32,
    pub program_bytes: u64,
    /// Program copies in the unit's stream (a trace whose programs outgrow the unit's cache,
    /// `UnitCapture::program_segments`), and the bytes a replay copies by them: 0 for a trace
    /// whose programs fit.
    pub stream_restores: u32,
    pub stream_restore_bytes: u64,
    /// What the program store would hold were it keyed otherwise than by `(address, hash)`: its
    /// programs' bytes once each by `(hash, address % 64)` (a store offset keeps a program's
    /// 64-byte residue, so one stored copy serves every address with that residue), and once
    /// each by hash; and each distinct hash with its bytes, for the same count across units.
    pub store_by_residue_bytes: u64,
    pub store_by_hash_bytes: u64,
    pub store_hashes: Vec<(u64, u32)>,
    /// Bytes held in the cache by every trace on the unit, and the cache's size.
    pub cache_held_bytes: u64,
    pub cache_bytes: u64,
}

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

/// A capture in progress.
pub(crate) struct Capture {
    /// The session's epoch ([`TraceError::Stale`]) when it began.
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
    pub(crate) freed: Vec<Placement>,
    pub(crate) ops: Vec<OpRecord>,
    /// An op failed part-way through being captured: the first, named, with its error.
    pub(crate) failed: Option<String>,
    /// What measuring inside it did ([`crate::startup::Measured`]).
    pub(crate) measured: crate::startup::Measured,
    /// That op's programs were refused for scattered room ([`TraceError::ProgramsScattered`]).
    pub(crate) scattered: bool,
    /// That op's programs were refused because the capture's own fill a unit
    /// ([`TraceError::ProgramsCrowded`]).
    pub(crate) crowded: bool,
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
    pub(crate) written: Vec<crate::tensor::Placement>,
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
    pub(crate) pooled: Vec<Placement>,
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

/// One unit's share of a finished trace.
pub(crate) struct UnitTrace {
    /// Its stream in GDDR and its sections after it: one region where one fits on the unit's own
    /// channel, else pieces on any channel (`Session::place_pieces`; a stream cut between chunks,
    /// a section never cut). And each piece of the stream as a replay's `CALL` names it: the chip's
    /// channel index, the offset, the entry count. One `CALL` a list (B runs a `CALL` only as its
    /// list's one entry), each with the same generation and barrier bases.
    pub(crate) stream: Vec<Placement>,
    pub(crate) calls: Vec<[u32; 3]>,
    /// Generations a replay takes on the unit.
    pub(crate) generations: u32,
    /// As [`UnitCapture::held_programs`].
    pub(crate) held_programs: Vec<(u64, u64)>,
    /// Every program the stream names, once each: its address and words, which a replay puts
    /// back where another trace's took the room (`ProgramCache::restore`), and their hash.
    pub(crate) programs: Vec<(u64, std::sync::Arc<[u32]>, u64)>,
    /// The programs' words in GDDR, each once, at an offset whose 64-byte residue is its L1
    /// address's (a `READ` keeps the two equal), and for each of [`UnitTrace::programs`] the `READ`
    /// with which the B mover puts it back (`Session::restore_programs`). `None` and empty with
    /// mover restores off (`TT_MOVER_RESTORE=0`): the host writes them back instead.
    pub(crate) program_store: Vec<Placement>,
    pub(crate) restore_reads: Vec<[u32; 8]>,
    /// The program cache's generation and change count when the programs were last known
    /// resident, so a replay that finds them unchanged restores nothing.
    pub(crate) restored: Option<(u64, u64)>,
    /// A segmented trace's ([`UnitCapture::program_segments`]): every program its stream copies
    /// back, once each (address, words, hash), [`UnitTrace::programs`] holding only those of
    /// its first segment, which a replay restores before it begins. Empty for a trace whose
    /// programs fit.
    pub(crate) stream_programs: Vec<(u64, std::sync::Arc<[u32]>, u64)>,
    /// The stream's copies in the order it makes them, as indices of
    /// [`UnitTrace::stream_programs`]: what the host's cache model takes on after a replay is
    /// queued (`Session::replay`).
    pub(crate) stream_copies: Vec<u32>,
    /// The program segments its capture began ([`UnitCapture::program_segments`]).
    pub(crate) program_segments: u32,
    /// The program cache's edit count ([`crate::program_cache::ProgramCache::edits`]) after a
    /// segmented trace's last replay: a replay that still finds it begins where that one ended.
    pub(crate) walked: Option<u64>,
    /// What such a replay does, kept from the first that did: it need not be walked again
    /// (`Session::replay`). Released with the trace.
    pub(crate) settled: Option<SettledReplay>,
    /// What its replays did where another trace's left the cache, by where they found it, the
    /// latest few: a replay that finds the cache so again takes the same without a walk
    /// (`Session::restore_programs`). A server alternating prefills and decode steps finds it so
    /// from its second request on.
    pub(crate) transitions: Vec<TransitReplay>,
    /// As [`UnitCapture::sections`].
    pub(crate) sections: Vec<u32>,
    /// What the unit's stream and its sections are made of, and their GDDR bytes.
    pub(crate) composition: Composition,
    pub(crate) top_level_entries: u32,
    pub(crate) top_level_padding: u32,
    pub(crate) closing_entries: u32,
    pub(crate) gddr_bytes: u64,
    /// Its stream's `BARRIER` entries: `[arrivals, wait-only, the barriers both stand for]`.
    pub(crate) barriers: [u32; 3],
}

/// A segmented trace's replay on one unit, straight after its last one: the first segment's
/// programs its B mover copies back, and what the host records of the whole replay.
pub(crate) struct SettledReplay {
    pub(crate) reads: Vec<[u32; 8]>,
    pub(crate) records: crate::program_cache::Settled,
}

/// A replay on one unit from a cache another trace's left: the programs its B mover copies back,
/// and the cache it leaves ([`crate::program_cache::Transition`]).
pub(crate) struct TransitReplay {
    pub(crate) reads: Vec<[u32; 8]>,
    pub(crate) record: crate::program_cache::Transition,
}

/// How many [`UnitTrace::transitions`] a unit's trace keeps: one for each trace a replay may
/// follow, a few.
pub(crate) const TRANSITIONS: usize = 4;

/// A finished trace: see the module documentation.
pub(crate) struct Trace {
    pub(crate) epoch: u64,
    pub(crate) units: Vec<Option<UnitTrace>>,
    /// Arrivals a replay adds to the barrier counter ([`Capture::barriers`]).
    pub(crate) barriers: u32,
    /// GDDR's free space when the capture ended: whatever was not free, the
    /// trace holds.
    pub(crate) free_at_end: FreeSnapshot,
    /// Frees of what it holds, deferred to its release.
    pub(crate) freed: Vec<Placement>,
    /// Slots its capture's own tensors gave back and no tensor took again (`Capture::pool`), and those it
    /// took of other traces': its replays write them before reading them. Its release gives back what no
    /// other trace's scratch covers.
    pub(crate) scratch: crate::scratch::Ranges,
    /// The same, but another card may write or read them when it does: nobody else's, given back with it.
    pub(crate) exchanged: Vec<crate::scratch::Range>,
    /// [`Capture::within`].
    pub(crate) within: bool,
    pub(crate) ops: Vec<OpRecord>,
    /// Per unit, its barriers in stream order, for the profile mode's per-unit times; empty
    /// unless the trace was stored in the profile mode.
    pub(crate) unit_barriers: Vec<Vec<crate::profile_mode::UnitBarrier>>,
    /// A plan pass's capture that was not stored, its plan made (`Session::begin_trace_planning`):
    /// each unit's held programs, released with it. It holds what a trace holds until released,
    /// and is never replayed.
    pub(crate) unstored: Option<Vec<Vec<(u64, u64)>>>,
    /// Whether every unit that runs it has been ordered after the op that stored it ("store
    /// trace", queued on a few units): until then a unit's B mover may copy programs back from
    /// a program store not yet written (`Session::queue_replay`).
    pub(crate) store_landed: bool,
}

impl Trace {
    /// Must a free of `p` wait for this trace's release?
    pub(crate) fn holds(&self, p: &Placement) -> bool {
        !self.free_at_end.was_free(p)
    }
}

/// Lay a unit's entries out for streaming: a `WAIT` wherever a record would
/// otherwise cross a chunk of [`dm::TRACE_CHUNK_ENTRIES`], since the mover
/// runs a chunk at a time (`dm::op::CALL`).
pub(crate) fn chunked(entries: &[[u32; 8]]) -> Vec<[u32; 8]> {
    let chunk = dm::TRACE_CHUNK_ENTRIES as usize;
    let wait = [op::WAIT, 0, 0, 0, 0, 0, 0, 0];
    let mut out = Vec::with_capacity(entries.len() + entries.len() / chunk + 1);
    let mut i = 0;
    while i < entries.len() {
        let n = dm::entry_span(entries[i]);
        if out.len() % chunk + n > chunk {
            while out.len() % chunk != 0 {
                out.push(wait);
            }
        }
        out.extend_from_slice(&entries[i..i + n]);
        i += n;
    }
    out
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

/// How many entries [`chunked`] lays `entries` out in, without laying them out.
pub(crate) fn chunked_len(entries: &[[u32; 8]]) -> usize {
    let chunk = dm::TRACE_CHUNK_ENTRIES as usize;
    let mut laid = 0;
    let mut i = 0;
    while i < entries.len() {
        let n = dm::entry_span(entries[i]);
        if laid % chunk + n > chunk {
            laid = laid.next_multiple_of(chunk);
        }
        laid += n;
        i += n;
    }
    laid
}

/// Compress repeating B-mover sequences in `entries` into chunk-local `op::LOOP` blocks,
/// calling `on_verbatim(old_entry_idx, new_entry_idx)` for each item emitted unlooped.
/// Every emitted loop expands bit-for-bit to the original entries via `dm::expand_loop`.
fn compress_loops_with(
    entries: &[[u32; 8]],
    mut on_verbatim: impl FnMut(usize, usize),
) -> Vec<[u32; 8]> {
    // A bounded attention's body is two blocks, its halves in turn: 20 items of 44 entries on a unit
    // that reads three operands and credits three others, 32 of one entry on a unit that copies them.
    // A body fits a chunk with its header and a delta entry.
    const MAX_BODY_ITEMS: usize = 36;
    const MAX_BODY_ENTRIES: usize = 56;
    let max_deltas = dm::LOOP_DELTA_ENTRIES_MAX as usize * dm::LOOP_DELTAS_PER_ENTRY;
    let max_block = dm::TRACE_CHUNK_ENTRIES as usize;

    // Split into atomic items (single entries, records, or existing `op::LOOP` blocks).
    let mut items: Vec<(usize, usize)> = Vec::with_capacity(entries.len());
    let mut pos = 0;
    while pos < entries.len() {
        let span = dm::entry_span(entries[pos]).min(entries.len() - pos);
        items.push((pos, span));
        pos += span;
    }

    let is_gen_op = |w0: u32| matches!(w0, op::KERNEL | op::LAUNCH | op::KERNEL_WAIT);
    let item_ok = |item: (usize, usize)| {
        let w0 = entries[item.0][0];
        dm::Mover::B.permits(w0) && !dm::loop_forbidden_in_body(w0)
    };

    let mut out = Vec::with_capacity(entries.len());
    let mut under_skip = false;
    let mut idx = 0;
    while idx < items.len() {
        let (start0, span0) = items[idx];
        let op0 = entries[start0][0];
        if op0 == op::SKIP_IF {
            under_skip = true;
            on_verbatim(start0, out.len());
            out.extend_from_slice(&entries[start0..start0 + span0]);
            idx += 1;
            continue;
        }
        if op0 == op::CB {
            under_skip = false;
        }
        if under_skip || !item_ok((start0, span0)) {
            on_verbatim(start0, out.len());
            out.extend_from_slice(&entries[start0..start0 + span0]);
            idx += 1;
            continue;
        }

        // Best candidate: (saved, neg_body_len, reps, k, body_len, delta_entries, gen_step, deltas).
        #[allow(clippy::type_complexity)]
        let mut best: Option<(usize, usize, usize, usize, usize, u32, Vec<(u32, u32)>)> = None;
        let mut body_len = 0usize;
        for k in 1..=MAX_BODY_ITEMS {
            if idx + 2 * k > items.len() {
                break;
            }
            let last_item = items[idx + k - 1];
            if !item_ok(last_item) {
                break;
            }
            body_len += last_item.1;
            if body_len > MAX_BODY_ENTRIES {
                break;
            }
            let iter0_start = start0;
            let iter1_start = items[idx + k].0;
            // Item spans in iter 1 must match iter 0 exactly.
            let spans_match = (0..k).all(|j| items[idx + j].1 == items[idx + k + j].1);
            if !spans_match {
                continue;
            }
            let iter0 = &entries[iter0_start..iter0_start + body_len];
            let iter1 = &entries[iter1_start..iter1_start + body_len];
            // Word 0 cannot be stepped by a loop delta (including record continuation entries).
            if (0..body_len).any(|ei| iter0[ei][0] != iter1[ei][0]) {
                continue;
            }
            // Detect whether all top-level KERNEL/LAUNCH/KERNEL_WAIT items share one non-zero gen_step.
            let mut gen_step_opt: Option<u32> = None;
            let mut gen_ok = true;
            let mut rel_ei = 0usize;
            for j in 0..k {
                let w0 = iter0[rel_ei][0];
                if is_gen_op(w0) {
                    let dg = iter1[rel_ei][1].wrapping_sub(iter0[rel_ei][1]);
                    if dg == 0 {
                        gen_ok = false;
                        break;
                    }
                    match gen_step_opt {
                        None => gen_step_opt = Some(dg),
                        Some(prev) if prev != dg => {
                            gen_ok = false;
                            break;
                        }
                        Some(_) => {}
                    }
                }
                rel_ei += items[idx + j].1;
            }
            let gen_step = if gen_ok { gen_step_opt.unwrap_or(0) } else { 0 };

            // Collect per-(entry, word) deltas; `eff_steps` includes `gen_step` for matching.
            let mut eff_steps = [[0u32; 8]; MAX_BODY_ENTRIES];
            let mut deltas: Vec<(u32, u32)> = Vec::new();
            let mut too_many = false;
            rel_ei = 0;
            'collect: for j in 0..k {
                let span = items[idx + j].1;
                let top_gen = gen_step != 0 && is_gen_op(iter0[rel_ei][0]);
                for ei in rel_ei..rel_ei + span {
                    for wi in 1..8 {
                        let d = iter1[ei][wi].wrapping_sub(iter0[ei][wi]);
                        eff_steps[ei][wi] = d;
                        if d != 0 && !(top_gen && ei == rel_ei && wi == 1) {
                            if deltas.len() >= max_deltas {
                                too_many = true;
                                break 'collect;
                            }
                            deltas.push((dm::loop_delta_pos(ei as u32, wi as u32), d));
                        }
                    }
                }
                rel_ei += span;
            }
            if too_many {
                continue;
            }
            let delta_entries = deltas.len().div_ceil(dm::LOOP_DELTAS_PER_ENTRY);
            let total = 1 + delta_entries + body_len;
            if total > max_block {
                continue;
            }
            // Extend repetition count while every word matches its linear progression.
            let mut reps = 2usize;
            while reps < dm::record::MAX_EXTENT as usize && idx + (reps + 1) * k <= items.len() {
                let r_start = items[idx + reps * k].0;
                let ok_spans = (0..k).all(|j| items[idx + j].1 == items[idx + reps * k + j].1);
                if !ok_spans {
                    break;
                }
                let r_entries = &entries[r_start..r_start + body_len];
                let r_u32 = reps as u32;
                let mut matches = true;
                'chk: for ei in 0..body_len {
                    if r_entries[ei][0] != iter0[ei][0] {
                        matches = false;
                        break;
                    }
                    for wi in 1..8 {
                        let want =
                            iter0[ei][wi].wrapping_add(r_u32.wrapping_mul(eff_steps[ei][wi]));
                        if r_entries[ei][wi] != want {
                            matches = false;
                            break 'chk;
                        }
                    }
                }
                if !matches {
                    break;
                }
                reps += 1;
            }
            let flat = reps * body_len;
            if total + 16 > flat {
                continue;
            }
            let saved = flat - total;
            let better = match &best {
                None => true,
                Some((bs, _, br, bbl, _, _, _)) => {
                    (saved, usize::MAX - body_len, reps) > (*bs, usize::MAX - *bbl, *br)
                }
            };
            if better {
                best = Some((saved, k, reps, body_len, delta_entries, gen_step, deltas));
            }
        }

        if let Some((_, k, reps, body_len, delta_entries, gen_step, deltas)) = best {
            let block_start = out.len();
            out.push(dm::loop_header(
                reps as u32,
                body_len as u32,
                delta_entries as u32,
                gen_step,
            ));
            for chunk in deltas.chunks(dm::LOOP_DELTAS_PER_ENTRY) {
                let mut e = [0u32; 8];
                for (p, &(pos_word, step)) in chunk.iter().enumerate() {
                    e[2 * p] = pos_word;
                    e[2 * p + 1] = step;
                }
                out.push(e);
            }
            out.extend_from_slice(&entries[start0..start0 + body_len]);
            debug_assert!(
                dm::validate_loop(&out[block_start..]).is_ok(),
                "compressed loop failed dm::validate_loop"
            );
            idx += reps * k;
        } else {
            on_verbatim(start0, out.len());
            out.extend_from_slice(&entries[start0..start0 + span0]);
            idx += 1;
        }
    }
    out
}

/// Compress repeating B-mover sequences in `entries` into chunk-local `op::LOOP` blocks.
#[cfg(test)]
pub(crate) fn compress_loops(entries: &[[u32; 8]]) -> Vec<[u32; 8]> {
    compress_loops_with(entries, |_, _| {})
}

/// Compress repeating sequences in a unit capture's B-mover reader sections and top-level stream
/// into chunk-local `op::LOOP` blocks when doing so strictly reduces the number of 64-entry GDDR
/// chunks fetched, keeping `pair_calls`, `sections`, `PAIR_CALL[3]`, and `sections_composition`
/// consistent. NC's writer sections (odd indices) are left untouched.
pub(crate) fn compress_unit_capture(uc: &mut UnitCapture) {
    let chunk = dm::TRACE_CHUNK_ENTRIES as usize;
    let mut shrank_section = false;
    for p in 0..uc.pair_calls.len() {
        let sec_idx = 2 * p;
        let orig_len = uc.pending_sections[sec_idx].len();
        if orig_len <= chunk {
            continue;
        }
        let compressed = compress_loops_with(&uc.pending_sections[sec_idx], |_, _| {});
        if compressed.len() < orig_len {
            let rechunked = chunked(&compressed);
            if rechunked.len().div_ceil(chunk) < orig_len.div_ceil(chunk) {
                let new_len = rechunked.len() as u32;
                uc.pending_sections[sec_idx] = rechunked;
                uc.sections[sec_idx] = new_len;
                uc.stream[uc.pair_calls[p]][3] = new_len;
                shrank_section = true;
            }
        }
    }
    if shrank_section {
        let mut comp = Composition::default();
        for sec in &uc.pending_sections {
            comp.add(&Composition::of(sec, sec.len()));
        }
        uc.sections_composition = comp;
    }

    if uc.stream.len() <= chunk {
        return;
    }
    let mut pairs_sorted: Vec<(usize, usize)> = uc
        .pair_calls
        .iter()
        .enumerate()
        .map(|(p, &at)| (at, p))
        .collect();
    pairs_sorted.sort_unstable();
    let mut new_pair_calls = vec![0usize; uc.pair_calls.len()];
    let mut cursor = 0usize;
    let compressed_stream = compress_loops_with(&uc.stream, |old_pos, new_pos| {
        while cursor < pairs_sorted.len() && pairs_sorted[cursor].0 < old_pos {
            cursor += 1;
        }
        if cursor < pairs_sorted.len() && pairs_sorted[cursor].0 == old_pos {
            new_pair_calls[pairs_sorted[cursor].1] = new_pos;
            cursor += 1;
        }
    });
    if chunked_len(&compressed_stream).div_ceil(chunk) < chunked_len(&uc.stream).div_ceil(chunk) {
        uc.stream = compressed_stream;
        uc.pair_calls = new_pair_calls;
    }
}

/// Entries as their little-endian bytes into `out`, from its start (whole slices at once, not
/// a word at a time).
fn put_entries(out: &mut [u8], entries: &[[u32; 8]]) {
    let words = entries.as_flattened();
    let bytes = 4 * words.len();
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u32` has no padding or uninitialized bytes and `u8` has alignment 1;
        // on little-endian targets its in-memory bytes are its little-endian representation.
        let src = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), bytes) };
        out[..bytes].copy_from_slice(src);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (to, w) in out[..bytes].chunks_exact_mut(4).zip(words) {
            to.copy_from_slice(&w.to_le_bytes());
        }
    }
}

/// A unit's stored region, the bytes `Session::store_stream` writes to GDDR: its stream laid out
/// as [`chunked`] lays it, each `PAIR_CALL` given its two sections' channels and addresses (section
/// `k` at region offset `offsets[k]`, which `place` maps to a channel and an address: one region's
/// base, or the piece holding it), then each section at its offset, and zeros
/// everywhere else. `out` is the whole region. The same bytes as laying the stream out, filling the
/// calls in and copying a word at a time into a zeroed buffer, without a copy of the stream or a
/// second layout (the host's encoding was 24.8 s of a two-card Qwen4 build).
pub(crate) fn encode_region(
    uc: &UnitCapture,
    place: &dyn Fn(u64) -> (u32, u64),
    offsets: &[u64],
    out: &mut [u8],
) {
    const E: usize = dm::ENTRY_BYTES as usize;
    let chunk = dm::TRACE_CHUNK_ENTRIES as usize;
    let wait = [op::WAIT, 0, 0, 0, 0, 0, 0, 0];
    let stream = &uc.stream;
    // The calls in stream order (moving a block, `Capture::move_block`, may reorder them).
    let mut calls: Vec<(usize, usize)> = uc
        .pair_calls
        .iter()
        .enumerate()
        .map(|(k, &at)| (at, k))
        .collect();
    if !calls.is_sorted() {
        calls.sort_unstable();
    }
    let mut calls = calls.into_iter().peekable();
    // Single pass: `stream[run..i]` is laid from entry `run_at` on, unbroken by padding, and
    // any `PAIR_CALL` inside `[i, i + n)` is patched right after its run is copied into `out`.
    let (mut i, mut laid, mut run, mut run_at) = (0, 0, 0, 0);
    while i < stream.len() {
        let n = dm::entry_span(stream[i]);
        if laid % chunk + n > chunk {
            put_entries(&mut out[run_at * E..], &stream[run..i]);
            while laid % chunk != 0 {
                put_entries(&mut out[laid * E..], &[wait]);
                laid += 1;
            }
            (run, run_at) = (i, laid);
        }
        if calls.peek().is_some_and(|&(at, _)| at < i + n) {
            let end_i = (i + n).min(stream.len());
            put_entries(&mut out[run_at * E..], &stream[run..end_i]);
            while let Some(&(at, k)) = calls.peek().filter(|&&(at, _)| at < i + n) {
                let e = (laid + at - i) * E;
                let (read_ch, read_at) = place(offsets[2 * k]);
                let (write_ch, write_at) = place(offsets[2 * k + 1]);
                let fill = [
                    (1, read_ch),
                    (2, read_at as u32),
                    (4, write_ch),
                    (5, write_at as u32),
                ];
                for (w, v) in fill {
                    let word = e + 4 * w;
                    out[word..word + 4].copy_from_slice(&v.to_le_bytes());
                }
                calls.next();
            }
            (run, run_at) = (end_i, laid + (end_i - i));
        }
        laid += n;
        i += n;
    }
    put_entries(&mut out[run_at * E..], &stream[run..]);
    let mut end = laid * E;
    for (section, &at) in uc.pending_sections.iter().zip(offsets) {
        let at = at as usize;
        out[end..at].fill(0);
        put_entries(&mut out[at..], section);
        end = at + section.len() * E;
    }
    out[end..].fill(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A capture whose op failed on the card says so, not only that it is stale.
    #[test]
    fn a_failure_is_told_before_the_stale_epoch_it_led_to() {
        use crate::tensor::TensorError;
        let why = |s: &str| Some(s.to_string());
        let got = |stale, lost, failed, room| refusal(stale, lost, failed, room);
        assert!(got(false, None, None, [false; 2]).is_none());
        // A failure from before the capture is not its own.
        assert!(got(false, why("list 3 timed out"), None, [false; 2]).is_none());
        let trace = |e: Option<TensorError>| match e {
            Some(TensorError::Trace(e)) => e,
            e => panic!("{e:?}"),
        };
        assert_eq!(trace(got(true, None, None, [false; 2])), TraceError::Stale);
        for (lost, failed) in [
            (why("list 3 timed out"), None),
            (None, why("list 3 timed out")),
            (why("list 3 timed out"), why("matmul: list 3 timed out")),
            (why("list 3 timed out"), why("matmul: gave up")),
        ] {
            // Its programs' room is not why, whatever they were refused for: taking it again would
            // not bring the traces beside it back.
            let e = trace(got(true, lost, failed, [true, true]));
            assert!(matches!(e, TraceError::Lost(_)), "{e:?}");
            assert!(e.to_string().contains("list 3 timed out"), "{e}");
        }
        let room = |s, c| got(false, None, why("no room"), [s, c]);
        assert!(matches!(
            trace(room(true, false)),
            TraceError::ProgramsScattered(_)
        ));
        assert!(matches!(
            trace(room(false, true)),
            TraceError::ProgramsCrowded(_)
        ));
        assert!(matches!(room(false, false), Some(TensorError::Shape(_))));
    }

    /// A capture of one unit whose entries are numbered (word 1), with `PAIR_CALL`s at `calls`
    /// and one op a range of `ranges`.
    fn numbered(n: usize, calls: &[usize], ranges: &[std::ops::Range<usize>]) -> Capture {
        let stream = (0..n)
            .map(|i| {
                let op = if calls.contains(&i) {
                    op::PAIR_CALL
                } else {
                    op::WAIT
                };
                [op, i as u32, 0, 0, 0, 0, 0, 0]
            })
            .collect();
        let uc = UnitCapture {
            stream,
            pair_calls: calls.to_vec(),
            ..Default::default()
        };
        Capture {
            epoch: 0,
            serial: 0,
            barriers_base: 0,
            barriers: 0,
            barrier_ops: 0,
            units: vec![uc],
            freed: Vec::new(),
            ops: ranges
                .iter()
                .map(|r| OpRecord {
                    what: "",
                    label: "",
                    section: "",
                    sections_crossed: 0,
                    entries: vec![r.clone()],
                    barrier: true,
                    stamps: [0; crate::profile_mode::DETAILS],
                    stamps_over: [0; crate::profile_mode::DETAILS],
                    bytes: Default::default(),
                    unit_bytes: Vec::new(),
                    ahead: Vec::new(),
                    ahead_waits: Vec::new(),
                    l1_top: 0,
                    l1_need: 0,
                    shape: 0,
                    allocs: 0,
                    writes_unread: Vec::new(),
                    programs: Vec::new(),
                    distinct: [0; 2],
                    reuse: Default::default(),
                    traffic: Default::default(),
                    made_by: Vec::new(),
                    products: Vec::new(),
                    desc: std::sync::Arc::new(crate::graph::OpDesc::test()),
                    cost: Default::default(),
                })
                .collect(),
            failed: None,
            measured: Default::default(),
            scattered: false,
            crowded: false,
            weight_anchor: None,
            weight_units: 0,
            unit_anchors: Vec::new(),
            written: Vec::new(),
            region_base: None,
            applied: None,
            plan_mismatch: None,
            planned: false,
            plan_pass: false,
            plan_key: None,
            discard_if_planned: false,
            index: Default::default(),
            reuse: false,
            pooled: Vec::new(),
            pool: Default::default(),
            within: false,
        }
    }

    /// Each op's entries (by number) and the numbers at the `PAIR_CALL` positions.
    fn contents(c: &Capture) -> (Vec<Vec<u32>>, Vec<u32>) {
        let s = &c.units[0].stream;
        let ops = c
            .ops
            .iter()
            .map(|o| s[o.entries[0].clone()].iter().map(|e| e[1]).collect())
            .collect();
        let calls = c.units[0]
            .pair_calls
            .iter()
            .map(|&p| {
                assert_eq!(
                    s[p][0],
                    op::PAIR_CALL,
                    "a PAIR_CALL position follows its entry"
                );
                s[p][1]
            })
            .collect();
        (ops, calls)
    }

    #[test]
    fn a_moved_block_leaves_every_op_its_own_entries() {
        // Ops 0..4, 4..10 (a PAIR_CALL at 6), 10..20 (the last holds a block 12..15 with a
        // PAIR_CALL at 13): the block moves back to 4, before the second op.
        let mut c = numbered(20, &[6, 13], &[0..4, 4..10, 10..20]);
        c.move_block(0, 12..15, 4);
        let (ops, calls) = contents(&c);
        assert_eq!(ops[0], (0..4).collect::<Vec<_>>());
        assert_eq!(ops[1], (4..10).collect::<Vec<_>>());
        assert_eq!(ops[2], [10, 11, 15, 16, 17, 18, 19]);
        assert_eq!(calls, [6, 13]);
        let order: Vec<u32> = c.units[0].stream.iter().map(|e| e[1]).collect();
        assert_eq!(&order[..10], [0, 1, 2, 3, 12, 13, 14, 4, 5, 6]);
        // A block at the front of the stream (the probe's background) moved after the ops.
        let mut c = numbered(12, &[5], &[3..6, 6..9, 9..12]);
        c.move_block(0, 0..3, 9);
        let (ops, calls) = contents(&c);
        assert_eq!(ops[0], [3, 4, 5]);
        assert_eq!(ops[1], [6, 7, 8]);
        assert_eq!(ops[2], [9, 10, 11]);
        assert_eq!(calls, [5]);
        let order: Vec<u32> = c.units[0].stream.iter().map(|e| e[1]).collect();
        assert_eq!(order, [3, 4, 5, 6, 7, 8, 0, 1, 2, 9, 10, 11]);
        // A block that starts an op's range, moved back past another op.
        let mut c = numbered(10, &[], &[0..5, 5..10]);
        c.move_block(0, 5..7, 0);
        let (ops, _) = contents(&c);
        assert_eq!(ops[0], [0, 1, 2, 3, 4]);
        assert_eq!(ops[1], [7, 8, 9]);
        let order: Vec<u32> = c.units[0].stream.iter().map(|e| e[1]).collect();
        assert_eq!(&order[..2], [5, 6]);
        // Back past several ops, one of them with no entries on the unit (a product it sat out,
        // `Session::set_prefetch_anchor`), a PAIR_CALL and an earlier op's list read ahead: the
        // block 16..18 of the last op moves to 3, after the first op.
        let mut c = numbered(20, &[7], &[0..3, 3..8, 8..8, 8..12, 12..20]);
        c.ops[3].ahead.push((0, 9..11));
        c.move_block(0, 16..18, 3);
        let (ops, calls) = contents(&c);
        assert_eq!(ops[0], [0, 1, 2]);
        assert_eq!(ops[1], [3, 4, 5, 6, 7]);
        assert!(ops[2].is_empty(), "the op it sat out holds nothing");
        assert_eq!(ops[3], [8, 9, 10, 11]);
        assert_eq!(ops[4], [12, 13, 14, 15, 18, 19]);
        assert_eq!(calls, [7]);
        let r = c.ops[3].ahead[0].1.clone();
        let read: Vec<u32> = c.units[0].stream[r].iter().map(|e| e[1]).collect();
        assert_eq!(read, [9, 10], "the list read ahead follows its entries");
        let order: Vec<u32> = c.units[0].stream.iter().map(|e| e[1]).collect();
        assert_eq!(&order[..6], [0, 1, 2, 16, 17, 3]);
    }

    #[test]
    fn a_block_moved_before_an_arrival_is_held_by_that_op() {
        // Ops 0..5, whose last entry is the unit's arrival at its barrier, and 5..12, holding a
        // block 9..11 with a PAIR_CALL at 10: the block moves to 4, before the arrival
        // (`Session::set_read_ahead_early`), and the first op's range holds it.
        let mut c = numbered(12, &[10], &[0..5, 5..12]);
        c.units[0].stream[4][0] = op::BARRIER;
        c.move_block(0, 9..11, 4);
        let (ops, calls) = contents(&c);
        assert_eq!(ops[0], [0, 1, 2, 3, 9, 10, 4]);
        assert_eq!(ops[1], [5, 6, 7, 8, 11]);
        assert_eq!(calls, [10]);
        assert_eq!(
            c.units[0].stream[6][0],
            op::BARRIER,
            "the arrival still ends it"
        );
    }

    #[test]
    fn no_record_crosses_a_chunk() {
        let chunk = dm::TRACE_CHUNK_ENTRIES as usize;
        // A stream of WAITs with a five-entry record placed to straddle the
        // first chunk's end.
        let mut v = vec![[op::WAIT, 0, 0, 0, 0, 0, 0, 0]; chunk - 2];
        let rec_len = record::len(record::GATHER);
        let mut rec = vec![[0u32; 8]; rec_len];
        rec[0][0] = record::GATHER;
        v.extend_from_slice(&rec);
        let out = chunked(&v);
        let at = out.iter().position(|e| e[0] == record::GATHER).unwrap();
        assert_eq!(at, chunk, "the record moved to the next chunk");
        assert!(out[chunk - 2..chunk].iter().all(|e| e[0] == op::WAIT));
        assert_eq!(out.len(), chunk + rec_len);
    }

    /// A region's `LAUNCH` and the `KERNEL_WAIT` that joins it, with more than a
    /// chunk of mover entries between: they fall in different chunks, in order,
    /// with their pairing (word 1, the generation) and every entry between
    /// untouched. The firmware keeps the active generation across chunks.
    #[test]
    fn a_launch_and_its_wait_can_fall_in_different_chunks() {
        let chunk = dm::TRACE_CHUNK_ENTRIES as usize;
        let launch = [op::LAUNCH, 7, 16, 1, 32, 1, 48, 1];
        let wait = [op::KERNEL_WAIT, 7, 0, 0, 0, 0, 0, 0];
        let rec_len = record::len(record::GATHER);
        let mut stream = vec![launch];
        // Enough five-entry records to fill two chunks and a part.
        for tag in 0..(2 * chunk / rec_len + 3) {
            let mut rec = vec![[0u32; 8]; rec_len];
            rec[0] = [record::GATHER, tag as u32, 0, 0, 0, 0, 0, 0];
            stream.extend_from_slice(&rec);
        }
        stream.push(wait);
        let out = chunked(&stream);
        let at = |entry: [u32; 8]| out.iter().position(|e| *e == entry).unwrap();
        let (launched, waited) = (at(launch), at(wait));
        assert!(launched / chunk < waited / chunk, "{launched} {waited}");
        assert!(waited - launched > chunk);
        // Nothing was dropped or reordered: what is not padding is the stream.
        let kept: Vec<_> = out
            .iter()
            .filter(|e| **e != [op::WAIT, 0, 0, 0, 0, 0, 0, 0])
            .copied()
            .collect();
        assert_eq!(kept, stream);
        // No record starts in one chunk and ends in the next.
        let mut i = 0;
        while i < out.len() {
            let n = record::len(out[i][0]).max(1);
            assert_eq!(i / chunk, (i + n - 1) / chunk, "record at {i}");
            i += n;
        }
    }

    #[test]
    fn a_composition_counts_records_once_and_padding_apart() {
        let chunk = dm::TRACE_CHUNK_ENTRIES as usize;
        let rec_len = record::len(record::GATHER);
        let poke = [op::POKE, 1, 2, 0, 0, 0, 0, 0];
        let mut stream = vec![poke, poke];
        // Records until one would straddle the first chunk's end, so there is padding.
        let records = chunk / rec_len + 1;
        for tag in 0..records {
            let mut rec = vec![[0u32; 8]; rec_len];
            rec[0] = [record::GATHER, tag as u32, 0, 0, 0, 0, 0, 0];
            stream.extend_from_slice(&rec);
        }
        let laid = chunked(&stream);
        let mix = Composition::of(&stream, laid.len());
        assert_eq!(mix.entries as usize, laid.len());
        assert_eq!(mix.padding as usize, laid.len() - stream.len());
        assert!(mix.padding > 0, "the stream was built to pad");
        // A five-entry record is one record, not five entries.
        assert_eq!(mix.heads[&record::GATHER] as usize, records);
        assert_eq!(mix.heads[&op::POKE], 2);
        assert_eq!(mix.heads.len(), 2);
        // Adding is a sum of every field.
        let mut total = mix.clone();
        total.add(&mix);
        assert_eq!(total.entries, 2 * mix.entries);
        assert_eq!(total.padding, 2 * mix.padding);
        assert_eq!(total.heads[&record::GATHER], 2 * mix.heads[&record::GATHER]);
    }

    /// The old construction of a stored region: the stream laid out, a copy given its calls'
    /// sections, then put a word at a time into a zeroed buffer.
    fn region_reference(
        uc: &UnitCapture,
        channel: u32,
        base: u64,
        offsets: &[u64],
        len: usize,
    ) -> Vec<u8> {
        let mut stream = uc.stream.clone();
        for (i, &at) in uc.pair_calls.iter().enumerate() {
            let entry = &mut stream[at];
            entry[1] = channel;
            entry[2] = (base + offsets[2 * i]) as u32;
            entry[4] = channel;
            entry[5] = (base + offsets[2 * i + 1]) as u32;
        }
        let words = chunked(&stream);
        let mut bytes = vec![0u8; len];
        let mut put = |at: u64, words: &[[u32; 8]]| {
            for (i, word) in words.iter().flatten().enumerate() {
                let at = at as usize + 4 * i;
                bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
        };
        put(0, &words);
        for (section, &at) in uc.pending_sections.iter().zip(offsets) {
            put(at, section);
        }
        bytes
    }

    /// [`encode_region`] writes the old construction's bytes into memory that held anything
    /// (the staging ring), over streams of plain entries and records of every length, calls
    /// anywhere (a record's head included) and out of stream order, and padding before records.
    #[test]
    fn a_region_encoded_in_place_is_the_old_construction() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m
        };
        let heads = [
            op::WAIT,
            op::READ,
            record::GATHER,
            record::GATHER_INDEXED,
            record::SCATTER,
            record::POKE_RUN,
        ];
        for case in 0..40 {
            let target = 1 + next(700) as usize;
            let mut stream: Vec<[u32; 8]> = Vec::new();
            let mut calls = Vec::new();
            while stream.len() < target {
                if next(5) == 0 {
                    calls.push(stream.len());
                    stream.push([op::PAIR_CALL, 0, 0, 7, 0, 0, 9, case]);
                    continue;
                }
                let head = heads[next(heads.len() as u64) as usize];
                let n = record::len(head).max(1);
                for k in 0..n {
                    let mut w = |j: u64| (next(1 << 32) as u32) ^ j as u32;
                    let first = if k == 0 { head } else { w(0) };
                    stream.push([first, w(1), w(2), w(3), w(4), w(5), w(6), w(7)]);
                }
            }
            // Out of stream order, as moving a block leaves them.
            if case % 3 == 1 {
                calls.reverse();
            }
            let sections: Vec<Vec<[u32; 8]>> = (0..2 * calls.len())
                .map(|k| {
                    (0..1 + next(90) as usize)
                        .map(|j| [k as u32, j as u32, case, 1, 2, 3, 4, 5])
                        .collect()
                })
                .collect();
            let uc = UnitCapture {
                stream,
                pair_calls: calls,
                pending_sections: sections,
                ..Default::default()
            };
            let align = |b: u64| b.next_multiple_of(tt_isa::dram::ALIGN);
            let top = chunked_len(&uc.stream);
            assert_eq!(top, chunked(&uc.stream).len());
            let mut offsets = Vec::new();
            let mut end = align(top as u64 * dm::ENTRY_BYTES);
            for section in &uc.pending_sections {
                offsets.push(end);
                end = align(end + section.len() as u64 * dm::ENTRY_BYTES);
            }
            let len = end.next_multiple_of(dm::TILE_SLOT) as usize;
            let (channel, base) = (case % 8, 0x4_0000 + 64 * case as u64);
            let want = region_reference(&uc, channel, base, &offsets, len);
            let mut got = vec![0xa5u8; len];
            encode_region(&uc, &|at| (channel, base + at), &offsets, &mut got);
            assert!(got == want, "case {case}: the encoded region differs");
        }
    }

    /// [`CallIndex`] finds what a scan of every call finds: each position's call, and the
    /// sections' entries of the calls in a range (`residency::entries_with_sections`), over calls
    /// in and out of stream order.
    #[test]
    fn a_call_index_is_a_scan_of_the_calls() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m
        };
        for case in 0..60 {
            let len = 1 + next(300) as usize;
            let mut calls: Vec<usize> = (0..len).filter(|_| next(4) == 0).collect();
            if case % 2 == 1 {
                calls.reverse();
            }
            let uc = UnitCapture {
                stream: vec![[0; 8]; len],
                sections: (0..2 * calls.len()).map(|_| next(50) as u32).collect(),
                pair_calls: calls,
                ..Default::default()
            };
            let index = CallIndex::of(&uc);
            for at in 0..len + 2 {
                assert_eq!(
                    index.get(at),
                    uc.pair_calls.iter().position(|&p| p == at),
                    "case {case}, at {at}"
                );
            }
            for _ in 0..40 {
                let a = next(len as u64 + 1) as usize;
                let b = a + next((len - a) as u64 + 1) as usize;
                let r = a..b;
                assert_eq!(
                    r.len() as u64 + index.sections_in(&r),
                    crate::residency::entries_with_sections(&uc, &r),
                    "case {case}, {r:?}"
                );
            }
        }
    }

    fn expand_all(entries: &[[u32; 8]]) -> Vec<[u32; 8]> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < entries.len() {
            if entries[i][0] == op::LOOP {
                let consumed = dm::expand_loop(&entries[i..], |mut e, gen_off| {
                    if matches!(e[0], op::KERNEL | op::LAUNCH | op::KERNEL_WAIT) {
                        e[1] = e[1].wrapping_add(gen_off);
                    }
                    out.push(e);
                    Ok(())
                })
                .unwrap();
                i += consumed;
            } else {
                let n = dm::entry_span(entries[i]);
                out.extend_from_slice(&entries[i..i + n]);
                i += n;
            }
        }
        out
    }

    #[test]
    fn compress_loops_round_trips_bit_for_bit() {
        // 1. Strided COPY_WORDS repeated 20 times -> single op::LOOP (saves 17 >= 16).
        let copies: Vec<[u32; 8]> = (0..20u32)
            .map(|r| {
                [
                    op::COPY_WORDS,
                    0x2_0000 + r * 64,
                    0x3_0000 + r * 32,
                    4,
                    4,
                    4,
                    0,
                    0,
                ]
            })
            .collect();
        let comp = compress_loops(&copies);
        assert_eq!(comp.len(), 3, "header + 1 delta + 1 body");
        assert_eq!(comp[0][0], op::LOOP);
        assert_eq!(expand_all(&comp), copies);

        // 2. POKE + KERNEL advancing gen_step = 1 across 10 iterations (saves 16 >= 16).
        let mb_arg = tt_isa::mailbox::role::Mailbox::of(1).arg(0) as u32;
        let mut pk = Vec::new();
        for r in 0..10u32 {
            pk.push([op::POKE, mb_arg, 100 + r * 7, 0, 0, 0, 0, 0]);
            pk.push([op::KERNEL, 10 + r, 0, 0, 0x14_2000, 16, 0, 0]);
        }
        let comp_pk = compress_loops(&pk);
        assert_eq!(comp_pk[0][0], op::LOOP);
        assert_eq!(comp_pk[0][4], 1, "gen_step inferred as 1");
        assert_eq!(comp_pk.len(), 4, "header + 1 delta + 2 body");
        assert_eq!(expand_all(&comp_pk), pk);

        // 3. Multi-entry READ_RUN (record::len == 3) with matching vs varying continuation word 0.
        let rr_ok: Vec<[u32; 8]> = (0..10u32)
            .flat_map(|r| {
                [
                    [record::READ_RUN, 0, 0, 1, 0, 0, 0, 0],
                    [0x1111, 0x100 + r * 64, 0x2_0000 + r * 64, 64, 0, 0, 0, 0],
                    [0x2222, 0, 0, 0, 0, 0, 0, 0],
                ]
            })
            .collect();
        let comp_rr = compress_loops(&rr_ok);
        assert_eq!(comp_rr[0][0], op::LOOP);
        assert_eq!(expand_all(&comp_rr), rr_ok);

        let rr_bad: Vec<[u32; 8]> = (0..10u32)
            .flat_map(|r| {
                [
                    [record::READ_RUN, 0, 0, 1, 0, 0, 0, 0],
                    [
                        0x1111 + r,
                        0x100 + r * 64,
                        0x2_0000 + r * 64,
                        64,
                        0,
                        0,
                        0,
                        0,
                    ],
                    [0x2222, 0, 0, 0, 0, 0, 0, 0],
                ]
            })
            .collect();
        let comp_bad = compress_loops(&rr_bad);
        assert_eq!(comp_bad, rr_bad, "varying continuation w[0] cannot loop");

        // 4. Forbidden ops split runs; SKIP_IF suppresses looping until CB.
        let mut mixed = copies.clone();
        mixed.push([op::BARRIER, 1, 0, 0, 0, 0, 0, 0]);
        mixed.push([op::SKIP_IF, 0x2_0000, 1, 0, 0, 0, 0, 0]);
        mixed.extend_from_slice(&copies);
        mixed.push([op::CB, 0, 0, 0, 0, 0, 0, 0]);
        mixed.extend_from_slice(&copies);
        let comp_mixed = compress_loops(&mixed);
        assert_eq!(comp_mixed[0][0], op::LOOP);
        let skip_pos = comp_mixed.iter().position(|e| e[0] == op::SKIP_IF).unwrap();
        assert_eq!(comp_mixed[skip_pos + 1][0], op::COPY_WORDS);
        assert_eq!(comp_mixed.last().unwrap()[0], op::COPY_WORDS);
        assert_eq!(expand_all(&comp_mixed), mixed);

        // 5. Unprofitable short loop (saves < 16 entries) stays uncompressed.
        let short = copies[..12].to_vec();
        assert_eq!(compress_loops(&short), short);
    }

    /// Two blocks a turn of 22 entries each, a gather record of five among them, the halves' slots their
    /// own and the references and counts stepping: one loop, as a bounded attention's reader keeps.
    #[test]
    fn a_body_of_two_blocks_folds() {
        let block = |b: u32| -> Vec<[u32; 8]> {
            let half = b % 2;
            let mut p = vec![
                [op::RELEASED, b + 1, 1, 0, 0, 0, 0, 0],
                [op::CB, 0, 0, 2, 0, 0, 0, 0],
                [op::WAIT_CREDIT, 0x1000 + 16 * half, 3 * b, 0, 0, 0, 0, 0],
            ];
            for t in 0..3 {
                let slot = 0x4_0000 + half * 0x1_0000 + t * 0x4000;
                p.push([record::GATHER, 0x800, 0x2_0000, slot, 0, 1, 0, 4]);
                p.extend([[7, 0, 0, 0, 0, 0, 0, 0]; 2]);
                p.push([9 + t, b * 0x4200, 0, 0, 0, 0, 0, 0]);
                p.push([1, 0, 0, 0, 0, 0, 0, 0]);
            }
            p.extend((0..3).map(|r| [op::CREDIT, r, 2, 0x1000, 1, 0, 0, 0]));
            p.push([op::CB, 0, 2, 2, 0, 0, 0, 0]);
            p
        };
        let flat: Vec<[u32; 8]> = (0..14).flat_map(block).collect();
        assert_eq!(flat.len(), 14 * 22);
        let folded = compress_loops(&flat);
        assert_eq!(folded[0][..3], [op::LOOP, 7, 44]);
        assert!(folded.len() <= dm::TRACE_CHUNK_ENTRIES as usize);
        assert_eq!(expand_all(&folded), flat);
    }

    #[test]
    fn compress_unit_capture_remaps_pair_calls_and_reader_sections() {
        // Long (> 64 entries) reader section saves a 64-entry GDDR chunk fetch;
        // short (<= 64 entries) reader section is left flat.
        let loopable_big: Vec<[u32; 8]> = (0..70u32)
            .map(|r| {
                [
                    op::COPY_WORDS,
                    0x2_0000 + r * 64,
                    0x3_0000 + r * 32,
                    4,
                    4,
                    4,
                    0,
                    0,
                ]
            })
            .collect();
        let loopable_small: Vec<[u32; 8]> = loopable_big[..16].to_vec();
        let writer: Vec<[u32; 8]> = (0..70u32)
            .map(|r| [op::WRITE, 0, 0, r * 64, 0x3_0000 + r * 64, 64, 0, 0])
            .collect();
        let mut stream = Vec::new();
        stream.extend_from_slice(&loopable_big);
        let p0_at = stream.len();
        stream.push([
            op::PAIR_CALL,
            0,
            0,
            loopable_big.len() as u32,
            0,
            0,
            writer.len() as u32,
            0,
        ]);
        stream.extend_from_slice(&loopable_big);
        let p1_at = stream.len();
        stream.push([
            op::PAIR_CALL,
            0,
            0,
            loopable_small.len() as u32,
            0,
            0,
            writer.len() as u32,
            1,
        ]);
        // Reordered pair_calls (as move_block can produce).
        let mut uc = UnitCapture {
            stream: stream.clone(),
            pair_calls: vec![p1_at, p0_at],
            sections: vec![
                loopable_small.len() as u32,
                writer.len() as u32,
                loopable_big.len() as u32,
                writer.len() as u32,
            ],
            pending_sections: vec![
                loopable_small.clone(),
                writer.clone(),
                loopable_big.clone(),
                writer.clone(),
            ],
            ..Default::default()
        };
        compress_unit_capture(&mut uc);
        assert_eq!(uc.stream[uc.pair_calls[0]][0], op::PAIR_CALL);
        assert_eq!(uc.stream[uc.pair_calls[0]][7], 1);
        assert_eq!(uc.stream[uc.pair_calls[1]][0], op::PAIR_CALL);
        assert_eq!(uc.stream[uc.pair_calls[1]][7], 0);
        // Short reader section (pair 0) stays flat; long reader section (pair 1) compresses.
        assert_eq!(uc.pending_sections[0], loopable_small);
        assert_eq!(uc.sections[0], loopable_small.len() as u32);
        assert_eq!(uc.stream[uc.pair_calls[0]][3], loopable_small.len() as u32);
        assert_eq!(uc.pending_sections[2].len(), 3);
        assert_eq!(uc.sections[2], 3);
        assert_eq!(uc.stream[uc.pair_calls[1]][3], 3);
        assert_eq!(expand_all(&uc.pending_sections[2]), loopable_big);
        // Writer sections (odd) stay untouched.
        assert_eq!(uc.pending_sections[1], writer);
        assert_eq!(uc.pending_sections[3], writer);
        assert_eq!(expand_all(&uc.stream)[0..70], loopable_big[..]);
        assert!(uc.stream.len() < stream.len());
    }
}
