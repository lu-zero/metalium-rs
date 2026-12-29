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

use crate::tensor::{FreeSnapshot, Slots};

mod capture;
mod compress;
mod encode;
mod error;
mod op_record;
mod sections;
#[cfg(test)]
mod tests;

pub(crate) use capture::{
    is_program_copy, placed_by_index, CallIndex, Capture, CaptureFailure, UnitCapture,
    PROGRAM_STORE,
};
#[cfg(test)]
pub(crate) use compress::compress_loops;
pub(crate) use compress::compress_unit_capture;
pub(crate) use encode::{chunked, chunked_len, encode_region};
pub(crate) use error::refusal;
pub use error::TraceError;
pub use op_record::{Composition, OpCost, OpRecord, UnitFootprint};
pub(crate) use sections::{lay_sections, KeptSection, LaidSections, SectionAt, SectionKey};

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

/// One unit's share of a finished trace.
pub(crate) struct UnitTrace {
    /// Its stream in GDDR and its sections after it: one region where one fits on the unit's own
    /// channel, else pieces on any channel (`Session::place_pieces`; a stream cut between chunks,
    /// a section never cut). And each piece of the stream as a replay's `CALL` names it: the chip's
    /// channel index, the offset, the entry count. One `CALL` a list (B runs a `CALL` only as its
    /// list's one entry), each with the same generation and barrier bases.
    pub(crate) stream: Vec<Slots>,
    pub(crate) calls: Vec<[u32; 3]>,
    /// The long sections its replays read, each once, in [`UnitTrace::stream`] or
    /// [`UnitTrace::borrowed`]: where a later trace of the unit finds an equal one of its own.
    pub(crate) kept_sections: Vec<KeptSection>,
    /// The regions of other traces that hold sections of this one's. A region goes back with the last
    /// trace that has it here or in [`UnitTrace::stream`] ([`UnitTrace::reads`]).
    pub(crate) borrowed: Vec<Slots>,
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
    pub(crate) program_store: Vec<Slots>,
    pub(crate) restore_reads: Vec<[u32; 8]>,
    /// [`UnitTrace::restore_reads`] in GDDR as well, beside the store, as [`UnitTrace::calls`] names
    /// the stream: a segmented trace's, whose replays put most of them back every time, so that the
    /// host queues one `CALL` and not a list of them ([`stored_restores_pay`]). Empty: not kept.
    pub(crate) restore_calls: Vec<[u32; 3]>,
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

impl UnitTrace {
    /// Does a replay read its stream or a section from `region`?
    pub(crate) fn reads(&self, region: &Slots) -> bool {
        self.stream.contains(region) || self.borrowed.contains(region)
    }
}

/// Whether a replay that must put `gone` of a unit's `all` first programs back calls the stored list
/// of them all ([`UnitTrace::restore_calls`]) or is sent the `gone` alone. The host sends a copy in
/// ~0.1 us, one unit after another with the card waiting; the B movers make the copies of a stored
/// list all units at once, those of programs still there among them (the same words over themselves).
pub(crate) fn stored_restores_pay(gone: usize, all: usize) -> bool {
    gone >= 4 && 8 * gone >= all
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
    pub(crate) freed: Vec<Slots>,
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
    pub(crate) fn holds(&self, p: &Slots) -> bool {
        !self.free_at_end.was_free(p)
    }
}
