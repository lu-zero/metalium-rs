//! What a capture keeps of each op, and what a trace is made of.

use tt_isa::dm;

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
    ///
    /// [`chunked`]: super::chunked
    pub padding: u32,
    /// Records (or single entries) by op word, padding not counted.
    pub heads: std::collections::BTreeMap<u32, u32>,
}

impl Composition {
    /// The stream `entries` as [`chunked`] lays it out into `laid` entries.
    ///
    /// [`chunked`]: super::chunked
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
    /// Other traces' regions it reads equal sections from, which are not in `gddr_bytes`.
    pub borrowed_regions: u32,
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
