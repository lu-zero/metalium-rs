//! A session's traces, and all else a build left, kept for a later process
//! (`docs/guide/traced-execution.md`, "Trace snapshots").
//!
//! A stored trace names its operands, its programs and its own stream by address. It runs in another
//! process only where all of them are again, so a snapshot is of a whole build: what the session's state
//! was when it began ([`Session::snapshot_state`], compared byte for byte), and everything it added. The
//! later process brings its session to that same state (it loads the same weights in the same order),
//! and [`Session::put_snapshot`] then makes of it what the build made: the allocator, the program caches,
//! the session's own tensors, the traces, and the GDDR contents of all that was allocated since. What the
//! next op, capture or replay does is what it would have done after the build.
//!
//! What a snapshot cannot hold is refused by name, when it is taken: a list that moves host memory, a tensor
//! of before the build that was freed during it, and an exchange with another card unless both cards' are
//! taken together ([`crate::mesh::Mesh::write_trace`]): each waits for the other's.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use tt_device::Transport;
use tt_isa::dram::DramRange;
use tt_isa::format::TileFormat;

use super::host_dma::{advise_huge, HOST_SLOTS_TRIP};
use super::host_io::copy_rows;
use super::{Session, RESET_BUDGET};
use crate::codec::{Reader, Writer};
use crate::lease::Restored;
use crate::scratch::Ranges;
use crate::tensor::{self, DramTensor, FreeSnapshot, Placement, Slots, TensorError, WeakTensor};
use crate::trace::{Composition, KeptSection, SectionKey, Trace, UnitTrace};

/// The format of what [`Session::take_snapshot`] gives: raise it whenever its bytes, or what they
/// mean, change.
pub const SNAPSHOT_VERSION: u32 = 5;

/// What a build added to a session, as [`Session::put_snapshot`] takes it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    /// Everything but tensor contents.
    pub state: Vec<u8>,
    /// The bytes of the GDDR ranges `state` lists, one after another.
    pub contents: Vec<u8>,
}

/// A snapshot read and found this session's ([`Session::read_snapshot`]).
pub struct ReadSnapshot {
    ranges: Ranges,
    alloc: FreeSnapshot,
    narrow_next: usize,
    of: Restored,
    tables: Tables,
    caches: Vec<crate::program_cache::ProgramCache>,
    traces: Vec<(u64, Trace)>,
}

/// Why no snapshot was taken or put: the session is as it was.
fn refused(why: impl Into<String>) -> TensorError {
    TensorError::Shape(why.into())
}

/// The formats a tensor's tiles are stored in, by the slots they take.
const STORED: [TileFormat; 5] = [
    TileFormat::FP32,
    TileFormat::BF16,
    TileFormat::BFP8,
    TileFormat::BFP4,
    TileFormat::BFP2,
];

/// The bytes of a tile's slot that hold its values. The room for a header (an FP32 or BF16 tile's) and what
/// follows the values no upload writes and no unpacker reads: on a card they are whatever was there before.
fn values_in(slot: u64) -> std::ops::Range<usize> {
    match STORED.iter().find(|f| f.slot_bytes() == slot) {
        Some(f) => f.data_offset() as usize..f.tile_bytes(),
        None => tt_isa::dm::TILE_DATA as usize..slot as usize,
    }
}

/// The programs of a snapshot, each once.
#[derive(Default)]
struct Programs {
    all: Vec<(Arc<[u32]>, u64)>,
    by_hash: HashMap<u64, Vec<usize>>,
}

impl Programs {
    fn number(&mut self, words: &Arc<[u32]>, hash: u64) -> usize {
        let of = self.by_hash.entry(hash).or_default();
        let known = of.iter().copied().find(|&i| {
            let known = &self.all[i].0;
            Arc::ptr_eq(known, words) || **known == **words
        });
        known.unwrap_or_else(|| {
            self.all.push((words.clone(), hash));
            of.push(self.all.len() - 1);
            self.all.len() - 1
        })
    }
}

/// The session's own tensors and what it plans the next capture by: what a build changes beside the
/// allocator, the caches and the traces.
struct Tables {
    twins: Vec<(Slots, DramTensor)>,
    /// `constant_twins`, `stale_twins`, `volatile_twins`.
    sources: [Vec<(WeakTensor, DramTensor)>; 3],
    zero_rows: Vec<(usize, tensor::Elem, DramTensor)>,
    attention_constants: Vec<(tensor::Elem, [DramTensor; 2])>,
    softmax_masks: Vec<([usize; 2], DramTensor)>,
    planned_base: Option<u64>,
    counts: [u64; 3],
}

impl Tables {
    fn read(r: &mut Reader, of: &Restored) -> Option<Tables> {
        let pair =
            |r: &mut Reader| Some((WeakTensor::read_from(r, of)?, DramTensor::read_from(r, of)?));
        Some(Tables {
            twins: r.all(|r| {
                Some((
                    Slots::read_from(r, of.channels())?,
                    DramTensor::read_from(r, of)?,
                ))
            })?,
            sources: [r.all(pair)?, r.all(pair)?, r.all(pair)?],
            zero_rows: r.all(|r| {
                let (n, t) = (r.size()?, DramTensor::read_from(r, of)?);
                Some((n, t.elem, t))
            })?,
            // The keys' dtype is not the tiles': kept as a tensor of it.
            attention_constants: r.all(|r| {
                let elem = DramTensor::read_from(r, of)?.elem;
                Some((
                    elem,
                    [DramTensor::read_from(r, of)?, DramTensor::read_from(r, of)?],
                ))
            })?,
            softmax_masks: r.all(|r| {
                let shape = [r.size()?, r.size()?];
                Some((shape, DramTensor::read_from(r, of)?))
            })?,
            planned_base: match r.flag()? {
                true => Some(r.u64()?),
                false => None,
            },
            counts: [r.u64()?, r.u64()?, r.u64()?],
        })
    }
}

/// A free space's ranges and where the next narrow weight starts, as [`Session::snapshot_state`]
/// begins.
fn read_alloc(r: &mut Reader, of: &[tt_isa::dram::DramChannel]) -> Option<(FreeSnapshot, usize)> {
    Some((FreeSnapshot::read_from(r, of)?, r.size()?))
}

impl<T: Transport> Session<T> {
    /// All of the session's state that a build's allocations, programs and captures follow from, and the
    /// places of the tensors `held`, its caller's, with sums of three tiles' values of each: a trace names an
    /// operand by its place alone, so two weights of one shape loaded in the other order must not pass
    /// for each other. The other tiles are not read: that the weights are the same is for the caller to know
    /// (`burn_tt::snapshot::files`). Two sessions of equal states do the same with the same ops. Waits
    /// for what is queued. An error where a trace lives or a capture is open.
    pub fn snapshot_state(&mut self, held: &[&Placement]) -> Result<Vec<u8>, TensorError> {
        self.quiet()?;
        if !self.traces.is_empty() {
            let n = self.traces.len();
            return Err(refused(format!("{n} traces are here already")));
        }
        let mut w = Writer::default();
        self.write_alloc(&mut w)?;
        w.text(&self.snapshot_settings());
        self.write_tables(&mut w)?;
        let sampled = |p: &Placement| {
            let n = p.tiles();
            let at = std::collections::BTreeSet::from([0, n / 2, n.saturating_sub(1)]);
            at.into_iter().filter(|&k| k < n).collect::<Vec<_>>()
        };
        let slots: Vec<Vec<DramRange>> = held
            .iter()
            .map(|p| sampled(p).into_iter().map(|k| p.slot(k)).collect())
            .collect();
        let bytes = self.slot_bytes_to_host(&slots.concat())?;
        let mut at = 0;
        w.len(held.len());
        for (p, slots) in held.iter().zip(&slots) {
            p.write_to(&mut w);
            for s in slots {
                let slot = &bytes[at..at + s.len() as usize];
                w.u64(crate::codec::sum(&slot[values_in(s.len())]));
                at += slot.len();
            }
        }
        Ok(w.0)
    }

    /// What the session gained since `start` ([`Session::snapshot_state`]): its traces, and the rest a
    /// later session needs to be as this one is ([`Session::put_snapshot`]). Changes nothing here.
    pub fn take_snapshot(&mut self, start: &[u8]) -> Result<Snapshot, TensorError> {
        self.take_snapshot_beside(start, &[])
    }

    /// [`Session::take_snapshot`] of a card whose traces `meshed` exchange with the other card, whose own
    /// snapshot is taken with it ([`crate::mesh::Mesh::write_trace`]).
    pub fn take_snapshot_beside(
        &mut self,
        start: &[u8],
        meshed: &[crate::trace::TraceId],
    ) -> Result<Snapshot, TensorError> {
        self.quiet()?;
        let channels = self.dram_state()?.alloc.channels().to_vec();
        let of = &channels[..];
        let mut r = Reader(start);
        let settings = self.snapshot_settings();
        let before = read_alloc(&mut r, of).filter(|_| r.text() == Some(&settings));
        let Some((before, _)) = before else {
            return Err(refused("the session's settings changed during the build"));
        };
        let now = self.dram_state()?.alloc.snapshot();
        let (free, was) = (now.ranges(), before.ranges());
        let freed = free.minus(&was).bytes();
        if freed > 0 {
            return Err(refused(format!(
                "{freed} bytes of GDDR allocated before the build were freed during it"
            )));
        }
        // Scratch is written by each replay before it is read.
        let scratch = Ranges::of(self.traces.values().flat_map(|t| t.scratch.iter()));
        let contents = was.minus(&free).minus(&scratch);
        // The other card's beside it, and both once more where a pair's are joined into one file's.
        crate::trace_snapshot::memory_for(3 * contents.bytes()).map_err(refused)?;

        let mut programs = Programs::default();
        let mut body = Writer::default();
        self.write_alloc(&mut body)?;
        body.text(&settings);
        self.write_tables(&mut body)?;
        for unit in &self.units {
            if !unit.programs.at_rest() {
                return Err(refused("a program cache is in use"));
            }
            unit.programs
                .write_to(&mut body, &mut |w, h| programs.number(w, h));
        }
        let mut ids: Vec<u64> = self.traces.keys().copied().collect();
        ids.sort_unstable();
        body.len(ids.len());
        for id in ids {
            let with_peer = meshed.iter().any(|m| m.raw() == id);
            self.write_trace(id, with_peer, &mut body, &mut programs)?;
        }

        let mut w = Writer::default();
        w.all(&programs.all, |w, (words, hash)| {
            w.words(words);
            w.u64(*hash);
        });
        let ranges: Vec<_> = contents.iter().collect();
        w.all(&ranges, |w, &(c, at, len)| {
            w.len(c);
            w.u64(at);
            w.u64(len);
        });
        w.0.extend_from_slice(&body.0);
        Ok(Snapshot {
            state: w.0,
            contents: self.ranges_to_host(&contents)?,
        })
    }

    /// Be the session `snapshot` was taken of, its build begun at the state `start`, with the same tensors
    /// `held`. Refused where this
    /// session's state is not `start`, and where `snapshot` is not whole or not this card's: the session is
    /// then as it was, but for free GDDR that may have been written.
    pub fn put_snapshot(
        &mut self,
        start: &[u8],
        held: &[&Placement],
        state: &[u8],
        contents: &[u8],
    ) -> Result<Restored, TensorError> {
        let of = self.restoring(held)?;
        let read = self.read_snapshot(start, held, state, contents.len(), &[], &of)?;
        self.put_read(read, contents)?;
        Ok(of)
    }

    /// The owners of the tensors of a snapshot about to be read: those of `held`, its caller's, and of
    /// the session's own, for the allocations it finds here, and new ones for the rest.
    pub fn restoring(&mut self, held: &[&Placement]) -> Result<Restored, TensorError> {
        let twins = [
            &self.constant_twins,
            &self.stale_twins,
            &self.volatile_twins,
        ];
        let twins: Vec<DramTensor> = (self.twins.iter().map(|(_, t)| t))
            .chain(twins.into_iter().flatten().map(|(_, t)| t))
            .cloned()
            .collect();
        let d = self.dram_state()?;
        let zeros = d.zero_rows.iter().map(|(_, _, t)| t);
        let masks = d.softmax_masks.iter().map(|(_, t)| t);
        let constants = d.attention_constants.iter().flat_map(|(_, t)| t);
        let own = zeros.chain(masks).chain(constants).chain(&twins);
        let all = own.map(|t| &t.placement).chain(held.iter().copied());
        Ok(Restored::new(d.alloc.channels(), all))
    }

    /// The first half of [`Session::put_snapshot`], which changes nothing of the session: `state` read, its
    /// `bytes` of contents, every trace that exchanges with the other card one of `meshed`, its tensors
    /// held as `of` holds them ([`Session::restoring`]), the caller's own read before.
    pub fn read_snapshot(
        &mut self,
        start: &[u8],
        held: &[&Placement],
        state: &[u8],
        bytes: usize,
        meshed: &[crate::trace::TraceId],
        of: &Restored,
    ) -> Result<ReadSnapshot, TensorError> {
        if self.snapshot_state(held)? != start {
            return Err(refused(
                "what is on the card is not what was there when the snapshot was made",
            ));
        }
        // Before anything is read against the epoch: a unit's first start is a new one.
        for u in 0..self.units.len() {
            self.ensure_unit(u)?;
        }
        let free = self.dram_state()?.alloc.snapshot().ranges();
        let r = &mut Reader(state);
        let whole = || refused("a snapshot that is not whole, or another card's");

        let programs = r
            .all(|r| Some((Arc::<[u32]>::from(r.words()?), r.u64()?)))
            .ok_or_else(whole)?;
        let ranges = r
            .all(|r| Some((r.size()?, r.u64()?, r.u64()?)))
            .ok_or_else(whole)?;
        let ranges = Ranges::of(ranges);
        if ranges.minus(&free).bytes() > 0 || ranges.bytes() != bytes as u64 {
            return Err(whole());
        }
        let (alloc, narrow_next) = read_alloc(r, of.channels()).ok_or_else(whole)?;
        if r.text() != Some(&self.snapshot_settings()) {
            return Err(whole());
        }
        let tables = Tables::read(r, of).ok_or_else(whole)?;
        let mut caches = Vec::with_capacity(self.units.len());
        for unit in &self.units {
            caches.push(unit.programs.read_from(r, &programs).ok_or_else(whole)?);
        }
        let epoch = self.epoch;
        let generations: Vec<u64> = caches.iter().map(|c| c.generation()).collect();
        let traces = r
            .all(|r| read_trace(r, of, &programs, &generations, epoch))
            .filter(|_| r.0.is_empty())
            .ok_or_else(whole)?;
        let known = |id: &u64| meshed.iter().any(|m| m.raw() == *id);
        if traces
            .iter()
            .any(|(id, with_peer, _)| *with_peer != known(id))
        {
            return Err(refused(
                "a trace that exchanges, and not both cards' halves",
            ));
        }
        Ok(ReadSnapshot {
            ranges,
            alloc,
            narrow_next,
            of: of.clone(),
            tables,
            caches,
            traces: traces.into_iter().map(|(id, _, t)| (id, t)).collect(),
        })
    }

    /// The second half: the session made what `read` says, just read here, with its `contents`.
    pub fn put_read(&mut self, read: ReadSnapshot, contents: &[u8]) -> Result<(), TensorError> {
        let ReadSnapshot {
            ranges,
            alloc,
            narrow_next,
            of,
            tables,
            caches,
            traces,
        } = read;
        self.ranges_from_host(&ranges, contents)?;
        // Nothing queued runs a program: each may be written where the snapshot's cache has it.
        let Session { dev, units, .. } = self;
        for (unit, cache) in units.iter_mut().zip(caches) {
            let window = unit.resident.as_ref().expect("started above").window();
            for p in cache.programs() {
                let bytes: Vec<u8> = p.words.iter().flat_map(|w| w.to_le_bytes()).collect();
                dev.l1_write(window, unit.tile, p.at, &bytes)?;
            }
            unit.programs = cache;
        }
        let d = self.dram_state()?;
        d.alloc.set_state(alloc, narrow_next, &of);
        d.zero_rows = tables.zero_rows;
        d.attention_constants = tables.attention_constants;
        d.softmax_masks = tables.softmax_masks;
        self.twins = tables.twins;
        [self.constant_twins, self.stale_twins, self.volatile_twins] = tables.sources;
        self.planned_base = tables.planned_base;
        [self.next_trace, self.captures_begun, self.captures] = tables.counts;
        self.traces = traces.into_iter().collect();
        Ok(())
    }

    /// The chip's GDDR channels, by which a tensor's place is read back from a snapshot.
    #[doc(hidden)]
    pub fn dram_channels(&mut self) -> Result<Vec<tt_isa::dram::DramChannel>, TensorError> {
        Ok(self.dram_state()?.alloc.channels().to_vec())
    }

    /// Everything queued done, and nothing half made that a snapshot could not say.
    fn quiet(&mut self) -> Result<(), TensorError> {
        self.refuse_while_capturing("a trace snapshot")?;
        self.sync()?;
        self.units.iter_mut().for_each(|u| u.programs.unpin_all());
        let open = [
            ("a capture is paused", !self.paused_protected.is_empty()),
            (
                "tensors of refused captures are still held",
                !self.left_in_scratch.is_empty(),
            ),
            ("scratch waits to be freed", self.scratch_due.bytes() > 0),
            ("a capture shares scratch", self.lent),
            ("the profile mode is on", self.profiler.is_some()),
            ("a profile is on", self.profiling.is_some()),
        ];
        if let Some((why, _)) = open.iter().find(|o| o.1) {
            return Err(refused(*why));
        }
        let d = self.dram_state()?;
        let captures = d.capture_zero_rows.len() + d.capture_softmax_masks.len();
        if captures > 0 || !d.alloc.at_rest() {
            return Err(refused("a capture's own constants are held"));
        }
        Ok(())
    }

    fn write_alloc(&mut self, w: &mut Writer) -> Result<(), TensorError> {
        let a = &self.dram_state()?.alloc;
        a.snapshot().write_to(w);
        w.len(a.narrow_next());
        Ok(())
    }

    /// The settings the session's ops and captures follow, which a build leaves as they are, and the
    /// tiles it runs on: setters', where the knobs are the environment's (`crate::cache::knobs`).
    fn snapshot_settings(&self) -> String {
        let tiles: Vec<_> = self
            .units
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        let flags = [
            self.pipeline,
            self.thin_matmul_reads,
            self.packed_thin_a,
            self.stacked_a,
            self.packed_rms,
            self.rms_divide,
            self.prefetch_keeps_units,
            self.packed_twins_on,
            self.barrier_release,
            self.split_barriers,
            self.barrier_prune,
            self.streamed_k,
            self.weight_prefetch,
            self.stream_prefetch,
            self.busy_prefetch,
            self.column_weights,
            self.even_deal,
            self.read_ahead_early,
            self.capture_reuse,
            self.scratch_sharing,
            self.mover_restore,
            self.program_segments,
            self.residency_fixed,
            self.residency_drop,
            self.trace_arena,
            self.ttinsn,
            self.resident_matmul_a,
            self.unpack_transposed_b,
            self.derived_fidelity,
            self.thin_stream_units,
            self.batching,
        ];
        let sizes = [
            self.prefetch_units as u64,
            self.stream_prefetch_units as u64,
            self.thin_stream_count as u64,
            self.thin_stream_count_bf16 as u64,
            self.l1_region,
            self.residency_region,
            self.trace_piece_bytes.unwrap_or(0),
        ];
        format!(
            "{tiles:?} {flags:?} {sizes:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
            self.spread,
            self.capture_spread,
            self.matmul_k_block_limit,
            self.softmax_mode,
            self.block_stream,
            self.reuse,
            self.anchor_mode,
            self.residency_rows,
            self.mover_arena,
            self.release_rects,
            self.math,
            self.tilize,
        )
    }

    /// As [`Tables::read`] reads.
    fn write_tables(&mut self, w: &mut Writer) -> Result<(), TensorError> {
        w.all(&self.twins, |w, (p, t)| {
            p.write_to(w);
            t.write_to(w);
        });
        for list in [
            &self.constant_twins,
            &self.stale_twins,
            &self.volatile_twins,
        ] {
            w.all(list, |w, (a, b)| {
                a.write_to(w);
                b.write_to(w);
            });
        }
        let planned = self.planned_base;
        let counts = [self.next_trace, self.captures_begun, self.captures];
        let d = self.dram_state()?;
        if d.zero_rows.iter().any(|(_, e, t)| *e != t.elem) {
            return Err(refused(
                "a zero row stored in another format than its key's",
            ));
        }
        w.all(&d.zero_rows, |w, (n, _, t)| {
            w.len(*n);
            t.write_to(w);
        });
        w.all(&d.attention_constants, |w, (elem, [a, b])| {
            let mut keyed = a.clone();
            keyed.elem = *elem;
            [&keyed, a, b].iter().for_each(|t| t.write_to(w));
        });
        w.all(&d.softmax_masks, |w, (shape, t)| {
            shape.iter().for_each(|&n| w.len(n));
            t.write_to(w);
        });
        w.flag(planned.is_some());
        planned.iter().for_each(|&b| w.u64(b));
        counts.iter().for_each(|&n| w.u64(n));
        Ok(())
    }

    /// Trace `id`, as [`read_trace`] reads it. What a replay keeps for the next, and the ops it was
    /// captured of, are left out: a replay makes the first again, and only the profile mode reads the
    /// second.
    fn write_trace(
        &self,
        id: u64,
        with_peer: bool,
        w: &mut Writer,
        programs: &mut Programs,
    ) -> Result<(), TensorError> {
        use tt_isa::dm::op;
        let t = &self.traces[&id];
        let why = if t.epoch != self.epoch {
            Some("is stale")
        } else if t.unstored.is_some() {
            Some("is a plan pass's")
        } else if t.within {
            Some("was captured within another")
        } else if !with_peer
            && (!t.exchanged.is_empty() || t.ops.iter().any(|o| o.desc.agent.is_some()))
        {
            Some("exchanges with another card")
        } else if (t.units.iter().flatten()).any(|u| {
            [op::HOST_READ, op::HOST_WRITE]
                .iter()
                .any(|h| u.composition.heads.contains_key(h))
        }) {
            Some("moves host memory")
        } else {
            None
        };
        if let Some(why) = why {
            return Err(refused(format!("trace {id} {why}")));
        }
        w.u64(id);
        w.flag(with_peer);
        w.u64(t.barriers.into());
        t.free_at_end.write_to(w);
        w.all(&t.freed, |w, p| p.write_to(w));
        let scratch: Vec<_> = t.scratch.iter().collect();
        for ranges in [&scratch, &t.exchanged] {
            w.all(ranges, |w, &(c, at, len)| {
                w.len(c);
                w.u64(at);
                w.u64(len);
            });
        }
        w.len(t.units.len());
        for (unit, ut) in self.units.iter().zip(&t.units) {
            w.flag(ut.is_some());
            if let Some(ut) = ut {
                write_unit(ut, unit.programs.generation(), w, programs);
            }
        }
        Ok(())
    }

    /// The bytes of `ranges` in order.
    fn ranges_to_host(&mut self, ranges: &Ranges) -> Result<Vec<u8>, TensorError> {
        let slots = self.slots_of(ranges)?;
        self.slot_bytes_to_host(&slots)
    }

    /// The bytes of `slots`, each at most a tile's, in order: brought by the card where it can write host
    /// memory.
    fn slot_bytes_to_host(&mut self, slots: &[DramRange]) -> Result<Vec<u8>, TensorError> {
        let mut out = vec![0u8; slots.iter().map(|s| s.len() as usize).sum()];
        advise_huge(&out);
        if self.staging().is_none() {
            let Session { dev, dram, .. } = self;
            let d = dram.as_mut().expect("asked for above");
            let mut at = 0;
            for &s in slots {
                let n = s.len() as usize;
                dev.dram_read(&d.w4, s, &mut out[at..at + n])?;
                at += n;
            }
            return Ok(out);
        }
        let mut at = 0;
        for trip in trips(slots) {
            let bytes = trip.iter().map(|s| s.len()).sum::<u64>() as usize;
            let start = self.staging_region_aligned(bytes)?;
            let base = self.staging().expect("checked above").noc_address() + start as u64;
            let units = self.spread_for(trip.len());
            let jobs = tensor::host_slot_jobs(trip, false, base, units);
            let desc = crate::graph::OpDesc::new("snapshot to host", [], []).reading_ranges(trip);
            self.submit_dma(jobs, desc, units)?;
            let into = &mut out[at..at + bytes];
            let host = self.staging().expect("checked above");
            host.with_bytes(&mut |b| copy_rows(&b[start..start + bytes], bytes / 64, 64, into, 64));
            at += bytes;
        }
        Ok(out)
    }

    /// `from`, what [`Session::ranges_to_host`] gave of `ranges`, back there: landed when it returns.
    fn ranges_from_host(&mut self, ranges: &Ranges, from: &[u8]) -> Result<(), TensorError> {
        let slots = self.slots_of(ranges)?;
        if self.staging().is_none() {
            let Session { dev, dram, .. } = self;
            let d = dram.as_mut().expect("asked for above");
            let mut at = 0;
            for s in slots {
                let n = s.len() as usize;
                dev.dram_write(&d.w4, s, &from[at..at + n])?;
                at += n;
            }
            return Ok(());
        }
        let mut at = 0;
        for trip in trips(&slots) {
            let bytes = trip.iter().map(|s| s.len()).sum::<u64>() as usize;
            let start = self.staging_region_aligned(bytes)?;
            let host = self.staging().expect("checked above");
            host.with_bytes(&mut |b| {
                let to = &mut b[start..start + bytes];
                copy_rows(&from[at..at + bytes], bytes / 64, 64, to, 64)
            });
            let base = host.noc_address() + start as u64;
            let units = self.spread_for(trip.len());
            let jobs = tensor::host_slot_jobs(trip, true, base, units);
            self.staging_busy = true;
            let desc = crate::graph::OpDesc::new("snapshot from host", [], []).writing_ranges(trip);
            self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
            at += bytes;
        }
        self.sync()
    }

    /// `ranges` cut in pieces a mover takes whole, as tiles' slots are
    /// ([`tensor::host_slot_jobs`]).
    fn slots_of(&mut self, ranges: &Ranges) -> Result<Vec<DramRange>, TensorError> {
        let channels = self.dram_state()?.alloc.channels();
        let mut out = Vec::new();
        for (c, at, len) in ranges.iter() {
            let mut from = at;
            while from < at + len {
                let n = tt_isa::dm::TILE_SLOT.min(at + len - from);
                let slot = channels.get(c).and_then(|c| c.range(from, n));
                out.push(slot.ok_or_else(|| refused("a range outside its channel"))?);
                from += n;
            }
        }
        Ok(out)
    }
}

/// `slots` in runs of at most [`HOST_SLOTS_TRIP`] bytes: each one trip through the staging ring.
fn trips(slots: &[DramRange]) -> impl Iterator<Item = &[DramRange]> {
    slots.chunks(HOST_SLOTS_TRIP / tt_isa::dm::TILE_SLOT as usize)
}

fn write_unit(t: &UnitTrace, generation: u64, w: &mut Writer, programs: &mut Programs) {
    let entries = |w: &mut Writer, all: &[[u32; 8]]| {
        w.all(all, |w, e| e.iter().for_each(|&x| w.u64(x.into())));
    };
    w.all(&t.stream, |w, p| p.write_to(w));
    w.all(&t.calls, |w, c| c.iter().for_each(|&x| w.u64(x.into())));
    w.all(&t.kept_sections, |w, s| {
        let ([a, b], n) = (s.key.hashes, s.key.entries);
        let words = [a, b, n.into(), s.channel.into(), s.at];
        words.iter().for_each(|&x| w.u64(x));
    });
    w.all(&t.borrowed, |w, p| p.write_to(w));
    w.u64(t.generations.into());
    // A hold from before the cache was last cleared is of nothing.
    let held = t.held_programs.iter().filter(|h| h.0 == generation);
    let held: Vec<u64> = held.map(|h| h.1).collect();
    w.all(&held, |w, &at| w.u64(at));
    w.all(&t.program_store, |w, p| p.write_to(w));
    entries(w, &t.restore_reads);
    w.all(&t.restore_calls, |w, c| {
        c.iter().for_each(|&x| w.u64(x.into()))
    });
    for list in [&t.programs, &t.stream_programs] {
        w.all(list, |w, (at, words, hash)| {
            w.u64(*at);
            w.len(programs.number(words, *hash));
        });
    }
    w.all(&t.stream_copies, |w, &i| w.u64(i.into()));
    w.u64(t.program_segments.into());
    w.all(&t.sections, |w, &s| w.u64(s.into()));
    let c = &t.composition;
    w.u64(c.entries.into());
    w.u64(c.padding.into());
    w.len(c.heads.len());
    for (&head, &n) in &c.heads {
        w.u64(head.into());
        w.u64(n.into());
    }
    for n in [t.top_level_entries, t.top_level_padding, t.closing_entries] {
        w.u64(n.into());
    }
    w.u64(t.gddr_bytes);
    t.barriers.iter().for_each(|&n| w.u64(n.into()));
}

fn read_unit(
    r: &mut Reader,
    of: &Restored,
    known: &[(Arc<[u32]>, u64)],
    generation: u64,
) -> Option<UnitTrace> {
    fn three(r: &mut Reader) -> Option<[u32; 3]> {
        Some([r.u32()?, r.u32()?, r.u32()?])
    }
    let named = |r: &mut Reader| {
        let at = r.u64()?;
        let (words, hash) = known.get(r.size()?)?.clone();
        Some((at, words, hash))
    };
    Some(UnitTrace {
        stream: r.all(|r| Slots::read_from(r, of.channels()))?,
        calls: r.all(three)?,
        kept_sections: r.all(|r| {
            let key = SectionKey {
                hashes: [r.u64()?, r.u64()?],
                entries: r.u32()?,
            };
            Some(KeptSection {
                key,
                channel: r.u32()?,
                at: r.u64()?,
            })
        })?,
        borrowed: r.all(|r| Slots::read_from(r, of.channels()))?,
        generations: r.u32()?,
        held_programs: r.all(|r| Some((generation, r.u64()?)))?,
        program_store: r.all(|r| Slots::read_from(r, of.channels()))?,
        restore_reads: r.all(|r| {
            let mut e = [0u32; 8];
            for x in &mut e {
                *x = r.u32()?;
            }
            Some(e)
        })?,
        restore_calls: r.all(three)?,
        programs: r.all(named)?,
        stream_programs: r.all(named)?,
        stream_copies: r.all(Reader::u32)?,
        program_segments: r.u32()?,
        sections: r.all(Reader::u32)?,
        composition: Composition {
            entries: r.u32()?,
            padding: r.u32()?,
            heads: r
                .all(|r| Some((r.u32()?, r.u32()?)))?
                .into_iter()
                .collect::<BTreeMap<_, _>>(),
        },
        top_level_entries: r.u32()?,
        top_level_padding: r.u32()?,
        closing_entries: r.u32()?,
        gddr_bytes: r.u64()?,
        barriers: three(r)?,
        restored: None,
        walked: None,
        settled: None,
        transitions: Vec::new(),
    })
}

/// A trace [`Session::write_trace`] wrote, on units of the cache `generations`, and whether it exchanges
/// with the other card.
fn read_trace(
    r: &mut Reader,
    of: &Restored,
    known: &[(Arc<[u32]>, u64)],
    generations: &[u64],
    epoch: u64,
) -> Option<(u64, bool, Trace)> {
    let id = r.u64()?;
    let with_peer = r.flag()?;
    let barriers = r.u32()?;
    let free_at_end = FreeSnapshot::read_from(r, of.channels())?;
    let freed = r.all(|r| Slots::read_from(r, of.channels()))?;
    let ranges = |r: &mut Reader| r.all(|r| Some((r.size()?, r.u64()?, r.u64()?)));
    let (scratch, exchanged) = (ranges(r)?, ranges(r)?);
    if r.size()? != generations.len() {
        return None;
    }
    let mut units = Vec::with_capacity(generations.len());
    for &g in generations {
        units.push(match r.flag()? {
            true => Some(read_unit(r, of, known, g)?),
            false => None,
        });
    }
    let trace = Trace {
        epoch,
        units,
        barriers,
        free_at_end,
        freed,
        scratch: Ranges::of(scratch),
        exchanged,
        within: false,
        ops: Vec::new(),
        unit_barriers: Vec::new(),
        unstored: None,
        store_landed: true,
    };
    Some((id, with_peer, trace))
}
