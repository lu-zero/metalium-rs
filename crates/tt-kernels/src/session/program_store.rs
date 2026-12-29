//! A trace's programs in GDDR, and putting them back in the units' caches before a replay.

use std::sync::Arc;

use tt_device::Transport;

use super::host_dma::{copy_words_le, HOST_DMA_STAGING};
use super::probes::{
    checking_replay_records, replay_walk, PROBE_CORRUPT_STORE, PROBE_SKIP_RESTORE,
    PROBE_WRONG_RECORDS,
};
use super::stream_store::PendingStore;
use super::{HostStage, QueuedList, Session};
use crate::program_cache::Transition;
use crate::tensor::{self, TensorError};
use crate::trace::{self, TraceId};

/// How a replay being queued accounts for a segmented trace's programs on one unit.
pub(super) enum Records {
    /// Call by call ([`Walk`]): what it does may then be kept.
    Walked(Option<Box<Walk>>),
    /// Put back whole, from [`trace::UnitTrace::settled`], once every unit's `CALL` is queued.
    Kept,
    /// Put back whole, from that of [`trace::UnitTrace::transitions`], once every unit's `CALL` is
    /// queued, if nothing between changed the cache: the fingerprint it matched at.
    Moved(usize, u64),
}

/// A segmented trace's walk on one unit: the copies it queued, the cache it began from where the
/// trace's own last replay left that cache (a [`crate::program_cache::Settled`] then), and where
/// it began otherwise (a [`crate::program_cache::Transition`]).
pub(super) struct Walk {
    pub(super) before: Option<crate::program_cache::Before>,
    pub(super) start: Option<crate::program_cache::Start>,
    pub(super) copies: Vec<[u32; 8]>,
    /// The cache's fingerprint once the walk's restores were done: a transition is kept only if
    /// nothing before the record pass (a drain in `catch_up`) changed it.
    pub(super) walked: u64,
}

/// Keep `t`, a replay's transition on a unit, unless one from the same cache is kept: the latest
/// [`trace::TRANSITIONS`].
pub(super) fn keep_transition(ut: &mut trace::UnitTrace, reads: Vec<[u32; 8]>, mut t: Transition) {
    if PROBE_WRONG_RECORDS.load(std::sync::atomic::Ordering::Relaxed) {
        t.probe_wrong();
    }
    if ut.transitions.iter().any(|k| k.record.from() == t.from()) {
        return;
    }
    if ut.transitions.len() == trace::TRANSITIONS {
        ut.transitions.remove(0);
    }
    ut.transitions
        .push(trace::TransitReplay { reads, record: t });
}

/// A restore's walk of `programs` on a copy of a cache, for the records' check: the copies it
/// would queue, none if it found no room without a drain.
fn walk_restores(
    cache: &mut crate::program_cache::ProgramCache,
    programs: &[(u64, Arc<[u32]>, u64)],
    reads: &[[u32; 8]],
    (queued, idle): (bool, bool),
) -> Option<Vec<[u32; 8]>> {
    use crate::program_cache::Placed;
    let mut copies = Vec::new();
    for ((at, words, hash), read) in programs.iter().zip(reads) {
        let placed = match queued {
            true => cache.restore_queued(words, *hash, *at),
            false => cache.restore(words, *hash, *at, idle),
        };
        match placed.ok()? {
            Placed::Upload(_) => copies.push(*read),
            _ => continue,
        }
    }
    Some(copies)
}

/// A segmented trace's first programs recorded as queued copies put them back.
pub(super) fn record_programs(
    cache: &mut crate::program_cache::ProgramCache,
    programs: &[(u64, Arc<[u32]>, u64)],
) -> Result<(), TensorError> {
    for (at, words, hash) in programs {
        cache.restore_queued(words, *hash, *at).map_err(|_| {
            TensorError::Shape(format!(
                "a segmented trace's program at {at:#x} lies over a protected one"
            ))
        })?;
    }
    Ok(())
}

/// The copies a segmented trace's stream makes, recorded in its order.
pub(super) fn record_copies(
    cache: &mut crate::program_cache::ProgramCache,
    ut: &trace::UnitTrace,
) -> Result<(), TensorError> {
    ut.stream_copies.iter().try_for_each(|&k| {
        let copied = std::slice::from_ref(&ut.stream_programs[k as usize]);
        record_programs(cache, copied)
    })
}

impl<T: Transport> Session<T> {
    /// Keep trace unit `u`'s programs in GDDR, each once, and build the `READ` that puts each back
    /// ([`trace::UnitTrace::restore_reads`]), unless mover restores are off. A program's GDDR
    /// offset has its L1 address's 64-byte residue, as a `READ` needs (`Descriptor::decode`).
    pub(super) fn store_programs(
        &mut self,
        u: usize,
        t: &mut trace::UnitTrace,
        pending: &mut PendingStore,
    ) -> Result<(), TensorError> {
        if t.programs.is_empty() || !self.mover_restore {
            return Ok(());
        }
        let (region, reads) = self.store_program_words(u, &t.programs, pending)?;
        t.restore_reads = reads;
        t.program_store = region;
        Ok(())
    }

    /// `programs`' words in GDDR on unit `u`'s channel, each at an offset whose 64-byte residue is
    /// its L1 address's, in one region, or in pieces where none fits (`Session::place_pieces`): the
    /// placements and, for each program, the B mover's `READ`
    /// that puts it back at its address ([`Session::store_programs`]).
    ///
    /// Written through the DMA staging ring (`pending`) when available and the piece fits, falling
    /// back to BAR4 PIO otherwise.
    fn store_program_words(
        &mut self,
        u: usize,
        programs: &[(u64, Arc<[u32]>, u64)],
        pending: &mut PendingStore,
    ) -> Result<(Vec<tensor::Slots>, Vec<[u32; 8]>), TensorError> {
        let align = tt_isa::dram::ALIGN;
        let mut offsets = Vec::with_capacity(programs.len());
        let mut end = 0u64;
        for (at, words, _) in programs {
            let start = end.next_multiple_of(align) + at % align;
            offsets.push(start);
            end = start + 4 * words.len() as u64;
        }
        // Cut only where a program's 64-byte line begins, so a piece keeps each one's residue.
        let mut cuts: Vec<u64> = programs
            .iter()
            .zip(&offsets)
            .skip(1)
            .map(|((at, ..), &o)| o - at % align)
            .chain([end])
            .collect();
        cuts.dedup();
        let pieces = self.place_pieces(u, end, &cuts)?;
        let corrupt = PROBE_CORRUPT_STORE.load(std::sync::atomic::Ordering::Relaxed);
        let mut reads = Vec::with_capacity(programs.len());
        let mut failed: Option<TensorError> = None;
        let mut next = 0;
        for (p, start, e) in &pieces {
            let range = p.region().expect("a one-channel placement");
            let (channel, base) = (range.channel().index() as u32, range.offset());
            let len = range.len() as usize;
            let written = crate::startup::span(crate::startup::Stage::ProgramWrite);
            written.bytes(len as u64);
            let mut encode_piece = |dst: &mut [u8]| {
                let mut filled = 0usize;
                while next < programs.len() && offsets[next] < *e {
                    let (at, words, _) = &programs[next];
                    let o = (offsets[next] - start) as usize;
                    if !corrupt {
                        dst[filled..o].fill(0);
                        let nbytes = 4 * words.len();
                        copy_words_le(words, &mut dst[o..o + nbytes]);
                        filled = o + nbytes;
                    }
                    reads.push([
                        tt_isa::dm::op::READ,
                        channel,
                        ((u + next) % tt_isa::dram::PORTS as usize) as u32,
                        (base + o as u64) as u32,
                        *at as u32,
                        4 * words.len() as u32,
                        0,
                        0,
                    ]);
                    next += 1;
                }
                dst[filled..len].fill(0);
            };
            let dma = len <= HOST_DMA_STAGING && self.staging().is_some();
            let wrote: Result<(), TensorError> = if dma {
                (|| {
                    if self.staging_at.next_multiple_of(align as usize) + len > HOST_DMA_STAGING {
                        // The ring wraps: what is encoded in it goes first.
                        self.flush_trace_writes(pending)?;
                    }
                    let at = self.staging_region_aligned(len)?;
                    let host = self.staging().expect("checked above");
                    host.with_bytes(&mut |buf| encode_piece(&mut buf[at..at + len]));
                    pending.runs.push(tensor::HostBytes {
                        channel,
                        offset: base,
                        len: len as u64,
                        host: host.noc_address() + at as u64,
                    });
                    pending.placements.push(p.clone());
                    Ok(())
                })()
            } else {
                let mut bytes = vec![0u8; len];
                encode_piece(&mut bytes);
                let Session { dev, dram, .. } = self;
                let d = dram.as_mut().expect("placed above");
                dev.dram_write(&d.w4, range, &bytes).map_err(Into::into)
            };
            drop(written);
            if let Err(err) = wrote {
                failed = Some(err);
                break;
            }
        }
        if let Some(e) = failed {
            if self.staging_busy {
                let _ = self.sync();
            }
            if let Ok(d) = self.dram_state() {
                for (p, ..) in &pieces {
                    d.alloc.free(p);
                }
            }
            return Err(e);
        }
        Ok((pieces.into_iter().map(|(p, ..)| p).collect(), reads))
    }

    /// Unit `u`'s share of a program-segmented capture (`trace::UnitCapture::program_segments`)
    /// stored: its first segment's programs and every program its stream copies back, in one
    /// program store whatever [`Session::set_mover_restore`] says (the copies in the stream read
    /// it), each copy's `READ` given its program's GDDR address and checked as a program restore
    /// is ([`crate::dm::check_program_restore`]), then the stream ([`Session::store_stream`]).
    pub(super) fn store_segmented(
        &mut self,
        u: usize,
        mut uc: trace::UnitCapture,
        generations: u32,
        pending: &mut PendingStore,
    ) -> Result<trace::UnitTrace, TensorError> {
        let start = std::mem::take(&mut uc.start_programs);
        let copied = std::mem::take(&mut uc.stream_programs);
        let all: Vec<(u64, Arc<[u32]>, u64)> = start.iter().chain(&copied).cloned().collect();
        let (region, reads) = self.store_program_words(u, &all, pending)?;
        let (start_reads, copy_reads) = reads.split_at(start.len());
        // The copies in stream order, each `READ` given its program's address in the store.
        let mut copies = Vec::new();
        let mut i = 0;
        while i < uc.stream.len() {
            let e = &mut uc.stream[i];
            let n = tt_isa::dm::record::len(e[0]).max(1);
            if trace::is_program_copy(e) {
                let k = e[3] as usize;
                *e = copy_reads[k];
                copies.push(k as u32);
            }
            i += n;
        }
        let checked: Vec<[u32; 8]> = copies.iter().map(|&k| copy_reads[k as usize]).collect();
        let check = match checked.is_empty() {
            true => Ok(()),
            false => checked
                .chunks(tt_isa::dm::LIST_MAX as usize)
                .try_for_each(|list| {
                    self.units[u]
                        .mover
                        .as_ref()
                        .expect("a captured unit's mover")
                        .check_program_restore(list)
                })
                .map_err(TensorError::from),
        };
        let stored = check.and_then(|()| self.store_stream(u, uc, generations, pending));
        let mut t = match stored {
            Ok(t) => t,
            Err(e) => {
                if self.staging_busy {
                    let _ = self.sync();
                }
                if let Ok(d) = self.dram_state() {
                    for p in &region {
                        d.alloc.free(p);
                    }
                }
                return Err(e);
            }
        };
        t.program_store = region;
        if self.mover_restore {
            if let Err(e) = self.store_restores(u, start_reads, &mut t, pending) {
                if self.staging_busy {
                    let _ = self.sync();
                }
                if let Ok(d) = self.dram_state() {
                    for p in t.stream.iter().chain(&t.program_store) {
                        d.alloc.free(p);
                    }
                }
                return Err(e);
            }
        }
        t.programs = start;
        t.stream_programs = copied;
        t.stream_copies = copies;
        // The cache holds the last segment's programs now: the first replay restores.
        t.restored = None;
        Ok(t)
    }

    /// Keep `reads`, which put `t`'s first programs back, and the same as a stream in GDDR beside
    /// the program store, for a replay to `CALL` ([`trace::UnitTrace::restore_calls`]).
    fn store_restores(
        &mut self,
        u: usize,
        reads: &[[u32; 8]],
        t: &mut trace::UnitTrace,
        pending: &mut PendingStore,
    ) -> Result<(), TensorError> {
        t.restore_reads = reads.to_vec();
        if !trace::stored_restores_pay(reads.len(), reads.len()) {
            return Ok(());
        }
        let mover = self.units[u].mover.as_ref();
        let mover = mover.expect("a captured unit's mover");
        for list in reads.chunks(tt_isa::dm::LIST_MAX as usize) {
            mover.check_program_restore(list)?;
        }
        let list = trace::UnitCapture {
            stream: reads.to_vec(),
            ..Default::default()
        };
        let stored = self.store_stream(u, list, 0, pending)?;
        t.restore_calls = stored.calls;
        t.program_store.extend(stored.stream);
        Ok(())
    }

    /// Put trace `id`'s programs back in unit `u`'s cache where its stream names them, unless
    /// nothing has left the cache since they were last there. Programs the trace evicts to make
    /// room may be another replay's still queued, so the unit drains first when it must.
    ///
    /// A segmented trace replayed straight after itself on the unit finds its cache as its last
    /// replay left it, and does to it what that one did: the first time, `records` keeps the cache
    /// it began from, for [`Session::queue_replay`] to keep what it did; from then on the copies
    /// are queued as they were and `records` says the rest is kept. A walk costs the host ~100
    /// lookups a unit before the first unit may start, 22 ms of a 256-row Qwen4 chunk.
    pub(super) fn restore_programs(
        &mut self,
        u: usize,
        id: TraceId,
        records: &mut Records,
    ) -> Result<(), TensorError> {
        use crate::program_cache::{CacheError, Placed};
        let skip = PROBE_SKIP_RESTORE.load(std::sync::atomic::Ordering::Relaxed);
        let kept = self.traces[&id.0].units[u]
            .as_ref()
            .and_then(|ut| ut.settled.as_ref())
            .filter(|s| self.units[u].programs.is_settled(&s.records) && !skip && !replay_walk());
        if let Some(reads) = kept.map(|s| s.reads.clone()) {
            let start = self.mark();
            // Before the first is queued: a list that fails leaves the rest to be walked.
            *records = Records::Kept;
            self.unit_records[0] += 1;
            if self.profiler.is_some() {
                let ut = self.traces[&id.0].units[u].as_ref();
                let ut = ut.expect("a kept record is of a captured unit");
                let put_back = crate::profile_mode::replays::put_back(
                    u as u16,
                    &reads,
                    &ut.restore_reads,
                    &ut.programs,
                );
                self.reloads.extend(put_back);
            }
            self.queue_program_copies(u, id, &reads)?;
            self.stage(HostStage::RestoreKept, start);
            self.stage(HostStage::Restore, start);
            return Ok(());
        }
        let profiled = self.profiler.is_some();
        let (generation, changes) = {
            let c = &self.units[u].programs;
            (c.generation(), c.changes())
        };
        let Some(ut) = self.traces[&id.0].units[u].as_ref() else {
            return Ok(());
        };
        // A segmented trace's stream copies programs over what lies at their addresses: never
        // over what a paused capture protects (`Session::paused`), which it still runs.
        let segmented = !ut.stream_programs.is_empty();
        if segmented {
            let scan = profiled.then(std::time::Instant::now);
            let cache = &self.units[u].programs;
            let crossed = ut
                .programs
                .iter()
                .chain(&ut.stream_programs)
                .find(|(at, words, _)| {
                    cache.protected_across(*at, (words.len() as u64 * 4).next_multiple_of(16))
                });
            if let Some((at, ..)) = crossed {
                return Err(TensorError::Shape(format!(
                    "a segmented trace's program at {at:#x} would be copied over a program a \
                     paused capture protects"
                )));
            }
            if let Some(scan) = scan {
                let now = self.dev.traffic();
                self.stage(HostStage::ReplayScan, (scan, now));
            }
        }
        let Some(ut) = self.traces[&id.0].units[u].as_ref() else {
            return Ok(());
        };
        if ut.restored == Some((generation, changes)) || skip {
            return Ok(());
        }
        // Where another trace's replay left the cache as one of this trace's replays found it
        // before: what that one did, without a walk. A restore's leave to evict is a call's
        // reading too.
        let idle = self.units[u].queued.is_empty();
        let with = match segmented {
            true => 0,
            false => 1 + u64::from(idle),
        };
        // A segmented trace's cache is taken once every unit's `CALL` is queued, and only if
        // nothing meanwhile (a drain in `catch_up`) changed it: `Walk::walked`, `Records::Moved`.
        let recorded = !ut.restore_reads.is_empty() && !replay_walk();
        // Where the trace's own last walk left the cache (nothing edited it since), its walk is
        // its own and a kept record follows it (`ProgramCache::settle`), not a transition: no
        // fingerprint is taken to look one up or record one (a first request's walks are mostly
        // such).
        let own = segmented && ut.walked == Some(self.units[u].programs.edits());
        let moved = (recorded && !own)
            .then(|| {
                let cache = &self.units[u].programs;
                cache.transition_from(ut.transitions.iter().map(|t| &t.record), with)
            })
            .flatten();
        if let Some(i) = moved {
            self.unit_records[1] += 1;
            return self.restore_moved(u, id, i, (segmented, idle, with), records);
        }
        self.unit_records[2] += 1;
        let cache = &self.units[u].programs;
        let start = (recorded && !own).then(|| cache.start(with));
        let before = (segmented && !ut.restore_reads.is_empty() && !replay_walk())
            .then_some(ut.walked)
            .flatten()
            .filter(|&walked| walked == cache.edits())
            .map(|_| cache.before());
        let programs = ut.programs.clone();
        let reads = ut.restore_reads.clone();
        // The B mover's copies, queued after the loop: each into a range the cache bookkeeping
        // just gave the program, free or evicted with the unit idle, so nothing queued uses it.
        let mut copies: Vec<[u32; 8]> = Vec::new();
        let mut drained = false;
        let begun = (std::time::Instant::now(), self.dev.traffic());
        for (i, (at, words, hash)) in programs.iter().enumerate() {
            for attempt in 0..2 {
                let Session { dev, units, .. } = self;
                let unit = &mut units[u];
                let idle = unit.queued.is_empty();
                // A segmented trace's B mover copies are queued behind everything queued, as the
                // copies in its stream are: what they evict needs no drain
                // (`ProgramCache::restore_queued`).
                let placed = match segmented && !reads.is_empty() {
                    true => unit.programs.restore_queued(words, *hash, *at),
                    false => unit.programs.restore(words, *hash, *at, idle),
                };
                if profiled && matches!(placed, Ok(Placed::Upload(_))) {
                    self.reloads.push(crate::profile_mode::replays::Reload {
                        unit: u as u16,
                        hash: *hash,
                        bytes: words.len() as u64 * 4,
                    });
                }
                match placed {
                    Ok(Placed::Hit(_)) => break,
                    Ok(Placed::Upload(_)) if !reads.is_empty() => {
                        copies.push(reads[i]);
                        break;
                    }
                    Ok(Placed::Upload(_)) => {
                        let w = unit.resident.as_ref().unwrap().window();
                        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                        dev.l1_write(w, unit.tile, *at, &bytes)?;
                        self.restored_bytes += bytes.len() as u64;
                        break;
                    }
                    Ok(Placed::Bypass) => unreachable!("restore never bypasses"),
                    Err(CacheError::Full { .. }) if attempt == 0 => {
                        let d0 = (std::time::Instant::now(), self.dev.traffic());
                        // A walk that drains is not what another walk from the same cache does.
                        drained = true;
                        self.drain_unit(u)?;
                        self.stage(HostStage::RestoreDrain, d0);
                    }
                    Err(CacheError::Full { bytes }) => {
                        return Err(TensorError::Shape(format!(
                            "a trace's {bytes}-byte program cannot be put back at {at:#x}: what \
                             lies there is protected"
                        )))
                    }
                }
            }
        }
        self.queue_program_copies(u, id, &copies)?;
        let start = start.filter(|_| !drained);
        // An unsegmented trace's walk ends here; a segmented one's with its stream's copies, in
        // the replay's records (`Session::queue_replay`).
        let transition = (!segmented)
            .then(|| start.and_then(|s| self.units[u].programs.transition(&s)))
            .flatten()
            .map(|t| (t, copies.clone()));
        let walked = start
            .as_ref()
            .map_or(0, |_| self.units[u].programs.fingerprint());
        *records = match segmented {
            true => Records::Walked(Some(Box::new(Walk {
                before,
                start,
                copies,
                walked,
            }))),
            false => Records::Walked(None),
        };
        self.stage(HostStage::Restore, begun);
        let c = &self.units[u].programs;
        let stamp = Some((c.generation(), c.changes()));
        if let Some(ut) = self.traces.get_mut(&id.0).and_then(|t| t.units[u].as_mut()) {
            ut.restored = stamp;
            if let Some((t, reads)) = transition {
                keep_transition(ut, reads, t);
            }
        }
        Ok(())
    }

    /// Put unit `u`'s programs of trace `id` back as its transition `i` did, from a cache of the
    /// fingerprint it began from: its copies queued, and an unsegmented trace's cache taken now
    /// (a segmented one's with its stream's copies, `Session::queue_replay`). Checked against a
    /// walk with `TT_CHECK_REPLAY_RECORDS=1`.
    fn restore_moved(
        &mut self,
        u: usize,
        id: TraceId,
        i: usize,
        (segmented, idle, with): (bool, bool, u64),
        records: &mut Records,
    ) -> Result<(), TensorError> {
        let start = self.mark();
        let ut = self.traces[&id.0].units[u].as_ref();
        let ut = ut.expect("a transition is of a captured unit");
        let reads = ut.transitions[i].reads.clone();
        if checking_replay_records() {
            let mut real = self.units[u].programs.clone();
            let walked = walk_restores(
                &mut real,
                &ut.programs,
                &ut.restore_reads,
                (segmented, idle),
            );
            if walked.as_ref() != Some(&reads) {
                return Err(TensorError::Shape(format!(
                    "a trace's program copies from another trace's cache on {:?} are not its \
                     walk's: {} recorded, {:?} walked",
                    self.units[u].tile,
                    reads.len(),
                    walked.map(|w| w.len())
                )));
            }
            if !segmented {
                // Taken from the cache as it is, beside the walk from it.
                let mut c = self.units[u].programs.clone();
                c.transit(&ut.transitions[i].record, with);
                if let Some(what) = real.differs(&c) {
                    return Err(TensorError::Shape(format!(
                        "a trace's program records from another trace's cache on {:?} are not \
                         its walk's: {what} differ",
                        self.units[u].tile
                    )));
                }
            }
        }
        if self.profiler.is_some() {
            let put_back = crate::profile_mode::replays::put_back(
                u as u16,
                &reads,
                &ut.restore_reads,
                &ut.programs,
            );
            self.reloads.extend(put_back);
        }
        self.queue_program_copies(u, id, &reads)?;
        *records = match segmented {
            true => Records::Moved(i, self.units[u].programs.fingerprint()),
            false => Records::Walked(None),
        };
        if !segmented {
            let Session { units, traces, .. } = self;
            let ut = traces.get_mut(&id.0).and_then(|t| t.units[u].as_mut());
            let ut = ut.expect("a transition is of a captured unit");
            units[u].programs.transit(&ut.transitions[i].record, with);
            self.moved_replays += 1;
            let c = &self.units[u].programs;
            ut.restored = Some((c.generation(), c.changes()));
        }
        self.stage(HostStage::RestoreKept, start);
        self.stage(HostStage::Restore, start);
        Ok(())
    }

    /// Queue `copies`, the `READ`s that put trace `id`'s programs back, on unit `u`'s B mover: the
    /// trace's stored list of them all where that is less to wait for
    /// ([`trace::stored_restores_pay`]). It copies programs still in place over themselves, so what
    /// the cache holds after is the same.
    fn queue_program_copies(
        &mut self,
        u: usize,
        id: TraceId,
        copies: &[[u32; 8]],
    ) -> Result<(), TensorError> {
        let queue = self.mark();
        let ut = self.traces[&id.0].units[u].as_ref();
        let stored = ut.filter(|ut| {
            !ut.restore_calls.is_empty()
                && trace::stored_restores_pay(copies.len(), ut.restore_reads.len())
        });
        if let Some(ut) = stored {
            let calls = ut.restore_calls.clone();
            let bytes: u64 = ut.restore_reads.iter().map(|e| e[5] as u64).sum();
            for [channel, offset, count] in calls {
                let call = [tt_isa::dm::op::CALL, channel, offset, count, 0, 0, 0, 0];
                let Session { dev, units, .. } = self;
                let unit = &mut units[u];
                let r = unit.resident.as_ref().unwrap();
                let m = unit.mover.as_mut().unwrap();
                let number = m.enqueue(dev, r.window(), &[call])?;
                unit.queued.push_back(QueuedList {
                    roles: false,
                    number,
                    kernels: false,
                    what: "program restore",
                });
                unit.lists += 1;
            }
            self.mover_restored_bytes += bytes;
            self.stored_restores += 1;
            self.stage(HostStage::RestoreQueue, queue);
            return Ok(());
        }
        for list in copies.chunks(tt_isa::dm::LIST_MAX as usize) {
            let Session { dev, units, .. } = self;
            let unit = &mut units[u];
            let r = unit.resident.as_ref().unwrap();
            let m = unit.mover.as_mut().unwrap();
            let number = m.enqueue_program_restore(dev, r.window(), list)?;
            unit.queued.push_back(QueuedList {
                roles: false,
                number,
                kernels: false,
                what: "program restore",
            });
            unit.lists += 1;
            self.mover_restored_bytes += list.iter().map(|e| e[5] as u64).sum::<u64>();
        }
        if !copies.is_empty() {
            self.stage(HostStage::RestoreQueue, queue);
        }
        Ok(())
    }

    /// Record trace `id`'s first programs in unit `u`'s cache, their copies queued (or as many as
    /// were before a list failed, which stops the unit and empties its cache).
    pub(super) fn record_first_programs(&mut self, u: usize, id: TraceId) {
        if let Some(ut) = self.traces[&id.0].units[u].as_ref() {
            let _ = record_programs(&mut self.units[u].programs, &ut.programs);
        }
    }
}
