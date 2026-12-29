//! Storing a finished capture as a trace, with what each of its ops did.

use tt_device::Transport;

use super::barrier_wait::unit_barriers;
use super::profiling::op_stamps;
use super::stream_store::PendingStore;
use super::Session;
use crate::tensor::{self, TensorError};
use crate::trace::{self, TraceError, TraceId};

/// A stored trace region as [`Session::probe_trace_regions`] reads it back: its channel, its
/// offset and its bytes.
pub type StoredRegion = (u32, u64, Vec<u8>);

/// Add what unit stream `uc`'s entries `range` move through GDDR to `bytes`: for a `PAIR_CALL`, both
/// its sections (B runs the reader's, NC the writer's).
fn op_bytes(
    uc: &trace::UnitCapture,
    calls: &trace::CallIndex,
    range: core::ops::Range<usize>,
    on: (u32, u32),
    touched: &mut crate::profile_mode::Touched,
    bytes: &mut crate::profile_mode::OpBytes,
) {
    use crate::profile_mode::entries::Core;
    let mut i = range.start;
    while i < range.end.min(uc.stream.len()) {
        let head = uc.stream[i][0];
        let n = (tt_isa::dm::record::len(head) as usize).max(1);
        if head == tt_isa::dm::op::PAIR_CALL {
            bytes.count_on(&uc.stream[i..i + 1], Some(on), Core::B, None);
            if let Some(k) = calls.get(i) {
                let sections = uc.pending_sections.iter().skip(2 * k);
                for (section, core) in sections.zip(Core::ALL) {
                    bytes.count_on(section, Some(on), core, Some(touched));
                }
            }
        } else {
            bytes.count_on(
                &uc.stream[i..(i + n).min(uc.stream.len())],
                Some(on),
                Core::B,
                Some(touched),
            );
        }
        i += n;
    }
}

impl<T: Transport> Session<T> {
    /// Keep stored trace `id`'s line for the startup meter (`crate::startup::TraceRecord`): its
    /// footprint, what its end cost and, under the probe, its digest with its programs'.
    pub(super) fn record_trace(
        &self,
        id: TraceId,
        pass: &'static str,
        ops: usize,
        [analyse, store]: [std::time::Duration; 2],
        measured: crate::startup::Measured,
        streams: Option<crate::startup::Digest>,
    ) {
        let Ok(feet) = self.trace_footprint(id) else {
            return;
        };
        let mut r = crate::startup::TraceRecord {
            trace: id.0,
            pass,
            ops,
            analyse,
            store,
            measured,
            gddr_free: self.dram.as_ref().map_or(0, |d| d.alloc.free_bytes_total()),
            ..Default::default()
        };
        for f in feet.iter().flatten() {
            r.units += 1;
            let entries = u64::from(f.stream.entries);
            r.entries += entries;
            r.entries_max = r.entries_max.max(entries);
            r.padding += u64::from(f.stream.padding);
            r.top_level += u64::from(f.top_level_entries);
            r.gddr_bytes += f.gddr_bytes;
            r.gddr_max = r.gddr_max.max(f.gddr_bytes);
            r.program_store_bytes += f.program_store_bytes;
            r.programs_max = r.programs_max.max(f.programs);
            r.copy_bytes += f.stream_restore_bytes;
            r.copy_bytes_max = r.copy_bytes_max.max(f.stream_restore_bytes);
        }
        if let Some(t) = self.traces.get(&id.0) {
            for ut in t.units.iter().flatten() {
                let channels = ut
                    .calls
                    .iter()
                    .map(|c| c[0])
                    .collect::<std::collections::BTreeSet<_>>()
                    .len();
                r.pieced_units += usize::from(channels > 1);
                r.channels_max = r.channels_max.max(channels);
                r.store_pieces_max = r.store_pieces_max.max(ut.program_store.len());
                r.segments_max = r.segments_max.max(ut.program_segments);
            }
        }
        r.digest = streams.map(|mut d| {
            let _span = crate::startup::span(crate::startup::Stage::Digest);
            if let Some(t) = self.traces.get(&id.0) {
                for (u, ut) in t.units.iter().enumerate() {
                    let Some(ut) = ut else { continue };
                    d.word(u as u32);
                    for (at, words, _) in ut.programs.iter().chain(&ut.stream_programs) {
                        d.word(*at as u32);
                        d.words(words);
                    }
                }
            }
            d.0
        });
        crate::startup::trace_record(r);
    }

    /// The capture's run waited for and, unless `park`, each unit's stream stored
    /// ([`Session::store_stream`]) with its programs. A parked capture (a plan pass's whose plan is
    /// made, [`Session::begin_trace_planning`]) is checked as any, then kept unstored: it holds
    /// what a stored trace holds (its programs, its deferred frees, its pool) until released, as
    /// the stored trace did, so what is captured after its release is laid out as before. If
    /// `reject` is `Some`, the capture's preconditions are still checked in exact precedence order
    /// (`sync`, `Stale`, `failed`, `IntoRegion`, `Empty`) and then `reject` is returned without
    /// computing stamps, traffic, or writing to GDDR.
    pub(super) fn store_trace(
        &mut self,
        capture: trace::Capture,
        park: bool,
        reject: Option<TraceError>,
    ) -> Result<TraceId, TensorError> {
        let synced = crate::startup::timed(crate::startup::Stage::Drain, || self.sync());
        let trace::Capture {
            epoch,
            barriers,
            units,
            freed,
            mut ops,
            failed,
            scattered,
            crowded,
            region_base,
            pool,
            within,
            ..
        } = capture;
        let mut scratch = pool.own.clone();
        pool.used.iter().for_each(|r| scratch.add(r));
        // What the capture deferred is the session's to give back now.
        let give_back = |s: &mut Self, freed: Vec<tensor::Slots>| {
            for p in freed {
                let _ = s.free_slots(p);
            }
            if let Ok(d) = s.dram_state() {
                let pool = pool.own.iter().chain(pool.exchanged.iter().copied());
                d.alloc.free_ranges(pool);
            }
        };
        if let Err(e) = synced {
            give_back(self, freed);
            return Err(e);
        }
        let lost = self.lost.as_ref().filter(|(at, _)| *at >= epoch);
        let lost = lost.map(|(_, why)| why.clone());
        let stale = epoch != self.epoch;
        if let Some(e) = trace::refusal(stale, lost, failed, [scattered, crowded]) {
            give_back(self, freed);
            return Err(e);
        }
        // With a persistent region, every op planned below it: what a replay leaves there
        // survives the op.
        if let Some(base) = region_base {
            let over = ops
                .iter()
                .enumerate()
                .find(|(_, op)| op.l1_top == 0 || op.l1_top > base);
            if let Some((k, op)) = over {
                let e = TraceError::IntoRegion {
                    op: k,
                    label: op.label,
                    what: op.what,
                    top: op.l1_top,
                    base,
                };
                give_back(self, freed);
                return Err(e.into());
            }
        }
        if units.iter().all(|u| u.stream.is_empty()) {
            give_back(self, freed);
            return Err(TraceError::Empty.into());
        }
        if let Some(err) = reject {
            give_back(self, freed);
            return Err(err.into());
        }
        let _encode = crate::startup::span(crate::startup::Stage::Encode);
        // What each op could stamp in each detail of the profile mode, on its busiest unit: what
        // sizes a profiled replay's window (`profile_mode`).
        // Each unit's calls found by halves, not by a scan of them all a call
        // (with Qwen4's chunks that scan was most of the store's 11 s of host work a card).
        let calls: Vec<trace::CallIndex> = units.iter().map(trace::CallIndex::of).collect();
        // Each op's alone, so in parallel.
        if !park {
            let stamps = crate::barriers::parallel_map(&ops, |op| {
                let mut most = [0u32; crate::profile_mode::DETAILS];
                let mut over = [0u32; crate::profile_mode::DETAILS];
                for ((uc, calls), range) in units.iter().zip(&calls).zip(&op.entries) {
                    let s = op_stamps(uc, calls, range.clone());
                    most = core::array::from_fn(|d| most[d].max(s[d]));
                    over = core::array::from_fn(|d| {
                        over[d] + u32::from(crate::profile_mode::outruns_a_window(s[d]))
                    });
                }
                (most, over)
            });
            for (op, (most, over)) in ops.iter_mut().zip(stamps) {
                op.stamps = most;
                op.stamps_over = over;
            }
        }
        // In the profile mode, each unit's barriers in the order it runs them, so its stamps can be
        // told apart op by op.
        let unit_barriers = match self.profiler {
            Some(_) => units
                .iter()
                .enumerate()
                .map(|(u, uc)| unit_barriers(uc, u, &ops))
                .collect(),
            None => Vec::new(),
        };
        // In the profile mode, what each op moves through GDDR: its records expanded on the host,
        // as the movers expand them. The streams are not kept once stored.
        if self.profiler.is_some() || self.count_trace_bytes {
            let tiles: Vec<(u32, u32)> = self
                .units
                .iter()
                .map(|u| (u32::from(u.tile.x()), u32::from(u.tile.y())))
                .collect();
            // Lists read ahead that lie inside another op's entries (a list moved to before a
            // unit's arrival, `Session::set_read_ahead_early`): their op's, not the holder's.
            let moved: Vec<(usize, usize, core::ops::Range<usize>)> = ops
                .iter()
                .enumerate()
                .flat_map(|(k, op)| {
                    op.ahead
                        .iter()
                        .filter(|(u, r)| {
                            let own = &op.entries[*u];
                            !(own.start <= r.start && r.end <= own.end)
                        })
                        .map(move |(u, r)| (k, *u, r.clone()))
                })
                .collect();
            let mut sources = crate::profile_mode::traffic::Sources::default();
            for (k, op) in ops.iter_mut().enumerate() {
                let mut per_unit = vec![crate::profile_mode::OpBytes::default(); units.len()];
                let mut touched = crate::profile_mode::Touched::default();
                for (u, ((uc, range), own)) in
                    units.iter().zip(&op.entries).zip(&mut per_unit).enumerate()
                {
                    touched.unit = u;
                    let mut holes: Vec<&core::ops::Range<usize>> = moved
                        .iter()
                        .filter(|(j, v, r)| {
                            *j != k && *v == u && range.start <= r.start && r.end <= range.end
                        })
                        .map(|(.., r)| r)
                        .collect();
                    holes.sort_by_key(|r| r.start);
                    let mut from = range.start;
                    for r in holes {
                        op_bytes(uc, &calls[u], from..r.start, tiles[u], &mut touched, own);
                        from = r.end;
                    }
                    op_bytes(uc, &calls[u], from..range.end, tiles[u], &mut touched, own);
                }
                // What its lists read ahead is its own too: counted again only where a list
                // lies outside its entries (moved to before the ops it runs under).
                for (u, r) in &op.ahead {
                    let mut ahead = crate::profile_mode::OpBytes::default();
                    // A list inside its entries has been seen with them.
                    let own = &op.entries[*u];
                    let inside = own.start <= r.start && r.end <= own.end;
                    let mut seen = crate::profile_mode::Touched::default();
                    touched.unit = *u;
                    op_bytes(
                        &units[*u],
                        &calls[*u],
                        r.clone(),
                        tiles[*u],
                        if inside { &mut seen } else { &mut touched },
                        &mut ahead,
                    );
                    if !inside {
                        per_unit[*u].add(&ahead);
                    }
                    per_unit[*u].ahead += ahead.read;
                    per_unit[*u].ahead_reads += ahead.reads;
                    for (o, a) in per_unit[*u]
                        .ahead_channel_reads
                        .iter_mut()
                        .zip(ahead.channel_reads)
                    {
                        *o += a;
                    }
                    let own = &mut per_unit[*u].ahead_endpoint;
                    for (o, a) in own.iter_mut().zip(&ahead.endpoint) {
                        for (o, a) in o.iter_mut().zip(a) {
                            *o += a;
                        }
                    }
                }
                for (u, b) in per_unit.into_iter().enumerate() {
                    op.bytes.add(&b);
                    if b != crate::profile_mode::OpBytes::default() {
                        op.unit_bytes.push((u as u16, b));
                    }
                }
                op.reuse = touched.reuse();
                sources.op(&touched, &op.bytes);
                op.distinct = touched.distinct();
            }
            // What was given back by the end of the capture: freed, or in its pool.
            let channels: Vec<u64> = match self.dram_state() {
                Ok(d) => d.alloc.channel_indices().map(u64::from).collect(),
                Err(_) => Vec::new(),
            };
            let given_back = freed
                .iter()
                .flat_map(|p| p.extents())
                .map(|(c, at, len)| (u64::from(c) << 40 | at, len))
                .chain(
                    (scratch.iter().chain(pool.exchanged.iter().copied()))
                        .map(|(i, at, len)| (channels[i] << 40 | at, len)),
                )
                .map(|(at, len)| (at, at + len))
                .collect();
            let made_by = sources.made_by();
            for ((op, traffic), made_by) in
                ops.iter_mut().zip(sources.finish(given_back)).zip(made_by)
            {
                op.traffic = traffic;
                op.made_by = made_by;
            }
        }
        if park {
            let held = units.into_iter().map(|u| u.held_programs).collect();
            let free_at_end = self.dram_state()?.alloc.snapshot();
            let id = self.next_trace;
            self.next_trace += 1;
            self.traces.insert(
                id,
                trace::Trace {
                    epoch,
                    units: (0..self.units.len()).map(|_| None).collect(),
                    barriers,
                    free_at_end,
                    freed,
                    scratch,
                    exchanged: pool.exchanged,
                    within,
                    ops,
                    unit_barriers,
                    unstored: Some(held),
                    store_landed: true,
                },
            );
            return Ok(TraceId(id));
        }
        let mut stored: Vec<Option<trace::UnitTrace>> = Vec::with_capacity(units.len());
        let mut failure = None;
        // Each unit's kernel generations in the capture, taken before its regions' uploads are
        // queued.
        let generations: Vec<u32> = units
            .iter()
            .enumerate()
            .map(|(u, uc)| match self.units[u].resident.as_ref() {
                Some(r) if !uc.stream.is_empty() => r.generation().wrapping_sub(uc.generation_base),
                _ => 0,
            })
            .collect();
        let mut pending = PendingStore::default();
        for (u, uc) in units.into_iter().enumerate() {
            if uc.stream.is_empty() {
                stored.push(None);
                continue;
            }
            if uc.program_segments > 0 {
                match self.store_segmented(u, uc, generations[u], &mut pending) {
                    Ok(t) => stored.push(Some(t)),
                    Err(e) => {
                        failure = Some(e);
                        break;
                    }
                }
                continue;
            }
            match self.store_stream(u, uc, generations[u], &mut pending) {
                Ok(mut t) => {
                    // The words of every program it holds, resident now (protected since the
                    // capture took them): what a replay restores.
                    let cache = &self.units[u].programs;
                    let mut seen = std::collections::BTreeSet::new();
                    for &(generation, at) in &t.held_programs {
                        if generation == cache.generation() && seen.insert(at) {
                            let (words, hash) = cache
                                .resident_at(at)
                                .expect("a capture's programs stay until it ends");
                            t.programs.push((at, words, hash));
                        }
                    }
                    t.restored = Some((cache.generation(), cache.changes()));
                    if let Err(e) = self.store_programs(u, &mut t, &mut pending) {
                        if self.staging_busy {
                            let _ = self.sync();
                        }
                        if let Ok(d) = self.dram_state() {
                            for p in &t.stream {
                                d.alloc.free(p);
                            }
                        }
                        failure = Some(e);
                        break;
                    }
                    stored.push(Some(t))
                }
                Err(e) => {
                    failure = Some(e);
                    break;
                }
            }
        }
        if failure.is_none() {
            if let Err(e) = self.flush_trace_writes(&mut pending) {
                failure = Some(e);
            }
        }
        if let Some(e) = failure {
            if self.staging_busy {
                let _ = self.sync();
            }
            for t in stored.into_iter().flatten() {
                if let Ok(d) = self.dram_state() {
                    for p in t.stream.iter().chain(&t.program_store) {
                        d.alloc.free(p);
                    }
                }
            }
            give_back(self, freed);
            return Err(e);
        }
        let free_at_end = self.dram_state()?.alloc.snapshot();
        let id = self.next_trace;
        self.next_trace += 1;
        self.traces.insert(
            id,
            trace::Trace {
                epoch,
                units: stored,
                barriers,
                free_at_end,
                freed,
                scratch,
                exchanged: pool.exchanged,
                within,
                ops,
                unit_barriers,
                unstored: None,
                store_landed: false,
            },
        );
        Ok(TraceId(id))
    }
}
